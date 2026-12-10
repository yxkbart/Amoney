"""Fusion Quant 统一本地 Stdio MCP 服务端（零外部 MCP SDK 依赖，JSON-RPC 2.0 over stdio）。

向下 100% 兼容原 quant_sys 的 9 个工具名，并新增 2 个 fusion_quant 专属只读分析工具（共严格收敛为 11 个工具）：
- 兼容工具：get_market_regime / analyze_stock_quant / screen_stocks_batch / render_stock_chart /
           scan_limit_up_today / check_position_sizing / get_portfolio_status /
           track_recommendations / cleanup_old_data
- 专属新工具：run_funnel_screening / get_backtest_report

安全边界：MCP 对实盘账本（portfolio.md / trade_log.md）严格只读，不暴露任何写账本工具；
实盘成交仅由用户在本地 :8866 看板人工录入，AI 录入后可调用 get_portfolio_status 只读核对。
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List

from dataclasses import replace

from src.ai_agent.focus_planner import build_daily_focus_plan
from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    UMPVerdict,
)
from src.ai_agent.ump import UMPConfig, evaluate_single_stock_guards
from src.backtest.position_sizer import (
    calc_sell_fee,
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from src.config import AppSettings, get_settings
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.factors.filters import BaseFilterConfig
from src.data.market_regime import load_safe_market_regime
from src.data.normalizer import normalize_symbol
from src.web.service import DashboardService

TZ_SH = timezone(timedelta(hours=8))
SERVER_INFO = {
    "name": "a-share-quant",
    "version": "1.0.0",
}
PROTOCOL_VERSION = "2024-11-05"


def _tool_definitions() -> List[Dict[str, Any]]:
    """返回统一暴露给大模型客户端的 11 个 MCP 工具 Schema 清单（实盘账本严格只读）。"""
    return [
        # --- 兼容既有 9 个核心工具 ---
        {
            "name": "get_market_regime",
            "description": "获取五大宽基（沪深300/上证/深成指/创业板/中证500）MA20 站上家数、普涨高潮预警与绿/黄/红大盘总仓门控。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "trade_date": {
                        "type": "string",
                        "description": "可选历史截断日 YYYY-MM-DD（传入历史日期时自动零前视离线重算）。",
                    },
                    "offline": {
                        "type": "boolean",
                        "description": "是否仅用本地宽基 Parquet 离线计算，默认 false。",
                    },
                },
            },
        },
        {
            "name": "analyze_stock_quant",
            "description": "对单只 A 股执行全自动量化体检：多源日线/估值/盘口快照、四维强动量分、210 日归一化 CYQ、czsc==1.0.2 多周期缠论买卖点、通达信扫雷红黄牌、2 万元单票满仓手数与 Fact-Check 硬风控护栏。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，如 600487.SH 或 600487"},
                    "external_score_30": {"type": "number", "description": "可选：AI 评估的外围因子得分(0-30，透传留痕)"},
                    "is_intraday": {"type": "boolean", "description": "是否为盘中实时分析模式（开启盘中口径隔离警示）"},
                    "refresh": {"type": "boolean", "description": "是否在线拉取最新行情与估值快照，默认 true"},
                    "include_mine": {"type": "boolean", "description": "是否执行通达信扫雷排雷，默认 true"},
                    "strategy_track": {
                        "type": "string",
                        "enum": ["v2_trend", "burst_swing"],
                        "description": "可选策略轨道：v2_trend=稳健趋势低换手 / burst_swing=短线爆发波段",
                    },
                },
                "required": ["code"],
            },
        },
        {
            "name": "screen_stocks_batch",
            "description": "对一组股票代码批量执行量化体检与 Fact-Check 硬风控筛选，自动分流至主线强攻候选池、观察池与回避清单。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "股票代码列表，如 ['600487.SH', '002156.SZ']",
                    },
                    "refresh": {"type": "boolean", "description": "是否在线拉取最新数据，默认 true"},
                    "include_mine": {"type": "boolean", "description": "是否执行通达信扫雷，默认 true"},
                    "strategy_track": {
                        "type": "string",
                        "enum": ["v2_trend", "burst_swing"],
                        "description": "可选批量体检策略轨道：v2_trend / burst_swing",
                    },
                },
                "required": ["codes"],
            },
        },
        {
            "name": "render_stock_chart",
            "description": "生成 100% 离线可用的 lightweight-charts 交互式缠论复盘图，支持叠加一/二/三类买卖点、AI 确认价位线/建议卡片与自定义日期 K 线标注。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码"},
                    "name": {"type": "string", "description": "可选：股票名称"},
                    "as_of_date": {"type": "string", "description": "可选：历史截断日期 YYYY-MM-DD"},
                    "stop_loss": {"type": "number", "description": "可选：AI 确认硬止损位"},
                    "support": {"type": "number", "description": "可选：AI 确认支撑位"},
                    "resistance": {"type": "number", "description": "可选：AI 确认压力位"},
                    "buy_price": {"type": "number", "description": "可选：AI 确认参考买点价位"},
                    "reduce_price": {"type": "number", "description": "可选：AI 确认参考减仓/止盈价位"},
                    "advice_summary": {"type": "string", "description": "可选：AI 确认一句话操作定调"},
                    "buy_plan": {"type": "string", "description": "可选：AI 确认买点执行剧本"},
                    "reduce_plan": {"type": "string", "description": "可选：AI 确认减仓/止盈节奏建议"},
                    "stop_loss_rule": {"type": "string", "description": "可选：AI 确认止损防守纪律"},
                    "custom_markers": {
                        "type": "array",
                        "description": "可选：AI 在指定交易日 K 线上叠加的自定义确认标注列表",
                        "items": {
                            "type": "object",
                            "properties": {
                                "date": {"type": "string", "description": "交易日 YYYY-MM-DD"},
                                "label": {"type": "string", "description": "简短标注文字，如 AI确认三买"},
                                "kind": {"type": "string", "enum": ["buy", "sell", "note"], "description": "标注类型"},
                                "price": {"type": "number", "description": "可选：参考价格"},
                                "reason": {"type": "string", "description": "可选：判定说明"},
                            },
                            "required": ["date", "label"],
                        },
                    },
                    "refresh": {"type": "boolean", "description": "是否刷新最新行情，默认 false 优先读本地 Parquet"},
                },
                "required": ["code"],
            },
        },
        {
            "name": "scan_limit_up_today",
            "description": "扫描全市场沪深主板非 ST 涨停池，按 40 日实证反量化模型自动过滤四大死亡雷区并筛选 M1/M2/M3 独立观察雷达池（附 2 万元单票满仓手数与大盘门控）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "trade_date": {"type": "string", "description": "可选交易日 YYYY-MM-DD，默认最新有效交易日"},
                    "max_stocks": {"type": "integer", "description": "最多拉取 K 线的主板涨停家数上限，默认 80"},
                },
            },
        },
        {
            "name": "check_position_sizing",
            "description": "自动读取根目录共享 portfolio.md 实盘资产与持仓，严格按 2 万元单票终态满仓（MAX_HOLDINGS=1）与统一费率（5 元最低佣金 + 过户费 + 卖出印花税）测算可买整百股数、两段式右侧建仓拆解（底仓试错 + 右侧浮盈确认加仓 + 1 手自动降级 + 加仓后上移止损）、资金利用率与盈亏比。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "拟买入股票代码"},
                    "buy_price": {"type": "number", "description": "计划买入价（元）"},
                    "stop_loss": {"type": "number", "description": "硬止损价（元，须低于 buy_price）"},
                    "target_price": {"type": "number", "description": "可选：第一止盈目标价（元）"},
                    "regime": {"type": "string", "enum": ["strong", "neutral", "weak"], "description": "当前大盘环境等级"},
                    "entry_mode": {
                        "type": "string",
                        "enum": ["two_stage_right_side", "single_shot"],
                        "description": "可选建仓模式：默认 two_stage_right_side（两段式右侧建仓）/ single_shot（一次性满仓）",
                    },
                    "is_limit_up_trial": {"type": "boolean", "description": "保留兼容参数（单票满仓模式下仅做观察标注，不拆分 20% 碎仓）"},
                },
                "required": ["code", "buy_price", "stop_loss"],
            },
        },
        {
            "name": "get_portfolio_status",
            "description": "读取根目录共享 portfolio.md 最新实盘总资产、可用现金及持仓明细（可选按 Fuyao 实时行情刷新市值与浮盈亏）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "refresh_quotes": {"type": "boolean", "description": "是否在线拉取 Fuyao 实时行情估值，默认 false"},
                },
            },
        },
        {
            "name": "track_recommendations",
            "description": "管理 SQLite 真实推荐追踪闭环：list 列出最新推荐、record 写入新推荐锚点、evaluate 核算短线 T+3（固定主轨 -5% 硬止损）与收盘版 Hybrid V2（次轨）扣费胜率及超额收益。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "record", "evaluate"], "description": "操作类型"},
                    "code": {"type": "string", "description": "record 时必填：股票代码"},
                    "name": {"type": "string", "description": "股票名称"},
                    "track": {"type": "string", "description": "入场形态分类，如 breakout_follow / intraday_pullback / limit_up_relay"},
                    "strategy_track": {
                        "type": "string",
                        "enum": ["v2_trend", "burst_swing", "limit_up_relay"],
                        "description": "策略轨道标记（决定留痕时的止盈止损契约与回测分桶，默认 v2_trend）",
                    },
                    "trigger_price": {"type": "number", "description": "参考触发/收盘价"},
                    "stop_loss": {"type": "number", "description": "硬止损价"},
                    "target_price": {"type": "number", "description": "第一止盈/压力价"},
                    "score": {"type": "number", "description": "综合评分（0-100）"},
                    "notes": {"type": "string", "description": "核心逻辑与触发条件说明"},
                    "entry_mode": {"type": "string", "enum": ["next_open", "as_of_close"], "description": "evaluate 时成交口径"},
                    "include_mock": {"type": "boolean", "description": "list/evaluate 时是否包含 Mock 记录，默认 false"},
                    "as_of_date": {"type": "string", "description": "可选评估日 YYYY-MM-DD"},
                },
                "required": ["action"],
            },
        },
        {
            "name": "cleanup_old_data",
            "description": "按日期安全清理过期的按日缓存与历史复盘 HTML 图（严格保护 Parquet 真实行情与 SQLite 真实推荐记录）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "keep_trading_days": {"type": "integer", "description": "保留最近图表天数，默认 3"},
                    "keep_cache_days": {"type": "integer", "description": "保留最近接口缓存天数，默认同 keep_trading_days"},
                    "clear_mock_recs": {"type": "boolean", "description": "是否同时清除 is_mock=1 演练记录，默认 false"},
                },
            },
        },
        # --- fusion_quant 融合专属 2 个只读分析工具 ---
        {
            "name": "run_funnel_screening",
            "description": "基于本地沪深主板 Parquet 仓运行 V2_TREND 趋势低换手硬门控（剔除当日涨停/天量换手>14%/乖离>8%）与四维趋势漏斗（35%双强趋势RPS20+RPS60+30%低换手控盘蓄势+20%缠论二三买加权+15%归一化CYQ），输出 Top N 候选与扫雷拦截摘要。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "as_of_date": {"type": "string", "description": "可选历史截断日 YYYY-MM-DD（防未来函数）"},
                    "top_n": {"type": "integer", "description": "输出候选数量上限，默认 20"},
                    "offline": {"type": "boolean", "description": "是否纯离线使用本地缓存运行，默认 true"},
                    "export_charts": {"type": "integer", "description": "为前 N 只候选自动导出离线缠论图，默认 0"},
                    "strategy_version": {
                        "type": "string",
                        "enum": ["v2_trend", "burst_swing", "both"],
                        "description": "选股漏斗策略版本，默认 v2_trend；both 同时执行稳健与爆发双池",
                    },
                },
            },
        },
        {
            "name": "get_backtest_report",
            "description": "单次扫描返回固定 T+3(-5%硬止损) 主轨、短线 T+1/2/3/5 与收盘版 Hybrid V2 次轨扣费回测汇总及逐笔明细（相对沪深 300 超额）。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entry_mode": {"type": "string", "enum": ["next_open", "as_of_close"], "description": "成交口径，默认 next_open"},
                    "include_mock": {"type": "boolean", "description": "是否包含 Mock 演练记录，默认 false"},
                    "prompt_hash": {"type": "string", "description": "可选按 Prompt 模板哈希过滤"},
                    "as_of_date": {"type": "string", "description": "可选按单日评估日过滤"},
                },
            },
        },
    ]


class FusionQuantMcpAdapter:
    """将统一 MCP 工具调用适配到 fusion_quant 核心服务层与确定性量化引擎。"""

    def __init__(
        self,
        settings: AppSettings | None = None,
        service: DashboardService | None = None,
        ump_config: UMPConfig | None = None,
    ) -> None:
        self.settings = settings or (service.settings if service is not None else get_settings())
        self.settings.ensure_directories()
        self.service = service or DashboardService(settings=self.settings)
        self.ump_config = ump_config or UMPConfig(
            mine_veto_score=float(self.settings.min_tdx_safe_score),
        )

    def get_market_regime(self, trade_date: str | None = None, offline: bool = False) -> Dict[str, Any]:
        """测定五大宽基大盘环境；传入历史日期时自动走防未来函数离线重算。"""
        today_str = datetime.now(TZ_SH).strftime("%Y-%m-%d")
        eff_dt = (trade_date or "").strip()[:10]
        if eff_dt and eff_dt < today_str:
            res = (
                load_safe_market_regime(
                    data_store_dir=self.settings.data_store_dir,
                    as_of_date=eff_dt,
                    benchmark_store=self.service.bench_store,
                )
                or {
                    "status": "unavailable",
                    "level": "neutral",
                    "color": "yellow",
                    "label": "本地宽基不足",
                    "as_of_date": eff_dt,
                    "above_ma20_count": 0,
                    "valid_indices": 0,
                }
            )
        else:
            res = self.service.refresh_market_regime(offline=bool(offline))
        level = str(res.get("level") or "neutral")
        return {
            **res,
            "regime": level,
            "allow_breakout_chase": level == "strong" and not bool(res.get("is_climax_day", False)),
        }

    def analyze_stock_quant(
        self,
        code: str,
        external_score_30: float | None = None,
        is_intraday: bool = False,
        refresh: bool = True,
        include_mine: bool = True,
        strategy_track: str | None = None,
    ) -> Dict[str, Any]:
        """执行单股全量量化体检，并复用 UMP 单一真相源评估 Fact-Check 护栏与定性。"""
        eff_track = (strategy_track or "").strip().lower() or None
        checkup = self.service.run_stock_checkup(
            symbol=code,
            refresh=bool(refresh),
            include_mine=bool(include_mine),
            strategy_track=eff_track,
        )
        fac = checkup.get("factors") or {}
        mine = checkup.get("mine_clearance") or {}
        resolved_track = eff_track or str(checkup.get("strategy_track") or checkup.get("strategy_version") or "v2_trend").strip().lower()
        guard = evaluate_single_stock_guards(
            latest_close=float(checkup.get("latest_close") or 0.0),
            quant_score=float(checkup.get("quant_score") or 0.0),
            median_amount_20d=float(fac.get("median_amount_20d") or 0.0),
            bias_ma5_pct=float(fac.get("bias_ma5_pct") or 0.0),
            latest_turnover=fac.get("latest_turnover"),
            pct_chg_1d=checkup.get("pct_chg_1d"),
            close_strength=fac.get("close_strength"),
            mine_clearance=mine,
            financial=checkup.get("financial"),
            is_intraday=bool(is_intraday),
            max_stock_price=float(self.settings.max_stock_price),
            min_median_amount_20d=float(self.settings.min_median_amount_20d),
            ump_config=self.ump_config,
            strategy_track=resolved_track,
        )

        out = {
            **checkup,
            "code": checkup["symbol"],
            "strategy_track": resolved_track,
            "category": guard.category,
            "external_score_30": external_score_30,
            "is_intraday": bool(is_intraday),
            "fact_check": guard.to_fact_check_dict(),
        }
        return out

    def screen_stocks_batch(
        self,
        codes: List[str],
        refresh: bool = True,
        include_mine: bool = True,
        strategy_track: str | None = None,
    ) -> Dict[str, Any]:
        """批量量化体检并按 fusion_quant 激进四维分与硬护栏分流（支持 v2_trend / burst_swing）。"""
        track_attack: List[Dict[str, Any]] = []
        track_watch: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []

        for raw in codes:
            try:
                item = self.analyze_stock_quant(
                    code=str(raw),
                    refresh=bool(refresh),
                    include_mine=bool(include_mine),
                    strategy_track=strategy_track,
                )
            except Exception as exc:
                errors.append({"code": str(raw), "error": str(exc)})
                continue

            fin = item.get("financial")
            fin_summary = (
                {
                    "report": fin.get("report"),
                    "report_label": fin.get("report_label"),
                    "revenue_yoy_pct": fin.get("revenue_yoy_pct"),
                    "net_profit_yoy_pct": fin.get("net_profit_yoy_pct"),
                    "roe_deduct_pct": fin.get("roe_deduct_pct"),
                    "gross_margin_pct": fin.get("gross_margin_pct"),
                    "debt_to_asset_pct": fin.get("debt_to_asset_pct"),
                    "is_loss": fin.get("is_loss"),
                    "risk_flags": fin.get("risk_flags") or [],
                }
                if isinstance(fin, dict)
                else None
            )
            compact = {
                "symbol": item["symbol"],
                "code": item["symbol"],
                "name": item.get("name"),
                "as_of_date": item.get("as_of_date"),
                "latest_close": item.get("latest_close"),
                "pct_chg_1d": item.get("pct_chg_1d"),
                "strategy_version": item.get("strategy_version"),
                "strategy_track": item.get("strategy_track"),
                "v2_trend_qualified": item.get("v2_trend_qualified"),
                "v2_reject_reasons": item.get("v2_reject_reasons"),
                "quant_score": item.get("quant_score"),
                "scores": item.get("scores"),
                "category": item.get("category"),
                "position_plan": item.get("position_plan"),
                "key_price_levels": item.get("key_price_levels"),
                "financial_summary": fin_summary,
                "fact_check": item.get("fact_check"),
                "chart_url": item.get("chart_url"),
            }
            if not item["fact_check"]["passed_hard_guards"]:
                rejected.append(compact)
            elif float(item.get("quant_score") or 0.0) >= 65.0:
                track_attack.append(compact)
            else:
                track_watch.append(compact)

        track_attack.sort(key=lambda x: float(x.get("quant_score") or 0.0), reverse=True)
        track_watch.sort(key=lambda x: float(x.get("quant_score") or 0.0), reverse=True)
        return {
            "total_scanned": len(codes),
            "track_short": track_attack[:10],
            "track_attack": track_attack[:10],
            "track_reversal": track_watch[:10],
            "track_watch": track_watch[:10],
            "rejected": rejected,
            "errors": errors,
        }

    def check_position_sizing(
        self,
        code: str,
        buy_price: float,
        stop_loss: float,
        target_price: float | None = None,
        regime: str = "neutral",
        entry_mode: str | None = None,
        is_limit_up_trial: bool = False,
    ) -> Dict[str, Any]:
        """基于共享 portfolio.md 与 2 万元主板单票满仓（MAX=1）统一费率模型测算精确手数与风险。"""
        norm_sym = normalize_symbol(code)
        buy_px = float(buy_price)
        sl_px = float(stop_loss)
        if buy_px <= 0:
            raise ValueError(f"计划买入价必须大于 0，当前收到: {buy_price}")
        if sl_px <= 0 or sl_px >= buy_px:
            raise ValueError(f"硬止损价 ({sl_px}) 必须大于 0 且严格低于计划买入价 ({buy_px})")

        pf = self.service.get_portfolio(refresh_quotes=False)
        summary = pf.get("summary") or {}
        holdings = pf.get("holdings") or []
        available_cash = float(summary.get("available_cash") or 0.0)
        total_asset = float(summary.get("total_assets") or summary.get("total_asset") or self.settings.account_capital)
        rcfg = self.settings.small_cap_risk

        notes: List[str] = []
        clean_regime = str(regime or "neutral").strip().lower()
        existing_other = [h for h in holdings if h.get("symbol") != norm_sym and int(h.get("shares") or 0) > 0]

        if is_limit_up_trial:
            notes.append("当前采用 2 万元主板单票满仓单吊模式（MAX_HOLDINGS=1），打板信号沿用单票满仓口径，不拆分 20% 碎仓。")

        blocked = False
        if clean_regime == "weak":
            blocked = True
            notes.append("🔴 大盘处于红灯弱市（weak）：大盘总闸门要求 100% 空仓观望，建议可买股数为 0。")
        if existing_other:
            blocked = True
            held_syms = "、".join(str(h.get("symbol")) for h in existing_other)
            notes.append(f"⛔ 违反单票满仓约束（MAX_HOLDINGS=1）：当前已持有 {held_syms}，未清仓前禁止新开第二只票。")

        eff_entry_mode = (
            str(entry_mode).strip().lower()
            if entry_mode and str(entry_mode).strip().lower() in ("two_stage_right_side", "single_shot")
            else rcfg.entry_sizing_mode
        )
        if blocked:
            suggested_shares = 0
            eff_rcfg = rcfg.model_copy(update={"account_capital": max(available_cash, 1.0), "entry_sizing_mode": eff_entry_mode})
            pos_plan = calculate_single_stock_position(buy_px, eff_rcfg)
            staged_plan_dict = calculate_staged_position_plan(buy_px, eff_rcfg, stop_loss_price=sl_px).model_dump()
            staged_plan_dict.update({"initial_shares": 0, "addon_shares": 0, "total_target_shares": 0, "note": "当前已被大盘红灯或已有持仓红线拦截，建议股数为 0。"})
            buy_amount = 0.0
            buy_fee = 0.0
            roundtrip_fee = 0.0
            roundtrip_breakeven_pct = pos_plan.roundtrip_breakeven_pct
        else:
            budget = available_cash if available_cash > 0 else float(rcfg.account_capital)
            eff_rcfg = rcfg.model_copy(update={"account_capital": budget, "entry_sizing_mode": eff_entry_mode})
            pos_plan = calculate_single_stock_position(buy_px, eff_rcfg)
            staged_plan_obj = calculate_staged_position_plan(buy_px, eff_rcfg, stop_loss_price=sl_px)
            staged_plan_dict = staged_plan_obj.model_dump()
            suggested_shares = int(pos_plan.shares)
            buy_amount = float(pos_plan.buy_amount)
            buy_fee = float(pos_plan.buy_fee)
            roundtrip_fee = round(buy_fee + calc_sell_fee(buy_amount, eff_rcfg), 2) if suggested_shares > 0 else 0.0
            roundtrip_breakeven_pct = float(pos_plan.roundtrip_breakeven_pct)
            if suggested_shares < 100:
                notes.append(f"可用资金 {budget:.2f} 元不足买入 1 手（100 股含费需 > {buy_px * 100 + rcfg.min_commission:.2f} 元）。")
            elif pos_plan.low_utilization_warning:
                notes.append(f"半仓警戒：资金利用率 {pos_plan.capital_utilization_pct * 100:.1f}% < 75%，请评估弹性能否覆盖固定摩擦。")
            if staged_plan_obj.note:
                notes.append(staged_plan_obj.note)

        stop_loss_pct = round((sl_px - buy_px) / buy_px * 100.0, 2)
        if stop_loss_pct < rcfg.hard_stop_loss_pct * 100.0 - 0.05:
            notes.append(
                f"止损幅度 {stop_loss_pct:.2f}% 宽于阶段一机械硬止损红线 {rcfg.hard_stop_loss_pct * 100:.1f}%，建议上移硬止损位。"
            )

        max_loss_yuan = round((buy_px - sl_px) * suggested_shares + roundtrip_fee, 2) if suggested_shares > 0 else 0.0
        max_loss_pct_asset = round(max_loss_yuan / max(total_asset, 1.0) * 100.0, 2)
        risk_reward_ratio = (
            round((float(target_price) - buy_px) / (buy_px - sl_px), 2)
            if target_price is not None and float(target_price) > buy_px
            else None
        )
        return {
            "symbol": norm_sym,
            "code": norm_sym,
            "regime": clean_regime,
            "max_holdings": rcfg.max_holdings,
            "total_asset": round(total_asset, 2),
            "available_cash": round(available_cash, 2),
            "buy_price": round(buy_px, 3),
            "stop_loss": round(sl_px, 3),
            "stop_loss_pct": stop_loss_pct,
            "target_price": round(float(target_price), 3) if target_price is not None else None,
            "risk_reward_ratio": risk_reward_ratio,
            "suggested_shares": suggested_shares,
            "buy_amount": round(buy_amount, 2),
            "buy_fee": round(buy_fee, 2),
            "estimated_roundtrip_fee": round(roundtrip_fee, 2),
            "roundtrip_breakeven_pct": round(roundtrip_breakeven_pct * 100.0, 3),
            "capital_utilization_pct": round((buy_amount + buy_fee) / max(total_asset, 1.0) * 100.0, 2) if suggested_shares > 0 else 0.0,
            "max_stop_loss_yuan": max_loss_yuan,
            "max_stop_loss_pct_asset": max_loss_pct_asset,
            "staged_entry": staged_plan_dict,
            "blocked": blocked,
            "notes": notes,
        }

    def track_recommendations(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """支持 list / record / evaluate，采用显式参数白名单防多余字段触发 TypeError。"""
        action = str(args.get("action") or "").strip().lower()
        include_mock = bool(args.get("include_mock", False))
        as_of_date = str(args.get("as_of_date") or "").strip() or None

        if action == "list":
            recs = self.service.rec_repo.list_recommendations(
                as_of_date=as_of_date,
                include_mock=include_mock,
            )
            return {
                "action": "list",
                "count": len(recs),
                "recommendations": [
                    {
                        "id": r["id"],
                        "as_of_date": r["as_of_date"],
                        "symbol": r["symbol"],
                        "stock_name": r["stock_name"],
                        "strategy_track": r.get("strategy_track", "v2_trend"),
                        "prompt_version": r.get("prompt_version"),
                        "final_rating": r["final_rating"],
                        "ump_status": r["ump_status"],
                        "ref_close_price": r["ref_close_price"],
                        "quant_score": r["quant_score"],
                        "ai_score": r["ai_score"],
                        "is_mock": r["is_mock"],
                        "created_at": r["created_at"],
                    }
                    for r in recs[:30]
                ],
            }

        if action == "evaluate":
            entry_mode = str(args.get("entry_mode") or self.settings.backtest_entry_mode or "next_open").strip()
            rep = self.service.get_backtest_report(
                entry_mode=entry_mode,
                include_mock=include_mock,
                as_of_date=as_of_date,
            )
            return {"action": "evaluate", **rep["summary"]}

        if action == "record":
            raw_code = str(args.get("code") or args.get("symbol") or "").strip()
            if not raw_code:
                raise ValueError("action='record' 时必须提供 code 参数")
            norm_sym = normalize_symbol(raw_code)
            now_sh = datetime.now(TZ_SH)
            eff_dt = as_of_date or now_sh.strftime("%Y-%m-%d")
            trigger_px = float(args.get("trigger_price") or 0.0)
            if trigger_px <= 0:
                bars = self.service.parquet_store.query_daily_bars(symbols=[norm_sym], as_of_date=eff_dt, include_turnover_rate=False)
                if not bars.empty:
                    trigger_px = float(bars.sort_values("dt").iloc[-1]["close"])
            if trigger_px <= 0:
                raise ValueError("action='record' 缺少有效 trigger_price 且本地无该股历史收盘价")

            sl_px = float(args.get("stop_loss") or round(trigger_px * (1.0 + self.settings.hard_stop_loss_pct), 2))
            tgt_px = float(args.get("target_price") or round(trigger_px * 1.12, 2))
            sup_px = min(round(trigger_px * 0.98, 2), tgt_px)
            score_val = max(0.0, min(100.0, float(args.get("score") or 75.0)))
            notes_txt = str(args.get("notes") or "MCP 手动登记跟踪计划").strip()
            conclusion_txt = notes_txt if len(notes_txt) >= 8 else f"{norm_sym} 跟踪计划：{notes_txt or 'MCP 手动确认登记'}"
            trigger_txt = notes_txt if len(notes_txt) >= 8 else f"{norm_sym} 触发条件：{notes_txt or '按确认价位择机执行'}"
            raw_track = str(args.get("track") or "intraday_pullback").strip()
            entry_mode = raw_track if raw_track in ("limit_up_relay", "breakout_follow", "intraday_pullback", "watch_only") else "intraday_pullback"
            raw_strat = str(args.get("strategy_track") or "").strip().lower()
            eff_strategy_track = (
                raw_strat
                if raw_strat in ("v2_trend", "burst_swing", "limit_up_relay")
                else "v2_trend"
            )
            is_burst_rec = eff_strategy_track in ("burst_swing", "limit_up_relay")
            eff_rcfg = (
                self.settings.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
                if is_burst_rec
                else self.settings.small_cap_risk
            )
            pos_plan = calculate_single_stock_position(trigger_px, eff_rcfg)
            staged_plan = calculate_staged_position_plan(trigger_px, eff_rcfg, stop_loss_price=sl_px)
            if pos_plan.shares < 100:
                entry_mode = "watch_only"
            is_watch = entry_mode == "watch_only"
            rating = "观望" if is_watch else ("强烈看多" if score_val >= 80.0 else "谨慎看多")
            trailing_txt = (
                "Momentum Ride：涨停/站稳 MA5 锁仓，-5%硬止损、冲高长上影滞涨、断板收阴、跌破 MA5 或高盈回撤 4.5% 即撤。"
                if is_burst_rec
                else "主轨：固定 T+3 收盘兑现 + 盘中 -5% 硬止损；次轨(收盘版 Hybrid V2)：收盘>=+8% 激活收盘<=+0.5% 保本，收盘>=+15% 切入 MA10 生命线 + 10% 回撤。"
            )
            dash = DecisionDashboardOutput.model_validate(
                {
                    "core_conclusion": conclusion_txt[:300],
                    "rating": rating,
                    "ai_score": score_val,
                    "catalysts": [conclusion_txt[:120]],
                    "risk_alerts": [f"严守硬止损位 {sl_px:.2f} 元与对应轨道退出纪律"],
                    "key_levels": {
                        "support_price": sup_px,
                        "resistance_price": max(tgt_px, sup_px),
                        "stop_loss_price": min(sl_px, max(tgt_px, sup_px)),
                    },
                    "t1_plan": {
                        "entry_mode": entry_mode,
                        "position_ratio": 0.0 if is_watch else 1.0,
                        "planned_shares": 0 if is_watch else int(pos_plan.shares),
                        "capital_utilization_pct": 0.0 if is_watch else float(pos_plan.capital_utilization_pct),
                        "trigger_condition": trigger_txt[:250],
                        "invalid_condition": f"有效跌破硬止损价 {sl_px:.2f} 元无条件放弃。",
                        "hard_stop_price": sl_px,
                        "trailing_stop_rule": trailing_txt,
                        "time_stop_days": int(self.settings.time_stop_days),
                        "staged_entry": {
                            "mode": staged_plan.mode,
                            "initial_ratio": 0.0 if is_watch else float(staged_plan.initial_ratio_actual),
                            "initial_shares": 0 if is_watch else int(staged_plan.initial_shares),
                            "addon_shares": 0 if is_watch else int(staged_plan.addon_shares),
                            "total_target_shares": 0 if is_watch else int(staged_plan.total_target_shares),
                            "fallback_single_shot": bool(staged_plan.fallback_single_shot),
                        },
                    },
                    "action_checklist": [
                        {"item": "单票满仓校验", "status": "pass", "detail": f"计划股数 {0 if is_watch else pos_plan.shares} 股"},
                        {"item": "止损纪律校验", "status": "pass", "detail": f"硬止损 {sl_px:.2f} 元"},
                    ],
                    "news_digest": "由 MCP track_recommendations(record) 登记留痕。",
                }
            )
            rec = AIDecisionRecord(
                run_id=f"mcp_{now_sh.strftime('%Y%m%d_%H%M%S')}",
                as_of_date=eff_dt,
                symbol=norm_sym,
                stock_name=str(args.get("name") or norm_sym),
                ref_close_price=trigger_px,
                quant_score=score_val,
                llm_rating=rating,
                final_rating=rating,
                ai_score=score_val,
                ump_verdict=UMPVerdict(
                    status="pass",
                    original_rating=rating,
                    final_rating=rating,
                    hits=[],
                    summary="MCP 手动确认登记",
                ),
                dashboard=dash,
                news_status="empty",
                news_count=0,
                model_name="mcp-manual-record",
                prompt_version="mcp_burst_track_v1" if is_burst_rec else "mcp_track_v1",
                prompt_hash="mcp_burst_record_v1" if is_burst_rec else "mcp_manual_record_v1",
                is_mock=False,
                strategy_track=eff_strategy_track,
                created_at=now_sh.isoformat(timespec="seconds"),
            )
            ids = self.service.rec_repo.save_recommendations([rec])
            return {
                "action": "record",
                "status": "saved",
                "rec_id": ids[0] if ids else None,
                "as_of_date": eff_dt,
                "symbol": norm_sym,
                "strategy_track": eff_strategy_track,
                "final_rating": rating,
                "trigger_price": trigger_px,
                "stop_loss": sl_px,
            }

        raise ValueError(f"不支持的 action: {action!r}，仅允许 'list' / 'record' / 'evaluate'")

    def run_funnel_screening(
        self,
        as_of_date: str | None = None,
        top_n: int = 20,
        offline: bool = True,
        export_charts: int = 0,
        strategy_version: str = "v2_trend",
    ) -> Dict[str, Any]:
        """运行本地沪深主板四维漏斗（支持 v2_trend / burst_swing / both）并脱水返回结果。"""
        eff_ver = str(strategy_version or "v2_trend").strip().lower()
        cutoff = (as_of_date or "").strip() or None
        n_lim = max(1, min(50, int(top_n)))
        ch_lim = max(0, min(10, int(export_charts)))

        def _compact_cands(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                {
                    "symbol": c["symbol"],
                    "name": c.get("name"),
                    "latest_close": c.get("latest_close"),
                    "pct_chg_1d": c.get("pct_chg_1d"),
                    "final_score": c.get("final_score"),
                    "strategy_track": c.get("strategy_track", c.get("strategy_version", "v2_trend")),
                    "main_concept": c.get("main_concept"),
                    "rps_20": c.get("rps_20"),
                    "rps_60": c.get("rps_60"),
                    "bias_ma5_pct": c.get("bias_ma5_pct"),
                    "latest_turnover": c.get("latest_turnover"),
                    "v2_trend_qualified": c.get("v2_trend_qualified"),
                    "burst_swing_qualified": c.get("burst_swing_qualified"),
                    "mine_risk_tier": (c.get("mine_clearance") or {}).get("risk_tier"),
                    "position_plan": c.get("position_plan"),
                    "chart_path": c.get("chart_path"),
                }
                for c in (cands or [])
            ]

        if eff_ver == "burst_swing":
            burst_base = replace(BaseFilterConfig.from_settings(self.settings), strategy_version="burst_swing", enable_v2_trend_gate=False)
            res = run_screening_funnel(
                settings=self.settings,
                config=FunnelConfig(
                    as_of_date=cutoff, final_top_n=n_lim, export_charts_top_n=ch_lim,
                    offline=bool(offline), enable_mainline_top10=False,
                    base_filter=burst_base, burst_filter=self.settings.burst_swing_filter, strategy_version="burst_swing",
                ),
            )
            v2_cands: List[Dict[str, Any]] = []
            burst_cands = list(res.get("candidates") or [])
        else:
            res = run_screening_funnel(
                settings=self.settings,
                config=FunnelConfig(as_of_date=cutoff, final_top_n=n_lim, export_charts_top_n=ch_lim, offline=bool(offline)),
            )
            v2_cands = list(res.get("candidates") or [])
            burst_cands = []
            if eff_ver == "both":
                burst_base = replace(BaseFilterConfig.from_settings(self.settings), strategy_version="burst_swing", enable_v2_trend_gate=False)
                b_res = run_screening_funnel(
                    settings=self.settings,
                    config=FunnelConfig(
                        as_of_date=cutoff, final_top_n=n_lim, export_charts_top_n=0,
                        offline=bool(offline), enable_mainline_top10=False,
                        base_filter=burst_base, burst_filter=self.settings.burst_swing_filter, strategy_version="burst_swing",
                    ),
                )
                burst_cands = list(b_res.get("candidates") or [])
                burst_stats = b_res.get("funnel_stats") or {}
            else:
                burst_stats = {}

        funnel_stats = res.get("funnel_stats") or {}
        focus_preview: Dict[str, Any] = {}
        try:
            fp = build_daily_focus_plan(
                settings=self.settings,
                as_of_date=res.get("as_of_date") or res.get("market_latest_date"),
                v2_candidates=v2_cands,
                burst_candidates=burst_cands if (burst_cands or eff_ver in ("burst_swing", "both")) else None,
                repository=self.service.rec_repo,
                app_sqlite=self.service.app_sqlite,
                source="rule_auto",
                save_to_disk=False,
            )
            focus_preview = {
                "plan_date": fp.plan_date,
                "account_mode": fp.account_snapshot.account_mode,
                "macro_brief": fp.macro_brief,
                "pool_funnel_stats": fp.pool_funnel_stats,
                "picks": [
                    {
                        "rank": p.rank,
                        "tier_label": p.tier_label,
                        "symbol": p.symbol,
                        "name": p.name,
                        "strategy_track": p.strategy_track,
                        "pool_sources": p.pool_sources,
                        "latest_close": p.latest_close,
                        "financial_brief": p.financial_brief,
                        "initial_shares": (p.staged_position or {}).get("initial_shares", 0),
                        "addon_shares": (p.staged_position or {}).get("addon_shares", 0),
                        "fallback_single_shot": bool((p.staged_position or {}).get("fallback_single_shot", False)),
                    }
                    for p in fp.focus_picks
                ],
                "eliminated_count": len(fp.eliminated_warnings),
            }
        except Exception:
            focus_preview = {}

        primary_cands = burst_cands if eff_ver == "burst_swing" else v2_cands
        out_payload: Dict[str, Any] = {
            "strategy_version": eff_ver,
            "as_of_date": res.get("as_of_date"),
            "market_latest_date": res.get("market_latest_date"),
            "stats": funnel_stats,
            "funnel_stats": funnel_stats,
            "hot_concepts_top15": res.get("hot_concepts_top15") or [],
            "focus_plan_preview": focus_preview,
            "candidates": _compact_cands(primary_cands),
        }
        if eff_ver == "both":
            out_payload["burst_stats"] = burst_stats
            out_payload["burst_candidates"] = _compact_cands(burst_cands)
        return out_payload


class StdioMcpServer:
    """纯标准库零依赖 JSON-RPC 2.0 over stdio 服务端。"""

    def __init__(self, adapter: FusionQuantMcpAdapter | None = None) -> None:
        self.adapter = adapter or FusionQuantMcpAdapter()
        svc = self.adapter.service
        self.handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            # 兼容既有 9 工具
            "get_market_regime": lambda args: self.adapter.get_market_regime(
                trade_date=args.get("trade_date"),
                offline=bool(args.get("offline", False)),
            ),
            "analyze_stock_quant": lambda args: self.adapter.analyze_stock_quant(
                code=args["code"],
                external_score_30=float(args["external_score_30"]) if args.get("external_score_30") is not None else None,
                is_intraday=bool(args.get("is_intraday", False)),
                refresh=bool(args.get("refresh", True)),
                include_mine=bool(args.get("include_mine", True)),
                strategy_track=args.get("strategy_track"),
            ),
            "screen_stocks_batch": lambda args: self.adapter.screen_stocks_batch(
                codes=list(args["codes"]),
                refresh=bool(args.get("refresh", True)),
                include_mine=bool(args.get("include_mine", True)),
                strategy_track=args.get("strategy_track"),
            ),
            "render_stock_chart": lambda args: svc.render_custom_stock_chart(
                symbol=args["code"],
                name=args.get("name"),
                as_of_date=args.get("as_of_date"),
                stop_loss=float(args["stop_loss"]) if args.get("stop_loss") is not None else None,
                support=float(args["support"]) if args.get("support") is not None else None,
                resistance=float(args["resistance"]) if args.get("resistance") is not None else None,
                buy_price=float(args["buy_price"]) if args.get("buy_price") is not None else None,
                reduce_price=float(args["reduce_price"]) if args.get("reduce_price") is not None else None,
                advice_summary=args.get("advice_summary"),
                buy_plan=args.get("buy_plan"),
                reduce_plan=args.get("reduce_plan"),
                stop_loss_rule=args.get("stop_loss_rule"),
                custom_markers=args.get("custom_markers"),
                refresh=bool(args.get("refresh", False)),
            ),
            "scan_limit_up_today": lambda args: svc.scan_limit_up_radar(
                trade_date=args.get("trade_date"),
                max_stocks=int(args.get("max_stocks", 80)),
            ),
            "check_position_sizing": lambda args: self.adapter.check_position_sizing(
                code=args["code"],
                buy_price=float(args["buy_price"]),
                stop_loss=float(args["stop_loss"]),
                target_price=float(args["target_price"]) if args.get("target_price") is not None else None,
                regime=str(args.get("regime") or "neutral"),
                entry_mode=args.get("entry_mode"),
                is_limit_up_trial=bool(args.get("is_limit_up_trial", False)),
            ),
            "get_portfolio_status": lambda args: svc.get_portfolio(
                refresh_quotes=bool(args.get("refresh_quotes", False)),
            ),
            "track_recommendations": lambda args: self.adapter.track_recommendations(args),
            "cleanup_old_data": lambda args: svc.cleanup_history(
                keep_chart_days=int(args["keep_trading_days"]) if args.get("keep_trading_days") is not None else 3,
                keep_cache_days=int(args["keep_cache_days"])
                if args.get("keep_cache_days") is not None
                else (int(args["keep_trading_days"]) if args.get("keep_trading_days") is not None else 3),
                clear_mock_recs=bool(args.get("clear_mock_recs", False)),
            ),
            # fusion_quant 融合专属 2 工具（实盘账本严格只读，不暴露写账本工具）
            "run_funnel_screening": lambda args: self.adapter.run_funnel_screening(
                as_of_date=args.get("as_of_date"),
                top_n=int(args.get("top_n", 20)),
                offline=bool(args.get("offline", True)),
                export_charts=int(args.get("export_charts", 0)),
                strategy_version=str(args.get("strategy_version") or "v2_trend"),
            ),
            "get_backtest_report": lambda args: svc.get_backtest_report(
                entry_mode=str(args.get("entry_mode") or self.adapter.settings.backtest_entry_mode or "next_open"),
                include_mock=bool(args.get("include_mock", False)),
                prompt_hash=args.get("prompt_hash"),
                as_of_date=args.get("as_of_date"),
            ),
        }

    def handle_request(self, req: Dict[str, Any]) -> Dict[str, Any] | None:
        """处理单条 JSON-RPC 2.0 请求，通知类消息返回 None。"""
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tool_definitions()}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            fn = self.handlers.get(tool_name)
            if not fn:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"未知工具: {tool_name}"},
                }
            try:
                # 执行工具期间将任意意外 stdout print 重定向至 stderr，严防污染 JSON-RPC 协议流
                with contextlib.redirect_stdout(sys.stderr):
                    res = fn(tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2, default=str)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"工具执行失败: {exc}\n{traceback.format_exc()}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"不支持的方法: {method}"},
        }

    def run_stdio(self) -> None:
        """循环监听 stdin 的换行分隔 JSON-RPC 2.0 消息，强制 UTF-8 输出。"""
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")

        proto_out = sys.stdout
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"JSON解析失败: {exc}"}}
                proto_out.write(json.dumps(err, ensure_ascii=False) + "\n")
                proto_out.flush()
                continue

            resp = self.handle_request(req)
            if resp is not None:
                proto_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
                proto_out.flush()


def main() -> None:
    """MCP 服务主入口：强制全部日志输出到 stderr，保护 stdout 专用于 JSON-RPC 帧。"""
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    StdioMcpServer().run_stdio()


if __name__ == "__main__":
    main()
