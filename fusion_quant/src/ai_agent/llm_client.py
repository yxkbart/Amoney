"""OpenAI 兼容大模型客户端与 --mock-llm 零费用激进演练客户端（强制 Pydantic Schema 校验）。"""

from __future__ import annotations

import json
import logging
import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from pydantic import ValidationError

from src.backtest.position_sizer import calculate_single_stock_position
from src.config import SmallCapRiskConfig

from .schemas import DecisionDashboardOutput, NewsBundle, RatingLiteral, T1EntryModeLiteral

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> str:
    """从大模型返回文本中提取合法的单个 JSON 对象字符串（兼容代码块与前后解释文本）。"""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("大模型返回内容为空")

    fenced = _CODE_FENCE_RE.search(text)
    if fenced:
        return fenced.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def parse_and_validate_dashboard(raw_text: str) -> DecisionDashboardOutput:
    """将大模型原始输出解析并强制通过 DecisionDashboardOutput Pydantic 校验。"""
    json_str = extract_json_object(raw_text)
    payload = json.loads(json_str)
    if not isinstance(payload, dict):
        raise ValueError("LLM 输出必须是 JSON 对象")
    return DecisionDashboardOutput.model_validate(payload)


class BaseLLMClient(ABC):
    """决策大模型抽象基类。"""

    model_name: str = "base"
    is_mock: bool = False

    @abstractmethod
    def generate_decision(
        self,
        candidate: Dict[str, Any],
        news_bundle: NewsBundle,
        messages: List[Dict[str, str]],
    ) -> DecisionDashboardOutput:
        """生成并通过 Pydantic 校验的结构化决策仪表盘。"""


class OpenAICompatibleClient(BaseLLMClient):
    """
    基于标准 OpenAI SDK 的兼容客户端：
    支持 DeepSeek / Gemini (OpenAI 兼容端点) / 本地 Ollama 等，通过 .env 配置切换。
    """

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model_name: str,
        timeout_sec: float = 45.0,
        max_retries: int = 2,
        temperature: float = 0.2,
        client_override: Any | None = None,
    ) -> None:
        self.api_base = api_base.strip()
        self.api_key = api_key.strip()
        self.model_name = model_name.strip() or "deepseek-chat"
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.temperature = float(temperature)
        self.is_mock = False
        self._client_override = client_override

        if self._client_override is None and not self.api_key:
            raise ValueError(
                "未配置 LLM_API_KEY：请先在 .env 中设置密钥，或使用 --mock-llm 进入零费用演练模式"
            )

    def _get_client(self) -> Any:
        if self._client_override is not None:
            return self._client_override
        from openai import OpenAI

        return OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            timeout=self.timeout_sec,
        )

    def _call_chat_completion(self, client: Any, messages: List[Dict[str, str]]) -> str:
        """调用 OpenAI 兼容 chat.completions 接口（若后端不支持 json_object 则自动回退纯文本 JSON）。"""
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            err_msg = str(exc).lower()
            if "response_format" in err_msg or "json_object" in err_msg:
                kwargs.pop("response_format", None)
                resp = client.chat.completions.create(**kwargs)
            else:
                raise

        choices = getattr(resp, "choices", None) or []
        if not choices:
            raise RuntimeError("OpenAI 兼容接口未返回任何 choices")
        content = getattr(choices[0].message, "content", None)
        return str(content or "")

    def generate_decision(
        self,
        candidate: Dict[str, Any],
        news_bundle: NewsBundle,
        messages: List[Dict[str, str]],
    ) -> DecisionDashboardOutput:
        """请求大模型并强制执行 Pydantic 校验；遇到格式或 Schema 校验失败时自动携带报错重试。"""
        client = self._get_client()
        work_messages = [dict(m) for m in messages]
        last_err: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._call_chat_completion(client, work_messages)
                return parse_and_validate_dashboard(raw_text)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_err = exc
                logger.warning(
                    "LLM 输出 Pydantic 校验失败 (symbol=%s, 第 %d/%d 次): %s",
                    candidate.get("symbol"),
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt < self.max_retries:
                    work_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"你上一次返回的 JSON 未通过严格 Schema 校验，错误信息：{exc}。"
                                "请立即修正并仅输出合法的单个 JSON 对象，严禁包含分仓比例或额外字段。"
                            ),
                        }
                    )
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "LLM 接口调用异常 (symbol=%s, 第 %d/%d 次): %s",
                    candidate.get("symbol"),
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt >= self.max_retries:
                    break

        raise RuntimeError(
            f"LLM 生成决策仪表盘失败 (symbol={candidate.get('symbol')}, model={self.model_name}): {last_err}"
        ) from last_err


class MockLLMClient(BaseLLMClient):
    """
    --mock-llm 零费用演练与单测客户端（2 万元主板单票满仓激进模式）：
    不发起外部请求，基于 Phase 2 动量主线因子、position_sizer 单票满仓测算与截断新闻
    生成严格通过 DecisionDashboardOutput（含 T1ExecutionPlan）Schema 校验的 JSON。
    """

    def __init__(
        self,
        model_name: str = "mock-llm-v2",
        risk_cfg: SmallCapRiskConfig | None = None,
    ) -> None:
        self.model_name = model_name
        self.risk_cfg = risk_cfg or SmallCapRiskConfig()
        self.is_mock = True

    def generate_decision(
        self,
        candidate: Dict[str, Any],
        news_bundle: NewsBundle,
        messages: List[Dict[str, str]],
    ) -> DecisionDashboardOutput:
        rcfg = self.risk_cfg
        symbol = str(candidate.get("symbol") or "UNKNOWN")
        name = str(candidate.get("name") or symbol)
        close = float(candidate.get("latest_close") or 10.0)
        pct_1d = float(candidate.get("pct_chg_1d") or 0.0)
        final_score = float(candidate.get("final_score") or 50.0)

        factors = candidate.get("factors") or {}
        ma = factors.get("ma") or {}
        cyq = factors.get("cyq") or {}
        czsc = candidate.get("czsc") or {}
        daily_cz = czsc.get("daily") or {}
        mine = candidate.get("mine_clearance") or {}

        main_concept = str(candidate.get("main_concept") or factors.get("main_concept") or "非Top15主线")
        rps20 = float(candidate.get("rps_20") or factors.get("rps_20") or 50.0)
        avg_amp = float(candidate.get("avg_amplitude_20d") or factors.get("avg_amplitude_20d") or 0.04)
        avg_turn5 = float(candidate.get("avg_turnover_5d") or factors.get("avg_turnover_5d") or 0.04)
        latest_turn = float(candidate.get("latest_turnover") or factors.get("latest_turnover") or avg_turn5)
        vol_ratio_5_20 = float(candidate.get("vol_ratio_5_20") or factors.get("vol_ratio_5_20") or 1.2)
        close_strength = float(candidate.get("close_strength") or factors.get("close_strength") or 0.6)
        limit_up_20d = int(candidate.get("limit_up_count_20d") or factors.get("limit_up_count_20d") or 0)
        profit_pct = float(cyq.get("profit_ratio_pct") or 50.0)
        norm_conc = cyq.get("norm_concentration")
        daily_3d_flow = candidate.get("main_net_inflow_daily_3d") or []
        money_flow_degraded = len(daily_3d_flow) == 0 and not candidate.get("capital_flow_summary")

        # 2 万元单票满仓手数与硬止损价精确测算
        pos_plan = calculate_single_stock_position(close, rcfg)
        hard_stop = round(
            max(0.01, math.floor(close * (1.0 + rcfg.hard_stop_loss_pct) * 100.0) / 100.0),
            2,
        )

        # 基于激进量化综合分与资金可买性确定初步评级（独立 UMP 裁判器会在下游做陷阱复审）
        if pos_plan.shares < 100:
            rating: RatingLiteral = "观望"
        elif final_score >= 76.0:
            rating = "强烈看多"
        elif final_score >= 62.0:
            rating = "谨慎看多"
        elif final_score >= 48.0:
            rating = "观望"
        else:
            rating = "回避"

        ai_score = round(min(98.0, max(10.0, final_score * 0.95 + (2.0 if news_bundle.items else 0.0))), 2)

        ma5 = float(ma.get("MA5") or close * 0.96)
        support = round(max(0.01, min(close * 0.98, max(ma5, hard_stop))), 2)
        resistance = round(max(support * 1.05, close * 1.10), 2)
        stop_loss = min(hard_stop, resistance)

        trailing_rule = (
            f"主轨：固定 T+{rcfg.time_stop_days} 收盘兑现 + 盘中硬止损 {hard_stop:.2f} 元({rcfg.hard_stop_loss_pct * 100:.0f}%)；"
            f"次轨收盘版 Hybrid V2：收盘浮盈>={rcfg.hybrid_close_be_activate_pct * 100:.0f}%激活收盘+{rcfg.hybrid_close_be_floor_pct * 100:.1f}%保本，"
            f"收盘>={rcfg.trend_phase2_activate_pct * 100:.0f}%切入+{rcfg.trend_phase2_profit_floor_pct * 100:.0f}%底线、"
            f"收盘MA{rcfg.trend_ma_exit_window}与最高收盘回撤{rcfg.trend_trail_dd_pct * 100:.0f}%"
            f"（>={rcfg.trend_super_activate_pct * 100:.0f}%收紧至{rcfg.trend_super_trail_dd_pct * 100:.0f}%或阴破MA5）。"
        )

        if rating in ("观望", "回避") or pos_plan.shares < 100:
            entry_mode: T1EntryModeLiteral = "watch_only"
            t1_pos_ratio = 0.0
            t1_shares = 0
            t1_util = 0.0
            trigger_cond = (
                "当前暂不满足单票满仓出击门槛（或单手超出 2 万元上限），T+1 保持空仓观望。"
            )
            invalid_cond = "未出现主线共振放量转强前严禁盲目低吸或补仓。"
        else:
            t1_pos_ratio = 1.0
            t1_shares = pos_plan.shares
            t1_util = pos_plan.capital_utilization_pct
            if pct_1d >= 8.0 and close_strength >= 0.85:
                entry_mode = "limit_up_relay"
                trigger_cond = (
                    f"次日集合竞价高开 +1%~+4% 且开盘 15 分钟量能承接强势、站稳分时均价线，"
                    f"可择机单票满仓打板/弱转强接力 {t1_shares} 股（{pos_plan.lots} 手）。"
                )
                invalid_cond = (
                    f"若竞价低开低于 -2%、开盘快速核按钮砸穿前收或爆量炸板不回封，无条件放弃。"
                )
            elif (factors.get("hit_high_20d") or vol_ratio_5_20 >= 1.5) and close_strength >= 0.72:
                entry_mode = "breakout_follow"
                trigger_cond = (
                    f"次日平开至小高开(-1%~+3%)且盘中放量突破前高 {close:.2f} 元并站稳分时均线，"
                    f"单票满仓跟随买入 {t1_shares} 股（{pos_plan.lots} 手）。"
                )
                invalid_cond = (
                    f"若冲高回落留长上影（收盘强度走弱）、放量滞涨或跌破 5 日线 {ma5:.2f} 元，放弃出击。"
                )
            else:
                entry_mode = "intraday_pullback"
                trigger_cond = (
                    f"次日分时回踩均价线或 5 日线 {ma5:.2f} 元附近缩量企稳且主线板块维持强势，"
                    f"单票满仓低吸 {t1_shares} 股（{pos_plan.lots} 手）。"
                )
                invalid_cond = (
                    f"若主线板块整体退潮或分时放量跌破 {support:.2f} 元承接失败，立即放弃。"
                )

        catalysts: List[str] = []
        if main_concept and main_concept != "非Top15主线":
            catalysts.append(f"精准命中近5日领涨主线概念【{main_concept}】，具备板块合力")
        catalysts.append(
            f"强动量基因突出：RPS20={rps20:.1f}、20日均振幅 {avg_amp * 100:.2f}%、近20日涨停 {limit_up_20d} 次"
        )
        if daily_cz.get("potential_third_buy"):
            catalysts.append("日线缠论触发右侧潜在三买结构，突破中枢上沿加速")
        elif daily_cz.get("zs_position") == "above_zs":
            catalysts.append(f"日线站稳中枢上方（{daily_cz.get('zs_position_label', '中枢上方')}），上方筹码压力轻")
        if czsc.get("resonance_signals"):
            catalysts.append(f"多周期右侧共振：{czsc['resonance_signals'][0]}")
        if profit_pct >= 80.0:
            catalysts.append(f"归一化 CYQ 高获利锁仓（获利盘 {profit_pct:.1f}%，归一化集中度 {norm_conc}）")

        risk_alerts: List[str] = []
        if latest_turn > 0.25 or avg_turn5 > 0.25:
            risk_alerts.append(
                f"换手率偏高（当日 {latest_turn * 100:.2f}% / 5日均 {avg_turn5 * 100:.2f}%），警惕高位筹码松动与爆量滞涨"
            )
        if pos_plan.low_utilization_warning:
            risk_alerts.append(
                f"半仓警戒：单价 {close:.2f} 元仅能买 {pos_plan.lots} 手，资金利用率仅 {pos_plan.capital_utilization_pct * 100:.1f}%（<75%）"
            )
        if money_flow_degraded:
            risk_alerts.append("东财主力资金流接口当前处于降级状态（money_flow_fallback），盘中需自行观察分时大单承接")
        if mine.get("has_high_risk"):
            risk_alerts.append("通达信扫雷命中高风险项，严禁侥幸博弈")
        fin = candidate.get("financial") if isinstance(candidate.get("financial"), dict) else None
        if fin and (fin.get("is_loss") or fin.get("is_negative_gross_margin")):
            rep_lbl = fin.get("report_label") or fin.get("report") or "最新财报"
            flags_txt = "、".join(fin.get("risk_flags") or ["主业亏损"])
            risk_alerts.append(f"{rep_lbl} 财报存在基本面风险（{flags_txt}），须谨慎回避")
        risk_alerts.append(
            f"机械纪律底线：跌破硬止损价 {hard_stop:.2f} 元(-5%)或3日未脱离成本区无条件离场"
        )

        checklist = [
            {
                "item": "2万元单票满仓与仓位利用率核查",
                "status": "warn" if (pos_plan.low_utilization_warning or pos_plan.shares == 0) else "pass",
                "detail": (
                    f"可买 {pos_plan.shares} 股({pos_plan.lots}手)，资金利用率 {pos_plan.capital_utilization_pct * 100:.1f}%，"
                    f"双边最低佣金摩擦保本涨幅 {pos_plan.roundtrip_breakeven_pct * 100:.3f}%"
                ),
            },
            {
                "item": "主线动量与高换手陷阱核查",
                "status": "warn" if (latest_turn > 0.25 or avg_turn5 > 0.25) else "pass",
                "detail": (
                    f"主线={main_concept}，RPS20={rps20:.1f}，当日换手={latest_turn * 100:.2f}%，"
                    f"5/20量比={vol_ratio_5_20:.2f}，收盘强度={close_strength:.2f}"
                ),
            },
            {
                "item": "主力资金流与扫雷排雷核查",
                "status": "fail" if mine.get("has_high_risk") else ("warn" if money_flow_degraded else "pass"),
                "detail": (
                    f"扫雷安全分={mine.get('score', 'N/A')}；"
                    f"资金流={'降级缺失(money_flow_fallback)' if money_flow_degraded else '已校验正常'}"
                ),
            },
        ]
        if fin:
            rep_lbl = fin.get("report_label") or fin.get("report") or "最新财报"
            fin_bad = bool(fin.get("is_loss") or fin.get("is_negative_gross_margin"))
            fin_warn = bool(fin.get("deduct_water_warning") or fin.get("high_debt_low_liquidity"))
            checklist.append(
                {
                    "item": f"最新财报质量排雷（{rep_lbl}）",
                    "status": "fail" if fin_bad else ("warn" if fin_warn else "pass"),
                    "detail": (
                        f"营收同比={fin.get('revenue_yoy_pct', 'N/A')}%，"
                        f"净利同比={fin.get('net_profit_yoy_pct', 'N/A')}%，"
                        f"扣非ROE={fin.get('roe_deduct_pct', 'N/A')}%，"
                        f"毛利率={fin.get('gross_margin_pct', 'N/A')}%"
                    ),
                }
            )

        if news_bundle.items:
            top_titles = "；".join(it.title[:32] for it in news_bundle.items[:2])
            news_digest = f"截至 {news_bundle.as_of_date or '当日'} 共纳入 {len(news_bundle.items)} 条合规资讯，重点包括：{top_titles}"
        else:
            news_digest = (
                f"截至 {news_bundle.as_of_date or '当日'} 暂无有效资讯（状态：{news_bundle.status}），"
                "本次研判完全基于主线动量、量价筹码与右侧缠论结构。"
            )

        util_note = "（⚠️半仓警戒<75%）" if pos_plan.low_utilization_warning else ""
        core_conclusion = (
            f"{symbol}({name}) 命中【{main_concept}】，激进综合分 {final_score:.1f}（RPS20={rps20:.1f}），"
            f"初评「{rating}」；2万元单票满仓可买 {pos_plan.shares} 股（利用率 {pos_plan.capital_utilization_pct * 100:.1f}%{util_note}），"
            f"T+1 模式={entry_mode}，硬止损 {hard_stop:.2f} 元。"
        )

        payload = {
            "core_conclusion": core_conclusion,
            "rating": rating,
            "ai_score": ai_score,
            "catalysts": catalysts[:5],
            "risk_alerts": risk_alerts[:5],
            "key_levels": {
                "support_price": support,
                "resistance_price": resistance,
                "stop_loss_price": stop_loss,
            },
            "t1_plan": {
                "entry_mode": entry_mode,
                "position_ratio": t1_pos_ratio,
                "planned_shares": t1_shares,
                "capital_utilization_pct": t1_util,
                "trigger_condition": trigger_cond,
                "invalid_condition": invalid_cond,
                "hard_stop_price": hard_stop,
                "trailing_stop_rule": trailing_rule,
                "time_stop_days": rcfg.time_stop_days,
            },
            "action_checklist": checklist,
            "news_digest": news_digest,
        }
        return parse_and_validate_dashboard(json.dumps(payload, ensure_ascii=False))
