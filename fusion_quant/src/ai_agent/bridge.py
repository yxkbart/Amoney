"""Antigravity 零 API 桥接模式（export 导出待研判包 / import 校验、UMP 陷阱拦截、入库与短线扣费回测）。"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.position_sizer import (
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, get_settings
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.market_regime import load_safe_market_regime
from src.data.normalizer import normalize_symbol
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.stock_context import evaluate_single_stock_factors_with_context
from src.factors.strategies import (
    compute_final_aggressive_score,
    compute_v2_czsc_score,
)

from .focus_planner import (
    aggregate_multi_pool_candidates,
    build_daily_focus_plan,
    load_account_mode_snapshot,
)
from .news import NewsAggregator
from .prompts import (
    BURST_PROMPT_VERSION,
    BURST_SYSTEM_PROMPT_TEMPLATE,
    PROMPT_VERSION,
    SYSTEM_PROMPT_TEMPLATE,
    build_decision_messages,
    compute_prompt_template_hash,
    format_fuyao_enrichment_appendix,
    resolve_prompt_bundle,
)
from .schemas import AIDecisionRecord, DecisionDashboardOutput, NewsBundle
from .ump import (
    UMPConfig,
    UMPRiskUmpire,
    load_safe_limit_up_features_map,
    reconcile_t1_plan_with_ump,
)

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

BRIDGE_VERSION = "2.0"
DEFAULT_PENDING_PACK_NAME = "pending_ai_pack.json"
DEFAULT_IMPORT_DECISIONS_NAME = "antigravity_decisions.json"
DEFAULT_ANTIGRAVITY_MODEL = "antigravity-gemini"


def _build_example_decision_file(as_of_date: str, sample_symbol: str = "603175.SH") -> Dict[str, Any]:
    """生成严格符合激进版 DecisionDashboardOutput（含 T1ExecutionPlan）Schema 的导入 JSON 示范样例。"""
    return {
        "as_of_date": as_of_date,
        "decisions": [
            {
                "symbol": sample_symbol,
                "dashboard": {
                    "core_conclusion": "命中存储芯片领涨主线，RPS20 突破且归一化 CYQ 高获利锁仓，2万元单票满仓执行突破跟随。",
                    "rating": "强烈看多",
                    "ai_score": 84.5,
                    "catalysts": [
                        "命中近 5 日领涨 Top 15 主线概念，20 日涨停爆发基因强劲",
                        "日线与辅助周期缠论站稳中枢上方右侧共振，归一化 CYQ 锁筹良好",
                    ],
                    "risk_alerts": [
                        "若次日低开核按钮或放量滞涨跌破 5 日线，无条件放弃出击",
                        "跌破硬止损价 -5% 或买入 3 个交易日未脱离成本区直接换仓",
                    ],
                    "key_levels": {
                        "support_price": 52.0,
                        "resistance_price": 60.5,
                        "stop_loss_price": 51.8,
                    },
                    "t1_plan": {
                        "entry_mode": "intraday_pullback",
                        "position_ratio": 1.0,
                        "planned_shares": 300,
                        "capital_utilization_pct": 0.825,
                        "trigger_condition": "09:25 竞价守住 -1.5% 下限（冷静优先 [-1.5%, +3.0%]，强势突破承接放宽至 +8.0%）且低换手缩量回踩稳守分时均线，单票满仓买入 300 股。",
                        "invalid_condition": "若次日竞价低开 <-1.5%、高开 >+8.0% 或早盘放量滞涨跌破支撑，直接空仓绝不顺延跟风股。",
                        "hard_stop_price": 51.8,
                        "trailing_stop_rule": "主轨：固定 T+3 收盘兑现 + 盘中 -5% 硬止损（不坐电梯）；次轨参考收盘版 Hybrid V2（收盘>=+8%激活收盘+0.5%保本，>=+15%切MA10）。",
                        "time_stop_days": 3,
                    },
                    "action_checklist": [
                        {"item": "2万元单票满仓手数核查", "status": "pass", "detail": "可买 300 股(3手)，资金利用率 82.5%"},
                        {"item": "高换手与资金流陷阱排雷", "status": "pass", "detail": "无高位天量滞涨或连续净流出背离"},
                        {"item": "扫雷与资讯面排雷", "status": "pass", "detail": "通达信扫雷安全分达标，近 1 月无大额解禁"},
                    ],
                    "news_digest": "已核查截断日内合规资讯，消息面与主线题材催化一致。",
                },
            }
        ],
    }


def _format_fuyao_enrichment_appendix(
    valuation: Dict[str, Any] | None,
    anomaly: Dict[str, Any] | None,
) -> str:
    """将 Fuyao 估值快照与当日异动原因格式化为精炼补充段落，附加到 prompt_user_view 末尾。"""
    return format_fuyao_enrichment_appendix(valuation, anomaly)


def _format_watchlist_appendix(
    selection_source: str,
    watchlist_note: str = "",
) -> str:
    """为纳入待研判包的用户自选池标的补充来源与关注备注说明。"""
    src = str(selection_source or "top_n").strip()
    if "watchlist" not in src:
        return ""
    source_desc_map = {
        "top_and_watchlist": "主线 Top 候选池 + 用户自选池重叠标的",
        "funnel_and_watchlist": "主线 Top 20 漏斗池 + 用户自选池追加标的",
        "watchlist_only": "用户自选池专属追加标的（未入围当日主线 Top 20，请重点结合硬风控与大盘水位给出低吸/持仓应对或回避建议）",
    }
    desc = source_desc_map.get(src, "用户自选池标的")
    lines = [f"- 标的来源：{desc}"]
    if watchlist_note and str(watchlist_note).strip():
        lines.append(f"- 用户自选备注：{str(watchlist_note).strip()}")
    return "\n\n【用户自选关注池标注】\n" + "\n".join(lines)


def _merge_shortlist_with_extras(
    raw_candidates: Sequence[Dict[str, Any]],
    max_ai_n: int,
    extra_candidates: Sequence[Dict[str, Any]] | None = None,
) -> Tuple[List[Dict[str, Any]], int, int, int, List[str]]:
    """按顺序去重合并主线前 max_ai_n 候选与自选池额外候选，返回合并列表及来源统计。"""
    shortlist: List[Dict[str, Any]] = []
    by_sym_idx: Dict[str, int] = {}
    watchlist_symbols: List[str] = []
    watchlist_seen: set[str] = set()

    for cand in list(raw_candidates)[:max_ai_n]:
        sym_raw = str(cand.get("symbol") or "").strip()
        if not sym_raw:
            continue
        norm_sym = normalize_symbol(sym_raw)
        if norm_sym in by_sym_idx:
            continue
        item = dict(cand)
        item["symbol"] = norm_sym
        item.setdefault("selection_source", "top_n")
        item.setdefault("watchlist_note", "")
        by_sym_idx[norm_sym] = len(shortlist)
        shortlist.append(item)
        if "watchlist" in str(item.get("selection_source") or "") and norm_sym not in watchlist_seen:
            watchlist_seen.add(norm_sym)
            watchlist_symbols.append(norm_sym)

    top_n_count = len(shortlist)
    watchlist_added_count = 0
    watchlist_overlap_count = 0

    for extra in extra_candidates or []:
        if not isinstance(extra, dict):
            continue
        sym_raw = str(extra.get("symbol") or "").strip()
        if not sym_raw:
            continue
        norm_sym = normalize_symbol(sym_raw)
        extra_note = str(extra.get("watchlist_note") or extra.get("note") or "").strip()
        if norm_sym in by_sym_idx:
            existing = shortlist[by_sym_idx[norm_sym]]
            existing["selection_source"] = "top_and_watchlist"
            if extra_note and not existing.get("watchlist_note"):
                existing["watchlist_note"] = extra_note
            if norm_sym not in watchlist_seen:
                watchlist_seen.add(norm_sym)
                watchlist_symbols.append(norm_sym)
                watchlist_overlap_count += 1
            continue

        item = dict(extra)
        item["symbol"] = norm_sym
        item["selection_source"] = str(extra.get("selection_source") or "watchlist_only")
        item["watchlist_note"] = extra_note
        by_sym_idx[norm_sym] = len(shortlist)
        shortlist.append(item)
        if norm_sym not in watchlist_seen:
            watchlist_seen.add(norm_sym)
            watchlist_symbols.append(norm_sym)
        watchlist_added_count += 1

    return shortlist, top_n_count, watchlist_added_count, watchlist_overlap_count, watchlist_symbols


def _load_safe_mainline_context(cfg: AppSettings, as_of_date: str) -> Dict[str, Any]:
    """
    严格按 as_of_date 防未来函数加载当日领涨主线 Top 15 与跨主线共振 Top 5 背景摘要，
    注入 pending_ai_pack.json 供 AI 研判大势参考（绝不把几十只主线股硬塞进逐股研判队列）。
    """
    dt = str(as_of_date or "").strip()[:10]
    if not dt:
        return {"available": False, "as_of_date": None, "top15_concepts": [], "cross_concept_top5": []}
    snap: Dict[str, Any] = {}
    try:
        repo = RecommendationRepository(cfg.sqlite_path)
        snap = repo.get_hot_concept_snapshot(as_of_date=dt, short_window=10)
    except Exception as exc:
        logger.debug("读取 SQLite 主线背景失败，尝试 JSON 兜底: %s", exc)

    if snap.get("status") != "ok":
        ml_json = cfg.data_store_dir / "mainline_top15_top10_latest.json"
        if ml_json.exists():
            try:
                raw = json.loads(ml_json.read_text(encoding="utf-8"))
                if str(raw.get("as_of_date") or "").strip()[:10] == dt and raw.get("concepts"):
                    snap = {
                        "status": "ok",
                        "as_of_date": dt,
                        "concepts": raw.get("concepts") or [],
                        "cross_concept_leaders": raw.get("cross_concept_leaders") or [],
                    }
            except Exception:
                snap = {}

    if snap.get("status") != "ok":
        return {"available": False, "as_of_date": dt, "top15_concepts": [], "cross_concept_top5": []}

    top15_brief = [
        {
            "rank": int(c.get("concept_rank") or idx),
            "name": str(c.get("concept_name") or c.get("name") or ""),
            "ret_5d_pct": float(c.get("ret_5d_pct") or 0.0),
            "appear_10d": int(c.get("appear_10d") or 1),
            "streak_days": int(c.get("streak_days") or 1),
            "top10_count": int(c.get("top10_count") or len(c.get("items") or [])),
            "v2_qualified_count": int(c.get("v2_qualified_count") or 0),
            "source_status": str(c.get("source_status") or "ths"),
        }
        for idx, c in enumerate(snap.get("concepts") or [], start=1)
    ]
    cross_top5 = [
        {
            "resonance_rank": int(ld.get("resonance_rank") or idx),
            "symbol": str(ld.get("symbol") or ""),
            "name": str(ld.get("stock_name") or ld.get("name") or ""),
            "mainline_score": float(ld.get("mainline_score") or 0.0),
            "cross_concept_count": int(ld.get("cross_concept_count") or 1),
            "top10_concepts": list(ld.get("top10_concepts") or [])[:5],
            "v2_qualified": bool(ld.get("v2_qualified", False)),
            "v2_reject_tags": list(ld.get("v2_reject_tags") or []),
            "pct_chg_1d": ld.get("pct_chg_1d"),
            "rps_20": ld.get("rps_20"),
        }
        for idx, ld in enumerate((snap.get("cross_concept_leaders") or [])[:5], start=1)
    ]
    return {
        "available": True,
        "as_of_date": dt,
        "top15_concepts": top15_brief,
        "cross_concept_top5": cross_top5,
    }


def export_pending_ai_pack(
    candidates: Sequence[Dict[str, Any]] | None = None,
    candidates_json_path: str | Path | None = None,
    settings: AppSettings | None = None,
    ai_top_n: int | None = None,
    as_of_date: str | None = None,
    offline: bool = False,
    news_max_items: int | None = None,
    news_timeout_sec: float | None = None,
    news_aggregator: NewsAggregator | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    fuyao_provider: FuyaoProvider | None = None,
    market_regime: Dict[str, Any] | None = None,
    output_path: str | Path | None = None,
    extra_candidates: Sequence[Dict[str, Any]] | None = None,
    smart_focus_select: bool = False,
    burst_candidates: Sequence[Dict[str, Any]] | None = None,
    burst_top_n: int = 3,
) -> Dict[str, Any]:
    """
    导出供 Antigravity 内置模型直接读取研判的标准化数据包（data_store/pending_ai_pack.json）：
    1. 读取 Phase 2 收窄后的 Top 主线高弹性候选股（限制前 ai_top_n 只）；
    2. 严格复用 NewsAggregator 防未来函数规则抓取/截断个股新闻（优先 Fuyao，失败降级 AkShare）；
    3. 若已配置 FUYAO_API_KEY 且非离线，批量注入 Fuyao 估值快照与当日异动原因（失败降级跳过不中断）；
    4. 顶部内嵌 DecisionDashboardOutput（含 T1ExecutionPlan）Schema、2 万元单票满仓纪律与合法示例。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories()

    max_ai_n = max(1, int(ai_top_n if ai_top_n is not None and ai_top_n > 0 else cfg.ai_top_n))
    max_news = int(news_max_items if news_max_items is not None else cfg.news_max_items)
    news_timeout = float(news_timeout_sec if news_timeout_sec is not None else cfg.news_timeout_sec)

    inferred_as_of = (as_of_date or "").strip() or None
    raw_candidates: List[Dict[str, Any]] = []

    if candidates is not None:
        raw_candidates = list(candidates)
    elif candidates_json_path is not None and Path(candidates_json_path).exists():
        loaded = json.loads(Path(candidates_json_path).read_text(encoding="utf-8"))
        raw_candidates = list(loaded.get("candidates") or [])
        if not inferred_as_of:
            inferred_as_of = loaded.get("as_of_date") or loaded.get("market_latest_date")
    else:
        default_cand_path = cfg.data_store_dir / "top20_candidates.json"
        if not inferred_as_of and default_cand_path.exists():
            loaded = json.loads(default_cand_path.read_text(encoding="utf-8"))
            raw_candidates = list(loaded.get("candidates") or [])
            inferred_as_of = loaded.get("as_of_date") or loaded.get("market_latest_date")
        else:
            funnel_report = run_screening_funnel(
                settings=cfg,
                parquet_store=parquet_store,
                config=FunnelConfig(
                    final_top_n=max(20, max_ai_n),
                    export_charts_top_n=0,
                    offline=offline,
                    as_of_date=inferred_as_of,
                ),
            )
            raw_candidates = list(funnel_report.get("candidates") or [])
            if not inferred_as_of:
                inferred_as_of = funnel_report.get("as_of_date") or funnel_report.get("market_latest_date")

    now_sh = datetime.now(TZ_SH)
    pack_id = f"pack_{now_sh.strftime('%Y%m%d_%H%M%S')}"
    inferred_pack_dt = inferred_as_of or (
        str(raw_candidates[0].get("latest_date"))
        if raw_candidates and raw_candidates[0].get("latest_date")
        else now_sh.strftime("%Y-%m-%d")
    )

    # 可选并入短线爆发池（BURST_SWING），实现 V2 稳健与短线爆发双轨并行导出
    raw_burst_cands: List[Dict[str, Any]] = []
    if cfg.enable_burst_swing_track:
        if burst_candidates is not None:
            raw_burst_cands = list(burst_candidates)
        elif candidates is None and candidates_json_path is None:
            burst_json = cfg.data_store_dir / "burst_top20_candidates.json"
            if burst_json.exists():
                try:
                    loaded_b = json.loads(burst_json.read_text(encoding="utf-8"))
                    b_dt = str(loaded_b.get("as_of_date") or loaded_b.get("market_latest_date") or "")[:10]
                    if not inferred_pack_dt or not b_dt or b_dt == str(inferred_pack_dt)[:10]:
                        raw_burst_cands = list(loaded_b.get("candidates") or [])
                except Exception:
                    raw_burst_cands = []

    # 多池聚合与确定性预排雷摘要（只读读取 portfolio.md 感知空仓/持仓状态）
    account_snapshot = load_account_mode_snapshot(cfg).model_dump()
    multi_pool_agg = aggregate_multi_pool_candidates(
        settings=cfg,
        v2_candidates=raw_candidates,
        burst_candidates=raw_burst_cands if raw_burst_cands else None,
        as_of_date=inferred_pack_dt,
        extra_candidates=extra_candidates,
        include_mainline=bool(smart_focus_select),
        include_limit_up=True,
    )
    multi_pool_summary = multi_pool_agg["pool_funnel_stats"]
    pre_eliminated_dicts = [e.model_dump() for e in multi_pool_agg["eliminated"]]

    if smart_focus_select and multi_pool_agg["eliminated"]:
        # 智能聚焦模式：仅剔除预排雷命中的亏损/红牌/超价前排，严格保持健康 V2 原始排位不变（确保 Top 与自选重叠精准）
        elim_set = {e.symbol for e in multi_pool_agg["eliminated"]}
        healthy_v2 = [
            c for c in raw_candidates
            if c.get("symbol") and normalize_symbol(str(c["symbol"])) not in elim_set
        ]
        shortlist, top_n_count, watchlist_added_count, watchlist_overlap_count, watchlist_symbols = (
            _merge_shortlist_with_extras(healthy_v2 or raw_candidates, max_ai_n, extra_candidates=extra_candidates)
        )
    else:
        shortlist, top_n_count, watchlist_added_count, watchlist_overlap_count, watchlist_symbols = (
            _merge_shortlist_with_extras(raw_candidates, max_ai_n, extra_candidates=extra_candidates)
        )

    # 将未被剔除的前 burst_top_n 只爆发候选股（且未在 shortlist 中）增补入研判包并标注 strategy_track="burst_swing"
    if raw_burst_cands and int(burst_top_n) > 0:
        elim_set = {e.symbol for e in multi_pool_agg["eliminated"]}
        short_syms_existing = {
            normalize_symbol(str(it["symbol"])) for it in shortlist if it.get("symbol")
        }
        added_burst = 0
        for bc in raw_burst_cands:
            if added_burst >= int(burst_top_n):
                break
            b_raw = str(bc.get("symbol") or "").strip()
            if not b_raw:
                continue
            b_norm = normalize_symbol(b_raw)
            if b_norm in elim_set or b_norm in short_syms_existing:
                continue
            bc_copy = dict(bc)
            bc_copy["strategy_track"] = "burst_swing"
            bc_copy.setdefault("selection_source", "burst_swing")
            shortlist.append(bc_copy)
            short_syms_existing.add(b_norm)
            added_burst += 1
    shortlist_symbols: List[str] = [str(cand["symbol"]) for cand in shortlist if cand.get("symbol")]

    pack_as_of = inferred_as_of or (
        str(shortlist[0].get("latest_date"))
        if shortlist and shortlist[0].get("latest_date")
        else inferred_pack_dt
    )

    has_fuyao = fuyao_provider is not None or bool(cfg.fuyao_api_key.strip())
    owns_fuyao = fuyao_provider is None and has_fuyao and not offline
    active_fuyao: FuyaoProvider | None = fuyao_provider
    if owns_fuyao:
        active_fuyao = FuyaoProvider(
            api_key=cfg.fuyao_api_key.strip(),
            api_base=cfg.fuyao_api_base,
            timeout_sec=cfg.fuyao_timeout_sec,
            min_interval_sec=cfg.fuyao_min_interval_sec,
            cache=DailyLocalCache(cfg.cache_dir),
            rate_limit_max_retries=cfg.fuyao_rate_limit_max_retries,
            rate_limit_base_backoff_sec=cfg.fuyao_rate_limit_base_backoff_sec,
        )

    valuations_map: Dict[str, Dict[str, Any]] = {}
    anomalies_map: Dict[str, Dict[str, Any]] = {}
    financials_map: Dict[str, Dict[str, Any]] = {}
    valuation_status = "disabled"
    anomaly_status = "disabled"
    financial_status = "disabled"

    try:
        if offline:
            valuation_status = "skipped_offline"
            anomaly_status = "skipped_offline"
            financial_status = "skipped_offline"
        elif active_fuyao is not None and shortlist_symbols:
            try:
                valuations_map = active_fuyao.fetch_valuations_snapshot(shortlist_symbols)
                valuation_status = "ok"
            except Exception as exc:
                logger.warning("批量获取 Fuyao 估值快照失败，已降级跳过不中断导出: %s", exc)
                valuation_status = "unavailable"

            try:
                anomalies_map = active_fuyao.fetch_anomaly_analysis_stock(shortlist_symbols)
                anomaly_status = "ok"
            except Exception as exc:
                logger.warning("批量获取 Fuyao 个股当日异动原因失败，已降级跳过不中断导出: %s", exc)
                anomaly_status = "unavailable"

            try:
                financials_map, financial_status = active_fuyao.fetch_financial_indicators_batch(
                    shortlist_symbols,
                    as_of_date=pack_as_of,
                    offline=False,
                )
            except Exception as exc:
                logger.warning("批量获取 Fuyao 财报核心指标失败，已降级跳过不中断导出: %s", exc)
                financial_status = "unavailable"

        active_news = news_aggregator or NewsAggregator.from_settings(
            cfg,
            timeout_sec=news_timeout,
            fuyao_provider=active_fuyao,
        )

        # 严格按 pack_as_of 防未来函数安全加载大盘体制水位（日期不符时绝不泄露未来水位）
        effective_regime = market_regime
        if effective_regime is None:
            effective_regime = load_safe_market_regime(
                data_store_dir=cfg.data_store_dir,
                as_of_date=pack_as_of,
                benchmark_store=None,
            )

        items: List[Dict[str, Any]] = []
        prompt_ver = PROMPT_VERSION
        prompt_hash = compute_prompt_template_hash()

        for idx, cand in enumerate(shortlist, start=1):
            sym_raw = str(cand.get("symbol") or "").strip()
            if not sym_raw:
                continue
            norm_sym = normalize_symbol(sym_raw)
            stock_as_of = str(inferred_as_of or cand.get("latest_date") or pack_as_of)

            news_bundle = active_news.fetch_stock_news(
                symbol=norm_sym,
                as_of_date=stock_as_of,
                max_items=max_news,
                offline=offline,
            )
            val_info = valuations_map.get(norm_sym) or cand.get("valuation")
            anom_info = anomalies_map.get(norm_sym) or cand.get("anomaly_analysis")
            fin_info = financials_map.get(norm_sym) or cand.get("financial")

            messages, item_prompt_ver, item_prompt_hash = build_decision_messages(
                candidate=cand,
                news_bundle=news_bundle,
                as_of_date=stock_as_of,
                risk_cfg=cfg.small_cap_risk,
                market_regime=effective_regime,
                financial=fin_info,
            )

            sel_source = str(cand.get("selection_source") or "top_n")
            eff_item_track = str(
                cand.get("strategy_track")
                or cand.get("scoring_mode")
                or ("burst_swing" if sel_source == "burst_swing" else "v2_trend")
            ).strip().lower()
            wl_note = str(cand.get("watchlist_note") or "").strip()
            prompt_user_view = (
                messages[-1]["content"]
                + _format_fuyao_enrichment_appendix(val_info, anom_info)
                + _format_watchlist_appendix(sel_source, wl_note)
            )
            latest_close = float(cand.get("latest_close") or 0.0)
            pos_plan = cand.get("position_plan") or calculate_single_stock_position(
                latest_close, cfg.small_cap_risk
            ).model_dump()
            eff_rcfg = (
                cfg.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
                if eff_item_track in ("burst_swing", "limit_up_relay")
                else cfg.small_cap_risk
            )
            staged_pos_plan = calculate_staged_position_plan(
                latest_close, eff_rcfg
            ).model_dump()
            raw_rank = cand.get("rank")
            eff_rank = int(raw_rank) if raw_rank is not None else (None if sel_source == "watchlist_only" else idx)

            items.append(
                {
                    "rank": eff_rank,
                    "selection_source": sel_source,
                    "strategy_track": eff_item_track,
                    "prompt_version": item_prompt_ver,
                    "prompt_hash": item_prompt_hash,
                    "pool_sources": list(cand.get("pool_sources") or []),
                    "is_first_entry_10d": bool(cand.get("is_first_entry_10d", False)),
                    "watchlist_note": wl_note,
                    "symbol": norm_sym,
                    "name": str(cand.get("name") or norm_sym),
                    "as_of_date": stock_as_of,
                    "latest_date": str(cand.get("latest_date") or stock_as_of),
                    "latest_close": latest_close,
                    "pct_chg_1d": float(cand.get("pct_chg_1d") or 0.0),
                    "main_concept": cand.get("main_concept", "非Top15主线"),
                    "matched_concepts": cand.get("matched_concepts") or [],
                    "hot_rank": cand.get("hot_rank"),
                    "skyrocket_rank": cand.get("skyrocket_rank"),
                    "hot_rank_change": cand.get("hot_rank_change"),
                    "is_skyrocket": cand.get("is_skyrocket"),
                    "hot_bonus_score": cand.get("hot_bonus_score"),
                    "median_amount_20d_yi": float(cand.get("median_amount_20d_yi") or 0.0),
                    "avg_amplitude_20d": cand.get("avg_amplitude_20d"),
                    "avg_turnover_5d": cand.get("avg_turnover_5d"),
                    "latest_turnover": cand.get("latest_turnover"),
                    "rps_5": cand.get("rps_5"),
                    "rps_20": cand.get("rps_20"),
                    "vol_ratio_5_20": cand.get("vol_ratio_5_20"),
                    "close_strength": cand.get("close_strength"),
                    "atr20_pct": cand.get("atr20_pct", (cand.get("factors") or {}).get("atr20_pct")),
                    "atr_ratio_5_20": cand.get("atr_ratio_5_20", (cand.get("factors") or {}).get("atr_ratio_5_20")),
                    "atr5_pct_rank_60d": cand.get("atr5_pct_rank_60d", (cand.get("factors") or {}).get("atr5_pct_rank_60d")),
                    "is_shrink_pullback": bool(
                        cand.get("is_shrink_pullback", (cand.get("factors") or {}).get("is_shrink_pullback", False))
                    ),
                    "is_atr_contraction": bool(
                        cand.get("is_atr_contraction", (cand.get("factors") or {}).get("is_atr_contraction", False))
                    ),
                    "main_net_inflow_3d": cand.get("main_net_inflow_3d", 0.0),
                    "main_net_inflow_daily_3d": cand.get("main_net_inflow_daily_3d") or [],
                    "position_plan": pos_plan,
                    "staged_position_plan": staged_pos_plan,
                    "final_score": float(cand.get("final_score") or 0.0),
                    "scores": cand.get("scores") or {},
                    "factors": cand.get("factors") or {},
                    "czsc": cand.get("czsc") or {},
                    "mine_clearance": cand.get("mine_clearance") or {},
                    "capital_flow_summary": cand.get("capital_flow_summary"),
                    "valuation": val_info,
                    "anomaly_analysis": anom_info,
                    "financial": fin_info,
                    "news": news_bundle.model_dump(),
                    "prompt_user_view": prompt_user_view,
                }
            )
    finally:
        if owns_fuyao and active_fuyao is not None:
            active_fuyao.close()

    fin_reports = [str(v.get("report")) for v in financials_map.values() if isinstance(v, dict) and v.get("report")]
    primary_fin_report = max(set(fin_reports), key=fin_reports.count) if fin_reports else None

    fuyao_enrichment = {
        "enabled": bool(has_fuyao and not offline),
        "valuation_status": valuation_status,
        "valuation_count": len(valuations_map),
        "anomaly_status": anomaly_status,
        "anomaly_count": len(anomalies_map),
        "financial_status": financial_status,
        "financial_count": len(financials_map),
        "financial_report": primary_fin_report,
    }

    sample_sym = items[0]["symbol"] if items else "603175.SH"
    target_out = Path(output_path) if output_path is not None else cfg.data_store_dir / DEFAULT_PENDING_PACK_NAME
    default_import_path = cfg.data_store_dir / DEFAULT_IMPORT_DECISIONS_NAME

    mcp_hint = (
        "深度研判时可直接配合已安装的 fuyao-a-share / fuyao-a-share-index MCP 补充核查："
        "1) 查询核心财报指标与龙虎榜机构席位；"
        "2) 反查所属主线概念板块强弱与连板梯队。"
    )

    mainline_context = _load_safe_mainline_context(cfg, pack_as_of)

    pack_payload: Dict[str, Any] = {
        "bridge_version": BRIDGE_VERSION,
        "pack_id": pack_id,
        "generated_at": now_sh.isoformat(timespec="seconds"),
        "as_of_date": pack_as_of,
        "offline_mode": bool(offline),
        "prompt_version": prompt_ver,
        "prompt_hash": prompt_hash,
        "small_cap_risk": cfg.small_cap_risk.model_dump(),
        "account_snapshot": account_snapshot,
        "market_regime": effective_regime,
        "mainline_context": mainline_context,
        "multi_pool_summary": multi_pool_summary,
        "pre_eliminated": pre_eliminated_dicts,
        "fuyao_enrichment": fuyao_enrichment,
        "instructions": {
            "role_and_rules": SYSTEM_PROMPT_TEMPLATE,
            "burst_role_and_rules": BURST_SYSTEM_PROMPT_TEMPLATE,
            "mcp_enhancement_hint": mcp_hint,
            "workflow_hint": (
                f"请逐一研判下方 items 中的主板主线候选股（按 2 万元单票满仓纪律输出含 t1_plan 的 JSON），"
                f"严格遵循 DecisionDashboardOutput JSON Schema，保存为 {default_import_path.name} 后执行：\n"
                f"uv run python -m src.ai_agent.bridge import --input data_store/{default_import_path.name} "
                f"--model-name {DEFAULT_ANTIGRAVITY_MODEL}"
            ),
        },
        "output_schema_spec": {
            "target_model": "DecisionDashboardOutput",
            "strict_extra_forbid": True,
            "allowed_ratings": ["强烈看多", "谨慎看多", "观望", "回避"],
            "json_schema": DecisionDashboardOutput.model_json_schema(),
            "example_decision_file": _build_example_decision_file(pack_as_of, sample_symbol=sample_sym),
        },
        "input_candidates_count": len(raw_candidates),
        "ai_top_limit": max_ai_n,
        "top_n_count": top_n_count,
        "watchlist_added_count": watchlist_added_count,
        "watchlist_overlap_count": watchlist_overlap_count,
        "watchlist_symbols": watchlist_symbols,
        "candidate_count": len(items),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "items": items,
    }

    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(json.dumps(pack_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "exported",
        "pack_id": pack_id,
        "as_of_date": pack_as_of,
        "prompt_version": prompt_ver,
        "prompt_hash": prompt_hash,
        "fuyao_enrichment": fuyao_enrichment,
        "input_candidates_count": len(raw_candidates),
        "top_n_count": top_n_count,
        "watchlist_added_count": watchlist_added_count,
        "watchlist_overlap_count": watchlist_overlap_count,
        "watchlist_symbols": watchlist_symbols,
        "candidate_count": len(items),
        "elapsed_sec": pack_payload["elapsed_sec"],
        "output_path": str(target_out),
        "symbols_preview": [
            {
                "rank": it["rank"],
                "selection_source": it.get("selection_source", "top_n"),
                "watchlist_note": it.get("watchlist_note", ""),
                "symbol": it["symbol"],
                "name": it["name"],
                "close": it["latest_close"],
                "main_concept": it["main_concept"],
                "final_score": it["final_score"],
                "planned_shares": (it.get("position_plan") or {}).get("shares", 0),
                "capital_utilization_pct": (it.get("position_plan") or {}).get("capital_utilization_pct", 0.0),
                "pe_ttm": (it.get("valuation") or {}).get("pe_ttm"),
                "pb_mrq": (it.get("valuation") or {}).get("pb_mrq"),
                "has_anomaly": bool(it.get("anomaly_analysis")),
                "financial_report": (it.get("financial") or {}).get("report"),
                "roe_deduct_pct": (it.get("financial") or {}).get("roe_deduct_pct"),
                "net_profit_yoy_pct": (it.get("financial") or {}).get("net_profit_yoy_pct"),
                "financial_is_loss": (it.get("financial") or {}).get("is_loss"),
                "news_provider": it["news"].get("provider", ""),
                "news_status": it["news"]["status"],
                "news_count": len(it["news"]["items"]),
                "dropped_future_news": it["news"]["dropped_future_count"],
                "dropped_unverified_news": it["news"]["dropped_unverified_count"],
            }
            for it in items
        ],
    }


def _extract_decision_entries(raw_data: Any) -> Tuple[str | None, List[Dict[str, Any]]]:
    """兼容多种常见导入 JSON 外层包装，提取顶层 as_of_date 与单股决策列表。"""
    if isinstance(raw_data, list):
        return None, [x for x in raw_data if isinstance(x, dict)]
    if isinstance(raw_data, dict):
        top_as_of = str(raw_data.get("as_of_date") or "").strip() or None
        for key in ("decisions", "items", "results"):
            val = raw_data.get(key)
            if isinstance(val, list):
                return top_as_of, [x for x in val if isinstance(x, dict)]
        if "symbol" in raw_data:
            return top_as_of, [raw_data]
    raise ValueError("导入 JSON 格式无法识别：期望包含 decisions 列表的对象或决策列表")


def _extract_dashboard_payload(entry: Dict[str, Any]) -> Dict[str, Any]:
    """从单股导入条目提取 DecisionDashboardOutput 待校验字典。"""
    if isinstance(entry.get("dashboard"), dict):
        return dict(entry["dashboard"])
    meta_keys = {"symbol", "name", "stock_name", "as_of_date", "ref_close_price", "quant_score"}
    return {k: v for k, v in entry.items() if k not in meta_keys}


def _build_fallback_candidate_from_parquet(
    symbol: str,
    as_of_date: str | None,
    parquet_store: ParquetDuckDBStore,
    settings: AppSettings | None = None,
) -> Dict[str, Any] | None:
    """当导入标的未命中 pending_ai_pack.json 时，从本地 Parquet 补算激进特征并注入横截面上下文以保证 UMP 审查完整。"""
    cfg = settings or get_settings()
    df = parquet_store.query_daily_bars(symbols=[symbol], as_of_date=as_of_date, include_turnover_rate=True)
    if df.empty:
        return None
    eff_ver = str(cfg.strategy_version or "v2_trend").strip().lower()
    eval_out = evaluate_single_stock_factors_with_context(
        symbol,
        df,
        settings=cfg,
        parquet_store=parquet_store,
        as_of_date=as_of_date,
        scoring_mode=eff_ver,
    )
    fac = eval_out.eval_result
    cz = analyze_multi_period(df, use_weekly_fallback=True)
    if eff_ver == "v1_legacy":
        eff_czsc_score, czsc_v2_tags = float(cz.czsc_score), []
    else:
        eff_czsc_score, czsc_v2_tags = compute_v2_czsc_score(cz)
    final_score = compute_final_aggressive_score(
        momentum_gene_score=fac.momentum_gene_score,
        flow_resonance_score=fac.flow_resonance_score,
        czsc_score=eff_czsc_score,
        cyq_score=fac.cyq.cyq_score,
    )
    pos_plan = eval_out.position_plan
    return {
        "symbol": symbol,
        "name": eval_out.context.stock_name or symbol,
        "latest_date": fac.latest_date,
        "latest_close": fac.latest_close,
        "pct_chg_1d": fac.pct_chg_1d,
        "bias_ma5_pct": fac.bias_ma5_pct,
        "dd_from_20h_pct": fac.dd_from_20h_pct,
        "ma20_up": fac.ma20_up,
        "bull_ma_aligned": fac.bull_ma_aligned,
        "strategy_version": eff_ver,
        "main_concept": fac.main_concept,
        "matched_concepts": fac.matched_concepts,
        "median_amount_20d_yi": round(fac.median_amount_20d / 1e8, 3),
        "avg_amplitude_20d": fac.avg_amplitude_20d,
        "avg_turnover_5d": fac.avg_turnover_5d,
        "latest_turnover": fac.latest_turnover,
        "rps_5": fac.rps_5,
        "rps_20": fac.rps_20,
        "rps_60": fac.rps_60,
        "vol_ratio_5_20": fac.vol_ratio_5_20,
        "close_strength": fac.close_strength,
        "main_net_inflow_3d": eval_out.context.main_net_inflow_3d,
        "main_net_inflow_daily_3d": list(eval_out.context.main_net_inflow_daily_3d or []),
        "planned_shares": pos_plan.shares,
        "planned_lots": pos_plan.lots,
        "capital_utilization_pct": pos_plan.capital_utilization_pct,
        "low_utilization_warning": pos_plan.low_utilization_warning,
        "position_plan": pos_plan.model_dump(),
        "final_score": final_score,
        "scores": {
            "momentum_gene_score": fac.momentum_gene_score,
            "flow_resonance_score": fac.flow_resonance_score,
            "czsc_score": eff_czsc_score,
            "czsc_raw_score": cz.czsc_score,
            "cyq_score": fac.cyq.cyq_score,
            "stage2_score": fac.stage2_score,
            "vp_score": fac.vp_score,
        },
        "czsc_v2_tags": czsc_v2_tags,
        "factors": eval_out.factors_dict,
        "czsc": cz.to_dict(),
        "mine_clearance": {"status": "unknown", "score": None, "has_high_risk": False, "severe_hits": []},
    }


def import_antigravity_decisions(
    input_path: str | Path,
    pack_path: str | Path | None = None,
    model_name: str = DEFAULT_ANTIGRAVITY_MODEL,
    settings: AppSettings | None = None,
    umpire: UMPRiskUmpire | None = None,
    ump_config: UMPConfig | None = None,
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    entry_mode: str | None = None,
    offline: bool = False,
    run_backtest: bool = True,
    sync_ai_decisions_json: bool = True,
    strict: bool = True,
    market_regime: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    导入 Antigravity 内置模型产出的 JSON 决策文件，严格执行：
    1. DecisionDashboardOutput + T1ExecutionPlan Pydantic 强校验；
    2. 独立 UMPRiskUmpire 短线陷阱拦截/降级与 T1ExecutionPlan 联动校直；
    3. 以 is_mock=False 写入 data_store/app.db（ai_recommendations）；
    4. 同步更新 data_store/ai_decisions.json 与短线扣费回测。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories()

    in_file = Path(input_path)
    if not in_file.exists():
        raise FileNotFoundError(f"找不到待导入的决策 JSON 文件: {in_file}")

    raw_input = json.loads(in_file.read_text(encoding="utf-8"))
    top_as_of, raw_entries = _extract_decision_entries(raw_input)
    raw_focus_plan = raw_input.get("focus_plan") if isinstance(raw_input, dict) and isinstance(raw_input.get("focus_plan"), dict) else None
    if not raw_entries:
        raise ValueError(f"导入文件 {in_file} 中不包含任何个股决策条目")

    active_pack_path = Path(pack_path) if pack_path is not None else cfg.data_store_dir / DEFAULT_PENDING_PACK_NAME
    pack_data: Dict[str, Any] = {}
    pack_by_sym: Dict[str, Dict[str, Any]] = {}
    if active_pack_path.exists():
        pack_data = json.loads(active_pack_path.read_text(encoding="utf-8"))
        for it in pack_data.get("items") or []:
            if isinstance(it, dict) and it.get("symbol"):
                pack_by_sym[normalize_symbol(str(it["symbol"]))] = it

    funnel_by_sym: Dict[str, Dict[str, Any]] = {}
    # 主轨 V2_TREND 优先占坑；双池重合标的保留 V2_TREND 主轨，不覆写成短线爆发
    for fname, default_track in (("top20_candidates.json", "v2_trend"), ("burst_top20_candidates.json", "burst_swing")):
        fpath = cfg.data_store_dir / fname
        if not fpath.exists():
            continue
        try:
            f_data = json.loads(fpath.read_text(encoding="utf-8"))
            for c in f_data.get("candidates") or []:
                if isinstance(c, dict) and c.get("symbol"):
                    norm_s = normalize_symbol(str(c["symbol"]))
                    if norm_s in funnel_by_sym:
                        continue
                    c_copy = dict(c)
                    c_copy.setdefault("strategy_track", default_track)
                    funnel_by_sym[norm_s] = c_copy
        except Exception:
            pass

    p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    b_store = benchmark_store or BenchmarkStore.from_settings(cfg)
    rec_repo = repository or RecommendationRepository(cfg.sqlite_path)
    active_ump = umpire or UMPRiskUmpire(config=ump_config)

    default_prompt_version = str(pack_data.get("prompt_version") or PROMPT_VERSION)
    default_prompt_hash = str(pack_data.get("prompt_hash") or compute_prompt_template_hash())
    clean_model = (model_name or DEFAULT_ANTIGRAVITY_MODEL).strip() or DEFAULT_ANTIGRAVITY_MODEL

    now_sh = datetime.now(TZ_SH)
    run_id = f"bridge_{now_sh.strftime('%Y%m%d_%H%M%S')}"
    records: List[AIDecisionRecord] = []
    errors: Dict[str, str] = {}
    radar_cache_by_date: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for idx, entry in enumerate(raw_entries):
        sym_raw = str(entry.get("symbol") or "").strip()
        if not sym_raw:
            err_msg = f"第 {idx + 1} 条记录缺少 symbol 字段"
            if strict:
                raise ValueError(err_msg)
            errors[f"row_{idx + 1}"] = err_msg
            continue

        norm_sym = normalize_symbol(sym_raw)
        try:
            dash_payload = _extract_dashboard_payload(entry)
            raw_dashboard = DecisionDashboardOutput.model_validate(dash_payload)

            cand_ctx = pack_by_sym.get(norm_sym) or funnel_by_sym.get(norm_sym)
            stock_as_of = str(
                entry.get("as_of_date")
                or (cand_ctx or {}).get("as_of_date")
                or (cand_ctx or {}).get("latest_date")
                or top_as_of
                or pack_data.get("as_of_date")
                or now_sh.strftime("%Y-%m-%d")
            )
            if cand_ctx is None:
                cand_ctx = _build_fallback_candidate_from_parquet(norm_sym, stock_as_of, p_store, cfg)
            if cand_ctx is None:
                raise ValueError(
                    f"无法找到 {norm_sym} 的量化特征（既不在 pending_ai_pack.json 中，本地 Parquet 亦无日线）"
                )

            ref_close = float(entry.get("ref_close_price") or cand_ctx.get("latest_close") or 0.0)
            if ref_close <= 0.0:
                raise ValueError(f"{norm_sym} 缺少有效的评估日收盘参考价")

            effective_regime = market_regime
            if effective_regime is None:
                pack_regime = pack_data.get("market_regime")
                if isinstance(pack_regime, dict) and str(pack_regime.get("as_of_date") or "") == stock_as_of:
                    effective_regime = pack_regime
                else:
                    effective_regime = load_safe_market_regime(
                        data_store_dir=cfg.data_store_dir,
                        as_of_date=stock_as_of,
                        benchmark_store=None,
                    )

            # 零未来函数匹配当日打板雷达特征（仅当 trade_date == stock_as_of 时补齐，严防历史日期泄密）
            eval_cand = cand_ctx
            if not cand_ctx.get("limit_up_features"):
                if stock_as_of not in radar_cache_by_date:
                    radar_cache_by_date[stock_as_of] = load_safe_limit_up_features_map(
                        cfg.data_store_dir,
                        stock_as_of,
                    )
                matched_lu = radar_cache_by_date[stock_as_of].get(norm_sym)
                if matched_lu:
                    eval_cand = {**cand_ctx, "limit_up_features": matched_lu}

            eff_track = str(
                entry.get("strategy_track")
                or cand_ctx.get("strategy_track")
                or cand_ctx.get("scoring_mode")
                or ("burst_swing" if cand_ctx.get("selection_source") == "burst_swing" else "v2_trend")
            ).strip().lower()
            if eff_track in ("burst_swing", "limit_up_relay"):
                eval_cand = {**eval_cand, "strategy_track": eff_track}
                rec_prompt_ver, _, _, rec_prompt_hash = resolve_prompt_bundle(eff_track)
            else:
                rec_prompt_ver = str(cand_ctx.get("prompt_version") or default_prompt_version)
                rec_prompt_hash = str(cand_ctx.get("prompt_hash") or default_prompt_hash)

            verdict = active_ump.evaluate(
                candidate=eval_cand,
                dashboard=raw_dashboard,
                capital_flow_summary=cand_ctx.get("capital_flow_summary"),
                market_regime=effective_regime,
                strategy_track=eff_track,
            )
            dashboard = reconcile_t1_plan_with_ump(
                dashboard=raw_dashboard,
                verdict=verdict,
                ref_close=ref_close,
                risk_cfg=cfg.small_cap_risk,
                strategy_track=eff_track,
            )

            news_raw = cand_ctx.get("news") if isinstance(cand_ctx.get("news"), dict) else None
            news_bundle = NewsBundle.model_validate(news_raw) if news_raw else NewsBundle(symbol=norm_sym, as_of_date=stock_as_of)

            record = AIDecisionRecord(
                run_id=run_id,
                as_of_date=stock_as_of,
                symbol=norm_sym,
                stock_name=str(entry.get("stock_name") or entry.get("name") or cand_ctx.get("name") or norm_sym),
                ref_close_price=round(ref_close, 4),
                quant_score=float(entry.get("quant_score") or cand_ctx.get("final_score") or 0.0),
                llm_rating=raw_dashboard.rating,
                final_rating=verdict.final_rating,
                ai_score=dashboard.ai_score,
                ump_verdict=verdict,
                dashboard=dashboard,
                news_status=news_bundle.status,
                news_count=len(news_bundle.items),
                dropped_future_news=news_bundle.dropped_future_count,
                dropped_unverified_news=news_bundle.dropped_unverified_count,
                model_name=clean_model,
                prompt_version=rec_prompt_ver,
                prompt_hash=rec_prompt_hash,
                is_mock=False,
                strategy_track=eff_track,
                created_at=now_sh.isoformat(timespec="seconds"),
            )
            records.append(record)
        except Exception as exc:
            if strict:
                raise ValueError(f"导入校验失败 ({norm_sym}): {exc}") from exc
            logger.error("导入 %s 失败（非严格模式已跳过）: %s", norm_sym, exc)
            errors[norm_sym] = str(exc)

    saved_ids = rec_repo.save_recommendations(records) if records else []

    ump_counts = {"pass": 0, "downgrade": 0, "veto": 0}
    rating_counts: Dict[str, int] = {}
    for rec in records:
        ump_counts[rec.ump_verdict.status] = ump_counts.get(rec.ump_verdict.status, 0) + 1
        rating_counts[rec.final_rating] = rating_counts.get(rec.final_rating, 0) + 1

    effective_as_of = records[0].as_of_date if records else (top_as_of or pack_data.get("as_of_date"))

    ai_json_path = cfg.data_store_dir / "ai_decisions.json"
    if sync_ai_decisions_json and records:
        ai_report = {
            "run_id": run_id,
            "as_of_date": effective_as_of,
            "model_name": clean_model,
            "is_mock": False,
            "bridge_source": str(in_file),
            "input_candidates_count": int(pack_data.get("input_candidates_count") or len(raw_entries)),
            "ai_top_limit": len(records),
            "evaluated_count": len(records),
            "error_count": len(errors),
            "saved_db_count": len(saved_ids),
            "saved_rec_ids": saved_ids,
            "ump_summary": ump_counts,
            "final_rating_summary": rating_counts,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "errors": errors,
            "decisions": [r.model_dump() for r in records],
        }
        ai_json_path.write_text(json.dumps(ai_report, ensure_ascii=False, indent=2), encoding="utf-8")

    backtest_summary: Dict[str, Any] = {}
    if run_backtest:
        bt = evaluate_recommendations(
            repository=rec_repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            settings=cfg,
            entry_mode=(entry_mode or cfg.backtest_entry_mode),
            include_mock=True,
            sync_benchmark=True,
            offline=offline,
            save_evals=True,
        )
        backtest_summary = {
            "entry_mode": bt["entry_mode"],
            "benchmark_sync": bt["benchmark_sync"],
            "recommendation_count": bt["recommendation_count"],
            "by_horizon": bt["by_horizon"],
            "by_trend_ride": bt.get("by_trend_ride"),
        }

    # 同步生成并原子落盘「每日 3 分钟聚焦行动台」（data_store/daily_focus_plan.json）
    focus_plan_summary: Dict[str, Any] = {}
    try:
        fp = build_daily_focus_plan(
            settings=cfg,
            as_of_date=effective_as_of,
            ai_decisions=[r.model_dump() for r in records],
            market_regime=market_regime or (pack_data.get("market_regime") if isinstance(pack_data.get("market_regime"), dict) else None),
            repository=rec_repo,
            external_focus_override=raw_focus_plan,
            source="antigravity_bridge",
            model_name=clean_model,
            save_to_disk=True,
        )
        focus_plan_summary = {
            "plan_date": fp.plan_date,
            "account_mode": fp.account_snapshot.account_mode,
            "focus_count": len(fp.focus_picks),
            "eliminated_count": len(fp.eliminated_warnings),
            "picks_symbols": [p.symbol for p in fp.focus_picks],
        }
    except Exception as exc:
        logger.warning("Bridge 导入后自动更新 daily_focus_plan.json 失败（降级跳过）: %s", exc)

    return {
        "status": "imported",
        "run_id": run_id,
        "as_of_date": effective_as_of,
        "model_name": clean_model,
        "is_mock": False,
        "prompt_version": default_prompt_version,
        "prompt_hash": default_prompt_hash,
        "imported_count": len(records),
        "saved_db_count": len(saved_ids),
        "saved_rec_ids": saved_ids,
        "error_count": len(errors),
        "errors": errors,
        "ump_summary": ump_counts,
        "final_rating_summary": rating_counts,
        "ai_decisions_json": str(ai_json_path) if sync_ai_decisions_json else None,
        "daily_focus_plan": focus_plan_summary,
        "backtest_summary": backtest_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "decisions_preview": [r.to_compact_summary() for r in records],
    }


def main() -> None:
    """Antigravity 零 API 桥接命令行入口（支持 export 与 import 子命令）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Antigravity 零 API 桥接工具：导出待研判数据包 / 导入研判结果并执行 UMP 拦截与短线扣费回测"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="导出待 Antigravity 研判的量化+防未来截断新闻数据包")
    p_exp.add_argument("--candidates-json", type=str, default="", help="Phase 2 候选 JSON 路径")
    p_exp.add_argument("--ai-top", type=int, default=0, help="导出前 N 只候选股（0 读取配置 AI_TOP_N）")
    p_exp.add_argument("--as-of-date", type=str, default="", help="可选防未来函数截断日期 YYYY-MM-DD")
    p_exp.add_argument("--offline", action="store_true", help="离线模式（不访问外部新闻接口，仅用缓存）")
    p_exp.add_argument("--out", type=str, default="", help="输出路径，默认 data_store/pending_ai_pack.json")

    p_imp = sub.add_parser("import", help="导入 Antigravity 产出的决策 JSON，执行强校验、UMP 拦截、入库与回测")
    p_imp.add_argument(
        "--input",
        type=str,
        default=str(settings.data_store_dir / DEFAULT_IMPORT_DECISIONS_NAME),
        help="待导入的决策 JSON 文件路径（默认 data_store/antigravity_decisions.json）",
    )
    p_imp.add_argument(
        "--pack",
        type=str,
        default=str(settings.data_store_dir / DEFAULT_PENDING_PACK_NAME),
        help="对应的待研判数据包路径（用于 UMP 裁判与新闻审计关联）",
    )
    p_imp.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_ANTIGRAVITY_MODEL,
        help="落库模型名称标识，默认 antigravity-gemini",
    )
    p_imp.add_argument(
        "--entry-mode",
        type=str,
        default="",
        choices=["", "next_open", "as_of_close"],
        help="刷新回测使用的成交口径（默认读取配置 next_open）",
    )
    p_imp.add_argument("--offline", action="store_true", help="离线模式（回测仅使用本地沪深 300 缓存）")
    p_imp.add_argument("--no-backtest", action="store_true", help="仅校验入库，跳过短线扣费回测刷新")
    p_imp.add_argument("--non-strict", action="store_true", help="单股校验失败时跳过而非整体中断")

    args = parser.parse_args()

    if args.command == "export":
        res = export_pending_ai_pack(
            candidates_json_path=args.candidates_json.strip() or None,
            settings=settings,
            ai_top_n=args.ai_top if args.ai_top > 0 else settings.ai_top_n,
            as_of_date=args.as_of_date.strip() or None,
            offline=args.offline,
            output_path=args.out.strip() or None,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "import":
        res = import_antigravity_decisions(
            input_path=args.input,
            pack_path=args.pack,
            model_name=args.model_name,
            settings=settings,
            entry_mode=args.entry_mode.strip() or None,
            offline=args.offline,
            run_backtest=not args.no_backtest,
            strict=not args.non_strict,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
