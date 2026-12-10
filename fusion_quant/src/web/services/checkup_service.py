"""个股体检、总览视图、候选融合与离线缠论复盘图领域服务。"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from src.ai_agent.focus_planner import load_daily_focus_plan
from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL
from src.backtest.position_sizer import (
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from src.czsc_engine.adapter import (
    analyze_multi_period,
    build_chan_trade_advice,
    compute_key_price_levels,
)
from src.czsc_engine.chart import (
    compute_ai_decision_fingerprint,
    export_czsc_chart_html,
    is_chart_html_current,
    read_chart_ai_fingerprint,
)
from src.czsc_engine.funnel import _load_latest_cached_stock_names
from src.data.normalizer import normalize_symbol, to_plain_code
from src.data.providers.fuyao_provider import resolve_safe_financial_reports
from src.data.rate_limit import DailyLocalCache
from src.data.universe import UniversePolicy
from src.factors.mainline import build_mainline_top15_top10
from src.factors.momentum import compute_cross_section_momentum
from src.factors.stock_context import (
    _is_valid_stock_name,
    evaluate_single_stock_factors_with_context,
    resolve_stock_chinese_name,
)
from src.factors.strategies import (
    compute_final_aggressive_score,
    compute_v2_czsc_score,
)

from .context import TZ_SH, ServiceContext, _atomic_write_json, _now_sh_iso, _resolve_mine_tier

logger = logging.getLogger(__name__)


class CheckupService:
    """负责看板总览、每日候选池融合、单股详情、离线缠论复盘图渲染与实时单股体检。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def get_overview(self, active_jobs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """汇总本地行情仓、沪深 300 基准、大盘水位缓存、漏斗、AI 推荐与推送预览。"""
        cfg = self.ctx.settings
        storage = self.ctx.parquet_store.get_storage_summary()
        bench_df = self.ctx.bench_store.load_bars(cfg.benchmark_symbol or DEFAULT_BENCHMARK_SYMBOL)
        bench_summary = {
            "symbol": cfg.benchmark_symbol or DEFAULT_BENCHMARK_SYMBOL,
            "rows": int(len(bench_df)),
            "min_date": bench_df["dt"].min().strftime("%Y-%m-%d") if not bench_df.empty else None,
            "max_date": bench_df["dt"].max().strftime("%Y-%m-%d") if not bench_df.empty else None,
        }

        top_data = self.ctx.load_top_candidates_file()
        ai_data = self.ctx.load_ai_decisions_file()
        all_recs = self.ctx.rec_repo.list_recommendations(include_mock=True)
        real_rec_cnt = sum(1 for r in all_recs if not r.get("is_mock"))
        mock_rec_cnt = len(all_recs) - real_rec_cnt
        available_dates = self.ctx.list_available_dates()
        recent_sync_logs = self.ctx.app_sqlite.list_recent_sync_logs(limit=8)

        previews = sorted(cfg.notify_preview_dir.glob("notify_*.md"), reverse=True)[:5]
        charts = sorted(cfg.charts_dir.glob("*.html"), reverse=True)
        market_regime = self.ctx.load_market_regime_cache()
        fp_raw = load_daily_focus_plan(cfg)
        fp_picks = fp_raw.get("focus_picks") or []
        focus_plan_summary = {
            "exists": bool(fp_raw and fp_raw.get("plan_date")),
            "plan_date": fp_raw.get("plan_date"),
            "generated_at": fp_raw.get("generated_at"),
            "source": fp_raw.get("source"),
            "account_mode": (fp_raw.get("account_snapshot") or {}).get("account_mode", "empty_cash"),
            "focus_count": len(fp_picks),
            "eliminated_count": len(fp_raw.get("eliminated_warnings") or []),
            "primary_symbol": fp_picks[0].get("symbol") if fp_picks and isinstance(fp_picks[0], dict) else None,
            "primary_name": fp_picks[0].get("name") if fp_picks and isinstance(fp_picks[0], dict) else None,
        }

        # 若 SQLite 已落库主线 Top 15×10 快照，则自动丰富 hot_concepts_top15 的连榜天数/入围数与来源标记
        hot_concepts_out = list(top_data.get("hot_concepts_top15") or [])
        ml_dates = self.ctx.rec_repo.list_hot_concept_dates()
        mainline_summary: Dict[str, Any] = {
            "has_data": bool(ml_dates),
            "latest_date": ml_dates[0] if ml_dates else None,
            "stored_dates_count": len(ml_dates),
            "available_dates": ml_dates,
            "concept_count": 0,
            "unique_symbols_count": 0,
            "v2_qualified_unique_count": 0,
            "multi_concept_symbols_count": 0,
        }
        if ml_dates:
            try:
                ml_snap = self.ctx.rec_repo.get_hot_concept_snapshot(as_of_date=ml_dates[0], short_window=10)
                if ml_snap.get("status") == "ok":
                    sm = ml_snap.get("summary") or {}
                    mainline_summary.update(
                        {
                            "concept_count": int(sm.get("concept_count") or 0),
                            "unique_symbols_count": int(sm.get("unique_symbols_count") or 0),
                            "v2_qualified_unique_count": int(sm.get("v2_qualified_unique_count") or 0),
                            "multi_concept_symbols_count": int(sm.get("multi_concept_symbols_count") or 0),
                        }
                    )
                    by_name = {str(c.get("concept_name") or c.get("name")): c for c in (ml_snap.get("concepts") or [])}
                    top_dt = str(top_data.get("as_of_date") or top_data.get("market_latest_date") or "")
                    if not hot_concepts_out or ml_dates[0] >= top_dt:
                        hot_concepts_out = [
                            {
                                "index_code": c.get("concept_code") or "",
                                "name": c.get("concept_name") or "",
                                "ret_5d_pct": c.get("ret_5d_pct"),
                                "appear_10d": c.get("appear_10d", 1),
                                "streak_days": c.get("streak_days", 1),
                                "top10_count": c.get("top10_count", 0),
                                "v2_qualified_count": c.get("v2_qualified_count", 0),
                                "constituent_total": c.get("constituent_total", 0),
                                "source_status": c.get("source_status", "ths"),
                            }
                            for c in (ml_snap.get("concepts") or [])
                        ]
                    else:
                        enriched_hc = []
                        for hc in hot_concepts_out:
                            if isinstance(hc, dict):
                                nm = str(hc.get("name") or hc.get("concept_name") or "")
                                m_c = by_name.get(nm)
                                if m_c:
                                    enriched_hc.append(
                                        {
                                            **hc,
                                            "appear_10d": m_c.get("appear_10d", 1),
                                            "streak_days": m_c.get("streak_days", 1),
                                            "top10_count": m_c.get("top10_count", 0),
                                            "v2_qualified_count": m_c.get("v2_qualified_count", 0),
                                            "source_status": m_c.get("source_status", "ths"),
                                        }
                                    )
                                    continue
                            enriched_hc.append(hc)
                        hot_concepts_out = enriched_hc
            except Exception as exc:
                logger.debug("总览聚合主线 Top 15×10 摘要跳过: %s", exc)

        watchlist_rows = self.ctx.app_sqlite.list_watchlist()
        burst_data = self.ctx.load_burst_candidates_file()
        hot_stocks_out, skyrocket_stocks_out, dual_hot_count = self._enrich_hot_rank_lists(
            top_data.get("hot_stocks_top10") or [],
            top_data.get("skyrocket_stocks_top10") or [],
            top_data=top_data,
            burst_data=burst_data,
            watchlist_symbols={str(r.get("symbol") or "") for r in watchlist_rows if r.get("symbol")},
        )

        return {
            "available_dates": available_dates,
            "latest_date": available_dates[0] if available_dates else storage.get("max_date"),
            "storage_summary": storage,
            "benchmark_summary": bench_summary,
            "market_regime": market_regime or None,
            "fuyao_configured": bool(cfg.fuyao_api_key.strip() or self.ctx._fuyao_override is not None),
            "llm_configured": bool(cfg.llm_api_key.strip()),
            "universe_policy": UniversePolicy.from_settings(cfg).to_dict(),
            "aggressive_filter": cfg.aggressive_filter.model_dump(),
            "small_cap_risk": cfg.small_cap_risk.model_dump(),
            "hot_concepts_top15": hot_concepts_out,
            "mainline_summary": mainline_summary,
            "hot_stocks_top10": hot_stocks_out,
            "skyrocket_stocks_top10": skyrocket_stocks_out,
            "dual_hot_count": dual_hot_count,
            "concept_fallback": bool(top_data.get("concept_fallback", False)),
            "money_flow_fallback": bool(top_data.get("money_flow_fallback", False)),
            "hot_list_fallback": bool(top_data.get("hot_list_fallback", False)),
            "funnel_stats": top_data.get("funnel_stats") or {},
            "mine_rejected_detail": top_data.get("mine_rejected_detail") or [],
            "funnel_timings_sec": top_data.get("timings_sec") or {},
            "data_gate": self.ctx.get_last_data_gate(),
            "bridge_status": self.ctx.get_bridge_status(),
            "focus_plan_summary": focus_plan_summary,
            "latest_ai_summary": {
                "run_id": ai_data.get("run_id"),
                "as_of_date": ai_data.get("as_of_date"),
                "model_name": ai_data.get("model_name"),
                "is_mock": ai_data.get("is_mock"),
                "evaluated_count": ai_data.get("evaluated_count", 0),
                "ump_summary": ai_data.get("ump_summary") or {},
                "final_rating_summary": ai_data.get("final_rating_summary") or {},
            },
            "sqlite_counts": {
                "recommendations_total": len(all_recs),
                "recommendations_real": real_rec_cnt,
                "recommendations_mock": mock_rec_cnt,
                "charts_cached_count": len(charts),
                "watchlist_count": len(watchlist_rows),
            },
            "recent_sync_logs": recent_sync_logs,
            "recent_notify_previews": [p.name for p in previews],
            "active_jobs": active_jobs,
        }

    def get_daily_candidates(
        self,
        as_of_date: str | None = None,
        ump_status: str | None = None,
        final_rating: str | None = None,
        include_mock: bool = True,
        pool: str = "v2_trend",
    ) -> Dict[str, Any]:
        """融合当日 Phase 2 候选池（V2 稳健池或 BURST_SWING 爆发池）与 SQLite AI/UMP 推荐记录。"""
        cfg = self.ctx.settings
        eff_pool = "burst_swing" if str(pool or "").strip().lower() == "burst_swing" else "v2_trend"
        available_dates = self.ctx.list_available_dates()
        target_date = (as_of_date or "").strip() or (available_dates[0] if available_dates else None)

        top_data = (
            self.ctx.load_burst_candidates_file()
            if eff_pool == "burst_swing"
            else self.ctx.load_top_candidates_file()
        )
        top_date = top_data.get("as_of_date") or top_data.get("market_latest_date")
        recs = (
            self.ctx.rec_repo.list_recommendations(as_of_date=target_date, include_mock=include_mock)
            if target_date
            else self.ctx.rec_repo.list_recommendations(include_mock=include_mock)
        )
        # 同一日期同一股票若同时存在真实记录（如 antigravity-gemini）与 Mock 记录，优先展示非 Mock 真实记录
        rec_by_sym: Dict[str, Dict[str, Any]] = {}
        for r in recs:
            sym_k = str(r["symbol"])
            prev = rec_by_sym.get(sym_k)
            if prev is None or (not r["is_mock"], int(r["id"])) >= (not prev["is_mock"], int(prev["id"])):
                rec_by_sym[sym_k] = r

        merged_items: List[Dict[str, Any]] = []
        used_funnel = False

        if top_data.get("candidates") and (not target_date or target_date == top_date):
            used_funnel = True
            for c in top_data["candidates"]:
                sym = str(c["symbol"])
                rec = rec_by_sym.get(sym)
                cached_chart = self.ctx.find_cached_chart(sym, as_of_date=target_date)
                factors = c.get("factors") or {}
                scores_obj = c.get("scores") or {}
                cyq = factors.get("cyq") or {}
                czsc_daily = (c.get("czsc") or {}).get("daily") or {}
                mine = c.get("mine_clearance") or {}
                mine_tier = _resolve_mine_tier(mine)
                latest_close = float(c.get("latest_close") or 0.0)
                pos_plan = c.get("position_plan") or calculate_single_stock_position(
                    latest_close, cfg.small_cap_risk
                ).model_dump()
                item_track = str(
                    c.get("strategy_track")
                    or c.get("strategy_version")
                    or top_data.get("strategy_track")
                    or eff_pool
                ).strip().lower()
                eff_rcfg = (
                    cfg.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
                    if item_track in ("burst_swing", "limit_up_relay")
                    else cfg.small_cap_risk
                )
                staged_pos = calculate_staged_position_plan(latest_close, eff_rcfg).model_dump()
                dash = (rec["dashboard"] or {}) if rec else {}
                merged_items.append(
                    {
                        "rank": c.get("rank"),
                        "symbol": sym,
                        "name": c.get("name") or (rec["stock_name"] if rec else sym),
                        "as_of_date": target_date or c.get("latest_date"),
                        "latest_close": latest_close,
                        "pct_chg_1d": c.get("pct_chg_1d"),
                        "main_concept": c.get("main_concept") or factors.get("main_concept") or "非Top15主线",
                        "matched_concepts": c.get("matched_concepts") or factors.get("matched_concepts") or [],
                        "hot_rank": c.get("hot_rank", factors.get("hot_rank")),
                        "skyrocket_rank": c.get("skyrocket_rank", factors.get("skyrocket_rank")),
                        "hot_rank_change": c.get("hot_rank_change", factors.get("hot_rank_change")),
                        "is_skyrocket": bool(c.get("is_skyrocket", factors.get("is_skyrocket", False))),
                        "hot_bonus_score": c.get("hot_bonus_score", factors.get("hot_bonus_score")),
                        "mine_score": mine.get("score"),
                        "mine_risk_tier": mine_tier,
                        "mine_yellow_card": bool(mine_tier == "yellow_warn"),
                        "rps_5": c.get("rps_5", factors.get("rps_5")),
                        "rps_20": c.get("rps_20", factors.get("rps_20")),
                        "rps_60": c.get("rps_60", factors.get("rps_60")),
                        "bias_ma5_pct": c.get("bias_ma5_pct", factors.get("bias_ma5_pct")),
                        "dd_from_20h_pct": c.get("dd_from_20h_pct", factors.get("dd_from_20h_pct")),
                        "ma20_up": c.get("ma20_up", factors.get("ma20_up")),
                        "bull_ma_aligned": c.get("bull_ma_aligned", factors.get("bull_ma_aligned")),
                        "strategy_version": c.get("strategy_version") or top_data.get("strategy_version") or eff_pool,
                        "strategy_track": item_track,
                        "v2_trend_qualified": c.get("v2_trend_qualified", True),
                        "burst_swing_qualified": c.get("burst_swing_qualified", item_track == "burst_swing"),
                        "czsc_v2_tags": c.get("czsc_v2_tags") or [],
                        "avg_amplitude_20d": c.get("avg_amplitude_20d", factors.get("avg_amplitude_20d")),
                        "avg_turnover_5d": c.get("avg_turnover_5d", factors.get("avg_turnover_5d")),
                        "latest_turnover": c.get("latest_turnover", factors.get("latest_turnover")),
                        "vol_ratio_5_20": c.get("vol_ratio_5_20", factors.get("vol_ratio_5_20")),
                        "close_strength": c.get("close_strength", factors.get("close_strength")),
                        "atr20_pct": c.get("atr20_pct", factors.get("atr20_pct")),
                        "atr5_pct": c.get("atr5_pct", factors.get("atr5_pct")),
                        "atr_ratio_5_20": c.get("atr_ratio_5_20", factors.get("atr_ratio_5_20")),
                        "atr5_pct_rank_60d": c.get("atr5_pct_rank_60d", factors.get("atr5_pct_rank_60d")),
                        "is_shrink_pullback": bool(c.get("is_shrink_pullback", factors.get("is_shrink_pullback", False))),
                        "is_atr_contraction": bool(c.get("is_atr_contraction", factors.get("is_atr_contraction", False))),
                        "limit_up_count_20d": c.get("limit_up_count_20d", factors.get("limit_up_count_20d", 0)),
                        "planned_shares": pos_plan.get("shares", 0),
                        "planned_lots": pos_plan.get("lots", 0),
                        "capital_utilization_pct": pos_plan.get("capital_utilization_pct", 0.0),
                        "low_utilization_warning": bool(pos_plan.get("low_utilization_warning", False)),
                        "position_plan": pos_plan,
                        "staged_position": staged_pos,
                        "final_score": c.get("final_score"),
                        "momentum_gene_score": scores_obj.get("momentum_gene_score"),
                        "flow_resonance_score": scores_obj.get("flow_resonance_score"),
                        "vp_score": scores_obj.get("vp_score"),
                        "cyq_score": scores_obj.get("cyq_score"),
                        "czsc_score": scores_obj.get("czsc_score"),
                        "profit_ratio_pct": cyq.get("profit_ratio_pct"),
                        "concentration_90_pct": cyq.get("concentration_90_pct"),
                        "norm_concentration": cyq.get("norm_concentration"),
                        "hit_strategy_labels": factors.get("hit_tags") or factors.get("hit_strategy_labels") or [],
                        "zs_position_label": czsc_daily.get("zs_position_label", ""),
                        "has_ai_decision": rec is not None,
                        "ai_score": rec["ai_score"] if rec else None,
                        "llm_rating": rec["llm_rating"] if rec else None,
                        "final_rating": rec["final_rating"] if rec else None,
                        "ump_status": rec["ump_status"] if rec else None,
                        "ump_rules": [
                            h.get("rule_name") or h.get("rule_code")
                            for h in (rec["ump_reasons"] if rec else [])
                            if isinstance(h, dict)
                        ],
                        "core_conclusion": dash.get("core_conclusion") if rec else None,
                        "t1_plan": dash.get("t1_plan") if rec else None,
                        "model_name": rec["model_name"] if rec else None,
                        "is_mock": rec["is_mock"] if rec else None,
                        "has_cached_chart": cached_chart is not None,
                        "chart_url": (
                            f"/charts/{cached_chart.name}"
                            if cached_chart is not None
                            else f"/api/stocks/{sym}/chart"
                            + (f"?as_of_date={target_date}" if target_date else "")
                        ),
                    }
                )
        else:
            for idx, rec in enumerate(recs, start=1):
                sym = str(rec["symbol"])
                cached_chart = self.ctx.find_cached_chart(sym, as_of_date=rec["as_of_date"])
                dash = rec.get("dashboard") or {}
                pos_plan = calculate_single_stock_position(
                    float(rec["ref_close_price"]), cfg.small_cap_risk
                ).model_dump()
                merged_items.append(
                    {
                        "rank": idx,
                        "symbol": sym,
                        "name": rec["stock_name"],
                        "as_of_date": rec["as_of_date"],
                        "latest_close": rec["ref_close_price"],
                        "pct_chg_1d": None,
                        "main_concept": "-",
                        "matched_concepts": [],
                        "hot_rank": None,
                        "skyrocket_rank": None,
                        "hot_rank_change": None,
                        "is_skyrocket": False,
                        "hot_bonus_score": None,
                        "mine_score": None,
                        "mine_risk_tier": "unknown",
                        "mine_yellow_card": False,
                        "rps_5": None,
                        "rps_20": None,
                        "rps_60": None,
                        "dd_from_20h_pct": None,
                        "ma20_up": None,
                        "bull_ma_aligned": None,
                        "strategy_version": cfg.strategy_version,
                        "strategy_track": rec.get("strategy_track") or cfg.strategy_version,
                        "v2_trend_qualified": None,
                        "czsc_v2_tags": [],
                        "avg_amplitude_20d": None,
                        "avg_turnover_5d": None,
                        "latest_turnover": None,
                        "vol_ratio_5_20": None,
                        "close_strength": None,
                        "atr20_pct": None,
                        "atr5_pct": None,
                        "atr_ratio_5_20": None,
                        "atr5_pct_rank_60d": None,
                        "is_shrink_pullback": False,
                        "is_atr_contraction": False,
                        "limit_up_count_20d": None,
                        "planned_shares": pos_plan.get("shares", 0),
                        "planned_lots": pos_plan.get("lots", 0),
                        "capital_utilization_pct": pos_plan.get("capital_utilization_pct", 0.0),
                        "low_utilization_warning": bool(pos_plan.get("low_utilization_warning", False)),
                        "position_plan": pos_plan,
                        "final_score": rec["quant_score"],
                        "momentum_gene_score": None,
                        "flow_resonance_score": None,
                        "vp_score": None,
                        "cyq_score": None,
                        "czsc_score": None,
                        "profit_ratio_pct": None,
                        "concentration_90_pct": None,
                        "norm_concentration": None,
                        "hit_strategy_labels": [],
                        "zs_position_label": "",
                        "has_ai_decision": True,
                        "ai_score": rec["ai_score"],
                        "llm_rating": rec["llm_rating"],
                        "final_rating": rec["final_rating"],
                        "ump_status": rec["ump_status"],
                        "ump_rules": [
                            h.get("rule_name") or h.get("rule_code")
                            for h in (rec.get("ump_reasons") or [])
                            if isinstance(h, dict)
                        ],
                        "core_conclusion": dash.get("core_conclusion"),
                        "t1_plan": dash.get("t1_plan"),
                        "model_name": rec["model_name"],
                        "is_mock": rec["is_mock"],
                        "has_cached_chart": cached_chart is not None,
                        "chart_url": (
                            f"/charts/{cached_chart.name}"
                            if cached_chart is not None
                            else f"/api/stocks/{sym}/chart?as_of_date={rec['as_of_date']}"
                        ),
                    }
                )

        if ump_status and ump_status != "all":
            merged_items = [x for x in merged_items if x.get("ump_status") == ump_status]
        if final_rating and final_rating != "all":
            merged_items = [x for x in merged_items if x.get("final_rating") == final_rating]

        # 严格零未来函数注入每只标的近 10 日/20 日入选 Top 20 频次与排名轨迹
        if merged_items and target_date:
            try:
                app_stats = self.ctx.rec_repo.compute_top20_appearance_stats(
                    as_of_date=target_date,
                    symbols=[str(x["symbol"]) for x in merged_items if x.get("symbol")],
                    short_window=10,
                    long_window=20,
                    current_candidates=top_data.get("candidates") if used_funnel else None,
                )
                for item in merged_items:
                    st = app_stats.get(str(item.get("symbol") or ""))
                    if st:
                        item["appear_10d"] = st["appear_10d"]
                        item["appear_20d"] = st["appear_20d"]
                        item["consecutive_days"] = st["consecutive_days"]
                        item["prev_rank"] = st["prev_rank"]
                        item["rank_delta"] = st["rank_delta"]
                        item["freq_tier"] = st["freq_tier"]
                        item["freq_label"] = st["freq_label"]
                        item["first_seen_date_20d"] = st["first_seen_date_20d"]
                        item["gain_since_first_seen_pct"] = st["gain_since_first_seen_pct"]
                        item["window_10d_days"] = st["window_10d_days"]
                        item["window_20d_days"] = st["window_20d_days"]
                        item["history_trail"] = st["history_trail"]
            except Exception as exc:
                logger.debug("注入主线 Top 20 历史频次统计失败: %s", exc)

        return {
            "as_of_date": target_date,
            "available_dates": available_dates,
            "pool": eff_pool,
            "source": f"{eff_pool}_funnel+sqlite" if (used_funnel and eff_pool == "burst_swing") else ("funnel+sqlite" if used_funnel else "sqlite_history"),
            "market_regime": self.ctx.load_market_regime_cache() or None,
            "count": len(merged_items),
            "items": merged_items,
        }

    def ensure_stock_chart(
        self,
        symbol: str,
        as_of_date: str | None = None,
        force_rebuild: bool = False,
        stock_name_hint: str | None = None,
        extra_badges_override: List[Dict[str, str]] | None = None,
        ai_decision: Dict[str, Any] | None = None,
        custom_markers: List[Dict[str, Any]] | None = None,
        ai_overrides: Dict[str, Any] | None = None,
        *,
        export_chart_fn: Callable[..., Path] | None = None,
    ) -> Path:
        """
        确保指定标的的离线 lightweight-charts 缠论 HTML 图存在；
        若尚未导出、模板过期、AI 决策指纹变化或传入 AI 自定义标注/价位覆盖，则基于本地 Parquet 重建落盘。
        """
        cfg = self.ctx.settings
        norm_sym = normalize_symbol(symbol)
        cutoff = (as_of_date or "").strip() or None

        daily_df = self.ctx.parquet_store.query_daily_bars(
            symbols=[norm_sym],
            as_of_date=cutoff,
            include_turnover_rate=False,
        )
        if daily_df.empty:
            raise FileNotFoundError(f"本地 Parquet 仓缺少 {norm_sym} 的日线数据")

        actual_latest = daily_df["dt"].max().strftime("%Y-%m-%d")
        safe_sym = norm_sym.replace(".", "_")
        target = cfg.charts_dir / f"{safe_sym}_{actual_latest}.html"

        # 优先匹配当日 AI 决策（真实记录优先于 Mock），以便图上价位线严格对齐 AI + T+1 计划
        matched_ai = ai_decision
        if matched_ai is None:
            recs = self.ctx.rec_repo.list_recommendations(as_of_date=cutoff or actual_latest, include_mock=True)
            sym_recs = [r for r in recs if r.get("symbol") == norm_sym]
            if sym_recs:
                matched_ai = max(sym_recs, key=lambda r: (not r["is_mock"], int(r["id"])))

        expected_ai_fp = compute_ai_decision_fingerprint(
            matched_ai,
            custom_markers=custom_markers,
            ai_overrides=ai_overrides,
        )
        if target.exists() and not force_rebuild and is_chart_html_current(target):
            cached_ai_fp = read_chart_ai_fingerprint(target)
            # 指纹一致直接命中缓存；向下兼容旧版未写指纹注释且当前无 AI 决策/自定义标注的纯量化图
            if cached_ai_fp == expected_ai_fp or (
                cached_ai_fp is None and matched_ai is None and not custom_markers and not ai_overrides
            ):
                return target

        stock_name = stock_name_hint or norm_sym
        extra_badges: List[Dict[str, str]] = list(extra_badges_override or [])

        if not extra_badges:
            top_data = self.ctx.load_top_candidates_file()
            for c in top_data.get("candidates") or []:
                if c.get("symbol") == norm_sym:
                    stock_name = str(c.get("name") or stock_name)
                    if not cutoff or cutoff == c.get("latest_date"):
                        extra_badges.append({"text": f"综合分: {c['final_score']:.1f}", "kind": "accent"})
                    break

            if matched_ai is not None:
                stock_name = str(matched_ai.get("stock_name") or stock_name)
                extra_badges.append(
                    {
                        "text": f"AI: {matched_ai['final_rating']} (UMP:{matched_ai['ump_status']})",
                        "kind": "good" if matched_ai["ump_status"] == "pass" else "",
                    }
                )
            stock_name = resolve_stock_chinese_name(
                norm_sym,
                cfg,
                name_hints=(stock_name,),
                top_data=top_data,
            )
        else:
            stock_name = resolve_stock_chinese_name(
                norm_sym,
                cfg,
                name_hints=(stock_name,),
            )

        czsc_res = analyze_multi_period(daily_df, use_weekly_fallback=True)
        active_export = export_chart_fn or export_czsc_chart_html
        return active_export(
            symbol=norm_sym,
            daily_df=daily_df,
            czsc_result=czsc_res,
            out_dir=cfg.charts_dir,
            stock_name=stock_name,
            extra_badges=extra_badges or None,
            ai_decision=matched_ai,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
            custom_markers=custom_markers,
            ai_overrides=ai_overrides,
        )

    def render_custom_stock_chart(
        self,
        symbol: str,
        *,
        name: str | None = None,
        as_of_date: str | None = None,
        stop_loss: float | None = None,
        support: float | None = None,
        resistance: float | None = None,
        buy_price: float | None = None,
        reduce_price: float | None = None,
        advice_summary: str | None = None,
        buy_plan: str | None = None,
        reduce_plan: str | None = None,
        stop_loss_rule: str | None = None,
        custom_markers: List[Dict[str, Any]] | None = None,
        refresh: bool = False,
        ensure_chart_fn: Callable[..., Path] | None = None,
    ) -> Dict[str, Any]:
        """
        渲染带缠论买卖点与 AI 确认价位/自定义标注的 100% 离线复盘图（供 Web 标注端点与统一 MCP 共享）。
        若本地缺 K 线或 refresh=True，自动按多源路由器补齐日线并落盘 Parquet 后渲染。
        """
        cfg = self.ctx.settings
        norm_sym = normalize_symbol(symbol)
        cutoff = (as_of_date or "").strip() or None
        daily_df = (
            pd.DataFrame()
            if refresh
            else self.ctx.parquet_store.query_daily_bars(
                symbols=[norm_sym],
                as_of_date=cutoff,
                include_turnover_rate=False,
            )
        )
        if daily_df.empty:
            end_dt = cutoff or datetime.now(TZ_SH).strftime("%Y-%m-%d")
            start_dt = (datetime.strptime(end_dt, "%Y-%m-%d") - timedelta(days=int(cfg.default_history_days))).strftime("%Y-%m-%d")
            router, owns_router = self.ctx.build_router()
            try:
                fetched_map = router.fetch_daily_bars_batch([norm_sym], start_date=start_dt, end_date=end_dt, adjust=cfg.default_adjust)
                df_new = fetched_map.get(norm_sym)
                if df_new is not None and not df_new.empty:
                    self.ctx.parquet_store.upsert_daily_bars(df_new)
                    daily_df = self.ctx.parquet_store.query_daily_bars(
                        symbols=[norm_sym],
                        as_of_date=cutoff,
                        include_turnover_rate=False,
                    )
            finally:
                if owns_router:
                    router.close()

        if daily_df.empty:
            raise FileNotFoundError(f"无法获取 {norm_sym} 的日线数据，离线复盘图生成失败")

        ai_overrides = {
            k: v
            for k, v in {
                "stop_loss": stop_loss,
                "support": support,
                "resistance": resistance,
                "buy_price": buy_price,
                "reduce_price": reduce_price,
                "advice_summary": advice_summary,
                "buy_plan": buy_plan,
                "reduce_plan": reduce_plan,
                "stop_loss_rule": stop_loss_rule,
            }.items()
            if v is not None
        }
        has_custom = bool(ai_overrides) or bool(custom_markers)
        active_ensure = ensure_chart_fn or self.ensure_stock_chart
        chart_path = active_ensure(
            norm_sym,
            as_of_date=cutoff,
            force_rebuild=has_custom or refresh,
            stock_name_hint=name,
            custom_markers=custom_markers,
            ai_overrides=ai_overrides or None,
        )
        czsc_res = analyze_multi_period(daily_df, use_weekly_fallback=True)
        levels = compute_key_price_levels(
            daily_df,
            czsc_result=czsc_res,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
        )
        for k in ("stop_loss", "support", "resistance", "buy_price", "reduce_price"):
            if ai_overrides.get(k) is not None:
                levels[k] = round(float(ai_overrides[k]), 2)
        if has_custom:
            levels["source"] = "confirmed"
        advice = build_chan_trade_advice(
            daily_df,
            czsc_result=czsc_res,
            key_levels=levels,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
        )
        if has_custom:
            advice["source"] = "confirmed"
            advice["source_label"] = "AI 分析确认 + 缠论结构"
            if ai_overrides.get("buy_price") is not None:
                advice["buy_price"] = round(float(ai_overrides["buy_price"]), 2)
            if ai_overrides.get("reduce_price") is not None:
                advice["reduce_price"] = round(float(ai_overrides["reduce_price"]), 2)
            if ai_overrides.get("stop_loss") is not None:
                advice["stop_loss_price"] = round(float(ai_overrides["stop_loss"]), 2)
            if ai_overrides.get("advice_summary"):
                advice["action_bias"] = str(ai_overrides["advice_summary"])
                advice["summary"] = str(ai_overrides["advice_summary"])
            if ai_overrides.get("buy_plan"):
                advice["buy_plan"] = str(ai_overrides["buy_plan"])
            if ai_overrides.get("reduce_plan"):
                advice["reduce_plan"] = str(ai_overrides["reduce_plan"])
            if ai_overrides.get("stop_loss_rule"):
                advice["stop_loss_rule"] = str(ai_overrides["stop_loss_rule"])

        return {
            "symbol": norm_sym,
            "code": norm_sym,
            "name": name or norm_sym,
            "chart_path": str(chart_path),
            "chart_url": f"/charts/{chart_path.name}",
            "ai_fingerprint": read_chart_ai_fingerprint(chart_path),
            "signals": list(czsc_res.resonance_signals) + list(czsc_res.daily.signals),
            "last_zs_position": czsc_res.daily.zs_position_label,
            "pending_bi": czsc_res.daily.pending_bi,
            "forming_zhongshu": czsc_res.daily.forming_zhongshu,
            "bs_points": (czsc_res.daily.bs_points or [])[-8:],
            "custom_markers_count": len(custom_markers or []),
            "levels": levels,
            "chan_advice": advice,
        }

    def get_stock_detail(
        self,
        symbol: str,
        as_of_date: str | None = None,
        strategy_track: str | None = None,
        *,
        ensure_chart_fn: Callable[..., Path] | None = None,
    ) -> Dict[str, Any]:
        """返回单只股票的完整量化/CYQ/缠论结构、AI 决策仪表盘卡片、UMP 裁决与交互图地址。"""
        cfg = self.ctx.settings
        norm_sym = normalize_symbol(symbol)
        cutoff = (as_of_date or "").strip() or None
        explicit_track = (strategy_track or "").strip().lower() or None

        top_data = self.ctx.load_top_candidates_file()
        burst_data = self.ctx.load_burst_candidates_file()
        top_date = top_data.get("as_of_date") or top_data.get("market_latest_date")
        burst_date = burst_data.get("as_of_date") or burst_data.get("market_latest_date")

        cand_match: Dict[str, Any] | None = None
        search_pools = (
            [(burst_data, burst_date), (top_data, top_date)]
            if explicit_track == "burst_swing"
            else [(top_data, top_date), (burst_data, burst_date)]
        )
        for pool_data, p_date in search_pools:
            if not cutoff or cutoff == p_date:
                for c in pool_data.get("candidates") or []:
                    if c.get("symbol") == norm_sym:
                        cand_match = c
                        break
            if cand_match is not None:
                break

        recs = self.ctx.rec_repo.list_recommendations(as_of_date=cutoff, include_mock=True)
        sym_recs = [r for r in recs if r.get("symbol") == norm_sym]
        rec_match: Dict[str, Any] | None = (
            max(sym_recs, key=lambda r: (not r["is_mock"], int(r["id"]))) if sym_recs else None
        )

        wl_name = ""
        wl_note = ""
        try:
            for w in self.ctx.app_sqlite.list_watchlist():
                if w.get("symbol") == norm_sym:
                    wl_name = str(w.get("name") or "").strip()
                    wl_note = str(w.get("note") or "").strip()
                    break
        except Exception:
            pass

        pack_data = self.ctx.load_pending_ai_pack_file()
        factors_dict: Dict[str, Any] = {}
        czsc_dict: Dict[str, Any] = {}
        mine_dict: Dict[str, Any] = {}
        latest_close: float | None = None
        latest_date: str | None = cutoff
        strategy_ver = str(
            explicit_track
            or (cand_match or {}).get("strategy_track")
            or (cand_match or {}).get("strategy_version")
            or (rec_match or {}).get("strategy_track")
            or cfg.strategy_version
            or "v2_trend"
        ).strip().lower()
        v2_qualified: Optional[bool] = None
        v2_reject_reasons: List[str] = []
        inflow_daily_series: List[float] = []
        resolved_stock_name: str = ""

        if cand_match is not None:
            factors_dict = cand_match.get("factors") or {}
            czsc_dict = cand_match.get("czsc") or {}
            mine_dict = cand_match.get("mine_clearance") or {}
            latest_close = cand_match.get("latest_close")
            latest_date = cand_match.get("latest_date")
            scores_dict = cand_match.get("scores") or {}
            strategy_ver = str(cand_match.get("strategy_version") or strategy_ver)
            v2_qualified = cand_match.get("v2_trend_qualified")
            v2_reject_reasons = list(cand_match.get("v2_reject_reasons") or [])
            pos_plan = cand_match.get("position_plan") or calculate_single_stock_position(
                float(latest_close or 0.0), cfg.small_cap_risk
            ).model_dump()
        else:
            scores_dict = {}
            pos_plan = None
            df = self.ctx.parquet_store.query_daily_bars(
                symbols=[norm_sym],
                as_of_date=cutoff,
                include_turnover_rate=True,
            )
            if not df.empty:
                eval_out = evaluate_single_stock_factors_with_context(
                    norm_sym,
                    df,
                    settings=cfg,
                    parquet_store=self.ctx.parquet_store,
                    as_of_date=cutoff,
                    adata_client=self.ctx.build_adata_client(),
                    name_hints=((rec_match or {}).get("stock_name"), wl_name),
                    top_data=top_data,
                    pack_data=pack_data,
                    scoring_mode=strategy_ver,
                )
                fac = eval_out.eval_result
                resolved_stock_name = eval_out.context.stock_name
                inflow_daily_series = list(eval_out.context.main_net_inflow_daily_3d or [])
                cz = analyze_multi_period(df, use_weekly_fallback=True)
                eff_czsc_score = compute_v2_czsc_score(cz)[0] if strategy_ver == "v2_trend" else float(cz.czsc_score)
                factors_dict = eval_out.factors_dict
                czsc_dict = cz.to_dict()
                latest_close = fac.latest_close
                latest_date = fac.latest_date
                v2_qualified = eval_out.v2_trend_qualified
                v2_reject_reasons = eval_out.v2_reject_reasons
                scores_dict = {
                    "momentum_gene_score": fac.momentum_gene_score,
                    "flow_resonance_score": fac.flow_resonance_score,
                    "czsc_score": round(float(eff_czsc_score), 2),
                    "cyq_score": fac.cyq.cyq_score,
                    "vp_score": fac.vp_score,
                }
                pos_plan = eval_out.position_plan.model_dump()

                # 若本地当日已有通达信扫雷缓存，零网络开销自动补全扫雷详情
                eff_mine_dt = eval_out.context.as_of_date or fac.latest_date
                plain_code = to_plain_code(norm_sym)
                if (
                    eff_mine_dt
                    and DailyLocalCache(cfg.cache_dir).get_dataframe(
                        "adata", f"mine_clearance_tdx_{plain_code}", cache_date=eff_mine_dt
                    )
                    is not None
                ):
                    try:
                        mine_dict = self.ctx.build_adata_client().get_mine_clearance_summary(
                            norm_sym,
                            min_safe_score=cfg.aggressive_filter.min_tdx_safe_score,
                            cache_date=eff_mine_dt,
                        )
                    except Exception:
                        pass

        if cand_match is None and rec_match is None and not factors_dict:
            raise FileNotFoundError(f"未找到标的 {norm_sym} 的本地行情或研判记录")

        stock_name = resolve_stock_chinese_name(
            norm_sym,
            cfg,
            name_hints=(
                (cand_match or {}).get("name"),
                (rec_match or {}).get("stock_name"),
                wl_name,
                resolved_stock_name,
            ),
            top_data=top_data,
            pack_data=pack_data,
        )

        # 补齐缠论买卖点/延伸笔/雏形以及三线锚点与缠论操作参考（毫秒级纯本地计算）
        key_price_levels: Dict[str, Any] = {}
        chan_advice: Dict[str, Any] = {}
        try:
            bars_for_chan = self.ctx.parquet_store.query_daily_bars(
                symbols=[norm_sym],
                as_of_date=cutoff or latest_date,
                include_turnover_rate=False,
            )
            if not bars_for_chan.empty:
                cz_live = analyze_multi_period(bars_for_chan, use_weekly_fallback=True)
                if not czsc_dict or "bs_points" not in (czsc_dict.get("daily") or {}):
                    czsc_dict = cz_live.to_dict()
                key_price_levels = compute_key_price_levels(
                    bars_for_chan,
                    czsc_result=cz_live,
                    ai_decision=rec_match,
                    hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
                )
                chan_advice = build_chan_trade_advice(
                    bars_for_chan,
                    czsc_result=cz_live,
                    key_levels=key_price_levels,
                    ai_decision=rec_match,
                    hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
                )
        except Exception as exc:
            logger.debug("补算 %s 缠论操作参考失败: %s", norm_sym, exc)

        chart_url: str | None = None
        active_ensure = ensure_chart_fn or self.ensure_stock_chart
        try:
            # 若当日离线图已存在且带有 AI 自定义确认指纹（且无同日新决策覆盖），直接复用避免冲刷 AI 标注
            cached_chart = self.ctx.find_cached_chart(norm_sym, as_of_date=cutoff or latest_date)
            cached_fp = read_chart_ai_fingerprint(cached_chart) if cached_chart is not None else None
            if cached_chart is not None and cached_fp not in (None, "none") and rec_match is None:
                chart_url = f"/charts/{cached_chart.name}"
            else:
                chart_path = active_ensure(
                    norm_sym,
                    as_of_date=cutoff or latest_date,
                    stock_name_hint=stock_name,
                    ai_decision=rec_match,
                )
                chart_url = f"/charts/{chart_path.name}"
        except Exception as exc:
            logger.warning("生成 %s 缠论 HTML 图失败: %s", norm_sym, exc)

        eff_close = latest_close or (rec_match or {}).get("ref_close_price")
        if pos_plan is None and eff_close:
            pos_plan = calculate_single_stock_position(
                float(eff_close), cfg.small_cap_risk
            ).model_dump()

        mine_tier = _resolve_mine_tier(mine_dict)
        if isinstance(mine_dict, dict) and mine_dict:
            mine_dict = {**mine_dict, "risk_tier": mine_tier}

        # 尝试从已落盘的 pending_ai_pack.json 中零开销透出 Fuyao 估值快照、当日异动原因与财报核心指标
        cached_valuation: Optional[Dict[str, Any]] = None
        cached_anomaly: Optional[Dict[str, Any]] = None
        cached_financial: Optional[Dict[str, Any]] = None
        pack_as_of = str(pack_data.get("as_of_date") or "").strip()
        eff_date = (rec_match or {}).get("as_of_date") or latest_date
        if pack_data and (not eff_date or not pack_as_of or pack_as_of == eff_date):
            for it in pack_data.get("items") or []:
                if isinstance(it, dict) and str(it.get("symbol") or "").strip() == norm_sym:
                    if isinstance(it.get("valuation"), dict):
                        cached_valuation = it.get("valuation")
                    if isinstance(it.get("anomaly_analysis"), dict):
                        cached_anomaly = it.get("anomaly_analysis")
                    if isinstance(it.get("financial"), dict):
                        cached_financial = it.get("financial")
                    break
        if cached_financial is None:
            # 零网络开销兜底读取本地按报告期隔离的财报缓存（防未来函数）
            fin_cache = DailyLocalCache(cfg.cache_dir)
            for rep_code in resolve_safe_financial_reports(eff_date):
                hit = fin_cache.get_json("fuyao_financials", norm_sym, cache_date=rep_code)
                if isinstance(hit, dict) and hit.get("report"):
                    cached_financial = hit
                    break

        computed_quant_score = (cand_match or {}).get("final_score") or (rec_match or {}).get("quant_score")
        if computed_quant_score is None and scores_dict:
            computed_quant_score = compute_final_aggressive_score(
                momentum_gene_score=float(scores_dict.get("momentum_gene_score") or 0.0),
                flow_resonance_score=float(scores_dict.get("flow_resonance_score") or 0.0),
                czsc_score=float(scores_dict.get("czsc_score") or 0.0),
                cyq_score=float(scores_dict.get("cyq_score") or 0.0),
            )

        med_amt_yi = (cand_match or {}).get("median_amount_20d_yi")
        if med_amt_yi is None and factors_dict.get("median_amount_20d") is not None:
            med_amt_yi = round(float(factors_dict["median_amount_20d"]) / 1e8, 3)

        eff_rcfg = (
            cfg.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
            if strategy_ver in ("burst_swing", "limit_up_relay")
            else cfg.small_cap_risk
        )
        staged_pos = (
            calculate_staged_position_plan(float(eff_close), eff_rcfg).model_dump()
            if eff_close
            else None
        )

        return {
            "symbol": norm_sym,
            "name": stock_name,
            "watchlist_note": wl_note,
            "as_of_date": eff_date,
            "latest_close": eff_close,
            "pct_chg_1d": (cand_match or {}).get("pct_chg_1d", factors_dict.get("pct_chg_1d")),
            "rps_5": (cand_match or {}).get("rps_5", factors_dict.get("rps_5")),
            "rps_20": (cand_match or {}).get("rps_20", factors_dict.get("rps_20")),
            "rps_60": (cand_match or {}).get("rps_60", factors_dict.get("rps_60")),
            "dd_from_20h_pct": (cand_match or {}).get("dd_from_20h_pct", factors_dict.get("dd_from_20h_pct")),
            "ma20_up": (cand_match or {}).get("ma20_up", factors_dict.get("ma20_up")),
            "bull_ma_aligned": (cand_match or {}).get("bull_ma_aligned", factors_dict.get("bull_ma_aligned")),
            "strategy_version": strategy_ver,
            "strategy_track": strategy_ver,
            "staged_position": staged_pos,
            "v2_trend_qualified": v2_qualified,
            "v2_reject_reasons": v2_reject_reasons,
            "median_amount_20d_yi": med_amt_yi,
            "max_gain_20d": (cand_match or {}).get("max_gain_20d", factors_dict.get("max_gain_20d")),
            "main_net_inflow_3d": (cand_match or {}).get("main_net_inflow_3d", factors_dict.get("main_net_inflow_3d")),
            "main_net_inflow_daily_3d": (cand_match or {}).get("main_net_inflow_daily_3d") or inflow_daily_series or [],
            "main_concept": (cand_match or {}).get("main_concept") or factors_dict.get("main_concept") or "非Top15主线",
            "matched_concepts": (cand_match or {}).get("matched_concepts") or factors_dict.get("matched_concepts") or [],
            "hot_rank": (cand_match or {}).get("hot_rank", factors_dict.get("hot_rank")),
            "skyrocket_rank": (cand_match or {}).get("skyrocket_rank", factors_dict.get("skyrocket_rank")),
            "hot_rank_change": (cand_match or {}).get("hot_rank_change", factors_dict.get("hot_rank_change")),
            "is_skyrocket": bool((cand_match or {}).get("is_skyrocket", factors_dict.get("is_skyrocket", False))),
            "hot_bonus_score": (cand_match or {}).get("hot_bonus_score", factors_dict.get("hot_bonus_score")),
            "mine_risk_tier": mine_tier,
            "position_plan": pos_plan,
            "quant_score": computed_quant_score,
            "scores": scores_dict,
            "valuation": cached_valuation,
            "anomaly_analysis": cached_anomaly,
            "financial": cached_financial,
            "factors": factors_dict,
            "czsc": czsc_dict,
            "key_price_levels": key_price_levels,
            "chan_advice": chan_advice,
            "mine_clearance": mine_dict,
            "ai_decision": rec_match,
            "chart_url": chart_url,
        }

    def run_stock_checkup(
        self,
        symbol: str,
        refresh: bool = True,
        history_days: int = 365,
        include_mine: bool = True,
        strategy_track: str | None = None,
        *,
        export_chart_fn: Callable[..., Path] | None = None,
    ) -> Dict[str, Any]:
        """
        实时单股体检：
        1. 优先通过 Fuyao 主源（失败自动降级 AkShare → Baostock）拉取最新前复权日 K 并增量合并至本地 Parquet；
        2. 若配置 FUYAO_API_KEY，补充拉取估值快照（PE/PB/PS/PCF）与最新行情快照；
        3. 计算四维强动量策略、210 日 CYQ 筹码分布、通达信扫雷与 czsc==1.0.2 多周期缠论结构；
        4. 生成最新离线 HTML 缠论复盘图，返回完整结构化诊断包。
        """
        t0 = time.perf_counter()
        cfg = self.ctx.settings
        norm_sym = normalize_symbol(symbol)
        now_sh = datetime.now(TZ_SH)
        end_date = now_sh.strftime("%Y-%m-%d")
        start_date = (now_sh - timedelta(days=max(90, int(history_days)))).strftime("%Y-%m-%d")

        provider_used = "local_parquet"
        fallback_events: List[Dict[str, str]] = []
        warnings: List[str] = []
        fetched_rows = 0

        # 1. 拉取并落盘最新日 K（在线失败时自动回退本地 Parquet）
        if refresh:
            router, owns_router = self.ctx.build_router()
            try:
                fetched_df, used_name, fb_events = router.fetch_daily_bars_with_meta(
                    symbol=norm_sym,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=cfg.default_adjust,
                )
                fallback_events.extend(fb_events)
                if fetched_df is not None and not fetched_df.empty:
                    self.ctx.parquet_store.upsert_daily_bars(fetched_df)
                    provider_used = used_name
                    fetched_rows = int(len(fetched_df))
                else:
                    warnings.append("在线日线返回空数据，已回退使用本地 Parquet 缓存")
            except Exception as exc:
                warnings.append(f"在线刷新日线失败（{exc}），已尝试回退本地 Parquet")
                logger.warning("单股体检刷新 %s 日线失败: %s", norm_sym, exc)
            finally:
                if owns_router:
                    router.close()

        daily_df = self.ctx.parquet_store.query_daily_bars(symbols=[norm_sym], include_turnover_rate=True)
        if daily_df.empty:
            raise FileNotFoundError(
                f"无法获取 {norm_sym} 的日线数据（在线刷新失败且本地 Parquet 无历史记录）"
            )

        # 2. 拉取 Fuyao 估值快照 + 实时行情快照 + 最新已披露财报核心指标（失败降级跳过，不中断主流程）
        valuation: Optional[Dict[str, Any]] = None
        price_snapshot: Optional[Dict[str, Any]] = None
        financial: Optional[Dict[str, Any]] = None
        fuyao_client, owns_fuyao = self.ctx.build_fuyao_client()
        if fuyao_client is not None and refresh:
            try:
                val_map = fuyao_client.fetch_valuations_snapshot([norm_sym])
                valuation = val_map.get(norm_sym)
            except Exception as exc:
                warnings.append(f"估值快照暂不可用: {exc}")
            try:
                snap_map = fuyao_client.fetch_prices_snapshot([norm_sym])
                price_snapshot = snap_map.get(norm_sym)
            except Exception as exc:
                warnings.append(f"行情快照暂不可用: {exc}")
            try:
                fin_map, _ = fuyao_client.fetch_financial_indicators_batch(
                    [norm_sym],
                    as_of_date=end_date,
                    offline=False,
                )
                financial = fin_map.get(norm_sym)
            except Exception as exc:
                warnings.append(f"财报指标暂不可用: {exc}")
            finally:
                if owns_fuyao:
                    fuyao_client.close()
        else:
            if owns_fuyao and fuyao_client is not None:
                fuyao_client.close()
            # 非刷新/离线模式尝试零网络读取本地按期缓存的财报摘要
            fin_cache = DailyLocalCache(cfg.cache_dir)
            for rep_code in resolve_safe_financial_reports(end_date):
                hit = fin_cache.get_json("fuyao_financials", norm_sym, cache_date=rep_code)
                if isinstance(hit, dict) and hit.get("report"):
                    financial = hit
                    break

        # 3. 确定性 V2_TREND 趋势低换手（或兼容 V1）+ 全市场横截面与缓存上下文补全 + 归一化 CYQ + 仓位 + 扫雷 + 缠论分析
        recs = self.ctx.rec_repo.list_recommendations(include_mock=True)
        sym_recs = [r for r in recs if r.get("symbol") == norm_sym]
        latest_ai_rec = (
            max(sym_recs, key=lambda r: (str(r["as_of_date"]), not r["is_mock"], int(r["id"])))
            if sym_recs
            else None
        )
        strategy_ver = str(strategy_track or cfg.strategy_version or "v2_trend").strip().lower()
        eff_bar_date = pd.to_datetime(daily_df["dt"]).max().strftime("%Y-%m-%d")
        eval_out = evaluate_single_stock_factors_with_context(
            norm_sym,
            daily_df,
            settings=cfg,
            parquet_store=self.ctx.parquet_store,
            as_of_date=eff_bar_date,
            adata_client=self.ctx.build_adata_client(),
            name_hints=(
                (valuation or {}).get("name"),
                (latest_ai_rec or {}).get("stock_name"),
            ),
            scoring_mode=strategy_ver,
        )
        fac = eval_out.eval_result
        cz = analyze_multi_period(daily_df, use_weekly_fallback=True)
        if strategy_ver == "v2_trend":
            eff_czsc_score, czsc_v2_tags = compute_v2_czsc_score(cz)
        else:
            eff_czsc_score, czsc_v2_tags = float(cz.czsc_score), []
        final_score = compute_final_aggressive_score(
            momentum_gene_score=fac.momentum_gene_score,
            flow_resonance_score=fac.flow_resonance_score,
            czsc_score=eff_czsc_score,
            cyq_score=fac.cyq.cyq_score,
        )
        fac_dict = eval_out.factors_dict
        v2_qualified = eval_out.v2_trend_qualified
        v2_reject_reasons = eval_out.v2_reject_reasons
        pos_plan = eval_out.position_plan.model_dump()

        if include_mine:
            try:
                adata = self.ctx.build_adata_client()
                mine_summary = adata.get_mine_clearance_summary(norm_sym)
            except Exception as exc:
                mine_summary = {
                    "symbol": norm_sym,
                    "status": "unavailable",
                    "score": None,
                    "risk_count": 0,
                    "has_high_risk": False,
                    "severe_hits": [],
                    "risk_items": [],
                    "note": str(exc),
                }
        else:
            mine_summary = {
                "symbol": norm_sym,
                "status": "skipped",
                "score": None,
                "risk_count": 0,
                "has_high_risk": False,
                "severe_hits": [],
                "risk_items": [],
            }

        stock_name = eval_out.context.stock_name or norm_sym

        # 4. 生成最新离线 HTML 缠论复盘图
        badges: List[Dict[str, str]] = [
            {"text": f"体检综合分: {final_score:.1f}", "kind": "accent"},
            {"text": f"CYQ获利: {fac.cyq.profit_ratio_pct:.1f}%", "kind": "good" if fac.cyq.profit_ratio_pct >= 50 else ""},
        ]
        if valuation and isinstance(valuation.get("pe_ttm"), (int, float)):
            badges.append({"text": f"PE(TTM): {float(valuation['pe_ttm']):.1f}", "kind": ""})
        if financial:
            rep_lbl = str(financial.get("report_label") or financial.get("report") or "财报")
            if financial.get("is_loss") or financial.get("is_negative_gross_margin"):
                badges.append({"text": f"{rep_lbl}亏损预警", "kind": "bad"})
            elif isinstance(financial.get("roe_deduct_pct"), (int, float)):
                badges.append(
                    {
                        "text": f"{rep_lbl}扣非ROE: {float(financial['roe_deduct_pct']):.1f}%",
                        "kind": "good" if float(financial["roe_deduct_pct"]) >= 5.0 else "",
                    }
                )
        if mine_summary.get("score") is not None:
            badges.append(
                {
                    "text": f"扫雷分: {mine_summary['score']:.0f}",
                    "kind": "good" if not mine_summary.get("has_high_risk") else "bad",
                }
            )

        key_levels = compute_key_price_levels(
            daily_df,
            czsc_result=cz,
            ai_decision=latest_ai_rec,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
        )
        chan_advice = build_chan_trade_advice(
            daily_df,
            czsc_result=cz,
            key_levels=key_levels,
            ai_decision=latest_ai_rec,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
        )

        active_export = export_chart_fn or export_czsc_chart_html
        chart_path = active_export(
            symbol=norm_sym,
            daily_df=daily_df,
            czsc_result=cz,
            out_dir=cfg.charts_dir,
            stock_name=stock_name,
            extra_badges=badges,
            key_levels=key_levels,
            chan_advice=chan_advice,
            ai_decision=latest_ai_rec,
            hard_stop_loss_pct=cfg.small_cap_risk.hard_stop_loss_pct,
        )

        eff_rcfg_chk = (
            cfg.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
            if strategy_ver in ("burst_swing", "limit_up_relay")
            else cfg.small_cap_risk
        )
        staged_pos_chk = calculate_staged_position_plan(float(fac.latest_close), eff_rcfg_chk).model_dump()

        return {
            "status": "ok",
            "mode": "live_checkup",
            "symbol": norm_sym,
            "name": stock_name,
            "as_of_date": fac.latest_date,
            "latest_close": fac.latest_close,
            "pct_chg_1d": fac.pct_chg_1d,
            "bars_count": int(len(daily_df)),
            "fetched_rows": fetched_rows,
            "provider_used": provider_used,
            "fallback_events": fallback_events,
            "warnings": warnings,
            "main_concept": fac.main_concept,
            "matched_concepts": fac.matched_concepts,
            "strategy_version": strategy_ver,
            "strategy_track": strategy_ver,
            "staged_position": staged_pos_chk,
            "rps_60": fac.rps_60,
            "dd_from_20h_pct": fac.dd_from_20h_pct,
            "ma20_up": fac.ma20_up,
            "bull_ma_aligned": fac.bull_ma_aligned,
            "v2_trend_qualified": v2_qualified,
            "v2_reject_reasons": v2_reject_reasons,
            "czsc_v2_tags": czsc_v2_tags,
            "position_plan": pos_plan,
            "quant_score": final_score,
            "scores": {
                "momentum_gene_score": round(float(fac.momentum_gene_score), 2),
                "flow_resonance_score": round(float(fac.flow_resonance_score), 2),
                "vp_score": round(float(fac.vp_score), 2),
                "cyq_score": round(float(fac.cyq.cyq_score), 2),
                "czsc_score": round(float(eff_czsc_score), 2),
                "final_score": final_score,
            },
            "valuation": valuation,
            "price_snapshot": price_snapshot,
            "financial": financial,
            "factors": fac_dict,
            "czsc": cz.to_dict(),
            "key_price_levels": key_levels,
            "chan_advice": chan_advice,
            "mine_clearance": mine_summary,
            "ai_decision": latest_ai_rec,
            "chart_file": chart_path.name,
            "chart_url": f"/charts/{chart_path.name}",
            "checked_at": _now_sh_iso(),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    # =====================================================================
    # 我的自选股列表管理（读取 SQLite watchlist 并零开销拼接本地最新行情/满仓手数/离线图）
    # =====================================================================
    def _resolve_watchlist_name(
        self,
        norm_sym: str,
        explicit_name: str = "",
        rec: Optional[Dict[str, Any]] = None,
    ) -> str:
        """解析自选股中文名称：显式名称 → 历史推荐 → V2/爆发Top20/主线/雷达/全市场代码表缓存。"""
        hints: List[Any] = [explicit_name]
        if rec and rec.get("stock_name"):
            hints.append(rec.get("stock_name"))
        else:
            # 仅当调用方未传入推荐记录且显式名称无效时，再检查历史推荐表
            if not _is_valid_stock_name(explicit_name, norm_sym):
                try:
                    for item in self.ctx.rec_repo.list_recommendations(include_mock=True):
                        if item.get("symbol") == norm_sym and item.get("stock_name"):
                            hints.append(item.get("stock_name"))
                            break
                except Exception as exc:
                    logger.debug("自选股解析名称查询历史推荐失败 (%s): %s", norm_sym, exc)
        return resolve_stock_chinese_name(
            norm_sym,
            self.ctx.settings,
            name_hints=hints,
            top_data=self.ctx.load_top_candidates_file(),
        )

    def get_watchlist(self) -> Dict[str, Any]:
        """读取 SQLite 自选股池并拼接本地最新收盘价、涨跌幅、MA5乖离、2万满仓手数与离线缠论图。"""
        cfg = self.ctx.settings
        rows = self.ctx.app_sqlite.list_watchlist(order_by="added_at")
        symbols = [str(r["symbol"]) for r in rows if r.get("symbol")]

        bars_map: Dict[str, Any] = {}
        if symbols:
            try:
                all_bars = self.ctx.parquet_store.query_daily_bars(
                    symbols=symbols,
                    include_turnover_rate=False,
                )
                if not all_bars.empty:
                    for sym, grp in all_bars.groupby("symbol", sort=False):
                        bars_map[str(sym)] = grp.sort_values("dt")
            except Exception as exc:
                logger.debug("自选股批量读取本地 Parquet 失败: %s", exc)

        # 拼接每只自选股最新一条 AI 研判结果（按日期倒序、真实记录优先于 Mock）
        latest_rec_by_sym: Dict[str, Dict[str, Any]] = {}
        if symbols:
            sym_set = set(symbols)
            try:
                for rec in self.ctx.rec_repo.list_recommendations(include_mock=True):
                    rsym = str(rec.get("symbol") or "")
                    if rsym not in sym_set:
                        continue
                    prev = latest_rec_by_sym.get(rsym)
                    cur_key = (str(rec.get("as_of_date") or ""), not bool(rec.get("is_mock")), int(rec.get("id") or 0))
                    prev_key = (
                        (str(prev.get("as_of_date") or ""), not bool(prev.get("is_mock")), int(prev.get("id") or 0))
                        if prev
                        else None
                    )
                    if prev_key is None or cur_key >= prev_key:
                        latest_rec_by_sym[rsym] = rec
            except Exception as exc:
                logger.debug("自选股批量拼接 AI 研判记录失败: %s", exc)

        items: List[Dict[str, Any]] = []
        name_backfill_rows: List[Dict[str, str]] = []
        for idx, r in enumerate(rows, start=1):
            sym = str(r["symbol"])
            grp = bars_map.get(sym)
            rec = latest_rec_by_sym.get(sym)
            raw_name = str(r.get("name") or "").strip()
            note_text = str(r.get("note") or "")
            resolved_name = raw_name
            if not _is_valid_stock_name(raw_name, sym):
                # 自动修复历史存量“代码当名称”记录，并回填 SQLite（保留原有备注与添加顺序）
                resolved_name = self._resolve_watchlist_name(sym, explicit_name="", rec=rec)
                if _is_valid_stock_name(resolved_name, sym):
                    name_backfill_rows.append({"symbol": sym, "name": resolved_name, "note": note_text})
            latest_date = None
            latest_close = None
            pct_chg_1d = None
            bias_ma5_pct = None
            pos_plan = None
            if grp is not None and not grp.empty:
                last = grp.iloc[-1]
                latest_date = last["dt"].strftime("%Y-%m-%d")
                latest_close = round(float(last["close"]), 3)
                if len(grp) >= 2:
                    prev_c = float(grp.iloc[-2]["close"])
                    if prev_c > 0:
                        pct_chg_1d = round((latest_close / prev_c - 1.0) * 100.0, 2)
                if len(grp) >= 5:
                    ma5 = float(grp["close"].tail(5).mean())
                    if ma5 > 0:
                        bias_ma5_pct = round((latest_close / ma5 - 1.0) * 100.0, 2)
                pos_plan = calculate_single_stock_position(
                    latest_close, cfg.small_cap_risk
                ).model_dump()

            cached_chart = self.ctx.find_cached_chart(sym, as_of_date=latest_date)
            cached_fp = read_chart_ai_fingerprint(cached_chart) if cached_chart is not None else None
            items.append(
                {
                    "rank": idx,
                    "symbol": sym,
                    "name": resolved_name or sym,
                    "note": note_text,
                    "added_at": r.get("added_at"),
                    "as_of_date": latest_date,
                    "latest_close": latest_close,
                    "pct_chg_1d": pct_chg_1d,
                    "bias_ma5_pct": bias_ma5_pct,
                    "planned_shares": (pos_plan or {}).get("shares", 0),
                    "capital_utilization_pct": (pos_plan or {}).get("capital_utilization_pct", 0.0),
                    "low_utilization_warning": bool((pos_plan or {}).get("low_utilization_warning", False)),
                    "has_ai_decision": rec is not None,
                    "ai_as_of_date": rec.get("as_of_date") if rec else None,
                    "llm_rating": rec.get("llm_rating") if rec else None,
                    "final_rating": rec.get("final_rating") if rec else None,
                    "ump_status": rec.get("ump_status") if rec else None,
                    "ai_score": rec.get("ai_score") if rec else None,
                    "has_cached_chart": cached_chart is not None,
                    "has_ai_chart": cached_fp not in (None, "none"),
                    "chart_url": (
                        f"/charts/{cached_chart.name}"
                        if cached_chart is not None
                        else f"/api/stocks/{sym}/chart"
                        + (f"?as_of_date={latest_date}" if latest_date else "")
                    ),
                }
            )
        if name_backfill_rows:
            try:
                self.ctx.app_sqlite.upsert_watchlist(name_backfill_rows)
            except Exception as exc:
                logger.debug("自选股中文名称回填 SQLite 失败: %s", exc)
        return {
            "count": len(items),
            "items": items,
            "updated_at": _now_sh_iso(),
        }

    def add_watchlist_item(self, symbol: str, name: str = "", note: str = "") -> Dict[str, Any]:
        """向 SQLite 自选股池新增或更新单只标的，自动补全中文股票名称并返回最新自选列表。"""
        norm_sym = normalize_symbol(symbol)
        resolved_name = self._resolve_watchlist_name(norm_sym, explicit_name=(name or "").strip())
        self.ctx.app_sqlite.upsert_watchlist(
            [{"symbol": norm_sym, "name": resolved_name or norm_sym, "note": (note or "").strip()}]
        )
        res = self.get_watchlist()
        res["added_symbol"] = norm_sym
        res["added_name"] = resolved_name or norm_sym
        return res

    def remove_watchlist_item(self, symbol: str) -> Dict[str, Any]:
        """从 SQLite 自选股池删除指定标的，返回最新自选列表。"""
        norm_sym = normalize_symbol(symbol)
        deleted = self.ctx.app_sqlite.delete_watchlist(norm_sym)
        res = self.get_watchlist()
        res["removed_symbol"] = norm_sym
        res["deleted"] = deleted
        return res

    # =====================================================================
    # 领涨主线 Top 15 × 概念内 Top 10 查询与轻量独立刷新
    # =====================================================================
    def _attach_mainline_chart_urls(self, items: List[Dict[str, Any]], as_of_date: str | None) -> List[Dict[str, Any]]:
        """为每只主线 Top 10 个股补齐离线缠论图路径，便于点击左侧卡片直接联动右侧 K 线图。"""
        out: List[Dict[str, Any]] = []
        for it in items:
            sym = str(it.get("symbol") or "").strip()
            dt = str(it.get("as_of_date") or as_of_date or "").strip() or None
            cached_chart = self.ctx.find_cached_chart(sym, as_of_date=dt) if sym else None
            enriched = {
                **it,
                "has_cached_chart": cached_chart is not None,
                "chart_url": (
                    f"/charts/{cached_chart.name}"
                    if cached_chart is not None
                    else (f"/api/stocks/{sym}/chart" + (f"?as_of_date={dt}" if dt else ""))
                ),
            }
            out.append(enriched)
        return out

    def get_mainline_top15(
        self,
        *,
        as_of_date: str | None = None,
        concept: str | None = None,
        short_window: int = 10,
    ) -> Dict[str, Any]:
        """
        读取指定交易日（默认最新归档日）的领涨主线 Top 15 × 概念内 Top 10 快照、
        跨主线共振总榜与近 10 日霸榜概念榜。
        """
        req_dt = (as_of_date or "").strip()[:10] or None
        snap = self.ctx.rec_repo.get_hot_concept_snapshot(as_of_date=req_dt, short_window=short_window)

        # 若 SQLite 尚无该日记录，尝试兜底读取最新落盘的 mainline_top15_top10_latest.json
        if snap.get("status") != "ok":
            latest_file = self.ctx.load_mainline_latest_file()
            file_dt = str(latest_file.get("as_of_date") or "").strip()[:10]
            if latest_file.get("concepts") and (not req_dt or req_dt == file_dt):
                snap = {
                    "status": "ok",
                    "source": "latest_json_fallback",
                    "as_of_date": file_dt,
                    "available_dates": sorted(set([file_dt] + list(snap.get("available_dates") or [])), reverse=True),
                    "window_days": 1,
                    "concepts": [
                        {
                            **c,
                            "name": c.get("concept_name") or c.get("name"),
                            "index_code": c.get("concept_code") or c.get("index_code") or "",
                            "appear_10d": 1,
                            "streak_days": 1,
                            "v2_qualified_count": sum(1 for x in (c.get("items") or []) if x.get("v2_qualified")),
                        }
                        for c in (latest_file.get("concepts") or [])
                    ],
                    "cross_concept_leaders": list(latest_file.get("cross_concept_leaders") or []),
                    "concept_leaderboard_10d": [],
                    "summary": {
                        "concept_count": int(latest_file.get("concept_count") or len(latest_file.get("concepts") or [])),
                        "unique_symbols_count": int(latest_file.get("unique_top10_symbols_count") or 0),
                        "v2_qualified_unique_count": int(latest_file.get("v2_qualified_unique_count") or 0),
                        "multi_concept_symbols_count": sum(
                            1
                            for x in (latest_file.get("cross_concept_leaders") or [])
                            if int(x.get("cross_concept_count") or 1) >= 2
                        ),
                    },
                }

        eff_dt = snap.get("as_of_date")
        concepts_with_urls: List[Dict[str, Any]] = []
        for c in snap.get("concepts") or []:
            c_items = self._attach_mainline_chart_urls(list(c.get("items") or []), eff_dt)
            concepts_with_urls.append({**c, "items": c_items})

        leaders_with_urls = self._attach_mainline_chart_urls(
            list(snap.get("cross_concept_leaders") or []), eff_dt
        )
        selected_name = (concept or "").strip()
        selected_items: List[Dict[str, Any]] = []
        if selected_name:
            for c in concepts_with_urls:
                if str(c.get("concept_name") or c.get("name")) == selected_name:
                    selected_items = list(c.get("items") or [])
                    break

        return {
            **snap,
            "source": snap.get("source") or "sqlite_history",
            "concepts": concepts_with_urls,
            "cross_concept_leaders": leaders_with_urls,
            "selected_concept": selected_name or None,
            "selected_items": selected_items if selected_name else None,
        }

    def refresh_mainline_top15(
        self,
        *,
        as_of_date: str | None = None,
        force_refresh: bool = False,
        offline: bool = False,
    ) -> Dict[str, Any]:
        """
        轻量独立刷新领涨主线 Top 15 × 概念内 Top 10 并落库 SQLite 双表：
        直接复用本地最新 Parquet 日线（跳过耗时全市场行情同步），触发三层成分股兜底补全缺口。
        """
        t0 = time.perf_counter()
        cfg = self.ctx.settings
        bars_df = self.ctx.parquet_store.query_daily_bars(as_of_date=as_of_date, include_turnover_rate=True)
        if bars_df.empty:
            raise ValueError("本地 Parquet 行情仓为空，请先执行一次行情同步后再刷新主线 Top 15×10")

        market_latest_str = pd.Timestamp(bars_df["dt"].max()).strftime("%Y-%m-%d")
        eff_as_of_date = (as_of_date or market_latest_str).strip()[:10]

        cache = DailyLocalCache(cfg.cache_dir)
        adata_client = self.ctx.build_adata_client()
        fuyao_client, owns_fuyao = (None, False) if offline else self.ctx.build_fuyao_client()
        router, owns_router = (None, False)

        try:
            # 1. 股票名称表（优先本地缓存，缺失且在线时补拉）
            names_map = _load_latest_cached_stock_names(cfg.cache_dir)
            if not names_map and not offline:
                router, owns_router = self.ctx.build_router()
                try:
                    sl_df = router.fetch_stock_list()
                    if not sl_df.empty:
                        names_map = dict(zip(sl_df["symbol"].astype(str), sl_df["name"].astype(str)))
                except Exception as exc:
                    logger.warning("刷新主线获取代码表失败，继续使用代码兜底: %s", exc)

            # 2. 解禁清单（复用按日缓存）
            lifting_df = pd.DataFrame()
            if not offline:
                try:
                    lifting_df = adata_client.get_lifting_last_month(cache_date=eff_as_of_date)
                except Exception:
                    lifting_df = pd.DataFrame()

            # 3. 流通股本补换手率
            all_syms = bars_df["symbol"].unique().tolist()
            has_tr_syms = set(bars_df.loc[bars_df["turnover_rate"] > 0.0, "symbol"].unique().tolist())
            need_fs_syms = [str(s) for s in all_syms if str(s) not in has_tr_syms]
            float_shares_map = (
                adata_client.get_float_shares_as_of(need_fs_syms, as_of_date=eff_as_of_date, offline=offline)
                if need_fs_syms
                else {}
            )

            # 4. 领涨 Top 15 概念（自动走三层兜底修补拉空概念）
            hot_concept_map, concept_meta = adata_client.get_hot_concepts_as_of(
                as_of_date=eff_as_of_date,
                top_n=15,
                fuyao_provider=fuyao_client,
                offline=offline,
                force_refresh=force_refresh,
            )
            top_concepts = list(concept_meta.get("top_concepts") or [])
            if not top_concepts:
                raise RuntimeError(
                    f"未能获取到 {eff_as_of_date} 领涨主线 Top 15 概念（status={concept_meta.get('status')}）"
                )

            # 5. 同花顺热股/飙升榜信号（复用当日缓存或在线拉取）
            hot_signal_map: Dict[str, Dict[str, Any]] = {}
            if fuyao_client is not None:
                avail_dts = sorted(pd.to_datetime(bars_df["dt"].unique()).strftime("%Y-%m-%d").tolist())
                prior_dts = [d for d in avail_dts if d < eff_as_of_date]
                prev_trade_dt = prior_dts[-1] if prior_dts else None
                try:
                    hot_signal_map, _ = fuyao_client.fetch_hot_stock_signals_as_of(
                        as_of_date=eff_as_of_date,
                        prev_trade_date=prev_trade_dt,
                        offline=offline,
                    )
                except Exception as exc:
                    logger.debug("刷新主线获取热股信号降级跳过: %s", exc)

            # 6. 全市场横截面动量 + 构建主线 Top 15 × 概念 Top 10
            mom_df = compute_cross_section_momentum(
                daily_df=bars_df,
                as_of_date=eff_as_of_date,
                hot_concept_map=hot_concept_map,
                float_shares_map=float_shares_map,
                hot_signal_map=hot_signal_map,
                scoring_mode=cfg.strategy_version,
            )
            ml_payload = build_mainline_top15_top10(
                as_of_date=eff_as_of_date,
                bars_df=bars_df,
                momentum_df=mom_df,
                top_concepts=top_concepts,
                hot_concept_map=hot_concept_map,
                concept_constituents_map=concept_meta.get("concept_constituents"),
                stock_names=names_map,
                lifting_df=lifting_df,
                float_shares_map=float_shares_map,
                settings=cfg,
                cache=cache,
            )

            # 7. 原子落库 SQLite 双表 + 写最新 JSON 快照
            save_stats = self.ctx.rec_repo.save_hot_concept_top10_snapshot(
                as_of_date=eff_as_of_date,
                concepts=ml_payload.get("concepts") or [],
                flat_records=ml_payload.get("flat_records"),
            )
            _atomic_write_json(cfg.data_store_dir / "mainline_top15_top10_latest.json", ml_payload)

            # 若 top20_candidates.json 为同日生成，顺手同步更新其 hot_concepts_top15 与 concept_fallback
            top_json_path = cfg.data_store_dir / "top20_candidates.json"
            if top_json_path.exists():
                top_data = self.ctx.read_json_if_exists(top_json_path)
                top_dt = str(top_data.get("as_of_date") or top_data.get("market_latest_date") or "").strip()[:10]
                if top_dt == eff_as_of_date:
                    top_data["hot_concepts_top15"] = top_concepts
                    top_data["concept_fallback"] = bool(concept_meta.get("concept_fallback", False))
                    top_data["mainline_top15_top10"] = {
                        "as_of_date": eff_as_of_date,
                        "concept_count": ml_payload.get("concept_count", 0),
                        "unique_top10_symbols_count": ml_payload.get("unique_top10_symbols_count", 0),
                        "v2_qualified_unique_count": ml_payload.get("v2_qualified_unique_count", 0),
                        "elapsed_sec": ml_payload.get("elapsed_sec", 0.0),
                    }
                    _atomic_write_json(top_json_path, top_data)

            snap_view = self.get_mainline_top15(as_of_date=eff_as_of_date)
            snap_view["refresh_meta"] = {
                "concept_status": concept_meta.get("status"),
                "saved_concept_rows": save_stats["concept_rows"],
                "saved_stock_rows": save_stats["stock_rows"],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "refreshed_at": _now_sh_iso(),
            }
            return snap_view
        finally:
            if owns_fuyao and fuyao_client is not None:
                fuyao_client.close()
            if owns_router and router is not None:
                router.close()

    def _enrich_hot_rank_lists(
        self,
        hot_list: List[Dict[str, Any]],
        skyrocket_list: List[Dict[str, Any]],
        *,
        top_data: Optional[Dict[str, Any]] = None,
        burst_data: Optional[Dict[str, Any]] = None,
        watchlist_symbols: Optional[set[str]] = None,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
        """零网络为热股榜/飙升榜 Top 10 批量拼接本地最新行情、涨停标记及双榜/量化池/自选共振信号。"""
        raw_hot = [dict(x) for x in (hot_list or []) if isinstance(x, dict)]
        raw_sky = [dict(x) for x in (skyrocket_list or []) if isinstance(x, dict)]
        if not raw_hot and not raw_sky:
            return [], [], 0

        def _norm_item_sym(item: Dict[str, Any]) -> str:
            raw_s = str(item.get("symbol") or "").strip()
            if not raw_s:
                return ""
            try:
                return normalize_symbol(raw_s)
            except Exception:
                return raw_s

        hot_syms = {_norm_item_sym(it) for it in raw_hot} - {""}
        sky_syms = {_norm_item_sym(it) for it in raw_sky} - {""}
        dual_syms = hot_syms & sky_syms
        all_syms = sorted(hot_syms | sky_syms)

        # 收集 V2 / 爆发短线 / 自选 / 主线概念映射
        eff_top = top_data if top_data is not None else self.ctx.load_top_candidates_file()
        eff_burst = burst_data if burst_data is not None else self.ctx.load_burst_candidates_file()
        v2_syms = {str(c.get("symbol") or "") for c in (eff_top.get("candidates") or []) if isinstance(c, dict)}
        burst_syms = {str(c.get("symbol") or "") for c in (eff_burst.get("candidates") or []) if isinstance(c, dict)}
        wl_syms = (
            set(watchlist_symbols)
            if watchlist_symbols is not None
            else {str(r.get("symbol") or "") for r in self.ctx.app_sqlite.list_watchlist() if r.get("symbol")}
        )

        # 读取本地主线概念归属（仅取前 2 个）
        concepts_by_sym: Dict[str, List[str]] = {}
        try:
            ml_file = self.ctx.settings.data_store_dir / "mainline_top15_top10_latest.json"
            if ml_file.exists():
                ml_obj = self.ctx.read_json_if_exists(ml_file)
                for rec in ml_obj.get("flat_records") or []:
                    if not isinstance(rec, dict):
                        continue
                    rsym = str(rec.get("symbol") or "").strip()
                    cname = str(rec.get("concept_name") or "").strip()
                    if rsym in (hot_syms | sky_syms) and cname:
                        arr = concepts_by_sym.setdefault(rsym, [])
                        if cname not in arr and len(arr) < 2:
                            arr.append(cname)
        except Exception as exc:
            logger.debug("热榜拼接主线概念归属跳过: %s", exc)

        # 批量从本地 Parquet 读取最新行情，补充收盘价、涨跌幅与涨停标记
        quote_by_sym: Dict[str, Dict[str, Any]] = {}
        if all_syms:
            try:
                bars = self.ctx.parquet_store.query_daily_bars(
                    symbols=all_syms,
                    include_turnover_rate=False,
                )
                if not bars.empty:
                    for sym, grp in bars.groupby("symbol", sort=False):
                        g = grp.sort_values("dt")
                        if g.empty:
                            continue
                        last = g.iloc[-1]
                        close_v = round(float(last["close"]), 3)
                        pct_v = None
                        if len(g) >= 2:
                            prev_c = float(g.iloc[-2]["close"])
                            if prev_c > 0:
                                pct_v = round((close_v / prev_c - 1.0) * 100.0, 2)
                        plain = str(sym).split(".", 1)[0]
                        lu_thr = 19.8 if plain.startswith(("300", "301", "688", "689")) else (29.5 if plain.startswith(("8", "4", "92")) else 9.8)
                        quote_by_sym[str(sym)] = {
                            "as_of_date": last["dt"].strftime("%Y-%m-%d"),
                            "latest_close": close_v,
                            "pct_chg_1d": pct_v,
                            "is_limit_up": bool(pct_v is not None and pct_v >= lu_thr),
                        }
            except Exception as exc:
                logger.debug("热榜批量拼接本地 Parquet 行情跳过: %s", exc)

        def _enrich(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for it in items:
                sym = _norm_item_sym(it)
                q = quote_by_sym.get(sym) or {}
                out.append(
                    {
                        **it,
                        "symbol": sym or str(it.get("symbol") or ""),
                        "as_of_date": q.get("as_of_date"),
                        "latest_close": q.get("latest_close"),
                        "pct_chg_1d": q.get("pct_chg_1d"),
                        "is_limit_up": bool(q.get("is_limit_up", False)),
                        "is_dual_hot": bool(sym and sym in dual_syms),
                        "in_v2_top20": bool(sym and sym in v2_syms),
                        "in_burst_top20": bool(sym and sym in burst_syms),
                        "in_watchlist": bool(sym and sym in wl_syms),
                        "matched_concepts": concepts_by_sym.get(sym, []),
                    }
                )
            return out

        return _enrich(raw_hot), _enrich(raw_sky), len(dual_syms)

    def refresh_hot_lists(
        self,
        *,
        as_of_date: str | None = None,
        force_refresh: bool = True,
        offline: bool = False,
    ) -> Dict[str, Any]:
        """轻量单独刷新同花顺热股榜与飙升榜 Top 10，同步回写最新候选文件并叠加短线共振信号。"""
        t0 = time.perf_counter()
        cfg = self.ctx.settings
        today_str = datetime.now(TZ_SH).strftime("%Y-%m-%d")
        eff_date = (as_of_date or today_str).strip()[:10]

        # 查前一个本地交易日用于历史对比
        prev_trade_dt: Optional[str] = None
        try:
            avail_dates = self.ctx.list_available_dates()
            prior = [d for d in avail_dates if d < eff_date]
            prev_trade_dt = prior[0] if prior else None
        except Exception:
            prev_trade_dt = None

        fuyao_client, owns_fuyao = self.ctx.build_fuyao_client()
        if fuyao_client is None:
            raise ValueError("未配置 Fuyao API Key，无法在线刷新同花顺热股榜与飙升榜")

        try:
            _, meta = fuyao_client.fetch_hot_stock_signals_as_of(
                as_of_date=eff_date,
                prev_trade_date=prev_trade_dt,
                offline=offline,
                force_refresh=force_refresh,
            )
        finally:
            if owns_fuyao:
                fuyao_client.close()

        hot_top10 = list(meta.get("hot_top10") or [])
        sky_top10 = list(meta.get("skyrocket_top10") or [])
        hot_fallback = bool(meta.get("hot_list_fallback", not (hot_top10 or sky_top10)))

        # 若成功拉取到最新热榜/飙升榜，同步原子回写至 top20 / burst 候选缓存文件，刷新页面即生效
        if hot_top10 or sky_top10:
            for fname in ("top20_candidates.json", "burst_top20_candidates.json"):
                fpath = cfg.data_store_dir / fname
                if fpath.exists():
                    try:
                        payload = self.ctx.read_json_if_exists(fpath)
                        if isinstance(payload, dict) and payload:
                            payload["hot_stocks_top10"] = hot_top10
                            payload["skyrocket_stocks_top10"] = sky_top10
                            payload["hot_list_fallback"] = hot_fallback
                            _atomic_write_json(fpath, payload)
                    except Exception as exc:
                        logger.debug("回写热榜至 %s 跳过: %s", fname, exc)

        hot_out, sky_out, dual_cnt = self._enrich_hot_rank_lists(hot_top10, sky_top10)
        return {
            "status": "ok",
            "as_of_date": eff_date,
            "hot_stocks_top10": hot_out,
            "skyrocket_stocks_top10": sky_out,
            "dual_hot_count": dual_cnt,
            "hot_list_fallback": hot_fallback,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "refreshed_at": _now_sh_iso(),
        }
