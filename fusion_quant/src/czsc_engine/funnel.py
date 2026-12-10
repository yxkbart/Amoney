"""全市场 4 级激进主线漏斗前三级编排与 CLI 入口（激进硬筛 → 横截面动量/归一化CYQ → 扫雷+资金流+右侧缠论 → Top 20）。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.backtest.position_sizer import calculate_single_stock_position
from src.config import AppSettings, BurstSwingFilterConfig, get_settings
from src.data.adata_client import ADataClient
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.data.sync import build_default_router
from src.factors.filters import (
    BaseFilterConfig,
    apply_mine_clearance_filter,
    run_base_universe_filter,
)
from src.factors.mainline import build_mainline_top15_top10
from src.factors.momentum import compute_cross_section_momentum
from src.factors.strategies import (
    compute_final_aggressive_score,
    compute_v2_czsc_score,
    screen_universe_factors,
)

from .adapter import analyze_multi_period
from .chart import export_czsc_chart_html

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))


def _load_latest_cached_stock_names(cache_dir: Path) -> Dict[str, str]:
    """离线模式兜底：优先从本地按日缓存目录读取最近一次代码表名称映射，零外网调用。"""
    if not cache_dir.exists():
        return {}
    for ns in ("fuyao", "akshare", "baostock"):
        ns_dir = cache_dir / ns
        if not ns_dir.exists():
            continue
        candidates = sorted(ns_dir.glob("*/stock_list.parquet"), reverse=True)
        for path in candidates:
            try:
                df = pd.read_parquet(path)
                if not df.empty and "symbol" in df.columns and "name" in df.columns:
                    return dict(zip(df["symbol"].astype(str), df["name"].astype(str)))
            except Exception:
                continue
    return {}


def _extract_fuyao_provider(router: FailoverMarketDataProvider | None) -> FuyaoProvider | None:
    """从路由器中提取 FuyaoProvider 实例（供主线概念 .TI 批量涨幅计算复用）。"""
    if router is None:
        return None
    for prov in getattr(router, "providers", []):
        if isinstance(prov, FuyaoProvider):
            return prov
    return None


@dataclass
class FunnelConfig:
    """前三阶段激进主线高弹性漏斗参数配置。"""

    stage2_top_n: int = 80  # 动量+量能+归一化CYQ 初筛保留进入三级的数量
    final_top_n: int = 20  # 最终交付 Phase 3 LLM 的 Top 候选股数量
    max_60m_fetch: int = 25  # 在线开启 60m 共振时最多补拉 60 分钟线的标的数
    export_charts_top_n: int = 3  # 默认自动为前 N 只候选股导出离线 HTML 图表
    offline: bool = False  # 纯本地 Parquet 离线模式（跳过解禁/主线概念/资金流/扫雷/60m 外网调用）
    with_60m: bool = False  # 是否对三级候选股额外在线拉取 60 分钟线做多周期共振
    enable_mainline_top10: bool = True  # 是否同步为领涨主线 Top 15 各自生成概念内 Top 10 主线池
    as_of_date: str | None = None  # 防未来函数截断日期（YYYY-MM-DD）
    base_filter: BaseFilterConfig | None = None
    burst_filter: BurstSwingFilterConfig | None = None
    strategy_version: str | None = None


def run_screening_funnel(
    settings: AppSettings | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    adata_client: ADataClient | None = None,
    router: FailoverMarketDataProvider | None = None,
    stock_names: Dict[str, str] | None = None,
    config: FunnelConfig | None = None,
    charts_dir: Path | None = None,
    output_json_path: Path | None = None,
    hot_concept_map: Dict[str, List[str]] | None = None,
    money_flow_map: Dict[str, float] | None = None,
    float_shares_map: Dict[str, float] | None = None,
    hot_signal_map: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    执行 2 万元主板小资金激进主线高弹性 4 级漏斗的前三级（唯一模式）：
    - Stage 0：全主板横截面动量（RPS5/RPS20）+ Top 15 主线概念 + 真实换手率补齐（严格 dt <= as_of_date）；
    - Stage 1：激进硬筛（主板非 ST + 股价 <= 155 + 20日均振幅 >= 3.8% + 5日均换手 >= 3.0%
               + 20日最大单日涨幅 >= 5.0% + 20日中位额 >= 1亿 + 剔除无量一字涨停 + 近1月解禁 < 5%）；
    - Stage 2：强动量爆发 + 主线量能共振 + 波动率归一化 210 日 CYQ 收窄至 Top 80；
    - Stage 3：通达信扫雷复核 + 近 3 日主力资金流刷新 + czsc==1.0.2 右侧强结构（三买/离开笔加速 60%）
               按 35/30/20/15 四维权重排序 + 2 万元满仓手数测算 → 输出 Top 20 + HTML 图表。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    fcfg = config or FunnelConfig()
    store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    risk_cfg = cfg.small_cap_risk

    # 1. 从本地 Parquet + DuckDB 一次性批量读取全市场日线（严格 as_of_date 截断）
    t_load0 = time.perf_counter()
    bars_df = store.query_daily_bars(as_of_date=fcfg.as_of_date, include_turnover_rate=True)
    t_load = round(time.perf_counter() - t_load0, 3)

    if bars_df.empty:
        return {
            "as_of_date": fcfg.as_of_date,
            "market_latest_date": None,
            "concept_fallback": True,
            "money_flow_fallback": True,
            "funnel_stats": {
                "universe_total": 0,
                "stage1_passed": 0,
                "stage2_shortlist": 0,
                "stage3_passed_mine": 0,
                "top_n": 0,
            },
            "timings_sec": {"load_parquet": t_load, "total": round(time.perf_counter() - t0, 3)},
            "candidates": [],
            "exported_charts": [],
        }

    universe_total = int(bars_df["symbol"].nunique())
    market_latest_str = pd.Timestamp(bars_df["dt"].max()).strftime("%Y-%m-%d")
    eff_as_of_date = (fcfg.as_of_date or market_latest_str).strip()[:10]

    cache = DailyLocalCache(cfg.cache_dir)
    active_adata = adata_client
    active_router = router
    owns_router = False

    if active_adata is None:
        active_adata = ADataClient(cache=cache, min_interval_sec=cfg.adata_min_interval_sec)
    if not fcfg.offline and active_router is None and (
        stock_names is None or fcfg.with_60m or hot_concept_map is None or hot_signal_map is None
    ):
        active_router = build_default_router(cfg)
        owns_router = True

    try:
        # 2. 获取股票名称表（离线优先读本地代码表缓存）
        names_map: Dict[str, str] = dict(stock_names or {})
        if not names_map and not fcfg.offline and active_router is not None:
            try:
                sl_df = active_router.fetch_stock_list()
                if not sl_df.empty:
                    names_map = dict(zip(sl_df["symbol"].astype(str), sl_df["name"].astype(str)))
            except Exception as exc:
                logger.warning("获取股票名称表失败，尝试回退本地代码表缓存: %s", exc)
        if not names_map:
            names_map = _load_latest_cached_stock_names(cfg.cache_dir)

        # 3. 获取近一月解禁清单
        lifting_df = pd.DataFrame()
        lifting_status = "skipped_offline" if fcfg.offline else "ok"
        if not fcfg.offline and active_adata is not None:
            try:
                lifting_df = active_adata.get_lifting_last_month(cache_date=eff_as_of_date)
                if lifting_df.empty:
                    lifting_status = "empty_or_unavailable"
            except Exception as exc:
                logger.warning("获取近1月解禁数据失败，降级跳过: %s", exc)
                lifting_status = "unavailable"

        # 4. 补齐 Fuyao 缺换手率所需的流通股本映射（历史日期/离线严禁拉实时，仅读对应 as_of_date 缓存）
        t_aux0 = time.perf_counter()
        all_syms = bars_df["symbol"].unique().tolist()
        if float_shares_map is not None:
            eff_float_shares = dict(float_shares_map)
        else:
            # 仅对 Parquet 中最近换手率全为 0 的标的补充查询流通股本
            has_tr_syms = set(bars_df.loc[bars_df["turnover_rate"] > 0.0, "symbol"].unique().tolist())
            need_fs_syms = [str(s) for s in all_syms if str(s) not in has_tr_syms]
            if need_fs_syms and hasattr(active_adata, "get_float_shares_as_of"):
                eff_float_shares = active_adata.get_float_shares_as_of(
                    need_fs_syms,
                    as_of_date=eff_as_of_date,
                    offline=fcfg.offline,
                )
            else:
                eff_float_shares = {}

        # 5. 获取近 5 日领涨 Top 15 主线概念（历史回测严禁前视，无缓存降级返回空字典并标记 concept_fallback=True）
        concept_meta: Dict[str, Any]
        if hot_concept_map is not None:
            eff_hot_concepts = dict(hot_concept_map)
            concept_meta = {
                "status": "injected",
                "concept_fallback": False,
                "as_of_date": eff_as_of_date,
                "top_concepts": [],
                "matched_symbol_count": len(eff_hot_concepts),
            }
        elif hasattr(active_adata, "get_hot_concepts_as_of"):
            fuyao_prov = _extract_fuyao_provider(active_router)
            eff_hot_concepts, concept_meta = active_adata.get_hot_concepts_as_of(
                as_of_date=eff_as_of_date,
                top_n=15,
                fuyao_provider=fuyao_prov,
                offline=fcfg.offline,
            )
        else:
            eff_hot_concepts = {}
            concept_meta = {"status": "fallback_unsupported", "concept_fallback": True, "top_concepts": []}
        # 5B. 获取同花顺热股榜与飙升榜人气信号（严格按 as_of_date 防未来函数，历史日仅用历史榜）
        hot_signal_meta: Dict[str, Any]
        if hot_signal_map is not None:
            eff_hot_signals = dict(hot_signal_map)
            hot_signal_meta = {
                "status": "injected",
                "hot_list_fallback": False,
                "as_of_date": eff_as_of_date,
                "hot_count": len(eff_hot_signals),
                "skyrocket_count": sum(1 for v in eff_hot_signals.values() if v.get("is_skyrocket")),
                "hot_top10": [],
                "skyrocket_top10": [],
            }
        else:
            # 计算 Parquet 中严格早于 eff_as_of_date 的最近一个交易日，用于历史飙升跃升对比
            avail_dts = sorted(
                pd.to_datetime(bars_df["dt"].unique()).strftime("%Y-%m-%d").tolist()
            )
            prior_dts = [d for d in avail_dts if d < eff_as_of_date]
            prev_trade_dt = prior_dts[-1] if prior_dts else None

            fuyao_prov = _extract_fuyao_provider(active_router)
            owns_temp_fuyao = False
            if fuyao_prov is None:
                # 离线模式下仅挂载本地缓存以命中已预落盘的历史热股榜（绝不发外网请求）
                fuyao_prov = FuyaoProvider(
                    api_key=cfg.fuyao_api_key,
                    api_base=cfg.fuyao_api_base,
                    timeout_sec=cfg.fuyao_timeout_sec,
                    min_interval_sec=cfg.fuyao_min_interval_sec,
                    cache=cache,
                )
                owns_temp_fuyao = True
            try:
                eff_hot_signals, hot_signal_meta = fuyao_prov.fetch_hot_stock_signals_as_of(
                    as_of_date=eff_as_of_date,
                    prev_trade_date=prev_trade_dt,
                    offline=fcfg.offline,
                )
            finally:
                if owns_temp_fuyao:
                    fuyao_prov.close()
        t_aux = round(time.perf_counter() - t_aux0, 3)

        # 6. 全市场横截面动量与趋势低换手 / 短线爆发计算（在 Stage 1 之前在全主板池上算出真实横截面 RPS5/20/60）
        t_s1 = time.perf_counter()
        base_filter_cfg = fcfg.base_filter or BaseFilterConfig.from_settings(cfg)
        if fcfg.strategy_version:
            forced_ver = str(fcfg.strategy_version).strip().lower()
            base_filter_cfg = replace(
                base_filter_cfg,
                strategy_version=forced_ver,
                enable_v2_trend_gate=(forced_ver == "v2_trend"),
            )
        eff_burst_cfg = fcfg.burst_filter or cfg.burst_swing_filter
        eff_strategy_ver = str(base_filter_cfg.strategy_version or "v2_trend").strip().lower()
        mom_df = compute_cross_section_momentum(
            daily_df=bars_df,
            as_of_date=eff_as_of_date,
            hot_concept_map=eff_hot_concepts,
            money_flow_map=money_flow_map,
            float_shares_map=eff_float_shares,
            hot_signal_map=eff_hot_signals,
            scoring_mode=eff_strategy_ver,
        )

        # Stage 1：主板活跃 + V2_TREND 或 BURST_SWING 分轨硬过滤
        stage1 = run_base_universe_filter(
            bars_df=bars_df,
            stock_names=names_map,
            lifting_df=lifting_df,
            config=base_filter_cfg,
            lifting_status=lifting_status,
            momentum_df=mom_df,
            float_shares_map=eff_float_shares,
            burst_config=eff_burst_cfg,
        )
        t_stage1 = round(time.perf_counter() - t_s1, 3)

        # Stage 2：横截面双强趋势 + 低换手控盘 + 波动率归一化 210 日 CYQ 初筛收窄
        t_s2 = time.perf_counter()
        stage2_list = screen_universe_factors(
            bars_df=bars_df,
            symbols=stage1.passed_symbols,
            top_n=fcfg.stage2_top_n,
            as_of_date=eff_as_of_date,
            momentum_df=mom_df,
            hot_concept_map=eff_hot_concepts,
            money_flow_map=money_flow_map,
            float_shares_map=eff_float_shares,
            hot_signal_map=eff_hot_signals,
            risk_cfg=risk_cfg,
            scoring_mode=eff_strategy_ver,
        )
        t_stage2 = round(time.perf_counter() - t_s2, 3)

        # Stage 3A：通达信扫雷复核
        t_s3 = time.perf_counter()
        stage2_syms = [r.symbol for r in stage2_list]
        if fcfg.offline:
            passed_mine, mine_rejected, mine_summaries = apply_mine_clearance_filter(
                stage2_syms, adata_client=None
            )
        else:
            passed_mine, mine_rejected, mine_summaries = apply_mine_clearance_filter(
                stage2_syms,
                adata_client=active_adata,
                min_safe_score=base_filter_cfg.min_tdx_safe_score,
                cache_date=eff_as_of_date,
            )

        passed_mine_set = set(passed_mine)
        stage2_filtered = [r for r in stage2_list if r.symbol in passed_mine_set]

        # Stage 3B：对通过扫雷的活跃池补齐近 3 日主力资金流（严格按 as_of_date 防前视）并刷新共振分
        mf_meta: Dict[str, Any]
        if money_flow_map is not None:
            eff_money_flow = dict(money_flow_map)
            mf_meta = {"status": "injected", "money_flow_fallback": False, "daily_series": {}}
        elif stage2_filtered and hasattr(active_adata, "get_money_flow_as_of"):
            eff_money_flow, mf_meta = active_adata.get_money_flow_as_of(
                symbols=[r.symbol for r in stage2_filtered],
                as_of_date=eff_as_of_date,
                lookback_days=3,
                offline=fcfg.offline,
            )
        else:
            eff_money_flow = {}
            mf_meta = {"status": "fallback_empty", "money_flow_fallback": True, "daily_series": {}}

        daily_flow_series_map: Dict[str, List[float]] = dict(mf_meta.get("daily_series") or {})
        for fac in stage2_filtered:
            if fac.symbol in eff_money_flow:
                fac.refresh_money_flow(eff_money_flow[fac.symbol])

        # 一次性切片日线供 czsc==1.0.2 右侧强结构计算
        sub_df = bars_df.loc[bars_df["symbol"].isin(passed_mine_set)]
        sub_groups = {str(sym): grp for sym, grp in sub_df.groupby("symbol", sort=False)}
        start_60m = (datetime.strptime(eff_as_of_date, "%Y-%m-%d") - timedelta(days=45)).strftime("%Y-%m-%d")

        # Stage 3C：czsc==1.0.2 右侧强结构 + 35/30/20/15 四维汇总 + 2 万元满仓手数测算
        scored_items: List[Dict[str, Any]] = []
        czsc_cache_by_sym: Dict[str, Any] = {}

        for idx, fac in enumerate(stage2_filtered):
            sym_df = sub_groups.get(fac.symbol)
            if sym_df is None or sym_df.empty:
                continue

            pos_plan = calculate_single_stock_position(fac.latest_close, risk_cfg=risk_cfg)
            if pos_plan.shares < 100:
                continue
            fac.position_plan = pos_plan

            bars_60m_df: pd.DataFrame | None = None
            if not fcfg.offline and fcfg.with_60m and active_router is not None and idx < fcfg.max_60m_fetch:
                try:
                    bars_60m_df = active_router.fetch_60m_bars(
                        symbol=fac.symbol,
                        start_date=start_60m,
                        end_date=eff_as_of_date,
                        adjust=cfg.default_adjust,
                    )
                except Exception as exc:
                    logger.debug("拉取 %s 60m 线失败，自动降级为周线共振: %s", fac.symbol, exc)

            czsc_res = analyze_multi_period(sym_df, bars_60m_df=bars_60m_df, use_weekly_fallback=True)
            czsc_cache_by_sym[fac.symbol] = czsc_res

            if eff_strategy_ver == "v1_legacy":
                eff_czsc_score = float(czsc_res.czsc_score)
                czsc_v2_tags: List[str] = []
            else:
                eff_czsc_score, czsc_v2_tags = compute_v2_czsc_score(czsc_res)

            mine_info = mine_summaries.get(fac.symbol, {})
            final_score = compute_final_aggressive_score(
                momentum_gene_score=fac.momentum_gene_score,
                flow_resonance_score=fac.flow_resonance_score,
                czsc_score=eff_czsc_score,
                cyq_score=fac.cyq.cyq_score,
            )

            base_m = stage1.metrics_by_symbol.get(fac.symbol, {})
            scored_items.append(
                {
                    "symbol": fac.symbol,
                    "name": base_m.get("name") or names_map.get(fac.symbol) or fac.symbol,
                    "latest_date": fac.latest_date,
                    "latest_close": fac.latest_close,
                    "pct_chg_1d": fac.pct_chg_1d,
                    "bias_ma5_pct": fac.bias_ma5_pct,
                    "dd_from_20h_pct": fac.dd_from_20h_pct,
                    "ma20_up": fac.ma20_up,
                    "bull_ma_aligned": fac.bull_ma_aligned,
                    "v2_trend_qualified": bool(base_m.get("v2_trend_qualified", True)),
                    "burst_swing_qualified": bool(base_m.get("burst_swing_qualified", False)),
                    "strategy_version": eff_strategy_ver,
                    "strategy_track": eff_strategy_ver,
                    "scoring_mode": eff_strategy_ver,
                    "main_concept": fac.main_concept,
                    "matched_concepts": fac.matched_concepts,
                    "median_amount_20d_yi": base_m.get("median_amount_20d_yi", 0.0),
                    "avg_amplitude_20d": fac.avg_amplitude_20d,
                    "avg_turnover_5d": fac.avg_turnover_5d,
                    "latest_turnover": fac.latest_turnover,
                    "max_gain_20d": fac.max_gain_20d,
                    "rps_5": fac.rps_5,
                    "rps_20": fac.rps_20,
                    "rps_60": fac.rps_60,
                    "vol_ratio_5_20": fac.vol_ratio_5_20,
                    "vol_ratio_5d": fac.vol_ratio_5d,
                    "close_strength": fac.close_strength,
                    "atr20_pct": fac.atr20_pct,
                    "atr5_pct": fac.atr5_pct,
                    "atr_ratio_5_20": fac.atr_ratio_5_20,
                    "atr5_pct_rank_60d": fac.atr5_pct_rank_60d,
                    "is_shrink_pullback": fac.is_shrink_pullback,
                    "is_atr_contraction": fac.is_atr_contraction,
                    "limit_up_count_20d": fac.limit_up_count_20d,
                    "big_yang_count_20d": fac.big_yang_count_20d,
                    "main_net_inflow_3d": fac.main_net_inflow_3d,
                    "main_net_inflow_daily_3d": daily_flow_series_map.get(fac.symbol, []),
                    "hot_rank": fac.hot_rank,
                    "skyrocket_rank": fac.skyrocket_rank,
                    "hot_rank_change": fac.hot_rank_change,
                    "is_skyrocket": fac.is_skyrocket,
                    "hot_bonus_score": fac.hot_bonus_score,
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
                        "czsc_raw_score": czsc_res.czsc_score,
                        "cyq_score": fac.cyq.cyq_score,
                        "stage2_score": fac.stage2_score,
                        "vp_score": fac.vp_score,
                    },
                    "czsc_v2_tags": czsc_v2_tags,
                    "factors": fac.to_dict(),
                    "czsc": czsc_res.to_dict(),
                    "mine_clearance": mine_info,
                }
            )

        scored_items.sort(
            key=lambda x: (
                x["final_score"],
                x["scores"]["momentum_gene_score"],
                x["scores"]["flow_resonance_score"],
                x["rps_20"],
            ),
            reverse=True,
        )
        top_candidates = scored_items[: max(1, int(fcfg.final_top_n))]
        for rank, item in enumerate(top_candidates, start=1):
            item["rank"] = rank
        t_stage3 = round(time.perf_counter() - t_s3, 3)

        # 自动导出前 N 只候选股的离线交互式 HTML 复盘图
        exported_charts: List[Dict[str, str]] = []
        t_chart0 = time.perf_counter()
        target_charts_dir = charts_dir or cfg.charts_dir
        for item in top_candidates[: max(0, int(fcfg.export_charts_top_n))]:
            sym = item["symbol"]
            sym_df = sub_groups.get(sym)
            czsc_res = czsc_cache_by_sym.get(sym)
            if sym_df is None or czsc_res is None:
                continue
            util_pct = item["capital_utilization_pct"] * 100.0
            extra_badges = [
                {"text": f"进攻总分: {item['final_score']:.1f}", "kind": "accent"},
                {"text": f"主线: {item['main_concept']}", "kind": "good" if item["main_concept"] != "非主线" else ""},
                {"text": f"RPS20: {item['rps_20']:.1f}", "kind": ""},
                {"text": f"可买: {item['planned_lots']}手({util_pct:.0f}%)", "kind": ""},
            ]
            html_path = export_czsc_chart_html(
                symbol=sym,
                daily_df=sym_df,
                czsc_result=czsc_res,
                out_dir=target_charts_dir,
                stock_name=item.get("name", ""),
                extra_badges=extra_badges,
            )
            exported_charts.append({"symbol": sym, "name": item.get("name", sym), "chart_path": str(html_path)})
        t_charts = round(time.perf_counter() - t_chart0, 3)

        # 并行生成领涨主线 Top 15 × 概念内 Top 10（纯本地秒算，不破坏既有 V2_TREND Top 20 口径）
        t_ml0 = time.perf_counter()
        top_concepts_list = list(concept_meta.get("top_concepts") or [])
        mainline_payload: Dict[str, Any] = {
            "as_of_date": eff_as_of_date,
            "concept_count": 0,
            "unique_top10_symbols_count": 0,
            "v2_qualified_unique_count": 0,
            "concepts": [],
            "flat_records": [],
            "cross_concept_leaders": [],
            "elapsed_sec": 0.0,
        }
        if fcfg.enable_mainline_top10 and top_concepts_list:
            try:
                mainline_payload = build_mainline_top15_top10(
                    as_of_date=eff_as_of_date,
                    bars_df=bars_df,
                    momentum_df=mom_df,
                    top_concepts=top_concepts_list,
                    hot_concept_map=eff_hot_concepts,
                    concept_constituents_map=concept_meta.get("concept_constituents"),
                    stock_names=names_map,
                    lifting_df=lifting_df,
                    float_shares_map=eff_float_shares,
                    mine_summaries=mine_summaries,
                    settings=cfg,
                    cache=cache,
                )
            except Exception as exc:
                logger.warning("构建领涨主线 Top 15 × 概念 Top 10 失败（已安全降级不影响主 Top 20）: %s", exc)
        t_mainline = round(time.perf_counter() - t_ml0, 3)

        total_elapsed = round(time.perf_counter() - t0, 3)
        report: Dict[str, Any] = {
            "strategy_version": eff_strategy_ver,
            "as_of_date": fcfg.as_of_date,
            "market_latest_date": market_latest_str,
            "offline_mode": fcfg.offline,
            "lifting_status": lifting_status,
            "concept_fallback": bool(concept_meta.get("concept_fallback", True)),
            "money_flow_fallback": bool(mf_meta.get("money_flow_fallback", True)),
            "hot_list_fallback": bool(hot_signal_meta.get("hot_list_fallback", True)),
            "hot_concepts_top15": top_concepts_list,
            "mainline_top15_top10": mainline_payload,
            "hot_stocks_top10": list(hot_signal_meta.get("hot_top10") or []),
            "skyrocket_stocks_top10": list(hot_signal_meta.get("skyrocket_top10") or []),
            "universe_policy": stage1.universe_policy,
            "aggressive_filter_params": {
                "strategy_version": eff_strategy_ver,
                "max_stock_price": base_filter_cfg.max_stock_price,
                "min_avg_amplitude_20d": base_filter_cfg.min_avg_amplitude_20d,
                "min_avg_turnover_5d": base_filter_cfg.min_avg_turnover_5d,
                "min_single_day_gain_20d": base_filter_cfg.min_single_day_gain_20d,
                "min_median_amount_20d": base_filter_cfg.min_median_amount_20d,
                "v2_max_bias_ma5_pct": base_filter_cfg.v2_max_bias_ma5_pct,
                "v2_max_turnover": base_filter_cfg.v2_max_turnover,
                "v2_max_pct_chg_1d": base_filter_cfg.v2_max_pct_chg_1d,
            },
            "funnel_stats": {
                "universe_total": universe_total,
                "stage1_passed": len(stage1.passed_symbols),
                "stage1_rejected": len(stage1.rejected),
                "stage1_board_rejected": stage1.board_rejected_count,
                "stage1_st_rejected": stage1.st_rejected_count,
                "stage1_price_rejected": stage1.price_rejected_count,
                "stage1_amplitude_rejected": stage1.amplitude_rejected_count,
                "stage1_turnover_rejected": stage1.turnover_rejected_count,
                "stage1_gain_rejected": stage1.gain_rejected_count,
                "stage1_one_word_limit_up_rejected": stage1.one_word_limit_up_rejected_count,
                "stage1_v2_trend_rejected": stage1.v2_trend_rejected_count,
                "stage2_shortlist": len(stage2_list),
                "stage3_passed_mine": len(passed_mine),
                "stage3_mine_rejected": len(mine_rejected),
                "top_n": len(top_candidates),
            },
            "mine_rejected_detail": mine_rejected,
            "timings_sec": {
                "load_parquet": t_load,
                "load_concepts_and_float_shares": t_aux,
                "stage1_aggressive_filter": t_stage1,
                "stage2_momentum_and_cyq": t_stage2,
                "stage3_mine_flow_and_czsc": t_stage3,
                "export_charts": t_charts,
                "mainline_top15_top10": t_mainline,
                "total": total_elapsed,
            },
            "candidates": top_candidates,
            "exported_charts": exported_charts,
        }

        if output_json_path is not None:
            output_json_path.parent.mkdir(parents=True, exist_ok=True)
            # top20_candidates.json 不重复膨胀保存全部 flat_records，主线明细单独落盘 mainline_top15_top10_latest.json
            report_to_write = dict(report)
            report_to_write["mainline_top15_top10"] = {
                "as_of_date": mainline_payload.get("as_of_date"),
                "concept_count": mainline_payload.get("concept_count", 0),
                "unique_top10_symbols_count": mainline_payload.get("unique_top10_symbols_count", 0),
                "v2_qualified_unique_count": mainline_payload.get("v2_qualified_unique_count", 0),
                "elapsed_sec": mainline_payload.get("elapsed_sec", 0.0),
            }
            tmp_out = output_json_path.with_name(
                f".{output_json_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp_out.write_text(json.dumps(report_to_write, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_out, output_json_path)
            if fcfg.enable_mainline_top10 and mainline_payload.get("concepts"):
                ml_path = output_json_path.parent / "mainline_top15_top10_latest.json"
                tmp_ml = ml_path.with_name(
                    f".{ml_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                )
                tmp_ml.write_text(json.dumps(mainline_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp_ml, ml_path)

        return report
    finally:
        if owns_router and active_router is not None:
            active_router.close()


def run_burst_companion_funnel(
    *,
    settings: AppSettings | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    adata_client: ADataClient | None = None,
    router: FailoverMarketDataProvider | None = None,
    stock_names: Dict[str, str] | None = None,
    top_n: int = 20,
    offline: bool = False,
    as_of_date: str | None = None,
    export_charts_top_n: int = 0,
    output_json_path: Path | None = None,
) -> Dict[str, Any]:
    """
    作为 V2_TREND 生产主轨的伴生并行轨道，复用本地日线与当日按日缓存产出短线爆发池
    （BURST_SWING），默认原子落盘至 data_store/burst_top20_candidates.json。
    """
    cfg = settings or get_settings()
    target_path = output_json_path or (cfg.data_store_dir / f"burst_top{max(1, int(top_n))}_candidates.json")
    burst_base_cfg = replace(
        BaseFilterConfig.from_settings(cfg),
        strategy_version="burst_swing",
        enable_v2_trend_gate=False,
    )
    report = run_screening_funnel(
        settings=cfg,
        parquet_store=parquet_store,
        adata_client=adata_client,
        router=router,
        stock_names=stock_names,
        config=FunnelConfig(
            final_top_n=max(1, int(top_n)),
            export_charts_top_n=max(0, int(export_charts_top_n)),
            offline=offline,
            with_60m=False,
            enable_mainline_top10=False,
            as_of_date=as_of_date,
            base_filter=burst_base_cfg,
            burst_filter=cfg.burst_swing_filter,
            strategy_version="burst_swing",
        ),
        charts_dir=cfg.charts_dir,
        output_json_path=None,
    )
    burst_cands = list(report.get("candidates") or [])
    for rk, cand in enumerate(burst_cands, start=1):
        cand["strategy_track"] = "burst_swing"
        cand["scoring_mode"] = "burst_swing"
        cand["selection_source"] = "burst_swing"
        cand["pool_sources"] = [f"爆发波段 #{int(cand.get('rank') or rk)}"]
    report["candidates"] = burst_cands
    report["strategy_version"] = "burst_swing"
    report["strategy_track"] = "burst_swing"

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target_path.with_name(f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_out, target_path)
    return report


def format_top_candidates_table(candidates: List[Dict[str, Any]]) -> str:
    """将 Top 20 激进进攻候选池渲染为终端易读明细表（含仓位利用率 <75% 显性标注）。"""
    header = (
        f"{'#':>2} {'代码':<10} {'名称':<8} {'现价':>7} {'手数/利用率':<16} {'主线概念':<12} "
        f"{'20日振幅':>8} {'5日换手':>8} {'RPS20':>6} {'5/20量比':>8} {'动量/资金/缠论/CYQ':<22} {'总分':>6}"
    )
    lines = [header, "-" * len(header)]
    for c in candidates:
        sc = c.get("scores") or {}
        util_pct = float(c.get("capital_utilization_pct", 0.0)) * 100.0
        warn = "!" if c.get("low_utilization_warning") else ""
        lot_str = f"{c.get('planned_lots', 0)}手/{util_pct:.0f}%{warn}"
        sub_scores = (
            f"{sc.get('momentum_gene_score', 0):.0f}/"
            f"{sc.get('flow_resonance_score', 0):.0f}/"
            f"{sc.get('czsc_score', 0):.0f}/"
            f"{sc.get('cyq_score', 0):.0f}"
        )
        lines.append(
            f"{int(c.get('rank', 0)):>2} {str(c.get('symbol', '')):<10} {str(c.get('name', ''))[:6]:<8} "
            f"{float(c.get('latest_close', 0.0)):>7.2f} {lot_str:<16} {str(c.get('main_concept', '非主线'))[:10]:<12} "
            f"{float(c.get('avg_amplitude_20d', 0.0)) * 100:>7.2f}% {float(c.get('avg_turnover_5d', 0.0)) * 100:>7.2f}% "
            f"{float(c.get('rps_20', 0.0)):>6.1f} {float(c.get('vol_ratio_5_20', 0.0)):>8.2f} "
            f"{sub_scores:<22} {float(c.get('final_score', 0.0)):>6.2f}"
        )
    lines.append("注：手数/利用率后缀 '!' 表示仓位利用率 < 75%（单手占半仓区间警戒）。")
    return "\n".join(lines)


def main() -> None:
    """Phase 2 激进主线高弹性三级漏斗与 HTML 复盘图导出 CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="运行 Phase 2 激进主线高弹性初筛 + czsc==1.0.2 右侧缠论共振漏斗")
    parser.add_argument("--top", type=int, default=20, help="最终输出候选股数量，默认 20")
    parser.add_argument("--stage2-top", type=int, default=80, help="动量+CYQ初筛收窄进入三级的数量，默认 80")
    parser.add_argument("--export-charts", type=int, default=3, help="为前 N 只候选股生成离线 HTML 复盘图，默认 3")
    parser.add_argument("--offline", action="store_true", help="纯离线模式（仅读本地 Parquet 与缓存，不发外网请求）")
    parser.add_argument("--with-60m", action="store_true", help="在线模式下额外拉取 60 分钟 K 线做日线+60m 共振")
    parser.add_argument("--as-of-date", type=str, default="", help="防未来函数截断日期 YYYY-MM-DD")
    parser.add_argument("--out-json", type=str, default="", help="可选：保存 Top 候选 JSON 文件路径")
    args = parser.parse_args()

    settings = get_settings()
    out_json = (
        Path(args.out_json)
        if args.out_json.strip()
        else settings.data_store_dir / f"top{args.top}_candidates.json"
    )
    fcfg = FunnelConfig(
        stage2_top_n=args.stage2_top,
        final_top_n=args.top,
        export_charts_top_n=args.export_charts,
        offline=args.offline,
        with_60m=args.with_60m,
        as_of_date=args.as_of_date.strip() or None,
    )
    report = run_screening_funnel(settings=settings, config=fcfg, output_json_path=out_json)

    print("\n" + format_top_candidates_table(report["candidates"]) + "\n")
    compact = {
        "market_latest_date": report["market_latest_date"],
        "offline_mode": report["offline_mode"],
        "lifting_status": report["lifting_status"],
        "concept_fallback": report["concept_fallback"],
        "money_flow_fallback": report["money_flow_fallback"],
        "hot_concepts_top15": report["hot_concepts_top15"][:15],
        "funnel_stats": report["funnel_stats"],
        "timings_sec": report["timings_sec"],
        "output_json": str(out_json),
        "exported_charts": report["exported_charts"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
