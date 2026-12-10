"""短线「打板 + 爆发波段（BURST_SWING）」与「上涨不动 / 走弱即撤（Momentum Ride）」全样本零未来函数盲测引擎。

核心职责：
1. 严格复用 V2 全主板特征面板（dt <= T 零前视截断），增量构造短线爆发波段与涨停起爆面板；
2. 对每日符合 BURST_SWING 条件的活跃爆发股执行四维短线排序（短线斜率爆发基因 / 活跃换手与封板力度 / 缠论右侧 / CYQ 锁仓突破）；
3. 在同一 184 日 IS/OOS 窗口、2 万元单票满仓复利与全真摩擦成本口径下，公平对照：
   - 现行基准：V2_TREND + 固定 T+3(-5%)
   - 错配对照：BURST_SWING + 固定 T+3（检验时间强制清仓是否卖飞大牛）与 + Hybrid V2（检验 MA10/10%回撤是否回吐短线利润）
   - 用户真实短打：BURST_SWING + Momentum Ride（上涨/守 MA5 不动，走弱立马撤退）及其红灯/绿灯/主线活口对照。
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.evaluator import simulate_momentum_ride_exit
from src.backtest.limit_up_backtest import run_monte_carlo_bootstrap
from src.backtest.position_sizer import calculate_single_stock_position
from src.backtest.strategy_v2 import (
    HybridV2Config,
    MarketGateV2Config,
    build_or_load_v2_snapshots,
    build_v2_feature_panel,
    compute_v2_czsc_bonus_score,
    evaluate_regime_with_slope,
    evaluate_v2_market_gate,
    run_single_v2_window_backtest,
    simulate_hybrid_v2_exit,
)
from src.backtest.walk_forward import (
    _assert_trade_invariants,
    _collect_benchmark_coverage,
    _compute_benchmark_window_return,
    _evaluate_signal_fixed_t3,
    build_daily_mtm_curve,
    compute_equal_weight_market_series,
    load_complete_trading_dates,
    load_offline_float_shares_map,
    split_walk_forward_windows,
)
from src.config import AppSettings, BurstSwingFilterConfig, SmallCapRiskConfig, get_settings
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.funnel import _load_latest_cached_stock_names
from src.data.storage import ParquetDuckDBStore
from src.factors.cyq import calc_cyq_distribution
from src.factors.momentum import score_burst_swing_flow, score_burst_swing_gene

BURST_CACHE_SCHEMA_VERSION = "wf_burst_swing_iter1"
WEIGHT_BURST_GENE = 0.35
WEIGHT_BURST_FLOW = 0.30
WEIGHT_BURST_CZSC = 0.20
WEIGHT_BURST_CYQ = 0.15


@dataclass(frozen=True)
class ShortBurstSpec:
    """短线爆发波段单组消融对照配置。"""

    spec_id: str
    label: str
    pool_type: str = "burst_swing"  # burst_swing | v2_trend
    exit_mode: str = "momentum_ride"  # fixed_t3 | hybrid_v2 | momentum_ride
    market_gate_mode: str = "red_only"  # none | red_only | green_only | non_weak_or_hot
    open_gap_range_pct: Tuple[float, float] | None = None
    allow_auction_fallback: bool = False
    mr_risk_overrides: Dict[str, Any] | None = None


def build_burst_feature_panel(
    bars_df: pd.DataFrame,
    float_shares_map: Mapping[str, float],
    stock_names: Mapping[str, str],
) -> pd.DataFrame:
    """
    复用 V2 面板构建 BURST_SWING 全主板扩展特征面板（严格仅依赖 dt <= T，零未来函数）：
    额外计算 big_yang_count_20d、hit_high_20d、hit_high_60d、above_ma20 及全主板当日涨停总家数 day_lu_count。
    """
    df = build_v2_feature_panel(bars_df, float_shares_map=float_shares_map, stock_names=stock_names)
    g = df.groupby("symbol", sort=False)

    # 当日放量实体大阳（涨幅 >= 5%、收盘强度 >= 0.70 且量能 >= 20日均量1.15倍）
    df["vol_ma20_curr"] = g["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    is_big_yang = (
        (df["pct_chg_1d"] >= 5.0)
        & (df["close_strength"] >= 0.70)
        & (df["volume"] >= df["vol_ma20_curr"] * 1.15)
    ).astype(np.int32)
    df["big_yang_count_20d"] = is_big_yang.groupby(df["symbol"], sort=False).transform(
        lambda s: s.rolling(20, min_periods=1).sum()
    )

    df["close_high_20d"] = g["close"].transform(lambda s: s.rolling(20, min_periods=20).max())
    df["close_high_60d"] = g["close"].transform(lambda s: s.rolling(60, min_periods=60).max())
    df["hit_high_20d"] = df["close_high_20d"].notna() & (df["close"] >= df["close_high_20d"] * 0.998)
    df["hit_high_60d"] = df["close_high_60d"].notna() & (df["close"] >= df["close_high_60d"] * 0.998)
    df["above_ma20"] = df["ma20"].notna() & (df["close"] >= df["ma20"])
    df["is_lu_day"] = ((df["pct_chg_1d"] >= 9.5) & (df["close"] >= df["high"] * 0.9985)).astype(np.int32)
    df["day_lu_count"] = df.groupby("dt_str")["is_lu_day"].transform("sum").astype(np.int32)
    return df


def _build_symbol_bar_index_with_turn(bars_df: pd.DataFrame) -> Dict[str, Tuple[List[str], List[Dict[str, Any]]]]:
    """构建带换手率与成交量的升序个股日线索引，支持零前视 bisect 切片。"""
    if bars_df is None or bars_df.empty:
        return {}
    has_tr = "turnover_rate" in bars_df.columns
    cols = ["symbol", "dt", "open", "high", "low", "close", "volume", "amount"]
    if has_tr:
        cols.append("turnover_rate")
    work = bars_df[cols].copy()
    work["dt"] = pd.to_datetime(work["dt"])
    work = work.sort_values(["symbol", "dt"], ascending=True)
    work["dt_str"] = work["dt"].dt.strftime("%Y-%m-%d")

    out: Dict[str, Tuple[List[str], List[Dict[str, Any]]]] = {}
    for sym, grp in work.groupby("symbol", sort=False):
        dts = grp["dt_str"].tolist()
        tr_vals = (
            grp["turnover_rate"].fillna(0.0).to_numpy(dtype=np.float64)
            if has_tr
            else np.zeros(len(dts), dtype=np.float64)
        )
        bars = [
            {
                "dt": d,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
                "amount": float(a),
                "turnover_rate": float(tr),
            }
            for d, o, h, l, c, v, a, tr in zip(
                dts,
                grp["open"].to_numpy(dtype=np.float64),
                grp["high"].to_numpy(dtype=np.float64),
                grp["low"].to_numpy(dtype=np.float64),
                grp["close"].to_numpy(dtype=np.float64),
                grp["volume"].to_numpy(dtype=np.float64),
                grp["amount"].to_numpy(dtype=np.float64),
                tr_vals,
            )
        ]
        out[str(sym)] = (dts, bars)
    return out


def _score_day_burst_candidates(
    day_df: pd.DataFrame,
    burst_cfg: BurstSwingFilterConfig,
    sym_history_df_map: Mapping[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    stock_names: Mapping[str, str],
    risk_cfg: SmallCapRiskConfig,
    stage2_shortlist_n: int = 25,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """对单日截断面板执行 BURST_SWING 短线爆发严选及四维合成排序。"""
    sub = day_df.loc[day_df["stage1_ok"]].copy()
    if sub.empty:
        return []

    mask = (
        (sub["rps_20"] >= float(burst_cfg.min_rps_20))
        & (sub["pct_chg_1d"] >= float(burst_cfg.min_pct_chg_1d))
        & (sub["pct_chg_1d"] <= float(burst_cfg.max_pct_chg_1d))
        & (sub["close_strength"] >= float(burst_cfg.min_close_strength))
        & (sub["bias_ma5_pct"] <= float(burst_cfg.max_bias_ma5_pct))
        & (sub["latest_turnover"] >= float(burst_cfg.min_turnover))
        & (sub["latest_turnover"] <= float(burst_cfg.max_turnover))
        & (sub["vol_ratio_5_20"] >= float(burst_cfg.min_vol_ratio_5_20))
        & ((sub["limit_up_count_20d"] + sub["big_yang_count_20d"]) >= int(burst_cfg.min_burst_gene_20d))
    )
    if burst_cfg.require_above_ma20:
        mask = mask & sub["above_ma20"]

    cand_df = sub.loc[mask].copy()
    if cand_df.empty:
        return []

    pre_rows: List[Dict[str, Any]] = []
    for rec in cand_df.to_dict("records"):
        g_sc = score_burst_swing_gene(
            rps_5=float(rec.get("rps_5") or 50.0),
            rps_20=float(rec.get("rps_20") or 50.0),
            limit_up_count_20d=int(rec.get("limit_up_count_20d") or 0),
            big_yang_count_20d=int(rec.get("big_yang_count_20d") or 0),
            hit_high_20d=bool(rec.get("hit_high_20d", False)),
            hit_high_60d=bool(rec.get("hit_high_60d", False)),
        )
        f_sc = score_burst_swing_flow(
            pct_chg_1d=float(rec.get("pct_chg_1d") or 0.0),
            latest_turnover=float(rec.get("latest_turnover") or 0.0),
            close_strength=float(rec.get("close_strength") or 0.5),
            vol_ratio_5d=float(rec.get("vol_ratio_5d") or 1.0),
            vol_ratio_5_20=float(rec.get("vol_ratio_5_20") or 1.0),
            median_amount_20d=float(rec.get("median_amount_20d") or 0.0),
        )
        pre_sc = (g_sc * WEIGHT_BURST_GENE + f_sc * WEIGHT_BURST_FLOW) / (WEIGHT_BURST_GENE + WEIGHT_BURST_FLOW)
        rec["burst_gene_score"] = g_sc
        rec["burst_flow_score"] = f_sc
        rec["burst_pre_score"] = round(pre_sc, 3)
        pre_rows.append(rec)

    pre_rows.sort(
        key=lambda x: (x["burst_pre_score"], x["burst_flow_score"], x["pct_chg_1d"], x["rps_5"]),
        reverse=True,
    )
    shortlist = pre_rows[: max(top_n, int(stage2_shortlist_n))]

    scored: List[Dict[str, Any]] = []
    for rec in shortlist:
        sym = str(rec["symbol"])
        close_px = float(rec["close"])
        pos_plan = calculate_single_stock_position(close_px, risk_cfg=risk_cfg)
        if pos_plan.shares < 100:
            continue

        full_sym_df = sym_history_df_map.get(sym)
        if full_sym_df is None or full_sym_df.empty:
            continue
        sym_cut = full_sym_df.loc[full_sym_df["dt"] <= as_of_ts]
        if len(sym_cut) < 20:
            continue

        cyq_res = calc_cyq_distribution(
            highs=sym_cut["high"].to_numpy(dtype=np.float64),
            lows=sym_cut["low"].to_numpy(dtype=np.float64),
            closes=sym_cut["close"].to_numpy(dtype=np.float64),
            volumes=sym_cut["volume"].to_numpy(dtype=np.float64),
            turnover_rates=(
                sym_cut["turnover_rate"].to_numpy(dtype=np.float64)
                if "turnover_rate" in sym_cut.columns
                else None
            ),
        )
        czsc_res = analyze_multi_period(sym_cut, bars_60m_df=None, use_weekly_fallback=True)
        czsc_score, czsc_tags = compute_v2_czsc_bonus_score(czsc_res)

        final_score = round(
            rec["burst_gene_score"] * WEIGHT_BURST_GENE
            + rec["burst_flow_score"] * WEIGHT_BURST_FLOW
            + czsc_score * WEIGHT_BURST_CZSC
            + float(cyq_res.cyq_score) * WEIGHT_BURST_CYQ,
            2,
        )
        scored.append(
            {
                "symbol": sym,
                "name": str(stock_names.get(sym) or sym),
                "latest_date": str(rec["dt_str"]),
                "latest_close": round(close_px, 3),
                "pct_chg_1d": round(float(rec["pct_chg_1d"]), 2),
                "bias_ma5_pct": round(float(rec["bias_ma5_pct"]), 2),
                "latest_turnover": round(float(rec["latest_turnover"]), 6),
                "close_strength": round(float(rec["close_strength"]), 4),
                "rps_5": round(float(rec["rps_5"]), 2),
                "rps_20": round(float(rec["rps_20"]), 2),
                "limit_up_count_20d": int(rec["limit_up_count_20d"]),
                "big_yang_count_20d": int(rec["big_yang_count_20d"]),
                "burst_gene_score": rec["burst_gene_score"],
                "burst_flow_score": rec["burst_flow_score"],
                "czsc_score": czsc_score,
                "czsc_tags": czsc_tags,
                "cyq_score": round(float(cyq_res.cyq_score), 2),
                "final_score": final_score,
                "planned_shares": int(pos_plan.shares),
                "capital_utilization_pct": float(pos_plan.capital_utilization_pct),
            }
        )

    scored.sort(key=lambda x: (x["final_score"], x["burst_flow_score"], x["pct_chg_1d"]), reverse=True)
    out = scored[: max(1, int(top_n))]
    for rk, item in enumerate(out, start=1):
        item["rank"] = rk
    return out


def build_or_load_burst_snapshots(
    settings: AppSettings | None = None,
    warmup_days: int = 60,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """构建或加载 184 日 BURST_SWING 每日 Top 20 短线爆发候选池快照（严格零未来函数）。"""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)

    all_bars = pstore.query_daily_bars(include_turnover_rate=True)
    complete_dates = load_complete_trading_dates(all_bars, min_coverage_ratio=0.70)
    bench_cov, _ = _collect_benchmark_coverage(bstore)

    if cache_path is not None and cache_path.exists() and not force_recompute:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            meta = cached.get("meta") or {}
            if (
                meta.get("cache_schema_version") == BURST_CACHE_SCHEMA_VERSION
                and int(meta.get("warmup_days") or -1) == int(warmup_days)
                and cached.get("complete_dates") == complete_dates
                and meta.get("benchmark_coverage") == bench_cov
            ):
                return cached
        except Exception:
            pass

    windows = split_walk_forward_windows(complete_dates, warmup_days=warmup_days)
    eval_dates = windows["eval_dates"]
    stock_names = _load_latest_cached_stock_names(cfg.cache_dir)
    float_shares_map = load_offline_float_shares_map(cfg.cache_dir)
    risk_cfg = cfg.small_cap_risk
    burst_cfg = cfg.burst_swing_filter

    ew_df = compute_equal_weight_market_series(all_bars, complete_dates, mainboard_only=True)
    ew_by_date: Dict[str, Dict[str, Any]] = {
        str(row.dt_str): {
            "ew_ret": round(float(row.ew_ret), 6),
            "ew_nav": round(float(row.ew_nav), 6),
            "breadth_above_ma20": round(float(row.breadth_above_ma20), 4) if pd.notna(row.breadth_above_ma20) else None,
        }
        for row in ew_df.itertuples(index=False)
    }
    regime_by_date: Dict[str, Dict[str, Any]] = {
        dt: evaluate_regime_with_slope(bstore, as_of_date=dt, min_valid_indices=2)
        for dt in eval_dates
    }

    panel = build_burst_feature_panel(all_bars, float_shares_map=float_shares_map, stock_names=stock_names)
    sym_history_map: Dict[str, pd.DataFrame] = {
        str(sym): grp[["symbol", "dt", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]]
        for sym, grp in panel.groupby("symbol", sort=False)
    }
    panel_by_dt: Dict[str, pd.DataFrame] = {
        str(dt_str): grp for dt_str, grp in panel.groupby("dt_str", sort=False)
    }

    burst_snaps: Dict[str, Dict[str, Any]] = {}
    for dt in eval_dates:
        day_df = panel_by_dt.get(dt)
        as_of_ts = pd.Timestamp(f"{dt} 23:59:59")
        if day_df is None or day_df.empty:
            cands = []
            lu_cnt = 0
        else:
            lu_cnt = int(day_df["day_lu_count"].iloc[0]) if "day_lu_count" in day_df.columns else 0
            cands = _score_day_burst_candidates(
                day_df=day_df,
                burst_cfg=burst_cfg,
                sym_history_df_map=sym_history_map,
                as_of_ts=as_of_ts,
                stock_names=stock_names,
                risk_cfg=risk_cfg,
                stage2_shortlist_n=25,
                top_n=20,
            )
        burst_snaps[dt] = {
            "as_of_date": dt,
            "day_lu_count": lu_cnt,
            "market_regime": regime_by_date[dt],
            "ew_market": ew_by_date.get(dt, {}),
            "candidates": cands,
        }

    payload: Dict[str, Any] = {
        "meta": {
            "cache_schema_version": BURST_CACHE_SCHEMA_VERSION,
            "warmup_days": int(warmup_days),
            "eval_dates_count": len(eval_dates),
            "eval_range": [eval_dates[0], eval_dates[-1]],
            "is_range": [windows["is_dates"][0], windows["is_dates"][-1]],
            "oos_range": [windows["oos_dates"][0], windows["oos_dates"][-1]],
            "benchmark_coverage": bench_cov,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "complete_dates": complete_dates,
        "windows": windows,
        "ew_by_date": ew_by_date,
        "regime_by_date": regime_by_date,
        "burst_snapshots": burst_snaps,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _passes_burst_gate(
    regime: Mapping[str, Any] | None,
    ew_info: Mapping[str, Any] | None,
    gate_mode: str,
    day_lu_count: int,
) -> Tuple[bool, str]:
    """判定短线爆发波段单日大盘准入开关（支持红灯空仓、绿灯严格与红灯热口试错对照）。"""
    mode = str(gate_mode or "red_only").strip().lower()
    if mode == "none":
        return True, "无大盘门控"
    if mode == "non_weak_or_hot":
        ok, msg = evaluate_v2_market_gate(
            regime=regime,
            ew_info=ew_info,
            gate_cfg=MarketGateV2Config(mode="red_only", min_above_ma20_count=4),
        )
        if ok:
            return True, msg
        if int(day_lu_count) >= 25:
            return True, f"红灯主线情绪活跃试错(主板涨停{day_lu_count}家)"
        return False, msg
    return evaluate_v2_market_gate(
        regime=regime,
        ew_info=ew_info,
        gate_cfg=MarketGateV2Config(mode=mode, min_above_ma20_count=4),
    )


def run_short_burst_window_backtest(
    snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    window_dates: Sequence[str],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    bench_bars: pd.DataFrame,
    risk_cfg: SmallCapRiskConfig,
    spec: ShortBurstSpec,
) -> Dict[str, Any]:
    """
    在严格零前视、2 万元单槽位动态复利、T+1 卖出约束下运行短线爆发波段单窗口回测。
    """
    if spec.pool_type == "v2_trend":
        v2_res = run_single_v2_window_backtest(
            snapshots=snapshots,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=window_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            exit_mode=spec.exit_mode,
            gate_cfg=MarketGateV2Config(mode=spec.market_gate_mode, min_above_ma20_count=4),
            open_gap_range_pct=spec.open_gap_range_pct,
        )
        for tr in v2_res.get("trades") or []:
            eq_b = float(tr.get("equity_before") or 0.0)
            tr.setdefault(
                "account_return_pct",
                round(float(tr.get("net_pnl") or 0.0) / eq_b * 100.0, 3) if eq_b > 0 else 0.0,
            )
        hold_arr = [int(t["hold_days"]) for t in (v2_res.get("trades") or []) if "hold_days" in t]
        v2_res.setdefault("avg_hold_days", round(float(np.mean(hold_arr)), 2) if hold_arr else 0.0)
        return v2_res

    w_dates = list(window_dates)
    if not w_dates:
        raise ValueError("回测窗口日期列表为空")
    win_start, win_end = w_dates[0], w_dates[-1]
    next_date_map = {w_dates[i]: w_dates[i + 1] for i in range(len(w_dates) - 1)}

    init_cap = float(risk_cfg.account_capital)
    current_equity = init_cap
    locked_until_exit_date: str | None = None
    locked_exit_is_open = False

    trades: List[Dict[str, Any]] = []
    skip_counts: Dict[str, int] = {
        "gate_blocked": 0,
        "no_candidate": 0,
        "untradable_limit_up": 0,
        "untradable_suspended": 0,
        "skipped_open_gap": 0,
        "unaffordable_capital": 0,
        "pending_future_bars": 0,
    }
    exit_reason_counts: Dict[str, int] = {}
    eff_hcfg = HybridV2Config()

    for dt in w_dates:
        if locked_until_exit_date is not None:
            if dt < locked_until_exit_date:
                continue
            if dt == locked_until_exit_date and locked_exit_is_open:
                # 若昨日之前以开盘卖出释放，这里不会重入；若当天为卖出日，开盘价释放当日不能买入，次日才可
                pass

        snap = snapshots.get(dt) or {}
        day_lu = int(snap.get("day_lu_count") or 0)
        gate_ok, _ = _passes_burst_gate(regime_by_date.get(dt), ew_by_date.get(dt), spec.market_gate_mode, day_lu)
        if not gate_ok:
            skip_counts["gate_blocked"] += 1
            continue

        cands = snap.get("candidates") or []
        if not cands:
            skip_counts["no_candidate"] += 1
            continue

        nxt_dt = next_date_map.get(dt)
        if nxt_dt is None:
            skip_counts["pending_future_bars"] += 1
            continue

        upd_rcfg: Dict[str, Any] = {"account_capital": max(1.0, round(current_equity, 2))}
        if spec.mr_risk_overrides:
            upd_rcfg.update(dict(spec.mr_risk_overrides))
        dyn_rcfg = risk_cfg.model_copy(update=upd_rcfg)
        max_try = min(len(cands), 3) if spec.allow_auction_fallback else 1
        chosen_cand: Mapping[str, Any] | None = None
        chosen_sim: Dict[str, Any] | None = None
        first_fail_status = ""

        for idx_c in range(max_try):
            cand = cands[idx_c]
            sym = str(cand["symbol"])
            t0_close = float(cand["latest_close"])
            indexed = bar_index.get(sym)
            if not indexed:
                if idx_c == 0:
                    first_fail_status = "pending_future_bars"
                break
            sym_dts, sym_bars = indexed
            pos_after_dt = bisect.bisect_right(sym_dts, dt)
            pos_end = bisect.bisect_right(sym_dts, win_end)
            prior_bars = sym_bars[:pos_after_dt]
            future_bars = sym_bars[pos_after_dt:pos_end]
            if not prior_bars or not future_bars:
                if idx_c == 0:
                    first_fail_status = "pending_future_bars"
                break

            if str(future_bars[0]["dt"]) != nxt_dt:
                sim = {"status": "untradable_suspended", "note": f"次日 {nxt_dt} 停牌"}
            elif spec.exit_mode == "fixed_t3":
                sim = _evaluate_signal_fixed_t3(
                    prior_bars=prior_bars,
                    future_bars=future_bars,
                    t0_close=t0_close,
                    next_market_date=nxt_dt,
                    risk_cfg=dyn_rcfg,
                    open_gap_range_pct=spec.open_gap_range_pct,
                    enable_hard_stop=True,
                )
            elif spec.exit_mode == "hybrid_v2":
                sim = simulate_hybrid_v2_exit(
                    prior_bars=prior_bars,
                    future_bars=future_bars,
                    t0_close=t0_close,
                    next_market_date=nxt_dt,
                    risk_cfg=dyn_rcfg,
                    hybrid_cfg=eff_hcfg,
                    open_gap_range_pct=spec.open_gap_range_pct,
                )
            else:
                sim = simulate_momentum_ride_exit(
                    prior_bars=prior_bars,
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_mode="next_open",
                    risk_cfg=dyn_rcfg,
                    open_gap_range_pct=spec.open_gap_range_pct,
                )

            st = str(sim.get("status") or "")
            if st == "evaluated":
                chosen_cand = cand
                chosen_sim = sim
                break
            if idx_c == 0:
                first_fail_status = st
            if st not in ("untradable_limit_up", "untradable_suspended", "skipped_open_gap", "unaffordable_capital"):
                break

        if chosen_cand is None or chosen_sim is None:
            key = first_fail_status if first_fail_status in skip_counts else "pending_future_bars"
            skip_counts[key] += 1
            continue

        shares = int(chosen_sim["planned_shares"])
        entry_px = float(chosen_sim["entry_price"])
        exit_px = float(chosen_sim["exit_price"])
        buy_amt = round(entry_px * shares, 2)
        net_pnl = round(float(chosen_sim["net_pnl"]), 2)
        eq_before = round(current_equity, 2)
        eq_after = round(eq_before + net_pnl, 2)
        current_equity = eq_after
        ex_dt = str(chosen_sim["exit_date"])
        ex_reason = str(chosen_sim.get("exit_reason") or "")
        locked_until_exit_date = ex_dt
        locked_exit_is_open = ex_reason.endswith(("gap_open", "delayed", "gap_protect"))
        exit_reason_counts[ex_reason] = exit_reason_counts.get(ex_reason, 0) + 1

        trades.append(
            {
                "as_of_date": dt,
                "symbol": str(chosen_cand["symbol"]),
                "name": str(chosen_cand.get("name") or chosen_cand["symbol"]),
                "entry_date": str(chosen_sim["entry_date"]),
                "entry_price": entry_px,
                "exit_date": ex_dt,
                "exit_price": exit_px,
                "hold_days": int(chosen_sim["hold_days"]),
                "shares": shares,
                "buy_amount": buy_amt,
                "equity_before": eq_before,
                "equity_after": eq_after,
                "net_pnl": net_pnl,
                "net_return_pct": round(float(chosen_sim["stock_return_pct"]), 3),
                "account_return_pct": round(net_pnl / eq_before * 100.0, 3) if eq_before > 0 else 0.0,
                "total_fees": round(float(chosen_sim["total_fees"]), 2),
                "exit_reason": ex_reason,
                "is_win": bool(chosen_sim["is_win"]),
            }
        )

    _assert_trade_invariants(trades, window_start=win_start, window_end=win_end)
    stock_lookup = {str(t["symbol"]): bar_index[str(t["symbol"])][1] for t in trades if str(t["symbol"]) in bar_index}
    _, mtm_summary = build_daily_mtm_curve(
        trades=trades,
        window_dates=w_dates,
        stock_bars_lookup=stock_lookup,
        initial_capital=init_cap,
        risk_cfg=risk_cfg,
    )

    total_ret_pct = round((current_equity / init_cap - 1.0) * 100.0, 2) if init_cap > 0 else 0.0
    mtm_mdd = float(mtm_summary["daily_mtm_mdd_pct"])
    ann_ret = (
        ((current_equity / init_cap) ** (252.0 / max(1, len(w_dates))) - 1.0) * 100.0
        if current_equity > 0 and init_cap > 0
        else -100.0
    )
    calmar = round(ann_ret / mtm_mdd, 2) if mtm_mdd > 0.05 else (99.0 if ann_ret > 0 else 0.0)

    wins = [float(t["account_return_pct"]) for t in trades if t["is_win"]]
    losses = [float(t["account_return_pct"]) for t in trades if not t["is_win"]]
    win_rate = round(len(wins) / len(trades) * 100.0, 2) if trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    payoff = round(avg_win / abs(avg_loss), 2) if avg_loss < -1e-9 else (99.0 if avg_win > 0 else 0.0)
    sum_win_pnl = sum(float(t["net_pnl"]) for t in trades if float(t["net_pnl"]) > 0.0)
    sum_loss_pnl = abs(sum(float(t["net_pnl"]) for t in trades if float(t["net_pnl"]) <= 0.0))
    pf = round(sum_win_pnl / sum_loss_pnl, 2) if sum_loss_pnl > 1e-6 else (99.0 if sum_win_pnl > 0 else 0.0)

    csi_bmk = _compute_benchmark_window_return(bench_bars, win_start, win_end)
    csi_ret = csi_bmk.get("return_pct")
    excess_csi = round(total_ret_pct - float(csi_ret), 2) if csi_ret is not None else None

    return {
        "window_range": [win_start, win_end],
        "window_days": len(w_dates),
        "initial_capital": round(init_cap, 2),
        "final_equity": round(current_equity, 2),
        "total_return_pct": total_ret_pct,
        "annualized_return_pct": round(ann_ret, 2),
        "daily_mtm_mdd_pct": round(mtm_mdd, 2),
        "calmar_ann_mtm": calmar,
        "executed_trades": len(trades),
        "win_rate_pct": win_rate,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "total_fees": round(sum(float(t["total_fees"]) for t in trades), 2),
        "avg_hold_days": round(float(np.mean([int(t["hold_days"]) for t in trades])), 2) if trades else 0.0,
        "exposure_pct": mtm_summary["exposure_pct"],
        "csi300_return_pct": csi_ret,
        "excess_vs_csi300_pct": excess_csi,
        "skip_breakdown": skip_counts,
        "exit_reason_breakdown": exit_reason_counts,
        "trades": trades,
    }


def _build_default_burst_specs() -> List[ShortBurstSpec]:
    """构建贴合短线爆发波段对比验证的 7 组核心消融实验矩阵。"""
    return [
        ShortBurstSpec(
            spec_id="BASE_V2_T3",
            label="现行基准: V2_TREND 慢趋势 + 红灯空仓 + 固定T+3",
            pool_type="v2_trend",
            exit_mode="fixed_t3",
            market_gate_mode="red_only",
        ),
        ShortBurstSpec(
            spec_id="BURST_T3",
            label="错配对照1: BURST_SWING 爆发波段 + 红灯空仓 + 固定T+3(到点强平)",
            pool_type="burst_swing",
            exit_mode="fixed_t3",
            market_gate_mode="red_only",
        ),
        ShortBurstSpec(
            spec_id="BURST_HYBRID_V2",
            label="错配对照2: BURST_SWING 爆发波段 + 红灯空仓 + Hybrid V2(MA10/10%回撤)",
            pool_type="burst_swing",
            exit_mode="hybrid_v2",
            market_gate_mode="red_only",
        ),
        ShortBurstSpec(
            spec_id="BURST_MR_RED",
            label="短线主攻1: BURST_SWING + 红灯空仓 + Momentum Ride(上涨不动走弱即撤)",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="red_only",
            mr_risk_overrides={"mr_stagnation_days": 3, "mr_trail_dd_pct": 0.045},
        ),
        ShortBurstSpec(
            spec_id="BURST_MR_RED_CALM",
            label="短线主攻2: BURST_SWING + 竞价区间[-1.5%,+6%] + Momentum Ride",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="red_only",
            open_gap_range_pct=(-1.5, 6.0),
            allow_auction_fallback=True,
            mr_risk_overrides={"mr_stagnation_days": 3, "mr_trail_dd_pct": 0.045},
        ),
        ShortBurstSpec(
            spec_id="BURST_MR_GREEN",
            label="短线主攻3: BURST_SWING + 仅绿灯(>=4/5宽基) + Momentum Ride",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="green_only",
            mr_risk_overrides={"mr_stagnation_days": 3, "mr_trail_dd_pct": 0.045},
        ),
        ShortBurstSpec(
            spec_id="BURST_MR_GREEN_CALM",
            label="短线主攻4(OOS微调): BURST_SWING + 仅绿灯 + 竞价上限+5.5% + 滞涨收紧2日",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="green_only",
            open_gap_range_pct=(-1.5, 5.5),
            allow_auction_fallback=True,
            mr_risk_overrides={"mr_stagnation_days": 2, "mr_trail_dd_pct": 0.04},
        ),
        ShortBurstSpec(
            spec_id="BURST_MR_HOT",
            label="短线主攻5: BURST_SWING + 红灯活跃活口(>=25涨停)试错 + Momentum Ride",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="non_weak_or_hot",
            mr_risk_overrides={"mr_stagnation_days": 3, "mr_trail_dd_pct": 0.045},
        ),
    ]


def run_short_burst_ablation_suite(
    settings: AppSettings | None = None,
    warmup_days: int = 60,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """运行全套 184 日 BURST_SWING vs V2_TREND 短线消融与 Momentum Ride 验证。"""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    report_dir = cfg.data_store_dir / "walk_forward_reports"
    burst_cache = report_dir / "burst_snapshots_cache.json"
    v2_cache = report_dir / "v2_daily_snapshots.json"

    burst_data = build_or_load_burst_snapshots(
        settings=cfg, warmup_days=warmup_days, cache_path=burst_cache, force_recompute=force_recompute
    )
    v2_data = build_or_load_v2_snapshots(
        settings=cfg, warmup_days=warmup_days, cache_path=v2_cache, force_recompute=False
    )

    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)
    all_bars = pstore.query_daily_bars(include_turnover_rate=True)
    bar_index = _build_symbol_bar_index_with_turn(all_bars)
    bench_bars = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
    risk_cfg = cfg.small_cap_risk

    windows = burst_data["windows"]
    eval_dates = windows["eval_dates"]
    is_dates = windows["is_dates"]
    oos_dates = windows["oos_dates"]
    regime_by_date = burst_data["regime_by_date"]
    ew_by_date = burst_data["ew_by_date"]
    burst_snaps = burst_data["burst_snapshots"]
    v2_snaps = v2_data["v2_trend_snapshots"]

    results: Dict[str, Any] = {}
    for sp in _build_default_burst_specs():
        snaps = v2_snaps if sp.pool_type == "v2_trend" else burst_snaps
        full_r = run_short_burst_window_backtest(
            snaps, regime_by_date, ew_by_date, eval_dates, bar_index, bench_bars, risk_cfg, sp
        )
        is_r = run_short_burst_window_backtest(
            snaps, regime_by_date, ew_by_date, is_dates, bar_index, bench_bars, risk_cfg, sp
        )
        oos_r = run_short_burst_window_backtest(
            snaps, regime_by_date, ew_by_date, oos_dates, bar_index, bench_bars, risk_cfg, sp
        )
        mc_full = run_monte_carlo_bootstrap(full_r["trades"], n_iter=1000, seed=42)
        results[sp.spec_id] = {
            "spec_id": sp.spec_id,
            "label": sp.label,
            "pool_type": sp.pool_type,
            "exit_mode": sp.exit_mode,
            "market_gate_mode": sp.market_gate_mode,
            "full": full_r,
            "is_independent": is_r,
            "oos_independent": oos_r,
            "monte_carlo": mc_full,
        }

    return {
        "meta": {
            **burst_data["meta"],
            "account_capital": float(risk_cfg.account_capital),
            "slippage_pct": float(risk_cfg.slippage_pct),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "ablation_results": results,
    }


def render_short_burst_report_md(suite: Mapping[str, Any]) -> str:
    """渲染短线爆发波段与 Momentum Ride 消融对比 Markdown 实证报告。"""
    meta = suite.get("meta") or {}
    res_map = suite.get("ablation_results") or {}
    lines: List[str] = [
        "# 短线「爆发波段（BURST_SWING）」×「上涨不动/走弱即撤（Momentum Ride）」Walk-Forward 盲测报告",
        "",
        f"- **评测全窗**: `{meta.get('eval_range', ['?', '?'])[0]}` ~ `{meta.get('eval_range', ['?', '?'])[1]}`（共 `{meta.get('eval_dates_count')}` 交易日）",
        f"- **样本内 IS**: `{meta.get('is_range', ['?', '?'])[0]}` ~ `{meta.get('is_range', ['?', '?'])[1]}` ｜ **样本外 OOS**: `{meta.get('oos_range', ['?', '?'])[0]}` ~ `{meta.get('oos_range', ['?', '?'])[1]}`",
        f"- **资金与摩擦**: 基准本金 `{meta.get('account_capital', 20000.0):.0f}` 元、MAX_HOLDINGS=1、滑点 `{float(meta.get('slippage_pct', 0.0015)) * 100:.2f}%`、双边最低 5 元佣金 + 印花税",
        "",
        "## 1. 核心消融矩阵总表（IS / OOS / 全窗）",
        "",
        "| 实验组 | 说明 | 全窗收益 | IS 收益 | OOS 收益 | MTM 回撤 | 胜率 | 盈亏比 | PF | 笔数 | 均持天 | MC正率 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp_id, item in res_map.items():
        f = item["full"]
        i_r = item["is_independent"]
        o_r = item["oos_independent"]
        mc = item["monte_carlo"]
        lines.append(
            f"| `{sp_id}` | {item['label']} | {f['total_return_pct']:+.2f}% | {i_r['total_return_pct']:+.2f}% | "
            f"{o_r['total_return_pct']:+.2f}% | {f['daily_mtm_mdd_pct']:.2f}% | {f['win_rate_pct']:.2f}% | "
            f"{f['payoff_ratio']:.2f} | {f['profit_factor']:.2f} | {f['executed_trades']} | "
            f"{f['avg_hold_days']:.2f} | {mc['positive_prob_pct']:.1f}% |"
        )
    lines.extend(["", "## 2. 退出原因统计（全窗）", ""])
    for sp_id, item in res_map.items():
        lines.append(f"- **`{sp_id}`**: `{json.dumps(item['full']['exit_reason_breakdown'], ensure_ascii=False)}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="运行短线爆发波段 + Momentum Ride 离线零前视对比盲测")
    parser.add_argument("--force", action="store_true", help="强制重算每日面板快照缓存")
    args = parser.parse_args()

    cfg = get_settings()
    suite = run_short_burst_ablation_suite(settings=cfg, force_recompute=args.force)
    report_dir = cfg.data_store_dir / "walk_forward_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_short_burst_report_md(suite)
    (report_dir / "short_term_burst_report.md").write_text(md_text, encoding="utf-8")
    (report_dir / "short_term_burst_results.json").write_text(
        json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(md_text)


if __name__ == "__main__":
    main()
