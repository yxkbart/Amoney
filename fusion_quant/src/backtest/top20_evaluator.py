"""主线 Top 20 零前视历史回补与频次分层扣费回测引擎（按 10 日入选频次 / 排名段 / 乖离率自证）。"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.czsc_engine.funnel import FunnelConfig, _load_latest_cached_stock_names, run_screening_funnel
from src.data.storage import ParquetDuckDBStore

from .benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from .evaluator import (
    VALID_ENTRY_MODES,
    _apply_sell_slippage,
    _build_bar_index,
    _simulate_short_term_exit,
    is_one_word_limit_up,
    simulate_trend_ride_exit,
)
from .position_sizer import (
    apply_execution_slippage,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from .repository import RecommendationRepository

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

# 频次分层、排名段与乖离率分组展示顺序与中文标签（大样本实证：首次上榜显著优于连续老龙，去神话化标注）
FREQ_TIER_ORDER = ("first", "golden", "veteran")
FREQ_TIER_LABELS = {
    "first": "首次上榜 (10日1次 · 首选)",
    "golden": "重复上榜 (10日2~4次)",
    "veteran": "连续老龙 (10日≥5次 · 防追高)",
}

RANK_BUCKET_ORDER = ("top1_5", "top6_10", "top11_20")
RANK_BUCKET_LABELS = {
    "top1_5": "Top 1~5（头部直推）",
    "top6_10": "Top 6~10（潜伏中段）",
    "top11_20": "Top 11~20（早期露头）",
}

BIAS_BUCKET_ORDER = ("low_bias", "mid_bias", "high_bias")
BIAS_BUCKET_LABELS = {
    "low_bias": "低乖离健康 (MA5≤8%)",
    "mid_bias": "温和偏高 (8%~12%)",
    "high_bias": "高乖离透支 (>12%)",
}


def _classify_freq_tier(appear_10d: int) -> str:
    """将截至当日近 10 日入选次数映射为频次分组键。"""
    if appear_10d >= 5:
        return "veteran"
    if appear_10d >= 2:
        return "golden"
    return "first"


def _classify_rank_bucket(rank: int) -> str:
    """将 Top 20 排名映射为头部/中段/早期露头三个分层。"""
    if rank <= 5:
        return "top1_5"
    if rank <= 10:
        return "top6_10"
    return "top11_20"


def _classify_bias_bucket(bias_ma5_pct: Optional[float]) -> str:
    """将评估日收盘相对 MA5 乖离率映射为健康/温和/透支分层。"""
    if bias_ma5_pct is None:
        return "mid_bias"
    b = float(bias_ma5_pct)
    if b <= 8.0:
        return "low_bias"
    if b <= 12.0:
        return "mid_bias"
    return "high_bias"


def _list_complete_trading_dates(
    parquet_store: ParquetDuckDBStore,
    *,
    lookback_days: int = 20,
    end_date: str | None = None,
    min_coverage_ratio: float = 0.70,
) -> List[str]:
    """
    通过 DuckDB 统计每日有效落盘标的覆盖数，筛选最近 N 个完整盘后交易日（升序），
    自动剔除仅盘中同步了少量自选股的残缺交易日，防止污染全市场横截面排名。
    """
    if not parquet_store._list_partition_files():
        return []

    glob_pattern = parquet_store._parquet_glob_expr()
    cutoff = (end_date or "").strip()[:10]
    where_sql = f"WHERE dt <= DATE '{cutoff}'" if cutoff else ""
    sql = f"""
        SELECT CAST(dt AS VARCHAR) AS dt_str, COUNT(DISTINCT symbol) AS sym_cnt
        FROM read_parquet('{glob_pattern}', hive_partitioning=true)
        {where_sql}
        GROUP BY dt
        ORDER BY dt DESC
        LIMIT ?
    """
    import duckdb

    con = duckdb.connect(database=":memory:")
    try:
        df = con.execute(sql, [max(int(lookback_days) * 3, 60)]).fetchdf()
    finally:
        con.close()

    if df.empty:
        return []

    max_cnt = int(df["sym_cnt"].max())
    min_required = max(1, int(max_cnt * float(min_coverage_ratio)))
    complete = [
        str(row.dt_str)[:10]
        for row in df.itertuples(index=False)
        if int(row.sym_cnt) >= min_required
    ]
    selected = list(reversed(complete[: max(1, int(lookback_days))]))
    return selected


def backfill_funnel_top20_history(
    *,
    settings: AppSettings | None = None,
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    lookback_days: int = 20,
    end_date: str | None = None,
    top_n: int = 20,
    force_overwrite: bool = False,
    sync_latest_json_first: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Dict[str, Any]:
    """
    严格零未来函数一键回补近 N 个完整交易日的主线 Top 20 历史归档：
    1. 若 sync_latest_json_first=True，优先将最新在线跑批产出的 top20_candidates.json 原样落库
       （保留真实在线热榜/概念/扫雷分）；
    2. 对缺失的历史完整交易日，逐日按 dt <= as_of_date 截断执行纯离线 run_screening_funnel，
       以 preserve_online=True 幂等写入 funnel_top20_history，绝不覆盖真实在线跑批日。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    repo = repository or RecommendationRepository(cfg.sqlite_path)
    pstore = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)

    synced_online_date: Optional[str] = None
    if sync_latest_json_first:
        top_json = cfg.data_store_dir / "top20_candidates.json"
        if top_json.exists():
            try:
                import json

                payload = json.loads(top_json.read_text(encoding="utf-8"))
                cands = payload.get("candidates") or []
                dt_str = str(payload.get("as_of_date") or payload.get("market_latest_date") or "").strip()[:10]
                if dt_str and cands:
                    is_off = bool(payload.get("offline_mode", False))
                    repo.save_funnel_top20_snapshot(
                        as_of_date=dt_str,
                        candidates=cands[: int(top_n)],
                        is_offline_backfill=is_off,
                        preserve_online=is_off,
                    )
                    synced_online_date = dt_str
            except Exception as exc:
                logger.warning("同步本地 top20_candidates.json 至历史表跳过: %s", exc)

    target_dates = _list_complete_trading_dates(
        pstore,
        lookback_days=int(lookback_days),
        end_date=end_date,
    )
    existing_dates = set(repo.list_funnel_top20_dates())
    stock_names = _load_latest_cached_stock_names(cfg.cache_dir)

    processed_dates: List[str] = []
    skipped_dates: List[str] = []
    errors: List[Dict[str, str]] = []
    total_saved_rows = 0

    for idx, dt in enumerate(target_dates, start=1):
        if not force_overwrite and dt in existing_dates:
            skipped_dates.append(dt)
            if progress_cb:
                progress_cb(idx, len(target_dates), f"{dt} 已存在跳过")
            continue
        try:
            fcfg = FunnelConfig(
                stage2_top_n=80,
                final_top_n=int(top_n),
                export_charts_top_n=0,
                offline=True,
                with_60m=False,
                as_of_date=dt,
            )
            rep = run_screening_funnel(
                settings=cfg,
                parquet_store=pstore,
                stock_names=stock_names,
                config=fcfg,
                output_json_path=None,
            )
            cands = rep.get("candidates") or []
            saved = repo.save_funnel_top20_snapshot(
                as_of_date=dt,
                candidates=cands,
                is_offline_backfill=True,
                preserve_online=not force_overwrite,
            )
            total_saved_rows += saved
            processed_dates.append(dt)
            if progress_cb:
                progress_cb(idx, len(target_dates), f"{dt} 回补完成（{saved} 只）")
        except Exception as exc:
            logger.warning("回补 %s Top 20 失败: %s", dt, exc)
            errors.append({"date": dt, "error": str(exc)})

    all_dates = repo.list_funnel_top20_dates()
    return {
        "status": "ok" if not errors else "partial",
        "lookback_days": int(lookback_days),
        "synced_online_date": synced_online_date,
        "target_dates_count": len(target_dates),
        "processed_dates": processed_dates,
        "skipped_dates": skipped_dates,
        "total_saved_rows": total_saved_rows,
        "stored_dates_total": len(all_dates),
        "latest_stored_date": all_dates[0] if all_dates else None,
        "oldest_stored_date": all_dates[-1] if all_dates else None,
        "errors": errors,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _aggregate_trade_bucket(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总单个分组内的扣费回测胜率、均收益、中位数、超额、大肉率（Hybrid 阶段二激活率）与最大单笔盈亏。"""
    total = len(records)
    evaluated = [r for r in records if r.get("status") == "evaluated"]
    untradable = sum(1 for r in records if r.get("status") == "untradable_limit_up")
    skipped_gap = sum(1 for r in records if r.get("status") == "skipped_open_gap")
    pending = sum(1 for r in records if r.get("status") == "pending_future_bars")

    if not evaluated:
        return {
            "total_signals": total,
            "evaluated_count": 0,
            "untradable_limit_up_count": untradable,
            "skipped_open_gap_count": skipped_gap,
            "pending_count": pending,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "median_return_pct": None,
            "avg_excess_return_pct": None,
            "outperform_rate_pct": None,
            "big_win_rate_pct": None,
            "max_gain_pct": None,
            "max_loss_pct": None,
            "avg_total_fees": None,
        }

    rets = np.asarray([float(r["stock_return_pct"]) for r in evaluated], dtype=np.float64)
    wins = sum(1 for r in evaluated if float(r["stock_return_pct"]) > 0.0)
    big_wins = sum(
        1
        for r in evaluated
        if bool(r.get("phase2_activated")) or float(r["stock_return_pct"]) >= 15.0
    )
    excess_vals = [float(r["excess_return_pct"]) for r in evaluated if r.get("excess_return_pct") is not None]
    outperf = sum(1 for v in excess_vals if v > 0.0)
    fees = [float(r["total_fees"]) for r in evaluated if r.get("total_fees") is not None]

    return {
        "total_signals": total,
        "evaluated_count": len(evaluated),
        "untradable_limit_up_count": untradable,
        "skipped_open_gap_count": skipped_gap,
        "pending_count": pending,
        "win_rate_pct": round(wins / len(evaluated) * 100.0, 2),
        "avg_return_pct": round(float(np.mean(rets)), 3),
        "median_return_pct": round(float(np.median(rets)), 3),
        "avg_excess_return_pct": round(float(np.mean(excess_vals)), 3) if excess_vals else None,
        "outperform_rate_pct": round(outperf / len(excess_vals) * 100.0, 2) if excess_vals else None,
        "big_win_rate_pct": round(big_wins / len(evaluated) * 100.0, 2),
        "max_gain_pct": round(float(np.max(rets)), 2),
        "max_loss_pct": round(float(np.min(rets)), 2),
        "avg_total_fees": round(float(np.mean(fees)), 2) if fees else None,
    }


def _evaluate_single_t3(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_mode: str,
    risk_cfg: SmallCapRiskConfig,
    open_gap_range_pct: Tuple[float, float] | None,
    bench_index: Dict[str, Dict[str, float]],
    as_of_date: str,
) -> Dict[str, Any]:
    """对单笔 Top 20 入选信号核算短线 T+3 扣费硬止损净收益（严格遵循 T+1 与一字涨停跳过）。"""
    if not future_bars:
        return {"status": "pending_future_bars"}

    eff_slip = float(risk_cfg.slippage_pct)
    buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
    if entry_mode == "next_open":
        b1 = future_bars[0]
        if is_one_word_limit_up(
            t0_close=t0_close,
            t1_open=b1["open"],
            t1_high=b1["high"],
            t1_low=b1["low"],
            t1_close=b1["close"],
        ):
            return {"status": "untradable_limit_up", "entry_date": str(b1["dt"])}
        raw_entry = float(b1["open"])
        if open_gap_range_pct is not None and t0_close > 0.0:
            gap_pct = (raw_entry - float(t0_close)) / float(t0_close) * 100.0
            if gap_pct < open_gap_range_pct[0] or gap_pct > open_gap_range_pct[1]:
                return {"status": "skipped_open_gap", "entry_date": str(b1["dt"]), "open_gap_pct": round(gap_pct, 2)}
        entry_date = str(b1["dt"])
        entry_price = apply_execution_slippage(raw_entry, "buy", eff_slip, limit_up_price=buy_limit_up)
    else:
        entry_date = as_of_date
        entry_price = apply_execution_slippage(float(t0_close), "buy", eff_slip, limit_up_price=buy_limit_up)

    pos = calculate_single_stock_position(entry_price, risk_cfg)
    if pos.shares <= 0:
        return {"status": "untradable_price"}

    # 短线 T+3 需至少 3 个后续交易日方可完整核算到期退出，不足则标记等待后续行情
    if len(future_bars) < 3:
        return {"status": "pending_future_bars", "entry_date": entry_date, "entry_price": round(entry_price, 4)}

    sim = _simulate_short_term_exit(
        future_bars=future_bars,
        t0_close=t0_close,
        entry_price=entry_price,
        horizon_days=3,
        entry_mode=entry_mode,
        risk_cfg=risk_cfg,
        roundtrip_breakeven_pct=pos.roundtrip_breakeven_pct,
    )
    if sim.get("status") != "ok":
        return {"status": "pending_future_bars"}

    exit_date = str(sim["exit_date"])
    exit_price = float(sim["exit_price"])
    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=risk_cfg,
        shares=pos.shares,
    )
    net_ret_pct = round(float(trade_res["net_return_pct"]) * 100.0, 3)

    excess_pct = None
    b_in = bench_index.get(entry_date)
    b_out = bench_index.get(exit_date)
    if b_in and b_out:
        b_in_px = float(b_in["open"] if entry_mode == "next_open" else b_in["close"])
        b_out_px = float(b_out["close"])
        if b_in_px > 0:
            excess_pct = round(net_ret_pct - (b_out_px / b_in_px - 1.0) * 100.0, 3)

    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "exit_reason": sim.get("exit_reason", ""),
        "planned_shares": pos.shares,
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "stock_return_pct": net_ret_pct,
        "excess_return_pct": excess_pct,
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "phase2_activated": False,
    }


def evaluate_funnel_top20(
    *,
    settings: AppSettings | None = None,
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    entry_mode: str = "next_open",
    window_days: int = 20,
    calm_gap_only: bool = False,
    short_window: int = 10,
    long_window: int = 20,
) -> Dict[str, Any]:
    """
    主线 Top 20 频次分层扣费自证回测：
    - 严格零未来函数计算每笔历史信号评估日当天的近 10 日入选次数（1次 / 2~4次 / ≥5次）；
    - 并行对比短线 T+3（-5%硬止损 + 3日时间止损）与 Hybrid 混合两段式（浮盈≥15%切MA10主升格局）；
    - 按「10日入选频次 / 排名段 / MA5乖离率」三维分组输出胜率、扣费均收益、超额与≥15%大肉捕获率；
    - 输出近 20 日高频牛股轨迹榜（recurring_leaders），第一时间识别华胜天成/九阳股份式主升龙头。
    """
    if entry_mode not in VALID_ENTRY_MODES:
        raise ValueError(f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}")

    cfg = settings or get_settings()
    repo = repository or RecommendationRepository(cfg.sqlite_path)
    pstore = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = benchmark_store or BenchmarkStore.from_settings(cfg)
    risk_cfg: SmallCapRiskConfig = cfg.small_cap_risk

    all_dates_desc = repo.list_funnel_top20_dates()
    if not all_dates_desc:
        return {
            "status": "empty",
            "stored_dates_count": 0,
            "evaluated_dates_count": 0,
            "entry_mode": entry_mode,
            "calm_gap_only": bool(calm_gap_only),
            "short_window": int(short_window),
            "long_window": int(long_window),
            "overall": {"t3": _aggregate_trade_bucket([]), "hybrid": _aggregate_trade_bucket([])},
            "by_freq_tier": [],
            "by_rank_bucket": [],
            "by_bias_bucket": [],
            "recurring_leaders": [],
            "message": "尚未归档主线 Top 20 历史数据，请先点击「零前视回补近20日 Top 20」。",
        }

    # 为严格零前视计算每笔入选时的近 10 日频次，拉取多留 short_window 天的历史记录
    eval_dates_desc = all_dates_desc[: max(1, int(window_days))]
    eval_dates_set = set(eval_dates_desc)
    fetch_dates_desc = all_dates_desc[: max(1, int(window_days)) + int(short_window) + 5]
    min_fetch_dt = fetch_dates_desc[-1]
    max_fetch_dt = fetch_dates_desc[0]

    hist_rows = repo.list_funnel_top20_history(start_date=min_fetch_dt, end_date=max_fetch_dt)
    all_dates_asc = sorted({str(r["as_of_date"]) for r in hist_rows})
    date_to_idx = {d: i for i, d in enumerate(all_dates_asc)}

    # 预先按 symbol 索引出现过的日期下标（零前视查截至当日近 10/20 日频次）
    sym_date_idxs: Dict[str, List[int]] = {}
    for r in hist_rows:
        sym_date_idxs.setdefault(str(r["symbol"]), []).append(date_to_idx[str(r["as_of_date"])])

    eval_rows = [r for r in hist_rows if str(r["as_of_date"]) in eval_dates_set]
    symbols = sorted({str(r["symbol"]) for r in eval_rows})

    # 单次 DuckDB 批量查询全部涉及标的日 K 线
    bars_df = pstore.query_daily_bars(symbols=symbols, include_turnover_rate=False) if symbols else pd.DataFrame()
    bars_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    if not bars_df.empty:
        for sym, grp in bars_df.groupby("symbol", sort=False):
            g = grp.sort_values("dt")
            bars_by_sym[str(sym)] = [
                {
                    "dt": pd.Timestamp(row.dt).strftime("%Y-%m-%d"),
                    "open": float(row.open),
                    "high": float(row.high),
                    "low": float(row.low),
                    "close": float(row.close),
                }
                for row in g.itertuples(index=False)
            ]

    # 沪深 300 基准行情索引
    bench_df = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
    bench_index = _build_bar_index(bench_df)

    gap_range: Tuple[float, float] | None = (-1.5, 2.0) if calm_gap_only else None
    t3_results: List[Dict[str, Any]] = []
    hybrid_results: List[Dict[str, Any]] = []

    # 顺手记录每只股首次在近 20 日上榜的 Hybrid 追踪结果（供高频牛股榜展示）
    first_hybrid_by_sym: Dict[str, Dict[str, Any]] = {}

    for r in eval_rows:
        sym = str(r["symbol"])
        dt = str(r["as_of_date"])
        d_idx = date_to_idx[dt]
        short_lo = max(0, d_idx - int(short_window) + 1)
        appear_10d = sum(1 for x in sym_date_idxs.get(sym, []) if short_lo <= x <= d_idx)

        freq_tier = _classify_freq_tier(appear_10d)
        rank_bucket = _classify_rank_bucket(int(r["rank"]))
        bias_bucket = _classify_bias_bucket(r.get("bias_ma5_pct"))

        sym_bars = bars_by_sym.get(sym, [])
        t0_pos = next((i for i, b in enumerate(sym_bars) if b["dt"] == dt), None)
        if t0_pos is None:
            t3_rec: Dict[str, Any] = {"status": "pending_future_bars"}
            hyb_rec: Dict[str, Any] = {"status": "pending_future_bars"}
        else:
            prior_bars = sym_bars[: t0_pos + 1]
            future_bars = sym_bars[t0_pos + 1 :]
            t0_close = float(r.get("close_price") or sym_bars[t0_pos]["close"])

            t3_rec = _evaluate_single_t3(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_mode=entry_mode,
                risk_cfg=risk_cfg,
                open_gap_range_pct=gap_range,
                bench_index=bench_index,
                as_of_date=dt,
            )
            hyb_raw = simulate_trend_ride_exit(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                entry_mode=entry_mode,
                risk_cfg=risk_cfg,
                open_gap_range_pct=gap_range,
            )
            hyb_rec = dict(hyb_raw)
            if hyb_rec.get("status") == "evaluated":
                en_dt = str(hyb_rec.get("entry_date") or "")
                ex_dt = str(hyb_rec.get("exit_date") or "")
                b_in = bench_index.get(en_dt)
                b_out = bench_index.get(ex_dt)
                excess_pct = None
                if b_in and b_out:
                    b_in_px = float(b_in["open"] if entry_mode == "next_open" else b_in["close"])
                    b_out_px = float(b_out["close"])
                    if b_in_px > 0:
                        excess_pct = round(
                            float(hyb_rec["stock_return_pct"]) - (b_out_px / b_in_px - 1.0) * 100.0,
                            3,
                        )
                hyb_rec["excess_return_pct"] = excess_pct

        meta = {
            "symbol": sym,
            "stock_name": r.get("stock_name") or sym,
            "as_of_date": dt,
            "rank": int(r["rank"]),
            "appear_10d": appear_10d,
            "freq_tier": freq_tier,
            "rank_bucket": rank_bucket,
            "bias_bucket": bias_bucket,
        }
        t3_full = {**meta, **t3_rec}
        hyb_full = {**meta, **hyb_rec}
        t3_results.append(t3_full)
        hybrid_results.append(hyb_full)

        if sym not in first_hybrid_by_sym and hyb_full.get("status") == "evaluated":
            first_hybrid_by_sym[sym] = hyb_full

    def _build_group_rows(
        order: Sequence[str],
        labels: Dict[str, str],
        key_name: str,
    ) -> List[Dict[str, Any]]:
        rows_out: List[Dict[str, Any]] = []
        for k in order:
            t3_sub = [x for x in t3_results if x.get(key_name) == k]
            hyb_sub = [x for x in hybrid_results if x.get(key_name) == k]
            rows_out.append(
                {
                    "group_key": k,
                    "group_label": labels.get(k, k),
                    "t3": _aggregate_trade_bucket(t3_sub),
                    "hybrid": _aggregate_trade_bucket(hyb_sub),
                }
            )
        return rows_out

    # 构造近 20 日高频龙头追踪榜（识别华胜天成/九阳股份式跨周主升真龙）
    latest_dt = eval_dates_desc[0]
    latest_short_set = set(eval_dates_desc[: int(short_window)])
    by_sym_rows: Dict[str, List[Dict[str, Any]]] = {}
    for r in eval_rows:
        by_sym_rows.setdefault(str(r["symbol"]), []).append(r)

    recurring_leaders: List[Dict[str, Any]] = []
    for sym, srows in by_sym_rows.items():
        srows_sorted = sorted(srows, key=lambda x: str(x["as_of_date"]))
        appear_20d = len(srows_sorted)
        if appear_20d < 2:
            continue
        appear_10d = sum(1 for x in srows_sorted if str(x["as_of_date"]) in latest_short_set)
        first_r = srows_sorted[0]
        last_r = srows_sorted[-1]
        sym_bars = bars_by_sym.get(sym, [])
        latest_market_close = float(sym_bars[-1]["close"]) if sym_bars else float(last_r.get("close_price") or 0.0)
        first_close = float(first_r.get("close_price") or 0.0)
        gain_since_first = (
            round((latest_market_close / first_close - 1.0) * 100.0, 2)
            if first_close > 0 and latest_market_close > 0
            else None
        )
        # 计算首登至最新交易日期间的最高涨幅
        first_idx = next((i for i, b in enumerate(sym_bars) if b["dt"] >= str(first_r["as_of_date"])), None)
        max_gain_since_first = None
        if first_idx is not None and first_close > 0:
            peak_h = max(float(b["high"]) for b in sym_bars[first_idx:])
            max_gain_since_first = round((peak_h / first_close - 1.0) * 100.0, 2)

        first_hyb = first_hybrid_by_sym.get(sym)
        trail = [
            {
                "date": str(x["as_of_date"]),
                "rank": int(x["rank"]),
                "close": round(float(x.get("close_price") or 0.0), 2),
            }
            for x in srows_sorted
        ]
        recurring_leaders.append(
            {
                "symbol": sym,
                "name": str(last_r.get("stock_name") or sym),
                "main_concept": str(last_r.get("main_concept") or "非主线"),
                "appear_10d": appear_10d,
                "appear_20d": appear_20d,
                "in_latest_top20": str(last_r["as_of_date"]) == latest_dt,
                "first_date": str(first_r["as_of_date"]),
                "first_rank": int(first_r["rank"]),
                "first_close": round(first_close, 2),
                "latest_date": str(last_r["as_of_date"]),
                "latest_rank": int(last_r["rank"]),
                "latest_close": round(latest_market_close, 2),
                "latest_bias_ma5_pct": last_r.get("bias_ma5_pct"),
                "gain_since_first_pct": gain_since_first,
                "max_gain_since_first_pct": max_gain_since_first,
                "first_hybrid_return_pct": first_hyb.get("stock_return_pct") if first_hyb else None,
                "first_hybrid_exit_reason": first_hyb.get("exit_reason") if first_hyb else None,
                "trail": trail,
            }
        )

    recurring_leaders.sort(
        key=lambda x: (
            int(x["appear_10d"]),
            int(x["appear_20d"]),
            float(x["max_gain_since_first_pct"] if x["max_gain_since_first_pct"] is not None else -999.0),
        ),
        reverse=True,
    )

    return {
        "status": "ok",
        "entry_mode": entry_mode,
        "calm_gap_only": bool(calm_gap_only),
        "short_window": int(short_window),
        "long_window": int(long_window),
        "benchmark_symbol": DEFAULT_BENCHMARK_SYMBOL,
        "stored_dates_count": len(all_dates_desc),
        "evaluated_dates_count": len(eval_dates_desc),
        "date_range": [eval_dates_desc[-1], eval_dates_desc[0]],
        "total_signals": len(eval_rows),
        "overall": {
            "t3": _aggregate_trade_bucket(t3_results),
            "hybrid": _aggregate_trade_bucket(hybrid_results),
        },
        "by_freq_tier": _build_group_rows(FREQ_TIER_ORDER, FREQ_TIER_LABELS, "freq_tier"),
        "by_rank_bucket": _build_group_rows(RANK_BUCKET_ORDER, RANK_BUCKET_LABELS, "rank_bucket"),
        "by_bias_bucket": _build_group_rows(BIAS_BUCKET_ORDER, BIAS_BUCKET_LABELS, "bias_bucket"),
        "recurring_leaders": recurring_leaders[:20],
    }
