"""领涨主线 Top 15 × 概念内 Top 10 扣费追踪回测引擎（按排名段/V2达标/跨主线共振/概念持续性四维自证）。"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.data.storage import ParquetDuckDBStore

from .benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from .evaluator import VALID_ENTRY_MODES, _build_bar_index, simulate_trend_ride_exit
from .repository import RecommendationRepository
from .top20_evaluator import _aggregate_trade_bucket, _evaluate_single_t3

# 四维分组顺序与中文标签
CONCEPT_RANK_BUCKET_ORDER = ("top1_3", "top4_6", "top7_10")
CONCEPT_RANK_BUCKET_LABELS = {
    "top1_3": "#1~3（主线前排龙头）",
    "top4_6": "#4~6（主线中坚）",
    "top7_10": "#7~10（主线补涨）",
}

V2_QUAL_BUCKET_ORDER = ("v2_pass", "v2_non_pass")
V2_QUAL_BUCKET_LABELS = {
    "v2_pass": "✅ V2 低吸达标主线股",
    "v2_non_pass": "⚠️ 非 V2 主线活跃股",
}

CROSS_RESONANCE_BUCKET_ORDER = ("single", "double", "triple_plus")
CROSS_RESONANCE_BUCKET_LABELS = {
    "single": "单主线命中（1 条）",
    "double": "双主线共振（2 条）",
    "triple_plus": "多主线超级核心（≥3 条）",
}

CONCEPT_PERSIST_BUCKET_ORDER = ("new_concept", "active_concept", "dominant_concept")
CONCEPT_PERSIST_BUCKET_LABELS = {
    "new_concept": "新晋主线（10日1次）",
    "active_concept": "持续主线（10日2~4次）",
    "dominant_concept": "霸榜老主线（10日≥5次）",
}


def _classify_concept_rank(rank_in_concept: int) -> str:
    if rank_in_concept <= 3:
        return "top1_3"
    if rank_in_concept <= 6:
        return "top4_6"
    return "top7_10"


def _classify_cross_resonance(cross_cnt: int) -> str:
    if cross_cnt >= 3:
        return "triple_plus"
    if cross_cnt == 2:
        return "double"
    return "single"


def _classify_concept_persist(appear_10d: int) -> str:
    if appear_10d >= 5:
        return "dominant_concept"
    if appear_10d >= 2:
        return "active_concept"
    return "new_concept"


def evaluate_mainline_top10(
    *,
    settings: AppSettings | None = None,
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    entry_mode: str = "next_open",
    lookback_days: int = 60,
    calm_gap_only: bool = False,
    short_window: int = 10,
) -> Dict[str, Any]:
    """
    基于 SQLite 中每日真实归档的 `hot_concept_daily_history` 与 `hot_concept_top10_history`，
    执行 2 万元主板单票满仓真实扣费回测（并行对比固定 T+3(-5%) 主轨与 Hybrid V2 次轨）：
    - 严禁历史前视回补，仅对已真实归档交易日做无偏追踪；
    - 同日同一股票跨多条主线时按 (as_of_date, symbol) 去重为 1 笔信号（取最优概念内排名与最高主线分），
      避免重复计票污染胜率与均收益；
    - 按「概念内排名段 / V2 低吸达标 / 跨主线共振数 / 概念 10 日持续性」四维分组输出自证指标。
    """
    if entry_mode not in VALID_ENTRY_MODES:
        raise ValueError(f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}")

    cfg = settings or get_settings()
    repo = repository or RecommendationRepository(cfg.sqlite_path)
    pstore = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = benchmark_store or BenchmarkStore.from_settings(cfg)
    risk_cfg: SmallCapRiskConfig = cfg.small_cap_risk

    all_dates_desc = repo.list_hot_concept_dates()
    if not all_dates_desc:
        return {
            "status": "empty",
            "entry_mode": entry_mode,
            "calm_gap_only": bool(calm_gap_only),
            "stored_dates_count": 0,
            "evaluated_dates_count": 0,
            "date_range": [],
            "raw_rows_count": 0,
            "dedup_signals_count": 0,
            "overall": {"t3": _aggregate_trade_bucket([]), "hybrid": _aggregate_trade_bucket([])},
            "by_concept_rank": [],
            "by_v2_qualified": [],
            "by_cross_resonance": [],
            "by_concept_persistence": [],
            "top_concepts_summary": [],
            "message": "尚未归档领涨主线 Top 15 × 概念 Top 10 历史快照，请先在首页点击「刷新主线 Top 15×10」或执行盘后跑批。",
        }

    eval_dates_desc = all_dates_desc[: max(1, int(lookback_days))]
    eval_dates_set = set(eval_dates_desc)
    fetch_dates_desc = all_dates_desc[: max(1, int(lookback_days)) + int(short_window) + 5]
    min_fetch_dt = fetch_dates_desc[-1]
    max_fetch_dt = fetch_dates_desc[0]

    concept_hist_rows = repo.list_hot_concept_daily_history(start_date=min_fetch_dt, end_date=max_fetch_dt)
    stock_hist_rows = repo.list_hot_concept_top10_history(start_date=min_fetch_dt, end_date=max_fetch_dt)

    # 零未来函数索引：记录每个概念出现过的归档交易日下标
    all_dates_asc = sorted({str(r["as_of_date"]) for r in concept_hist_rows})
    date_to_idx = {d: i for i, d in enumerate(all_dates_asc)}
    concept_date_idxs: Dict[str, List[int]] = {}
    for r in concept_hist_rows:
        concept_date_idxs.setdefault(str(r["concept_name"]), []).append(date_to_idx[str(r["as_of_date"])])

    eval_raw_rows = [r for r in stock_hist_rows if str(r["as_of_date"]) in eval_dates_set]
    if not eval_raw_rows:
        return {
            "status": "empty",
            "entry_mode": entry_mode,
            "calm_gap_only": bool(calm_gap_only),
            "stored_dates_count": len(all_dates_desc),
            "evaluated_dates_count": len(eval_dates_desc),
            "date_range": [eval_dates_desc[-1], eval_dates_desc[0]],
            "raw_rows_count": 0,
            "dedup_signals_count": 0,
            "overall": {"t3": _aggregate_trade_bucket([]), "hybrid": _aggregate_trade_bucket([])},
            "by_concept_rank": [],
            "by_v2_qualified": [],
            "by_cross_resonance": [],
            "by_concept_persistence": [],
            "top_concepts_summary": [],
            "message": "已归档主线日期暂无有效概念 Top 10 个股记录。",
        }

    # 按 (as_of_date, symbol) 去重，避免跨多概念龙头在同一天被重复计票
    dedup_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in eval_raw_rows:
        dt = str(r["as_of_date"])
        sym = str(r["symbol"])
        d_idx = date_to_idx.get(dt, 0)
        short_lo = max(0, d_idx - int(short_window) + 1)
        cname = str(r["concept_name"])
        c_appear_10d = sum(1 for x in concept_date_idxs.get(cname, []) if short_lo <= x <= d_idx)

        key = (dt, sym)
        prev = dedup_by_key.get(key)
        rk_in = int(r.get("rank_in_concept") or 99)
        m_score = float(r.get("mainline_score") or 0.0)
        if prev is None:
            dedup_by_key[key] = {
                "as_of_date": dt,
                "symbol": sym,
                "stock_name": str(r.get("stock_name") or sym),
                "close_price": float(r.get("close_price") or 0.0),
                "best_rank_in_concept": rk_in,
                "best_mainline_score": m_score,
                "v2_qualified": bool(r.get("v2_qualified", False)),
                "cross_concept_count": max(1, int(r.get("cross_concept_count") or 1)),
                "max_concept_appear_10d": max(1, c_appear_10d),
                "primary_concept": cname,
                "concepts": [cname],
            }
        else:
            prev["best_rank_in_concept"] = min(prev["best_rank_in_concept"], rk_in)
            prev["max_concept_appear_10d"] = max(prev["max_concept_appear_10d"], max(1, c_appear_10d))
            prev["cross_concept_count"] = max(
                prev["cross_concept_count"],
                max(1, int(r.get("cross_concept_count") or 1)),
            )
            if cname not in prev["concepts"]:
                prev["concepts"].append(cname)
                prev["cross_concept_count"] = max(prev["cross_concept_count"], len(prev["concepts"]))
            if m_score > prev["best_mainline_score"]:
                prev["best_mainline_score"] = m_score
                prev["primary_concept"] = cname

    dedup_signals = sorted(
        dedup_by_key.values(),
        key=lambda x: (x["as_of_date"], -x["cross_concept_count"], -x["best_mainline_score"]),
    )

    symbols = sorted({x["symbol"] for x in dedup_signals})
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

    bench_df = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
    bench_index = _build_bar_index(bench_df)
    gap_range: Tuple[float, float] | None = (-1.5, 2.0) if calm_gap_only else None

    t3_results: List[Dict[str, Any]] = []
    hybrid_results: List[Dict[str, Any]] = []

    for sig in dedup_signals:
        sym = sig["symbol"]
        dt = sig["as_of_date"]
        sym_bars = bars_by_sym.get(sym, [])
        t0_pos = next((i for i, b in enumerate(sym_bars) if b["dt"] == dt), None)
        if t0_pos is None:
            t3_rec: Dict[str, Any] = {"status": "pending_future_bars"}
            hyb_rec: Dict[str, Any] = {"status": "pending_future_bars"}
        else:
            prior_bars = sym_bars[: t0_pos + 1]
            future_bars = sym_bars[t0_pos + 1 :]
            t0_close = float(sig.get("close_price") or sym_bars[t0_pos]["close"])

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
            "stock_name": sig["stock_name"],
            "as_of_date": dt,
            "primary_concept": sig["primary_concept"],
            "concept_rank_bucket": _classify_concept_rank(sig["best_rank_in_concept"]),
            "v2_bucket": "v2_pass" if sig["v2_qualified"] else "v2_non_pass",
            "cross_bucket": _classify_cross_resonance(sig["cross_concept_count"]),
            "persist_bucket": _classify_concept_persist(sig["max_concept_appear_10d"]),
        }
        t3_results.append({**meta, **t3_rec})
        hybrid_results.append({**meta, **hyb_rec})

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

    # 汇总评估期内出现最频繁的前 10 个领涨主线概念及其样本表现
    by_concept_t3: Dict[str, List[Dict[str, Any]]] = {}
    for rec in t3_results:
        by_concept_t3.setdefault(str(rec["primary_concept"]), []).append(rec)
    concept_days_cnt: Dict[str, int] = {}
    for r in concept_hist_rows:
        if str(r["as_of_date"]) in eval_dates_set:
            cn = str(r["concept_name"])
            concept_days_cnt[cn] = concept_days_cnt.get(cn, 0) + 1
    top_concepts_summary = []
    for cname, days_cnt in sorted(concept_days_cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        sub_t3 = by_concept_t3.get(cname, [])
        agg_t3 = _aggregate_trade_bucket(sub_t3)
        top_concepts_summary.append(
            {
                "concept_name": cname,
                "appear_days": days_cnt,
                "signal_count": agg_t3["total_signals"],
                "evaluated_count": agg_t3["evaluated_count"],
                "t3_win_rate_pct": agg_t3["win_rate_pct"],
                "t3_avg_return_pct": agg_t3["avg_return_pct"],
            }
        )

    overall_t3 = _aggregate_trade_bucket(t3_results)
    overall_hyb = _aggregate_trade_bucket(hybrid_results)
    pending_msg = ""
    if overall_t3["evaluated_count"] == 0 and overall_hyb["evaluated_count"] == 0:
        pending_msg = (
            f"已真实归档 {len(all_dates_desc)} 个交易日（{len(dedup_signals)} 条去重主线信号），"
            "待后续交易日收盘（T+1 ~ T+3）行情同步后自动结算胜率与扣费收益。"
        )

    return {
        "status": "ok",
        "entry_mode": entry_mode,
        "calm_gap_only": bool(calm_gap_only),
        "short_window": int(short_window),
        "benchmark_symbol": DEFAULT_BENCHMARK_SYMBOL,
        "stored_dates_count": len(all_dates_desc),
        "evaluated_dates_count": len(eval_dates_desc),
        "date_range": [eval_dates_desc[-1], eval_dates_desc[0]],
        "raw_rows_count": len(eval_raw_rows),
        "dedup_signals_count": len(dedup_signals),
        "overall": {
            "t3": overall_t3,
            "hybrid": overall_hyb,
        },
        "by_concept_rank": _build_group_rows(CONCEPT_RANK_BUCKET_ORDER, CONCEPT_RANK_BUCKET_LABELS, "concept_rank_bucket"),
        "by_v2_qualified": _build_group_rows(V2_QUAL_BUCKET_ORDER, V2_QUAL_BUCKET_LABELS, "v2_bucket"),
        "by_cross_resonance": _build_group_rows(CROSS_RESONANCE_BUCKET_ORDER, CROSS_RESONANCE_BUCKET_LABELS, "cross_bucket"),
        "by_concept_persistence": _build_group_rows(CONCEPT_PERSIST_BUCKET_ORDER, CONCEPT_PERSIST_BUCKET_LABELS, "persist_bucket"),
        "top_concepts_summary": top_concepts_summary,
        "message": pending_msg,
    }
