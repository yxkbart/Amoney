"""独立反量化打板策略 2 万元单槽位 Walk-Forward 回测引擎（纯离线零未来函数）。

核心能力：
1. 基于本地全主板前复权 Parquet 日线，按 dt <= T 严格零前视识别历史每日收盘涨停股、
   连续板数与多维度基础因子，并对每日涨停池按截断历史执行 czsc==1.0.2 缠论顶背驰/中枢
   及 210 日归一化 CYQ 核算；
2. 真实打板撮合器（支持 E1 确认挂板买入 / E2 竞价直接买入，强制剔除一字涨停、
   默认保守剔除开盘即涨停排不进、校验盘中是否摸板、支持专属竞价冷静区过滤）；
3. 专业打板退出轨（支持 X1 炸板次日开盘无条件止损 + 连板锁仓持有 + 首次断板兑现 +
   一字跌停顺延 + 窗口末盯市结算；以及 X2 固定 T+3 -5% 硬止损对照）；
4. 双层输出：剥离路径依赖的全信号横截面概率统计 + MAX_HOLDINGS=1 单槽位互斥复利
   净值曲线（含 Top 1 踏空不顺延铁律与 09:25 确定踏空早盘顺延消融对照）、
   Monte Carlo 分布检验与 3×4 参数邻域高原测试。
"""

from __future__ import annotations

import bisect
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.evaluator import (
    _apply_sell_slippage,
    _find_next_tradable_sell_open_with_prev,
    _resolve_delayed_or_close_sell,
    is_one_word_limit_down,
    is_one_word_limit_up,
)
from src.backtest.position_sizer import (
    apply_execution_slippage,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from src.backtest.strategy_v2 import (
    MarketGateV2Config,
    _build_symbol_bar_index,
    evaluate_regime_with_slope,
    evaluate_v2_market_gate,
)
from src.backtest.walk_forward import (
    _assert_trade_invariants,
    _collect_benchmark_coverage,
    _compute_benchmark_window_return,
    _is_open_price_exit_reason,
    _settle_limit_down_at_window_end,
    build_daily_mtm_curve,
    compute_equal_weight_market_series,
    load_complete_trading_dates,
    load_offline_float_shares_map,
    split_walk_forward_windows,
)
from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.funnel import _load_latest_cached_stock_names
from src.data.storage import ParquetDuckDBStore
from src.data.universe import classify_stock_board, is_st_or_delisting_name
from src.factors.cyq import calc_cyq_distribution

LIMIT_UP_CACHE_SCHEMA_VERSION = "wf_limit_up_daily_iter3"

# 跳过状态分类：用于识别在 09:25 集合竞价阶段即可确定踏空（非盘中未摸板类）的合规早盘顺延对照
_AUCTION_STAGE_SKIP_STATUSES = frozenset(
    {
        "untradable_limit_up",
        "untradable_open_limit",
        "untradable_suspended",
        "skipped_open_gap",
        "unaffordable_capital",
        "skipped_low_utilization",
    }
)


@dataclass(frozen=True)
class LimitUpEntrySpec:
    """打板回测入场撮合规格配置。"""

    entry_mode: str = "confirm_limit_up"  # confirm_limit_up (E1 扫板打确认) | next_open (E2 竞价直接买)
    allow_open_limit_buy: bool = False  # False=保守口径，开盘>=+9.5%视作排队买不进
    open_gap_m1: Tuple[float, float] = (1.0, 6.0)
    open_gap_m2: Tuple[float, float] = (-1.0, 6.0)
    open_gap_m3: Tuple[float, float] = (0.0, 6.0)
    open_gap_m4: Tuple[float, float] = (1.0, 6.0)
    open_gap_m5: Tuple[float, float] = (1.0, 6.0)
    open_gap_strong: Tuple[float, float] = (0.0, 8.5)
    open_gap_default: Tuple[float, float] | None = (-10.5, 9.49)


@dataclass(frozen=True)
class LimitUpExitSpec:
    """打板回测退出规则配置。"""

    exit_mode: str = "break_board"  # break_board (X1) | fixed_t3 (X2) | x3_momentum (X3 走弱早撤+断板强承接切入动量波段)
    break_board_price_mode: str = "close"  # close (断板当日收盘价卖出) | mid (开+收均值)
    hard_stop_loss_pct: float = -0.05
    time_stop_days: int = 3
    max_hold_days: int = 30
    x3_weak_open_pct: float = -0.025
    x3_trail_activate_pct: float = 0.10
    x3_trail_dd_pct: float = 0.045


@dataclass(frozen=True)
class LimitUpStrategySpec:
    """单组打板消融实验的完整策略规格。"""

    spec_id: str
    label: str
    filter_mode: str = "trap_full"  # raw_all | trap_basic | trap_full | m1_only | m2_proxy | m3_only | m4_only | m5_only | gold_union | gold_v2 | burst_relay
    market_gate_mode: str = "red_only"  # none | red_only | green_only | non_weak_or_hot
    entry_spec: LimitUpEntrySpec = field(default_factory=LimitUpEntrySpec)
    exit_spec: LimitUpExitSpec = field(default_factory=LimitUpExitSpec)
    rank_rule: str = "radar_score"  # radar_score | v2_tech_score | board_height | util_first | short_burst_leader
    min_utilization_pct: float = 0.0
    max_turnover_pct: float | None = None  # 可选全板真实换手率硬上限（如 V2 消融设 18.0）
    allow_fallback_on_skip: bool = False
    skip_strong_index_day: bool = True  # 是否延续旧版雷区3（上证 > +0.5% 整日跳过）；短线主攻轨设为 False
    amp_range_m1: Tuple[float, float] = (2.0, 7.0)
    vr_range_m1: Tuple[float, float] = (1.2, 3.5)


def _compute_sh_ret_by_date(bstore: BenchmarkStore) -> Dict[str, float]:
    """加载上证指数（000001.SH）每日收盘涨跌幅（%），用于判定雷区 3（大盘高潮日 > +0.5%）。"""
    sh_df = bstore.load_bars("000001.SH")
    if sh_df is None or sh_df.empty:
        return {}
    work = sh_df.sort_values("dt").copy()
    work["prev_close"] = work["close"].shift(1)
    work["ret_pct"] = (work["close"] - work["prev_close"]) / work["prev_close"].clip(lower=1e-9) * 100.0
    work["dt_str"] = pd.to_datetime(work["dt"]).dt.strftime("%Y-%m-%d")
    out: Dict[str, float] = {}
    for row in work.itertuples(index=False):
        if pd.notna(row.ret_pct):
            out[str(row.dt_str)] = round(float(row.ret_pct), 4)
    return out


def _normalize_turnover_pct_series(raw_turn: np.ndarray, vols: np.ndarray, float_shares: float | None) -> np.ndarray:
    """统一将个股换手率序列归一化为百分数口径（与 limit_up.py 保持完全一致）。"""
    arr = np.where(np.isfinite(raw_turn) & (raw_turn > 0.0), raw_turn, 0.0).astype(np.float64)
    pos = arr[arr > 0.0]
    if pos.size > 0 and float(np.max(pos)) <= 1.5 and float(np.median(pos)) <= 1.0:
        arr = arr * 100.0
    if float_shares is not None and float_shares > 0.0:
        calc = vols / float(float_shares) * 100.0
        arr = np.where(arr > 0.0, arr, calc)
    return np.clip(arr, 0.0, 100.0)


def build_daily_limit_up_panel(
    bars_df: pd.DataFrame,
    float_shares_map: Mapping[str, float],
    stock_names: Mapping[str, str],
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    向量化计算全主板日线涨停面板（严格仅依赖 dt <= T，零未来函数）：
    - 判定收盘涨停（pct_chg >= 9.75% 且 <= 11.5%，close >= high * 0.9985，排除上市不足 20 日新股与 <1 元股）；
    - 递推连板高度 board_cnt、日内振幅 amp_pct、量比 vr_1、成交额（亿元）turn_yi 与归一化换手率；
    - 返回 (全部涨停股记录表, 按 symbol 索引的升序历史 DataFrame 字典)。
    """
    syms_mb = [
        str(s)
        for s in bars_df["symbol"].unique()
        if classify_stock_board(str(s)) in ("sh_main", "sz_main")
        and not is_st_or_delisting_name(str(stock_names.get(str(s), "")))
    ]
    df = bars_df.loc[bars_df["symbol"].isin(syms_mb)].copy()
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["symbol", "dt"], ascending=True).reset_index(drop=True)

    g = df.groupby("symbol", sort=False)
    df["bar_seq"] = g.cumcount() + 1
    df["prev_close"] = g["close"].shift(1)
    df["prev_volume"] = g["volume"].shift(1)
    df["pct_chg_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].clip(lower=1e-9) * 100.0
    df["amp_pct"] = (df["high"] - df["low"]) / df["prev_close"].clip(lower=1e-9) * 100.0
    df["vr_1"] = np.where(df["prev_volume"] > 0.0, df["volume"] / df["prev_volume"].clip(lower=1.0), 1.0)
    # 严格零前视计算 5 日量比 vr_5、20 日均线位置（below_ma20）与涨停前 20 日累计涨幅
    df["vol_ma5_prev"] = g["volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    df["vr_5"] = np.where(
        df["vol_ma5_prev"].notna() & (df["vol_ma5_prev"] > 0.0),
        df["volume"] / df["vol_ma5_prev"].clip(lower=1.0),
        np.nan,
    )
    df["ma20"] = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["below_ma20"] = df["ma20"].notna() & (df["close"] < df["ma20"])
    close_lag21 = g["close"].shift(21)
    df["ret_20d_prev"] = np.where(
        close_lag21.notna() & (close_lag21 > 0.0),
        (df["prev_close"] - close_lag21) / close_lag21.clip(lower=1e-9) * 100.0,
        np.nan,
    )
    df["turn_yi"] = df["amount"] / 1e8
    df["dt_str"] = df["dt"].dt.strftime("%Y-%m-%d")

    # 统一换手率（百分数口径）
    tr_raw = df["turnover_rate"].fillna(0.0).to_numpy(dtype=np.float64) if "turnover_rate" in df.columns else np.zeros(len(df))
    pos_tr = tr_raw[tr_raw > 0.0]
    if pos_tr.size > 0 and float(np.max(pos_tr)) <= 1.5 and float(np.median(pos_tr)) <= 1.0:
        tr_raw = tr_raw * 100.0
    fs_arr = df["symbol"].map(float_shares_map).fillna(0.0).to_numpy(dtype=np.float64)
    vol_arr = df["volume"].to_numpy(dtype=np.float64)
    tr_pct = np.where(tr_raw > 0.0, tr_raw, np.where(fs_arr > 0.0, vol_arr / np.maximum(fs_arr, 1.0) * 100.0, 0.0))
    df["turnover_pct"] = np.clip(tr_pct, 0.0, 100.0)

    # 主板收盘封板判定（兼容前复权比例微小分位偏移，同时严防上市前 5 日无限制新股与异常除权脉冲）
    df["is_limit_up"] = (
        (df["bar_seq"] >= 20)
        & (df["prev_close"] > 0.0)
        & (df["close"] > 1.0)
        & (df["pct_chg_1d"] >= 9.75)
        & (df["pct_chg_1d"] <= 11.5)
        & (df["close"] >= df["high"] * 0.9985)
    )

    # 连板天数向量化统计（遇到非涨停即重置计数）
    reset_grp = (~df["is_limit_up"]).groupby(df["symbol"], sort=False).cumsum()
    df["board_cnt"] = df["is_limit_up"].astype(np.int32).groupby([df["symbol"], reset_grp], sort=False).cumsum()
    # 近 10 日涨停基因次数（零前视滑窗）
    df["lu_cnt_10d"] = (
        df["is_limit_up"]
        .astype(np.int32)
        .groupby(df["symbol"], sort=False)
        .transform(lambda s: s.rolling(10, min_periods=1).sum())
    )

    # 构建按股票分组的完整历史表（供截断计算 czsc 与 CYQ）
    sym_history_map: Dict[str, pd.DataFrame] = {
        str(sym): grp[["symbol", "dt", "open", "high", "low", "close", "volume", "amount", "turnover_pct"]]
        .rename(columns={"turnover_pct": "turnover_rate"})
        .reset_index(drop=True)
        for sym, grp in df.groupby("symbol", sort=False)
    }

    lu_df = df.loc[df["is_limit_up"]].copy().reset_index(drop=True)
    if not lu_df.empty:
        # 严格零前视注入当日主板情绪生态（涨停总家数与最高连板梯队高度）
        lu_df["day_lu_count"] = lu_df.groupby("dt_str")["symbol"].transform("count").astype(np.int32)
        lu_df["day_max_board"] = lu_df.groupby("dt_str")["board_cnt"].transform("max").astype(np.int32)
    else:
        lu_df["day_lu_count"] = pd.Series(dtype=np.int32)
        lu_df["day_max_board"] = pd.Series(dtype=np.int32)
    return lu_df, sym_history_map


def _score_daily_limit_up_candidate(rec: Mapping[str, Any]) -> int:
    """
    基于纯日线可观测字段计算离线雷达参考分（零未来函数）：
    - 基础分 50 + 非一字健康振幅加分 + 温和量比加分 + 实体封板力度 + 中枢上方加分 + CYQ<35% 首板加分；
    - 旨在确保同日择一锁定 Top 1 时不依赖实盘不可复现的盘口字段。
    """
    amp_pct = float(rec.get("amp_pct") or 0.0)
    vr_1 = float(rec.get("vr_1") or 1.0)
    board_cnt = int(rec.get("board_cnt") or 1)
    open_pct = float(rec.get("open_pct") or 0.0)
    czsc_zs_pos = str(rec.get("czsc_zs_pos") or "")
    czsc_top_div = bool(rec.get("czsc_top_div", False))
    cyq_profit_pct = rec.get("cyq_profit_pct")

    score = 50
    if 2.0 <= amp_pct < 7.0:
        score += 18
    elif 7.0 <= amp_pct < 11.0:
        score += 10
    elif amp_pct >= 11.0:
        score += 4

    if 1.2 <= vr_1 <= 3.5:
        score += 12
    elif 0.8 <= vr_1 < 1.2 or 3.5 < vr_1 <= 5.0:
        score += 5

    # 实体强封或高开换手上板加分
    if open_pct >= 2.0:
        score += 6
    if board_cnt >= 2:
        score += min(10, board_cnt * 2)

    if 2.0 <= amp_pct < 7.0 and czsc_zs_pos == "above_zs" and not czsc_top_div:
        score += 6
    if board_cnt == 1 and cyq_profit_pct is not None and float(cyq_profit_pct) < 35.0:
        score += 6
    if czsc_top_div:
        score -= 15
    return int(score)


def _score_v2_tech_limit_up_candidate(rec: Mapping[str, Any]) -> int:
    """
    V2 纯技术去财报化离线排序评分（在旧基线分上叠加低位、健康换手、低位突发量与换手警戒扣分）：
    - 独立字段保存，确保旧消融基线（LU_B0~LU_GOLD）与 V2 新消融组完全可复现对照。
    """
    base_score = _score_daily_limit_up_candidate(rec)
    board_cnt = int(rec.get("board_cnt") or 1)
    turn_pct = rec.get("turnover_pct")
    vr_5 = rec.get("vr_5")
    below_ma20 = bool(rec.get("below_ma20", False))
    ret_20d_prev = rec.get("ret_20d_prev")
    cyq_profit_pct = rec.get("cyq_profit_pct")

    delta = 0
    if board_cnt == 1 and (below_ma20 or (cyq_profit_pct is not None and float(cyq_profit_pct) < 35.0)):
        delta += 10
    if turn_pct is not None:
        tp = float(turn_pct)
        if 3.0 <= tp <= 15.0:
            delta += 8
        elif 18.0 < tp <= 25.0:
            delta -= 10
    if vr_5 is not None:
        v5 = float(vr_5)
        if 2.5 <= v5 <= 5.0 and (ret_20d_prev is not None and float(ret_20d_prev) < 10.0):
            delta += 8
        elif v5 >= 5.0:
            delta -= 4
    return int(base_score + delta)


def _score_short_burst_limit_up_candidate(rec: Mapping[str, Any]) -> int:
    """
    短线「龙头梯队 + 换手接力 + 实体封板」零前视综合排序分：
    - 重点倾斜日内主线身位龙头（相对当日最高板高度 + 连板加速）与温和/分歧健康换手；
    - 识别实体阳封板（拒绝高开冲高回落勉强回封）及突破筹码密集区 / 超跌首波启动。
    """
    board_cnt = int(rec.get("board_cnt") or 1)
    day_max_board = max(1, int(rec.get("day_max_board") or board_cnt))
    lu_cnt_10d = int(rec.get("lu_cnt_10d") or 1)
    amp_pct = float(rec.get("amp_pct") or 0.0)
    turn_pct = float(rec.get("turnover_pct") or 0.0)
    vr_5 = rec.get("vr_5")
    is_yang = bool(rec.get("is_yang_close", False))
    below_ma20 = bool(rec.get("below_ma20", False))
    cyq_pct = rec.get("cyq_profit_pct")
    czsc_top_div = bool(rec.get("czsc_top_div", False))

    score = 50
    if board_cnt >= 2:
        score += min(18, board_cnt * 5)
    if board_cnt == day_max_board and day_max_board >= 2:
        score += 12  # 市场高度龙头或并列高标显著加权
    if lu_cnt_10d >= 2:
        score += min(10, lu_cnt_10d * 3)
    if is_yang:
        score += 8
    if 4.0 <= turn_pct <= 18.0:
        score += 10
    elif 18.0 < turn_pct <= 25.0:
        score += 3
    elif turn_pct > 25.0:
        score -= 10
    if 2.5 <= amp_pct <= 9.5:
        score += 6
    if vr_5 is not None and 1.5 <= float(vr_5) <= 6.0:
        score += 6
    if cyq_pct is not None:
        cp = float(cyq_pct)
        if cp >= 75.0 or (board_cnt == 1 and cp < 35.0):
            score += 6  # 要么全盘突破筹码锁仓，要么超跌低筹首板起爆
    if board_cnt == 1 and below_ma20:
        score += 4
    if czsc_top_div:
        score -= 15
    return int(score)


def build_or_load_limit_up_snapshots(
    settings: AppSettings | None = None,
    warmup_days: int = 60,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    构建或从缓存加载全周期（如 186 个完整交易日）每日主板涨停池与 czsc/CYQ/大盘水位快照。
    严格仅依赖 dt <= T 数据，确保 100% 零未来函数。
    """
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
                meta.get("cache_schema_version") == LIMIT_UP_CACHE_SCHEMA_VERSION
                and int(meta.get("warmup_days") or -1) == int(warmup_days)
                and cached.get("complete_dates") == complete_dates
                and meta.get("benchmark_coverage") == bench_cov
            ):
                return cached
        except Exception:
            pass

    windows = split_walk_forward_windows(complete_dates, warmup_days=warmup_days)
    eval_dates = windows["eval_dates"]
    eval_set = set(eval_dates)
    stock_names = _load_latest_cached_stock_names(cfg.cache_dir)
    float_shares_map = load_offline_float_shares_map(cfg.cache_dir)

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
    sh_ret_by_date = _compute_sh_ret_by_date(bstore)

    lu_df, sym_history_map = build_daily_limit_up_panel(
        all_bars,
        float_shares_map=float_shares_map,
        stock_names=stock_names,
    )
    lu_eval_df = lu_df.loc[lu_df["dt_str"].isin(eval_set)].copy()

    snapshots: Dict[str, Dict[str, Any]] = {
        dt: {
            "as_of_date": dt,
            "sh_ret_pct": sh_ret_by_date.get(dt, 0.0),
            "market_regime": regime_by_date.get(dt, {}),
            "ew_market": ew_by_date.get(dt, {}),
            "candidates": [],
        }
        for dt in eval_dates
    }

    # 按 dt_str 分组并对每日涨停股截断计算 czsc 顶背驰/中枢与 210 日 CYQ
    for dt_str, day_grp in lu_eval_df.groupby("dt_str", sort=True):
        dt_key = str(dt_str)
        as_of_ts = pd.Timestamp(f"{dt_key} 23:59:59")
        cands: List[Dict[str, Any]] = []
        for row in day_grp.itertuples(index=False):
            sym = str(row.symbol)
            hist_df = sym_history_map.get(sym)
            czsc_top_div = False
            czsc_zs_pos = ""
            cyq_profit_pct: float | None = None

            if hist_df is not None and not hist_df.empty:
                sym_cut = hist_df.loc[hist_df["dt"] <= as_of_ts]
                if len(sym_cut) >= 30:
                    try:
                        cz_res = analyze_multi_period(sym_cut, bars_60m_df=None, use_weekly_fallback=True)
                        cz_d = cz_res.daily
                        cz_sec = cz_res.secondary
                        czsc_zs_pos = str(cz_d.zs_position or "")
                        sec_top = bool(cz_sec.top_divergence) if cz_sec else False
                        czsc_top_div = bool(cz_d.top_divergence or sec_top)
                    except Exception:
                        czsc_top_div = False
                        czsc_zs_pos = ""

                    try:
                        cyq_res = calc_cyq_distribution(
                            highs=sym_cut["high"].to_numpy(dtype=np.float64),
                            lows=sym_cut["low"].to_numpy(dtype=np.float64),
                            closes=sym_cut["close"].to_numpy(dtype=np.float64),
                            volumes=sym_cut["volume"].to_numpy(dtype=np.float64),
                            turnover_rates=sym_cut["turnover_rate"].to_numpy(dtype=np.float64),
                            lookback=210,
                        )
                        cyq_profit_pct = round(float(cyq_res.profit_ratio_pct), 1)
                    except Exception:
                        cyq_profit_pct = None

            prev_c = float(row.prev_close)
            open_px = float(row.open)
            high_px = float(row.high)
            low_px = float(row.low)
            close_px = float(row.close)
            amp_pct = round(float(row.amp_pct), 2)
            is_one_word = (abs(open_px - high_px) < 1e-6 and abs(low_px - high_px) < 1e-6) or amp_pct < 0.3
            open_pct = round((open_px - prev_c) / prev_c * 100.0, 2) if prev_c > 0 else 0.0

            vr_5_val = round(float(row.vr_5), 2) if pd.notna(row.vr_5) else None
            ma20_val = round(float(row.ma20), 4) if pd.notna(row.ma20) else None
            below_ma20_val = bool(row.below_ma20) if pd.notna(row.below_ma20) else False
            ret_20d_prev_val = round(float(row.ret_20d_prev), 2) if pd.notna(row.ret_20d_prev) else None

            rec: Dict[str, Any] = {
                "symbol": sym,
                "name": str(stock_names.get(sym) or sym),
                "as_of_date": dt_key,
                "close": round(close_px, 4),
                "open": round(open_px, 4),
                "prev_close": round(prev_c, 4),
                "open_pct": open_pct,
                "pct_chg_1d": round(float(row.pct_chg_1d), 2),
                "amp_pct": amp_pct,
                "vr_1": round(float(row.vr_1), 2),
                "vr_5": vr_5_val,
                "ma20": ma20_val,
                "below_ma20": below_ma20_val,
                "ret_20d_prev": ret_20d_prev_val,
                "turn_yi": round(float(row.turn_yi), 2),
                "turnover_pct": round(float(row.turnover_pct), 2),
                "board_cnt": int(row.board_cnt),
                "lu_cnt_10d": int(getattr(row, "lu_cnt_10d", 1) or 1),
                "day_lu_count": int(getattr(row, "day_lu_count", 1) or 1),
                "day_max_board": int(getattr(row, "day_max_board", row.board_cnt) or row.board_cnt),
                "is_one_word": bool(is_one_word),
                "is_yang_close": bool(close_px > open_px + 1e-6),
                "czsc_top_div": bool(czsc_top_div),
                "czsc_zs_pos": czsc_zs_pos,
                "cyq_profit_pct": cyq_profit_pct,
            }
            rec["offline_score"] = _score_daily_limit_up_candidate(rec)
            rec["v2_tech_score"] = _score_v2_tech_limit_up_candidate(rec)
            rec["burst_leader_score"] = _score_short_burst_limit_up_candidate(rec)
            cands.append(rec)

        cands.sort(key=lambda x: (x["offline_score"], x["board_cnt"], -x["close"]), reverse=True)
        day_max_b = max((int(c["board_cnt"]) for c in cands), default=0)
        snapshots[dt_key]["candidates"] = cands
        snapshots[dt_key]["day_lu_count"] = len(cands)
        snapshots[dt_key]["day_max_board"] = day_max_b

    total_lu_rows = sum(len(v["candidates"]) for v in snapshots.values())
    payload: Dict[str, Any] = {
        "meta": {
            "cache_schema_version": LIMIT_UP_CACHE_SCHEMA_VERSION,
            "warmup_days": int(warmup_days),
            "eval_dates_count": len(eval_dates),
            "eval_range": [eval_dates[0], eval_dates[-1]],
            "is_range": [windows["is_dates"][0], windows["is_dates"][-1]],
            "oos_range": [windows["oos_dates"][0], windows["oos_dates"][-1]],
            "total_limit_up_samples": total_lu_rows,
            "benchmark_coverage": bench_cov,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "complete_dates": complete_dates,
        "windows": windows,
        "ew_by_date": ew_by_date,
        "regime_by_date": regime_by_date,
        "sh_ret_by_date": sh_ret_by_date,
        "snapshots": snapshots,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def filter_and_rank_day_candidates(
    raw_candidates: Sequence[Mapping[str, Any]],
    sh_ret_pct: float,
    spec: LimitUpStrategySpec,
    max_stock_price: float = 155.0,
) -> List[Dict[str, Any]]:
    """
    依据策略规格对单日全主板涨停池执行雷区过滤、黄金模型匹配与确定性排序（零未来函数）。
    为每只入围标的标注 matched_models 与专属 open_gap_range_pct。
    """
    fmode = str(spec.filter_mode or "trap_full").strip().lower()
    entry_cfg = spec.entry_spec
    m1_lo, m1_hi = spec.amp_range_m1
    vr_lo, vr_hi = spec.vr_range_m1

    out: List[Dict[str, Any]] = []
    for raw in raw_candidates:
        c = float(raw.get("close") or 0.0)
        amp_pct = float(raw.get("amp_pct") or 0.0)
        vr_1 = float(raw.get("vr_1") or 1.0)
        vr_5 = raw.get("vr_5")
        turn_yi = float(raw.get("turn_yi") or 0.0)
        turn_pct = float(raw.get("turnover_pct") or 0.0)
        board_cnt = int(raw.get("board_cnt") or 1)
        is_one_word = bool(raw.get("is_one_word", False))
        is_yang = bool(raw.get("is_yang_close", False))
        czsc_top_div = bool(raw.get("czsc_top_div", False))
        cyq_pct = raw.get("cyq_profit_pct")
        below_ma20 = bool(raw.get("below_ma20", False))
        ret_20d_prev = raw.get("ret_20d_prev")

        # 价格硬红线（除 raw_all 外均剔除买不起的高价股）
        if fmode != "raw_all" and c > float(max_stock_price):
            continue

        # 雷区 2/3/4 + 微盘流动性 + 高标爆量 / 可选全板换手天花板
        if fmode != "raw_all":
            if amp_pct < 2.0 or is_one_word:
                continue
            if spec.skip_strong_index_day and float(sh_ret_pct) > 0.5:
                continue
            if turn_yi >= 30.0:
                continue
            if turn_yi < 1.2:
                continue
            if board_cnt >= 4 and turn_pct > 25.0:
                continue
            if fmode in ("m5_only", "gold_v2") and turn_pct > 25.0:
                continue
            if spec.max_turnover_pct is not None and turn_pct > float(spec.max_turnover_pct):
                continue

        # 雷区 6：缠论顶背驰排雷
        if fmode not in ("raw_all", "trap_basic") and czsc_top_div:
            continue

        matched_models: List[str] = []
        gap_range: Tuple[float, float] | None = entry_cfg.open_gap_default

        if fmode in ("raw_all", "trap_basic", "trap_full"):
            matched_models.append(fmode.upper())
            # 对 trap_basic / trap_full 默认只防一致过高开（<=+6%）或全部放行对照
            if fmode in ("trap_basic", "trap_full"):
                gap_range = (-2.0, 6.0)
        else:
            hit_m1 = (m1_lo <= amp_pct < m1_hi) and (vr_lo <= vr_1 <= vr_hi)
            hit_m2_proxy = (amp_pct >= 7.0) and is_yang
            hit_m3 = board_cnt >= 4
            hit_m4 = (board_cnt == 1) and (cyq_pct is not None and float(cyq_pct) < 35.0)
            is_low_pos_m5 = below_ma20 or (ret_20d_prev is not None and float(ret_20d_prev) < 8.0)
            hit_m5 = (
                (board_cnt == 1)
                and (vr_5 is not None and float(vr_5) >= 2.5)
                and is_low_pos_m5
                and (turn_pct <= 15.0)
            )

            if fmode == "m1_only":
                if not hit_m1:
                    continue
                matched_models.append("M1+")
                gap_range = entry_cfg.open_gap_m1
            elif fmode == "m2_proxy":
                if not hit_m2_proxy:
                    continue
                matched_models.append("M2_PROXY")
                gap_range = entry_cfg.open_gap_m2
            elif fmode == "m3_only":
                if not hit_m3:
                    continue
                matched_models.append("M3")
                gap_range = entry_cfg.open_gap_m3
            elif fmode == "m4_only":
                if not hit_m4:
                    continue
                matched_models.append("M4")
                gap_range = entry_cfg.open_gap_m4
            elif fmode == "m5_only":
                if not hit_m5:
                    continue
                matched_models.append("M5")
                gap_range = entry_cfg.open_gap_m5
            elif fmode == "gold_union":
                if hit_m1:
                    matched_models.append("M1+")
                if hit_m3:
                    matched_models.append("M3")
                if hit_m4:
                    matched_models.append("M4")
                if not matched_models:
                    continue
                # 合并匹配时优先按最高权重模型确定竞价窗
                gap_range = entry_cfg.open_gap_m3 if ("M3" in matched_models and len(matched_models) == 1) else entry_cfg.open_gap_m1
            elif fmode == "gold_v2":
                if hit_m1:
                    matched_models.append("M1+")
                if hit_m3:
                    matched_models.append("M3")
                if hit_m4:
                    matched_models.append("M4")
                if hit_m5:
                    matched_models.append("M5")
                if not matched_models:
                    continue
                gap_range = entry_cfg.open_gap_m3 if ("M3" in matched_models and len(matched_models) == 1) else entry_cfg.open_gap_m1
            elif fmode == "burst_relay":
                # 短线主攻打板池：兼容常规 M1/M3/M4/M5、实体阳封板接力（2%~11%振幅，3%~25%健康换手）
                hit_relay_yang = is_yang and (2.0 <= amp_pct <= 12.0) and (3.0 <= turn_pct <= 25.0)
                if hit_m1:
                    matched_models.append("M1+")
                if hit_m3:
                    matched_models.append("M3")
                if hit_m4:
                    matched_models.append("M4")
                if hit_m5:
                    matched_models.append("M5")
                if hit_relay_yang and not matched_models:
                    matched_models.append("RELAY_YANG")
                if not matched_models:
                    continue
                gap_range = entry_cfg.open_gap_strong
            else:
                raise ValueError(f"未知打板过滤模式: {fmode}")

        item = dict(raw)
        item["matched_models"] = matched_models
        item["open_gap_range_pct"] = gap_range
        out.append(item)

    def _sym_tie(sym_str: str) -> int:
        digits = "".join(ch for ch in str(sym_str) if ch.isdigit())
        return -int(digits) if digits else 0

    # 确定性单日排序（按数值代码升序稳定打破平手）
    rk = str(spec.rank_rule or "radar_score").strip().lower()
    if rk == "board_height":
        out.sort(
            key=lambda x: (
                int(x["board_cnt"]),
                len(x.get("matched_models") or []),
                int(x.get("offline_score") or 0),
                _sym_tie(str(x["symbol"])),
            ),
            reverse=True,
        )
    elif rk == "util_first":
        # 优先选择价格 <= 95 元（大约确保 2 万元资金利用率 >= 75%）的标的，再按评分排序
        out.sort(
            key=lambda x: (
                1 if float(x["close"]) <= 95.0 else 0,
                len(x.get("matched_models") or []),
                int(x.get("offline_score") or 0),
                int(x["board_cnt"]),
                _sym_tie(str(x["symbol"])),
            ),
            reverse=True,
        )
    elif rk == "v2_tech_score":
        out.sort(
            key=lambda x: (
                len(x.get("matched_models") or []),
                int(x.get("v2_tech_score") if x.get("v2_tech_score") is not None else (x.get("offline_score") or 0)),
                int(x["board_cnt"]),
                -float(x["close"]),
                _sym_tie(str(x["symbol"])),
            ),
            reverse=True,
        )
    elif rk == "short_burst_leader":
        out.sort(
            key=lambda x: (
                int(x.get("burst_leader_score") if x.get("burst_leader_score") is not None else (x.get("offline_score") or 0)),
                int(x["board_cnt"]),
                len(x.get("matched_models") or []),
                -float(x["close"]),
                _sym_tie(str(x["symbol"])),
            ),
            reverse=True,
        )
    else:
        out.sort(
            key=lambda x: (
                len(x.get("matched_models") or []),
                int(x.get("offline_score") or 0),
                int(x["board_cnt"]),
                -float(x["close"]),
                _sym_tie(str(x["symbol"])),
            ),
            reverse=True,
        )
    return out


def _is_bar_limit_up_touched(prev_close: float, bar_high: float) -> bool:
    """判断当日盘中最高价是否真实触及主板 10% 涨停价（兼容前复权比例微小误差）。"""
    if prev_close <= 0.0 or bar_high <= 0.0:
        return False
    lu_px = round(prev_close * 1.10, 2)
    return bool(bar_high >= prev_close * 1.097 or (bar_high >= lu_px - 0.015 and bar_high >= prev_close * 1.095))


def _is_bar_limit_up_sealed(prev_close: float, bar_high: float, bar_close: float) -> bool:
    """判断当日收盘是否牢牢封死在主板涨停价上。"""
    if prev_close <= 0.0 or bar_close <= 0.0 or bar_high <= 0.0:
        return False
    return bool(bar_close >= prev_close * 1.097 and bar_close >= bar_high * 0.9985)


def _simulate_exit_fixed_t3_from_entry(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_price: float,
    shares: int,
    risk_cfg: SmallCapRiskConfig,
    hard_stop_loss_pct: float = -0.05,
    time_stop_days: int = 3,
) -> Dict[str, Any]:
    """
    从已确定的 T+1 买入价起，执行固定 T+3（+ 盘中 -5% 硬止损 + 跌停顺延 + 窗口末盯市）退出仿真。
    与入场模式完全正交解耦，支持确认扫板买或竞价开盘买。
    """
    b1 = future_bars[0]
    entry_date = str(b1["dt"])
    eff_slip = float(risk_cfg.slippage_pct)
    stop_price = round(entry_price * (1.0 + float(hard_stop_loss_pct)), 4)

    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = ""
    hold_days = 1

    max_idx = min(len(future_bars) - 1, max(1, int(time_stop_days) - 1))
    for idx in range(1, max_idx + 1):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"])
        bar_open = float(bar["open"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])

        if is_one_word_limit_down(prev_c, bar_open, float(bar["high"]), bar_low, bar_close):
            if bar_low <= stop_price + 1e-9 or idx == int(time_stop_days) - 1:
                d_dt, d_px, d_prev = _find_next_tradable_sell_open_with_prev(
                    future_bars=future_bars,
                    start_idx=idx + 1,
                    prev_close_at_start=bar_close,
                )
                if d_dt is None or d_px is None or d_prev is None:
                    return _settle_limit_down_at_window_end(
                        future_bars=future_bars,
                        t0_close=t0_close,
                        entry_date=entry_date,
                        entry_price=entry_price,
                        shares=shares,
                        risk_cfg=risk_cfg,
                        reason_prefix="fixed_t3",
                    )
                exit_date = d_dt
                exit_price = _apply_sell_slippage(d_px, d_prev, eff_slip)
                exit_reason = "fixed_t3_ld_delayed"
                hold_days = idx + 1
                break
            continue

        if bar_open <= stop_price + 1e-9:
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
            exit_reason = "fixed_t3_hard_stop_gap_open"
            hold_days = idx + 1
            break

        if bar_low <= stop_price + 1e-9:
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(stop_price, prev_c, eff_slip)
            exit_reason = "fixed_t3_hard_stop"
            hold_days = idx + 1
            break

        if idx == int(time_stop_days) - 1:
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = f"fixed_t{int(time_stop_days)}_close"
            hold_days = idx + 1
            break

    if exit_date is None or exit_price is None:
        end_idx = len(future_bars) - 1
        end_bar = future_bars[end_idx]
        prev_c = float(future_bars[end_idx - 1]["close"])
        exit_date = str(end_bar["dt"])
        exit_price = _apply_sell_slippage(float(end_bar["close"]), prev_c, eff_slip)
        exit_reason = "window_end_mtm_close"
        hold_days = len(future_bars)

    res = calculate_net_trade_return(entry_price, exit_price, risk_cfg=risk_cfg, shares=shares)
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": shares,
        "total_fees": round(float(res["total_fees"]), 2),
        "gross_return_pct": round(float(res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(res["net_pnl"]), 2),
        "exit_reason": exit_reason,
        "is_win": float(res["net_pnl"]) > 0.0,
    }


def _simulate_exit_break_board(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_price: float,
    shares: int,
    t1_sealed: bool,
    risk_cfg: SmallCapRiskConfig,
    exit_cfg: LimitUpExitSpec,
) -> Dict[str, Any]:
    """
    模拟专业打板生命线退出（X1）：
    - 若 T+1 买进当日即炸板（未封死），T+2 开盘集合竞价无条件市价砍仓止损（一字跌停顺延）；
    - 若 T+1 封死涨停，则逐日持有连板，直至首次断板当日收盘（或折中均价）卖出，遇一字跌停顺延。
    """
    b1 = future_bars[0]
    entry_date = str(b1["dt"])
    eff_slip = float(risk_cfg.slippage_pct)

    # 情形 1：T+1 当日炸板 -> T+2 开盘无条件止损
    if not t1_sealed:
        b2 = future_bars[1]
        prev_c = float(b1["close"])
        if is_one_word_limit_down(prev_c, float(b2["open"]), float(b2["high"]), float(b2["low"]), float(b2["close"])):
            d_dt, d_px, d_prev = _find_next_tradable_sell_open_with_prev(
                future_bars=future_bars,
                start_idx=2,
                prev_close_at_start=float(b2["close"]),
            )
            if d_dt is None or d_px is None or d_prev is None:
                return _settle_limit_down_at_window_end(
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_date=entry_date,
                    entry_price=entry_price,
                    shares=shares,
                    risk_cfg=risk_cfg,
                    reason_prefix="t1_zhaban",
                )
            exit_date = d_dt
            exit_price = _apply_sell_slippage(d_px, d_prev, eff_slip)
            exit_reason = "t1_zhaban_ld_delayed"
            hold_days = 2
        else:
            exit_date = str(b2["dt"])
            exit_price = _apply_sell_slippage(float(b2["open"]), prev_c, eff_slip)
            exit_reason = "t1_zhaban_t2_gap_open_stop"
            hold_days = 2

        res = calculate_net_trade_return(entry_price, exit_price, risk_cfg=risk_cfg, shares=shares)
        return {
            "status": "evaluated",
            "entry_date": entry_date,
            "entry_price": round(entry_price, 4),
            "exit_date": exit_date,
            "exit_price": round(exit_price, 4),
            "hold_days": hold_days,
            "planned_shares": shares,
            "total_fees": round(float(res["total_fees"]), 2),
            "gross_return_pct": round(float(res["gross_return_pct"]) * 100.0, 3),
            "stock_return_pct": round(float(res["net_return_pct"]) * 100.0, 3),
            "net_pnl": round(float(res["net_pnl"]), 2),
            "exit_reason": exit_reason,
            "is_win": float(res["net_pnl"]) > 0.0,
        }

    # 情形 2：T+1 成功封死 -> 连板持有，首次断板兑现
    max_idx = min(len(future_bars) - 1, max(1, int(exit_cfg.max_hold_days) - 1))
    exit_date = ""
    exit_price = 0.0
    exit_reason = ""
    hold_days = 1

    for idx in range(1, max_idx + 1):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"])
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])

        if is_one_word_limit_down(prev_c, bar_open, bar_high, bar_low, bar_close):
            d_dt, d_px, d_prev = _find_next_tradable_sell_open_with_prev(
                future_bars=future_bars,
                start_idx=idx + 1,
                prev_close_at_start=bar_close,
            )
            if d_dt is None or d_px is None or d_prev is None:
                return _settle_limit_down_at_window_end(
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_date=entry_date,
                    entry_price=entry_price,
                    shares=shares,
                    risk_cfg=risk_cfg,
                    reason_prefix="break_board",
                )
            exit_date = d_dt
            exit_price = _apply_sell_slippage(d_px, d_prev, eff_slip)
            exit_reason = "break_board_ld_delayed"
            hold_days = idx + 1
            break

        day_sealed = _is_bar_limit_up_sealed(prev_c, bar_high, bar_close)
        if day_sealed and idx < max_idx:
            continue

        exit_date = str(bar["dt"])
        hold_days = idx + 1
        if day_sealed:
            # 恰好走到窗口末或最大持仓上限仍封死涨停，按期末收盘盯市结算
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "window_end_mtm_sealed" if idx == len(future_bars) - 1 else "max_hold_sealed_close"
        else:
            raw_px = (bar_open + bar_close) / 2.0 if exit_cfg.break_board_price_mode == "mid" else bar_close
            exit_price = _apply_sell_slippage(raw_px, prev_c, eff_slip)
            exit_reason = "first_break_board_mid" if exit_cfg.break_board_price_mode == "mid" else "first_break_board_close"
        break

    if not exit_date:
        end_idx = len(future_bars) - 1
        end_bar = future_bars[end_idx]
        prev_c = float(future_bars[end_idx - 1]["close"])
        exit_date = str(end_bar["dt"])
        exit_price = _apply_sell_slippage(float(end_bar["close"]), prev_c, eff_slip)
        exit_reason = "window_end_mtm_close"
        hold_days = len(future_bars)

    res = calculate_net_trade_return(entry_price, exit_price, risk_cfg=risk_cfg, shares=shares)
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": shares,
        "total_fees": round(float(res["total_fees"]), 2),
        "gross_return_pct": round(float(res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(res["net_pnl"]), 2),
        "exit_reason": exit_reason,
        "is_win": float(res["net_pnl"]) > 0.0,
    }


def _simulate_exit_x3_momentum(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_price: float,
    shares: int,
    t1_sealed: bool,
    risk_cfg: SmallCapRiskConfig,
    exit_cfg: LimitUpExitSpec,
    prior_closes: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """
    模拟短线「打板 + 爆发波段接力（X3）」动态退出引擎：
    - 核心法则：上涨/封板坚决不动，走弱立马撤退，断板强承接自动切入 MA5 动量波段拿主升；
    - T+1 当日炸板：若 T+2 低开走弱立即开盘砍；若高开强承接，给日内观察至收盘（反包强阳则切入波段持有，仍弱则收盘撤）；
    - T+1 封死涨停：连板期间全程锁仓；首次断板时若直接低开走弱或收阴回落立即兑现，若实体强阳强承接则切入波段直到跌破 MA5/回撤止盈。
    """
    b1 = future_bars[0]
    entry_date = str(b1["dt"])
    eff_slip = float(risk_cfg.slippage_pct)
    hard_stop_px = round(entry_price * (1.0 + float(exit_cfg.hard_stop_loss_pct)), 4)
    trail_act_px = entry_price * (1.0 + float(exit_cfg.x3_trail_activate_pct))
    trail_dd = float(exit_cfg.x3_trail_dd_pct)
    weak_open_pct = float(exit_cfg.x3_weak_open_pct)

    close_hist: List[float] = [float(c) for c in (prior_closes or []) if float(c) > 0.0]
    if not close_hist:
        close_hist = [float(t0_close)]
    close_hist.append(float(b1["close"]))
    peak_close = max(entry_price, float(b1["close"]))

    max_idx = min(len(future_bars) - 1, max(1, int(exit_cfg.max_hold_days) - 1))
    in_burst_follow = False
    zhaban_observed = not t1_sealed

    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = ""
    hold_days = 1

    for idx in range(1, max_idx + 1):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"])
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        close_hist.append(bar_close)

        pct_day = (bar_close - prev_c) / max(prev_c, 1e-9)
        open_pct = (bar_open - prev_c) / max(prev_c, 1e-9)
        hl = bar_high - bar_low
        cs = ((bar_close - bar_low) / hl) if hl > 1e-6 else (1.0 if pct_day >= 0.0 else 0.0)
        limit_down = is_one_word_limit_down(prev_c, bar_open, bar_high, bar_low, bar_close)
        day_sealed = _is_bar_limit_up_sealed(prev_c, bar_high, bar_close)

        # 1) T+1 炸板后的 T+2 强弱分流观察（只针对 idx == 1）
        if zhaban_observed and idx == 1 and not in_burst_follow:
            if limit_down:
                ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                    future_bars, idx, bar, prev_c, True, eff_slip, "x3_zhaban"
                )
                if ex_dt is None or ex_px is None:
                    return _settle_limit_down_at_window_end(
                        future_bars=future_bars, t0_close=t0_close, entry_date=entry_date,
                        entry_price=entry_price, shares=shares, risk_cfg=risk_cfg, reason_prefix="x3_zhaban",
                    )
                exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_rs, hd
                break

            # 低开无反包意愿 -> 开盘立马砍
            if bar_open < prev_c * 0.99 or bar_open <= hard_stop_px:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "x3_zhaban_weak_open_stop"
                hold_days = idx + 1
                break

            # 盘中触及硬止损 -> 砍
            if bar_low <= hard_stop_px + 1e-9:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(hard_stop_px, prev_c, eff_slip)
                exit_reason = "x3_zhaban_hard_stop"
                hold_days = idx + 1
                break

            # 若重新封死涨停或放量收阳强势反包 -> 转为波段强拿
            if day_sealed or (bar_close > bar_open and bar_close >= prev_c * 1.015 and cs >= 0.60):
                in_burst_follow = not day_sealed
                zhaban_observed = False
                peak_close = max(peak_close, bar_close)
                continue

            # 收盘仍未能站稳反包 -> 收盘撤退
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "x3_zhaban_no_rebound_close"
            hold_days = idx + 1
            break

        # 2) 物理时间轴校验：先处理 09:25 开盘即发生的一字跌停或明显走弱低开，再处理盘中低点止损
        if limit_down:
            ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                future_bars, idx, bar, prev_c, True, eff_slip, "x3_break_board"
            )
            if ex_dt is None or ex_px is None:
                return _settle_limit_down_at_window_end(
                    future_bars=future_bars, t0_close=t0_close, entry_date=entry_date,
                    entry_price=entry_price, shares=shares, risk_cfg=risk_cfg, reason_prefix="x3_break_board",
                )
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_rs, hd
            break

        prev_peak_close = peak_close
        peak_close = max(peak_close, bar_close)

        if not day_sealed:
            if (not in_burst_follow) and open_pct <= weak_open_pct:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "x3_break_board_weak_open"
                hold_days = idx + 1
                break
            if in_burst_follow and prev_peak_close >= trail_act_px and bar_open <= entry_price * 1.01:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "x3_burst_gap_protect"
                hold_days = idx + 1
                break

        if bar_low <= hard_stop_px + 1e-9:
            sell_px = bar_open if bar_open < hard_stop_px else hard_stop_px
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(sell_px, prev_c, eff_slip)
            exit_reason = "x3_hard_stop_gap_open" if bar_open < hard_stop_px else "x3_hard_stop"
            hold_days = idx + 1
            break

        # 3) 今日继续封死涨停 -> 坚决锁仓不动
        if day_sealed and idx < max_idx:
            in_burst_follow = False
            continue
        if day_sealed:
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "window_end_mtm_sealed" if idx == len(future_bars) - 1 else "max_hold_sealed_close"
            hold_days = idx + 1
            break

        # 4) 断板瞬间分流（未进入波段前首次断板）
        if not in_burst_follow:
            # 断板当日强阳承接：实体阳线+收盘强度高+几乎不破昨收 -> 切换爆发波段继续拿！
            if bar_close >= bar_open and bar_close >= prev_c * 0.995 and cs >= 0.55 and idx < max_idx:
                in_burst_follow = True
                continue
            # 否则（收阴/长上影回落）当日立即走弱止盈兑现
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "x3_break_board_weak_close"
            hold_days = idx + 1
            break

        # 5) 波段接力持仓阶段（in_burst_follow=True）：遵循 Momentum Ride 上涨不动/走弱即撤
        if prev_peak_close >= trail_act_px and bar_close <= prev_peak_close * (1.0 - trail_dd):
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
                exit_reason = f"x3_burst_trail_stop(-{trail_dd * 100:.1f}%)"
                hold_days = idx + 1
                break

        ma5 = float(np.mean(close_hist[-5:])) if len(close_hist) >= 5 else None
        if hl > 1e-6 and cs < 0.35 and pct_day < -0.005:
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "x3_burst_upper_shadow_dump"
            hold_days = idx + 1
            break
        if ma5 is not None and bar_close < ma5 * 0.995 and (pct_day < 0.0 or bar_close < bar_open):
            exit_date = str(bar["dt"])
            exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
            exit_reason = "x3_burst_ma5_break"
            hold_days = idx + 1
            break

    if exit_date is None or exit_price is None:
        end_idx = len(future_bars) - 1
        end_bar = future_bars[end_idx]
        prev_c = float(future_bars[end_idx - 1]["close"])
        exit_date = str(end_bar["dt"])
        exit_price = _apply_sell_slippage(float(end_bar["close"]), prev_c, eff_slip)
        exit_reason = "window_end_mtm_close"
        hold_days = len(future_bars)

    res = calculate_net_trade_return(entry_price, exit_price, risk_cfg=risk_cfg, shares=shares)
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": shares,
        "total_fees": round(float(res["total_fees"]), 2),
        "gross_return_pct": round(float(res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(res["net_pnl"]), 2),
        "exit_reason": exit_reason,
        "is_win": float(res["net_pnl"]) > 0.0,
    }


def simulate_limit_up_trade(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    next_market_date: str | None,
    risk_cfg: SmallCapRiskConfig,
    entry_cfg: LimitUpEntrySpec,
    exit_cfg: LimitUpExitSpec,
    open_gap_range_pct: Tuple[float, float] | None = None,
    min_utilization_pct: float = 0.0,
    prior_closes: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """
    执行单笔打板信号从 T+1 集合竞价过滤 -> 挂板/开盘撮合 -> 仓位校核 -> 退出平仓的全流程仿真。
    """
    if len(future_bars) < 2 or next_market_date is None or t0_close <= 0.0:
        return {"status": "pending_future_bars", "note": "缺少 T+1 或 T+2 行情，不违规 T+0"}

    b1 = future_bars[0]
    if str(b1["dt"]) != next_market_date:
        return {
            "status": "untradable_suspended",
            "entry_date": next_market_date,
            "note": f"次交易日 {next_market_date} 停牌，跳过",
        }

    t1_open = float(b1["open"])
    t1_high = float(b1["high"])
    t1_low = float(b1["low"])
    t1_close = float(b1["close"])

    if is_one_word_limit_up(t0_close, t1_open, t1_high, t1_low, t1_close):
        return {"status": "untradable_limit_up", "entry_date": next_market_date, "note": "次日全天一字涨停"}

    open_gap_pct = round((t1_open - t0_close) / t0_close * 100.0, 3)

    # 保守口径：开盘直接封在涨停板价位（含 T 字板），散户极难排队成交
    if (not entry_cfg.allow_open_limit_buy) and (t1_open >= t0_close * 1.095):
        return {
            "status": "untradable_open_limit",
            "entry_date": next_market_date,
            "open_gap_pct": open_gap_pct,
            "note": f"次日开盘直接涨停({open_gap_pct:+.2f}%)，保守口径视作排不进",
        }

    if open_gap_range_pct is not None:
        lo, hi = float(open_gap_range_pct[0]), float(open_gap_range_pct[1])
        if open_gap_pct < lo - 1e-9 or open_gap_pct > hi + 1e-9:
            return {
                "status": "skipped_open_gap",
                "entry_date": next_market_date,
                "open_gap_pct": open_gap_pct,
                "note": f"竞价 {open_gap_pct:+.2f}% 越出冷静区 [{lo:+.1f}%, {hi:+.1f}%]",
            }

    lu_px = round(t0_close * 1.10, 2)
    emode = str(entry_cfg.entry_mode or "confirm_limit_up").strip().lower()
    if emode == "confirm_limit_up":
        if not _is_bar_limit_up_touched(t0_close, t1_high):
            return {
                "status": "skipped_no_limit_touch",
                "entry_date": next_market_date,
                "open_gap_pct": open_gap_pct,
                "note": "次日盘中未触及涨停板，放弃打板",
            }
        entry_price = round(min(lu_px, t1_high), 2)
    elif emode == "next_open":
        entry_price = apply_execution_slippage(
            t1_open,
            "buy",
            float(risk_cfg.slippage_pct),
            limit_up_price=lu_px,
        )
    else:
        raise ValueError(f"未知打板入场模式: {emode}")

    pos_plan = calculate_single_stock_position(entry_price, risk_cfg=risk_cfg)
    if pos_plan.shares < 100:
        return {
            "status": "unaffordable_capital",
            "entry_date": next_market_date,
            "open_gap_pct": open_gap_pct,
            "note": f"买价 {entry_price:.2f} 买 1 手超出 {risk_cfg.account_capital:.0f} 元本金",
        }
    if float(min_utilization_pct) > 0.0 and pos_plan.capital_utilization_pct < float(min_utilization_pct):
        return {
            "status": "skipped_low_utilization",
            "entry_date": next_market_date,
            "open_gap_pct": open_gap_pct,
            "note": f"资金利用率 {pos_plan.capital_utilization_pct*100:.1f}% < {float(min_utilization_pct)*100:.0f}%",
        }

    t1_sealed = _is_bar_limit_up_sealed(t0_close, t1_high, t1_close)
    ex_mode = str(exit_cfg.exit_mode)
    if ex_mode == "fixed_t3":
        sim = _simulate_exit_fixed_t3_from_entry(
            future_bars=future_bars,
            t0_close=t0_close,
            entry_price=entry_price,
            shares=pos_plan.shares,
            risk_cfg=risk_cfg,
            hard_stop_loss_pct=exit_cfg.hard_stop_loss_pct,
            time_stop_days=exit_cfg.time_stop_days,
        )
    elif ex_mode == "x3_momentum":
        sim = _simulate_exit_x3_momentum(
            future_bars=future_bars,
            t0_close=t0_close,
            entry_price=entry_price,
            shares=pos_plan.shares,
            t1_sealed=t1_sealed,
            risk_cfg=risk_cfg,
            exit_cfg=exit_cfg,
            prior_closes=prior_closes,
        )
    else:
        sim = _simulate_exit_break_board(
            future_bars=future_bars,
            t0_close=t0_close,
            entry_price=entry_price,
            shares=pos_plan.shares,
            t1_sealed=t1_sealed,
            risk_cfg=risk_cfg,
            exit_cfg=exit_cfg,
        )

    sim["open_gap_pct"] = open_gap_pct
    sim["t1_sealed"] = bool(t1_sealed)
    sim["capital_utilization_pct"] = round(float(pos_plan.capital_utilization_pct) * 100.0, 2)
    return sim


def _passes_limit_up_market_gate(
    regime: Mapping[str, Any] | None,
    gate_mode: str,
    day_snap: Mapping[str, Any] | None = None,
) -> Tuple[bool, str]:
    """按大盘水位总闸门判定当日是否允许新开打板仓位（支持红灯冰点活口韧性对照开关）。"""
    mode = str(gate_mode or "red_only").strip().lower()
    if mode == "none":
        return True, "无大盘门控"
    if mode == "non_weak_or_hot":
        ok, reason = evaluate_v2_market_gate(
            regime=regime,
            ew_info=None,
            gate_cfg=MarketGateV2Config(mode="red_only", min_above_ma20_count=4),
        )
        if ok:
            return True, reason
        # 红灯弱市期仅当当日主板情绪仍活跃（涨停>=25家且最高板>=3板）才放行高标试错
        lu_cnt = int((day_snap or {}).get("day_lu_count") or 0)
        max_b = int((day_snap or {}).get("day_max_board") or 0)
        if lu_cnt >= 25 and max_b >= 3:
            return True, f"红灯主线高标活口放行(涨停{lu_cnt}家/最高{max_b}板)"
        return False, reason
    return evaluate_v2_market_gate(
        regime=regime,
        ew_info=None,
        gate_cfg=MarketGateV2Config(mode=mode, min_above_ma20_count=4),
    )


def compute_limit_up_cross_section_stats(
    snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    window_dates: Sequence[str],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    risk_cfg: SmallCapRiskConfig,
    spec: LimitUpStrategySpec,
) -> Dict[str, Any]:
    """
    剥离单槽位路径依赖，统计窗口内所有符合规则打板信号的底层赔率：
    含触板成交率、当日封死率、炸板率、胜率、盈亏比、Profit Factor 与笔均扣费净收益。
    """
    w_dates = list(window_dates)
    if not w_dates:
        return {}
    win_end = w_dates[-1]
    next_date_map = {w_dates[i]: w_dates[i + 1] for i in range(len(w_dates) - 1)}

    total_candidates = 0
    status_counts: Dict[str, int] = {}
    eval_trades: List[Dict[str, Any]] = []

    for dt in w_dates:
        snap = snapshots.get(dt) or {}
        gate_ok, _ = _passes_limit_up_market_gate(regime_by_date.get(dt), spec.market_gate_mode, day_snap=snap)
        if not gate_ok:
            continue
        cands = filter_and_rank_day_candidates(
            snap.get("candidates") or (),
            sh_ret_pct=float(snap.get("sh_ret_pct") or 0.0),
            spec=spec,
        )
        nxt_dt = next_date_map.get(dt)
        for cand in cands:
            total_candidates += 1
            sym = str(cand["symbol"])
            indexed = bar_index.get(sym)
            if not indexed or nxt_dt is None:
                status_counts["pending_future_bars"] = status_counts.get("pending_future_bars", 0) + 1
                continue
            sym_dts, sym_bars = indexed
            pos_after_dt = bisect.bisect_right(sym_dts, dt)
            pos_end = bisect.bisect_right(sym_dts, win_end)
            prior_closes = [float(b["close"]) for b in sym_bars[max(0, pos_after_dt - 20):pos_after_dt]]
            future_bars = sym_bars[pos_after_dt:pos_end]
            sim = simulate_limit_up_trade(
                future_bars=future_bars,
                t0_close=float(cand["close"]),
                next_market_date=nxt_dt,
                risk_cfg=risk_cfg,
                entry_cfg=spec.entry_spec,
                exit_cfg=spec.exit_spec,
                open_gap_range_pct=cand.get("open_gap_range_pct"),
                min_utilization_pct=spec.min_utilization_pct,
                prior_closes=prior_closes,
            )
            st = str(sim.get("status") or "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1
            if st == "evaluated":
                eval_trades.append(sim)

    n_eval = len(eval_trades)
    if n_eval == 0:
        return {
            "total_signals": total_candidates,
            "evaluated_trades": 0,
            "seal_rate_pct": None,
            "zhaban_rate_pct": None,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "median_return_pct": None,
            "payoff_ratio": None,
            "profit_factor": None,
            "avg_fees": None,
            "avg_hold_days": None,
            "status_counts": status_counts,
        }

    rets = np.asarray([float(t["stock_return_pct"]) for t in eval_trades], dtype=np.float64)
    sealed_cnt = sum(1 for t in eval_trades if t.get("t1_sealed"))
    wins = [float(t["stock_return_pct"]) for t in eval_trades if t.get("is_win")]
    losses = [float(t["stock_return_pct"]) for t in eval_trades if not t.get("is_win")]
    sum_win = sum(float(t["net_pnl"]) for t in eval_trades if float(t["net_pnl"]) > 0.0)
    sum_loss = abs(sum(float(t["net_pnl"]) for t in eval_trades if float(t["net_pnl"]) <= 0.0))

    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    payoff = round(avg_w / abs(avg_l), 2) if avg_l < -1e-9 else (99.0 if avg_w > 0 else 0.0)
    pf = round(sum_win / sum_loss, 2) if sum_loss > 1e-6 else (99.0 if sum_win > 0 else 0.0)

    return {
        "total_signals": total_candidates,
        "evaluated_trades": n_eval,
        "seal_rate_pct": round(sealed_cnt / n_eval * 100.0, 2),
        "zhaban_rate_pct": round((n_eval - sealed_cnt) / n_eval * 100.0, 2),
        "win_rate_pct": round(len(wins) / n_eval * 100.0, 2),
        "avg_return_pct": round(float(np.mean(rets)), 3),
        "median_return_pct": round(float(np.median(rets)), 3),
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "avg_fees": round(float(np.mean([float(t["total_fees"]) for t in eval_trades])), 2),
        "avg_hold_days": round(float(np.mean([float(t["hold_days"]) for t in eval_trades])), 2),
        "status_counts": status_counts,
    }


def run_single_limit_up_window_backtest(
    snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    window_dates: Sequence[str],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    bench_bars: pd.DataFrame,
    risk_cfg: SmallCapRiskConfig,
    spec: LimitUpStrategySpec,
) -> Dict[str, Any]:
    """
    严格按 MAX_HOLDINGS=1 动态复利单槽位、dt <= window_end 零前视截断与互斥交收规则，
    执行打板单窗口（全样本 / IS / OOS）回测并输出全套账户绩效与 MTM 回撤指标。
    """
    w_dates = list(window_dates)
    if not w_dates:
        raise ValueError("回测窗口日期列表为空")
    win_start, win_end = w_dates[0], w_dates[-1]
    next_date_map = {w_dates[i]: w_dates[i + 1] for i in range(len(w_dates) - 1)}

    init_cap = float(risk_cfg.account_capital)
    current_equity = init_cap
    locked_until_exit_date: str | None = None

    trades: List[Dict[str, Any]] = []
    skip_counts: Dict[str, int] = {
        "gate_blocked": 0,
        "no_candidate": 0,
        "untradable_limit_up": 0,
        "untradable_open_limit": 0,
        "untradable_suspended": 0,
        "skipped_open_gap": 0,
        "skipped_no_limit_touch": 0,
        "unaffordable_capital": 0,
        "skipped_low_utilization": 0,
        "pending_future_bars": 0,
    }
    exit_reason_counts: Dict[str, int] = {}
    fallback_triggered_days = 0

    for dt in w_dates:
        if locked_until_exit_date is not None and dt < locked_until_exit_date:
            continue

        snap = snapshots.get(dt) or {}
        gate_ok, _ = _passes_limit_up_market_gate(regime_by_date.get(dt), spec.market_gate_mode, day_snap=snap)
        if not gate_ok:
            skip_counts["gate_blocked"] += 1
            continue

        cands = filter_and_rank_day_candidates(
            snap.get("candidates") or (),
            sh_ret_pct=float(snap.get("sh_ret_pct") or 0.0),
            spec=spec,
        )
        if not cands:
            skip_counts["no_candidate"] += 1
            continue

        nxt_dt = next_date_map.get(dt)
        if nxt_dt is None:
            skip_counts["pending_future_bars"] += 1
            continue

        dyn_rcfg = risk_cfg.model_copy(update={"account_capital": max(1.0, round(current_equity, 2))})
        chosen_cand: Mapping[str, Any] | None = None
        chosen_sim: Dict[str, Any] | None = None
        first_fail_status = ""

        # 默认仅看 Top 1；仅在开启 allow_fallback_on_skip 且 Top 1 于 09:25 集合竞价即已确定踏空时才顺延
        max_try = len(cands) if spec.allow_fallback_on_skip else 1
        for idx_c in range(max_try):
            cand = cands[idx_c]
            sym = str(cand["symbol"])
            indexed = bar_index.get(sym)
            if not indexed:
                if idx_c == 0:
                    first_fail_status = "pending_future_bars"
                break
            sym_dts, sym_bars = indexed
            pos_after_dt = bisect.bisect_right(sym_dts, dt)
            pos_end = bisect.bisect_right(sym_dts, win_end)
            prior_closes = [float(b["close"]) for b in sym_bars[max(0, pos_after_dt - 20):pos_after_dt]]
            future_bars = sym_bars[pos_after_dt:pos_end]

            sim = simulate_limit_up_trade(
                future_bars=future_bars,
                t0_close=float(cand["close"]),
                next_market_date=nxt_dt,
                risk_cfg=dyn_rcfg,
                entry_cfg=spec.entry_spec,
                exit_cfg=spec.exit_spec,
                open_gap_range_pct=cand.get("open_gap_range_pct"),
                min_utilization_pct=spec.min_utilization_pct,
                prior_closes=prior_closes,
            )
            st = str(sim.get("status") or "")
            if st == "evaluated":
                chosen_cand = cand
                chosen_sim = sim
                if idx_c > 0:
                    fallback_triggered_days += 1
                break

            if idx_c == 0:
                first_fail_status = st
            # 严守零未来函数：只有 09:25 竞价阶段即可确定踏空的状态，才允许早盘顺延看下一候选；
            # 若竞价合格但盘中没触及涨停（skipped_no_limit_touch），盘前无法预知，严禁回溯顺延！
            if not spec.allow_fallback_on_skip or st not in _AUCTION_STAGE_SKIP_STATUSES:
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
        exit_reason_counts[ex_reason] = exit_reason_counts.get(ex_reason, 0) + 1

        trades.append(
            {
                "as_of_date": dt,
                "symbol": str(chosen_cand["symbol"]),
                "name": str(chosen_cand.get("name") or chosen_cand["symbol"]),
                "board_cnt": int(chosen_cand.get("board_cnt") or 1),
                "matched_models": list(chosen_cand.get("matched_models") or []),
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
                "open_gap_pct": chosen_sim.get("open_gap_pct"),
                "t1_sealed": bool(chosen_sim.get("t1_sealed", False)),
                "capital_utilization_pct": chosen_sim.get("capital_utilization_pct"),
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
    nav = round(current_equity / init_cap, 4) if init_cap > 0 else 1.0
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
    total_fees = round(sum(float(t["total_fees"]) for t in trades), 2)
    sealed_cnt = sum(1 for t in trades if t.get("t1_sealed"))
    seal_rate = round(sealed_cnt / len(trades) * 100.0, 2) if trades else 0.0
    avg_util = round(float(np.mean([float(t["capital_utilization_pct"] or 0.0) for t in trades])), 2) if trades else 0.0

    csi_bmk = _compute_benchmark_window_return(bench_bars, win_start, win_end)
    csi_ret = csi_bmk.get("return_pct")
    excess_csi = round(total_ret_pct - float(csi_ret), 2) if csi_ret is not None else None

    ew_rets = [float((ew_by_date.get(d) or {}).get("ew_ret") or 0.0) for d in w_dates]
    ew_nav = 1.0
    for r in ew_rets:
        ew_nav *= 1.0 + r
    ew_ret_pct = round((ew_nav - 1.0) * 100.0, 2)
    excess_ew = round(total_ret_pct - ew_ret_pct, 2)

    return {
        "window_range": [win_start, win_end],
        "window_days": len(w_dates),
        "initial_capital": round(init_cap, 2),
        "final_equity": round(current_equity, 2),
        "nav": nav,
        "total_return_pct": total_ret_pct,
        "annualized_return_pct": round(ann_ret, 2),
        "daily_mtm_mdd_pct": round(mtm_mdd, 2),
        "calmar_ann_mtm": calmar,
        "executed_trades": len(trades),
        "seal_rate_pct": seal_rate,
        "win_rate_pct": win_rate,
        "avg_account_return_pct": round(float(np.mean([float(t["account_return_pct"]) for t in trades])), 3) if trades else 0.0,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "total_fees": total_fees,
        "avg_capital_utilization_pct": avg_util,
        "exposure_pct": mtm_summary["exposure_pct"],
        "csi300_return_pct": csi_ret,
        "excess_vs_csi300_pct": excess_csi,
        "ew_mainboard_return_pct": ew_ret_pct,
        "excess_vs_ew_mainboard_pct": excess_ew,
        "fallback_triggered_days": fallback_triggered_days,
        "monthly_returns": mtm_summary["monthly_returns"],
        "skip_breakdown": skip_counts,
        "exit_reason_breakdown": exit_reason_counts,
        "trades": trades,
    }


def run_monte_carlo_bootstrap(
    trades: Sequence[Mapping[str, Any]],
    n_iter: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """对单笔真实账户收益率（account_return_pct）执行 Bootstrap 有放回重抽样检验分布稳健性。"""
    n_tr = len(trades)
    if n_tr == 0:
        return {
            "n_trades": 0,
            "n_iter": int(n_iter),
            "positive_prob_pct": 0.0,
            "median_return_pct": 0.0,
            "p05_return_pct": 0.0,
            "p95_return_pct": 0.0,
            "median_mdd_pct": 0.0,
        }
    rets = np.asarray([float(t["account_return_pct"]) / 100.0 for t in trades], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    idx_mat = rng.integers(0, n_tr, size=(int(n_iter), n_tr))
    sampled = rets[idx_mat]  # (n_iter, n_tr)
    nav_paths = np.cumprod(1.0 + sampled, axis=1)
    final_rets = (nav_paths[:, -1] - 1.0) * 100.0

    # 向量化每条路径峰值回撤
    peaks = np.maximum.accumulate(np.concatenate([np.ones((int(n_iter), 1)), nav_paths], axis=1), axis=1)[:, 1:]
    mdds = np.max((peaks - nav_paths) / np.maximum(peaks, 1e-9) * 100.0, axis=1)

    return {
        "n_trades": n_tr,
        "n_iter": int(n_iter),
        "positive_prob_pct": round(float(np.mean(final_rets > 0.0) * 100.0), 2),
        "median_return_pct": round(float(np.median(final_rets)), 2),
        "p05_return_pct": round(float(np.percentile(final_rets, 5)), 2),
        "p95_return_pct": round(float(np.percentile(final_rets, 95)), 2),
        "median_mdd_pct": round(float(np.median(mdds)), 2),
    }


def _build_default_ablation_specs() -> List[LimitUpStrategySpec]:
    """构建贴合方案的 8+ 组打板核心消融与对照组规格。"""
    e1_confirm = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
    e2_open = LimitUpEntrySpec(entry_mode="next_open", allow_open_limit_buy=False)
    x1_close = LimitUpExitSpec(exit_mode="break_board", break_board_price_mode="close")
    x1_mid = LimitUpExitSpec(exit_mode="break_board", break_board_price_mode="mid")
    x2_t3 = LimitUpExitSpec(exit_mode="fixed_t3", time_stop_days=3, hard_stop_loss_pct=-0.05)

    return [
        LimitUpStrategySpec(
            spec_id="LU_B0",
            label="B0基准: 全主板涨停池无过滤盲打 (E1扫板 + X1断板卖)",
            filter_mode="raw_all",
            market_gate_mode="none",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_B1",
            label="B1基础排雷: 剔除四大死亡雷区+微盘+>155元",
            filter_mode="trap_basic",
            market_gate_mode="none",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_B2",
            label="B2完全排雷: B1 + 缠论顶背驰排雷 + 红灯空仓",
            filter_mode="trap_full",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M1",
            label="M1主战: 温和换手(2-7%)放量(1.2-3.5x) + 红灯空仓",
            filter_mode="m1_only",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M1_GREEN",
            label="M1仅绿灯: 温和换手放量 + 五大宽基仅绿灯(>=4/5)",
            filter_mode="m1_only",
            market_gate_mode="green_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M2_PROXY",
            label="M2日线代理: 充分振幅分歧阳板(>=7%) + 红灯空仓",
            filter_mode="m2_proxy",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M3",
            label="M3空间真龙: >=4连板高标 + 红灯空仓",
            filter_mode="m3_only",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M4",
            label="M4低筹首板: CYQ<35%超跌首板 + 红灯空仓",
            filter_mode="m4_only",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD",
            label="黄金合集(M1∪M3∪M4) + 雷达评分Top1 + 红灯空仓",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_FALLBACK",
            label="黄金合集 + 09:25确定踏空早盘顺延Top2对照",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
            allow_fallback_on_skip=True,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_UTIL75",
            label="黄金合集 + 严控资金利用率>=75%(过滤半仓高价)",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
            rank_rule="util_first",
            min_utilization_pct=0.75,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_E2_OPEN",
            label="黄金合集 + E2竞价开盘直接买(对照E1扫板)",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e2_open,
            exit_spec=x1_close,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_X1_MID",
            label="黄金合集 + E1扫板 + 断板均价兑现上界对照",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_mid,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_T3",
            label="黄金合集 + E1扫板 + X2固定T+3(-5%硬止损)对照",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x2_t3,
        ),
        LimitUpStrategySpec(
            spec_id="LU_V2_TURN_CAP",
            label="V2换手上限: 黄金合集叠加换手<=18%拦截 + 红灯空仓",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
            max_turnover_pct=18.0,
        ),
        LimitUpStrategySpec(
            spec_id="LU_M5_LOW_SURGE",
            label="M5低位放量首板: vr5>=2.5x+低位+换手<=15% + 红灯空仓",
            filter_mode="m5_only",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
            rank_rule="v2_tech_score",
            max_turnover_pct=15.0,
        ),
        LimitUpStrategySpec(
            spec_id="LU_GOLD_V2",
            label="V2纯技术合集(M1∪M3∪M4∪M5 + 换手<=18% + V2评分) + 红灯空仓",
            filter_mode="gold_v2",
            market_gate_mode="red_only",
            entry_spec=e1_confirm,
            exit_spec=x1_close,
            rank_rule="v2_tech_score",
            max_turnover_pct=18.0,
        ),
        # --- 新增短线主攻轨（打板+爆发波段接力 + X3 上涨不动走弱即撤）---
        LimitUpStrategySpec(
            spec_id="LU_SHORT_X3_GOLD",
            label="短线修复1: 黄金合集 + 放行主升日 + 强转强扫板 + X3动量接力",
            filter_mode="gold_union",
            market_gate_mode="red_only",
            entry_spec=LimitUpEntrySpec(
                entry_mode="confirm_limit_up",
                allow_open_limit_buy=False,
                open_gap_m1=(0.0, 8.5),
                open_gap_m3=(-1.0, 8.5),
                open_gap_m4=(0.0, 8.5),
            ),
            exit_spec=LimitUpExitSpec(exit_mode="x3_momentum"),
            skip_strong_index_day=False,
            allow_fallback_on_skip=True,
        ),
        LimitUpStrategySpec(
            spec_id="LU_BURST_RELAY_RED",
            label="短线主攻2: 梯队龙头接力池 + E1强转强扫板 + X3(断板走弱即撤/强承接拿波段) + 红灯空仓",
            filter_mode="burst_relay",
            market_gate_mode="red_only",
            entry_spec=LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False),
            exit_spec=LimitUpExitSpec(exit_mode="x3_momentum"),
            rank_rule="short_burst_leader",
            skip_strong_index_day=False,
            allow_fallback_on_skip=True,
        ),
        LimitUpStrategySpec(
            spec_id="LU_BURST_RELAY_HOT",
            label="短线主攻3: 梯队龙头接力池 + E1扫板 + X3 + 红灯主线高标活口试错",
            filter_mode="burst_relay",
            market_gate_mode="non_weak_or_hot",
            entry_spec=LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False),
            exit_spec=LimitUpExitSpec(exit_mode="x3_momentum"),
            rank_rule="short_burst_leader",
            skip_strong_index_day=False,
            allow_fallback_on_skip=True,
        ),
        LimitUpStrategySpec(
            spec_id="LU_BURST_RELAY_E2_OPEN",
            label="短线对照4: 梯队龙头接力池 + E2竞价直买 + X3动量接力 + 红灯空仓",
            filter_mode="burst_relay",
            market_gate_mode="red_only",
            entry_spec=LimitUpEntrySpec(entry_mode="next_open", allow_open_limit_buy=False),
            exit_spec=LimitUpExitSpec(exit_mode="x3_momentum"),
            rank_rule="short_burst_leader",
            skip_strong_index_day=False,
            allow_fallback_on_skip=True,
        ),
        LimitUpStrategySpec(
            spec_id="LU_BURST_RELAY_GREEN",
            label="短线对照5: 梯队龙头接力池 + E1扫板 + X3 + 仅绿灯(>=4/5宽基)",
            filter_mode="burst_relay",
            market_gate_mode="green_only",
            entry_spec=LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False),
            exit_spec=LimitUpExitSpec(exit_mode="x3_momentum"),
            rank_rule="short_burst_leader",
            skip_strong_index_day=False,
            allow_fallback_on_skip=True,
        ),
    ]


def run_limit_up_ablation_suite(
    settings: AppSettings | None = None,
    cache_path: Path | None = None,
    warmup_days: int = 60,
    account_capital: float | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    运行全套打板 Walk-Forward 消融回测（含横截面剥离统计、IS/OOS 单槽位复利、
    Monte Carlo 检验与 3×4 邻域参数高原），零修改线上资产与实盘账本。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)

    lu_data = build_or_load_limit_up_snapshots(
        settings=cfg,
        warmup_days=warmup_days,
        cache_path=cache_path,
        force_recompute=force_recompute,
    )
    windows = lu_data["windows"]
    eval_dates = windows["eval_dates"]
    is_dates = windows["is_dates"]
    oos_dates = windows["oos_dates"]
    regime_by_date = lu_data["regime_by_date"]
    ew_by_date = lu_data["ew_by_date"]
    snapshots = lu_data["snapshots"]

    all_bars = pstore.query_daily_bars(include_turnover_rate=False)
    bar_index = _build_symbol_bar_index(all_bars)
    bench_bars = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
    risk_cfg = cfg.small_cap_risk
    if account_capital is not None and float(account_capital) > 0.0:
        risk_cfg = risk_cfg.model_copy(update={"account_capital": float(account_capital)})

    specs = _build_default_ablation_specs()
    ablation_results: Dict[str, Any] = {}
    for sp in specs:
        full_r = run_single_limit_up_window_backtest(
            snapshots=snapshots,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=eval_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            spec=sp,
        )
        is_r = run_single_limit_up_window_backtest(
            snapshots=snapshots,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=is_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            spec=sp,
        )
        oos_r = run_single_limit_up_window_backtest(
            snapshots=snapshots,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=oos_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            spec=sp,
        )
        cs_full = compute_limit_up_cross_section_stats(
            snapshots=snapshots,
            regime_by_date=regime_by_date,
            window_dates=eval_dates,
            bar_index=bar_index,
            risk_cfg=risk_cfg,
            spec=sp,
        )
        mc_full = run_monte_carlo_bootstrap(full_r["trades"], n_iter=1000, seed=42)
        ablation_results[sp.spec_id] = {
            "spec_id": sp.spec_id,
            "label": sp.label,
            "filter_mode": sp.filter_mode,
            "market_gate_mode": sp.market_gate_mode,
            "entry_mode": sp.entry_spec.entry_mode,
            "exit_mode": sp.exit_spec.exit_mode,
            "full": full_r,
            "is_independent": is_r,
            "oos_independent": oos_r,
            "cross_section_full": cs_full,
            "monte_carlo": mc_full,
        }

    # 3 × 4 邻域参数高原测试（针对核心模型 M1 温和换手放量：振幅区间 × 次日竞价窗口）
    plateau: List[Dict[str, Any]] = []
    for amp_rng in ((1.5, 6.5), (2.0, 7.0), (2.5, 7.5)):
        for gap_rng in ((0.0, 5.0), (1.0, 6.0), (1.0, 7.0), (-1.0, 6.0)):
            p_sp = LimitUpStrategySpec(
                spec_id=f"P_{amp_rng[0]}_{gap_rng[0]}",
                label="M1邻域测试",
                filter_mode="m1_only",
                market_gate_mode="red_only",
                entry_spec=LimitUpEntrySpec(entry_mode="confirm_limit_up", open_gap_m1=gap_rng),
                exit_spec=LimitUpExitSpec(exit_mode="break_board", break_board_price_mode="close"),
                amp_range_m1=amp_rng,
            )
            f_res = run_single_limit_up_window_backtest(
                snapshots, regime_by_date, ew_by_date, eval_dates, bar_index, bench_bars, risk_cfg, p_sp
            )
            i_res = run_single_limit_up_window_backtest(
                snapshots, regime_by_date, ew_by_date, is_dates, bar_index, bench_bars, risk_cfg, p_sp
            )
            o_res = run_single_limit_up_window_backtest(
                snapshots, regime_by_date, ew_by_date, oos_dates, bar_index, bench_bars, risk_cfg, p_sp
            )
            plateau.append(
                {
                    "amp_range": list(amp_rng),
                    "open_gap_range": list(gap_rng),
                    "is_ret_pct": i_res["total_return_pct"],
                    "oos_ret_pct": o_res["total_return_pct"],
                    "full_ret_pct": f_res["total_return_pct"],
                    "full_mdd_pct": f_res["daily_mtm_mdd_pct"],
                    "win_rate_pct": f_res["win_rate_pct"],
                    "profit_factor": f_res["profit_factor"],
                    "trades_full": f_res["executed_trades"],
                    "trades_is": i_res["executed_trades"],
                    "trades_oos": o_res["executed_trades"],
                }
            )

    return {
        "meta": {
            **lu_data["meta"],
            "account_capital": float(risk_cfg.account_capital),
            "slippage_pct": float(risk_cfg.slippage_pct),
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "ablation_results": ablation_results,
        "m1_parameter_plateau": plateau,
    }


__all__ = [
    "LIMIT_UP_CACHE_SCHEMA_VERSION",
    "LimitUpEntrySpec",
    "LimitUpExitSpec",
    "LimitUpStrategySpec",
    "build_daily_limit_up_panel",
    "build_or_load_limit_up_snapshots",
    "compute_limit_up_cross_section_stats",
    "filter_and_rank_day_candidates",
    "run_limit_up_ablation_suite",
    "run_monte_carlo_bootstrap",
    "run_single_limit_up_window_backtest",
    "simulate_limit_up_trade",
]
