"""长周期零未来函数 Walk-Forward 纯离线量化回测与 6 组消融对照实验引擎。

严格复用现有生产模块：
- 选股漏斗：momentum / filters / strategies / cyq / czsc_engine.adapter / position_sizer
- 大盘体制：data.market_regime（基于本地五大宽基 Parquet 按 dt <= T 零前视计算）
- 持仓撮合与复利：backtest.evaluator / backtest.portfolio_curve / backtest.position_sizer

硬约束保障：
- 100% 纯离线、零外网请求；
- 绝不打开或修改 data_store/app.db 及工作区根目录 portfolio.md / trade_log.md；
- 逐日按 dt <= T 物理截断行情与近 10 日复选历史，严格防止未来函数泄漏；
- 强制校验 A 股 T+1 卖出、MAX_HOLDINGS=1 单槽位零重叠、Top 1 踏空不顺延与整手数零透支。
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.evaluator import (
    _apply_sell_slippage,
    _build_bar_index,
    _simulate_short_term_exit,
    is_one_word_limit_down,
    is_one_word_limit_up,
    simulate_trend_ride_exit,
)
from src.backtest.portfolio_curve import simulate_single_slot_portfolio
from src.backtest.position_sizer import (
    apply_execution_slippage,
    calc_buy_fee,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.funnel import _load_latest_cached_stock_names
from src.data.market_regime import (
    BROAD_INDEX_BENCHMARKS,
    MIN_MA20_BARS,
    compute_market_regime_offline,
)
from src.data.storage import ParquetDuckDBStore
from src.data.universe import classify_stock_board
from src.factors.filters import BaseFilterConfig, run_base_universe_filter
from src.factors.momentum import compute_cross_section_momentum
from src.factors.strategies import compute_final_aggressive_score, screen_universe_factors

# 快照缓存结构版本号（参数或口径变化时自动失效重建）
CACHE_SCHEMA_VERSION = "wf_v2_strict_ma20"

# G3 高乖离与高换手派发过滤阈值（严格对齐 src/ai_agent/ump.py 中的 UMPConfig 单一真相源）
G3_MAX_BIAS_MA5_PCT = 12.0
G3_HIGH_TURNOVER_THRESHOLD = 0.25
G3_LONG_UPPER_SHADOW_CS = 0.35

# G4 复选龙头窗口与频次门槛
G4_LOOKBACK_DAYS = 10
G4_MIN_APPEAR_COUNT = 2

# G5 次日集合竞价冷静区间（%）
G5_OPEN_GAP_RANGE_PCT: Tuple[float, float] = (-1.5, 2.0)

# 年化交易日基准
ANNUAL_TRADING_DAYS = 242.0

# 6 组核心消融对照实验配置说明
MAIN_EXPERIMENT_SPECS: List[Dict[str, Any]] = [
    {
        "group_id": "G0",
        "label": "G0: Top1 + 固定T+3（基准）",
        "track": "fixed_short",
        "use_regime_gate": False,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "G1",
        "label": "G1: Top1 + Hybrid主升",
        "track": "trend_ride",
        "use_regime_gate": False,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "G2",
        "label": "G2: G1 + 五大宽基红灯空仓",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "G3",
        "label": "G3: G2 + 过滤乖离>12%/高换手派发",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": True,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "G4",
        "label": "G4: G3 + 近10日复选龙头(>=2次)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": True,
        "g3_top1_only": False,
        "use_g4_recurring": True,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "G5",
        "label": "G5: G4 + 次日开盘冷静区[-1.5%,+2.0%]",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": True,
        "g3_top1_only": False,
        "use_g4_recurring": True,
        "open_gap_range_pct": G5_OPEN_GAP_RANGE_PCT,
    },
]

# 附加敏感性与边界诊断对照（不与 G0~G5 混淆，专用于过拟合检验与数据缺口剖析）
DIAGNOSTIC_EXPERIMENT_SPECS: List[Dict[str, Any]] = [
    {
        "group_id": "D_G0_PURE_T3",
        "label": "诊断: 纯持有固定T+3（无-5%硬止损基准）",
        "track": "pure_t3",
        "use_regime_gate": False,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "D_G2_RAW_MA",
        "label": "诊断: G2(未剔除<20根K线宽基伪MA20旧口径)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_raw_immature_regime": True,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "D_G3_STRICT",
        "label": "诊断: G3仅拦截原Top1(不顺延Top2)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": True,
        "g3_top1_only": True,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "D_G2_EW_PROXY",
        "label": "诊断: G2(缺满20日宽基期用纯主板等权MA20代理补齐)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_proxy_regime_when_missing": True,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "D_G4_NO_G3",
        "label": "诊断: G2 + 复选龙头(跳过G3乖离派发过滤)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": False,
        "g3_top1_only": False,
        "use_g4_recurring": True,
        "open_gap_range_pct": None,
    },
    {
        "group_id": "D_G3_CALM_GAP",
        "label": "诊断: G3 + 次日开盘冷静区(跳过G4复选)",
        "track": "trend_ride",
        "use_regime_gate": True,
        "use_g3_filter": True,
        "g3_top1_only": False,
        "use_g4_recurring": False,
        "open_gap_range_pct": G5_OPEN_GAP_RANGE_PCT,
    },
]


def load_offline_float_shares_map(cache_dir: Path) -> Dict[str, float]:
    """纯离线加载本地缓存的流通股本映射（按日期升序合并，绝不触发外网请求）。"""
    adata_dir = Path(cache_dir) / "adata"
    if not adata_dir.exists():
        return {}
    merged: Dict[str, float] = {}
    for p in sorted(adata_dir.glob("*/float_shares_map.parquet")):
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        if df.empty or "symbol" not in df.columns or "float_shares" not in df.columns:
            continue
        for sym, fs in zip(df["symbol"].astype(str), df["float_shares"]):
            if pd.notna(fs) and float(fs) > 0.0:
                merged[sym] = float(fs)
    return merged


def load_complete_trading_dates(
    bars_df: pd.DataFrame,
    min_coverage_ratio: float = 0.70,
) -> List[str]:
    """从日线表提取有效标的覆盖率 >= 70% 的完整交易日列表（升序 YYYY-MM-DD），剔除残缺首日。"""
    if bars_df is None or bars_df.empty:
        return []
    dt_counts = bars_df.groupby("dt")["symbol"].nunique().sort_index()
    max_cnt = int(dt_counts.max())
    min_req = max(1, int(max_cnt * float(min_coverage_ratio)))
    return [
        pd.Timestamp(dt).strftime("%Y-%m-%d")
        for dt, cnt in dt_counts.items()
        if int(cnt) >= min_req
    ]


def find_incomplete_trading_dates(
    bars_df: pd.DataFrame,
    min_coverage_ratio: float = 0.70,
) -> List[Dict[str, Any]]:
    """返回日线表中因标的覆盖率不足而被剔除的残缺交易日明细（升序）。"""
    if bars_df is None or bars_df.empty:
        return []
    dt_counts = bars_df.groupby("dt")["symbol"].nunique().sort_index()
    max_cnt = int(dt_counts.max())
    min_req = max(1, int(max_cnt * float(min_coverage_ratio)))
    return [
        {"date": pd.Timestamp(dt).strftime("%Y-%m-%d"), "symbol_count": int(cnt)}
        for dt, cnt in dt_counts.items()
        if int(cnt) < min_req
    ]


def split_walk_forward_windows(
    complete_dates: Sequence[str],
    warmup_days: int = 60,
) -> Dict[str, List[str]]:
    """按前 warmup_days 预热、剩余完整交易日平分 IS（前半段）与 OOS（后半段）切分样本窗。"""
    dates = list(complete_dates)
    if len(dates) <= warmup_days + 2:
        raise ValueError(f"完整交易日不足以预留 {warmup_days} 日预热: total={len(dates)}")
    warmup = dates[:warmup_days]
    eval_dates = dates[warmup_days:]
    mid = len(eval_dates) // 2
    return {
        "warmup_dates": warmup,
        "eval_dates": eval_dates,
        "is_dates": eval_dates[:mid],
        "oos_dates": eval_dates[mid:],
    }


def _safe_finite_float(raw_val: Any) -> float | None:
    """安全将任意输入转换为有限浮点数，非法字符串/NaN/Inf 统一返回 None。"""
    if raw_val is None:
        return None
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _normalize_turnover_ratio(raw_val: Any) -> float | None:
    """将换手率统一转换为小数口径（如 0.25 表示 25%）。"""
    v = _safe_finite_float(raw_val)
    if v is None or v < 0.0:
        return None
    return v / 100.0 if v > 1.5 else v


def is_g3_risk_filtered_out(cand: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """
    判定候选股是否命中 G3 过滤规则（严格对齐 UMPConfig 单一真相源）：
    1. MA5 乖离率 > 12.0%；
    2. 当日换手率 > 25% 且（收阴 pct_chg_1d < 0 或长上影 close_strength < 0.35）。
    返回 (是否应过滤剔除, 命中原因列表)。
    """
    reasons: List[str] = []
    bias5 = _safe_finite_float(cand.get("bias_ma5_pct"))
    if bias5 is not None and bias5 > G3_MAX_BIAS_MA5_PCT:
        reasons.append(f"bias_ma5={bias5:.2f}%>{G3_MAX_BIAS_MA5_PCT:.0f}%")

    turn_ratio = _normalize_turnover_ratio(cand.get("latest_turnover"))
    pct_1d = _safe_finite_float(cand.get("pct_chg_1d"))
    cs = _safe_finite_float(cand.get("close_strength"))
    if turn_ratio is not None and turn_ratio > G3_HIGH_TURNOVER_THRESHOLD:
        is_neg = pct_1d is not None and pct_1d < 0.0
        is_shadow = cs is not None and cs < G3_LONG_UPPER_SHADOW_CS
        if is_neg or is_shadow:
            tag = "收阴" if is_neg else "长上影"
            reasons.append(f"turnover={turn_ratio*100:.1f}%>25%且{tag}")

    return (len(reasons) > 0), reasons


def _ensure_sorted_bars(df: pd.DataFrame) -> pd.DataFrame:
    """确保日线表严格按 (symbol, dt) 升序排列，防止调用方传入乱序行情导致动量/缠论算错。"""
    if df.empty or len(df) <= 1:
        return df
    sym_s = df["symbol"]
    dt_s = df["dt"]
    # 若 symbol 非单调增，或同一 symbol 组内存在 dt 倒序，则重排
    sym_vals = sym_s.to_numpy()
    dt_vals = dt_s.to_numpy()
    same_sym = sym_vals[1:] == sym_vals[:-1]
    dt_out_of_order = bool(np.any(same_sym & (dt_vals[1:] < dt_vals[:-1])))
    if (not sym_s.is_monotonic_increasing) or dt_out_of_order:
        return df.sort_values(["symbol", "dt"], ascending=True).reset_index(drop=True)
    return df


def screen_single_day_offline(
    bars_df: pd.DataFrame,
    as_of_date: str,
    stock_names: Mapping[str, str],
    float_shares_map: Mapping[str, float],
    base_filter_cfg: BaseFilterConfig,
    risk_cfg: SmallCapRiskConfig,
    stage2_top_n: int = 80,
    final_top_n: int = 20,
) -> Dict[str, Any]:
    """
    严格按 dt <= as_of_date 截断，100% 复用现有生产模块执行纯离线单日选股漏斗：
    Stage 0 横截面动量 -> Stage 1 激进硬过滤 -> Stage 2 归一化 CYQ 初筛 Top 80
    -> Stage 3 czsc==1.0.2 多周期右侧强结构 + 四维权重合成 + 2 万元整手校验 -> Top 20。
    """
    t0 = time.perf_counter()
    cutoff_ts = pd.Timestamp(f"{str(as_of_date).strip()[:10]} 23:59:59")
    day_bars = _ensure_sorted_bars(bars_df.loc[bars_df["dt"] <= cutoff_ts])
    if day_bars.empty:
        return {
            "as_of_date": as_of_date,
            "funnel_stats": {"universe_total": 0, "stage1_passed": 0, "stage2_shortlist": 0, "top_n": 0},
            "candidates": [],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    fs_dict = dict(float_shares_map)
    names_dict = dict(stock_names)

    from dataclasses import replace

    # 旧 V1 消融引擎严格锁定在 v1_legacy 口径，确保历史 V1 基线对照报告 100% 可复现不漂移
    v1_filter_cfg = replace(base_filter_cfg, strategy_version="v1_legacy", enable_v2_trend_gate=False)
    mom_df = compute_cross_section_momentum(
        daily_df=day_bars,
        as_of_date=as_of_date,
        hot_concept_map={},
        money_flow_map={},
        float_shares_map=fs_dict,
        hot_signal_map={},
        scoring_mode="v1_legacy",
    )
    stage1 = run_base_universe_filter(
        bars_df=day_bars,
        stock_names=names_dict,
        lifting_df=pd.DataFrame(),
        config=v1_filter_cfg,
        lifting_status="skipped_offline",
        momentum_df=mom_df,
        float_shares_map=fs_dict,
    )
    stage2_list = screen_universe_factors(
        bars_df=day_bars,
        symbols=stage1.passed_symbols,
        top_n=int(stage2_top_n),
        as_of_date=as_of_date,
        momentum_df=mom_df,
        hot_concept_map={},
        money_flow_map={},
        float_shares_map=fs_dict,
        hot_signal_map={},
        risk_cfg=risk_cfg,
        scoring_mode="v1_legacy",
    )

    stage2_syms = {r.symbol for r in stage2_list}
    sub_df = day_bars.loc[day_bars["symbol"].isin(stage2_syms)]
    sub_groups = {str(sym): grp for sym, grp in sub_df.groupby("symbol", sort=False)}

    scored_items: List[Dict[str, Any]] = []
    for fac in stage2_list:
        sym_df = sub_groups.get(fac.symbol)
        if sym_df is None or sym_df.empty:
            continue
        pos_plan = calculate_single_stock_position(fac.latest_close, risk_cfg=risk_cfg)
        if pos_plan.shares < 100:
            continue
        czsc_res = analyze_multi_period(sym_df, bars_60m_df=None, use_weekly_fallback=True)
        final_score = compute_final_aggressive_score(
            momentum_gene_score=fac.momentum_gene_score,
            flow_resonance_score=fac.flow_resonance_score,
            czsc_score=czsc_res.czsc_score,
            cyq_score=fac.cyq.cyq_score,
        )
        base_m = stage1.metrics_by_symbol.get(fac.symbol, {})
        scored_items.append(
            {
                "symbol": fac.symbol,
                "name": base_m.get("name") or names_dict.get(fac.symbol) or fac.symbol,
                "latest_date": fac.latest_date,
                "latest_close": fac.latest_close,
                "pct_chg_1d": fac.pct_chg_1d,
                "bias_ma5_pct": fac.bias_ma5_pct,
                "avg_amplitude_20d": fac.avg_amplitude_20d,
                "avg_turnover_5d": fac.avg_turnover_5d,
                "latest_turnover": fac.latest_turnover,
                "close_strength": fac.close_strength,
                "rps_5": fac.rps_5,
                "rps_20": fac.rps_20,
                "vol_ratio_5_20": fac.vol_ratio_5_20,
                "limit_up_count_20d": fac.limit_up_count_20d,
                "final_score": final_score,
                "momentum_gene_score": fac.momentum_gene_score,
                "flow_resonance_score": fac.flow_resonance_score,
                "czsc_score": czsc_res.czsc_score,
                "cyq_score": fac.cyq.cyq_score,
                "planned_shares": pos_plan.shares,
                "capital_utilization_pct": pos_plan.capital_utilization_pct,
            }
        )

    scored_items.sort(
        key=lambda x: (
            x["final_score"],
            x["momentum_gene_score"],
            x["flow_resonance_score"],
            x["rps_20"],
        ),
        reverse=True,
    )
    top_cands = scored_items[: max(1, int(final_top_n))]
    for rank, item in enumerate(top_cands, start=1):
        item["rank"] = rank

    return {
        "as_of_date": as_of_date,
        "funnel_stats": {
            "universe_total": int(day_bars["symbol"].nunique()),
            "stage1_passed": len(stage1.passed_symbols),
            "stage2_shortlist": len(stage2_list),
            "stage3_scored": len(scored_items),
            "top_n": len(top_cands),
        },
        "candidates": top_cands,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# 多进程 worker 进程内只读共享状态（防止每个任务重复传输 74 万行 DataFrame）
_WORKER_STATE: Dict[str, Any] = {}


def _init_screening_worker(
    daily_bars_dir: str,
    stock_names: Dict[str, str],
    float_shares_map: Dict[str, float],
    base_filter_dict: Dict[str, Any],
    risk_cfg_dict: Dict[str, Any],
) -> None:
    """初始化只读行情工作进程（仅启动时读一次 Parquet）。"""
    store = ParquetDuckDBStore(Path(daily_bars_dir))
    all_bars = store.query_daily_bars(include_turnover_rate=True)
    _WORKER_STATE["bars_df"] = all_bars
    _WORKER_STATE["stock_names"] = stock_names
    _WORKER_STATE["float_shares_map"] = float_shares_map
    _WORKER_STATE["base_filter_cfg"] = BaseFilterConfig(**base_filter_dict)
    _WORKER_STATE["risk_cfg"] = SmallCapRiskConfig(**risk_cfg_dict)


def _worker_screen_one_day(as_of_date: str) -> Dict[str, Any]:
    """工作进程执行单日零未来函数离线选股。"""
    return screen_single_day_offline(
        bars_df=_WORKER_STATE["bars_df"],
        as_of_date=as_of_date,
        stock_names=_WORKER_STATE["stock_names"],
        float_shares_map=_WORKER_STATE["float_shares_map"],
        base_filter_cfg=_WORKER_STATE["base_filter_cfg"],
        risk_cfg=_WORKER_STATE["risk_cfg"],
        stage2_top_n=80,
        final_top_n=20,
    )


def compute_equal_weight_market_series(
    bars_df: pd.DataFrame,
    complete_dates: Sequence[str],
    mainboard_only: bool = True,
) -> pd.DataFrame:
    """
    纯离线零未来函数计算全主板等权合成基准指数（含日收益率、累计净值、MA20 与站上 MA20 宽广度占比），
    作为本地宽基指数缺失期（2026-03-05 ~ 2026-08-06）的诊断参考与全周期主板等权基准。
    默认过滤仅保留沪深主板（sh_main / sz_main），自动剔除 Parquet 中混存的少量创业板/非主板标的。
    """
    complete_set = {pd.Timestamp(d) for d in complete_dates}
    work = bars_df.loc[bars_df["dt"].isin(complete_set), ["symbol", "dt", "close"]].copy()
    if mainboard_only and not work.empty:
        main_syms = {
            str(sym)
            for sym in work["symbol"].unique()
            if classify_stock_board(str(sym)) in ("sh_main", "sz_main")
        }
        work = work.loc[work["symbol"].isin(main_syms)].copy()
    work = work.sort_values(["symbol", "dt"]).reset_index(drop=True)
    work["ret"] = work.groupby("symbol", sort=False)["close"].pct_change()
    work["ma20"] = work.groupby("symbol", sort=False)["close"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    work["above_ma20"] = (work["close"] >= work["ma20"]).astype(float)
    work.loc[work["ma20"].isna(), "above_ma20"] = np.nan

    daily = work.groupby("dt", sort=True).agg(
        symbol_count=("symbol", "nunique"),
        ew_ret=("ret", "mean"),
        breadth_above_ma20=("above_ma20", "mean"),
    )
    daily["ew_ret"] = daily["ew_ret"].fillna(0.0)
    daily["ew_nav"] = (1.0 + daily["ew_ret"]).cumprod()
    daily["ew_ma20"] = daily["ew_nav"].rolling(20, min_periods=20).mean()
    daily["ew_above_ma20"] = daily["ew_nav"] >= daily["ew_ma20"]
    # 代理红灯判定：等权合成指数跌破 MA20 且全主板站上 MA20 个股占比 < 35%
    daily["proxy_is_weak"] = (~daily["ew_above_ma20"]) & (daily["breadth_above_ma20"] < 0.35)
    daily["dt_str"] = daily.index.strftime("%Y-%m-%d")
    return daily.reset_index(drop=True)


def evaluate_strict_ma20_regime(
    bstore: BenchmarkStore,
    as_of_date: str,
    min_valid_indices: int = 2,
    min_bars_for_ma20: int = MIN_MA20_BARS,
) -> Dict[str, Any]:
    """
    复用 market_regime.compute_market_regime_offline，按严格零污染真 MA20 口径评估大盘体制：
    - 仅允许有效日 K 线 >= min_bars_for_ma20（默认 20 根）的宽基指数参与 MA20 站上统计，
      彻底杜绝仅有 1~19 根 K 线时将 MA1==close 错判为绿灯或用 MA6~MA17 伪均线判红灯；
    - 当满 20 日有效宽基数 < min_valid_indices 时，strict 主口径安全降级为 available=False；
    - 同步保留 raw_available / raw_level / raw_color（原始未过滤 <20 根 K 线口径）专供诊断对照。
    """
    # 1. 严格主口径直接复用生产端 min_bars_for_ma20 硬校验（默认 >= 20 根有效日线）
    strict_reg = compute_market_regime_offline(
        bstore,
        as_of_date=as_of_date,
        min_valid_indices=1,
        min_bars_for_ma20=min_bars_for_ma20,
    )
    # 2. 旧口径（min_bars_for_ma20=1）仅专供 D_G2_RAW_MA 诊断对照
    raw_reg = compute_market_regime_offline(
        bstore,
        as_of_date=as_of_date,
        min_valid_indices=1,
        min_bars_for_ma20=1,
    )
    if raw_reg is None and strict_reg is None:
        return {
            "available": False,
            "level": None,
            "color": None,
            "above_ma20_count": 0,
            "valid_indices": 0,
            "min_bars_count": 0,
            "full_ma20_ready": False,
            "ready_ma20_indices": 0,
            "raw_available": False,
            "raw_level": None,
            "raw_color": None,
            "raw_above_ma20_count": 0,
            "raw_valid_indices": 0,
        }

    ok_raw = [
        it for it in ((raw_reg or {}).get("indices") or []) if it.get("status") == "ok"
    ]
    raw_valid = len(ok_raw)
    raw_avail = raw_valid >= max(1, int(min_valid_indices))
    ok_bars = [int(it.get("bars_count") or 0) for it in ok_raw]
    min_bars = min(ok_bars) if ok_bars else 0

    ready_valid = int((strict_reg or {}).get("valid_indices") or 0)
    ready_above = int((strict_reg or {}).get("above_ma20_count") or 0)
    strict_avail = strict_reg is not None and ready_valid >= max(1, int(min_valid_indices))
    strict_level = strict_reg.get("level") if strict_avail else None
    strict_color = strict_reg.get("color") if strict_avail else None

    return {
        "available": strict_avail,
        "level": strict_level,
        "color": strict_color,
        "above_ma20_count": ready_above if strict_avail else 0,
        "valid_indices": ready_valid if strict_avail else 0,
        "min_bars_count": min_bars,
        "full_ma20_ready": bool(ready_valid == len(BROAD_INDEX_BENCHMARKS)),
        "ready_ma20_indices": ready_valid,
        "raw_available": raw_avail,
        "raw_level": (raw_reg or {}).get("level") if raw_avail else None,
        "raw_color": (raw_reg or {}).get("color") if raw_avail else None,
        "raw_above_ma20_count": int((raw_reg or {}).get("above_ma20_count") or 0) if raw_avail else 0,
        "raw_valid_indices": raw_valid if raw_avail else 0,
    }


def _collect_benchmark_coverage(bstore: BenchmarkStore) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """扫描本地五大宽基 Parquet 的实际覆盖区间与满 MIN_MA20_BARS 日起算日期。"""
    bench_coverage: Dict[str, Dict[str, Any]] = {}
    ma20_ready_dates: List[str] = []
    for sym, cname in BROAD_INDEX_BENCHMARKS:
        bdf = bstore.load_bars(sym)
        if bdf.empty:
            bench_coverage[sym] = {
                "name": cname,
                "rows": 0,
                "min_date": None,
                "max_date": None,
                "ma20_ready_date": None,
            }
        else:
            bdf = bdf.sort_values("dt").drop_duplicates(subset=["dt"], keep="last").reset_index(drop=True)
            ready_dt = (
                pd.Timestamp(bdf["dt"].iloc[MIN_MA20_BARS - 1]).strftime("%Y-%m-%d")
                if len(bdf) >= MIN_MA20_BARS
                else None
            )
            if ready_dt:
                ma20_ready_dates.append(ready_dt)
            bench_coverage[sym] = {
                "name": cname,
                "rows": int(len(bdf)),
                "min_date": pd.Timestamp(bdf["dt"].min()).strftime("%Y-%m-%d"),
                "max_date": pd.Timestamp(bdf["dt"].max()).strftime("%Y-%m-%d"),
                "ma20_ready_date": ready_dt,
            }
    return bench_coverage, ma20_ready_dates


def _cache_matches_request(
    cached: Mapping[str, Any],
    warmup_days: int,
    expected_complete_dates: Sequence[str],
    expected_benchmark_coverage: Mapping[str, Any] | None = None,
) -> bool:
    """校验磁盘快照缓存的 schema 版本、预热天数、行情截止日期与宽基覆盖指纹，防静默命中旧缓存。"""
    meta = cached.get("meta")
    if not isinstance(meta, Mapping):
        return False
    if meta.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
        return False
    if int(meta.get("warmup_days") or -1) != int(warmup_days):
        return False
    cached_dates = cached.get("complete_dates")
    if not isinstance(cached_dates, list) or list(cached_dates) != list(expected_complete_dates):
        return False
    if expected_benchmark_coverage is not None:
        if meta.get("benchmark_coverage") != dict(expected_benchmark_coverage):
            return False
    return True


def run_walk_forward_screening(
    settings: AppSettings | None = None,
    warmup_days: int = 60,
    max_workers: int = 6,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """
    对预热后的全部完整交易日执行逐日 dt <= T 零未来函数离线选股与大盘体制评估。
    支持将每日 Top 20 快照缓存至指定独立 JSON 文件（绝不触碰 app.db），并自带参数/版本/宽基覆盖指纹校验。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)

    all_bars = pstore.query_daily_bars(include_turnover_rate=True)
    complete_dates = load_complete_trading_dates(all_bars, min_coverage_ratio=0.70)
    incomplete_dates = find_incomplete_trading_dates(all_bars, min_coverage_ratio=0.70)
    current_bench_coverage, current_ma20_ready_dates = _collect_benchmark_coverage(bstore)

    if cache_path is not None and cache_path.exists() and not force_recompute:
        try:
            cached_payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if _cache_matches_request(cached_payload, warmup_days=warmup_days, expected_complete_dates=complete_dates):
                cached_meta = cached_payload.get("meta")
                if isinstance(cached_meta, dict) and "incomplete_dates" not in cached_meta:
                    cached_meta["incomplete_dates"] = incomplete_dates
                # 若五大宽基 Parquet 覆盖范围已更新（如补齐历史宽基），复用个股选股快照并原地刷新大盘体制
                if isinstance(cached_meta, dict) and cached_meta.get("benchmark_coverage") != current_bench_coverage:
                    cached_snaps = cached_payload.get("daily_snapshots") or {}
                    cached_eval_dates = (cached_payload.get("windows") or {}).get("eval_dates") or sorted(cached_snaps.keys())
                    refreshed_regimes: Dict[str, Dict[str, Any]] = {}
                    for dt in cached_eval_dates:
                        reg = evaluate_strict_ma20_regime(
                            bstore,
                            as_of_date=dt,
                            min_valid_indices=2,
                            min_bars_for_ma20=MIN_MA20_BARS,
                        )
                        refreshed_regimes[dt] = reg
                        if dt in cached_snaps and isinstance(cached_snaps[dt], dict):
                            cached_snaps[dt]["market_regime"] = reg
                    cached_meta["benchmark_coverage"] = current_bench_coverage
                    cached_meta["strict_ma20_start_date"] = next(
                        (dt for dt in cached_eval_dates if refreshed_regimes[dt]["available"]),
                        None,
                    )
                    cached_meta["full_5idx_ma20_start_date"] = (
                        max(current_ma20_ready_dates)
                        if len(current_ma20_ready_dates) == len(BROAD_INDEX_BENCHMARKS)
                        else None
                    )
                    cache_path.write_text(json.dumps(cached_payload, ensure_ascii=False), encoding="utf-8")
                return cached_payload
        except Exception:
            pass

    windows = split_walk_forward_windows(complete_dates, warmup_days=warmup_days)
    eval_dates = windows["eval_dates"]

    stock_names = _load_latest_cached_stock_names(cfg.cache_dir)
    float_shares_map = load_offline_float_shares_map(cfg.cache_dir)
    base_filter_cfg = BaseFilterConfig.from_settings(cfg)
    risk_cfg = cfg.small_cap_risk

    all_syms = all_bars["symbol"].unique().tolist()
    mainboard_syms_cnt = sum(1 for s in all_syms if classify_stock_board(str(s)) in ("sh_main", "sz_main"))
    non_mainboard_syms_cnt = len(all_syms) - mainboard_syms_cnt

    # 计算纯主板等权基准与代理体制（严格剔除创业板/非主板股，严格零前视按日聚合）
    ew_df = compute_equal_weight_market_series(all_bars, complete_dates, mainboard_only=True)
    ew_by_date: Dict[str, Dict[str, Any]] = {}
    for row in ew_df.itertuples(index=False):
        ew_by_date[str(row.dt_str)] = {
            "symbol_count": int(row.symbol_count),
            "ew_ret": round(float(row.ew_ret), 6),
            "ew_nav": round(float(row.ew_nav), 6),
            "breadth_above_ma20": (
                round(float(row.breadth_above_ma20), 4)
                if pd.notna(row.breadth_above_ma20)
                else None
            ),
            "ew_above_ma20": bool(row.ew_above_ma20) if pd.notna(row.ew_ma20) else None,
            "proxy_is_weak": bool(row.proxy_is_weak) if pd.notna(row.ew_ma20) else False,
        }

    # 逐日计算本地五大宽基离线大盘体制（严格 dt <= T 且 bars_count >= 20 零伪 MA20 污染）
    regime_by_date: Dict[str, Dict[str, Any]] = {}
    for dt in eval_dates:
        regime_by_date[dt] = evaluate_strict_ma20_regime(
            bstore,
            as_of_date=dt,
            min_valid_indices=2,
            min_bars_for_ma20=MIN_MA20_BARS,
        )

    # 多进程并行执行逐日纯离线选股漏斗（每日完全独立、按 dt <= T 物理截断）
    eff_workers = max(1, min(int(max_workers), len(eval_dates)))
    daily_results: List[Dict[str, Any]] = []
    if eff_workers == 1:
        for dt in eval_dates:
            daily_results.append(
                screen_single_day_offline(
                    bars_df=all_bars,
                    as_of_date=dt,
                    stock_names=stock_names,
                    float_shares_map=float_shares_map,
                    base_filter_cfg=base_filter_cfg,
                    risk_cfg=risk_cfg,
                    stage2_top_n=80,
                    final_top_n=20,
                )
            )
    else:
        bf_dict = {
            "universe_mode": base_filter_cfg.universe_mode,
            "exclude_st": base_filter_cfg.exclude_st,
            "allow_chinext": base_filter_cfg.allow_chinext,
            "allow_star": base_filter_cfg.allow_star,
            "allow_bse": base_filter_cfg.allow_bse,
            "min_listing_bars": base_filter_cfg.min_listing_bars,
            "max_stale_calendar_days": base_filter_cfg.max_stale_calendar_days,
            "max_stock_price": base_filter_cfg.max_stock_price,
            "min_avg_amplitude_20d": base_filter_cfg.min_avg_amplitude_20d,
            "min_avg_turnover_5d": base_filter_cfg.min_avg_turnover_5d,
            "min_single_day_gain_20d": base_filter_cfg.min_single_day_gain_20d,
            "min_median_amount_20d": base_filter_cfg.min_median_amount_20d,
            "exclude_one_word_low_vol_limit_up": base_filter_cfg.exclude_one_word_low_vol_limit_up,
            "max_lifting_ratio_pct": base_filter_cfg.max_lifting_ratio_pct,
            "min_tdx_safe_score": base_filter_cfg.min_tdx_safe_score,
        }
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_screening_worker,
            initargs=(
                str(cfg.daily_bars_dir),
                stock_names,
                float_shares_map,
                bf_dict,
                risk_cfg.model_dump(),
            ),
        ) as pool:
            daily_results = list(pool.map(_worker_screen_one_day, eval_dates))

    # 合并为按日期升序排列的每日快照
    daily_snapshots: Dict[str, Dict[str, Any]] = {}
    for res in daily_results:
        dt = str(res["as_of_date"])
        res["market_regime"] = regime_by_date[dt]
        res["ew_market"] = ew_by_date.get(dt, {})
        daily_snapshots[dt] = res

    # 记录五大宽基实际本地覆盖元数据
    bench_coverage, ma20_ready_dates = current_bench_coverage, current_ma20_ready_dates

    strict_ma20_start = next((dt for dt in eval_dates if regime_by_date[dt]["available"]), None)
    full_5idx_ma20_start = max(ma20_ready_dates) if len(ma20_ready_dates) == len(BROAD_INDEX_BENCHMARKS) else None

    payload: Dict[str, Any] = {
        "meta": {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "warmup_days": int(warmup_days),
            "complete_dates_count": len(complete_dates),
            "incomplete_dates": incomplete_dates,
            "warmup_range": [windows["warmup_dates"][0], windows["warmup_dates"][-1]],
            "eval_dates_count": len(eval_dates),
            "eval_range": [eval_dates[0], eval_dates[-1]],
            "is_dates_count": len(windows["is_dates"]),
            "is_range": [windows["is_dates"][0], windows["is_dates"][-1]],
            "oos_dates_count": len(windows["oos_dates"]),
            "oos_range": [windows["oos_dates"][0], windows["oos_dates"][-1]],
            "total_parquet_symbols": len(all_syms),
            "mainboard_symbols_count": mainboard_syms_cnt,
            "excluded_non_mainboard_count": non_mainboard_syms_cnt,
            "float_shares_coverage": len(float_shares_map),
            "strict_ma20_min_bars": MIN_MA20_BARS,
            "strict_ma20_start_date": strict_ma20_start,
            "full_5idx_ma20_start_date": full_5idx_ma20_start,
            "benchmark_coverage": bench_coverage,
            "screening_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "complete_dates": complete_dates,
        "windows": windows,
        "ew_by_date": ew_by_date,
        "daily_snapshots": daily_snapshots,
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    return payload


def annotate_rolling_appear_10d(
    daily_snapshots: Mapping[str, Mapping[str, Any]],
    eval_dates: Sequence[str],
    lookback_days: int = G4_LOOKBACK_DAYS,
) -> Dict[str, Dict[str, int]]:
    """
    严格零未来函数计算每个交易日 T（下标 i）时，各股票在 [max(0, i-9), i]
    近 lookback_days 个选股日内入选原始 Top 20 的次数（仅使用 <= T 的历史榜单）。
    返回 {as_of_date: {symbol: appear_10d}}。
    """
    ordered_dates = list(eval_dates)
    sym_date_idxs: Dict[str, List[int]] = {}
    appear_map: Dict[str, Dict[str, int]] = {}

    for idx, dt in enumerate(ordered_dates):
        snap = daily_snapshots.get(dt) or {}
        cands = snap.get("candidates") or []
        for c in cands:
            sym = str(c["symbol"])
            sym_date_idxs.setdefault(sym, []).append(idx)

        lo = max(0, idx - int(lookback_days) + 1)
        day_counts: Dict[str, int] = {}
        for c in cands:
            sym = str(c["symbol"])
            day_counts[sym] = sum(1 for x in sym_date_idxs.get(sym, []) if lo <= x <= idx)
        appear_map[dt] = day_counts

    return appear_map


def select_daily_top1_for_spec(
    spec: Mapping[str, Any],
    daily_snapshots: Mapping[str, Mapping[str, Any]],
    appear_10d_map: Mapping[str, Mapping[str, int]],
    target_dates: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    按单个实验组规则，对 target_dates 逐日从原始 Top 20 中严格零前视锁定唯一 Top 1 买入信号。
    返回 (符合 portfolio_curve 契约的推荐记录列表, 每日门控/过滤诊断计数)。
    """
    use_regime_gate = bool(spec.get("use_regime_gate", False))
    use_raw_immature_regime = bool(spec.get("use_raw_immature_regime", False))
    use_proxy_when_missing = bool(spec.get("use_proxy_regime_when_missing", False))
    use_g3 = bool(spec.get("use_g3_filter", False))
    g3_top1_only = bool(spec.get("g3_top1_only", False))
    use_g4 = bool(spec.get("use_g4_recurring", False))

    recs: List[Dict[str, Any]] = []
    stats = {
        "total_signal_days": len(target_dates),
        "blocked_regime_red_days": 0,
        "blocked_proxy_red_days": 0,
        "blocked_g3_empty_days": 0,
        "blocked_g4_empty_days": 0,
        "empty_top20_days": 0,
        "generated_signal_days": 0,
        "g3_candidates_removed": 0,
        "g3_top1_replaced_days": 0,
    }

    rec_id_seq = 1
    for dt in target_dates:
        snap = daily_snapshots.get(dt) or {}
        raw_cands = list(snap.get("candidates") or [])
        if not raw_cands:
            stats["empty_top20_days"] += 1
            continue

        # 1. 大盘红灯弱市门控（主表一律使用满 20 根 K 线真实 MA20，诊断组可选 raw 旧口径或等权代理）
        if use_regime_gate:
            reg = snap.get("market_regime") or {}
            if use_raw_immature_regime:
                reg_avail = bool(reg.get("raw_available", reg.get("available", False)))
                reg_level = str(reg.get("raw_level") if "raw_level" in reg else (reg.get("level") or "")).lower()
            else:
                reg_avail = bool(reg.get("available", False))
                reg_level = str(reg.get("level") or "").lower()

            if reg_avail:
                if reg_level == "weak":
                    stats["blocked_regime_red_days"] += 1
                    continue
            elif use_proxy_when_missing:
                ew = snap.get("ew_market") or {}
                if bool(ew.get("proxy_is_weak", False)):
                    stats["blocked_proxy_red_days"] += 1
                    continue

        pool = list(raw_cands)

        # 2. G3：过滤 MA5 乖离 > 12% 与高换手(>25%)收阴/长上影派发
        if use_g3:
            if g3_top1_only:
                bad, _ = is_g3_risk_filtered_out(pool[0])
                if bad:
                    stats["g3_candidates_removed"] += 1
                    stats["blocked_g3_empty_days"] += 1
                    continue
                pool = [pool[0]]
            else:
                orig_top1_sym = str(pool[0]["symbol"])
                filtered_pool = []
                for c in pool:
                    bad, _ = is_g3_risk_filtered_out(c)
                    if bad:
                        stats["g3_candidates_removed"] += 1
                    else:
                        filtered_pool.append(c)
                if not filtered_pool:
                    stats["blocked_g3_empty_days"] += 1
                    continue
                if str(filtered_pool[0]["symbol"]) != orig_top1_sym:
                    stats["g3_top1_replaced_days"] += 1
                pool = filtered_pool

        # 3. G4：仅保留近 10 日入选原始 Top 20 >= 2 次的复选龙头，按得分取 Top 1
        if use_g4:
            day_appear = appear_10d_map.get(dt) or {}
            recurring_pool = [
                c for c in pool if int(day_appear.get(str(c["symbol"]), 0)) >= G4_MIN_APPEAR_COUNT
            ]
            if not recurring_pool:
                stats["blocked_g4_empty_days"] += 1
                continue
            pool = recurring_pool

        # 锁定当日唯一 Top 1（pool 保持 funnel.py 原始四维得分降序排序）
        top1 = pool[0]
        day_appear = appear_10d_map.get(dt) or {}
        recs.append(
            {
                "id": rec_id_seq,
                "as_of_date": dt,
                "symbol": str(top1["symbol"]),
                "stock_name": str(top1.get("name") or top1["symbol"]),
                "final_rating": "强烈看多",
                "ump_status": "pass",
                "quant_score": float(top1["final_score"]),
                "ref_close_price": float(top1["latest_close"]),
                "orig_rank": int(top1.get("rank") or 1),
                "appear_10d": int(day_appear.get(str(top1["symbol"]), 1)),
                "bias_ma5_pct": top1.get("bias_ma5_pct"),
                "latest_turnover": top1.get("latest_turnover"),
            }
        )
        rec_id_seq += 1
        stats["generated_signal_days"] += 1

    return recs, stats


def build_stock_bars_lookup(
    bars_df: pd.DataFrame,
    symbols: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """将涉及标的日线 DataFrame 构造成按日期升序排列的轻量字典列表，供高速退出模拟与盯市估值复用。"""
    sym_set = set(symbols)
    sub = bars_df.loc[bars_df["symbol"].isin(sym_set)].sort_values(["symbol", "dt"])
    out: Dict[str, List[Dict[str, Any]]] = {}
    for sym, grp in sub.groupby("symbol", sort=False):
        out[str(sym)] = [
            {
                "dt": pd.Timestamp(row.dt).strftime("%Y-%m-%d"),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
            }
            for row in grp.itertuples(index=False)
        ]
    return out


def _normalize_exit_reason_key(reason: str) -> str:
    """将退出原因中的动态价格数字归一化，完整保留 _gap_open / _ld_delayed / _ld_end_mtm 等风控事件后缀。"""
    raw = str(reason or "unknown").strip()
    if not raw:
        return "unknown"
    # 例: "hybrid_p2_trail(-10% from 19.30)" -> "hybrid_p2_trail(-10%)"
    norm = re.sub(r"\s+from\s+[0-9.]+", "", raw)
    # 例: "hybrid_p2_super_ma5_break(close<10.50)" / "hybrid_p2_ma10_break(10.10<10.50)" -> 去掉纯价格比较括号
    norm = re.sub(r"\((?:close)?[0-9.]+<[0-9.]+\)", "", norm)
    return norm


def _is_open_price_exit_reason(reason: str) -> bool:
    """判定该退出事件是否以开盘价成交（兼容 (+5%) 等后缀，避免漏判 profit_floor_gap_open(+5%)）。"""
    low = str(reason or "").lower()
    return ("gap_open" in low) or ("delayed" in low)


def _settle_limit_down_at_window_end(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_date: str,
    entry_price: float,
    shares: int,
    risk_cfg: SmallCapRiskConfig,
    reason_prefix: str,
    phase2_activated: bool = False,
    horizon_days: int | None = None,
) -> Dict[str, Any]:
    """
    当已 T+1 实盘买入的持仓在后续触发止损/到期却连续一字跌停至评估窗口末尾仍未开板时，
    严禁将其静默丢弃为 pending_future_bars（避免未来函数吞亏损），而按窗口最后交易日收盘跌停价做期末盯市结算。
    """
    end_idx = len(future_bars) - 1
    end_bar = future_bars[end_idx]
    prev_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
    exit_price = _apply_sell_slippage(float(end_bar["close"]), prev_c, float(risk_cfg.slippage_pct))
    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=risk_cfg,
        shares=shares,
    )
    out: Dict[str, Any] = {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": str(end_bar["dt"]),
        "exit_price": round(exit_price, 4),
        "hold_days": len(future_bars),
        "planned_shares": shares,
        "phase2_activated": phase2_activated,
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "exit_reason": f"{reason_prefix}_ld_end_mtm",
        "is_win": float(trade_res["net_return_pct"]) > 0.0,
    }
    if horizon_days is not None:
        out["horizon_days"] = int(horizon_days)
    return out


def _evaluate_signal_fixed_t3(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    next_market_date: str | None,
    risk_cfg: SmallCapRiskConfig,
    open_gap_range_pct: Tuple[float, float] | None = None,
    enable_hard_stop: bool = True,
) -> Dict[str, Any]:
    """
    复用 evaluator._simulate_short_term_exit 核算固定 T+3 交易明细：
    - 严格校验次日停牌（future_bars[0]["dt"] != next_market_date -> 踏空跳过）；
    - 严格跳过 T+1 一字涨停；
    - 严格遵守 A 股 T+1（至少需 2 个未来交易日方可次日买入并在后续日退出；当窗口末尾仅剩 2 日时按期末收盘盯市结算，不丢弃已入场交易）；
    - 若已买入后遇连续一字跌停至窗口末尾未开板，按期末跌停价真实盯市结算，杜绝未来函数吞亏损。
    """
    if not future_bars or next_market_date is None:
        return {"status": "pending_future_bars", "note": "无次交易日行情"}

    b1 = future_bars[0]
    if str(b1["dt"]) != next_market_date:
        return {
            "status": "untradable_suspended",
            "entry_date": next_market_date,
            "note": f"次交易日 {next_market_date} 停牌（下根K线 {b1['dt']}），踏空跳过",
        }

    if is_one_word_limit_up(
        t0_close=t0_close,
        t1_open=b1["open"],
        t1_high=b1["high"],
        t1_low=b1["low"],
        t1_close=b1["close"],
    ):
        return {
            "status": "untradable_limit_up",
            "entry_date": str(b1["dt"]),
            "entry_price": round(float(b1["open"]), 4),
            "note": f"次日 {b1['dt']} 一字涨停不可成交",
        }

    raw_open = float(b1["open"])
    if open_gap_range_pct is not None and t0_close > 0.0:
        gap_pct = (raw_open - float(t0_close)) / float(t0_close) * 100.0
        if gap_pct < open_gap_range_pct[0] or gap_pct > open_gap_range_pct[1]:
            return {
                "status": "skipped_open_gap",
                "entry_date": str(b1["dt"]),
                "entry_price": round(raw_open, 4),
                "open_gap_pct": round(gap_pct, 3),
                "note": f"次日开盘 {gap_pct:+.2f}% 超出冷静区",
            }

    if len(future_bars) < 2:
        return {
            "status": "pending_future_bars",
            "entry_date": str(b1["dt"]),
            "entry_price": round(raw_open, 4),
            "note": "次日已是评估区间最后交易日，无法满足 T+1 卖出约束，不开新仓",
        }

    eff_slip = float(risk_cfg.slippage_pct)
    buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
    entry_price = apply_execution_slippage(raw_open, "buy", eff_slip, limit_up_price=buy_limit_up)
    pos = calculate_single_stock_position(entry_price, risk_cfg)
    if pos.shares < 100:
        return {
            "status": "unaffordable_capital",
            "entry_date": str(b1["dt"]),
            "entry_price": round(entry_price, 4),
            "note": "买 1 手超出当前账户权益",
        }

    eff_horizon = min(3, len(future_bars))
    if enable_hard_stop:
        sim = _simulate_short_term_exit(
            future_bars=future_bars,
            t0_close=t0_close,
            entry_price=entry_price,
            horizon_days=eff_horizon,
            entry_mode="next_open",
            risk_cfg=risk_cfg,
            roundtrip_breakeven_pct=pos.roundtrip_breakeven_pct,
        )
        if sim.get("status") != "ok":
            # 已 T+1 实盘买入后遇连续一字跌停封死至期末未开板 -> 按期末跌停价盯市计亏，严禁吞亏损
            return _settle_limit_down_at_window_end(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_date=str(b1["dt"]),
                entry_price=entry_price,
                shares=pos.shares,
                risk_cfg=risk_cfg,
                reason_prefix="fixed_t3",
                phase2_activated=False,
                horizon_days=3,
            )
        exit_date = str(sim["exit_date"])
        exit_price = float(sim["exit_price"])
        exit_reason = str(sim.get("exit_reason") or "")
        if eff_horizon < 3 and exit_reason == "horizon_close":
            exit_reason = "holding_to_end"
    else:
        # 诊断对照：纯持有固定 T+3（无 -5% 盘中硬止损，仅保留到期一字跌停顺延卖出）
        end_idx = eff_horizon - 1
        exit_bar = future_bars[end_idx]
        prev_end_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
        if is_one_word_limit_down(
            prev_close=prev_end_c,
            bar_open=exit_bar["open"],
            bar_high=exit_bar["high"],
            bar_low=exit_bar["low"],
            bar_close=exit_bar["close"],
        ):
            found = False
            pc = float(exit_bar["close"])
            exit_date = ""
            exit_price = 0.0
            for j in range(end_idx + 1, len(future_bars)):
                bj = future_bars[j]
                if not is_one_word_limit_down(pc, bj["open"], bj["high"], bj["low"], bj["close"]):
                    exit_date = str(bj["dt"])
                    exit_price = _apply_sell_slippage(float(bj["open"]), pc, eff_slip)
                    found = True
                    break
                pc = float(bj["close"])
            if not found:
                return _settle_limit_down_at_window_end(
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_date=str(b1["dt"]),
                    entry_price=entry_price,
                    shares=pos.shares,
                    risk_cfg=risk_cfg,
                    reason_prefix="pure_t3",
                    phase2_activated=False,
                    horizon_days=3,
                )
            exit_reason = "pure_t3_limit_down_delayed"
        else:
            exit_date = str(exit_bar["dt"])
            exit_price = _apply_sell_slippage(float(exit_bar["close"]), prev_end_c, eff_slip)
            exit_reason = "pure_t3_close" if eff_horizon == 3 else "holding_to_end"

    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=risk_cfg,
        shares=pos.shares,
    )
    hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == exit_date), eff_horizon)
    return {
        "status": "evaluated",
        "horizon_days": 3,
        "entry_date": str(b1["dt"]),
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": pos.shares,
        "phase2_activated": False,
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "exit_reason": exit_reason,
        "is_win": float(trade_res["net_return_pct"]) > 0.0,
    }


def _has_activated_hybrid_phase2(
    future_bars: Sequence[Mapping[str, Any]],
    entry_price: float,
    risk_cfg: SmallCapRiskConfig,
    max_hold_days: int | None = None,
) -> bool:
    """
    判定 Hybrid 持仓在有效持仓窗口内是否已触及阶段二（主升浪）激活线，
    口径严格对齐 evaluator.simulate_trend_ride_exit：
    - 激活阈值 phase2_trigger_px = entry_price * (1 + trend_phase2_activate_pct)；
    - 在 future_bars[:hold_limit] 内，任一交易日有效最高价或收盘价 >= 激活阈值即返回 True；
    - 对非法/非正入场价、空 K 线、非正阈值或 NaN/非法字符串行情做安全边界保护。
    """
    ep = _safe_finite_float(entry_price)
    if ep is None or ep <= 0.0 or not future_bars:
        return False
    activate_pct = _safe_finite_float(risk_cfg.trend_phase2_activate_pct)
    if activate_pct is None or activate_pct < 0.0:
        return False
    phase2_trigger_px = ep * (1.0 + activate_pct)
    raw_hold_limit = max_hold_days if max_hold_days is not None else risk_cfg.trend_max_hold_days
    max_hold = max(1, int(raw_hold_limit))
    for bar in future_bars[:max_hold]:
        bar_high = _safe_finite_float(bar.get("high"))
        bar_close = _safe_finite_float(bar.get("close"))
        if (bar_high is not None and bar_high >= phase2_trigger_px) or (
            bar_close is not None and bar_close >= phase2_trigger_px
        ):
            return True
    return False


def _evaluate_signal_hybrid(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    next_market_date: str | None,
    risk_cfg: SmallCapRiskConfig,
    open_gap_range_pct: Tuple[float, float] | None = None,
) -> Dict[str, Any]:
    """
    复用 evaluator.simulate_trend_ride_exit 核算 Hybrid 混合两段式主升明细：
    - 严格校验次日停牌（future_bars[0]["dt"] != next_market_date -> 踏空跳过）；
    - 严格要求区间剩余 >= 2 个未来交易日（避免区间最后一天买入当日收盘 T+0 结算）；
    - 若已 T+1 实盘入场但在后续止损/止盈日连续一字跌停至窗口末尾仍未开板，按期末跌停价真实盯市结算，绝不静默丢弃。
    """
    if not future_bars or next_market_date is None:
        return {"status": "pending_future_bars", "note": "无次交易日行情"}

    b1 = future_bars[0]
    if str(b1["dt"]) != next_market_date:
        return {
            "status": "untradable_suspended",
            "entry_date": next_market_date,
            "note": f"次交易日 {next_market_date} 停牌（下根K线 {b1['dt']}），踏空跳过",
        }

    # 严格遵守 A 股 T+1：区间最后 1 个交易日无法次日卖出，不开新仓
    if len(future_bars) < 2:
        return {
            "status": "pending_future_bars",
            "entry_date": str(b1["dt"]),
            "note": "次日已是评估区间最后交易日，无法满足 T+1 卖出约束，不开新仓",
        }

    # V1 旧基线消融严格锁定旧版盘中 +6% 保本口径，确保历史对照基准不漂移
    v1_risk_cfg = risk_cfg.model_copy(update={"hybrid_use_close_breakeven": False})
    sim = simulate_trend_ride_exit(
        prior_bars=prior_bars,
        future_bars=future_bars,
        t0_close=t0_close,
        entry_mode="next_open",
        risk_cfg=v1_risk_cfg,
        open_gap_range_pct=open_gap_range_pct,
    )
    if sim.get("status") == "pending_future_bars":
        # 已通过 T+1 涨停/冷静区/手数校验实盘买入，却因一字跌停封死至窗口末尾未开板 -> 期末跌停价真实盯市结算
        eff_slip = float(risk_cfg.slippage_pct)
        buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
        entry_price = apply_execution_slippage(float(b1["open"]), "buy", eff_slip, limit_up_price=buy_limit_up)
        pos = calculate_single_stock_position(entry_price, risk_cfg)
        if pos.shares >= 100:
            phase2_activated = _has_activated_hybrid_phase2(
                future_bars=future_bars,
                entry_price=entry_price,
                risk_cfg=risk_cfg,
            )
            return _settle_limit_down_at_window_end(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_date=str(b1["dt"]),
                entry_price=entry_price,
                shares=pos.shares,
                risk_cfg=risk_cfg,
                reason_prefix="hybrid",
                phase2_activated=phase2_activated,
            )
    return sim


def _assert_trade_invariants(
    trades: Sequence[Mapping[str, Any]],
    window_start: str,
    window_end: str,
) -> None:
    """强制自检成交明细满足零未来函数、A 股 T+1、MAX_HOLDINGS=1 互斥交收与资金零透支硬约束。"""
    prev_exit: str | None = None
    for idx, t in enumerate(trades):
        as_of = str(t["as_of_date"])
        en_dt = str(t["entry_date"])
        ex_dt = str(t["exit_date"])
        if not (window_start <= as_of < en_dt < ex_dt <= window_end):
            raise AssertionError(
                f"成交 #{idx} 日期违反 A股 T+1 或区间截断约束: "
                f"window=[{window_start},{window_end}], as_of={as_of}, entry={en_dt}, exit={ex_dt}"
            )
        if prev_exit is not None and not (prev_exit <= as_of < en_dt):
            raise AssertionError(
                f"成交 #{idx} 违反 MAX_HOLDINGS=1 单槽位互斥交收: prev_exit={prev_exit}, as_of={as_of}, entry={en_dt}"
            )
        shares = int(t["shares"])
        if shares < 100 or shares % 100 != 0:
            raise AssertionError(f"成交 #{idx} 股数非 100 股整手: shares={shares}")
        buy_amt = float(t["buy_amount"])
        eq_before = float(t["equity_before"])
        if buy_amt > eq_before + 1e-6:
            raise AssertionError(f"成交 #{idx} 发生资金透支: buy_amount={buy_amt} > equity_before={eq_before}")
        prev_exit = ex_dt


def build_daily_mtm_curve(
    trades: Sequence[Mapping[str, Any]],
    window_dates: Sequence[str],
    stock_bars_lookup: Mapping[str, Sequence[Mapping[str, Any]]],
    initial_capital: float = 20000.0,
    risk_cfg: SmallCapRiskConfig | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    基于已成交明细与全市场交易日历构建精确日度收盘盯市净值曲线（Daily MTM Equity Curve），
    同步计算日度盯市最大回撤、峰谷日期、持仓暴露度与精确月度收益拆解。
    """
    eff_rcfg = risk_cfg or SmallCapRiskConfig()
    close_maps: Dict[str, Dict[str, float]] = {}
    for t in trades:
        sym = str(t["symbol"])
        if sym not in close_maps:
            close_maps[sym] = {str(b["dt"]): float(b["close"]) for b in stock_bars_lookup.get(sym, ())}

    ordered_trades = sorted(trades, key=lambda x: str(x["entry_date"]))
    t_idx = 0
    n_trades = len(ordered_trades)
    cash_equity = float(initial_capital)
    last_known_close: float | None = None

    curve: List[Dict[str, Any]] = []
    peak_eq = float(initial_capital)
    peak_dt = window_dates[0] if window_dates else ""
    max_dd_pct = 0.0
    max_dd_peak_dt = peak_dt
    max_dd_trough_dt = peak_dt
    holding_days_count = 0

    for dt in window_dates:
        while t_idx < n_trades and str(ordered_trades[t_idx]["exit_date"]) < dt:
            cash_equity = float(ordered_trades[t_idx]["equity_after"])
            last_known_close = None
            t_idx += 1

        active_trade = ordered_trades[t_idx] if t_idx < n_trades else None
        if active_trade is not None and str(active_trade["exit_date"]) == dt:
            cash_equity = float(active_trade["equity_after"])
            cur_eq = cash_equity
            holding_days_count += 1
            holding_sym = str(active_trade["symbol"])
            last_known_close = None
            t_idx += 1
        elif active_trade is not None and str(active_trade["entry_date"]) <= dt < str(active_trade["exit_date"]):
            sym = str(active_trade["symbol"])
            shares = int(active_trade["shares"])
            buy_amt = float(active_trade["buy_amount"])
            eq_before = float(active_trade["equity_before"])
            est_buy_fee = round(calc_buy_fee(buy_amt, eff_rcfg), 2)
            rem_cash = eq_before - buy_amt - est_buy_fee
            c_px = close_maps.get(sym, {}).get(dt)
            if c_px is None:
                c_px = last_known_close if last_known_close is not None else float(active_trade["entry_price"])
            last_known_close = c_px
            cur_eq = round(rem_cash + shares * c_px, 2)
            holding_days_count += 1
            holding_sym = sym
        else:
            cur_eq = round(cash_equity, 2)
            holding_sym = ""

        if cur_eq > peak_eq:
            peak_eq = cur_eq
            peak_dt = dt
        dd_pct = (peak_eq - cur_eq) / peak_eq * 100.0 if peak_eq > 0.0 and cur_eq < peak_eq else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
            max_dd_peak_dt = peak_dt
            max_dd_trough_dt = dt

        curve.append(
            {
                "date": dt,
                "equity": round(cur_eq, 2),
                "nav": round(cur_eq / initial_capital, 6) if initial_capital > 0 else 1.0,
                "drawdown_pct": round(dd_pct, 3),
                "holding_symbol": holding_sym,
            }
        )

    # 精确月度收益拆解（基于日度盯市净值，各月复利乘积与总收益 100% 恒等）
    monthly_returns: Dict[str, float] = {}
    if curve:
        prev_month_end_eq = float(initial_capital)
        by_ym: Dict[str, List[Dict[str, Any]]] = {}
        for pt in curve:
            ym = pt["date"][:7]
            by_ym.setdefault(ym, []).append(pt)
        for ym in sorted(by_ym.keys()):
            end_eq = float(by_ym[ym][-1]["equity"])
            m_ret = (end_eq / prev_month_end_eq - 1.0) * 100.0 if prev_month_end_eq > 0 else 0.0
            monthly_returns[ym] = round(m_ret, 2)
            prev_month_end_eq = end_eq

    exposure_pct = round(holding_days_count / len(window_dates) * 100.0, 2) if window_dates else 0.0
    summary = {
        "daily_mtm_mdd_pct": round(max_dd_pct, 2),
        "mdd_peak_date": max_dd_peak_dt,
        "mdd_trough_date": max_dd_trough_dt,
        "holding_days": holding_days_count,
        "total_days": len(window_dates),
        "exposure_pct": exposure_pct,
        "monthly_returns": monthly_returns,
    }
    return curve, summary


def _compute_benchmark_window_return(
    bench_bars: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """计算基准指数在 [start_date, end_date] 的真实区间收益率（缺失前段时显式标记完整度与起算基准类型）。"""
    if bench_bars is None or bench_bars.empty:
        return {"covered": False, "return_pct": None, "bars_count": 0, "base_mode": "none"}
    sub = bench_bars.loc[
        (bench_bars["dt"] >= pd.Timestamp(start_date))
        & (bench_bars["dt"] <= pd.Timestamp(f"{end_date} 23:59:59"))
    ].sort_values("dt")
    if sub.empty:
        return {"covered": False, "return_pct": None, "bars_count": 0, "base_mode": "none"}

    first_dt = pd.Timestamp(sub["dt"].iloc[0]).strftime("%Y-%m-%d")
    last_dt = pd.Timestamp(sub["dt"].iloc[-1]).strftime("%Y-%m-%d")
    prior = bench_bars.loc[bench_bars["dt"] < pd.Timestamp(start_date)].sort_values("dt")
    if not prior.empty and first_dt == start_date:
        base_close = float(prior["close"].iloc[-1])
        base_date = pd.Timestamp(prior["dt"].iloc[-1]).strftime("%Y-%m-%d")
        base_mode = "prev_close"
    else:
        base_close = float(sub["open"].iloc[0])
        base_date = first_dt
        base_mode = "first_open"
    end_close = float(sub["close"].iloc[-1])
    ret_pct = round((end_close / base_close - 1.0) * 100.0, 2) if base_close > 0 else None
    fully_covered = (first_dt <= start_date) and (last_dt >= end_date)
    return {
        "covered": fully_covered,
        "first_date": first_dt,
        "last_date": last_dt,
        "base_date": base_date,
        "bars_count": int(len(sub)),
        "base_mode": base_mode,
        "return_pct": ret_pct,
    }


def _compute_ew_window_return(
    ew_by_date: Mapping[str, Mapping[str, Any]],
    window_dates: Sequence[str],
) -> float:
    """计算全主板等权合成基准在 window_dates 内的复利收益率（%）。"""
    nav = 1.0
    for d in window_dates:
        r = float((ew_by_date.get(d) or {}).get("ew_ret") or 0.0)
        nav *= (1.0 + r)
    return round((nav - 1.0) * 100.0, 2)


def _resolve_csi300_aligned_start(
    bench_df: pd.DataFrame,
    window_dates: Sequence[str] | None = None,
) -> str | None:
    """
    动态推导基准指数在指定评估窗口内的同收盘起点对齐起始日（零跳空错位）：
    - 若基准在 window_start 之前已有交易日且覆盖 window_start，直接以 window_start 起算（prev_close 精确对齐初始本金）；
    - 若基准始于窗口内（前段缺失），取窗口内基准第 2 个交易日起算（以第 1 日收盘为同一起点）；
    - 若窗口内仅 1 日基准覆盖则回退该日，无覆盖返回 None。
    """
    if bench_df is None or bench_df.empty:
        return None
    b_sorted = bench_df.sort_values("dt")
    all_dts = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in b_sorted["dt"].tolist()]
    if not all_dts:
        return None

    if not window_dates:
        return all_dts[1] if len(all_dts) >= 2 else all_dts[0]

    w_start = str(window_dates[0])
    w_end = str(window_dates[-1])
    in_win_dts = [d for d in all_dts if w_start <= d <= w_end]
    if not in_win_dts:
        return None

    has_prior_before_window = any(d < w_start for d in all_dts)
    if has_prior_before_window and in_win_dts[0] == w_start:
        return w_start
    return in_win_dts[1] if len(in_win_dts) >= 2 else in_win_dts[0]


def _resolve_dynamic_subwindows(
    bench_df: pd.DataFrame,
    strict_ma20_start_date: str | None,
    window_dates: Sequence[str] | None = None,
) -> List[Tuple[str, str]]:
    """根据本地基准与五大宽基满 20 日 MA20 实际覆盖日动态推导对比子窗起点，杜绝硬编码日期与首日跳空错位。"""
    subwindows: List[Tuple[str, str]] = []
    aligned_start = _resolve_csi300_aligned_start(bench_df, window_dates=window_dates)
    if aligned_start:
        subwindows.append(("csi300_aligned_window", aligned_start))
    if strict_ma20_start_date:
        subwindows.append(("full_ma20_window", strict_ma20_start_date))
    return subwindows


def evaluate_spec_on_window(
    spec: Mapping[str, Any],
    daily_snapshots: Mapping[str, Mapping[str, Any]],
    appear_10d_map: Mapping[str, Mapping[str, int]],
    window_dates: Sequence[str],
    stock_bars_lookup: Mapping[str, Sequence[Mapping[str, Any]]],
    bench_df: pd.DataFrame,
    ew_by_date: Mapping[str, Mapping[str, Any]],
    risk_cfg: SmallCapRiskConfig,
    strict_ma20_start_date: str | None = None,
) -> Dict[str, Any]:
    """
    在指定完整交易日区间 window_dates 上，严格零前视截断未来行情，
    按当前真实复利权益动态传导单槽位退出决策，并 100% 复用 portfolio_curve.simulate_single_slot_portfolio 复核。
    """
    w_dates = list(window_dates)
    window_start = w_dates[0]
    window_end = w_dates[-1]
    next_dt_map = {w_dates[i]: w_dates[i + 1] for i in range(len(w_dates) - 1)}
    dt_to_idx = {d: i for i, d in enumerate(w_dates)}

    recs, signal_stats = select_daily_top1_for_spec(
        spec=spec,
        daily_snapshots=daily_snapshots,
        appear_10d_map=appear_10d_map,
        target_dates=w_dates,
    )

    track = str(spec["track"])
    pf_track_key = "fixed_short" if track in ("fixed_short", "pure_t3") else "trend_ride"
    open_gap_range = spec.get("open_gap_range_pct")
    bench_index = _build_bar_index(bench_df)

    trend_details: List[Dict[str, Any]] = []
    short_details: List[Dict[str, Any]] = []
    detail_by_id: Dict[int, Dict[str, Any]] = {}
    skip_breakdown = {
        "untradable_limit_up": 0,
        "skipped_open_gap": 0,
        "unaffordable_capital": 0,
        "untradable_suspended": 0,
        "pending_future_bars": 0,
    }

    # 按单槽位互斥交收顺序逐日以「当前真实复利权益」评估空仓信号，
    # 彻底消除复利回撤后静态 20,000 元预评估导致的 roundtrip_breakeven_pct 与 3 日时间止损偏差
    cur_equity = round(float(risk_cfg.account_capital), 2)
    cur_exit: str | None = None
    seq_trade_count = 0

    for rec in recs:
        sym = str(rec["symbol"])
        t0 = str(rec["as_of_date"])
        if cur_exit is not None and t0 < cur_exit:
            continue

        all_sym_bars = stock_bars_lookup.get(sym, ())
        # 严格截断 future_bars <= window_end，确保 IS 独立分段零 OOS K 线泄漏
        prior_bars = [b for b in all_sym_bars if str(b["dt"]) <= t0]
        future_bars = [b for b in all_sym_bars if t0 < str(b["dt"]) <= window_end]
        t0_close = float(prior_bars[-1]["close"]) if prior_bars else float(rec["ref_close_price"])
        next_mkt = next_dt_map.get(t0)
        cur_rcfg = risk_cfg.model_copy(update={"account_capital": cur_equity})

        if track == "fixed_short":
            det = _evaluate_signal_fixed_t3(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=next_mkt,
                risk_cfg=cur_rcfg,
                open_gap_range_pct=open_gap_range,
                enable_hard_stop=True,
            )
            det["horizon_days"] = 3
        elif track == "pure_t3":
            det = _evaluate_signal_fixed_t3(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=next_mkt,
                risk_cfg=cur_rcfg,
                open_gap_range_pct=open_gap_range,
                enable_hard_stop=False,
            )
            det["horizon_days"] = 3
        else:
            det = _evaluate_signal_hybrid(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=next_mkt,
                risk_cfg=cur_rcfg,
                open_gap_range_pct=open_gap_range,
            )

        det["rec_id"] = int(rec["id"])
        det["as_of_date"] = t0
        det["symbol"] = sym
        det["stock_name"] = rec["stock_name"]
        detail_by_id[int(rec["id"])] = det
        if pf_track_key == "fixed_short":
            short_details.append(det)
        else:
            trend_details.append(det)

        st = str(det.get("status") or "")
        if st in skip_breakdown:
            skip_breakdown[st] += 1
        elif st == "evaluated":
            cur_equity = round(cur_equity + round(float(det["net_pnl"]), 2), 2)
            cur_exit = str(det["exit_date"])
            seq_trade_count += 1

    # 100% 复用官方 portfolio_curve.simulate_single_slot_portfolio 执行单槽位互斥交收与复利复核
    pf = simulate_single_slot_portfolio(
        recommendations=recs,
        trend_ride_details=trend_details,
        horizon_details=short_details,
        risk_cfg=risk_cfg,
        short_horizon=3,
    )
    track_res = pf["tracks"][pf_track_key]
    trades: List[Dict[str, Any]] = list(track_res["trades"])

    # 硬断言：动态权益顺序评估结果与官方 portfolio_curve 复核结果必须逐笔、逐分一致
    if len(trades) != seq_trade_count or abs(float(track_res["final_equity"]) - cur_equity) > 1e-4:
        raise AssertionError(
            f"动态复利模拟与 portfolio_curve 复核不一致: "
            f"seq=({seq_trade_count}, {cur_equity}) vs pf=({len(trades)}, {track_res['final_equity']})"
        )

    # 强断言校验 T+1、单槽位互斥、整手数与区间截断不变量
    _assert_trade_invariants(trades, window_start=window_start, window_end=window_end)

    # 丰富每笔成交的市场日历持仓天数、阶段二激活标记、同期沪深 300 超额收益
    exit_reason_counts: Dict[str, int] = {}
    trade_excess_list: List[float] = []
    phase2_count = 0
    hold_days_list: List[int] = []
    total_fees_sum = 0.0
    for t in trades:
        det = detail_by_id.get(int(t["rec_id"])) or {}
        en_i = dt_to_idx.get(str(t["entry_date"]))
        ex_i = dt_to_idx.get(str(t["exit_date"]))
        bar_hold_days = int(det.get("hold_days") or 0)
        mkt_hold_days = (ex_i - en_i + 1) if (en_i is not None and ex_i is not None and ex_i >= en_i) else max(1, bar_hold_days)
        t["hold_days"] = mkt_hold_days
        t["stock_bar_hold_days"] = bar_hold_days if bar_hold_days > 0 else mkt_hold_days
        t["phase2_activated"] = bool(det.get("phase2_activated", False))
        if t["phase2_activated"]:
            phase2_count += 1
        hold_days_list.append(mkt_hold_days)
        total_fees_sum += float(t["total_fees"])

        reason_raw = str(t.get("exit_reason") or "unknown")
        reason_key = _normalize_exit_reason_key(reason_raw)
        exit_reason_counts[reason_key] = exit_reason_counts.get(reason_key, 0) + 1

        b_en = bench_index.get(str(t["entry_date"]))
        b_ex = bench_index.get(str(t["exit_date"]))
        if b_en and b_ex and float(b_en["open"]) > 0:
            b_ex_px = float(b_ex["open"]) if _is_open_price_exit_reason(reason_raw) else float(b_ex["close"])
            b_ret = (b_ex_px / float(b_en["open"]) - 1.0) * 100.0
            exc = round(float(t["net_return_pct"]) - b_ret, 3)
            t["bench_return_pct"] = round(b_ret, 3)
            t["excess_return_pct"] = exc
            trade_excess_list.append(exc)
        else:
            t["bench_return_pct"] = None
            t["excess_return_pct"] = None

    # 日度盯市净值曲线与精确月度拆解
    mtm_curve, mtm_summary = build_daily_mtm_curve(
        trades=trades,
        window_dates=w_dates,
        stock_bars_lookup=stock_bars_lookup,
        initial_capital=float(risk_cfg.account_capital),
        risk_cfg=risk_cfg,
    )

    initial_cap = float(risk_cfg.account_capital)
    final_equity = float(track_res["final_equity"])
    nav = round(final_equity / initial_cap, 4) if initial_cap > 0 else 1.0
    total_ret_pct = round((final_equity / initial_cap - 1.0) * 100.0, 2) if initial_cap > 0 else 0.0
    n_days = len(w_dates)
    ann_ret_pct = (
        round(((final_equity / initial_cap) ** (ANNUAL_TRADING_DAYS / max(n_days, 1)) - 1.0) * 100.0, 2)
        if final_equity > 0 and initial_cap > 0
        else -100.0
    )

    daily_mdd = float(mtm_summary["daily_mtm_mdd_pct"])
    closed_mdd = round(float(track_res["max_drawdown_pct"]), 2)
    calmar_ann_mtm = round(ann_ret_pct / daily_mdd, 3) if daily_mdd > 0.0 else None
    calmar_closed_total = round(total_ret_pct / closed_mdd, 3) if closed_mdd > 0.0 else None

    # 胜率、盈亏比与获利因子
    win_rets = [float(t["net_return_pct"]) for t in trades if float(t["net_pnl"]) > 0.0]
    loss_rets = [float(t["net_return_pct"]) for t in trades if float(t["net_pnl"]) <= 0.0]
    win_pnls = [float(t["net_pnl"]) for t in trades if float(t["net_pnl"]) > 0.0]
    loss_pnls = [abs(float(t["net_pnl"])) for t in trades if float(t["net_pnl"]) <= 0.0]

    avg_win_pct = round(float(np.mean(win_rets)), 2) if win_rets else None
    avg_loss_pct = round(float(np.mean(loss_rets)), 2) if loss_rets else None
    payoff_ratio = (
        round(avg_win_pct / abs(avg_loss_pct), 2)
        if (avg_win_pct is not None and avg_loss_pct is not None and abs(avg_loss_pct) > 1e-9)
        else None
    )
    profit_factor = (
        round(sum(win_pnls) / sum(loss_pnls), 2)
        if (win_pnls and sum(loss_pnls) > 1e-9)
        else (None if not win_pnls else 999.0)
    )

    # 基准收益与超额
    csi300_info = _compute_benchmark_window_return(bench_df, window_start, window_end)
    ew_ret_pct = _compute_ew_window_return(ew_by_date, w_dates)
    excess_vs_csi300 = (
        round(total_ret_pct - float(csi300_info["return_pct"]), 2)
        if csi300_info.get("covered") and csi300_info.get("return_pct") is not None
        else None
    )
    excess_vs_ew = round(total_ret_pct - ew_ret_pct, 2)

    # 动态推导对比子窗（严格同收盘起点零跳空错位）
    subwindow_excess: Dict[str, Dict[str, Any]] = {}
    mtm_by_date = {pt["date"]: float(pt["equity"]) for pt in mtm_curve}
    for key, sub_start in _resolve_dynamic_subwindows(bench_df, strict_ma20_start_date, window_dates=w_dates):
        if window_start <= sub_start <= window_end:
            sub_dates = [d for d in w_dates if d >= sub_start]
            if len(sub_dates) >= 5:
                idx_s = w_dates.index(sub_dates[0])
                base_eq = mtm_by_date[w_dates[idx_s - 1]] if idx_s > 0 else initial_cap
                end_eq = mtm_by_date[sub_dates[-1]]
                strat_sub_ret = round((end_eq / base_eq - 1.0) * 100.0, 2) if base_eq > 0 else 0.0
                b_sub = _compute_benchmark_window_return(bench_df, sub_dates[0], sub_dates[-1])
                b_sub_ret = b_sub.get("return_pct")
                subwindow_excess[key] = {
                    "range": [sub_dates[0], sub_dates[-1]],
                    "days": len(sub_dates),
                    "base_mode": b_sub.get("base_mode"),
                    "strategy_return_pct": strat_sub_ret,
                    "csi300_return_pct": b_sub_ret,
                    "excess_vs_csi300_pct": (
                        round(strat_sub_ret - float(b_sub_ret), 2) if b_sub_ret is not None else None
                    ),
                }

    # 统一踏空总数（含停牌踏空，避免 portfolio_curve._UNTRADABLE_STATUSES 漏计停牌）
    total_untradable = (
        skip_breakdown["untradable_limit_up"]
        + skip_breakdown["skipped_open_gap"]
        + skip_breakdown["unaffordable_capital"]
        + skip_breakdown["untradable_suspended"]
    )

    return {
        "group_id": spec["group_id"],
        "label": spec["label"],
        "window_range": [window_start, window_end],
        "window_days": n_days,
        "initial_capital": initial_cap,
        "final_equity": round(final_equity, 2),
        "nav": nav,
        "total_return_pct": total_ret_pct,
        "annualized_return_pct": ann_ret_pct,
        "daily_mtm_mdd_pct": daily_mdd,
        "closed_mdd_pct": closed_mdd,
        "mdd_peak_date": mtm_summary["mdd_peak_date"],
        "mdd_trough_date": mtm_summary["mdd_trough_date"],
        "calmar_ann_mtm": calmar_ann_mtm,
        "calmar_closed_total": calmar_closed_total,
        "executed_trades": len(trades),
        "win_trades": len(win_rets),
        "loss_trades": len(loss_rets),
        "win_rate_pct": round(len(win_rets) / len(trades) * 100.0, 2) if trades else None,
        "avg_win_pct": avg_win_pct,
        "avg_loss_pct": avg_loss_pct,
        "payoff_ratio": payoff_ratio,
        "profit_factor": profit_factor,
        "avg_hold_days": round(float(np.mean(hold_days_list)), 2) if hold_days_list else None,
        "exposure_pct": mtm_summary["exposure_pct"],
        "phase2_activated_count": phase2_count,
        "phase2_rate_pct": round(phase2_count / len(trades) * 100.0, 2) if trades else 0.0,
        "total_fees": round(total_fees_sum, 2),
        "avg_capital_utilization_pct": track_res["avg_capital_utilization_pct"],
        "skipped_occupied_count": int(track_res["skipped_occupied_count"]),
        "skipped_untradable_count": int(total_untradable),
        "skip_breakdown": skip_breakdown,
        "signal_stats": signal_stats,
        "exit_reason_counts": exit_reason_counts,
        "csi300": csi300_info,
        "excess_vs_csi300_pct": excess_vs_csi300,
        "trade_avg_excess_csi300_pct": (
            round(float(np.mean(trade_excess_list)), 2) if trade_excess_list else None
        ),
        "trade_outperform_csi300_rate_pct": (
            round(sum(1 for x in trade_excess_list if x > 0.0) / len(trade_excess_list) * 100.0, 2)
            if trade_excess_list
            else None
        ),
        "trade_csi300_evaluated_count": len(trade_excess_list),
        "ew_mainboard_return_pct": ew_ret_pct,
        "excess_vs_ew_mainboard_pct": excess_vs_ew,
        "subwindow_excess": subwindow_excess,
        "monthly_returns": mtm_summary["monthly_returns"],
        "max_single_gain_pct": round(max((float(t["net_return_pct"]) for t in trades), default=0.0), 2) if trades else None,
        "max_single_loss_pct": round(min((float(t["net_return_pct"]) for t in trades), default=0.0), 2) if trades else None,
        "trades": trades,
        "mtm_curve": mtm_curve,
    }


def compute_cross_section_diagnostics(
    daily_snapshots: Mapping[str, Mapping[str, Any]],
    appear_10d_map: Mapping[str, Mapping[str, int]],
    eval_dates: Sequence[str],
    is_dates: Sequence[str],
    stock_bars_lookup: Mapping[str, Sequence[Mapping[str, Any]]],
    friction_pct: float = 0.45,
) -> Dict[str, Any]:
    """
    剥离单槽位 MAX_HOLDINGS=1 路径依赖，对全周期所有可成交 Top 20 信号执行大样本横截面裸 T+3 归因分析
    （按排名段、MA5 乖离率、10 日复选频次、次日开盘跳空、T0 当日涨跌、真实 MA20 大盘体制分层，含 IS/OOS 拆解）。
    """
    is_set = set(is_dates)
    next_dt_map = {eval_dates[i]: eval_dates[i + 1] for i in range(len(eval_dates) - 1)}
    rows: List[Dict[str, Any]] = []
    top1_limit_up_cnt = 0
    top1_total_cnt = 0
    top1_rps20_list: List[float] = []
    top1_lu20_list: List[int] = []
    top1_bias5_list: List[float] = []

    for dt in eval_dates:
        snap = daily_snapshots.get(dt) or {}
        cands = snap.get("candidates") or []
        reg = snap.get("market_regime") or {}
        reg_color = str(reg.get("color") or "unavailable") if reg.get("available") else "unavailable"
        next_mkt = next_dt_map.get(dt)

        if cands:
            c0 = cands[0]
            top1_total_cnt += 1
            if float(c0.get("pct_chg_1d") or 0.0) >= 9.5:
                top1_limit_up_cnt += 1
            if c0.get("rps_20") is not None:
                top1_rps20_list.append(float(c0["rps_20"]))
            if c0.get("limit_up_count_20d") is not None:
                top1_lu20_list.append(int(c0["limit_up_count_20d"]))
            if c0.get("bias_ma5_pct") is not None:
                top1_bias5_list.append(float(c0["bias_ma5_pct"]))

        if next_mkt is None:
            continue

        day_appear = appear_10d_map.get(dt) or {}
        for c in cands:
            sym = str(c["symbol"])
            sbars = stock_bars_lookup.get(sym, ())
            prior = [b for b in sbars if str(b["dt"]) <= dt]
            fut = [b for b in sbars if str(b["dt"]) > dt]
            if not prior or len(fut) < 3 or str(fut[0]["dt"]) != next_mkt:
                continue
            t0_c = float(prior[-1]["close"])
            b1 = fut[0]
            if t0_c <= 0.0 or float(b1["open"]) <= 0.0:
                continue
            if is_one_word_limit_up(t0_c, b1["open"], b1["high"], b1["low"], b1["close"]):
                continue
            gap_pct = (float(b1["open"]) - t0_c) / t0_c * 100.0
            ret_t3 = (float(fut[2]["close"]) / float(b1["open"]) - 1.0) * 100.0 - float(friction_pct)
            ret_t5 = (
                (float(fut[4]["close"]) / float(b1["open"]) - 1.0) * 100.0 - float(friction_pct)
                if len(fut) >= 5
                else None
            )
            rk = int(c.get("rank") or 20)
            rk_b = "rank_1" if rk == 1 else ("rank_2_5" if rk <= 5 else ("rank_6_10" if rk <= 10 else "rank_11_20"))
            b5 = float(c["bias_ma5_pct"]) if c.get("bias_ma5_pct") is not None else 0.0
            b5_b = "bias_le_5" if b5 <= 5.0 else ("bias_5_8" if b5 <= 8.0 else ("bias_8_12" if b5 <= 12.0 else "bias_gt_12"))
            ap = int(day_appear.get(sym, 1))
            ap_b = "appear_1" if ap <= 1 else ("appear_2_4" if ap <= 4 else "appear_ge_5")
            gap_b = (
                "gap_lt_m1p5"
                if gap_pct < -1.5
                else ("gap_calm_m1p5_p2" if gap_pct <= 2.0 else ("gap_p2_p5" if gap_pct <= 5.0 else "gap_gt_p5"))
            )
            p1 = float(c.get("pct_chg_1d") or 0.0)
            p1_b = (
                "t0_neg"
                if p1 < 0.0
                else ("t0_0_5" if p1 < 5.0 else ("t0_5_9p5" if p1 < 9.5 else "t0_limit_up"))
            )
            rows.append(
                {
                    "is_is": dt in is_set,
                    "ret_t3": ret_t3,
                    "ret_t5": ret_t5,
                    "rank_bucket": rk_b,
                    "bias_bucket": b5_b,
                    "appear_bucket": ap_b,
                    "gap_bucket": gap_b,
                    "t0_pct_bucket": p1_b,
                    "regime_color": reg_color,
                }
            )

    def _agg(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {"n": 0, "mean_t3_pct": None, "win_rate_pct": None, "is_mean_t3_pct": None, "oos_mean_t3_pct": None}
        r3 = [float(x["ret_t3"]) for x in items]
        r3_is = [float(x["ret_t3"]) for x in items if x["is_is"]]
        r3_oos = [float(x["ret_t3"]) for x in items if not x["is_is"]]
        r5 = [float(x["ret_t5"]) for x in items if x["ret_t5"] is not None]
        return {
            "n": len(items),
            "mean_t3_pct": round(float(np.mean(r3)), 2),
            "mean_t5_pct": round(float(np.mean(r5)), 2) if r5 else None,
            "win_rate_pct": round(sum(1 for v in r3 if v > 0.0) / len(r3) * 100.0, 2),
            "is_n": len(r3_is),
            "is_mean_t3_pct": round(float(np.mean(r3_is)), 2) if r3_is else None,
            "oos_n": len(r3_oos),
            "oos_mean_t3_pct": round(float(np.mean(r3_oos)), 2) if r3_oos else None,
        }

    def _group(field_name: str, order: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        return {k: _agg([x for x in rows if x[field_name] == k]) for k in order}

    return {
        "friction_pct": friction_pct,
        "overall": _agg(rows),
        "top1_profile": {
            "total_days": top1_total_cnt,
            "t0_limit_up_ratio_pct": round(top1_limit_up_cnt / max(top1_total_cnt, 1) * 100.0, 2),
            "median_rps20": round(float(np.median(top1_rps20_list)), 2) if top1_rps20_list else None,
            "mean_limit_up_20d": round(float(np.mean(top1_lu20_list)), 2) if top1_lu20_list else None,
            "mean_bias_ma5_pct": round(float(np.mean(top1_bias5_list)), 2) if top1_bias5_list else None,
        },
        "by_rank": _group("rank_bucket", ["rank_1", "rank_2_5", "rank_6_10", "rank_11_20"]),
        "by_bias_ma5": _group("bias_bucket", ["bias_le_5", "bias_5_8", "bias_8_12", "bias_gt_12"]),
        "by_appear_10d": _group("appear_bucket", ["appear_1", "appear_2_4", "appear_ge_5"]),
        "by_open_gap": _group("gap_bucket", ["gap_lt_m1p5", "gap_calm_m1p5_p2", "gap_p2_p5", "gap_gt_p5"]),
        "by_t0_pct": _group("t0_pct_bucket", ["t0_neg", "t0_0_5", "t0_5_9p5", "t0_limit_up"]),
        "by_strict_regime": _group("regime_color", ["green", "yellow", "red", "unavailable"]),
    }


def run_all_ablation_experiments(
    screening_payload: Mapping[str, Any],
    settings: AppSettings | None = None,
    include_diagnostics: bool = True,
) -> Dict[str, Any]:
    """
    基于逐日零前视选股快照，执行 6 组主消融实验（G0~G5）及诊断对照实验，
    分别输出：
    1. 全周期连续滚存复利结果（184 交易日）；
    2. IS 独立 2 万元重设本金结果（前半段 92 日，未来行情严格截断 <= IS 末日）；
    3. OOS 独立 2 万元重设本金结果（后半段 92 日，完全独立无 IS 持仓与盈利污染）；
    4. 五大宽基满 20 日真 MA20 纯净窗独立 2 万元重设本金结果（无任何宽基/沪深300/G4冷启动缺口）；
    5. 连续曲线在 IS / OOS 两段的盯市收益率核对与大样本横截面归因诊断。
    """
    cfg = settings or get_settings()
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)
    risk_cfg = cfg.small_cap_risk

    windows = screening_payload["windows"]
    eval_dates = list(windows["eval_dates"])
    is_dates = list(windows["is_dates"])
    oos_dates = list(windows["oos_dates"])
    daily_snapshots = screening_payload["daily_snapshots"]
    ew_by_date = screening_payload["ew_by_date"]
    meta = screening_payload.get("meta") or {}
    strict_ma20_start = meta.get("strict_ma20_start_date") or next(
        (dt for dt in eval_dates if (daily_snapshots.get(dt) or {}).get("market_regime", {}).get("available")),
        None,
    )
    pure_ma20_dates = [dt for dt in eval_dates if strict_ma20_start is not None and dt >= strict_ma20_start]

    # 严格零前视计算每个交易日的近 10 日复选次数
    appear_10d_map = annotate_rolling_appear_10d(
        daily_snapshots=daily_snapshots,
        eval_dates=eval_dates,
        lookback_days=G4_LOOKBACK_DAYS,
    )

    # 收集所有 Top 20 涉及过的股票代码，一次性只读加载其完整日线
    involved_syms = sorted(
        {
            str(c["symbol"])
            for dt in eval_dates
            for c in (daily_snapshots.get(dt, {}).get("candidates") or [])
        }
    )
    all_bars_df = pstore.query_daily_bars(symbols=involved_syms, include_turnover_rate=False)
    stock_bars_lookup = build_stock_bars_lookup(all_bars_df, involved_syms)
    bench_df = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)

    # 统计 184 日内的严格真 MA20 大盘红/黄/绿灯分布与未满 20 日原始口径分布
    regime_stats = {"unavailable": 0, "green": 0, "yellow": 0, "red": 0, "full_ma20_ready": 0}
    regime_stats_is = {"unavailable": 0, "green": 0, "yellow": 0, "red": 0}
    regime_stats_oos = {"unavailable": 0, "green": 0, "yellow": 0, "red": 0}
    regime_stats_pure = {"unavailable": 0, "green": 0, "yellow": 0, "red": 0}
    is_set = set(is_dates)
    pure_set = set(pure_ma20_dates)
    for dt in eval_dates:
        reg = (daily_snapshots.get(dt) or {}).get("market_regime") or {}
        key = str(reg.get("color") or "unavailable") if reg.get("available") else "unavailable"
        regime_stats[key] = regime_stats.get(key, 0) + 1
        if reg.get("full_ma20_ready"):
            regime_stats["full_ma20_ready"] += 1
        target_bucket = regime_stats_is if dt in is_set else regime_stats_oos
        target_bucket[key] = target_bucket.get(key, 0) + 1
        if dt in pure_set:
            regime_stats_pure[key] = regime_stats_pure.get(key, 0) + 1

    # 基准月度收益
    ew_monthly: Dict[str, float] = {}
    for dt in eval_dates:
        ym = dt[:7]
        ew_monthly[ym] = ew_monthly.get(ym, 1.0) * (1.0 + float((ew_by_date.get(dt) or {}).get("ew_ret") or 0.0))
    ew_monthly = {ym: round((v - 1.0) * 100.0, 2) for ym, v in sorted(ew_monthly.items())}

    csi300_monthly: Dict[str, float] = {}
    if not bench_df.empty:
        b_work = bench_df.sort_values("dt").copy()
        b_work["ret"] = b_work["close"].pct_change()
        b_work["dt_str"] = b_work["dt"].dt.strftime("%Y-%m-%d")
        b_work = b_work.loc[(b_work["dt_str"] >= eval_dates[0]) & (b_work["dt_str"] <= eval_dates[-1])].copy()
        b_work["ym"] = b_work["dt_str"].str.slice(0, 7)
        for ym, grp in b_work.groupby("ym", sort=True):
            rets = grp["ret"].copy()
            if pd.isna(rets.iloc[0]) and float(grp["open"].iloc[0]) > 0:
                rets.iloc[0] = float(grp["close"].iloc[0]) / float(grp["open"].iloc[0]) - 1.0
            csi300_monthly[ym] = round(float((1.0 + rets.fillna(0.0)).prod() - 1.0) * 100.0, 2)

    specs = list(MAIN_EXPERIMENT_SPECS) + (list(DIAGNOSTIC_EXPERIMENT_SPECS) if include_diagnostics else [])
    results: Dict[str, Dict[str, Any]] = {}

    for spec in specs:
        gid = str(spec["group_id"])
        full_res = evaluate_spec_on_window(
            spec=spec,
            daily_snapshots=daily_snapshots,
            appear_10d_map=appear_10d_map,
            window_dates=eval_dates,
            stock_bars_lookup=stock_bars_lookup,
            bench_df=bench_df,
            ew_by_date=ew_by_date,
            risk_cfg=risk_cfg,
            strict_ma20_start_date=strict_ma20_start,
        )
        is_res = evaluate_spec_on_window(
            spec=spec,
            daily_snapshots=daily_snapshots,
            appear_10d_map=appear_10d_map,
            window_dates=is_dates,
            stock_bars_lookup=stock_bars_lookup,
            bench_df=bench_df,
            ew_by_date=ew_by_date,
            risk_cfg=risk_cfg,
            strict_ma20_start_date=strict_ma20_start,
        )
        oos_res = evaluate_spec_on_window(
            spec=spec,
            daily_snapshots=daily_snapshots,
            appear_10d_map=appear_10d_map,
            window_dates=oos_dates,
            stock_bars_lookup=stock_bars_lookup,
            bench_df=bench_df,
            ew_by_date=ew_by_date,
            risk_cfg=risk_cfg,
            strict_ma20_start_date=strict_ma20_start,
        )
        pure_res = (
            evaluate_spec_on_window(
                spec=spec,
                daily_snapshots=daily_snapshots,
                appear_10d_map=appear_10d_map,
                window_dates=pure_ma20_dates,
                stock_bars_lookup=stock_bars_lookup,
                bench_df=bench_df,
                ew_by_date=ew_by_date,
                risk_cfg=risk_cfg,
                strict_ma20_start_date=strict_ma20_start,
            )
            if len(pure_ma20_dates) >= 5
            else None
        )

        mtm_map = {pt["date"]: float(pt["equity"]) for pt in full_res["mtm_curve"]}
        eq_is_end = mtm_map.get(is_dates[-1], float(risk_cfg.account_capital))
        eq_final = mtm_map.get(eval_dates[-1], float(risk_cfg.account_capital))
        cont_is_ret = round((eq_is_end / float(risk_cfg.account_capital) - 1.0) * 100.0, 2)
        cont_oos_ret = round((eq_final / eq_is_end - 1.0) * 100.0, 2) if eq_is_end > 0 else 0.0

        is_res_compact = {k: v for k, v in is_res.items() if k != "mtm_curve"}
        oos_res_compact = {k: v for k, v in oos_res.items() if k != "mtm_curve"}
        full_res_compact = {k: v for k, v in full_res.items() if k != "mtm_curve"}
        pure_res_compact = {k: v for k, v in pure_res.items() if k != "mtm_curve"} if pure_res else None

        results[gid] = {
            "group_id": gid,
            "label": spec["label"],
            "is_main": gid in {s["group_id"] for s in MAIN_EXPERIMENT_SPECS},
            "full": full_res_compact,
            "is_independent": is_res_compact,
            "oos_independent": oos_res_compact,
            "pure_ma20_independent": pure_res_compact,
            "continuous_split_check": {
                "is_mtm_return_pct": cont_is_ret,
                "oos_mtm_return_pct": cont_oos_ret,
                "is_end_equity": round(eq_is_end, 2),
                "final_equity": round(eq_final, 2),
            },
        }

    # 计算动态对齐的沪深 300 覆盖子窗起点（严格约束在 eval_dates 范围内且零跳空错位）
    csi300_aligned_start = _resolve_csi300_aligned_start(bench_df, window_dates=eval_dates)

    cross_section_diag = compute_cross_section_diagnostics(
        daily_snapshots=daily_snapshots,
        appear_10d_map=appear_10d_map,
        eval_dates=eval_dates,
        is_dates=is_dates,
        stock_bars_lookup=stock_bars_lookup,
        friction_pct=0.45,
    )

    return {
        "meta": screening_payload["meta"],
        "risk_config": risk_cfg.model_dump(),
        "regime_stats": {
            "full": regime_stats,
            "is": regime_stats_is,
            "oos": regime_stats_oos,
            "pure_ma20": regime_stats_pure,
        },
        "benchmarks": {
            "ew_mainboard_full_pct": _compute_ew_window_return(ew_by_date, eval_dates),
            "ew_mainboard_is_pct": _compute_ew_window_return(ew_by_date, is_dates),
            "ew_mainboard_oos_pct": _compute_ew_window_return(ew_by_date, oos_dates),
            "ew_mainboard_pure_ma20_pct": (
                _compute_ew_window_return(ew_by_date, pure_ma20_dates) if pure_ma20_dates else None
            ),
            "ew_monthly": ew_monthly,
            "csi300_oos": _compute_benchmark_window_return(bench_df, oos_dates[0], oos_dates[-1]),
            "csi300_aligned_subwindow": (
                _compute_benchmark_window_return(bench_df, csi300_aligned_start, eval_dates[-1])
                if csi300_aligned_start
                else {"covered": False, "return_pct": None, "bars_count": 0, "base_mode": "none"}
            ),
            "csi300_ma20_pure_subwindow": (
                _compute_benchmark_window_return(bench_df, strict_ma20_start, eval_dates[-1])
                if strict_ma20_start
                else {"covered": False, "return_pct": None, "bars_count": 0}
            ),
            "csi300_monthly": csi300_monthly,
        },
        "cross_section_diagnostics": cross_section_diag,
        "results": results,
    }
