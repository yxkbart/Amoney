"""Step 2 离线新策略 V2 研发与 Walk-Forward 消融验正引擎（纯离线隔离，严禁修改线上默认策略与实盘账本）。

核心改造四支柱：
1. 选股源头去高潮化：提供两套低自由度 V2 离线选股流派（均严格按 dt <= T 零未来函数计算）：
   - V2_PULLBACK（强势回踩低吸型）：倒 U 型 RPS20 甜点 + T0 分歧回踩 + 低乖离(<=5%) + 低换手控盘 + 缠论二/三买 + CYQ；
   - V2_TREND（趋势低换手主升型）：多头排列(C>MA20>MA60 & MA20向上) + 双强 RPS20/RPS60 + 反天量换手(<=14%) + 非涨停蓄势 + 缠论二/三买 + CYQ；
2. 收盘版 Hybrid V2 退出：废除阶段一“盘中摸 +6% 即激活盘中 +1% 毛刺保本”，改为“收盘浮盈 >= +8% 后以收盘跌破 +0.5% 保本”，保留 -5% 机械硬止损与阶段二 MA10 主升追踪；
3. 大盘总闸门双确认：在五大宽基满 20 日真 MA20 绿灯（>=4/5）基础上，叠加“宽基 MA20 斜率向上家数 + 全主板站上 MA20 宽度”双确认，拦截假绿灯与诱多黄灯；
4. 执行铁律：彻底废除 G4 高频复选反指，Top 1 违规直接空仓绝不顺延跟风股。
"""

from __future__ import annotations

import bisect
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.evaluator import (
    _apply_sell_slippage,
    _find_next_tradable_sell_open_with_prev,
    is_one_word_limit_down,
    is_one_word_limit_up,
)
from src.backtest.position_sizer import (
    apply_execution_slippage,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from src.backtest.walk_forward import (
    _assert_trade_invariants,
    _collect_benchmark_coverage,
    _compute_benchmark_window_return,
    _evaluate_signal_fixed_t3,
    _is_open_price_exit_reason,
    _settle_limit_down_at_window_end,
    build_daily_mtm_curve,
    compute_equal_weight_market_series,
    evaluate_strict_ma20_regime,
    load_complete_trading_dates,
    load_offline_float_shares_map,
    split_walk_forward_windows,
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
from src.data.universe import classify_stock_board, is_st_or_delisting_name
from src.factors.cyq import calc_cyq_distribution
from src.factors.momentum import evaluate_v2_contraction_signals

# V2 快照缓存版本号（规则变更自动失效重建）
V2_CACHE_SCHEMA_VERSION = "wf_v2_strategy_iter1"

# V2 四维综合权重（保持与体系同构：趋势/控盘/缠论/CYQ）
V2_WEIGHT_TREND = 0.35
V2_WEIGHT_CONTROL = 0.30
V2_WEIGHT_CZSC = 0.20
V2_WEIGHT_CYQ = 0.15


@dataclass(frozen=True)
class HybridV2Config:
    """收盘版 Hybrid V2 退出参数配置（废除盘中 +6% 毛刺保本）。"""

    hard_stop_loss_pct: float = -0.05
    close_be_activate_pct: float = 0.08
    close_be_floor_pct: float = 0.005
    time_stop_days: int = 3
    phase2_activate_pct: float = 0.15
    phase2_profit_floor_pct: float = 0.05
    phase2_ma_exit_window: int = 10
    phase2_trail_dd_pct: float = 0.10
    super_activate_pct: float = 0.40
    super_trail_dd_pct: float = 0.08
    max_hold_days: int = 40


@dataclass(frozen=True)
class MarketGateV2Config:
    """大盘总闸门 V2 配置（支持红灯拦截、仅绿灯与绿灯+斜率+宽度双确认）。"""

    mode: str = "green_dual"  # red_only | green_only | green_dual | green_breadth
    min_above_ma20_count: int = 4
    min_slope_up_count: int = 3
    min_breadth_above_ma20: float = 0.45


def evaluate_v2_market_gate(
    regime: Mapping[str, Any] | None,
    ew_info: Mapping[str, Any] | None,
    gate_cfg: MarketGateV2Config,
) -> Tuple[bool, str]:
    """
    依据当日 dt <= T 零未来函数大盘体制与纯主板宽度，判定是否允许新开仓。
    返回 (是否放行, 判定原因)。
    """
    if not regime or not regime.get("available"):
        return False, "宽基真MA20不可用"

    mode = str(gate_cfg.mode or "green_dual").strip().lower()
    color = str(regime.get("color") or "")
    above_cnt = int(regime.get("above_ma20_count") or 0)
    slope_up_cnt = int(regime.get("slope_up_count") or 0)
    breadth = ew_info.get("breadth_above_ma20") if isinstance(ew_info, Mapping) else None
    breadth_val = float(breadth) if breadth is not None and math.isfinite(float(breadth)) else 0.0

    if mode == "red_only":
        if color == "red":
            return False, "红灯弱市空仓"
        return True, f"非红灯放行({color})"

    if mode == "green_only":
        if color != "green" or above_cnt < int(gate_cfg.min_above_ma20_count):
            return False, f"非绿灯拦截({color}, {above_cnt}/5)"
        return True, f"绿灯放行({above_cnt}/5)"

    if mode == "green_breadth":
        if color != "green" or above_cnt < int(gate_cfg.min_above_ma20_count):
            return False, f"非绿灯拦截({color}, {above_cnt}/5)"
        if breadth_val < float(gate_cfg.min_breadth_above_ma20):
            return False, f"宽度不足({breadth_val*100:.1f}%<{gate_cfg.min_breadth_above_ma20*100:.0f}%)"
        return True, f"绿灯+宽度放行({above_cnt}/5, 宽度{breadth_val*100:.1f}%)"

    # 默认 green_dual：绿灯 + 宽基 MA20 斜率向上 + 全主板宽度三重确认
    if color != "green" or above_cnt < int(gate_cfg.min_above_ma20_count):
        return False, f"非绿灯拦截({color}, {above_cnt}/5)"
    if slope_up_cnt < int(gate_cfg.min_slope_up_count):
        return False, f"宽基MA20斜率不足({slope_up_cnt}/5<{gate_cfg.min_slope_up_count})"
    if breadth_val < float(gate_cfg.min_breadth_above_ma20):
        return False, f"宽度不足({breadth_val*100:.1f}%<{gate_cfg.min_breadth_above_ma20*100:.0f}%)"
    return True, f"双确认放行(绿灯{above_cnt}/5, 斜率{slope_up_cnt}/5, 宽度{breadth_val*100:.1f}%)"


def evaluate_regime_with_slope(
    bstore: BenchmarkStore,
    as_of_date: str,
    min_valid_indices: int = 2,
) -> Dict[str, Any]:
    """在 evaluate_strict_ma20_regime 基础上补齐宽基 MA20 斜率向上家数（严格 dt <= as_of_date）。"""
    base = evaluate_strict_ma20_regime(
        bstore=bstore,
        as_of_date=as_of_date,
        min_valid_indices=min_valid_indices,
        min_bars_for_ma20=MIN_MA20_BARS,
    )
    strict_full = compute_market_regime_offline(
        bstore,
        as_of_date=as_of_date,
        min_valid_indices=1,
        min_bars_for_ma20=MIN_MA20_BARS,
    )
    slope_up_cnt = 0
    if strict_full is not None:
        for it in strict_full.get("indices") or []:
            if it.get("status") == "ok" and it.get("ma20_slope_up") is True:
                slope_up_cnt += 1
    out = dict(base)
    out["slope_up_count"] = slope_up_cnt
    return out


def _score_rps20_inverted_u(rps20: float) -> float:
    """倒 U 型 RPS20 甜点评分（0~100）：75~92 满分甜点，92~96 略降，>97 极端过热显著衰减。"""
    r = float(rps20)
    if r < 60.0:
        return max(0.0, r * 0.5)
    if r < 75.0:
        return 30.0 + (r - 60.0) / 15.0 * 50.0  # 30 -> 80
    if r <= 92.0:
        # 75 -> 88, 84 -> 100, 92 -> 94
        return 100.0 - abs(r - 84.0) * 0.8
    if r <= 96.0:
        return 90.0 - (r - 92.0) * 4.0  # 90 -> 74
    return max(35.0, 74.0 - (r - 96.0) * 10.0)


def score_pullback_v2_components(row: Mapping[str, Any]) -> Tuple[float, float]:
    """
    V2_PULLBACK（强势回踩低吸型）前两维评分（0~100）：
    - trend_score（35%）：倒 U 型 RPS20 甜点 + RPS60 趋势支撑 + MA20 向上；
    - control_score（30%）：T0 温和分歧回踩（-3%~+2%）+ 低 MA5 乖离 + 距 20 日高点轻回撤 + 健康低换手（4%~10%）。
    """
    rps20 = float(row.get("rps_20") or 0.0)
    rps60 = float(row.get("rps_60") or 50.0)
    ma20_up = bool(row.get("ma20_up", False))
    lu_cnt = int(row.get("limit_up_count_20d") or 0)

    # 1. 中期强势基因（倒 U 型抑制极端连板过热）
    s_rps20 = _score_rps20_inverted_u(rps20)
    s_rps60 = min(100.0, max(0.0, rps60))
    trend_score = s_rps20 * 0.55 + s_rps60 * 0.30 + (15.0 if ma20_up else 4.0)
    if lu_cnt >= 3:
        trend_score -= 10.0
    elif lu_cnt == 1:
        trend_score += 5.0
    trend_score = round(min(100.0, max(0.0, trend_score)), 2)

    # 2. T0 分歧回踩与低换手控盘分
    pct_1d = float(row.get("pct_chg_1d") or 0.0)
    bias5 = float(row.get("bias_ma5_pct") or 0.0)
    dd20 = float(row.get("dd_from_20h_pct") or 0.0)
    turn = float(row.get("latest_turnover") or 0.0)
    vol_r5 = float(row.get("vol_ratio_5d") or 1.0)
    cs = float(row.get("close_strength") or 0.5)
    med_amt = float(row.get("median_amount_20d") or 0.0)

    # (a) T0 分歧回踩分（最高 30 分）
    if -3.0 <= pct_1d <= 0.5:
        s_pb = 30.0
    elif 0.5 < pct_1d <= 2.0:
        s_pb = 25.0
    elif -4.0 <= pct_1d < -3.0:
        s_pb = 20.0
    else:
        s_pb = 10.0

    # (b) 低乖离与轻回撤蓄势分（最高 25 分）
    if -2.0 <= bias5 <= 3.5:
        s_bias = 15.0
    elif 3.5 < bias5 <= 5.0:
        s_bias = 10.0
    else:
        s_bias = 5.0

    if -7.0 <= dd20 <= -1.5:
        s_dd = 10.0
    elif -10.0 <= dd20 < -7.0 or -1.5 < dd20 <= 0.0:
        s_dd = 6.0
    else:
        s_dd = 2.0

    # (c) 健康低换手与缩量承接分（最高 30 分）
    if 0.035 <= turn <= 0.10:
        s_turn = 20.0
    elif turn < 0.035:
        s_turn = 14.0
    elif turn <= 0.14:
        s_turn = 11.0
    else:
        s_turn = 0.0

    if 0.55 <= vol_r5 <= 1.05:
        s_vol = 10.0
    elif 0.40 <= vol_r5 < 0.55 or 1.05 < vol_r5 <= 1.30:
        s_vol = 6.0
    else:
        s_vol = 2.0

    # (d) 中军流动性甜点（2~25 亿最高 +15 分）与放量长上影惩罚
    if 2e8 <= med_amt <= 25e8:
        s_liq = 15.0
    elif med_amt > 25e8:
        s_liq = 9.0
    else:
        s_liq = 6.0

    penalty = 15.0 if (vol_r5 >= 1.4 and cs < 0.30) else 0.0
    control_score = round(min(100.0, max(0.0, s_pb + s_bias + s_dd + s_turn + s_vol + s_liq - penalty)), 2)
    return trend_score, control_score


def score_trend_v2_components(row: Mapping[str, Any]) -> Tuple[float, float]:
    """
    V2_TREND（趋势低换手主升型）前两维评分（0~100）：
    基于 IS 大样本实证设计，聚焦机构多头主升（RPS20/RPS60 双强 + 均线多头 + 健康低换手 + 轻回踩蓄势），
    彻底剔除天量高换手（>14%）与当日涨停追高潮。
    """
    rps20 = float(row.get("rps_20") or 0.0)
    rps60 = float(row.get("rps_60") or 50.0)
    lu_cnt = int(row.get("limit_up_count_20d") or 0)

    # 1. 中长期双强趋势分（RPS20/RPS60 双强，对 >=98 轻微封顶不惩罚真龙）
    eff_rps20 = min(98.0, max(0.0, rps20))
    eff_rps60 = min(98.0, max(0.0, rps60))
    trend_score = eff_rps20 * 0.52 + eff_rps60 * 0.43 + (5.0 if lu_cnt in (1, 2) else (2.0 if lu_cnt == 0 else -5.0))
    trend_score = round(min(100.0, max(0.0, trend_score)), 2)

    # 2. 低换手控盘 + 轻回踩蓄势 + 中军流动性分
    pct_1d = float(row.get("pct_chg_1d") or 0.0)
    bias5 = float(row.get("bias_ma5_pct") or 0.0)
    dd20 = float(row.get("dd_from_20h_pct") or 0.0)
    turn = float(row.get("latest_turnover") or 0.0)
    med_amt = float(row.get("median_amount_20d") or 0.0)
    cs = float(row.get("close_strength") or 0.5)
    vol_r5 = float(row.get("vol_ratio_5d") or 1.0)

    # (a) 换手健康度（最高 32 分，4%~9.5% 最优）
    if 0.04 <= turn <= 0.095:
        s_turn = 32.0
    elif 0.025 <= turn < 0.04 or 0.095 < turn <= 0.125:
        s_turn = 24.0
    elif turn <= 0.14:
        s_turn = 13.0
    else:
        s_turn = 0.0

    # (b) 位置蓄势与低乖离（最高 30 分：轻回踩 -5%~-1.2% 蓄势优于追新高尖刺）
    if -5.0 <= dd20 <= -1.2:
        s_dd = 18.0
    elif -8.0 <= dd20 < -5.0:
        s_dd = 13.0
    elif -1.2 < dd20 <= 0.0:
        s_dd = 8.0
    else:
        s_dd = 5.0

    if -2.0 <= bias5 <= 5.5:
        s_bias = 12.0
    elif 5.5 < bias5 <= 8.0:
        s_bias = 7.0
    else:
        s_bias = 4.0

    # (c) 温和推进 / 分歧承接形态（最高 12 分）
    if -2.5 <= pct_1d <= 4.5:
        s_pct = 12.0
    elif -4.0 <= pct_1d < -2.5 or 4.5 < pct_1d <= 6.5:
        s_pct = 8.0
    else:
        s_pct = 3.0

    # (d) 中军流动性甜点（5~25 亿机构主导标的，最高 18 分）
    if 5e8 <= med_amt <= 25e8:
        s_liq = 18.0
    elif 2e8 <= med_amt < 5e8:
        s_liq = 14.0
    elif med_amt > 25e8:
        s_liq = 9.0
    else:
        s_liq = 6.0

    # (e) 威科夫缩量回踩蓄势（LPS）与 ATR 极值收缩共振加分（上限 +8 分）
    contraction = evaluate_v2_contraction_signals(
        dd_from_20h_pct=dd20,
        pct_chg_1d=pct_1d,
        latest_turnover=turn,
        vol_ratio_5d=vol_r5,
        close_strength=cs,
        atr20_pct=float(row.get("atr20_pct") or 0.0),
        atr_ratio_5_20=float(row.get("atr_ratio_5_20") if row.get("atr_ratio_5_20") is not None else 1.0),
        atr5_pct_rank_60d=float(row.get("atr5_pct_rank_60d") if row.get("atr5_pct_rank_60d") is not None else 50.0),
        above_ma20=bool(row.get("above_ma20", True)),
    )
    contraction_bonus = float(contraction["contraction_bonus"])

    penalty = 15.0 if (vol_r5 >= 1.5 and cs < 0.30) else 0.0
    if penalty == 0.0 and vol_r5 >= 1.5 and pct_1d <= -2.0:
        penalty = 5.0
    control_score = round(min(100.0, max(0.0, s_turn + s_dd + s_bias + s_pct + s_liq + contraction_bonus - penalty)), 2)
    return trend_score, control_score


def compute_v2_czsc_bonus_score(czsc_res: Any) -> Tuple[float, List[str]]:
    """计算带缠论二买/三买显式加权的 V2 缠论结构分（0~100）。"""
    base = float(getattr(czsc_res, "czsc_score", 0.0) or 0.0)
    tags: List[str] = []
    bonus = 0.0
    daily = getattr(czsc_res, "daily", None)
    sec = getattr(czsc_res, "secondary", None)
    if daily is not None:
        if bool(getattr(daily, "potential_second_buy", False)):
            bonus += 12.0
            tags.append("日线二买")
        if bool(getattr(daily, "potential_third_buy", False)):
            bonus += 12.0
            tags.append("日线三买")
        if bool(getattr(daily, "bottom_divergence", False)):
            bonus += 6.0
            tags.append("日线底背驰")
        if bool(getattr(daily, "top_divergence", False)):
            bonus -= 10.0
            tags.append("日线顶背驰预警")
    if sec is not None:
        if bool(getattr(sec, "potential_second_buy", False)) or bool(getattr(sec, "potential_third_buy", False)):
            bonus += 6.0
            tags.append("周线二/三买共振")
    return round(min(100.0, max(0.0, base + bonus)), 2), tags


def simulate_hybrid_v2_exit(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    next_market_date: str | None,
    risk_cfg: SmallCapRiskConfig,
    hybrid_cfg: HybridV2Config | None = None,
    open_gap_range_pct: Tuple[float, float] | None = None,
) -> Dict[str, Any]:
    """
    收盘版 Hybrid V2 单笔交易模拟引擎（严格零未来函数、A 股 T+1、涨跌停滑点钳位与期末跌停盯市）：
    1. 入场：T+1 开盘加买滑点，严格剔除停牌、一字涨停、超出冷静开盘区与买不起 1 手；
    2. 阶段一（未收盘确认浮盈 >= +15%）：
       - 盘中机械硬止损 -5%（跳空低开按 open，遇一字跌停顺延至下一可成交日 open，封死至期末按跌停价盯市）；
       - 核心修复：废除盘中 +6% 毛刺保本，改为「收盘浮盈 >= +8% 激活保本，之后仅当收盘价 <= 成本*(1+0.5%) 按收盘价离场」；
       - 弱势时间止损：买入满 time_stop_days 个交易日收盘仍未脱离成本区按收盘平仓；
    3. 阶段二（收盘浮盈 >= +15% 晋级主升格局）：
       - 成本 +5% 硬盈利底线保护（盘中触发防大肉倒亏）；
       - 收盘有效跌破 MA10（< 0.995*MA10）离场；
       - 常规主升按最高收盘回撤 10% 止盈；超级主升（>= +40%）收紧至 8% 或阴破 MA5（跌 <= -3%）。
    """
    hcfg = hybrid_cfg or HybridV2Config()
    eff_slip = float(risk_cfg.slippage_pct)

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
        if gap_pct < float(open_gap_range_pct[0]) or gap_pct > float(open_gap_range_pct[1]):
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

    buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
    entry_price = apply_execution_slippage(raw_open, "buy", eff_slip, limit_up_price=buy_limit_up)
    pos = calculate_single_stock_position(entry_price, risk_cfg)
    if pos.shares < 100:
        return {
            "status": "unaffordable_capital",
            "entry_date": str(b1["dt"]),
            "entry_price": round(entry_price, 4),
            "note": f"买 1 手超出当前权益 {risk_cfg.account_capital:.0f} 元",
        }

    entry_date = str(b1["dt"])
    hard_stop_px = round(entry_price * (1.0 + float(hcfg.hard_stop_loss_pct)), 4)
    be_activate_px = entry_price * (1.0 + float(hcfg.close_be_activate_pct))
    be_close_floor_px = round(entry_price * (1.0 + float(hcfg.close_be_floor_pct)), 4)
    phase2_activate_px = entry_price * (1.0 + float(hcfg.phase2_activate_pct))
    phase2_floor_px = round(entry_price * (1.0 + float(hcfg.phase2_profit_floor_pct)), 4)
    ma_win = max(5, int(hcfg.phase2_ma_exit_window))
    hold_limit = max(2, int(hcfg.max_hold_days))

    close_history: List[float] = [float(b["close"]) for b in prior_bars]
    close_history.append(float(b1["close"]))
    peak_close = max(entry_price, float(b1["close"]))
    close_be_armed = bool(peak_close >= be_activate_px)
    in_phase2 = bool(peak_close >= phase2_activate_px)

    max_idx = min(len(future_bars), hold_limit)
    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = "holding_to_end"
    hold_days = max_idx

    def _exit_on_limit_down_or_close(
        bar_idx: int,
        bar_obj: Mapping[str, Any],
        prev_c_val: float,
        is_ld: bool,
        reason_tag: str,
    ) -> Tuple[str | None, float | None, str, int]:
        if is_ld:
            d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(
                future_bars, bar_idx + 1, float(bar_obj["close"])
            )
            if d_dt is None or d_px is None or d_prev_c is None:
                return None, None, reason_tag, len(future_bars)
            hd = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), bar_idx + 1)
            return d_dt, _apply_sell_slippage(d_px, d_prev_c, eff_slip), f"{reason_tag}_ld_delayed", hd
        return str(bar_obj["dt"]), _apply_sell_slippage(float(bar_obj["close"]), prev_c_val, eff_slip), reason_tag, bar_idx + 1

    for idx in range(1, max_idx):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"])
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        close_history.append(bar_close)
        pct_day = (bar_close - prev_c) / max(prev_c, 1e-9)

        limit_down = is_one_word_limit_down(
            prev_close=prev_c,
            bar_open=bar_open,
            bar_high=bar_high,
            bar_low=bar_low,
            bar_close=bar_close,
        )

        # === 阶段一：试错防守期（盘中仅保留 -5% 灾难硬止损；保本严格按收盘判定）===
        if not in_phase2:
            if bar_low <= hard_stop_px + 1e-9:
                if limit_down:
                    ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(
                        idx, bar, prev_c, True, "hybrid_v2_p1_hard_stop(-5%)"
                    )
                    if ex_dt is None or ex_px is None:
                        return _settle_limit_down_at_window_end(
                            future_bars=future_bars,
                            t0_close=t0_close,
                            entry_date=entry_date,
                            entry_price=entry_price,
                            shares=pos.shares,
                            risk_cfg=risk_cfg,
                            reason_prefix="hybrid_v2_p1_hard_stop",
                            phase2_activated=False,
                        )
                    exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                elif bar_open < hard_stop_px:
                    exit_date = str(bar["dt"])
                    exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                    exit_reason = "hybrid_v2_p1_hard_stop(-5%)_gap_open"
                    hold_days = idx + 1
                else:
                    exit_date = str(bar["dt"])
                    exit_price = _apply_sell_slippage(hard_stop_px, prev_c, eff_slip)
                    exit_reason = "hybrid_v2_p1_hard_stop(-5%)"
                    hold_days = idx + 1
                break

            # 已激活收盘保本（前日收盘曾 >= +8%）：仅当今日收盘 <= +0.5% 才收盘止盈离场
            if close_be_armed and bar_close <= be_close_floor_px + 1e-9:
                ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(
                    idx, bar, prev_c, limit_down, "hybrid_v2_p1_close_breakeven(+0.5%)"
                )
                if ex_dt is None or ex_px is None:
                    return _settle_limit_down_at_window_end(
                        future_bars=future_bars,
                        t0_close=t0_close,
                        entry_date=entry_date,
                        entry_price=entry_price,
                        shares=pos.shares,
                        risk_cfg=risk_cfg,
                        reason_prefix="hybrid_v2_p1_close_be",
                        phase2_activated=False,
                    )
                exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                break

            peak_close = max(peak_close, bar_close)
            if peak_close >= be_activate_px:
                close_be_armed = True
            if peak_close >= phase2_activate_px:
                in_phase2 = True
            elif (
                idx == (int(hcfg.time_stop_days) - 1)
                and bar_close <= entry_price * (1.0 + pos.roundtrip_breakeven_pct)
            ):
                ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(
                    idx, bar, prev_c, limit_down, f"hybrid_v2_p1_time_stop_{int(hcfg.time_stop_days)}d"
                )
                if ex_dt is None or ex_px is None:
                    return _settle_limit_down_at_window_end(
                        future_bars=future_bars,
                        t0_close=t0_close,
                        entry_date=entry_date,
                        entry_price=entry_price,
                        shares=pos.shares,
                        risk_cfg=risk_cfg,
                        reason_prefix="hybrid_v2_p1_time_stop",
                        phase2_activated=False,
                    )
                exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                break
            continue

        # === 阶段二：真主升格局期（收盘已确认 >= +15%）===
        if bar_low <= phase2_floor_px + 1e-9:
            if limit_down:
                ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(
                    idx, bar, prev_c, True, "hybrid_v2_p2_profit_floor(+5%)"
                )
                if ex_dt is None or ex_px is None:
                    return _settle_limit_down_at_window_end(
                        future_bars=future_bars,
                        t0_close=t0_close,
                        entry_date=entry_date,
                        entry_price=entry_price,
                        shares=pos.shares,
                        risk_cfg=risk_cfg,
                        reason_prefix="hybrid_v2_p2_floor",
                        phase2_activated=True,
                    )
                exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
            elif bar_open < phase2_floor_px:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "hybrid_v2_p2_profit_floor_gap_open(+5%)"
                hold_days = idx + 1
            else:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(phase2_floor_px, prev_c, eff_slip)
                exit_reason = "hybrid_v2_p2_profit_floor(+5%)"
                hold_days = idx + 1
            break

        peak_close = max(peak_close, bar_close)
        peak_gain = (peak_close - entry_price) / max(entry_price, 1e-9)
        ma_life = float(np.mean(close_history[-ma_win:])) if len(close_history) >= ma_win else None
        ma5_val = float(np.mean(close_history[-5:])) if len(close_history) >= 5 else None

        trigger_tag: str | None = None
        if peak_gain >= float(hcfg.super_activate_pct):
            if bar_close <= peak_close * (1.0 - float(hcfg.super_trail_dd_pct)):
                trigger_tag = "hybrid_v2_p2_super_dd(-8%)"
            elif ma5_val is not None and bar_close < ma5_val * 0.995 and pct_day <= -0.03:
                trigger_tag = "hybrid_v2_p2_super_ma5_drop"
        if trigger_tag is None and bar_close <= peak_close * (1.0 - float(hcfg.phase2_trail_dd_pct)):
            trigger_tag = "hybrid_v2_p2_trail_dd(-10%)"
        if trigger_tag is None and ma_life is not None and bar_close < ma_life * 0.995:
            trigger_tag = f"hybrid_v2_p2_ma{ma_win}_break"

        if trigger_tag is not None:
            ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(idx, bar, prev_c, limit_down, trigger_tag)
            if ex_dt is None or ex_px is None:
                return _settle_limit_down_at_window_end(
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_date=entry_date,
                    entry_price=entry_price,
                    shares=pos.shares,
                    risk_cfg=risk_cfg,
                    reason_prefix=trigger_tag,
                    phase2_activated=True,
                )
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
            break

    # 持有至窗口末日 / 最大持仓上限时按收盘价结算
    if exit_date is None or exit_price is None:
        end_idx = max_idx - 1
        end_bar = future_bars[end_idx]
        prev_end_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
        end_ld = is_one_word_limit_down(
            prev_close=prev_end_c,
            bar_open=end_bar["open"],
            bar_high=end_bar["high"],
            bar_low=end_bar["low"],
            bar_close=end_bar["close"],
        )
        ex_dt, ex_px, ex_r, hd = _exit_on_limit_down_or_close(
            end_idx,
            end_bar,
            prev_end_c,
            end_ld,
            "hybrid_v2_max_hold" if len(future_bars) >= hold_limit else "holding_to_end",
        )
        if ex_dt is None or ex_px is None:
            return _settle_limit_down_at_window_end(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_date=entry_date,
                entry_price=entry_price,
                shares=pos.shares,
                risk_cfg=risk_cfg,
                reason_prefix="hybrid_v2_end",
                phase2_activated=in_phase2,
            )
        exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd

    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=risk_cfg,
        shares=pos.shares,
    )
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": int(hold_days),
        "planned_shares": int(pos.shares),
        "phase2_activated": bool(in_phase2),
        "close_be_armed": bool(close_be_armed),
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "exit_reason": exit_reason,
        "is_win": float(trade_res["net_return_pct"]) > 0.0,
    }


def build_v2_feature_panel(
    bars_df: pd.DataFrame,
    float_shares_map: Mapping[str, float],
    stock_names: Mapping[str, str],
) -> pd.DataFrame:
    """
    向量化预计算全主板全周期特征面板（每行严格仅依赖 dt <= T 历史滑窗，零未来函数）。
    供 V2_PULLBACK 与 V2_TREND 共享，避免重复扫描全市场 70 万行。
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
    df["prev_close"] = g["close"].shift(1)
    df["pct_chg_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].clip(lower=1e-9) * 100.0
    df["ret_5d"] = df["close"] / g["close"].shift(5).clip(lower=1e-9) - 1.0
    df["ret_20d"] = df["close"] / g["close"].shift(20).clip(lower=1e-9) - 1.0
    df["ret_60d"] = df["close"] / g["close"].shift(60).clip(lower=1e-9) - 1.0

    df["ma5"] = g["close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma10"] = g["close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    df["ma20"] = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["ma60"] = g["close"].transform(lambda s: s.rolling(60, min_periods=60).mean())
    df["ma20_prev5"] = g["ma20"].shift(5)
    df["ma20_up"] = (df["ma20"] >= df["ma20_prev5"]).fillna(False)

    df["bias_ma5_pct"] = (df["close"] - df["ma5"]) / df["ma5"].clip(lower=1e-9) * 100.0
    df["amp_1d"] = (df["high"] - df["low"]) / df["prev_close"].clip(lower=1e-9)
    df["avg_amplitude_20d"] = g["amp_1d"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["median_amount_20d"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).median())
    df["max_gain_20d"] = g["pct_chg_1d"].transform(lambda s: s.rolling(20, min_periods=20).max()) / 100.0
    df["limit_up_count_20d"] = (
        (df["pct_chg_1d"] >= 9.5)
        .astype(np.int32)
        .groupby(df["symbol"])
        .transform(lambda s: s.rolling(20, min_periods=20).sum())
    )

    df["vol_ma5_prev"] = g["volume"].transform(lambda s: s.shift(1).rolling(5, min_periods=5).mean())
    df["vol_ma20_prev"] = g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=20).mean())
    df["vol_ratio_5d"] = df["volume"] / df["vol_ma5_prev"].clip(lower=1.0)
    df["vol_ratio_5_20"] = (
        g["volume"].transform(lambda s: s.rolling(5, min_periods=5).mean())
        / g["volume"].transform(lambda s: s.rolling(20, min_periods=20).mean()).clip(lower=1.0)
    )
    hl = (df["high"] - df["low"]).clip(lower=1e-6)
    one_word = hl <= (df["close"] * 1e-4).clip(lower=1e-6)
    raw_cs = ((df["close"] - df["low"]) / hl).clip(0.0, 1.0)
    df["close_strength"] = np.where(
        one_word,
        np.where(df["pct_chg_1d"] >= 5.0, 1.0, np.where(df["pct_chg_1d"] <= -5.0, 0.0, 0.5)),
        raw_cs,
    )
    df["high_20d"] = g["high"].transform(lambda s: s.rolling(20, min_periods=10).max())
    df["dd_from_20h_pct"] = (df["close"] / df["high_20d"].clip(lower=1e-9) - 1.0) * 100.0
    df["above_ma20"] = (df["close"] >= df["ma20"]).fillna(False)

    # 多周期 ATR 与近 60 日波动率收缩分位（严格 dt <= T，零未来函数）
    tr_raw = np.maximum(
        (df["high"] - df["low"]).to_numpy(dtype=np.float64),
        np.maximum(
            np.abs((df["high"] - df["prev_close"]).to_numpy(dtype=np.float64)),
            np.abs((df["low"] - df["prev_close"]).to_numpy(dtype=np.float64)),
        ),
    )
    df["_tr"] = np.where(df["prev_close"].notna(), tr_raw, (df["high"] - df["low"]).to_numpy(dtype=np.float64))
    df["atr20_pct"] = (
        df.groupby("symbol", sort=False)["_tr"].transform(lambda s: s.rolling(20, min_periods=2).mean())
        / df["close"].clip(lower=1e-9)
    ).fillna(0.0)
    df["atr5_pct"] = (
        df.groupby("symbol", sort=False)["_tr"].transform(lambda s: s.rolling(5, min_periods=2).mean())
        / df["close"].clip(lower=1e-9)
    ).fillna(0.0)
    df["atr_ratio_5_20"] = np.where(
        df["atr20_pct"] > 1e-9,
        (df["atr5_pct"] / df["atr20_pct"]).round(4),
        1.0,
    )
    df["atr5_pct_rank_60d"] = (
        df.groupby("symbol", sort=False)["atr5_pct"]
        .transform(lambda s: s.rolling(60, min_periods=10).rank(pct=True, method="max") * 100.0)
        .fillna(50.0)
        .round(2)
    )
    df.drop(columns=["_tr"], inplace=True)

    # 换手率（小数口径）与 5 日均换手
    tr_raw = df["turnover_rate"].fillna(0.0).to_numpy(dtype=np.float64) if "turnover_rate" in df.columns else np.zeros(len(df))
    fs_arr = df["symbol"].map(float_shares_map).fillna(0.0).to_numpy(dtype=np.float64)
    vol_arr = df["volume"].to_numpy(dtype=np.float64)
    tr_dec = np.where(tr_raw > 0.0, tr_raw / 100.0, np.where(fs_arr > 0.0, vol_arr / np.maximum(fs_arr, 1.0), 0.0))
    df["latest_turnover"] = np.clip(tr_dec, 0.0, 1.0)
    df["avg_turnover_5d"] = df.groupby("symbol", sort=False)["latest_turnover"].transform(
        lambda s: s.rolling(5, min_periods=5).mean()
    )
    df["is_one_word_low_vol_lu"] = one_word & (df["pct_chg_1d"] >= 9.5) & (df["latest_turnover"] < 0.02)

    # 横截面百分位 RPS（严格按单日 dt 分组，零未来函数）
    df["dt_str"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["rps_5"] = (df.groupby("dt_str")["ret_5d"].rank(pct=True, method="average") * 100.0).round(2)
    df["rps_20"] = (df.groupby("dt_str")["ret_20d"].rank(pct=True, method="average") * 100.0).round(2)
    df["rps_60"] = (df.groupby("dt_str")["ret_60d"].rank(pct=True, method="average") * 100.0).round(2)

    # Stage 1 统一基础活跃主板池标记（对齐现网 2 万主板硬门槛）
    df["stage1_ok"] = (
        df["ma60"].notna()
        & (df["close"] <= 155.0)
        & (df["close"] > 1.0)
        & (df["median_amount_20d"] >= 1e8)
        & (df["avg_amplitude_20d"] >= 0.038)
        & (df["avg_turnover_5d"] >= 0.03)
        & (df["max_gain_20d"] >= 0.05)
        & (~df["is_one_word_low_vol_lu"])
    )
    return df


def _score_day_v2_candidates(
    day_df: pd.DataFrame,
    mode: str,
    sym_history_df_map: Mapping[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    stock_names: Mapping[str, str],
    risk_cfg: SmallCapRiskConfig,
    stage2_shortlist_n: int = 25,
    top_n: int = 20,
    max_bias_ma5: float | None = None,
    max_turnover: float = 0.14,
) -> List[Dict[str, Any]]:
    """对单日截断面板执行 V2_PULLBACK 或 V2_TREND 严选、CYQ 与 czsc==1.0.2 四维合成。"""
    sub = day_df.loc[day_df["stage1_ok"]].copy()
    if sub.empty:
        return []

    if mode == "v2_pullback":
        eff_bias_max = 5.0 if max_bias_ma5 is None else float(max_bias_ma5)
        mask = (
            (sub["close"] >= sub["ma20"])
            & (sub["ma20"] >= sub["ma60"])
            & (sub["rps_20"] >= 70.0)
            & (sub["pct_chg_1d"] >= -4.0)
            & (sub["pct_chg_1d"] <= 2.5)
            & (sub["bias_ma5_pct"] >= -3.5)
            & (sub["bias_ma5_pct"] <= eff_bias_max)
            & (sub["latest_turnover"] <= float(max_turnover))
            & (sub["limit_up_count_20d"] <= 3)
        )
        scorer = score_pullback_v2_components
    elif mode == "v2_trend":
        eff_bias_max = 8.0 if max_bias_ma5 is None else float(max_bias_ma5)
        mask = (
            (sub["close"] > sub["ma20"])
            & (sub["ma20"] > sub["ma60"])
            & (sub["ma20_up"])
            & (sub["rps_20"] >= 80.0)
            & (sub["rps_60"] >= 70.0)
            & (sub["pct_chg_1d"] >= -4.0)
            & (sub["pct_chg_1d"] <= 6.5)
            & (sub["bias_ma5_pct"] <= eff_bias_max)
            & (sub["latest_turnover"] <= float(max_turnover))
            & (sub["limit_up_count_20d"] <= 3)
        )
        scorer = score_trend_v2_components
    else:
        raise ValueError(f"未知 V2 选股流派: {mode}")

    cand_df = sub.loc[mask].copy()
    if cand_df.empty:
        return []

    pre_rows: List[Dict[str, Any]] = []
    for rec in cand_df.to_dict("records"):
        t_sc, c_sc = scorer(rec)
        pre_score = (t_sc * V2_WEIGHT_TREND + c_sc * V2_WEIGHT_CONTROL) / (V2_WEIGHT_TREND + V2_WEIGHT_CONTROL)
        rec["v2_trend_score"] = t_sc
        rec["v2_control_score"] = c_sc
        rec["v2_pre_score"] = round(pre_score, 3)
        pre_rows.append(rec)

    pre_rows.sort(key=lambda x: (x["v2_pre_score"], x["v2_trend_score"], x["rps_20"]), reverse=True)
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

        # 210 日归一化 CYQ（严格截断 <= T）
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
        # czsc==1.0.2 多周期缠论结构（日线+周线，严格截断 <= T）
        czsc_res = analyze_multi_period(sym_cut, bars_60m_df=None, use_weekly_fallback=True)
        czsc_v2_score, czsc_tags = compute_v2_czsc_bonus_score(czsc_res)

        final_score = round(
            rec["v2_trend_score"] * V2_WEIGHT_TREND
            + rec["v2_control_score"] * V2_WEIGHT_CONTROL
            + czsc_v2_score * V2_WEIGHT_CZSC
            + float(cyq_res.cyq_score) * V2_WEIGHT_CYQ,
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
                "dd_from_20h_pct": round(float(rec["dd_from_20h_pct"]), 2),
                "latest_turnover": round(float(rec["latest_turnover"]), 6),
                "vol_ratio_5d": round(float(rec["vol_ratio_5d"]), 3),
                "close_strength": round(float(rec["close_strength"]), 4),
                "rps_20": round(float(rec["rps_20"]), 2),
                "rps_60": round(float(rec["rps_60"]), 2),
                "limit_up_count_20d": int(rec["limit_up_count_20d"]),
                "median_amount_20d": round(float(rec["median_amount_20d"]), 2),
                "v2_trend_score": rec["v2_trend_score"],
                "v2_control_score": rec["v2_control_score"],
                "czsc_score": czsc_v2_score,
                "czsc_tags": czsc_tags,
                "cyq_score": round(float(cyq_res.cyq_score), 2),
                "final_score": final_score,
                "planned_shares": int(pos_plan.shares),
                "capital_utilization_pct": float(pos_plan.capital_utilization_pct),
            }
        )

    scored.sort(key=lambda x: (x["final_score"], x["v2_trend_score"], x["v2_control_score"]), reverse=True)
    out = scored[: max(1, int(top_n))]
    for rk, item in enumerate(out, start=1):
        item["rank"] = rk
    return out


def build_or_load_v2_snapshots(
    settings: AppSettings | None = None,
    warmup_days: int = 60,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """构建或加载 184 日 V2_PULLBACK 与 V2_TREND 每日 Top 20 快照及大盘双确认体制。"""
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
                meta.get("cache_schema_version") == V2_CACHE_SCHEMA_VERSION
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

    ew_df = compute_equal_weight_market_series(all_bars, complete_dates, mainboard_only=True)
    ew_by_date: Dict[str, Dict[str, Any]] = {}
    for row in ew_df.itertuples(index=False):
        ew_by_date[str(row.dt_str)] = {
            "ew_ret": round(float(row.ew_ret), 6),
            "ew_nav": round(float(row.ew_nav), 6),
            "breadth_above_ma20": round(float(row.breadth_above_ma20), 4) if pd.notna(row.breadth_above_ma20) else None,
        }

    regime_by_date: Dict[str, Dict[str, Any]] = {
        dt: evaluate_regime_with_slope(bstore, as_of_date=dt, min_valid_indices=2)
        for dt in eval_dates
    }

    panel = build_v2_feature_panel(all_bars, float_shares_map=float_shares_map, stock_names=stock_names)
    sym_history_map: Dict[str, pd.DataFrame] = {
        str(sym): grp[["symbol", "dt", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]]
        for sym, grp in panel.groupby("symbol", sort=False)
    }
    panel_by_dt: Dict[str, pd.DataFrame] = {
        str(dt_str): grp for dt_str, grp in panel.groupby("dt_str", sort=False)
    }

    pullback_snaps: Dict[str, Dict[str, Any]] = {}
    trend_snaps: Dict[str, Dict[str, Any]] = {}
    for dt in eval_dates:
        day_df = panel_by_dt.get(dt)
        as_of_ts = pd.Timestamp(f"{dt} 23:59:59")
        if day_df is None or day_df.empty:
            pb_cands, tr_cands = [], []
        else:
            pb_cands = _score_day_v2_candidates(
                day_df=day_df,
                mode="v2_pullback",
                sym_history_df_map=sym_history_map,
                as_of_ts=as_of_ts,
                stock_names=stock_names,
                risk_cfg=risk_cfg,
                stage2_shortlist_n=25,
                top_n=20,
            )
            tr_cands = _score_day_v2_candidates(
                day_df=day_df,
                mode="v2_trend",
                sym_history_df_map=sym_history_map,
                as_of_ts=as_of_ts,
                stock_names=stock_names,
                risk_cfg=risk_cfg,
                stage2_shortlist_n=25,
                top_n=20,
            )
        pullback_snaps[dt] = {
            "as_of_date": dt,
            "market_regime": regime_by_date[dt],
            "ew_market": ew_by_date.get(dt, {}),
            "candidates": pb_cands,
        }
        trend_snaps[dt] = {
            "as_of_date": dt,
            "market_regime": regime_by_date[dt],
            "ew_market": ew_by_date.get(dt, {}),
            "candidates": tr_cands,
        }

    payload: Dict[str, Any] = {
        "meta": {
            "cache_schema_version": V2_CACHE_SCHEMA_VERSION,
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
        "v2_pullback_snapshots": pullback_snaps,
        "v2_trend_snapshots": trend_snaps,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _build_symbol_bar_index(bars_df: pd.DataFrame) -> Dict[str, Tuple[List[str], List[Dict[str, Any]]]]:
    """构建按 symbol 索引的升序日线列表（含 dt 字符串数组，供 bisect 零前视 O(logN) 切片）。"""
    if bars_df is None or bars_df.empty:
        return {}
    work = bars_df[["symbol", "dt", "open", "high", "low", "close", "volume", "amount"]].copy()
    work["dt"] = pd.to_datetime(work["dt"])
    work = work.sort_values(["symbol", "dt"], ascending=True)
    work["dt_str"] = work["dt"].dt.strftime("%Y-%m-%d")
    out: Dict[str, Tuple[List[str], List[Dict[str, Any]]]] = {}
    for sym, grp in work.groupby("symbol", sort=False):
        dts = grp["dt_str"].tolist()
        bars = [
            {
                "dt": d,
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
                "amount": float(a),
            }
            for d, o, h, l, c, v, a in zip(
                dts,
                grp["open"].to_numpy(dtype=np.float64),
                grp["high"].to_numpy(dtype=np.float64),
                grp["low"].to_numpy(dtype=np.float64),
                grp["close"].to_numpy(dtype=np.float64),
                grp["volume"].to_numpy(dtype=np.float64),
                grp["amount"].to_numpy(dtype=np.float64),
            )
        ]
        out[str(sym)] = (dts, bars)
    return out


def run_single_v2_window_backtest(
    snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    window_dates: Sequence[str],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    bench_bars: pd.DataFrame,
    risk_cfg: SmallCapRiskConfig,
    exit_mode: str = "hybrid_v2",  # hybrid_v2 | fixed_t3
    hybrid_cfg: HybridV2Config | None = None,
    gate_cfg: MarketGateV2Config | None = None,
    open_gap_range_pct: Tuple[float, float] | None = None,
    top1_max_bias_ma5: float | None = None,
    top1_max_turnover: float | None = None,
) -> Dict[str, Any]:
    """
    严格按 MAX_HOLDINGS=1 动态复利单槽位、Top 1 违规不顺延、dt <= window_end 零前视截断，
    执行单窗口（全样本 / IS 独立 2 万 / OOS 独立 2 万）回测并输出全套绩效指标。
    """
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
        "top1_rule_blocked": 0,
        "untradable_limit_up": 0,
        "untradable_suspended": 0,
        "skipped_open_gap": 0,
        "unaffordable_capital": 0,
        "pending_future_bars": 0,
    }
    exit_reason_counts: Dict[str, int] = {}
    phase2_count = 0
    close_be_armed_count = 0

    eff_gate = gate_cfg or MarketGateV2Config(mode="green_dual")
    eff_hcfg = hybrid_cfg or HybridV2Config()

    for dt in w_dates:
        # 严格互斥交收检查（收盘卖出需等次日开新仓，早盘/跌停开盘卖出可于当日收盘选新股次日买）
        if locked_until_exit_date is not None:
            if dt < locked_until_exit_date:
                continue
            if dt == locked_until_exit_date and not locked_exit_is_open:
                # 当日收盘卖出后，收盘时资金释放，可按当日收盘信号在次日 T+1 开盘入场（与 walk_forward.py 100% 一致）
                pass

        reg = regime_by_date.get(dt)
        ew_info = ew_by_date.get(dt)
        gate_ok, _ = evaluate_v2_market_gate(reg, ew_info, eff_gate)
        if not gate_ok:
            skip_counts["gate_blocked"] += 1
            continue

        snap = snapshots.get(dt) or {}
        cands = snap.get("candidates") or []
        if not cands:
            skip_counts["no_candidate"] += 1
            continue

        # 铁律：只看 Top 1，违规直接空仓，严禁顺延 Rank #2~5 跟风股
        top1 = cands[0]
        if top1_max_bias_ma5 is not None:
            b5 = top1.get("bias_ma5_pct")
            if b5 is not None and float(b5) > float(top1_max_bias_ma5):
                skip_counts["top1_rule_blocked"] += 1
                continue
        if top1_max_turnover is not None:
            t_raw = float(top1.get("latest_turnover") or 0.0)
            t_dec = t_raw / 100.0 if t_raw > 1.5 else t_raw
            if t_dec > float(top1_max_turnover):
                skip_counts["top1_rule_blocked"] += 1
                continue

        sym = str(top1["symbol"])
        t0_close = float(top1["latest_close"])
        nxt_dt = next_date_map.get(dt)
        if nxt_dt is None:
            skip_counts["pending_future_bars"] += 1
            continue

        indexed = bar_index.get(sym)
        if not indexed:
            skip_counts["pending_future_bars"] += 1
            continue
        sym_dts, sym_bars = indexed
        # 严格截断历史 <= dt 与未来 (dt, win_end]（bisect 零前视 O(logN)）
        pos_after_dt = bisect.bisect_right(sym_dts, dt)
        pos_end = bisect.bisect_right(sym_dts, win_end)
        prior_bars = sym_bars[:pos_after_dt]
        future_bars = sym_bars[pos_after_dt:pos_end]
        if not prior_bars or not future_bars:
            skip_counts["pending_future_bars"] += 1
            continue

        dyn_rcfg = risk_cfg.model_copy(update={"account_capital": max(1.0, round(current_equity, 2))})
        if exit_mode == "fixed_t3":
            sim = _evaluate_signal_fixed_t3(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=nxt_dt,
                risk_cfg=dyn_rcfg,
                open_gap_range_pct=open_gap_range_pct,
                enable_hard_stop=True,
            )
        else:
            sim = simulate_hybrid_v2_exit(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=nxt_dt,
                risk_cfg=dyn_rcfg,
                hybrid_cfg=eff_hcfg,
                open_gap_range_pct=open_gap_range_pct,
            )

        status = str(sim.get("status") or "")
        if status != "evaluated":
            if status in skip_counts:
                skip_counts[status] += 1
            else:
                skip_counts["pending_future_bars"] += 1
            continue

        shares = int(sim["planned_shares"])
        entry_px = float(sim["entry_price"])
        exit_px = float(sim["exit_price"])
        buy_amt = round(entry_px * shares, 2)
        net_pnl = round(float(sim["net_pnl"]), 2)
        eq_before = round(current_equity, 2)
        eq_after = round(eq_before + net_pnl, 2)
        current_equity = eq_after
        ex_dt = str(sim["exit_date"])
        ex_reason = str(sim.get("exit_reason") or "")
        locked_until_exit_date = ex_dt
        locked_exit_is_open = _is_open_price_exit_reason(ex_reason)

        exit_reason_counts[ex_reason] = exit_reason_counts.get(ex_reason, 0) + 1
        if sim.get("phase2_activated"):
            phase2_count += 1
        if sim.get("close_be_armed"):
            close_be_armed_count += 1

        trades.append(
            {
                "as_of_date": dt,
                "symbol": sym,
                "name": str(top1.get("name") or sym),
                "entry_date": str(sim["entry_date"]),
                "entry_price": entry_px,
                "exit_date": ex_dt,
                "exit_price": exit_px,
                "hold_days": int(sim["hold_days"]),
                "shares": shares,
                "buy_amount": buy_amt,
                "equity_before": eq_before,
                "equity_after": eq_after,
                "net_pnl": net_pnl,
                "net_return_pct": round(float(sim["stock_return_pct"]), 3),
                "total_fees": round(float(sim["total_fees"]), 2),
                "exit_reason": ex_reason,
                "is_win": bool(sim["is_win"]),
                "phase2_activated": bool(sim.get("phase2_activated", False)),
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

    total_ret_pct = round((current_equity / init_cap - 1.0) * 100.0, 2)
    nav = round(current_equity / init_cap, 4)
    mtm_mdd = float(mtm_summary["daily_mtm_mdd_pct"])

    # 平仓点最大回撤
    peak_c = init_cap
    closed_mdd = 0.0
    for t in trades:
        eq_a = float(t["equity_after"])
        if eq_a > peak_c:
            peak_c = eq_a
        dd_c = (peak_c - eq_a) / peak_c * 100.0 if peak_c > 0 and eq_a < peak_c else 0.0
        closed_mdd = max(closed_mdd, dd_c)

    ann_ret = ((current_equity / init_cap) ** (252.0 / max(1, len(w_dates))) - 1.0) * 100.0 if current_equity > 0 else -100.0
    calmar = round(ann_ret / mtm_mdd, 2) if mtm_mdd > 0.05 else (99.0 if ann_ret > 0 else 0.0)

    wins = [float(t["net_return_pct"]) for t in trades if t["is_win"]]
    losses = [float(t["net_return_pct"]) for t in trades if not t["is_win"]]
    win_rate = round(len(wins) / len(trades) * 100.0, 2) if trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    payoff = round(avg_win / abs(avg_loss), 2) if avg_loss < -1e-9 else (99.0 if avg_win > 0 else 0.0)
    sum_win_pnl = sum(float(t["net_pnl"]) for t in trades if float(t["net_pnl"]) > 0.0)
    sum_loss_pnl = abs(sum(float(t["net_pnl"]) for t in trades if float(t["net_pnl"]) < 0.0))
    pf = round(sum_win_pnl / sum_loss_pnl, 2) if sum_loss_pnl > 1e-6 else (99.0 if sum_win_pnl > 0 else 0.0)
    total_fees = round(sum(float(t["total_fees"]) for t in trades), 2)

    # 基准收益与超额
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
        "initial_capital": init_cap,
        "final_equity": round(current_equity, 2),
        "nav": nav,
        "total_return_pct": total_ret_pct,
        "annualized_return_pct": round(ann_ret, 2),
        "daily_mtm_mdd_pct": round(mtm_mdd, 2),
        "closed_mdd_pct": round(closed_mdd, 2),
        "calmar_ann_mtm": calmar,
        "executed_trades": len(trades),
        "win_rate_pct": win_rate,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "total_fees": total_fees,
        "exposure_pct": mtm_summary["exposure_pct"],
        "csi300_return_pct": csi_ret,
        "excess_vs_csi300_pct": excess_csi,
        "ew_mainboard_return_pct": ew_ret_pct,
        "excess_vs_ew_mainboard_pct": excess_ew,
        "phase2_count": phase2_count,
        "close_be_armed_count": close_be_armed_count,
        "monthly_returns": mtm_summary["monthly_returns"],
        "skip_breakdown": skip_counts,
        "exit_reason_breakdown": exit_reason_counts,
        "trades": trades,
    }


def compute_v2_cross_section_diagnostics(
    snapshots: Mapping[str, Mapping[str, Any]],
    eval_dates: Sequence[str],
    is_dates: Sequence[str],
    oos_dates: Sequence[str],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    friction_pct: float = 0.45,
) -> Dict[str, Any]:
    """剥离单槽位路径依赖，检验 V2 选股源头在全 184 日 / IS / OOS 的裸 T+3/T+5 收益与排名单调性。"""
    is_set, oos_set = set(is_dates), set(oos_dates)
    date_to_idx = {d: i for i, d in enumerate(eval_dates)}
    rows: List[Dict[str, Any]] = []

    for dt in eval_dates:
        idx = date_to_idx[dt]
        if idx + 1 >= len(eval_dates):
            continue
        nxt_dt = eval_dates[idx + 1]
        reg = regime_by_date.get(dt) or {}
        ew = ew_by_date.get(dt) or {}
        dual_ok, _ = evaluate_v2_market_gate(reg, ew, MarketGateV2Config(mode="green_dual"))

        for cand in (snapshots.get(dt) or {}).get("candidates") or []:
            sym = str(cand["symbol"])
            indexed = bar_index.get(sym)
            if not indexed:
                continue
            sym_dts, sym_bars = indexed
            pos_after_dt = bisect.bisect_right(sym_dts, dt)
            future = sym_bars[pos_after_dt:]
            if not future or str(future[0]["dt"]) != nxt_dt:
                continue
            b1 = future[0]
            t0_c = float(cand["latest_close"])
            if is_one_word_limit_up(t0_c, b1["open"], b1["high"], b1["low"], b1["close"]):
                continue
            t1_open = float(b1["open"])
            if t1_open <= 0:
                continue
            r_t3 = ((float(future[2]["close"]) - t1_open) / t1_open * 100.0 - friction_pct) if len(future) >= 3 else None
            r_t5 = ((float(future[4]["close"]) - t1_open) / t1_open * 100.0 - friction_pct) if len(future) >= 5 else None
            if r_t3 is None:
                continue
            rows.append(
                {
                    "dt": dt,
                    "split": "is" if dt in is_set else ("oos" if dt in oos_set else "other"),
                    "rank": int(cand.get("rank") or 99),
                    "dual_ok": bool(dual_ok),
                    "color": str(reg.get("color") or ""),
                    "pct_1d": float(cand.get("pct_chg_1d") or 0.0),
                    "bias_ma5": float(cand.get("bias_ma5_pct") or 0.0),
                    "rps20": float(cand.get("rps_20") or 0.0),
                    "turn": float(cand.get("latest_turnover") or 0.0),
                    "t3": r_t3,
                    "t5": r_t5,
                }
            )

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0, "mean_t3": None, "mean_t5": None, "win_t3": None, "is_t3": None, "oos_t3": None}
        t3s = [r["t3"] for r in sub]
        t5s = [r["t5"] for r in sub if r["t5"] is not None]
        is_t3 = [r["t3"] for r in sub if r["split"] == "is"]
        oos_t3 = [r["t3"] for r in sub if r["split"] == "oos"]
        return {
            "n": len(sub),
            "mean_t3": round(float(np.mean(t3s)), 3),
            "mean_t5": round(float(np.mean(t5s)), 3) if t5s else None,
            "win_t3": round(sum(1 for x in t3s if x > 0) / len(t3s) * 100.0, 2),
            "is_t3": round(float(np.mean(is_t3)), 3) if is_t3 else None,
            "oos_t3": round(float(np.mean(oos_t3)), 3) if oos_t3 else None,
        }

    top1_rows = [r for r in rows if r["rank"] == 1]
    return {
        "overall": _agg(rows),
        "dual_gate_overall": _agg([r for r in rows if r["dual_ok"]]),
        "dual_gate_rank1": _agg([r for r in rows if r["dual_ok"] and r["rank"] == 1]),
        "by_rank": {
            "rank_1": _agg(top1_rows),
            "rank_2_5": _agg([r for r in rows if 2 <= r["rank"] <= 5]),
            "rank_6_10": _agg([r for r in rows if 6 <= r["rank"] <= 10]),
            "rank_11_20": _agg([r for r in rows if 11 <= r["rank"] <= 20]),
        },
        "top1_profile": {
            "days_with_signal": len(top1_rows),
            "limit_up_ratio_pct": round(sum(1 for r in top1_rows if r["pct_1d"] >= 9.5) / len(top1_rows) * 100.0, 2) if top1_rows else 0.0,
            "median_rps20": round(float(np.median([r["rps20"] for r in top1_rows])), 2) if top1_rows else None,
            "mean_bias_ma5_pct": round(float(np.mean([r["bias_ma5"] for r in top1_rows])), 2) if top1_rows else None,
            "mean_turnover_pct": round(float(np.mean([r["turn"] * 100.0 for r in top1_rows])), 2) if top1_rows else None,
        },
    }


def run_strategy_v2_ablation_suite(
    settings: AppSettings | None = None,
    v1_cache_path: Path | None = None,
    v2_cache_path: Path | None = None,
    warmup_days: int = 60,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """运行 Step 2 完整 10 组 V2 逐层消融实验 + 跨参数稳健性高原测试 + V1/V2 横截面源头对比。"""
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)

    v2_data = build_or_load_v2_snapshots(
        settings=cfg,
        warmup_days=warmup_days,
        cache_path=v2_cache_path,
        force_recompute=force_recompute,
    )
    windows = v2_data["windows"]
    eval_dates = windows["eval_dates"]
    is_dates = windows["is_dates"]
    oos_dates = windows["oos_dates"]
    regime_by_date = v2_data["regime_by_date"]
    ew_by_date = v2_data["ew_by_date"]
    pb_snaps = v2_data["v2_pullback_snapshots"]
    tr_snaps = v2_data["v2_trend_snapshots"]

    # 加载 V1 已有每日快照（用于 V2_0 / V2_1 纯隔离对照）
    v1_snaps: Dict[str, Any] = {}
    if v1_cache_path is not None and v1_cache_path.exists():
        v1_raw = json.loads(v1_cache_path.read_text(encoding="utf-8"))
        v1_snaps = v1_raw.get("daily_snapshots") or {}

    all_bars = pstore.query_daily_bars(include_turnover_rate=False)
    bar_index = _build_symbol_bar_index(all_bars)
    bench_bars = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
    risk_cfg = cfg.small_cap_risk

    # 大盘门控天数分布统计（透明披露 IS 与 OOS 的可出手日数）
    gate_days_stats: Dict[str, Dict[str, int]] = {}
    for g_name, g_cfg in (
        ("red_only", MarketGateV2Config(mode="red_only")),
        ("green_only", MarketGateV2Config(mode="green_only", min_above_ma20_count=4)),
        ("green_dual_soft", MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=2, min_breadth_above_ma20=0.40)),
        ("green_dual_strict", MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45)),
        ("green_breadth_45", MarketGateV2Config(mode="green_breadth", min_above_ma20_count=4, min_breadth_above_ma20=0.45)),
    ):
        gate_days_stats[g_name] = {
            "full": sum(1 for d in eval_dates if evaluate_v2_market_gate(regime_by_date.get(d), ew_by_date.get(d), g_cfg)[0]),
            "is": sum(1 for d in is_dates if evaluate_v2_market_gate(regime_by_date.get(d), ew_by_date.get(d), g_cfg)[0]),
            "oos": sum(1 for d in oos_dates if evaluate_v2_market_gate(regime_by_date.get(d), ew_by_date.get(d), g_cfg)[0]),
        }

    # 10 组逐层消融实验规格
    specs: List[Dict[str, Any]] = [
        {
            "id": "V2_0",
            "label": "V1选股 + 收盘HybridV2 + 红灯空仓(仅修退出)",
            "source": "v1",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="red_only"),
            "gap": None,
        },
        {
            "id": "V2_1",
            "label": "V1选股 + 收盘HybridV2 + 大盘双确认(仅加严门控)",
            "source": "v1",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45),
            "gap": None,
        },
        {
            "id": "V2_2",
            "label": "V2强势回踩 + 固定T+3(-5%) + 红灯空仓(裸验回踩Alpha)",
            "source": "v2_pullback",
            "exit_mode": "fixed_t3",
            "gate": MarketGateV2Config(mode="red_only"),
            "gap": None,
        },
        {
            "id": "V2_3",
            "label": "V2强势回踩 + 收盘HybridV2 + 仅绿灯(剔除黄灯)",
            "source": "v2_pullback",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_only", min_above_ma20_count=4),
            "gap": None,
        },
        {
            "id": "V2_4",
            "label": "V2强势回踩 + 收盘HybridV2 + 大盘双确认(原Step2合体)",
            "source": "v2_pullback",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45),
            "gap": None,
        },
        {
            "id": "V2_5",
            "label": "V2强势回踩 + 收盘HybridV2 + 双确认 + 冷静区[-1.5,+2.0]",
            "source": "v2_pullback",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45),
            "gap": (-1.5, 2.0),
        },
        {
            "id": "V2_6",
            "label": "V2趋势低换手 + 收盘HybridV2 + 仅绿灯(剔除黄灯)",
            "source": "v2_trend",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_only", min_above_ma20_count=4),
            "gap": None,
        },
        {
            "id": "V2_7",
            "label": "V2趋势低换手 + 收盘HybridV2 + 大盘双确认(严格3/5+45%)",
            "source": "v2_trend",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45),
            "gap": None,
        },
        {
            "id": "V2_8",
            "label": "V2趋势低换手 + 收盘HybridV2 + 温和双确认(2/5+40%)",
            "source": "v2_trend",
            "exit_mode": "hybrid_v2",
            "gate": MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=2, min_breadth_above_ma20=0.40),
            "gap": None,
        },
        {
            "id": "V2_9",
            "label": "V2趋势低换手 + 固定T+3(-5%) + 红灯空仓(主力推荐候选)",
            "source": "v2_trend",
            "exit_mode": "fixed_t3",
            "gate": MarketGateV2Config(mode="red_only"),
            "gap": None,
        },
        {
            "id": "V2_10",
            "label": "V2趋势低换手 + 固定T+3(-5%) + 红灯空仓 + 冷静区[-1.5,+2.0]",
            "source": "v2_trend",
            "exit_mode": "fixed_t3",
            "gate": MarketGateV2Config(mode="red_only"),
            "gap": (-1.5, 2.0),
        },
        {
            "id": "V2_11",
            "label": "V2趋势低换手 + 固定T+3(-5%) + 仅绿灯(低回撤稳健版)",
            "source": "v2_trend",
            "exit_mode": "fixed_t3",
            "gate": MarketGateV2Config(mode="green_only", min_above_ma20_count=4),
            "gap": None,
        },
        {
            "id": "V2_12",
            "label": "V2趋势低换手 + 固定T+3(-5%) + 绿灯宽度>=45%",
            "source": "v2_trend",
            "exit_mode": "fixed_t3",
            "gate": MarketGateV2Config(mode="green_breadth", min_above_ma20_count=4, min_breadth_above_ma20=0.45),
            "gap": None,
        },
    ]

    src_lookup = {"v1": v1_snaps, "v2_pullback": pb_snaps, "v2_trend": tr_snaps}
    ablation_results: Dict[str, Any] = {}
    for sp in specs:
        snaps = src_lookup[sp["source"]]
        if not snaps:
            continue
        full_r = run_single_v2_window_backtest(
            snapshots=snaps,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=eval_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            exit_mode=sp["exit_mode"],
            gate_cfg=sp["gate"],
            open_gap_range_pct=sp["gap"],
        )
        is_r = run_single_v2_window_backtest(
            snapshots=snaps,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=is_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            exit_mode=sp["exit_mode"],
            gate_cfg=sp["gate"],
            open_gap_range_pct=sp["gap"],
        )
        oos_r = run_single_v2_window_backtest(
            snapshots=snaps,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            window_dates=oos_dates,
            bar_index=bar_index,
            bench_bars=bench_bars,
            risk_cfg=risk_cfg,
            exit_mode=sp["exit_mode"],
            gate_cfg=sp["gate"],
            open_gap_range_pct=sp["gap"],
        )
        ablation_results[sp["id"]] = {
            "id": sp["id"],
            "label": sp["label"],
            "source": sp["source"],
            "exit_mode": sp["exit_mode"],
            "gate": asdict(sp["gate"]),
            "open_gap_range_pct": list(sp["gap"]) if sp["gap"] else None,
            "full": full_r,
            "is_independent": is_r,
            "oos_independent": oos_r,
        }

    # 稳健性高原测试（3x3 参数邻域：宽度阈值 {0.40, 0.45, 0.50} x 收盘保本激活 {+6%, +8%, +10%}）
    # 对 V2_PULLBACK 与 V2_TREND 分别检查是否稳定正超额，排除过拟合孤岛
    plateau: Dict[str, List[Dict[str, Any]]] = {"v2_pullback": [], "v2_trend": []}
    for src_key in ("v2_pullback", "v2_trend"):
        snaps = src_lookup[src_key]
        for breadth_th in (0.40, 0.45, 0.50):
            for be_act in (0.06, 0.08, 0.10):
                for ts_days in (3, 5):
                    g_c = MarketGateV2Config(
                        mode="green_dual",
                        min_above_ma20_count=4,
                        min_slope_up_count=3,
                        min_breadth_above_ma20=breadth_th,
                    )
                    h_c = HybridV2Config(close_be_activate_pct=be_act, time_stop_days=ts_days)
                    f_res = run_single_v2_window_backtest(
                        snapshots=snaps,
                        regime_by_date=regime_by_date,
                        ew_by_date=ew_by_date,
                        window_dates=eval_dates,
                        bar_index=bar_index,
                        bench_bars=bench_bars,
                        risk_cfg=risk_cfg,
                        exit_mode="hybrid_v2",
                        hybrid_cfg=h_c,
                        gate_cfg=g_c,
                    )
                    i_res = run_single_v2_window_backtest(
                        snapshots=snaps,
                        regime_by_date=regime_by_date,
                        ew_by_date=ew_by_date,
                        window_dates=is_dates,
                        bar_index=bar_index,
                        bench_bars=bench_bars,
                        risk_cfg=risk_cfg,
                        exit_mode="hybrid_v2",
                        hybrid_cfg=h_c,
                        gate_cfg=g_c,
                    )
                    o_res = run_single_v2_window_backtest(
                        snapshots=snaps,
                        regime_by_date=regime_by_date,
                        ew_by_date=ew_by_date,
                        window_dates=oos_dates,
                        bar_index=bar_index,
                        bench_bars=bench_bars,
                        risk_cfg=risk_cfg,
                        exit_mode="hybrid_v2",
                        hybrid_cfg=h_c,
                        gate_cfg=g_c,
                    )
                    plateau[src_key].append(
                        {
                            "breadth_th": breadth_th,
                            "close_be_activate_pct": be_act,
                            "time_stop_days": ts_days,
                            "full_ret_pct": f_res["total_return_pct"],
                            "full_mdd_pct": f_res["daily_mtm_mdd_pct"],
                            "full_excess_csi300_pct": f_res["excess_vs_csi300_pct"],
                            "is_ret_pct": i_res["total_return_pct"],
                            "oos_ret_pct": o_res["total_return_pct"],
                            "oos_excess_csi300_pct": o_res["excess_vs_csi300_pct"],
                            "trades_full": f_res["executed_trades"],
                            "trades_is": i_res["executed_trades"],
                            "trades_oos": o_res["executed_trades"],
                        }
                    )

    # 稳健性高原 2：主力候选 V2_TREND | red_only | fixed_t3 的 3x3 乖离上限 x 换手上限邻域高原
    trend_t3_plateau: List[Dict[str, Any]] = []
    g_red_cfg = MarketGateV2Config(mode="red_only")
    for b_max in (5.0, 6.5, 8.0):
        for t_max in (0.10, 0.12, 0.14):
            f_res = run_single_v2_window_backtest(
                tr_snaps, regime_by_date, ew_by_date, eval_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_red_cfg, top1_max_bias_ma5=b_max, top1_max_turnover=t_max,
            )
            i_res = run_single_v2_window_backtest(
                tr_snaps, regime_by_date, ew_by_date, is_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_red_cfg, top1_max_bias_ma5=b_max, top1_max_turnover=t_max,
            )
            o_res = run_single_v2_window_backtest(
                tr_snaps, regime_by_date, ew_by_date, oos_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_red_cfg, top1_max_bias_ma5=b_max, top1_max_turnover=t_max,
            )
            trend_t3_plateau.append(
                {
                    "max_bias_ma5": b_max,
                    "max_turnover": t_max,
                    "is_ret_pct": i_res["total_return_pct"],
                    "oos_ret_pct": o_res["total_return_pct"],
                    "full_ret_pct": f_res["total_return_pct"],
                    "full_mdd_pct": f_res["daily_mtm_mdd_pct"],
                    "win_rate_pct": f_res["win_rate_pct"],
                    "profit_factor": f_res["profit_factor"],
                    "full_excess_csi300_pct": f_res["excess_vs_csi300_pct"],
                    "oos_excess_csi300_pct": o_res["excess_vs_csi300_pct"],
                    "trades_full": f_res["executed_trades"],
                    "trades_is": i_res["executed_trades"],
                    "trades_oos": o_res["executed_trades"],
                }
            )

    # 横截面源头诊断（剥离单槽位路径依赖，对比 V1 / V2_PULLBACK / V2_TREND）
    cross_section = {
        "v1": compute_v2_cross_section_diagnostics(
            v1_snaps, eval_dates, is_dates, oos_dates, bar_index, regime_by_date, ew_by_date
        ) if v1_snaps else {},
        "v2_pullback": compute_v2_cross_section_diagnostics(
            pb_snaps, eval_dates, is_dates, oos_dates, bar_index, regime_by_date, ew_by_date
        ),
        "v2_trend": compute_v2_cross_section_diagnostics(
            tr_snaps, eval_dates, is_dates, oos_dates, bar_index, regime_by_date, ew_by_date
        ),
    }

    return {
        "meta": {
            **v2_data["meta"],
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "gate_days_stats": gate_days_stats,
        "ablation_results": ablation_results,
        "cross_section_comparison": cross_section,
        "parameter_plateau": plateau,
        "trend_t3_plateau": trend_t3_plateau,
    }
