"""2 万元小资金短线扣费硬止损推荐回测引擎与 CLI（T+1 / T+2 / T+3 / T+5 扣费净收益与超额胜率）。"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.storage import ParquetDuckDBStore

from .benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from .portfolio_curve import simulate_single_slot_portfolio
from .position_sizer import (
    apply_execution_slippage,
    calc_buy_fee,
    calc_sell_fee,
    calculate_net_trade_return,
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from .repository import RecommendationRepository

if TYPE_CHECKING:
    from src.ai_agent.llm_client import BaseLLMClient
    from src.ai_agent.news import NewsAggregator
    from src.ai_agent.ump import UMPRiskUmpire

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

# 短线激进模式统一回测周期：T+1 / T+2 / T+3 / T+5
DEFAULT_HORIZONS = (1, 2, 3, 5)
VALID_ENTRY_MODES = ("next_open", "as_of_close")


def is_one_word_limit_up(
    t0_close: float,
    t1_open: float,
    t1_high: float,
    t1_low: float,
    t1_close: float,
    min_gain_pct: float = 9.5,
) -> bool:
    """
    判定次交易日 T+1 是否出现不可成交的一字涨停：
    1. open == high == low == close（容忍浮点微小误差）；
    2. 相对评估日 T0 收盘价涨幅 >= 9.5%。
    """
    if t0_close <= 0.0 or t1_close <= 0.0:
        return False
    prices = (float(t1_open), float(t1_high), float(t1_low), float(t1_close))
    tol = max(1e-6, float(t1_close) * 1e-5)
    is_flat_one_word = (max(prices) - min(prices)) <= tol
    gain_pct = (float(t1_open) - float(t0_close)) / float(t0_close) * 100.0
    return bool(is_flat_one_word and gain_pct >= float(min_gain_pct))


def is_one_word_limit_down(
    prev_close: float,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    max_drop_pct: float = -9.5,
) -> bool:
    """
    判定某交易日是否出现无法卖出的全天一字跌停：
    1. open == high == low == close（容忍浮点微小误差）；
    2. 相对前一日收盘价跌幅 <= -9.5%。
    """
    if prev_close <= 0.0 or bar_close <= 0.0:
        return False
    prices = (float(bar_open), float(bar_high), float(bar_low), float(bar_close))
    tol = max(1e-6, float(bar_close) * 1e-5)
    is_flat_one_word = (max(prices) - min(prices)) <= tol
    drop_pct = (float(bar_open) - float(prev_close)) / float(prev_close) * 100.0
    return bool(is_flat_one_word and drop_pct <= float(max_drop_pct))


def _apply_sell_slippage(
    raw_exit_price: float,
    exit_prev_close: float,
    slippage_pct: float,
) -> float:
    """按退出日对应前收盘推算跌停下限，并对卖出成交价叠加单边滑点钳位。"""
    ld = round(float(exit_prev_close) * 0.90, 2) if float(exit_prev_close) > 0.0 else None
    return apply_execution_slippage(
        raw_exit_price,
        "sell",
        slippage_pct,
        limit_down_price=ld,
    )


def _find_next_tradable_sell_open_with_prev(
    future_bars: Sequence[Dict[str, Any]],
    start_idx: int,
    prev_close_at_start: float,
) -> Tuple[str | None, float | None, float | None]:
    """
    当某日一字跌停无法卖出时，从 start_idx 起顺延寻找首个非一字跌停交易日，
    返回 (可卖出日, 该日开盘价, 该日对应前收盘价)；尚无开板日时返回 (None, None, None)。
    """
    prev_c = float(prev_close_at_start)
    for idx in range(start_idx, len(future_bars)):
        bar = future_bars[idx]
        if not is_one_word_limit_down(
            prev_close=prev_c,
            bar_open=bar["open"],
            bar_high=bar["high"],
            bar_low=bar["low"],
            bar_close=bar["close"],
        ):
            return str(bar["dt"]), float(bar["open"]), prev_c
        prev_c = float(bar["close"])
    return None, None, None


def _find_next_tradable_sell_open(
    future_bars: Sequence[Dict[str, Any]],
    start_idx: int,
    prev_close_at_start: float,
) -> Tuple[str | None, float | None]:
    """兼容封装：返回顺延开板可卖出日与该日原始开盘价。"""
    dt_str, px, _prev_c = _find_next_tradable_sell_open_with_prev(
        future_bars=future_bars,
        start_idx=start_idx,
        prev_close_at_start=prev_close_at_start,
    )
    return dt_str, px


def _simulate_short_term_exit(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_price: float,
    horizon_days: int,
    entry_mode: str,
    risk_cfg: SmallCapRiskConfig,
    roundtrip_breakeven_pct: float,
) -> Dict[str, Any]:
    """
    模拟 2 万元短线单票满仓持仓路径（严格遵循 A 股 T+1 卖出约束与真实止损撮合）：
    - next_open 模式下，T+1（future_bars[0]）为买入日，A 股 T+1 不可当日卖出；从 T+2（idx=1）起检查止损；
    - as_of_close 模式下，T0 收盘入场，从 T+1（idx=0）起可检查止损；
    - -5% 硬止损（stop_px = entry_price * (1 + hard_stop_loss_pct)）：
      * 当日一字跌停无法卖出 → 顺延至下一个非一字跌停交易日 open 卖出（hard_stop_limit_down_delayed）；
      * 当日隔夜跳空低开（open < stop_px）且非一字跌停 → 以 open 卖出（hard_stop_gap_open）；
      * 当日盘中跌破止损（low <= stop_px <= open）→ 以 stop_px 卖出（hard_stop_loss）；
    - 3 日时间止损：当 horizon_days > time_stop_days 时，第 time_stop_days 个交易日收盘未脱离成本区
      （close <= entry_price * (1 + roundtrip_breakeven_pct)）提前离场（time_stop_3d，一字跌停顺延）。
    """
    stop_px = round(entry_price * (1.0 + risk_cfg.hard_stop_loss_pct), 4)
    eff_slip = float(risk_cfg.slippage_pct)
    sell_start_idx = 1 if entry_mode == "next_open" else 0
    end_idx = horizon_days - 1  # future_bars[h - 1] 为 T+h 交易日

    # 逐日检查可卖出窗口内的 -5% 硬止损与 3 日时间止损
    for idx in range(sell_start_idx, end_idx + 1):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"]) if idx > 0 else float(t0_close)
        limit_down = is_one_word_limit_down(
            prev_close=prev_c,
            bar_open=bar["open"],
            bar_high=bar["high"],
            bar_low=bar["low"],
            bar_close=bar["close"],
        )

        # 1) 检查 -5% 硬止损
        if bar["low"] <= stop_px + 1e-9:
            if limit_down:
                # 当日一字跌停无法卖出，顺延至下一可成交交易日开盘卖出
                delayed_dt, delayed_px, delayed_prev_c = _find_next_tradable_sell_open_with_prev(
                    future_bars=future_bars,
                    start_idx=idx + 1,
                    prev_close_at_start=float(bar["close"]),
                )
                if delayed_dt is None or delayed_px is None or delayed_prev_c is None:
                    return {
                        "status": "pending_future_bars",
                        "exit_date": None,
                        "exit_price": None,
                        "exit_reason": "pending_limit_down_open",
                        "note": f"{bar['dt']} 一字跌停触及 -5% 硬止损但无法成交，等待后续开板日开盘卖出",
                    }
                slipped_px = _apply_sell_slippage(delayed_px, delayed_prev_c, eff_slip)
                return {
                    "status": "ok",
                    "exit_date": delayed_dt,
                    "exit_price": slipped_px,
                    "exit_reason": "hard_stop_limit_down_delayed",
                    "note": (
                        f"{bar['dt']} 一字跌停触及硬止损({stop_px:.2f})无法卖出，"
                        f"顺延至 {delayed_dt} 开盘价 {slipped_px:.2f} 止损成交"
                    ),
                }

            if bar["open"] < stop_px:
                slipped_px = _apply_sell_slippage(float(bar["open"]), prev_c, eff_slip)
                return {
                    "status": "ok",
                    "exit_date": str(bar["dt"]),
                    "exit_price": slipped_px,
                    "exit_reason": "hard_stop_gap_open",
                    "note": f"{bar['dt']} 隔夜跳空低开({bar['open']:.2f} < 止损线{stop_px:.2f})，按含滑点价 {slipped_px:.2f} 止损",
                }
            slipped_px = _apply_sell_slippage(float(stop_px), prev_c, eff_slip)
            return {
                "status": "ok",
                "exit_date": str(bar["dt"]),
                "exit_price": slipped_px,
                "exit_reason": "hard_stop_loss",
                "note": f"{bar['dt']} 盘中跌破 -5% 硬止损线({stop_px:.2f})，触发机械止损(含滑点成交 {slipped_px:.2f})",
            }

        # 2) 检查 3 日时间止损（仅当持有窗口大于 time_stop_days 且恰在第 time_stop_days 个交易日收盘）
        if (
            horizon_days > risk_cfg.time_stop_days
            and idx == (risk_cfg.time_stop_days - 1)
            and float(bar["close"]) <= entry_price * (1.0 + roundtrip_breakeven_pct)
        ):
            if limit_down:
                delayed_dt, delayed_px, delayed_prev_c = _find_next_tradable_sell_open_with_prev(
                    future_bars=future_bars,
                    start_idx=idx + 1,
                    prev_close_at_start=float(bar["close"]),
                )
                if delayed_dt is None or delayed_px is None or delayed_prev_c is None:
                    return {
                        "status": "pending_future_bars",
                        "exit_date": None,
                        "exit_price": None,
                        "exit_reason": "pending_limit_down_open",
                        "note": f"{bar['dt']} 触发3日时间止损但一字跌停，等待后续开板卖出",
                    }
                slipped_px = _apply_sell_slippage(delayed_px, delayed_prev_c, eff_slip)
                return {
                    "status": "ok",
                    "exit_date": delayed_dt,
                    "exit_price": slipped_px,
                    "exit_reason": "time_stop_limit_down_delayed",
                    "note": f"{bar['dt']} 触发3日时间止损遇跌停，顺延至 {delayed_dt} 开盘含滑点 {slipped_px:.2f} 卖出",
                }
            slipped_px = _apply_sell_slippage(float(bar["close"]), prev_c, eff_slip)
            return {
                "status": "ok",
                "exit_date": str(bar["dt"]),
                "exit_price": slipped_px,
                "exit_reason": "time_stop_3d",
                "note": f"买入第 {risk_cfg.time_stop_days} 日({bar['dt']})收盘 {bar['close']:.2f} 未脱离成本区，触发时间止损换仓",
            }

    # 未触发提前止损，检查到期日 T+h 收盘是否一字跌停
    exit_bar = future_bars[end_idx]
    prev_end_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
    if end_idx >= sell_start_idx and is_one_word_limit_down(
        prev_close=prev_end_c,
        bar_open=exit_bar["open"],
        bar_high=exit_bar["high"],
        bar_low=exit_bar["low"],
        bar_close=exit_bar["close"],
    ):
        delayed_dt, delayed_px, delayed_prev_c = _find_next_tradable_sell_open_with_prev(
            future_bars=future_bars,
            start_idx=end_idx + 1,
            prev_close_at_start=float(exit_bar["close"]),
        )
        if delayed_dt is None or delayed_px is None or delayed_prev_c is None:
            return {
                "status": "pending_future_bars",
                "exit_date": None,
                "exit_price": None,
                "exit_reason": "pending_limit_down_open",
                "note": f"到期日 {exit_bar['dt']} 一字跌停无法卖出，等待开板",
            }
        slipped_px = _apply_sell_slippage(delayed_px, delayed_prev_c, eff_slip)
        return {
            "status": "ok",
            "exit_date": delayed_dt,
            "exit_price": slipped_px,
            "exit_reason": "horizon_limit_down_delayed",
            "note": f"到期日 {exit_bar['dt']} 一字跌停，顺延至 {delayed_dt} 开盘含滑点 {slipped_px:.2f} 卖出",
        }

    slipped_close = _apply_sell_slippage(float(exit_bar["close"]), prev_end_c, eff_slip)
    return {
        "status": "ok",
        "exit_date": str(exit_bar["dt"]),
        "exit_price": slipped_close,
        "exit_reason": "horizon_close",
        "note": "",
    }


def simulate_staged_right_side_trade(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    horizon_days: int = 3,
    entry_mode: str = "next_open",
    risk_cfg: SmallCapRiskConfig | None = None,
    slippage_pct: float | None = None,
) -> Dict[str, Any]:
    """
    零前视「两段式右侧建仓」扣费回测模拟器（与固定 T+h 主轨公平对比）：
    1. 入场第 1 笔（约 50% 底仓试错）：T+1 开盘含滑点建底仓（剔除一字涨停），独立计收第 1 笔买方佣金（最低 5 元）；
    2. 右侧确认加仓（严禁亏损补仓）：
       - 窗口 1（买入当日尾盘 T+0 收盘）：底仓浮盈 >= addon_min_profit_pct、收盘强度 >= 0.60、收阳且未封涨停 → 尾盘含滑点补齐余仓；
       - 窗口 2（买入次日 T+1 收盘，若未触发止损且窗口允许且距到期至少 1 日）：底仓浮盈 >= addon_min_profit_pct、收阳且未封涨停 → 补齐余仓；
       - 独立计收第 2 笔买方佣金（最低 5 元），并将综合止损立刻上移至 max(底仓成本, 综合均价 × (1 + post_addon_stop_pct))；
    3. 防守与退出：未加仓时仅以底仓承受 -5% 硬止损（总资金回撤减半），到期日收盘含滑点一次性卖出（遇一字跌停顺延）。
    """
    rcfg = risk_cfg or SmallCapRiskConfig()
    if slippage_pct is not None:
        rcfg = rcfg.model_copy(update={"slippage_pct": float(slippage_pct)})
    eff_slip = float(rcfg.slippage_pct)
    h = max(1, int(horizon_days))
    if not future_bars or len(future_bars) < h:
        return {"status": "pending_future_bars", "note": f"未来交易日不足 {h} 天"}

    b1 = future_bars[0]
    if entry_mode == "next_open":
        if is_one_word_limit_up(
            t0_close=t0_close,
            t1_open=b1["open"],
            t1_high=b1["high"],
            t1_low=b1["low"],
            t1_close=b1["close"],
        ):
            return {"status": "untradable_limit_up", "entry_date": str(b1["dt"]), "note": "次日一字涨停不可买"}
        entry_date = str(b1["dt"])
        buy_lu = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
        init_entry_px = apply_execution_slippage(float(b1["open"]), "buy", eff_slip, limit_up_price=buy_lu)
        sell_start_idx = 1
    else:
        entry_date = str(b1["dt"])
        buy_lu = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
        init_entry_px = apply_execution_slippage(float(t0_close), "buy", eff_slip, limit_up_price=buy_lu)
        sell_start_idx = 0

    staged_plan = calculate_staged_position_plan(init_entry_px, rcfg)
    if staged_plan.initial_shares < 100:
        return {"status": "unaffordable_capital", "entry_date": entry_date, "note": "资金不足买入 1 手"}

    init_shares = int(staged_plan.initial_shares)
    init_amount = round(init_shares * init_entry_px, 2)
    init_buy_fee = round(calc_buy_fee(init_amount, rcfg), 2)
    remaining_cash = max(0.0, float(rcfg.account_capital) - init_amount - init_buy_fee)

    can_attempt_addon = bool(staged_plan.can_split and staged_plan.addon_lots > 0)
    addon_triggered = False
    addon_date: str | None = None
    addon_price: float | None = None
    addon_shares = 0
    addon_amount = 0.0
    addon_buy_fee = 0.0
    addon_stage = "none"

    active_stop_px = round(init_entry_px * (1.0 + float(rcfg.hard_stop_loss_pct)), 4)
    min_addon_px = init_entry_px * (1.0 + float(rcfg.addon_min_profit_pct))

    def _try_execute_addon(bar_obj: Dict[str, Any], prev_close_ref: float, stage_tag: str) -> bool:
        nonlocal addon_triggered, addon_date, addon_price, addon_shares, addon_amount, addon_buy_fee, addon_stage, active_stop_px
        if addon_triggered or not can_attempt_addon:
            return False
        c_px = float(bar_obj["close"])
        o_px = float(bar_obj["open"])
        h_px = float(bar_obj["high"])
        l_px = float(bar_obj["low"])
        if c_px < min_addon_px or c_px < o_px:
            return False
        if prev_close_ref > 0.0 and (c_px - prev_close_ref) / prev_close_ref >= 0.095:
            return False  # 收盘封板买不进，不虚构加仓成交
        if stage_tag == "t0_close":
            close_str = (c_px - l_px) / max(h_px - l_px, 1e-9) if h_px > l_px else 1.0
            if close_str < 0.60:
                return False

        lu_cap = round(prev_close_ref * 1.10, 2) if prev_close_ref > 0.0 else None
        exec_px = apply_execution_slippage(c_px, "buy", eff_slip, limit_up_price=lu_cap)
        bought_lots = 0
        for cand_lots in range(staged_plan.addon_lots, 0, -1):
            amt = round(cand_lots * 100 * exec_px, 2)
            fee = round(calc_buy_fee(amt, rcfg), 2)
            if amt + fee <= remaining_cash + 1e-9:
                bought_lots = cand_lots
                addon_amount = amt
                addon_buy_fee = fee
                break
        if bought_lots <= 0:
            return False

        addon_triggered = True
        addon_date = str(bar_obj["dt"])
        addon_price = exec_px
        addon_shares = bought_lots * 100
        addon_stage = stage_tag
        tot_sh = init_shares + addon_shares
        avg_cost = (init_amount + addon_amount) / max(tot_sh, 1)
        # 加仓后立即上移综合硬止损：底仓成本保本线与综合均价 -3% 取更高者
        active_stop_px = round(min(avg_cost, max(init_entry_px, avg_cost * (1.0 + float(rcfg.post_addon_stop_pct)))), 4)
        return True

    # 窗口 1：买入当日（T+0 尾盘）右侧浮盈强势确认加仓
    if entry_mode == "next_open" and int(rcfg.addon_max_window_days) >= 0 and h >= 2:
        _try_execute_addon(b1, float(t0_close), "t0_close")

    end_idx = h - 1
    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = ""

    for idx in range(sell_start_idx, end_idx + 1):
        bar = future_bars[idx]
        prev_c = float(future_bars[idx - 1]["close"]) if idx > 0 else float(t0_close)
        limit_down = is_one_word_limit_down(
            prev_close=prev_c,
            bar_open=bar["open"],
            bar_high=bar["high"],
            bar_low=bar["low"],
            bar_close=bar["close"],
        )

        # 1) 优先检查当前生效止损线（未加仓=-5%底仓止损；已加仓=上移后综合止损）
        if float(bar["low"]) <= active_stop_px + 1e-9:
            if limit_down:
                delayed_dt, delayed_px, delayed_prev_c = _find_next_tradable_sell_open_with_prev(
                    future_bars=future_bars,
                    start_idx=idx + 1,
                    prev_close_at_start=float(bar["close"]),
                )
                if delayed_dt is None or delayed_px is None or delayed_prev_c is None:
                    return {"status": "pending_future_bars", "note": "止损日一字跌停，等待后续开板日卖出"}
                exit_date = delayed_dt
                exit_price = _apply_sell_slippage(delayed_px, delayed_prev_c, eff_slip)
                exit_reason = "post_addon_stop_delayed" if addon_triggered else "trial_half_stop_delayed"
            elif float(bar["open"]) < active_stop_px:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(float(bar["open"]), prev_c, eff_slip)
                exit_reason = "post_addon_stop_gap" if addon_triggered else "trial_half_stop_gap"
            else:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(float(active_stop_px), prev_c, eff_slip)
                exit_reason = "post_addon_stop_loss" if addon_triggered else "trial_half_hard_stop"
            break

        # 2) 窗口 2：T+1 收盘右侧确认加仓（仅在未触发止损、窗口允许且距到期日还有 >=1 日可卖时执行）
        if (
            not addon_triggered
            and idx == 1
            and int(rcfg.addon_max_window_days) >= 1
            and idx < end_idx
        ):
            _try_execute_addon(bar, prev_c, "t1_close")

    if exit_date is None or exit_price is None:
        exit_bar = future_bars[end_idx]
        prev_end_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
        if end_idx >= sell_start_idx and is_one_word_limit_down(
            prev_close=prev_end_c,
            bar_open=exit_bar["open"],
            bar_high=exit_bar["high"],
            bar_low=exit_bar["low"],
            bar_close=exit_bar["close"],
        ):
            delayed_dt, delayed_px, delayed_prev_c = _find_next_tradable_sell_open_with_prev(
                future_bars=future_bars,
                start_idx=end_idx + 1,
                prev_close_at_start=float(exit_bar["close"]),
            )
            if delayed_dt is None or delayed_px is None or delayed_prev_c is None:
                return {"status": "pending_future_bars", "note": "到期日一字跌停，等待开板卖出"}
            exit_date = delayed_dt
            exit_price = _apply_sell_slippage(delayed_px, delayed_prev_c, eff_slip)
            exit_reason = "horizon_limit_down_delayed"
        else:
            exit_date = str(exit_bar["dt"])
            exit_price = _apply_sell_slippage(float(exit_bar["close"]), prev_end_c, eff_slip)
            exit_reason = "staged_full_horizon_close" if addon_triggered else "trial_half_horizon_close"

    total_shares = init_shares + addon_shares
    total_buy_amount = round(init_amount + addon_amount, 2)
    total_buy_fee = round(init_buy_fee + addon_buy_fee, 2)
    sell_amount = round(total_shares * float(exit_price), 2)
    sell_fee = round(calc_sell_fee(sell_amount, rcfg), 2)
    total_fees = round(total_buy_fee + sell_fee, 2)
    total_cost = total_buy_amount + total_buy_fee
    net_pnl = round(sell_amount - sell_fee - total_cost, 2)
    ret_on_capital_pct = round(net_pnl / max(float(rcfg.account_capital), 1.0) * 100.0, 3)
    ret_on_deployed_pct = round(net_pnl / max(total_cost, 1.0) * 100.0, 3)
    avg_cost = round(total_buy_amount / max(total_shares, 1), 4)

    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "initial_entry_price": round(init_entry_px, 4),
        "initial_shares": init_shares,
        "addon_triggered": addon_triggered,
        "addon_stage": addon_stage,
        "addon_date": addon_date,
        "addon_price": round(addon_price, 4) if addon_price is not None else None,
        "addon_shares": addon_shares,
        "fallback_single_shot": bool(staged_plan.fallback_single_shot),
        "total_shares": total_shares,
        "avg_cost": avg_cost,
        "final_stop_price": round(active_stop_px, 4),
        "exit_date": exit_date,
        "exit_price": round(float(exit_price), 4),
        "exit_reason": exit_reason,
        "total_buy_amount": total_buy_amount,
        "total_buy_fee": total_buy_fee,
        "sell_fee": sell_fee,
        "total_fees": total_fees,
        "net_pnl": net_pnl,
        "return_on_capital_pct": ret_on_capital_pct,
        "return_on_deployed_pct": ret_on_deployed_pct,
        "is_win": net_pnl > 0.0,
    }


def _calc_prior_atr_pct(prior_bars: Sequence[Dict[str, Any]], period: int = 20) -> float:
    """严格基于入场前（dt <= t0）日线计算平均真实波幅占收盘价比例（零未来函数）。"""
    if len(prior_bars) < 2:
        return 0.055
    closes = np.asarray([float(b["close"]) for b in prior_bars], dtype=np.float64)
    highs = np.asarray([float(b["high"]) for b in prior_bars], dtype=np.float64)
    lows = np.asarray([float(b["low"]) for b in prior_bars], dtype=np.float64)
    if closes[-1] <= 0.0:
        return 0.055
    prev_c = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
    )
    win = tr[-min(len(tr), period) :]
    return float(np.mean(win)) / max(float(closes[-1]), 1e-9) if len(win) > 0 else 0.055


def simulate_trend_ride_exit(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_mode: str = "next_open",
    risk_cfg: SmallCapRiskConfig | None = None,
    max_hold_days: int | None = None,
    open_gap_range_pct: Tuple[float, float] | None = None,
    slippage_pct: float | None = None,
) -> Dict[str, Any]:
    """
    混合两段式（Hybrid）主升浪趋势持仓退出模拟引擎（经样本外防过拟合验证）：
    彻底解决“无条件宽止损在样本外弱市胜率崩盘”与“全程 4% 窄回撤卖飞主升大牛股”的两难矛盾：
    1. 入场撮合：默认 T+1 开盘叠加涨停边界内单边滑点入场，严格剔除 T+1 一字涨停不可买；
    2. 阶段一 · 试错与防守确认期（浮盈 < +15%）：
       - 基于含滑点实际买入成本价严守盘中 -5% 机械硬止损（跳空按 open，一字跌停顺延至下一非跌停日 open），绝不无条件放宽至 -8%；
       - 浮盈 >= +6% 立即激活成本 +1% 保本保护，保住绝大多数冲高回落普通脉冲股不亏钱；
       - 买入满 3 个交易日收盘未脱离成本区直接时间止损换仓；
    3. 阶段二 · 主升真龙格局期（一旦浮盈 >= +15% 确认强主升，自动切换）：
       - 解除旧版 4% 盘中毛刺止盈，设置成本 +5% 硬盈利底线杜绝大肉倒亏；
       - 生命线：收盘价有效跌破 MA10（< 0.995 × MA10）确认趋势终结离场；
       - 宽幅移动止盈：浮盈 15%~40% 期间按最高收盘价回撤 10% 收盘止盈；
       - 超级主升锁利：浮盈 >= +40% 后自动收紧至“收盘跌破 MA5 且当日跌幅 <= -3%”或“最高收盘回撤 >= 8%”；
    4. 所有退出均按退出日对应前收盘做跌停边界内卖出滑点钳位，遇一字跌停顺延至下一非一字跌停交易日 open 卖出。
    """
    rcfg = risk_cfg or SmallCapRiskConfig()
    if slippage_pct is not None:
        rcfg = rcfg.model_copy(update={"slippage_pct": float(slippage_pct)})
    eff_slip = float(rcfg.slippage_pct)
    if not future_bars:
        return {"status": "pending_future_bars", "note": "无次交易日行情"}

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
            return {
                "status": "untradable_limit_up",
                "entry_date": str(b1["dt"]),
                "entry_price": round(float(b1["open"]), 4),
                "note": f"次日 {b1['dt']} 一字涨停不可成交",
            }
        entry_date = str(b1["dt"])
        raw_entry_price = float(b1["open"])
        if open_gap_range_pct is not None and t0_close > 0.0:
            gap_pct = (raw_entry_price - float(t0_close)) / float(t0_close) * 100.0
            lo_gap, hi_gap = float(open_gap_range_pct[0]), float(open_gap_range_pct[1])
            if gap_pct < lo_gap or gap_pct > hi_gap:
                return {
                    "status": "skipped_open_gap",
                    "entry_date": entry_date,
                    "entry_price": round(raw_entry_price, 4),
                    "open_gap_pct": round(gap_pct, 3),
                    "note": f"次日 {entry_date} 竞价开盘 {gap_pct:+.2f}% 超出冷静区间 [{lo_gap:+.1f}%, {hi_gap:+.1f}%]，按纪律放弃",
                }
        entry_price = apply_execution_slippage(
            raw_entry_price,
            "buy",
            eff_slip,
            limit_up_price=buy_limit_up,
        )
        sell_start_idx = 1  # A 股 T+1 约束：买入当日不可卖出
    else:
        entry_date = str(prior_bars[-1]["dt"]) if prior_bars else ""
        entry_price = apply_execution_slippage(
            float(t0_close),
            "buy",
            eff_slip,
            limit_up_price=buy_limit_up,
        )
        sell_start_idx = 0

    pos = calculate_single_stock_position(entry_price, rcfg)
    if pos.shares < 100:
        return {
            "status": "unaffordable_capital",
            "entry_date": entry_date,
            "entry_price": round(entry_price, 4),
            "note": f"入场价 {entry_price:.2f} 买 1 手超出 {rcfg.account_capital:.0f} 元本金",
        }

    # 严格基于入场前日线记录 ATR20% 诊断指标（零未来函数）
    atr20_pct = _calc_prior_atr_pct(prior_bars, period=20)
    use_close_be = bool(rcfg.hybrid_use_close_breakeven)
    hard_stop_px = round(entry_price * (1.0 + rcfg.hard_stop_loss_pct), 4)
    if use_close_be:
        be_trigger_px = entry_price * (1.0 + float(rcfg.hybrid_close_be_activate_pct))
        be_stop_px = round(entry_price * (1.0 + float(rcfg.hybrid_close_be_floor_pct)), 4)
    else:
        be_trigger_px = entry_price * (1.0 + rcfg.trailing_breakeven_pct)
        be_stop_px = round(entry_price * 1.01, 4)
    phase2_trigger_px = entry_price * (1.0 + rcfg.trend_phase2_activate_pct)
    phase2_floor_px = round(entry_price * (1.0 + rcfg.trend_phase2_profit_floor_pct), 4)
    ma_win = max(5, int(rcfg.trend_ma_exit_window))
    hold_limit = int(max_hold_days or rcfg.trend_max_hold_days)

    close_history: List[float] = [float(b["close"]) for b in prior_bars]
    peak_close = entry_price
    peak_high = entry_price
    be_armed = False
    in_phase2 = False

    if entry_mode == "next_open":
        b1 = future_bars[0]
        close_history.append(float(b1["close"]))
        peak_close = max(peak_close, float(b1["close"]))
        peak_high = max(peak_high, float(b1["high"]))
        if use_close_be:
            if peak_close >= be_trigger_px:
                be_armed = True
            if peak_close >= phase2_trigger_px:
                in_phase2 = True
        else:
            if peak_high >= be_trigger_px:
                be_armed = True
            if peak_close >= phase2_trigger_px or peak_high >= phase2_trigger_px:
                in_phase2 = True

    max_idx = min(len(future_bars), hold_limit)
    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = "holding_to_end"
    hold_days = max_idx

    for idx in range(sell_start_idx, max_idx):
        bar = future_bars[idx]
        if idx > 0 or entry_mode != "next_open":
            close_history.append(float(bar["close"]))

        prev_c = float(future_bars[idx - 1]["close"]) if idx > 0 else float(t0_close)
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        pct_day = (bar_close - prev_c) / max(prev_c, 1e-9)

        limit_down = is_one_word_limit_down(
            prev_close=prev_c,
            bar_open=bar_open,
            bar_high=bar_high,
            bar_low=bar_low,
            bar_close=bar_close,
        )

        # === 阶段一：试错防守确认期（浮盈未达 +15%）===
        if not in_phase2:
            if use_close_be:
                # 收盘版 Hybrid V2：盘中仅保留 -5% 机械硬止损，废除盘中 +6% 触发 +1% 毛刺保本
                if bar_low <= hard_stop_px + 1e-9:
                    if limit_down:
                        d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                        if d_dt is None or d_px is None or d_prev_c is None:
                            return {"status": "pending_future_bars", "note": f"{bar['dt']} 一字跌停等待开板卖出"}
                        exit_date = d_dt
                        exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                        exit_reason = "hybrid_p1_hard_stop(-5%)_ld_delayed"
                        hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
                    elif bar_open < hard_stop_px:
                        exit_date = str(bar["dt"])
                        exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                        exit_reason = "hybrid_p1_hard_stop(-5%)_gap_open"
                        hold_days = idx + 1
                    else:
                        exit_date = str(bar["dt"])
                        exit_price = _apply_sell_slippage(hard_stop_px, prev_c, eff_slip)
                        exit_reason = "hybrid_p1_hard_stop(-5%)"
                        hold_days = idx + 1
                    break

                # 已由前日收盘浮盈 >= +8% 激活保本：仅当今日收盘价 <= 成本 +0.5% 才按收盘价止盈离场
                if be_armed and bar_close <= be_stop_px + 1e-9:
                    be_floor_tag = f"hybrid_v2_p1_close_breakeven(+{rcfg.hybrid_close_be_floor_pct * 100:.1f}%)"
                    if limit_down:
                        d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                        if d_dt is None or d_px is None or d_prev_c is None:
                            return {"status": "pending_future_bars", "note": f"{bar['dt']} 收盘保本遇一字跌停"}
                        exit_date = d_dt
                        exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                        exit_reason = f"{be_floor_tag}_ld_delayed"
                        hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
                    else:
                        exit_date = str(bar["dt"])
                        exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
                        exit_reason = be_floor_tag
                        hold_days = idx + 1
                    break

                peak_high = max(peak_high, bar_high)
                peak_close = max(peak_close, bar_close)
                if peak_close >= be_trigger_px:
                    be_armed = True
                if peak_close >= phase2_trigger_px:
                    in_phase2 = True
            else:
                # V1 兼容分支（仅供 walk_forward.py 旧基线对照复现）
                active_stop_px = be_stop_px if be_armed else hard_stop_px
                stop_tag = "hybrid_p1_breakeven(+1%)" if be_armed else "hybrid_p1_hard_stop(-5%)"

                if bar_low <= active_stop_px + 1e-9:
                    if limit_down:
                        d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                        if d_dt is None or d_px is None or d_prev_c is None:
                            return {"status": "pending_future_bars", "note": f"{bar['dt']} 一字跌停等待开板卖出"}
                        exit_date = d_dt
                        exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                        exit_reason = f"{stop_tag}_ld_delayed"
                        hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
                    elif bar_open < active_stop_px:
                        exit_date = str(bar["dt"])
                        exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                        exit_reason = f"{stop_tag}_gap_open"
                        hold_days = idx + 1
                    else:
                        exit_date = str(bar["dt"])
                        exit_price = _apply_sell_slippage(active_stop_px, prev_c, eff_slip)
                        exit_reason = stop_tag
                        hold_days = idx + 1
                    break

                peak_high = max(peak_high, bar_high)
                peak_close = max(peak_close, bar_close)
                if peak_high >= be_trigger_px:
                    be_armed = True
                if peak_close >= phase2_trigger_px or peak_high >= phase2_trigger_px:
                    in_phase2 = True

            if (
                not in_phase2
                and idx == (rcfg.time_stop_days - 1)
                and bar_close <= entry_price * (1.0 + pos.roundtrip_breakeven_pct)
            ):
                if limit_down:
                    d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                    if d_dt is None or d_px is None or d_prev_c is None:
                        return {"status": "pending_future_bars", "note": f"{bar['dt']} 3日时间止损遇一字跌停"}
                    exit_date = d_dt
                    exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                    exit_reason = "hybrid_p1_time_stop_3d_ld_delayed"
                    hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
                else:
                    exit_date = str(bar["dt"])
                    exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
                    exit_reason = "hybrid_p1_time_stop_3d"
                    hold_days = idx + 1
                break
            continue

        # === 阶段二：主升真龙格局期（已确认浮盈 >= +15%，解除 4% 窄回撤）===
        # 1) 硬盈利底线保护（成本 +5%，防止极端反杀大肉倒亏）
        if bar_low <= phase2_floor_px + 1e-9:
            if limit_down:
                d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                if d_dt is None or d_px is None or d_prev_c is None:
                    return {"status": "pending_future_bars", "note": f"{bar['dt']} 触发阶段二底线但一字跌停"}
                exit_date = d_dt
                exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                exit_reason = "hybrid_p2_profit_floor_ld_delayed(+5%)"
                hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
            elif bar_open < phase2_floor_px:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "hybrid_p2_profit_floor_gap_open(+5%)"
                hold_days = idx + 1
            else:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(phase2_floor_px, prev_c, eff_slip)
                exit_reason = "hybrid_p2_profit_floor(+5%)"
                hold_days = idx + 1
            break

        # 2) 收盘趋势跟踪与分级移动止盈（过滤盘中洗盘毛刺）
        ma5 = float(np.mean(close_history[-5:])) if len(close_history) >= 5 else None
        ma_life = float(np.mean(close_history[-ma_win:])) if len(close_history) >= ma_win else None
        prev_peak_close = peak_close
        peak_close = max(peak_close, bar_close)
        peak_high = max(peak_high, bar_high)
        peak_gain = (prev_peak_close - entry_price) / max(entry_price, 1e-9)

        triggered_close_reason: str | None = None
        if peak_gain >= rcfg.trend_super_activate_pct:
            if bar_close <= prev_peak_close * (1.0 - rcfg.trend_super_trail_dd_pct):
                triggered_close_reason = (
                    f"hybrid_p2_super_trail(-{rcfg.trend_super_trail_dd_pct*100:.0f}% from {prev_peak_close:.2f})"
                )
            elif ma5 is not None and bar_close < ma5 * 0.995 and pct_day <= -0.03:
                triggered_close_reason = f"hybrid_p2_super_ma5_break(close<{ma5:.2f})"

        if triggered_close_reason is None and bar_close <= prev_peak_close * (1.0 - rcfg.trend_trail_dd_pct):
            triggered_close_reason = (
                f"hybrid_p2_trail(-{rcfg.trend_trail_dd_pct*100:.0f}% from {prev_peak_close:.2f})"
            )

        if triggered_close_reason is None and ma_life is not None and bar_close < ma_life * 0.995:
            triggered_close_reason = f"hybrid_p2_ma{ma_win}_break({bar_close:.2f}<{ma_life:.2f})"

        if triggered_close_reason is not None:
            if limit_down:
                d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(future_bars, idx + 1, bar_close)
                if d_dt is None or d_px is None or d_prev_c is None:
                    return {"status": "pending_future_bars", "note": f"{bar['dt']} 触发 {triggered_close_reason} 但一字跌停"}
                exit_date = d_dt
                exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                exit_reason = f"{triggered_close_reason}_ld_delayed"
                hold_days = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
            else:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_close, prev_c, eff_slip)
                exit_reason = triggered_close_reason
                hold_days = idx + 1
            break

    if exit_date is None or exit_price is None:
        end_idx = max_idx - 1
        end_bar = future_bars[end_idx]
        end_prev_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
        exit_date = str(end_bar["dt"])
        exit_price = _apply_sell_slippage(float(end_bar["close"]), end_prev_c, eff_slip)
        exit_reason = "max_hold_close" if len(future_bars) >= hold_limit else "holding_to_end"
        hold_days = max_idx

    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=rcfg,
        shares=pos.shares,
    )
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": pos.shares,
        "capital_utilization_pct": round(pos.capital_utilization_pct * 100.0, 2),
        "atr20_pct": round(atr20_pct * 100.0, 2),
        "hard_stop_pct": round(rcfg.hard_stop_loss_pct * 100.0, 2),
        "phase2_activated": in_phase2,
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "peak_high": round(peak_high, 3),
        "peak_gain_pct": round((peak_high - entry_price) / max(entry_price, 1e-9) * 100.0, 2),
        "exit_reason": exit_reason,
        "is_win": float(trade_res["net_return_pct"]) > 0.0,
    }


def _resolve_delayed_or_close_sell(
    future_bars: Sequence[Dict[str, Any]],
    idx: int,
    bar: Dict[str, Any],
    prev_c: float,
    limit_down: bool,
    eff_slip: float,
    reason: str,
    sell_at_open: bool = False,
) -> Tuple[str | None, float | None, str, int]:
    """统一处理一字跌停顺延开板或正常开盘/收盘滑点卖出结算。"""
    bar_close = float(bar["close"])
    if limit_down:
        d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(
            future_bars=future_bars,
            start_idx=idx + 1,
            prev_close_at_start=bar_close,
        )
        if d_dt is None or d_px is None or d_prev_c is None:
            return None, None, f"pending_limit_down_open", idx + 1
        hold_d = next((i + 1 for i, b in enumerate(future_bars) if str(b["dt"]) == d_dt), idx + 1)
        return d_dt, _apply_sell_slippage(d_px, d_prev_c, eff_slip), f"{reason}_ld_delayed", hold_d
    raw_px = float(bar["open"]) if sell_at_open else bar_close
    return str(bar["dt"]), _apply_sell_slippage(raw_px, prev_c, eff_slip), reason, idx + 1


def simulate_momentum_ride_exit(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_mode: str = "next_open",
    risk_cfg: SmallCapRiskConfig | None = None,
    max_hold_days: int | None = None,
    open_gap_range_pct: Tuple[float, float] | None = None,
    slippage_pct: float | None = None,
) -> Dict[str, Any]:
    """
    短线「只要在涨就不动，走弱就立马撤退」动量跟随退出引擎（严格遵循 A 股 T+1 与真实滑点/跌停顺延）：
    1. 不设强迫卖飞正在主升股票的 T+3 固定时间清仓线；只要封死涨停或站稳 MA5 上升结构就一直持有；
    2. 四级即时走弱撤退触发器：
       - 成本刚性止损：盘中触及或跳空跌破 hard_stop_loss_pct（默认 -5%）立即撤退；
       - 紧密移动锁利：最高收盘曾达 mr_trail_activate_pct（+10%）后，只要非封死涨停且从最高收盘回撤 >= mr_trail_dd_pct（4.5%），
         或次日大幅跳空吐光利润至成本 +1% 以下，立即兑现止盈；
       - 短线破位/滞涨即撤：若当日未封死涨停，出现“放量长上影收阴/滞涨”、“收盘跌破 MA5 生命线”，或“前日大阳/涨停次日直接低开核按钮(<-3.5%)或断板收中阴(<-3%)”，当日立即撤退；
       - 假突破死水淘汰：买后满 mr_stagnation_days（3日）仍彻底趴窝（历史峰值及当日收盘均未超过 +2%），淘汰换仓。
    """
    rcfg = risk_cfg or SmallCapRiskConfig()
    if slippage_pct is not None:
        rcfg = rcfg.model_copy(update={"slippage_pct": float(slippage_pct)})
    eff_slip = float(rcfg.slippage_pct)
    if not future_bars:
        return {"status": "pending_future_bars", "note": "无次交易日行情"}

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
            return {
                "status": "untradable_limit_up",
                "entry_date": str(b1["dt"]),
                "entry_price": round(float(b1["open"]), 4),
                "note": f"次日 {b1['dt']} 一字涨停不可成交",
            }
        entry_date = str(b1["dt"])
        raw_entry_price = float(b1["open"])
        if open_gap_range_pct is not None and t0_close > 0.0:
            gap_pct = (raw_entry_price - float(t0_close)) / float(t0_close) * 100.0
            lo_gap, hi_gap = float(open_gap_range_pct[0]), float(open_gap_range_pct[1])
            if gap_pct < lo_gap or gap_pct > hi_gap:
                return {
                    "status": "skipped_open_gap",
                    "entry_date": entry_date,
                    "entry_price": round(raw_entry_price, 4),
                    "open_gap_pct": round(gap_pct, 3),
                    "note": f"次日 {entry_date} 竞价开盘 {gap_pct:+.2f}% 超出区间 [{lo_gap:+.1f}%, {hi_gap:+.1f}%]，跳过",
                }
        if len(future_bars) < 2:
            return {"status": "pending_future_bars", "note": "仅有 T+1 当日行情、缺少可卖出 T+2 交易日，严守 A 股 T+1"}
        entry_price = apply_execution_slippage(
            raw_entry_price, "buy", eff_slip, limit_up_price=buy_limit_up
        )
        sell_start_idx = 1
    else:
        entry_date = str(prior_bars[-1]["dt"]) if prior_bars else ""
        entry_price = apply_execution_slippage(
            float(t0_close), "buy", eff_slip, limit_up_price=buy_limit_up
        )
        sell_start_idx = 0

    pos = calculate_single_stock_position(entry_price, rcfg)
    if pos.shares < 100:
        return {
            "status": "unaffordable_capital",
            "entry_date": entry_date,
            "entry_price": round(entry_price, 4),
            "note": f"入场价 {entry_price:.2f} 买 1 手超出 {rcfg.account_capital:.0f} 元本金",
        }

    atr20_pct = _calc_prior_atr_pct(prior_bars, period=20)
    hard_stop_px = round(entry_price * (1.0 + float(rcfg.hard_stop_loss_pct)), 4)
    trail_act_px = entry_price * (1.0 + float(rcfg.mr_trail_activate_pct))
    trail_dd = float(rcfg.mr_trail_dd_pct)
    life_win = max(3, int(rcfg.mr_life_ma_window))
    ma_tol = float(rcfg.mr_ma_break_tol)
    stagnation_idx = max(1, int(rcfg.mr_stagnation_days) - 1)
    min_burst_px = entry_price * (1.0 + float(rcfg.mr_min_burst_pct))
    hold_limit = int(max_hold_days or rcfg.mr_max_hold_days)

    close_history: List[float] = [float(b["close"]) for b in prior_bars]
    peak_close = entry_price
    peak_high = entry_price
    prev_day_strong = bool(
        prior_bars
        and len(prior_bars) >= 2
        and (float(prior_bars[-1]["close"]) / max(float(prior_bars[-2]["close"]), 1e-9) - 1.0) >= 0.065
    )

    if entry_mode == "next_open":
        b1 = future_bars[0]
        b1_c = float(b1["close"])
        close_history.append(b1_c)
        peak_close = max(peak_close, b1_c)
        peak_high = max(peak_high, float(b1["high"]))
        prev_day_strong = ((b1_c - float(t0_close)) / max(float(t0_close), 1e-9)) >= 0.065

    max_idx = min(len(future_bars), hold_limit)
    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = "holding_to_end"
    hold_days = max_idx

    for idx in range(sell_start_idx, max_idx):
        bar = future_bars[idx]
        if idx > 0 or entry_mode != "next_open":
            close_history.append(float(bar["close"]))

        prev_c = float(future_bars[idx - 1]["close"]) if idx > 0 else float(t0_close)
        bar_open = float(bar["open"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])
        bar_close = float(bar["close"])
        pct_day = (bar_close - prev_c) / max(prev_c, 1e-9)
        open_pct_day = (bar_open - prev_c) / max(prev_c, 1e-9)
        turn_raw = float(bar.get("turnover_rate") or 0.0)
        turn_dec = (turn_raw / 100.0) if turn_raw > 1.5 else turn_raw

        limit_down = is_one_word_limit_down(prev_c, bar_open, bar_high, bar_low, bar_close)
        is_sealed_up = (pct_day >= 0.095) and (bar_high > 0.0) and (bar_close >= bar_high * 0.9985)

        prev_peak_close = peak_close
        peak_close = max(peak_close, bar_close)
        peak_high = max(peak_high, bar_high)

        # 1) 物理时间轴校验：先处理一字跌停顺延与 09:25 竞价开盘触发条件，再检查盘中低点硬止损
        if not limit_down:
            if prev_peak_close >= trail_act_px and bar_open <= entry_price * 1.01:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "mr_trail_gap_protect"
                hold_days = idx + 1
                break
            if prev_day_strong and open_pct_day <= -0.035:
                exit_date = str(bar["dt"])
                exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                exit_reason = "mr_break_board_weak_gap_open"
                hold_days = idx + 1
                break

        if bar_low <= hard_stop_px + 1e-9:
            if limit_down:
                ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                    future_bars, idx, bar, prev_c, True, eff_slip, "mr_hard_stop(-5%)"
                )
                if ex_dt is None or ex_px is None:
                    return {"status": "pending_future_bars", "note": f"{bar['dt']} 一字跌停等待开板卖出"}
            elif bar_open < hard_stop_px:
                ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                    future_bars, idx, bar, prev_c, False, eff_slip, "mr_hard_stop(-5%)_gap_open", sell_at_open=True
                )
            else:
                ex_dt = str(bar["dt"])
                ex_px = _apply_sell_slippage(hard_stop_px, prev_c, eff_slip)
                ex_rs = "mr_hard_stop(-5%)"
                hd = idx + 1
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_rs, hd
            break

        # 2) 只要今日收盘仍封死涨停，坚决锁仓不动
        if is_sealed_up:
            prev_day_strong = True
            continue

        # 3) 爆发股紧密移动回撤止盈（曾 >= +10%，未封板且发生回撤立即兑现）
        if prev_peak_close >= trail_act_px and bar_close <= prev_peak_close * (1.0 - trail_dd):
            ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                future_bars, idx, bar, prev_c, limit_down, eff_slip,
                f"mr_trail_stop(-{trail_dd * 100:.1f}%)"
            )
            if ex_dt is None or ex_px is None:
                return {"status": "pending_future_bars", "note": f"{bar['dt']} 触及紧密回撤止盈遇一字跌停"}
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_rs, hd
            break

        # 4) 短线走弱即时撤退信号
        hl = bar_high - bar_low
        cs = ((bar_close - bar_low) / hl) if hl > 1e-6 else (1.0 if pct_day >= 0 else 0.0)
        ma_life = float(np.mean(close_history[-life_win:])) if len(close_history) >= life_win else None

        weak_reason: str | None = None
        if prev_day_strong and pct_day <= -0.03:
            weak_reason = "mr_break_board_weak_close"
        elif hl > 1e-6 and cs < float(rcfg.mr_weak_upper_shadow_cs) and (
            pct_day < -0.005 or turn_dec >= float(rcfg.mr_weak_high_turnover)
        ):
            weak_reason = "mr_weak_upper_shadow_dump"
        elif ma_life is not None and bar_close < ma_life * ma_tol and (pct_day < 0.0 or bar_close < bar_open):
            weak_reason = f"mr_ma{life_win}_break({bar_close:.2f}<{ma_life:.2f})"
        elif idx == stagnation_idx and prev_peak_close < min_burst_px and bar_close < min_burst_px and pct_day < 0.02:
            weak_reason = "mr_stagnation_timeout"

        if weak_reason is not None:
            ex_dt, ex_px, ex_rs, hd = _resolve_delayed_or_close_sell(
                future_bars, idx, bar, prev_c, limit_down, eff_slip, weak_reason, sell_at_open=False
            )
            if ex_dt is None or ex_px is None:
                return {"status": "pending_future_bars", "note": f"{bar['dt']} 触发 {weak_reason} 但一字跌停"}
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_rs, hd
            break

        prev_day_strong = pct_day >= 0.065

    if exit_date is None or exit_price is None:
        end_idx = max_idx - 1
        end_bar = future_bars[end_idx]
        end_prev_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
        exit_date = str(end_bar["dt"])
        exit_price = _apply_sell_slippage(float(end_bar["close"]), end_prev_c, eff_slip)
        exit_reason = "mr_max_hold_close" if len(future_bars) >= hold_limit else "holding_to_end"
        hold_days = max_idx

    trade_res = calculate_net_trade_return(
        entry_price=entry_price,
        exit_price=exit_price,
        risk_cfg=rcfg,
        shares=pos.shares,
    )
    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(entry_price, 4),
        "exit_date": exit_date,
        "exit_price": round(exit_price, 4),
        "hold_days": hold_days,
        "planned_shares": pos.shares,
        "capital_utilization_pct": round(pos.capital_utilization_pct * 100.0, 2),
        "atr20_pct": round(atr20_pct * 100.0, 2),
        "hard_stop_pct": round(float(rcfg.hard_stop_loss_pct) * 100.0, 2),
        "total_fees": round(float(trade_res["total_fees"]), 2),
        "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
        "stock_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
        "net_pnl": round(float(trade_res["net_pnl"]), 2),
        "peak_high": round(peak_high, 3),
        "peak_gain_pct": round((peak_high - entry_price) / max(entry_price, 1e-9) * 100.0, 2),
        "exit_reason": exit_reason,
        "is_win": float(trade_res["net_return_pct"]) > 0.0,
    }


def _build_bar_index(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """将单标的日线 DataFrame 转为 {YYYY-MM-DD: {open, high, low, close, volume, turnover_rate}} 快速查找表。"""
    if df is None or df.empty:
        return {}
    has_vol = "volume" in df.columns
    has_tr = "turnover_rate" in df.columns
    out: Dict[str, Dict[str, float]] = {}
    for row in df.itertuples(index=False):
        dt_str = pd.Timestamp(row.dt).strftime("%Y-%m-%d")
        out[dt_str] = {
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "volume": float(row.volume) if has_vol and pd.notna(row.volume) else 0.0,
            "turnover_rate": float(row.turnover_rate) if has_tr and pd.notna(row.turnover_rate) else 0.0,
        }
    return out


def _summarize_eval_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """对一组回测评估记录计算扣费后真实净收益、毛收益、平均费用、止损次数及相对沪深 300 超额胜率。"""
    total = len(rows)
    evaluated = [r for r in rows if r.get("status") == "evaluated"]
    pending = sum(1 for r in rows if r.get("status") == "pending_future_bars")
    untradable = sum(1 for r in rows if r.get("status") == "untradable_limit_up")
    unaffordable = sum(1 for r in rows if r.get("status") == "unaffordable_capital")
    missing = total - len(evaluated) - pending - untradable - unaffordable

    if not evaluated:
        return {
            "total_records": total,
            "evaluated_count": 0,
            "pending_count": pending,
            "untradable_limit_up_count": untradable,
            "unaffordable_count": unaffordable,
            "missing_data_count": missing,
            "avg_return_pct": None,
            "avg_gross_return_pct": None,
            "median_return_pct": None,
            "win_rate_pct": None,
            "avg_bench_return_pct": None,
            "avg_excess_return_pct": None,
            "outperform_rate_pct": None,
            "max_loss_pct": None,
            "avg_total_fees": None,
            "stop_loss_count": 0,
            "time_stop_count": 0,
        }

    stk_rets = np.asarray([float(r["stock_return_pct"]) for r in evaluated], dtype=np.float64)
    gross_rets = np.asarray(
        [
            float(r["gross_return_pct"]) if r.get("gross_return_pct") is not None else float(r["stock_return_pct"])
            for r in evaluated
        ],
        dtype=np.float64,
    )
    fees_arr = np.asarray(
        [float(r["total_fees"]) for r in evaluated if r.get("total_fees") is not None],
        dtype=np.float64,
    )
    bmk_rets = np.asarray([float(r["bench_return_pct"]) for r in evaluated], dtype=np.float64)
    exc_rets = np.asarray([float(r["excess_return_pct"]) for r in evaluated], dtype=np.float64)
    wins = sum(1 for r in evaluated if r.get("is_win"))
    outperforms = sum(1 for r in evaluated if r.get("is_outperform"))
    stop_cnt = sum(1 for r in evaluated if str(r.get("exit_reason") or "").startswith("hard_stop"))
    time_stop_cnt = sum(1 for r in evaluated if str(r.get("exit_reason") or "").startswith("time_stop"))

    return {
        "total_records": total,
        "evaluated_count": len(evaluated),
        "pending_count": pending,
        "untradable_limit_up_count": untradable,
        "unaffordable_count": unaffordable,
        "missing_data_count": missing,
        "avg_return_pct": round(float(np.mean(stk_rets)), 3),
        "avg_gross_return_pct": round(float(np.mean(gross_rets)), 3),
        "median_return_pct": round(float(np.median(stk_rets)), 3),
        "win_rate_pct": round(wins / len(evaluated) * 100.0, 2),
        "avg_bench_return_pct": round(float(np.mean(bmk_rets)), 3),
        "avg_excess_return_pct": round(float(np.mean(exc_rets)), 3),
        "outperform_rate_pct": round(outperforms / len(evaluated) * 100.0, 2),
        "max_loss_pct": round(float(np.min(stk_rets)), 3),
        "avg_total_fees": round(float(np.mean(fees_arr)), 2) if fees_arr.size > 0 else None,
        "stop_loss_count": stop_cnt,
        "time_stop_count": time_stop_cnt,
    }


def evaluate_recommendations(
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    settings: AppSettings | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    entry_mode: str | None = None,
    include_mock: bool = True,
    as_of_date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    prompt_hash: str | None = None,
    final_ratings: Sequence[str] | None = None,
    ump_statuses: Sequence[str] | None = None,
    sync_benchmark: bool = True,
    offline: bool = False,
    save_evals: bool = True,
    open_gap_range_pct: Tuple[float, float] | None = None,
    slippage_pct: float | None = None,
) -> Dict[str, Any]:
    """
    对 SQLite 中的历史 AI 推荐记录按短线 T+1 / T+2 / T+3 / T+5 核算 2 万元小资金扣费后净收益与超额胜率：
    - 统一默认 next_open（T+1 开盘叠加涨停边界内滑点入场），T+1 一字涨停跳过不计入胜率；
    - 强制通过 position_sizer 计算可买手数并扣除双边最低 5 元佣金 + 卖出印花税 + 双边过户费；
    - 模拟 -5% 硬止损（隔夜跳空低开按 open、盘中跌破按 stop_px、一字跌停顺延至下一可成交日 open，均叠下跌停边界内卖出滑点）与 3 日时间止损；
    - 同步构建 MAX_HOLDINGS=1 复利单槽位资金曲线 portfolio_curve。
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()
    rcfg = cfg.small_cap_risk
    if slippage_pct is not None:
        rcfg = rcfg.model_copy(update={"slippage_pct": float(slippage_pct)})
    eff_slip = float(rcfg.slippage_pct)
    mode = (entry_mode or cfg.backtest_entry_mode or "next_open").strip().lower()
    if mode not in VALID_ENTRY_MODES:
        raise ValueError(f"不支持的回测成交口径: {mode}，允许值: {VALID_ENTRY_MODES}")

    horizon_list = sorted({int(h) for h in horizons if int(h) > 0})
    short_h = 3 if 3 in horizon_list else (horizon_list[0] if horizon_list else 3)
    repo = repository or RecommendationRepository(cfg.sqlite_path)
    p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    b_store = benchmark_store or BenchmarkStore.from_settings(cfg)

    recs = repo.list_recommendations(
        as_of_date=as_of_date,
        start_date=start_date,
        end_date=end_date,
        include_mock=include_mock,
        prompt_hash=prompt_hash,
        final_ratings=final_ratings,
        ump_statuses=ump_statuses,
    )

    bench_sync_info: Dict[str, Any] = {}
    min_rec_date = min((r["as_of_date"] for r in recs), default=None)
    if sync_benchmark:
        sync_start = (
            (datetime.strptime(min_rec_date, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")
            if min_rec_date
            else None
        )
        bench_sync_info = b_store.sync_benchmark(
            symbol=cfg.benchmark_symbol or DEFAULT_BENCHMARK_SYMBOL,
            start_date=sync_start,
            offline=offline,
        )

    if not recs:
        return {
            "entry_mode": mode,
            "horizons": horizon_list,
            "benchmark_symbol": cfg.benchmark_symbol,
            "benchmark_sync": bench_sync_info,
            "small_cap_risk": rcfg.model_dump(),
            "recommendation_count": 0,
            "by_horizon": {f"T+{h}": _summarize_eval_rows([]) for h in horizon_list},
            "by_trend_ride": _summarize_eval_rows([]),
            "by_momentum_ride": _summarize_eval_rows([]),
            "by_ump_status": {},
            "by_final_rating": {},
            "by_prompt_hash": {},
            "by_strategy_track": {},
            "portfolio_curve": simulate_single_slot_portfolio(
                [],
                [],
                [],
                risk_cfg=rcfg,
                short_horizon=short_h,
            ),
            "staged_entry_comparison": {
                "horizon": f"T+{short_h}",
                "evaluated_count": 0,
                "addon_triggered_count": 0,
                "addon_trigger_rate_pct": 0.0,
                "half_position_stop_saved_count": 0,
                "extra_fees_total_yuan": 0.0,
                "single_shot": None,
                "two_stage_right_side": None,
            },
            "details": [],
            "trend_ride_details": [],
            "momentum_ride_details": [],
        }

    symbols = sorted({str(r["symbol"]) for r in recs})
    query_start = (
        datetime.strptime(min_rec_date, "%Y-%m-%d") - timedelta(days=45)
    ).strftime("%Y-%m-%d")
    try:
        stock_bars_df = p_store.query_daily_bars(
            symbols=symbols, start_date=query_start, include_turnover_rate=True
        )
    except TypeError:
        stock_bars_df = p_store.query_daily_bars(symbols=symbols, start_date=query_start)
    stock_groups: Dict[str, List[Dict[str, Any]]] = {}
    if not stock_bars_df.empty:
        has_tr_col = "turnover_rate" in stock_bars_df.columns
        for sym, grp in stock_bars_df.groupby("symbol", sort=False):
            recs_list: List[Dict[str, Any]] = []
            for row in grp.itertuples(index=False):
                recs_list.append(
                    {
                        "dt": pd.Timestamp(row.dt).strftime("%Y-%m-%d"),
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close),
                        "turnover_rate": float(row.turnover_rate)
                        if has_tr_col and pd.notna(row.turnover_rate)
                        else 0.0,
                    }
                )
            stock_groups[str(sym)] = recs_list

    bench_df = b_store.load_bars(
        symbol=cfg.benchmark_symbol or DEFAULT_BENCHMARK_SYMBOL,
        start_date=query_start,
    )
    bench_map = _build_bar_index(bench_df)

    now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
    eval_rows: List[Dict[str, Any]] = []
    trend_rows: List[Dict[str, Any]] = []

    eff_open_gap_range = open_gap_range_pct if open_gap_range_pct is not None else rcfg.trend_open_gap_range_pct

    def _attach_bench_to_sim_row(sim_row: Dict[str, Any]) -> None:
        """为自适应退出模拟行对齐同窗口沪深 300 基准收益与超额收益（共享辅助函数）。"""
        if sim_row.get("status") != "evaluated":
            return
        b_en_bar = bench_map.get(str(sim_row["entry_date"]))
        b_ex_bar = bench_map.get(str(sim_row["exit_date"]))
        b_en_px = (b_en_bar["open"] if mode == "next_open" else b_en_bar["close"]) if b_en_bar else None
        b_ex_px = (
            b_ex_bar["open"]
            if str(sim_row.get("exit_reason", "")).endswith(("gap_open", "delayed", "gap_protect"))
            else b_ex_bar["close"]
        ) if b_ex_bar else None
        if b_en_px and b_ex_px and b_en_px > 0:
            b_ret = round((b_ex_px - b_en_px) / b_en_px * 100.0, 3)
            exc = round(float(sim_row["stock_return_pct"]) - b_ret, 3)
            sim_row["bench_return_pct"] = b_ret
            sim_row["excess_return_pct"] = exc
            sim_row["is_outperform"] = exc > 0.0
        else:
            sim_row["bench_return_pct"] = 0.0
            sim_row["excess_return_pct"] = float(sim_row["stock_return_pct"])
            sim_row["is_outperform"] = float(sim_row["stock_return_pct"]) > 0.0

    momentum_rows: List[Dict[str, Any]] = []
    # 从 recommendation 循环顶部外提避免无谓声明（已在上方定义 eval_rows / trend_rows）
    for rec in recs:
        rec_id = int(rec["id"])
        sym = str(rec["symbol"])
        t0_date = str(rec["as_of_date"])
        rec_track = str(rec.get("strategy_track") or "v2_trend").strip().lower() or "v2_trend"
        bars = stock_groups.get(sym, [])

        prior_or_eq = [b for b in bars if b["dt"] <= t0_date]
        future_bars = [b for b in bars if b["dt"] > t0_date]
        t0_close = prior_or_eq[-1]["close"] if prior_or_eq else float(rec["ref_close_price"])

        # 同步核算主升浪自适应波段持仓（Trend Ride）绩效，解决 T+5 强平卖飞主升牛股的评估失真
        tr_sim = simulate_trend_ride_exit(
            prior_bars=prior_or_eq,
            future_bars=future_bars,
            t0_close=t0_close,
            entry_mode=mode,
            risk_cfg=rcfg,
            open_gap_range_pct=eff_open_gap_range,
        )
        _attach_bench_to_sim_row(tr_sim)
        tr_sim["rec_id"] = rec_id
        tr_sim["as_of_date"] = t0_date
        tr_sim["symbol"] = sym
        tr_sim["stock_name"] = rec["stock_name"]
        tr_sim["strategy_track"] = rec_track
        trend_rows.append(tr_sim)

        # 同步核算短线动量跟随（Momentum Ride：只要在涨就不动，走弱立马撤退）对照绩效
        mr_sim = simulate_momentum_ride_exit(
            prior_bars=prior_or_eq,
            future_bars=future_bars,
            t0_close=t0_close,
            entry_mode=mode,
            risk_cfg=rcfg,
            open_gap_range_pct=eff_open_gap_range,
        )
        _attach_bench_to_sim_row(mr_sim)
        mr_sim["rec_id"] = rec_id
        mr_sim["as_of_date"] = t0_date
        mr_sim["symbol"] = sym
        mr_sim["stock_name"] = rec["stock_name"]
        mr_sim["strategy_track"] = rec_track
        momentum_rows.append(mr_sim)

        t1_limit_up = False
        t1_gain_pct = 0.0
        if mode == "next_open" and future_bars:
            b1 = future_bars[0]
            t1_gain_pct = round((b1["open"] - t0_close) / max(t0_close, 1e-9) * 100.0, 2)
            t1_limit_up = is_one_word_limit_up(
                t0_close=t0_close,
                t1_open=b1["open"],
                t1_high=b1["high"],
                t1_low=b1["low"],
                t1_close=b1["close"],
                min_gain_pct=9.5,
            )

        for h in horizon_list:
            base_row: Dict[str, Any] = {
                "rec_id": rec_id,
                "as_of_date": t0_date,
                "symbol": sym,
                "stock_name": rec["stock_name"],
                "llm_rating": rec["llm_rating"],
                "final_rating": rec["final_rating"],
                "ump_status": rec["ump_status"],
                "prompt_version": rec["prompt_version"],
                "prompt_hash": rec["prompt_hash"],
                "strategy_track": rec_track,
                "horizon_days": h,
                "entry_mode": mode,
                "entry_date": None,
                "entry_price": None,
                "exit_date": None,
                "exit_price": None,
                "planned_shares": None,
                "total_fees": None,
                "gross_return_pct": None,
                "net_pnl": None,
                "exit_reason": "",
                "stock_return_pct": None,
                "bench_entry_price": None,
                "bench_exit_price": None,
                "bench_return_pct": None,
                "excess_return_pct": None,
                "is_win": None,
                "is_outperform": None,
                "note": "",
                "evaluated_at": now_iso,
            }

            if not bars:
                base_row["status"] = "missing_stock_bars"
                base_row["note"] = "本地 Parquet 缺少该股日线数据"
                eval_rows.append(base_row)
                continue

            if mode == "next_open":
                if not future_bars:
                    base_row["status"] = "pending_future_bars"
                    base_row["note"] = f"尚无晚于 {t0_date} 的次交易日行情"
                    eval_rows.append(base_row)
                    continue

                b1 = future_bars[0]
                if t1_limit_up:
                    base_row["status"] = "untradable_limit_up"
                    base_row["entry_date"] = b1["dt"]
                    base_row["entry_price"] = round(b1["open"], 4)
                    base_row["note"] = (
                        f"次日 {b1['dt']} 出现一字涨停（相对 T0 收盘 +{t1_gain_pct:.2f}%），"
                        "不可成交，跳过不计入胜率"
                    )
                    eval_rows.append(base_row)
                    continue

                if len(future_bars) < h:
                    base_row["status"] = "pending_future_bars"
                    base_row["entry_date"] = b1["dt"]
                    base_row["entry_price"] = round(b1["open"], 4)
                    base_row["note"] = f"已走完 {len(future_bars)}/{h} 个交易日，等待满期"
                    eval_rows.append(base_row)
                    continue

                entry_date = str(b1["dt"])
                buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
                entry_price = apply_execution_slippage(
                    float(b1["open"]),
                    "buy",
                    eff_slip,
                    limit_up_price=buy_limit_up,
                )
            else:
                if len(future_bars) < h:
                    base_row["status"] = "pending_future_bars"
                    base_row["entry_date"] = prior_or_eq[-1]["dt"] if prior_or_eq else t0_date
                    base_row["entry_price"] = round(t0_close, 4)
                    base_row["note"] = f"已走完 {len(future_bars)}/{h} 个交易日，等待满期"
                    eval_rows.append(base_row)
                    continue

                entry_date = str(prior_or_eq[-1]["dt"] if prior_or_eq else t0_date)
                buy_limit_up = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
                entry_price = apply_execution_slippage(
                    float(t0_close),
                    "buy",
                    eff_slip,
                    limit_up_price=buy_limit_up,
                )

            # 2 万元小资金单票满仓手数核算
            pos_plan = calculate_single_stock_position(entry_price, rcfg)
            if pos_plan.shares < 100:
                base_row["status"] = "unaffordable_capital"
                base_row["entry_date"] = entry_date
                base_row["entry_price"] = round(entry_price, 4)
                base_row["planned_shares"] = 0
                base_row["note"] = (
                    f"入场价 {entry_price:.2f} 元买 1 手含费超出 {rcfg.account_capital:.0f} 元本金，跳过"
                )
                eval_rows.append(base_row)
                continue

            # 模拟 -5% 硬止损（含跳空低开按 open、一字跌停顺延开板日 open）与 3 日时间止损
            sim = _simulate_short_term_exit(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_price=entry_price,
                horizon_days=h,
                entry_mode=mode,
                risk_cfg=rcfg,
                roundtrip_breakeven_pct=pos_plan.roundtrip_breakeven_pct,
            )
            base_row["entry_date"] = entry_date
            base_row["entry_price"] = round(entry_price, 4)
            base_row["planned_shares"] = pos_plan.shares
            base_row["exit_reason"] = sim["exit_reason"]

            if sim["status"] != "ok":
                base_row["status"] = sim["status"]
                base_row["note"] = sim["note"]
                eval_rows.append(base_row)
                continue

            exit_date = str(sim["exit_date"])
            exit_price = float(sim["exit_price"])
            base_row["exit_date"] = exit_date
            base_row["exit_price"] = round(exit_price, 4)
            base_row["note"] = sim["note"]

            # 对齐基准收益（同入场日与实际离场日）
            b_entry_bar = bench_map.get(entry_date)
            b_exit_bar = bench_map.get(exit_date)
            b_entry_price = (
                (b_entry_bar["open"] if mode == "next_open" else b_entry_bar["close"])
                if b_entry_bar
                else None
            )
            if b_exit_bar:
                b_exit_price = (
                    b_exit_bar["open"]
                    if sim["exit_reason"].endswith("gap_open") or sim["exit_reason"].endswith("delayed")
                    else b_exit_bar["close"]
                )
            else:
                b_exit_price = None

            if b_entry_price is None or b_exit_price is None or b_entry_price <= 0.0:
                base_row["status"] = "missing_benchmark_bars"
                base_row["note"] = f"沪深 300 基准缺少 {entry_date} 或 {exit_date} 日线"
                eval_rows.append(base_row)
                continue

            # 强制经由 position_sizer 核算真实扣费净收益（双边最低 5 元佣金 + 印花税 + 过户费）
            trade_res = calculate_net_trade_return(
                entry_price=entry_price,
                exit_price=exit_price,
                risk_cfg=rcfg,
                shares=pos_plan.shares,
            )
            net_ret_pct = round(trade_res["net_return_pct"] * 100.0, 3)
            gross_ret_pct = round(trade_res["gross_return_pct"] * 100.0, 3)
            bmk_ret = round((b_exit_price - b_entry_price) / b_entry_price * 100.0, 3)
            exc_ret = round(net_ret_pct - bmk_ret, 3)

            base_row["status"] = "evaluated"
            base_row["total_fees"] = round(float(trade_res["total_fees"]), 2)
            base_row["gross_return_pct"] = gross_ret_pct
            base_row["net_pnl"] = round(float(trade_res["net_pnl"]), 2)
            base_row["stock_return_pct"] = net_ret_pct
            base_row["bench_entry_price"] = round(float(b_entry_price), 4)
            base_row["bench_exit_price"] = round(float(b_exit_price), 4)
            base_row["bench_return_pct"] = bmk_ret
            base_row["excess_return_pct"] = exc_ret
            base_row["is_win"] = net_ret_pct > 0.0
            base_row["is_outperform"] = exc_ret > 0.0
            eval_rows.append(base_row)

    if save_evals and eval_rows:
        repo.upsert_evaluations(eval_rows)

    by_horizon = {
        f"T+{h}": _summarize_eval_rows([r for r in eval_rows if r["horizon_days"] == h])
        for h in horizon_list
    }

    by_ump_status: Dict[str, Dict[str, Any]] = {}
    for ump_st in sorted({str(r["ump_status"]) for r in eval_rows}):
        by_ump_status[ump_st] = {
            f"T+{h}": _summarize_eval_rows(
                [r for r in eval_rows if r["ump_status"] == ump_st and r["horizon_days"] == h]
            )
            for h in horizon_list
        }

    by_final_rating: Dict[str, Dict[str, Any]] = {}
    for rating in sorted({str(r["final_rating"]) for r in eval_rows}):
        by_final_rating[rating] = {
            f"T+{h}": _summarize_eval_rows(
                [r for r in eval_rows if r["final_rating"] == rating and r["horizon_days"] == h]
            )
            for h in horizon_list
        }

    by_prompt_hash: Dict[str, Dict[str, Any]] = {}
    for phash in sorted({str(r["prompt_hash"]) for r in eval_rows}):
        by_prompt_hash[phash] = {
            f"T+{h}": _summarize_eval_rows(
                [r for r in eval_rows if r["prompt_hash"] == phash and r["horizon_days"] == h]
            )
            for h in horizon_list
        }

    by_strategy_track: Dict[str, Dict[str, Any]] = {}
    for track_k in sorted({str(r.get("strategy_track") or "v2_trend") for r in eval_rows}):
        t_eval_short = [r for r in eval_rows if r.get("strategy_track") == track_k and r["horizon_days"] == short_h]
        t_trend = [r for r in trend_rows if r.get("strategy_track") == track_k]
        t_mr = [r for r in momentum_rows if r.get("strategy_track") == track_k]
        by_strategy_track[track_k] = {
            "recommendation_count": sum(
                1 for r in recs if (str(r.get("strategy_track") or "v2_trend").strip().lower() or "v2_trend") == track_k
            ),
            f"T+{short_h}": _summarize_eval_rows(t_eval_short),
            "by_trend_ride": _summarize_eval_rows(t_trend),
            "by_momentum_ride": _summarize_eval_rows(t_mr),
        }

    by_trend_ride = _summarize_eval_rows(trend_rows)
    eval_trend = [r for r in trend_rows if r.get("status") == "evaluated"]
    by_trend_ride["avg_hold_days"] = (
        round(float(np.mean([int(r.get("hold_days", 0)) for r in eval_trend])), 1)
        if eval_trend
        else None
    )
    by_trend_ride["skipped_open_gap_count"] = sum(1 for r in trend_rows if r.get("status") == "skipped_open_gap")
    by_trend_ride["open_gap_range_pct"] = list(eff_open_gap_range) if eff_open_gap_range is not None else None

    by_momentum_ride = _summarize_eval_rows(momentum_rows)
    eval_mr = [r for r in momentum_rows if r.get("status") == "evaluated"]
    by_momentum_ride["avg_hold_days"] = (
        round(float(np.mean([int(r.get("hold_days", 0)) for r in eval_mr])), 1)
        if eval_mr
        else None
    )
    by_momentum_ride["skipped_open_gap_count"] = sum(1 for r in momentum_rows if r.get("status") == "skipped_open_gap")
    by_momentum_ride["open_gap_range_pct"] = list(eff_open_gap_range) if eff_open_gap_range is not None else None

    portfolio_curve = simulate_single_slot_portfolio(
        recs,
        trend_rows,
        eval_rows,
        risk_cfg=rcfg,
        short_horizon=short_h,
        momentum_ride_details=momentum_rows,
    )

    # 并行对比主轨短线 T+short_h 下「一次性满仓」与「两段式右侧建仓」的扣费真实表现
    staged_cmp_rows: List[Dict[str, Any]] = []
    single_by_rec_id: Dict[int, Dict[str, Any]] = {
        int(r["rec_id"]): r
        for r in eval_rows
        if int(r.get("horizon_days") or 0) == short_h and r.get("status") == "evaluated"
    }
    for rec in recs:
        rec_id = int(rec["id"])
        single_row = single_by_rec_id.get(rec_id)
        if single_row is None:
            continue
        sym = str(rec["symbol"])
        t0_date = str(rec["as_of_date"])
        bars = stock_groups.get(sym, [])
        prior_or_eq = [b for b in bars if b["dt"] <= t0_date]
        future_bars = [b for b in bars if b["dt"] > t0_date]
        t0_close = float(prior_or_eq[-1]["close"]) if prior_or_eq else float(rec["ref_close_price"])
        st_res = simulate_staged_right_side_trade(
            future_bars=future_bars,
            t0_close=t0_close,
            horizon_days=short_h,
            entry_mode=mode,
            risk_cfg=rcfg,
        )
        if st_res.get("status") == "evaluated":
            staged_cmp_rows.append(
                {
                    "rec_id": rec_id,
                    "symbol": sym,
                    "as_of_date": t0_date,
                    "single_net_pnl": float(single_row.get("net_pnl") or 0.0),
                    "single_ret_capital_pct": round(float(single_row.get("net_pnl") or 0.0) / max(rcfg.account_capital, 1.0) * 100.0, 3),
                    "single_fees": float(single_row.get("total_fees") or 0.0),
                    "single_is_win": bool(single_row.get("is_win")),
                    **st_res,
                }
            )

    if staged_cmp_rows:
        n_cmp = len(staged_cmp_rows)
        single_pnls = [r["single_net_pnl"] for r in staged_cmp_rows]
        staged_pnls = [float(r["net_pnl"]) for r in staged_cmp_rows]
        single_caps = [r["single_ret_capital_pct"] for r in staged_cmp_rows]
        staged_caps = [float(r["return_on_capital_pct"]) for r in staged_cmp_rows]
        addon_cnt = sum(1 for r in staged_cmp_rows if r.get("addon_triggered"))
        half_stop_cnt = sum(1 for r in staged_cmp_rows if str(r.get("exit_reason") or "").startswith("trial_half_stop"))
        extra_fees_total = round(sum(float(r["total_fees"]) - float(r["single_fees"]) for r in staged_cmp_rows), 2)
        staged_entry_comparison: Dict[str, Any] = {
            "horizon": f"T+{short_h}",
            "evaluated_count": n_cmp,
            "addon_triggered_count": addon_cnt,
            "addon_trigger_rate_pct": round(addon_cnt / n_cmp * 100.0, 2),
            "half_position_stop_saved_count": half_stop_cnt,
            "extra_fees_total_yuan": extra_fees_total,
            "single_shot": {
                "win_rate_pct": round(sum(1 for r in staged_cmp_rows if r["single_is_win"]) / n_cmp * 100.0, 2),
                "total_net_pnl": round(sum(single_pnls), 2),
                "avg_return_on_capital_pct": round(float(np.mean(single_caps)), 3),
                "worst_trade_pnl": round(min(single_pnls), 2),
                "worst_trade_pct_capital": round(min(single_caps), 3),
                "total_fees": round(sum(r["single_fees"] for r in staged_cmp_rows), 2),
            },
            "two_stage_right_side": {
                "win_rate_pct": round(sum(1 for r in staged_cmp_rows if r["is_win"]) / n_cmp * 100.0, 2),
                "total_net_pnl": round(sum(staged_pnls), 2),
                "avg_return_on_capital_pct": round(float(np.mean(staged_caps)), 3),
                "worst_trade_pnl": round(min(staged_pnls), 2),
                "worst_trade_pct_capital": round(min(staged_caps), 3),
                "total_fees": round(sum(float(r["total_fees"]) for r in staged_cmp_rows), 2),
            },
        }
    else:
        staged_entry_comparison = {
            "horizon": f"T+{short_h}",
            "evaluated_count": 0,
            "addon_triggered_count": 0,
            "addon_trigger_rate_pct": 0.0,
            "half_position_stop_saved_count": 0,
            "extra_fees_total_yuan": 0.0,
            "single_shot": None,
            "two_stage_right_side": None,
        }

    return {
        "entry_mode": mode,
        "horizons": horizon_list,
        "benchmark_symbol": cfg.benchmark_symbol or DEFAULT_BENCHMARK_SYMBOL,
        "benchmark_sync": bench_sync_info,
        "small_cap_risk": rcfg.model_dump(),
        "recommendation_count": len(recs),
        "by_horizon": by_horizon,
        "by_trend_ride": by_trend_ride,
        "by_momentum_ride": by_momentum_ride,
        "by_ump_status": by_ump_status,
        "by_final_rating": by_final_rating,
        "by_prompt_hash": by_prompt_hash,
        "by_strategy_track": by_strategy_track,
        "portfolio_curve": portfolio_curve,
        "staged_entry_comparison": staged_entry_comparison,
        "details": eval_rows,
        "trend_ride_details": trend_rows,
        "momentum_ride_details": momentum_rows,
    }


def run_historical_replay(
    as_of_date: str,
    settings: AppSettings | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    repository: RecommendationRepository | None = None,
    llm_client: BaseLLMClient | None = None,
    news_aggregator: NewsAggregator | None = None,
    umpire: UMPRiskUmpire | None = None,
    funnel_config: FunnelConfig | None = None,
    ai_top_n: int = 5,
    mock_llm: bool = True,
    offline: bool = True,
    entry_mode: str = "next_open",
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> Dict[str, Any]:
    """
    防未来函数历史回放闭环：
    1. 严格以 as_of_date 截断 Phase 2 本地行情（历史概念/资金流无缓存则安全降级），运行激进漏斗；
    2. 严格以 as_of_date 截断新闻，运行 AI 研判 + UMP 短线陷阱裁决并写入 SQLite；
    3. 按短线 T+1 / T+2 / T+3 / T+5 核算 2 万元小资金扣费后净收益与硬止损模拟结果。
    """
    from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline

    cfg = settings or get_settings()
    fcfg = funnel_config or FunnelConfig(
        final_top_n=max(10, int(ai_top_n)),
        export_charts_top_n=0,
        offline=offline,
        as_of_date=as_of_date,
    )
    fcfg.as_of_date = as_of_date

    funnel_report = run_screening_funnel(
        settings=cfg,
        parquet_store=parquet_store,
        config=fcfg,
    )
    ai_report = run_ai_decision_pipeline(
        candidates=funnel_report.get("candidates") or [],
        settings=cfg,
        config=AIPipelineConfig(
            ai_top_n=ai_top_n,
            mock_llm=mock_llm,
            offline=offline,
            as_of_date=as_of_date,
            save_to_db=True,
        ),
        llm_client=llm_client,
        news_aggregator=news_aggregator,
        umpire=umpire,
        repository=repository,
        parquet_store=parquet_store,
    )
    eval_report = evaluate_recommendations(
        repository=repository,
        parquet_store=parquet_store,
        benchmark_store=benchmark_store,
        settings=cfg,
        horizons=horizons,
        entry_mode=entry_mode,
        include_mock=True,
        as_of_date=as_of_date,
        sync_benchmark=True,
        offline=offline,
        save_evals=True,
    )
    return {
        "as_of_date": as_of_date,
        "concept_fallback": funnel_report.get("concept_fallback"),
        "money_flow_fallback": funnel_report.get("money_flow_fallback"),
        "funnel_stats": funnel_report.get("funnel_stats"),
        "ai_summary": {
            "evaluated_count": ai_report.get("evaluated_count"),
            "ump_summary": ai_report.get("ump_summary"),
            "final_rating_summary": ai_report.get("final_rating_summary"),
            "saved_db_count": ai_report.get("saved_db_count"),
        },
        "backtest": eval_report,
    }


def main() -> None:
    """Phase 3 沪深 300 基准同步与 2 万元短线扣费硬止损回测 CLI 入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="同步沪深 300 基准日线并按短线 T+1/2/3/5 核算 2 万元扣费后净收益与硬止损模拟结果"
    )
    parser.add_argument(
        "--entry-mode",
        type=str,
        default="",
        choices=["", "next_open", "as_of_close"],
        help="成交口径（默认 next_open 即次日开盘入场）",
    )
    parser.add_argument("--as-of-date", type=str, default="", help="仅核算指定评估日推荐")
    parser.add_argument("--prompt-hash", type=str, default="", help="仅核算指定 Prompt 模板哈希的推荐")
    parser.add_argument("--exclude-mock", action="store_true", help="排除 --mock-llm 演练记录")
    parser.add_argument("--offline", action="store_true", help="离线模式（仅使用本地已缓存基准日线）")
    parser.add_argument(
        "--replay-date",
        type=str,
        default="",
        help="可选：执行防未来函数历史回放闭环（对该历史日期截断选股 + Mock AI + 入库 + 短线扣费回测）",
    )
    parser.add_argument("--ai-top", type=int, default=5, help="历史回放模式下的 AI Top 标的数")
    parser.add_argument("--out-json", type=str, default="", help="可选：保存完整回测报告 JSON 路径")
    args = parser.parse_args()

    settings = get_settings()
    entry_mode = args.entry_mode.strip() or settings.backtest_entry_mode

    if args.replay_date.strip():
        replay_res = run_historical_replay(
            as_of_date=args.replay_date.strip(),
            settings=settings,
            ai_top_n=args.ai_top,
            mock_llm=True,
            offline=args.offline,
            entry_mode=entry_mode,
        )
        if args.out_json.strip():
            Path(args.out_json.strip()).write_text(
                json.dumps(replay_res, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        compact = {
            "mode": "historical_replay",
            "as_of_date": replay_res["as_of_date"],
            "concept_fallback": replay_res["concept_fallback"],
            "money_flow_fallback": replay_res["money_flow_fallback"],
            "funnel_stats": replay_res["funnel_stats"],
            "ai_summary": replay_res["ai_summary"],
            "benchmark_sync": replay_res["backtest"]["benchmark_sync"],
            "entry_mode": replay_res["backtest"]["entry_mode"],
            "horizons": replay_res["backtest"]["horizons"],
            "by_horizon": replay_res["backtest"]["by_horizon"],
            "by_ump_status": replay_res["backtest"]["by_ump_status"],
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
        return

    report = evaluate_recommendations(
        settings=settings,
        entry_mode=entry_mode,
        include_mock=not args.exclude_mock,
        as_of_date=args.as_of_date.strip() or None,
        prompt_hash=args.prompt_hash.strip() or None,
        sync_benchmark=True,
        offline=args.offline,
        save_evals=True,
    )
    if args.out_json.strip():
        Path(args.out_json.strip()).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    compact = {
        "entry_mode": report["entry_mode"],
        "horizons": report["horizons"],
        "benchmark_symbol": report["benchmark_symbol"],
        "benchmark_sync": report["benchmark_sync"],
        "recommendation_count": report["recommendation_count"],
        "by_horizon": report["by_horizon"],
        "by_ump_status": report["by_ump_status"],
        "by_final_rating": report["by_final_rating"],
        "prompt_hash_groups": {k[:12]: v for k, v in report["by_prompt_hash"].items()},
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
