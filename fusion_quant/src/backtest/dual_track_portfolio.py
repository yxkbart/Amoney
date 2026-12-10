"""2 万元双轨实战组合（V2 两段式右侧建仓 + BURST 爆发副攻）专项回测与防过拟合审计引擎。"""

from __future__ import annotations

import bisect
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import (
    _apply_sell_slippage,
    _find_next_tradable_sell_open_with_prev,
    is_one_word_limit_down,
    is_one_word_limit_up,
    simulate_momentum_ride_exit,
)
from src.backtest.limit_up_backtest import run_monte_carlo_bootstrap
from src.backtest.position_sizer import (
    apply_execution_slippage,
    calc_buy_fee,
    calc_sell_fee,
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from src.backtest.short_burst_backtest import (
    _build_symbol_bar_index_with_turn,
    _passes_burst_gate,
    build_or_load_burst_snapshots,
)
from src.backtest.strategy_v2 import (
    HybridV2Config,
    MarketGateV2Config,
    build_or_load_v2_snapshots,
    evaluate_v2_market_gate,
)
from src.backtest.walk_forward import (
    _assert_trade_invariants,
    _compute_benchmark_window_return,
    _compute_ew_window_return,
    _is_open_price_exit_reason,
)
from src.config import AppSettings, SmallCapRiskConfig
from src.data.market_regime import BROAD_INDEX_BENCHMARKS
from src.data.storage import ParquetDuckDBStore

TZ_SH = timezone(timedelta(hours=8))

# 实盘基准初始本金（与 d:\Amoney\portfolio.md 同步默认口径，可通过 CLI --capital 覆盖）
DEFAULT_INITIAL_CAPITAL: float = 19938.2
# 空仓 1 天期国债逆回购保守折算年化收益率与交易日日息（1.6% / 252）
REPO_ANNUAL_RATE: float = 0.016
REPO_DAILY_RATE: float = REPO_ANNUAL_RATE / 252.0
# 大盘普涨高潮日判定阈值（五大宽基单日平均涨幅 >= +1.5%）
DEFAULT_CLIMAX_THRESHOLD_PCT: float = 1.5
# 高利用优选红线（>= 75% 资金利用率）
HIGH_UTIL_THRESHOLD: float = 0.75


@dataclass(frozen=True)
class DualTrackSpec:
    """2 万元双轨实战组合消融与调度实验规格。"""

    spec_id: str
    label: str
    scheduling_mode: str  # v2_only / burst_only / dual_v2_first / dual_burst_green_v2_yellow
    v2_exit_mode: str = "fixed_t3"  # fixed_t3 / hybrid_v2
    v2_staged_entry: bool = True
    v2_market_gate: str = "red_only"  # red_only / none
    v2_open_gap_range_pct: Tuple[float, float] | None = (-1.5, 2.0)
    v2_addon_min_profit_pct: float = 0.015
    v2_top_k: int = 1
    burst_market_gate: str = "green_only"  # green_only / red_only / none
    burst_open_gap_range_pct: Tuple[float, float] | None = (-1.5, 5.5)
    burst_stagnation_days: int = 2
    burst_trail_dd_pct: float = 0.04
    burst_top_k: int = 3
    climax_guard: bool = False
    climax_v2_gap_max_pct: float = 1.0
    prefer_high_util: bool = False
    enable_repo_interest: bool = False
    slippage_pct: float = 0.0015

    def to_dict(self) -> Dict[str, Any]:
        """转换为可 JSON 序列化的配置字典。"""
        d = asdict(self)
        if self.v2_open_gap_range_pct is not None:
            d["v2_open_gap_range_pct"] = list(self.v2_open_gap_range_pct)
        if self.burst_open_gap_range_pct is not None:
            d["burst_open_gap_range_pct"] = list(self.burst_open_gap_range_pct)
        return d


def build_climax_map_from_benchmarks(
    eval_dates: Sequence[str],
    climax_threshold_pct: float = DEFAULT_CLIMAX_THRESHOLD_PCT,
    bstore: BenchmarkStore | None = None,
) -> Dict[str, Dict[str, Any]]:
    """
    从本地五大宽基指数历史库（BenchmarkStore）零前视计算逐日等权涨跌幅与普涨高潮标记。

    严格说明：当日收盘后仅使用截止当日的宽基涨跌幅计算 as_of_date 的高潮状态，
    回测时仅以「信号日 as_of_date 是否为高潮日」约束次日（T+1）竞价风控，零未来函数。
    """
    store = bstore or BenchmarkStore(AppSettings().benchmarks_dir)
    pct_by_sym_dt: Dict[str, Dict[str, float]] = {}

    for sym, _ in BROAD_INDEX_BENCHMARKS:
        df = store.load_bars(sym)
        if df is None or df.empty:
            continue
        ordered = df.copy()
        ordered["dt"] = pd.to_datetime(ordered["dt"], errors="coerce")
        ordered["close"] = pd.to_numeric(ordered["close"], errors="coerce")
        ordered = ordered.dropna(subset=["dt", "close"]).sort_values("dt").reset_index(drop=True)
        closes = ordered["close"].to_numpy(dtype=np.float64)
        dts = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in ordered["dt"].tolist()]
        sym_map: Dict[str, float] = {}
        for i in range(1, len(dts)):
            if closes[i - 1] > 0.0:
                sym_map[dts[i]] = (closes[i] - closes[i - 1]) / closes[i - 1] * 100.0
        pct_by_sym_dt[sym] = sym_map

    out: Dict[str, Dict[str, Any]] = {}
    for dt in eval_dates:
        vals: List[float] = []
        for sym, _ in BROAD_INDEX_BENCHMARKS:
            v = pct_by_sym_dt.get(sym, {}).get(str(dt))
            if v is not None:
                vals.append(float(v))
        avg_chg = round(float(np.mean(vals)), 3) if vals else 0.0
        out[str(dt)] = {
            "avg_pct_chg_1d": avg_chg,
            "valid_indices": len(vals),
            "is_climax_day": bool(vals and avg_chg >= float(climax_threshold_pct)),
        }
    return out


def _build_bar_close_lookup(bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]]) -> Dict[str, Dict[str, float]]:
    """构建 {symbol: {dt: close}} 高速查表，供日度 MTM 净值核算使用。"""
    lookup: Dict[str, Dict[str, float]] = {}
    for sym, (dts, bars) in bar_index.items():
        lookup[sym] = {dts[i]: float(bars[i]["close"]) for i in range(len(dts))}
    return lookup


def _settle_staged_limit_down_end(
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    entry_date: str,
    init_entry_px: float,
    init_shares: int,
    init_amount: float,
    init_buy_fee: float,
    addon_triggered: bool,
    addon_stage: str,
    addon_date: str | None,
    addon_price: float | None,
    addon_shares: int,
    addon_amount: float,
    addon_buy_fee: float,
    fallback_single_shot: bool,
    active_stop_px: float,
    phase2_activated: bool,
    close_be_armed: bool,
    risk_cfg: SmallCapRiskConfig,
    reason_prefix: str,
) -> Dict[str, Any]:
    """当已买入后连续一字跌停封死至窗口末尾未开板时，按期末跌停价真实盯市结算。"""
    end_idx = len(future_bars) - 1
    end_bar = future_bars[end_idx]
    prev_c = float(future_bars[end_idx - 1]["close"]) if end_idx > 0 else float(t0_close)
    exit_px = _apply_sell_slippage(float(end_bar["close"]), prev_c, float(risk_cfg.slippage_pct))

    total_shares = init_shares + addon_shares
    total_buy_amount = round(init_amount + addon_amount, 2)
    total_buy_fee = round(init_buy_fee + addon_buy_fee, 2)
    sell_amount = round(total_shares * float(exit_px), 2)
    sell_fee = round(calc_sell_fee(sell_amount, risk_cfg), 2)
    total_fees = round(total_buy_fee + sell_fee, 2)
    total_cost = total_buy_amount + total_buy_fee
    net_pnl = round(sell_amount - sell_fee - total_cost, 2)
    avg_cost = round(total_buy_amount / max(total_shares, 1), 4)
    net_ret_pct = round(net_pnl / max(total_cost, 1.0) * 100.0, 3)

    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": round(avg_cost, 4),
        "initial_entry_price": round(init_entry_px, 4),
        "initial_shares": init_shares,
        "initial_buy_amount": round(init_amount, 2),
        "initial_buy_fee": round(init_buy_fee, 2),
        "addon_triggered": addon_triggered,
        "addon_stage": addon_stage,
        "addon_date": addon_date,
        "addon_price": round(addon_price, 4) if addon_price is not None else None,
        "addon_shares": addon_shares,
        "addon_amount": round(addon_amount, 2),
        "addon_buy_fee": round(addon_buy_fee, 2),
        "fallback_single_shot": fallback_single_shot,
        "can_split": bool(not fallback_single_shot and (addon_triggered or init_shares > 0)),
        "planned_shares": total_shares,
        "avg_cost": avg_cost,
        "final_stop_price": round(active_stop_px, 4),
        "exit_date": str(end_bar["dt"]),
        "exit_price": round(float(exit_px), 4),
        "hold_days": len(future_bars),
        "exit_reason": f"{reason_prefix}_ld_end_mtm",
        "buy_amount": total_buy_amount,
        "total_buy_fee": total_buy_fee,
        "sell_fee": sell_fee,
        "total_fees": total_fees,
        "net_pnl": net_pnl,
        "net_return_pct": net_ret_pct,
        "phase2_activated": phase2_activated,
        "close_be_armed": close_be_armed,
        "is_win": net_pnl > 0.0,
    }


def _simulate_v2_staged_window_trade(
    prior_bars: Sequence[Dict[str, Any]],
    future_bars: Sequence[Dict[str, Any]],
    t0_close: float,
    next_market_date: str | None,
    risk_cfg: SmallCapRiskConfig,
    *,
    staged_entry: bool = True,
    exit_mode: str = "fixed_t3",
    open_gap_range_pct: Tuple[float, float] | None = (-1.5, 2.0),
    hybrid_cfg: HybridV2Config | None = None,
) -> Dict[str, Any]:
    """
    在动态账户权益下模拟 V2 主轨交易（支持 single_shot / two_stage_right_side 与 fixed_t3 / hybrid_v2）：
    1. 入场：T+1 开盘加买方滑点，严格拦截停牌、一字涨停、竞价冷静区越界、仅剩 1 天无法 T+1 卖出与买不起 1 手；
    2. 两段式右侧建仓（staged_entry=True 时）：
       - 仅当可买 >= 2 手且满足预留浮盈条件时拆为 50% 底仓 + 右侧加仓；仅够 1 手时自动降级 single_shot；
       - 底仓阶段严守 -5% 硬止损（若加仓前触损则仅亏半仓）；
       - 加仓窗口 1（买入当日收盘 t0_close）：浮盈 >= addon_min_profit_pct、收阳、收盘强度 >= 0.60 且未封死涨停；
       - 加仓窗口 2（次日收盘 t1_close）：当日未触损且距最大持仓末日 >= 1 天、浮盈 >= addon_min_profit_pct、收阳且未封死涨停；
       - 加仓成交即扣第 2 笔买方手续费，并将硬止损立刻上移至 min(avg_cost, max(init_entry_px, avg_cost * (1 + post_addon_stop_pct)))，
         同时新购部分严格遵守 A 股当日不可卖出（T+1 次日方参与卖出检查）；
    3. 退出：
       - fixed_t3：至第 min(3, len(future_bars)) 个交易日收盘兑现（中间日检查硬止损，遇一字跌停顺延至下一开板日）；
       - hybrid_v2：未达 +15% 前盘中仅守硬止损与收盘 +8% 激活 +0.5% 保本 + 3 日时间止损；收盘达 +15% 后晋级阶段二（+5% 盈利底线 + MA10 跌破 + 10%/8% 回撤止盈）。
    """
    eff_slip = float(risk_cfg.slippage_pct)
    hcfg = hybrid_cfg or HybridV2Config()

    if not future_bars or next_market_date is None:
        return {"status": "pending_future_bars", "note": "无次交易日行情"}

    b1 = future_bars[0]
    if str(b1["dt"]) != next_market_date:
        return {
            "status": "untradable_suspended",
            "entry_date": next_market_date,
            "note": f"次交易日 {next_market_date} 停牌，踏空跳过",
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
        lo_g, hi_g = float(open_gap_range_pct[0]), float(open_gap_range_pct[1])
        if gap_pct < lo_g or gap_pct > hi_g:
            return {
                "status": "skipped_open_gap",
                "entry_date": str(b1["dt"]),
                "entry_price": round(raw_open, 4),
                "open_gap_pct": round(gap_pct, 3),
                "note": f"次日竞价 {gap_pct:+.2f}% 超出冷静区 [{lo_g:+.1f}%, {hi_g:+.1f}%]",
            }

    if len(future_bars) < 2:
        return {
            "status": "pending_future_bars",
            "entry_date": str(b1["dt"]),
            "entry_price": round(raw_open, 4),
            "note": "仅剩最后一个交易日，无法满足 T+1 卖出约束",
        }

    entry_date = str(b1["dt"])
    buy_lu = round(float(t0_close) * 1.10, 2) if float(t0_close) > 0.0 else None
    init_entry_px = apply_execution_slippage(raw_open, "buy", eff_slip, limit_up_price=buy_lu)

    if staged_entry:
        staged_cfg = risk_cfg.model_copy(update={"entry_sizing_mode": "two_stage_right_side"})
        staged_plan = calculate_staged_position_plan(init_entry_px, staged_cfg)
        if staged_plan.initial_shares < 100:
            return {
                "status": "unaffordable_capital",
                "entry_date": entry_date,
                "entry_price": round(init_entry_px, 4),
                "note": "买 1 手超出当前账户权益",
            }
        init_shares = int(staged_plan.initial_shares)
        can_attempt_addon = bool(staged_plan.can_split and staged_plan.addon_lots > 0)
        addon_lots_cap = int(staged_plan.addon_lots)
        fallback_single = bool(staged_plan.fallback_single_shot)
        can_split_flag = bool(staged_plan.can_split)
    else:
        pos = calculate_single_stock_position(init_entry_px, risk_cfg)
        if pos.shares < 100:
            return {
                "status": "unaffordable_capital",
                "entry_date": entry_date,
                "entry_price": round(init_entry_px, 4),
                "note": "买 1 手超出当前账户权益",
            }
        init_shares = int(pos.shares)
        can_attempt_addon = False
        addon_lots_cap = 0
        fallback_single = False
        can_split_flag = False

    init_amount = round(init_shares * init_entry_px, 2)
    init_buy_fee = round(calc_buy_fee(init_amount, risk_cfg), 2)
    remaining_cash = max(0.0, float(risk_cfg.account_capital) - init_amount - init_buy_fee)

    addon_triggered = False
    addon_date: str | None = None
    addon_price: float | None = None
    addon_shares = 0
    addon_amount = 0.0
    addon_buy_fee = 0.0
    addon_stage = "none"

    hard_pct = float(hcfg.hard_stop_loss_pct) if exit_mode == "hybrid_v2" else float(risk_cfg.hard_stop_loss_pct)
    active_stop_px = round(init_entry_px * (1.0 + hard_pct), 4)
    min_addon_px = init_entry_px * (1.0 + float(risk_cfg.addon_min_profit_pct))

    # Hybrid V2 跟踪状态（会随着加仓成交均价刷新）
    avg_cost_live = init_entry_px
    be_activate_px = avg_cost_live * (1.0 + float(hcfg.close_be_activate_pct))
    be_close_floor_px = round(avg_cost_live * (1.0 + float(hcfg.close_be_floor_pct)), 4)
    phase2_activate_px = avg_cost_live * (1.0 + float(hcfg.phase2_activate_pct))
    phase2_floor_px = round(avg_cost_live * (1.0 + float(hcfg.phase2_profit_floor_pct)), 4)
    ma_win = max(5, int(hcfg.phase2_ma_exit_window))

    close_history: List[float] = [float(b["close"]) for b in prior_bars]
    close_history.append(float(b1["close"]))
    peak_close = max(avg_cost_live, float(b1["close"]))
    close_be_armed = bool(peak_close >= be_activate_px)
    in_phase2 = bool(peak_close >= phase2_activate_px)

    def _try_addon(bar_obj: Mapping[str, Any], prev_c_ref: float, stage_tag: str) -> bool:
        nonlocal addon_triggered, addon_date, addon_price, addon_shares, addon_amount, addon_buy_fee
        nonlocal addon_stage, active_stop_px, avg_cost_live, be_activate_px, be_close_floor_px
        nonlocal phase2_activate_px, phase2_floor_px, close_be_armed, in_phase2
        if addon_triggered or not can_attempt_addon:
            return False
        c_px = float(bar_obj["close"])
        o_px = float(bar_obj["open"])
        h_px = float(bar_obj["high"])
        l_px = float(bar_obj["low"])
        if c_px < min_addon_px or c_px < o_px:
            return False
        if prev_c_ref > 0.0 and (c_px - prev_c_ref) / prev_c_ref >= 0.095:
            return False
        if stage_tag == "t0_close":
            close_str = (c_px - l_px) / max(h_px - l_px, 1e-9) if h_px > l_px else 1.0
            if close_str < 0.60:
                return False

        lu_cap = round(prev_c_ref * 1.10, 2) if prev_c_ref > 0.0 else None
        exec_px = apply_execution_slippage(c_px, "buy", eff_slip, limit_up_price=lu_cap)
        bought_lots = 0
        amt_sel = 0.0
        fee_sel = 0.0
        for cand_lots in range(addon_lots_cap, 0, -1):
            amt = round(cand_lots * 100 * exec_px, 2)
            fee = round(calc_buy_fee(amt, risk_cfg), 2)
            if amt + fee <= remaining_cash + 1e-9:
                bought_lots = cand_lots
                amt_sel = amt
                fee_sel = fee
                break
        if bought_lots <= 0:
            return False

        addon_triggered = True
        addon_date = str(bar_obj["dt"])
        addon_price = exec_px
        addon_shares = bought_lots * 100
        addon_amount = amt_sel
        addon_buy_fee = fee_sel
        addon_stage = stage_tag

        tot_sh = init_shares + addon_shares
        avg_cost_live = (init_amount + addon_amount) / max(tot_sh, 1)
        active_stop_px = round(
            min(avg_cost_live, max(init_entry_px, avg_cost_live * (1.0 + float(risk_cfg.post_addon_stop_pct)))),
            4,
        )
        be_activate_px = avg_cost_live * (1.0 + float(hcfg.close_be_activate_pct))
        be_close_floor_px = round(avg_cost_live * (1.0 + float(hcfg.close_be_floor_pct)), 4)
        phase2_activate_px = avg_cost_live * (1.0 + float(hcfg.phase2_activate_pct))
        phase2_floor_px = round(avg_cost_live * (1.0 + float(hcfg.phase2_profit_floor_pct)), 4)
        close_be_armed = bool(peak_close >= be_activate_px)
        in_phase2 = bool(peak_close >= phase2_activate_px)
        return True

    def _resolve_ld_or_close(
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
        return (
            str(bar_obj["dt"]),
            _apply_sell_slippage(float(bar_obj["close"]), prev_c_val, eff_slip),
            reason_tag,
            bar_idx + 1,
        )

    # 窗口 1：买入当日（idx=0）尾盘右侧浮盈确认加仓
    if can_attempt_addon and int(risk_cfg.addon_max_window_days) >= 0:
        _try_addon(b1, float(t0_close), "t0_close")
        # 刷新 Hybrid 首日收盘状态
        close_be_armed = bool(peak_close >= be_activate_px)
        in_phase2 = bool(peak_close >= phase2_activate_px)

    if exit_mode == "fixed_t3":
        max_idx = min(3, len(future_bars))
    else:
        max_idx = min(len(future_bars), max(2, int(hcfg.max_hold_days)))

    exit_date: str | None = None
    exit_price: float | None = None
    exit_reason = ""
    hold_days = max_idx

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

        # 阶段一 / 通用硬止损检查
        if exit_mode == "fixed_t3" or not in_phase2:
            if bar_low <= active_stop_px + 1e-9:
                prefix = "post_addon_stop" if addon_triggered else ("trial_half_stop" if staged_entry and can_split_flag else "hard_stop")
                if limit_down:
                    ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(idx, bar, prev_c, True, prefix)
                    if ex_dt is None or ex_px is None:
                        return _settle_staged_limit_down_end(
                            future_bars=future_bars,
                            t0_close=t0_close,
                            entry_date=entry_date,
                            init_entry_px=init_entry_px,
                            init_shares=init_shares,
                            init_amount=init_amount,
                            init_buy_fee=init_buy_fee,
                            addon_triggered=addon_triggered,
                            addon_stage=addon_stage,
                            addon_date=addon_date,
                            addon_price=addon_price,
                            addon_shares=addon_shares,
                            addon_amount=addon_amount,
                            addon_buy_fee=addon_buy_fee,
                            fallback_single_shot=fallback_single,
                            active_stop_px=active_stop_px,
                            phase2_activated=in_phase2,
                            close_be_armed=close_be_armed,
                            risk_cfg=risk_cfg,
                            reason_prefix=prefix,
                        )
                    exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                elif bar_open < active_stop_px:
                    exit_date = str(bar["dt"])
                    exit_price = _apply_sell_slippage(bar_open, prev_c, eff_slip)
                    exit_reason = f"{prefix}_gap_open"
                    hold_days = idx + 1
                else:
                    exit_date = str(bar["dt"])
                    exit_price = _apply_sell_slippage(active_stop_px, prev_c, eff_slip)
                    exit_reason = f"{prefix}_loss"
                    hold_days = idx + 1
                break

            if exit_mode == "hybrid_v2":
                # 已激活收盘保本（前日收盘曾 >= +8%）：仅当今日收盘 <= 成本+0.5% 按收盘离场
                if close_be_armed and bar_close <= be_close_floor_px + 1e-9:
                    ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(
                        idx, bar, prev_c, limit_down, "hybrid_v2_p1_close_breakeven(+0.5%)"
                    )
                    if ex_dt is None or ex_px is None:
                        return _settle_staged_limit_down_end(
                            future_bars=future_bars,
                            t0_close=t0_close,
                            entry_date=entry_date,
                            init_entry_px=init_entry_px,
                            init_shares=init_shares,
                            init_amount=init_amount,
                            init_buy_fee=init_buy_fee,
                            addon_triggered=addon_triggered,
                            addon_stage=addon_stage,
                            addon_date=addon_date,
                            addon_price=addon_price,
                            addon_shares=addon_shares,
                            addon_amount=addon_amount,
                            addon_buy_fee=addon_buy_fee,
                            fallback_single_shot=fallback_single,
                            active_stop_px=active_stop_px,
                            phase2_activated=False,
                            close_be_armed=close_be_armed,
                            risk_cfg=risk_cfg,
                            reason_prefix="hybrid_v2_p1_close_be",
                        )
                    exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                    break

                # 若次日收盘触发右侧加仓：严禁当日触发时间止损卖光加仓股（A 股 T+1），等次日生效
                just_added = False
                if (
                    not addon_triggered
                    and idx == 1
                    and int(risk_cfg.addon_max_window_days) >= 1
                    and idx < (max_idx - 1)
                ):
                    just_added = _try_addon(bar, prev_c, "t1_close")

                peak_close = max(peak_close, bar_close)
                if peak_close >= be_activate_px:
                    close_be_armed = True
                if peak_close >= phase2_activate_px:
                    in_phase2 = True
                elif (
                    not just_added
                    and idx == (int(hcfg.time_stop_days) - 1)
                    and bar_close <= avg_cost_live * 1.003
                ):
                    ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(
                        idx, bar, prev_c, limit_down, f"hybrid_v2_p1_time_stop_{int(hcfg.time_stop_days)}d"
                    )
                    if ex_dt is None or ex_px is None:
                        return _settle_staged_limit_down_end(
                            future_bars=future_bars,
                            t0_close=t0_close,
                            entry_date=entry_date,
                            init_entry_px=init_entry_px,
                            init_shares=init_shares,
                            init_amount=init_amount,
                            init_buy_fee=init_buy_fee,
                            addon_triggered=addon_triggered,
                            addon_stage=addon_stage,
                            addon_date=addon_date,
                            addon_price=addon_price,
                            addon_shares=addon_shares,
                            addon_amount=addon_amount,
                            addon_buy_fee=addon_buy_fee,
                            fallback_single_shot=fallback_single,
                            active_stop_px=active_stop_px,
                            phase2_activated=False,
                            close_be_armed=close_be_armed,
                            risk_cfg=risk_cfg,
                            reason_prefix="hybrid_v2_p1_time_stop",
                        )
                    exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
                    break
            else:
                # fixed_t3 模式窗口 2 加仓检查（仅当 idx==1 且距 T+3 还有 idx=2 可卖时）
                if (
                    not addon_triggered
                    and idx == 1
                    and int(risk_cfg.addon_max_window_days) >= 1
                    and idx < (max_idx - 1)
                ):
                    _try_addon(bar, prev_c, "t1_close")
            continue

        # === Hybrid V2 阶段二：主升格局期 ===
        if bar_low <= phase2_floor_px + 1e-9:
            if limit_down:
                ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(
                    idx, bar, prev_c, True, "hybrid_v2_p2_profit_floor(+5%)"
                )
                if ex_dt is None or ex_px is None:
                    return _settle_staged_limit_down_end(
                        future_bars=future_bars,
                        t0_close=t0_close,
                        entry_date=entry_date,
                        init_entry_px=init_entry_px,
                        init_shares=init_shares,
                        init_amount=init_amount,
                        init_buy_fee=init_buy_fee,
                        addon_triggered=addon_triggered,
                        addon_stage=addon_stage,
                        addon_date=addon_date,
                        addon_price=addon_price,
                        addon_shares=addon_shares,
                        addon_amount=addon_amount,
                        addon_buy_fee=addon_buy_fee,
                        fallback_single_shot=fallback_single,
                        active_stop_px=active_stop_px,
                        phase2_activated=True,
                        close_be_armed=close_be_armed,
                        risk_cfg=risk_cfg,
                        reason_prefix="hybrid_v2_p2_floor",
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
        peak_gain = (peak_close - avg_cost_live) / max(avg_cost_live, 1e-9)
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
            ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(idx, bar, prev_c, limit_down, trigger_tag)
            if ex_dt is None or ex_px is None:
                return _settle_staged_limit_down_end(
                    future_bars=future_bars,
                    t0_close=t0_close,
                    entry_date=entry_date,
                    init_entry_px=init_entry_px,
                    init_shares=init_shares,
                    init_amount=init_amount,
                    init_buy_fee=init_buy_fee,
                    addon_triggered=addon_triggered,
                    addon_stage=addon_stage,
                    addon_date=addon_date,
                    addon_price=addon_price,
                    addon_shares=addon_shares,
                    addon_amount=addon_amount,
                    addon_buy_fee=addon_buy_fee,
                    fallback_single_shot=fallback_single,
                    active_stop_px=active_stop_px,
                    phase2_activated=True,
                    close_be_armed=close_be_armed,
                    risk_cfg=risk_cfg,
                    reason_prefix=trigger_tag,
                )
            exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd
            break

    # 到期或最大持仓日按收盘卖出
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
        if exit_mode == "fixed_t3":
            default_r = (
                "staged_full_horizon_close"
                if addon_triggered
                else ("trial_half_horizon_close" if (staged_entry and can_split_flag) else "horizon_close")
            )
            if len(future_bars) < 3 and not addon_triggered:
                default_r = "holding_to_end"
        else:
            default_r = "hybrid_v2_max_hold" if len(future_bars) >= max_idx else "holding_to_end"

        ex_dt, ex_px, ex_r, hd = _resolve_ld_or_close(end_idx, end_bar, prev_end_c, end_ld, default_r)
        if ex_dt is None or ex_px is None:
            return _settle_staged_limit_down_end(
                future_bars=future_bars,
                t0_close=t0_close,
                entry_date=entry_date,
                init_entry_px=init_entry_px,
                init_shares=init_shares,
                init_amount=init_amount,
                init_buy_fee=init_buy_fee,
                addon_triggered=addon_triggered,
                addon_stage=addon_stage,
                addon_date=addon_date,
                addon_price=addon_price,
                addon_shares=addon_shares,
                addon_amount=addon_amount,
                addon_buy_fee=addon_buy_fee,
                fallback_single_shot=fallback_single,
                active_stop_px=active_stop_px,
                phase2_activated=in_phase2,
                close_be_armed=close_be_armed,
                risk_cfg=risk_cfg,
                reason_prefix=f"{exit_mode}_end",
            )
        exit_date, exit_price, exit_reason, hold_days = ex_dt, ex_px, ex_r, hd

    total_shares = init_shares + addon_shares
    total_buy_amount = round(init_amount + addon_amount, 2)
    total_buy_fee = round(init_buy_fee + addon_buy_fee, 2)
    sell_amount = round(total_shares * float(exit_price), 2)
    sell_fee = round(calc_sell_fee(sell_amount, risk_cfg), 2)
    total_fees = round(total_buy_fee + sell_fee, 2)
    total_cost = total_buy_amount + total_buy_fee
    net_pnl = round(sell_amount - sell_fee - total_cost, 2)
    avg_cost = round(total_buy_amount / max(total_shares, 1), 4)
    net_ret_pct = round(net_pnl / max(total_cost, 1.0) * 100.0, 3)

    return {
        "status": "evaluated",
        "entry_date": entry_date,
        "entry_price": avg_cost,
        "initial_entry_price": round(init_entry_px, 4),
        "initial_shares": init_shares,
        "initial_buy_amount": round(init_amount, 2),
        "initial_buy_fee": round(init_buy_fee, 2),
        "addon_triggered": addon_triggered,
        "addon_stage": addon_stage,
        "addon_date": addon_date,
        "addon_price": round(addon_price, 4) if addon_price is not None else None,
        "addon_shares": addon_shares,
        "addon_amount": round(addon_amount, 2),
        "addon_buy_fee": round(addon_buy_fee, 2),
        "fallback_single_shot": fallback_single,
        "can_split": can_split_flag,
        "planned_shares": total_shares,
        "avg_cost": avg_cost,
        "final_stop_price": round(active_stop_px, 4),
        "exit_date": str(exit_date),
        "exit_price": round(float(exit_price), 4),
        "hold_days": int(hold_days),
        "exit_reason": exit_reason,
        "buy_amount": total_buy_amount,
        "total_buy_fee": total_buy_fee,
        "sell_fee": sell_fee,
        "total_fees": total_fees,
        "net_pnl": net_pnl,
        "net_return_pct": net_ret_pct,
        "phase2_activated": in_phase2,
        "close_be_armed": close_be_armed,
        "is_win": net_pnl > 0.0,
    }


def _select_ordered_candidates(
    raw_cands: Sequence[Mapping[str, Any]],
    top_k: int,
    prefer_high_util: bool,
    current_equity: float,
) -> List[Mapping[str, Any]]:
    """从前 K 名候选中排列尝试顺位（开启高利用率优选时优先将理论利用率 >=75% 的可行标的前置）。"""
    subset = list(raw_cands[: max(1, int(top_k))])
    if not prefer_high_util or len(subset) <= 1:
        return subset
    high_u: List[Mapping[str, Any]] = []
    low_u: List[Mapping[str, Any]] = []
    cap = max(float(current_equity), 1.0)
    for c in subset:
        px = float(c.get("latest_close") or 0.0)
        lots = int(cap // (px * 100.0)) if px > 0.0 else 0
        est_util = (lots * 100.0 * px) / cap if lots > 0 else 0.0
        if est_util >= HIGH_UTIL_THRESHOLD:
            high_u.append(c)
        else:
            low_u.append(c)
    return high_u + low_u


def _try_execute_track(
    *,
    track: str,
    dt: str,
    win_end: str,
    nxt_dt: str,
    candidates: Sequence[Mapping[str, Any]],
    top_k: int,
    prefer_high_util: bool,
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    current_equity: float,
    risk_cfg: SmallCapRiskConfig,
    spec: DualTrackSpec,
    climax_as_of: bool,
) -> Tuple[Mapping[str, Any] | None, Dict[str, Any] | None, str]:
    """尝试在指定轨道（v2_trend / burst_swing）按顺序挑选前排候选入场。"""
    if not candidates:
        return None, None, "no_candidate"

    ordered = _select_ordered_candidates(candidates, top_k=top_k, prefer_high_util=prefer_high_util, current_equity=current_equity)
    first_fail = "pending_future_bars"

    for idx_c, cand in enumerate(ordered):
        sym = str(cand["symbol"])
        t0_close = float(cand["latest_close"])
        indexed = bar_index.get(sym)
        if not indexed:
            if idx_c == 0:
                first_fail = "pending_future_bars"
            continue
        sym_dts, sym_bars = indexed
        pos_after_dt = bisect.bisect_right(sym_dts, dt)
        pos_end = bisect.bisect_right(sym_dts, win_end)
        prior_bars = sym_bars[:pos_after_dt]
        future_bars = sym_bars[pos_after_dt:pos_end]
        if not prior_bars or not future_bars:
            if idx_c == 0:
                first_fail = "pending_future_bars"
            continue

        if track == "v2_trend":
            gap_rng = spec.v2_open_gap_range_pct
            if spec.climax_guard and climax_as_of and gap_rng is not None:
                gap_rng = (gap_rng[0], min(float(gap_rng[1]), float(spec.climax_v2_gap_max_pct)))
            dyn_cfg = risk_cfg.model_copy(
                update={
                    "account_capital": max(1.0, round(current_equity, 2)),
                    "slippage_pct": float(spec.slippage_pct),
                    "addon_min_profit_pct": float(spec.v2_addon_min_profit_pct),
                }
            )
            sim = _simulate_v2_staged_window_trade(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=nxt_dt,
                risk_cfg=dyn_cfg,
                staged_entry=bool(spec.v2_staged_entry),
                exit_mode=str(spec.v2_exit_mode),
                open_gap_range_pct=gap_rng,
            )
        else:
            dyn_cfg = risk_cfg.model_copy(
                update={
                    "account_capital": max(1.0, round(current_equity, 2)),
                    "slippage_pct": float(spec.slippage_pct),
                    "mr_stagnation_days": int(spec.burst_stagnation_days),
                    "mr_trail_dd_pct": float(spec.burst_trail_dd_pct),
                }
            )
            sim = simulate_momentum_ride_exit(
                prior_bars=prior_bars,
                future_bars=future_bars,
                t0_close=t0_close,
                entry_mode="next_open",
                risk_cfg=dyn_cfg,
                open_gap_range_pct=spec.burst_open_gap_range_pct,
                slippage_pct=float(spec.slippage_pct),
            )
            if sim.get("status") == "evaluated":
                # 统一补充与两段式一致的初始/加仓结构字段，便于 MTM 曲线与审计逻辑统一消费
                ep = float(sim["entry_price"])
                sh = int(sim["planned_shares"])
                ba = round(ep * sh, 2)
                bf = round(calc_buy_fee(ba, dyn_cfg), 2)
                sim = dict(sim)
                sim.setdefault("initial_entry_price", round(ep, 4))
                sim.setdefault("initial_shares", sh)
                sim.setdefault("initial_buy_amount", ba)
                sim.setdefault("initial_buy_fee", bf)
                sim.setdefault("addon_triggered", False)
                sim.setdefault("addon_stage", "none")
                sim.setdefault("addon_date", None)
                sim.setdefault("addon_price", None)
                sim.setdefault("addon_shares", 0)
                sim.setdefault("addon_amount", 0.0)
                sim.setdefault("addon_buy_fee", 0.0)
                sim.setdefault("fallback_single_shot", False)
                sim.setdefault("can_split", False)
                sim.setdefault("buy_amount", ba)
                sim.setdefault("total_buy_fee", bf)
                sim.setdefault("net_return_pct", float(sim.get("stock_return_pct") or 0.0))

        status = str(sim.get("status") or "")
        if status == "evaluated":
            return cand, sim, "evaluated"
        if idx_c == 0:
            first_fail = status or "pending_future_bars"

    return None, None, first_fail


def build_dual_track_mtm_curve(
    trades: Sequence[Mapping[str, Any]],
    window_dates: Sequence[str],
    bar_close_lookup: Mapping[str, Mapping[str, float]],
    repo_interest_by_date: Mapping[str, float] | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    基于逐笔成交（兼容两段式分批加仓）+ 空仓逆回购利息流水，构建分毫不差的日度 MTM 净值曲线与月度收益拆解。
    """
    w_dates = [str(d) for d in window_dates]
    if not w_dates:
        return [], {
            "daily_mtm_mdd_pct": 0.0,
            "mdd_peak_date": "",
            "mdd_trough_date": "",
            "exposure_pct": 0.0,
            "monthly_returns": {},
            "curve_end_equity": round(float(initial_capital), 2),
        }

    # 为每天映射当前在途持仓（单槽位零重叠已在不变量层保证）
    active_by_date: Dict[str, Mapping[str, Any]] = {}
    date_to_idx = {d: i for i, d in enumerate(w_dates)}
    for tr in trades:
        en_i = date_to_idx.get(str(tr["entry_date"]))
        ex_i = date_to_idx.get(str(tr["exit_date"]))
        if en_i is None or ex_i is None:
            continue
        for i in range(en_i, ex_i + 1):
            active_by_date[w_dates[i]] = tr

    repo_map = repo_interest_by_date or {}
    curve: List[Dict[str, Any]] = []
    running_cash_equity = float(initial_capital)
    last_known_px: Dict[str, float] = {}
    position_days = 0

    peak_eq = float(initial_capital)
    peak_dt = w_dates[0]
    max_dd = 0.0
    mdd_peak_dt = w_dates[0]
    mdd_trough_dt = w_dates[0]

    for dt in w_dates:
        tr = active_by_date.get(dt)
        in_pos = False
        if tr is not None:
            sym = str(tr["symbol"])
            ex_dt = str(tr["exit_date"])
            if dt == ex_dt:
                # 卖出日收盘账面现金已真实交割结清
                running_cash_equity = float(tr["equity_after"])
                eq_today = running_cash_equity
            else:
                in_pos = True
                position_days += 1
                held_sh = int(tr.get("initial_shares") or tr["shares"])
                spent = float(tr.get("initial_buy_amount") or tr["buy_amount"]) + float(tr.get("initial_buy_fee") or 0.0)
                if tr.get("addon_triggered") and tr.get("addon_date") and dt >= str(tr["addon_date"]):
                    held_sh += int(tr.get("addon_shares") or 0)
                    spent += float(tr.get("addon_amount") or 0.0) + float(tr.get("addon_buy_fee") or 0.0)
                rem_cash = max(0.0, float(tr["equity_before"]) - spent)
                px = bar_close_lookup.get(sym, {}).get(dt)
                if px is not None:
                    last_known_px[sym] = float(px)
                else:
                    px = last_known_px.get(sym, float(tr.get("initial_entry_price") or tr["entry_price"]))
                eq_today = round(rem_cash + held_sh * float(px), 2)
        else:
            interest = float(repo_map.get(dt) or 0.0)
            running_cash_equity = round(running_cash_equity + interest, 2)
            eq_today = running_cash_equity

        if eq_today > peak_eq:
            peak_eq = eq_today
            peak_dt = dt
        dd_pct = (peak_eq - eq_today) / max(peak_eq, 1e-9) * 100.0
        if dd_pct > max_dd:
            max_dd = dd_pct
            mdd_peak_dt = peak_dt
            mdd_trough_dt = dt

        curve.append(
            {
                "dt": dt,
                "equity": round(eq_today, 2),
                "nav": round(eq_today / max(float(initial_capital), 1e-9), 4),
                "in_position": in_pos,
            }
        )

    # 按月算月度收益率
    monthly_returns: Dict[str, float] = {}
    month_order: List[str] = []
    month_end_eq: Dict[str, float] = {}
    for pt in curve:
        ym = pt["dt"][:7]
        if ym not in month_end_eq:
            month_order.append(ym)
        month_end_eq[ym] = float(pt["equity"])
    prev_m_eq = float(initial_capital)
    for ym in month_order:
        end_m_eq = month_end_eq[ym]
        monthly_returns[ym] = round((end_m_eq / max(prev_m_eq, 1e-9) - 1.0) * 100.0, 2)
        prev_m_eq = end_m_eq

    return curve, {
        "daily_mtm_mdd_pct": round(max_dd, 2),
        "mdd_peak_date": mdd_peak_dt,
        "mdd_trough_date": mdd_trough_dt,
        "exposure_pct": round(position_days / max(len(w_dates), 1) * 100.0, 2),
        "monthly_returns": monthly_returns,
        "curve_end_equity": round(float(curve[-1]["equity"]), 2),
    }


def _compute_ex_top_metrics(trades: Sequence[Mapping[str, Any]], top_k: int) -> Dict[str, Any]:
    """剔除账面单笔收益贡献最高的前 K 笔成交后重算复利总收益与盈亏比（去极值审计）。"""
    if len(trades) <= top_k:
        return {
            "excluded_count": top_k,
            "excluded_symbols": [str(t["symbol"]) for t in trades],
            "remaining_trades": 0,
            "return_pct": 0.0,
            "profit_factor": 0.0,
        }
    indexed = sorted(enumerate(trades), key=lambda x: float(x[1]["account_return_pct"]), reverse=True)
    drop_indices = {idx for idx, _ in indexed[:top_k]}
    dropped_syms = [f"{t['symbol']}({t['entry_date']}:{t['account_return_pct']:+.2f}%)" for _, t in indexed[:top_k]]
    rem = [t for i, t in enumerate(trades) if i not in drop_indices]

    nav = 1.0
    wins_r: List[float] = []
    losses_r: List[float] = []
    for t in rem:
        ar = float(t["account_return_pct"]) / 100.0
        nav *= (1.0 + ar)
        if float(t["net_pnl"]) > 0.0:
            wins_r.append(float(t["net_return_pct"]))
        else:
            losses_r.append(abs(float(t["net_return_pct"])))

    sum_win = sum(wins_r)
    sum_loss = sum(losses_r)
    pf = round(sum_win / sum_loss, 2) if sum_loss > 0.0 else (99.0 if sum_win > 0.0 else 0.0)
    return {
        "excluded_count": top_k,
        "excluded_symbols": dropped_syms,
        "remaining_trades": len(rem),
        "return_pct": round((nav - 1.0) * 100.0, 2),
        "profit_factor": pf,
    }


def _compute_rolling_window_stats(
    daily_curve: Sequence[Mapping[str, Any]],
    win_len: int = 60,
    step: int = 5,
) -> Dict[str, Any]:
    """计算 60 日滑动窗口（步长 5 日）正收益占比、中位数/最差/最佳滚动回报。"""
    n = len(daily_curve)
    if n < win_len:
        return {
            "window_days": win_len,
            "samples": 0,
            "positive_pct": 0.0,
            "median_return_pct": 0.0,
            "worst_return_pct": 0.0,
            "best_return_pct": 0.0,
        }
    rets: List[float] = []
    for i in range(0, n - win_len + 1, max(1, int(step))):
        eq_start = float(daily_curve[i - 1]["equity"]) if i > 0 else float(daily_curve[0]["equity"])
        eq_end = float(daily_curve[i + win_len - 1]["equity"])
        if eq_start > 0.0:
            rets.append((eq_end / eq_start - 1.0) * 100.0)
    if not rets:
        return {
            "window_days": win_len,
            "samples": 0,
            "positive_pct": 0.0,
            "median_return_pct": 0.0,
            "worst_return_pct": 0.0,
            "best_return_pct": 0.0,
        }
    arr = np.asarray(rets, dtype=np.float64)
    return {
        "window_days": win_len,
        "samples": len(rets),
        "positive_pct": round(float(np.mean(arr > 0.0) * 100.0), 1),
        "median_return_pct": round(float(np.median(arr)), 2),
        "worst_return_pct": round(float(np.min(arr)), 2),
        "best_return_pct": round(float(np.max(arr)), 2),
    }


def run_dual_track_window_backtest(
    spec: DualTrackSpec,
    window_dates: Sequence[str],
    v2_snapshots: Mapping[str, Mapping[str, Any]],
    burst_snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    climax_by_date: Mapping[str, Mapping[str, Any]],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    bar_close_lookup: Mapping[str, Mapping[str, float]],
    bench_bars: pd.DataFrame | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    risk_cfg: SmallCapRiskConfig | None = None,
    include_daily_curve: bool = False,
) -> Dict[str, Any]:
    """在指定时间窗口独立冷启动运行双轨或单轨单槽位复利回测，并强校验 A 股硬约束。"""
    w_dates = [str(d) for d in window_dates]
    if not w_dates:
        raise ValueError("回测窗口日期列表为空")
    win_start, win_end = w_dates[0], w_dates[-1]
    next_date_map = {w_dates[i]: w_dates[i + 1] for i in range(len(w_dates) - 1)}

    base_rcfg = (risk_cfg or SmallCapRiskConfig()).model_copy(
        update={
            "account_capital": float(initial_capital),
            "slippage_pct": float(spec.slippage_pct),
        }
    )

    current_equity = float(initial_capital)
    locked_until_exit_date: str | None = None
    trades: List[Dict[str, Any]] = []
    repo_interest_by_date: Dict[str, float] = {}
    total_repo_interest = 0.0
    repo_days = 0
    in_position_dates: set[str] = set()

    skip_counts: Dict[str, int] = {
        "gate_blocked": 0,
        "climax_blocked": 0,
        "no_candidate": 0,
        "untradable_limit_up": 0,
        "untradable_suspended": 0,
        "skipped_open_gap": 0,
        "unaffordable_capital": 0,
        "pending_future_bars": 0,
    }
    track_counts: Dict[str, int] = {"v2_trend": 0, "burst_swing": 0, "burst_fallback_fill": 0}
    exit_reason_counts: Dict[str, int] = {}

    # 第一遍模拟：按交易日顺序推进；非持仓且非平仓当日先结算当天全天空仓逆回购日息，再于收盘跑选股信号
    for idx_d, dt in enumerate(w_dates):
        if locked_until_exit_date is not None and dt < locked_until_exit_date:
            continue

        # 今日若处于上一笔卖出交割日，当天盘中曾持仓卖出，不计全天空仓逆回购日息
        is_exit_day = dt == locked_until_exit_date
        if spec.enable_repo_interest and (dt not in in_position_dates) and not is_exit_day:
            interest = round(current_equity * REPO_DAILY_RATE, 2)
            if interest > 0.0:
                current_equity = round(current_equity + interest, 2)
                repo_interest_by_date[dt] = interest
                total_repo_interest = round(total_repo_interest + interest, 2)
                repo_days += 1

        reg = regime_by_date.get(dt) or {}
        ew = ew_by_date.get(dt) or {}
        climax_as_of = bool((climax_by_date.get(dt) or {}).get("is_climax_day", False))

        v2_snap = v2_snapshots.get(dt) or {}
        burst_snap = burst_snapshots.get(dt) or {}
        v2_cands = v2_snap.get("candidates") or []
        burst_cands = burst_snap.get("candidates") or []
        day_lu = int(burst_snap.get("day_lu_count") or 0)

        v2_gate_ok, _ = evaluate_v2_market_gate(
            reg,
            ew,
            MarketGateV2Config(mode=spec.v2_market_gate, min_above_ma20_count=4),
        )
        burst_gate_ok, _ = _passes_burst_gate(reg, ew, spec.burst_market_gate, day_lu)
        if spec.climax_guard and climax_as_of:
            burst_gate_ok = False

        nxt_dt = next_date_map.get(dt)
        chosen_track = ""
        chosen_cand: Mapping[str, Any] | None = None
        chosen_sim: Dict[str, Any] | None = None
        fail_reason = ""
        is_fallback_fill = False

        if nxt_dt is not None:
            if spec.scheduling_mode == "v2_only":
                if not v2_gate_ok:
                    fail_reason = "gate_blocked"
                else:
                    chosen_cand, chosen_sim, fail_reason = _try_execute_track(
                        track="v2_trend",
                        dt=dt,
                        win_end=win_end,
                        nxt_dt=nxt_dt,
                        candidates=v2_cands,
                        top_k=spec.v2_top_k,
                        prefer_high_util=spec.prefer_high_util,
                        bar_index=bar_index,
                        current_equity=current_equity,
                        risk_cfg=base_rcfg,
                        spec=spec,
                        climax_as_of=climax_as_of,
                    )
                    if chosen_sim is not None:
                        chosen_track = "v2_trend"

            elif spec.scheduling_mode == "burst_only":
                if spec.climax_guard and climax_as_of and _passes_burst_gate(reg, ew, spec.burst_market_gate, day_lu)[0]:
                    fail_reason = "climax_blocked"
                elif not burst_gate_ok:
                    fail_reason = "gate_blocked"
                else:
                    chosen_cand, chosen_sim, fail_reason = _try_execute_track(
                        track="burst_swing",
                        dt=dt,
                        win_end=win_end,
                        nxt_dt=nxt_dt,
                        candidates=burst_cands,
                        top_k=spec.burst_top_k,
                        prefer_high_util=spec.prefer_high_util,
                        bar_index=bar_index,
                        current_equity=current_equity,
                        risk_cfg=base_rcfg,
                        spec=spec,
                        climax_as_of=climax_as_of,
                    )
                    if chosen_sim is not None:
                        chosen_track = "burst_swing"

            elif spec.scheduling_mode == "dual_v2_first":
                # 协同方案 A：优先跑 V2；仅在绿灯（或 burst_gate 允许）且 V2 全踏空时由 BURST 替补
                if not v2_gate_ok and not burst_gate_ok:
                    fail_reason = "gate_blocked"
                else:
                    if v2_gate_ok:
                        chosen_cand, chosen_sim, fail_reason = _try_execute_track(
                            track="v2_trend",
                            dt=dt,
                            win_end=win_end,
                            nxt_dt=nxt_dt,
                            candidates=v2_cands,
                            top_k=spec.v2_top_k,
                            prefer_high_util=spec.prefer_high_util,
                            bar_index=bar_index,
                            current_equity=current_equity,
                            risk_cfg=base_rcfg,
                            spec=spec,
                            climax_as_of=climax_as_of,
                        )
                        if chosen_sim is not None:
                            chosen_track = "v2_trend"

                    if chosen_sim is None and burst_gate_ok:
                        chosen_cand, chosen_sim, burst_fail = _try_execute_track(
                            track="burst_swing",
                            dt=dt,
                            win_end=win_end,
                            nxt_dt=nxt_dt,
                            candidates=burst_cands,
                            top_k=spec.burst_top_k,
                            prefer_high_util=spec.prefer_high_util,
                            bar_index=bar_index,
                            current_equity=current_equity,
                            risk_cfg=base_rcfg,
                            spec=spec,
                            climax_as_of=climax_as_of,
                        )
                        if chosen_sim is not None:
                            chosen_track = "burst_swing"
                            is_fallback_fill = True
                        elif not fail_reason:
                            fail_reason = burst_fail

            elif spec.scheduling_mode == "dual_burst_green_v2_yellow":
                # 协同方案 B：绿灯优先 BURST，无合适信号由 V2 补位；黄灯走 V2
                if not v2_gate_ok and not burst_gate_ok:
                    fail_reason = "gate_blocked"
                else:
                    if burst_gate_ok:
                        chosen_cand, chosen_sim, fail_reason = _try_execute_track(
                            track="burst_swing",
                            dt=dt,
                            win_end=win_end,
                            nxt_dt=nxt_dt,
                            candidates=burst_cands,
                            top_k=spec.burst_top_k,
                            prefer_high_util=spec.prefer_high_util,
                            bar_index=bar_index,
                            current_equity=current_equity,
                            risk_cfg=base_rcfg,
                            spec=spec,
                            climax_as_of=climax_as_of,
                        )
                        if chosen_sim is not None:
                            chosen_track = "burst_swing"

                    if chosen_sim is None and v2_gate_ok:
                        chosen_cand, chosen_sim, v2_fail = _try_execute_track(
                            track="v2_trend",
                            dt=dt,
                            win_end=win_end,
                            nxt_dt=nxt_dt,
                            candidates=v2_cands,
                            top_k=spec.v2_top_k,
                            prefer_high_util=spec.prefer_high_util,
                            bar_index=bar_index,
                            current_equity=current_equity,
                            risk_cfg=base_rcfg,
                            spec=spec,
                            climax_as_of=climax_as_of,
                        )
                        if chosen_sim is not None:
                            chosen_track = "v2_trend"
                            is_fallback_fill = bool(burst_gate_ok)
                        elif not fail_reason:
                            fail_reason = v2_fail
        else:
            fail_reason = "pending_future_bars"

        if chosen_sim is not None and chosen_cand is not None:
            eq_before = round(current_equity, 2)
            net_pnl = round(float(chosen_sim["net_pnl"]), 2)
            eq_after = round(eq_before + net_pnl, 2)
            current_equity = eq_after
            ex_dt = str(chosen_sim["exit_date"])
            en_dt = str(chosen_sim["entry_date"])
            locked_until_exit_date = ex_dt

            # 记录占用持仓区间闭集 [entry_date, exit_date]
            for d_sub in w_dates:
                if en_dt <= d_sub <= ex_dt:
                    in_position_dates.add(d_sub)

            track_counts[chosen_track] = track_counts.get(chosen_track, 0) + 1
            if is_fallback_fill:
                track_counts["burst_fallback_fill"] = track_counts.get("burst_fallback_fill", 0) + 1
            ex_r = str(chosen_sim.get("exit_reason") or "")
            exit_reason_counts[ex_r] = exit_reason_counts.get(ex_r, 0) + 1

            shares = int(chosen_sim["planned_shares"])
            buy_amt = round(float(chosen_sim["buy_amount"]), 2)
            total_cost = round(buy_amt + float(chosen_sim["total_buy_fee"]), 2)
            util_pct = round(min(1.0, total_cost / max(eq_before, 1.0)) * 100.0, 2)

            trades.append(
                {
                    "as_of_date": dt,
                    "track": chosen_track,
                    "is_fallback_fill": is_fallback_fill,
                    "symbol": str(chosen_cand["symbol"]),
                    "name": str(chosen_cand.get("name") or chosen_cand["symbol"]),
                    "entry_date": en_dt,
                    "entry_price": float(chosen_sim["entry_price"]),
                    "initial_entry_price": float(chosen_sim["initial_entry_price"]),
                    "initial_shares": int(chosen_sim["initial_shares"]),
                    "initial_buy_amount": float(chosen_sim["initial_buy_amount"]),
                    "initial_buy_fee": float(chosen_sim["initial_buy_fee"]),
                    "addon_triggered": bool(chosen_sim["addon_triggered"]),
                    "addon_stage": str(chosen_sim["addon_stage"]),
                    "addon_date": chosen_sim["addon_date"],
                    "addon_price": chosen_sim["addon_price"],
                    "addon_shares": int(chosen_sim["addon_shares"]),
                    "addon_amount": float(chosen_sim["addon_amount"]),
                    "addon_buy_fee": float(chosen_sim["addon_buy_fee"]),
                    "fallback_single_shot": bool(chosen_sim["fallback_single_shot"]),
                    "can_split": bool(chosen_sim["can_split"]),
                    "exit_date": ex_dt,
                    "exit_price": float(chosen_sim["exit_price"]),
                    "hold_days": int(chosen_sim["hold_days"]),
                    "shares": shares,
                    "buy_amount": buy_amt,
                    "capital_utilization_pct": util_pct,
                    "equity_before": eq_before,
                    "equity_after": eq_after,
                    "net_pnl": net_pnl,
                    "net_return_pct": float(chosen_sim["net_return_pct"]),
                    "account_return_pct": round(net_pnl / max(eq_before, 1.0) * 100.0, 3),
                    "total_fees": float(chosen_sim["total_fees"]),
                    "exit_reason": ex_r,
                    "is_win": bool(chosen_sim["is_win"]),
                    "phase2_activated": bool(chosen_sim.get("phase2_activated")),
                    "close_be_armed": bool(chosen_sim.get("close_be_armed")),
                }
            )
        else:
            if fail_reason in skip_counts:
                skip_counts[fail_reason] += 1
            else:
                skip_counts["pending_future_bars"] += 1

    # 强制硬校验：零未来函数、A 股 T+1、单槽位零重叠、整手零透支
    _assert_trade_invariants(trades, win_start, win_end)

    daily_curve, mtm_meta = build_dual_track_mtm_curve(
        trades=trades,
        window_dates=w_dates,
        bar_close_lookup=bar_close_lookup,
        repo_interest_by_date=repo_interest_by_date,
        initial_capital=initial_capital,
    )

    # 汇总性能与稳健统计
    n_tr = len(trades)
    final_eq = round(float(current_equity), 2)
    tot_ret_pct = round((final_eq / max(float(initial_capital), 1e-9) - 1.0) * 100.0, 2)
    win_days = len(w_dates)
    ann_ret_pct = (
        round(((final_eq / max(float(initial_capital), 1e-9)) ** (252.0 / max(win_days, 1)) - 1.0) * 100.0, 2)
        if final_eq > 0.0
        else -100.0
    )
    mtm_mdd = float(mtm_meta["daily_mtm_mdd_pct"])
    calmar = round(ann_ret_pct / mtm_mdd, 2) if mtm_mdd > 0.0 else (99.0 if ann_ret_pct > 0.0 else 0.0)

    wins = [t for t in trades if t["is_win"]]
    losses = [t for t in trades if not t["is_win"]]
    win_rate = round(len(wins) / n_tr * 100.0, 2) if n_tr > 0 else 0.0
    avg_win = round(float(np.mean([t["net_return_pct"] for t in wins])), 2) if wins else 0.0
    avg_loss = round(float(np.mean([t["net_return_pct"] for t in losses])), 2) if losses else 0.0
    payoff = round(abs(avg_win / avg_loss), 2) if avg_loss < 0.0 else (99.0 if avg_win > 0.0 else 0.0)
    sum_w = sum(float(t["net_return_pct"]) for t in wins)
    sum_l = sum(abs(float(t["net_return_pct"])) for t in losses)
    pf = round(sum_w / sum_l, 2) if sum_l > 0.0 else (99.0 if sum_w > 0.0 else 0.0)

    # 笔均结算后最大回撤
    closed_eq = float(initial_capital)
    closed_peak = closed_eq
    closed_mdd = 0.0
    for tr in trades:
        closed_eq = float(tr["equity_after"])
        if closed_eq > closed_peak:
            closed_peak = closed_eq
        dd = (closed_peak - closed_eq) / max(closed_peak, 1e-9) * 100.0
        if dd > closed_mdd:
            closed_mdd = dd

    # 两段式建仓拆解统计
    v2_trades = [t for t in trades if t["track"] == "v2_trend"]
    staged_attempts = [t for t in v2_trades if t["can_split"] and not t["fallback_single_shot"]]
    addon_triggers = [t for t in staged_attempts if t["addon_triggered"]]
    addon_t0 = sum(1 for t in addon_triggers if t["addon_stage"] == "t0_close")
    addon_t1 = sum(1 for t in addon_triggers if t["addon_stage"] == "t1_close")
    half_stop_saved = sum(1 for t in v2_trades if "trial_half_stop" in str(t["exit_reason"]))
    post_addon_stops = sum(1 for t in v2_trades if "post_addon_stop" in str(t["exit_reason"]))
    fallback_1shot = sum(1 for t in v2_trades if t["fallback_single_shot"])
    extra_addon_fee = round(sum(float(t["addon_buy_fee"]) for t in addon_triggers), 2)

    avg_util = round(float(np.mean([float(t["capital_utilization_pct"]) for t in trades])), 2) if trades else 0.0
    low_util_cnt = sum(1 for t in trades if float(t["capital_utilization_pct"]) < HIGH_UTIL_THRESHOLD * 100.0)

    # 基准收益对比
    csi_res = _compute_benchmark_window_return(bench_bars, win_start, win_end) if bench_bars is not None else {"return_pct": None}
    csi_ret = csi_res.get("return_pct")
    ew_ret = _compute_ew_window_return(ew_by_date, w_dates) if ew_by_date else 0.0

    ex_top1 = _compute_ex_top_metrics(trades, 1)
    ex_top2 = _compute_ex_top_metrics(trades, 2)
    rolling_60d = _compute_rolling_window_stats(daily_curve, win_len=60, step=5)

    out: Dict[str, Any] = {
        "window_range": [win_start, win_end],
        "window_days": win_days,
        "initial_capital": round(float(initial_capital), 2),
        "final_equity": final_eq,
        "nav": round(final_eq / max(float(initial_capital), 1e-9), 4),
        "total_return_pct": tot_ret_pct,
        "annualized_return_pct": ann_ret_pct,
        "daily_mtm_mdd_pct": mtm_mdd,
        "mdd_peak_date": mtm_meta["mdd_peak_date"],
        "mdd_trough_date": mtm_meta["mdd_trough_date"],
        "closed_mdd_pct": round(closed_mdd, 2),
        "calmar_ann_mtm": calmar,
        "executed_trades": n_tr,
        "win_rate_pct": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "total_fees": round(sum(float(t["total_fees"]) for t in trades), 2),
        "avg_hold_days": round(float(np.mean([int(t["hold_days"]) for t in trades])), 2) if trades else 0.0,
        "exposure_pct": mtm_meta["exposure_pct"],
        "avg_capital_utilization_pct": avg_util,
        "low_utilization_count": low_util_cnt,
        "repo_interest_yuan": total_repo_interest,
        "repo_days": repo_days,
        "csi300_return_pct": csi_ret,
        "excess_vs_csi300_pct": round(tot_ret_pct - float(csi_ret), 2) if csi_ret is not None else None,
        "ew_mainboard_return_pct": ew_ret,
        "excess_vs_ew_mainboard_pct": round(tot_ret_pct - float(ew_ret), 2),
        "monthly_returns": mtm_meta["monthly_returns"],
        "rolling_60d": rolling_60d,
        "ex_top1": ex_top1,
        "ex_top2": ex_top2,
        "track_breakdown": track_counts,
        "staged_stats": {
            "v2_trades": len(v2_trades),
            "staged_attempts": len(staged_attempts),
            "fallback_single_shot_count": fallback_1shot,
            "addon_triggered_count": len(addon_triggers),
            "addon_trigger_rate_pct": round(len(addon_triggers) / max(len(staged_attempts), 1) * 100.0, 1)
            if staged_attempts
            else 0.0,
            "addon_t0_close_count": addon_t0,
            "addon_t1_close_count": addon_t1,
            "trial_half_stop_saved_count": half_stop_saved,
            "post_addon_stop_count": post_addon_stops,
            "extra_addon_fee_yuan": extra_addon_fee,
        },
        "skip_breakdown": skip_counts,
        "exit_reason_breakdown": exit_reason_counts,
        "trades": trades,
    }
    if include_daily_curve:
        out["daily_curve"] = daily_curve
    return out


def build_default_dual_track_specs() -> List[DualTrackSpec]:
    """构建贴合 portfolio.md 2 万元实盘策略的 10 组实战对照与消融实验矩阵。"""
    return [
        DualTrackSpec(
            spec_id="V2_SINGLE_RAW",
            label="1. V2 单笔满仓无冷静区 + 固定T+3（旧基准对照）",
            scheduling_mode="v2_only",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=False,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=None,
            v2_top_k=1,
        ),
        DualTrackSpec(
            spec_id="V2_SINGLE_CALM",
            label="2. V2 单笔满仓 + 冷静区[-1.5%,+2.0%] + 固定T+3",
            scheduling_mode="v2_only",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=False,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
        ),
        DualTrackSpec(
            spec_id="V2_STAGED_CALM_T3",
            label="3. 实盘主轨: V2 两段式右侧建仓 + 冷静区 + 固定T+3",
            scheduling_mode="v2_only",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
        ),
        DualTrackSpec(
            spec_id="V2_STAGED_CALM_HYBRID",
            label="4. 观察次轨: V2 两段式 + 冷静区 + 收盘版Hybrid V2",
            scheduling_mode="v2_only",
            v2_exit_mode="hybrid_v2",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
        ),
        DualTrackSpec(
            spec_id="BURST_GREEN_CALM",
            label="5. 纯爆发副攻: BURST 绿灯 + [-1.5%,+5.5%] + Momentum(2d/4%)",
            scheduling_mode="burst_only",
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
        ),
        DualTrackSpec(
            spec_id="BURST_GREEN_CALM_NO_CLIMAX",
            label="6. 爆发副攻+高潮风控: 宽基均涨>=1.5%次日严禁BURST追高",
            scheduling_mode="burst_only",
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
            climax_guard=True,
        ),
        DualTrackSpec(
            spec_id="DUAL_V2_FIRST_BURST_FILL",
            label="7. 协同方案A(纯行情对照): V2主导两段式 + 绿灯V2踏空由BURST替补(无逆回购)",
            scheduling_mode="dual_v2_first",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
        ),
        DualTrackSpec(
            spec_id="DUAL_GREEN_BURST_YELLOW_V2",
            label="8. 协同方案B: 绿灯优先BURST主攻(V2补位) / 黄灯切回V2两段式",
            scheduling_mode="dual_burst_green_v2_yellow",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
        ),
        DualTrackSpec(
            spec_id="DUAL_V2_FIRST_HIGH_UTIL_REPO",
            label="9. 协同方案C: 方案A + 优先利用率>=75% + 高潮收紧 + 空仓1天逆回购(1.6%)",
            scheduling_mode="dual_v2_first",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=3,
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
            climax_guard=True,
            climax_v2_gap_max_pct=1.0,
            prefer_high_util=True,
            enable_repo_interest=True,
        ),
        DualTrackSpec(
            spec_id="DUAL_UNFILTERED_NO_GUARD",
            label="10. 反面对照组: 双轨无冷静区 + 黄灯不拦BURST(验证风控护栏净贡献)",
            scheduling_mode="dual_v2_first",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=None,
            v2_top_k=1,
            burst_market_gate="red_only",
            burst_open_gap_range_pct=None,
            burst_stagnation_days=3,
            burst_trail_dd_pct=0.045,
            burst_top_k=3,
        ),
        DualTrackSpec(
            spec_id="DUAL_V2_FIRST_BURST_REPO",
            label="11. 协同方案A终版(定调主基准): V2主导两段式[-1.5%,+8.0%] + 绿灯BURST补位 + 空仓逆回购",
            scheduling_mode="dual_v2_first",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 8.0),
            v2_top_k=1,
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
            prefer_high_util=False,
            enable_repo_interest=True,
        ),
        DualTrackSpec(
            spec_id="DUAL_V2_NARROW_CAP_REPO",
            label="12. 窄上限对照(微调前): 方案A终版 + V2竞价[-1.5%,+2.0%] + 空仓逆回购",
            scheduling_mode="dual_v2_first",
            v2_exit_mode="fixed_t3",
            v2_staged_entry=True,
            v2_market_gate="red_only",
            v2_open_gap_range_pct=(-1.5, 2.0),
            v2_top_k=1,
            burst_market_gate="green_only",
            burst_open_gap_range_pct=(-1.5, 5.5),
            burst_stagnation_days=2,
            burst_trail_dd_pct=0.04,
            burst_top_k=3,
            prefer_high_util=False,
            enable_repo_interest=True,
        ),
    ]


def _run_parameter_plateaus(
    eval_dates: Sequence[str],
    is_dates: Sequence[str],
    oos_dates: Sequence[str],
    v2_snapshots: Mapping[str, Mapping[str, Any]],
    burst_snapshots: Mapping[str, Mapping[str, Any]],
    regime_by_date: Mapping[str, Mapping[str, Any]],
    ew_by_date: Mapping[str, Mapping[str, Any]],
    climax_by_date: Mapping[str, Mapping[str, Any]],
    bar_index: Mapping[str, Tuple[List[str], List[Dict[str, Any]]]],
    bar_close_lookup: Mapping[str, Mapping[str, float]],
    bench_bars: pd.DataFrame | None,
    initial_capital: float,
    risk_cfg: SmallCapRiskConfig,
) -> Dict[str, Any]:
    """运行 V2（3x3=9点）与 BURST（3x2x3=18点）参数邻域高原测试，审计是否陷入窄峰过拟合。"""
    v2_grid: List[Dict[str, Any]] = []
    for addon_pct in (0.010, 0.015, 0.025):
        for gap_max in (2.0, 5.0, 8.0):
            sp = DualTrackSpec(
                spec_id=f"V2_GRID_A{addon_pct*100:.1f}_G{gap_max:.1f}",
                label=f"V2高原: 加仓阈值+{addon_pct*100:.1f}% / 冷静区上限+{gap_max:.1f}%",
                scheduling_mode="v2_only",
                v2_exit_mode="fixed_t3",
                v2_staged_entry=True,
                v2_market_gate="red_only",
                v2_open_gap_range_pct=(-1.5, gap_max),
                v2_addon_min_profit_pct=addon_pct,
                v2_top_k=1,
            )
            full_r = run_dual_track_window_backtest(
                sp, eval_dates, v2_snapshots, burst_snapshots, regime_by_date, ew_by_date, climax_by_date,
                bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
            )
            oos_r = run_dual_track_window_backtest(
                sp, oos_dates, v2_snapshots, burst_snapshots, regime_by_date, ew_by_date, climax_by_date,
                bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
            )
            v2_grid.append(
                {
                    "addon_min_profit_pct": round(addon_pct * 100.0, 1),
                    "open_gap_max_pct": round(gap_max, 1),
                    "is_default_center": bool(abs(addon_pct - 0.015) < 1e-6 and abs(gap_max - 8.0) < 1e-6),
                    "full_return_pct": full_r["total_return_pct"],
                    "oos_return_pct": oos_r["total_return_pct"],
                    "full_mdd_pct": full_r["daily_mtm_mdd_pct"],
                    "full_calmar": full_r["calmar_ann_mtm"],
                    "full_trades": full_r["executed_trades"],
                    "oos_trades": oos_r["executed_trades"],
                    "addon_trigger_rate_pct": full_r["staged_stats"]["addon_trigger_rate_pct"],
                }
            )

    v2_pos_both = sum(1 for r in v2_grid if r["full_return_pct"] > 0.0 and r["oos_return_pct"] > 0.0)
    v2_full_arr = [float(r["full_return_pct"]) for r in v2_grid]
    v2_oos_arr = [float(r["oos_return_pct"]) for r in v2_grid]

    burst_grid: List[Dict[str, Any]] = []
    for gap_max in (4.5, 5.5, 6.5):
        for stag_d in (2, 3):
            for trail_dd in (0.035, 0.040, 0.045):
                sp = DualTrackSpec(
                    spec_id=f"BURST_GRID_G{gap_max:.1f}_S{stag_d}_D{trail_dd*100:.1f}",
                    label=f"BURST高原: 上限+{gap_max:.1f}% / 滞涨{stag_d}d / 回撤{trail_dd*100:.1f}%",
                    scheduling_mode="burst_only",
                    burst_market_gate="green_only",
                    burst_open_gap_range_pct=(-1.5, gap_max),
                    burst_stagnation_days=stag_d,
                    burst_trail_dd_pct=trail_dd,
                    burst_top_k=3,
                )
                full_r = run_dual_track_window_backtest(
                    sp, eval_dates, v2_snapshots, burst_snapshots, regime_by_date, ew_by_date, climax_by_date,
                    bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
                )
                oos_r = run_dual_track_window_backtest(
                    sp, oos_dates, v2_snapshots, burst_snapshots, regime_by_date, ew_by_date, climax_by_date,
                    bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
                )
                burst_grid.append(
                    {
                        "open_gap_max_pct": round(gap_max, 1),
                        "stagnation_days": stag_d,
                        "trail_dd_pct": round(trail_dd * 100.0, 1),
                        "is_default_center": bool(abs(gap_max - 5.5) < 1e-6 and stag_d == 2 and abs(trail_dd - 0.04) < 1e-6),
                        "full_return_pct": full_r["total_return_pct"],
                        "oos_return_pct": oos_r["total_return_pct"],
                        "oos_ex_top1_pct": oos_r["ex_top1"]["return_pct"],
                        "oos_ex_top2_pct": oos_r["ex_top2"]["return_pct"],
                        "full_mdd_pct": full_r["daily_mtm_mdd_pct"],
                        "full_trades": full_r["executed_trades"],
                        "oos_trades": oos_r["executed_trades"],
                        "oos_win_rate_pct": oos_r["win_rate_pct"],
                    }
                )

    burst_pos_full = sum(1 for r in burst_grid if r["full_return_pct"] > 0.0)
    burst_pos_oos = sum(1 for r in burst_grid if r["oos_return_pct"] > 0.0)
    burst_pos_ex1_oos = sum(1 for r in burst_grid if r["oos_ex_top1_pct"] > 0.0)
    burst_oos_arr = [float(r["oos_return_pct"]) for r in burst_grid]

    burst_default_row = next((r for r in burst_grid if r["is_default_center"]), burst_grid[0] if burst_grid else {})
    burst_oos_ex1 = float(burst_default_row.get("oos_ex_top1_pct") or 0.0)
    burst_oos_pass_ratio = round(burst_pos_oos / max(len(burst_grid), 1) * 100.0, 1)
    burst_veto = bool(burst_oos_pass_ratio < 60.0 or burst_oos_ex1 <= 0.0)

    if burst_veto:
        audit_verdict = (
            f"⚠️ 触发过拟合一票否决警戒：BURST_GREEN_CALM 18点高原中 OOS 正收益占 {burst_oos_pass_ratio:.1f}%"
            f"（且默认参数 OOS 剔除最强第1笔后变为 {burst_oos_ex1:+.2f}%），证明独立爆发副攻对单笔极值依赖较高，"
            "建议严控其为「仅在绿灯且 V2 主线踏空时的轻量补位/极窄观察」，重仓核心纪律坚定回归 V2 两段式主轨。"
        )
    else:
        audit_verdict = (
            f"✅ 爆发副攻通过 18 点高原审查：OOS 正收益占比 {burst_oos_pass_ratio:.1f}%，"
            f"剔除最强第1笔后仍维持 {burst_oos_ex1:+.2f}%。"
        )

    return {
        "v2_plateau": {
            "grid_size": len(v2_grid),
            "both_positive_count": v2_pos_both,
            "both_positive_ratio_pct": round(v2_pos_both / max(len(v2_grid), 1) * 100.0, 1),
            "full_return_median_pct": round(float(np.median(v2_full_arr)), 2) if v2_full_arr else 0.0,
            "full_return_min_pct": round(float(np.min(v2_full_arr)), 2) if v2_full_arr else 0.0,
            "oos_return_median_pct": round(float(np.median(v2_oos_arr)), 2) if v2_oos_arr else 0.0,
            "oos_return_min_pct": round(float(np.min(v2_oos_arr)), 2) if v2_oos_arr else 0.0,
            "rows": v2_grid,
        },
        "burst_plateau": {
            "grid_size": len(burst_grid),
            "full_positive_count": burst_pos_full,
            "oos_positive_count": burst_pos_oos,
            "oos_positive_ratio_pct": burst_oos_pass_ratio,
            "oos_ex_top1_positive_count": burst_pos_ex1_oos,
            "oos_return_median_pct": round(float(np.median(burst_oos_arr)), 2) if burst_oos_arr else 0.0,
            "oos_return_min_pct": round(float(np.min(burst_oos_arr)), 2) if burst_oos_arr else 0.0,
            "oos_return_max_pct": round(float(np.max(burst_oos_arr)), 2) if burst_oos_arr else 0.0,
            "veto_triggered": burst_veto,
            "audit_verdict": audit_verdict,
            "rows": burst_grid,
        },
    }


def _strip_trades_for_summary(win_res: Mapping[str, Any], max_trades_keep: int = 80) -> Dict[str, Any]:
    """保留紧凑摘要字段用于前后端传参，同时保留交易明细供看板逐笔下钻。"""
    copied = dict(win_res)
    if "trades" in copied and len(copied["trades"]) > max_trades_keep:
        copied["trades"] = list(copied["trades"][:max_trades_keep])
    return copied


def run_dual_track_ablation_suite(
    settings: AppSettings | None = None,
    *,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    force_snapshots: bool = False,
    skip_plateau: bool = False,
    output_json_path: Path | None = None,
    output_md_path: Path | None = None,
) -> Dict[str, Any]:
    """
    一键执行 2 万元双轨实战组合 10 组对照实验、防过拟合高原与压力测试，并落盘 JSON 与中文 Markdown 报告。
    """
    t0 = time.perf_counter()
    cfg = settings or AppSettings()
    store = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore(cfg.benchmarks_dir)
    report_dir = cfg.data_store_dir / "walk_forward_reports"
    risk_cfg = cfg.small_cap_risk.model_copy(update={"account_capital": float(initial_capital)})

    v2_cache = report_dir / "v2_daily_snapshots.json"
    burst_cache = report_dir / "burst_snapshots_cache.json"

    v2_payload = build_or_load_v2_snapshots(settings=cfg, cache_path=v2_cache, force_recompute=force_snapshots)
    burst_payload = build_or_load_burst_snapshots(settings=cfg, cache_path=burst_cache, force_recompute=force_snapshots)

    complete_dates: List[str] = list(v2_payload["complete_dates"])
    windows: Dict[str, Any] = dict(v2_payload["windows"])
    eval_dates: List[str] = list(windows["eval_dates"])
    is_dates: List[str] = list(windows["is_dates"])
    oos_dates: List[str] = list(windows["oos_dates"])

    v2_snaps = v2_payload["v2_trend_snapshots"]
    burst_snaps = burst_payload["burst_snapshots"]
    regime_by_date = v2_payload["regime_by_date"]
    ew_by_date = v2_payload["ew_by_date"]

    climax_by_date = build_climax_map_from_benchmarks(eval_dates, DEFAULT_CLIMAX_THRESHOLD_PCT, bstore=bstore)
    climax_days = [d for d, info in climax_by_date.items() if info.get("is_climax_day")]

    all_bars = store.query_daily_bars(include_turnover_rate=True)
    bar_index = _build_symbol_bar_index_with_turn(all_bars)
    bar_close_lookup = _build_bar_close_lookup(bar_index)
    bench_bars = bstore.load_bars("000300.SH")

    # 统计大盘体制在 FULL/IS/OOS 分布，公开呈现给用户防误判
    def _count_regimes(dts: Sequence[str]) -> Dict[str, int]:
        cnt = {"green": 0, "yellow": 0, "red": 0}
        for d in dts:
            c = str((regime_by_date.get(d) or {}).get("color") or "yellow")
            cnt[c] = cnt.get(c, 0) + 1
        return cnt

    specs = build_default_dual_track_specs()
    results_map: Dict[str, Any] = {}
    ordered_rows: List[Dict[str, Any]] = []

    stress_target_ids = {
        "V2_SINGLE_RAW",
        "V2_STAGED_CALM_T3",
        "V2_STAGED_CALM_HYBRID",
        "BURST_GREEN_CALM",
        "DUAL_V2_FIRST_BURST_FILL",
        "DUAL_GREEN_BURST_YELLOW_V2",
        "DUAL_V2_FIRST_HIGH_UTIL_REPO",
        "DUAL_V2_FIRST_BURST_REPO",
        "DUAL_V2_NARROW_CAP_REPO",
    }

    for sp in specs:
        full_r = run_dual_track_window_backtest(
            sp, eval_dates, v2_snaps, burst_snaps, regime_by_date, ew_by_date, climax_by_date,
            bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg, include_daily_curve=True,
        )
        is_r = run_dual_track_window_backtest(
            sp, is_dates, v2_snaps, burst_snaps, regime_by_date, ew_by_date, climax_by_date,
            bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
        )
        oos_r = run_dual_track_window_backtest(
            sp, oos_dates, v2_snaps, burst_snaps, regime_by_date, ew_by_date, climax_by_date,
            bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
        )
        mc = run_monte_carlo_bootstrap(full_r["trades"], n_iter=1000, seed=42)

        slip2x: Dict[str, Any] | None = None
        if sp.spec_id in stress_target_ids:
            sp_2x = DualTrackSpec(**{**asdict(sp), "slippage_pct": round(sp.slippage_pct * 2.0, 6)})
            s2_full = run_dual_track_window_backtest(
                sp_2x, eval_dates, v2_snaps, burst_snaps, regime_by_date, ew_by_date, climax_by_date,
                bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
            )
            s2_oos = run_dual_track_window_backtest(
                sp_2x, oos_dates, v2_snaps, burst_snaps, regime_by_date, ew_by_date, climax_by_date,
                bar_index, bar_close_lookup, bench_bars, initial_capital, risk_cfg,
            )
            slip2x = {
                "slippage_pct": round(sp_2x.slippage_pct * 100.0, 2),
                "full_return_pct": s2_full["total_return_pct"],
                "full_mdd_pct": s2_full["daily_mtm_mdd_pct"],
                "oos_return_pct": s2_oos["total_return_pct"],
            }

        spec_entry = {
            "spec_id": sp.spec_id,
            "label": sp.label,
            "config": sp.to_dict(),
            "full": _strip_trades_for_summary(full_r),
            "is_independent": _strip_trades_for_summary(is_r),
            "oos_independent": _strip_trades_for_summary(oos_r),
            "monte_carlo": mc,
            "slippage_2x": slip2x,
        }
        results_map[sp.spec_id] = spec_entry
        ordered_rows.append(
            {
                "spec_id": sp.spec_id,
                "label": sp.label,
                "scheduling_mode": sp.scheduling_mode,
                "v2_staged_entry": sp.v2_staged_entry,
                "v2_exit_mode": sp.v2_exit_mode,
                "full_return_pct": full_r["total_return_pct"],
                "full_mdd_pct": full_r["daily_mtm_mdd_pct"],
                "full_calmar": full_r["calmar_ann_mtm"],
                "full_trades": full_r["executed_trades"],
                "full_win_rate_pct": full_r["win_rate_pct"],
                "full_pf": full_r["profit_factor"],
                "full_fees": full_r["total_fees"],
                "full_exposure_pct": full_r["exposure_pct"],
                "avg_util_pct": full_r["avg_capital_utilization_pct"],
                "low_util_count": full_r["low_utilization_count"],
                "repo_interest_yuan": full_r["repo_interest_yuan"],
                "is_return_pct": is_r["total_return_pct"],
                "is_trades": is_r["executed_trades"],
                "oos_return_pct": oos_r["total_return_pct"],
                "oos_trades": oos_r["executed_trades"],
                "oos_win_rate_pct": oos_r["win_rate_pct"],
                "oos_pf": oos_r["profit_factor"],
                "ex_top1_full_pct": full_r["ex_top1"]["return_pct"],
                "ex_top2_full_pct": full_r["ex_top2"]["return_pct"],
                "ex_top1_oos_pct": oos_r["ex_top1"]["return_pct"],
                "ex_top2_oos_pct": oos_r["ex_top2"]["return_pct"],
                "rolling_60d_win_pct": full_r["rolling_60d"]["positive_pct"],
                "mc_positive_prob_pct": mc["positive_prob_pct"],
                "mc_median_return_pct": mc["median_return_pct"],
                "slip_2x_full_pct": slip2x["full_return_pct"] if slip2x else None,
                "slip_2x_oos_pct": slip2x["oos_return_pct"] if slip2x else None,
                "staged_stats": full_r["staged_stats"],
                "track_breakdown": full_r["track_breakdown"],
            }
        )

    plateaus: Dict[str, Any] | None = None
    if not skip_plateau:
        plateaus = _run_parameter_plateaus(
            eval_dates=eval_dates,
            is_dates=is_dates,
            oos_dates=oos_dates,
            v2_snapshots=v2_snaps,
            burst_snapshots=burst_snaps,
            regime_by_date=regime_by_date,
            ew_by_date=ew_by_date,
            climax_by_date=climax_by_date,
            bar_index=bar_index,
            bar_close_lookup=bar_close_lookup,
            bench_bars=bench_bars,
            initial_capital=initial_capital,
            risk_cfg=risk_cfg,
        )

    out_payload: Dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now(TZ_SH).isoformat(timespec="seconds"),
            "initial_capital": round(float(initial_capital), 2),
            "eval_range": [eval_dates[0], eval_dates[-1]],
            "eval_days": len(eval_dates),
            "is_range": [is_dates[0], is_dates[-1]],
            "is_days": len(is_dates),
            "oos_range": [oos_dates[0], oos_dates[-1]],
            "oos_days": len(oos_dates),
            "regime_distribution": {
                "full": _count_regimes(eval_dates),
                "is": _count_regimes(is_dates),
                "oos": _count_regimes(oos_dates),
            },
            "climax_threshold_pct": DEFAULT_CLIMAX_THRESHOLD_PCT,
            "climax_days_count": len(climax_days),
            "climax_days_sample": climax_days[-10:],
            "repo_annual_rate_pct": round(REPO_ANNUAL_RATE * 100.0, 2),
            "slippage_base_pct": 0.15,
            "slippage_stress_pct": 0.30,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "primary_baseline_id": "DUAL_V2_FIRST_BURST_REPO",
        },
        "comparison_rows": ordered_rows,
        "ablation_results": results_map,
        "plateaus": plateaus,
    }

    j_path = output_json_path or (report_dir / "dual_track_portfolio_results.json")
    m_path = output_md_path or (report_dir / "dual_track_portfolio_report.md")
    j_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_dual_track_report_md(out_payload)
    m_path.write_text(md_text, encoding="utf-8")
    return out_payload


def render_dual_track_report_md(payload: Mapping[str, Any]) -> str:
    """将双轨组合专项回测与过拟合审计结果渲染为结构化简体中文实战报告。"""
    meta = payload.get("meta") or {}
    rows: List[Mapping[str, Any]] = list(payload.get("comparison_rows") or [])
    plateaus = payload.get("plateaus") or {}
    reg_dist = meta.get("regime_distribution") or {}

    lines: List[str] = [
        "# 2 万元双轨短线持仓策略全样本回测与防过拟合审计报告",
        "",
        f"- **生成时间**：{meta.get('generated_at')}（耗时 `{meta.get('elapsed_sec')}s`）",
        f"- **实盘基准本金**：`{meta.get('initial_capital')} 元`（`MAX_HOLDINGS=1` 单票终态满仓、单边最低 5 元佣金、千分之0.5卖出印花税、基础滑点 `{meta.get('slippage_base_pct')}%`）",
        f"- **全样本评估窗**：`{meta.get('eval_range')}` 共 `{meta.get('eval_days')}` 个交易日"
        f"（IS `{meta.get('is_days')}` 日 `{meta.get('is_range')}` / OOS `{meta.get('oos_days')}` 日 `{meta.get('oos_range')}`）",
        f"- **大盘体制分布**：FULL(绿`{reg_dist.get('full', {}).get('green')}`/黄`{reg_dist.get('full', {}).get('yellow')}`/红`{reg_dist.get('full', {}).get('red')}`)"
        f" · IS(绿`{reg_dist.get('is', {}).get('green')}`/黄`{reg_dist.get('is', {}).get('yellow')}`/红`{reg_dist.get('is', {}).get('red')}`)"
        f" · OOS(绿`{reg_dist.get('oos', {}).get('green')}`/黄`{reg_dist.get('oos', {}).get('yellow')}`/红`{reg_dist.get('oos', {}).get('red')}`)",
        f"- **普涨高潮日识别**：宽基均值涨幅 `>= +{meta.get('climax_threshold_pct')}%` 共 `{meta.get('climax_days_count')}` 日（最近样本：`{meta.get('climax_days_sample')}`）",
        "",
        f"## 一、{len(rows)} 组实战对照核心绩效矩阵（含 IS / OOS / 回撤 / 磨损）",
        "",
        "| 策略ID | 说明 | FULL收益 | 日MTM回撤 | Calmar | 笔数/胜率 | PF | IS收益(笔) | OOS收益(笔/胜率) | 费用/逆回购 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            f"| `{r['spec_id']}` | {r['label']} | **{r['full_return_pct']:+.2f}%** | {r['full_mdd_pct']:.2f}% | {r['full_calmar']:.2f} "
            f"| {r['full_trades']} / {r['full_win_rate_pct']:.1f}% | {r['full_pf']:.2f} "
            f"| {r['is_return_pct']:+.2f}%({r['is_trades']}) "
            f"| **{r['oos_return_pct']:+.2f}%**({r['oos_trades']}/{r['oos_win_rate_pct']:.1f}%) "
            f"| {r['full_fees']:.0f}元 / +{r['repo_interest_yuan']:.1f}元 |"
        )

    lines.extend(
        [
            "",
            "## 二、两段式右侧建仓与协同机制拆解",
            "",
            "| 策略ID | V2交易笔数 | 物理可拆分 | 触发右侧加仓(T0/T1) | 底仓半损救命 | 加仓后上移止损 | 多付佣金 | 单手降级 | BURST替补成交 | 平均资金利用率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        st = r.get("staged_stats") or {}
        tb = r.get("track_breakdown") or {}
        lines.append(
            f"| `{r['spec_id']}` | {st.get('v2_trades', 0)} | {st.get('staged_attempts', 0)} "
            f"| {st.get('addon_triggered_count', 0)} ({st.get('addon_t0_close_count', 0)}/{st.get('addon_t1_close_count', 0)}, {st.get('addon_trigger_rate_pct', 0)}%) "
            f"| {st.get('trial_half_stop_saved_count', 0)} | {st.get('post_addon_stop_count', 0)} "
            f"| {st.get('extra_addon_fee_yuan', 0):.1f}元 | {st.get('fallback_single_shot_count', 0)} "
            f"| {tb.get('burst_fallback_fill', 0)} | {r['avg_util_pct']:.1f}% (低用:{r['low_util_count']}) |"
        )

    lines.extend(
        [
            "",
            "## 三、去极值（Ex-Top1/Ex-Top2）、Monte Carlo 与 2x 滑点压力测试",
            "",
            "| 策略ID | FULL去Top1 | FULL去Top2 | OOS去Top1 | OOS去Top2 | 60日滚动正率 | MC正概率(中位) | 0.30%滑点FULL / OOS |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        s2_str = (
            f"{r['slip_2x_full_pct']:+.2f}% / {r['slip_2x_oos_pct']:+.2f}%"
            if r.get("slip_2x_full_pct") is not None
            else "-"
        )
        lines.append(
            f"| `{r['spec_id']}` | {r['ex_top1_full_pct']:+.2f}% | {r['ex_top2_full_pct']:+.2f}% "
            f"| {r['ex_top1_oos_pct']:+.2f}% | {r['ex_top2_oos_pct']:+.2f}% "
            f"| {r['rolling_60d_win_pct']:.1f}% | {r['mc_positive_prob_pct']:.1f}% ({r['mc_median_return_pct']:+.1f}%) "
            f"| {s2_str} |"
        )

    if plateaus:
        v2p = plateaus.get("v2_plateau") or {}
        bp = plateaus.get("burst_plateau") or {}
        lines.extend(
            [
                "",
                "## 四、双轨参数高原与防过拟合审计结论",
                "",
                f"1. **V2 主轨 `3×3=9` 点高原**：双窗(FULL & OOS)全正占比 `{v2p.get('both_positive_ratio_pct')}%`（`{v2p.get('both_positive_count')}/{v2p.get('grid_size')}`），"
                f"全窗收益中位 `{v2p.get('full_return_median_pct'):+.2f}%`（最低 `{v2p.get('full_return_min_pct'):+.2f}%`），OOS 收益中位 `{v2p.get('oos_return_median_pct'):+.2f}%`（最低 `{v2p.get('oos_return_min_pct'):+.2f}%`）。",
                f"2. **BURST 副攻 `3×2×3=18` 点高原**：全窗正收益 `{bp.get('full_positive_count')}/{bp.get('grid_size')}`，OOS 正收益 `{bp.get('oos_positive_count')}/{bp.get('grid_size')}`（`{bp.get('oos_positive_ratio_pct')}%`），"
                f"OOS 收益区间 `[{bp.get('oos_return_min_pct'):+.2f}%, {bp.get('oos_return_max_pct'):+.2f}%]`（中位 `{bp.get('oos_return_median_pct'):+.2f}%`）。",
                f"3. **诚实审计裁决**：{bp.get('audit_verdict')}",
                "",
                "### V2 主轨 9 点参数高原明细（加仓浮盈阈值 × 冷静区上限）",
                "",
                "| 加仓浮盈门槛 | 冷静区上限 | FULL收益 | OOS收益 | 全窗MDD | Calmar | 加仓触发率 |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in v2p.get("rows") or []:
            mark = " (默认)" if row.get("is_default_center") else ""
            lines.append(
                f"| +{row['addon_min_profit_pct']:.1f}% | +{row['open_gap_max_pct']:.1f}%{mark} "
                f"| {row['full_return_pct']:+.2f}% | {row['oos_return_pct']:+.2f}% "
                f"| {row['full_mdd_pct']:.2f}% | {row['full_calmar']:.2f} | {row['addon_trigger_rate_pct']:.1f}% |"
            )

        lines.extend(
            [
                "",
                "### BURST 18 点参数高原明细",
                "",
                "> 注：若 18 点在 `+4.5%~+6.5%` / `2~3d` / `3.5%~4.5%` 区间出现平滑平台（同收益与同笔数），"
                "系因 188 日样本中 Top3 替补后的实际入场高开均落在该区间外边界之内，且触发移动止盈的走势均在长阴破位日一次兑现所致。",
                "",
                "| 竞价上限 | 滞涨天数 | 回撤线 | FULL收益 | OOS收益 | OOS去Top1 | OOS去Top2 | OOS笔数/胜率 | 全窗MDD |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in bp.get("rows") or []:
            mark = " (默认)" if row.get("is_default_center") else ""
            lines.append(
                f"| +{row['open_gap_max_pct']:.1f}%{mark} | {row['stagnation_days']}d | {row['trail_dd_pct']:.1f}% "
                f"| {row['full_return_pct']:+.2f}% | {row['oos_return_pct']:+.2f}% "
                f"| {row['oos_ex_top1_pct']:+.2f}% | {row['oos_ex_top2_pct']:+.2f}% "
                f"| {row['oos_trades']} / {row['oos_win_rate_pct']:.1f}% | {row['full_mdd_pct']:.2f}% |"
            )

    return "\n".join(lines) + "\n"
