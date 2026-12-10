"""独立反量化打板观察雷达胜率自证回测引擎（严格遵循 A 股 T+1 卖出与滑点/跌停顺延规则）。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import AppSettings, get_settings
from src.data.storage import ParquetDuckDBStore

from .evaluator import (
    _apply_sell_slippage,
    _find_next_tradable_sell_open_with_prev,
    is_one_word_limit_down,
    is_one_word_limit_up,
)
from .limit_up_backtest import (
    LimitUpEntrySpec,
    LimitUpExitSpec,
    simulate_limit_up_trade,
)
from .position_sizer import (
    apply_execution_slippage,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from .repository import RecommendationRepository

TZ_SH = timezone(timedelta(hours=8))

DEFAULT_LIMIT_UP_HORIZONS = (1, 2, 3)

VETOED_CONTROL_NOTE = (
    "VETOED_CONTROL 对照组样本受 src/factors/limit_up.py vetoed_samples[:20] "
    "单日最多采样 20 只的截断上限约束，仅作黄金模型（M1+/M1/M2/M3/M4/M5）与雷区样本的相对胜率对照参考。"
)


def parse_limit_up_model_groups(is_gold: bool, models_hit: Sequence[str] | None) -> List[str]:
    """
    解析打板信号归属的模型分组：
    - is_gold 为 False 时一律归入 VETOED_CONTROL 对照组；
    - 黄金池严格先匹配 "M1+" 再匹配 "M1"，避免 M1+ 误归入 M1；
    - 同股同时命中多个模型时计入全部对应分组。
    """
    if not is_gold:
        return ["VETOED_CONTROL"]

    groups: List[str] = []
    seen: set[str] = set()
    for raw_label in models_hit or ():
        text = str(raw_label or "").strip().upper()
        if not text:
            continue
        matched: str | None = None
        if "M1+" in text:
            matched = "M1+"
        elif "M1" in text:
            matched = "M1"
        elif "M2" in text:
            matched = "M2"
        elif "M3" in text:
            matched = "M3"
        elif "M4" in text:
            matched = "M4"
        elif "M5" in text:
            matched = "M5"
        if matched and matched not in seen:
            seen.add(matched)
            groups.append(matched)
    return groups or ["OTHER_GOLD"]


def _summarize_limit_up_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总一组打板回测明细的扣费净胜率、开盘溢价、可卖出窗口冲高溢价与核按钮率。"""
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
            "avg_open_gap_pct": None,
            "avg_max_intraday_premium_pct": None,
            "nuclear_drop_count": 0,
            "nuclear_drop_rate_pct": None,
            "avg_total_fees": None,
            "max_loss_pct": None,
        }

    net_rets = np.asarray([float(r["stock_return_pct"]) for r in evaluated], dtype=np.float64)
    gross_rets = np.asarray(
        [
            float(r["gross_return_pct"]) if r.get("gross_return_pct") is not None else float(r["stock_return_pct"])
            for r in evaluated
        ],
        dtype=np.float64,
    )
    open_gaps = np.asarray(
        [float(r["open_gap_pct"]) for r in evaluated if r.get("open_gap_pct") is not None],
        dtype=np.float64,
    )
    max_prems = np.asarray(
        [float(r["max_intraday_premium_pct"]) for r in evaluated if r.get("max_intraday_premium_pct") is not None],
        dtype=np.float64,
    )
    fees_arr = np.asarray(
        [float(r["total_fees"]) for r in evaluated if r.get("total_fees") is not None],
        dtype=np.float64,
    )
    wins = sum(1 for r in evaluated if r.get("is_win"))
    nuclear_cnt = sum(1 for r in evaluated if r.get("is_nuclear_drop"))

    return {
        "total_records": total,
        "evaluated_count": len(evaluated),
        "pending_count": pending,
        "untradable_limit_up_count": untradable,
        "unaffordable_count": unaffordable,
        "missing_data_count": missing,
        "avg_return_pct": round(float(np.mean(net_rets)), 3),
        "avg_gross_return_pct": round(float(np.mean(gross_rets)), 3),
        "median_return_pct": round(float(np.median(net_rets)), 3),
        "win_rate_pct": round(wins / len(evaluated) * 100.0, 2),
        "avg_open_gap_pct": round(float(np.mean(open_gaps)), 3) if open_gaps.size > 0 else None,
        "avg_max_intraday_premium_pct": round(float(np.mean(max_prems)), 3) if max_prems.size > 0 else None,
        "nuclear_drop_count": nuclear_cnt,
        "nuclear_drop_rate_pct": round(nuclear_cnt / len(evaluated) * 100.0, 2),
        "avg_total_fees": round(float(np.mean(fees_arr)), 2) if fees_arr.size > 0 else None,
        "max_loss_pct": round(float(np.min(net_rets)), 3),
    }


def _resolve_signal_gap_range(
    model_groups: Sequence[str],
    use_calm_gap: bool = True,
) -> Tuple[float, float] | None:
    """根据信号命中的黄金模型解析 T+1 集合竞价冷静区间（对照组或关闭时放行非一字开盘）。"""
    if not use_calm_gap or "VETOED_CONTROL" in model_groups:
        return (-10.5, 9.49)
    if any(g in model_groups for g in ("M1+", "M1", "M4", "M5")):
        return (1.0, 6.0)
    if "M2" in model_groups:
        return (-1.0, 9.49)
    if "M3" in model_groups:
        return (0.0, 6.0)
    return (-1.5, 6.0)


def _summarize_confirm_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总真实打板确认轨（E1 扫板买入 + X1 炸板次日开盘止损/连板首断板卖出）的绩效统计。"""
    total = len(rows)
    evaluated = [r for r in rows if r.get("status") == "evaluated"]
    pending = sum(1 for r in rows if r.get("status") == "pending_future_bars")
    untradable = sum(
        1
        for r in rows
        if r.get("status") in ("untradable_limit_up", "untradable_open_limit", "untradable_suspended")
    )
    skipped_gap = sum(1 for r in rows if r.get("status") == "skipped_open_gap")
    skipped_no_touch = sum(1 for r in rows if r.get("status") == "skipped_no_limit_touch")
    unaffordable = sum(1 for r in rows if r.get("status") == "unaffordable_capital")
    missing = total - len(evaluated) - pending - untradable - skipped_gap - skipped_no_touch - unaffordable

    if not evaluated:
        return {
            "total_records": total,
            "evaluated_count": 0,
            "pending_count": pending,
            "untradable_count": untradable,
            "skipped_open_gap_count": skipped_gap,
            "skipped_no_limit_touch_count": skipped_no_touch,
            "unaffordable_count": unaffordable,
            "missing_data_count": missing,
            "seal_count": 0,
            "seal_rate_pct": None,
            "zhaban_count": 0,
            "zhaban_rate_pct": None,
            "win_rate_pct": None,
            "avg_return_pct": None,
            "avg_gross_return_pct": None,
            "median_return_pct": None,
            "payoff_ratio": None,
            "profit_factor": None,
            "avg_hold_days": None,
            "avg_open_gap_pct": None,
            "avg_total_fees": None,
            "max_loss_pct": None,
            "nuclear_drop_count": 0,
            "nuclear_drop_rate_pct": None,
        }

    net_rets = np.asarray([float(r["stock_return_pct"]) for r in evaluated], dtype=np.float64)
    gross_rets = np.asarray(
        [
            float(r["gross_return_pct"]) if r.get("gross_return_pct") is not None else float(r["stock_return_pct"])
            for r in evaluated
        ],
        dtype=np.float64,
    )
    open_gaps = np.asarray(
        [float(r["open_gap_pct"]) for r in evaluated if r.get("open_gap_pct") is not None],
        dtype=np.float64,
    )
    fees_arr = np.asarray(
        [float(r["total_fees"]) for r in evaluated if r.get("total_fees") is not None],
        dtype=np.float64,
    )
    hold_arr = np.asarray(
        [float(r["hold_days"]) for r in evaluated if r.get("hold_days") is not None],
        dtype=np.float64,
    )

    wins_arr = [float(r["stock_return_pct"]) for r in evaluated if r.get("is_win")]
    losses_arr = [float(r["stock_return_pct"]) for r in evaluated if not r.get("is_win")]
    sum_win_pnl = sum(float(r["net_pnl"]) for r in evaluated if float(r.get("net_pnl") or 0.0) > 0.0)
    sum_loss_pnl = abs(sum(float(r["net_pnl"]) for r in evaluated if float(r.get("net_pnl") or 0.0) <= 0.0))

    avg_w = float(np.mean(wins_arr)) if wins_arr else 0.0
    avg_l = float(np.mean(losses_arr)) if losses_arr else 0.0
    payoff = round(avg_w / abs(avg_l), 2) if avg_l < -1e-9 else (None if avg_w <= 0 else 999.0)
    pf = round(sum_win_pnl / sum_loss_pnl, 2) if sum_loss_pnl > 1e-6 else (None if sum_win_pnl <= 0 else 999.0)

    seal_cnt = sum(1 for r in evaluated if r.get("t1_sealed"))
    zhaban_cnt = len(evaluated) - seal_cnt
    nuclear_cnt = sum(1 for r in evaluated if r.get("is_nuclear_drop"))

    return {
        "total_records": total,
        "evaluated_count": len(evaluated),
        "pending_count": pending,
        "untradable_count": untradable,
        "skipped_open_gap_count": skipped_gap,
        "skipped_no_limit_touch_count": skipped_no_touch,
        "unaffordable_count": unaffordable,
        "missing_data_count": missing,
        "seal_count": seal_cnt,
        "seal_rate_pct": round(seal_cnt / len(evaluated) * 100.0, 2),
        "zhaban_count": zhaban_cnt,
        "zhaban_rate_pct": round(zhaban_cnt / len(evaluated) * 100.0, 2),
        "win_rate_pct": round(len(wins_arr) / len(evaluated) * 100.0, 2),
        "avg_return_pct": round(float(np.mean(net_rets)), 3),
        "avg_gross_return_pct": round(float(np.mean(gross_rets)), 3),
        "median_return_pct": round(float(np.median(net_rets)), 3),
        "payoff_ratio": payoff,
        "profit_factor": pf,
        "avg_hold_days": round(float(np.mean(hold_arr)), 2) if hold_arr.size > 0 else None,
        "avg_open_gap_pct": round(float(np.mean(open_gaps)), 3) if open_gaps.size > 0 else None,
        "avg_total_fees": round(float(np.mean(fees_arr)), 2) if fees_arr.size > 0 else None,
        "max_loss_pct": round(float(np.min(net_rets)), 3),
        "nuclear_drop_count": nuclear_cnt,
        "nuclear_drop_rate_pct": round(nuclear_cnt / len(evaluated) * 100.0, 2),
    }


def _load_walk_forward_benchmark(data_store_dir: Path) -> Dict[str, Any] | None:
    """只读读取本地离线 186 日全主板 Walk-Forward 消融结果轻量化摘要，供看板长期参照。"""
    wf_dir = Path(data_store_dir) / "walk_forward_reports"
    lu_path = wf_dir / "limit_up_backtest_results.json"
    if not lu_path.exists():
        return None
    try:
        raw = json.loads(lu_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    meta = raw.get("meta") or {}
    ab = raw.get("ablation_results") or {}
    pick_ids = (
        "LU_B0",
        "LU_B1",
        "LU_B2",
        "LU_M1",
        "LU_M1_GREEN",
        "LU_M2_PROXY",
        "LU_M3",
        "LU_M4",
        "LU_M5_LOW_SURGE",
        "LU_GOLD",
        "LU_V2_TURN_CAP",
        "LU_GOLD_V2",
        "LU_SHORT_X3_GOLD",
        "LU_BURST_RELAY_RED",
        "LU_BURST_RELAY_HOT",
        "LU_BURST_RELAY_E2_OPEN",
        "LU_BURST_RELAY_GREEN",
        "LU_GOLD_E2_OPEN",
        "LU_GOLD_T3",
    )
    rows: List[Dict[str, Any]] = []
    for sp_id in pick_ids:
        it = ab.get(sp_id)
        if not it:
            continue
        f = it.get("full") or {}
        ir = it.get("is_independent") or {}
        or_ = it.get("oos_independent") or {}
        cs = it.get("cross_section_full") or {}
        mc = it.get("monte_carlo") or {}
        rows.append(
            {
                "spec_id": sp_id,
                "label": it.get("label", sp_id),
                "is_ret_pct": ir.get("total_return_pct"),
                "oos_ret_pct": or_.get("total_return_pct"),
                "full_ret_pct": f.get("total_return_pct"),
                "daily_mtm_mdd_pct": f.get("daily_mtm_mdd_pct"),
                "win_rate_pct": f.get("win_rate_pct"),
                "profit_factor": f.get("profit_factor"),
                "executed_trades": f.get("executed_trades"),
                "seal_rate_pct": f.get("seal_rate_pct"),
                "mc_positive_prob_pct": mc.get("positive_prob_pct"),
                "cs_signals": cs.get("total_signals"),
                "cs_evaluated": cs.get("evaluated_trades"),
                "cs_avg_return_pct": cs.get("avg_return_pct"),
            }
        )

    v2_ref: Dict[str, Any] | None = None
    v2_path = wf_dir / "strategy_v2_results.json"
    if v2_path.exists():
        try:
            v2_raw = json.loads(v2_path.read_text(encoding="utf-8"))
            v2_9 = (v2_raw.get("ablation_results") or {}).get("V2_9")
            if v2_9:
                vf = v2_9.get("full") or {}
                vir = v2_9.get("is_independent") or {}
                vor = v2_9.get("oos_independent") or {}
                v2_ref = {
                    "spec_id": "V2_TREND",
                    "label": "生产主力: V2趋势低换手 + 固定T+3(-5%) + 红灯空仓",
                    "eval_range": (v2_raw.get("meta") or {}).get("eval_range"),
                    "is_ret_pct": vir.get("total_return_pct"),
                    "oos_ret_pct": vor.get("total_return_pct"),
                    "full_ret_pct": vf.get("total_return_pct"),
                    "daily_mtm_mdd_pct": vf.get("daily_mtm_mdd_pct"),
                    "win_rate_pct": vf.get("win_rate_pct"),
                    "profit_factor": vf.get("profit_factor"),
                    "executed_trades": vf.get("executed_trades"),
                }
        except Exception:
            v2_ref = None

    return {
        "available": bool(rows),
        "eval_range": meta.get("eval_range"),
        "eval_dates_count": meta.get("eval_dates_count"),
        "total_limit_up_samples": meta.get("total_limit_up_samples"),
        "account_capital": meta.get("account_capital"),
        "rows": rows,
        "v2_trend_ref": v2_ref,
    }


def evaluate_limit_up_signals(
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    settings: AppSettings | None = None,
    horizons: Sequence[int] = DEFAULT_LIMIT_UP_HORIZONS,
    start_date: str | None = None,
    end_date: str | None = None,
    slippage_pct: float | None = None,
    save_evals: bool = True,
    use_calm_gap: bool = True,
    include_walk_forward_benchmark: bool = True,
) -> Dict[str, Any]:
    """
    对 SQLite 独立表 limit_up_signals 中的历史打板信号执行双轨胜率自证回测：
    1. 固定周期轨（T+1/T+2/T+3，兼容历史 SQLite 评估表）：T+1 open 买入并按固定期收盘兑现；
    2. 真实打板确认轨（E1+X1，看板自证主升级）：严格按模型专属竞价冷静区过滤 + 次日盘中摸板
       按涨停价买入 + 剔除一字与开盘封板 + 当日炸板 T+2 开盘止损 + 封死连板持有至首次断板收盘兑现；
    3. 按 2 万元满仓规则核算手数、双边最低 5 元佣金 + 印花税 + 过户费与一字跌停顺延；
    4. 按模型分组汇总（先匹配 M1+ 再匹配 M1，is_gold=0 归 VETOED_CONTROL），并可附带离线 186 日长期基准。
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()
    rcfg = cfg.small_cap_risk
    if slippage_pct is not None:
        rcfg = rcfg.model_copy(update={"slippage_pct": float(slippage_pct)})
    eff_slip = float(rcfg.slippage_pct)

    horizon_list = sorted({int(h) for h in horizons if int(h) > 0})
    repo = repository or RecommendationRepository(cfg.sqlite_path)
    p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)

    wf_benchmark = (
        _load_walk_forward_benchmark(cfg.data_store_dir) if include_walk_forward_benchmark else None
    )

    signals = repo.list_limit_up_signals(start_date=start_date, end_date=end_date)
    if not signals:
        empty_by_h = {f"T+{h}": _summarize_limit_up_rows([]) for h in horizon_list}
        empty_confirm = _summarize_confirm_rows([])
        return {
            "horizons": horizon_list,
            "slippage_pct": eff_slip,
            "use_calm_gap": bool(use_calm_gap),
            "small_cap_risk": rcfg.model_dump(),
            "signal_count": 0,
            "gold_signal_count": 0,
            "vetoed_control_count": 0,
            "vetoed_control_note": VETOED_CONTROL_NOTE,
            "by_horizon": empty_by_h,
            "by_pool": {
                "gold": {f"T+{h}": _summarize_limit_up_rows([]) for h in horizon_list},
                "vetoed_control": {f"T+{h}": _summarize_limit_up_rows([]) for h in horizon_list},
            },
            "by_model": {},
            "details": [],
            "confirm_summary": {
                "all": empty_confirm,
                "gold": empty_confirm,
                "vetoed_control": empty_confirm,
            },
            "by_model_confirm": {},
            "confirm_details": [],
            "walk_forward_benchmark": wf_benchmark,
        }

    symbols = sorted({str(s["symbol"]) for s in signals})
    min_sig_date = min(str(s["trade_date"]) for s in signals)
    query_start = (datetime.strptime(min_sig_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
    bars_df = p_store.query_daily_bars(symbols=symbols, start_date=query_start, include_turnover_rate=False)

    stock_groups: Dict[str, List[Dict[str, Any]]] = {}
    market_dates_set: set[str] = set()
    if not bars_df.empty:
        for sym, grp in bars_df.groupby("symbol", sort=False):
            rows_s = []
            for row in grp.itertuples(index=False):
                dt_s = pd.Timestamp(row.dt).strftime("%Y-%m-%d")
                market_dates_set.add(dt_s)
                rows_s.append(
                    {
                        "dt": dt_s,
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close),
                    }
                )
            stock_groups[str(sym)] = rows_s

    ordered_mkt_dates = sorted(market_dates_set)
    next_mkt_map = {
        ordered_mkt_dates[i]: ordered_mkt_dates[i + 1]
        for i in range(len(ordered_mkt_dates) - 1)
    }

    now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
    eval_rows: List[Dict[str, Any]] = []
    confirm_rows: List[Dict[str, Any]] = []
    confirm_entry_cfg = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
    confirm_exit_cfg = LimitUpExitSpec(exit_mode="break_board", break_board_price_mode="close")

    for sig in signals:
        sig_id = int(sig["id"])
        sym = str(sig["symbol"])
        t0_date = str(sig["trade_date"])
        is_gold = bool(sig["is_gold"])
        models_hit = list(sig.get("models_hit") or [])
        model_groups = parse_limit_up_model_groups(is_gold, models_hit)

        bars = stock_groups.get(sym, [])
        prior_or_eq = [b for b in bars if b["dt"] <= t0_date]
        future_bars = [b for b in bars if b["dt"] > t0_date]
        t0_close = float(prior_or_eq[-1]["close"]) if prior_or_eq else float(sig.get("close_price") or 0.0)

        t1_limit_up = False
        open_gap_pct: float | None = None
        is_nuclear_drop: bool | None = None
        entry_date: str | None = None
        entry_price: float | None = None
        pos_plan = None

        if future_bars and t0_close > 0.0:
            b1 = future_bars[0]
            entry_date = str(b1["dt"])
            open_gap_pct = round((float(b1["open"]) - t0_close) / t0_close * 100.0, 3)
            t1_limit_up = is_one_word_limit_up(
                t0_close=t0_close,
                t1_open=b1["open"],
                t1_high=b1["high"],
                t1_low=b1["low"],
                t1_close=b1["close"],
            )
            is_nuclear_drop = ((float(b1["close"]) - t0_close) / t0_close) <= (-0.07 + 1e-9)
            if not t1_limit_up:
                buy_lu = round(t0_close * 1.10, 2)
                entry_price = apply_execution_slippage(
                    float(b1["open"]),
                    "buy",
                    eff_slip,
                    limit_up_price=buy_lu,
                )
                pos_plan = calculate_single_stock_position(entry_price, rcfg)

        # 并行评估真实打板确认轨（E1 扫板买入 + X1 炸板次日开盘止损/连板首断板卖出）
        c_row: Dict[str, Any] = {
            "signal_id": sig_id,
            "trade_date": t0_date,
            "symbol": sym,
            "stock_name": str(sig.get("stock_name") or sym),
            "is_gold": is_gold,
            "models_hit": models_hit,
            "model_groups": model_groups,
            "board_cnt": int(sig.get("board_cnt") or 1),
            "status": "",
            "entry_date": None,
            "entry_price": None,
            "exit_date": None,
            "exit_price": None,
            "hold_days": None,
            "planned_shares": None,
            "total_fees": None,
            "gross_return_pct": None,
            "net_pnl": None,
            "stock_return_pct": None,
            "open_gap_pct": open_gap_pct,
            "t1_sealed": None,
            "is_win": None,
            "is_nuclear_drop": is_nuclear_drop,
            "exit_reason": "",
            "note": "",
        }
        if not bars:
            c_row["status"] = "missing_stock_bars"
            c_row["note"] = "本地 Parquet 缺少该股日线数据"
        else:
            nxt_mkt_dt = next_mkt_map.get(t0_date)
            if nxt_mkt_dt is None and future_bars:
                nxt_mkt_dt = str(future_bars[0]["dt"])
            gap_rng = _resolve_signal_gap_range(model_groups, use_calm_gap=use_calm_gap)
            c_sim = simulate_limit_up_trade(
                future_bars=future_bars,
                t0_close=t0_close,
                next_market_date=nxt_mkt_dt,
                risk_cfg=rcfg,
                entry_cfg=confirm_entry_cfg,
                exit_cfg=confirm_exit_cfg,
                open_gap_range_pct=gap_rng,
            )
            c_row.update(
                {
                    "status": str(c_sim.get("status") or ""),
                    "entry_date": c_sim.get("entry_date"),
                    "entry_price": c_sim.get("entry_price"),
                    "exit_date": c_sim.get("exit_date"),
                    "exit_price": c_sim.get("exit_price"),
                    "hold_days": c_sim.get("hold_days"),
                    "planned_shares": c_sim.get("planned_shares"),
                    "total_fees": c_sim.get("total_fees"),
                    "gross_return_pct": c_sim.get("gross_return_pct"),
                    "net_pnl": c_sim.get("net_pnl"),
                    "stock_return_pct": c_sim.get("stock_return_pct"),
                    "open_gap_pct": c_sim.get("open_gap_pct", open_gap_pct),
                    "t1_sealed": c_sim.get("t1_sealed"),
                    "is_win": c_sim.get("is_win"),
                    "exit_reason": str(c_sim.get("exit_reason") or ""),
                    "note": str(c_sim.get("note") or ""),
                }
            )
        confirm_rows.append(c_row)

        for h in horizon_list:
            row: Dict[str, Any] = {
                "signal_id": sig_id,
                "trade_date": t0_date,
                "symbol": sym,
                "stock_name": str(sig.get("stock_name") or sym),
                "is_gold": is_gold,
                "models_hit": models_hit,
                "model_groups": model_groups,
                "horizon_days": h,
                "status": "",
                "entry_date": entry_date,
                "entry_price": round(entry_price, 4) if entry_price is not None else None,
                "exit_date": None,
                "exit_price": None,
                "planned_shares": None,
                "total_fees": None,
                "gross_return_pct": None,
                "net_pnl": None,
                "stock_return_pct": None,
                "open_gap_pct": open_gap_pct,
                "max_intraday_premium_pct": None,
                "is_win": None,
                "is_nuclear_drop": is_nuclear_drop,
                "exit_reason": "",
                "note": "",
                "evaluated_at": now_iso,
            }

            if not bars:
                row["status"] = "missing_stock_bars"
                row["note"] = "本地 Parquet 缺少该股日线数据"
                eval_rows.append(row)
                continue

            if not future_bars:
                row["status"] = "pending_future_bars"
                row["note"] = f"尚无晚于 {t0_date} 的次交易日行情"
                eval_rows.append(row)
                continue

            b1 = future_bars[0]
            if t1_limit_up:
                row["status"] = "untradable_limit_up"
                row["entry_price"] = round(float(b1["open"]), 4)
                row["note"] = f"次日 {b1['dt']} 一字涨停不可成交，跳过"
                eval_rows.append(row)
                continue

            if entry_price is None or pos_plan is None or pos_plan.shares < 100:
                row["status"] = "unaffordable_capital"
                row["planned_shares"] = 0
                row["note"] = f"入场价 {entry_price or 0.0:.2f} 买 1 手超出 {rcfg.account_capital:.0f} 元本金"
                eval_rows.append(row)
                continue

            if len(future_bars) < h:
                row["status"] = "pending_future_bars"
                row["planned_shares"] = pos_plan.shares
                row["note"] = f"已走完 {len(future_bars)}/{h} 个交易日，等待满期"
                eval_rows.append(row)
                continue

            row["planned_shares"] = pos_plan.shares

            if h == 1:
                # A 股 T+1 买入当日不可卖出：按 T+1 收盘算账面绩效，冲高溢价取 T+1 最高价
                exit_date = str(b1["dt"])
                exit_price = _apply_sell_slippage(float(b1["close"]), t0_close, eff_slip)
                max_high = float(b1["high"])
                exit_reason = "t1_mark_to_close"
                note = ""
            else:
                # T+2 / T+3 真正可卖出周期：可兑现冲高溢价严格仅统计 future_bars[1:h]
                sell_window = future_bars[1:h]
                max_high = max(float(b["high"]) for b in sell_window)

                end_idx = h - 1
                exit_bar = future_bars[end_idx]
                prev_end_c = float(future_bars[end_idx - 1]["close"])
                if is_one_word_limit_down(
                    prev_close=prev_end_c,
                    bar_open=exit_bar["open"],
                    bar_high=exit_bar["high"],
                    bar_low=exit_bar["low"],
                    bar_close=exit_bar["close"],
                ):
                    d_dt, d_px, d_prev_c = _find_next_tradable_sell_open_with_prev(
                        future_bars=future_bars,
                        start_idx=end_idx + 1,
                        prev_close_at_start=float(exit_bar["close"]),
                    )
                    if d_dt is None or d_px is None or d_prev_c is None:
                        row["status"] = "pending_future_bars"
                        row["exit_reason"] = "pending_limit_down_open"
                        row["note"] = f"到期日 {exit_bar['dt']} 一字跌停无法卖出，等待开板"
                        eval_rows.append(row)
                        continue
                    exit_date = d_dt
                    exit_price = _apply_sell_slippage(d_px, d_prev_c, eff_slip)
                    exit_reason = "horizon_limit_down_delayed"
                    note = f"到期日 {exit_bar['dt']} 一字跌停，顺延至 {d_dt} 开盘含滑点 {exit_price:.2f} 卖出"
                else:
                    exit_date = str(exit_bar["dt"])
                    exit_price = _apply_sell_slippage(float(exit_bar["close"]), prev_end_c, eff_slip)
                    exit_reason = "horizon_close"
                    note = ""

            trade_res = calculate_net_trade_return(
                entry_price=entry_price,
                exit_price=exit_price,
                risk_cfg=rcfg,
                shares=pos_plan.shares,
            )
            net_ret_pct = round(float(trade_res["net_return_pct"]) * 100.0, 3)
            gross_ret_pct = round(float(trade_res["gross_return_pct"]) * 100.0, 3)
            max_prem_pct = round((max_high - entry_price) / max(entry_price, 1e-9) * 100.0, 3)

            row["status"] = "evaluated"
            row["exit_date"] = exit_date
            row["exit_price"] = round(exit_price, 4)
            row["total_fees"] = round(float(trade_res["total_fees"]), 2)
            row["gross_return_pct"] = gross_ret_pct
            row["net_pnl"] = round(float(trade_res["net_pnl"]), 2)
            row["stock_return_pct"] = net_ret_pct
            row["max_intraday_premium_pct"] = max_prem_pct
            row["is_win"] = net_ret_pct > 0.0
            row["exit_reason"] = exit_reason
            row["note"] = note
            eval_rows.append(row)

    if save_evals and eval_rows:
        repo.upsert_limit_up_evals(eval_rows)

    by_horizon = {
        f"T+{h}": _summarize_limit_up_rows([r for r in eval_rows if r["horizon_days"] == h])
        for h in horizon_list
    }
    by_pool = {
        "gold": {
            f"T+{h}": _summarize_limit_up_rows(
                [r for r in eval_rows if r["is_gold"] and r["horizon_days"] == h]
            )
            for h in horizon_list
        },
        "vetoed_control": {
            f"T+{h}": _summarize_limit_up_rows(
                [r for r in eval_rows if (not r["is_gold"]) and r["horizon_days"] == h]
            )
            for h in horizon_list
        },
    }

    # 按模型分组汇总（同股命中多个模型时计入所有对应分组）
    model_order = ["M1+", "M1", "M2", "M3", "M4", "OTHER_GOLD", "VETOED_CONTROL"]
    present_models = {m for r in eval_rows for m in r["model_groups"]}
    ordered_models = [m for m in model_order if m in present_models] + sorted(present_models - set(model_order))
    by_model: Dict[str, Dict[str, Any]] = {}
    for m_key in ordered_models:
        by_model[m_key] = {
            f"T+{h}": _summarize_limit_up_rows(
                [r for r in eval_rows if m_key in r["model_groups"] and r["horizon_days"] == h]
            )
            for h in horizon_list
        }

    confirm_summary = {
        "all": _summarize_confirm_rows(confirm_rows),
        "gold": _summarize_confirm_rows([r for r in confirm_rows if r["is_gold"]]),
        "vetoed_control": _summarize_confirm_rows([r for r in confirm_rows if not r["is_gold"]]),
    }
    by_model_confirm: Dict[str, Any] = {
        m_key: _summarize_confirm_rows([r for r in confirm_rows if m_key in r["model_groups"]])
        for m_key in ordered_models
    }

    return {
        "horizons": horizon_list,
        "slippage_pct": eff_slip,
        "use_calm_gap": bool(use_calm_gap),
        "small_cap_risk": rcfg.model_dump(),
        "signal_count": len(signals),
        "gold_signal_count": sum(1 for s in signals if s["is_gold"]),
        "vetoed_control_count": sum(1 for s in signals if not s["is_gold"]),
        "vetoed_control_note": VETOED_CONTROL_NOTE,
        "by_horizon": by_horizon,
        "by_pool": by_pool,
        "by_model": by_model,
        "details": eval_rows,
        "confirm_summary": confirm_summary,
        "by_model_confirm": by_model_confirm,
        "confirm_details": confirm_rows,
        "walk_forward_benchmark": wf_benchmark,
    }
