"""MAX_HOLDINGS=1 复利单槽位资金曲线与互斥交收模拟引擎（含 Top 1 踏空不顺延铁律）。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.config import SmallCapRiskConfig

from .position_sizer import calculate_net_trade_return, calculate_single_stock_position

# 合格多头评级排序权重（仅允许强烈看多与谨慎看多参与单槽位实战）
_ELIGIBLE_UMP_STATUSES = frozenset({"pass", "downgrade"})
_RATING_RANK: Dict[str, int] = {
    "强烈看多": 2,
    "谨慎看多": 1,
}
# Top 1 次日不可成交/放弃/买不起的状态集合（一律空仓跳过，严禁顺延 Top 2）
_UNTRADABLE_STATUSES = frozenset(
    {
        "untradable_limit_up",
        "skipped_open_gap",
        "unaffordable_capital",
    }
)


def _extract_t1_plan(rec: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """兼容从 dashboard.t1_plan 或顶层 t1_plan 安全提取次日执行计划。"""
    dashboard = rec.get("dashboard")
    if isinstance(dashboard, Mapping):
        plan = dashboard.get("t1_plan")
        if isinstance(plan, Mapping):
            return plan
    top_plan = rec.get("t1_plan")
    if isinstance(top_plan, Mapping):
        return top_plan
    return None


def _is_eligible_recommendation(rec: Mapping[str, Any]) -> bool:
    """
    判定单条历史推荐是否构成合格满仓买入信号：
    1. ump_status 须为 pass 或 downgrade（veto 严禁入场）；
    2. final_rating 须为 强烈看多 或 谨慎看多；
    3. 若存在 t1_plan，则须满足 position_ratio == 1.0（剔除 watch_only 与违规分仓）。
    """
    ump_status = str(rec.get("ump_status") or "").strip().lower()
    if ump_status not in _ELIGIBLE_UMP_STATUSES:
        return False

    final_rating = str(rec.get("final_rating") or "").strip()
    if final_rating not in _RATING_RANK:
        return False

    t1_plan = _extract_t1_plan(rec)
    if t1_plan:
        raw_ratio = t1_plan.get("position_ratio")
        try:
            if raw_ratio is None or abs(float(raw_ratio) - 1.0) > 1e-9:
                return False
        except (TypeError, ValueError):
            return False

    return True


def _resolve_rec_id(item: Mapping[str, Any]) -> int | None:
    """统一提取推荐主键 ID（兼容 SQLite 推荐记录的 id 与回测明细的 rec_id）。"""
    raw = item.get("id") if item.get("id") is not None else item.get("rec_id")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _build_detail_lookup(
    rows: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[int, Mapping[str, Any]], Dict[Tuple[str, str], Mapping[str, Any]]]:
    """构建按 rec_id 与 (as_of_date, symbol) 双键索引的回测明细查找表。"""
    by_id: Dict[int, Mapping[str, Any]] = {}
    by_pair: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        rid = _resolve_rec_id(row)
        if rid is not None:
            by_id[rid] = row
        as_of = str(row.get("as_of_date") or "").strip()
        sym = str(row.get("symbol") or "").strip()
        if as_of and sym:
            by_pair[(as_of, sym)] = row
    return by_id, by_pair


def _find_detail(
    rec: Mapping[str, Any],
    by_id: Mapping[int, Mapping[str, Any]],
    by_pair: Mapping[Tuple[str, str], Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """优先按 rec_id 查找明细，缺省时按 (as_of_date, symbol) 回退匹配。"""
    rid = _resolve_rec_id(rec)
    if rid is not None and rid in by_id:
        return by_id[rid]
    pair = (str(rec.get("as_of_date") or "").strip(), str(rec.get("symbol") or "").strip())
    return by_pair.get(pair)


def _daily_top1_sort_key(rec: Mapping[str, Any]) -> Tuple[int, float, str]:
    """同日冲突唯一选股排序键：(rating_rank DESC, quant_score DESC, symbol ASC)。"""
    r_rank = _RATING_RANK.get(str(rec.get("final_rating") or "").strip(), 0)
    try:
        q_score = float(rec.get("quant_score") or 0.0)
    except (TypeError, ValueError):
        q_score = 0.0
    sym = str(rec.get("symbol") or "").strip()
    return (-r_rank, -q_score, sym)


def _simulate_track(
    daily_groups: Sequence[Tuple[str, List[Mapping[str, Any]]]],
    detail_rows: Sequence[Mapping[str, Any]],
    risk_cfg: SmallCapRiskConfig,
) -> Dict[str, Any]:
    """对单条回测轨道（Hybrid 主升或短线固定窗口）执行单槽位互斥交收与真实复利核算。"""
    initial_capital = round(float(risk_cfg.account_capital), 2)
    equity = initial_capital
    peak_equity = initial_capital
    max_drawdown_pct = 0.0

    by_id, by_pair = _build_detail_lookup(detail_rows)

    current_exit_date: str | None = None
    skipped_occupied_count = 0
    skipped_untradable_count = 0
    skipped_other_count = 0
    utilization_samples: List[float] = []
    equity_curve: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []

    for as_of_date, day_candidates in daily_groups:
        # 1. 同日冲突唯一选股：严格按 (rating_rank DESC, quant_score DESC, symbol ASC) 锁定 Top 1
        ordered = sorted(day_candidates, key=_daily_top1_sort_key)
        top1 = ordered[0]

        # 2. 单槽位互斥交收：持仓期间所有 as_of_date < exit_date 的新信号全部跳过；
        #    as_of_date >= exit_date 的盘后新信号次日无缝接力
        if current_exit_date is not None and as_of_date < current_exit_date:
            skipped_occupied_count += 1
            continue

        detail = _find_detail(top1, by_id, by_pair)
        if detail is None:
            skipped_other_count += 1
            continue

        status = str(detail.get("status") or "").strip().lower()
        # 3. Top 1 踏空不顺延铁律：遇涨停买不到/跳空放弃/资金买不起，直接空仓计数，严禁顺延 Top 2
        if status in _UNTRADABLE_STATUSES:
            skipped_untradable_count += 1
            continue

        if status != "evaluated":
            skipped_other_count += 1
            continue

        raw_entry = detail.get("entry_price")
        raw_exit = detail.get("exit_price")
        entry_date = str(detail.get("entry_date") or "").strip()
        exit_date = str(detail.get("exit_date") or "").strip()
        if raw_entry is None or raw_exit is None or not entry_date or not exit_date:
            skipped_other_count += 1
            continue

        entry_price = float(raw_entry)
        exit_price = float(raw_exit)
        if entry_price <= 0.0 or exit_price <= 0.0:
            skipped_other_count += 1
            continue

        # 4. 真实滚存复利重算：基于当前账户权益重新计算整手数、资金利用率与真实摩擦净盈亏
        cur_rcfg = risk_cfg.model_copy(update={"account_capital": equity})
        pos = calculate_single_stock_position(entry_price, cur_rcfg)
        if pos.shares < 100:
            # 复利回撤后当前资金已买不起 1 手，同样按踏空不顺延处理
            skipped_untradable_count += 1
            continue

        trade_res = calculate_net_trade_return(
            entry_price=entry_price,
            exit_price=exit_price,
            risk_cfg=cur_rcfg,
            shares=pos.shares,
        )
        equity_before = equity
        net_pnl = round(float(trade_res["net_pnl"]), 2)
        equity = round(equity_before + net_pnl, 2)
        current_exit_date = exit_date

        peak_equity = max(peak_equity, equity)
        dd_pct = (
            (peak_equity - equity) / peak_equity * 100.0
            if peak_equity > 0.0 and equity < peak_equity
            else 0.0
        )
        max_drawdown_pct = max(max_drawdown_pct, dd_pct)

        util_pct = round(pos.capital_utilization_pct * 100.0, 2)
        utilization_samples.append(util_pct)
        cum_ret_pct = (
            round((equity - initial_capital) / initial_capital * 100.0, 3)
            if initial_capital > 0.0
            else 0.0
        )

        sym = str(top1.get("symbol") or detail.get("symbol") or "").strip()
        trade_record: Dict[str, Any] = {
            "rec_id": _resolve_rec_id(top1),
            "as_of_date": as_of_date,
            "symbol": sym,
            "stock_name": str(top1.get("stock_name") or detail.get("stock_name") or sym),
            "final_rating": str(top1.get("final_rating") or ""),
            "ump_status": str(top1.get("ump_status") or ""),
            "quant_score": round(float(top1.get("quant_score") or 0.0), 2),
            "entry_date": entry_date,
            "entry_price": round(entry_price, 4),
            "exit_date": exit_date,
            "exit_price": round(exit_price, 4),
            "exit_reason": str(detail.get("exit_reason") or ""),
            "equity_before": equity_before,
            "equity_after": equity,
            "shares": int(pos.shares),
            "buy_amount": round(float(trade_res["buy_amount"]), 2),
            "sell_amount": round(float(trade_res["sell_amount"]), 2),
            "total_fees": round(float(trade_res["total_fees"]), 2),
            "gross_return_pct": round(float(trade_res["gross_return_pct"]) * 100.0, 3),
            "net_pnl": net_pnl,
            "net_return_pct": round(float(trade_res["net_return_pct"]) * 100.0, 3),
            "capital_utilization_pct": util_pct,
            "is_win": net_pnl > 0.0,
        }
        trades.append(trade_record)
        equity_curve.append(
            {
                "date": exit_date,
                "equity": equity,
                "cumulative_return_pct": cum_ret_pct,
                "drawdown_pct": round(dd_pct, 3),
                "symbol": sym,
                "trade_net_pnl": net_pnl,
            }
        )

    executed_trades = len(trades)
    win_trades = sum(1 for t in trades if t["is_win"])
    total_net_pnl = round(equity - initial_capital, 2)
    total_return_pct = (
        round(total_net_pnl / initial_capital * 100.0, 3) if initial_capital > 0.0 else 0.0
    )
    max_dd_rounded = round(max_drawdown_pct, 3)
    calmar_ratio = round(total_return_pct / max_dd_rounded, 3) if max_dd_rounded > 0.0 else None
    win_rate_pct = round(win_trades / executed_trades * 100.0, 2) if executed_trades > 0 else None
    avg_util_pct = (
        round(sum(utilization_samples) / len(utilization_samples), 2)
        if utilization_samples
        else None
    )

    return {
        "initial_capital": initial_capital,
        "final_equity": equity,
        "total_return_pct": total_return_pct,
        "total_net_pnl": total_net_pnl,
        "max_drawdown_pct": max_dd_rounded,
        "calmar_ratio": calmar_ratio,
        "executed_trades": executed_trades,
        "win_trades": win_trades,
        "win_rate_pct": win_rate_pct,
        "skipped_occupied_count": skipped_occupied_count,
        "skipped_untradable_count": skipped_untradable_count,
        "skipped_other_count": skipped_other_count,
        "avg_capital_utilization_pct": avg_util_pct,
        "equity_curve": equity_curve,
        "trades": trades,
    }


def simulate_single_slot_portfolio(
    recommendations: Sequence[Dict[str, Any]],
    trend_ride_details: Sequence[Dict[str, Any]],
    horizon_details: Sequence[Dict[str, Any]],
    *,
    risk_cfg: SmallCapRiskConfig,
    short_horizon: int = 3,
    enforce_top1_veto_blocks_day: bool = False,
    momentum_ride_details: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    基于 MAX_HOLDINGS=1 单票满仓硬约束构建真实复利单槽位资金曲线：
    - 仅纳入 ump_status in {pass, downgrade}、final_rating in {强烈看多, 谨慎看多} 且（若有 t1_plan）position_ratio==1.0 的推荐；
    - 当 enforce_top1_veto_blocks_day=True 时，若当日最高 quant_score 的 Top 1 触发 UMP veto / 空仓违规，
      直接执行「Top 1 违规整日空仓绝不顺延跟风股」铁律（计入 skipped_top1_vetoed_days）；
    - 同日多只合格推荐按 (rating_rank DESC, quant_score DESC, symbol ASC) 仅锁定唯一 Top 1；
    - Top 1 踏空（涨停/跳空放弃/买不起）直接空仓，严禁顺延买 Top 2；
    - 持仓期间跳过 as_of_date < exit_date 的新信号，as_of_date >= exit_date 无缝接力；
    - 并列输出固定短线（fixed_short）、收盘版 Hybrid V2（trend_ride）及短线动量（momentum_ride）三轨复利表现。
    """
    all_by_date: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for rec in recommendations or ():
        if not isinstance(rec, Mapping):
            continue
        as_of_date = str(rec.get("as_of_date") or "").strip()
        if as_of_date:
            all_by_date[as_of_date].append(rec)

    by_date: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    eligible_count = 0
    skipped_top1_vetoed_days = 0

    for as_of_date, day_recs in sorted(all_by_date.items(), key=lambda kv: kv[0]):
        if enforce_top1_veto_blocks_day and day_recs:
            raw_top1 = max(
                day_recs,
                key=lambda r: (
                    float(r.get("quant_score") or 0.0),
                    -ord(str(r.get("symbol") or "Z")[0]),
                ),
            )
            if not _is_eligible_recommendation(raw_top1):
                skipped_top1_vetoed_days += 1
                continue

        for rec in day_recs:
            if not _is_eligible_recommendation(rec):
                continue
            by_date[as_of_date].append(rec)
            eligible_count += 1

    daily_groups = sorted(by_date.items(), key=lambda kv: kv[0])
    target_h = int(short_horizon)
    short_rows = [
        row
        for row in (horizon_details or ())
        if isinstance(row, Mapping) and int(row.get("horizon_days") or 0) == target_h
    ]

    mode_raw = str(getattr(risk_cfg, "primary_exit_mode", "fixed_t3")).strip().lower()
    if mode_raw == "fixed_t3":
        primary_track = "fixed_short"
    elif mode_raw == "momentum_ride":
        primary_track = "momentum_ride"
    else:
        primary_track = "trend_ride"

    return {
        "initial_capital": round(float(risk_cfg.account_capital), 2),
        "max_holdings": int(risk_cfg.max_holdings),
        "slippage_pct": float(risk_cfg.slippage_pct),
        "short_horizon": target_h,
        "primary_track": primary_track,
        "enforce_top1_veto_blocks_day": bool(enforce_top1_veto_blocks_day),
        "skipped_top1_vetoed_days": skipped_top1_vetoed_days,
        "eligible_signal_count": eligible_count,
        "signal_days_count": len(daily_groups),
        "tracks": {
            "trend_ride": _simulate_track(daily_groups, trend_ride_details or (), risk_cfg),
            "fixed_short": _simulate_track(daily_groups, short_rows, risk_cfg),
            "momentum_ride": _simulate_track(daily_groups, momentum_ride_details or (), risk_cfg),
        },
    }
