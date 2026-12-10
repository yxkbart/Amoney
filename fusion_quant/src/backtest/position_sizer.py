"""2 万元主板小资金单票满仓手数测算与真实交易摩擦成本计算模块（Phase 2/3/4 统一复用）。"""

from __future__ import annotations

from typing import Dict, Literal

from pydantic import BaseModel, Field

from src.config import SmallCapRiskConfig

# 仓位利用率半仓警戒线（低于 75% 时需在输出表与看板显性标注）
LOW_UTILIZATION_THRESHOLD = 0.75


class PositionPlan(BaseModel):
    """单票满仓买入手数、资金利用率与往返保本涨幅测算结果。"""

    shares: int = Field(default=0, ge=0, description="可买股数（100 股整数倍；单手超出本金则为 0）")
    lots: int = Field(default=0, ge=0, description="可买手数（shares // 100）")
    buy_amount: float = Field(default=0.0, ge=0.0, description="股票买入成交金额（元）")
    buy_fee: float = Field(default=0.0, ge=0.0, description="买方真实摩擦费（最低 5 元佣金 + 过户费）")
    capital_utilization_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="资金利用率小数比例 (buy_amount + buy_fee) / account_capital",
    )
    roundtrip_breakeven_pct: float = Field(
        default=0.0,
        ge=0.0,
        description="覆盖双边最低 5 元佣金 + 双边过户费 + 卖出印花税的最小往返保本涨幅（小数比例）",
    )
    low_utilization_warning: bool = Field(
        default=False,
        description="是否触发仓位利用率偏低警戒（0 < capital_utilization_pct < 0.75）",
    )


def calc_buy_fee(buy_amount: float, risk_cfg: SmallCapRiskConfig) -> float:
    """计算买方真实费用：max(成交额 × 佣金率, 最低佣金 5 元) + 成交额 × 过户费率。"""
    if buy_amount <= 0.0:
        return 0.0
    commission = max(buy_amount * risk_cfg.commission_rate, risk_cfg.min_commission)
    transfer_fee = buy_amount * risk_cfg.transfer_fee_rate
    return round(commission + transfer_fee, 4)


def calc_sell_fee(sell_amount: float, risk_cfg: SmallCapRiskConfig) -> float:
    """计算卖方真实费用：max(成交额 × 佣金率, 最低佣金 5 元) + 卖出印花税 + 过户费。"""
    if sell_amount <= 0.0:
        return 0.0
    commission = max(sell_amount * risk_cfg.commission_rate, risk_cfg.min_commission)
    stamp_duty = sell_amount * risk_cfg.stamp_duty_rate
    transfer_fee = sell_amount * risk_cfg.transfer_fee_rate
    return round(commission + stamp_duty + transfer_fee, 4)


def apply_execution_slippage(
    raw_price: float,
    side: str,
    slippage_pct: float = 0.0015,
    *,
    limit_up_price: float | None = None,
    limit_down_price: float | None = None,
) -> float:
    """
    对模拟成交价格叠加单边执行滑点，并在给定涨跌停边界时严格钳位在 A 股涨跌停价内。

    参数：
        raw_price: 原始撮合参考价（如 T+1 开盘价、止损触发价或收盘价）。
        side: 交易方向，"buy" 表示买入加价，"sell" 表示卖出减价。
        slippage_pct: 单边滑点比例（小数，默认 0.0015 即 0.15%）。
        limit_up_price: 可选当日涨停价上限（>0 时，若原始价未超涨停价则买入滑点后不超过涨停价）。
        limit_down_price: 可选当日跌停价下限（>0 时，若原始价未破跌停价则卖出滑点后不低于跌停价）。
    """
    px = float(raw_price or 0.0)
    slip = float(slippage_pct or 0.0)
    if px <= 0.0 or slip <= 0.0:
        return round(px, 2)

    side_norm = str(side or "").strip().lower()
    if side_norm == "buy":
        slipped = round(px * (1.0 + slip), 2)
        if limit_up_price is not None and float(limit_up_price) > 0.0:
            lu_raw = float(limit_up_price)
            lu_rounded = round(lu_raw, 2)
            if px <= lu_raw + 1e-9:
                slipped = min(slipped, lu_rounded)
        return slipped

    if side_norm == "sell":
        slipped = round(px * (1.0 - slip), 2)
        if limit_down_price is not None and float(limit_down_price) > 0.0:
            ld_raw = float(limit_down_price)
            ld_rounded = round(ld_raw, 2)
            if px >= ld_raw - 1e-9:
                slipped = max(slipped, ld_rounded)
        return slipped

    raise ValueError(f"不支持的滑点方向: {side}，允许值: buy / sell")


def _calc_roundtrip_breakeven_pct(buy_amount: float, buy_fee: float, risk_cfg: SmallCapRiskConfig) -> float:
    """精确求解卖出净回笼恰好等于买入总支出（buy_amount + buy_fee）时所需的最小涨幅小数比例。"""
    if buy_amount <= 0.0:
        return 0.0
    total_cost = buy_amount + buy_fee
    r_c = risk_cfg.commission_rate
    r_s = risk_cfg.stamp_duty_rate
    r_t = risk_cfg.transfer_fee_rate
    min_c = risk_cfg.min_commission

    # 情形 1：卖出佣金命中单边最低 5 元门槛（S * r_c <= min_c）
    denom_min = max(1.0 - r_s - r_t, 1e-9)
    sell_if_min = (total_cost + min_c) / denom_min

    # 情形 2：卖出佣金按比例计收（S * r_c > min_c）
    denom_prop = max(1.0 - r_c - r_s - r_t, 1e-9)
    sell_if_prop = total_cost / denom_prop

    # 实际有效卖方净回笼对应的保本卖出金额为两者较大值（因实际佣金 = max(S*r_c, min_c)）
    breakeven_sell = max(sell_if_min, sell_if_prop)
    return round(max(0.0, (breakeven_sell - buy_amount) / buy_amount), 6)


def calculate_single_stock_position(
    price: float,
    risk_cfg: SmallCapRiskConfig | None = None,
) -> PositionPlan:
    """
    按 2 万元单票满仓规则测算可买整手数、买方摩擦费、资金利用率与最小保本涨幅。

    边界保障：
    - 若单手（100 股）买入金额 + 买方手续费 > account_capital，或 price <= 0，返回 shares=0；
    - 严禁透支 account_capital；
    - 当 0 < capital_utilization_pct < 0.75 时自动打标 low_utilization_warning=True。
    """
    cfg = risk_cfg or SmallCapRiskConfig()
    px = float(price or 0.0)
    if px <= 0.0 or cfg.account_capital <= 0.0:
        return PositionPlan()

    lot_cost = px * 100.0
    max_lots = int(cfg.account_capital // lot_cost)
    if max_lots <= 0:
        return PositionPlan()

    # 从最大理论整手数向下校验含买方手续费后是否超出本金
    chosen_lots = 0
    chosen_buy_amount = 0.0
    chosen_buy_fee = 0.0
    for lots in range(max_lots, 0, -1):
        amt = round(lots * 100 * px, 2)
        fee = calc_buy_fee(amt, cfg)
        if amt + fee <= cfg.account_capital + 1e-9:
            chosen_lots = lots
            chosen_buy_amount = amt
            chosen_buy_fee = fee
            break

    if chosen_lots <= 0:
        return PositionPlan()

    shares = chosen_lots * 100
    util = round(min(1.0, (chosen_buy_amount + chosen_buy_fee) / cfg.account_capital), 4)
    be_pct = _calc_roundtrip_breakeven_pct(chosen_buy_amount, chosen_buy_fee, cfg)

    return PositionPlan(
        shares=shares,
        lots=chosen_lots,
        buy_amount=round(chosen_buy_amount, 2),
        buy_fee=round(chosen_buy_fee, 2),
        capital_utilization_pct=util,
        roundtrip_breakeven_pct=be_pct,
        low_utilization_warning=(0.0 < util < LOW_UTILIZATION_THRESHOLD),
    )


class StagedPositionPlan(BaseModel):
    """2 万元主板单票终态满仓下的两段式右侧建仓精确测算结果（严禁亏损补仓）。"""

    mode: Literal["two_stage_right_side", "single_shot"] = Field(
        default="two_stage_right_side",
        description="实际执行建仓模式：two_stage_right_side 或 single_shot",
    )
    can_split: bool = Field(default=False, description="按当前股价与资金是否物理可拆为 >=2 笔（每笔>=100股）")
    fallback_single_shot: bool = Field(
        default=False,
        description="是否因仅够买 1 手（或上涨后剩余现金不足第 2 手）而自动降级为单笔模式",
    )
    entry_price: float = Field(default=0.0, ge=0.0, description="首笔底仓参考买入价（元）")
    addon_ref_price: float = Field(default=0.0, ge=0.0, description="第二笔右侧确认加仓参考价（元）")
    initial_ratio_target: float = Field(default=0.50, ge=0.0, le=1.0, description="配置的底仓目标比例")
    initial_ratio_actual: float = Field(default=0.0, ge=0.0, le=1.0, description="整手对齐后的实际底仓股数占比")
    initial_shares: int = Field(default=0, ge=0, description="第一笔底仓试错股数（100 股整数倍）")
    initial_lots: int = Field(default=0, ge=0, description="第一笔底仓手数")
    initial_amount: float = Field(default=0.0, ge=0.0, description="第一笔底仓成交金额（元）")
    initial_buy_fee: float = Field(default=0.0, ge=0.0, description="第一笔买方摩擦费（元）")
    addon_shares: int = Field(default=0, ge=0, description="第二笔右侧确认加仓股数（100 股整数倍）")
    addon_lots: int = Field(default=0, ge=0, description="第二笔右侧加仓手数")
    addon_amount: float = Field(default=0.0, ge=0.0, description="第二笔右侧加仓预计金额（元）")
    addon_buy_fee: float = Field(default=0.0, ge=0.0, description="第二笔买方摩擦费（元）")
    total_target_shares: int = Field(default=0, ge=0, description="两段合计目标终态满仓股数")
    total_target_lots: int = Field(default=0, ge=0, description="两段合计目标终态手数")
    total_buy_amount: float = Field(default=0.0, ge=0.0, description="两段合计预计买入金额（元）")
    total_buy_fee: float = Field(default=0.0, ge=0.0, description="两段买方合计摩擦费（元）")
    estimated_sell_fee: float = Field(default=0.0, ge=0.0, description="一次性卖出预估摩擦费（元）")
    total_roundtrip_fee: float = Field(default=0.0, ge=0.0, description="两笔买+一笔卖合计往返费用（元）")
    extra_fee_vs_single_shot: float = Field(
        default=0.0, ge=0.0, description="相较一次性满仓多消耗的额外买方佣金（元，通常约 5 元）"
    )
    roundtrip_breakeven_pct: float = Field(default=0.0, ge=0.0, description="两段建仓整体含费保本涨幅（小数）")
    capital_utilization_pct: float = Field(default=0.0, ge=0.0, le=1.0, description="终态总资金利用率（小数）")
    trial_stop_loss_price: float = Field(default=0.0, ge=0.0, description="底仓试错期机械硬止损价（-5%）")
    trial_max_loss_yuan: float = Field(default=0.0, ge=0.0, description="仅底仓触发硬止损时的最大亏损（含往返费，元）")
    trial_max_loss_pct_asset: float = Field(
        default=0.0, ge=0.0, description="仅底仓触发硬止损占总本金亏损比例（小数）"
    )
    post_addon_avg_cost: float = Field(default=0.0, ge=0.0, description="两笔成交后的综合持仓均价（元）")
    post_addon_stop_price: float = Field(
        default=0.0, ge=0.0, description="右侧加仓成交后立刻上移的综合硬止损价（max(底仓成本, 综合成本×0.97)）"
    )
    addon_min_profit_pct: float = Field(default=0.015, ge=0.0, description="触发右侧加仓所需的底仓最小浮盈比例")
    addon_max_window_days: int = Field(default=1, ge=0, description="允许加仓的最晚窗口天数（1=T+0尾盘至T+1）")
    note: str = Field(default="", description="中文执行提示与降级说明")


def calculate_staged_position_plan(
    price: float,
    risk_cfg: SmallCapRiskConfig | None = None,
    *,
    stop_loss_price: float | None = None,
    addon_price: float | None = None,
) -> StagedPositionPlan:
    """
    测算 2 万元主板单票终态满仓模式下的「两段式右侧建仓」手数、费用与上移止损方案：
    1. 仅当可买总手数 >= 2 手（约股价 <= 95 元）时物理拆分为「底仓试错 + 右侧确认加仓」；
    2. 若仅够买 1 手（95~155 元），自动标记 fallback_single_shot=True 降级单笔严控；
    3. 严禁透支 account_capital，且按右侧浮盈价预留第 2 笔买入佣金与价差空间。
    """
    cfg = risk_cfg or SmallCapRiskConfig()
    px = float(price or 0.0)
    full_plan = calculate_single_stock_position(px, cfg)
    if full_plan.shares < 100 or px <= 0.0:
        return StagedPositionPlan(
            mode="single_shot",
            can_split=False,
            fallback_single_shot=False,
            entry_price=round(max(px, 0.0), 3),
            initial_ratio_target=float(cfg.initial_tranche_ratio),
            addon_min_profit_pct=float(cfg.addon_min_profit_pct),
            addon_max_window_days=int(cfg.addon_max_window_days),
            note=f"当前可用资金 {cfg.account_capital:.2f} 元不足买入 1 手（100 股），无法建仓。",
        )

    eff_stop = (
        round(float(stop_loss_price), 2)
        if stop_loss_price is not None and 0.0 < float(stop_loss_price) < px
        else round(px * (1.0 + cfg.hard_stop_loss_pct), 2)
    )
    single_sell_fee = round(calc_sell_fee(full_plan.buy_amount, cfg), 2)
    single_roundtrip_fee = round(full_plan.buy_fee + single_sell_fee, 2)

    # 情形 1：显式配置单笔模式，或仅够买 1 手物理不可拆分
    if cfg.entry_sizing_mode == "single_shot" or full_plan.lots < 2:
        is_fallback = cfg.entry_sizing_mode == "two_stage_right_side" and full_plan.lots == 1
        trial_sell_fee = round(calc_sell_fee(eff_stop * full_plan.shares, cfg), 2)
        trial_loss = round(max(0.0, (px - eff_stop) * full_plan.shares) + full_plan.buy_fee + trial_sell_fee, 2)
        note = (
            f"⚠️ 当前资金仅够买 1 手（100 股，约 {full_plan.buy_amount:.0f} 元），物理无法分批，"
            "已自动降级为单笔极严控入场或放弃。"
            if is_fallback
            else f"单笔满仓模式：计划买入 {full_plan.shares} 股（{full_plan.lots} 手）。"
        )
        return StagedPositionPlan(
            mode="single_shot",
            can_split=False,
            fallback_single_shot=is_fallback,
            entry_price=round(px, 3),
            addon_ref_price=round(px, 3),
            initial_ratio_target=float(cfg.initial_tranche_ratio),
            initial_ratio_actual=1.0,
            initial_shares=full_plan.shares,
            initial_lots=full_plan.lots,
            initial_amount=full_plan.buy_amount,
            initial_buy_fee=full_plan.buy_fee,
            addon_shares=0,
            addon_lots=0,
            addon_amount=0.0,
            addon_buy_fee=0.0,
            total_target_shares=full_plan.shares,
            total_target_lots=full_plan.lots,
            total_buy_amount=full_plan.buy_amount,
            total_buy_fee=full_plan.buy_fee,
            estimated_sell_fee=single_sell_fee,
            total_roundtrip_fee=single_roundtrip_fee,
            extra_fee_vs_single_shot=0.0,
            roundtrip_breakeven_pct=full_plan.roundtrip_breakeven_pct,
            capital_utilization_pct=full_plan.capital_utilization_pct,
            trial_stop_loss_price=eff_stop,
            trial_max_loss_yuan=trial_loss,
            trial_max_loss_pct_asset=round(trial_loss / max(cfg.account_capital, 1.0), 4),
            post_addon_avg_cost=round(px, 3),
            post_addon_stop_price=eff_stop,
            addon_min_profit_pct=float(cfg.addon_min_profit_pct),
            addon_max_window_days=int(cfg.addon_max_window_days),
            note=note,
        )

    # 情形 2：两段式右侧建仓（底仓向下取整且至少 1 手、至多 total_lots - 1 手，确保试错仓位可控）
    initial_lots = max(1, min(full_plan.lots - 1, int(full_plan.lots * float(cfg.initial_tranche_ratio) + 1e-9)))
    initial_shares = initial_lots * 100
    initial_amount = round(initial_shares * px, 2)
    initial_buy_fee = round(calc_buy_fee(initial_amount, cfg), 2)

    eff_addon_px = (
        round(float(addon_price), 2)
        if addon_price is not None and float(addon_price) > 0.0
        else round(px * (1.0 + float(cfg.addon_min_profit_pct)), 2)
    )
    remaining_cash = max(0.0, float(cfg.account_capital) - initial_amount - initial_buy_fee)
    addon_lots_cap = full_plan.lots - initial_lots

    addon_lots = 0
    addon_amount = 0.0
    addon_buy_fee = 0.0
    for cand_lots in range(addon_lots_cap, 0, -1):
        amt = round(cand_lots * 100 * eff_addon_px, 2)
        fee = round(calc_buy_fee(amt, cfg), 2)
        if amt + fee <= remaining_cash + 1e-9:
            addon_lots = cand_lots
            addon_amount = amt
            addon_buy_fee = fee
            break

    # 若股价卡在临界点（如 98 元买 2 手，上涨 +1.5% 后剩余现金不足第 2 手），降级提示
    if addon_lots <= 0:
        trial_sell_fee = round(calc_sell_fee(eff_stop * full_plan.shares, cfg), 2)
        trial_loss = round(max(0.0, (px - eff_stop) * full_plan.shares) + full_plan.buy_fee + trial_sell_fee, 2)
        return StagedPositionPlan(
            mode="single_shot",
            can_split=False,
            fallback_single_shot=True,
            entry_price=round(px, 3),
            addon_ref_price=eff_addon_px,
            initial_ratio_target=float(cfg.initial_tranche_ratio),
            initial_ratio_actual=1.0,
            initial_shares=full_plan.shares,
            initial_lots=full_plan.lots,
            initial_amount=full_plan.buy_amount,
            initial_buy_fee=full_plan.buy_fee,
            addon_shares=0,
            addon_lots=0,
            addon_amount=0.0,
            addon_buy_fee=0.0,
            total_target_shares=full_plan.shares,
            total_target_lots=full_plan.lots,
            total_buy_amount=full_plan.buy_amount,
            total_buy_fee=full_plan.buy_fee,
            estimated_sell_fee=single_sell_fee,
            total_roundtrip_fee=single_roundtrip_fee,
            extra_fee_vs_single_shot=0.0,
            roundtrip_breakeven_pct=full_plan.roundtrip_breakeven_pct,
            capital_utilization_pct=full_plan.capital_utilization_pct,
            trial_stop_loss_price=eff_stop,
            trial_max_loss_yuan=trial_loss,
            trial_max_loss_pct_asset=round(trial_loss / max(cfg.account_capital, 1.0), 4),
            post_addon_avg_cost=round(px, 3),
            post_addon_stop_price=eff_stop,
            addon_min_profit_pct=float(cfg.addon_min_profit_pct),
            addon_max_window_days=int(cfg.addon_max_window_days),
            note="⚠️ 股价卡在 2 手资金上限临界区，按右侧浮盈价预留第 2 手空间不足，自动降级为单笔严控。",
        )

    addon_shares = addon_lots * 100
    total_lots = initial_lots + addon_lots
    total_shares = total_lots * 100
    total_buy_amount = round(initial_amount + addon_amount, 2)
    total_buy_fee = round(initial_buy_fee + addon_buy_fee, 2)
    est_sell_fee = round(calc_sell_fee(total_buy_amount, cfg), 2)
    total_roundtrip_fee = round(total_buy_fee + est_sell_fee, 2)
    extra_fee = round(max(0.0, total_buy_fee - full_plan.buy_fee), 2)
    be_pct = _calc_roundtrip_breakeven_pct(total_buy_amount, total_buy_fee, cfg)
    util = round(min(1.0, (total_buy_amount + total_buy_fee) / float(cfg.account_capital)), 4)

    trial_sell_fee = round(calc_sell_fee(eff_stop * initial_shares, cfg), 2)
    trial_loss = round(max(0.0, (px - eff_stop) * initial_shares) + initial_buy_fee + trial_sell_fee, 2)
    post_avg_cost = round(total_buy_amount / max(total_shares, 1), 3)
    # 加仓成交后立即上移综合止损：底仓成本保本线与综合均价 -3% 取更高者（确保不高于综合均价）
    post_stop_raw = max(px, post_avg_cost * (1.0 + float(cfg.post_addon_stop_pct)))
    post_stop = round(min(post_stop_raw, post_avg_cost), 2)

    return StagedPositionPlan(
        mode="two_stage_right_side",
        can_split=True,
        fallback_single_shot=False,
        entry_price=round(px, 3),
        addon_ref_price=eff_addon_px,
        initial_ratio_target=float(cfg.initial_tranche_ratio),
        initial_ratio_actual=round(initial_shares / max(total_shares, 1), 4),
        initial_shares=initial_shares,
        initial_lots=initial_lots,
        initial_amount=initial_amount,
        initial_buy_fee=initial_buy_fee,
        addon_shares=addon_shares,
        addon_lots=addon_lots,
        addon_amount=addon_amount,
        addon_buy_fee=addon_buy_fee,
        total_target_shares=total_shares,
        total_target_lots=total_lots,
        total_buy_amount=total_buy_amount,
        total_buy_fee=total_buy_fee,
        estimated_sell_fee=est_sell_fee,
        total_roundtrip_fee=total_roundtrip_fee,
        extra_fee_vs_single_shot=extra_fee,
        roundtrip_breakeven_pct=be_pct,
        capital_utilization_pct=util,
        trial_stop_loss_price=eff_stop,
        trial_max_loss_yuan=trial_loss,
        trial_max_loss_pct_asset=round(trial_loss / max(cfg.account_capital, 1.0), 4),
        post_addon_avg_cost=post_avg_cost,
        post_addon_stop_price=post_stop,
        addon_min_profit_pct=float(cfg.addon_min_profit_pct),
        addon_max_window_days=int(cfg.addon_max_window_days),
        note=(
            f"两段式右侧建仓：第1笔底仓 {initial_shares} 股(约{initial_amount:.0f}元)试错，"
            f"确认浮盈>={cfg.addon_min_profit_pct * 100:.1f}%且右侧突破后加仓 {addon_shares} 股至满仓，"
            f"加仓后综合止损上移至 {post_stop:.2f} 元（严禁亏损补仓）。"
        ),
    )


def calculate_net_trade_return(
    entry_price: float,
    exit_price: float,
    risk_cfg: SmallCapRiskConfig | None = None,
    shares: int | None = None,
) -> Dict[str, float]:
    """
    严格扣除双边最低 5 元佣金、双边过户费（0.001%）与卖出单边印花税（0.05%）核算单笔真实净收益。

    返回字段（收益率均为小数比例，例如 0.052 表示 +5.2%）：
    - shares: 实际成交股数
    - buy_amount / sell_amount: 买卖成交金额（元）
    - buy_fee / sell_fee / total_fees: 买方费用、卖方费用与合计摩擦费（元）
    - gross_return_pct: 扣费前毛收益率（小数）
    - net_pnl: 扣费后真实净盈亏（元）
    - net_return_pct: 扣费后真实净收益率（小数，以买入总支出 buy_amount + buy_fee 为分母）
    """
    cfg = risk_cfg or SmallCapRiskConfig()
    e_px = float(entry_price or 0.0)
    x_px = float(exit_price or 0.0)
    if e_px <= 0.0 or x_px <= 0.0:
        return {
            "shares": 0.0,
            "buy_amount": 0.0,
            "sell_amount": 0.0,
            "buy_fee": 0.0,
            "sell_fee": 0.0,
            "total_fees": 0.0,
            "gross_return_pct": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
        }

    if shares is None:
        plan = calculate_single_stock_position(e_px, cfg)
        qty = plan.shares
    else:
        qty = max(0, int(shares))

    if qty <= 0:
        return {
            "shares": 0.0,
            "buy_amount": 0.0,
            "sell_amount": 0.0,
            "buy_fee": 0.0,
            "sell_fee": 0.0,
            "total_fees": 0.0,
            "gross_return_pct": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
        }

    buy_amount = round(qty * e_px, 2)
    sell_amount = round(qty * x_px, 2)
    buy_fee = round(calc_buy_fee(buy_amount, cfg), 2)
    sell_fee = round(calc_sell_fee(sell_amount, cfg), 2)
    total_fees = round(buy_fee + sell_fee, 2)

    gross_return = (x_px - e_px) / e_px
    total_cost = buy_amount + buy_fee
    net_proceeds = sell_amount - sell_fee
    net_pnl = round(net_proceeds - total_cost, 2)
    net_return = net_pnl / total_cost if total_cost > 0.0 else 0.0

    return {
        "shares": float(qty),
        "buy_amount": buy_amount,
        "sell_amount": sell_amount,
        "buy_fee": buy_fee,
        "sell_fee": sell_fee,
        "total_fees": total_fees,
        "gross_return_pct": round(gross_return, 6),
        "net_pnl": net_pnl,
        "net_return_pct": round(net_return, 6),
    }
