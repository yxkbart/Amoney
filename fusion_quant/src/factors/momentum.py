"""全市场主板横截面动量与 V2_TREND 趋势低换手控盘因子模块（严格按 as_of_date 防未来函数截断）。"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def score_burst_swing_gene(
    *,
    rps_5: float,
    rps_20: float,
    limit_up_count_20d: int = 0,
    big_yang_count_20d: int = 0,
    hit_high_20d: bool = False,
    hit_high_60d: bool = False,
) -> float:
    """
    计算 BURST_SWING 第一维「短线爆发斜率与涨停/大阳股性分」（0~100，35% 权重）：
    - 重点奖励 5 日短线爆发加速（RPS5=0.45 + RPS20=0.25）与近期涨停/实体大阳爆发基因（0.30）；
    - 不对连板高度或刚刚起爆的股票惩罚扣分，直接捕获短线主升/连阳龙头。
    """
    r5 = min(100.0, max(0.0, float(rps_5)))
    r20 = min(100.0, max(0.0, float(rps_20)))
    lu_cnt = int(limit_up_count_20d or 0)
    by_cnt = int(big_yang_count_20d or 0)

    gene_raw = min(55.0, lu_cnt * 24.0) + min(30.0, by_cnt * 13.0)
    if hit_high_60d:
        gene_raw += 15.0
    elif hit_high_20d:
        gene_raw += 9.0
    gene_raw = min(100.0, gene_raw)

    total = r5 * 0.45 + r20 * 0.25 + gene_raw * 0.30
    return round(min(100.0, max(0.0, total)), 2)


def score_burst_swing_flow(
    *,
    pct_chg_1d: float,
    latest_turnover: float,
    close_strength: float,
    vol_ratio_5d: float,
    vol_ratio_5_20: float,
    median_amount_20d: float,
    main_concept: str = "非主线",
    main_net_inflow_3d: float = 0.0,
    hot_bonus_score: float = 0.0,
) -> float:
    """
    计算 BURST_SWING 第二维「当日爆发封板力度 + 活跃换手接力 + 主线共振分」（0~100，30% 权重）：
    - 强奖励实体阳封板/强阳突破（close_strength >= 0.70）、合理放量接力（换手 5%~22%）与主线资金涌入；
    - 严惩高位天量滞涨/长上影诱多出货（>28% 换手或 close_strength < 0.35）。
    """
    pct1d = float(pct_chg_1d or 0.0)
    turn = float(latest_turnover or 0.0)
    cs = float(close_strength or 0.5)
    vr5 = float(vol_ratio_5d or 1.0)
    vr5_20 = float(vol_ratio_5_20 or 1.0)

    # (a) 当日爆发阳线强度（最高 35 分）
    if pct1d >= 9.5 and cs >= 0.85:
        s_day = 35.0
    elif pct1d >= 5.0 and cs >= 0.70:
        s_day = 28.0
    elif pct1d >= 2.0 and cs >= 0.65:
        s_day = 18.0
    else:
        s_day = 6.0

    # (b) 游资/短线活跃换手承接度（最高 25 分：5%~22% 为爆发黄金接力区）
    if 0.05 <= turn <= 0.20:
        s_turn = 25.0
    elif 0.20 < turn <= 0.28:
        s_turn = 14.0
    elif 0.03 <= turn < 0.05:
        s_turn = 12.0
    else:
        s_turn = 0.0

    # (c) 量能启动放大确认（最高 25 分）
    s_vol = 0.0
    if vr5 >= 1.5 and vr5_20 >= 1.25:
        s_vol = 25.0
    elif vr5 >= 1.2 or vr5_20 >= 1.15:
        s_vol = 15.0
    else:
        s_vol = 5.0

    # (d) 主线与在线情绪资金共振（最高 +15，大幅净流出或长上影扣分）
    s_online = 0.0
    if main_concept and main_concept not in ("非主线", "非Top15主线"):
        s_online += 6.0
    if float(hot_bonus_score or 0.0) > 0.0 and pct1d > 0.0:
        s_online += min(6.0, float(hot_bonus_score) * 0.25)
    if float(main_net_inflow_3d or 0.0) != 0.0:
        denom = max(float(median_amount_20d or 0.0) * 3.0, 1e8)
        ratio = float(main_net_inflow_3d) / denom
        if ratio >= 0.04 or main_net_inflow_3d >= 6e7:
            s_online += 6.0
        elif ratio <= -0.06:
            s_online -= 10.0

    penalty = 20.0 if (cs < 0.35 or turn > 0.30) else 0.0
    total = s_day + s_turn + s_vol + s_online - penalty
    return round(min(100.0, max(0.0, total)), 2)


def score_trend_v2_gene(
    rps_20: float,
    rps_60: float,
    limit_up_count_20d: int = 0,
) -> float:
    """
    计算 V2_TREND 第一维「中长期双强趋势基因分」（0~100，35% 权重）：
    严格对齐 Step 2 184 天零缺口 Walk-Forward 胜出公式：
    - 融合 RPS20（0.52）与 RPS60（0.43）双强趋势，对 >=98 轻微封顶避免过度极化；
    - 20 日 1~2 板温和激活基因 +5 分，0 板稳健趋势 +2 分，>=3 板高位连板透支 -5 分。
    """
    eff_rps20 = min(98.0, max(0.0, float(rps_20)))
    eff_rps60 = min(98.0, max(0.0, float(rps_60)))
    lu_cnt = int(limit_up_count_20d or 0)
    lu_adj = 5.0 if lu_cnt in (1, 2) else (2.0 if lu_cnt == 0 else -5.0)
    return round(min(100.0, max(0.0, eff_rps20 * 0.52 + eff_rps60 * 0.43 + lu_adj)), 2)


def score_trend_v2_online_resonance_bonus(
    *,
    latest_turnover: float,
    pct_chg_1d: float,
    close_strength: float,
    main_concept: str = "非主线",
    main_net_inflow_3d: float = 0.0,
    median_amount_20d: float = 0.0,
    hot_bonus_score: float = 0.0,
) -> float:
    """
    计算在线实盘受控共振微调分（[-8.0, +10.0]）：
    - 纯离线/历史回测（无概念、无热榜、无资金流）严格返回 0.0，保证与 Step 2 离线验正 100% 同口径；
    - 当日换手 > 14% 或涨停（>=9.5%）时严禁给予任何正向人气/概念加分，防止高换手情绪股重新污染 Top 1；
    - 仅在健康低换手且非涨停结构内，温和奖励主线概念（+4）、健康热榜（最高 +4）与主力净流入（最高 +4），总正加分封顶 +10。
    """
    turn = float(latest_turnover or 0.0)
    pct1d = float(pct_chg_1d or 0.0)
    cs = float(close_strength or 0.5)

    # 主力大幅净流出始终扣分（最多 -8 分）
    flow_adj = 0.0
    if float(main_net_inflow_3d or 0.0) != 0.0:
        denom = max(float(median_amount_20d or 0.0) * 3.0, 1e8)
        inflow_ratio = float(main_net_inflow_3d) / denom
        if inflow_ratio <= -0.08 or float(main_net_inflow_3d) <= -1.5e8:
            flow_adj = -8.0
        elif inflow_ratio <= -0.03:
            flow_adj = -4.0
        elif turn <= 0.14 and pct1d < 9.5:
            if inflow_ratio >= 0.05 or float(main_net_inflow_3d) >= 8e7:
                flow_adj = 4.0
            elif float(main_net_inflow_3d) > 0.0:
                flow_adj = 2.0

    # 超过 14% 天量换手、当日涨停追高潮或长上影回落一律不给正向在线加成
    if turn > 0.14 or pct1d >= 9.5 or cs < 0.35:
        return round(min(0.0, flow_adj), 2)

    pos_bonus = 0.0
    if main_concept and main_concept not in ("非主线", "非Top15主线"):
        pos_bonus += 4.0
    if float(hot_bonus_score or 0.0) > 0.0 and pct1d > 0.0:
        pos_bonus += min(4.0, float(hot_bonus_score) * 0.18)
    if flow_adj > 0.0:
        pos_bonus += flow_adj
        return round(min(10.0, pos_bonus), 2)
    return round(max(-8.0, min(10.0, pos_bonus + flow_adj)), 2)


def evaluate_v2_contraction_signals(
    *,
    dd_from_20h_pct: float,
    pct_chg_1d: float,
    latest_turnover: float,
    vol_ratio_5d: float,
    close_strength: float,
    atr20_pct: float = 0.0,
    atr_ratio_5_20: float = 1.0,
    atr5_pct_rank_60d: float = 50.0,
    above_ma20: bool = True,
) -> Dict[str, Any]:
    """
    威科夫「缩量回踩蓄势（LPS）」与「ATR 极值收缩蓄势」统一判定真源：
    1. 缩量回踩蓄势：股价处于 20 日高点下方温和回踩区（-7%~-1%）、单日企稳（-3.5%~+1.5% 且收盘强度>=0.35）、
       低换手锁筹（<=10%）且成交量显著萎缩（0.35<=vol_ratio_5d<=0.85），给予 +4~+6 分；
    2. ATR 极值收缩蓄势：基础股性仍活跃（atr20_pct>=2.8%，剔除死水蓝筹）、短周期波幅显著收敛
       （ATR5/ATR20<=0.75 且处于近 60 日底部 25% 分位），且收盘仍站上 MA20 未破位，给予 +4 分；
    3. 双收敛共振加分上限封顶 +8 分，防止压偏 30% 控盘权重。
    """
    dd20 = float(dd_from_20h_pct or 0.0)
    pct1d = float(pct_chg_1d or 0.0)
    turn = float(latest_turnover or 0.0)
    vol_r5 = float(vol_ratio_5d or 1.0)
    cs = float(close_strength or 0.5)
    atr20 = max(0.0, float(atr20_pct or 0.0))
    atr_ratio = float(atr_ratio_5_20 if atr_ratio_5_20 is not None else 1.0)
    atr_rank = float(atr5_pct_rank_60d if atr5_pct_rank_60d is not None else 50.0)

    is_shrink_pullback = bool(
        (-7.0 <= dd20 <= -1.0)
        and (-3.5 <= pct1d <= 1.5)
        and (cs >= 0.35)
        and (0.0 < turn <= 0.10)
        and (0.35 <= vol_r5 <= 0.85)
    )
    lps_bonus = (6.0 if (vol_r5 <= 0.75 and cs >= 0.50) else 4.0) if is_shrink_pullback else 0.0

    is_atr_contraction = bool(
        (atr20 >= 0.028)
        and (0.0 < atr_ratio <= 0.75)
        and (atr_rank <= 25.0)
        and bool(above_ma20)
        and (-8.0 <= dd20 <= 0.0)
        and (pct1d >= -3.0)
        and (cs >= 0.35)
    )
    atr_bonus = 4.0 if is_atr_contraction else 0.0
    contraction_bonus = round(min(8.0, lps_bonus + atr_bonus), 2)

    return {
        "is_shrink_pullback": is_shrink_pullback,
        "is_atr_contraction": is_atr_contraction,
        "lps_bonus": lps_bonus,
        "atr_bonus": atr_bonus,
        "contraction_bonus": contraction_bonus,
    }


def score_trend_v2_control(
    *,
    latest_turnover: float,
    dd_from_20h_pct: float,
    bias_ma5_pct: float,
    pct_chg_1d: float,
    median_amount_20d: float,
    vol_ratio_5d: float,
    close_strength: float,
    main_concept: str = "非主线",
    main_net_inflow_3d: float = 0.0,
    hot_bonus_score: float = 0.0,
    atr20_pct: float = 0.0,
    atr_ratio_5_20: float = 1.0,
    atr5_pct_rank_60d: float = 50.0,
    above_ma20: bool = True,
) -> float:
    """
    计算 V2_TREND 第二维「低换手控盘 + 轻回踩/缩量/ATR收敛蓄势 + 中军流动性 + 受控在线共振分」（0~100，30% 权重）：
    严格对齐 Step 2 离线验正公式，彻底剔除对天量高换手（>14%）与当日涨停的奖励，并融合缩量回踩与 ATR 收缩加分。
    """
    turn = float(latest_turnover or 0.0)
    dd20 = float(dd_from_20h_pct or 0.0)
    bias5 = float(bias_ma5_pct or 0.0)
    pct1d = float(pct_chg_1d or 0.0)
    med_amt = float(median_amount_20d or 0.0)
    vol_r5 = float(vol_ratio_5d or 1.0)
    cs = float(close_strength or 0.5)

    # (a) 换手健康度（最高 32 分，4%~9.5% 黄金控盘区，>14% 归零）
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
    if -2.5 <= pct1d <= 4.5:
        s_pct = 12.0
    elif -4.0 <= pct1d < -2.5 or 4.5 < pct1d <= 6.5:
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
        pct_chg_1d=pct1d,
        latest_turnover=turn,
        vol_ratio_5d=vol_r5,
        close_strength=cs,
        atr20_pct=atr20_pct,
        atr_ratio_5_20=atr_ratio_5_20,
        atr5_pct_rank_60d=atr5_pct_rank_60d,
        above_ma20=above_ma20,
    )
    contraction_bonus = float(contraction["contraction_bonus"])

    # (f) 放量长上影诱多/放量杀跌硬惩罚与天量换手额外惩罚
    penalty = 15.0 if (vol_r5 >= 1.5 and cs < 0.30) else 0.0
    if penalty == 0.0 and vol_r5 >= 1.5 and pct1d <= -2.0:
        penalty = 5.0
    if turn > 0.18:
        penalty += 15.0

    online_bonus = score_trend_v2_online_resonance_bonus(
        latest_turnover=turn,
        pct_chg_1d=pct1d,
        close_strength=cs,
        main_concept=main_concept,
        main_net_inflow_3d=main_net_inflow_3d,
        median_amount_20d=med_amt,
        hot_bonus_score=hot_bonus_score,
    )
    return round(
        min(100.0, max(0.0, s_turn + s_dd + s_bias + s_pct + s_liq + contraction_bonus - penalty + online_bonus)),
        2,
    )


def score_hot_sentiment_bonus(
    hot_rank: int | None = None,
    skyrocket_rank: int | None = None,
    hot_rank_change: int = 0,
    is_new_hot: bool = False,
    is_skyrocket: bool = False,
    pct_chg_1d: float = 0.0,
    close_strength: float = 0.5,
) -> float:
    """
    计算同花顺热股榜与飙升榜人气共振加成（0~22 分，附带反高位派发保护）：
    1. 24 小时热股榜阶梯分：Top 10 (+15) / Top 11~20 (+11) / Top 21~30 (+8)；
    2. 飙升榜或排名爆发（命中飙升榜、首次新进 Top 30 或排名单日跃升 >= 10）：额外 +10（飙升 Top 10 再 +2）；
    3. 反接盘保护：若当日收阴（pct_chg_1d < 0）或长上影回落（close_strength < 0.35），
       人气加分归零防止热榜派发接飞刀；微涨偏弱（0 <= pct < 1.5 且 cs < 0.55）折半。
    """
    has_hot = hot_rank is not None and int(hot_rank) > 0
    has_sky = (skyrocket_rank is not None and int(skyrocket_rank) > 0) or bool(is_skyrocket)
    has_surge = bool(is_new_hot) or int(hot_rank_change or 0) >= 10
    if not (has_hot or has_sky or has_surge):
        return 0.0

    # 反高位派发保护：收阴或长上影不给予人气加分
    if float(pct_chg_1d) < 0.0 or float(close_strength) < 0.35:
        return 0.0

    bonus = 0.0
    if has_hot:
        rk = int(hot_rank)
        if rk <= 10:
            bonus += 15.0
        elif rk <= 20:
            bonus += 11.0
        elif rk <= 30:
            bonus += 8.0

    if has_sky or has_surge:
        bonus += 10.0
        if skyrocket_rank is not None and 0 < int(skyrocket_rank) <= 10:
            bonus += 2.0

    bonus = min(22.0, bonus)
    if float(pct_chg_1d) < 1.5 and float(close_strength) < 0.55:
        bonus *= 0.5
    return round(bonus, 2)


def _calc_atr_compression_metrics(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    零未来函数计算多周期 ATR 波动率及收缩指标：
    返回 (atr20_pct, atr5_pct, atr_ratio_5_20, atr5_pct_rank_60d)。
    - atr20_pct / atr5_pct：近 20 日 / 近 5 日平均真实波幅占最新收盘价小数比例；
    - atr_ratio_5_20：ATR5 / ATR20 收缩比（越小说明短周期波动较中期显著收窄）；
    - atr5_pct_rank_60d：当前 ATR5% 在近 60 日滑动窗口中的百分位（0~100，越小越处于极值压缩状态）。
    """
    n = len(closes)
    if n < 2 or closes[-1] <= 0.0:
        return 0.0, 0.0, 1.0, 50.0

    prev_c = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
    )
    last_c = max(float(closes[-1]), 1e-9)
    atr20_win = tr[-min(len(tr), 20) :]
    atr5_win = tr[-min(len(tr), 5) :]
    atr20_pct = round(float(np.mean(atr20_win)) / last_c, 6) if len(atr20_win) > 0 else 0.0
    atr5_pct = round(float(np.mean(atr5_win)) / last_c, 6) if len(atr5_win) > 0 else 0.0

    if len(tr) >= 10 and atr20_pct > 1e-9:
        atr_ratio = round(atr5_pct / atr20_pct, 4)
    else:
        atr_ratio = 1.0

    # 近 60 日滚动 5 日 ATR% 历史分位（严格使用过去滑窗，无未来函数）
    if len(tr) >= 19 and n >= 20:
        rolling_atr5 = np.convolve(tr, np.full(5, 0.2, dtype=np.float64), mode="valid")
        rolling_atr5_pct = rolling_atr5 / np.maximum(closes[5:], 1e-9)
        tail_hist = rolling_atr5_pct[-min(len(rolling_atr5_pct), 60) :]
        if len(tail_hist) >= 10:
            cur_val = float(tail_hist[-1])
            rank_60d = round(float(np.mean(tail_hist <= cur_val + 1e-12)) * 100.0, 2)
        else:
            rank_60d = 50.0
    else:
        rank_60d = 50.0

    return atr20_pct, atr5_pct, atr_ratio, rank_60d


def _calc_atr_pct(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 20) -> float:
    """计算近 period 个交易日平均真实波幅占当前收盘价比例（小数口径，供归一化 CYQ 使用）。"""
    n = len(closes)
    if n < 2 or closes[-1] <= 0.0:
        return 0.0
    prev_c = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
    )
    win = tr[-min(len(tr), period) :]
    atr = float(np.mean(win)) if len(win) > 0 else 0.0
    return round(atr / max(float(closes[-1]), 1e-9), 6)


def score_flow_resonance(
    vol_ratio_5_20: float,
    vol_ratio_today: float,
    close_strength: float,
    pct_chg_1d: float,
    main_concept: str,
    main_net_inflow_3d: float = 0.0,
    median_amount_20d: float = 0.0,
    hot_rank: int | None = None,
    skyrocket_rank: int | None = None,
    hot_rank_change: int = 0,
    is_new_hot: bool = False,
    is_skyrocket: bool = False,
) -> float:
    """
    计算「量能资金爆发、主线概念与同花顺人气共振」子分（0~100）：
    - 量能突增（5/20 均量比 >= 1.5 或当日量比 >= 1.6）最高 40 分；
    - 收盘强度（close_strength >= 0.55 且当日收涨）最高 25 分；
    - 命中 Top 15 主线领涨概念 +20 分；
    - 命中同花顺热股榜 / 飙升榜人气爆发最高 +22 分（带反派发保护）；
    - 近 3 日主力资金净流入加成最高 +15 分（大幅净流出扣分）；
    - 当日放量但冲高回落长上影（close_strength < 0.35）直接 -25 分硬惩罚。
    """
    # 1. 量能突增分（最高 40 分）
    s_vol = 0.0
    if vol_ratio_5_20 >= 1.8 or vol_ratio_today >= 2.2:
        s_vol = 40.0
    elif vol_ratio_5_20 >= 1.5 or vol_ratio_today >= 1.6:
        s_vol = 34.0
    elif vol_ratio_5_20 >= 1.25 or vol_ratio_today >= 1.3:
        s_vol = 24.0
    elif vol_ratio_5_20 >= 1.0 or vol_ratio_today >= 1.0:
        s_vol = 14.0
    else:
        s_vol = 6.0

    # 2. 收盘强度与当日收涨承接分（最高 25 分）
    s_close = 0.0
    if pct_chg_1d > 0.0:
        if close_strength >= 0.85:
            s_close = 25.0
        elif close_strength >= 0.70:
            s_close = 21.0
        elif close_strength >= 0.55:
            s_close = 16.0
        else:
            s_close = 7.0
    elif pct_chg_1d >= -1.5 and close_strength >= 0.60:
        # 强势分歧洗盘下影承接
        s_close = 12.0
    else:
        s_close = 4.0

    # 3. 命中 Top 15 主线概念（+20 分）
    s_concept = 20.0 if (main_concept and main_concept != "非主线") else 0.0

    # 4. 同花顺热股榜 / 飙升榜人气共振加成（最高 +22 分，带反高位派发保护）
    s_hot = score_hot_sentiment_bonus(
        hot_rank=hot_rank,
        skyrocket_rank=skyrocket_rank,
        hot_rank_change=hot_rank_change,
        is_new_hot=is_new_hot,
        is_skyrocket=is_skyrocket,
        pct_chg_1d=pct_chg_1d,
        close_strength=close_strength,
    )

    # 5. 主力资金净流入加成（最高 +15 分；明显净流出最多 -10 分）
    s_flow = 0.0
    if main_net_inflow_3d != 0.0:
        denom = max(float(median_amount_20d) * 3.0, 1e8)
        inflow_ratio = float(main_net_inflow_3d) / denom
        if inflow_ratio >= 0.08 or main_net_inflow_3d >= 1.5e8:
            s_flow = 15.0
        elif inflow_ratio >= 0.03 or main_net_inflow_3d >= 5e7:
            s_flow = 10.0
        elif main_net_inflow_3d > 0.0:
            s_flow = 6.0
        elif inflow_ratio <= -0.08 or main_net_inflow_3d <= -1.5e8:
            s_flow = -10.0
        elif inflow_ratio <= -0.03:
            s_flow = -5.0

    # 6. 冲高回落长上影放量诱多硬惩罚（-25 分）
    upper_shadow_penalty = 0.0
    is_volume_spike = (vol_ratio_today >= 1.5) or (vol_ratio_5_20 >= 1.4)
    if is_volume_spike and close_strength < 0.35:
        upper_shadow_penalty = 25.0

    total = s_vol + s_close + s_concept + s_hot + s_flow - upper_shadow_penalty
    return round(min(100.0, max(0.0, total)), 2)


def compute_cross_section_momentum(
    daily_df: pd.DataFrame,
    as_of_date: str,
    hot_concept_map: Dict[str, List[str]] | None = None,
    money_flow_map: Dict[str, float] | None = None,
    float_shares_map: Dict[str, float] | None = None,
    hot_signal_map: Dict[str, Dict[str, Any]] | None = None,
    scoring_mode: str = "v2_trend",
) -> pd.DataFrame:
    """
    严格按 dt <= as_of_date 截断全市场主板日线，向量化计算横截面动量与 V2_TREND 趋势低换手控盘因子。

    scoring_mode:
    - "v2_trend"（默认生产对照模式）：Step 2 验证的趋势低换手四维前两维评分；
    - "burst_swing"（新增短线主攻模式）：爆发波段与打板接力四维前两维评分（侧重短线斜率、放量封板与活跃换手）；
    - "v1_legacy"：保留旧版基线评分，仅供历史消融对照复现。
    """
    eff_mode = str(scoring_mode or "v2_trend").strip().lower()
    required_cols = [
        "close",
        "avg_amplitude_20d",
        "avg_turnover_5d",
        "max_gain_20d",
        "rps_5",
        "rps_20",
        "rps_60",
        "limit_up_count_20d",
        "big_yang_count_20d",
        "vol_ratio_5_20",
        "vol_ratio_5d",
        "close_strength",
        "bias_ma5_pct",
        "dd_from_20h_pct",
        "ma20_up",
        "atr20_pct",
        "atr5_pct",
        "atr_ratio_5_20",
        "atr5_pct_rank_60d",
        "is_shrink_pullback",
        "is_atr_contraction",
        "main_concept",
        "momentum_gene_score",
        "flow_resonance_score",
    ]
    if daily_df is None or daily_df.empty:
        return pd.DataFrame(columns=required_cols).rename_axis("symbol")

    # 严格防未来函数截断：仅保留 dt <= as_of_date 当日 23:59:59
    cutoff_ts = pd.Timestamp(f"{str(as_of_date).strip()[:10]} 23:59:59")
    work = daily_df.loc[daily_df["dt"] <= cutoff_ts]
    if work.empty:
        return pd.DataFrame(columns=required_cols).rename_axis("symbol")

    if not work["symbol"].is_monotonic_increasing:
        work = work.sort_values(["symbol", "dt"], ascending=True)

    sym_arr = work["symbol"].to_numpy()
    dt_arr = work["dt"].to_numpy()
    open_arr = work["open"].to_numpy(dtype=np.float64, copy=False)
    high_arr = work["high"].to_numpy(dtype=np.float64, copy=False)
    low_arr = work["low"].to_numpy(dtype=np.float64, copy=False)
    close_arr = work["close"].to_numpy(dtype=np.float64, copy=False)
    vol_arr = work["volume"].to_numpy(dtype=np.float64, copy=False)
    amt_arr = work["amount"].to_numpy(dtype=np.float64, copy=False)
    tr_arr = (
        work["turnover_rate"].to_numpy(dtype=np.float64, copy=False)
        if "turnover_rate" in work.columns
        else None
    )

    concept_lookup = hot_concept_map or {}
    flow_lookup = money_flow_map or {}
    fs_lookup = float_shares_map or {}
    hot_lookup = hot_signal_map or {}

    change_idx = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(sym_arr)]))

    records: List[Dict[str, object]] = []

    for s, e in zip(starts, ends):
        n = int(e - s)
        if n < 2:
            continue
        sym = str(sym_arr[s])
        dts = dt_arr[s:e]
        opens = open_arr[s:e]
        highs = high_arr[s:e]
        lows = low_arr[s:e]
        closes = close_arr[s:e]
        vols = vol_arr[s:e]
        amts = amt_arr[s:e]

        last_c = float(closes[-1])
        prev_c = float(closes[-2])
        last_h = float(highs[-1])
        last_l = float(lows[-1])
        pct_1d = (last_c - prev_c) / max(prev_c, 1e-9) * 100.0

        # 日收益率序列（长度 n，首日为 0.0）
        daily_ret = np.zeros(n, dtype=np.float64)
        daily_ret[1:] = (closes[1:] - closes[:-1]) / np.maximum(closes[:-1], 1e-9)

        # 日振幅序列 (high - low) / prev_close（首日用 open 兜底）
        ref_base = np.empty(n, dtype=np.float64)
        ref_base[0] = max(float(opens[0]), 1e-9)
        ref_base[1:] = np.maximum(closes[:-1], 1e-9)
        daily_amp = (highs - lows) / ref_base

        # 日收盘强度序列 (close - low) / max(high - low, 1e-6)
        hl_span = highs - lows
        raw_cs = (closes - lows) / np.maximum(hl_span, 1e-6)
        # 一字板修正：涨停一字收盘强度为 1.0，跌停一字为 0.0，平盘一字为 0.5
        one_word_mask = hl_span <= np.maximum(closes * 1e-4, 1e-6)
        daily_cs = np.where(
            one_word_mask,
            np.where(daily_ret >= 0.05, 1.0, np.where(daily_ret <= -0.05, 0.0, 0.5)),
            np.clip(raw_cs, 0.0, 1.0),
        )
        close_strength = float(daily_cs[-1])

        # 近 20 日核心弹性、流动性与 ATR 收缩压缩指标
        win20 = min(n, 20)
        avg_amp_20d = float(np.mean(daily_amp[-win20:]))
        max_gain_20d = float(np.max(daily_ret[-win20:]))
        med_amt_20d = float(np.median(amts[-win20:]))
        atr20_pct, atr5_pct, atr_ratio_5_20, atr5_pct_rank_60d = _calc_atr_compression_metrics(
            highs, lows, closes
        )

        # 换手率（小数口径）：优先 Parquet 非零换手率，其次流通股本 volume / float_shares 精确推导
        turnover_source = "missing"
        tr_dec = np.zeros(n, dtype=np.float64)
        if tr_arr is not None:
            raw_tr = tr_arr[s:e]
            if np.any(raw_tr[-min(n, 5) :] > 0.0):
                tr_dec = np.clip(raw_tr / 100.0, 0.0, 1.0)
                turnover_source = "parquet"
        if turnover_source == "missing":
            fs = float(fs_lookup.get(sym, 0.0) or 0.0)
            if fs > 0.0:
                tr_dec = np.clip(vols / fs, 0.0, 1.0)
                turnover_source = "float_shares"

        win5 = min(n, 5)
        avg_turnover_5d = float(np.mean(tr_dec[-win5:]))
        latest_turnover = float(tr_dec[-1])

        # 当日无量一字涨停（补充修订条款 3：high == low 且涨停且当日换手率 < 2.0%）
        is_one_word_today = bool(one_word_mask[-1])
        is_one_word_low_vol_limit_up = bool(
            is_one_word_today and (daily_ret[-1] >= 0.095) and (latest_turnover < 0.02)
        )

        # 5 日、20 日与 60 日区间涨幅（用于横截面 RPS5 / RPS20 / RPS60 排名）
        ret_5d = (last_c - float(closes[-6])) / max(float(closes[-6]), 1e-9) if n >= 6 else (last_c - float(closes[0])) / max(float(closes[0]), 1e-9)
        ret_20d = (last_c - float(closes[-21])) / max(float(closes[-21]), 1e-9) if n >= 21 else (last_c - float(closes[0])) / max(float(closes[0]), 1e-9)
        ret_60d = (last_c - float(closes[-61])) / max(float(closes[-61]), 1e-9) if n >= 61 else (last_c - float(closes[0])) / max(float(closes[0]), 1e-9)

        # V2_TREND 趋势均线结构、MA5 乖离与距 20 日高点回撤（严格 dt <= T）
        ma5_val = float(np.mean(closes[-5:])) if n >= 5 else float(np.mean(closes))
        ma20_val = float(np.mean(closes[-20:])) if n >= 20 else None
        ma60_val = float(np.mean(closes[-60:])) if n >= 60 else None
        if n >= 25 and ma20_val is not None:
            ma20_prev5 = float(np.mean(closes[-25:-5]))
            ma20_up = bool(ma20_val >= ma20_prev5)
        else:
            ma20_up = False
        bias_ma5_pct = round((last_c - ma5_val) / max(ma5_val, 1e-9) * 100.0, 2) if ma5_val > 0.0 else 0.0
        high_20d = float(np.max(highs[-min(n, 20) :])) if n >= 10 else float(np.max(highs))
        dd_from_20h_pct = round((last_c / max(high_20d, 1e-9) - 1.0) * 100.0, 2)
        bull_ma_aligned = bool(
            ma20_val is not None
            and ma60_val is not None
            and last_c > ma20_val
            and ma20_val > ma60_val
            and ma20_up
        )

        # 近 20 日涨停基因（主板 >= 9.5%）与放量实体大阳基因（涨幅 >= 5% & 收盘强度 >= 0.70 & 放量）
        ret_tail20 = daily_ret[-win20:]
        cs_tail20 = daily_cs[-win20:]
        vol_tail20 = vols[-win20:]
        mean_v20 = float(np.mean(vol_tail20)) if win20 > 0 else 0.0
        limit_up_cnt = int(np.sum(ret_tail20 >= 0.095))
        big_yang_cnt = int(
            np.sum((ret_tail20 >= 0.05) & (cs_tail20 >= 0.70) & (vol_tail20 >= mean_v20 * 1.15))
        )

        # 创 20 / 60 日新高判定（收盘价创近 N 日最高收盘或平新高）
        hit_high_20d = bool(n >= 20 and last_c >= float(np.max(closes[-20:])) * 0.998)
        hit_high_60d = bool(n >= 60 and last_c >= float(np.max(closes[-60:])) * 0.998)

        # 5/20 均量比、当日相对前 5 日均量比（vol_ratio_5d）与当日相对前 20 日均量比（vol_ratio_today）
        mean_v5 = float(np.mean(vols[-win5:]))
        vol_ratio_5_20 = mean_v5 / max(mean_v20, 1e-9) if mean_v20 > 0.0 else 0.0
        if n >= 6:
            prev_v5 = float(np.mean(vols[-6:-1]))
            vol_ratio_5d = float(vols[-1]) / max(prev_v5, 1.0)
        else:
            vol_ratio_5d = float(vols[-1]) / max(mean_v5, 1.0)
        if n >= 21:
            prev_v20 = float(np.mean(vols[-21:-1]))
            vol_ratio_today = float(vols[-1]) / max(prev_v20, 1e-9) if prev_v20 > 0.0 else 1.0
        else:
            vol_ratio_today = float(vols[-1]) / max(mean_v20, 1e-9) if mean_v20 > 0.0 else 1.0

        # 主线概念共振、同花顺热股/飙升人气与主力资金流
        matched_concepts = list(concept_lookup.get(sym) or [])
        main_concept = matched_concepts[0] if matched_concepts else "非主线"
        net_inflow_3d = float(flow_lookup.get(sym, 0.0) or 0.0)
        hot_info = hot_lookup.get(sym) or {}
        hot_rank = hot_info.get("hot_rank")
        skyrocket_rank = hot_info.get("skyrocket_rank")
        hot_rank_change = int(hot_info.get("rank_change") or 0)
        is_new_hot = bool(hot_info.get("is_new_hot", False))
        is_skyrocket = bool(hot_info.get("is_skyrocket", False))
        hot_bonus = score_hot_sentiment_bonus(
            hot_rank=hot_rank,
            skyrocket_rank=skyrocket_rank,
            hot_rank_change=hot_rank_change,
            is_new_hot=is_new_hot,
            is_skyrocket=is_skyrocket,
            pct_chg_1d=pct_1d,
            close_strength=close_strength,
        )

        above_ma20_flag = bool(ma20_val is not None and last_c >= ma20_val)
        contraction_info = evaluate_v2_contraction_signals(
            dd_from_20h_pct=dd_from_20h_pct,
            pct_chg_1d=pct_1d,
            latest_turnover=latest_turnover,
            vol_ratio_5d=vol_ratio_5d,
            close_strength=close_strength,
            atr20_pct=atr20_pct,
            atr_ratio_5_20=atr_ratio_5_20,
            atr5_pct_rank_60d=atr5_pct_rank_60d,
            above_ma20=above_ma20_flag,
        )

        if eff_mode == "v1_legacy":
            flow_score = score_flow_resonance(
                vol_ratio_5_20=vol_ratio_5_20,
                vol_ratio_today=vol_ratio_today,
                close_strength=close_strength,
                pct_chg_1d=pct_1d,
                main_concept=main_concept,
                main_net_inflow_3d=net_inflow_3d,
                median_amount_20d=med_amt_20d,
                hot_rank=hot_rank,
                skyrocket_rank=skyrocket_rank,
                hot_rank_change=hot_rank_change,
                is_new_hot=is_new_hot,
                is_skyrocket=is_skyrocket,
            )
        elif eff_mode == "burst_swing":
            flow_score = score_burst_swing_flow(
                pct_chg_1d=pct_1d,
                latest_turnover=latest_turnover,
                close_strength=close_strength,
                vol_ratio_5d=vol_ratio_5d,
                vol_ratio_5_20=vol_ratio_5_20,
                median_amount_20d=med_amt_20d,
                main_concept=main_concept,
                main_net_inflow_3d=net_inflow_3d,
                hot_bonus_score=hot_bonus,
            )
        else:
            flow_score = score_trend_v2_control(
                latest_turnover=latest_turnover,
                dd_from_20h_pct=dd_from_20h_pct,
                bias_ma5_pct=bias_ma5_pct,
                pct_chg_1d=pct_1d,
                median_amount_20d=med_amt_20d,
                vol_ratio_5d=vol_ratio_5d,
                close_strength=close_strength,
                main_concept=main_concept,
                main_net_inflow_3d=net_inflow_3d,
                hot_bonus_score=hot_bonus,
                atr20_pct=atr20_pct,
                atr_ratio_5_20=atr_ratio_5_20,
                atr5_pct_rank_60d=atr5_pct_rank_60d,
                above_ma20=above_ma20_flag,
            )

        # 涨停/放量大阳爆发基因分（0~100，保留字段供 V1 兼容与诊断展示）
        gene_score = min(55.0, limit_up_cnt * 26.0) + min(35.0, big_yang_cnt * 14.0)
        if hit_high_60d:
            gene_score += 20.0
        elif hit_high_20d:
            gene_score += 12.0
        gene_score = min(100.0, gene_score)

        records.append(
            {
                "symbol": sym,
                "latest_date": pd.Timestamp(dts[-1]).strftime("%Y-%m-%d"),
                "bars_count": n,
                "close": round(last_c, 3),
                "prev_close": round(prev_c, 3),
                "pct_chg_1d": round(pct_1d, 2),
                "median_amount_20d": round(med_amt_20d, 2),
                "avg_amplitude_20d": round(avg_amp_20d, 6),
                "avg_turnover_5d": round(avg_turnover_5d, 6),
                "latest_turnover": round(latest_turnover, 6),
                "turnover_source": turnover_source,
                "max_gain_20d": round(max_gain_20d, 6),
                "atr20_pct": atr20_pct,
                "atr5_pct": atr5_pct,
                "atr_ratio_5_20": atr_ratio_5_20,
                "atr5_pct_rank_60d": atr5_pct_rank_60d,
                "is_shrink_pullback": bool(contraction_info["is_shrink_pullback"]),
                "is_atr_contraction": bool(contraction_info["is_atr_contraction"]),
                "ret_5d": round(ret_5d, 6),
                "ret_20d": round(ret_20d, 6),
                "ret_60d": round(ret_60d, 6),
                "ma5": round(ma5_val, 3),
                "ma20": round(ma20_val, 3) if ma20_val is not None else None,
                "ma60": round(ma60_val, 3) if ma60_val is not None else None,
                "ma20_up": ma20_up,
                "above_ma20": bool(ma20_val is not None and last_c >= ma20_val),
                "bull_ma_aligned": bull_ma_aligned,
                "bias_ma5_pct": bias_ma5_pct,
                "dd_from_20h_pct": dd_from_20h_pct,
                "limit_up_count_20d": limit_up_cnt,
                "big_yang_count_20d": big_yang_cnt,
                "hit_high_20d": hit_high_20d,
                "hit_high_60d": hit_high_60d,
                "is_one_word_low_vol_limit_up": is_one_word_low_vol_limit_up,
                "vol_ratio_5_20": round(vol_ratio_5_20, 3),
                "vol_ratio_5d": round(vol_ratio_5d, 3),
                "vol_ratio_today": round(vol_ratio_today, 3),
                "close_strength": round(close_strength, 4),
                "main_concept": main_concept,
                "matched_concepts": matched_concepts,
                "main_net_inflow_3d": round(net_inflow_3d, 2),
                "hot_rank": int(hot_rank) if hot_rank is not None else None,
                "skyrocket_rank": int(skyrocket_rank) if skyrocket_rank is not None else None,
                "hot_rank_change": hot_rank_change,
                "is_new_hot": is_new_hot,
                "is_skyrocket": is_skyrocket,
                "hot_bonus_score": hot_bonus,
                "breakout_gene_score": round(gene_score, 2),
                "flow_resonance_score": flow_score,
                "scoring_mode": eff_mode,
            }
        )

    if not records:
        return pd.DataFrame(columns=required_cols).rename_axis("symbol")

    out = pd.DataFrame(records).set_index("symbol")

    # 横截面百分位计算 RPS5 / RPS20 / RPS60（映射至 [0, 100]，单只股票兜底给 50.0）
    if len(out) == 1:
        out["rps_5"] = 50.0
        out["rps_20"] = 50.0
        out["rps_60"] = 50.0
    else:
        out["rps_5"] = (out["ret_5d"].rank(pct=True, method="average") * 100.0).round(2)
        out["rps_20"] = (out["ret_20d"].rank(pct=True, method="average") * 100.0).round(2)
        out["rps_60"] = (out["ret_60d"].rank(pct=True, method="average") * 100.0).round(2)

    if eff_mode == "v1_legacy":
        # V1 旧基线动量分：0.45 * RPS20 + 0.25 * RPS5 + 0.30 * breakout_gene
        out["momentum_gene_score"] = (
            out["rps_20"] * 0.45 + out["rps_5"] * 0.25 + out["breakout_gene_score"] * 0.30
        ).clip(lower=0.0, upper=100.0).round(2)
    elif eff_mode == "burst_swing":
        # BURST_SWING 短线爆发波段动量分：RPS5/RPS20 短期加速 + 涨停/大阳/新高基因
        out["momentum_gene_score"] = [
            score_burst_swing_gene(
                rps_5=r5,
                rps_20=r20,
                limit_up_count_20d=lu,
                big_yang_count_20d=by,
                hit_high_20d=h20,
                hit_high_60d=h60,
            )
            for r5, r20, lu, by, h20, h60 in zip(
                out["rps_5"].to_numpy(dtype=np.float64),
                out["rps_20"].to_numpy(dtype=np.float64),
                out["limit_up_count_20d"].to_numpy(dtype=np.int64),
                out["big_yang_count_20d"].to_numpy(dtype=np.int64),
                out["hit_high_20d"].to_numpy(dtype=bool),
                out["hit_high_60d"].to_numpy(dtype=bool),
            )
        ]
    else:
        # V2_TREND 生产默认：中长期双强趋势分（RPS20/RPS60 双强 + 温和涨停基因，抑制连板透支）
        out["momentum_gene_score"] = [
            score_trend_v2_gene(r20, r60, lu)
            for r20, r60, lu in zip(
                out["rps_20"].to_numpy(dtype=np.float64),
                out["rps_60"].to_numpy(dtype=np.float64),
                out["limit_up_count_20d"].to_numpy(dtype=np.int64),
            )
        ]

    return out
