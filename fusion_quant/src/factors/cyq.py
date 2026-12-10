"""纯 NumPy 实现的 210 日 CYQ 筹码分布与波动率归一化突破锁仓评分模块。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class CYQResult:
    """单只股票的 210 日 CYQ 筹码分布核心指标（采用波动率归一化突破锁仓评分）。"""

    profit_ratio_pct: float  # 当前价位获利盘比例（0~100%）
    avg_cost: float  # 加权平均持仓成本
    cost_90_low: float  # 90% 筹码区间下沿
    cost_90_high: float  # 90% 筹码区间上沿
    concentration_90_pct: float  # 90% 筹码集中度（%，越小越密集）
    cost_70_low: float  # 70% 筹码区间下沿
    cost_70_high: float  # 70% 筹码区间上沿
    concentration_70_pct: float  # 70% 筹码集中度（%）
    price_to_avg_cost_pct: float  # 现价相对平均成本偏离度（%）
    cyq_score: float  # 波动率归一化突破锁仓评分（0~100）
    used_volume_fallback: bool = False  # 换手率缺失时是否回退成交量估算
    atr20_pct: float = 0.0  # 近 20 日 ATR 占收盘价比例（小数）
    norm_concentration: float = 0.0  # 波动率归一化筹码集中度 norm_conc

    def to_dict(self) -> Dict[str, float | bool]:
        return {
            "profit_ratio_pct": self.profit_ratio_pct,
            "avg_cost": self.avg_cost,
            "cost_90_low": self.cost_90_low,
            "cost_90_high": self.cost_90_high,
            "concentration_90_pct": self.concentration_90_pct,
            "cost_70_low": self.cost_70_low,
            "cost_70_high": self.cost_70_high,
            "concentration_70_pct": self.concentration_70_pct,
            "price_to_avg_cost_pct": self.price_to_avg_cost_pct,
            "atr20_pct": self.atr20_pct,
            "norm_concentration": self.norm_concentration,
            "cyq_score": self.cyq_score,
            "used_volume_fallback": self.used_volume_fallback,
        }


def _estimate_atr20_pct(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> float:
    """内部兜底计算近 20 日 ATR 占最新收盘价小数比例。"""
    n = len(closes)
    if n < 2 or closes[-1] <= 0.0:
        return 0.0
    prev_c = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
    )
    win = tr[-min(len(tr), 20) :]
    return float(np.mean(win)) / max(float(closes[-1]), 1e-9) if len(win) > 0 else 0.0


def score_cyq_breakout(cyq_metrics: Dict[str, float], atr20_pct: float) -> float:
    """
    波动率归一化 CYQ 突破锁仓评分模型（彻底废除低波蓝筹静态刷分逻辑）：
    - 归一化筹码集中度: norm_conc = cyq_90_conc / max(atr20_pct * 4.0, 0.08)
    - 高获利盘锁仓突破（winner_ratio >= 0.70 且上方套牢压力低）给高分；
    - 低获利盘（< 0.40）重套牢压制区直接重扣分；
    - 低波动（atr20_pct < 0.03）严禁借低波动拿高分，硬性折价压制。

    参数 cyq_metrics 兼容小数或百分比键名：
    - winner_ratio（0~1）或 profit_ratio_pct（0~100）
    - cyq_90_conc（0~1）或 concentration_90_pct（0~100）
    - 可选 price_to_avg_cost_pct（%，如 8.5 表示 +8.5%）
    """
    # 1. 兼容解析 winner_ratio（统一为 0~1 小数）
    if "winner_ratio" in cyq_metrics:
        wr_raw = float(cyq_metrics["winner_ratio"])
        winner_ratio = wr_raw / 100.0 if wr_raw > 1.0 else wr_raw
    else:
        winner_ratio = float(cyq_metrics.get("profit_ratio_pct", 50.0)) / 100.0
    winner_ratio = min(1.0, max(0.0, winner_ratio))

    # 2. 兼容解析 90% 筹码集中度（统一为小数）
    if "cyq_90_conc" in cyq_metrics:
        c90_raw = float(cyq_metrics["cyq_90_conc"])
        cyq_90_conc = c90_raw / 100.0 if c90_raw > 1.5 else c90_raw
    else:
        cyq_90_conc = float(cyq_metrics.get("concentration_90_pct", 15.0)) / 100.0
    cyq_90_conc = max(0.0, cyq_90_conc)

    atr_val = max(0.0, float(atr20_pct or 0.0))
    norm_conc = cyq_90_conc / max(atr_val * 4.0, 0.08)
    overhead_pressure = 1.0 - winner_ratio  # 上方套牢筹码占比
    price_to_cost = float(cyq_metrics.get("price_to_avg_cost_pct", 0.0))

    # A. 归一化锁仓紧凑度分（最高 42 分）
    if norm_conc <= 0.85:
        s_conc = 42.0
    elif norm_conc <= 1.25:
        s_conc = 35.0
    elif norm_conc <= 1.75:
        s_conc = 26.0
    elif norm_conc <= 2.30:
        s_conc = 16.0
    else:
        s_conc = 8.0

    # B. 高获利盘无重压突破分（最高 43 分；<40% 重压套牢区直接压低）
    if winner_ratio >= 0.80 and overhead_pressure <= 0.20:
        s_breakout = 43.0
    elif winner_ratio >= 0.70:
        s_breakout = 38.0
    elif winner_ratio >= 0.55:
        s_breakout = 26.0
    elif winner_ratio >= 0.40:
        s_breakout = 16.0
    else:
        # 低获利盘（<40%）上方套牢盘沉重，直接扣分压制
        s_breakout = 4.0

    # C. 突破启动成本偏离分（最高 15 分；允许主升浪适度偏离至 +28%，仅对极端高位发散扣分）
    if 0.0 <= price_to_cost <= 22.0:
        s_bias = 15.0
    elif -5.0 <= price_to_cost < 0.0 or 22.0 < price_to_cost <= 35.0:
        s_bias = 10.0
    elif price_to_cost > 45.0:
        s_bias = 3.0
    else:
        s_bias = 5.0

    raw_score = s_conc + s_breakout + s_bias

    # D. 严禁低波动蓝筹刷满分：ATR20 < 3.0% 强制折价封顶
    if atr_val < 0.022:
        raw_score = min(raw_score * 0.58, 52.0)
    elif atr_val < 0.030:
        raw_score = min(raw_score * 0.78, 68.0)

    # 重套牢区硬封顶（winner_ratio < 0.40 时最高不超过 38 分）
    if winner_ratio < 0.40:
        raw_score = min(raw_score, 38.0)

    return round(min(100.0, max(0.0, raw_score)), 2)


def calc_cyq_distribution(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    turnover_rates: np.ndarray | None = None,
    volumes: np.ndarray | None = None,
    lookback: int = 210,
    bins: int = 120,
    decay_factor: float = 1.0,
    atr20_pct: float | None = None,
) -> CYQResult:
    """
    基于近 210 个交易日的三角价格分布与每日换手率衰减迭代，计算 CYQ 筹码分布及波动率归一化突破锁仓分。
    """
    n = len(closes)
    if n == 0:
        raise ValueError("计算 CYQ 的价格序列不能为空")

    start = max(0, n - int(lookback))
    h = np.asarray(highs[start:], dtype=np.float64)
    l = np.asarray(lows[start:], dtype=np.float64)
    c = np.asarray(closes[start:], dtype=np.float64)
    m = len(c)

    eff_atr20_pct = float(atr20_pct) if atr20_pct is not None else _estimate_atr20_pct(h, l, c)

    used_fallback = False
    if turnover_rates is not None and len(turnover_rates) >= n:
        tr_raw = np.asarray(turnover_rates[start:], dtype=np.float64)
        tr_raw = np.where(np.isfinite(tr_raw) & (tr_raw > 0.0), tr_raw, 0.0)
    else:
        tr_raw = np.zeros(m, dtype=np.float64)

    if np.all(tr_raw <= 0.0):
        used_fallback = True
        if volumes is not None and len(volumes) >= n:
            vol = np.asarray(volumes[start:], dtype=np.float64)
            mean_v = float(np.mean(vol[vol > 0])) if np.any(vol > 0) else 1.0
            tr_arr = np.clip((vol / max(mean_v, 1e-9)) * 0.02, 0.002, 0.35)
        else:
            tr_arr = np.full(m, 0.02, dtype=np.float64)
    else:
        pos_med = float(np.median(tr_raw[tr_raw > 0.0]))
        tr_filled = np.where(tr_raw > 0.0, tr_raw, pos_med)
        # 兼容传入小数（<=1）或百分比（如 3.5 表示 3.5%）两种换手率口径
        scale = 1.0 if pos_med <= 1.0 and np.max(tr_filled) <= 1.0 else 0.01
        tr_arr = np.clip(tr_filled * scale * decay_factor, 0.001, 0.95)

    p_min = float(np.min(l))
    p_max = float(np.max(h))
    cur_close = float(c[-1])

    if p_max - p_min < 1e-6:
        score = score_cyq_breakout({"winner_ratio": 0.5, "cyq_90_conc": 0.0, "price_to_avg_cost_pct": 0.0}, eff_atr20_pct)
        return CYQResult(
            profit_ratio_pct=50.0,
            avg_cost=round(cur_close, 3),
            cost_90_low=round(cur_close, 3),
            cost_90_high=round(cur_close, 3),
            concentration_90_pct=0.0,
            cost_70_low=round(cur_close, 3),
            cost_70_high=round(cur_close, 3),
            concentration_70_pct=0.0,
            price_to_avg_cost_pct=0.0,
            cyq_score=score,
            used_volume_fallback=used_fallback,
            atr20_pct=round(eff_atr20_pct, 6),
            norm_concentration=0.0,
        )

    grid = np.linspace(p_min, p_max, int(bins), dtype=np.float64)
    step = (p_max - p_min) / (bins - 1)
    chips = np.zeros(bins, dtype=np.float64)

    for i in range(m):
        hi = h[i]
        lo = l[i]
        ci = c[i]
        tr = tr_arr[i]

        if i > 0:
            chips *= 1.0 - tr

        if hi - lo < step * 0.5:
            idx = int(np.clip(round((ci - p_min) / step), 0, bins - 1))
            chips[idx] += tr
            continue

        avg_p = (hi + lo + 2.0 * ci) / 4.0
        i_low = int(np.clip(np.floor((lo - p_min) / step), 0, bins - 1))
        i_high = int(np.clip(np.ceil((hi - p_min) / step), 0, bins - 1))
        sub_grid = grid[i_low : i_high + 1]

        left_span = max(avg_p - lo, 1e-9)
        right_span = max(hi - avg_p, 1e-9)
        weights = np.where(
            sub_grid <= avg_p,
            (sub_grid - lo) / left_span,
            (hi - sub_grid) / right_span,
        )
        weights = np.clip(weights, 0.0, None)
        w_sum = float(weights.sum())
        if w_sum <= 1e-12:
            idx = int(np.clip(round((avg_p - p_min) / step), 0, bins - 1))
            chips[idx] += tr
        else:
            chips[i_low : i_high + 1] += tr * (weights / w_sum)

    total_chips = float(chips.sum())
    if total_chips <= 1e-12:
        chips[:] = 1.0 / bins
    else:
        chips /= total_chips

    profit_mask = grid <= cur_close + step * 0.5
    profit_ratio_pct = round(float(chips[profit_mask].sum()) * 100.0, 2)
    profit_ratio_pct = min(100.0, max(0.0, profit_ratio_pct))

    avg_cost = float(np.sum(grid * chips))
    cdf = np.cumsum(chips)

    cost_90_low = float(np.interp(0.05, cdf, grid))
    cost_90_high = float(np.interp(0.95, cdf, grid))
    cost_70_low = float(np.interp(0.15, cdf, grid))
    cost_70_high = float(np.interp(0.85, cdf, grid))

    conc_90 = (
        round((cost_90_high - cost_90_low) / max(cost_90_high + cost_90_low, 1e-9) * 100.0, 2)
        if (cost_90_high + cost_90_low) > 0
        else 0.0
    )
    conc_70 = (
        round((cost_70_high - cost_70_low) / max(cost_70_high + cost_70_low, 1e-9) * 100.0, 2)
        if (cost_70_high + cost_70_low) > 0
        else 0.0
    )
    price_to_cost_pct = round((cur_close - avg_cost) / max(avg_cost, 1e-9) * 100.0, 2)
    norm_conc = round((conc_90 / 100.0) / max(eff_atr20_pct * 4.0, 0.08), 4)

    cyq_score = score_cyq_breakout(
        {
            "winner_ratio": profit_ratio_pct / 100.0,
            "cyq_90_conc": conc_90 / 100.0,
            "price_to_avg_cost_pct": price_to_cost_pct,
        },
        atr20_pct=eff_atr20_pct,
    )

    return CYQResult(
        profit_ratio_pct=profit_ratio_pct,
        avg_cost=round(avg_cost, 3),
        cost_90_low=round(cost_90_low, 3),
        cost_90_high=round(cost_90_high, 3),
        concentration_90_pct=conc_90,
        cost_70_low=round(cost_70_low, 3),
        cost_70_high=round(cost_70_high, 3),
        concentration_70_pct=conc_70,
        price_to_avg_cost_pct=price_to_cost_pct,
        cyq_score=cyq_score,
        used_volume_fallback=used_fallback,
        atr20_pct=round(eff_atr20_pct, 6),
        norm_concentration=norm_conc,
    )
