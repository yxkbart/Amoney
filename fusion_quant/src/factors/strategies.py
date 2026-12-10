"""2 万元主板小资金 V2_TREND 趋势低换手主线选股引擎（双强趋势 + 低换手控盘 + 缠论二/三买 + 归一化 CYQ）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.position_sizer import PositionPlan, calculate_single_stock_position
from src.config import SmallCapRiskConfig

from .cyq import CYQResult, calc_cyq_distribution
from .momentum import (
    compute_cross_section_momentum,
    score_burst_swing_flow,
    score_burst_swing_gene,
    score_flow_resonance,
    score_trend_v2_control,
    score_trend_v2_gene,
)

# 四维综合打分固定权重（总分 100，与 Step 2 184 天 Walk-Forward 验正同构）
WEIGHT_MOMENTUM_GENE = 0.35
WEIGHT_FLOW_RESONANCE = 0.30
WEIGHT_CZSC_RIGHT = 0.20
WEIGHT_CYQ_BREAKOUT = 0.15


def compute_v2_czsc_score(czsc_res: Any) -> Tuple[float, List[str]]:
    """
    计算带缠论二买/三买显式加权的 V2 缠论结构分（0~100）：
    严格对齐 Step 2 离线策略 V2 验正公式：
    - 日线潜在二买 +12、潜在三买 +12、底背驰 +6、顶背驰 -10；
    - 辅助周期（60m / 周线）二买或三买共振 +6。
    """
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
            tags.append("多周期二/三买共振")
    return round(min(100.0, max(0.0, base + bonus)), 2), tags


def _ma_last(closes: np.ndarray, window: int) -> float | None:
    if len(closes) < window:
        return None
    return round(float(np.mean(closes[-window:])), 3)


def _safe_opt_int(val: Any) -> int | None:
    """将可能含 NaN/None 的排名字段安全转换为可选整型。"""
    if val is None or pd.isna(val):
        return None
    try:
        iv = int(val)
        return iv if iv > 0 else None
    except (TypeError, ValueError):
        return None


def _build_aggressive_tags(row: Dict[str, Any]) -> List[str]:
    """根据激进进攻特征生成高信息密度标签列表（供 Top 20、看板与日报展示）。"""
    tags: List[str] = []
    main_concept = str(row.get("main_concept") or "非主线")
    if main_concept and main_concept != "非主线":
        tags.append(f"主线:{main_concept}")
    hot_rk = _safe_opt_int(row.get("hot_rank"))
    if hot_rk is not None:
        tags.append(f"热榜#{hot_rk}")
    sky_rk = _safe_opt_int(row.get("skyrocket_rank"))
    rk_chg = int(row.get("hot_rank_change") or 0)
    if sky_rk is not None:
        tags.append(f"飙升#{sky_rk}")
    elif bool(row.get("is_skyrocket", False)):
        tags.append(f"人气飙升+{rk_chg}" if rk_chg > 0 else "新进热榜")
    rps20 = float(row.get("rps_20", 0.0))
    rps60 = float(row.get("rps_60", 0.0))
    if rps20 >= 85.0:
        tags.append(f"RPS20={rps20:.1f}")
    if rps60 >= 80.0:
        tags.append(f"RPS60={rps60:.1f}")
    if bool(row.get("bull_ma_aligned", False)):
        tags.append("多头主升")
    lt = float(row.get("latest_turnover", 0.0))
    if 0.035 <= lt <= 0.10:
        tags.append(f"低换手控盘{lt * 100:.1f}%")
    dd20 = float(row.get("dd_from_20h_pct", 0.0))
    if -5.5 <= dd20 <= -1.2:
        tags.append("轻回踩蓄势")
    if bool(row.get("is_shrink_pullback", False)):
        tags.append("缩量回踩蓄势")
    if bool(row.get("is_atr_contraction", False)):
        atr_ratio = float(row.get("atr_ratio_5_20") or 1.0)
        tags.append(f"ATR收缩({atr_ratio:.2f}x)")
    lu = int(row.get("limit_up_count_20d", 0))
    if lu >= 1:
        tags.append(f"20日{lu}涨停")
    by = int(row.get("big_yang_count_20d", 0))
    if by >= 1 and lu == 0:
        tags.append(f"20日{by}大阳")
    if bool(row.get("hit_high_60d", False)):
        tags.append("创60日新高")
    elif bool(row.get("hit_high_20d", False)):
        tags.append("创20日新高")
    vr = float(row.get("vol_ratio_5_20", 0.0))
    if vr >= 1.5:
        tags.append(f"5/20量比{vr:.2f}")
    if float(row.get("main_net_inflow_3d", 0.0)) > 0.0:
        tags.append("主力3日净流入")
    return tags or ["V2趋势低换手"]


@dataclass
class StrategyEvalResult:
    """单只股票的激进主线高弹性四维初筛明细结果。"""

    symbol: str
    latest_date: str
    latest_close: float
    pct_chg_1d: float
    ma5: float | None
    ma10: float | None
    ma20: float | None
    ma60: float | None
    bias_ma5_pct: float | None
    avg_amplitude_20d: float
    avg_turnover_5d: float
    latest_turnover: float
    max_gain_20d: float
    median_amount_20d: float
    rps_5: float
    rps_20: float
    limit_up_count_20d: int
    big_yang_count_20d: int
    hit_high_20d: bool
    hit_high_60d: bool
    vol_ratio_5_20: float
    vol_ratio_today: float
    close_strength: float
    main_concept: str
    matched_concepts: List[str]
    main_net_inflow_3d: float
    atr20_pct: float
    momentum_gene_score: float
    flow_resonance_score: float
    cyq: CYQResult
    stage2_score: float
    rps_60: float = 50.0
    dd_from_20h_pct: float = 0.0
    vol_ratio_5d: float = 1.0
    ma20_up: bool = False
    bull_ma_aligned: bool = False
    above_ma20: bool = False
    atr5_pct: float = 0.0
    atr_ratio_5_20: float = 1.0
    atr5_pct_rank_60d: float = 50.0
    is_shrink_pullback: bool = False
    is_atr_contraction: bool = False
    scoring_mode: str = "v2_trend"
    hot_rank: int | None = None
    skyrocket_rank: int | None = None
    hot_rank_change: int = 0
    is_new_hot: bool = False
    is_skyrocket: bool = False
    hot_bonus_score: float = 0.0
    position_plan: PositionPlan = field(default_factory=PositionPlan)
    hit_tags: List[str] = field(default_factory=list)

    @property
    def vp_score(self) -> float:
        """向后兼容读属性：返回趋势基因与低换手控盘加权分（0~100）。"""
        return round((self.momentum_gene_score * 35.0 + self.flow_resonance_score * 30.0) / 65.0, 2)

    def refresh_money_flow(self, main_net_inflow_3d: float) -> None:
        """在 Stage 3 补齐个股近 3 日主力资金流后，动态刷新 flow_resonance_score 与 stage2_score。"""
        self.main_net_inflow_3d = round(float(main_net_inflow_3d), 2)
        eff_mode = str(self.scoring_mode or "v2_trend").strip().lower()
        if eff_mode == "v1_legacy":
            self.flow_resonance_score = score_flow_resonance(
                vol_ratio_5_20=self.vol_ratio_5_20,
                vol_ratio_today=self.vol_ratio_today,
                close_strength=self.close_strength,
                pct_chg_1d=self.pct_chg_1d,
                main_concept=self.main_concept,
                main_net_inflow_3d=self.main_net_inflow_3d,
                median_amount_20d=self.median_amount_20d,
                hot_rank=self.hot_rank,
                skyrocket_rank=self.skyrocket_rank,
                hot_rank_change=self.hot_rank_change,
                is_new_hot=self.is_new_hot,
                is_skyrocket=self.is_skyrocket,
            )
        elif eff_mode == "burst_swing":
            self.flow_resonance_score = score_burst_swing_flow(
                pct_chg_1d=self.pct_chg_1d,
                latest_turnover=self.latest_turnover,
                close_strength=self.close_strength,
                vol_ratio_5d=self.vol_ratio_5d,
                vol_ratio_5_20=self.vol_ratio_5_20,
                median_amount_20d=self.median_amount_20d,
                main_concept=self.main_concept,
                main_net_inflow_3d=self.main_net_inflow_3d,
                hot_bonus_score=self.hot_bonus_score,
            )
        else:
            self.flow_resonance_score = score_trend_v2_control(
                latest_turnover=self.latest_turnover,
                dd_from_20h_pct=self.dd_from_20h_pct,
                bias_ma5_pct=float(self.bias_ma5_pct or 0.0),
                pct_chg_1d=self.pct_chg_1d,
                median_amount_20d=self.median_amount_20d,
                vol_ratio_5d=self.vol_ratio_5d,
                close_strength=self.close_strength,
                main_concept=self.main_concept,
                main_net_inflow_3d=self.main_net_inflow_3d,
                hot_bonus_score=self.hot_bonus_score,
                atr20_pct=self.atr20_pct,
                atr_ratio_5_20=self.atr_ratio_5_20,
                atr5_pct_rank_60d=self.atr5_pct_rank_60d,
                above_ma20=self.above_ma20,
            )
        self.stage2_score = round(
            (
                self.momentum_gene_score * WEIGHT_MOMENTUM_GENE
                + self.flow_resonance_score * WEIGHT_FLOW_RESONANCE
                + self.cyq.cyq_score * WEIGHT_CYQ_BREAKOUT
            )
            / (WEIGHT_MOMENTUM_GENE + WEIGHT_FLOW_RESONANCE + WEIGHT_CYQ_BREAKOUT),
            2,
        )
        self.hit_tags = _build_aggressive_tags(
            {
                "main_concept": self.main_concept,
                "hot_rank": self.hot_rank,
                "skyrocket_rank": self.skyrocket_rank,
                "hot_rank_change": self.hot_rank_change,
                "is_skyrocket": self.is_skyrocket,
                "rps_20": self.rps_20,
                "rps_60": self.rps_60,
                "bull_ma_aligned": self.bull_ma_aligned,
                "latest_turnover": self.latest_turnover,
                "dd_from_20h_pct": self.dd_from_20h_pct,
                "is_shrink_pullback": self.is_shrink_pullback,
                "is_atr_contraction": self.is_atr_contraction,
                "atr_ratio_5_20": self.atr_ratio_5_20,
                "limit_up_count_20d": self.limit_up_count_20d,
                "big_yang_count_20d": self.big_yang_count_20d,
                "hit_high_20d": self.hit_high_20d,
                "hit_high_60d": self.hit_high_60d,
                "vol_ratio_5_20": self.vol_ratio_5_20,
                "main_net_inflow_3d": self.main_net_inflow_3d,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "latest_date": self.latest_date,
            "latest_close": self.latest_close,
            "pct_chg_1d": self.pct_chg_1d,
            "ma": {
                "MA5": self.ma5,
                "MA10": self.ma10,
                "MA20": self.ma20,
                "MA60": self.ma60,
            },
            "ma20_up": self.ma20_up,
            "bull_ma_aligned": self.bull_ma_aligned,
            "above_ma20": self.above_ma20,
            "bias_ma5_pct": self.bias_ma5_pct,
            "dd_from_20h_pct": self.dd_from_20h_pct,
            "avg_amplitude_20d": self.avg_amplitude_20d,
            "avg_turnover_5d": self.avg_turnover_5d,
            "latest_turnover": self.latest_turnover,
            "max_gain_20d": self.max_gain_20d,
            "median_amount_20d": self.median_amount_20d,
            "rps_5": self.rps_5,
            "rps_20": self.rps_20,
            "rps_60": self.rps_60,
            "limit_up_count_20d": self.limit_up_count_20d,
            "big_yang_count_20d": self.big_yang_count_20d,
            "hit_high_20d": self.hit_high_20d,
            "hit_high_60d": self.hit_high_60d,
            "vol_ratio_5_20": self.vol_ratio_5_20,
            "vol_ratio_5d": self.vol_ratio_5d,
            "vol_ratio_today": self.vol_ratio_today,
            "volume_ratio_20d": self.vol_ratio_today,
            "close_strength": self.close_strength,
            "main_concept": self.main_concept,
            "matched_concepts": self.matched_concepts,
            "main_net_inflow_3d": self.main_net_inflow_3d,
            "hot_rank": self.hot_rank,
            "skyrocket_rank": self.skyrocket_rank,
            "hot_rank_change": self.hot_rank_change,
            "is_new_hot": self.is_new_hot,
            "is_skyrocket": self.is_skyrocket,
            "hot_bonus_score": self.hot_bonus_score,
            "atr20_pct": self.atr20_pct,
            "atr5_pct": self.atr5_pct,
            "atr_ratio_5_20": self.atr_ratio_5_20,
            "atr5_pct_rank_60d": self.atr5_pct_rank_60d,
            "is_shrink_pullback": self.is_shrink_pullback,
            "is_atr_contraction": self.is_atr_contraction,
            "momentum_gene_score": self.momentum_gene_score,
            "flow_resonance_score": self.flow_resonance_score,
            "scoring_mode": self.scoring_mode,
            "vp_score": self.vp_score,
            "hit_strategy_labels": self.hit_tags,
            "hit_tags": self.hit_tags,
            "cyq": self.cyq.to_dict(),
            "stage2_score": self.stage2_score,
            "position_plan": self.position_plan.model_dump(),
        }


def compute_final_aggressive_score(
    momentum_gene_score: float,
    flow_resonance_score: float,
    czsc_score: float,
    cyq_score: float,
) -> float:
    """
    严格按拍板四维权重合成最终进攻总分（0~100）：
    - 动量强度与涨停爆发基因：35%
    - 量能资金爆发与主线概念共振：30%
    - 缠论右侧强结构：20%
    - 波动率归一化 CYQ 突破锁仓结构：15%
    """
    raw = (
        float(momentum_gene_score) * WEIGHT_MOMENTUM_GENE
        + float(flow_resonance_score) * WEIGHT_FLOW_RESONANCE
        + float(czsc_score) * WEIGHT_CZSC_RIGHT
        + float(cyq_score) * WEIGHT_CYQ_BREAKOUT
    )
    return round(min(100.0, max(0.0, raw)), 2)


def evaluate_stock_factors(
    symbol: str,
    dts: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    turnover_rates: np.ndarray | None = None,
    amounts: np.ndarray | None = None,
    momentum_row: Dict[str, Any] | None = None,
    hot_concepts: List[str] | None = None,
    main_net_inflow_3d: float = 0.0,
    float_shares: float | None = None,
    hot_signal: Dict[str, Any] | None = None,
    cross_section_rps: Mapping[str, float] | None = None,
    risk_cfg: SmallCapRiskConfig | None = None,
    scoring_mode: str = "v2_trend",
) -> StrategyEvalResult:
    """
    对单只股票执行 V2_TREND 趋势低换手四维（趋势基因/控盘蓄势/归一化 210 日 CYQ）与 2 万元满仓手数测算。
    """
    if momentum_row is None:
        amt_arr = amounts if amounts is not None else closes * volumes
        tr_arr = turnover_rates if turnover_rates is not None else np.zeros_like(closes, dtype=np.float64)
        single_df = pd.DataFrame(
            {
                "symbol": symbol,
                "dt": pd.to_datetime(dts),
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
                "amount": amt_arr,
                "turnover_rate": tr_arr,
            }
        )
        as_of_str = pd.Timestamp(dts[-1]).strftime("%Y-%m-%d")
        hc_map = {symbol: list(hot_concepts)} if hot_concepts else None
        mf_map = {symbol: float(main_net_inflow_3d)} if main_net_inflow_3d else None
        fs_map = {symbol: float(float_shares)} if float_shares and float_shares > 0 else None
        hs_map = {symbol: dict(hot_signal)} if hot_signal else None
        mdf = compute_cross_section_momentum(
            single_df,
            as_of_date=as_of_str,
            hot_concept_map=hc_map,
            money_flow_map=mf_map,
            float_shares_map=fs_map,
            hot_signal_map=hs_map,
            scoring_mode=scoring_mode,
        )
        momentum_row = mdf.loc[symbol].to_dict()

        # 若外部注入了全市场横截面真实 RPS5/20/60，则同步覆盖单股 50.0 兜底值并重算动量基因分
        if cross_section_rps:
            updated_rps = False
            for key in ("rps_5", "rps_20", "rps_60"):
                val = cross_section_rps.get(key)
                if val is not None and not pd.isna(val):
                    momentum_row[key] = round(float(val), 2)
                    updated_rps = True
            if updated_rps:
                eff_mode = str(momentum_row.get("scoring_mode") or scoring_mode or "v2_trend").strip().lower()
                if eff_mode == "v1_legacy":
                    gene_raw = (
                        float(momentum_row["rps_20"]) * 0.45
                        + float(momentum_row["rps_5"]) * 0.25
                        + float(momentum_row.get("breakout_gene_score") or 0.0) * 0.30
                    )
                    momentum_row["momentum_gene_score"] = round(min(100.0, max(0.0, gene_raw)), 2)
                elif eff_mode == "burst_swing":
                    momentum_row["momentum_gene_score"] = score_burst_swing_gene(
                        rps_5=float(momentum_row.get("rps_5", 50.0)),
                        rps_20=float(momentum_row["rps_20"]),
                        limit_up_count_20d=int(momentum_row.get("limit_up_count_20d") or 0),
                        big_yang_count_20d=int(momentum_row.get("big_yang_count_20d") or 0),
                        hit_high_20d=bool(momentum_row.get("hit_high_20d", False)),
                        hit_high_60d=bool(momentum_row.get("hit_high_60d", False)),
                    )
                else:
                    momentum_row["momentum_gene_score"] = score_trend_v2_gene(
                        rps_20=float(momentum_row["rps_20"]),
                        rps_60=float(momentum_row.get("rps_60", 50.0)),
                        limit_up_count_20d=int(momentum_row.get("limit_up_count_20d") or 0),
                    )

    last_c = float(momentum_row["close"])
    ma5 = _ma_last(closes, 5)
    ma10 = _ma_last(closes, 10)
    ma20 = _ma_last(closes, 20)
    ma60 = _ma_last(closes, 60)
    bias_ma5 = round((last_c - ma5) / ma5 * 100.0, 2) if ma5 else None

    # 为 CYQ 准备换手率序列（若 Parquet 换手率为 0 且有 float_shares 则精确反推）
    eff_tr = turnover_rates
    if (eff_tr is None or np.all(np.asarray(eff_tr, dtype=np.float64) <= 0.0)) and float_shares and float_shares > 0.0:
        eff_tr = np.clip((np.asarray(volumes, dtype=np.float64) / float(float_shares)) * 100.0, 0.0, 100.0)

    atr20_pct = float(momentum_row.get("atr20_pct", 0.0))
    cyq = calc_cyq_distribution(
        highs=highs,
        lows=lows,
        closes=closes,
        turnover_rates=eff_tr,
        volumes=volumes,
        lookback=210,
        atr20_pct=atr20_pct,
    )

    mom_score = float(momentum_row["momentum_gene_score"])
    flow_score = float(momentum_row["flow_resonance_score"])
    pre_weight_sum = WEIGHT_MOMENTUM_GENE + WEIGHT_FLOW_RESONANCE + WEIGHT_CYQ_BREAKOUT
    stage2_score = round(
        (
            mom_score * WEIGHT_MOMENTUM_GENE
            + flow_score * WEIGHT_FLOW_RESONANCE
            + cyq.cyq_score * WEIGHT_CYQ_BREAKOUT
        )
        / pre_weight_sum,
        2,
    )

    pos_plan = calculate_single_stock_position(last_c, risk_cfg=risk_cfg or SmallCapRiskConfig())
    tags = _build_aggressive_tags(momentum_row)

    return StrategyEvalResult(
        symbol=symbol,
        latest_date=str(momentum_row["latest_date"]),
        latest_close=round(last_c, 3),
        pct_chg_1d=round(float(momentum_row["pct_chg_1d"]), 2),
        ma5=ma5,
        ma10=ma10,
        ma20=ma20,
        ma60=ma60,
        bias_ma5_pct=bias_ma5,
        avg_amplitude_20d=float(momentum_row["avg_amplitude_20d"]),
        avg_turnover_5d=float(momentum_row["avg_turnover_5d"]),
        latest_turnover=float(momentum_row["latest_turnover"]),
        max_gain_20d=float(momentum_row["max_gain_20d"]),
        median_amount_20d=float(momentum_row["median_amount_20d"]),
        rps_5=float(momentum_row["rps_5"]),
        rps_20=float(momentum_row["rps_20"]),
        rps_60=float(momentum_row.get("rps_60", 50.0)),
        dd_from_20h_pct=float(momentum_row.get("dd_from_20h_pct", 0.0)),
        vol_ratio_5d=float(momentum_row.get("vol_ratio_5d", 1.0)),
        ma20_up=bool(momentum_row.get("ma20_up", False)),
        bull_ma_aligned=bool(momentum_row.get("bull_ma_aligned", False)),
        above_ma20=bool(momentum_row.get("above_ma20", ma20 is not None and last_c >= ma20)),
        atr5_pct=float(momentum_row.get("atr5_pct", 0.0)),
        atr_ratio_5_20=float(momentum_row.get("atr_ratio_5_20", 1.0)),
        atr5_pct_rank_60d=float(momentum_row.get("atr5_pct_rank_60d", 50.0)),
        is_shrink_pullback=bool(momentum_row.get("is_shrink_pullback", False)),
        is_atr_contraction=bool(momentum_row.get("is_atr_contraction", False)),
        scoring_mode=str(momentum_row.get("scoring_mode") or scoring_mode),
        limit_up_count_20d=int(momentum_row["limit_up_count_20d"]),
        big_yang_count_20d=int(momentum_row["big_yang_count_20d"]),
        hit_high_20d=bool(momentum_row["hit_high_20d"]),
        hit_high_60d=bool(momentum_row["hit_high_60d"]),
        vol_ratio_5_20=float(momentum_row["vol_ratio_5_20"]),
        vol_ratio_today=float(momentum_row["vol_ratio_today"]),
        close_strength=float(momentum_row["close_strength"]),
        main_concept=str(momentum_row["main_concept"]),
        matched_concepts=list(momentum_row.get("matched_concepts") or []),
        main_net_inflow_3d=float(momentum_row.get("main_net_inflow_3d", 0.0)),
        atr20_pct=atr20_pct,
        momentum_gene_score=mom_score,
        flow_resonance_score=flow_score,
        cyq=cyq,
        stage2_score=stage2_score,
        hot_rank=_safe_opt_int(momentum_row.get("hot_rank")),
        skyrocket_rank=_safe_opt_int(momentum_row.get("skyrocket_rank")),
        hot_rank_change=int(momentum_row.get("hot_rank_change") or 0),
        is_new_hot=bool(momentum_row.get("is_new_hot", False)),
        is_skyrocket=bool(momentum_row.get("is_skyrocket", False)),
        hot_bonus_score=float(momentum_row.get("hot_bonus_score", 0.0) or 0.0),
        position_plan=pos_plan,
        hit_tags=tags,
    )


def screen_universe_factors(
    bars_df: pd.DataFrame,
    symbols: Sequence[str] | None = None,
    top_n: int = 80,
    as_of_date: str | None = None,
    momentum_df: pd.DataFrame | None = None,
    hot_concept_map: Dict[str, List[str]] | None = None,
    money_flow_map: Dict[str, float] | None = None,
    float_shares_map: Dict[str, float] | None = None,
    hot_signal_map: Dict[str, Dict[str, Any]] | None = None,
    risk_cfg: SmallCapRiskConfig | None = None,
    scoring_mode: str = "v2_trend",
) -> List[StrategyEvalResult]:
    """
    对通过 Stage 1 硬筛的股票池执行全市场横截面趋势低换手四维（含归一化 210 日 CYQ）初筛排序。
    """
    if bars_df is None or bars_df.empty:
        return []

    eff_as_of = (as_of_date or pd.Timestamp(bars_df["dt"].max()).strftime("%Y-%m-%d")).strip()[:10]
    mom_df = (
        momentum_df
        if momentum_df is not None and not momentum_df.empty
        else compute_cross_section_momentum(
            bars_df,
            as_of_date=eff_as_of,
            hot_concept_map=hot_concept_map,
            money_flow_map=money_flow_map,
            float_shares_map=float_shares_map,
            hot_signal_map=hot_signal_map,
            scoring_mode=scoring_mode,
        )
    )
    if mom_df.empty:
        return []

    cutoff_ts = pd.Timestamp(f"{eff_as_of} 23:59:59")
    work = bars_df.loc[bars_df["dt"] <= cutoff_ts]
    if symbols is not None:
        sym_set = set(symbols)
        work = work.loc[work["symbol"].isin(sym_set)]
    if work.empty:
        return []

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

    change_idx = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(sym_arr)]))
    fs_lookup = float_shares_map or {}
    r_cfg = risk_cfg or SmallCapRiskConfig()

    results: List[StrategyEvalResult] = []
    for s, e in zip(starts, ends):
        if e - s < 20:
            continue
        sym = str(sym_arr[s])
        if sym not in mom_df.index:
            continue
        m_row = mom_df.loc[sym].to_dict()
        res = evaluate_stock_factors(
            symbol=sym,
            dts=dt_arr[s:e],
            opens=open_arr[s:e],
            highs=high_arr[s:e],
            lows=low_arr[s:e],
            closes=close_arr[s:e],
            volumes=vol_arr[s:e],
            turnover_rates=(tr_arr[s:e] if tr_arr is not None else None),
            amounts=amt_arr[s:e],
            momentum_row=m_row,
            float_shares=fs_lookup.get(sym),
            risk_cfg=r_cfg,
            scoring_mode=scoring_mode,
        )
        results.append(res)

    results.sort(
        key=lambda r: (r.stage2_score, r.momentum_gene_score, r.flow_resonance_score, r.rps_20),
        reverse=True,
    )
    return results[: max(1, int(top_n))] if top_n > 0 else results
