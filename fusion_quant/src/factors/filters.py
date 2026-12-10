"""一级激进高弹性硬过滤与通达信扫雷复核模块（沪深主板/ST/停牌/价格/振幅/换手/爆发/无量一字板/解禁）。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from src.config import AppSettings, BurstSwingFilterConfig
from src.data.adata_client import ADataClient
from src.data.normalizer import normalize_symbol
from src.data.universe import (
    UniversePolicy,
    check_symbol_allowed,
    classify_stock_board,
    is_st_or_delisting_name,
)
from src.factors.momentum import compute_cross_section_momentum

logger = logging.getLogger(__name__)


@dataclass
class BaseFilterConfig:
    """
    全市场一级激进高弹性 + V2_TREND 趋势低换手确定性过滤阈值配置：
    - 沪深主板非 ST 双保险；
    - 股价 <= 155 元（确保次日涨停 +10% 含手续费仍可买入 1 手 100 股）；
    - 近 20 日均振幅 >= 3.8%、近 5 日均换手 >= 3.0%、近 20 日最大单日涨幅 >= 5.0%；
    - 近 20 日中位成交额 >= 1 亿元（严禁设置成交额上限与 1 年低位上限）；
    - 剔除当日无量一字涨停（high == low 且涨停且当日换手率 < 2.0%）；
    - V2_TREND 去高潮化硬门控（Step 2 184 天 Walk-Forward 胜出）：
      多头排列(C>MA20>MA60 & MA20向上) + 双强(RPS20>=80 & RPS60>=70)
      + 非当日涨停/杀跌(pct_1d ∈ [-4%, +6.5%]) + MA5乖离<=8% + 换手<=14% + 20日涨停<=3。
    """

    strategy_version: str = "v2_trend"
    enable_v2_trend_gate: bool = True
    universe_mode: str = "main_board"
    exclude_st: bool = True
    allow_chinext: bool = False
    allow_star: bool = False
    allow_bse: bool = False
    min_listing_bars: int = 60
    max_stale_calendar_days: int = 10
    max_stock_price: float = 155.0
    min_avg_amplitude_20d: float = 0.038
    min_avg_turnover_5d: float = 0.03
    min_single_day_gain_20d: float = 0.05
    min_median_amount_20d: float = 100_000_000.0
    exclude_one_word_low_vol_limit_up: bool = True
    max_lifting_ratio_pct: float = 5.0
    min_tdx_safe_score: float = 55.0
    # V2_TREND 去高潮化与反天量换手门控参数
    v2_require_bull_ma: bool = True
    v2_min_rps_20: float = 80.0
    v2_min_rps_60: float = 70.0
    v2_min_pct_chg_1d: float = -4.0
    v2_max_pct_chg_1d: float = 6.5
    v2_max_bias_ma5_pct: float = 8.0
    v2_max_turnover: float = 0.14
    v2_max_limit_up_20d: int = 3
    # 横截面样本数达到该阈值才启用 RPS20/RPS60 百分位淘汰（避免手工指定少数标的跑批时内部错杀）
    v2_min_cross_section_size: int = 30

    def to_universe_policy(self) -> UniversePolicy:
        """导出与源头同步一致的股票池板块/ST 准入策略。"""
        return UniversePolicy(
            universe_mode=self.universe_mode,
            exclude_st=self.exclude_st,
            allow_chinext=self.allow_chinext,
            allow_star=self.allow_star,
            allow_bse=self.allow_bse,
        )

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "BaseFilterConfig":
        """基于全局 AppSettings 构造主线高弹性与 V2_TREND 硬筛配置。"""
        af = settings.aggressive_filter
        eff_ver = str(af.strategy_version or "v2_trend").strip().lower()
        return cls(
            strategy_version=eff_ver,
            enable_v2_trend_gate=(eff_ver != "v1_legacy"),
            universe_mode=settings.universe_mode,
            exclude_st=settings.exclude_st,
            allow_chinext=settings.allow_chinext,
            allow_star=settings.allow_star,
            allow_bse=settings.allow_bse,
            max_stock_price=af.max_stock_price,
            min_avg_amplitude_20d=af.min_avg_amplitude_20d,
            min_avg_turnover_5d=af.min_avg_turnover_5d,
            min_single_day_gain_20d=af.min_single_day_gain_20d,
            min_median_amount_20d=af.min_median_amount_20d,
            max_lifting_ratio_pct=af.max_lifting_ratio_pct,
            min_tdx_safe_score=af.min_tdx_safe_score,
            v2_require_bull_ma=af.v2_require_bull_ma,
            v2_min_rps_20=af.v2_min_rps_20,
            v2_min_rps_60=af.v2_min_rps_60,
            v2_min_pct_chg_1d=af.v2_min_pct_chg_1d,
            v2_max_pct_chg_1d=af.v2_max_pct_chg_1d,
            v2_max_bias_ma5_pct=af.v2_max_bias_ma5_pct,
            v2_max_turnover=af.v2_max_turnover,
            v2_max_limit_up_20d=af.v2_max_limit_up_20d,
        )


def evaluate_v2_trend_gate(
    row: Dict[str, Any] | pd.Series,
    cfg: BaseFilterConfig | None = None,
    *,
    check_cross_section_rps: bool = True,
) -> Tuple[bool, List[str]]:
    """
    V2_TREND 趋势低换手硬门控单一真相源（供全市场 Stage 1 漏斗与单股体检复用）：
    返回 (是否通过 V2_TREND 门控, 未通过原因列表)。
    """
    c = cfg or BaseFilterConfig()
    reasons: List[str] = []

    bull_ma = row.get("bull_ma_aligned")
    if bull_ma is None:
        close_v = row.get("close", row.get("latest_close"))
        ma20_v = row.get("ma20")
        ma60_v = row.get("ma60")
        ma20_up = bool(row.get("ma20_up", False))
        bull_ma = bool(
            close_v is not None
            and ma20_v is not None
            and ma60_v is not None
            and not pd.isna(ma20_v)
            and not pd.isna(ma60_v)
            and float(close_v) > float(ma20_v)
            and float(ma20_v) > float(ma60_v)
            and ma20_up
        )
    if c.v2_require_bull_ma and not bool(bull_ma):
        reasons.append("非V2均线多头主升(需C>MA20>MA60且MA20向上)")

    if check_cross_section_rps:
        rps20 = float(row.get("rps_20") or 0.0)
        rps60 = float(row.get("rps_60") or 0.0)
        if rps20 < float(c.v2_min_rps_20):
            reasons.append(f"V2中期强度不足(RPS20={rps20:.1f}<{c.v2_min_rps_20:.0f})")
        if rps60 < float(c.v2_min_rps_60):
            reasons.append(f"V2长期强度不足(RPS60={rps60:.1f}<{c.v2_min_rps_60:.0f})")

    pct1d = float(row.get("pct_chg_1d") or 0.0)
    if pct1d < float(c.v2_min_pct_chg_1d) or pct1d > float(c.v2_max_pct_chg_1d):
        reasons.append(
            f"V2当日涨跌幅越界({pct1d:+.2f}%∉[{c.v2_min_pct_chg_1d:+.1f}%,{c.v2_max_pct_chg_1d:+.1f}%]，剔除追涨停与破位)"
        )

    bias5 = row.get("bias_ma5_pct")
    if bias5 is not None and not pd.isna(bias5) and float(bias5) > float(c.v2_max_bias_ma5_pct):
        reasons.append(f"V2乖离偏高(MA5乖离{float(bias5):+.2f}%>{c.v2_max_bias_ma5_pct:.1f}%)")

    turn = float(row.get("latest_turnover") or 0.0)
    if turn > float(c.v2_max_turnover):
        reasons.append(f"V2天量高换手禁区(换手{turn * 100:.2f}%>{c.v2_max_turnover * 100:.0f}%)")

    lu_cnt = int(row.get("limit_up_count_20d") or 0)
    if lu_cnt > int(c.v2_max_limit_up_20d):
        reasons.append(f"V2连板透支淘汰(20日{lu_cnt}板>{c.v2_max_limit_up_20d})")

    return len(reasons) == 0, reasons


def evaluate_burst_swing_gate(
    row: Dict[str, Any] | pd.Series,
    cfg: BurstSwingFilterConfig | None = None,
    *,
    check_cross_section_rps: bool = True,
) -> Tuple[bool, List[str]]:
    """
    BURST_SWING 短线「打板 + 爆发波段」硬门控（与 V2_TREND 平行，专为短线抓主升突破设计）：
    - 放开涨幅上限至 +10.5%（全面放行首板/连板/爆发大阳线）及 MA5 乖离至 16%；
    - 不硬卡 MA60 慢牛排列，仅校验股价收盘重返 MA20、强收盘 (>=0.65)、活跃换手 [4%, 28%] 及爆发股性基因。
    """
    c = cfg or BurstSwingFilterConfig()
    reasons: List[str] = []

    if c.require_above_ma20:
        above_ma20 = row.get("above_ma20")
        if above_ma20 is None:
            close_v = row.get("close", row.get("latest_close"))
            ma20_v = row.get("ma20")
            above_ma20 = bool(
                close_v is not None
                and ma20_v is not None
                and not pd.isna(ma20_v)
                and float(close_v) >= float(ma20_v)
            )
        if not bool(above_ma20):
            reasons.append("尚未收复短线MA20生命线")

    if check_cross_section_rps:
        rps20 = float(row.get("rps_20") or 0.0)
        if rps20 < float(c.min_rps_20):
            reasons.append(f"短线强度不足(RPS20={rps20:.1f}<{c.min_rps_20:.0f})")

    pct1d = float(row.get("pct_chg_1d") or 0.0)
    if pct1d < float(c.min_pct_chg_1d) or pct1d > float(c.max_pct_chg_1d):
        reasons.append(f"当日涨跌幅越界({pct1d:+.2f}%∉[{c.min_pct_chg_1d:+.1f}%,{c.max_pct_chg_1d:+.1f}%])")

    cs = float(row.get("close_strength") or 0.0)
    if cs < float(c.min_close_strength):
        reasons.append(f"收盘强度偏弱带长上影(cs={cs:.2f}<{c.min_close_strength:.2f})")

    bias5 = row.get("bias_ma5_pct")
    if bias5 is not None and not pd.isna(bias5) and float(bias5) > float(c.max_bias_ma5_pct):
        reasons.append(f"短期乖离过度透支(MA5乖离{float(bias5):+.2f}%>{c.max_bias_ma5_pct:.1f}%)")

    turn = float(row.get("latest_turnover") or 0.0)
    if turn < float(c.min_turnover) or turn > float(c.max_turnover):
        reasons.append(
            f"换手率超出爆发区间({turn * 100:.2f}%∉[{c.min_turnover * 100:.0f}%,{c.max_turnover * 100:.0f}%])"
        )

    vr520 = float(row.get("vol_ratio_5_20") or 0.0)
    if vr520 < float(c.min_vol_ratio_5_20):
        reasons.append(f"量能未持续放大(5/20量比={vr520:.2f}<{c.min_vol_ratio_5_20:.2f})")

    burst_gene = int(row.get("limit_up_count_20d") or 0) + int(row.get("big_yang_count_20d") or 0)
    if burst_gene < int(c.min_burst_gene_20d):
        reasons.append(f"近20日缺少涨停或大阳爆发基因(次数={burst_gene}<{c.min_burst_gene_20d})")

    return len(reasons) == 0, reasons


@dataclass
class UniverseFilterResult:
    """基础池激进硬过滤输出结构。"""

    passed_symbols: List[str]
    rejected: Dict[str, List[str]] = field(default_factory=dict)
    metrics_by_symbol: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    market_latest_dt: pd.Timestamp | None = None
    lifting_status: str = "ok"
    board_rejected_count: int = 0
    st_rejected_count: int = 0
    price_rejected_count: int = 0
    amplitude_rejected_count: int = 0
    turnover_rejected_count: int = 0
    gain_rejected_count: int = 0
    one_word_limit_up_rejected_count: int = 0
    v2_trend_rejected_count: int = 0
    universe_policy: Dict[str, Any] = field(default_factory=dict)


def build_lifting_risk_map(lifting_df: pd.DataFrame | None) -> Dict[str, Dict[str, Any]]:
    """将 adata 近一月限售解禁表聚合为 {symbol: {max_ratio_pct, total_ratio_pct, lift_dates}}。"""
    if lifting_df is None or lifting_df.empty:
        return {}

    risk_map: Dict[str, Dict[str, Any]] = {}
    code_col = "stock_code" if "stock_code" in lifting_df.columns else ("symbol" if "symbol" in lifting_df.columns else None)
    ratio_col = "ratio" if "ratio" in lifting_df.columns else ("lift_ratio" if "lift_ratio" in lifting_df.columns else None)
    date_col = "lift_date" if "lift_date" in lifting_df.columns else None

    if code_col is None or ratio_col is None:
        return {}

    for row in lifting_df.itertuples(index=False):
        raw_code = getattr(row, code_col, "")
        try:
            sym = normalize_symbol(str(raw_code))
        except ValueError:
            continue
        ratio_val = pd.to_numeric(getattr(row, ratio_col, 0.0), errors="coerce")
        ratio_f = float(ratio_val) if pd.notna(ratio_val) else 0.0
        lift_dt = str(getattr(row, date_col, "")) if date_col else ""

        entry = risk_map.setdefault(sym, {"max_ratio_pct": 0.0, "total_ratio_pct": 0.0, "lift_dates": []})
        entry["max_ratio_pct"] = max(entry["max_ratio_pct"], ratio_f)
        entry["total_ratio_pct"] = round(entry["total_ratio_pct"] + ratio_f, 2)
        if lift_dt:
            entry["lift_dates"].append(lift_dt)
    return risk_map


def _is_st_or_delisting(name: str) -> bool:
    return is_st_or_delisting_name(name)


def run_base_universe_filter(
    bars_df: pd.DataFrame,
    stock_names: Dict[str, str] | None = None,
    lifting_df: pd.DataFrame | None = None,
    config: BaseFilterConfig | None = None,
    lifting_status: str = "ok",
    momentum_df: pd.DataFrame | None = None,
    float_shares_map: Dict[str, float] | None = None,
    burst_config: BurstSwingFilterConfig | None = None,
) -> UniverseFilterResult:
    """
    基于本地 Parquet 日线全市场执行激进主线高弹性一级硬过滤：
    0. 沪深主板非 ST 双保险；
    1. 有效 K 线 >= min_listing_bars 且非停牌断档；
    2. 股价 <= max_stock_price（默认 155 元，确保 2 万资金次日涨停含费仍可买 1 手）；
    3. 近 20 日中位成交额 >= min_median_amount_20d（1 亿元，严禁设成交额上限）；
    4. 近 20 日均振幅 >= min_avg_amplitude_20d（3.8%）；
    5. 近 5 日均换手率 >= min_avg_turnover_5d（3.0%，精准滤除低波大金融蓝筹）；
    6. 近 20 日最大单日涨幅 >= min_single_day_gain_20d（5.0%）；
    7. 剔除当日无量一字涨停（high == low 且涨停且当日换手率 < 2.0%）；
    8. 剔除近 1 月大额限售解禁（>= 5.0%）。
    """
    cfg = config or BaseFilterConfig()
    policy = cfg.to_universe_policy()
    if bars_df is None or bars_df.empty:
        return UniverseFilterResult(
            passed_symbols=[],
            lifting_status=lifting_status,
            universe_policy=policy.to_dict(),
        )

    names_map = stock_names or {}
    lifting_map = build_lifting_risk_map(lifting_df)
    allowed_boards = policy.allowed_boards()

    market_latest_dt = pd.Timestamp(bars_df["dt"].max()).as_unit("ns")
    market_latest_str = market_latest_dt.strftime("%Y-%m-%d")
    stale_cutoff = market_latest_dt - pd.Timedelta(days=int(cfg.max_stale_calendar_days))

    mom_df = (
        momentum_df
        if momentum_df is not None and not momentum_df.empty
        else compute_cross_section_momentum(
            bars_df,
            as_of_date=market_latest_str,
            float_shares_map=float_shares_map,
            scoring_mode=cfg.strategy_version,
        )
    )

    passed: List[str] = []
    rejected: Dict[str, List[str]] = {}
    metrics_by_symbol: Dict[str, Dict[str, Any]] = {}

    board_rejected_count = 0
    st_rejected_count = 0
    price_rejected_count = 0
    amplitude_rejected_count = 0
    turnover_rejected_count = 0
    gain_rejected_count = 0
    one_word_limit_up_rejected_count = 0
    v2_trend_rejected_count = 0
    apply_v2_gate = bool(cfg.enable_v2_trend_gate and str(cfg.strategy_version).strip().lower() != "v1_legacy")
    has_cross_section = len(mom_df) >= max(2, int(cfg.v2_min_cross_section_size))

    for sym, row in mom_df.iterrows():
        sym_str = str(sym)
        name = names_map.get(sym_str, "")
        bars_cnt = int(row["bars_count"])
        last_dt = pd.Timestamp(str(row["latest_date"]))
        last_close = float(row["close"])
        med_amt = float(row["median_amount_20d"])
        avg_amp_20d = float(row["avg_amplitude_20d"])
        avg_turn_5d = float(row["avg_turnover_5d"])
        latest_turn = float(row["latest_turnover"])
        max_gain_20d = float(row["max_gain_20d"])
        is_one_word_low_vol = bool(row["is_one_word_low_vol_limit_up"])
        lift_info = lifting_map.get(sym_str)
        board = classify_stock_board(sym_str)

        reasons: List[str] = []
        _allowed, policy_reasons = check_symbol_allowed(sym_str, name=name, policy=policy)
        if board not in allowed_boards:
            board_rejected_count += 1
        if cfg.exclude_st and name and _is_st_or_delisting(name):
            st_rejected_count += 1
        reasons.extend(policy_reasons)

        if bars_cnt < cfg.min_listing_bars:
            reasons.append(f"有效K线不足({bars_cnt}<{cfg.min_listing_bars})")
        if last_dt < stale_cutoff:
            reasons.append(f"疑似停牌/数据断档(最新{last_dt.strftime('%Y-%m-%d')})")
        if last_close > cfg.max_stock_price:
            price_rejected_count += 1
            reasons.append(f"股价超2万单手上限({last_close:.2f}>{cfg.max_stock_price:.1f})")
        if med_amt < cfg.min_median_amount_20d:
            reasons.append(
                f"流动性不足(20日中位成交额{med_amt / 1e8:.2f}亿<{cfg.min_median_amount_20d / 1e8:.2f}亿)"
            )
        if avg_amp_20d < cfg.min_avg_amplitude_20d:
            amplitude_rejected_count += 1
            reasons.append(
                f"低波股性淘汰(20日均振幅{avg_amp_20d * 100:.2f}%<{cfg.min_avg_amplitude_20d * 100:.2f}%)"
            )
        if avg_turn_5d < cfg.min_avg_turnover_5d:
            turnover_rejected_count += 1
            reasons.append(
                f"低换手蓝筹淘汰(5日均换手{avg_turn_5d * 100:.2f}%<{cfg.min_avg_turnover_5d * 100:.2f}%)"
            )
        if max_gain_20d < cfg.min_single_day_gain_20d:
            gain_rejected_count += 1
            reasons.append(
                f"缺乏单日爆发力(20日最大涨幅{max_gain_20d * 100:.2f}%<{cfg.min_single_day_gain_20d * 100:.1f}%)"
            )
        if cfg.exclude_one_word_low_vol_limit_up and is_one_word_low_vol:
            one_word_limit_up_rejected_count += 1
            reasons.append(f"当日无量一字涨停无法买入(换手{latest_turn * 100:.2f}%<2.0%)")
        if lift_info and lift_info["total_ratio_pct"] >= cfg.max_lifting_ratio_pct:
            reasons.append(f"近1月大额解禁({lift_info['total_ratio_pct']:.2f}%>={cfg.max_lifting_ratio_pct:.1f}%)")

        v2_ok, v2_reasons = evaluate_v2_trend_gate(row, cfg, check_cross_section_rps=has_cross_section)
        burst_ok, burst_reasons = evaluate_burst_swing_gate(
            row, burst_config, check_cross_section_rps=has_cross_section
        )
        eff_ver = str(cfg.strategy_version).strip().lower()
        if eff_ver == "burst_swing":
            if not reasons and not burst_ok:
                v2_trend_rejected_count += 1
                reasons.extend(burst_reasons)
        elif apply_v2_gate and not reasons and not v2_ok:
            v2_trend_rejected_count += 1
            reasons.extend(v2_reasons)

        metrics_by_symbol[sym_str] = {
            "name": name or sym_str,
            "board": board,
            "bars_count": bars_cnt,
            "last_dt": last_dt.strftime("%Y-%m-%d"),
            "last_close": round(last_close, 3),
            "median_amount_20d_yi": round(med_amt / 1e8, 3),
            "avg_amplitude_20d": round(avg_amp_20d, 6),
            "avg_turnover_5d": round(avg_turn_5d, 6),
            "latest_turnover": round(latest_turn, 6),
            "max_gain_20d": round(max_gain_20d, 6),
            "lifting_ratio_pct": lift_info["total_ratio_pct"] if lift_info else 0.0,
            "v2_trend_qualified": v2_ok,
            "v2_reject_reasons": v2_reasons,
            "burst_swing_qualified": burst_ok,
            "burst_reject_reasons": burst_reasons,
        }

        if reasons:
            rejected[sym_str] = reasons
        else:
            passed.append(sym_str)

    return UniverseFilterResult(
        passed_symbols=passed,
        rejected=rejected,
        metrics_by_symbol=metrics_by_symbol,
        market_latest_dt=market_latest_dt,
        lifting_status=lifting_status,
        board_rejected_count=board_rejected_count,
        st_rejected_count=st_rejected_count,
        price_rejected_count=price_rejected_count,
        amplitude_rejected_count=amplitude_rejected_count,
        turnover_rejected_count=turnover_rejected_count,
        gain_rejected_count=gain_rejected_count,
        one_word_limit_up_rejected_count=one_word_limit_up_rejected_count,
        v2_trend_rejected_count=v2_trend_rejected_count,
        universe_policy=policy.to_dict(),
    )


def apply_mine_clearance_filter(
    symbols: Sequence[str],
    adata_client: ADataClient | None,
    min_safe_score: float = 55.0,
    warn_safe_score: float = 70.0,
    cache_date: str | None = None,
) -> Tuple[List[str], Dict[str, str], Dict[str, Dict[str, Any]]]:
    """
    对收窄后的候选池执行通达信扫雷红黄牌分层复核（带按日缓存与失效降级兜底）：
    - 红牌硬剔除：命中退市/财务造假/非标/立案处罚等致命项，或安全分 < min_safe_score（默认 55.0）；
    - 黄牌软预警：无致命项且安全分处于 [min_safe_score, warn_safe_score)（如 55~70），放行并打标 yellow_warn。
    """
    passed: List[str] = []
    rejected: Dict[str, str] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    for sym in symbols:
        norm_sym = normalize_symbol(sym)
        if adata_client is None:
            summaries[norm_sym] = {
                "symbol": norm_sym,
                "status": "skipped_offline",
                "score": None,
                "risk_count": 0,
                "has_high_risk": False,
                "risk_tier": "skipped_offline",
                "severe_hits": [],
            }
            passed.append(norm_sym)
            continue

        try:
            summary = adata_client.get_mine_clearance_summary(
                norm_sym,
                min_safe_score=min_safe_score,
                cache_date=cache_date,
            )
        except Exception as exc:
            logger.warning("扫雷复核 %s 异常，降级放行: %s", norm_sym, exc)
            summary = {
                "symbol": norm_sym,
                "status": "unavailable",
                "score": None,
                "risk_count": 0,
                "has_high_risk": False,
                "severe_hits": [],
            }

        sc_val = summary.get("score")
        is_red = bool(summary.get("status") == "ok" and summary.get("has_high_risk"))
        is_yellow = bool(
            not is_red
            and summary.get("status") == "ok"
            and sc_val is not None
            and float(sc_val) < float(warn_safe_score)
        )
        risk_tier = "red_veto" if is_red else ("yellow_warn" if is_yellow else "clean")

        summaries[norm_sym] = {
            "symbol": norm_sym,
            "status": summary.get("status", "ok"),
            "score": sc_val,
            "risk_count": summary.get("risk_count", 0),
            "has_high_risk": bool(summary.get("has_high_risk", False)),
            "risk_tier": risk_tier,
            "severe_hits": list(summary.get("severe_hits") or []),
        }

        if is_red:
            severe = summary.get("severe_hits") or []
            reason = f"通达信扫雷红牌高风险(安全分={sc_val}" + (f", 命中={','.join(severe)}" if severe else "") + ")"
            rejected[norm_sym] = reason
        else:
            passed.append(norm_sym)

    return passed, rejected, summaries
