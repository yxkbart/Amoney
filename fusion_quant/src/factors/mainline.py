"""领涨主线 Top 15 × 概念内 Top 10 独立选股与跨主线共振引擎（纯本地秒算、零外网限流）。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.position_sizer import calculate_single_stock_position
from src.config import AppSettings, SmallCapRiskConfig, get_settings
from src.czsc_engine.adapter import analyze_multi_period
from src.data.normalizer import normalize_symbol, to_plain_code
from src.data.rate_limit import DailyLocalCache
from src.data.universe import UniversePolicy, check_symbol_allowed
from src.factors.cyq import calc_cyq_distribution
from src.factors.filters import (
    BaseFilterConfig,
    build_lifting_risk_map,
    evaluate_v2_trend_gate,
)
from src.factors.strategies import compute_v2_czsc_score

logger = logging.getLogger(__name__)

# 主线强度综合分固定四维权重（满分 100）
WEIGHT_MAINLINE_STRENGTH = 0.45
WEIGHT_MAINLINE_LIQUIDITY = 0.25
WEIGHT_MAINLINE_STRUCTURE = 0.20
WEIGHT_MAINLINE_RECOGNITION = 0.10


@dataclass
class MainlineFilterConfig:
    """概念内 Top 10 实战可买准入底线配置（纯沪深主板非 ST、适配 2 万元单手预算）。"""

    per_concept_top_n: int = 10  # 每个领涨主线概念最终保留前 N 只
    preselect_per_concept: int = 15  # 两段式初排每概念进入 CYQ/缠论精算的候选数
    max_stock_price: float = 155.0  # 股价硬上限（确保 2 万元涨停仍可买 1 手）
    min_median_amount_20d: float = 50_000_000.0  # 近 20 日中位成交额下限（5000 万元）
    min_listing_bars: int = 60  # 最少有效日 K 线数
    max_stale_calendar_days: int = 10  # 停牌/断档最大容忍自然日数
    exclude_one_word_low_vol_limit_up: bool = True  # 剔除当日无量一字涨停
    max_lifting_ratio_pct: float = 5.0  # 近 1 月解禁占比剔除上限（%）

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "MainlineFilterConfig":
        """基于全局配置构建概念内准入底线（股价/解禁对齐全局，流动性放宽至 5000 万避免小概念凑不满）。"""
        af = settings.aggressive_filter
        return cls(
            max_stock_price=float(af.max_stock_price),
            max_lifting_ratio_pct=float(af.max_lifting_ratio_pct),
        )


def score_mainline_strength(
    rps_5: float,
    rps_20: float,
    concept_ret5_pct_rank: float,
) -> float:
    """
    计算第一维「短中期领涨强度分」（0~100，45% 权重）：
    融合全市场 RPS5（0.35）、RPS20（0.40）与概念内近 5 日相对领涨分位（0.25）。
    """
    r5 = min(100.0, max(0.0, float(rps_5 or 0.0)))
    r20 = min(100.0, max(0.0, float(rps_20 or 0.0)))
    c_rk = min(100.0, max(0.0, float(concept_ret5_pct_rank or 50.0)))
    return round(min(100.0, max(0.0, r5 * 0.35 + r20 * 0.40 + c_rk * 0.25)), 2)


def score_mainline_liquidity_flow(
    vol_ratio_5_20: float,
    vol_ratio_today: float,
    close_strength: float,
    pct_chg_1d: float,
    median_amount_20d: float,
) -> float:
    """
    计算第二维「量价承接与流动性分」（0~100，25% 权重）：
    - 均量放大（最高 35 分）；
    - 收盘强度与承接（最高 35 分，放量长上影诱多扣 20 分）；
    - 中军成交额甜点 2~30 亿（最高 30 分）。
    """
    vr520 = float(vol_ratio_5_20 or 0.0)
    vrt = float(vol_ratio_today or 0.0)
    cs = float(close_strength or 0.5)
    pct1d = float(pct_chg_1d or 0.0)
    med_amt = float(median_amount_20d or 0.0)

    # (a) 量能放大分（最高 35 分）
    if vr520 >= 1.6 or vrt >= 2.0:
        s_vol = 35.0
    elif vr520 >= 1.3 or vrt >= 1.5:
        s_vol = 28.0
    elif vr520 >= 1.05 or vrt >= 1.1:
        s_vol = 20.0
    elif vr520 >= 0.85:
        s_vol = 12.0
    else:
        s_vol = 6.0

    # (b) 收盘承接强度分（最高 35 分）
    if pct1d > 0.0:
        if cs >= 0.80:
            s_close = 35.0
        elif cs >= 0.65:
            s_close = 28.0
        elif cs >= 0.45:
            s_close = 19.0
        else:
            s_close = 9.0
    elif pct1d >= -2.5 and cs >= 0.55:
        # 温和回踩承接
        s_close = 20.0
    elif pct1d >= -4.0:
        s_close = 11.0
    else:
        s_close = 4.0

    # (c) 流动性中军分（最高 30 分）
    if 2e8 <= med_amt <= 30e8:
        s_liq = 30.0
    elif med_amt > 30e8:
        s_liq = 24.0
    elif 1e8 <= med_amt < 2e8:
        s_liq = 22.0
    elif 5e7 <= med_amt < 1e8:
        s_liq = 14.0
    else:
        s_liq = 6.0

    # (d) 放量长上影诱多惩罚（-20 分）
    penalty = 20.0 if ((vrt >= 1.5 or vr520 >= 1.45) and cs < 0.35) else 0.0
    return round(min(100.0, max(0.0, s_vol + s_close + s_liq - penalty)), 2)


def score_mainline_ma_health(
    bull_ma_aligned: bool,
    ma20_up: bool,
    bias_ma5_pct: float | None,
    dd_from_20h_pct: float,
) -> float:
    """计算均线结构与位置健康子分（0~100，供第三维结构筹码加权使用）。"""
    s = 0.0
    if bull_ma_aligned:
        s += 45.0
    elif ma20_up:
        s += 28.0
    else:
        s += 10.0

    bias = float(bias_ma5_pct) if bias_ma5_pct is not None and not pd.isna(bias_ma5_pct) else 0.0
    if -2.5 <= bias <= 6.5:
        s += 30.0
    elif 6.5 < bias <= 10.0:
        s += 18.0
    elif -5.0 <= bias < -2.5:
        s += 16.0
    else:
        s += 6.0

    dd = float(dd_from_20h_pct or 0.0)
    if -6.0 <= dd <= 0.0:
        s += 25.0
    elif -12.0 <= dd < -6.0:
        s += 16.0
    else:
        s += 8.0
    return round(min(100.0, max(0.0, s)), 2)


def score_mainline_structure_cyq(
    cyq_score: float,
    czsc_score: float,
    bull_ma_aligned: bool,
    ma20_up: bool,
    bias_ma5_pct: float | None,
    dd_from_20h_pct: float,
) -> float:
    """
    计算第三维「结构与筹码健康分」（0~100，20% 权重）：
    0.40 × 归一化 210 日 CYQ + 0.35 × czsc V2 结构分 + 0.25 × 均线位置健康分。
    """
    ma_s = score_mainline_ma_health(bull_ma_aligned, ma20_up, bias_ma5_pct, dd_from_20h_pct)
    raw = (
        min(100.0, max(0.0, float(cyq_score or 0.0))) * 0.40
        + min(100.0, max(0.0, float(czsc_score or 0.0))) * 0.35
        + ma_s * 0.25
    )
    return round(min(100.0, max(0.0, raw)), 2)


def score_mainline_recognition(
    matched_top15_count: int,
    hot_bonus_score: float,
    limit_up_count_20d: int,
    big_yang_count_20d: int,
    hit_high_20d: bool,
    hit_high_60d: bool,
) -> float:
    """
    计算第四维「辨识度与多主线共振分」（0~100，10% 权重）：
    - 跨主线共振（每多命中 1 条 Top 15 概念 +15 分，上限 40 分）；
    - 同花顺热股/飙升榜反派发加分映射（上限 35 分）；
    - 涨停/大阳与新高活跃基因（上限 25 分）。
    """
    extra_concepts = max(0, int(matched_top15_count or 1) - 1)
    s_cross = min(40.0, extra_concepts * 15.0)
    s_hot = min(35.0, max(0.0, float(hot_bonus_score or 0.0)) * (35.0 / 22.0))
    s_gene = min(15.0, int(limit_up_count_20d or 0) * 6.0) + min(8.0, int(big_yang_count_20d or 0) * 3.0)
    if hit_high_60d:
        s_gene += 5.0
    elif hit_high_20d:
        s_gene += 3.0
    s_gene = min(25.0, s_gene)
    return round(min(100.0, max(0.0, s_cross + s_hot + s_gene)), 2)


def compute_mainline_score(
    strength_score: float,
    liquidity_score: float,
    structure_score: float,
    recognition_score: float,
) -> float:
    """按 45/25/20/10 固定权重合成主线强度综合分（0~100）。"""
    raw = (
        float(strength_score) * WEIGHT_MAINLINE_STRENGTH
        + float(liquidity_score) * WEIGHT_MAINLINE_LIQUIDITY
        + float(structure_score) * WEIGHT_MAINLINE_STRUCTURE
        + float(recognition_score) * WEIGHT_MAINLINE_RECOGNITION
    )
    return round(min(100.0, max(0.0, raw)), 2)


def summarize_v2_status_tags(v2_ok: bool, v2_reasons: Sequence[str]) -> List[str]:
    """将 V2_TREND 门控原因压缩为适合前端卡片展示的短标签列表。"""
    if v2_ok:
        return ["V2低吸达标"]
    tags: List[str] = []
    for r in v2_reasons:
        txt = str(r or "")
        if "非V2均线多头" in txt:
            tags.append("非多头/刚启动")
        elif "中期强度不足" in txt:
            tags.append("RPS20<80")
        elif "长期强度不足" in txt:
            tags.append("RPS60<70")
        elif "当日涨跌幅越界" in txt:
            tags.append("当日涨跌越界")
        elif "乖离偏高" in txt:
            tags.append("高乖离>8%")
        elif "高换手禁区" in txt:
            tags.append("高换手>14%")
        elif "连板透支" in txt:
            tags.append("连板透支>3板")
        elif txt:
            tags.append(txt[:14])
    # 保序去重，最多保留 3 个核心标签
    dedup = list(dict.fromkeys(tags))
    return dedup[:3] if dedup else ["未过V2门控"]


def _read_cached_mine_summary(
    cache: DailyLocalCache | None,
    symbol: str,
    as_of_date: str,
    min_safe_score: float = 55.0,
    warn_safe_score: float = 70.0,
) -> Dict[str, Any]:
    """仅只读复用当日磁盘已缓存的通达信扫雷结果（绝不发外网请求）。"""
    if cache is None:
        return {"score": None, "risk_tier": "unknown"}
    code = to_plain_code(symbol)
    df = cache.get_dataframe("adata", f"mine_clearance_tdx_{code}", cache_date=as_of_date)
    if df is None:
        return {"score": None, "risk_tier": "unknown"}
    if df.empty:
        return {"score": 100.0, "risk_tier": "clean"}
    score_val: float | None = None
    if "score" in df.columns:
        scores = pd.to_numeric(df["score"], errors="coerce").dropna()
        if not scores.empty:
            score_val = float(scores.min())
    severe_keywords = ("退市", "财务造假", "非标", "保留意见", "无法表示意见", "否定意见", "资不抵债", "立案处罚")
    items = df.to_dict(orient="records")
    has_severe = False
    for it in items:
        text = " ".join(str(it.get(k, "")) for k in ("f_type", "s_type", "t_type", "reason"))
        if any(kw in text for kw in severe_keywords):
            has_severe = True
            break
    is_red = has_severe or (score_val is not None and score_val < float(min_safe_score))
    is_yellow = (not is_red) and (score_val is not None and score_val < float(warn_safe_score))
    tier = "red_veto" if is_red else ("yellow_warn" if is_yellow else "clean")
    return {"score": score_val, "risk_tier": tier}


def build_mainline_top15_top10(
    *,
    as_of_date: str,
    bars_df: pd.DataFrame,
    momentum_df: pd.DataFrame,
    top_concepts: Sequence[Mapping[str, Any]],
    hot_concept_map: Mapping[str, Sequence[str]],
    concept_constituents_map: Mapping[str, Sequence[str]] | None = None,
    stock_names: Mapping[str, str] | None = None,
    lifting_df: pd.DataFrame | None = None,
    float_shares_map: Mapping[str, float] | None = None,
    mine_summaries: Mapping[str, Mapping[str, Any]] | None = None,
    settings: AppSettings | None = None,
    mainline_cfg: MainlineFilterConfig | None = None,
    cache: DailyLocalCache | None = None,
) -> Dict[str, Any]:
    """
    基于全市场已向量化计算好的 momentum_df 与本地日线 bars_df，
    为领涨主线 Top 15 各自选出排名前 10 的主板实战可买股票，并聚合跨主线共振总榜。

    纯本地计算（不发任何外网请求），两段式先初排再仅对入围池精算 210 日 CYQ 与 czsc 日线缠论。
    """
    t0 = time.perf_counter()
    eff_date = str(as_of_date or "").strip()[:10]
    cfg = settings or get_settings()
    mcfg = mainline_cfg or MainlineFilterConfig.from_settings(cfg)
    base_cfg = BaseFilterConfig.from_settings(cfg)
    risk_cfg: SmallCapRiskConfig = cfg.small_cap_risk
    policy: UniversePolicy = UniversePolicy.from_settings(cfg)
    names_map = stock_names or {}
    fs_lookup = float_shares_map or {}
    mine_lookup = mine_summaries or {}
    lifting_map = build_lifting_risk_map(lifting_df)

    if (
        bars_df is None
        or bars_df.empty
        or momentum_df is None
        or momentum_df.empty
        or not top_concepts
    ):
        return {
            "as_of_date": eff_date,
            "concept_count": 0,
            "unique_top10_symbols_count": 0,
            "v2_qualified_unique_count": 0,
            "concepts": [],
            "flat_records": [],
            "cross_concept_leaders": [],
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    # 1. 构建「概念名 -> 全部成分股列表」映射（优先使用 concept_constituents_map，缺失时由 hot_concept_map 反向重建）
    by_concept_syms: Dict[str, List[str]] = {}
    if concept_constituents_map:
        for cname, syms in concept_constituents_map.items():
            norm_list: List[str] = []
            seen: set[str] = set()
            for raw_s in syms or []:
                try:
                    ns = normalize_symbol(str(raw_s))
                except ValueError:
                    continue
                if ns not in seen:
                    seen.add(ns)
                    norm_list.append(ns)
            by_concept_syms[str(cname)] = norm_list
    for raw_sym, c_list in (hot_concept_map or {}).items():
        try:
            ns = normalize_symbol(str(raw_sym))
        except ValueError:
            continue
        for cn in c_list or []:
            lst = by_concept_syms.setdefault(str(cn), [])
            if ns not in lst:
                lst.append(ns)

    # 2. 确定停牌截断日期与全市场横截面样本数（用于 V2 门控校验）
    market_latest_dt = pd.Timestamp(bars_df["dt"].max()).as_unit("ns")
    stale_cutoff = market_latest_dt - pd.Timedelta(days=int(mcfg.max_stale_calendar_days))
    has_cross_section = len(momentum_df) >= max(2, int(base_cfg.v2_min_cross_section_size))
    mom_index_set = set(momentum_df.index.astype(str).tolist())

    # 3. 逐个主线概念执行主板实战可买硬筛 + 第一阶段快速初排（取前 preselect_per_concept）
    concept_pre_entries: List[Dict[str, Any]] = []
    shortlisted_syms: set[str] = set()

    for c_idx, c_item in enumerate(top_concepts, start=1):
        c_name = str(c_item.get("name") or c_item.get("concept_name") or "").strip()
        if not c_name:
            continue
        c_code = str(c_item.get("index_code") or c_item.get("concept_code") or "").strip()
        c_ret5 = float(c_item.get("ret_5d_pct") or 0.0)
        raw_syms = by_concept_syms.get(c_name) or []
        const_total = int(c_item.get("constituent_total") or len(raw_syms))
        src_status = str(c_item.get("source_status") or ("ths" if raw_syms else "empty"))

        mainboard_syms = [s for s in raw_syms if s in mom_index_set]
        qualified_rows: List[Dict[str, Any]] = []

        for sym in mainboard_syms:
            row = momentum_df.loc[sym]
            name = str(names_map.get(sym) or sym)
            allowed, _ = check_symbol_allowed(sym, name=name, policy=policy)
            if not allowed:
                continue
            bars_cnt = int(row.get("bars_count") or 0)
            if bars_cnt < int(mcfg.min_listing_bars):
                continue
            last_dt = pd.Timestamp(str(row.get("latest_date") or eff_date))
            if last_dt < stale_cutoff:
                continue
            last_close = float(row.get("close") or 0.0)
            if last_close <= 0.0 or last_close > float(mcfg.max_stock_price):
                continue
            med_amt = float(row.get("median_amount_20d") or 0.0)
            if med_amt < float(mcfg.min_median_amount_20d):
                continue
            if mcfg.exclude_one_word_low_vol_limit_up and bool(row.get("is_one_word_low_vol_limit_up", False)):
                continue
            lift_info = lifting_map.get(sym)
            if lift_info and float(lift_info.get("total_ratio_pct", 0.0)) >= float(mcfg.max_lifting_ratio_pct):
                continue

            matched_c = list(row.get("matched_concepts") or hot_concept_map.get(sym) or [c_name])
            if c_name not in matched_c:
                matched_c = [c_name] + matched_c

            qualified_rows.append(
                {
                    "symbol": sym,
                    "name": name,
                    "row": row,
                    "ret_5d": float(row.get("ret_5d") or 0.0),
                    "matched_concepts": matched_c,
                }
            )

        # 计算概念内近 5 日相对涨幅百分位（0~100）
        if len(qualified_rows) == 1:
            qualified_rows[0]["concept_ret5_pct_rank"] = 50.0
        elif len(qualified_rows) > 1:
            ret5_series = pd.Series([q["ret_5d"] for q in qualified_rows])
            pct_ranks = (ret5_series.rank(pct=True, method="average") * 100.0).tolist()
            for q, rk in zip(qualified_rows, pct_ranks):
                q["concept_ret5_pct_rank"] = round(float(rk), 2)

        # 第一阶段快速初排（不依赖 CYQ/缠论，将 CYQ/缠论暂按 50 中性值估算后取前 preselect_per_concept）
        for q in qualified_rows:
            r = q["row"]
            s_str = score_mainline_strength(
                rps_5=float(r.get("rps_5") or 0.0),
                rps_20=float(r.get("rps_20") or 0.0),
                concept_ret5_pct_rank=q["concept_ret5_pct_rank"],
            )
            s_liq = score_mainline_liquidity_flow(
                vol_ratio_5_20=float(r.get("vol_ratio_5_20") or 0.0),
                vol_ratio_today=float(r.get("vol_ratio_today") or 0.0),
                close_strength=float(r.get("close_strength") or 0.5),
                pct_chg_1d=float(r.get("pct_chg_1d") or 0.0),
                median_amount_20d=float(r.get("median_amount_20d") or 0.0),
            )
            s_ma = score_mainline_ma_health(
                bull_ma_aligned=bool(r.get("bull_ma_aligned", False)),
                ma20_up=bool(r.get("ma20_up", False)),
                bias_ma5_pct=r.get("bias_ma5_pct"),
                dd_from_20h_pct=float(r.get("dd_from_20h_pct") or 0.0),
            )
            s_rec = score_mainline_recognition(
                matched_top15_count=len(q["matched_concepts"]),
                hot_bonus_score=float(r.get("hot_bonus_score") or 0.0),
                limit_up_count_20d=int(r.get("limit_up_count_20d") or 0),
                big_yang_count_20d=int(r.get("big_yang_count_20d") or 0),
                hit_high_20d=bool(r.get("hit_high_20d", False)),
                hit_high_60d=bool(r.get("hit_high_60d", False)),
            )
            q["strength_score"] = s_str
            q["liquidity_score"] = s_liq
            q["recognition_score"] = s_rec
            q["pre_score"] = compute_mainline_score(s_str, s_liq, s_ma, s_rec)

        qualified_rows.sort(
            key=lambda x: (
                x["pre_score"],
                float(x["row"].get("rps_20") or 0.0),
                x["ret_5d"],
                float(x["row"].get("median_amount_20d") or 0.0),
            ),
            reverse=True,
        )
        pre_pool = qualified_rows[: max(int(mcfg.per_concept_top_n), int(mcfg.preselect_per_concept))]
        for q in pre_pool:
            shortlisted_syms.add(q["symbol"])

        concept_pre_entries.append(
            {
                "concept_code": c_code,
                "concept_name": c_name,
                "concept_rank": c_idx,
                "ret_5d_pct": round(c_ret5, 2),
                "constituent_total": const_total,
                "mainboard_count": len(mainboard_syms),
                "qualified_count": len(qualified_rows),
                "source_status": src_status,
                "pre_pool": pre_pool,
            }
        )

    # 4. 仅对去重后的初筛入围股（约 70~120 只）一次性精算 210 日归一化 CYQ、czsc 日线缠论与 V2 门控
    cutoff_ts = pd.Timestamp(f"{eff_date} 23:59:59")
    sub_bars = bars_df.loc[
        (bars_df["dt"] <= cutoff_ts) & (bars_df["symbol"].isin(shortlisted_syms))
    ]
    sub_groups = {
        str(sym): grp.sort_values("dt")
        for sym, grp in sub_bars.groupby("symbol", sort=False)
    }

    enriched_cache: Dict[str, Dict[str, Any]] = {}
    for sym in sorted(shortlisted_syms):
        sym_df = sub_groups.get(sym)
        if sym_df is None or sym_df.empty:
            continue
        m_row = momentum_df.loc[sym]
        highs = sym_df["high"].to_numpy(dtype=np.float64, copy=False)
        lows = sym_df["low"].to_numpy(dtype=np.float64, copy=False)
        closes = sym_df["close"].to_numpy(dtype=np.float64, copy=False)
        vols = sym_df["volume"].to_numpy(dtype=np.float64, copy=False)
        tr_arr = (
            sym_df["turnover_rate"].to_numpy(dtype=np.float64, copy=False)
            if "turnover_rate" in sym_df.columns
            else None
        )
        fs_val = fs_lookup.get(sym)
        if (tr_arr is None or np.all(tr_arr <= 0.0)) and fs_val and float(fs_val) > 0.0:
            tr_arr = np.clip((vols / float(fs_val)) * 100.0, 0.0, 100.0)

        cyq_res = calc_cyq_distribution(
            highs=highs,
            lows=lows,
            closes=closes,
            turnover_rates=tr_arr,
            volumes=vols,
            lookback=210,
            atr20_pct=float(m_row.get("atr20_pct") or 0.0),
        )
        try:
            czsc_res = analyze_multi_period(sym_df, bars_60m_df=None, use_weekly_fallback=True)
            czsc_v2_score, czsc_v2_tags = compute_v2_czsc_score(czsc_res)
            zs_pos_label = str(getattr(czsc_res.daily, "zs_position_label", "") or "")
        except Exception as exc:
            logger.debug("主线引擎计算 %s 缠论结构失败，降级中性分: %s", sym, exc)
            czsc_v2_score, czsc_v2_tags, zs_pos_label = 50.0, [], ""

        v2_ok, v2_reasons = evaluate_v2_trend_gate(
            m_row, base_cfg, check_cross_section_rps=has_cross_section
        )
        v2_tags = summarize_v2_status_tags(v2_ok, v2_reasons)
        pos_plan = calculate_single_stock_position(float(m_row.get("close") or 0.0), risk_cfg=risk_cfg)

        # 扫雷信息：优先外部传入，其次仅只读复用当日磁盘缓存（零外网调用）
        if sym in mine_lookup and isinstance(mine_lookup[sym], Mapping):
            m_info = mine_lookup[sym]
            mine_score = m_info.get("score")
            mine_tier = str(m_info.get("risk_tier") or "unknown")
        else:
            cached_mine = _read_cached_mine_summary(
                cache,
                sym,
                as_of_date=eff_date,
                min_safe_score=base_cfg.min_tdx_safe_score,
            )
            mine_score = cached_mine["score"]
            mine_tier = cached_mine["risk_tier"]

        enriched_cache[sym] = {
            "cyq_score": float(cyq_res.cyq_score),
            "profit_ratio_pct": float(cyq_res.profit_ratio_pct),
            "czsc_score": float(czsc_v2_score),
            "czsc_v2_tags": czsc_v2_tags,
            "zs_position_label": zs_pos_label,
            "v2_qualified": bool(v2_ok),
            "v2_reject_tags": v2_tags,
            "v2_reject_reasons": v2_reasons,
            "planned_shares": int(pos_plan.shares),
            "planned_lots": int(pos_plan.lots),
            "capital_utilization_pct": float(pos_plan.capital_utilization_pct),
            "low_utilization_warning": bool(pos_plan.low_utilization_warning),
            "mine_score": mine_score,
            "mine_risk_tier": mine_tier,
        }

    # 5. 逐概念合成最终四维主线综合分并截断 Top 10
    concepts_out: List[Dict[str, Any]] = []
    sym_top10_concepts: Dict[str, List[str]] = {}

    for entry in concept_pre_entries:
        ranked_items: List[Dict[str, Any]] = []
        for q in entry["pre_pool"]:
            sym = q["symbol"]
            enr = enriched_cache.get(sym)
            if enr is None or enr["planned_shares"] < 100:
                continue
            r = q["row"]
            s_struct = score_mainline_structure_cyq(
                cyq_score=enr["cyq_score"],
                czsc_score=enr["czsc_score"],
                bull_ma_aligned=bool(r.get("bull_ma_aligned", False)),
                ma20_up=bool(r.get("ma20_up", False)),
                bias_ma5_pct=r.get("bias_ma5_pct"),
                dd_from_20h_pct=float(r.get("dd_from_20h_pct") or 0.0),
            )
            m_score = compute_mainline_score(
                strength_score=q["strength_score"],
                liquidity_score=q["liquidity_score"],
                structure_score=s_struct,
                recognition_score=q["recognition_score"],
            )
            hot_rk = r.get("hot_rank")
            sky_rk = r.get("skyrocket_rank")
            ranked_items.append(
                {
                    "as_of_date": eff_date,
                    "concept_code": entry["concept_code"],
                    "concept_name": entry["concept_name"],
                    "concept_rank": entry["concept_rank"],
                    "symbol": sym,
                    "stock_name": q["name"],
                    "name": q["name"],
                    "mainline_score": m_score,
                    "sub_scores": {
                        "strength_score": q["strength_score"],
                        "liquidity_score": q["liquidity_score"],
                        "structure_score": s_struct,
                        "recognition_score": q["recognition_score"],
                    },
                    "close_price": round(float(r.get("close") or 0.0), 3),
                    "latest_close": round(float(r.get("close") or 0.0), 3),
                    "pct_chg_1d": round(float(r.get("pct_chg_1d") or 0.0), 2),
                    "ret_5d_pct": round(float(q["ret_5d"]) * 100.0, 2),
                    "rps_5": round(float(r.get("rps_5") or 0.0), 2),
                    "rps_20": round(float(r.get("rps_20") or 0.0), 2),
                    "rps_60": round(float(r.get("rps_60") or 0.0), 2),
                    "latest_turnover": round(float(r.get("latest_turnover") or 0.0), 6),
                    "avg_turnover_5d": round(float(r.get("avg_turnover_5d") or 0.0), 6),
                    "bias_ma5_pct": (
                        round(float(r.get("bias_ma5_pct")), 2)
                        if r.get("bias_ma5_pct") is not None and not pd.isna(r.get("bias_ma5_pct"))
                        else None
                    ),
                    "vol_ratio_5_20": round(float(r.get("vol_ratio_5_20") or 0.0), 3),
                    "median_amount_20d_yi": round(float(r.get("median_amount_20d") or 0.0) / 1e8, 3),
                    "cyq_score": round(enr["cyq_score"], 2),
                    "czsc_score": round(enr["czsc_score"], 2),
                    "czsc_v2_tags": enr["czsc_v2_tags"],
                    "zs_position_label": enr["zs_position_label"],
                    "v2_qualified": enr["v2_qualified"],
                    "v2_reject_tags": enr["v2_reject_tags"],
                    "matched_concepts": q["matched_concepts"],
                    "hot_rank": int(hot_rk) if hot_rk is not None and not pd.isna(hot_rk) else None,
                    "skyrocket_rank": int(sky_rk) if sky_rk is not None and not pd.isna(sky_rk) else None,
                    "mine_score": enr["mine_score"],
                    "mine_risk_tier": enr["mine_risk_tier"],
                    "planned_shares": enr["planned_shares"],
                    "planned_lots": enr["planned_lots"],
                    "capital_utilization_pct": enr["capital_utilization_pct"],
                    "low_utilization_warning": enr["low_utilization_warning"],
                }
            )

        ranked_items.sort(
            key=lambda x: (
                x["mainline_score"],
                x["rps_20"],
                x["ret_5d_pct"],
                x["median_amount_20d_yi"],
            ),
            reverse=True,
        )
        top10_items = ranked_items[: max(1, int(mcfg.per_concept_top_n))]
        for rk_in, it in enumerate(top10_items, start=1):
            it["rank_in_concept"] = rk_in
            sym_top10_concepts.setdefault(it["symbol"], []).append(entry["concept_name"])

        concepts_out.append(
            {
                "as_of_date": eff_date,
                "concept_code": entry["concept_code"],
                "concept_name": entry["concept_name"],
                "concept_rank": entry["concept_rank"],
                "ret_5d_pct": entry["ret_5d_pct"],
                "constituent_total": entry["constituent_total"],
                "mainboard_count": entry["mainboard_count"],
                "qualified_count": entry["qualified_count"],
                "top10_count": len(top10_items),
                "source_status": entry["source_status"],
                "items": top10_items,
            }
        )

    # 6. 回填每条记录的「当日同时入选 Top 10 的主线数 (cross_concept_count)」并生成扁平记录与跨主线共振总榜
    flat_records: List[Dict[str, Any]] = []
    leader_by_sym: Dict[str, Dict[str, Any]] = {}

    for c_block in concepts_out:
        for it in c_block["items"]:
            sym = it["symbol"]
            top10_c_list = sym_top10_concepts.get(sym) or [c_block["concept_name"]]
            it["cross_concept_count"] = len(top10_c_list)
            it["top10_concepts"] = list(top10_c_list)
            flat_records.append(it)

            prev = leader_by_sym.get(sym)
            if prev is None or (
                it["mainline_score"],
                -it["rank_in_concept"],
                -it["concept_rank"],
            ) > (
                prev["mainline_score"],
                -prev["best_rank_in_concept"],
                -prev["best_concept_rank"],
            ):
                best_rank = min(int(prev["best_rank_in_concept"]), int(it["rank_in_concept"])) if prev else int(it["rank_in_concept"])
                best_c_rank = min(int(prev["best_concept_rank"]), int(it["concept_rank"])) if prev else int(it["concept_rank"])
                leader_by_sym[sym] = {
                    **it,
                    "best_rank_in_concept": best_rank,
                    "best_concept_rank": best_c_rank,
                    "primary_concept": c_block["concept_name"],
                }
            else:
                prev["best_rank_in_concept"] = min(int(prev["best_rank_in_concept"]), int(it["rank_in_concept"]))
                prev["best_concept_rank"] = min(int(prev["best_concept_rank"]), int(it["concept_rank"]))

    cross_leaders = sorted(
        leader_by_sym.values(),
        key=lambda x: (
            int(x["cross_concept_count"]),
            float(x["mainline_score"]),
            -int(x["best_rank_in_concept"]),
            float(x["rps_20"]),
        ),
        reverse=True,
    )
    for idx, ld in enumerate(cross_leaders, start=1):
        ld["resonance_rank"] = idx

    v2_unique_cnt = sum(1 for v in leader_by_sym.values() if v.get("v2_qualified"))

    return {
        "as_of_date": eff_date,
        "concept_count": len(concepts_out),
        "unique_top10_symbols_count": len(leader_by_sym),
        "v2_qualified_unique_count": v2_unique_cnt,
        "concepts": concepts_out,
        "flat_records": flat_records,
        "cross_concept_leaders": cross_leaders[:50],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
