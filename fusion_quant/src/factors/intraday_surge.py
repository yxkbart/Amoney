"""盘中突发放量拉升 / 首板起爆与巨量试盘反包（仙人指路）纯技术扫描引擎。

核心设计原则：
1. 严格去常规财报化：不依赖季报盈亏/ROE，仅保留通达信扫雷红牌（退市/ST/立案/造假/非标或安全分<55）防黑天鹅；
2. A 股 U 型分时成交进度归一化：折算已逝去有效成交占比，开盘 10 分钟即可精准识别突发放巨量与预估全天换手天花板；
3. 双池输出：
   - 池 1（盘中起爆冲板池）：涨幅 +3.0%~+8.8%、实时量比 >=2.2x、贴近分时高点、预估换手 <=18%、优先低位起爆；
   - 池 2（巨量试盘反包池）：冲高 >=+5% 留长上影（分时强度 <0.50）、收盘 +1.5%~+6.5%、放量 >=2.5x、低位低换手；
4. 严格隔离于主线 V2_TREND Top 20，严守 2 万元单票满仓（MAX=1）与五大宽基红灯严格防守门控。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.position_sizer import calculate_single_stock_position
from src.config import SmallCapRiskConfig
from src.data.normalizer import normalize_symbol
from src.data.universe import UniversePolicy, check_symbol_allowed
from src.factors.limit_up import _resolve_regime_gate

TZ_SH = timezone(timedelta(hours=8))


def estimate_intraday_volume_fraction(now_sh: datetime | None = None) -> Tuple[float, str]:
    """
    依据上海时间按 A 股 U 型分时成交规律折算当日已逝去的有效量能占比（0.03 ~ 1.00）：
    - 09:30 ~ 10:00（前 30 分钟）：占全天约 28%（起步钳位 >= 0.03 防开盘首分钟极端失真）
    - 10:00 ~ 11:30（后 90 分钟）：占全天约 27%（至午休累计 55%）
    - 11:30 ~ 13:00（午间休市）：固定 55%
    - 13:00 ~ 14:30（午后 90 分钟）：占全天约 25%（至 14:30 累计 80%）
    - 14:30 ~ 15:00（尾盘 30 分钟）：占全天约 20%（至收盘 100%）
    - 周末、盘前（<09:25）或盘后（>=15:00）：返回 1.00（直接对应全天真实收盘量能）
    """
    if now_sh is None:
        dt = datetime.now(TZ_SH)
    elif now_sh.tzinfo is None:
        dt = now_sh.replace(tzinfo=TZ_SH)
    else:
        dt = now_sh.astimezone(TZ_SH)

    # 周末非交易时段按完整交易日口径处理
    if dt.weekday() >= 5:
        return 1.0, "post_market"

    minutes = dt.hour * 60.0 + dt.minute + dt.second / 60.0
    if minutes < 9 * 60 + 25:
        return 1.0, "pre_market"
    if minutes < 9 * 60 + 30:
        return 0.03, "auction"
    if minutes < 10 * 60:
        elapsed = minutes - (9 * 60 + 30)
        frac = max(0.03, 0.28 * (elapsed / 30.0))
        return round(min(0.28, frac), 4), "morning"
    if minutes < 11 * 60 + 30:
        elapsed = minutes - (10 * 60)
        frac = 0.28 + 0.27 * (elapsed / 90.0)
        return round(min(0.55, frac), 4), "morning"
    if minutes < 13 * 60:
        return 0.55, "midday_break"
    if minutes < 14 * 60 + 30:
        elapsed = minutes - (13 * 60)
        frac = 0.55 + 0.25 * (elapsed / 90.0)
        return round(min(0.80, frac), 4), "afternoon"
    if minutes < 15 * 60:
        elapsed = minutes - (14 * 60 + 30)
        frac = 0.80 + 0.20 * (elapsed / 30.0)
        return round(min(1.0, frac), 4), "afternoon"
    return 1.0, "post_market"


def compute_local_stock_baselines(
    bars_df: pd.DataFrame,
    *,
    exclude_date: str | None = None,
) -> Dict[str, Dict[str, Any]]:
    """
    基于本地 Parquet 历史日 K 批量计算前一日静态量价基线（严格排除当日防自身放量稀释 vr_5）：
    - prev_close: 昨日收盘价
    - vol_ma5_prev: 前 5 个交易日均量（股）
    - amt_ma5_prev_yi: 前 5 个交易日均成交额（亿元）
    - ma20_prev: 截至昨日的 20 日均价
    - ret_20d_prev: 截至昨日的近 20 日累计涨跌幅（%）
    - high_20d_prev: 近 20 日最高价
    - trial_gene_20d: 近 20 日内出现“冲高 >=+5% 且长上影试盘”的天数
    """
    if bars_df is None or bars_df.empty:
        return {}

    work = bars_df.copy()
    work["dt"] = pd.to_datetime(work["dt"])
    if exclude_date:
        cutoff = str(exclude_date).strip()[:10]
        work = work.loc[work["dt"].dt.strftime("%Y-%m-%d") < cutoff]
    if work.empty:
        return {}

    work = work.sort_values(["symbol", "dt"], ascending=True)
    baselines: Dict[str, Dict[str, Any]] = {}

    for sym, grp in work.groupby("symbol", sort=False):
        closes = pd.to_numeric(grp["close"], errors="coerce").to_numpy(dtype=np.float64)
        highs = pd.to_numeric(grp["high"], errors="coerce").to_numpy(dtype=np.float64)
        lows = pd.to_numeric(grp["low"], errors="coerce").to_numpy(dtype=np.float64)
        vols = pd.to_numeric(grp["volume"], errors="coerce").to_numpy(dtype=np.float64)
        amts = (
            pd.to_numeric(grp["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if "amount" in grp.columns
            else np.zeros(len(grp), dtype=np.float64)
        )
        n = len(closes)
        if n < 5:
            continue

        prev_close = float(closes[-1])
        vol_ma5 = float(np.mean(vols[-5:]))
        amt_ma5_yi = float(np.mean(amts[-5:])) / 1e8
        ma20_prev = float(np.mean(closes[-20:])) if n >= 20 else None
        high_20d_prev = float(np.max(highs[-20:])) if n >= 20 else float(np.max(highs))

        ret_20d_prev: float | None = None
        if n >= 21 and closes[-21] > 0.0:
            ret_20d_prev = round((prev_close - float(closes[-21])) / float(closes[-21]) * 100.0, 2)
        elif n >= 15 and closes[0] > 0.0:
            ret_20d_prev = round((prev_close - float(closes[0])) / float(closes[0]) * 100.0, 2)

        # 统计近 20 日内主力“冲高试盘长上影”基因天数
        trial_gene = 0
        start_i = max(1, n - 20)
        for i in range(start_i, n):
            pc_i = closes[i - 1]
            if pc_i <= 0.0:
                continue
            hi_pct = (highs[i] - pc_i) / pc_i * 100.0
            span = max(highs[i] - lows[i], 1e-6)
            cs_i = (closes[i] - lows[i]) / span
            if hi_pct >= 5.0 and cs_i < 0.45 and closes[i] >= pc_i:
                trial_gene += 1

        baselines[str(sym)] = {
            "prev_close": round(prev_close, 4),
            "vol_ma5_prev": round(vol_ma5, 2),
            "amt_ma5_prev_yi": round(amt_ma5_yi, 3),
            "ma20_prev": round(ma20_prev, 4) if ma20_prev is not None else None,
            "ret_20d_prev": ret_20d_prev,
            "high_20d_prev": round(high_20d_prev, 4),
            "trial_gene_20d": int(trial_gene),
            "last_bar_date": grp["dt"].iloc[-1].strftime("%Y-%m-%d"),
        }

    return baselines


def _safe_float(val: Any) -> float | None:
    """安全转换数值，遇到 None/NaN/非法字符串返回 None。"""
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def evaluate_intraday_surge_snapshots(
    snapshots_by_symbol: Mapping[str, Mapping[str, Any]],
    baselines_by_symbol: Mapping[str, Mapping[str, Any]],
    *,
    stock_names: Mapping[str, str] | None = None,
    float_shares_map: Mapping[str, float] | None = None,
    mainline_concepts_map: Mapping[str, Sequence[str]] | None = None,
    hot_signals_map: Mapping[str, Mapping[str, Any]] | None = None,
    mine_map: Mapping[str, Mapping[str, Any]] | None = None,
    limit_up_themes_count: Mapping[str, int] | None = None,
    now_sh: datetime | None = None,
    market_regime: Mapping[str, Any] | None = None,
    risk_cfg: SmallCapRiskConfig | None = None,
    max_stock_price: float = 155.0,
    universe_policy: UniversePolicy | None = None,
    max_surge_results: int = 30,
    max_trial_results: int = 25,
) -> Dict[str, Any]:
    """
    基于实时行情快照 + 本地前 5 日均量/MA20 基线，执行纯技术双模式突发放量扫描：
    - 模式 1（surge_candidates）：盘中突发放量拉升冲板池（+3.0%~+8.8%、实时量比 >=2.2x、强分时、预估换手 <=18%）
    - 模式 2（trial_rebound_candidates）：巨量长上影试盘反包池（最高 >=+5%、回落至 +1.5%~+6.5%、分时位置 <0.50、量比 >=2.5x、低位低换手）
    """
    policy = universe_policy or UniversePolicy()
    rcfg = risk_cfg or SmallCapRiskConfig()
    regime_gate = _resolve_regime_gate(market_regime)
    vol_frac, session_phase = estimate_intraday_volume_fraction(now_sh)

    names_map = stock_names or {}
    fs_map = float_shares_map or {}
    ml_map = mainline_concepts_map or {}
    hot_map = hot_signals_map or {}
    m_map = mine_map or {}
    lu_theme_map = {str(k).strip(): int(v) for k, v in (limit_up_themes_count or {}).items() if str(k).strip()}

    surge_candidates: List[Dict[str, Any]] = []
    trial_candidates: List[Dict[str, Any]] = []
    scanned_count = 0
    missing_baseline_count = 0
    mine_vetoed_count = 0
    price_filtered_count = 0

    for raw_sym, snap in snapshots_by_symbol.items():
        if not isinstance(snap, Mapping):
            continue
        try:
            norm_sym = normalize_symbol(raw_sym)
        except ValueError:
            continue

        name = str(names_map.get(norm_sym) or snap.get("name") or norm_sym).strip()
        allowed, _ = check_symbol_allowed(norm_sym, name=name, policy=policy)
        if not allowed:
            continue

        last_px = _safe_float(snap.get("last_price"))
        open_px = _safe_float(snap.get("open_price"))
        high_px = _safe_float(snap.get("high_price"))
        low_px = _safe_float(snap.get("low_price"))
        vol = _safe_float(snap.get("volume"))
        turnover = _safe_float(snap.get("turnover"))

        if last_px is None or last_px <= 0.0 or vol is None or vol <= 0.0:
            continue
        scanned_count += 1

        if last_px > float(max_stock_price):
            price_filtered_count += 1
            continue

        base = baselines_by_symbol.get(norm_sym)
        if not isinstance(base, Mapping) or not base:
            missing_baseline_count += 1
            continue

        prev_px = _safe_float(snap.get("prev_price")) or _safe_float(base.get("prev_close"))
        if prev_px is None or prev_px <= 0.0:
            missing_baseline_count += 1
            continue

        # 唯一基本面底线：通达信扫雷红牌一票否决（不看常规季报盈亏）
        mine_info = dict(m_map.get(norm_sym) or {})
        mine_score = _safe_float(mine_info.get("score"))
        mine_red_veto = bool(
            mine_info.get("severe_hits")
            or (mine_score is not None and mine_score < 55.0)
            or (mine_score is None and mine_info.get("has_high_risk"))
        )
        if mine_red_veto:
            mine_vetoed_count += 1
            continue

        high_eff = high_px if (high_px is not None and high_px > 0.0) else last_px
        low_eff = low_px if (low_px is not None and low_px > 0.0) else last_px
        open_eff = open_px if (open_px is not None and open_px > 0.0) else last_px
        turn_yi = (turnover / 1e8) if (turnover is not None and turnover > 0.0) else (last_px * vol / 1e8)

        pct_chg = (last_px - prev_px) / prev_px * 100.0
        high_pct = (high_eff - prev_px) / prev_px * 100.0
        open_pct = (open_eff - prev_px) / prev_px * 100.0
        span = max(high_eff - low_eff, 1e-6)
        intraday_strength = (last_px - low_eff) / span if high_eff > low_eff else 1.0
        pullback_from_high_pct = max(0.0, (high_eff - last_px) / prev_px * 100.0)

        vol_ma5_prev = _safe_float(base.get("vol_ma5_prev"))
        realtime_vr5: float | None = None
        if vol_ma5_prev is not None and vol_ma5_prev > 0.0:
            realtime_vr5 = round(vol / (vol_ma5_prev * max(vol_frac, 0.03)), 2)

        fs_val = _safe_float(fs_map.get(norm_sym))
        actual_turn_pct: float | None = None
        est_full_turn_pct: float | None = None
        if fs_val is not None and fs_val > 0.0:
            actual_turn_pct = round(vol / fs_val * 100.0, 2)
            est_full_turn_pct = round(min(100.0, (vol / fs_val * 100.0) / max(vol_frac, 0.03)), 2)

        ma20_prev = _safe_float(base.get("ma20_prev"))
        ret_20d_prev = _safe_float(base.get("ret_20d_prev"))
        high_20d_prev = _safe_float(base.get("high_20d_prev"))
        trial_gene_20d = int(base.get("trial_gene_20d") or 0)

        below_ma20 = bool(ma20_prev is not None and last_px < ma20_prev)
        near_below_ma20 = bool(ma20_prev is not None and last_px < ma20_prev * 1.08)
        is_low_pos = bool(near_below_ma20 or (ret_20d_prev is not None and ret_20d_prev < 12.0))
        hit_high_20d = bool(high_20d_prev is not None and high_eff >= high_20d_prev * 0.998)

        # 主线概念、人气榜与当日涨停板块助攻匹配
        mainline_matched = [str(c).strip() for c in (ml_map.get(norm_sym) or []) if str(c).strip()]
        sector_assist_count = 0
        sector_assist_name = ""
        for mc in mainline_matched:
            for th_name, th_cnt in lu_theme_map.items():
                if mc in th_name or th_name in mc:
                    if th_cnt > sector_assist_count:
                        sector_assist_count = th_cnt
                        sector_assist_name = th_name

        hot_info = dict(hot_map.get(norm_sym) or {})
        hot_rank = hot_info.get("hot_rank")
        skyrocket_rank = hot_info.get("skyrocket_rank")
        is_skyrocket = bool(hot_info.get("is_skyrocket", False))
        hot_rank_change = int(hot_info.get("rank_change") or 0)
        hot_signal = bool(
            (hot_rank is not None and int(hot_rank) <= 30)
            or (skyrocket_rank is not None and int(skyrocket_rank) <= 30)
            or is_skyrocket
        )

        # 组装通用位置与技术标签
        pos_tags: List[str] = []
        if below_ma20:
            pos_tags.append("低位(C<MA20)")
        elif near_below_ma20:
            pos_tags.append("MA20附近起爆")
        if ret_20d_prev is not None and ret_20d_prev < 8.0:
            pos_tags.append(f"前20日滞涨({ret_20d_prev:+.1f}%)")
        elif ret_20d_prev is not None and ret_20d_prev >= 20.0:
            pos_tags.append(f"高位警惕(前20日{ret_20d_prev:+.1f}%)")
        if hit_high_20d:
            pos_tags.append("突破20日高")
        if trial_gene_20d >= 1:
            pos_tags.append(f"近20日试盘{trial_gene_20d}次")
        if sector_assist_count >= 1:
            pos_tags.append(f"板块涨停助攻({sector_assist_name}×{sector_assist_count})")

        tech_warnings: List[str] = []
        if mine_score is not None and mine_score < 70.0:
            tech_warnings.append(f"扫雷黄牌({mine_score:.0f}分)")
        if est_full_turn_pct is not None and est_full_turn_pct > 15.0:
            tech_warnings.append(f"预估换手偏高({est_full_turn_pct:.1f}%)")

        # 2 万元单票满仓手数与防守位测算
        pos_plan = calculate_single_stock_position(last_px, rcfg)
        affordable = pos_plan.shares >= 100
        stop_loss_ref = round(last_px * 0.95, 2)
        next_limit_px = round(prev_px * 1.10, 2)

        def _make_record(mode_tag: str, score_val: int, action_rule: str) -> Dict[str, Any]:
            return {
                "symbol": norm_sym,
                "name": name,
                "mode": mode_tag,
                "last_price": round(last_px, 2),
                "prev_close": round(prev_px, 2),
                "open_price": round(open_eff, 2),
                "high_price": round(high_eff, 2),
                "low_price": round(low_eff, 2),
                "limit_up_price": next_limit_px,
                "pct_chg": round(pct_chg, 2),
                "high_pct": round(high_pct, 2),
                "open_pct": round(open_pct, 2),
                "realtime_vr5": realtime_vr5,
                "turnover_yi": round(turn_yi, 2),
                "actual_turnover_pct": actual_turn_pct,
                "est_full_turnover_pct": est_full_turn_pct,
                "intraday_strength": round(intraday_strength, 3),
                "pullback_from_high_pct": round(pullback_from_high_pct, 2),
                "ma20_prev": round(ma20_prev, 2) if ma20_prev is not None else None,
                "below_ma20": below_ma20,
                "is_low_pos": is_low_pos,
                "ret_20d_prev": ret_20d_prev,
                "trial_gene_20d": trial_gene_20d,
                "mainline_matched": mainline_matched,
                "sector_assist_name": sector_assist_name,
                "sector_assist_count": sector_assist_count,
                "hot_rank": hot_rank,
                "skyrocket_rank": skyrocket_rank,
                "is_skyrocket": is_skyrocket,
                "hot_rank_change": hot_rank_change,
                "hot_signal": hot_signal,
                "mine_score": mine_score,
                "pos_tags": pos_tags,
                "tech_warnings": tech_warnings,
                "score": score_val,
                "action_rule": action_rule,
                "stop_loss_ref": stop_loss_ref,
                "affordable": affordable,
                "position_plan": pos_plan.model_dump(),
            }

        # --- 模式 1：盘中突发放量拉升冲板池（未涨停但正在强势起爆） ---
        if (
            3.0 <= pct_chg <= 8.8
            and realtime_vr5 is not None
            and realtime_vr5 >= 2.2
            and turn_yi >= 0.5
            and intraday_strength >= 0.70
            and pullback_from_high_pct <= 2.0
            and (est_full_turn_pct is None or est_full_turn_pct <= 18.0)
        ):
            s_score = 50
            if 2.5 <= realtime_vr5 <= 6.0:
                s_score += 15
            elif realtime_vr5 > 6.0:
                s_score += 10
            else:
                s_score += 8
            if below_ma20:
                s_score += 12
            elif is_low_pos:
                s_score += 8
            elif ret_20d_prev is not None and ret_20d_prev >= 20.0:
                s_score -= 8
            if intraday_strength >= 0.85 and pullback_from_high_pct <= 0.8:
                s_score += 10
            if est_full_turn_pct is not None and 3.0 <= est_full_turn_pct <= 14.0:
                s_score += 8
            if hot_signal:
                s_score += 8
            if mainline_matched:
                s_score += 6
            if sector_assist_count >= 1:
                s_score += 6
            if trial_gene_20d >= 1:
                s_score += 4
            if mine_score is not None and mine_score < 70.0:
                s_score -= 5

            if not regime_gate.get("allow_attack", True):
                rule_s = "🔴 红灯弱市仅作盘口观察，严禁逆势追高扫板"
            elif session_phase == "post_market":
                rule_s = "盘后提示：光头放量阳线次日易低开分歧，严禁竞价盲追，仅观察回踩分时承接或弱转强"
            else:
                rule_s = (
                    f"盘中放量起爆（实时vr5={realtime_vr5:.1f}x）：盯紧分时均价线承接，"
                    f"放量冲板确认（涨停 {next_limit_px:.2f}）再出手，硬止损 {stop_loss_ref:.2f}"
                )
            surge_candidates.append(_make_record("intraday_surge", s_score, rule_s))

        # --- 模式 2：巨量长上影试盘反包池（仙人指路，全主板实证唯一正期望收盘形态） ---
        if (
            high_pct >= 5.0
            and 1.5 <= pct_chg <= 6.5
            and intraday_strength < 0.50
            and realtime_vr5 is not None
            and realtime_vr5 >= 2.5
            and turn_yi >= 0.8
            and (est_full_turn_pct is None or est_full_turn_pct <= 16.0)
            and (ret_20d_prev is None or ret_20d_prev < 10.0)
        ):
            t_score = 52
            if 2.5 <= realtime_vr5 <= 6.0:
                t_score += 14
            elif realtime_vr5 > 6.0:
                t_score += 10
            if below_ma20:
                t_score += 12
            elif is_low_pos:
                t_score += 8
            if high_pct >= 7.0:
                t_score += 8
            if est_full_turn_pct is not None and 3.0 <= est_full_turn_pct <= 12.0:
                t_score += 8
            if hot_signal:
                t_score += 6
            if mainline_matched:
                t_score += 6
            if sector_assist_count >= 1:
                t_score += 5
            if mine_score is not None and mine_score < 70.0:
                t_score -= 5

            if not regime_gate.get("allow_attack", True):
                rule_t = "🔴 红灯弱市仅纳入试盘反包观察名单，严禁逆势强攻"
            else:
                rule_t = (
                    f"📌 仙人指路试盘（冲高+{high_pct:.1f}%回落，vr5={realtime_vr5:.1f}x）："
                    f"次日竞价 >=-1% 不核反强，放量反包今日高点 {high_eff:.2f} 重点关注"
                )
            trial_candidates.append(_make_record("trial_rebound", t_score, rule_t))

    surge_candidates.sort(
        key=lambda x: (bool(x["affordable"]), int(x["score"]), float(x["realtime_vr5"] or 0.0)),
        reverse=True,
    )
    trial_candidates.sort(
        key=lambda x: (bool(x["affordable"]), int(x["score"]), float(x["high_pct"] or 0.0)),
        reverse=True,
    )

    return {
        "vol_fraction": vol_frac,
        "session_phase": session_phase,
        "regime_gate": regime_gate,
        "scanned_count": scanned_count,
        "missing_baseline_count": missing_baseline_count,
        "mine_vetoed_count": mine_vetoed_count,
        "price_filtered_count": price_filtered_count,
        "surge_count": len(surge_candidates),
        "surge_candidates": surge_candidates[: max(1, int(max_surge_results))],
        "trial_rebound_count": len(trial_candidates),
        "trial_rebound_candidates": trial_candidates[: max(1, int(max_trial_results))],
    }
