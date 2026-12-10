"""反量化打板与连板观察雷达引擎 V2（纯技术去财报化：七大雷区 + 换手天花板 + vr_5/低位/梯队/飙升榜 + M1/M2/M3/M4/M5 实证模型）。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from src.backtest.position_sizer import calculate_single_stock_position
from src.config import SmallCapRiskConfig
from src.czsc_engine.adapter import analyze_multi_period
from src.data.normalizer import normalize_symbol
from src.data.universe import UniversePolicy, check_symbol_allowed
from src.factors.cyq import calc_cyq_distribution


def time_to_minutes(t_str: str) -> int:
    """将 'HH:MM' 或 'HH:MM:SS' 转为当日分钟数，解析失败返回 9999。"""
    if not t_str or not isinstance(t_str, str) or ":" not in t_str:
        return 9999
    parts = t_str.strip().split(":")
    try:
        return int(parts[0]) * 60 + int(parts[1])
    except Exception:
        return 9999


def classify_limit_up_candidate(feat: Mapping[str, Any], sh_ret_pct: float) -> Tuple[List[str], List[str], str]:
    """
    基于全主板历史实证（纯技术去财报化 V2），判定死亡雷区与 M1/M2/M3/M4/M5 黄金模型：
    - 雷区 1：尾盘偷袭（封板时间 >= 14:30）
    - 雷区 2：一字/极窄幅断层（当日振幅 < 2.0%）
    - 雷区 3：大盘高潮日（当日上证涨跌幅 > +0.5%）
    - 雷区 4：大成交中军（当日成交额 >= 30.0 亿元）
    - 雷区 5：盘口薄封雷区（封成比 = 封单/成交额 < 1.5% 且封单 < 3000 万）
    - 雷区 6：缠论顶背驰排雷（日线或周线命中 top_divergence，OOS 封死率 40.5%/笔均 -6.30%）
    - 雷区 7：天量爆换手天花板（全板换手率 > 25%，次日均低开 -0.48% / 扫板 -3.17%）
    - 附加拦截：微盘低流动性（< 1.2 亿）、通达信扫雷红牌（仅退市/ST/立案/造假/非标或安全分 < 55）
    """
    traps: List[str] = []
    lu_min = int(feat.get("lu_min", 9999))
    amp_pct = float(feat.get("amp_pct", 0.0))
    turn_yi = float(feat.get("turn_yi", 0.0))
    is_one_word = bool(feat.get("is_one_word", False))
    vr_1 = float(feat.get("vr_1", 1.0))
    vr_5 = feat.get("vr_5")
    open_times = int(feat.get("open_times", 0))
    board_cnt = int(feat.get("board_cnt", 1))
    seal_wan = feat.get("seal_wan")
    turn_pct = feat.get("turn_pct")
    czsc_top_div = bool(feat.get("czsc_top_div", False))
    czsc_zs_pos = str(feat.get("czsc_zs_pos") or "").strip()
    cyq_profit_pct = feat.get("cyq_profit_pct")
    below_ma20 = feat.get("below_ma20")
    ret_20d_prev = feat.get("ret_20d_prev")
    mine_red_veto = bool(feat.get("mine_red_veto", False))

    seal_ratio_pct: float | None = None
    if seal_wan is not None and turn_yi > 0.0:
        seal_ratio_pct = float(seal_wan) / (turn_yi * 1e4) * 100.0

    if lu_min >= 14 * 60 + 30:
        traps.append("雷区1:尾盘偷袭(>=14:30, 历史笔均-5.18%)")
    if amp_pct < 2.0:
        traps.append("雷区2:一字/极窄幅断层(振幅<2%, 历史笔均-4.80%)")
    if float(sh_ret_pct) > 0.5:
        traps.append(f"雷区3:大盘高潮日(上证{float(sh_ret_pct):+.2f}%>+0.5%, 次日封死率46.7%)")
    if turn_yi >= 30.0:
        traps.append(f"雷区4:大成交中军({turn_yi:.1f}亿>=30亿, 忌打板)")
    if turn_yi < 1.2 and not is_one_word:
        traps.append(f"微盘低流动性({turn_yi:.2f}亿<1.2亿)")
    if (
        seal_ratio_pct is not None
        and not is_one_word
        and seal_ratio_pct < 1.5
        and float(seal_wan or 0.0) < 3000.0
    ):
        traps.append(f"雷区5:盘口薄封(封成比{seal_ratio_pct:.2f}%<1.5%/封{float(seal_wan or 0.0):.0f}万)")
    if czsc_top_div:
        traps.append("雷区6:缠论顶背驰排雷(OOS封死40.5%/笔均-6.30%)")
    if turn_pct is not None and float(turn_pct) > 25.0:
        if board_cnt >= 4:
            traps.append(f"雷区7:高标天量风险(>={board_cnt}板且换手{float(turn_pct):.1f}%>25%, OOS笔均-8.98%)")
        else:
            traps.append(f"雷区7:天量爆换手(换手{float(turn_pct):.1f}%>25%, 次日核按钮重灾区)")
    if mine_red_veto:
        traps.append("扫雷红牌高危(退市/立案/非标或安全分<55)")

    models: List[str] = []
    rules: List[str] = []
    is_huge_vol_div = vr_5 is not None and float(vr_5) >= 5.0
    if not traps:
        if 2.0 <= amp_pct < 7.0:
            if 1.2 <= vr_1 <= 3.5:
                if czsc_zs_pos == "above_zs":
                    models.append("M1+顶级温和放量·缠论中枢上方(IS/OOS双正+0.57%)")
                else:
                    models.append("M1+顶级温和换手放量(封死82.6%/笔均+3.37%)")
            else:
                if czsc_zs_pos == "above_zs":
                    models.append("M1温和换手强板·缠论中枢上方(高开+1~6%双正)")
                else:
                    models.append("M1温和换手强板(封死82.6%/笔均+2.02%)")
            rules.append("次日竞价 +1%~+6% 健康高开且放量上板打确认")

        if open_times >= 4:
            models.append("M2高分歧烂板弱转强池(笔均+1.01%, 严禁低开买)")
            rules.append("次日须不核反强(开盘>=-1%)且分时强势再封板打反包")

        if board_cnt >= 4:
            models.append("M3空间绝对真龙(>=4板, 封死84.6%/胜率61.5%)")
            rules.append("非无量一字且承接稳健，分歧换手后强势回封关注")

        if board_cnt == 1 and cyq_profit_pct is not None and float(cyq_profit_pct) < 35.0:
            models.append("M4超跌低筹首板(CYQ<35%首板, 封死69.4%/笔均+1.42%)")
            rules.append("仅限首板：次日竞价 +1%~+6% 承接强攻确认（勿接2板以上低筹）")

        # 新增实证模型 M5：低位突然放量起爆首板（vr_5>=2.5x + 低位 + 健康换手<=15%）
        is_low_first_board = bool(below_ma20) or (ret_20d_prev is not None and float(ret_20d_prev) < 8.0)
        turn_ok_m5 = (turn_pct is None) or (float(turn_pct) <= 15.0)
        if board_cnt == 1 and vr_5 is not None and float(vr_5) >= 2.5 and is_low_first_board and turn_ok_m5:
            models.append("M5低位放量起爆首板(vr5>=2.5x/低位/换手<=15%, 封死72.2%)")
            rules.append("低位放量首板：次日竞价 +1%~+6% 承接放量摸板打确认")

    # 巨量分歧板专属纪律：vr_5 >= 5x 次日均低开易核按钮，强制锁定为弱转强打法
    if models and is_huge_vol_div:
        next_rule = (
            f"⚡ 巨量分歧板(vr5={float(vr_5):.1f}x>=5x)：次日严禁开盘盲买（防低开核按钮），"
            "仅限次日不核反强(开盘>=-1%)且分时强势摸板打弱转强确认"
        )
    else:
        next_rule = "；".join(rules) if rules else "观察为主，不满足实证模型不强打"

    return models, traps, next_rule


def _extract_last_two_bars(bars_obj: Any) -> Tuple[Dict[str, float] | None, Dict[str, float] | None]:
    """兼容 DataFrame 或 dict 列表，提取倒数第 2 根与最新 1 根 K 线的 OHLCV 与成交额。"""
    if isinstance(bars_obj, pd.DataFrame):
        if len(bars_obj) < 2:
            return None, None
        sub = bars_obj.sort_values("dt").tail(2)
        rows = sub.to_dict(orient="records")
    elif isinstance(bars_obj, Sequence):
        if len(bars_obj) < 2:
            return None, None
        rows = [bars_obj[-2], bars_obj[-1]]
    else:
        return None, None

    def _to_bar(raw: Mapping[str, Any]) -> Dict[str, float]:
        amount = raw.get("amount")
        if amount is None:
            amount = raw.get("turnover", 0.0)
        return {
            "open": float(raw.get("open") or 0.0),
            "high": float(raw.get("high") or 0.0),
            "low": float(raw.get("low") or 0.0),
            "close": float(raw.get("close") or 0.0),
            "volume": float(raw.get("volume") or 0.0),
            "amount": float(amount or 0.0),
        }

    return _to_bar(rows[0]), _to_bar(rows[1])


def _resolve_regime_gate(market_regime: Mapping[str, Any] | None) -> Dict[str, Any]:
    """依据五大宽基大盘体制水位生成打板观察雷达的仓位与风控门控建议（单票满仓口径）。"""
    if not isinstance(market_regime, Mapping) or not market_regime:
        return {
            "level": "unknown",
            "color": "gray",
            "label": "未刷新大盘水位",
            "allow_attack": True,
            "gate_advice": "请先刷新五大宽基大盘水位后再确认次日打板节奏。",
        }
    level = str(market_regime.get("level") or "neutral").strip().lower()
    color = str(market_regime.get("color") or "yellow").strip().lower()
    label = str(market_regime.get("label") or level)
    above = market_regime.get("above_ma20_count")
    valid = market_regime.get("valid_indices")
    ratio_hint = f"（{above}/{valid} 站上 MA20）" if above is not None and valid else ""

    if level == "weak":
        return {
            "level": "weak",
            "color": "red",
            "label": label,
            "allow_attack": False,
            "gate_advice": f"🔴 红灯弱市防守期{ratio_hint}：大盘总闸门建议保持 100% 空仓观望，打板雷达仅作盘后复盘学习，严禁逆势强打。",
        }
    if level == "neutral":
        return {
            "level": "neutral",
            "color": "yellow",
            "label": label,
            "allow_attack": True,
            "gate_advice": f"🟡 黄灯结构轮动期{ratio_hint}：严禁无脑排板杂毛，仅在确认 M1+/M3 核心辨识度龙头且满足次日竞价纪律时单票满仓出击。",
        }
    return {
        "level": "strong",
        "color": "green",
        "label": label,
        "allow_attack": True,
        "gate_advice": f"🟢 绿灯主线强攻期{ratio_hint}：可结合 M1+/M2/M3 黄金模型与次日竞价确认信号，按 2 万元单票满仓（MAX=1）与 Hybrid 纪律执行。",
    }


def _extract_bars_dataframe(bars_obj: Any, symbol: str) -> pd.DataFrame:
    """将 DataFrame 或 K 线字典序列标准化为按 dt 升序排列的 DataFrame，便于计算缠论与 CYQ。"""
    if isinstance(bars_obj, pd.DataFrame):
        if bars_obj.empty:
            return pd.DataFrame()
        df = bars_obj.copy()
        if "dt" in df.columns:
            df = df.sort_values("dt")
        return df.reset_index(drop=True)
    if isinstance(bars_obj, Sequence) and len(bars_obj) > 0:
        rows = []
        for idx, item in enumerate(bars_obj):
            if not isinstance(item, Mapping):
                continue
            amt = item.get("amount")
            if amt is None:
                amt = item.get("turnover", 0.0)
            dt_val = item.get("dt") or item.get("date") or pd.Timestamp("2026-01-01") + pd.Timedelta(days=idx)
            rows.append(
                {
                    "symbol": symbol,
                    "dt": pd.Timestamp(dt_val),
                    "open": float(item.get("open") or 0.0),
                    "high": float(item.get("high") or 0.0),
                    "low": float(item.get("low") or 0.0),
                    "close": float(item.get("close") or 0.0),
                    "volume": float(item.get("volume") or 0.0),
                    "amount": float(amt or 0.0),
                    "turnover_rate": float(item.get("turnover_rate") or 0.0),
                }
            )
        return pd.DataFrame(rows).sort_values("dt").reset_index(drop=True) if rows else pd.DataFrame()
    return pd.DataFrame()


def _resolve_latest_turnover_pct(
    bars_df: pd.DataFrame,
    latest_vol: float,
    float_shares: float | None,
) -> Tuple[np.ndarray, float | None]:
    """统一补齐换手率序列（%）及最新一日换手率（%），优先使用行情自带，否则用流通股本补算。"""
    if bars_df.empty:
        return np.zeros(0, dtype=np.float64), None
    if "turnover_rate" in bars_df.columns:
        raw_tr = pd.to_numeric(bars_df["turnover_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        raw_tr = np.zeros(len(bars_df), dtype=np.float64)

    # 统一换算到百分比口径（若最大值<=1.5视为小数）
    pos_raw = raw_tr[raw_tr > 0.0]
    if pos_raw.size > 0 and float(np.max(pos_raw)) <= 1.5 and float(np.median(pos_raw)) <= 1.0:
        raw_tr = raw_tr * 100.0

    if float_shares is not None and float_shares > 0.0 and "volume" in bars_df.columns:
        vols = pd.to_numeric(bars_df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        calc_tr = vols / float(float_shares) * 100.0
        raw_tr = np.where(raw_tr > 0.0, raw_tr, calc_tr)

    latest_tr = float(raw_tr[-1]) if raw_tr.size > 0 and raw_tr[-1] > 0.0 else None
    if latest_tr is None and float_shares is not None and float_shares > 0.0 and latest_vol > 0.0:
        latest_tr = float(latest_vol) / float(float_shares) * 100.0
    return raw_tr, (round(latest_tr, 2) if latest_tr is not None else None)


def evaluate_limit_up_pool(
    pool_items: Sequence[Mapping[str, Any]],
    bars_by_symbol: Mapping[str, Any],
    *,
    sh_ret_pct: float = 0.0,
    universe_policy: UniversePolicy | None = None,
    risk_cfg: SmallCapRiskConfig | None = None,
    max_stock_price: float = 155.0,
    market_regime: Mapping[str, Any] | None = None,
    float_shares_map: Mapping[str, float] | None = None,
    mainline_concepts_map: Mapping[str, Sequence[str]] | None = None,
    financials_map: Mapping[str, Mapping[str, Any]] | None = None,
    mine_map: Mapping[str, Mapping[str, Any]] | None = None,
    hot_signals_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    批量评估沪深主板非 ST 涨停池，输出独立打板观察雷达 V2（纯技术去财报化）：
    - 严格隔离于主线四维 Top 20 漏斗打分，不污染既有策略权重；
    - 彻底取消常规季报盈亏（is_loss）扣分与黄色告警，仅保留通达信扫雷红牌（退市/ST/造假/立案/非标）防黑天鹅；
    - 确定性补算 5 日量比 vr_5、低位状态（Close<MA20 / 前20日涨幅）、换手天花板、题材梯队人数与同花顺飙升榜人气信号；
    - 统一按 2 万元单票满仓（MAX_HOLDINGS=1）核算可买手数、资金利用率与低利用率/高价买不起警示。
    """
    policy = universe_policy or UniversePolicy()
    rcfg = risk_cfg or SmallCapRiskConfig()
    regime_gate = _resolve_regime_gate(market_regime)

    reason_freq: Dict[str, int] = defaultdict(int)
    main_pool: List[Tuple[str, Mapping[str, Any]]] = []

    for item in pool_items:
        raw_code = str(item.get("thscode") or item.get("symbol") or "").strip()
        name = str(item.get("name") or "").strip()
        if not raw_code:
            continue
        try:
            norm_sym = normalize_symbol(raw_code)
        except ValueError:
            continue
        allowed, _ = check_symbol_allowed(norm_sym, name=name, policy=policy)
        if not allowed:
            continue
        main_pool.append((norm_sym, item))

        reason = str(item.get("limit_up_reason") or "").strip()
        for tk in reason.replace("，", "+").replace(",", "+").replace("、", "+").split("+"):
            t = tk.strip()
            if len(t) >= 2:
                reason_freq[t] += 1

    top_reasons = [
        {"theme": k, "count": int(v)}
        for k, v in sorted(reason_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    gold_candidates: List[Dict[str, Any]] = []
    vetoed_list: List[Dict[str, Any]] = []
    missing_bars_count = 0

    for norm_sym, item in main_pool:
        bars_obj = bars_by_symbol.get(norm_sym)
        if bars_obj is None:
            bars_obj = bars_by_symbol.get(str(item.get("thscode") or ""))
        prev_b, b = _extract_last_two_bars(bars_obj)
        if prev_b is None or b is None:
            missing_bars_count += 1
            continue

        pc = prev_b["close"]
        h, l, o, c = b["high"], b["low"], b["open"], b["close"]
        vol = b["volume"]
        prev_vol = prev_b["volume"]
        turn_yi = b["amount"] / 1e8

        amp_pct = (h - l) / pc * 100.0 if pc > 0 else 0.0
        vr_1 = vol / prev_vol if prev_vol > 0 else 1.0
        is_one_word = (abs(o - h) < 1e-6 and abs(l - h) < 1e-6) or amp_pct < 0.3

        lu_time = str(item.get("limit_up_time") or "").strip()
        lu_min = time_to_minutes(lu_time)
        open_times = int(item.get("open_times") or 0)
        seal_wan = float(item.get("seal_money") or 0.0) / 1e4
        board_cnt = int(item.get("continue_day_cnt") or 1)
        reason = str(item.get("limit_up_reason") or "").strip()
        seal_ratio_pct = round(seal_wan / (turn_yi * 1e4) * 100.0, 2) if turn_yi > 0 else None

        # 提取长周期 K 线以计算真实换手率、5日量比、价格位置、缠论结构与 210 日 CYQ
        bars_df = _extract_bars_dataframe(bars_obj, norm_sym)
        fs_val = (float_shares_map or {}).get(norm_sym)
        turn_arr, latest_turn_pct = _resolve_latest_turnover_pct(bars_df, vol, fs_val)

        # 计算当日主概念在涨停池中的题材梯队家数（衡量板块助攻强度）
        reason_tokens = [
            tk.strip()
            for tk in reason.replace("，", "+").replace(",", "+").replace("、", "+").split("+")
            if len(tk.strip()) >= 2
        ]
        top_theme_name = ""
        theme_board_count = 0
        for tk in reason_tokens:
            cnt = int(reason_freq.get(tk, 0))
            if cnt > theme_board_count:
                theme_board_count = cnt
                top_theme_name = tk

        # 计算 5 日量比 vr_5、MA20 位置（Close < MA20）与涨停前 20 日累计涨幅
        vr_5: float | None = None
        ma20_val: float | None = None
        below_ma20: bool | None = None
        ret_20d_prev: float | None = None

        if not bars_df.empty:
            closes_all = pd.to_numeric(bars_df["close"], errors="coerce").to_numpy(dtype=np.float64)
            vols_all = pd.to_numeric(bars_df["volume"], errors="coerce").to_numpy(dtype=np.float64)
            if len(vols_all) >= 6:
                prev5_vol = float(np.mean(vols_all[-6:-1]))
                if prev5_vol > 0.0:
                    vr_5 = round(float(vols_all[-1]) / prev5_vol, 2)
            if len(closes_all) >= 20:
                ma20_val = round(float(np.mean(closes_all[-20:])), 4)
                below_ma20 = bool(c < ma20_val)
            if len(closes_all) >= 22 and closes_all[-22] > 0.0:
                ret_20d_prev = round((float(closes_all[-2]) - float(closes_all[-22])) / float(closes_all[-22]) * 100.0, 2)
            elif len(closes_all) >= 21 and closes_all[0] > 0.0:
                ret_20d_prev = round((float(closes_all[-2]) - float(closes_all[0])) / float(closes_all[0]) * 100.0, 2)

        czsc_summary: Dict[str, Any] | None = None
        czsc_top_div = False
        czsc_zs_pos = ""
        cyq_profit_pct: float | None = None
        cyq_conc90: float | None = None
        cyq_score: float | None = None
        bull_ma_aligned: bool | None = None
        hit_high_20d: bool | None = None

        if not bars_df.empty and len(bars_df) >= 30:
            closes_arr = bars_df["close"].to_numpy(dtype=np.float64)
            highs_arr = bars_df["high"].to_numpy(dtype=np.float64)
            lows_arr = bars_df["low"].to_numpy(dtype=np.float64)
            vols_arr = bars_df["volume"].to_numpy(dtype=np.float64)

            if len(closes_arr) >= 60:
                ma20 = float(np.mean(closes_arr[-20:]))
                ma60 = float(np.mean(closes_arr[-60:]))
                bull_ma_aligned = bool(c > ma20 > ma60)
            if len(highs_arr) >= 20:
                hit_high_20d = bool(h >= float(np.max(highs_arr[-20:])) * 0.998)

            try:
                cz_res = analyze_multi_period(bars_df, use_weekly_fallback=True)
                cz_d = cz_res.daily
                cz_sec = cz_res.secondary
                czsc_zs_pos = str(cz_d.zs_position or "")
                sec_top = bool(cz_sec.top_divergence) if cz_sec else False
                czsc_top_div = bool(cz_d.top_divergence or sec_top)
                czsc_summary = {
                    "zs_position": cz_d.zs_position,
                    "zs_position_label": cz_d.zs_position_label,
                    "potential_second_buy": bool(cz_d.potential_second_buy),
                    "potential_third_buy": bool(cz_d.potential_third_buy),
                    "top_divergence": bool(cz_d.top_divergence),
                    "bottom_divergence": bool(cz_d.bottom_divergence),
                    "sec_top_divergence": sec_top,
                    "resonance_signals": list(cz_res.resonance_signals or []),
                    "bs_points": (cz_d.bs_points or [])[-3:],
                }
            except Exception:
                czsc_summary = None

            try:
                cyq_res = calc_cyq_distribution(
                    highs=highs_arr,
                    lows=lows_arr,
                    closes=closes_arr,
                    turnover_rates=turn_arr if len(turn_arr) == len(closes_arr) else None,
                    volumes=vols_arr,
                    lookback=210,
                )
                cyq_profit_pct = round(float(cyq_res.profit_ratio_pct), 1)
                cyq_conc90 = round(float(cyq_res.concentration_90_pct), 2)
                cyq_score = round(float(cyq_res.cyq_score), 1)
            except Exception:
                cyq_profit_pct = None

        mine_info = dict((mine_map or {}).get(norm_sym) or {})
        mine_score = mine_info.get("score")
        mine_red_veto = bool(
            mine_info.get("severe_hits")
            or (mine_score is not None and float(mine_score) < 55.0)
            or (mine_score is None and mine_info.get("has_high_risk"))
        )
        # 保留可选 financials_map 透出兼容旧签名，但彻底不参与任何评分扣分或黄色告警
        fin_info = dict((financials_map or {}).get(norm_sym) or {})
        fin_summary = (
            {
                "report": fin_info.get("report"),
                "report_label": fin_info.get("report_label"),
                "revenue_yoy_pct": fin_info.get("revenue_yoy_pct"),
                "net_profit_yoy_pct": fin_info.get("net_profit_yoy_pct"),
                "roe_deduct_pct": fin_info.get("roe_deduct_pct"),
                "gross_margin_pct": fin_info.get("gross_margin_pct"),
                "is_loss": bool(fin_info.get("is_loss")),
                "risk_flags": list(fin_info.get("risk_flags") or []),
            }
            if fin_info
            else None
        )
        mainline_matched = [str(x) for x in ((mainline_concepts_map or {}).get(norm_sym) or []) if str(x).strip()]

        # 同花顺飙升榜 / 热股榜 Top 30 资金人气信号
        hot_info = dict((hot_signals_map or {}).get(norm_sym) or {})
        hot_rank = hot_info.get("hot_rank")
        skyrocket_rank = hot_info.get("skyrocket_rank")
        is_skyrocket = bool(hot_info.get("is_skyrocket", False))
        hot_rank_change = int(hot_info.get("rank_change") or 0)
        hot_signal = bool(
            (hot_rank is not None and int(hot_rank) <= 30)
            or (skyrocket_rank is not None and int(skyrocket_rank) <= 30)
            or is_skyrocket
        )

        is_huge_vol_div = bool(vr_5 is not None and vr_5 >= 5.0)
        tech_warnings: List[str] = []
        if mine_score is not None and not mine_red_veto and float(mine_score) < 70.0:
            tech_warnings.append(f"扫雷黄牌({float(mine_score):.0f}分)")
        if latest_turn_pct is not None and 18.0 < float(latest_turn_pct) <= 25.0:
            if board_cnt <= 3:
                tech_warnings.append(f"高换手警戒({float(latest_turn_pct):.1f}%)")
            else:
                tech_warnings.append(f"换手偏高({float(latest_turn_pct):.1f}%)")
        if is_huge_vol_div:
            tech_warnings.append(f"⚡巨量分歧板(vr5={vr_5:.1f}x)")
        if czsc_summary and (czsc_summary.get("zs_position") == "below_zs") and board_cnt >= 2:
            tech_warnings.append("中枢下方承压(连板慎接)")

        feat = {
            "lu_min": lu_min,
            "amp_pct": round(amp_pct, 2),
            "vr_1": round(vr_1, 2),
            "vr_5": vr_5,
            "turn_yi": round(turn_yi, 2),
            "turn_pct": latest_turn_pct,
            "is_one_word": is_one_word,
            "open_times": open_times,
            "board_cnt": board_cnt,
            "seal_wan": round(seal_wan, 1),
            "seal_ratio_pct": seal_ratio_pct,
            "czsc_top_div": czsc_top_div,
            "czsc_zs_pos": czsc_zs_pos,
            "cyq_profit_pct": cyq_profit_pct,
            "below_ma20": below_ma20,
            "ret_20d_prev": ret_20d_prev,
            "mine_red_veto": mine_red_veto,
        }
        models, traps, next_rule = classify_limit_up_candidate(feat, sh_ret_pct)

        # 纯技术综合评分 V2（彻底去常规财报扣分：盘口力度 + 位置与量能 + 梯队共振与资金人气）
        score = 50
        if lu_min <= 10 * 60:
            score += 15
        elif lu_min <= 11 * 60 + 30:
            score += 8
        if open_times == 0:
            score += 10
        elif open_times <= 2:
            score += 5
        if seal_wan >= 5000 or (seal_ratio_pct is not None and seal_ratio_pct >= 15.0):
            score += 10
        elif seal_wan >= 2500 or (seal_ratio_pct is not None and seal_ratio_pct >= 5.0):
            score += 6
        if models:
            score += 15
        if 2.0 <= amp_pct < 7.0 and czsc_zs_pos == "above_zs" and not czsc_top_div:
            score += 6
        # 位置与量能核心权重
        if board_cnt == 1 and (bool(below_ma20) or (cyq_profit_pct is not None and cyq_profit_pct < 35.0)):
            score += 10
        if latest_turn_pct is not None and 3.0 <= float(latest_turn_pct) <= 15.0:
            score += 8
        elif latest_turn_pct is not None and 18.0 < float(latest_turn_pct) <= 25.0:
            score -= 10
        if vr_5 is not None and 2.5 <= vr_5 <= 5.0 and ret_20d_prev is not None and ret_20d_prev < 10.0:
            score += 8
        # 梯队与资金人气权重
        if theme_board_count >= 3:
            score += 8
        if mainline_matched:
            score += 5
        if hot_signal:
            score += 6
        # 仅保留通达信扫雷黄牌小幅扣分，不再因常规季报亏损扣分
        if mine_score is not None and not mine_red_veto and float(mine_score) < 70.0:
            score -= 5

        # 按 2 万元主板单票满仓口径测算次日涨停预估买价下的可买手数与摩擦成本
        next_limit_est = round(c * 1.10, 2) if c > 0 else 0.0
        pos_plan = calculate_single_stock_position(next_limit_est if next_limit_est > 0 else c, rcfg)
        affordable = pos_plan.shares >= 100 and (c <= float(max_stock_price))
        afford_warn = ""
        if not affordable:
            afford_warn = (
                f"高价超限：现价 {c:.2f} 元（次日涨停约 {next_limit_est:.2f} 元），"
                f"{rcfg.account_capital:.0f} 元单票账户不足买 1 手，仅作情绪标杆观察"
            )
        elif pos_plan.low_utilization_warning:
            afford_warn = f"半仓提示：满买 {pos_plan.shares} 股资金利用率 {pos_plan.capital_utilization_pct * 100:.1f}% < 75%"

        record = {
            "symbol": norm_sym,
            "code": norm_sym,
            "name": str(item.get("name") or norm_sym),
            "close": round(c, 2),
            "next_limit_est": next_limit_est,
            "board_cnt": board_cnt,
            "limit_up_time": lu_time,
            "open_times": open_times,
            "seal_wan": round(seal_wan, 1),
            "seal_ratio_pct": seal_ratio_pct,
            "turnover_yi": round(turn_yi, 2),
            "turnover_pct": latest_turn_pct,
            "amp_pct": round(amp_pct, 2),
            "vr_1": round(vr_1, 2),
            "vr_5": vr_5,
            "ma20": round(ma20_val, 2) if ma20_val is not None else None,
            "below_ma20": below_ma20,
            "ret_20d_prev": ret_20d_prev,
            "is_huge_vol_divergence": is_huge_vol_div,
            "reason": reason,
            "theme_board_count": theme_board_count,
            "top_theme_name": top_theme_name,
            "mainline_matched": mainline_matched,
            "hot_rank": hot_rank,
            "skyrocket_rank": skyrocket_rank,
            "is_skyrocket": is_skyrocket,
            "hot_rank_change": hot_rank_change,
            "hot_signal": hot_signal,
            "czsc_summary": czsc_summary,
            "cyq_profit_pct": cyq_profit_pct,
            "cyq_conc90": cyq_conc90,
            "cyq_score": cyq_score,
            "bull_ma_aligned": bull_ma_aligned,
            "hit_high_20d": hit_high_20d,
            "mine_score": mine_score,
            "financial_summary": fin_summary,
            "tech_warnings": tech_warnings,
            "score": score,
            "models_hit": models,
            "fatal_traps": traps,
            "next_day_rule": next_rule,
            "affordable": affordable,
            "affordability_warning": afford_warn,
            "position_plan": pos_plan.model_dump(),
        }
        if traps or not models:
            vetoed_list.append(record)
        else:
            gold_candidates.append(record)

    gold_candidates.sort(
        key=lambda x: (bool(x["affordable"]), len(x["models_hit"]), x["score"], x["seal_wan"]),
        reverse=True,
    )
    return {
        "radar_version": "v2_pure_tech",
        "total_main_board": len(main_pool),
        "evaluated_count": len(gold_candidates) + len(vetoed_list),
        "missing_bars_count": missing_bars_count,
        "sh_ret_pct": round(float(sh_ret_pct), 2),
        "sh_climax_veto": float(sh_ret_pct) > 0.5,
        "regime_gate": regime_gate,
        "top_themes": top_reasons,
        "gold_candidates": gold_candidates,
        "gold_count": len(gold_candidates),
        "vetoed_count": len(vetoed_list),
        "vetoed_samples": vetoed_list[:20],
    }
