"""czsc==1.0.2 强校验缠论结构适配器（支持日线、60 分钟与离线周线多周期共振）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd
from czsc import CZSC, Direction, Freq, Mark, RawBar

from src.data.normalizer import STANDARD_KLINE_COLUMNS, empty_kline_df, to_czsc_kline_df


@dataclass
class PeriodCzscReport:
    """单周期 czsc==1.0.2 结构分析标准化报告。"""

    ok: bool
    freq: str
    bars_count: int
    fx_count: int = 0
    bi_count: int = 0
    zs_count: int = 0
    latest_fx_mark: str = ""
    latest_fx_date: str = ""
    bars_since_latest_fx: int = 999
    is_recent_bottom_fx: bool = False
    latest_bi_direction: str = ""
    latest_bi_change_pct: float = 0.0
    zs_position: str = "no_zs"
    zs_position_label: str = "无有效中枢"
    bottom_divergence: bool = False
    top_divergence: bool = False
    potential_second_buy: bool = False
    potential_third_buy: bool = False
    signals: List[str] = field(default_factory=list)
    score: float = 0.0
    # 供图表渲染的结构明细
    fxs: List[Dict[str, Any]] = field(default_factory=list)
    bis: List[Dict[str, Any]] = field(default_factory=list)
    zss: List[Dict[str, Any]] = field(default_factory=list)
    # 增强可视化结构：严格三笔成枢且区分离开笔的清晰中枢、实时未确认延伸笔、构筑中枢雏形、一/二/三类买卖点
    chart_zss: List[Dict[str, Any]] = field(default_factory=list)
    pending_bi: Dict[str, Any] | None = None
    forming_zhongshu: Dict[str, Any] | None = None
    bs_points: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "freq": self.freq,
            "bars_count": self.bars_count,
            "fx_count": self.fx_count,
            "bi_count": self.bi_count,
            "zs_count": self.zs_count,
            "latest_fx_mark": self.latest_fx_mark,
            "latest_fx_date": self.latest_fx_date,
            "is_recent_bottom_fx": self.is_recent_bottom_fx,
            "latest_bi_direction": self.latest_bi_direction,
            "latest_bi_change_pct": self.latest_bi_change_pct,
            "zs_position": self.zs_position,
            "zs_position_label": self.zs_position_label,
            "bottom_divergence": self.bottom_divergence,
            "top_divergence": self.top_divergence,
            "potential_second_buy": self.potential_second_buy,
            "potential_third_buy": self.potential_third_buy,
            "signals": self.signals,
            "score": self.score,
            "recent_bis": self.bis[-6:],
            "pending_bi": self.pending_bi,
            "zhongshu": (self.chart_zss or self.zss)[-3:],
            "forming_zhongshu": self.forming_zhongshu,
            "bs_points": self.bs_points[-8:],
        }


@dataclass
class MultiPeriodCzscResult:
    """日线 + 辅助周期（60 分钟优先，离线降级周线）多周期缠论共振报告。"""

    symbol: str
    daily: PeriodCzscReport
    secondary: PeriodCzscReport | None
    secondary_freq: str  # "60m" | "W" | "none"
    resonance_signals: List[str] = field(default_factory=list)
    czsc_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "daily": self.daily.to_summary_dict(),
            "secondary_freq": self.secondary_freq,
            "secondary": self.secondary.to_summary_dict() if self.secondary else None,
            "resonance_signals": self.resonance_signals,
            "czsc_score": self.czsc_score,
        }


def df_to_raw_bars(df: pd.DataFrame, freq: Freq = Freq.D) -> List[RawBar]:
    """
    将清洗后的 DataFrame 严格截断至 8 列契约并转换为 czsc==1.0.2 RawBar 列表。
    严禁含时区（tz-aware）、NaN 或非正 OHLCV。
    """
    clean = to_czsc_kline_df(df)
    if clean.empty:
        return []

    bars: List[RawBar] = []
    for idx, row in enumerate(clean.itertuples(index=False)):
        bars.append(
            RawBar(
                symbol=str(row.symbol),
                id=idx,
                dt=pd.Timestamp(row.dt).to_pydatetime(),
                freq=freq,
                open=float(row.open),
                close=float(row.close),
                high=float(row.high),
                low=float(row.low),
                vol=float(row.volume),
                amount=float(row.amount),
            )
        )
    return bars


def resample_daily_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """将标准日线 DataFrame 按周聚合成周线（离线无 60m 数据时作为辅助共振周期）。"""
    clean = to_czsc_kline_df(daily_df)
    if clean.empty:
        return empty_kline_df(include_turnover_rate=False)

    symbol = str(clean["symbol"].iloc[0])
    work = clean.set_index("dt")
    weekly = (
        work.resample("W-FRI")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
                "amount": "sum",
            }
        )
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    if weekly.empty:
        return empty_kline_df(include_turnover_rate=False)
    weekly["symbol"] = symbol
    weekly["dt"] = pd.to_datetime(weekly["dt"]).dt.tz_localize(None) if getattr(weekly["dt"].dt, "tz", None) else pd.to_datetime(weekly["dt"])
    weekly = weekly.loc[weekly["volume"] > 0.0].reset_index(drop=True)
    return weekly[STANDARD_KLINE_COLUMNS]


def _fmt_dt(dt_obj: Any, is_intraday: bool) -> str:
    ts = pd.Timestamp(dt_obj)
    return ts.strftime("%Y-%m-%d %H:%M") if is_intraday else ts.strftime("%Y-%m-%d")


def _calc_macd_hist(closes: List[float]) -> List[float]:
    """无未来函数计算标准 MACD(12,26,9) 柱状值，用于衡量缠论笔力度与背驰。"""
    if not closes:
        return []

    def _ema(vals: List[float], period: int) -> List[float]:
        k = 2.0 / (period + 1)
        out = [vals[0]]
        for v in vals[1:]:
            out.append(v * k + out[-1] * (1.0 - k))
        return out

    ema12 = _ema(closes, 12)
    ema26 = _ema(closes, 26)
    dif = [a - b for a, b in zip(ema12, ema26)]
    dea = _ema(dif, 9)
    return [(d - e) * 2.0 for d, e in zip(dif, dea)]


def _attach_bi_macd_area(
    raw_bars: List[RawBar],
    bis_out: List[Dict[str, Any]],
    is_intraday: bool,
) -> None:
    """为每根已确认笔计算对应区间内的同向 MACD 柱体面积，作为背驰力度判据。"""
    if not raw_bars or not bis_out:
        return
    hist = _calc_macd_hist([float(b.close) for b in raw_bars])
    dt_to_idx = {_fmt_dt(b.dt, is_intraday): idx for idx, b in enumerate(raw_bars)}
    for bi in bis_out:
        s_i = dt_to_idx.get(bi["start_date"], 0)
        e_i = dt_to_idx.get(bi["end_date"], s_i)
        seg = hist[s_i : e_i + 1] if e_i >= s_i else hist[e_i : s_i + 1]
        if bi["direction"] == "up":
            area = sum(h for h in seg if h > 0)
        else:
            area = sum(abs(h) for h in seg if h < 0)
        bi["macd_area"] = round(float(area), 4)


def _build_pending_bi(
    raw_bars: List[RawBar],
    bis_out: List[Dict[str, Any]],
    is_intraday: bool,
) -> Dict[str, Any] | None:
    """
    基于最后一个已确认笔之后的尾部 K 线提取实时未确认延伸笔（严格无未来函数）：
    - 尾部创出原方向极值则记为同向延伸；
    - 否则若出现反向有效高低点，则记为正在构筑中的反向未确认笔。
    """
    if not raw_bars or not bis_out:
        return None
    last_bi = bis_out[-1]
    last_end_dt = str(last_bi["end_date"])
    tail = [(b, _fmt_dt(b.dt, is_intraday)) for b in raw_bars if _fmt_dt(b.dt, is_intraday) > last_end_dt]
    if not tail:
        return None

    last_px = float(last_bi["end_price"])
    if last_bi["direction"] == "down":
        max_bar, max_dt = max(tail, key=lambda x: float(x[0].high))
        min_bar, min_dt = min(tail, key=lambda x: float(x[0].low))
        if float(min_bar.low) < last_px and min_dt >= max_dt:
            ep = round(float(min_bar.low), 3)
            return {
                "start_date": last_end_dt,
                "end_date": min_dt,
                "start_price": round(last_px, 3),
                "end_price": ep,
                "high": round(max(last_px, ep), 3),
                "low": ep,
                "direction": "down",
                "is_extension": True,
                "confirmed": False,
                "chg_pct": round((ep - last_px) / max(last_px, 1e-6) * 100.0, 2),
            }
        if float(max_bar.high) > last_px:
            ep = round(float(max_bar.high), 3)
            return {
                "start_date": last_end_dt,
                "end_date": max_dt,
                "start_price": round(last_px, 3),
                "end_price": ep,
                "high": ep,
                "low": round(last_px, 3),
                "direction": "up",
                "is_extension": False,
                "confirmed": False,
                "chg_pct": round((ep - last_px) / max(last_px, 1e-6) * 100.0, 2),
            }
    else:
        min_bar, min_dt = min(tail, key=lambda x: float(x[0].low))
        max_bar, max_dt = max(tail, key=lambda x: float(x[0].high))
        if float(max_bar.high) > last_px and max_dt >= min_dt:
            ep = round(float(max_bar.high), 3)
            return {
                "start_date": last_end_dt,
                "end_date": max_dt,
                "start_price": round(last_px, 3),
                "end_price": ep,
                "high": ep,
                "low": round(min(last_px, ep), 3),
                "direction": "up",
                "is_extension": True,
                "confirmed": False,
                "chg_pct": round((ep - last_px) / max(last_px, 1e-6) * 100.0, 2),
            }
        if float(min_bar.low) < last_px:
            ep = round(float(min_bar.low), 3)
            return {
                "start_date": last_end_dt,
                "end_date": min_dt,
                "start_price": round(last_px, 3),
                "end_price": ep,
                "high": round(last_px, 3),
                "low": ep,
                "direction": "down",
                "is_extension": False,
                "confirmed": False,
                "chg_pct": round((ep - last_px) / max(last_px, 1e-6) * 100.0, 2),
            }
    return None


def _build_clean_zhongshu_internal(
    bis_out: List[Dict[str, Any]],
    max_ext_bis: int = 9,
) -> tuple[List[Dict[str, Any]], List[tuple[int, int]], int, bool]:
    """
    基于 czsc==1.0.2 已确认笔，严格按「连续 3 笔重叠成枢 + 有效离开笔不拖入旧枢 + 单枢最多 9 笔」
    提取清晰中枢矩形与起止笔索引（避免 czsc 原生 zs_list 出现 2 笔伪枢或 15 笔巨型吞并框掩盖买卖点）。
    """
    if len(bis_out) < 3:
        return [], [], -1, False

    zss: List[Dict[str, Any]] = []
    zs_spans: List[tuple[int, int]] = []
    i = 0
    last_end_idx = -1
    last_break_by_leave = False
    while i <= len(bis_out) - 3:
        b1, b2, b3 = bis_out[i], bis_out[i + 1], bis_out[i + 2]
        zg = round(min(float(b1["high"]), float(b2["high"]), float(b3["high"])), 3)
        zd = round(max(float(b1["low"]), float(b2["low"]), float(b3["low"])), 3)
        if zg > zd:
            gg = round(max(float(b1["high"]), float(b2["high"]), float(b3["high"])), 3)
            dd = round(min(float(b1["low"]), float(b2["low"]), float(b3["low"])), 3)
            end_idx = i + 2
            broke_by_leave = False
            while end_idx + 1 < len(bis_out) and (end_idx - i + 1) < max_ext_bis:
                nb = bis_out[end_idx + 1]
                # 完全脱离中枢价格带，必然已结束
                if float(nb["low"]) > zg or float(nb["high"]) < zd:
                    break
                # 向下/向上有效离开：终点落于中枢外且无后续笔拉回中枢（构成三卖/三买或趋势离开）
                if float(nb["end_price"]) < zd:
                    if end_idx + 2 >= len(bis_out) or float(bis_out[end_idx + 2]["high"]) < zd:
                        broke_by_leave = True
                        break
                if float(nb["end_price"]) > zg:
                    if end_idx + 2 >= len(bis_out) or float(bis_out[end_idx + 2]["low"]) > zg * 0.985:
                        broke_by_leave = True
                        break
                gg = round(max(gg, float(nb["high"])), 3)
                dd = round(min(dd, float(nb["low"])), 3)
                end_idx += 1

            zss.append(
                {
                    "start_date": bis_out[i]["start_date"],
                    "end_date": bis_out[end_idx]["end_date"],
                    "zg": zg,
                    "zd": zd,
                    "gg": gg,
                    "dd": dd,
                    "zz": round((zg + zd) / 2.0, 3),
                    "bi_count": end_idx - i + 1,
                }
            )
            zs_spans.append((i, end_idx))
            last_end_idx = end_idx
            last_break_by_leave = broke_by_leave
            i = (end_idx + 2) if broke_by_leave else (end_idx + 1)
        else:
            i += 1
    return zss, zs_spans, last_end_idx, last_break_by_leave


def _build_forming_zhongshu(
    bis_out: List[Dict[str, Any]],
    pending_bi: Dict[str, Any] | None,
    last_end_idx: int,
    last_break_by_leave: bool,
) -> Dict[str, Any] | None:
    """
    识别尾部正在构筑中的「中枢雏形」：
    当离开上一个正式中枢后已有 >=2 笔确认笔，且当前未完成反向延伸笔与之价格重叠时，
    输出青色虚线构筑中中枢区间，辅助判断脚下新平台。
    """
    if not pending_bi or pending_bi.get("is_extension") or len(bis_out) < 2:
        return None
    rem_start = (last_end_idx + 2) if last_break_by_leave else (last_end_idx + 1)
    rem_bis = bis_out[rem_start:] if last_end_idx >= 0 else bis_out
    if len(rem_bis) < 2:
        return None
    b1, b2 = rem_bis[-2], rem_bis[-1]
    if pending_bi["direction"] == b2["direction"]:
        return None
    fzg = round(min(float(b1["high"]), float(b2["high"]), float(pending_bi["high"])), 3)
    fzd = round(max(float(b1["low"]), float(b2["low"]), float(pending_bi["low"])), 3)
    if fzg <= fzd:
        return None
    return {
        "start_date": b1["start_date"],
        "end_date": pending_bi["end_date"],
        "zg": fzg,
        "zd": fzd,
        "gg": round(max(float(b1["high"]), float(b2["high"]), float(pending_bi["high"])), 3),
        "dd": round(min(float(b1["low"]), float(b2["low"]), float(pending_bi["low"])), 3),
        "bi_count": 3,
        "confirmed": False,
    }


def _detect_bs_points(
    bis_out: List[Dict[str, Any]],
    zss_clean: List[Dict[str, Any]],
    zs_spans: List[tuple[int, int]],
) -> List[Dict[str, Any]]:
    """
    基于清晰中枢区间、确认笔与 MACD 面积背驰，推导标准一/二/三类买卖点（无未来函数）：
    - 3B 三买 / 3S 三卖(减仓)：离开中枢后的首次回踩不破 ZG / 首次反抽不过 ZD；
    - 1B 一买(背驰) / 1S 一卖(背驰)：脱离中枢创新低/新高但跌幅或 MACD 面积明显背驰；
    - 2B 二买 / 2S 二卖(减仓)：一买后回踩不破前低 / 一卖后反抽不过前高。
    """
    if not bis_out or not zss_clean or not zs_spans:
        return []

    markers: Dict[str, Dict[str, Any]] = {}

    def _add(dt: str, price: float, code: str, label: str, kind: str, reason: str) -> None:
        if not dt:
            return
        markers[dt] = {
            "date": dt,
            "price": round(float(price), 3),
            "code": code,
            "label": label,
            "kind": kind,
            "reason": reason,
        }

    for z_idx, (zs, (s_i, e_i)) in enumerate(zip(zss_clean, zs_spans)):
        zg, zd = float(zs["zg"]), float(zs["zd"])
        after_start = e_i + 1
        scan_end = zs_spans[z_idx + 1][0] if z_idx + 1 < len(zs_spans) else len(bis_out)
        if after_start >= len(bis_out):
            continue

        pre_downs = [bis_out[j] for j in range(max(0, s_i - 3), s_i) if bis_out[j]["direction"] == "down"]
        pre_ups = [bis_out[j] for j in range(max(0, s_i - 3), s_i) if bis_out[j]["direction"] == "up"]

        # 1) 严格三买 / 三卖：紧邻离开中枢的首笔 + 首次回踩/反抽笔
        if after_start + 1 < len(bis_out):
            b_leave = bis_out[after_start]
            b_confirm = bis_out[after_start + 1]
            if (
                b_leave["direction"] == "up"
                and float(b_leave["end_price"]) > zg
                and b_confirm["direction"] == "down"
                and float(b_confirm["end_price"]) >= zg * 0.985
            ):
                _add(
                    b_confirm["end_date"],
                    float(b_confirm["end_price"]),
                    "3B",
                    "三买",
                    "buy",
                    f"突破中枢上沿 ZG({zg:.2f}) 后首次回踩({float(b_confirm['end_price']):.2f})不破，趋势确认买点",
                )
            elif (
                b_leave["direction"] == "down"
                and float(b_leave["end_price"]) < zd
                and b_confirm["direction"] == "up"
                and float(b_confirm["end_price"]) < zd
            ):
                _add(
                    b_confirm["end_date"],
                    float(b_confirm["end_price"]),
                    "3S",
                    "三卖(减仓)",
                    "sell",
                    f"跌破中枢下沿 ZD({zd:.2f}) 后首次反抽({float(b_confirm['end_price']):.2f})不过，破位减仓/回避点",
                )

        # 2) 中枢离开段一买 / 一卖 / 二买 / 二卖
        found_1b_idx: int | None = None
        found_1s_idx: int | None = None
        for k in range(after_start, scan_end):
            b = bis_out[k]
            ep = float(b["end_price"])
            if b["direction"] == "down" and ep < zd * 0.985:
                prev_downs = [bis_out[j] for j in range(max(0, k - 4), k) if bis_out[j]["direction"] == "down"]
                ref = prev_downs[-1] if prev_downs else (pre_downs[-1] if pre_downs else None)
                if ref and ep < float(ref["end_price"]):
                    pct_weaker = abs(float(b["chg_pct"])) < abs(float(ref["chg_pct"])) * 0.88
                    ref_area = float(ref.get("macd_area") or 0.0)
                    cur_area = float(b.get("macd_area") or 0.0)
                    macd_weaker = ref_area > 0 and cur_area < ref_area * 0.85
                    if pct_weaker or macd_weaker:
                        _add(
                            b["end_date"],
                            ep,
                            "1B",
                            "一买(背驰)",
                            "buy",
                            f"中枢 ZD({zd:.2f}) 下方创出新低({ep:.2f})但下跌力度/MACD绿柱背驰，左侧拐点试错",
                        )
                        found_1b_idx = k

            if b["direction"] == "up" and ep > zg * 1.015:
                prev_ups = [bis_out[j] for j in range(max(0, k - 4), k) if bis_out[j]["direction"] == "up"]
                ref = prev_ups[-1] if prev_ups else (pre_ups[-1] if pre_ups else None)
                if ref and ep > float(ref["end_price"]):
                    pct_weaker = abs(float(b["chg_pct"])) < abs(float(ref["chg_pct"])) * 0.88
                    ref_area = float(ref.get("macd_area") or 0.0)
                    cur_area = float(b.get("macd_area") or 0.0)
                    macd_weaker = ref_area > 0 and cur_area < ref_area * 0.85
                    if pct_weaker or macd_weaker:
                        _add(
                            b["end_date"],
                            ep,
                            "1S",
                            "一卖(背驰)",
                            "sell",
                            f"中枢 ZG({zg:.2f}) 上方创出新高({ep:.2f})但上涨力度/MACD红柱背驰，冲高减仓兑现",
                        )
                        found_1s_idx = k

            if found_1b_idx is not None and k == found_1b_idx + 2 and b["direction"] == "down":
                if ep > float(bis_out[found_1b_idx]["end_price"]):
                    _add(
                        b["end_date"],
                        ep,
                        "2B",
                        "二买",
                        "buy",
                        f"一买({float(bis_out[found_1b_idx]['end_price']):.2f})后首次回踩次低({ep:.2f})不破前低，右侧主买点",
                    )

            if found_1s_idx is not None and k == found_1s_idx + 2 and b["direction"] == "up":
                if ep < float(bis_out[found_1s_idx]["end_price"]):
                    _add(
                        b["end_date"],
                        ep,
                        "2S",
                        "二卖(减仓)",
                        "sell",
                        f"一卖({float(bis_out[found_1s_idx]['end_price']):.2f})后首次反抽次高({ep:.2f})不过前高，右侧减仓确认",
                    )

    return sorted(markers.values(), key=lambda x: x["date"])


def analyze_single_period(df: pd.DataFrame, freq: Freq = Freq.D) -> PeriodCzscReport:
    """使用官方 czsc==1.0.2 对单周期 K 线提取分型、笔、中枢、背驰与买卖点结构。"""
    freq_label = "60m" if freq == Freq.F60 else ("W" if freq == Freq.W else "D")
    is_intraday = freq in (Freq.F1, Freq.F5, Freq.F15, Freq.F30, Freq.F60)

    raw_bars = df_to_raw_bars(df, freq=freq)
    if len(raw_bars) < 15:
        return PeriodCzscReport(ok=False, freq=freq_label, bars_count=len(raw_bars))

    c = CZSC(raw_bars)
    last_close = raw_bars[-1].close

    # 1. 提取分型列表
    fxs_out: List[Dict[str, Any]] = []
    for fx in c.fx_list:
        mark_str = "G" if fx.mark == Mark.G else "D"
        fxs_out.append(
            {
                "dt": _fmt_dt(fx.dt, is_intraday),
                "mark": mark_str,
                "price": round(float(fx.fx), 3),
                "high": round(float(fx.high), 3),
                "low": round(float(fx.low), 3),
            }
        )

    # 2. 提取笔列表
    bis_out: List[Dict[str, Any]] = []
    for bi in c.bi_list:
        is_up = bi.direction == Direction.Up
        start_px = float(bi.low if is_up else bi.high)
        end_px = float(bi.high if is_up else bi.low)
        chg_pct = round((end_px - start_px) / max(start_px, 1e-9) * 100.0, 2)
        bis_out.append(
            {
                "start_date": _fmt_dt(bi.sdt, is_intraday),
                "end_date": _fmt_dt(bi.edt, is_intraday),
                "start_price": round(start_px, 3),
                "end_price": round(end_px, 3),
                "high": round(float(bi.high), 3),
                "low": round(float(bi.low), 3),
                "direction": "up" if is_up else "down",
                "chg_pct": chg_pct,
                "power_price": round(float(bi.power_price), 4),
                "power_volume": round(float(bi.power_volume), 2),
                "length": int(bi.length),
            }
        )

    # 3. 提取有效中枢列表（优先取 czsc 原生 zs_list，若仅剩 3 笔以上未成段则补充最近有效笔中枢）
    zss_out: List[Dict[str, Any]] = []
    for zs in c.zs_list:
        try:
            valid = bool(zs.is_valid()) if callable(zs.is_valid) else bool(zs.is_valid)
        except Exception:
            valid = float(zs.zg) > float(zs.zd)
        if not valid or float(zs.zg) <= float(zs.zd):
            continue
        zss_out.append(
            {
                "start_date": _fmt_dt(zs.sdt, is_intraday),
                "end_date": _fmt_dt(zs.edt, is_intraday),
                "zg": round(float(zs.zg), 3),
                "zd": round(float(zs.zd), 3),
                "gg": round(float(zs.gg), 3),
                "dd": round(float(zs.dd), 3),
                "zz": round(float(zs.zz), 3),
                "bi_count": len(zs.bis),
            }
        )

    # 3B. 附加 MACD 力度面积、清晰三笔中枢、实时未确认延伸笔、构筑中中枢雏形与缠论一/二/三类买卖点
    _attach_bi_macd_area(raw_bars, bis_out, is_intraday)
    pending_bi = _build_pending_bi(raw_bars, bis_out, is_intraday)
    chart_zss, zs_spans, last_end_idx, last_break_by_leave = _build_clean_zhongshu_internal(bis_out)
    forming_zs = _build_forming_zhongshu(bis_out, pending_bi, last_end_idx, last_break_by_leave)
    bs_points = _detect_bs_points(bis_out, chart_zss, zs_spans)

    # 4. 关键结构信号与评分判定
    signals: List[str] = []
    latest_fx_mark = ""
    latest_fx_date = ""
    bars_since_fx = 999
    is_recent_bottom_fx = False

    if c.fx_list:
        last_fx = c.fx_list[-1]
        latest_fx_mark = "底分型" if last_fx.mark == Mark.D else "顶分型"
        latest_fx_date = _fmt_dt(last_fx.dt, is_intraday)
        # 计算最新分型距离最后一根 K 线的跨度
        dt_to_idx = {b.dt: i for i, b in enumerate(raw_bars)}
        fx_idx = dt_to_idx.get(last_fx.dt, len(raw_bars) - 1)
        bars_since_fx = (len(raw_bars) - 1) - fx_idx
        if last_fx.mark == Mark.D and bars_since_fx <= 5 and last_close >= float(last_fx.low):
            is_recent_bottom_fx = True
            signals.append(f"{freq_label}近期底分型企稳({latest_fx_date})")
        elif last_fx.mark == Mark.G and bars_since_fx <= 3:
            signals.append(f"{freq_label}近期顶分型警惕({latest_fx_date})")

    latest_bi_dir = ""
    latest_bi_chg = 0.0
    if bis_out:
        last_bi = bis_out[-1]
        latest_bi_dir = last_bi["direction"]
        latest_bi_chg = last_bi["chg_pct"]
        dir_cn = "向上笔" if latest_bi_dir == "up" else "向下笔"
        signals.append(f"{freq_label}最新笔:{dir_cn}({last_bi['start_price']}->{last_bi['end_price']})")

    # 笔力度底背驰 / 顶背驰
    down_bis = [b for b in bis_out if b["direction"] == "down"]
    up_bis = [b for b in bis_out if b["direction"] == "up"]
    bottom_div = False
    top_div = False

    if len(down_bis) >= 2:
        prev_d, cur_d = down_bis[-2], down_bis[-1]
        if cur_d["end_price"] < prev_d["end_price"] and (
            cur_d["power_price"] < prev_d["power_price"] * 0.85
            or (prev_d["power_volume"] > 0 and cur_d["power_volume"] < prev_d["power_volume"] * 0.80)
        ):
            bottom_div = True
            signals.append(f"{freq_label}笔力度底背驰")

    if len(up_bis) >= 2:
        prev_u, cur_u = up_bis[-2], up_bis[-1]
        if cur_u["end_price"] > prev_u["end_price"] and cur_u["power_price"] < prev_u["power_price"] * 0.78:
            top_div = True
            signals.append(f"{freq_label}笔力度顶背驰警示")

    # 中枢相对位置与二买/三买判定
    zs_pos = "no_zs"
    zs_pos_label = "无有效中枢"
    pot_2b = False
    pot_3b = False

    if zss_out:
        last_zs = zss_out[-1]
        zg, zd = last_zs["zg"], last_zs["zd"]
        if last_close > zg:
            zs_pos = "above_zs"
            zs_pos_label = f"中枢上方(收盘{last_close:.2f}>ZG={zg})"
            if latest_bi_dir == "down" and bis_out[-1]["end_price"] >= zg * 0.985:
                pot_3b = True
                signals.append(f"{freq_label}潜在三买(回踩不破ZG {zg})")
            elif len(down_bis) >= 1 and down_bis[-1]["end_price"] >= zg * 0.985 and latest_bi_dir == "up":
                pot_3b = True
                signals.append(f"{freq_label}三买向上确认(前低守住ZG {zg})")
        elif last_close < zd:
            zs_pos = "below_zs"
            zs_pos_label = f"中枢下方(收盘{last_close:.2f}<ZD={zd})"
            if bottom_div:
                signals.append(f"{freq_label}中枢下方底背驰(关注一买)")
        else:
            zs_pos = "inside_zs"
            zs_pos_label = f"中枢区间内(ZD={zd}~ZG={zg})"

    # 潜在二买：次低高于前低且当前站稳次低上方
    if len(down_bis) >= 2 and down_bis[-1]["end_price"] > down_bis[-2]["end_price"] and last_close > down_bis[-1]["end_price"]:
        pot_2b = True
        signals.append(f"{freq_label}潜在二买(抬高底{down_bis[-2]['end_price']}->{down_bis[-1]['end_price']})")

    # 右侧中枢向上离开笔加速判定
    up_leaving_accel = bool(
        zs_pos == "above_zs" and latest_bi_dir == "up" and latest_bi_chg >= 5.0
    )
    if up_leaving_accel:
        signals.append(f"{freq_label}中枢向上离开笔加速(+{latest_bi_chg:.1f}%)")

    # 确定性单周期缠论右侧强结构打分（0~100）：
    # 聚焦三买/中枢向上离开笔加速（最高 75 分）+ 左侧底分型大幅降权（最高 15 分）+ 基础结构分 10 分
    right_score = 0.0
    if pot_3b:
        right_score += 38.0
    if zs_pos == "above_zs":
        right_score += 20.0
    elif zs_pos == "inside_zs":
        right_score += 8.0
    if up_leaving_accel:
        right_score += 20.0
    elif latest_bi_dir == "up":
        right_score += 10.0
    right_score = min(75.0, right_score)

    left_score = 0.0
    if is_recent_bottom_fx:
        left_score += 10.0
    if pot_2b or bottom_div:
        left_score += 5.0
    left_score = min(15.0, left_score)

    penalty = 0.0
    if zs_pos == "below_zs":
        penalty += 10.0
    if top_div:
        penalty += 18.0
    if latest_fx_mark == "顶分型" and bars_since_fx <= 2:
        penalty += 12.0

    score = round(min(100.0, max(0.0, 10.0 + right_score + left_score - penalty)), 2)

    return PeriodCzscReport(
        ok=True,
        freq=freq_label,
        bars_count=len(raw_bars),
        fx_count=len(fxs_out),
        bi_count=len(bis_out),
        zs_count=len(zss_out),
        latest_fx_mark=latest_fx_mark,
        latest_fx_date=latest_fx_date,
        bars_since_latest_fx=bars_since_fx,
        is_recent_bottom_fx=is_recent_bottom_fx,
        latest_bi_direction=latest_bi_dir,
        latest_bi_change_pct=latest_bi_chg,
        zs_position=zs_pos,
        zs_position_label=zs_pos_label,
        bottom_divergence=bottom_div,
        top_divergence=top_div,
        potential_second_buy=pot_2b,
        potential_third_buy=pot_3b,
        signals=signals,
        score=score,
        fxs=fxs_out,
        bis=bis_out,
        zss=zss_out,
        chart_zss=chart_zss,
        pending_bi=pending_bi,
        forming_zhongshu=forming_zs,
        bs_points=bs_points,
    )


def analyze_multi_period(
    daily_df: pd.DataFrame,
    bars_60m_df: pd.DataFrame | None = None,
    use_weekly_fallback: bool = True,
) -> MultiPeriodCzscResult:
    """
    执行日线 + 辅助周期多周期缠论共振分析：
    - 若传入有效 60 分钟 K 线（>=20 根），以日线 + 60 分钟共振；
    - 否则（如离线批跑模式）自动以日线合成周线进行日线 + 周线共振。
    """
    clean_d = to_czsc_kline_df(daily_df)
    symbol = str(clean_d["symbol"].iloc[0]) if not clean_d.empty else "UNKNOWN"
    daily_rep = analyze_single_period(clean_d, freq=Freq.D)

    secondary_rep: PeriodCzscReport | None = None
    secondary_freq = "none"

    if bars_60m_df is not None and len(bars_60m_df) >= 20:
        secondary_rep = analyze_single_period(bars_60m_df, freq=Freq.F60)
        if secondary_rep.ok:
            secondary_freq = "60m"
    elif use_weekly_fallback and len(clean_d) >= 75:
        weekly_df = resample_daily_to_weekly(clean_d)
        if len(weekly_df) >= 15:
            secondary_rep = analyze_single_period(weekly_df, freq=Freq.W)
            if secondary_rep.ok:
                secondary_freq = "W"

    resonance: List[str] = []

    # 按 Task Spec 权重合成右侧强结构缠论综合分（满分 100）：
    # 1) 三买与中枢向上离开笔加速：占 60%（满分 60 分）
    right_part = 0.0
    if daily_rep.ok:
        if daily_rep.potential_third_buy:
            right_part += 30.0
        if daily_rep.zs_position == "above_zs":
            right_part += 15.0
        elif daily_rep.zs_position == "inside_zs":
            right_part += 5.0
        if daily_rep.latest_bi_direction == "up":
            if daily_rep.latest_bi_change_pct >= 5.0:
                right_part += 15.0
            else:
                right_part += 8.0
        right_part = min(60.0, right_part)

    # 2) 日线与 60 分钟（离线周线）多头共振：占 25%（满分 25 分）
    resonance_part = 0.0
    if daily_rep.ok and secondary_rep is not None and secondary_rep.ok:
        daily_right_bull = (
            daily_rep.potential_third_buy
            or daily_rep.zs_position == "above_zs"
            or daily_rep.latest_bi_direction == "up"
        )
        sec_right_bull = (
            secondary_rep.potential_third_buy
            or secondary_rep.zs_position == "above_zs"
            or secondary_rep.latest_bi_direction == "up"
        )
        if daily_right_bull and sec_right_bull:
            resonance.append(f"日线与{secondary_freq}右侧多头结构共振")
            resonance_part += 15.0
        elif daily_right_bull or sec_right_bull:
            resonance_part += 7.0

        if daily_rep.potential_third_buy and secondary_rep.zs_position == "above_zs":
            resonance.append(f"日线三买+{secondary_freq}中枢上方强势加速共振")
            resonance_part += 10.0
        elif daily_rep.zs_position == "above_zs" and secondary_rep.zs_position == "above_zs":
            resonance.append(f"日线+{secondary_freq}双周期中枢上方多头共振")
            resonance_part += 8.0

        if secondary_rep.top_divergence:
            resonance.append(f"{secondary_freq}出现顶背驰需防短线回踩")
            resonance_part = max(0.0, resonance_part - 8.0)
        resonance_part = min(25.0, resonance_part)
    elif daily_rep.ok:
        # 无辅助周期时按日线右侧强弱折算（最高 12 分）
        resonance_part = round(right_part * 0.20, 2)

    # 3) 左侧底分型大幅降权：占 15%（满分 15 分）
    left_part = 0.0
    if daily_rep.ok:
        if daily_rep.is_recent_bottom_fx:
            left_part += 10.0
        if daily_rep.potential_second_buy or daily_rep.bottom_divergence:
            left_part += 5.0
        left_part = min(15.0, left_part)

    # 4) 顶部风险扣分
    risk_penalty = 0.0
    if daily_rep.ok:
        if daily_rep.top_divergence:
            risk_penalty += 15.0
        if daily_rep.latest_fx_mark == "顶分型" and daily_rep.bars_since_latest_fx <= 2:
            risk_penalty += 10.0
        if daily_rep.zs_position == "below_zs":
            risk_penalty += 8.0

    czsc_score = round(min(100.0, max(0.0, right_part + resonance_part + left_part - risk_penalty)), 2)

    return MultiPeriodCzscResult(
        symbol=symbol,
        daily=daily_rep,
        secondary=secondary_rep,
        secondary_freq=secondary_freq,
        resonance_signals=resonance,
        czsc_score=czsc_score,
    )


def _safe_pos_float(val: Any) -> float | None:
    """将输入安全转为正浮点数，非法或非正值返回 None。"""
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, 3) if f > 0 else None
    except (TypeError, ValueError):
        return None


def compute_key_price_levels(
    daily_df: pd.DataFrame,
    czsc_result: MultiPeriodCzscResult | None = None,
    ai_decision: Dict[str, Any] | None = None,
    hard_stop_loss_pct: float = -0.05,
) -> Dict[str, Any]:
    """
    计算图表与详情卡统一使用的关键买卖与风控锚点价位：
    - 若已存在 AI 研判与 T+1 计划，优先采用 AI 确认的止损/支撑/压力价位；
    - 否则结合 czsc 最新中枢（ZG/ZD）、构筑雏形、均线（MA5/10/20）与 -5% 硬止损纪律自动推导。
    """
    clean = to_czsc_kline_df(daily_df)
    if clean.empty:
        return {}

    closes = clean["close"].astype(float).tolist()
    highs = clean["high"].astype(float).tolist()
    lows = clean["low"].astype(float).tolist()
    close = closes[-1]

    ma5 = float(pd.Series(closes).tail(5).mean()) if len(closes) >= 5 else close
    ma10 = float(pd.Series(closes).tail(10).mean()) if len(closes) >= 10 else ma5
    ma20 = float(pd.Series(closes).tail(20).mean()) if len(closes) >= 20 else ma10
    high_20 = max(highs[-min(20, len(highs)) :])
    low_20 = min(lows[-min(20, len(lows)) :])

    daily_rep = czsc_result.daily if czsc_result and czsc_result.daily.ok else None
    zss = (daily_rep.chart_zss or daily_rep.zss) if daily_rep else []
    last_zs = zss[-1] if zss else None
    fzs = daily_rep.forming_zhongshu if daily_rep else None

    # 1. 自动技术锚点：收集位于现价下方的有效支撑候选与上方的有效压力候选
    sup_candidates: List[tuple[float, str]] = []
    res_candidates: List[tuple[float, str]] = []

    if last_zs:
        zg, zd = float(last_zs["zg"]), float(last_zs["zd"])
        if close * 0.85 <= zg <= close * 0.995:
            sup_candidates.append((zg, "中枢ZG"))
        elif close * 1.005 <= zg <= close * 1.25:
            res_candidates.append((zg, "中枢ZG"))
        if close * 0.85 <= zd <= close * 0.995:
            sup_candidates.append((zd, "中枢ZD"))
        elif close * 1.005 <= zd <= close * 1.25:
            res_candidates.append((zd, "中枢ZD"))

    if fzs:
        fzg, fzd = float(fzs["zg"]), float(fzs["zd"])
        if close * 0.88 <= fzd <= close * 0.995:
            sup_candidates.append((fzd, "雏形ZD"))
        if close * 1.01 <= fzg <= close * 1.22:
            res_candidates.append((fzg, "雏形ZG"))

    for px, lbl in ((ma5, "MA5"), (ma10, "MA10"), (ma20, "MA20")):
        if close * 0.88 <= px <= close * 0.992:
            sup_candidates.append((px, lbl))
        elif close * 1.015 <= px <= close * 1.20:
            res_candidates.append((px, lbl))

    if high_20 > close * 1.015:
        res_candidates.append((high_20, "20日高"))

    # 支撑取距离现价最近且不太贴身的下方锚点；压力取上方最近有效阻力
    if sup_candidates:
        sup_px, sup_lbl = max(sup_candidates, key=lambda x: x[0])
    else:
        sup_px, sup_lbl = max(low_20, close * 0.96), "短线支撑"

    if res_candidates:
        res_px, res_lbl = min(res_candidates, key=lambda x: x[0])
    else:
        res_px, res_lbl = close * 1.08, "前高延伸"

    # 阶段一硬止损：遵循 2 万元单票满仓 -5% 硬纪律，且参考支撑下方防毛刺破位
    disc_sl = close * (1.0 + min(-0.02, float(hard_stop_loss_pct)))
    if sup_px < close and sup_px * 0.985 >= close * 0.92 and abs(sup_px * 0.985 - disc_sl) / close <= 0.025:
        sl_px = min(disc_sl, sup_px * 0.985)
        sl_lbl = f"破{sup_lbl}" if sl_px < disc_sl else "-5%纪律"
    else:
        sl_px = disc_sl
        sl_lbl = "-5%纪律"

    source = "auto"
    source_label = "缠论/2万纪律自动参考"

    # 2. 若已存在 AI 研判 / T+1 计划，优先采用 AI 确认价位
    if isinstance(ai_decision, dict) and ai_decision:
        dash = ai_decision.get("dashboard") or {}
        kl = dash.get("key_levels") or {}
        t1 = dash.get("t1_plan") or {}
        ai_sl = _safe_pos_float(t1.get("hard_stop_price")) or _safe_pos_float(kl.get("stop_loss_price"))
        ai_sup = _safe_pos_float(kl.get("support_price"))
        ai_res = _safe_pos_float(kl.get("resistance_price"))
        if ai_sl or ai_sup or ai_res:
            source = "confirmed"
            source_label = "AI + T+1 计划确认"
            if ai_sl:
                sl_px, sl_lbl = ai_sl, "AI硬止损"
            if ai_sup:
                sup_px, sup_lbl = ai_sup, "AI支撑"
            if ai_res:
                res_px, res_lbl = ai_res, "AI压力"

    return {
        "source": source,
        "source_label": source_label,
        "latest_close": round(close, 3),
        "ma5": round(ma5, 3),
        "ma10": round(ma10, 3),
        "ma20": round(ma20, 3),
        "stop_loss": round(float(sl_px), 2),
        "stop_loss_label": sl_lbl,
        "support": round(float(sup_px), 2),
        "support_label": sup_lbl,
        "buy_price": round(float(sup_px), 2),
        "buy_price_label": sup_lbl,
        "resistance": round(float(res_px), 2),
        "resistance_label": res_lbl,
        "reduce_price": round(float(res_px), 2),
        "reduce_price_label": res_lbl,
    }


def build_chan_trade_advice(
    daily_df: pd.DataFrame,
    czsc_result: MultiPeriodCzscResult | None,
    key_levels: Dict[str, Any] | None = None,
    ai_decision: Dict[str, Any] | None = None,
    hard_stop_loss_pct: float = -0.05,
) -> Dict[str, Any]:
    """
    综合 czsc==1.0.2 中枢/雏形/买卖点、未确认延伸笔、MA5 乖离率与 AI T+1 计划，
    生成结构化的「缠论买卖与减仓操作参考」卡片数据。
    """
    clean = to_czsc_kline_df(daily_df)
    if clean.empty or czsc_result is None or not czsc_result.daily.ok:
        return {}

    kl = key_levels or compute_key_price_levels(
        clean,
        czsc_result=czsc_result,
        ai_decision=ai_decision,
        hard_stop_loss_pct=hard_stop_loss_pct,
    )
    close = float(kl.get("latest_close") or clean["close"].iloc[-1])
    ma5 = float(kl.get("ma5") or close)
    bias5 = round((close - ma5) / max(ma5, 1e-6) * 100.0, 2) if ma5 > 0 else 0.0

    sup = float(kl.get("support") or round(close * 0.96, 2))
    sup_lbl = str(kl.get("support_label") or "支撑位")
    res = float(kl.get("resistance") or round(close * 1.08, 2))
    res_lbl = str(kl.get("resistance_label") or "压力位")
    sl = float(kl.get("stop_loss") or round(close * 0.95, 2))
    sl_lbl = str(kl.get("stop_loss_label") or "-5%纪律")

    rep = czsc_result.daily
    eff_zss = rep.chart_zss or rep.zss
    last_zs = eff_zss[-1] if eff_zss else None
    pbi = rep.pending_bi
    bs_points = rep.bs_points or []
    latest_bs = bs_points[-1] if bs_points else None
    last_bi = rep.bis[-1] if rep.bis else None

    chase_warn = bias5 > 10.0
    chase_note = f"（当前 MA5 乖离 +{bias5:.1f}%，严禁次日高开 >+2% 追高）" if chase_warn else ""

    # 1. 缠论阶段定性与自动买/减仓节奏
    if last_zs and close > float(last_zs["zg"]):
        zg, zd = float(last_zs["zg"]), float(last_zs["zd"])
        if latest_bs and latest_bs["code"] == "1S" and last_bi and last_bi["end_date"] == latest_bs["date"]:
            phase = "中枢上方顶背驰警戒段"
            action_bias = "逢高分批兑现 · 防回抽中枢"
            buy_plan = f"高位顶背驰段不做追买；仅当回踩中枢上沿 ZG({zg:.2f}) 附近缩量止跌构造三买时再观察低吸。"
            reduce_plan = f"现价({close:.2f})上方冲高至 {res:.2f}({res_lbl}) 一带分批兑现，防止背驰回落。"
        else:
            phase = "突破中枢上方运行段（多头占优）"
            action_bias = "勿追高 · 回踩不破ZG盯三买" if chase_warn else "右侧多头占优 · 回踩ZG/支撑跟随"
            buy_plan = f"竞价冷静区 [-1.5%, +2.0%] 放量突破或回踩 {sup:.2f}({sup_lbl}) 不破中枢上沿 ZG({zg:.2f}) 企稳低吸{chase_note}。"
            reduce_plan = f"上推至第一压力 {res:.2f}({res_lbl}) 遇放量滞涨或浮盈 ≥15% 后按 Hybrid 混合两段式（MA10 / 10% 回撤）锁利。"
    elif last_zs and close < float(last_zs["zd"]):
        zg, zd = float(last_zs["zg"]), float(last_zs["zd"])
        recent_1b = latest_bs if (latest_bs and latest_bs["code"] == "1B") else None
        if recent_1b and pbi and pbi["direction"] == "up":
            phase = "中枢下方一买底背驰反弹段"
            action_bias = "勿追高 · 回踩构造「二买」低吸" if (chase_warn or bias5 > 5.0) else "一买反弹跟踪 · 逢ZD反压减仓"
            buy_plan = (
                f"前底 {recent_1b['price']:.2f}({recent_1b['date']}) 已触发「一买(背驰)」并拉起{chase_note}；"
                f"重点等回踩 {sup:.2f}({sup_lbl}) 不破前低构造「二买」时介入。"
            )
            reduce_plan = f"反抽逼近压力 {res:.2f}({res_lbl}) 及上方旧中枢下沿 ZD({zd:.2f}) 强套牢反压区时，逢滞涨优先减仓。"
        else:
            phase = "中枢下方弱势/寻底段"
            action_bias = "谨慎防守 · 逢反抽ZD减仓 / 等背驰"
            buy_plan = f"中枢 ZD({zd:.2f}) 下方仍偏空头格局，不盲目抄底；仅待 {sup:.2f}({sup_lbl}) 附近出现底背驰或放量止跌分型再看。"
            reduce_plan = f"反抽 {res:.2f}({res_lbl}) 与旧中枢下沿 ZD({zd:.2f}) 不过时，按「三卖」纪律逢高减仓/回避。"
    elif last_zs:
        zg, zd = float(last_zs["zg"]), float(last_zs["zd"])
        mid = (zg + zd) / 2.0
        phase = f"中枢区间震荡段（{zd:.2f} ~ {zg:.2f}）"
        action_bias = "中枢上半区 · 逼近ZG防压/突破看量" if close >= mid else "中枢下半区 · 靠近ZD缩量低吸"
        buy_plan = f"中枢箱体应对：回落靠近 {sup:.2f}({sup_lbl}) 或中枢下沿 ZD({zd:.2f}) 企稳低吸{chase_note}。"
        reduce_plan = f"反弹逼近 {res:.2f}({res_lbl}) / 中枢上沿 ZG({zg:.2f}) 若无放量有效突破，逢滞涨高抛减仓。"
    else:
        phase = "无成型中枢 · 趋势/初期震荡段"
        action_bias = "依均线与确认笔高低点控仓"
        buy_plan = f"等待回踩 {sup:.2f}({sup_lbl}) 缩量止跌或冷静区放量突破介入{chase_note}。"
        reduce_plan = f"上冲至 {res:.2f}({res_lbl}) 附近遇放量长上影滞涨时兑现止盈。"

    stop_loss_rule = f"硬止损线 {sl:.2f}({sl_lbl})；2 万元单票满仓严守阶段一 -5% 硬止损与 3 日时间止损，有效跌破无条件离场。"

    # 2. 若已存在 AI 决策与 T+1 计划，将 AI 触发/止盈规则无缝融合进操作参考卡
    source = str(kl.get("source") or "auto")
    source_label = str(kl.get("source_label") or "缠论/2万纪律自动参考")
    if source == "confirmed" and isinstance(ai_decision, dict):
        dash = ai_decision.get("dashboard") or {}
        t1 = dash.get("t1_plan") or {}
        rating = ai_decision.get("final_rating") or dash.get("rating") or ""
        ump_st = ai_decision.get("ump_status") or ""
        if rating:
            action_bias = f"AI评级：{rating}" + (f" (UMP:{ump_st})" if ump_st else "")
        if t1.get("trigger_condition"):
            buy_plan = str(t1["trigger_condition"])
        if t1.get("trailing_stop_rule"):
            reduce_plan = str(t1["trailing_stop_rule"])
        if t1.get("invalid_condition"):
            stop_loss_rule = f"硬止损 {sl:.2f}({sl_lbl}) ｜ 放弃/否定条件：{t1['invalid_condition']}"

    summary = f"{phase} ｜ {action_bias}（参考支撑 {sup:.2f} / 压力 {res:.2f} / 止损 {sl:.2f}）"
    return {
        "source": source,
        "source_label": source_label,
        "phase": phase,
        "action_bias": action_bias,
        "summary": summary,
        "buy_price": round(sup, 2),
        "reduce_price": round(res, 2),
        "stop_loss_price": round(sl, 2),
        "buy_plan": buy_plan,
        "reduce_plan": reduce_plan,
        "stop_loss_rule": stop_loss_rule,
        "bias_ma5_pct": bias5,
        "chase_warning": chase_warn,
    }
