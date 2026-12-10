"""大盘五大宽基 MA20 水位体制评估与防未来函数安全加载模块。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.backtest.benchmark import BenchmarkStore

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

# 五大主要宽基指数定义（大盘体制门控统一口径）
BROAD_INDEX_BENCHMARKS: List[Tuple[str, str]] = [
    ("000300.SH", "沪深300"),
    ("000001.SH", "上证指数"),
    ("399001.SZ", "深证成指"),
    ("399006.SZ", "创业板指"),
    ("000905.SH", "中证500"),
]

# 计算真实 MA20 所需的最少有效交易日 K 线根数（杜绝 1~19 根伪均线误判绿/红灯）
MIN_MA20_BARS: int = 20


def _now_sh_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def evaluate_market_regime_from_bars(
    bars_map: Dict[str, pd.DataFrame],
    provider_map: Dict[str, str] | None = None,
    as_of_date: str | None = None,
    errors: Sequence[str] | None = None,
    elapsed_sec: float = 0.0,
    min_bars_for_ma20: int = MIN_MA20_BARS,
) -> Dict[str, Any]:
    """
    基于五大宽基指数日线（严格截断 dt <= as_of_date，零未来函数）计算大盘 MA20 站上家数，
    输出绿 / 黄 / 红三档体制与「大盘体制联动 + 混合两段式（Hybrid）」风控建议。

    防呆硬校验：单只宽基有效日 K 线不足 min_bars_for_ma20（默认 20 根）时，
    标记为 status='insufficient_bars'，严禁以伪均线（如 MA1==close）计入 valid_indices 与 MA20 判定。
    """
    prov_map = provider_map or {}
    cutoff = (as_of_date or "").strip() or None
    cutoff_ts = pd.Timestamp(cutoff) if cutoff else None
    req_bars = max(1, int(min_bars_for_ma20))

    indices_out: List[Dict[str, Any]] = []
    above_ma20_count = 0
    slope_up_count = 0
    valid_count = 0
    insufficient_count = 0
    latest_trade_dates: List[str] = []

    for sym, cname in BROAD_INDEX_BENCHMARKS:
        df = bars_map.get(sym)
        if df is None or df.empty:
            indices_out.append(
                {
                    "symbol": sym,
                    "name": cname,
                    "status": "unavailable",
                    "provider": "none",
                    "above_ma20": None,
                    "bars_count": 0,
                }
            )
            continue

        ordered = df.copy()
        ordered["dt"] = pd.to_datetime(ordered["dt"], errors="coerce")
        ordered["close"] = pd.to_numeric(ordered["close"], errors="coerce")
        ordered = ordered.dropna(subset=["dt", "close"]).sort_values("dt").reset_index(drop=True)
        if cutoff_ts is not None:
            ordered = ordered.loc[ordered["dt"] <= cutoff_ts].reset_index(drop=True)

        closes = ordered["close"].reset_index(drop=True)
        if closes.empty:
            indices_out.append(
                {
                    "symbol": sym,
                    "name": cname,
                    "status": "unavailable",
                    "provider": prov_map.get(sym, "none"),
                    "above_ma20": None,
                    "bars_count": 0,
                }
            )
            continue

        last_dt = pd.Timestamp(ordered["dt"].iloc[-1]).strftime("%Y-%m-%d")
        last_close = float(closes.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
        pct_chg = round((last_close - prev_close) / prev_close * 100.0, 2) if prev_close > 0 else 0.0

        if len(closes) < req_bars:
            insufficient_count += 1
            indices_out.append(
                {
                    "symbol": sym,
                    "name": cname,
                    "status": "insufficient_bars",
                    "latest_date": last_dt,
                    "close": round(last_close, 2),
                    "pct_chg_1d": pct_chg,
                    "ma20": None,
                    "above_ma20": None,
                    "ma20_slope_up": None,
                    "bars_count": int(len(closes)),
                    "required_bars": req_bars,
                    "provider": prov_map.get(sym, "unknown"),
                }
            )
            continue

        valid_count += 1
        latest_trade_dates.append(last_dt)

        ma5 = float(closes.tail(5).mean())
        ma20 = float(closes.tail(20).mean())
        ma60 = float(closes.tail(60).mean())
        above_ma20 = last_close >= ma20
        bias_ma20_pct = round((last_close - ma20) / ma20 * 100.0, 2) if ma20 > 0 else 0.0

        ma20_slope_up: Optional[bool] = None
        if len(closes) >= 25:
            ma20_prev5 = float(closes.iloc[-25:-5].mean())
            ma20_slope_up = ma20 >= ma20_prev5

        if above_ma20:
            above_ma20_count += 1
        if ma20_slope_up is True:
            slope_up_count += 1

        indices_out.append(
            {
                "symbol": sym,
                "name": cname,
                "status": "ok",
                "latest_date": last_dt,
                "close": round(last_close, 2),
                "pct_chg_1d": pct_chg,
                "ma5": round(ma5, 2),
                "ma20": round(ma20, 2),
                "ma60": round(ma60, 2),
                "bias_ma20_pct": bias_ma20_pct,
                "above_ma20": above_ma20,
                "ma20_slope_up": ma20_slope_up,
                "bars_count": int(len(closes)),
                "provider": prov_map.get(sym, "unknown"),
            }
        )

    # 判定大盘体制门控三档状态（严格契合样本外防过拟合验证后的大盘门控 + 混合两段式纪律）
    ratio = (above_ma20_count / valid_count) if valid_count > 0 else 0.0
    if valid_count == 0:
        regime_level = "unknown"
        regime_color = "yellow"
        if insufficient_count > 0:
            regime_label = "宽基K线不足"
            position_cap = "0% 空仓待确认"
            advice = (
                f"宽基有效日线不足 {req_bars} 根（无法计算真实 MA20），已阻断伪均线误判；"
                "请先补齐宽基历史日线数据或稍后重试。"
            )
        else:
            regime_label = "宽基数据暂缺"
            position_cap = "0% 空仓待确认"
            advice = "未获取到有效宽基指数日线，请检查网络/Fuyao Key 或稍后重试。"
    elif above_ma20_count >= 4 or ratio >= 0.75:
        regime_level = "strong"
        regime_color = "green"
        regime_label = "主线强攻期"
        position_cap = "100% 单票满仓出击（V2趋势低换手 · 固定T+3/-5%硬止损）"
        advice = (
            "五大宽基绝大多数站上 MA20（绿灯），按 Step 2 184日验正最优纪律执行："
            "聚焦 V2 趋势低换手 Top 1（换手≤14%、乖离≤8%、非当日涨停，违规不顺延），"
            "次日冷静区 [-1.5%, +2.0%] 介入并严守固定 T+3 收盘兑现 + 盘中 -5% 硬止损（次轨参考收盘版 Hybrid V2）。"
        )
    elif above_ma20_count >= 2 or ratio >= 0.40:
        regime_level = "neutral"
        regime_color = "yellow"
        regime_label = "结构轮动期"
        position_cap = "谨慎单票满仓 · 仅低换手/分时承接（禁追高）"
        advice = (
            "宽基强弱分化（黄灯震荡），UMP 自动收紧追高型计划为冷静区/分时承接低吸；"
            "仅出手 V2 趋势低换手健康标的，严守固定 T+3 收盘落袋与 -5% 硬止损，Top 1 违规直接空仓不顺延。"
        )
    else:
        regime_level = "weak"
        regime_color = "red"
        regime_label = "弱势冰点防守期"
        position_cap = "0% 强制空仓观望（红灯 UMP 一票否决）"
        advice = (
            "绝大多数宽基跌破 MA20（红灯熊市防守期），全周期回测证实红灯空仓是回撤 <15% 的生命线；"
            "UMP 自动触发弱市总闸门强制空仓观望，严禁逆势接盘。"
        )

    # 计算有效宽基当日平均涨跌幅，识别「大盘普涨高潮日（>= +1.5%）」防次日一致兑现接盘
    ok_pcts = [float(it["pct_chg_1d"]) for it in indices_out if it.get("status") == "ok" and it.get("pct_chg_1d") is not None]
    avg_pct_chg_1d = round(sum(ok_pcts) / len(ok_pcts), 2) if ok_pcts else 0.0
    is_climax_day = bool(ok_pcts and avg_pct_chg_1d >= 1.5)

    return {
        "status": "ok" if valid_count > 0 else "unavailable",
        "level": regime_level,
        "color": regime_color,
        "label": regime_label,
        "position_cap": position_cap,
        "advice": advice,
        "above_ma20_count": above_ma20_count,
        "ma20_slope_up_count": slope_up_count,
        "total_indices": len(BROAD_INDEX_BENCHMARKS),
        "valid_indices": valid_count,
        "avg_pct_chg_1d": avg_pct_chg_1d,
        "is_climax_day": is_climax_day,
        "as_of_date": max(latest_trade_dates) if latest_trade_dates else cutoff,
        "updated_at": _now_sh_iso(),
        "elapsed_sec": round(float(elapsed_sec), 3),
        "indices": indices_out,
        "errors": list(errors or []),
    }


def compute_market_regime_offline(
    benchmark_store: BenchmarkStore,
    as_of_date: str | None = None,
    min_valid_indices: int = 2,
    min_bars_for_ma20: int = MIN_MA20_BARS,
) -> Optional[Dict[str, Any]]:
    """
    纯离线、零未来函数：从本地 benchmarks/*.parquet 按 dt <= as_of_date 计算大盘 MA20 体制水位。
    - 仅允许有效日线 >= min_bars_for_ma20（默认 20 根）的宽基指数参与真 MA20 判定；
    - 当本地有效宽基数不足 min_valid_indices（如单指数测试环境或冷启动期）时安全降级返回 None，避免误触发红/绿灯。
    """
    cutoff = (as_of_date or "").strip() or None
    start_date: str | None = None
    if cutoff:
        start_date = (datetime.strptime(cutoff, "%Y-%m-%d") - timedelta(days=160)).strftime("%Y-%m-%d")

    bars_map: Dict[str, pd.DataFrame] = {}
    provider_map: Dict[str, str] = {}
    for sym, _ in BROAD_INDEX_BENCHMARKS:
        try:
            df = benchmark_store.load_bars(symbol=sym, start_date=start_date, end_date=cutoff)
        except Exception:
            df = pd.DataFrame()
        if df is not None and not df.empty:
            bars_map[sym] = df
            provider_map[sym] = "local_parquet"

    if len(bars_map) < max(1, int(min_valid_indices)):
        return None

    payload = evaluate_market_regime_from_bars(
        bars_map=bars_map,
        provider_map=provider_map,
        as_of_date=cutoff,
        min_bars_for_ma20=min_bars_for_ma20,
    )
    if payload.get("valid_indices", 0) < max(1, int(min_valid_indices)):
        return None
    return payload


def _cached_regime_passes_min_bars(cached: Dict[str, Any], req_bars: int) -> bool:
    """校验缓存中的大盘水位是否未被不足 req_bars 根 K 线的伪 MA20 条目污染。"""
    indices = cached.get("indices")
    if not isinstance(indices, list) or not indices:
        return True
    ok_items = [it for it in indices if isinstance(it, dict) and it.get("status") == "ok"]
    if not ok_items:
        return True
    for it in ok_items:
        bc = it.get("bars_count")
        if bc is not None:
            try:
                if int(bc) < req_bars:
                    return False
            except (TypeError, ValueError):
                return False
    return True


def load_safe_market_regime(
    data_store_dir: Path,
    as_of_date: str | None = None,
    benchmark_store: BenchmarkStore | None = None,
    min_valid_indices: int = 2,
    min_bars_for_ma20: int = MIN_MA20_BARS,
) -> Optional[Dict[str, Any]]:
    """
    严格防未来函数地加载大盘体制水位：
    1. 读取 data_store/market_regime_latest.json；
    2. 若未指定 as_of_date，只要缓存有效（status='ok' 且满足满 20 日真 MA20 校验）即可直接返回；
    3. 若指定了 as_of_date，仅当缓存日期严格等于 as_of_date 时复用缓存；
       若缓存日期晚于或不同于 as_of_date，绝不泄露未来水位，改为按 dt <= as_of_date 从本地宽基 Parquet 计算。
    """
    target_dt = (as_of_date or "").strip() or None
    req_bars = max(1, int(min_bars_for_ma20))
    cache_path = Path(data_store_dir) / "market_regime_latest.json"
    cached: Dict[str, Any] = {}
    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cached = raw
        except Exception as exc:
            logger.warning("读取大盘水位缓存失败 (%s): %s", cache_path, exc)

    if (
        cached.get("status") == "ok"
        and int(cached.get("valid_indices") or 0) > 0
        and _cached_regime_passes_min_bars(cached, req_bars)
    ):
        cached_dt = str(cached.get("as_of_date") or "").strip()
        if target_dt is None or cached_dt == target_dt:
            return cached

    if benchmark_store is not None:
        return compute_market_regime_offline(
            benchmark_store=benchmark_store,
            as_of_date=target_dt,
            min_valid_indices=min_valid_indices,
            min_bars_for_ma20=req_bars,
        )
    return None


def format_market_regime_summary(market_regime: Dict[str, Any] | None) -> str:
    """将大盘体制水位字典格式化为适合 Prompt 与日报呈现的精炼单行摘要。"""
    if not isinstance(market_regime, dict) or market_regime.get("status") != "ok":
        return "未注入有效大盘水位缓存（请结合盘前五大宽基站上 MA20 情况审慎执行大盘门控）"

    color = str(market_regime.get("color") or "yellow")
    dot = {"green": "🟢绿灯", "yellow": "🟡黄灯", "red": "🔴红灯"}.get(color, "🟡未知")
    label = str(market_regime.get("label") or "未知")
    above = int(market_regime.get("above_ma20_count") or 0)
    valid = int(market_regime.get("valid_indices") or 0)
    pos_cap = str(market_regime.get("position_cap") or "-")
    as_of = str(market_regime.get("as_of_date") or "-")
    climax_tag = " ｜ ⚠️大盘高潮日(严防次日追高)" if market_regime.get("is_climax_day") else ""
    return f"{dot} {label}（五大宽基 {above}/{valid} 站上 MA20 ｜ 仓位门控：{pos_cap}{climax_tag} ｜ 基准日 {as_of}）"
