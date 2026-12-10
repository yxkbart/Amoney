"""长周期零未来函数 Walk-Forward 量化回测引擎单元测试。"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.backtest.benchmark import BenchmarkStore
from src.backtest.walk_forward import (
    CACHE_SCHEMA_VERSION,
    G5_OPEN_GAP_RANGE_PCT,
    _cache_matches_request,
    _evaluate_signal_hybrid,
    _has_activated_hybrid_phase2,
    _is_open_price_exit_reason,
    _normalize_exit_reason_key,
    _resolve_csi300_aligned_start,
    _resolve_dynamic_subwindows,
    annotate_rolling_appear_10d,
    build_daily_mtm_curve,
    compute_equal_weight_market_series,
    evaluate_spec_on_window,
    evaluate_strict_ma20_regime,
    find_incomplete_trading_dates,
    is_g3_risk_filtered_out,
    load_complete_trading_dates,
    run_all_ablation_experiments,
    run_walk_forward_screening,
    screen_single_day_offline,
    select_daily_top1_for_spec,
    split_walk_forward_windows,
)
from src.config import AppSettings, SmallCapRiskConfig
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import BaseFilterConfig


def _make_synthetic_bars(
    symbols: List[str],
    dates: pd.DatetimeIndex,
    seed: int = 42,
) -> pd.DataFrame:
    """构造多只高弹性主板股票的合成日线 DataFrame（含换手率与成交额）。"""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for s_idx, sym in enumerate(symbols):
        px = 12.0 + s_idx * 3.0
        for d_idx, dt in enumerate(dates):
            drift = 0.004 if (s_idx % 2 == 0) else -0.001
            ret = drift + rng.normal(0.0, 0.032)
            if d_idx == len(dates) - 5 and s_idx == 0:
                ret = 0.098  # 注入涨停爆发基因
            o = max(2.0, px * (1.0 + rng.normal(0.0, 0.01)))
            c = max(2.0, px * (1.0 + ret))
            h = max(o, c) * (1.0 + abs(rng.normal(0.025, 0.01)))
            l = min(o, c) * (1.0 - abs(rng.normal(0.020, 0.01)))
            vol = 15_000_000.0 * (1.0 + 0.5 * abs(ret) * 10.0)
            amt = vol * c
            tr = 6.5 + s_idx * 0.8  # 百分比口径（6.5%）
            rows.append(
                {
                    "symbol": sym,
                    "dt": dt,
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(l, 2),
                    "close": round(c, 2),
                    "volume": round(vol, 2),
                    "amount": round(amt, 2),
                    "turnover_rate": round(tr, 2),
                }
            )
            px = c
    return pd.DataFrame(rows)


class TestZeroLookAheadAndWindowSplit:
    """校验零未来函数行情截断与样本窗划分逻辑。"""

    def test_screen_single_day_immune_to_future_tampering(self) -> None:
        """篡改 as_of_date 之后的未来价格与成交量，单日离线选股结果必须 100% 逐位一致。"""
        dates = pd.bdate_range("2026-01-05", periods=85)
        syms = ["000001.SZ", "000002.SZ", "600000.SH", "600004.SH", "002001.SZ"]
        bars_clean = _make_synthetic_bars(syms, dates, seed=7)

        cutoff_dt = dates[70].strftime("%Y-%m-%d")
        bars_tampered = bars_clean.copy()
        future_mask = bars_tampered["dt"] > pd.Timestamp(f"{cutoff_dt} 23:59:59")
        bars_tampered.loc[future_mask, ["open", "high", "low", "close"]] *= 9.9
        bars_tampered.loc[future_mask, ["volume", "amount"]] *= 50.0

        cfg = BaseFilterConfig()
        rcfg = SmallCapRiskConfig()
        names = {s: f"测试股{i}" for i, s in enumerate(syms)}

        res1 = screen_single_day_offline(bars_clean, cutoff_dt, names, {}, cfg, rcfg)
        res2 = screen_single_day_offline(bars_tampered, cutoff_dt, names, {}, cfg, rcfg)

        assert res1["funnel_stats"] == res2["funnel_stats"]
        assert res1["candidates"] == res2["candidates"]

    def test_complete_dates_and_split_windows(self) -> None:
        """残缺首日应被自动剔除，剩余完整交易日按预热 + IS/OOS 精确切分。"""
        dates = pd.bdate_range("2026-01-05", periods=70)
        rows = []
        # 第 0 天仅 1 只股（残缺日）
        rows.append({"symbol": "000001.SZ", "dt": dates[0], "close": 10.0})
        # 后续 69 天每日 10 只股（完整日）
        for d in dates[1:]:
            for i in range(10):
                rows.append({"symbol": f"00000{i}.SZ", "dt": d, "close": 10.0})
        df = pd.DataFrame(rows)

        complete = load_complete_trading_dates(df, min_coverage_ratio=0.70)
        assert len(complete) == 69
        assert complete[0] == dates[1].strftime("%Y-%m-%d")

        win = split_walk_forward_windows(complete, warmup_days=60)
        assert len(win["warmup_dates"]) == 60
        assert len(win["eval_dates"]) == 9
        assert len(win["is_dates"]) == 4
        assert len(win["oos_dates"]) == 5
        assert win["is_dates"][-1] < win["oos_dates"][0]


class TestG3AndG4FilteringRules:
    """校验 G3 高乖离/高换手派发过滤与 G4 近 10 日复选龙头零前视规则。"""

    def test_g3_risk_filter_boundaries(self) -> None:
        """边界校验：MA5 乖离 >12% 拦截；换手 >25% 仅收阴或长上影(cs<0.35)拦截，强势大阳放行。"""
        # 边界正好 12.0% + 25.0% 换手 -> 放行
        bad, _ = is_g3_risk_filtered_out(
            {"bias_ma5_pct": 12.0, "latest_turnover": 0.25, "pct_chg_1d": -2.0, "close_strength": 0.2}
        )
        assert bad is False

        # MA5 乖离 12.01% -> 拦截
        bad, reasons = is_g3_risk_filtered_out(
            {"bias_ma5_pct": 12.01, "latest_turnover": 0.10, "pct_chg_1d": 5.0, "close_strength": 0.9}
        )
        assert bad is True
        assert any("bias_ma5" in r for r in reasons)

        # 高换手 28% 但强势放量实体阳线（pct=+6.5%, cs=0.85）-> 放行，不误杀
        bad, _ = is_g3_risk_filtered_out(
            {"bias_ma5_pct": 8.0, "latest_turnover": 0.28, "pct_chg_1d": 6.5, "close_strength": 0.85}
        )
        assert bad is False

        # 高换手 28% 且收阴 -> 拦截
        bad, _ = is_g3_risk_filtered_out(
            {"bias_ma5_pct": 5.0, "latest_turnover": 0.28, "pct_chg_1d": -0.2, "close_strength": 0.60}
        )
        assert bad is True

        # 高换手 28%（百分数口径 28.0）且长上影（cs=0.34）-> 拦截
        bad, _ = is_g3_risk_filtered_out(
            {"bias_ma5_pct": 5.0, "latest_turnover": 28.0, "pct_chg_1d": 1.2, "close_strength": 0.34}
        )
        assert bad is True

    def test_g4_rolling_10d_strictly_no_lookahead_and_window_expiry(self) -> None:
        """第 1 日上榜的股票在第 11 日应自动滑出近 10 日窗口，且未来日期上榜绝不倒灌至当日。"""
        eval_dates = [f"2026-04-{d:02d}" for d in range(1, 13)]
        snapshots: Dict[str, Dict[str, Any]] = {}
        for i, dt in enumerate(eval_dates):
            # 000001.SZ 仅在第 0 天与第 10 天（间隔 10 天，相距 11 个交易日窗）上榜
            cands = [{"symbol": "000002.SZ", "final_score": 80.0}]
            if i in (0, 10):
                cands.insert(0, {"symbol": "000001.SZ", "final_score": 90.0})
            if i in (1, 5):
                cands.append({"symbol": "000003.SZ", "final_score": 75.0})
            snapshots[dt] = {"as_of_date": dt, "candidates": cands}

        appear = annotate_rolling_appear_10d(snapshots, eval_dates, lookback_days=10)
        assert appear[eval_dates[0]]["000001.SZ"] == 1
        assert appear[eval_dates[1]]["000003.SZ"] == 1  # 第 5 日上榜绝不可前视倒灌至第 1 日
        assert appear[eval_dates[5]]["000003.SZ"] == 2  # [0..5] 含第 1 日和第 5 日，共 2 次
        assert appear[eval_dates[10]]["000001.SZ"] == 1  # [1..10] 不含第 0 日，已滑出窗口！
        assert appear[eval_dates[10]]["000002.SZ"] == 10

    def test_g2_g3_g4_selection_cascade_and_strict_mode(self) -> None:
        """验证红灯空仓、G3 池内滤除后顺位取 Top1 vs 仅拦原 Top1、以及 G4 复选龙头优先级。"""
        eval_dates = ["2026-08-10", "2026-08-11", "2026-08-12"]
        snaps = {
            "2026-08-10": {
                "market_regime": {"available": True, "level": "strong", "color": "green"},
                "candidates": [
                    {"rank": 1, "symbol": "000001.SZ", "name": "高乖离A", "final_score": 90.0, "latest_close": 10.0, "bias_ma5_pct": 15.0, "latest_turnover": 0.1, "pct_chg_1d": 8.0, "close_strength": 0.9},
                    {"rank": 2, "symbol": "000002.SZ", "name": "健康B", "final_score": 85.0, "latest_close": 10.0, "bias_ma5_pct": 5.0, "latest_turnover": 0.1, "pct_chg_1d": 4.0, "close_strength": 0.8},
                ],
            },
            "2026-08-11": {
                "market_regime": {"available": True, "level": "weak", "color": "red"},
                "candidates": [
                    {"rank": 1, "symbol": "000002.SZ", "name": "健康B", "final_score": 88.0, "latest_close": 10.5, "bias_ma5_pct": 6.0, "latest_turnover": 0.1, "pct_chg_1d": 5.0, "close_strength": 0.9},
                ],
            },
            "2026-08-12": {
                "market_regime": {"available": True, "level": "neutral", "color": "yellow"},
                "candidates": [
                    {"rank": 1, "symbol": "000003.SZ", "name": "首登C", "final_score": 92.0, "latest_close": 10.0, "bias_ma5_pct": 4.0, "latest_turnover": 0.1, "pct_chg_1d": 5.0, "close_strength": 0.9},
                    {"rank": 2, "symbol": "000002.SZ", "name": "健康B", "final_score": 84.0, "latest_close": 10.8, "bias_ma5_pct": 5.0, "latest_turnover": 0.1, "pct_chg_1d": 3.0, "close_strength": 0.8},
                ],
            },
        }
        appear = annotate_rolling_appear_10d(snaps, eval_dates, lookback_days=10)

        # G3 默认模式：08-10 过滤高乖离 A 选中健康 B；08-11 红灯空仓；08-12 选中首登 C
        recs_g3, st_g3 = select_daily_top1_for_spec(
            {"use_regime_gate": True, "use_g3_filter": True, "g3_top1_only": False, "use_g4_recurring": False},
            snaps, appear, eval_dates,
        )
        assert [(r["as_of_date"], r["symbol"]) for r in recs_g3] == [("2026-08-10", "000002.SZ"), ("2026-08-12", "000003.SZ")]
        assert st_g3["blocked_regime_red_days"] == 1

        # G3 严格原 Top1 模式：08-10 原 Top1 高乖离 A 被拦即空仓，不顺延 B
        recs_g3s, _ = select_daily_top1_for_spec(
            {"use_regime_gate": True, "use_g3_filter": True, "g3_top1_only": True, "use_g4_recurring": False},
            snaps, appear, eval_dates,
        )
        assert [(r["as_of_date"], r["symbol"]) for r in recs_g3s] == [("2026-08-12", "000003.SZ")]

        # G4 复选龙头：08-10 均为首次上榜空仓；08-11 红灯空仓；08-12 首登 C 仅 1 次被剔除，复选 3 次的 B 胜出
        recs_g4, _ = select_daily_top1_for_spec(
            {"use_regime_gate": True, "use_g3_filter": True, "g3_top1_only": False, "use_g4_recurring": True},
            snaps, appear, eval_dates,
        )
        assert [(r["as_of_date"], r["symbol"]) for r in recs_g4] == [("2026-08-12", "000002.SZ")]


class TestExecutionMatchingAndDailyMTM:
    """校验 T+1 撮合、踏空不顺延、跌停顺延、IS 零 OOS 泄漏与日度盯市净值恒等性。"""

    def _build_base_env(self) -> tuple[List[str], Dict[str, List[Dict[str, Any]]], pd.DataFrame, Dict[str, Dict[str, Any]]]:
        w_dates = [
            "2026-08-10",
            "2026-08-11",
            "2026-08-12",
            "2026-08-13",
            "2026-08-14",
            "2026-08-17",
            "2026-08-18",
        ]
        # 股票 A：08-11 一字涨停（不可买）；股票 B：08-11 正常开盘但 +3% 超冷静区；股票 C：08-13 一字跌停、08-14 开板卖出
        bars_lookup = {
            "000001.SZ": [
                {"dt": "2026-08-10", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-11", "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0},  # 一字涨停
                {"dt": "2026-08-12", "open": 11.1, "high": 11.5, "low": 10.9, "close": 11.2},
                {"dt": "2026-08-13", "open": 11.2, "high": 11.4, "low": 11.0, "close": 11.1},
                {"dt": "2026-08-14", "open": 11.1, "high": 11.3, "low": 11.0, "close": 11.2},
            ],
            "000002.SZ": [
                {"dt": "2026-08-10", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-11", "open": 10.35, "high": 10.6, "low": 10.2, "close": 10.5},  # 高开 +3.5%
                {"dt": "2026-08-12", "open": 10.5, "high": 10.8, "low": 10.4, "close": 10.6},
                {"dt": "2026-08-13", "open": 10.6, "high": 10.9, "low": 10.5, "close": 10.7},
                {"dt": "2026-08-14", "open": 10.7, "high": 11.0, "low": 10.6, "close": 10.8},
            ],
            "000003.SZ": [
                {"dt": "2026-08-10", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-11", "open": 10.05, "high": 10.3, "low": 9.9, "close": 10.2},  # 正常买入日 T+1
                {"dt": "2026-08-12", "open": 10.1, "high": 10.2, "low": 9.7, "close": 10.0},   # 未触发 -5%（止损线约 9.566）
                {"dt": "2026-08-13", "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0},      # T+3 一字跌停(-10%)无法卖出
                {"dt": "2026-08-14", "open": 8.6, "high": 8.9, "low": 8.5, "close": 8.7},      # T+4 开板，顺延按开盘价卖出
                {"dt": "2026-08-17", "open": 8.7, "high": 9.0, "low": 8.6, "close": 8.9},
                {"dt": "2026-08-18", "open": 8.9, "high": 9.1, "low": 8.8, "close": 9.0},
            ],
            "000004.SZ": [
                # 08-11 停牌（缺 08-11 K 线）
                {"dt": "2026-08-10", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-12", "open": 10.1, "high": 10.5, "low": 10.0, "close": 10.4},
                {"dt": "2026-08-13", "open": 10.4, "high": 10.6, "low": 10.2, "close": 10.5},
            ],
        }
        bench_df = pd.DataFrame(
            [
                {"symbol": "000300.SH", "dt": pd.Timestamp(d), "open": 4000.0, "high": 4020.0, "low": 3980.0, "close": 4000.0, "volume": 100.0, "amount": 100.0}
                for d in w_dates
            ]
        )
        ew_by_date = {d: {"ew_ret": 0.0, "ew_nav": 1.0} for d in w_dates}
        return w_dates, bars_lookup, bench_df, ew_by_date

    def test_top1_limit_up_and_suspended_do_not_fallback_to_top2(self) -> None:
        """Top 1 一字涨停、超冷静区或次日停牌时必须空仓跳过，绝不顺延买入 Top 2。"""
        w_dates, bars_lookup, bench_df, ew = self._build_base_env()
        rcfg = SmallCapRiskConfig()

        # 场景 1：08-10 Top1 为一字涨停的 000001.SZ，Top2 为可买的 000002.SZ -> 必须跳过不买 B
        snaps = {
            "2026-08-10": {
                "market_regime": {"available": True, "level": "strong", "color": "green"},
                "candidates": [
                    {"rank": 1, "symbol": "000001.SZ", "name": "涨停A", "final_score": 95.0, "latest_close": 10.0},
                    {"rank": 2, "symbol": "000002.SZ", "name": "正常B", "final_score": 85.0, "latest_close": 10.0},
                ],
            }
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        res = evaluate_spec_on_window(
            {"group_id": "T1", "label": "T1", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None},
            snaps, appear, w_dates, bars_lookup, bench_df, ew, rcfg,
        )
        assert res["executed_trades"] == 0
        assert res["skip_breakdown"]["untradable_limit_up"] == 1

        # 场景 2：Top1 为 000004.SZ（08-11 停牌），必须跳过绝不穿越到 08-12 买
        snaps_susp = {
            "2026-08-10": {
                "market_regime": {"available": True, "level": "strong", "color": "green"},
                "candidates": [
                    {"rank": 1, "symbol": "000004.SZ", "name": "停牌D", "final_score": 95.0, "latest_close": 10.0},
                    {"rank": 2, "symbol": "000002.SZ", "name": "正常B", "final_score": 85.0, "latest_close": 10.0},
                ],
            }
        }
        res_s = evaluate_spec_on_window(
            {"group_id": "T2", "label": "T2", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None},
            snaps_susp, appear, w_dates, bars_lookup, bench_df, ew, rcfg,
        )
        assert res_s["executed_trades"] == 0
        assert res_s["skip_breakdown"]["untradable_suspended"] == 1

        # 场景 3：G5 冷静区 [-1.5%, +2.0%] 下，Top1 000002.SZ 高开 +3.5% 跳过不顺延
        snaps_gap = {
            "2026-08-10": {
                "market_regime": {"available": True, "level": "strong", "color": "green"},
                "candidates": [
                    {"rank": 1, "symbol": "000002.SZ", "name": "高开B", "final_score": 95.0, "latest_close": 10.0},
                    {"rank": 2, "symbol": "000003.SZ", "name": "平开C", "final_score": 85.0, "latest_close": 10.0},
                ],
            }
        }
        res_g = evaluate_spec_on_window(
            {"group_id": "T3", "label": "T3", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": G5_OPEN_GAP_RANGE_PCT},
            snaps_gap, appear, w_dates, bars_lookup, bench_df, ew, rcfg,
        )
        assert res_g["executed_trades"] == 0
        assert res_g["skip_breakdown"]["skipped_open_gap"] == 1

    def test_limit_down_delayed_sell_and_t3_vs_hybrid(self) -> None:
        """T+3 遇一字跌停必须顺延至次日非跌停开盘价扣除 0.15% 滑点卖出。"""
        w_dates, bars_lookup, bench_df, ew = self._build_base_env()
        rcfg = SmallCapRiskConfig()
        snaps = {
            "2026-08-10": {
                "market_regime": {"available": True, "level": "strong", "color": "green"},
                "candidates": [
                    {"rank": 1, "symbol": "000003.SZ", "name": "跌停C", "final_score": 90.0, "latest_close": 10.0},
                ],
            }
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        res = evaluate_spec_on_window(
            {"group_id": "G0", "label": "G0", "track": "fixed_short", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None},
            snaps, appear, w_dates, bars_lookup, bench_df, ew, rcfg,
        )
        assert res["executed_trades"] == 1
        tr = res["trades"][0]
        assert tr["entry_date"] == "2026-08-11"
        assert tr["exit_date"] == "2026-08-14"  # 08-13 一字跌停顺延至 08-14 开盘卖出
        assert "delayed" in tr["exit_reason"]
        assert math.isclose(tr["exit_price"], round(8.6 * (1.0 - 0.0015), 2), abs_tol=0.01)

    def test_daily_mtm_mdd_and_monthly_compounding_identity(self) -> None:
        """日度盯市回撤必须捕捉持仓中浮亏，且月度收益复利连乘应与总收益严格恒等。"""
        w_dates = ["2026-04-28", "2026-04-29", "2026-04-30", "2026-05-04", "2026-05-05"]
        bars_lookup = {
            "000001.SZ": [
                {"dt": "2026-04-28", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
                {"dt": "2026-04-29", "open": 10.0, "high": 10.0, "low": 8.0, "close": 8.5},  # 持仓中暴跌 -15%
                {"dt": "2026-04-30", "open": 8.5, "high": 9.5, "low": 8.5, "close": 9.5},   # 月末反弹至 9.5
                {"dt": "2026-05-04", "open": 9.5, "high": 11.2, "low": 9.5, "close": 11.0}, # 跨月大涨平仓
                {"dt": "2026-05-05", "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0},
            ]
        }
        # 1900 股，买入 19000 元，最终盈利平仓至 21800 元（平仓 MDD = 0%，但日度盯市在 04-29 有大幅浮亏回撤！）
        trades = [
            {
                "symbol": "000001.SZ",
                "entry_date": "2026-04-28",
                "exit_date": "2026-05-04",
                "entry_price": 10.0,
                "exit_price": 11.0,
                "shares": 1900,
                "buy_amount": 19000.0,
                "equity_before": 20000.0,
                "equity_after": 21800.0,
            }
        ]
        curve, summary = build_daily_mtm_curve(trades, w_dates, bars_lookup, initial_capital=20000.0)
        assert len(curve) == len(w_dates)
        assert curve[1]["date"] == "2026-04-29" and curve[1]["holding_symbol"] == "000001.SZ"
        assert math.isclose(curve[-1]["equity"], 21800.0, abs_tol=1e-6)
        assert summary["daily_mtm_mdd_pct"] > 14.0  # 成功捕捉 04-29 持仓浮亏回撤
        assert summary["mdd_trough_date"] == "2026-04-29"
        # 验证 4 月与 5 月盯市收益复利连乘 == 总收益 (+9.00%)
        m_rets = summary["monthly_returns"]
        comp = (1.0 + m_rets["2026-04"] / 100.0) * (1.0 + m_rets["2026-05"] / 100.0) - 1.0
        assert abs(comp * 100.0 - 9.0) < 0.05

    def test_is_independent_window_strictly_blocks_oos_bars(self) -> None:
        """IS 独立分段截断在 window_end 时，篡改 OOS 期间 K 线绝不影响 IS 任何交易与收益。"""
        w_dates_is = ["2026-07-13", "2026-07-14", "2026-07-15", "2026-07-16", "2026-07-17"]
        bars_a = {
            "000001.SZ": [
                {"dt": "2026-07-13", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
                {"dt": "2026-07-14", "open": 10.0, "high": 10.4, "low": 9.9, "close": 10.3},
                {"dt": "2026-07-15", "open": 10.3, "high": 10.7, "low": 10.2, "close": 10.6},
                {"dt": "2026-07-16", "open": 10.6, "high": 11.0, "low": 10.5, "close": 10.8},
                {"dt": "2026-07-17", "open": 10.8, "high": 11.2, "low": 10.7, "close": 11.0},
                {"dt": "2026-07-20", "open": 11.0, "high": 11.5, "low": 10.9, "close": 11.4},  # OOS
            ]
        }
        bars_b = {
            "000001.SZ": bars_a["000001.SZ"][:-1]
            + [{"dt": "2026-07-20", "open": 99.0, "high": 99.0, "low": 99.0, "close": 99.0}]
        }
        snaps = {
            "2026-07-13": {
                "market_regime": {"available": False},
                "candidates": [{"rank": 1, "symbol": "000001.SZ", "name": "A", "final_score": 88.0, "latest_close": 10.0}],
            }
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates_is)
        bench_df = pd.DataFrame(columns=["symbol", "dt", "open", "high", "low", "close", "volume", "amount"])
        ew = {d: {"ew_ret": 0.0} for d in w_dates_is}
        rcfg = SmallCapRiskConfig()
        spec = {"group_id": "G1", "label": "G1", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None}

        r1 = evaluate_spec_on_window(spec, snaps, appear, w_dates_is, bars_a, bench_df, ew, rcfg)
        r2 = evaluate_spec_on_window(spec, snaps, appear, w_dates_is, bars_b, bench_df, ew, rcfg)
        assert r1["final_equity"] == r2["final_equity"]
        assert r1["trades"] == r2["trades"]
        assert r1["trades"][0]["exit_date"] <= "2026-07-17"


class TestAuditRegressionHardening:
    """回归测试：覆盖伪 MA20 污染、期末跌停吞亏损、动态权益传导、乱序输入、非主板过滤与边界健壮性。"""

    def test_strict_ma20_regime_blocks_immature_1bar_fake_green(self, tmp_path: Path) -> None:
        """仅有 1~19 根 K 线的宽基指数绝不可伪判为 MA20 绿/红灯，须满 20 根后才生效。"""
        bstore = BenchmarkStore(tmp_path / "benchmarks")
        dts_long = pd.bdate_range("2026-06-01", periods=50)
        # 沪深 300 持续下跌，在 2026-07-13 严格低于真实 MA20
        df_300 = pd.DataFrame(
            [
                {
                    "symbol": "000300.SH",
                    "dt": d,
                    "open": 5000.0 - i * 10.0,
                    "high": 5010.0 - i * 10.0,
                    "low": 4990.0 - i * 10.0,
                    "close": 5000.0 - i * 10.0,
                    "volume": 1e9,
                    "amount": 1e11,
                }
                for i, d in enumerate(dts_long)
            ]
        )
        bstore.save_bars(df_300, "000300.SH")

        # 其余 4 大宽基从第 30 天才开始落盘，且第 1 天仅有 1 根 K 线（旧口径 MA1==close 会伪判为绿灯 4/5）
        dts_short = dts_long[30:]
        for sym in ("000001.SH", "399001.SZ", "399006.SZ", "000905.SH"):
            df_s = pd.DataFrame(
                [
                    {
                        "symbol": sym,
                        "dt": d,
                        "open": 3000.0 - i * 8.0,
                        "high": 3010.0 - i * 8.0,
                        "low": 2990.0 - i * 8.0,
                        "close": 3000.0 - i * 8.0,
                        "volume": 1e9,
                        "amount": 1e11,
                    }
                    for i, d in enumerate(dts_short)
                ]
            )
            bstore.save_bars(df_s, sym)

        first_short_dt = dts_short[0].strftime("%Y-%m-%d")
        reg_day1 = evaluate_strict_ma20_regime(bstore, as_of_date=first_short_dt, min_valid_indices=2, min_bars_for_ma20=20)
        # 旧口径在仅 1 根 K 线时会误判成 4/5 绿灯
        assert reg_day1["raw_available"] is True
        assert reg_day1["raw_color"] == "green"
        # 严格真 MA20 口径此时仅 1 只宽基满 20 根 (<2)，必须降级为 available=False
        assert reg_day1["available"] is False
        assert reg_day1["level"] is None
        assert reg_day1["ready_ma20_indices"] == 1

        # 第 20 天（dts_short[19]）5 只宽基全部满 20 根且全在 MA20 下方 -> 正确判为红灯
        ready_dt = dts_short[19].strftime("%Y-%m-%d")
        reg_day20 = evaluate_strict_ma20_regime(bstore, as_of_date=ready_dt, min_valid_indices=2, min_bars_for_ma20=20)
        assert reg_day20["available"] is True
        assert reg_day20["full_ma20_ready"] is True
        assert reg_day20["ready_ma20_indices"] == 5
        assert reg_day20["level"] == "weak"
        assert reg_day20["color"] == "red"

    def test_screen_single_day_handles_unsorted_bars(self) -> None:
        """向 screen_single_day_offline 传入按 dt 倒序排列的日线表，结果必须与升序 100% 一致。"""
        dates = pd.bdate_range("2026-01-05", periods=80)
        syms = ["000001.SZ", "000002.SZ", "600000.SH", "600004.SH", "002001.SZ"]
        bars_asc = _make_synthetic_bars(syms, dates, seed=11)
        bars_desc = bars_asc.sort_values(["symbol", "dt"], ascending=[True, False]).reset_index(drop=True)

        cutoff_dt = dates[-1].strftime("%Y-%m-%d")
        cfg = BaseFilterConfig()
        rcfg = SmallCapRiskConfig()
        names = {s: f"测试股{i}" for i, s in enumerate(syms)}

        r_asc = screen_single_day_offline(bars_asc, cutoff_dt, names, {}, cfg, rcfg)
        r_desc = screen_single_day_offline(bars_desc, cutoff_dt, names, {}, cfg, rcfg)
        assert r_asc["funnel_stats"] == r_desc["funnel_stats"]
        assert r_asc["candidates"] == r_desc["candidates"]
        assert len(r_asc["candidates"]) > 0

    def test_dynamic_equity_propagates_roundtrip_breakeven_to_time_stop(self) -> None:
        """账户大幅回撤后，后续交易的 3 日时间止损保本线必须基于当前真实权益重算，而非静态 2 万元。"""
        rcfg = SmallCapRiskConfig()
        w_dates = ["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07", "2026-08-10", "2026-08-11", "2026-08-12"]
        bars_lookup = {
            "000001.SZ": [
                {"dt": "2026-08-03", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
                {"dt": "2026-08-04", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
                {"dt": "2026-08-05", "open": 1.80, "high": 1.85, "low": 1.80, "close": 1.82},  # 大幅跳空亏损至 ~4370 元
                {"dt": "2026-08-06", "open": 1.82, "high": 1.85, "low": 1.80, "close": 1.82},
            ],
            "000002.SZ": [
                {"dt": "2026-08-05", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
                {"dt": "2026-08-06", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.05},   # 400 股 @ 10.02，真实保本线 ~10.0503
                {"dt": "2026-08-07", "open": 10.05, "high": 10.2, "low": 9.9, "close": 10.05},
                {"dt": "2026-08-10", "open": 10.05, "high": 10.1, "low": 9.9, "close": 10.04},  # 低于真实保本线(10.0503)但高于2万保本线(10.0305)
                {"dt": "2026-08-11", "open": 9.10, "high": 9.20, "low": 9.00, "close": 9.10},   # 次日暴跌 -9%
                {"dt": "2026-08-12", "open": 9.10, "high": 9.20, "low": 9.00, "close": 9.10},
            ],
        }
        snaps = {
            "2026-08-03": {"market_regime": {"available": False}, "candidates": [{"rank": 1, "symbol": "000001.SZ", "name": "A", "final_score": 90.0, "latest_close": 10.0}]},
            "2026-08-05": {"market_regime": {"available": False}, "candidates": [{"rank": 1, "symbol": "000002.SZ", "name": "B", "final_score": 90.0, "latest_close": 10.0}]},
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        bench_empty = pd.DataFrame(columns=["symbol", "dt", "open", "high", "low", "close", "volume", "amount"])
        ew_empty = {d: {"ew_ret": 0.0} for d in w_dates}
        spec = {"group_id": "G1", "label": "G1", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None}

        res = evaluate_spec_on_window(spec, snaps, appear, w_dates, bars_lookup, bench_empty, ew_empty, rcfg)
        assert res["executed_trades"] == 2
        t2 = res["trades"][1]
        assert t2["exit_date"] == "2026-08-10"
        assert t2["exit_reason"] == "hybrid_p1_time_stop_3d"

    def test_end_of_window_limit_down_settled_mtm_not_dropped(self) -> None:
        """已 T+1 实盘买入后连续一字跌停封死至窗口末尾，严禁丢弃成 0 亏损，必须按期末跌停价真实计亏。"""
        rcfg = SmallCapRiskConfig()
        w_dates = ["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06"]
        bars_ld = {
            "000001.SZ": [
                {"dt": "2026-08-03", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
                {"dt": "2026-08-04", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},  # T+1 正常买入
                {"dt": "2026-08-05", "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0},    # T+2 一字跌停
                {"dt": "2026-08-06", "open": 8.1, "high": 8.1, "low": 8.1, "close": 8.1},    # T+3 一字跌停至期末
            ]
        }
        snaps = {"2026-08-03": {"market_regime": {"available": False}, "candidates": [{"rank": 1, "symbol": "000001.SZ", "name": "跌停股", "final_score": 90.0, "latest_close": 10.0}]}}
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        bench_empty = pd.DataFrame(columns=["symbol", "dt", "open", "high", "low", "close", "volume", "amount"])
        ew_empty = {d: {"ew_ret": 0.0} for d in w_dates}

        for track in ("fixed_short", "pure_t3", "trend_ride"):
            spec = {"group_id": track, "label": track, "track": track, "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None}
            res = evaluate_spec_on_window(spec, snaps, appear, w_dates, bars_ld, bench_empty, ew_empty, rcfg)
            assert res["executed_trades"] == 1
            assert res["trades"][0]["exit_date"] == "2026-08-06"
            assert "ld_end_mtm" in res["trades"][0]["exit_reason"]
            assert res["total_return_pct"] < -15.0

    def test_equal_weight_series_excludes_chinext_by_default(self) -> None:
        """纯主板等权合成指数默认必须剔除 300/301 创业板标的，避免混入非主板噪声。"""
        dts = pd.bdate_range("2026-06-01", periods=25)
        rows = []
        for i, d in enumerate(dts):
            rows.append({"symbol": "000001.SZ", "dt": d, "close": 10.0})  # 主板恒定 0%
            rows.append({"symbol": "300001.SZ", "dt": d, "close": 10.0 * (1.05 ** i)})  # 创业板暴涨
        df = pd.DataFrame(rows)
        cdates = [d.strftime("%Y-%m-%d") for d in dts]
        ew_main = compute_equal_weight_market_series(df, cdates, mainboard_only=True)
        assert int(ew_main["symbol_count"].max()) == 1
        assert abs(float(ew_main["ew_nav"].iloc[-1]) - 1.0) < 1e-6

    def test_exit_reason_normalization_open_detection_and_g3_malformed_inputs(self) -> None:
        """验证退出原因归类保留后缀、(+5%)开盘退出识别及 G3 对脏数据的容错性。"""
        assert _is_open_price_exit_reason("hybrid_p2_profit_floor_gap_open(+5%)") is True
        assert _is_open_price_exit_reason("hybrid_p2_profit_floor_ld_delayed(+5%)") is True
        assert _is_open_price_exit_reason("hybrid_p1_hard_stop(-5%)") is False

        assert _normalize_exit_reason_key("hybrid_p1_hard_stop(-5%)_gap_open") == "hybrid_p1_hard_stop(-5%)_gap_open"
        assert _normalize_exit_reason_key("hybrid_p2_trail(-10% from 19.30)") == "hybrid_p2_trail(-10%)"
        assert _normalize_exit_reason_key("hybrid_p2_ma10_break(10.10<10.50)") == "hybrid_p2_ma10_break"

        # 非法字符串 / NaN / Inf 不应抛出异常
        bad, reasons = is_g3_risk_filtered_out(
            {"bias_ma5_pct": "bad", "latest_turnover": float("inf"), "pct_chg_1d": "N/A", "close_strength": float("nan")}
        )
        assert bad is False
        assert reasons == []

    def test_cache_fingerprint_rejects_mismatched_warmup_or_version(self) -> None:
        """快照缓存指纹在版本号、预热天数或交易日历变化时必须拒绝误用旧缓存。"""
        cdates = ["2026-01-05", "2026-01-06"]
        good = {"meta": {"cache_schema_version": CACHE_SCHEMA_VERSION, "warmup_days": 60}, "complete_dates": cdates}
        assert _cache_matches_request(good, 60, cdates) is True
        assert _cache_matches_request(good, 50, cdates) is False
        assert _cache_matches_request(good, 60, cdates + ["2026-01-07"]) is False
        assert _cache_matches_request({"meta": {"cache_schema_version": "old", "warmup_days": 60}, "complete_dates": cdates}, 60, cdates) is False

    def test_suspended_skip_and_mid_hold_suspension_market_hold_days(self) -> None:
        """次日停牌必须计入 skipped_untradable_count；持仓中途停牌时 hold_days 必须反映市场真实占用天数。"""
        rcfg = SmallCapRiskConfig()
        w_dates = ["2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13", "2026-08-14", "2026-08-17"]
        bars_lookup = {
            # 000001.SZ 在 08-11 停牌（应计入 skipped_untradable_count）
            "000001.SZ": [
                {"dt": "2026-08-10", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-12", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
            ],
            # 000002.SZ 在 08-12 买入，08-13 停牌 1 天，08-14 与 08-17 复牌并 T+3 收盘退出（共占用 4 个市场交易日）
            "000002.SZ": [
                {"dt": "2026-08-11", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0},
                {"dt": "2026-08-12", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.1},
                {"dt": "2026-08-14", "open": 10.1, "high": 10.3, "low": 10.0, "close": 10.2},
                {"dt": "2026-08-17", "open": 10.2, "high": 10.4, "low": 10.1, "close": 10.3},
            ],
        }
        snaps = {
            "2026-08-10": {"market_regime": {"available": False}, "candidates": [{"rank": 1, "symbol": "000001.SZ", "name": "停牌A", "final_score": 90.0, "latest_close": 10.0}]},
            "2026-08-11": {"market_regime": {"available": False}, "candidates": [{"rank": 1, "symbol": "000002.SZ", "name": "中途停牌B", "final_score": 90.0, "latest_close": 10.0}]},
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        bench_empty = pd.DataFrame(columns=["symbol", "dt", "open", "high", "low", "close", "volume", "amount"])
        ew_empty = {d: {"ew_ret": 0.0} for d in w_dates}
        spec = {"group_id": "G0", "label": "G0", "track": "fixed_short", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None}

        res = evaluate_spec_on_window(spec, snaps, appear, w_dates, bars_lookup, bench_empty, ew_empty, rcfg)
        assert res["skip_breakdown"]["untradable_suspended"] == 1
        assert res["skipped_untradable_count"] == 1
        assert res["executed_trades"] == 1
        tr = res["trades"][0]
        assert tr["entry_date"] == "2026-08-12"
        assert tr["exit_date"] == "2026-08-17"
        assert tr["hold_days"] == 4
        assert tr["stock_bar_hold_days"] == 3

    def test_hybrid_end_of_window_limit_down_phase2_activation_exact(self) -> None:
        """Hybrid 期末连续一字跌停盯市结算时，必须精确判定入场后是否已触及阶段二激活线(+15%)。"""
        rcfg = SmallCapRiskConfig()
        prior = [{"dt": "2026-08-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0}]

        # 场景 A：入场价 10.0 * 1.0015 -> 10.02（阶段二触发线 11.523），T+2 最高 11.52 未触及，随后连续一字跌停封死期末
        fut_not_activated = [
            {"dt": "2026-08-04", "open": 10.0, "high": 10.80, "low": 9.90, "close": 10.70},
            {"dt": "2026-08-05", "open": 10.70, "high": 11.52, "low": 10.60, "close": 11.20},  # < 11.523
            {"dt": "2026-08-06", "open": 10.08, "high": 10.08, "low": 10.08, "close": 10.08},  # 一字跌停触发 +1% 保本止损(10.12)
            {"dt": "2026-08-07", "open": 9.07, "high": 9.07, "low": 9.07, "close": 9.07},  # 封死至期末
        ]
        det_a = _evaluate_signal_hybrid(
            prior_bars=prior,
            future_bars=fut_not_activated,
            t0_close=10.0,
            next_market_date="2026-08-04",
            risk_cfg=rcfg,
        )
        assert det_a["status"] == "evaluated"
        assert det_a["exit_reason"] == "hybrid_ld_end_mtm"
        assert det_a["phase2_activated"] is False

        # 场景 B：T+2 冲高至 11.55 (>= 11.523) 激活阶段二，T+3 起连续一字跌停跌破 +5% 盈利底线并封死至期末
        fut_p2_day2 = [
            {"dt": "2026-08-04", "open": 10.0, "high": 10.80, "low": 9.90, "close": 10.70},
            {"dt": "2026-08-05", "open": 10.70, "high": 11.55, "low": 10.60, "close": 11.40},  # >= 11.523 激活阶段二
            {"dt": "2026-08-06", "open": 10.26, "high": 10.26, "low": 10.26, "close": 10.26},  # 一字跌停跌破 +5% 底线(10.521)
            {"dt": "2026-08-07", "open": 9.23, "high": 9.23, "low": 9.23, "close": 9.23},  # 封死至期末
        ]
        det_b = _evaluate_signal_hybrid(
            prior_bars=prior,
            future_bars=fut_p2_day2,
            t0_close=10.0,
            next_market_date="2026-08-04",
            risk_cfg=rcfg,
        )
        assert det_b["status"] == "evaluated"
        assert det_b["exit_reason"] == "hybrid_ld_end_mtm"
        assert det_b["phase2_activated"] is True

        # 通过整窗评估验证 phase2_activated_count 准确穿透统计
        w_dates = ["2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07"]
        snaps = {
            "2026-08-03": {
                "market_regime": {"available": False},
                "candidates": [{"rank": 1, "symbol": "000001.SZ", "name": "跌停主升", "final_score": 90.0, "latest_close": 10.0}],
            }
        }
        appear = annotate_rolling_appear_10d(snaps, w_dates)
        bench_empty = pd.DataFrame(columns=["symbol", "dt", "open", "high", "low", "close", "volume", "amount"])
        ew_empty = {d: {"ew_ret": 0.0} for d in w_dates}
        spec = {"group_id": "G1", "label": "G1", "track": "trend_ride", "use_regime_gate": False, "use_g3_filter": False, "use_g4_recurring": False, "open_gap_range_pct": None}
        res_win = evaluate_spec_on_window(
            spec, snaps, appear, w_dates, {"000001.SZ": prior + fut_p2_day2}, bench_empty, ew_empty, rcfg
        )
        assert res_win["executed_trades"] == 1
        assert res_win["phase2_activated_count"] == 1
        assert res_win["trades"][0]["phase2_activated"] is True

        # 场景 C：T+1 低开买入当日盘中大涨即触及 +15%，T+2 直接一字跌停封死期末
        # T+1 open=9.50 -> 含 0.15% 滑点 entry=9.51 -> phase2 触发线 10.9365；high=10.95 触发阶段二
        fut_p2_day1 = [
            {"dt": "2026-08-04", "open": 9.50, "high": 10.95, "low": 9.45, "close": 10.80},
            {"dt": "2026-08-05", "open": 9.72, "high": 9.72, "low": 9.72, "close": 9.72},  # 一字跌停跌破 +5% 底线(9.9855)
        ]
        det_c = _evaluate_signal_hybrid(
            prior_bars=prior,
            future_bars=fut_p2_day1,
            t0_close=10.0,
            next_market_date="2026-08-04",
            risk_cfg=rcfg,
        )
        assert det_c["status"] == "evaluated"
        assert det_c["exit_reason"] == "hybrid_ld_end_mtm"
        assert det_c["phase2_activated"] is True

        # 场景 D：_has_activated_hybrid_phase2 精确边界、持仓上限截断与脏数据容错
        assert _has_activated_hybrid_phase2([{"high": 11.5, "close": 11.0}], 10.0, rcfg) is True  # 恰好等于 10.0 * 1.15
        assert _has_activated_hybrid_phase2([{"high": 11.499, "close": 11.499}], 10.0, rcfg) is False
        assert _has_activated_hybrid_phase2([{"high": 11.0, "close": 11.5}], 10.0, rcfg) is True  # close 触及兜底
        assert _has_activated_hybrid_phase2([], 10.0, rcfg) is False
        assert _has_activated_hybrid_phase2([{"high": 20.0, "close": 20.0}], 0.0, rcfg) is False
        assert _has_activated_hybrid_phase2([{"high": 20.0, "close": 20.0}], None, rcfg) is False  # type: ignore[arg-type]
        assert _has_activated_hybrid_phase2([{"high": float("nan"), "close": "bad"}], 10.0, rcfg) is False
        short_hold_cfg = rcfg.model_copy(update={"trend_max_hold_days": 2})
        bars_beyond_hold = [
            {"high": 10.5, "close": 10.4},
            {"high": 10.6, "close": 10.5},
            {"high": 15.0, "close": 15.0},  # 超出 max_hold=2，不计入
        ]
        assert _has_activated_hybrid_phase2(bars_beyond_hold, 10.0, short_hold_cfg) is False
        # 显式传入 max_hold_days=3 时应覆盖配置中的 2，允许第 3 根 K 线激活
        assert _has_activated_hybrid_phase2(bars_beyond_hold, 10.0, short_hold_cfg, max_hold_days=3) is True
        # 非标准低阈值（trend_phase2_activate_pct=0.008）且全脏数据 K 线绝不误判为 True
        low_thresh_cfg = rcfg.model_copy(update={"trend_phase2_activate_pct": 0.008})
        assert _has_activated_hybrid_phase2([{"high": float("nan"), "close": None}], 10.0, low_thresh_cfg) is False
        zero_thresh_cfg = SmallCapRiskConfig.model_construct(trend_phase2_activate_pct=0.0, trend_max_hold_days=5)
        assert _has_activated_hybrid_phase2([{"high": float("nan"), "close": "bad"}], 10.0, zero_thresh_cfg) is False

    def test_incomplete_dates_and_dynamic_markdown_report_no_hardcoding(self) -> None:
        """残缺日检测与 Markdown 报告渲染须完全由元数据动态驱动，换窗/无残缺首日/异构宽基/牛市/部分分组零失真。"""
        # 1. 验证 find_incomplete_trading_dates 在有/无残缺日时的表现
        dates = pd.bdate_range("2024-01-02", periods=5)
        rows_clean = [{"symbol": f"00000{i}.SZ", "dt": d, "close": 10.0} for d in dates for i in range(10)]
        assert find_incomplete_trading_dates(pd.DataFrame(rows_clean), min_coverage_ratio=0.70) == []

        rows_with_inc = [{"symbol": "000001.SZ", "dt": pd.Timestamp("2023-12-29"), "close": 10.0}] + rows_clean
        inc_list = find_incomplete_trading_dates(pd.DataFrame(rows_with_inc), min_coverage_ratio=0.70)
        assert inc_list == [{"date": "2023-12-29", "symbol_count": 1}]

        # 2. 动态加载 scripts/run_walk_forward_backtest.py 的 render_markdown_report 与 print_summary_tables
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_walk_forward_backtest.py"
        mod_spec = importlib.util.spec_from_file_location("wf_report_script", script_path)
        assert mod_spec is not None and mod_spec.loader is not None
        wf_mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(wf_mod)
        render_markdown_report = wf_mod.render_markdown_report
        print_summary_tables = wf_mod.print_summary_tables

        def _fake_window(ret: float, trades_n: int, rng: List[str], days: int, payoff: float | None = 1.25) -> Dict[str, Any]:
            return {
                "window_range": rng,
                "window_days": days,
                "total_return_pct": ret,
                "nav": round(1.0 + ret / 100.0, 4),
                "daily_mtm_mdd_pct": 12.5,
                "closed_mdd_pct": 10.0,
                "calmar_ann_mtm": 0.85,
                "win_rate_pct": 50.0,
                "payoff_ratio": payoff,
                "profit_factor": 1.30,
                "executed_trades": trades_n,
                "phase2_activated_count": 2,
                "phase2_rate_pct": 20.0,
                "exposure_pct": 45.0,
                "total_fees": 120.0,
                "skip_breakdown": {},
                "excess_vs_csi300_pct": 2.1,
                "excess_vs_ew_mainboard_pct": 3.2,
                "exit_reason_counts": {
                    "hybrid_p1_breakeven(+1%)": 1,
                    "hybrid_p1_breakeven(+1%)_gap_open": 1,
                    "hybrid_p1_breakeven(+1%)_ld_delayed": 1,
                },
                "subwindow_excess": {"csi300_aligned_window": {"excess_vs_csi300_pct": 1.5}},
                "monthly_returns": {"2024-04": 1.2, "2024-08": 0.0, "2024-09": 2.3},
            }

        fake_results: Dict[str, Any] = {}
        for gid in ("G0", "G1", "G2", "G3", "G4", "G5"):
            fake_results[gid] = {
                "group_id": gid,
                "label": f"{gid}: 测试策略{gid}",
                "full": _fake_window(5.0, 20, ["2024-04-01", "2024-09-30"], 120),
                "is_independent": _fake_window(2.0, 10, ["2024-04-01", "2024-06-28"], 60),
                "oos_independent": _fake_window(3.0, 10, ["2024-07-01", "2024-09-30"], 60),
                "pure_ma20_independent": _fake_window(4.0, 8, ["2024-07-15", "2024-09-30"], 55),
            }

        fake_report: Dict[str, Any] = {
            "meta": {
                "warmup_days": 50,
                "complete_dates_count": 170,
                "incomplete_dates": [],  # 无残缺首日
                "warmup_range": ["2024-01-10", "2024-03-29"],
                "eval_dates_count": 120,
                "eval_range": ["2024-04-01", "2024-09-30"],
                "is_dates_count": 60,
                "is_range": ["2024-04-01", "2024-06-28"],
                "oos_dates_count": 60,
                "oos_range": ["2024-07-01", "2024-09-30"],
                "total_parquet_symbols": 1234,
                "mainboard_symbols_count": 1234,
                "excluded_non_mainboard_count": 0,
                "strict_ma20_min_bars": 20,
                "strict_ma20_start_date": "2024-07-15",
                "full_5idx_ma20_start_date": "2024-07-15",
                "benchmark_coverage": {
                    "000300.SH": {"name": "沪深300", "rows": 90, "min_date": "2024-05-06", "max_date": "2024-09-30", "ma20_ready_date": "2024-06-03"},
                    "000001.SH": {"name": "上证指数", "rows": 70, "min_date": "2024-06-17", "max_date": "2024-09-30", "ma20_ready_date": "2024-07-15"},
                    "399001.SZ": {"name": "深证成指", "rows": 70, "min_date": "2024-06-17", "max_date": "2024-09-30", "ma20_ready_date": "2024-07-15"},
                    "399006.SZ": {"name": "创业板指", "rows": 70, "min_date": "2024-06-17", "max_date": "2024-09-30", "ma20_ready_date": "2024-07-15"},
                    "000905.SH": {"name": "中证500", "rows": 70, "min_date": "2024-06-17", "max_date": "2024-09-30", "ma20_ready_date": "2024-07-15"},
                },
            },
            "risk_config": {"account_capital": 20000.0, "max_holdings": 1, "slippage_pct": 0.0015, "commission_rate": 0.00025, "min_commission": 5.0, "stamp_duty_rate": 0.0005},
            "regime_stats": {"full": {}, "is": {}, "oos": {}, "pure_ma20": {"red": 20, "yellow": 15, "green": 20}},
            "benchmarks": {
                "ew_mainboard_full_pct": 2.5,
                "ew_mainboard_is_pct": 1.0,
                "ew_mainboard_oos_pct": 1.5,
                "ew_mainboard_pure_ma20_pct": 0.8,
                "ew_monthly": {"2024-04": 1.0, "2024-08": -5.5, "2024-09": 2.0},
                "csi300_oos": {"return_pct": 1.1},
                "csi300_aligned_subwindow": {"first_date": "2024-05-07", "last_date": "2024-09-30", "base_date": "2024-05-06", "base_mode": "prev_close", "return_pct": 1.8},
                "csi300_ma20_pure_subwindow": {"covered": True, "first_date": "2024-07-15", "last_date": "2024-09-30", "base_date": "2024-07-12", "base_mode": "prev_close", "return_pct": 0.9},
                "csi300_monthly": {"2024-04": None, "2024-08": -2.0, "2024-09": 1.5},
            },
            "cross_section_diagnostics": {
                "friction_pct": 0.45,
                "overall": {"n": 500, "mean_t3_pct": 0.5, "mean_t5_pct": 0.8, "win_rate_pct": 52.0},
                "top1_profile": {"t0_limit_up_ratio_pct": 12.0, "median_rps20": 88.5, "mean_limit_up_20d": 1.2, "mean_bias_ma5_pct": -1.35},
            },
            "results": fake_results,
        }

        md_clean = render_markdown_report(fake_report)
        # 绝不可残留原实盘窗口硬编码、裸 None、+- 符号缺陷或与数据矛盾的定性措辞
        for forbidden in (
            "2025-11-28",
            "2026-06-01",
            "2026-06-02",
            "2026-07-13",
            "2026-08-07",
            "2026-12-02",
            "07-13~08-06",
            "2025-11 ~ 2026-07",
            "3,054",
            "184 日",
            "78 日",
            "78 交易日",
            "仅 50 只",
            "10 月主跌浪",
            "+None%",
            "None 次",
            "n=None",
            "+-1.35%",
            "相对 G0 显著退化",
            "全线恶化",
            "居 6 组垫底",
            "熊市仅",
        ):
            assert forbidden not in md_clean, f"报告仍残留硬编码或失真片段: {forbidden}"

        # 必须准确动态渲染新窗口元数据与保本止损含跌停顺延计数（1+1+1=3）
        for expected in (
            "无覆盖率不足的残缺交易日",
            "纯主板 1,234 股等权",
            "全样本 120 日连续复利",
            "本地 `000300.SH` 始于 `2024-05-06`（`2024-06-03` 满 20 日）",
            "其余 4 大宽基始于 `2024-06-17`（`2024-07-15` 满 20 日）",
            "纯净窗 55 日中红灯 20 日、黄灯 15 日、绿灯 20 日",
            "对齐超沪深 300 窗口起自 `2024-05-07`（策略与沪深 300 均以 `2024-05-06` 收盘为同一起点，零跳空错位）",
            "### 2.1 满 20 日真 MA20 纯净样本外窗（`2024-07-15 ~ 2024-09-30`，55 交易日独立 2 万起跑，零数据缺口）",
            "`2024-08`（纯主板等权 -5.50%）主跌月全程 `0.00%` 空仓避险",
            "**-1.35%**",
            "**3/20** 笔（含 1 笔次日低开与 1 笔盘中保本、1 笔跌停顺延）",
        ):
            assert expected in md_clean, f"报告缺少预期动态渲染片段: {expected}"

        # 变体 1：异构宽基 + 部分缺失宽基 + 多日残缺 -> 不得声称 5/5 均满或“就绪于 N/A”，且第五节仍提示补齐
        fake_report_het = {
            **fake_report,
            "meta": {
                **fake_report["meta"],
                "incomplete_dates": [
                    {"date": "2024-01-09", "symbol_count": 12},
                    {"date": "2024-05-01", "symbol_count": 30},
                ],
                "strict_ma20_start_date": "2024-06-15",
                "full_5idx_ma20_start_date": None,
                "benchmark_coverage": {
                    "000300.SH": {"name": "沪深300", "rows": 90, "min_date": "2024-05-06", "max_date": "2024-09-30", "ma20_ready_date": "2024-06-03"},
                    "000001.SH": {"name": "上证指数", "rows": 80, "min_date": "2024-05-20", "max_date": "2024-09-30", "ma20_ready_date": "2024-06-15"},
                    "399001.SZ": {"name": "深证成指", "rows": 70, "min_date": "2024-06-17", "max_date": "2024-09-30", "ma20_ready_date": "2024-07-15"},
                    "399006.SZ": {"name": "创业板指", "rows": 0, "min_date": None, "max_date": None, "ma20_ready_date": None},
                    "000905.SH": {"name": "中证500", "rows": 10, "min_date": "2024-09-10", "max_date": "2024-09-30", "ma20_ready_date": None},
                },
            },
        }
        md_het = render_markdown_report(fake_report_het)
        assert "剔除 2 个覆盖率不足的残缺交易日（`2024-01-09`（12 只）、`2024-05-01`（30 只））后" in md_het
        assert "起点日 3/5 只宽基已满 20 根 K 线" in md_het
        assert "零数据缺口" not in md_het
        assert "就绪于 `N/A`" not in md_het
        assert "尚有 2 只未满或缺失" in md_het
        assert "补齐 `2024-01 ~ 2024-09` 缺失宽基历史 Parquet" in md_het

        # 变体 2：预热期已全就绪（full_ready_start < strict_start）+ 仅传部分主组子集（缺少 G0/G3/G4/G5）零 KeyError
        fake_report_sub = {
            **fake_report,
            "meta": {
                **fake_report["meta"],
                "strict_ma20_start_date": "2024-04-01",
                "full_5idx_ma20_start_date": "2024-02-01",
                "incomplete_dates": [{"date": "2024-01-09", "symbol_count": 12}],
            },
            "results": {
                "G1": {**fake_results["G1"], "pure_ma20_independent": None},
                "G2": {**fake_results["G2"], "pure_ma20_independent": None},
            },
        }
        md_sub = render_markdown_report(fake_report_sub)
        assert "剔除仅 12 只标的的残缺首日 `2024-01-09` 后" in md_sub
        assert "当前样本区间无有效纯净窗" in md_sub
        print_summary_tables(fake_report_sub)

    def test_full_coverage_csi300_aligned_subwindow_and_e2e_fresh_screening(self, tmp_path: Path) -> None:
        """沪深 300 覆盖早于评估窗首日时，对齐窗应精确从 eval_dates[0] 起算不丢失，且非缓存端到端建仓完整落盘 incomplete_dates。"""
        root = tmp_path / "wf_e2e"
        ds = root / "data_store"
        cfg = AppSettings(
            project_root=root,
            data_store_dir=ds,
            portfolio_md_path=root / "portfolio.md",
            trade_log_md_path=root / "trade_log.md",
        )
        cfg.ensure_directories()
        pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
        bstore = BenchmarkStore(cfg.benchmarks_dir)

        dates = pd.bdate_range("2025-01-02", periods=72)
        syms = ["000001.SZ", "000002.SZ", "600000.SH", "600004.SH", "002001.SZ", "600036.SH", "300001.SZ"]
        bars_df = _make_synthetic_bars(syms, dates, seed=19)
        # 人为制造第 0 天仅 1 只股的残缺首日
        bars_df = bars_df.loc[~((bars_df["dt"] == dates[0]) & (bars_df["symbol"] != "000001.SZ"))].reset_index(drop=True)
        pstore.upsert_daily_bars(bars_df)

        # 五大宽基均从第 0 天起全周期覆盖（覆盖整个预热期 + 回测期，并额外多出 2 个未来交易日验证截断）
        extra_dates = pd.bdate_range("2025-01-02", periods=74)
        for bsym in ("000300.SH", "000001.SH", "399001.SZ", "399006.SZ", "000905.SH"):
            bdf = pd.DataFrame(
                [
                    {
                        "symbol": bsym,
                        "dt": d,
                        "open": 4000.0 + i * 2.0,
                        "high": 4020.0 + i * 2.0,
                        "low": 3980.0 + i * 2.0,
                        "close": 4010.0 + i * 2.0,
                        "volume": 1e9,
                        "amount": 1e11,
                    }
                    for i, d in enumerate(extra_dates)
                ]
            )
            bstore.save_bars(bdf, bsym)

        snap_cache = ds / "snap_cache.json"
        payload = run_walk_forward_screening(
            settings=cfg,
            warmup_days=60,
            max_workers=1,
            cache_path=snap_cache,
            force_recompute=True,
        )
        assert payload["meta"]["incomplete_dates"] == [{"date": "2025-01-02", "symbol_count": 1}]
        assert payload["meta"]["excluded_non_mainboard_count"] == 1

        eval_dates = payload["windows"]["eval_dates"]
        bench_300 = bstore.load_bars("000300.SH")
        assert _resolve_csi300_aligned_start(bench_300, window_dates=eval_dates) == eval_dates[0]
        sub_wins = dict(_resolve_dynamic_subwindows(bench_300, payload["meta"]["strict_ma20_start_date"], window_dates=eval_dates))
        assert sub_wins["csi300_aligned_window"] == eval_dates[0]

        report = run_all_ablation_experiments(payload, settings=cfg, include_diagnostics=False)
        al_bmk = report["benchmarks"]["csi300_aligned_subwindow"]
        assert al_bmk["first_date"] == eval_dates[0]
        assert al_bmk["last_date"] == eval_dates[-1]
        assert al_bmk["base_mode"] == "prev_close"
        assert al_bmk["base_date"] == payload["windows"]["warmup_dates"][-1]
        # 策略侧 subwindow_excess["csi300_aligned_window"] 必须完整产出而非丢失为 None
        g0_al = report["results"]["G0"]["full"]["subwindow_excess"].get("csi300_aligned_window")
        assert g0_al is not None
        assert g0_al["range"] == [eval_dates[0], eval_dates[-1]]
        assert g0_al["excess_vs_csi300_pct"] is not None
        # csi300_monthly 严禁包含预热期月份或超出 eval_dates[-1] 的未来月份
        eval_months = {d[:7] for d in eval_dates}
        assert set(report["benchmarks"]["csi300_monthly"].keys()).issubset(eval_months)

        # 验证渲染全覆盖预热期就绪报告时输出 “5/5 完整生效” 且无 “达到有效门槛生效” 语病
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_walk_forward_backtest.py"
        mod_spec = importlib.util.spec_from_file_location("wf_report_script_e2e", script_path)
        assert mod_spec is not None and mod_spec.loader is not None
        wf_mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(wf_mod)
        md_e2e = wf_mod.render_markdown_report(report)
        assert "5/5 完整生效" in md_e2e
        assert "达到有效门槛生效" not in md_e2e
        assert "+None%" not in md_e2e
