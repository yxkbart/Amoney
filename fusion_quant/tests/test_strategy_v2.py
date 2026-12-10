"""Step 2 离线新策略 V2 核心逻辑专项单元测试（收盘版 Hybrid V2、大盘双确认、去高潮化评分与 Top1 不顺延）。"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.backtest.strategy_v2 import (
    HybridV2Config,
    MarketGateV2Config,
    evaluate_v2_market_gate,
    run_single_v2_window_backtest,
    score_pullback_v2_components,
    score_trend_v2_components,
    simulate_hybrid_v2_exit,
)
from src.config import SmallCapRiskConfig


def _bar(dt: str, o: float, h: float, l: float, c: float, v: float = 1e6) -> Dict[str, Any]:
    return {"dt": dt, "open": o, "high": h, "low": l, "close": c, "volume": v, "amount": c * v}


class TestHybridV2CloseBreakeven:
    """验证收盘版 Hybrid V2 废除盘中 +6% 毛刺保本后的核心退出行为。"""

    def test_filters_intraday_whipsaw_and_promotes_to_phase2(self) -> None:
        """T+1 盘中冲高 +7% 收 +3%，T+2 盘中洗至 +0.2% 收 +6%，T+3 收 +18% 晋级阶段二，绝不被盘中洗飞。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        hcfg = HybridV2Config(close_be_activate_pct=0.08, close_be_floor_pct=0.005, time_stop_days=3)
        prior = [_bar(f"2026-04-{d:02d}", 10.0, 10.1, 9.9, 10.0) for d in range(1, 15)]
        future = [
            _bar("2026-04-15", 10.0, 10.70, 9.95, 10.30),  # T+1 盘中摸+7%，收盘+3%（不激活+8%收盘保本）
            _bar("2026-04-16", 10.25, 10.65, 10.02, 10.60),  # T+2 盘中探+0.2%洗盘，收盘+6%（绝不被旧版+1%洗飞）
            _bar("2026-04-17", 10.70, 11.90, 10.65, 11.80),  # T+3 收+18% -> 晋级阶段二
            _bar("2026-04-18", 11.80, 12.20, 11.70, 12.00),  # 持续持有
        ]
        res = simulate_hybrid_v2_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
            hybrid_cfg=hcfg,
        )
        assert res["status"] == "evaluated"
        assert res["phase2_activated"] is True
        assert res["exit_date"] == "2026-04-18"
        assert res["stock_return_pct"] > 15.0

    def test_close_breakeven_only_exits_on_close_below_floor(self) -> None:
        """T+1 收 +9% 激活收盘保本；T+2 盘中破 +0.5% 但收盘 +2% 继续持有；T+3 收 +0.2% 按收盘离场。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        hcfg = HybridV2Config(close_be_activate_pct=0.08, close_be_floor_pct=0.005, time_stop_days=5)
        prior = [_bar(f"2026-04-{d:02d}", 10.0, 10.1, 9.9, 10.0) for d in range(1, 15)]
        future = [
            _bar("2026-04-15", 10.0, 10.95, 9.95, 10.90),  # T+1 收+9% -> 激活收盘保本
            _bar("2026-04-16", 10.70, 10.75, 9.80, 10.20),  # T+2 盘中低9.80(>-5%硬止损9.50)但收+2% -> 不离场
            _bar("2026-04-17", 10.20, 10.30, 9.90, 10.02),  # T+3 收10.02 <= 10.05 -> 触发收盘保本离场
            _bar("2026-04-18", 9.60, 9.70, 9.40, 9.50),
        ]
        res = simulate_hybrid_v2_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
            hybrid_cfg=hcfg,
        )
        assert res["status"] == "evaluated"
        assert res["close_be_armed"] is True
        assert res["exit_date"] == "2026-04-17"
        assert res["exit_price"] == 10.02
        assert res["exit_reason"] == "hybrid_v2_p1_close_breakeven(+0.5%)"

    def test_hard_stop_and_limit_down_end_mtm_never_drops_loss(self) -> None:
        """买入后连续一字跌停封死至窗口末尾，须按期末跌停价真实盯市结算，绝不静默丢弃。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0015)
        prior = [_bar(f"2026-04-{d:02d}", 10.0, 10.1, 9.9, 10.0) for d in range(1, 15)]
        future = [
            _bar("2026-04-15", 10.0, 10.2, 9.9, 10.0),   # T+1 正常买入
            _bar("2026-04-16", 9.00, 9.00, 9.00, 9.00),  # T+2 一字跌停
            _bar("2026-04-17", 8.10, 8.10, 8.10, 8.10),  # T+3 续一字跌停至期末
        ]
        res = simulate_hybrid_v2_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
        )
        assert res["status"] == "evaluated"
        assert res["exit_date"] == "2026-04-17"
        assert res["exit_reason"].endswith("_ld_end_mtm")
        assert res["stock_return_pct"] < -18.0


class TestMarketGateAndV2Scorers:
    """验证大盘双确认门控、去高潮化评分及 Top 1 违规不顺延铁律。"""

    def test_market_gate_v2_distinguishes_true_green_from_fake_green_and_yellow(self) -> None:
        """严格双确认仅放行真绿灯+斜率+宽度，精准拦截假绿灯、黄灯与红灯。"""
        dual_cfg = MarketGateV2Config(mode="green_dual", min_above_ma20_count=4, min_slope_up_count=3, min_breadth_above_ma20=0.45)

        ok_true, _ = evaluate_v2_market_gate(
            {"available": True, "color": "green", "above_ma20_count": 5, "slope_up_count": 4},
            {"breadth_above_ma20": 0.55},
            dual_cfg,
        )
        assert ok_true is True

        # 假绿灯（斜率不足）
        ok_no_slope, _ = evaluate_v2_market_gate(
            {"available": True, "color": "green", "above_ma20_count": 4, "slope_up_count": 1},
            {"breadth_above_ma20": 0.55},
            dual_cfg,
        )
        assert ok_no_slope is False

        # 假绿灯（全主板宽度不足）
        ok_no_breadth, _ = evaluate_v2_market_gate(
            {"available": True, "color": "green", "above_ma20_count": 4, "slope_up_count": 4},
            {"breadth_above_ma20": 0.32},
            dual_cfg,
        )
        assert ok_no_breadth is False

        # 黄灯与红灯拦截
        ok_yellow, _ = evaluate_v2_market_gate(
            {"available": True, "color": "yellow", "above_ma20_count": 3, "slope_up_count": 3},
            {"breadth_above_ma20": 0.60},
            dual_cfg,
        )
        assert ok_yellow is False

    def test_v2_scorers_reward_healthy_control_over_overheated_churn(self) -> None:
        """去高潮化评分须显著奖励低换手回踩/蓄势，惩罚高换手派发与极端过热。"""
        healthy_pb = {
            "rps_20": 85.0,
            "rps_60": 82.0,
            "ma20_up": True,
            "limit_up_count_20d": 1,
            "pct_chg_1d": -1.2,
            "bias_ma5_pct": 1.5,
            "dd_from_20h_pct": -3.2,
            "latest_turnover": 0.065,
            "vol_ratio_5d": 0.78,
            "close_strength": 0.65,
            "median_amount_20d": 8e8,
        }
        overheated = {
            "rps_20": 99.5,
            "rps_60": 75.0,
            "ma20_up": True,
            "limit_up_count_20d": 4,
            "pct_chg_1d": 9.9,
            "bias_ma5_pct": 14.0,
            "dd_from_20h_pct": 0.0,
            "latest_turnover": 0.28,
            "vol_ratio_5d": 2.4,
            "close_strength": 0.22,
            "median_amount_20d": 1.2e8,
        }
        t_good, c_good = score_pullback_v2_components(healthy_pb)
        t_bad, c_bad = score_pullback_v2_components(overheated)
        assert t_good > t_bad and c_good > c_bad

        tt_good, tc_good = score_trend_v2_components(healthy_pb)
        tt_bad, tc_bad = score_trend_v2_components(overheated)
        assert tc_good > tc_bad and (tt_good * 0.35 + tc_good * 0.30) > (tt_bad * 0.35 + tc_bad * 0.30)

    def test_window_backtest_never_cascades_to_rank2_when_top1_violates(self) -> None:
        """Top 1 触发乖离/换手违规时须直接空仓，严禁顺延买入 Rank #2 跟风股。"""
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-04-01", periods=6)]
        bar_index = {
            "600001.SH": (dates, [_bar(d, 10.0, 10.2, 9.9, 10.1) for d in dates]),
            "600002.SH": (dates, [_bar(d, 10.0, 10.5, 9.9, 10.4) for d in dates]),
        }
        snaps = {
            dates[0]: {
                "candidates": [
                    {"rank": 1, "symbol": "600001.SH", "name": "高乖离Top1", "latest_close": 10.1, "bias_ma5_pct": 11.5, "latest_turnover": 0.06},
                    {"rank": 2, "symbol": "600002.SH", "name": "跟风Top2", "latest_close": 10.1, "bias_ma5_pct": 1.2, "latest_turnover": 0.05},
                ]
            }
        }
        reg = {d: {"available": True, "color": "green", "above_ma20_count": 5, "slope_up_count": 5} for d in dates}
        ew = {d: {"ew_ret": 0.0, "breadth_above_ma20": 0.65} for d in dates}
        bench_df = pd.DataFrame(
            [{"symbol": "000300.SH", "dt": pd.Timestamp(d), "open": 4000.0, "high": 4010.0, "low": 3990.0, "close": 4000.0, "volume": 1e9, "amount": 1e11} for d in dates]
        )

        res = run_single_v2_window_backtest(
            snapshots=snaps,
            regime_by_date=reg,
            ew_by_date=ew,
            window_dates=dates,
            bar_index=bar_index,
            bench_bars=bench_df,
            risk_cfg=SmallCapRiskConfig(account_capital=20000.0),
            gate_cfg=MarketGateV2Config(mode="green_dual"),
            top1_max_bias_ma5=5.0,
        )
        assert res["executed_trades"] == 0
        assert res["skip_breakdown"]["top1_rule_blocked"] == 1
