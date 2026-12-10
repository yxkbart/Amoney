"""Phase 2 激进主线高弹性因子与初筛过滤单元测试（Stage 1 激进硬筛 / 归一化 CYQ / 强动量四维评分）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.backtest.strategy_v2 import build_v2_feature_panel, score_trend_v2_components
from src.data.adata_client import ADataClient
from src.data.rate_limit import DailyLocalCache
from src.factors.cyq import calc_cyq_distribution
from src.factors.filters import (
    BaseFilterConfig,
    apply_mine_clearance_filter,
    run_base_universe_filter,
)
from src.factors.momentum import (
    compute_cross_section_momentum,
    evaluate_v2_contraction_signals,
    score_trend_v2_control,
)
from src.factors.strategies import evaluate_stock_factors, screen_universe_factors


def _build_series_df(
    symbol: str,
    closes: List[float],
    volumes: List[float] | None = None,
    amounts: List[float] | None = None,
    turnover_rates: List[float] | None = None,
    start_date: str = "2025-10-01",
    opens: List[float] | None = None,
    highs: List[float] | None = None,
    lows: List[float] | None = None,
    amp_half: float = 0.032,
) -> pd.DataFrame:
    n = len(closes)
    dts = pd.bdate_range(start=start_date, periods=n)
    c_arr = np.asarray(closes, dtype=np.float64)
    o_arr = np.asarray(opens, dtype=np.float64) if opens is not None else c_arr * 0.992
    h_arr = np.asarray(highs, dtype=np.float64) if highs is not None else np.maximum(o_arr, c_arr) * (1.0 + amp_half)
    l_arr = np.asarray(lows, dtype=np.float64) if lows is not None else np.minimum(o_arr, c_arr) * (1.0 - amp_half)
    v_arr = np.asarray(volumes, dtype=np.float64) if volumes is not None else np.full(n, 1e7)
    a_arr = np.asarray(amounts, dtype=np.float64) if amounts is not None else v_arr * c_arr
    t_arr = np.asarray(turnover_rates, dtype=np.float64) if turnover_rates is not None else np.full(n, 6.5)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dts,
            "open": o_arr,
            "high": h_arr,
            "low": l_arr,
            "close": c_arr,
            "volume": v_arr,
            "amount": a_arr,
            "turnover_rate": t_arr,
        }
    )


class TestBaseAndMineFilters:
    """测试 Stage 1 激进硬筛（板块/ST/股价/振幅/换手/爆发大阳/流动性/解禁/停牌）与通达信扫雷。"""

    def test_base_universe_filter_rules(self) -> None:
        # 1. 合格主线活跃主板股（股价 80 <= 155、高振幅、高换手、含 +7% 爆发阳线）
        ok_closes = [65.0 + i * 0.16 for i in range(90)]
        ok_closes[-4] = ok_closes[-5] * 1.072
        df_ok = _build_series_df("603175.SH", ok_closes, volumes=[4e6] * 90, turnover_rates=[7.5] * 90)
        # 2. ST 股票
        df_st = _build_series_df("000001.SZ", [12.0 + i * 0.05 for i in range(90)], volumes=[2e7] * 90)
        # 3. 低流动性股票（中位成交额 2000 万 < 1 亿）
        df_low = _build_series_df("000002.SZ", [12.0] * 90, volumes=[1.6e6] * 90, amounts=[2e7] * 90)
        # 4. 近期大额解禁主板股票
        lift_closes = [30.0 + i * 0.1 for i in range(90)]
        lift_closes[-3] = lift_closes[-4] * 1.07
        df_lift = _build_series_df("600487.SH", lift_closes, volumes=[5e6] * 90, turnover_rates=[6.0] * 90)
        # 5. 停牌断档股票
        df_stale = _build_series_df("600036.SH", [30.0] * 70, volumes=[8e6] * 70, start_date="2025-07-01")

        all_df = pd.concat([df_ok, df_st, df_low, df_lift, df_stale], ignore_index=True)
        names = {
            "603175.SH": "超颖电子",
            "000001.SZ": "*ST测试",
            "000002.SZ": "低流动",
            "600487.SH": "大解禁股",
            "600036.SH": "停牌股",
        }
        lifting = pd.DataFrame([{"stock_code": "600487", "lift_date": "2026-03-10", "ratio": 18.5}])

        res = run_base_universe_filter(
            all_df,
            stock_names=names,
            lifting_df=lifting,
            config=BaseFilterConfig(min_listing_bars=60, min_median_amount_20d=1e8, max_lifting_ratio_pct=5.0),
        )
        assert res.passed_symbols == ["603175.SH"]
        assert "000001.SZ" in res.rejected and any("ST" in r for r in res.rejected["000001.SZ"])
        assert "000002.SZ" in res.rejected and any("流动性" in r for r in res.rejected["000002.SZ"])
        assert "600487.SH" in res.rejected and any("解禁" in r for r in res.rejected["600487.SH"])
        assert "600036.SH" in res.rejected and any("停牌" in r for r in res.rejected["600036.SH"])

    def test_mine_clearance_score_threshold_and_failure_fallback(self, tmp_path: Path) -> None:
        def fake_mine(stock_code: str = "603175") -> pd.DataFrame:
            if stock_code == "603175":
                return pd.DataFrame([{"stock_code": "603175", "score": 90, "f_type": "市场类风险", "s_type": "高管空缺", "t_type": "", "reason": "历史信息"}])
            if stock_code == "000002":
                return pd.DataFrame([{"stock_code": "000002", "score": 65, "f_type": "财务类风险", "s_type": "财报亏损", "t_type": "", "reason": "亏损"}])
            raise RuntimeError("模拟通达信接口超时")

        fake_adata = SimpleNamespace(sentiment=SimpleNamespace(mine=SimpleNamespace(mine_clearance_tdx=fake_mine)))
        client = ADataClient(cache=DailyLocalCache(tmp_path / "cache"), min_interval_sec=0.0, adata_module=fake_adata)

        passed, rejected, summaries = apply_mine_clearance_filter(
            ["603175.SH", "000002.SZ", "600036.SH"],
            adata_client=client,
            min_safe_score=70.0,
            cache_date="2026-11-28",
        )
        assert "603175.SH" in passed
        assert "000002.SZ" in rejected
        assert "600036.SH" in passed
        assert summaries["600036.SH"]["status"] == "unavailable"


class TestCYQDistribution:
    """测试波动率归一化 CYQ 突破锁仓评分（杜绝低波横盘股刷分）。"""

    def test_uptrend_high_profit_vs_downtrend_low_profit(self) -> None:
        n = 210
        up_c = np.linspace(10.0, 26.0, n)
        up_res = calc_cyq_distribution(
            highs=up_c * 1.032,
            lows=up_c * 0.968,
            closes=up_c,
            turnover_rates=np.full(n, 6.0),
        )
        assert up_res.profit_ratio_pct >= 90.0
        assert up_res.avg_cost < float(up_c[-1])
        assert not up_res.used_volume_fallback
        assert up_res.cyq_score >= 60.0

        down_c = np.linspace(26.0, 10.0, n)
        down_res = calc_cyq_distribution(
            highs=down_c * 1.03,
            lows=down_c * 0.97,
            closes=down_c,
            turnover_rates=np.full(n, 4.0),
        )
        assert down_res.profit_ratio_pct <= 15.0
        assert down_res.avg_cost > float(down_c[-1])
        assert down_res.cyq_score < up_res.cyq_score

    def test_low_vol_flat_stock_capped_and_volume_fallback(self) -> None:
        """低波动横盘死水股即使静态集中度极小，归一化 CYQ 得分也必须被封顶（<= 45）。"""
        n = 150
        flat_c = 15.0 + np.sin(np.linspace(0, 12, n)) * 0.15
        res = calc_cyq_distribution(
            highs=flat_c + 0.10,
            lows=flat_c - 0.10,
            closes=flat_c,
            turnover_rates=np.zeros(n),
            volumes=np.full(n, 5e6),
        )
        assert res.used_volume_fallback is True
        assert res.concentration_90_pct < 6.0
        assert res.atr20_pct < 0.025
        assert res.cyq_score <= 45.0


class TestAggressiveMomentumStrategies:
    """测试激进强动量爆发因子评分、主线概念共振与全市场横截面排序。"""

    def test_strong_breakout_with_hot_concept_scores_high(self) -> None:
        closes = [15.0 + i * 0.12 for i in range(85)]
        closes[-3] = closes[-4] * 1.099  # 涨停爆发基因
        closes[-2] = closes[-3] * 1.055
        closes[-1] = closes[-2] * 1.065  # 创 20/60 日新高
        vols = [1e7] * 80 + [1.8e7, 2.0e7, 2.4e7, 2.2e7, 2.6e7]
        df = _build_series_df("603175.SH", closes, volumes=vols, turnover_rates=[8.5] * 85)

        res = evaluate_stock_factors(
            symbol="603175.SH",
            dts=df["dt"].to_numpy(),
            opens=df["open"].to_numpy(),
            highs=df["high"].to_numpy(),
            lows=df["low"].to_numpy(),
            closes=df["close"].to_numpy(),
            volumes=df["volume"].to_numpy(),
            amounts=df["amount"].to_numpy(),
            turnover_rates=df["turnover_rate"].to_numpy(),
            hot_concepts=["存储芯片"],
            main_net_inflow_3d=2.5e7,
        )
        assert res.main_concept == "存储芯片"
        assert res.limit_up_count_20d >= 1
        assert res.hit_high_20d is True
        assert res.hit_high_60d is True
        # 单股样本自身横截面 RPS=50 分位，叠加涨停与 60 日新高基因得分显著高于中性
        assert res.momentum_gene_score >= 45.0
        assert res.flow_resonance_score >= 70.0
        assert res.stage2_score >= 60.0
        assert res.position_plan is not None and res.position_plan.shares >= 100

    def test_screen_universe_factors_ranking(self) -> None:
        strong_c = [15.0 + i * 0.18 for i in range(80)]
        strong_c[-2] = strong_c[-3] * 1.099
        strong_c[-1] = strong_c[-2] * 1.05
        strong = _build_series_df("603175.SH", strong_c, volumes=[1e7] * 75 + [2.5e7] * 5, turnover_rates=[8.0] * 80)

        weak_c = [25.0 - i * 0.10 for i in range(80)]
        weak = _build_series_df("000001.SZ", weak_c, volumes=[1e7] * 80, turnover_rates=[3.5] * 80)
        batch = pd.concat([weak, strong], ignore_index=True)

        ranked = screen_universe_factors(
            batch,
            top_n=10,
            hot_concept_map={"603175.SH": ["存储芯片"]},
        )
        assert len(ranked) == 2
        assert ranked[0].symbol == "603175.SH"
        assert ranked[0].stage2_score > ranked[1].stage2_score


class TestWyckoffShrinkPullbackAndATRContraction:
    """验证威科夫缩量回踩蓄势（LPS）与 ATR 极值收缩识别、双收敛封顶及零未来函数约束。"""

    def test_shrink_pullback_lps_rewards_quiet_pullback_and_penalizes_dump(self) -> None:
        base_kwargs = dict(
            latest_turnover=0.055,
            dd_from_20h_pct=-3.2,
            bias_ma5_pct=1.8,
            pct_chg_1d=-1.1,
            median_amount_20d=8e8,
        )
        # 基准：正常平量回踩
        s_flat = score_trend_v2_control(vol_ratio_5d=1.05, close_strength=0.65, **base_kwargs)
        # 威科夫缩量回踩企稳（0.35<=vol_r5<=0.75 且 cs>=0.50 -> +6分）
        s_shrink = score_trend_v2_control(vol_ratio_5d=0.65, close_strength=0.65, **base_kwargs)
        assert s_shrink == pytest.approx(s_flat + 6.0, abs=0.01)

        # 放量长上影砸盘惩罚
        s_dump = score_trend_v2_control(
            latest_turnover=0.055,
            dd_from_20h_pct=-3.2,
            bias_ma5_pct=1.8,
            pct_chg_1d=-2.8,
            median_amount_20d=8e8,
            vol_ratio_5d=1.75,
            close_strength=0.22,
        )
        assert s_dump < s_flat - 10.0

        # 验证双收敛加分严格封顶 +8.0 分
        sig = evaluate_v2_contraction_signals(
            dd_from_20h_pct=-2.5,
            pct_chg_1d=-0.5,
            latest_turnover=0.05,
            vol_ratio_5d=0.60,
            close_strength=0.70,
            atr20_pct=0.045,
            atr_ratio_5_20=0.60,
            atr5_pct_rank_60d=12.0,
            above_ma20=True,
        )
        assert sig["is_shrink_pullback"] is True
        assert sig["is_atr_contraction"] is True
        assert sig["lps_bonus"] == 6.0
        assert sig["atr_bonus"] == 4.0
        assert sig["contraction_bonus"] == 8.0

    def test_atr_contraction_distinguishes_coiling_leader_from_dead_bluechip(self) -> None:
        n = 80
        # 标 A：高弹性主升股，前 74 天保持约 6.5% 振幅，最后 6 天高位强势收敛且缩量轻微回踩
        closes_a = [20.0 * (1.006 ** i) for i in range(74)]
        peak_c = closes_a[-1] * 1.02
        tail_c = [peak_c * 0.992, peak_c * 0.986, peak_c * 0.982, peak_c * 0.978, peak_c * 0.975, peak_c * 0.973]
        closes_a.extend(tail_c)
        opens_a = [c * 0.994 for c in closes_a[:74]] + [c * 0.999 for c in tail_c]
        highs_a = [c * 1.033 for c in closes_a[:74]] + [c * 1.006 for c in tail_c]
        lows_a = [c * 0.967 for c in closes_a[:74]] + [c * 0.994 for c in tail_c]
        vols_a = [1.8e7] * 74 + [1.2e7, 1.1e7, 1.05e7, 1.0e7, 0.95e7, 0.72e7]
        turns_a = [7.5] * 74 + [5.2, 4.9, 4.7, 4.5, 4.3, 4.1]
        df_a = _build_series_df(
            "600888.SH",
            closes_a,
            volumes=vols_a,
            turnover_rates=turns_a,
            opens=opens_a,
            highs=highs_a,
            lows=lows_a,
        )

        # 标 B：常年低波织布机蓝筹（日振幅 <1%，不具备活跃股性）
        closes_b = [30.0 + np.sin(i * 0.15) * 0.12 for i in range(n)]
        df_b = _build_series_df(
            "601318.SH",
            closes_b,
            volumes=[1.5e7] * n,
            turnover_rates=[0.8] * n,
            opens=[c * 0.999 for c in closes_b],
            highs=[c * 1.004 for c in closes_b],
            lows=[c * 0.996 for c in closes_b],
        )
        batch = pd.concat([df_a, df_b], ignore_index=True)
        as_of = pd.Timestamp(batch["dt"].max()).strftime("%Y-%m-%d")
        mom = compute_cross_section_momentum(batch, as_of_date=as_of, scoring_mode="v2_trend")

        row_a = mom.loc["600888.SH"]
        assert float(row_a["atr20_pct"]) >= 0.028
        assert float(row_a["atr_ratio_5_20"]) <= 0.75
        assert float(row_a["atr5_pct_rank_60d"]) <= 25.0
        assert bool(row_a["is_atr_contraction"]) is True
        assert bool(row_a["is_shrink_pullback"]) is True

        # 死水低波蓝筹严禁被误判为 ATR 收缩突破股
        row_b = mom.loc["601318.SH"]
        assert float(row_b["atr20_pct"]) < 0.028
        assert bool(row_b["is_atr_contraction"]) is False

        fac_a = evaluate_stock_factors(
            symbol="600888.SH",
            dts=df_a["dt"].to_numpy(),
            opens=df_a["open"].to_numpy(),
            highs=df_a["high"].to_numpy(),
            lows=df_a["low"].to_numpy(),
            closes=df_a["close"].to_numpy(),
            volumes=df_a["volume"].to_numpy(),
            amounts=df_a["amount"].to_numpy(),
            turnover_rates=df_a["turnover_rate"].to_numpy(),
            scoring_mode="v2_trend",
        )
        assert fac_a.is_shrink_pullback is True
        assert fac_a.is_atr_contraction is True
        assert "缩量回踩蓄势" in fac_a.hit_tags
        assert any(t.startswith("ATR收缩(") for t in fac_a.hit_tags)
        fac_dict = fac_a.to_dict()
        assert fac_dict["atr_ratio_5_20"] == pytest.approx(float(row_a["atr_ratio_5_20"]), abs=1e-4)

        # 验证 refresh_money_flow 后仍保持缩量与收缩标志及加分一致
        before_flow = fac_a.flow_resonance_score
        fac_a.refresh_money_flow(0.0)
        assert fac_a.flow_resonance_score == pytest.approx(before_flow, abs=0.01)

    def test_zero_future_leak_and_strategy_v2_panel_alignment(self) -> None:
        """截断至第 80 天时，篡改第 81~90 天 K 线不得影响第 80 天的 ATR 收缩与回踩特征；且面板与在线口径对齐。"""
        n_total = 90
        closes = [18.0 * (1.005 ** i) for i in range(74)]
        peak_c = closes[-1] * 1.02
        closes.extend([peak_c * 0.992, peak_c * 0.988, peak_c * 0.985, peak_c * 0.982, peak_c * 0.979, peak_c * 0.977])
        tail_future = [closes[-1] * (1.03 if k % 2 == 0 else 0.94) for k in range(10)]
        closes_full = closes + tail_future
        opens = [c * 0.994 for c in closes_full]
        highs = [c * 1.032 for c in closes[:74]] + [c * 1.005 for c in closes[74:80]] + [c * 1.08 for c in tail_future]
        lows = [c * 0.968 for c in closes[:74]] + [c * 0.995 for c in closes[74:80]] + [c * 0.92 for c in tail_future]
        vols = [1.5e7] * 74 + [1.0e7, 0.95e7, 0.9e7, 0.88e7, 0.85e7, 0.65e7] + [6e7] * 10
        turns = [6.5] * 74 + [5.0, 4.8, 4.6, 4.4, 4.2, 3.8] + [28.0] * 10

        df_full = _build_series_df(
            "600777.SH",
            closes_full,
            volumes=vols,
            turnover_rates=turns,
            opens=opens,
            highs=highs,
            lows=lows,
        )
        as_of_80 = pd.Timestamp(df_full["dt"].iloc[79]).strftime("%Y-%m-%d")
        df_cut = df_full.iloc[:80].copy()

        m_cut = compute_cross_section_momentum(df_cut, as_of_date=as_of_80, scoring_mode="v2_trend").loc["600777.SH"]
        m_full = compute_cross_section_momentum(df_full, as_of_date=as_of_80, scoring_mode="v2_trend").loc["600777.SH"]
        for key in ("atr20_pct", "atr5_pct", "atr_ratio_5_20", "atr5_pct_rank_60d", "is_shrink_pullback", "is_atr_contraction"):
            assert m_cut[key] == m_full[key]

        panel = build_v2_feature_panel(df_full, float_shares_map={}, stock_names={"600777.SH": "收敛样本"})
        row_panel = panel.loc[panel["dt_str"] == as_of_80].iloc[0]
        _, c_panel = score_trend_v2_components(row_panel)
        assert float(row_panel["atr_ratio_5_20"]) <= 0.75
        assert float(row_panel["atr5_pct_rank_60d"]) <= 25.0
        assert c_panel > 65.0
