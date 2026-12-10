"""2 万元主板小资金主线高弹性单票满仓激进模式全链路回归测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.ai_agent.llm_client import MockLLMClient
from src.ai_agent.news import NewsAggregator
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.ai_agent.prompts import PROMPT_VERSION, compute_prompt_template_hash
from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    T1ExecutionPlan,
    UMPVerdict,
)
from src.ai_agent.ump import UMPRiskUmpire, reconcile_t1_plan_with_ump
from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import DEFAULT_HORIZONS, evaluate_recommendations
from src.backtest.position_sizer import (
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, SmallCapRiskConfig
from src.data.adata_client import ADataClient
from src.data.normalizer import normalize_kline_df
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.cyq import calc_cyq_distribution
from src.factors.filters import BaseFilterConfig, run_base_universe_filter


def _make_stock_df(
    symbol: str,
    dates: List[str],
    closes: List[float],
    opens: List[float] | None = None,
    highs: List[float] | None = None,
    lows: List[float] | None = None,
    volumes: List[float] | None = None,
    amounts: List[float] | None = None,
    turnover_rates: List[float] | None = None,
    include_turnover: bool = True,
) -> pd.DataFrame:
    n = len(dates)
    c = np.asarray(closes, dtype=np.float64)
    o = np.asarray(opens, dtype=np.float64) if opens is not None else c * 0.992
    h = np.asarray(highs, dtype=np.float64) if highs is not None else np.maximum(o, c) * 1.032
    l = np.asarray(lows, dtype=np.float64) if lows is not None else np.minimum(o, c) * 0.968
    v = np.asarray(volumes, dtype=np.float64) if volumes is not None else np.full(n, 2e7)
    a = np.asarray(amounts, dtype=np.float64) if amounts is not None else v * c
    t = np.asarray(turnover_rates, dtype=np.float64) if turnover_rates is not None else np.full(n, 6.5)
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "amount": a,
            "turnover_rate": t,
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


class TestAggressiveStage1Filter:
    """验证 Stage 1 激进硬筛彻底淘汰中国平安类低波蓝筹、高价股与无量一字板，保留高弹性科技中军。"""

    def test_rejects_low_vol_bluechip_overpriced_and_one_word_limit_up(self) -> None:
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-04-01", periods=90)]

        # 1. 中国平安类低波低换手蓝筹（日均振幅 ~1.8%，5日均换手 0.7%，最大单日涨幅 ~1.2%）
        pa_c = [58.0 + np.sin(i * 0.15) * 0.8 for i in range(90)]
        df_pingan = _make_stock_df(
            "601318.SH",
            dts,
            pa_c,
            opens=[c * 0.998 for c in pa_c],
            highs=[c * 1.009 for c in pa_c],
            lows=[c * 0.991 for c in pa_c],
            amounts=[4.5e9] * 90,
            turnover_rates=[0.7] * 90,
        )

        # 2. 高价科技中军（股价 109.98 <= 155，日成交额 50 亿不设上限，趋势新高不设1年低位上限）
        tech_c = [60.0 * (1.0068 ** i) for i in range(90)]
        tech_c[-3] = tech_c[-4] * 1.0998  # 近20日有涨停
        tech_c[-1] = 109.98
        df_tech = _make_stock_df(
            "603175.SH",
            dts,
            tech_c,
            opens=[c * 0.985 for c in tech_c],
            highs=[c * 1.038 for c in tech_c],
            lows=[c * 0.962 for c in tech_c],
            amounts=[5.0e9] * 90,  # 50亿超高成交额，验证不设上限
            turnover_rates=[8.5] * 90,
        )

        # 3. 超过 155 元硬上限的高价股
        over_c = [140.0 + i * 0.35 for i in range(90)]
        over_c[-3] = over_c[-4] * 1.07
        df_over = _make_stock_df("600519.SH", dts, over_c, turnover_rates=[6.0] * 90)

        # 4. 当日无量一字涨停板（high == low 且涨幅 >= 9.5% 且当日换手 0.8% < 2.0%）
        ow_c = [20.0 + i * 0.08 for i in range(89)]
        ow_c.append(round(ow_c[-1] * 1.10, 2))
        ow_o = [c * 0.99 for c in ow_c[:-1]] + [ow_c[-1]]
        ow_h = [c * 1.035 for c in ow_c[:-1]] + [ow_c[-1]]
        ow_l = [c * 0.965 for c in ow_c[:-1]] + [ow_c[-1]]
        ow_t = [7.0] * 89 + [0.8]  # 5日均换手 > 3%，但当日无量一字涨停换手 0.8% < 2%
        df_one_word = _make_stock_df(
            "002579.SZ",
            dts,
            ow_c,
            opens=ow_o,
            highs=ow_h,
            lows=ow_l,
            turnover_rates=ow_t,
        )

        all_df = pd.concat([df_pingan, df_tech, df_over, df_one_word], ignore_index=True)
        res = run_base_universe_filter(
            all_df,
            stock_names={
                "601318.SH": "中国平安",
                "603175.SH": "超颖电子",
                "600519.SH": "高价测试",
                "002579.SZ": "一字板测试",
            },
            config=BaseFilterConfig(
                universe_mode="main_board",
                exclude_st=True,
                max_stock_price=155.0,
                min_avg_amplitude_20d=0.038,
                min_avg_turnover_5d=0.03,
                min_single_day_gain_20d=0.05,
                min_median_amount_20d=1e8,
            ),
        )

        assert res.passed_symbols == ["603175.SH"]
        assert "601318.SH" in res.rejected
        assert any("振幅" in r or "换手" in r for r in res.rejected["601318.SH"])
        assert "600519.SH" in res.rejected and any("股价" in r for r in res.rejected["600519.SH"])
        assert "002579.SZ" in res.rejected and any("一字涨停" in r for r in res.rejected["002579.SZ"])


class TestPositionSizerAndNormalizedCYQ:
    """验证 2 万元小资金单票满仓手数/摩擦成本测算与波动率归一化 CYQ 评分。"""

    def test_position_sizer_boundaries_and_minimum_5_yuan_commission(self) -> None:
        cfg = SmallCapRiskConfig()

        # 1. 155 元边界：可买 1 手 100 股，利用率 ~77.5%（不触发 <75% 半仓警戒）
        p155 = calculate_single_stock_position(155.0, cfg)
        assert p155.shares == 100
        assert p155.lots == 1
        assert p155.buy_fee >= 5.0
        assert p155.capital_utilization_pct >= 0.75
        assert p155.low_utilization_warning is False

        # 2. 109.98 元（如超颖电子）：仅能买 1 手，利用率 55.02% < 75% → 必须显性打标半仓警戒
        p109 = calculate_single_stock_position(109.98, cfg)
        assert p109.shares == 100
        assert p109.capital_utilization_pct == pytest.approx(0.5502, abs=0.001)
        assert p109.low_utilization_warning is True

        # 3. 199.98 元：单手 19998 + 买方最低 5 元佣金 > 20000 元 → 返回 0 股严禁透支
        p199 = calculate_single_stock_position(199.98, cfg)
        assert p199.shares == 0
        assert p199.lots == 0

        # 4. 单笔交易摩擦扣费验证（双边最低 5 元佣金 + 印花税 + 过户费，总费必 >= 10.0）
        tr = calculate_net_trade_return(20.0, 21.0, cfg)
        assert tr["shares"] == 900.0
        assert tr["total_fees"] >= 10.0
        assert tr["net_return_pct"] < tr["gross_return_pct"]

        # 5. 保本涨幅精确闭环验证
        p20 = calculate_single_stock_position(20.0, cfg)
        be_trade = calculate_net_trade_return(20.0, 20.0 * (1.0 + p20.roundtrip_breakeven_pct), cfg, shares=p20.shares)
        assert abs(be_trade["net_pnl"]) < 0.15

    def test_normalized_cyq_rewards_volatile_breakout_over_low_vol_bluechip(self) -> None:
        n = 180
        # 低波死水蓝筹：几乎不波动，传统静态集中度极小但 ATR20% < 2%
        low_c = 55.0 + np.sin(np.linspace(0, 10, n)) * 0.4
        res_low = calc_cyq_distribution(
            highs=low_c * 1.008,
            lows=low_c * 0.992,
            closes=low_c,
            turnover_rates=np.full(n, 0.8),
        )

        # 高弹性强势突破锁仓股：ATR20% ~6%，近 20 日突破锁仓获利盘 > 92%
        hi_c = np.concatenate([np.full(150, 20.0) + np.sin(np.linspace(0, 15, 150)) * 0.8, np.linspace(20.5, 25.5, 30)])
        res_hi = calc_cyq_distribution(
            highs=hi_c * 1.032,
            lows=hi_c * 0.968,
            closes=hi_c,
            turnover_rates=np.full(n, 7.5),
        )
        assert res_low.cyq_score <= 45.0
        assert res_hi.cyq_score >= 75.0
        assert res_hi.cyq_score > res_low.cyq_score + 30.0


class TestHistoricalAntiLookaheadAndUMP:
    """验证历史日期严禁前视抓取、UMP 短线陷阱三类拦截、002579.SZ 滞涨实测与 T1ExecutionPlan 强校验。"""

    def test_historical_concepts_and_money_flow_never_call_live_remote(self, tmp_path: Path) -> None:
        class _FailIfRemoteCalled:
            """若历史日期无缓存却尝试访问实时接口，直接失败。"""

            def __getattr__(self, name: str) -> Any:
                raise AssertionError(f"历史回放严禁调用实时远程接口: {name}")

        client = ADataClient(
            cache=DailyLocalCache(tmp_path / "cache"),
            min_interval_sec=0.0,
            adata_module=_FailIfRemoteCalled(),
        )
        hist_date = "2025-06-18"
        c_map, c_meta = client.get_hot_concepts_as_of(as_of_date=hist_date, top_n=15, offline=False)
        assert c_meta["concept_fallback"] is True
        assert c_meta["top_concepts"] == []
        assert c_map == {}

        m_map, m_meta = client.get_money_flow_as_of(["603175.SH"], as_of_date=hist_date, offline=False)
        assert m_meta["money_flow_fallback"] is True
        assert m_map == {}

    def test_t1_execution_plan_strict_validation(self) -> None:
        # 合法满仓计划
        ok = T1ExecutionPlan(
            entry_mode="breakout_follow",
            position_ratio=1.0,
            planned_shares=300,
            capital_utilization_pct=0.825,
            trigger_condition="次日高开+2%内放量突破前高站稳分时均线满仓跟进。",
            invalid_condition="低开低于-2%或长上影滞涨直接放弃。",
            hard_stop_price=52.23,
            trailing_stop_rule="跌破成本-5%硬止损；+6%移至+1%保本；+12%回撤4%止盈。",
            time_stop_days=3,
        )
        assert ok.position_ratio == 1.0

        # 拒绝分仓 0.5
        with pytest.raises(ValidationError):
            T1ExecutionPlan(**{**ok.model_dump(), "position_ratio": 0.5})

        # 拒绝非 100 股整数倍
        with pytest.raises(ValidationError):
            T1ExecutionPlan(**{**ok.model_dump(), "planned_shares": 150})

        # 拒绝 watch_only 但 planned_shares > 0
        with pytest.raises(ValidationError):
            T1ExecutionPlan(
                **{
                    **ok.model_dump(),
                    "entry_mode": "watch_only",
                    "position_ratio": 0.0,
                    "planned_shares": 100,
                    "capital_utilization_pct": 0.0,
                }
            )

    def test_ump_traps_002579_stagnation_and_money_flow_fallback_tolerance(self, tmp_path: Path) -> None:
        ump = UMPRiskUmpire()
        mock_llm = MockLLMClient()

        # 1. 模拟 002579.SZ（中京电子）：5日均换手 32.67%、当日换手 33.98%、今日仅涨 1.42%、money_flow_fallback=True
        cand_002579 = {
            "symbol": "002579.SZ",
            "name": "中京电子",
            "latest_date": "2026-11-30",
            "latest_close": 21.40,
            "pct_chg_1d": 1.42,
            "main_concept": "AI PC",
            "matched_concepts": ["AI PC"],
            "avg_amplitude_20d": 0.088,
            "avg_turnover_5d": 0.3267,
            "latest_turnover": 0.3398,
            "rps_20": 98.1,
            "vol_ratio_5_20": 2.02,
            "close_strength": 0.8683,
            "limit_up_count_20d": 3,
            "main_net_inflow_3d": 0.0,
            "main_net_inflow_daily_3d": [],  # 资金流降级态
            "final_score": 78.2,
            "factors": {
                "latest_close": 21.40,
                "pct_chg_1d": 1.42,
                "ma": {"MA5": 20.5},
                "avg_turnover_5d": 0.3267,
                "latest_turnover": 0.3398,
                "close_strength": 0.8683,
                "vol_ratio_5_20": 2.02,
                "cyq": {"profit_ratio_pct": 92.0, "norm_concentration": 0.65},
            },
            "czsc": {"daily": {"zs_position": "above_zs", "zs_position_label": "中枢上方"}},
            "mine_clearance": {"status": "ok", "score": 85.0, "has_high_risk": False, "severe_hits": []},
        }

        # 2. 模拟高位爆量收阴派发 + 3. 近 1 月大额解禁
        cand_dump = {**cand_002579, "symbol": "600999.SH", "pct_chg_1d": -2.8, "close_strength": 0.21}
        cand_lift = {**cand_002579, "symbol": "600888.SH", "latest_turnover": 0.09, "avg_turnover_5d": 0.08, "pct_chg_1d": 5.5, "lifting_ratio_pct": 8.2}

        repo = RecommendationRepository(tmp_path / "app.db")
        news_agg = NewsAggregator(cache=DailyLocalCache(tmp_path / "cache"), custom_fetcher=lambda _s: [])
        report = run_ai_decision_pipeline(
            candidates=[cand_002579, cand_dump, cand_lift],
            config=AIPipelineConfig(ai_top_n=3, mock_llm=True, offline=True, as_of_date="2026-11-30"),
            llm_client=mock_llm,
            news_aggregator=news_agg,
            umpire=ump,
            repository=repo,
        )
        by_sym = {d["symbol"]: d for d in report["decisions"]}

        # 002579.SZ 必须命中高位爆量滞涨预警并降级，同时 T1ExecutionPlan 收紧为分时低吸且硬止损 <= close*0.95
        d_zj = by_sym["002579.SZ"]
        assert d_zj["ump_verdict"]["status"] == "downgrade"
        assert any(h["rule_code"] == "TRAP_HIGH_TURNOVER_STAGNATION" for h in d_zj["ump_verdict"]["hits"])
        assert d_zj["final_rating"] == "谨慎看多"
        assert d_zj["dashboard"]["t1_plan"]["entry_mode"] == "intraday_pullback"
        assert d_zj["dashboard"]["t1_plan"]["hard_stop_price"] <= round(21.40 * 0.95, 2) + 1e-6

        # 爆量阴线与大额解禁必须 veto 且联动转为 watch_only 空仓
        for veto_sym, rule_code in (("600999.SH", "TRAP_HIGH_TURNOVER_DUMP"), ("600888.SH", "TRAP_LIFTING_VETO")):
            dv = by_sym[veto_sym]
            assert dv["ump_verdict"]["status"] == "veto"
            assert dv["final_rating"] == "回避"
            assert any(h["rule_code"] == rule_code for h in dv["ump_verdict"]["hits"])
            assert dv["dashboard"]["t1_plan"]["entry_mode"] == "watch_only"
            assert dv["dashboard"]["t1_plan"]["position_ratio"] == 0.0
            assert dv["dashboard"]["t1_plan"]["planned_shares"] == 0

        # 验证 reconcile_t1_plan_with_ump 强行校直超标止损价
        raw_dash = DecisionDashboardOutput.model_validate(d_zj["dashboard"])
        bad_stop = raw_dash.model_copy(
            update={"t1_plan": raw_dash.t1_plan.model_copy(update={"hard_stop_price": 21.20})}
        )
        fixed = reconcile_t1_plan_with_ump(
            bad_stop,
            UMPVerdict(status="pass", original_rating="强烈看多", final_rating="强烈看多", hits=[], summary="ok"),
            ref_close=21.40,
        )
        assert fixed.t1_plan.hard_stop_price <= 21.40 * 0.95


class TestShortTermFeeAndHardStopBacktest:
    """验证短线 T+1/2/3/5 扣费回测的跳空低开止损、一字跌停顺延卖出与 3 日时间止损。"""

    def _make_rec(self, symbol: str, as_of_date: str, ref_close: float) -> AIDecisionRecord:
        hs = round(ref_close * 0.95, 2)
        dash = DecisionDashboardOutput.model_validate(
            {
                "core_conclusion": f"{symbol} 主线强势突破，按 2 万元单票满仓执行。",
                "rating": "强烈看多",
                "ai_score": 85.0,
                "catalysts": ["强动量主线"],
                "risk_alerts": [f"跌破 {hs} 硬止损"],
                "key_levels": {"support_price": round(ref_close * 0.96, 2), "resistance_price": round(ref_close * 1.1, 2), "stop_loss_price": hs},
                "t1_plan": {
                    "entry_mode": "breakout_follow",
                    "position_ratio": 1.0,
                    "planned_shares": 500,
                    "capital_utilization_pct": 0.8,
                    "trigger_condition": "次日放量突破前高满仓买。",
                    "invalid_condition": "次日低开核按钮放弃。",
                    "hard_stop_price": hs,
                    "trailing_stop_rule": "-5%硬止损 / +6%保本 / +12%回撤4%止盈",
                    "time_stop_days": 3,
                },
                "action_checklist": [
                    {"item": "仓位核查", "status": "pass", "detail": "单票满仓"},
                    {"item": "陷阱核查", "status": "pass", "detail": "无陷阱"},
                ],
                "news_digest": "测试无新闻",
            }
        )
        return AIDecisionRecord(
            run_id="bt_test",
            as_of_date=as_of_date,
            symbol=symbol,
            stock_name=symbol,
            ref_close_price=ref_close,
            quant_score=85.0,
            llm_rating="强烈看多",
            final_rating="强烈看多",
            ai_score=85.0,
            ump_verdict=UMPVerdict(status="pass", original_rating="强烈看多", final_rating="强烈看多", hits=[], summary="pass"),
            dashboard=dash,
            news_status="empty",
            news_count=0,
            model_name="mock-llm-v2",
            prompt_version=PROMPT_VERSION,
            prompt_hash=compute_prompt_template_hash(),
            is_mock=True,
            created_at="2026-10-15T18:00:00+08:00",
        )

    def test_gap_open_stop_limit_down_delay_and_time_stop_3d(self, tmp_path: Path) -> None:
        assert DEFAULT_HORIZONS == (1, 2, 3, 5)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=8)]
        t0 = dts[0]

        # 1. 隔夜跳空低开至 -8%（T1 open=20.0，T2 open=18.4 < 19.0 硬止损线 → 必须按 18.4 成交，绝不按 19.0）
        df_gap = _make_stock_df(
            "600101.SH",
            dts,
            opens=[20.0, 20.0, 18.4, 18.5, 18.6, 18.7, 18.8, 18.9],
            highs=[20.5, 20.6, 18.8, 18.9, 19.0, 19.1, 19.2, 19.3],
            lows=[19.6, 19.5, 18.0, 18.2, 18.3, 18.4, 18.5, 18.6],
            closes=[20.0, 20.1, 18.5, 18.6, 18.7, 18.8, 18.9, 19.0],
        )

        # 2. T+2 一字跌停无法卖出（相对 T1 close=20.0 跌停至 18.0，OHLC=18.0），顺延至 T+3 开盘价 17.2 卖出
        df_ld = _make_stock_df(
            "600102.SH",
            dts,
            opens=[20.0, 20.0, 18.0, 17.2, 17.5, 17.6, 17.7, 17.8],
            highs=[20.5, 20.4, 18.0, 17.6, 17.8, 17.9, 18.0, 18.1],
            lows=[19.5, 19.6, 18.0, 16.9, 17.2, 17.3, 17.4, 17.5],
            closes=[20.0, 20.0, 18.0, 17.4, 17.6, 17.7, 17.8, 17.9],
        )

        # 3. 3日时间止损：T1 open=20.0，前3日未破 -5% 但 T+3 收盘 19.8（未脱离成本区）→ T+5 窗口必须在 T+3 收盘提前离场
        df_ts = _make_stock_df(
            "600103.SH",
            dts,
            opens=[20.0, 20.0, 19.9, 19.8, 19.8, 22.0, 22.5, 23.0],
            highs=[20.4, 20.3, 20.2, 20.1, 20.2, 22.5, 23.0, 23.5],
            lows=[19.6, 19.5, 19.4, 19.3, 19.4, 21.5, 22.0, 22.5],
            closes=[20.0, 20.0, 19.9, 19.8, 19.9, 22.2, 22.8, 23.2],
        )

        df_bm = _make_stock_df(
            "000300.SH",
            dts,
            opens=[4000.0] * 8,
            closes=[4000.0, 4000.0, 4010.0, 4020.0, 4030.0, 4040.0, 4050.0, 4060.0],
            include_turnover=False,
        )

        p_store = ParquetDuckDBStore(tmp_path / "parquet" / "daily_bars")
        p_store.upsert_daily_bars(pd.concat([df_gap, df_ld, df_ts], ignore_index=True))
        b_store = BenchmarkStore(tmp_path / "parquet" / "benchmarks")
        b_store.save_bars(df_bm, symbol="000300.SH")
        repo = RecommendationRepository(tmp_path / "app.db")
        repo.save_recommendations(
            [
                self._make_rec("600101.SH", t0, 20.0),
                self._make_rec("600102.SH", t0, 20.0),
                self._make_rec("600103.SH", t0, 20.0),
            ]
        )

        report = evaluate_recommendations(
            repository=repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            entry_mode="next_open",
            offline=True,
            sync_benchmark=True,
            slippage_pct=0.0,
        )
        dmap = {(r["symbol"], r["horizon_days"]): r for r in report["details"]}

        # 验证隔夜跳空低开按 open=18.4 止损（非 19.0）且扣费 >= 10 元
        r_gap = dmap[("600101.SH", 3)]
        assert r_gap["exit_reason"] == "hard_stop_gap_open"
        assert r_gap["exit_price"] == pytest.approx(18.4, abs=0.001)
        assert r_gap["total_fees"] >= 10.0
        assert r_gap["stock_return_pct"] < -8.0

        # 验证 T+2 一字跌停顺延至 T+3 开盘价 17.2 卖出
        r_ld = dmap[("600102.SH", 2)]
        assert r_ld["exit_reason"] == "hard_stop_limit_down_delayed"
        assert r_ld["exit_date"] == dts[3]
        assert r_ld["exit_price"] == pytest.approx(17.2, abs=0.001)
        assert r_ld["total_fees"] >= 10.0

        # 验证 3 日时间止损在 T+5 窗口于 T+3 收盘 19.8 提前出局（不吃到 T+5 的 22.2）
        r_ts = dmap[("600103.SH", 5)]
        assert r_ts["exit_reason"] == "time_stop_3d"
        assert r_ts["exit_date"] == dts[3]
        assert r_ts["exit_price"] == pytest.approx(19.8, abs=0.001)
        assert r_ts["total_fees"] >= 10.0
        assert r_ts["stock_return_pct"] < r_ts["gross_return_pct"]


class TestHotSentimentAndTrendRideUpgrade:
    """验证同花顺热股/飙升榜人气因子（防派发与历史防前视）、扫雷红黄牌分层与主升浪自适应波段持有。"""

    def test_hot_sentiment_bonus_and_dump_protection(self) -> None:
        from src.factors.momentum import score_flow_resonance, score_hot_sentiment_bonus

        # 1. 热榜 #1 + 飙升榜 #2 且放量强阳 → 拿到满分 +22 人气共振加成
        b_top = score_hot_sentiment_bonus(
            hot_rank=1, skyrocket_rank=2, is_skyrocket=True, pct_chg_1d=8.5, close_strength=0.92
        )
        assert b_top == 22.0

        # 2. 热榜 #1 但高位收阴或长上影派发 → 人气加分必须归 0（严防接飞刀）
        assert score_hot_sentiment_bonus(hot_rank=1, is_skyrocket=True, pct_chg_1d=-2.1, close_strength=0.60) == 0.0
        assert score_hot_sentiment_bonus(hot_rank=1, is_skyrocket=True, pct_chg_1d=3.5, close_strength=0.25) == 0.0

        # 3. 融入 flow_resonance_score 后显著高于无热榜标的
        base_s = score_flow_resonance(1.3, 1.4, 0.85, 5.2, "非主线")
        hot_s = score_flow_resonance(1.3, 1.4, 0.85, 5.2, "非主线", hot_rank=8, is_new_hot=True, is_skyrocket=True)
        assert hot_s >= base_s + 20.0

    def test_fuyao_historical_hot_signals_never_calls_live_endpoint(self, tmp_path: Path) -> None:
        import httpx
        from src.data.providers.fuyao_provider import FuyaoProvider

        called_paths: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called_paths.append(request.url.path)
            if request.url.path == "/api/a-share/special-data/hot-stock-list-history":
                dt = request.url.params.get("date")
                if dt == "2026-11-12":
                    items = [{"thscode": "002242.SZ", "name": "九阳股份", "rank": 15}]
                else:
                    items = [
                        {"thscode": "002242.SZ", "name": "九阳股份", "rank": 3},
                        {"thscode": "600410.SH", "name": "华胜天成", "rank": 13},
                    ]
                return httpx.Response(200, json={"code": 0, "message": "ok", "data": {"item": items}})
            raise AssertionError(f"历史回测绝不允许调用实时热榜接口: {request.url.path}")

        client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://fuyao.aicubes.cn")
        fp = FuyaoProvider(
            api_key="test-key",
            cache=DailyLocalCache(tmp_path / "cache"),
            http_client=client,
            min_interval_sec=0.0,
        )
        sigs, meta = fp.fetch_hot_stock_signals_as_of(
            as_of_date="2026-11-13", prev_trade_date="2026-11-12", offline=False
        )
        assert meta["hot_list_fallback"] is False
        assert all(p == "/api/a-share/special-data/hot-stock-list-history" for p in called_paths)
        # 华胜天成新进 Top 30 标记 is_new_hot + is_skyrocket；九阳从 #15 跃升至 #3 (+12位) 也触发飙升
        assert sigs["600410.SH"]["is_new_hot"] is True
        assert sigs["600410.SH"]["is_skyrocket"] is True
        assert sigs["002242.SZ"]["rank_change"] == 12
        assert sigs["002242.SZ"]["is_skyrocket"] is True

    def test_mine_clearance_red_yellow_tiering_and_ump(self) -> None:
        ump = UMPRiskUmpire()
        dash = DecisionDashboardOutput.model_validate(
            {
                "core_conclusion": "情绪主线突破测试，单票满仓跟随。",
                "rating": "强烈看多",
                "ai_score": 84.0,
                "catalysts": ["热榜飙升主线"],
                "risk_alerts": ["严守MA10生命线"],
                "key_levels": {"support_price": 14.0, "resistance_price": 18.0, "stop_loss_price": 13.5},
                "t1_plan": {
                    "entry_mode": "breakout_follow",
                    "position_ratio": 1.0,
                    "planned_shares": 1200,
                    "capital_utilization_pct": 0.9,
                    "trigger_condition": "平开高走突破前高买入。",
                    "invalid_condition": "低开核按钮放弃。",
                    "hard_stop_price": 13.5,
                    "trailing_stop_rule": "ATR自适应止损与MA10趋势持仓",
                    "time_stop_days": 3,
                },
                "action_checklist": [
                    {"item": "仓位", "status": "pass", "detail": "单票满仓"},
                    {"item": "扫雷", "status": "warn", "detail": "黄牌预警"},
                ],
                "news_digest": "测试无新闻",
            }
        )
        # 黄牌 65 分无致命项（健康换手 9% <= 14%）→ 仅降级 1 级为谨慎看多，不再一票否决
        cand_yellow = {
            "symbol": "600410.SH",
            "latest_close": 15.0,
            "pct_chg_1d": 6.0,
            "close_strength": 0.9,
            "latest_turnover": 0.09,
            "avg_turnover_5d": 0.08,
            "mine_clearance": {"status": "ok", "score": 65.0, "has_high_risk": False, "severe_hits": []},
        }
        v_y = ump.evaluate(cand_yellow, dash)
        assert v_y.status == "downgrade"
        assert v_y.final_rating == "谨慎看多"

        # 红牌 45 分或命中退市致命项 → 依然严格一票否决
        cand_red = {
            **cand_yellow,
            "mine_clearance": {"status": "ok", "score": 45.0, "has_high_risk": True, "severe_hits": []},
        }
        v_r = ump.evaluate(cand_red, dash)
        assert v_r.status == "veto"
        assert v_r.final_rating == "回避"

    def test_hybrid_exit_protects_false_breakout_and_rides_confirmed_main_wave(self) -> None:
        from src.backtest.evaluator import simulate_trend_ride_exit

        prior_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=20)]
        prior_bars = [
            {"dt": d, "open": 10.0, "high": 10.35, "low": 9.70, "close": 10.0}
            for d in prior_dts
        ]

        # 场景 1a：默认收盘版 Hybrid V2（盘中冲高 +7.5% 但收盘仅 +4% 不误激活保本，T+2 暴跌时按 -5% 盘中硬止损砍仓）
        f1_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-01", periods=4)]
        f1_bars = [
            {"dt": f1_dts[0], "open": 10.0, "high": 10.75, "low": 9.9, "close": 10.4},
            {"dt": f1_dts[1], "open": 10.3, "high": 10.4, "low": 8.8, "close": 8.9},
            {"dt": f1_dts[2], "open": 8.8, "high": 8.9, "low": 8.2, "close": 8.3},
            {"dt": f1_dts[3], "open": 8.2, "high": 8.3, "low": 7.9, "close": 8.0},
        ]
        res_v2_no_false_be = simulate_trend_ride_exit(
            prior_bars, f1_bars, t0_close=10.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0)
        )
        assert res_v2_no_false_be["status"] == "evaluated"
        assert res_v2_no_false_be["phase2_activated"] is False
        assert res_v2_no_false_be["exit_reason"] == "hybrid_p1_hard_stop(-5%)"
        assert res_v2_no_false_be["exit_price"] == pytest.approx(9.50, abs=0.001)

        # 场景 1b：默认收盘版 Hybrid V2（T+1 收盘 +9% >= +8% 激活收盘保本，T+2 盘中回踩至 9.9 未破 -5% 但收盘 10.02 <= +0.5% 按收盘保本离场）
        f1_close_be_bars = [
            {"dt": f1_dts[0], "open": 10.0, "high": 10.95, "low": 9.95, "close": 10.90},
            {"dt": f1_dts[1], "open": 10.8, "high": 10.85, "low": 9.85, "close": 10.02},
            {"dt": f1_dts[2], "open": 9.9, "high": 10.0, "low": 9.1, "close": 9.2},
        ]
        res_v2_be = simulate_trend_ride_exit(
            prior_bars, f1_close_be_bars, t0_close=10.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0)
        )
        assert res_v2_be["status"] == "evaluated"
        assert res_v2_be["phase2_activated"] is False
        assert res_v2_be["exit_reason"] == "hybrid_v2_p1_close_breakeven(+0.5%)"
        assert res_v2_be["exit_price"] == pytest.approx(10.02, abs=0.001)

        # 场景 1c：显式关闭收盘版（hybrid_use_close_breakeven=False）兼容历史 V1 盘中 +6% 激活 +1% 保本消融对照
        res_be_legacy = simulate_trend_ride_exit(
            prior_bars,
            f1_bars,
            t0_close=10.0,
            risk_cfg=SmallCapRiskConfig(slippage_pct=0.0, hybrid_use_close_breakeven=False),
        )
        assert res_be_legacy["exit_reason"] == "hybrid_p1_breakeven(+1%)"
        assert res_be_legacy["exit_price"] == pytest.approx(10.10, abs=0.001)
        assert res_be_legacy["stock_return_pct"] > 0.0

        # 场景 2：直接破位走弱股（T+2 跌破 -5% → 阶段一严守 -5% 硬止损迅速砍仓，绝不放宽至 -8%）
        f2_bars = [
            {"dt": f1_dts[0], "open": 10.0, "high": 10.2, "low": 9.8, "close": 9.9},
            {"dt": f1_dts[1], "open": 9.8, "high": 9.85, "low": 9.2, "close": 9.3},
            {"dt": f1_dts[2], "open": 9.2, "high": 9.3, "low": 8.8, "close": 8.9},
        ]
        res_sl = simulate_trend_ride_exit(
            prior_bars, f2_bars, t0_close=10.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0)
        )
        assert res_sl["exit_reason"] == "hybrid_p1_hard_stop(-5%)"
        assert res_sl["exit_price"] == pytest.approx(9.50, abs=0.001)

        # 场景 3：主升真龙股（顺势突破 +15% 晋级阶段二后，扛过第 9 日盘中 11% 巨震洗盘，拿满超级主升至顶部回撤 >8% 锁利）
        fut_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-01", periods=12)]
        fut_data = [
            (10.0, 10.8, 9.9, 10.7),   # T+1 (+7% 保本激活)
            (10.7, 11.6, 10.5, 11.5),  # T+2 (+15% 晋级阶段二主升格局期！)
            (11.5, 12.6, 11.3, 12.5),  # T+3
            (12.5, 13.7, 12.2, 13.6),  # T+4
            (13.6, 14.9, 13.2, 14.8),  # T+5 (+48% 进入超级主升)
            (14.8, 16.2, 14.4, 16.0),  # T+6
            (16.0, 17.5, 15.2, 17.2),  # T+7 盘中巨震 13% 但收盘新高（旧 4% 盘中回撤必被洗飞）
            (17.2, 18.0, 16.4, 17.6),  # T+8
            (17.4, 17.5, 15.8, 15.9),  # T+9 收盘回撤 >8% 触发超级主升止盈锁利
            (15.5, 15.6, 14.2, 14.5),  # T+10
            (14.2, 14.4, 13.2, 13.5),  # T+11
            (13.2, 13.4, 12.5, 12.8),  # T+12
        ]
        f3_bars = [
            {"dt": dt, "open": o, "high": h, "low": l, "close": c}
            for dt, (o, h, l, c) in zip(fut_dts, fut_data)
        ]
        res_mw = simulate_trend_ride_exit(
            prior_bars, f3_bars, t0_close=10.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0)
        )
        assert res_mw["status"] == "evaluated"
        assert res_mw["phase2_activated"] is True
        assert res_mw["stock_return_pct"] > 55.0
        assert res_mw["exit_date"] == fut_dts[8]
        assert "hybrid_p2_super_trail" in res_mw["exit_reason"]

