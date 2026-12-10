"""Phase 3 沪深 300 基准缓存、短线 T+1/2/3/5 扣费硬止损推荐回测与防未来函数历史回放单元测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.ai_agent.llm_client import BaseLLMClient, MockLLMClient
from src.ai_agent.news import NewsAggregator
from src.ai_agent.prompts import PROMPT_VERSION, compute_prompt_template_hash
from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    NewsBundle,
    UMPVerdict,
)
from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import (
    DEFAULT_HORIZONS,
    evaluate_recommendations,
    is_one_word_limit_down,
    is_one_word_limit_up,
    run_historical_replay,
)
from src.backtest.position_sizer import calculate_net_trade_return
from src.backtest.repository import RecommendationRepository
from src.czsc_engine.funnel import FunnelConfig
from src.data.normalizer import normalize_kline_df
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import BaseFilterConfig


def _make_bars_df(
    symbol: str,
    dates: List[str],
    opens: List[float],
    closes: List[float],
    highs: List[float] | None = None,
    lows: List[float] | None = None,
    turnover_rate: float = 6.5,
    include_turnover: bool = True,
) -> pd.DataFrame:
    h = highs if highs is not None else [max(o, c) * 1.028 for o, c in zip(opens, closes)]
    l = lows if lows is not None else [min(o, c) * 0.978 for o, c in zip(opens, closes)]
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": h,
            "low": l,
            "close": closes,
            "volume": [1.5e7] * len(dates),
            "amount": [c * 1.5e7 for c in closes],
            "turnover_rate": [turnover_rate] * len(dates),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


def _make_rec(
    symbol: str,
    as_of_date: str,
    ref_close: float,
    final_rating: str = "强烈看多",
    ump_status: str = "pass",
    prompt_hash: str | None = None,
) -> AIDecisionRecord:
    hard_stop = round(ref_close * 0.95, 2)
    dash = DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": f"{symbol} 主线强势突破，单票满仓执行短线跟踪。",
            "rating": final_rating,
            "ai_score": 82.0,
            "catalysts": ["强动量主线共振"],
            "risk_alerts": [f"严格执行 -5% 硬止损({hard_stop})与 3 日时间止损"],
            "key_levels": {
                "support_price": round(ref_close * 0.96, 2),
                "resistance_price": round(ref_close * 1.10, 2),
                "stop_loss_price": hard_stop,
            },
            "t1_plan": {
                "entry_mode": "breakout_follow",
                "position_ratio": 1.0,
                "planned_shares": 100,
                "capital_utilization_pct": 0.5,
                "trigger_condition": "次日竞价承接强势站稳分时均线满仓跟进。",
                "invalid_condition": "若低开核按钮或放量滞涨则放弃。",
                "hard_stop_price": hard_stop,
                "trailing_stop_rule": "跌破成本-5%硬止损；浮盈>=6%移至+1%保本；浮盈>=12%回撤4%止盈。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "满仓手数核查", "status": "pass", "detail": "单票满仓符合2万元上限"},
                {"item": "短线陷阱排雷", "status": "pass", "detail": "无高位天量滞涨"},
            ],
            "news_digest": "测试记录",
        }
    )
    return AIDecisionRecord(
        run_id="test_run",
        as_of_date=as_of_date,
        symbol=symbol,
        stock_name=symbol,
        ref_close_price=ref_close,
        quant_score=80.0,
        llm_rating=final_rating,
        final_rating=final_rating,
        ai_score=80.0,
        ump_verdict=UMPVerdict(
            status=ump_status,
            original_rating=final_rating,
            final_rating=final_rating,
            hits=[],
            summary="测试裁决",
        ),
        dashboard=dash,
        news_status="empty",
        news_count=0,
        model_name="mock-llm-v2",
        prompt_version=PROMPT_VERSION,
        prompt_hash=prompt_hash or compute_prompt_template_hash(),
        is_mock=True,
        created_at="2026-10-15T18:00:00+08:00",
    )


class TestBenchmarkStore:
    """测试沪深 300 基准独立 Parquet 存储、AkShare 失败降级 Baostock 与缓存命中。"""

    def test_benchmark_failover_and_isolated_storage(self, tmp_path: Path) -> None:
        ak_calls = 0
        bs_calls = 0

        class _BrokenAk:
            def index_zh_a_hist(self, **kwargs: Any) -> pd.DataFrame:
                nonlocal ak_calls
                ak_calls += 1
                raise RuntimeError("模拟 AkShare 指数接口异常")

        class _FakeRS:
            def __init__(self) -> None:
                self.error_code = "0"
                self.error_msg = "success"
                self.fields = ["date", "open", "high", "low", "close", "volume", "amount"]
                self._rows = [
                    ["2026-10-12", "4000.0", "4020.0", "3990.0", "4010.0", "1000000", "2e11"],
                    ["2026-10-13", "4010.0", "4050.0", "4005.0", "4040.0", "1100000", "2.1e11"],
                    ["2026-10-14", "4040.0", "4060.0", "4030.0", "4050.0", "1050000", "2.05e11"],
                ]
                self._idx = -1

            def next(self) -> bool:
                self._idx += 1
                return self._idx < len(self._rows)

            def get_row_data(self) -> List[str]:
                return self._rows[self._idx]

        class _FakeBS:
            def login(self) -> Any:
                return SimpleNamespace(error_code="0", error_msg="success")

            def logout(self) -> Any:
                return SimpleNamespace(error_code="0", error_msg="success")

            def query_history_k_data_plus(self, code: str, *args: Any, **kwargs: Any) -> Any:
                nonlocal bs_calls
                bs_calls += 1
                assert code == "sh.000300"
                return _FakeRS()

        b_store = BenchmarkStore(
            tmp_path / "parquet" / "benchmarks",
            min_interval_sec=0.0,
            ak_module=_BrokenAk(),
            bs_module=_FakeBS(),
        )
        sync1 = b_store.sync_benchmark("000300.SH", start_date="2026-10-12", end_date="2026-10-14")
        assert sync1["status"] == "synced"
        assert sync1["provider"] == "baostock"
        assert sync1["rows"] == 3
        assert ak_calls == 1 and bs_calls == 1
        assert (tmp_path / "parquet" / "benchmarks" / "000300_SH.parquet").exists()

        sync2 = b_store.sync_benchmark("000300.SH", start_date="2026-10-12", end_date="2026-10-14")
        assert sync2["status"] == "cache_hit"
        assert bs_calls == 1

        cut = b_store.load_bars("000300.SH", as_of_date="2026-10-13")
        assert len(cut) == 2
        assert cut["dt"].max() <= pd.Timestamp("2026-10-13")


class TestBacktestReturnsAndLimitUpRule:
    """测试短线 T+1/2/3/5 扣费净收益、沪深 300 超额收益、硬止损与一字涨跌停判定。"""

    def test_one_word_limit_up_and_limit_down_detection(self) -> None:
        assert is_one_word_limit_up(10.0, 11.0, 11.0, 11.0, 11.0) is True
        assert is_one_word_limit_up(10.0, 11.0, 11.0, 10.6, 11.0) is False
        assert is_one_word_limit_up(10.0, 10.5, 10.5, 10.5, 10.5) is False

        assert is_one_word_limit_down(10.0, 9.0, 9.0, 9.0, 9.0) is True
        assert is_one_word_limit_down(10.0, 9.0, 9.2, 9.0, 9.0) is False

    def test_next_open_short_term_fee_deducted_and_untradable_limit_up(self, tmp_path: Path) -> None:
        assert DEFAULT_HORIZONS == (1, 2, 3, 5)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=10)]
        t0 = dts[0]

        # 股票 A（603175.SH）：正常上涨可成交（T0=100, T1 open=102, T1 close=105, T2=108, T3=112.2, T5=117.3）
        a_opens = [100.0, 102.0, 105.0, 108.0, 112.0, 114.0, 117.0, 118.0, 119.0, 120.0]
        a_closes = [100.0, 105.0, 108.0, 112.2, 114.0, 117.3, 118.0, 119.0, 120.0, 121.0]
        a_lows = [99.0, 101.0, 104.0, 107.0, 111.0, 113.0, 116.0, 117.0, 118.0, 119.0]
        df_a = _make_bars_df("603175.SH", dts, a_opens, a_closes, lows=a_lows)

        # 股票 B（000001.SZ）：T1 一字涨停（OHLC=11.0，相对 T0=10.0 涨幅 +10%）
        b_opens = [10.0, 11.0] + [11.5] * 8
        b_highs = [10.1, 11.0] + [12.0] * 8
        b_lows = [9.9, 11.0] + [11.2] * 8
        b_closes = [10.0, 11.0] + [11.8] * 8
        df_b = _make_bars_df("000001.SZ", dts, b_opens, b_closes, highs=b_highs, lows=b_lows)

        # 股票 C（002579.SZ）：T0 后仅 3 个交易日，且 T+2 盘中跌破 -5% 硬止损（50 * 0.95 = 47.5）
        c_dts = dts[:4]
        df_c = _make_bars_df(
            "002579.SZ",
            c_dts,
            opens=[50.0, 50.0, 49.0, 46.0],
            closes=[50.0, 49.5, 46.5, 45.0],
            highs=[51.0, 50.5, 49.5, 47.0],
            lows=[49.0, 49.0, 46.0, 44.5],
        )

        # 沪深 300 基准
        bm_opens = [4000.0] * 10
        bm_closes = [4000.0, 4010.0, 4040.0, 4080.0, 4100.0, 4120.0, 4130.0, 4140.0, 4150.0, 4160.0]
        df_bm = _make_bars_df("000300.SH", dts, bm_opens, bm_closes, include_turnover=False)

        p_store = ParquetDuckDBStore(tmp_path / "parquet" / "daily_bars")
        p_store.upsert_daily_bars(pd.concat([df_a, df_b, df_c], ignore_index=True))
        b_store = BenchmarkStore(tmp_path / "parquet" / "benchmarks")
        b_store.save_bars(df_bm, symbol="000300.SH")

        repo = RecommendationRepository(tmp_path / "app.db")
        recs = [
            _make_rec("603175.SH", t0, 100.0, ump_status="pass"),
            _make_rec("000001.SZ", t0, 10.0, ump_status="pass"),
            _make_rec("002579.SZ", t0, 50.0, ump_status="downgrade"),
        ]
        ids1 = repo.save_recommendations(recs)
        ids2 = repo.save_recommendations(recs)
        assert ids1 == ids2
        assert len(repo.list_recommendations()) == 3

        res_open = evaluate_recommendations(
            repository=repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            entry_mode="next_open",
            offline=True,
            sync_benchmark=True,
            slippage_pct=0.0,
        )
        details_map = {(d["symbol"], d["horizon_days"]): d for d in res_open["details"]}

        # 股票 A T+3 精准扣费净收益验证（必须等于 calculate_net_trade_return 输出，且 total_fees >= 10.0）
        exp_a_t3 = calculate_net_trade_return(102.0, 112.2)
        row_a3 = details_map[("603175.SH", 3)]
        assert row_a3["status"] == "evaluated"
        assert row_a3["total_fees"] >= 10.0
        assert row_a3["stock_return_pct"] == pytest.approx(exp_a_t3["net_return_pct"] * 100.0, abs=0.01)
        assert row_a3["stock_return_pct"] < row_a3["gross_return_pct"]
        assert row_a3["bench_return_pct"] == pytest.approx(2.0, abs=0.01)

        # 股票 B 一字涨停全周期跳过
        for h in (1, 2, 3, 5):
            assert details_map[("000001.SZ", h)]["status"] == "untradable_limit_up"
            assert details_map[("000001.SZ", h)]["stock_return_pct"] is None

        # 股票 C T+2 盘中跌破 -5% 硬止损（47.5）提前止损离场，T+5 处于 pending
        row_c2 = details_map[("002579.SZ", 2)]
        assert row_c2["status"] == "evaluated"
        assert row_c2["exit_reason"] == "hard_stop_loss"
        assert row_c2["exit_price"] == pytest.approx(47.5, abs=0.01)
        assert row_c2["total_fees"] >= 10.0
        assert details_map[("002579.SZ", 5)]["status"] == "pending_future_bars"

        # SQLite 落盘总数：3 只股 × 4 个短线持有期 = 12
        saved_evals = repo.list_evaluations(entry_mode="next_open")
        assert len(saved_evals) == 12


class TestHistoricalReplayNoFutureLeak:
    """端到端防未来函数历史回放闭环测试（验证推荐生成时零泄漏 T0 之后价格、概念与新闻）。"""

    def test_replay_strictly_blocks_future_prices_and_news(self, tmp_path: Path) -> None:
        n = 110
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-01-05", periods=n)]
        as_of_idx = 89
        as_of_date = dts[as_of_idx]

        # 构造 3 只满足主板激进高弹性硬筛的标的（振幅 >= 4.5%、换手 >= 6%、近20日含+7%大阳）
        frames = []
        for idx, sym in enumerate(("603175.SH", "002579.SZ", "601689.SH")):
            base = 22.0 + idx * 8.0
            closes = np.empty(n, dtype=np.float64)
            for i in range(n):
                if i <= as_of_idx:
                    closes[i] = base + np.sin(i * 0.25) * 1.1 + i * 0.22
                else:
                    closes[i] = closes[as_of_idx] * (1.0 + 0.025 * (i - as_of_idx))
            # 在 T0 前 5 天注入一次 +7% 爆发大阳线以满足近 20 日单日涨幅 >= 5%
            closes[as_of_idx - 5] = closes[as_of_idx - 6] * 1.072
            opens = closes * 0.992
            highs = np.maximum(opens, closes) * 1.032
            lows = np.minimum(opens, closes) * 0.972
            frames.append(
                _make_bars_df(
                    sym,
                    dts,
                    opens.tolist(),
                    closes.tolist(),
                    highs=highs.tolist(),
                    lows=lows.tolist(),
                    turnover_rate=6.8,
                )
            )

        bm_closes = [4000.0 + i * 1.5 for i in range(n)]
        bm_opens = [c * 0.999 for c in bm_closes]
        bm_df = _make_bars_df("000300.SH", dts, bm_opens, bm_closes, include_turnover=False)

        p_store = ParquetDuckDBStore(tmp_path / "parquet" / "daily_bars")
        p_store.upsert_daily_bars(pd.concat(frames, ignore_index=True))
        b_store = BenchmarkStore(tmp_path / "parquet" / "benchmarks")
        b_store.save_bars(bm_df, symbol="000300.SH")
        repo = RecommendationRepository(tmp_path / "app.db")

        future_date = dts[as_of_idx + 2]
        past_date = dts[as_of_idx - 1]

        def spy_news_fetcher(symbol: str) -> List[Dict[str, Any]]:
            return [
                {"title": f"{symbol}历史合规公告", "published_at": past_date},
                {"title": f"{symbol}未来重大重组利好_SECRET", "published_at": future_date},
                {"title": f"{symbol}未标日期传闻_SECRET", "published_at": "3小时前"},
            ]

        captured_prompts: List[str] = []
        captured_latest_dates: List[str] = []
        mock_delegate = MockLLMClient()

        class _SpyLLMClient(BaseLLMClient):
            model_name = "spy-mock-v2"
            is_mock = True

            def generate_decision(
                self,
                candidate: Dict[str, Any],
                news_bundle: NewsBundle,
                messages: List[Dict[str, str]],
            ) -> DecisionDashboardOutput:
                captured_latest_dates.append(str(candidate["latest_date"]))
                captured_prompts.append(messages[-1]["content"])
                for item in news_bundle.items:
                    assert item.date_verified is True
                    assert item.published_date is not None and item.published_date <= as_of_date
                return mock_delegate.generate_decision(candidate, news_bundle, messages)

        news_agg = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "cache"),
            min_interval_sec=0.0,
            custom_fetcher=spy_news_fetcher,
        )

        replay = run_historical_replay(
            as_of_date=as_of_date,
            parquet_store=p_store,
            benchmark_store=b_store,
            repository=repo,
            llm_client=_SpyLLMClient(),
            news_aggregator=news_agg,
            funnel_config=FunnelConfig(
                stage2_top_n=10,
                final_top_n=3,
                export_charts_top_n=0,
                offline=True,
                as_of_date=as_of_date,
                base_filter=BaseFilterConfig(min_listing_bars=60, min_median_amount_20d=1e7),
            ),
            ai_top_n=2,
            mock_llm=True,
            offline=False,
            entry_mode="next_open",
        )

        assert replay["concept_fallback"] is True
        assert len(captured_latest_dates) == 2
        assert all(dt <= as_of_date for dt in captured_latest_dates)
        for prompt_text in captured_prompts:
            assert "SECRET" not in prompt_text
            assert "历史合规公告" in prompt_text
        for horizon_key in ("T+1", "T+2", "T+3", "T+5"):
            h_stat = replay["backtest"]["by_horizon"][horizon_key]
            assert h_stat["evaluated_count"] == 2
            assert h_stat["win_rate_pct"] == pytest.approx(100.0)
            assert h_stat["avg_total_fees"] >= 10.0
            assert h_stat["avg_return_pct"] > 0.0
            assert h_stat["avg_excess_return_pct"] > 0.0
