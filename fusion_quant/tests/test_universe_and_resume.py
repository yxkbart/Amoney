"""全市场沪深主板板块/ST 双保险过滤、Fuyao 限流退避重试与分批落盘断点续传单元测试。"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ai_agent.news import NewsAggregator
from src.backtest.benchmark import BenchmarkStore
from src.config import AppSettings
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.normalizer import normalize_kline_df
from src.data.providers.base import MarketDataProvider
from src.data.providers.fuyao_provider import (
    FuyaoProvider,
    FuyaoRateLimitError,
    date_to_shanghai_ms,
)
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.data.sync import resolve_universe_symbols, sync_daily_bars_incremental
from src.data.universe import (
    UniversePolicy,
    check_symbol_allowed,
    classify_stock_board,
    filter_stock_list_df,
    is_st_or_delisting_name,
)
from src.factors.filters import BaseFilterConfig, run_base_universe_filter
from src.web.app import create_app
from src.web.service import DashboardService


def _make_clean_bars(symbol: str, dates: List[str], base: float = 25.0) -> pd.DataFrame:
    """构造标准 9 列前复权高弹性活跃测试日线。"""
    n = len(dates)
    x = np.arange(n, dtype=np.float64)
    closes = np.maximum(3.0, base + np.sin(x * 0.25) * 0.9 + x * 0.22)
    if n >= 10:
        closes[-4] = closes[-5] * 1.072
    opens = closes * 0.992
    highs = np.maximum(opens, closes) * 1.032
    lows = np.minimum(opens, closes) * 0.968
    vols = np.full(n, 2.0e7)
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": vols * closes,
            "turnover_rate": np.full(n, 6.2),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=True)


class TestUniversePolicyAndBoardFilter:
    """测试默认仅沪深主板非 ST 配置、板块识别及按需放开开关。"""

    def test_default_settings_and_board_classification(self, tmp_path: Path) -> None:
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds")
        assert cfg.universe_mode == "main_board"
        assert cfg.exclude_st is True
        assert cfg.allow_chinext is False
        assert cfg.allow_star is False
        assert cfg.allow_bse is False
        assert cfg.sync_checkpoint_batch_size == 200
        assert cfg.fuyao_rate_limit_max_retries == 4

        # 各板块号段精确识别
        for sym in ("600519.SH", "601318.SH", "603288.SH", "605499.SH"):
            assert classify_stock_board(sym) == "sh_main"
        for sym in ("000001.SZ", "001289.SZ", "002594.SZ", "003816.SZ"):
            assert classify_stock_board(sym) == "sz_main"
        for sym in ("300750.SZ", "301269.SZ", "302132.SZ"):
            assert classify_stock_board(sym) == "chinext"
        for sym in ("688981.SH", "689009.SH"):
            assert classify_stock_board(sym) == "star"
        for sym in ("430047.BJ", "830799.BJ", "920001.BJ"):
            assert classify_stock_board(sym) == "bse"
        for sym in ("900901.SH", "200002.SZ"):
            assert classify_stock_board(sym) == "other"

    def test_st_detection_and_optional_board_toggles(self) -> None:
        assert is_st_or_delisting_name("ST大集") is True
        assert is_st_or_delisting_name("*ST红阳") is True
        assert is_st_or_delisting_name("＊ST天沃") is True
        assert is_st_or_delisting_name("退市海越") is True
        assert is_st_or_delisting_name("中弘退") is True
        assert is_st_or_delisting_name("贵州茅台") is False
        assert is_st_or_delisting_name("亨通光电") is False

        # 默认仅沪深主板非 ST
        default_pol = UniversePolicy()
        assert check_symbol_allowed("600487.SH", "亨通光电", default_pol)[0] is True
        assert check_symbol_allowed("002594.SZ", "比亚迪", default_pol)[0] is True
        assert check_symbol_allowed("300750.SZ", "宁德时代", default_pol)[0] is False
        assert check_symbol_allowed("301269.SZ", "华大九天", default_pol)[0] is False
        assert check_symbol_allowed("688981.SH", "中芯国际", default_pol)[0] is False
        assert check_symbol_allowed("920001.BJ", "北交测试", default_pol)[0] is False
        assert check_symbol_allowed("600000.SH", "*ST浦发", default_pol)[0] is False

        # 按需单独放开科创板：688 放行，创业板仍拦截
        star_pol = UniversePolicy(universe_mode="main_board", allow_star=True)
        assert check_symbol_allowed("688981.SH", "中芯国际", star_pol)[0] is True
        assert check_symbol_allowed("300750.SZ", "宁德时代", star_pol)[0] is False

        # 按需放开创业板 + 保留 ST
        chinext_st_pol = UniversePolicy(universe_mode="main_board", allow_chinext=True, exclude_st=False)
        assert check_symbol_allowed("300750.SZ", "宁德时代", chinext_st_pol)[0] is True
        assert check_symbol_allowed("600000.SH", "*ST测试", chinext_st_pol)[0] is True
        assert check_symbol_allowed("688981.SH", "中芯国际", chinext_st_pol)[0] is False

        # all 模式放行全市场 A 股，仍排除 B 股
        all_pol = UniversePolicy(universe_mode="all", exclude_st=True)
        assert check_symbol_allowed("300750.SZ", "宁德时代", all_pol)[0] is True
        assert check_symbol_allowed("688981.SH", "中芯国际", all_pol)[0] is True
        assert check_symbol_allowed("920001.BJ", "北交测试", all_pol)[0] is True
        assert check_symbol_allowed("900901.SH", "云赛B股", all_pol)[0] is False

    def test_source_filter_stock_list_df_and_resolve_universe(self, tmp_path: Path) -> None:
        raw_df = pd.DataFrame(
            [
                {"symbol": "600519.SH", "name": "贵州茅台"},
                {"symbol": "605499.SH", "name": "东鹏饮料"},
                {"symbol": "000333.SZ", "name": "美的集团"},
                {"symbol": "002594.SZ", "name": "比亚迪"},
                {"symbol": "003816.SZ", "name": "中国广核"},
                {"symbol": "600111.SH", "name": "*ST北方"},
                {"symbol": "000666.SZ", "name": "经纬退"},
                {"symbol": "300750.SZ", "name": "宁德时代"},
                {"symbol": "301269.SZ", "name": "华大九天"},
                {"symbol": "688981.SH", "name": "中芯国际"},
                {"symbol": "920001.BJ", "name": "北交测试"},
            ]
        )
        filtered, stats = filter_stock_list_df(raw_df, UniversePolicy())
        assert filtered["symbol"].tolist() == [
            "600519.SH",
            "605499.SH",
            "000333.SZ",
            "002594.SZ",
            "003816.SZ",
        ]
        assert stats["raw_total"] == 11
        assert stats["kept_count"] == 5
        assert stats["excluded_st_count"] == 2
        assert stats["excluded_by_board"] == {"chinext": 2, "star": 1, "bse": 1}

        class _StockListOnlyProvider(MarketDataProvider):
            name = "fuyao"

            def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
                raise NotImplementedError

            def fetch_stock_list(self) -> pd.DataFrame:
                return raw_df.copy()

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return []

        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds")
        router = FailoverMarketDataProvider([_StockListOnlyProvider()])

        # --universe all 源头只返回 5 只主板非 ST
        syms_all, st_all, names_all = resolve_universe_symbols(settings=cfg, router=router, universe="all")
        assert syms_all == ["600519.SH", "605499.SH", "000333.SZ", "002594.SZ", "003816.SZ"]
        assert st_all["selection_mode"] == "all"
        assert names_all["600519.SH"] == "贵州茅台"

        # --sample 45 也会剔除 DEFAULT_SAMPLE_50 中的 8 只创业板并用主板池补齐
        syms_sample, st_sample, _ = resolve_universe_symbols(settings=cfg, router=router, sample_count=45)
        assert st_sample["selection_mode"] == "sample"
        assert all(classify_stock_board(s) in ("sh_main", "sz_main") for s in syms_sample)
        assert not any(s.startswith("300") for s in syms_sample)


class TestStage1DoubleInsuranceFilter:
    """测试 Stage 1 漏斗层按 UNIVERSE_MODE 与 EXCLUDE_ST 双保险兜底拦截。"""

    def test_stage1_blocks_historical_non_main_and_newly_st_stocks(self, tmp_path: Path) -> None:
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=90)]
        bars = pd.concat(
            [
                _make_clean_bars("600487.SH", dts, base=30.0),
                _make_clean_bars("002594.SZ", dts, base=90.0),
                _make_clean_bars("600100.SH", dts, base=12.0),  # 历史已落盘但后续戴帽 *ST
                _make_clean_bars("300750.SZ", dts, base=150.0),  # 历史残留创业板
                _make_clean_bars("688981.SH", dts, base=60.0),   # 历史残留科创板
                _make_clean_bars("920001.BJ", dts, base=20.0),   # 历史残留北交所
            ],
            ignore_index=True,
        )
        names = {
            "600487.SH": "亨通光电",
            "002594.SZ": "比亚迪",
            "600100.SH": "*ST同方",
            "300750.SZ": "宁德时代",
            "688981.SH": "中芯国际",
            "920001.BJ": "北交测试",
        }
        res = run_base_universe_filter(
            bars,
            stock_names=names,
            config=BaseFilterConfig(universe_mode="main_board", exclude_st=True),
        )
        assert sorted(res.passed_symbols) == ["002594.SZ", "600487.SH"]
        assert res.board_rejected_count == 3
        assert res.st_rejected_count == 1
        assert "300750.SZ" in res.rejected and any("创业板" in r for r in res.rejected["300750.SZ"])
        assert "688981.SH" in res.rejected and any("科创板" in r for r in res.rejected["688981.SH"])
        assert "920001.BJ" in res.rejected and any("北交所" in r for r in res.rejected["920001.BJ"])
        assert "600100.SH" in res.rejected and any("ST" in r for r in res.rejected["600100.SH"])

    def test_offline_funnel_uses_cached_stock_list_for_st_insurance(self, tmp_path: Path) -> None:
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds")
        cfg.ensure_directories()
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=90)]

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        p_store.upsert_daily_bars(
            pd.concat(
                [
                    _make_clean_bars("600487.SH", dts, base=30.0),
                    _make_clean_bars("600100.SH", dts, base=12.0),
                    _make_clean_bars("300750.SZ", dts, base=120.0),
                ],
                ignore_index=True,
            )
        )
        # 写入本地按日代码表缓存，标记 600100.SH 已戴帽 *ST
        cache = DailyLocalCache(cfg.cache_dir)
        cache.set_dataframe(
            "fuyao",
            "stock_list",
            pd.DataFrame(
                [
                    {"symbol": "600487.SH", "name": "亨通光电"},
                    {"symbol": "600100.SH", "name": "*ST测试"},
                    {"symbol": "300750.SZ", "name": "宁德时代"},
                ]
            ),
            cache_date="2026-11-30",
        )

        report = run_screening_funnel(
            settings=cfg,
            parquet_store=p_store,
            config=FunnelConfig(final_top_n=10, export_charts_top_n=0, offline=True),
        )
        assert report["funnel_stats"]["universe_total"] == 3
        assert report["funnel_stats"]["stage1_board_rejected"] == 1
        assert report["funnel_stats"]["stage1_st_rejected"] == 1
        assert [c["symbol"] for c in report["candidates"]] == ["600487.SH"]


class TestFuyaoBackoffAndCheckpointResume:
    """测试 Fuyao 429/code=4001 退避重试、分批落盘 Parquet + SQLite 水位线与中断断点续传。"""

    @pytest.mark.parametrize("err_kind", ["http_429_retry_after", "code_4001"])
    def test_fuyao_rate_limit_backoff_retries_and_succeeds(self, err_kind: str) -> None:
        attempts = 0
        sleeps: List[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                if err_kind == "http_429_retry_after":
                    return httpx.Response(
                        429,
                        headers={"Retry-After": "2"},
                        json={"code": 4001, "message": "too many requests"},
                    )
                return httpx.Response(
                    200,
                    json={"code": 4001, "message": "QPS limit exceeded", "request_id": f"r-{attempts}"},
                )
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": {
                        "item": [
                            {
                                "date_ms": date_to_shanghai_ms("2026-11-27"),
                                "open_price": 30.0,
                                "high_price": 31.0,
                                "low_price": 29.5,
                                "close_price": 30.8,
                                "volume": 1200000.0,
                                "turnover": 36960000.0,
                            }
                        ]
                    },
                },
            )

        client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        provider = FuyaoProvider(
            api_key="sk-test",
            min_interval_sec=0.1,
            http_client=client,
            rate_limit_max_retries=3,
            rate_limit_base_backoff_sec=1.0,
            sleep_fn=lambda sec: sleeps.append(sec),
        )
        try:
            df = provider.fetch_daily_bars("600487.SH", "2026-11-20", "2026-11-27")
            assert len(df) == 1
            assert attempts == 3
            assert provider.rate_limit_retry_count == 2
            if err_kind == "http_429_retry_after":
                # 第 1 次 max(1.0, 2.0)=2.0；第 2 次 max(2.0, 2.0)=2.0
                assert sleeps == [2.0, 2.0]
            else:
                # 指数退避 1.0 -> 2.0
                assert sleeps == [1.0, 2.0]
            # 触发限流后应自动轻微放慢基础间隔
            assert provider.rate_limiter.min_interval_sec > 0.1
        finally:
            client.close()

    def test_fuyao_rate_limit_exhausted_raises_for_failover(self) -> None:
        sleeps: List[float] = []

        def always_4001(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"code": 4001, "message": "still limited"})

        client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(always_4001))
        provider = FuyaoProvider(
            api_key="sk-test",
            min_interval_sec=0.0,
            http_client=client,
            rate_limit_max_retries=2,
            rate_limit_base_backoff_sec=0.5,
            sleep_fn=lambda sec: sleeps.append(sec),
        )
        try:
            with pytest.raises(FuyaoRateLimitError):
                provider.fetch_daily_bars("600487.SH", "2026-11-20", "2026-11-27")
            assert sleeps == [0.5, 1.0]
            assert provider.rate_limit_retry_count == 2
        finally:
            client.close()

    def test_checkpoint_batch_flush_and_interrupt_resume(self, tmp_path: Path) -> None:
        """
        验证每批落盘与断点续传：
        - 6 只主板股，checkpoint_batch_size=2（共 3 批）；
        - 首轮第 3 批模拟中断抛出异常，确认前 4 只已安全落盘 Parquet 且写入 SQLite 水位线；
        - 二轮恢复重跑同一目标列表，确认前 4 只直接跳过、仅拉取剩余 2 只，最终 6 只全齐零重复。
        """
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds")
        cfg.ensure_directories()
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        s_store = AppSQLiteStore(cfg.sqlite_path)

        symbols = [
            "600001.SH",
            "600002.SH",
            "600003.SH",
            "600004.SH",
            "000001.SZ",
            "000002.SZ",
        ]
        trade_dates = ["2026-11-25", "2026-11-26", "2026-11-27"]
        requested_chunks: List[List[str]] = []
        should_fail_third_chunk = True

        class _InterruptibleBatchProvider(MarketDataProvider):
            name = "fuyao"

            def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
                return _make_clean_bars(symbol, trade_dates, base=15.0)

            def fetch_daily_bars_batch_native(
                self,
                symbols: List[str],
                start_date: str,
                end_date: str,
                adjust: str = "qfq",
            ) -> Dict[str, pd.DataFrame]:
                nonlocal should_fail_third_chunk
                requested_chunks.append(list(symbols))
                if should_fail_third_chunk and len(requested_chunks) == 3:
                    raise KeyboardInterrupt("模拟全市场同步中途中断")
                return {sym: _make_clean_bars(sym, trade_dates, base=15.0) for sym in symbols}

            def fetch_stock_list(self) -> pd.DataFrame:
                return pd.DataFrame([{"symbol": s, "name": f"主板{i}"} for i, s in enumerate(symbols)])

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return list(trade_dates)

        router = FailoverMarketDataProvider([_InterruptibleBatchProvider()], max_workers=2)
        progress_events: List[Dict[str, Any]] = []

        # 第一轮：第 3 批中断，但前 2 批共 4 只必须已经落盘
        with pytest.raises(KeyboardInterrupt, match="中途中断"):
            sync_daily_bars_incremental(
                symbols=symbols,
                settings=cfg,
                router=router,
                parquet_store=p_store,
                sqlite_store=s_store,
                end_date="2026-11-27",
                checkpoint_batch_size=2,
                progress_callback=lambda ev: progress_events.append(ev),
            )

        assert len(progress_events) == 2
        latest_after_interrupt = p_store.get_latest_dates(symbols)
        assert len(latest_after_interrupt) == 4
        assert all(dt == "2026-11-27" for dt in latest_after_interrupt.values())

        # 检查 SQLite 水位线也同步持久化了 4 条
        with sqlite3.connect(cfg.sqlite_path) as conn:
            wm_rows = conn.execute("SELECT symbol, last_trade_date FROM sync_watermarks").fetchall()
        assert len(wm_rows) == 4

        # 第二轮续传：关闭模拟故障，重新执行相同 6 只目标
        should_fail_third_chunk = False
        requested_chunks.clear()
        res2 = sync_daily_bars_incremental(
            symbols=symbols,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date="2026-11-27",
            checkpoint_batch_size=2,
        )

        # 前 4 只必须自动跳过，仅补拉剩余 2 只
        assert res2["skipped_up_to_date_count"] == 4
        assert res2["fetched_count"] == 2
        assert res2["success_count"] == 6
        assert res2["fail_count"] == 0
        assert res2["checkpoints_completed"] == 1
        assert len(requested_chunks) == 1 and len(requested_chunks[0]) == 2
        assert p_store.get_storage_summary()["symbol_count"] == 6
        assert p_store.get_storage_summary()["total_rows"] == 6 * len(trade_dates)

    def test_web_run_batch_defaults_to_full_main_board_universe(self, tmp_path: Path) -> None:
        """验证 Web 看板 POST /api/actions/run-batch 不传参数时默认同步全市场沪深主板非 ST 池。"""
        cfg = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds_web",
            portfolio_md_path=tmp_path / "portfolio.md",
            trade_log_md_path=tmp_path / "trade_log.md",
            fuyao_api_key="sk-test",
            fuyao_min_interval_sec=0.0,
            adata_min_interval_sec=0.0,
        )
        cfg.ensure_directories()

        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=95)]
        all_stock_list = pd.DataFrame(
            [
                {"symbol": "600487.SH", "name": "亨通光电"},
                {"symbol": "000333.SZ", "name": "美的集团"},
                {"symbol": "600100.SH", "name": "*ST拦截"},
                {"symbol": "300750.SZ", "name": "宁德时代"},
                {"symbol": "688981.SH", "name": "中芯国际"},
            ]
        )
        fetched_syms: List[str] = []

        class _StubFullMarketProvider(MarketDataProvider):
            name = "fuyao"
            supports_60m = False

            def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
                fetched_syms.append(symbol)
                return _make_clean_bars(symbol, dts, base=32.0)

            def fetch_daily_bars_batch_native(
                self,
                symbols: List[str],
                start_date: str,
                end_date: str,
                adjust: str = "qfq",
            ) -> Dict[str, pd.DataFrame]:
                fetched_syms.extend(symbols)
                return {sym: _make_clean_bars(sym, dts, base=32.0) for sym in symbols}

            def fetch_stock_list(self) -> pd.DataFrame:
                return all_stock_list.copy()

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return list(dts[-10:])

        class _StubAdata:
            def get_lifting_last_month(self, cache_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame()

            def get_hot_concepts_as_of(self, as_of_date: str, top_n: int = 15, **kwargs: Any) -> Any:
                return {}, {"concept_fallback": True, "top_concepts": []}

            def get_money_flow_as_of(self, symbols: Any, as_of_date: str, **kwargs: Any) -> Any:
                return {}, {"money_flow_fallback": True}

            def get_float_shares_as_of(self, symbols: Any, as_of_date: str, **kwargs: Any) -> Dict[str, float]:
                return {}

            def get_mine_clearance_summary(self, symbol: str, **kwargs: Any) -> Dict[str, Any]:
                return {"symbol": symbol, "status": "ok", "score": 95.0, "risk_count": 0, "has_high_risk": False, "severe_hits": []}

        def mock_fuyao_http(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/a-share/valuations/snapshot":
                return httpx.Response(200, json={"code": 0, "message": "ok", "data": {"timestamp": 1795760000000, "item": []}})
            if request.url.path == "/api/a-share/special-data/anomaly-analysis-stock":
                return httpx.Response(200, json={"code": 0, "message": "ok", "data": {"timestamp": 1795760000000, "item": []}})
            return httpx.Response(200, json={"code": 0, "message": "ok", "data": {"items": []}})

        http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(mock_fuyao_http))
        fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, http_client=http_client)
        router = FailoverMarketDataProvider([_StubFullMarketProvider()])
        news_agg = NewsAggregator(cache=DailyLocalCache(cfg.cache_dir), custom_fetcher=lambda _s: [])
        svc = DashboardService(
            settings=cfg,
            fuyao_provider=fuyao,
            router=router,
            adata_client=_StubAdata(),  # type: ignore[arg-type]
            news_aggregator=news_agg,
        )
        client = TestClient(create_app(settings=cfg, service=svc))

        try:
            # 空 Body 触发默认跑批：必须走 universe="all" 且只拉取 2 只主板非 ST 股票
            resp = client.post("/api/actions/run-batch", json={})
            assert resp.status_code == 200
            body = resp.json()
            assert body["params"]["universe"] == "all"
            job_id = body["job_id"]

            final_job: Dict[str, Any] = {}
            for _ in range(80):
                final_job = client.get(f"/api/actions/jobs/{job_id}").json()
                if final_job["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)

            assert final_job["status"] == "completed", f"后台任务失败: {final_job}"
            assert sorted(fetched_syms) == ["000333.SZ", "600487.SH"]
            pack_path = Path(final_job["result"]["step3_bridge_export"]["output_path"])
            pack = json.loads(pack_path.read_text(encoding="utf-8"))
            assert sorted(it["symbol"] for it in pack["items"]) == ["000333.SZ", "600487.SH"]
        finally:
            http_client.close()


class TestIntradayToCloseRefreshGuards:
    """验证盘中同步快照在收盘后自动重拉更新与按日缓存失效防呆逻辑（彻底杜绝午盘数据锁死）。"""

    def test_sync_refreshes_intraday_bar_after_close_without_false_adj_drift(self, tmp_path: Path) -> None:
        """
        验证：
        1. 中午 11:44 盘中写入了今日柱（updated_at < 15:05），16:00 收盘后再跑增量同步时不得跳过，必须重拉收盘终态；
        2. 午盘到收盘当日涨跌幅即便超过 8%（>5% 漂移阈值），只要昨日历史已收盘日未变，绝不误判成除权触发全量重刷；
        3. 16:00 落盘定稿后，16:30 再次重跑增量同步则正确全部跳过（支持盘后续传/快速空跑）。
        """
        tz_sh = timezone(timedelta(hours=8))
        today_str = datetime.now(tz_sh).strftime("%Y-%m-%d")
        prev1 = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=2)).strftime("%Y-%m-%d")
        prev2 = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        cal_days = [prev1, prev2, today_str]

        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds_close_guard")
        cfg.ensure_directories()
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        s_store = AppSQLiteStore(cfg.sqlite_path)

        symbols = ["600189.SH", "003010.SZ"]
        phase = "intraday"
        batch_calls: List[List[str]] = []
        full_calls: List[str] = []

        def _make_bars_for_phase(sym: str) -> pd.DataFrame:
            c_today = 10.0 if phase == "intraday" else 10.95  # 午盘到收盘拉升 9.5%，高于默认漂移阈值
            vol_today = 1000000.0 if phase == "intraday" else 2200000.0
            rows = [
                {"symbol": sym, "dt": prev1, "open": 9.8, "high": 10.0, "low": 9.7, "close": 9.9, "volume": 900000.0, "amount": 8910000.0, "turnover_rate": 2.0},
                {"symbol": sym, "dt": prev2, "open": 9.9, "high": 10.1, "low": 9.8, "close": 10.0, "volume": 950000.0, "amount": 9500000.0, "turnover_rate": 2.1},
                {"symbol": sym, "dt": today_str, "open": 10.0, "high": max(10.2, c_today), "low": 9.9, "close": c_today, "volume": vol_today, "amount": vol_today * c_today, "turnover_rate": 3.5},
            ]
            return normalize_kline_df(pd.DataFrame(rows), symbol=sym, adjust="qfq", include_turnover_rate=True)

        class _PhaseProvider(MarketDataProvider):
            name = "fuyao"

            def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
                full_calls.append(symbol)
                return _make_bars_for_phase(symbol)

            def fetch_daily_bars_batch_native(
                self,
                symbols: List[str],
                start_date: str,
                end_date: str,
                adjust: str = "qfq",
            ) -> Dict[str, pd.DataFrame]:
                batch_calls.append(list(symbols))
                return {s: _make_bars_for_phase(s) for s in symbols}

            def fetch_stock_list(self) -> pd.DataFrame:
                return pd.DataFrame([{"symbol": s, "name": s} for s in symbols])

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return list(cal_days)

        router = FailoverMarketDataProvider([_PhaseProvider()])
        noon_dt = datetime.strptime(f"{today_str} 11:44:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz_sh)
        close_dt = datetime.strptime(f"{today_str} 16:00:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz_sh)
        later_dt = datetime.strptime(f"{today_str} 16:30:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz_sh)

        # 1) 盘中首次同步并把 SQLite 水位时间标回 11:44（模拟上午 11:44 同步过一次）
        res_noon = sync_daily_bars_incremental(
            symbols=symbols,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=today_str,
            now=noon_dt,
        )
        assert res_noon["fetched_count"] == 2
        with sqlite3.connect(cfg.sqlite_path) as conn:
            conn.execute("UPDATE sync_watermarks SET updated_at = ?", (noon_dt.isoformat(timespec="seconds"),))
            conn.commit()

        # 2) 短时断点续传（11:48，距离 11:44 未超 15 分钟）应正常跳过
        batch_calls.clear()
        short_resume_dt = noon_dt + timedelta(minutes=4)
        res_resume = sync_daily_bars_incremental(
            symbols=symbols,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=today_str,
            now=short_resume_dt,
        )
        assert res_resume["skipped_up_to_date_count"] == 2
        assert len(batch_calls) == 0

        # 3) 收盘后 16:00 再次增量同步（即使不传 full_refresh），必须自动重拉午盘旧柱并覆盖成 10.95 收盘价
        phase = "close"
        batch_calls.clear()
        full_calls.clear()
        res_close = sync_daily_bars_incremental(
            symbols=symbols,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=today_str,
            now=close_dt,
        )
        assert res_close["refreshed_intraday_stale_count"] == 2
        assert res_close["fetched_count"] == 2
        assert res_close["adj_drift_count"] == 0  # 日内涨幅不得误判为除权漂移
        assert len(full_calls) == 0

        df_after = p_store.query_daily_bars(symbols=symbols, start_date=today_str, end_date=today_str)
        assert all(abs(float(c) - 10.95) < 1e-6 for c in df_after["close"].tolist())
        assert all(abs(float(v) - 2200000.0) < 1e-6 for v in df_after["volume"].tolist())

        # 4) 16:30 再度重跑应正确全部跳过（已覆盖收盘终态）
        batch_calls.clear()
        res_later = sync_daily_bars_incremental(
            symbols=symbols,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=today_str,
            now=later_dt,
        )
        assert res_later["skipped_up_to_date_count"] == 2
        assert res_later["refreshed_intraday_stale_count"] == 0
        assert len(batch_calls) == 0

    def test_daily_local_cache_and_benchmark_expire_intraday_after_close(self, tmp_path: Path) -> None:
        """验证 DailyLocalCache 与 BenchmarkStore 在 15:05 后自动淘汰盘中旧缓存，同时保留离线兜底能力。"""
        tz_sh = timezone(timedelta(hours=8))
        today_str = datetime.now(tz_sh).strftime("%Y-%m-%d")
        yesterday_str = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        noon_ts = datetime.strptime(f"{today_str} 11:45:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz_sh).timestamp()
        close_dt = datetime.strptime(f"{today_str} 15:30:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz_sh)

        cache = DailyLocalCache(tmp_path / "cache")
        p_today = cache.set_json("fuyao", "hot_stock_list_day", [{"symbol": "600189.SH", "tag": "noon"}], cache_date=today_str)
        os.utime(p_today, (noon_ts, noon_ts))

        # 历史日期与财报季报命名空间绝不失效
        p_hist = cache.set_json("fuyao", "hot_stock_list_history", [{"symbol": "600189.SH"}], cache_date=yesterday_str)
        os.utime(p_hist, (noon_ts, noon_ts))
        p_fin = cache.set_json("fuyao_financials", "600189.SH", {"roe": 5.0}, cache_date="2026-3")
        os.utime(p_fin, (noon_ts, noon_ts))

        # 收盘后在线读取当日午盘缓存返回 None 触发刷新；但 allow_intraday_stale=True（离线兜底）仍可读到
        assert cache.get_json("fuyao", "hot_stock_list_day", cache_date=today_str, now=close_dt) is None
        offline_hit = cache.get_json(
            "fuyao",
            "hot_stock_list_day",
            cache_date=today_str,
            allow_intraday_stale=True,
            now=close_dt,
        )
        assert offline_hit and offline_hit[0]["tag"] == "noon"
        assert cache.get_json("fuyao", "hot_stock_list_history", cache_date=yesterday_str, now=close_dt) is not None
        assert cache.get_json("fuyao_financials", "600189.SH", cache_date="2026-3", now=close_dt) is not None

        # BenchmarkStore 盘中写入到 15:30 后不可直接 cache_hit
        bm_store = BenchmarkStore(tmp_path / "bm")
        bm_df = pd.DataFrame(
            [
                {"symbol": "000300.SH", "dt": yesterday_str, "open": 4000.0, "high": 4020.0, "low": 3990.0, "close": 4010.0, "volume": 100.0, "amount": 1000.0},
                {"symbol": "000300.SH", "dt": today_str, "open": 4010.0, "high": 4020.0, "low": 3995.0, "close": 4005.0, "volume": 100.0, "amount": 1000.0},
            ]
        )
        bm_store.save_bars(bm_df, symbol="000300.SH")
        bm_path = bm_store.benchmark_file_path("000300.SH")
        os.utime(bm_path, (noon_ts, noon_ts))

        # 模拟远程返回更新后的收盘价 4025.0（覆盖盘中 4005.0，且保证 high >= close）
        bm_close = bm_df.copy()
        bm_close.loc[bm_close.index[-1], "high"] = 4030.0
        bm_close.loc[bm_close.index[-1], "close"] = 4025.0
        bm_store._fetch_from_fuyao = lambda *args, **kwargs: bm_close  # type: ignore[method-assign]
        bm_store._fuyao_api_key = "sk-test"
        sync_res = bm_store.sync_benchmark("000300.SH", start_date=yesterday_str, end_date=today_str, now=close_dt)
        assert sync_res["status"] == "synced"
        reloaded = bm_store.load_bars("000300.SH")
        assert abs(float(reloaded.iloc[-1]["close"]) - 4025.0) < 1e-6
