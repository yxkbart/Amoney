"""同花顺 Fuyao 数据源接入单元测试（覆盖 Provider、429/4001 降级、基准、毫秒新闻截断与桥接估值/异动增强）。"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

import httpx
import pandas as pd
import pytest

from src.ai_agent.bridge import export_pending_ai_pack
from src.ai_agent.news import NewsAggregator
from src.backtest.benchmark import BenchmarkStore
from src.config import AppSettings
from src.data.normalizer import STANDARD_KLINE_COLUMNS, STORAGE_KLINE_COLUMNS, normalize_kline_df
from src.data.providers.base import MarketDataError, MarketDataProvider
from src.data.providers.fuyao_provider import (
    FuyaoProvider,
    FuyaoRateLimitError,
    date_to_shanghai_ms,
)
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache
from src.data.sync import build_default_router
from src.factors.cyq import calc_cyq_distribution

TZ_SH = timezone(timedelta(hours=8))


def _make_mock_http_client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    """基于 httpx.MockTransport 构建完全离线可编程 HTTP 测试客户端。"""
    return httpx.Client(
        base_url="https://fuyao.aicubes.cn",
        transport=httpx.MockTransport(handler),
    )


def _make_kline_df(symbol: str, dates: List[str], base: float = 20.0, include_tr: bool = True) -> pd.DataFrame:
    rows = []
    for idx, d in enumerate(dates):
        p = round(base + idx * 0.4, 2)
        row: Dict[str, Any] = {
            "symbol": symbol,
            "dt": d,
            "open": p,
            "high": round(p + 0.5, 2),
            "low": round(p - 0.3, 2),
            "close": round(p + 0.2, 2),
            "volume": 250000.0 + idx * 1000.0,
            "amount": 5_000_000.0 + idx * 50000.0,
        }
        if include_tr:
            row["turnover_rate"] = 1.8
        rows.append(row)
    return normalize_kline_df(pd.DataFrame(rows), symbol=symbol, include_turnover_rate=include_tr)


class _StubProvider(MarketDataProvider):
    """用于验证 Fuyao 降级链路的轻量可编程备用数据源。"""

    def __init__(
        self,
        name: str,
        should_fail_daily: bool = False,
        should_fail_60m: bool = False,
    ) -> None:
        self.name = name
        self.supports_60m = True
        self.should_fail_daily = should_fail_daily
        self.should_fail_60m = should_fail_60m
        self.daily_calls: List[str] = []
        self.m60_calls: List[str] = []

    def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        self.daily_calls.append(symbol)
        if self.should_fail_daily:
            raise MarketDataError(f"{self.name} 日线失败")
        return _make_kline_df(symbol, ["2026-10-12", "2026-10-13"], include_tr=True)

    def fetch_60m_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        self.m60_calls.append(symbol)
        if self.should_fail_60m:
            raise MarketDataError(f"{self.name} 60m 失败")
        return _make_kline_df(symbol, ["2026-10-12 10:30:00", "2026-10-12 11:30:00"], include_tr=False)

    def fetch_stock_list(self) -> pd.DataFrame:
        return pd.DataFrame([{"symbol": "600519.SH", "name": "贵州茅台"}])

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        return ["2026-10-12", "2026-10-13"]


class TestFuyaoProviderAndRouter:
    """测试 FuyaoProvider 核心端点、批量切片、429/4001 降级及路由器顺序。"""

    def test_router_priority_with_and_without_fuyao_key(self, tmp_path: Path) -> None:
        cfg_with_key = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds1",
            fuyao_api_key="sk-fuyao-test-key",
        )
        router_with = build_default_router(cfg_with_key)
        try:
            assert [p.name for p in router_with.providers] == ["fuyao", "akshare", "baostock"]
        finally:
            router_with.close()

        cfg_no_key = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds2",
            fuyao_api_key="",
        )
        router_without = build_default_router(cfg_no_key)
        try:
            assert [p.name for p in router_without.providers] == ["akshare", "baostock"]
        finally:
            router_without.close()

    def test_tickers_pagination_calendar_and_daily_bars_contract(self, tmp_path: Path) -> None:
        captured_requests: List[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            assert request.headers.get("X-api-key") == "sk-fuyao-unit"
            path = request.url.path
            params = dict(request.url.params)

            if path == "/api/meta/tickers/list":
                assert params.get("asset_type") == "a-share"
                offset = int(params.get("offset", "0"))
                if offset == 0:
                    # 第 1 页返回满页 1000 条以验证翻页逻辑
                    page1 = [
                        {
                            "thscode": f"{600000 + i:06d}.SH",
                            "ticker": f"{600000 + i:06d}",
                            "name": f"样本股{i}",
                        }
                        for i in range(1000)
                    ]
                    return httpx.Response(200, json={"code": 0, "message": "success", "data": {"item": page1}})
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "item": [
                                {"thscode": "000001.SZ", "ticker": "000001", "name": "平安银行"},
                                {"thscode": "300750.SZ", "ticker": "300750", "name": "宁德时代"},
                            ]
                        },
                    },
                )

            if path == "/api/a-share/calendar/trading-days":
                assert params.get("start_date") == "20261010"
                assert params.get("end_date") == "20261015"
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": 1792022400000,
                            "item": [
                                {"date_ms": date_to_shanghai_ms("2026-10-12"), "date": "20261012"},
                                {"date_ms": date_to_shanghai_ms("2026-10-13"), "date": "20261013"},
                            ],
                        },
                    },
                )

            if path == "/api/a-share/prices/historical":
                assert params.get("thscode") == "600519.SH"
                assert params.get("interval") == "1d"
                assert params.get("adjust") == "forward"
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": date_to_shanghai_ms("2026-10-13"),
                            "item": [
                                {
                                    "date_ms": date_to_shanghai_ms("2026-10-12"),
                                    "open_price": 1500.0,
                                    "high_price": 1525.0,
                                    "low_price": 1490.0,
                                    "close_price": 1518.5,
                                    "volume": 3142572.0,  # 已是股，严禁再乘 100
                                    "turnover": 4760000000.0,
                                },
                                {
                                    "date_ms": date_to_shanghai_ms("2026-10-13"),
                                    "open_price": 1520.0,
                                    "high_price": 1540.0,
                                    "low_price": 1510.0,
                                    "close_price": 1532.0,
                                    "volume": 2850000.0,
                                    "turnover": 4360000000.0,
                                },
                            ],
                        },
                    },
                )

            return httpx.Response(404, json={"code": 404, "message": "not found"})

        cache = DailyLocalCache(tmp_path / "cache")
        client = _make_mock_http_client(handler)
        provider = FuyaoProvider(
            api_key="sk-fuyao-unit",
            min_interval_sec=0.0,
            cache=cache,
            http_client=client,
        )
        try:
            # 1. 代码表分页 + 缓存命中
            sl1 = provider.fetch_stock_list()
            assert len(sl1) == 1002
            assert "000001.SZ" in set(sl1["symbol"])
            req_cnt_after_sl1 = len(captured_requests)
            sl2 = provider.fetch_stock_list()
            assert len(sl2) == 1002
            assert len(captured_requests) == req_cnt_after_sl1  # 二次命中按日缓存

            # 2. 交易日历
            cal = provider.fetch_trade_calendar("2026-10-10", "2026-10-15")
            assert cal == ["2026-10-12", "2026-10-13"]

            # 3. 单股前复权日 K：volume 不 ×100、turnover->amount、turnover_rate=0.0 触发 CYQ 成交量回退
            df = provider.fetch_daily_bars("600519.SH", "2026-10-12", "2026-10-13", adjust="qfq")
            assert list(df.columns) == STORAGE_KLINE_COLUMNS
            assert df["dt"].dt.tz is None
            assert df["dt"].dt.strftime("%Y-%m-%d").tolist() == ["2026-10-12", "2026-10-13"]
            assert df.iloc[0]["volume"] == pytest.approx(3142572.0)
            assert df.iloc[0]["amount"] == pytest.approx(4760000000.0)
            assert df["turnover_rate"].tolist() == pytest.approx([0.0, 0.0])

            cyq = calc_cyq_distribution(
                highs=df["high"].to_numpy(),
                lows=df["low"].to_numpy(),
                closes=df["close"].to_numpy(),
                turnover_rates=df["turnover_rate"].to_numpy(),
                volumes=df["volume"].to_numpy(),
            )
            assert cyq.used_volume_fallback is True
        finally:
            client.close()

    def test_batch_historical_chunks_by_10_and_partial_empty_fallback(self) -> None:
        batch_sizes: List[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/a-share/prices/historical-batch"
            assert request.url.params.get("interval") == "1d"
            assert request.url.params.get("adjust") == "forward"
            codes = request.url.params.get("thscodes", "").split(",")
            batch_sizes.append(len(codes))
            groups = []
            for c in codes:
                if c == "600005.SH":
                    # 模拟合法空组，验证路由器自动对该单股降级到 AkShare
                    groups.append({"thscode": c, "timestamp": None, "item": []})
                else:
                    groups.append(
                        {
                            "thscode": c,
                            "timestamp": date_to_shanghai_ms("2026-10-13"),
                            "item": [
                                {
                                    "date_ms": date_to_shanghai_ms("2026-10-13"),
                                    "open_price": 15.0,
                                    "high_price": 15.5,
                                    "low_price": 14.8,
                                    "close_price": 15.3,
                                    "volume": 500000.0,
                                    "turnover": 7650000.0,
                                }
                            ],
                        }
                    )
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"item": groups}})

        client = _make_mock_http_client(handler)
        fuyao = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=client)
        ak_stub = _StubProvider("akshare")
        bs_stub = _StubProvider("baostock")
        router = FailoverMarketDataProvider([fuyao, ak_stub, bs_stub], max_workers=2)

        try:
            symbols = [f"6000{i:02d}.SH" for i in range(12)]
            ranges = {s: ("2026-10-10", "2026-10-15") for s in symbols}
            res = router.fetch_daily_bars_batch(ranges, adjust="qfq")

            # 12 只股票必须拆成 10 + 2 两批调用 historical-batch
            assert batch_sizes == [10, 2]
            assert res.provider_counts == {"fuyao": 11, "akshare": 1}
            assert res.provider_used["600005.SH"] == "akshare"
            assert ak_stub.daily_calls == ["600005.SH"]
            assert len(res.fallback_events) == 1
            assert res.fallback_events[0]["from"] == "fuyao"
            assert res.fallback_events[0]["to"] == "akshare"
        finally:
            client.close()

    @pytest.mark.parametrize("mode", ["http_429", "code_4001"])
    def test_fuyao_rate_limit_429_and_4001_fallback_to_akshare(
        self,
        mode: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if mode == "http_429":
                return httpx.Response(429, json={"code": 4001, "message": "too many requests"})
            return httpx.Response(200, json={"code": 4001, "message": "QPS exceeded", "request_id": "req-4001"})

        client = _make_mock_http_client(handler)
        fuyao = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=client)
        ak_stub = _StubProvider("akshare")
        bs_stub = _StubProvider("baostock")
        router = FailoverMarketDataProvider([fuyao, ak_stub, bs_stub], max_workers=2)

        try:
            # 1. 直接调用 FuyaoProvider 必须识别为 FuyaoRateLimitError
            with pytest.raises(FuyaoRateLimitError):
                fuyao.fetch_daily_bars("600519.SH", "2026-10-10", "2026-10-15")

            # 2. 经路由器单股调用自动降级至 AkShare
            with caplog.at_level(logging.WARNING):
                df, used, events = router.fetch_daily_bars_with_meta("600519.SH", "2026-10-10", "2026-10-15")
            assert used == "akshare"
            assert not df.empty
            assert len(events) == 1 and events[0]["from"] == "fuyao" and events[0]["to"] == "akshare"

            # 3. 经路由器批量调用触发 429/4001 同样自动降级至 AkShare
            batch_res = router.fetch_daily_bars_batch(
                {
                    "600519.SH": ("2026-10-10", "2026-10-15"),
                    "000001.SZ": ("2026-10-10", "2026-10-15"),
                }
            )
            assert batch_res.provider_counts == {"akshare": 2}
            assert len(batch_res.fallback_events) == 2
        finally:
            client.close()

    def test_60m_bars_skips_fuyao_and_uses_akshare_then_baostock(self) -> None:
        # 若路由器误调用 Fuyao 60m 会触发未预期 HTTP 请求，这里强制断言 0 次请求
        def fail_if_called(request: httpx.Request) -> httpx.Response:
            raise AssertionError("60 分钟线不应请求 Fuyao 接口")

        client = _make_mock_http_client(fail_if_called)
        fuyao = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=client)
        ak_ok = _StubProvider("akshare", should_fail_60m=False)
        bs_ok = _StubProvider("baostock", should_fail_60m=False)
        router1 = FailoverMarketDataProvider([fuyao, ak_ok, bs_ok])

        try:
            df1 = router1.fetch_60m_bars("600519.SH", "2026-10-01", "2026-10-15")
            assert list(df1.columns) == STANDARD_KLINE_COLUMNS
            assert ak_ok.m60_calls == ["600519.SH"]
            assert bs_ok.m60_calls == []

            # AkShare 60m 失败时自动降级到 Baostock
            ak_fail = _StubProvider("akshare", should_fail_60m=True)
            bs_backup = _StubProvider("baostock", should_fail_60m=False)
            router2 = FailoverMarketDataProvider([fuyao, ak_fail, bs_backup])
            df2 = router2.fetch_60m_bars("600519.SH", "2026-10-01", "2026-10-15")
            assert not df2.empty
            assert ak_fail.m60_calls == ["600519.SH"]
            assert bs_backup.m60_calls == ["600519.SH"]
        finally:
            client.close()


class TestFuyaoBenchmarkAndNews:
    """测试沪深 300 基准与个股新闻主源优先走 Fuyao，失败自动降级，及精确毫秒防未来截断。"""

    def test_benchmark_prefers_fuyao_and_falls_back_on_rate_limit(self, tmp_path: Path) -> None:
        # 场景 1：Fuyao 正常返回沪深 300 日 K
        def ok_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/a-share-index/prices/historical"
            assert request.url.params.get("thscode") == "000300.SH"
            assert request.url.params.get("interval") == "1d"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": {
                        "timestamp": date_to_shanghai_ms("2026-10-14"),
                        "adjust": None,
                        "item": [
                            {
                                "date_ms": date_to_shanghai_ms("2026-10-12"),
                                "open_price": 4000.0,
                                "high_price": 4030.0,
                                "low_price": 3990.0,
                                "close_price": 4020.0,
                                "volume": 280000000,
                                "turnover": 360000000000,
                            },
                            {
                                "date_ms": date_to_shanghai_ms("2026-10-13"),
                                "open_price": 4020.0,
                                "high_price": 4050.0,
                                "low_price": 4010.0,
                                "close_price": 4045.0,
                                "volume": 290000000,
                                "turnover": 370000000000,
                            },
                        ],
                    },
                },
            )

        c1 = _make_mock_http_client(ok_handler)
        fuyao_ok = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=c1)
        b_store = BenchmarkStore(tmp_path / "bm1", min_interval_sec=0.0, fuyao_provider=fuyao_ok)
        try:
            res = b_store.sync_benchmark("000300.SH", start_date="2026-10-12", end_date="2026-10-13")
            assert res["status"] == "synced"
            assert res["provider"] == "fuyao"
            assert res["rows"] == 2
        finally:
            c1.close()

        # 场景 2：Fuyao 触发 code=4001 限流，自动降级至 AkShare
        def limit_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"code": 4001, "message": "rate limited"})

        class _FakeAk:
            def index_zh_a_hist(self, **kwargs: Any) -> pd.DataFrame:
                return pd.DataFrame(
                    [
                        {
                            "日期": "2026-10-12",
                            "开盘": 4000.0,
                            "最高": 4020.0,
                            "最低": 3990.0,
                            "收盘": 4015.0,
                            "成交量": 2000000,
                            "成交额": 3e11,
                        }
                    ]
                )

        c2 = _make_mock_http_client(limit_handler)
        fuyao_lim = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=c2)
        b_store2 = BenchmarkStore(
            tmp_path / "bm2",
            min_interval_sec=0.0,
            fuyao_provider=fuyao_lim,
            ak_module=_FakeAk(),
        )
        try:
            res2 = b_store2.sync_benchmark("000300.SH", start_date="2026-10-12", end_date="2026-10-12")
            assert res2["status"] == "synced"
            assert res2["provider"] == "akshare"
            assert res2["rows"] == 1
        finally:
            c2.close()

    def test_news_prefers_fuyao_ms_truncation_and_falls_back_to_akshare(self, tmp_path: Path) -> None:
        # 精确毫秒边界：2026-10-15 23:59:00+08:00（保留） vs 2026-10-16 00:01:00+08:00（严格截断）
        ts_same_day_late = int(datetime(2026, 10, 15, 23, 59, 0, tzinfo=TZ_SH).timestamp() * 1000)
        ts_next_day_early = int(datetime(2026, 10, 16, 0, 1, 0, tzinfo=TZ_SH).timestamp() * 1000)
        ts_prev_day = int(datetime(2026, 10, 14, 15, 30, 0, tzinfo=TZ_SH).timestamp() * 1000)

        def news_handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/news/stock/timeline-list"
            assert request.url.params.get("thscode") == "600519.SH"
            assert request.url.params.get("offset") == "first"
            assert request.url.params.get("size") == "20"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": {
                        "has_more": False,
                        "offset": "",
                        "items": [
                            {
                                "id": "n1",
                                "title": "合规前日公告",
                                "source": "同花顺财经",
                                "summary": "前日业绩快报",
                                "publish_time_ms": ts_prev_day,
                                "jump_url": "https://example.com/n1",
                            },
                            {
                                "id": "n2",
                                "title": "截止日23点59分合规快讯",
                                "source": "同花顺快讯",
                                "summary": "仍属于 as_of_date 当天",
                                "publish_time_ms": ts_same_day_late,
                                "jump_url": "https://example.com/n2",
                            },
                            {
                                "id": "n3",
                                "title": "次日0点01分未来新闻_MUST_DROP",
                                "source": "同花顺快讯",
                                "summary": "未来消息严禁泄露",
                                "publish_time_ms": ts_next_day_early,
                                "jump_url": "https://example.com/n3",
                            },
                            {
                                "id": "n4",
                                "title": "缺时间戳新闻_MUST_DROP",
                                "source": "未知",
                                "summary": "",
                                "publish_time_ms": None,
                                "jump_url": "https://example.com/n4",
                            },
                        ],
                    },
                },
            )

        c1 = _make_mock_http_client(news_handler)
        fuyao_ok = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=c1)
        agg = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "cache1"),
            timeout_sec=3.0,
            min_interval_sec=0.0,
            fuyao_provider=fuyao_ok,
        )
        try:
            bundle = agg.fetch_stock_news("600519.SH", as_of_date="2026-10-15", max_items=8)
            assert bundle.status == "ok"
            assert bundle.provider == "fuyao"
            assert [it.title for it in bundle.items] == ["截止日23点59分合规快讯", "合规前日公告"]
            assert bundle.items[0].published_date == "2026-10-15"
            assert bundle.items[0].published_at == "2026-10-15 23:59:00"
            assert bundle.items[0].url == "https://example.com/n2"
            assert bundle.dropped_future_count == 1
            assert bundle.dropped_unverified_count == 1
        finally:
            c1.close()

        # Fuyao 触发 HTTP 429 时，自动降级至 AkShare
        def news_429_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"code": 4001, "message": "too many requests"})

        fake_ak = SimpleNamespace(
            stock_news_em=lambda symbol: pd.DataFrame(
                [
                    {
                        "新闻标题": f"{symbol}东财兜底新闻",
                        "发布时间": "2026-10-15 10:00:00",
                        "文章来源": "东方财富",
                        "新闻内容": "降级成功",
                    }
                ]
            )
        )
        c2 = _make_mock_http_client(news_429_handler)
        fuyao_429 = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=c2)
        agg2 = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "cache2"),
            timeout_sec=3.0,
            min_interval_sec=0.0,
            fuyao_provider=fuyao_429,
            ak_module=fake_ak,
        )
        try:
            bundle2 = agg2.fetch_stock_news("600519.SH", as_of_date="2026-10-15", max_items=8)
            assert bundle2.status == "ok"
            assert bundle2.provider == "akshare"
            assert len(bundle2.items) == 1
            assert "东财兜底新闻" in bundle2.items[0].title
        finally:
            c2.close()


class TestBridgeFuyaoEnrichment:
    """测试桥接导出批量注入 Fuyao 估值快照、当日异动原因、故障降级跳过及 MCP 联动指引。"""

    def _sample_candidates(self) -> List[Dict[str, Any]]:
        return [
            {
                "rank": 1,
                "symbol": "600519.SH",
                "name": "贵州茅台",
                "latest_date": "2026-10-15",
                "latest_close": 1520.0,
                "pct_chg_1d": 1.8,
                "median_amount_20d_yi": 45.0,
                "final_score": 84.5,
                "scores": {"vp_score": 85.0, "cyq_score": 80.0, "czsc_score": 86.0},
                "factors": {"hit_strategy_labels": ["均线多头排列"], "cyq": {"profit_ratio_pct": 70.0}},
                "czsc": {"daily": {"zs_position_label": "中枢上方"}},
                "mine_clearance": {"status": "ok", "score": 95.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "000333.SZ",
                "name": "美的集团",
                "latest_date": "2026-10-15",
                "latest_close": 72.5,
                "pct_chg_1d": 0.9,
                "median_amount_20d_yi": 22.0,
                "final_score": 80.2,
                "scores": {"vp_score": 80.0, "cyq_score": 78.0, "czsc_score": 82.0},
                "factors": {"hit_strategy_labels": ["放量突破平台"], "cyq": {"profit_ratio_pct": 65.0}},
                "czsc": {"daily": {"zs_position_label": "中枢震荡"}},
                "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False},
            },
        ]

    def test_bridge_export_injects_valuations_anomaly_and_mcp_hint(self, tmp_path: Path) -> None:
        ts_ok = int(datetime(2026, 10, 15, 11, 0, 0, tzinfo=TZ_SH).timestamp() * 1000)

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/a-share/valuations/snapshot":
                assert request.url.params.get("thscodes") == "600519.SH,000333.SZ"
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": ts_ok,
                            "total": 2,
                            "item": [
                                {
                                    "thscode": "600519.SH",
                                    "ticker": "600519",
                                    "name": "贵州茅台",
                                    "pe_ttm": 21.35,
                                    "pe_mrq": 20.88,
                                    "pb_mrq": 7.15,
                                    "ps_ttm": 10.33,
                                    "pcf_ttm": 19.77,
                                },
                                {
                                    "thscode": "000333.SZ",
                                    "ticker": "000333",
                                    "name": "美的集团",
                                    "pe_ttm": 13.42,
                                    "pe_mrq": 13.10,
                                    "pb_mrq": 2.95,
                                    "ps_ttm": 1.38,
                                    "pcf_ttm": 9.81,
                                },
                            ],
                        },
                    },
                )
            if path == "/api/a-share/special-data/anomaly-analysis-stock":
                assert request.url.params.get("thscodes") == "600519.SH,000333.SZ"
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": ts_ok,
                            "item": [
                                {
                                    "thscode": "600519.SH",
                                    "stock_name": "贵州茅台",
                                    "tag_name": "大涨",
                                    "analysis_content": "白酒板块拉升，北向资金回流核心消费龙头。",
                                    "keyword_list": ["白酒", "核心消费"],
                                }
                            ],
                        },
                    },
                )
            if path == "/api/news/stock/timeline-list":
                sym = request.url.params.get("thscode", "")
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "has_more": False,
                            "offset": "",
                            "items": [
                                {
                                    "id": "n1",
                                    "title": f"{sym}Fuyao合规新闻",
                                    "source": "同花顺",
                                    "summary": "经营稳健",
                                    "publish_time_ms": ts_ok,
                                    "jump_url": "https://example.com/news",
                                }
                            ],
                        },
                    },
                )
            return httpx.Response(404, json={"code": 404, "message": "not found"})

        settings = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds",
            fuyao_api_key="sk-fuyao-unit",
        )
        settings.ensure_directories()
        client = _make_mock_http_client(handler)
        fuyao = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=client)
        out_path = settings.data_store_dir / "pending_ai_pack.json"

        try:
            summary = export_pending_ai_pack(
                candidates=self._sample_candidates(),
                settings=settings,
                ai_top_n=2,
                as_of_date="2026-10-15",
                offline=False,
                fuyao_provider=fuyao,
                output_path=out_path,
            )
            assert summary["status"] == "exported"
            assert summary["fuyao_enrichment"]["enabled"] is True
            assert summary["fuyao_enrichment"]["valuation_status"] == "ok"
            assert summary["fuyao_enrichment"]["valuation_count"] == 2
            assert summary["fuyao_enrichment"]["anomaly_status"] == "ok"
            assert summary["fuyao_enrichment"]["anomaly_count"] == 1

            pack = json.loads(out_path.read_text(encoding="utf-8"))
            assert "fuyao-a-share" in pack["instructions"]["mcp_enhancement_hint"]
            assert "fuyao-a-share-index" in pack["instructions"]["mcp_enhancement_hint"]
            assert "财报" in pack["instructions"]["mcp_enhancement_hint"]
            assert "龙虎榜" in pack["instructions"]["mcp_enhancement_hint"]

            by_sym = {it["symbol"]: it for it in pack["items"]}
            assert by_sym["600519.SH"]["valuation"]["pe_ttm"] == pytest.approx(21.35)
            assert by_sym["600519.SH"]["valuation"]["pb_mrq"] == pytest.approx(7.15)
            assert by_sym["600519.SH"]["valuation"]["ps_ttm"] == pytest.approx(10.33)
            assert by_sym["600519.SH"]["valuation"]["pcf_ttm"] == pytest.approx(19.77)
            assert by_sym["600519.SH"]["anomaly_analysis"]["tag_name"] == "大涨"
            assert by_sym["600519.SH"]["news"]["provider"] == "fuyao"
            assert "PE(TTM)=21.35" in by_sym["600519.SH"]["prompt_user_view"]
            assert "核心消费" in by_sym["600519.SH"]["prompt_user_view"]

            assert by_sym["000333.SZ"]["valuation"]["pe_ttm"] == pytest.approx(13.42)
            assert by_sym["000333.SZ"]["anomaly_analysis"] is None
        finally:
            client.close()

    def test_bridge_export_degrades_gracefully_when_anomaly_or_valuation_fails(self, tmp_path: Path) -> None:
        ts_ok = int(datetime(2026, 10, 15, 11, 0, 0, tzinfo=TZ_SH).timestamp() * 1000)

        def partial_fail_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/a-share/valuations/snapshot":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": ts_ok,
                            "total": 1,
                            "item": [
                                {
                                    "thscode": "600519.SH",
                                    "pe_ttm": 21.0,
                                    "pe_mrq": 20.5,
                                    "pb_mrq": 7.0,
                                    "ps_ttm": 10.0,
                                    "pcf_ttm": 19.0,
                                }
                            ],
                        },
                    },
                )
            if path == "/api/a-share/special-data/anomaly-analysis-stock":
                # 模拟非交易日/休市返回 code=3002（数据暂不可用），不得中断导出
                return httpx.Response(200, json={"code": 3002, "message": "not ready"})
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"items": []}})

        settings = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds_fail",
            fuyao_api_key="sk-fuyao-unit",
        )
        settings.ensure_directories()
        client = _make_mock_http_client(partial_fail_handler)
        fuyao = FuyaoProvider(api_key="sk-fuyao-unit", min_interval_sec=0.0, http_client=client)
        news_agg = NewsAggregator(cache=DailyLocalCache(settings.cache_dir), custom_fetcher=lambda _s: [])
        out_path = settings.data_store_dir / "pending_ai_pack.json"

        try:
            summary = export_pending_ai_pack(
                candidates=self._sample_candidates(),
                settings=settings,
                ai_top_n=2,
                as_of_date="2026-10-15",
                offline=False,
                news_aggregator=news_agg,
                fuyao_provider=fuyao,
                output_path=out_path,
            )
            assert summary["status"] == "exported"
            assert summary["fuyao_enrichment"]["valuation_status"] == "ok"
            assert summary["fuyao_enrichment"]["anomaly_status"] == "unavailable"
            pack = json.loads(out_path.read_text(encoding="utf-8"))
            assert pack["items"][0]["valuation"]["pe_ttm"] == pytest.approx(21.0)
            assert pack["items"][0]["anomaly_analysis"] is None
        finally:
            client.close()
