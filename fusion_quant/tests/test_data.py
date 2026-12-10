"""Phase 1 数据底座单元测试（覆盖契约清洗、多源降级、Baostock串行锁、adata缓存限速与Parquet/DuckDB存储）。"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import List

import pandas as pd
import pytest

from src.backtest.benchmark import BenchmarkStore
from src.data.adata_client import ADataClient, _call_constituent_fn
from src.data.normalizer import (
    STANDARD_KLINE_COLUMNS,
    STORAGE_KLINE_COLUMNS,
    normalize_kline_df,
    normalize_symbol,
    to_baostock_code,
    to_czsc_kline_df,
    to_plain_code,
    validate_kline_df,
)
from src.data.providers.baostock_provider import BaostockProvider
from src.data.providers.base import MarketDataError, MarketDataProvider
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache, today_shanghai_str
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore


def _make_clean_df(symbol: str, dates: List[str], base_price: float = 10.0) -> pd.DataFrame:
    """构造满足契约的标准测试日线 DataFrame。"""
    rows = []
    for idx, dt_str in enumerate(dates):
        p = round(base_price + idx * 0.5, 2)
        rows.append(
            {
                "symbol": symbol,
                "dt": dt_str,
                "open": p,
                "high": round(p + 0.4, 2),
                "low": round(p - 0.3, 2),
                "close": round(p + 0.1, 2),
                "volume": 100000.0 + idx * 1000.0,
                "amount": 1_000_000.0 + idx * 50000.0,
            }
        )
    return normalize_kline_df(pd.DataFrame(rows), symbol=symbol, adjust="qfq")


class TestNormalizer:
    """测试代码标准化与 K 线无时区/无 NaN/无非正值强校验。"""

    def test_symbol_conversions(self) -> None:
        assert normalize_symbol("600519") == "600519.SH"
        assert normalize_symbol("sh.600519") == "600519.SH"
        assert normalize_symbol("sz000001") == "000001.SZ"
        assert normalize_symbol("300750.sz") == "300750.SZ"
        assert normalize_symbol("430047") == "430047.BJ"
        assert to_plain_code("600519.SH") == "600519"
        assert to_baostock_code("000001.SZ") == "sz.000001"

    def test_tz_naive_and_invalid_row_filtering(self) -> None:
        raw = pd.DataFrame(
            {
                "日期": [
                    pd.Timestamp("2025-12-30 00:00:00+08:00"),
                    pd.Timestamp("2025-12-31 00:00:00+08:00"),
                    pd.Timestamp("2026-01-02 00:00:00+08:00"),
                    pd.Timestamp("2026-01-03 00:00:00+08:00"),
                    pd.Timestamp("2026-01-04 00:00:00+08:00"),
                    pd.Timestamp("2025-12-31 00:00:00+08:00"),  # 重复日期
                ],
                "开盘": [10.0, 10.5, float("nan"), -1.0, 11.0, 10.6],
                "最高": [10.8, 11.0, 11.2, 11.2, 10.0, 11.1],  # 第5行 high < low 非法
                "最低": [9.8, 10.2, 10.0, 10.0, 10.9, 10.3],
                "收盘": [10.4, 10.8, 11.0, 10.5, 10.5, 10.9],
                "成交量": [50000, 60000, 70000, 80000, 0, 65000],  # 含 0 成交量
                "成交额": [5e5, 6e5, 7e5, 8e5, 0, 6.5e5],
            }
        )
        cleaned = normalize_kline_df(raw, symbol="600519", adjust="qfq")

        assert list(cleaned.columns) == STANDARD_KLINE_COLUMNS
        assert cleaned["dt"].dt.tz is None
        assert len(cleaned) == 2
        assert cleaned["symbol"].unique().tolist() == ["600519.SH"]
        # 重复日期应保留最后一条（close=10.9）
        assert cleaned.iloc[-1]["close"] == pytest.approx(10.9)
        validate_kline_df(cleaned)

    def test_strict_mode_rejects_nan_and_non_positive(self) -> None:
        bad = pd.DataFrame(
            {
                "dt": ["2026-01-05"],
                "open": [10.0],
                "high": [10.5],
                "low": [9.8],
                "close": [float("nan")],
                "volume": [1000.0],
                "amount": [10000.0],
            }
        )
        with pytest.raises(ValueError, match="异常 K 线"):
            normalize_kline_df(bad, symbol="000001.SZ", strict=True)


class _DummyProvider(MarketDataProvider):
    """用于测试降级逻辑的可编程 Mock 行情源。"""

    def __init__(self, name: str, should_fail: bool = False, return_empty: bool = False) -> None:
        self.name = name
        self.should_fail = should_fail
        self.return_empty = return_empty
        self.call_count = 0

    def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        self.call_count += 1
        if self.should_fail:
            raise MarketDataError(f"{self.name} 模拟网络超时")
        if self.return_empty:
            return pd.DataFrame(columns=STANDARD_KLINE_COLUMNS)
        return _make_clean_df(symbol, ["2026-01-05", "2026-01-06"])

    def fetch_stock_list(self) -> pd.DataFrame:
        if self.should_fail:
            raise MarketDataError("列表失败")
        return pd.DataFrame([{"symbol": "600519.SH", "name": "贵州茅台"}])

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        if self.should_fail:
            raise MarketDataError("日历失败")
        return ["2026-01-05", "2026-01-06"]


class TestFailoverAndBaostockLock:
    """测试主源故障自动切换备用源，以及 Baostock 内部全局线程锁强制串行。"""

    def test_failover_primary_exception_switches_to_backup(self, caplog: pytest.LogCaptureFixture) -> None:
        primary = _DummyProvider("akshare", should_fail=True)
        backup = _DummyProvider("baostock", should_fail=False)
        router = FailoverMarketDataProvider([primary, backup], max_workers=2)

        with caplog.at_level(logging.WARNING):
            df, used, events = router.fetch_daily_bars_with_meta("600519.SH", "2026-01-01", "2026-01-10")

        assert used == "baostock"
        assert len(df) == 2
        assert primary.call_count == 1
        assert backup.call_count == 1
        assert len(events) == 1
        assert events[0]["from"] == "akshare" and events[0]["to"] == "baostock"
        assert "自动降级" in caplog.text

    def test_failover_primary_empty_switches_to_backup(self) -> None:
        primary = _DummyProvider("akshare", return_empty=True)
        backup = _DummyProvider("baostock", should_fail=False)
        router = FailoverMarketDataProvider([primary, backup], max_workers=2)

        batch = router.fetch_daily_bars_batch(
            {"600519.SH": ("2026-01-01", "2026-01-10"), "000001.SZ": ("2026-01-01", "2026-01-10")}
        )
        assert len(batch.dataframe) == 4
        assert batch.provider_counts == {"baostock": 2}
        assert len(batch.fallback_events) == 2

    def test_baostock_strict_serial_lock_under_multithreading(self) -> None:
        """验证即使多个线程同时调用 BaostockProvider，底层请求最大并发数严格等于 1。"""
        active_calls = 0
        max_concurrent = 0
        probe_lock = threading.Lock()

        class _FakeRS:
            def __init__(self, rows: List[List[str]]) -> None:
                self.error_code = "0"
                self.error_msg = "success"
                self.fields = ["date", "open", "high", "low", "close", "volume", "amount"]
                self._rows = rows
                self._idx = -1

            def next(self) -> bool:
                self._idx += 1
                return self._idx < len(self._rows)

            def get_row_data(self) -> List[str]:
                return self._rows[self._idx]

        class _FakeBaostock:
            def login(self):
                return SimpleNamespace(error_code="0", error_msg="success")

            def logout(self):
                return SimpleNamespace(error_code="0", error_msg="success")

            def query_history_k_data_plus(self, code, fields, start_date, end_date, frequency, adjustflag):
                nonlocal active_calls, max_concurrent
                with probe_lock:
                    active_calls += 1
                    max_concurrent = max(max_concurrent, active_calls)
                time.sleep(0.03)
                with probe_lock:
                    active_calls -= 1
                return _FakeRS([["2026-01-05", "10.0", "10.5", "9.9", "10.2", "100000", "1020000"]])

        provider = BaostockProvider(min_interval_sec=0.0, bs_module=_FakeBaostock())
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [
                    pool.submit(provider.fetch_daily_bars, f"60000{i}.SH", "2026-01-01", "2026-01-10")
                    for i in range(6)
                ]
                results = [f.result() for f in futs]
            assert len(results) == 6
            assert max_concurrent == 1
        finally:
            provider.close()


class TestADataClientCacheAndRateLimit:
    """测试 adata 封装层的按日本地缓存命中与请求限速行为。"""

    def test_daily_cache_prevents_duplicate_remote_calls(self, tmp_path: Path) -> None:
        call_counts = {"mine": 0, "lifting": 0}

        def fake_mine(stock_code: str = "600811") -> pd.DataFrame:
            call_counts["mine"] += 1
            return pd.DataFrame([{"stock_code": stock_code, "f_type": "财务风险", "s_type": "质押偏高"}])

        def fake_lifting() -> pd.DataFrame:
            call_counts["lifting"] += 1
            return pd.DataFrame([{"stock_code": "000001", "lift_date": "2026-12-10", "lift_ratio": 5.2}])

        fake_adata = SimpleNamespace(
            sentiment=SimpleNamespace(
                mine=SimpleNamespace(mine_clearance_tdx=fake_mine),
                stock_lifting_last_month=fake_lifting,
                securities_margin=lambda start_date=None: pd.DataFrame(),
                hot=SimpleNamespace(
                    list_a_list_daily=lambda report_date=None: pd.DataFrame(),
                    get_a_list_info=lambda stock_code, report_date=None: pd.DataFrame(),
                ),
            ),
            stock=SimpleNamespace(
                info=SimpleNamespace(
                    all_concept_code_ths=lambda: pd.DataFrame(),
                    all_concept_code_east=lambda: pd.DataFrame(),
                    get_concept_ths=lambda stock_code="000001": pd.DataFrame(),
                    get_concept_east=lambda stock_code="000001": pd.DataFrame(),
                    concept_constituent_ths=lambda concept_code=None: pd.DataFrame(),
                    concept_constituent_east=lambda concept_code=None: pd.DataFrame(),
                ),
                market=SimpleNamespace(
                    get_capital_flow=lambda stock_code="000001", start_date=None, end_date=None: pd.DataFrame(),
                ),
            ),
        )

        cache = DailyLocalCache(tmp_path / "cache")
        client = ADataClient(cache=cache, min_interval_sec=0.05, adata_module=fake_adata)

        # 第一次调用命中远程并写盘
        t0 = time.perf_counter()
        summary1 = client.get_mine_clearance_summary("600811.SH", cache_date="2026-11-28")
        lifting1 = client.get_lifting_last_month(cache_date="2026-11-28")
        elapsed_remote = time.perf_counter() - t0

        # 第二次同日调用必须直接命中缓存，不增加远程调用计数
        summary2 = client.get_mine_clearance_summary("600811.SH", cache_date="2026-11-28")
        lifting2 = client.get_lifting_last_month(cache_date="2026-11-28")

        assert summary1["has_high_risk"] is True
        assert summary1["risk_count"] == 1
        assert summary2["risk_count"] == 1
        assert len(lifting1) == 1 and len(lifting2) == 1
        assert call_counts == {"mine": 1, "lifting": 1}
        assert elapsed_remote >= 0.04


class TestParquetDuckDBAndSQLiteStorage:
    """测试按年分区批量写入、去重、整股前复权覆盖、DuckDB 查询与 as_of_date 防未来截断。"""

    def test_batch_partition_upsert_dedup_as_of_date_and_full_refresh(self, tmp_path: Path) -> None:
        store = ParquetDuckDBStore(tmp_path / "parquet" / "daily_bars")

        df_a = _make_clean_df("600519.SH", ["2025-12-30", "2025-12-31", "2026-01-05"], base_price=100.0)
        df_b = _make_clean_df("000001.SZ", ["2025-12-31", "2026-01-05", "2026-01-06"], base_price=12.0)
        batch1 = pd.concat([df_a, df_b], ignore_index=True)

        info1 = store.upsert_daily_bars(batch1)
        assert info1["touched_years"] == [2025, 2026]
        # 确认仅有 2 个按年合并的大文件，无单股小文件
        files = sorted((tmp_path / "parquet" / "daily_bars").glob("year=*/data.parquet"))
        assert len(files) == 2

        # 增量写入含重叠日期的新数据，验证自动去重并保留新值
        df_a_inc = _make_clean_df("600519.SH", ["2026-01-05", "2026-01-06"], base_price=105.0)
        store.upsert_daily_bars(df_a_inc)

        q_all = store.query_daily_bars(symbols=["600519.SH"])
        assert len(q_all) == 4
        assert q_all["dt"].dt.tz is None
        # 2026-01-05 应已被新值覆盖
        row_0105 = q_all.loc[q_all["dt"] == pd.Timestamp("2026-01-05")].iloc[0]
        assert row_0105["open"] == pytest.approx(105.0)

        # 验证 as_of_date 严格防未来函数截断
        q_cutoff = store.query_daily_bars(symbols=["600519.SH"], as_of_date="2025-12-31")
        assert len(q_cutoff) == 2
        assert q_cutoff["dt"].max() <= pd.Timestamp("2025-12-31")

        # 验证最新水位查询
        latest = store.get_latest_dates(["600519.SH", "000001.SZ"])
        assert latest == {"600519.SH": "2026-01-06", "000001.SZ": "2026-01-06"}

        # 验证整股前复权刷新覆盖（模拟除权后 600519.SH 价格整体折半，且旧年份残留被清理）
        df_a_ex = _make_clean_df("600519.SH", ["2026-01-05", "2026-01-06"], base_price=50.0)
        refresh_info = store.refresh_symbols_full(df_a_ex, symbols=["600519.SH"])
        assert refresh_info["replaced_symbols"] == ["600519.SH"]
        q_after_refresh = store.query_daily_bars(symbols=["600519.SH"])
        assert len(q_after_refresh) == 2
        assert q_after_refresh["open"].min() == pytest.approx(50.0)
        # 确认未影响同分区内的另一只股票 000001.SZ
        q_b = store.query_daily_bars(symbols=["000001.SZ"])
        assert len(q_b) == 3

    def test_turnover_rate_storage_and_czsc_8_col_contract(self, tmp_path: Path) -> None:
        """验证 Parquet 保留 turnover_rate 且向 czsc 严格保持 8 列契约。"""
        store = ParquetDuckDBStore(tmp_path / "parquet_tr" / "daily_bars")
        raw = pd.DataFrame(
            {
                "日期": ["2026-01-05", "2026-01-06"],
                "开盘": [10.0, 10.5],
                "最高": [10.8, 11.2],
                "最低": [9.8, 10.2],
                "收盘": [10.4, 11.0],
                "成交量": [100000, 120000],
                "成交额": [1.04e6, 1.32e6],
                "换手率": [1.85, 2.40],
            }
        )
        df_9 = normalize_kline_df(raw, symbol="000001.SZ", include_turnover_rate=True)
        assert list(df_9.columns) == STORAGE_KLINE_COLUMNS
        store.upsert_daily_bars(df_9)

        # 读取含换手率的 9 列供 CYQ 使用
        q9 = store.query_daily_bars(symbols=["000001.SZ"], include_turnover_rate=True)
        assert list(q9.columns) == STORAGE_KLINE_COLUMNS
        assert q9["turnover_rate"].tolist() == pytest.approx([1.85, 2.40])

        # 默认查询及 to_czsc_kline_df 必须严格保持 8 列契约
        q8 = store.query_daily_bars(symbols=["000001.SZ"])
        assert list(q8.columns) == STANDARD_KLINE_COLUMNS
        czsc_df = to_czsc_kline_df(q9)
        assert list(czsc_df.columns) == STANDARD_KLINE_COLUMNS

    def test_sqlite_store_watchlist_watermarks_and_logs(self, tmp_path: Path) -> None:
        db = AppSQLiteStore(tmp_path / "app.db")
        db.upsert_watchlist([{"symbol": "600519", "name": "贵州茅台", "note": "核心蓝筹"}])
        wl = db.list_watchlist()
        assert len(wl) == 1 and wl[0]["symbol"] == "600519.SH"

        db.upsert_sync_watermarks(
            [{"symbol": "600519.SH", "last_trade_date": "2026-01-06", "provider": "akshare"}]
        )
        log_id = db.log_sync_run("test_sync", 50, 50, 0, 12.34, {"written_rows": 12000})
        assert log_id > 0
        logs = db.list_recent_sync_logs(limit=5)
        assert logs[0]["detail"]["written_rows"] == 12000


class TestMoneyFlowThsFallbackAndIndexCompat:
    """测试同花顺个股资金流自动兜底、当日熔断、防前视保护及新版指数接口兼容。"""

    def test_money_flow_ths_fallback_caching_circuit_breaker_and_no_lookahead(self, tmp_path: Path) -> None:
        today_dt = today_shanghai_str()
        call_counts = {"em": 0, "ths_3d": 0, "ths_instant": 0}

        def failing_em_flow(stock_code: str = "000001", start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
            call_counts["em"] += 1
            raise ConnectionError("RemoteDisconnected")

        def fake_ths_flow(symbol: str = "即时") -> pd.DataFrame:
            if symbol == "3日排行":
                call_counts["ths_3d"] += 1
                # 故意包含整数型代码 1（对应 000001.SZ）、正负中文单位与缺失横杠 '-'
                return pd.DataFrame(
                    [
                        {"序号": 1, "股票代码": 1, "股票简称": "平安银行", "资金流入净额": "2.35亿"},
                        {"序号": 2, "股票代码": "600519", "股票简称": "贵州茅台", "资金流入净额": "-4512.5万"},
                        {"序号": 3, "股票代码": "300750", "股票简称": "宁德时代", "资金流入净额": "8600元"},
                        {"序号": 4, "股票代码": "002594", "股票简称": "比亚迪", "资金流入净额": "1.2亿元"},
                        {"序号": 5, "股票代码": "000002", "股票简称": "万科A", "资金流入净额": "-"},
                    ]
                )
            call_counts["ths_instant"] += 1
            return pd.DataFrame(
                [
                    {"序号": 1, "股票代码": "600519", "股票简称": "贵州茅台", "净额": "3.45万"},
                ]
            )

        fake_adata = SimpleNamespace(
            stock=SimpleNamespace(
                market=SimpleNamespace(get_capital_flow=failing_em_flow),
                info=SimpleNamespace(),
            ),
            sentiment=SimpleNamespace(),
        )
        fake_ak = SimpleNamespace(stock_fund_flow_individual_ths=fake_ths_flow)

        cache = DailyLocalCache(tmp_path / "cache")
        client = ADataClient(cache=cache, min_interval_sec=0.0, adata_module=fake_adata, ak_module=fake_ak)

        # 1. 历史日期绝不触发实盘同花顺或东财外网
        hist_flows, hist_meta = client.get_money_flow_as_of(
            ["000001.SZ", "600519.SH"],
            as_of_date="2020-01-02",
            offline=False,
        )
        assert hist_flows == {}
        assert hist_meta["money_flow_fallback"] is True
        assert call_counts == {"em": 0, "ths_3d": 0, "ths_instant": 0}

        # 2. 当日在线：连续 2 次东财断连立即熔断，并通过 1 次同花顺 3日排行回填全部 3 只
        flows1, meta1 = client.get_money_flow_as_of(
            ["000001.SZ", "600519.SH", "300750.SZ"],
            as_of_date=today_dt,
            lookback_days=3,
        )
        assert call_counts["em"] == 2
        assert call_counts["ths_3d"] == 1
        assert flows1["000001.SZ"] == pytest.approx(235000000.0)
        assert flows1["600519.SH"] == pytest.approx(-45125000.0)
        assert flows1["300750.SZ"] == pytest.approx(8600.0)
        assert meta1["source"] == "ths_fund_flow"
        assert meta1["em_circuit_broken"] is True
        assert meta1["money_flow_fallback"] is False
        # 严禁从 3日累计值伪造每日数列，防止误触发 UMP 连续流出陷阱
        assert meta1["daily_series"]["600519.SH"] == []

        # 3. 同日再次查询新增股票 002594.SZ：命中熔断标记且复用已缓存全市场榜单，外部调用零增长
        flows2, meta2 = client.get_money_flow_as_of(
            ["600519.SH", "002594.SZ"],
            as_of_date=today_dt,
            lookback_days=3,
        )
        assert call_counts["em"] == 2
        assert call_counts["ths_3d"] == 1
        assert flows2["002594.SZ"] == pytest.approx(120000000.0)
        assert meta2["em_circuit_broken"] is True

        # 4. get_capital_flow 单股查询在东财熔断下走同花顺即时兜底并写入 Parquet 缓存
        df_cap1 = client.get_capital_flow("600519.SH", cache_date=today_dt)
        df_cap2 = client.get_capital_flow("600519.SH", cache_date=today_dt)
        assert not df_cap1.empty
        assert df_cap1.iloc[0]["stock_code"] == "600519"
        assert df_cap1.iloc[0]["main_net_inflow"] == pytest.approx(34500.0)
        assert df_cap1.iloc[0]["source"] == "ths_fund_flow_instant"
        assert len(df_cap2) == 1
        assert call_counts["ths_instant"] == 1

    def test_call_constituent_fn_dispatches_3xxxx_and_88xxxx(self) -> None:
        recorded = []

        def dual_fn(index_code: str | None = None, concept_code: str | None = None) -> pd.DataFrame:
            recorded.append((index_code, concept_code))
            return pd.DataFrame({"stock_code": ["600519"]})

        def idx_only_fn(index_code: str) -> pd.DataFrame:
            recorded.append((index_code, "IDX_ONLY"))
            return pd.DataFrame({"stock_code": ["000001"]})

        _call_constituent_fn(dual_fn, "302057")
        _call_constituent_fn(dual_fn, "886113")
        _call_constituent_fn(idx_only_fn, "886001")

        assert recorded[0] == (None, "302057")
        assert recorded[1] == ("886113", None)
        assert recorded[2] == ("886001", "IDX_ONLY")

    def test_benchmark_store_akshare_renamed_and_tx_fallback(self, tmp_path: Path) -> None:
        # 场景 A：新版 AkShare index_zh_hist_em
        fake_ak_em = SimpleNamespace(
            index_zh_hist_em=lambda symbol, period, start_date, end_date: pd.DataFrame(
                [
                    {
                        "日期": "2026-12-03",
                        "开盘": 4050.0,
                        "最高": 4070.0,
                        "最低": 4040.0,
                        "收盘": 4060.0,
                        "成交量": 1000000.0,
                        "成交额": 100000000.0,
                    }
                ]
            )
        )
        store_em = BenchmarkStore(tmp_path / "bm_em", min_interval_sec=0.0, ak_module=fake_ak_em)
        df_em = store_em._fetch_from_akshare("000300.SH", "2026-12-01", "2026-12-07")
        assert len(df_em) == 1
        assert df_em.iloc[0]["close"] == pytest.approx(4060.0)

        # 场景 B：东财限流异常时无缝切至腾讯 index_zh_daily_tx
        def broken_em(**kwargs: object) -> pd.DataFrame:
            raise ConnectionError("Push2RateLimitError")

        fake_ak_tx = SimpleNamespace(
            index_zh_hist_em=broken_em,
            index_zh_daily_tx=lambda symbol, start_date, end_date: pd.DataFrame(
                [
                    {
                        "date": "2026-12-04",
                        "open": 4085.0,
                        "close": 4005.79,
                        "high": 4090.0,
                        "low": 3992.0,
                        "volume": 20337280000.0,
                        # 同时携带腾讯特有的 turnover + amount 列，验证不会产生重名 amount 崩溃
                        "turnover": 0.0061,
                        "amount": 530202000000.0,
                    }
                ]
            ),
        )
        store_tx = BenchmarkStore(tmp_path / "bm_tx", min_interval_sec=0.0, ak_module=fake_ak_tx)
        df_tx = store_tx._fetch_from_akshare("000300.SH", "2026-12-01", "2026-12-07")
        assert len(df_tx) == 1
        assert df_tx.iloc[0]["close"] == pytest.approx(4005.79)
        assert df_tx.iloc[0]["amount"] == pytest.approx(530202000000.0)
        validate_kline_df(df_tx, allow_turnover_rate=False)
