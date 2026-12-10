"""主线 Top 20 历史频次归档/分层自证回测与控制台我的自选 API 专项单元测试。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.repository import RecommendationRepository
from src.backtest.top20_evaluator import evaluate_funnel_top20
from src.config import AppSettings
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.web.app import create_app


def _make_daily_bars(symbol: str, dates: list[str], closes: list[float]) -> pd.DataFrame:
    """构造测试用日 K 线 DataFrame（含涨跌幅、振幅与换手率）。"""
    rows = []
    for dt, c in zip(dates, closes):
        rows.append(
            {
                "symbol": symbol,
                "dt": pd.Timestamp(dt),
                "open": round(c * 0.995, 2),
                "high": round(c * 1.03, 2),
                "low": round(c * 0.985, 2),
                "close": round(c, 2),
                "volume": 5_000_000.0,
                "amount": round(c * 5_000_000.0, 2),
                "turnover_rate": 0.08,
            }
        )
    return pd.DataFrame(rows)


def _make_settings(tmp_path: Path) -> AppSettings:
    """构造完全隔离于 tmp_path 的 AppSettings。"""
    data_dir = tmp_path / "data_store"
    data_dir.mkdir(parents=True, exist_ok=True)
    return AppSettings(
        data_store_dir=data_dir,
        daily_bars_dir=data_dir / "parquet",
        sqlite_path=data_dir / "app.db",
        charts_dir=data_dir / "charts",
        cache_dir=data_dir / "cache",
        portfolio_md_path=tmp_path / "portfolio.md",
        trade_log_md_path=tmp_path / "trade_log.md",
        fuyao_api_key="",
        llm_api_key="",
    )


def test_watchlist_store_replace_delete_and_api(tmp_path: Path) -> None:
    """验证 SQLite 自选池替换/删除保序以及 /api/watchlist 增删查端点。"""
    cfg = _make_settings(tmp_path)
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    dates = ["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"]
    pstore.upsert_daily_bars(_make_daily_bars("600584.SH", dates, [50.0, 51.0, 52.5, 57.8, 59.5]))
    pstore.upsert_daily_bars(_make_daily_bars("600487.SH", dates, [34.0, 34.6, 38.1, 41.9, 41.5]))

    app_store = AppSQLiteStore(cfg.sqlite_path)
    cnt = app_store.replace_watchlist(
        [
            {"symbol": "600584", "name": "长电科技", "note": "#1 核心"},
            {"symbol": "600487", "name": "亨通光电", "note": "#2 光网"},
        ]
    )
    assert cnt == 2
    ordered = app_store.list_watchlist(order_by="added_at")
    assert [x["symbol"] for x in ordered] == ["600584.SH", "600487.SH"]

    app = create_app(settings=cfg)
    client = TestClient(app)

    r_get = client.get("/api/watchlist")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["count"] == 2
    assert body["items"][0]["symbol"] == "600584.SH"
    assert body["items"][0]["latest_close"] == 59.5
    assert body["items"][0]["planned_shares"] > 0

    r_add = client.post("/api/watchlist", json={"symbol": "002156", "name": "通富微电", "note": "封测"})
    assert r_add.status_code == 200
    assert r_add.json()["count"] == 3
    assert r_add.json()["added_symbol"] == "002156.SZ"

    r_del = client.delete("/api/watchlist/002156.SZ")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True
    assert r_del.json()["count"] == 2


def test_top20_history_zero_peeking_appearance_and_preserve_online(tmp_path: Path) -> None:
    """验证 Top 20 历史落库保护在线记录，且频次统计严格零未来函数、准确计算排名爬坡。"""
    cfg = _make_settings(tmp_path)
    repo = RecommendationRepository(cfg.sqlite_path)

    # 1. 在线落库 11/28 与 12/01，再写入未来日 12/02 验证 12/01 统计不偷看 12/02
    repo.save_funnel_top20_snapshot(
        "2026-11-28",
        [
            {"symbol": "600584.SH", "name": "长电科技", "rank": 10, "final_score": 76.0, "latest_close": 52.0, "bias_ma5_pct": 5.0},
            {"symbol": "600487.SH", "name": "亨通光电", "rank": 5, "final_score": 80.0, "latest_close": 38.0, "bias_ma5_pct": 6.0},
        ],
        is_offline_backfill=False,
    )
    # 离线回补尝试覆盖已有在线日应被 preserve_online 拦截
    skipped = repo.save_funnel_top20_snapshot(
        "2026-11-28",
        [{"symbol": "000001.SZ", "name": "占位股", "rank": 1, "final_score": 99.0, "latest_close": 10.0}],
        is_offline_backfill=True,
        preserve_online=True,
    )
    assert skipped == 0

    repo.save_funnel_top20_snapshot(
        "2026-12-01",
        [
            {"symbol": "600584.SH", "name": "长电科技", "rank": 2, "final_score": 88.0, "latest_close": 59.5, "bias_ma5_pct": 7.5},
            {"symbol": "002436.SZ", "name": "兴森科技", "rank": 8, "final_score": 74.0, "latest_close": 30.5, "bias_ma5_pct": 14.2},
        ],
        is_offline_backfill=False,
    )
    repo.save_funnel_top20_snapshot(
        "2026-12-02",
        [
            {"symbol": "600584.SH", "name": "长电科技", "rank": 1, "final_score": 92.0, "latest_close": 61.0, "bias_ma5_pct": 9.5},
        ],
        is_offline_backfill=False,
    )

    stats_1201 = repo.compute_top20_appearance_stats("2026-12-01", short_window=10, long_window=20)
    st_cd = stats_1201["600584.SH"]
    # 严格零未来函数：12/01 时仅出现 2 次（11/28 与 12/01），绝不含 12/02
    assert st_cd["appear_10d"] == 2
    assert st_cd["appear_20d"] == 2
    assert st_cd["freq_tier"] == "golden"
    assert st_cd["prev_rank"] == 10
    assert st_cd["rank_delta"] == 8  # #10 -> #2 爬升 8 位
    assert st_cd["consecutive_days"] == 2
    assert len(st_cd["history_trail"]) == 2

    st_xs = stats_1201["002436.SZ"]
    assert st_xs["appear_10d"] == 1
    assert st_xs["freq_tier"] == "first"


def test_top20_evaluator_and_api_endpoint(tmp_path: Path) -> None:
    """验证主线 Top 20 频次分层回测与 /api/backtest/top20 端点完整输出。"""
    cfg = _make_settings(tmp_path)
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bstore = BenchmarkStore.from_settings(cfg)
    repo = RecommendationRepository(cfg.sqlite_path)

    dates = [
        "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16",
        "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23",
    ]
    # 强势主升股 600584.SH 连续走高触发 Hybrid 阶段二
    pstore.upsert_daily_bars(
        _make_daily_bars("600584.SH", dates, [40.0, 41.5, 43.0, 46.0, 49.0, 52.0, 55.0, 56.5, 55.5, 58.0])
    )
    # 普通冲高回落股 600487.SH
    pstore.upsert_daily_bars(
        _make_daily_bars("600487.SH", dates, [30.0, 30.8, 30.2, 29.0, 28.0, 27.8, 28.1, 28.0, 27.9, 28.0])
    )
    # 写入沪深 300 基准
    bstore.save_bars(
        pd.DataFrame(
            {
                "dt": [pd.Timestamp(d) for d in dates],
                "open": [4000.0 + i * 5 for i in range(len(dates))],
                "high": [4020.0 + i * 5 for i in range(len(dates))],
                "low": [3990.0 + i * 5 for i in range(len(dates))],
                "close": [4010.0 + i * 5 for i in range(len(dates))],
            }
        ),
        DEFAULT_BENCHMARK_SYMBOL,
    )

    repo.save_funnel_top20_snapshot(
        "2026-11-11",
        [
            {"symbol": "600584.SH", "name": "长电科技", "rank": 8, "final_score": 78.0, "latest_close": 41.5, "bias_ma5_pct": 5.5},
            {"symbol": "600487.SH", "name": "亨通光电", "rank": 3, "final_score": 82.0, "latest_close": 30.8, "bias_ma5_pct": 14.0},
        ],
    )
    repo.save_funnel_top20_snapshot(
        "2026-11-12",
        [
            {"symbol": "600584.SH", "name": "长电科技", "rank": 2, "final_score": 88.0, "latest_close": 43.0, "bias_ma5_pct": 6.5},
        ],
    )

    report = evaluate_funnel_top20(
        settings=cfg,
        repository=repo,
        parquet_store=pstore,
        benchmark_store=bstore,
        entry_mode="next_open",
        window_days=20,
    )
    assert report["status"] == "ok"
    assert report["total_signals"] == 3
    by_freq = {r["group_key"]: r for r in report["by_freq_tier"]}
    assert by_freq["first"]["hybrid"]["evaluated_count"] == 2
    assert by_freq["golden"]["hybrid"]["evaluated_count"] == 1
    assert by_freq["golden"]["hybrid"]["avg_return_pct"] > 0.0
    assert len(report["recurring_leaders"]) == 1
    assert report["recurring_leaders"][0]["symbol"] == "600584.SH"

    app = create_app(settings=cfg)
    client = TestClient(app)
    resp = client.get("/api/backtest/top20?entry_mode=next_open&window_days=20")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert len(payload["by_freq_tier"]) == 3
    assert len(payload["by_rank_bucket"]) == 3
    assert len(payload["by_bias_bucket"]) == 3


def test_watchlist_auto_resolves_chinese_name_on_add_and_backfills_legacy(tmp_path: Path) -> None:
    """验证手动仅凭代码添加自选股时自动补全中文名称，且历史代码占位记录在读取时自动回填名称。"""
    cfg = _make_settings(tmp_path)
    # 写入全市场股票代码表缓存
    stock_list_dir = cfg.cache_dir / "fuyao" / "2026-12-09"
    stock_list_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"symbol": "000066.SZ", "name": "中国长城"},
            {"symbol": "600584.SH", "name": "长电科技"},
        ]
    ).to_parquet(stock_list_dir / "stock_list.parquet", index=False)

    # 预置一条历史“代码当名称”的遗留自选股记录
    app_store = AppSQLiteStore(cfg.sqlite_path)
    app_store.replace_watchlist(
        [
            {"symbol": "000066.SZ", "name": "000066.SZ", "note": "自主可控"},
        ]
    )

    app = create_app(settings=cfg)
    client = TestClient(app)

    # 1. GET /api/watchlist 应自动解析并回填中文名，同时保留原备注
    r_get = client.get("/api/watchlist")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["count"] == 1
    assert body["items"][0]["symbol"] == "000066.SZ"
    assert body["items"][0]["name"] == "中国长城"
    assert body["items"][0]["note"] == "自主可控"

    # 验证 SQLite 已持久回填中文名称
    stored = app_store.list_watchlist(order_by="added_at")
    assert stored[0]["name"] == "中国长城"
    assert stored[0]["note"] == "自主可控"

    # 2. 手动仅输入 6 位代码（不传 name）添加自选股，应自动补全中文名称并返回 added_name
    r_add = client.post("/api/watchlist", json={"symbol": "600584", "note": "封测龙头"})
    assert r_add.status_code == 200
    add_body = r_add.json()
    assert add_body["added_symbol"] == "600584.SH"
    assert add_body["added_name"] == "长电科技"
    by_sym = {x["symbol"]: x for x in add_body["items"]}
    assert by_sym["600584.SH"]["name"] == "长电科技"
    assert by_sym["600584.SH"]["note"] == "封测龙头"
