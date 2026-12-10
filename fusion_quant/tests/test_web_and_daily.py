"""Phase 4 FastAPI 本地复盘看板与交易日历盘后一键闭环单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from scripts.run_daily import DailyRunConfig, check_is_trading_day, run_daily_pipeline
from src.ai_agent.llm_client import MockLLMClient
from src.backtest.benchmark import BenchmarkStore
from src.config import AppSettings
from src.data.normalizer import normalize_kline_df
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app


def _make_wave_bars(symbol: str, dates: List[str], base: float = 20.0, include_turnover: bool = True) -> pd.DataFrame:
    n = len(dates)
    x = np.arange(n, dtype=np.float64)
    closes = np.maximum(5.0, base + np.sin(x * 0.25) * 1.1 + x * 0.22)
    if n >= 92:
        # 在 hist_date=dts[90] 之前 5 日注入一次 +7% 爆发阳线以满足近 20 日单日涨幅 >= 5%
        closes[85] = closes[84] * 1.072
    opens = closes * 0.992
    highs = np.maximum(opens, closes) * 1.032
    lows = np.minimum(opens, closes) * 0.968
    vols = np.full(n, 1.5e7)
    amounts = vols * closes
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amounts,
            "turnover_rate": np.full(n, 6.2),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


def _seed_isolated_workspace(tmp_path: Path, universe_mode: str = "all") -> AppSettings:
    """在临时目录中构建完整隔离的数据仓（3 只样本股 120 交易日 + 沪深 300 基准）。"""
    settings = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        universe_mode=universe_mode,
    )
    settings.ensure_directories()

    dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=120)]
    frames = [
        _make_wave_bars("600519.SH", dts, base=100.0),
        _make_wave_bars("000333.SZ", dts, base=50.0),
        _make_wave_bars("300750.SZ", dts, base=80.0),
    ]
    p_store = ParquetDuckDBStore(settings.daily_bars_dir)
    p_store.upsert_daily_bars(pd.concat(frames, ignore_index=True))

    bm_df = _make_wave_bars("000300.SH", dts, base=4000.0, include_turnover=False)
    b_store = BenchmarkStore(settings.benchmarks_dir)
    b_store.save_bars(bm_df, symbol="000300.SH")
    return settings


class TestRunDailyPipeline:
    """测试交易日历门控与四阶段盘后一键闭环（--dry-run --mock-llm --force）。"""

    def test_weekend_skipped_without_force(self, tmp_path: Path) -> None:
        settings = _seed_isolated_workspace(tmp_path)
        # 2026-11-28 为周六
        is_td, reason = check_is_trading_day("2026-11-28", settings=settings, offline=True)
        assert is_td is False
        assert "周六" in reason

        res = run_daily_pipeline(
            settings=settings,
            config=DailyRunConfig(
                target_date="2026-11-28",
                force=False,
                offline=True,
                skip_sync=True,
                mock_llm=True,
                dry_run=True,
            ),
        )
        assert res["status"] == "skipped_non_trading_day"
        assert res["is_trading_day"] is False

    def test_end_to_end_daily_closed_loop_with_force_and_dry_run(self, tmp_path: Path) -> None:
        settings = _seed_isolated_workspace(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=120)]
        hist_date = dts[90]  # 留出 29 个后续交易日，确保 T+3/5/10/20 均可核算

        res = run_daily_pipeline(
            settings=settings,
            config=DailyRunConfig(
                target_date="2026-11-28",  # 周六 + force=True 放行
                as_of_date=hist_date,
                force=True,
                offline=True,
                skip_sync=True,
                top_n=3,
                ai_top_n=2,
                export_charts=1,
                mock_llm=True,
                dry_run=True,
                entry_mode="next_open",
            ),
            llm_client=MockLLMClient(),
        )

        assert res["status"] == "completed"
        assert res["step2_funnel"]["funnel_stats"]["top_n"] == 3
        assert len(res["step2_funnel"]["exported_charts"]) == 1
        assert res["step3_ai"]["evaluated_count"] == 2
        assert res["step3_ai"]["saved_db_count"] == 2
        assert res["step3_backtest"]["by_horizon"]["T+5"]["evaluated_count"] == 2
        assert res["step4_notify"]["dry_run"] is True
        assert Path(res["step4_notify"]["preview_markdown_path"]).exists()

    def test_default_main_board_blocks_chinext_in_daily_pipeline(self, tmp_path: Path) -> None:
        """验证默认 UNIVERSE_MODE=main_board 在盘后闭环 Stage 1 严格拦截历史残留创业板标的。"""
        settings = _seed_isolated_workspace(tmp_path, universe_mode="main_board")
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=120)]
        hist_date = dts[90]

        res = run_daily_pipeline(
            settings=settings,
            config=DailyRunConfig(
                target_date="2026-11-28",
                as_of_date=hist_date,
                force=True,
                offline=True,
                skip_sync=True,
                top_n=3,
                ai_top_n=2,
                export_charts=0,
                mock_llm=True,
                dry_run=True,
            ),
            llm_client=MockLLMClient(),
        )
        assert res["status"] == "completed"
        stats = res["step2_funnel"]["funnel_stats"]
        assert stats["universe_total"] == 3
        assert stats["stage1_board_rejected"] == 1
        assert stats["stage1_passed"] == 2
        assert stats["top_n"] == 2


class TestFastAPIDashboard:
    """测试 FastAPI 本地复盘看板全部接口、按需缠论出图与路径穿越防护。"""

    def test_dashboard_apis_on_demand_chart_and_security(self, tmp_path: Path) -> None:
        settings = _seed_isolated_workspace(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=120)]
        hist_date = dts[90]

        # 先通过盘后闭环产出本地数据（仅预导 1 张图，其余由看板按需生成）
        run_daily_pipeline(
            settings=settings,
            config=DailyRunConfig(
                target_date="2026-11-28",
                as_of_date=hist_date,
                force=True,
                offline=True,
                skip_sync=True,
                top_n=3,
                ai_top_n=2,
                export_charts=1,
                mock_llm=True,
                dry_run=True,
            ),
            llm_client=MockLLMClient(),
        )

        app = create_app(settings=settings)
        client = TestClient(app)

        # 1. 首页与健康检查
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "2 万元主板小资金进攻雷达" in r_idx.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # 2. 总览接口
        r_ov = client.get("/api/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["storage_summary"]["symbol_count"] == 3
        assert ov["benchmark_summary"]["rows"] == 120
        assert ov["sqlite_counts"]["recommendations_total"] == 2

        # 3. 候选列表接口（校验热榜与扫雷黄牌字段结构完整）
        r_cands = client.get("/api/candidates")
        assert r_cands.status_code == 200
        cands_payload = r_cands.json()
        assert cands_payload["count"] >= 2
        first_cand = cands_payload["items"][0]
        first_sym = first_cand["symbol"]
        assert "hot_rank" in first_cand
        assert "mine_risk_tier" in first_cand
        assert "mine_yellow_card" in first_cand

        # 4. 单股详情 + 按需生成未缓存标的的离线缠论 HTML 图
        r_detail = client.get(f"/api/stocks/{first_sym}", params={"as_of_date": hist_date})
        assert r_detail.status_code == 200
        detail = r_detail.json()
        assert detail["symbol"] == first_sym
        assert detail["ai_decision"] is not None
        assert detail["chart_url"] and detail["chart_url"].startswith("/charts/")

        # 验证未预导图的标的通过 /api/stocks/{symbol}/chart 自动按需生成 HTML
        r_chart_json = client.get("/api/stocks/300750.SZ/chart", params={"as_of_date": hist_date, "format": "json"})
        assert r_chart_json.status_code == 200
        chart_url = r_chart_json.json()["chart_url"]

        r_html = client.get(chart_url)
        assert r_html.status_code == 200
        assert "LightweightCharts" in r_html.text
        assert "unpkg.com" not in r_html.text

        # 5. 路径穿越与非法后缀防护
        assert client.get("/charts/..%2Fapp.db").status_code in (400, 404)
        assert client.get("/charts/app.db").status_code == 400

        # 6. 历史推荐短线与 Hybrid 混合两段式扣费回测双口径分组统计与逐笔明细
        for mode in ("next_open", "as_of_close"):
            r_bt = client.get("/api/backtest/summary", params={"entry_mode": mode})
            assert r_bt.status_code == 200
            bt = r_bt.json()
            assert bt["entry_mode"] == mode
            assert bt["by_horizon"]["T+5"]["evaluated_count"] == 2
            assert bt["by_trend_ride"]["evaluated_count"] == 2
            assert len(bt["by_ump_status"]) >= 1
            assert len(bt["by_final_rating"]) >= 1
            assert len(bt["by_prompt_hash"]) == 1

        r_recs = client.get("/api/backtest/records", params={"entry_mode": "next_open"})
        assert r_recs.status_code == 200
        recs_body = r_recs.json()
        assert recs_body["count"] == 8  # 2 只推荐 x 4 个持有期
        assert recs_body["trend_ride_count"] == 2
        assert len(recs_body["trend_ride_records"]) == 2


def test_market_intel_hot_enrichment_and_refresh_api(tmp_path: Path) -> None:
    """验证热股榜/飙升榜自动叠加涨跌幅与双榜/池内共振标记、独立刷新接口以及前端默认常驻结构。"""
    import json
    from unittest.mock import MagicMock

    from src.config import AppSettings
    from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
    from src.web.app import create_app

    data_dir = tmp_path / "data_store"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppSettings(
        data_store_dir=data_dir,
        daily_bars_dir=data_dir / "parquet",
        sqlite_path=data_dir / "app.db",
        charts_dir=data_dir / "charts",
        cache_dir=data_dir / "cache",
        portfolio_md_path=tmp_path / "portfolio.md",
        trade_log_md_path=tmp_path / "trade_log.md",
        fuyao_api_key="mock-key",
        llm_api_key="",
    )

    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    bars_df = pd.DataFrame(
        [
            {"symbol": "002197.SZ", "dt": pd.Timestamp("2026-12-08"), "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "volume": 1e6, "amount": 1e7, "turnover_rate": 0.05},
            {"symbol": "002197.SZ", "dt": pd.Timestamp("2026-12-09"), "open": 10.1, "high": 11.0, "low": 10.0, "close": 11.0, "volume": 2e6, "amount": 2.1e7, "turnover_rate": 0.11},
            {"symbol": "000158.SZ", "dt": pd.Timestamp("2026-12-08"), "open": 20.0, "high": 20.5, "low": 19.8, "close": 20.0, "volume": 1e6, "amount": 2e7, "turnover_rate": 0.06},
            {"symbol": "000158.SZ", "dt": pd.Timestamp("2026-12-09"), "open": 20.0, "high": 20.8, "low": 19.9, "close": 20.6, "volume": 1.2e6, "amount": 2.4e7, "turnover_rate": 0.07},
        ]
    )
    pstore.upsert_daily_bars(bars_df)

    app_store = AppSQLiteStore(cfg.sqlite_path)
    app_store.replace_watchlist([{"symbol": "002197.SZ", "name": "证通电子", "note": "双榜观察"}])

    # 预写 top20_candidates.json（含 V2 候选、热股榜、飙升榜）
    (data_dir / "top20_candidates.json").write_text(
        json.dumps(
            {
                "as_of_date": "2026-12-09",
                "candidates": [{"symbol": "002197.SZ", "name": "证通电子", "rank": 1, "latest_close": 11.0}],
                "hot_stocks_top10": [
                    {"symbol": "000158.SZ", "name": "常山北明", "rank": 1, "heat": 6000000.0},
                    {"symbol": "002197.SZ", "name": "证通电子", "rank": 2, "heat": 3370000.0},
                ],
                "skyrocket_stocks_top10": [
                    {"symbol": "002197.SZ", "name": "证通电子", "rank": 1, "heat": 389000.0},
                ],
                "hot_list_fallback": False,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    mock_fuyao = MagicMock()
    mock_fuyao.fetch_hot_stock_signals_as_of.return_value = (
        {},
        {
            "hot_top10": [{"symbol": "002197.SZ", "name": "证通电子", "rank": 1, "heat": 5000000.0}],
            "skyrocket_top10": [{"symbol": "002197.SZ", "name": "证通电子", "rank": 1, "heat": 450000.0}],
            "hot_list_fallback": False,
        },
    )

    app = create_app(settings=cfg)
    app.state.dashboard_service._ctx._fuyao_override = mock_fuyao

    with TestClient(app) as client:
        # 1. 前端主页默认常驻展开热点区，漏斗抽屉默认折叠
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert '<div id="market-intel-body" class="market-intel-body">' in r_index.text
        assert 'id="btn-refresh-hot-lists"' in r_index.text
        assert 'id="funnel-drawer-block" class="intel-block intel-block-compact" style="display:none;"' in r_index.text

        # 2. /api/overview 自动拼接涨跌幅、涨停、双榜共振、V2 与自选标记
        r_ov = client.get("/api/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["dual_hot_count"] == 1
        hot_by_sym = {x["symbol"]: x for x in ov["hot_stocks_top10"]}
        zt = hot_by_sym["002197.SZ"]
        assert zt["latest_close"] == 11.0
        assert zt["pct_chg_1d"] == 10.0
        assert zt["is_limit_up"] is True
        assert zt["is_dual_hot"] is True
        assert zt["in_v2_top20"] is True
        assert zt["in_watchlist"] is True

        cs = hot_by_sym["000158.SZ"]
        assert cs["pct_chg_1d"] == 3.0
        assert cs["is_limit_up"] is False
        assert cs["is_dual_hot"] is False

        # 3. POST /api/market-intel/refresh-hot 独立刷新热榜并回写 top20_candidates.json
        r_ref = client.post("/api/market-intel/refresh-hot", json={"as_of_date": "2026-12-09", "force_refresh": True})
        assert r_ref.status_code == 200
        ref = r_ref.json()
        assert ref["status"] == "ok"
        assert ref["dual_hot_count"] == 1
        assert ref["hot_stocks_top10"][0]["symbol"] == "002197.SZ"
        assert ref["hot_stocks_top10"][0]["is_limit_up"] is True

        saved_top = json.loads((data_dir / "top20_candidates.json").read_text(encoding="utf-8"))
        assert len(saved_top["hot_stocks_top10"]) == 1
        assert saved_top["hot_stocks_top10"][0]["symbol"] == "002197.SZ"
