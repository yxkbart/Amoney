"""单股全市场上下文补全单元测试：验证非 Top 20 标的在单股详情、体检及名称解析中与全市场口径一致。"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.ai_agent.bridge import _build_fallback_candidate_from_parquet
from src.config import AppSettings
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.momentum import compute_cross_section_momentum
from src.mcp_server import FusionQuantMcpAdapter
from src.web.service import DashboardService


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造完全离线隔离的测试配置。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 空档案\n", encoding="utf-8")
    tl.write_text("# 空日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
    )
    cfg.ensure_directories()
    return cfg


def _build_bars(
    symbol: str,
    dates: List[str],
    *,
    base_price: float,
    daily_step: float,
    last_3_pcts: List[float] | None = None,
    volume: float = 5_000_000.0,
    last_volume: float | None = None,
    turnover_rate: float = 0.0,
) -> pd.DataFrame:
    """构造指定长度的标准 9 列日线 DataFrame。"""
    rows = []
    px = base_price
    n = len(dates)
    for i, dt_s in enumerate(dates):
        if last_3_pcts and i >= n - len(last_3_pcts):
            pct = last_3_pcts[i - (n - len(last_3_pcts))]
            px = round(px * (1.0 + pct), 2)
        else:
            px = round(max(2.0, px * (1.0 + daily_step)), 2)
        vol = float(last_volume if (last_volume is not None and i == n - 1) else volume)
        rows.append(
            {
                "symbol": symbol,
                "dt": pd.Timestamp(dt_s),
                "open": round(px * 0.99, 2),
                "high": round(px * 1.01, 2),
                "low": round(px * 0.985, 2),
                "close": px,
                "volume": vol,
                "amount": round(px * vol, 2),
                "turnover_rate": turnover_rate,
            }
        )
    return pd.DataFrame(rows)


class TestSingleStockContextResolution:
    """验证单只非 Top 20 标的在详情、体检与 MCP 诊断中自动补全横截面 RPS、主线概念、换手率、热榜与中文名称。"""

    def test_non_top20_stock_gets_full_cross_section_and_cache_context(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=70)]
        latest_dt = dates[-1]
        prior_dt = dates[-2]

        # 1. 写入 35 只背景股（确保 >= v2_min_cross_section_size=30）+ 1 只不在 Top 20 的 3 连板主线标的 002268.SZ
        frames = []
        for idx in range(35):
            sym = f"600{idx + 100:03d}.SH"
            frames.append(
                _build_bars(
                    sym,
                    dates,
                    base_price=12.0 + idx * 0.2,
                    daily_step=0.0005 * ((idx % 5) - 2),
                    volume=4_000_000.0,
                    turnover_rate=0.0,
                )
            )
        # 002268.SZ：前期震荡下行后末尾 3 连板暴拉，且 Parquet 换手率为 0 需通过流通股本反推约 19.2%
        frames.append(
            _build_bars(
                "002268.SZ",
                dates,
                base_price=14.0,
                daily_step=-0.002,
                last_3_pcts=[0.10, 0.10, 0.0999],
                volume=10_000_000.0,
                last_volume=160_000_000.0,
                turnover_rate=0.0,
            )
        )
        all_df = pd.concat(frames, ignore_index=True)
        store = ParquetDuckDBStore(cfg.daily_bars_dir)
        store.upsert_daily_bars(all_df)

        # 校验轻量 DuckDB 横截面 RPS 与全量 compute_cross_section_momentum 完全一致
        mom_full = compute_cross_section_momentum(all_df, as_of_date=latest_dt, scoring_mode="v2_trend")
        rps_info = store.compute_single_stock_cross_section_rps("002268.SZ", as_of_date=latest_dt)
        assert rps_info["cross_section_size"] == 36
        assert rps_info["rps_5"] == pytest.approx(float(mom_full.loc["002268.SZ", "rps_5"]), abs=0.02)
        assert rps_info["rps_20"] == pytest.approx(float(mom_full.loc["002268.SZ", "rps_20"]), abs=0.02)
        assert rps_info["rps_60"] == pytest.approx(float(mom_full.loc["002268.SZ", "rps_60"]), abs=0.02)
        assert rps_info["rps_20"] > 90.0

        # 2. 写入当日按日本地缓存：代码表名称、Top 15 主线概念、同花顺热榜、流通股本与近 3 日主力资金流
        cache = DailyLocalCache(cfg.cache_dir)
        cache.set_dataframe(
            "fuyao",
            "stock_list",
            pd.DataFrame([{"symbol": "002268.SZ", "name": "电科网安"}]),
            cache_date=latest_dt,
        )
        cache.set_json(
            "adata",
            "hot_concepts_top15",
            {
                "as_of_date": latest_dt,
                "top_concepts": [{"index_code": "885966", "name": "跨境支付(CIPS)", "ret_5d_pct": 4.12}],
                "symbol_concepts": {"002268.SZ": ["跨境支付(CIPS)", "量子科技"]},
                "concept_constituents": {"跨境支付(CIPS)": ["002268.SZ"]},
            },
            cache_date=latest_dt,
        )
        cache.set_json(
            "fuyao",
            "hot_stock_signals",
            {
                "as_of_date": latest_dt,
                "hot_count": 30,
                "skyrocket_count": 10,
                "signals": {
                    "002268.SZ": {
                        "hot_rank": 28,
                        "skyrocket_rank": None,
                        "rank_change": 3,
                        "is_new_hot": False,
                        "is_skyrocket": True,
                    }
                },
            },
            cache_date=latest_dt,
        )
        cache.set_dataframe(
            "adata",
            "float_shares_map",
            pd.DataFrame([{"symbol": "002268.SZ", "float_shares": 830_000_000.0}]),
            cache_date=latest_dt,
        )
        cache.set_json(
            "adata",
            "capital_flow_3d_002268",
            {
                "as_of_date": latest_dt,
                "net_inflow_sum": 125_000_000.0,
                "daily_net_inflows": [15_000_000.0, 30_000_000.0, 80_000_000.0],
                "source": "eastmoney",
            },
            cache_date=latest_dt,
        )

        # 3. 验证 DashboardService.get_stock_detail（002268.SZ 不在 top20_candidates.json 中）
        svc = DashboardService(settings=cfg)
        detail = svc.get_stock_detail("002268.SZ")
        assert detail["name"] == "电科网安"
        assert detail["main_concept"] == "跨境支付(CIPS)"
        assert detail["matched_concepts"] == ["跨境支付(CIPS)", "量子科技"]
        assert detail["rps_5"] == pytest.approx(rps_info["rps_5"], abs=0.02)
        assert detail["rps_20"] == pytest.approx(rps_info["rps_20"], abs=0.02)
        assert detail["rps_60"] == pytest.approx(rps_info["rps_60"], abs=0.02)
        assert detail["hot_rank"] == 28
        assert detail["is_skyrocket"] is True
        assert detail["main_net_inflow_3d"] == pytest.approx(125_000_000.0)
        assert detail["main_net_inflow_daily_3d"] == [15_000_000.0, 30_000_000.0, 80_000_000.0]
        assert detail["factors"]["latest_turnover"] == pytest.approx(160_000_000.0 / 830_000_000.0, abs=1e-4)
        assert detail["v2_trend_qualified"] is False
        assert any("14%" in r for r in detail["v2_reject_reasons"])
        assert any("8.0%" in r or "乖离" in r for r in detail["v2_reject_reasons"])

        # 4. 验证离线 MCP analyze_stock_quant（同样走 run_stock_checkup(refresh=False)）一致
        adapter = FusionQuantMcpAdapter(settings=cfg, service=svc)
        chk = adapter.analyze_stock_quant("002268.SZ", refresh=False, include_mine=False)
        assert chk["name"] == "电科网安"
        assert chk["main_concept"] == "跨境支付(CIPS)"
        assert chk["rps_60"] == pytest.approx(rps_info["rps_60"], abs=0.02)
        assert chk["factors"]["rps_20"] == pytest.approx(rps_info["rps_20"], abs=0.02)
        assert chk["factors"]["latest_turnover"] == pytest.approx(160_000_000.0 / 830_000_000.0, abs=1e-4)
        assert any("14%" in r for r in chk["v2_reject_reasons"])
        assert any("换手" in w for w in chk["fact_check"]["warnings"])

        # 4B. 验证离线图标题带中文名称 + bridge parquet 兜底同样补全上下文
        chart_path = svc.ensure_stock_chart("002268.SZ", as_of_date=latest_dt, force_rebuild=True)
        assert "电科网安" in chart_path.read_text(encoding="utf-8")

        fb_cand = _build_fallback_candidate_from_parquet("002268.SZ", latest_dt, store, settings=cfg)
        assert fb_cand is not None
        assert fb_cand["name"] == "电科网安"
        assert fb_cand["main_concept"] == "跨境支付(CIPS)"
        assert fb_cand["rps_20"] == pytest.approx(rps_info["rps_20"], abs=0.02)
        assert fb_cand["main_net_inflow_3d"] == pytest.approx(125_000_000.0)

        # 5. 防未来函数：查询昨日 prior_dt 详情时，严禁泄漏 latest_dt 的主线概念与热榜信号
        detail_prior = svc.get_stock_detail("002268.SZ", as_of_date=prior_dt)
        assert detail_prior["main_concept"] == "非主线"
        assert detail_prior["matched_concepts"] == []
        assert detail_prior["hot_rank"] is None
        assert detail_prior["main_net_inflow_3d"] == 0.0

        # 6. 验证 Parquet 更新后，横截面缓存自动失效重算
        extra_bars = _build_bars(
            "002268.SZ",
            [dates[-1]],
            base_price=30.0,
            daily_step=0.0,
            volume=180_000_000.0,
            turnover_rate=0.0,
        )
        store.upsert_daily_bars(extra_bars)
        rps_after = store.compute_single_stock_cross_section_rps("002268.SZ", as_of_date=latest_dt)
        assert rps_after["rps_60"] >= rps_info["rps_60"]

    def test_single_stock_parquet_fallback_stays_50_without_cross_section_error(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=70)]
        df = _build_bars("600519.SH", dates, base_price=50.0, daily_step=0.002, turnover_rate=3.8)
        store = ParquetDuckDBStore(cfg.daily_bars_dir)
        store.upsert_daily_bars(df)

        svc = DashboardService(settings=cfg)
        detail = svc.get_stock_detail("600519.SH")
        assert detail["rps_5"] == 50.0
        assert detail["rps_20"] == 50.0
        assert detail["rps_60"] == 50.0
        assert detail["main_concept"] == "非主线"
