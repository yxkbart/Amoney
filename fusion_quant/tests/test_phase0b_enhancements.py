"""Phase 0b 回归测试套件：回测合并端点防双扫、离线图 AI 决策指纹精准重建与 open_gap 可选配置（100% 离线隔离）。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    UMPVerdict,
)
from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, SmallCapRiskConfig
from src.czsc_engine.chart import (
    compute_ai_decision_fingerprint,
    read_chart_ai_fingerprint,
)
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    """构造完全隔离的离线配置，不读本地 .env，不触碰真实实盘档案。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 空测试档案\n", encoding="utf-8")
    tl.write_text("# 空交易日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        **overrides,
    )
    cfg.ensure_directories()
    return cfg


def _make_kline_df(symbol: str, dates: List[str], closes: List[float], opens: List[float] | None = None) -> pd.DataFrame:
    """构造标准 9 列日线 DataFrame。"""
    rows = []
    for idx, (dt_s, c) in enumerate(zip(dates, closes)):
        o = opens[idx] if opens is not None else round(c * 0.99, 2)
        hi = round(max(o, c) * 1.02, 2)
        lo = round(min(o, c) * 0.98, 2)
        rows.append(
            {
                "symbol": symbol,
                "dt": pd.Timestamp(dt_s),
                "open": float(o),
                "high": float(hi),
                "low": float(lo),
                "close": float(c),
                "volume": 2_000_000.0,
                "amount": float(c) * 2_000_000.0,
                "turnover_rate": 4.2,
            }
        )
    return pd.DataFrame(rows)


def _make_ai_record(
    *,
    symbol: str = "600487.SH",
    as_of_date: str = "2026-10-20",
    ref_close: float = 36.0,
    support: float = 35.0,
    resistance: float = 40.0,
    stop_loss: float = 34.2,
    is_mock: bool = False,
) -> AIDecisionRecord:
    """构造可直接入库 SQLite 的 AI 决策记录。"""
    dash = DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": f"支撑 {support} / 止损 {stop_loss} 测试结论",
            "rating": "强烈看多",
            "ai_score": 86.0,
            "catalysts": ["主线催化"],
            "risk_alerts": ["严守硬止损"],
            "key_levels": {
                "support_price": support,
                "resistance_price": resistance,
                "stop_loss_price": stop_loss,
            },
            "t1_plan": {
                "entry_mode": "breakout_follow",
                "position_ratio": 1.0,
                "planned_shares": 500,
                "capital_utilization_pct": 0.9,
                "trigger_condition": f"回踩 {support} 不破且放量转强介入。",
                "invalid_condition": f"跌破 {stop_loss} 放弃。",
                "hard_stop_price": stop_loss,
                "trailing_stop_rule": "Hybrid 混合两段式止盈止损。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "仓位校验", "status": "pass", "detail": "单票满仓"},
                {"item": "风控校验", "status": "pass", "detail": "无陷阱"},
            ],
            "news_digest": "无利空公告。",
        }
    )
    verdict = UMPVerdict(
        status="pass",
        original_rating="强烈看多",
        final_rating="强烈看多",
        hits=[],
        summary="审查通过",
    )
    return AIDecisionRecord(
        run_id="run-phase0b",
        as_of_date=as_of_date,
        symbol=symbol,
        stock_name="亨通光电",
        ref_close_price=ref_close,
        quant_score=85.0,
        llm_rating="强烈看多",
        final_rating="强烈看多",
        ai_score=86.0,
        ump_verdict=verdict,
        dashboard=dash,
        news_status="empty",
        news_count=0,
        model_name="antigravity-gemini",
        prompt_version="aggressive_t1_v2.2",
        prompt_hash="hash_phase0b_test",
        is_mock=is_mock,
        created_at=f"{as_of_date}T18:00:00+08:00",
    )


class TestBacktestMergedReportEndpoint:
    """回归测试 B1：/api/backtest/report 单次扫描合并返回 summary+records，旧端点保持兼容。"""

    def test_merged_report_scans_once_and_preserves_legacy_endpoints(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = _make_isolated_settings(tmp_path)
        calls: List[Dict[str, Any]] = []

        def _fake_evaluate(**kwargs: Any) -> Dict[str, Any]:
            calls.append(dict(kwargs))
            return {
                "entry_mode": kwargs.get("entry_mode", "next_open"),
                "horizons": [1, 2, 3, 5],
                "benchmark_symbol": "000300.SH",
                "small_cap_risk": cfg.small_cap_risk.model_dump(),
                "recommendation_count": 2,
                "by_horizon": {"T+1": {"evaluated_count": 2, "total_records": 2}},
                "by_trend_ride": {"evaluated_count": 2, "skipped_open_gap_count": 0, "open_gap_range_pct": None},
                "by_ump_status": {},
                "by_final_rating": {},
                "by_prompt_hash": {},
                "details": [{"symbol": "600487.SH", "horizon_days": 1, "status": "evaluated"}],
                "trend_ride_details": [{"symbol": "600487.SH", "status": "evaluated"}],
            }

        monkeypatch.setattr("src.web.service.evaluate_recommendations", _fake_evaluate)
        app = create_app(settings=cfg)
        client = TestClient(app)

        # 1. 新合并端点严格仅调用一次 evaluate_recommendations
        resp = client.get("/api/backtest/report?entry_mode=next_open&include_mock=false&as_of_date=2026-10-20")
        assert resp.status_code == 200
        body = resp.json()
        assert len(calls) == 1
        assert calls[0]["include_mock"] is False
        assert calls[0]["as_of_date"] == "2026-10-20"
        assert "summary" in body and "records" in body
        assert body["summary"]["recommendation_count"] == 2
        assert body["records"]["count"] == 1
        assert body["records"]["trend_ride_count"] == 1

        # 2. 非法口径返回 400
        bad = client.get("/api/backtest/report?entry_mode=bad_mode")
        assert bad.status_code == 400

        # 3. 既有端点仍向后兼容且结构与合并端点一致
        r_sum = client.get("/api/backtest/summary?entry_mode=next_open&include_mock=false&as_of_date=2026-10-20")
        r_rec = client.get("/api/backtest/records?entry_mode=next_open&include_mock=false&as_of_date=2026-10-20")
        assert r_sum.status_code == 200 and r_rec.status_code == 200
        assert r_sum.json() == body["summary"]
        assert r_rec.json() == body["records"]

    def test_frontend_load_backtest_uses_single_merged_endpoint(self) -> None:
        static_dir = PROJECT_ROOT / "src" / "web" / "static"
        js_files = [static_dir / "app.js"] + sorted((static_dir / "js").glob("*.js"))
        text = "\n".join(f.read_text(encoding="utf-8") for f in js_files)
        assert "/api/backtest/report?" in text
        assert "/api/backtest/summary?" not in text
        assert "/api/backtest/records?" not in text

        node_bin = shutil.which("node")
        assert node_bin is not None
        for js_file in js_files:
            chk = subprocess.run(
                [node_bin, "--input-type=module", "--check"],
                input=js_file.read_text(encoding="utf-8"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert chk.returncode == 0, f"{js_file.name}: {chk.stderr}"


class TestChartAiDecisionFingerprintRebuild:
    """回归测试 B2：离线图按 AI 决策指纹自动重建（覆盖 CLI 二次改价导入场景）。"""

    def test_chart_rebuilds_on_cli_decision_insert_and_price_update(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = _make_isolated_settings(tmp_path)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-10", periods=45)]
        closes = [round(30.0 + i * 0.15 + np.sin(i * 0.6) * 0.8, 2) for i in range(45)]
        df = _make_kline_df("600487.SH", dates, closes)

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        p_store.upsert_daily_bars(df)
        repo = RecommendationRepository(cfg.sqlite_path)
        svc = DashboardService(settings=cfg)

        export_calls = 0
        from src.czsc_engine import chart as chart_mod

        orig_export = chart_mod.export_czsc_chart_html

        def _counting_export(*args: Any, **kwargs: Any) -> Path:
            nonlocal export_calls
            export_calls += 1
            return orig_export(*args, **kwargs)

        monkeypatch.setattr("src.web.service.export_czsc_chart_html", _counting_export)

        latest_dt = dates[-1]
        # 1. 无 AI 决策首次建图 -> 写入 none 指纹；第二次命中缓存不重建
        p1 = svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 1
        assert read_chart_ai_fingerprint(p1) == "none"

        svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 1

        # 向下兼容校验：模拟老图缺失指纹注释但仍无 AI 决策时不触发无意义重建
        p1.write_text(p1.read_text(encoding="utf-8").replace("<!-- fusion_ai_fingerprint:none -->", ""), encoding="utf-8")
        assert read_chart_ai_fingerprint(p1) is None
        svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 1

        # 2. 模拟 CLI 直接往 SQLite 写入首次 AI 决策 -> 指纹变化触发自动重建
        rec1 = _make_ai_record(symbol="600487.SH", as_of_date=latest_dt, ref_close=closes[-1], support=35.0, stop_loss=33.5)
        repo.save_recommendations([rec1])
        p2 = svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 2
        fp1 = read_chart_ai_fingerprint(p2)
        assert fp1 is not None and fp1 != "none"

        # 同决策再次打开 -> 命中指纹缓存不重建
        svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 2

        # 3. 模拟同日 CLI 改价二次导入（支撑 35.0 -> 36.2，止损 33.5 -> 34.4）-> 指纹变化再次自动重建
        rec2 = _make_ai_record(symbol="600487.SH", as_of_date=latest_dt, ref_close=closes[-1], support=36.2, stop_loss=34.4)
        repo.save_recommendations([rec2])
        p3 = svc.ensure_stock_chart("600487.SH", as_of_date=latest_dt)
        assert export_calls == 3
        fp2 = read_chart_ai_fingerprint(p3)
        assert fp2 is not None and fp2 != fp1
        assert "36.2" in p3.read_text(encoding="utf-8")

        # 4. 校验独立指纹函数稳定性
        assert compute_ai_decision_fingerprint(None) == "none"
        assert compute_ai_decision_fingerprint({"final_rating": "强烈看多"}) != "none"


class TestOpenGapConfigAndEvaluatorPassthrough:
    """回归测试 B3：open_gap 竞价冷静区默认关闭、配置强校验与回测精准透传。"""

    def test_open_gap_config_defaults_blank_env_and_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 1. 默认与空字符串环境变量均为 None（关闭）
        monkeypatch.setenv("TREND_OPEN_GAP_MIN_PCT", "")
        monkeypatch.setenv("TREND_OPEN_GAP_MAX_PCT", "   ")
        cfg_default = AppSettings(_env_file=None)
        assert cfg_default.small_cap_risk.trend_open_gap_range_pct is None

        # 2. 半边配置必须报错
        with pytest.raises(ValidationError):
            SmallCapRiskConfig(trend_open_gap_min_pct=-1.5, trend_open_gap_max_pct=None)
        with pytest.raises(ValidationError):
            AppSettings(_env_file=None, trend_open_gap_min_pct=-1.5, trend_open_gap_max_pct=None)

        # 3. 下限大于上限必须报错
        with pytest.raises(ValidationError):
            SmallCapRiskConfig(trend_open_gap_min_pct=3.0, trend_open_gap_max_pct=1.0)

        # 4. 合法环境变量成对生效
        monkeypatch.setenv("TREND_OPEN_GAP_MIN_PCT", "-1.5")
        monkeypatch.setenv("TREND_OPEN_GAP_MAX_PCT", "2.0")
        cfg_on = AppSettings(_env_file=None)
        assert cfg_on.small_cap_risk.trend_open_gap_range_pct == pytest.approx((-1.5, 2.0))

    def test_evaluate_recommendations_passthrough_open_gap_only_when_enabled(self, tmp_path: Path) -> None:
        # 构造 T0=2026-10-12 收盘 10.00；T+1=2026-10-13 开盘 10.45（+4.5% 超出 [-1.5%, +2.0%] 冷静上限，但非一字涨停）
        dates = [
            "2026-10-08",
            "2026-10-09",
            "2026-10-12",
            "2026-10-13",
            "2026-10-14",
            "2026-10-15",
            "2026-10-16",
            "2026-10-19",
            "2026-10-20",
        ]
        stock_opens = [9.8, 9.9, 9.95, 10.45, 10.50, 10.40, 10.35, 10.30, 10.25]
        stock_closes = [9.9, 9.95, 10.00, 10.50, 10.45, 10.38, 10.32, 10.28, 10.20]
        bench_closes = [3900.0 + i * 5.0 for i in range(len(dates))]

        cfg_off = _make_isolated_settings(tmp_path)
        p_store = ParquetDuckDBStore(cfg_off.daily_bars_dir)
        p_store.upsert_daily_bars(_make_kline_df("600487.SH", dates, stock_closes, opens=stock_opens))

        b_store = BenchmarkStore(benchmarks_dir=cfg_off.benchmarks_dir)
        bench_df = _make_kline_df("000300.SH", dates, bench_closes).drop(columns=["turnover_rate"])
        bench_df.to_parquet(cfg_off.benchmarks_dir / "000300_SH.parquet", index=False)

        repo = RecommendationRepository(cfg_off.sqlite_path)
        repo.save_recommendations([_make_ai_record(symbol="600487.SH", as_of_date="2026-10-12", ref_close=10.0, support=9.7, resistance=11.0, stop_loss=9.5)])

        # 1. 默认关闭：Hybrid 正常撮合评估，不跳过 +4.5% 高开样本
        rep_off = evaluate_recommendations(
            repository=repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            settings=cfg_off,
            entry_mode="next_open",
            sync_benchmark=False,
            offline=True,
            save_evals=False,
        )
        assert rep_off["by_trend_ride"]["open_gap_range_pct"] is None
        assert rep_off["by_trend_ride"]["skipped_open_gap_count"] == 0
        assert rep_off["trend_ride_details"][0]["status"] == "evaluated"

        # 2. 开启配置 [-1.5%, +2.0%]：Hybrid 精准跳过并标注 skipped_open_gap，固定窗口 T+1 不受影响
        cfg_on = cfg_off.model_copy(update={"trend_open_gap_min_pct": -1.5, "trend_open_gap_max_pct": 2.0})
        rep_on = evaluate_recommendations(
            repository=repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            settings=cfg_on,
            entry_mode="next_open",
            sync_benchmark=False,
            offline=True,
            save_evals=False,
        )
        assert rep_on["by_trend_ride"]["open_gap_range_pct"] == [-1.5, 2.0]
        assert rep_on["by_trend_ride"]["skipped_open_gap_count"] == 1
        assert rep_on["trend_ride_details"][0]["status"] == "skipped_open_gap"
        assert rep_on["by_horizon"]["T+1"]["evaluated_count"] == 1
