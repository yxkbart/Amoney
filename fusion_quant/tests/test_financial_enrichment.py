"""Fuyao 防未来财报指标采集、Prompt/Bridge/Pipeline 注入、UMP 亏损降级与单股体检透出专项单元测试。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest

from src.ai_agent.bridge import export_pending_ai_pack
from src.ai_agent.llm_client import BaseLLMClient
from src.ai_agent.news import NewsAggregator
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.ai_agent.prompts import build_decision_messages, format_financial_summary
from src.ai_agent.schemas import DecisionDashboardOutput, NewsBundle
from src.ai_agent.ump import UMPConfig, UMPRiskUmpire, evaluate_single_stock_guards
from src.config import AppSettings
from src.data.normalizer import normalize_kline_df
from src.data.providers.fuyao_provider import (
    FuyaoProvider,
    format_report_label,
    resolve_safe_financial_reports,
    summarize_financial_indicators,
)
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.mcp_server import FusionQuantMcpAdapter
from src.web.service import DashboardService

TZ_SH = timezone(timedelta(hours=8))


def _make_abilities_payload(
    *,
    thscode: str,
    report: str,
    rev_yoy: float,
    np_yoy: float,
    roe_weighted: float,
    roe_deduct: float,
    gross_margin: float,
    net_margin: float,
    debt_ratio: float,
    current_ratio: float,
    quick_ratio: float,
    cash_content: float,
    ocf_to_rev: float,
) -> Dict[str, Any]:
    """构造与同花顺 Fuyao /api/a-share/financials/indicators 结构一致的模拟响应 data 体。"""
    return {
        "thscode": thscode,
        "report": report,
        "abilities": [
            {
                "ability": "growth",
                "indicators": [
                    {"index_id": "calculate_operating_income_yoy_growth_ratio", "value": f"{rev_yoy:.4f}"},
                    {"index_id": "calculate_operating_profit_yoy_growth_ratio", "value": f"{np_yoy:.4f}"},
                    {"index_id": "total_assets_growth_ratio", "value": "3.2000"},
                    {"index_id": "calculate_parent_holder_net_profit_yoy_growth_ratio", "value": f"{np_yoy:.4f}"},
                ],
            },
            {
                "ability": "profitability",
                "indicators": [
                    {"index_id": "total_assets_net_ratio", "value": f"{roe_deduct * 0.5:.4f}"},
                    {"index_id": "index_deduct_weighted_avg_roe", "value": f"{roe_deduct:.4f}"},
                    {"index_id": "sale_gross_margin", "value": f"{gross_margin:.4f}"},
                    {"index_id": "sale_net_interest_ratio", "value": f"{net_margin:.4f}"},
                    {"index_id": "index_weighted_avg_roe", "value": f"{roe_weighted:.4f}"},
                ],
            },
            {
                "ability": "solvency",
                "indicators": [
                    {"index_id": "current_ratio", "value": f"{current_ratio:.4f}"},
                    {"index_id": "cash_ratio", "value": "25.0000"},
                    {"index_id": "quick_ratio", "value": f"{quick_ratio:.4f}"},
                    {"index_id": "earned_interest_multiple", "value": None if roe_deduct < 0 else "8.5000"},
                    {"index_id": "assets_debt_ratio", "value": f"{debt_ratio:.4f}"},
                ],
            },
            {
                "ability": "operation",
                "indicators": [
                    {"index_id": "inventory_turnover_ratio", "value": "2.4000"},
                    {"index_id": "receive_account_turnover_ratio", "value": "8.1000"},
                    {"index_id": "long_term_debt_equity_ratio", "value": "20.0000"},
                ],
            },
            {
                "ability": "cash-flow",
                "indicators": [
                    {"index_id": "net_profit_cash_content", "value": f"{cash_content:.4f}"},
                    {"index_id": "operating_cash_flow_net_divide_income", "value": f"{ocf_to_rev:.4f}"},
                    {"index_id": "cash_operating_index", "value": "1.1000"},
                ],
            },
        ],
    }


def _sample_candidate(symbol: str = "001201.SZ", name: str = "东瑞股份", close: float = 18.0) -> Dict[str, Any]:
    """构造最小合规 Phase 2 候选股上下文。"""
    return {
        "rank": 1,
        "symbol": symbol,
        "name": name,
        "latest_date": "2026-12-04",
        "latest_close": close,
        "pct_chg_1d": -0.99,
        "main_concept": "非Top15主线",
        "matched_concepts": [],
        "median_amount_20d_yi": 1.65,
        "avg_amplitude_20d": 0.0604,
        "avg_turnover_5d": 0.0526,
        "latest_turnover": 0.0429,
        "rps_5": 91.0,
        "rps_20": 95.46,
        "rps_60": 99.48,
        "dd_from_20h_pct": -5.01,
        "bull_ma_aligned": True,
        "vol_ratio_5_20": 1.12,
        "close_strength": 0.62,
        "main_net_inflow_3d": 1368427.0,
        "main_net_inflow_daily_3d": [10950000.0, -4807000.0, -4776000.0],
        "final_score": 90.22,
        "scores": {
            "momentum_gene_score": 93.78,
            "flow_resonance_score": 82.0,
            "czsc_score": 89.0,
            "cyq_score": 100.0,
        },
        "factors": {
            "latest_close": close,
            "bias_ma5_pct": -0.23,
            "ma": {"MA5": 18.04, "MA10": 17.74, "MA20": 17.43, "MA60": 15.65},
            "cyq": {
                "profit_ratio_pct": 82.73,
                "avg_cost": 16.5,
                "price_to_avg_cost_pct": 9.09,
                "concentration_90_pct": 14.7,
                "norm_concentration": 0.42,
                "atr20_pct": 0.048,
                "cyq_score": 100.0,
            },
        },
        "czsc": {
            "daily": {
                "latest_fx_mark": "底分型",
                "latest_fx_date": "2026-12-03",
                "latest_bi_direction": "up",
                "latest_bi_change_pct": 6.2,
                "zs_position_label": "中枢上方",
                "potential_third_buy": True,
                "potential_second_buy": True,
                "top_divergence": False,
                "bottom_divergence": False,
                "signals": ["潜在三买", "潜在二买"],
            },
            "secondary_freq": "W",
            "resonance_signals": ["日周共振"],
        },
        "mine_clearance": {
            "status": "ok",
            "score": 82.0,
            "risk_tier": "clean",
            "has_high_risk": False,
            "severe_hits": [],
        },
    }


def _make_bull_dashboard(rating: str = "谨慎看多", entry_mode: str = "intraday_pullback", close: float = 18.0) -> DecisionDashboardOutput:
    """构造通过 Pydantic 校验的看多决策输出样例。"""
    return DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": "趋势结构完整、低换手回踩 MA5，次日冷静区观察承接。",
            "rating": rating,
            "ai_score": 80.0,
            "catalysts": ["RPS20/RPS60 双强且低换手控盘"],
            "risk_alerts": ["严守 -5% 硬止损"],
            "key_levels": {
                "support_price": round(close * 0.96, 2),
                "resistance_price": round(close * 1.08, 2),
                "stop_loss_price": round(close * 0.94, 2),
            },
            "t1_plan": {
                "entry_mode": entry_mode,
                "position_ratio": 1.0,
                "planned_shares": 1100,
                "capital_utilization_pct": 0.99,
                "trigger_condition": "次日竞价落入 [-1.5%, +2.0%] 且回踩均价线承接介入。",
                "invalid_condition": "低开低于 -1.5% 或高开高于 +3.0% 放弃。",
                "hard_stop_price": round(close * 0.94, 2),
                "trailing_stop_rule": "固定 T+3 收盘兑现 + 盘中 -5% 硬止损。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "仓位手数校验", "status": "pass", "detail": "2万元可买1100股"},
                {"item": "扫雷排雷校验", "status": "pass", "detail": "安全分82"},
            ],
            "news_digest": "暂无有效资讯，仅基于量价与基本面指标研判。",
        }
    )


class _RecordingLLM(BaseLLMClient):
    """记录收到的完整 messages 并返回固定 DecisionDashboardOutput 的桩客户端。"""

    def __init__(self, dashboard: DecisionDashboardOutput) -> None:
        self.model_name = "stub-recording-llm"
        self.is_mock = False
        self.dashboard = dashboard
        self.captured_messages: List[List[Dict[str, str]]] = []

    def generate_decision(
        self,
        candidate: Dict[str, Any],
        news_bundle: NewsBundle,
        messages: List[Dict[str, str]],
    ) -> DecisionDashboardOutput:
        self.captured_messages.append(messages)
        return self.dashboard


def test_resolve_safe_financial_reports_zero_lookahead() -> None:
    """验证按 A 股法定财报披露截止日生成的无前视报告期优先级序列与中文标签。"""
    assert resolve_safe_financial_reports("2026-12-04") == ["2026-3", "2026-2", "2026-1"]
    assert resolve_safe_financial_reports("2026-11-01") == ["2026-3", "2026-2", "2026-1"]
    assert resolve_safe_financial_reports("2026-10-31") == ["2026-2", "2026-1", "2025-4"]
    assert resolve_safe_financial_reports("2026-09-01") == ["2026-2", "2026-1", "2025-4"]
    assert resolve_safe_financial_reports("2026-08-31") == ["2026-1", "2025-4", "2025-3"]
    assert resolve_safe_financial_reports("2026-05-01") == ["2026-1", "2025-4", "2025-3"]
    assert resolve_safe_financial_reports("2026-04-30") == ["2025-3", "2025-2", "2025-1"]
    assert resolve_safe_financial_reports("2026-01-15") == ["2025-3", "2025-2", "2025-1"]

    assert format_report_label("2026-3") == "2026Q3"
    assert format_report_label("2026-2") == "2026中报"
    assert format_report_label("2026-1") == "2026Q1"
    assert format_report_label("2025-4") == "2025年报"


def test_fuyao_financial_fetch_fallback_cache_and_risk_parsing(tmp_path: Path) -> None:
    """验证 Fuyao 财报解析、亏损/水分风险识别、code=5003 安全回退上一期与本地缓存复用。"""
    call_log: List[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/a-share/financials/indicators"
        sym = request.url.params.get("thscode", "")
        rep = request.url.params.get("report", "")
        call_log.append((sym, rep))

        if sym == "001201.SZ" and rep == "2026-3":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": _make_abilities_payload(
                        thscode="001201.SZ",
                        report="2026-3",
                        rev_yoy=-2.36,
                        np_yoy=-4873.32,
                        roe_weighted=-18.53,
                        roe_deduct=-14.26,
                        gross_margin=-2.32,
                        net_margin=-35.10,
                        debt_ratio=55.29,
                        current_ratio=0.68,
                        quick_ratio=0.23,
                        cash_content=50.19,
                        ocf_to_rev=-17.59,
                    ),
                },
            )
        if sym == "603236.SH" and rep == "2026-3":
            # 模拟新股或暂未出三季报：返回 code=5003 触发回退 2026-2
            return httpx.Response(200, json={"code": 5003, "message": "Data source unavailable", "data": None})
        if sym == "603236.SH" and rep == "2026-2":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": _make_abilities_payload(
                        thscode="603236.SH",
                        report="2026-2",
                        rev_yoy=33.13,
                        np_yoy=65.21,
                        roe_weighted=16.39,
                        roe_deduct=7.10,
                        gross_margin=20.72,
                        net_margin=5.02,
                        debt_ratio=66.89,
                        current_ratio=1.36,
                        quick_ratio=0.52,
                        cash_content=-153.74,
                        ocf_to_rev=-7.83,
                    ),
                },
            )
        return httpx.Response(200, json={"code": 5003, "message": "not ready", "data": None})

    cache = DailyLocalCache(tmp_path / "cache")
    http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
    fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, cache=cache, http_client=http_client)
    try:
        fin_map, status = fuyao.fetch_financial_indicators_batch(
            ["001201.SZ", "603236.SH"],
            as_of_date="2026-12-04",
            offline=False,
        )
        assert status == "ok"
        assert set(fin_map.keys()) == {"001201.SZ", "603236.SH"}

        # 东瑞股份：深度亏损 + 负毛利 + 短期偿债偏弱
        dr = fin_map["001201.SZ"]
        assert dr["report"] == "2026-3"
        assert dr["report_label"] == "2026Q3"
        assert dr["is_loss"] is True
        assert dr["is_negative_gross_margin"] is True
        assert dr["financial_tier"] == "weak"
        assert any("毛利率为负" in f for f in dr["risk_flags"])
        assert any("主业亏损" in f for f in dr["risk_flags"])

        # 移远通信：2026-3 触发 5003 回退至 2026-2，并识别扣非水分大 + 现金流偏弱
        yy = fin_map["603236.SH"]
        assert yy["report"] == "2026-2"
        assert yy["report_label"] == "2026中报"
        assert yy["is_loss"] is False
        assert yy["deduct_water_warning"] is True
        assert any("扣非利润水分大" in f for f in yy["risk_flags"])

        # 二次离线查询：直接命中本地按报告期缓存（不新增网络调用）
        calls_before = len(call_log)
        fin_offline, st_off = fuyao.fetch_financial_indicators_batch(
            ["001201.SZ", "603236.SH"],
            as_of_date="2026-12-04",
            offline=True,
        )
        assert st_off == "ok"
        assert len(call_log) == calls_before
        assert fin_offline["001201.SZ"]["roe_deduct_pct"] == pytest.approx(-14.26)
        assert fin_offline["603236.SH"]["report"] == "2026-2"
    finally:
        http_client.close()


def test_bridge_export_and_pipeline_inject_financials_with_ump_loss_downgrade(tmp_path: Path) -> None:
    """验证 Bridge 导出、Pipeline 在线 LLM Prompt 注入财报，以及 UMP 亏损降级收口为 watch_only。"""
    ts_ok = int(datetime(2026, 12, 4, 10, 30, 0, tzinfo=TZ_SH).timestamp() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/a-share/valuations/snapshot":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": {
                        "timestamp": ts_ok,
                        "item": [
                            {"thscode": "001201.SZ", "pe_ttm": -12.5, "pe_mrq": -10.2, "pb_mrq": 2.1, "ps_ttm": 3.5, "pcf_ttm": -9.0}
                        ],
                    },
                },
            )
        if path == "/api/a-share/special-data/anomaly-analysis-stock":
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"timestamp": ts_ok, "item": []}})
        if path == "/api/a-share/financials/indicators":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": _make_abilities_payload(
                        thscode="001201.SZ",
                        report="2026-3",
                        rev_yoy=-2.36,
                        np_yoy=-4873.32,
                        roe_weighted=-18.53,
                        roe_deduct=-14.26,
                        gross_margin=-2.32,
                        net_margin=-35.10,
                        debt_ratio=55.29,
                        current_ratio=0.68,
                        quick_ratio=0.23,
                        cash_content=50.19,
                        ocf_to_rev=-17.59,
                    ),
                },
            )
        if path == "/api/news/stock/timeline-list":
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"items": []}})
        return httpx.Response(404, json={"code": 404, "message": "not found"})

    cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", fuyao_api_key="sk-unit")
    cfg.ensure_directories()
    http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
    fuyao = FuyaoProvider(
        api_key="sk-unit",
        min_interval_sec=0.0,
        cache=DailyLocalCache(cfg.cache_dir),
        http_client=http_client,
    )
    news_agg = NewsAggregator(cache=DailyLocalCache(cfg.cache_dir), custom_fetcher=lambda _s: [])
    cand = _sample_candidate("001201.SZ", "东瑞股份", 18.0)

    try:
        # 1. 验证 Bridge 导出包已包含结构化财报与 Prompt 财报摘要
        pack_path = cfg.data_store_dir / "pending_ai_pack.json"
        exp = export_pending_ai_pack(
            candidates=[cand],
            settings=cfg,
            ai_top_n=1,
            as_of_date="2026-12-04",
            offline=False,
            news_aggregator=news_agg,
            fuyao_provider=fuyao,
            output_path=pack_path,
        )
        assert exp["fuyao_enrichment"]["financial_status"] == "ok"
        assert exp["fuyao_enrichment"]["financial_count"] == 1
        assert exp["fuyao_enrichment"]["financial_report"] == "2026-3"
        assert exp["symbols_preview"][0]["financial_is_loss"] is True
        assert exp["symbols_preview"][0]["roe_deduct_pct"] == pytest.approx(-14.26)

        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        item0 = pack["items"][0]
        assert item0["financial"]["report"] == "2026-3"
        assert "最新已披露财报核心指标（2026Q3）" in item0["prompt_user_view"]
        assert "扣非ROE -14.26%" in item0["prompt_user_view"]
        assert "毛利率为负(-2.32%)" in item0["prompt_user_view"]

        # 2. 验证 Pipeline 在线 LLM 同样注入财报，且 UMP 将“谨慎看多”亏损股强制降级为“观望 / watch_only”
        rec_llm = _RecordingLLM(_make_bull_dashboard(rating="谨慎看多", entry_mode="intraday_pullback", close=18.0))
        report = run_ai_decision_pipeline(
            candidates=[cand],
            settings=cfg,
            config=AIPipelineConfig(ai_top_n=1, as_of_date="2026-12-04", offline=False, save_to_db=False),
            llm_client=rec_llm,
            news_aggregator=news_agg,
            fuyao_provider=fuyao,
        )
        assert report["fuyao_enrichment"]["financial_status"] == "ok"
        assert len(rec_llm.captured_messages) == 1
        sent_user_prompt = rec_llm.captured_messages[0][1]["content"]
        assert "最新已披露财报核心指标（2026Q3）" in sent_user_prompt
        assert "-4873.32%" in sent_user_prompt
        assert "毛利率为负(-2.32%)" in sent_user_prompt

        dec = report["decisions"][0]
        assert dec["llm_rating"] == "谨慎看多"
        assert dec["ump_verdict"]["status"] == "downgrade"
        assert dec["final_rating"] == "观望"
        assert any(h["rule_code"] == "TRAP_FINANCIAL_LOSS_RISK" for h in dec["ump_verdict"]["hits"])
        assert dec["dashboard"]["t1_plan"]["entry_mode"] == "watch_only"
        assert dec["dashboard"]["t1_plan"]["planned_shares"] == 0

        # 3. 验证无财报数据时 UMP 静默跳过不误伤
        ump = UMPRiskUmpire()
        v_no_fin = ump.evaluate(cand, _make_bull_dashboard(rating="谨慎看多", entry_mode="intraday_pullback", close=18.0))
        assert v_no_fin.status == "pass"
        assert v_no_fin.final_rating == "谨慎看多"

        # 4. 验证 MCP 单股硬护栏同样在 warnings 中输出财报排雷预警
        guard = evaluate_single_stock_guards(
            latest_close=18.0,
            quant_score=90.2,
            median_amount_20d=1.65e8,
            bias_ma5_pct=-0.23,
            latest_turnover=0.0429,
            pct_chg_1d=-0.99,
            close_strength=0.62,
            mine_clearance=cand["mine_clearance"],
            financial=item0["financial"],
        )
        assert guard.passed_hard_guards is True
        assert any("财报排雷预警（2026Q3）" in w for w in guard.warnings)
    finally:
        http_client.close()


def test_stock_checkup_and_mcp_expose_financial_summary(tmp_path: Path) -> None:
    """验证单股体检、个股详情与 MCP screen_stocks_batch 端到端透出财报核心指标。"""
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "ds_chk",
        portfolio_md_path=tmp_path / "portfolio.md",
        trade_log_md_path=tmp_path / "trade_log.md",
        fuyao_api_key="sk-unit",
    )
    cfg.ensure_directories()
    (tmp_path / "portfolio.md").write_text("# 账户\n", encoding="utf-8")
    (tmp_path / "trade_log.md").write_text("# 日志\n", encoding="utf-8")

    dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=130)]
    closes = np.linspace(15.0, 18.0, len(dts))
    raw_df = pd.DataFrame(
        {
            "symbol": "001201.SZ",
            "dt": dts,
            "open": closes * 0.99,
            "high": closes * 1.03,
            "low": closes * 0.97,
            "close": closes,
            "volume": np.full(len(dts), 1.5e7),
            "amount": closes * 1.5e7,
            "turnover_rate": np.full(len(dts), 4.5),
        }
    )
    ParquetDuckDBStore(cfg.daily_bars_dir).upsert_daily_bars(
        normalize_kline_df(raw_df, symbol="001201.SZ", include_turnover_rate=True)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/a-share/financials/indicators":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": _make_abilities_payload(
                        thscode="001201.SZ",
                        report="2026-3",
                        rev_yoy=-2.36,
                        np_yoy=-4873.32,
                        roe_weighted=-18.53,
                        roe_deduct=-14.26,
                        gross_margin=-2.32,
                        net_margin=-35.10,
                        debt_ratio=55.29,
                        current_ratio=0.68,
                        quick_ratio=0.23,
                        cash_content=50.19,
                        ocf_to_rev=-17.59,
                    ),
                },
            )
        if request.url.path == "/api/a-share/valuations/snapshot":
            return httpx.Response(
                200,
                json={"code": 0, "message": "success", "data": {"timestamp": 1796370000000, "item": [{"thscode": "001201.SZ", "name": "东瑞股份", "pe_ttm": -12.5}]}},
            )
        if request.url.path == "/api/a-share/prices/snapshot":
            return httpx.Response(
                200,
                json={"code": 0, "message": "success", "data": {"timestamp": 1796370000000, "item": []}},
            )
        return httpx.Response(404, json={"code": 404, "message": "not found"})

    http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
    fuyao = FuyaoProvider(
        api_key="sk-unit",
        min_interval_sec=0.0,
        cache=DailyLocalCache(cfg.cache_dir),
        http_client=http_client,
    )
    svc = DashboardService(settings=cfg, fuyao_provider=fuyao)
    adapter = FusionQuantMcpAdapter(settings=cfg, service=svc)
    try:
        # 1. 先预热缓存再走 refresh=False 验证本地缓存与 MCP 透出
        fin_map, st = fuyao.fetch_financial_indicators_batch(["001201.SZ"], as_of_date="2026-12-04", offline=False)
        assert st == "ok" and "001201.SZ" in fin_map

        detail = svc.get_stock_detail("001201.SZ")
        assert detail["financial"]["report"] == "2026-3"
        assert detail["financial"]["is_loss"] is True

        mcp_res = adapter.analyze_stock_quant("001201.SZ", refresh=False, include_mine=False)
        assert mcp_res["financial"]["roe_deduct_pct"] == pytest.approx(-14.26)
        assert any("财报排雷预警" in w for w in mcp_res["fact_check"]["warnings"])

        batch = adapter.screen_stocks_batch(["001201.SZ"], refresh=False, include_mine=False)
        all_rows = batch["track_attack"] + batch["track_watch"] + batch["rejected"]
        assert len(all_rows) == 1
        assert all_rows[0]["financial_summary"]["is_loss"] is True
        assert all_rows[0]["financial_summary"]["gross_margin_pct"] == pytest.approx(-2.32)
    finally:
        http_client.close()
