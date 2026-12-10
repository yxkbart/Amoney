"""Phase 3 激进 AI 决策仪表盘、T1ExecutionPlan、防未来函数新闻聚合与 UMP 短线陷阱裁判单元测试。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from src.ai_agent.bridge import export_pending_ai_pack, import_antigravity_decisions
from src.ai_agent.llm_client import (
    MockLLMClient,
    OpenAICompatibleClient,
    parse_and_validate_dashboard,
)
from src.ai_agent.news import (
    NewsAggregator,
    filter_news_for_as_of_date,
    parse_verified_published_date,
)
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.ai_agent.prompts import build_decision_messages, compute_prompt_template_hash
from src.ai_agent.schemas import DecisionDashboardOutput, NewsBundle, NewsItem
from src.ai_agent.ump import UMPConfig, UMPRiskUmpire
from src.backtest.repository import RecommendationRepository
from src.data.rate_limit import DailyLocalCache


def _make_candidate(
    symbol: str = "603175.SH",
    name: str = "超颖电子",
    latest_date: str = "2026-10-15",
    latest_close: float = 50.0,
    pct_chg_1d: float = 4.8,
    final_score: float = 82.0,
    profit_ratio_pct: float = 88.0,
    concentration_90_pct: float = 12.5,
    price_to_avg_cost_pct: float = 8.5,
    volume_ratio_20d: float = 1.8,
    bias_ma5_pct: float = 4.1,
    latest_turnover: float = 0.085,
    avg_turnover_5d: float = 0.072,
    close_strength: float = 0.90,
    main_net_inflow_daily_3d: List[float] | None = None,
    lifting_ratio_pct: float | None = None,
    daily_top_div: bool = False,
    sec_top_div: bool = False,
    mine_score: float = 92.0,
    mine_high_risk: bool = False,
    mine_severe_hits: List[str] | None = None,
) -> Dict[str, Any]:
    """构造与激进 Phase 2 漏斗一致的候选股特征字典。"""
    return {
        "rank": 1,
        "symbol": symbol,
        "name": name,
        "latest_date": latest_date,
        "latest_close": latest_close,
        "pct_chg_1d": pct_chg_1d,
        "main_concept": "存储芯片",
        "matched_concepts": ["存储芯片"],
        "median_amount_20d_yi": 6.5,
        "avg_amplitude_20d": 0.065,
        "avg_turnover_5d": avg_turnover_5d,
        "latest_turnover": latest_turnover,
        "rps_5": 95.0,
        "rps_20": 96.5,
        "vol_ratio_5_20": 1.65,
        "close_strength": close_strength,
        "limit_up_count_20d": 2,
        "big_yang_count_20d": 3,
        "main_net_inflow_3d": sum(main_net_inflow_daily_3d or []),
        "main_net_inflow_daily_3d": list(main_net_inflow_daily_3d or []),
        "lifting_ratio_pct": lifting_ratio_pct,
        "final_score": final_score,
        "scores": {
            "momentum_gene_score": 90.0,
            "flow_resonance_score": 82.0,
            "czsc_score": 81.0,
            "cyq_score": 85.0,
            "stage2_score": 86.0,
            "vp_score": 86.0,
        },
        "factors": {
            "symbol": symbol,
            "latest_date": latest_date,
            "latest_close": latest_close,
            "pct_chg_1d": pct_chg_1d,
            "ma": {"MA5": latest_close * 0.96, "MA10": latest_close * 0.93, "MA20": latest_close * 0.89, "MA60": latest_close * 0.85},
            "bias_ma5_pct": bias_ma5_pct,
            "avg_amplitude_20d": 0.065,
            "avg_turnover_5d": avg_turnover_5d,
            "latest_turnover": latest_turnover,
            "median_amount_20d": 6.5e8,
            "vol_ratio_5_20": 1.65,
            "vol_ratio_today": volume_ratio_20d,
            "volume_ratio_20d": volume_ratio_20d,
            "close_strength": close_strength,
            "rps_5": 95.0,
            "rps_20": 96.5,
            "hit_high_20d": True,
            "hit_tags": ["主线:存储芯片", "RPS20=96.5", "20日2涨停"],
            "hit_strategy_labels": ["主线:存储芯片", "RPS20=96.5", "20日2涨停"],
            "vp_score": 86.0,
            "cyq": {
                "profit_ratio_pct": profit_ratio_pct,
                "avg_cost": round(latest_close / (1.0 + price_to_avg_cost_pct / 100.0), 3),
                "cost_90_low": round(latest_close * 0.85, 3),
                "cost_90_high": round(latest_close * 1.05, 3),
                "concentration_90_pct": concentration_90_pct,
                "cost_70_low": round(latest_close * 0.89, 3),
                "cost_70_high": round(latest_close * 1.02, 3),
                "concentration_70_pct": round(concentration_90_pct * 0.7, 2),
                "price_to_avg_cost_pct": price_to_avg_cost_pct,
                "atr20_pct": 0.055,
                "norm_concentration": 0.57,
                "cyq_score": 85.0,
            },
            "stage2_score": 86.0,
        },
        "czsc": {
            "symbol": symbol,
            "daily": {
                "ok": True,
                "freq": "D",
                "latest_fx_mark": "底分型",
                "latest_fx_date": latest_date,
                "latest_bi_direction": "up",
                "latest_bi_change_pct": 12.4,
                "zs_position": "above_zs",
                "zs_position_label": f"中枢上方(收盘{latest_close:.2f}>ZG={latest_close * 0.92:.2f})",
                "bottom_divergence": False,
                "top_divergence": daily_top_div,
                "potential_second_buy": False,
                "potential_third_buy": True,
                "signals": ["D三买向上确认"],
                "score": 82.0,
            },
            "secondary_freq": "W",
            "secondary": {
                "ok": True,
                "freq": "W",
                "top_divergence": sec_top_div,
                "zs_position": "above_zs",
                "score": 78.0,
            },
            "resonance_signals": ["日线与W右侧多头结构共振"],
            "czsc_score": 81.0,
        },
        "mine_clearance": {
            "symbol": symbol,
            "status": "ok",
            "score": mine_score,
            "risk_count": 1 if mine_high_risk else 0,
            "has_high_risk": mine_high_risk,
            "severe_hits": list(mine_severe_hits or []),
        },
    }


def _make_valid_dashboard_dict(
    rating: str = "强烈看多",
    ref_close: float = 50.0,
) -> Dict[str, Any]:
    hard_stop = round(ref_close * 0.95, 2)
    is_watch = rating in ("观望", "回避")
    return {
        "core_conclusion": "命中存储芯片领涨主线，RPS20 突破且归一化 CYQ 锁仓，单票满仓执行突破跟随。",
        "rating": rating,
        "ai_score": 84.5,
        "catalysts": ["命中 Top 15 主线概念存储芯片", "日线三买加速确认"],
        "risk_alerts": [f"跌破硬止损价 {hard_stop} 元或 3 日未脱离成本区无条件换仓"],
        "key_levels": {
            "support_price": round(ref_close * 0.96, 2),
            "resistance_price": round(ref_close * 1.10, 2),
            "stop_loss_price": hard_stop,
        },
        "t1_plan": {
            "entry_mode": "watch_only" if is_watch else "breakout_follow",
            "position_ratio": 0.0 if is_watch else 1.0,
            "planned_shares": 0 if is_watch else 300,
            "capital_utilization_pct": 0.0 if is_watch else 0.7503,
            "trigger_condition": "空仓观望等待确认。" if is_watch else "次日平开至高开+3%内放量站稳分时均线单票满仓买入。",
            "invalid_condition": "若次日核按钮低开低于-2%或放量滞涨跌破5日线则无条件放弃。",
            "hard_stop_price": hard_stop,
            "trailing_stop_rule": "跌破成本-5%硬止损；浮盈>=6%移至+1%保本；浮盈>=12%最高点回撤4%止盈；3日时间止损。",
            "time_stop_days": 3,
        },
        "action_checklist": [
            {"item": "2万元满仓手数核查", "status": "pass", "detail": "可买300股(3手)，利用率75.0%"},
            {"item": "高换手与资金流核查", "status": "pass", "detail": "无高位天量滞涨与主力连续净流出"},
        ],
        "news_digest": "暂无重大利空公告，消息面与主线一致。",
    }


class TestSchemasAndPromptHash:
    """测试 Pydantic Schema 强校验（含 T1ExecutionPlan）与模板级 SHA-256 prompt_hash 口径。"""

    def test_dashboard_schema_validation_accepts_valid_and_rejects_bad(self) -> None:
        valid = DecisionDashboardOutput.model_validate(_make_valid_dashboard_dict())
        assert valid.rating == "强烈看多"
        assert valid.ai_score == pytest.approx(84.5)
        assert valid.t1_plan.position_ratio == 1.0
        assert valid.t1_plan.planned_shares == 300

        # 非法评级拦截
        bad_rating = _make_valid_dashboard_dict(rating="梭哈买入")
        with pytest.raises(ValidationError):
            DecisionDashboardOutput.model_validate(bad_rating)

        # 禁止分仓比例（严禁 0.5 等中间值）
        bad_split = _make_valid_dashboard_dict()
        bad_split["t1_plan"]["position_ratio"] = 0.5
        with pytest.raises(ValidationError):
            DecisionDashboardOutput.model_validate(bad_split)

        # 压力位低于支撑位拦截
        bad_levels = _make_valid_dashboard_dict()
        bad_levels["key_levels"] = {"support_price": 110.0, "resistance_price": 100.0, "stop_loss_price": 95.0}
        with pytest.raises(ValidationError):
            DecisionDashboardOutput.model_validate(bad_levels)

        # 多余幻觉字段拦截（extra="forbid"）
        bad_extra = _make_valid_dashboard_dict()
        bad_extra["hallucinated_field"] = "unexpected"
        with pytest.raises(ValidationError):
            DecisionDashboardOutput.model_validate(bad_extra)

    def test_prompt_hash_depends_only_on_template_not_stock_payload(self) -> None:
        """验证 prompt_hash 仅对 System/User 模板文本计算，不包含单股动态数据。"""
        c1 = _make_candidate(symbol="603175.SH", name="超颖电子", latest_close=109.98)
        c2 = _make_candidate(symbol="002579.SZ", name="中京电子", latest_close=21.40)
        n1 = NewsBundle(symbol="603175.SH", as_of_date="2026-10-15", status="empty", items=[])
        n2 = NewsBundle(
            symbol="002579.SZ",
            as_of_date="2026-11-01",
            status="ok",
            items=[
                NewsItem(
                    title="主线订单增长公告",
                    published_at="2026-10-28",
                    published_date="2026-10-28",
                    date_verified=True,
                )
            ],
        )

        _, ver1, hash1 = build_decision_messages(c1, n1, as_of_date="2026-10-15")
        _, ver2, hash2 = build_decision_messages(c2, n2, as_of_date="2026-11-01")

        assert ver1 == ver2
        assert hash1 == hash2
        assert len(hash1) == 64
        changed_hash = compute_prompt_template_hash(user_template="modified_template_v3")
        assert changed_hash != hash1


class TestNewsAggregatorAndNoFutureLeak:
    """测试新闻超时降级、按日缓存与历史 as_of_date 防未来函数硬截断。"""

    def test_verified_date_parsing_rejects_relative_and_ambiguous_dates(self) -> None:
        assert parse_verified_published_date("2026-10-15 08:30:00") == ("2026-10-15", True)
        assert parse_verified_published_date("2026年9月5日") == ("2026-09-05", True)
        assert parse_verified_published_date("20261012") == ("2026-10-12", True)

        assert parse_verified_published_date("刚刚") == (None, False)
        assert parse_verified_published_date("3小时前") == (None, False)
        assert parse_verified_published_date("今天 09:20") == (None, False)
        assert parse_verified_published_date("11-28") == (None, False)
        assert parse_verified_published_date("") == (None, False)

    def test_historical_as_of_date_drops_future_and_unverified_news(self, tmp_path: Path) -> None:
        call_count = 0

        def fake_fetcher(symbol: str) -> List[Dict[str, Any]]:
            nonlocal call_count
            call_count += 1
            return [
                {"新闻标题": "合规历史新闻A", "发布时间": "2026-10-14 16:00:00", "文章来源": "东财"},
                {"新闻标题": "评估日当天公告B", "发布时间": "2026-10-15 07:30:00", "文章来源": "巨潮"},
                {"新闻标题": "未来暴涨利好C（严禁泄漏）", "发布时间": "2026-10-16 09:00:00", "文章来源": "东财"},
                {"新闻标题": "无发布日期新闻D（历史回放须置空）", "发布时间": "", "文章来源": "未知"},
                {"新闻标题": "相对时间新闻E（历史回放须置空）", "发布时间": "2小时前", "文章来源": "快讯"},
            ]

        cache = DailyLocalCache(tmp_path / "cache")
        agg = NewsAggregator(cache=cache, timeout_sec=3.0, min_interval_sec=0.0, custom_fetcher=fake_fetcher)

        bundle1 = agg.fetch_stock_news("603175.SH", as_of_date="2026-10-15", max_items=8)
        assert bundle1.status == "ok"
        assert [it.title for it in bundle1.items] == ["评估日当天公告B", "合规历史新闻A"]
        assert bundle1.dropped_future_count == 1
        assert bundle1.dropped_unverified_count == 2
        assert call_count == 1

        bundle2 = agg.fetch_stock_news("603175.SH", as_of_date="2026-10-15", max_items=8)
        assert bundle2.from_cache is True
        assert call_count == 1
        assert len(bundle2.items) == 2
        assert all(it.published_date and it.published_date <= "2026-10-15" for it in bundle2.items)

    def test_news_timeout_and_error_degrade_gracefully(self, tmp_path: Path) -> None:
        def slow_fetcher(symbol: str) -> List[Dict[str, Any]]:
            time.sleep(1.5)
            return [{"title": "迟到新闻", "published_at": "2026-10-15"}]

        agg_slow = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "c1"),
            timeout_sec=0.2,
            min_interval_sec=0.0,
            custom_fetcher=slow_fetcher,
        )
        res_timeout = agg_slow.fetch_stock_news("603175.SH", as_of_date="2026-10-15")
        assert res_timeout.status == "unavailable"
        assert res_timeout.items == []
        assert res_timeout.error and "超时" in res_timeout.error

        def broken_fetcher(symbol: str) -> List[Dict[str, Any]]:
            raise ConnectionError("模拟东财接口被限流")

        agg_err = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "c2"),
            timeout_sec=2.0,
            min_interval_sec=0.0,
            custom_fetcher=broken_fetcher,
        )
        res_err = agg_err.fetch_stock_news("603175.SH", as_of_date="2026-10-15")
        assert res_err.status == "unavailable"
        assert res_err.items == []

        unverified_only = [NewsItem(title="模糊消息", published_at="刚刚", date_verified=False)]
        kept, df, du = filter_news_for_as_of_date(unverified_only, as_of_date="2026-10-15")
        assert kept == []
        assert df == 0 and du == 1


class TestUMPRiskUmpire:
    """测试与主 LLM 完全解耦的 UMP 短线接盘陷阱独立规则裁判。"""

    def test_ump_pass_on_healthy_candidate(self) -> None:
        ump = UMPRiskUmpire()
        # 健康低换手低乖离标的（MA5乖离 5.2% <= 8%，换手 10.2% <= 14%）应完整放行
        cand = _make_candidate(bias_ma5_pct=5.2, latest_turnover=0.102, pct_chg_1d=4.15, close_strength=0.95)
        dash = DecisionDashboardOutput.model_validate(_make_valid_dashboard_dict("强烈看多"))

        verdict = ump.evaluate(cand, dash)
        assert verdict.status == "pass"
        assert verdict.final_rating == "强烈看多"
        assert verdict.hits == []

        # V2 乖离偏高（10.5% > 8%）对追高计划触发降级收紧
        cand_high_bias = _make_candidate(bias_ma5_pct=10.5, latest_turnover=0.102, pct_chg_1d=4.15, close_strength=0.95)
        v_bias = ump.evaluate(cand_high_bias, dash)
        assert v_bias.status == "downgrade"
        assert any(h.rule_code == "TRAP_V2_BIAS_OVER_8PCT" for h in v_bias.hits)

    def test_ump_veto_on_mine_clearance_and_high_turnover_dump(self) -> None:
        ump = UMPRiskUmpire()
        dash = DecisionDashboardOutput.model_validate(_make_valid_dashboard_dict("强烈看多"))

        # 1. 扫雷高风险一票否决
        cand_mine = _make_candidate(mine_score=58.0, mine_high_risk=True, mine_severe_hits=["立案处罚:监管"])
        v_mine = ump.evaluate(cand_mine, dash)
        assert v_mine.status == "veto"
        assert v_mine.final_rating == "回避"
        assert any(h.rule_code == "TRAP_MINE_CLEARANCE_VETO" for h in v_mine.hits)

        # 2. 高位爆量换手 > 25% 且收阴/长上影 → 一票否决
        cand_dump = _make_candidate(latest_turnover=0.31, pct_chg_1d=-2.3, close_strength=0.22)
        v_dump = ump.evaluate(cand_dump, dash)
        assert v_dump.status == "veto"
        assert v_dump.final_rating == "回避"
        assert any(h.rule_code == "TRAP_HIGH_TURNOVER_DUMP" for h in v_dump.hits)

    def test_ump_downgrade_on_high_turnover_stagnation_and_multi_warnings(self) -> None:
        ump = UMPRiskUmpire(UMPConfig())
        dash = DecisionDashboardOutput.model_validate(_make_valid_dashboard_dict("强烈看多"))

        # 高位爆量天量换手但滞涨（如 002579.SZ 33.98% 换手仅涨 1.42%）→ 降级
        cand_stag = _make_candidate(
            symbol="002579.SZ",
            latest_turnover=0.3398,
            avg_turnover_5d=0.3267,
            pct_chg_1d=1.42,
            close_strength=0.86,
        )
        v_stag = ump.evaluate(cand_stag, dash)
        assert v_stag.status == "downgrade"
        assert v_stag.final_rating == "谨慎看多"
        assert any(h.rule_code == "TRAP_HIGH_TURNOVER_STAGNATION" for h in v_stag.hits)

        # 高位爆量滞涨 + 近3日主力连续净流出且量价背离 → 连降两档（强烈看多 -> 观望）
        cand_double = _make_candidate(
            latest_turnover=0.29,
            avg_turnover_5d=0.27,
            pct_chg_1d=1.1,
            close_strength=0.50,
            main_net_inflow_daily_3d=[-1.2e7, -1.5e7, -1.0e7],
        )
        v_double = ump.evaluate(cand_double, dash)
        assert v_double.status == "downgrade"
        assert v_double.final_rating == "观望"
        assert len(v_double.hits) >= 2


class TestLLMClientsAndPipeline:
    """测试 OpenAI 兼容客户端校验重试、--mock-llm 与 --ai-top 数量收敛及 SQLite 入库。"""

    def test_openai_compatible_client_retries_on_schema_error(self) -> None:
        responses = [
            '{"core_conclusion": "过短", "rating": "非法评级"}',
            f"```json\n{json.dumps(_make_valid_dashboard_dict('谨慎看多'), ensure_ascii=False)}\n```",
        ]
        call_idx = 0

        class _FakeCompletions:
            def create(self, **kwargs: Any) -> Any:
                nonlocal call_idx
                content = responses[min(call_idx, len(responses) - 1)]
                call_idx += 1
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
                )

        fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        client = OpenAICompatibleClient(
            api_base="https://api.deepseek.com/v1",
            api_key="test-key",
            model_name="deepseek-chat",
            max_retries=2,
            client_override=fake_sdk,
        )
        cand = _make_candidate()
        nb = NewsBundle(symbol="603175.SH", as_of_date="2026-10-15", status="empty", items=[])
        msgs, _, _ = build_decision_messages(cand, nb, as_of_date="2026-10-15")

        out = client.generate_decision(cand, nb, msgs)
        assert call_idx == 2
        assert out.rating == "谨慎看多"
        assert parse_and_validate_dashboard(out.model_dump_json()).rating == "谨慎看多"

    def test_mock_llm_pipeline_respects_ai_top_and_saves_sqlite(self, tmp_path: Path) -> None:
        # 构造 6 只候选股（第 1 只健康 pass，第 2 只高位爆量滞涨 downgrade，第 3 只扫雷 veto）
        cands = [
            _make_candidate(symbol="603175.SH", name="超颖电子", latest_close=109.98, final_score=85.0),
            _make_candidate(
                symbol="002579.SZ",
                name="中京电子",
                latest_close=21.40,
                final_score=80.0,
                latest_turnover=0.3398,
                avg_turnover_5d=0.3267,
                pct_chg_1d=1.42,
            ),
            _make_candidate(
                symbol="000002.SZ",
                name="扫雷标的",
                latest_close=12.0,
                final_score=79.0,
                mine_score=60.0,
                mine_high_risk=True,
            ),
            _make_candidate(symbol="601689.SH", name="拓普集团", latest_close=54.98, final_score=75.0),
            _make_candidate(symbol="600487.SH", name="亨通光电", latest_close=38.0, final_score=74.0),
            _make_candidate(symbol="002913.SZ", name="奥士康", latest_close=74.40, final_score=72.0),
        ]
        repo = RecommendationRepository(tmp_path / "app.db")
        news_agg = NewsAggregator(
            cache=DailyLocalCache(tmp_path / "cache"),
            custom_fetcher=lambda _sym: [],
        )

        report = run_ai_decision_pipeline(
            candidates=cands,
            config=AIPipelineConfig(
                ai_top_n=3,
                mock_llm=True,
                offline=True,
                as_of_date="2026-10-15",
                save_to_db=True,
            ),
            llm_client=MockLLMClient(),
            news_aggregator=news_agg,
            repository=repo,
            output_json_path=tmp_path / "ai_out.json",
        )

        assert report["input_candidates_count"] == 6
        assert report["evaluated_count"] == 3
        assert report["saved_db_count"] == 3
        assert report["ump_summary"] == {"pass": 1, "downgrade": 1, "veto": 1}
        assert (tmp_path / "ai_out.json").exists()

        rows = repo.list_recommendations(as_of_date="2026-10-15")
        assert len(rows) == 3
        hashes = {r["prompt_hash"] for r in rows}
        assert len(hashes) == 1
        by_sym = {r["symbol"]: r for r in rows}
        assert by_sym["603175.SH"]["ump_status"] == "pass"
        assert by_sym["002579.SZ"]["ump_status"] == "downgrade"
        assert by_sym["000002.SZ"]["ump_status"] == "veto"
        assert by_sym["000002.SZ"]["final_rating"] == "回避"
        # veto 后必须联动将 t1_plan 强制转为 watch_only 空仓
        assert by_sym["000002.SZ"]["dashboard"]["t1_plan"]["entry_mode"] == "watch_only"
        assert by_sym["000002.SZ"]["dashboard"]["t1_plan"]["position_ratio"] == 0.0


class TestAntigravityBridge:
    """测试 Antigravity 零 API 桥接模式（export / import / UMP 拦截 / 入库回测 / --export-only）。"""

    def test_bridge_export_truncates_future_news_and_embeds_schema(self, tmp_path: Path) -> None:
        from src.config import AppSettings

        settings = AppSettings(data_store_dir=tmp_path / "data_store")
        settings.ensure_directories()

        cands = [
            _make_candidate(symbol="603175.SH", name="超颖电子", latest_date="2026-10-15", final_score=86.0),
            _make_candidate(symbol="002579.SZ", name="中京电子", latest_date="2026-10-15", final_score=82.0),
            _make_candidate(symbol="601689.SH", name="拓普集团", latest_date="2026-10-15", final_score=78.0),
        ]

        def fake_news(symbol: str) -> List[Dict[str, Any]]:
            return [
                {"title": f"{symbol}合规公告", "published_at": "2026-10-14 17:00:00"},
                {"title": f"{symbol}未来剧透新闻", "published_at": "2026-10-16 09:30:00"},
                {"title": f"{symbol}相对时间快讯", "published_at": "1小时前"},
            ]

        news_agg = NewsAggregator(
            cache=DailyLocalCache(settings.cache_dir),
            min_interval_sec=0.0,
            custom_fetcher=fake_news,
        )

        out_pack = settings.data_store_dir / "pending_ai_pack.json"
        summary = export_pending_ai_pack(
            candidates=cands,
            settings=settings,
            ai_top_n=2,
            as_of_date="2026-10-15",
            offline=False,
            news_aggregator=news_agg,
            output_path=out_pack,
        )

        assert summary["status"] == "exported"
        assert summary["candidate_count"] == 2
        assert out_pack.exists()

        pack = json.loads(out_pack.read_text(encoding="utf-8"))
        assert pack["output_schema_spec"]["target_model"] == "DecisionDashboardOutput"
        assert "properties" in pack["output_schema_spec"]["json_schema"]
        example_dec = pack["output_schema_spec"]["example_decision_file"]["decisions"][0]["dashboard"]
        DecisionDashboardOutput.model_validate(example_dec)

        assert len(pack["items"]) == 2
        for it in pack["items"]:
            assert it["news"]["dropped_future_count"] == 1
            assert it["news"]["dropped_unverified_count"] == 1
            assert len(it["news"]["items"]) == 1
            assert "合规公告" in it["news"]["items"][0]["title"]
            assert "未来剧透" not in it["prompt_user_view"]

    def test_bridge_import_validates_schema_runs_ump_and_saves_real_records(self, tmp_path: Path) -> None:
        import numpy as np
        import pandas as pd

        from src.backtest.benchmark import BenchmarkStore
        from src.config import AppSettings
        from src.data.normalizer import normalize_kline_df
        from src.data.storage import ParquetDuckDBStore

        settings = AppSettings(data_store_dir=tmp_path / "data_store")
        settings.ensure_directories()

        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=20)]
        t0 = dts[5]

        def _bars(sym: str, base: float, include_tr: bool = True) -> pd.DataFrame:
            c = [base * (1.0 + 0.008 * i) for i in range(len(dts))]
            raw = pd.DataFrame(
                {
                    "symbol": sym,
                    "dt": dts,
                    "open": [x * 0.998 for x in c],
                    "high": [x * 1.025 for x in c],
                    "low": [x * 0.985 for x in c],
                    "close": c,
                    "volume": np.full(len(dts), 1e7),
                    "amount": [x * 1e7 for x in c],
                    "turnover_rate": np.full(len(dts), 5.0),
                }
            )
            return normalize_kline_df(raw, symbol=sym, include_turnover_rate=include_tr)

        p_store = ParquetDuckDBStore(settings.daily_bars_dir)
        p_store.upsert_daily_bars(
            pd.concat([_bars("603175.SH", 50.0), _bars("002579.SZ", 20.0), _bars("000002.SZ", 10.0)], ignore_index=True)
        )
        b_store = BenchmarkStore(settings.benchmarks_dir)
        b_store.save_bars(_bars("000300.SH", 4000.0, include_tr=False), symbol="000300.SH")

        cands = [
            _make_candidate(symbol="603175.SH", name="超颖电子", latest_date=t0, latest_close=52.0, final_score=85.0),
            _make_candidate(
                symbol="002579.SZ",
                name="中京电子",
                latest_date=t0,
                latest_close=20.8,
                final_score=81.0,
                latest_turnover=0.33,
                avg_turnover_5d=0.31,
                pct_chg_1d=1.2,
            ),
            _make_candidate(
                symbol="000002.SZ",
                name="扫雷股",
                latest_date=t0,
                latest_close=10.4,
                final_score=79.0,
                mine_score=60.0,
                mine_high_risk=True,
                mine_severe_hits=["立案处罚:监管"],
            ),
        ]
        pack_path = settings.data_store_dir / "pending_ai_pack.json"
        export_pending_ai_pack(
            candidates=cands,
            settings=settings,
            ai_top_n=3,
            as_of_date=t0,
            offline=True,
            output_path=pack_path,
        )

        bad_file = settings.data_store_dir / "bad_decisions.json"
        bad_file.write_text(
            json.dumps(
                {"as_of_date": t0, "decisions": [{"symbol": "603175.SH", "dashboard": _make_valid_dashboard_dict("梭哈")}]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="导入校验失败"):
            import_antigravity_decisions(
                input_path=bad_file,
                pack_path=pack_path,
                settings=settings,
                offline=True,
            )

        good_file = settings.data_store_dir / "antigravity_decisions.json"
        good_file.write_text(
            json.dumps(
                {
                    "as_of_date": t0,
                    "decisions": [
                        {"symbol": "603175.SH", "dashboard": _make_valid_dashboard_dict("强烈看多", ref_close=52.0)},
                        {"symbol": "002579.SZ", "dashboard": _make_valid_dashboard_dict("强烈看多", ref_close=20.8)},
                        {"symbol": "000002.SZ", "dashboard": _make_valid_dashboard_dict("强烈看多", ref_close=10.4)},
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        imp_res = import_antigravity_decisions(
            input_path=good_file,
            pack_path=pack_path,
            model_name="antigravity-gemini",
            settings=settings,
            offline=True,
            run_backtest=True,
        )

        assert imp_res["status"] == "imported"
        assert imp_res["model_name"] == "antigravity-gemini"
        assert imp_res["is_mock"] is False
        assert imp_res["imported_count"] == 3
        assert imp_res["saved_db_count"] == 3
        assert imp_res["ump_summary"] == {"pass": 1, "downgrade": 1, "veto": 1}
        assert (settings.data_store_dir / "ai_decisions.json").exists()
        assert imp_res["backtest_summary"]["by_horizon"]["T+5"]["evaluated_count"] == 3

        repo = RecommendationRepository(settings.sqlite_path)
        real_rows = repo.list_recommendations(as_of_date=t0, include_mock=False)
        assert len(real_rows) == 3
        by_sym = {r["symbol"]: r for r in real_rows}
        assert by_sym["603175.SH"]["model_name"] == "antigravity-gemini"
        assert by_sym["603175.SH"]["is_mock"] is False
        assert by_sym["603175.SH"]["ump_status"] == "pass"
        assert by_sym["002579.SZ"]["ump_status"] == "downgrade"
        assert by_sym["002579.SZ"]["final_rating"] == "谨慎看多"
        assert by_sym["000002.SZ"]["ump_status"] == "veto"
        assert by_sym["000002.SZ"]["final_rating"] == "回避"

    def test_run_daily_export_only_skips_external_llm_and_notify(self, tmp_path: Path) -> None:
        import numpy as np
        import pandas as pd

        from scripts.run_daily import DailyRunConfig, run_daily_pipeline
        from src.config import AppSettings
        from src.data.normalizer import normalize_kline_df
        from src.data.storage import ParquetDuckDBStore

        settings = AppSettings(data_store_dir=tmp_path / "data_store")
        settings.ensure_directories()

        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=90)]
        x = np.arange(len(dts), dtype=np.float64)
        c = 30.0 + np.sin(x * 0.25) * 1.8 + x * 0.12
        c[-3] = c[-4] * 1.07
        df = normalize_kline_df(
            pd.DataFrame(
                {
                    "symbol": "603175.SH",
                    "dt": dts,
                    "open": c * 0.985,
                    "high": c * 1.032,
                    "low": c * 0.968,
                    "close": c,
                    "volume": np.full(len(dts), 1.5e7),
                    "amount": c * 1.5e7,
                    "turnover_rate": np.full(len(dts), 6.2),
                }
            ),
            symbol="603175.SH",
            include_turnover_rate=True,
        )
        ParquetDuckDBStore(settings.daily_bars_dir).upsert_daily_bars(df)

        res = run_daily_pipeline(
            settings=settings,
            config=DailyRunConfig(
                target_date="2026-11-29",
                force=True,
                skip_sync=True,
                offline=True,
                export_only=True,
                ai_top_n=3,
                export_charts=1,
            ),
        )
        assert res["status"] == "exported_pending_pack"
        assert res["skipped_steps"] == ["external_llm", "webhook_notify"]
        assert Path(res["step3_bridge_export"]["output_path"]).exists()
        assert not (settings.data_store_dir / "ai_decisions.json").exists()


class TestMarketRegimeGateAndHybridPrompt:
    """测试大盘体制门控 UMP 护栏、v2.1 混合两段式 Prompt 注入与防未来函数缓存隔离。"""

    def test_v21_prompt_embeds_hybrid_rules_and_market_regime(self) -> None:
        cand = _make_candidate(mine_score=65.0, mine_high_risk=False)
        cand["mine_clearance"]["risk_tier"] = "yellow_warn"
        nb = NewsBundle(symbol="603175.SH", as_of_date="2026-11-30", status="empty", items=[])
        regime = {
            "status": "ok",
            "level": "strong",
            "color": "green",
            "label": "主线强攻期",
            "position_cap": "100% 单票满仓出击（启用混合两段式）",
            "above_ma20_count": 5,
            "valid_indices": 5,
            "as_of_date": "2026-11-30",
        }
        msgs, ver, _ = build_decision_messages(cand, nb, as_of_date="2026-11-30", market_regime=regime)
        assert ver == "v2_trend_staged_v3.1"
        assert "V2_TREND" in msgs[0]["content"]
        assert "固定 T+3" in msgs[0]["content"]
        assert "[-1.5%, +8.0%]" in msgs[0]["content"]
        assert "[-1.5%, +3.0%]" in msgs[0]["content"]
        assert "MA10" in msgs[0]["content"]
        assert "绿灯 主线强攻期" in msgs[1]["content"]
        assert "黄牌警示" in msgs[1]["content"]

    def test_ump_market_regime_gate_weak_veto_neutral_downgrade_strong_pass(self) -> None:
        from src.ai_agent.ump import reconcile_t1_plan_with_ump

        ump = UMPRiskUmpire()
        cand = _make_candidate(latest_close=50.0)
        dash = DecisionDashboardOutput.model_validate(_make_valid_dashboard_dict("强烈看多", ref_close=50.0))

        # 1. 红灯弱市（1/5 站上 MA20）→ 一票否决强转空仓 watch_only
        weak_regime = {
            "status": "ok",
            "level": "weak",
            "color": "red",
            "label": "弱势冰点防守期",
            "above_ma20_count": 1,
            "valid_indices": 5,
            "as_of_date": "2026-10-15",
        }
        v_weak = ump.evaluate(cand, dash, market_regime=weak_regime)
        assert v_weak.status == "veto"
        assert v_weak.final_rating == "回避"
        assert any(h.rule_code == "GATE_MARKET_REGIME_WEAK" for h in v_weak.hits)
        d_weak = reconcile_t1_plan_with_ump(dash, v_weak, ref_close=50.0)
        assert d_weak.t1_plan.entry_mode == "watch_only"
        assert d_weak.t1_plan.position_ratio == 0.0

        # 2. 黄灯震荡（2/5 站上 MA20）→ 追高突破降级并收紧为分时承接低吸
        neutral_regime = {
            "status": "ok",
            "level": "neutral",
            "color": "yellow",
            "label": "结构轮动期",
            "above_ma20_count": 2,
            "valid_indices": 5,
            "as_of_date": "2026-10-15",
        }
        v_neu = ump.evaluate(cand, dash, market_regime=neutral_regime)
        assert v_neu.status == "downgrade"
        assert v_neu.final_rating == "谨慎看多"
        assert any(h.rule_code == "GATE_MARKET_REGIME_NEUTRAL" for h in v_neu.hits)
        d_neu = reconcile_t1_plan_with_ump(dash, v_neu, ref_close=50.0)
        assert d_neu.t1_plan.entry_mode == "intraday_pullback"

        # 3. 绿灯主线强攻（5/5 站上 MA20 且非高潮日）→ 完整放行
        strong_regime = {
            "status": "ok",
            "level": "strong",
            "color": "green",
            "label": "主线强攻期",
            "above_ma20_count": 5,
            "valid_indices": 5,
            "avg_pct_chg_1d": 0.65,
            "is_climax_day": False,
            "as_of_date": "2026-10-15",
        }
        v_str = ump.evaluate(cand, dash, market_regime=strong_regime)
        assert v_str.status == "pass"
        assert v_str.final_rating == "强烈看多"

        # 4. 大盘单日普涨高潮（宽基均涨 >= +1.5%）→ 防一致兑现，自动降级收紧为分时低吸
        climax_regime = {**strong_regime, "avg_pct_chg_1d": 2.4, "is_climax_day": True}
        v_climax = ump.evaluate(cand, dash, market_regime=climax_regime)
        assert v_climax.status == "downgrade"
        assert any(h.rule_code == "GATE_MARKET_CLIMAX_DAY" for h in v_climax.hits)
        assert reconcile_t1_plan_with_ump(dash, v_climax, ref_close=50.0).t1_plan.entry_mode == "intraday_pullback"

        # 5. T0 短期乖离过度透支（bias_ma5_pct > 12%）→ 降级收紧为分时低吸
        cand_over = _make_candidate(latest_close=50.0, bias_ma5_pct=13.8)
        v_over = ump.evaluate(cand_over, dash, market_regime=strong_regime)
        assert v_over.status == "downgrade"
        assert any(h.rule_code == "TRAP_SHORT_TERM_OVEREXTENDED" for h in v_over.hits)
        assert reconcile_t1_plan_with_ump(dash, v_over, ref_close=50.0).t1_plan.entry_mode == "intraday_pullback"

    def test_hybrid_exit_open_gap_calm_filter(self) -> None:
        import pandas as pd
        from src.backtest.evaluator import simulate_trend_ride_exit

        prior_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=20)]
        prior_bars = [{"dt": d, "open": 10.0, "high": 10.3, "low": 9.8, "close": 10.0} for d in prior_dts]
        fut_chase = [{"dt": "2026-10-01", "open": 10.45, "high": 10.6, "low": 10.1, "close": 10.2}]
        fut_nuke = [{"dt": "2026-10-01", "open": 9.70, "high": 9.9, "low": 9.5, "close": 9.6}]
        fut_calm = [
            {"dt": "2026-10-01", "open": 10.10, "high": 10.5, "low": 10.0, "close": 10.4},
            {"dt": "2026-10-02", "open": 10.40, "high": 10.8, "low": 10.3, "close": 10.7},
        ]
        r_chase = simulate_trend_ride_exit(prior_bars, fut_chase, t0_close=10.0, open_gap_range_pct=(-1.5, 2.0))
        r_nuke = simulate_trend_ride_exit(prior_bars, fut_nuke, t0_close=10.0, open_gap_range_pct=(-1.5, 2.0))
        r_calm = simulate_trend_ride_exit(prior_bars, fut_calm, t0_close=10.0, open_gap_range_pct=(-1.5, 2.0))
        assert r_chase["status"] == "skipped_open_gap"
        assert r_nuke["status"] == "skipped_open_gap"
        assert r_calm["status"] == "evaluated"

    def test_load_safe_market_regime_blocks_future_cache_leak(self, tmp_path: Path) -> None:
        from src.data.market_regime import load_safe_market_regime

        ds = tmp_path / "data_store"
        ds.mkdir(parents=True, exist_ok=True)
        # 写入一个未来日期（2026-11-30）的绿灯大盘缓存
        (ds / "market_regime_latest.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "level": "strong",
                    "color": "green",
                    "label": "主线强攻期",
                    "above_ma20_count": 5,
                    "valid_indices": 5,
                    "as_of_date": "2026-11-30",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        # 回放更早日期（2026-10-15）绝不能泄露 11-30 的缓存
        assert load_safe_market_regime(ds, as_of_date="2026-10-15") is None
        # 当日期精确匹配 2026-11-30 时允许复用
        matched = load_safe_market_regime(ds, as_of_date="2026-11-30")
        assert matched is not None and matched["level"] == "strong"
