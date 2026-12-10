"""Phase 1 融合单元测试：反量化打板观察雷达（四大死亡雷区 + M1/M2/M3 + 2万元单票口径 + 大盘门控 + Fuyao/Web 端到端）。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backtest.limit_up_evaluator import parse_limit_up_model_groups
from src.config import AppSettings, SmallCapRiskConfig
from src.data.providers.fuyao_provider import FuyaoProvider, date_to_shanghai_ms
from src.data.rate_limit import DailyLocalCache
from src.factors.limit_up import (
    classify_limit_up_candidate,
    evaluate_limit_up_pool,
    time_to_minutes,
)
from src.web.app import create_app
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    """构造完全离线隔离的配置实例。"""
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
        fuyao_api_key="sk-test-limitup",
        **overrides,
    )
    cfg.ensure_directories()
    return cfg


class TestLimitUpCoreRules:
    """测试四大死亡雷区、M1+/M1/M2/M3 黄金模型、题材词频与 2 万元单票满仓口径。"""

    def test_four_fatal_traps_and_golden_models(self) -> None:
        assert time_to_minutes("09:45:12") == 585
        assert time_to_minutes("14:30") == 870
        assert time_to_minutes("bad") == 9999

        # M1+ 顶级温和换手放量板
        m1_feat = {
            "lu_min": 10 * 60 + 5,
            "amp_pct": 4.8,
            "vr_1": 2.1,
            "turn_yi": 6.5,
            "is_one_word": False,
            "open_times": 0,
            "board_cnt": 2,
            "seal_wan": 6800.0,
        }
        models, traps, rule = classify_limit_up_candidate(m1_feat, sh_ret_pct=0.20)
        assert not traps
        assert any("M1+" in m for m in models)
        assert "+1%~+6%" in rule

        # 雷区 1：尾盘偷袭 >= 14:30
        _, t1, _ = classify_limit_up_candidate({**m1_feat, "lu_min": 14 * 60 + 35}, sh_ret_pct=0.1)
        assert any("雷区1" in x for x in t1)

        # 雷区 2：一字/窄幅 < 2%
        _, t2, _ = classify_limit_up_candidate({**m1_feat, "amp_pct": 1.2}, sh_ret_pct=0.1)
        assert any("雷区2" in x for x in t2)

        # 雷区 3：上证高潮日 > +0.5%
        m3_models, t3, _ = classify_limit_up_candidate(m1_feat, sh_ret_pct=0.85)
        assert not m3_models
        assert any("雷区3" in x for x in t3)

        # 雷区 4：大成交中军 >= 30 亿
        _, t4, _ = classify_limit_up_candidate({**m1_feat, "turn_yi": 35.0}, sh_ret_pct=0.1)
        assert any("雷区4" in x for x in t4)

        # 附加拦截：微盘低流动性 < 1.2 亿
        _, t5, _ = classify_limit_up_candidate({**m1_feat, "turn_yi": 0.9}, sh_ret_pct=0.1)
        assert any("微盘低流动性" in x for x in t5)

        # M2 烂板弱转强 + M3 四板真龙
        m23_feat = {**m1_feat, "amp_pct": 8.5, "open_times": 5, "board_cnt": 4}
        m23, t23, _ = classify_limit_up_candidate(m23_feat, sh_ret_pct=-0.2)
        assert not t23
        assert any("M2" in m for m in m23)
        assert any("M3" in m for m in m23)

    def test_evaluate_pool_filters_non_main_board_checks_affordability_and_regime_gate(self) -> None:
        pool = [
            # 合格主板 M1+ 标的（现价 22 元，2 万单票买得起）
            {
                "thscode": "600487.SH",
                "name": "亨通光电",
                "limit_up_time": "09:50:00",
                "open_times": 0,
                "seal_money": 6500_0000,
                "continue_day_cnt": 2,
                "limit_up_reason": "光通信+算力",
            },
            # 高价主板 M1 标的（现价 220 元，2 万账户买不起 1 手 -> 标 affordable=False）
            {
                "thscode": "600519.SH",
                "name": "高价测试",
                "limit_up_time": "10:10:00",
                "open_times": 0,
                "seal_money": 8000_0000,
                "continue_day_cnt": 1,
                "limit_up_reason": "算力+白酒",
            },
            # 创业板与 ST 必须源头剔除
            {"thscode": "300750.SZ", "name": "创业板测试", "limit_up_time": "09:35:00", "limit_up_reason": "算力"},
            {"thscode": "600123.SH", "name": "*ST测试", "limit_up_time": "09:35:00", "limit_up_reason": "算力"},
            # 尾盘板淘汰
            {
                "thscode": "002156.SZ",
                "name": "通富微电",
                "limit_up_time": "14:42:00",
                "open_times": 1,
                "seal_money": 3000_0000,
                "continue_day_cnt": 1,
                "limit_up_reason": "算力+半导体",
            },
        ]
        bars = {
            "600487.SH": [
                {"open": 19.5, "high": 20.1, "low": 19.4, "close": 20.0, "volume": 10_000_000, "amount": 2.0e8},
                {"open": 21.1, "high": 22.0, "low": 21.0, "close": 22.0, "volume": 20_000_000, "amount": 4.4e8},
            ],
            "600519.SH": [
                {"open": 198.0, "high": 201.0, "low": 197.0, "close": 200.0, "volume": 2_000_000, "amount": 4.0e8},
                {"open": 211.0, "high": 220.0, "low": 210.0, "close": 220.0, "volume": 3_500_000, "amount": 7.5e8},
            ],
            "002156.SZ": [
                {"open": 24.5, "high": 25.1, "low": 24.4, "close": 25.0, "volume": 8_000_000, "amount": 2.0e8},
                {"open": 26.2, "high": 27.5, "low": 26.0, "close": 27.5, "volume": 14_000_000, "amount": 3.8e8},
            ],
        }
        weak_regime = {"level": "weak", "color": "red", "label": "弱势冰点防守期", "above_ma20_count": 1, "valid_indices": 5}
        res = evaluate_limit_up_pool(
            pool,
            bars,
            sh_ret_pct=0.15,
            risk_cfg=SmallCapRiskConfig(account_capital=20000.0),
            max_stock_price=155.0,
            market_regime=weak_regime,
        )

        # 仅 3 只主板非 ST（创业板与 *ST 被过滤）
        assert res["total_main_board"] == 3
        assert res["gold_count"] == 2
        assert res["vetoed_count"] == 1
        # 买得起的标的排在买不起的标的之前
        assert res["gold_candidates"][0]["symbol"] == "600487.SH"
        assert res["gold_candidates"][0]["affordable"] is True
        assert res["gold_candidates"][0]["position_plan"]["shares"] == 800
        assert res["gold_candidates"][1]["symbol"] == "600519.SH"
        assert res["gold_candidates"][1]["affordable"] is False
        assert "买不起" in res["gold_candidates"][1]["affordability_warning"] or "不足买 1 手" in res["gold_candidates"][1]["affordability_warning"]
        # 热门题材词频统计生效
        assert res["top_themes"][0]["theme"] == "算力"
        assert res["top_themes"][0]["count"] == 3
        # 红灯弱市门控生效
        assert res["regime_gate"]["allow_attack"] is False
        assert "空仓观望" in res["regime_gate"]["gate_advice"]

    def test_empirical_traps_seal_ratio_czsc_m3_and_m4_model(self) -> None:
        """验证 187 日消融实证新增硬规则：封成比薄封、缠论顶背驰、M3 高标爆量、扫雷红牌及 M1/M4 分级。"""
        base = {
            "lu_min": 10 * 60 + 5,
            "amp_pct": 4.8,
            "vr_1": 2.0,
            "turn_yi": 13.18,
            "turn_pct": 12.0,
            "is_one_word": False,
            "open_times": 0,
            "board_cnt": 1,
            "seal_wan": 5000.0,
            "czsc_top_div": False,
            "czsc_zs_pos": "in_zs",
            "cyq_profit_pct": 65.0,
            "mine_red_veto": False,
        }

        # 雷区 5：模拟天创股份型“大成交极薄封”（19.1万 / 13.18亿 = 0.01% < 1.5% 且 < 3000万）
        _, traps_thin = classify_limit_up_candidate({**base, "seal_wan": 19.1}, sh_ret_pct=0.0)[:2]
        assert any("雷区5:盘口薄封" in x for x in traps_thin)

        # 同成交额但封单 >= 3000 万不误杀
        m_ok, traps_ok, _ = classify_limit_up_candidate({**base, "seal_wan": 3200.0}, sh_ret_pct=0.0)
        assert not traps_ok
        assert any("M1+" in m for m in m_ok)

        # 雷区 6：缠论日线或周线顶背驰
        _, traps_div, _ = classify_limit_up_candidate({**base, "czsc_top_div": True}, sh_ret_pct=0.0)
        assert any("雷区6:缠论顶背驰" in x for x in traps_div)

        # 雷区 7：换手率天花板（>25% 全板拦截，无论首板还是高标）
        _, traps_m3_over, _ = classify_limit_up_candidate({**base, "board_cnt": 4, "turn_pct": 28.5}, sh_ret_pct=0.0)
        assert any("雷区7" in x and "高标天量风险" in x for x in traps_m3_over)
        _, traps_first_over, _ = classify_limit_up_candidate({**base, "board_cnt": 1, "turn_pct": 26.2}, sh_ret_pct=0.0)
        assert any("雷区7:天量爆换手" in x for x in traps_first_over)
        m3_ok, traps_m3_ok, _ = classify_limit_up_candidate({**base, "board_cnt": 4, "turn_pct": 18.0}, sh_ret_pct=0.0)
        assert not traps_m3_ok
        assert any("M3" in m for m in m3_ok)

        # 新模型 M5：低位放量起爆首板（board_cnt==1, vr_5>=2.5, 低位, 换手<=15%）
        m5_ok, traps_m5, rule_m5 = classify_limit_up_candidate(
            {**base, "board_cnt": 1, "amp_pct": 7.5, "vr_5": 3.2, "below_ma20": True, "turn_pct": 11.0},
            sh_ret_pct=0.0,
        )
        assert not traps_m5
        assert any("M5" in m for m in m5_ok)
        assert parse_limit_up_model_groups(True, m5_ok) == ["M5"]
        assert "+1%~+6%" in rule_m5

        # 高换手(>15%)或非首板不得误命中 M5
        m5_hi_turn, _, _ = classify_limit_up_candidate(
            {**base, "board_cnt": 1, "amp_pct": 7.5, "vr_5": 3.2, "below_ma20": True, "turn_pct": 16.5},
            sh_ret_pct=0.0,
        )
        assert not any("M5" in m for m in m5_hi_turn)

        # 巨量分歧板（vr_5 >= 5.0）：保留模型命中但强制切换弱转强次日纪律
        m5_huge, traps_huge, rule_huge = classify_limit_up_candidate(
            {**base, "board_cnt": 1, "vr_5": 5.8, "below_ma20": True, "turn_pct": 13.0},
            sh_ret_pct=0.0,
        )
        assert not traps_huge
        assert m5_huge
        assert "巨量分歧板" in rule_huge and "弱转强" in rule_huge

        # 通达信扫雷红牌否决
        _, traps_mine, _ = classify_limit_up_candidate({**base, "mine_red_veto": True}, sh_ret_pct=0.0)
        assert any("扫雷红牌高危" in x for x in traps_mine)

        # M1+ 缠论中枢上方识别增强
        m1_zs, traps_zs, _ = classify_limit_up_candidate({**base, "czsc_zs_pos": "above_zs"}, sh_ret_pct=0.0)
        assert not traps_zs
        assert any("缠论中枢上方" in m for m in m1_zs)

        # 新模型 M4：严格限制仅首板(board_cnt==1)且 CYQ 获利筹码 < 35% 触发，二板以上绝不触发
        m4_first, traps_m4, _ = classify_limit_up_candidate(
            {**base, "board_cnt": 1, "amp_pct": 7.5, "cyq_profit_pct": 22.0},
            sh_ret_pct=0.0,
        )
        assert not traps_m4
        assert any("M4" in m for m in m4_first)
        assert parse_limit_up_model_groups(True, m4_first) == ["M4"]
        assert parse_limit_up_model_groups(False, m4_first) == ["VETOED_CONTROL"]

        m4_second, _, _ = classify_limit_up_candidate(
            {**base, "board_cnt": 2, "amp_pct": 7.5, "cyq_profit_pct": 22.0},
            sh_ret_pct=0.0,
        )
        assert not any("M4" in m for m in m4_second)

    def test_evaluate_pool_enriches_long_history_czsc_cyq_turnover_mainline_and_mine(self) -> None:
        """验证 90 日完整历史下 evaluate_limit_up_pool 联动缠论/CYQ/换手/主线/财报/扫雷并正确分级淘汰与预警。"""
        dts = pd.bdate_range("2026-07-01", periods=90)
        # 构造一段由高点温和回调后企稳走强的首板（确保 CYQ 低位或健康多头，且无顶背驰）
        closes_ok = [20.0 + (i % 7) * 0.15 for i in range(88)] + [21.0, 23.1]
        df_ok = pd.DataFrame(
            {
                "symbol": "600501.SH",
                "dt": dts,
                "open": [c * 0.99 for c in closes_ok[:-1]] + [22.2],
                "high": [c * 1.02 for c in closes_ok[:-1]] + [23.1],
                "low": [c * 0.98 for c in closes_ok[:-1]] + [22.0],
                "close": closes_ok,
                "volume": [6_000_000.0] * 89 + [12_000_000.0],
                "amount": [1.3e8] * 89 + [2.7e8],
            }
        )
        closes_bad = [15.0 + i * 0.05 for i in range(89)] + [21.4]
        df_bad = df_ok.copy()
        df_bad["symbol"] = "600502.SH"
        df_bad["close"] = closes_bad
        df_bad["amount"] = [1.0e8] * 89 + [1.2e9]

        pool = [
            {
                "thscode": "600501.SH",
                "name": "航天晨光测试",
                "limit_up_time": "10:05:00",
                "open_times": 0,
                "seal_money": 5400_0000,
                "continue_day_cnt": 1,
                "limit_up_reason": "商业航天",
            },
            {
                "thscode": "600502.SH",
                "name": "薄封高危测试",
                "limit_up_time": "10:12:00",
                "open_times": 0,
                "seal_money": 18_0000,  # 18万 / 12亿 = 0.02% -> 雷区5
                "continue_day_cnt": 1,
                "limit_up_reason": "杂毛",
            },
        ]
        res = evaluate_limit_up_pool(
            pool,
            {"600501.SH": df_ok, "600502.SH": df_bad},
            sh_ret_pct=0.05,
            float_shares_map={"600501.SH": 100_000_000.0, "600502.SH": 100_000_000.0},
            mainline_concepts_map={"600501.SH": ["商业航天", "军工电子"]},
            financials_map={
                "600501.SH": {"report": "2026-3", "report_label": "2026Q3", "is_loss": True, "net_profit_yoy_pct": -15.0}
            },
            mine_map={
                "600501.SH": {"status": "ok", "score": 65.0, "has_high_risk": False, "severe_hits": []},
                "600502.SH": {"status": "ok", "score": 45.0, "has_high_risk": True, "severe_hits": ["立案处罚:证监会"]},
            },
            hot_signals_map={
                "600501.SH": {"hot_rank": 12, "skyrocket_rank": 5, "is_skyrocket": True, "rank_change": 15}
            },
        )
        # 对照无亏损财报版本：验证 V2 纯技术打板彻底取消 is_loss 扣分与亏损警告
        res_no_fin = evaluate_limit_up_pool(
            pool,
            {"600501.SH": df_ok, "600502.SH": df_bad},
            sh_ret_pct=0.05,
            float_shares_map={"600501.SH": 100_000_000.0, "600502.SH": 100_000_000.0},
            mainline_concepts_map={"600501.SH": ["商业航天", "军工电子"]},
            financials_map=None,
            mine_map={
                "600501.SH": {"status": "ok", "score": 65.0, "has_high_risk": False, "severe_hits": []},
                "600502.SH": {"status": "ok", "score": 45.0, "has_high_risk": True, "severe_hits": ["立案处罚:证监会"]},
            },
            hot_signals_map={
                "600501.SH": {"hot_rank": 12, "skyrocket_rank": 5, "is_skyrocket": True, "rank_change": 15}
            },
        )
        assert res["radar_version"] == "v2_pure_tech"
        assert res["gold_count"] == 1
        gold = res["gold_candidates"][0]
        assert gold["symbol"] == "600501.SH"
        assert gold["turnover_pct"] == pytest.approx(12.0)
        assert gold["seal_ratio_pct"] == pytest.approx(20.0)
        assert gold["vr_5"] == pytest.approx(2.0)
        assert gold["hot_signal"] is True
        assert gold["skyrocket_rank"] == 5
        assert gold["cyq_profit_pct"] is not None
        assert gold["czsc_summary"] is not None
        assert gold["mainline_matched"] == ["商业航天", "军工电子"]
        assert any("扫雷黄牌" in w for w in gold["tech_warnings"])
        # 核心断言：常规季报亏损不再触发警告、不再扣分
        assert not any("亏损" in w for w in gold["tech_warnings"])
        assert gold["score"] == res_no_fin["gold_candidates"][0]["score"]

        assert res["vetoed_count"] == 1
        veto = res["vetoed_samples"][0]
        assert veto["symbol"] == "600502.SH"
        assert any("雷区5:盘口薄封" in t for t in veto["fatal_traps"])
        assert any("扫雷红牌高危" in t for t in veto["fatal_traps"])

    def test_v2_pure_tech_scoring_theme_echelon_turnover_warning_and_hot_bonus(self) -> None:
        """验证 V2 纯技术评分：同题材梯队 >=3 家 +8、高换手 18~25% 扣 -10 与预警、飙升榜 +6。"""
        dts = pd.bdate_range("2026-08-01", periods=35)
        closes = [10.0] * 34 + [11.0]
        vols = [5_000_000.0] * 34 + [15_000_000.0]  # vr_5 = 3.0x
        df_base = pd.DataFrame(
            {
                "symbol": "600601.SH",
                "dt": dts,
                "open": [10.0] * 34 + [10.5],
                "high": [10.1] * 34 + [11.0],
                "low": [9.9] * 34 + [10.4],
                "close": closes,
                "volume": vols,
                "amount": [0.5e8] * 34 + [1.65e8],
            }
        )
        # 构造 3 只同属“商业航天”的涨停股（形成 3 家梯队）
        pool = [
            {"thscode": f"60060{i}.SH", "name": f"航天{i}", "limit_up_time": "09:50:00", "open_times": 0, "seal_money": 5000_0000, "continue_day_cnt": 1, "limit_up_reason": "商业航天+低空经济"}
            for i in (1, 2, 3)
        ]
        bars = {}
        for i in (1, 2, 3):
            d = df_base.copy()
            d["symbol"] = f"60060{i}.SH"
            bars[f"60060{i}.SH"] = d

        # 600601 换手 10% (健康 +8) + 飙升榜 (+6)；600602 换手 21% (高换手警戒 -10)；600603 换手 10% 无飙升榜
        res = evaluate_limit_up_pool(
            pool,
            bars,
            sh_ret_pct=0.0,
            float_shares_map={
                "600601.SH": 150_000_000.0,  # 15M/150M = 10%
                "600602.SH": 71_428_571.0,   # 15M/71.4M = 21%
                "600603.SH": 150_000_000.0,  # 10%
            },
            hot_signals_map={"600601.SH": {"skyrocket_rank": 3, "is_skyrocket": True}},
        )
        by_sym = {r["symbol"]: r for r in res["gold_candidates"]}
        assert by_sym["600601.SH"]["theme_board_count"] == 3
        assert by_sym["600601.SH"]["vr_5"] == pytest.approx(3.0)
        assert any("M5" in m for m in by_sym["600601.SH"]["models_hit"])
        assert by_sym["600601.SH"]["score"] - by_sym["600603.SH"]["score"] == 6
        assert any("高换手警戒" in w for w in by_sym["600602.SH"]["tech_warnings"])
        # 600603 健康换手(+8) vs 600602 高换手(-10)，相差 18 分
        assert by_sym["600603.SH"]["score"] - by_sym["600602.SH"]["score"] == 18


class TestLimitUpFuyaoAndWebIntegration:
    """测试 Fuyao 涨停池分页接口、防未来日历截断及 FastAPI 雷达端点。"""

    def test_fuyao_limit_up_endpoints_and_web_api(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/a-share/calendar/trading-days":
                # 故意包含未来年底日期，验证 scan_limit_up_radar 严格截断 <= today
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": ["2026-11-27", "2026-11-30", "2099-12-31"]}},
                )
            if path == "/api/a-share/special-data/limit-up-pool":
                page = int(request.url.params.get("page", "1"))
                if page == 1:
                    return httpx.Response(
                        200,
                        json={
                            "code": 0,
                            "data": {
                                "item": [
                                    {
                                        "thscode": "600487.SH",
                                        "name": "亨通光电",
                                        "limit_up_time": "09:48:00",
                                        "open_times": 0,
                                        "seal_money": 7200_0000,
                                        "continue_day_cnt": 2,
                                        "limit_up_reason": "光通信+算力",
                                    }
                                ]
                            },
                        },
                    )
                return httpx.Response(200, json={"code": 0, "data": {"item": []}})
            if path == "/api/a-share/special-data/limit-up-statistics":
                return httpx.Response(200, json={"code": 0, "data": {"limit_up_count": 42, "limit_down_count": 3}})
            if path == "/api/a-share-index/prices/historical-batch":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "item": [
                                {
                                    "thscode": "000001.SH",
                                    "item": [
                                        {"date_ms": date_to_shanghai_ms("2026-11-27"), "open": 3300, "high": 3310, "low": 3290, "close": 3300, "volume": 1e9, "turnover": 4e11},
                                        {"date_ms": date_to_shanghai_ms("2026-11-30"), "open": 3302, "high": 3315, "low": 3295, "close": 3306, "volume": 1.1e9, "turnover": 4.2e11},
                                    ],
                                }
                            ]
                        },
                    },
                )
            if path == "/api/a-share/prices/historical-batch":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "item": [
                                {
                                    "thscode": "600487.SH",
                                    "item": [
                                        {"date_ms": date_to_shanghai_ms("2026-11-27"), "open": 19.6, "high": 20.1, "low": 19.5, "close": 20.0, "volume": 10_000_000, "turnover": 2.0e8},
                                        {"date_ms": date_to_shanghai_ms("2026-11-30"), "open": 21.1, "high": 22.0, "low": 21.0, "close": 22.0, "volume": 22_000_000, "turnover": 4.8e8},
                                    ],
                                }
                            ]
                        },
                    },
                )
            return httpx.Response(404, json={"code": 404})

        cfg = _make_isolated_settings(tmp_path)
        client_http = httpx.Client(base_url="https://fuyao.mock", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(api_key="sk-mock", api_base="https://fuyao.mock", min_interval_sec=0.0, http_client=client_http)
        # 直接通过真实 fuyao_provider 注入，确保完整走通 _build_fuyao_client() 的二元组解包逻辑
        svc = DashboardService(settings=cfg, fuyao_provider=fuyao)

        try:
            app = create_app(settings=cfg, service=svc)
            tc = TestClient(app)

            # 1. 首次未扫描时 GET 返回标准空结构
            r_empty = tc.get("/api/limit-up/radar")
            assert r_empty.status_code == 200
            assert r_empty.json()["has_data"] is False

            # 2. 执行扫描（不传日期，自动截断 2099-12-31 并选中 2026-11-30）
            r_scan = tc.post("/api/actions/scan-limit-up", json={"max_stocks": 50})
            assert r_scan.status_code == 200
            body = r_scan.json()
            assert body["status"] == "ok"
            assert body["trade_date"] == "2026-11-30"
            assert body["sh_ret_pct"] == pytest.approx(0.18)
            assert body["gold_count"] == 1
            assert body["gold_candidates"][0]["symbol"] == "600487.SH"
            assert body["limit_stats"]["limit_up_count"] == 42

            # 3. 再次 GET 读取落盘缓存
            r_cached = tc.get("/api/limit-up/radar")
            assert r_cached.status_code == 200
            assert r_cached.json()["has_data"] is True
            assert r_cached.json()["gold_count"] == 1
        finally:
            client_http.close()

    def test_scan_limit_up_radar_loads_offline_float_shares_mainline_and_cached_mine(self, tmp_path: Path) -> None:
        """验证 scan_limit_up_radar 拉取 360d 长周期 K 线并严格按 <= eff_date 零前视装配股本/主线/扫雷/财报。"""
        cfg = _make_isolated_settings(tmp_path)
        cache = DailyLocalCache(cfg.cache_dir)

        # 构造 90 根历史日线（最后一日 2026-11-30 涨停）
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-07-28", periods=90)]
        trade_dt = dts[-1]
        prev_dt = dts[-2]

        # 预置零前视与“故意埋伏的未来日期”缓存，验证绝不偷看未来数据
        adata_ok_dir = cfg.cache_dir / "adata" / trade_dt
        adata_ok_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"symbol": "600487.SH", "float_shares": 100_000_000.0}]).to_parquet(
            adata_ok_dir / "float_shares_map.parquet", index=False
        )
        pd.DataFrame([{"score": 65.0, "f_type": "减持", "s_type": "股东减持", "reason": "黄牌警告"}]).to_parquet(
            adata_ok_dir / "mine_clearance_tdx_600487.parquet", index=False
        )

        future_dir = cfg.cache_dir / "adata" / "2099-12-31"
        future_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"symbol": "600487.SH", "float_shares": 999_999_999.0}]).to_parquet(
            future_dir / "float_shares_map.parquet", index=False
        )
        pd.DataFrame([{"score": 10.0, "f_type": "退市风险", "reason": "未来红牌不应命中"}]).to_parquet(
            future_dir / "mine_clearance_tdx_600487.parquet", index=False
        )

        # 预置同花顺财报缓存（按 2026-3 报告期）与领涨主线快照
        cache.set_json(
            "fuyao_financials",
            "600487.SH",
            {
                "report": "2026-3",
                "report_label": "2026Q3",
                "revenue_yoy_pct": 22.5,
                "net_profit_yoy_pct": 31.4,
                "roe_deduct_pct": 12.8,
                "gross_margin_pct": 28.0,
                "is_loss": False,
                "risk_flags": [],
            },
            cache_date="2026-3",
        )
        (cfg.data_store_dir / "mainline_top15_top10_latest.json").write_text(
            json.dumps(
                {
                    "as_of_date": trade_dt,
                    "concepts": [{"concept_name": "光通信算力", "items": [{"symbol": "600487.SH"}]}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        closes = [20.0 + (i % 6) * 0.1 for i in range(len(dts) - 2)] + [20.0, 22.0]
        k_items = []
        for idx, dt_s in enumerate(dts):
            c = closes[idx]
            is_last = idx == len(dts) - 1
            k_items.append(
                {
                    "date_ms": date_to_shanghai_ms(dt_s),
                    "open": 21.1 if is_last else c * 0.99,
                    "high": 22.0 if is_last else c * 1.02,
                    "low": 21.0 if is_last else c * 0.98,
                    "close": c,
                    "volume": 12_000_000.0 if is_last else 6_000_000.0,
                    "turnover": 2.64e8 if is_last else 1.2e8,
                }
            )

        called_paths: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            called_paths.append(path)
            if path == "/api/a-share/special-data/limit-up-pool":
                page = int(request.url.params.get("page", "1"))
                if page == 1:
                    return httpx.Response(
                        200,
                        json={
                            "code": 0,
                            "data": {
                                "item": [
                                    {
                                        "thscode": "600487.SH",
                                        "name": "亨通光电",
                                        "limit_up_time": "09:48:00",
                                        "open_times": 0,
                                        "seal_money": 5280_0000,
                                        "continue_day_cnt": 2,
                                        "limit_up_reason": "光通信+算力",
                                    }
                                ]
                            },
                        },
                    )
                return httpx.Response(200, json={"code": 0, "data": {"item": []}})
            if path == "/api/a-share/special-data/limit-up-statistics":
                return httpx.Response(200, json={"code": 0, "data": {"limit_up_count": 38, "limit_down_count": 2}})
            if path == "/api/a-share-index/prices/historical-batch":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "item": [
                                {
                                    "thscode": "000001.SH",
                                    "item": [
                                        {"date_ms": date_to_shanghai_ms(prev_dt), "open": 3300, "high": 3310, "low": 3290, "close": 3300, "volume": 1e9, "turnover": 4e11},
                                        {"date_ms": date_to_shanghai_ms(trade_dt), "open": 3302, "high": 3315, "low": 3295, "close": 3305, "volume": 1.1e9, "turnover": 4.2e11},
                                    ],
                                }
                            ]
                        },
                    },
                )
            if path == "/api/a-share/prices/historical-batch":
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": [{"thscode": "600487.SH", "item": k_items}]}},
                )
            if path == "/api/a-share/special-data/hot-stock-list":
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": [{"thscode": "600487.SH", "name": "亨通光电", "rank": 6, "heat": 9500}]}},
                )
            if path == "/api/a-share/special-data/hot-stock-list-history":
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": [{"thscode": "600487.SH", "name": "亨通光电", "rank": 6}]}},
                )
            return httpx.Response(200, json={"code": 0, "data": {"item": []}})

        client_http = httpx.Client(base_url="https://fuyao.mock", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(
            api_key="sk-mock",
            api_base="https://fuyao.mock",
            min_interval_sec=0.0,
            http_client=client_http,
            cache=cache,
        )
        svc = DashboardService(settings=cfg, fuyao_provider=fuyao)
        try:
            res = svc.scan_limit_up_radar(trade_date=trade_dt, max_stocks=50)
            assert res["gold_count"] == 1
            gold = res["gold_candidates"][0]
            assert gold["symbol"] == "600487.SH"
            assert gold["turnover_pct"] == pytest.approx(12.0)  # 命中当日流通股本 1 亿，绝不命中 2099 年未来 10 亿
            assert gold["seal_ratio_pct"] == pytest.approx(20.0)
            assert gold["vr_5"] == pytest.approx(2.0)
            assert gold["mainline_matched"] == ["光通信算力"]
            assert gold["hot_rank"] == 6
            assert gold["hot_signal"] is True
            # V2 彻底解耦常规财报：默认绝不发起财报请求，financial_summary 为 None
            assert gold["financial_summary"] is None
            assert "/api/a-share/financials/indicators" not in called_paths
            assert gold["mine_score"] == pytest.approx(65.0)
            assert any("扫雷黄牌" in w for w in gold["tech_warnings"])
            assert gold["czsc_summary"] is not None
            assert gold["cyq_profit_pct"] is not None
        finally:
            client_http.close()

    def test_frontend_limitup_tab_syntax_valid(self) -> None:
        static_dir = PROJECT_ROOT / "src" / "web" / "static"
        js_files = [static_dir / "app.js"] + sorted((static_dir / "js").glob("*.js"))
        index_html = static_dir / "index.html"
        assert 'data-tab="limitup"' in index_html.read_text(encoding="utf-8")
        text = "\n".join(f.read_text(encoding="utf-8") for f in js_files)
        assert "/api/actions/scan-limit-up" in text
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
