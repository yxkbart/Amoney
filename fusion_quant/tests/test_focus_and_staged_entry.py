"""「每日 3 分钟聚焦行动台」与「两段式右侧建仓」100% 离线隔离单元测试套件。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ai_agent.bridge import export_pending_ai_pack, import_antigravity_decisions
from src.ai_agent.focus_planner import (
    aggregate_multi_pool_candidates,
    build_daily_focus_plan,
    load_account_mode_snapshot,
)
from src.ai_agent.schemas import (
    DecisionDashboardOutput,
    StagedEntryPlan,
    T1ExecutionPlan,
    UMPVerdict,
)
from src.ai_agent.ump import reconcile_t1_plan_with_ump
from src.backtest.evaluator import simulate_staged_right_side_trade
from src.backtest.position_sizer import calculate_staged_position_plan
from src.config import AppSettings, SmallCapRiskConfig
from src.data.storage import ParquetDuckDBStore
from src.mcp_server import FusionQuantMcpAdapter, StdioMcpServer
from src.web.app import create_app
from src.web.service import DashboardService

EMPTY_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **19,938.20** | `100.0%` | 空仓 |
| **可用资金（含逆回购本金）** | **19,938.20** | **`100.0%`** | 可用 |
| **持仓总市值** | **0.00** | **`0.0%`** | 空仓 |

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 全部可用 |
"""

HOLDING_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **20,300.00** | `100.0%` | 半仓试错中 |
| **可用资金（含逆回购本金）** | **10,800.00** | **`53.2%`** | 预留右侧加仓现金 |
| **持仓总市值** | **9,500.00** | **`46.8%`** | 已建底仓 |

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `002983.SZ` | 芯瑞达 | MiniLED | `300 / 300 股` | `30.500 / 31.667` | `9,500.00 元` | `46.8%` | 底仓试错浮盈待右侧确认 |
"""


def _make_settings(tmp_path: Path, portfolio_md: str = EMPTY_PORTFOLIO_MD) -> AppSettings:
    """构造 100% 离线隔离配置，不触碰真实账本与 .env。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text(portfolio_md, encoding="utf-8")
    tl.write_text("# 离线测试日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        llm_api_key="",
    )
    cfg.ensure_directories()
    return cfg


def _make_dashboard_dict(
    *,
    ref_close: float = 30.0,
    rating: str = "强烈看多",
    entry_mode: str = "breakout_follow",
    staged_entry: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """构造合法的 DecisionDashboardOutput 字典。"""
    is_watch = entry_mode == "watch_only"
    t1: Dict[str, Any] = {
        "entry_mode": entry_mode,
        "position_ratio": 0.0 if is_watch else 1.0,
        "planned_shares": 0 if is_watch else 600,
        "capital_utilization_pct": 0.0 if is_watch else 0.90,
        "trigger_condition": "观望不入场" if is_watch else "竞价冷静区 [-1.5%, +2.0%] 分时承接企稳先建底仓",
        "invalid_condition": "低开核按钮或放量滞涨无条件放弃",
        "hard_stop_price": round(ref_close * 0.95, 2),
        "trailing_stop_rule": "主轨固定T+3收盘兑现+盘中-5%硬止损，次轨参考收盘版Hybrid V2",
        "time_stop_days": 3,
    }
    if staged_entry is not None:
        t1["staged_entry"] = staged_entry
    return {
        "core_conclusion": "低换手多头主升趋势健康，适合两段式右侧建仓试错与确认加仓。",
        "rating": rating,
        "ai_score": 84.0,
        "catalysts": ["主线概念共振", "RPS20/RPS60 双强"],
        "risk_alerts": ["严禁跌破硬止损扛单"],
        "key_levels": {
            "support_price": round(ref_close * 0.97, 2),
            "resistance_price": round(ref_close * 1.08, 2),
            "stop_loss_price": round(ref_close * 0.95, 2),
        },
        "t1_plan": t1,
        "action_checklist": [
            {"item": "财报排雷", "status": "pass", "detail": "扣非盈利健康"},
            {"item": "两段式手数", "status": "pass", "detail": "整百股可拆"},
        ],
        "news_digest": "暂无利空公告，基本面健康。",
    }


# =====================================================================
# 1. 两段式右侧建仓手数测算（含 1 手降级与费用精度）
# =====================================================================
class TestStagedPositionSizer:
    """校验 2 万元小资金两段式右侧建仓手数拆分、额外佣金与 1 手降级边界。"""

    def test_multi_lot_split_and_fee_accuracy(self) -> None:
        cfg = SmallCapRiskConfig(account_capital=20000.0)
        # 33 元可买 600 股（6 手），50%/50% 拆为 300 股底仓 + 300 股加仓
        plan = calculate_staged_position_plan(33.0, cfg)
        assert plan.mode == "two_stage_right_side"
        assert plan.can_split is True
        assert plan.fallback_single_shot is False
        assert plan.initial_shares == 300
        assert plan.addon_shares == 300
        assert plan.total_target_shares == 600
        # 相比一把全仓，多一笔 5 元买方最低佣金
        assert plan.extra_fee_vs_single_shot == pytest.approx(5.0, abs=0.2)
        # 仅底仓触及 -5% 硬止损时，亏损约 500 元左右（约占 2 万总资金 ~2.6%，回撤减半）
        assert 450.0 <= plan.trial_max_loss_yuan <= 550.0
        assert plan.trial_max_loss_pct_asset < 0.03
        # 加仓后止损必须上移至 >= 底仓成本价 33.0
        assert plan.post_addon_stop_price >= 33.0

    def test_odd_lots_floor_trial_pyramid(self) -> None:
        cfg = SmallCapRiskConfig(account_capital=20000.0)
        # 38 元可买 5 手（500 股），底仓向下取整 200 股试错 + 右侧确认加仓 300 股
        plan = calculate_staged_position_plan(38.0, cfg)
        assert plan.can_split is True
        assert plan.initial_shares == 200
        assert plan.addon_shares == 300
        assert plan.total_target_shares == 500
        assert plan.initial_amount + plan.initial_buy_fee + plan.addon_amount + plan.addon_buy_fee <= 20000.0 + 1e-6

    def test_high_price_one_lot_auto_fallback_single_shot(self) -> None:
        cfg = SmallCapRiskConfig(account_capital=20000.0)
        # 120 元仅够买 1 手（100 股），物理不可拆，必须自动降级
        plan = calculate_staged_position_plan(120.0, cfg)
        assert plan.mode == "single_shot"
        assert plan.can_split is False
        assert plan.fallback_single_shot is True
        assert plan.initial_shares == 100
        assert plan.addon_shares == 0
        assert "1 手" in plan.note

    def test_unaffordable_price_returns_zero(self) -> None:
        cfg = SmallCapRiskConfig(account_capital=20000.0)
        plan = calculate_staged_position_plan(220.0, cfg)
        assert plan.total_target_shares == 0
        assert plan.can_split is False


# =====================================================================
# 2. Schema 兼容与 UMP 两段式护栏校直（严禁亏损补仓）
# =====================================================================
class TestUmpStagedReconciliation:
    """校验 position_ratio 强约束保持兼容，UMP 自动补齐 staged_entry 并纠偏亏损补仓措辞。"""

    def test_old_json_without_staged_entry_auto_populated_and_ratio_guard_kept(self) -> None:
        raw = _make_dashboard_dict(ref_close=30.0)
        dash = DecisionDashboardOutput.model_validate(raw)
        assert dash.t1_plan.staged_entry is None

        # 既有 position_ratio=0.5 拦截红线必须保持完好
        with pytest.raises(Exception):
            T1ExecutionPlan(**{**dash.t1_plan.model_dump(), "position_ratio": 0.5})

        verdict_pass = UMPVerdict(
            status="pass",
            original_rating="强烈看多",
            final_rating="强烈看多",
            hits=[],
            summary="通过",
        )
        reconciled = reconcile_t1_plan_with_ump(dash, verdict_pass, ref_close=30.0)
        se = reconciled.t1_plan.staged_entry
        assert se is not None
        assert se.mode == "two_stage_right_side"
        assert se.initial_shares == 300
        assert se.addon_shares == 300
        assert se.total_target_shares == 600

    def test_ump_blocks_averaging_down_and_zeros_on_veto(self) -> None:
        bad_staged = {
            "mode": "two_stage_right_side",
            "initial_ratio": 0.5,
            "initial_shares": 300,
            "addon_shares": 300,
            "total_target_shares": 600,
            "addon_trigger_condition": "若跌破支撑位则逢低补仓摊低成本",
        }
        dash = DecisionDashboardOutput.model_validate(_make_dashboard_dict(ref_close=30.0, staged_entry=bad_staged))
        verdict_pass = UMPVerdict(
            status="pass", original_rating="强烈看多", final_rating="强烈看多", hits=[], summary="通过"
        )
        fixed = reconcile_t1_plan_with_ump(dash, verdict_pass, ref_close=30.0)
        assert fixed.t1_plan.staged_entry is not None
        assert "摊低成本" not in fixed.t1_plan.staged_entry.addon_trigger_condition
        assert any("亏损补仓" in a for a in fixed.risk_alerts)

        verdict_veto = UMPVerdict(
            status="veto", original_rating="强烈看多", final_rating="回避", hits=[], summary="否决"
        )
        vetoed = reconcile_t1_plan_with_ump(dash, verdict_veto, ref_close=30.0)
        assert vetoed.t1_plan.entry_mode == "watch_only"
        assert vetoed.t1_plan.staged_entry is not None
        assert vetoed.t1_plan.staged_entry.initial_shares == 0
        assert vetoed.t1_plan.staged_entry.addon_shares == 0


# =====================================================================
# 3. 多池聚合、空仓/持仓感知与 /api/focus-plan 闭环
# =====================================================================
class TestFocusPlannerAndApi:
    """校验多池排雷顺位推优、持仓优先模式、Bridge 导入同步与 FastAPI 端点。"""

    def test_empty_account_filters_loss_top1_and_promotes_healthy_pick(self, tmp_path: Path) -> None:
        cfg = _make_settings(tmp_path, EMPTY_PORTFOLIO_MD)
        v2_cands = [
            {
                "rank": 1,
                "symbol": "603516.SH",
                "name": "亏损前排股",
                "latest_close": 48.0,
                "pct_chg_1d": 2.1,
                "final_score": 88.0,
                "main_concept": "算力",
                "financial": {"report": "2026Q3", "roe_deduct_pct": -5.2, "is_loss": True},
                "mine_clearance": {"status": "ok", "score": 80.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "002983.SZ",
                "name": "芯瑞达",
                "latest_close": 30.5,
                "pct_chg_1d": 2.8,
                "final_score": 80.0,
                "main_concept": "MiniLED",
                "financial": {"report": "2026Q3", "roe_deduct_pct": 9.8, "net_profit_yoy_pct": 22.0, "is_loss": False},
                "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False},
            },
            {
                "rank": 3,
                "symbol": "603236.SH",
                "name": "移远通信",
                "latest_close": 105.0,
                "pct_chg_1d": 1.6,
                "final_score": 78.0,
                "main_concept": "端侧AI",
                "financial": {"report": "2026Q3", "roe_deduct_pct": 11.2, "net_profit_yoy_pct": 35.0, "is_loss": False},
                "mine_clearance": {"status": "ok", "score": 88.0, "has_high_risk": False},
            },
        ]
        # 写入顶层候选与大盘黄灯
        (cfg.data_store_dir / "top20_candidates.json").write_text(
            json.dumps({"as_of_date": "2026-12-04", "candidates": v2_cands}, ensure_ascii=False),
            encoding="utf-8",
        )
        (cfg.data_store_dir / "market_regime_latest.json").write_text(
            json.dumps({"as_of_date": "2026-12-04", "level": "neutral", "color": "yellow", "label": "结构轮动期", "above_ma20_count": 2, "valid_indices": 5}, ensure_ascii=False),
            encoding="utf-8",
        )

        plan = build_daily_focus_plan(settings=cfg, as_of_date="2026-12-04", v2_candidates=v2_cands, save_to_disk=True)
        assert plan.account_snapshot.account_mode == "empty_cash"
        assert plan.holding_action_plan is None
        # 亏损前排 #1 被移入淘汰警示，健康股 002983.SZ 顺位登顶首选
        assert [p.symbol for p in plan.focus_picks] == ["002983.SZ", "603236.SH"]
        assert plan.focus_picks[0].tier == "primary"
        assert plan.focus_picks[0].staged_position["can_split"] is True
        assert plan.focus_picks[1].staged_position["fallback_single_shot"] is True
        assert any(e.symbol == "603516.SH" and e.reject_category == "financial_loss" for e in plan.eliminated_warnings)

        # 验证 FastAPI /api/focus-plan 与 /api/focus-plan/refresh
        svc = DashboardService(settings=cfg)
        client = TestClient(create_app(settings=cfg, service=svc))
        resp = client.get("/api/focus-plan")
        assert resp.status_code == 200
        body = resp.json()
        assert body["exists"] is True
        assert body["plan"]["focus_picks"][0]["symbol"] == "002983.SZ"

        resp_ref = client.post("/api/focus-plan/refresh", json={"max_picks": 3})
        assert resp_ref.status_code == 200
        assert resp_ref.json()["plan"]["plan_date"] == "2026-12-04"

    def test_holding_account_switches_to_holding_priority_mode(self, tmp_path: Path) -> None:
        cfg = _make_settings(tmp_path, HOLDING_PORTFOLIO_MD)
        snap = load_account_mode_snapshot(cfg)
        assert snap.account_mode == "holding_stock"
        assert snap.holdings_count == 1
        assert snap.holdings[0]["symbol"] == "002983.SZ"

        v2_cands = [
            {
                "rank": 1,
                "symbol": "002286.SZ",
                "name": "保龄宝",
                "latest_close": 12.0,
                "final_score": 81.0,
                "mine_clearance": {"status": "ok", "score": 90.0},
            }
        ]
        plan = build_daily_focus_plan(settings=cfg, as_of_date="2026-12-04", v2_candidates=v2_cands, save_to_disk=False)
        assert plan.holding_action_plan is not None
        assert plan.holding_action_plan["symbol"] == "002983.SZ"
        # 底仓浮盈 > +1.5% 且余钱可加仓，应给出右侧确认加仓提示
        assert plan.holding_action_plan["can_addon_shares"] >= 300
        assert "浮盈" in plan.holding_action_plan["addon_or_defense_advice"]
        # 持仓期间新标的强制 watch_only，严禁违背 MAX=1 开第二票
        assert plan.focus_picks[0].entry_mode == "watch_only"

    def test_bridge_import_syncs_daily_focus_plan_and_respects_ump_veto(self, tmp_path: Path) -> None:
        cfg = _make_settings(tmp_path, EMPTY_PORTFOLIO_MD)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=60)]
        latest_dt = dates[-1]
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        rows = []
        for sym, base in [("002983.SZ", 28.0), ("603516.SH", 45.0)]:
            for i, d in enumerate(dates):
                c = round(base + i * 0.08, 2)
                rows.append({"symbol": sym, "dt": pd.Timestamp(d), "open": c, "high": c * 1.02, "low": c * 0.98, "close": c, "volume": 5e6, "amount": c * 5e6, "turnover_rate": 5.0})
        p_store.upsert_daily_bars(pd.DataFrame(rows))

        cands = [
            {"rank": 1, "symbol": "002983.SZ", "name": "芯瑞达", "latest_date": latest_dt, "latest_close": 32.72, "final_score": 82.0, "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False}},
            {"rank": 2, "symbol": "603516.SH", "name": "红牌股", "latest_date": latest_dt, "latest_close": 49.72, "final_score": 85.0, "mine_clearance": {"status": "ok", "score": 40.0, "has_high_risk": True, "severe_hits": ["立案调查"]}},
        ]
        export_pending_ai_pack(candidates=cands, settings=cfg, ai_top_n=2, as_of_date=latest_dt, offline=True)
        pack = json.loads((cfg.data_store_dir / "pending_ai_pack.json").read_text(encoding="utf-8"))
        assert pack["account_snapshot"]["account_mode"] == "empty_cash"
        assert "staged_position_plan" in pack["items"][0]

        dec_file = cfg.data_store_dir / "antigravity_decisions.json"
        dec_payload = {
            "as_of_date": latest_dt,
            "focus_plan": {
                "macro_brief": "桥接自定义外围简报：黄灯聚焦主线健康首登。",
                "picks": [
                    {"symbol": "603516.SH", "tier": "primary", "one_line_thesis": "即使外部误推红牌股也必须被UMP拦截"},
                    {"symbol": "002983.SZ", "tier": "primary", "one_line_thesis": "健康低估MiniLED首选"},
                ],
            },
            "decisions": [
                {"symbol": "002983.SZ", "dashboard": _make_dashboard_dict(ref_close=32.72)},
                {"symbol": "603516.SH", "dashboard": _make_dashboard_dict(ref_close=49.72)},
            ],
        }
        dec_file.write_text(json.dumps(dec_payload, ensure_ascii=False), encoding="utf-8")
        res = import_antigravity_decisions(
            input_path=dec_file,
            settings=cfg,
            parquet_store=p_store,
            offline=True,
            run_backtest=False,
        )
        assert res["daily_focus_plan"]["picks_symbols"] == ["002983.SZ"]
        fp_saved = json.loads((cfg.data_store_dir / "daily_focus_plan.json").read_text(encoding="utf-8"))
        assert fp_saved["source"] == "antigravity_bridge"
        assert fp_saved["macro_brief"].startswith("桥接自定义外围简报")
        assert any(e["symbol"] == "603516.SH" for e in fp_saved["eliminated_warnings"])


# =====================================================================
# 4. 两段式右侧建仓零前视扣费回测模拟
# =====================================================================
class TestStagedRightSideBacktestSim:
    """验证买错半仓止损回撤减半、右侧浮盈加仓放大收益及严禁亏损补仓三大核心机制。"""

    def test_wrong_trade_stops_with_half_position_only(self) -> None:
        # T+1 买入后走弱（未浮盈不加仓），T+2 直接跌破 -5% 硬止损 → 仅半仓止损，绝不补仓
        cfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        future_bars = [
            {"dt": "2026-11-02", "open": 30.0, "high": 30.2, "low": 29.4, "close": 29.6},  # 浮亏不加仓
            {"dt": "2026-11-03", "open": 29.5, "high": 29.6, "low": 28.0, "close": 28.2},  # 跌破 28.5 止损
            {"dt": "2026-11-04", "open": 28.0, "high": 28.5, "low": 27.5, "close": 27.8},
        ]
        res = simulate_staged_right_side_trade(future_bars, t0_close=30.0, horizon_days=3, risk_cfg=cfg)
        assert res["status"] == "evaluated"
        assert res["addon_triggered"] is False
        assert res["initial_shares"] == 300
        assert res["addon_shares"] == 0
        assert res["exit_reason"] == "trial_half_hard_stop"
        # 半仓 -5% 亏损仅约 -460 元（总本金约 -2.3%），远好于全仓 -920 元
        assert -520.0 < res["net_pnl"] < -430.0
        assert res["return_on_capital_pct"] > -2.7

    def test_right_side_profit_triggers_addon_and_raises_stop(self) -> None:
        # T+1 开盘 30.0 建底仓 300 股，收盘强势收阳 30.9 (+3% >= +1.5%) 触发尾盘右侧加仓 300 股，
        # 随后 T+3 走强收 33.0 满仓吃大肉
        cfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        future_bars = [
            {"dt": "2026-11-02", "open": 30.0, "high": 31.0, "low": 29.9, "close": 30.9},  # 触发 T+0 尾盘右侧加仓
            {"dt": "2026-11-03", "open": 31.0, "high": 32.2, "low": 30.8, "close": 32.0},
            {"dt": "2026-11-04", "open": 32.1, "high": 33.2, "low": 31.8, "close": 33.0},
        ]
        res = simulate_staged_right_side_trade(future_bars, t0_close=29.8, horizon_days=3, risk_cfg=cfg)
        assert res["status"] == "evaluated"
        assert res["addon_triggered"] is True
        assert res["addon_stage"] == "t0_close"
        assert res["initial_shares"] == 300
        assert res["addon_shares"] == 300
        assert res["total_shares"] == 600
        # 加仓后止损必须已上移至 >= 底仓成本 30.0
        assert res["final_stop_price"] >= 30.0
        # 两笔独立买方佣金至少 10 元 + 卖出费用
        assert res["total_buy_fee"] >= 10.0
        assert res["net_pnl"] > 1400.0

    def test_post_addon_raised_stop_protects_profit_reversal(self) -> None:
        # T+1 尾盘加仓后，T+2 突然反转大跌，触发上移后的综合止损（30.0），保住盈利单不变大亏
        cfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        future_bars = [
            {"dt": "2026-11-02", "open": 30.0, "high": 31.0, "low": 29.9, "close": 30.9},
            {"dt": "2026-11-03", "open": 30.6, "high": 30.7, "low": 29.2, "close": 29.3},  # 触发上移止损 30.0
            {"dt": "2026-11-04", "open": 29.0, "high": 29.1, "low": 27.0, "close": 27.5},
        ]
        res = simulate_staged_right_side_trade(future_bars, t0_close=29.8, horizon_days=3, risk_cfg=cfg)
        assert res["addon_triggered"] is True
        assert res["exit_reason"] == "post_addon_stop_loss"
        assert res["exit_price"] == pytest.approx(30.0, abs=0.02)
        assert res["net_pnl"] > -350.0  # 远小于未上移止损扛到 27.5 亏 -1800 元


# =====================================================================
# 5. MCP 11 工具守门契约与两段式测算返回验证
# =====================================================================
class TestMcpStagedSizingAndFocusPreview:
    """确保严格维持 11 工具不变，且 check_position_sizing 返回两段式明细。"""

    def test_mcp_check_position_sizing_includes_staged_entry_and_keeps_11_tools(self, tmp_path: Path) -> None:
        cfg = _make_settings(tmp_path, EMPTY_PORTFOLIO_MD)
        server = StdioMcpServer(FusionQuantMcpAdapter(settings=cfg))
        tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert len(tools_resp["result"]["tools"]) == 11

        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "check_position_sizing",
                    "arguments": {
                        "code": "002983.SZ",
                        "buy_price": 33.0,
                        "stop_loss": 31.35,
                        "target_price": 37.0,
                        "regime": "neutral",
                    },
                },
            }
        )
        assert resp["result"]["isError"] is False
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert payload["suggested_shares"] == 600
        assert payload["staged_entry"]["mode"] == "two_stage_right_side"
        assert payload["staged_entry"]["initial_shares"] == 300
        # 19,938.20 元下 33.0 元建 300 股后余钱 10,033 元，按 +1.5% 浮盈加仓价 33.50 严控防透支动态收口至 200 股
        assert payload["staged_entry"]["addon_shares"] == 200
        assert (
            payload["staged_entry"]["total_buy_amount"] + payload["staged_entry"]["total_buy_fee"]
            <= payload["available_cash"] + 1e-6
        )
        assert payload["staged_entry"]["post_addon_stop_price"] >= 33.0

        # 30.0 元单价资金充裕时应拆为 300 + 300 股
        resp30 = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "check_position_sizing",
                    "arguments": {"code": "002983.SZ", "buy_price": 30.0, "stop_loss": 28.5, "regime": "strong"},
                },
            }
        )
        p30 = json.loads(resp30["result"]["content"][0]["text"])
        assert p30["staged_entry"]["initial_shares"] == 300
        assert p30["staged_entry"]["addon_shares"] == 300


def test_six_pool_short_term_priority_yellow_trial_and_ai_review_pack(tmp_path: Path) -> None:
    """验证六池全量宽进（含主线与热股/飙升双榜）、短线热点优先于非主线慢票、黄灯主线50%底仓试错与 AI 终审包导出接口。"""
    import pandas as pd
    from fastapi.testclient import TestClient

    from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
    from src.web.app import create_app

    cfg = _make_settings(tmp_path, EMPTY_PORTFOLIO_MD)
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    # 写入非主线慢票、双榜热股、跨主线龙头、自选股行情
    bars = pd.DataFrame(
        [
            {"symbol": "605338.SH", "dt": pd.Timestamp("2026-12-08"), "open": 22.8, "high": 23.0, "low": 22.5, "close": 22.9, "volume": 1e6, "amount": 2e7, "turnover_rate": 0.03},
            {"symbol": "605338.SH", "dt": pd.Timestamp("2026-12-09"), "open": 22.8, "high": 22.9, "low": 22.4, "close": 22.68, "volume": 1e6, "amount": 2e7, "turnover_rate": 0.03},
            {"symbol": "002131.SZ", "dt": pd.Timestamp("2026-12-08"), "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "volume": 2e6, "amount": 2e7, "turnover_rate": 0.08},
            {"symbol": "002131.SZ", "dt": pd.Timestamp("2026-12-09"), "open": 10.1, "high": 10.5, "low": 10.0, "close": 10.35, "volume": 2.5e6, "amount": 2.5e7, "turnover_rate": 0.10},
            {"symbol": "002017.SZ", "dt": pd.Timestamp("2026-12-08"), "open": 13.0, "high": 13.2, "low": 12.9, "close": 13.05, "volume": 2e6, "amount": 2.6e7, "turnover_rate": 0.07},
            {"symbol": "002017.SZ", "dt": pd.Timestamp("2026-12-09"), "open": 13.1, "high": 14.36, "low": 13.0, "close": 14.36, "volume": 3e6, "amount": 4.2e7, "turnover_rate": 0.12},
            {"symbol": "000066.SZ", "dt": pd.Timestamp("2026-12-08"), "open": 13.3, "high": 13.5, "low": 13.1, "close": 13.28, "volume": 2e6, "amount": 2.6e7, "turnover_rate": 0.06},
            {"symbol": "000066.SZ", "dt": pd.Timestamp("2026-12-09"), "open": 13.4, "high": 14.61, "low": 13.3, "close": 14.61, "volume": 3e6, "amount": 4.3e7, "turnover_rate": 0.09},
        ]
    )
    pstore.upsert_daily_bars(bars)

    app_store = AppSQLiteStore(cfg.sqlite_path)
    app_store.replace_watchlist([{"symbol": "000066.SZ", "name": "中国长城", "note": "自主可控"}])

    # 写 top20（含非主线慢票 + 热股/飙升双榜）
    (cfg.data_store_dir / "top20_candidates.json").write_text(
        json.dumps(
            {
                "as_of_date": "2026-12-09",
                "candidates": [
                    {
                        "rank": 1,
                        "symbol": "605338.SH",
                        "name": "巴比食品",
                        "latest_close": 22.68,
                        "pct_chg_1d": -0.92,
                        "final_score": 82.0,
                        "main_concept": "非主线",
                        "strategy_track": "v2_trend",
                    }
                ],
                "hot_stocks_top10": [
                    {"symbol": "002131.SZ", "name": "利欧股份", "rank": 3, "heat": 4298000.0},
                ],
                "skyrocket_stocks_top10": [
                    {"symbol": "002131.SZ", "name": "利欧股份", "rank": 2, "heat": 358000.0},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 写主线 Top 15×10（跨 4 主线龙头）
    (cfg.data_store_dir / "mainline_top15_top10_latest.json").write_text(
        json.dumps(
            {
                "as_of_date": "2026-12-09",
                "concepts": [
                    {"concept_name": "电子身份证", "items": [{"symbol": "002017.SZ", "stock_name": "东信和平", "close_price": 14.36, "pct_chg_1d": 10.04, "bias_ma5_pct": 7.5, "latest_turnover": 0.12, "mainline_score": 84.0}]},
                    {"concept_name": "量子科技", "items": [{"symbol": "002017.SZ", "stock_name": "东信和平", "close_price": 14.36, "pct_chg_1d": 10.04, "bias_ma5_pct": 7.5, "latest_turnover": 0.12, "mainline_score": 84.0}]},
                    {"concept_name": "数字货币", "items": [{"symbol": "002017.SZ", "stock_name": "东信和平", "close_price": 14.36, "pct_chg_1d": 10.04, "bias_ma5_pct": 7.5, "latest_turnover": 0.12, "mainline_score": 84.0}]},
                    {"concept_name": "跨境支付", "items": [{"symbol": "002017.SZ", "stock_name": "东信和平", "close_price": 14.36, "pct_chg_1d": 10.04, "bias_ma5_pct": 7.5, "latest_turnover": 0.12, "mainline_score": 84.0}]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 写黄灯大盘水位
    (cfg.data_store_dir / "market_regime_latest.json").write_text(
        json.dumps(
            {"as_of_date": "2026-12-09", "level": "neutral", "color": "yellow", "label": "结构轮动期", "above_ma20_count": 2, "valid_indices": 5},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        r_plan = client.post("/api/focus-plan/refresh", json={"as_of_date": "2026-12-09", "max_picks": 4})
        assert r_plan.status_code == 200
        plan = r_plan.json()["plan"]
        stats = plan["pool_funnel_stats"]
        assert stats["hot_list_pool_count"] == 1
        assert stats["dual_hot_count"] == 1
        assert stats["mainline_unique_count"] == 1
        assert stats["ai_reviewed"] is False

        picks = plan["focus_picks"]
        # 跨4主线龙头与双榜热股应排在非主线慢票之前
        top2_syms = [picks[0]["symbol"], picks[1]["symbol"]]
        assert "002017.SZ" in top2_syms
        assert "002131.SZ" in top2_syms
        assert picks[0]["symbol"] != "605338.SH"

        # 黄灯期主线/双榜短线股应降级为两段式 50% 底仓试错，而不是被锁死 watch_only
        dx = next(p for p in picks if p["symbol"] == "002017.SZ")
        assert dx["entry_mode"] != "watch_only"
        assert dx["staged_position"]["can_split"] is True
        assert "黄灯主线试错" in dx["action_trigger"]

        # 导出 AI 终审精筛包接口
        r_exp = client.post("/api/focus-plan/export-ai-review", json={"as_of_date": "2026-12-09"})
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert exp["status"] == "ok"
        assert exp["attack_count"] >= 3
        assert exp["watchlist_count"] == 1
        assert "antigravity_decisions.json" in exp["prompt"]
        assert (cfg.data_store_dir / "focus_ai_review_pack.json").exists()


def test_refresh_focus_plan_preserves_ai_focus_override_and_ignores_stale_date(tmp_path: Path) -> None:
    """导入 AI 终审定榜后再点击刷新，应完整保留同日 focus_plan 覆盖包；未导入或跨日旧文件不得误读。"""
    cfg = _make_settings(tmp_path, EMPTY_PORTFOLIO_MD)

    (cfg.data_store_dir / "top20_candidates.json").write_text(
        json.dumps(
            {
                "as_of_date": "2026-12-09",
                "candidates": [
                    {
                        "rank": 1,
                        "symbol": "002017.SZ",
                        "name": "东信和平",
                        "latest_close": 14.36,
                        "pct_chg_1d": 10.04,
                        "final_score": 88.0,
                        "main_concept": "电子身份证",
                        "strategy_track": "burst_swing",
                        "pool_sources": ["爆发波段 #4", "跨7主线"],
                    },
                    {
                        "rank": 2,
                        "symbol": "000997.SZ",
                        "name": "新大陆",
                        "latest_close": 18.26,
                        "pct_chg_1d": 3.81,
                        "final_score": 83.4,
                        "main_concept": "电子身份证",
                        "strategy_track": "v2_trend",
                        "pool_sources": ["跨4主线"],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (cfg.data_store_dir / "market_regime_latest.json").write_text(
        json.dumps(
            {"as_of_date": "2026-12-09", "level": "neutral", "color": "yellow", "label": "结构轮动期", "above_ma20_count": 2, "valid_indices": 5},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 先写一个尚未导入的 antigravity_decisions.json，验证未导入时刷新不会偷跑加载覆盖包
    custom_macro = "AI终审总基调：海外抗量子密码催化引爆电子身份证主线，定榜首选东信和平。"
    custom_thesis = "【AI终审唯一首选】跨7主线+缩量涨停突破中枢，低乖离试错。"
    custom_trigger = "早盘竞价[-1.5%, +4.0%](14.14~14.93元)回踩均价线承接不破先建50%底仓600股。"
    custom_abandon = "竞价<-1.5%或>+4.5%直接放弃，跌破13.64元硬止损离场。"
    decisions_payload = {
        "as_of_date": "2026-12-09",
        "focus_plan": {
            "macro_brief": custom_macro,
            "picks": [
                {
                    "symbol": "002017.SZ",
                    "tier": "primary",
                    "one_line_thesis": custom_thesis,
                    "action_trigger": custom_trigger,
                    "abandon_condition": custom_abandon,
                },
                {
                    "symbol": "000997.SZ",
                    "tier": "backup",
                    "one_line_thesis": "【AI终审强备选】低乖离中军承接。",
                    "action_trigger": "首选踏空时回踩18.00元低吸500股。",
                    "abandon_condition": "跌破17.35元硬止损离场。",
                },
            ],
        },
        "decisions": [
            {
                "symbol": "002017.SZ",
                "dashboard": _make_dashboard_dict(ref_close=14.36, rating="强烈看多"),
            },
            {
                "symbol": "000997.SZ",
                "dashboard": _make_dashboard_dict(ref_close=18.26, rating="谨慎看多"),
            },
        ],
    }
    decisions_path = cfg.data_store_dir / "antigravity_decisions.json"
    decisions_path.write_text(json.dumps(decisions_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    app = create_app(settings=cfg)
    with TestClient(app) as client:
        # 1) 未导入前刷新：仍为规则初筛，不应误用未裁决的 focus_plan
        r_before = client.post("/api/focus-plan/refresh", json={"as_of_date": "2026-12-09", "max_picks": 4})
        assert r_before.status_code == 200
        plan_before = r_before.json()["plan"]
        assert plan_before["source"] == "rule_auto"
        assert plan_before["macro_brief"] != custom_macro

        # 2) 通过 Bridge 导入 AI 定榜后，再点击刷新：应完整保留定制 macro_brief 与卡片文案
        import_antigravity_decisions(
            input_path=decisions_path,
            settings=cfg,
            run_backtest=False,
            offline=True,
        )
        r_after = client.post("/api/focus-plan/refresh", json={"as_of_date": "2026-12-09", "max_picks": 4})
        assert r_after.status_code == 200
        plan_after = r_after.json()["plan"]
        assert plan_after["source"] == "antigravity_bridge"
        assert plan_after["macro_brief"] == custom_macro
        p0 = plan_after["focus_picks"][0]
        assert p0["symbol"] == "002017.SZ"
        assert p0["one_line_thesis"] == custom_thesis
        assert p0["action_trigger"] == custom_trigger
        assert p0["abandon_condition"] == custom_abandon

        # 3) 若磁盘上的 antigravity_decisions.json 为跨日旧文件，刷新不得误读
        decisions_payload["as_of_date"] = "2026-12-08"
        decisions_path.write_text(json.dumps(decisions_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        r_stale = client.post("/api/focus-plan/refresh", json={"as_of_date": "2026-12-09", "max_picks": 4})
        assert r_stale.status_code == 200
        plan_stale = r_stale.json()["plan"]
        assert plan_stale["macro_brief"] != custom_macro

