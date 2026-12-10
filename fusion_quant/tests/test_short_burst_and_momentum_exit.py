"""短线「打板 + 爆发波段（BURST_SWING）」与「上涨不动 / 走弱即撤（Momentum Ride & X3）」单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.ai_agent.bridge import export_pending_ai_pack, import_antigravity_decisions
from src.ai_agent.focus_planner import build_daily_focus_plan
from src.ai_agent.prompts import (
    BURST_PROMPT_VERSION,
    PROMPT_VERSION,
    build_decision_messages,
)
from src.ai_agent.schemas import DecisionDashboardOutput, NewsBundle
from src.ai_agent.ump import (
    UMPConfig,
    UMPRiskUmpire,
    evaluate_single_stock_guards,
    reconcile_t1_plan_with_ump,
)
from src.backtest.evaluator import simulate_momentum_ride_exit
from src.backtest.limit_up_backtest import (
    LimitUpEntrySpec,
    LimitUpExitSpec,
    LimitUpStrategySpec,
    filter_and_rank_day_candidates,
    simulate_limit_up_trade,
)
from src.config import AppSettings, BurstSwingFilterConfig, SmallCapRiskConfig
from src.czsc_engine.funnel import run_burst_companion_funnel
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import evaluate_burst_swing_gate, evaluate_v2_trend_gate
from src.factors.momentum import compute_cross_section_momentum
from src.web.app import create_app
from src.web.service import DashboardService


def _bar(
    dt: str,
    o: float,
    h: float,
    l: float,
    c: float,
    v: float = 1e6,
    tr: float = 8.0,
) -> Dict[str, Any]:
    return {
        "dt": dt,
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
        "amount": c * v,
        "turnover_rate": tr,
    }


def _prior_history(start_close: float = 10.0, n: int = 10) -> List[Dict[str, Any]]:
    dts = pd.date_range("2026-05-01", periods=n, freq="B")
    return [
        _bar(dt.strftime("%Y-%m-%d"), start_close, start_close * 1.01, start_close * 0.99, start_close)
        for dt in dts
    ]


class TestMomentumRideExit:
    """验证短线核心退出轨 Momentum Ride：只要在涨/封板不动，走弱立马撤退。"""

    def test_rides_consecutive_boards_beyond_t3_and_exits_when_weakening(self) -> None:
        """T+1~T+3 连续涨停绝不在第 3 天卖飞，T+4 高位长上影放量走弱才立即止盈撤退。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        prior = _prior_history(10.0, 10)
        future = [
            _bar("2026-06-01", 10.30, 11.00, 10.20, 11.00, tr=10.0),  # T+1 买入后封板
            _bar("2026-06-02", 11.20, 12.10, 11.10, 12.10, tr=12.0),  # T+2 连板封死 -> 不动
            _bar("2026-06-03", 12.40, 13.31, 12.30, 13.31, tr=13.0),  # T+3 三板封死 -> 绝不T+3卖飞
            _bar("2026-06-04", 13.50, 14.30, 13.40, 14.10, tr=15.0),  # T+4 继续大阳收涨 -> 继续持有
            _bar("2026-06-05", 14.20, 14.80, 13.35, 13.40, tr=26.0),  # T+5 长上影放量收阴(cs<0.1且高换手) -> 立马撤退
        ]
        res = simulate_momentum_ride_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            entry_mode="next_open",
            risk_cfg=rcfg,
        )
        assert res["status"] == "evaluated"
        assert res["hold_days"] == 5
        assert res["exit_date"] == "2026-06-05"
        assert res["exit_price"] == 13.40
        assert res["stock_return_pct"] > 28.0

    def test_stagnation_cuts_fake_breakout_at_day2_and_supports_override(self) -> None:
        """默认对齐 BURST_MR_GREEN_CALM：连续 2 天趴窝（<+2%）即第 2 日淘汰，并支持显式设为 3 日。"""
        rcfg_default = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        assert rcfg_default.mr_stagnation_days == 2
        assert rcfg_default.mr_trail_dd_pct == 0.04
        prior = _prior_history(10.0, 10)
        future = [
            _bar("2026-06-01", 10.00, 10.15, 9.95, 10.05),
            _bar("2026-06-02", 10.05, 10.18, 9.98, 10.08),
            _bar("2026-06-03", 10.08, 10.19, 10.00, 10.12),
            _bar("2026-06-04", 10.12, 10.80, 10.10, 10.70),
        ]
        res_2 = simulate_momentum_ride_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            entry_mode="next_open",
            risk_cfg=rcfg_default,
        )
        assert res_2["status"] == "evaluated"
        assert res_2["hold_days"] == 2
        assert res_2["exit_reason"] == "mr_stagnation_timeout"

        res_3 = simulate_momentum_ride_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            entry_mode="next_open",
            risk_cfg=SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0, mr_stagnation_days=3),
        )
        assert res_3["hold_days"] == 3
        assert res_3["exit_reason"] == "mr_stagnation_timeout"

    def test_tight_trailing_stop_protects_profit_before_ma10(self) -> None:
        """浮盈曾上过 +10% 后回撤达 4.5% 立即兑现锁利，不等到慢吞吞的 10% 回撤。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        prior = _prior_history(10.0, 10)
        future = [
            _bar("2026-06-01", 10.00, 10.80, 9.95, 10.60),
            _bar("2026-06-02", 10.70, 11.40, 10.65, 11.30),  # 峰值浮盈 +13% (>=10%)
            _bar("2026-06-03", 11.20, 11.25, 10.72, 10.75),  # 从11.30回撤4.87% (>4.5%)
        ]
        res = simulate_momentum_ride_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            entry_mode="next_open",
            risk_cfg=rcfg,
        )
        assert res["status"] == "evaluated"
        assert res["exit_date"] == "2026-06-03"
        assert str(res["exit_reason"]).startswith("mr_trail_stop")

    def test_limit_down_strictly_delays_until_open(self) -> None:
        """触发 -5% 硬止损当日若全天一字跌停，必须顺延至首个非跌停日开盘卖出。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        prior = _prior_history(10.0, 10)
        future = [
            _bar("2026-06-01", 10.20, 10.40, 10.00, 10.10),
            _bar("2026-06-02", 9.09, 9.09, 9.09, 9.09),  # 一字跌停
            _bar("2026-06-03", 8.80, 9.20, 8.70, 8.95),  # 开板开盘卖出
        ]
        res = simulate_momentum_ride_exit(
            prior_bars=prior,
            future_bars=future,
            t0_close=10.0,
            entry_mode="next_open",
            risk_cfg=rcfg,
        )
        assert res["status"] == "evaluated"
        assert res["exit_date"] == "2026-06-03"
        assert res["exit_price"] == 8.80
        assert str(res["exit_reason"]).endswith("_ld_delayed")


class TestLimitUpX3AndBurstFilter:
    """验证打板 X3 退出分流与 BURST_SWING 选股/过滤逻辑。"""

    def test_x3_switches_to_burst_follow_on_strong_break_and_cuts_weak_open(self) -> None:
        """首次断板收出强阳承接则切入波段继续吃肉；若断板直接跳空低开走弱则开盘早走。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        ecfg = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
        xcfg = LimitUpExitSpec(exit_mode="x3_momentum")

        # 场景 A：T+1 扫板封死，T+2 断板但高开实体收阳强承接（收+6%），T+3 继续上冲，T+4 跌破/回撤才卖
        bars_a = [
            _bar("2026-06-01", 10.20, 11.00, 10.15, 11.00),
            _bar("2026-06-02", 11.10, 11.80, 11.00, 11.65),  # 断板强阳(close>open & cs>0.8) -> 不卖，转波段
            _bar("2026-06-03", 11.75, 12.50, 11.65, 12.30),  # 峰值 12.30
            _bar("2026-06-04", 12.20, 12.25, 11.50, 11.60),  # 从 12.30 回撤 >4.5% -> 锁定止盈
        ]
        res_a = simulate_limit_up_trade(
            future_bars=bars_a,
            t0_close=10.0,
            next_market_date="2026-06-01",
            risk_cfg=rcfg,
            entry_cfg=ecfg,
            exit_cfg=xcfg,
            open_gap_range_pct=(0.0, 8.5),
            prior_closes=[9.8, 9.9, 10.0],
        )
        assert res_a["status"] == "evaluated"
        assert res_a["exit_date"] == "2026-06-04"
        assert str(res_a["exit_reason"]).startswith("x3_burst_trail_stop")

        # 场景 B：T+1 封死，T+2 断板且直接低开 -3.6% 走弱 -> 开盘果断兑现不等到收盘
        bars_b = [
            _bar("2026-06-01", 10.20, 11.00, 10.15, 11.00),
            _bar("2026-06-02", 10.60, 10.65, 9.95, 10.00),  # 低开-3.64%
        ]
        res_b = simulate_limit_up_trade(
            future_bars=bars_b,
            t0_close=10.0,
            next_market_date="2026-06-01",
            risk_cfg=rcfg,
            entry_cfg=ecfg,
            exit_cfg=xcfg,
            open_gap_range_pct=(0.0, 8.5),
        )
        assert res_b["status"] == "evaluated"
        assert res_b["exit_price"] == 10.60
        assert res_b["exit_reason"] == "x3_break_board_weak_open"

    def test_burst_relay_candidate_passes_even_on_strong_index_day(self) -> None:
        """短线主攻打板规格 skip_strong_index_day=False 在上证主升日不误杀且按短线梯队得分排序。"""
        sp = LimitUpStrategySpec(
            spec_id="SHORT",
            label="short",
            filter_mode="burst_relay",
            rank_rule="short_burst_leader",
            skip_strong_index_day=False,
        )
        cands = [
            {
                "symbol": "600100.SH", "close": 18.0, "amp_pct": 7.5, "vr_1": 2.2, "vr_5": 2.8,
                "turn_yi": 5.0, "turnover_pct": 14.0, "board_cnt": 2, "lu_cnt_10d": 2,
                "day_max_board": 2, "is_one_word": False, "is_yang_close": True,
                "czsc_top_div": False, "cyq_profit_pct": 85.0, "burst_leader_score": 92,
            },
            {
                "symbol": "600101.SH", "close": 22.0, "amp_pct": 4.0, "vr_1": 1.6, "vr_5": 1.8,
                "turn_yi": 4.0, "turnover_pct": 8.0, "board_cnt": 1, "lu_cnt_10d": 1,
                "day_max_board": 2, "is_one_word": False, "is_yang_close": True,
                "czsc_top_div": False, "cyq_profit_pct": 55.0, "burst_leader_score": 68,
            },
        ]
        res = filter_and_rank_day_candidates(cands, sh_ret_pct=1.2, spec=sp)
        assert [x["symbol"] for x in res] == ["600100.SH", "600101.SH"]

    def test_burst_swing_gate_accepts_breakout_limit_up_rejected_by_v2(self) -> None:
        """底部二波涨停股(MA60未拐头/涨幅10%/换手19%/乖离11%) 被 V2 剔除但精准入围 BURST_SWING。"""
        row = {
            "bull_ma_aligned": False,
            "above_ma20": True,
            "rps_20": 78.0,
            "rps_60": 45.0,
            "pct_chg_1d": 10.0,
            "close_strength": 1.0,
            "bias_ma5_pct": 11.0,
            "latest_turnover": 0.19,
            "vol_ratio_5_20": 1.6,
            "limit_up_count_20d": 2,
            "big_yang_count_20d": 1,
        }
        v2_ok, _ = evaluate_v2_trend_gate(row)
        burst_ok, burst_reasons = evaluate_burst_swing_gate(row, BurstSwingFilterConfig())
        assert v2_ok is False
        assert burst_ok is True
        assert burst_reasons == []

    def test_momentum_compute_supports_burst_swing_mode(self) -> None:
        """compute_cross_section_momentum 在 burst_swing 模式下正常出分且正确排序活跃起爆股。"""
        dts = pd.date_range("2026-04-01", periods=30, freq="B")
        rows: List[Dict[str, Any]] = []
        for idx, dt in enumerate(dts):
            c_burst = 10.0 * (1.01 ** idx) * (1.10 if idx == 29 else 1.0)
            rows.append({
                "symbol": "000555.SZ", "dt": dt, "open": c_burst * 0.96, "high": c_burst,
                "low": c_burst * 0.95, "close": c_burst, "volume": 5e6 if idx == 29 else 1e6,
                "amount": c_burst * (5e6 if idx == 29 else 1e6), "turnover_rate": 18.0 if idx == 29 else 5.0,
            })
            c_slow = 20.0 + idx * 0.02
            rows.append({
                "symbol": "600000.SH", "dt": dt, "open": c_slow, "high": c_slow * 1.01,
                "low": c_slow * 0.99, "close": c_slow, "volume": 1e6, "amount": c_slow * 1e6, "turnover_rate": 2.0,
            })
        df = compute_cross_section_momentum(pd.DataFrame(rows), as_of_date=dts[-1].strftime("%Y-%m-%d"), scoring_mode="burst_swing")
        assert df.loc["000555.SZ", "flow_resonance_score"] > df.loc["600000.SH", "flow_resonance_score"]


class TestUmpAndFocusShortTrack:
    """验证 UMP 与 Focus Planner 对短线爆发/打板轨的分轨审计与单笔满仓击球。"""

    def test_ump_exempts_v2_constraints_in_burst_track_but_keeps_dump_veto(self) -> None:
        """burst_swing 轨道黄灯期豁免 14%换手/8%乖离降级并生成 single_shot，天量长阴仍一票否决。"""
        dash_dict = {
            "core_conclusion": "强转强封板二波，按爆发波段操作。",
            "rating": "强烈看多",
            "ai_score": 88.0,
            "catalysts": ["AI算力"],
            "risk_alerts": ["走弱立即撤退"],
            "key_levels": {"support_price": 19.5, "resistance_price": 23.0, "stop_loss_price": 19.0},
            "t1_plan": {
                "entry_mode": "limit_up_relay",
                "position_ratio": 1.0,
                "planned_shares": 900,
                "capital_utilization_pct": 0.90,
                "trigger_condition": "早盘高开强承接回封单笔满仓打板",
                "invalid_condition": "低开走弱放弃",
                "hard_stop_price": 19.0,
                "trailing_stop_rule": "上涨不动，跌破MA5即撤",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "短线股性", "status": "pass", "detail": "OK"},
                {"item": "扫雷排雷", "status": "pass", "detail": "OK"},
            ],
            "news_digest": "无利空",
        }
        dash = DecisionDashboardOutput.model_validate(dash_dict)
        ump = UMPRiskUmpire(UMPConfig())
        cand_ok = {
            "symbol": "000555.SZ",
            "strategy_track": "burst_swing",
            "factors": {
                "bias_ma5_pct": 11.5,
                "latest_turnover": 0.19,
                "pct_chg_1d": 10.0,
                "close_strength": 1.0,
            },
        }
        green_regime = {"status": "ok", "level": "strong", "label": "绿灯强市", "above_ma20_count": 4, "valid_indices": 5}
        yellow_regime = {"status": "ok", "level": "neutral", "label": "黄灯", "above_ma20_count": 3, "valid_indices": 5}

        # 1. 绿灯下豁免 V2 的 14% 换手 / 8% 乖离限制，直接 pass 并保持 single_shot
        verdict_green = ump.evaluate(cand_ok, dash, market_regime=green_regime)
        assert verdict_green.status == "pass"
        assert verdict_green.final_rating == "强烈看多"

        reconciled = reconcile_t1_plan_with_ump(dash, verdict_green, ref_close=20.0, strategy_track="burst_swing")
        assert reconciled.t1_plan.staged_entry is not None
        assert reconciled.t1_plan.staged_entry.mode == "single_shot"
        assert reconciled.t1_plan.staged_entry.initial_shares == 900

        # 2. 黄灯下触发非绿灯防御降级（GATE_BURST_NON_GREEN_DEFENSE），不强拆为低吸而是收紧观望
        verdict_yellow = ump.evaluate(cand_ok, dash, market_regime=yellow_regime)
        assert verdict_yellow.status == "downgrade"
        assert any(h.rule_code == "GATE_BURST_NON_GREEN_DEFENSE" for h in verdict_yellow.hits)
        assert not any(h.rule_code in ("GATE_MARKET_REGIME_NEUTRAL", "TRAP_V2_EXCESSIVE_TURNOVER") for h in verdict_yellow.hits)
        reconciled_yellow = reconcile_t1_plan_with_ump(dash, verdict_yellow, ref_close=20.0, strategy_track="burst_swing")
        assert reconciled_yellow.t1_plan.entry_mode == "watch_only"
        assert reconciled_yellow.t1_plan.planned_shares == 0

        # 显式关闭 burst_require_green_for_attack 时，黄灯亦放行
        ump_relaxed = UMPRiskUmpire(UMPConfig(burst_require_green_for_attack=False))
        assert ump_relaxed.evaluate(cand_ok, dash, market_regime=yellow_regime).status == "pass"

        # 换手 32% 且收长上影阴线 -> 依然一票否决
        cand_dump = {
            "symbol": "000555.SZ",
            "strategy_track": "burst_swing",
            "factors": {
                "bias_ma5_pct": 11.5,
                "latest_turnover": 0.32,
                "pct_chg_1d": -2.5,
                "close_strength": 0.20,
            },
        }
        verdict_veto = ump.evaluate(cand_dump, dash, market_regime=yellow_regime)
        assert verdict_veto.status == "veto"
        assert verdict_veto.final_rating == "回避"

        # 验证单股硬护栏在 burst_swing 轨道下同样不因 19% 换手或 11.5% 乖离乱报警
        guards_v2 = evaluate_single_stock_guards(
            latest_close=20.0, median_amount_20d=5e8, bias_ma5_pct=11.5, latest_turnover=0.19, pct_chg_1d=10.0, close_strength=1.0
        )
        guards_burst = evaluate_single_stock_guards(
            latest_close=20.0, median_amount_20d=5e8, bias_ma5_pct=11.5, latest_turnover=0.19, pct_chg_1d=10.0, close_strength=1.0,
            strategy_track="burst_swing",
        )
        assert len(guards_v2.warnings) >= 3
        assert len(guards_burst.warnings) == 0

    def test_focus_planner_supports_burst_pool_with_single_shot_card(self, tmp_path: Path) -> None:
        """Focus Planner 接入 burst_candidates 时放行涨停股并输出单笔满仓击球 + MA5 防守文案。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()
        burst_cands = [
            {
                "rank": 1,
                "symbol": "000555.SZ",
                "name": "爆发测试",
                "latest_close": 20.0,
                "pct_chg_1d": 10.0,
                "bias_ma5_pct": 11.2,
                "latest_turnover": 0.19,
                "close_strength": 1.0,
                "final_score": 91.0,
                "strategy_track": "burst_swing",
                "main_concept": "算力",
                "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False},
            }
        ]
        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date="2026-12-07",
            v2_candidates=[],
            burst_candidates=burst_cands,
            market_regime={"level": "strong", "color": "green", "above_ma20_count": 4, "valid_indices": 5},
            save_to_disk=False,
        )
        assert len(plan.focus_picks) == 1
        pick = plan.focus_picks[0]
        assert pick.symbol == "000555.SZ"
        assert pick.entry_mode == "limit_up_relay"
        assert pick.regime_defense_warn is False
        assert pick.staged_position["mode"] == "single_shot"
        assert "-1.5%" in pick.action_trigger and "+5.5%" in pick.action_trigger
        assert "MA5" in pick.abandon_condition and "2日滞涨" in pick.abandon_condition and "4.0%" in pick.abandon_condition

    def test_focus_planner_v2_not_hijacked_when_global_strategy_is_burst(self, tmp_path: Path) -> None:
        """即使全局 strategy_version 设成 burst_swing，纯 V2 稳健标的也必须保持两段式，不被串台强转 single_shot。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "ds",
            portfolio_md_path=pf,
            llm_api_key="",
            strategy_version="burst_swing",
        )
        cfg.ensure_directories()
        v2_cands = [
            {
                "rank": 1,
                "symbol": "002983.SZ",
                "name": "芯瑞达",
                "latest_close": 30.0,
                "pct_chg_1d": 2.1,
                "final_score": 82.0,
                "strategy_track": "v2_trend",
                "selection_source": "top_n",
                "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False},
            }
        ]
        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date="2026-12-07",
            v2_candidates=v2_cands,
            burst_candidates=[],
            market_regime={"level": "strong", "color": "green", "above_ma20_count": 4, "valid_indices": 5},
            save_to_disk=False,
        )
        assert len(plan.focus_picks) == 1
        pick = plan.focus_picks[0]
        assert pick.strategy_track == "v2_trend"
        assert pick.staged_position["mode"] == "two_stage_right_side"
        assert pick.staged_position["can_split"] is True

    def test_focus_planner_burst_q3_loss_yellow_warn_and_regime_defense(self, tmp_path: Path) -> None:
        """短线爆发轨允许 Q3 纯亏损龙头标黄短博但仍一票否决扫雷红牌，并在黄灯给出非绿灯防御警示。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()
        burst_cands = [
            {
                "rank": 1,
                "symbol": "000666.SZ",
                "name": "题材爆发亏",
                "latest_close": 18.0,
                "pct_chg_1d": 10.0,
                "bias_ma5_pct": 11.0,
                "latest_turnover": 0.18,
                "close_strength": 1.0,
                "final_score": 90.0,
                "strategy_track": "burst_swing",
                "financial": {"report": "2026Q3", "roe_deduct_pct": -4.5, "is_loss": True},
                "mine_clearance": {"status": "ok", "score": 88.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "000777.SZ",
                "name": "爆发扫雷红牌",
                "latest_close": 15.0,
                "pct_chg_1d": 9.9,
                "final_score": 95.0,
                "strategy_track": "burst_swing",
                "mine_clearance": {"status": "ok", "score": 40.0, "has_high_risk": True, "severe_hits": ["立案"]},
            },
        ]
        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date="2026-12-07",
            v2_candidates=[],
            burst_candidates=burst_cands,
            market_regime={"level": "neutral", "color": "yellow", "above_ma20_count": 3, "valid_indices": 5},
            save_to_disk=False,
        )
        assert [p.symbol for p in plan.focus_picks] == ["000666.SZ"]
        pick = plan.focus_picks[0]
        assert pick.strategy_track == "burst_swing"
        assert pick.burst_loss_warn is True
        assert pick.regime_defense_warn is True
        assert pick.entry_mode == "watch_only"
        assert "短博禁格局" in pick.financial_brief
        assert "非绿灯防御观望" in pick.action_trigger
        assert any(e.symbol == "000777.SZ" and e.reject_category == "mine_red" for e in plan.eliminated_warnings)

    def test_run_burst_companion_funnel_and_focus_service_integration(self, tmp_path: Path) -> None:
        """伴生 BURST_SWING 漏斗独立落盘 burst_top20_candidates.json，且 FocusService 刷新自动并入。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        dates = pd.bdate_range("2026-08-01", periods=70)
        rows = []
        # 构造真实爆发股性：70日（过60日硬门槛）、中位额>1亿、日内平均振幅>4.5%、近5日持续放量(vol_ratio_5_20>1.2)且最后一日涨停拉升
        for i, dt in enumerate(dates):
            base = 12.0 + i * 0.06
            is_tail = i >= len(dates) - 5
            is_last = i == len(dates) - 1
            is_prev_yang = i == len(dates) - 8
            c = base * (1.095 if is_last else (1.08 if is_prev_yang else 1.0))
            o = base * (0.98 if is_last else 0.99)
            h = max(o, c) * (1.005 if is_last else 1.03)
            l = min(o, c) * 0.97
            vol = 3.2e7 if is_last else (2.4e7 if is_tail else 1.4e7)
            tr = 16.0 if is_last else (10.0 if is_tail else 5.5)
            rows.append(
                {
                    "symbol": "000888.SZ",
                    "dt": dt,
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(l, 2),
                    "close": round(c, 2),
                    "volume": vol,
                    "amount": round(c * vol, 2),
                    "turnover_rate": tr,
                }
            )
        p_store.upsert_daily_bars(pd.DataFrame(rows))

        report = run_burst_companion_funnel(
            settings=cfg,
            parquet_store=p_store,
            stock_names={"000888.SZ": "爆发龙测试"},
            top_n=20,
            offline=True,
        )
        burst_file = cfg.data_store_dir / "burst_top20_candidates.json"
        assert burst_file.exists()
        saved = json.loads(burst_file.read_text(encoding="utf-8"))
        assert saved["strategy_track"] == "burst_swing"
        assert len(saved["candidates"]) == 1
        assert saved["candidates"][0]["symbol"] == "000888.SZ"
        assert saved["candidates"][0]["strategy_track"] == "burst_swing"
        assert report["candidates"][0]["pool_sources"] == ["爆发波段 #1"]

        svc = DashboardService(settings=cfg)
        plan_resp = svc.get_focus_plan(auto_build=True)
        assert plan_resp["exists"] is True
        assert plan_resp["plan"]["pool_funnel_stats"]["burst_pool_count"] == 1
        assert plan_resp["plan"]["focus_picks"][0]["symbol"] == "000888.SZ"
        assert plan_resp["plan"]["focus_picks"][0]["strategy_track"] == "burst_swing"

        # 验证 /api/candidates?pool=burst_swing 与 /api/stocks/{symbol} 及 /api/backtest/report 双轨契约
        from fastapi.testclient import TestClient

        client = TestClient(create_app(settings=cfg, service=svc))
        cand_v2 = client.get("/api/candidates?pool=v2_trend")
        cand_burst = client.get("/api/candidates?pool=burst_swing")
        assert cand_v2.status_code == 200 and cand_v2.json()["pool"] == "v2_trend"
        assert cand_burst.status_code == 200
        b_body = cand_burst.json()
        assert b_body["pool"] == "burst_swing"
        assert b_body["count"] == 1
        assert b_body["items"][0]["strategy_track"] == "burst_swing"
        assert b_body["items"][0]["staged_position"]["mode"] == "single_shot"

        detail_resp = client.get("/api/stocks/000888.SZ?strategy_track=burst_swing")
        assert detail_resp.status_code == 200
        d_body = detail_resp.json()
        assert d_body["strategy_track"] == "burst_swing"
        assert d_body["staged_position"]["mode"] == "single_shot"

        # 验证 187 日盲测报告写入后 /api/backtest/report 能自动带上 short_burst_benchmark 与 momentum_ride 轨道
        wf_dir = cfg.data_store_dir / "walk_forward_reports"
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "short_term_burst_results.json").write_text(
            json.dumps(
                {
                    "meta": {"eval_range": ["2026-03-05", "2026-12-07"], "eval_dates_count": 187, "account_capital": 20000.0},
                    "ablation_results": {
                        "BURST_MR_GREEN": {
                            "label": "短线主攻3: 绿灯+MR",
                            "pool_type": "burst_swing",
                            "exit_mode": "momentum_ride",
                            "full": {"total_return_pct": 56.86, "daily_mtm_mdd_pct": 33.99, "win_rate_pct": 27.27, "payoff_ratio": 4.98, "profit_factor": 1.51, "executed_trades": 22, "avg_hold_days": 3.14},
                            "is_independent": {"total_return_pct": 63.49},
                            "oos_independent": {"total_return_pct": -3.78},
                            "monte_carlo": {"positive_prob_pct": 74.6},
                        }
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        bt_resp = client.get("/api/backtest/report")
        assert bt_resp.status_code == 200
        bt_sum = bt_resp.json()["summary"]
        assert "momentum_ride" in bt_sum["portfolio_curve"]["tracks"]
        assert bt_sum["short_burst_benchmark"]["available"] is True
        assert bt_sum["short_burst_benchmark"]["rows"][0]["spec_id"] == "BURST_MR_GREEN"

    def test_prompts_hash_isolated_and_bridge_dual_track_import(self, tmp_path: Path) -> None:
        """验证 v2_trend 与 burst_swing 使用独立模板与 hash，且 Bridge 导出/导入全链保留双轨隔离。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()

        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=60)]
        latest_dt = dates[-1]
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        rows = []
        for sym, base in [("002983.SZ", 28.0), ("000555.SZ", 18.0)]:
            for i, d in enumerate(dates):
                c = round(base + i * 0.05, 2)
                rows.append({"symbol": sym, "dt": pd.Timestamp(d), "open": c, "high": c * 1.02, "low": c * 0.98, "close": c, "volume": 5e6, "amount": c * 5e6, "turnover_rate": 6.0})
        p_store.upsert_daily_bars(pd.DataFrame(rows))

        nb = NewsBundle(symbol="000555.SZ", as_of_date=latest_dt)
        cand_v2 = {"symbol": "002983.SZ", "name": "稳健V2", "latest_close": 30.0, "strategy_track": "v2_trend"}
        cand_b = {"symbol": "000555.SZ", "name": "爆发龙头", "latest_close": 20.0, "pct_chg_1d": 10.0, "latest_turnover": 0.19, "bias_ma5_pct": 11.5, "close_strength": 1.0, "strategy_track": "burst_swing", "factors": {"bias_ma5_pct": 11.5, "latest_turnover": 0.19, "pct_chg_1d": 10.0, "close_strength": 1.0}}

        _, pv_v2, ph_v2 = build_decision_messages(cand_v2, nb, latest_dt, risk_cfg=cfg.small_cap_risk)
        msgs_b, pv_b, ph_b = build_decision_messages(cand_b, nb, latest_dt, risk_cfg=cfg.small_cap_risk)
        assert pv_v2 == PROMPT_VERSION
        assert pv_b == BURST_PROMPT_VERSION
        assert ph_v2 != ph_b
        assert "Momentum Ride" in msgs_b[0]["content"]

        # Bridge 导出同时并入爆发池
        export_pending_ai_pack(
            candidates=[cand_v2],
            burst_candidates=[cand_b],
            settings=cfg,
            ai_top_n=2,
            as_of_date=latest_dt,
            offline=True,
            parquet_store=p_store,
        )
        pack = json.loads((cfg.data_store_dir / "pending_ai_pack.json").read_text(encoding="utf-8"))
        by_sym_pack = {it["symbol"]: it for it in pack["items"]}
        assert set(by_sym_pack.keys()) == {"002983.SZ", "000555.SZ"}
        assert by_sym_pack["000555.SZ"]["strategy_track"] == "burst_swing"
        assert by_sym_pack["000555.SZ"]["prompt_version"] == BURST_PROMPT_VERSION
        assert by_sym_pack["000555.SZ"]["staged_position_plan"]["mode"] == "single_shot"

        # 构造导入决策：分别测试 V2 与高换手爆发股在独立轨道下的 UMP 与 SQLite 落库隔离
        dec_path = cfg.data_store_dir / "antigravity_decisions.json"
        dec_path.write_text(
            json.dumps(
                {
                    "as_of_date": latest_dt,
                    "decisions": [
                        {
                            "symbol": "002983.SZ",
                            "dashboard": {
                                "core_conclusion": "低换手趋势稳健两段试错。",
                                "rating": "强烈看多",
                                "ai_score": 83.0,
                                "catalysts": ["V2主线趋势"],
                                "risk_alerts": ["严守-5%止损"],
                                "key_levels": {"support_price": 29.0, "resistance_price": 33.0, "stop_loss_price": 28.5},
                                "t1_plan": {"entry_mode": "intraday_pullback", "position_ratio": 1.0, "planned_shares": 600, "capital_utilization_pct": 0.9, "trigger_condition": "分时缩量回踩低吸", "invalid_condition": "跌破前低及-5%放弃", "hard_stop_price": 28.5, "trailing_stop_rule": "固定T+3收盘兑现", "time_stop_days": 3},
                                "action_checklist": [{"item": "A", "status": "pass", "detail": "OK"}, {"item": "B", "status": "pass", "detail": "OK"}],
                                "news_digest": "无利空",
                            },
                        },
                        {
                            "symbol": "000555.SZ",
                            "strategy_track": "burst_swing",
                            "dashboard": {
                                "core_conclusion": "强转强单笔满仓击球，守MA5。",
                                "rating": "强烈看多",
                                "ai_score": 88.0,
                                "catalysts": ["短线爆发主线"],
                                "risk_alerts": ["破MA5即撤"],
                                "key_levels": {"support_price": 19.2, "resistance_price": 23.0, "stop_loss_price": 19.0},
                                "t1_plan": {"entry_mode": "limit_up_relay", "position_ratio": 1.0, "planned_shares": 900, "capital_utilization_pct": 0.9, "trigger_condition": "扫板确认满仓", "invalid_condition": "走弱放弃", "hard_stop_price": 19.0, "trailing_stop_rule": "Momentum Ride", "time_stop_days": 3},
                                "action_checklist": [{"item": "A", "status": "pass", "detail": "OK"}, {"item": "B", "status": "pass", "detail": "OK"}],
                                "news_digest": "无利空",
                            },
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        imp_res = import_antigravity_decisions(
            input_path=dec_path,
            settings=cfg,
            parquet_store=p_store,
            offline=True,
            run_backtest=False,
            market_regime={"status": "ok", "level": "strong", "above_ma20_count": 4, "valid_indices": 5},
        )
        assert imp_res["imported_count"] == 2
        assert imp_res["ump_summary"]["pass"] == 2
        assert pack["prompt_version"] == PROMPT_VERSION
        from src.backtest.repository import RecommendationRepository

        repo = RecommendationRepository(cfg.sqlite_path)
        recs_db = {r["symbol"]: r for r in repo.list_recommendations(include_mock=True)}
        assert recs_db["002983.SZ"]["strategy_track"] == "v2_trend"
        assert recs_db["002983.SZ"]["prompt_version"] == PROMPT_VERSION
        assert recs_db["000555.SZ"]["strategy_track"] == "burst_swing"
        assert recs_db["000555.SZ"]["prompt_version"] == BURST_PROMPT_VERSION
        assert recs_db["000555.SZ"]["prompt_hash"] == ph_b
        assert recs_db["000555.SZ"]["dashboard"]["t1_plan"]["staged_entry"]["mode"] == "single_shot"
        # 验证 repository 过滤与 evaluate_recommendations by_strategy_track 分桶
        only_burst = repo.list_recommendations(include_mock=True, strategy_track="burst_swing")
        assert [r["symbol"] for r in only_burst] == ["000555.SZ"]
        from src.backtest.benchmark import BenchmarkStore
        from src.backtest.evaluator import evaluate_recommendations

        b_store = BenchmarkStore(cfg.benchmarks_dir)
        b_store.save_bars(
            pd.DataFrame([{"dt": pd.Timestamp(d), "open": 3500.0, "high": 3510.0, "low": 3490.0, "close": 3500.0, "volume": 1e9, "amount": 3.5e12} for d in dates]),
            "000300.SH",
        )
        bt_rep = evaluate_recommendations(
            repository=repo, parquet_store=p_store, benchmark_store=b_store, settings=cfg, offline=True, sync_benchmark=False
        )
        assert set((bt_rep.get("by_strategy_track") or {}).keys()) == {"burst_swing", "v2_trend"}
        assert any(r.get("strategy_track") == "burst_swing" for r in repo.list_evaluations())

    def test_short_burst_spec_mr_risk_overrides_and_calm_preset(self) -> None:
        """校验短线消融组 BURST_MR_GREEN_CALM 与 mr_risk_overrides 参数透传生效。"""
        from src.backtest.short_burst_backtest import (
            ShortBurstSpec,
            _build_default_burst_specs,
            run_short_burst_window_backtest,
        )

        specs = {s.spec_id: s for s in _build_default_burst_specs()}
        assert "BURST_MR_GREEN_CALM" in specs
        calm = specs["BURST_MR_GREEN_CALM"]
        assert calm.market_gate_mode == "green_only"
        assert calm.open_gap_range_pct == (-1.5, 5.5)
        assert calm.mr_risk_overrides == {"mr_stagnation_days": 2, "mr_trail_dd_pct": 0.04}

        # 合成前置+未来共12天死水横盘行情（前5日供MA5锚定，第6日发出信号，mr_stagnation_days=2应在第2持有闭环日淘汰）
        dts = [f"2026-10-{i:02d}" for i in range(1, 13)]
        sig_dt = dts[5]
        prior_and_future = [
            {
                "dt": d,
                "open": 10.0,
                "high": 10.12,
                "low": 9.88,
                "close": 10.05 if d == sig_dt else 10.0,
                "pre_close": 10.0,
                "pct_chg": 0.5 if d == sig_dt else 0.0,
                "volume": 1e6,
            }
            for d in dts
        ]
        snaps = {sig_dt: {"day_lu_count": 30, "candidates": [{"symbol": "000100.SZ", "latest_close": 10.05}]}}
        regime_map = {d: {"available": True, "color": "green", "level": "strong", "above_ma20_count": 5} for d in dts}
        ew_map = {d: {"breadth_above_ma20": 0.8} for d in dts}
        bench_df = pd.DataFrame([{"dt": pd.Timestamp(d), "open": 3500.0, "close": 3500.0} for d in dts])
        spec = ShortBurstSpec(
            spec_id="TEST_CALM_MR",
            label="测试滞涨2日淘汰",
            pool_type="burst_swing",
            exit_mode="momentum_ride",
            market_gate_mode="green_only",
            open_gap_range_pct=(-1.5, 5.5),
            mr_risk_overrides={"mr_stagnation_days": 2},
        )
        res = run_short_burst_window_backtest(
            snapshots=snaps,
            regime_by_date=regime_map,
            ew_by_date=ew_map,
            window_dates=dts[5:11],
            bar_index={"000100.SZ": (dts, prior_and_future)},
            bench_bars=bench_df,
            risk_cfg=SmallCapRiskConfig(mr_stagnation_days=3),
            spec=spec,
        )
        assert res["executed_trades"] == 1
        assert res["trades"][0]["hold_days"] == 2
        assert "stagnation" in str(res["trades"][0]["exit_reason"])

    def test_dual_pool_overlap_keeps_v2_and_green_reserves_burst_slot(self, tmp_path: Path) -> None:
        """双池重合标的保留 v2_trend 主轨不覆写，且绿灯强攻期自动为爆发池保留 1 席副攻位置。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()

        v2_cands = [
            {
                "rank": i,
                "symbol": f"60010{i}.SH",
                "name": f"趋势股{i}",
                "latest_close": 20.0 + i,
                "pct_chg_1d": 2.0,
                "final_score": 88.0 - i,
                "strategy_track": "v2_trend",
                "is_first_entry_10d": True,
                "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False},
            }
            for i in range(1, 5)
        ]
        # 600101.SH 重合在 V2 与 BURST 中；000999.SZ 是纯爆发短线龙头
        burst_cands = [
            {
                "rank": 1,
                "symbol": "600101.SH",
                "name": "趋势股1",
                "latest_close": 21.0,
                "pct_chg_1d": 5.2,
                "final_score": 90.0,
                "strategy_track": "burst_swing",
                "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "000999.SZ",
                "name": "纯爆发龙头",
                "latest_close": 16.0,
                "pct_chg_1d": 10.0,
                "bias_ma5_pct": 11.0,
                "latest_turnover": 0.17,
                "close_strength": 1.0,
                "final_score": 81.0,
                "strategy_track": "burst_swing",
                "mine_clearance": {"status": "ok", "score": 89.0, "has_high_risk": False},
            },
        ]
        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date="2026-12-08",
            v2_candidates=v2_cands,
            burst_candidates=burst_cands,
            market_regime={"level": "strong", "color": "green", "above_ma20_count": 4, "valid_indices": 5},
            max_picks=4,
            save_to_disk=False,
        )
        by_sym = {p.symbol: p for p in plan.focus_picks}
        assert by_sym["600101.SH"].strategy_track == "v2_trend"
        assert "000999.SZ" in by_sym
        assert by_sym["000999.SZ"].strategy_track == "burst_swing"

        # 同步校验 Bridge 导出摘要含 strategy_track 且重合股保持 v2_trend
        (cfg.data_store_dir / "top20_candidates.json").write_text(json.dumps({"candidates": v2_cands}), encoding="utf-8")
        (cfg.data_store_dir / "burst_top20_candidates.json").write_text(json.dumps({"candidates": burst_cands}), encoding="utf-8")
        export_pending_ai_pack(
            candidates=v2_cands,
            burst_candidates=burst_cands,
            settings=cfg,
            ai_top_n=4,
            as_of_date="2026-12-08",
            offline=True,
        )
        svc = DashboardService(settings=cfg)
        pack_summary = svc.get_pending_ai_pack(include_raw=False)
        assert pack_summary["exists"] is True
        by_pack_sum = {it["symbol"]: it for it in pack_summary["items_summary"]}
        assert by_pack_sum["600101.SH"]["strategy_track"] == "v2_trend"
        assert by_pack_sum["000999.SZ"]["strategy_track"] == "burst_swing"
        assert by_pack_sum["000999.SZ"]["prompt_version"] == BURST_PROMPT_VERSION

    def test_mode_a_pipeline_merges_burst_and_digest_renders_momentum_ride(self, tmp_path: Path) -> None:
        """验证 Mode A 在线流水线合并爆发池并分轨评估，且战报渲染 Momentum Ride 与短线爆发标识。"""
        from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
        from src.notify.formatter import build_daily_digest

        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **20,000.00**\n**可用资金** | **20,000.00**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        dts = pd.bdate_range("2026-10-01", periods=30)
        rows = []
        for sym in ("600101.SH", "000999.SZ"):
            for dt in dts:
                rows.append({"symbol": sym, "dt": dt, "open": 20.0, "high": 20.5, "low": 19.8, "close": 20.2, "volume": 1e6, "amount": 2e7, "turnover_rate": 5.0})
        p_store.upsert_daily_bars(pd.DataFrame(rows))

        v2 = [{"symbol": "600101.SH", "name": "主线稳健", "latest_date": dts[-1].strftime("%Y-%m-%d"), "latest_close": 20.2, "final_score": 85.0, "strategy_track": "v2_trend"}]
        burst = [{"symbol": "000999.SZ", "name": "短线爆发", "latest_date": dts[-1].strftime("%Y-%m-%d"), "latest_close": 20.2, "final_score": 88.0, "strategy_track": "burst_swing"}]
        rep = run_ai_decision_pipeline(
            candidates=v2,
            burst_candidates=burst,
            settings=cfg,
            config=AIPipelineConfig(ai_top_n=1, mock_llm=True, offline=True, save_to_db=True, market_regime={"status": "ok", "level": "strong", "above_ma20_count": 4, "valid_indices": 5}),
            parquet_store=p_store,
        )
        decs_by_sym = {d["symbol"]: d for d in rep["decisions"]}
        assert set(decs_by_sym.keys()) == {"600101.SH", "000999.SZ"}
        assert decs_by_sym["000999.SZ"]["strategy_track"] == "burst_swing"
        assert decs_by_sym["000999.SZ"]["prompt_version"] == BURST_PROMPT_VERSION

        digest = build_daily_digest(
            trade_date=dts[-1].strftime("%Y-%m-%d"),
            decisions=rep["decisions"],
            candidates=v2 + burst,
            backtest_summary={
                "entry_mode": "next_open",
                "recommendation_count": 2,
                "by_horizon": {"T+3": {"evaluated_count": 1, "total_records": 2, "avg_return_pct": 2.5, "win_rate_pct": 100.0, "avg_excess_return_pct": 1.8}},
                "by_momentum_ride": {"evaluated_count": 1, "total_records": 2, "avg_return_pct": 6.4, "win_rate_pct": 100.0, "avg_excess_return_pct": 5.2},
            },
        )
        assert "⚡[短线爆发]" in digest.markdown
        assert "Momentum Ride（短线动量）" in digest.markdown
        assert "MomentumRide:" in digest.telegram_html

    def test_focus_planner_synergy_a_v2_priority_and_repo_guidance(self, tmp_path: Path) -> None:
        """协同方案 A 落地检验：即便 BURST 分数更高也不得抢占 V2 首选，仅占绿灯替补席且空仓带逆回购指引。"""
        pf = tmp_path / "portfolio.md"
        pf.write_text("**最新实盘总资产** | **19,938.20**\n**可用资金** | **19,938.20**\n**持仓总市值** | **0.00**\n空仓", encoding="utf-8")
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds", portfolio_md_path=pf, llm_api_key="")
        cfg.ensure_directories()

        v2_cands = [
            {
                "rank": 1,
                "symbol": "600189.SH",
                "name": "泉阳泉",
                "latest_close": 9.12,
                "pct_chg_1d": 0.66,
                "final_score": 82.0,
                "strategy_track": "v2_trend",
                "selection_source": "top_n",
                "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "002286.SZ",
                "name": "保龄宝",
                "latest_close": 9.73,
                "pct_chg_1d": 2.40,
                "final_score": 78.0,
                "strategy_track": "v2_trend",
                "selection_source": "top_n",
                "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False},
            },
        ]
        # 故意构造 2 只量化分极高(95/94)的 BURST 股，验证它们绝不会挤掉 V2 的 primary/backup 位置
        burst_cands = [
            {
                "rank": 1,
                "symbol": "000525.SZ",
                "name": "高分爆发A",
                "latest_close": 5.67,
                "pct_chg_1d": 10.0,
                "bias_ma5_pct": 11.0,
                "latest_turnover": 0.16,
                "close_strength": 1.0,
                "final_score": 95.0,
                "strategy_track": "burst_swing",
                "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False},
            },
            {
                "rank": 2,
                "symbol": "601579.SH",
                "name": "高分爆发B",
                "latest_close": 24.22,
                "pct_chg_1d": 9.99,
                "bias_ma5_pct": 10.0,
                "latest_turnover": 0.14,
                "close_strength": 1.0,
                "final_score": 94.0,
                "strategy_track": "burst_swing",
                "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False},
            },
        ]
        plan = build_daily_focus_plan(
            settings=cfg,
            as_of_date="2026-12-08",
            v2_candidates=v2_cands,
            burst_candidates=burst_cands,
            market_regime={"level": "strong", "color": "green", "label": "主线强攻期", "above_ma20_count": 4, "valid_indices": 5},
            max_picks=4,
            save_to_disk=False,
        )
        assert plan.focus_picks[0].symbol == "000525.SZ"
        assert plan.focus_picks[0].tier == "primary"
        assert plan.focus_picks[1].symbol == "601579.SH"
        assert plan.focus_picks[1].tier == "backup"
        # 取消 V2 硬压制后，高分爆发可直冲首选，V2 稳健作为备选/替补共同参与竞榜
        assert {p.symbol for p in plan.focus_picks} == {"000525.SZ", "601579.SH", "600189.SH", "002286.SZ"}
        assert "1 天期国债逆回购" in plan.account_snapshot.guidance
        assert plan.staged_entry_rules.get("synergy_mode") == "dual_v2_first_burst_repo"
