"""2 万元双轨实战组合（V2 两段式右侧建仓 + BURST 补位 + 逆回购 + 防过拟合审计）确定性单元测试。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.backtest.dual_track_portfolio import (
    DualTrackSpec,
    _compute_ex_top_metrics,
    _simulate_v2_staged_window_trade,
    build_climax_map_from_benchmarks,
    build_default_dual_track_specs,
    render_dual_track_report_md,
    run_dual_track_window_backtest,
)
from src.config import AppSettings, SmallCapRiskConfig
from src.web.services.backtest_facade import BacktestFacade
from src.web.services.context import ServiceContext


def _bar(dt: str, o: float, h: float, l: float, c: float, turn: float = 0.05) -> Dict[str, Any]:
    return {
        "dt": dt,
        "open": float(o),
        "high": float(h),
        "low": float(l),
        "close": float(c),
        "volume": 100000.0,
        "amount": 10000000.0,
        "turnover_rate": float(turn),
    }


def _green_regime() -> Dict[str, Any]:
    return {
        "available": True,
        "level": "bull",
        "color": "green",
        "above_ma20_count": 5,
        "valid_indices": 5,
        "min_bars_count": 60,
        "full_ma20_ready": True,
        "ready_ma20_indices": 5,
        "slope_up_count": 5,
    }


def _red_regime() -> Dict[str, Any]:
    return {
        "available": True,
        "level": "bear",
        "color": "red",
        "above_ma20_count": 0,
        "valid_indices": 5,
        "min_bars_count": 60,
        "full_ma20_ready": True,
        "ready_ma20_indices": 5,
        "slope_up_count": 0,
    }


def test_staged_entry_t0_addon_and_raised_stop_and_half_stop() -> None:
    """校验两段式：T0强势浮盈加仓+止损上移 vs 弱势不加仓仅以底仓半损撤退。"""
    rcfg = SmallCapRiskConfig(account_capital=19938.2, slippage_pct=0.0)
    prior = [_bar(f"2026-06-0{i}", 10.0, 10.2, 9.8, 10.0) for i in range(1, 6)]

    # 1) T+1 开盘 10.00 买入约 900 股底仓，当日尾盘涨至 10.30（+3.0% >= +1.5%，收阳且收盘强度>=0.60）触发 T0 加仓，
    #    次日低开高走但盘中回踩至 9.95 触发上移后的综合止损 max(10.0, avg_cost*0.97) = 10.00！
    fut_addon = [
        _bar("2026-06-08", 10.00, 10.32, 9.98, 10.30),
        _bar("2026-06-09", 10.25, 10.30, 9.95, 10.05),
        _bar("2026-06-10", 10.10, 10.20, 10.00, 10.15),
    ]
    sim1 = _simulate_v2_staged_window_trade(
        prior_bars=prior,
        future_bars=fut_addon,
        t0_close=10.00,
        next_market_date="2026-06-08",
        risk_cfg=rcfg,
        staged_entry=True,
        exit_mode="fixed_t3",
        open_gap_range_pct=(-1.5, 2.0),
    )
    assert sim1["status"] == "evaluated"
    assert sim1["addon_triggered"] is True
    assert sim1["addon_stage"] == "t0_close"
    assert sim1["addon_date"] == "2026-06-08"
    assert sim1["initial_shares"] >= 900
    assert sim1["addon_shares"] >= 900
    assert sim1["exit_date"] == "2026-06-09"
    assert "post_addon_stop" in sim1["exit_reason"]
    assert sim1["final_stop_price"] >= 10.00

    # 2) T+1 开盘 10.00 买入底仓但当日收阴（不满足加仓），次日跌破 9.50（-5% 硬止损）仅按半仓底仓止损
    fut_half = [
        _bar("2026-06-08", 10.00, 10.05, 9.85, 9.90),
        _bar("2026-06-09", 9.85, 9.90, 9.40, 9.45),
        _bar("2026-06-10", 9.45, 9.60, 9.40, 9.55),
    ]
    sim2 = _simulate_v2_staged_window_trade(
        prior_bars=prior,
        future_bars=fut_half,
        t0_close=10.00,
        next_market_date="2026-06-08",
        risk_cfg=rcfg,
        staged_entry=True,
        exit_mode="fixed_t3",
        open_gap_range_pct=(-1.5, 2.0),
    )
    assert sim2["status"] == "evaluated"
    assert sim2["addon_triggered"] is False
    assert sim2["planned_shares"] == sim2["initial_shares"]
    assert "trial_half_stop" in sim2["exit_reason"]
    # 约 900 股亏损约 5%，折合总本金亏幅远低于满仓 -5%（约 -2.4% 左右）
    assert -600.0 < sim2["net_pnl"] < -350.0


def test_staged_t1_addon_respects_ashare_t1_lock() -> None:
    """校验第 2 天（T+1）尾盘触发加仓时，当日严禁卖出且仅在 Hybrid 次日及之后生效。"""
    rcfg = SmallCapRiskConfig(account_capital=19938.2, slippage_pct=0.0)
    prior = [_bar(f"2026-06-0{i}", 10.0, 10.2, 9.8, 10.0) for i in range(1, 8)]
    # 第 1 天收阴微跌(-1%)未加仓；第 2 天低开高走收阳至 10.30(+3%)触发 t1_close 加仓；第 3 天收在 10.60
    fut = [
        _bar("2026-06-08", 10.00, 10.05, 9.80, 9.90),
        _bar("2026-06-09", 9.92, 10.32, 9.90, 10.30),
        _bar("2026-06-10", 10.30, 10.65, 10.20, 10.60),
    ]
    sim = _simulate_v2_staged_window_trade(
        prior_bars=prior,
        future_bars=fut,
        t0_close=10.00,
        next_market_date="2026-06-08",
        risk_cfg=rcfg,
        staged_entry=True,
        exit_mode="fixed_t3",
        open_gap_range_pct=(-1.5, 2.0),
    )
    assert sim["status"] == "evaluated"
    assert sim["addon_triggered"] is True
    assert sim["addon_stage"] == "t1_close"
    assert sim["addon_date"] == "2026-06-09"
    assert sim["exit_date"] == "2026-06-10"
    assert sim["net_pnl"] > 0.0


def test_dual_track_burst_fallback_and_climax_guard_and_repo_identity() -> None:
    """验证协同方案 A（V2踏空->BURST替补、单槽位零重叠）、高潮日风控与逆回购/MTM闭环恒等式。"""
    dates = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06", "2026-07-07", "2026-07-08"]
    # 000001.SZ (V2) 在 07-02 跳空高开 +4.0% 超出 V2 上限 +2.0% 踏空；
    # 000002.SZ (BURST) 在 07-02 平开 10.0 并在 07-03 冲高大涨，应由 BURST 替补入场并持有至破位或期末！
    v2_bars = (
        [_bar("2026-06-29", 10.0, 10.1, 9.9, 10.0), _bar("2026-06-30", 10.0, 10.1, 9.9, 10.0)]
        + [
            _bar("2026-07-01", 10.0, 10.1, 9.9, 10.0),
            _bar("2026-07-02", 10.40, 10.60, 10.30, 10.50),
            _bar("2026-07-03", 10.50, 10.60, 10.40, 10.45),
            _bar("2026-07-06", 10.45, 10.50, 10.35, 10.40),
            _bar("2026-07-07", 10.40, 10.50, 10.30, 10.40),
            _bar("2026-07-08", 10.40, 10.50, 10.30, 10.40),
        ]
    )
    burst_bars = (
        [
            _bar("2026-06-24", 9.5, 9.6, 9.4, 9.5),
            _bar("2026-06-25", 9.6, 9.7, 9.5, 9.6),
            _bar("2026-06-26", 9.7, 9.8, 9.6, 9.7),
            _bar("2026-06-29", 9.8, 9.9, 9.7, 9.8),
            _bar("2026-06-30", 9.9, 10.0, 9.8, 9.9),
        ]
        + [
            _bar("2026-07-01", 9.9, 10.1, 9.85, 10.00),
            _bar("2026-07-02", 10.05, 11.00, 10.00, 10.95),
            _bar("2026-07-03", 11.00, 11.50, 10.90, 11.40),
            _bar("2026-07-06", 11.40, 11.45, 10.80, 10.85, turn=0.18),  # 回撤超4%退出
            _bar("2026-07-07", 10.80, 10.90, 10.60, 10.70),
            _bar("2026-07-08", 10.70, 10.80, 10.50, 10.60),
        ]
    )
    bar_index = {
        "000001.SZ": ([b["dt"] for b in v2_bars], v2_bars),
        "000002.SZ": ([b["dt"] for b in burst_bars], burst_bars),
    }
    bar_close_lookup = {
        sym: {b["dt"]: float(b["close"]) for b in bars}
        for sym, (_, bars) in bar_index.items()
    }
    # 07-01 绿灯（触发选股），之后全红灯空仓测试逆回购日息累积
    regime_by_date = {d: (_green_regime() if d == "2026-07-01" else _red_regime()) for d in dates}
    ew_by_date = {d: {"ew_ret": 0.0, "ew_nav": 1.0, "breadth_above_ma20": 0.8} for d in dates}
    v2_snaps = {
        d: {"candidates": [{"symbol": "000001.SZ", "name": "V2标的", "latest_close": 10.0}]}
        for d in dates
    }
    burst_snaps = {
        d: {"day_lu_count": 20, "candidates": [{"symbol": "000002.SZ", "name": "爆发标的", "latest_close": 10.0}]}
        for d in dates
    }
    climax_none = {d: {"avg_pct_chg_1d": 0.4, "is_climax_day": False} for d in dates}

    sp_fill_repo = DualTrackSpec(
        spec_id="TEST_方案A_逆回购",
        label="测试方案A+逆回购",
        scheduling_mode="dual_v2_first",
        v2_staged_entry=True,
        v2_open_gap_range_pct=(-1.5, 2.0),
        burst_market_gate="green_only",
        burst_open_gap_range_pct=(-1.5, 5.5),
        enable_repo_interest=True,
        slippage_pct=0.0,
    )
    res = run_dual_track_window_backtest(
        spec=sp_fill_repo,
        window_dates=dates,
        v2_snapshots=v2_snaps,
        burst_snapshots=burst_snaps,
        regime_by_date=regime_by_date,
        ew_by_date=ew_by_date,
        climax_by_date=climax_none,
        bar_index=bar_index,
        bar_close_lookup=bar_close_lookup,
        initial_capital=19938.2,
        include_daily_curve=True,
    )
    assert res["executed_trades"] == 1
    assert res["track_breakdown"]["burst_fallback_fill"] == 1
    assert res["trades"][0]["symbol"] == "000002.SZ"
    assert res["trades"][0]["is_fallback_fill"] is True
    assert res["repo_interest_yuan"] > 0.0
    # 精确检验账本流水与 MTM 日曲线期末净值严丝合缝闭环
    sum_pnl = sum(float(t["net_pnl"]) for t in res["trades"])
    assert abs((19938.2 + sum_pnl + res["repo_interest_yuan"]) - res["final_equity"]) < 0.05
    assert abs(res["final_equity"] - res["daily_curve"][-1]["equity"]) < 0.05

    # 若开启高潮日拦截且 07-01 为宽基高潮日，则 BURST 替补被禁止
    climax_hit = {d: {"avg_pct_chg_1d": 1.8 if d == "2026-07-01" else 0.2, "is_climax_day": d == "2026-07-01"} for d in dates}
    sp_climax = DualTrackSpec(
        spec_id="TEST_高潮拦截",
        label="测试高潮拦截",
        scheduling_mode="dual_v2_first",
        climax_guard=True,
        enable_repo_interest=False,
    )
    res_climax = run_dual_track_window_backtest(
        spec=sp_climax,
        window_dates=dates,
        v2_snapshots=v2_snaps,
        burst_snapshots=burst_snaps,
        regime_by_date=regime_by_date,
        ew_by_date=ew_by_date,
        climax_by_date=climax_hit,
        bar_index=bar_index,
        bar_close_lookup=bar_close_lookup,
        initial_capital=19938.2,
    )
    assert res_climax["executed_trades"] == 0


def test_ex_top2_and_climax_map_and_report_render(tmp_path: Path) -> None:
    """验证 Ex-Top2 去极值计算、宽基高潮日零前视识别与报告渲染。"""
    trades = [
        {"symbol": "A", "entry_date": "2026-01-05", "account_return_pct": 25.0, "net_return_pct": 25.0, "net_pnl": 5000.0},
        {"symbol": "B", "entry_date": "2026-01-10", "account_return_pct": 15.0, "net_return_pct": 15.0, "net_pnl": 3000.0},
        {"symbol": "C", "entry_date": "2026-01-15", "account_return_pct": -5.0, "net_return_pct": -5.0, "net_pnl": -1000.0},
        {"symbol": "D", "entry_date": "2026-01-20", "account_return_pct": -4.0, "net_return_pct": -4.0, "net_pnl": -800.0},
    ]
    ex2 = _compute_ex_top_metrics(trades, 2)
    assert ex2["remaining_trades"] == 2
    expected_ret = ((1.0 - 0.05) * (1.0 - 0.04) - 1.0) * 100.0
    assert abs(ex2["return_pct"] - round(expected_ret, 2)) < 0.02

    # 高潮日识别：mock BenchmarkStore 对象
    class _FakeBStore:
        def load_bars(self, sym: str) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"dt": "2026-12-07", "close": 100.0},
                    {"dt": "2026-12-08", "close": 101.6},  # +1.6% >= +1.5%
                ]
            )

    cmap = build_climax_map_from_benchmarks(["2026-12-07", "2026-12-08"], climax_threshold_pct=1.5, bstore=_FakeBStore())  # type: ignore[arg-type]
    assert cmap["2026-12-08"]["is_climax_day"] is True
    assert cmap["2026-12-07"]["is_climax_day"] is False

    # 测试 Markdown 渲染与 BacktestFacade 暴露 dual_track_benchmark 字段
    wf_dir = tmp_path / "walk_forward_reports"
    wf_dir.mkdir(parents=True, exist_ok=True)
    mock_payload = {
        "meta": {
            "generated_at": "2026-12-08T16:00:00+08:00",
            "initial_capital": 19938.2,
            "eval_range": ["2026-03-05", "2026-12-08"],
            "eval_days": 188,
            "is_days": 94,
            "is_range": ["2026-03-05", "2026-07-21"],
            "oos_days": 94,
            "oos_range": ["2026-07-22", "2026-12-08"],
            "regime_distribution": {
                "full": {"green": 60, "yellow": 23, "red": 105},
                "is": {"green": 44, "yellow": 11, "red": 39},
                "oos": {"green": 16, "yellow": 12, "red": 66},
            },
            "climax_threshold_pct": 1.5,
            "climax_days_count": 32,
            "climax_days_sample": ["2026-11-30"],
            "slippage_base_pct": 0.15,
            "slippage_stress_pct": 0.30,
            "elapsed_sec": 1.2,
            "primary_baseline_id": "DUAL_V2_FIRST_BURST_FILL",
        },
        "comparison_rows": [
            {
                "spec_id": "DUAL_V2_FIRST_BURST_FILL",
                "label": "方案A",
                "full_return_pct": 55.95,
                "full_mdd_pct": 9.51,
                "full_calmar": 8.56,
                "full_trades": 31,
                "full_win_rate_pct": 51.6,
                "full_pf": 1.88,
                "full_fees": 701.0,
                "avg_util_pct": 71.3,
                "low_util_count": 16,
                "repo_interest_yuan": 0.0,
                "is_return_pct": 39.03,
                "is_trades": 20,
                "oos_return_pct": 12.50,
                "oos_trades": 11,
                "oos_win_rate_pct": 54.5,
                "ex_top1_full_pct": 41.71,
                "ex_top2_full_pct": 28.94,
                "ex_top1_oos_pct": 3.68,
                "ex_top2_oos_pct": -4.01,
                "rolling_60d_win_pct": 61.5,
                "mc_positive_prob_pct": 96.3,
                "mc_median_return_pct": 54.6,
                "slip_2x_full_pct": 46.72,
                "slip_2x_oos_pct": 9.99,
                "staged_stats": {
                    "v2_trades": 28,
                    "staged_attempts": 26,
                    "addon_triggered_count": 12,
                    "addon_t0_close_count": 9,
                    "addon_t1_close_count": 3,
                    "addon_trigger_rate_pct": 46.2,
                    "trial_half_stop_saved_count": 7,
                    "post_addon_stop_count": 5,
                    "extra_addon_fee_yuan": 61.6,
                    "fallback_single_shot_count": 2,
                },
                "track_breakdown": {"burst_fallback_fill": 3},
            }
        ],
        "plateaus": {
            "v2_plateau": {
                "grid_size": 9,
                "both_positive_count": 9,
                "both_positive_ratio_pct": 100.0,
                "full_return_median_pct": 44.79,
                "full_return_min_pct": 28.73,
                "oos_return_median_pct": 12.50,
                "oos_return_min_pct": 12.50,
                "rows": [
                    {
                        "addon_min_profit_pct": 1.5,
                        "open_gap_max_pct": 2.0,
                        "is_default_center": True,
                        "full_return_pct": 45.69,
                        "oos_return_pct": 12.50,
                        "full_mdd_pct": 8.54,
                        "full_calmar": 7.68,
                        "addon_trigger_rate_pct": 44.4,
                    }
                ],
            },
            "burst_plateau": {
                "grid_size": 18,
                "full_positive_count": 18,
                "oos_positive_count": 18,
                "oos_positive_ratio_pct": 100.0,
                "oos_ex_top1_positive_count": 0,
                "oos_return_median_pct": 3.71,
                "oos_return_min_pct": 3.71,
                "oos_return_max_pct": 3.71,
                "veto_triggered": True,
                "audit_verdict": "测试否决文案",
                "rows": [
                    {
                        "open_gap_max_pct": 5.5,
                        "stagnation_days": 2,
                        "trail_dd_pct": 4.0,
                        "is_default_center": True,
                        "full_return_pct": 85.23,
                        "oos_return_pct": 3.71,
                        "oos_ex_top1_pct": -23.8,
                        "oos_ex_top2_pct": -23.6,
                        "oos_trades": 6,
                        "oos_win_rate_pct": 16.7,
                        "full_mdd_pct": 29.18,
                    }
                ],
            },
        },
    }
    (wf_dir / "dual_track_portfolio_results.json").write_text(json.dumps(mock_payload, ensure_ascii=False), encoding="utf-8")
    md_out = render_dual_track_report_md(mock_payload)
    assert "DUAL_V2_FIRST_BURST_FILL" in md_out
    assert "BURST 18 点参数高原明细" in md_out

    settings = AppSettings(data_store_dir=tmp_path)
    ctx = ServiceContext(settings=settings)
    facade = BacktestFacade(ctx)
    loaded = facade._load_dual_track_benchmark()
    assert loaded is not None
    assert loaded["available"] is True
    assert loaded["rows"][0]["spec_id"] == "DUAL_V2_FIRST_BURST_FILL"
    assert loaded["plateau_summary"]["veto_triggered"] is True
    report = facade.get_backtest_report()
    assert report["summary"]["dual_track_benchmark"]["available"] is True


def test_frontend_dual_track_js_dom_contract() -> None:
    """用 Node 验证 backtest_dual_track.js 在有数据和空数据场景下均正确操控 DOM。"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    js_path = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "js" / "backtest_dual_track.js"
    js_url = js_path.resolve().as_uri()
    script = f"""
const els = {{
  "#bt-dual-track-section": {{ style: {{ display: "none" }} }},
  "#bt-dual-track-meta": {{ textContent: "" }},
  "#bt-dual-track-verdict": {{ innerHTML: "" }},
  "#bt-dual-track-table tbody": {{ innerHTML: "" }},
  "#bt-dual-track-plateaus": {{ innerHTML: "" }},
}};
globalThis.document = {{
  getElementById(id) {{ return els["#" + id] || null; }},
  querySelector(sel) {{ return els[sel] || null; }},
}};
const mod = await import({json.dumps(js_url)});
mod.renderDualTrackBenchmarkSection(null);
if (els["#bt-dual-track-section"].style.display !== "none") throw new Error("空数据未隐藏");
mod.renderDualTrackBenchmarkSection({{
  available: true,
  initial_capital: 19938.2,
  eval_range: ["2026-03-05", "2026-12-08"],
  eval_days: 188,
  climax_days_count: 32,
  primary_baseline_id: "DUAL_V2_FIRST_BURST_FILL",
  regime_distribution: {{ full: {{ green: 60, yellow: 23, red: 105 }}, oos: {{ green: 16, yellow: 12, red: 66 }} }},
  plateau_summary: {{
    v2_grid_size: 9, v2_both_positive_count: 9, v2_both_positive_ratio_pct: 100.0,
    v2_full_return_median_pct: 44.79, v2_oos_return_median_pct: 12.5,
    burst_grid_size: 18, burst_oos_positive_count: 18, burst_oos_ex_top1_positive_count: 0,
    burst_oos_return_median_pct: 3.71, veto_triggered: true, audit_verdict: "过拟合告警OK"
  }},
  rows: [{{
    spec_id: "DUAL_V2_FIRST_BURST_FILL",
    label: "7. 协同方案A",
    full_return_pct: 55.95,
    full_mdd_pct: 9.51,
    full_calmar: 8.56,
    full_trades: 31,
    full_win_rate_pct: 51.6,
    full_pf: 1.88,
    is_return_pct: 39.03,
    is_trades: 20,
    oos_return_pct: 12.5,
    oos_trades: 11,
    oos_win_rate_pct: 54.5,
    ex_top2_full_pct: 28.94,
    ex_top2_oos_pct: -4.01,
    mc_positive_prob_pct: 96.3,
    slip_2x_full_pct: 46.72,
    slip_2x_oos_pct: 9.99,
    avg_util_pct: 71.3,
    low_util_count: 16,
    repo_interest_yuan: 0,
    staged_stats: {{ v2_trades: 28, staged_attempts: 26, addon_triggered_count: 12, addon_trigger_rate_pct: 46.2, trial_half_stop_saved_count: 7, extra_addon_fee_yuan: 61.6, fallback_single_shot_count: 2 }},
    track_breakdown: {{ burst_fallback_fill: 3 }},
  }}],
}});
if (els["#bt-dual-track-section"].style.display !== "block") throw new Error("有数据未显示");
if (!els["#bt-dual-track-table tbody"].innerHTML.includes("DUAL_V2_FIRST_BURST_FILL")) throw new Error("未渲染行");
if (!els["#bt-dual-track-table tbody"].innerHTML.includes("9.51%")) throw new Error("未正确读取 full_mdd_pct");
if (!els["#bt-dual-track-verdict"].innerHTML.includes("过拟合告警OK")) throw new Error("未渲染裁决");
console.log("DUAL_TRACK_DOM_CONTRACT_OK");
"""
    proc = subprocess.run([node_bin, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node校验失败: {proc.stderr or proc.stdout}"
    assert "DUAL_TRACK_DOM_CONTRACT_OK" in proc.stdout


def test_default_specs_include_final_synergy_repo_and_narrow_control() -> None:
    """确认默认实验矩阵已内置微调后定调主基准（方案A+[-1.5%,+8.0%]+空仓逆回购）及微调前窄上限对照。"""
    specs = {s.spec_id: s for s in build_default_dual_track_specs()}
    assert "DUAL_V2_FIRST_BURST_REPO" in specs
    primary = specs["DUAL_V2_FIRST_BURST_REPO"]
    assert primary.scheduling_mode == "dual_v2_first"
    assert primary.v2_staged_entry is True
    assert primary.v2_top_k == 1
    assert primary.prefer_high_util is False
    assert primary.enable_repo_interest is True
    assert primary.v2_open_gap_range_pct == (-1.5, 8.0)
    assert primary.burst_market_gate == "green_only"

    assert "DUAL_V2_NARROW_CAP_REPO" in specs
    narrow = specs["DUAL_V2_NARROW_CAP_REPO"]
    assert narrow.v2_open_gap_range_pct == (-1.5, 2.0)
    assert narrow.enable_repo_interest is True
    assert narrow.prefer_high_util is False
    assert narrow.burst_market_gate == "green_only"
