"""P1 量化实战闭环与数据门禁全量离线回归测试套件（100% 离线隔离，零外网请求）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts import run_daily as run_daily_mod
from scripts.run_daily import DailyRunConfig, run_daily_pipeline
from src.ai_agent.prompts import PROMPT_VERSION, compute_prompt_template_hash
from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    UMPVerdict,
)
from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import evaluate_recommendations, simulate_trend_ride_exit
from src.backtest.limit_up_evaluator import (
    evaluate_limit_up_signals,
    parse_limit_up_model_groups,
)
from src.backtest.portfolio_curve import simulate_single_slot_portfolio
from src.backtest.position_sizer import (
    apply_execution_slippage,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, SmallCapRiskConfig
from src.data.normalizer import normalize_kline_df
from src.data.providers.base import MarketDataError, MarketDataProvider
from src.data.providers.fuyao_provider import FuyaoProvider, date_to_shanghai_ms
from src.data.providers.router import FailoverMarketDataProvider
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.web.app import create_app
from src.web.service import DashboardService


def _make_isolated_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    """构造完全离线隔离的配置实例，绝不触碰真实 .env、账本或线上数据库。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 离线测试空档案\n", encoding="utf-8")
    tl.write_text("# 离线测试空日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        **overrides,
    )
    cfg.ensure_directories()
    return cfg


def _make_kline_df(
    symbol: str,
    dates: Sequence[str],
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    turnover_rate: float = 6.5,
    include_turnover: bool = True,
) -> pd.DataFrame:
    """构造满足契约的标准前复权测试日线表。"""
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": list(dates),
            "open": list(opens),
            "high": list(highs),
            "low": list(lows),
            "close": list(closes),
            "volume": [1.5e7] * len(dates),
            "amount": [float(c) * 1.5e7 for c in closes],
            "turnover_rate": [turnover_rate] * len(dates),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


def _make_ai_rec(
    *,
    symbol: str,
    as_of_date: str,
    ref_close: float,
    quant_score: float = 82.0,
    final_rating: str = "强烈看多",
    ump_status: str = "pass",
    position_ratio: float = 1.0,
    entry_mode: str = "breakout_follow",
) -> AIDecisionRecord:
    """构造通过 Pydantic 强校验的离线推荐记录。"""
    hard_stop = round(ref_close * 0.95, 2)
    is_watch = position_ratio == 0.0 or entry_mode == "watch_only"
    dash = DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": f"{symbol} P1 测试决策结论。",
            "rating": final_rating,
            "ai_score": quant_score,
            "catalysts": ["P1 离线主线测试催化"],
            "risk_alerts": [f"严守 {hard_stop} 元硬止损"],
            "key_levels": {
                "support_price": round(ref_close * 0.96, 2),
                "resistance_price": round(ref_close * 1.12, 2),
                "stop_loss_price": hard_stop,
            },
            "t1_plan": {
                "entry_mode": "watch_only" if is_watch else entry_mode,
                "position_ratio": 0.0 if is_watch else 1.0,
                "planned_shares": 0 if is_watch else 500,
                "capital_utilization_pct": 0.0 if is_watch else 0.85,
                "trigger_condition": "次日竞价承接稳健按单票满仓执行。",
                "invalid_condition": "若核按钮低开则无条件放弃。",
                "hard_stop_price": hard_stop,
                "trailing_stop_rule": "阶段一 -5% 硬止损，阶段二 MA10 生命线。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "满仓手数", "status": "pass", "detail": "单票满仓合规"},
                {"item": "风控护栏", "status": "pass", "detail": "无接盘陷阱"},
            ],
            "news_digest": "测试离线资讯",
        }
    )
    return AIDecisionRecord(
        run_id="p1_test",
        as_of_date=as_of_date,
        symbol=symbol,
        stock_name=symbol,
        ref_close_price=ref_close,
        quant_score=quant_score,
        llm_rating=final_rating,
        final_rating=final_rating,
        ai_score=quant_score,
        ump_verdict=UMPVerdict(
            status=ump_status,
            original_rating=final_rating,
            final_rating=final_rating,
            hits=[],
            summary="测试裁决",
        ),
        dashboard=dash,
        news_status="empty",
        news_count=0,
        model_name="p1-test-model",
        prompt_version=PROMPT_VERSION,
        prompt_hash=compute_prompt_template_hash(),
        is_mock=True,
        created_at="2026-12-01T18:00:00+08:00",
    )


# =====================================================================
# 场景 1：滑点涨跌停钳位 + simulate_trend_ride_exit 含滑点净收益严格低于零滑点
# =====================================================================
class TestSlippageAndTrendRideClamping:
    """验证涨跌停边界内滑点计算、配置环境变量映射及 Hybrid 含滑点净收益收敛。"""

    def test_slippage_clamping_and_env_config(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 1. 零滑点与非正价格原样保留 2 位小数
        assert apply_execution_slippage(10.123, "buy", slippage_pct=0.0) == 10.12
        assert apply_execution_slippage(10.123, "sell", slippage_pct=-0.01) == 10.12
        assert apply_execution_slippage(0.0, "buy", slippage_pct=0.0015) == 0.0

        # 2. 常规买入加价 / 卖出减价
        assert apply_execution_slippage(20.0, "buy", slippage_pct=0.0015, limit_up_price=22.0) == pytest.approx(20.03)
        assert apply_execution_slippage(20.0, "sell", slippage_pct=0.0015, limit_down_price=18.0) == pytest.approx(19.97)

        # 3. 紧贴涨停价买入：加滑点后严格钳位不超过涨停价
        assert apply_execution_slippage(10.99, "buy", slippage_pct=0.0015, limit_up_price=11.00) == pytest.approx(11.00)
        assert apply_execution_slippage(11.00, "buy", slippage_pct=0.0015, limit_up_price=11.00) == pytest.approx(11.00)

        # 4. 紧贴跌停价卖出：减滑点后严格钳位不低于跌停价
        assert apply_execution_slippage(9.01, "sell", slippage_pct=0.0015, limit_down_price=9.00) == pytest.approx(9.00)
        assert apply_execution_slippage(9.00, "sell", slippage_pct=0.0015, limit_down_price=9.00) == pytest.approx(9.00)

        # 5. 默认配置与环境变量 BACKTEST_SLIPPAGE_PCT / SYNC_* 映射校验
        cfg_default = _make_isolated_settings(tmp_path / "cfg_def")
        assert cfg_default.slippage_pct == pytest.approx(0.0015)
        assert cfg_default.small_cap_risk.slippage_pct == pytest.approx(0.0015)
        assert cfg_default.sync_overlap_days == 3
        assert cfg_default.sync_adj_drift_threshold_pct == pytest.approx(0.005)
        assert cfg_default.sync_min_completeness_ratio == pytest.approx(0.92)
        assert cfg_default.sync_symbol_missing_threshold_pct == pytest.approx(0.10)

        monkeypatch.setenv("BACKTEST_SLIPPAGE_PCT", "0.0025")
        monkeypatch.setenv("SYNC_OVERLAP_DAYS", "4")
        monkeypatch.setenv("SYNC_MIN_COMPLETENESS_RATIO", "0.95")
        cfg_env = _make_isolated_settings(tmp_path / "cfg_env")
        assert cfg_env.slippage_pct == pytest.approx(0.0025)
        assert cfg_env.small_cap_risk.slippage_pct == pytest.approx(0.0025)
        assert cfg_env.sync_overlap_days == 4
        assert cfg_env.sync_min_completeness_ratio == pytest.approx(0.95)

    def test_trend_ride_with_slippage_strictly_lower_than_zero_slippage_and_empty_curve(
        self, tmp_path: Path
    ) -> None:
        prior_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=20)]
        prior_bars = [{"dt": d, "open": 20.0, "high": 20.6, "low": 19.5, "close": 20.0} for d in prior_dts]
        fut_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=6)]
        fut_bars = [
            {"dt": fut_dts[0], "open": 20.0, "high": 21.6, "low": 19.8, "close": 21.4},
            {"dt": fut_dts[1], "open": 21.4, "high": 23.4, "low": 21.2, "close": 23.2},
            {"dt": fut_dts[2], "open": 23.2, "high": 25.2, "low": 23.0, "close": 25.0},
            {"dt": fut_dts[3], "open": 25.0, "high": 25.5, "low": 22.0, "close": 22.2},  # 阶段二 -10% 回撤止盈
            {"dt": fut_dts[4], "open": 22.0, "high": 22.3, "low": 21.0, "close": 21.2},
            {"dt": fut_dts[5], "open": 21.0, "high": 21.2, "low": 20.4, "close": 20.5},
        ]

        res_zero = simulate_trend_ride_exit(
            prior_bars, fut_bars, t0_close=20.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0)
        )
        res_slip = simulate_trend_ride_exit(
            prior_bars, fut_bars, t0_close=20.0, risk_cfg=SmallCapRiskConfig(slippage_pct=0.0015)
        )

        assert res_zero["status"] == "evaluated"
        assert res_slip["status"] == "evaluated"
        assert res_slip["entry_price"] > res_zero["entry_price"]
        assert res_slip["exit_price"] < res_zero["exit_price"]
        assert res_slip["stock_return_pct"] < res_zero["stock_return_pct"]
        assert res_slip["net_pnl"] < res_zero["net_pnl"]

        # 空推荐场景返回初始本金 20000.0、0 交易的合法空 portfolio_curve
        cfg = _make_isolated_settings(tmp_path / "empty_bt")
        rep_empty = evaluate_recommendations(settings=cfg, sync_benchmark=False, offline=True, save_evals=False)
        pc = rep_empty["portfolio_curve"]
        assert pc["initial_capital"] == 20000.0
        for tk in ("trend_ride", "fixed_short"):
            tr = pc["tracks"][tk]
            assert tr["final_equity"] == 20000.0
            assert tr["executed_trades"] == 0
            assert tr["total_return_pct"] == 0.0
            assert tr["max_drawdown_pct"] == 0.0
            assert tr["calmar_ratio"] is None
            assert tr["trades"] == []
            assert tr["equity_curve"] == []


# =====================================================================
# 场景 2：单槽位互斥串联（t1_plan 过滤 + 同日冲突 + 占用跳过 + 无缝接力 + 复利重算 + 亏损买不起不顺延）
# =====================================================================
class TestSingleSlotPortfolioCurveCompounding:
    """验证 MAX_HOLDINGS=1 单槽位互斥交收、真实滚存复利重算、回撤及亏损后买不起不顺延。"""

    def test_single_slot_mutex_compounding_drawdown_and_unaffordable_no_fallback(self) -> None:
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)

        recs = [
            # Day 1 (2026-10-01)：4 只候选
            # - R1：veto 过滤
            {"id": 1, "as_of_date": "2026-10-01", "symbol": "600001.SH", "final_rating": "强烈看多", "ump_status": "veto", "quant_score": 99.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},
            # - R2：dashboard.t1_plan.position_ratio=0.0（watch_only）过滤
            {"id": 2, "as_of_date": "2026-10-01", "symbol": "600002.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 98.0, "dashboard": {"t1_plan": {"position_ratio": 0.0}}},
            # - R3：谨慎看多 95 分（低于强烈看多 80 分）
            {"id": 3, "as_of_date": "2026-10-01", "symbol": "600003.SH", "final_rating": "谨慎看多", "ump_status": "downgrade", "quant_score": 95.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},
            # - R4 & R5：同为强烈看多 85 分，按 symbol ASC 锁定 600010.SH（R4）为唯一 Top 1！
            {"id": 4, "as_of_date": "2026-10-01", "symbol": "600010.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 85.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},
            {"id": 5, "as_of_date": "2026-10-01", "symbol": "600020.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 85.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},

            # Day 2 (2026-10-02)：R4 持有至 2026-10-05，as_of_date < exit_date -> 占用跳过
            {"id": 6, "as_of_date": "2026-10-02", "symbol": "600030.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 92.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},

            # Day 3 (2026-10-05)：恰好等于 R4 的 exit_date -> 盘后新推荐无缝接力！
            {"id": 7, "as_of_date": "2026-10-05", "symbol": "600040.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 88.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},

            # Day 4 (2026-10-08)：R7 在 10-08 大亏清仓，账户权益跌破 17000 元；
            # 当日 Top 1（R8）股价 175 元（2 万原本买得起，但亏损回撤后已买不起 1 手！），
            # 同日 Top 2（R9）股价 10 元暴涨 +30% -> 严禁顺延买 R9！
            {"id": 8, "as_of_date": "2026-10-08", "symbol": "600050.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 91.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},
            {"id": 9, "as_of_date": "2026-10-08", "symbol": "600060.SH", "final_rating": "强烈看多", "ump_status": "pass", "quant_score": 80.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}},
        ]

        # R4：20.0 买 -> 26.0 卖（+30%，2万买 900 股赚约 5370 元，权益升至 ~25370）
        # R7：20.0 买 -> 13.0 卖（-35%，25370 复利可买 1200 股而非 900 股！大亏约 8425 元，权益回撤至 ~16945 < 17500）
        # R8：175.0 买 -> 190.0 卖（静态 2 万可买 1 手，但复利亏损后 equity ~16945 买不起 1 手！）
        # R9：10.0 买 -> 13.0 卖（若误顺延将会大赚）
        trend_details = [
            {"rec_id": 4, "as_of_date": "2026-10-01", "symbol": "600010.SH", "status": "evaluated", "entry_date": "2026-10-02", "entry_price": 20.0, "exit_date": "2026-10-05", "exit_price": 26.0, "exit_reason": "hybrid_p2_trail"},
            {"rec_id": 6, "as_of_date": "2026-10-02", "symbol": "600030.SH", "status": "evaluated", "entry_date": "2026-10-05", "entry_price": 10.0, "exit_date": "2026-10-06", "exit_price": 12.0, "exit_reason": "horizon_close"},
            {"rec_id": 7, "as_of_date": "2026-10-05", "symbol": "600040.SH", "status": "evaluated", "entry_date": "2026-10-06", "entry_price": 20.0, "exit_date": "2026-10-08", "exit_price": 13.0, "exit_reason": "hard_stop_gap_open"},
            {"rec_id": 8, "as_of_date": "2026-10-08", "symbol": "600050.SH", "status": "evaluated", "entry_date": "2026-10-09", "entry_price": 175.0, "exit_date": "2026-10-12", "exit_price": 190.0, "exit_reason": "horizon_close"},
            {"rec_id": 9, "as_of_date": "2026-10-08", "symbol": "600060.SH", "status": "evaluated", "entry_date": "2026-10-09", "entry_price": 10.0, "exit_date": "2026-10-12", "exit_price": 13.0, "exit_reason": "horizon_close"},
        ]

        res = simulate_single_slot_portfolio(recs, trend_details, [], risk_cfg=rcfg, short_horizon=3)
        tr = res["tracks"]["trend_ride"]

        assert tr["executed_trades"] == 2
        assert [t["symbol"] for t in tr["trades"]] == ["600010.SH", "600040.SH"]
        assert tr["skipped_occupied_count"] == 1
        assert tr["skipped_untradable_count"] == 1  # R8 复利回撤后买不起 1 手，且绝不顺延买 R9
        assert tr["win_trades"] == 1
        assert tr["win_rate_pct"] == pytest.approx(50.0)

        # 验证真实复利重算：第 1 笔 20000 元在 20 元买 900 股；盈利后第 2 笔权益 > 25000 元在 20 元买 1200 股！
        t1, t2 = tr["trades"]
        assert t1["shares"] == 900
        exp1 = calculate_net_trade_return(20.0, 26.0, rcfg, shares=900)
        eq_after_1 = round(20000.0 + exp1["net_pnl"], 2)
        assert t1["equity_after"] == pytest.approx(eq_after_1)

        rcfg2 = rcfg.model_copy(update={"account_capital": eq_after_1})
        pos2 = calculate_single_stock_position(20.0, rcfg2)
        assert pos2.shares == 1200  # 严格证明重算了真实滚存复利手数（非固定 2 万的 900 股）
        exp2 = calculate_net_trade_return(20.0, 13.0, rcfg2, shares=pos2.shares)
        eq_after_2 = round(eq_after_1 + exp2["net_pnl"], 2)
        assert t2["shares"] == 1200
        assert t2["net_pnl"] == pytest.approx(exp2["net_pnl"])
        assert tr["final_equity"] == pytest.approx(eq_after_2)
        assert tr["final_equity"] < 17500.0

        # 验证回撤与 Calmar 比（最大回撤 > 0 时非 None）
        expected_dd = round((eq_after_1 - eq_after_2) / eq_after_1 * 100.0, 3)
        assert tr["max_drawdown_pct"] == pytest.approx(expected_dd, abs=0.01)
        assert tr["calmar_ratio"] == pytest.approx(round(tr["total_return_pct"] / tr["max_drawdown_pct"], 3), abs=0.01)
        assert len(tr["equity_curve"]) == 2


# =====================================================================
# 场景 3：Top 1 次日一字涨停踏空直接空仓，严禁顺延买同日暴涨 Top 2
# =====================================================================
class TestTop1UntradableNeverFallsBackToTop2:
    """端到端验证 Top 1 次日一字涨停或跳空放弃时直接保持空仓，绝不顺延买同日暴涨 Top 2。"""

    def test_top1_limit_up_and_open_gap_never_fallback_to_top2(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=10)]
        t0 = dts[0]

        # Top 1（600111.SH）：T+1 一字涨停不可成交（OHLC=11.0 相对 T0=10.0）
        df_top1 = _make_kline_df(
            "600111.SH",
            dts,
            opens=[10.0, 11.0] + [11.5] * 8,
            highs=[10.2, 11.0] + [12.0] * 8,
            lows=[9.8, 11.0] + [11.2] * 8,
            closes=[10.0, 11.0] + [11.8] * 8,
        )
        # Top 2（600222.SH）：T+1 平开后暴涨 +25%
        df_top2 = _make_kline_df(
            "600222.SH",
            dts,
            opens=[20.0, 20.0, 22.0, 24.0, 25.0, 25.5, 26.0, 26.5, 27.0, 27.5],
            highs=[20.3, 22.0, 24.2, 25.2, 25.8, 26.2, 26.8, 27.2, 27.8, 28.0],
            lows=[19.8, 19.9, 21.8, 23.8, 24.8, 25.2, 25.8, 26.2, 26.8, 27.2],
            closes=[20.0, 21.8, 23.9, 25.0, 25.5, 26.0, 26.5, 27.0, 27.5, 27.8],
        )
        df_bm = _make_kline_df(
            "000300.SH",
            dts,
            opens=[4000.0] * 10,
            highs=[4020.0] * 10,
            lows=[3990.0] * 10,
            closes=[4000.0 + i * 5.0 for i in range(10)],
            include_turnover=False,
        )

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        p_store.upsert_daily_bars(pd.concat([df_top1, df_top2], ignore_index=True))
        b_store = BenchmarkStore(cfg.benchmarks_dir)
        b_store.save_bars(df_bm, symbol="000300.SH")
        repo = RecommendationRepository(cfg.sqlite_path)
        repo.save_recommendations(
            [
                _make_ai_rec(symbol="600111.SH", as_of_date=t0, ref_close=10.0, quant_score=95.0),
                _make_ai_rec(symbol="600222.SH", as_of_date=t0, ref_close=20.0, quant_score=85.0),
            ]
        )

        report = evaluate_recommendations(
            repository=repo,
            parquet_store=p_store,
            benchmark_store=b_store,
            settings=cfg,
            entry_mode="next_open",
            sync_benchmark=False,
            offline=True,
            save_evals=True,
        )
        pc = report["portfolio_curve"]
        for track_name in ("trend_ride", "fixed_short"):
            track = pc["tracks"][track_name]
            assert track["executed_trades"] == 0
            assert track["skipped_untradable_count"] == 1
            assert track["final_equity"] == 20000.0
            assert track["total_net_pnl"] == 0.0
            assert track["trades"] == []


# =====================================================================
# 场景 4：增量 3 日重叠前复权漂移检测拦截 + 保留早年历史的单股全量重刷（含失败保旧数据）
# =====================================================================
class TestIncrementalAdjDriftAndMissingDetection:
    """验证 3 日重叠单次批量查库、>0.5% 漂移拦截与保留早年历史重刷、失败保原数据及单股缺失告警。"""

    def test_overlap_drift_batch_check_full_refresh_preserves_early_history_and_failure_keeps_old(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.data.sync import sync_daily_bars_incremental

        cfg = _make_isolated_settings(
            tmp_path,
            sync_overlap_days=3,
            sync_adj_drift_threshold_pct=0.005,
            sync_symbol_missing_threshold_pct=0.10,
            default_history_days=60,
        )
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        s_store = AppSQLiteStore(cfg.sqlite_path)

        # 构造早年历史（2024 年）+ 2026 年最近存量历史（截至 2026-11-25）
        early_dates = ["2024-06-03", "2024-06-04"]
        recent_old_dates = ["2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25"]
        cal_days = [
            "2026-11-18",
            "2026-11-19",
            "2026-11-20",
            "2026-11-23",
            "2026-11-24",
            "2026-11-25",
            "2026-11-26",
            "2026-11-27",
        ]

        def _const_df(sym: str, dts: Sequence[str], px: float) -> pd.DataFrame:
            return _make_kline_df(
                sym,
                dts,
                opens=[px] * len(dts),
                highs=[px * 1.02] * len(dts),
                lows=[px * 0.98] * len(dts),
                closes=[px] * len(dts),
            )

        # 预置 3 只股本地存量：均含 2024 早年历史 + 2026-11-19~11-25（原价格 20.0）
        # 第 4 只股 600004.SH 模拟正常区间但缺失 2/5 天（40% > 10% 缺失率）
        seed_frames = [
            _const_df("600001.SH", early_dates + recent_old_dates, 20.0),  # 正常增量无漂移
            _const_df("600002.SH", early_dates + recent_old_dates, 20.0),  # 除权漂移 10% -> 重刷成功且保 2024 历史
            _const_df("600003.SH", early_dates + recent_old_dates, 20.0),  # 除权漂移 10% -> 重刷失败保原本地数据
            _const_df("600004.SH", recent_old_dates, 20.0),               # 增量窗口 5 天仅返回 3 天 -> 缺日告警
        ]
        p_store.upsert_daily_bars(pd.concat(seed_frames, ignore_index=True))

        # 监控 p_store.query_daily_bars 调用次数：整块 4 只股只能查 1 次（严禁 N+1）
        orig_query = p_store.query_daily_bars
        query_calls: List[Dict[str, Any]] = []

        def _spy_query(*args: Any, **kwargs: Any) -> pd.DataFrame:
            query_calls.append({"args": args, "kwargs": kwargs})
            return orig_query(*args, **kwargs)

        monkeypatch.setattr(p_store, "query_daily_bars", _spy_query)

        full_refresh_requests: List[tuple[str, str, str]] = []

        class _DriftStubProvider(MarketDataProvider):
            name = "stub_src"

            def fetch_daily_bars(
                self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq"
            ) -> pd.DataFrame:
                # 若起点是早于 2026 的全量重刷请求
                if start_date < "2026-01-01":
                    full_refresh_requests.append((symbol, start_date, end_date))
                    if symbol == "600002.SH":
                        # 成功返回含 2024 早年历史的全新前复权序列（价格 18.0）
                        return _const_df(symbol, early_dates + recent_old_dates + ["2026-11-26", "2026-11-27"], 18.0)
                    if symbol == "600003.SH":
                        raise MarketDataError("模拟 600003.SH 全量重刷超时失败")

                # 正常增量窗口应为 2026-11-23 ~ 2026-11-27（包含 23/24/25 三日重叠）
                inc_dts = [d for d in cal_days if start_date <= d <= end_date]
                if symbol == "600001.SH":
                    return _const_df(symbol, inc_dts, 20.04)  # 相对 20.0 仅差 0.2% <= 0.5%
                if symbol in ("600002.SH", "600003.SH"):
                    return _const_df(symbol, inc_dts, 18.0)   # 相对 20.0 差 10% > 0.5% 触发漂移拦截
                if symbol == "600004.SH":
                    # 5 天窗口只返回 3 天（缺失 40% > 10%）
                    return _const_df(symbol, [d for d in inc_dts if d not in ("2026-11-24", "2026-11-26")], 20.0)
                return _const_df(symbol, inc_dts, 20.0)

            def fetch_stock_list(self) -> pd.DataFrame:
                return pd.DataFrame()

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return list(cal_days)

        router = FailoverMarketDataProvider([_DriftStubProvider()], max_workers=2)
        summary = sync_daily_bars_incremental(
            symbols=["600001.SH", "600002.SH", "600003.SH", "600004.SH"],
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date="2026-11-27",
            checkpoint_batch_size=200,
        )

        # 1. 验证整块只做 1 次批量 DuckDB 查询（零 N+1）
        assert len(query_calls) == 1
        assert sorted(query_calls[0]["kwargs"]["symbols"]) == ["600001.SH", "600002.SH", "600003.SH", "600004.SH"]

        # 2. 验证漂移计数与事件
        assert summary["adj_drift_count"] == 2
        assert summary["adj_drift_repaired_count"] == 1
        ev_by_sym = {e["symbol"]: e for e in summary["adj_drift_events"]}
        assert ev_by_sym["600002.SH"]["repaired"] is True
        assert ev_by_sym["600002.SH"]["full_refresh_start"] == "2024-06-03"  # 严格保留早年历史起点
        assert ev_by_sym["600003.SH"]["repaired"] is False
        assert ("600002.SH", "2024-06-03", "2026-11-27") in full_refresh_requests
        assert ("600003.SH", "2024-06-03", "2026-11-27") in full_refresh_requests

        # 3. 核验落盘真实数据：
        # - 600001.SH 正常增量拼表至 11-27
        q1 = orig_query(symbols=["600001.SH"])
        assert q1["dt"].max().strftime("%Y-%m-%d") == "2026-11-27"
        assert q1["dt"].min().strftime("%Y-%m-%d") == "2024-06-03"

        # - 600002.SH 已整股重刷至 18.0 且 2024 早年历史完好保留
        q2 = orig_query(symbols=["600002.SH"])
        assert q2["dt"].min().strftime("%Y-%m-%d") == "2024-06-03"
        assert q2["dt"].max().strftime("%Y-%m-%d") == "2026-11-27"
        assert (q2["close"] == 18.0).all()

        # - 600003.SH 重刷失败：原本地 2024~2026-11-25 完整数据（close=20.0）丝毫无损，脏增量未被拼入！
        q3 = orig_query(symbols=["600003.SH"])
        assert q3["dt"].min().strftime("%Y-%m-%d") == "2024-06-03"
        assert q3["dt"].max().strftime("%Y-%m-%d") == "2026-11-25"
        assert len(q3) == len(early_dates) + len(recent_old_dates)
        assert (q3["close"] == 20.0).all()

        # 4. 核验单股缺失率检测捕获 600004.SH
        inc_syms = {x["symbol"]: x for x in summary["incomplete_symbols"]}
        assert "600004.SH" in inc_syms
        assert inc_syms["600004.SH"]["expected_days"] == 5
        assert inc_syms["600004.SH"]["actual_days"] == 3
        assert inc_syms["600004.SH"]["missing_ratio"] == pytest.approx(0.4)


# =====================================================================
# 场景 5：全市场覆盖率 <92% 触发 BLOCKED + --force 仍阻断退出码 2 + --ignore-data-gate 放行 + --export-only --scan-limit-up
# =====================================================================
class TestDataGateAndDailyScanLimitUp:
    """验证盘后覆盖率门禁阻断、退出码 2、--ignore-data-gate 独立放行与 --export-only --scan-limit-up 闭环。"""

    def test_coverage_gate_blocks_even_with_force_and_cli_exits_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.data.sync import sync_daily_bars_incremental

        cfg = _make_isolated_settings(tmp_path, sync_min_completeness_ratio=0.92, universe_mode="main_board")
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        s_store = AppSQLiteStore(cfg.sqlite_path)

        # 20 只主板股，其中 5 只拉取失败（仅 15/20 = 75% < 92%）
        symbols = [f"600{i:03d}.SH" for i in range(1, 21)]
        fail_set = set(symbols[-5:])
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=70)]
        latest_dt = dts[-1]

        class _PartialFailProvider(MarketDataProvider):
            name = "fuyao_partial"

            def fetch_daily_bars(
                self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq"
            ) -> pd.DataFrame:
                if symbol in fail_set:
                    raise MarketDataError(f"模拟 {symbol} 盘后行情缺失")
                return _make_kline_df(
                    symbol,
                    dts,
                    opens=[20.0] * len(dts),
                    highs=[21.0] * len(dts),
                    lows=[19.2] * len(dts),
                    closes=[20.2] * len(dts),
                )

            def fetch_stock_list(self) -> pd.DataFrame:
                return pd.DataFrame([{"symbol": s, "name": f"主板股{i}"} for i, s in enumerate(symbols)])

            def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
                return list(dts[-15:])

        router = FailoverMarketDataProvider([_PartialFailProvider()], max_workers=2)

        # 1. 样本模式跳过全市场门禁 -> SKIPPED_SAMPLE
        res_sample = sync_daily_bars_incremental(
            symbols=symbols[:6],
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=latest_dt,
            universe_filter_stats={"selection_mode": "sample"},
        )
        assert res_sample["data_gate_status"] == "SKIPPED_SAMPLE"

        # 2. run_daily 全市场同步 + force=True（但未传 ignore_data_gate）-> 依然严格阻断！
        res_blocked = run_daily_pipeline(
            settings=cfg,
            config=DailyRunConfig(
                target_date=latest_dt,
                force=True,
                ignore_data_gate=False,
                universe="all",
                export_only=True,
                offline=False,
            ),
            router=router,
            parquet_store=p_store,
        )
        assert res_blocked["status"] == "blocked_by_data_gate"
        assert res_blocked["data_gate_status"] == "BLOCKED"
        assert res_blocked["latest_coverage_ratio"] == pytest.approx(0.75)
        assert not (cfg.data_store_dir / "pending_ai_pack.json").exists()

        # 3. 验证 CLI main() 在 blocked_by_data_gate 时以退出码 2 结束
        monkeypatch.setattr(run_daily_mod, "get_settings", lambda: cfg)
        monkeypatch.setattr(run_daily_mod, "run_daily_pipeline", lambda **kwargs: res_blocked)
        monkeypatch.setattr(sys, "argv", ["run_daily.py", "--force", "--export-only"])
        with pytest.raises(SystemExit) as exc_info:
            run_daily_mod.main()
        assert exc_info.value.code == 2

        # 4. 仅当显式传入 ignore_data_gate=True 时才放行后续漏斗与导出
        res_allowed = run_daily_pipeline(
            settings=cfg,
            config=DailyRunConfig(
                target_date=latest_dt,
                force=True,
                ignore_data_gate=True,
                universe="all",
                export_only=True,
                export_charts=0,
                offline=False,
            ),
            router=router,
            parquet_store=p_store,
        )
        assert res_allowed["status"] == "exported_pending_pack"
        assert res_allowed["step1_sync"]["data_gate_status"] == "BLOCKED"
        assert (cfg.data_store_dir / "pending_ai_pack.json").exists()

    def test_export_only_with_scan_limit_up_archives_and_persists_signals(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path, fuyao_api_key="sk-p1-mock")
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=80)]
        trade_dt = dts[-1]
        prev_dt = dts[-2]

        # 预置本地主板行情（保证漏斗可跑通）
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        closes = [20.0 + i * 0.05 for i in range(len(dts))]
        closes[-2] = 20.0
        closes[-1] = 22.0  # 当日涨停
        df_stock = _make_kline_df(
            "600487.SH",
            dts,
            opens=[c * 0.99 for c in closes[:-1]] + [21.1],
            highs=[c * 1.03 for c in closes[:-1]] + [22.0],
            lows=[c * 0.97 for c in closes[:-1]] + [21.0],
            closes=closes,
        )
        p_store.upsert_daily_bars(df_stock)

        def fuyao_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/a-share/calendar/trading-days":
                return httpx.Response(200, json={"code": 0, "data": {"item": [prev_dt, trade_dt]}})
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
                return httpx.Response(200, json={"code": 0, "data": {"limit_up_count": 36, "limit_down_count": 2}})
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
            return httpx.Response(200, json={"code": 0, "data": {"item": []}})

        http_client = httpx.Client(base_url="https://fuyao.mock", transport=httpx.MockTransport(fuyao_handler))
        fuyao = FuyaoProvider(api_key="sk-p1-mock", api_base="https://fuyao.mock", min_interval_sec=0.0, http_client=http_client)
        try:
            res = run_daily_pipeline(
                settings=cfg,
                config=DailyRunConfig(
                    target_date=trade_dt,
                    force=True,
                    skip_sync=True,
                    offline=False,
                    export_only=True,
                    export_charts=0,
                    scan_limit_up=True,
                ),
                parquet_store=p_store,
                fuyao_provider=fuyao,
            )
            assert res["status"] == "exported_pending_pack"
            lu_step = res["step2c_limit_up_radar"]
            assert lu_step["status"] == "ok"
            assert lu_step["trade_date"] == trade_dt
            assert lu_step["saved_signals_count"] >= 1
            assert (cfg.data_store_dir / "limit_up_radar_latest.json").exists()
            assert (cfg.data_store_dir / "limit_up_radar" / f"{trade_dt}.json").exists()

            # SQLite 独立表已落库且 ai_recommendations 保持完全隔离
            repo = RecommendationRepository(cfg.sqlite_path)
            assert len(repo.list_limit_up_signals(trade_date=trade_dt)) >= 1
            assert len(repo.list_recommendations()) == 0

            # 离线模式传 scan_limit_up=True 时自动安全跳过
            res_off = run_daily_pipeline(
                settings=cfg,
                config=DailyRunConfig(
                    target_date=trade_dt,
                    force=True,
                    skip_sync=True,
                    offline=True,
                    export_only=True,
                    export_charts=0,
                    scan_limit_up=True,
                ),
                parquet_store=p_store,
            )
            assert res_off["step2c_limit_up_radar"]["status"] == "skipped"
            assert res_off["step2c_limit_up_radar"]["reason"] == "offline"
        finally:
            http_client.close()


# =====================================================================
# 场景 6：打板双表隔离 + M1+ 不误归 M1 + 多模型同归 + T+2/T+3 可卖出窗口溢价 + 核按钮率 + API 端到端
# =====================================================================
class TestLimitUpIsolatedBacktestAndApi:
    """验证打板独立双表隔离、模型分组解析、T+1/2/3 可卖出冲高溢价口径、核按钮率及 FastAPI 端点。"""

    def test_limit_up_backtest_isolation_grouping_sellable_premium_and_api(self, tmp_path: Path) -> None:
        # 先直接校验解析边界：M1+ 绝不误归 M1，多模型同归，非黄金池归 VETOED_CONTROL
        assert parse_limit_up_model_groups(True, ["M1+顶级温和换手放量(封死82.6%/笔均+3.37%)"]) == ["M1+"]
        assert parse_limit_up_model_groups(True, ["M1温和换手强板(封死82.6%/笔均+2.02%)"]) == ["M1"]
        assert parse_limit_up_model_groups(
            True,
            ["M1+顶级温和换手放量", "M2高分歧烂板弱转强池", "M3空间绝对真龙"],
        ) == ["M1+", "M2", "M3"]
        assert parse_limit_up_model_groups(False, ["M1+顶级温和换手放量"]) == ["VETOED_CONTROL"]

        cfg = _make_isolated_settings(tmp_path)
        repo = RecommendationRepository(cfg.sqlite_path)
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)

        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-12", periods=6)]
        t0 = dts[0]

        # 1) 600301.SH（仅 M1+）：
        #    T0 close=20.0
        #    T+1 open=20.0, high=22.0 (+10% 不可当日卖！), close=20.4
        #    T+2 open=20.3, high=20.6 (+3%), close=20.5
        #    T+3 open=20.5, high=21.0 (+5%), close=20.8
        #    验证 T+2 的 max_intraday_premium_pct 仅统计 T+2 最高价 20.6，绝不混入 T+1 不可卖出的 22.0！
        df_m1p = _make_kline_df(
            "600301.SH",
            dts,
            opens=[19.0, 20.0, 20.3, 20.5, 20.8, 21.0],
            highs=[20.0, 22.0, 20.6, 21.0, 21.2, 21.3],
            lows=[18.8, 19.8, 20.0, 20.3, 20.5, 20.8],
            closes=[20.0, 20.4, 20.5, 20.8, 21.0, 21.1],
        )

        # 2) 600302.SH（同时命中 M1 + M2 + M3，验证多模型同归 + T+2 一字跌停顺延至 T+3 开盘卖出）：
        #    T0 close=20.0
        #    T+1 open=20.2, high=20.6, low=19.8, close=20.0
        #    T+2 一字跌停 OHLC=18.0（相对 T+1 close=20.0 跌 -10%）-> T+2 周期顺延至 T+3 开盘 17.5 卖出！
        #    T+3 open=17.5, high=18.2, low=17.2, close=17.8
        df_multi = _make_kline_df(
            "600302.SH",
            dts,
            opens=[19.0, 20.2, 18.0, 17.5, 17.8, 18.0],
            highs=[20.0, 20.6, 18.0, 18.2, 18.1, 18.3],
            lows=[18.8, 19.8, 18.0, 17.2, 17.5, 17.7],
            closes=[20.0, 20.0, 18.0, 17.8, 18.0, 18.1],
        )

        # 3) 600303.SH（is_gold=False 对照烂板，T+1 收盘 18.4 相对 T0=20.0 暴跌 -8% 触发核按钮！）
        df_veto = _make_kline_df(
            "600303.SH",
            dts,
            opens=[19.0, 19.6, 18.0, 17.5, 17.2, 17.0],
            highs=[20.0, 19.7, 18.2, 17.8, 17.5, 17.3],
            lows=[18.8, 18.3, 17.5, 17.0, 16.8, 16.6],
            closes=[20.0, 18.4, 17.6, 17.2, 17.0, 16.9],
        )

        # 4) 600304.SH（M1 黄金股但次日一字涨停 -> untradable_limit_up 跳过）
        df_lu = _make_kline_df(
            "600304.SH",
            dts,
            opens=[10.0, 11.0, 11.5, 11.8, 12.0, 12.1],
            highs=[10.0, 11.0, 12.0, 12.2, 12.3, 12.4],
            lows=[9.5, 11.0, 11.2, 11.5, 11.8, 11.9],
            closes=[10.0, 11.0, 11.8, 12.0, 12.1, 12.2],
        )

        p_store.upsert_daily_bars(pd.concat([df_m1p, df_multi, df_veto, df_lu], ignore_index=True))

        gold_list = [
            {
                "symbol": "600301.SH",
                "name": "M1加龙头",
                "close": 20.0,
                "board_cnt": 2,
                "limit_up_time": "09:45:00",
                "models_hit": ["M1+顶级温和换手放量(封死82.6%/笔均+3.37%)"],
                "fatal_traps": [],
                "score": 90,
            },
            {
                "symbol": "600302.SH",
                "name": "多模型真龙",
                "close": 20.0,
                "board_cnt": 4,
                "limit_up_time": "10:15:00",
                "open_times": 5,
                "models_hit": [
                    "M1温和换手强板(封死82.6%/笔均+2.02%)",
                    "M2高分歧烂板弱转强池(笔均+1.01%, 严禁低开买)",
                    "M3空间绝对真龙(>=4板, 封死84.6%/胜率61.5%)",
                ],
                "fatal_traps": [],
                "score": 88,
            },
            {
                "symbol": "600304.SH",
                "name": "一字买不到",
                "close": 10.0,
                "board_cnt": 2,
                "limit_up_time": "09:35:00",
                "models_hit": ["M1温和换手强板(封死82.6%/笔均+2.02%)"],
                "fatal_traps": [],
                "score": 85,
            },
        ]
        veto_list = [
            {
                "symbol": "600303.SH",
                "name": "尾盘偷袭核按钮",
                "close": 20.0,
                "board_cnt": 1,
                "limit_up_time": "14:48:00",
                "models_hit": [],
                "fatal_traps": ["雷区1:尾盘偷袭(>=14:30, 历史笔均-5.18%)"],
                "score": 50,
            }
        ]

        # 幂等写入两次，验证不重复生成主键行，且与 ai_recommendations 彻底隔离
        n1 = repo.upsert_limit_up_signals(t0, gold_list, veto_list, sh_ret_pct=0.12, regime_level="strong")
        n2 = repo.upsert_limit_up_signals(t0, gold_list, veto_list, sh_ret_pct=0.12, regime_level="strong")
        assert n1 == 4 and n2 == 4
        assert len(repo.list_limit_up_signals()) == 4
        assert len(repo.list_recommendations()) == 0
        assert len(repo.list_evaluations()) == 0

        report = evaluate_limit_up_signals(
            repository=repo,
            parquet_store=p_store,
            settings=cfg,
            horizons=(1, 2, 3),
            save_evals=True,
        )
        assert report["signal_count"] == 4
        assert report["gold_signal_count"] == 3
        assert report["vetoed_control_count"] == 1
        assert "vetoed_samples[:20]" in report["vetoed_control_note"]
        assert len(repo.list_limit_up_evals()) == 12
        assert len(repo.list_evaluations()) == 0  # 再次确认绝未污染主线回测表

        # 验证分组隔离：M1+ 仅有 600301.SH，绝不误入 M1；M1/M2/M3 均包含多模型股 600302.SH
        by_m = report["by_model"]
        assert by_m["M1+"]["T+1"]["evaluated_count"] == 1
        assert by_m["M1"]["T+1"]["total_records"] == 2  # 600302.SH (eval) + 600304.SH (untradable)
        assert by_m["M1"]["T+1"]["evaluated_count"] == 1
        assert by_m["M1"]["T+1"]["untradable_limit_up_count"] == 1
        assert by_m["M2"]["T+1"]["evaluated_count"] == 1
        assert by_m["M3"]["T+1"]["evaluated_count"] == 1
        assert by_m["VETOED_CONTROL"]["T+1"]["evaluated_count"] == 1
        assert by_m["VETOED_CONTROL"]["T+1"]["nuclear_drop_count"] == 1
        assert by_m["VETOED_CONTROL"]["T+1"]["nuclear_drop_rate_pct"] == pytest.approx(100.0)

        # 验证 A 股 T+1 口径与可卖出窗口 max_intraday_premium_pct
        dmap = {(r["symbol"], r["horizon_days"]): r for r in report["details"]}
        r_m1p_t1 = dmap[("600301.SH", 1)]
        r_m1p_t2 = dmap[("600301.SH", 2)]
        r_m1p_t3 = dmap[("600301.SH", 3)]
        # T+1 冲高至 22.0 (~+9.8% 相对含滑点 20.03)
        assert r_m1p_t1["max_intraday_premium_pct"] > 9.0
        # T+2 仅统计 future_bars[1:2]（最高 20.6 -> ~+2.85%），绝不包含 T+1 不可卖出的 22.0！
        assert 2.0 < r_m1p_t2["max_intraday_premium_pct"] < 3.5
        # T+3 统计 future_bars[1:3]（最高 21.0 -> ~+4.84%）
        assert 4.0 < r_m1p_t3["max_intraday_premium_pct"] < 5.5

        # 验证 600302.SH T+2 一字跌停顺延至 T+3 开盘含滑点卖出
        r_multi_t2 = dmap[("600302.SH", 2)]
        assert r_multi_t2["status"] == "evaluated"
        assert r_multi_t2["exit_reason"] == "horizon_limit_down_delayed"
        assert r_multi_t2["exit_date"] == dts[3]
        assert r_multi_t2["exit_price"] == pytest.approx(
            apply_execution_slippage(17.5, "sell", 0.0015, limit_down_price=round(18.0 * 0.90, 2))
        )

        # 验证 600304.SH 一字涨停跳过
        assert dmap[("600304.SH", 1)]["status"] == "untradable_limit_up"

        # 端到端 FastAPI 只读端点校验：GET /api/limit-up/backtest 与 GET /api/backtest/report
        svc = DashboardService(settings=cfg)
        tc = TestClient(create_app(settings=cfg, service=svc))
        r_api = tc.get("/api/limit-up/backtest", params={"start_date": t0, "end_date": t0})
        assert r_api.status_code == 200
        body = r_api.json()
        assert body["signal_count"] == 4
        assert "M1+" in body["by_model"]
        assert "VETOED_CONTROL" in body["by_model"]
        assert "vetoed_samples[:20]" in body["vetoed_control_note"]

        # 同时确认 /api/backtest/report 安全透传 portfolio_curve 与 momentum_ride 第3轨
        r_bt = tc.get("/api/backtest/report")
        assert r_bt.status_code == 200
        bt_body = r_bt.json()
        assert "portfolio_curve" in bt_body["summary"]
        assert bt_body["summary"]["portfolio_curve"]["initial_capital"] == 20000.0
        assert "momentum_ride" in bt_body["summary"]["portfolio_curve"]["tracks"]

    def test_portfolio_curve_includes_momentum_ride_track(self) -> None:
        """验证单槽位复利支持第 3 轨 momentum_ride 且保持旧调用兼容性。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0, primary_exit_mode="momentum_ride")
        recs = [{"id": 10, "as_of_date": "2026-10-01", "symbol": "000100.SZ", "stock_name": "样本股", "ump_status": "pass", "final_rating": "强烈看多", "quant_score": 88.0, "dashboard": {"t1_plan": {"position_ratio": 1.0}}}]
        mr_rows = [{"rec_id": 10, "as_of_date": "2026-10-01", "symbol": "000100.SZ", "status": "evaluated", "entry_date": "2026-10-02", "entry_price": 10.0, "exit_date": "2026-10-06", "exit_price": 12.5, "exit_reason": "mr_trail_stop(-4.5%)"}]
        res = simulate_single_slot_portfolio(recs, [], [], risk_cfg=rcfg, momentum_ride_details=mr_rows)
        assert res["primary_track"] == "momentum_ride"
        mr_trk = res["tracks"]["momentum_ride"]
        assert mr_trk["executed_trades"] == 1
        assert mr_trk["final_equity"] > 24000.0
