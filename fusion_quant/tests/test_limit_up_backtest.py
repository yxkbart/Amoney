"""独立打板回测引擎单元测试（覆盖涨停识别、E1扫板撮合、X1炸板/断板退出与零未来顺延铁律）。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from fastapi.testclient import TestClient

from src.backtest.limit_up_backtest import (
    LimitUpEntrySpec,
    LimitUpExitSpec,
    LimitUpStrategySpec,
    build_daily_limit_up_panel,
    filter_and_rank_day_candidates,
    run_monte_carlo_bootstrap,
    run_single_limit_up_window_backtest,
    simulate_limit_up_trade,
)
from src.backtest.limit_up_evaluator import evaluate_limit_up_signals
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, SmallCapRiskConfig
from src.data.normalizer import normalize_kline_df
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app
from src.web.service import DashboardService


def _bar(dt: str, o: float, h: float, l: float, c: float, v: float = 1e6) -> Dict[str, Any]:
    return {"dt": dt, "open": o, "high": h, "low": l, "close": c, "volume": v, "amount": c * v}


class TestLimitUpPanelAndFilter:
    """验证主板涨停识别、连板计数与四大雷区过滤。"""

    def test_detects_mainboard_consecutive_boards_and_excludes_st(self) -> None:
        """正确识别上市>=20日后的首板/二连板，过滤 ST 与创业板/科创板。"""
        dts = pd.date_range("2026-01-01", periods=25, freq="B")
        rows: List[Dict[str, Any]] = []
        # 正常主板股 600001.SH：第 23、24 日二连板
        px = 10.0
        for i, dt in enumerate(dts):
            prev = px
            if i == 22:
                px = round(prev * 1.10, 2)
                rows.append({"symbol": "600001.SH", "dt": dt, "open": prev * 1.02, "high": px, "low": prev * 1.01, "close": px, "volume": 2e6, "amount": px * 2e6, "turnover_rate": 5.0})
            elif i == 23:
                px = round(prev * 1.10, 2)
                rows.append({"symbol": "600001.SH", "dt": dt, "open": prev * 1.03, "high": px, "low": prev * 1.02, "close": px, "volume": 3e6, "amount": px * 3e6, "turnover_rate": 6.0})
            else:
                rows.append({"symbol": "600001.SH", "dt": dt, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1e6, "amount": px * 1e6, "turnover_rate": 3.0})

        # ST 股 600002.SH 与创业板 300001.SZ 必须被剔除
        for sym in ("600002.SH", "300001.SZ"):
            for i, dt in enumerate(dts):
                c = 10.0 if i < 22 else 11.0
                rows.append({"symbol": sym, "dt": dt, "open": 10.0, "high": c, "low": 10.0, "close": c, "volume": 1e6, "amount": c * 1e6, "turnover_rate": 3.0})

        lu_df, _ = build_daily_limit_up_panel(
            pd.DataFrame(rows),
            float_shares_map={},
            stock_names={"600001.SH": "浦发测试", "600002.SH": "*ST测试", "300001.SZ": "创业测试"},
        )
        assert set(lu_df["symbol"].unique()) == {"600001.SH"}
        assert lu_df["board_cnt"].tolist() == [1, 2]
        # 验证 V2 零前视新增列：vr_5 / ma20 / below_ma20 / ret_20d_prev
        assert {"vr_5", "ma20", "below_ma20", "ret_20d_prev"}.issubset(set(lu_df.columns))
        assert float(lu_df["vr_5"].iloc[0]) == 2.0
        assert bool(lu_df["below_ma20"].iloc[0]) is False

    def test_v2_turnover_cap_and_m5_filter_modes(self) -> None:
        """验证 V2 回测过滤：max_turnover_pct=18% 换手天花板拦截、m5_only 与 gold_v2 过滤及排序。"""
        cands = [
            {
                "symbol": "600010.SH", "close": 12.0, "amp_pct": 8.0, "vr_1": 3.0, "vr_5": 3.2,
                "turn_yi": 4.0, "turnover_pct": 11.0, "board_cnt": 1, "is_one_word": False,
                "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 55.0,
                "below_ma20": True, "ret_20d_prev": -6.0, "offline_score": 68, "v2_tech_score": 94,
            },
            {
                "symbol": "600011.SH", "close": 15.0, "amp_pct": 4.5, "vr_1": 2.0, "vr_5": 2.2,
                "turn_yi": 6.0, "turnover_pct": 20.5, "board_cnt": 1, "is_one_word": False,
                "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 60.0,
                "below_ma20": False, "ret_20d_prev": 15.0, "offline_score": 82, "v2_tech_score": 72,
            },
        ]
        # m5_only 仅命中 600010.SH（低位+vr5>=2.5+换手<=15%）
        sp_m5 = LimitUpStrategySpec(spec_id="M5", label="m5", filter_mode="m5_only", max_turnover_pct=15.0, rank_rule="v2_tech_score")
        r_m5 = filter_and_rank_day_candidates(cands, sh_ret_pct=0.0, spec=sp_m5)
        assert [x["symbol"] for x in r_m5] == ["600010.SH"]
        assert r_m5[0]["matched_models"] == ["M5"]

        # gold_v2 + max_turnover_pct=18.0 拦截换手 20.5% 的 600011.SH，仅保留 600010.SH
        sp_v2 = LimitUpStrategySpec(spec_id="V2", label="v2", filter_mode="gold_v2", max_turnover_pct=18.0, rank_rule="v2_tech_score")
        r_v2 = filter_and_rank_day_candidates(cands, sh_ret_pct=0.0, spec=sp_v2)
        assert [x["symbol"] for x in r_v2] == ["600010.SH"]

    def test_trap_filters_reject_one_word_climax_and_top_divergence(self) -> None:
        """大盘上证 > +0.5%、振幅 < 2% 一字、>= 30亿中军与缠论顶背驰必须一票拦截。"""
        cands = [
            {"symbol": "600001.SH", "close": 20.0, "amp_pct": 1.0, "vr_1": 1.5, "turn_yi": 5.0, "turnover_pct": 5.0, "board_cnt": 1, "is_one_word": True, "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 50.0, "offline_score": 70},
            {"symbol": "600002.SH", "close": 20.0, "amp_pct": 5.0, "vr_1": 2.0, "turn_yi": 35.0, "turnover_pct": 5.0, "board_cnt": 1, "is_one_word": False, "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 50.0, "offline_score": 70},
            {"symbol": "600003.SH", "close": 20.0, "amp_pct": 5.0, "vr_1": 2.0, "turn_yi": 5.0, "turnover_pct": 5.0, "board_cnt": 1, "is_one_word": False, "is_yang_close": True, "czsc_top_div": True, "cyq_profit_pct": 50.0, "offline_score": 70},
            {"symbol": "600004.SH", "close": 20.0, "amp_pct": 5.0, "vr_1": 2.0, "turn_yi": 5.0, "turnover_pct": 5.0, "board_cnt": 1, "is_one_word": False, "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 50.0, "offline_score": 70},
        ]
        sp = LimitUpStrategySpec(spec_id="TEST", label="test", filter_mode="m1_only")
        # 正常大盘日仅放行 600004.SH
        res_ok = filter_and_rank_day_candidates(cands, sh_ret_pct=-0.2, spec=sp)
        assert [x["symbol"] for x in res_ok] == ["600004.SH"]
        # 上证高潮日 (+0.8% > +0.5%) 全部一票否决
        res_climax = filter_and_rank_day_candidates(cands, sh_ret_pct=0.8, spec=sp)
        assert res_climax == []


class TestLimitUpExecutionAndExits:
    """验证 E1 确认扫板、炸板次日砍仓与连板持有首断板兑现逻辑。"""

    def test_confirm_limit_up_skips_when_not_touching_board(self) -> None:
        """T+1 竞价合格但盘中最高仅 +8% 未触及涨停，必须取消挂单返回 skipped_no_limit_touch。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0015)
        ecfg = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
        xcfg = LimitUpExitSpec(exit_mode="break_board")
        future = [
            _bar("2026-04-15", 10.20, 10.80, 10.10, 10.50),  # 最高10.80 < 涨停11.00
            _bar("2026-04-16", 10.50, 10.60, 10.00, 10.10),
        ]
        res = simulate_limit_up_trade(
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
            entry_cfg=ecfg,
            exit_cfg=xcfg,
            open_gap_range_pct=(1.0, 6.0),
        )
        assert res["status"] == "skipped_no_limit_touch"

    def test_zhaban_exits_at_t2_open_and_handles_limit_down_delay(self) -> None:
        """T+1 扫板买入但尾盘炸板，T+2 一字跌停则顺延至 T+3 开盘止损。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        ecfg = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
        xcfg = LimitUpExitSpec(exit_mode="break_board")
        future = [
            _bar("2026-04-15", 10.30, 11.00, 10.20, 10.40),  # 扫板11.00买入但炸板收10.40
            _bar("2026-04-16", 9.36, 9.36, 9.36, 9.36),     # T+2 一字跌停卖不出
            _bar("2026-04-17", 9.00, 9.50, 8.90, 9.20),     # T+3 开盘9.00砍仓
        ]
        res = simulate_limit_up_trade(
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
            entry_cfg=ecfg,
            exit_cfg=xcfg,
            open_gap_range_pct=(1.0, 6.0),
        )
        assert res["status"] == "evaluated"
        assert res["entry_price"] == 11.0
        assert res["t1_sealed"] is False
        assert res["exit_date"] == "2026-04-17"
        assert res["exit_price"] == 9.0
        assert res["exit_reason"] == "t1_zhaban_ld_delayed"
        assert res["net_pnl"] < 0.0

    def test_sealed_board_rides_continuation_and_exits_on_first_break(self) -> None:
        """T+1 封死涨停、T+2 续封一字连板、T+3 首断板按收盘兑现，不被 T+2 提前洗出。"""
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        ecfg = LimitUpEntrySpec(entry_mode="confirm_limit_up", allow_open_limit_buy=False)
        xcfg = LimitUpExitSpec(exit_mode="break_board", break_board_price_mode="close")
        future = [
            _bar("2026-04-15", 10.20, 11.00, 10.15, 11.00),  # T+1 扫板11.00封死
            _bar("2026-04-16", 12.10, 12.10, 12.10, 12.10),  # T+2 续涨停封死，继续持有
            _bar("2026-04-17", 12.50, 13.00, 12.00, 12.20),  # T+3 首断板，收盘12.20卖出
        ]
        res = simulate_limit_up_trade(
            future_bars=future,
            t0_close=10.0,
            next_market_date="2026-04-15",
            risk_cfg=rcfg,
            entry_cfg=ecfg,
            exit_cfg=xcfg,
            open_gap_range_pct=(1.0, 6.0),
        )
        assert res["status"] == "evaluated"
        assert res["t1_sealed"] is True
        assert res["exit_date"] == "2026-04-17"
        assert res["exit_price"] == 12.20
        assert res["exit_reason"] == "first_break_board_close"
        assert res["stock_return_pct"] > 9.0


class TestSingleSlotZeroPeekingFallback:
    """验证单槽位互斥交收与盘中未摸板严禁事后顺延铁律。"""

    def test_no_peeking_fallback_when_top1_fails_intraday_vs_auction_skip(self) -> None:
        """
        Top 1 竞价合格但盘中未摸板（盘前无法预知），即使开启 allow_fallback_on_skip 也严禁回溯顺延买 Top 2；
        若 Top 1 集合竞价直接一字涨停（09:25 确定买不进），开启顺延才可买 Top 2。
        """
        rcfg = SmallCapRiskConfig(account_capital=20000.0, slippage_pct=0.0)
        w_dates = ["2026-04-14", "2026-04-15", "2026-04-16"]
        reg_map = {d: {"available": True, "color": "green", "above_ma20_count": 5} for d in w_dates}
        ew_map = {d: {"ew_ret": 0.0, "breadth_above_ma20": 0.6} for d in w_dates}
        bench = pd.DataFrame([{"symbol": "000300.SH", "dt": pd.Timestamp(d), "open": 4000.0, "high": 4000.0, "low": 4000.0, "close": 4000.0, "volume": 1e6, "amount": 1e9} for d in w_dates])

        cand1 = {"symbol": "600001.SH", "name": "龙一", "close": 10.0, "amp_pct": 5.0, "vr_1": 2.0, "turn_yi": 5.0, "turnover_pct": 5.0, "board_cnt": 2, "is_one_word": False, "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 50.0, "offline_score": 90}
        cand2 = {"symbol": "600002.SH", "name": "龙二", "close": 10.0, "amp_pct": 5.0, "vr_1": 2.0, "turn_yi": 5.0, "turnover_pct": 5.0, "board_cnt": 1, "is_one_word": False, "is_yang_close": True, "czsc_top_div": False, "cyq_profit_pct": 50.0, "offline_score": 70}
        snaps = {"2026-04-14": {"sh_ret_pct": 0.0, "candidates": [cand1, cand2]}}

        # 场景 A：龙一竞价 +3% 合格，但盘中最高仅 10.7 未摸板；龙二封死。绝不允许偷看盘中去顺延龙二！
        bar_idx_a = {
            "600001.SH": (w_dates, [_bar("2026-04-14", 9.5, 10.0, 9.5, 10.0), _bar("2026-04-15", 10.3, 10.7, 10.1, 10.2), _bar("2026-04-16", 10.2, 10.2, 10.0, 10.0)]),
            "600002.SH": (w_dates, [_bar("2026-04-14", 9.5, 10.0, 9.5, 10.0), _bar("2026-04-15", 10.3, 11.0, 10.2, 11.0), _bar("2026-04-16", 11.2, 11.5, 11.0, 11.1)]),
        }
        sp_fb = LimitUpStrategySpec(spec_id="FB", label="fb", filter_mode="m1_only", market_gate_mode="red_only", allow_fallback_on_skip=True)
        res_a = run_single_limit_up_window_backtest(snaps, reg_map, ew_map, w_dates, bar_idx_a, bench, rcfg, sp_fb)
        assert res_a["executed_trades"] == 0
        assert res_a["skip_breakdown"]["skipped_no_limit_touch"] == 1

        # 场景 B：龙一在 09:25 一字涨停买不进，开启顺延后可合法买入龙二；关闭顺延则空仓
        bar_idx_b = {
            "600001.SH": (w_dates, [_bar("2026-04-14", 9.5, 10.0, 9.5, 10.0), _bar("2026-04-15", 11.0, 11.0, 11.0, 11.0), _bar("2026-04-16", 12.1, 12.1, 12.1, 12.1)]),
            "600002.SH": bar_idx_a["600002.SH"],
        }
        res_b_fb = run_single_limit_up_window_backtest(snaps, reg_map, ew_map, w_dates, bar_idx_b, bench, rcfg, sp_fb)
        assert res_b_fb["executed_trades"] == 1
        assert res_b_fb["trades"][0]["symbol"] == "600002.SH"
        assert res_b_fb["fallback_triggered_days"] == 1

        sp_strict = LimitUpStrategySpec(spec_id="ST", label="st", filter_mode="m1_only", market_gate_mode="red_only", allow_fallback_on_skip=False)
        res_b_strict = run_single_limit_up_window_backtest(snaps, reg_map, ew_map, w_dates, bar_idx_b, bench, rcfg, sp_strict)
        assert res_b_strict["executed_trades"] == 0

        mc = run_monte_carlo_bootstrap(res_b_fb["trades"], n_iter=100, seed=7)
        assert mc["n_trades"] == 1


class TestLimitUpEvaluatorConfirmAndDashboardUpgrade:
    """验证看板自证升级：E1+X1真实扫板轨道、use_calm_gap接口开关、离线WF基准透出及ESM前端渲染。"""

    def test_limit_up_evaluator_confirm_track_and_api_calm_gap(self, tmp_path: Path) -> None:
        pf = tmp_path / "portfolio.md"
        tl = tmp_path / "trade_log.md"
        pf.write_text("# test\n", encoding="utf-8")
        tl.write_text("# test\n", encoding="utf-8")
        cfg = AppSettings(
            _env_file=None,
            data_store_dir=tmp_path / "data_store",
            portfolio_md_path=pf,
            trade_log_md_path=tl,
            llm_api_key="",
        )
        cfg.ensure_directories()

        # 预置轻量化离线 Walk-Forward 结果文件验证只读基准汇总
        wf_dir = cfg.data_store_dir / "walk_forward_reports"
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "limit_up_backtest_results.json").write_text(
            json.dumps(
                {
                    "meta": {
                        "eval_range": ["2026-03-05", "2026-12-04"],
                        "eval_dates_count": 186,
                        "total_limit_up_samples": 11762,
                        "account_capital": 19938.2,
                    },
                    "ablation_results": {
                        "LU_M1_GREEN": {
                            "label": "M1绿灯",
                            "full": {"total_return_pct": 9.79, "daily_mtm_mdd_pct": 16.68, "win_rate_pct": 66.67, "profit_factor": 4.23, "executed_trades": 3, "seal_rate_pct": 66.67},
                            "is_independent": {"total_return_pct": 9.78},
                            "oos_independent": {"total_return_pct": 0.01},
                            "cross_section_full": {"total_signals": 99, "evaluated_trades": 8, "avg_return_pct": 0.864},
                            "monte_carlo": {"positive_prob_pct": 73.8},
                        }
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        repo = RecommendationRepository(cfg.sqlite_path)
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-11-02", periods=6)]
        t0 = dts[0]

        def _mk_df(sym: str, opens: List[float], highs: List[float], lows: List[float], closes: List[float]) -> pd.DataFrame:
            return normalize_kline_df(
                pd.DataFrame({"symbol": sym, "dt": dts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": [1e6] * 6, "amount": [c * 1e6 for c in closes]}),
                symbol=sym,
                include_turnover_rate=False,
            )

        # 600401.SH (M1+): T0=10 -> T+1 竞价+3%(10.3) 扫板11.0封死 -> T+2 首断板收盘11.5止盈
        df1 = _mk_df("600401.SH", [9.5, 10.3, 11.4, 11.5, 11.6, 11.7], [10.0, 11.0, 11.8, 11.7, 11.8, 11.9], [9.4, 10.2, 11.1, 11.2, 11.3, 11.4], [10.0, 11.0, 11.5, 11.6, 11.7, 11.8])
        # 600402.SH (M1): T0=10 -> T+1 低开-3%(9.7) 再反拉上板11.0炸板收10.4 -> T+2 开盘9.8砍仓
        # 卡专属竞价区[+1%, +6%]时跳过，放行全竞价(use_calm_gap=False)时成交
        df2 = _mk_df("600402.SH", [9.5, 9.7, 9.8, 9.5, 9.4, 9.3], [10.0, 11.0, 10.0, 9.7, 9.6, 9.5], [9.4, 9.6, 9.4, 9.3, 9.2, 9.1], [10.0, 10.4, 9.6, 9.5, 9.4, 9.3])
        # 600403.SH (VETOED_CONTROL): T0=10 -> T+1 扫板炸板 -> T+2 砍仓
        df3 = _mk_df("600403.SH", [9.5, 10.2, 9.2, 9.0, 8.9, 8.8], [10.0, 11.0, 9.5, 9.2, 9.1, 9.0], [9.4, 9.5, 9.0, 8.8, 8.7, 8.6], [10.0, 9.6, 9.1, 8.9, 8.8, 8.7])
        p_store.upsert_daily_bars(pd.concat([df1, df2, df3], ignore_index=True))

        repo.upsert_limit_up_signals(
            t0,
            [
                {"symbol": "600401.SH", "name": "扫板连赢", "close": 10.0, "board_cnt": 1, "limit_up_time": "09:45:00", "models_hit": ["M1+顶级温和换手放量"], "fatal_traps": [], "score": 90},
                {"symbol": "600402.SH", "name": "低开反拉", "close": 10.0, "board_cnt": 1, "limit_up_time": "10:15:00", "models_hit": ["M1温和换手强板"], "fatal_traps": [], "score": 82},
            ],
            [
                {"symbol": "600403.SH", "name": "雷区炸板", "close": 10.0, "board_cnt": 1, "limit_up_time": "14:40:00", "models_hit": [], "fatal_traps": ["雷区1:尾盘偷袭"], "score": 45},
            ],
            sh_ret_pct=0.0,
            regime_level="strong",
        )

        svc = DashboardService(settings=cfg)
        tc = TestClient(create_app(settings=cfg, service=svc))

        # 1. 卡专属竞价区 (use_calm_gap=true)
        resp_calm = tc.get("/api/limit-up/backtest", params={"use_calm_gap": "true"})
        assert resp_calm.status_code == 200
        b_calm = resp_calm.json()
        assert b_calm["use_calm_gap"] is True
        assert b_calm["by_model_confirm"]["M1+"]["evaluated_count"] == 1
        assert b_calm["by_model_confirm"]["M1+"]["seal_rate_pct"] == 100.0
        assert b_calm["by_model_confirm"]["M1"]["evaluated_count"] == 0
        assert b_calm["by_model_confirm"]["M1"]["skipped_open_gap_count"] == 1
        assert b_calm["by_model_confirm"]["VETOED_CONTROL"]["zhaban_count"] == 1
        assert b_calm["walk_forward_benchmark"]["available"] is True
        assert b_calm["walk_forward_benchmark"]["eval_dates_count"] == 186

        # 2. 放开专属竞价区 (use_calm_gap=false)：600402.SH 进入统计
        resp_all = tc.get("/api/limit-up/backtest", params={"use_calm_gap": "false"})
        assert resp_all.status_code == 200
        b_all = resp_all.json()
        assert b_all["use_calm_gap"] is False
        assert b_all["by_model_confirm"]["M1"]["evaluated_count"] == 1
        assert b_all["by_model_confirm"]["M1"]["zhaban_count"] == 1

    def test_limitup_js_confirm_and_wf_benchmark_contract(self) -> None:
        """使用 Node.js 检验升级后的 limitup.js 在 CONFIRM 轨、T+2 轨与 186 日 WF 基准面板的 DOM 渲染契约。"""
        node_bin = shutil.which("node")
        assert node_bin is not None
        js_dir = Path(__file__).resolve().parents[1] / "src" / "web" / "static" / "js"
        lu_url = (js_dir / "limitup.js").resolve().as_uri()
        core_url = (js_dir / "core.js").resolve().as_uri()

        probe = f"""
        const domMap = new Map();
        const mkEl = (id) => ({{ id, innerHTML: "", textContent: "", style: {{}} }});
        [
          "lu-bt-meta", "lu-bt-control-note", "lu-bt-calm-gap-label",
          "lu-bt-wf-wrap", "lu-bt-wf-title", "lu-bt-wf-banner"
        ].forEach((k) => domMap.set(k, mkEl(k)));
        const thead = mkEl("thead");
        const tbody = mkEl("tbody");
        const wfTbody = mkEl("wf-tbody");
        globalThis.document = {{
          getElementById: (id) => domMap.get(id) || null,
          querySelector: (sel) => {{
            if (sel === "#lu-bt-model-table thead") return thead;
            if (sel === "#lu-bt-model-table tbody") return tbody;
            if (sel === "#lu-bt-wf-table tbody") return wfTbody;
            return null;
          }},
          querySelectorAll: () => [],
        }};

        import {{ renderLimitUpBacktest }} from "{lu_url}";
        import {{ state }} from "{core_url}";

        const payload = {{
          signal_count: 10,
          gold_signal_count: 6,
          vetoed_control_count: 4,
          slippage_pct: 0.0015,
          use_calm_gap: true,
          vetoed_control_note: "对照组说明",
          by_model_confirm: {{
            "M1+": {{
              total_records: 4, evaluated_count: 2, pending_count: 0, untradable_count: 1,
              skipped_open_gap_count: 1, skipped_no_limit_touch_count: 0,
              seal_rate_pct: 100.0, zhaban_rate_pct: 0.0, win_rate_pct: 100.0,
              avg_return_pct: 6.5, median_return_pct: 6.5, payoff_ratio: 999.0, profit_factor: 999.0,
              avg_hold_days: 3.0, nuclear_drop_rate_pct: 0.0, nuclear_drop_count: 0, max_loss_pct: 4.0,
            }},
            VETOED_CONTROL: {{
              total_records: 4, evaluated_count: 2, pending_count: 0, untradable_count: 0,
              skipped_open_gap_count: 0, skipped_no_limit_touch_count: 2,
              seal_rate_pct: 0.0, zhaban_rate_pct: 100.0, win_rate_pct: 0.0,
              avg_return_pct: -7.5, median_return_pct: -7.5, payoff_ratio: 0.0, profit_factor: 0.0,
              avg_hold_days: 2.0, nuclear_drop_rate_pct: 50.0, nuclear_drop_count: 1, max_loss_pct: -9.0,
            }},
          }},
          by_model: {{
            "M1+": {{ "T+2": {{ total_records: 4, evaluated_count: 3, win_rate_pct: 66.7, avg_return_pct: 3.2, median_return_pct: 2.8, avg_open_gap_pct: 2.5, avg_max_intraday_premium_pct: 5.5, nuclear_drop_rate_pct: 0.0, nuclear_drop_count: 0, max_loss_pct: -1.5 }} }}
          }},
          details: [
            {{ status: "evaluated", horizon_days: 2, model_groups: ["M1+"], stock_return_pct: 5.0 }},
            {{ status: "evaluated", horizon_days: 2, model_groups: ["M1+"], stock_return_pct: -2.5 }},
          ],
          walk_forward_benchmark: {{
            available: true,
            eval_range: ["2026-03-05", "2026-12-04"],
            eval_dates_count: 186,
            total_limit_up_samples: 11762,
            account_capital: 19938.2,
            rows: [
              {{ spec_id: "LU_M1_GREEN", label: "M1仅绿灯", is_ret_pct: 9.78, oos_ret_pct: 0.01, full_ret_pct: 9.79, daily_mtm_mdd_pct: 16.68, win_rate_pct: 66.67, profit_factor: 4.23, executed_trades: 3, mc_positive_prob_pct: 73.8, cs_avg_return_pct: 0.864, cs_evaluated: 8, cs_signals: 99 }}
            ],
            v2_trend_ref: {{ spec_id: "V2_TREND", label: "生产主力", is_ret_pct: 54.21, oos_ret_pct: 45.21, full_ret_pct: 124.99, daily_mtm_mdd_pct: 14.45, win_rate_pct: 54.84, profit_factor: 2.69, executed_trades: 31 }}
          }}
        }};

        // 1. 默认 CONFIRM 轨验证
        state.limitUpBacktestHorizon = "CONFIRM";
        renderLimitUpBacktest(payload);
        if (!thead.innerHTML.includes("扫板封死 / 炸板率")) process.exit(41);
        if (!tbody.innerHTML.includes("竞价跳1") || !tbody.innerHTML.includes("∞")) process.exit(42);
        if (domMap.get("lu-bt-wf-wrap").style.display !== "block") process.exit(43);
        if (!wfTbody.innerHTML.includes("LU_M1_GREEN") || !wfTbody.innerHTML.includes("V2_TREND")) process.exit(44);

        // 2. 切换 T+2 传统轨验证表头切换与 calm_gap 隐藏
        state.limitUpBacktestHorizon = "T+2";
        renderLimitUpBacktest(payload);
        if (!thead.innerHTML.includes("可卖窗口均冲高")) process.exit(45);
        if (domMap.get("lu-bt-calm-gap-label").style.display !== "none") process.exit(46);
        console.log("LIMITUP_UI_UPGRADE_OK");
        """
        res = subprocess.run([node_bin, "--input-type=module", "-e", probe], capture_output=True, text=True, encoding="utf-8", check=False)
        assert res.returncode == 0 and "LIMITUP_UI_UPGRADE_OK" in res.stdout, res.stderr

