"""Step 3 V2_TREND 策略正式上线生产端到端专项测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.ai_agent.prompts import PROMPT_VERSION, build_decision_messages
from src.ai_agent.schemas import DecisionDashboardOutput, NewsBundle
from src.ai_agent.ump import UMPRiskUmpire
from src.backtest.evaluator import simulate_trend_ride_exit
from src.backtest.portfolio_curve import simulate_single_slot_portfolio
from src.config import AppSettings, SmallCapRiskConfig
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.normalizer import normalize_kline_df
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import BaseFilterConfig
from src.mcp_server import FusionQuantMcpAdapter


def _build_trend_bars(
    symbol: str,
    dates: List[str],
    *,
    base: float = 20.0,
    daily_growth: float = 0.0045,
    turnover_pct: float = 5.5,
    last_day_pct: float | None = None,
    last_day_turnover: float | None = None,
    last_5d_surge: float | None = None,
    bear_tail: bool = False,
) -> pd.DataFrame:
    """构造可控趋势斜率、单日涨跌幅、换手率与均线结构的标准 9 列前复权测试日线。"""
    n = len(dates)
    closes = np.empty(n, dtype=np.float64)
    closes[0] = base
    for i in range(1, n):
        wave = 1.0 + daily_growth + (0.008 if i % 4 in (0, 1) else -0.006)
        closes[i] = closes[i - 1] * wave

    # 保证近 20 日内有一次 >= 5% 的有效阳线（位于倒数第 8 天，不干扰末日涨跌与乖离）
    if n >= 15:
        closes[-8] = closes[-9] * 1.062
        for j in range(n - 7, n):
            closes[j] = closes[j - 1] * (1.0 + daily_growth)

    if last_5d_surge is not None and n >= 6:
        # 末 4 日急拉制造高 MA5 乖离率
        for j in range(n - 4, n):
            closes[j] = closes[j - 1] * (1.0 + last_5d_surge)

    if bear_tail and n >= 25:
        # 末 10 日持续下跌，使收盘跌破 MA20
        for j in range(n - 10, n):
            closes[j] = closes[j - 1] * 0.985

    if last_day_pct is not None:
        closes[-1] = closes[-2] * (1.0 + last_day_pct)

    opens = closes * 0.993
    highs = np.maximum(opens, closes) * 1.028
    lows = np.minimum(opens, closes) * 0.972
    if last_day_pct is not None and last_day_pct >= 0.095:
        # 涨停当日高点等于收盘、低点接近开盘
        highs[-1] = closes[-1]
        lows[-1] = opens[-1] * 0.99

    turns = np.full(n, turnover_pct, dtype=np.float64)
    if last_day_turnover is not None:
        turns[-1] = last_day_turnover

    vols = np.full(n, 2.0e7, dtype=np.float64)
    amounts = vols * closes
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amounts,
            "turnover_rate": turns,
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=True)


def _make_dashboard(rating: str = "强烈看多", entry_mode: str = "breakout_follow") -> DecisionDashboardOutput:
    return DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": "V2趋势低换手主升测试，按固定T+3与-5%硬止损执行。",
            "rating": rating,
            "ai_score": 82.0,
            "catalysts": ["趋势低换手蓄势"],
            "risk_alerts": ["严守-5%硬止损与冷静区"],
            "key_levels": {"support_price": 24.0, "resistance_price": 29.0, "stop_loss_price": 23.75},
            "t1_plan": {
                "entry_mode": entry_mode,
                "position_ratio": 1.0,
                "planned_shares": 800,
                "capital_utilization_pct": 0.95,
                "trigger_condition": "次日竞价[-1.5%,+2.0%]冷静区承接介入。",
                "invalid_condition": "高开>3%或核按钮低开放弃。",
                "hard_stop_price": 23.75,
                "trailing_stop_rule": "固定T+3收盘兑现+盘中-5%硬止损。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "单票满仓", "status": "pass", "detail": "2万元满仓"},
                {"item": "V2门控", "status": "pass", "detail": "换手<=14%、乖离<=8%"},
            ],
            "news_digest": "测试无重大利空公告",
        }
    )


class TestV2TrendProductionFunnelAndMcp:
    """验证生产漏斗默认切换至 V2_TREND、严筛四大雷区及 MCP 真调用修复。"""

    def test_v2_trend_cross_section_funnel_rejects_climax_and_high_turnover(self, tmp_path: Path) -> None:
        cfg = AppSettings(_env_file=None, data_store_dir=tmp_path / "ds")
        cfg.ensure_directories()
        assert cfg.strategy_version == "v2_trend"
        assert cfg.primary_exit_mode == "fixed_t3"
        assert cfg.hybrid_use_close_breakeven is True

        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-04-01", periods=100)]
        frames: List[pd.DataFrame] = []

        # 30 只背景弱趋势/横盘活跃股（用于构成 >=30 只真实横截面，使 RPS20/RPS60 门控全开）
        for i in range(1, 31):
            frames.append(
                _build_trend_bars(
                    f"60{1000 + i}.SH",
                    dts,
                    base=16.0 + (i % 8) * 1.2,
                    daily_growth=0.0005 + (i % 5) * 0.0003,
                    turnover_pct=5.2,
                )
            )

        # 5 只健康 V2_TREND 强趋势低换手多头股（高 RPS20/RPS60、换手 5.8%<=14%、末日涨幅 +2.2%、低乖离）
        healthy_syms = ["600801.SH", "600802.SH", "600803.SH", "600804.SH", "600805.SH"]
        for idx, sym in enumerate(healthy_syms):
            frames.append(
                _build_trend_bars(
                    sym,
                    dts,
                    base=20.0 + idx * 2.0,
                    daily_growth=0.0065 + idx * 0.0004,
                    turnover_pct=5.8,
                    last_day_pct=0.022,
                )
            )

        # 4 只典型 V1 高潮/陷阱样本，必须在 V2_TREND 下被 Stage 1 全部精准拦截：
        # 1) 当日涨停高潮股（+10.0% > +6.5%）
        frames.append(
            _build_trend_bars(
                "600901.SH",
                dts,
                base=24.0,
                daily_growth=0.007,
                turnover_pct=7.0,
                last_day_pct=0.10,
            )
        )
        # 2) 天量换手派发股（当日换手 18.5% > 14%）
        frames.append(
            _build_trend_bars(
                "600902.SH",
                dts,
                base=24.0,
                daily_growth=0.007,
                turnover_pct=7.0,
                last_day_pct=0.025,
                last_day_turnover=18.5,
            )
        )
        # 3) 短期连拉高乖离股（MA5 乖离 > 8%，但末日涨幅在 +5% 范围内）
        frames.append(
            _build_trend_bars(
                "600903.SH",
                dts,
                base=24.0,
                daily_growth=0.006,
                turnover_pct=6.0,
                last_5d_surge=0.055,
                last_day_pct=0.058,
            )
        )
        # 4) 跌破 MA20 非多头排列股
        frames.append(
            _build_trend_bars(
                "600904.SH",
                dts,
                base=24.0,
                daily_growth=0.007,
                turnover_pct=6.0,
                bear_tail=True,
                last_day_pct=0.01,
            )
        )

        pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
        pstore.upsert_daily_bars(pd.concat(frames, ignore_index=True))

        report = run_screening_funnel(
            settings=cfg,
            parquet_store=pstore,
            config=FunnelConfig(final_top_n=10, export_charts_top_n=0, offline=True),
        )
        assert report["strategy_version"] == "v2_trend"
        stats = report["funnel_stats"]
        assert stats["stage1_v2_trend_rejected"] >= 4

        out_syms = {c["symbol"] for c in report["candidates"]}
        assert "600901.SH" not in out_syms  # 涨停高潮剔除
        assert "600902.SH" not in out_syms  # 天量换手>14%剔除
        assert "600903.SH" not in out_syms  # 高乖离>8%剔除
        assert "600904.SH" not in out_syms  # 非多头排列剔除
        assert len(out_syms & set(healthy_syms)) >= 3

        for c in report["candidates"]:
            assert c["v2_trend_qualified"] is True
            assert c["rps_60"] is not None
            assert c["bull_ma_aligned"] is True
            assert float(c["latest_turnover"]) <= 0.14
            assert float(c["bias_ma5_pct"]) <= 8.0
            assert -4.0 <= float(c["pct_chg_1d"]) <= 6.5

        # 同步验证 MCP run_funnel_screening 修复（此前因 FunnelConfig 参数错配会抛 TypeError）
        adapter = FusionQuantMcpAdapter(settings=cfg)
        mcp_res = adapter.run_funnel_screening(top_n=5, offline=True, export_charts=0)
        assert mcp_res["strategy_version"] == "v2_trend"
        assert isinstance(mcp_res["stats"], dict) and mcp_res["stats"]["stage1_v2_trend_rejected"] >= 4
        assert len(mcp_res["candidates"]) >= 3
        assert mcp_res["candidates"][0]["v2_trend_qualified"] is True
        assert mcp_res["candidates"][0]["rps_60"] is not None

        # 同步验证 MCP analyze_stock_quant 透出 V2 门控校验结论
        chk_ok = adapter.analyze_stock_quant("600805.SH", refresh=False, include_mine=False)
        assert chk_ok["strategy_version"] == "v2_trend"
        assert chk_ok["v2_trend_qualified"] is True
        assert chk_ok["v2_reject_reasons"] == []

        chk_bad = adapter.analyze_stock_quant("600902.SH", refresh=False, include_mine=False)
        assert chk_bad["v2_trend_qualified"] is False
        assert any("14%" in r for r in chk_bad["v2_reject_reasons"])


class TestHybridV2CloseBreakevenAndTop1Veto:
    """验证收盘版 Hybrid V2 抗毛刺语义与组合层 Top 1 违规不顺延铁律。"""

    def test_hybrid_v2_ignores_intraday_spike_and_triggers_on_close(self) -> None:
        prior_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=20)]
        prior_bars = [{"dt": d, "open": 10.0, "high": 10.3, "low": 9.8, "close": 10.0} for d in prior_dts]
        fut_dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-10-01", periods=5)]

        # 盘中冲高 +16% 但收盘仅 +11%：V2 不提前晋级阶段二，仅激活阶段一收盘保本(>=+8%)；次日收盘跌回 +0.3% <= +0.5% 按收盘保本离场
        fut_bars = [
            {"dt": fut_dts[0], "open": 10.0, "high": 11.6, "low": 9.95, "close": 11.10},
            {"dt": fut_dts[1], "open": 10.9, "high": 11.0, "low": 9.85, "close": 10.03},
            {"dt": fut_dts[2], "open": 9.9, "high": 10.1, "low": 9.3, "close": 9.4},
        ]
        res = simulate_trend_ride_exit(
            prior_bars,
            fut_bars,
            t0_close=10.0,
            risk_cfg=SmallCapRiskConfig(slippage_pct=0.0),
        )
        assert res["status"] == "evaluated"
        assert res["phase2_activated"] is False
        assert res["exit_reason"] == "hybrid_v2_p1_close_breakeven(+0.5%)"
        assert res["exit_price"] == pytest.approx(10.03, abs=0.001)

    def test_single_slot_top1_veto_blocks_whole_day_without_fallback(self) -> None:
        # 2026-10-08 当日 Top 1（quant_score=92）被 UMP veto，次高分（quant_score=85）虽为 pass，开启铁律后整日必须空仓！
        recs = [
            {
                "id": 1,
                "as_of_date": "2026-10-08",
                "symbol": "600901.SH",
                "stock_name": "高潮被否龙头",
                "final_rating": "回避",
                "ump_status": "veto",
                "quant_score": 92.0,
                "ai_score": 88.0,
            },
            {
                "id": 2,
                "as_of_date": "2026-10-08",
                "symbol": "600802.SH",
                "stock_name": "当日跟风二号",
                "final_rating": "强烈看多",
                "ump_status": "pass",
                "quant_score": 85.0,
                "ai_score": 84.0,
            },
            {
                "id": 3,
                "as_of_date": "2026-10-12",
                "symbol": "600803.SH",
                "stock_name": "健康真Top1",
                "final_rating": "强烈看多",
                "ump_status": "pass",
                "quant_score": 89.0,
                "ai_score": 86.0,
            },
        ]
        fixed_records = [
            {
                "rec_id": 2,
                "horizon_days": 3,
                "status": "evaluated",
                "entry_date": "2026-10-09",
                "exit_date": "2026-10-14",
                "entry_price": 20.0,
                "exit_price": 21.0,
                "exit_reason": "horizon_close",
                "stock_return_pct": 4.8,
            },
            {
                "rec_id": 3,
                "horizon_days": 3,
                "status": "evaluated",
                "entry_date": "2026-10-13",
                "exit_date": "2026-10-16",
                "entry_price": 25.0,
                "exit_price": 26.5,
                "exit_reason": "horizon_close",
                "stock_return_pct": 5.8,
            },
        ]
        trend_records = [
            {
                "rec_id": 2,
                "status": "evaluated",
                "entry_date": "2026-10-09",
                "exit_date": "2026-10-14",
                "entry_price": 20.0,
                "exit_price": 21.0,
                "exit_reason": "hybrid_p1_time_stop_3d",
                "stock_return_pct": 4.8,
            },
            {
                "rec_id": 3,
                "status": "evaluated",
                "entry_date": "2026-10-13",
                "exit_date": "2026-10-16",
                "entry_price": 25.0,
                "exit_price": 26.5,
                "exit_reason": "hybrid_p1_time_stop_3d",
                "stock_return_pct": 5.8,
            },
        ]
        curve = simulate_single_slot_portfolio(
            recs,
            trend_ride_details=trend_records,
            horizon_details=fixed_records,
            risk_cfg=SmallCapRiskConfig(slippage_pct=0.0),
            enforce_top1_veto_blocks_day=True,
        )
        assert curve["primary_track"] == "fixed_short"
        assert curve["skipped_top1_vetoed_days"] == 1
        short_trk = curve["tracks"]["fixed_short"]
        assert short_trk["executed_trades"] == 1
        assert short_trk["trades"][0]["symbol"] == "600803.SH"  # 严禁顺延买 600802.SH！


class TestV2UmpAndPromptV3:
    """验证 UMP V2 天量换手/乖离护栏与 v2_trend_t3_v3.0 Prompt 契约。"""

    def test_ump_downgrades_v2_turnover_and_bias_and_prompt_v3_contract(self) -> None:
        ump = UMPRiskUmpire()
        dash = _make_dashboard("强烈看多", "breakout_follow")

        # 换手 16% > 14% 触发 TRAP_V2_EXCESSIVE_TURNOVER
        cand_turn = {
            "symbol": "600801.SH",
            "latest_close": 25.0,
            "pct_chg_1d": 3.5,
            "close_strength": 0.85,
            "latest_turnover": 0.16,
            "avg_turnover_5d": 0.11,
            "bias_ma5_pct": 4.2,
            "mine_clearance": {"status": "ok", "score": 90.0, "has_high_risk": False, "severe_hits": []},
        }
        v_turn = ump.evaluate(cand_turn, dash)
        assert v_turn.status == "downgrade"
        assert any(h.rule_code == "TRAP_V2_EXCESSIVE_TURNOVER" for h in v_turn.hits)

        # Prompt v3.1 版本及核心规则注入校验
        assert PROMPT_VERSION == "v2_trend_staged_v3.1"
        cand_prompt = {
            **cand_turn,
            "name": "低换手趋势样本",
            "rps_20": 91.5,
            "rps_60": 84.2,
            "dd_from_20h_pct": -1.8,
            "bull_ma_aligned": True,
            "latest_turnover": 0.068,
            "atr_ratio_5_20": 0.68,
            "atr5_pct_rank_60d": 14.5,
            "is_atr_contraction": True,
            "is_shrink_pullback": True,
        }
        msgs, ver, p_hash = build_decision_messages(
            cand_prompt,
            NewsBundle(symbol="600801.SH", as_of_date="2026-12-02", status="empty", items=[]),
            as_of_date="2026-12-02",
        )
        assert ver == "v2_trend_staged_v3.1"
        assert len(p_hash) == 64
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[1]["content"]
        assert "固定 T+3" in sys_txt
        assert "收盘版 Hybrid V2" in sys_txt
        assert "Top 1 违规不顺延" in sys_txt or "不顺延" in sys_txt
        assert "RPS60" in usr_txt
        assert "ATR5/ATR20=0.68x" in usr_txt
        assert "缩量回踩蓄势(LPS)=是" in usr_txt
