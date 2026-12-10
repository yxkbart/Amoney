"""Phase 2 czsc==1.0.2 缠论结构引擎、离线 HTML 复盘图与 3 级漏斗集成测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from czsc import Freq

from src.czsc_engine.adapter import (
    analyze_multi_period,
    analyze_single_period,
    df_to_raw_bars,
)
from src.czsc_engine.chart import (
    CHART_TEMPLATE_MARKER,
    export_czsc_chart_html,
    is_chart_html_current,
)
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.normalizer import normalize_kline_df
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import BaseFilterConfig


def _make_wave_kline_df(symbol: str, n: int = 180, freq: str = "B", base: float = 20.0) -> pd.DataFrame:
    """构造含清晰波段起伏与主板高弹性特征的测试 K 线（能稳定生成分型、笔、中枢并通过激进硬筛）。"""
    dts = pd.bdate_range(start="2025-06-01", periods=n) if freq == "B" else pd.date_range("2026-09-01 10:30:00", periods=n, freq="60min")
    x = np.arange(n, dtype=np.float64)
    wave = np.sin(x * 0.28) * 1.8 + np.sin(x * 0.11) * 1.2 + x * 0.16
    closes = np.maximum(5.0, base + wave)
    if n >= 10:
        closes[-4] = closes[-5] * 1.072
    opens = closes - np.cos(x * 0.28) * 0.25
    highs = np.maximum(opens, closes) * 1.032
    lows = np.minimum(opens, closes) * 0.968
    vols = 1.2e7 + np.abs(np.cos(x * 0.28)) * 4e6
    amounts = vols * closes
    tr = np.full(n, 6.2)

    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amounts,
            "turnover_rate": tr,
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=True)


class TestCzscAdapter:
    """测试 czsc==1.0.2 强校验适配、单周期分型/笔/中枢提取与多周期共振。"""

    def test_raw_bars_conversion_and_single_period_structure(self) -> None:
        df = _make_wave_kline_df("600519.SH", n=180)
        bars = df_to_raw_bars(df, freq=Freq.D)
        assert len(bars) == 180
        assert bars[0].dt.tzinfo is None

        rep = analyze_single_period(df, freq=Freq.D)
        assert rep.ok is True
        assert rep.fx_count > 5
        assert rep.bi_count >= 5
        assert rep.zs_count >= 1
        assert rep.latest_bi_direction in ("up", "down")
        assert 0.0 <= rep.score <= 100.0

    def test_multi_period_60m_and_offline_weekly_fallback(self) -> None:
        df_d = _make_wave_kline_df("000001.SZ", n=180, freq="B")
        df_60m = _make_wave_kline_df("000001.SZ", n=120, freq="60min")

        # 1. 带 60m K 线时使用日线 + 60m 共振
        res_60m = analyze_multi_period(df_d, bars_60m_df=df_60m)
        assert res_60m.secondary_freq == "60m"
        assert res_60m.secondary is not None and res_60m.secondary.ok is True
        assert 0.0 <= res_60m.czsc_score <= 100.0

        # 2. 不传 60m 时自动平滑降级为日线 + 周线共振
        res_w = analyze_multi_period(df_d, bars_60m_df=None, use_weekly_fallback=True)
        assert res_w.secondary_freq == "W"
        assert res_w.secondary is not None and res_w.secondary.ok is True


class TestOfflineChartAndFunnel:
    """测试纯离线 HTML 复盘图导出与 3 级漏斗端到端输出 Top 20 JSON。"""

    def test_export_offline_chart_html(self, tmp_path: Path) -> None:
        df = _make_wave_kline_df("600519.SH", n=160)
        czsc_res = analyze_multi_period(df)
        out_path = export_czsc_chart_html(
            symbol="600519.SH",
            daily_df=df,
            czsc_result=czsc_res,
            out_dir=tmp_path / "charts",
            stock_name="贵州茅台",
        )
        assert out_path.exists()
        html = out_path.read_text(encoding="utf-8")
        # 确认零外网 CDN 强依赖（已内联本地 LightweightCharts 且内置 Canvas 兜底）
        assert "unpkg.com" not in html
        assert "cdn.jsdelivr.net" not in html
        assert "LightweightCharts" in html
        assert "renderFallbackCanvas" in html
        assert "600519.SH" in html
        assert "zhongshu" in html
        # 确认新版模板标记生效，且成交量通过 v4 priceScale().applyOptions 严格分区（不再传失效的 series.scaleMargins）
        assert CHART_TEMPLATE_MARKER in html
        assert is_chart_html_current(out_path) is True
        assert "volSeries.priceScale().applyOptions(" in html
        assert "candleSeries.priceScale().applyOptions(" in html
        assert "MAIN_SCALE_MARGINS" in html
        assert "VOL_SCALE_MARGINS" in html
        # 确认 v3 清晰标注特性完整落地（中枢矩形 Primitive、关键价位线、延伸笔、G/D 分型开关、日线去 00:00:00）
        assert "ZhongshuBoxesPrimitive" in html
        assert "createPriceLine" in html
        assert "pending_bi_points" in html
        assert "btn-toggle-fx" in html
        assert "timeVisible: false" in html
        assert "止损硬线" in html
        # 验证传入 AI 决策时优先采用 AI+T+1 确认锚点价位
        ai_out = export_czsc_chart_html(
            symbol="600519.SH",
            daily_df=df,
            czsc_result=czsc_res,
            out_dir=tmp_path / "charts_ai",
            stock_name="贵州茅台",
            ai_decision={
                "final_rating": "强烈看多",
                "ump_status": "pass",
                "dashboard": {
                    "key_levels": {"support_price": 21.5, "resistance_price": 26.8, "stop_loss_price": 20.4},
                    "t1_plan": {
                        "hard_stop_price": 20.4,
                        "trigger_condition": "平开至+2%放量突破介入",
                        "trailing_stop_rule": "混合两段式锁利",
                        "invalid_condition": "低开超-2%放弃",
                    },
                },
            },
        )
        ai_html = ai_out.read_text(encoding="utf-8")
        assert "价位锚点: AI+T+1确认" in ai_html
        assert "止损硬线(AI硬止损)" in ai_html
        assert "AI支撑" in ai_html
        assert "AI压力" in ai_html
        # 验证旧模板 HTML 会被正确识别为过期
        legacy_path = tmp_path / "charts" / "legacy.html"
        legacy_path.write_text("<!DOCTYPE html><html><body>old</body></html>", encoding="utf-8")
        assert is_chart_html_current(legacy_path) is False

    def test_end_to_end_funnel_in_isolated_temp_store(self, tmp_path: Path) -> None:
        store = ParquetDuckDBStore(tmp_path / "parquet" / "daily_bars")
        frames = [
            _make_wave_kline_df(f"60{i:04d}.SH", n=160, base=15.0 + i * 0.5)
            for i in range(1, 26)
        ]
        store.upsert_daily_bars(pd.concat(frames, ignore_index=True))

        out_json = tmp_path / "top20.json"
        report = run_screening_funnel(
            parquet_store=store,
            config=FunnelConfig(
                stage2_top_n=25,
                final_top_n=20,
                export_charts_top_n=2,
                offline=True,
                base_filter=BaseFilterConfig(min_listing_bars=60, min_median_amount_20d=1e7),
            ),
            charts_dir=tmp_path / "charts",
            output_json_path=out_json,
        )

        assert report["funnel_stats"]["universe_total"] == 25
        assert report["funnel_stats"]["top_n"] == 20
        assert len(report["candidates"]) == 20
        assert len(report["exported_charts"]) == 2
        assert out_json.exists()

        # 验证输出 JSON 可正常反序列化且单调降序排列
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        scores = [c["final_score"] for c in loaded["candidates"]]
        assert scores == sorted(scores, reverse=True)
        for ch in loaded["exported_charts"]:
            assert Path(ch["chart_path"]).exists()
