"""Phase 2 融合单元测试：离线复盘图 AI 自定义标注、AI 确认价位覆盖、XSS/脚本转义与 FastAPI 端点。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import AppSettings
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.chart import (
    compute_ai_decision_fingerprint,
    export_czsc_chart_html,
    read_chart_ai_fingerprint,
)
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造完全离线隔离的配置。"""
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
    )
    cfg.ensure_directories()
    return cfg


def _make_wave_bars(symbol: str = "600487.SH", n: int = 50) -> pd.DataFrame:
    """生成带波动的 9 列日 K 线，确保产生完整分型与缠论笔。"""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=n)]
    rows = []
    for i, dt_s in enumerate(dates):
        c = round(30.0 + i * 0.12 + np.sin(i * 0.55) * 1.4, 2)
        o = round(c * 0.992, 2)
        h = round(max(o, c) * 1.022, 2)
        l = round(min(o, c) * 0.978, 2)
        rows.append(
            {
                "symbol": symbol,
                "dt": pd.Timestamp(dt_s),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 3_000_000.0,
                "amount": c * 3_000_000.0,
                "turnover_rate": 4.5,
            }
        )
    return pd.DataFrame(rows)


def _extract_payload(html: str) -> dict[str, Any]:
    """从离线 HTML 中提取内嵌 PAYLOAD JSON。"""
    m = re.search(r"const PAYLOAD = (\{.*?\});\s*\n", html, flags=re.S)
    assert m is not None, "未在 HTML 中找到内嵌 PAYLOAD"
    raw = m.group(1).replace("<\\/", "</")
    return json.loads(raw)


class TestOfflineChartAiAnnotations:
    """测试 custom_markers、ai_overrides、指纹变化、安全转义与 Web 标注端点。"""

    def test_custom_markers_overrides_and_script_xss_escaping(self, tmp_path: Path) -> None:
        df = _make_wave_bars("600487.SH", n=50)
        czsc_res = analyze_multi_period(df, use_weekly_fallback=True)
        target_dt = pd.Timestamp(df["dt"].iloc[-3]).strftime("%Y-%m-%d")
        target_dt_sell = pd.Timestamp(df["dt"].iloc[-1]).strftime("%Y-%m-%d")

        # 刻意注入恶意 </script> 与 <img onerror=...> 验证安全转义，绝不提前截断脚本块
        evil_summary = "勿追高</script><img src=x onerror=alert(1)>回踩买点"
        custom_markers: List[dict[str, Any]] = [
            {
                "date": target_dt,
                "label": "AI确认三买",
                "kind": "buy",
                "price": 34.80,
                "reason": "缩量回踩 ZG 不破</script>",
            },
            {
                "date": target_dt_sell,
                "label": "AI提示分批减仓",
                "kind": "sell",
                "reason": "乖离扩大",
            },
        ]
        ai_overrides = {
            "stop_loss": 33.10,
            "support": 34.60,
            "resistance": 39.80,
            "buy_price": 34.80,
            "reduce_price": 39.20,
            "advice_summary": evil_summary,
            "buy_plan": "回踩 34.80 附近缩量承接分批低吸",
            "reduce_plan": "39.20 上方冲高减仓锁利",
            "stop_loss_rule": "有效跌破 33.10 无条件止损",
        }

        html_path = export_czsc_chart_html(
            symbol="600487.SH",
            daily_df=df,
            czsc_result=czsc_res,
            out_dir=tmp_path / "charts",
            stock_name="亨通光电",
            custom_markers=custom_markers,
            ai_overrides=ai_overrides,
        )
        html = html_path.read_text(encoding="utf-8")

        # 1. 原始恶意 </script> 不得出现在内嵌 PAYLOAD 中（必须已转义为 <\/script>）
        assert "勿追高</script>" not in html
        assert "勿追高<\\/script>" in html
        assert "const escHtml" in html

        # 2. 解析 PAYLOAD 验证 AI 确认标注、价位线与建议卡片完整写入
        payload = _extract_payload(html)
        marker_texts = [m["text"] for m in payload["bs_markers"]]
        assert "AI确认三买" in marker_texts
        assert "AI提示分批减仓" in marker_texts
        assert payload["chan_advice"]["source"] == "confirmed"
        assert payload["chan_advice"]["source_label"] == "AI 分析确认 + 缠论结构"
        assert payload["chan_advice"]["buy_price"] == 34.8
        assert payload["chan_advice"]["reduce_price"] == 39.2
        assert payload["chan_advice"]["stop_loss_price"] == 33.1
        assert payload["chan_advice"]["action_bias"] == evil_summary
        assert any("AI确认" in pl["title"] for pl in payload["price_lines"])

        # 3. 指纹包含 custom_markers 与 ai_overrides，修改标注必然改变指纹
        fp1 = read_chart_ai_fingerprint(html_path)
        fp2 = compute_ai_decision_fingerprint(
            None,
            custom_markers=[{**custom_markers[0], "label": "AI二次修订"}],
            ai_overrides=ai_overrides,
        )
        assert fp1 is not None and fp1 != "none"
        assert fp1 != fp2

    def test_web_chart_annotate_endpoint_end_to_end(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        df = _make_wave_bars("600487.SH", n=48)
        ParquetDuckDBStore(cfg.daily_bars_dir).upsert_daily_bars(df)
        mark_dt = pd.Timestamp(df["dt"].iloc[-2]).strftime("%Y-%m-%d")

        app = create_app(settings=cfg)
        tc = TestClient(app)

        resp = tc.post(
            "/api/stocks/600487.SH/chart/annotate",
            json={
                "name": "亨通光电",
                "stop_loss": 33.20,
                "support": 34.50,
                "resistance": 40.00,
                "buy_price": 34.80,
                "reduce_price": 39.50,
                "advice_summary": "回踩二买低吸",
                "buy_plan": "34.80 企稳低吸",
                "reduce_plan": "39.50 冲高兑现",
                "stop_loss_rule": "破 33.20 止损",
                "custom_markers": [
                    {"date": mark_dt, "label": "AI确认低吸", "kind": "buy", "price": 34.80, "reason": "二买结构确认"}
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["symbol"] == "600487.SH"
        assert body["custom_markers_count"] == 1
        assert body["chan_advice"]["source"] == "confirmed"
        assert body["levels"]["buy_price"] == 34.8
        assert Path(body["chart_path"]).exists()
        assert body["ai_fingerprint"] != "none"
