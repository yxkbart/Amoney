"""100% 离线可用的 Lightweight Charts 交互式缠论复盘 HTML 图表生成器（v3 清晰标注版）。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.data.normalizer import to_czsc_kline_df

from .adapter import (
    MultiPeriodCzscResult,
    build_chan_trade_advice,
    compute_key_price_levels,
)

_LOCAL_LWC_JS_PATH = Path(__file__).resolve().parent / "assets" / "lightweight-charts.standalone.production.js"
CHART_TEMPLATE_VERSION = "v3"
CHART_TEMPLATE_MARKER = f"<!-- fusion_chart_template:{CHART_TEMPLATE_VERSION} -->"
_AI_FINGERPRINT_RE = re.compile(r"<!--\s*fusion_ai_fingerprint:([0-9a-f]+|none)\s*-->")


def _safe_json_for_script(obj: Any) -> str:
    """安全序列化内嵌于 <script> 的 JSON，防止 </script> 或行分隔符提前截断脚本导致 XSS/语法破坏。"""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def compute_ai_decision_fingerprint(
    ai_decision: Dict[str, Any] | None,
    *,
    custom_markers: List[Dict[str, Any]] | None = None,
    ai_overrides: Dict[str, Any] | None = None,
) -> str:
    """
    对影响离线复盘图价位锚点、徽章与自定义标注的 AI 决策核心字段计算确定性短指纹（SHA-256 前 16 位）。
    无 AI 决策且无自定义覆盖时固定返回 'none'；二次导入或改价/改标注时指纹立即变化，驱动看板精准重建旧图。
    """
    has_decision = isinstance(ai_decision, dict) and bool(ai_decision)
    has_markers = bool(custom_markers)
    has_overrides = isinstance(ai_overrides, dict) and any(v is not None for v in ai_overrides.values())
    if not has_decision and not has_markers and not has_overrides:
        return "none"
    ad = ai_decision if isinstance(ai_decision, dict) else {}
    dash = ad.get("dashboard") if isinstance(ad.get("dashboard"), dict) else {}
    material = {
        "id": ad.get("id"),
        "as_of_date": ad.get("as_of_date"),
        "is_mock": bool(ad.get("is_mock", False)),
        "final_rating": ad.get("final_rating"),
        "ump_status": ad.get("ump_status"),
        "ref_close_price": ad.get("ref_close_price"),
        "key_levels": dash.get("key_levels") or ad.get("key_levels"),
        "t1_plan": dash.get("t1_plan") or ad.get("t1_plan"),
        "core_conclusion": dash.get("core_conclusion") or ad.get("core_conclusion"),
        "custom_markers": custom_markers or [],
        "ai_overrides": {k: v for k, v in (ai_overrides or {}).items() if v is not None},
    }
    raw = json.dumps(material, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def read_chart_ai_fingerprint(path: str | Path) -> str | None:
    """从已落盘离线 HTML 复盘图头部提取嵌入的 AI 决策指纹；旧版无标记图返回 None。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            head = f.read(512)
        m = _AI_FINGERPRINT_RE.search(head)
        return m.group(1) if m else None
    except OSError:
        return None


def is_chart_html_current(path: str | Path) -> bool:
    """检查已落盘的离线 HTML 复盘图是否由当前最新版图表模板生成。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return False
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            head = f.read(512)
        return CHART_TEMPLATE_MARKER in head
    except OSError:
        return False


def _load_embedded_lwc_js() -> str:
    """加载本地打包的 lightweight-charts 生产版 JS，实现纯离线零外网依赖渲染。"""
    if _LOCAL_LWC_JS_PATH.exists():
        return _LOCAL_LWC_JS_PATH.read_text(encoding="utf-8")
    return ""


def _calc_ma_line(dates: List[str], closes: List[float], period: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if len(closes) < period:
        return out
    rolling = pd.Series(closes).rolling(period).mean()
    for dt_s, val in zip(dates, rolling.tolist()):
        if pd.notna(val):
            out.append({"time": dt_s, "value": round(float(val), 3)})
    return out


HTML_TEMPLATE = """<!DOCTYPE html>
__TEMPLATE_MARKER__
__AI_FINGERPRINT_MARKER__
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__TITLE__</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { height: 100%; }
    body {
      background: #0b1120;
      color: #e2e8f0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      padding: 14px;
    }
    /* 嵌入看板 iframe 时自动隐藏重复抬头与底部建议卡并撑满容器，零滚动条 */
    body.embedded {
      padding: 0;
      background: #131722;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    body.embedded .header,
    body.embedded #advice-panel { display: none; }
    body.embedded .chart-shell {
      flex: 1 1 auto;
      height: auto;
      min-height: 0;
      border: none;
      border-radius: 0;
    }
    body.embedded .footer {
      margin-top: 0;
      padding: 5px 12px;
      background: #0f172a;
      border-top: 1px solid #1f2937;
      flex-shrink: 0;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
      padding: 12px 16px;
      background: #111827;
      border-radius: 10px;
      border: 1px solid #1f2937;
    }
    .title { font-size: 18px; font-weight: 700; color: #f8fafc; }
    .meta { font-size: 13px; color: #94a3b8; margin-top: 4px; }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; }
    .badge {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      background: #0f172a;
      border: 1px solid #334155;
      color: #cbd5e1;
    }
    .badge.accent { border-color: #0284c7; color: #38bdf8; }
    .badge.good { border-color: #15803d; color: #4ade80; }
    .badge.bad { border-color: #b91c1c; color: #fca5a5; }
    .chart-shell {
      position: relative;
      width: 100%;
      height: clamp(560px, calc(100vh - 220px), 740px);
      background: #131722;
      border-radius: 10px;
      border: 1px solid #1f2937;
      overflow: hidden;
    }
    #chart-wrap { width: 100%; height: 100%; }
    .legend-overlay {
      position: absolute;
      top: 8px;
      left: 10px;
      right: 120px;
      max-width: calc(100% - 140px);
      z-index: 10;
      pointer-events: none;
      background: rgba(15, 23, 42, 0.80);
      border: 1px solid rgba(51, 65, 85, 0.72);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12px;
      line-height: 1.5;
      color: #cbd5e1;
      backdrop-filter: blur(4px);
    }
    .legend-row { display: flex; flex-wrap: wrap; gap: 6px 12px; }
    .chart-tools {
      position: absolute;
      top: 8px;
      right: 76px;
      z-index: 12;
      display: flex;
      gap: 6px;
    }
    .tool-btn {
      background: rgba(15, 23, 42, 0.86);
      color: #94a3b8;
      border: 1px solid rgba(71, 85, 105, 0.85);
      border-radius: 6px;
      padding: 4px 9px;
      font-size: 11px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .tool-btn:hover { color: #f8fafc; border-color: #38bdf8; }
    .tool-btn.active {
      background: rgba(56, 189, 248, 0.18);
      border-color: #38bdf8;
      color: #7dd3fc;
      font-weight: 600;
    }
    .c-ma5 { color: #f8fafc; }
    .c-ma10 { color: #facc15; }
    .c-ma20 { color: #c084fc; }
    .c-ma60 { color: #38bdf8; }
    .c-vol { color: #94a3b8; }
    .c-up { color: #f87171; font-weight: 600; }
    .c-dn { color: #4ade80; font-weight: 600; }
    .c-bi { color: #fb923c; }
    .c-pbi { color: #fde047; }
    .c-zs { color: #60a5fa; }
    .c-fzs { color: #22d3ee; }
    .c-sl { color: #f87171; font-weight: 600; }
    .c-sup { color: #4ade80; font-weight: 600; }
    .c-res { color: #fbbf24; font-weight: 600; }
    .c-buy { color: #38bdf8; font-weight: 600; }
    .c-red { color: #e879f9; font-weight: 600; }
    .advice-card {
      margin-top: 12px;
      padding: 13px 15px;
      background: #111827;
      border-radius: 10px;
      border: 1px solid #1f2937;
    }
    .advice-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px solid #1f2937;
    }
    .advice-title {
      font-size: 14px;
      font-weight: 700;
      color: #f8fafc;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .advice-tag {
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid #334155;
      background: #0f172a;
      color: #93c5fd;
    }
    .advice-tag.confirmed {
      border-color: #0284c7;
      background: rgba(2, 132, 199, 0.22);
      color: #38bdf8;
    }
    .advice-tag.bias {
      border-color: #f59e0b;
      background: rgba(245, 158, 11, 0.14);
      color: #fcd34d;
    }
    .advice-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
    }
    .advice-col {
      background: #0f172a;
      border: 1px solid #1f2937;
      border-radius: 8px;
      padding: 10px 12px;
    }
    .advice-col h4 {
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 6px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .advice-col p {
      font-size: 12px;
      line-height: 1.6;
      color: #cbd5e1;
    }
    .advice-price {
      font-family: Consolas, Monaco, monospace;
      font-size: 13px;
      font-weight: 700;
    }
    .bs-list {
      margin-top: 10px;
      padding-top: 9px;
      border-top: 1px dashed #334155;
      display: flex;
      flex-wrap: wrap;
      gap: 6px 10px;
      font-size: 11px;
      color: #94a3b8;
    }
    .bs-item {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 3px 8px;
    }
    .bs-item.buy { border-color: rgba(52, 211, 153, 0.45); color: #a7f3d0; }
    .bs-item.sell { border-color: rgba(251, 113, 133, 0.45); color: #fecdd3; }
    .footer {
      margin-top: 10px;
      font-size: 11px;
      color: #64748b;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      justify-content: space-between;
    }
  </style>
</head>
<body>
  <script>
    // 检测是否被 Dashboard 的 iframe 嵌入，提前加上样式类避免布局闪烁
    if (window.self !== window.top) {
      document.body.classList.add('embedded');
    }
  </script>
  <div class="header">
    <div>
      <div class="title">__TITLE__</div>
      <div class="meta">__SUBTITLE__</div>
    </div>
    <div class="badges" id="signals"></div>
  </div>
  <div class="chart-shell">
    <div class="legend-overlay" id="legend-box"></div>
    <div class="chart-tools">
      <button type="button" class="tool-btn" id="btn-toggle-fx" title="叠加/隐藏顶底分型(G/D)箭头，默认仅保留一/二/三类买卖点">显示 G/D 分型</button>
    </div>
    <div id="chart-wrap"></div>
  </div>
  <div id="advice-panel"></div>
  <div class="footer">
    <span>均线：<span class="c-ma5">MA5</span>/<span class="c-ma10">MA10</span>/<span class="c-ma20">MA20</span>/<span class="c-ma60">MA60</span> ｜ <span class="c-bi">橙虚线:确认笔</span> ｜ <span class="c-pbi">黄点线:延伸笔</span> ｜ <span class="c-zs">蓝框:确认中枢</span> ｜ <span class="c-fzs">青虚框:中枢雏形</span> ｜ <span class="c-sup">▲一/二/三买</span> / <span class="c-sl">▼一/二/三卖</span></span>
    <span id="render-mode">纯离线内联引擎 · czsc==1.0.2</span>
  </div>
  <script>__EMBEDDED_LWC_JS__</script>
  <script>
    const PAYLOAD = __PAYLOAD_JSON__;
    const sigWrap = document.getElementById('signals');
    (PAYLOAD.badges || []).forEach(b => {
      const span = document.createElement('span');
      span.className = 'badge ' + (b.kind || '');
      span.textContent = b.text;
      sigWrap.appendChild(span);
    });

    const container = document.getElementById('chart-wrap');
    const legendBox = document.getElementById('legend-box');

    function fmtVolume(v) {
      if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
      const num = Number(v);
      if (num >= 1e8) return (num / 1e8).toFixed(2) + '亿';
      if (num >= 1e4) return (num / 1e4).toFixed(1) + '万';
      return String(Math.round(num));
    }

    function renderFallbackCanvas() {
      document.getElementById('render-mode').textContent = '原生离线 Canvas 兜底渲染 · czsc==1.0.2';
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(container.clientWidth || 1000, 800);
      canvas.height = Math.max(container.clientHeight || 560, 460);
      canvas.style.width = '100%';
      canvas.style.height = '100%';
      container.appendChild(canvas);
      const ctx = canvas.getContext('2d');
      const candles = PAYLOAD.candles || [];
      const volumes = PAYLOAD.volumes || [];
      if (!candles.length) return;
      const padL = 56, padR = 24, padT = 62, padB = 26;
      const w = canvas.width - padL - padR;
      const totalH = canvas.height - padT - padB;
      const priceH = totalH * 0.70;
      const gapH = totalH * 0.08;
      const volTop = padT + priceH + gapH;
      const volH = totalH - priceH - gapH;

      let minP = Infinity, maxP = -Infinity;
      candles.forEach(c => { minP = Math.min(minP, c.low); maxP = Math.max(maxP, c.high); });
      const span = Math.max(maxP - minP, 1e-6);
      const xOf = i => padL + (i + 0.5) * (w / candles.length);
      const yOf = p => padT + priceH - ((p - minP) / span) * priceH;
      const dateIdx = {};
      candles.forEach((c, i) => { dateIdx[c.time] = i; });

      // 绘制中枢矩形
      (PAYLOAD.zhongshu_boxes || PAYLOAD.zhongshu || []).forEach(z => {
        const i1 = dateIdx[z.start_date] ?? 0;
        const i2 = dateIdx[z.end_date] ?? (candles.length - 1);
        const x1 = xOf(i1), x2 = xOf(i2);
        const y1 = yOf(z.zg), y2 = yOf(z.zd);
        ctx.fillStyle = 'rgba(59, 130, 246, 0.16)';
        ctx.fillRect(x1, y1, Math.max(4, x2 - x1), Math.max(2, y2 - y1));
        ctx.strokeStyle = 'rgba(96, 165, 250, 0.9)';
        ctx.strokeRect(x1, y1, Math.max(4, x2 - x1), Math.max(2, y2 - y1));
      });

      // 绘制 K 线
      const bw = Math.max(2, (w / candles.length) * 0.65);
      candles.forEach((c, i) => {
        const x = xOf(i);
        const up = c.close >= c.open;
        ctx.strokeStyle = up ? '#ef4444' : '#22c55e';
        ctx.fillStyle = up ? '#ef4444' : '#22c55e';
        ctx.beginPath();
        ctx.moveTo(x, yOf(c.high));
        ctx.lineTo(x, yOf(c.low));
        ctx.stroke();
        const top = yOf(Math.max(c.open, c.close));
        const bot = yOf(Math.min(c.open, c.close));
        ctx.fillRect(x - bw / 2, top, bw, Math.max(1.5, bot - top));
      });

      // 绘制底部独立成交量柱
      let maxV = 0;
      volumes.forEach(v => { maxV = Math.max(maxV, Number(v.value || 0)); });
      if (maxV > 0) {
        volumes.forEach((v, i) => {
          const idx = dateIdx[v.time] ?? i;
          const x = xOf(idx);
          const barH = Math.max(1, (Number(v.value || 0) / maxV) * volH);
          ctx.fillStyle = v.color || 'rgba(148, 163, 184, 0.55)';
          ctx.fillRect(x - bw / 2, volTop + volH - barH, bw, barH);
        });
      }

      // 绘制缠论笔
      if ((PAYLOAD.bi_points || []).length >= 2) {
        ctx.strokeStyle = '#fb923c';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        let started = false;
        PAYLOAD.bi_points.forEach(pt => {
          const idx = dateIdx[pt.time];
          if (idx === undefined) return;
          if (!started) { ctx.moveTo(xOf(idx), yOf(pt.value)); started = true; }
          else { ctx.lineTo(xOf(idx), yOf(pt.value)); }
        });
        ctx.stroke();
        ctx.setLineDash([]);
      }
      const last = candles[candles.length - 1];
      const lastVol = volumes.length ? volumes[volumes.length - 1].value : null;
      legendBox.innerHTML = `<div class="legend-row"><span>${last.time}</span><span>开:${last.open} 高:${last.high} 低:${last.low} 收:${last.close}</span><span class="c-vol">量:${fmtVolume(lastVol)}</span></div>`;
    }

    if (typeof LightweightCharts === 'undefined') {
      renderFallbackCanvas();
    } else {
      // 主图 K 线占据上方 13%~73%（顶部避让三行 HUD 图例，底部预留 27% 空间）
      // 成交量独占最底部 82%~100%（中间 73%~82% 形成 9% 纯净缓冲带，避免下挂买点箭头与量柱重叠）
      const MAIN_SCALE_MARGINS = { top: 0.13, bottom: 0.27 };
      const VOL_SCALE_MARGINS = { top: 0.82, bottom: 0.0 };

      const chart = LightweightCharts.createChart(container, {
        width: Math.max(container.clientWidth, 320),
        height: Math.max(container.clientHeight, 320),
        layout: { background: { color: '#131722' }, textColor: '#cbd5e1' },
        grid: {
          vertLines: { color: 'rgba(51, 65, 85, 0.24)' },
          horzLines: { color: 'rgba(51, 65, 85, 0.24)' },
        },
        crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
        rightPriceScale: {
          borderColor: '#334155',
          scaleMargins: MAIN_SCALE_MARGINS,
        },
        timeScale: {
          borderColor: '#334155',
          timeVisible: false,
          secondsVisible: false,
          rightOffset: 7,
        },
      });

      const candleSeries = chart.addCandlestickSeries({
        upColor: '#ef4444',
        downColor: '#22c55e',
        borderVisible: false,
        wickUpColor: '#ef4444',
        wickDownColor: '#22c55e',
      });
      candleSeries.priceScale().applyOptions({
        scaleMargins: MAIN_SCALE_MARGINS,
      });
      candleSeries.setData(PAYLOAD.candles || []);

      // 买卖点与顶底分型标注切换逻辑：默认仅展示高价值的一/二/三类买卖点，右上角可随时叠加 G/D 分型
      const bsMarkers = PAYLOAD.bs_markers || [];
      const fxMarkers = PAYLOAD.fx_markers || [];
      let showFxMarkers = false;

      function applySeriesMarkers() {
        if (!showFxMarkers) {
          candleSeries.setMarkers(bsMarkers);
          return;
        }
        // 合并买卖点与分型（同一时间同一位置优先保留信息量更高的买卖点标注）
        const merged = new Map();
        fxMarkers.forEach(m => merged.set(m.time + '|' + m.position, m));
        bsMarkers.forEach(m => merged.set(m.time + '|' + m.position, m));
        const list = Array.from(merged.values()).sort((a, b) => {
          if (a.time !== b.time) return a.time < b.time ? -1 : 1;
          return a.position === 'belowBar' ? -1 : 1;
        });
        candleSeries.setMarkers(list);
      }
      applySeriesMarkers();

      const btnFx = document.getElementById('btn-toggle-fx');
      if (btnFx) {
        if (!fxMarkers.length) {
          btnFx.style.display = 'none';
        } else {
          btnFx.addEventListener('click', () => {
            showFxMarkers = !showFxMarkers;
            btnFx.classList.toggle('active', showFxMarkers);
            btnFx.textContent = showFxMarkers ? '隐藏 G/D 分型' : '显示 G/D 分型';
            applySeriesMarkers();
          });
        }
      }

      // Lightweight Charts v4 必须通过独立 priceScale().applyOptions 设置 scaleMargins
      const volSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: 'volume',
        priceLineVisible: false,
        lastValueVisible: false,
      });
      volSeries.priceScale().applyOptions({
        scaleMargins: VOL_SCALE_MARGINS,
      });
      volSeries.setData(PAYLOAD.volumes || []);

      const maSpecs = [
        ['ma5', '#f8fafc', 1],
        ['ma10', '#facc15', 1],
        ['ma20', '#c084fc', 1.5],
        ['ma60', '#38bdf8', 1.5],
      ];
      const maMap = {};
      maSpecs.forEach(([key, color, width]) => {
        const arr = (PAYLOAD.ma || {})[key] || [];
        if (arr.length) {
          const s = chart.addLineSeries({
            color,
            lineWidth: width,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          });
          s.setData(arr);
          maMap[key] = new Map(arr.map(x => [x.time, x.value]));
        }
      });

      // 绘制 czsc 已确认缠论笔连线（橙色虚线）
      if ((PAYLOAD.bi_points || []).length >= 2) {
        const biSeries = chart.addLineSeries({
          color: '#fb923c',
          lineWidth: 2,
          lineStyle: LightweightCharts.LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: true,
          crosshairMarkerRadius: 3,
        });
        biSeries.setData(PAYLOAD.bi_points);
      }

      // 绘制实时未确认延伸笔（淡黄色点线，与历史已确认笔清晰区分）
      if ((PAYLOAD.pending_bi_points || []).length >= 2) {
        const pendingBiSeries = chart.addLineSeries({
          color: '#fde047',
          lineWidth: 2,
          lineStyle: LightweightCharts.LineStyle.Dotted,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: true,
          crosshairMarkerRadius: 3,
        });
        pendingBiSeries.setData(PAYLOAD.pending_bi_points);
      }

      // 自定义 Primitive：精确绘制缠论确认中枢蓝框、构筑中中枢雏形青虚框，以及最近中枢 ZG/ZD 向右参考延伸线
      class ZhongshuBoxesPrimitive {
        constructor(boxes, formingBox, chartRef, seriesRef) {
          this._boxes = boxes || [];
          this._formingBox = formingBox || null;
          this._chart = chartRef;
          this._series = seriesRef;
          this._paneViews = [new ZhongshuPaneView(this)];
        }
        updateAllViews() {}
        paneViews() { return this._paneViews; }
      }
      class ZhongshuPaneView {
        constructor(source) { this._source = source; }
        renderer() { return new ZhongshuPaneRenderer(this._source); }
      }
      class ZhongshuPaneRenderer {
        constructor(source) { this._source = source; }
        draw(target) {
          const boxes = this._source._boxes;
          const formingBox = this._source._formingBox;
          if ((!boxes || !boxes.length) && !formingBox) return;
          const ts = this._source._chart.timeScale();
          const sr = this._source._series;
          target.useMediaCoordinateSpace(scope => {
            const ctx = scope.context;
            const viewW = scope.mediaSize.width;
            const viewH = scope.mediaSize.height;

            (boxes || []).forEach((box, idx) => {
              const x1 = ts.timeToCoordinate(box.start_date);
              const x2 = ts.timeToCoordinate(box.end_date);
              const yTop = sr.priceToCoordinate(box.zg);
              const yBot = sr.priceToCoordinate(box.zd);
              if (yTop === null || yBot === null) return;
              const isLast = (idx === boxes.length - 1);
              const top = Math.min(yTop, yBot);
              const height = Math.max(Math.abs(yBot - yTop), 4);

              if (x1 !== null && x2 !== null) {
                const left = Math.min(x1, x2);
                const width = Math.max(Math.abs(x2 - x1), 8);
                ctx.save();
                ctx.fillStyle = isLast ? 'rgba(59, 130, 246, 0.16)' : 'rgba(96, 165, 250, 0.08)';
                ctx.fillRect(left, top, width, height);
                ctx.strokeStyle = isLast ? 'rgba(96, 165, 250, 0.95)' : 'rgba(96, 165, 250, 0.45)';
                ctx.lineWidth = isLast ? 1.5 : 1;
                ctx.setLineDash(isLast ? [] : [4, 3]);
                ctx.strokeRect(left, top, width, height);

                ctx.setLineDash([]);
                ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
                ctx.fillStyle = isLast ? '#93c5fd' : '#64748b';
                const label = `中枢${idx + 1} [${Number(box.zd).toFixed(2)}~${Number(box.zg).toFixed(2)}]`;
                ctx.fillText(label, left + 4, Math.max(top - 4, 14));
                ctx.restore();
              }

              // 对最近确认中枢向右绘制延伸参考虚线与 ZG/ZD 标注
              if (isLast) {
                const boxRight = (x1 !== null && x2 !== null) ? Math.max(x1, x2) : 0;
                const extStart = Math.max(boxRight, 0);
                if (extStart < viewW - 6) {
                  ctx.save();
                  ctx.strokeStyle = 'rgba(96, 165, 250, 0.36)';
                  ctx.lineWidth = 1;
                  ctx.setLineDash([6, 4]);
                  ctx.font = '10px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
                  ctx.fillStyle = 'rgba(147, 197, 253, 0.88)';
                  if (yTop >= 8 && yTop <= viewH - 8) {
                    ctx.beginPath();
                    ctx.moveTo(extStart, yTop);
                    ctx.lineTo(viewW, yTop);
                    ctx.stroke();
                    ctx.fillText(`中枢ZG ${Number(box.zg).toFixed(2)}`, Math.max(extStart + 6, viewW - 116), yTop - 3);
                  }
                  if (yBot >= 8 && yBot <= viewH - 8) {
                    ctx.beginPath();
                    ctx.moveTo(extStart, yBot);
                    ctx.lineTo(viewW, yBot);
                    ctx.stroke();
                    ctx.fillText(`中枢ZD ${Number(box.zd).toFixed(2)}`, Math.max(extStart + 6, viewW - 116), yBot + 11);
                  }
                  ctx.restore();
                }
              }
            });

            // 绘制构筑中中枢雏形（青色虚线矩形框）
            if (formingBox) {
              const x1 = ts.timeToCoordinate(formingBox.start_date);
              const x2 = ts.timeToCoordinate(formingBox.end_date);
              const yTop = sr.priceToCoordinate(formingBox.zg);
              const yBot = sr.priceToCoordinate(formingBox.zd);
              if (x1 !== null && x2 !== null && yTop !== null && yBot !== null) {
                const left = Math.min(x1, x2);
                const width = Math.max(Math.abs(x2 - x1), 8);
                const top = Math.min(yTop, yBot);
                const height = Math.max(Math.abs(yBot - yTop), 4);
                ctx.save();
                ctx.fillStyle = 'rgba(34, 211, 238, 0.11)';
                ctx.fillRect(left, top, width, height);
                ctx.strokeStyle = 'rgba(34, 211, 238, 0.88)';
                ctx.lineWidth = 1.5;
                ctx.setLineDash([5, 3]);
                ctx.strokeRect(left, top, width, height);
                ctx.setLineDash([]);
                ctx.font = '11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
                ctx.fillStyle = '#67e8f9';
                const label = `中枢雏形(未确认) [${Number(formingBox.zd).toFixed(2)}~${Number(formingBox.zg).toFixed(2)}]`;
                ctx.fillText(label, left + 4, Math.max(top - 4, 14));
                ctx.restore();
              }
            }
          });
        }
      }

      if ((PAYLOAD.zhongshu_boxes && PAYLOAD.zhongshu_boxes.length) || PAYLOAD.forming_zhongshu) {
        candleSeries.attachPrimitive(
          new ZhongshuBoxesPrimitive(PAYLOAD.zhongshu_boxes, PAYLOAD.forming_zhongshu, chart, candleSeries)
        );
      }

      // 绘制关键买卖与止损水平价格线（右侧带醒目色块标签）
      (PAYLOAD.price_lines || []).forEach(pl => {
        candleSeries.createPriceLine({
          price: Number(pl.price),
          color: pl.color,
          lineWidth: pl.width || 1,
          lineStyle: pl.dashed ? LightweightCharts.LineStyle.Dashed : LightweightCharts.LineStyle.Solid,
          axisLabelVisible: true,
          title: pl.title,
        });
      });

      const candles = PAYLOAD.candles || [];
      const candleByTime = new Map();
      const prevCloseByTime = new Map();
      candles.forEach((c, idx) => {
        candleByTime.set(c.time, c);
        if (idx > 0) prevCloseByTime.set(c.time, candles[idx - 1].close);
      });
      const volByTime = new Map((PAYLOAD.volumes || []).map(v => [v.time, v.value]));

      function updateLegend(timeStr) {
        const c = candleByTime.get(timeStr) || candles[candles.length - 1];
        if (!c) return;
        const m5 = maMap.ma5 ? maMap.ma5.get(c.time) : null;
        const m10 = maMap.ma10 ? maMap.ma10.get(c.time) : null;
        const m20 = maMap.ma20 ? maMap.ma20.get(c.time) : null;
        const m60 = maMap.ma60 ? maMap.ma60.get(c.time) : null;
        const vol = volByTime.get(c.time);
        const prevClose = prevCloseByTime.get(c.time);
        let chgHtml = '';
        if (prevClose && prevClose > 0) {
          const pct = ((c.close - prevClose) / prevClose) * 100.0;
          const cls = pct >= 0 ? 'c-up' : 'c-dn';
          chgHtml = ` <span class="${cls}">${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%</span>`;
        }
        const zsList = PAYLOAD.zhongshu_boxes || [];
        const lastZs = zsList.length ? zsList[zsList.length - 1] : null;
        const zsText = lastZs
          ? ` ｜ <span class="c-zs">最近中枢：${Number(lastZs.zd).toFixed(2)} ~ ${Number(lastZs.zg).toFixed(2)} (${lastZs.orig_start_date || lastZs.start_date} 至 ${lastZs.orig_end_date || lastZs.end_date})</span>`
          : '';
        const fzs = PAYLOAD.forming_zhongshu;
        const fzsText = fzs
          ? ` ｜ <span class="c-fzs">构筑雏形：${Number(fzs.zd).toFixed(2)} ~ ${Number(fzs.zg).toFixed(2)}</span>`
          : '';
        const plItems = (PAYLOAD.price_lines || []).map(pl => {
          const cls = pl.title.includes('止损')
            ? 'c-sl'
            : (pl.title.includes('减仓')
              ? 'c-red'
              : (pl.title.includes('买点')
                ? 'c-buy'
                : (pl.title.includes('支撑') ? 'c-sup' : 'c-res')));
          return `<span class="${cls}">${pl.title}: ${Number(pl.price).toFixed(2)}</span>`;
        });
        const plRow = plItems.length ? `<div class="legend-row">${plItems.join('')}</div>` : '';

        legendBox.innerHTML =
          `<div class="legend-row"><strong>${c.time}</strong><span>开:${Number(c.open).toFixed(2)}</span><span>高:${Number(c.high).toFixed(2)}</span><span>低:${Number(c.low).toFixed(2)}</span><span>收:<strong>${Number(c.close).toFixed(2)}</strong>${chgHtml}</span><span class="c-vol">量:${fmtVolume(vol)}</span></div>` +
          `<div class="legend-row"><span class="c-ma5">MA5:${m5 !== null && m5 !== undefined ? Number(m5).toFixed(2) : '-'}</span><span class="c-ma10">MA10:${m10 !== null && m10 !== undefined ? Number(m10).toFixed(2) : '-'}</span><span class="c-ma20">MA20:${m20 !== null && m20 !== undefined ? Number(m20).toFixed(2) : '-'}</span><span class="c-ma60">MA60:${m60 !== null && m60 !== undefined ? Number(m60).toFixed(2) : '-'}</span>${zsText}${fzsText}</div>` +
          `${plRow}`;
      }
      updateLegend(null);
      chart.subscribeCrosshairMove(param => {
        if (param && param.time) updateLegend(String(param.time));
        else updateLegend(null);
      });

      // 独立新窗口打开时，在图下方渲染「缠论买卖与减仓操作参考」三栏卡片（全部文本转义防 XSS）
      const escHtml = (s) => String(s === null || s === undefined ? '' : s)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
      const adviceWrap = document.getElementById('advice-panel');
      const adv = PAYLOAD.chan_advice || {};
      const bsDetails = PAYLOAD.bs_details || [];
      if (adviceWrap && (adv.buy_plan || adv.reduce_plan || adv.summary)) {
        const isConfirmed = adv.source === 'confirmed';
        const buyPxTxt = adv.buy_price ? `${Number(adv.buy_price).toFixed(2)} 元` : '见计划';
        const redPxTxt = adv.reduce_price ? `${Number(adv.reduce_price).toFixed(2)} 元` : '见计划';
        const slPxTxt = adv.stop_loss_price ? `${Number(adv.stop_loss_price).toFixed(2)} 元` : '见防守位';
        const bsHtml = bsDetails.length
          ? `<div class="bs-list"><span style="align-self:center;color:#94a3b8;font-weight:600;">近期缠论/AI买卖点标注：</span>` +
            bsDetails.slice(-8).map(item =>
              `<span class="bs-item ${escHtml(item.kind || 'note')}" title="${escHtml(item.reason || '')}">` +
                `<b>${escHtml(item.label)}</b> ${escHtml(item.date)} (${Number(item.price).toFixed(2)})` +
              `</span>`
            ).join('') + `</div>`
          : '';
        adviceWrap.innerHTML = `
          <div class="advice-card">
            <div class="advice-head">
              <div class="advice-title">
                <span>缠论买卖与减仓操作参考</span>
                <span class="advice-tag ${isConfirmed ? 'confirmed' : ''}">${escHtml(adv.source_label || (isConfirmed ? 'AI + T+1 计划确认' : '缠论/2万纪律自动参考'))}</span>
                ${adv.phase ? `<span class="advice-tag">${escHtml(adv.phase)}</span>` : ''}
              </div>
              ${adv.action_bias ? `<span class="advice-tag bias">${escHtml(adv.action_bias)}</span>` : ''}
            </div>
            <div class="advice-grid">
              <div class="advice-col">
                <h4><span class="c-buy">▲ 参考支撑 / 买点计划</span><span class="advice-price c-buy">${buyPxTxt}</span></h4>
                <p>${escHtml(adv.buy_plan || '-')}</p>
              </div>
              <div class="advice-col">
                <h4><span class="c-red">▼ 参考压力 / 减仓止盈</span><span class="advice-price c-red">${redPxTxt}</span></h4>
                <p>${escHtml(adv.reduce_plan || '-')}</p>
              </div>
              <div class="advice-col">
                <h4><span class="c-sl">■ 止损硬线 / 纪律防守</span><span class="advice-price c-sl">${slPxTxt}</span></h4>
                <p>${escHtml(adv.stop_loss_rule || '-')}</p>
              </div>
            </div>
            ${bsHtml}
          </div>
        `;
      }

      chart.timeScale().fitContent();
      const resizeChart = () => {
        if (container.clientWidth > 0 && container.clientHeight > 0) {
          chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
        }
      };
      if (typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(resizeChart).observe(container);
      }
      window.addEventListener('resize', resizeChart);
    }
  </script>
</body>
</html>
"""


def _build_price_lines(extra_levels: Dict[str, Any] | None) -> List[Dict[str, Any]]:
    """根据关键价位字典构建右侧 Y 轴价格线列表，极近价位自动合并防标签打架。"""
    if not extra_levels:
        return []
    price_lines: List[Dict[str, Any]] = []
    sl_px = float(extra_levels["stop_loss"]) if extra_levels.get("stop_loss") else None
    sup_px = float(extra_levels["support"]) if extra_levels.get("support") else None
    res_px = float(extra_levels["resistance"]) if extra_levels.get("resistance") else None
    buy_px = float(extra_levels["buy_price"]) if extra_levels.get("buy_price") else None
    red_px = float(extra_levels["reduce_price"]) if extra_levels.get("reduce_price") else None

    merge_buy_into_sup = bool(buy_px and sup_px and abs(buy_px - sup_px) / max(sup_px, 1e-6) < 0.006)
    merge_red_into_res = bool(red_px and res_px and abs(red_px - res_px) / max(res_px, 1e-6) < 0.006)

    if sl_px:
        sl_lbl = extra_levels.get("stop_loss_label")
        title_txt = f"止损硬线({sl_lbl})" if sl_lbl else "止损硬线"
        price_lines.append({"price": sl_px, "color": "#ef4444", "width": 2, "dashed": False, "title": title_txt})
    if sup_px:
        sup_lbl = extra_levels.get("support_label")
        base_sup = "参考支撑/买点" if merge_buy_into_sup else "参考支撑"
        title_txt = f"{base_sup}({sup_lbl})" if sup_lbl else base_sup
        price_lines.append({"price": sup_px, "color": "#22c55e", "width": 1, "dashed": True, "title": title_txt})
    if buy_px and not merge_buy_into_sup:
        buy_lbl = extra_levels.get("buy_price_label")
        title_txt = f"参考买点({buy_lbl})" if buy_lbl else "参考买点"
        price_lines.append({"price": buy_px, "color": "#38bdf8", "width": 1, "dashed": True, "title": title_txt})
    if res_px:
        res_lbl = extra_levels.get("resistance_label")
        base_res = "参考压力/减仓" if merge_red_into_res else "参考压力"
        title_txt = f"{base_res}({res_lbl})" if res_lbl else base_res
        price_lines.append({"price": res_px, "color": "#f59e0b", "width": 1, "dashed": True, "title": title_txt})
    if red_px and not merge_red_into_res:
        red_lbl = extra_levels.get("reduce_price_label")
        title_txt = f"参考减仓({red_lbl})" if red_lbl else "参考减仓"
        price_lines.append({"price": red_px, "color": "#e879f9", "width": 1, "dashed": True, "title": title_txt})
    return price_lines


def export_czsc_chart_html(
    symbol: str,
    daily_df: pd.DataFrame,
    czsc_result: MultiPeriodCzscResult,
    out_dir: str | Path,
    stock_name: str = "",
    extra_badges: List[Dict[str, str]] | None = None,
    max_bars: int = 160,
    key_levels: Dict[str, Any] | None = None,
    chan_advice: Dict[str, Any] | None = None,
    ai_decision: Dict[str, Any] | None = None,
    hard_stop_loss_pct: float = -0.05,
    custom_markers: List[Dict[str, Any]] | None = None,
    ai_overrides: Dict[str, Any] | None = None,
) -> Path:
    """
    导出基于 czsc==1.0.2 计算结果（确认笔/延伸笔/中枢矩形盒/构筑雏形/一二三类买卖点/关键锚点价位线）
    的纯离线交互式 HTML 复盘图。内置 lightweight-charts 本地内联引擎 + Canvas 兜底。
    """
    clean = to_czsc_kline_df(daily_df)
    if clean.empty:
        raise ValueError(f"无法为 {symbol} 导出图表：日线数据为空")

    view = clean.tail(max(30, int(max_bars))).reset_index(drop=True)
    dates = [pd.Timestamp(dt).strftime("%Y-%m-%d") for dt in view["dt"].tolist()]
    date_set = set(dates)
    closes = [float(x) for x in view["close"].tolist()]
    latest_date = dates[-1]
    win_start, win_end = dates[0], dates[-1]

    candles = []
    volumes = []
    for dt_s, row in zip(dates, view.itertuples(index=False)):
        o, h, l, c, v = float(row.open), float(row.high), float(row.low), float(row.close), float(row.volume)
        candles.append({"time": dt_s, "open": round(o, 3), "high": round(h, 3), "low": round(l, 3), "close": round(c, 3)})
        volumes.append(
            {
                "time": dt_s,
                "value": round(v, 2),
                "color": "rgba(239, 68, 68, 0.56)" if c >= o else "rgba(34, 197, 94, 0.56)",
            }
        )

    # 筛选落入当前视窗的已确认笔端点（保证时间严格递增且无重复）
    bi_points_map: Dict[str, float] = {}
    for bi in czsc_result.daily.bis:
        if bi["start_date"] in date_set:
            bi_points_map[bi["start_date"]] = bi["start_price"]
        if bi["end_date"] in date_set:
            bi_points_map[bi["end_date"]] = bi["end_price"]
    bi_points = [{"time": t, "value": bi_points_map[t]} for t in sorted(bi_points_map.keys())]

    # 实时未确认延伸笔端点
    pending_bi_points: List[Dict[str, Any]] = []
    pbi = czsc_result.daily.pending_bi
    if pbi:
        ps_dt, pe_dt = str(pbi.get("start_date") or ""), str(pbi.get("end_date") or "")
        if ps_dt and pe_dt and ps_dt < pe_dt and ps_dt in date_set and pe_dt in date_set:
            pending_bi_points = [
                {"time": ps_dt, "value": float(pbi["start_price"])},
                {"time": pe_dt, "value": float(pbi["end_price"])},
            ]

    def _clamp_box(zs: Dict[str, Any]) -> Dict[str, Any] | None:
        s_dt, e_dt = str(zs.get("start_date") or ""), str(zs.get("end_date") or "")
        if not s_dt or not e_dt or e_dt < win_start or s_dt > win_end:
            return None
        cs = max(s_dt, win_start)
        ce = min(e_dt, win_end)
        if cs not in date_set:
            cands = [d for d in dates if d >= cs]
            cs = cands[0] if cands else win_start
        if ce not in date_set:
            cands = [d for d in dates if d <= ce]
            ce = cands[-1] if cands else win_end
        if cs > ce:
            return None
        return {
            **zs,
            "start_date": cs,
            "end_date": ce,
            "orig_start_date": s_dt,
            "orig_end_date": e_dt,
            "zg": float(zs["zg"]),
            "zd": float(zs["zd"]),
        }

    # 确认中枢矩形盒（优先使用严格 3 笔成枢且区分离开笔的 chart_zss，避免 2 笔伪枢或超长吞并框）
    zhongshu_boxes: List[Dict[str, Any]] = []
    source_zss = czsc_result.daily.chart_zss or czsc_result.daily.zss
    for zs in source_zss[-4:]:
        box = _clamp_box(zs)
        if box:
            zhongshu_boxes.append(box)
    forming_zhongshu = _clamp_box(czsc_result.daily.forming_zhongshu) if czsc_result.daily.forming_zhongshu else None

    # 一/二/三类买卖点大箭头，并叠加 AI 自定义确认标注（同日同侧 AI 人工标注优先覆盖）
    markers_by_key: Dict[tuple[str, str], Dict[str, Any]] = {}
    bs_details: List[Dict[str, Any]] = []
    close_by_date = dict(zip(dates, closes))

    def _register_marker(
        *,
        dt: str,
        price: float,
        label: str,
        kind: str,
        code_tag: str,
        reason: str,
        is_custom: bool,
    ) -> None:
        if not dt or dt not in date_set:
            return
        if kind == "buy":
            pos = "belowBar"
            shape = "arrowUp"
            color = "#38bdf8" if is_custom else ("#22d3ee" if code_tag == "3B" else "#34d399")
        elif kind == "sell":
            pos = "aboveBar"
            shape = "arrowDown"
            color = "#e879f9" if is_custom else ("#ef4444" if code_tag == "3S" else "#fb7185")
        else:
            pos = "aboveBar"
            shape = "circle"
            color = "#38bdf8"
        markers_by_key[(dt, pos)] = {
            "time": dt,
            "position": pos,
            "color": color,
            "shape": shape,
            "text": label,
        }
        bs_details.append(
            {
                "date": dt,
                "price": round(float(price), 3),
                "code": code_tag,
                "label": label,
                "kind": kind,
                "reason": reason,
                "is_custom": is_custom,
            }
        )

    for bp in czsc_result.daily.bs_points or []:
        _register_marker(
            dt=str(bp.get("date") or ""),
            price=float(bp.get("price") or 0.0),
            label=str(bp.get("label") or bp.get("code") or ""),
            kind=str(bp.get("kind") or "note"),
            code_tag=str(bp.get("code") or ""),
            reason=str(bp.get("reason") or ""),
            is_custom=False,
        )

    for cm in custom_markers or []:
        if not isinstance(cm, dict):
            continue
        c_dt = str(cm.get("date") or "").strip()[:10]
        if not c_dt or c_dt not in date_set:
            continue
        c_px = cm.get("price")
        eff_px = float(c_px) if c_px is not None else float(close_by_date.get(c_dt, 0.0))
        _register_marker(
            dt=c_dt,
            price=eff_px,
            label=str(cm.get("label") or "AI标注").strip(),
            kind=str(cm.get("kind") or "note").strip().lower(),
            code_tag="AI",
            reason=str(cm.get("reason") or "AI分析确认标注").strip(),
            is_custom=True,
        )

    bs_markers = sorted(markers_by_key.values(), key=lambda x: (x["time"], 0 if x["position"] == "belowBar" else 1))
    bs_details.sort(key=lambda x: (x["date"], 1 if x.get("is_custom") else 0))

    # 顶/底分型标记（保留为右上角「显示 G/D 分型」可选图层）
    fx_markers: List[Dict[str, Any]] = []
    for fx in czsc_result.daily.fxs[-18:]:
        if fx["dt"] not in date_set:
            continue
        is_top = fx["mark"] == "G"
        fx_markers.append(
            {
                "time": fx["dt"],
                "position": "aboveBar" if is_top else "belowBar",
                "color": "#f59e0b" if is_top else "#38bdf8",
                "shape": "arrowDown" if is_top else "arrowUp",
                "text": "G" if is_top else "D",
            }
        )

    # 统一计算或复用关键交易锚点价位线与缠论操作参考，并应用 AI 人工覆盖项
    eff_levels = dict(
        key_levels
        or compute_key_price_levels(
            clean,
            czsc_result=czsc_result,
            ai_decision=ai_decision,
            hard_stop_loss_pct=hard_stop_loss_pct,
        )
    )
    overrides = ai_overrides if isinstance(ai_overrides, dict) else {}
    has_manual_override = bool(custom_markers) or any(
        overrides.get(k) is not None
        for k in (
            "stop_loss",
            "support",
            "resistance",
            "buy_price",
            "reduce_price",
            "advice_summary",
            "buy_plan",
            "reduce_plan",
            "stop_loss_rule",
        )
    )
    for k_px, k_lbl in (
        ("stop_loss", "stop_loss_label"),
        ("support", "support_label"),
        ("resistance", "resistance_label"),
        ("buy_price", "buy_price_label"),
        ("reduce_price", "reduce_price_label"),
    ):
        if overrides.get(k_px) is not None:
            eff_levels[k_px] = round(float(overrides[k_px]), 2)
            eff_levels[k_lbl] = "AI确认"
    if has_manual_override:
        eff_levels["source"] = "confirmed"

    eff_advice = dict(
        chan_advice
        or build_chan_trade_advice(
            clean,
            czsc_result=czsc_result,
            key_levels=eff_levels,
            ai_decision=ai_decision,
            hard_stop_loss_pct=hard_stop_loss_pct,
        )
    )
    if has_manual_override:
        eff_advice["source"] = "confirmed"
        eff_advice["source_label"] = "AI 分析确认 + 缠论结构"
        if overrides.get("buy_price") is not None:
            eff_advice["buy_price"] = round(float(overrides["buy_price"]), 2)
        if overrides.get("reduce_price") is not None:
            eff_advice["reduce_price"] = round(float(overrides["reduce_price"]), 2)
        if overrides.get("stop_loss") is not None:
            eff_advice["stop_loss_price"] = round(float(overrides["stop_loss"]), 2)
        if overrides.get("advice_summary"):
            eff_advice["action_bias"] = str(overrides["advice_summary"])
            eff_advice["summary"] = str(overrides["advice_summary"])
        if overrides.get("buy_plan"):
            eff_advice["buy_plan"] = str(overrides["buy_plan"])
        if overrides.get("reduce_plan"):
            eff_advice["reduce_plan"] = str(overrides["reduce_plan"])
        if overrides.get("stop_loss_rule"):
            eff_advice["stop_loss_rule"] = str(overrides["stop_loss_rule"])
    if eff_advice.get("buy_price") and not eff_levels.get("buy_price"):
        eff_levels["buy_price"] = round(float(eff_advice["buy_price"]), 2)
    if eff_advice.get("reduce_price") and not eff_levels.get("reduce_price"):
        eff_levels["reduce_price"] = round(float(eff_advice["reduce_price"]), 2)

    price_lines = _build_price_lines(eff_levels)

    badges: List[Dict[str, str]] = []
    badges.append({"text": f"缠论分: {czsc_result.czsc_score:.1f}", "kind": "accent"})
    badges.append({"text": f"中枢: {czsc_result.daily.zs_position_label}", "kind": ""})
    if eff_levels.get("source") == "confirmed":
        badges.append({"text": "价位锚点: AI+T+1确认", "kind": "good"})
    for sig in (czsc_result.resonance_signals + czsc_result.daily.signals)[:6]:
        badges.append({"text": sig, "kind": "good" if any(k in sig for k in ("共振", "三买", "二买", "底背驰", "底分型")) else ""})
    if extra_badges:
        badges.extend(extra_badges)

    payload = {
        "symbol": symbol,
        "name": stock_name or symbol,
        "candles": candles,
        "volumes": volumes,
        "ma": {
            "ma5": _calc_ma_line(dates, closes, 5),
            "ma10": _calc_ma_line(dates, closes, 10),
            "ma20": _calc_ma_line(dates, closes, 20),
            "ma60": _calc_ma_line(dates, closes, 60),
        },
        "bi_points": bi_points,
        "pending_bi_points": pending_bi_points,
        "zhongshu": zhongshu_boxes,
        "zhongshu_boxes": zhongshu_boxes,
        "forming_zhongshu": forming_zhongshu,
        "bs_markers": bs_markers,
        "bs_details": bs_details,
        "fx_markers": fx_markers,
        "price_lines": price_lines,
        "key_price_levels": eff_levels,
        "chan_advice": eff_advice,
        "badges": badges,
    }

    title = f"{symbol} {stock_name} · czsc==1.0.2 缠论复盘图".strip()
    subtitle = (
        f"截至 {latest_date}（前复权） ｜ 辅助共振周期: {czsc_result.secondary_freq} ｜ "
        f"分型 {czsc_result.daily.fx_count} / 笔 {czsc_result.daily.bi_count} / 中枢 {czsc_result.daily.zs_count} / 买卖点 {len(bs_details)}"
    )

    embedded_js = _load_embedded_lwc_js()
    ai_fp = compute_ai_decision_fingerprint(
        ai_decision,
        custom_markers=custom_markers,
        ai_overrides=ai_overrides,
    )
    ai_fp_marker = f"<!-- fusion_ai_fingerprint:{ai_fp} -->"
    html = (
        HTML_TEMPLATE.replace("__TEMPLATE_MARKER__", CHART_TEMPLATE_MARKER)
        .replace("__AI_FINGERPRINT_MARKER__", ai_fp_marker)
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__EMBEDDED_LWC_JS__", embedded_js)
        .replace("__PAYLOAD_JSON__", _safe_json_for_script(payload))
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_sym = symbol.replace(".", "_")
    file_path = out_path / f"{safe_sym}_{latest_date}.html"
    file_path.write_text(html, encoding="utf-8")
    return file_path
