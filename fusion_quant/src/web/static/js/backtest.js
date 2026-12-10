/* 短线扣费回测、单槽位复利资金曲线（纯原生 SVG 双轨图）与 Hybrid 分组明细模块 */

import {
  escHtml,
  fetchJSON,
  fmtMoney,
  fmtNum,
  fmtPct,
  fmtSignedMoney,
  formatExitReason,
  ratingBadge,
  state,
  umpBadge,
} from "./core.js";
import { renderDualTrackBenchmarkSection } from "./backtest_dual_track.js";

/** 单次拉取合并回测报告（单次全扫 Parquet）并渲染全部卡片、资金曲线与明细表 */
export async function loadBacktest() {
  const mode = document.getElementById("sel-entry-mode").value;
  const includeMock = document.getElementById("chk-include-mock").checked;
  const btDateEl = document.getElementById("sel-bt-date");
  const btHashEl = document.getElementById("sel-bt-hash");
  const asOfDate = btDateEl ? btDateEl.value : "";
  const promptHash = btHashEl ? btHashEl.value : "";

  const params = new URLSearchParams();
  params.set("entry_mode", mode);
  params.set("include_mock", String(includeMock));
  if (asOfDate) params.set("as_of_date", asOfDate);
  if (promptHash) params.set("prompt_hash", promptHash);
  const qs = params.toString();

  // 严格通过单次合并端点获取汇总、单槽位资金曲线与逐笔明细
  const report = await fetchJSON(`/api/backtest/report?${qs}`);
  const summary = report.summary || {};
  const records = report.records || {};
  state.backtestSummary = summary;
  state.backtestRecordsData = records;

  if (btDateEl) {
    const dates = summary.available_as_of_dates || [];
    btDateEl.innerHTML =
      '<option value="">全部日期</option>' +
      dates.map((d) => `<option value="${escHtml(d)}">${escHtml(d)}</option>`).join("");
    btDateEl.value = dates.includes(asOfDate) ? asOfDate : "";
  }
  if (btHashEl) {
    const hashes = summary.available_prompt_hashes || [];
    btHashEl.innerHTML =
      '<option value="">全部模板</option>' +
      hashes.map((h) => `<option value="${escHtml(h)}">${escHtml(h.slice(0, 16))}</option>`).join("");
    btHashEl.value = hashes.includes(promptHash) ? promptHash : "";
  }

  const filterTag = [asOfDate ? `日:${asOfDate}` : "", promptHash ? `模板:${promptHash.slice(0, 10)}` : ""]
    .filter(Boolean)
    .join(" · ");
  document.getElementById("bt-meta-badge").textContent =
    `基准：${summary.benchmark_symbol} ｜ 口径：${summary.entry_mode}${filterTag ? " ｜ " + filterTag : ""} ｜ 2万元扣费 · 主轨固定T+3(-5%) + 收盘版HybridV2 ｜ 样本：${summary.recommendation_count} 条`;

  const cardsEl = document.getElementById("bt-horizon-cards");
  const horizons = ["T+1", "T+2", "T+3", "T+5"];
  const fixedCardsHtml = horizons
    .map((h) => {
      const s = (summary.by_horizon || {})[h] || {};
      const evalCnt = s.evaluated_count || 0;
      const totCnt = s.total_records || 0;
      const feeTxt = s.avg_total_fees !== null && s.avg_total_fees !== undefined ? `${Number(s.avg_total_fees).toFixed(2)}元` : "-";
      const isPrimary = h === "T+3";
      return `
        <div class="kpi-card${isPrimary ? " hybrid" : ""}">
          <div class="kpi-head">
            <span class="kpi-title">${isPrimary ? "⭐ " : ""}${h} 短线扣费${isPrimary ? "（主轨）" : ""}</span>
            <span class="badge ${isPrimary ? "pass" : "accent"}">可成交 ${evalCnt}/${totCnt}</span>
          </div>
          <div class="kpi-main">净超额 ${fmtPct(s.avg_excess_return_pct)}</div>
          <div class="kpi-sub">
            <div>扣费净收益：${fmtPct(s.avg_return_pct)} ｜ 毛收益：${fmtPct(s.avg_gross_return_pct)}</div>
            <div>净胜率：${s.win_rate_pct !== null && s.win_rate_pct !== undefined ? s.win_rate_pct.toFixed(1) + "%" : "-"} ｜ 跑赢基准：${s.outperform_rate_pct !== null && s.outperform_rate_pct !== undefined ? s.outperform_rate_pct.toFixed(1) + "%" : "-"}</div>
            <div>均费：${feeTxt} ｜ 硬止损：${s.stop_loss_count || 0} ｜ 3日换仓：${s.time_stop_count || 0} ｜ 一字板跳过：${s.untradable_limit_up_count || 0}</div>
          </div>
        </div>
      `;
    })
    .join("");

  const tr = summary.by_trend_ride || {};
  const trEval = tr.evaluated_count || 0;
  const trTot = tr.total_records || 0;
  const trFee = tr.avg_total_fees !== null && tr.avg_total_fees !== undefined ? `${Number(tr.avg_total_fees).toFixed(2)}元` : "-";
  const hybridCardHtml = `
    <div class="kpi-card">
      <div class="kpi-head">
        <span class="kpi-title">🚀 收盘版 Hybrid V2（次轨）</span>
        <span class="badge accent">主升追踪 ${trEval}/${trTot}</span>
      </div>
      <div class="kpi-main">净超额 ${fmtPct(tr.avg_excess_return_pct)}</div>
      <div class="kpi-sub">
        <div>扣费净收益：${fmtPct(tr.avg_return_pct)} ｜ 毛收益：${fmtPct(tr.avg_gross_return_pct)}</div>
        <div>净胜率：${tr.win_rate_pct !== null && tr.win_rate_pct !== undefined ? tr.win_rate_pct.toFixed(1) + "%" : "-"} ｜ 跑赢基准：${tr.outperform_rate_pct !== null && tr.outperform_rate_pct !== undefined ? tr.outperform_rate_pct.toFixed(1) + "%" : "-"}</div>
        <div>均费：${trFee} ｜ 单笔最大亏：${fmtPct(tr.max_loss_pct)} ｜ 一字跳过：${tr.untradable_limit_up_count || 0}</div>
      </div>
    </div>
  `;

  const mr = summary.by_momentum_ride || {};
  const mrEval = mr.evaluated_count || 0;
  const mrTot = mr.total_records || 0;
  const mrFee = mr.avg_total_fees !== null && mr.avg_total_fees !== undefined ? `${Number(mr.avg_total_fees).toFixed(2)}元` : "-";
  const mrCardHtml = `
    <div class="kpi-card">
      <div class="kpi-head">
        <span class="kpi-title">⚡ 短线动量 (Momentum Ride)</span>
        <span class="badge pass">动量追踪 ${mrEval}/${mrTot}</span>
      </div>
      <div class="kpi-main">净超额 ${fmtPct(mr.avg_excess_return_pct)}</div>
      <div class="kpi-sub">
        <div>扣费净收益：${fmtPct(mr.avg_return_pct)} ｜ 毛收益：${fmtPct(mr.avg_gross_return_pct)}</div>
        <div>净胜率：${mr.win_rate_pct !== null && mr.win_rate_pct !== undefined ? mr.win_rate_pct.toFixed(1) + "%" : "-"} ｜ 跑赢基准：${mr.outperform_rate_pct !== null && mr.outperform_rate_pct !== undefined ? mr.outperform_rate_pct.toFixed(1) + "%" : "-"}</div>
        <div>均费：${mrFee} ｜ 单笔最大亏：${fmtPct(mr.max_loss_pct)} ｜ 均持仓：${mr.avg_hold_days ?? "-"}日</div>
      </div>
    </div>`;

  cardsEl.innerHTML = fixedCardsHtml + hybridCardHtml + mrCardHtml;

  renderPortfolioCurveSection(summary.portfolio_curve || null);
  renderBurstBenchmarkSection(summary.short_burst_benchmark || null);
  renderDualTrackBenchmarkSection(summary.dual_track_benchmark || null);
  renderBacktestGroupTable();
  renderBacktestRecordsTable(records);
}

/** 渲染 187 日全主板 V2_TREND vs BURST_SWING 消融对照基准表 */
function renderBurstBenchmarkSection(wf) {
  const sec = document.getElementById("bt-burst-wf-section");
  const metaEl = document.getElementById("bt-burst-wf-meta");
  const tbody = document.querySelector("#bt-burst-wf-table tbody");
  if (!sec || !tbody) return;
  if (!wf || !wf.available || !Array.isArray(wf.rows) || !wf.rows.length) { sec.style.display = "none"; return; }
  sec.style.display = "block";
  const rng = Array.isArray(wf.eval_range) && wf.eval_range.length === 2 ? `${wf.eval_range[0]} ~ ${wf.eval_range[1]}` : "-";
  if (metaEl) metaEl.textContent = `${wf.eval_dates_count || "-"} 交易日 (${rng}) ｜ 本金 ${fmtMoney(wf.account_capital || 20000)}`;
  tbody.innerHTML = wf.rows.map((r) => {
    const cls = r.spec_id === "BASE_V2_T3" ? "pass" : r.spec_id === "BURST_MR_GREEN" ? "bull" : Number(r.full_ret_pct || 0) < 0 ? "veto" : "accent";
    const rowBg = r.spec_id === "BASE_V2_T3" ? ' style="background:rgba(16,185,129,0.08);"' : "";
    return `<tr${rowBg}><td><span class="badge ${cls}">${escHtml(r.spec_id)}</span> <span class="muted">${escHtml(r.label)}</span></td><td>${fmtPct(r.is_ret_pct)}</td><td>${fmtPct(r.oos_ret_pct)}</td><td><strong>${fmtPct(r.full_ret_pct)}</strong></td><td>-${fmtNum(r.daily_mtm_mdd_pct, 2)}%</td><td>${fmtNum(r.win_rate_pct, 1)}% / ${fmtNum(r.payoff_ratio, 2)} / ${fmtNum(r.profit_factor, 2)}</td><td>${r.executed_trades ?? "-"}笔 / ${fmtNum(r.avg_hold_days, 2)}日</td><td>${fmtNum(r.mc_positive_prob_pct, 1)}%</td></tr>`;
  }).join("");
}

/** 将 YYYY-MM-DD（或 YYYY/MM/DD）解析为 UTC 整数日序号，非法日期返回 null */
function parseDateDay(dateStr) {
  const m = String(dateStr || "").trim().match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$/);
  if (!m) return null;
  const y = Number(m[1]);
  const mo = Number(m[2]);
  const d = Number(m[3]);
  const ms = Date.UTC(y, mo - 1, d);
  if (!Number.isFinite(ms)) return null;
  const dt = new Date(ms);
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== mo - 1 || dt.getUTCDate() !== d) return null;
  return Math.round(ms / 86400000);
}

/** 将 UTC 整数日序号格式化为 YYYY-MM-DD */
function formatDateDay(dayNum) {
  const dt = new Date(dayNum * 86400000);
  const y = dt.getUTCFullYear();
  const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const d = String(dt.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

/** 构造单条轨道曲线序列（1 点时自动补初始本金起点，严防除零与 NaN） */
function buildTrackSeries(curvePoints, initialCapital) {
  const baseCap = Number(initialCapital) > 0 ? Number(initialCapital) : 20000;
  const raw = Array.isArray(curvePoints)
    ? curvePoints.filter((p) => p && Number.isFinite(Number(p.equity)))
    : [];
  if (!raw.length) return [];
  const originPoint = {
    isOrigin: true,
    date: "起始",
    equity: baseCap,
    cumulative_return_pct: 0,
    drawdown_pct: 0,
    symbol: "初始本金",
    trade_net_pnl: 0,
  };
  return [originPoint, ...raw];
}

/** 为多轨净值曲线构造统一日期横轴映射与 X 轴刻度（同一交收日严格对齐同一 X 坐标） */
function buildUnifiedDateAxis(hSeries, sSeries, padL, plotW, mSeries = []) {
  const realPoints = [...hSeries, ...sSeries, ...mSeries].filter((p) => !p.isOrigin);
  const parsedDays = [];
  let allParseable = true;
  for (const p of realPoints) {
    const dn = parseDateDay(p.date);
    if (dn === null) {
      allParseable = false;
    } else {
      parsedDays.push(dn);
    }
  }

  // 主路径：全部交收日均可解析为合法日期，按真实日历时间跨度线性映射
  if (allParseable && parsedDays.length > 0) {
    const minDay = Math.min(...parsedDays);
    const maxDay = Math.max(...parsedDays);
    const spanDays = maxDay - minDay;
    if (spanDays <= 0) {
      return {
        xOfPoint: (p) => (p.isOrigin ? padL : padL + plotW),
        ticks: [
          { x: padL, label: "起始", anchor: "start", grid: false },
          { x: padL + plotW, label: formatDateDay(minDay), anchor: "end", grid: true },
        ],
      };
    }

    // 为“起始”至最早交收日预留固定缓冲宽度，避免起点圆点与首日期标签重叠
    const originGap = Math.min(72, Math.max(58, plotW * 0.09));
    const dateSpanW = Math.max(plotW - originGap, 1);
    const xOfDay = (dn) => padL + originGap + ((dn - minDay) / spanDays) * dateSpanW;
    const xFirst = xOfDay(minDay);
    const xLast = padL + plotW;
    const ticks = [
      { x: padL, label: "起始", anchor: "start", grid: false },
      { x: xFirst, label: formatDateDay(minDay), anchor: "middle", grid: true },
    ];
    if (spanDays >= 2) {
      const midDay = Math.round((minDay + maxDay) / 2);
      if (midDay > minDay && midDay < maxDay) {
        const xMid = xOfDay(midDay);
        if (xMid - xFirst >= 85 && xLast - xMid >= 85) {
          ticks.push({ x: xMid, label: formatDateDay(midDay), anchor: "middle", grid: true });
        }
      }
    }
    ticks.push({ x: xLast, label: formatDateDay(maxDay), anchor: "end", grid: true });
    return {
      xOfPoint: (p) => (p.isOrigin ? padL : xOfDay(parseDateDay(p.date))),
      ticks,
    };
  }

  // 兜底路径：存在非标准日期字符串时，按双轨合并去重排序后的统一日期槽位对齐
  const uniqueDates = Array.from(new Set(realPoints.map((p) => String(p.date || "")))).sort();
  if (uniqueDates.length <= 1) {
    return {
      xOfPoint: (p) => (p.isOrigin ? padL : padL + plotW),
      ticks: [
        { x: padL, label: "起始", anchor: "start", grid: false },
        ...(uniqueDates.length ? [{ x: padL + plotW, label: uniqueDates[0], anchor: "end", grid: true }] : []),
      ],
    };
  }
  const indexMap = new Map(uniqueDates.map((d, i) => [d, i]));
  const originGap = Math.min(72, Math.max(58, plotW * 0.09));
  const dateSpanW = Math.max(plotW - originGap, 1);
  const denom = Math.max(uniqueDates.length - 1, 1);
  const xOfIdx = (idx) => padL + originGap + (idx / denom) * dateSpanW;
  const ticks = [
    { x: padL, label: "起始", anchor: "start", grid: false },
    { x: xOfIdx(0), label: uniqueDates[0], anchor: "middle", grid: true },
  ];
  const midIdx = Math.floor((uniqueDates.length - 1) / 2);
  if (midIdx > 0 && midIdx < uniqueDates.length - 1) {
    const xMid = xOfIdx(midIdx);
    if (xMid - xOfIdx(0) >= 85 && padL + plotW - xMid >= 85) {
      ticks.push({ x: xMid, label: uniqueDates[midIdx], anchor: "middle", grid: true });
    }
  }
  ticks.push({ x: padL + plotW, label: uniqueDates[uniqueDates.length - 1], anchor: "end", grid: true });
  return {
    xOfPoint: (p) => (p.isOrigin ? padL : xOfIdx(indexMap.get(String(p.date || "")) ?? 0)),
    ticks,
  };
}

/** 渲染纯原生 SVG 三轨单槽位复利净值折线图（统一日期轴 + 0 点占位 / 1 点补起点防 NaN） */
function renderPortfolioCurveSvg(hybridTrack, shortTrack, initialCapital, shortHorizon, momentumTrack = null) {
  const wrap = document.getElementById("bt-curve-svg-wrap");
  if (!wrap) return;
  const baseCap = Number(initialCapital) > 0 ? Number(initialCapital) : 20000;
  const hSeries = buildTrackSeries(hybridTrack?.equity_curve, baseCap);
  const sSeries = buildTrackSeries(shortTrack?.equity_curve, baseCap);
  const mSeries = buildTrackSeries(momentumTrack?.equity_curve, baseCap);

  if (!hSeries.length && !sSeries.length && !mSeries.length) {
    wrap.innerHTML =
      '<div class="empty-hint">暂无单槽位复利净值点（需存在通过 UMP 且评级为看多、可满仓成交的历史已核算推荐）</div>';
    return;
  }

  const allEquities = [
    baseCap,
    ...hSeries.map((p) => Number(p.equity)),
    ...sSeries.map((p) => Number(p.equity)),
    ...mSeries.map((p) => Number(p.equity)),
  ].filter(Number.isFinite);
  let minVal = Math.min(...allEquities);
  let maxVal = Math.max(...allEquities);
  if (Math.abs(maxVal - minVal) < 1e-6) {
    const pad = Math.max(baseCap * 0.05, 500);
    minVal -= pad;
    maxVal += pad;
  } else {
    const pad = (maxVal - minVal) * 0.12;
    minVal -= pad;
    maxVal += pad;
  }
  const ySpan = Math.max(maxVal - minVal, 1e-6);

  const W = 820;
  const H = 230;
  const padL = 72;
  const padR = 24;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const yOf = (val) => padT + (1 - (Number(val) - minVal) / ySpan) * plotH;
  const { xOfPoint, ticks: xTicks } = buildUnifiedDateAxis(hSeries, sSeries, padL, plotW, mSeries);

  // 生成水平网格与 Y 轴刻度（4 档）
  const yGridHtml = [0, 0.33, 0.67, 1]
    .map((ratio) => {
      const v = minVal + (1 - ratio) * ySpan;
      const y = (padT + ratio * plotH).toFixed(1);
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-width="1" />
        <text x="${padL - 8}" y="${Number(y) + 4}" fill="#94a3b8" font-size="11" text-anchor="end">${fmtMoney(v)}</text>`;
    })
    .join("");

  // 统一日期轴垂直辅助网格线与 X 轴刻度标签
  const xGridHtml = xTicks
    .filter((t) => t.grid)
    .map((t) => {
      const x = t.x.toFixed(1);
      return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3 3" />`;
    })
    .join("");

  // 初始本金基准线
  const baseY = yOf(baseCap).toFixed(1);
  const baseLineHtml = `
    <line x1="${padL}" y1="${baseY}" x2="${W - padR}" y2="${baseY}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4 4" />
    <text x="${W - padR}" y="${Number(baseY) - 4}" fill="#94a3b8" font-size="10" text-anchor="end">本金 ${fmtMoney(baseCap)}</text>`;

  const drawSeries = (series, strokeColor, dashed, label) => {
    if (!series.length) return "";
    const pts = series.map((p) => `${xOfPoint(p).toFixed(1)},${yOf(p.equity).toFixed(1)}`).join(" ");
    const circles = series
      .map((p) => {
        const cx = xOfPoint(p).toFixed(1);
        const cy = yOf(p.equity).toFixed(1);
        const tip = `${label} | ${p.date} | ${p.symbol || "-"} | 权益 ${fmtMoney(p.equity)} | 累计 ${fmtNum(p.cumulative_return_pct, 2)}% | 回撤 ${fmtNum(p.drawdown_pct, 2)}%`;
        return `<circle cx="${cx}" cy="${cy}" r="3.4" fill="${strokeColor}" stroke="#0b1120" stroke-width="1.2"><title>${escHtml(tip)}</title></circle>`;
      })
      .join("");
    return `
      <polyline fill="none" stroke="${strokeColor}" stroke-width="2.2" ${dashed ? 'stroke-dasharray="6 4"' : ""} points="${pts}" />
      ${circles}`;
  };

  const xLabelsHtml = xTicks
    .map((t) => `<text x="${t.x.toFixed(1)}" y="${H - 10}" fill="#94a3b8" font-size="11" text-anchor="${t.anchor}">${escHtml(t.label)}</text>`)
    .join("");

  wrap.innerHTML = `
    <div class="bt-svg-legend">
      <span><i class="legend-dot" style="background:#f59e0b"></i>短线 T+${shortHorizon || 3} 单槽位净值（主轨·实线，${Math.max(0, sSeries.length - 1)} 笔）</span>
      <span><i class="legend-dot" style="background:#38bdf8"></i>收盘版 Hybrid V2 单槽位净值（次轨·虚线，${Math.max(0, hSeries.length - 1)} 笔）</span>
      ${mSeries.length ? `<span><i class="legend-dot" style="background:#10b981"></i>短线动量 MR 单槽位净值（${Math.max(0, mSeries.length - 1)} 笔）</span>` : ""}
      <span class="muted" style="margin-left:auto;">统一日期轴 · 鼠标悬停节点查看交收权益</span>
    </div>
    <svg class="bt-curve-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="单槽位复利三轨净值折线图">
      ${yGridHtml}
      ${xGridHtml}
      ${baseLineHtml}
      ${drawSeries(hSeries, "#38bdf8", true, "Hybrid主升")}
      ${drawSeries(sSeries, "#f59e0b", false, `短线 T+${shortHorizon || 3}`)}
      ${drawSeries(mSeries, "#10b981", false, "动量跟随 MR")}
      ${xLabelsHtml}
    </svg>
  `;
}

/** 渲染单槽位复利资金曲线区（Hybrid vs 短线 T+3 KPI、SVG 折线图与复利成交明细表） */
export function renderPortfolioCurveSection(curve) {
  const metaEl = document.getElementById("bt-curve-meta");
  const kpiEl = document.getElementById("bt-curve-kpis");
  const tbody = document.querySelector("#bt-curve-trades-table tbody");
  if (!kpiEl || !tbody) return;

  if (!curve || !curve.tracks) {
    if (metaEl) metaEl.textContent = "暂无单槽位复利模拟结果";
    kpiEl.innerHTML = "";
    renderPortfolioCurveSvg(null, null, 20000, 3);
    tbody.innerHTML = '<tr><td colspan="10" class="empty-hint">暂无单槽位复利成交明细</td></tr>';
    return;
  }

  const initCap = Number(curve.initial_capital || 20000);
  const shortH = curve.short_horizon || 3;
  const trkHybrid = curve.tracks.trend_ride || {};
  const trkShort = curve.tracks.fixed_short || {};
  const trkMomentum = curve.tracks.momentum_ride || {};

  if (metaEl) {
    const slipTxt = curve.slippage_pct !== undefined ? `滑点 ${(Number(curve.slippage_pct) * 100).toFixed(2)}%` : "";
    metaEl.textContent = `初始本金 ${fmtMoney(initCap)} ｜ 合格信号 ${curve.eligible_signal_count || 0} 条 / ${curve.signal_days_count || 0} 日 ｜ ${slipTxt} ｜ 铁律：Top1 踏空不顺延`;
  }

  const buildTrackKpi = (title, cls, trk) => {
    const calmar = trk.calmar_ratio !== null && trk.calmar_ratio !== undefined ? fmtNum(trk.calmar_ratio, 2) : "-";
    const wr = trk.win_rate_pct !== null && trk.win_rate_pct !== undefined ? `${Number(trk.win_rate_pct).toFixed(1)}%` : "-";
    const util = trk.avg_capital_utilization_pct !== null && trk.avg_capital_utilization_pct !== undefined
      ? `${Number(trk.avg_capital_utilization_pct).toFixed(1)}%`
      : "-";
    return `
      <div class="bt-track-card ${cls}">
        <div class="kpi-head">
          <span class="kpi-title">${title}</span>
          <span class="badge ${cls === "hybrid" ? "accent" : "downgrade"}">成交 ${trk.executed_trades || 0} 笔 · 胜率 ${wr}</span>
        </div>
        <div class="kpi-main">${fmtMoney(trk.final_equity ?? initCap)} <span style="font-size:14px;">(${fmtPct(trk.total_return_pct)})</span></div>
        <div class="kpi-sub">
          <div>累计净盈亏：${fmtSignedMoney(trk.total_net_pnl ?? 0)} ｜ 最大回撤：<span class="neg">-${fmtNum(trk.max_drawdown_pct ?? 0, 2)}%</span> ｜ Calmar：${calmar}</div>
          <div>均资金利用率：${util} ｜ 占槽跳过：${trk.skipped_occupied_count || 0} ｜ 踏空跳过：${trk.skipped_untradable_count || 0}</div>
        </div>
      </div>
    `;
  };

  kpiEl.innerHTML =
    buildTrackKpi(`⭐ 固定 T+${shortH} 主轨（单槽位滚存复利）`, "short", trkShort) +
    buildTrackKpi("🚀 收盘版 Hybrid V2 次轨（单槽位滚存复利）", "hybrid", trkHybrid) +
    (curve.tracks.momentum_ride ? buildTrackKpi("⚡ 短线动量 MR（单槽位滚存复利）", "hybrid", trkMomentum) : "");

  renderPortfolioCurveSvg(trkHybrid, trkShort, initCap, shortH, curve.tracks.momentum_ride || null);

  const activeTrack =
    state.curveTrackKey === "fixed_short" ? trkShort : state.curveTrackKey === "momentum_ride" ? trkMomentum : trkHybrid;
  const trades = activeTrack.trades || [];
  if (!trades.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="empty-hint">当前轨道暂无单槽位复利成交记录</td></tr>';
    return;
  }

  tbody.innerHTML = trades
    .map((t) => {
      const exitLabel = formatExitReason(t.exit_reason);
      return `
        <tr>
          <td>${escHtml(t.as_of_date)}</td>
          <td><strong>${escHtml(t.symbol)}</strong> ${escHtml(t.stock_name)}</td>
          <td>${ratingBadge(t.final_rating)} ${umpBadge(t.ump_status)}</td>
          <td>${escHtml(t.entry_date)} / ${fmtNum(t.entry_price, 2)}</td>
          <td>${escHtml(t.exit_date)} / ${fmtNum(t.exit_price, 2)}</td>
          <td class="muted">${escHtml(exitLabel || "-")}</td>
          <td>${t.shares}股 / ${fmtNum(t.total_fees, 2)}元</td>
          <td>${fmtMoney(t.equity_before)} → <strong>${fmtMoney(t.equity_after)}</strong></td>
          <td>${fmtSignedMoney(t.net_pnl)} (${fmtPct(t.net_return_pct)})</td>
          <td>${fmtNum(t.capital_utilization_pct, 1)}%</td>
        </tr>`;
    })
    .join("");
}

/** 渲染按 UMP 状态 / 最终评级 / Prompt 哈希分组对比表 */
export function renderBacktestGroupTable() {
  const summary = state.backtestSummary;
  const tbody = document.querySelector("#bt-group-table tbody");
  if (!summary || !tbody) return;
  const groupObj = summary[state.backtestGroupKey] || {};
  const keys = Object.keys(groupObj);
  if (!keys.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="empty-hint">暂无分组统计数据</td></tr>';
    return;
  }
  tbody.innerHTML = keys
    .map((k) => {
      const displayKey = state.backtestGroupKey === "by_prompt_hash" ? k.slice(0, 16) : k;
      const cells = ["T+1", "T+2", "T+3", "T+5"]
        .map((h) => {
          const st = (groupObj[k] || {})[h] || {};
          if (!st.evaluated_count) return `<td class="muted">0/${st.total_records || 0} 待满期</td>`;
          return `<td>${st.win_rate_pct.toFixed(1)}% / ${fmtPct(st.avg_excess_return_pct)} <span class="muted">(${st.evaluated_count})</span></td>`;
        })
        .join("");
      return `<tr><td><strong>${escHtml(displayKey)}</strong></td>${cells}</tr>`;
    })
    .join("");
}

/** 渲染逐笔短线、Hybrid 或 Momentum Ride 回测核算明细表 */
export function renderBacktestRecordsTable(recordsData) {
  const data = recordsData || state.backtestRecordsData || {};
  const mode = state.backtestRecordsMode || "fixed";
  const isHybrid = mode === "hybrid";
  const isMomentum = mode === "momentum";
  const recs = isHybrid ? data.trend_ride_records || [] : isMomentum ? data.momentum_ride_records || [] : data.records || [];
  document.getElementById("bt-records-count").textContent = isHybrid
    ? `共 ${recs.length} 条 Hybrid 混合两段式追踪明细`
    : isMomentum
      ? `共 ${recs.length} 条 Momentum Ride 短线动量追踪明细`
      : `共 ${recs.length} 条短线扣费核算明细`;
  const tbody = document.querySelector("#bt-records-table tbody");
  if (!tbody) return;
  if (!recs.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="empty-hint">暂无历史推荐记录</td></tr>';
    return;
  }

  const statusMap = {
    evaluated: '<span class="badge pass">已核算</span>',
    pending_future_bars: '<span class="badge">待满期</span>',
    untradable_limit_up: '<span class="badge veto">一字涨停跳过</span>',
    skipped_open_gap: '<span class="badge downgrade">高开冷静跳过</span>',
    unaffordable_capital: '<span class="badge downgrade">超2万跳过</span>',
    missing_stock_bars: '<span class="badge downgrade">缺个股日线</span>',
    missing_benchmark_bars: '<span class="badge downgrade">缺基准日线</span>',
  };

  if (isHybrid || isMomentum) {
    tbody.innerHTML = recs
      .map((r) => {
        const exitReasonLabel = formatExitReason(r.exit_reason);
        const feeCell = r.planned_shares && r.total_fees !== null && r.total_fees !== undefined ? `${r.planned_shares}股 / ${Number(r.total_fees).toFixed(2)}元` : "-";
        const stageBadge = isMomentum
          ? '<span class="badge bull">动量追踪</span>'
          : r.phase2_activated ? '<span class="badge bull">阶段二·主升</span>' : '<span class="badge">阶段一·防守</span>';
        const modeTag = isMomentum ? '<span class="badge pass">Momentum</span>' : '<span class="badge accent">Hybrid</span>';
        const holdTxt = r.hold_days ? `持 ${r.hold_days} 日` : "-";
        const peakTxt = r.peak_gain_pct !== null && r.peak_gain_pct !== undefined ? `峰值 ${fmtPct(r.peak_gain_pct)}` : "-";
        return `<tr><td>${escHtml(r.as_of_date)}</td><td><strong>${escHtml(r.symbol)}</strong> ${escHtml(r.stock_name)}</td><td>${stageBadge} <span class="muted">${holdTxt}</span></td><td>${modeTag}</td><td title="${escHtml(r.exit_reason || r.note || "")}">${statusMap[r.status] || escHtml(r.status)} ${exitReasonLabel ? `<span class="muted">${escHtml(exitReasonLabel)}</span>` : ""}</td><td>${escHtml(r.entry_date || "-")} / ${r.entry_price ?? "-"}</td><td>${escHtml(r.exit_date || "-")} / ${r.exit_price ?? "-"}</td><td>${feeCell}</td><td>${fmtPct(r.stock_return_pct)}</td><td>${fmtPct(r.excess_return_pct)}</td><td>${peakTxt}</td></tr>`;
      })
      .join("");
    return;
  }

  tbody.innerHTML = recs
    .map((r) => {
      const exitReasonLabel = formatExitReason(r.exit_reason);
      const feeCell =
        r.planned_shares && r.total_fees !== null && r.total_fees !== undefined
          ? `${r.planned_shares}股 / ${Number(r.total_fees).toFixed(2)}元`
          : "-";
      return `
      <tr>
        <td>${escHtml(r.as_of_date)}</td>
        <td><strong>${escHtml(r.symbol)}</strong> ${escHtml(r.stock_name)}</td>
        <td>T+${r.horizon_days}</td>
        <td>${ratingBadge(r.final_rating)} ${umpBadge(r.ump_status)}</td>
        <td title="${escHtml(r.note || "")}">${statusMap[r.status] || escHtml(r.status)} ${exitReasonLabel ? `<span class="muted">${escHtml(exitReasonLabel)}</span>` : ""}</td>
        <td>${escHtml(r.entry_date || "-")} / ${r.entry_price ?? "-"}</td>
        <td>${escHtml(r.exit_date || "-")} / ${r.exit_price ?? "-"}</td>
        <td>${feeCell}</td>
        <td>${fmtPct(r.stock_return_pct)}</td>
        <td>${fmtPct(r.excess_return_pct)}</td>
        <td class="muted">${escHtml((r.prompt_hash || "").slice(0, 12))}</td>
      </tr>`;
    })
    .join("");
}
