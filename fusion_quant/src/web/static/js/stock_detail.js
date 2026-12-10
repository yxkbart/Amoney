/* 个股详情视图、离线缠论图嵌入、T+1 执行计划卡、缠论快速建议、扫雷明细与决策卡片模块 */

import {
  ENTRY_MODE_LABELS,
  escHtml,
  fetchJSON,
  fmtNum,
  fmtPct,
  fmtRatioPct,
  fmtYuanCompact,
  hotBadge,
  isInWatchlist,
  ratingBadge,
  state,
  umpBadge,
} from "./core.js";

/** 加载并渲染单只股票的完整量化、缠论与 AI 决策详情 */
export async function loadStockDetail(symbol, asOfDate, strategyTrack = "") {
  const params = new URLSearchParams();
  if (asOfDate) params.set("as_of_date", asOfDate);
  if (strategyTrack) params.set("strategy_track", strategyTrack);
  const data = await fetchJSON(`/api/stocks/${encodeURIComponent(symbol)}?${params.toString()}`);
  renderStockDetailView(data, false);
}

/** 渲染个股标题、离线缠论 HTML 图 iframe 与下方决策卡片 */
export function renderStockDetailView(data, isLiveCheckup = false) {
  const conceptTag = data.main_concept ? `【${data.main_concept}】` : "";
  document.getElementById("detail-title").textContent =
    `${data.symbol} ${data.name} ${conceptTag}` + (isLiveCheckup ? "（实时体检）" : "");
  const provPart = data.provider_used ? ` ｜ 来源 ${data.provider_used}` : "";
  const isBurstTrack = data.strategy_track === "burst_swing" || data.strategy_version === "burst_swing";
  const scoreLbl = isBurstTrack ? "⚡短线爆发综合分" : data.strategy_version === "v1_legacy" ? "V1激进综合分" : "V2趋势综合分";
  document.getElementById("detail-sub").textContent =
    `评估日 ${data.as_of_date || "-"} ｜ 收盘 ${data.latest_close ?? "-"} ｜ ${scoreLbl} ${data.quant_score ?? "-"}${provPart}`;

  const wlBtn = document.getElementById("btn-detail-watchlist");
  if (wlBtn && data.symbol) {
    const inWl = isInWatchlist(data.symbol);
    const autoNote = data.main_concept && data.main_concept !== "-" ? `主线:${data.main_concept}` : "";
    state.detailStockMeta = { symbol: data.symbol, name: data.name || "", note: autoNote };
    wlBtn.dataset.wlToggleSym = data.symbol;
    wlBtn.classList.toggle("active", inWl);
    wlBtn.textContent = inWl ? "★ 已在自选" : "☆ 加入自选";
    wlBtn.title = inWl ? `点击将 ${data.symbol} 移出我的自选` : `点击将 ${data.symbol} 独立加入我的自选`;
    wlBtn.style.display = "inline-flex";
  }

  const iframe = document.getElementById("czsc-chart-frame");
  const placeholder = document.getElementById("chart-placeholder");
  const openBtn = document.getElementById("btn-open-chart");
  if (data.chart_url) {
    const sep = data.chart_url.includes("?") ? "&" : "?";
    const bustUrl = isLiveCheckup ? `${data.chart_url}${sep}t=${Date.now()}` : `${data.chart_url}${sep}v=3`;
    iframe.src = bustUrl;
    iframe.style.display = "block";
    placeholder.style.display = "none";
    openBtn.href = data.chart_url;
    openBtn.style.display = "inline-block";
  } else {
    iframe.style.display = "none";
    placeholder.style.display = "block";
    openBtn.style.display = "none";
  }

  renderDecisionCard(data, isLiveCheckup);
}

/** 渲染 2 万元单票满仓 T+1 机械执行计划卡片 */
export function renderT1PlanCard(t1Plan, posPlan) {
  if (!t1Plan) return "";
  const modeLabel = ENTRY_MODE_LABELS[t1Plan.entry_mode] || t1Plan.entry_mode;
  const isWatch = t1Plan.entry_mode === "watch_only" || Number(t1Plan.position_ratio) === 0;
  const utilPct = Number(t1Plan.capital_utilization_pct || 0);
  const lowUtilWarn = !isWatch && utilPct > 0 && utilPct < 0.75;
  const modeCls = isWatch ? "downgrade" : "bull";

  return `
    <div class="sub-box" style="margin-bottom:12px; border:1px solid rgba(56,189,248,0.35);">
      <h4 style="display:flex; justify-content:space-between; align-items:center;">
        <span>⚡ T+1 盘前/分时机械执行计划（2 万元单票满仓纪律）</span>
        <span>
          <span class="badge ${modeCls}">${escHtml(modeLabel)}</span>
          <span class="badge ${isWatch ? "veto" : "pass"}">${isWatch ? "空仓 0%" : "单票满仓 100%"}</span>
          ${lowUtilWarn ? `<span class="badge downgrade">⚠️半仓警戒 ${(utilPct * 100).toFixed(1)}%</span>` : ""}
        </span>
      </h4>
      <div class="levels-grid" style="margin-top:8px;">
        <div class="metric-box"><div class="metric-label">计划买入股数 / 手数</div><div class="metric-val">${t1Plan.planned_shares} 股 (${Math.floor((t1Plan.planned_shares || 0) / 100)} 手)</div></div>
        <div class="metric-box"><div class="metric-label">资金利用率 / 保本涨幅</div><div class="metric-val" style="font-size:14px">${(utilPct * 100).toFixed(1)}% / ${posPlan ? fmtRatioPct(posPlan.roundtrip_breakeven_pct, 3) : "-"}</div></div>
        <div class="metric-box"><div class="metric-label">阶段一硬止损价 (-5%)</div><div class="metric-val" style="color:#fb7185">${t1Plan.hard_stop_price ?? "-"}</div></div>
        <div class="metric-box"><div class="metric-label">时间止损上限</div><div class="metric-val">${t1Plan.time_stop_days ?? 3} 个交易日</div></div>
      </div>
      <div style="font-size:13px; line-height:1.65; margin-top:6px;">
        <div><strong>✅ 介入触发条件：</strong>${escHtml(t1Plan.trigger_condition || "-")}</div>
        <div><strong>⛔ 放弃否定条件：</strong>${escHtml(t1Plan.invalid_condition || "-")}</div>
        <div><strong>🛡️ 退出纪律（固定T+3 / HybridV2 / Momentum Ride）：</strong>${escHtml(t1Plan.trailing_stop_rule || "-")}</div>
      </div>
    </div>
  `;
}

/** 渲染单周期 czsc==1.0.2 分型/笔/中枢结构摘要 */
export function renderCzscPeriodSummary(label, rep) {
  if (!rep || !rep.ok) {
    return `<div class="muted">${escHtml(label)}：暂缺或 K 线不足</div>`;
  }
  const biDir = rep.latest_bi_direction === "up" ? "向上笔" : rep.latest_bi_direction === "down" ? "向下笔" : "-";
  const biChg =
    rep.latest_bi_change_pct !== null && rep.latest_bi_change_pct !== undefined
      ? `(${Number(rep.latest_bi_change_pct) >= 0 ? "+" : ""}${Number(rep.latest_bi_change_pct).toFixed(1)}%)`
      : "";
  const zss = rep.zhongshu || [];
  const lastZs = zss.length ? zss[zss.length - 1] : null;
  const zsRangeTxt = lastZs
    ? `ZD=${fmtNum(lastZs.zd, 2)} ~ ZG=${fmtNum(lastZs.zg, 2)} (${escHtml(lastZs.start_date || "")}~${escHtml(lastZs.end_date || "")})`
    : "无有效中枢";
  const pbi = rep.pending_bi || null;
  const pbiTxt = pbi
    ? ` ｜ 延伸笔：${pbi.direction === "up" ? "向上" : "向下"}(${fmtNum(pbi.start_price, 2)}→${fmtNum(pbi.end_price, 2)})`
    : "";
  const fzs = rep.forming_zhongshu || null;
  const fzsTxt = fzs ? ` ｜ 雏形：${fmtNum(fzs.zd, 2)}~${fmtNum(fzs.zg, 2)}` : "";
  const flags = [];
  if (rep.potential_third_buy) flags.push('<span class="badge pass">潜在三买</span>');
  if (rep.potential_second_buy) flags.push('<span class="badge pass">潜在二买</span>');
  if (rep.bottom_divergence) flags.push('<span class="badge accent">底背驰</span>');
  if (rep.top_divergence) flags.push('<span class="badge veto">顶背驰</span>');
  if (rep.is_recent_bottom_fx) flags.push('<span class="badge pass">近期底分型</span>');
  const sigTxt = (rep.signals || []).length ? (rep.signals || []).join("、") : "无额外信号";

  return `
    <div style="margin-bottom:6px; font-size:12px; line-height:1.6;">
      <div>
        <strong>${escHtml(label)}（分:${fmtNum(rep.score, 1)}）：</strong>
        分型 ${rep.fx_count ?? 0} / 笔 ${rep.bi_count ?? 0} / 中枢 ${rep.zs_count ?? 0}
        ｜ 最新分型：<strong>${escHtml(rep.latest_fx_mark || "-")}</strong>(${escHtml(rep.latest_fx_date || "-")})
        ｜ 最新笔：${escHtml(biDir)}${escHtml(biChg)}${escHtml(pbiTxt)}
      </div>
      <div>
        中枢状态：<strong>${escHtml(rep.zs_position_label || "-")}</strong> ｜ 最新中枢区间：${zsRangeTxt}${escHtml(fzsTxt)}
      </div>
      <div style="margin-top:3px;">
        ${flags.join(" ")} <span class="muted" style="margin-left:0">信号：${escHtml(sigTxt)}</span>
      </div>
    </div>
  `;
}

/** 渲染缠论买卖点与红/绿/橙三线锚点速览卡片 */
export function renderChanAdviceQuickBox(data) {
  const adv = data.chan_advice || {};
  const kl = data.key_price_levels || {};
  const bsPoints = ((data.czsc || {}).daily || {}).bs_points || [];
  if (!adv.buy_plan && !adv.reduce_plan && !kl.stop_loss && !bsPoints.length) {
    return "";
  }
  const isConfirmed = adv.source === "confirmed" || kl.source === "confirmed";
  const buyPx = adv.buy_price ?? kl.support;
  const redPx = adv.reduce_price ?? kl.resistance;
  const slPx = adv.stop_loss_price ?? kl.stop_loss;
  const supLbl = kl.support_label ? `(${kl.support_label})` : "";
  const resLbl = kl.resistance_label ? `(${kl.resistance_label})` : "";
  const slLbl = kl.stop_loss_label ? `(${kl.stop_loss_label})` : "";

  const bsHtml = bsPoints.length
    ? `<div class="bs-pill-row"><span class="muted" style="margin-left:0;font-weight:600;">近期缠论买卖点（悬停看理由）：</span>` +
      bsPoints
        .slice(-6)
        .map((bp) => {
          const cls = bp.kind === "buy" ? "pass" : bp.kind === "sell" ? "veto" : "accent";
          return `<span class="badge ${cls}" title="${escHtml(bp.reason || "")}"><strong>${escHtml(bp.label || bp.code)}</strong> ${escHtml(bp.date)} (${fmtNum(bp.price, 2)})</span>`;
        })
        .join("") +
      `</div>`
    : "";

  return `
    <div class="chan-advice-box">
      <div class="chan-advice-head">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:7px;">
          <strong style="color:#f8fafc; font-size:13px;">📐 缠论买卖点与三线锚点速览（与图上红/绿/橙线严格同步）</strong>
          <span class="badge ${isConfirmed ? "accent" : ""}">${escHtml(adv.source_label || kl.source_label || "缠论自动参考")}</span>
          ${adv.phase ? `<span class="badge">${escHtml(adv.phase)}</span>` : ""}
        </div>
        ${adv.action_bias ? `<span class="badge downgrade">${escHtml(adv.action_bias)}</span>` : ""}
      </div>
      <div class="chan-advice-grid">
        <div class="chan-advice-col">
          <div class="chan-advice-col-head">
            <span class="chan-px-buy">▲ 参考支撑/买点${escHtml(supLbl)}</span>
            <span class="chan-px-buy">${buyPx !== undefined && buyPx !== null ? `${fmtNum(buyPx, 2)} 元` : "-"}</span>
          </div>
          <p>${escHtml(adv.buy_plan || "-")}</p>
        </div>
        <div class="chan-advice-col">
          <div class="chan-advice-col-head">
            <span class="chan-px-red">▼ 参考压力/减仓${escHtml(resLbl)}</span>
            <span class="chan-px-red">${redPx !== undefined && redPx !== null ? `${fmtNum(redPx, 2)} 元` : "-"}</span>
          </div>
          <p>${escHtml(adv.reduce_plan || "-")}</p>
        </div>
        <div class="chan-advice-col">
          <div class="chan-advice-col-head">
            <span class="chan-px-sl">■ 止损硬线${escHtml(slLbl)}</span>
            <span class="chan-px-sl">${slPx !== undefined && slPx !== null ? `${fmtNum(slPx, 2)} 元` : "-"}</span>
          </div>
          <p>${escHtml(adv.stop_loss_rule || "-")}</p>
        </div>
      </div>
      ${bsHtml}
    </div>
  `;
}

/** 渲染通达信扫雷命中条款明细块 */
export function renderMineDetailsBlock(mine, mineText) {
  const severeHits = Array.isArray(mine.severe_hits) ? mine.severe_hits : [];
  const riskItems = Array.isArray(mine.risk_items) ? mine.risk_items : [];
  const severeHtml = severeHits
    .map((s) => `<div class="mine-hit-severe">🔴 致命/高危：${escHtml(typeof s === "string" ? s : JSON.stringify(s))}</div>`)
    .join("");
  const itemsHtml = riskItems
    .slice(0, 8)
    .map((it) => {
      if (typeof it === "string") {
        return `<div class="mine-hit-warn">⚠️ ${escHtml(it)}</div>`;
      }
      const cat = [it.f_type, it.s_type, it.t_type].filter(Boolean).join(" / ");
      const reason = it.reason || it.desc || it.content || "";
      const sc = it.score !== undefined && it.score !== null ? ` [分:${it.score}]` : "";
      return `<div class="mine-hit-warn">⚠️ <strong>${escHtml(cat || "预警项")}</strong>${escHtml(sc)}：${escHtml(reason || "-")}</div>`;
    })
    .join("");
  const emptyMsg =
    !severeHtml && !itemsHtml
      ? `<div class="muted" style="margin-left:0; margin-top:4px;">${mine.status === "ok" ? "✅ 通达信排雷未命中高危或一般风险条款。" : `排雷状态：${escHtml(mine.status || "未核查")}${mine.note ? "（" + escHtml(mine.note) + "）" : ""}`}</div>`
      : "";
  const extraCountNote =
    riskItems.length > 8 ? `<div class="muted" style="margin-left:0;">... 其余 ${riskItems.length - 8} 条低权重风险项已折叠</div>` : "";
  return `
    <div class="sub-box">
      <h4>通达信扫雷详情（${escHtml(mineText)} · 命中 ${mine.risk_count ?? riskItems.length} 项）</h4>
      <div class="mine-hit-list">${severeHtml}${itemsHtml}${extraCountNote}${emptyMsg}</div>
    </div>
  `;
}

/** 渲染完整的个股量化因子、Fuyao 实时盘口、CYQ、多周期缠论、扫雷与 AI/UMP 决策卡片 */
export function renderDecisionCard(data, isLiveCheckup = false) {
  const badgesEl = document.getElementById("decision-badges");
  const bodyEl = document.getElementById("decision-body");
  const ai = data.ai_decision;
  const factors = data.factors || {};
  const cyq = factors.cyq || {};
  const cz = data.czsc || {};
  const czDaily = cz.daily || {};
  const czSec = cz.secondary || null;
  const czResonance = cz.resonance_signals || [];
  const scores = data.scores || {};
  const mine = data.mine_clearance || {};
  const pos = data.position_plan || factors.position_plan || {};
  const val = data.valuation || null;
  const snap = data.price_snapshot || null;
  const anomaly = data.anomaly_analysis || null;
  const fin = data.financial || null;

  const lowUtilHtml = pos.low_utilization_warning ? `<span class="badge downgrade">⚠️半仓警戒 &lt;75%</span>` : "";
  const mineTier = data.mine_risk_tier || mine.risk_tier || "unknown";
  const mineText =
    mine.score !== null && mine.score !== undefined
      ? mineTier === "red_veto" || mine.has_high_risk
        ? `${mine.score} 分（🔴红牌高危）`
        : mineTier === "yellow_warn" || Number(mine.score) < 70
          ? `${mine.score} 分（🟨黄牌警示）`
          : `${mine.score} 分（🟢安全）`
      : mine.status === "ok"
        ? "100 分（🟢安全）"
        : `${mine.status || "待核"}`;

  const hotSummaryBadge = hotBadge({
    hot_rank: data.hot_rank ?? factors.hot_rank,
    skyrocket_rank: data.skyrocket_rank ?? factors.skyrocket_rank,
    hot_rank_change: data.hot_rank_change ?? factors.hot_rank_change,
    is_skyrocket: data.is_skyrocket ?? factors.is_skyrocket,
    hot_bonus_score: data.hot_bonus_score ?? factors.hot_bonus_score,
  });
  const hotBonusNum = Number(data.hot_bonus_score ?? factors.hot_bonus_score ?? 0);
  const hotLineHtml = hotSummaryBadge
    ? `${hotSummaryBadge} <span class="muted">(人气共振 +${hotBonusNum.toFixed(1)}分)</span>`
    : '<span class="muted">未入今日热股/飙升Top30</span>';

  const matchedConcepts = data.matched_concepts || factors.matched_concepts || [];
  const conceptBadgesHtml = matchedConcepts.length
    ? matchedConcepts.map((c) => `<span class="badge accent">${escHtml(c)}</span>`).join(" ")
    : `<span class="badge">${escHtml(data.main_concept || factors.main_concept || "非Top15主线")}</span>`;

  const isBurstTrack = data.strategy_track === "burst_swing" || data.strategy_version === "burst_swing";
  const biasMa5 = factors.bias_ma5_pct;
  const biasCap = isBurstTrack ? 16 : 8;
  const biasMa5Html =
    biasMa5 !== null && biasMa5 !== undefined
      ? `${fmtPct(biasMa5)}${Number(biasMa5) > biasCap ? ` <span class="badge downgrade">超${isBurstTrack ? "爆发" : "V2"}线&gt;${biasCap}%</span>` : ""}`
      : "-";
  const v2GateHtml = isBurstTrack
    ? '<span class="badge bull">⚡BURST_SWING 短线爆发轨</span>'
    : data.v2_trend_qualified === false
      ? `<span class="badge downgrade" title="${escHtml((data.v2_reject_reasons || []).join("；"))}">⚠️未过V2门控(${(data.v2_reject_reasons || []).length})</span>`
      : data.v2_trend_qualified === true
        ? '<span class="badge pass">✅V2门控通过</span>'
        : "";
  const bullMaFlag = data.bull_ma_aligned ?? factors.bull_ma_aligned;
  const bullMaTxt = bullMaFlag === true ? '<span class="badge pass">多头主升</span>' : bullMaFlag === false ? '<span class="badge">非多头</span>' : "-";

  const inflow3d = data.main_net_inflow_3d ?? factors.main_net_inflow_3d;
  const inflowDaily = Array.isArray(data.main_net_inflow_daily_3d) ? data.main_net_inflow_daily_3d : [];
  const inflowDailyHtml = inflowDaily.length
    ? inflowDaily.map((v, idx) => `<span class="badge">D-${inflowDaily.length - 1 - idx}: ${fmtYuanCompact(v)}</span>`).join("")
    : `<span class="muted" style="margin-left:0">${inflow3d ? "仅汇总值可用" : "无主力资金流明细（可能处于资金流降级态）"}</span>`;

  const medAmtYi =
    data.median_amount_20d_yi !== null && data.median_amount_20d_yi !== undefined
      ? `${Number(data.median_amount_20d_yi).toFixed(2)}亿`
      : factors.median_amount_20d
        ? `${(Number(factors.median_amount_20d) / 1e8).toFixed(2)}亿`
        : "-";

  const newHighBadges = [
    factors.hit_high_60d ? '<span class="badge bull">创60日新高</span>' : "",
    !factors.hit_high_60d && factors.hit_high_20d ? '<span class="badge accent">创20日新高</span>' : "",
  ]
    .filter(Boolean)
    .join(" ");

  let valSnapHtml = "";
  if (val || snap || anomaly) {
    const valItems = val
      ? `
        <div class="kv-item"><span class="kv-k">PE (TTM)</span><span class="kv-v">${fmtNum(val.pe_ttm, 2)}</span></div>
        <div class="kv-item"><span class="kv-k">PE (MRQ)</span><span class="kv-v">${fmtNum(val.pe_mrq, 2)}</span></div>
        <div class="kv-item"><span class="kv-k">PB (MRQ)</span><span class="kv-v">${fmtNum(val.pb_mrq, 2)}</span></div>
        <div class="kv-item"><span class="kv-k">PS (TTM)</span><span class="kv-v">${fmtNum(val.ps_ttm, 2)}</span></div>
        <div class="kv-item"><span class="kv-k">PCF (TTM)</span><span class="kv-v">${fmtNum(val.pcf_ttm, 2)}</span></div>`
      : "";
    let snapItems = "";
    if (snap) {
      // 优先读取 Fuyao 实时盘口标准键名，向下兼容旧字段；值为 0 时正常渲染，仅空值/NaN 展示 "-"
      const pickSnapNum = (...vals) =>
        vals.find((v) => v !== null && v !== undefined && v !== "" && !Number.isNaN(Number(v)));
      const snapOpen = pickSnapNum(snap.open_price, snap.open);
      const snapHigh = pickSnapNum(snap.high_price, snap.high);
      const snapLow = pickSnapNum(snap.low_price, snap.low);
      const snapTurnover = pickSnapNum(snap.turnover, snap.amount);
      snapItems = `
        <div class="kv-item"><span class="kv-k">实时最新价</span><span class="kv-v">${fmtNum(snap.last_price, 2)} (${fmtPct(snap.price_change_ratio_pct)})</span></div>
        <div class="kv-item"><span class="kv-k">开 / 高 / 低</span><span class="kv-v">${fmtNum(snapOpen, 2)} / ${fmtNum(snapHigh, 2)} / ${fmtNum(snapLow, 2)}</span></div>
        <div class="kv-item"><span class="kv-k">实时成交额</span><span class="kv-v">${fmtYuanCompact(snapTurnover, false)}</span></div>`;
    }
    const anomalyLine = anomaly
      ? `<div style="margin-top:8px; font-size:12px; color:#cbd5e1;"><strong>⚡ Fuyao 当日异动：</strong><span class="badge hot">${escHtml(anomaly.tag_name || "异动")}</span> ${(anomaly.keyword_list || []).map((k) => `<span class="badge">${escHtml(k)}</span>`).join(" ")} <span style="margin-left:4px;">${escHtml(anomaly.analysis_content || "")}</span></div>`
      : "";
    valSnapHtml = `
      <div class="sub-box" style="margin-bottom:12px;">
        <h4>Fuyao 估值快照 · 实时盘口与当日异动</h4>
        <div class="kv-list">${valItems}${snapItems}</div>
        ${anomalyLine}
      </div>
    `;
  }

  let finHtml = "";
  if (fin && (fin.report || fin.roe_deduct_pct !== undefined || fin.revenue_yoy_pct !== undefined)) {
    const repLabel = fin.report_label || fin.report || "最新报告期";
    const finTierBadge = fin.is_loss || fin.is_negative_gross_margin
      ? '<span class="badge veto">🔴 财报亏损/负毛利预警</span>'
      : fin.deduct_water_warning || fin.high_debt_low_liquidity
        ? '<span class="badge downgrade">⚠️ 财务质量预警</span>'
        : fin.financial_tier === "strong"
          ? '<span class="badge pass">🟢 财报稳健</span>'
          : '<span class="badge">财报中性</span>';
    const flagsHtml = Array.isArray(fin.risk_flags) && fin.risk_flags.length
      ? `<div style="margin-top:7px; font-size:12px;">${fin.risk_flags.map((f) => `<span class="badge veto" style="margin-right:4px;">⚠️ ${escHtml(f)}</span>`).join("")}</div>`
      : '<div class="muted" style="margin-left:0; margin-top:6px;">✅ 未命中亏损、负毛利、扣非水分或严重偿债预警</div>';
    finHtml = `
      <div class="sub-box" style="margin-bottom:12px;">
        <h4 style="display:flex; justify-content:space-between; align-items:center;">
          <span>📊 最新已披露财报核心指标（${escHtml(repLabel)}）</span>
          <span>${finTierBadge}</span>
        </h4>
        <div class="kv-list">
          <div class="kv-item"><span class="kv-k">营收同比</span><span class="kv-v">${fmtPct(fin.revenue_yoy_pct)}</span></div>
          <div class="kv-item"><span class="kv-k">归母净利同比</span><span class="kv-v">${fmtPct(fin.net_profit_yoy_pct)}</span></div>
          <div class="kv-item"><span class="kv-k">扣非 ROE / 加权 ROE</span><span class="kv-v">${fin.roe_deduct_pct !== null && fin.roe_deduct_pct !== undefined ? `${fmtNum(fin.roe_deduct_pct, 2)}%` : "-"} / ${fin.roe_weighted_pct !== null && fin.roe_weighted_pct !== undefined ? `${fmtNum(fin.roe_weighted_pct, 2)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">毛利率 / 净利率</span><span class="kv-v">${fin.gross_margin_pct !== null && fin.gross_margin_pct !== undefined ? `${fmtNum(fin.gross_margin_pct, 2)}%` : "-"} / ${fin.net_margin_pct !== null && fin.net_margin_pct !== undefined ? `${fmtNum(fin.net_margin_pct, 2)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">资产负债率</span><span class="kv-v">${fin.debt_to_asset_pct !== null && fin.debt_to_asset_pct !== undefined ? `${fmtNum(fin.debt_to_asset_pct, 2)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">流动 / 速动比率</span><span class="kv-v">${fmtNum(fin.current_ratio, 2)} / ${fmtNum(fin.quick_ratio, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">净利现金含量</span><span class="kv-v">${fin.net_profit_cash_content_pct !== null && fin.net_profit_cash_content_pct !== undefined ? `${fmtNum(fin.net_profit_cash_content_pct, 1)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">经营现金流 / 营收</span><span class="kv-v">${fin.ocf_to_revenue_pct !== null && fin.ocf_to_revenue_pct !== undefined ? `${fmtNum(fin.ocf_to_revenue_pct, 2)}%` : "-"}</span></div>
        </div>
        ${flagsHtml}
      </div>
    `;
  }

  const sp = data.staged_position || null;
  const sizingSummary = sp
    ? sp.mode === "single_shot" && !sp.fallback_single_shot
      ? `<span class="badge bull">⚡单笔满仓 ${sp.initial_shares}股 (止损¥${sp.trial_stop_loss_price})</span>`
      : sp.can_split
        ? `<span class="badge pass">🎯两段试错 ${sp.initial_shares}+${sp.addon_shares}股</span>`
        : `<span class="badge downgrade">⚠️1手单笔 ${sp.initial_shares}股</span>`
    : "";
  const factorRadarBlock = `
    ${renderChanAdviceQuickBox(data)}
    <div class="levels-grid">
      <div class="metric-box"><div class="metric-label">${isBurstTrack ? "BURST四维分 (爆发/量流/缠论/CYQ)" : "V2四维分 (趋势35/控盘30/缠论20/CYQ15)"}</div><div class="metric-val" style="font-size:13px">${scores.momentum_gene_score ?? factors.momentum_gene_score ?? "-"} / ${scores.flow_resonance_score ?? factors.flow_resonance_score ?? "-"} / ${scores.czsc_score ?? "-"} / ${scores.cyq_score ?? cyq.cyq_score ?? "-"}</div></div>
      <div class="metric-box"><div class="metric-label">主线概念 / RPS20·RPS60</div><div class="metric-val" style="font-size:14px">${escHtml(data.main_concept || factors.main_concept || "-")} / ${fmtNum(data.rps_20 ?? factors.rps_20, 0)}·${fmtNum(data.rps_60 ?? factors.rps_60, 0)} ${v2GateHtml}</div></div>
      <div class="metric-box"><div class="metric-label">同花顺热榜 / 飙升共振</div><div class="metric-val" style="font-size:13px">${hotLineHtml}</div></div>
      <div class="metric-box"><div class="metric-label">2万可买手数 / 资金利用率</div><div class="metric-val" style="font-size:14px">${pos.shares || 0}股(${pos.lots || 0}手) · ${fmtRatioPct(pos.capital_utilization_pct, 1)} ${lowUtilHtml} ${sizingSummary}</div></div>
    </div>
    ${valSnapHtml}
    ${finHtml}
    <div class="detail-section-grid">
      <div class="sub-box">
        <h4>${isBurstTrack ? "BURST 短线爆发控盘 · 量价与资金流（上涨守MA5/Momentum Ride）" : "V2趋势控盘 · 量价与主力 3 日资金流"}</h4>
        <div class="kv-list">
          <div class="kv-item"><span class="kv-k">RPS20 / RPS60 / 均线</span><span class="kv-v">${fmtNum(data.rps_20 ?? factors.rps_20, 1)} / ${fmtNum(data.rps_60 ?? factors.rps_60, 1)} ${bullMaTxt}</span></div>
          <div class="kv-item"><span class="kv-k">MA5 乖离 / 距20日高点</span><span class="kv-v">${biasMa5Html} / ${fmtPct(data.dd_from_20h_pct ?? factors.dd_from_20h_pct)}</span></div>
          <div class="kv-item"><span class="kv-k">20日均振幅 / 最大涨幅</span><span class="kv-v">${fmtRatioPct(factors.avg_amplitude_20d)} / ${fmtRatioPct(data.max_gain_20d ?? factors.max_gain_20d)}</span></div>
          <div class="kv-item"><span class="kv-k">5日均换手 / 当日换手</span><span class="kv-v">${fmtRatioPct(factors.avg_turnover_5d)} / ${fmtRatioPct(factors.latest_turnover)}</span></div>
          <div class="kv-item"><span class="kv-k">5/20量比 / 当日量比</span><span class="kv-v">${fmtNum(factors.vol_ratio_5_20, 2)} / ${fmtNum(factors.vol_ratio_today, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">收盘强度 / 20日中位额</span><span class="kv-v">${fmtNum(factors.close_strength, 2)} / ${medAmtYi}</span></div>
          <div class="kv-item"><span class="kv-k">20日涨停 / 大阳</span><span class="kv-v">${factors.limit_up_count_20d ?? 0} / ${factors.big_yang_count_20d ?? 0} ${newHighBadges}</span></div>
          <div class="kv-item"><span class="kv-k">近 3 日主力净流入</span><span class="kv-v">${inflow3d !== null && inflow3d !== undefined && Number(inflow3d) !== 0 ? fmtYuanCompact(inflow3d) : '<span class="muted">0 / 降级</span>'}</span></div>
        </div>
        <div class="flow-pill-row">${inflowDailyHtml}</div>
        <div style="margin-top:7px; font-size:12px;"><span class="muted" style="margin-left:0;">命中概念：</span>${conceptBadgesHtml}</div>
        <div style="margin-top:5px; font-size:12px;"><span class="muted" style="margin-left:0;">进攻标签：</span><strong>${escHtml((factors.hit_tags || factors.hit_strategy_labels || []).join("、") || "-")}</strong></div>
      </div>
      <div class="sub-box">
        <h4>210 日 CYQ 完整筹码分布与波动归一化</h4>
        <div class="kv-list">
          <div class="kv-item"><span class="kv-k">获利盘比例</span><span class="kv-v">${cyq.profit_ratio_pct !== undefined && cyq.profit_ratio_pct !== null ? `${fmtNum(cyq.profit_ratio_pct, 1)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">平均持仓成本</span><span class="kv-v">${fmtNum(cyq.avg_cost, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">现价偏离成本</span><span class="kv-v">${fmtPct(cyq.price_to_avg_cost_pct)}</span></div>
          <div class="kv-item"><span class="kv-k">CYQ 突破锁仓分</span><span class="kv-v">${fmtNum(cyq.cyq_score ?? scores.cyq_score, 1)}</span></div>
          <div class="kv-item"><span class="kv-k">90% 筹码区间</span><span class="kv-v">${fmtNum(cyq.cost_90_low, 2)} ~ ${fmtNum(cyq.cost_90_high, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">90% 集中度</span><span class="kv-v">${cyq.concentration_90_pct !== undefined && cyq.concentration_90_pct !== null ? `${fmtNum(cyq.concentration_90_pct, 2)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">70% 筹码区间</span><span class="kv-v">${fmtNum(cyq.cost_70_low, 2)} ~ ${fmtNum(cyq.cost_70_high, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">70% 集中度</span><span class="kv-v">${cyq.concentration_70_pct !== undefined && cyq.concentration_70_pct !== null ? `${fmtNum(cyq.concentration_70_pct, 2)}%` : "-"}</span></div>
          <div class="kv-item"><span class="kv-k">近 20 日 ATR20</span><span class="kv-v">${fmtRatioPct(cyq.atr20_pct ?? factors.atr20_pct, 2)}</span></div>
          <div class="kv-item"><span class="kv-k">ATR5/ATR20 收缩比</span><span class="kv-v">${factors.atr_ratio_5_20 !== undefined && factors.atr_ratio_5_20 !== null ? `${fmtNum(factors.atr_ratio_5_20, 2)}x` : "-"}${factors.atr5_pct_rank_60d !== undefined && factors.atr5_pct_rank_60d !== null ? ` (60日分位 ${fmtNum(factors.atr5_pct_rank_60d, 1)}%)` : ""}${factors.is_atr_contraction ? ' <span class="badge pass">ATR收缩蓄势</span>' : ""}</span></div>
          <div class="kv-item"><span class="kv-k">归一化集中度 norm</span><span class="kv-v">${fmtNum(cyq.norm_concentration, 3)}${cyq.used_volume_fallback ? ' <span class="badge">量估算</span>' : ""}</span></div>
        </div>
      </div>
    </div>
    <div class="detail-section-grid">
      <div class="sub-box">
        <h4>多周期 czsc==1.0.2 缠论结构与共振（综合分 ${fmtNum(cz.czsc_score ?? scores.czsc_score, 1)}）</h4>
        <div style="margin-bottom:6px;">
          ${czResonance.length ? czResonance.map((s) => `<span class="badge pass">✨ ${escHtml(s)}</span>`).join(" ") : '<span class="muted" style="margin-left:0;">暂无跨周期共振标签</span>'}
        </div>
        ${renderCzscPeriodSummary("日线主周期 (D)", czDaily)}
        ${renderCzscPeriodSummary(`辅助共振周期 (${cz.secondary_freq || "W"})`, czSec)}
      </div>
      ${renderMineDetailsBlock(mine, mineText)}
    </div>
  `;

  if (!ai) {
    badgesEl.innerHTML = [
      isLiveCheckup ? `<span class="badge pass">Fuyao 实时体检</span>` : '<span class="badge">仅 Phase 2 雷达初选</span>',
      pos.low_utilization_warning ? '<span class="badge downgrade">⚠️半仓警戒</span>' : "",
    ].join("");
    bodyEl.innerHTML = `
      ${factorRadarBlock}
      <div class="empty-hint">该标的尚未写入 AI 深度研判与 T+1 执行计划，可运行 Phase 3 AI 研判或 Bridge 导入生成完整 T+1 执行卡片。</div>
    `;
    return;
  }

  const dash = ai.dashboard || {};
  const kl = dash.key_levels || {};
  const t1Plan = dash.t1_plan || null;
  const umpReasons = ai.ump_reasons || [];

  badgesEl.innerHTML = [
    isLiveCheckup ? `<span class="badge pass">实时体检</span>` : "",
    ratingBadge(`最终评级：${ai.final_rating}`),
    ai.llm_rating !== ai.final_rating ? `<span class="badge">原LLM：${escHtml(ai.llm_rating)}</span>` : "",
    umpBadge(ai.ump_status),
    `<span class="badge accent">AI分：${ai.ai_score}</span>`,
    ai.is_mock ? '<span class="badge">Mock演练</span>' : "",
  ].join("");

  const umpDetailHtml = umpReasons.length
    ? umpReasons
        .map(
          (h) => `<div>• <strong>[${escHtml(h.action).toUpperCase()}] ${escHtml(h.rule_name)}</strong>：${escHtml(h.reason)}</div>`
        )
        .join("")
    : "<div>短线三类接盘陷阱审查通过，未触发爆量派发/主力背离流出/扫雷解禁拦截。</div>";

  const checklistHtml = (dash.action_checklist || [])
    .map((c) => {
      const cls = c.status === "pass" ? "pass" : c.status === "fail" ? "veto" : "downgrade";
      return `<div class="checklist-item"><span class="badge ${cls}">${escHtml(c.status).toUpperCase()}</span><strong>${escHtml(c.item)}</strong>：<span>${escHtml(c.detail)}</span></div>`;
    })
    .join("");

  bodyEl.innerHTML = `
    ${factorRadarBlock}
    ${renderT1PlanCard(t1Plan, pos)}
    <div class="conclusion-box"><strong>核心进攻结论：</strong>${escHtml(dash.core_conclusion || "-")}</div>
    <div class="ump-box ${escHtml(ai.ump_status)}">
      <strong>UMP 短线陷阱裁判（${escHtml(ai.ump_status)}）：</strong>
      ${umpDetailHtml}
    </div>
    <div class="levels-grid">
      <div class="metric-box"><div class="metric-label">参考支撑位</div><div class="metric-val">${kl.support_price ?? "-"}</div></div>
      <div class="metric-box"><div class="metric-label">参考压力位</div><div class="metric-val">${kl.resistance_price ?? "-"}</div></div>
      <div class="metric-box"><div class="metric-label">机械硬止损位</div><div class="metric-val" style="color:#fb7185">${kl.stop_loss_price ?? "-"}</div></div>
    </div>
    <div class="two-col-grid">
      <div class="sub-box">
        <h4>主线催化与右侧结构优势</h4>
        <ul>${(dash.catalysts || []).map((x) => `<li>${escHtml(x)}</li>`).join("")}</ul>
      </div>
      <div class="sub-box">
        <h4>短线陷阱警报与否决点</h4>
        <ul>${(dash.risk_alerts || []).map((x) => `<li>${escHtml(x)}</li>`).join("")}</ul>
      </div>
    </div>
    <div class="sub-box" style="margin-bottom:10px;">
      <h4>出击前机械核对清单</h4>
      ${checklistHtml || '<span class="muted">无</span>'}
    </div>
    <div class="sub-box">
      <h4>合规资讯摘要（状态：${escHtml(ai.news_status)}，有效 ${ai.news_count} 条）</h4>
      <div style="font-size:13px">${escHtml(dash.news_digest || "-")}</div>
    </div>
    <div class="meta-foot">
      <span>模型：${escHtml(ai.model_name)}</span>
      <span>模板版本：${escHtml(ai.prompt_version)}</span>
      <span>模板哈希：${escHtml((ai.prompt_hash || "").slice(0, 16))}</span>
      <span>落库时间：${escHtml(ai.created_at)}</span>
    </div>
  `;
}
