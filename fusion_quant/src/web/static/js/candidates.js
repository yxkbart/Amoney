/* 市场情报总览、看板总览数据拉取与主线进攻池候选列表模块 */

import {
  escHtml, fetchJSON, fmtHeat, fmtMoney, fmtNum, fmtPct, fmtRatioPct, freqAppearanceBadge,
  hotBadge, isInWatchlist, mineYellowBadge, postJSON, ratingBadge, renderDataGateBadge,
  showBanner, state, syncWatchlistState, umpBadge,
} from "./core.js";
import { loadStockDetail } from "./stock_detail.js";

let _deps = {
  onStockCheckup: null,
  renderMarketRegime: null,
  renderBridgeStatus: null,
  renderSystemPanel: null,
  syncWorkbenchOverview: null,
  resumeRunningJob: null,
  loadMainlineTop15: null,
  renderMainlinePane: null,
  syncMainlineToolbarControls: null,
};

/** 注入跨模块渲染与体检回调，保持模块依赖严格无环 */
export function registerCandidatesDeps(deps = {}) {
  _deps = { ..._deps, ...deps };
}

/** 渲染市场主线 Top 15、同花顺热股/飙升榜与三级漏斗淘汰统计 */
export function renderMarketIntel(overview) {
  const badgesEl = document.getElementById("market-intel-badges");
  const summaryEl = document.getElementById("market-intel-summary");
  const conceptsEl = document.getElementById("hot-concepts-list");
  const hotEl = document.getElementById("hot-stocks-list");
  const skyEl = document.getElementById("skyrocket-stocks-list");
  const funnelEl = document.getElementById("funnel-stats-bar");
  const mineBtn = document.getElementById("btn-toggle-mine-rejected");
  const mineWrap = document.getElementById("mine-rejected-wrap");
  if (!conceptsEl) return;

  const top3Concepts = (overview.hot_concepts_top15 || []).slice(0, 3).map((c) => {
    const nm = typeof c === "string" ? c : c.name || c.concept_name || "";
    const ret =
      typeof c === "object" && c.ret_5d_pct !== undefined && c.ret_5d_pct !== null
        ? `(${Number(c.ret_5d_pct) >= 0 ? "+" : ""}${Number(c.ret_5d_pct).toFixed(1)}%)`
        : "";
    return `${nm}${ret}`;
  });
  const fsBrief = overview.funnel_stats || {};
  const funnelBriefTxt = fsBrief.universe_total
    ? `漏斗 ${fsBrief.universe_total}→S1:${fsBrief.stage1_passed ?? "-"}→扫雷:${fsBrief.stage3_passed_mine ?? "-"}→Top${fsBrief.top_n ?? "-"}`
    : "";
  if (summaryEl) {
    const parts = [];
    if (top3Concepts.length) parts.push(`领涨Top3：${top3Concepts.join(" · ")}`);
    if (funnelBriefTxt) parts.push(funnelBriefTxt);
    summaryEl.textContent = parts.join(" ｜ ");
  }

  const statusBadges = [
    overview.concept_fallback
      ? '<span class="badge downgrade">⚠️ 主线概念降级</span>'
      : '<span class="badge pass">主线概念正常</span>',
    overview.hot_list_fallback
      ? '<span class="badge downgrade">⚠️ 同花顺热榜降级</span>'
      : '<span class="badge pass">热榜/飙升正常</span>',
    overview.money_flow_fallback
      ? '<span class="badge downgrade">⚠️ 主力资金流降级</span>'
      : '<span class="badge pass">主力资金流正常</span>',
  ];
  if (state.selectedConcept) {
    statusBadges.push(`<span class="badge accent">当前过滤概念：${escHtml(state.selectedConcept)}</span>`);
  }
  badgesEl.innerHTML = statusBadges.join("");
  const clearBtn = document.getElementById("btn-clear-concept-filter");
  if (clearBtn) clearBtn.style.display = state.selectedConcept ? "inline-block" : "none";

  const mlConcepts = state.mainlineData?.status === "ok" && state.mainlineData.concepts?.length ? state.mainlineData.concepts : null;
  const concepts = mlConcepts || overview.hot_concepts_top15 || [];
  if (!concepts.length) {
    conceptsEl.innerHTML = '<span class="muted">暂无 Top 15 主线概念缓存（请点击右上角「🔄 刷新主线Top15×10」或运行在线跑批）</span>';
  } else {
    const srcLabels = { ths: "同花顺主源", east_fallback: "东财备选兜底", cache_fallback: "历史缓存兜底", empty: "成分股暂空" };
    conceptsEl.innerHTML = concepts
      .map((c, idx) => {
        const name = typeof c === "string" ? c : c.concept_name || c.name || "-";
        const ret = typeof c === "object" && c.ret_5d_pct != null
          ? `<span class="${Number(c.ret_5d_pct) >= 0 ? "pos" : "neg"}">${Number(c.ret_5d_pct) >= 0 ? "+" : ""}${Number(c.ret_5d_pct).toFixed(2)}%</span>` : "";
        const cntHtml = typeof c === "object" && c.top10_count != null ? `<span class="concept-pill-meta">${c.top10_count}只</span>` : "";
        const streak = typeof c === "object" ? Number(c.streak_days || 0) : 0;
        const app10 = typeof c === "object" ? Number(c.appear_10d || 0) : 0;
        const streakHtml = streak >= 2 ? `<span class="concept-pill-streak">连${streak}天</span>`
          : app10 >= 2 ? `<span class="concept-pill-streak">10日${app10}次</span>` : "";
        const src = typeof c === "object" ? String(c.source_status || "") : "";
        const fbMark = src === "east_fallback" || src === "cache_fallback" ? "⚡" : "";
        const tip = `点击直达【${name}】概念内 Top 10` + (typeof c === "object" && c.top10_count != null ? ` ｜ 入围${c.top10_count}只(过V2:${c.v2_qualified_count ?? 0})` : "") + (src ? ` ｜ ${srcLabels[src] || src}` : "");
        return `<button type="button" class="concept-pill ${state.selectedConcept === name ? "active" : ""}" data-concept="${escHtml(name)}" title="${escHtml(tip)}"><span class="rank-num">#${idx + 1}</span><span>${escHtml(name)}${fbMark}</span>${ret}${cntHtml}${streakHtml}</button>`;
      })
      .join("");
    conceptsEl.querySelectorAll(".concept-pill").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cname = btn.dataset.concept;
        if (state.mainlineData?.concepts?.length) {
          state.selectedConcept = cname;
          state.mainlineSubView = "concept";
          _deps.syncMainlineToolbarControls?.();
          renderMarketIntel(state.overview);
          await switchListMode("mainline", true);
        } else {
          state.selectedConcept = state.selectedConcept === cname ? "" : cname;
          renderMarketIntel(state.overview);
          if (state.lastCandidatesData) renderCandidateList(state.lastCandidatesData);
        }
      });
    });
  }

  const renderRankList = (el, arr, emptyTxt) => {
    if (!arr || !arr.length) {
      el.innerHTML = `<span class="muted">${emptyTxt}</span>`;
      return;
    }
    el.innerHTML = arr
      .map((it) => {
        const sym = String(it.symbol || "");
        const isDual = Boolean(it.is_dual_hot);
        const isAct = sym && sym === state.selectedSymbol ? "active" : "";
        const pctVal = it.pct_chg_1d !== null && it.pct_chg_1d !== undefined ? Number(it.pct_chg_1d) : null;
        const pctCls = pctVal === null ? "" : it.is_limit_up ? "is-limit-up" : pctVal >= 0 ? "pos" : "neg";
        const pctHtml = pctVal !== null
          ? `<span class="rank-pct ${pctCls}">${pctVal >= 0 ? "+" : ""}${pctVal.toFixed(1)}%</span>`
          : "";
        const tags = [];
        if (isDual) tags.push('<span class="rank-tag rank-tag-dual" title="同时登上同花顺热股榜与飙升榜">⚡双榜</span>');
        if (it.in_v2_top20) tags.push('<span class="rank-tag rank-tag-v2" title="已入围当日稳健 V2 Top20">V2</span>');
        if (it.in_burst_top20) tags.push('<span class="rank-tag rank-tag-burst" title="已入围当日爆发短线 Top20">爆发</span>');
        if (it.in_watchlist || isInWatchlist(sym)) tags.push('<span class="rank-tag rank-tag-wl" title="已在我的自选池">⭐</span>');
        const conceptNote = Array.isArray(it.matched_concepts) && it.matched_concepts.length
          ? ` ｜ 主线:${it.matched_concepts.join("/")}`
          : "";
        const priceNote = it.latest_close != null ? ` ｜ 收盘:${it.latest_close}` : "";
        const tip = `${it.name || sym} (${sym})${priceNote}${conceptNote} ｜ 单击秒看右侧缠论图，点🔍实时体检`;
        return `
        <button type="button" class="rank-pill ${isDual ? "is-dual-hot" : ""} ${isAct}" data-symbol="${escHtml(sym)}" data-date="${escHtml(it.as_of_date || "")}" title="${escHtml(tip)}">
          <span class="rank-num">#${it.rank ?? "-"}</span>
          <strong>${escHtml(it.name || sym || "-")}</strong>
          ${pctHtml}
          ${it.heat ? `<span class="muted" style="margin-left:0">${escHtml(fmtHeat(it.heat))}</span>` : ""}
          ${tags.join("")}
          <span class="rank-mini-checkup" data-checkup-symbol="${escHtml(sym)}" title="在线实时体检（盘口/估值/扫雷）">🔍</span>
        </button>`;
      })
      .join("");
    el.querySelectorAll(".rank-pill").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        const sym = btn.dataset.symbol;
        if (!sym) return;
        const checkBtn = ev.target.closest(".rank-mini-checkup");
        if (checkBtn) {
          ev.stopPropagation();
          const inp = document.getElementById("inp-checkup-symbol");
          if (inp) inp.value = sym;
          if (_deps.onStockCheckup) _deps.onStockCheckup(sym);
          return;
        }
        state.selectedSymbol = sym;
        document.querySelectorAll(".rank-pill.active").forEach((x) => x.classList.remove("active"));
        document.querySelectorAll(`.rank-pill[data-symbol="${sym}"]`).forEach((x) => x.classList.add("active"));
        loadStockDetail(sym, btn.dataset.date || state.selectedDate || "");
      });
    });
  };
  const hotArr = overview.hot_stocks_top10 || [];
  const skyArr = overview.skyrocket_stocks_top10 || [];
  const dualBadge = document.getElementById("hot-dual-resonance-badge");
  if (dualBadge) {
    const dualCnt = Number(overview.dual_hot_count || 0) || hotArr.filter((x) => x.is_dual_hot).length;
    if (dualCnt > 0) {
      dualBadge.style.display = "inline-flex";
      dualBadge.textContent = `⚡ 双榜共振 ${dualCnt} 只`;
    } else {
      dualBadge.style.display = "none";
    }
  }
  renderRankList(hotEl, hotArr, "暂无热股榜数据");
  renderRankList(skyEl, skyArr, "暂无飙升榜数据");

  const fs = overview.funnel_stats || {};
  if (!Object.keys(fs).length) {
    funnelEl.innerHTML = '<span class="muted">暂无三级漏斗统计（执行跑批后生成）</span>';
    mineBtn.style.display = "none";
    mineWrap.style.display = "none";
  } else {
    const rejectParts = [
      fs.stage1_board_rejected ? `板块:${fs.stage1_board_rejected}` : "",
      fs.stage1_st_rejected ? `ST:${fs.stage1_st_rejected}` : "",
      fs.stage1_price_rejected ? `超价:${fs.stage1_price_rejected}` : "",
      fs.stage1_amplitude_rejected ? `低振幅:${fs.stage1_amplitude_rejected}` : "",
      fs.stage1_turnover_rejected ? `低换手:${fs.stage1_turnover_rejected}` : "",
      fs.stage1_gain_rejected ? `无大阳:${fs.stage1_gain_rejected}` : "",
      fs.stage1_one_word_limit_up_rejected ? `一字板:${fs.stage1_one_word_limit_up_rejected}` : "",
      fs.stage1_v2_trend_rejected ? `V2门控:${fs.stage1_v2_trend_rejected}` : "",
    ].filter(Boolean);
    funnelEl.innerHTML = `
      <span class="funnel-step">全市场仓 <strong>${fs.universe_total ?? "-"}</strong></span>
      <span class="funnel-arrow">→</span>
      <span class="funnel-step warn" title="Stage 1 硬筛淘汰细分">S1淘汰 <strong>${fs.stage1_rejected ?? 0}</strong>${rejectParts.length ? ` (${escHtml(rejectParts.join(" / "))})` : ""}</span>
      <span class="funnel-arrow">→</span>
      <span class="funnel-step">S1通过 <strong>${fs.stage1_passed ?? "-"}</strong></span>
      <span class="funnel-arrow">→</span>
      <span class="funnel-step">S2入围 <strong>${fs.stage2_shortlist ?? "-"}</strong></span>
      <span class="funnel-arrow">→</span>
      <span class="funnel-step warn">S3扫雷拦截 <strong>${fs.stage3_mine_rejected ?? 0}</strong></span>
      <span class="funnel-arrow">→</span>
      <span class="funnel-step good">扫雷通过 <strong>${fs.stage3_passed_mine ?? "-"}</strong> → Top <strong>${fs.top_n ?? "-"}</strong></span>
    `;

    const mineRej = overview.mine_rejected_detail;
    const mineEntries = Array.isArray(mineRej)
      ? mineRej.map((x) => (typeof x === "string" ? x : `${x.symbol || ""} ${x.name || ""}：${x.reason || JSON.stringify(x)}`))
      : mineRej && typeof mineRej === "object"
        ? Object.entries(mineRej).map(([k, v]) => `${k}：${typeof v === "string" ? v : JSON.stringify(v)}`)
        : [];
    if (mineEntries.length) {
      mineBtn.style.display = "inline-block";
      mineBtn.textContent = `查看扫雷拦截明细 (${mineEntries.length})`;
      mineWrap.innerHTML = mineEntries.map((line) => `<div class="mine-hit-severe">⛔ ${escHtml(line)}</div>`).join("");
    } else {
      mineBtn.style.display = "none";
      mineWrap.style.display = "none";
    }
  }
}

/** 轻量独立刷新同花顺热股榜与飙升榜 Top 10（无需跑完整批处理） */
export async function handleRefreshHotLists() {
  const btn = document.getElementById("btn-refresh-hot-lists");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ 刷新热榜中...";
  }
  try {
    const dt = document.getElementById("sel-date")?.value || "";
    const data = await postJSON("/api/market-intel/refresh-hot", {
      as_of_date: dt || null,
      force_refresh: true,
      offline: false,
    });
    state.overview = {
      ...(state.overview || {}),
      hot_stocks_top10: data.hot_stocks_top10 || [],
      skyrocket_stocks_top10: data.skyrocket_stocks_top10 || [],
      dual_hot_count: Number(data.dual_hot_count || 0),
      hot_list_fallback: Boolean(data.hot_list_fallback),
    };
    renderMarketIntel(state.overview);
    const dualTxt = data.dual_hot_count ? `，双榜共振 ${data.dual_hot_count} 只` : "";
    showBanner(
      `已刷新最新同花顺热股榜(${(data.hot_stocks_top10 || []).length})与飙升榜(${(data.skyrocket_stocks_top10 || []).length})${dualTxt}（耗时 ${data.elapsed_sec ?? "-"}s）`,
      data.hot_list_fallback ? "warn" : "success"
    );
  } catch (err) {
    showBanner(`刷新热榜/飙升失败：${err.message}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🔥 刷新热榜/飙升";
    }
  }
}

/** 加载全局总览、数据门禁状态、大盘水位、Bridge 状态与日期选择器 */
export async function loadOverview() {
  const data = await fetchJSON("/api/overview");
  state.overview = data;

  const st = data.storage_summary || {};
  const sc = data.sqlite_counts || {};
  const up = data.universe_policy || {};
  const rk = data.small_cap_risk || {};
  const scopePart = up.scope_label ? ` ｜ 池：${up.scope_label}` : "";
  const fbFlags = [];
  if (data.concept_fallback) fbFlags.push("概念降级");
  if (data.hot_list_fallback) fbFlags.push("热榜降级");
  if (data.money_flow_fallback) fbFlags.push("资金流降级");
  const fbPart = fbFlags.length ? ` ｜ ⚠️${fbFlags.join("/")}` : "";
  document.getElementById("topbar-meta").textContent =
    `主板仓：${st.symbol_count || 0} 股（最新 ${st.max_date || "-"}）${scopePart} ｜ ` +
    `本金 ${fmtMoney(rk.account_capital || 20000)} 单票满仓(硬止损 ${(Number(rk.hard_stop_loss_pct || -0.05) * 100).toFixed(0)}%)${fbPart} ｜ ` +
    `SQLite 推荐：${sc.recommendations_total || 0} 条`;

  renderDataGateBadge(data.data_gate || {});
  if (data.market_regime && _deps.renderMarketRegime) {
    _deps.renderMarketRegime(data.market_regime);
  }
  if (_deps.renderBridgeStatus) {
    _deps.renderBridgeStatus(data.bridge_status || {});
  }
  if (_deps.syncWorkbenchOverview) {
    _deps.syncWorkbenchOverview(data);
  }
  renderMarketIntel(data);

  const runningJob = (data.active_jobs || []).find((j) => j.status === "running" || j.status === "queued");
  if (runningJob && !state.batchPollTimer && _deps.resumeRunningJob) {
    _deps.resumeRunningJob(runningJob);
  }

  const selDate = document.getElementById("sel-date");
  const dates = data.available_dates || [];
  const prevVal = selDate.value;
  selDate.innerHTML = dates.length
    ? dates.map((d) => `<option value="${escHtml(d)}">${escHtml(d)}</option>`).join("")
    : '<option value="">无可用日期</option>';
  if (prevVal && dates.includes(prevVal)) {
    selDate.value = prevVal;
  } else if (dates.length) {
    selDate.value = dates[0];
  }
  state.selectedDate = selDate.value;

  if (_deps.renderSystemPanel) {
    _deps.renderSystemPanel(data, data.latest_ai_summary || {});
  }
}

let _candReqSeq = 0;

/** 同步左侧四宫格切换按钮（稳健V2 / 爆发短线 / 概念主线 / 我的自选）的唯一高亮态 */
function syncListModeTabs() {
  const activeView = state.listMode === "watchlist" ? "watchlist"
    : state.listMode === "mainline" ? "mainline"
      : (state.candidatePool === "burst_swing" ? "burst_swing" : "v2_trend");
  document.querySelectorAll("#list-mode-tabs .pane-mode-btn").forEach((b) => {
    const viewKey = b.dataset.listView || b.dataset.listMode;
    b.classList.toggle("active", viewKey === activeView);
  });
}

/** 按当前筛选条件拉取当日候选池列表 */
export async function loadCandidates() {
  const reqSeq = ++_candReqSeq;
  const dt = document.getElementById("sel-date").value;
  const ump = document.getElementById("sel-ump").value;
  const rating = document.getElementById("sel-rating").value;
  const effPool = state.candidatePool === "burst_swing" ? "burst_swing" : "v2_trend";
  const params = new URLSearchParams({ pool: effPool });
  if (dt) params.set("as_of_date", dt);
  if (ump && ump !== "all") params.set("ump_status", ump);
  if (rating && rating !== "all") params.set("final_rating", rating);

  let data;
  try {
    data = await fetchJSON(`/api/candidates?${params.toString()}`);
  } catch (err) {
    if (reqSeq !== _candReqSeq) return;
    showBanner(`加载候选池失败：${err.message}`, "error");
    const listEl = state.listMode === "candidates" ? document.getElementById("candidate-list") : null;
    if (listEl) listEl.innerHTML = `<div class="empty-hint">加载候选池失败：${escHtml(err.message)}</div>`;
    return;
  }
  if (reqSeq !== _candReqSeq) return;
  state.lastCandidatesData = data;
  syncListModeTabs();
  if (state.listMode === "candidates") await renderCandidateList(data, dt);
}

/** 切换左侧四宫格视图：稳健 V2 Top20 / 爆发短线 Top20 / 概念主线 Top10 / 我的自选 */
export async function switchListMode(mode, autoSelect = true, skipDataLoad = false) {
  if (mode === "v2_trend" || mode === "burst_swing") {
    state.candidatePool = mode;
    state.listMode = "candidates";
  } else {
    state.listMode = mode === "watchlist" ? "watchlist" : mode === "mainline" ? "mainline" : "candidates";
  }
  syncListModeTabs();
  const showById = (id, cond) => { const el = document.getElementById(id); if (el) el.style.display = cond ? "flex" : "none"; };
  showById("watchlist-add-form", state.listMode === "watchlist");
  showById("mainline-toolbar", state.listMode === "mainline");

  if (state.listMode === "watchlist") {
    if (!skipDataLoad) await loadWatchlist(autoSelect);
  } else if (state.listMode === "mainline") {
    if (skipDataLoad) return;
    if (!state.mainlineData && _deps.loadMainlineTop15) await _deps.loadMainlineTop15(document.getElementById("sel-date")?.value || "", autoSelect);
    else { _deps.syncMainlineToolbarControls?.(); if (_deps.renderMainlinePane) await _deps.renderMainlinePane(autoSelect); }
  } else {
    if (state.selectedConcept) { state.selectedConcept = ""; if (state.overview) renderMarketIntel(state.overview); }
    if (skipDataLoad) return;
    const samePool = state.lastCandidatesData && (state.lastCandidatesData.pool || "v2_trend") === (state.candidatePool || "v2_trend");
    if (samePool) await renderCandidateList(state.lastCandidatesData);
    else await loadCandidates();
  }
}

/** 切换候选池轨道（统一复用四宫格视图切换入口） */
export async function switchCandidatePool(pool = "v2_trend") {
  return switchListMode(pool === "burst_swing" ? "burst_swing" : "v2_trend", true);
}

/** 拉取 SQLite 我的自选列表并刷新角标与全页收藏态 */
export async function loadWatchlist(autoSelectFirst = false) {
  const data = await fetchJSON("/api/watchlist");
  syncWatchlistState(data);
  if (state.listMode === "watchlist") {
    await renderWatchlist(data, autoSelectFirst);
  }
}

/** 一键切换单只股票的自选状态（供 Top 20 卡片与详情页联动复用） */
export async function toggleWatchlistSymbol(symbol, name = "", note = "") {
  const sym = String(symbol || "").trim();
  if (!sym) return;
  const existed = isInWatchlist(sym);
  try {
    const data = existed
      ? await fetchJSON(`/api/watchlist/${encodeURIComponent(sym)}`, { method: "DELETE" })
      : await postJSON("/api/watchlist", { symbol: sym, name: String(name || "").trim(), note: String(note || "").trim() });
    syncWatchlistState(data);
    if (state.listMode === "watchlist") {
      await renderWatchlist(data, state.selectedSymbol === sym);
    }
    const addedSym = data.added_symbol || sym;
    const addedName = data.added_name && data.added_name !== addedSym ? data.added_name : name;
    showBanner(
      existed
        ? `已从我的自选移出：${sym}${name ? ` ${name}` : ""}`
        : `已独立加入我的自选：${addedName ? `${addedName} (${addedSym})` : addedSym}`,
      existed ? "info" : "success"
    );
  } catch (err) {
    showBanner(`${existed ? "移出自选" : "加入自选"}失败：${err.message}`, "error");
  }
}

/** 渲染左侧我的自选列表并联动右侧离线缠论图与详情 */
export async function renderWatchlist(data, autoSelectFirst = false) {
  const items = (data && data.items) || [];
  const countBadge = document.getElementById("candidates-count-badge");
  if (countBadge) {
    countBadge.textContent = `⭐ 我的自选：${items.length} 只（点击查看离线缠论图与详细体检）`;
  }

  const listEl = document.getElementById("candidate-list");
  if (!listEl) return;
  if (!items.length) {
    listEl.innerHTML = '<div class="empty-hint">自选池为空，可在上方输入代码添加强势股</div>';
    return;
  }

  listEl.innerHTML = items
    .map((item) => {
      const isAct = item.symbol === state.selectedSymbol ? "active" : "";
      const biasTxt =
        item.bias_ma5_pct !== null && item.bias_ma5_pct !== undefined
          ? `MA5乖离 ${item.bias_ma5_pct > 0 ? "+" : ""}${Number(item.bias_ma5_pct).toFixed(1)}%`
          : "MA5乖离 -";
      const biasWarnCls = Number(item.bias_ma5_pct || 0) > 12 ? "downgrade" : "";
      const aiChartBadge = item.has_ai_chart
        ? '<span class="badge pass">AI标注图</span>'
        : item.has_cached_chart
          ? '<span class="badge">离线图</span>'
          : "";
      const posBadge = item.planned_shares
        ? `<span class="badge ${item.low_utilization_warning ? "downgrade" : "accent"}">满仓 ${item.planned_shares}股(${fmtRatioPct(item.capital_utilization_pct, 0)})</span>`
        : "";
      const aiRatingTxt =
        item.llm_rating && item.final_rating && item.llm_rating !== item.final_rating
          ? `${item.llm_rating} → ${item.final_rating}`
          : item.final_rating || "";
      const aiBadges = item.has_ai_decision
        ? `${ratingBadge(aiRatingTxt)}${umpBadge(item.ump_status)}`
        : "";
      const displayName = item.name && item.name !== item.symbol ? item.name : item.symbol;
      const showCodeSuffix = item.name && item.name !== item.symbol;
      return `
        <div class="cand-item wl-item ${isAct}" data-symbol="${escHtml(item.symbol)}" data-date="${escHtml(item.as_of_date || "")}">
          <div class="cand-row-top">
            <div>
              <span class="cand-name">#${item.rank || "-"} ${escHtml(displayName)}</span>
              ${showCodeSuffix ? `<span class="cand-code">${escHtml(item.symbol)}</span>` : ""}
            </div>
            <div style="display:flex; align-items:center; gap:6px;">
              <span><strong>${item.latest_close ?? "-"}</strong> ${item.pct_chg_1d !== null && item.pct_chg_1d !== undefined ? fmtPct(item.pct_chg_1d) : ""}</span>
              <button type="button" class="btn-wl-del" data-del-symbol="${escHtml(item.symbol)}" title="移出自选">×</button>
            </div>
          </div>
          ${item.note ? `<div class="wl-note">${escHtml(item.note)}</div>` : ""}
          <div class="cand-row-tags" style="align-items:center; justify-content:space-between;">
            <div style="display:flex; flex-wrap:wrap; gap:5px;">
              ${aiChartBadge}
              ${aiBadges}
              ${posBadge}
              <span class="badge ${biasWarnCls}">${escHtml(biasTxt)}</span>
            </div>
            <button type="button" class="btn-tiny btn-wl-checkup" data-check-symbol="${escHtml(item.symbol)}" title="在线刷新实时盘口、估值与通达信扫雷">🔍体检</button>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".wl-item").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target.closest(".btn-wl-del") || ev.target.closest(".btn-wl-checkup")) return;
      state.selectedSymbol = el.dataset.symbol;
      listEl.querySelectorAll(".cand-item").forEach((x) => x.classList.remove("active"));
      el.classList.add("active");
      loadStockDetail(el.dataset.symbol, el.dataset.date);
    });
  });

  listEl.querySelectorAll(".btn-wl-checkup").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const sym = btn.dataset.checkSymbol;
      if (!sym) return;
      const inp = document.getElementById("inp-checkup-symbol");
      if (inp) inp.value = sym;
      if (_deps.onStockCheckup) _deps.onStockCheckup(sym);
    });
  });

  listEl.querySelectorAll(".btn-wl-del").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const sym = btn.dataset.delSymbol;
      if (!sym) return;
      await handleRemoveWatchlist(sym);
    });
  });

  if (autoSelectFirst) {
    const firstItem = items.find((x) => x.symbol === state.selectedSymbol) || items[0];
    if (firstItem) {
      state.selectedSymbol = firstItem.symbol;
      const firstEl = listEl.querySelector(`.wl-item[data-symbol="${firstItem.symbol}"]`);
      if (firstEl) firstEl.classList.add("active");
      await loadStockDetail(firstItem.symbol, firstItem.as_of_date || "");
    }
  }
}

/** 处理表单新增自选股 */
export async function handleAddWatchlist(ev) {
  ev.preventDefault();
  const symInp = document.getElementById("inp-wl-symbol");
  const noteInp = document.getElementById("inp-wl-note");
  const symbol = (symInp?.value || "").trim();
  if (!symbol) return;
  try {
    const data = await postJSON("/api/watchlist", {
      symbol,
      note: (noteInp?.value || "").trim(),
    });
    if (symInp) symInp.value = "";
    if (noteInp) noteInp.value = "";
    syncWatchlistState(data);
    state.selectedSymbol = data.added_symbol || state.selectedSymbol;
    await renderWatchlist(data, true);
    const addedSym = data.added_symbol || symbol;
    const addedName = data.added_name && data.added_name !== addedSym ? data.added_name : "";
    showBanner(`已加入自选：${addedName ? `${addedName} (${addedSym})` : addedSym}`, "success");
  } catch (err) {
    showBanner(`加入自选失败：${err.message}`, "error");
  }
}

/** 处理移出单只自选股 */
export async function handleRemoveWatchlist(symbol) {
  try {
    const data = await fetchJSON(`/api/watchlist/${encodeURIComponent(symbol)}`, { method: "DELETE" });
    syncWatchlistState(data);
    await renderWatchlist(data, state.selectedSymbol === symbol);
    showBanner(`已从自选移出：${symbol}`, "info");
  } catch (err) {
    showBanner(`移出自选失败：${err.message}`, "error");
  }
}

/** 渲染左侧主线进攻池候选列表并联动右侧个股详情 */
export async function renderCandidateList(data, fallbackDate = "") {
  const dt = fallbackDate || document.getElementById("sel-date").value;
  const rawItems = data.items || [];
  let items = state.selectedConcept
    ? rawItems.filter(
        (it) =>
          it.main_concept === state.selectedConcept ||
          (Array.isArray(it.matched_concepts) && it.matched_concepts.includes(state.selectedConcept))
      )
    : rawItems;
  if (state.onlyRecurring) {
    items = items.filter((it) => Number(it.appear_10d || 0) >= 2);
  }
  if (state.onlyLowBias) {
    items = items.filter(
      (it) => it.bias_ma5_pct !== null && it.bias_ma5_pct !== undefined && Number(it.bias_ma5_pct) <= 8.0
    );
  }

  const filterNotes = [];
  if (state.selectedConcept) filterNotes.push(`概念:${state.selectedConcept}`);
  if (state.onlyRecurring) filterNotes.push("10日≥2次");
  if (state.onlyLowBias) filterNotes.push("MA5乖离≤8%");
  const poolLabel = data.pool === "burst_swing" ? "⚡爆发短线池" : "🛡️V2稳健池";
  document.getElementById("candidates-count-badge").textContent = filterNotes.length
    ? `${poolLabel}：${items.length}/${data.count}（已过滤：${filterNotes.join(" · ")}）`
    : `${poolLabel}：${data.count}（来源：${data.source}）`;

  const listEl = document.getElementById("candidate-list");
  if (!items.length) {
    listEl.innerHTML = `<div class="empty-hint">当前条件下无${data.pool === "burst_swing" ? "短线爆发" : "主板主线"}候选股</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((item) => {
      const isAct = item.symbol === state.selectedSymbol ? "active" : "";
      const isBurst = item.strategy_track === "burst_swing" || data.pool === "burst_swing";
      const ratingTxt = item.llm_rating && item.final_rating && item.llm_rating !== item.final_rating ? `${item.llm_rating} → ${item.final_rating}` : item.final_rating || "仅量化初筛";
      const conceptBadge = item.main_concept && item.main_concept !== "非Top15主线" && item.main_concept !== "-" ? `<span class="badge accent">${escHtml(item.main_concept)}</span>` : `<span class="badge">非Top15主线</span>`;
      const trackBadge = isBurst ? `<span class="badge bull">⚡爆发短线</span>` : "";
      const lowUtilBadge = item.low_utilization_warning
        ? `<span class="badge downgrade" title="单手占用资金偏高，利用率低于 75%">⚠️半仓警戒 ${fmtRatioPct(item.capital_utilization_pct, 0)}</span>`
        : `<span class="badge pass">${isBurst ? "⚡单笔满仓" : "满仓"} ${item.planned_shares || 0}股(${fmtRatioPct(item.capital_utilization_pct, 0)})</span>`;
      const biasVal = item.bias_ma5_pct;
      const biasCap = isBurst ? 16 : 8;
      const biasBadge = biasVal !== null && biasVal !== undefined ? `<span class="badge ${Number(biasVal) > biasCap ? "downgrade" : "pass"}" title="MA5乖离率（门控≤${biasCap}%）">乖离 ${Number(biasVal) > 0 ? "+" : ""}${Number(biasVal).toFixed(1)}%</span>` : "";
      const latestTurn = item.latest_turnover !== null && item.latest_turnover !== undefined ? Number(item.latest_turnover) : null;
      const turnCap = isBurst ? 0.28 : 0.14;
      const turnWarnBadge = latestTurn !== null && latestTurn > turnCap ? `<span class="badge downgrade" title="当日换手超门控${turnCap * 100}%上限">⚠️高换手 ${fmtRatioPct(latestTurn, 1)}</span>` : "";
      const inWl = isInWatchlist(item.symbol);
      const conceptLabel = item.main_concept && item.main_concept !== "非Top15主线" && item.main_concept !== "-" ? ` · ${item.main_concept}` : "";
      const autoNote = `${isBurst ? "爆发" : "Top20"} #${item.rank || "-"}${conceptLabel}`;

      return `<div class="cand-item ${isAct}" data-symbol="${escHtml(item.symbol)}" data-date="${escHtml(item.as_of_date || "")}" data-track="${escHtml(item.strategy_track || data.pool || "")}">
          <div class="cand-row-top">
            <div><span class="cand-name">#${item.rank || "-"} ${escHtml(item.name)}</span> <span class="cand-code">${escHtml(item.symbol)}</span> ${freqAppearanceBadge(item)}</div>
            <div style="display:flex; align-items:center; gap:6px;">
              <span><strong>${item.latest_close ?? "-"}</strong> ${item.pct_chg_1d !== null && item.pct_chg_1d !== undefined ? fmtPct(item.pct_chg_1d) : ""}</span>
              <button type="button" class="btn-wl-star ${inWl ? "active" : ""}" data-wl-toggle-sym="${escHtml(item.symbol)}" data-wl-name="${escHtml(item.name || "")}" data-wl-note="${escHtml(autoNote)}" title="${inWl ? "移出我的自选" : "独立加入我的自选"}">${inWl ? "★ 已自选" : "☆ 自选"}</button>
            </div>
          </div>
          <div class="cand-row-mid"><span>综合分 ${item.final_score ?? "-"} ｜ RPS20/60 ${fmtNum(item.rps_20, 0)}/${fmtNum(item.rps_60, 0)}</span><span>当日换手 ${fmtRatioPct(item.latest_turnover ?? item.avg_turnover_5d, 1)} ｜ 振幅 ${fmtRatioPct(item.avg_amplitude_20d, 1)}</span></div>
          <div class="cand-row-tags">${trackBadge}${conceptBadge}${hotBadge(item)}${biasBadge}${turnWarnBadge}${mineYellowBadge(item)}${lowUtilBadge}${ratingBadge(ratingTxt)}${umpBadge(item.ump_status)}</div>
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".cand-item").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target.closest(".btn-wl-star")) return;
      state.selectedSymbol = el.dataset.symbol;
      listEl.querySelectorAll(".cand-item").forEach((x) => x.classList.remove("active"));
      el.classList.add("active");
      loadStockDetail(el.dataset.symbol, el.dataset.date, el.dataset.track || state.candidatePool);
    });
  });

  listEl.querySelectorAll(".btn-wl-star").forEach((btn) => {
    btn.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      btn.disabled = true;
      try { await toggleWatchlistSymbol(btn.dataset.wlToggleSym, btn.dataset.wlName, btn.dataset.wlNote); }
      finally { btn.disabled = false; }
    });
  });

  const firstItem = items.find((x) => x.symbol === state.selectedSymbol) || items[0];
  if (firstItem) {
    state.selectedSymbol = firstItem.symbol;
    const firstEl = listEl.querySelector(`.cand-item[data-symbol="${firstItem.symbol}"]`);
    if (firstEl) firstEl.classList.add("active");
    try {
      await loadStockDetail(firstItem.symbol, firstItem.as_of_date || dt, firstItem.strategy_track || state.candidatePool);
    } catch (err) {
      showBanner(`加载个股详情失败：${err.message}`, "error");
    }
  }
}
