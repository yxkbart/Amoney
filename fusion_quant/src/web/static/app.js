/* 2 万元主板小资金进攻雷达原生 ES Module 薄入口：装配跨模块无环回调、绑定事件并启动看板 */

import { checkHealth, postJSON, showBanner, state, switchTab } from "./js/core.js";
import { handleRefreshMarket, handleTradeSubmit, loadPortfolio, registerPortfolioDeps, renderMarketRegime, switchPortfolioTab } from "./js/portfolio.js";
import { renderStockDetailView } from "./js/stock_detail.js";
import { handleExportFocusAIReview, handleRefreshFocusPlan, loadFocusPlan, registerFocusPlanDeps } from "./js/focus_plan.js";
import { handleAddWatchlist, handleRefreshHotLists, loadCandidates, loadOverview, loadWatchlist, registerCandidatesDeps, renderCandidateList, renderMarketIntel, switchListMode, toggleWatchlistSymbol } from "./js/candidates.js";
import { loadBacktest, renderBacktestGroupTable, renderBacktestRecordsTable, renderPortfolioCurveSection } from "./js/backtest.js";
import { handleScanIntradaySurge, handleScanLimitUp, loadLimitUpBacktest, loadLimitUpRadar, registerLimitUpDeps, renderIntradaySurge, renderLimitUpBacktest } from "./js/limitup.js";
import {
  handleBackfillTop20, handleRefreshMainline, loadMainlineBacktest, loadMainlineTop15, loadSystemJobs,
  loadTop20Backtest, registerTop20BacktestDeps, renderMainlineBacktestGroupTable, renderMainlinePane,
  renderSystemPanel, renderTop20GroupTable, syncMainlineToolbarControls,
} from "./js/system.js";
import {
  handleBridgeImport, handleCleanup, handleCopyAntigravityPrompt, handleCopyPendingPack,
  handleCustomBatchSubmit, handlePostmarketApiRun, handlePostmarketBridgeStep1, handleRunAI,
  handleRunBatch, handleStockCheckup, handleViewPendingPack, registerPostmarketDeps,
  renderBridgeStatus, setJobButtonsDisabled, startBatchPolling, startDecisionsAutoProbe,
  switchPostmarketMode, syncWorkbenchOverview,
} from "./js/postmarket.js";

const on = (id, ev, fn) => document.getElementById(id)?.addEventListener(ev, fn);
const toggleDisplay = (id, openVal = "block") => {
  const el = document.getElementById(id);
  if (el) el.style.display = el.style.display === "none" ? openVal : "none";
};
const bindSubTabs = (selector, onSelect) => {
  const btns = document.querySelectorAll(selector);
  btns.forEach((btn) => btn.addEventListener("click", () => {
    btns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    onSelect(btn);
  }));
};
const reloadAllBacktest = () => Promise.all([loadBacktest(), loadTop20Backtest(), loadMainlineBacktest()]);

/** 统一装配跨模块回调（严格遵循 DAG 无环结构） */
function wireModuleDeps() {
  registerPortfolioDeps({ onStockCheckup: handleStockCheckup });
  registerFocusPlanDeps({ onStockCheckup: handleStockCheckup });
  registerLimitUpDeps({ onStockCheckup: handleStockCheckup });
  registerTop20BacktestDeps({
    onStockCheckup: handleStockCheckup,
    onRefreshCandidates: loadCandidates,
    onToggleWatchlist: toggleWatchlistSymbol,
    onRenderMarketIntel: renderMarketIntel,
    onRefreshOverview: loadOverview,
    onQuickAddWatchlist: async (symbol, name, note) => {
      try {
        await postJSON("/api/watchlist", { symbol, name, note });
        await loadWatchlist(false);
        showBanner(`已加入我的自选：${symbol} ${name}`, "success");
      } catch (err) {
        showBanner(`加入自选失败：${err.message}`, "error");
      }
    },
  });
  registerPostmarketDeps({
    onStockCheckupResult: (data) => renderStockDetailView(data, true),
    refreshOverviewOnly: loadOverview,
    refreshLimitUp: loadLimitUpRadar,
    refreshAfterJob: async () => { await loadOverview(); await loadWatchlist(false); await loadFocusPlan(); await loadCandidates(); await loadMainlineTop15(); await reloadAllBacktest(); },
  });
  registerCandidatesDeps({
    onStockCheckup: handleStockCheckup, renderMarketRegime, renderBridgeStatus, renderSystemPanel,
    syncWorkbenchOverview, loadMainlineTop15, renderMainlinePane, syncMainlineToolbarControls,
    resumeRunningJob: (job) => {
      setJobButtonsDisabled(true);
      state.activeBatchJobId = job.job_id;
      showBanner(`检测到正在运行的后台任务 (${job.job_id})：${job.stage} (${job.progress_pct}%)`, "info", job.progress_pct, job.logs);
      startBatchPolling(job.job_id);
    },
  });
}

/** 绑定看板全部静态交互事件 */
function initEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
    if (btn.dataset.tab === "limitup") loadLimitUpRadar();
    if (btn.dataset.tab === "backtest") reloadAllBacktest();
    if (btn.dataset.tab === "system") loadSystemJobs();
  }));

  // 双模盘后操作台与打板观察雷达
  document.querySelectorAll("#pm-mode-tabs .pm-mode-tab").forEach((b) => b.addEventListener("click", () => switchPostmarketMode(b.dataset.pmMode)));
  on("btn-pm-bridge-step1", "click", handlePostmarketBridgeStep1);
  on("btn-pm-copy-prompt", "click", handleCopyAntigravityPrompt);
  on("btn-pm-bridge-step3", "click", () => handleBridgeImport(true));
  on("btn-pm-api-run", "click", handlePostmarketApiRun);
  on("btn-scan-limitup", "click", handleScanLimitUp);
  on("btn-scan-intraday-surge", "click", handleScanIntradaySurge);
  bindSubTabs("#surge-mode-tabs .sub-tab", (btn) => { state.intradaySurgeView = btn.dataset.surgeView || "surge"; renderIntradaySurge(state.intradaySurgeData); });
  on("btn-toggle-lu-vetoed", "click", () => toggleDisplay("lu-vetoed-wrap", "block"));
  on("btn-toggle-lu-wf", "click", () => toggleDisplay("lu-bt-wf-table-wrap", "block"));
  on("chk-lu-calm-gap", "change", (ev) => { state.limitUpUseCalmGap = Boolean(ev.target.checked); loadLimitUpBacktest(); });
  bindSubTabs("#lu-bt-horizon-tabs .sub-tab", (btn) => { state.limitUpBacktestHorizon = btn.dataset.luHorizon; renderLimitUpBacktest(state.limitUpBacktestData); });

  // 顶部工具条、自定义跑批抽屉与 Bridge 抽屉
  on("btn-checkup", "click", () => handleStockCheckup());
  on("inp-checkup-symbol", "keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); handleStockCheckup(); } });
  on("btn-refresh-market", "click", handleRefreshMarket);
  on("btn-cleanup", "click", handleCleanup);
  on("btn-run-batch", "click", () => handleRunBatch(null));
  on("btn-close-banner", "click", () => { document.getElementById("action-banner").style.display = "none"; });

  const batchDrawer = document.getElementById("batch-config-drawer");
  const aiBridgeDrawer = document.getElementById("ai-bridge-drawer");
  on("btn-toggle-batch-cfg", "click", () => { const show = batchDrawer.style.display === "none"; batchDrawer.style.display = show ? "block" : "none"; if (show) aiBridgeDrawer.style.display = "none"; });
  on("btn-close-batch-cfg", "click", () => { batchDrawer.style.display = "none"; });
  batchDrawer?.addEventListener("submit", handleCustomBatchSubmit);
  on("btn-toggle-ai-bridge", "click", () => { const show = aiBridgeDrawer.style.display === "none"; aiBridgeDrawer.style.display = show ? "block" : "none"; if (show) batchDrawer.style.display = "none"; });
  on("btn-close-ai-bridge", "click", () => { aiBridgeDrawer.style.display = "none"; });
  on("ai-run-form", "submit", handleRunAI);
  on("btn-view-pack", "click", handleViewPendingPack);
  on("btn-copy-pack", "click", handleCopyPendingPack);
  on("btn-bridge-import-local", "click", () => handleBridgeImport(true));
  on("btn-bridge-import-paste", "click", () => handleBridgeImport(false));

  // 实盘账户、市场情报（默认常驻展开并持久化用户折叠偏好）、主线 Top 15×10、自选池与候选/回测筛选
  document.querySelectorAll("#pf-view-tabs .sub-tab").forEach((b) => b.addEventListener("click", () => switchPortfolioTab(b.dataset.pfTab)));
  const INTEL_COLLAPSE_KEY = "fq_market_intel_collapsed";
  const applyMarketIntelCollapse = (collapsed) => {
    const body = document.getElementById("market-intel-body");
    const btn = document.getElementById("btn-toggle-market-intel");
    if (body) body.style.display = collapsed ? "none" : "flex";
    if (btn) btn.textContent = collapsed ? "展开热点" : "收起";
  };
  try {
    applyMarketIntelCollapse(localStorage.getItem(INTEL_COLLAPSE_KEY) === "1");
  } catch {
    applyMarketIntelCollapse(false);
  }
  on("btn-toggle-market-intel", "click", () => {
    const body = document.getElementById("market-intel-body");
    const nextCollapsed = body ? body.style.display !== "none" : false;
    applyMarketIntelCollapse(nextCollapsed);
    try { localStorage.setItem(INTEL_COLLAPSE_KEY, nextCollapsed ? "1" : "0"); } catch {}
  });
  on("btn-toggle-funnel-drawer", "click", () => {
    const drawer = document.getElementById("funnel-drawer-block");
    const btn = document.getElementById("btn-toggle-funnel-drawer");
    if (!drawer) return;
    const willOpen = drawer.style.display === "none";
    // 若外层热点区正处于收起状态，点漏斗明细时顺带展开外层
    if (willOpen) {
      applyMarketIntelCollapse(false);
      try { localStorage.setItem(INTEL_COLLAPSE_KEY, "0"); } catch {}
    }
    drawer.style.display = willOpen ? "block" : "none";
    if (btn) btn.textContent = willOpen ? "收起漏斗" : "🔍 漏斗明细";
  });
  on("btn-refresh-hot-lists", "click", handleRefreshHotLists);
  on("btn-toggle-mine-rejected", "click", () => toggleDisplay("mine-rejected-wrap", "flex"));
  on("btn-refresh-focus-plan", "click", handleRefreshFocusPlan);
  on("btn-focus-export-ai", "click", handleExportFocusAIReview);
  on("btn-focus-import-ai", "click", () => handleBridgeImport(true));
  on("btn-toggle-focus-eliminated", "click", () => toggleDisplay("focus-eliminated-list", "grid"));
  on("btn-refresh-mainline", "click", handleRefreshMainline);
  on("btn-clear-concept-filter", "click", () => {
    state.selectedConcept = "";
    if (state.overview) renderMarketIntel(state.overview);
    if (state.listMode === "mainline") renderMainlinePane(false);
    else if (state.lastCandidatesData) renderCandidateList(state.lastCandidatesData);
  });
  on("btn-pf-quotes", "click", async () => {
    const btn = document.getElementById("btn-pf-quotes");
    btn.disabled = true;
    try { await loadPortfolio(true); showBanner("已按 Fuyao 最新行情快照刷新持仓市值与浮盈亏。", "success"); }
    catch (err) { showBanner(`刷新持仓估值失败：${err.message}`, "error"); }
    finally { btn.disabled = false; }
  });
  on("btn-toggle-trade-form", "click", () => toggleDisplay("trade-form-wrap", "block"));
  on("trade-form-wrap", "submit", handleTradeSubmit);

  on("sel-date", "change", async () => {
    const dt = document.getElementById("sel-date")?.value || "";
    await Promise.all([loadFocusPlan(dt), loadCandidates(), loadMainlineTop15(dt, state.listMode === "mainline")]);
  });
  ["sel-ump", "sel-rating"].forEach((id) => on(id, "change", () => loadCandidates()));
  const rerenderCand = () => state.listMode === "candidates" && state.lastCandidatesData && renderCandidateList(state.lastCandidatesData);
  on("chk-only-recurring", "change", (ev) => { state.onlyRecurring = Boolean(ev.target.checked); rerenderCand(); });
  on("chk-only-low-bias", "change", (ev) => { state.onlyLowBias = Boolean(ev.target.checked); rerenderCand(); });
  on("chk-top20-calm-gap", "change", () => loadTop20Backtest());
  on("btn-backfill-top20", "click", handleBackfillTop20);
  bindSubTabs("#bt-top20-group-tabs .sub-tab", (btn) => { state.top20GroupKey = btn.dataset.t20Group; renderTop20GroupTable(); });
  on("chk-mainline-calm-gap", "change", () => loadMainlineBacktest());
  bindSubTabs("#bt-mainline-group-tabs .sub-tab", (btn) => { state.mainlineBacktestGroupKey = btn.dataset.mlGroup; renderMainlineBacktestGroupTable(); });
  document.querySelectorAll("#list-mode-tabs .pane-mode-btn").forEach((b) => b.addEventListener("click", () => switchListMode(b.dataset.listView || b.dataset.listMode, true)));
  bindSubTabs("#mainline-subview-tabs .ml-sub-btn", (btn) => { state.mainlineSubView = btn.dataset.mlView; syncMainlineToolbarControls(); renderMainlinePane(state.mainlineSubView !== "leaderboard"); });
  on("sel-mainline-concept", "change", (ev) => { state.selectedConcept = ev.target.value || ""; if (state.overview) renderMarketIntel(state.overview); renderMainlinePane(true); });
  on("chk-mainline-only-v2", "change", (ev) => { state.mainlineOnlyV2 = Boolean(ev.target.checked); renderMainlinePane(false); });
  on("watchlist-add-form", "submit", handleAddWatchlist);
  on("btn-detail-watchlist", "click", () => { const m = state.detailStockMeta; if (m?.symbol) toggleWatchlistSymbol(m.symbol, m.name, m.note); });

  ["sel-entry-mode", "sel-bt-date", "sel-bt-hash", "chk-include-mock"].forEach((id) => on(id, "change", reloadAllBacktest));
  bindSubTabs("#bt-curve-track-tabs .sub-tab", (btn) => { state.curveTrackKey = btn.dataset.curveTrack; renderPortfolioCurveSection(state.backtestSummary?.portfolio_curve || null); });
  bindSubTabs("#bt-group-tabs .sub-tab", (btn) => { state.backtestGroupKey = btn.dataset.group; renderBacktestGroupTable(); });
  bindSubTabs("#bt-records-tabs .sub-tab", (btn) => { state.backtestRecordsMode = btn.dataset.mode; renderBacktestRecordsTable(state.backtestRecordsData); });
  on("btn-refresh", "click", () => bootstrap());
}

/** 看板初始化引导 */
async function bootstrap() {
  try {
    const wantWatchlist = new URLSearchParams(window.location.search).get("view") === "watchlist";
    await Promise.all([checkHealth(), loadOverview(), loadPortfolio(false), loadWatchlist(false), loadFocusPlan()]);
    await loadMainlineTop15(document.getElementById("sel-date")?.value || "", false);
    if (wantWatchlist) { await switchListMode("watchlist", true); await loadCandidates(); }
    else { await loadCandidates(); }
    await reloadAllBacktest();
  } catch (err) {
    document.getElementById("topbar-meta").textContent = `加载失败：${err.message}`;
  }
}

wireModuleDeps();
initEvents();
bootstrap();
startDecisionsAutoProbe();
