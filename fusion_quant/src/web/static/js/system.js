/* 本地数据仓状态卡片、后台任务队列、同步日志、Top 20 自证与领涨主线 Top 15×10 面板/回测模块 */

import {
  escHtml, fetchJSON, fmtNum, fmtPct, fmtRatioPct, hotBadge, isInWatchlist,
  mineYellowBadge, postJSON, showBanner, state,
} from "./core.js";
import { loadStockDetail } from "./stock_detail.js";

let _top20Deps = {
  onStockCheckup: null,
  onQuickAddWatchlist: null,
  onRefreshCandidates: null,
  onToggleWatchlist: null,
  onRenderMarketIntel: null,
  onRefreshOverview: null,
};

/** 注入 Top 20 频次自证模块的跨模块动作回调（保持 DAG 无环） */
export function registerTop20BacktestDeps(deps = {}) {
  _top20Deps = { ..._top20Deps, ...deps };
}

const JOB_TYPE_LABELS = {
  ai_decision_pipeline: "AI 研判",
  fuyao_batch_export: "Fuyao 跑批",
  postmarket_bridge_export: "盘后·模式B桥接",
  postmarket_api_full: "盘后·模式A全自动",
};

/** 拉取并渲染后台跑批、盘后编排与 AI 研判任务队列 */
export async function loadSystemJobs() {
  const tbody = document.querySelector("#sys-jobs-table tbody");
  if (!tbody) return;
  try {
    const data = await fetchJSON("/api/actions/jobs?limit=15");
    const jobs = data.jobs || [];
    if (!jobs.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-hint">本次服务启动以来暂无后台跑批或盘后编排任务记录</td></tr>';
      return;
    }
    tbody.innerHTML = jobs
      .map((j) => {
        const stCls =
          j.status === "completed"
            ? "pass"
            : j.status === "blocked"
              ? "downgrade"
              : j.status === "failed"
                ? "veto"
                : "accent";
        const typeLabel = JOB_TYPE_LABELS[j.task_type] || j.task_type || "后台任务";
        const lastLog = Array.isArray(j.logs) && j.logs.length ? j.logs[j.logs.length - 1] : "-";
        return `
          <tr>
            <td>${escHtml(j.created_at || "-")}</td>
            <td class="muted">${escHtml(j.job_id || "-")}</td>
            <td><span class="badge">${escHtml(typeLabel)}</span></td>
            <td><span class="badge ${stCls}">${escHtml(j.status)}</span> ${escHtml(j.stage || "")}</td>
            <td>${j.progress_pct ?? 0}%</td>
            <td class="muted" style="white-space:normal;" title="${escHtml(JSON.stringify(j.params || {}))}">${escHtml(lastLog)}</td>
          </tr>`;
      })
      .join("");
  } catch {
    tbody.innerHTML = '<tr><td colspan="6" class="empty-hint">读取后台任务队列失败</td></tr>';
  }
}

/** 渲染本地仓 KPI 卡片、数据门禁摘要、任务队列与同步日志 */
export function renderSystemPanel(overview, ai) {
  const st = overview.storage_summary || {};
  const bm = overview.benchmark_summary || {};
  const sc = overview.sqlite_counts || {};
  const af = overview.aggressive_filter || {};
  const bs = overview.bridge_status || {};
  const pp = bs.pending_pack || {};
  const ld = bs.local_decisions || {};
  const tm = overview.funnel_timings_sec || {};
  const dg = overview.data_gate || {};
  const gateCov =
    dg.latest_coverage_ratio !== null && dg.latest_coverage_ratio !== undefined
      ? `${(Number(dg.latest_coverage_ratio) * 100).toFixed(2)}%`
      : "--";

  const cardsEl = document.getElementById("sys-cards");
  if (cardsEl) {
    cardsEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-title">Parquet 主板行情仓</div>
        <div class="kpi-main">${st.symbol_count || 0} 股 / ${st.total_rows || 0} 行</div>
        <div class="kpi-sub">
          <div>覆盖：${st.min_date || "-"} ~ ${st.max_date || "-"}</div>
          <div>占用：${st.total_size_kb || 0} KB ｜ 门禁：${escHtml(dg.data_gate_status || "UNKNOWN")} (${gateCov})</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">V2_TREND 趋势低换手门槛</div>
        <div class="kpi-main">换手≤${fmtRatioPct(af.v2_max_turnover ?? 0.14, 0)} · 乖离≤${af.v2_max_bias_ma5_pct ?? 8}% · 涨幅≤+${af.v2_max_pct_chg_1d ?? 6.5}%</div>
        <div class="kpi-sub">
          <div>RPS20≥${af.v2_min_rps_20 ?? 80} / RPS60≥${af.v2_min_rps_60 ?? 70} ｜ 多头排列 ｜ 剔除当日涨停</div>
          <div>主轨：固定T+3(-5%) ｜ 次轨：收盘版HybridV2 ｜ 股价≤${af.max_stock_price ?? 155}元</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">SQLite 推荐与图表</div>
        <div class="kpi-main">${sc.recommendations_total || 0} 推荐 / ${sc.charts_cached_count || 0} 图</div>
        <div class="kpi-sub">
          <div>真实 ${sc.recommendations_real || 0} 条 ｜ Mock ${sc.recommendations_mock || 0} 条</div>
          <div>沪深300：${bm.rows || 0} 日 ｜ 模型：${escHtml(ai.model_name || "-")}</div>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-title">AI / Bridge 文件状态</div>
        <div class="kpi-main">${pp.exists ? `${pp.candidate_count || 0} 待研判` : "未导出包"} / ${ld.exists ? `${ld.decision_count || 0} 决策` : "无决策"}</div>
        <div class="kpi-sub">
          <div>LLM Key：${bs.llm_configured ? `已配置 (${escHtml(bs.llm_model || "-")})` : "未配置（可用 Mock / Bridge）"}</div>
          <div>最近漏斗耗时：${tm.total !== undefined ? `${tm.total}s (S1:${tm.stage1_aggressive_filter ?? "-"}s / S3:${tm.stage3_mine_flow_and_czsc ?? "-"}s)` : "-"}</div>
        </div>
      </div>
    `;
  }

  loadSystemJobs();

  const logs = overview.recent_sync_logs || [];
  const tbody = document.querySelector("#sys-logs-table tbody");
  if (tbody) {
    tbody.innerHTML = logs.length
      ? logs
          .map(
            (l) => `
          <tr>
            <td>${escHtml(l.run_at)}</td>
            <td>${escHtml(l.task_name)}</td>
            <td>${l.total_symbols}</td>
            <td>${l.success_count} / ${l.fail_count}</td>
            <td>${l.elapsed_sec}</td>
            <td class="muted">${escHtml(JSON.stringify(l.detail || {}))}</td>
          </tr>`
          )
          .join("")
      : '<tr><td colspan="6" class="empty-hint">暂无同步日志</td></tr>';
  }
}

/** 拉取主线 Top 20 频次分层自证回测数据并渲染分组表与高频龙头轨迹榜 */
export async function loadTop20Backtest() {
  const mode = document.getElementById("sel-entry-mode")?.value || "next_open";
  const calmGap = Boolean(document.getElementById("chk-top20-calm-gap")?.checked);
  const qs = new URLSearchParams({ entry_mode: mode, window_days: "20", calm_gap_only: String(calmGap) }).toString();
  try {
    const data = await fetchJSON(`/api/backtest/top20?${qs}`);
    state.top20BacktestData = data;
    renderTop20BacktestSection(data);
  } catch (err) {
    const metaEl = document.getElementById("bt-top20-meta");
    if (metaEl) metaEl.textContent = `加载失败：${err.message}`;
  }
}

/** 渲染主线 Top 20 频次分层表与近 20 日高频牛股轨迹榜 */
export function renderTop20BacktestSection(data) {
  const metaEl = document.getElementById("bt-top20-meta");
  const leadersBody = document.querySelector("#bt-top20-leaders-table tbody");
  if (!data || data.status === "empty") {
    if (metaEl) metaEl.textContent = data?.message || "尚未归档历史 Top 20，点击右侧「回补近20日」立即可看";
    const gBody = document.querySelector("#bt-top20-group-table tbody");
    if (gBody) gBody.innerHTML = '<tr><td colspan="8" class="empty-hint">暂无历史 Top 20 数据，请点击右上角「🔄 回补近20日」</td></tr>';
    if (leadersBody) leadersBody.innerHTML = '<tr><td colspan="8" class="empty-hint">暂无多次入选记录</td></tr>';
    return;
  }

  const dr = Array.isArray(data.date_range) && data.date_range.length === 2 ? `${data.date_range[0]} ~ ${data.date_range[1]}` : "-";
  const ovHyb = (data.overall || {}).hybrid || {};
  const ovT3 = (data.overall || {}).t3 || {};
  const gapTag = data.calm_gap_only ? " ｜ 仅冷静竞价[-1.5%,+2%]" : " ｜ 全量次日开盘";
  const fmtSigned = (v) => (v !== null && v !== undefined ? `${v > 0 ? "+" : ""}${Number(v).toFixed(2)}%` : "-");
  if (metaEl) {
    metaEl.textContent = `已归档 ${data.stored_dates_count} 日（评估 ${dr} · ${data.total_signals} 笔）${gapTag} ｜ T+3均 ${fmtSigned(ovT3.avg_return_pct)} · Hybrid均 ${fmtSigned(ovHyb.avg_return_pct)}`;
  }

  renderTop20GroupTable();
  if (!leadersBody) return;
  const leaders = data.recurring_leaders || [];
  if (!leaders.length) {
    leadersBody.innerHTML = '<tr><td colspan="8" class="empty-hint">评估区间内暂无重复入选标的</td></tr>';
    return;
  }
  leadersBody.innerHTML = leaders
    .map((it) => {
      const trailStr = (it.trail || []).map((t) => `${String(t.date || "").slice(5)}(#${t.rank})`).join(" → ");
      const inLatestBadge = it.in_latest_top20 ? '<span class="badge pass">仍在榜</span>' : "";
      const cntCls = it.appear_10d >= 5 ? "freq-veteran" : it.appear_10d >= 2 ? "freq-golden" : "freq-first";
      return `
        <tr>
          <td>
            <strong>${escHtml(it.symbol)}</strong> ${escHtml(it.name)} ${inLatestBadge}
            <div class="muted" style="margin-left:0; font-size:11px;">${escHtml(it.main_concept || "非主线")}</div>
          </td>
          <td><span class="badge ${cntCls}">10日${it.appear_10d}次</span> / <span class="muted" style="margin-left:0">20日${it.appear_20d}次</span></td>
          <td>${escHtml(it.first_date)} <span class="muted" style="margin-left:0">#${it.first_rank} · ${it.first_close}</span></td>
          <td>#${it.latest_rank} · <strong>${it.latest_close}</strong></td>
          <td>${fmtPct(it.gain_since_first_pct)} / 峰值 ${fmtPct(it.max_gain_since_first_pct)}</td>
          <td title="${escHtml(it.first_hybrid_exit_reason || "")}">${it.first_hybrid_return_pct !== null && it.first_hybrid_return_pct !== undefined ? fmtPct(it.first_hybrid_return_pct) : "-"}</td>
          <td style="font-size:11px; max-width:260px; white-space:normal; line-height:1.45;" class="muted">${escHtml(trailStr)}</td>
          <td style="white-space:nowrap;">
            <button type="button" class="btn-tiny btn-t20-check" data-sym="${escHtml(it.symbol)}">🔍体检</button>
            <button type="button" class="btn-tiny btn-t20-star" data-sym="${escHtml(it.symbol)}" data-name="${escHtml(it.name)}" data-note="Top20复选跟踪(10日${it.appear_10d}次/20日${it.appear_20d}次，首登${escHtml(it.first_date)}#${it.first_rank})">+⭐自选</button>
          </td>
        </tr>`;
    })
    .join("");

  leadersBody.querySelectorAll(".btn-t20-check").forEach((btn) =>
    btn.addEventListener("click", () => _top20Deps.onStockCheckup?.(btn.dataset.sym))
  );
  leadersBody.querySelectorAll(".btn-t20-star").forEach((btn) =>
    btn.addEventListener("click", () => _top20Deps.onQuickAddWatchlist?.(btn.dataset.sym, btn.dataset.name, btn.dataset.note))
  );
}

/** 按当前所选分层维度渲染 Top 20 分组自证回测表格 */
export function renderTop20GroupTable() {
  const tbody = document.querySelector("#bt-top20-group-table tbody");
  const data = state.top20BacktestData;
  if (!tbody || !data) return;
  const rows = data[state.top20GroupKey] || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-hint">暂无分组回测数据</td></tr>';
    return;
  }
  const fmtRate = (v) => (v !== null && v !== undefined ? `${Number(v).toFixed(1)}%` : "-");
  tbody.innerHTML = rows
    .map((r) => {
      const t3 = r.t3 || {};
      const hyb = r.hybrid || {};
      return `
        <tr>
          <td><strong>${escHtml(r.group_label)}</strong></td>
          <td>${hyb.evaluated_count || 0} / ${hyb.total_signals || 0} <span class="muted" style="margin-left:0">(一字跳${hyb.untradable_limit_up_count || 0})</span></td>
          <td>${fmtRate(t3.win_rate_pct)}</td>
          <td>${fmtPct(t3.avg_return_pct)} / ${fmtPct(t3.avg_excess_return_pct)}</td>
          <td><strong>${fmtRate(hyb.win_rate_pct)}</strong></td>
          <td><strong>${fmtPct(hyb.avg_return_pct)}</strong> / ${fmtPct(hyb.avg_excess_return_pct)}</td>
          <td><span class="badge ${Number(hyb.big_win_rate_pct || 0) >= 15 ? "pass" : ""}">${fmtRate(hyb.big_win_rate_pct)}</span></td>
          <td>${fmtPct(hyb.max_gain_pct)} / ${fmtPct(hyb.max_loss_pct)}</td>
        </tr>`;
    })
    .join("");
}

/** 触发一键零前视回补近 20 日主线 Top 20 历史归档并刷新回测与榜单频次 */
export async function handleBackfillTop20() {
  const btn = document.getElementById("btn-backfill-top20");
  if (btn) { btn.disabled = true; btn.textContent = "⏳ 回补中..."; }
  showBanner("正在按严格零未来函数离线回补近 20 个完整交易日的主线 Top 20 历史归档，请稍候...", "info");
  try {
    const res = await postJSON("/api/actions/backfill-top20", { lookback_days: 20, force_overwrite: false });
    showBanner(
      `Top 20 历史回补完成：新补 ${res.processed_dates?.length || 0} 天、跳过已有 ${res.skipped_dates?.length || 0} 天，累计归档 ${res.stored_dates_total || 0} 个交易日（耗时 ${res.elapsed_sec}s）。`,
      "success"
    );
    await loadTop20Backtest();
    if (_top20Deps.onRefreshCandidates) await _top20Deps.onRefreshCandidates();
  } catch (err) {
    showBanner(`Top 20 历史回补失败：${err.message}`, "error");
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "🔄 回补近20日"; }
  }
}

/** 拉取领涨主线 Top 15 × 概念 Top 10 扣费追踪回测数据并渲染四维分组表与高频主线概览 */
export async function loadMainlineBacktest() {
  const mode = document.getElementById("sel-entry-mode")?.value || "next_open";
  const calmGap = Boolean(document.getElementById("chk-mainline-calm-gap")?.checked);
  const qs = new URLSearchParams({ entry_mode: mode, lookback_days: "60", calm_gap_only: String(calmGap) }).toString();
  try {
    const data = await fetchJSON(`/api/backtest/mainline?${qs}`);
    state.mainlineBacktestData = data;
    renderMainlineBacktestSection(data);
  } catch (err) {
    const metaEl = document.getElementById("bt-mainline-meta");
    if (metaEl) metaEl.textContent = `加载失败：${err.message}`;
  }
}

/** 渲染领涨主线 Top 10 四维分组追踪回测表与评估期高频主线概念汇总 */
export function renderMainlineBacktestSection(data) {
  const metaEl = document.getElementById("bt-mainline-meta");
  const conceptsBody = document.querySelector("#bt-mainline-concepts-table tbody");
  if (!data || data.status === "empty") {
    if (metaEl) metaEl.textContent = data?.message || "尚未归档主线 Top 15×10 历史快照";
    const gBody = document.querySelector("#bt-mainline-group-table tbody");
    if (gBody) gBody.innerHTML = '<tr><td colspan="8" class="empty-hint">暂无领涨主线 Top 10 历史记录，请先在首页点击「🔄 刷新主线Top15×10」</td></tr>';
    if (conceptsBody) conceptsBody.innerHTML = '<tr><td colspan="6" class="empty-hint">暂无主线概念追踪记录</td></tr>';
    return;
  }

  const dr = Array.isArray(data.date_range) && data.date_range.length === 2 ? `${data.date_range[0]} ~ ${data.date_range[1]}` : "-";
  const ovT3 = (data.overall || {}).t3 || {};
  const ovHyb = (data.overall || {}).hybrid || {};
  const gapTag = data.calm_gap_only ? " ｜ 仅冷静竞价[-1.5%,+2%]" : " ｜ 全量次日开盘";
  const fmtSigned = (v) => (v !== null && v !== undefined ? `${v > 0 ? "+" : ""}${Number(v).toFixed(2)}%` : "-");
  if (metaEl) {
    metaEl.textContent = data.message
      ? `${data.message}`
      : `已真实归档 ${data.stored_dates_count} 日（${dr} · 去重 ${data.dedup_signals_count} 信号 / 原始 ${data.raw_rows_count} 行）${gapTag} ｜ T+3均 ${fmtSigned(ovT3.avg_return_pct)} · Hybrid均 ${fmtSigned(ovHyb.avg_return_pct)}`;
  }

  renderMainlineBacktestGroupTable();

  if (!conceptsBody) return;
  const topConcepts = data.top_concepts_summary || [];
  if (!topConcepts.length) {
    conceptsBody.innerHTML = '<tr><td colspan="6" class="empty-hint">暂无主线概念追踪记录</td></tr>';
    return;
  }
  const fmtRate = (v) => (v !== null && v !== undefined ? `${Number(v).toFixed(1)}%` : "-");
  conceptsBody.innerHTML = topConcepts
    .map(
      (c) => `
      <tr>
        <td><strong>${escHtml(c.concept_name)}</strong></td>
        <td><span class="badge accent">${c.appear_days} 天</span></td>
        <td>${c.signal_count ?? 0}</td>
        <td>${c.evaluated_count ?? 0}</td>
        <td>${fmtRate(c.t3_win_rate_pct)}</td>
        <td>${c.t3_avg_return_pct !== null && c.t3_avg_return_pct !== undefined ? fmtPct(c.t3_avg_return_pct) : '<span class="muted">待满期结算</span>'}</td>
      </tr>`
    )
    .join("");
}

/** 按当前所选四维分组渲染领涨主线 Top 10 追踪回测表 */
export function renderMainlineBacktestGroupTable() {
  const tbody = document.querySelector("#bt-mainline-group-table tbody");
  const data = state.mainlineBacktestData;
  if (!tbody || !data) return;
  const rows = data[state.mainlineBacktestGroupKey] || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-hint">暂无主线分组回测数据</td></tr>';
    return;
  }
  const fmtRate = (v) => (v !== null && v !== undefined ? `${Number(v).toFixed(1)}%` : "-");
  tbody.innerHTML = rows
    .map((r) => {
      const t3 = r.t3 || {};
      const hyb = r.hybrid || {};
      const pendingHint =
        (hyb.evaluated_count || 0) === 0 && (hyb.pending_count || 0) > 0
          ? ` (待结算${hyb.pending_count})`
          : ` (一字跳${hyb.untradable_limit_up_count || 0})`;
      return `
        <tr>
          <td><strong>${escHtml(r.group_label)}</strong></td>
          <td>${hyb.evaluated_count || 0} / ${hyb.total_signals || 0} <span class="muted" style="margin-left:0">${escHtml(pendingHint)}</span></td>
          <td>${fmtRate(t3.win_rate_pct)}</td>
          <td>${fmtPct(t3.avg_return_pct)} / ${fmtPct(t3.avg_excess_return_pct)}</td>
          <td><strong>${fmtRate(hyb.win_rate_pct)}</strong></td>
          <td><strong>${fmtPct(hyb.avg_return_pct)}</strong> / ${fmtPct(hyb.avg_excess_return_pct)}</td>
          <td><span class="badge ${Number(hyb.big_win_rate_pct || 0) >= 15 ? "pass" : ""}">${fmtRate(hyb.big_win_rate_pct)}</span></td>
          <td>${fmtPct(hyb.max_gain_pct)} / ${fmtPct(hyb.max_loss_pct)}</td>
        </tr>`;
    })
    .join("");
}

/** 同步左侧主线工具栏的子视图按钮与概念下拉框状态 */
export function syncMainlineToolbarControls() {
  document.querySelectorAll("#mainline-subview-tabs .ml-sub-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mlView === state.mainlineSubView);
  });
  const selEl = document.getElementById("sel-mainline-concept");
  const concepts = state.mainlineData?.concepts || [];
  if (selEl) {
    if (!concepts.length) {
      selEl.innerHTML = '<option value="">暂无主线概念</option>';
    } else {
      selEl.innerHTML = concepts.map((c, idx) => {
        const nm = c.concept_name || c.name || "-";
        const retTxt = c.ret_5d_pct != null ? `${Number(c.ret_5d_pct) >= 0 ? "+" : ""}${Number(c.ret_5d_pct).toFixed(1)}%` : "";
        const stTxt = Number(c.streak_days || 0) >= 2 ? ` · 连${c.streak_days}天` : "";
        return `<option value="${escHtml(nm)}">#${idx + 1} ${escHtml(nm)} (${retTxt} · ${c.top10_count ?? 0}只${stTxt})</option>`;
      }).join("");
      const matched = concepts.find((c) => (c.concept_name || c.name) === state.selectedConcept);
      const fallbackName = concepts[0].concept_name || concepts[0].name || "";
      const activeName = matched ? (matched.concept_name || matched.name || "") : fallbackName;
      if (!matched && state.listMode === "mainline") {
        state.selectedConcept = activeName;
      }
      selEl.value = activeName;
    }
    selEl.style.display = state.mainlineSubView === "concept" ? "block" : "none";
  }
  const v2Chk = document.getElementById("chk-mainline-only-v2");
  if (v2Chk) {
    v2Chk.checked = Boolean(state.mainlineOnlyV2);
    const wrap = v2Chk.closest(".ml-v2-chk");
    if (wrap) wrap.style.display = state.mainlineSubView === "leaderboard" ? "none" : "inline-flex";
  }
}

/** 拉取指定交易日（默认最新归档日）领涨主线 Top 15 × 概念 Top 10 数据 */
export async function loadMainlineTop15(asOfDate = "", autoSelectFirst = false) {
  const dt = (asOfDate || document.getElementById("sel-date")?.value || "").trim();
  const qs = dt ? `?as_of_date=${encodeURIComponent(dt)}` : "";
  try {
    const data = await fetchJSON(`/api/mainline/top15${qs}`);
    state.mainlineData = data;
    const concepts = data.concepts || [];
    if (state.listMode === "mainline" && concepts.length && !concepts.some((c) => (c.concept_name || c.name) === state.selectedConcept)) {
      state.selectedConcept = concepts[0].concept_name || concepts[0].name || "";
    }
    syncMainlineToolbarControls();
    if (state.overview) _top20Deps.onRenderMarketIntel?.(state.overview);
    if (state.listMode === "mainline") await renderMainlinePane(autoSelectFirst);
    return data;
  } catch (err) {
    if (state.listMode === "mainline") {
      const listEl = document.getElementById("candidate-list");
      if (listEl) listEl.innerHTML = `<div class="empty-hint">加载主线 Top 15×10 失败：${escHtml(err.message)}</div>`;
    }
    return null;
  }
}

/** 点击「刷新主线 Top 15×10」轻量单独刷新并原子落库 SQLite 双表 */
export async function handleRefreshMainline() {
  const btn = document.getElementById("btn-refresh-mainline");
  if (btn) { btn.disabled = true; btn.textContent = "⏳ 刷新中..."; }
  showBanner("正在基于本地最新日线刷新领涨主线 Top 15 × 概念 Top 10（含三层兜底与双表归档）...", "info");
  try {
    const data = await postJSON("/api/mainline/refresh", { force_refresh: false, offline: false });
    state.mainlineData = data;
    const sm = data.summary || {};
    const rm = data.refresh_meta || {};
    showBanner(`主线 Top 15×10 已刷新归档（${data.as_of_date || "-"}）：${sm.concept_count || 0} 条主线、去重 ${sm.unique_symbols_count || 0} 只主板股（过V2低吸 ${sm.v2_qualified_unique_count || 0} 只 / 跨主线共振 ${sm.multi_concept_symbols_count || 0} 只），耗时 ${rm.elapsed_sec ?? "-"}s`, "success");
    if (_top20Deps.onRefreshOverview) await _top20Deps.onRefreshOverview();
    const curDate = document.getElementById("sel-date")?.value || data.as_of_date || "";
    await loadMainlineTop15(curDate, state.listMode === "mainline");
    await loadMainlineBacktest();
  } catch (err) {
    showBanner(`刷新主线 Top 15×10 失败：${err.message}`, "error");
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "🔄 刷新主线Top15×10"; }
  }
}

/** 渲染左侧「🔥 主线 Top 10」面板（概念 Top 10 / 跨主线共振总榜 / 10 日霸榜概念） */
export async function renderMainlinePane(autoSelectFirst = false) {
  const listEl = document.getElementById("candidate-list");
  const countBadge = document.getElementById("candidates-count-badge");
  if (!listEl) return;
  const data = state.mainlineData;
  if (!data || data.status !== "ok" || !(data.concepts || []).length) {
    if (countBadge) countBadge.textContent = "主线 Top 10：当日暂无归档数据";
    listEl.innerHTML = '<div class="empty-hint">当前日期尚未归档领涨主线 Top 15 × 概念 Top 10，可点击上方「🔄 刷新主线Top15×10」立即生成并落库</div>';
    return;
  }
  syncMainlineToolbarControls();
  const dt = data.as_of_date || document.getElementById("sel-date")?.value || "";
  const sm = data.summary || {};

  if (state.mainlineSubView === "leaderboard") {
    const lb = data.concept_leaderboard_10d || [];
    if (countBadge) countBadge.textContent = `📈 近 ${data.window_days || 1} 归档日主线霸榜：共 ${lb.length} 个概念（点击切入 Top 10）`;
    if (!lb.length) { listEl.innerHTML = '<div class="empty-hint">暂无概念持续性统计数据</div>'; return; }
    listEl.innerHTML = lb.map((c, idx) => `
      <div class="cand-item ml-concept-row" data-lb-concept="${escHtml(c.concept_name)}">
        <div class="cand-row-top">
          <div><span class="cand-name">#${idx + 1} ${escHtml(c.concept_name)}</span><span class="cand-code">均排 #${fmtNum(c.avg_rank_10d, 1)}</span></div>
          <div>${fmtPct(c.latest_ret_5d_pct)}</div>
        </div>
        <div class="cand-row-mid"><span>近${c.window_days || 1}日上榜 <strong>${c.appear_10d}</strong> 次 ｜ 最新 #${c.latest_rank ?? "-"}</span><span>${escHtml(c.latest_date || "-")}</span></div>
        <div class="cand-row-tags">${c.in_latest_top15 ? '<span class="badge pass">今日在榜</span>' : '<span class="badge">历史退榜</span>'}${Number(c.streak_days || 0) >= 2 ? `<span class="badge freq-golden">🔥连榜${c.streak_days}天</span>` : ""}</div>
      </div>`).join("");
    listEl.querySelectorAll(".ml-concept-row").forEach((el) => el.addEventListener("click", async () => {
      const cname = el.dataset.lbConcept;
      if (!(data.concepts || []).some((x) => (x.concept_name || x.name) === cname)) {
        showBanner(`【${cname}】不在当前日期（${dt}）Top 15 内，请切换至其上榜日期查看`, "info");
        return;
      }
      state.selectedConcept = cname;
      state.mainlineSubView = "concept";
      syncMainlineToolbarControls();
      if (state.overview) _top20Deps.onRenderMarketIntel?.(state.overview);
      await renderMainlinePane(true);
    }));
    return;
  }

  const isRes = state.mainlineSubView === "resonance";
  const activeC = isRes ? null : ((data.concepts || []).find((c) => (c.concept_name || c.name) === state.selectedConcept) || data.concepts[0]);
  if (activeC) state.selectedConcept = activeC.concept_name || activeC.name || "";
  const rawItems = isRes ? (data.cross_concept_leaders || []) : (activeC?.items || []);
  const items = state.mainlineOnlyV2 ? rawItems.filter((it) => Boolean(it.v2_qualified)) : rawItems;

  if (countBadge) {
    countBadge.textContent = isRes
      ? `🔗 跨主线共振总榜（${dt}）：${items.length}/${rawItems.length} 只（跨≥2主线 ${sm.multi_concept_symbols_count || 0} · 过V2 ${sm.v2_qualified_unique_count || 0}）`
      : `🔥 ${activeC?.concept_name || ""} Top ${items.length}/${rawItems.length}（主板${activeC?.mainboard_count ?? "-"}只/合格${activeC?.qualified_count ?? "-"}只${Number(activeC?.streak_days || 1) >= 2 ? ` · 连榜${activeC.streak_days}天` : ""}）`;
  }
  if (!items.length) {
    listEl.innerHTML = state.mainlineOnlyV2
      ? '<div class="empty-hint">该视图下暂无通过 V2_TREND 门控的标的（取消「仅✅V2低吸」查看全部）</div>'
      : '<div class="empty-hint">该主线概念当日暂无符合主板可买底线（≤155元 / 额≥5000万）的成分股</div>';
    return;
  }

  listEl.innerHTML = items.map((item) => {
    const rkNum = isRes ? item.resonance_rank || "-" : item.rank_in_concept || "-";
    const crossCnt = Number(item.cross_concept_count || 1);
    const cList = item.top10_concepts?.length ? item.top10_concepts : (item.matched_concepts || [item.concept_name || ""]);
    const crossBadge = crossCnt >= 2 ? `<span class="badge cross-core" title="同时入选 ${crossCnt} 条主线 Top 10：${escHtml(cList.join(" / "))}">🔗跨${crossCnt}主线</span>` : "";
    const v2Badge = item.v2_qualified ? '<span class="badge pass">✅V2低吸</span>'
      : (Array.isArray(item.v2_reject_tags) ? item.v2_reject_tags.slice(0, 2) : ["非V2"]).map((t) => `<span class="badge downgrade">${escHtml(t)}</span>`).join("");
    const appCnt = isRes ? Number(item.appear_10d_any_mainline || 1) : Number(item.appear_10d_in_concept || 1);
    const appBadge = appCnt >= 2 ? `<span class="badge freq-golden">📅10日${appCnt}次</span>` : "";
    const posBadge = item.planned_shares ? `<span class="badge ${item.low_utilization_warning ? "downgrade" : "accent"}">${item.planned_shares}股(${fmtRatioPct(item.capital_utilization_pct, 0)})</span>` : "";
    const biasTxt = item.bias_ma5_pct != null ? `乖离 ${Number(item.bias_ma5_pct) > 0 ? "+" : ""}${Number(item.bias_ma5_pct).toFixed(1)}%` : "乖离 -";
    const cTags = isRes ? cList.slice(0, 3).map((cn) => `<span class="badge accent">${escHtml(cn)}</span>`).join("") + (cList.length > 3 ? `<span class="badge">+${cList.length - 3}</span>` : "") : "";
    const inWl = isInWatchlist(item.symbol);
    const autoNote = isRes ? `跨${crossCnt}主线核心 · ${cList.slice(0, 2).join("/")}` : `${item.concept_name || state.selectedConcept} Top${rkNum}`;
    return `
      <div class="cand-item ml-stock-item ${item.symbol === state.selectedSymbol ? "active" : ""}" data-symbol="${escHtml(item.symbol)}" data-date="${escHtml(item.as_of_date || dt)}">
        <div class="cand-row-top">
          <div><span class="cand-name">#${rkNum} ${escHtml(item.stock_name || item.name || item.symbol)}</span><span class="cand-code">${escHtml(item.symbol)}</span></div>
          <div style="display:flex; align-items:center; gap:6px;">
            <span><strong>${item.close_price ?? item.latest_close ?? "-"}</strong> ${item.pct_chg_1d != null ? fmtPct(item.pct_chg_1d) : ""}</span>
            <button type="button" class="btn-wl-star ${inWl ? "active" : ""}" data-wl-toggle-sym="${escHtml(item.symbol)}" data-wl-name="${escHtml(item.stock_name || item.name || "")}" data-wl-note="${escHtml(autoNote)}">${inWl ? "★ 已自选" : "☆ 自选"}</button>
          </div>
        </div>
        <div class="cand-row-mid"><span>主线分 <strong>${fmtNum(item.mainline_score, 1)}</strong> ｜ 5日 ${fmtPct(item.ret_5d_pct)} ｜ RPS5/20 ${fmtNum(item.rps_5, 0)}/${fmtNum(item.rps_20, 0)}</span><span>换手 ${fmtRatioPct(item.latest_turnover, 1)} ｜ ${escHtml(biasTxt)}</span></div>
        <div class="cand-row-tags">${crossBadge}${v2Badge}${appBadge}${hotBadge(item)}${mineYellowBadge(item)}${posBadge}${cTags}</div>
      </div>`;
  }).join("");

  listEl.querySelectorAll(".ml-stock-item").forEach((el) => el.addEventListener("click", (ev) => {
    if (ev.target.closest(".btn-wl-star")) return;
    state.selectedSymbol = el.dataset.symbol;
    listEl.querySelectorAll(".cand-item").forEach((x) => x.classList.remove("active"));
    el.classList.add("active");
    loadStockDetail(el.dataset.symbol, el.dataset.date);
  }));
  listEl.querySelectorAll(".btn-wl-star").forEach((btn) => btn.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    btn.disabled = true;
    try { await _top20Deps.onToggleWatchlist?.(btn.dataset.wlToggleSym, btn.dataset.wlName, btn.dataset.wlNote); }
    finally { btn.disabled = false; }
  }));

  if (autoSelectFirst) {
    const first = items.find((x) => x.symbol === state.selectedSymbol) || items[0];
    if (first) {
      state.selectedSymbol = first.symbol;
      listEl.querySelector(`.ml-stock-item[data-symbol="${first.symbol}"]`)?.classList.add("active");
      await loadStockDetail(first.symbol, first.as_of_date || dt);
    }
  }
}
