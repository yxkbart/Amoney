/* 双模盘后操作台（3 步向导 + 6 秒自动探测 + API 全自动）、后台任务轮询（含 blocked）、单股体检、历史清理与抽屉模块 */

import {
  copyTextWithFallback,
  escHtml,
  fetchJSON,
  fmtRatioPct,
  postJSON,
  renderDataGateBadge,
  showBanner,
  state,
  switchTab,
} from "./core.js";

let _deps = {
  onStockCheckupResult: null,
  refreshAfterJob: null,
  refreshOverviewOnly: null,
  refreshLimitUp: null,
};

const ALL_JOB_BTN_IDS = [
  "btn-run-batch",
  "btn-run-batch-custom",
  "btn-run-ai",
  "btn-pm-bridge-step1",
  "btn-pm-api-run",
];

/** 注入跨模块刷新回调，保证模块依赖严格无环 */
export function registerPostmarketDeps(deps = {}) {
  _deps = { ..._deps, ...deps };
}

/** 统一启用或禁用所有后台任务提交按钮 */
export function setJobButtonsDisabled(disabled) {
  ALL_JOB_BTN_IDS.forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = disabled;
  });
}

/** 根据 pending_pack 元数据构造兜底固定纯文本核查指令 */
function buildFallbackAntigravityPrompt(pp) {
  const dt = pp?.as_of_date || "最新交易日";
  const cnt = Number(pp?.candidate_count || 0);
  const wlAdd = Number(pp?.watchlist_added_count || 0);
  const topCnt = pp?.top_n_count ?? Math.max(0, cnt - wlAdd);
  const wlSyms = Array.isArray(pp?.watchlist_symbols) ? pp.watchlist_symbols : [];
  const file = pp?.file || "pending_ai_pack.json";
  const scope = wlAdd > 0 || wlSyms.length
    ? `共 ${cnt} 只标的（主线 Top ${topCnt} + 自选额外 ${wlAdd} 只${wlSyms.length ? `，自选涉及：${wlSyms.join("、")}` : ""}）`
    : `共 ${cnt} 只候选`;
  return (
    `请执行 ${dt} 盘后主线候选池与自选关注池深度核查（${scope}）：\n` +
    `1. 读取 fusion_quant/data_store/${file}（含行情因子、CYQ、多周期缠论、估值快照、异动与来源标注 selection_source），` +
    `并只读核对根目录 portfolio.md 持仓水位与 fusion_quant/data_store/limit_up_radar_latest.json（若同日存在）。\n` +
    `2. 结合产业链催化、原材料传导、公告/减持/问询函排雷与大盘红黄绿门控，严守 2 万元主板单票满仓（MAX=1）与 -5% 硬止损纪律，逐只形成 T+1 机械执行计划（含自选标的应对策略）。\n` +
    `3. 将严格符合 DecisionDashboardOutput Schema 的 JSON 写入 fusion_quant/data_store/antigravity_decisions.json，` +
    `写完后提示我在 :8866 看板点击「一键导入、UMP 裁决并刷新全套图」。`
  );
}

/** 切换双模盘后操作台页签（bridge_export / api_full） */
export function switchPostmarketMode(mode) {
  state.postmarketMode = mode === "api_full" ? "api_full" : "bridge_export";
  document.querySelectorAll("#pm-mode-tabs .pm-mode-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.pmMode === state.postmarketMode);
  });
  document.getElementById("pm-panel-bridge")?.classList.toggle("active", state.postmarketMode === "bridge_export");
  document.getElementById("pm-panel-api")?.classList.toggle("active", state.postmarketMode === "api_full");
}

/** 计算本地决策文件变更探测指纹（缺失或无有效决策时返回 null） */
function resolveDecisionsStamp(ld) {
  if (!ld || !ld.exists || Number(ld.decision_count || 0) <= 0) return null;
  return ld.updated_at || `${ld.as_of_date}:${ld.decision_count}`;
}

/** 同步总览中的 bridge_status 与 data_gate 至双模盘后操作台 UI 状态 */
export function syncWorkbenchOverview(overview) {
  const bs = overview?.bridge_status || {};
  const pp = bs.pending_pack || {};
  const ld = bs.local_decisions || {};

  const s1State = document.getElementById("pm-step1-state");
  const s2State = document.getElementById("pm-step2-state");
  const s3State = document.getElementById("pm-step3-state");
  const s3Card = document.getElementById("pm-step-3");
  const btnCopy = document.getElementById("btn-pm-copy-prompt");
  const btnStep3 = document.getElementById("btn-pm-bridge-step3");
  const probeEl = document.getElementById("pm-probe-status");
  const apiHint = document.getElementById("pm-api-key-hint");

  if (pp.exists) {
    const wlAdd = Number(pp.watchlist_added_count || 0);
    const topCnt = pp.top_n_count ?? Math.max(0, Number(pp.candidate_count || 0) - wlAdd);
    const splitTxt = wlAdd > 0 ? `(Top${topCnt}+自选${wlAdd})` : "";
    if (s1State) s1State.textContent = `已就绪 · ${pp.candidate_count || 0}只${splitTxt} (${pp.as_of_date || "-"})`;
    if (btnCopy) btnCopy.disabled = false;
    if (s2State) s2State.textContent = "已解锁 · 可复制指令";
    state.lastAntigravityPrompt = state.lastAntigravityPrompt || buildFallbackAntigravityPrompt(pp);
  } else {
    if (s1State) s1State.textContent = "待执行";
    if (btnCopy) btnCopy.disabled = !state.lastAntigravityPrompt;
    if (s2State) s2State.textContent = state.lastAntigravityPrompt ? "已解锁 · 可复制指令" : "待 Step 1 解锁";
  }

  const stamp = resolveDecisionsStamp(ld);
  const decisionsReady = Boolean(stamp);
  const isStaleDecision = Boolean(
    decisionsReady && pp.exists && pp.as_of_date && ld.as_of_date && String(ld.as_of_date) < String(pp.as_of_date)
  );
  const readyFresh = decisionsReady && !isStaleDecision;
  s3Card?.classList.toggle("ready", readyFresh);
  s3Card?.classList.toggle("stale", isStaleDecision);
  btnStep3?.classList.toggle("ready-highlight", readyFresh);
  if (readyFresh) {
    if (s3State) s3State.textContent = `已就绪 · ${ld.decision_count}条 (${ld.as_of_date || "-"})`;
    if (probeEl) {
      probeEl.className = "pm-probe-hint ready";
      probeEl.textContent = `✅ 探测就绪：${ld.decision_count} 条决策 (${ld.updated_at || "-"})`;
    }
    state.lastKnownDecisionsMtime = stamp;
  } else if (isStaleDecision) {
    if (s3State) s3State.textContent = `旧日期 · ${ld.decision_count}条 (${ld.as_of_date})`;
    if (probeEl) {
      probeEl.className = "pm-probe-hint stale";
      probeEl.textContent = `⚠️ 本地为旧日期决策 (${ld.as_of_date})，待生成 ${pp.as_of_date} 新决策`;
    }
    state.lastKnownDecisionsMtime = stamp;
  } else {
    state.lastKnownDecisionsMtime = null;
    if (s3State) s3State.textContent = "等待决策文件";
    if (probeEl) {
      probeEl.className = "pm-probe-hint";
      probeEl.textContent = "每 6 秒轻量探测：待 Antigravity 写入决策";
    }
  }

  if (apiHint) {
    apiHint.textContent = bs.llm_configured
      ? `✅ 已配置 LLM (${bs.llm_model || "-"})，可直接一键全自动`
      : "⚠️ 未配置 LLM_API_KEY：请勾选「Mock 演练」或使用模式 B 桥接";
  }
}

/** 统一提交双模盘后编排接口（POST /api/actions/run-postmarket）并进入轮询 */
async function submitPostmarketJob(body, startTip, errPrefix) {
  setJobButtonsDisabled(true);
  showBanner(startTip, "info", 5);
  try {
    const job = await postJSON("/api/actions/run-postmarket", body);
    state.activeBatchJobId = job.job_id;
    showBanner(`盘后编排任务已启动 (${job.job_id})：${job.stage} (${job.progress_pct}%)`, "info", job.progress_pct, job.logs);
    startBatchPolling(job.job_id);
  } catch (err) {
    showBanner(`${errPrefix}：${err.message}`, "error");
    setJobButtonsDisabled(false);
  }
}

/** 模式 B Step 1：触发桥接导出盘后编排（同步 → 门禁 → 漏斗 → 水位 → 打板 → 导出包） */
export async function handlePostmarketBridgeStep1() {
  const universe = document.getElementById("pm-b-universe")?.value || "all";
  await submitPostmarketJob(
    {
      mode: "bridge_export",
      universe,
      sample: universe === "sample" ? 50 : null,
      top_n: 20,
      ai_top: parseInt(document.getElementById("pm-b-ai-top")?.value || "5", 10),
      export_charts: 3,
      skip_sync: Boolean(document.getElementById("pm-b-skip-sync")?.checked),
      offline: false,
      scan_limit_up: Boolean(document.getElementById("pm-b-scan-lu")?.checked),
      include_watchlist: Boolean(document.getElementById("pm-b-include-wl")?.checked ?? true),
      ignore_data_gate: Boolean(document.getElementById("pm-b-ignore-gate")?.checked),
      mock_llm: false,
    },
    "正在启动模式 B 盘后编排（同步 → 门禁 → V2+爆发双池漏斗 → 水位 → 打板雷达 → 合并自选导出包）...",
    "启动模式 B 盘后编排失败"
  );
}

/** 模式 B Step 2：一键复制给 Antigravity 的固定纯文本核查指令 */
export async function handleCopyAntigravityPrompt() {
  const pre = document.getElementById("pm-prompt-preview");
  const promptText =
    state.lastAntigravityPrompt || buildFallbackAntigravityPrompt(state.overview?.bridge_status?.pending_pack || {});
  if (!promptText) {
    showBanner("尚未生成核查指令，请先完成 Step 1 导出待研判包。", "error");
    return;
  }
  try {
    const copied = await copyTextWithFallback(promptText, pre);
    if (pre) {
      pre.textContent = promptText;
      pre.style.display = "block";
    }
    showBanner(
      copied
        ? "已复制给 Antigravity 的盘后核查指令到剪贴板！产出 antigravity_decisions.json 后 Step 3 将自动探测高亮。"
        : "当前环境未开启剪贴板权限，已在下方展开完整核查指令供手动复制。",
      copied ? "success" : "info"
    );
  } catch (err) {
    if (pre) {
      pre.textContent = promptText;
      pre.style.display = "block";
    }
    showBanner(`复制核查指令失败（已展开供手动复制）：${err.message}`, "error");
  }
}

/** 模式 A：触发一键 API 全自动盘后闭环（支持 Mock 演练、打板开关与忽略数据门禁） */
export async function handlePostmarketApiRun() {
  const universe = document.getElementById("pm-a-universe")?.value || "all";
  const mockLlm = Boolean(document.getElementById("pm-a-mock")?.checked);
  const scanLimitUp = Boolean(document.getElementById("pm-a-scan-lu")?.checked);
  await submitPostmarketJob(
    {
      mode: "api_full",
      universe,
      sample: universe === "sample" ? 50 : null,
      top_n: 20,
      ai_top: parseInt(document.getElementById("pm-a-ai-top")?.value || "5", 10),
      export_charts: 3,
      skip_sync: Boolean(document.getElementById("pm-a-skip-sync")?.checked),
      offline: false,
      scan_limit_up: scanLimitUp,
      include_watchlist: Boolean(document.getElementById("pm-a-include-wl")?.checked ?? true),
      ignore_data_gate: Boolean(document.getElementById("pm-a-ignore-gate")?.checked),
      mock_llm: mockLlm,
    },
    `正在启动模式 A 全自动盘后闭环（${mockLlm ? "Mock 演练" : "在线 LLM"} · 打板=${scanLimitUp ? "开" : "关"}）...`,
    "启动模式 A 盘后闭环失败"
  );
}

/** 启动每 6 秒轻量探测 antigravity_decisions.json（仅页面可见且无运行中任务时触发） */
export function startDecisionsAutoProbe() {
  if (state.decisionsProbeTimer) clearInterval(state.decisionsProbeTimer);
  const probe = async () => {
    if (document.visibilityState !== "visible" || state.batchPollTimer) return;
    try {
      const ov = await fetchJSON("/api/overview");
      const prevStamp = state.lastKnownDecisionsMtime;
      const pp = ov?.bridge_status?.pending_pack || {};
      const ld = ov?.bridge_status?.local_decisions || {};
      const nextStamp = resolveDecisionsStamp(ld);
      const isStale = Boolean(nextStamp && pp.exists && pp.as_of_date && ld.as_of_date && String(ld.as_of_date) < String(pp.as_of_date));
      state.overview = ov;
      renderDataGateBadge(ov.data_gate || {});
      renderBridgeStatus(ov.bridge_status || {});
      syncWorkbenchOverview(ov);
      if (nextStamp && !isStale && nextStamp !== prevStamp) {
        showBanner(
          `✅ 自动探测到 antigravity_decisions.json 已就绪（${ld.decision_count} 条，更新于 ${ld.updated_at || "-"}），请点击 Step 3 一键导入并刷新全套图！`,
          "success"
        );
      }
    } catch {
      // 后台轻量探测失败静默跳过，避免打扰复盘
    }
  };
  state.decisionsProbeTimer = setInterval(probe, 6000);
}

/** 单股实时体检 + 离线缠论图 */
export async function handleStockCheckup(explicitSymbol = null, options = null) {
  const opts = options && typeof options === "object" ? options : {};
  const inputEl = document.getElementById("inp-checkup-symbol");
  const rawSym = (explicitSymbol ?? inputEl?.value ?? "").trim();
  if (!rawSym) {
    showBanner("请输入主板股票代码（如 603175.SH 或 603175）后再点击体检。", "error");
    inputEl?.focus();
    return;
  }

  const btn = document.getElementById("btn-checkup");
  if (btn) btn.disabled = true;
  showBanner(`正在实时体检 ${rawSym}（激进动量、归一化 CYQ、2 万元满仓手数、扫雷与 czsc 右侧缠论图）...`, "info");

  try {
    const payload = { symbol: rawSym, refresh: true, history_days: 365, include_mine: true };
    if (opts.strategyTrack) payload.strategy_track = opts.strategyTrack;
    const data = await postJSON("/api/actions/checkup", payload);
    switchTab("candidates");
    state.selectedSymbol = data.symbol;
    if (_deps.onStockCheckupResult) _deps.onStockCheckupResult(data);
    const pos = data.position_plan || {};
    showBanner(
      `单股体检完成：${data.symbol} ${data.name}（综合分 ${data.quant_score}，2万可买 ${pos.shares || 0} 股 / 利用率 ${fmtRatioPct(pos.capital_utilization_pct, 1)}，耗时 ${data.elapsed_sec}s）`,
      "success"
    );
    if (_deps.refreshOverviewOnly) _deps.refreshOverviewOnly().catch(() => {});
  } catch (err) {
    showBanner(`单股体检失败（${rawSym}）：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** 安全清理过期缓存、旧 HTML 缠论图与可选 Mock 记录 */
export async function handleCleanup() {
  const clearMock = Boolean(document.getElementById("chk-cleanup-mock")?.checked);
  const confirmMsg = clearMock
    ? "确认清理过期按日缓存、超过近 3 个交易日的旧 HTML 图表，并清除 is_mock=1 演练推荐记录？（真实 Parquet 行情与真实推荐记录绝不会被删除）"
    : "确认清理过期按日缓存与超过近 3 个交易日的旧 HTML 图表？（真实 Parquet 行情与推荐记录均受保护）";
  if (!window.confirm(confirmMsg)) return;

  const btn = document.getElementById("btn-cleanup");
  if (btn) btn.disabled = true;
  showBanner("正在安全清理过期按日缓存与旧 HTML 缠论图...", "info");
  try {
    const res = await postJSON("/api/actions/cleanup", {
      keep_chart_days: 3,
      keep_cache_days: 3,
      clear_mock_recs: clearMock,
    });
    const mc = res.mock_cleanup || {};
    showBanner(
      `清理完成：删除缓存 ${res.cache_cleanup?.deleted_files || 0} 文件、旧图 ${res.chart_cleanup?.deleted_files || 0} 张，` +
        `共释放 ${res.total_freed_kb} KB；清除 Mock 推荐 ${mc.deleted_recommendations || 0} 条，完好保留真实推荐 ${mc.remaining_real_recommendations || 0} 条与全部 Parquet。`,
      "success"
    );
    if (_deps.refreshAfterJob) await _deps.refreshAfterJob();
  } catch (err) {
    showBanner(`清理历史数据失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** 传统一键全主板跑批或自定义参数跑批提交 */
export async function handleRunBatch(customBody = null) {
  setJobButtonsDisabled(true);
  const body = customBody || { universe: "all", top_n: 20, ai_top: 5, export_charts: 3, skip_sync: false, offline: false };
  showBanner(
    `正在提交跑批任务（范围=${body.universe}${body.skip_sync ? "·跳过同步" : ""}${body.offline ? "·纯离线" : ""}${body.as_of_date ? "·截断" + body.as_of_date : ""}）...`,
    "info",
    5
  );
  try {
    const job = await postJSON("/api/actions/run-batch", body);
    state.activeBatchJobId = job.job_id;
    showBanner(`后台跑批任务已启动 (${job.job_id})：${job.stage} (${job.progress_pct}%)`, "info", job.progress_pct, job.logs);
    startBatchPolling(job.job_id);
  } catch (err) {
    showBanner(`启动 Fuyao 跑批失败：${err.message}`, "error");
    setJobButtonsDisabled(false);
  }
}

/** 处理自定义跑批参数抽屉表单提交 */
export async function handleCustomBatchSubmit(ev) {
  ev.preventDefault();
  const mode = document.getElementById("bc-universe").value;
  const rawSyms = document.getElementById("bc-symbols").value.trim();
  const symbols = rawSyms ? rawSyms.split(/[\s,，;；]+/).map((s) => s.trim()).filter(Boolean) : null;
  await handleRunBatch({
    universe: mode === "explicit" ? "all" : mode,
    sample: mode === "sample" ? parseInt(document.getElementById("bc-sample").value || "50", 10) : null,
    symbols: symbols?.length ? symbols : null,
    top_n: parseInt(document.getElementById("bc-top-n").value || "20", 10),
    ai_top: parseInt(document.getElementById("bc-ai-top").value || "5", 10),
    export_charts: parseInt(document.getElementById("bc-export-charts").value || "3", 10),
    skip_sync: document.getElementById("bc-skip-sync").checked,
    offline: document.getElementById("bc-offline").checked,
    as_of_date: document.getElementById("bc-as-of-date").value.trim() || null,
  });
}

/** 处理传统 Phase 3 AI 研判抽屉表单提交 */
export async function handleRunAI(ev) {
  ev.preventDefault();
  setJobButtonsDisabled(true);
  const rawSyms = document.getElementById("ai-run-symbols").value.trim();
  const symbols = rawSyms ? rawSyms.split(/[\s,，;；]+/).map((s) => s.trim()).filter(Boolean) : null;
  const body = {
    ai_top: parseInt(document.getElementById("ai-run-top").value || "5", 10),
    mock_llm: document.getElementById("ai-run-mock").checked,
    offline: document.getElementById("ai-run-offline").checked,
    as_of_date: document.getElementById("ai-run-date").value.trim() || null,
    symbols: symbols?.length ? symbols : null,
  };
  showBanner(`正在提交 Phase 3 AI 研判任务（Top ${body.ai_top}，${body.mock_llm ? "Mock 演练" : "在线 LLM"}）...`, "info", 10);
  try {
    const job = await postJSON("/api/actions/run-ai", body);
    state.activeBatchJobId = job.job_id;
    showBanner(`AI 研判任务已启动 (${job.job_id})：${job.stage} (${job.progress_pct}%)`, "info", job.progress_pct, job.logs);
    startBatchPolling(job.job_id);
  } catch (err) {
    showBanner(`启动 AI 研判失败：${err.message}`, "error");
    setJobButtonsDisabled(false);
  }
}

/** 渲染 Bridge 抽屉内的 LLM、待研判包与本地决策状态条 */
export function renderBridgeStatus(bridgeStatus) {
  const bar = document.getElementById("bridge-status-bar");
  if (!bar) return;
  const bs = bridgeStatus || {};
  const pp = bs.pending_pack || {};
  const ld = bs.local_decisions || {};
  const llmPart = bs.llm_configured
    ? `<span class="badge pass">LLM 已配置 (${escHtml(bs.llm_model || "-")})</span>`
    : `<span class="badge downgrade">LLM 未配置 Key（可用 Mock 或 Bridge）</span>`;
  const packPart = pp.exists
    ? `<span class="badge accent">待研判包就绪：${pp.candidate_count || 0} 只 (${escHtml(pp.as_of_date || "-")} · ${escHtml(pp.prompt_version || "-")})</span>`
    : `<span class="badge">尚未生成 pending_ai_pack.json</span>`;
  const decPart = ld.exists
    ? `<span class="badge pass">本地决策文件就绪：${ld.decision_count || 0} 条 (${escHtml(ld.as_of_date || "-")})</span>`
    : `<span class="badge">本地暂无 antigravity_decisions.json</span>`;
  bar.innerHTML = `${llmPart}${packPart}${decPart}`;
}

/** 预览待研判包 pending_ai_pack.json */
export async function handleViewPendingPack() {
  const pre = document.getElementById("bridge-pack-preview");
  if (!pre) return;
  if (pre.style.display === "block" && state.pendingPackCache) {
    pre.style.display = "none";
    return;
  }
  try {
    const res = await fetchJSON("/api/bridge/pending-pack?include_raw=true");
    if (!res.exists) return showBanner(res.message || "尚未生成 pending_ai_pack.json", "error");
    state.pendingPackCache = res;
    pre.textContent =
      `# ${res.file} | pack_id=${res.pack_id} | as_of_date=${res.as_of_date} | prompt=${res.prompt_version} | 候选=${res.candidate_count}只` +
      (Number(res.watchlist_added_count || 0) > 0 ? ` (Top${res.top_n_count ?? "-"}+自选${res.watchlist_added_count})` : "") +
      "\n" +
      (res.items_summary || [])
        .map((x) => {
          const srcTag = x.selection_source === "watchlist_only" ? "[自选]" : x.selection_source?.includes("watchlist") ? "[Top+自选]" : "[Top]";
          return `  #${x.rank ?? "-"} ${srcTag} ${x.symbol} ${x.name} | 收:${x.latest_close} | 主线:${x.main_concept} | 综合分:${x.final_score} | PE:${x.pe_ttm ?? "-"} | 新闻:${x.news_count}条`;
        })
        .join("\n") +
      "\n\n--- JSON 预览（前 4000 字符，点上方「复制待研判 JSON」可复制完整包）---\n" +
      JSON.stringify(res.pack, null, 2).slice(0, 4000);
    pre.style.display = "block";
  } catch (err) {
    showBanner(`读取待研判包失败：${err.message}`, "error");
  }
}

/** 复制完整 pending_ai_pack.json 到剪贴板 */
export async function handleCopyPendingPack() {
  try {
    const res = state.pendingPackCache || (await fetchJSON("/api/bridge/pending-pack?include_raw=true"));
    if (!res.exists || !res.pack) return showBanner(res.message || "尚未生成 pending_ai_pack.json", "error");
    state.pendingPackCache = res;
    const rawText = JSON.stringify(res.pack, null, 2);
    const copied = await copyTextWithFallback(rawText, document.getElementById("bridge-pack-preview"));
    showBanner(
      copied
        ? `已复制完整 pending_ai_pack.json（${res.candidate_count} 只候选，${(rawText.length / 1024).toFixed(1)} KB）到剪贴板。`
        : "当前环境不支持自动写剪贴板，已展开完整 JSON 供手动复制。",
      copied ? "success" : "info"
    );
  } catch (err) {
    showBanner(`复制待研判包失败：${err.message}`, "error");
  }
}

/** Bridge 外部 AI 决策导入（供手动抽屉与操作台 Step 3 共用） */
export async function handleBridgeImport(useLocalFile) {
  const btns = ["btn-bridge-import-local", "btn-bridge-import-paste", "btn-pm-bridge-step3"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  btns.forEach((b) => { b.disabled = true; });
  const modelName = document.getElementById("bi-model-name")?.value.trim() || "antigravity-gemini";
  const runBacktest = document.getElementById("bi-run-backtest") ? document.getElementById("bi-run-backtest").checked : true;
  const pastedJson = document.getElementById("bi-json-input")?.value.trim() || "";

  if (!useLocalFile && !pastedJson) {
    showBanner("请先在文本框中粘贴决策 JSON，或点击「一键导入本地 antigravity_decisions.json」。", "error");
    btns.forEach((b) => { b.disabled = false; });
    return;
  }

  showBanner("正在执行 Bridge 导入（Schema 校验 → UMP 短线陷阱裁判 → SQLite 真实入库 → 刷新全套图与回测）...", "info");
  try {
    const res = await postJSON("/api/bridge/import", {
      use_local_file: useLocalFile,
      decisions_json: useLocalFile ? null : pastedJson,
      model_name: modelName,
      run_backtest: runBacktest,
      strict: true,
    });
    showBanner(
      `Bridge 导入成功（run_id=${res.run_id}）：真实入库 ${res.imported_count ?? res.evaluated_count ?? 0} 条，UMP 裁决=${JSON.stringify(res.ump_summary || {})}`,
      "success"
    );
    if (!useLocalFile && document.getElementById("bi-json-input")) document.getElementById("bi-json-input").value = "";
    if (_deps.refreshAfterJob) await _deps.refreshAfterJob();
  } catch (err) {
    showBanner(`Bridge 导入失败：${err.message}`, "error");
  } finally {
    btns.forEach((b) => { b.disabled = false; });
  }
}

/** 轮询后台任务进度，完整支持 completed / blocked / failed 终态 */
export function startBatchPolling(jobId) {
  if (state.batchPollTimer) clearInterval(state.batchPollTimer);
  const stopPolling = () => {
    if (state.batchPollTimer) {
      clearInterval(state.batchPollTimer);
      state.batchPollTimer = null;
    }
    setJobButtonsDisabled(false);
  };

  const poll = async () => {
    try {
      const job = await fetchJSON(`/api/actions/jobs/${encodeURIComponent(jobId)}`);
      if (job.status === "completed") {
        stopPolling();
        const r = job.result || {};
        if (job.task_type === "postmarket_bridge_export") {
          if (r.antigravity_prompt) {
            state.lastAntigravityPrompt = r.antigravity_prompt;
            const pre = document.getElementById("pm-prompt-preview");
            if (pre) {
              pre.textContent = r.antigravity_prompt;
              pre.style.display = "block";
            }
          }
          const pack = r.step3_bridge_export || {};
          showBanner(
            `模式 B 盘后导出完成（耗时 ${r.elapsed_sec ?? "-"}s）：产出 ${r.step2_funnel?.candidate_count ?? 0} 只主线候选，` +
              `导出 ${pack.candidate_count ?? 0} 只至 pending_ai_pack.json，Step 2 核查指令已解锁！`,
            "success",
            100,
            job.logs
          );
        } else if (job.task_type === "postmarket_api_full") {
          const ai = r.step3_ai || {};
          showBanner(
            `模式 A 盘后全自动闭环完成（耗时 ${r.elapsed_sec ?? "-"}s）：AI 研判 ${ai.evaluated_count ?? 0} 只，` +
              `刷新缠论图 ${(r.refreshed_charts || []).length} 张，UMP=${JSON.stringify(ai.ump_summary || {})}`,
            "success",
            100,
            job.logs
          );
        } else if (job.task_type === "ai_decision_pipeline") {
          showBanner(
            `Phase 3 AI 研判完成（耗时 ${r.elapsed_sec ?? "-"}s）：共研判 ${r.evaluated_count ?? 0} 只，UMP=${JSON.stringify(r.ump_summary || {})}`,
            "success",
            100,
            job.logs
          );
        } else {
          const pack = r.step3_bridge_export || {};
          showBanner(
            `一键全主板跑批完成（耗时 ${r.elapsed_sec ?? "-"}s）：产出 ${r.step2_funnel?.candidate_count ?? 0} 只主线热股，已导出 ${pack.candidate_count ?? 0} 只至 pending_ai_pack.json`,
            "success",
            100,
            job.logs
          );
        }
        state.pendingPackCache = null;
        if (_deps.refreshAfterJob) await _deps.refreshAfterJob();
        if (job.params?.scan_limit_up && _deps.refreshLimitUp) _deps.refreshLimitUp().catch(() => {});
      } else if (job.status === "blocked") {
        stopPolling();
        const reason = job.result?.data_gate_reason || "全市场盘后行情覆盖率未达门禁阈值";
        showBanner(
          `⛔ 数据门禁已阻断盘后任务 (${job.job_id})：${reason}。请检查行情数据源后重试，或显式勾选「忽略数据门禁」后再复跑。`,
          "blocked",
          job.progress_pct,
          job.logs
        );
        if (_deps.refreshOverviewOnly) await _deps.refreshOverviewOnly().catch(() => {});
      } else if (job.status === "failed") {
        stopPolling();
        showBanner(`后台任务失败：${job.error || "未知错误"}`, "error", job.progress_pct, job.logs);
      } else {
        showBanner(`后台任务进行中 (${job.job_id})：${job.stage} (${job.progress_pct}%)`, "info", job.progress_pct, job.logs);
      }
    } catch (err) {
      stopPolling();
      showBanner(`轮询任务状态失败：${err.message}`, "error");
    }
  };
  state.batchPollTimer = setInterval(poll, 1800);
}
