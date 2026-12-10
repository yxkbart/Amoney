/* 每日 3 分钟聚焦行动台（Daily Focus Plan）：只读感知空仓/持仓 + 四池收敛 3~4 支焦点股 + 两段式右侧建仓步骤卡 */

import { ENTRY_MODE_LABELS, escHtml, fetchJSON, fmtMoney, fmtPct, postJSON, showBanner, state } from "./core.js";

const _deps = {
  onStockCheckup: null,
};

/** 装配跨模块回调（严格遵循无环 DAG，仅由 app.js 注入） */
export function registerFocusPlanDeps(deps = {}) {
  if (typeof deps.onStockCheckup === "function") {
    _deps.onStockCheckup = deps.onStockCheckup;
  }
}

/** 将聚焦计划来源标识转为中文徽章 */
function formatSourceLabel(source) {
  const map = {
    antigravity_bridge: "Antigravity AI 终审定榜",
    llm_auto: "LLM API 终审定榜",
    rule_auto: "六池规则初筛（待AI终审）",
  };
  return map[source] || source || "规则初筛";
}

/** 渲染单只焦点股的两段式右侧建仓或单笔强攻步骤条 */
function renderStagedBox(staged, keyPrices, isWatchOnly, pick = {}) {
  const sp = staged || {};
  const kp = keyPrices || {};
  const isBurstTrack =
    String(pick.strategy_track || "").toLowerCase() === "burst_swing" ||
    String(pick.strategy_track || "").toLowerCase() === "limit_up_relay" ||
    (Array.isArray(pick.pool_sources) &&
      pick.pool_sources.some((s) => String(s).startsWith("爆发") || String(s) === "打板黄金"));
  if (isWatchOnly) {
    const refSh = Number(sp.initial_shares || sp.total_target_shares || 0);
    const refAmt = Number(sp.initial_amount || sp.total_buy_amount || 0);
    const headTxt =
      isBurstTrack && pick.regime_defense_warn
        ? "🟨 当前状态：非绿灯防御观望（短线爆发仅在 >=4/5 绿灯下开仓）"
        : "🛑 当前状态：空仓观望 / 仅作备选（暂不开仓）";
    const subLine =
      isBurstTrack && pick.regime_defense_warn && refSh > 0
        ? `绿灯重启参考单笔 <strong>${refSh} 股</strong>（约 ¥${fmtMoney(refAmt)}）｜ -5%参考止损位 <strong>¥${escHtml(kp.trial_stop_loss_price ?? "-")}</strong>`
        : `参考防守止损位：<strong>¥${escHtml(kp.trial_stop_loss_price ?? "-")}</strong> ｜ 严禁在大盘红灯或持仓未清时开新仓`;
    return `<div class="focus-staged-box watch-only">
      <div class="focus-staged-head">${headTxt}</div>
      <div class="focus-staged-line">${subLine}</div>
    </div>`;
  }
  const isExplicitSingleShot = sp.mode === "single_shot" && !sp.fallback_single_shot;

  if (isExplicitSingleShot || (isBurstTrack && !sp.can_split)) {
    const sh = Number(sp.initial_shares || sp.total_target_shares || 0);
    const amt = Number(sp.initial_amount || sp.total_buy_amount || 0);
    const stopPx = sp.trial_stop_loss_price ?? kp.trial_stop_loss_price ?? "-";
    const maxLoss = Number(sp.trial_max_loss_yuan || 0);
    const defenseNote = pick.regime_defense_warn
      ? "🟨 非绿灯（震荡/未知市）慎用满仓追高，仅限绿灯强势转强确认！"
      : "上涨守 MA5/涨停锁仓，冲高滞涨长上影或跌破 MA5 即撤（Momentum Ride）。";
    return `<div class="focus-staged-box single-shot">
      <div class="focus-staged-head">⚡ 短线强转强 · 条件单单笔满仓击球（不拆两段）</div>
      <div class="focus-staged-line">确认满仓 <strong>${sh} 股</strong>（约 ¥${fmtMoney(amt)}）｜ -5%硬止损 <strong>¥${escHtml(stopPx)}</strong>（最大亏约 ¥${fmtMoney(maxLoss)}）</div>
      <div class="focus-staged-sub">${escHtml(defenseNote)}</div>
    </div>`;
  }
  if (sp.fallback_single_shot || !sp.can_split) {
    const sh = Number(sp.initial_shares || sp.total_target_shares || 0);
    const amt = Number(sp.initial_amount || sp.total_buy_amount || 0);
    const stopPx = sp.trial_stop_loss_price ?? kp.trial_stop_loss_price ?? "-";
    const maxLoss = Number(sp.trial_max_loss_yuan || 0);
    return `<div class="focus-staged-box fallback-single">
      <div class="focus-staged-head">⚠️ 1 手高价股自动降级（物理不可拆两段）</div>
      <div class="focus-staged-line">单笔可买 <strong>${sh} 股</strong>（约 ¥${fmtMoney(amt)}）｜ -5%硬止损 <strong>¥${escHtml(stopPx)}</strong>（最大亏约 ¥${fmtMoney(maxLoss)}）</div>
      <div class="focus-staged-sub">${escHtml(sp.note || "仅够 1 手容错率较低，须极严控入场或直接放弃。")}</div>
    </div>`;
  }

  const initSh = Number(sp.initial_shares || 0);
  const initAmt = Number(sp.initial_amount || 0);
  const addonSh = Number(sp.addon_shares || 0);
  const addonAmt = Number(sp.addon_amount || 0);
  const totSh = Number(sp.total_target_shares || initSh + addonSh);
  const minProf = ((Number(sp.addon_min_profit_pct || 0.015)) * 100).toFixed(1);
  const trialStop = sp.trial_stop_loss_price ?? kp.trial_stop_loss_price ?? "-";
  const trialLoss = Number(sp.trial_max_loss_yuan || 0);
  const addonRef = sp.addon_ref_price ?? kp.addon_ref_price ?? "-";
  const postStop = sp.post_addon_stop_price ?? kp.post_addon_stop_price ?? "-";
  const feeTotal = Number(sp.total_roundtrip_fee || 0);

  return `<div class="focus-staged-box two-stage">
    <div class="focus-staged-head">🎯 两段式右侧建仓（终态单票满仓 ${totSh} 股 · 往返总费约 ¥${feeTotal.toFixed(1)}）</div>
    <div class="focus-staged-steps">
      <div class="staged-step">
        <span class="step-tag s1">① 底仓试错</span>
        <span>买 <strong>${initSh} 股</strong>（约 ¥${fmtMoney(initAmt)}）｜ -5%硬止损 <strong>¥${escHtml(trialStop)}</strong>（错则仅亏约 ¥${fmtMoney(trialLoss)}）</span>
      </div>
      <div class="staged-step">
        <span class="step-tag s2">② 右侧加仓</span>
        <span>仅底仓浮盈 <strong>≥ +${minProf}%</strong>（约 ¥${escHtml(addonRef)}）且 T+0尾盘/T+1 放量确认，补 <strong>${addonSh} 股</strong>（约 ¥${fmtMoney(addonAmt)}）</span>
      </div>
      <div class="staged-step">
        <span class="step-tag s3">🛡️ 止损上移</span>
        <span>加仓成交后综合止损立刻上移至 <strong>¥${escHtml(postStop)}</strong>（严禁亏损补仓！）</span>
      </div>
    </div>
  </div>`;
}

/** 渲染持仓应对优先横幅（仅在 account_mode === "holding_stock" 时显示） */
function renderHoldingPriorityCard(holdingPlan) {
  if (!holdingPlan || !holdingPlan.symbol) return "";
  const pnl = holdingPlan.pnl_pct;
  const pnlHtml = pnl !== null && pnl !== undefined ? fmtPct(pnl) : "-";
  return `<div class="focus-holding-banner">
    <div class="focus-holding-title">
      <strong>📌 持仓应对优先（单票上限 MAX=1）：${escHtml(holdingPlan.symbol)} ${escHtml(holdingPlan.name || "")}</strong>
      <span>持仓 ${Number(holdingPlan.shares || 0)} 股 ｜ 成本 ¥${escHtml(holdingPlan.cost_price ?? "-")} ｜ 现价 ¥${escHtml(holdingPlan.current_price ?? "-")} ｜ 浮盈亏 ${pnlHtml} ｜ 硬止损 ¥${escHtml(holdingPlan.hard_stop_price ?? "-")}</span>
    </div>
    <div class="focus-holding-advice">${escHtml(holdingPlan.addon_or_defense_advice || "")}</div>
  </div>`;
}

/** 将 DailyFocusPlan 渲染至 #daily-focus-section（同时导出供 Node.js 离线契约测试） */
export function renderDailyFocusPlan(planData) {
  const sec = document.getElementById("daily-focus-section");
  const metaEl = document.getElementById("focus-meta");
  const accountEl = document.getElementById("focus-account-bar");
  const macroEl = document.getElementById("focus-macro-brief");
  const holdingEl = document.getElementById("focus-holding-wrap");
  const cardsEl = document.getElementById("focus-cards-grid");
  const elimBtn = document.getElementById("btn-toggle-focus-eliminated");
  const elimListEl = document.getElementById("focus-eliminated-list");
  if (!sec || !cardsEl) return;

  const plan = planData && planData.plan ? planData.plan : planData;
  if (!plan || !plan.plan_date) {
    if (metaEl) metaEl.textContent = "尚未生成每日聚焦行动台，请点击右侧「刷新聚焦行动台」或先运行盘后选股。";
    if (accountEl) accountEl.innerHTML = "";
    if (macroEl) macroEl.textContent = "";
    if (holdingEl) holdingEl.innerHTML = "";
    cardsEl.innerHTML = '<div class="focus-empty-hint">暂无每日聚焦标的，点击右上角「🔄 刷新聚焦行动台」立即汇总四池并生成 3~4 支次日焦点卡。</div>';
    if (elimBtn) elimBtn.style.display = "none";
    if (elimListEl) elimListEl.innerHTML = "";
    return;
  }

  const acc = plan.account_snapshot || {};
  const stats = plan.pool_funnel_stats || {};
  const regime = plan.market_regime || {};
  const picks = Array.isArray(plan.focus_picks) ? plan.focus_picks : [];
  const elims = Array.isArray(plan.eliminated_warnings) ? plan.eliminated_warnings : [];
  const isHolding = acc.account_mode === "holding_stock";

  const isAiReviewed = plan.source === "antigravity_bridge" || plan.source === "llm_auto";
  const reviewBadge = document.getElementById("focus-review-badge");
  if (reviewBadge) {
    reviewBadge.className = isAiReviewed ? "badge pass" : "badge downgrade";
    reviewBadge.textContent = isAiReviewed ? "✅ AI 终审定榜" : "⚠️ 规则初筛（待AI终审）";
  }

  if (metaEl) {
    const mergedCnt = Number(stats.dedup_merged_count || 0);
    const elimCnt = Number(stats.final_eliminated_count ?? elims.length);
    const mlCnt = Number(stats.mainline_unique_count || 0);
    const hotCnt = Number(stats.hot_list_pool_count || 0);
    const detailPart = mlCnt || hotCnt ? `（含主线 ${mlCnt} / 热榜飙升 ${hotCnt} / 爆发 ${Number(stats.burst_pool_count || 0)} / V2 ${Number(stats.v2_pool_count || 0)}）` : "";
    metaEl.textContent = `基准日 ${plan.plan_date} ｜ 来源：${formatSourceLabel(plan.source)} ｜ 六池去重 ${mergedCnt} 股${detailPart} → 排雷淘汰 ${elimCnt} 股 → 聚焦 ${picks.length} 股`;
  }

  if (accountEl) {
    const modeCls = isHolding ? "mode-holding" : "mode-empty";
    const modeTxt = isHolding ? "📌 持仓应对中 (MAX=1)" : "💰 空仓待机 (短线热点优先)";
    const regColor = escHtml(regime.color || "yellow");
    const regLabel = escHtml(regime.label || "大盘待校准");
    const repoPill = isHolding ? "" : '<span class="focus-pill">🏦 空仓过夜 14:55前配1天逆回购</span>';
    accountEl.innerHTML = `
      <span class="focus-pill ${modeCls}">${modeTxt}</span>
      <span class="focus-pill">可用现金 <strong>¥${fmtMoney(acc.available_cash ?? 0)}</strong> / 总资产 ¥${fmtMoney(acc.total_assets ?? 0)}</span>
      <span class="focus-pill regime-${regColor}">大盘：${regLabel}</span>
      ${repoPill}
    `;
  }

  if (macroEl) {
    macroEl.textContent = plan.macro_brief || acc.guidance || "";
  }

  if (holdingEl) {
    holdingEl.innerHTML = renderHoldingPriorityCard(plan.holding_action_plan);
  }

  if (!picks.length) {
    cardsEl.innerHTML = '<div class="focus-empty-hint">当前无可推荐焦点股（可能受大盘红灯弱市或全池触发排雷红线影响），请严格执行空仓观望。</div>';
  } else {
    cardsEl.innerHTML = picks.map((p) => {
      const sourcesHtml = (p.pool_sources || []).map((s) => {
        const txt = String(s || "");
        let extraCls = "";
        if (txt.startsWith("⚡双榜") || txt.startsWith("热股") || txt.startsWith("飙升")) extraCls = " hot-src";
        else if (txt.startsWith("跨") || txt.startsWith("主线")) extraCls = " ml-src";
        return `<span class="focus-src-tag${extraCls}">${escHtml(txt)}</span>`;
      }).join("");
      const firstBadge = p.is_first_entry_10d ? '<span class="focus-src-tag first-entry">首登</span>' : "";
      const isBurst = String(p.strategy_track || "").toLowerCase() === "burst_swing";
      const trackBadge = isBurst ? '<span class="focus-src-tag burst-track">⚡ 爆发短线</span>' : "";
      const lossWarnBadge = p.burst_loss_warn ? '<span class="focus-src-tag loss-warn">⚠️ 亏损仅短博</span>' : "";
      const defWarnBadge = p.regime_defense_warn ? '<span class="focus-src-tag defense-warn">🟨 非绿灯防高面</span>' : "";
      const isWatch = p.entry_mode === "watch_only" || regime.level === "weak" || isHolding;
      const modeLbl = ENTRY_MODE_LABELS[p.entry_mode] || p.entry_mode || "分时承接低吸";
      const pctHtml = p.pct_chg_1d !== null && p.pct_chg_1d !== undefined ? fmtPct(p.pct_chg_1d) : "-";
      const kp = p.key_prices || {};
      const stagedHtml = renderStagedBox(p.staged_position, kp, isWatch, p);
      const tierCls = escHtml(p.tier || "backup");

      return `<article class="focus-card tier-${tierCls}">
        <div class="focus-card-top">
          <div class="focus-tier-row">
            <span class="focus-tier-badge ${tierCls}">${escHtml(p.tier_label || `#${p.rank}`)}</span>
            <span class="focus-mode-chip">${escHtml(modeLbl)}</span>
          </div>
          <div class="focus-stock-head">
            <div>
              <strong class="focus-sym">${escHtml(p.symbol)}</strong>
              <span class="focus-name">${escHtml(p.name || "")}</span>
            </div>
            <div class="focus-price-box">
              <span class="focus-px">¥${escHtml(p.latest_close ?? "-")}</span>
              <span class="focus-chg">${pctHtml}</span>
            </div>
          </div>
          <div class="focus-tags-row">
            <span class="focus-concept-tag">${escHtml(p.main_concept || "主板趋势")}</span>
            ${trackBadge}${sourcesHtml}${firstBadge}${lossWarnBadge}${defWarnBadge}
          </div>
        </div>
        <div class="focus-fin-line">📊 财报：${escHtml(p.financial_brief || "待补查")} ｜ 量化 ${escHtml(p.quant_score ?? "-")}${p.ai_score !== null && p.ai_score !== undefined ? ` / AI ${escHtml(p.ai_score)}` : ""}</div>
        <p class="focus-thesis">${escHtml(p.one_line_thesis || "")}</p>
        ${stagedHtml}
        <div class="focus-rules-mini">
          <div><span class="rule-lbl ok">触发</span>${escHtml(p.action_trigger || "")}</div>
          <div><span class="rule-lbl warn">放弃</span>${escHtml(p.abandon_condition || "")}</div>
        </div>
        <div class="focus-card-foot">
          <span class="muted">支撑 ¥${escHtml(kp.support_price ?? "-")} ｜ 压力 ¥${escHtml(kp.resistance_price ?? "-")}</span>
          <div class="focus-card-actions">
            <a class="btn-tiny" href="${escHtml(p.chart_url || `/api/stocks/${p.symbol}/chart`)}" target="_blank" rel="noopener">缠论图</a>
            <button type="button" class="btn-tiny focus-detail-btn" data-focus-sym="${escHtml(p.symbol)}">体检详情</button>
          </div>
        </div>
      </article>`;
    }).join("");

    cardsEl.querySelectorAll(".focus-detail-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sym = btn.dataset.focusSym;
        if (sym && typeof _deps.onStockCheckup === "function") {
          _deps.onStockCheckup(sym);
        }
      });
    });
  }

  if (elimBtn && elimListEl) {
    if (elims.length > 0) {
      elimBtn.style.display = "inline-flex";
      elimBtn.textContent = `🚫 查看已帮您排雷淘汰的热门股 (${elims.length} 支)`;
      elimListEl.innerHTML = elims.map((e) => `
        <div class="focus-elim-item">
          <span class="elim-rank">${escHtml(e.rank_hint || "候选")}</span>
          <strong>${escHtml(e.symbol)} ${escHtml(e.name || "")}</strong>
          <span class="elim-reason">${escHtml(e.reject_reason || "")}</span>
        </div>
      `).join("");
    } else {
      elimBtn.style.display = "none";
      elimListEl.style.display = "none";
      elimListEl.innerHTML = "";
    }
  }
}

/** 加载最新每日聚焦行动台 */
export async function loadFocusPlan(asOfDate = "") {
  try {
    const q = asOfDate ? `?as_of_date=${encodeURIComponent(asOfDate)}` : "";
    const data = await fetchJSON(`/api/focus-plan${q}`);
    state.focusPlanData = data;
    renderDailyFocusPlan(data);
    return data;
  } catch (err) {
    const metaEl = document.getElementById("focus-meta");
    if (metaEl) metaEl.textContent = `加载聚焦行动台失败：${err.message}`;
    return null;
  }
}

/** 点击按钮立即重算并刷新每日聚焦行动台 */
export async function handleRefreshFocusPlan() {
  const btn = document.getElementById("btn-refresh-focus-plan");
  if (btn) btn.disabled = true;
  try {
    const dt = document.getElementById("sel-date")?.value || "";
    const data = await postJSON("/api/focus-plan/refresh", { as_of_date: dt || null, max_picks: 4 });
    state.focusPlanData = data;
    renderDailyFocusPlan(data);
    const cnt = data?.plan?.focus_picks?.length || 0;
    showBanner(`已按最新实盘账本与六大候选池刷新「明日聚焦行动台」（聚焦 ${cnt} 支核心标的）。`, "success");
  } catch (err) {
    showBanner(`刷新明日聚焦行动台失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** 导出六池精筛 AI 终审包（Top 15 进攻 + 全部自选）并自动复制 Antigravity 终审提示词 */
export async function handleExportFocusAIReview() {
  const btn = document.getElementById("btn-focus-export-ai");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ 生成终审包...";
  }
  try {
    const dt = document.getElementById("sel-date")?.value || "";
    const data = await postJSON("/api/focus-plan/export-ai-review", { as_of_date: dt || null, max_picks: 4 });
    let copied = false;
    if (data.prompt && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(data.prompt);
        copied = true;
      } catch {
        copied = false;
      }
    }
    const copyHint = copied
      ? "终审提示词已自动复制到剪贴板，直接粘贴发给 Antigravity 即可由 AI 定榜 3+1！"
      : "精筛包已落盘至 data_store/focus_ai_review_pack.json，可在对话框直接让 Antigravity 读取并定榜 3+1。";
    showBanner(
      `已导出六池 AI 终审包（进攻精筛 ${data.attack_count || 0} 只 + 自选 ${data.watchlist_count || 0} 只）。${copyHint}`,
      "success"
    );
  } catch (err) {
    showBanner(`导出 AI 终审包失败：${err.message}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🤖 导出AI终审包";
    }
  }
}
