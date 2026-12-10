/* 独立反量化打板观察雷达 V2（纯技术去财报）+ 盘中突发放量起爆雷达 + 分组胜率自证回测模块 */

import {
  escHtml,
  fetchJSON,
  fmtNum,
  fmtPct,
  hotBadge,
  postJSON,
  showBanner,
  state,
  switchTab,
} from "./core.js";

const MODEL_ORDER = ["M1+", "M1", "M2", "M3", "M4", "M5", "OTHER_GOLD", "VETOED_CONTROL"];
const MODEL_LABELS = {
  "M1+": "M1+ 顶级温和放量板",
  M1: "M1 黄金换手首板/二板",
  M2: "M2 烂板分歧弱转强",
  M3: "M3 四板以上真龙",
  M4: "M4 超跌低筹首板(CYQ<35%)",
  M5: "M5 低位放量起爆首板(vr5>=2.5x)",
  OTHER_GOLD: "其他黄金池",
  VETOED_CONTROL: "VETOED_CONTROL 雷区对照组",
};

const SESSION_PHASE_LABELS = {
  pre_market: "盘前(按完整日口径)",
  auction: "集合竞价",
  morning: "早盘实时交易中",
  midday_break: "午间休市(55%量能进度)",
  afternoon: "午后实时交易中",
  post_market: "盘后收盘口径(100%量能)",
};

let _deps = {
  onStockCheckup: null,
};

/** 注入单股体检回调，保持依赖严格无环 */
export function registerLimitUpDeps(deps = {}) {
  _deps = { ..._deps, ...deps };
}

/** 并行加载盘后打板雷达缓存、盘中突发放量雷达缓存与历史打板胜率自证回测 */
export async function loadLimitUpRadar() {
  const radarTask = fetchJSON("/api/limit-up/radar")
    .then((data) => renderLimitUpRadar(data))
    .catch((err) => {
      const el = document.getElementById("lu-regime-gate");
      if (el) el.textContent = `加载打板观察雷达失败：${err.message}`;
    });
  const surgeTask = fetchJSON("/api/limit-up/intraday-surge")
    .then((data) => {
      state.intradaySurgeData = data;
      renderIntradaySurge(data);
    })
    .catch((err) => {
      const el = document.getElementById("surge-regime-gate");
      if (el) el.textContent = `加载盘中放量起爆雷达失败：${err.message}`;
    });
  const btTask = loadLimitUpBacktest();
  await Promise.all([radarTask, surgeTask, btTask]);
}

/** 触发实时盘中突发放量拉升 / 试盘反包扫描 */
export async function handleScanIntradaySurge() {
  const btn = document.getElementById("btn-scan-intraday-surge");
  const scopeSel = document.getElementById("sel-surge-scope");
  const scope = scopeSel ? scopeSel.value : "hot_mainline";
  if (btn) btn.disabled = true;
  showBanner("正在按 A 股 U 型分时进度归一化扫描盘中突发放量起爆与巨量试盘反包标的...", "info");
  try {
    const res = await postJSON("/api/actions/scan-intraday-surge", {
      scope,
      max_symbols: scope === "mainboard_active" ? 300 : 260,
    });
    state.intradaySurgeData = res;
    renderIntradaySurge(res);
    showBanner(
      `盘中突发放量扫描完成（${res.trade_date || "-"}，耗时 ${fmtNum(res.elapsed_sec, 1)}s）：` +
        `扫描 ${res.scanned_count || 0} 只，冲板起爆 ${res.surge_count || 0} 只，试盘反包 ${res.trial_rebound_count || 0} 只。`,
      res.regime_gate && res.regime_gate.allow_attack === false ? "warn" : "success"
    );
  } catch (err) {
    showBanner(`盘中放量起爆扫描失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function bindCheckupButtons(tbody, selector, strategyTrack = null) {
  tbody.querySelectorAll(selector).forEach((b) => {
    b.addEventListener("click", () => {
      const sym = b.dataset.sym;
      if (!sym) return;
      switchTab("candidates");
      const inp = document.getElementById("inp-checkup-symbol");
      if (inp) inp.value = sym;
      if (_deps.onStockCheckup) _deps.onStockCheckup(sym, strategyTrack ? { strategyTrack } : undefined);
    });
  });
}

/** 渲染盘中突发放量拉升冲板池与巨量试盘反包池 */
export function renderIntradaySurge(data) {
  const d = data || state.intradaySurgeData || {};
  const metaEl = document.getElementById("surge-meta-text");
  const gateEl = document.getElementById("surge-regime-gate");
  const phaseEl = document.getElementById("surge-phase-text");
  const tabLive = document.getElementById("tab-surge-live");
  const tabTrial = document.getElementById("tab-surge-trial");
  const tbody = document.querySelector("#lu-surge-table tbody");
  if (!tbody) return;

  const view = state.intradaySurgeView || "surge";
  const surgeList = d.surge_candidates || [];
  const trialList = d.trial_rebound_candidates || [];
  if (tabLive) tabLive.textContent = `🚀 盘中突发放量拉升 (+3%~+8.8%) (${surgeList.length})`;
  if (tabTrial) tabTrial.textContent = `📌 巨量试盘反包池 (仙人指路) (${trialList.length})`;

  const gate = d.regime_gate || {};
  if (gateEl) {
    const scopeLbl = d.scope === "mainboard_active" ? "全主板活跃池" : "热股飙升+主线+自选极速池";
    const vetoInfo = d.mine_vetoed_count ? ` ｜ 已剔除扫雷红牌 ${d.mine_vetoed_count} 只` : "";
    gateEl.textContent = `${gate.gate_advice || "独立纯技术盘中异动雷达（2 万元单票满仓口径，红灯防守严禁追高）"}${d.has_data ? ` ｜ 范围：${scopeLbl}${vetoInfo}` : ""}`;
  }
  if (metaEl) {
    metaEl.textContent = d.has_data
      ? `交易日 ${d.trade_date || "-"} ｜ 扫描 ${d.scanned_count || 0}/${d.pool_size || 0} 只 ｜ 起爆冲板 ${surgeList.length} 只 ｜ 试盘反包 ${trialList.length} 只 ｜ 耗时 ${fmtNum(d.elapsed_sec, 1)}s`
      : "纯技术去财报 · 2万元单票口径 · 仅留通达信扫雷红牌排雷";
  }
  if (phaseEl) {
    const pLabel = SESSION_PHASE_LABELS[d.session_phase] || d.session_phase || "-";
    const vfPct = d.vol_fraction !== undefined && d.vol_fraction !== null ? `${(Number(d.vol_fraction) * 100).toFixed(0)}%` : "-";
    phaseEl.textContent = d.has_data ? `时段：${pLabel} · U型分时量能进度 ${vfPct} · 更新 ${d.updated_at || "-"}` : "";
  }

  const rows = view === "trial" ? trialList : surgeList;
  if (!rows.length) {
    const emptyMsg = !d.has_data
      ? "暂无盘中突发放量扫描数据，请点击上方「⚡ 扫描盘中放量冲板」"
      : view === "trial"
        ? "当前扫描池无满足低位巨量长上影试盘（仙人指路）形态的标的"
        : "当前扫描池无满足突发放量起爆（+3%~+8.8% · 实时vr5>=2.2x · 强分时 · 换手<=18%）的标的";
    tbody.innerHTML = `<tr><td colspan="7" class="empty-hint">${escHtml(emptyMsg)}</td></tr>`;
    return;
  }

  tbody.innerHTML = rows.map((r) => {
    const pp = r.position_plan || {};
    const utilPct = pp.capital_utilization_pct ? `${(Number(pp.capital_utilization_pct) * 100).toFixed(1)}%` : "-";
    const posTxt = r.affordable ? `${pp.shares || 0} 股 (${utilPct})` : `<span class="neg">买不起 1 手</span>`;
    const mlBadges = (r.mainline_matched || []).slice(0, 2).map((c) => `<span class="badge accent" style="font-size:10px;">主线:${escHtml(c)}</span>`).join(" ");
    const hotHtml = hotBadge(r);
    const posTagsHtml = (r.pos_tags || []).slice(0, 3).map((t) => `<span class="badge ${t.includes("高位") ? "veto" : "good"}" style="font-size:10px;">${escHtml(t)}</span>`).join(" ");
    const warnHtml = (r.tech_warnings || []).map((w) => `<span class="badge" style="font-size:10px; background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.4);">${escHtml(w)}</span>`).join(" ");
    const estTurn = r.est_full_turnover_pct;
    const turnStyle = estTurn !== null && estTurn !== undefined && Number(estTurn) > 15 ? "color:#fbbf24; font-weight:600;" : "";
    const turnTxt = estTurn !== null && estTurn !== undefined ? `<span style="${turnStyle}">预估换${fmtNum(estTurn, 1)}%</span>` : "换手-";
    const vr5Cls = r.realtime_vr5 !== null && r.realtime_vr5 !== undefined && Number(r.realtime_vr5) >= 3.0 ? "badge hot" : "badge accent";
    const strPct = r.intraday_strength !== null && r.intraday_strength !== undefined ? `${(Number(r.intraday_strength) * 100).toFixed(0)}%` : "-";
    const maTxt = r.below_ma20 ? "C<MA20低位" : r.ma20_prev ? `MA20:${fmtNum(r.ma20_prev, 2)}` : "MA20-";
    const r20Txt = r.ret_20d_prev !== null && r.ret_20d_prev !== undefined ? ` · 前20日${fmtPct(r.ret_20d_prev)}` : "";
    return `<tr>
      <td><strong>${escHtml(r.symbol)}</strong><div class="muted">${escHtml(r.name)}</div>${hotHtml || mlBadges ? `<div style="margin-top:2px; display:flex; flex-wrap:wrap; gap:3px;">${hotHtml}${mlBadges}</div>` : ""}</td>
      <td><strong>${fmtNum(r.last_price, 2)}</strong><div>${fmtPct(r.pct_chg)} <span class="muted">(高${fmtPct(r.high_pct)})</span></div></td>
      <td><span class="${vr5Cls}">vr5 ${fmtNum(r.realtime_vr5, 2)}x</span><div class="muted" style="margin-top:2px;">${fmtNum(r.turnover_yi, 2)}亿 · ${turnTxt}</div></td>
      <td>强度 <strong>${strPct}</strong> <span class="muted">(回撤${fmtNum(r.pullback_from_high_pct, 1)}%)</span><div class="muted" style="font-size:11px; margin-top:2px;">${maTxt}${r20Txt}</div></td>
      <td>${posTxt}<div class="muted" style="font-size:11px;">硬止损参考 ${fmtNum(r.stop_loss_ref, 2)}</div></td>
      <td style="font-size:12px;"><div style="margin-bottom:3px;">${posTagsHtml} ${warnHtml}</div><div>${escHtml(r.action_rule || "-")}</div></td>
      <td><div style="display:flex;gap:4px;"><button type="button" class="btn-ghost btn-surge-checkup" data-sym="${escHtml(r.symbol)}">体检+图</button><button type="button" class="btn-ghost btn-surge-wl" data-sym="${escHtml(r.symbol)}" title="加入我的自选">☆自选</button></div></td>
    </tr>`;
  }).join("");
  bindCheckupButtons(tbody, ".btn-surge-checkup", "burst_swing");
  tbody.querySelectorAll(".btn-surge-wl").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        await postJSON("/api/watchlist", { symbol: b.dataset.sym, note: "盘中放量雷达" });
        b.textContent = "★已加";
        showBanner(`已将 ${b.dataset.sym} 加入自选观察`, "success");
      } catch (err) {
        showBanner(`加入自选失败：${err.message}`, "error");
      }
    });
  });
}

/** 拉取 GET /api/limit-up/backtest 并渲染分组胜率自证表与 186 日 Walk-Forward 基准 */
export async function loadLimitUpBacktest() {
  try {
    const useCalmGap = state.limitUpUseCalmGap !== false;
    const data = await fetchJSON(`/api/limit-up/backtest?use_calm_gap=${useCalmGap ? "true" : "false"}`);
    state.limitUpBacktestData = data;
    renderLimitUpBacktest(data);
  } catch (err) {
    const metaEl = document.getElementById("lu-bt-meta");
    if (metaEl) metaEl.textContent = `加载打板自证回测失败：${err.message}`;
  }
}

/** 基于 details 按 model_groups 与指定周期实时衍生计算盈亏比（无亏损笔返回 ∞） */
export function computeModelPayoffRatio(details, modelKey, horizonDays) {
  const rows = (Array.isArray(details) ? details : []).filter(
    (r) =>
      r &&
      r.status === "evaluated" &&
      Number(r.horizon_days) === Number(horizonDays) &&
      Array.isArray(r.model_groups) &&
      r.model_groups.includes(modelKey) &&
      r.stock_return_pct !== null &&
      r.stock_return_pct !== undefined
  );
  if (!rows.length) return { text: "-", title: "暂无已核算样本" };

  const wins = rows.map((r) => Number(r.stock_return_pct)).filter((v) => v > 0);
  const losses = rows.map((r) => Number(r.stock_return_pct)).filter((v) => v < 0);
  if (wins.length > 0 && losses.length === 0) {
    const avgW = wins.reduce((a, b) => a + b, 0) / wins.length;
    return { text: "∞", title: `全部 ${wins.length} 笔盈利（均盈 +${avgW.toFixed(2)}%），无亏损笔` };
  }
  if (wins.length === 0 && losses.length > 0) {
    const avgL = Math.abs(losses.reduce((a, b) => a + b, 0) / losses.length);
    return { text: "0.00", title: `无盈利笔，${losses.length} 笔亏损（均亏 -${avgL.toFixed(2)}%）` };
  }
  if (wins.length === 0 && losses.length === 0) {
    return { text: "-", title: "全部样本收益为 0%" };
  }
  const avgWin = wins.reduce((a, b) => a + b, 0) / wins.length;
  const avgLoss = Math.abs(losses.reduce((a, b) => a + b, 0) / losses.length);
  const ratio = avgLoss > 1e-9 ? avgWin / avgLoss : Infinity;
  return {
    text: Number.isFinite(ratio) ? ratio.toFixed(2) : "∞",
    title: `均盈 +${avgWin.toFixed(2)}% (${wins.length}笔) / 均亏 -${avgLoss.toFixed(2)}% (${losses.length}笔)`,
  };
}

const CONFIRM_THEAD_HTML = `<tr><th>模型分组</th><th>已成交 / 总信号 (跳过拆解)</th><th>扫板封死 / 炸板率</th><th>扣费净胜率</th><th>扣费均收益 / 中位</th><th>盈亏比 (PF)</th><th>均持仓天数</th><th>核按钮率</th><th>单笔最大亏</th></tr>`;
const HORIZON_THEAD_HTML = `<tr><th>模型分组</th><th>已核算 / 总信号</th><th>扣费净胜率</th><th>扣费均收益 / 中位</th><th>盈亏比(衍生)</th><th>次日均开盘溢价</th><th>可卖窗口均冲高</th><th>核按钮率</th><th>单笔最大亏</th></tr>`;

/** 渲染离线 186 日全主板 Walk-Forward 打板消融基准面板 */
export function renderWalkForwardBenchmark(wf) {
  const wrapEl = document.getElementById("lu-bt-wf-wrap");
  const titleEl = document.getElementById("lu-bt-wf-title");
  const bannerEl = document.getElementById("lu-bt-wf-banner");
  const tbody = document.querySelector("#lu-bt-wf-table tbody");
  if (!wrapEl || !tbody) return;

  if (!wf || !wf.available || !Array.isArray(wf.rows) || !wf.rows.length) {
    wrapEl.style.display = "none";
    return;
  }
  wrapEl.style.display = "block";
  const rng = Array.isArray(wf.eval_range) && wf.eval_range.length === 2 ? `${wf.eval_range[0]} ~ ${wf.eval_range[1]}` : "-";
  const cap = wf.account_capital ? `${Number(wf.account_capital).toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} 元` : "2 万元";
  if (titleEl) {
    titleEl.textContent = `🧭 ${wf.eval_dates_count || "-"} 日全主板 Walk-Forward 长期消融基准（${rng} · 样本 ${wf.total_limit_up_samples || 0} 笔 · 本金 ${cap}）`;
  }
  const v2 = wf.v2_trend_ref || null;
  if (bannerEl) {
    const v2Hint = v2
      ? `对标当前生产主力 V2_TREND（全样本 ${fmtPct(v2.full_ret_pct)} · MTM回撤 ${fmtNum(v2.daily_mtm_mdd_pct, 2)}% · PF ${fmtNum(v2.profit_factor, 2)}）`
      : "对标现行 V2_TREND 主力策略";
    bannerEl.textContent =
      `⚠️ 实证定性：纯日线打板在 ${wf.eval_dates_count || 186} 日全周期单槽位均未稳定跑赢主仓（唯一双正 M1 绿灯全年仅成交 3 笔、MC正率 73.8% < 85%）。` +
      `${v2Hint}，打板维持“绿灯观察辅助”定位，严禁替代主仓。`;
  }

  const renderRow = (r, isV2 = false) => {
    const badgeCls = isV2
      ? "hot"
      : ["LU_M1_GREEN", "LU_GOLD_V2", "LU_M5_LOW_SURGE"].includes(r.spec_id)
        ? "good"
        : r.spec_id === "LU_B0"
          ? "veto"
          : "accent";
    const pfTxt = r.profit_factor !== null && r.profit_factor !== undefined ? fmtNum(r.profit_factor, 2) : "-";
    const wrTxt = r.win_rate_pct !== null && r.win_rate_pct !== undefined ? `${fmtNum(r.win_rate_pct, 1)}%` : "-";
    const mddTxt = r.daily_mtm_mdd_pct !== null && r.daily_mtm_mdd_pct !== undefined ? `${fmtNum(r.daily_mtm_mdd_pct, 2)}%` : "-";
    const mcTxt = r.mc_positive_prob_pct !== null && r.mc_positive_prob_pct !== undefined ? `${fmtNum(r.mc_positive_prob_pct, 1)}%` : "—";
    const csTxt = isV2
      ? "—"
      : `${fmtPct(r.cs_avg_return_pct)} <span class="muted">(${r.cs_evaluated ?? 0}/${r.cs_signals ?? 0})</span>`;
    return `<tr${isV2 ? ' style="background:rgba(16,185,129,0.08);"' : ""}>
      <td><span class="badge ${badgeCls}">${escHtml(r.spec_id)}</span> <span class="muted">${escHtml(r.label)}</span></td>
      <td>${fmtPct(r.is_ret_pct)}</td>
      <td>${fmtPct(r.oos_ret_pct)}</td>
      <td><strong>${fmtPct(r.full_ret_pct)}</strong></td>
      <td>${mddTxt}</td>
      <td>${wrTxt} / ${pfTxt}</td>
      <td>${r.executed_trades ?? "-"} 笔</td>
      <td>${mcTxt}</td>
      <td>${csTxt}</td>
    </tr>`;
  };

  const wfHtml = wf.rows.map((r) => renderRow(r, false)).join("") + (v2 ? renderRow(v2, true) : "");
  tbody.innerHTML = wfHtml;
}

/** 渲染打板观察雷达分组胜率自证回测表（支持 CONFIRM 真实打板轨与 T+1/2/3 开盘轨） */
export function renderLimitUpBacktest(data) {
  const metaEl = document.getElementById("lu-bt-meta");
  const thead = document.querySelector("#lu-bt-model-table thead");
  const tbody = document.querySelector("#lu-bt-model-table tbody");
  const noteEl = document.getElementById("lu-bt-control-note");
  const gapWrap = document.getElementById("lu-bt-calm-gap-label");
  if (!tbody) return;

  const d = data || state.limitUpBacktestData || {};
  const horizonKey = state.limitUpBacktestHorizon || "CONFIRM";
  const isConfirmMode = horizonKey === "CONFIRM";
  if (thead) thead.innerHTML = isConfirmMode ? CONFIRM_THEAD_HTML : HORIZON_THEAD_HTML;
  if (gapWrap) gapWrap.style.display = isConfirmMode ? "inline-flex" : "none";

  const byModel = isConfirmMode ? (d.by_model_confirm || {}) : (d.by_model || {});
  const horizonDays = parseInt(horizonKey.replace("T+", ""), 10) || 2;
  const details = d.details || [];

  if (metaEl) {
    const slip = d.slippage_pct !== undefined ? `滑点 ${(Number(d.slippage_pct) * 100).toFixed(2)}%` : "";
    const modeTag = isConfirmMode
      ? `真实扫板+断板生命线 (E1+X1 · ${d.use_calm_gap === false ? "全竞价放行" : "卡专属竞价区间"})`
      : `传统开盘买固定周期 (${horizonKey})`;
    metaEl.textContent =
      `累计信号 ${d.signal_count || 0} 条（黄金池 ${d.gold_signal_count || 0} / 对照组 ${d.vetoed_control_count || 0}）｜ ` +
      `口径：${modeTag}${slip ? " ｜ " + slip : ""}`;
  }

  if (noteEl) {
    noteEl.textContent = d.vetoed_control_note || "";
    noteEl.style.display = d.vetoed_control_note ? "block" : "none";
  }

  renderWalkForwardBenchmark(d.walk_forward_benchmark || null);

  const extraModels = Object.keys(byModel).filter((k) => !MODEL_ORDER.includes(k)).sort();
  const baseKeys = ["M1+", "M1", "M2", "M3", "M4", "M5", "VETOED_CONTROL"];
  const visibleModels = [
    ...MODEL_ORDER.filter((k) => baseKeys.includes(k) || byModel[k]),
    ...extraModels,
  ];

  if (!d.signal_count && !Object.keys(byModel).length) {
    tbody.innerHTML =
      '<tr><td colspan="9" class="empty-hint">暂无近期 Fuyao 盘口信号积累（可在上方切换查看 186 日长期基准，或盘后扫描持续沉淀实盘样本）</td></tr>';
    return;
  }

  tbody.innerHTML = visibleModels
    .map((mKey) => {
      const mStat = isConfirmMode ? (byModel[mKey] || {}) : ((byModel[mKey] || {})[horizonKey] || {});
      const evalCnt = mStat.evaluated_count || 0;
      const totCnt = mStat.total_records || 0;
      const isCtrl = mKey === "VETOED_CONTROL";
      const badgeCls = isCtrl ? "veto" : mKey === "M1+" ? "hot" : "good";
      const winRateTxt =
        mStat.win_rate_pct !== null && mStat.win_rate_pct !== undefined
          ? `<strong>${Number(mStat.win_rate_pct).toFixed(1)}%</strong>`
          : "-";
      const nucTxt =
        mStat.nuclear_drop_rate_pct !== null && mStat.nuclear_drop_rate_pct !== undefined
          ? `<span class="${Number(mStat.nuclear_drop_rate_pct) > 15 ? "neg" : ""}">${Number(mStat.nuclear_drop_rate_pct).toFixed(1)}%</span> <span class="muted">(${mStat.nuclear_drop_count || 0})</span>`
          : "-";

      if (isConfirmMode) {
        const skips = [];
        if (mStat.skipped_open_gap_count) skips.push(`竞价跳${mStat.skipped_open_gap_count}`);
        if (mStat.skipped_no_limit_touch_count) skips.push(`未摸板${mStat.skipped_no_limit_touch_count}`);
        if (mStat.untradable_count) skips.push(`一字/封${mStat.untradable_count}`);
        if (mStat.pending_count) skips.push(`待走完${mStat.pending_count}`);
        const skipHtml = skips.length ? `<div class="muted" style="font-size:11px;">${escHtml(skips.join(" · "))}</div>` : "";
        const sealTxt =
          mStat.seal_rate_pct !== null && mStat.seal_rate_pct !== undefined
            ? `<strong>${Number(mStat.seal_rate_pct).toFixed(1)}%</strong> <span class="muted">(炸${Number(mStat.zhaban_rate_pct || 0).toFixed(0)}%)</span>`
            : "-";
        const poRaw = mStat.payoff_ratio;
        const poVal = poRaw !== null && poRaw !== undefined ? (Number(poRaw) >= 998 ? "∞" : fmtNum(poRaw, 2)) : "-";
        const pfRaw = mStat.profit_factor;
        const pfVal = pfRaw !== null && pfRaw !== undefined ? (Number(pfRaw) >= 998 ? "∞" : fmtNum(pfRaw, 2)) : "-";
        const holdTxt = mStat.avg_hold_days !== null && mStat.avg_hold_days !== undefined ? `${fmtNum(mStat.avg_hold_days, 1)} 日` : "-";
        return `
          <tr>
            <td><span class="badge ${badgeCls}">${escHtml(mKey)}</span> <span class="muted">${escHtml(MODEL_LABELS[mKey] || mKey)}</span></td>
            <td><strong>${evalCnt}</strong> / ${totCnt}${skipHtml}</td>
            <td>${sealTxt}</td>
            <td>${winRateTxt}</td>
            <td>${fmtPct(mStat.avg_return_pct)} / ${fmtPct(mStat.median_return_pct)}</td>
            <td><strong>${poVal}</strong> <span class="muted">(PF ${pfVal})</span></td>
            <td>${holdTxt}</td>
            <td>${nucTxt}</td>
            <td>${fmtPct(mStat.max_loss_pct)}</td>
          </tr>`;
      }

      const untrad = mStat.untradable_limit_up_count || 0;
      const payoff = computeModelPayoffRatio(details, mKey, horizonDays);
      return `
        <tr>
          <td>
            <span class="badge ${badgeCls}">${escHtml(mKey)}</span>
            <span class="muted">${escHtml(MODEL_LABELS[mKey] || mKey)}</span>
          </td>
          <td>${evalCnt}/${totCnt}${untrad ? ` <span class="muted">(一字跳${untrad})</span>` : ""}</td>
          <td>${winRateTxt}</td>
          <td>${fmtPct(mStat.avg_return_pct)} / ${fmtPct(mStat.median_return_pct)}</td>
          <td title="${escHtml(payoff.title)}"><strong>${escHtml(payoff.text)}</strong></td>
          <td>${fmtPct(mStat.avg_open_gap_pct)}</td>
          <td>${fmtPct(mStat.avg_max_intraday_premium_pct)}</td>
          <td>${nucTxt}</td>
          <td>${fmtPct(mStat.max_loss_pct)}</td>
        </tr>`;
    })
    .join("");
}

/** 触发扫描当日全市场主板非 ST 涨停池并刷新自证回测 */
export async function handleScanLimitUp() {
  const btn = document.getElementById("btn-scan-limitup");
  const dtInp = document.getElementById("inp-lu-date");
  const tradeDate = dtInp ? dtInp.value.trim() : "";
  if (btn) btn.disabled = true;
  showBanner("正在拉取同花顺全市场主板非 ST 涨停池并执行纯技术七大雷区 / vr5 / 换手天花板 / 飙升人气过滤...", "info");
  try {
    const res = await postJSON("/api/actions/scan-limit-up", {
      trade_date: tradeDate || null,
      max_stocks: 80,
    });
    renderLimitUpRadar(res);
    await loadLimitUpBacktest();
    showBanner(
      `打板雷达扫描完成（${res.trade_date}）：主板涨停 ${res.total_main_board} 只，上证 ${fmtNum(res.sh_ret_pct, 2)}%，黄金模型入选 ${res.gold_count} 只，雷区淘汰 ${res.vetoed_count} 只。`,
      res.sh_climax_veto ? "warn" : "success"
    );
  } catch (err) {
    showBanner(`打板雷达扫描失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** 渲染独立反量化打板观察雷达黄金池与四大雷区淘汰明细 */
export function renderLimitUpRadar(data) {
  const metaEl = document.getElementById("lu-meta-text");
  const gateEl = document.getElementById("lu-regime-gate");
  const themesEl = document.getElementById("lu-themes-bar");
  const goldTbody = document.querySelector("#lu-gold-table tbody");
  const vetoTitle = document.getElementById("lu-veto-title");
  const vetoTbody = document.querySelector("#lu-vetoed-table tbody");
  if (!goldTbody) return;

  const gate = data.regime_gate || {};
  if (gateEl) {
    const climaxNote = data.sh_climax_veto
      ? ` ｜ ⚠️ 触发雷区 3（上证 ${Number(data.sh_ret_pct || 0).toFixed(2)}% > +0.5% 大盘高潮日，全池一票否决）`
      : "";
    gateEl.innerHTML = `${escHtml(gate.gate_advice || "独立打板观察池（2 万元单票满仓口径）")}${escHtml(climaxNote)}`;
  }

  if (metaEl) {
    if (data.has_data) {
      metaEl.textContent = `交易日 ${data.trade_date} ｜ 主板涨停 ${data.total_main_board} 只 ｜ 上证 ${Number(data.sh_ret_pct || 0).toFixed(2)}% ｜ 黄金模型 ${data.gold_count} 只 ｜ 淘汰 ${data.vetoed_count} 只`;
    } else {
      metaEl.textContent = "尚未执行打板池扫描；点击右侧按钮立即拉取最新沪深主板涨停池。";
    }
  }

  if (themesEl) {
    const themes = data.top_themes || [];
    themesEl.innerHTML = themes.length
      ? `<span class="muted" style="font-size:12px; align-self:center;">热门涨停题材：</span>` +
        themes.map((t) => `<span class="badge accent">${escHtml(t.theme)} ×${t.count}</span>`).join("")
      : "";
  }

  const golds = data.gold_candidates || [];
  goldTbody.innerHTML = golds.length
    ? golds
        .map((r) => {
          const pp = r.position_plan || {};
          const utilPct = pp.capital_utilization_pct ? `${(Number(pp.capital_utilization_pct) * 100).toFixed(1)}%` : "-";
          const posTxt = r.affordable ? `${pp.shares || 0} 股 (${utilPct})` : `<span class="neg">买不起 1 手</span>`;
          const warnHtml = r.affordability_warning
            ? `<div class="muted" style="font-size:11px; margin-top:2px;">${escHtml(r.affordability_warning)}</div>`
            : "";
          const modelsHtml = (r.models_hit || []).map((m) => `<span class="badge good">${escHtml(m)}</span>`).join(" ");
          const mlBadges = (r.mainline_matched || [])
            .slice(0, 2)
            .map((c) => `<span class="badge accent" style="font-size:10px;">主线:${escHtml(c)}</span>`)
            .join(" ");
          const hotHtml = hotBadge(r);
          const techWarnHtml = (r.tech_warnings || [])
            .map(
              (w) =>
                `<span class="badge" style="font-size:10px; background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.4);">${escHtml(w)}</span>`
            )
            .join(" ");

          const turnNum = r.turnover_pct !== null && r.turnover_pct !== undefined ? Number(r.turnover_pct) : null;
          const turnStyle = turnNum !== null && turnNum > 18 ? ' style="color:#f87171; font-weight:700;"' : "";
          const turnTxt = turnNum !== null ? ` / <span${turnStyle}>换${fmtNum(turnNum, 1)}%</span>` : "";
          const vr5Num = r.vr_5 !== null && r.vr_5 !== undefined ? Number(r.vr_5) : null;
          const vr5Badge =
            vr5Num !== null
              ? ` · <span style="${vr5Num >= 5.0 ? "color:#fbbf24; font-weight:700;" : vr5Num >= 2.5 ? "color:#38bdf8; font-weight:600;" : ""}">vr5:${fmtNum(vr5Num, 1)}x</span>`
              : "";
          const sealRatioTxt =
            r.seal_ratio_pct !== null && r.seal_ratio_pct !== undefined ? ` (封成${fmtNum(r.seal_ratio_pct, 1)}%)` : "";

          const cz = r.czsc_summary || null;
          const czParts = [];
          if (cz && cz.zs_position_label) czParts.push(`缠:${escHtml(cz.zs_position_label)}`);
          if (cz && cz.potential_second_buy) czParts.push('<span class="badge hot" style="font-size:10px;">2B</span>');
          if (cz && cz.potential_third_buy) czParts.push('<span class="badge hot" style="font-size:10px;">3B</span>');
          if (r.bull_ma_aligned) czParts.push('<span class="badge good" style="font-size:10px;">多头均线</span>');
          if (r.cyq_profit_pct !== null && r.cyq_profit_pct !== undefined) {
            czParts.push(`CYQ:${fmtNum(r.cyq_profit_pct, 0)}%`);
          }
          const techLine = czParts.length
            ? `<div class="muted" style="font-size:11px; margin-top:2px;">${czParts.join(" · ")}</div>`
            : "";

          // V2 纯技术量价筹码标签（彻底去除常规季报展示）
          const vpTags = [];
          if (r.below_ma20 === true) {
            vpTags.push('<span class="badge good" style="font-size:10px;">低位(C&lt;MA20)</span>');
          }
          if (r.ret_20d_prev !== null && r.ret_20d_prev !== undefined) {
            const retNum = Number(r.ret_20d_prev);
            const cls = retNum < 8 ? "good" : retNum >= 25 ? "veto" : "accent";
            vpTags.push(`<span class="badge ${cls}" style="font-size:10px;">前20日${fmtPct(retNum)}</span>`);
          }
          if (r.theme_board_count && Number(r.theme_board_count) >= 2) {
            const thCls = Number(r.theme_board_count) >= 3 ? "hot" : "accent";
            vpTags.push(
              `<span class="badge ${thCls}" style="font-size:10px;">梯队:${escHtml(r.top_theme_name || "主概念")}×${r.theme_board_count}</span>`
            );
          }
          if (r.is_huge_vol_divergence) {
            vpTags.push('<span class="badge veto" style="font-size:10px;">巨量分歧·禁开盘盲追</span>');
          }
          const vpTagsHtml = vpTags.length ? `<div style="margin-top:4px; display:flex; flex-wrap:wrap; gap:3px;">${vpTags.join("")}</div>` : "";

          return `<tr>
            <td><strong>${escHtml(r.symbol)}</strong><div class="muted">${escHtml(r.name)}</div>${hotHtml || mlBadges ? `<div style="margin-top:2px; display:flex; flex-wrap:wrap; gap:3px;">${hotHtml}${mlBadges}</div>` : ""}</td>
            <td>${fmtNum(r.close, 2)}<div class="muted">次日≈${fmtNum(r.next_limit_est, 2)}</div></td>
            <td><strong>${r.board_cnt}板</strong><div class="muted">${escHtml(r.limit_up_time || "-")} / 炸${r.open_times}次</div>${techWarnHtml ? `<div style="margin-top:2px;">${techWarnHtml}</div>` : ""}</td>
            <td>${fmtNum(r.amp_pct, 2)}% / ${fmtNum(r.vr_1, 2)}x${vr5Badge}${turnTxt}<div class="muted">${fmtNum(r.turnover_yi, 2)}亿 · 封${fmtNum(r.seal_wan, 0)}万${sealRatioTxt}</div></td>
            <td>${posTxt}${warnHtml}</td>
            <td>${modelsHtml}${techLine}<div class="muted" style="margin-top:3px;">${escHtml(r.reason || "-")}</div></td>
            <td style="font-size:12px;">${escHtml(r.next_day_rule || "-")}${vpTagsHtml}</td>
            <td><button type="button" class="btn-ghost btn-lu-checkup" data-sym="${escHtml(r.symbol)}">体检+图</button></td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="8" class="empty-hint">${data.has_data ? "今日无通过实证雷区的黄金模型标的（严守空仓/观望纪律）" : "请点击上方「🔥 扫描当日涨停池」"}</td></tr>`;

  bindCheckupButtons(goldTbody, ".btn-lu-checkup", "burst_swing");

  const vetoed = data.vetoed_samples || [];
  if (vetoTitle) {
    vetoTitle.textContent = `⛔ 雷达雷区淘汰样本（共淘汰 ${data.vetoed_count || 0} 只，展示前 ${vetoed.length} 只）`;
  }
  if (vetoTbody) {
    vetoTbody.innerHTML = vetoed.length
      ? vetoed
          .map((r) => {
            const traps = (r.fatal_traps || []).length
              ? (r.fatal_traps || []).map((t) => `<span class="badge veto">${escHtml(t)}</span>`).join(" ")
              : '<span class="badge">未命中 M1/M2/M3/M4/M5 实证模型</span>';
            const srTxt =
              r.seal_ratio_pct !== null && r.seal_ratio_pct !== undefined ? ` · 封成${fmtNum(r.seal_ratio_pct, 2)}%` : "";
            const tpTxt =
              r.turnover_pct !== null && r.turnover_pct !== undefined ? ` · 换手${fmtNum(r.turnover_pct, 1)}%` : "";
            return `<tr>
              <td><strong>${escHtml(r.symbol)}</strong> ${escHtml(r.name)}</td>
              <td>${r.board_cnt}板 / ${escHtml(r.limit_up_time || "-")} / 炸${r.open_times}次</td>
              <td>${fmtNum(r.amp_pct, 2)}% / ${fmtNum(r.turnover_yi, 2)}亿<div class="muted" style="font-size:11px;">封${fmtNum(r.seal_wan, 0)}万${srTxt}${tpTxt}</div></td>
              <td class="muted">${escHtml(r.reason || "-")}</td>
              <td>${traps}</td>
            </tr>`;
          })
          .join("")
      : '<tr><td colspan="5" class="empty-hint">暂无淘汰样本</td></tr>';
  }
}
