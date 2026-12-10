/* 核心共享状态、常量映射、纯函数格式化、HTTP 请求、横幅、Tab、健康检查与数据门禁徽章 */

export const state = {
  overview: null,
  portfolio: null,
  tradeLog: null,
  pfActiveTab: "holdings",
  selectedSymbol: null,
  selectedDate: "",
  selectedConcept: "",
  onlyRecurring: false,
  onlyLowBias: false,
  listMode: "candidates",
  candidatePool: "v2_trend",
  lastCandidatesData: null,
  focusPlanData: null,
  mainlineData: null,
  mainlineSubView: "concept",
  mainlineOnlyV2: false,
  watchlistData: null,
  watchlistSymbols: new Set(),
  detailStockMeta: null,
  pendingPackCache: null,
  backtestSummary: null,
  backtestRecordsData: null,
  top20BacktestData: null,
  top20GroupKey: "by_freq_tier",
  mainlineBacktestData: null,
  mainlineBacktestGroupKey: "by_concept_rank",
  backtestGroupKey: "by_ump_status",
  backtestRecordsMode: "fixed",
  curveTrackKey: "fixed_short",
  limitUpBacktestData: null,
  limitUpBacktestHorizon: "CONFIRM",
  limitUpUseCalmGap: true,
  intradaySurgeData: null,
  intradaySurgeView: "surge",
  postmarketMode: "bridge_export",
  lastAntigravityPrompt: "",
  lastKnownDecisionsMtime: null,
  decisionsProbeTimer: null,
  activeBatchJobId: null,
  batchPollTimer: null,
};

export const ENTRY_MODE_LABELS = {
  limit_up_relay: "弱转强 / 打板接力",
  breakout_follow: "放量突破跟随",
  intraday_pullback: "分时承接低吸",
  watch_only: "空仓观望",
};

export const EXIT_REASON_LABELS = {
  horizon_close: "满期收盘",
  hard_stop_loss: "-5%盘中硬止损",
  hard_stop_gap_open: "-5%跳空开盘止损",
  hard_stop_limit_down_delayed: "跌停顺延开盘止损",
  time_stop_3d: "3日时间止损",
  time_stop_limit_down_delayed: "3日时间止损(顺延)",
  horizon_limit_down_delayed: "满期跌停顺延",
  pending_limit_down_open: "跌停等待开板",
  holding_to_end: "趋势持有至最新日",
  max_hold_close: "达最大持有日收盘",
  "hybrid_p1_hard_stop(-5%)": "阶段一 -5% 硬止损",
  "hybrid_p1_hard_stop(-5%)_gap_open": "阶段一跳空硬止损",
  "hybrid_p1_hard_stop(-5%)_ld_delayed": "阶段一跌停顺延止损",
  "hybrid_p1_breakeven(+1%)": "阶段一 +1% 保本离场",
  "hybrid_p1_breakeven(+1%)_gap_open": "阶段一跳空保本离场",
  "hybrid_p1_breakeven(+1%)_ld_delayed": "阶段一保本跌停顺延",
  "hybrid_v2_p1_close_breakeven(+0.5%)": "阶段一收盘保本离场(+0.5%)",
  "hybrid_v2_p1_close_breakeven(+0.5%)_ld_delayed": "阶段一收盘保本(跌停顺延)",
  hybrid_p1_time_stop_3d: "阶段一 3 日时间止损",
  hybrid_p1_time_stop_3d_ld_delayed: "阶段一 3 日换仓(顺延)",
  "hybrid_p2_profit_floor(+5%)": "阶段二 +5% 硬底线保护",
  "hybrid_p2_profit_floor_gap_open(+5%)": "阶段二跳空底线保护",
  "hybrid_p2_profit_floor_ld_delayed(+5%)": "阶段二底线跌停顺延",
  t1_zhaban_t2_gap_open_stop: "T+1炸板次日开盘砍",
  t1_zhaban_ld_delayed: "T+1炸板跌停顺延",
  first_break_board_close: "连板首断板收盘卖",
  first_break_board_mid: "连板首断板均价卖",
  break_board_ld_delayed: "断板跌停顺延开盘卖",
  window_end_mtm_sealed: "期末仍封死涨停",
  "mr_hard_stop(-5%)": "动量 -5% 盘中硬止损",
  "mr_hard_stop(-5%)_gap_open": "动量跳空破 -5% 止损",
  "mr_hard_stop(-5%)_ld_delayed": "动量止损(跌停顺延)",
  mr_weak_upper_shadow_dump: "冲高长上影放量滞涨撤",
  mr_break_board_weak_close: "断板收阴走弱兑现",
  mr_break_board_weak_gap_open: "炸板次日大幅低开止损",
  mr_break_board_weak_close_ld_delayed: "断板走弱(跌停顺延)",
  mr_ma5_break: "收盘跌破 MA5 生命线撤退",
  mr_ma5_break_ld_delayed: "跌破 MA5(跌停顺延)",
  "mr_trail_stop(-4.0%)": "高盈回撤 4.0% 紧止盈",
  "mr_trail_stop(-4.5%)": "高盈回撤 4.5% 紧止盈",
  mr_trail_gap_protect: "移动止盈跳空保护离场",
  mr_stagnation_timeout: "短线滞涨超时淘汰换仓",
  mr_holding_to_end: "动量持有至最新交易日",
  mr_max_hold_close: "达动量最长持仓日收盘",
  mr_data_insufficient: "缺少未来 K 线数据",
  "x3_hard_stop(-5%)": "接力 -5% 硬止损",
  x3_zhaban_t2_stop: "炸板次日早盘直接止损",
  x3_break_board_weak_dump: "断板走弱当天即撤",
  x3_ma5_break: "断板连阳后破 MA5 止盈",
};

/** 将回测离场原因代码转译为中文短标签 */
export function formatExitReason(reason) {
  if (!reason) return "";
  if (EXIT_REASON_LABELS[reason]) return EXIT_REASON_LABELS[reason];
  const s = String(reason);
  if (s.startsWith("hybrid_p2_super_trail")) return "超级主升 8% 锁利止盈";
  if (s.startsWith("hybrid_p2_super_ma5_break")) return "超级主升阴破 MA5 锁利";
  if (s.startsWith("hybrid_p2_trail")) return "阶段二 10% 宽幅回撤止盈";
  if (s.startsWith("hybrid_p2_ma")) return "阶段二跌破 MA10 生命线";
  if (s.startsWith("mr_trail_stop")) return "高盈移动回撤紧止盈";
  if (s.startsWith("mr_hard_stop")) return "动量 -5% 硬止损";
  if (s.startsWith("mr_ma")) return "跌破短线生命均线撤退";
  if (s.startsWith("mr_")) return `动量撤退(${s.replace(/^mr_/, "")})`;
  if (s.startsWith("x3_")) return `接力X3撤退(${s.replace(/^x3_/, "")})`;
  return s;
}

/** HTML 特殊字符转义 */
export function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** 渲染同花顺热股/飙升徽章 */
export function hotBadge(item) {
  const rk = item.hot_rank;
  const skyRk = item.skyrocket_rank;
  const chg = Number(item.hot_rank_change || 0);
  const bonus = Number(item.hot_bonus_score || 0);
  const parts = [];
  if (rk !== null && rk !== undefined) parts.push(`热#${rk}`);
  if (skyRk !== null && skyRk !== undefined) {
    parts.push(`飙升#${skyRk}`);
  } else if (item.is_skyrocket) {
    parts.push(chg > 0 ? `飙+${chg}` : "新进飙升");
  }
  if (!parts.length) return "";
  const title = bonus > 0 ? `同花顺热股/飙升人气共振加成 +${bonus.toFixed(1)} 分` : "同花顺热股/飙升榜上榜标的";
  return `<span class="badge hot" title="${escHtml(title)}">🔥${escHtml(parts.join(" "))}</span>`;
}

/** 渲染通达信扫雷黄牌徽章 */
export function mineYellowBadge(item) {
  const isYellow = item.mine_yellow_card || item.mine_risk_tier === "yellow_warn";
  if (!isYellow) return "";
  const sc =
    item.mine_score !== null && item.mine_score !== undefined
      ? `${Number(item.mine_score).toFixed(0)}分`
      : "55~70分";
  return `<span class="badge yellow-card" title="通达信扫雷黄牌（55~70分无致命项，放行观察但须收紧分时低吸）">🟨扫雷黄牌 ${escHtml(sc)}</span>`;
}

/** 渲染主线 Top 20 近 10 日入选频次、排名爬坡箭头与 20 日轨迹悬停徽章 */
export function freqAppearanceBadge(item) {
  const c10 = Number(item.appear_10d || 0);
  const c20 = Number(item.appear_20d || 0);
  if (!c10 && !c20) return "";

  const delta = item.rank_delta;
  const arrow =
    delta !== null && delta !== undefined
      ? delta > 0
        ? "↑"
        : delta < 0
          ? "↓"
          : ""
      : "";
  const trail = Array.isArray(item.history_trail) ? item.history_trail : [];
  const trailStr = trail
    .map((t) => `${String(t.date || "").slice(5)}(#${t.rank})`)
    .join(" → ");
  const gainPart =
    item.gain_since_first_seen_pct !== null && item.gain_since_first_seen_pct !== undefined
      ? ` ｜ 首登至今 ${Number(item.gain_since_first_seen_pct) >= 0 ? "+" : ""}${Number(item.gain_since_first_seen_pct).toFixed(1)}%`
      : "";
  const tip = `近10日入选 ${c10} 次 / 近20日入选 ${c20} 次${item.consecutive_days >= 2 ? `（连榜${item.consecutive_days}天）` : ""}${gainPart}${trailStr ? `\n轨迹：${trailStr}` : ""}`;

  if (c10 >= 5) {
    return `<span class="badge freq-veteran" title="${escHtml(tip)}（连续老龙谨防透支追高）">⚠️老龙${c10}次${arrow}</span>`;
  }
  if (c10 >= 2) {
    return `<span class="badge freq-golden" title="${escHtml(tip)}">🔁10日${c10}次${arrow}</span>`;
  }
  if (c20 >= 2) {
    return `<span class="badge freq-golden" title="${escHtml(tip)}">🔁20日${c20}次</span>`;
  }
  return `<span class="badge freq-first" title="${escHtml(tip)}">🆕首登(优选)</span>`;
}

/** 格式化人民币金额 */
export function fmtMoney(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Number(v).toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

/** 格式化固定小数位数值 */
export function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toFixed(digits);
}

/** 格式化带红涨绿跌着色的百分比数值（输入单位为 %） */
export function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v);
  const cls = num > 0 ? "pos" : num < 0 ? "neg" : "";
  const sign = num > 0 ? "+" : "";
  return `<span class="${cls}">${sign}${num.toFixed(2)}%</span>`;
}

/** 将小数或百分比比率统一格式化为百分比文本 */
export function fmtRatioPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v);
  const pct = Math.abs(num) <= 1.5 ? num * 100.0 : num;
  return `${pct.toFixed(digits)}%`;
}

/** 格式化带正负号与着色的金额 */
export function fmtSignedMoney(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v);
  const cls = num > 0 ? "pos" : num < 0 ? "neg" : "";
  const sign = num > 0 ? "+" : "";
  return `<span class="${cls}">${sign}${fmtMoney(num)}</span>`;
}

/** 将元为单位的金额压缩为 亿/万/元 */
export function fmtYuanCompact(v, signed = true) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v);
  const abs = Math.abs(num);
  const sign = signed ? (num > 0 ? "+" : num < 0 ? "-" : "") : num < 0 ? "-" : "";
  const cls = signed ? (num > 0 ? "pos" : num < 0 ? "neg" : "") : "";
  let body;
  if (abs >= 1e8) body = `${(abs / 1e8).toFixed(2)}亿`;
  else if (abs >= 1e4) body = `${(abs / 1e4).toFixed(1)}万`;
  else body = `${abs.toFixed(0)}元`;
  return cls ? `<span class="${cls}">${sign}${body}</span>` : `${sign}${body}`;
}

/** 格式化人气热度 */
export function fmtHeat(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "";
  const num = Number(v);
  if (num >= 1e4) return `${(num / 1e4).toFixed(1)}万`;
  return `${Math.round(num)}`;
}

/** 渲染 UMP 裁决状态徽章 */
export function umpBadge(status) {
  if (!status) return '<span class="badge">未研判</span>';
  const map = { pass: "UMP通过", downgrade: "UMP陷阱降级", veto: "UMP陷阱否决" };
  return `<span class="badge ${escHtml(status)}">${map[status] || escHtml(status)}</span>`;
}

/** 渲染多空评级徽章 */
export function ratingBadge(rating) {
  if (!rating) return "";
  const cls = rating.includes("看多") ? "bull" : rating === "回避" ? "veto" : "";
  return `<span class="badge ${cls}">${escHtml(rating)}</span>`;
}

/** 通用 JSON GET/自定义请求封装 */
export async function fetchJSON(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = "";
    try {
      const errObj = await res.json();
      detail = errObj.detail || JSON.stringify(errObj);
    } catch {
      detail = await res.text();
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json();
}

/** 通用 JSON POST 请求封装 */
export async function postJSON(url, body = {}) {
  return fetchJSON(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

/** 展示顶部操作提示横幅、进度条与实时日志 */
export function showBanner(text, kind = "info", progressPct = null, logs = null) {
  const banner = document.getElementById("action-banner");
  const textEl = document.getElementById("action-banner-text");
  const progWrap = document.getElementById("batch-progress-wrap");
  const progFill = document.getElementById("batch-progress-fill");
  const logsEl = document.getElementById("action-banner-logs");
  if (!banner || !textEl) return;

  banner.style.display = "block";
  banner.className = `action-banner ${kind}`;
  textEl.textContent = text;

  if (progWrap && progFill) {
    if (progressPct !== null && progressPct !== undefined) {
      progWrap.style.display = "block";
      progFill.style.width = `${Math.max(0, Math.min(100, Number(progressPct)))}%`;
    } else {
      progWrap.style.display = "none";
    }
  }

  if (logsEl) {
    if (Array.isArray(logs) && logs.length) {
      logsEl.style.display = "block";
      logsEl.innerHTML = logs.map((l) => `<div>${escHtml(l)}</div>`).join("");
      logsEl.scrollTop = logsEl.scrollHeight;
    } else {
      logsEl.style.display = "none";
    }
  }
}

/** 切换主导航标签页 */
export function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${tabName}`);
  });
}

/** 检测 FastAPI 后端健康状态 */
export async function checkHealth() {
  const el = document.getElementById("health-badge");
  if (!el) return;
  try {
    const data = await fetchJSON("/api/health");
    el.className = "health-pill online";
    el.textContent = data.fuyao_configured ? "● 在线 · V2趋势低换手模式" : "● 在线 · 备用源";
  } catch {
    el.className = "health-pill offline";
    el.textContent = "● 离线";
  }
}

/** 渲染顶部全市场覆盖率数据门禁状态徽章（PASS / BLOCKED / SKIPPED_SAMPLE / UNKNOWN） */
export function renderDataGateBadge(gate) {
  const el = document.getElementById("data-gate-badge");
  if (!el) return;
  const g = gate || {};
  const status = String(g.data_gate_status || "UNKNOWN").toUpperCase();
  const covTxt =
    g.latest_coverage_ratio !== null && g.latest_coverage_ratio !== undefined
      ? ` ${(Number(g.latest_coverage_ratio) * 100).toFixed(1)}%`
      : "";
  const dtTxt = g.latest_trade_date ? ` (${g.latest_trade_date})` : "";
  const driftCnt = Number.isFinite(Number(g.adj_drift_count)) ? Math.max(0, Math.trunc(Number(g.adj_drift_count))) : 0;
  const repairedCnt = Number.isFinite(Number(g.adj_drift_repaired_count))
    ? Math.max(0, Math.trunc(Number(g.adj_drift_repaired_count)))
    : 0;
  const driftBadgeTxt =
    driftCnt > 0 || repairedCnt > 0 ? ` · 复权修复 ${repairedCnt}/${driftCnt}` : " · 复权0漂移";
  const driftTitleTxt = ` ｜ 前复权漂移：检出 ${driftCnt} / 修复 ${repairedCnt}`;

  if (!g.has_data || status === "UNKNOWN") {
    el.className = "gate-pill unknown";
    el.textContent = "数据门禁：待同步";
    el.title = g.data_gate_reason || "尚未执行全市场行情同步";
  } else if (status === "PASS") {
    el.className = "gate-pill pass";
    el.textContent = `数据门禁：PASS${covTxt}${dtTxt}${driftBadgeTxt}`;
    el.title = `${g.data_gate_reason || "全市场覆盖率达标"}${driftTitleTxt} ｜ 来源：${g.source || "-"} ｜ 更新：${g.updated_at || "-"}`;
  } else if (status === "BLOCKED") {
    el.className = "gate-pill blocked";
    el.textContent = `⛔ 数据门禁：BLOCKED${covTxt}${dtTxt}${driftBadgeTxt}`;
    el.title = `${g.data_gate_reason || "全市场覆盖率未达标已阻断"}${driftTitleTxt} ｜ 来源：${g.source || "-"} ｜ 更新：${g.updated_at || "-"}`;
  } else {
    el.className = "gate-pill sample";
    el.textContent = `数据门禁：${status}${covTxt}${dtTxt}${driftBadgeTxt}`;
    el.title = `${g.data_gate_reason || "样本或局部同步模式"}${driftTitleTxt} ｜ 来源：${g.source || "-"} ｜ 更新：${g.updated_at || "-"}`;
  }
}

/** 判断股票代码是否已在我的自选池 */
export function isInWatchlist(symbol) {
  return state.watchlistSymbols.has(String(symbol || "").trim().toUpperCase());
}

/** 同步自选池共享状态、角标计数以及全页自选切换按钮高亮 */
export function syncWatchlistState(data) {
  const items = (data && Array.isArray(data.items) ? data.items : []) || [];
  state.watchlistData = data || { count: 0, items: [] };
  state.watchlistSymbols = new Set(
    items.map((it) => String(it.symbol || "").trim().toUpperCase()).filter(Boolean)
  );
  const cnt = String(data?.count ?? items.length ?? 0);
  ["wl-count-badge", "pm-b-wl-count", "pm-a-wl-count"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.textContent = cnt;
  });
  document.querySelectorAll("[data-wl-toggle-sym]").forEach((btn) => {
    const sym = String(btn.dataset.wlToggleSym || "").trim().toUpperCase();
    const active = Boolean(sym) && state.watchlistSymbols.has(sym);
    btn.classList.toggle("active", active);
    const isDetail = btn.id === "btn-detail-watchlist";
    btn.textContent = active ? (isDetail ? "★ 已在自选" : "★ 已自选") : (isDetail ? "☆ 加入自选" : "☆ 自选");
    btn.title = active ? `点击将 ${sym} 移出我的自选` : `点击将 ${sym} 独立加入我的自选`;
  });
}

/** 复制纯文本到剪贴板，不支持 Clipboard API 时回退至指定预览容器 */
export async function copyTextWithFallback(text, previewEl = null) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  if (previewEl) {
    previewEl.textContent = text;
    previewEl.style.display = "block";
  }
  return false;
}
