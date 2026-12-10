/* 大盘五大宽基水位栏、共享实盘账本卡片、成交流水与原子成交记账模块 */

import {
  escHtml,
  fetchJSON,
  fmtMoney,
  fmtNum,
  fmtPct,
  fmtSignedMoney,
  postJSON,
  showBanner,
  state,
} from "./core.js";

let _deps = {
  onStockCheckup: null,
};

/** 注入跨模块单股体检回调，保持依赖图严格无环 */
export function registerPortfolioDeps(deps = {}) {
  _deps = { ..._deps, ...deps };
}

/** 渲染五大宽基 MA20 绿/黄/红大盘水位状态栏 */
export function renderMarketRegime(regime) {
  const bar = document.getElementById("market-regime-bar");
  const labelEl = document.getElementById("regime-label");
  const metaEl = document.getElementById("regime-meta");
  const idxWrap = document.getElementById("regime-indices");
  if (!bar || !labelEl || !metaEl || !idxWrap) return;

  if (!regime || !regime.valid_indices) {
    bar.className = "regime-bar yellow";
    labelEl.textContent = "大盘水位：待刷新";
    metaEl.textContent = "点击顶部「刷新大盘水位」通过 Fuyao 拉取五大宽基 MA20 水位（单票满仓或空仓观望）";
    idxWrap.innerHTML = "";
    return;
  }

  const color = ["green", "yellow", "red"].includes(regime.color) ? regime.color : "yellow";
  bar.className = `regime-bar ${color}`;
  const avgChgPart =
    regime.avg_pct_chg_1d !== null && regime.avg_pct_chg_1d !== undefined
      ? ` ｜ 五大均涨 ${Number(regime.avg_pct_chg_1d) >= 0 ? "+" : ""}${Number(regime.avg_pct_chg_1d).toFixed(2)}%`
      : "";
  labelEl.textContent = `大盘水位：${regime.label}（${regime.above_ma20_count}/${regime.valid_indices} 站上 MA20${avgChgPart} ｜ 纪律：${regime.position_cap}）`;
  const climaxHtml = regime.is_climax_day
    ? `<span class="badge regime-climax-badge" title="五大宽基平均单日涨幅 >= +1.5%，次日严禁高开 > +2% 无脑追高">🔥 普涨高潮日警示（次日防分歧追高）</span> `
    : "";
  metaEl.innerHTML = `${climaxHtml}${escHtml(regime.advice || "")} ｜ 截至 ${escHtml(regime.as_of_date || "-")}`;

  idxWrap.innerHTML = (regime.indices || [])
    .map((it) => {
      if (it.status !== "ok") {
        return `<span class="idx-pill">${escHtml(it.name)} <span class="muted">暂缺</span></span>`;
      }
      const cls = it.above_ma20 ? "above" : "below";
      const maTxt = it.above_ma20 ? ">MA20" : "<MA20";
      const biasTxt =
        it.bias_ma20_pct !== null && it.bias_ma20_pct !== undefined
          ? `乖离20:${Number(it.bias_ma20_pct) >= 0 ? "+" : ""}${Number(it.bias_ma20_pct).toFixed(1)}%`
          : "";
      return `
        <span class="idx-pill ${cls}" title="MA5=${it.ma5} / MA20=${it.ma20} / MA60=${it.ma60} / ${biasTxt} (${it.provider})">
          <strong>${escHtml(it.name)}</strong>
          <span>${fmtNum(it.close, 2)}</span>
          ${fmtPct(it.pct_chg_1d)}
          <span class="idx-ma-tag ${cls}">${maTxt}</span>
        </span>
      `;
    })
    .join("");
}

/** 触发 Fuyao 刷新五大宽基大盘水位 */
export async function handleRefreshMarket() {
  const btn = document.getElementById("btn-refresh-market");
  if (btn) btn.disabled = true;
  showBanner("正在走 Fuyao 指数接口拉取五大宽基并计算 MA20 水位...", "info");
  try {
    const data = await postJSON("/api/actions/refresh-market", { offline: false });
    renderMarketRegime(data);
    showBanner(
      `大盘水位刷新完成：${data.label}（${data.above_ma20_count}/${data.valid_indices} 站上 MA20，纪律 ${data.position_cap}，耗时 ${data.elapsed_sec}s）`,
      data.status === "ok" ? "success" : "error"
    );
  } catch (err) {
    showBanner(`刷新大盘水位失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** 加载共享实盘持仓与成交流水 */
export async function loadPortfolio(refreshQuotes = false) {
  const [data, tradeLog] = await Promise.all([
    fetchJSON(`/api/portfolio?refresh_quotes=${refreshQuotes}`),
    fetchJSON("/api/portfolio/trades?limit_sections=12&limit_trades=50").catch(() => null),
  ]);
  state.portfolio = data;
  if (tradeLog) {
    state.tradeLog = tradeLog;
  }
  renderPortfolio(data);
  if (state.tradeLog) {
    renderTradeLogViews(state.tradeLog, data);
  }
}

/** 切换共享实盘账户二级视图（当前持仓 / 成交流水 / 投研日志） */
export function switchPortfolioTab(tabName) {
  state.pfActiveTab = tabName;
  document.querySelectorAll("#pf-view-tabs .sub-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.pfTab === tabName);
  });
  document.getElementById("pf-holdings-wrap").style.display = tabName === "holdings" ? "block" : "none";
  document.getElementById("pf-trades-wrap").style.display = tabName === "trades" ? "block" : "none";
  document.getElementById("pf-journal-wrap").style.display = tabName === "journal" ? "flex" : "none";
}

/** 渲染实盘成交流水表与近期投研跟踪日志 */
export function renderTradeLogViews(logData, portfolioData = null) {
  const metaEl = document.getElementById("pf-log-meta");
  const trades = logData?.trade_records || [];
  const sections = logData?.journal_sections || [];
  const closedRows = portfolioData?.closed_rows || [];
  if (metaEl) {
    metaEl.textContent =
      `实盘成交流水 ${trades.length} 笔 ｜ 投研跟踪日志 ${sections.length} 节` +
      (closedRows.length ? ` ｜ 已清仓记录 ${closedRows.length} 条` : "");
  }

  const tbody = document.querySelector("#pf-trades-table tbody");
  if (tbody) {
    if (!trades.length && !closedRows.length) {
      tbody.innerHTML =
        '<tr><td colspan="8" class="empty-hint">../trade_log.md 中暂无结构化实盘成交流水（使用上方「记录买卖成交」后会自动写入并在此展示）</td></tr>';
    } else {
      const tradeRowsHtml = trades
        .map((t) => {
          const sideCls = t.side === "buy" ? "bull" : "pass";
          const pnlHtml =
            t.realized_pnl !== null && t.realized_pnl !== undefined ? fmtSignedMoney(t.realized_pnl) : "-";
          const afterTxt =
            t.cash_after !== null && t.cash_after !== undefined
              ? `${fmtMoney(t.cash_after)} / ${fmtMoney(t.total_assets_after)}`
              : "-";
          return `
            <tr>
              <td>${escHtml(t.trade_date || "-")} <span class="muted">${escHtml(t.trade_time || "")}</span></td>
              <td><span class="badge ${sideCls}">${escHtml(t.side_label || t.side)}</span></td>
              <td><strong>${escHtml(t.symbol)}</strong> ${escHtml(t.name)}</td>
              <td>${fmtNum(t.price, 3)} × ${t.shares} 股</td>
              <td>${fmtMoney(t.amount)} / <span class="muted">${fmtNum(t.total_fee, 2)}元</span></td>
              <td>${pnlHtml}</td>
              <td>${afterTxt}</td>
              <td title="${escHtml(t.note || "")}" class="muted">${escHtml((t.note || "-").slice(0, 48))}</td>
            </tr>`;
        })
        .join("");
      const closedHtml = closedRows.length
        ? `<tr><td colspan="8" class="muted" style="white-space:normal; background:#0b1120;"><strong>portfolio.md 已清仓归档（${closedRows.length} 条）：</strong>${closedRows.map((r) => escHtml(r)).join(" ｜ ")}</td></tr>`
        : "";
      tbody.innerHTML = tradeRowsHtml + closedHtml;
    }
  }

  const journalWrap = document.getElementById("pf-journal-wrap");
  if (journalWrap) {
    if (!sections.length) {
      journalWrap.innerHTML = '<div class="empty-hint">../trade_log.md 暂无日志条目</div>';
    } else {
      journalWrap.innerHTML = sections
        .map(
          (sec, idx) => `
          <details class="journal-item" ${idx === 0 ? "open" : ""}>
            <summary>${escHtml(sec.heading)} <span class="muted">(${sec.total_bullets} 条要点)</span></summary>
            <ul>${(sec.bullets || []).map((b) => `<li>${escHtml(b)}</li>`).join("")}</ul>
          </details>`
        )
        .join("");
    }
  }
}

/** 渲染共享实盘资金卡片与持仓明细表 */
export function renderPortfolio(data) {
  const s = data.summary || {};
  document.getElementById("pf-sync-meta").textContent = data.exists
    ? `同步时点：${data.sync_time || "-"} ｜ ${data.sync_note || ""}`
    : "未检测到 ../portfolio.md，首次记账时将自动初始化";

  document.getElementById("pf-total-assets").textContent = fmtMoney(s.total_assets);
  document.getElementById("pf-quote-badge").textContent =
    `估值口径：${data.quote_status === "live_fuyao" ? "Fuyao 实时快照" : data.quote_provider || "portfolio.md"}`;

  document.getElementById("pf-cash").textContent = fmtMoney(s.available_cash);
  document.getElementById("pf-cash-ratio").textContent = `现金占比：${fmtNum(s.cash_ratio_pct, 1)}%`;

  document.getElementById("pf-mv-count").textContent = `${fmtMoney(s.market_value)} / ${s.position_count || 0} 只`;
  document.getElementById("pf-pos-ratio").textContent = `总仓位：${fmtNum(s.position_ratio_pct, 1)}%`;

  document.getElementById("pf-pnl").innerHTML = `${fmtSignedMoney(s.unrealized_pnl)} (${fmtPct(s.unrealized_pnl_pct)})`;
  document.getElementById("pf-realized").innerHTML = `累计已实现：${fmtSignedMoney(s.realized_pnl)}`;

  const tbody = document.querySelector("#pf-holdings-table tbody");
  const holdings = data.holdings || [];
  if (!holdings.length) {
    tbody.innerHTML =
      '<tr><td colspan="10" class="empty-hint">当前空仓待机（2 万元弹药 100% 就绪，等待 T+1 触发条件满足后单票满仓出击）</td></tr>';
    return;
  }

  tbody.innerHTML = holdings
    .map(
      (h) => `
      <tr>
        <td><strong>${escHtml(h.symbol)}</strong></td>
        <td>${escHtml(h.name)}</td>
        <td>${escHtml(h.industry)}</td>
        <td>${h.shares} / ${h.available_shares} 股</td>
        <td>${fmtNum(h.cost_price, 3)} / <strong>${fmtNum(h.current_price, 3)}</strong></td>
        <td>${fmtMoney(h.market_value)}</td>
        <td>${fmtNum(h.weight_pct, 1)}%</td>
        <td>${fmtSignedMoney(h.unrealized_pnl)} (${fmtPct(h.unrealized_pnl_pct)})</td>
        <td title="${escHtml(h.note || "")}" class="muted">${escHtml((h.note || "").slice(0, 32))}</td>
        <td><button class="btn-tiny pf-checkup-btn" data-symbol="${escHtml(h.symbol)}">体检</button></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".pf-checkup-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const inp = document.getElementById("inp-checkup-symbol");
      if (inp) inp.value = btn.dataset.symbol;
      if (_deps.onStockCheckup) _deps.onStockCheckup(btn.dataset.symbol);
    });
  });
}

/** 处理人工成交原子记账表单提交 */
export async function handleTradeSubmit(ev) {
  ev.preventDefault();
  const btn = document.getElementById("btn-submit-trade");
  if (btn) btn.disabled = true;
  try {
    const payload = {
      side: document.getElementById("tf-side").value,
      symbol: document.getElementById("tf-symbol").value.trim(),
      price: Number(document.getElementById("tf-price").value),
      shares: parseInt(document.getElementById("tf-shares").value, 10),
      name: document.getElementById("tf-name").value.trim(),
      industry: document.getElementById("tf-industry").value.trim(),
      note: document.getElementById("tf-note").value.trim(),
    };
    const res = await postJSON("/api/portfolio/trade", payload);
    if (res.portfolio) {
      state.portfolio = res.portfolio;
      renderPortfolio(res.portfolio);
    }
    fetchJSON("/api/portfolio/trades?limit_sections=12&limit_trades=50")
      .then((tl) => {
        state.tradeLog = tl;
        renderTradeLogViews(tl, state.portfolio);
      })
      .catch(() => {});
    const tr = res.trade || {};
    showBanner(
      `成交已原子记账并更新 ../portfolio.md 与 ../trade_log.md：${tr.side === "buy" ? "买入" : "卖出"} ${tr.symbol} ${tr.shares} 股 @ ${tr.price}（费用 ${tr.fees?.total_fee ?? 0} 元）`,
      "success"
    );
    document.getElementById("trade-form-wrap").reset();
    document.getElementById("tf-shares").value = "100";
    document.getElementById("trade-form-wrap").style.display = "none";
  } catch (err) {
    showBanner(`成交记账失败：${err.message}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}
