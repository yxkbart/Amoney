import { escHtml, fmtMoney, fmtNum, fmtPct } from "./core.js";

/**
 * 渲染「2 万元双轨协同实战矩阵与防过拟合审计」面板。
 * 严格单向依赖 core.js，确保前端 ESM 模块 DAG 无环。
 */
export function renderDualTrackBenchmarkSection(bench) {
  const sec = document.getElementById("bt-dual-track-section");
  const metaEl = document.getElementById("bt-dual-track-meta");
  const verdictEl = document.getElementById("bt-dual-track-verdict");
  const tbody = document.querySelector("#bt-dual-track-table tbody");
  const plateauEl = document.getElementById("bt-dual-track-plateaus");
  if (!sec || !tbody) return;

  if (!bench || !bench.available || !Array.isArray(bench.rows) || !bench.rows.length) {
    sec.style.display = "none";
    tbody.innerHTML = "";
    if (verdictEl) verdictEl.innerHTML = "";
    if (plateauEl) plateauEl.innerHTML = "";
    return;
  }

  sec.style.display = "block";
  const er = bench.eval_range || [];
  const cap = bench.initial_capital ? `${fmtMoney(bench.initial_capital)}元` : "19,938.20元";
  const regFull = (bench.regime_distribution || {}).full || {};
  const regOos = (bench.regime_distribution || {}).oos || {};
  if (metaEl) {
    metaEl.textContent =
      `基线本金 ${cap} · 区间 ${er[0] || "-"} ~ ${er[1] || "-"}（${bench.eval_days || "-"}日：` +
      `全绿${regFull.green ?? "-"}/黄${regFull.yellow ?? "-"}/红${regFull.red ?? "-"}，` +
      `OOS仅绿${regOos.green ?? "-"}/黄${regOos.yellow ?? "-"}/红${regOos.red ?? "-"}）· 高潮日 ${bench.climax_days_count ?? "-"}天`;
  }

  const ps = bench.plateau_summary || null;
  if (verdictEl) {
    if (ps && ps.audit_verdict) {
      const borderColor = ps.veto_triggered ? "#f59e0b" : "#10b981";
      const bg = ps.veto_triggered ? "rgba(245, 158, 11, 0.10)" : "rgba(16, 185, 129, 0.10)";
      verdictEl.innerHTML =
        `<div style="padding:8px 12px;border-left:3px solid ${borderColor};background:${bg};border-radius:4px;font-size:12px;line-height:1.5;">` +
        `${escHtml(ps.audit_verdict)}` +
        `</div>`;
    } else {
      verdictEl.innerHTML = "";
    }
  }

  const primaryId = String(bench.primary_baseline_id || "DUAL_V2_FIRST_BURST_REPO");
  tbody.innerHTML = bench.rows
    .map((r) => {
      const st = r.staged_stats || {};
      const tb = r.track_breakdown || {};
      const isPrimary = r.spec_id === primaryId;
      const isMainV2 = r.spec_id === "V2_STAGED_CALM_T3";
      const badge = isPrimary
        ? '<span class="badge accent">主协同</span> '
        : isMainV2
          ? '<span class="badge pass">主轨</span> '
          : "";
      const fillNote =
        tb.burst_fallback_fill > 0 ? `<br><span class="muted">含BURST补位 ${tb.burst_fallback_fill}笔</span>` : "";

      const stagedText =
        st.v2_trades > 0
          ? `${st.addon_triggered_count || 0}/${st.staged_attempts || 0}(${fmtNum(st.addon_trigger_rate_pct || 0, 1)}%) / 救${st.trial_half_stop_saved_count || 0}次<br>` +
            `<span class="muted">多佣${fmtNum(st.extra_addon_fee_yuan || 0, 1)}元 · 单手${st.fallback_single_shot_count || 0}</span>`
          : '<span class="muted">非两段式(BURST/单笔)</span>';

      const s2Text =
        r.slip_2x_full_pct !== null && r.slip_2x_full_pct !== undefined
          ? `${fmtPct(r.slip_2x_full_pct)}<br><span class="muted">OOS ${fmtNum(r.slip_2x_oos_pct, 2)}%</span>`
          : '<span class="muted">-</span>';

      const repoTxt =
        Number(r.repo_interest_yuan || 0) > 0
          ? `<span class="pos">+${fmtNum(r.repo_interest_yuan, 1)}元</span>`
          : '<span class="muted">0元</span>';

      return `
        <tr${isPrimary ? ' style="background:rgba(56,189,248,0.06);"' : ""}>
          <td>${badge}<strong>${escHtml(r.label || r.spec_id)}</strong><br><span class="muted">${escHtml(r.spec_id)} · ${r.full_trades || 0}笔(胜${fmtNum(r.full_win_rate_pct, 1)}%) · PF ${fmtNum(r.full_pf, 2)}${fillNote}</span></td>
          <td>${fmtPct(r.full_return_pct)}<br><span class="muted">MC正 ${fmtNum(r.mc_positive_prob_pct, 1)}%</span></td>
          <td>${fmtNum(r.full_mdd_pct, 2)}%<br><span class="muted">Calmar ${fmtNum(r.full_calmar, 2)}</span></td>
          <td>IS ${fmtPct(r.is_return_pct)}(${r.is_trades || 0})<br>OOS ${fmtPct(r.oos_return_pct)}(${r.oos_trades || 0}/${fmtNum(r.oos_win_rate_pct, 0)}%)</td>
          <td>${stagedText}</td>
          <td>全 ${fmtPct(r.ex_top2_full_pct)}<br>OOS ${fmtPct(r.ex_top2_oos_pct)}</td>
          <td>${s2Text}</td>
          <td>${fmtNum(r.avg_util_pct, 1)}% (低:${r.low_util_count || 0})<br>${repoTxt}</td>
        </tr>
      `;
    })
    .join("");

  if (plateauEl) {
    if (ps) {
      plateauEl.innerHTML =
        `<strong>双轨参数高原摘要：</strong>` +
        `V2 主轨 ${ps.v2_grid_size || 9} 点双窗全正 <strong>${ps.v2_both_positive_count ?? "-"}/${ps.v2_grid_size || 9}</strong>` +
        `（${fmtNum(ps.v2_both_positive_ratio_pct, 1)}%，FULL 中位 ${fmtPct(ps.v2_full_return_median_pct)}，OOS 中位 ${fmtPct(ps.v2_oos_return_median_pct)}）；` +
        `BURST 副攻 ${ps.burst_grid_size || 18} 点 OOS 正收益 ${ps.burst_oos_positive_count ?? "-"}/${ps.burst_grid_size || 18}` +
        `（中位 ${fmtPct(ps.burst_oos_return_median_pct)}），剔除最强第 1 笔 OOS 全正仅 <strong>${ps.burst_oos_ex_top1_positive_count ?? "-"}/${ps.burst_grid_size || 18}</strong>。`;
    } else {
      plateauEl.innerHTML = "";
    }
  }
}
