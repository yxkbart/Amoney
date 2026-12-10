"""盘后战报脱水格式化模块（2 万元主板主线高弹性单票满仓进攻日报，适配飞书、企微与 Telegram）。"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from src.backtest.position_sizer import calculate_single_stock_position
from src.data.market_regime import format_market_regime_summary

ENTRY_MODE_CN: Dict[str, str] = {
    "limit_up_relay": "弱转强/打板接力",
    "breakout_follow": "放量突破跟随",
    "intraday_pullback": "分时承接低吸",
    "watch_only": "空仓观望",
}


def truncate_utf8_bytes(text: str, max_bytes: int = 3900, suffix: str = "\n...(内容过长已截断)") -> str:
    """按 UTF-8 字节长度安全截断文本（规避企业微信 4096 字节上限报错）。"""
    raw = str(text or "")
    encoded = raw.encode("utf-8")
    if len(encoded) <= max_bytes:
        return raw
    suffix_bytes = suffix.encode("utf-8")
    budget = max(0, max_bytes - len(suffix_bytes))
    cut = encoded[:budget].decode("utf-8", errors="ignore").rstrip()
    return f"{cut}{suffix}"


def truncate_chars(text: str, max_chars: int = 3900, suffix: str = "\n...(内容过长已截断)") -> str:
    """按字符长度安全截断文本（规避 Telegram 4096 字符上限）。"""
    raw = str(text or "")
    if len(raw) <= max_chars:
        return raw
    budget = max(0, max_chars - len(suffix))
    return f"{raw[:budget].rstrip()}{suffix}"


@dataclass
class FormattedReport:
    """多渠道通用战报渲染结果。"""

    trade_date: str
    title: str
    markdown: str
    telegram_html: str
    feishu_sections: List[str] = field(default_factory=list)
    dashboard_url: str = "http://127.0.0.1:8866"


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "待满期"
    v = float(val)
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.2f}%"


def _fmt_ratio_pct(val: Any) -> str:
    if val is None:
        return "-"
    v = float(val)
    if abs(v) <= 1.5:
        return f"{v * 100.0:.2f}%"
    return f"{v:.2f}%"


def _fmt_ump_tag(ump_status: str, ump_rules: Sequence[str]) -> str:
    if ump_status == "veto":
        rule_txt = ",".join(ump_rules[:2]) if ump_rules else "陷阱否决"
        return f"⛔UMP否决({rule_txt})"
    if ump_status == "downgrade":
        rule_txt = ",".join(ump_rules[:2]) if ump_rules else "陷阱降级"
        return f"⚠️UMP降级({rule_txt})"
    return "✅UMP通过"


def build_daily_digest(
    trade_date: str,
    funnel_stats: Dict[str, Any] | None = None,
    decisions: Sequence[Dict[str, Any]] | None = None,
    backtest_summary: Dict[str, Any] | None = None,
    dashboard_url: str = "http://127.0.0.1:8866",
    is_mock: bool = False,
    max_stocks: int = 8,
    candidates: Sequence[Dict[str, Any]] | None = None,
    hot_concepts: Sequence[Dict[str, Any]] | None = None,
    money_flow_fallback: bool = False,
    market_regime: Dict[str, Any] | None = None,
) -> FormattedReport:
    """
    将 2 万元主板主线进攻盘后全流程结果格式化为精炼脱水战报：
    - 漏斗压缩概览 + 大盘体制门控水位 + 近 5 日主线 Top 概念 + UMP 短线陷阱裁决统计；
    - Top 标的进攻因子（主线、热榜/飙升、RPS20、20日振幅、5日换手、5/20量比、扫雷黄牌）、单票满仓手数/利用率与 T+1 触发计划；
    - 历史推荐短线 T+1 / T+2 / T+3 / T+5 与混合两段式（Hybrid）扣费后净胜率及相对沪深 300 超额收益；
    - 本地进攻雷达看板访问地址。
    """
    mode_tag = " [Mock演练]" if is_mock else ""
    title = f"2万元主板主线进攻日报（{trade_date}）{mode_tag}"

    fstats = funnel_stats or {}
    decs = list(decisions or [])
    bt = backtest_summary or {}
    cand_by_sym = {
        str(c.get("symbol")): c for c in (candidates or []) if isinstance(c, dict) and c.get("symbol")
    }

    ump_pass = sum(1 for d in decs if (d.get("ump_verdict") or {}).get("status", d.get("ump_status")) == "pass")
    ump_down = sum(1 for d in decs if (d.get("ump_verdict") or {}).get("status", d.get("ump_status")) == "downgrade")
    ump_veto = sum(1 for d in decs if (d.get("ump_verdict") or {}).get("status", d.get("ump_status")) == "veto")

    # 1. 顶部概览段
    overview_lines = [f"### {title}"]
    overview_lines.append(
        "- **账户纪律**：2 万元主板单票满仓（MAX_HOLDINGS=1）｜ 协同方案 A（V2 两段式+固定T+3/-5%硬止损为主导，绿灯 V2 踏空由 BURST+Momentum Ride 替补，空仓 14:55 前配置 1 天期逆回购）"
    )
    if isinstance(market_regime, dict) and market_regime.get("status") == "ok":
        overview_lines.append(f"- **大盘体制门控**：{format_market_regime_summary(market_regime)}")
    if fstats:
        overview_lines.append(
            f"- **主板进攻漏斗**：全主板 `{fstats.get('universe_total', 0)}` → 激进硬筛 `{fstats.get('stage1_passed', 0)}` "
            f"→ 强动量初选 `{fstats.get('stage2_shortlist', 0)}` → 扫雷红黄牌放行 `{fstats.get('stage3_passed_mine', 0)}` "
            f"→ Top `{fstats.get('top_n', 0)}`"
        )
    if hot_concepts:
        top_c_txt = "、".join(
            f"{c.get('name')}({c.get('ret_5d_pct', 0):+.1f}%)" for c in list(hot_concepts)[:5] if c.get("name")
        )
        if top_c_txt:
            overview_lines.append(f"- **领涨主线前 5**：{top_c_txt}")
    if money_flow_fallback:
        overview_lines.append("- **降级提示**：资金流接口处于降级状态（`money_flow_fallback=true`），已自动跳过资金流加分项")
    overview_lines.append(
        f"- **AI 与 UMP 陷阱裁决**：研判 `{len(decs)}` 只 ｜ ✅通过 `{ump_pass}` ｜ ⚠️降级 `{ump_down}` ｜ ⛔否决 `{ump_veto}`"
    )
    overview_md = "\n".join(overview_lines)

    # 2. Top 候选股进攻因子、满仓手数与 T+1 触发计划
    stock_lines = ["#### 一、Top 主线标的进攻计划（2万元单票满仓）"]
    if not decs:
        stock_lines.append("- 今日暂无进入 AI 研判的候选标的。")
    else:
        for idx, d in enumerate(decs[: max(1, int(max_stocks))], start=1):
            sym = str(d.get("symbol") or "")
            name = str(d.get("stock_name") or d.get("name") or sym)
            ref_close = float(d.get("ref_close_price") or d.get("ref_close") or 0.0)
            q_score = d.get("quant_score") or 0.0
            llm_rating = str(d.get("llm_rating") or "-")
            final_rating = str(d.get("final_rating") or llm_rating)

            ump_v = d.get("ump_verdict") if isinstance(d.get("ump_verdict"), dict) else {}
            ump_status = str(ump_v.get("status") or d.get("ump_status") or "pass")
            ump_hits = ump_v.get("hits") or d.get("ump_reasons") or []
            ump_rules = [
                str(h.get("rule_name") or h.get("rule_code") or "")
                for h in ump_hits
                if isinstance(h, dict)
            ]
            ump_tag = _fmt_ump_tag(ump_status, ump_rules)

            cand = cand_by_sym.get(sym) or {}
            main_concept = cand.get("main_concept") or "主线待核"
            rps20 = cand.get("rps_20")
            avg_amp = cand.get("avg_amplitude_20d")
            avg_turn5 = cand.get("avg_turnover_5d")
            vr520 = cand.get("vol_ratio_5_20")
            hot_rk = cand.get("hot_rank")
            sky_rk = cand.get("skyrocket_rank")
            hot_chg = int(cand.get("hot_rank_change") or 0)
            mine_obj = cand.get("mine_clearance") if isinstance(cand.get("mine_clearance"), dict) else {}
            mine_sc = mine_obj.get("score")
            mine_yellow = (
                str(mine_obj.get("risk_tier") or "") == "yellow_warn"
                or (not mine_obj.get("has_high_risk") and mine_sc is not None and 55.0 <= float(mine_sc) < 70.0)
            )

            dash = d.get("dashboard") if isinstance(d.get("dashboard"), dict) else {}
            t1_plan = dash.get("t1_plan") if isinstance(dash.get("t1_plan"), dict) else {}
            entry_mode_raw = str(t1_plan.get("entry_mode") or "watch_only")
            entry_mode_cn = ENTRY_MODE_CN.get(entry_mode_raw, entry_mode_raw)

            pos_calc = calculate_single_stock_position(ref_close)
            plan_shares = t1_plan.get("planned_shares", pos_calc.shares)
            plan_util = t1_plan.get("capital_utilization_pct", pos_calc.capital_utilization_pct)
            hard_stop = t1_plan.get("hard_stop_price") or (dash.get("key_levels") or {}).get("stop_loss_price")
            trigger_cond = str(t1_plan.get("trigger_condition") or dash.get("core_conclusion") or "").strip()
            if len(trigger_cond) > 90:
                trigger_cond = trigger_cond[:87] + "..."

            low_util_warn = " ⚠️半仓警戒" if (0.0 < float(plan_util or 0.0) < 0.75) else ""
            factor_parts = [f"主线:{main_concept}"]
            if hot_rk is not None:
                hot_str = f"🔥热榜#{hot_rk}"
                if sky_rk is not None:
                    hot_str += f"/飙升#{sky_rk}"
                elif hot_chg > 0:
                    hot_str += f"/飙+{hot_chg}"
                factor_parts.append(hot_str)
            elif sky_rk is not None:
                factor_parts.append(f"🔥飙升#{sky_rk}")
            if mine_yellow:
                factor_parts.append(f"🟨扫雷黄牌({mine_sc:.0f}分)" if mine_sc is not None else "🟨扫雷黄牌")
            if rps20 is not None:
                factor_parts.append(f"RPS20={float(rps20):.1f}")
            if avg_amp is not None:
                factor_parts.append(f"20日振幅={_fmt_ratio_pct(avg_amp)}")
            if avg_turn5 is not None:
                factor_parts.append(f"5日换手={_fmt_ratio_pct(avg_turn5)}")
            if vr520 is not None:
                factor_parts.append(f"5/20量比={float(vr520):.2f}")

            rating_txt = final_rating if llm_rating == final_rating else f"{llm_rating}→{final_rating}"
            track_raw = str(d.get("strategy_track") or cand.get("strategy_track") or "v2_trend").strip().lower()
            track_badge = " ⚡[短线爆发]" if track_raw in ("burst_swing", "limit_up_relay") else ""
            stock_lines.append(
                f"{idx}. **{sym} {name}**{track_badge}（现价 `{ref_close:.2f}` ｜ 量化 `{q_score}` ｜ 评级 `{rating_txt}` ｜ {ump_tag}）\n"
                f"   - 进攻因子：{' ｜ '.join(factor_parts)}\n"
                f"   - 满仓计划：`{entry_mode_cn}` ｜ 股数 `{plan_shares}` 股（利用率 `{float(plan_util or 0.0) * 100:.1f}%`{low_util_warn}）｜ 硬止损 `{hard_stop}`\n"
                f"   - T+1 触发：{trigger_cond}"
            )
    stocks_md = "\n".join(stock_lines)

    # 3. 历史推荐短线、Hybrid 混合两段式与 Momentum Ride 扣费回测摘要
    bt_lines = ["#### 二、扣费回测表现（短线 T+1/2/3/5 + Hybrid V2 + Momentum Ride）"]
    by_horizon = bt.get("by_horizon") or {}
    by_trend = bt.get("by_trend_ride") if isinstance(bt.get("by_trend_ride"), dict) else None
    by_mr = bt.get("by_momentum_ride") if isinstance(bt.get("by_momentum_ride"), dict) else None
    entry_mode = bt.get("entry_mode") or "next_open"
    mode_cn = "次日开盘入场(T+1 open)" if entry_mode == "next_open" else "评估日收盘入场"
    if not by_horizon or bt.get("recommendation_count", 0) == 0:
        bt_lines.append(f"- 口径：`{entry_mode}`（{mode_cn}），暂无已满期历史推荐样本。")
    else:
        bt_lines.append(f"- 口径：`{entry_mode}`（{mode_cn}） ｜ 累计推荐样本 `{bt.get('recommendation_count', 0)}` 条")
        for h_key in ("T+1", "T+2", "T+3", "T+5"):
            st = by_horizon.get(h_key)
            if not st:
                continue
            ev_cnt = int(st.get("evaluated_count") or 0)
            tot_cnt = int(st.get("total_records") or 0)
            limit_up_cnt = int(st.get("untradable_limit_up_count") or 0)
            stop_cnt = int(st.get("stop_loss_count") or 0)
            extra_parts: List[str] = []
            if limit_up_cnt > 0:
                extra_parts.append(f"一字板跳过 {limit_up_cnt}")
            if stop_cnt > 0:
                extra_parts.append(f"硬止损 {stop_cnt}")
            extra_note = f"（{' / '.join(extra_parts)}）" if extra_parts else ""
            if ev_cnt == 0:
                bt_lines.append(f"- **{h_key}**：可成交 `0/{tot_cnt}`（等待满期）{extra_note}")
            else:
                fee_txt = f" ｜ 均费 `{st.get('avg_total_fees'):.2f}元`" if st.get("avg_total_fees") is not None else ""
                bt_lines.append(
                    f"- **{h_key}**：可成交 `{ev_cnt}/{tot_cnt}` ｜ 扣费净均收益 `{_fmt_pct(st.get('avg_return_pct'))}` "
                    f"｜ 胜率 `{st.get('win_rate_pct'):.1f}%` ｜ 沪深300超额 `{_fmt_pct(st.get('avg_excess_return_pct'))}`"
                    f"{fee_txt}{extra_note}"
                )
        if by_trend and int(by_trend.get("total_records") or 0) > 0:
            ev_tr = int(by_trend.get("evaluated_count") or 0)
            tot_tr = int(by_trend.get("total_records") or 0)
            if ev_tr == 0:
                bt_lines.append(f"- **Hybrid 混合两段式**：可成交 `0/{tot_tr}`（等待次日入场追踪）")
            else:
                fee_tr = f" ｜ 均费 `{by_trend.get('avg_total_fees'):.2f}元`" if by_trend.get("avg_total_fees") is not None else ""
                bt_lines.append(
                    f"- **Hybrid 混合两段式**：可成交 `{ev_tr}/{tot_tr}` ｜ 扣费净均收益 `{_fmt_pct(by_trend.get('avg_return_pct'))}` "
                    f"｜ 胜率 `{by_trend.get('win_rate_pct'):.1f}%` ｜ 沪深300超额 `{_fmt_pct(by_trend.get('avg_excess_return_pct'))}`"
                    f"{fee_tr}"
                )
        if by_mr and int(by_mr.get("total_records") or 0) > 0:
            ev_mr = int(by_mr.get("evaluated_count") or 0)
            tot_mr = int(by_mr.get("total_records") or 0)
            if ev_mr == 0:
                bt_lines.append(f"- **Momentum Ride（短线动量）**：可成交 `0/{tot_mr}`（等待次日入场追踪）")
            else:
                fee_mr = f" ｜ 均费 `{by_mr.get('avg_total_fees'):.2f}元`" if by_mr.get("avg_total_fees") is not None else ""
                bt_lines.append(
                    f"- **Momentum Ride（短线动量）**：可成交 `{ev_mr}/{tot_mr}` ｜ 扣费净均收益 `{_fmt_pct(by_mr.get('avg_return_pct'))}` "
                    f"｜ 胜率 `{by_mr.get('win_rate_pct'):.1f}%` ｜ 沪深300超额 `{_fmt_pct(by_mr.get('avg_excess_return_pct'))}`"
                    f"{fee_mr}"
                )
    backtest_md = "\n".join(bt_lines)

    footer_md = f"---\n本地 2 万元主板进攻雷达看板：{dashboard_url}"
    full_md = "\n\n".join([overview_md, stocks_md, backtest_md, footer_md])

    # 构造 Telegram HTML（严格转义正文并保留清晰层级）
    tg_lines: List[str] = [f"<b>{html.escape(title)}</b>"]
    if isinstance(market_regime, dict) and market_regime.get("status") == "ok":
        tg_lines.append(f"大盘门控：{html.escape(format_market_regime_summary(market_regime))}")
    if fstats:
        tg_lines.append(
            f"漏斗：全主板 {fstats.get('universe_total', 0)} → 硬筛 {fstats.get('stage1_passed', 0)} "
            f"→ 扫雷 {fstats.get('stage3_passed_mine', 0)} → Top {fstats.get('top_n', 0)}"
        )
    tg_lines.append(f"AI/UMP：研判 {len(decs)} 只 ｜ 通过 {ump_pass} ｜ 降级 {ump_down} ｜ 否决 {ump_veto}")
    tg_lines.append("")
    tg_lines.append("<b>一、Top 主线标的与 T+1 满仓计划</b>")
    for idx, d in enumerate(decs[: max(1, int(max_stocks))], start=1):
        sym = html.escape(str(d.get("symbol") or ""))
        name = html.escape(str(d.get("stock_name") or d.get("name") or sym))
        ref_close = float(d.get("ref_close_price") or d.get("ref_close") or 0.0)
        final_rating = html.escape(str(d.get("final_rating") or "-"))
        ump_v = d.get("ump_verdict") if isinstance(d.get("ump_verdict"), dict) else {}
        ump_status = str(ump_v.get("status") or d.get("ump_status") or "pass")
        ump_hits = ump_v.get("hits") or d.get("ump_reasons") or []
        ump_rules = [str(h.get("rule_name") or h.get("rule_code") or "") for h in ump_hits if isinstance(h, dict)]
        ump_tag = html.escape(_fmt_ump_tag(ump_status, ump_rules))
        dash = d.get("dashboard") if isinstance(d.get("dashboard"), dict) else {}
        t1_plan = dash.get("t1_plan") if isinstance(dash.get("t1_plan"), dict) else {}
        mode_cn_item = html.escape(ENTRY_MODE_CN.get(str(t1_plan.get("entry_mode") or "watch_only"), "观望"))
        shares_item = t1_plan.get("planned_shares", 0)
        hard_stop_item = t1_plan.get("hard_stop_price", "-")
        tg_lines.append(
            f"{idx}. <b>{sym} {name}</b> 现价 {ref_close:.2f} ｜ {final_rating} ｜ {ump_tag} ｜ "
            f"{mode_cn_item} {shares_item}股 止损{hard_stop_item}"
        )

    tg_lines.append("")
    tg_lines.append(f"<b>二、扣费回测（{html.escape(entry_mode)}）</b>")
    if by_horizon and bt.get("recommendation_count", 0) > 0:
        for h_key in ("T+1", "T+2", "T+3", "T+5"):
            st = by_horizon.get(h_key)
            if not st:
                continue
            ev_cnt = int(st.get("evaluated_count") or 0)
            tot_cnt = int(st.get("total_records") or 0)
            if ev_cnt == 0:
                tg_lines.append(f"• {h_key}: 0/{tot_cnt} 待满期")
            else:
                tg_lines.append(
                    f"• {h_key}: 净收益 {_fmt_pct(st.get('avg_return_pct'))} | "
                    f"胜率 {st.get('win_rate_pct'):.1f}% | 超额 {_fmt_pct(st.get('avg_excess_return_pct'))}"
                )
        if by_trend and int(by_trend.get("evaluated_count") or 0) > 0:
            tg_lines.append(
                f"• Hybrid两段式: 净收益 {_fmt_pct(by_trend.get('avg_return_pct'))} | "
                f"胜率 {by_trend.get('win_rate_pct'):.1f}% | 超额 {_fmt_pct(by_trend.get('avg_excess_return_pct'))}"
            )
        if by_mr and int(by_mr.get("evaluated_count") or 0) > 0:
            tg_lines.append(
                f"• MomentumRide: 净收益 {_fmt_pct(by_mr.get('avg_return_pct'))} | "
                f"胜率 {by_mr.get('win_rate_pct'):.1f}% | 超额 {_fmt_pct(by_mr.get('avg_excess_return_pct'))}"
            )
    else:
        tg_lines.append("• 暂无满期样本")

    tg_lines.append("")
    tg_lines.append(f"看板：{html.escape(dashboard_url)}")
    tg_html = truncate_chars("\n".join(tg_lines), max_chars=3900)

    return FormattedReport(
        trade_date=trade_date,
        title=title,
        markdown=full_md,
        telegram_html=tg_html,
        feishu_sections=[overview_md, stocks_md, backtest_md, footer_md],
        dashboard_url=dashboard_url,
    )
