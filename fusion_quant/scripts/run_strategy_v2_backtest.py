"""Step 2 离线新策略 V2 Walk-Forward 全 184 日零缺口消融与防过拟合验正脚本。

硬红线约束：
- 100% 纯离线运行，零外网请求；
- 严禁修改线上默认策略逻辑及 data_store/app.db、portfolio.md、trade_log.md（自动 SHA256 校验）；
- 产物独立输出至 data_store/walk_forward_reports/strategy_v2_*.{json,md}。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.strategy_v2 import run_strategy_v2_ablation_suite
from src.config import get_settings


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):+.2f}%" if signed else f"{float(val):.2f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def render_v2_markdown_report(
    res: Dict[str, Any],
    v1_baselines: Dict[str, Any],
) -> str:
    """将 V1 基准、V2 10 组消融、横截面源头诊断与参数稳健性高原程序化渲染为 Markdown 报告。"""
    meta = res["meta"]
    gates = res["gate_days_stats"]
    ab = res["ablation_results"]
    cs = res["cross_section_comparison"]
    plateau = res["parameter_plateau"]

    lines: List[str] = []
    lines.append("# Step 2 离线新策略 V2 全周期零缺口 Walk-Forward 验正与防过拟合分析报告")
    lines.append("")
    lines.append("## 一、实验边界与严苛样本外盲考声明")
    lines.append("")
    lines.append(
        f"- **全样本零缺口窗**：`{meta['eval_range'][0]} ~ {meta['eval_range'][1]}`（共 **{meta['eval_dates_count']}** 个交易日；"
        f"IS 前半段 `{meta['is_range'][0]} ~ {meta['is_range'][1]}` 92 日，锁死 OOS 后半段 `{meta['oos_range'][0]} ~ {meta['oos_range'][1]}` 92 日；"
        "五大宽基 5/5 满 20 日真 MA20 与斜率 100% 覆盖）。"
    )
    lines.append(
        "- **严格同口径约束**：初始本金 20,000 元、`MAX_HOLDINGS=1` 单槽位动态复利、T+1 开盘入场、0.15% 单边涨跌停钳位滑点、"
        "万 2.5 佣金（单边最低 5 元）+ 万 5 印花税 + 十万分之一过户费、跳过一字涨停与停牌、一字跌停顺延与期末盯市结算、Top 1 违规不顺延。"
    )
    lines.append("- **防过拟合纪律**：策略规则与大盘双确认仅基于 IS 92 日全主板解剖定型，一次性在锁死 OOS 92 日盲考，并附 18 点参数邻域高原测试。")
    lines.append("")
    lines.append("### 1.1 各级大盘总闸门可出手交易日统计")
    lines.append("")
    lines.append("| 门控级别 | 全样本 (184日) | IS (92日) | OOS (92日) |")
    lines.append("|---|---:|---:|---:|")
    for k, cname in (
        ("red_only", "仅红灯空仓（旧 G2 口径：绿+黄放行）"),
        ("green_only", "仅绿灯放行（五大宽基 >=4/5 站上 MA20）"),
        ("green_breadth_45", "绿灯 + 全主板宽度 >=45%"),
        ("green_dual_soft", "温和双确认（绿灯 + 斜率>=2/5 + 宽度>=40%）"),
        ("green_dual_strict", "严格双确认（绿灯 + 斜率>=3/5 + 宽度>=45%）"),
    ):
        st = gates.get(k) or {}
        lines.append(f"| {cname} | {st.get('full', 0)} 日 | {st.get('is', 0)} 日 | {st.get('oos', 0)} 日 |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 二、V1 旧基线 vs V2 新策略 10 组消融对照总表（IS / OOS 独立 2 万元重设本金 + 全样本 184 日复利）")
    lines.append("")
    lines.append(
        "| 组别 | 策略定义 | IS 收益 | OOS 收益 | 全样本收益 | 净值 | MTM 回撤 | 年 Calmar | 胜率 | 盈亏比 (PF) | 笔数 (IS/OOS) | IS 超300 | OOS 超300 | 全超300 | 仓位暴露 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    # 先放 V1 基准行
    for b_id, b_label in (
        ("G0", "V1旧基准: Top1 + 固定T+3(-5%)"),
        ("G2", "V1旧门控: Top1 + 旧Hybrid + 红灯空仓"),
        ("D_G3_STRICT", "V1旧最优: Top1不顺延 + 旧Hybrid + 红灯空仓"),
    ):
        b = v1_baselines.get(b_id)
        if not b:
            continue
        f = b["full"]
        ir = b["is_independent"]
        or_ = b["oos_independent"]
        sub_al = (f.get("subwindow_excess") or {}).get("csi300_aligned_window") or {}
        lines.append(
            f"| **{b_id} (V1)** | {b_label} | {_fmt_pct(ir['total_return_pct'])} | {_fmt_pct(or_['total_return_pct'])} | "
            f"{_fmt_pct(f['total_return_pct'])} | {_fmt_num(f['nav'], 4)} | {_fmt_pct(f['daily_mtm_mdd_pct'], False)} | "
            f"{_fmt_num(f['calmar_ann_mtm'], 2)} | {_fmt_pct(f['win_rate_pct'], False)} | "
            f"{_fmt_num(f['payoff_ratio'], 2)} ({_fmt_num(f['profit_factor'], 2)}) | "
            f"{f['executed_trades']} ({ir['executed_trades']}/{or_['executed_trades']}) | "
            f"{_fmt_pct(ir.get('excess_vs_csi300_pct'))} | {_fmt_pct(or_.get('excess_vs_csi300_pct'))} | "
            f"{_fmt_pct(sub_al.get('excess_vs_csi300_pct'))} | {_fmt_pct(f['exposure_pct'], False)} |"
        )

    # 再放 V2 13 组消融行
    for gid in ("V2_0", "V2_1", "V2_2", "V2_3", "V2_4", "V2_5", "V2_6", "V2_7", "V2_8", "V2_9", "V2_10", "V2_11", "V2_12"):
        item = ab.get(gid)
        if not item:
            continue
        f = item["full"]
        ir = item["is_independent"]
        or_ = item["oos_independent"]
        lines.append(
            f"| **{gid}** | {item['label']} | {_fmt_pct(ir['total_return_pct'])} | {_fmt_pct(or_['total_return_pct'])} | "
            f"{_fmt_pct(f['total_return_pct'])} | {_fmt_num(f['nav'], 4)} | {_fmt_pct(f['daily_mtm_mdd_pct'], False)} | "
            f"{_fmt_num(f['calmar_ann_mtm'], 2)} | {_fmt_pct(f['win_rate_pct'], False)} | "
            f"{_fmt_num(f['payoff_ratio'], 2)} ({_fmt_num(f['profit_factor'], 2)}) | "
            f"{f['executed_trades']} ({ir['executed_trades']}/{or_['executed_trades']}) | "
            f"{_fmt_pct(ir.get('excess_vs_csi300_pct'))} | {_fmt_pct(or_.get('excess_vs_csi300_pct'))} | "
            f"{_fmt_pct(f.get('excess_vs_csi300_pct'))} | {_fmt_pct(f['exposure_pct'], False)} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、剥离单槽位路径依赖：选股源头横截面裸 T+3 / T+5 对比（V1 vs V2）")
    lines.append("")
    lines.append("| 选股引擎 | Top1涨停占比 | Top1中位RPS20 | Top1均乖离 | Top1均换手 | 全池裸T+3 (IS/OOS) | Rank#1裸T+3 | Rank#6-20裸T+3 | 双确认期全池T+3 (T+5) | 双确认期Rank#1 T+3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, cname in (("v1", "V1 旧四维评分"), ("v2_pullback", "V2_PULLBACK 强势回踩"), ("v2_trend", "V2_TREND 趋势低换手")):
        d = cs.get(key) or {}
        if not d:
            continue
        tp = d.get("top1_profile") or {}
        ov = d.get("overall") or {}
        rk = d.get("by_rank") or {}
        dg = d.get("dual_gate_overall") or {}
        dg1 = d.get("dual_gate_rank1") or {}
        r1 = rk.get("rank_1") or {}
        r610 = rk.get("rank_6_10") or {}
        r1120 = rk.get("rank_11_20") or {}
        tail_vals = [x for x in (r610.get("mean_t3"), r1120.get("mean_t3")) if x is not None]
        tail_avg = sum(tail_vals) / len(tail_vals) if tail_vals else None
        lines.append(
            f"| **{cname}** | {_fmt_pct(tp.get('limit_up_ratio_pct'), False)} | {_fmt_num(tp.get('median_rps20'), 1)} | "
            f"{_fmt_pct(tp.get('mean_bias_ma5_pct'))} | {_fmt_pct(tp.get('mean_turnover_pct'), False)} | "
            f"{_fmt_pct(ov.get('mean_t3'))} ({_fmt_pct(ov.get('is_t3'))}/{_fmt_pct(ov.get('oos_t3'))}) | "
            f"{_fmt_pct(r1.get('mean_t3'))} | {_fmt_pct(tail_avg)} | "
            f"{_fmt_pct(dg.get('mean_t3'))} ({_fmt_pct(dg.get('mean_t5'))}) | {_fmt_pct(dg1.get('mean_t3'))} (n={dg1.get('n', 0)}) |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 四、跨参数稳健性高原测试（18 点邻域：宽度 {40%,45%,50%} × 收盘保本 {+6%,+8%,+10%} × 时间止损 {3d,5d}）")
    lines.append("")
    for src_key, cname in (("v2_pullback", "V2_PULLBACK 强势回踩"), ("v2_trend", "V2_TREND 趋势低换手")):
        pts = plateau.get(src_key) or []
        if not pts:
            continue
        pos_full = sum(1 for p in pts if p["full_ret_pct"] > 0.0)
        pos_excess_full = sum(1 for p in pts if (p["full_excess_csi300_pct"] or -999) > 0.0)
        pos_excess_oos = sum(1 for p in pts if (p["oos_excess_csi300_pct"] or -999) > 0.0)
        med_full = sorted(p["full_ret_pct"] for p in pts)[len(pts) // 2]
        med_oos = sorted(p["oos_ret_pct"] for p in pts)[len(pts) // 2]
        med_mdd = sorted(p["full_mdd_pct"] for p in pts)[len(pts) // 2]
        lines.append(
            f"### {cname}（共 {len(pts)} 组邻域参数）"
        )
        lines.append(
            f"- 全样本正绝对收益：**{pos_full}/{len(pts)}** ｜ 全样本跑赢沪深 300：**{pos_excess_full}/{len(pts)}** ｜ "
            f"OOS 跑赢沪深 300：**{pos_excess_oos}/{len(pts)}** ｜ 中位全样本收益 **{_fmt_pct(med_full)}** ｜ "
            f"中位 OOS 收益 **{_fmt_pct(med_oos)}** ｜ 中位 MTM 回撤 **{_fmt_pct(med_mdd, False)}**"
        )
        lines.append("")
        lines.append("| 宽度门槛 | 收盘保本激活 | 时间止损 | IS 收益 | OOS 收益 | 全样本收益 | MTM 回撤 | 全超沪深300 | OOS 超沪深300 | 笔数(IS/OOS) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in pts:
            lines.append(
                f"| {p['breadth_th']*100:.0f}% | +{p['close_be_activate_pct']*100:.0f}% | {p['time_stop_days']}d | "
                f"{_fmt_pct(p['is_ret_pct'])} | {_fmt_pct(p['oos_ret_pct'])} | {_fmt_pct(p['full_ret_pct'])} | "
                f"{_fmt_pct(p['full_mdd_pct'], False)} | {_fmt_pct(p['full_excess_csi300_pct'])} | "
                f"{_fmt_pct(p['oos_excess_csi300_pct'])} | {p['trades_full']} ({p['trades_is']}/{p['trades_oos']}) |"
            )
        lines.append("")

    lines.append("## 五、主力候选 `V2_TREND | 红灯空仓 | 固定T+3(-5%)` 9 点邻域参数高原（乖离上限 × 换手上限）")
    lines.append("")
    t3_pts = res.get("trend_t3_plateau") or []
    if t3_pts:
        both_pos = sum(1 for p in t3_pts if p["is_ret_pct"] > 0 and p["oos_ret_pct"] > 0)
        lines.append(
            f"- IS 与锁死 OOS 双段同时正收益：**{both_pos}/{len(t3_pts)}** ｜ "
            f"全样本收益区间 **{_fmt_pct(min(p['full_ret_pct'] for p in t3_pts))} ~ {_fmt_pct(max(p['full_ret_pct'] for p in t3_pts))}** ｜ "
            f"OOS 收益区间 **{_fmt_pct(min(p['oos_ret_pct'] for p in t3_pts))} ~ {_fmt_pct(max(p['oos_ret_pct'] for p in t3_pts))}** ｜ "
            f"MTM 最大回撤区间 **{_fmt_pct(min(p['full_mdd_pct'] for p in t3_pts), False)} ~ {_fmt_pct(max(p['full_mdd_pct'] for p in t3_pts), False)}**"
        )
        lines.append("")
        lines.append("| MA5 乖离上限 | 当日换手上限 | IS 收益 | OOS 收益 | 全样本收益 | MTM 回撤 | 胜率 | PF | 全超沪深300 | OOS 超沪深300 | 笔数(IS/OOS) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in t3_pts:
            lines.append(
                f"| <= {p['max_bias_ma5']:.1f}% | <= {p['max_turnover']*100:.0f}% | "
                f"{_fmt_pct(p['is_ret_pct'])} | {_fmt_pct(p['oos_ret_pct'])} | {_fmt_pct(p['full_ret_pct'])} | "
                f"{_fmt_pct(p['full_mdd_pct'], False)} | {_fmt_pct(p['win_rate_pct'], False)} | {_fmt_num(p['profit_factor'], 2)} | "
                f"{_fmt_pct(p['full_excess_csi300_pct'])} | {_fmt_pct(p['oos_excess_csi300_pct'])} | "
                f"{p['trades_full']} ({p['trades_is']}/{p['trades_oos']}) |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 2 离线策略 V2 全周期零缺口 Walk-Forward 验正")
    parser.add_argument("--force-recompute", action="store_true", help="忽略本地 V2 快照缓存强制重算")
    args = parser.parse_args()

    cfg = get_settings()
    report_dir = cfg.data_store_dir / "walk_forward_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    protected_files = [
        cfg.sqlite_path,
        PROJECT_ROOT.parent / "portfolio.md",
        PROJECT_ROOT.parent / "trade_log.md",
    ]
    hashes_before = {str(p): _sha256_file(p) for p in protected_files}

    v1_cache = report_dir / "daily_top20_snapshots.json"
    v2_cache = report_dir / "v2_daily_snapshots.json"
    v1_ablation_path = report_dir / "ablation_results.json"
    v1_baselines: Dict[str, Any] = {}
    if v1_ablation_path.exists():
        v1_baselines = (json.loads(v1_ablation_path.read_text(encoding="utf-8")).get("results") or {})

    t0 = time.perf_counter()
    print("[1/2] 开始执行 Step 2 离线新策略 V2 全 184 日选股、10 组消融与 18 点参数高原验正...")
    res = run_strategy_v2_ablation_suite(
        settings=cfg,
        v1_cache_path=v1_cache,
        v2_cache_path=v2_cache,
        warmup_days=60,
        force_recompute=bool(args.force_recompute),
    )

    print("[2/2] 校验受保护文件并写入 V2 报告产物...")
    hashes_after = {str(p): _sha256_file(p) for p in protected_files}
    if hashes_before != hashes_after:
        raise RuntimeError(f"严重红线违背：受保护文件发生变化！before={hashes_before}, after={hashes_after}")

    # 剥离逐笔 trades 精简摘要落盘，完整 JSON 一并保存
    out_json = report_dir / "strategy_v2_results.json"
    out_md = report_dir / "strategy_v2_report.md"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_v2_markdown_report(res, v1_baselines=v1_baselines)
    out_md.write_text(md_text, encoding="utf-8")

    # 控制台简表打印
    print("\n" + "=" * 130)
    print(f"Step 2 离线策略 V2 验正完成（总耗时 {time.perf_counter() - t0:.2f}s）")
    print("=" * 130)
    print("大盘门控可出手日数:", res["gate_days_stats"])
    print(f"\n{'组别':<12} {'IS收益':>8} {'OOS收益':>8} {'全样本':>8} {'净值':>7} {'MTM回撤':>8} {'胜率':>7} {'盈亏比':>6} {'PF':>5} {'笔(I/O)':>10} {'OOS超300':>9} {'全超300':>8} {'仓位%':>6}")
    print("-" * 124)
    for b_id in ("G0", "G2", "D_G3_STRICT"):
        b = v1_baselines.get(b_id)
        if not b:
            continue
        f, ir, or_ = b["full"], b["is_independent"], b["oos_independent"]
        sub_al = (f.get("subwindow_excess") or {}).get("csi300_aligned_window") or {}
        print(
            f"{b_id+'(V1)':<12} {_fmt_pct(ir['total_return_pct']):>8} {_fmt_pct(or_['total_return_pct']):>8} "
            f"{_fmt_pct(f['total_return_pct']):>8} {_fmt_num(f['nav'], 4):>7} {_fmt_pct(f['daily_mtm_mdd_pct'], False):>8} "
            f"{_fmt_pct(f['win_rate_pct'], False):>7} {_fmt_num(f['payoff_ratio'], 2):>6} {_fmt_num(f['profit_factor'], 2):>5} "
            f"{str(f['executed_trades'])+'('+str(ir['executed_trades'])+'/'+str(or_['executed_trades'])+')':>10} "
            f"{_fmt_pct(or_.get('excess_vs_csi300_pct')):>9} {_fmt_pct(sub_al.get('excess_vs_csi300_pct')):>8} {_fmt_pct(f['exposure_pct'], False):>6}"
        )
    print("-" * 124)
    for gid in ("V2_0", "V2_1", "V2_2", "V2_3", "V2_4", "V2_5", "V2_6", "V2_7", "V2_8", "V2_9", "V2_10", "V2_11", "V2_12"):
        it = res["ablation_results"].get(gid)
        if not it:
            continue
        f, ir, or_ = it["full"], it["is_independent"], it["oos_independent"]
        print(
            f"{gid:<12} {_fmt_pct(ir['total_return_pct']):>8} {_fmt_pct(or_['total_return_pct']):>8} "
            f"{_fmt_pct(f['total_return_pct']):>8} {_fmt_num(f['nav'], 4):>7} {_fmt_pct(f['daily_mtm_mdd_pct'], False):>8} "
            f"{_fmt_pct(f['win_rate_pct'], False):>7} {_fmt_num(f['payoff_ratio'], 2):>6} {_fmt_num(f['profit_factor'], 2):>5} "
            f"{str(f['executed_trades'])+'('+str(ir['executed_trades'])+'/'+str(or_['executed_trades'])+')':>10} "
            f"{_fmt_pct(or_.get('excess_vs_csi300_pct')):>9} {_fmt_pct(f.get('excess_vs_csi300_pct')):>8} {_fmt_pct(f['exposure_pct'], False):>6}"
        )

    print(f"\n受保护文件完整性校验通过 (SHA256 100% 未变): {list(hashes_before.keys())}")
    print(f"V2 报告已落盘: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
