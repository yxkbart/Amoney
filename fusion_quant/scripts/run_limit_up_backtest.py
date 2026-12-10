"""独立反量化打板策略 2 万元单槽位全主板 Walk-Forward 跑批与验证脚本。

硬红线约束：
- 100% 纯离线运行，零外网请求；
- 严禁修改线上默认策略逻辑及 data_store/app.db、portfolio.md、trade_log.md（自动 SHA256 校验）；
- 产物独立输出至 data_store/walk_forward_reports/limit_up_backtest_*.{json,md}。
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

from src.backtest.benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from src.backtest.limit_up_backtest import run_limit_up_ablation_suite
from src.backtest.strategy_v2 import MarketGateV2Config, _build_symbol_bar_index, run_single_v2_window_backtest
from src.config import get_settings
from src.data.storage import ParquetDuckDBStore


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_pct(val: float | None, signed: bool = True, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):+.{digits}f}%" if signed else f"{float(val):.{digits}f}%"


def _fmt_num(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def _compute_v2_trend_reference(cfg: Any, v2_snap_path: Path, account_capital: float) -> Dict[str, Any] | None:
    """只读复用已有 v2_daily_snapshots.json，在相同实盘本金下计算 V2_TREND 生产主力参照线。"""
    if not v2_snap_path.exists():
        return None
    try:
        v2_data = json.loads(v2_snap_path.read_text(encoding="utf-8"))
        snaps = v2_data.get("v2_trend_snapshots") or {}
        windows = v2_data.get("windows") or {}
        eval_dates = windows.get("eval_dates") or []
        is_dates = windows.get("is_dates") or []
        oos_dates = windows.get("oos_dates") or []
        if not snaps or not eval_dates:
            return None
        pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
        bstore = BenchmarkStore(cfg.benchmarks_dir)
        all_bars = pstore.query_daily_bars(include_turnover_rate=False)
        bar_index = _build_symbol_bar_index(all_bars)
        bench_bars = bstore.load_bars(DEFAULT_BENCHMARK_SYMBOL)
        risk_cfg = cfg.small_cap_risk.model_copy(update={"account_capital": float(account_capital)})
        g_cfg = MarketGateV2Config(mode="red_only")
        return {
            "eval_range": [eval_dates[0], eval_dates[-1]],
            "eval_days": len(eval_dates),
            "full": run_single_v2_window_backtest(
                snaps, v2_data["regime_by_date"], v2_data["ew_by_date"], eval_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_cfg,
            ),
            "is_independent": run_single_v2_window_backtest(
                snaps, v2_data["regime_by_date"], v2_data["ew_by_date"], is_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_cfg,
            ),
            "oos_independent": run_single_v2_window_backtest(
                snaps, v2_data["regime_by_date"], v2_data["ew_by_date"], oos_dates, bar_index, bench_bars, risk_cfg,
                exit_mode="fixed_t3", gate_cfg=g_cfg,
            ),
        }
    except Exception:
        return None


def render_limit_up_markdown_report(
    res: Dict[str, Any],
    v2_ref: Dict[str, Any] | None = None,
) -> str:
    """将全周期打板回测、去路径依赖赔率、单槽位复利、Monte Carlo 与参数高原渲染为中文报告。"""
    meta = res["meta"]
    ab = res["ablation_results"]
    plateau = res["m1_parameter_plateau"]

    lines: List[str] = []
    lines.append("# 沪深主板打板策略 2 万元单票满仓 Walk-Forward 回测报告")
    lines.append("")
    lines.append("## 一、实验边界、账户约束与防作弊口径")
    lines.append("")
    lines.append(
        f"- **全样本零缺口窗**：`{meta['eval_range'][0]} ~ {meta['eval_range'][1]}`"
        f"（共 **{meta['eval_dates_count']}** 个完整交易日，累计主板收盘涨停样本 **{meta['total_limit_up_samples']}** 笔；"
        f"IS 前半段 `{meta['is_range'][0]} ~ {meta['is_range'][1]}`，锁死 OOS 后半段 `{meta['oos_range'][0]} ~ {meta['oos_range'][1]}`）。"
    )
    lines.append(
        f"- **实盘账户约束对齐**：初始本金 **`{meta['account_capital']:,.2f} 元`**（对齐 `portfolio.md`），"
        f"`MAX_HOLDINGS = 1` 单票满仓单吊、100 股整数倍、双边万 2.5 佣金（单边最低 5 元）+ 卖出万 5 印花税 + 十万分之一过户费 + "
        f"单边执行滑点 `{meta['slippage_pct']*100:.2f}%`（涨跌停钳位）。"
    )
    lines.append(
        "- **核心撮合防作弊机制**：① `E1` 扫板确认需次日落入竞价冷静区间且盘中触及涨停板才成交；"
        "② 默认保守剔除 `T+1` 一字涨停与开盘即涨停封板（`open >= +9.5%` 视作散户排队买不进）；"
        "③ `X1` 退出严格执行当日炸板 `T+2` 开盘止损、封死连板继续持有、首次断板收盘兑现、遇一字跌停顺延开板及窗口末真实盯市。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 二、单槽位 (`MAX_HOLDINGS=1`) 复利实证消融总表（IS / OOS 独立重设本金 + 全周期动态复利）")
    lines.append("")
    lines.append(
        "| 组别 | 策略定义 | IS 收益 | OOS 收益 | 全样本收益 | 净值 | MTM 回撤 | 年 Calmar | 胜率 | 盈亏比 (PF) | 笔数 (I/O) | 封死率 | 利用率 | OOS 超300 | MC 正率 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for sp_id, item in ab.items():
        f = item["full"]
        ir = item["is_independent"]
        or_ = item["oos_independent"]
        mc = item["monte_carlo"]
        lines.append(
            f"| **{sp_id}** | {item['label']} | {_fmt_pct(ir['total_return_pct'])} | {_fmt_pct(or_['total_return_pct'])} | "
            f"{_fmt_pct(f['total_return_pct'])} | {_fmt_num(f['nav'], 4)} | {_fmt_pct(f['daily_mtm_mdd_pct'], False)} | "
            f"{_fmt_num(f['calmar_ann_mtm'], 2)} | {_fmt_pct(f['win_rate_pct'], False)} | "
            f"{_fmt_num(f['payoff_ratio'], 2)} ({_fmt_num(f['profit_factor'], 2)}) | "
            f"{f['executed_trades']} ({ir['executed_trades']}/{or_['executed_trades']}) | "
            f"{_fmt_pct(f['seal_rate_pct'], False)} | {_fmt_pct(f['avg_capital_utilization_pct'], False)} | "
            f"{_fmt_pct(or_.get('excess_vs_csi300_pct'))} | {_fmt_pct(mc['positive_prob_pct'], False)} |"
        )

    if v2_ref is not None:
        vf = v2_ref["full"]
        vir = v2_ref["is_independent"]
        vor = v2_ref["oos_independent"]
        lines.append(
            f"| **V2_TREND (生产主力)** | 趋势低换手+固定T+3(-5%)+红灯空仓 ({v2_ref['eval_range'][0]}~{v2_ref['eval_range'][1]}, {v2_ref['eval_days']}日同本金) | "
            f"{_fmt_pct(vir['total_return_pct'])} | {_fmt_pct(vor['total_return_pct'])} | "
            f"{_fmt_pct(vf['total_return_pct'])} | {_fmt_num(vf['nav'], 4)} | {_fmt_pct(vf['daily_mtm_mdd_pct'], False)} | "
            f"{_fmt_num(vf['calmar_ann_mtm'], 2)} | {_fmt_pct(vf['win_rate_pct'], False)} | "
            f"{_fmt_num(vf['payoff_ratio'], 2)} ({_fmt_num(vf['profit_factor'], 2)}) | "
            f"{vf['executed_trades']} ({vir['executed_trades']}/{vor['executed_trades']}) | "
            f"— | — | {_fmt_pct(vor.get('excess_vs_csi300_pct'))} | — |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、剥离单槽位路径依赖：全信号横截面真实赔率透视")
    lines.append("")
    lines.append(
        "| 组别 | 候选信号数 | 实际触发成交 | 成交封死率 | 炸板大面率 | 横截面胜率 | 笔均扣费净收益 | 中位净收益 | 盈亏比 | PF | 均持仓天数 | 均单笔税费 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp_id, item in ab.items():
        cs = item.get("cross_section_full") or {}
        if not cs:
            continue
        lines.append(
            f"| **{sp_id}** | {cs.get('total_signals', 0)} | {cs.get('evaluated_trades', 0)} | "
            f"{_fmt_pct(cs.get('seal_rate_pct'), False)} | {_fmt_pct(cs.get('zhaban_rate_pct'), False)} | "
            f"{_fmt_pct(cs.get('win_rate_pct'), False)} | {_fmt_pct(cs.get('avg_return_pct'), True, 3)} | "
            f"{_fmt_pct(cs.get('median_return_pct'), True, 3)} | {_fmt_num(cs.get('payoff_ratio'), 2)} | "
            f"{_fmt_num(cs.get('profit_factor'), 2)} | {_fmt_num(cs.get('avg_hold_days'), 2)} | "
            f"{_fmt_num(cs.get('avg_fees'), 2)} 元 |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 四、M1 温和换手主战模型 12 点参数邻域高原（振幅区间 × 次日竞价窗口）")
    lines.append("")
    if plateau:
        both_pos = sum(1 for p in plateau if p["is_ret_pct"] > 0 and p["oos_ret_pct"] > 0)
        full_pos = sum(1 for p in plateau if p["full_ret_pct"] > 0)
        lines.append(
            f"- 全样本正收益：**{full_pos}/{len(plateau)}** ｜ IS 与 OOS 双正：**{both_pos}/{len(plateau)}** ｜ "
            f"全样本收益区间 **{_fmt_pct(min(p['full_ret_pct'] for p in plateau))} ~ {_fmt_pct(max(p['full_ret_pct'] for p in plateau))}** ｜ "
            f"MTM 回撤区间 **{_fmt_pct(min(p['full_mdd_pct'] for p in plateau), False)} ~ {_fmt_pct(max(p['full_mdd_pct'] for p in plateau), False)}**"
        )
        lines.append("")
        lines.append("| 振幅甜点 (%) | 竞价区间 (%) | IS 收益 | OOS 收益 | 全样本收益 | MTM 回撤 | 胜率 | PF | 笔数(IS/OOS) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in plateau:
            lines.append(
                f"| [{p['amp_range'][0]:.1f}%, {p['amp_range'][1]:.1f}%) | [{p['open_gap_range'][0]:+.1f}%, {p['open_gap_range'][1]:+.1f}%] | "
                f"{_fmt_pct(p['is_ret_pct'])} | {_fmt_pct(p['oos_ret_pct'])} | {_fmt_pct(p['full_ret_pct'])} | "
                f"{_fmt_pct(p['full_mdd_pct'], False)} | {_fmt_pct(p['win_rate_pct'], False)} | "
                f"{_fmt_num(p['profit_factor'], 2)} | {p['trades_full']} ({p['trades_is']}/{p['trades_oos']}) |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="独立打板策略 2 万元单槽位全主板 Walk-Forward 验正")
    parser.add_argument("--force-recompute", action="store_true", help="忽略本地打板历史快照缓存强制重算")
    parser.add_argument("--capital", type=float, default=19938.20, help="回测起始本金（默认对齐实盘 19938.20 元）")
    args = parser.parse_args()

    cfg = get_settings()
    report_dir = cfg.data_store_dir / "walk_forward_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    protected_files = [
        cfg.sqlite_path,
        PROJECT_ROOT.parent / "portfolio.md",
        PROJECT_ROOT.parent / "trade_log.md",
        report_dir / "v2_daily_snapshots.json",
    ]
    hashes_before = {str(p): _sha256_file(p) for p in protected_files}

    lu_cache = report_dir / "limit_up_daily_snapshots.json"
    t0 = time.perf_counter()
    print(f"[1/3] 开始执行全主板打板 Walk-Forward 扫描与 14 组消融（起始本金 {args.capital:,.2f} 元）...")
    res = run_limit_up_ablation_suite(
        settings=cfg,
        cache_path=lu_cache,
        warmup_days=60,
        account_capital=float(args.capital),
        force_recompute=bool(args.force_recompute),
    )

    print("[2/3] 计算 V2_TREND 生产主力同本金参照基准...")
    v2_ref = _compute_v2_trend_reference(
        cfg=cfg,
        v2_snap_path=report_dir / "v2_daily_snapshots.json",
        account_capital=float(args.capital),
    )

    print("[3/3] 校验受保护文件并落盘打板回测报告...")
    hashes_after = {str(p): _sha256_file(p) for p in protected_files}
    if hashes_before != hashes_after:
        raise RuntimeError(f"严重红线违背：受保护文件发生变化！before={hashes_before}, after={hashes_after}")

    out_json = report_dir / "limit_up_backtest_results.json"
    out_md = report_dir / "limit_up_backtest_report.md"
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_limit_up_markdown_report(res, v2_ref=v2_ref)
    out_md.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 124)
    print(f"打板全周期 Walk-Forward 回测完成（总耗时 {time.perf_counter() - t0:.2f}s）")
    print("=" * 124)
    print(f"{'组别':<18} {'IS收益':>8} {'OOS收益':>8} {'全样本':>8} {'净值':>7} {'MTM回撤':>8} {'胜率':>7} {'PF':>6} {'笔(I/O)':>11} {'MC正率':>7}")
    print("-" * 116)
    for sp_id, it in res["ablation_results"].items():
        f, ir, or_, mc = it["full"], it["is_independent"], it["oos_independent"], it["monte_carlo"]
        print(
            f"{sp_id:<18} {_fmt_pct(ir['total_return_pct']):>8} {_fmt_pct(or_['total_return_pct']):>8} "
            f"{_fmt_pct(f['total_return_pct']):>8} {_fmt_num(f['nav'], 4):>7} {_fmt_pct(f['daily_mtm_mdd_pct'], False):>8} "
            f"{_fmt_pct(f['win_rate_pct'], False):>7} {_fmt_num(f['profit_factor'], 2):>6} "
            f"{str(f['executed_trades'])+'('+str(ir['executed_trades'])+'/'+str(or_['executed_trades'])+')':>11} "
            f"{_fmt_pct(mc['positive_prob_pct'], False):>7}"
        )
    if v2_ref is not None:
        vf, vir, vor = v2_ref["full"], v2_ref["is_independent"], v2_ref["oos_independent"]
        print("-" * 116)
        print(
            f"{'V2_TREND(参照)':<18} {_fmt_pct(vir['total_return_pct']):>8} {_fmt_pct(vor['total_return_pct']):>8} "
            f"{_fmt_pct(vf['total_return_pct']):>8} {_fmt_num(vf['nav'], 4):>7} {_fmt_pct(vf['daily_mtm_mdd_pct'], False):>8} "
            f"{_fmt_pct(vf['win_rate_pct'], False):>7} {_fmt_num(vf['profit_factor'], 2):>6} "
            f"{str(vf['executed_trades'])+'('+str(vir['executed_trades'])+'/'+str(vor['executed_trades'])+')':>11} {'—':>7}"
        )
    print(f"\n受保护文件 SHA256 校验通过，报告已写入: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
