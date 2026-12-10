"""2 万元双轨实战组合（V2 两段式 + BURST 爆发副攻）离线回测与防过拟合审计脚本。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.dual_track_portfolio import (  # noqa: E402
    DEFAULT_INITIAL_CAPITAL,
    run_dual_track_ablation_suite,
)
from src.config import AppSettings  # noqa: E402


def _read_portfolio_capital_fallback() -> float:
    """只读读取上级 portfolio.md 中的可用总资产基准，解析失败时退回默认实盘基线。"""
    md_path = PROJECT_ROOT.parent / "portfolio.md"
    if not md_path.exists():
        return DEFAULT_INITIAL_CAPITAL
    try:
        text = md_path.read_text(encoding="utf-8")
        m = re.search(r"总资产\s*\|\s*([0-9,]+\.\d+)", text)
        if m:
            return float(m.group(1).replace(",", ""))
    except Exception:
        pass
    return DEFAULT_INITIAL_CAPITAL


def main() -> None:
    """命令行入口：运行全样本 10 组对照、参数高原与去极值/滑点压力测试并输出报告。"""
    parser = argparse.ArgumentParser(description="运行 2 万元双轨实战组合全样本回测与防过拟合审计")
    parser.add_argument(
        "--capital",
        type=float,
        default=None,
        help="初始实盘本金（元）；默认自动只读读取 portfolio.md 总资产（如 19938.20）",
    )
    parser.add_argument(
        "--force-snapshots",
        action="store_true",
        help="是否强制重算 188 日 V2 与 BURST 特征快照缓存（默认直接复用已有零前视缓存）",
    )
    parser.add_argument(
        "--skip-plateau",
        action="store_true",
        help="跳过 9 点+18 点参数邻域高原扫描以加快单次快速校验",
    )
    args = parser.parse_args()

    capital = float(args.capital) if args.capital is not None else _read_portfolio_capital_fallback()
    cfg = AppSettings()
    payload = run_dual_track_ablation_suite(
        settings=cfg,
        initial_capital=capital,
        force_snapshots=bool(args.force_snapshots),
        skip_plateau=bool(args.skip_plateau),
    )

    meta = payload["meta"]
    print(
        f"[OK] 双轨实战回测完成 | 本金={meta['initial_capital']:.2f}元 | "
        f"区间={meta['eval_range'][0]}~{meta['eval_range'][1]}({meta['eval_days']}日) | 耗时={meta['elapsed_sec']}s"
    )
    print("-" * 118)
    print(
        f"{'spec_id':<30} | {'FULL收益':>9} | {'日MTM回撤':>9} | {'IS收益(笔)':>12} | "
        f"{'OOS收益(笔/胜率)':>18} | {'ExTop2(FULL/OOS)':>18} | {'2x滑点FULL':>10}"
    )
    print("-" * 118)
    for r in payload["comparison_rows"]:
        s2 = f"{r['slip_2x_full_pct']:+.2f}%" if r["slip_2x_full_pct"] is not None else "-"
        ex2 = f"{r['ex_top2_full_pct']:+.1f}% / {r['ex_top2_oos_pct']:+.1f}%"
        oos_s = f"{r['oos_return_pct']:+.2f}%({r['oos_trades']}/{r['oos_win_rate_pct']:.0f}%)"
        is_s = f"{r['is_return_pct']:+.2f}%({r['is_trades']})"
        print(
            f"{r['spec_id']:<30} | {r['full_return_pct']:>+8.2f}% | {r['full_mdd_pct']:>8.2f}% | "
            f"{is_s:>12} | {oos_s:>18} | {ex2:>18} | {s2:>10}"
        )

    plateaus = payload.get("plateaus") or {}
    if plateaus:
        v2p = plateaus["v2_plateau"]
        bp = plateaus["burst_plateau"]
        print("-" * 118)
        print(
            f"[V2 9点高原] 双窗全正={v2p['both_positive_count']}/{v2p['grid_size']}({v2p['both_positive_ratio_pct']}%) | "
            f"FULL中位={v2p['full_return_median_pct']:+.2f}% | OOS中位={v2p['oos_return_median_pct']:+.2f}%"
        )
        print(
            f"[BURST 18点高原] OOS正收益={bp['oos_positive_count']}/{bp['grid_size']}({bp['oos_positive_ratio_pct']}%) | "
            f"OOS中位={bp['oos_return_median_pct']:+.2f}% | 否决警戒={bp['veto_triggered']}"
        )
        print(f"审计结论: {bp['audit_verdict']}")


if __name__ == "__main__":
    main()
