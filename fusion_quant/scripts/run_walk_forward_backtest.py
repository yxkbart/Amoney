"""长周期零未来函数 Walk-Forward 纯离线量化回测与 6 组消融实验执行脚本。

硬红线约束：
- 纯离线运行，零外网请求；
- 严禁修改 data_store/app.db 及工作区根目录 portfolio.md / trade_log.md（脚本自动做前后 SHA256 校验）；
- 产物独立输出至 data_store/walk_forward_reports/ 目录。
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

from src.backtest.walk_forward import (
    DIAGNOSTIC_EXPERIMENT_SPECS,
    G3_MAX_BIAS_MA5_PCT,
    G4_LOOKBACK_DAYS,
    G4_MIN_APPEAR_COUNT,
    G5_OPEN_GAP_RANGE_PCT,
    MAIN_EXPERIMENT_SPECS,
    run_all_ablation_experiments,
    run_walk_forward_screening,
)
from src.config import get_settings


def _sha256_file(path: Path) -> str | None:
    """计算文件 SHA256 摘要，文件不存在返回 None。"""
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


def _fmt_int(val: Any) -> str:
    if val is None:
        return "N/A"
    return str(int(val))


def print_summary_tables(report: Dict[str, Any]) -> None:
    """向控制台输出高信息密度的 6 组消融对照表、纯净 MA20 独立表、月度收益表与诊断剖析表。"""
    meta = report["meta"]
    bmk = report["benchmarks"]
    reg = report["regime_stats"]
    results = report["results"]

    print("\n" + "=" * 124)
    print("长周期零未来函数 Walk-Forward 纯离线量化回测汇总（严格真 MA20 零伪均线污染 + 动态复利权益口径）")
    print("=" * 124)
    print(
        f"完整交易日: {meta['complete_dates_count']} 日 | 预热: {meta['warmup_range'][0]}~{meta['warmup_range'][1]} ({meta['warmup_days']}日) | "
        f"回测全样本: {meta['eval_range'][0]}~{meta['eval_range'][1]} ({meta['eval_dates_count']}日)"
    )
    print(
        f"IS 前半段: {meta['is_range'][0]}~{meta['is_range'][1]} ({meta['is_dates_count']}日) | "
        f"OOS 后半段: {meta['oos_range'][0]}~{meta['oos_range'][1]} ({meta['oos_dates_count']}日) | "
        f"满20日真MA20起算: {meta.get('strict_ma20_start_date')}"
    )
    print(
        f"股票池构成: Parquet共 {meta.get('total_parquet_symbols')} 只"
        f"（沪深主板 {meta.get('mainboard_symbols_count')} 只 + 剔除非主板 {meta.get('excluded_non_mainboard_count')} 只）"
    )
    print(
        f"严格真MA20大盘分布: 全样本={reg['full']} | IS={reg['is']} | OOS={reg['oos']} | 纯净MA20窗={reg.get('pure_ma20')}"
    )
    sub_aligned = bmk.get("csi300_aligned_subwindow") or {}
    sub_pure = bmk.get("csi300_ma20_pure_subwindow") or {}
    print(
        f"同期基准收益: 纯主板等权 全样本={_fmt_pct(bmk['ew_mainboard_full_pct'])}, IS={_fmt_pct(bmk['ew_mainboard_is_pct'])}, "
        f"OOS={_fmt_pct(bmk['ew_mainboard_oos_pct'])}, 纯净MA20={_fmt_pct(bmk.get('ew_mainboard_pure_ma20_pct'))} | "
        f"沪深300 OOS={_fmt_pct(bmk['csi300_oos'].get('return_pct'))}, "
        f"对齐覆盖窗({sub_aligned.get('first_date')}~)={_fmt_pct(sub_aligned.get('return_pct'))}, "
        f"纯净MA20窗({sub_pure.get('first_date')}~)={_fmt_pct(sub_pure.get('return_pct'))}"
    )

    print("\n--- 1. 核心 6 组消融对照总表（IS/OOS 独立 2 万元重设本金 + 全样本连续复利） ---")
    hdr = (
        f"{'组别':<14} {'IS收益':>8} {'OOS收益':>8} {'全样本':>8} {'期末净值':>8} "
        f"{'MTM回撤':>8} {'平仓回撤':>8} {'年Calmar':>8} {'胜率':>7} {'盈亏比':>6} "
        f"{'PF':>5} {'笔(I/O)':>10} {'OOS超300':>9} {'对齐超300':>9} {'全超主板':>9} {'仓位%':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    main_ids = [s["group_id"] for s in MAIN_EXPERIMENT_SPECS if s["group_id"] in results]
    diag_ids = [s["group_id"] for s in DIAGNOSTIC_EXPERIMENT_SPECS if s["group_id"] in results]
    diag_set = set(diag_ids)
    printed_diag_hdr = False
    for gid in main_ids + diag_ids:
        if gid in diag_set and not printed_diag_hdr:
            print("-" * len(hdr))
            print("【附加敏感性与边界诊断对照（非主表 G0~G5）】")
            printed_diag_hdr = True
        r = results[gid]
        f = r["full"]
        ir = r["is_independent"]
        or_ = r["oos_independent"]
        sub_al = f["subwindow_excess"].get("csi300_aligned_window", {})
        trades_str = f"{f['executed_trades']}({ir['executed_trades']}/{or_['executed_trades']})"
        print(
            f"{gid:<14} {_fmt_pct(ir['total_return_pct']):>8} {_fmt_pct(or_['total_return_pct']):>8} "
            f"{_fmt_pct(f['total_return_pct']):>8} {_fmt_num(f['nav'], 4):>8} "
            f"{_fmt_pct(f['daily_mtm_mdd_pct'], False):>8} {_fmt_pct(f['closed_mdd_pct'], False):>8} "
            f"{_fmt_num(f['calmar_ann_mtm'], 2):>8} {_fmt_pct(f['win_rate_pct'], False):>7} "
            f"{_fmt_num(f['payoff_ratio'], 2):>6} {_fmt_num(f['profit_factor'], 2):>5} "
            f"{trades_str:>10} {_fmt_pct(or_['excess_vs_csi300_pct']):>9} "
            f"{_fmt_pct(sub_al.get('excess_vs_csi300_pct')):>9} {_fmt_pct(f['excess_vs_ew_mainboard_pct']):>9} "
            f"{_fmt_pct(f['exposure_pct'], False):>6}"
        )

    print("\n--- 2. 满20日真MA20纯净样本外窗独立 2 万元重设本金对照（无宽基/沪深300/G4冷启动缺口） ---")
    for gid in main_ids + diag_ids:
        r = results.get(gid)
        if not r or not r.get("pure_ma20_independent"):
            continue
        p = r["pure_ma20_independent"]
        print(
            f"  {gid:<14}: 收益={_fmt_pct(p['total_return_pct']):>8}, 净值={_fmt_num(p['nav'], 4)}, "
            f"MTM回撤={_fmt_pct(p['daily_mtm_mdd_pct'], False):>6}, 胜率={_fmt_pct(p['win_rate_pct'], False):>7}, "
            f"盈亏比={_fmt_num(p['payoff_ratio']):>5}, 笔数={p['executed_trades']:2d}, "
            f"超沪深300={_fmt_pct(p['excess_vs_csi300_pct']):>8}, 仓位={_fmt_pct(p['exposure_pct'], False):>6}"
        )

    print("\n--- 3. 月度收益拆解（日度盯市净值口径，%） ---")
    ref_gid = main_ids[0] if main_ids else (diag_ids[0] if diag_ids else None)
    months = sorted((results[ref_gid]["full"].get("monthly_returns") or {}).keys()) if ref_gid else []
    m_hdr = f"{'月份':<8} {'纯主板等权':>10} {'沪深300':>8} " + " ".join(f"{gid:>8}" for gid in main_ids)
    print(m_hdr)
    print("-" * len(m_hdr))
    for ym in months:
        ew_m = bmk["ew_monthly"].get(ym)
        c300_m = bmk["csi300_monthly"].get(ym)
        vals = " ".join(f"{_fmt_pct(results[gid]['full']['monthly_returns'].get(ym)):>8}" for gid in main_ids)
        print(f"{ym:<8} {_fmt_pct(ew_m):>10} {_fmt_pct(c300_m):>8} {vals}")

    print("\n--- 4. 各组 IS / OOS 分项胜率、盈亏比、回撤、费用与退出归因 ---")
    for gid in main_ids:
        ir = results[gid]["is_independent"]
        or_ = results[gid]["oos_independent"]
        f = results[gid]["full"]
        print(
            f"  {gid} | IS: ret={_fmt_pct(ir['total_return_pct'])}, mdd={_fmt_pct(ir['daily_mtm_mdd_pct'], False)}, "
            f"win={_fmt_pct(ir['win_rate_pct'], False)}, pl={_fmt_num(ir['payoff_ratio'])}, n={ir['executed_trades']} | "
            f"OOS: ret={_fmt_pct(or_['total_return_pct'])}, mdd={_fmt_pct(or_['daily_mtm_mdd_pct'], False)}, "
            f"win={_fmt_pct(or_['win_rate_pct'], False)}, pl={_fmt_num(or_['payoff_ratio'])}, n={or_['executed_trades']} | "
            f"fees={f['total_fees']:.1f}元, skips={f['skip_breakdown']}"
        )


def _format_benchmark_coverage_text(
    bench_cov: Dict[str, Any],
    min_bars: int,
) -> str:
    """将 meta.benchmark_coverage 动态格式化为宽基覆盖起始日与满 N 日起算说明。"""
    if not bench_cov:
        return "本地暂无宽基指数覆盖数据"

    parts: List[str] = []
    csi = bench_cov.get("000300.SH")
    if isinstance(csi, dict) and csi.get("min_date"):
        ready = csi.get("ma20_ready_date")
        ready_txt = f"（`{ready}` 满 {min_bars} 日）" if ready else f"（未满 {min_bars} 日）"
        parts.append(f"本地 `000300.SH` 始于 `{csi['min_date']}`{ready_txt}")

    others = [(sym, info) for sym, info in bench_cov.items() if sym != "000300.SH" and isinstance(info, dict)]
    if others:
        valid_others = [(sym, info) for sym, info in others if info.get("min_date")]
        missing_others = [sym for sym, info in others if not info.get("min_date")]
        if valid_others:
            sig_set = {(info.get("min_date"), info.get("ma20_ready_date")) for _, info in valid_others}
            if len(sig_set) == 1 and not missing_others:
                md, rd = next(iter(sig_set))
                ready_txt = f"（`{rd}` 满 {min_bars} 日）" if rd else f"（未满 {min_bars} 日）"
                parts.append(f"其余 {len(valid_others)} 大宽基始于 `{md}`{ready_txt}")
            else:
                grouped: Dict[tuple[Any, Any], List[str]] = {}
                for sym, info in valid_others:
                    key = (info.get("min_date"), info.get("ma20_ready_date"))
                    grouped.setdefault(key, []).append(f"`{sym}`")
                for (md, rd), syms in grouped.items():
                    ready_txt = f"（`{rd}` 满 {min_bars} 日）" if rd else f"（未满 {min_bars} 日）"
                    parts.append(f"{'、'.join(syms)} 始于 `{md}`{ready_txt}")
        if missing_others:
            parts.append(f"{'、'.join(f'`{s}`' for s in missing_others)} 暂无本地数据")

    return "，".join(parts) if parts else "本地暂无有效宽基覆盖数据"


def _fmt_signed_pct_val(val: float | None) -> str:
    """将百分比数值格式化为带正负号字符串（如 +9.47%、-2.35%），缺失返回 N/A，避免 +None% 或 +-2.35%。"""
    if val is None:
        return "N/A"
    return f"{float(val):+.2f}%"


def _build_gap_advice_clause(
    bench_cov: Dict[str, Any],
    warmup_start_dt: str,
    eval_start_dt: str,
    eval_end_dt: str,
    full_ready_start: str | None,
) -> str:
    """动态识别本地宽基历史覆盖缺口并生成精准补齐区间提示（兼顾缺失宽基与沪深 300 缺段）。"""
    if not bench_cov:
        return f"；同时补齐 `{warmup_start_dt[:7]} ~ {eval_end_dt[:7]}` 宽基历史 Parquet 消除回测数据缺口"
    missing_or_unready = [
        sym
        for sym, v in bench_cov.items()
        if not isinstance(v, dict) or not v.get("min_date") or not v.get("ma20_ready_date")
    ]
    if missing_or_unready:
        return f"；同时补齐 `{warmup_start_dt[:7]} ~ {eval_end_dt[:7]}` 缺失宽基历史 Parquet 消除回测数据缺口"
    if full_ready_start and str(full_ready_start) > eval_start_dt:
        all_min_dts = [
            str(v["min_date"])
            for v in bench_cov.values()
            if isinstance(v, dict) and v.get("min_date")
        ]
        gap_end_dt = max(all_min_dts) if all_min_dts else str(full_ready_start)
        if gap_end_dt < warmup_start_dt:
            gap_end_dt = str(full_ready_start)
        return f"；同时补齐 `{warmup_start_dt[:7]} ~ {gap_end_dt[:7]}` 宽基历史 Parquet 消除回测数据缺口"
    return ""


def render_markdown_report(report: Dict[str, Any]) -> str:
    """基于 ablation_results.json 程序化渲染完整 Markdown 分析报告，杜绝手工抄录与硬编码日期偏差。"""
    meta = report["meta"]
    bmk = report["benchmarks"]
    reg = report["regime_stats"]
    results = report["results"]
    risk_cfg = report.get("risk_config") or {}
    cs = report.get("cross_section_diagnostics") or {}
    main_ids = [s["group_id"] for s in MAIN_EXPERIMENT_SPECS if s["group_id"] in results]
    diag_ids = [s["group_id"] for s in DIAGNOSTIC_EXPERIMENT_SPECS if s["group_id"] in results]

    strict_ma20_min_bars = int(meta.get("strict_ma20_min_bars") or 20)
    eval_days = int(meta.get("eval_dates_count") or 0)
    init_cap = float(risk_cfg.get("account_capital") or 20000.0)
    cap_yuan = f"{init_cap:,.0f} 元"
    cap_short = f"{init_cap / 10000.0:g} 万元" if init_cap >= 10000.0 else cap_yuan
    cap_brief = f"{init_cap / 10000.0:g} 万" if init_cap >= 10000.0 else cap_yuan
    max_holdings = int(risk_cfg.get("max_holdings") or 1)
    slip_pct = float(risk_cfg.get("slippage_pct") or 0.0015) * 100.0
    comm_wan = float(risk_cfg.get("commission_rate") or 0.00025) * 10000.0
    min_comm = float(risk_cfg.get("min_commission") or 5.0)
    stamp_wan = float(risk_cfg.get("stamp_duty_rate") or 0.0005) * 10000.0
    hard_stop_pct = float(risk_cfg.get("hard_stop_loss_pct") or -0.05) * 100.0
    be_trigger_pct = float(risk_cfg.get("trailing_breakeven_pct") or 0.06) * 100.0
    gap_lo, gap_hi = G5_OPEN_GAP_RANGE_PCT

    mainboard_cnt = meta.get("mainboard_symbols_count")
    mainboard_cnt_fmt = f"{int(mainboard_cnt):,}" if mainboard_cnt is not None else "N/A"
    excluded_non_mb = int(meta.get("excluded_non_mainboard_count") or 0)

    bench_cov = meta.get("benchmark_coverage") or {}
    total_bench_cnt = len(bench_cov) if bench_cov else 5
    ready_bench_cnt = sum(1 for v in bench_cov.values() if isinstance(v, dict) and v.get("ma20_ready_date"))

    sub_al_bmk = bmk.get("csi300_aligned_subwindow") or {}
    sub_pure_bmk = bmk.get("csi300_ma20_pure_subwindow") or {}
    ref_main_gid = "G0" if "G0" in results else (main_ids[0] if main_ids else None)
    ref_pure = (results.get(ref_main_gid) or {}).get("pure_ma20_independent") if ref_main_gid else None
    pure_range = (
        ref_pure["window_range"]
        if isinstance(ref_pure, dict) and ref_pure.get("window_range")
        else [meta.get("strict_ma20_start_date"), meta["eval_range"][1]]
    )
    pure_days = int(ref_pure["window_days"]) if isinstance(ref_pure, dict) and ref_pure.get("window_days") is not None else 0
    has_pure_window = pure_days > 0 and bool(pure_range[0]) and bool(pure_range[1])

    # 精确计算在纯净窗起点当日已满 N 日真 MA20 的宽基只数，杜绝与区间末尾才满 N 日的宽基混淆
    if has_pure_window and bench_cov:
        ready_at_pure_start = sum(
            1
            for v in bench_cov.values()
            if isinstance(v, dict) and v.get("ma20_ready_date") and str(v["ma20_ready_date"]) <= str(pure_range[0])
        )
    else:
        ready_at_pure_start = 0

    all_bench_ready_at_pure = bool(bench_cov) and ready_at_pure_start == total_bench_cnt
    csi300_full_in_pure = bool(
        sub_pure_bmk.get("covered")
        or (
            has_pure_window
            and sub_pure_bmk.get("first_date")
            and str(sub_pure_bmk.get("first_date")) <= str(pure_range[0])
            and sub_pure_bmk.get("last_date")
            and str(sub_pure_bmk.get("last_date")) >= str(pure_range[1])
        )
    )
    g4_no_cold_start = has_pure_window and (eval_days - pure_days) >= (G4_LOOKBACK_DAYS - 1)
    is_zero_gap_pure = has_pure_window and all_bench_ready_at_pure and csi300_full_in_pure

    def _pure_of(gid: str) -> Dict[str, Any]:
        return (results.get(gid) or {}).get("pure_ma20_independent") or {}

    # 非主板股剔除说明
    if excluded_non_mb > 0:
        non_mb_desc = f"选股与等权基准均自动剔除混存的 {excluded_non_mb} 只非主板股"
    else:
        non_mb_desc = "全部为沪深主板标的（无非主板股混存）"

    # 残缺交易日动态说明（自然兼容残缺首日、多日残缺、无残缺日及旧元数据缺省情形）
    incomplete_dates = meta.get("incomplete_dates")
    first_complete_dt = str(meta["warmup_range"][0])
    if isinstance(incomplete_dates, list):
        if len(incomplete_dates) == 0:
            incomplete_desc = "无覆盖率不足的残缺交易日，"
        elif len(incomplete_dates) == 1 and str(incomplete_dates[0].get("date", "")) < first_complete_dt:
            inc0 = incomplete_dates[0]
            incomplete_desc = f"剔除仅 {inc0.get('symbol_count')} 只标的的残缺首日 `{inc0.get('date')}` 后，"
        else:
            inc_items = "、".join(
                f"`{item.get('date')}`（{item.get('symbol_count')} 只）" for item in incomplete_dates
            )
            incomplete_desc = f"剔除 {len(incomplete_dates)} 个覆盖率不足的残缺交易日（{inc_items}）后，"
    else:
        incomplete_desc = "按覆盖率阈值过滤残缺交易日后，"

    lines: List[str] = []
    lines.append(f"# 长周期零未来函数 Walk-Forward 量化回测与 {len(main_ids)} 组消融对照分析报告")
    lines.append("")
    lines.append("## 一、实验设计与数据边界声明（全透明披露）")
    lines.append("")
    lines.append(
        f"- **股票池与样本区间**：基于本地 Parquet 仓（共 {meta.get('total_parquet_symbols')} 只股票，"
        f"其中沪深主板 **{mainboard_cnt}** 只，{non_mb_desc}；{incomplete_desc}"
        f"共 **{meta['complete_dates_count']}** 个完整交易日 `{meta['warmup_range'][0]} ~ {meta['eval_range'][1]}`）："
    )
    lines.append(f"  - **预热期（{meta['warmup_days']} 日）**：`{meta['warmup_range'][0]} ~ {meta['warmup_range'][1]}`")
    lines.append(f"  - **全样本回测期（{eval_days} 日）**：`{meta['eval_range'][0]} ~ {meta['eval_range'][1]}`")
    lines.append(
        f"  - **样本内 IS（前半段 {meta['is_dates_count']} 日）**：`{meta['is_range'][0]} ~ {meta['is_range'][1]}`"
        f"（独立 {cap_short}重设本金，未来 K 线严格截断 `<= IS 末日`，零 OOS 泄漏）"
    )
    lines.append(
        f"  - **样本外 OOS（后半段 {meta['oos_dates_count']} 日）**：`{meta['oos_range'][0]} ~ {meta['oos_range'][1]}`"
        f"（独立 {cap_short}重设本金，无 IS 持仓与盈利污染）"
    )
    if has_pure_window:
        pure_detail_parts: List[str] = []
        if all_bench_ready_at_pure:
            pure_detail_parts.append(f"五大宽基 {ready_at_pure_start}/{total_bench_cnt} 均满 {strict_ma20_min_bars} 根 K 线")
        else:
            pure_detail_parts.append(
                f"起点日 {ready_at_pure_start}/{total_bench_cnt} 只宽基已满 {strict_ma20_min_bars} 根 K 线"
            )
        if csi300_full_in_pure:
            pure_detail_parts.append("沪深 300 100% 覆盖")
        if g4_no_cold_start:
            pure_detail_parts.append(f"G4 近 {G4_LOOKBACK_DAYS} 日窗口无冷启动")
        zero_gap_suffix = "，**零数据缺口**" if is_zero_gap_pure else ""
        lines.append(
            f"  - **满 {strict_ma20_min_bars} 日真 MA20 纯净样本外窗（{pure_days} 日）**：`{pure_range[0]} ~ {pure_range[1]}`"
            f"（{'、'.join(pure_detail_parts)}{zero_gap_suffix}）"
        )
    else:
        lines.append(
            f"  - **满 {strict_ma20_min_bars} 日真 MA20 纯净样本外窗**：当前评估区间无满足条件的宽基真 MA20 覆盖子窗"
        )

    ew_full = bmk.get("ew_mainboard_full_pct")
    if ew_full is not None and float(ew_full) <= -10.0:
        mkt_bg_label = "严苛震荡阴跌熊市"
        mkt_short_label = "熊市"
    elif ew_full is not None and float(ew_full) >= 10.0:
        mkt_bg_label = "偏强上行市"
        mkt_short_label = "上行市"
    else:
        mkt_bg_label = "结构震荡市"
        mkt_short_label = "震荡市"

    aligned_range_txt = (
        f"`{sub_al_bmk.get('first_date')} ~ {sub_al_bmk.get('last_date')}`"
        if sub_al_bmk.get("first_date") and sub_al_bmk.get("last_date")
        else "无覆盖"
    )
    pure_bmk_range_txt = (
        f"`{sub_pure_bmk.get('first_date')} ~ {sub_pure_bmk.get('last_date')}`"
        if sub_pure_bmk.get("first_date") and sub_pure_bmk.get("last_date")
        else "无覆盖"
    )
    lines.append(
        f"- **市场背景（{mkt_bg_label}）**："
        f"纯主板 {mainboard_cnt_fmt} 股等权全样本 **{_fmt_pct(ew_full)}**"
        f"（IS **{_fmt_pct(bmk.get('ew_mainboard_is_pct'))}**，OOS **{_fmt_pct(bmk.get('ew_mainboard_oos_pct'))}**，"
        f"纯净 MA20 窗 **{_fmt_pct(bmk.get('ew_mainboard_pure_ma20_pct'))}**）；"
        f"真实沪深 300（`000300.SH`）OOS **{_fmt_pct((bmk.get('csi300_oos') or {}).get('return_pct'))}**，"
        f"同收盘起点对齐覆盖窗（{aligned_range_txt}）"
        f"**{_fmt_pct(sub_al_bmk.get('return_pct'))}**，"
        f"纯净 MA20 窗（{pure_bmk_range_txt}）"
        f"**{_fmt_pct(sub_pure_bmk.get('return_pct'))}**。"
    )
    lines.append(
        f"- **成本与撮合硬约束**：{cap_yuan}初始本金、`MAX_HOLDINGS={max_holdings}` 单槽位动态权益滚存复利、"
        f"T+1 开盘入场、单边 {slip_pct:.2f}% 滑点（涨跌停价内钳位）、万 {comm_wan:g} 佣金（单边最低 {min_comm:g} 元）、"
        f"卖出万 {stamp_wan:g} 印花税（及现网 `position_sizer` 原生双边十万分之一过户费）、跳过 T+1 一字涨停与停牌、"
        "一字跌停顺延至下一可成交日开盘卖出（若持续封死跌停至区间末尾则按期末跌停价真实盯市结算，绝不吞亏损）、"
        "Top 1 踏空不顺延 Top 2。"
    )

    bench_cov_txt = _format_benchmark_coverage_text(bench_cov, strict_ma20_min_bars)
    strict_start = meta.get("strict_ma20_start_date")
    full_ready_start = meta.get("full_5idx_ma20_start_date")
    pure_reg = reg.get("pure_ma20") or {}
    if strict_start and has_pure_window:
        if full_ready_start and str(full_ready_start) <= str(strict_start) and ready_bench_cnt == total_bench_cnt:
            ready_status_txt = f"{ready_bench_cnt}/{total_bench_cnt} 完整生效"
        elif full_ready_start and ready_bench_cnt == total_bench_cnt:
            ready_status_txt = f"达到有效门槛生效（全部 {total_bench_cnt} 只于 `{full_ready_start}` 全部就绪）"
        else:
            unready_cnt = max(0, total_bench_cnt - ready_bench_cnt)
            ready_status_txt = (
                f"达到有效门槛生效（全周期仅 {ready_bench_cnt}/{total_bench_cnt} 只满 {strict_ma20_min_bars} 日，"
                f"尚有 {unready_cnt} 只未满或缺失）"
            )
        strict_gate_clause = (
            f"故真 MA20 门控自 `{strict_start}` 起 {ready_status_txt}"
            f"（纯净窗 {pure_days} 日中红灯 {pure_reg.get('red', 0)} 日、"
            f"黄灯 {pure_reg.get('yellow', 0)} 日、绿灯 {pure_reg.get('green', 0)} 日）；"
        )
    else:
        strict_gate_clause = f"故当前样本区间尚无满足满 {strict_ma20_min_bars} 根 K 线的宽基真 MA20 完整生效子窗；"

    lines.append(
        f"- **本地宽基数据边界与严格真 MA20 口径说明**：{bench_cov_txt}。"
        f"主表 G2~G5 严格要求宽基至少满 **{strict_ma20_min_bars} 根 K 线**才参与 MA20 判定"
        f"（彻底杜绝宽基冷启动期将仅 1 根 K 线的 MA1 误判为绿灯或用不足 {strict_ma20_min_bars} 日的伪均线判红灯），"
        f"{strict_gate_clause}"
        f"诊断表同步提供未剔除 `<{strict_ma20_min_bars}` 根 K 线的旧口径 `D_G2_RAW_MA` 与全周期纯主板等权 MA20 代理补齐 `D_G2_EW_PROXY` 供交叉比对。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        f"## 二、核心 {len(main_ids)} 组消融对照总表（IS / OOS 独立 {cap_brief}本金 + 全样本 {eval_days} 日连续复利）"
    )
    lines.append("")

    aligned_start = sub_al_bmk.get("first_date")
    csi300_min_dt = (bench_cov.get("000300.SH") or {}).get("min_date") if isinstance(bench_cov, dict) else None
    aligned_base_dt = sub_al_bmk.get("base_date") or (
        csi300_min_dt if (csi300_min_dt and aligned_start and csi300_min_dt < aligned_start) else None
    )
    if aligned_start and sub_al_bmk.get("base_mode") == "prev_close" and aligned_base_dt:
        aligned_note = (
            f"对齐超沪深 300 窗口起自 `{aligned_start}`"
            f"（策略与沪深 300 均以 `{aligned_base_dt}` 收盘为同一起点，零跳空错位）。"
        )
    elif aligned_start:
        aligned_note = f"对齐超沪深 300 窗口起自 `{aligned_start}`（起算口径：`{sub_al_bmk.get('base_mode')}`）。"
    else:
        aligned_note = "当前样本窗暂无沪深 300 对齐覆盖区间。"

    lines.append(
        "> 注：最大回撤主口径为**日度收盘盯市回撤（MTM MDD）**，括号内为平仓点回撤；"
        "年化 Calmar = 年化收益率 / MTM MDD；盈亏比 = 平均盈利笔净收益率 / |平均亏损笔净收益率|；"
        f"{aligned_note}"
    )
    lines.append("")
    lines.append(
        "| 组别 | 策略定义 | IS 收益 | OOS 收益 | 全样本收益 | 总复利净值 | MTM 回撤 (平仓) | 年化 Calmar | 胜率 | 盈亏比 (PF) | 笔数 (IS/OOS) | OOS 超沪深300 | 对齐窗超沪深300 | 全样本超主板 | 仓位暴露 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gid in main_ids:
        r = results[gid]
        f = r["full"]
        ir = r["is_independent"]
        or_ = r["oos_independent"]
        sub_al = f["subwindow_excess"].get("csi300_aligned_window", {})
        lbl = r["label"].split(": ", 1)[-1]
        lines.append(
            f"| **{gid}** | {lbl} | {_fmt_pct(ir['total_return_pct'])} | {_fmt_pct(or_['total_return_pct'])} | "
            f"{_fmt_pct(f['total_return_pct'])} | {_fmt_num(f['nav'], 4)} | "
            f"{_fmt_pct(f['daily_mtm_mdd_pct'], False)} ({_fmt_pct(f['closed_mdd_pct'], False)}) | "
            f"{_fmt_num(f['calmar_ann_mtm'], 2)} | {_fmt_pct(f['win_rate_pct'], False)} | "
            f"{_fmt_num(f['payoff_ratio'], 2)} ({_fmt_num(f['profit_factor'], 2)}) | "
            f"{f['executed_trades']} ({ir['executed_trades']}/{or_['executed_trades']}) | "
            f"{_fmt_pct(or_['excess_vs_csi300_pct'])} | {_fmt_pct(sub_al.get('excess_vs_csi300_pct'))} | "
            f"{_fmt_pct(f['excess_vs_ew_mainboard_pct'])} | {_fmt_pct(f['exposure_pct'], False)} |"
        )

    lines.append("")
    if has_pure_window:
        pure_hdr_suffix = "，零数据缺口" if is_zero_gap_pure else ""
        lines.append(
            f"### 2.1 满 {strict_ma20_min_bars} 日真 MA20 纯净样本外窗"
            f"（`{pure_range[0]} ~ {pure_range[1]}`，{pure_days} 交易日独立 {cap_brief}起跑{pure_hdr_suffix}）"
        )
    else:
        lines.append(f"### 2.1 满 {strict_ma20_min_bars} 日真 MA20 纯净样本外窗（当前样本区间无有效纯净窗）")
    lines.append("")
    lines.append(
        f"> 同期基准：沪深 300 **{_fmt_pct(sub_pure_bmk.get('return_pct'))}**，纯主板等权 **{_fmt_pct(bmk.get('ew_mainboard_pure_ma20_pct'))}**。"
    )
    lines.append("")
    lines.append(
        "| 组别 | 纯净窗收益 | 期末净值 | MTM 回撤 | 年化 Calmar | 胜率 | 盈亏比 (PF) | 交易笔数 | 超沪深300 | 超主板等权 | 仓位暴露 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gid in main_ids:
        p = results[gid].get("pure_ma20_independent")
        if not p:
            continue
        lines.append(
            f"| **{gid}** | {_fmt_pct(p['total_return_pct'])} | {_fmt_num(p['nav'], 4)} | "
            f"{_fmt_pct(p['daily_mtm_mdd_pct'], False)} | {_fmt_num(p['calmar_ann_mtm'], 2)} | "
            f"{_fmt_pct(p['win_rate_pct'], False)} | {_fmt_num(p['payoff_ratio'], 2)} ({_fmt_num(p['profit_factor'], 2)}) | "
            f"{p['executed_trades']} | {_fmt_pct(p['excess_vs_csi300_pct'])} | "
            f"{_fmt_pct(p['excess_vs_ew_mainboard_pct'])} | {_fmt_pct(p['exposure_pct'], False)} |"
        )

    if diag_ids:
        lines.append("")
        lines.append("### 2.2 附加敏感性与边界诊断对照（非主表 G0~G5）")
        lines.append("")
        lines.append(
            "| 诊断组 | 说明 | IS 收益 | OOS 收益 | 纯净窗收益 | 全样本收益 | 净值 | MTM 回撤 | 胜率 | 盈亏比 | 笔数 (IS/OOS) | OOS 超沪深300 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for gid in diag_ids:
            r = results[gid]
            f = r["full"]
            ir = r["is_independent"]
            or_ = r["oos_independent"]
            pr = r.get("pure_ma20_independent") or {}
            lbl = r["label"].replace("诊断: ", "")
            lines.append(
                f"| **{gid}** | {lbl} | {_fmt_pct(ir['total_return_pct'])} | {_fmt_pct(or_['total_return_pct'])} | "
                f"{_fmt_pct(pr.get('total_return_pct'))} | {_fmt_pct(f['total_return_pct'])} | {_fmt_num(f['nav'], 4)} | "
                f"{_fmt_pct(f['daily_mtm_mdd_pct'], False)} | {_fmt_pct(f['win_rate_pct'], False)} | "
                f"{_fmt_num(f['payoff_ratio'], 2)} | {f['executed_trades']} ({ir['executed_trades']}/{or_['executed_trades']}) | "
                f"{_fmt_pct(or_['excess_vs_csi300_pct'])} |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、月度收益拆解（日度盯市净值口径）")
    lines.append("")
    months = (
        sorted((results[ref_main_gid]["full"].get("monthly_returns") or {}).keys())
        if ref_main_gid
        else sorted((bmk.get("ew_monthly") or {}).keys())
    )
    lines.append("| 月份 | 纯主板等权 | 沪深 300 | " + " | ".join(main_ids) + " |")
    lines.append("|---|---:|---:|" + "---:|" * len(main_ids))
    for ym in months:
        ew_m = (bmk.get("ew_monthly") or {}).get(ym)
        c300_m = (bmk.get("csi300_monthly") or {}).get(ym)
        vals = " | ".join(_fmt_pct(results[gid]["full"]["monthly_returns"].get(ym)) for gid in main_ids)
        lines.append(f"| **{ym}** | {_fmt_pct(ew_m)} | {_fmt_pct(c300_m)} | {vals} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 四、大样本横截面归因与规则有效性 / 过拟合诊断")
    lines.append("")
    ov = cs.get("overall") or {}
    t1p = cs.get("top1_profile") or {}
    rk = cs.get("by_rank") or {}
    bs = cs.get("by_bias_ma5") or {}
    ap = cs.get("by_appear_10d") or {}
    gp = cs.get("by_open_gap") or {}
    t0p = cs.get("by_t0_pct") or {}
    sr = cs.get("by_strict_regime") or {}

    lines.append(
        f"剥离单槽位 `MAX_HOLDINGS={max_holdings}` 路径依赖后，{eval_days} 日全量 **{_fmt_int(ov.get('n', 0))}** 笔可成交原始 Top 20 信号"
        f"（扣 {cs.get('friction_pct', 0.45)}% 摩擦裸 T+3 均收益 **{_fmt_pct(ov.get('mean_t3_pct'))}**、"
        f"T+5 **{_fmt_pct(ov.get('mean_t5_pct'))}**、胜率 **{_fmt_pct(ov.get('win_rate_pct'), False)}**）揭示以下硬事实："
    )
    lines.append("")

    # --- 四.1 选股源头横截面动态归因 ---
    ov_t3 = ov.get("mean_t3_pct")
    rk1 = (rk.get("rank_1") or {}).get("mean_t3_pct")
    rk25 = (rk.get("rank_2_5") or {}).get("mean_t3_pct")
    rk610 = (rk.get("rank_6_10") or {}).get("mean_t3_pct")
    rk1120 = (rk.get("rank_11_20") or {}).get("mean_t3_pct")
    top_group = [v for v in (rk1, rk25) if v is not None]
    tail_group = [v for v in (rk610, rk1120) if v is not None]
    head_is_worse = bool(top_group and tail_group and max(top_group) < min(tail_group))
    head_is_better = bool(top_group and tail_group and min(top_group) > max(tail_group))
    source_is_neg_alpha = (ov_t3 is not None and float(ov_t3) < 0.0) or head_is_worse

    if source_is_neg_alpha and head_is_worse:
        sec1_title = "### 1. 选股源头负 Alpha 与「头部反向极化」"
    elif ov_t3 is not None and float(ov_t3) > 0.0 and head_is_better:
        sec1_title = "### 1. 选股源头正 Alpha 与「头部动量占优」"
    else:
        sec1_title = "### 1. 选股源头横截面特征与排名分层"
    lines.append(sec1_title)

    lu20_txt = f"{_fmt_num(t1p.get('mean_limit_up_20d'), 2)} 次" if t1p.get("mean_limit_up_20d") is not None else "N/A"
    lines.append(
        f"- 原始 Top 1 画像：**{_fmt_pct(t1p.get('t0_limit_up_ratio_pct'), False)}** 为当日涨停股，"
        f"`RPS20` 中位数 **{_fmt_num(t1p.get('median_rps20'), 2)}**，20 日涨停均值 **{lu20_txt}**，"
        f"`MA5` 乖离均值 **{_fmt_signed_pct_val(t1p.get('mean_bias_ma5_pct'))}**。"
    )

    if head_is_worse:
        rank_line = (
            f"- 横截面越靠前越差：**Rank #1 ({_fmt_pct(rk1)})** 与 **Rank #2~5 ({_fmt_pct(rk25)})** "
            f"显著差于 **Rank #6~10 ({_fmt_pct(rk610)})** 与 **Rank #11~20 ({_fmt_pct(rk1120)})**。"
        )
    elif head_is_better:
        rank_line = (
            f"- 横截面头部占优：**Rank #1 ({_fmt_pct(rk1)})** 与 **Rank #2~5 ({_fmt_pct(rk25)})** "
            f"优于 **Rank #6~10 ({_fmt_pct(rk610)})** 与 **Rank #11~20 ({_fmt_pct(rk1120)})**。"
        )
    else:
        rank_line = (
            f"- 横截面排名分层裸 T+3：**Rank #1 ({_fmt_pct(rk1)})** / **Rank #2~5 ({_fmt_pct(rk25)})** / "
            f"**Rank #6~10 ({_fmt_pct(rk610)})** / **Rank #11~20 ({_fmt_pct(rk1120)})**。"
        )
    lines.append(rank_line)

    t0_bucket_labels = {
        "t0_neg": "T0 当日收跌 (`<0%`) 的强势回踩股",
        "t0_0_5": "T0 温和上涨 (`0%~5%`)",
        "t0_5_9p5": "T0 中大阳 (`5%~9.5%`)",
        "t0_limit_up": "T0 当日涨停股 (`>=9.5%`)",
    }
    valid_t0_buckets = [
        (k, t0p[k])
        for k in ("t0_neg", "t0_0_5", "t0_5_9p5", "t0_limit_up")
        if isinstance(t0p.get(k), dict) and t0p[k].get("mean_t3_pct") is not None
    ]
    pos_t0_buckets = [(k, d) for k, d in valid_t0_buckets if float(d["mean_t3_pct"]) > 0.0]
    lu_t3_txt = _fmt_pct((t0p.get("t0_limit_up") or {}).get("mean_t3_pct"))
    if len(pos_t0_buckets) == 1 and pos_t0_buckets[0][0] == "t0_neg":
        neg_d = pos_t0_buckets[0][1]
        lines.append(
            f"- 唯一裸 T+3 正期望分层为 **{t0_bucket_labels['t0_neg']}**："
            f"n={_fmt_int(neg_d.get('n'))}，均收益 **{_fmt_pct(neg_d.get('mean_t3_pct'))}**"
            f"（IS {_fmt_pct(neg_d.get('is_mean_t3_pct'))} / OOS {_fmt_pct(neg_d.get('oos_mean_t3_pct'))}，"
            f"胜率 {_fmt_pct(neg_d.get('win_rate_pct'), False)}），"
            f"而 T0 当日涨停股裸 T+3 为 **{lu_t3_txt}**。"
        )
    elif valid_t0_buckets:
        best_k, best_d = max(valid_t0_buckets, key=lambda x: float(x[1]["mean_t3_pct"]))
        pos_note = f"共 {len(pos_t0_buckets)} 个分层为正期望，其中表现最佳为" if pos_t0_buckets else "各分层裸 T+3 均为负，相对最优为"
        lines.append(
            f"- T0 当日涨跌分层中{pos_note} **{t0_bucket_labels[best_k]}**："
            f"n={_fmt_int(best_d.get('n'))}，均收益 **{_fmt_pct(best_d.get('mean_t3_pct'))}**"
            f"（IS {_fmt_pct(best_d.get('is_mean_t3_pct'))} / OOS {_fmt_pct(best_d.get('oos_mean_t3_pct'))}，"
            f"胜率 {_fmt_pct(best_d.get('win_rate_pct'), False)}）；T0 当日涨停股裸 T+3 为 **{lu_t3_txt}**。"
        )
    else:
        lines.append("- T0 当日涨跌分层有效样本不足，暂无法统计裸 T+3 分层差异。")

    # --- 四.2 与 四.3：基于真实消融结果动态归类有效规则 vs 失效/过拟合风险规则 ---
    effective_items: List[str] = []
    ineffective_items: List[str] = []
    flags: Dict[str, bool] = {
        "g1_degraded": False,
        "g2_effective": False,
        "g3_degraded": False,
        "g4_degraded": False,
        "g5_effective": False,
        "source_neg_alpha": source_is_neg_alpha,
    }

    g1_pure = _pure_of("G1")
    g2_pure = _pure_of("G2")
    g3_pure = _pure_of("G3")
    g5_pure = _pure_of("G5")

    # (A) 评估 G2（五大宽基真 MA20 红灯空仓 vs G1）
    if "G1" in results and "G2" in results:
        g1_cmp = g1_pure if (has_pure_window and g1_pure) else results["G1"]["oos_independent"]
        g2_cmp = g2_pure if (has_pure_window and g2_pure) else results["G2"]["oos_independent"]
        g1_ret_c = float(g1_cmp.get("total_return_pct") or 0.0)
        g2_ret_c = float(g2_cmp.get("total_return_pct") or 0.0)
        g1_mdd_c = float(g1_cmp.get("daily_mtm_mdd_pct") or 0.0)
        g2_mdd_c = float(g2_cmp.get("daily_mtm_mdd_pct") or 0.0)
        ret_gain = g2_ret_c - g1_ret_c
        mdd_drop = g1_mdd_c - g2_mdd_c
        g2_is_eff = (ret_gain > 0.5) or (mdd_drop > 2.0 and ret_gain >= -2.0)
        flags["g2_effective"] = g2_is_eff

        g2_monthly = (results["G2"]["full"].get("monthly_returns") or {})
        ew_monthly = bmk.get("ew_monthly") or {}
        flat_down_months = [
            (ym, float(ew_monthly[ym]))
            for ym, m_ret in g2_monthly.items()
            if m_ret is not None and abs(float(m_ret)) < 1e-9 and ew_monthly.get(ym) is not None and float(ew_monthly[ym]) <= -3.0
        ]
        flat_down_months.sort(key=lambda x: x[1])
        g2_avoid_clause = (
            f"，`{flat_down_months[0][0]}`（纯主板等权 {_fmt_pct(flat_down_months[0][1])}）主跌月全程 `0.00%` 空仓避险"
            if flat_down_months
            else ""
        )
        ew_proxy_clause = (
            f"；全周期等权代理补齐组 `D_G2_EW_PROXY` 净值更达 **{_fmt_num(results['D_G2_EW_PROXY']['full']['nav'], 4)}**"
            if "D_G2_EW_PROXY" in results
            else ""
        )
        win_label = f"在纯净样本外窗（`{pure_range[0]} ~ {pure_range[1]}`）" if (has_pure_window and g1_pure and g2_pure) else "在 OOS 区间"
        if ret_gain > 0.5:
            ret_verb = "显著改善至" if g2_ret_c >= 0 else "大幅收敛至"
        elif ret_gain < -0.5:
            ret_verb = "回落至"
        else:
            ret_verb = "持平于"
        mdd_verb = "压至" if mdd_drop > 0.5 else ("升至" if mdd_drop < -0.5 else "维持在")
        g2_win_clause = (
            f"{win_label}，G2 将收益从 G1 的 **{_fmt_pct(g1_ret_c)}** {ret_verb} **{_fmt_pct(g2_ret_c)}**，"
            f"回撤由 **{_fmt_pct(g1_mdd_c, False)}** {mdd_verb} **{_fmt_pct(g2_mdd_c, False)}**"
        )

        red_t3 = (sr.get("red") or {}).get("mean_t3_pct")
        green_t3 = (sr.get("green") or {}).get("mean_t3_pct")
        yellow_t3 = (sr.get("yellow") or {}).get("mean_t3_pct")
        if red_t3 is not None and green_t3 is not None and yellow_t3 is not None:
            if float(red_t3) >= min(float(green_t3), float(yellow_t3)):
                regime_diag_clause = (
                    f"但须清醒认识：真 MA20 期红灯日裸 T+3 ({_fmt_pct(red_t3)}) 未差于绿灯 ({_fmt_pct(green_t3)}) / 黄灯 ({_fmt_pct(yellow_t3)})，"
                    f"G2 的本质是通过弱市强制锁死空仓显著缩减负期望暴露，而非使{mkt_short_label}反抽期的绿/黄灯追高转为正期望。"
                )
            else:
                regime_diag_clause = (
                    f"大样本亦验证真 MA20 期红灯日裸 T+3 ({_fmt_pct(red_t3)}) 低于绿灯 ({_fmt_pct(green_t3)}) / 黄灯 ({_fmt_pct(yellow_t3)})，门控具备真实择时分辨力。"
                )
        else:
            regime_diag_clause = (
                f"真 MA20 体制分桶裸 T+3：红灯 {_fmt_pct(red_t3)} / 黄灯 {_fmt_pct(yellow_t3)} / 绿灯 {_fmt_pct(green_t3)}。"
            )

        g2_tag = "真实有效的风险总闸门" if g2_is_eff else ("触发有限/与 G1 基本持平" if abs(ret_gain) <= 0.5 else "当前窗口拖累收益")
        g2_text = (
            f"**G2 五大宽基真 MA20 红灯弱市强制空仓（{g2_tag}）**："
            f"{g2_win_clause}{g2_avoid_clause}{ew_proxy_clause}。{regime_diag_clause}"
        )
        if g2_is_eff:
            effective_items.append(g2_text)
        else:
            ineffective_items.append(g2_text)

    # (B) 评估 G5（次日开盘冷静区 vs G4）
    if "G4" in results and "G5" in results:
        g4_full_ret = float(results["G4"]["full"]["total_return_pct"])
        g5_full_ret = float(results["G5"]["full"]["total_return_pct"])
        g5_delta = g5_full_ret - g4_full_ret
        calm_d = gp.get("gap_calm_m1p5_p2") or {}
        low_d = gp.get("gap_lt_m1p5") or {}
        hi_d = gp.get("gap_gt_p5") or {}
        mid_d = gp.get("gap_p2_p5") or {}
        calm_t3 = calm_d.get("mean_t3_pct")
        low_t3 = low_d.get("mean_t3_pct")
        hi_t3 = hi_d.get("mean_t3_pct")
        calm_beats_extremes = (
            calm_t3 is not None
            and (low_t3 is None or float(calm_t3) > float(low_t3))
            and (hi_t3 is None or float(calm_t3) > float(hi_t3))
            and (low_t3 is not None or hi_t3 is not None)
        )
        g5_is_eff = (g5_delta > 0.5) or (abs(g5_delta) <= 0.5 and calm_beats_extremes)
        flags["g5_effective"] = g5_is_eff

        g5_pure_clause = (
            f"，纯净窗收益为 **{_fmt_pct(g5_pure.get('total_return_pct'))}**"
            if has_pure_window and g5_pure
            else ""
        )
        g5_pure_n = int(g5_pure.get("executed_trades", 0)) if (has_pure_window and g5_pure) else 0
        g5_pure_n_clause = (
            f"，且 G5 在纯净窗仅成交 {g5_pure_n} 笔，样本量偏小"
            if (has_pure_window and g5_pure and g5_pure_n < 15)
            else ""
        )
        g5_comb_verb = "显著改善至" if g5_delta > 0.5 else ("回落至" if g5_delta < -0.5 else "保持在")
        g5_cmp_txt = "稳定优于" if calm_beats_extremes else "对比"
        g5_tag = "跨 IS/OOS 双段有效的过滤纪律" if g5_is_eff else ("与 G4 基本持平" if abs(g5_delta) <= 0.5 else "当前窗口收益弱于 G4")
        g5_text = (
            f"**G5 次日开盘冷静区 `[{gap_lo:+.1f}%, {gap_hi:+.1f}%]`（{g5_tag}）**："
            f"大样本中冷静区（n={_fmt_int(calm_d.get('n'))}，裸 T+3 **{_fmt_pct(calm_t3)}**，"
            f"IS {_fmt_pct(calm_d.get('is_mean_t3_pct'))} / OOS {_fmt_pct(calm_d.get('oos_mean_t3_pct'))}）"
            f"{g5_cmp_txt}大幅低开 `<{gap_lo:+.1f}%`（{_fmt_pct(low_t3)}）与大幅高开 `>+5%`（{_fmt_pct(hi_t3)}）；"
            f"组合层面将 G4 全样本收益从 **{_fmt_pct(g4_full_ret)}** {g5_comb_verb} **{_fmt_pct(g5_full_ret)}**{g5_pure_clause}。"
            f"过拟合提示：`(+2%, +5%]` 区间表现为 IS {_fmt_pct(mid_d.get('is_mean_t3_pct'))} vs OOS {_fmt_pct(mid_d.get('oos_mean_t3_pct'))}"
            f"{g5_pure_n_clause}。"
        )
        if g5_is_eff:
            effective_items.append(g5_text)
        else:
            ineffective_items.append(g5_text)

    # (C) 评估 G1（Hybrid 混合两段式 vs G0）
    if "G0" in results and "G1" in results:
        g0_f = results["G0"]["full"]
        g1_f = results["G1"]["full"]
        g0_ret = float(g0_f["total_return_pct"])
        g1_ret = float(g1_f["total_return_pct"])
        g1_delta = g1_ret - g0_ret
        g1_is_eff = g1_delta > 0.5
        flags["g1_degraded"] = g1_delta < -0.5

        g1_ex = g1_f.get("exit_reason_counts") or {}
        be_gap = int(g1_ex.get("hybrid_p1_breakeven(+1%)_gap_open", 0))
        be_intraday = int(g1_ex.get("hybrid_p1_breakeven(+1%)", 0))
        be_ld = sum(
            int(v)
            for k, v in g1_ex.items()
            if str(k).startswith("hybrid_p1_breakeven")
            and k not in ("hybrid_p1_breakeven(+1%)", "hybrid_p1_breakeven(+1%)_gap_open")
        )
        be_cnt = be_gap + be_intraday + be_ld
        be_detail = f"含 {be_gap} 笔次日低开与 {be_intraday} 笔盘中保本" + (f"、{be_ld} 笔跌停顺延" if be_ld > 0 else "")

        pure_t3_clause = ""
        if "D_G0_PURE_T3" in results:
            d_pt3_ret = float(results["D_G0_PURE_T3"]["full"]["total_return_pct"])
            hs_eff_txt = (
                f"证明 G0 的 `{hard_stop_pct:g}%` 硬止损本身有效"
                if g0_ret > d_pt3_ret + 0.5
                else f"当前窗口 `{hard_stop_pct:g}%` 硬止损未优于纯持有"
            )
            pure_t3_clause = f"（纯无止损 T+3 `D_G0_PURE_T3` 为 {_fmt_pct(d_pt3_ret)}，{hs_eff_txt}）"

        g0_pl = g0_f.get("payoff_ratio")
        g1_pl = g1_f.get("payoff_ratio")
        if g0_pl is not None and g1_pl is not None:
            pl_verb = "提升至" if float(g1_pl) > float(g0_pl) else ("回落至" if float(g1_pl) < float(g0_pl) else "持平于")
            pl_clause = f"G1 盈亏比由 G0 的 **{_fmt_num(g0_pl, 2)}** {pl_verb} **{_fmt_num(g1_pl, 2)}**。"
        else:
            pl_clause = f"G0 / G1 盈亏比分别为 **{_fmt_num(g0_pl, 2)}** / **{_fmt_num(g1_pl, 2)}**。"

        g1_cmp_verb = "优于" if g1_is_eff else ("劣于" if flags["g1_degraded"] else "接近")
        g1_tag = "相对 G0 显著增厚" if g1_is_eff else ("相对 G0 显著退化" if flags["g1_degraded"] else "与 G0 基本持平")
        g1_p2_tail = (
            f"本窗口共有 {g1_f.get('phase2_activated_count', 0)} 笔（{_fmt_pct(g1_f.get('phase2_rate_pct'), False)}）晋级阶段二"
            + ("，右侧肥尾未能弥补被洗飞的短线脉冲。" if flags["g1_degraded"] else "，主升段持仓机制贡献正向弹性。")
        )
        g1_text = (
            f"**G1 Hybrid 混合两段式（{g1_tag}）**："
            f"全样本 **{_fmt_pct(g1_ret)}** {g1_cmp_verb} G0 **{_fmt_pct(g0_ret)}**{pure_t3_clause}，{pl_clause}"
            f"阶段一「盘中摸 `+{be_trigger_pct:g}%` 即激活 `+1%` 盘中保本」共触发 **{be_cnt}/{g1_f.get('executed_trades', 0)}** 笔"
            f"（{be_detail}），{g1_p2_tail}"
        )
        if g1_is_eff:
            effective_items.append(g1_text)
        else:
            ineffective_items.append(g1_text)

    # (D) 评估 G3（过滤 MA5 乖离 >12% / 高换手派发 vs G2）
    if "G2" in results and "G3" in results:
        g2_full_r = float(results["G2"]["full"]["total_return_pct"])
        g3_full_r = float(results["G3"]["full"]["total_return_pct"])
        g2_oos_r = float(results["G2"]["oos_independent"]["total_return_pct"])
        g3_oos_r = float(results["G3"]["oos_independent"]["total_return_pct"])
        g3_pure_cmp = (
            f"与纯净窗（{_fmt_pct(g2_pure.get('total_return_pct'))} → {_fmt_pct(g3_pure.get('total_return_pct'))}）"
            if (has_pure_window and g2_pure and g3_pure)
            else ""
        )
        pure_delta = (
            float(g3_pure["total_return_pct"]) - float(g2_pure["total_return_pct"])
            if (has_pure_window and g2_pure and g3_pure)
            else 0.0
        )
        all_worse = (g3_full_r < g2_full_r - 0.5) and (g3_oos_r < g2_oos_r - 0.5) and (
            (not has_pure_window) or pure_delta < -0.5
        )
        all_better = (g3_full_r > g2_full_r + 0.5) and (g3_oos_r > g2_oos_r + 0.5) and (
            (not has_pure_window) or pure_delta > 0.5
        )
        g3_is_eff = all_better or (g3_full_r > g2_full_r + 0.5 and g3_oos_r >= g2_oos_r - 0.5)
        flags["g3_degraded"] = all_worse or (g3_full_r < g2_full_r - 0.5)

        if all_worse:
            g3_tag = "IS/OOS/纯净窗全线恶化" if has_pure_window else "全样本与 OOS 均恶化"
            g3_dir_txt = "均恶化"
        elif all_better:
            g3_tag = "全样本/OOS/纯净窗一致改善" if has_pure_window else "全样本与 OOS 一致改善"
            g3_dir_txt = "均改善"
        elif abs(g3_full_r - g2_full_r) <= 0.5 and abs(g3_oos_r - g2_oos_r) <= 0.5:
            g3_tag = "与 G2 基本持平"
            g3_dir_txt = "基本持平"
        else:
            g3_tag = "分段表现分化"
            g3_dir_txt = "呈分化态势"

        b_gt12 = (bs.get("bias_gt_12") or {}).get("mean_t3_pct")
        b_5_8 = (bs.get("bias_5_8") or {}).get("mean_t3_pct")
        b_8_12 = (bs.get("bias_8_12") or {}).get("mean_t3_pct")
        b_le5 = (bs.get("bias_le_5") or {}).get("mean_t3_pct")
        if b_gt12 is not None and b_5_8 is not None and b_8_12 is not None and float(b_gt12) >= min(float(b_5_8), float(b_8_12)):
            bias_diag_txt = (
                f"大样本证实 `bias_ma5 > {G3_MAX_BIAS_MA5_PCT:g}%` ({_fmt_pct(b_gt12)}) 并未差于 `5~12%` "
                f"({_fmt_pct(b_5_8)} / {_fmt_pct(b_8_12)})，而 `<=5%` 为 {_fmt_pct(b_le5)}"
            )
        else:
            bias_diag_txt = (
                f"大样本各乖离分层裸 T+3：`<=5%` ({_fmt_pct(b_le5)})、`5~8%` ({_fmt_pct(b_5_8)})、"
                f"`8~12%` ({_fmt_pct(b_8_12)})、`>{G3_MAX_BIAS_MA5_PCT:g}%` ({_fmt_pct(b_gt12)})"
            )

        d_g3_strict_clause = ""
        if "D_G3_STRICT" in results:
            d_g3_pure = _pure_of("D_G3_STRICT")
            if has_pure_window and d_g3_pure and g3_pure:
                d_ret = float(d_g3_pure["total_return_pct"])
                cmp_w = "显著优于 G3" if d_ret > float(g3_pure["total_return_pct"]) + 0.5 else "对照 G3"
                d_g3_strict_clause = f"（对照 `D_G3_STRICT` 违规不顺延在纯净窗达 **{_fmt_pct(d_ret)}**，{cmp_w}）"
            else:
                d_g3_strict_clause = (
                    f"（对照 `D_G3_STRICT` 违规不顺延全样本达 **{_fmt_pct(results['D_G3_STRICT']['full']['total_return_pct'])}**）"
                )
        fallback_clause = (
            f"；且滤掉原 Top 1 后顺延买 `Rank #2~5` 跟风股拉低表现{d_g3_strict_clause}"
            if flags["g3_degraded"]
            else (f"{d_g3_strict_clause}" if d_g3_strict_clause else "")
        )
        g3_text = (
            f"**G3 过滤 MA5 乖离 >{G3_MAX_BIAS_MA5_PCT:g}% / 高换手派发（{g3_tag}）**："
            f"G2 → G3 在全样本（{_fmt_pct(g2_full_r)} → {_fmt_pct(g3_full_r)}）、"
            f"OOS（{_fmt_pct(g2_oos_r)} → {_fmt_pct(g3_oos_r)}）{g3_pure_cmp}{g3_dir_txt}。"
            f"{bias_diag_txt}{fallback_clause}。"
        )
        if g3_is_eff:
            effective_items.append(g3_text)
        else:
            ineffective_items.append(g3_text)

    # (E) 评估 G4（近 10 日复选龙头 >=2 次 vs G3）
    if "G3" in results and "G4" in results:
        g3_f_ret = float(results["G3"]["full"]["total_return_pct"])
        g4_f_ret = float(results["G4"]["full"]["total_return_pct"])
        g4_is_ret = float(results["G4"]["is_independent"]["total_return_pct"])
        g4_delta = g4_f_ret - g3_f_ret
        g4_is_eff = g4_delta > 0.5
        flags["g4_degraded"] = g4_delta < -0.5

        is_rets_main = [float(results[g]["is_independent"]["total_return_pct"]) for g in main_ids]
        g4_is_worst = len(main_ids) >= 2 and g4_is_ret <= min(is_rets_main) + 1e-9 and (max(is_rets_main) - min(is_rets_main) > 1e-6)
        g4_is_best = len(main_ids) >= 2 and g4_is_ret >= max(is_rets_main) - 1e-9 and (max(is_rets_main) - min(is_rets_main) > 1e-6)
        if g4_is_worst:
            is_rank_clause = f"居 {len(main_ids)} 组垫底"
        elif g4_is_best:
            is_rank_clause = f"居 {len(main_ids)} 组领先"
        else:
            is_rank_clause = "位列主组中游"

        ap1 = (ap.get("appear_1") or {}).get("mean_t3_pct")
        ap24 = (ap.get("appear_2_4") or {}).get("mean_t3_pct")
        ap5 = (ap.get("appear_ge_5") or {}).get("mean_t3_pct")
        ap5_is = (ap.get("appear_ge_5") or {}).get("is_mean_t3_pct")
        is_mono_reverse = (
            ap1 is not None and ap24 is not None and ap5 is not None and float(ap1) > float(ap24) > float(ap5)
        )
        if is_mono_reverse:
            ap_diag_txt = (
                f"大样本严格单调反指：`首次 1次 ({_fmt_pct(ap1)})` > `复选 2~4次 ({_fmt_pct(ap24)})` > "
                f"`高频老龙 >=5次 ({_fmt_pct(ap5)}，IS {_fmt_pct(ap5_is)})`"
            )
        else:
            ap_diag_txt = (
                f"大样本复选频次分层裸 T+3：`首次 1次 ({_fmt_pct(ap1)})` / "
                f"`复选 2~4次 ({_fmt_pct(ap24)})` / `高频老龙 >=5次 ({_fmt_pct(ap5)}，IS {_fmt_pct(ap5_is)})`"
            )

        g4_tag = "复选动量正向增厚" if g4_is_eff else ("存在小样本过拟合反指风险" if flags["g4_degraded"] else "与 G3 基本持平")
        g4_ret_verb = "提升至" if g4_is_eff else ("回落至" if flags["g4_degraded"] else "保持在")
        g4_text = (
            f"**G4 近 {G4_LOOKBACK_DAYS} 日复选龙头 >={G4_MIN_APPEAR_COUNT} 次（{g4_tag}）**："
            f"全样本较 G3（{_fmt_pct(g3_f_ret)}）{g4_ret_verb} **{_fmt_pct(g4_f_ret)}**（IS **{_fmt_pct(g4_is_ret)}**，{is_rank_clause}），"
            f"盈亏比为 **{_fmt_num(results['G4']['full'].get('payoff_ratio'), 2)}**。{ap_diag_txt}。"
        )
        if g4_is_eff:
            effective_items.append(g4_text)
        else:
            ineffective_items.append(g4_text)

    lines.append("")
    lines.append("### 2. 有效规则")
    if effective_items:
        for idx, item in enumerate(effective_items, start=1):
            lines.append(f"{idx}. {item}")
    else:
        lines.append("1. 当前样本区间各增量规则均未呈现显著正向改善或风险收敛。")

    lines.append("")
    lines.append("### 3. 失效与存在过拟合风险的规则")
    if ineffective_items:
        for idx, item in enumerate(ineffective_items, start=1):
            lines.append(f"{idx}. {item}")
    else:
        lines.append("1. 当前样本区间未观察到显著退化的消融规则，仍需在跨牛熊长样本上验证稳健性。")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 五、下一步策略迭代建议（按优先级排序）")
    lines.append("")

    gap_advice_clause = _build_gap_advice_clause(
        bench_cov=bench_cov,
        warmup_start_dt=str(meta["warmup_range"][0]),
        eval_start_dt=str(meta["eval_range"][0]),
        eval_end_dt=str(meta["eval_range"][1]),
        full_ready_start=full_ready_start,
    )

    advice_items: List[str] = []
    if flags["g4_degraded"] or flags["g3_degraded"]:
        p0_parts: List[str] = []
        if flags["g4_degraded"]:
            p0_parts.append(f"废除 G4「近 {G4_LOOKBACK_DAYS} 日复选 >={G4_MIN_APPEAR_COUNT} 次」高位必选硬门槛")
        if flags["g3_degraded"]:
            p0_parts.append("将 G3 改为「违规直接空仓不顺延 Rank #2~5」，并将低乖离筛选门槛收窄至 `MA5 乖离 <= 5%`")
        advice_items.append(f"**P0 立即止血（清理过拟合规则）**：{'；'.join(p0_parts)}。")
    else:
        advice_items.append(
            f"**P0 跨周期稳健性复核**：当前样本下 G3/G4 未显著退化，建议延长回测窗至跨牛熊周期并做参数敏感性检验，防止小样本过拟合。"
        )

    if flags["source_neg_alpha"]:
        advice_items.append(
            "**P1 改造选股 Alpha 源头**：抑制纯量价评分对当日涨停/极端连板（RPS20 > 95）的过度奖励，"
            "提高「中期强势趋势（RPS20 75~92）+ T0 分歧回踩（`pct_chg_1d ∈ [-3%, +2%]`、`bias_ma5 <= 5%`）+ 缠论二/三买结构」权重"
            f"{gap_advice_clause}。"
        )
    else:
        advice_items.append(
            "**P1 保持源头选股正交验证**：继续监控 Top 1 涨停占比与横截面排名单调性，防止风格切换时头部反转"
            f"{gap_advice_clause}。"
        )

    if flags["g1_degraded"]:
        advice_items.append(
            f"**P2 重构 Hybrid 阶段一退出机制**：废除盘中摸 `+{be_trigger_pct:g}%` 即激活盘中 `+1%` 毛刺保本止损，"
            "改为「收盘浮盈 `>= +8%` 后以收盘跌破成本 `+0.5%` 触发」，兼顾短线脉冲盈亏比与主升衔接。"
        )
    else:
        advice_items.append(
            f"**P2 优化 Hybrid 阶段一/二切换阈值**：持续跟踪 `+{be_trigger_pct:g}%` 保本止损与阶段二激活率，在震荡回撤期检验右侧肥尾稳定性。"
        )

    advice_items.append(
        f"**P3 升级大盘总闸门**：在「五大宽基满 {strict_ma20_min_bars} 日真 MA20 站上 >=4/5」基础上叠加"
        "「`ma20_slope_up=True` 均线走平/向上 + 纯主板站上 MA20 宽广度 `>= 45%`」双确认，拦截弱市反抽末期的假绿灯与黄灯诱多陷阱。"
    )

    for idx, adv in enumerate(advice_items, start=1):
        lines.append(f"{idx}. {adv}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="执行长周期零未来函数 Walk-Forward 纯离线量化回测与 6 组消融对照")
    parser.add_argument("--warmup-days", type=int, default=60, help="预热交易日数（默认 60）")
    parser.add_argument("--workers", type=int, default=6, help="多进程并发工作数（默认 6）")
    parser.add_argument("--force-recompute", action="store_true", help="忽略已有快照缓存，重新逐日选股")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="输出目录（默认 data_store/walk_forward_reports）",
    )
    args = parser.parse_args()

    cfg = get_settings()
    out_dir = Path(args.out_dir) if args.out_dir.strip() else (cfg.data_store_dir / "walk_forward_reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 运行前对受保护文件做密码学哈希快照
    protected_files = [
        cfg.sqlite_path,
        cfg.portfolio_md_path,
        cfg.trade_log_md_path,
    ]
    hashes_before = {str(p): _sha256_file(p) for p in protected_files}

    t0 = time.perf_counter()
    snap_path = out_dir / "daily_top20_snapshots.json"
    print(f"[1/3] 开始执行纯离线零未来函数逐日选股（warmup={args.warmup_days}, workers={args.workers}）...")
    screening_payload = run_walk_forward_screening(
        settings=cfg,
        warmup_days=args.warmup_days,
        max_workers=args.workers,
        cache_path=snap_path,
        force_recompute=args.force_recompute,
    )
    print(
        f"[1/3] 选股快照就绪: {screening_payload['meta']['eval_dates_count']} 个交易日 "
        f"({screening_payload['meta']['eval_range'][0]} ~ {screening_payload['meta']['eval_range'][1]}), "
        f"选股耗时={screening_payload['meta']['screening_elapsed_sec']}s"
    )

    print("[2/3] 开始执行 6 组核心消融对照（G0~G5）+ 敏感性诊断对照（全样本 / IS / OOS / 满20日真MA20纯净窗）...")
    report = run_all_ablation_experiments(
        screening_payload=screening_payload,
        settings=cfg,
        include_diagnostics=True,
    )

    result_path = out_dir / "ablation_results.json"
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[3/3] 程序化渲染 Markdown 分析报告...")
    report_md_path = out_dir / "walk_forward_report.md"
    report_md_path.write_text(render_markdown_report(report), encoding="utf-8")

    # 运行后校验受保护文件哈希未发生任何改变
    hashes_after = {str(p): _sha256_file(p) for p in protected_files}
    for path_str, h_before in hashes_before.items():
        if hashes_after[path_str] != h_before:
            raise RuntimeError(f"严重违规：受保护文件发生改动 -> {path_str}")

    print_summary_tables(report)
    print(f"\n受保护文件完整性校验通过 (SHA256 100% 未变): {list(hashes_before.keys())}")
    print(f"完整结果 JSON 已写入: {result_path}")
    print(f"分析报告 Markdown 已写入: {report_md_path}")
    print(f"脚本总耗时: {round(time.perf_counter() - t0, 2)}s")


if __name__ == "__main__":
    main()
