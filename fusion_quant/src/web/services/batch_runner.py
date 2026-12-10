"""后台跑批与 Phase 3 AI 研判异步任务执行器。"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from uuid import uuid4

from src.ai_agent.bridge import (
    DEFAULT_IMPORT_DECISIONS_NAME,
    DEFAULT_PENDING_PACK_NAME,
    export_pending_ai_pack,
)
from src.ai_agent.focus_planner import build_daily_focus_plan
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.limit_up_evaluator import evaluate_limit_up_signals
from src.czsc_engine.adapter import analyze_multi_period
from src.czsc_engine.funnel import (
    FunnelConfig,
    run_burst_companion_funnel,
    run_screening_funnel,
)
from src.data.market_regime import load_safe_market_regime
from src.data.normalizer import normalize_symbol
from src.data.sync import resolve_universe_symbols, sync_daily_bars_incremental
from src.data.universe import UniversePolicy
from src.factors.stock_context import evaluate_single_stock_factors_with_context
from src.factors.strategies import (
    compute_final_aggressive_score,
    compute_v2_czsc_score,
)

from .context import TZ_SH, ServiceContext, _now_sh_iso

logger = logging.getLogger(__name__)


def build_antigravity_prompt(
    pack_path: str | Path,
    as_of_date: str | None = None,
    candidate_count: int = 0,
    top_n_count: int | None = None,
    watchlist_added_count: int = 0,
    watchlist_symbols: Sequence[str] | None = None,
) -> str:
    """生成发给 Antigravity 执行盘后深度核查与决策落盘的固定纯文本指令（含自选池并入说明）。"""
    dt_label = str(as_of_date or "最新交易日").strip()
    pack_name = Path(pack_path).name if pack_path else DEFAULT_PENDING_PACK_NAME
    wl_syms = [str(s).strip() for s in (watchlist_symbols or []) if str(s).strip()]
    if watchlist_added_count > 0 or wl_syms:
        top_part = int(top_n_count) if top_n_count is not None else max(0, int(candidate_count) - int(watchlist_added_count))
        wl_detail = f"含主线 Top {top_part} + 自选池额外 {int(watchlist_added_count)} 只"
        if wl_syms:
            wl_detail += f"，自选关注涉及：{'、'.join(wl_syms)}"
        scope_desc = f"共 {int(candidate_count)} 只标的（{wl_detail}）"
        wl_rule = (
            "对 selection_source 含 watchlist 的自选关注标的（尤其未入围当日 Top 20 者），"
            "同样须逐只输出合规决策与持仓/低吸/回避应对计划。"
        )
    else:
        scope_desc = f"共 {int(candidate_count)} 只候选"
        wl_rule = ""
    return (
        f"请执行 {dt_label} 盘后「多池聚焦 + 两段式右侧建仓」深度核查（{scope_desc}）：\n"
        f"1. 读取 fusion_quant/data_store/{pack_name}（含只读账本状态 account_snapshot、多池预排雷清单 pre_eliminated、双强趋势 RPS20/RPS60、低换手控盘、CYQ、缠论二/三买、最新已披露财报指标、估值异动与两段式手数预测算 staged_position_plan），"
        "并只读核对根目录 portfolio.md 持仓水位与 fusion_quant/data_store/limit_up_radar_latest.json（若同日存在）。\n"
        "2. 严守 V2_TREND 实证与两段式右侧建仓铁律：先剔除财报主业亏损/扫雷红牌/换手>14%/乖离>8%/涨停追高标的，从健康池与自选池中聚焦收口至 **3~4 支次日焦点股**（若当前已持仓则优先输出持仓应对剧本，清仓前严禁开第二票）；"
        "空仓执行「单票终态满仓（MAX=1），第1笔约 50% 底仓试错 → 仅当底仓浮盈 >= +1.5% 且 T+0 尾盘或 T+1 确认右侧突破再补足余仓；严禁亏损补仓；加仓后综合止损立刻上移至 max(底仓成本, 综合均价×0.97)；仅够 1 手自动降级」。"
        f"次日竞价盯守冷静区 [-1.5%, +2.0%]，退出以【固定 T+3 收盘兑现 + 盘中 -5% 硬止损】为主轨（收盘版 Hybrid V2 为观察次轨）。"
        "若条目 strategy_track='burst_swing'（短线爆发池），则改按 single_shot 条件确认单笔满仓击球、严格参照绿灯进攻/黄灯防大面及 Momentum Ride 退出规则（上涨守 MA5/涨停，长上影滞涨或破 MA5 即撤）填写。"
        f"结合产业链、原材料传导与公告/减持/问询函排雷输出机械 T+1 执行计划。{wl_rule}\n"
        f"3. 将严格符合 DecisionDashboardOutput Schema（含 t1_plan.staged_entry 与顶层可选 focus_plan.picks 3~4 支排位）的 JSON 写入 fusion_quant/data_store/{DEFAULT_IMPORT_DECISIONS_NAME}，"
        "写完后提示我在 :8866 看板点击「一键导入、UMP 裁决并刷新全套图与明日聚焦行动台」。"
    )


class BatchJobRunner:
    """管理看板后台异步任务队列：Fuyao 全市场跑批导出与 Phase 3 AI 研判流水线。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx
        self._jobs_lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        progress_pct: Optional[int] = None,
        log_msg: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """线程安全地增量更新后台任务阶段、进度与执行日志。"""
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if status is not None:
                job["status"] = status
            if stage is not None:
                job["stage"] = stage
            if progress_pct is not None:
                job["progress_pct"] = max(0, min(100, int(progress_pct)))
            if log_msg:
                job["logs"].append(f"[{datetime.now(TZ_SH).strftime('%H:%M:%S')}] {log_msg}")
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = error
            job["updated_at"] = _now_sh_iso()
            if status in ("completed", "blocked", "failed"):
                job["finished_at"] = job["updated_at"]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """获取指定后台跑批任务快照（深拷贝防并发读写竞争）。"""
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job, ensure_ascii=False)) if job is not None else None

    def list_jobs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """按创建时间倒序返回最近若干后台任务摘要。"""
        with self._jobs_lock:
            items = sorted(
                self._jobs.values(),
                key=lambda x: str(x.get("created_at", "")),
                reverse=True,
            )[: max(1, int(limit))]
            return [json.loads(json.dumps(it, ensure_ascii=False)) for it in items]

    def _list_watchlist_symbols(self) -> List[str]:
        """读取 SQLite 自选池中合法规范化的股票代码列表（保序去重）。"""
        out: List[str] = []
        seen: set[str] = set()
        for row in self.ctx.app_sqlite.list_watchlist(order_by="added_at"):
            raw = str(row.get("symbol") or "").strip()
            if not raw:
                continue
            try:
                norm = normalize_symbol(raw)
            except ValueError:
                continue
            if norm not in seen:
                seen.add(norm)
                out.append(norm)
        return out

    def _run_optional_burst_funnel(
        self,
        *,
        job_id: str,
        top_n: int,
        offline: bool,
        as_of_date: str | None,
        router: Any,
        resolved_names: Dict[str, str],
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """若开启短线爆发伴生轨，复用本地 Parquet 与按日缓存并行生成 burst_top{n}_candidates.json（异常降级不中断主线）。"""
        cfg = self.ctx.settings
        if not cfg.enable_burst_swing_track:
            return [], {"enabled": False, "status": "disabled", "candidate_count": 0}
        try:
            burst_path = cfg.data_store_dir / f"burst_top{max(1, int(top_n))}_candidates.json"
            burst_report = run_burst_companion_funnel(
                settings=cfg,
                parquet_store=self.ctx.parquet_store,
                adata_client=self.ctx._adata_override,
                router=router,
                stock_names=resolved_names or None,
                top_n=max(1, int(top_n)),
                offline=offline,
                as_of_date=as_of_date,
                export_charts_top_n=0,
                output_json_path=burst_path,
            )
            burst_cands = list(burst_report.get("candidates") or [])
            summary = {
                "enabled": True,
                "status": "ok",
                "candidate_count": len(burst_cands),
                "funnel_stats": burst_report.get("funnel_stats"),
                "output_json": str(burst_path),
            }
            self.update_job(
                job_id,
                log_msg=f"短线爆发并行轨（BURST_SWING）完成：入池 {len(burst_cands)} 只，已落盘 {burst_path.name}",
            )
            return burst_cands, summary
        except Exception as exc:
            logger.warning("后台短线爆发并行产池失败（已降级跳过不影响 V2 主线）: %s", exc)
            return [], {"enabled": True, "status": "error", "error": str(exc), "candidate_count": 0}

    def _build_watchlist_extra_candidates(
        self,
        *,
        candidates: Sequence[Dict[str, Any]],
        ai_top: int,
        as_of_date: str | None,
        offline: bool,
        resolved_names: Dict[str, str] | None = None,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        将 SQLite 自选池与主线候选池合并，构造传给 bridge/pipeline 的 extra_candidates：
        - 命中 Top ai_top：透传重叠条目（selection_source='top_and_watchlist'）让下游合并备注而不重复；
        - 命中 Top 6~20 漏斗：直接复用漏斗完整特征并打标 selection_source='funnel_and_watchlist'；
        - 不在漏斗中：按 dt <= as_of_date 从本地 Parquet 零前视补算四维动量、210日CYQ、czsc多周期缠论与扫雷。
        """
        cfg = self.ctx.settings
        wl_rows = self.ctx.app_sqlite.list_watchlist(order_by="added_at")
        if not wl_rows:
            return [], {
                "watchlist_total": 0,
                "included_count": 0,
                "overlap_top_count": 0,
                "added_from_funnel": 0,
                "added_from_parquet": 0,
                "added_extra_count": 0,
                "skipped": [],
            }

        top_syms = {
            normalize_symbol(str(c["symbol"]))
            for c in list(candidates)[: max(1, int(ai_top))]
            if isinstance(c, dict) and c.get("symbol")
        }
        funnel_by_sym = {
            normalize_symbol(str(c["symbol"])): c
            for c in candidates
            if isinstance(c, dict) and c.get("symbol")
        }
        names_hint = resolved_names or {}
        adata_client = None if offline else self.ctx.build_adata_client()

        extras: List[Dict[str, Any]] = []
        overlap_top_count = 0
        added_from_funnel = 0
        added_from_parquet = 0
        skipped: List[Dict[str, str]] = []

        for row in wl_rows:
            raw_sym = str(row.get("symbol") or "").strip()
            if not raw_sym:
                continue
            try:
                norm_sym = normalize_symbol(raw_sym)
            except ValueError as exc:
                skipped.append({"symbol": raw_sym, "reason": str(exc)})
                continue

            wl_note = str(row.get("note") or "").strip()
            wl_name = str(row.get("name") or names_hint.get(norm_sym) or norm_sym).strip()

            if norm_sym in top_syms:
                overlap_top_count += 1
                extras.append(
                    {
                        "symbol": norm_sym,
                        "name": wl_name,
                        "selection_source": "top_and_watchlist",
                        "watchlist_note": wl_note,
                    }
                )
                continue

            if norm_sym in funnel_by_sym:
                copied = dict(funnel_by_sym[norm_sym])
                copied["selection_source"] = "funnel_and_watchlist"
                copied["watchlist_note"] = wl_note
                if wl_name and wl_name != norm_sym and not copied.get("name"):
                    copied["name"] = wl_name
                extras.append(copied)
                added_from_funnel += 1
                continue

            # 不在当日 Top 20 内：从本地 Parquet 按 dt <= as_of_date 严格零前视现场补算完整特征
            df = self.ctx.parquet_store.query_daily_bars(
                symbols=[norm_sym],
                as_of_date=as_of_date,
                include_turnover_rate=True,
            )
            if df.empty or len(df) < 2:
                skipped.append({"symbol": norm_sym, "reason": "本地 Parquet 缺少有效日线数据"})
                continue

            strategy_ver = str(cfg.strategy_version or "v2_trend").strip().lower()
            eval_out = evaluate_single_stock_factors_with_context(
                norm_sym,
                df,
                settings=cfg,
                parquet_store=self.ctx.parquet_store,
                as_of_date=as_of_date,
                adata_client=adata_client,
                name_hints=(wl_name,),
                scoring_mode=strategy_ver,
            )
            fac = eval_out.eval_result
            wl_name = eval_out.context.stock_name or wl_name
            cz = analyze_multi_period(df, use_weekly_fallback=True)
            if strategy_ver == "v2_trend":
                eff_czsc_score, czsc_v2_tags = compute_v2_czsc_score(cz)
            else:
                eff_czsc_score, czsc_v2_tags = float(cz.czsc_score), []
            final_score = compute_final_aggressive_score(
                momentum_gene_score=fac.momentum_gene_score,
                flow_resonance_score=fac.flow_resonance_score,
                czsc_score=eff_czsc_score,
                cyq_score=fac.cyq.cyq_score,
            )
            fac_dict = eval_out.factors_dict
            v2_qualified = eval_out.v2_trend_qualified
            v2_reject_reasons = eval_out.v2_reject_reasons
            pos_plan = eval_out.position_plan
            mine_summary: Dict[str, Any] = {
                "symbol": norm_sym,
                "status": "skipped_offline" if offline else "unknown",
                "score": None,
                "risk_count": 0,
                "has_high_risk": False,
                "severe_hits": [],
                "risk_items": [],
            }
            if adata_client is not None:
                try:
                    mine_summary = adata_client.get_mine_clearance_summary(norm_sym)
                except Exception as exc:
                    mine_summary["status"] = "unavailable"
                    mine_summary["note"] = str(exc)

            extras.append(
                {
                    "rank": None,
                    "symbol": norm_sym,
                    "name": wl_name,
                    "selection_source": "watchlist_only",
                    "watchlist_note": wl_note,
                    "latest_date": fac.latest_date,
                    "latest_close": fac.latest_close,
                    "pct_chg_1d": fac.pct_chg_1d,
                    "main_concept": fac.main_concept or "非Top15主线",
                    "matched_concepts": fac.matched_concepts or [],
                    "median_amount_20d_yi": round(fac.median_amount_20d / 1e8, 3),
                    "avg_amplitude_20d": fac.avg_amplitude_20d,
                    "avg_turnover_5d": fac.avg_turnover_5d,
                    "latest_turnover": fac.latest_turnover,
                    "bias_ma5_pct": fac.bias_ma5_pct,
                    "rps_5": fac.rps_5,
                    "rps_20": fac.rps_20,
                    "rps_60": fac.rps_60,
                    "dd_from_20h_pct": fac.dd_from_20h_pct,
                    "ma20_up": fac.ma20_up,
                    "bull_ma_aligned": fac.bull_ma_aligned,
                    "strategy_version": strategy_ver,
                    "v2_trend_qualified": v2_qualified,
                    "v2_reject_reasons": v2_reject_reasons,
                    "czsc_v2_tags": czsc_v2_tags,
                    "vol_ratio_5_20": fac.vol_ratio_5_20,
                    "close_strength": fac.close_strength,
                    "main_net_inflow_3d": eval_out.context.main_net_inflow_3d,
                    "main_net_inflow_daily_3d": list(eval_out.context.main_net_inflow_daily_3d or []),
                    "planned_shares": pos_plan.shares,
                    "planned_lots": pos_plan.lots,
                    "capital_utilization_pct": pos_plan.capital_utilization_pct,
                    "low_utilization_warning": pos_plan.low_utilization_warning,
                    "position_plan": pos_plan.model_dump(),
                    "final_score": final_score,
                    "scores": {
                        "momentum_gene_score": fac.momentum_gene_score,
                        "flow_resonance_score": fac.flow_resonance_score,
                        "czsc_score": round(float(eff_czsc_score), 2),
                        "cyq_score": fac.cyq.cyq_score,
                        "stage2_score": fac.stage2_score,
                        "vp_score": fac.vp_score,
                    },
                    "factors": fac_dict,
                    "czsc": cz.to_dict(),
                    "mine_clearance": mine_summary,
                }
            )
            added_from_parquet += 1

        summary = {
            "watchlist_total": len(wl_rows),
            "included_count": overlap_top_count + added_from_funnel + added_from_parquet,
            "overlap_top_count": overlap_top_count,
            "added_from_funnel": added_from_funnel,
            "added_from_parquet": added_from_parquet,
            "added_extra_count": added_from_funnel + added_from_parquet,
            "skipped": skipped,
        }
        return extras, summary

    def start_batch_job(
        self,
        universe: str = "all",
        sample: int | None = None,
        symbols: Sequence[str] | None = None,
        batch_size: int | None = None,
        top_n: int = 20,
        ai_top: int = 5,
        export_charts: int = 3,
        skip_sync: bool = False,
        offline: bool = False,
        as_of_date: str | None = None,
        include_watchlist: bool = True,
        *,
        refresh_market_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        触发后台线程执行「Fuyao 全市场沪深主板同步 → Phase 2 三级漏斗出图 → 导出 pending_ai_pack.json」，
        立即返回 job_id 供前端通过 GET /api/actions/jobs/{job_id} 轮询进度。
        """
        cfg = self.ctx.settings
        policy = UniversePolicy.from_settings(cfg)
        explicit_syms = (
            [normalize_symbol(s) for s in symbols if str(s or "").strip()]
            if symbols
            else None
        )
        eff_universe = (
            "explicit"
            if explicit_syms
            else ("sample" if (sample is not None and int(sample) > 0) or str(universe).lower() == "sample" else "all")
        )

        with self._jobs_lock:
            for existing in self._jobs.values():
                if existing.get("status") in ("queued", "running"):
                    snap = json.loads(json.dumps(existing, ensure_ascii=False))
                    snap["already_running"] = True
                    return snap

            now_sh = datetime.now(TZ_SH)
            job_id = f"batch_{now_sh.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
            job_state: Dict[str, Any] = {
                "job_id": job_id,
                "task_type": "fuyao_batch_export",
                "status": "queued",
                "stage": "排队中",
                "progress_pct": 0,
                "created_at": now_sh.isoformat(timespec="seconds"),
                "updated_at": now_sh.isoformat(timespec="seconds"),
                "finished_at": None,
                "params": {
                    "universe": eff_universe,
                    "universe_scope": policy.describe_scope(),
                    "sample": int(sample) if sample is not None else None,
                    "symbol_count": len(explicit_syms) if explicit_syms else None,
                    "batch_size": int(batch_size or cfg.sync_checkpoint_batch_size),
                    "top_n": int(top_n),
                    "ai_top": int(ai_top),
                    "export_charts": int(export_charts),
                    "skip_sync": bool(skip_sync),
                    "offline": bool(offline),
                    "as_of_date": as_of_date,
                },
                "logs": [
                    f"[{now_sh.strftime('%H:%M:%S')}] 任务已创建（范围：{eff_universe} / {policy.describe_scope()}），准备启动 Fuyao 跑批链路"
                ],
                "result": None,
                "error": None,
                "already_running": False,
            }
            self._jobs[job_id] = job_state

        def _worker() -> None:
            t0 = time.perf_counter()
            self.update_job(job_id, status="running", stage="Step 1/3: Fuyao 增量行情同步", progress_pct=10)
            router, owns_router = self.ctx.build_router()
            fuyao_client, owns_fuyao = self.ctx.build_fuyao_client()
            resolved_names: Dict[str, str] = {}
            try:
                # Step 1: 源头板块/ST 过滤 + 分批落盘增量同步
                if skip_sync or offline:
                    sync_summary: Dict[str, Any] = {
                        "status": "skipped",
                        "reason": "skip_sync" if skip_sync else "offline",
                        "storage_summary": self.ctx.parquet_store.get_storage_summary(),
                    }
                    self.update_job(
                        job_id,
                        progress_pct=40,
                        log_msg=f"跳过在线同步（{sync_summary['reason']}），直接复用本地 Parquet",
                    )
                else:
                    target_syms, filter_stats, resolved_names = resolve_universe_symbols(
                        settings=cfg,
                        router=router,
                        universe=universe,
                        sample_count=sample,
                        explicit_symbols=explicit_syms,
                        policy=policy,
                    )
                    with self._jobs_lock:
                        if job_id in self._jobs:
                            self._jobs[job_id]["params"]["symbol_count"] = len(target_syms)
                    self.update_job(
                        job_id,
                        progress_pct=15,
                        log_msg=(
                            f"源头代码表过滤完成（{policy.describe_scope()}）：目标 {len(target_syms)} 只"
                            + (
                                f"（原始 {filter_stats.get('raw_total')} 只，剔除ST {filter_stats.get('excluded_st_count', 0)} 只）"
                                if eff_universe == "all"
                                else ""
                            )
                            + f"，按每 {int(batch_size or cfg.sync_checkpoint_batch_size)} 只分批落盘同步..."
                        ),
                    )

                    def _on_sync_progress(info: Dict[str, Any]) -> None:
                        total_c = max(1, int(info.get("total_chunks") or 1))
                        idx_c = int(info.get("chunk_index") or 1)
                        pct = 15 + int(round(30.0 * idx_c / total_c))
                        self.update_job(
                            job_id,
                            progress_pct=min(45, pct),
                            log_msg=(
                                f"分批落盘 [{idx_c}/{total_c}]：已处理 {info.get('processed_fetch', 0)}/"
                                f"{info.get('total_fetch', 0)} 只（已跳过最新 {info.get('skipped_up_to_date', 0)} 只，"
                                f"累计写入 {info.get('written_rows_total', 0)} 行，耗时 {info.get('elapsed_sec', 0)}s）"
                            ),
                        )

                    sync_summary = sync_daily_bars_incremental(
                        symbols=target_syms,
                        settings=cfg,
                        router=router,
                        parquet_store=self.ctx.parquet_store,
                        sqlite_store=self.ctx.app_sqlite,
                        end_date=as_of_date or datetime.now(TZ_SH).strftime("%Y-%m-%d"),
                        checkpoint_batch_size=batch_size,
                        progress_callback=_on_sync_progress,
                        universe_filter_stats=filter_stats,
                    )
                    self.ctx.save_last_data_gate(sync_summary)
                    self.update_job(
                        job_id,
                        progress_pct=45,
                        log_msg=(
                            f"同步完成：成功 {sync_summary.get('success_count', 0)}/"
                            f"{sync_summary.get('target_count', len(target_syms))}，"
                            f"已跳过最新 {sync_summary.get('skipped_up_to_date_count', 0)} 只，"
                            f"重拉盘中旧柱 {sync_summary.get('refreshed_intraday_stale_count', 0)} 只，"
                            f"数据源命中 {sync_summary.get('provider_counts', {})}"
                        ),
                    )

                # Step 2: Phase 2 三级漏斗 + czsc 缠论出图
                self.update_job(
                    job_id,
                    stage="Step 2/3: Phase 2 三级漏斗与缠论出图",
                    progress_pct=50,
                    log_msg=f"正在执行 {policy.describe_scope()} 双保险硬过滤 + 量价/210日CYQ/扫雷/czsc缠论共振筛选...",
                )
                top_json_path = cfg.data_store_dir / f"top{int(top_n)}_candidates.json"
                funnel_report = run_screening_funnel(
                    settings=cfg,
                    parquet_store=self.ctx.parquet_store,
                    adata_client=self.ctx._adata_override,
                    router=router,
                    stock_names=resolved_names or None,
                    config=FunnelConfig(
                        final_top_n=max(1, int(top_n)),
                        export_charts_top_n=max(0, int(export_charts)),
                        offline=offline,
                        as_of_date=as_of_date,
                    ),
                    charts_dir=cfg.charts_dir,
                    output_json_path=top_json_path,
                )
                candidates = funnel_report.get("candidates") or []
                effective_date = str(
                    as_of_date
                    or funnel_report.get("market_latest_date")
                    or datetime.now(TZ_SH).strftime("%Y-%m-%d")
                )
                try:
                    self.ctx.rec_repo.save_funnel_top20_snapshot(
                        as_of_date=effective_date,
                        candidates=candidates,
                        is_offline_backfill=bool(offline),
                        preserve_online=bool(offline),
                    )
                except Exception as exc:
                    logger.warning("后台跑批归档 Top 20 历史快照失败，降级忽略: %s", exc)
                try:
                    ml_payload = funnel_report.get("mainline_top15_top10") or {}
                    if isinstance(ml_payload, dict) and ml_payload.get("concepts"):
                        self.ctx.rec_repo.save_hot_concept_top10_snapshot(
                            as_of_date=effective_date,
                            concepts=ml_payload.get("concepts") or [],
                            flat_records=ml_payload.get("flat_records"),
                        )
                except Exception as exc:
                    logger.warning("后台跑批归档主线 Top 15×10 历史快照失败，降级忽略: %s", exc)
                burst_candidates, burst_funnel_summary = self._run_optional_burst_funnel(
                    job_id=job_id,
                    top_n=int(top_n),
                    offline=offline,
                    as_of_date=as_of_date,
                    router=router,
                    resolved_names=resolved_names,
                )
                self.update_job(
                    job_id,
                    progress_pct=78,
                    log_msg=(
                        f"三级漏斗完成：V2 稳健 {len(candidates)} 只 / 爆发短线 {len(burst_candidates)} 只，"
                        f"导出 {len(funnel_report.get('exported_charts') or [])} 张离线缠论图"
                    ),
                )

                # Step 3: 同步大盘体制水位并导出 pending_ai_pack.json（注入 Fuyao 估值快照、异动、自选池与防未来新闻）
                wl_extras: List[Dict[str, Any]] = []
                wl_summary: Dict[str, Any] = {"watchlist_total": 0, "included_count": 0, "added_extra_count": 0, "skipped": []}
                if include_watchlist:
                    wl_extras, wl_summary = self._build_watchlist_extra_candidates(
                        candidates=candidates,
                        ai_top=max(1, int(ai_top)),
                        as_of_date=effective_date,
                        offline=offline,
                        resolved_names=resolved_names,
                    )
                self.update_job(
                    job_id,
                    stage="Step 3/3: 刷新大盘门控并导出 pending_ai_pack.json",
                    progress_pct=82,
                    log_msg=(
                        f"正在校准大盘 MA20 体制水位并导出 Top {int(ai_top)}"
                        + (f" + 自选池额外 {wl_summary.get('added_extra_count', 0)} 只" if include_watchlist else "")
                        + " 待研判数据包..."
                    ),
                )
                regime_snap: Dict[str, Any] | None = None
                if not offline and not as_of_date and refresh_market_fn is not None:
                    try:
                        refreshed_regime = refresh_market_fn(offline=False)
                        if refreshed_regime.get("status") == "ok":
                            regime_snap = refreshed_regime
                    except Exception as exc:
                        logger.warning("后台跑批刷新大盘水位失败，降级忽略: %s", exc)
                pack_res = export_pending_ai_pack(
                    candidates=candidates,
                    settings=cfg,
                    ai_top_n=max(1, int(ai_top)),
                    as_of_date=effective_date,
                    offline=offline,
                    news_aggregator=self.ctx._news_override,
                    parquet_store=self.ctx.parquet_store,
                    fuyao_provider=fuyao_client,
                    market_regime=regime_snap,
                    extra_candidates=wl_extras or None,
                    smart_focus_select=True,
                    burst_candidates=burst_candidates or None,
                )
                try:
                    build_daily_focus_plan(
                        settings=cfg,
                        as_of_date=effective_date,
                        v2_candidates=candidates,
                        burst_candidates=burst_candidates or None,
                        extra_candidates=wl_extras or None,
                        market_regime=regime_snap,
                        repository=self.ctx.rec_repo,
                        app_sqlite=self.ctx.app_sqlite,
                        source="rule_auto",
                        save_to_disk=True,
                    )
                except Exception as exc:
                    logger.debug("跑批后生成规则兜底 daily_focus_plan 跳过: %s", exc)

                elapsed = round(time.perf_counter() - t0, 3)
                final_result = {
                    "effective_trade_date": effective_date,
                    "elapsed_sec": elapsed,
                    "step1_sync": sync_summary,
                    "step2_funnel": {
                        "market_latest_date": funnel_report.get("market_latest_date"),
                        "funnel_stats": funnel_report.get("funnel_stats"),
                        "candidate_count": len(candidates),
                        "exported_charts": funnel_report.get("exported_charts"),
                        "output_json": str(top_json_path),
                    },
                    "step2_burst_funnel": burst_funnel_summary,
                    "watchlist_merge_summary": wl_summary,
                    "step3_bridge_export": pack_res,
                }
                self.update_job(
                    job_id,
                    status="completed",
                    stage="全部完成",
                    progress_pct=100,
                    log_msg=(
                        f"跑批成功（耗时 {elapsed:.2f}s）：已导出 {pack_res.get('candidate_count', 0)} 只标的至 "
                        f"{Path(pack_res['output_path']).name}"
                    ),
                    result=final_result,
                )
            except Exception as exc:
                logger.exception("后台跑批任务 %s 执行失败: %s", job_id, exc)
                self.update_job(
                    job_id,
                    status="failed",
                    stage="执行失败",
                    error=str(exc),
                    log_msg=f"跑批异常中断：{exc}",
                )
            finally:
                if owns_router:
                    router.close()
                if owns_fuyao and fuyao_client is not None:
                    fuyao_client.close()

        thread = threading.Thread(target=_worker, name=f"fq-{job_id}", daemon=True)
        thread.start()
        return self.get_job(job_id) or {"job_id": job_id, "status": "queued"}

    def start_ai_pipeline_job(
        self,
        *,
        ai_top: int = 5,
        mock_llm: bool = False,
        offline: bool = False,
        as_of_date: str | None = None,
        symbols: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        """在后台任务池中异步执行 Phase 3 AI 研判流水线（含新闻截断、UMP 裁决与入库）。"""
        cfg = self.ctx.settings
        if not mock_llm and not cfg.llm_api_key.strip():
            raise ValueError(
                "未配置 LLM_API_KEY，无法调用在线大模型；请勾选「Mock 演练」测试链路，或使用下方 Bridge 导入外部研判。"
            )

        explicit_syms = (
            [normalize_symbol(s) for s in symbols if str(s or "").strip()]
            if symbols
            else None
        )
        eff_as_of = (as_of_date or "").strip() or None

        with self._jobs_lock:
            for existing in self._jobs.values():
                if existing.get("status") in ("queued", "running"):
                    snap = json.loads(json.dumps(existing, ensure_ascii=False))
                    snap["already_running"] = True
                    return snap

            now_sh = datetime.now(TZ_SH)
            job_id = f"ai_{now_sh.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
            job_state: Dict[str, Any] = {
                "job_id": job_id,
                "task_type": "ai_decision_pipeline",
                "status": "queued",
                "stage": "排队中",
                "progress_pct": 0,
                "created_at": now_sh.isoformat(timespec="seconds"),
                "updated_at": now_sh.isoformat(timespec="seconds"),
                "finished_at": None,
                "params": {
                    "ai_top": int(ai_top),
                    "mock_llm": bool(mock_llm),
                    "offline": bool(offline),
                    "as_of_date": eff_as_of,
                    "symbols": explicit_syms,
                },
                "logs": [
                    f"[{now_sh.strftime('%H:%M:%S')}] AI 研判任务已创建（Top {int(ai_top)}，mode={'Mock演练' if mock_llm else cfg.llm_model}）"
                ],
                "result": None,
                "error": None,
                "already_running": False,
            }
            self._jobs[job_id] = job_state

        def _worker() -> None:
            t0 = time.perf_counter()
            self.update_job(
                job_id,
                status="running",
                stage="Step 1/2: 加载候选池与新闻并调用模型研判",
                progress_pct=20,
                log_msg="正在读取 Top 候选池、防未来函数截断新闻并执行 Phase 3 AI 研判与 UMP 陷阱裁决...",
            )
            fuyao_client, owns_fuyao = (None, False) if offline else self.ctx.build_fuyao_client()
            try:
                top_json = cfg.data_store_dir / "top20_candidates.json"
                cand_json_arg = top_json if (top_json.exists() and not eff_as_of) else None
                out_json = cfg.data_store_dir / "ai_decisions.json"
                report = run_ai_decision_pipeline(
                    candidates_json_path=cand_json_arg,
                    settings=cfg,
                    config=AIPipelineConfig(
                        ai_top_n=max(1, int(ai_top)),
                        mock_llm=bool(mock_llm),
                        offline=bool(offline),
                        as_of_date=eff_as_of,
                        save_to_db=True,
                        news_max_items=cfg.news_max_items,
                        news_timeout_sec=cfg.news_timeout_sec,
                        symbols=explicit_syms,
                    ),
                    news_aggregator=self.ctx._news_override,
                    repository=self.ctx.rec_repo,
                    parquet_store=self.ctx.parquet_store,
                    fuyao_provider=fuyao_client,
                    output_json_path=out_json,
                )
                elapsed = round(time.perf_counter() - t0, 3)
                summary_result = {
                    "run_id": report.get("run_id"),
                    "as_of_date": report.get("as_of_date"),
                    "model_name": report.get("model_name"),
                    "is_mock": report.get("is_mock"),
                    "evaluated_count": report.get("evaluated_count", 0),
                    "ump_summary": report.get("ump_summary") or {},
                    "final_rating_summary": report.get("final_rating_summary") or {},
                    "elapsed_sec": elapsed,
                }
                self.update_job(
                    job_id,
                    status="completed",
                    stage="AI 研判与 UMP 入库完成",
                    progress_pct=100,
                    log_msg=(
                        f"AI 研判完成（耗时 {elapsed:.2f}s）：共研判 {summary_result['evaluated_count']} 只，"
                        f"UMP={summary_result['ump_summary']}，评级={summary_result['final_rating_summary']}"
                    ),
                    result=summary_result,
                )
            except Exception as exc:
                logger.exception("后台 AI 研判任务 %s 执行失败: %s", job_id, exc)
                self.update_job(
                    job_id,
                    status="failed",
                    stage="执行失败",
                    error=str(exc),
                    log_msg=f"AI 研判异常中断：{exc}",
                )
            finally:
                if owns_fuyao and fuyao_client is not None:
                    fuyao_client.close()

        thread = threading.Thread(target=_worker, name=f"fq-{job_id}", daemon=True)
        thread.start()
        return self.get_job(job_id) or {"job_id": job_id, "status": "queued"}

    def start_postmarket_job(
        self,
        *,
        mode: str = "bridge_export",
        universe: str = "all",
        sample: int | None = None,
        symbols: Sequence[str] | None = None,
        batch_size: int | None = None,
        top_n: int = 20,
        ai_top: int = 5,
        export_charts: int = 3,
        skip_sync: bool = False,
        offline: bool = False,
        as_of_date: str | None = None,
        scan_limit_up: bool = True,
        ignore_data_gate: bool = False,
        mock_llm: bool = False,
        include_watchlist: bool = True,
        refresh_market_fn: Callable[..., Dict[str, Any]] | None = None,
        scan_limit_up_fn: Callable[..., Dict[str, Any]] | None = None,
        ensure_chart_fn: Callable[..., Path] | None = None,
        evaluate_backtest_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        双模盘后一站式编排后台任务，严格按因果顺序串行执行：
        Step 1 行情同步 → Step 1B 全市场覆盖率数据门禁 → Step 2A Phase 2 三级漏斗与出图 →
        Step 2B 刷新五大宽基大盘水位 → Step 2C 独立打板观察雷达扫描与回测反哺 UMP →
        Step 3 双模分流（bridge_export 导出待研判包与指令 / api_full 执行 AI + 刷新图 + 离线回测）。
        """
        cfg = self.ctx.settings
        eff_mode = str(mode or "bridge_export").strip().lower()
        if eff_mode not in ("bridge_export", "api_full"):
            raise ValueError(f"不支持的盘后编排模式：{mode}（仅支持 bridge_export 或 api_full）")
        if eff_mode == "api_full" and not mock_llm and not cfg.llm_api_key.strip():
            raise ValueError(
                "模式 A（API 全自动）未配置 LLM_API_KEY，无法调用在线大模型；"
                "请配置 Key、勾选「Mock 演练」，或切换至模式 B（Antigravity 零 API 桥接）。"
            )

        policy = UniversePolicy.from_settings(cfg)
        explicit_syms = (
            [normalize_symbol(s) for s in symbols if str(s or "").strip()]
            if symbols
            else None
        )
        raw_uni = str(universe or "all").strip().lower()
        if raw_uni == "explicit" and not explicit_syms:
            raise ValueError("universe='explicit' 时必须提供至少一个有效股票代码。")
        eff_universe = (
            "explicit"
            if explicit_syms
            else ("sample" if (sample is not None and int(sample) > 0) or raw_uni == "sample" else "all")
        )
        eff_as_of = (as_of_date or "").strip() or None

        with self._jobs_lock:
            for existing in self._jobs.values():
                if existing.get("status") in ("queued", "running"):
                    snap = json.loads(json.dumps(existing, ensure_ascii=False))
                    snap["already_running"] = True
                    return snap

            now_sh = datetime.now(TZ_SH)
            job_id = f"postmarket_{now_sh.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}"
            mode_label = "模式B·桥接导出" if eff_mode == "bridge_export" else (
                "模式A·API全自动(Mock)" if mock_llm else "模式A·API全自动"
            )
            job_state: Dict[str, Any] = {
                "job_id": job_id,
                "task_type": f"postmarket_{eff_mode}",
                "status": "queued",
                "stage": "排队中",
                "progress_pct": 0,
                "created_at": now_sh.isoformat(timespec="seconds"),
                "updated_at": now_sh.isoformat(timespec="seconds"),
                "finished_at": None,
                "params": {
                    "mode": eff_mode,
                    "universe": eff_universe,
                    "universe_scope": policy.describe_scope(),
                    "sample": int(sample) if sample is not None else None,
                    "symbol_count": len(explicit_syms) if explicit_syms else None,
                    "batch_size": int(batch_size or cfg.sync_checkpoint_batch_size),
                    "top_n": int(top_n),
                    "ai_top": int(ai_top),
                    "export_charts": int(export_charts),
                    "skip_sync": bool(skip_sync),
                    "offline": bool(offline),
                    "as_of_date": eff_as_of,
                    "scan_limit_up": bool(scan_limit_up),
                    "ignore_data_gate": bool(ignore_data_gate),
                    "mock_llm": bool(mock_llm),
                    "include_watchlist": bool(include_watchlist),
                },
                "logs": [
                    f"[{now_sh.strftime('%H:%M:%S')}] 盘后编排任务已创建（{mode_label}，范围={eff_universe}，打板雷达={'开' if scan_limit_up else '关'}，纳入自选={'开' if include_watchlist else '关'}）"
                ],
                "result": None,
                "error": None,
                "already_running": False,
            }
            self._jobs[job_id] = job_state

        def _worker() -> None:
            t0 = time.perf_counter()
            self.update_job(job_id, status="running", stage="Step 1: 行情增量同步", progress_pct=8)
            router, owns_router = self.ctx.build_router()
            fuyao_client, owns_fuyao = self.ctx.build_fuyao_client()
            resolved_names: Dict[str, str] = {}
            try:
                # Step 1: 行情增量同步（skip_sync 或 offline 跳过；在线同步完成后落盘数据门禁快照）
                if skip_sync or offline:
                    sync_summary: Dict[str, Any] = {
                        "status": "skipped",
                        "reason": "skip_sync" if skip_sync else "offline",
                        "storage_summary": self.ctx.parquet_store.get_storage_summary(),
                    }
                    self.update_job(
                        job_id,
                        progress_pct=32,
                        log_msg=f"Step 1 已跳过在线同步（{sync_summary['reason']}），直接复用本地 Parquet",
                    )
                else:
                    target_syms, filter_stats, resolved_names = resolve_universe_symbols(
                        settings=cfg,
                        router=router,
                        universe="all" if eff_universe == "explicit" else eff_universe,
                        sample_count=sample,
                        explicit_symbols=explicit_syms,
                        policy=policy,
                    )
                    wl_sync_added = 0
                    if include_watchlist:
                        existing_set = set(target_syms)
                        for wsym in self._list_watchlist_symbols():
                            if wsym not in existing_set:
                                target_syms.append(wsym)
                                existing_set.add(wsym)
                                wl_sync_added += 1
                    with self._jobs_lock:
                        if job_id in self._jobs:
                            self._jobs[job_id]["params"]["symbol_count"] = len(target_syms)
                    self.update_job(
                        job_id,
                        progress_pct=14,
                        log_msg=(
                            f"Step 1 目标股票池解析完成：{len(target_syms)} 只（{eff_universe} / {policy.describe_scope()}"
                            + (f"，含补并自选 {wl_sync_added} 只" if wl_sync_added > 0 else "")
                            + "）"
                        ),
                    )

                    def _on_sync_progress(info: Dict[str, Any]) -> None:
                        total_c = max(1, int(info.get("total_chunks") or 1))
                        idx_c = int(info.get("chunk_index") or 1)
                        pct = 14 + int(round(20.0 * idx_c / total_c))
                        self.update_job(
                            job_id,
                            progress_pct=min(34, pct),
                            log_msg=(
                                f"分批落盘 [{idx_c}/{total_c}]：已处理 {info.get('processed_fetch', 0)}/"
                                f"{info.get('total_fetch', 0)} 只，累计写入 {info.get('written_rows_total', 0)} 行"
                            ),
                        )

                    sync_summary = sync_daily_bars_incremental(
                        symbols=target_syms,
                        settings=cfg,
                        router=router,
                        parquet_store=self.ctx.parquet_store,
                        sqlite_store=self.ctx.app_sqlite,
                        end_date=eff_as_of or datetime.now(TZ_SH).strftime("%Y-%m-%d"),
                        checkpoint_batch_size=batch_size,
                        progress_callback=_on_sync_progress,
                        universe_filter_stats=filter_stats,
                    )
                    self.ctx.save_last_data_gate(sync_summary)
                    self.update_job(
                        job_id,
                        progress_pct=35,
                        log_msg=(
                            f"Step 1 同步完成：成功 {sync_summary.get('success_count', 0)}/"
                            f"{sync_summary.get('target_count', len(target_syms))}，"
                            f"跳过最新 {sync_summary.get('skipped_up_to_date_count', 0)} 只，"
                            f"重拉盘中旧柱 {sync_summary.get('refreshed_intraday_stale_count', 0)} 只，"
                            f"数据门禁={sync_summary.get('data_gate_status', 'UNKNOWN')}"
                        ),
                    )

                # Step 1B: 全市场覆盖率数据门禁检查
                if sync_summary.get("data_gate_status") == "BLOCKED" and not ignore_data_gate:
                    elapsed = round(time.perf_counter() - t0, 3)
                    reason = str(sync_summary.get("data_gate_reason") or "全市场覆盖率低于门禁阈值，已阻断后续流程")
                    blocked_result: Dict[str, Any] = {
                        "status": "blocked_by_data_gate",
                        "mode": eff_mode,
                        "ignore_data_gate": False,
                        "data_gate_status": "BLOCKED",
                        "data_gate_reason": reason,
                        "latest_coverage_ratio": sync_summary.get("latest_coverage_ratio"),
                        "latest_trade_date": sync_summary.get("latest_trade_date"),
                        "elapsed_sec": elapsed,
                        "step1_sync": sync_summary,
                    }
                    self.update_job(
                        job_id,
                        status="blocked",
                        stage="data_gate_blocked",
                        progress_pct=35,
                        log_msg=f"Step 1B 数据门禁阻断：{reason}",
                        result=blocked_result,
                    )
                    return

                if sync_summary.get("data_gate_status") == "BLOCKED" and ignore_data_gate:
                    self.update_job(
                        job_id,
                        log_msg="Step 1B 检测到数据门禁为 BLOCKED，因已显式勾选「忽略数据门禁」，继续执行后续流程",
                    )

                # Step 2A: Phase 2 三级漏斗与离线缠论出图
                self.update_job(
                    job_id,
                    stage="Step 2A: Phase 2 三级漏斗与缠论出图",
                    progress_pct=42,
                    log_msg="正在执行主板高弹性三级漏斗筛选并导出离线缠论复盘图...",
                )
                top_json_path = cfg.data_store_dir / f"top{int(top_n)}_candidates.json"
                funnel_report = run_screening_funnel(
                    settings=cfg,
                    parquet_store=self.ctx.parquet_store,
                    adata_client=self.ctx._adata_override,
                    router=router,
                    stock_names=resolved_names or None,
                    config=FunnelConfig(
                        final_top_n=max(1, int(top_n)),
                        export_charts_top_n=max(0, int(export_charts)),
                        offline=offline,
                        as_of_date=eff_as_of,
                    ),
                    charts_dir=cfg.charts_dir,
                    output_json_path=top_json_path,
                )
                candidates = funnel_report.get("candidates") or []
                effective_date = str(
                    eff_as_of
                    or funnel_report.get("market_latest_date")
                    or datetime.now(TZ_SH).strftime("%Y-%m-%d")
                )
                try:
                    self.ctx.rec_repo.save_funnel_top20_snapshot(
                        as_of_date=effective_date,
                        candidates=candidates,
                        is_offline_backfill=bool(offline),
                        preserve_online=bool(offline),
                    )
                except Exception as exc:
                    logger.warning("盘后一站式编排归档 Top 20 历史快照失败，降级忽略: %s", exc)
                try:
                    ml_payload = funnel_report.get("mainline_top15_top10") or {}
                    if isinstance(ml_payload, dict) and ml_payload.get("concepts"):
                        self.ctx.rec_repo.save_hot_concept_top10_snapshot(
                            as_of_date=effective_date,
                            concepts=ml_payload.get("concepts") or [],
                            flat_records=ml_payload.get("flat_records"),
                        )
                except Exception as exc:
                    logger.warning("盘后一站式编排归档主线 Top 15×10 历史快照失败，降级忽略: %s", exc)
                burst_candidates, burst_funnel_summary = self._run_optional_burst_funnel(
                    job_id=job_id,
                    top_n=int(top_n),
                    offline=offline,
                    as_of_date=eff_as_of,
                    router=router,
                    resolved_names=resolved_names,
                )
                self.update_job(
                    job_id,
                    progress_pct=62,
                    log_msg=(
                        f"Step 2A 双轨漏斗完成（交易日 {effective_date}）：V2 稳健 {len(candidates)} 只 / "
                        f"爆发短线 {len(burst_candidates)} 只，导出 {len(funnel_report.get('exported_charts') or [])} 张缠论图"
                    ),
                )

                # Step 2B: 刷新五大宽基大盘水位（离线或历史 as_of_date 安全读本地缓存）
                self.update_job(
                    job_id,
                    stage="Step 2B: 校准五大宽基大盘水位",
                    progress_pct=67,
                    log_msg="正在校准五大宽基 MA20 体制门控水位...",
                )
                regime_snap: Dict[str, Any] | None = None
                if not offline and not eff_as_of and refresh_market_fn is not None:
                    try:
                        refreshed_regime = refresh_market_fn(offline=False)
                        if refreshed_regime.get("status") == "ok" and int(refreshed_regime.get("valid_indices") or 0) > 0:
                            regime_snap = refreshed_regime
                    except Exception as exc:
                        logger.warning("盘后编排在线刷新大盘水位失败，回退本地安全加载: %s", exc)
                        self.update_job(job_id, log_msg=f"Step 2B 在线刷新大盘水位失败（已降级读本地缓存）：{exc}")
                if regime_snap is None:
                    regime_snap = load_safe_market_regime(
                        data_store_dir=cfg.data_store_dir,
                        as_of_date=effective_date,
                        benchmark_store=self.ctx.bench_store,
                        min_valid_indices=2,
                    )

                # Step 2C: 独立打板观察雷达扫描落盘与胜率自证回测（失败降级不中断主流程）
                limit_up_summary: Dict[str, Any]
                if not scan_limit_up:
                    limit_up_summary = {"status": "skipped", "reason": "disabled"}
                elif offline:
                    limit_up_summary = {"status": "skipped", "reason": "offline"}
                    self.update_job(job_id, progress_pct=74, log_msg="Step 2C 纯离线模式跳过打板观察雷达扫描")
                elif scan_limit_up_fn is None:
                    limit_up_summary = {"status": "skipped", "reason": "no_scanner"}
                else:
                    self.update_job(
                        job_id,
                        stage="Step 2C: 独立打板观察雷达扫描与自证回测",
                        progress_pct=74,
                        log_msg=f"正在扫描 {effective_date} 沪深主板涨停池并刷新打板胜率自证回测（反哺同日 UMP）...",
                    )
                    try:
                        scan_res = scan_limit_up_fn(trade_date=effective_date)
                        lu_bt = evaluate_limit_up_signals(
                            repository=self.ctx.rec_repo,
                            parquet_store=self.ctx.parquet_store,
                            settings=cfg,
                            save_evals=True,
                        )
                        limit_up_summary = {
                            "status": "ok",
                            "trade_date": scan_res.get("trade_date"),
                            "gold_count": scan_res.get("gold_count"),
                            "vetoed_count": scan_res.get("vetoed_count"),
                            "saved_signals_count": scan_res.get("saved_signals_count"),
                            "backtest_signal_count": lu_bt.get("signal_count"),
                        }
                        self.update_job(
                            job_id,
                            log_msg=(
                                f"Step 2C 打板雷达完成：黄金模型 {scan_res.get('gold_count', 0)} 只，"
                                f"雷区淘汰 {scan_res.get('vetoed_count', 0)} 只，历史自证信号 {lu_bt.get('signal_count', 0)} 条"
                            ),
                        )
                    except Exception as exc:
                        logger.warning("盘后编排 Step 2C 打板雷达失败（已安全降级不中断主流程）: %s", exc)
                        limit_up_summary = {"status": "error", "error": str(exc)}
                        self.update_job(job_id, log_msg=f"Step 2C 打板雷达异常已降级忽略：{exc}")

                # Step 3 前置：按开关将我的自选池标的合并去重并补算完整特征（零未来函数截断）
                wl_extras: List[Dict[str, Any]] = []
                wl_summary: Dict[str, Any] = {
                    "enabled": bool(include_watchlist),
                    "watchlist_total": 0,
                    "included_count": 0,
                    "overlap_top_count": 0,
                    "added_from_funnel": 0,
                    "added_from_parquet": 0,
                    "added_extra_count": 0,
                    "skipped": [],
                }
                if include_watchlist:
                    wl_extras, raw_wl_sum = self._build_watchlist_extra_candidates(
                        candidates=candidates,
                        ai_top=max(1, int(ai_top)),
                        as_of_date=effective_date,
                        offline=offline,
                        resolved_names=resolved_names,
                    )
                    wl_summary = {"enabled": True, **raw_wl_sum}
                    if wl_summary["watchlist_total"] > 0:
                        skip_part = (
                            f"，跳过无数据 {len(wl_summary['skipped'])} 只"
                            if wl_summary.get("skipped")
                            else ""
                        )
                        self.update_job(
                            job_id,
                            log_msg=(
                                f"已合并自选池：共 {wl_summary['watchlist_total']} 只"
                                f"（与Top{int(ai_top)}重叠 {wl_summary['overlap_top_count']} 只，"
                                f"漏斗复用 {wl_summary['added_from_funnel']} 只，"
                                f"本地Parquet补算 {wl_summary['added_from_parquet']} 只{skip_part}）"
                            ),
                        )

                # Step 3: 双模分流（模式 B 导出待研判包 / 模式 A 执行 AI + 刷新图 + 离线回测）
                if eff_mode == "bridge_export":
                    self.update_job(
                        job_id,
                        stage="Step 3: 导出 pending_ai_pack.json 与 Antigravity 核查指令",
                        progress_pct=86,
                        log_msg=(
                            f"模式 B：正在导出 Top {int(ai_top)}"
                            + (f" + 自选额外 {wl_summary['added_extra_count']} 只" if include_watchlist and wl_summary["added_extra_count"] > 0 else "")
                            + " 待研判数据包并生成核查指令..."
                        ),
                    )
                    pack_res = export_pending_ai_pack(
                        candidates=candidates,
                        settings=cfg,
                        ai_top_n=max(1, int(ai_top)),
                        as_of_date=effective_date,
                        offline=offline,
                        news_aggregator=self.ctx._news_override,
                        parquet_store=self.ctx.parquet_store,
                        fuyao_provider=fuyao_client,
                        market_regime=regime_snap,
                        extra_candidates=wl_extras or None,
                        smart_focus_select=True,
                        burst_candidates=burst_candidates or None,
                    )
                    try:
                        build_daily_focus_plan(
                            settings=cfg,
                            as_of_date=effective_date,
                            v2_candidates=candidates,
                            burst_candidates=burst_candidates or None,
                            extra_candidates=wl_extras or None,
                            market_regime=regime_snap,
                            repository=self.ctx.rec_repo,
                            app_sqlite=self.ctx.app_sqlite,
                            source="rule_auto",
                            save_to_disk=True,
                        )
                    except Exception as exc:
                        logger.debug("模式 B 导出后刷新兜底 daily_focus_plan 跳过: %s", exc)
                    prompt_text = build_antigravity_prompt(
                        pack_path=pack_res.get("output_path") or (cfg.data_store_dir / DEFAULT_PENDING_PACK_NAME),
                        as_of_date=effective_date,
                        candidate_count=int(pack_res.get("candidate_count") or 0),
                        top_n_count=pack_res.get("top_n_count"),
                        watchlist_added_count=int(pack_res.get("watchlist_added_count") or 0),
                        watchlist_symbols=pack_res.get("watchlist_symbols") or [],
                    )
                    elapsed = round(time.perf_counter() - t0, 3)
                    final_result: Dict[str, Any] = {
                        "mode": eff_mode,
                        "effective_trade_date": effective_date,
                        "elapsed_sec": elapsed,
                        "data_gate_status": sync_summary.get("data_gate_status", "SKIPPED"),
                        "step1_sync": sync_summary,
                        "step2_funnel": {
                            "market_latest_date": funnel_report.get("market_latest_date"),
                            "funnel_stats": funnel_report.get("funnel_stats"),
                            "candidate_count": len(candidates),
                            "exported_charts": funnel_report.get("exported_charts"),
                            "output_json": str(top_json_path),
                        },
                        "step2_burst_funnel": burst_funnel_summary,
                        "market_regime": regime_snap,
                        "step2c_limit_up_radar": limit_up_summary,
                        "watchlist_merge_summary": wl_summary,
                        "step3_bridge_export": pack_res,
                        "antigravity_prompt": prompt_text,
                    }
                    self.update_job(
                        job_id,
                        status="completed",
                        stage="模式 B 导出完成（请复制指令给 Antigravity）",
                        progress_pct=100,
                        log_msg=(
                            f"模式 B 盘后导出完成（耗时 {elapsed:.2f}s）：已导出 {pack_res.get('candidate_count', 0)} 只标的"
                            + (
                                f"（含主线 Top {pack_res.get('top_n_count', 0)} + 自选额外 {pack_res.get('watchlist_added_count', 0)} 只）"
                                if int(pack_res.get("watchlist_added_count") or 0) > 0
                                else ""
                            )
                            + "，请点击 Step 2 复制核查指令交由 Antigravity 生成 antigravity_decisions.json"
                        ),
                        result=final_result,
                    )
                    return

                # 模式 A（api_full）：执行 Phase 3 AI 决策流水线 → 刷新离线缠论图 → 离线刷新回测
                self.update_job(
                    job_id,
                    stage="Step 3A: 执行 Phase 3 AI 研判与 UMP 裁决",
                    progress_pct=82,
                    log_msg=(
                        f"模式 A：正在执行 Top {int(ai_top)}"
                        + (f" + 自选额外 {wl_summary['added_extra_count']} 只" if include_watchlist and wl_summary["added_extra_count"] > 0 else "")
                        + f" AI 研判与 UMP 短线陷阱裁决（mock_llm={bool(mock_llm)}）..."
                    ),
                )
                ai_json_path = cfg.data_store_dir / "ai_decisions.json"
                ai_report = run_ai_decision_pipeline(
                    candidates=candidates,
                    settings=cfg,
                    config=AIPipelineConfig(
                        ai_top_n=max(1, int(ai_top)),
                        mock_llm=bool(mock_llm),
                        offline=bool(offline),
                        as_of_date=effective_date,
                        save_to_db=True,
                        news_max_items=cfg.news_max_items,
                        news_timeout_sec=cfg.news_timeout_sec,
                        market_regime=regime_snap,
                    ),
                    news_aggregator=self.ctx._news_override,
                    repository=self.ctx.rec_repo,
                    parquet_store=self.ctx.parquet_store,
                    fuyao_provider=fuyao_client,
                    output_json_path=ai_json_path,
                    extra_candidates=wl_extras or None,
                    burst_candidates=burst_candidates or None,
                )

                self.update_job(
                    job_id,
                    stage="Step 3B: 为 AI 产出标的刷新离线缠论图",
                    progress_pct=90,
                    log_msg="正在为 AI 决策标的重建带最新 T+1 价位线的离线缠论图...",
                )
                refreshed_charts: List[str] = []
                if ensure_chart_fn is not None:
                    for dec in ai_report.get("decisions") or []:
                        sym = str(dec.get("symbol") or "").strip()
                        dec_dt = str(dec.get("as_of_date") or effective_date).strip() or None
                        if not sym:
                            continue
                        try:
                            c_path = ensure_chart_fn(sym, as_of_date=dec_dt, force_rebuild=True)
                            refreshed_charts.append(str(c_path))
                        except Exception as exc:
                            logger.warning("模式 A 刷新 %s 离线缠论图失败（已跳过）: %s", sym, exc)

                self.update_job(
                    job_id,
                    stage="Step 3C: 离线刷新双轨扣费回测",
                    progress_pct=95,
                    log_msg="正在纯离线刷新短线 T+1/2/3/5、Hybrid 主升与单槽位资金曲线回测...",
                )
                active_eval_bt = evaluate_backtest_fn or evaluate_recommendations
                bt_report = active_eval_bt(
                    repository=self.ctx.rec_repo,
                    parquet_store=self.ctx.parquet_store,
                    benchmark_store=self.ctx.bench_store,
                    settings=cfg,
                    entry_mode=cfg.backtest_entry_mode,
                    include_mock=True,
                    sync_benchmark=False,
                    offline=True,
                    save_evals=True,
                )
                try:
                    build_daily_focus_plan(
                        settings=cfg,
                        as_of_date=effective_date,
                        v2_candidates=candidates,
                        burst_candidates=burst_candidates or None,
                        extra_candidates=wl_extras or None,
                        ai_decisions=ai_report.get("decisions") or None,
                        market_regime=regime_snap,
                        repository=self.ctx.rec_repo,
                        app_sqlite=self.ctx.app_sqlite,
                        source="llm_auto",
                        model_name=str(ai_report.get("model_name") or "llm_auto"),
                        save_to_disk=True,
                    )
                except Exception as exc:
                    logger.debug("模式 A 完成后自动刷新 daily_focus_plan 跳过: %s", exc)

                elapsed = round(time.perf_counter() - t0, 3)
                final_result = {
                    "mode": eff_mode,
                    "effective_trade_date": effective_date,
                    "elapsed_sec": elapsed,
                    "data_gate_status": sync_summary.get("data_gate_status", "SKIPPED"),
                    "step1_sync": sync_summary,
                    "step2_funnel": {
                        "market_latest_date": funnel_report.get("market_latest_date"),
                        "funnel_stats": funnel_report.get("funnel_stats"),
                        "candidate_count": len(candidates),
                        "exported_charts": funnel_report.get("exported_charts"),
                        "output_json": str(top_json_path),
                    },
                    "step2_burst_funnel": burst_funnel_summary,
                    "market_regime": regime_snap,
                    "step2c_limit_up_radar": limit_up_summary,
                    "watchlist_merge_summary": wl_summary,
                    "step3_ai": {
                        "run_id": ai_report.get("run_id"),
                        "as_of_date": ai_report.get("as_of_date"),
                        "model_name": ai_report.get("model_name"),
                        "is_mock": ai_report.get("is_mock"),
                        "evaluated_count": ai_report.get("evaluated_count", 0),
                        "saved_db_count": ai_report.get("saved_db_count", 0),
                        "ump_summary": ai_report.get("ump_summary") or {},
                        "final_rating_summary": ai_report.get("final_rating_summary") or {},
                        "output_json": str(ai_json_path),
                    },
                    "refreshed_charts": refreshed_charts,
                    "step3_backtest": {
                        "entry_mode": bt_report.get("entry_mode"),
                        "recommendation_count": bt_report.get("recommendation_count"),
                        "by_horizon": bt_report.get("by_horizon"),
                        "by_trend_ride": bt_report.get("by_trend_ride"),
                        "portfolio_curve": bt_report.get("portfolio_curve"),
                    },
                }
                self.update_job(
                    job_id,
                    status="completed",
                    stage="模式 A 全自动闭环完成",
                    progress_pct=100,
                    log_msg=(
                        f"模式 A 盘后闭环完成（耗时 {elapsed:.2f}s）：AI 研判 {ai_report.get('evaluated_count', 0)} 只，"
                        f"刷新缠论图 {len(refreshed_charts)} 张，已离线更新双轨回测"
                    ),
                    result=final_result,
                )
            except Exception as exc:
                logger.exception("双模盘后编排任务 %s 执行失败: %s", job_id, exc)
                self.update_job(
                    job_id,
                    status="failed",
                    stage="执行失败",
                    error=str(exc),
                    log_msg=f"盘后编排异常中断：{exc}",
                )
            finally:
                if owns_router:
                    router.close()
                if owns_fuyao and fuyao_client is not None:
                    fuyao_client.close()

        thread = threading.Thread(target=_worker, name=f"fq-{job_id}", daemon=True)
        thread.start()
        return self.get_job(job_id) or {"job_id": job_id, "status": "queued"}
