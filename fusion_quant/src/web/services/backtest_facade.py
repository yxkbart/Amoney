"""Bridge 零 API 桥接导入与短线/Hybrid 双轨扣费回测门面子服务。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from src.ai_agent.bridge import (
    DEFAULT_ANTIGRAVITY_MODEL,
    DEFAULT_IMPORT_DECISIONS_NAME,
    DEFAULT_PENDING_PACK_NAME,
    import_antigravity_decisions,
)
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.limit_up_evaluator import (
    DEFAULT_LIMIT_UP_HORIZONS,
    evaluate_limit_up_signals,
)
from src.backtest.mainline_evaluator import evaluate_mainline_top10
from src.backtest.top20_evaluator import (
    backfill_funnel_top20_history,
    evaluate_funnel_top20,
)

from .context import ServiceContext

logger = logging.getLogger(__name__)


class BacktestFacade:
    """负责 Bridge 待研判包查看、外部决策导入联调及短线/Hybrid 双轨扣费回测查询。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def get_pending_ai_pack(self, include_raw: bool = True) -> Dict[str, Any]:
        """读取 data_store/pending_ai_pack.json 摘要与内容，供控制台查看与复制。"""
        pack_path = self.ctx.settings.data_store_dir / DEFAULT_PENDING_PACK_NAME
        if not pack_path.exists():
            return {
                "exists": False,
                "file": pack_path.name,
                "path": str(pack_path),
                "message": "尚未生成 pending_ai_pack.json，请先执行一次跑批导出待研判包。",
                "items_summary": [],
                "pack": None,
            }
        data = self.ctx.read_json_if_exists(pack_path)
        items = data.get("items") or []
        items_summary = [
            {
                "rank": it.get("rank"),
                "symbol": it.get("symbol"),
                "name": it.get("name"),
                "strategy_track": it.get("strategy_track", "v2_trend"),
                "prompt_version": it.get("prompt_version"),
                "selection_source": it.get("selection_source", "top_n"),
                "watchlist_note": it.get("watchlist_note", ""),
                "as_of_date": it.get("as_of_date"),
                "latest_close": it.get("latest_close"),
                "main_concept": it.get("main_concept"),
                "final_score": it.get("final_score"),
                "pe_ttm": (it.get("valuation") or {}).get("pe_ttm"),
                "pb_mrq": (it.get("valuation") or {}).get("pb_mrq"),
                "financial_report": (it.get("financial") or {}).get("report"),
                "roe_deduct_pct": (it.get("financial") or {}).get("roe_deduct_pct"),
                "net_profit_yoy_pct": (it.get("financial") or {}).get("net_profit_yoy_pct"),
                "financial_is_loss": (it.get("financial") or {}).get("is_loss"),
                "news_count": len((it.get("news") or {}).get("items") or []),
            }
            for it in items
            if isinstance(it, dict)
        ]
        return {
            "exists": True,
            "file": pack_path.name,
            "path": str(pack_path),
            "pack_id": data.get("pack_id"),
            "as_of_date": data.get("as_of_date"),
            "generated_at": data.get("generated_at"),
            "prompt_version": data.get("prompt_version"),
            "prompt_hash": data.get("prompt_hash"),
            "top_n_count": data.get("top_n_count"),
            "watchlist_added_count": int(data.get("watchlist_added_count") or 0),
            "watchlist_overlap_count": int(data.get("watchlist_overlap_count") or 0),
            "watchlist_symbols": list(data.get("watchlist_symbols") or []),
            "candidate_count": len(items_summary),
            "items_summary": items_summary,
            "pack": data if include_raw else None,
        }

    def import_bridge_decisions(
        self,
        *,
        decisions_payload: Any = None,
        decisions_json: Optional[str] = None,
        use_local_file: bool = False,
        model_name: str = DEFAULT_ANTIGRAVITY_MODEL,
        run_backtest: bool = True,
        strict: bool = True,
        import_fn: Callable[..., Dict[str, Any]] | None = None,
        ensure_chart_fn: Callable[..., Path] | None = None,
    ) -> Dict[str, Any]:
        """
        将外部 AI 决策 JSON 导入系统：
        - 支持直接导入本地 data_store/antigravity_decisions.json，或在网页中粘贴 JSON 导入；
        - 强制走 import_antigravity_decisions 执行 Pydantic 校验、UMP 风险裁决、SQLite 真实入库与回测刷新。
        """
        cfg = self.ctx.settings
        target_file = cfg.data_store_dir / DEFAULT_IMPORT_DECISIONS_NAME
        if decisions_payload is not None:
            parsed = decisions_payload
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        elif decisions_json and decisions_json.strip():
            try:
                parsed = json.loads(decisions_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"粘贴的 JSON 格式无效：{exc}") from exc
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        elif use_local_file:
            if not target_file.exists():
                raise FileNotFoundError(
                    f"本地未找到待导入决策文件 {target_file.name}，请先生成或在上方粘贴 JSON。"
                )
        else:
            raise ValueError("请提供决策 JSON 内容，或勾选导入本地 antigravity_decisions.json")

        active_import = import_fn or import_antigravity_decisions
        res = active_import(
            input_path=target_file,
            pack_path=cfg.data_store_dir / DEFAULT_PENDING_PACK_NAME,
            model_name=(model_name or DEFAULT_ANTIGRAVITY_MODEL).strip() or DEFAULT_ANTIGRAVITY_MODEL,
            settings=cfg,
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            benchmark_store=self.ctx.bench_store,
            offline=True,
            run_backtest=bool(run_backtest),
            sync_ai_decisions_json=True,
            strict=bool(strict),
        )
        # 同步刷新新导入标的的离线图表，确保图上红/绿/橙三线立即对齐最新 AI + T+1 计划
        imported_items = res.get("decisions_preview")
        if imported_items is None:
            imported_items = res.get("decisions") or []
        if ensure_chart_fn is not None:
            for dec in imported_items:
                sym = str(dec.get("symbol") or "").strip()
                dt = str(dec.get("as_of_date") or "").strip() or None
                if not sym:
                    continue
                try:
                    ensure_chart_fn(sym, as_of_date=dt, force_rebuild=True)
                except Exception as exc:
                    logger.debug("Bridge 导入后刷新 %s 图表跳过: %s", sym, exc)
        return res

    def _load_short_burst_benchmark(self) -> Dict[str, Any] | None:
        """只读读取本地离线 187 日 BURST_SWING + Momentum Ride 消融对比基准，供回测看板长期参照。"""
        wf_path = self.ctx.settings.data_store_dir / "walk_forward_reports" / "short_term_burst_results.json"
        if not wf_path.exists():
            return None
        try:
            raw = json.loads(wf_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("读取 short_term_burst_results.json 失败: %s", exc)
            return None
        meta = raw.get("meta") or {}
        ab = raw.get("ablation_results") or {}
        if not isinstance(ab, dict) or not ab:
            return None
        rows: list[Dict[str, Any]] = []
        for sp_id in (
            "BASE_V2_T3",
            "BURST_MR_GREEN_CALM",
            "BURST_MR_GREEN",
            "BURST_MR_RED",
            "BURST_MR_RED_CALM",
            "BURST_T3",
            "BURST_HYBRID_V2",
            "BURST_MR_HOT",
        ):
            item = ab.get(sp_id)
            if not isinstance(item, dict):
                continue
            f = item.get("full") or {}
            ir = item.get("is_independent") or {}
            or_ = item.get("oos_independent") or {}
            mc = item.get("monte_carlo") or {}
            rows.append(
                {
                    "spec_id": sp_id,
                    "label": item.get("label", sp_id),
                    "pool_type": item.get("pool_type"),
                    "exit_mode": item.get("exit_mode"),
                    "is_ret_pct": ir.get("total_return_pct"),
                    "oos_ret_pct": or_.get("total_return_pct"),
                    "full_ret_pct": f.get("total_return_pct"),
                    "daily_mtm_mdd_pct": f.get("daily_mtm_mdd_pct"),
                    "win_rate_pct": f.get("win_rate_pct"),
                    "payoff_ratio": f.get("payoff_ratio"),
                    "profit_factor": f.get("profit_factor"),
                    "executed_trades": f.get("executed_trades"),
                    "avg_hold_days": f.get("avg_hold_days"),
                    "mc_positive_prob_pct": mc.get("positive_prob_pct"),
                }
            )
        return {
            "available": bool(rows),
            "eval_range": meta.get("eval_range"),
            "eval_dates_count": meta.get("eval_dates_count"),
            "account_capital": meta.get("account_capital"),
            "slippage_pct": meta.get("slippage_pct"),
            "rows": rows,
        }

    def _load_dual_track_benchmark(self) -> Dict[str, Any] | None:
        """只读读取本地离线 2 万元双轨实战组合与防过拟合审计报告，供回测看板渲染。"""
        dt_path = self.ctx.settings.data_store_dir / "walk_forward_reports" / "dual_track_portfolio_results.json"
        if not dt_path.exists():
            return None
        try:
            raw = json.loads(dt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("读取 dual_track_portfolio_results.json 失败: %s", exc)
            return None
        meta = raw.get("meta") or {}
        rows = raw.get("comparison_rows") or []
        if not isinstance(rows, list) or not rows:
            return None
        plateaus = raw.get("plateaus") or {}
        v2p = plateaus.get("v2_plateau") or {}
        bp = plateaus.get("burst_plateau") or {}
        return {
            "available": True,
            "initial_capital": meta.get("initial_capital"),
            "eval_range": meta.get("eval_range"),
            "eval_days": meta.get("eval_days"),
            "is_range": meta.get("is_range"),
            "oos_range": meta.get("oos_range"),
            "regime_distribution": meta.get("regime_distribution"),
            "climax_days_count": meta.get("climax_days_count"),
            "slippage_base_pct": meta.get("slippage_base_pct"),
            "slippage_stress_pct": meta.get("slippage_stress_pct"),
            "primary_baseline_id": meta.get("primary_baseline_id"),
            "rows": rows,
            "plateau_summary": {
                "v2_grid_size": v2p.get("grid_size"),
                "v2_both_positive_count": v2p.get("both_positive_count"),
                "v2_both_positive_ratio_pct": v2p.get("both_positive_ratio_pct"),
                "v2_full_return_median_pct": v2p.get("full_return_median_pct"),
                "v2_oos_return_median_pct": v2p.get("oos_return_median_pct"),
                "burst_grid_size": bp.get("grid_size"),
                "burst_oos_positive_count": bp.get("oos_positive_count"),
                "burst_oos_positive_ratio_pct": bp.get("oos_positive_ratio_pct"),
                "burst_oos_ex_top1_positive_count": bp.get("oos_ex_top1_positive_count"),
                "burst_oos_return_median_pct": bp.get("oos_return_median_pct"),
                "veto_triggered": bp.get("veto_triggered"),
                "audit_verdict": bp.get("audit_verdict"),
            }
            if plateaus
            else None,
        }

    def get_backtest_report(
        self,
        entry_mode: str = "next_open",
        include_mock: bool = True,
        prompt_hash: str | None = None,
        as_of_date: str | None = None,
        *,
        evaluate_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """单次离线核算并合并返回回测汇总（summary）与逐笔明细（records），避免看板一次刷新全扫 Parquet 两次。"""
        all_recs = self.ctx.rec_repo.list_recommendations(include_mock=include_mock)
        avail_dates = sorted({str(r["as_of_date"]) for r in all_recs if r.get("as_of_date")}, reverse=True)
        avail_hashes = sorted({str(r["prompt_hash"]) for r in all_recs if r.get("prompt_hash")})

        active_evaluate = evaluate_fn or evaluate_recommendations
        report = active_evaluate(
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            benchmark_store=self.ctx.bench_store,
            settings=self.ctx.settings,
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=(prompt_hash or "").strip() or None,
            as_of_date=(as_of_date or "").strip() or None,
            sync_benchmark=False,
            offline=True,
            save_evals=False,
        )
        summary = {
            "entry_mode": report["entry_mode"],
            "horizons": report["horizons"],
            "benchmark_symbol": report["benchmark_symbol"],
            "small_cap_risk": report.get("small_cap_risk"),
            "recommendation_count": report["recommendation_count"],
            "available_as_of_dates": avail_dates,
            "available_prompt_hashes": avail_hashes,
            "by_horizon": report["by_horizon"],
            "by_trend_ride": report.get("by_trend_ride"),
            "by_momentum_ride": report.get("by_momentum_ride"),
            "by_ump_status": report["by_ump_status"],
            "by_final_rating": report["by_final_rating"],
            "by_prompt_hash": report["by_prompt_hash"],
            "by_strategy_track": report.get("by_strategy_track"),
            "portfolio_curve": report.get("portfolio_curve"),
            "staged_entry_comparison": report.get("staged_entry_comparison"),
            "short_burst_benchmark": self._load_short_burst_benchmark(),
            "dual_track_benchmark": self._load_dual_track_benchmark(),
        }
        trend_details = report.get("trend_ride_details") or []
        momentum_details = report.get("momentum_ride_details") or []
        records = {
            "entry_mode": report["entry_mode"],
            "recommendation_count": report["recommendation_count"],
            "count": len(report["details"]),
            "records": report["details"],
            "trend_ride_count": len(trend_details),
            "trend_ride_records": trend_details,
            "momentum_ride_count": len(momentum_details),
            "momentum_ride_records": momentum_details,
        }
        return {
            "summary": summary,
            "records": records,
        }

    def get_backtest_summary(
        self,
        entry_mode: str = "next_open",
        include_mock: bool = True,
        prompt_hash: str | None = None,
        as_of_date: str | None = None,
        *,
        evaluate_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """离线实时核算并返回按持有期、最终评级、UMP 状态与模板哈希分组的推荐超额回测统计。"""
        return self.get_backtest_report(
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=prompt_hash,
            as_of_date=as_of_date,
            evaluate_fn=evaluate_fn,
        )["summary"]

    def get_backtest_records(
        self,
        entry_mode: str = "next_open",
        include_mock: bool = True,
        prompt_hash: str | None = None,
        as_of_date: str | None = None,
        *,
        evaluate_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """返回历史推荐逐笔各持有期核算明细与混合两段式（Hybrid）主升追踪明细。"""
        return self.get_backtest_report(
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=prompt_hash,
            as_of_date=as_of_date,
            evaluate_fn=evaluate_fn,
        )["records"]

    def get_limit_up_backtest_report(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        horizons: Sequence[int] = DEFAULT_LIMIT_UP_HORIZONS,
        slippage_pct: float | None = None,
        use_calm_gap: bool = True,
        *,
        evaluate_limit_up_fn: Callable[..., Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """只读离线核算并返回独立打板观察雷达的 M1+/M1/M2/M3 及对照组胜率自证回测报告（含 E1+X1 真实扫板轨）。"""
        active_eval = evaluate_limit_up_fn or evaluate_limit_up_signals
        return active_eval(
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            settings=self.ctx.settings,
            horizons=horizons,
            start_date=(start_date or "").strip() or None,
            end_date=(end_date or "").strip() or None,
            slippage_pct=slippage_pct,
            save_evals=False,
            use_calm_gap=bool(use_calm_gap),
        )

    def get_top20_backtest_report(
        self,
        *,
        entry_mode: str = "next_open",
        window_days: int = 20,
        calm_gap_only: bool = False,
        short_window: int = 10,
        long_window: int = 20,
    ) -> Dict[str, Any]:
        """只读离线核算主线 Top 20 频次分层（10日入选次数/排名段/MA5乖离）与高频龙头轨迹自证回测。"""
        return evaluate_funnel_top20(
            settings=self.ctx.settings,
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            benchmark_store=self.ctx.bench_store,
            entry_mode=entry_mode,
            window_days=max(1, int(window_days)),
            calm_gap_only=bool(calm_gap_only),
            short_window=max(1, int(short_window)),
            long_window=max(1, int(long_window)),
        )

    def backfill_top20_history(
        self,
        *,
        lookback_days: int = 20,
        force_overwrite: bool = False,
    ) -> Dict[str, Any]:
        """零前视离线回补近 N 个完整交易日的主线 Top 20 历史归档至 SQLite。"""
        return backfill_funnel_top20_history(
            settings=self.ctx.settings,
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            lookback_days=max(1, min(60, int(lookback_days))),
            force_overwrite=bool(force_overwrite),
            sync_latest_json_first=True,
        )

    def get_mainline_backtest_report(
        self,
        *,
        entry_mode: str = "next_open",
        lookback_days: int = 60,
        calm_gap_only: bool = False,
        short_window: int = 10,
    ) -> Dict[str, Any]:
        """只读离线核算领涨主线 Top 15 × 概念 Top 10 的四维分组扣费追踪回测报告。"""
        return evaluate_mainline_top10(
            settings=self.ctx.settings,
            repository=self.ctx.rec_repo,
            parquet_store=self.ctx.parquet_store,
            benchmark_store=self.ctx.bench_store,
            entry_mode=entry_mode,
            lookback_days=max(1, int(lookback_days)),
            calm_gap_only=bool(calm_gap_only),
            short_window=max(1, int(short_window)),
        )
