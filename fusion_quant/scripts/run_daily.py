"""Phase 4 交易日历感知的盘后一键闭环跑批脚本（行情同步 → 漏斗出图 → AI/UMP/回测 → 推送）。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

# 确保从任意工作目录执行 scripts/run_daily.py 时均可正确导入项目 src 包
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.ai_agent.bridge import export_pending_ai_pack
from src.ai_agent.focus_planner import build_daily_focus_plan
from src.ai_agent.llm_client import BaseLLMClient
from src.ai_agent.news import NewsAggregator
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.backtest.benchmark import BenchmarkStore
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.limit_up_evaluator import evaluate_limit_up_signals
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, get_settings
from src.czsc_engine.funnel import FunnelConfig, run_burst_companion_funnel, run_screening_funnel
from src.data.market_regime import load_safe_market_regime
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.providers.router import FailoverMarketDataProvider
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.data.sync import (
    DEFAULT_SAMPLE_50,
    build_default_router,
    resolve_universe_symbols,
    sync_daily_bars_incremental,
)
from src.notify.dispatcher import NotifyDispatcher
from src.notify.formatter import build_daily_digest

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))


@dataclass
class DailyRunConfig:
    """盘后一键闭环运行参数配置。"""

    target_date: str | None = None  # 目标交易日 YYYY-MM-DD（默认上海当日）
    force: bool = False  # 非交易日是否强制执行
    universe: str = "all"  # 同步股票池范围：all=全市场可交易池（默认沪深主板非ST），sample=调试样本池
    sample_count: int | None = None  # 可选调试样本股数（>0 时自动切换为 sample 模式；未传时默认全主板池）
    symbols: List[str] | None = None  # 可选显式股票列表（最高优先）
    batch_size: int | None = None  # 可选每批落盘大小（None 表示读取配置默认 200）
    skip_sync: bool = False  # 跳过 Phase 1 行情增量同步
    offline: bool = False  # 纯离线模式（不访问外部行情/新闻/基准网络）
    top_n: int = 20  # Phase 2 漏斗最终输出候选数
    ai_top_n: int = 10  # Phase 3 仅对收窄后前 N 只调用 LLM
    export_charts: int = 3  # Phase 2 自动导出前 N 只离线 HTML 缠论图
    mock_llm: bool = False  # 启用 --mock-llm 零费用演练模式
    dry_run: bool = False  # 推送强制演练模式（仅落盘预览文案，不发真实网络请求）
    export_only: bool = False  # Antigravity 零 API 模式：仅执行同步+漏斗出图+导出 pending_ai_pack.json，跳过 LLM 与推送
    entry_mode: str = "next_open"  # 回测成交口径（next_open / as_of_close）
    as_of_date: str | None = None  # 可选显式历史截断日期
    ignore_data_gate: bool = False  # 显式绕过全市场覆盖率数据门禁（独立于 --force，严禁混用）
    scan_limit_up: bool = False  # 盘后同步执行独立打板观察雷达扫描落盘与胜率自证回测（离线模式自动跳过）


def check_is_trading_day(
    target_date: str,
    settings: AppSettings,
    router: FailoverMarketDataProvider | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    offline: bool = False,
) -> Tuple[bool, str]:
    """
    检查指定日期（YYYY-MM-DD）是否为 A 股交易日：
    1. 周六/周日直接判定非交易日；
    2. 在线模式优先通过交易日历路由器（AkShare/Baostock + 按日缓存）精准识别法定节假日；
    3. 离线或日历接口不可用时，检查本地 Parquet 是否有当日记录，否则按工作日兜底并记录说明。
    """
    dt_obj = datetime.strptime(target_date, "%Y-%m-%d")
    if dt_obj.weekday() >= 5:
        weekday_cn = "周六" if dt_obj.weekday() == 5 else "周日"
        return False, f"{target_date} 为{weekday_cn}（周末休市）"

    if not offline:
        owns_router = router is None
        active_router = router or build_default_router(settings)
        try:
            cal_start = (dt_obj - timedelta(days=10)).strftime("%Y-%m-%d")
            cal_end = (dt_obj + timedelta(days=10)).strftime("%Y-%m-%d")
            cal_days = active_router.fetch_trade_calendar(start_date=cal_start, end_date=cal_end)
            if cal_days:
                if target_date in cal_days:
                    return True, "交易日历确认开市"
                return False, f"{target_date} 不在 A 股交易日历内（法定节假日休市）"
        except Exception as exc:
            logger.warning("获取交易日历失败，将回退本地校验: %s", exc)
        finally:
            if owns_router:
                active_router.close()

    # 离线或日历源不可用时的稳健降级判断
    store = parquet_store or ParquetDuckDBStore(settings.daily_bars_dir)
    summary = store.get_storage_summary()
    if summary.get("max_date") and target_date == summary["max_date"]:
        return True, "本地 Parquet 已包含当日行情（确认交易日）"
    return True, "离线/降级工作日放行（未能核验法定节假日）"


def run_daily_pipeline(
    settings: AppSettings | None = None,
    config: DailyRunConfig | None = None,
    router: FailoverMarketDataProvider | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    benchmark_store: BenchmarkStore | None = None,
    repository: RecommendationRepository | None = None,
    llm_client: BaseLLMClient | None = None,
    news_aggregator: NewsAggregator | None = None,
    dispatcher: NotifyDispatcher | None = None,
    output_json_path: str | Path | None = None,
    fuyao_provider: FuyaoProvider | None = None,
) -> Dict[str, Any]:
    """
    执行完整四阶段盘后闭环：
    0. 交易日历门控（非交易日自动跳过，--force 可强制覆盖）；
    1. Phase 1：多源增量同步日线 Parquet；
    2. Phase 2：确定性量化初筛 + czsc==1.0.2 缠论共振 + 导出离线 HTML 复盘图；
    3. Phase 3：收窄至 ai_top_n 运行 AI 决策仪表盘 + UMP 独立裁判 + SQLite 入库 + 沪深 300 超额回测；
    4. Phase 4：脱水战报格式化 + 多渠道 Webhook 推送（支持 --dry-run 本地预览）。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories()
    rcfg = config or DailyRunConfig(
        ai_top_n=cfg.ai_top_n,
        entry_mode=cfg.backtest_entry_mode,
    )

    target_date = (rcfg.target_date or datetime.now(TZ_SH).strftime("%Y-%m-%d")).strip()
    p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    s_store = AppSQLiteStore(cfg.sqlite_path)
    b_store = benchmark_store or BenchmarkStore.from_settings(cfg)
    rec_repo = repository or RecommendationRepository(cfg.sqlite_path)

    # Step 0：交易日历门控
    is_trading, cal_reason = check_is_trading_day(
        target_date=target_date,
        settings=cfg,
        router=router,
        parquet_store=p_store,
        offline=rcfg.offline,
    )
    if not is_trading and not rcfg.force:
        skipped_report = {
            "status": "skipped_non_trading_day",
            "target_date": target_date,
            "is_trading_day": False,
            "calendar_reason": cal_reason,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        if output_json_path is not None:
            Path(output_json_path).write_text(
                json.dumps(skipped_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return skipped_report

    # Step 1：Phase 1 增量日线同步（默认按 UNIVERSE_MODE/EXCLUDE_ST 同步全市场沪深主板池）
    sync_summary: Dict[str, Any]
    resolved_names: Dict[str, str] = {}
    if rcfg.skip_sync or rcfg.offline:
        sync_summary = {
            "status": "skipped",
            "reason": "skip_sync" if rcfg.skip_sync else "offline",
            "storage_summary": p_store.get_storage_summary(),
        }
    else:
        target_syms, filter_stats, resolved_names = resolve_universe_symbols(
            settings=cfg,
            router=router,
            universe=rcfg.universe,
            sample_count=rcfg.sample_count,
            explicit_symbols=rcfg.symbols,
        )
        sync_summary = sync_daily_bars_incremental(
            symbols=target_syms,
            settings=cfg,
            router=router,
            parquet_store=p_store,
            sqlite_store=s_store,
            end_date=rcfg.as_of_date or target_date,
            checkpoint_batch_size=rcfg.batch_size,
            universe_filter_stats=filter_stats,
        )

    # Step 1B：全市场盘后覆盖率数据门禁（严格独立于 --force，仅 --ignore-data-gate 可放行）
    if sync_summary.get("data_gate_status") == "BLOCKED" and not rcfg.ignore_data_gate:
        blocked_report: Dict[str, Any] = {
            "status": "blocked_by_data_gate",
            "target_date": target_date,
            "is_trading_day": is_trading,
            "calendar_reason": cal_reason,
            "forced": bool(rcfg.force),
            "ignore_data_gate": False,
            "data_gate_status": "BLOCKED",
            "data_gate_reason": sync_summary.get("data_gate_reason", ""),
            "latest_coverage_ratio": sync_summary.get("latest_coverage_ratio"),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "step1_sync": sync_summary,
        }
        if output_json_path is not None:
            out_p = Path(output_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(blocked_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return blocked_report

    # Step 2：Phase 2 确定性量化初筛与缠论复盘图导出
    top_json_path = cfg.data_store_dir / f"top{rcfg.top_n}_candidates.json"
    funnel_report = run_screening_funnel(
        settings=cfg,
        parquet_store=p_store,
        router=router,
        stock_names=resolved_names or None,
        config=FunnelConfig(
            final_top_n=rcfg.top_n,
            export_charts_top_n=rcfg.export_charts,
            offline=rcfg.offline,
            as_of_date=rcfg.as_of_date,
        ),
        charts_dir=cfg.charts_dir,
        output_json_path=top_json_path,
    )

    effective_date = str(
        rcfg.as_of_date
        or funnel_report.get("market_latest_date")
        or target_date
    )
    try:
        rec_repo.save_funnel_top20_snapshot(
            as_of_date=effective_date,
            candidates=funnel_report.get("candidates") or [],
            is_offline_backfill=bool(rcfg.offline),
            preserve_online=bool(rcfg.offline),
        )
    except Exception as exc:
        logger.warning("run_daily 归档 Top 20 历史快照失败，降级忽略: %s", exc)
    try:
        ml_payload = funnel_report.get("mainline_top15_top10") or {}
        if isinstance(ml_payload, dict) and ml_payload.get("concepts"):
            rec_repo.save_hot_concept_top10_snapshot(
                as_of_date=effective_date,
                concepts=ml_payload.get("concepts") or [],
                flat_records=ml_payload.get("flat_records"),
            )
    except Exception as exc:
        logger.warning("run_daily 归档主线 Top 15×10 历史快照失败，降级忽略: %s", exc)

    # Step 2.5：若启用短线爆发并行轨，复用本地日线与当日按日缓存同步产池 burst_top20_candidates.json
    burst_report: Dict[str, Any] = {}
    burst_candidates: List[Dict[str, Any]] = []
    if cfg.enable_burst_swing_track:
        try:
            burst_json_path = cfg.data_store_dir / f"burst_top{rcfg.top_n}_candidates.json"
            burst_report = run_burst_companion_funnel(
                settings=cfg,
                parquet_store=p_store,
                router=router,
                stock_names=resolved_names or None,
                top_n=rcfg.top_n,
                offline=rcfg.offline,
                as_of_date=rcfg.as_of_date,
                export_charts_top_n=0,
                output_json_path=burst_json_path,
            )
            burst_candidates = list(burst_report.get("candidates") or [])
        except Exception as exc:
            logger.warning("run_daily 伴生短线爆发池产池失败（已安全降级不中断 V2 主线）: %s", exc)

    # Step 2B：自动刷新或零未来函数计算大盘五大宽基 MA20 体制门控水位
    market_regime: Dict[str, Any] | None = None
    if not rcfg.offline and not rcfg.as_of_date:
        try:
            from src.web.service import DashboardService

            refreshed = DashboardService(
                settings=cfg,
                fuyao_provider=fuyao_provider,
                router=router,
            ).refresh_market_regime(offline=False)
            if refreshed.get("status") == "ok" and int(refreshed.get("valid_indices") or 0) > 0:
                market_regime = refreshed
        except Exception as exc:
            logger.warning("盘后自动刷新大盘体制水位失败，将回退本地安全加载: %s", exc)
    if market_regime is None:
        market_regime = load_safe_market_regime(
            data_store_dir=cfg.data_store_dir,
            as_of_date=effective_date,
            benchmark_store=b_store,
            min_valid_indices=2,
        )

    # Step 2C：可选执行独立打板观察雷达扫描落盘与胜率自证回测
    # 置于 export_only 之前执行，确保 --export-only --scan-limit-up 与完整闭环均可落盘并反哺同日 UMP 闸门
    limit_up_radar_summary: Dict[str, Any] | None = None
    if rcfg.scan_limit_up:
        if rcfg.offline:
            limit_up_radar_summary = {
                "status": "skipped",
                "reason": "offline",
            }
        else:
            try:
                from src.web.service import DashboardService

                radar_svc = DashboardService(
                    settings=cfg,
                    fuyao_provider=fuyao_provider,
                    router=router,
                )
                scan_res = radar_svc.scan_limit_up_radar(trade_date=effective_date)
                lu_bt = evaluate_limit_up_signals(
                    repository=rec_repo,
                    parquet_store=p_store,
                    settings=cfg,
                    save_evals=True,
                )
                limit_up_radar_summary = {
                    "status": "ok",
                    "trade_date": scan_res.get("trade_date"),
                    "gold_count": scan_res.get("gold_count"),
                    "vetoed_count": scan_res.get("vetoed_count"),
                    "saved_signals_count": scan_res.get("saved_signals_count"),
                    "archive_path": scan_res.get("archive_path"),
                    "backtest_signal_count": lu_bt.get("signal_count"),
                    "by_horizon": lu_bt.get("by_horizon"),
                    "by_model": lu_bt.get("by_model"),
                }
            except Exception as exc:
                logger.warning("盘后打板观察雷达扫描或自证回测失败（已安全降级不中断主流程）: %s", exc)
                limit_up_radar_summary = {
                    "status": "error",
                    "error": str(exc),
                }

    # Antigravity 零 API 准备模式：仅导出 pending_ai_pack.json，跳过外部 LLM 与 Webhook 推送
    if rcfg.export_only:
        pack_res = export_pending_ai_pack(
            candidates=funnel_report.get("candidates") or [],
            settings=cfg,
            ai_top_n=rcfg.ai_top_n,
            as_of_date=effective_date,
            offline=rcfg.offline,
            news_max_items=cfg.news_max_items,
            news_timeout_sec=cfg.news_timeout_sec,
            news_aggregator=news_aggregator,
            parquet_store=p_store,
            fuyao_provider=fuyao_provider,
            market_regime=market_regime,
            burst_candidates=burst_candidates or None,
        )
        try:
            build_daily_focus_plan(
                settings=cfg,
                as_of_date=effective_date,
                v2_candidates=funnel_report.get("candidates") or [],
                burst_candidates=burst_candidates or None,
                market_regime=market_regime,
                repository=rec_repo,
                app_sqlite=s_store,
                source="rule_auto",
                save_to_disk=True,
            )
        except Exception as exc:
            logger.warning("run_daily 导出后刷新 daily_focus_plan 跳过: %s", exc)
        export_report: Dict[str, Any] = {
            "status": "exported_pending_pack",
            "mode": "export_only",
            "target_date": target_date,
            "effective_trade_date": effective_date,
            "is_trading_day": is_trading,
            "calendar_reason": cal_reason,
            "forced": bool(rcfg.force),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "market_regime": market_regime,
            "step1_sync": sync_summary,
            "step2_funnel": {
                "market_latest_date": funnel_report.get("market_latest_date"),
                "funnel_stats": funnel_report.get("funnel_stats"),
                "exported_charts": funnel_report.get("exported_charts"),
                "output_json": str(top_json_path),
            },
            "step2_burst_funnel": {
                "enabled": bool(cfg.enable_burst_swing_track),
                "candidate_count": len(burst_candidates),
                "funnel_stats": burst_report.get("funnel_stats"),
            },
            "step3_bridge_export": pack_res,
            "skipped_steps": ["external_llm", "webhook_notify"],
            "next_step_hint": (
                f"请在 Antigravity 中读取 {pack_res['output_path']} 完成研判并输出 data_store/antigravity_decisions.json，"
                "再运行: uv run python -m src.ai_agent.bridge import --input data_store/antigravity_decisions.json --model-name antigravity-gemini"
            ),
        }
        if limit_up_radar_summary is not None:
            export_report["step2c_limit_up_radar"] = limit_up_radar_summary
        if output_json_path is not None:
            out_p = Path(output_json_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(export_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return export_report

    # Step 3A：Phase 3 AI 决策仪表盘、UMP 独立拦截（含大盘体制门控）与 SQLite 落库
    ai_json_path = cfg.data_store_dir / "ai_decisions.json"
    ai_report = run_ai_decision_pipeline(
        candidates=funnel_report.get("candidates") or [],
        settings=cfg,
        config=AIPipelineConfig(
            ai_top_n=rcfg.ai_top_n,
            mock_llm=rcfg.mock_llm,
            offline=rcfg.offline,
            as_of_date=effective_date,
            save_to_db=True,
            news_max_items=cfg.news_max_items,
            news_timeout_sec=cfg.news_timeout_sec,
            market_regime=market_regime,
        ),
        llm_client=llm_client,
        news_aggregator=news_aggregator,
        repository=rec_repo,
        parquet_store=p_store,
        fuyao_provider=fuyao_provider,
        output_json_path=ai_json_path,
        burst_candidates=burst_candidates or None,
    )

    # Step 3B：沪深 300 自动同步 + 2 万元小资金短线 T+1/2/3/5 与 Hybrid 混合两段式扣费回测
    backtest_report = evaluate_recommendations(
        repository=rec_repo,
        parquet_store=p_store,
        benchmark_store=b_store,
        settings=cfg,
        entry_mode=rcfg.entry_mode,
        include_mock=True,
        sync_benchmark=True,
        offline=rcfg.offline,
        save_evals=True,
    )

    # Step 4：Phase 4 脱水进攻日报渲染与多渠道推送（支持 --dry-run 本地预览）
    dashboard_url = f"http://{cfg.web_host}:{cfg.web_port}"
    digest = build_daily_digest(
        trade_date=effective_date,
        funnel_stats=funnel_report.get("funnel_stats"),
        decisions=ai_report.get("decisions"),
        backtest_summary=backtest_report,
        dashboard_url=dashboard_url,
        is_mock=bool(ai_report.get("is_mock", False)),
        candidates=(list(funnel_report.get("candidates") or []) + list(burst_candidates or [])),
        hot_concepts=funnel_report.get("hot_concepts_top15"),
        money_flow_fallback=bool(funnel_report.get("money_flow_fallback", False)),
        market_regime=market_regime,
    )
    active_dispatcher = dispatcher or NotifyDispatcher.from_settings(cfg)
    notify_summary = active_dispatcher.dispatch(digest, dry_run=rcfg.dry_run)

    try:
        build_daily_focus_plan(
            settings=cfg,
            as_of_date=effective_date,
            v2_candidates=funnel_report.get("candidates") or [],
            burst_candidates=burst_candidates or None,
            ai_decisions=ai_report.get("decisions") or None,
            market_regime=market_regime,
            repository=rec_repo,
            app_sqlite=s_store,
            source="llm_auto",
            model_name=str(ai_report.get("model_name") or "llm_auto"),
            save_to_disk=True,
        )
    except Exception as exc:
        logger.warning("run_daily 完成后刷新 daily_focus_plan 跳过: %s", exc)

    elapsed = round(time.perf_counter() - t0, 3)
    full_report: Dict[str, Any] = {
        "status": "completed",
        "target_date": target_date,
        "effective_trade_date": effective_date,
        "is_trading_day": is_trading,
        "calendar_reason": cal_reason,
        "forced": bool(rcfg.force),
        "elapsed_sec": elapsed,
        "market_regime": market_regime,
        "step1_sync": sync_summary,
        "step2_funnel": {
            "market_latest_date": funnel_report.get("market_latest_date"),
            "concept_fallback": funnel_report.get("concept_fallback"),
            "money_flow_fallback": funnel_report.get("money_flow_fallback"),
            "hot_list_fallback": funnel_report.get("hot_list_fallback"),
            "hot_concepts_top5": (funnel_report.get("hot_concepts_top15") or [])[:5],
            "funnel_stats": funnel_report.get("funnel_stats"),
            "exported_charts": funnel_report.get("exported_charts"),
            "output_json": str(top_json_path),
        },
        "step2_burst_funnel": {
            "enabled": bool(cfg.enable_burst_swing_track),
            "candidate_count": len(burst_candidates),
            "funnel_stats": burst_report.get("funnel_stats"),
        },
        "step3_ai": {
            "run_id": ai_report.get("run_id"),
            "model_name": ai_report.get("model_name"),
            "is_mock": ai_report.get("is_mock"),
            "money_flow_fallback": ai_report.get("money_flow_fallback"),
            "evaluated_count": ai_report.get("evaluated_count"),
            "saved_db_count": ai_report.get("saved_db_count"),
            "ump_summary": ai_report.get("ump_summary"),
            "final_rating_summary": ai_report.get("final_rating_summary"),
            "output_json": str(ai_json_path),
        },
        "step3_backtest": {
            "entry_mode": backtest_report.get("entry_mode"),
            "horizons": backtest_report.get("horizons"),
            "benchmark_sync": backtest_report.get("benchmark_sync"),
            "recommendation_count": backtest_report.get("recommendation_count"),
            "by_horizon": backtest_report.get("by_horizon"),
            "by_trend_ride": backtest_report.get("by_trend_ride"),
            "portfolio_curve": backtest_report.get("portfolio_curve"),
        },
        "step4_notify": notify_summary,
    }
    if limit_up_radar_summary is not None:
        full_report["step2c_limit_up_radar"] = limit_up_radar_summary

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    return full_report


def main() -> None:
    """盘后一键闭环 CLI 入口（支持 Windows 任务计划定时调用）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="交易日历感知的盘后一键闭环（同步 → 漏斗出图 → AI/UMP/回测 → Webhook 推送）"
    )
    parser.add_argument("--date", type=str, default="", help="指定目标日期 YYYY-MM-DD（默认今日）")
    parser.add_argument("--as-of-date", type=str, default="", help="可选：防未来函数历史截断日期 YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="即使为非交易日也强制执行完整闭环")
    parser.add_argument(
        "--universe",
        type=str,
        default="all",
        choices=["all", "sample"],
        help="Phase 1 同步范围：all=全市场可交易池（默认按配置过滤沪深主板非ST），sample=调试样本池",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="可选调试参数：仅同步指定数量样本股（>0 时自动切换为 sample 调试模式）",
    )
    parser.add_argument("--symbols", type=str, default="", help="手动指定逗号分隔股票代码（最高优先）")
    parser.add_argument("--batch-size", type=int, default=0, help="全市场分批落盘粒度，0 表示读取配置默认 200")
    parser.add_argument("--skip-sync", action="store_true", help="跳过 Phase 1 行情增量同步，直接复用本地 Parquet")
    parser.add_argument("--offline", action="store_true", help="离线模式（跳过一切外部行情/新闻/基准拉取）")
    parser.add_argument("--top", type=int, default=20, help="Phase 2 漏斗输出候选数，默认 20")
    parser.add_argument("--ai-top", type=int, default=0, help="Phase 3 调用 LLM 的 Top 候选数（0 读取配置 AI_TOP_N）")
    parser.add_argument("--export-charts", type=int, default=3, help="Phase 2 自动导出离线 HTML 缠论图数量，默认 3")
    parser.add_argument("--mock-llm", action="store_true", help="启用零费用确定性 Mock LLM 演练模式")
    parser.add_argument("--dry-run", action="store_true", help="推送演练模式：仅保存本地预览文案，不发真实 Webhook")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Antigravity 零 API 模式：仅执行同步 → 漏斗出图 → 导出 pending_ai_pack.json，跳过外部 LLM 与 Webhook 推送",
    )
    parser.add_argument(
        "--ignore-data-gate",
        action="store_true",
        help="强制绕过全市场覆盖率数据门禁阻断（独立于非交易日 --force，严禁混用）",
    )
    parser.add_argument(
        "--scan-limit-up",
        action="store_true",
        help="盘后同步执行独立打板观察雷达扫描落盘与胜率自证回测（离线模式自动跳过）",
    )
    parser.add_argument(
        "--entry-mode",
        type=str,
        default="",
        choices=["", "next_open", "as_of_close"],
        help="推荐回测成交口径（默认读取配置 next_open）",
    )
    parser.add_argument("--out-json", type=str, default="", help="可选：将本次全流程汇总报告保存至 JSON 文件")
    args = parser.parse_args()

    symbols_list = [x.strip() for x in args.symbols.split(",") if x.strip()] if args.symbols.strip() else None
    sample_count = int(args.sample) if args.sample > 0 else None
    rcfg = DailyRunConfig(
        target_date=args.date.strip() or None,
        as_of_date=args.as_of_date.strip() or None,
        force=args.force,
        universe=args.universe,
        sample_count=sample_count,
        symbols=symbols_list,
        batch_size=args.batch_size if args.batch_size > 0 else None,
        skip_sync=args.skip_sync,
        offline=args.offline,
        top_n=args.top,
        ai_top_n=args.ai_top if args.ai_top > 0 else settings.ai_top_n,
        export_charts=args.export_charts,
        mock_llm=args.mock_llm,
        dry_run=args.dry_run,
        export_only=args.export_only,
        entry_mode=args.entry_mode.strip() or settings.backtest_entry_mode,
        ignore_data_gate=args.ignore_data_gate,
        scan_limit_up=args.scan_limit_up,
    )

    out_json = (
        Path(args.out_json.strip())
        if args.out_json.strip()
        else settings.data_store_dir / "daily_run_latest.json"
    )
    report = run_daily_pipeline(settings=settings, config=rcfg, output_json_path=out_json)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("status") == "blocked_by_data_gate":
        sys.exit(2)


if __name__ == "__main__":
    main()
