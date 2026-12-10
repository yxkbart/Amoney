"""Phase 3 AI 决策仪表盘编排引擎与 CLI 入口（2 万元单票满仓激进模式 + 新闻截断 + UMP 陷阱裁决 + SQLite 入库）。"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, get_settings
from src.czsc_engine.funnel import FunnelConfig, run_screening_funnel
from src.data.market_regime import load_safe_market_regime
from src.data.normalizer import normalize_symbol
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore

from .llm_client import BaseLLMClient, MockLLMClient, OpenAICompatibleClient
from .news import NewsAggregator
from .prompts import build_decision_messages, format_fuyao_enrichment_appendix
from .schemas import AIDecisionRecord
from .ump import (
    UMPConfig,
    UMPRiskUmpire,
    load_safe_limit_up_features_map,
    reconcile_t1_plan_with_ump,
)

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))


@dataclass
class AIPipelineConfig:
    """Phase 3 AI 研判编排配置。"""

    ai_top_n: int = 10  # 仅对 Phase 2 收窄后的前 N 只候选股调用 LLM
    mock_llm: bool = False  # True 时使用零费用确定性 MockLLMClient
    offline: bool = False  # 离线模式（不访问远程新闻接口，仅读本地缓存）
    as_of_date: str | None = None  # 历史回放防未来函数截断日期（YYYY-MM-DD）
    save_to_db: bool = True  # 是否写入 SQLite ai_recommendations 表
    news_max_items: int = 8  # 每只股注入 Prompt 的最大资讯条数
    news_timeout_sec: float = 8.0  # 单股新闻拉取超时（秒）
    run_id: str | None = None
    ump_config: UMPConfig | None = None
    symbols: List[str] | None = None  # 可选定向研判代码列表（如 ["603175.SH", "002579.SZ"]）
    market_regime: Dict[str, Any] | None = None  # 可选大盘五大宽基 MA20 体制水位（严格防未来函数）


def build_llm_client(settings: AppSettings, mock_llm: bool = False) -> BaseLLMClient:
    """根据运行参数与环境变量构建 OpenAI 兼容客户端或 --mock-llm 演练客户端。"""
    if mock_llm:
        return MockLLMClient(model_name="mock-llm-v2", risk_cfg=settings.small_cap_risk)
    return OpenAICompatibleClient(
        api_base=settings.llm_api_base,
        api_key=settings.llm_api_key,
        model_name=settings.llm_model,
        timeout_sec=settings.llm_timeout_sec,
        max_retries=settings.llm_max_retries,
        temperature=settings.llm_temperature,
    )


def run_ai_decision_pipeline(
    candidates: Sequence[Dict[str, Any]] | None = None,
    candidates_json_path: str | Path | None = None,
    settings: AppSettings | None = None,
    config: AIPipelineConfig | None = None,
    llm_client: BaseLLMClient | None = None,
    news_aggregator: NewsAggregator | None = None,
    umpire: UMPRiskUmpire | None = None,
    repository: RecommendationRepository | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    fuyao_provider: FuyaoProvider | None = None,
    output_json_path: str | Path | None = None,
    extra_candidates: Sequence[Dict[str, Any]] | None = None,
    burst_candidates: Sequence[Dict[str, Any]] | None = None,
    burst_top_n: int = 3,
) -> Dict[str, Any]:
    """
    执行 Phase 3 完整研判流水线（2 万元主板单票满仓激进模式）：
    1. 读取 Phase 2 Top 候选列表（或现场执行 Phase 2 漏斗），严格截断至前 ai_top_n 只标的（或指定 symbols）；
    2. 按 as_of_date 聚合个股新闻（带超时、按日缓存、失败降级与防未来函数截断）；
    3. 构造含 2 万元仓位测算与全量进攻因子的 Prompt（计算模板级 SHA-256 prompt_hash）；
    4. 调用 OpenAI 兼容 LLM（或 --mock-llm）并强制通过 DecisionDashboardOutput + T1ExecutionPlan 校验；
    5. 交由独立 UMP 短线陷阱裁判器二次风控拦截/降级，并联动校直 T1ExecutionPlan；
    6. 将推荐快照写入 SQLite（data_store/app.db）并可选导出 JSON 报告。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories()
    pcfg = config or AIPipelineConfig(
        ai_top_n=cfg.ai_top_n,
        news_max_items=cfg.news_max_items,
        news_timeout_sec=cfg.news_timeout_sec,
    )

    inferred_as_of: str | None = pcfg.as_of_date
    raw_candidates: List[Dict[str, Any]] = []
    money_flow_fallback = False

    if candidates is not None:
        raw_candidates = list(candidates)
    elif candidates_json_path is not None and Path(candidates_json_path).exists():
        loaded = json.loads(Path(candidates_json_path).read_text(encoding="utf-8"))
        raw_candidates = list(loaded.get("candidates") or [])
        money_flow_fallback = bool(loaded.get("money_flow_fallback", False))
        if not inferred_as_of:
            inferred_as_of = loaded.get("as_of_date") or loaded.get("market_latest_date")
    else:
        funnel_report = run_screening_funnel(
            settings=cfg,
            parquet_store=parquet_store,
            config=FunnelConfig(
                final_top_n=max(20, int(pcfg.ai_top_n)),
                export_charts_top_n=0,
                offline=pcfg.offline,
                as_of_date=pcfg.as_of_date,
            ),
        )
        raw_candidates = list(funnel_report.get("candidates") or [])
        money_flow_fallback = bool(funnel_report.get("money_flow_fallback", False))
        if not inferred_as_of:
            inferred_as_of = funnel_report.get("as_of_date") or funnel_report.get("market_latest_date")

    # 支持定向指定股票代码列表（按指定顺序筛选）或默认取前 ai_top_n 只并去重合并自选额外候选
    max_ai_n = max(1, int(pcfg.ai_top_n))
    if pcfg.symbols:
        wanted = [normalize_symbol(s) for s in pcfg.symbols if str(s).strip()]
        by_sym = {
            normalize_symbol(str(c.get("symbol") or "")): c
            for c in list(raw_candidates) + list(extra_candidates or [])
            if isinstance(c, dict) and c.get("symbol")
        }
        shortlist = [by_sym[s] for s in wanted if s in by_sym]
    else:
        shortlist = list(raw_candidates[:max_ai_n])
        seen_syms = {
            normalize_symbol(str(c.get("symbol") or ""))
            for c in shortlist
            if isinstance(c, dict) and c.get("symbol")
        }
        for extra in extra_candidates or []:
            if not isinstance(extra, dict) or not extra.get("symbol"):
                continue
            esym = normalize_symbol(str(extra["symbol"]))
            if esym in seen_syms:
                continue
            seen_syms.add(esym)
            shortlist.append(extra)
        if cfg.enable_burst_swing_track and burst_candidates and int(burst_top_n) > 0:
            added_b = 0
            for bc in burst_candidates:
                if added_b >= int(burst_top_n):
                    break
                if not isinstance(bc, dict) or not bc.get("symbol"):
                    continue
                bsym = normalize_symbol(str(bc["symbol"]))
                if bsym in seen_syms:
                    continue
                bc_copy = dict(bc)
                bc_copy["strategy_track"] = str(bc_copy.get("strategy_track") or "burst_swing")
                bc_copy.setdefault("selection_source", "burst_swing")
                seen_syms.add(bsym)
                shortlist.append(bc_copy)
                added_b += 1

    # 若通过内存列表传入 candidates 且全部候选缺失资金流，自动推断 money_flow_fallback=True
    if not money_flow_fallback and shortlist:
        has_any_flow = any(
            bool(c.get("main_net_inflow_daily_3d")) or bool(c.get("capital_flow_summary"))
            for c in shortlist
        )
        if not has_any_flow:
            money_flow_fallback = True

    active_llm = llm_client or build_llm_client(cfg, mock_llm=pcfg.mock_llm)
    active_ump = umpire or UMPRiskUmpire(config=pcfg.ump_config)
    active_repo = repository or (RecommendationRepository(cfg.sqlite_path) if pcfg.save_to_db else None)

    today_str = datetime.now(TZ_SH).strftime("%Y-%m-%d")
    pipeline_as_of = str(
        pcfg.as_of_date
        or inferred_as_of
        or (shortlist[0].get("latest_date") if shortlist and shortlist[0].get("latest_date") else today_str)
    ).strip()[:10]
    is_historical_replay = bool(pipeline_as_of and pipeline_as_of < today_str)

    # 安全解析大盘体制水位：若显式传入则直接使用；否则仅当本地缓存日期严格匹配 as_of_date 时加载（严禁未来泄露）
    effective_regime = pcfg.market_regime
    if effective_regime is None and (pcfg.as_of_date or inferred_as_of):
        effective_regime = load_safe_market_regime(
            data_store_dir=cfg.data_store_dir,
            as_of_date=pcfg.as_of_date or inferred_as_of,
            benchmark_store=None,
        )

    shortlist_symbols = [
        normalize_symbol(str(c["symbol"]))
        for c in shortlist
        if isinstance(c, dict) and str(c.get("symbol") or "").strip()
    ]
    has_fuyao = fuyao_provider is not None or bool(cfg.fuyao_api_key.strip())
    owns_fuyao = fuyao_provider is None and has_fuyao and not pcfg.offline
    active_fuyao: FuyaoProvider | None = fuyao_provider
    if owns_fuyao:
        active_fuyao = FuyaoProvider(
            api_key=cfg.fuyao_api_key.strip(),
            api_base=cfg.fuyao_api_base,
            timeout_sec=cfg.fuyao_timeout_sec,
            min_interval_sec=cfg.fuyao_min_interval_sec,
            cache=DailyLocalCache(cfg.cache_dir),
            rate_limit_max_retries=cfg.fuyao_rate_limit_max_retries,
            rate_limit_base_backoff_sec=cfg.fuyao_rate_limit_base_backoff_sec,
        )

    valuations_map: Dict[str, Dict[str, Any]] = {}
    anomalies_map: Dict[str, Dict[str, Any]] = {}
    financials_map: Dict[str, Dict[str, Any]] = {}
    valuation_status = "disabled"
    anomaly_status = "disabled"
    financial_status = "disabled"

    run_id = pcfg.run_id or f"ai_{datetime.now(TZ_SH).strftime('%Y%m%d_%H%M%S')}"
    records: List[AIDecisionRecord] = []
    errors: Dict[str, str] = {}
    radar_cache_by_date: Dict[str, Dict[str, Dict[str, Any]]] = {}

    try:
        if pcfg.offline:
            valuation_status = "skipped_offline"
            anomaly_status = "skipped_offline"
            financial_status = "skipped_offline"
        elif active_fuyao is not None and shortlist_symbols:
            # 财报指标严格按法定已披露截止日防未来函数拉取，实时与历史回放均可安全注入
            need_fin_syms = [
                normalize_symbol(str(c["symbol"]))
                for c in shortlist
                if isinstance(c, dict) and c.get("symbol") and not isinstance(c.get("financial"), dict)
            ]
            if need_fin_syms:
                try:
                    financials_map, financial_status = active_fuyao.fetch_financial_indicators_batch(
                        need_fin_syms,
                        as_of_date=pipeline_as_of,
                        offline=False,
                    )
                except Exception as exc:
                    logger.warning("Phase 3 批量获取 Fuyao 财报核心指标失败，已降级跳过: %s", exc)
                    financial_status = "unavailable"
            else:
                financial_status = "ok"

            # 实时估值快照与当日异动仅在非历史回放日拉取，严防未来函数泄露
            if is_historical_replay:
                valuation_status = "skipped_historical"
                anomaly_status = "skipped_historical"
            else:
                try:
                    valuations_map = active_fuyao.fetch_valuations_snapshot(shortlist_symbols)
                    valuation_status = "ok"
                except Exception as exc:
                    logger.warning("Phase 3 批量获取 Fuyao 估值快照失败，已降级跳过: %s", exc)
                    valuation_status = "unavailable"
                try:
                    anomalies_map = active_fuyao.fetch_anomaly_analysis_stock(shortlist_symbols)
                    anomaly_status = "ok"
                except Exception as exc:
                    logger.warning("Phase 3 批量获取 Fuyao 当日异动失败，已降级跳过: %s", exc)
                    anomaly_status = "unavailable"

        active_news = news_aggregator or NewsAggregator.from_settings(
            cfg,
            timeout_sec=pcfg.news_timeout_sec,
            fuyao_provider=active_fuyao,
        )

        for cand in shortlist:
            sym = str(cand.get("symbol") or "").strip()
            if not sym:
                continue
            norm_sym = normalize_symbol(sym)
            stock_as_of = str(
                pcfg.as_of_date
                or cand.get("latest_date")
                or inferred_as_of
                or datetime.now(TZ_SH).strftime("%Y-%m-%d")
            )
            ref_close = float(cand.get("latest_close") or 0.0)
            if ref_close <= 0.0:
                errors[sym] = "缺少有效的评估日收盘价 latest_close"
                continue

            try:
                # Step 1：按 as_of_date 安全聚合新闻（失败/超时自动降级为空资讯，不中断研判）
                news_bundle = active_news.fetch_stock_news(
                    symbol=sym,
                    as_of_date=stock_as_of,
                    max_items=pcfg.news_max_items,
                    offline=pcfg.offline,
                )

                fin_info = cand.get("financial") if isinstance(cand.get("financial"), dict) else financials_map.get(norm_sym)
                val_info = cand.get("valuation") if isinstance(cand.get("valuation"), dict) else valuations_map.get(norm_sym)
                anom_info = cand.get("anomaly_analysis") if isinstance(cand.get("anomaly_analysis"), dict) else anomalies_map.get(norm_sym)

                eval_cand = cand
                if fin_info is not None and not isinstance(eval_cand.get("financial"), dict):
                    eval_cand = {**eval_cand, "financial": fin_info}

                # Step 2：构造含大盘体制水位、最新财报核心指标与 2 万元仓位测算的结构化 Prompt
                messages, prompt_ver, prompt_hash = build_decision_messages(
                    candidate=eval_cand,
                    news_bundle=news_bundle,
                    as_of_date=stock_as_of,
                    risk_cfg=cfg.small_cap_risk,
                    market_regime=effective_regime,
                    financial=fin_info,
                )
                appendix = format_fuyao_enrichment_appendix(val_info, anom_info)
                if appendix:
                    messages[-1]["content"] = messages[-1]["content"] + appendix

                # Step 3：调用主 LLM / Mock LLM 并强制通过 Pydantic Schema 校验
                raw_dashboard = active_llm.generate_decision(
                    candidate=eval_cand,
                    news_bundle=news_bundle,
                    messages=messages,
                )

                # Step 4：零未来函数匹配当日打板雷达特征，交由独立 UMP 裁判器执行二次风险拦截/降级
                if not eval_cand.get("limit_up_features"):
                    if stock_as_of not in radar_cache_by_date:
                        radar_cache_by_date[stock_as_of] = load_safe_limit_up_features_map(
                            cfg.data_store_dir,
                            stock_as_of,
                        )
                    matched_lu = radar_cache_by_date[stock_as_of].get(norm_sym)
                    if matched_lu:
                        eval_cand = {**eval_cand, "limit_up_features": matched_lu}

                eff_track = str(
                    eval_cand.get("strategy_track")
                    or eval_cand.get("scoring_mode")
                    or ("burst_swing" if eval_cand.get("selection_source") == "burst_swing" else "v2_trend")
                ).strip().lower()
                verdict = active_ump.evaluate(
                    candidate=eval_cand,
                    dashboard=raw_dashboard,
                    capital_flow_summary=eval_cand.get("capital_flow_summary"),
                    market_regime=effective_regime,
                    strategy_track=eff_track,
                )

                # Step 5：按 UMP 裁决与硬止损红线机械校直 T1ExecutionPlan，避免评级与下单计划割裂
                dashboard = reconcile_t1_plan_with_ump(
                    dashboard=raw_dashboard,
                    verdict=verdict,
                    ref_close=ref_close,
                    risk_cfg=cfg.small_cap_risk,
                    strategy_track=eff_track,
                )

                now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
                record = AIDecisionRecord(
                    run_id=run_id,
                    as_of_date=stock_as_of,
                    symbol=sym,
                    stock_name=str(cand.get("name") or sym),
                    ref_close_price=round(ref_close, 4),
                    quant_score=float(cand.get("final_score") or 0.0),
                    llm_rating=raw_dashboard.rating,
                    final_rating=verdict.final_rating,
                    ai_score=dashboard.ai_score,
                    ump_verdict=verdict,
                    dashboard=dashboard,
                    news_status=news_bundle.status,
                    news_count=len(news_bundle.items),
                    dropped_future_news=news_bundle.dropped_future_count,
                    dropped_unverified_news=news_bundle.dropped_unverified_count,
                    model_name=active_llm.model_name,
                    prompt_version=prompt_ver,
                    prompt_hash=prompt_hash,
                    is_mock=bool(active_llm.is_mock),
                    strategy_track=eff_track,
                    created_at=now_iso,
                )
                records.append(record)
            except Exception as exc:
                logger.error("研判候选股 %s 失败: %s", sym, exc)
                errors[sym] = str(exc)
    finally:
        if owns_fuyao and active_fuyao is not None:
            active_fuyao.close()

    fin_reports = [str(v.get("report")) for v in financials_map.values() if isinstance(v, dict) and v.get("report")]
    primary_fin_report = max(set(fin_reports), key=fin_reports.count) if fin_reports else None
    fuyao_enrichment = {
        "enabled": bool(has_fuyao and not pcfg.offline),
        "valuation_status": valuation_status,
        "valuation_count": len(valuations_map),
        "anomaly_status": anomaly_status,
        "anomaly_count": len(anomalies_map),
        "financial_status": financial_status,
        "financial_count": len(financials_map),
        "financial_report": primary_fin_report,
    }

    saved_ids: List[int] = []
    if pcfg.save_to_db and active_repo is not None and records:
        saved_ids = active_repo.save_recommendations(records)

    ump_counts = {"pass": 0, "downgrade": 0, "veto": 0}
    rating_counts: Dict[str, int] = {}
    for rec in records:
        ump_counts[rec.ump_verdict.status] = ump_counts.get(rec.ump_verdict.status, 0) + 1
        rating_counts[rec.final_rating] = rating_counts.get(rec.final_rating, 0) + 1

    elapsed = round(time.perf_counter() - t0, 3)
    report: Dict[str, Any] = {
        "run_id": run_id,
        "as_of_date": pcfg.as_of_date or inferred_as_of,
        "model_name": active_llm.model_name,
        "is_mock": bool(active_llm.is_mock),
        "money_flow_fallback": money_flow_fallback,
        "market_regime": effective_regime,
        "fuyao_enrichment": fuyao_enrichment,
        "input_candidates_count": len(raw_candidates),
        "ai_top_limit": max_ai_n,
        "evaluated_count": len(records),
        "error_count": len(errors),
        "saved_db_count": len(saved_ids),
        "saved_rec_ids": saved_ids,
        "ump_summary": ump_counts,
        "final_rating_summary": rating_counts,
        "elapsed_sec": elapsed,
        "errors": errors,
        "decisions": [r.model_dump() for r in records],
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def main() -> None:
    """Phase 3 AI 决策仪表盘与 UMP 短线陷阱拦截命令行入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="对 Phase 2 收窄后的 Top 候选股运行 2 万元主板激进 AI 决策、UMP 风险拦截并写入 SQLite"
    )
    parser.add_argument(
        "--candidates-json",
        type=str,
        default="",
        help="Phase 2 输出的候选 JSON 路径（默认读取 data_store/top20_candidates.json，不存在则现场运行漏斗）",
    )
    parser.add_argument(
        "--ai-top",
        type=int,
        default=0,
        help="限制仅对前 N 只候选股调用 LLM（0 表示读取配置 AI_TOP_N）",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="",
        help="可选：逗号分隔的定向股票代码列表（如 603175.SH,002579.SZ），仅对指定标的运行研判",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="启用零费用确定性 Mock LLM 演练模式（强制走完整 Pydantic 校验与 UMP 裁判）",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="离线模式（不访问外部新闻接口，仅复用本地缓存）",
    )
    parser.add_argument(
        "--as-of-date",
        type=str,
        default="",
        help="可选历史评估日期 YYYY-MM-DD（启用防未来函数行情与新闻硬截断）",
    )
    parser.add_argument("--no-save-db", action="store_true", help="仅演练输出，不写入 SQLite")
    parser.add_argument("--out-json", type=str, default="", help="输出完整决策 JSON 路径")
    args = parser.parse_args()

    settings = get_settings()
    default_cand = settings.data_store_dir / "top20_candidates.json"
    cand_path: Path | None = None
    if args.candidates_json.strip():
        cand_path = Path(args.candidates_json.strip())
    elif not args.as_of_date.strip() and default_cand.exists():
        cand_path = default_cand

    out_json = (
        Path(args.out_json.strip())
        if args.out_json.strip()
        else settings.data_store_dir / "ai_decisions.json"
    )
    symbols_list = [s.strip() for s in args.symbols.split(",") if s.strip()] or None
    pcfg = AIPipelineConfig(
        ai_top_n=args.ai_top if args.ai_top > 0 else settings.ai_top_n,
        mock_llm=args.mock_llm,
        offline=args.offline,
        as_of_date=args.as_of_date.strip() or None,
        save_to_db=not args.no_save_db,
        news_max_items=settings.news_max_items,
        news_timeout_sec=settings.news_timeout_sec,
        symbols=symbols_list,
    )

    report = run_ai_decision_pipeline(
        candidates_json_path=cand_path,
        settings=settings,
        config=pcfg,
        output_json_path=out_json,
    )

    compact = {
        "run_id": report["run_id"],
        "as_of_date": report["as_of_date"],
        "model_name": report["model_name"],
        "is_mock": report["is_mock"],
        "money_flow_fallback": report["money_flow_fallback"],
        "ai_top_limit": report["ai_top_limit"],
        "evaluated_count": report["evaluated_count"],
        "saved_db_count": report["saved_db_count"],
        "ump_summary": report["ump_summary"],
        "final_rating_summary": report["final_rating_summary"],
        "elapsed_sec": report["elapsed_sec"],
        "output_json": str(out_json),
        "decisions_preview": [
            AIDecisionRecord.model_validate(d).to_compact_summary()
            for d in report["decisions"]
        ],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
