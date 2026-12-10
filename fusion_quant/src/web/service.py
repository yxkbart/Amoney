"""本地复盘看板与交互式控制台服务层薄门面（领域逻辑已拆迁至 src/web/services/）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.ai_agent.bridge import DEFAULT_ANTIGRAVITY_MODEL, import_antigravity_decisions
from src.ai_agent.news import NewsAggregator
from src.backtest.evaluator import evaluate_recommendations
from src.backtest.limit_up_evaluator import (
    DEFAULT_LIMIT_UP_HORIZONS,
    evaluate_limit_up_signals,
)
from src.config import AppSettings
from src.czsc_engine.chart import export_czsc_chart_html
from src.data.adata_client import ADataClient
from src.data.market_regime import BROAD_INDEX_BENCHMARKS
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.providers.router import FailoverMarketDataProvider

from .portfolio import get_portfolio_overview, parse_trade_log_detail, record_trade
from .services import (
    INTRADAY_SURGE_FILENAME,
    LIMIT_UP_RADAR_FILENAME,
    BacktestFacade,
    BatchJobRunner,
    CheckupService,
    FocusService,
    RadarService,
    ServiceContext,
    _resolve_mine_tier,
)

__all__ = [
    "BROAD_INDEX_BENCHMARKS",
    "DashboardService",
    "INTRADAY_SURGE_FILENAME",
    "LIMIT_UP_RADAR_FILENAME",
    "_resolve_mine_tier",
    "evaluate_limit_up_signals",
    "evaluate_recommendations",
    "export_czsc_chart_html",
    "import_antigravity_decisions",
]


class DashboardService:
    """
    FastAPI 看板与统一 MCP 共享的薄门面编排类（完整保留全部 37 个既有方法签名）：
    - 基础设施与缓存辅助委托 ServiceContext；
    - 总览/候选/个股详情/离线复盘图/单股体检委托 CheckupService；
    - 大盘体制/历史清理/独立打板雷达委托 RadarService；
    - 后台跑批与 AI 研判异步任务委托 BatchJobRunner；
    - Bridge 桥接与双轨扣费回测委托 BacktestFacade；
    - 实盘账本读写（get_portfolio / record_portfolio_trade / get_trade_log）保留于门面直接委托 src.web.portfolio。
    """

    def __init__(
        self,
        settings: AppSettings | None = None,
        fuyao_provider: FuyaoProvider | None = None,
        router: FailoverMarketDataProvider | None = None,
        adata_client: ADataClient | None = None,
        news_aggregator: NewsAggregator | None = None,
    ) -> None:
        self._ctx = ServiceContext(
            settings=settings, fuyao_provider=fuyao_provider, router=router,
            adata_client=adata_client, news_aggregator=news_aggregator,
        )
        self.settings = self._ctx.settings
        self.parquet_store = self._ctx.parquet_store
        self.app_sqlite = self._ctx.app_sqlite
        self.rec_repo = self._ctx.rec_repo
        self.bench_store = self._ctx.bench_store
        self._fuyao_override = self._ctx._fuyao_override
        self._router_override = self._ctx._router_override
        self._adata_override = self._ctx._adata_override
        self._news_override = self._ctx._news_override
        self._checkup = CheckupService(self._ctx)
        self._focus = FocusService(self._ctx)
        self._radar = RadarService(self._ctx)
        self._batch_runner = BatchJobRunner(self._ctx)
        self._backtest = BacktestFacade(self._ctx)
        self._jobs_lock = self._batch_runner._jobs_lock
        self._jobs = self._batch_runner._jobs

    # --- 共享上下文与基础文件/客户端代理 ---
    def _build_fuyao_client(self) -> Tuple[Optional[FuyaoProvider], bool]:
        """返回 (FuyaoProvider 或 None, 是否由当前调用方负责 close)。"""
        return self._ctx.build_fuyao_client()

    def _build_router(self) -> Tuple[FailoverMarketDataProvider, bool]:
        """返回 (多源降级路由器, 是否由当前调用方负责 close)。"""
        return self._ctx.build_router()

    def _build_adata_client(self) -> ADataClient:
        """构建或复用 adata 客户端。"""
        return self._ctx.build_adata_client()

    def _read_json_if_exists(self, path: Path) -> Dict[str, Any]:
        """安全读取本地 JSON 字典。"""
        return self._ctx.read_json_if_exists(path)

    def _load_top_candidates_file(self) -> Dict[str, Any]:
        """加载本地 top20_candidates.json。"""
        return self._ctx.load_top_candidates_file()

    def _load_ai_decisions_file(self) -> Dict[str, Any]:
        """加载本地 ai_decisions.json。"""
        return self._ctx.load_ai_decisions_file()

    def _load_market_regime_cache(self) -> Dict[str, Any]:
        """加载本地 market_regime_latest.json。"""
        return self._ctx.load_market_regime_cache()

    def _load_pending_ai_pack_file(self) -> Dict[str, Any]:
        """加载本地 pending_ai_pack.json。"""
        return self._ctx.load_pending_ai_pack_file()

    def _get_bridge_status(self) -> Dict[str, Any]:
        """汇总 pending_ai_pack.json 与 antigravity_decisions.json 落盘状态。"""
        return self._ctx.get_bridge_status()

    def _list_available_dates(self) -> List[str]:
        """汇总全部可用复盘日期（降序）。"""
        return self._ctx.list_available_dates()

    def _get_recent_trading_days(self, limit: int = 30) -> List[str]:
        """提取本地 Parquet 最近 N 个交易日（降序 YYYY-MM-DD）。"""
        return self._ctx.get_recent_trading_days(limit=limit)

    def _find_cached_chart(self, symbol: str, as_of_date: str | None = None) -> Path | None:
        """查找指定标的已生成且符合当前模板版本的离线 HTML 复盘图。"""
        return self._ctx.find_cached_chart(symbol=symbol, as_of_date=as_of_date)

    # --- 总览、候选池、个股详情、离线缠论图与单股体检（CheckupService） ---
    def get_overview(self) -> Dict[str, Any]:
        """汇总本地行情仓、基准、大盘水位缓存、漏斗、AI 推荐与推送预览。"""
        return self._checkup.get_overview(active_jobs=self.list_jobs(limit=3))

    def get_daily_candidates(
        self,
        as_of_date: str | None = None,
        ump_status: str | None = None,
        final_rating: str | None = None,
        include_mock: bool = True,
        pool: str = "v2_trend",
    ) -> Dict[str, Any]:
        """融合当日 Phase 2 候选池与 SQLite AI/UMP 推荐记录。"""
        return self._checkup.get_daily_candidates(
            as_of_date=as_of_date, ump_status=ump_status, final_rating=final_rating, include_mock=include_mock, pool=pool
        )

    def ensure_stock_chart(
        self,
        symbol: str,
        as_of_date: str | None = None,
        force_rebuild: bool = False,
        stock_name_hint: str | None = None,
        extra_badges_override: List[Dict[str, str]] | None = None,
        ai_decision: Dict[str, Any] | None = None,
        custom_markers: List[Dict[str, Any]] | None = None,
        ai_overrides: Dict[str, Any] | None = None,
    ) -> Path:
        """确保离线缠论复盘图存在（动态注入模块级 export_czsc_chart_html）。"""
        return self._checkup.ensure_stock_chart(
            symbol=symbol, as_of_date=as_of_date, force_rebuild=force_rebuild,
            stock_name_hint=stock_name_hint, extra_badges_override=extra_badges_override,
            ai_decision=ai_decision, custom_markers=custom_markers, ai_overrides=ai_overrides,
            export_chart_fn=export_czsc_chart_html,
        )

    def render_custom_stock_chart(
        self,
        symbol: str,
        *,
        name: str | None = None,
        as_of_date: str | None = None,
        stop_loss: float | None = None,
        support: float | None = None,
        resistance: float | None = None,
        buy_price: float | None = None,
        reduce_price: float | None = None,
        advice_summary: str | None = None,
        buy_plan: str | None = None,
        reduce_plan: str | None = None,
        stop_loss_rule: str | None = None,
        custom_markers: List[Dict[str, Any]] | None = None,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """渲染带 AI 确认价位与自定义标注的 100% 离线复盘图。"""
        return self._checkup.render_custom_stock_chart(
            symbol=symbol, name=name, as_of_date=as_of_date, stop_loss=stop_loss, support=support,
            resistance=resistance, buy_price=buy_price, reduce_price=reduce_price,
            advice_summary=advice_summary, buy_plan=buy_plan, reduce_plan=reduce_plan,
            stop_loss_rule=stop_loss_rule, custom_markers=custom_markers, refresh=refresh,
            ensure_chart_fn=self.ensure_stock_chart,
        )

    def get_stock_detail(self, symbol: str, as_of_date: str | None = None, strategy_track: str | None = None) -> Dict[str, Any]:
        """返回单只股票的完整量化/CYQ/缠论结构、AI 决策卡片与离线图地址。"""
        return self._checkup.get_stock_detail(symbol=symbol, as_of_date=as_of_date, strategy_track=strategy_track, ensure_chart_fn=self.ensure_stock_chart)

    def run_stock_checkup(
        self, symbol: str, refresh: bool = True, history_days: int = 365, include_mine: bool = True, strategy_track: str | None = None
    ) -> Dict[str, Any]:
        """执行单股实时体检并生成最新离线缠论图（动态注入模块级 export_czsc_chart_html）。"""
        return self._checkup.run_stock_checkup(
            symbol=symbol, refresh=refresh, history_days=history_days, include_mine=include_mine, strategy_track=strategy_track,
            export_chart_fn=export_czsc_chart_html,
        )

    def get_watchlist(self) -> Dict[str, Any]:
        """读取我的自选股列表（拼接本地最新收盘价、涨跌幅、满仓手数与离线图地址）。"""
        return self._checkup.get_watchlist()

    def add_watchlist_item(self, symbol: str, name: str = "", note: str = "") -> Dict[str, Any]:
        """向我的自选股新增或更新标的。"""
        return self._checkup.add_watchlist_item(symbol=symbol, name=name, note=note)

    def remove_watchlist_item(self, symbol: str) -> Dict[str, Any]:
        """从我的自选股移除标的。"""
        return self._checkup.remove_watchlist_item(symbol=symbol)

    def get_mainline_top15(self, *, as_of_date: str | None = None, concept: str | None = None, short_window: int = 10) -> Dict[str, Any]:
        """读取领涨主线 Top 15 × 概念内 Top 10 每日快照、跨主线共振总榜与 10 日霸榜统计。"""
        return self._checkup.get_mainline_top15(as_of_date=as_of_date, concept=concept, short_window=short_window)

    def refresh_mainline_top15(self, *, as_of_date: str | None = None, force_refresh: bool = False, offline: bool = False) -> Dict[str, Any]:
        """轻量单独刷新当日领涨主线 Top 15 × 概念 Top 10 并原子落库 SQLite 双表。"""
        return self._checkup.refresh_mainline_top15(as_of_date=as_of_date, force_refresh=force_refresh, offline=offline)

    def refresh_hot_lists(self, *, as_of_date: str | None = None, force_refresh: bool = True, offline: bool = False) -> Dict[str, Any]:
        """轻量单独刷新同花顺热股榜与飙升榜 Top 10，并叠加本地行情与共振信号。"""
        return self._checkup.refresh_hot_lists(as_of_date=as_of_date, force_refresh=force_refresh, offline=offline)

    # --- 大盘水位、安全清理与独立打板观察雷达（RadarService） ---
    def refresh_market_regime(self, offline: bool = False) -> Dict[str, Any]:
        """拉取五大宽基日 K 并刷新绿/黄/红大盘水位状态缓存。"""
        return self._radar.refresh_market_regime(offline=offline)

    def cleanup_history(self, keep_chart_days: int = 3, keep_cache_days: int = 3, clear_mock_recs: bool = False) -> Dict[str, Any]:
        """安全清理过期按日缓存、旧 HTML 缠论图与可选 Mock 演练记录。"""
        return self._radar.cleanup_history(keep_chart_days=keep_chart_days, keep_cache_days=keep_cache_days, clear_mock_recs=clear_mock_recs)

    def _limit_up_radar_path(self) -> Path:
        """返回独立打板观察雷达缓存路径。"""
        return self._ctx.limit_up_radar_path()

    def get_limit_up_radar(self) -> Dict[str, Any]:
        """读取最新已落盘的独立打板观察雷达结果。"""
        return self._radar.get_limit_up_radar()

    def scan_limit_up_radar(self, *, trade_date: str | None = None, max_stocks: int = 80, fuyao_override: FuyaoProvider | None = None) -> Dict[str, Any]:
        """扫描全市场主板非 ST 涨停池并落盘独立打板观察雷达结果。"""
        return self._radar.scan_limit_up_radar(trade_date=trade_date, max_stocks=max_stocks, fuyao_override=fuyao_override)

    def get_intraday_surge_radar(self) -> Dict[str, Any]:
        """读取最新已落盘的盘中突发放量拉升 / 试盘反包扫描雷达结果。"""
        return self._radar.get_intraday_surge_radar()

    def scan_intraday_surge_radar(
        self,
        *,
        scope: str = "hot_mainline",
        max_symbols: int = 300,
        fuyao_override: FuyaoProvider | None = None,
        now_override: Any = None,
    ) -> Dict[str, Any]:
        """实时扫描盘中突发放量拉升冲板池与巨量试盘反包池并落盘。"""
        return self._radar.scan_intraday_surge_radar(
            scope=scope,
            max_symbols=max_symbols,
            fuyao_override=fuyao_override,
            now_override=now_override,
        )

    # --- 后台跑批与 Phase 3 AI 研判异步任务（BatchJobRunner） ---
    def _update_job(
        self, job_id: str, *, status: Optional[str] = None, stage: Optional[str] = None,
        progress_pct: Optional[int] = None, log_msg: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None, error: Optional[str] = None,
    ) -> None:
        """线程安全地更新后台任务状态与日志。"""
        self._batch_runner.update_job(job_id, status=status, stage=stage, progress_pct=progress_pct, log_msg=log_msg, result=result, error=error)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """获取指定后台任务状态快照。"""
        return self._batch_runner.get_job(job_id)

    def list_jobs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """按创建时间倒序返回最近后台任务列表。"""
        return self._batch_runner.list_jobs(limit=limit)

    def start_batch_job(
        self, universe: str = "all", sample: int | None = None, symbols: Sequence[str] | None = None,
        batch_size: int | None = None, top_n: int = 20, ai_top: int = 5, export_charts: int = 3,
        skip_sync: bool = False, offline: bool = False, as_of_date: str | None = None,
        include_watchlist: bool = True,
    ) -> Dict[str, Any]:
        """触发后台线程执行 Fuyao 同步 → Phase 2 漏斗 → 导出 pending_ai_pack.json。"""
        return self._batch_runner.start_batch_job(
            universe=universe, sample=sample, symbols=symbols, batch_size=batch_size, top_n=top_n,
            ai_top=ai_top, export_charts=export_charts, skip_sync=skip_sync, offline=offline,
            as_of_date=as_of_date, include_watchlist=include_watchlist,
            refresh_market_fn=self.refresh_market_regime,
        )

    def start_ai_pipeline_job(
        self, *, ai_top: int = 5, mock_llm: bool = False, offline: bool = False,
        as_of_date: str | None = None, symbols: Sequence[str] | None = None,
    ) -> Dict[str, Any]:
        """异步执行 Phase 3 AI 研判与 UMP 裁决流水线。"""
        return self._batch_runner.start_ai_pipeline_job(
            ai_top=ai_top, mock_llm=mock_llm, offline=offline, as_of_date=as_of_date, symbols=symbols
        )

    def start_postmarket_job(
        self, *, mode: str = "bridge_export", universe: str = "all", sample: int | None = None,
        symbols: Sequence[str] | None = None, batch_size: int | None = None, top_n: int = 20,
        ai_top: int = 5, export_charts: int = 3, skip_sync: bool = False, offline: bool = False,
        as_of_date: str | None = None, scan_limit_up: bool = True, ignore_data_gate: bool = False,
        mock_llm: bool = False, include_watchlist: bool = True,
    ) -> Dict[str, Any]:
        """触发双模盘后一站式后台编排（模式 B 导出待研判包 / 模式 A API 全自动闭环）。"""
        return self._batch_runner.start_postmarket_job(
            mode=mode, universe=universe, sample=sample, symbols=symbols, batch_size=batch_size,
            top_n=top_n, ai_top=ai_top, export_charts=export_charts, skip_sync=skip_sync,
            offline=offline, as_of_date=as_of_date, scan_limit_up=scan_limit_up,
            ignore_data_gate=ignore_data_gate, mock_llm=mock_llm, include_watchlist=include_watchlist,
            refresh_market_fn=self.refresh_market_regime, scan_limit_up_fn=self.scan_limit_up_radar,
            ensure_chart_fn=self.ensure_stock_chart, evaluate_backtest_fn=evaluate_recommendations,
        )

    # --- 共享实盘持仓查询与看板人工录入透传（保留于门面直接委托 src.web.portfolio） ---
    def get_portfolio(self, refresh_quotes: bool = False) -> Dict[str, Any]:
        """读取根目录 ../portfolio.md 与 ../trade_log.md，可选刷新 Fuyao 实时估值。"""
        fuyao_client, owns_fuyao = self._build_fuyao_client() if refresh_quotes else (None, False)
        try:
            return get_portfolio_overview(
                settings=self.settings, refresh_quotes=refresh_quotes,
                fuyao_provider=fuyao_client, parquet_store=self.parquet_store,
            )
        finally:
            if owns_fuyao and fuyao_client is not None:
                fuyao_client.close()

    def record_portfolio_trade(
        self, side: str, symbol: str, price: float, shares: int, note: str = "",
        name: str = "", industry: str = "", trade_date: str | None = None, allow_negative_cash: bool = False,
    ) -> Dict[str, Any]:
        """专供 :8866 看板人工录入调用：原子记录实盘成交并同步写回共享账本。"""
        return record_trade(side=side, symbol=symbol, price=price, shares=shares, note=note, name=name, industry=industry, trade_date=trade_date, settings=self.settings, allow_negative_cash=allow_negative_cash)

    def get_trade_log(self, limit_sections: int = 12, limit_trades: int = 50) -> Dict[str, Any]:
        """只读解析根目录 ../trade_log.md 中的结构化实盘成交流水与投研日志。"""
        return parse_trade_log_detail(self.settings.trade_log_md_path, limit_sections=max(1, int(limit_sections)), limit_trades=max(1, int(limit_trades)))

    # --- Bridge 桥接与双轨扣费回测（BacktestFacade，动态注入模块级测试绑定） ---
    def get_pending_ai_pack(self, include_raw: bool = True) -> Dict[str, Any]:
        """读取 data_store/pending_ai_pack.json 摘要与原文。"""
        return self._backtest.get_pending_ai_pack(include_raw=include_raw)

    def import_bridge_decisions(
        self, *, decisions_payload: Any = None, decisions_json: Optional[str] = None, use_local_file: bool = False,
        model_name: str = DEFAULT_ANTIGRAVITY_MODEL, run_backtest: bool = True, strict: bool = True,
    ) -> Dict[str, Any]:
        """导入外部 AI 决策 JSON（动态透传本模块 import_antigravity_decisions 与 self.ensure_stock_chart）。"""
        return self._backtest.import_bridge_decisions(
            decisions_payload=decisions_payload, decisions_json=decisions_json, use_local_file=use_local_file,
            model_name=model_name, run_backtest=run_backtest, strict=strict,
            import_fn=import_antigravity_decisions, ensure_chart_fn=self.ensure_stock_chart,
        )

    def get_backtest_report(self, entry_mode: str = "next_open", include_mock: bool = True, prompt_hash: str | None = None, as_of_date: str | None = None) -> Dict[str, Any]:
        """单次离线核算并合并返回回测汇总与逐笔明细（动态透传模块级 evaluate_recommendations）。"""
        return self._backtest.get_backtest_report(entry_mode=entry_mode, include_mock=include_mock, prompt_hash=prompt_hash, as_of_date=as_of_date, evaluate_fn=evaluate_recommendations)

    def get_backtest_summary(self, entry_mode: str = "next_open", include_mock: bool = True, prompt_hash: str | None = None, as_of_date: str | None = None) -> Dict[str, Any]:
        """返回历史推荐回测分组统计摘要（向后兼容端点）。"""
        return self.get_backtest_report(entry_mode=entry_mode, include_mock=include_mock, prompt_hash=prompt_hash, as_of_date=as_of_date)["summary"]

    def get_backtest_records(self, entry_mode: str = "next_open", include_mock: bool = True, prompt_hash: str | None = None, as_of_date: str | None = None) -> Dict[str, Any]:
        """返回历史推荐逐笔与 Hybrid 主升追踪明细（向后兼容端点）。"""
        return self.get_backtest_report(entry_mode=entry_mode, include_mock=include_mock, prompt_hash=prompt_hash, as_of_date=as_of_date)["records"]

    def get_limit_up_backtest_report(self, start_date: str | None = None, end_date: str | None = None, horizons: Sequence[int] = DEFAULT_LIMIT_UP_HORIZONS, slippage_pct: float | None = None, use_calm_gap: bool = True) -> Dict[str, Any]:
        """只读离线核算并返回独立打板观察雷达胜率自证回测报告。"""
        return self._backtest.get_limit_up_backtest_report(start_date=start_date, end_date=end_date, horizons=horizons, slippage_pct=slippage_pct, use_calm_gap=use_calm_gap, evaluate_limit_up_fn=evaluate_limit_up_signals)

    def get_top20_backtest_report(self, *, entry_mode: str = "next_open", window_days: int = 20, calm_gap_only: bool = False) -> Dict[str, Any]:
        """只读离线核算并返回主线 Top 20 频次分层与高频龙头轨迹自证回测报告。"""
        return self._backtest.get_top20_backtest_report(entry_mode=entry_mode, window_days=window_days, calm_gap_only=calm_gap_only)

    def backfill_top20_history(self, *, lookback_days: int = 20, force_overwrite: bool = False) -> Dict[str, Any]:
        """零前视离线回补近 N 个完整交易日的主线 Top 20 历史归档。"""
        return self._backtest.backfill_top20_history(lookback_days=lookback_days, force_overwrite=force_overwrite)

    def get_mainline_backtest_report(self, *, entry_mode: str = "next_open", lookback_days: int = 60, calm_gap_only: bool = False, short_window: int = 10) -> Dict[str, Any]:
        """只读离线核算领涨主线 Top 15 × 概念内 Top 10 的四维分组扣费追踪回测报告。"""
        return self._backtest.get_mainline_backtest_report(entry_mode=entry_mode, lookback_days=lookback_days, calm_gap_only=calm_gap_only, short_window=short_window)

    # --- 每日 3 分钟聚焦行动台（FocusService 薄代理） ---
    def get_focus_plan(self, *, as_of_date: str | None = None, auto_build: bool = True, max_picks: int = 4) -> Dict[str, Any]:
        """读取或实时兜底生成每日 3 分钟聚焦行动台计划（只读实盘账本）。"""
        return self._focus.get_focus_plan(as_of_date=as_of_date, auto_build=auto_build, max_picks=max_picks)

    def refresh_focus_plan(self, *, as_of_date: str | None = None, max_picks: int = 4) -> Dict[str, Any]:
        """基于本地六大候选池、AI 决策与实盘账本状态重新生成并落盘每日聚焦行动台。"""
        return self._focus.refresh_focus_plan(as_of_date=as_of_date, max_picks=max_picks, save_to_disk=True)

    def export_focus_ai_review_pack(self, *, as_of_date: str | None = None, max_attack_candidates: int = 15) -> Dict[str, Any]:
        """导出六池精筛 AI 终审包（Top 15 进攻 + 全部自选）与 Antigravity 终审提示词。"""
        return self._focus.export_ai_review_pack(as_of_date=as_of_date, max_attack_candidates=max_attack_candidates)
