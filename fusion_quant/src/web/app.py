"""FastAPI 本地交互式复盘看板服务端（含 4 项实时操作 API、任务进度轮询与共享持仓记账）。"""

from __future__ import annotations

import argparse
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.backtest.evaluator import VALID_ENTRY_MODES
from src.config import AppSettings, get_settings
from src.data.universe import UniversePolicy

from .service import DashboardService

# 显式注册 .js MIME 类型，防止 Windows 注册表返回 text/plain 导致浏览器拒绝加载 ES Module
mimetypes.add_type("application/javascript", ".js")

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_CHART_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.html$")
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#0f172a"/>'
    '<path d="M5 23 L12 16 L17 19 L27 8" fill="none" stroke="#38bdf8" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="27" cy="8" r="2.6" fill="#ef4444"/>'
    "</svg>"
)


class CheckupRequest(BaseModel):
    """单股实时体检 + 缠论图请求体。"""

    symbol: str = Field(..., min_length=6, description="股票代码，如 600487.SH 或 600487")
    refresh: bool = Field(default=True, description="是否实时走 Fuyao 主源刷新最新日 K 与估值快照")
    history_days: int = Field(default=365, ge=90, le=1800, description="日 K 回溯自然天数")
    include_mine: bool = Field(default=True, description="是否同步执行通达信扫雷")
    strategy_track: Optional[str] = Field(default=None, description="可选策略轨道：v2_trend / burst_swing")


class RefreshMarketRequest(BaseModel):
    """刷新大盘水位请求体。"""

    offline: bool = Field(default=False, description="仅使用本地已缓存宽基 Parquet（不发外网请求）")


class CleanupRequest(BaseModel):
    """历史数据安全清理请求体。"""

    keep_chart_days: int = Field(default=3, ge=0, le=90, description="保留最近 N 个交易日的离线 HTML 缠论图")
    keep_cache_days: int = Field(default=3, ge=0, le=90, description="保留最近 N 天的按日防反爬缓存")
    clear_mock_recs: bool = Field(
        default=False,
        description="是否同时清除 SQLite 中 is_mock=1 的演练推荐记录（绝不删除真实推荐）",
    )


class RunBatchRequest(BaseModel):
    """一键 Fuyao 后台跑批请求体（默认同步全市场沪深主板非 ST 池，保留 sample 供调试）。"""

    universe: str = Field(
        default="all",
        description="同步股票池范围：all=全市场可交易池（默认按配置过滤沪深主板非ST），sample=调试样本池",
    )
    sample: Optional[int] = Field(
        default=None,
        ge=1,
        le=5000,
        description="可选调试样本股数量（传入正整数时自动切换为 sample 模式）",
    )
    symbols: Optional[List[str]] = Field(default=None, description="可选显式股票列表（最高优先）")
    batch_size: Optional[int] = Field(
        default=None,
        ge=10,
        le=1000,
        description="可选分批落盘粒度（每同步 N 只写盘 Parquet 与 SQLite 水位线，默认读取配置 200）",
    )
    top_n: int = Field(default=20, ge=1, le=100, description="Phase 2 漏斗输出 Top 候选数")
    ai_top: int = Field(default=5, ge=1, le=30, description="导出 pending_ai_pack.json 的候选数")
    export_charts: int = Field(default=3, ge=0, le=20, description="自动导出离线 HTML 缠论图数量")
    skip_sync: bool = Field(default=False, description="跳过在线同步直接复用本地 Parquet")
    offline: bool = Field(default=False, description="纯离线跑批（不发外部行情/新闻/估值请求）")
    as_of_date: Optional[str] = Field(default=None, description="可选历史截断日期 YYYY-MM-DD")
    include_watchlist: bool = Field(default=True, description="是否将我的自选池标的合并纳入待研判导出包")


class PortfolioTradeRequest(BaseModel):
    """实盘买入/卖出成交原子记账请求体。"""

    side: str = Field(..., description="交易方向：buy 或 sell")
    symbol: str = Field(..., min_length=6, description="股票代码，如 600487.SH")
    price: float = Field(..., gt=0, description="成交均价（元）")
    shares: int = Field(..., gt=0, description="成交股数（正整数，如 100）")
    name: str = Field(default="", description="可选证券名称")
    industry: str = Field(default="", description="可选所属行业/主线")
    note: str = Field(default="", description="成交理由、止损位或处置定性")
    trade_date: Optional[str] = Field(default=None, description="可选成交日期 YYYY-MM-DD（默认今日）")
    allow_negative_cash: bool = Field(default=False, description="是否允许可用现金为负（补账场景）")


class RunAIRequest(BaseModel):
    """Phase 3 AI 研判后台任务请求体。"""

    ai_top: int = Field(default=5, ge=1, le=20, description="研判前 N 只候选股")
    mock_llm: bool = Field(default=False, description="是否使用零费用确定性 MockLLM 演练")
    offline: bool = Field(default=False, description="是否仅用本地缓存离线运行")
    as_of_date: Optional[str] = Field(default=None, description="可选历史截断日期 YYYY-MM-DD")
    symbols: Optional[List[str]] = Field(default=None, description="可选指定股票代码列表")


class PostmarketRunRequest(BaseModel):
    """双模盘后一站式编排请求体（模式 B 桥接导出 / 模式 A API 全自动闭环）。"""

    mode: Literal["bridge_export", "api_full"] = Field(
        default="bridge_export",
        description="盘后模式：bridge_export=模式B零API桥接导出，api_full=模式A全自动API闭环",
    )
    universe: Literal["all", "sample", "explicit"] = Field(
        default="all",
        description="同步股票池范围：all=全市场沪深主板非ST，sample=调试样本池，explicit=显式指定代码",
    )
    sample: Optional[int] = Field(default=None, ge=1, le=5000, description="可选调试样本数量")
    symbols: Optional[List[str]] = Field(default=None, description="可选显式股票列表")
    batch_size: Optional[int] = Field(default=None, ge=10, le=1000, description="可选分批落盘粒度")
    top_n: int = Field(default=20, ge=1, le=100, description="Phase 2 三级漏斗输出 Top 候选数")
    ai_top: int = Field(default=5, ge=1, le=30, description="AI 研判或导出待研判包候选数")
    export_charts: int = Field(default=3, ge=0, le=20, description="Phase 2 自动导出离线缠论图数量")
    skip_sync: bool = Field(default=False, description="跳过在线行情同步复用本地 Parquet")
    offline: bool = Field(default=False, description="纯离线运行（不发任何外部网络请求）")
    as_of_date: Optional[str] = Field(default=None, description="可选历史截断日期 YYYY-MM-DD")
    scan_limit_up: bool = Field(default=True, description="是否同步执行独立打板观察雷达扫描与回测反哺 UMP")
    ignore_data_gate: bool = Field(default=False, description="是否显式绕过全市场覆盖率数据门禁阻断")
    mock_llm: bool = Field(default=False, description="模式 A 下是否启用零费用 MockLLM 演练")
    include_watchlist: bool = Field(default=True, description="是否将我的自选池标的与主线 Top N 合并纳入 AI 研判/导出包")


class BridgeImportRequest(BaseModel):
    """Bridge 外部 AI 决策 JSON 导入请求体。"""

    decisions_payload: Any = Field(default=None, description="已解析的 JSON 决策对象或列表")
    decisions_json: Optional[str] = Field(default=None, description="粘贴的原始 JSON 字符串")
    use_local_file: bool = Field(default=False, description="是否直接导入本地 data_store/antigravity_decisions.json")
    model_name: str = Field(default="antigravity-gemini", description="写入 SQLite 的模型标识名")
    run_backtest: bool = Field(default=True, description="导入后是否立即刷新短线扣费回测")
    strict: bool = Field(default=True, description="是否开启严格模式（单条异常即中断）")


class ScanLimitUpRequest(BaseModel):
    """反量化打板观察雷达扫描请求体。"""

    trade_date: Optional[str] = Field(default=None, description="可选交易日 YYYY-MM-DD（默认最新有效交易日）")
    max_stocks: int = Field(default=80, ge=1, le=200, description="最多拉取 K 线的主板非 ST 涨停股数量上限")


class ScanIntradaySurgeRequest(BaseModel):
    """盘中突发放量拉升 / 首板起爆与试盘反包扫描请求体。"""

    scope: Literal["hot_mainline", "mainboard_active"] = Field(
        default="hot_mainline",
        description="扫描池范围：hot_mainline=热股飙升+领涨主线+自选极速池；mainboard_active=全主板近5日高活性池",
    )
    max_symbols: int = Field(default=300, ge=20, le=600, description="最多拉取实时快照的主板非 ST 标的数")


class WatchlistAddRequest(BaseModel):
    """新增或更新自选股请求体。"""

    symbol: str = Field(..., min_length=6, description="股票代码，如 600584.SH 或 600584")
    name: str = Field(default="", description="可选证券名称")
    note: str = Field(default="", description="可选自选备注/强弱标签")


class FocusPlanRefreshRequest(BaseModel):
    """刷新每日 3 分钟聚焦行动台请求体。"""

    as_of_date: Optional[str] = Field(default=None, description="可选基准交易日 YYYY-MM-DD")
    max_picks: int = Field(default=4, ge=1, le=6, description="收口输出的焦点股数量上限（默认 4）")


class BackfillTop20Request(BaseModel):
    """主线 Top 20 零前视历史回补请求体。"""

    lookback_days: int = Field(default=20, ge=1, le=60, description="回补最近 N 个完整交易日（默认 20）")
    force_overwrite: bool = Field(default=False, description="是否强制重算并覆盖已有历史日期")


class RefreshMainlineRequest(BaseModel):
    """领涨主线 Top 15 × 概念内 Top 10 轻量刷新请求体。"""

    as_of_date: Optional[str] = Field(default=None, description="可选交易日 YYYY-MM-DD（默认最新行情日）")
    force_refresh: bool = Field(default=False, description="是否忽略当日概念缓存强制重新拉取")
    offline: bool = Field(default=False, description="是否纯离线模式（仅复用本地缓存）")


class ChartAnnotateRequest(BaseModel):
    """离线复盘图 AI 确认价位、建议卡片与自定义标注请求体。"""

    name: Optional[str] = Field(default=None, description="可选股票名称")
    as_of_date: Optional[str] = Field(default=None, description="可选截断日期 YYYY-MM-DD")
    stop_loss: Optional[float] = Field(default=None, gt=0.0, description="AI 确认硬止损位")
    support: Optional[float] = Field(default=None, gt=0.0, description="AI 确认支撑位")
    resistance: Optional[float] = Field(default=None, gt=0.0, description="AI 确认压力位")
    buy_price: Optional[float] = Field(default=None, gt=0.0, description="AI 确认参考买点")
    reduce_price: Optional[float] = Field(default=None, gt=0.0, description="AI 确认减仓/止盈价位")
    advice_summary: Optional[str] = Field(default=None, description="AI 确认一句话定调")
    buy_plan: Optional[str] = Field(default=None, description="AI 确认买点剧本")
    reduce_plan: Optional[str] = Field(default=None, description="AI 确认减仓止盈剧本")
    stop_loss_rule: Optional[str] = Field(default=None, description="AI 确认止损防守纪律")
    custom_markers: Optional[List[Dict[str, Any]]] = Field(default=None, description="指定交易日 AI 自定义标注列表")
    refresh: bool = Field(default=False, description="是否强制刷新最新行情")


def create_app(
    settings: AppSettings | None = None,
    service: DashboardService | None = None,
) -> FastAPI:
    """构建 FastAPI 交互式复盘看板应用实例（支持传入隔离测试配置与预构造服务层）。"""
    cfg = settings or (service.settings if service is not None else get_settings())
    cfg.ensure_directories()
    svc = service or DashboardService(settings=cfg)

    app = FastAPI(
        title="2 万元主板小资金进攻雷达与复盘看板",
        version="2.0.0",
        description="零运维本地 A 股主板主线高弹性进攻控制台：单票满仓手数测算、T+1 执行计划、czsc==1.0.2 缠论图、短线扣费硬止损回测与实盘持仓记账",
    )
    app.state.settings = cfg
    app.state.dashboard_service = svc

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _prevent_stale_static_cache(request: Request, call_next: Any) -> Response:
        """强制浏览器每次刷新对首页与静态资源做协商校验，防止 HTML 与 JS/CSS 版本撕裂。"""
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers.setdefault("Cache-Control", "no-cache, must-revalidate")
        return resp

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="前端页面 index.html 不存在")
        return FileResponse(index_file, media_type="text/html; charset=utf-8")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        """返回内联 SVG 看板图标，消除浏览器默认 /favicon.ico 404 日志。"""
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/charts/{filename}", include_in_schema=False)
    def serve_chart_html(filename: str) -> FileResponse:
        """安全托管离线 lightweight-charts HTML 复盘图（严防路径穿越）。"""
        if not _SAFE_CHART_FILENAME_RE.match(filename) or ".." in filename:
            raise HTTPException(status_code=400, detail="非法的图表文件名")
        charts_root = cfg.charts_dir.resolve()
        target = (charts_root / filename).resolve()
        if target.parent != charts_root or not target.exists():
            raise HTTPException(status_code=404, detail=f"图表文件不存在: {filename}")
        # 禁止浏览器强缓存离线复盘图，确保模板升级或重建后立即生效
        return FileResponse(
            target,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    def api_health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "data_store_dir": str(cfg.data_store_dir),
            "default_entry_mode": cfg.backtest_entry_mode,
            "fuyao_configured": bool(cfg.fuyao_api_key.strip()),
            "universe_policy": UniversePolicy.from_settings(cfg).to_dict(),
        }

    @app.get("/api/overview")
    def api_overview() -> Dict[str, Any]:
        return svc.get_overview()

    @app.get("/api/focus-plan")
    def api_focus_plan_get(
        as_of_date: str | None = Query(default=None, description="可选评估日期 YYYY-MM-DD"),
        auto_build: bool = Query(default=True, description="未落盘时是否基于本地四池实时生成兜底计划"),
        max_picks: int = Query(default=4, ge=1, le=6, description="聚焦标的数上限（默认 4）"),
    ) -> Dict[str, Any]:
        """读取或实时兜底生成「每日 3 分钟聚焦行动台」（只读感知空仓/持仓，聚焦 3~4 支高优先级标的）。"""
        return svc.get_focus_plan(as_of_date=as_of_date, auto_build=auto_build, max_picks=max_picks)

    @app.post("/api/focus-plan/refresh")
    def api_focus_plan_refresh(req: FocusPlanRefreshRequest | None = None) -> Dict[str, Any]:
        """按当前 portfolio.md 状态与六大候选池、最新 AI 决策立即重算并落盘每日聚焦行动台。"""
        payload = req or FocusPlanRefreshRequest()
        plan = svc.refresh_focus_plan(as_of_date=payload.as_of_date, max_picks=payload.max_picks)
        return {"exists": True, "file": "daily_focus_plan.json", "plan": plan}

    @app.post("/api/focus-plan/export-ai-review")
    def api_focus_plan_export_ai_review(req: FocusPlanRefreshRequest | None = None) -> Dict[str, Any]:
        """导出六池精筛 AI 终审包（Top 15 进攻 + 全部自选）与 Antigravity 终审提示词。"""
        payload = req or FocusPlanRefreshRequest()
        return svc.export_focus_ai_review_pack(as_of_date=payload.as_of_date)

    @app.get("/api/candidates")
    def api_candidates(
        as_of_date: str | None = Query(default=None, description="评估日期 YYYY-MM-DD"),
        ump_status: str | None = Query(default=None, description="UMP 裁决筛选：all/pass/downgrade/veto"),
        final_rating: str | None = Query(default=None, description="最终评级筛选"),
        include_mock: bool = Query(default=True, description="是否包含 --mock-llm 演练记录"),
        pool: Literal["v2_trend", "burst_swing"] = Query(default="v2_trend", description="候选池轨道：v2_trend=稳健主线池 / burst_swing=短线爆发池"),
    ) -> Dict[str, Any]:
        return svc.get_daily_candidates(
            as_of_date=as_of_date,
            ump_status=ump_status,
            final_rating=final_rating,
            include_mock=include_mock,
            pool=pool,
        )

    @app.get("/api/watchlist")
    def api_watchlist_get() -> Dict[str, Any]:
        """读取我的自选股列表（拼接最新收盘价、涨跌幅、满仓手数与离线缠论图）。"""
        return svc.get_watchlist()

    @app.post("/api/watchlist")
    def api_watchlist_add(req: WatchlistAddRequest) -> Dict[str, Any]:
        """新增或更新一只自选股。"""
        try:
            return svc.add_watchlist_item(symbol=req.symbol, name=req.name, note=req.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/watchlist/{symbol}")
    def api_watchlist_delete(symbol: str) -> Dict[str, Any]:
        """从自选股池中移出指定标的。"""
        try:
            return svc.remove_watchlist_item(symbol=symbol)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/stocks/{symbol}")
    def api_stock_detail(
        symbol: str,
        as_of_date: str | None = Query(default=None, description="可选历史截断日期 YYYY-MM-DD"),
        strategy_track: str | None = Query(default=None, description="可选策略轨道：v2_trend / burst_swing"),
    ) -> Dict[str, Any]:
        try:
            return svc.get_stock_detail(symbol=symbol, as_of_date=as_of_date, strategy_track=strategy_track)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/stocks/{symbol}/chart")
    def api_stock_chart(
        symbol: str,
        as_of_date: str | None = Query(default=None, description="可选截断日期 YYYY-MM-DD"),
        format: str = Query(default="redirect", description="redirect 直接跳转 HTML 图，json 返回元信息"),
    ) -> Any:
        try:
            chart_path = svc.ensure_stock_chart(symbol=symbol, as_of_date=as_of_date)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        chart_url = f"/charts/{chart_path.name}"
        if format.lower() == "json":
            return {"symbol": symbol, "chart_file": chart_path.name, "chart_url": chart_url}
        return RedirectResponse(url=chart_url, status_code=307)

    @app.post("/api/stocks/{symbol}/chart/annotate")
    def api_stock_chart_annotate(symbol: str, req: ChartAnnotateRequest) -> Dict[str, Any]:
        """向指定标的离线复盘图叠加 AI 自定义标注、确认价位线与操作建议卡片。"""
        try:
            return svc.render_custom_stock_chart(
                symbol=symbol,
                name=req.name,
                as_of_date=req.as_of_date,
                stop_loss=req.stop_loss,
                support=req.support,
                resistance=req.resistance,
                buy_price=req.buy_price,
                reduce_price=req.reduce_price,
                advice_summary=req.advice_summary,
                buy_plan=req.buy_plan,
                reduce_plan=req.reduce_plan,
                stop_loss_rule=req.stop_loss_rule,
                custom_markers=req.custom_markers,
                refresh=req.refresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # =====================================================================
    # 控制台 4 项实时交互操作 API
    # =====================================================================
    @app.post("/api/actions/checkup")
    def api_action_checkup(req: CheckupRequest) -> Dict[str, Any]:
        """实时单股体检 + 离线 HTML 缠论图生成。"""
        try:
            return svc.run_stock_checkup(
                symbol=req.symbol,
                refresh=req.refresh,
                history_days=req.history_days,
                include_mine=req.include_mine,
                strategy_track=req.strategy_track,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/actions/refresh-market")
    def api_action_refresh_market(req: RefreshMarketRequest | None = None) -> Dict[str, Any]:
        """拉取五大主要宽基指数，计算 MA20 站上家数与大盘水位（绿/黄/红）。"""
        payload = req or RefreshMarketRequest()
        return svc.refresh_market_regime(offline=payload.offline)

    @app.post("/api/actions/cleanup")
    def api_action_cleanup(req: CleanupRequest | None = None) -> Dict[str, Any]:
        """一键安全清理过期按日缓存、旧 HTML 缠论图与可选 Mock 推荐（绝不误删真实数据）。"""
        payload = req or CleanupRequest()
        return svc.cleanup_history(
            keep_chart_days=payload.keep_chart_days,
            keep_cache_days=payload.keep_cache_days,
            clear_mock_recs=payload.clear_mock_recs,
        )

    @app.post("/api/actions/run-batch")
    def api_action_run_batch(req: RunBatchRequest | None = None) -> Dict[str, Any]:
        """一键触发后台任务执行「Fuyao 全主板同步 → Phase 2 三级漏斗 → 导出 pending_ai_pack.json」。"""
        payload = req or RunBatchRequest()
        return svc.start_batch_job(
            universe=payload.universe,
            sample=payload.sample,
            symbols=payload.symbols,
            batch_size=payload.batch_size,
            top_n=payload.top_n,
            ai_top=payload.ai_top,
            export_charts=payload.export_charts,
            skip_sync=payload.skip_sync,
            offline=payload.offline,
            as_of_date=payload.as_of_date,
            include_watchlist=payload.include_watchlist,
        )

    @app.get("/api/actions/jobs/{job_id}")
    def api_action_job_status(job_id: str) -> Dict[str, Any]:
        """轮询后台跑批任务的实时进度、日志与完成结果。"""
        job = svc.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"未找到后台任务: {job_id}")
        return job

    @app.get("/api/actions/jobs")
    def api_action_jobs_list(limit: int = Query(default=10, ge=1, le=50)) -> Dict[str, Any]:
        """查看最近后台跑批与 AI 研判任务列表。"""
        jobs = svc.list_jobs(limit=limit)
        return {"count": len(jobs), "jobs": jobs}

    @app.post("/api/actions/run-ai")
    def api_action_run_ai(req: RunAIRequest | None = None) -> Dict[str, Any]:
        """启动 Phase 3 AI 研判后台任务（支持真实 LLM 或 Mock 演练）。"""
        payload = req or RunAIRequest()
        try:
            return svc.start_ai_pipeline_job(
                ai_top=payload.ai_top,
                mock_llm=payload.mock_llm,
                offline=payload.offline,
                as_of_date=payload.as_of_date,
                symbols=payload.symbols,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/actions/run-postmarket")
    def api_action_run_postmarket(req: PostmarketRunRequest | None = None) -> Dict[str, Any]:
        """启动双模盘后一站式编排任务（模式 B 导出待研判包与核查指令 / 模式 A API 全自动闭环）。"""
        payload = req or PostmarketRunRequest()
        if payload.mode == "api_full" and not payload.mock_llm and not cfg.llm_api_key.strip():
            raise HTTPException(
                status_code=400,
                detail="模式 A（API 全自动）未配置 LLM_API_KEY；请先配置 Key、勾选 Mock 演练，或使用模式 B 桥接导出。",
            )
        try:
            return svc.start_postmarket_job(
                mode=payload.mode,
                universe=payload.universe,
                sample=payload.sample,
                symbols=payload.symbols,
                batch_size=payload.batch_size,
                top_n=payload.top_n,
                ai_top=payload.ai_top,
                export_charts=payload.export_charts,
                skip_sync=payload.skip_sync,
                offline=payload.offline,
                as_of_date=payload.as_of_date,
                scan_limit_up=payload.scan_limit_up,
                ignore_data_gate=payload.ignore_data_gate,
                mock_llm=payload.mock_llm,
                include_watchlist=payload.include_watchlist,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # =====================================================================
    # 独立反量化打板观察雷达 API
    # =====================================================================
    @app.get("/api/limit-up/radar")
    def api_limit_up_radar() -> Dict[str, Any]:
        """读取最新已落盘的独立打板观察雷达池（四大雷区 + M1/M2/M3，单票满仓口径）。"""
        return svc.get_limit_up_radar()

    @app.get("/api/limit-up/backtest")
    def api_limit_up_backtest(
        start_date: str | None = Query(default=None, description="起始交易日 YYYY-MM-DD"),
        end_date: str | None = Query(default=None, description="截止交易日 YYYY-MM-DD"),
        use_calm_gap: bool = Query(default=True, description="扫板确认轨是否启用模型专属竞价区间过滤"),
    ) -> Dict[str, Any]:
        """只读核算独立打板观察雷达历史信号（M1+/M1/M2/M3 及对照组）的扣费自证回测绩效。"""
        return svc.get_limit_up_backtest_report(
            start_date=start_date,
            end_date=end_date,
            use_calm_gap=use_calm_gap,
        )

    @app.post("/api/actions/scan-limit-up")
    def api_action_scan_limit_up(req: ScanLimitUpRequest | None = None) -> Dict[str, Any]:
        """执行当日全市场沪深主板非 ST 涨停池扫描，过滤纯技术七大雷区并生成黄金模型观察池。"""
        payload = req or ScanLimitUpRequest()
        try:
            return svc.scan_limit_up_radar(
                trade_date=payload.trade_date,
                max_stocks=payload.max_stocks,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/limit-up/intraday-surge")
    def api_limit_up_intraday_surge() -> Dict[str, Any]:
        """读取最新落盘的盘中突发放量拉升 / 试盘反包扫描雷达结果。"""
        return svc.get_intraday_surge_radar()

    @app.post("/api/actions/scan-intraday-surge")
    def api_action_scan_intraday_surge(req: ScanIntradaySurgeRequest | None = None) -> Dict[str, Any]:
        """触发实时盘中突发放量起爆与巨量长上影试盘反包扫描（去财报化，仅留扫雷红牌）。"""
        payload = req or ScanIntradaySurgeRequest()
        try:
            return svc.scan_intraday_surge_radar(
                scope=payload.scope,
                max_symbols=payload.max_symbols,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # =====================================================================
    # Bridge 桥接查看与导入 API
    # =====================================================================
    @app.get("/api/bridge/pending-pack")
    def api_bridge_pending_pack(
        include_raw: bool = Query(default=True, description="是否附带完整 pending_ai_pack JSON 原文"),
    ) -> Dict[str, Any]:
        """读取 data_store/pending_ai_pack.json 摘要与内容。"""
        return svc.get_pending_ai_pack(include_raw=include_raw)

    @app.post("/api/bridge/import")
    def api_bridge_import(req: BridgeImportRequest) -> Dict[str, Any]:
        """导入外部 AI 决策 JSON，强制通过 Schema + UMP 校验、写入 SQLite 并刷新回测。"""
        try:
            return svc.import_bridge_decisions(
                decisions_payload=req.decisions_payload,
                decisions_json=req.decisions_json,
                use_local_file=req.use_local_file,
                model_name=req.model_name,
                run_backtest=req.run_backtest,
                strict=req.strict,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # =====================================================================
    # 共享实盘持仓与成交原子记账 API
    # =====================================================================
    @app.get("/api/portfolio")
    def api_portfolio_get(
        refresh_quotes: bool = Query(default=False, description="是否走 Fuyao 快照计算实时市值与浮盈亏"),
    ) -> Dict[str, Any]:
        return svc.get_portfolio(refresh_quotes=refresh_quotes)

    @app.get("/api/portfolio/trades")
    def api_portfolio_trades(
        limit_sections: int = Query(default=12, ge=1, le=50, description="返回最近日志分节数"),
        limit_trades: int = Query(default=50, ge=1, le=200, description="返回最近结构化实盘成交笔数"),
    ) -> Dict[str, Any]:
        """解析 ../trade_log.md 并返回实盘成交流水与近期投研跟踪日志。"""
        return svc.get_trade_log(limit_sections=limit_sections, limit_trades=limit_trades)

    @app.post("/api/portfolio/trade")
    def api_portfolio_trade(req: PortfolioTradeRequest) -> Dict[str, Any]:
        """原子记录一笔买入/卖出成交，同步写回 ../portfolio.md 与 ../trade_log.md。"""
        try:
            return svc.record_portfolio_trade(
                side=req.side,
                symbol=req.symbol,
                price=req.price,
                shares=req.shares,
                note=req.note,
                name=req.name,
                industry=req.industry,
                trade_date=req.trade_date,
                allow_negative_cash=req.allow_negative_cash,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # =====================================================================
    # 历史推荐回测 API
    # =====================================================================
    @app.get("/api/backtest/report")
    def api_backtest_report(
        entry_mode: str = Query(default=cfg.backtest_entry_mode, description="next_open 或 as_of_close"),
        include_mock: bool = Query(default=True, description="是否包含 Mock 演练推荐"),
        prompt_hash: str | None = Query(default=None, description="按模板 SHA-256 过滤"),
        as_of_date: str | None = Query(default=None, description="按单日评估日过滤"),
    ) -> Dict[str, Any]:
        if entry_mode not in VALID_ENTRY_MODES:
            raise HTTPException(
                status_code=400, detail=f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}"
            )
        return svc.get_backtest_report(
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=prompt_hash,
            as_of_date=as_of_date,
        )

    @app.get("/api/backtest/summary")
    def api_backtest_summary(
        entry_mode: str = Query(default=cfg.backtest_entry_mode, description="next_open 或 as_of_close"),
        include_mock: bool = Query(default=True, description="是否包含 Mock 演练推荐"),
        prompt_hash: str | None = Query(default=None, description="按模板 SHA-256 过滤"),
        as_of_date: str | None = Query(default=None, description="按单日评估日过滤"),
    ) -> Dict[str, Any]:
        if entry_mode not in VALID_ENTRY_MODES:
            raise HTTPException(
                status_code=400, detail=f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}"
            )
        return svc.get_backtest_summary(
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=prompt_hash,
            as_of_date=as_of_date,
        )

    @app.get("/api/backtest/records")
    def api_backtest_records(
        entry_mode: str = Query(default=cfg.backtest_entry_mode, description="next_open 或 as_of_close"),
        include_mock: bool = Query(default=True, description="是否包含 Mock 演练推荐"),
        prompt_hash: str | None = Query(default=None, description="按模板 SHA-256 过滤"),
        as_of_date: str | None = Query(default=None, description="按单日评估日过滤"),
    ) -> Dict[str, Any]:
        if entry_mode not in VALID_ENTRY_MODES:
            raise HTTPException(
                status_code=400, detail=f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}"
            )
        return svc.get_backtest_records(
            entry_mode=entry_mode,
            include_mock=include_mock,
            prompt_hash=prompt_hash,
            as_of_date=as_of_date,
        )

    @app.get("/api/backtest/top20")
    def api_backtest_top20(
        entry_mode: str = Query(default=cfg.backtest_entry_mode, description="next_open 或 as_of_close"),
        window_days: int = Query(default=20, ge=1, le=60, description="回测评估交易日窗口"),
        calm_gap_only: bool = Query(default=False, description="是否叠加 T+1 竞价冷静区间 [-1.5%, +2.0%]"),
    ) -> Dict[str, Any]:
        """返回主线 Top 20 按 10 日入选频次、排名段与 MA5 乖离率分层的扣费自证回测及高频龙头轨迹榜。"""
        if entry_mode not in VALID_ENTRY_MODES:
            raise HTTPException(
                status_code=400, detail=f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}"
            )
        return svc.get_top20_backtest_report(
            entry_mode=entry_mode,
            window_days=window_days,
            calm_gap_only=calm_gap_only,
        )

    @app.post("/api/actions/backfill-top20")
    def api_action_backfill_top20(req: BackfillTop20Request | None = None) -> Dict[str, Any]:
        """一键零前视离线回补近 N 个完整交易日的主线 Top 20 历史归档。"""
        payload = req or BackfillTop20Request()
        return svc.backfill_top20_history(
            lookback_days=payload.lookback_days,
            force_overwrite=payload.force_overwrite,
        )

    # =====================================================================
    # 领涨主线 Top 15 × 概念内 Top 10 查询、轻量刷新与追踪回测 API
    # =====================================================================
    @app.get("/api/mainline/top15")
    def api_mainline_top15(
        as_of_date: str | None = Query(default=None, description="评估交易日 YYYY-MM-DD（默认最新归档日）"),
        concept: str | None = Query(default=None, description="可选筛选指定概念名称"),
        short_window: int = Query(default=10, ge=1, le=30, description="持续性统计窗口交易日数（默认 10）"),
    ) -> Dict[str, Any]:
        """读取指定交易日领涨主线 Top 15 及其各概念 Top 10、跨主线共振总榜与 10 日霸榜概念榜。"""
        return svc.get_mainline_top15(
            as_of_date=as_of_date,
            concept=concept,
            short_window=short_window,
        )

    @app.post("/api/mainline/refresh")
    def api_mainline_refresh(req: RefreshMainlineRequest | None = None) -> Dict[str, Any]:
        """轻量单独刷新当日领涨主线 Top 15 × 概念内 Top 10 并原子落库 SQLite 双表。"""
        payload = req or RefreshMainlineRequest()
        try:
            return svc.refresh_mainline_top15(
                as_of_date=payload.as_of_date,
                force_refresh=payload.force_refresh,
                offline=payload.offline,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/market-intel/refresh-hot")
    def api_market_intel_refresh_hot(req: RefreshMainlineRequest | None = None) -> Dict[str, Any]:
        """轻量单独刷新同花顺热股榜与飙升榜 Top 10，并叠加本地最新行情与双榜共振信号。"""
        payload = req or RefreshMainlineRequest(force_refresh=True)
        try:
            return svc.refresh_hot_lists(
                as_of_date=payload.as_of_date,
                force_refresh=payload.force_refresh,
                offline=payload.offline,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/backtest/mainline")
    def api_backtest_mainline(
        entry_mode: str = Query(default=cfg.backtest_entry_mode, description="next_open 或 as_of_close"),
        lookback_days: int = Query(default=60, ge=1, le=180, description="回测追踪归档交易日上限"),
        calm_gap_only: bool = Query(default=False, description="是否叠加 T+1 竞价冷静区间 [-1.5%, +2.0%]"),
    ) -> Dict[str, Any]:
        """返回领涨主线 Top 15 × 概念 Top 10 的四维分组（排名段/V2达标/跨主线共振/概念持续性）扣费追踪回测。"""
        if entry_mode not in VALID_ENTRY_MODES:
            raise HTTPException(
                status_code=400, detail=f"不支持的成交口径: {entry_mode}，允许值: {VALID_ENTRY_MODES}"
            )
        return svc.get_mainline_backtest_report(
            entry_mode=entry_mode,
            lookback_days=lookback_days,
            calm_gap_only=calm_gap_only,
        )

    return app


def main() -> None:
    """直接通过 python -m src.web.app 启动本地 FastAPI 复盘看板。"""
    import uvicorn

    settings = get_settings()
    parser = argparse.ArgumentParser(description="启动本地融合量化 FastAPI 复盘看板")
    parser.add_argument("--host", type=str, default=settings.web_host, help="监听主机，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=settings.web_port, help="监听端口，默认 8866")
    args = parser.parse_args()

    app = create_app(settings=settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
