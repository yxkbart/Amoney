"""Phase 1 批量增量日线同步服务与 CLI 入口（源头板块/ST过滤 + 分批落盘断点续传 + 限流退避）。"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Sequence, Tuple

import pandas as pd

from src.config import AppSettings, get_settings
from src.data.normalizer import normalize_symbol
from src.data.providers import (
    AkShareProvider,
    BaostockProvider,
    FailoverMarketDataProvider,
    FuyaoProvider,
    MarketDataProvider,
)
from src.data.rate_limit import (
    DailyLocalCache,
    is_intraday_snapshot_stale_for_close,
    market_close_cutoff_dt,
)
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.data.universe import (
    UniversePolicy,
    check_symbol_allowed,
    filter_stock_list_df,
)

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

# 50 只高流动性 A 股代表性样本池（覆盖沪深主板与创业板；调试 --sample 时按当前 UniversePolicy 自动过滤）
DEFAULT_SAMPLE_50: List[str] = [
    "600519.SH", "601318.SH", "600036.SH", "601166.SH", "600030.SH",
    "600276.SH", "600900.SH", "601012.SH", "601899.SH", "600309.SH",
    "600887.SH", "601088.SH", "601398.SH", "601288.SH", "601988.SH",
    "600028.SH", "601857.SH", "600000.SH", "600016.SH", "600048.SH",
    "600585.SH", "600690.SH", "600809.SH", "601138.SH", "601668.SH",
    "000001.SZ", "000002.SZ", "000333.SZ", "000651.SZ", "000858.SZ",
    "000568.SZ", "000725.SZ", "002415.SZ", "002594.SZ", "002475.SZ",
    "002352.SZ", "002714.SZ", "002709.SZ", "002371.SZ", "002230.SZ",
    "300750.SZ", "300059.SZ", "300760.SZ", "300124.SZ", "300274.SZ",
    "300015.SZ", "300308.SZ", "300502.SZ", "600487.SH", "601877.SH",
]


def build_default_router(settings: AppSettings) -> FailoverMarketDataProvider:
    """根据配置构建 Fuyao（配置 Key 时启用为主并开启 429/4001 退避重试）→ AkShare → Baostock 路由器。"""
    cache = DailyLocalCache(settings.cache_dir)
    provider_map: Dict[str, MarketDataProvider] = {
        "akshare": AkShareProvider(
            min_interval_sec=settings.akshare_min_interval_sec,
            cache=cache,
        ),
        "baostock": BaostockProvider(
            min_interval_sec=settings.baostock_min_interval_sec,
            cache=cache,
        ),
    }
    if settings.fuyao_api_key.strip():
        provider_map["fuyao"] = FuyaoProvider(
            api_key=settings.fuyao_api_key.strip(),
            api_base=settings.fuyao_api_base,
            timeout_sec=settings.fuyao_timeout_sec,
            min_interval_sec=settings.fuyao_min_interval_sec,
            cache=cache,
            rate_limit_max_retries=settings.fuyao_rate_limit_max_retries,
            rate_limit_base_backoff_sec=settings.fuyao_rate_limit_base_backoff_sec,
        )

    ordered = [provider_map[name] for name in settings.provider_priority_list if name in provider_map]
    if not ordered:
        ordered = [provider_map["akshare"], provider_map["baostock"]]
        if "fuyao" in provider_map:
            ordered.insert(0, provider_map["fuyao"])
    return FailoverMarketDataProvider(ordered, max_workers=settings.sync_max_workers)


def _next_day(date_str: str) -> str:
    return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")


def _compute_overlap_start(local_max: str, cal_days: Sequence[str], overlap_days: int) -> str:
    """
    计算增量同步前向重叠起始日期，用于多源降级与除权前复权漂移比对：
    - overlap_days <= 0 时返回 local_max 次日（无重叠）；
    - 当 local_max 落入交易日历覆盖范围内时，从 cal_days 中回溯含 local_max 在内的 overlap_days 个交易日；
    - 当 cal_days 为空或 local_max 早于 cal_days[0] 时，按 local_max 向前 10 个自然日回退。
    """
    if overlap_days <= 0:
        return _next_day(local_max)
    if cal_days and local_max >= cal_days[0]:
        le_days = [d for d in cal_days if d <= local_max]
        if le_days:
            idx = max(0, len(le_days) - overlap_days)
            return le_days[idx]
    return (datetime.strptime(local_max, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")


def _parse_shanghai_iso(ts_str: str | None) -> datetime | None:
    """安全解析 ISO 时间字符串为上海时区 datetime。"""
    raw = str(ts_str or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
        return dt.astimezone(TZ_SH) if dt.tzinfo is not None else dt.replace(tzinfo=TZ_SH)
    except ValueError:
        return None


def _is_today_intraday_bar_stale(
    sym: str,
    local_max: str,
    latest_trade_date: str,
    today_real_str: str,
    now_sh: datetime,
    watermarks_by_sym: Dict[str, Dict[str, Any]],
    fallback_partition_mtime: datetime | None,
    intraday_refresh_ttl_minutes: int,
) -> bool:
    """
    判定本地已到达 today_real_str 的 K 线是否仍属于盘中临时快照：
    1. 收盘定稿后（>=15:05），若最后写入时间早于今日 15:05，则强制重拉收盘终态；
    2. 盘中时段（09:25~15:05），若距离上次写入已超过 TTL（默认 15 分钟），自动刷新盘中价，同时兼容短时断点续传。
    """
    if local_max != today_real_str or latest_trade_date != today_real_str:
        return False

    wm = watermarks_by_sym.get(sym) or {}
    wm_dt = _parse_shanghai_iso(wm.get("updated_at"))
    # 若仅存在单测手工写入的 Parquet 而无水印记录，回退参考当年分区文件 mtime 防止误伤盘后测试现造数据
    snap_dt = wm_dt if wm_dt is not None else fallback_partition_mtime
    if is_intraday_snapshot_stale_for_close(snap_dt, today_real_str, now=now_sh):
        return True

    if intraday_refresh_ttl_minutes > 0 and snap_dt is not None:
        market_open_dt = now_sh.replace(hour=9, minute=25, second=0, microsecond=0)
        close_cutoff_dt = market_close_cutoff_dt(today_real_str)
        if market_open_dt <= now_sh < close_cutoff_dt:
            return (now_sh - snap_dt).total_seconds() >= intraday_refresh_ttl_minutes * 60
    return False


def _extract_fuyao_retry_count(router: FailoverMarketDataProvider) -> int:
    """读取路由器内 FuyaoProvider 当前累计限流重试次数（无 Fuyao 时返回 0）。"""
    for provider in getattr(router, "providers", []):
        if isinstance(provider, FuyaoProvider):
            return int(getattr(provider, "rate_limit_retry_count", 0))
    return 0


def resolve_universe_symbols(
    settings: AppSettings,
    router: FailoverMarketDataProvider | None = None,
    universe: str = "all",
    sample_count: int | None = None,
    explicit_symbols: Sequence[str] | None = None,
    policy: UniversePolicy | None = None,
) -> Tuple[List[str], Dict[str, Any], Dict[str, str]]:
    """
    统一解析同步目标股票池，并在源头按 UniversePolicy 执行板块与 ST 过滤：
    1. 若显式传入 explicit_symbols，尊重调用方指定标的；
    2. 若指定 sample_count > 0 或 universe == "sample"，从 DEFAULT_SAMPLE_50 中过滤合规标的，
       不足部分从代码表过滤结果补齐（便于调试）；
    3. 默认 universe == "all"：从 Fuyao/主备代码表全量拉取并按 UNIVERSE_MODE & EXCLUDE_ST 源头过滤
       （默认仅保留沪深主板非 ST 标的，约 3,054 只）。

    返回：(目标标准代码列表, 过滤统计字典, 股票代码→名称映射)。
    """
    pol = policy or UniversePolicy.from_settings(settings)

    # 1. 显式代码列表优先（如单股或自选专项同步）
    if explicit_symbols:
        norm_explicit = list(
            dict.fromkeys(normalize_symbol(s) for s in explicit_symbols if str(s or "").strip())
        )
        return (
            norm_explicit,
            {
                "selection_mode": "explicit",
                "policy": pol.to_dict(),
                "raw_total": len(norm_explicit),
                "kept_count": len(norm_explicit),
                "excluded_count": 0,
            },
            {},
        )

    eff_mode = str(universe or "all").strip().lower()
    use_sample = (sample_count is not None and int(sample_count) > 0) or eff_mode == "sample"

    owns_router = router is None
    active_router = router
    try:
        if use_sample:
            n = max(1, int(sample_count or 50))
            base_eligible = [s for s in DEFAULT_SAMPLE_50 if check_symbol_allowed(s, policy=pol)[0]]
            name_map: Dict[str, str] = {}
            extra_stats: Dict[str, Any] = {}

            if len(base_eligible) >= n:
                selected = base_eligible[:n]
            else:
                # 样本池按板块过滤后若少于需求数量（例如主板模式下 42 < 50），从全市场合规池顺次补齐
                selected = list(base_eligible)
                try:
                    if active_router is None:
                        active_router = build_default_router(settings)
                    stock_df = active_router.fetch_stock_list()
                    filtered_df, extra_stats = filter_stock_list_df(stock_df, policy=pol)
                    name_map = dict(zip(filtered_df["symbol"].astype(str), filtered_df["name"].astype(str)))
                    existing_set = set(selected)
                    for sym in filtered_df["symbol"].astype(str).tolist():
                        if sym not in existing_set:
                            selected.append(sym)
                            existing_set.add(sym)
                            if len(selected) >= n:
                                break
                except Exception as exc:
                    logger.warning("样本模式补齐合规主板标的失败，将使用内置合规子集（%d只）: %s", len(selected), exc)

            stats = {
                "selection_mode": "sample",
                "requested_sample": n,
                "policy": pol.to_dict(),
                "raw_total": extra_stats.get("raw_total", len(DEFAULT_SAMPLE_50)),
                "kept_count": len(selected),
                "excluded_count": max(0, len(DEFAULT_SAMPLE_50) - len(base_eligible)),
                "excluded_by_board": extra_stats.get("excluded_by_board", {}),
                "excluded_st_count": extra_stats.get("excluded_st_count", 0),
                "kept_by_board": extra_stats.get("kept_by_board", {}),
            }
            return selected, stats, name_map

        # 3. 全市场可交易池（--universe all）
        if active_router is None:
            active_router = build_default_router(settings)
        stock_df = active_router.fetch_stock_list()
        filtered_df, stats = filter_stock_list_df(stock_df, policy=pol)
        stats["selection_mode"] = "all"
        symbols = filtered_df["symbol"].astype(str).tolist()
        name_map = dict(zip(filtered_df["symbol"].astype(str), filtered_df["name"].astype(str)))
        logger.info(
            "全市场代码表源头过滤完成 [%s]：原始 %d 只 → 保留 %d 只（剔除板块=%s，剔除ST/退=%d）",
            pol.describe_scope(),
            stats["raw_total"],
            stats["kept_count"],
            stats["excluded_by_board"],
            stats["excluded_st_count"],
        )
        return symbols, stats, name_map
    finally:
        if owns_router and active_router is not None:
            active_router.close()


def sync_daily_bars_incremental(
    symbols: Sequence[str],
    settings: AppSettings | None = None,
    router: FailoverMarketDataProvider | None = None,
    parquet_store: ParquetDuckDBStore | None = None,
    sqlite_store: AppSQLiteStore | None = None,
    history_days: int | None = None,
    end_date: str | None = None,
    full_refresh: bool = False,
    max_workers: int | None = None,
    checkpoint_batch_size: int | None = None,
    progress_callback: Callable[[Dict[str, Any]], None] | None = None,
    universe_filter_stats: Dict[str, Any] | None = None,
    intraday_refresh_ttl_minutes: int = 15,
    now: datetime | None = None,
) -> Dict[str, Any]:
    """
    批量增量同步日线前复权数据（支持全市场分批落盘与断点续传）：
    1. 用 DuckDB 一次查出各股本地最新水位日期，自动跳过已达最新交易日的标的（天然断点续传）；
    2. 仅拉取缺失区间（或 full_refresh 时整股重刷覆盖历史前复权）；
    3. 按 checkpoint_batch_size（默认每 200 只）分块通过 Fuyao historical-batch（10 股/批）拉取，
       每完成一块立即原子合并写入按年 Parquet 分区并更新 SQLite sync_watermarks，防止长任务中断前功尽弃。
    """
    t0 = time.perf_counter()
    cfg = settings or get_settings()
    cfg.ensure_directories()

    owns_router = router is None
    active_router = router or build_default_router(cfg)
    p_store = parquet_store or ParquetDuckDBStore(cfg.daily_bars_dir)
    s_store = sqlite_store or AppSQLiteStore(cfg.sqlite_path)

    norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
    cur_now = now.astimezone(TZ_SH) if now is not None else datetime.now(TZ_SH)
    today_real_str = cur_now.strftime("%Y-%m-%d")
    today_str = end_date or today_real_str
    lookback_days = int(history_days or cfg.default_history_days)
    default_start = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    batch_sz = max(1, int(checkpoint_batch_size or cfg.sync_checkpoint_batch_size))
    workers = max_workers or cfg.sync_max_workers
    fuyao_retries_before = _extract_fuyao_retry_count(active_router)

    try:
        # 优先借助交易日历确定最新已完成交易日，避免周末/休市日无效重复请求
        latest_trade_date = today_str
        cal_days: List[str] = []
        try:
            cal_start = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
            raw_cal = active_router.fetch_trade_calendar(start_date=cal_start, end_date=today_str)
            cal_days = sorted({str(d)[:10] for d in (raw_cal or []) if str(d)[:10] <= today_str})
            if cal_days:
                latest_trade_date = cal_days[-1]
        except Exception as exc:
            logger.warning("获取交易日历失败，将使用 %s 作为截止日: %s", today_str, exc)

        overlap_days = max(0, int(cfg.sync_overlap_days))
        adj_drift_thresh = float(cfg.sync_adj_drift_threshold_pct)
        missing_thresh = float(cfg.sync_symbol_missing_threshold_pct)

        existing_latest = {} if full_refresh else p_store.get_latest_dates(norm_symbols)
        watermarks_by_sym = (
            {}
            if full_refresh or latest_trade_date != today_real_str
            else s_store.get_sync_watermarks(norm_symbols)
        )
        fallback_part_mtime: datetime | None = None
        if not full_refresh and latest_trade_date == today_real_str:
            part_file = p_store.daily_bars_dir / f"year={today_real_str[:4]}" / "data.parquet"
            if part_file.exists():
                try:
                    fallback_part_mtime = datetime.fromtimestamp(part_file.stat().st_mtime, tz=TZ_SH)
                except OSError:
                    fallback_part_mtime = None

        fetch_ranges: Dict[str, Tuple[str, str]] = {}
        incremental_local_max: Dict[str, str] = {}
        overlap_start_map: Dict[str, str] = {}
        skipped_up_to_date: List[str] = []
        intraday_stale_syms: set[str] = set()

        for sym in norm_symbols:
            local_max = existing_latest.get(sym)
            if local_max and not full_refresh:
                if local_max >= latest_trade_date:
                    if _is_today_intraday_bar_stale(
                        sym=sym,
                        local_max=local_max,
                        latest_trade_date=latest_trade_date,
                        today_real_str=today_real_str,
                        now_sh=cur_now,
                        watermarks_by_sym=watermarks_by_sym,
                        fallback_partition_mtime=fallback_part_mtime,
                        intraday_refresh_ttl_minutes=intraday_refresh_ttl_minutes,
                    ):
                        intraday_stale_syms.add(sym)
                    else:
                        skipped_up_to_date.append(sym)
                        continue
                start_dt = _compute_overlap_start(local_max, cal_days, overlap_days)
                incremental_local_max[sym] = local_max
                overlap_start_map[sym] = start_dt
            else:
                start_dt = default_start
            if start_dt <= latest_trade_date:
                fetch_ranges[sym] = (start_dt, latest_trade_date)
            else:
                skipped_up_to_date.append(sym)

        # 按 (start_dt, end_dt, symbol) 排序分组，最大化同一 checkpoint 块内 Fuyao 10 股/批满载率
        ordered_items = sorted(fetch_ranges.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
        chunks: List[Dict[str, Tuple[str, str]]] = [
            dict(ordered_items[i : i + batch_sz])
            for i in range(0, len(ordered_items), batch_sz)
        ]

        all_provider_used: Dict[str, str] = {}
        all_provider_counts: Dict[str, int] = {}
        all_fallback_events: List[Dict[str, str]] = []
        all_errors: Dict[str, str] = {}
        adj_drift_events: List[Dict[str, Any]] = []
        adj_drift_repaired_count = 0
        incomplete_symbols: List[Dict[str, Any]] = []
        total_written_rows = 0
        touched_years_set: set[int] = set()
        replaced_symbols_set: set[str] = set()
        checkpoints_completed = 0
        processed_fetch_count = 0

        total_chunks = len(chunks)
        if total_chunks > 1:
            logger.info(
                "启动分批落盘同步：目标 %d 只（已最新跳过 %d 只，重拉盘中旧柱 %d 只，待拉取 %d 只），分 %d 批（每批 %d 只）",
                len(norm_symbols),
                len(skipped_up_to_date),
                len(intraday_stale_syms),
                len(fetch_ranges),
                total_chunks,
                batch_sz,
            )

        for chunk_idx, chunk_ranges in enumerate(chunks, start=1):
            try:
                batch_res = active_router.fetch_daily_bars_batch(
                    symbol_date_ranges=chunk_ranges,
                    adjust=cfg.default_adjust,
                    max_workers=workers,
                )
            except BaseException as exc:
                logger.error(
                    "同步在第 %d/%d 批中断（%s）；此前已完成 %d 批共 %d 只标的的安全落盘，重新执行将自动续传。",
                    chunk_idx,
                    total_chunks,
                    exc,
                    checkpoints_completed,
                    len(all_provider_used),
                )
                raise

            # 合并本批次统计
            all_provider_used.update(batch_res.provider_used)
            for pname, cnt in batch_res.provider_counts.items():
                all_provider_counts[pname] = all_provider_counts.get(pname, 0) + cnt
            all_fallback_events.extend(batch_res.fallback_events)
            all_errors.update(batch_res.errors)

            # 本批次立即按年原子写盘 Parquet + 更新 SQLite 水位线（断点续传检查点 + 前复权漂移拦截）
            chunk_written_rows = 0
            chunk_drifted: Dict[str, Dict[str, Any]] = {}
            repaired_frames_by_sym: Dict[str, pd.DataFrame] = {}

            if not batch_res.dataframe.empty:
                now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
                if full_refresh:
                    refreshed = sorted(batch_res.dataframe["symbol"].unique().tolist())
                    w_info = p_store.refresh_symbols_full(batch_res.dataframe, symbols=refreshed)
                    chunk_written_rows = int(w_info.get("written_rows", 0))
                    total_written_rows += chunk_written_rows
                    touched_years_set.update(int(y) for y in (w_info.get("touched_years") or []))
                    replaced_symbols_set.update(str(s) for s in (w_info.get("replaced_symbols") or []))

                    max_by_sym = batch_res.dataframe.groupby("symbol")["dt"].max()
                    watermarks = [
                        {
                            "symbol": sym,
                            "last_trade_date": dt_val.strftime("%Y-%m-%d"),
                            "adjust": cfg.default_adjust,
                            "provider": batch_res.provider_used.get(sym, "unknown"),
                            "full_refreshed_at": now_iso,
                        }
                        for sym, dt_val in max_by_sym.items()
                    ]
                    s_store.upsert_sync_watermarks(watermarks)
                else:
                    # 1) 对整块存量重叠日做单次批量 DuckDB 查询，严禁 N+1 逐股查库
                    fetched_syms = sorted(batch_res.dataframe["symbol"].unique().tolist())
                    overlap_syms = [s for s in fetched_syms if s in incremental_local_max]
                    if overlap_syms and overlap_days > 0:
                        min_ov_start = min(overlap_start_map[s] for s in overlap_syms)
                        max_loc_max = max(incremental_local_max[s] for s in overlap_syms)
                        old_ov_df = p_store.query_daily_bars(
                            symbols=overlap_syms,
                            start_date=min_ov_start,
                            end_date=max_loc_max,
                            include_turnover_rate=False,
                        )
                        old_close_map: Dict[str, Dict[str, float]] = {}
                        if not old_ov_df.empty:
                            for row in old_ov_df.itertuples(index=False):
                                old_close_map.setdefault(str(row.symbol), {})[
                                    pd.Timestamp(row.dt).strftime("%Y-%m-%d")
                                ] = float(row.close)

                        for sym, grp in batch_res.dataframe.groupby("symbol", sort=False):
                            sym_s = str(sym)
                            if sym_s not in old_close_map:
                                continue
                            loc_max = incremental_local_max[sym_s]
                            old_by_dt = old_close_map[sym_s]
                            max_drift = 0.0
                            matched_days = 0
                            worst_dt = ""
                            worst_old = 0.0
                            worst_new = 0.0
                            for row in grp.itertuples(index=False):
                                dt_s = pd.Timestamp(row.dt).strftime("%Y-%m-%d")
                                if dt_s > loc_max:
                                    continue
                                # 当日重拉盘中旧快照时，午盘到收盘价差属日内正常走势，严禁误判成历史除权漂移
                                if sym_s in intraday_stale_syms and dt_s == today_real_str:
                                    continue
                                old_c = old_by_dt.get(dt_s)
                                if old_c is None or old_c <= 0.0:
                                    continue
                                new_c = float(row.close)
                                matched_days += 1
                                drift = abs(new_c - old_c) / old_c
                                if drift > max_drift:
                                    max_drift = drift
                                    worst_dt = dt_s
                                    worst_old = old_c
                                    worst_new = new_c
                            if matched_days > 0 and max_drift > adj_drift_thresh:
                                chunk_drifted[sym_s] = {
                                    "symbol": sym_s,
                                    "overlap_days_matched": matched_days,
                                    "drift_date": worst_dt,
                                    "old_close": round(worst_old, 4),
                                    "new_close": round(worst_new, 4),
                                    "max_drift_pct": round(max_drift, 6),
                                    "threshold_pct": adj_drift_thresh,
                                    "provider": batch_res.provider_used.get(sym_s, "unknown"),
                                }

                    # 2) 未触发前复权漂移的正常标的直接原子合并写盘
                    clean_df = (
                        batch_res.dataframe.loc[~batch_res.dataframe["symbol"].isin(chunk_drifted)].copy()
                        if chunk_drifted
                        else batch_res.dataframe
                    )
                    if not clean_df.empty:
                        w_info = p_store.upsert_daily_bars(clean_df)
                        chunk_written_rows += int(w_info.get("written_rows", 0))
                        total_written_rows += int(w_info.get("written_rows", 0))
                        touched_years_set.update(int(y) for y in (w_info.get("touched_years") or []))
                        replaced_symbols_set.update(str(s) for s in (w_info.get("replaced_symbols") or []))

                        max_by_sym = clean_df.groupby("symbol")["dt"].max()
                        watermarks = [
                            {
                                "symbol": sym,
                                "last_trade_date": dt_val.strftime("%Y-%m-%d"),
                                "adjust": cfg.default_adjust,
                                "provider": batch_res.provider_used.get(sym, "unknown"),
                                "full_refreshed_at": None,
                            }
                            for sym, dt_val in max_by_sym.items()
                        ]
                        s_store.upsert_sync_watermarks(watermarks)

                    # 3) 对被拦截的漂移标的查询本地最早日期，保留早年历史并触发单股全量重刷
                    if chunk_drifted:
                        earliest_map = p_store.get_earliest_dates(sorted(chunk_drifted.keys()))
                        for sym_s, ev in chunk_drifted.items():
                            local_min = earliest_map.get(sym_s)
                            full_start = min(local_min, default_start) if local_min else default_start
                            ev["local_min_date"] = local_min
                            ev["full_refresh_start"] = full_start
                            logger.warning(
                                "检测到 %s 前复权漂移（%s 价差 %.2f%% > %.2f%%），拦截增量拼表并从 %s 发起单股全量重刷",
                                sym_s,
                                ev["drift_date"],
                                ev["max_drift_pct"] * 100.0,
                                adj_drift_thresh * 100.0,
                                full_start,
                            )
                            try:
                                full_df, used_prov, fb_events = active_router.fetch_daily_bars_with_meta(
                                    symbol=sym_s,
                                    start_date=full_start,
                                    end_date=latest_trade_date,
                                    adjust=cfg.default_adjust,
                                )
                                all_fallback_events.extend(fb_events)
                                if full_df is None or full_df.empty:
                                    raise RuntimeError("单股全量重刷返回空数据")
                                w_full = p_store.refresh_symbols_full(full_df, symbols=[sym_s])
                                w_rows = int(w_full.get("written_rows", 0))
                                chunk_written_rows += w_rows
                                total_written_rows += w_rows
                                touched_years_set.update(int(y) for y in (w_full.get("touched_years") or []))
                                replaced_symbols_set.update(str(s) for s in (w_full.get("replaced_symbols") or []))
                                max_dt_val = full_df["dt"].max().strftime("%Y-%m-%d")
                                s_store.upsert_sync_watermarks(
                                    [
                                        {
                                            "symbol": sym_s,
                                            "last_trade_date": max_dt_val,
                                            "adjust": cfg.default_adjust,
                                            "provider": used_prov,
                                            "full_refreshed_at": now_iso,
                                        }
                                    ]
                                )
                                prev_prov = all_provider_used.get(sym_s)
                                if prev_prov and prev_prov != used_prov:
                                    if all_provider_counts.get(prev_prov, 0) > 0:
                                        all_provider_counts[prev_prov] -= 1
                                    all_provider_counts[used_prov] = all_provider_counts.get(used_prov, 0) + 1
                                all_provider_used[sym_s] = used_prov
                                repaired_frames_by_sym[sym_s] = full_df
                                adj_drift_repaired_count += 1
                                ev["repaired"] = True
                                ev["repair_provider"] = used_prov
                                ev["repair_rows"] = int(len(full_df))
                            except Exception as repair_exc:
                                # 重刷失败严格保留本地原完整数据，绝不覆盖写入漂移增量
                                ev["repaired"] = False
                                ev["error"] = str(repair_exc)
                                prev_prov = all_provider_used.pop(sym_s, None)
                                if prev_prov and all_provider_counts.get(prev_prov, 0) > 0:
                                    all_provider_counts[prev_prov] -= 1
                                all_errors[sym_s] = f"前复权漂移重刷失败(已保留本地原数据): {repair_exc}"
                                logger.error(
                                    "%s 前复权漂移后全量重刷失败，已保留原本地完整数据: %s",
                                    sym_s,
                                    repair_exc,
                                )
                            adj_drift_events.append(ev)

            # 4) 单股缺失率检测：仅当拉取区间完全落在已获取 cal_days 范围内且预期交易日 >= 5 天时统计
            if cal_days:
                cal_first = cal_days[0]
                batch_dates_by_sym: Dict[str, set[str]] = {}
                if not batch_res.dataframe.empty:
                    for sym, grp in batch_res.dataframe.groupby("symbol", sort=False):
                        batch_dates_by_sym[str(sym)] = {
                            pd.Timestamp(dt_v).strftime("%Y-%m-%d") for dt_v in grp["dt"].tolist()
                        }
                for sym_s, (s_dt, e_dt) in chunk_ranges.items():
                    if s_dt < cal_first:
                        continue
                    expected_days = [d for d in cal_days if s_dt <= d <= e_dt]
                    if len(expected_days) < 5:
                        continue
                    expected_set = set(expected_days)
                    if sym_s in repaired_frames_by_sym:
                        actual_dates = {
                            pd.Timestamp(dt_v).strftime("%Y-%m-%d")
                            for dt_v in repaired_frames_by_sym[sym_s]["dt"].tolist()
                        }
                    elif sym_s in chunk_drifted:
                        # 漂移重刷失败视为本轮未补齐
                        actual_dates = set()
                    else:
                        actual_dates = batch_dates_by_sym.get(sym_s, set())
                    actual_cnt = len(expected_set & actual_dates)
                    missing_cnt = len(expected_days) - actual_cnt
                    missing_ratio = missing_cnt / len(expected_days)
                    if missing_ratio > missing_thresh:
                        incomplete_symbols.append(
                            {
                                "symbol": sym_s,
                                "start_date": s_dt,
                                "end_date": e_dt,
                                "expected_days": len(expected_days),
                                "actual_days": actual_cnt,
                                "missing_days": missing_cnt,
                                "missing_ratio": round(missing_ratio, 4),
                            }
                        )

            checkpoints_completed += 1
            processed_fetch_count += len(chunk_ranges)
            elapsed_so_far = round(time.perf_counter() - t0, 2)

            if total_chunks > 1:
                logger.info(
                    "[检查点 %d/%d] 已处理 %d/%d 只（本批落盘 %d 行，累计落盘 %d 行，各源=%s，失败=%d，耗时 %.1fs）",
                    chunk_idx,
                    total_chunks,
                    processed_fetch_count,
                    len(fetch_ranges),
                    chunk_written_rows,
                    total_written_rows,
                    all_provider_counts,
                    len(all_errors),
                    elapsed_so_far,
                )

            if progress_callback is not None:
                try:
                    progress_callback(
                        {
                            "chunk_index": chunk_idx,
                            "total_chunks": total_chunks,
                            "processed_fetch": processed_fetch_count,
                            "total_fetch": len(fetch_ranges),
                            "skipped_up_to_date": len(skipped_up_to_date),
                            "target_total": len(norm_symbols),
                            "written_rows_total": total_written_rows,
                            "provider_counts": dict(all_provider_counts),
                            "fail_count": len(all_errors),
                            "elapsed_sec": elapsed_so_far,
                        }
                    )
                except Exception as cb_exc:
                    logger.debug("同步进度回调执行异常（已忽略）: %s", cb_exc)

        write_info: Dict[str, Any] = {
            "written_rows": int(total_written_rows),
            "touched_years": sorted(touched_years_set),
            "replaced_symbols": sorted(replaced_symbols_set),
        }

        # 全市场盘后覆盖率门禁评估
        post_latest = p_store.get_latest_dates(norm_symbols) if norm_symbols else {}
        reached_count = sum(1 for sym in norm_symbols if post_latest.get(sym, "") >= latest_trade_date)
        latest_coverage_ratio = round(reached_count / len(norm_symbols), 4) if norm_symbols else 1.0
        selection_mode = (universe_filter_stats or {}).get("selection_mode")
        min_comp = float(cfg.sync_min_completeness_ratio)
        if selection_mode == "all":
            if latest_coverage_ratio < min_comp:
                data_gate_status = "BLOCKED"
                data_gate_reason = (
                    f"全市场覆盖率 {latest_coverage_ratio * 100:.2f}%（{reached_count}/{len(norm_symbols)} "
                    f"到达 {latest_trade_date}）低于门禁阈值 {min_comp * 100:.1f}%，已阻断后续漏斗与 AI 研判"
                )
            else:
                data_gate_status = "PASS"
                data_gate_reason = (
                    f"全市场覆盖率 {latest_coverage_ratio * 100:.2f}%（{reached_count}/{len(norm_symbols)} "
                    f"到达 {latest_trade_date}）达到门禁阈值 {min_comp * 100:.1f}%"
                )
        else:
            data_gate_status = "SKIPPED_SAMPLE"
            data_gate_reason = (
                f"非全市场同步模式（selection_mode={selection_mode or 'unspecified'}），"
                f"跳过全市场覆盖率门禁（当前到达率 {latest_coverage_ratio * 100:.2f}%）"
            )

        elapsed = round(time.perf_counter() - t0, 3)
        storage_summary = p_store.get_storage_summary()
        success_count = len(skipped_up_to_date) + len(all_provider_used)
        fail_count = len(all_errors)
        fuyao_rate_limit_retries = max(0, _extract_fuyao_retry_count(active_router) - fuyao_retries_before)

        result: Dict[str, Any] = {
            "target_count": len(norm_symbols),
            "fetched_count": len(fetch_ranges),
            "skipped_up_to_date_count": len(skipped_up_to_date),
            "refreshed_intraday_stale_count": len(intraday_stale_syms),
            "success_count": success_count,
            "fail_count": fail_count,
            "full_refresh": full_refresh,
            "latest_trade_date": latest_trade_date,
            "elapsed_sec": elapsed,
            "checkpoint_batch_size": batch_sz,
            "checkpoints_total": total_chunks,
            "checkpoints_completed": checkpoints_completed,
            "fuyao_rate_limit_retries": fuyao_rate_limit_retries,
            "provider_counts": all_provider_counts,
            "fallback_count": len(all_fallback_events),
            "write_info": write_info,
            "storage_summary": storage_summary,
            "errors": all_errors,
            # P1 多源降级前复权校验与覆盖率门禁诊断字段
            "adj_drift_count": len(adj_drift_events),
            "adj_drift_repaired_count": adj_drift_repaired_count,
            "adj_drift_events": adj_drift_events,
            "incomplete_symbol_count": len(incomplete_symbols),
            "incomplete_symbols": incomplete_symbols,
            "latest_coverage_ratio": latest_coverage_ratio,
            "data_gate_status": data_gate_status,
            "data_gate_reason": data_gate_reason,
        }
        if universe_filter_stats is not None:
            result["universe_filter_stats"] = universe_filter_stats

        s_store.log_sync_run(
            task_name="daily_bars_full_refresh" if full_refresh else "daily_bars_incremental",
            total_symbols=len(norm_symbols),
            success_count=success_count,
            fail_count=fail_count,
            elapsed_sec=elapsed,
            detail={
                "provider_counts": all_provider_counts,
                "fallback_count": len(all_fallback_events),
                "fuyao_rate_limit_retries": fuyao_rate_limit_retries,
                "checkpoints_completed": checkpoints_completed,
                "written_rows": write_info.get("written_rows", 0),
                "touched_years": write_info.get("touched_years", []),
                "adj_drift_count": len(adj_drift_events),
                "adj_drift_repaired_count": adj_drift_repaired_count,
                "refreshed_intraday_stale_count": len(intraday_stale_syms),
                "incomplete_symbol_count": len(incomplete_symbols),
                "latest_coverage_ratio": latest_coverage_ratio,
                "data_gate_status": data_gate_status,
                "universe_scope": (
                    (universe_filter_stats or {}).get("policy", {}).get("scope_label")
                    if universe_filter_stats
                    else None
                ),
            },
        )
        return result
    finally:
        if owns_router:
            active_router.close()


def _resolve_target_symbols(args: argparse.Namespace, settings: AppSettings) -> Tuple[List[str], Dict[str, Any]]:
    explicit = [x.strip() for x in args.symbols.split(",") if x.strip()] if args.symbols.strip() else None
    sample_arg = int(args.sample) if getattr(args, "sample", 0) and int(args.sample) > 0 else None
    universe_arg = str(getattr(args, "universe", "all") or "all").strip().lower()
    symbols, stats, _name_map = resolve_universe_symbols(
        settings=settings,
        universe=universe_arg,
        sample_count=sample_arg,
        explicit_symbols=explicit,
    )
    return symbols, stats


def main() -> None:
    """Phase 1 增量日线同步命令行入口（支持 --universe all 全市场主板池与 --sample 调试模式）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="增量拉取 A 股前复权日线并分批落盘 Parquet + DuckDB")
    parser.add_argument(
        "--universe",
        type=str,
        default="all",
        choices=["all", "sample"],
        help="同步股票池范围：all=全市场按配置过滤后的可交易池（默认沪深主板非ST），sample=样本调试池",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="可选调试参数：拉取指定数量样本股（>0 时自动切换为 sample 模式）",
    )
    parser.add_argument("--symbols", type=str, default="", help="手动指定逗号分隔股票代码（最高优先）")
    parser.add_argument("--days", type=int, default=365, help="首次全量拉取回溯自然天数，默认 365")
    parser.add_argument("--end-date", type=str, default="", help="可选截止日期 YYYY-MM-DD")
    parser.add_argument("--full-refresh", action="store_true", help="按 symbol 整股重刷历史前复权数据")
    parser.add_argument("--batch-size", type=int, default=0, help="每批落盘股票数，0 表示读取配置（默认 200）")
    parser.add_argument("--workers", type=int, default=0, help="备用源批量抓取线程数，0 表示读取配置")
    args = parser.parse_args()

    settings = get_settings()
    symbols, filter_stats = _resolve_target_symbols(args, settings)
    summary = sync_daily_bars_incremental(
        symbols=symbols,
        settings=settings,
        history_days=args.days,
        end_date=args.end_date.strip() or None,
        full_refresh=args.full_refresh,
        max_workers=args.workers if args.workers > 0 else None,
        checkpoint_batch_size=args.batch_size if args.batch_size > 0 else None,
        universe_filter_stats=filter_stats,
    )
    # 控制台输出脱水摘要（错误过多时仅展示前 20 条以免刷屏）
    if len(summary.get("errors", {})) > 20:
        err_items = list(summary["errors"].items())
        summary = dict(summary)
        summary["errors_preview"] = dict(err_items[:20])
        summary["errors_total"] = len(err_items)
        summary.pop("errors", None)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
