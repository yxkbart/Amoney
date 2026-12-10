"""沪深 300（000300.SH）等基准指数日线自动同步与独立本地 Parquet 缓存模块。"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import AppSettings
from src.data.normalizer import (
    STANDARD_KLINE_COLUMNS,
    empty_kline_df,
    normalize_kline_df,
    normalize_symbol,
    to_baostock_code,
    to_plain_code,
    validate_kline_df,
)
from src.data.providers.baostock_provider import _BAOSTOCK_GLOBAL_LOCK, ensure_login_locked
from src.data.providers.fuyao_provider import DEFAULT_FUYAO_API_BASE, FuyaoProvider
from src.data.rate_limit import RateLimiter, is_intraday_snapshot_stale_for_close

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

DEFAULT_BENCHMARK_SYMBOL = "000300.SH"


def _atomic_replace(src: Path, dst: Path, retries: int = 3) -> None:
    """Windows 下带短暂重试的原子文件替换。"""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


def _normalize_benchmark_symbol(symbol: str) -> str:
    """规范化基准指数代码（特别处理无后缀 000300 默认指向沪深 300 000300.SH）。"""
    raw = str(symbol or DEFAULT_BENCHMARK_SYMBOL).strip().upper()
    if raw in ("000300", "SH000300", "SH.000300", "000300.SH", "CSI300", "HS300"):
        return "000300.SH"
    return normalize_symbol(raw)


def _to_em_index_code(symbol: str) -> str:
    digits, ex = _normalize_benchmark_symbol(symbol).split(".", 1)
    return f"{ex.lower()}{digits}"


def _clean_index_df(raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """将指数原始日线清洗为标准 8 列契约（兼容部分指数源缺成交量/成交额）。"""
    if raw_df is None or raw_df.empty:
        return empty_kline_df(include_turnover_rate=False)
    work = raw_df.copy()
    has_vol = any(c in work.columns for c in ("volume", "vol", "成交量"))
    if not has_vol:
        work["volume"] = 1.0
    else:
        for col in ("volume", "vol", "成交量"):
            if col in work.columns:
                ser = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
                work[col] = ser.where(ser > 0.0, 1.0)
    return normalize_kline_df(work, symbol=symbol, adjust="none", include_turnover_rate=False)


class BenchmarkStore:
    """
    沪深 300 基准指数日线仓储（独立落盘于 data_store/parquet/benchmarks/，
    严禁混入全市场个股 daily_bars 分区，防止污染 Phase 2 选股漏斗）。
    """

    def __init__(
        self,
        benchmarks_dir: str | Path,
        min_interval_sec: float = 0.15,
        ak_module: Any | None = None,
        bs_module: Any | None = None,
        fuyao_provider: FuyaoProvider | None = None,
        fuyao_api_key: str = "",
        fuyao_api_base: str = DEFAULT_FUYAO_API_BASE,
        fuyao_timeout_sec: float = 15.0,
    ) -> None:
        self.benchmarks_dir = Path(benchmarks_dir)
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self._ak_override = ak_module
        self._bs_override = bs_module
        self._fuyao_provider = fuyao_provider
        self._fuyao_api_key = str(fuyao_api_key or "").strip()
        self._fuyao_api_base = str(fuyao_api_base or DEFAULT_FUYAO_API_BASE).strip()
        self._fuyao_timeout_sec = max(1.0, float(fuyao_timeout_sec))
        self._write_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: AppSettings) -> "BenchmarkStore":
        """根据全局系统配置构建 BenchmarkStore（配置了 FUYAO_API_KEY 时自动启用 Fuyao 主源）。"""
        return cls(
            benchmarks_dir=settings.benchmarks_dir,
            min_interval_sec=settings.akshare_min_interval_sec,
            fuyao_api_key=settings.fuyao_api_key,
            fuyao_api_base=settings.fuyao_api_base,
            fuyao_timeout_sec=settings.fuyao_timeout_sec,
        )

    def benchmark_file_path(self, symbol: str = DEFAULT_BENCHMARK_SYMBOL) -> Path:
        norm = _normalize_benchmark_symbol(symbol)
        return self.benchmarks_dir / f"{norm.replace('.', '_')}.parquet"

    def save_bars(self, df: pd.DataFrame, symbol: str = DEFAULT_BENCHMARK_SYMBOL) -> Path:
        """合并去重并原子写入基准指数日线 Parquet。"""
        norm = _normalize_benchmark_symbol(symbol)
        incoming = _clean_index_df(df, symbol=norm)
        target = self.benchmark_file_path(norm)

        with self._write_lock:
            if target.exists():
                existing = _clean_index_df(pd.read_parquet(target), symbol=norm)
                merged = (
                    pd.concat([existing, incoming], ignore_index=True)
                    if not incoming.empty
                    else existing
                )
            else:
                merged = incoming

            if merged.empty:
                return target

            merged = (
                merged.sort_values(["symbol", "dt"], ascending=True)
                .drop_duplicates(subset=["symbol", "dt"], keep="last")
                .reset_index(drop=True)
            )
            validate_kline_df(merged, allow_turnover_rate=False)
            tmp = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            merged.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
            _atomic_replace(tmp, target)
            return target

    def load_bars(
        self,
        symbol: str = DEFAULT_BENCHMARK_SYMBOL,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """从本地独立 Parquet 读取基准指数日线，支持 as_of_date 硬截断。"""
        norm = _normalize_benchmark_symbol(symbol)
        target = self.benchmark_file_path(norm)
        if not target.exists():
            return empty_kline_df(include_turnover_rate=False)

        df = pd.read_parquet(target)
        if df.empty:
            return empty_kline_df(include_turnover_rate=False)

        df["dt"] = (
            pd.to_datetime(df["dt"]).dt.tz_localize(None)
            if getattr(df["dt"].dt, "tz", None)
            else pd.to_datetime(df["dt"])
        )
        if start_date:
            df = df.loc[df["dt"] >= pd.Timestamp(start_date)]
        effective_end = end_date
        if as_of_date:
            effective_end = min(effective_end, as_of_date) if effective_end else as_of_date
        if effective_end:
            df = df.loc[df["dt"] <= pd.Timestamp(f"{effective_end} 23:59:59")]

        if df.empty:
            return empty_kline_df(include_turnover_rate=False)
        return df[STANDARD_KLINE_COLUMNS].sort_values("dt").reset_index(drop=True)

    def _fetch_from_fuyao(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """主源：通过同花顺 Fuyao 指数历史 K 线接口拉取沪深 300 日线。"""
        owns_provider = self._fuyao_provider is None
        provider = self._fuyao_provider
        if provider is None:
            if not self._fuyao_api_key:
                raise RuntimeError("未配置 FUYAO_API_KEY")
            provider = FuyaoProvider(
                api_key=self._fuyao_api_key,
                api_base=self._fuyao_api_base,
                timeout_sec=self._fuyao_timeout_sec,
                min_interval_sec=0.0,
            )
        try:
            df = provider.fetch_index_daily_bars(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
        finally:
            if owns_provider:
                provider.close()

        cleaned = _clean_index_df(df, symbol=symbol)
        if not cleaned.empty:
            cleaned = cleaned.loc[
                (cleaned["dt"] >= pd.Timestamp(start_date))
                & (cleaned["dt"] <= pd.Timestamp(f"{end_date} 23:59:59"))
            ].reset_index(drop=True)
        return cleaned

    def _fetch_from_akshare(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """备源 1：通过 AkShare 指数接口拉取沪深 300 日线。"""
        ak = self._ak_override
        if ak is None:
            import akshare as ak_mod

            ak = ak_mod

        plain = to_plain_code(symbol)
        em_code = _to_em_index_code(symbol)
        s_compact = start_date.replace("-", "")
        e_compact = end_date.replace("-", "")

        self.rate_limiter.acquire()
        last_err: Exception | None = None

        # 依次尝试 AkShare 常见指数日线函数：优先免限流极速源（新浪/腾讯），保留东财新版/旧版兼容
        candidates = [
            (
                "index_zh_a_hist",
                lambda fn: fn(
                    symbol=plain,
                    period="daily",
                    start_date=s_compact,
                    end_date=e_compact,
                ),
            ),
            ("index_zh_daily_sina", lambda fn: fn(symbol=em_code)),
            (
                "index_zh_daily_tx",
                lambda fn: fn(
                    symbol=em_code,
                    start_date=s_compact,
                    end_date=e_compact,
                ),
            ),
            (
                "index_zh_hist_em",
                lambda fn: fn(
                    symbol=plain,
                    period="daily",
                    start_date=s_compact,
                    end_date=e_compact,
                ),
            ),
            ("index_zh_daily_em", lambda fn: fn(symbol=em_code)),
            ("stock_zh_index_daily_em", lambda fn: fn(symbol=em_code)),
        ]
        for fn_name, caller in candidates:
            fn = getattr(ak, fn_name, None)
            if fn is None:
                continue
            try:
                raw_df = caller(fn)
                if raw_df is not None and isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
                    cleaned = _clean_index_df(raw_df, symbol=symbol)
                    if not cleaned.empty:
                        cleaned = cleaned.loc[
                            (cleaned["dt"] >= pd.Timestamp(start_date))
                            & (cleaned["dt"] <= pd.Timestamp(f"{end_date} 23:59:59"))
                        ].reset_index(drop=True)
                    if not cleaned.empty:
                        return cleaned
            except Exception as exc:
                last_err = exc
                logger.warning("AkShare 指数接口 %s 拉取 %s 失败: %s", fn_name, symbol, exc)

        if last_err is not None:
            raise RuntimeError(f"AkShare 拉取基准 {symbol} 失败: {last_err}") from last_err
        return empty_kline_df(include_turnover_rate=False)

    def _fetch_from_baostock(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """备源：通过 Baostock（全局串行锁 + 共享登录会话）拉取 sh.000300 等指数日线。"""
        bs = self._bs_override
        if bs is None:
            import baostock as bs_mod

            bs = bs_mod

        bs_code = to_baostock_code(symbol)
        with _BAOSTOCK_GLOBAL_LOCK:
            self.rate_limiter.acquire()
            last_err: Exception | None = None
            raw_df = pd.DataFrame()
            for attempt in range(2):
                try:
                    ensure_login_locked(bs, force_relogin=(attempt > 0))
                    rs = bs.query_history_k_data_plus(
                        bs_code,
                        "date,open,high,low,close,volume,amount",
                        start_date=start_date,
                        end_date=end_date,
                        frequency="d",
                        adjustflag="3",
                    )
                    if str(getattr(rs, "error_code", "")) != "0":
                        raise RuntimeError(
                            f"Baostock 查询指数 {bs_code} 失败: {rs.error_code} {rs.error_msg}"
                        )
                    rows: List[List[Any]] = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    raw_df = pd.DataFrame(rows, columns=getattr(rs, "fields", [])) if rows else pd.DataFrame()
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("Baostock 拉取基准 %s 第 %d 次失败: %s", bs_code, attempt + 1, exc)
            if last_err is not None:
                raise RuntimeError(f"Baostock 拉取基准 {bs_code} 失败: {last_err}") from last_err

        return _clean_index_df(raw_df, symbol=symbol)

    def sync_benchmark(
        self,
        symbol: str = DEFAULT_BENCHMARK_SYMBOL,
        start_date: str | None = None,
        end_date: str | None = None,
        offline: bool = False,
        force_refresh: bool = False,
        now: datetime | None = None,
    ) -> Dict[str, Any]:
        """
        自动同步并缓存沪深 300 基准日线（主源 Fuyao（配置 Key 时）→ AkShare → Baostock 降级）。

        若本地缓存已覆盖目标起止区间且未要求强制刷新，直接命中缓存零外网请求。
        """
        norm = _normalize_benchmark_symbol(symbol)
        today_str = end_date or datetime.now(TZ_SH).strftime("%Y-%m-%d")
        req_start = start_date or (
            datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=400)
        ).strftime("%Y-%m-%d")

        existing = self.load_bars(norm)
        local_min = existing["dt"].min().strftime("%Y-%m-%d") if not existing.empty else None
        local_max = existing["dt"].max().strftime("%Y-%m-%d") if not existing.empty else None

        if offline:
            return {
                "symbol": norm,
                "status": "cached_offline" if not existing.empty else "missing_offline",
                "provider": "local_parquet",
                "rows": int(len(existing)),
                "min_date": local_min,
                "max_date": local_max,
                "path": str(self.benchmark_file_path(norm)),
            }

        # 本地缓存已覆盖所需时间区间（容忍周末/非交易日自然日差）时免重复抓取，
        # 但若当日柱是在盘中（<15:05）写入且当前已至收盘后，禁止直接复用午盘缓存
        if not force_refresh and not existing.empty and local_min and local_max:
            local_max_dt = datetime.strptime(local_max, "%Y-%m-%d")
            req_end_dt = datetime.strptime(today_str, "%Y-%m-%d")
            bm_path = self.benchmark_file_path(norm)
            bm_mtime = (
                datetime.fromtimestamp(bm_path.stat().st_mtime, tz=TZ_SH)
                if bm_path.exists()
                else None
            )
            intraday_stale = is_intraday_snapshot_stale_for_close(bm_mtime, local_max, now=now)
            if not intraday_stale and local_min <= req_start and (req_end_dt - local_max_dt).days <= 2:
                return {
                    "symbol": norm,
                    "status": "cache_hit",
                    "provider": "local_parquet",
                    "rows": int(len(existing)),
                    "min_date": local_min,
                    "max_date": local_max,
                    "path": str(bm_path),
                }

        fetch_start = req_start
        if not force_refresh and not existing.empty and local_min and local_max and local_min <= req_start:
            # 仅增量补齐尾部缺失日期
            fetch_start = (datetime.strptime(local_max, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d")

        fetched_df = empty_kline_df(include_turnover_rate=False)
        used_provider = "none"
        errors: List[str] = []

        provider_chain: List[tuple[str, Any]] = []
        if self._fuyao_provider is not None or self._fuyao_api_key:
            provider_chain.append(("fuyao", self._fetch_from_fuyao))
        provider_chain.extend(
            [
                ("akshare", self._fetch_from_akshare),
                ("baostock", self._fetch_from_baostock),
            ]
        )

        for prov_name, fn in provider_chain:
            try:
                df = fn(norm, fetch_start, today_str)
                if df is not None and not df.empty:
                    fetched_df = df
                    used_provider = prov_name
                    break
                errors.append(f"{prov_name}: 返回空数据")
            except Exception as exc:
                errors.append(f"{prov_name}: {exc}")
                logger.warning("同步基准 %s 时 [%s] 失败，尝试下一源: %s", norm, prov_name, exc)

        if not fetched_df.empty:
            self.save_bars(fetched_df, symbol=norm)
            final_df = self.load_bars(norm)
            return {
                "symbol": norm,
                "status": "synced",
                "provider": used_provider,
                "fetched_rows": int(len(fetched_df)),
                "rows": int(len(final_df)),
                "min_date": final_df["dt"].min().strftime("%Y-%m-%d"),
                "max_date": final_df["dt"].max().strftime("%Y-%m-%d"),
                "path": str(self.benchmark_file_path(norm)),
            }

        # 远程全部失败但本地已有历史缓存时降级使用本地缓存
        if not existing.empty:
            return {
                "symbol": norm,
                "status": "fallback_local_cache",
                "provider": "local_parquet",
                "rows": int(len(existing)),
                "min_date": local_min,
                "max_date": local_max,
                "path": str(self.benchmark_file_path(norm)),
                "errors": errors,
            }

        return {
            "symbol": norm,
            "status": "failed",
            "provider": "none",
            "rows": 0,
            "min_date": None,
            "max_date": None,
            "path": str(self.benchmark_file_path(norm)),
            "errors": errors,
        }
