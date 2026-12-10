"""请求限速器与按日本地缓存模块（防反爬、降频控、防半写损坏）。"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

import pandas as pd

TZ_SH = timezone(timedelta(hours=8))
# A 股盘后定稿时间边界（15:05 之后视为收盘终态已生成，盘中早于此时落盘的当日缓存均视为临时快照）
MARKET_CLOSE_CUTOFF_HM: tuple[int, int] = (15, 5)
_DATE_STR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
T = TypeVar("T")


def today_shanghai_str() -> str:
    """获取上海时区当前日期字符串 YYYY-MM-DD。"""
    return datetime.now(TZ_SH).strftime("%Y-%m-%d")


def market_close_cutoff_dt(
    date_str: str,
    close_cutoff_hm: tuple[int, int] = MARKET_CLOSE_CUTOFF_HM,
) -> datetime:
    """构造指定交易日对应的盘后定稿时间点（上海时区）。"""
    base = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=TZ_SH)
    return base.replace(hour=int(close_cutoff_hm[0]), minute=int(close_cutoff_hm[1]), second=0, microsecond=0)


def is_intraday_snapshot_stale_for_close(
    snapshot_dt: datetime | None,
    target_date: str,
    *,
    now: datetime | None = None,
    close_cutoff_hm: tuple[int, int] = MARKET_CLOSE_CUTOFF_HM,
) -> bool:
    """
    判断落在 target_date 的快照是否在盘中生成且当前已过盘后定稿线：
    仅当 target_date 恰好为当前上海自然日、当前时间 >= 今日收盘定稿线（默认 15:05）、
    且快照时间为同一自然日但早于今日收盘定稿线时返回 True。
    """
    clean_dt = str(target_date or "").strip()[:10]
    if not _DATE_STR_RE.match(clean_dt):
        return False
    cur_now = now.astimezone(TZ_SH) if now is not None else datetime.now(TZ_SH)
    today_str = cur_now.strftime("%Y-%m-%d")
    if clean_dt != today_str:
        return False
    cutoff_dt = market_close_cutoff_dt(today_str, close_cutoff_hm)
    if cur_now < cutoff_dt:
        return False
    if snapshot_dt is None:
        return True
    snap_sh = snapshot_dt.astimezone(TZ_SH) if snapshot_dt.tzinfo is not None else snapshot_dt.replace(tzinfo=TZ_SH)
    return snap_sh.strftime("%Y-%m-%d") == today_str and snap_sh < cutoff_dt


def _safe_cache_key(key: str) -> str:
    """将任意缓存键转为安全的文件名片段。"""
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(key).strip())
    return cleaned.strip("_") or "default"


class RateLimiter:
    """线程安全的最小请求间隔限速器。"""

    def __init__(self, min_interval_sec: float = 0.15) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_ts: float = 0.0

    def acquire(self) -> float:
        """阻塞直到满足最小请求间隔，返回本次实际等待秒数。"""
        if self.min_interval_sec <= 0:
            return 0.0
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_ts
            wait_sec = self.min_interval_sec - elapsed if self._last_ts > 0 else 0.0
            if wait_sec > 0:
                time.sleep(wait_sec)
            self._last_ts = time.monotonic()
            return max(0.0, wait_sec)


class DailyLocalCache:
    """按交易日/自然日分目录落盘的本地缓存（支持 Parquet DataFrame 与 JSON）。"""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, namespace: str, key: str, ext: str, cache_date: str | None = None) -> Path:
        dt = cache_date or today_shanghai_str()
        folder = self.cache_root / _safe_cache_key(namespace) / dt
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{_safe_cache_key(key)}.{ext}"

    def _is_entry_stale(
        self,
        path: Path,
        cache_date: str | None,
        *,
        now: datetime | None = None,
    ) -> bool:
        """校验当日缓存文件是否在盘中（<15:05）写入而当前已至收盘后。"""
        target_dt = str(cache_date or today_shanghai_str()).strip()[:10]
        try:
            mtime_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=TZ_SH)
        except OSError:
            return False
        return is_intraday_snapshot_stale_for_close(mtime_dt, target_dt, now=now)

    def get_dataframe(
        self,
        namespace: str,
        key: str,
        cache_date: str | None = None,
        *,
        allow_intraday_stale: bool = False,
        now: datetime | None = None,
    ) -> pd.DataFrame | None:
        """读取按日缓存的 DataFrame，未命中或当日盘中陈旧缓存已过期时返回 None。"""
        path = self._entry_path(namespace, key, "parquet", cache_date=cache_date)
        if not path.exists():
            return None
        if not allow_intraday_stale and self._is_entry_stale(path, cache_date, now=now):
            return None
        return pd.read_parquet(path)

    def set_dataframe(
        self,
        namespace: str,
        key: str,
        df: pd.DataFrame,
        cache_date: str | None = None,
    ) -> Path:
        """原子写入按日缓存的 DataFrame（Parquet 格式）。"""
        path = self._entry_path(namespace, key, "parquet", cache_date=cache_date)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        return path

    def get_or_fetch_dataframe(
        self,
        namespace: str,
        key: str,
        fetcher: Callable[[], pd.DataFrame],
        cache_date: str | None = None,
        force_refresh: bool = False,
        allow_intraday_stale: bool = False,
    ) -> pd.DataFrame:
        """优先命中当日缓存；未命中或盘中缓存过期时调用 fetcher 并原子写盘（空表不落盘）。"""
        if not force_refresh:
            cached = self.get_dataframe(
                namespace,
                key,
                cache_date=cache_date,
                allow_intraday_stale=allow_intraday_stale,
            )
            if cached is not None:
                return cached
        df = fetcher()
        if df is not None and not df.empty:
            self.set_dataframe(namespace, key, df, cache_date=cache_date)
        return df if df is not None else pd.DataFrame()

    def get_json(
        self,
        namespace: str,
        key: str,
        cache_date: str | None = None,
        *,
        allow_intraday_stale: bool = False,
        now: datetime | None = None,
    ) -> Any | None:
        """读取按日缓存的 JSON 数据，未命中或当日盘中陈旧缓存已过期时返回 None。"""
        path = self._entry_path(namespace, key, "json", cache_date=cache_date)
        if not path.exists():
            return None
        if not allow_intraday_stale and self._is_entry_stale(path, cache_date, now=now):
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set_json(
        self,
        namespace: str,
        key: str,
        payload: Any,
        cache_date: str | None = None,
    ) -> Path:
        """原子写入按日缓存的 JSON 数据。"""
        path = self._entry_path(namespace, key, "json", cache_date=cache_date)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path
