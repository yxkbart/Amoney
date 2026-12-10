"""Baostock 备用行情采集器（内部持有进程级全局锁强制串行调用，严禁并发共享连接）。"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, List

import pandas as pd

from ..normalizer import empty_kline_df, normalize_kline_df, normalize_symbol, to_baostock_code
from ..rate_limit import DailyLocalCache, RateLimiter
from .base import MarketDataError, MarketDataProvider

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

# Baostock 底层维护单全局 TCP 会话，必须使用进程级全局互斥锁保证严格串行调用
_BAOSTOCK_GLOBAL_LOCK = threading.Lock()
_BAOSTOCK_LOGGED_IN = False

_ADJUST_FLAG_MAP = {
    "qfq": "2",  # 前复权
    "hfq": "1",  # 后复权
    "none": "3",  # 不复权
}


def ensure_login_locked(bs: Any, force_relogin: bool = False) -> None:
    """
    必须在调用方已持有 _BAOSTOCK_GLOBAL_LOCK 的前提下调用，确保进程级 Baostock 会话处于登录态。
    供 BaostockProvider 与 BenchmarkStore 共享同一会话，避免跨模块重复登出破坏全局状态或死锁。
    """
    global _BAOSTOCK_LOGGED_IN
    if _BAOSTOCK_LOGGED_IN and not force_relogin:
        return
    if force_relogin:
        try:
            bs.logout()
        except Exception:
            pass
        _BAOSTOCK_LOGGED_IN = False

    lg = bs.login()
    if str(getattr(lg, "error_code", "")) != "0":
        raise MarketDataError(
            f"Baostock 登录失败: {getattr(lg, 'error_code', '')} {getattr(lg, 'error_msg', '')}"
        )
    _BAOSTOCK_LOGGED_IN = True


class BaostockProvider(MarketDataProvider):
    """原生支持前复权的 Baostock 备用行情源（严格加锁串行，含换手率与 60 分钟线）。"""

    name = "baostock"

    def __init__(
        self,
        min_interval_sec: float = 0.10,
        cache: DailyLocalCache | None = None,
        bs_module: Any | None = None,
    ) -> None:
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self.cache = cache
        self._bs_override = bs_module

    def _get_bs(self) -> Any:
        if self._bs_override is not None:
            return self._bs_override
        import baostock as bs

        return bs

    def _ensure_login_locked(self, bs: Any, force_relogin: bool = False) -> None:
        """必须在持有 _BAOSTOCK_GLOBAL_LOCK 的前提下调用，委托模块级共享登录态维护。"""
        ensure_login_locked(bs, force_relogin=force_relogin)

    @staticmethod
    def _rs_to_df(rs: Any) -> pd.DataFrame:
        """将 Baostock ResultData 迭代展开为 DataFrame。"""
        rows: List[List[Any]] = []
        while rs.error_code == "0" and rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame(columns=getattr(rs, "fields", []))
        return pd.DataFrame(rows, columns=rs.fields)

    def fetch_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """串行拉取单股前复权日线（volume 单位：股，amount 单位：元，turn 单位：%）。"""
        if adjust not in _ADJUST_FLAG_MAP:
            raise ValueError(f"Baostock 不支持的复权方式: {adjust}")

        norm_sym = normalize_symbol(symbol)
        bs_code = to_baostock_code(norm_sym)
        adjustflag = _ADJUST_FLAG_MAP[adjust]
        bs = self._get_bs()

        with _BAOSTOCK_GLOBAL_LOCK:
            self.rate_limiter.acquire()
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    self._ensure_login_locked(bs, force_relogin=(attempt > 0))
                    rs = bs.query_history_k_data_plus(
                        bs_code,
                        "date,open,high,low,close,volume,amount,turn",
                        start_date=start_date,
                        end_date=end_date,
                        frequency="d",
                        adjustflag=adjustflag,
                    )
                    if str(getattr(rs, "error_code", "")) != "0":
                        raise MarketDataError(
                            f"Baostock 日线查询失败 ({bs_code}): {rs.error_code} {rs.error_msg}"
                        )
                    raw_df = self._rs_to_df(rs)
                    if raw_df.empty:
                        return empty_kline_df(include_turnover_rate=True)
                    return normalize_kline_df(raw_df, symbol=norm_sym, adjust=adjust, include_turnover_rate=True)
                except Exception as exc:
                    last_err = exc
                    logger.warning("Baostock 拉取 %s 第 %d 次失败: %s", norm_sym, attempt + 1, exc)
            raise MarketDataError(f"Baostock 拉取 {norm_sym} 失败: {last_err}") from last_err

    def fetch_60m_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """串行拉取单股 60 分钟前复权 K 线（内置按日本地缓存，输出标准 8 列）。"""
        if adjust not in _ADJUST_FLAG_MAP:
            raise ValueError(f"Baostock 不支持的复权方式: {adjust}")

        norm_sym = normalize_symbol(symbol)
        bs_code = to_baostock_code(norm_sym)
        cache_key = f"k60m_{bs_code}_{start_date}_{end_date}_{adjust}"
        if self.cache is not None:
            cached = self.cache.get_dataframe("baostock_60m", cache_key)
            if cached is not None and not cached.empty:
                return normalize_kline_df(cached, symbol=norm_sym, adjust=adjust, include_turnover_rate=False)

        adjustflag = _ADJUST_FLAG_MAP[adjust]
        bs = self._get_bs()

        with _BAOSTOCK_GLOBAL_LOCK:
            self.rate_limiter.acquire()
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    self._ensure_login_locked(bs, force_relogin=(attempt > 0))
                    rs = bs.query_history_k_data_plus(
                        bs_code,
                        "time,open,high,low,close,volume,amount",
                        start_date=start_date,
                        end_date=end_date,
                        frequency="60",
                        adjustflag=adjustflag,
                    )
                    if str(getattr(rs, "error_code", "")) != "0":
                        raise MarketDataError(
                            f"Baostock 60m 查询失败 ({bs_code}): {rs.error_code} {rs.error_msg}"
                        )
                    raw_df = self._rs_to_df(rs)
                    if raw_df.empty:
                        return empty_kline_df(include_turnover_rate=False)
                    cleaned = normalize_kline_df(raw_df, symbol=norm_sym, adjust=adjust, include_turnover_rate=False)
                    if self.cache is not None and not cleaned.empty:
                        self.cache.set_dataframe("baostock_60m", cache_key, cleaned)
                    return cleaned
                except Exception as exc:
                    last_err = exc
                    logger.warning("Baostock 拉取 %s 60m 第 %d 次失败: %s", norm_sym, attempt + 1, exc)
            raise MarketDataError(f"Baostock 拉取 {norm_sym} 60m 失败: {last_err}") from last_err

    def fetch_stock_list(self) -> pd.DataFrame:
        """串行拉取全市场 A 股上市证券列表（内置按日本地缓存）。"""
        if self.cache is not None:
            cached = self.cache.get_dataframe("baostock", "stock_list")
            if cached is not None and not cached.empty:
                return cached

        bs = self._get_bs()
        with _BAOSTOCK_GLOBAL_LOCK:
            self.rate_limiter.acquire()
            self._ensure_login_locked(bs)
            rs = bs.query_stock_basic()
            if str(getattr(rs, "error_code", "")) != "0":
                raise MarketDataError(f"Baostock 获取股票列表失败: {rs.error_code} {rs.error_msg}")
            raw_df = self._rs_to_df(rs)

        if raw_df.empty:
            return pd.DataFrame(columns=["symbol", "name"])

        if "type" in raw_df.columns:
            raw_df = raw_df.loc[raw_df["type"].astype(str) == "1"]
        if "status" in raw_df.columns:
            raw_df = raw_df.loc[raw_df["status"].astype(str) == "1"]

        records = []
        for _, row in raw_df.iterrows():
            code_raw = str(row.get("code") or "")
            name_raw = str(row.get("code_name") or "").strip()
            try:
                sym = normalize_symbol(code_raw)
            except ValueError:
                continue
            records.append({"symbol": sym, "name": name_raw})

        out = pd.DataFrame(records, columns=["symbol", "name"]).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        if self.cache is not None and not out.empty:
            self.cache.set_dataframe("baostock", "stock_list", out)
        return out

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        """串行拉取 A 股交易日历（内置按日本地缓存）。"""
        today = datetime.now(TZ_SH).strftime("%Y-%m-%d")
        s_dt = start_date or "2015-01-01"
        e_dt = end_date or today
        cache_key = f"trade_calendar_{s_dt}_{e_dt}"

        if self.cache is not None:
            cached = self.cache.get_json("baostock", cache_key)
            if isinstance(cached, list) and cached:
                return [str(x) for x in cached]

        bs = self._get_bs()
        with _BAOSTOCK_GLOBAL_LOCK:
            self.rate_limiter.acquire()
            self._ensure_login_locked(bs)
            rs = bs.query_trade_dates(start_date=s_dt, end_date=e_dt)
            if str(getattr(rs, "error_code", "")) != "0":
                raise MarketDataError(f"Baostock 获取交易日历失败: {rs.error_code} {rs.error_msg}")
            raw_df = self._rs_to_df(rs)

        if raw_df.empty:
            return []
        trading = raw_df.loc[raw_df["is_trading_day"].astype(str) == "1", "calendar_date"].astype(str).tolist()
        days = sorted(set(trading))
        if self.cache is not None and days:
            self.cache.set_json("baostock", cache_key, days)
        return days

    def close(self) -> None:
        """在锁保护下安全登出 Baostock 会话。"""
        global _BAOSTOCK_LOGGED_IN
        with _BAOSTOCK_GLOBAL_LOCK:
            if not _BAOSTOCK_LOGGED_IN:
                return
            try:
                bs = self._get_bs()
                bs.logout()
            finally:
                _BAOSTOCK_LOGGED_IN = False
