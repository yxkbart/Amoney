"""AkShare 主行情采集器（原生直出前复权，保留换手率并支持按需 60 分钟 K 线）。"""

from __future__ import annotations

import logging
from typing import Any, List

import pandas as pd

from ..normalizer import empty_kline_df, normalize_kline_df, normalize_symbol, to_plain_code
from ..rate_limit import DailyLocalCache, RateLimiter
from .base import MarketDataError, MarketDataProvider

logger = logging.getLogger(__name__)


class AkShareProvider(MarketDataProvider):
    """基于 AkShare 东方财富前复权接口的主数据源。"""

    name = "akshare"

    def __init__(
        self,
        min_interval_sec: float = 0.15,
        cache: DailyLocalCache | None = None,
        ak_module: Any | None = None,
    ) -> None:
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self.cache = cache
        self._ak_override = ak_module

    def _get_ak(self) -> Any:
        if self._ak_override is not None:
            return self._ak_override
        import akshare as ak

        return ak

    def fetch_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """
        拉取单股前复权日线并清洗为标准存储格式（含 turnover_rate 换手率 %）。

        注意：AkShare 东财日线“成交量”单位为手（100 股），统一乘以 100 转为股，与 Baostock 对齐。
        """
        norm_sym = normalize_symbol(symbol)
        plain_code = to_plain_code(norm_sym)
        ak_adjust = "" if adjust == "none" else adjust
        s_str = start_date.replace("-", "")
        e_str = end_date.replace("-", "")

        ak = self._get_ak()
        hist_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist", None)
        if hist_fn is None:
            raise MarketDataError("当前 akshare 版本缺少 stock_zh_a_hist_em / stock_zh_a_hist 接口")

        self.rate_limiter.acquire()
        try:
            raw_df = hist_fn(
                symbol=plain_code,
                period="daily",
                start_date=s_str,
                end_date=e_str,
                adjust=ak_adjust,
            )
        except Exception as exc:
            raise MarketDataError(f"AkShare 拉取 {norm_sym} 日线失败: {exc}") from exc

        if raw_df is None or raw_df.empty:
            return empty_kline_df(include_turnover_rate=True)

        work = raw_df.copy()
        if "成交量" in work.columns:
            work["成交量"] = pd.to_numeric(work["成交量"], errors="coerce") * 100.0
        elif "volume" in work.columns:
            work["volume"] = pd.to_numeric(work["volume"], errors="coerce") * 100.0

        return normalize_kline_df(work, symbol=norm_sym, adjust=adjust, include_turnover_rate=True)

    def fetch_60m_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """按需拉取单股 60 分钟前复权 K 线（内置按日本地缓存，严格输出核心 8 列）。"""
        norm_sym = normalize_symbol(symbol)
        plain_code = to_plain_code(norm_sym)
        cache_key = f"k60m_{plain_code}_{start_date}_{end_date}_{adjust}"
        if self.cache is not None:
            cached = self.cache.get_dataframe("akshare_60m", cache_key)
            if cached is not None and not cached.empty:
                return normalize_kline_df(cached, symbol=norm_sym, adjust=adjust, include_turnover_rate=False)

        ak = self._get_ak()
        min_fn = getattr(ak, "stock_zh_a_hist_min_em", None)
        if min_fn is None:
            raise MarketDataError("当前 akshare 版本缺少 stock_zh_a_hist_min_em 接口")

        s_dt = f"{start_date} 09:30:00" if len(start_date) == 10 else start_date
        e_dt = f"{end_date} 15:00:00" if len(end_date) == 10 else end_date
        ak_adjust = "" if adjust == "none" else adjust

        self.rate_limiter.acquire()
        try:
            raw_df = min_fn(
                symbol=plain_code,
                start_date=s_dt,
                end_date=e_dt,
                period="60",
                adjust=ak_adjust,
            )
        except Exception as exc:
            raise MarketDataError(f"AkShare 拉取 {norm_sym} 60 分钟线失败: {exc}") from exc

        if raw_df is None or raw_df.empty:
            return empty_kline_df(include_turnover_rate=False)

        work = raw_df.copy()
        if "成交量" in work.columns:
            work["成交量"] = pd.to_numeric(work["成交量"], errors="coerce") * 100.0
        cleaned = normalize_kline_df(work, symbol=norm_sym, adjust=adjust, include_turnover_rate=False)
        if self.cache is not None and not cleaned.empty:
            self.cache.set_dataframe("akshare_60m", cache_key, cleaned)
        return cleaned

    def fetch_stock_list(self) -> pd.DataFrame:
        """拉取全市场 A 股代码与名称列表（内置按日本地缓存）。"""
        if self.cache is not None:
            cached = self.cache.get_dataframe("akshare", "stock_list")
            if cached is not None and not cached.empty:
                return cached

        ak = self._get_ak()
        self.rate_limiter.acquire()
        try:
            raw_df = ak.stock_info_a_code_name()
        except Exception as exc:
            raise MarketDataError(f"AkShare 获取股票列表失败: {exc}") from exc

        if raw_df is None or raw_df.empty:
            return pd.DataFrame(columns=["symbol", "name"])

        records = []
        for _, row in raw_df.iterrows():
            code_raw = str(row.get("code") or row.get("代码") or "").strip()
            name_raw = str(row.get("name") or row.get("名称") or "").strip()
            try:
                sym = normalize_symbol(code_raw)
            except ValueError:
                continue
            records.append({"symbol": sym, "name": name_raw})

        out = pd.DataFrame(records, columns=["symbol", "name"]).drop_duplicates(subset=["symbol"]).reset_index(drop=True)
        if self.cache is not None and not out.empty:
            self.cache.set_dataframe("akshare", "stock_list", out)
        return out

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        """拉取 A 股交易日历（若当前 AkShare 版本无日历函数则抛出异常交由备源降级）。"""
        ak = self._get_ak()
        cal_fn = getattr(ak, "tool_trade_date_hist_sina", None)
        if cal_fn is None:
            raise MarketDataError("当前 akshare 版本未提供 tool_trade_date_hist_sina，交由备用源获取交易日历")

        cache_key = f"trade_calendar_{start_date or 'all'}_{end_date or 'all'}"
        if self.cache is not None:
            cached = self.cache.get_json("akshare", cache_key)
            if isinstance(cached, list) and cached:
                return [str(x) for x in cached]

        self.rate_limiter.acquire()
        try:
            df = cal_fn()
        except Exception as exc:
            raise MarketDataError(f"AkShare 获取交易日历失败: {exc}") from exc

        if df is None or df.empty:
            return []
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        days = sorted({pd.Timestamp(x).strftime("%Y-%m-%d") for x in df[col].dropna().tolist()})
        if start_date:
            days = [d for d in days if d >= start_date]
        if end_date:
            days = [d for d in days if d <= end_date]
        if self.cache is not None and days:
            self.cache.set_json("akshare", cache_key, days)
        return days
