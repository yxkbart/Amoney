"""行情数据采集器抽象基类与统一异常定义。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import pandas as pd


class MarketDataError(RuntimeError):
    """行情数据源采集或解析失败的统一异常。"""


class MarketDataProvider(ABC):
    """多源行情采集器抽象接口，屏蔽底层 Fuyao / AkShare / Baostock 差异。"""

    name: str = "base"
    supports_60m: bool = True

    @abstractmethod
    def fetch_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """
        拉取单只股票指定区间的标准日线 DataFrame（核心 8 列 + 可选扩展列 turnover_rate）。
        """

    def fetch_60m_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """可选实现：按需拉取单只股票 60 分钟前复权 K 线（核心 8 列）。"""
        raise MarketDataError(f"数据源 [{self.name}] 未实现 60 分钟 K 线抓取")

    @abstractmethod
    def fetch_stock_list(self) -> pd.DataFrame:
        """拉取全市场 A 股基础代码表，至少包含 ["symbol", "name"] 两列。"""

    @abstractmethod
    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        """拉取按升序排列的 A 股交易日历字符串列表（YYYY-MM-DD）。"""

    def close(self) -> None:
        """可选释放底层连接资源（如 Baostock 会话登出）。"""
        return None
