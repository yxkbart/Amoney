"""多源行情采集器与降级路由包。"""

from .akshare_provider import AkShareProvider
from .baostock_provider import BaostockProvider
from .base import MarketDataError, MarketDataProvider
from .fuyao_provider import (
    FuyaoProvider,
    FuyaoRateLimitError,
    format_report_label,
    resolve_safe_financial_reports,
    summarize_financial_indicators,
)
from .router import BatchFetchResult, FailoverMarketDataProvider

__all__ = [
    "AkShareProvider",
    "BaostockProvider",
    "BatchFetchResult",
    "FailoverMarketDataProvider",
    "FuyaoProvider",
    "FuyaoRateLimitError",
    "MarketDataError",
    "MarketDataProvider",
    "format_report_label",
    "resolve_safe_financial_reports",
    "summarize_financial_indicators",
]
