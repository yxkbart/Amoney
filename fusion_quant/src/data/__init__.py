"""Phase 1 数据底座：多源采集、强契约清洗、adata 特色数据与零运维本地仓。"""

from .adata_client import ADataClient
from .normalizer import (
    STANDARD_KLINE_COLUMNS,
    STORAGE_KLINE_COLUMNS,
    empty_kline_df,
    normalize_kline_df,
    normalize_symbol,
    to_baostock_code,
    to_czsc_kline_df,
    to_plain_code,
    validate_kline_df,
)
from .providers import (
    AkShareProvider,
    BaostockProvider,
    BatchFetchResult,
    FailoverMarketDataProvider,
    FuyaoProvider,
    FuyaoRateLimitError,
    MarketDataError,
    MarketDataProvider,
)
from .rate_limit import DailyLocalCache, RateLimiter
from .storage import AppSQLiteStore, ParquetDuckDBStore
from .universe import (
    BOARD_LABELS,
    UniversePolicy,
    check_symbol_allowed,
    classify_stock_board,
    filter_stock_list_df,
    is_st_or_delisting_name,
)

__all__ = [
    "ADataClient",
    "AkShareProvider",
    "AppSQLiteStore",
    "BOARD_LABELS",
    "BaostockProvider",
    "BatchFetchResult",
    "DailyLocalCache",
    "FailoverMarketDataProvider",
    "FuyaoProvider",
    "FuyaoRateLimitError",
    "MarketDataError",
    "MarketDataProvider",
    "ParquetDuckDBStore",
    "RateLimiter",
    "STANDARD_KLINE_COLUMNS",
    "STORAGE_KLINE_COLUMNS",
    "UniversePolicy",
    "check_symbol_allowed",
    "classify_stock_board",
    "empty_kline_df",
    "filter_stock_list_df",
    "is_st_or_delisting_name",
    "normalize_kline_df",
    "normalize_symbol",
    "to_baostock_code",
    "to_czsc_kline_df",
    "to_plain_code",
    "validate_kline_df",
]
