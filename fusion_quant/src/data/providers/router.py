"""多源行情自动降级路由器（支持主源失败自动切换备源与受控并发批量拉取）。"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from ..normalizer import empty_kline_df, normalize_symbol
from .base import MarketDataError, MarketDataProvider

logger = logging.getLogger(__name__)


@dataclass
class BatchFetchResult:
    """批量拉取结果容器，聚合有效数据、各源命中统计与失败明细。"""

    dataframe: pd.DataFrame
    provider_used: Dict[str, str] = field(default_factory=dict)
    provider_counts: Dict[str, int] = field(default_factory=dict)
    fallback_events: List[Dict[str, str]] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


class FailoverMarketDataProvider(MarketDataProvider):
    """
    多源降级路由器：按优先级依次尝试主源与备源，单源报错或返回空表时自动切换并记录日志。
    """

    name = "failover_router"

    def __init__(self, providers: Sequence[MarketDataProvider], max_workers: int = 6) -> None:
        if not providers:
            raise ValueError("FailoverMarketDataProvider 至少需要提供一个数据源实例")
        self.providers: List[MarketDataProvider] = list(providers)
        self.max_workers = max(1, int(max_workers))

    def fetch_daily_bars_with_meta(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> Tuple[pd.DataFrame, str, List[Dict[str, str]]]:
        """拉取单股日线并返回 (清洗后DataFrame, 实际命中的数据源名称, 降级事件列表)。"""
        norm_sym = normalize_symbol(symbol)
        fallbacks: List[Dict[str, str]] = []
        last_err: Exception | None = None

        for idx, provider in enumerate(self.providers):
            try:
                df = provider.fetch_daily_bars(
                    symbol=norm_sym,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                if df is not None and not df.empty:
                    return df, provider.name, fallbacks
                reason = "返回空数据"
                if idx < len(self.providers) - 1:
                    next_name = self.providers[idx + 1].name
                    logger.warning(
                        "数据源 [%s] 拉取 %s (%s~%s) %s，自动降级至 [%s]",
                        provider.name,
                        norm_sym,
                        start_date,
                        end_date,
                        reason,
                        next_name,
                    )
                    fallbacks.append(
                        {
                            "symbol": norm_sym,
                            "from": provider.name,
                            "to": next_name,
                            "reason": reason,
                        }
                    )
            except Exception as exc:
                last_err = exc
                if idx < len(self.providers) - 1:
                    next_name = self.providers[idx + 1].name
                    logger.warning(
                        "数据源 [%s] 拉取 %s 失败（%s），自动降级至 [%s]",
                        provider.name,
                        norm_sym,
                        exc,
                        next_name,
                    )
                    fallbacks.append(
                        {
                            "symbol": norm_sym,
                            "from": provider.name,
                            "to": next_name,
                            "reason": str(exc),
                        }
                    )
                else:
                    logger.error("所有数据源均无法拉取 %s：%s", norm_sym, exc)

        if last_err is not None:
            raise MarketDataError(f"所有数据源均失败（symbol={norm_sym}）: {last_err}") from last_err
        return empty_kline_df(), self.providers[-1].name, fallbacks

    def fetch_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """实现基类接口：按主备优先级降级拉取单股日线。"""
        df, _used, _events = self.fetch_daily_bars_with_meta(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
        return df

    def fetch_60m_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """按主备优先级降级拉取单股 60 分钟前复权 K 线（自动跳过不支持 60m 的主源如 Fuyao，走 AkShare → Baostock）。"""
        norm_sym = normalize_symbol(symbol)
        eligible = [p for p in self.providers if getattr(p, "supports_60m", True)]
        if not eligible:
            raise MarketDataError(f"当前路由器中没有任何支持 60m K 线的数据源（symbol={norm_sym}）")

        last_err: Exception | None = None
        for idx, provider in enumerate(eligible):
            try:
                df = provider.fetch_60m_bars(
                    symbol=norm_sym,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                if df is not None and not df.empty:
                    return df
            except Exception as exc:
                last_err = exc
                if idx < len(eligible) - 1:
                    logger.warning(
                        "数据源 [%s] 拉取 %s 60m 失败（%s），自动降级至 [%s]",
                        provider.name,
                        norm_sym,
                        exc,
                        eligible[idx + 1].name,
                    )
        if last_err is not None:
            raise MarketDataError(f"所有数据源均无法拉取 {norm_sym} 60m K线: {last_err}") from last_err
        return empty_kline_df()

    def fetch_daily_bars_batch(
        self,
        symbol_date_ranges: Dict[str, Tuple[str, str]],
        adjust: str = "qfq",
        max_workers: int | None = None,
    ) -> BatchFetchResult:
        """
        批量拉取多只股票日线并在内存合并返回单张 DataFrame（避免单股反复写盘）。

        策略：
        1. 若首位主源提供原生批量接口（如 Fuyao historical-batch，每批最多 10 只），
           对同起止区间的多股（>=2 只）按每批 10 只批量拉取；
        2. 批量接口报错（含 HTTP 429 / code=4001 限流）或单股返回空数据时，
           仅对未命中标的自动降级至备用源（AkShare → Baostock）；
        3. 即使触发并发降级至 Baostock，BaostockProvider 内部持有全局线程锁强制串行。
        """
        if not symbol_date_ranges:
            return BatchFetchResult(dataframe=empty_kline_df())

        workers = max(1, int(max_workers or self.max_workers))
        frames: List[pd.DataFrame] = []
        provider_used: Dict[str, str] = {}
        provider_counts: Dict[str, int] = {}
        fallback_events: List[Dict[str, str]] = []
        errors: Dict[str, str] = {}

        norm_ranges: Dict[str, Tuple[str, str]] = {
            normalize_symbol(sym): (start_dt, end_dt)
            for sym, (start_dt, end_dt) in symbol_date_ranges.items()
        }

        primary = self.providers[0]
        native_batch_fn = getattr(primary, "fetch_daily_bars_batch_native", None)
        remaining_for_full_chain: Dict[str, Tuple[str, str]] = {}
        fallback_for_backups: Dict[str, Tuple[str, str]] = {}

        if callable(native_batch_fn):
            # 按相同的 (start_date, end_date) 分组，最大化利用原生批量接口
            grouped: Dict[Tuple[str, str], List[str]] = {}
            for sym, rng in norm_ranges.items():
                grouped.setdefault(rng, []).append(sym)

            batch_limit = 10
            for (start_dt, end_dt), syms in grouped.items():
                if len(syms) == 1:
                    remaining_for_full_chain[syms[0]] = (start_dt, end_dt)
                    continue

                for i in range(0, len(syms), batch_limit):
                    chunk = syms[i : i + batch_limit]
                    try:
                        batch_map = native_batch_fn(
                            symbols=chunk,
                            start_date=start_dt,
                            end_date=end_dt,
                            adjust=adjust,
                        )
                    except Exception as exc:
                        if len(self.providers) > 1:
                            next_name = self.providers[1].name
                            logger.warning(
                                "数据源 [%s] 批量拉取 %d 只股票 (%s~%s) 失败（%s），自动降级至 [%s]",
                                primary.name,
                                len(chunk),
                                start_dt,
                                end_dt,
                                exc,
                                next_name,
                            )
                            for sym in chunk:
                                fallback_events.append(
                                    {
                                        "symbol": sym,
                                        "from": primary.name,
                                        "to": next_name,
                                        "reason": str(exc),
                                    }
                                )
                                fallback_for_backups[sym] = (start_dt, end_dt)
                        else:
                            for sym in chunk:
                                errors[sym] = str(exc)
                        continue

                    for sym in chunk:
                        df = batch_map.get(sym) if isinstance(batch_map, dict) else None
                        if df is not None and not df.empty:
                            frames.append(df)
                            provider_used[sym] = primary.name
                            provider_counts[primary.name] = provider_counts.get(primary.name, 0) + 1
                        elif len(self.providers) > 1:
                            next_name = self.providers[1].name
                            logger.warning(
                                "数据源 [%s] 批量拉取 %s (%s~%s) 返回空数据，自动降级至 [%s]",
                                primary.name,
                                sym,
                                start_dt,
                                end_dt,
                                next_name,
                            )
                            fallback_events.append(
                                {
                                    "symbol": sym,
                                    "from": primary.name,
                                    "to": next_name,
                                    "reason": "返回空数据",
                                }
                            )
                            fallback_for_backups[sym] = (start_dt, end_dt)
        else:
            remaining_for_full_chain = norm_ranges

        # 1. 对原生批量未命中/失败的标的，直接交由备用源链（AkShare → Baostock）接力降级
        if fallback_for_backups and len(self.providers) > 1:
            backup_router = FailoverMarketDataProvider(self.providers[1:], max_workers=workers)
            backup_res = backup_router.fetch_daily_bars_batch(
                symbol_date_ranges=fallback_for_backups,
                adjust=adjust,
                max_workers=workers,
            )
            if not backup_res.dataframe.empty:
                frames.append(backup_res.dataframe)
            provider_used.update(backup_res.provider_used)
            for pname, cnt in backup_res.provider_counts.items():
                provider_counts[pname] = provider_counts.get(pname, 0) + cnt
            fallback_events.extend(backup_res.fallback_events)
            errors.update(backup_res.errors)

        # 2. 对单股或非批量主源走完整主备降级链
        if remaining_for_full_chain:
            def _worker(sym: str, start_dt: str, end_dt: str) -> Tuple[str, pd.DataFrame, str, List[Dict[str, str]]]:
                df, used, events = self.fetch_daily_bars_with_meta(
                    symbol=sym,
                    start_date=start_dt,
                    end_date=end_dt,
                    adjust=adjust,
                )
                return sym, df, used, events

            if workers == 1 or len(remaining_for_full_chain) == 1:
                for norm_sym, (start_dt, end_dt) in remaining_for_full_chain.items():
                    try:
                        _, df, used, events = _worker(norm_sym, start_dt, end_dt)
                        fallback_events.extend(events)
                        if not df.empty:
                            frames.append(df)
                            provider_used[norm_sym] = used
                            provider_counts[used] = provider_counts.get(used, 0) + 1
                    except Exception as exc:
                        errors[norm_sym] = str(exc)
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_map = {
                        executor.submit(_worker, norm_sym, start_dt, end_dt): norm_sym
                        for norm_sym, (start_dt, end_dt) in remaining_for_full_chain.items()
                    }
                    for fut in as_completed(future_map):
                        norm_sym = future_map[fut]
                        try:
                            _, df, used, events = fut.result()
                            fallback_events.extend(events)
                            if not df.empty:
                                frames.append(df)
                                provider_used[norm_sym] = used
                                provider_counts[used] = provider_counts.get(used, 0) + 1
                        except Exception as exc:
                            errors[norm_sym] = str(exc)

        merged = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["symbol", "dt"], ascending=True)
            .drop_duplicates(subset=["symbol", "dt"], keep="last")
            .reset_index(drop=True)
            if frames
            else empty_kline_df()
        )
        return BatchFetchResult(
            dataframe=merged,
            provider_used=provider_used,
            provider_counts=provider_counts,
            fallback_events=fallback_events,
            errors=errors,
        )

    def fetch_stock_list(self) -> pd.DataFrame:
        """按主备优先级拉取全市场 A 股列表。"""
        last_err: Exception | None = None
        for idx, provider in enumerate(self.providers):
            try:
                df = provider.fetch_stock_list()
                if df is not None and not df.empty:
                    return df
            except Exception as exc:
                last_err = exc
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "数据源 [%s] 获取股票列表失败（%s），自动降级至 [%s]",
                        provider.name,
                        exc,
                        self.providers[idx + 1].name,
                    )
        if last_err is not None:
            raise MarketDataError(f"所有数据源均无法获取股票列表: {last_err}") from last_err
        return pd.DataFrame(columns=["symbol", "name"])

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        """按主备优先级拉取交易日历。"""
        last_err: Exception | None = None
        for idx, provider in enumerate(self.providers):
            try:
                days = provider.fetch_trade_calendar(start_date=start_date, end_date=end_date)
                if days:
                    return days
            except Exception as exc:
                last_err = exc
                if idx < len(self.providers) - 1:
                    logger.warning(
                        "数据源 [%s] 获取交易日历失败（%s），自动降级至 [%s]",
                        provider.name,
                        exc,
                        self.providers[idx + 1].name,
                    )
        if last_err is not None:
            raise MarketDataError(f"所有数据源均无法获取交易日历: {last_err}") from last_err
        return []

    def close(self) -> None:
        """依次关闭所有下属数据源连接。"""
        for provider in self.providers:
            try:
                provider.close()
            except Exception:
                logger.exception("关闭数据源 [%s] 时发生异常", provider.name)
