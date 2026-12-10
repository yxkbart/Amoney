"""个股新闻/公告聚合器（内置超时隔离、按日缓存、失败降级与历史回放防未来函数截断）。"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd

from src.config import AppSettings
from src.data.normalizer import normalize_symbol, to_plain_code
from src.data.providers.fuyao_provider import (
    DEFAULT_FUYAO_API_BASE,
    FuyaoProvider,
    ms_to_shanghai_date_str,
    ms_to_shanghai_datetime_str,
)
from src.data.rate_limit import DailyLocalCache, RateLimiter, today_shanghai_str

from .schemas import NewsBundle, NewsItem

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))
# 2000-01-01 00:00:00 UTC 毫秒时间戳，用于区分有效毫秒时间戳与普通数字
_MIN_VALID_EPOCH_MS = 946684800000

# 无法在历史回放中核实绝对日期的相对时间关键字
_RELATIVE_TIME_PATTERNS = (
    "刚刚",
    "分钟前",
    "小时前",
    "今天",
    "今日",
    "昨天",
    "昨日",
    "前天",
    "天前",
    "周前",
    "月前",
    "ago",
    "today",
    "yesterday",
    "just now",
)

# 匹配包含明确四位年份的日期格式
_EXPLICIT_DATE_RE = re.compile(
    r"(?P<y>(?:19|20)\d{2})\s*[-/.年]\s*(?P<m>\d{1,2})\s*[-/.月]\s*(?P<d>\d{1,2})"
)
_COMPACT_DATE_RE = re.compile(r"^(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})(?:\d{6})?$")


def parse_verified_published_date(raw_value: Any) -> Tuple[str | None, bool]:
    """
    严格解析新闻/公告的明确发布日期（YYYY-MM-DD）。

    防未来函数红线：
    - 仅当能够解析出包含明确 4 位年份、合法月份与日期的绝对日期时，返回 (YYYY-MM-DD, True)；
    - 对空值、相对时间（如“刚刚”“3小时前”“今天”）、缺少明确年份（如“11-28”）一律返回 (None, False)。
    """
    if raw_value is None:
        return None, False

    if isinstance(raw_value, datetime):
        return raw_value.strftime("%Y-%m-%d"), True
    if isinstance(raw_value, date):
        return raw_value.strftime("%Y-%m-%d"), True
    if isinstance(raw_value, pd.Timestamp):
        if pd.isna(raw_value):
            return None, False
        return raw_value.strftime("%Y-%m-%d"), True
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        if raw_value >= _MIN_VALID_EPOCH_MS:
            try:
                return ms_to_shanghai_date_str(raw_value), True
            except (TypeError, ValueError, OSError):
                return None, False
        return None, False

    text = str(raw_value).strip()
    if not text or text.lower() in ("nan", "none", "null", "nat", "-"):
        return None, False

    lower_text = text.lower()
    if any(tok in lower_text for tok in _RELATIVE_TIME_PATTERNS):
        return None, False

    m = _EXPLICIT_DATE_RE.search(text)
    if m:
        try:
            dt_obj = date(int(m.group("y")), int(m.group("m")), int(m.group("d")))
            return dt_obj.strftime("%Y-%m-%d"), True
        except ValueError:
            return None, False

    compact_match = _COMPACT_DATE_RE.match(text)
    if compact_match:
        try:
            dt_obj = date(
                int(compact_match.group("y")),
                int(compact_match.group("m")),
                int(compact_match.group("d")),
            )
            return dt_obj.strftime("%Y-%m-%d"), True
        except ValueError:
            return None, False

    return None, False


def _run_with_timeout(fn: Callable[[], Any], timeout_sec: float) -> Any:
    """在独立单线程执行器中执行外部抓取并强制施加超时，防止弱网阻塞主流程。"""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=max(0.1, float(timeout_sec)))
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"新闻抓取超过 {timeout_sec}s 超时阈值") from exc
    finally:
        # 不等待已超时的僵尸网络线程，避免卡死调用方
        executor.shutdown(wait=False, cancel_futures=True)


def _normalize_raw_record(raw: Dict[str, Any], default_source: str = "eastmoney") -> NewsItem | None:
    """将不同上游字段格式的原始新闻/公告字典标准化为 NewsItem。"""
    title = str(
        raw.get("title")
        or raw.get("新闻标题")
        or raw.get("公告标题")
        or raw.get("标题")
        or ""
    ).strip()
    if not title:
        return None

    summary = str(
        raw.get("summary")
        or raw.get("新闻内容")
        or raw.get("内容")
        or raw.get("公告类型")
        or ""
    ).strip()
    if len(summary) > 240:
        summary = summary[:237] + "..."

    source = str(
        raw.get("source")
        or raw.get("文章来源")
        or raw.get("来源")
        or raw.get("author")
        or default_source
    ).strip() or default_source

    # 优先处理同花顺 Fuyao 提供的精确毫秒级 publish_time_ms，保证 as_of_date 截断精准无歧义
    pub_ms = raw.get("publish_time_ms")
    pub_date: str | None = None
    verified = False
    published_at_str = ""

    if isinstance(pub_ms, (int, float)) and not isinstance(pub_ms, bool) and pub_ms >= _MIN_VALID_EPOCH_MS:
        try:
            published_at_str = ms_to_shanghai_datetime_str(pub_ms)
            pub_date = published_at_str[:10]
            verified = True
        except (TypeError, ValueError, OSError):
            pub_date, verified = None, False

    if not verified:
        raw_pub = (
            raw.get("published_at")
            or raw.get("发布时间")
            or raw.get("公告日期")
            or raw.get("日期")
            or raw.get("date")
            or ""
        )
        pub_date, verified = parse_verified_published_date(raw_pub)
        published_at_str = str(raw_pub).strip() if raw_pub is not None else ""

    url = str(
        raw.get("url")
        or raw.get("jump_url")
        or raw.get("新闻链接")
        or raw.get("网址")
        or ""
    ).strip()

    return NewsItem(
        title=title,
        summary=summary,
        source=source,
        published_at=published_at_str,
        published_date=pub_date,
        url=url,
        date_verified=verified,
    )


def filter_news_for_as_of_date(
    items: List[NewsItem],
    as_of_date: str | None,
    max_items: int = 8,
    strict_historical: bool | None = None,
) -> Tuple[List[NewsItem], int, int]:
    """
    按评估日期 as_of_date 对新闻列表执行防未来函数截断与去重排序。

    规则：
    - 当 strict_historical 为 True（或未显式指定且传入了 as_of_date）：
      1) 无法核实发布日期（date_verified=False 或 published_date 为空）的资讯直接丢弃置空；
      2) published_date > as_of_date 的未来资讯严格剔除；
    - 当未传 as_of_date（实时模式）：仅保留已解析日期且按时间倒序排列（无日期资讯放在最后）。
    """
    cutoff = as_of_date.strip() if as_of_date else None
    enforce_strict = bool(cutoff) if strict_historical is None else bool(strict_historical and cutoff)

    kept: List[NewsItem] = []
    seen_titles: set[str] = set()
    dropped_future = 0
    dropped_unverified = 0

    for item in items:
        # 二次复核发布日期，防止外部缓存篡改 date_verified 标志
        parsed_date, verified = parse_verified_published_date(
            item.published_date or item.published_at
        )
        clean_item = item.model_copy(
            update={"published_date": parsed_date, "date_verified": verified}
        )

        if enforce_strict and cutoff is not None:
            if not clean_item.date_verified or clean_item.published_date is None:
                dropped_unverified += 1
                continue
            if clean_item.published_date > cutoff:
                dropped_future += 1
                continue
        elif cutoff is not None and clean_item.published_date is not None:
            if clean_item.published_date > cutoff:
                dropped_future += 1
                continue

        dedup_key = f"{clean_item.published_date or ''}|{clean_item.title}"
        if dedup_key in seen_titles:
            continue
        seen_titles.add(dedup_key)
        kept.append(clean_item)

    kept.sort(
        key=lambda x: (x.published_date or "0000-00-00", x.published_at or ""),
        reverse=True,
    )
    return kept[: max(1, int(max_items))], dropped_future, dropped_unverified


class NewsAggregator:
    """
    个股新闻/公告聚合器：
    - 主备数据源：优先同花顺 Fuyao（GET /api/news/stock/timeline-list，含精确毫秒 publish_time_ms），
      失败或未配置 Key 时自动降级至 AkShare（stock_news_em）；
    - 支持超时隔离（timeout_sec）、按日缓存（DailyLocalCache）与异常优雅降级；
    - 历史 as_of_date 回放时严格按发布时间截断，无法核实发布日期的资讯一律置空。
    """

    def __init__(
        self,
        cache: DailyLocalCache | None = None,
        timeout_sec: float = 8.0,
        min_interval_sec: float = 0.2,
        ak_module: Any | None = None,
        custom_fetcher: Callable[[str], List[Dict[str, Any]]] | None = None,
        fuyao_provider: FuyaoProvider | None = None,
        fuyao_api_key: str = "",
        fuyao_api_base: str = DEFAULT_FUYAO_API_BASE,
        fuyao_timeout_sec: float | None = None,
    ) -> None:
        self.cache = cache
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self._ak_override = ak_module
        self._custom_fetcher = custom_fetcher
        self._fuyao_provider = fuyao_provider
        self._fuyao_api_key = str(fuyao_api_key or "").strip()
        self._fuyao_api_base = str(fuyao_api_base or DEFAULT_FUYAO_API_BASE).strip()
        self._fuyao_timeout_sec = float(
            fuyao_timeout_sec if fuyao_timeout_sec is not None else self.timeout_sec
        )

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings,
        timeout_sec: float | None = None,
        fuyao_provider: FuyaoProvider | None = None,
    ) -> "NewsAggregator":
        """根据全局配置构建新闻聚合器（配置了 FUYAO_API_KEY 时自动以 Fuyao 为主源）。"""
        eff_timeout = float(timeout_sec if timeout_sec is not None else settings.news_timeout_sec)
        return cls(
            cache=DailyLocalCache(settings.cache_dir),
            timeout_sec=eff_timeout,
            min_interval_sec=settings.fuyao_min_interval_sec,
            fuyao_provider=fuyao_provider,
            fuyao_api_key=settings.fuyao_api_key,
            fuyao_api_base=settings.fuyao_api_base,
            fuyao_timeout_sec=min(eff_timeout, settings.fuyao_timeout_sec),
        )

    @property
    def _has_fuyao(self) -> bool:
        return self._fuyao_provider is not None or bool(self._fuyao_api_key)

    def _get_ak(self) -> Any:
        if self._ak_override is not None:
            return self._ak_override
        import akshare as ak

        return ak

    def _fetch_from_fuyao(self, symbol: str, size: int = 20) -> List[Dict[str, Any]]:
        """主源：通过同花顺 Fuyao 个股分时新闻接口抓取资讯（含毫秒级 publish_time_ms）。"""
        owns_provider = self._fuyao_provider is None
        provider = self._fuyao_provider
        if provider is None:
            if not self._fuyao_api_key:
                raise RuntimeError("未配置 FUYAO_API_KEY")
            provider = FuyaoProvider(
                api_key=self._fuyao_api_key,
                api_base=self._fuyao_api_base,
                timeout_sec=min(self.timeout_sec, self._fuyao_timeout_sec),
                min_interval_sec=0.0,
            )
        try:
            self.rate_limiter.acquire()
            return provider.fetch_stock_news_timeline(symbol=symbol, offset="first", size=size)
        finally:
            if owns_provider:
                provider.close()

    def _fetch_from_akshare(self, symbol: str) -> List[Dict[str, Any]]:
        """备源：从 AkShare 东方财富个股资讯接口抓取原始新闻记录。"""
        plain_code = to_plain_code(symbol)
        ak = self._get_ak()
        news_fn = getattr(ak, "stock_news_em", None)
        if news_fn is None:
            raise RuntimeError("当前 akshare 版本缺少 stock_news_em 接口")
        self.rate_limiter.acquire()
        df = news_fn(symbol=plain_code)
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return []
        return df.to_dict(orient="records")

    def _read_cached_bundle(
        self,
        norm_sym: str,
        cutoff: str | None,
        cache_key: str,
        cache_date: str,
        max_items: int,
        provider_label: str = "cache",
        allow_intraday_stale: bool = False,
    ) -> NewsBundle | None:
        """从本地按日缓存读取并再次执行严格防未来函数截断。"""
        if self.cache is None:
            return None
        cached = self.cache.get_json(
            "news",
            cache_key,
            cache_date=cache_date,
            allow_intraday_stale=allow_intraday_stale,
        )
        if not isinstance(cached, list):
            return None
        raw_items = [
            it
            for it in (_normalize_raw_record(r, default_source=provider_label) for r in cached if isinstance(r, dict))
            if it is not None
        ]
        filtered, drop_f, drop_u = filter_news_for_as_of_date(
            raw_items,
            as_of_date=cutoff,
            max_items=max_items,
            strict_historical=bool(cutoff),
        )
        return NewsBundle(
            symbol=norm_sym,
            as_of_date=cutoff,
            status="ok" if filtered else "empty",
            items=filtered,
            fetched_count=len(raw_items),
            dropped_future_count=drop_f,
            dropped_unverified_count=drop_u,
            from_cache=True,
            provider=provider_label,
        )

    def fetch_stock_news(
        self,
        symbol: str,
        as_of_date: str | None = None,
        max_items: int = 8,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> NewsBundle:
        """
        聚合单只股票的新闻/公告并执行防未来函数截断。

        任何网络超时、限流或解析异常均降级至备源或返回空列表（status='unavailable'），绝不中断上游 AI 研判。
        """
        norm_sym = normalize_symbol(symbol)
        cutoff = as_of_date.strip() if as_of_date else None
        today_str = today_shanghai_str()
        is_historical = bool(cutoff and cutoff < today_str)
        cache_date = cutoff or today_str
        plain = to_plain_code(norm_sym)
        use_fuyao_key = self._custom_fetcher is None and self._has_fuyao
        cache_key = f"stock_news_fuyao_{plain}" if use_fuyao_key else f"stock_news_{plain}"
        cache_provider_label = "fuyao_cache" if use_fuyao_key else "cache"

        # 1. 离线模式：仅尝试读取本地当日/目标日缓存，无缓存时优雅跳过（离线允许兜底读取同日盘中缓存）
        if offline:
            hit = self._read_cached_bundle(
                norm_sym,
                cutoff,
                cache_key,
                cache_date,
                max_items,
                provider_label=cache_provider_label,
                allow_intraday_stale=True,
            )
            if hit is None and use_fuyao_key:
                hit = self._read_cached_bundle(
                    norm_sym,
                    cutoff,
                    f"stock_news_{plain}",
                    cache_date,
                    max_items,
                    provider_label="cache",
                    allow_intraday_stale=True,
                )
            if hit is not None:
                return hit
            return NewsBundle(
                symbol=norm_sym,
                as_of_date=cutoff,
                status="skipped_offline",
                items=[],
                from_cache=False,
                provider="",
            )

        # 2. 非强制刷新时优先命中按日本地缓存（读取后同样执行严格时间截断）
        if not force_refresh:
            hit = self._read_cached_bundle(
                norm_sym, cutoff, cache_key, cache_date, max_items, provider_label=cache_provider_label
            )
            if hit is not None:
                return hit

        # 3. 带超时隔离按主备顺序拉取远程资讯（优先 Fuyao，失败自动降级 AkShare）
        sources: List[Tuple[str, Callable[[str], List[Dict[str, Any]]]]] = []
        if self._custom_fetcher is not None:
            sources.append(("custom", self._custom_fetcher))
        else:
            if self._has_fuyao:
                sources.append(("fuyao", lambda s: self._fetch_from_fuyao(s, size=20)))
            sources.append(("akshare", self._fetch_from_akshare))

        raw_records: List[Dict[str, Any]] = []
        used_provider = ""
        any_succeeded = False
        last_err: Exception | None = None

        for idx, (src_name, fetcher) in enumerate(sources):
            try:
                fetched = _run_with_timeout(lambda f=fetcher: f(norm_sym), timeout_sec=self.timeout_sec)
                if not isinstance(fetched, list):
                    fetched = []
                any_succeeded = True
                if fetched:
                    raw_records = fetched
                    used_provider = src_name
                    break
                if not used_provider:
                    used_provider = src_name
                if idx < len(sources) - 1:
                    logger.info(
                        "新闻源 [%s] 返回 %s 空列表，尝试备用源 [%s]",
                        src_name,
                        norm_sym,
                        sources[idx + 1][0],
                    )
            except Exception as exc:
                last_err = exc
                if idx < len(sources) - 1:
                    logger.warning(
                        "新闻源 [%s] 拉取 %s 失败/超时（%s），自动降级至 [%s]",
                        src_name,
                        norm_sym,
                        exc,
                        sources[idx + 1][0],
                    )
                else:
                    logger.warning("拉取 %s 个股新闻失败/超时，已降级为空资讯继续研判: %s", norm_sym, exc)

        if not any_succeeded:
            return NewsBundle(
                symbol=norm_sym,
                as_of_date=cutoff,
                status="unavailable",
                items=[],
                from_cache=False,
                provider="",
                error=str(last_err) if last_err is not None else "新闻源不可用",
            )

        default_src = "fuyao" if used_provider == "fuyao" else "eastmoney"
        parsed_items = [
            it
            for it in (_normalize_raw_record(r, default_source=default_src) for r in raw_records if isinstance(r, dict))
            if it is not None
        ]
        filtered, drop_f, drop_u = filter_news_for_as_of_date(
            parsed_items,
            as_of_date=cutoff,
            max_items=max_items,
            strict_historical=bool(cutoff),
        )

        # 写入按日缓存：历史回放仅落盘已安全截断的数据，绝不把未来新闻持久化到历史日缓存中
        if self.cache is not None:
            to_cache = [it.model_dump() for it in (filtered if is_historical else parsed_items)]
            try:
                self.cache.set_json("news", cache_key, to_cache, cache_date=cache_date)
            except Exception as exc:
                logger.debug("写入 %s 新闻缓存失败（忽略）: %s", norm_sym, exc)

        return NewsBundle(
            symbol=norm_sym,
            as_of_date=cutoff,
            status="ok" if filtered else "empty",
            items=filtered,
            fetched_count=len(parsed_items),
            dropped_future_count=drop_f,
            dropped_unverified_count=drop_u,
            from_cache=False,
            provider=used_provider,
        )
