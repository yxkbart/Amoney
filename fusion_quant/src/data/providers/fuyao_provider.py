"""同花顺 Fuyao 金融数据 API 主力数据源采集器（支持单股/批量前复权日线、代码表、交易日历、指数、新闻、估值、异动与财报指标）。"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import httpx
import pandas as pd

from ..normalizer import empty_kline_df, normalize_kline_df, normalize_symbol
from ..rate_limit import DailyLocalCache, RateLimiter
from .base import MarketDataError, MarketDataProvider

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

DEFAULT_FUYAO_API_BASE = "https://fuyao.aicubes.cn"
FUYAO_HISTORICAL_BATCH_LIMIT = 10
FUYAO_INDEX_BATCH_LIMIT = 10
FUYAO_SNAPSHOT_BATCH_LIMIT = 100
FUYAO_VALUATION_BATCH_LIMIT = 100
FUYAO_ANOMALY_BATCH_LIMIT = 50
FUYAO_TICKER_PAGE_LIMIT = 1000

_FUYAO_ADJUST_TO_API: Dict[str, str] = {
    "qfq": "forward",
    "hfq": "backward",
    "none": "none",
    "forward": "forward",
    "backward": "backward",
}

_FUYAO_ADJUST_TO_LOCAL: Dict[str, str] = {
    "qfq": "qfq",
    "hfq": "hfq",
    "none": "none",
    "forward": "qfq",
    "backward": "hfq",
}


class FuyaoRateLimitError(MarketDataError):
    """Fuyao 触发限流异常（HTTP 429 或响应信封 code=4001），用于退避重试或触发多源降级。"""

    def __init__(self, message: str, retry_after_sec: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


class _FuyaoTransientError(MarketDataError):
    """内部瞬时网络/5xx 异常标记（仅在启用重试时触发短暂退避）。"""


class _FuyaoDataUnavailableError(MarketDataError):
    """Fuyao 业务层数据暂不可用异常（如 code=3002/5003，某报告期未披露或休市无数据）。"""


# 同花顺 Fuyao 财报指标 index_id 到标准化中文字义键名映射
_FINANCIAL_INDEX_MAP: Dict[str, str] = {
    "calculate_operating_income_yoy_growth_ratio": "revenue_yoy_pct",
    "calculate_operating_profit_yoy_growth_ratio": "op_profit_yoy_pct",
    "calculate_parent_holder_net_profit_yoy_growth_ratio": "net_profit_yoy_pct",
    "total_assets_growth_ratio": "total_assets_yoy_pct",
    "index_weighted_avg_roe": "roe_weighted_pct",
    "index_deduct_weighted_avg_roe": "roe_deduct_pct",
    "sale_gross_margin": "gross_margin_pct",
    "sale_net_interest_ratio": "net_margin_pct",
    "total_assets_net_ratio": "roa_pct",
    "assets_debt_ratio": "debt_to_asset_pct",
    "current_ratio": "current_ratio",
    "quick_ratio": "quick_ratio",
    "cash_ratio": "cash_ratio_pct",
    "earned_interest_multiple": "interest_coverage",
    "net_profit_cash_content": "net_profit_cash_content_pct",
    "operating_cash_flow_net_divide_income": "ocf_to_revenue_pct",
    "cash_operating_index": "cash_operating_index",
    "inventory_turnover_ratio": "inventory_turnover",
    "receive_account_turnover_ratio": "receivable_turnover",
    "long_term_debt_equity_ratio": "long_term_debt_equity_pct",
}

_REPORT_RE = re.compile(r"^(?P<year>\d{4})-(?P<q>[1-4])$")


def _to_float_or_none(val: Any) -> float | None:
    """安全将接口返回值解析为浮点数，空值或非法文本返回 None。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if val != val:  # NaN 检查
            return None
        return float(val)
    text = str(val).strip()
    if not text or text.lower() in ("none", "null", "nan", "-", "--"):
        return None
    try:
        num = float(text)
        return None if num != num else num
    except (TypeError, ValueError):
        return None


def format_report_label(report: str) -> str:
    """将 Fuyao 报告期代码（如 2026-3）转换为中文可读标签（如 2026Q3 / 2026中报 / 2026年报）。"""
    clean = str(report or "").strip()
    m = _REPORT_RE.match(clean)
    if not m:
        return clean or "未知报告期"
    year = m.group("year")
    q = m.group("q")
    suffix_map = {"1": "Q1", "2": "中报", "3": "Q3", "4": "年报"}
    return f"{year}{suffix_map.get(q, f'Q{q}')}"


def resolve_safe_financial_reports(as_of_date: str | None = None) -> List[str]:
    """
    严格按 A 股法定财报披露截止日推算无未来函数泄露的安全报告期优先级序列：
    - 年报 (YYYY-4) 与一季报 (YYYY-1) 法定截止日：04-30
    - 中报 (YYYY-2) 法定截止日：08-31
    - 三季报 (YYYY-3) 法定截止日：10-31
    仅返回截至 as_of_date 已法定全部披露完毕的报告期，避免历史回放出现未来函数泄露。
    """
    dt_str = str(as_of_date or "").strip()[:10]
    if dt_str:
        try:
            ref_dt = datetime.strptime(dt_str, "%Y-%m-%d")
        except ValueError:
            ref_dt = datetime.now(TZ_SH)
    else:
        ref_dt = datetime.now(TZ_SH)

    y = ref_dt.year
    mmdd = (ref_dt.month, ref_dt.day)
    if mmdd >= (11, 1):
        # 11月1日及以后：当年三季报已于 10-31 前全量披露完毕
        return [f"{y}-3", f"{y}-2", f"{y}-1"]
    if mmdd >= (9, 1):
        # 9月1日~10月31日：当年中报已于 08-31 前全量披露完毕
        return [f"{y}-2", f"{y}-1", f"{y - 1}-4"]
    if mmdd >= (5, 1):
        # 5月1日~8月31日：当年一季报与上年年报已于 04-30 前全量披露完毕
        return [f"{y}-1", f"{y - 1}-4", f"{y - 1}-3"]
    # 1月1日~4月30日：上年三季报已于上年 10-31 前全量披露完毕
    return [f"{y - 1}-3", f"{y - 1}-2", f"{y - 1}-1"]


def summarize_financial_indicators(
    raw_data: Mapping[str, Any] | None,
    requested_report: str = "",
) -> Dict[str, Any] | None:
    """
    将 Fuyao /api/a-share/financials/indicators 返回体清洗为结构化财报摘要，
    并确定性提炼亏损标志、扣非水分警示、财务质量层级与排雷标签。
    """
    if not isinstance(raw_data, Mapping):
        return None
    abilities = raw_data.get("abilities")
    if not isinstance(abilities, list) or not abilities:
        return None

    raw_indicators: Dict[str, float | None] = {}
    for ab in abilities:
        if not isinstance(ab, Mapping):
            continue
        for item in ab.get("indicators") or []:
            if not isinstance(item, Mapping):
                continue
            idx_id = str(item.get("index_id") or "").strip()
            if not idx_id:
                continue
            raw_indicators[idx_id] = _to_float_or_none(item.get("value"))

    if not raw_indicators or all(v is None for v in raw_indicators.values()):
        return None

    report_code = str(raw_data.get("report") or requested_report or "").strip()
    raw_code = str(raw_data.get("thscode") or "").strip()
    try:
        norm_sym = normalize_symbol(raw_code) if raw_code else ""
    except ValueError:
        norm_sym = raw_code.upper()

    parsed: Dict[str, Any] = {
        "source": "fuyao",
        "thscode": norm_sym,
        "report": report_code,
        "report_label": format_report_label(report_code),
    }
    for src_key, dst_key in _FINANCIAL_INDEX_MAP.items():
        val = raw_indicators.get(src_key)
        parsed[dst_key] = round(val, 2) if val is not None else None

    roe_deduct = parsed.get("roe_deduct_pct")
    roe_weighted = parsed.get("roe_weighted_pct")
    gross_margin = parsed.get("gross_margin_pct")
    net_margin = parsed.get("net_margin_pct")
    rev_yoy = parsed.get("revenue_yoy_pct")
    np_yoy = parsed.get("net_profit_yoy_pct")
    debt_ratio = parsed.get("debt_to_asset_pct")
    current_ratio = parsed.get("current_ratio")
    quick_ratio = parsed.get("quick_ratio")
    cash_content = parsed.get("net_profit_cash_content_pct")
    ocf_to_rev = parsed.get("ocf_to_revenue_pct")

    # 判定主业亏损与扣非利润水分
    is_loss = bool(
        (roe_deduct is not None and roe_deduct < 0.0)
        or (net_margin is not None and net_margin < 0.0)
        or (roe_weighted is not None and roe_weighted < 0.0)
    )
    is_negative_gross_margin = bool(gross_margin is not None and gross_margin < 0.0)
    deduct_water_warning = bool(
        roe_weighted is not None
        and roe_deduct is not None
        and (
            (roe_weighted >= 3.0 and roe_deduct < roe_weighted * 0.5)
            or (roe_weighted > 0.0 and roe_deduct <= 0.0)
        )
    )
    high_debt_low_liquidity = bool(
        debt_ratio is not None
        and debt_ratio >= 70.0
        and quick_ratio is not None
        and quick_ratio < 0.5
    )

    risk_flags: List[str] = []
    if is_negative_gross_margin:
        risk_flags.append(f"毛利率为负({gross_margin:.2f}%)")
    if is_loss:
        loss_parts: List[str] = []
        if roe_deduct is not None and roe_deduct < 0.0:
            loss_parts.append(f"扣非ROE={roe_deduct:.2f}%")
        if net_margin is not None and net_margin < 0.0:
            loss_parts.append(f"净利率={net_margin:.2f}%")
        if not loss_parts and roe_weighted is not None and roe_weighted < 0.0:
            loss_parts.append(f"ROE={roe_weighted:.2f}%")
        risk_flags.append(f"主业亏损({'/'.join(loss_parts)})")
    elif deduct_water_warning:
        risk_flags.append(f"扣非利润水分大(加权ROE={roe_weighted:.2f}% vs 扣非ROE={roe_deduct:.2f}%)")

    if np_yoy is not None and np_yoy <= -50.0 and not is_loss:
        risk_flags.append(f"归母净利大幅下滑({np_yoy:+.1f}%)")
    if debt_ratio is not None and debt_ratio >= 70.0:
        risk_flags.append(f"资产负债率偏高({debt_ratio:.1f}%)")
    if (quick_ratio is not None and quick_ratio < 0.5) or (current_ratio is not None and current_ratio < 0.8):
        risk_flags.append(
            f"短期偿债偏弱(流动={current_ratio if current_ratio is not None else 'N/A'}/速动={quick_ratio if quick_ratio is not None else 'N/A'})"
        )
    ocf_parts: List[str] = []
    if cash_content is not None and cash_content < 0.0 and not is_loss:
        ocf_parts.append(f"净利现金含量={cash_content:.1f}%")
    if ocf_to_rev is not None and ocf_to_rev <= -5.0:
        ocf_parts.append(f"经营现金流/营收={ocf_to_rev:.2f}%")
    if ocf_parts:
        risk_flags.append(f"经营现金流偏弱({'/'.join(ocf_parts)})")

    if is_loss or is_negative_gross_margin or high_debt_low_liquidity:
        financial_tier = "weak"
    elif (
        not risk_flags
        and (roe_deduct is not None and roe_deduct >= 5.0)
        and (rev_yoy is None or rev_yoy >= 0.0)
        and (np_yoy is None or np_yoy >= 0.0)
    ):
        financial_tier = "strong"
    else:
        financial_tier = "neutral"

    parsed.update(
        {
            "is_loss": is_loss,
            "is_negative_gross_margin": is_negative_gross_margin,
            "deduct_water_warning": deduct_water_warning,
            "high_debt_low_liquidity": high_debt_low_liquidity,
            "financial_tier": financial_tier,
            "risk_flags": risk_flags,
            "raw_indicators": raw_indicators,
        }
    )
    return parsed


def _parse_retry_after_header(resp: Any) -> float | None:
    """尝试解析 HTTP 429 响应头中的 Retry-After 秒数。"""
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return val if val >= 0.0 else None
    except (TypeError, ValueError):
        return None


def date_to_shanghai_ms(date_str: str, end_of_day: bool = False) -> int:
    """将 YYYY-MM-DD 日期字符串转为上海时区（Asia/Shanghai）毫秒级 Unix 时间戳。"""
    clean = str(date_str).strip()[:10]
    dt = datetime.strptime(clean, "%Y-%m-%d").replace(tzinfo=TZ_SH)
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999000)
    return int(dt.timestamp() * 1000)


def ms_to_shanghai_date_str(ms: int | float) -> str:
    """将毫秒级 Unix 时间戳按上海时区转为 YYYY-MM-DD 日期字符串。"""
    val = float(ms)
    sec = val / 1000.0 if abs(val) > 1e11 else val
    return datetime.fromtimestamp(sec, tz=TZ_SH).strftime("%Y-%m-%d")


def ms_to_shanghai_datetime_str(ms: int | float) -> str:
    """将毫秒级 Unix 时间戳按上海时区转为 YYYY-MM-DD HH:MM:SS 字符串。"""
    val = float(ms)
    sec = val / 1000.0 if abs(val) > 1e11 else val
    return datetime.fromtimestamp(sec, tz=TZ_SH).strftime("%Y-%m-%d %H:%M:%S")


def _split_date_window(start_date: str, end_date: str, max_span_days: int = 3600) -> List[Tuple[str, str]]:
    """按最大自然日跨度切分日期区间，避免超过 Fuyao 10 年单次查询上限。"""
    s_dt = datetime.strptime(start_date[:10], "%Y-%m-%d")
    e_dt = datetime.strptime(end_date[:10], "%Y-%m-%d")
    if s_dt > e_dt:
        return []
    windows: List[Tuple[str, str]] = []
    cur = s_dt
    while cur <= e_dt:
        nxt = min(e_dt, cur + timedelta(days=max_span_days))
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)
    return windows


def _normalize_index_thscode(symbol: str) -> str:
    """规范化指数代码（兼容 000300 / 000300.SH / sh000300 及同花顺 .TI 代码）。"""
    raw = str(symbol or "").strip().upper()
    if raw in ("000300", "SH000300", "SH.000300", "000300.SH", "CSI300", "HS300"):
        return "000300.SH"
    if raw.endswith(".TI"):
        return raw
    return normalize_symbol(raw)


class FuyaoProvider(MarketDataProvider):
    """
    同花顺 Fuyao 金融数据 API 第一主力数据源：
    - 统一使用 X-api-key 鉴权，严格检查 HTTP 429 与响应信封 code != 0（code=4001 视为限流）；
    - 对接 A 股代码表、交易日历、单股/批量前复权日 K（volume 单位已是股，缺少 turnover_rate 填 0.0）；
    - 同时封装指数历史日 K、个股分时新闻、估值快照与当日异动原因，供基准/新闻/桥接模块复用；
    - 不提供 60 分钟 K 线（supports_60m=False），由路由器自动交给 AkShare → Baostock。
    """

    name = "fuyao"
    supports_60m = False

    def __init__(
        self,
        api_key: str,
        api_base: str = DEFAULT_FUYAO_API_BASE,
        timeout_sec: float = 15.0,
        min_interval_sec: float = 0.10,
        cache: DailyLocalCache | None = None,
        http_client: Any | None = None,
        rate_limit_max_retries: int = 0,
        rate_limit_base_backoff_sec: float = 1.5,
        rate_limit_max_backoff_sec: float = 30.0,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.api_key = str(api_key or "").strip()
        self.api_base = str(api_base or DEFAULT_FUYAO_API_BASE).strip().rstrip("/")
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self.cache = cache
        self._owns_client = http_client is None
        self._client = http_client
        self.rate_limit_max_retries = max(0, int(rate_limit_max_retries))
        self.rate_limit_base_backoff_sec = max(0.05, float(rate_limit_base_backoff_sec))
        self.rate_limit_max_backoff_sec = max(self.rate_limit_base_backoff_sec, float(rate_limit_max_backoff_sec))
        self._sleep_fn = sleep_fn or time.sleep
        self.rate_limit_retry_count = 0

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.api_base,
                timeout=self.timeout_sec,
                headers={
                    "X-api-key": self.api_key,
                    "Accept": "application/json",
                },
            )
        return self._client

    def _request_data_once(self, path: str, clean_params: Dict[str, Any]) -> Any:
        """
        向 Fuyao 发起单次 GET 请求并解包统一 ApiResponse 信封：
        - HTTP 429 或业务 code=4001 抛出 FuyaoRateLimitError；
        - 瞬时网络/5xx 抛出 _FuyaoTransientError；
        - 其余非 2xx HTTP 状态码或 code != 0 抛出 MarketDataError。
        """
        client = self._get_client()
        self.rate_limiter.acquire()

        try:
            resp = client.get(
                path,
                params=clean_params,
                headers={
                    "X-api-key": self.api_key,
                    "Accept": "application/json",
                },
                timeout=self.timeout_sec,
            )
        except httpx.TransportError as exc:
            raise _FuyaoTransientError(f"Fuyao 网络瞬时异常 ({path}): {exc}") from exc
        except Exception as exc:
            raise MarketDataError(f"Fuyao 请求异常 ({path}): {exc}") from exc

        status_code = int(getattr(resp, "status_code", 0))
        if status_code == 429:
            retry_after = _parse_retry_after_header(resp)
            raise FuyaoRateLimitError(
                f"Fuyao 触发 HTTP 429 限流 ({path})",
                retry_after_sec=retry_after,
            )
        if status_code >= 500:
            body_preview = str(getattr(resp, "text", ""))[:240]
            raise _FuyaoTransientError(f"Fuyao 服务端 HTTP {status_code} 瞬时错误 ({path}): {body_preview}")
        if status_code >= 400:
            body_preview = str(getattr(resp, "text", ""))[:240]
            raise MarketDataError(f"Fuyao HTTP {status_code} 错误 ({path}): {body_preview}")

        try:
            payload = resp.json()
        except Exception as exc:
            raise MarketDataError(f"Fuyao 响应 JSON 解析失败 ({path}): {exc}") from exc

        if not isinstance(payload, dict):
            raise MarketDataError(f"Fuyao 响应格式异常，期望对象 ({path})")

        code = payload.get("code")
        message = str(payload.get("message") or "").strip()
        req_id = str(payload.get("request_id") or "").strip()

        if code == 4001 or str(code) == "4001":
            raise FuyaoRateLimitError(
                f"Fuyao 触发业务限流 code=4001 ({path}): {message} [request_id={req_id}]"
            )
        if code in (3002, 5003) or str(code) in ("3002", "5003"):
            raise _FuyaoDataUnavailableError(
                f"Fuyao 数据暂不可用 code={code} ({path}): {message} [request_id={req_id}]"
            )
        if code != 0:
            raise MarketDataError(
                f"Fuyao 业务错误 code={code} ({path}): {message} [request_id={req_id}]"
            )

        return payload.get("data")

    def _request_data(self, path: str, params: Dict[str, Any] | None = None) -> Any:
        """
        向 Fuyao 发起 GET 请求，支持 HTTP 429 / code=4001 指数退避重试与自适应降速：
        - 重试耗尽后仍触发限流，照常抛出 FuyaoRateLimitError 供多源路由器降级；
        - 瞬时网络抖动 / 5xx 允许最多 min(2, rate_limit_max_retries) 次短退避重试。
        """
        if not self.api_key:
            raise MarketDataError("未配置 FUYAO_API_KEY，无法调用 Fuyao 数据源")

        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        rate_attempt = 0
        transient_attempt = 0
        max_transient_retries = min(2, self.rate_limit_max_retries)

        while True:
            try:
                return self._request_data_once(path, clean_params)
            except FuyaoRateLimitError as exc:
                if rate_attempt >= self.rate_limit_max_retries:
                    raise
                backoff = min(
                    self.rate_limit_max_backoff_sec,
                    self.rate_limit_base_backoff_sec * (2**rate_attempt),
                )
                wait_sec = (
                    max(backoff, float(exc.retry_after_sec))
                    if exc.retry_after_sec is not None
                    else backoff
                )
                rate_attempt += 1
                self.rate_limit_retry_count += 1
                # 触发限流后自适应微调请求间隔，降低全市场同步后续连续碰壁概率
                if self.rate_limiter.min_interval_sec > 0:
                    self.rate_limiter.min_interval_sec = min(
                        1.0, round(self.rate_limiter.min_interval_sec * 1.25, 3)
                    )
                logger.warning(
                    "Fuyao 触发限流，执行第 %d/%d 次退避重试（等待 %.2fs，路径=%s）: %s",
                    rate_attempt,
                    self.rate_limit_max_retries,
                    wait_sec,
                    path,
                    exc,
                )
                self._sleep_fn(wait_sec)
            except _FuyaoTransientError as exc:
                if transient_attempt >= max_transient_retries:
                    raise MarketDataError(str(exc)) from exc
                wait_sec = min(
                    self.rate_limit_max_backoff_sec,
                    self.rate_limit_base_backoff_sec * (2**transient_attempt),
                )
                transient_attempt += 1
                logger.warning(
                    "Fuyao 遇到瞬时网络/服务异常，执行第 %d/%d 次重试（等待 %.2fs，路径=%s）: %s",
                    transient_attempt,
                    max_transient_retries,
                    wait_sec,
                    path,
                    exc,
                )
                self._sleep_fn(wait_sec)

    @staticmethod
    def _bars_items_to_df(
        raw_items: Sequence[Dict[str, Any]],
        symbol: str,
        adjust: str = "qfq",
        include_turnover_rate: bool = True,
        allow_zero_volume_as_one: bool = False,
    ) -> pd.DataFrame:
        """
        将 Fuyao K 线 item[] 转换为标准清洗后 DataFrame。

        注意：
        - Fuyao 历史日 K 的 volume 单位已是“股”，无需乘以 100；
        - 当缺少 turnover_rate 时显式填充 0.0，交由现有 CYQ 成交量回退逻辑处理。
        """
        local_adjust = _FUYAO_ADJUST_TO_LOCAL.get(adjust, "qfq")
        if not raw_items:
            return empty_kline_df(include_turnover_rate=include_turnover_rate)

        rows: List[Dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            dt_val: str | None = None
            date_ms = item.get("date_ms")
            if date_ms is not None:
                try:
                    dt_val = ms_to_shanghai_date_str(date_ms)
                except (TypeError, ValueError, OSError):
                    dt_val = None
            if not dt_val:
                raw_dt = str(item.get("date") or item.get("trade_date") or "").strip()
                if len(raw_dt) == 8 and raw_dt.isdigit():
                    dt_val = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
                elif raw_dt:
                    dt_val = raw_dt
            if not dt_val:
                continue

            vol_raw = item.get("volume")
            if allow_zero_volume_as_one:
                try:
                    vol_num = float(vol_raw) if vol_raw is not None else 0.0
                    vol_val = vol_num if vol_num > 0.0 else 1.0
                except (TypeError, ValueError):
                    vol_val = 1.0
            else:
                vol_val = vol_raw

            row: Dict[str, Any] = {
                "symbol": symbol,
                "dt": dt_val,
                "open": item.get("open_price", item.get("open")),
                "high": item.get("high_price", item.get("high")),
                "low": item.get("low_price", item.get("low")),
                "close": item.get("close_price", item.get("close")),
                "volume": vol_val,
                "amount": item.get("turnover", item.get("amount", 0.0)),
            }
            if include_turnover_rate:
                tr_raw = item.get("turnover_rate")
                if tr_raw is None:
                    tr_raw = item.get("turnover_ratio_pct")
                row["turnover_rate"] = float(tr_raw) if tr_raw is not None else 0.0
            rows.append(row)

        if not rows:
            return empty_kline_df(include_turnover_rate=include_turnover_rate)
        return normalize_kline_df(
            pd.DataFrame(rows),
            symbol=symbol,
            adjust=local_adjust,
            include_turnover_rate=include_turnover_rate,
        )

    def fetch_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """拉取单只 A 股前复权/后复权/不复权日 K（GET /api/a-share/prices/historical）。"""
        if adjust not in _FUYAO_ADJUST_TO_API:
            raise ValueError(f"Fuyao 不支持的复权方式: {adjust}")

        norm_sym = normalize_symbol(symbol)
        api_adjust = _FUYAO_ADJUST_TO_API[adjust]
        local_adjust = _FUYAO_ADJUST_TO_LOCAL[adjust]
        windows = _split_date_window(start_date, end_date, max_span_days=3600)
        if not windows:
            return empty_kline_df(include_turnover_rate=True)

        frames: List[pd.DataFrame] = []
        for win_start, win_end in windows:
            data = self._request_data(
                "/api/a-share/prices/historical",
                params={
                    "thscode": norm_sym,
                    "interval": "1d",
                    "start": date_to_shanghai_ms(win_start, end_of_day=False),
                    "end": date_to_shanghai_ms(win_end, end_of_day=True),
                    "adjust": api_adjust,
                },
            )
            raw_items = (data or {}).get("item") if isinstance(data, dict) else []
            df = self._bars_items_to_df(
                raw_items or [],
                symbol=norm_sym,
                adjust=local_adjust,
                include_turnover_rate=True,
            )
            if not df.empty:
                frames.append(df)

        if not frames:
            return empty_kline_df(include_turnover_rate=True)
        if len(frames) == 1:
            return frames[0]
        merged = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["symbol", "dt"], ascending=True)
            .drop_duplicates(subset=["symbol", "dt"], keep="last")
            .reset_index(drop=True)
        )
        merged.attrs["adjust"] = local_adjust
        return merged

    def fetch_daily_bars_batch_native(
        self,
        symbols: Sequence[str],
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> Dict[str, pd.DataFrame]:
        """
        批量拉取多只 A 股历史日 K（GET /api/a-share/prices/historical-batch）。
        自动按每批最多 10 个 thscodes 切分请求，返回 {symbol: DataFrame}。
        """
        if adjust not in _FUYAO_ADJUST_TO_API:
            raise ValueError(f"Fuyao 不支持的复权方式: {adjust}")

        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
        if not norm_symbols:
            return {}

        api_adjust = _FUYAO_ADJUST_TO_API[adjust]
        local_adjust = _FUYAO_ADJUST_TO_LOCAL[adjust]
        windows = _split_date_window(start_date, end_date, max_span_days=3600)
        if not windows:
            return {sym: empty_kline_df(include_turnover_rate=True) for sym in norm_symbols}

        frames_by_sym: Dict[str, List[pd.DataFrame]] = {sym: [] for sym in norm_symbols}

        for i in range(0, len(norm_symbols), FUYAO_HISTORICAL_BATCH_LIMIT):
            chunk = norm_symbols[i : i + FUYAO_HISTORICAL_BATCH_LIMIT]
            thscodes_str = ",".join(chunk)
            for win_start, win_end in windows:
                data = self._request_data(
                    "/api/a-share/prices/historical-batch",
                    params={
                        "thscodes": thscodes_str,
                        "interval": "1d",
                        "start": date_to_shanghai_ms(win_start, end_of_day=False),
                        "end": date_to_shanghai_ms(win_end, end_of_day=True),
                        "adjust": api_adjust,
                    },
                )
                groups = (data or {}).get("item") if isinstance(data, dict) else []
                for grp in groups or []:
                    if not isinstance(grp, dict):
                        continue
                    raw_code = str(grp.get("thscode") or "").strip()
                    if not raw_code:
                        continue
                    try:
                        sym = normalize_symbol(raw_code)
                    except ValueError:
                        continue
                    raw_items = grp.get("item") or []
                    df = self._bars_items_to_df(
                        raw_items,
                        symbol=sym,
                        adjust=local_adjust,
                        include_turnover_rate=True,
                    )
                    if not df.empty:
                        frames_by_sym.setdefault(sym, []).append(df)

        result: Dict[str, pd.DataFrame] = {}
        for sym in norm_symbols:
            sym_frames = frames_by_sym.get(sym) or []
            if not sym_frames:
                result[sym] = empty_kline_df(include_turnover_rate=True)
            elif len(sym_frames) == 1:
                result[sym] = sym_frames[0]
            else:
                merged = (
                    pd.concat(sym_frames, ignore_index=True)
                    .sort_values(["symbol", "dt"], ascending=True)
                    .drop_duplicates(subset=["symbol", "dt"], keep="last")
                    .reset_index(drop=True)
                )
                merged.attrs["adjust"] = local_adjust
                result[sym] = merged
        return result

    def fetch_60m_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Fuyao 公开 REST 暂不提供 60 分钟 K 线，由路由器自动交由 AkShare → Baostock。"""
        raise MarketDataError("数据源 [fuyao] 不支持 60 分钟 K 线，自动交由 AkShare/Baostock")

    def fetch_stock_list(self) -> pd.DataFrame:
        """分页拉取全市场 A 股代码表（GET /api/meta/tickers/list?asset_type=a-share）。"""
        if self.cache is not None:
            cached = self.cache.get_dataframe("fuyao", "stock_list")
            if cached is not None and not cached.empty:
                return cached

        records: List[Dict[str, str]] = []
        offset = 0
        limit = FUYAO_TICKER_PAGE_LIMIT
        max_pages = 50

        for _ in range(max_pages):
            data = self._request_data(
                "/api/meta/tickers/list",
                params={
                    "asset_type": "a-share",
                    "limit": limit,
                    "offset": offset,
                },
            )
            items = (data or {}).get("item") if isinstance(data, dict) else []
            if not items:
                break

            for row in items:
                if not isinstance(row, dict):
                    continue
                code_raw = str(row.get("thscode") or row.get("ticker") or "").strip()
                name_raw = str(row.get("name") or "").strip()
                if not code_raw:
                    continue
                try:
                    sym = normalize_symbol(code_raw)
                except ValueError:
                    continue
                records.append({"symbol": sym, "name": name_raw})

            if len(items) < limit:
                break
            offset += limit

        out = (
            pd.DataFrame(records, columns=["symbol", "name"])
            .drop_duplicates(subset=["symbol"])
            .reset_index(drop=True)
        )
        if self.cache is not None and not out.empty:
            self.cache.set_dataframe("fuyao", "stock_list", out)
        return out

    def fetch_trade_calendar(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> List[str]:
        """拉取 A 股交易日历（GET /api/a-share/calendar/trading-days，升序 YYYY-MM-DD）。"""
        cache_key = f"trade_calendar_{start_date or 'default'}_{end_date or 'default'}"
        if self.cache is not None:
            cached = self.cache.get_json("fuyao", cache_key)
            if isinstance(cached, list) and cached:
                return [str(x) for x in cached]

        all_days: set[str] = set()

        if start_date is None and end_date is None:
            windows: List[Tuple[str | None, str | None]] = [(None, None)]
        else:
            eff_end = end_date or datetime.now(TZ_SH).strftime("%Y-%m-%d")
            eff_start = start_date or (
                datetime.strptime(eff_end[:10], "%Y-%m-%d") - timedelta(days=365)
            ).strftime("%Y-%m-%d")
            windows = list(_split_date_window(eff_start, eff_end, max_span_days=3600))

        for w_start, w_end in windows:
            params: Dict[str, Any] = {}
            if w_start is not None and w_end is not None:
                params["start_date"] = w_start.replace("-", "")
                params["end_date"] = w_end.replace("-", "")
            data = self._request_data("/api/a-share/calendar/trading-days", params=params)
            items = (data or {}).get("item") if isinstance(data, dict) else []
            for entry in items or []:
                if isinstance(entry, str):
                    raw_d = entry.strip()
                elif isinstance(entry, dict):
                    raw_d = str(entry.get("date") or "").strip()
                    if not raw_d and entry.get("date_ms") is not None:
                        raw_d = ms_to_shanghai_date_str(entry["date_ms"])
                else:
                    continue
                if not raw_d:
                    continue
                if len(raw_d) == 8 and raw_d.isdigit():
                    all_days.add(f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}")
                elif len(raw_d) >= 10:
                    all_days.add(raw_d[:10])

        days = sorted(all_days)
        if start_date:
            days = [d for d in days if d >= start_date[:10]]
        if end_date:
            days = [d for d in days if d <= end_date[:10]]
        if self.cache is not None and days:
            self.cache.set_json("fuyao", cache_key, days)
        return days

    def fetch_index_daily_bars(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """拉取单只指数历史日 K（GET /api/a-share-index/prices/historical，如 000300.SH）。"""
        norm_sym = _normalize_index_thscode(symbol)
        data = self._request_data(
            "/api/a-share-index/prices/historical",
            params={
                "thscode": norm_sym,
                "interval": "1d",
                "start": date_to_shanghai_ms(start_date, end_of_day=False),
                "end": date_to_shanghai_ms(end_date, end_of_day=True),
            },
        )
        raw_items = (data or {}).get("item") if isinstance(data, dict) else []
        return self._bars_items_to_df(
            raw_items or [],
            symbol=norm_sym,
            adjust="none",
            include_turnover_rate=False,
            allow_zero_volume_as_one=True,
        )

    def fetch_index_daily_bars_batch(
        self,
        symbols: Sequence[str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.DataFrame]:
        """批量拉取多只宽基/同花顺指数日 K（GET /api/a-share-index/prices/historical-batch，每批最多 10 个）。"""
        norm_symbols = list(dict.fromkeys(_normalize_index_thscode(s) for s in symbols if str(s or "").strip()))
        if not norm_symbols:
            return {}

        result: Dict[str, pd.DataFrame] = {
            sym: empty_kline_df(include_turnover_rate=False) for sym in norm_symbols
        }
        start_ms = date_to_shanghai_ms(start_date, end_of_day=False)
        end_ms = date_to_shanghai_ms(end_date, end_of_day=True)

        for i in range(0, len(norm_symbols), FUYAO_INDEX_BATCH_LIMIT):
            chunk = norm_symbols[i : i + FUYAO_INDEX_BATCH_LIMIT]
            data = self._request_data(
                "/api/a-share-index/prices/historical-batch",
                params={
                    "thscodes": ",".join(chunk),
                    "interval": "1d",
                    "start": start_ms,
                    "end": end_ms,
                },
            )
            groups = (data or {}).get("item") if isinstance(data, dict) else []
            for grp in groups or []:
                if not isinstance(grp, dict):
                    continue
                raw_code = str(grp.get("thscode") or "").strip()
                if not raw_code:
                    continue
                try:
                    sym = _normalize_index_thscode(raw_code)
                except ValueError:
                    continue
                raw_items = grp.get("item") or []
                result[sym] = self._bars_items_to_df(
                    raw_items,
                    symbol=sym,
                    adjust="none",
                    include_turnover_rate=False,
                    allow_zero_volume_as_one=True,
                )
        return result

    def fetch_prices_snapshot(self, symbols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """批量拉取 A 股实时/最新行情快照（GET /api/a-share/prices/snapshot）。"""
        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols if str(s or "").strip()))
        if not norm_symbols:
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(norm_symbols), FUYAO_SNAPSHOT_BATCH_LIMIT):
            chunk = norm_symbols[i : i + FUYAO_SNAPSHOT_BATCH_LIMIT]
            data = self._request_data(
                "/api/a-share/prices/snapshot",
                params={"thscodes": ",".join(chunk)},
            )
            ts = data.get("timestamp") if isinstance(data, dict) else None
            items = (data or {}).get("item") if isinstance(data, dict) else []
            for entry in items or []:
                if not isinstance(entry, dict):
                    continue
                raw_code = str(entry.get("thscode") or entry.get("ticker") or "").strip()
                if not raw_code:
                    continue
                try:
                    sym = normalize_symbol(raw_code)
                except ValueError:
                    continue
                out[sym] = {
                    "source": "fuyao",
                    "thscode": sym,
                    "last_price": entry.get("last_price"),
                    "price_change": entry.get("price_change"),
                    "price_change_ratio_pct": entry.get("price_change_ratio_pct"),
                    "open_price": entry.get("open_price"),
                    "high_price": entry.get("high_price"),
                    "low_price": entry.get("low_price"),
                    "prev_price": entry.get("prev_price"),
                    "volume": entry.get("volume"),
                    "turnover": entry.get("turnover"),
                    "timestamp": ts,
                }
        return out

    def fetch_stock_news_timeline(
        self,
        symbol: str,
        offset: str = "first",
        size: int = 20,
    ) -> List[Dict[str, Any]]:
        """拉取个股分时新闻（GET /api/news/stock/timeline-list，保留精确毫秒 publish_time_ms）。"""
        norm_sym = normalize_symbol(symbol)
        page_size = max(1, min(100, int(size)))
        data = self._request_data(
            "/api/news/stock/timeline-list",
            params={
                "thscode": norm_sym,
                "offset": offset or "first",
                "size": page_size,
            },
        )
        if not isinstance(data, dict):
            return []
        raw_items = data.get("items")
        if raw_items is None:
            raw_items = data.get("item")
        return [x for x in (raw_items or []) if isinstance(x, dict)]

    def fetch_valuations_snapshot(self, symbols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """批量拉取 A 股估值快照（PE TTM/MRQ、PB MRQ、PS TTM、PCF TTM）。"""
        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
        if not norm_symbols:
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(norm_symbols), FUYAO_VALUATION_BATCH_LIMIT):
            chunk = norm_symbols[i : i + FUYAO_VALUATION_BATCH_LIMIT]
            data = self._request_data(
                "/api/a-share/valuations/snapshot",
                params={"thscodes": ",".join(chunk)},
            )
            ts = data.get("timestamp") if isinstance(data, dict) else None
            items = (data or {}).get("item") if isinstance(data, dict) else []
            for entry in items or []:
                if not isinstance(entry, dict):
                    continue
                raw_code = str(entry.get("thscode") or "").strip()
                if not raw_code:
                    continue
                try:
                    sym = normalize_symbol(raw_code)
                except ValueError:
                    continue
                out[sym] = {
                    "source": "fuyao",
                    "thscode": sym,
                    "name": entry.get("name"),
                    "pe_ttm": entry.get("pe_ttm"),
                    "pe_mrq": entry.get("pe_mrq"),
                    "pb_mrq": entry.get("pb_mrq"),
                    "ps_ttm": entry.get("ps_ttm"),
                    "pcf_ttm": entry.get("pcf_ttm"),
                    "timestamp": ts,
                }
        return out

    def fetch_anomaly_analysis_stock(self, symbols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        """按股票代码批量拉取当日个股异动原因（GET /api/a-share/special-data/anomaly-analysis-stock）。"""
        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols))
        if not norm_symbols:
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        for i in range(0, len(norm_symbols), FUYAO_ANOMALY_BATCH_LIMIT):
            chunk = norm_symbols[i : i + FUYAO_ANOMALY_BATCH_LIMIT]
            data = self._request_data(
                "/api/a-share/special-data/anomaly-analysis-stock",
                params={"thscodes": ",".join(chunk)},
            )
            ts = data.get("timestamp") if isinstance(data, dict) else None
            items = (data or {}).get("item") if isinstance(data, dict) else []
            for entry in items or []:
                if not isinstance(entry, dict):
                    continue
                raw_code = str(entry.get("thscode") or "").strip()
                if not raw_code:
                    continue
                try:
                    sym = normalize_symbol(raw_code)
                except ValueError:
                    continue
                keywords = entry.get("keyword_list")
                out[sym] = {
                    "source": "fuyao",
                    "thscode": sym,
                    "stock_name": entry.get("stock_name"),
                    "tag_name": entry.get("tag_name"),
                    "analysis_content": entry.get("analysis_content"),
                    "keyword_list": list(keywords) if isinstance(keywords, list) else [],
                    "timestamp": ts,
                }
        return out

    def fetch_financial_indicators(
        self,
        symbol: str,
        report: str,
        *,
        offline: bool = False,
    ) -> Dict[str, Any] | None:
        """
        拉取单只 A 股指定报告期财报核心指标（GET /api/a-share/financials/indicators）：
        - 优先命中本地按报告期隔离缓存（data_store/cache/fuyao_financials/<report>/<symbol>.json）；
        - offline=True 时仅读本地缓存不发起远程请求；
        - 若接口返回业务暂不可用（code=3002/5003）或能力数组为空，返回 None 供上游安全回退上一报告期。
        """
        norm_sym = normalize_symbol(symbol)
        clean_report = str(report or "").strip()
        if not clean_report:
            raise ValueError("查询财报指标必须提供有效报告期（如 2026-3）")

        if self.cache is not None:
            cached = self.cache.get_json("fuyao_financials", norm_sym, cache_date=clean_report)
            if isinstance(cached, dict) and cached.get("report"):
                return cached

        if offline:
            return None

        try:
            data = self._request_data(
                "/api/a-share/financials/indicators",
                params={"thscode": norm_sym, "report": clean_report},
            )
        except _FuyaoDataUnavailableError:
            return None

        parsed = summarize_financial_indicators(data if isinstance(data, dict) else None, requested_report=clean_report)
        if parsed is not None:
            parsed["thscode"] = norm_sym
            if self.cache is not None:
                try:
                    self.cache.set_json("fuyao_financials", norm_sym, parsed, cache_date=clean_report)
                except Exception as exc:
                    logger.debug("写入财报本地缓存失败 (%s %s): %s", norm_sym, clean_report, exc)
        return parsed

    def fetch_financial_indicators_batch(
        self,
        symbols: Sequence[str],
        *,
        as_of_date: str | None = None,
        report: str | None = None,
        offline: bool = False,
    ) -> Tuple[Dict[str, Dict[str, Any]], str]:
        """
        批量拉取一组股票截至 as_of_date 已法定披露完毕的最新财报核心指标（零未来函数）：
        - 若显式指定 report 则仅查询该报告期，否则按 resolve_safe_financial_reports(as_of_date) 顺次回退；
        - 单股遇该期暂未披露（None）安全回退上一报告期；遇认证/404/网络故障及时止损并降级不中断主流程；
        - 返回 (按标准化代码索引的财报字典, 状态码 ok/partial/empty/unavailable/skipped_offline)。
        """
        norm_symbols = list(dict.fromkeys(normalize_symbol(s) for s in symbols if str(s or "").strip()))
        if not norm_symbols:
            return {}, "empty"

        reports = [str(report).strip()] if (report and str(report).strip()) else resolve_safe_financial_reports(as_of_date)
        out: Dict[str, Dict[str, Any]] = {}
        hard_errors = 0
        consecutive_hard_errors = 0

        for sym in norm_symbols:
            got: Dict[str, Any] | None = None
            sym_hard_failed = False
            for rep in reports:
                try:
                    got = self.fetch_financial_indicators(sym, rep, offline=offline)
                    if got is not None:
                        break
                except MarketDataError as exc:
                    sym_hard_failed = True
                    hard_errors += 1
                    consecutive_hard_errors += 1
                    logger.warning("获取 %s 财报指标 (%s) 失败，降级跳过: %s", sym, rep, exc)
                    break
            if got is not None:
                out[sym] = got
                consecutive_hard_errors = 0
            elif sym_hard_failed and consecutive_hard_errors >= 2 and not out:
                # 连续遇到接口硬错误（如 404/无效Key/断网）时快速止损，避免拖慢批量导出
                break

        if out:
            return out, ("ok" if hard_errors == 0 else "partial")
        if offline:
            return out, "skipped_offline"
        if hard_errors > 0:
            return out, "unavailable"
        return out, "empty"

    def fetch_hot_stock_list(
        self,
        period: str = "day",
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        拉取同花顺 A 股热股榜 Top 30（GET /api/a-share/special-data/hot-stock-list）。
        period 支持 'day'（24 小时榜）与 'hour'（小时榜），默认按日缓存。
        """
        clean_period = "hour" if str(period or "day").strip().lower() == "hour" else "day"
        cache_key = f"hot_stock_list_{clean_period}"
        if self.cache is not None and not force_refresh:
            cached = self.cache.get_json("fuyao", cache_key, cache_date=cache_date)
            if isinstance(cached, list) and cached:
                return cached

        data = self._request_data(
            "/api/a-share/special-data/hot-stock-list",
            params={"period": clean_period},
        )
        raw_items = (data or {}).get("item") if isinstance(data, dict) else []
        out: List[Dict[str, Any]] = []
        for entry in raw_items or []:
            if not isinstance(entry, dict):
                continue
            raw_code = str(entry.get("thscode") or entry.get("ticker") or "").strip()
            if not raw_code:
                continue
            try:
                sym = normalize_symbol(raw_code)
            except ValueError:
                continue
            try:
                rank_val = int(entry.get("rank"))
            except (TypeError, ValueError):
                continue
            try:
                heat_val = float(entry.get("heat")) if entry.get("heat") is not None else None
            except (TypeError, ValueError):
                heat_val = None
            try:
                rk_chg = int(entry.get("rank_change") or 0)
            except (TypeError, ValueError):
                rk_chg = 0
            out.append(
                {
                    "symbol": sym,
                    "name": str(entry.get("name") or "").strip(),
                    "rank": rank_val,
                    "heat": heat_val,
                    "rank_change": rk_chg,
                    "rank_trend": str(entry.get("rank_trend") or "").strip(),
                }
            )
        out.sort(key=lambda x: x["rank"])
        if self.cache is not None and out:
            self.cache.set_json("fuyao", cache_key, out, cache_date=cache_date)
        return out

    def fetch_hot_stock_list_history(
        self,
        date: str,
        force_refresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        拉取指定自然日的同花顺历史热股榜 Top 30（GET /api/a-share/special-data/hot-stock-list-history）。
        严格按 date 落盘缓存，供防未来函数历史回测安全复用。
        """
        clean_dt = str(date or "").strip()[:10]
        if not clean_dt:
            return []
        cache_key = "hot_stock_list_history"
        if self.cache is not None and not force_refresh:
            cached = self.cache.get_json("fuyao", cache_key, cache_date=clean_dt)
            if isinstance(cached, list) and cached:
                return cached

        data = self._request_data(
            "/api/a-share/special-data/hot-stock-list-history",
            params={"date": clean_dt},
        )
        raw_items = (data or {}).get("item") if isinstance(data, dict) else []
        out: List[Dict[str, Any]] = []
        for entry in raw_items or []:
            if not isinstance(entry, dict):
                continue
            raw_code = str(entry.get("thscode") or entry.get("ticker") or "").strip()
            if not raw_code:
                continue
            try:
                sym = normalize_symbol(raw_code)
            except ValueError:
                continue
            try:
                rank_val = int(entry.get("rank"))
            except (TypeError, ValueError):
                continue
            out.append(
                {
                    "symbol": sym,
                    "name": str(entry.get("name") or "").strip(),
                    "rank": rank_val,
                    "date": clean_dt,
                }
            )
        out.sort(key=lambda x: x["rank"])
        if self.cache is not None and out:
            self.cache.set_json("fuyao", cache_key, out, cache_date=clean_dt)
        return out

    def fetch_hot_stock_rank_trend(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
    ) -> List[Dict[str, Any]]:
        """查询单只股票在指定区间内的同花顺热股排名走势（GET /api/a-share/special-data/hot-stock-rank-trend）。"""
        norm_sym = normalize_symbol(symbol)
        data = self._request_data(
            "/api/a-share/special-data/hot-stock-rank-trend",
            params={
                "thscode": norm_sym,
                "start_date": str(start_date).strip()[:10],
                "end_date": str(end_date).strip()[:10],
            },
        )
        raw_items = (data or {}).get("item") or (data or {}).get("items") if isinstance(data, dict) else []
        out: List[Dict[str, Any]] = []
        for entry in raw_items or []:
            if not isinstance(entry, dict):
                continue
            raw_d = str(entry.get("date") or "").strip()
            if len(raw_d) == 8 and raw_d.isdigit():
                d_str = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
            else:
                d_str = raw_d[:10]
            try:
                rk = int(entry.get("rank"))
            except (TypeError, ValueError):
                continue
            out.append({"symbol": norm_sym, "date": d_str, "rank": rk})
        out.sort(key=lambda x: x["date"])
        return out

    def fetch_skyrocket_list(
        self,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """拉取同花顺 A 股飙升热榜 Top 30（GET /api/a-share/special-data/skyrocket-list），默认按日缓存。"""
        cache_key = "skyrocket_list"
        if self.cache is not None and not force_refresh:
            cached = self.cache.get_json("fuyao", cache_key, cache_date=cache_date)
            if isinstance(cached, list) and cached:
                return cached

        data = self._request_data("/api/a-share/special-data/skyrocket-list", params={})
        raw_items = (data or {}).get("item") if isinstance(data, dict) else []
        out: List[Dict[str, Any]] = []
        for entry in raw_items or []:
            if not isinstance(entry, dict):
                continue
            raw_code = str(entry.get("thscode") or entry.get("ticker") or "").strip()
            if not raw_code:
                continue
            try:
                sym = normalize_symbol(raw_code)
            except ValueError:
                continue
            try:
                rank_val = int(entry.get("rank"))
            except (TypeError, ValueError):
                continue
            try:
                heat_val = float(entry.get("heat")) if entry.get("heat") is not None else None
            except (TypeError, ValueError):
                heat_val = None
            try:
                rk_chg = int(entry.get("rank_change") or 0)
            except (TypeError, ValueError):
                rk_chg = 0
            out.append(
                {
                    "symbol": sym,
                    "name": str(entry.get("name") or "").strip(),
                    "rank": rank_val,
                    "heat": heat_val,
                    "rank_change": rk_chg,
                    "rank_trend": str(entry.get("rank_trend") or "").strip(),
                }
            )
        out.sort(key=lambda x: x["rank"])
        if self.cache is not None and out:
            self.cache.set_json("fuyao", cache_key, out, cache_date=cache_date)
        return out

    def fetch_hot_stock_signals_as_of(
        self,
        as_of_date: str | None = None,
        prev_trade_date: str | None = None,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """
        获取截至 as_of_date 的同花顺热股榜与飙升榜人气信号映射（严格防未来函数）：
        - 优先命中对应 as_of_date 的本地按日缓存（offline 模式下仅读本地缓存，绝不发外网请求）；
        - 当日在线模式：融合 24h 热股榜 Top 30 + 飙升榜 Top 30 + 前一交易日历史热榜跃升对比；
        - 历史在线回测模式：严禁调用实时榜单，仅通过 hot-stock-list-history(as_of_date)
          与 prev_trade_date 历史榜单对比计算「新进 Top 30 / 排名跃升 >= 10」作为历史等效飙升信号。
        """
        today_dt = datetime.now(TZ_SH).strftime("%Y-%m-%d")
        target_dt = (as_of_date or today_dt).strip()[:10]
        is_historical = target_dt < today_dt
        cache_key = "hot_stock_signals"

        if self.cache is not None and not force_refresh:
            cached = self.cache.get_json(
                "fuyao",
                cache_key,
                cache_date=target_dt,
                allow_intraday_stale=offline,
            )
            if isinstance(cached, dict) and isinstance(cached.get("signals"), dict):
                return (
                    {str(k): dict(v) for k, v in cached["signals"].items()},
                    {
                        "status": "cache_hit",
                        "hot_list_fallback": False,
                        "as_of_date": target_dt,
                        "is_historical": is_historical,
                        "hot_count": int(cached.get("hot_count", 0)),
                        "skyrocket_count": int(cached.get("skyrocket_count", 0)),
                        "hot_top10": list(cached.get("hot_top10") or []),
                        "skyrocket_top10": list(cached.get("skyrocket_top10") or []),
                    },
                )

        if offline:
            return {}, {
                "status": "fallback_offline_no_cache",
                "hot_list_fallback": True,
                "as_of_date": target_dt,
                "is_historical": is_historical,
                "hot_count": 0,
                "skyrocket_count": 0,
                "hot_top10": [],
                "skyrocket_top10": [],
            }

        if not self.api_key:
            return {}, {
                "status": "fallback_no_api_key",
                "hot_list_fallback": True,
                "as_of_date": target_dt,
                "is_historical": is_historical,
                "hot_count": 0,
                "skyrocket_count": 0,
                "hot_top10": [],
                "skyrocket_top10": [],
            }

        try:
            hot_items: List[Dict[str, Any]] = []
            sky_items: List[Dict[str, Any]] = []
            prev_rank_map: Dict[str, int] = {}

            if is_historical:
                hot_items = self.fetch_hot_stock_list_history(target_dt, force_refresh=force_refresh)
            else:
                hot_items = self.fetch_hot_stock_list(
                    period="day", cache_date=target_dt, force_refresh=force_refresh
                )
                try:
                    sky_items = self.fetch_skyrocket_list(
                        cache_date=target_dt, force_refresh=force_refresh
                    )
                except Exception as exc:
                    logger.warning("拉取同花顺飙升榜失败，将仅使用热股榜: %s", exc)

            # 对比前一交易日（或前一自然日）历史热榜，识别新上榜与排名大幅跃升
            eff_prev = (prev_trade_date or "").strip()[:10]
            if not eff_prev:
                prev_dt_obj = datetime.strptime(target_dt, "%Y-%m-%d") - timedelta(days=1)
                if prev_dt_obj.weekday() == 6:
                    prev_dt_obj -= timedelta(days=2)
                elif prev_dt_obj.weekday() == 5:
                    prev_dt_obj -= timedelta(days=1)
                eff_prev = prev_dt_obj.strftime("%Y-%m-%d")
            if eff_prev and eff_prev < target_dt:
                try:
                    prev_items = self.fetch_hot_stock_list_history(eff_prev)
                    prev_rank_map = {str(x["symbol"]): int(x["rank"]) for x in prev_items}
                except Exception as exc:
                    logger.debug("拉取前一日(%s)历史热榜失败（已忽略）: %s", eff_prev, exc)

            signals: Dict[str, Dict[str, Any]] = {}
            for item in hot_items:
                sym = str(item["symbol"])
                rk = int(item["rank"])
                prev_rk = prev_rank_map.get(sym)
                if prev_rank_map:
                    if prev_rk is not None:
                        rk_chg = prev_rk - rk  # 正数表示排名上升位数
                        is_new = False
                    else:
                        rk_chg = max(1, 31 - rk)  # 新进 Top 30 估算跃升幅度
                        is_new = True
                else:
                    rk_chg = int(item.get("rank_change") or 0)
                    is_new = False

                is_surge = bool(is_new or rk_chg >= 10)
                signals[sym] = {
                    "symbol": sym,
                    "name": item.get("name", ""),
                    "hot_rank": rk,
                    "skyrocket_rank": None,
                    "rank_change": rk_chg,
                    "is_new_hot": is_new,
                    "is_skyrocket": is_surge,
                    "heat": item.get("heat"),
                    "source": "fuyao_history" if is_historical else "fuyao_live",
                }

            for item in sky_items:
                sym = str(item["symbol"])
                srk = int(item["rank"])
                entry = signals.get(sym)
                if entry is None:
                    signals[sym] = {
                        "symbol": sym,
                        "name": item.get("name", ""),
                        "hot_rank": None,
                        "skyrocket_rank": srk,
                        "rank_change": int(item.get("rank_change") or 0),
                        "is_new_hot": False,
                        "is_skyrocket": True,
                        "heat": item.get("heat"),
                        "source": "fuyao_live_skyrocket",
                    }
                else:
                    entry["skyrocket_rank"] = srk
                    entry["is_skyrocket"] = True
                    if item.get("rank_change") and int(item["rank_change"]) > int(entry.get("rank_change") or 0):
                        entry["rank_change"] = int(item["rank_change"])

            hot_top10 = [
                {"symbol": x["symbol"], "name": x["name"], "rank": x["rank"], "heat": x.get("heat")}
                for x in hot_items[:10]
            ]
            sky_top10 = [
                {"symbol": x["symbol"], "name": x["name"], "rank": x["rank"], "heat": x.get("heat")}
                for x in sky_items[:10]
            ]
            payload = {
                "as_of_date": target_dt,
                "is_historical": is_historical,
                "hot_count": len(hot_items),
                "skyrocket_count": len(sky_items),
                "hot_top10": hot_top10,
                "skyrocket_top10": sky_top10,
                "signals": signals,
            }
            if self.cache is not None and signals:
                self.cache.set_json("fuyao", cache_key, payload, cache_date=target_dt)

            return signals, {
                "status": "ok" if signals else "fallback_empty",
                "hot_list_fallback": not bool(signals),
                "as_of_date": target_dt,
                "is_historical": is_historical,
                "hot_count": len(hot_items),
                "skyrocket_count": len(sky_items),
                "hot_top10": hot_top10,
                "skyrocket_top10": sky_top10,
            }
        except Exception as exc:
            logger.warning("拉取同花顺热股/飙升信号失败（as_of_date=%s），安全降级跳过: %s", target_dt, exc)
            return {}, {
                "status": "fallback_error",
                "hot_list_fallback": True,
                "as_of_date": target_dt,
                "is_historical": is_historical,
                "hot_count": 0,
                "skyrocket_count": 0,
                "hot_top10": [],
                "skyrocket_top10": [],
                "error": str(exc),
            }

    def fetch_limit_up_statistics(self, trade_date: str | None = None) -> Dict[str, Any]:
        """拉取全市场涨跌停情绪统计（GET /api/a-share/special-data/limit-up-statistics）。"""
        params: Dict[str, Any] = {}
        if trade_date:
            params["date"] = str(trade_date).strip()[:10]
        data = self._request_data("/api/a-share/special-data/limit-up-statistics", params=params or None)
        return data if isinstance(data, dict) else {}

    def fetch_limit_up_pool(self, trade_date: str | None = None, page_limit: int = 200) -> List[Dict[str, Any]]:
        """分页拉取全市场涨停池明细（GET /api/a-share/special-data/limit-up-pool）。"""
        limit = max(1, min(200, int(page_limit)))
        all_items: List[Dict[str, Any]] = []
        page = 1
        while page <= 50:
            params: Dict[str, Any] = {"page": page, "limit": limit}
            if trade_date:
                params["date"] = str(trade_date).strip()[:10]
            data = self._request_data("/api/a-share/special-data/limit-up-pool", params=params)
            items = (data or {}).get("item") if isinstance(data, dict) else []
            if not isinstance(items, list) or not items:
                break
            all_items.extend(x for x in items if isinstance(x, dict))
            if len(items) < limit:
                break
            page += 1
        return all_items

    def close(self) -> None:
        """关闭内部持有的 HTTP 连接池（外部注入的客户端由调用方自行管理）。"""
        if self._owns_client and self._client is not None:
            try:
                self._client.close()
            finally:
                self._client = None
