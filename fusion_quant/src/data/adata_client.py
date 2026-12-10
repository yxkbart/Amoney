"""adata A 股特色数据封装模块（双口径概念、资金流、近 1 月解禁、两融、龙虎榜与通达信扫雷）。"""

from __future__ import annotations

import inspect
import logging
import math
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Sequence, Tuple

import httpx
import pandas as pd

from .normalizer import normalize_symbol, to_plain_code
from .rate_limit import DailyLocalCache, RateLimiter, today_shanghai_str

logger = logging.getLogger(__name__)

# 过滤非真实题材/泛宽基标签，确保 Top 15 聚焦资金主线概念
_NON_THEME_CONCEPT_KEYWORDS = (
    "昨日",
    "融资融券",
    "转融券",
    "深股通",
    "沪股通",
    "标普",
    "MSCI",
    "富时",
    "同花顺",
    "三季报",
    "半年报",
    "中报",
    "年报",
    "一季报",
    "业绩",
    "预增",
    "送转",
    "破净",
    "高股息",
    "新股",
    "次新",
    "ST",
    "地方国企",
    "央企国企",
    "国企改革",
    "证金",
    "汇金",
    "百元股",
    "低价股",
    "微盘股",
    "高价股",
    "含可转债",
    "专精特新",
    "股权转让",
    "举牌",
    "回购",
    "摘帽",
    "重组",
)


def _is_thematic_concept(name: str) -> bool:
    """判断概念名称是否属于有效题材主线（剔除宽基/财报/制度类泛标签）。"""
    clean = str(name or "").strip()
    if not clean:
        return False
    upper = clean.upper()
    return not any(kw.upper() in upper for kw in _NON_THEME_CONCEPT_KEYWORDS)


def _normalize_concept_name(name: str) -> str:
    """标准化概念名称（去空白与泛后缀，供同花顺↔东财同名概念备选匹配）。"""
    clean = re.sub(r"\s+", "", str(name or "").strip()).upper()
    for suffix in ("概念股", "概念", "板块", "持股", "主题"):
        if len(clean) > len(suffix) and clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    return clean


def _clean_concept_code(raw_val: Any) -> str:
    """清洗概念/指数代码字段，统一过滤 None/NaN/空串。"""
    if raw_val is None or pd.isna(raw_val):
        return ""
    txt = str(raw_val).strip()
    return "" if txt.lower() in ("none", "nan", "null") else txt


def _extract_normalized_symbols(const_df: pd.DataFrame | None) -> List[str]:
    """从成分股 DataFrame 中提取保序去重后的标准代码列表（如 600584.SH）。"""
    if const_df is None or const_df.empty:
        return []
    sym_col = "stock_code" if "stock_code" in const_df.columns else const_df.columns[0]
    out: List[str] = []
    seen: set[str] = set()
    for raw_code in const_df[sym_col].astype(str).tolist():
        try:
            norm_sym = normalize_symbol(raw_code)
        except ValueError:
            continue
        if norm_sym not in seen:
            seen.add(norm_sym)
            out.append(norm_sym)
    return out


_THS_FUND_FLOW_PERIODS: Tuple[Tuple[int, str, str], ...] = (
    (1, "即时", "ths_fund_flow_instant"),
    (3, "3日排行", "ths_fund_flow_3d"),
    (5, "5日排行", "ths_fund_flow_5d"),
    (10, "10日排行", "ths_fund_flow_10d"),
    (9999, "20日排行", "ths_fund_flow_20d"),
)


def _resolve_ths_fund_flow_spec(lookback_days: int) -> Tuple[str, str]:
    """将回看天数映射为 AkShare 同花顺个股资金流榜单名及本地缓存键。"""
    days = max(1, int(lookback_days))
    for threshold, symbol_name, cache_key in _THS_FUND_FLOW_PERIODS:
        if days <= threshold:
            return symbol_name, cache_key
    return "20日排行", "ths_fund_flow_20d"


def _parse_cn_amount_yuan(raw_val: Any) -> float | None:
    """将同花顺带中文单位的金额字符串（如 '2.35亿' / '-4512.0万' / '8600元'）解析为元。"""
    if raw_val is None or pd.isna(raw_val):
        return None
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
        return val if math.isfinite(val) else None
    text = str(raw_val).strip().replace(",", "").replace(" ", "")
    if not text or text.lower() in ("-", "--", "nan", "none", "null"):
        return None
    mult = 1.0
    if text.endswith("亿元"):
        mult = 1e8
        text = text[:-2]
    elif text.endswith("亿"):
        mult = 1e8
        text = text[:-1]
    elif text.endswith("万元"):
        mult = 1e4
        text = text[:-2]
    elif text.endswith("万"):
        mult = 1e4
        text = text[:-1]
    elif text.endswith("元"):
        text = text[:-1]
    try:
        num = float(text) * mult
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _normalize_ths_stock_symbol(raw_code: Any) -> str | None:
    """兼容 pd.read_html 把 000001 解析成整数 1 的情形，统一标准化为六位标准代码。"""
    if raw_code is None or pd.isna(raw_code):
        return None
    text = str(raw_code).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return None
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    if text.isdigit() and 1 <= len(text) <= 6:
        text = text.zfill(6)
    try:
        return normalize_symbol(text)
    except ValueError:
        return None


def _call_constituent_fn(fn: Any, concept_code: str) -> pd.DataFrame:
    """兼容 adata 不同版本形参名（index_code / concept_code）及 3xxxxx/88xxxx 双码制调用概念成分股接口。"""
    code = str(concept_code or "").strip()
    try:
        params = inspect.signature(fn).parameters
        # 同花顺 3xxxxx 网站概念码必须传 concept_code，传给 index_code 会返回空表
        if "concept_code" in params and (code.startswith("3") or "index_code" not in params):
            return fn(concept_code=code)
        if "index_code" in params:
            return fn(index_code=code)
        if "concept_code" in params:
            return fn(concept_code=code)
    except Exception:
        pass
    return fn(code)


class ADataClient:
    """
    封装 1nchaos/adata 特色数据接口，统一内置：
    1. 请求限速（防反爬频控）；
    2. 按日本地缓存（二次调用零外部请求）；
    3. 异常隔离与同花顺资金流自动兜底（单接口抖动不拖垮主流程）。
    """

    def __init__(
        self,
        cache: DailyLocalCache,
        min_interval_sec: float = 0.25,
        adata_module: Any | None = None,
        ak_module: Any | None = None,
    ) -> None:
        self.cache = cache
        self.rate_limiter = RateLimiter(min_interval_sec=min_interval_sec)
        self._adata_override = adata_module
        self._ak_override = ak_module

    def _get_adata(self) -> Any:
        if self._adata_override is not None:
            return self._adata_override
        import adata

        return adata

    def _get_ak(self) -> Any:
        if self._ak_override is not None:
            return self._ak_override
        import akshare as ak

        return ak

    def _can_use_ths_flow_fallback(self) -> bool:
        """测试仅注入 adata_module 而未注入 ak_module 时不触发外网 AkShare，保障单测隔离。"""
        return (self._ak_override is not None) or (self._adata_override is None)

    def _fetch_cached_df(
        self,
        key: str,
        fn: Any,
        *args: Any,
        cache_date: str | None = None,
        force_refresh: bool = False,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """统一执行按日本地缓存 + 限速抓取 + 异常兜底返回空 DataFrame。"""
        if not force_refresh:
            cached = self.cache.get_dataframe("adata", key, cache_date=cache_date)
            if cached is not None:
                return cached

        self.rate_limiter.acquire()
        try:
            df = fn(*args, **kwargs)
        except Exception as exc:
            logger.warning("adata 接口调用失败 (key=%s): %s", key, exc)
            return pd.DataFrame()

        if df is None or not isinstance(df, pd.DataFrame):
            return pd.DataFrame()
        if not df.empty:
            self.cache.set_dataframe("adata", key, df, cache_date=cache_date)
        return df

    def _load_latest_healthy_ths_concepts(
        self,
        *,
        before_date: str,
        min_valid_ratio: float = 0.5,
    ) -> pd.DataFrame:
        """从本地严格早于 before_date 的历史缓存中读取最近一份有效的同花顺全概念代码表。"""
        ns_dir = self.cache.cache_root / "adata"
        if not ns_dir.exists():
            return pd.DataFrame()
        date_dirs = sorted(
            [d.name for d in ns_dir.iterdir() if d.is_dir() and len(d.name) == 10 and d.name < before_date],
            reverse=True,
        )
        fallback_partial: pd.DataFrame | None = None
        for dt_name in date_dirs:
            hdf = self.cache.get_dataframe("adata", "all_concept_code_ths", cache_date=dt_name)
            if hdf is None or hdf.empty or "index_code" not in hdf.columns:
                continue
            valid_cnt = sum(1 for v in hdf["index_code"].tolist() if _clean_concept_code(v))
            if valid_cnt <= 0:
                continue
            if valid_cnt >= max(1, int(len(hdf) * min_valid_ratio)):
                return hdf
            if fallback_partial is None:
                fallback_partial = hdf
        return fallback_partial if fallback_partial is not None else pd.DataFrame()

    def _enrich_ths_concept_index_codes(
        self,
        df: pd.DataFrame,
        *,
        target_dt: str,
    ) -> Tuple[pd.DataFrame, bool]:
        """
        当同花顺问财概念指数接口限流或返回残缺（index_code 部分/全部为 None）时，
        零前视扫描严格早于 target_dt 的本地历史概念表缓存，自动回填 88xxxx 指数代码并补齐仅见于指数榜的核心概念。
        """
        if df is None or df.empty:
            return df, False

        work = df.copy()
        name_col = "name" if "name" in work.columns else (work.columns[1] if len(work.columns) > 1 else work.columns[0])
        has_index_col = "index_code" in work.columns
        has_concept_col = "concept_code" in work.columns

        if has_index_col:
            raw_valid_cnt = sum(1 for v in work["index_code"].tolist() if _clean_concept_code(v))
        else:
            raw_valid_cnt = 0
            work["index_code"] = None

        # 全部行均已有有效 index_code 时直接放行
        if raw_valid_cnt >= len(work):
            return df, False

        ns_dir = self.cache.cache_root / "adata"
        if not ns_dir.exists():
            return df, False

        prior_dates = sorted(
            [d.name for d in ns_dir.iterdir() if d.is_dir() and len(d.name) == 10 and d.name < target_dt],
            reverse=True,
        )
        if not prior_dates:
            return df, False

        by_concept_code: Dict[str, str] = {}
        by_name: Dict[str, str] = {}
        by_norm_name: Dict[str, str] = {}
        healthy_snapshot: pd.DataFrame | None = None

        for dt_name in prior_dates:
            hdf = self.cache.get_dataframe("adata", "all_concept_code_ths", cache_date=dt_name)
            if hdf is None or hdf.empty or "index_code" not in hdf.columns:
                continue
            h_name_col = "name" if "name" in hdf.columns else (hdf.columns[1] if len(hdf.columns) > 1 else hdf.columns[0])
            h_has_cc = "concept_code" in hdf.columns
            valid_in_file = 0
            for row in hdf.itertuples(index=False):
                ic = _clean_concept_code(getattr(row, "index_code", None))
                if not ic:
                    continue
                valid_in_file += 1
                nm = _clean_concept_code(getattr(row, h_name_col, None))
                cc = _clean_concept_code(getattr(row, "concept_code", None)) if h_has_cc else ""
                if cc:
                    by_concept_code.setdefault(cc, ic)
                if nm:
                    by_name.setdefault(nm, ic)
                    norm_nm = _normalize_concept_name(nm)
                    if norm_nm:
                        by_norm_name.setdefault(norm_nm, ic)
            if healthy_snapshot is None and valid_in_file >= max(1, int(len(hdf) * 0.7)):
                healthy_snapshot = hdf

        if not by_concept_code and not by_name and not by_norm_name:
            return df, False

        filled_cnt = 0
        new_index_codes: List[str | None] = []
        seen_codes: set[str] = set()
        seen_norm_names: set[str] = set()

        for row in work.itertuples(index=False):
            ic = _clean_concept_code(getattr(row, "index_code", None))
            nm = _clean_concept_code(getattr(row, name_col, None))
            cc = _clean_concept_code(getattr(row, "concept_code", None)) if has_concept_col else ""
            if not ic:
                matched = (
                    (by_concept_code.get(cc) if cc else None)
                    or (by_name.get(nm) if nm else None)
                    or (by_norm_name.get(_normalize_concept_name(nm)) if nm else None)
                )
                if matched:
                    ic = matched
                    filled_cnt += 1
            if ic:
                seen_codes.add(ic)
            if nm:
                norm_nm = _normalize_concept_name(nm)
                if norm_nm:
                    seen_norm_names.add(norm_nm)
            new_index_codes.append(ic if ic else None)

        work["index_code"] = new_index_codes
        if has_concept_col:
            work["concept_code"] = [
                (_clean_concept_code(v) or None) for v in work["concept_code"].tolist()
            ]
        work[name_col] = [(_clean_concept_code(v) or None) for v in work[name_col].tolist()]

        # 当问财概念指数接口明显残缺（有效比例 < 50%）时，补并最近健康快照中仅见于指数榜的核心概念（如光纤概念/智谱AI等）
        appended_rows: List[Dict[str, Any]] = []
        if healthy_snapshot is not None and raw_valid_cnt < int(len(work) * 0.5):
            h_name_col = (
                "name"
                if "name" in healthy_snapshot.columns
                else (healthy_snapshot.columns[1] if len(healthy_snapshot.columns) > 1 else healthy_snapshot.columns[0])
            )
            h_has_cc = "concept_code" in healthy_snapshot.columns
            h_has_src = "source" in healthy_snapshot.columns
            for row in healthy_snapshot.itertuples(index=False):
                ic = _clean_concept_code(getattr(row, "index_code", None))
                nm = _clean_concept_code(getattr(row, h_name_col, None))
                if not ic or not nm:
                    continue
                norm_nm = _normalize_concept_name(nm)
                if ic in seen_codes or (norm_nm and norm_nm in seen_norm_names):
                    continue
                seen_codes.add(ic)
                if norm_nm:
                    seen_norm_names.add(norm_nm)
                extra_row: Dict[str, Any] = {col: None for col in work.columns}
                extra_row["index_code"] = ic
                extra_row[name_col] = nm
                if has_concept_col and h_has_cc:
                    cc = _clean_concept_code(getattr(row, "concept_code", None))
                    extra_row["concept_code"] = cc or None
                if "source" in work.columns:
                    extra_row["source"] = (
                        _clean_concept_code(getattr(row, "source", None)) if h_has_src else "同花顺"
                    ) or "同花顺"
                appended_rows.append(extra_row)

        if appended_rows:
            work = pd.concat([work, pd.DataFrame(appended_rows, columns=work.columns)], ignore_index=True)

        repaired = (filled_cnt > 0) or bool(appended_rows)
        if repaired:
            logger.warning(
                "同花顺全概念表 index_code 缺失（原始有效 %d/%d），已零前视回填 %d 个指数代码并补齐 %d 个指数概念",
                raw_valid_cnt,
                len(df),
                filled_cnt,
                len(appended_rows),
            )
        return work, repaired

    def get_all_concepts(
        self,
        source: str = "ths",
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取全市场概念板块代码表（支持同花顺 ths / 东方财富 east 双口径）。"""
        ad = self._get_adata()
        src = source.strip().lower()
        if src == "ths":
            df = self._fetch_cached_df(
                "all_concept_code_ths",
                ad.stock.info.all_concept_code_ths,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
            target_dt = (cache_date or today_shanghai_str()).strip()[:10]
            enriched_df, repaired = self._enrich_ths_concept_index_codes(df, target_dt=target_dt)
            if repaired and not enriched_df.empty:
                self.cache.set_dataframe("adata", "all_concept_code_ths", enriched_df, cache_date=target_dt)
            return enriched_df
        if src == "east":
            return self._fetch_cached_df(
                "all_concept_code_east",
                ad.stock.info.all_concept_code_east,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        raise ValueError(f"不支持的概念口径: {source}，仅支持 'ths' 或 'east'")

    def get_stock_concepts(
        self,
        symbol: str,
        source: str = "ths",
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取单只股票所属概念（同花顺 / 东方财富双口径）。"""
        ad = self._get_adata()
        code = to_plain_code(symbol)
        src = source.strip().lower()
        if src == "ths":
            return self._fetch_cached_df(
                f"concept_ths_{code}",
                ad.stock.info.get_concept_ths,
                stock_code=code,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        if src == "east":
            return self._fetch_cached_df(
                f"concept_east_{code}",
                ad.stock.info.get_concept_east,
                stock_code=code,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        raise ValueError(f"不支持的概念口径: {source}，仅支持 'ths' 或 'east'")

    def get_concept_constituents(
        self,
        concept_code: str,
        source: str = "ths",
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取指定概念板块成分股列表（同花顺 / 东方财富双口径）。"""
        ad = self._get_adata()
        src = source.strip().lower()
        if src == "ths":
            return self._fetch_cached_df(
                f"constituent_ths_{concept_code}",
                _call_constituent_fn,
                ad.stock.info.concept_constituent_ths,
                concept_code,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        if src == "east":
            return self._fetch_cached_df(
                f"constituent_east_{concept_code}",
                _call_constituent_fn,
                ad.stock.info.concept_constituent_east,
                concept_code,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        raise ValueError(f"不支持的概念口径: {source}，仅支持 'ths' 或 'east'")

    def _build_east_concept_name_map(self, cache_date: str | None = None) -> Tuple[Dict[str, str], Dict[str, str]]:
        """构建东财全概念名称索引：(原始名->代码, 标准化名->代码)，失败时安全返回空映射。"""
        exact_map: Dict[str, str] = {}
        norm_map: Dict[str, str] = {}
        try:
            east_df = self.get_all_concepts(source="east", cache_date=cache_date)
        except Exception as exc:
            logger.debug("拉取东财全概念表失败（跳过东财备选）: %s", exc)
            return exact_map, norm_map
        if east_df is None or east_df.empty:
            return exact_map, norm_map
        code_col = (
            "index_code"
            if "index_code" in east_df.columns
            else ("concept_code" if "concept_code" in east_df.columns else east_df.columns[0])
        )
        name_col = "name" if "name" in east_df.columns else (east_df.columns[1] if len(east_df.columns) > 1 else east_df.columns[0])
        for row in east_df.itertuples(index=False):
            e_code = str(getattr(row, code_col, "") or "").strip()
            e_name = str(getattr(row, name_col, "") or "").strip()
            if not e_code or not e_name:
                continue
            exact_map.setdefault(e_name, e_code)
            norm_k = _normalize_concept_name(e_name)
            if norm_k:
                norm_map.setdefault(norm_k, e_code)
        return exact_map, norm_map

    def _load_latest_cached_constituents(
        self,
        concept_code: str,
        *,
        east_code: str | None = None,
        as_of_date: str | None = None,
    ) -> Tuple[pd.DataFrame, str]:
        """扫描本地按日缓存，回退读取该概念最近一次非空成分股缓存（优先 <= as_of_date）。"""
        ns_dir = self.cache.cache_root / "adata"
        if not ns_dir.exists():
            return pd.DataFrame(), ""
        target_dt = (as_of_date or today_shanghai_str()).strip()[:10]
        candidate_keys = [f"constituent_ths_{concept_code}"]
        if east_code:
            candidate_keys.append(f"constituent_east_{east_code}")

        date_dirs = sorted(
            [d.name for d in ns_dir.iterdir() if d.is_dir() and len(d.name) == 10],
            reverse=True,
        )
        prior_dates = [d for d in date_dirs if d <= target_dt]
        later_dates = [d for d in date_dirs if d > target_dt]
        for dt_name in prior_dates + later_dates:
            for c_key in candidate_keys:
                df = self.cache.get_dataframe("adata", c_key, cache_date=dt_name)
                if df is not None and not df.empty:
                    return df, dt_name
        return pd.DataFrame(), ""

    def get_concept_constituents_with_fallback(
        self,
        concept_code: str,
        concept_name: str,
        *,
        cache_date: str | None = None,
        east_maps_holder: Dict[str, Any] | None = None,
        force_refresh: bool = False,
        offline: bool = False,
    ) -> Tuple[List[str], str]:
        """
        三层兜底获取指定概念成分股（解决同花顺单概念偶发拉空为 0 只的问题）：
        - L1：同花顺主源 + 首次拉空退避重试 1 次（source_status="ths"）；
        - L2：东财同名/去后缀标准化匹配备选（source_status="east_fallback"）；
        - L3：本地历史成分股缓存回退（source_status="cache_fallback"）；
        - 全部无数据时返回 ([], "empty")。
        """
        target_dt = (cache_date or today_shanghai_str()).strip()[:10]

        # 离线模式仅读本地缓存（当日优先，其次历史最近缓存）
        if offline:
            cached_today = self.cache.get_dataframe(
                "adata",
                f"constituent_ths_{concept_code}",
                cache_date=target_dt,
                allow_intraday_stale=True,
            )
            syms_today = _extract_normalized_symbols(cached_today)
            if syms_today:
                return syms_today, "ths"
            hist_df, _ = self._load_latest_cached_constituents(concept_code, as_of_date=target_dt)
            syms_hist = _extract_normalized_symbols(hist_df)
            return (syms_hist, "cache_fallback") if syms_hist else ([], "empty")

        # L1：同花顺主源（若首次拉空则短退避强制重试一次）
        const_df = self.get_concept_constituents(
            concept_code, source="ths", cache_date=target_dt, force_refresh=force_refresh
        )
        syms = _extract_normalized_symbols(const_df)
        if syms:
            return syms, "ths"

        retry_sleep = min(0.6, max(0.0, float(self.rate_limiter.min_interval_sec) * 2.0))
        if retry_sleep > 0:
            time.sleep(retry_sleep)
        const_df_retry = self.get_concept_constituents(
            concept_code, source="ths", cache_date=target_dt, force_refresh=True
        )
        syms = _extract_normalized_symbols(const_df_retry)
        if syms:
            return syms, "ths"

        # L2：东财同名/标准化名称匹配备选（在单次调用周期内延迟加载并共享东财代码表）
        holder = east_maps_holder if east_maps_holder is not None else {}
        if "loaded" not in holder:
            exact_m, norm_m = self._build_east_concept_name_map(cache_date=target_dt)
            holder["exact"] = exact_m
            holder["norm"] = norm_m
            holder["loaded"] = True
        exact_map: Dict[str, str] = holder.get("exact") or {}
        norm_map: Dict[str, str] = holder.get("norm") or {}
        east_code = exact_map.get(concept_name) or norm_map.get(_normalize_concept_name(concept_name))
        if east_code:
            east_df = self.get_concept_constituents(
                east_code, source="east", cache_date=target_dt, force_refresh=force_refresh
            )
            east_syms = _extract_normalized_symbols(east_df)
            if east_syms:
                logger.info(
                    "概念 %s(%s) 同花顺成分股拉空，已自动回退东财备选(%s)补齐 %d 只成分股",
                    concept_name,
                    concept_code,
                    east_code,
                    len(east_syms),
                )
                self.cache.set_dataframe("adata", f"constituent_ths_{concept_code}", east_df, cache_date=target_dt)
                return east_syms, "east_fallback"

        # L3：扫描本地历史成分股缓存回退
        hist_df, hist_dt = self._load_latest_cached_constituents(
            concept_code, east_code=east_code, as_of_date=target_dt
        )
        hist_syms = _extract_normalized_symbols(hist_df)
        if hist_syms:
            logger.warning(
                "概念 %s(%s) 在线成分股拉空，已回退复用本地历史缓存(%s)共 %d 只成分股",
                concept_name,
                concept_code,
                hist_dt,
                len(hist_syms),
            )
            return hist_syms, "cache_fallback"

        logger.warning("概念 %s(%s) 三层兜底后成分股仍为空", concept_name, concept_code)
        return [], "empty"

    def get_hot_concepts_as_of(
        self,
        as_of_date: str | None = None,
        top_n: int = 15,
        fuyao_provider: Any | None = None,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
        """
        获取截至 as_of_date 近 5 日领涨前 top_n 的主线概念及其成分股映射 {symbol: [概念1, ...]}。

        防前视偏差硬约束：
        - 优先读取对应 as_of_date 的按日本地缓存（在线模式下若旧缓存存在拉空概念则自动按需三层兜底补全）；
        - 若 as_of_date 早于今日（历史回测）或 offline=True 且本地无该日缓存，
          严禁拉取当前实时快照替代历史，直接降级返回 ({}, {"concept_fallback": True, ...}) 并记录 warning。
        """
        target_dt = (as_of_date or today_shanghai_str()).strip()[:10]
        today_dt = today_shanghai_str()
        is_historical = target_dt < today_dt
        cache_key = f"hot_concepts_top{int(top_n)}"

        if not force_refresh:
            cached = self.cache.get_json(
                "adata",
                cache_key,
                cache_date=target_dt,
                allow_intraday_stale=offline,
            )
            if isinstance(cached, dict) and isinstance(cached.get("symbol_concepts"), dict):
                sym_concepts = {str(k): list(v) for k, v in cached["symbol_concepts"].items()}
                top_concepts_cached = [dict(c) for c in (cached.get("top_concepts") or []) if isinstance(c, dict)]
                # 兼容旧版缓存：若缺少 concept_constituents 则由 symbol_concepts 反向重建
                cached_const = cached.get("concept_constituents")
                if isinstance(cached_const, dict):
                    concept_const_map: Dict[str, List[str]] = {
                        str(k): list(v) for k, v in cached_const.items()
                    }
                else:
                    concept_const_map = {str(c.get("name") or ""): [] for c in top_concepts_cached if c.get("name")}
                    for s_code, c_list in sym_concepts.items():
                        for cname in c_list:
                            concept_const_map.setdefault(str(cname), []).append(s_code)

                # 当日在线模式：若旧缓存中存在成分股为空的拉空概念，自动三层兜底按需补齐并回写缓存
                repaired_any = False
                if not offline and not is_historical and top_concepts_cached:
                    east_holder: Dict[str, Any] = {}
                    for item in top_concepts_cached:
                        c_name = str(item.get("name") or "").strip()
                        c_code = str(item.get("index_code") or "").strip()
                        existing_syms = concept_const_map.get(c_name) or []
                        if existing_syms:
                            item.setdefault("constituent_total", len(existing_syms))
                            item.setdefault("source_status", "ths")
                            continue
                        if not c_code or not c_name:
                            continue
                        repaired_syms, src_status = self.get_concept_constituents_with_fallback(
                            c_code,
                            c_name,
                            cache_date=target_dt,
                            east_maps_holder=east_holder,
                            force_refresh=False,
                            offline=False,
                        )
                        concept_const_map[c_name] = repaired_syms
                        item["constituent_total"] = len(repaired_syms)
                        item["source_status"] = src_status
                        if repaired_syms:
                            repaired_any = True
                            for norm_sym in repaired_syms:
                                lst = sym_concepts.setdefault(norm_sym, [])
                                if c_name not in lst:
                                    lst.append(c_name)
                    if repaired_any or not isinstance(cached_const, dict):
                        self.cache.set_json(
                            "adata",
                            cache_key,
                            {
                                "as_of_date": target_dt,
                                "top_concepts": top_concepts_cached,
                                "symbol_concepts": sym_concepts,
                                "concept_constituents": concept_const_map,
                            },
                            cache_date=target_dt,
                        )
                else:
                    for item in top_concepts_cached:
                        c_name = str(item.get("name") or "").strip()
                        existing_syms = concept_const_map.get(c_name) or []
                        item.setdefault("constituent_total", len(existing_syms))
                        item.setdefault("source_status", "ths" if existing_syms else "empty")

                return (
                    sym_concepts,
                    {
                        "status": "cache_hit_repaired" if repaired_any else "cache_hit",
                        "concept_fallback": False,
                        "as_of_date": target_dt,
                        "top_concepts": top_concepts_cached,
                        "concept_constituents": concept_const_map,
                        "matched_symbol_count": len(sym_concepts),
                    },
                )

        if offline or is_historical:
            reason = "offline" if offline else "historical_no_cache"
            logger.warning(
                "主线概念缓存未命中（as_of_date=%s, reason=%s），严禁使用实时快照替代历史，降级返回空映射",
                target_dt,
                reason,
            )
            return {}, {
                "status": f"fallback_{reason}",
                "concept_fallback": True,
                "as_of_date": target_dt,
                "top_concepts": [],
                "concept_constituents": {},
                "matched_symbol_count": 0,
            }

        try:
            all_concepts_df = self.get_all_concepts(source="ths", cache_date=target_dt)
            if all_concepts_df is None or all_concepts_df.empty:
                hist_concepts_df = self._load_latest_healthy_ths_concepts(before_date=target_dt)
                if hist_concepts_df is not None and not hist_concepts_df.empty:
                    logger.warning(
                        "同花顺全概念代码表在线拉空（as_of_date=%s），已自动复用历史健康概念表共 %d 条",
                        target_dt,
                        len(hist_concepts_df),
                    )
                    all_concepts_df = hist_concepts_df
                else:
                    logger.warning("获取同花顺全概念代码表为空（as_of_date=%s），降级跳过主线共振", target_dt)
                    return {}, {
                        "status": "fallback_empty_concepts",
                        "concept_fallback": True,
                        "as_of_date": target_dt,
                        "top_concepts": [],
                        "concept_constituents": {},
                        "matched_symbol_count": 0,
                    }

            has_valid_index_col = (
                "index_code" in all_concepts_df.columns
                and any(_clean_concept_code(v) for v in all_concepts_df["index_code"].tolist())
            )
            code_col = (
                "index_code"
                if has_valid_index_col
                else ("concept_code" if "concept_code" in all_concepts_df.columns else all_concepts_df.columns[0])
            )
            name_col = "name" if "name" in all_concepts_df.columns else (
                all_concepts_df.columns[1] if len(all_concepts_df.columns) > 1 else all_concepts_df.columns[0]
            )
            concept_entries: List[Tuple[str, str]] = []
            seen_codes: set[str] = set()
            for row in all_concepts_df.itertuples(index=False):
                c_code = _clean_concept_code(getattr(row, code_col, None))
                c_name = _clean_concept_code(getattr(row, name_col, None))
                if not c_code or not c_name or c_code in seen_codes:
                    continue
                if not _is_thematic_concept(c_name):
                    continue
                seen_codes.add(c_code)
                concept_entries.append((c_code, c_name))

            if not concept_entries:
                return {}, {
                    "status": "fallback_no_thematic",
                    "concept_fallback": True,
                    "as_of_date": target_dt,
                    "top_concepts": [],
                    "concept_constituents": {},
                    "matched_symbol_count": 0,
                }

            start_20d = (datetime.strptime(target_dt, "%Y-%m-%d") - timedelta(days=20)).strftime("%Y-%m-%d")
            ranked: List[Dict[str, Any]] = []

            # 1. 优先通过 Fuyao 指数批量接口拉取全部同花顺 .TI 概念近 5 日涨幅（10 概念/批，~10 秒）
            if fuyao_provider is not None and hasattr(fuyao_provider, "fetch_index_daily_bars_batch"):
                ti_to_info = {f"{code}.TI": (code, cname) for code, cname in concept_entries}
                try:
                    bars_map = fuyao_provider.fetch_index_daily_bars_batch(
                        symbols=list(ti_to_info.keys()),
                        start_date=start_20d,
                        end_date=target_dt,
                    )
                    for ti_sym, df in bars_map.items():
                        if df is None or df.empty:
                            continue
                        sub = df.loc[df["dt"] <= pd.Timestamp(f"{target_dt} 23:59:59")].sort_values("dt")
                        if len(sub) < 2:
                            continue
                        closes = pd.to_numeric(sub["close"], errors="coerce").dropna().to_numpy()
                        if len(closes) < 2:
                            continue
                        base_idx = max(0, len(closes) - 6)
                        ret_5d = float((closes[-1] - closes[base_idx]) / max(closes[base_idx], 1e-9))
                        code, cname = ti_to_info[ti_sym]
                        ranked.append(
                            {
                                "index_code": code,
                                "name": cname,
                                "ret_5d_pct": round(ret_5d * 100.0, 2),
                            }
                        )
                except Exception as exc:
                    logger.warning("Fuyao 批量计算同花顺概念近 5 日涨幅失败，将尝试 adata 备选: %s", exc)

            # 2. 若无 Fuyao 或返回空，降级抽样走 adata.stock.market.get_market_concept_ths
            if not ranked:
                ad = self._get_adata()
                market_fn = getattr(getattr(ad, "stock", None), "market", None)
                get_mc = getattr(market_fn, "get_market_concept_ths", None)
                if callable(get_mc):
                    for code, cname in concept_entries[:40]:
                        try:
                            self.rate_limiter.acquire()
                            cdf = get_mc(index_code=code, k_type=1)
                            if cdf is None or cdf.empty or "close" not in cdf.columns:
                                continue
                            if "trade_date" in cdf.columns:
                                cdf = cdf.loc[cdf["trade_date"].astype(str).str[:10] <= target_dt]
                            closes = pd.to_numeric(cdf["close"], errors="coerce").dropna().to_numpy()
                            if len(closes) < 2:
                                continue
                            base_idx = max(0, len(closes) - 6)
                            ret_5d = float((closes[-1] - closes[base_idx]) / max(closes[base_idx], 1e-9))
                            ranked.append(
                                {
                                    "index_code": code,
                                    "name": cname,
                                    "ret_5d_pct": round(ret_5d * 100.0, 2),
                                }
                            )
                        except Exception:
                            continue

            if not ranked:
                logger.warning("未能计算出有效的主线概念近 5 日涨幅排行（as_of_date=%s），降级跳过", target_dt)
                return {}, {
                    "status": "fallback_no_ranking",
                    "concept_fallback": True,
                    "as_of_date": target_dt,
                    "top_concepts": [],
                    "concept_constituents": {},
                    "matched_symbol_count": 0,
                }

            ranked.sort(key=lambda x: x["ret_5d_pct"], reverse=True)
            top_concepts = ranked[: max(1, int(top_n))]

            # 3. 仅对领涨 Top N 主线概念拉取成分股（带三层兜底），聚合成双映射
            symbol_concepts: Dict[str, List[str]] = {}
            concept_constituents: Dict[str, List[str]] = {}
            east_holder: Dict[str, Any] = {}
            for item in top_concepts:
                c_code = item["index_code"]
                c_name = item["name"]
                syms, src_status = self.get_concept_constituents_with_fallback(
                    c_code,
                    c_name,
                    cache_date=target_dt,
                    east_maps_holder=east_holder,
                    force_refresh=force_refresh,
                    offline=False,
                )
                concept_constituents[c_name] = syms
                item["constituent_total"] = len(syms)
                item["source_status"] = src_status
                for norm_sym in syms:
                    lst = symbol_concepts.setdefault(norm_sym, [])
                    if c_name not in lst:
                        lst.append(c_name)

            payload = {
                "as_of_date": target_dt,
                "top_concepts": top_concepts,
                "symbol_concepts": symbol_concepts,
                "concept_constituents": concept_constituents,
            }
            if symbol_concepts:
                self.cache.set_json("adata", cache_key, payload, cache_date=target_dt)

            return symbol_concepts, {
                "status": "ok" if symbol_concepts else "fallback_empty_constituents",
                "concept_fallback": not bool(symbol_concepts),
                "as_of_date": target_dt,
                "top_concepts": top_concepts,
                "concept_constituents": concept_constituents,
                "matched_symbol_count": len(symbol_concepts),
            }
        except Exception as exc:
            logger.warning("获取主线热门概念映射异常（as_of_date=%s），降级返回空字典: %s", target_dt, exc)
            return {}, {
                "status": "fallback_error",
                "concept_fallback": True,
                "as_of_date": target_dt,
                "top_concepts": [],
                "concept_constituents": {},
                "matched_symbol_count": 0,
                "error": str(exc),
            }

    def _get_ths_fund_flow_map_as_of(
        self,
        *,
        as_of_date: str,
        lookback_days: int = 3,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> Dict[str, float]:
        """
        从 AkShare 同花顺个股资金流接口获取全市场指定窗口期主力资金净流入（元）并按日缓存。

        严格防前视偏差：
        - 历史日期或 offline=True 时仅读 as_of_date 本地缓存，绝不调用实时榜单接口；
        - 返回 {标准化股票代码: 净流入元}。
        """
        target_dt = (as_of_date or today_shanghai_str()).strip()[:10]
        today_dt = today_shanghai_str()
        is_historical = target_dt < today_dt
        ths_symbol, cache_key = _resolve_ths_fund_flow_spec(lookback_days)

        if not force_refresh:
            cached = self.cache.get_json(
                "adata",
                cache_key,
                cache_date=target_dt,
                allow_intraday_stale=offline,
            )
            if isinstance(cached, dict) and cached:
                cleaned_cache: Dict[str, float] = {}
                for k, v in cached.items():
                    parsed_v = _parse_cn_amount_yuan(v)
                    if parsed_v is not None:
                        cleaned_cache[str(k)] = round(float(parsed_v), 2)
                if cleaned_cache:
                    return cleaned_cache

        if offline or is_historical or not self._can_use_ths_flow_fallback():
            return {}

        try:
            ak = self._get_ak()
            fn = getattr(ak, "stock_fund_flow_individual_ths", None)
            if not callable(fn):
                return {}
            self.rate_limiter.acquire()
            df = fn(symbol=ths_symbol)
        except Exception as exc:
            logger.warning("同花顺个股资金流备源拉取失败 (symbol=%s): %s", ths_symbol, exc)
            return {}

        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return {}

        code_col = next(
            (c for c in ("股票代码", "代码", "stock_code", "symbol") if c in df.columns),
            None,
        )
        flow_col = next(
            (
                c
                for c in ("资金流入净额", "净额", "主力净流入", "main_net_inflow", "net_inflow")
                if c in df.columns
            ),
            None,
        )
        if flow_col is None:
            flow_col = next(
                (str(c) for c in df.columns if "净额" in str(c) or "净流入" in str(c)),
                None,
            )
        if code_col is None or flow_col is None:
            logger.warning("同花顺个股资金流返回字段异常: %s", list(df.columns))
            return {}

        parsed: Dict[str, float] = {}
        for raw_code, raw_flow in zip(df[code_col].tolist(), df[flow_col].tolist()):
            norm_sym = _normalize_ths_stock_symbol(raw_code)
            net_yuan = _parse_cn_amount_yuan(raw_flow)
            if norm_sym and net_yuan is not None:
                parsed[norm_sym] = round(float(net_yuan), 2)

        if parsed:
            self.cache.set_json("adata", cache_key, parsed, cache_date=target_dt)
        return parsed

    def get_money_flow_as_of(
        self,
        symbols: Sequence[str],
        as_of_date: str | None = None,
        lookback_days: int = 3,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        获取指定股票池截至 as_of_date 的近 lookback_days（默认 3 日）主力资金累计净流入（元）。

        防前视偏差硬约束：
        - 严格截断 trade_date <= as_of_date；
        - 历史日期（as_of_date < 今日）或 offline=True 时，仅读取对应 as_of_date 的本地缓存，
          严禁拉取当前实时接口替代历史；无缓存安全降级返回空字典并标记 money_flow_fallback=True。
        - 当日在线且东财资金流连续失败（或当日已触发熔断）时，自动降级为 AkShare 同花顺个股资金流全市场快照；
          通过同花顺榜单回填时保持 daily_series 为空列表（不伪造拆分数列，避免触发误判）。
        """
        target_dt = (as_of_date or today_shanghai_str()).strip()[:10]
        today_dt = today_shanghai_str()
        is_historical = target_dt < today_dt
        days = max(1, int(lookback_days))
        cache_prefix = "capital_flow_3d" if days == 3 else f"capital_flow_{days}d"
        norm_syms = list(dict.fromkeys(normalize_symbol(s) for s in symbols if str(s or "").strip()))
        if not norm_syms:
            return {}, {
                "status": "empty_symbols",
                "money_flow_fallback": False,
                "as_of_date": target_dt,
                "daily_series": {},
                "source": "none",
                "em_circuit_broken": False,
            }

        flows: Dict[str, float] = {}
        daily_series: Dict[str, List[float]] = {}
        hit_count = 0
        missing_syms: List[str] = []
        used_sources: set[str] = set()

        for sym in norm_syms:
            code = to_plain_code(sym)
            cache_key = f"{cache_prefix}_{code}"
            cached = (
                None
                if force_refresh
                else self.cache.get_json(
                    "adata",
                    cache_key,
                    cache_date=target_dt,
                    allow_intraday_stale=offline,
                )
            )
            if isinstance(cached, dict) and "net_inflow_sum" in cached:
                flows[sym] = float(cached["net_inflow_sum"])
                daily_series[sym] = [float(x) for x in (cached.get("daily_net_inflows") or [])]
                used_sources.add(str(cached.get("source") or "eastmoney"))
                hit_count += 1
            else:
                missing_syms.append(sym)

        if not missing_syms:
            src = next(iter(used_sources)) if len(used_sources) == 1 else "mixed"
            return flows, {
                "status": "ok",
                "money_flow_fallback": False,
                "as_of_date": target_dt,
                "hit_count": hit_count,
                "miss_count": 0,
                "daily_series": daily_series,
                "source": src,
                "em_circuit_broken": False,
            }

        if offline or is_historical:
            miss_count = len(missing_syms)
            fallback = hit_count == 0
            if fallback:
                logger.warning(
                    "主力资金流未命中本地缓存（as_of_date=%s, 缺失 %d 只），严禁拉取实时数据替代历史，已降级返回空字典",
                    target_dt,
                    miss_count,
                )
            src = (next(iter(used_sources)) if len(used_sources) == 1 else "mixed") if used_sources else "none"
            return flows, {
                "status": "ok" if hit_count > 0 else "fallback_no_cache",
                "money_flow_fallback": fallback,
                "as_of_date": target_dt,
                "hit_count": hit_count,
                "miss_count": miss_count,
                "daily_series": daily_series,
                "source": src,
                "em_circuit_broken": False,
            }

        circuit_flag = (
            None
            if force_refresh
            else self.cache.get_json("adata", "em_capital_flow_circuit_broken", cache_date=target_dt)
        )
        em_circuit_broken = isinstance(circuit_flag, dict) and bool(circuit_flag.get("broken"))

        remaining_missing: List[str] = []
        consecutive_em_failures = 0

        if em_circuit_broken:
            remaining_missing = list(missing_syms)
        else:
            for idx, sym in enumerate(missing_syms):
                if consecutive_em_failures >= 2:
                    # 连续 2 次东财失败立即熔断其余东财明细尝试，转交同花顺批量兜底
                    em_circuit_broken = True
                    remaining_missing.extend(missing_syms[idx:])
                    break

                code = to_plain_code(sym)
                cache_key = f"{cache_prefix}_{code}"
                try:
                    df = self._fetch_em_capital_flow_df(sym, cache_date=target_dt, force_refresh=force_refresh)
                    if df is None or df.empty:
                        consecutive_em_failures += 1
                        remaining_missing.append(sym)
                        continue
                    date_col = "trade_date" if "trade_date" in df.columns else None
                    inflow_col = "main_net_inflow" if "main_net_inflow" in df.columns else None
                    if date_col is None or inflow_col is None:
                        remaining_missing.append(sym)
                        continue

                    work = df.copy()
                    work["_dt_str"] = work[date_col].astype(str).str.slice(0, 10)
                    work = work.loc[work["_dt_str"] <= target_dt].sort_values("_dt_str")
                    if work.empty:
                        remaining_missing.append(sym)
                        continue
                    tail_vals = pd.to_numeric(work[inflow_col], errors="coerce").dropna().tail(days).tolist()
                    if not tail_vals:
                        remaining_missing.append(sym)
                        continue

                    net_sum = round(float(sum(tail_vals)), 2)
                    series_clean = [round(float(v), 2) for v in tail_vals]
                    flows[sym] = net_sum
                    daily_series[sym] = series_clean
                    self.cache.set_json(
                        "adata",
                        cache_key,
                        {
                            "as_of_date": target_dt,
                            "net_inflow_sum": net_sum,
                            "daily_net_inflows": series_clean,
                            "source": "eastmoney",
                        },
                        cache_date=target_dt,
                    )
                    used_sources.add("eastmoney")
                    hit_count += 1
                    consecutive_em_failures = 0
                except Exception as exc:
                    logger.warning("获取 %s 东财主力资金流失败（as_of_date=%s）: %s", sym, target_dt, exc)
                    consecutive_em_failures += 1
                    remaining_missing.append(sym)

        final_missing_count = len(remaining_missing)
        if remaining_missing and self._can_use_ths_flow_fallback():
            ths_map = self._get_ths_fund_flow_map_as_of(
                as_of_date=target_dt,
                lookback_days=days,
                offline=offline,
                force_refresh=force_refresh,
            )
            if ths_map:
                if em_circuit_broken:
                    self.cache.set_json(
                        "adata",
                        "em_capital_flow_circuit_broken",
                        {"broken": True, "as_of_date": target_dt, "reason": "eastmoney_consecutive_failure"},
                        cache_date=target_dt,
                    )
                still_missing: List[str] = []
                for sym in remaining_missing:
                    if sym in ths_map:
                        net_sum = round(float(ths_map[sym]), 2)
                        flows[sym] = net_sum
                        # 同花顺榜单仅提供周期累计净流入，不伪造每日拆分数列，防止 UMP 误触发连续流出陷阱
                        daily_series[sym] = []
                        code = to_plain_code(sym)
                        cache_key = f"{cache_prefix}_{code}"
                        self.cache.set_json(
                            "adata",
                            cache_key,
                            {
                                "as_of_date": target_dt,
                                "net_inflow_sum": net_sum,
                                "daily_net_inflows": [],
                                "source": "ths_fund_flow",
                            },
                            cache_date=target_dt,
                        )
                        used_sources.add("ths_fund_flow")
                        hit_count += 1
                    else:
                        still_missing.append(sym)
                final_missing_count = len(still_missing)

        fallback = (hit_count == 0) and (final_missing_count > 0)
        if not used_sources:
            src_label = "none"
        elif len(used_sources) == 1:
            src_label = next(iter(used_sources))
        else:
            src_label = "mixed"
        return flows, {
            "status": "ok" if hit_count > 0 else "fallback_unavailable",
            "money_flow_fallback": fallback,
            "as_of_date": target_dt,
            "hit_count": hit_count,
            "miss_count": final_missing_count,
            "daily_series": daily_series,
            "source": src_label,
            "em_circuit_broken": em_circuit_broken,
        }

    def get_float_shares_as_of(
        self,
        symbols: Sequence[str],
        as_of_date: str | None = None,
        offline: bool = False,
        force_refresh: bool = False,
    ) -> Dict[str, float]:
        """
        按日缓存获取全市场流通 A 股股本（单位：股），用于为缺少 turnover_rate 的 Fuyao 日 K 精确计算真实换手率。
        历史日期或离线模式严禁外网请求，仅读对应 as_of_date 本地缓存，无缓存返回空字典。
        """
        target_dt = (as_of_date or today_shanghai_str()).strip()[:10]
        today_dt = today_shanghai_str()
        is_historical = target_dt < today_dt
        cache_key = "float_shares_map"

        cached_df = None if force_refresh else self.cache.get_dataframe("adata", cache_key, cache_date=target_dt)
        if cached_df is None and not force_refresh:
            # 历史回放或离线模式下，优先复用本地 <= target_dt 最近一份流通股本缓存；
            # 若仅有更新日期的静态流通股本缓存，亦可在纯离线前提下兜底反推 Fuyao 缺失的换手率（绝不联网）
            ns_dir = self.cache.cache_root / "adata"
            if ns_dir.exists():
                avail_dates = sorted(
                    [
                        d.name
                        for d in ns_dir.iterdir()
                        if d.is_dir() and (d / f"{cache_key}.parquet").exists()
                    ]
                )
                prior_dates = [d for d in avail_dates if d <= target_dt]
                fallback_dt = prior_dates[-1] if prior_dates else (avail_dates[0] if avail_dates else None)
                if fallback_dt:
                    cached_df = self.cache.get_dataframe("adata", cache_key, cache_date=fallback_dt)
                    if cached_df is not None and not cached_df.empty:
                        logger.warning(
                            "流通股本按日缓存未命中(%s)，离线复用本地静态缓存(%s)反推换手率",
                            target_dt,
                            fallback_dt,
                        )
        cached_map: Dict[str, float] = {}
        if cached_df is not None and not cached_df.empty and "symbol" in cached_df.columns and "float_shares" in cached_df.columns:
            cached_map = {
                str(s): float(fs)
                for s, fs in zip(cached_df["symbol"], cached_df["float_shares"])
                if pd.notna(fs) and float(fs) > 0.0
            }

        norm_syms = list(dict.fromkeys(normalize_symbol(s) for s in symbols if str(s or "").strip()))
        missing = [s for s in norm_syms if s not in cached_map]
        if not missing or offline or is_historical:
            return {s: cached_map[s] for s in norm_syms if s in cached_map}

        # 当日在线模式按 80 只/批通过腾讯公开行情接口反推流通股本（float_mv_yi * 1e8 / price）
        batch_size = 80
        fetched_any = False
        try:
            with httpx.Client(timeout=8.0) as client:
                for i in range(0, len(missing), batch_size):
                    chunk = missing[i : i + batch_size]
                    q_codes: List[str] = []
                    q_to_sym: Dict[str, str] = {}
                    for sym in chunk:
                        digits, ex = sym.split(".", 1)
                        if ex in ("SH", "SZ"):
                            qc = f"{ex.lower()}{digits}"
                            q_codes.append(qc)
                            q_to_sym[digits] = sym
                    if not q_codes:
                        continue
                    try:
                        resp = client.get(f"https://qt.gtimg.cn/q={','.join(q_codes)}")
                        if resp.status_code != 200:
                            continue
                        for line in resp.text.splitlines():
                            parts = line.split("~")
                            if len(parts) <= 45:
                                continue
                            digits = str(parts[2]).strip()
                            sym = q_to_sym.get(digits)
                            if not sym:
                                continue
                            try:
                                price = float(parts[3])
                                float_mv_yi = float(parts[44])
                                if price > 0.0 and float_mv_yi > 0.0:
                                    cached_map[sym] = round(float_mv_yi * 1e8 / price, 2)
                                    fetched_any = True
                            except (TypeError, ValueError):
                                continue
                    except Exception as exc:
                        logger.debug("批量获取流通股本批次失败（已忽略）: %s", exc)
        except Exception as exc:
            logger.warning("获取全市场流通股本异常（降级跳过）: %s", exc)

        if fetched_any and cached_map:
            out_df = pd.DataFrame(
                [{"symbol": k, "float_shares": v} for k, v in sorted(cached_map.items())]
            )
            self.cache.set_dataframe("adata", cache_key, out_df, cache_date=target_dt)

        return {s: cached_map[s] for s in norm_syms if s in cached_map}

    def _fetch_em_capital_flow_df(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """仅请求 adata 东财个股日度主力/散户资金流向。"""
        ad = self._get_adata()
        code = to_plain_code(symbol)
        key = f"capital_flow_{code}_{start_date or 'all'}_{end_date or 'latest'}"
        return self._fetch_cached_df(
            key,
            ad.stock.market.get_capital_flow,
            stock_code=code,
            start_date=start_date,
            end_date=end_date,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_capital_flow(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取个股日度主力资金流向（东财失败或当日已熔断时自动降级为同花顺即时资金流）。"""
        code = to_plain_code(symbol)
        norm_sym = normalize_symbol(symbol)
        eff_dt = (cache_date or today_shanghai_str()).strip()[:10]
        today_dt = today_shanghai_str()
        is_historical = eff_dt < today_dt
        key = f"capital_flow_{code}_{start_date or 'all'}_{end_date or 'latest'}"

        if not force_refresh:
            cached = self.cache.get_dataframe("adata", key, cache_date=cache_date)
            if cached is not None and not cached.empty:
                return cached

        circuit_flag = (
            None
            if force_refresh
            else self.cache.get_json("adata", "em_capital_flow_circuit_broken", cache_date=eff_dt)
        )
        em_broken = (
            not is_historical
            and isinstance(circuit_flag, dict)
            and bool(circuit_flag.get("broken"))
            and start_date is None
            and end_date is None
        )

        df = pd.DataFrame()
        if not em_broken:
            df = self._fetch_em_capital_flow_df(
                symbol,
                start_date=start_date,
                end_date=end_date,
                cache_date=cache_date,
                force_refresh=force_refresh,
            )
        if df is not None and not df.empty:
            return df

        if (
            not is_historical
            and start_date is None
            and end_date is None
            and self._can_use_ths_flow_fallback()
        ):
            ths_map = self._get_ths_fund_flow_map_as_of(
                as_of_date=eff_dt,
                lookback_days=1,
                offline=False,
                force_refresh=force_refresh,
            )
            if norm_sym in ths_map:
                fallback_df = pd.DataFrame(
                    [
                        {
                            "stock_code": code,
                            "trade_date": eff_dt,
                            "main_net_inflow": round(float(ths_map[norm_sym]), 2),
                            "source": "ths_fund_flow_instant",
                        }
                    ]
                )
                self.cache.set_dataframe("adata", key, fallback_df, cache_date=cache_date)
                return fallback_df

        return pd.DataFrame()

    def get_lifting_last_month(
        self,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取近一个月限售股解禁清单。"""
        ad = self._get_adata()
        return self._fetch_cached_df(
            "stock_lifting_last_month",
            ad.sentiment.stock_lifting_last_month,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_securities_margin(
        self,
        start_date: str | None = None,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取市场融资融券余额数据。"""
        ad = self._get_adata()
        key = f"securities_margin_{start_date or 'default'}"
        return self._fetch_cached_df(
            key,
            ad.sentiment.securities_margin,
            start_date=start_date,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_dragon_tiger_daily(
        self,
        report_date: str | None = None,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取指定交易日（或最新）龙虎榜上榜个股列表。"""
        ad = self._get_adata()
        key = f"dragon_tiger_daily_{report_date or 'latest'}"
        return self._fetch_cached_df(
            key,
            ad.sentiment.hot.list_a_list_daily,
            report_date=report_date,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_dragon_tiger_detail(
        self,
        symbol: str,
        report_date: str | None = None,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取单股龙虎榜买卖营业部明细。"""
        ad = self._get_adata()
        code = to_plain_code(symbol)
        key = f"dragon_tiger_info_{code}_{report_date or 'latest'}"
        return self._fetch_cached_df(
            key,
            ad.sentiment.hot.get_a_list_info,
            stock_code=code,
            report_date=report_date,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_mine_clearance_tdx(
        self,
        symbol: str,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """获取通达信扫雷明细（mine_clearance_tdx），按日缓存。"""
        ad = self._get_adata()
        code = to_plain_code(symbol)
        return self._fetch_cached_df(
            f"mine_clearance_tdx_{code}",
            ad.sentiment.mine.mine_clearance_tdx,
            stock_code=code,
            cache_date=cache_date,
            force_refresh=force_refresh,
        )

    def get_mine_clearance_summary(
        self,
        symbol: str,
        min_safe_score: float = 70.0,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        将通达信扫雷结果汇总为结构化风险摘要（便于 Phase 2 过滤调用）。

        语义说明（2026-11 实测确认）：
        - 通达信 `score` 为 0~100 综合安全分（越高越安全，如茅台 90 分仍有历史高管提示）；
        - 当 score < min_safe_score，或命中退市/造假/非标/立案处罚等一票否决关键字时判为高风险。
        - 当上游接口失败或返回空表时，标记 status="unavailable"（若无风险明细返回空表时按安全处理）。
        """
        norm_sym = normalize_symbol(symbol)
        severe_keywords = ("退市", "财务造假", "非标", "保留意见", "无法表示意见", "否定意见", "资不抵债", "立案处罚")

        ad = self._get_adata()
        code = to_plain_code(norm_sym)
        cache_key = f"mine_clearance_tdx_{code}"

        cached = None if force_refresh else self.cache.get_dataframe("adata", cache_key, cache_date=cache_date)
        if cached is not None:
            df = cached
        else:
            self.rate_limiter.acquire()
            try:
                raw = ad.sentiment.mine.mine_clearance_tdx(stock_code=code)
                df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame()
                if not df.empty:
                    self.cache.set_dataframe("adata", cache_key, df, cache_date=cache_date)
            except Exception as exc:
                logger.warning("通达信扫雷接口不可用 (%s)，降级跳过: %s", norm_sym, exc)
                return {
                    "symbol": norm_sym,
                    "status": "unavailable",
                    "score": None,
                    "risk_count": 0,
                    "has_high_risk": False,
                    "severe_hits": [],
                    "risk_items": [],
                }

        if df.empty:
            return {
                "symbol": norm_sym,
                "status": "ok",
                "score": 100.0,
                "risk_count": 0,
                "has_high_risk": False,
                "severe_hits": [],
                "risk_items": [],
            }

        items = df.to_dict(orient="records")
        score_val: float | None = None
        if "score" in df.columns:
            scores = pd.to_numeric(df["score"], errors="coerce").dropna()
            if not scores.empty:
                score_val = float(scores.min())

        severe_hits = []
        for it in items:
            text = " ".join(str(it.get(k, "")) for k in ("f_type", "s_type", "t_type", "reason"))
            for kw in severe_keywords:
                if kw in text:
                    severe_hits.append(f"{kw}:{it.get('s_type') or it.get('f_type') or ''}")
                    break

        if score_val is not None:
            has_high_risk = (score_val < float(min_safe_score)) or (len(severe_hits) > 0)
        else:
            # 兼容不含 score 列的 mock 或简化返回
            has_high_risk = len(items) > 0

        return {
            "symbol": norm_sym,
            "status": "ok",
            "score": score_val,
            "risk_count": len(items),
            "has_high_risk": has_high_risk,
            "severe_hits": severe_hits,
            "risk_items": items,
        }
