"""单只或少量股票的全市场横截面与本地缓存上下文解析器（纯本地零外网，消除非 Top 20 标的的信息孤岛）。"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import pandas as pd

from src.backtest.position_sizer import PositionPlan, calculate_single_stock_position
from src.config import AppSettings
from src.data.adata_client import ADataClient
from src.data.normalizer import normalize_symbol
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.filters import BaseFilterConfig, evaluate_v2_trend_gate
from src.factors.strategies import StrategyEvalResult, evaluate_stock_factors

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_JSON_FILE_CACHE: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}
_NAMES_FILE_CACHE: Dict[str, Tuple[int, int, Dict[str, str]]] = {}


def _read_json_cached(path: Path) -> Dict[str, Any]:
    """按文件 (mtime_ns, size) 轻量缓存读取本地 JSON 字典，文件更新后自动失效。"""
    if not path.exists():
        return {}
    try:
        st = path.stat()
        key = str(path.resolve())
        sig = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return {}

    with _CACHE_LOCK:
        cached = _JSON_FILE_CACHE.get(key)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parsed = data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug("读取本地 JSON 上下文失败 (%s): %s", path, exc)
        parsed = {}

    with _CACHE_LOCK:
        if len(_JSON_FILE_CACHE) >= 32:
            _JSON_FILE_CACHE.pop(next(iter(_JSON_FILE_CACHE)), None)
        _JSON_FILE_CACHE[key] = (sig[0], sig[1], parsed)
    return parsed


def load_cached_stock_names(cache_dir: Path) -> Dict[str, str]:
    """从本地按日缓存目录读取最近一份全市场股票代码→中文名称映射（带文件指纹缓存）。"""
    if not cache_dir.exists():
        return {}
    for ns in ("fuyao", "akshare", "baostock"):
        ns_dir = cache_dir / ns
        if not ns_dir.exists():
            continue
        candidates = sorted(ns_dir.glob("*/stock_list.parquet"), reverse=True)
        for path in candidates:
            try:
                st = path.stat()
                key = str(path.resolve())
                sig = (int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                continue

            with _CACHE_LOCK:
                cached = _NAMES_FILE_CACHE.get(key)
                if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                    return cached[2]

            try:
                df = pd.read_parquet(path)
                if not df.empty and "symbol" in df.columns and "name" in df.columns:
                    mapping = {
                        str(sym).strip(): str(nm).strip()
                        for sym, nm in zip(df["symbol"], df["name"])
                        if str(sym).strip() and str(nm).strip()
                    }
                    with _CACHE_LOCK:
                        if len(_NAMES_FILE_CACHE) >= 8:
                            _NAMES_FILE_CACHE.pop(next(iter(_NAMES_FILE_CACHE)), None)
                        _NAMES_FILE_CACHE[key] = (sig[0], sig[1], mapping)
                    return mapping
            except Exception as exc:
                logger.debug("读取本地股票代码表缓存失败 (%s): %s", path, exc)
                continue
    return {}


def _is_valid_stock_name(candidate: Any, norm_sym: str) -> bool:
    """判断候选名称是否为有效中文/非纯代码占位名称。"""
    text = str(candidate or "").strip()
    if not text or text == norm_sym:
        return False
    plain = norm_sym.split(".", 1)[0]
    return text != plain


def resolve_stock_chinese_name(
    symbol: str,
    settings: AppSettings,
    *,
    name_hints: Sequence[Any] = (),
    top_data: Mapping[str, Any] | None = None,
    mainline_data: Mapping[str, Any] | None = None,
    radar_data: Mapping[str, Any] | None = None,
    pack_data: Mapping[str, Any] | None = None,
) -> str:
    """
    按优先级零网络解析股票中文名称：
    显式提示（估值快照/AI推荐/自选） → Top 20 → 主线 Top 15×10 → 打板雷达 → 待研判包 → 全市场缓存代码表。
    """
    norm_sym = normalize_symbol(symbol)
    for hint in name_hints:
        if _is_valid_stock_name(hint, norm_sym):
            return str(hint).strip()

    ds_dir = settings.data_store_dir
    top_obj = top_data if top_data is not None else _read_json_cached(ds_dir / "top20_candidates.json")
    for c in top_obj.get("candidates") or []:
        if isinstance(c, Mapping) and str(c.get("symbol") or "").strip() == norm_sym:
            if _is_valid_stock_name(c.get("name"), norm_sym):
                return str(c["name"]).strip()

    burst_obj = _read_json_cached(ds_dir / "burst_top20_candidates.json")
    for c in burst_obj.get("candidates") or []:
        if isinstance(c, Mapping) and str(c.get("symbol") or "").strip() == norm_sym:
            if _is_valid_stock_name(c.get("name"), norm_sym):
                return str(c["name"]).strip()

    pack_obj = pack_data if pack_data is not None else _read_json_cached(ds_dir / "pending_ai_pack.json")
    for it in pack_obj.get("items") or []:
        if isinstance(it, Mapping) and str(it.get("symbol") or "").strip() == norm_sym:
            if _is_valid_stock_name(it.get("name"), norm_sym):
                return str(it["name"]).strip()

    radar_obj = radar_data if radar_data is not None else _read_json_cached(ds_dir / "limit_up_radar_latest.json")
    for grp_key in ("gold_candidates", "vetoed_samples"):
        for r in radar_obj.get(grp_key) or []:
            if isinstance(r, Mapping) and str(r.get("symbol") or r.get("code") or "").strip() == norm_sym:
                if _is_valid_stock_name(r.get("name"), norm_sym):
                    return str(r["name"]).strip()

    ml_obj = mainline_data if mainline_data is not None else _read_json_cached(ds_dir / "mainline_top15_top10_latest.json")
    for rec in ml_obj.get("flat_records") or []:
        if isinstance(rec, Mapping) and str(rec.get("symbol") or "").strip() == norm_sym:
            cand_name = rec.get("stock_name") or rec.get("name")
            if _is_valid_stock_name(cand_name, norm_sym):
                return str(cand_name).strip()

    names_map = load_cached_stock_names(settings.cache_dir)
    if _is_valid_stock_name(names_map.get(norm_sym), norm_sym):
        return str(names_map[norm_sym]).strip()

    return norm_sym


@dataclass
class SingleStockMarketContext:
    """单只股票在全市场横截面与当日缓存中的补全上下文。"""

    symbol: str
    as_of_date: str
    stock_name: str
    hot_concepts: List[str] = field(default_factory=list)
    hot_signal: Dict[str, Any] | None = None
    float_shares: float | None = None
    main_net_inflow_3d: float = 0.0
    main_net_inflow_daily_3d: List[float] = field(default_factory=list)
    cross_section_rps: Dict[str, Any] = field(
        default_factory=lambda: {"rps_5": 50.0, "rps_20": 50.0, "rps_60": 50.0, "cross_section_size": 0}
    )


def _needs_float_shares(daily_df: pd.DataFrame | None) -> bool:
    """判断单股 K 线最近 5 个交易日是否缺乏有效换手率（需要用流通股本反推）。"""
    if daily_df is None or daily_df.empty or "turnover_rate" not in daily_df.columns:
        return True
    tail = pd.to_numeric(daily_df["turnover_rate"], errors="coerce").fillna(0.0).tail(5)
    return not bool((tail > 0.0).any())


def _extract_same_day_hot_signal_from_files(
    norm_sym: str,
    eff_date: str,
    radar_obj: Mapping[str, Any],
    top_obj: Mapping[str, Any],
) -> Dict[str, Any] | None:
    """当按日热股缓存未命中时，安全从同日雷达或 Top 20 缓存兜底提取热榜/飙升人气信号。"""
    radar_dt = str(radar_obj.get("trade_date") or "").strip()[:10]
    if radar_dt == eff_date:
        for grp_key in ("gold_candidates", "vetoed_samples"):
            for r in radar_obj.get(grp_key) or []:
                if isinstance(r, Mapping) and str(r.get("symbol") or r.get("code") or "").strip() == norm_sym:
                    if r.get("hot_rank") is not None or r.get("skyrocket_rank") is not None or r.get("is_skyrocket"):
                        return {
                            "hot_rank": r.get("hot_rank"),
                            "skyrocket_rank": r.get("skyrocket_rank"),
                            "rank_change": int(r.get("hot_rank_change") or 0),
                            "is_skyrocket": bool(r.get("is_skyrocket", False)),
                            "is_new_hot": False,
                        }
    top_dt = str(top_obj.get("as_of_date") or top_obj.get("market_latest_date") or "").strip()[:10]
    if top_dt == eff_date:
        for c in top_obj.get("candidates") or []:
            if isinstance(c, Mapping) and str(c.get("symbol") or "").strip() == norm_sym:
                if c.get("hot_rank") is not None or c.get("skyrocket_rank") is not None or c.get("is_skyrocket"):
                    return {
                        "hot_rank": c.get("hot_rank"),
                        "skyrocket_rank": c.get("skyrocket_rank"),
                        "rank_change": int(c.get("hot_rank_change") or 0),
                        "is_skyrocket": bool(c.get("is_skyrocket", False)),
                        "is_new_hot": False,
                    }
    return None


def resolve_single_stock_context(
    symbol: str,
    *,
    settings: AppSettings,
    parquet_store: ParquetDuckDBStore,
    daily_df: pd.DataFrame | None = None,
    as_of_date: str | None = None,
    adata_client: ADataClient | None = None,
    name_hints: Sequence[Any] = (),
    top_data: Mapping[str, Any] | None = None,
    mainline_data: Mapping[str, Any] | None = None,
    radar_data: Mapping[str, Any] | None = None,
    pack_data: Mapping[str, Any] | None = None,
) -> SingleStockMarketContext:
    """
    零外网、按日期防前视地补全单只股票的全市场横截面与当日缓存上下文：
    1. 中文名称；
    2. Top 15 主线概念列表；
    3. 同花顺热股榜/飙升榜人气信号；
    4. 流通股本（用于补齐 Parquet 缺失的换手率）；
    5. 本地缓存的近 3 日主力资金流；
    6. 全市场横截面真实 RPS5 / RPS20 / RPS60 百分位与有效截面样本数。
    """
    norm_sym = normalize_symbol(symbol)
    ds_dir = settings.data_store_dir

    eff_date = (as_of_date or "").strip()[:10]
    if not eff_date and daily_df is not None and not daily_df.empty and "dt" in daily_df.columns:
        eff_date = pd.to_datetime(daily_df["dt"]).max().strftime("%Y-%m-%d")

    top_obj = top_data if top_data is not None else _read_json_cached(ds_dir / "top20_candidates.json")
    pack_obj = pack_data if pack_data is not None else _read_json_cached(ds_dir / "pending_ai_pack.json")
    radar_obj = radar_data if radar_data is not None else _read_json_cached(ds_dir / "limit_up_radar_latest.json")
    ml_obj = mainline_data if mainline_data is not None else _read_json_cached(ds_dir / "mainline_top15_top10_latest.json")

    stock_name = resolve_stock_chinese_name(
        norm_sym,
        settings,
        name_hints=name_hints,
        top_data=top_obj,
        mainline_data=ml_obj,
        radar_data=radar_obj,
        pack_data=pack_obj,
    )

    cache = DailyLocalCache(settings.cache_dir)
    fallback_adata = ADataClient(cache=cache, min_interval_sec=settings.adata_min_interval_sec)
    hc_client = adata_client if hasattr(adata_client, "get_hot_concepts_as_of") else fallback_adata
    fs_client = adata_client if hasattr(adata_client, "get_float_shares_as_of") else fallback_adata
    mf_client = adata_client if hasattr(adata_client, "get_money_flow_as_of") else fallback_adata

    # 1. 同日主线概念映射（仅读 eff_date 本地缓存，缺失时仅校验同日 mainline_top15_top10_latest.json）
    hot_concepts: List[str] = []
    if eff_date:
        try:
            hc_map, hc_meta = hc_client.get_hot_concepts_as_of(
                as_of_date=eff_date,
                top_n=15,
                offline=True,
            )
            if not hc_meta.get("concept_fallback", True):
                hot_concepts = [str(c) for c in (hc_map.get(norm_sym) or []) if str(c).strip()]
            elif str(ml_obj.get("as_of_date") or "").strip()[:10] == eff_date:
                matched_records = [
                    rec
                    for rec in (ml_obj.get("flat_records") or [])
                    if isinstance(rec, Mapping) and str(rec.get("symbol") or "").strip() == norm_sym
                ]
                matched_records.sort(key=lambda r: int(r.get("concept_rank") or 999))
                seen: set[str] = set()
                for rec in matched_records:
                    cname = str(rec.get("concept_name") or "").strip()
                    if cname and cname not in seen:
                        seen.add(cname)
                        hot_concepts.append(cname)
        except Exception as exc:
            logger.debug("解析 %s 主线概念缓存失败（安全降级为空）: %s", norm_sym, exc)

    # 2. 同日同花顺热股/飙升信号（仅读 eff_date 本地缓存）
    hot_signal: Dict[str, Any] | None = None
    if eff_date:
        try:
            hs_cached = cache.get_json("fuyao", "hot_stock_signals", cache_date=eff_date)
            if isinstance(hs_cached, dict) and isinstance(hs_cached.get("signals"), dict):
                sig = hs_cached["signals"].get(norm_sym)
                if isinstance(sig, dict):
                    hot_signal = dict(sig)
            if hot_signal is None:
                hot_signal = _extract_same_day_hot_signal_from_files(norm_sym, eff_date, radar_obj, top_obj)
        except Exception as exc:
            logger.debug("解析 %s 热榜信号缓存失败（安全降级为空）: %s", norm_sym, exc)

    # 3. 流通股本（仅在单股 K 线缺换手率时离线读取本地静态/按日缓存）
    float_shares: float | None = None
    if eff_date and _needs_float_shares(daily_df):
        try:
            fs_map = fs_client.get_float_shares_as_of([norm_sym], as_of_date=eff_date, offline=True)
            fs_val = fs_map.get(norm_sym)
            if fs_val is not None and float(fs_val) > 0.0:
                float_shares = float(fs_val)
        except Exception as exc:
            logger.debug("解析 %s 流通股本缓存失败（安全降级为空）: %s", norm_sym, exc)

    # 4. 同日近 3 日主力资金流（严格离线只读本地按日缓存，无缓存保持 0.0）
    main_net_inflow_3d = 0.0
    main_net_inflow_daily_3d: List[float] = []
    if eff_date:
        try:
            mf_map, mf_meta = mf_client.get_money_flow_as_of(
                [norm_sym],
                as_of_date=eff_date,
                lookback_days=3,
                offline=True,
            )
            if norm_sym in mf_map:
                main_net_inflow_3d = float(mf_map[norm_sym] or 0.0)
                raw_series = (mf_meta.get("daily_series") or {}).get(norm_sym)
                if isinstance(raw_series, list):
                    main_net_inflow_daily_3d = [float(x) for x in raw_series]
            elif str(pack_obj.get("as_of_date") or "").strip()[:10] == eff_date:
                for it in pack_obj.get("items") or []:
                    if isinstance(it, Mapping) and str(it.get("symbol") or "").strip() == norm_sym:
                        if it.get("main_net_inflow_3d") is not None:
                            main_net_inflow_3d = float(it.get("main_net_inflow_3d") or 0.0)
                        if isinstance(it.get("main_net_inflow_daily_3d"), list):
                            main_net_inflow_daily_3d = [float(x) for x in it["main_net_inflow_daily_3d"]]
                        break
        except Exception as exc:
            logger.debug("解析 %s 主力资金流缓存失败（安全降级为 0）: %s", norm_sym, exc)

    # 5. 全市场横截面真实 RPS5 / RPS20 / RPS60
    try:
        rps_info = parquet_store.compute_single_stock_cross_section_rps(
            norm_sym,
            as_of_date=eff_date or None,
            daily_df=daily_df,
        )
    except Exception as exc:
        logger.debug("计算 %s 全市场横截面 RPS 失败（降级为 50.0）: %s", norm_sym, exc)
        rps_info = {"rps_5": 50.0, "rps_20": 50.0, "rps_60": 50.0, "cross_section_size": 0}

    return SingleStockMarketContext(
        symbol=norm_sym,
        as_of_date=eff_date,
        stock_name=stock_name,
        hot_concepts=hot_concepts,
        hot_signal=hot_signal,
        float_shares=float_shares,
        main_net_inflow_3d=main_net_inflow_3d,
        main_net_inflow_daily_3d=main_net_inflow_daily_3d,
        cross_section_rps=rps_info,
    )


@dataclass
class SingleStockFactorEval:
    """补全全市场上下文后的单只股票四维因子评估与 V2 门控结论。"""

    context: SingleStockMarketContext
    eval_result: StrategyEvalResult
    factors_dict: Dict[str, Any]
    v2_trend_qualified: bool
    v2_reject_reasons: List[str]
    position_plan: PositionPlan


def evaluate_single_stock_factors_with_context(
    symbol: str,
    daily_df: pd.DataFrame,
    *,
    settings: AppSettings,
    parquet_store: ParquetDuckDBStore,
    as_of_date: str | None = None,
    adata_client: ADataClient | None = None,
    name_hints: Sequence[Any] = (),
    top_data: Mapping[str, Any] | None = None,
    mainline_data: Mapping[str, Any] | None = None,
    radar_data: Mapping[str, Any] | None = None,
    pack_data: Mapping[str, Any] | None = None,
    scoring_mode: str | None = None,
) -> SingleStockFactorEval:
    """
    统一单股/少量股票的完整量化因子与 V2 门控入口：
    先零外网解析全市场横截面 RPS、主线概念、热榜信号与流通股本，再调用确定性评估引擎。
    """
    norm_sym = normalize_symbol(symbol)
    eff_mode = str(scoring_mode or settings.strategy_version or "v2_trend").strip().lower()
    ctx = resolve_single_stock_context(
        norm_sym,
        settings=settings,
        parquet_store=parquet_store,
        daily_df=daily_df,
        as_of_date=as_of_date,
        adata_client=adata_client,
        name_hints=name_hints,
        top_data=top_data,
        mainline_data=mainline_data,
        radar_data=radar_data,
        pack_data=pack_data,
    )
    fac = evaluate_stock_factors(
        symbol=norm_sym,
        dts=daily_df["dt"].to_numpy(),
        opens=daily_df["open"].to_numpy(),
        highs=daily_df["high"].to_numpy(),
        lows=daily_df["low"].to_numpy(),
        closes=daily_df["close"].to_numpy(),
        volumes=daily_df["volume"].to_numpy(),
        amounts=daily_df["amount"].to_numpy() if "amount" in daily_df.columns else None,
        turnover_rates=daily_df["turnover_rate"].to_numpy() if "turnover_rate" in daily_df.columns else None,
        hot_concepts=ctx.hot_concepts or None,
        main_net_inflow_3d=ctx.main_net_inflow_3d,
        float_shares=ctx.float_shares,
        hot_signal=ctx.hot_signal,
        cross_section_rps=ctx.cross_section_rps,
        risk_cfg=settings.small_cap_risk,
        scoring_mode=eff_mode,
    )
    fac_dict = fac.to_dict()
    bcfg = BaseFilterConfig.from_settings(settings)
    cs_size = int(ctx.cross_section_rps.get("cross_section_size") or 0)
    v2_qualified, v2_reject_reasons = evaluate_v2_trend_gate(
        fac_dict,
        bcfg,
        check_cross_section_rps=(cs_size >= int(bcfg.v2_min_cross_section_size)),
    )
    pos_plan = fac.position_plan or calculate_single_stock_position(fac.latest_close, settings.small_cap_risk)
    return SingleStockFactorEval(
        context=ctx,
        eval_result=fac,
        factors_dict=fac_dict,
        v2_trend_qualified=v2_qualified,
        v2_reject_reasons=v2_reject_reasons,
        position_plan=pos_plan,
    )
