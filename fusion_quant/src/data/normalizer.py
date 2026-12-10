"""K 线数据契约清洗与强校验模块（严格对齐 PLAN.md 与 czsc==1.0.2 要求）。"""

from __future__ import annotations

import logging
import re
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 全系统唯一标准 8 列 K 线契约（喂给 czsc 时严格使用此 8 列）
STANDARD_KLINE_COLUMNS = [
    "symbol",
    "dt",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
]

# Parquet 存储扩展列（在 8 列契约基础上顺手保留换手率，供 210 日 CYQ 筹码分布使用）
STORAGE_KLINE_COLUMNS = [
    *STANDARD_KLINE_COLUMNS,
    "turnover_rate",
]

VALID_ADJUST_MODES = {"qfq", "hfq", "none"}

# 常见多源列名映射至标准列名
_COLUMN_ALIAS_MAP: Dict[str, str] = {
    "symbol": "symbol",
    "code": "symbol",
    "ts_code": "symbol",
    "thscode": "symbol",
    "stock_code": "symbol",
    "股票代码": "symbol",
    "dt": "dt",
    "date": "dt",
    "time": "dt",
    "trade_date": "dt",
    "datetime": "dt",
    "timestamp": "dt",
    "日期": "dt",
    "时间": "dt",
    "交易日期": "dt",
    "open": "open",
    "open_price": "open",
    "开盘": "open",
    "开盘价": "open",
    "high": "high",
    "high_price": "high",
    "最高": "high",
    "最高价": "high",
    "low": "low",
    "low_price": "low",
    "最低": "low",
    "最低价": "low",
    "close": "close",
    "close_price": "close",
    "收盘": "close",
    "收盘价": "close",
    "volume": "volume",
    "vol": "volume",
    "成交量": "volume",
    "amount": "amount",
    "turnover": "amount",
    "成交额": "amount",
    "turnover_rate": "turnover_rate",
    "turn": "turnover_rate",
    "turnover_ratio": "turnover_rate",
    "换手率": "turnover_rate",
}

_SYMBOL_DIGITS_RE = re.compile(r"(\d{6})")


def normalize_symbol(code: str) -> str:
    """将任意 A 股代码格式标准化为 600519.SH / 000001.SZ / 430047.BJ。"""
    raw = str(code or "").strip().upper()
    if not raw:
        raise ValueError("股票代码不能为空")

    prefix_match = re.match(r"^(SH|SZ|BJ)[._-]?(\d{6})$", raw)
    if prefix_match:
        ex, digits = prefix_match.group(1), prefix_match.group(2)
        return f"{digits}.{ex}"

    suffix_match = re.match(r"^(\d{6})[._-](SH|SZ|BJ)$", raw)
    if suffix_match:
        digits, ex = suffix_match.group(1), suffix_match.group(2)
        return f"{digits}.{ex}"

    digits_match = _SYMBOL_DIGITS_RE.search(raw)
    if not digits_match:
        raise ValueError(f"无法识别的股票代码格式: {code}")
    digits = digits_match.group(1)
    if digits.startswith(("60", "68", "90")):
        return f"{digits}.SH"
    if digits.startswith(("00", "30", "20")):
        return f"{digits}.SZ"
    if digits.startswith(("4", "8", "92")):
        return f"{digits}.BJ"
    raise ValueError(f"无法根据代码号段推断交易所: {code}")


def to_plain_code(symbol: str) -> str:
    """将标准代码转为 6 位纯数字代码（适配 AkShare / adata）。"""
    return normalize_symbol(symbol).split(".", 1)[0]


def to_baostock_code(symbol: str) -> str:
    """将标准代码转为 Baostock 格式（如 sh.600519 / sz.000001）。"""
    digits, ex = normalize_symbol(symbol).split(".", 1)
    return f"{ex.lower()}.{digits}"


def empty_kline_df(include_turnover_rate: bool = False) -> pd.DataFrame:
    """构造空的标准 K 线 DataFrame，保证列类型一致。"""
    data = {
        "symbol": pd.Series(dtype="object"),
        "dt": pd.Series(dtype="datetime64[ns]"),
        "open": pd.Series(dtype="float64"),
        "high": pd.Series(dtype="float64"),
        "low": pd.Series(dtype="float64"),
        "close": pd.Series(dtype="float64"),
        "volume": pd.Series(dtype="float64"),
        "amount": pd.Series(dtype="float64"),
    }
    if include_turnover_rate:
        data["turnover_rate"] = pd.Series(dtype="float64")
    return pd.DataFrame(data)


def _to_tz_naive_datetime(series: pd.Series) -> pd.Series:
    """将任意时间列强制转为无时区（tz-naive）datetime64[ns]，满足 czsc 强校验。"""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).astype("datetime64[ns]")

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series.astype("datetime64[ns]")

    # 处理 Baostock 分钟级 17 位紧凑时间戳（如 20261127103000000）
    if series.dtype == "object":
        sample = series.dropna().astype(str).head(5).tolist()
        if sample and all(len(s) == 17 and s.isdigit() for s in sample):
            parsed = pd.to_datetime(series.astype(str).str.slice(0, 14), format="%Y%m%d%H%M%S", errors="coerce")
            return parsed.astype("datetime64[ns]")

    try:
        parsed = pd.to_datetime(series, errors="coerce")
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            return parsed.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).astype("datetime64[ns]")
        return parsed.astype("datetime64[ns]")
    except (TypeError, ValueError):
        parsed_utc = pd.to_datetime(series, errors="coerce", utc=True)
        return parsed_utc.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).astype("datetime64[ns]")


def normalize_kline_df(
    df: pd.DataFrame,
    symbol: str | None = None,
    adjust: str = "qfq",
    strict: bool = False,
    include_turnover_rate: bool = False,
) -> pd.DataFrame:
    """
    将任意行情源返回的原始 DataFrame 清洗为标准前复权 K 线契约格式。

    规则：
    1. 核心列名：["symbol", "dt", "open", "high", "low", "close", "volume", "amount"]；
       若 include_turnover_rate=True，额外保留换手率列 turnover_rate（单位 %，非负）；
    2. dt 强制转为无时区（tz-naive）datetime64[ns]；
    3. 严禁 open/high/low/close/volume 含 NaN、Inf 或非正值，严禁 high < low；
    4. 按 (symbol, dt) 升序去重，保留最后一条记录。
    """
    if adjust not in VALID_ADJUST_MODES:
        raise ValueError(f"不支持的复权口径: {adjust}，允许值: {sorted(VALID_ADJUST_MODES)}")

    target_cols: List[str] = STORAGE_KLINE_COLUMNS if include_turnover_rate else STANDARD_KLINE_COLUMNS
    if df is None or df.empty:
        return empty_kline_df(include_turnover_rate=include_turnover_rate)

    work = df.copy()
    occupied_targets: set[str] = set()
    rename_map: Dict[str, str] = {}
    # 优先绑定精确标准列名（如已有 amount 时防止 turnover 等别名覆盖或制造重复列名）
    for col in work.columns:
        key = str(col).strip()
        mapped = _COLUMN_ALIAS_MAP.get(key) or _COLUMN_ALIAS_MAP.get(key.lower())
        if mapped and key.lower() == mapped:
            occupied_targets.add(mapped)
            if col != mapped:
                rename_map[col] = mapped
    for col in work.columns:
        if col in rename_map:
            continue
        key = str(col).strip()
        mapped = _COLUMN_ALIAS_MAP.get(key) or _COLUMN_ALIAS_MAP.get(key.lower())
        if mapped and mapped not in occupied_targets:
            occupied_targets.add(mapped)
            rename_map[col] = mapped
    work = work.rename(columns=rename_map)

    if "symbol" not in work.columns:
        if not symbol:
            raise ValueError("输入数据缺少 symbol 列且未指定 symbol 参数")
        work["symbol"] = normalize_symbol(symbol)
    else:
        work["symbol"] = work["symbol"].astype(str).map(normalize_symbol)

    if "amount" not in work.columns:
        work["amount"] = 0.0
    if include_turnover_rate and "turnover_rate" not in work.columns:
        work["turnover_rate"] = 0.0

    missing_required = [c for c in ("dt", "open", "high", "low", "close", "volume") if c not in work.columns]
    if missing_required:
        raise ValueError(f"原始 K 线缺少必要列: {missing_required}")

    work = work[target_cols].copy()
    work["dt"] = _to_tz_naive_datetime(work["dt"])

    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    if include_turnover_rate:
        numeric_cols.append("turnover_rate")

    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")
        work.loc[~np.isfinite(work[col]), col] = np.nan

    if not strict:
        work["amount"] = work["amount"].fillna(0.0).clip(lower=0.0)
        if include_turnover_rate:
            work["turnover_rate"] = work["turnover_rate"].fillna(0.0).clip(lower=0.0)
    elif include_turnover_rate:
        work["turnover_rate"] = work["turnover_rate"].fillna(0.0)

    valid_mask = (
        work["dt"].notna()
        & work["open"].notna()
        & work["high"].notna()
        & work["low"].notna()
        & work["close"].notna()
        & work["volume"].notna()
        & work["amount"].notna()
        & (work["open"] > 0.0)
        & (work["high"] > 0.0)
        & (work["low"] > 0.0)
        & (work["close"] > 0.0)
        & (work["volume"] > 0.0)
        & (work["amount"] >= 0.0)
        & (work["high"] >= work["low"])
        & (work["high"] >= work[["open", "close"]].max(axis=1))
        & (work["low"] <= work[["open", "close"]].min(axis=1))
    )
    if include_turnover_rate:
        valid_mask = valid_mask & work["turnover_rate"].notna() & (work["turnover_rate"] >= 0.0)

    invalid_cnt = int((~valid_mask).sum())
    if invalid_cnt > 0:
        if strict:
            raise ValueError(f"检测到 {invalid_cnt} 条异常 K 线记录（含 NaN、非正 OHLCV 或非法高低价）")
        logger.warning(
            "清洗剔除 %d 条异常/停牌 K 线记录（symbol=%s）",
            invalid_cnt,
            symbol or "batch",
        )
        work = work.loc[valid_mask].copy()

    if work.empty:
        return empty_kline_df(include_turnover_rate=include_turnover_rate)

    work = (
        work.sort_values(["symbol", "dt"], ascending=True)
        .drop_duplicates(subset=["symbol", "dt"], keep="last")
        .reset_index(drop=True)
    )
    work.attrs["adjust"] = adjust
    return work[target_cols]


def validate_kline_df(df: pd.DataFrame, allow_turnover_rate: bool = True) -> None:
    """对已清洗的 K 线 DataFrame 执行落盘前/喂给 czsc 前的强契约断言。"""
    cols = list(df.columns)
    allowed_schemas = [STANDARD_KLINE_COLUMNS]
    if allow_turnover_rate:
        allowed_schemas.append(STORAGE_KLINE_COLUMNS)
    if cols not in allowed_schemas:
        raise ValueError(f"列名不符合契约，期望 {allowed_schemas}，实际 {cols}")
    if df.empty:
        return
    if not pd.api.types.is_datetime64_any_dtype(df["dt"].dtype):
        raise ValueError("dt 列必须为 datetime64 类型")
    if df["dt"].dt.tz is not None:
        raise ValueError("dt 列必须为无时区（tz-naive）时间戳")
    if df[cols].isna().any().any():
        raise ValueError("K 线数据包含 NaN 值")
    for col in ("open", "high", "low", "close", "volume"):
        if (df[col] <= 0).any():
            raise ValueError(f"{col} 列包含非正异常值")
    if (df["amount"] < 0).any():
        raise ValueError("amount 列包含负值")
    if "turnover_rate" in cols and (df["turnover_rate"] < 0).any():
        raise ValueError("turnover_rate 列包含负值")
    if (df["high"] < df["low"]).any():
        raise ValueError("存在 high < low 的非法 K 线")
    if df.duplicated(subset=["symbol", "dt"]).any():
        raise ValueError("存在重复的 (symbol, dt) 记录")


def to_czsc_kline_df(df: pd.DataFrame) -> pd.DataFrame:
    """剥离扩展列并严格输出符合 czsc 输入契约的 8 列 DataFrame。"""
    if df is None or df.empty:
        return empty_kline_df(include_turnover_rate=False)
    out = df[STANDARD_KLINE_COLUMNS].copy()
    validate_kline_df(out, allow_turnover_rate=False)
    return out
