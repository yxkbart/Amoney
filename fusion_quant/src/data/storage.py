"""零运维本地存储层：Parquet 按年分区 + DuckDB 查询引擎 + SQLite 业务元数据仓。"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd

from .normalizer import (
    STANDARD_KLINE_COLUMNS,
    STORAGE_KLINE_COLUMNS,
    empty_kline_df,
    normalize_symbol,
    validate_kline_df,
)

TZ_SH = timezone(timedelta(hours=8))


def _atomic_replace(src: Path, dst: Path, retries: int = 3) -> None:
    """在 Windows 下带短暂重试的原子文件替换，规避瞬时句柄占用。"""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.1 * (attempt + 1))


class ParquetDuckDBStore:
    """
    基于按年分区 Parquet + DuckDB 内存查询的零运维行情仓储。

    写入约束：
    - 严禁按单股生成小文件或单股重复重写大文件；
    - 统一在内存中批量按年份分组合并、按 (symbol, dt) 去重、原子写回 year=YYYY/data.parquet；
    - 支持按 symbol 整股刷新覆盖（应对除权除息导致历史前复权序列变动）。
    """

    def __init__(self, daily_bars_dir: str | Path) -> None:
        self.daily_bars_dir = Path(daily_bars_dir)
        self.daily_bars_dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._rps_cache_lock = threading.Lock()
        self._rps_cache: Dict[str, Tuple[Tuple[Tuple[str, int, int], ...], pd.DataFrame]] = {}

    def _year_file(self, year: int) -> Path:
        folder = self.daily_bars_dir / f"year={year}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / "data.parquet"

    def _list_partition_files(self) -> List[Path]:
        if not self.daily_bars_dir.exists():
            return []
        return sorted(self.daily_bars_dir.glob("year=*/data.parquet"))

    def _parquet_glob_expr(self) -> str:
        """返回 DuckDB 兼容的正斜杠 glob 路径表达式。"""
        return (self.daily_bars_dir / "year=*" / "data.parquet").as_posix()

    def _ensure_storage_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """确保写盘 DataFrame 包含完整 9 列（核心 8 列 + turnover_rate，缺换手率时补 0.0）。"""
        if df.empty:
            return empty_kline_df(include_turnover_rate=True)
        out = df.copy()
        if "turnover_rate" not in out.columns:
            out["turnover_rate"] = 0.0
        out["turnover_rate"] = pd.to_numeric(out["turnover_rate"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float64")
        return out[STORAGE_KLINE_COLUMNS]

    def _write_year_partition(self, year: int, df: pd.DataFrame) -> Path | None:
        """将单个年份分区原子写盘；若该分区变空则清理文件。"""
        target = self._year_file(year)
        if df.empty:
            if target.exists():
                target.unlink()
            return None
        clean = (
            self._ensure_storage_columns(df)
            .sort_values(["symbol", "dt"], ascending=True)
            .drop_duplicates(subset=["symbol", "dt"], keep="last")
            .reset_index(drop=True)
        )
        validate_kline_df(clean, allow_turnover_rate=True)
        tmp = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        clean.to_parquet(tmp, index=False, engine="pyarrow", compression="snappy")
        _atomic_replace(tmp, target)
        return target

    def upsert_daily_bars(
        self,
        batch_df: pd.DataFrame,
        replace_symbols: Iterable[str] | None = None,
    ) -> Dict[str, Any]:
        """
        批量按年份合并写入日线行情至 Parquet 分区。

        参数：
            batch_df: 已通过 normalizer 清洗的标准批量 K 线表（8 列或含 turnover_rate 的 9 列）。
            replace_symbols: 可选，需要进行整股历史覆盖的股票列表（例如除权后重刷前复权）。
        """
        replace_set = {normalize_symbol(s) for s in (replace_symbols or [])}
        if batch_df is None or batch_df.empty:
            if not replace_set:
                return {"written_rows": 0, "touched_years": [], "replaced_symbols": []}
            work = empty_kline_df(include_turnover_rate=True)
        else:
            validate_kline_df(batch_df, allow_turnover_rate=True)
            work = self._ensure_storage_columns(batch_df)

        # 按年切分新数据
        new_by_year: Dict[int, pd.DataFrame] = {}
        if not work.empty:
            years = work["dt"].dt.year
            for yr, grp in work.groupby(years, sort=True):
                new_by_year[int(yr)] = grp.reset_index(drop=True)

        # 若指定了整股替换，需遍历所有现有年份分区以防旧残留
        existing_years: set[int] = set()
        for p in self._list_partition_files():
            yr_str = p.parent.name.replace("year=", "")
            if yr_str.isdigit():
                existing_years.add(int(yr_str))

        target_years = sorted(set(new_by_year.keys()) | (existing_years if replace_set else set()))
        touched_years: List[int] = []
        total_written_rows = 0

        with self._write_lock:
            for yr in target_years:
                part_path = self.daily_bars_dir / f"year={yr}" / "data.parquet"
                incoming = new_by_year.get(yr, empty_kline_df(include_turnover_rate=True))

                if part_path.exists():
                    existing = self._ensure_storage_columns(pd.read_parquet(part_path))
                    if replace_set and not existing.empty:
                        existing = existing.loc[~existing["symbol"].isin(replace_set)].copy()
                    if incoming.empty and len(existing) == 0 and not part_path.exists():
                        continue
                    merged = pd.concat([existing, incoming], ignore_index=True) if not incoming.empty else existing
                else:
                    if incoming.empty:
                        continue
                    merged = incoming

                written_path = self._write_year_partition(yr, merged)
                touched_years.append(yr)
                if written_path is not None:
                    total_written_rows += len(incoming)

        return {
            "written_rows": int(total_written_rows),
            "touched_years": touched_years,
            "replaced_symbols": sorted(replace_set),
        }

    def refresh_symbols_full(self, batch_df: pd.DataFrame, symbols: Iterable[str]) -> Dict[str, Any]:
        """按 symbol 执行整股前复权历史覆盖刷新（应对分红送转除权）。"""
        sym_list = [normalize_symbol(s) for s in symbols]
        return self.upsert_daily_bars(batch_df, replace_symbols=sym_list)

    def query_daily_bars(
        self,
        symbols: Sequence[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        as_of_date: str | None = None,
        include_turnover_rate: bool = False,
    ) -> pd.DataFrame:
        """
        使用 DuckDB 直接查询分区 Parquet 日线数据。

        支持 `as_of_date` 硬截断（dt <= as_of_date），严格防止回测未来函数泄漏。
        默认返回严格 8 列契约；传入 include_turnover_rate=True 时返回 9 列（向下兼容旧 8 列分区）。
        """
        if not self._list_partition_files():
            return empty_kline_df(include_turnover_rate=include_turnover_rate)

        clauses: List[str] = []
        params: List[Any] = []
        post_filter_set: set[str] | None = None

        if symbols:
            norm_syms = [normalize_symbol(s) for s in symbols]
            if len(norm_syms) <= 500:
                placeholders = ", ".join(["?"] * len(norm_syms))
                clauses.append(f"symbol IN ({placeholders})")
                params.extend(norm_syms)
            else:
                # 全市场大规模代码查询避免拼接数千个绑定参数，查出后再做内存集合过滤
                post_filter_set = set(norm_syms)

        if start_date:
            clauses.append("dt >= CAST(? AS TIMESTAMP)")
            params.append(start_date)

        effective_end = end_date
        if as_of_date:
            effective_end = min(effective_end, as_of_date) if effective_end else as_of_date
        if effective_end:
            clauses.append("dt <= CAST(? AS TIMESTAMP)")
            params.append(f"{effective_end} 23:59:59" if len(effective_end) == 10 else effective_end)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        # 使用 union_by_name=true 兼容新旧 8 列 / 9 列混存分区
        select_cols = "symbol, dt, open, high, low, close, volume, amount"
        if include_turnover_rate:
            select_cols = f"{select_cols}, *"
        sql = f"""
            SELECT *
            FROM read_parquet('{self._parquet_glob_expr()}', union_by_name=true)
            {where_sql}
            ORDER BY symbol ASC, dt ASC
        """
        con = duckdb.connect(database=":memory:")
        try:
            df = con.execute(sql, params).df()
        finally:
            con.close()

        if df.empty:
            return empty_kline_df(include_turnover_rate=include_turnover_rate)
        if post_filter_set is not None:
            df = df.loc[df["symbol"].isin(post_filter_set)].reset_index(drop=True)
            if df.empty:
                return empty_kline_df(include_turnover_rate=include_turnover_rate)
        df["dt"] = pd.to_datetime(df["dt"]).dt.tz_localize(None) if getattr(df["dt"].dt, "tz", None) else pd.to_datetime(df["dt"])
        if include_turnover_rate:
            if "turnover_rate" not in df.columns:
                df["turnover_rate"] = 0.0
            df["turnover_rate"] = pd.to_numeric(df["turnover_rate"], errors="coerce").fillna(0.0).clip(lower=0.0).astype("float64")
            return df[STORAGE_KLINE_COLUMNS]
        return df[STANDARD_KLINE_COLUMNS]

    def get_latest_dates(self, symbols: Sequence[str] | None = None) -> Dict[str, str]:
        """用 DuckDB 批量查询每只股票在本地 Parquet 中的最新日期（YYYY-MM-DD）。"""
        if not self._list_partition_files():
            return {}

        clauses: List[str] = []
        params: List[Any] = []
        post_filter_set: set[str] | None = None
        if symbols:
            norm_syms = [normalize_symbol(s) for s in symbols]
            if len(norm_syms) <= 500:
                placeholders = ", ".join(["?"] * len(norm_syms))
                clauses.append(f"symbol IN ({placeholders})")
                params.extend(norm_syms)
            else:
                post_filter_set = set(norm_syms)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT symbol, strftime(MAX(dt), '%Y-%m-%d') AS max_dt
            FROM read_parquet('{self._parquet_glob_expr()}', union_by_name=true)
            {where_sql}
            GROUP BY symbol
        """
        con = duckdb.connect(database=":memory:")
        try:
            rows = con.execute(sql, params).fetchall()
        finally:
            con.close()
        result = {str(sym): str(max_dt) for sym, max_dt in rows if sym and max_dt}
        if post_filter_set is not None:
            return {k: v for k, v in result.items() if k in post_filter_set}
        return result

    def get_earliest_dates(self, symbols: Sequence[str] | None = None) -> Dict[str, str]:
        """用 DuckDB 批量查询每只股票在本地 Parquet 中的最早日期（YYYY-MM-DD），防止全量重刷截断早年历史。"""
        if not self._list_partition_files():
            return {}

        clauses: List[str] = []
        params: List[Any] = []
        post_filter_set: set[str] | None = None
        if symbols:
            norm_syms = [normalize_symbol(s) for s in symbols]
            if len(norm_syms) <= 500:
                placeholders = ", ".join(["?"] * len(norm_syms))
                clauses.append(f"symbol IN ({placeholders})")
                params.extend(norm_syms)
            else:
                post_filter_set = set(norm_syms)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT symbol, strftime(MIN(dt), '%Y-%m-%d') AS min_dt
            FROM read_parquet('{self._parquet_glob_expr()}', union_by_name=true)
            {where_sql}
            GROUP BY symbol
        """
        con = duckdb.connect(database=":memory:")
        try:
            rows = con.execute(sql, params).fetchall()
        finally:
            con.close()
        result = {str(sym): str(min_dt) for sym, min_dt in rows if sym and min_dt}
        if post_filter_set is not None:
            return {k: v for k, v in result.items() if k in post_filter_set}
        return result

    def get_storage_summary(self) -> Dict[str, Any]:
        """汇总本地 Parquet 行情仓规模与日期覆盖情况。"""
        files = self._list_partition_files()
        if not files:
            return {
                "partition_count": 0,
                "partitions": [],
                "total_rows": 0,
                "symbol_count": 0,
                "min_date": None,
                "max_date": None,
                "total_size_kb": 0.0,
            }

        sql = f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT symbol) AS symbol_count,
                strftime(MIN(dt), '%Y-%m-%d') AS min_date,
                strftime(MAX(dt), '%Y-%m-%d') AS max_date
            FROM read_parquet('{self._parquet_glob_expr()}', union_by_name=true)
        """
        con = duckdb.connect(database=":memory:")
        try:
            row = con.execute(sql).fetchone()
        finally:
            con.close()

        total_bytes = sum(p.stat().st_size for p in files)
        return {
            "partition_count": len(files),
            "partitions": [p.parent.name for p in files],
            "total_rows": int(row[0] or 0) if row else 0,
            "symbol_count": int(row[1] or 0) if row else 0,
            "min_date": str(row[2]) if row and row[2] else None,
            "max_date": str(row[3]) if row and row[3] else None,
            "total_size_kb": round(total_bytes / 1024.0, 2),
        }

    def _partition_fingerprint(self) -> Tuple[Tuple[str, int, int], ...]:
        """生成分区文件列表的轻量指纹（文件名、修改时间、字节数），用于跨股缓存失效判定。"""
        fp: List[Tuple[str, int, int]] = []
        for p in self._list_partition_files():
            try:
                st = p.stat()
                fp.append((p.parent.name, int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                continue
        return tuple(fp)

    def get_cross_section_returns(self, as_of_date: str | None = None) -> pd.DataFrame:
        """
        轻量计算并缓存全市场截至 as_of_date 的 5/20/60 日收益率截面表（仅扫描 symbol/dt/close）。
        缓存与本地 Parquet 分区文件指纹绑定，写盘后自动失效重算。
        """
        files = self._list_partition_files()
        if not files:
            return pd.DataFrame(columns=["ret_5d", "ret_20d", "ret_60d"]).rename_axis("symbol")

        cutoff_key = (as_of_date or "").strip()[:10] or "__latest__"
        fp = self._partition_fingerprint()
        with self._rps_cache_lock:
            cached = self._rps_cache.get(cutoff_key)
            if cached is not None and cached[0] == fp:
                return cached[1]

        where_clause = ""
        params: List[Any] = []
        if cutoff_key != "__latest__":
            where_clause = "WHERE dt <= CAST(? AS TIMESTAMP)"
            params.append(f"{cutoff_key} 23:59:59")

        sql = f"""
            WITH ranked AS (
                SELECT
                    symbol,
                    close,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY dt DESC) AS rn_desc,
                    COUNT(*) OVER (PARTITION BY symbol) AS cnt
                FROM read_parquet('{self._parquet_glob_expr()}', union_by_name=true)
                {where_clause}
            ),
            picked AS (
                SELECT
                    symbol,
                    MAX(cnt) AS n,
                    MAX(CASE WHEN rn_desc = 1 THEN close END) AS c_last,
                    MAX(CASE WHEN rn_desc = LEAST(cnt, 6) THEN close END) AS c_5,
                    MAX(CASE WHEN rn_desc = LEAST(cnt, 21) THEN close END) AS c_20,
                    MAX(CASE WHEN rn_desc = LEAST(cnt, 61) THEN close END) AS c_60
                FROM ranked
                WHERE rn_desc <= 61
                GROUP BY symbol
            )
            SELECT symbol, c_last, c_5, c_20, c_60
            FROM picked
            WHERE n >= 2 AND c_last IS NOT NULL AND c_5 IS NOT NULL AND c_20 IS NOT NULL AND c_60 IS NOT NULL
        """
        con = duckdb.connect(database=":memory:")
        try:
            df = con.execute(sql, params).df()
        finally:
            con.close()

        if df.empty:
            out = pd.DataFrame(columns=["ret_5d", "ret_20d", "ret_60d"]).rename_axis("symbol")
        else:
            c_last = pd.to_numeric(df["c_last"], errors="coerce")
            c_5 = pd.to_numeric(df["c_5"], errors="coerce").clip(lower=1e-9)
            c_20 = pd.to_numeric(df["c_20"], errors="coerce").clip(lower=1e-9)
            c_60 = pd.to_numeric(df["c_60"], errors="coerce").clip(lower=1e-9)
            out = pd.DataFrame(
                {
                    "symbol": df["symbol"].astype(str),
                    "ret_5d": ((c_last - c_5) / c_5).round(6),
                    "ret_20d": ((c_last - c_20) / c_20).round(6),
                    "ret_60d": ((c_last - c_60) / c_60).round(6),
                }
            ).dropna().set_index("symbol")

        with self._rps_cache_lock:
            if len(self._rps_cache) >= 8:
                # 仅保留最近 7 个日期缓存，防止长驻服务内存膨胀
                oldest_key = next(iter(self._rps_cache))
                self._rps_cache.pop(oldest_key, None)
            self._rps_cache[cutoff_key] = (fp, out)
        return out

    def compute_single_stock_cross_section_rps(
        self,
        symbol: str,
        as_of_date: str | None = None,
        daily_df: pd.DataFrame | None = None,
    ) -> Dict[str, Any]:
        """
        计算单只股票在全市场截至 as_of_date 横截面中的真实 RPS5 / RPS20 / RPS60（0~100 百分位）。
        若提供单股最新 daily_df（如盘中刚刷新），则以其最新收益率覆写该股截面值后精确求分位。
        当横截面有效标的数 <= 1 时兜底返回 50.0。
        """
        norm_sym = normalize_symbol(symbol)
        ret_df = self.get_cross_section_returns(as_of_date=as_of_date)

        override_rets: Tuple[float, float, float] | None = None
        if daily_df is not None and not daily_df.empty and "close" in daily_df.columns:
            work = daily_df
            if "dt" in work.columns:
                dts = pd.to_datetime(work["dt"])
                if getattr(dts.dt, "tz", None):
                    dts = dts.dt.tz_localize(None)
                work = work.assign(_dt=dts)
                if as_of_date:
                    cutoff_ts = pd.Timestamp(f"{str(as_of_date).strip()[:10]} 23:59:59")
                    work = work.loc[work["_dt"] <= cutoff_ts]
                work = work.sort_values("_dt", ascending=True)
            closes = pd.to_numeric(work["close"], errors="coerce").dropna().to_numpy(dtype=np.float64)
            n = len(closes)
            if n >= 2:
                last_c = float(closes[-1])
                c5 = float(closes[-6]) if n >= 6 else float(closes[0])
                c20 = float(closes[-21]) if n >= 21 else float(closes[0])
                c60 = float(closes[-61]) if n >= 61 else float(closes[0])
                override_rets = (
                    round((last_c - c5) / max(c5, 1e-9), 6),
                    round((last_c - c20) / max(c20, 1e-9), 6),
                    round((last_c - c60) / max(c60, 1e-9), 6),
                )

        if ret_df.empty:
            return {"rps_5": 50.0, "rps_20": 50.0, "rps_60": 50.0, "cross_section_size": 1 if override_rets else 0}

        if override_rets is not None:
            r5, r20, r60 = override_rets
            others = ret_df.drop(index=norm_sym, errors="ignore")
            arr5 = np.append(others["ret_5d"].to_numpy(dtype=np.float64), r5)
            arr20 = np.append(others["ret_20d"].to_numpy(dtype=np.float64), r20)
            arr60 = np.append(others["ret_60d"].to_numpy(dtype=np.float64), r60)
        elif norm_sym in ret_df.index:
            row = ret_df.loc[norm_sym]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            r5 = float(row["ret_5d"])
            r20 = float(row["ret_20d"])
            r60 = float(row["ret_60d"])
            arr5 = ret_df["ret_5d"].to_numpy(dtype=np.float64)
            arr20 = ret_df["ret_20d"].to_numpy(dtype=np.float64)
            arr60 = ret_df["ret_60d"].to_numpy(dtype=np.float64)
        else:
            return {"rps_5": 50.0, "rps_20": 50.0, "rps_60": 50.0, "cross_section_size": int(len(ret_df))}

        total = int(len(arr5))
        if total <= 1:
            return {"rps_5": 50.0, "rps_20": 50.0, "rps_60": 50.0, "cross_section_size": total}

        def _pct_rank(arr: np.ndarray, val: float) -> float:
            c_lt = int(np.sum(arr < val))
            c_eq = int(np.sum(arr == val))
            return round((c_lt + (c_eq + 1) / 2.0) / len(arr) * 100.0, 2)

        return {
            "rps_5": _pct_rank(arr5, r5),
            "rps_20": _pct_rank(arr20, r20),
            "rps_60": _pct_rank(arr60, r60),
            "cross_section_size": total,
        }


class AppSQLiteStore:
    """基于本地 SQLite（data_store/app.db）的轻量配置、自选、同步水位与运行日志仓储。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """自动提交并关闭 SQLite 连接，开启 WAL 与忙等超时以保护跨进程并发读写并规避句柄泄漏。"""
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """初始化 Phase 1 核心元数据表。"""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    symbol TEXT PRIMARY KEY,
                    name TEXT DEFAULT '',
                    note TEXT DEFAULT '',
                    added_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_watermarks (
                    symbol TEXT PRIMARY KEY,
                    last_trade_date TEXT NOT NULL,
                    adjust TEXT NOT NULL DEFAULT 'qfq',
                    provider TEXT NOT NULL,
                    full_refreshed_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    total_symbols INTEGER NOT NULL,
                    success_count INTEGER NOT NULL,
                    fail_count INTEGER NOT NULL,
                    elapsed_sec REAL NOT NULL,
                    detail_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def upsert_watchlist(self, items: Sequence[Dict[str, str]]) -> int:
        """批量写入或更新自选股列表。"""
        if not items:
            return 0
        now = datetime.now(TZ_SH).isoformat(timespec="seconds")
        rows = [
            (normalize_symbol(x["symbol"]), x.get("name", ""), x.get("note", ""), now)
            for x in items
            if x.get("symbol")
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO watchlist (symbol, name, note, added_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name=CASE WHEN excluded.name != '' THEN excluded.name ELSE watchlist.name END,
                    note=excluded.note
                """,
                rows,
            )
        return len(rows)

    def delete_watchlist(self, symbol: str) -> bool:
        """删除单只自选股，返回是否实际删除。"""
        norm = normalize_symbol(symbol)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM watchlist WHERE symbol = ?", (norm,))
        return cur.rowcount > 0

    def replace_watchlist(self, items: Sequence[Dict[str, str]]) -> int:
        """原子清空并重写全部自选股列表（按传入顺序写入时间戳便于保序展示）。"""
        base_dt = datetime.now(TZ_SH)
        rows = []
        for idx, x in enumerate(items):
            if not x.get("symbol"):
                continue
            ts = (base_dt + timedelta(seconds=idx)).isoformat(timespec="seconds")
            rows.append((normalize_symbol(x["symbol"]), x.get("name", ""), x.get("note", ""), ts))
        with self._connect() as conn:
            conn.execute("DELETE FROM watchlist")
            if rows:
                conn.executemany(
                    """
                    INSERT INTO watchlist (symbol, name, note, added_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def list_watchlist(self, order_by: str = "symbol") -> List[Dict[str, Any]]:
        """读取自选股列表（默认按代码升序，可选 added_at 保序）。"""
        order_sql = "added_at ASC, symbol ASC" if order_by == "added_at" else "symbol ASC"
        with self._connect() as conn:
            rows = conn.execute(f"SELECT symbol, name, note, added_at FROM watchlist ORDER BY {order_sql}").fetchall()
        return [dict(r) for r in rows]

    def upsert_sync_watermarks(self, records: Sequence[Dict[str, Any]]) -> int:
        """批量更新标的同步水位线。"""
        if not records:
            return 0
        now = datetime.now(TZ_SH).isoformat(timespec="seconds")
        rows = [
            (
                normalize_symbol(r["symbol"]),
                str(r["last_trade_date"]),
                str(r.get("adjust", "qfq")),
                str(r.get("provider", "unknown")),
                r.get("full_refreshed_at"),
                now,
            )
            for r in records
            if r.get("symbol") and r.get("last_trade_date")
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO sync_watermarks (
                    symbol, last_trade_date, adjust, provider, full_refreshed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    last_trade_date=excluded.last_trade_date,
                    adjust=excluded.adjust,
                    provider=excluded.provider,
                    full_refreshed_at=COALESCE(excluded.full_refreshed_at, sync_watermarks.full_refreshed_at),
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def get_sync_watermarks(self, symbols: Sequence[str] | None = None) -> Dict[str, Dict[str, Any]]:
        """批量查询各标的同步水位线及最近写入时间戳（用于识别盘中写入的当日临时 K 线）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT symbol, last_trade_date, adjust, provider, full_refreshed_at, updated_at FROM sync_watermarks"
            ).fetchall()
        out = {str(r["symbol"]): dict(r) for r in rows if r["symbol"]}
        if symbols:
            target_set = {normalize_symbol(s) for s in symbols if str(s or "").strip()}
            return {k: v for k, v in out.items() if k in target_set}
        return out

    def log_sync_run(
        self,
        task_name: str,
        total_symbols: int,
        success_count: int,
        fail_count: int,
        elapsed_sec: float,
        detail: Dict[str, Any] | None = None,
    ) -> int:
        """记录一次同步批次运行日志。"""
        now = datetime.now(TZ_SH).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sync_logs (
                    run_at, task_name, total_symbols, success_count, fail_count, elapsed_sec, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    task_name,
                    int(total_symbols),
                    int(success_count),
                    int(fail_count),
                    round(float(elapsed_sec), 3),
                    json.dumps(detail or {}, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid or 0)

    def list_recent_sync_logs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """查看最近的同步任务日志。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sync_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["detail"] = json.loads(item.pop("detail_json", "{}"))
            out.append(item)
        return out
