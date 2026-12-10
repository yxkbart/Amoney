"""本地复盘看板服务层共享上下文与基础文件/客户端工具。"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from src.ai_agent.bridge import (
    DEFAULT_IMPORT_DECISIONS_NAME,
    DEFAULT_PENDING_PACK_NAME,
)
from src.ai_agent.news import NewsAggregator
from src.backtest.benchmark import BenchmarkStore
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, get_settings
from src.czsc_engine.chart import is_chart_html_current
from src.data.adata_client import ADataClient
from src.data.normalizer import normalize_symbol
from src.data.providers.fuyao_provider import FuyaoProvider
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.data.sync import build_default_router

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

LIMIT_UP_RADAR_FILENAME = "limit_up_radar_latest.json"
INTRADAY_SURGE_FILENAME = "intraday_surge_latest.json"
LAST_SYNC_GATE_FILENAME = "last_sync_gate.json"
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CHART_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})\.html$")


def _parse_iso_ts(value: Any) -> float:
    """安全解析 ISO-8601 时间戳为 Unix 秒数（无时区默认按东八区处理，失败返回 0.0）。"""
    text = str(value or "").strip()
    if not text:
        return 0.0
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ_SH)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _resolve_mine_tier(mine: Dict[str, Any] | None) -> str:
    """规范化解析通达信扫雷红黄牌层级（red_veto / yellow_warn / clean / unknown）。"""
    if not isinstance(mine, dict) or not mine:
        return "unknown"
    raw_tier = str(mine.get("risk_tier") or "").strip().lower()
    if raw_tier in ("red_veto", "yellow_warn", "clean", "skipped_offline"):
        return raw_tier
    sc = mine.get("score")
    if mine.get("has_high_risk") or mine.get("severe_hits") or (sc is not None and float(sc) < 55.0):
        return "red_veto"
    if mine.get("status") == "ok" and sc is not None and float(sc) < 70.0:
        return "yellow_warn"
    if mine.get("status") == "ok":
        return "clean"
    return "unknown"


def _now_sh_iso() -> str:
    """返回东八区 ISO-8601 秒级时间戳字符串。"""
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """原子落盘 JSON，避免并发读取半写文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class ServiceContext:
    """集中持有看板各领域子服务共享的仓储实例、外部依赖覆盖与本地文件加载辅助。"""

    def __init__(
        self,
        settings: AppSettings | None = None,
        fuyao_provider: FuyaoProvider | None = None,
        router: FailoverMarketDataProvider | None = None,
        adata_client: ADataClient | None = None,
        news_aggregator: NewsAggregator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.parquet_store = ParquetDuckDBStore(self.settings.daily_bars_dir)
        self.app_sqlite = AppSQLiteStore(self.settings.sqlite_path)
        self.rec_repo = RecommendationRepository(self.settings.sqlite_path)
        self.bench_store = BenchmarkStore.from_settings(self.settings)

        # 可选外部注入依赖（便于离线单测隔离外网）
        self._fuyao_override = fuyao_provider
        self._router_override = router
        self._adata_override = adata_client
        self._news_override = news_aggregator

    def build_fuyao_client(self) -> Tuple[Optional[FuyaoProvider], bool]:
        """返回 (FuyaoProvider 或 None, 是否由当前调用方负责 close)。"""
        if self._fuyao_override is not None:
            return self._fuyao_override, False
        key = self.settings.fuyao_api_key.strip()
        if not key:
            return None, False
        return (
            FuyaoProvider(
                api_key=key,
                api_base=self.settings.fuyao_api_base,
                timeout_sec=self.settings.fuyao_timeout_sec,
                min_interval_sec=self.settings.fuyao_min_interval_sec,
                cache=DailyLocalCache(self.settings.cache_dir),
                rate_limit_max_retries=self.settings.fuyao_rate_limit_max_retries,
                rate_limit_base_backoff_sec=self.settings.fuyao_rate_limit_base_backoff_sec,
            ),
            True,
        )

    def build_router(self) -> Tuple[FailoverMarketDataProvider, bool]:
        """返回 (多源降级路由器, 是否由当前调用方负责 close)。"""
        if self._router_override is not None:
            return self._router_override, False
        return build_default_router(self.settings), True

    def build_adata_client(self) -> ADataClient:
        """构建或复用 adata 客户端。"""
        if self._adata_override is not None:
            return self._adata_override
        return ADataClient(
            cache=DailyLocalCache(self.settings.cache_dir),
            min_interval_sec=self.settings.adata_min_interval_sec,
        )

    def read_json_if_exists(self, path: Path) -> Dict[str, Any]:
        """安全读取本地 JSON 字典，文件缺失或损坏时降级返回空字典。"""
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("读取本地 JSON 失败 (%s): %s", path, exc)
            return {}

    def load_top_candidates_file(self) -> Dict[str, Any]:
        """加载本地 top20_candidates.json。"""
        return self.read_json_if_exists(self.settings.data_store_dir / "top20_candidates.json")

    def load_burst_candidates_file(self) -> Dict[str, Any]:
        """加载本地 burst_top20_candidates.json（短线爆发池）。"""
        return self.read_json_if_exists(self.settings.data_store_dir / "burst_top20_candidates.json")

    def load_mainline_latest_file(self) -> Dict[str, Any]:
        """加载本地 mainline_top15_top10_latest.json。"""
        return self.read_json_if_exists(self.settings.data_store_dir / "mainline_top15_top10_latest.json")

    def load_ai_decisions_file(self) -> Dict[str, Any]:
        """加载本地 ai_decisions.json。"""
        return self.read_json_if_exists(self.settings.data_store_dir / "ai_decisions.json")

    def load_market_regime_cache(self) -> Dict[str, Any]:
        """加载本地 market_regime_latest.json。"""
        return self.read_json_if_exists(self.settings.data_store_dir / "market_regime_latest.json")

    def load_pending_ai_pack_file(self) -> Dict[str, Any]:
        """加载本地 pending_ai_pack.json。"""
        return self.read_json_if_exists(self.settings.data_store_dir / DEFAULT_PENDING_PACK_NAME)

    def limit_up_radar_path(self) -> Path:
        """返回独立打板观察雷达缓存文件路径。"""
        return self.settings.data_store_dir / LIMIT_UP_RADAR_FILENAME

    def intraday_surge_path(self) -> Path:
        """返回盘中突发放量拉升 / 试盘反包雷达缓存文件路径。"""
        return self.settings.data_store_dir / INTRADAY_SURGE_FILENAME

    def last_sync_gate_path(self) -> Path:
        """返回全市场同步数据门禁快照文件路径。"""
        return self.settings.data_store_dir / LAST_SYNC_GATE_FILENAME

    def save_last_data_gate(self, sync_summary: Dict[str, Any]) -> Dict[str, Any]:
        """将最近一次同步的数据门禁摘要原子写入 data_store/last_sync_gate.json。"""
        raw = sync_summary if isinstance(sync_summary, dict) else {}
        cov = raw.get("latest_coverage_ratio")
        status = str(raw.get("data_gate_status") or "UNKNOWN").strip().upper()
        payload: Dict[str, Any] = {
            "has_data": True,
            "source": "last_sync_gate_json",
            "updated_at": str(raw.get("updated_at") or _now_sh_iso()),
            "latest_trade_date": raw.get("latest_trade_date"),
            "data_gate_status": status,
            "data_gate_reason": str(raw.get("data_gate_reason") or "").strip(),
            "latest_coverage_ratio": round(float(cov), 4) if cov is not None else None,
            "target_count": raw.get("target_count"),
            "success_count": raw.get("success_count"),
            "fail_count": raw.get("fail_count"),
            "adj_drift_count": int(raw.get("adj_drift_count") or 0),
            "adj_drift_repaired_count": int(raw.get("adj_drift_repaired_count") or 0),
            "incomplete_symbol_count": int(raw.get("incomplete_symbol_count") or 0),
            "selection_mode": (raw.get("universe_filter_stats") or {}).get("selection_mode")
            if isinstance(raw.get("universe_filter_stats"), dict)
            else raw.get("selection_mode"),
        }
        _atomic_write_json(self.last_sync_gate_path(), payload)
        return payload

    def get_last_data_gate(self) -> Dict[str, Any]:
        """
        双源兜底读取最近一次全市场覆盖率数据门禁快照：
        同时比对 data_store/last_sync_gate.json 与 SQLite sync_logs 最新一条的 detail，
        按时间戳取较新者，保证 CLI run_daily.py 与 Web 跑批门禁状态完全一致。
        """
        file_path = self.last_sync_gate_path()
        file_gate: Optional[Dict[str, Any]] = None
        file_ts = 0.0
        if file_path.exists():
            raw_file = self.read_json_if_exists(file_path)
            if raw_file and raw_file.get("data_gate_status"):
                updated_str = str(raw_file.get("updated_at") or "").strip()
                if not updated_str:
                    try:
                        updated_str = datetime.fromtimestamp(file_path.stat().st_mtime, tz=TZ_SH).isoformat(
                            timespec="seconds"
                        )
                    except OSError:
                        updated_str = ""
                file_ts = _parse_iso_ts(updated_str)
                cov = raw_file.get("latest_coverage_ratio")
                file_gate = {
                    "has_data": True,
                    "source": "last_sync_gate_json",
                    "updated_at": updated_str or None,
                    "latest_trade_date": raw_file.get("latest_trade_date"),
                    "data_gate_status": str(raw_file.get("data_gate_status") or "UNKNOWN").strip().upper(),
                    "data_gate_reason": str(raw_file.get("data_gate_reason") or "").strip(),
                    "latest_coverage_ratio": round(float(cov), 4) if cov is not None else None,
                    "target_count": raw_file.get("target_count"),
                    "success_count": raw_file.get("success_count"),
                    "fail_count": raw_file.get("fail_count"),
                    "adj_drift_count": int(raw_file.get("adj_drift_count") or 0),
                    "adj_drift_repaired_count": int(raw_file.get("adj_drift_repaired_count") or 0),
                    "incomplete_symbol_count": int(raw_file.get("incomplete_symbol_count") or 0),
                    "selection_mode": raw_file.get("selection_mode"),
                }

        log_gate: Optional[Dict[str, Any]] = None
        log_ts = 0.0
        try:
            recent = self.app_sqlite.list_recent_sync_logs(limit=1)
        except Exception as exc:
            logger.warning("读取 sync_logs 兜底数据门禁失败: %s", exc)
            recent = []
        if recent:
            row = recent[0]
            detail = row.get("detail") if isinstance(row.get("detail"), dict) else {}
            run_at = str(row.get("run_at") or "").strip()
            log_ts = _parse_iso_ts(run_at)
            status = str(detail.get("data_gate_status") or "UNKNOWN").strip().upper()
            cov = detail.get("latest_coverage_ratio")
            cov_val = round(float(cov), 4) if cov is not None else None
            reason = str(detail.get("data_gate_reason") or "").strip()
            if not reason and status != "UNKNOWN":
                cov_txt = f"{cov_val * 100:.2f}%" if cov_val is not None else "--"
                reason = f"来自同步日志（{row.get('task_name') or 'sync'}）：状态 {status}，最新覆盖率 {cov_txt}"
            log_gate = {
                "has_data": True,
                "source": "sync_logs",
                "updated_at": run_at or None,
                "latest_trade_date": detail.get("latest_trade_date"),
                "data_gate_status": status,
                "data_gate_reason": reason,
                "latest_coverage_ratio": cov_val,
                "target_count": row.get("total_symbols"),
                "success_count": row.get("success_count"),
                "fail_count": row.get("fail_count"),
                "adj_drift_count": int(detail.get("adj_drift_count") or 0),
                "adj_drift_repaired_count": int(detail.get("adj_drift_repaired_count") or 0),
                "incomplete_symbol_count": int(detail.get("incomplete_symbol_count") or 0),
                "selection_mode": detail.get("selection_mode"),
                "task_name": row.get("task_name"),
            }

        if file_gate is not None and log_gate is not None:
            return log_gate if log_ts > file_ts else file_gate
        if file_gate is not None:
            return file_gate
        if log_gate is not None:
            return log_gate
        return {
            "has_data": False,
            "source": "none",
            "updated_at": None,
            "latest_trade_date": None,
            "data_gate_status": "UNKNOWN",
            "data_gate_reason": "尚未执行行情同步，暂无数据门禁快照",
            "latest_coverage_ratio": None,
            "target_count": None,
            "success_count": None,
            "fail_count": None,
            "adj_drift_count": 0,
            "adj_drift_repaired_count": 0,
            "incomplete_symbol_count": 0,
            "selection_mode": None,
        }

    def get_bridge_status(self) -> Dict[str, Any]:
        """汇总 pending_ai_pack.json 与 antigravity_decisions.json 的当前落盘状态。"""
        pack_path = self.settings.data_store_dir / DEFAULT_PENDING_PACK_NAME
        dec_path = self.settings.data_store_dir / DEFAULT_IMPORT_DECISIONS_NAME
        pack_data = self.read_json_if_exists(pack_path)
        dec_data = self.read_json_if_exists(dec_path)

        dec_entries = dec_data.get("decisions") or dec_data.get("items") or dec_data.get("results") or []
        if not isinstance(dec_entries, list):
            dec_entries = []

        dec_updated_at: Optional[str] = None
        if dec_path.exists():
            try:
                dec_updated_at = datetime.fromtimestamp(dec_path.stat().st_mtime, tz=TZ_SH).isoformat(
                    timespec="seconds"
                )
            except OSError:
                dec_updated_at = None

        return {
            "llm_configured": bool(self.settings.llm_api_key.strip()),
            "llm_model": self.settings.llm_model,
            "pending_pack": {
                "exists": pack_path.exists(),
                "file": pack_path.name,
                "pack_id": pack_data.get("pack_id"),
                "as_of_date": pack_data.get("as_of_date"),
                "generated_at": pack_data.get("generated_at"),
                "candidate_count": len(pack_data.get("items") or []),
                "top_n_count": pack_data.get("top_n_count"),
                "watchlist_added_count": int(pack_data.get("watchlist_added_count") or 0),
                "watchlist_overlap_count": int(pack_data.get("watchlist_overlap_count") or 0),
                "watchlist_symbols": list(pack_data.get("watchlist_symbols") or []),
                "prompt_version": pack_data.get("prompt_version"),
            },
            "local_decisions": {
                "exists": dec_path.exists(),
                "file": dec_path.name,
                "as_of_date": dec_data.get("as_of_date"),
                "decision_count": len(dec_entries),
                "updated_at": dec_updated_at,
            },
        }

    def list_available_dates(self) -> List[str]:
        """汇总 SQLite 推荐记录、主线 Top 15×10 归档与当日漏斗 JSON 中的全部可用复盘日期（降序）。"""
        dates: set[str] = set()
        top_data = self.load_top_candidates_file()
        top_dt = top_data.get("as_of_date") or top_data.get("market_latest_date")
        if top_dt:
            dates.add(str(top_dt))
        for rec in self.rec_repo.list_recommendations(include_mock=True):
            if rec.get("as_of_date"):
                dates.add(str(rec["as_of_date"]))
        for m_dt in self.rec_repo.list_hot_concept_dates():
            if m_dt:
                dates.add(str(m_dt))
        return sorted(dates, reverse=True)

    def get_recent_trading_days(self, limit: int = 30) -> List[str]:
        """通过 DuckDB 只读提取本地 Parquet 最近 N 个交易日（降序 YYYY-MM-DD）。"""
        files = list(self.settings.daily_bars_dir.glob("year=*/data.parquet"))
        if not files:
            return []
        glob_expr = (self.settings.daily_bars_dir / "year=*" / "data.parquet").as_posix()
        try:
            rows = duckdb.sql(
                f"SELECT DISTINCT strftime(CAST(dt AS TIMESTAMP), '%Y-%m-%d') AS d "
                f"FROM read_parquet('{glob_expr}', union_by_name=true) ORDER BY d DESC LIMIT {int(max(1, limit))}"
            ).fetchall()
            return [str(r[0]) for r in rows if r and r[0]]
        except Exception as exc:
            logger.warning("查询本地 Parquet 交易日失败: %s", exc)
            return []

    def find_cached_chart(self, symbol: str, as_of_date: str | None = None) -> Path | None:
        """在 charts_dir 中查找指定标的已生成且符合当前模板版本的离线 HTML 复盘图。"""
        safe_sym = normalize_symbol(symbol).replace(".", "_")
        if as_of_date:
            exact = self.settings.charts_dir / f"{safe_sym}_{as_of_date}.html"
            if exact.exists() and is_chart_html_current(exact):
                return exact
        matches = [
            p
            for p in sorted(self.settings.charts_dir.glob(f"{safe_sym}_*.html"), reverse=True)
            if is_chart_html_current(p)
        ]
        if as_of_date:
            eligible = [p for p in matches if p.stem.replace(f"{safe_sym}_", "") <= as_of_date]
            if eligible:
                return eligible[0]
            return None
        return matches[0] if matches else None
