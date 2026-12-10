"""SQLite 推荐流水与短线扣费回测评估仓储（复用 data_store/app.db，自动平滑迁移新列）。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Sequence

from src.data.normalizer import normalize_symbol

if TYPE_CHECKING:
    from src.ai_agent.schemas import AIDecisionRecord

TZ_SH = timezone(timedelta(hours=8))

_REC_EXTRA_COLUMNS: Dict[str, str] = {
    "strategy_track": "TEXT NOT NULL DEFAULT 'v2_trend'",
}

# recommendation_evals 增量迁移列（向下兼容既有 app.db）
_EVAL_EXTRA_COLUMNS: Dict[str, str] = {
    "planned_shares": "INTEGER",
    "total_fees": "REAL",
    "gross_return_pct": "REAL",
    "net_pnl": "REAL",
    "exit_reason": "TEXT NOT NULL DEFAULT ''",
}


class RecommendationRepository:
    """
    面向 data_store/app.db 的 Phase 3 推荐记录与短线扣费回测核算仓储。

    表设计：
    - ai_recommendations：记录每次 AI 研判快照（含 as_of_date、评级、参考价、UMP 状态、模型与模板级 prompt_hash）；
    - recommendation_evals：记录每条推荐在短线 T+1/2/3/5 周期下扣除 2 万元小资金摩擦费用与硬止损模拟后的净收益及超额收益。
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """自动提交并关闭 SQLite 连接，开启 WAL、忙等超时与外键约束以保护双进程并发读写。"""
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """初始化 Phase 3 专属表结构、索引并执行幂等增量列迁移（不触碰 Phase 1 原有表）。"""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ai_recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    stock_name TEXT NOT NULL,
                    ref_close_price REAL NOT NULL,
                    quant_score REAL NOT NULL,
                    llm_rating TEXT NOT NULL,
                    final_rating TEXT NOT NULL,
                    ai_score REAL NOT NULL,
                    ump_status TEXT NOT NULL,
                    ump_reasons_json TEXT NOT NULL,
                    news_status TEXT NOT NULL,
                    news_count INTEGER NOT NULL DEFAULT 0,
                    dropped_future_news INTEGER NOT NULL DEFAULT 0,
                    dropped_unverified_news INTEGER NOT NULL DEFAULT 0,
                    model_name TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    is_mock INTEGER NOT NULL DEFAULT 0,
                    dashboard_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(as_of_date, symbol, model_name, prompt_hash, is_mock)
                );

                CREATE INDEX IF NOT EXISTS idx_ai_rec_as_of_date
                    ON ai_recommendations(as_of_date);
                CREATE INDEX IF NOT EXISTS idx_ai_rec_prompt_hash
                    ON ai_recommendations(prompt_hash);
                CREATE INDEX IF NOT EXISTS idx_ai_rec_ump_status
                    ON ai_recommendations(ump_status);

                CREATE TABLE IF NOT EXISTS recommendation_evals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rec_id INTEGER NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    entry_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    entry_date TEXT,
                    entry_price REAL,
                    exit_date TEXT,
                    exit_price REAL,
                    planned_shares INTEGER,
                    total_fees REAL,
                    gross_return_pct REAL,
                    net_pnl REAL,
                    exit_reason TEXT NOT NULL DEFAULT '',
                    stock_return_pct REAL,
                    bench_entry_price REAL,
                    bench_exit_price REAL,
                    bench_return_pct REAL,
                    excess_return_pct REAL,
                    is_win INTEGER,
                    is_outperform INTEGER,
                    note TEXT NOT NULL DEFAULT '',
                    evaluated_at TEXT NOT NULL,
                    UNIQUE(rec_id, horizon_days, entry_mode),
                    FOREIGN KEY(rec_id) REFERENCES ai_recommendations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_rec_eval_mode_horizon
                    ON recommendation_evals(entry_mode, horizon_days, status);

                CREATE TABLE IF NOT EXISTS limit_up_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    stock_name TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    next_limit_est REAL,
                    board_cnt INTEGER NOT NULL DEFAULT 1,
                    limit_up_time TEXT NOT NULL DEFAULT '',
                    open_times INTEGER NOT NULL DEFAULT 0,
                    seal_wan REAL NOT NULL DEFAULT 0.0,
                    turnover_yi REAL NOT NULL DEFAULT 0.0,
                    amp_pct REAL NOT NULL DEFAULT 0.0,
                    vr_1 REAL NOT NULL DEFAULT 1.0,
                    sh_ret_pct REAL NOT NULL DEFAULT 0.0,
                    reason TEXT NOT NULL DEFAULT '',
                    score REAL NOT NULL DEFAULT 0.0,
                    is_gold INTEGER NOT NULL DEFAULT 0,
                    affordable INTEGER NOT NULL DEFAULT 1,
                    models_hit_json TEXT NOT NULL DEFAULT '[]',
                    fatal_traps_json TEXT NOT NULL DEFAULT '[]',
                    next_day_rule TEXT NOT NULL DEFAULT '',
                    regime_level TEXT NOT NULL DEFAULT 'unknown',
                    raw_record_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    UNIQUE(trade_date, symbol)
                );

                CREATE INDEX IF NOT EXISTS idx_lu_sig_date
                    ON limit_up_signals(trade_date);

                CREATE TABLE IF NOT EXISTS limit_up_evals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id INTEGER NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    entry_date TEXT,
                    entry_price REAL,
                    exit_date TEXT,
                    exit_price REAL,
                    planned_shares INTEGER,
                    total_fees REAL,
                    gross_return_pct REAL,
                    net_pnl REAL,
                    stock_return_pct REAL,
                    open_gap_pct REAL,
                    max_intraday_premium_pct REAL,
                    is_win INTEGER,
                    is_nuclear_drop INTEGER,
                    exit_reason TEXT NOT NULL DEFAULT '',
                    note TEXT NOT NULL DEFAULT '',
                    evaluated_at TEXT NOT NULL,
                    UNIQUE(signal_id, horizon_days),
                    FOREIGN KEY(signal_id) REFERENCES limit_up_signals(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_lu_eval_horizon_status
                    ON limit_up_evals(horizon_days, status);

                CREATE TABLE IF NOT EXISTS funnel_top20_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    as_of_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    stock_name TEXT NOT NULL DEFAULT '',
                    rank INTEGER NOT NULL,
                    final_score REAL NOT NULL DEFAULT 0.0,
                    close_price REAL NOT NULL DEFAULT 0.0,
                    pct_chg_1d REAL,
                    bias_ma5_pct REAL,
                    latest_turnover REAL,
                    avg_turnover_5d REAL,
                    main_concept TEXT NOT NULL DEFAULT '',
                    hot_rank INTEGER,
                    skyrocket_rank INTEGER,
                    mine_score REAL,
                    mine_risk_tier TEXT NOT NULL DEFAULT 'unknown',
                    zs_position_label TEXT NOT NULL DEFAULT '',
                    is_offline_backfill INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    UNIQUE(as_of_date, symbol)
                );

                CREATE INDEX IF NOT EXISTS idx_ft20_date
                    ON funnel_top20_history(as_of_date);
                CREATE INDEX IF NOT EXISTS idx_ft20_sym_date
                    ON funnel_top20_history(symbol, as_of_date);

                CREATE TABLE IF NOT EXISTS hot_concept_daily_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    as_of_date TEXT NOT NULL,
                    concept_code TEXT NOT NULL DEFAULT '',
                    concept_name TEXT NOT NULL,
                    concept_rank INTEGER NOT NULL,
                    ret_5d_pct REAL NOT NULL DEFAULT 0.0,
                    constituent_total INTEGER NOT NULL DEFAULT 0,
                    mainboard_count INTEGER NOT NULL DEFAULT 0,
                    qualified_count INTEGER NOT NULL DEFAULT 0,
                    top10_count INTEGER NOT NULL DEFAULT 0,
                    source_status TEXT NOT NULL DEFAULT 'ths',
                    created_at TEXT NOT NULL,
                    UNIQUE(as_of_date, concept_name)
                );

                CREATE INDEX IF NOT EXISTS idx_hcd_date
                    ON hot_concept_daily_history(as_of_date, concept_rank);
                CREATE INDEX IF NOT EXISTS idx_hcd_name_date
                    ON hot_concept_daily_history(concept_name, as_of_date);

                CREATE TABLE IF NOT EXISTS hot_concept_top10_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    as_of_date TEXT NOT NULL,
                    concept_code TEXT NOT NULL DEFAULT '',
                    concept_name TEXT NOT NULL,
                    concept_rank INTEGER NOT NULL,
                    rank_in_concept INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    stock_name TEXT NOT NULL DEFAULT '',
                    mainline_score REAL NOT NULL DEFAULT 0.0,
                    close_price REAL NOT NULL DEFAULT 0.0,
                    pct_chg_1d REAL,
                    ret_5d_pct REAL,
                    rps_5 REAL,
                    rps_20 REAL,
                    rps_60 REAL,
                    latest_turnover REAL,
                    avg_turnover_5d REAL,
                    bias_ma5_pct REAL,
                    vol_ratio_5_20 REAL,
                    median_amount_20d_yi REAL,
                    cyq_score REAL,
                    czsc_score REAL,
                    zs_position_label TEXT NOT NULL DEFAULT '',
                    v2_qualified INTEGER NOT NULL DEFAULT 0,
                    v2_reject_tags_json TEXT NOT NULL DEFAULT '[]',
                    cross_concept_count INTEGER NOT NULL DEFAULT 1,
                    matched_concepts_json TEXT NOT NULL DEFAULT '[]',
                    top10_concepts_json TEXT NOT NULL DEFAULT '[]',
                    hot_rank INTEGER,
                    skyrocket_rank INTEGER,
                    mine_score REAL,
                    mine_risk_tier TEXT NOT NULL DEFAULT 'unknown',
                    planned_shares INTEGER NOT NULL DEFAULT 0,
                    capital_utilization_pct REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    UNIQUE(as_of_date, concept_name, symbol)
                );

                CREATE INDEX IF NOT EXISTS idx_hct10_date_rank
                    ON hot_concept_top10_history(as_of_date, concept_rank, rank_in_concept);
                CREATE INDEX IF NOT EXISTS idx_hct10_sym_date
                    ON hot_concept_top10_history(symbol, as_of_date);
                CREATE INDEX IF NOT EXISTS idx_hct10_concept_date
                    ON hot_concept_top10_history(concept_name, as_of_date);
                """
            )
            # 对旧版 app.db 执行幂等字段迁移
            for table_name, extra_cols in (
                ("ai_recommendations", _REC_EXTRA_COLUMNS),
                ("recommendation_evals", _EVAL_EXTRA_COLUMNS),
            ):
                existing_cols = {
                    str(r["name"])
                    for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                }
                for col_name, col_def in extra_cols.items():
                    if col_name not in existing_cols:
                        conn.execute(
                            f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"
                        )

    def save_recommendations(self, records: Sequence[AIDecisionRecord]) -> List[int]:
        """批量幂等写入或更新 AI 推荐记录，返回对应主键 ID 列表。"""
        if not records:
            return []

        rec_ids: List[int] = []
        with self._connect() as conn:
            for rec in records:
                norm_sym = normalize_symbol(rec.symbol)
                ump_reasons = [h.model_dump() for h in rec.ump_verdict.hits]
                rec_track = str(getattr(rec, "strategy_track", "v2_trend") or "v2_trend").strip().lower()
                conn.execute(
                    """
                    INSERT INTO ai_recommendations (
                        run_id, as_of_date, symbol, stock_name, ref_close_price,
                        quant_score, llm_rating, final_rating, ai_score,
                        ump_status, ump_reasons_json, news_status, news_count,
                        dropped_future_news, dropped_unverified_news,
                        model_name, prompt_version, prompt_hash, is_mock,
                        strategy_track, dashboard_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(as_of_date, symbol, model_name, prompt_hash, is_mock) DO UPDATE SET
                        run_id=excluded.run_id,
                        stock_name=excluded.stock_name,
                        ref_close_price=excluded.ref_close_price,
                        quant_score=excluded.quant_score,
                        llm_rating=excluded.llm_rating,
                        final_rating=excluded.final_rating,
                        ai_score=excluded.ai_score,
                        ump_status=excluded.ump_status,
                        ump_reasons_json=excluded.ump_reasons_json,
                        news_status=excluded.news_status,
                        news_count=excluded.news_count,
                        dropped_future_news=excluded.dropped_future_news,
                        dropped_unverified_news=excluded.dropped_unverified_news,
                        prompt_version=excluded.prompt_version,
                        strategy_track=excluded.strategy_track,
                        dashboard_json=excluded.dashboard_json,
                        created_at=excluded.created_at
                    """,
                    (
                        rec.run_id,
                        rec.as_of_date,
                        norm_sym,
                        rec.stock_name,
                        float(rec.ref_close_price),
                        float(rec.quant_score),
                        rec.llm_rating,
                        rec.final_rating,
                        float(rec.ai_score),
                        rec.ump_verdict.status,
                        json.dumps(ump_reasons, ensure_ascii=False),
                        rec.news_status,
                        int(rec.news_count),
                        int(rec.dropped_future_news),
                        int(rec.dropped_unverified_news),
                        rec.model_name,
                        rec.prompt_version,
                        rec.prompt_hash,
                        1 if rec.is_mock else 0,
                        rec_track,
                        rec.dashboard.model_dump_json(),
                        rec.created_at,
                    ),
                )
                row = conn.execute(
                    """
                    SELECT id FROM ai_recommendations
                    WHERE as_of_date = ? AND symbol = ? AND model_name = ? AND prompt_hash = ? AND is_mock = ?
                    """,
                    (
                        rec.as_of_date,
                        norm_sym,
                        rec.model_name,
                        rec.prompt_hash,
                        1 if rec.is_mock else 0,
                    ),
                ).fetchone()
                if row is not None:
                    rec_ids.append(int(row["id"]))
        return rec_ids

    def list_recommendations(
        self,
        as_of_date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        include_mock: bool = True,
        prompt_hash: str | None = None,
        model_name: str | None = None,
        strategy_track: str | None = None,
        final_ratings: Sequence[str] | None = None,
        ump_statuses: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> List[Dict[str, Any]]:
        """按条件检索历史 AI 推荐记录（支持按 strategy_track 轨道筛选）。"""
        clauses: List[str] = []
        params: List[Any] = []

        if as_of_date:
            clauses.append("as_of_date = ?")
            params.append(as_of_date)
        if start_date:
            clauses.append("as_of_date >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("as_of_date <= ?")
            params.append(end_date)
        if not include_mock:
            clauses.append("is_mock = 0")
        if prompt_hash:
            clauses.append("prompt_hash = ?")
            params.append(prompt_hash)
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        if strategy_track and strategy_track.strip():
            clauses.append("LOWER(strategy_track) = ?")
            params.append(strategy_track.strip().lower())
        if final_ratings:
            ph = ", ".join(["?"] * len(final_ratings))
            clauses.append(f"final_rating IN ({ph})")
            params.extend(final_ratings)
        if ump_statuses:
            ph = ", ".join(["?"] * len(ump_statuses))
            clauses.append(f"ump_status IN ({ph})")
            params.extend(ump_statuses)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""

        sql = f"""
            SELECT * FROM ai_recommendations
            {where_sql}
            ORDER BY as_of_date ASC, id ASC
            {limit_sql}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_mock"] = bool(item["is_mock"])
            item["ump_reasons"] = json.loads(item.pop("ump_reasons_json", "[]"))
            item["dashboard"] = json.loads(item.pop("dashboard_json", "{}"))
            out.append(item)
        return out

    def upsert_evaluations(self, eval_rows: Sequence[Dict[str, Any]]) -> int:
        """批量写入或更新单笔推荐在短线周期与扣费模拟下的回测核算明细。"""
        if not eval_rows:
            return 0
        now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
        tuples = [
            (
                int(r["rec_id"]),
                int(r["horizon_days"]),
                str(r["entry_mode"]),
                str(r["status"]),
                r.get("entry_date"),
                r.get("entry_price"),
                r.get("exit_date"),
                r.get("exit_price"),
                r.get("planned_shares"),
                r.get("total_fees"),
                r.get("gross_return_pct"),
                r.get("net_pnl"),
                str(r.get("exit_reason") or ""),
                r.get("stock_return_pct"),
                r.get("bench_entry_price"),
                r.get("bench_exit_price"),
                r.get("bench_return_pct"),
                r.get("excess_return_pct"),
                None if r.get("is_win") is None else (1 if r["is_win"] else 0),
                None if r.get("is_outperform") is None else (1 if r["is_outperform"] else 0),
                str(r.get("note", "")),
                str(r.get("evaluated_at") or now_iso),
            )
            for r in eval_rows
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO recommendation_evals (
                    rec_id, horizon_days, entry_mode, status,
                    entry_date, entry_price, exit_date, exit_price,
                    planned_shares, total_fees, gross_return_pct, net_pnl, exit_reason,
                    stock_return_pct, bench_entry_price, bench_exit_price,
                    bench_return_pct, excess_return_pct, is_win, is_outperform,
                    note, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rec_id, horizon_days, entry_mode) DO UPDATE SET
                    status=excluded.status,
                    entry_date=excluded.entry_date,
                    entry_price=excluded.entry_price,
                    exit_date=excluded.exit_date,
                    exit_price=excluded.exit_price,
                    planned_shares=excluded.planned_shares,
                    total_fees=excluded.total_fees,
                    gross_return_pct=excluded.gross_return_pct,
                    net_pnl=excluded.net_pnl,
                    exit_reason=excluded.exit_reason,
                    stock_return_pct=excluded.stock_return_pct,
                    bench_entry_price=excluded.bench_entry_price,
                    bench_exit_price=excluded.bench_exit_price,
                    bench_return_pct=excluded.bench_return_pct,
                    excess_return_pct=excluded.excess_return_pct,
                    is_win=excluded.is_win,
                    is_outperform=excluded.is_outperform,
                    note=excluded.note,
                    evaluated_at=excluded.evaluated_at
                """,
                tuples,
            )
        return len(tuples)

    def list_evaluations(
        self,
        entry_mode: str | None = None,
        rec_ids: Sequence[int] | None = None,
    ) -> List[Dict[str, Any]]:
        """读取已落库的回测核算明细（自动关联推荐元信息）。"""
        clauses: List[str] = []
        params: List[Any] = []
        if entry_mode:
            clauses.append("e.entry_mode = ?")
            params.append(entry_mode)
        if rec_ids:
            ph = ", ".join(["?"] * len(rec_ids))
            clauses.append(f"e.rec_id IN ({ph})")
            params.extend([int(x) for x in rec_ids])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                e.*,
                r.as_of_date,
                r.symbol,
                r.stock_name,
                r.llm_rating,
                r.final_rating,
                r.ump_status,
                r.model_name,
                r.prompt_version,
                r.prompt_hash,
                r.strategy_track,
                r.is_mock
            FROM recommendation_evals e
            JOIN ai_recommendations r ON r.id = e.rec_id
            {where_sql}
            ORDER BY r.as_of_date ASC, e.rec_id ASC, e.horizon_days ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_mock"] = bool(item["is_mock"])
            item["is_win"] = None if item["is_win"] is None else bool(item["is_win"])
            item["is_outperform"] = None if item["is_outperform"] is None else bool(item["is_outperform"])
            out.append(item)
        return out

    def delete_mock_recommendations(self) -> Dict[str, int]:
        """
        安全清理 is_mock = 1 的演练推荐及其级联回测记录，
        严格保护 is_mock = 0 的全部真实研判与回测记录不被误删。
        """
        with self._connect() as conn:
            mock_rec_cnt = int(
                conn.execute("SELECT COUNT(*) FROM ai_recommendations WHERE is_mock = 1").fetchone()[0]
            )
            mock_eval_cnt = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM recommendation_evals e
                    JOIN ai_recommendations r ON r.id = e.rec_id
                    WHERE r.is_mock = 1
                    """
                ).fetchone()[0]
            )
            if mock_rec_cnt > 0:
                conn.execute("DELETE FROM ai_recommendations WHERE is_mock = 1")
            remaining_real_cnt = int(
                conn.execute("SELECT COUNT(*) FROM ai_recommendations WHERE is_mock = 0").fetchone()[0]
            )
            remaining_total_cnt = int(
                conn.execute("SELECT COUNT(*) FROM ai_recommendations").fetchone()[0]
            )

        return {
            "deleted_recommendations": mock_rec_cnt,
            "deleted_evals": mock_eval_cnt,
            "remaining_real_recommendations": remaining_real_cnt,
            "remaining_total_recommendations": remaining_total_cnt,
        }

    # =====================================================================
    # 独立打板观察雷达双表（limit_up_signals / limit_up_evals）CRUD
    # 严格与 ai_recommendations / recommendation_evals 完全隔离
    # =====================================================================
    def upsert_limit_up_signals(
        self,
        trade_date: str,
        gold_candidates: Sequence[Dict[str, Any]] = (),
        vetoed_samples: Sequence[Dict[str, Any]] = (),
        *,
        sh_ret_pct: float = 0.0,
        regime_level: str = "unknown",
    ) -> int:
        """
        幂等落库当日打板观察雷达信号（同时写入 gold_candidates[is_gold=1] 与 vetoed_samples[is_gold=0]）。
        同日同代码按 UNIQUE(trade_date, symbol) 覆盖更新，绝不写入 ai_recommendations。
        """
        td = str(trade_date or "").strip()[:10]
        if not td:
            return 0

        now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
        dedup_map: Dict[str, Tuple[Any, ...]] = {}

        def _collect(records: Sequence[Dict[str, Any]], is_gold_flag: int) -> None:
            for item in records or ():
                if not isinstance(item, dict):
                    continue
                raw_sym = str(item.get("symbol") or item.get("code") or "").strip()
                if not raw_sym:
                    continue
                try:
                    sym = normalize_symbol(raw_sym)
                except ValueError:
                    sym = raw_sym.upper()
                # 若同股已作为黄金候选录入，不再被对照组覆盖
                if sym in dedup_map and is_gold_flag == 0:
                    continue
                close_px = float(item.get("close") or item.get("close_price") or 0.0)
                next_lim = item.get("next_limit_est")
                next_lim_val = float(next_lim) if next_lim is not None else (round(close_px * 1.10, 2) if close_px > 0 else None)
                models_hit = list(item.get("models_hit") or [])
                fatal_traps = list(item.get("fatal_traps") or [])
                dedup_map[sym] = (
                    td,
                    sym,
                    str(item.get("name") or item.get("stock_name") or sym),
                    close_px,
                    next_lim_val,
                    int(item.get("board_cnt") or 1),
                    str(item.get("limit_up_time") or ""),
                    int(item.get("open_times") or 0),
                    float(item.get("seal_wan") or 0.0),
                    float(item.get("turnover_yi") or item.get("turn_yi") or 0.0),
                    float(item.get("amp_pct") or 0.0),
                    float(item.get("vr_1") or 1.0),
                    float(item.get("sh_ret_pct") if item.get("sh_ret_pct") is not None else sh_ret_pct),
                    str(item.get("reason") or ""),
                    float(item.get("score") or 0.0),
                    is_gold_flag,
                    1 if item.get("affordable", True) else 0,
                    json.dumps(models_hit, ensure_ascii=False),
                    json.dumps(fatal_traps, ensure_ascii=False),
                    str(item.get("next_day_rule") or ""),
                    str(item.get("regime_level") or regime_level or "unknown"),
                    json.dumps(item, ensure_ascii=False),
                    now_iso,
                )

        _collect(gold_candidates, 1)
        _collect(vetoed_samples, 0)
        if not dedup_map:
            return 0

        rows = list(dedup_map.values())
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO limit_up_signals (
                    trade_date, symbol, stock_name, close_price, next_limit_est,
                    board_cnt, limit_up_time, open_times, seal_wan, turnover_yi,
                    amp_pct, vr_1, sh_ret_pct, reason, score,
                    is_gold, affordable, models_hit_json, fatal_traps_json,
                    next_day_rule, regime_level, raw_record_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_date, symbol) DO UPDATE SET
                    stock_name=excluded.stock_name,
                    close_price=excluded.close_price,
                    next_limit_est=excluded.next_limit_est,
                    board_cnt=excluded.board_cnt,
                    limit_up_time=excluded.limit_up_time,
                    open_times=excluded.open_times,
                    seal_wan=excluded.seal_wan,
                    turnover_yi=excluded.turnover_yi,
                    amp_pct=excluded.amp_pct,
                    vr_1=excluded.vr_1,
                    sh_ret_pct=excluded.sh_ret_pct,
                    reason=excluded.reason,
                    score=excluded.score,
                    is_gold=excluded.is_gold,
                    affordable=excluded.affordable,
                    models_hit_json=excluded.models_hit_json,
                    fatal_traps_json=excluded.fatal_traps_json,
                    next_day_rule=excluded.next_day_rule,
                    regime_level=excluded.regime_level,
                    raw_record_json=excluded.raw_record_json,
                    created_at=excluded.created_at
                """,
                rows,
            )
        return len(rows)

    def list_limit_up_signals(
        self,
        *,
        trade_date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        is_gold: bool | None = None,
        limit: int | None = None,
    ) -> List[Dict[str, Any]]:
        """按条件检索独立打板观察雷达历史信号记录。"""
        clauses: List[str] = []
        params: List[Any] = []
        if trade_date:
            clauses.append("trade_date = ?")
            params.append(str(trade_date).strip()[:10])
        if start_date:
            clauses.append("trade_date >= ?")
            params.append(str(start_date).strip()[:10])
        if end_date:
            clauses.append("trade_date <= ?")
            params.append(str(end_date).strip()[:10])
        if is_gold is not None:
            clauses.append("is_gold = ?")
            params.append(1 if is_gold else 0)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit and limit > 0 else ""
        sql = f"""
            SELECT * FROM limit_up_signals
            {where_sql}
            ORDER BY trade_date ASC, id ASC
            {limit_sql}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_gold"] = bool(item["is_gold"])
            item["affordable"] = bool(item["affordable"])
            item["models_hit"] = json.loads(item.pop("models_hit_json", "[]"))
            item["fatal_traps"] = json.loads(item.pop("fatal_traps_json", "[]"))
            item["raw_record"] = json.loads(item.pop("raw_record_json", "{}"))
            out.append(item)
        return out

    def upsert_limit_up_evals(self, eval_rows: Sequence[Dict[str, Any]]) -> int:
        """批量幂等写入或更新打板观察雷达信号回测评估明细（limit_up_evals）。"""
        if not eval_rows:
            return 0
        now_iso = datetime.now(TZ_SH).isoformat(timespec="seconds")
        tuples = [
            (
                int(r["signal_id"]),
                int(r["horizon_days"]),
                str(r["status"]),
                r.get("entry_date"),
                r.get("entry_price"),
                r.get("exit_date"),
                r.get("exit_price"),
                r.get("planned_shares"),
                r.get("total_fees"),
                r.get("gross_return_pct"),
                r.get("net_pnl"),
                r.get("stock_return_pct"),
                r.get("open_gap_pct"),
                r.get("max_intraday_premium_pct"),
                None if r.get("is_win") is None else (1 if r["is_win"] else 0),
                None if r.get("is_nuclear_drop") is None else (1 if r["is_nuclear_drop"] else 0),
                str(r.get("exit_reason") or ""),
                str(r.get("note") or ""),
                str(r.get("evaluated_at") or now_iso),
            )
            for r in eval_rows
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO limit_up_evals (
                    signal_id, horizon_days, status,
                    entry_date, entry_price, exit_date, exit_price,
                    planned_shares, total_fees, gross_return_pct, net_pnl,
                    stock_return_pct, open_gap_pct, max_intraday_premium_pct,
                    is_win, is_nuclear_drop, exit_reason, note, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signal_id, horizon_days) DO UPDATE SET
                    status=excluded.status,
                    entry_date=excluded.entry_date,
                    entry_price=excluded.entry_price,
                    exit_date=excluded.exit_date,
                    exit_price=excluded.exit_price,
                    planned_shares=excluded.planned_shares,
                    total_fees=excluded.total_fees,
                    gross_return_pct=excluded.gross_return_pct,
                    net_pnl=excluded.net_pnl,
                    stock_return_pct=excluded.stock_return_pct,
                    open_gap_pct=excluded.open_gap_pct,
                    max_intraday_premium_pct=excluded.max_intraday_premium_pct,
                    is_win=excluded.is_win,
                    is_nuclear_drop=excluded.is_nuclear_drop,
                    exit_reason=excluded.exit_reason,
                    note=excluded.note,
                    evaluated_at=excluded.evaluated_at
                """,
                tuples,
            )
        return len(tuples)

    def list_limit_up_evals(
        self,
        *,
        signal_ids: Sequence[int] | None = None,
        horizon_days: int | None = None,
        status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> List[Dict[str, Any]]:
        """读取已落库的打板回测评估明细（自动关联 limit_up_signals 元信息）。"""
        clauses: List[str] = []
        params: List[Any] = []
        if signal_ids:
            ph = ", ".join(["?"] * len(signal_ids))
            clauses.append(f"e.signal_id IN ({ph})")
            params.extend([int(x) for x in signal_ids])
        if horizon_days is not None:
            clauses.append("e.horizon_days = ?")
            params.append(int(horizon_days))
        if status:
            clauses.append("e.status = ?")
            params.append(str(status))
        if start_date:
            clauses.append("s.trade_date >= ?")
            params.append(str(start_date).strip()[:10])
        if end_date:
            clauses.append("s.trade_date <= ?")
            params.append(str(end_date).strip()[:10])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT
                e.*,
                s.trade_date,
                s.symbol,
                s.stock_name,
                s.is_gold,
                s.models_hit_json,
                s.fatal_traps_json,
                s.board_cnt,
                s.regime_level
            FROM limit_up_evals e
            JOIN limit_up_signals s ON s.id = e.signal_id
            {where_sql}
            ORDER BY s.trade_date ASC, e.signal_id ASC, e.horizon_days ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_gold"] = bool(item["is_gold"])
            item["models_hit"] = json.loads(item.pop("models_hit_json", "[]"))
            item["fatal_traps"] = json.loads(item.pop("fatal_traps_json", "[]"))
            item["is_win"] = None if item["is_win"] is None else bool(item["is_win"])
            item["is_nuclear_drop"] = None if item["is_nuclear_drop"] is None else bool(item["is_nuclear_drop"])
            out.append(item)
        return out

    # =====================================================================
    # 主线 Top 20 每日历史归档与 10 日/20 日入选频次统计（零未来函数）
    # =====================================================================
    def save_funnel_top20_snapshot(
        self,
        as_of_date: str,
        candidates: Sequence[Dict[str, Any]],
        *,
        is_offline_backfill: bool = False,
        preserve_online: bool = False,
    ) -> int:
        """
        按交易日原子落库主线 Top 20 快照（同日重跑先清旧快照再写入，杜绝残留超过 20 只的僵尸行）。
        当 preserve_online=True 且当日已有真实在线落库记录（is_offline_backfill=0）时跳过覆盖。
        """
        dt = str(as_of_date or "").strip()[:10]
        if not dt or not candidates:
            return 0
        now = datetime.now(TZ_SH).isoformat(timespec="seconds")
        with self._connect() as conn:
            if preserve_online and is_offline_backfill:
                existing_online = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM funnel_top20_history WHERE as_of_date = ? AND is_offline_backfill = 0",
                    (dt,),
                ).fetchone()
                if existing_online and int(existing_online["cnt"]) > 0:
                    return 0

            conn.execute("DELETE FROM funnel_top20_history WHERE as_of_date = ?", (dt,))
            rows: List[tuple] = []
            for idx, c in enumerate(candidates, start=1):
                raw_sym = str(c.get("symbol") or "").strip()
                if not raw_sym:
                    continue
                norm_sym = normalize_symbol(raw_sym)
                fac = c.get("factors") if isinstance(c.get("factors"), dict) else {}
                mine = c.get("mine_clearance") if isinstance(c.get("mine_clearance"), dict) else {}
                cz_daily = (c.get("czsc") or {}).get("daily") if isinstance(c.get("czsc"), dict) else {}
                if not isinstance(cz_daily, dict):
                    cz_daily = {}
                rank_val = int(c.get("rank") or idx)
                close_val = float(c.get("latest_close") or fac.get("latest_close") or 0.0)
                pct_1d = c.get("pct_chg_1d", fac.get("pct_chg_1d"))
                bias_5 = c.get("bias_ma5_pct", fac.get("bias_ma5_pct"))
                turn_1d = c.get("latest_turnover", fac.get("latest_turnover"))
                turn_5d = c.get("avg_turnover_5d", fac.get("avg_turnover_5d"))
                hot_rk = c.get("hot_rank", fac.get("hot_rank"))
                sky_rk = c.get("skyrocket_rank", fac.get("skyrocket_rank"))
                mine_sc = c.get("mine_score", mine.get("score"))
                mine_tier = str(c.get("mine_risk_tier") or mine.get("risk_tier") or "unknown")
                zs_pos = str(c.get("zs_position_label") or cz_daily.get("zs_position_label") or "")
                rows.append(
                    (
                        dt,
                        norm_sym,
                        str(c.get("name") or norm_sym),
                        rank_val,
                        float(c.get("final_score") or 0.0),
                        close_val,
                        None if pct_1d is None else float(pct_1d),
                        None if bias_5 is None else float(bias_5),
                        None if turn_1d is None else float(turn_1d),
                        None if turn_5d is None else float(turn_5d),
                        str(c.get("main_concept") or fac.get("main_concept") or "非主线"),
                        None if hot_rk is None else int(hot_rk),
                        None if sky_rk is None else int(sky_rk),
                        None if mine_sc is None else float(mine_sc),
                        mine_tier,
                        zs_pos,
                        1 if is_offline_backfill else 0,
                        now,
                    )
                )
            if rows:
                conn.executemany(
                    """
                    INSERT INTO funnel_top20_history (
                        as_of_date, symbol, stock_name, rank, final_score, close_price,
                        pct_chg_1d, bias_ma5_pct, latest_turnover, avg_turnover_5d,
                        main_concept, hot_rank, skyrocket_rank, mine_score, mine_risk_tier,
                        zs_position_label, is_offline_backfill, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def list_funnel_top20_dates(self) -> List[str]:
        """返回已落库主线 Top 20 历史快照的全部交易日列表（降序）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT as_of_date FROM funnel_top20_history ORDER BY as_of_date DESC"
            ).fetchall()
        return [str(r["as_of_date"]) for r in rows]

    def list_funnel_top20_history(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        symbol: str | None = None,
    ) -> List[Dict[str, Any]]:
        """按日期区间或标的读取主线 Top 20 历史归档记录（按日期升序、排名升序）。"""
        clauses: List[str] = []
        params: List[Any] = []
        if start_date:
            clauses.append("as_of_date >= ?")
            params.append(str(start_date).strip()[:10])
        if end_date:
            clauses.append("as_of_date <= ?")
            params.append(str(end_date).strip()[:10])
        if symbol:
            clauses.append("symbol = ?")
            params.append(normalize_symbol(symbol))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM funnel_top20_history
            {where_sql}
            ORDER BY as_of_date ASC, rank ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_offline_backfill"] = bool(item["is_offline_backfill"])
            out.append(item)
        return out

    def compute_top20_appearance_stats(
        self,
        as_of_date: str,
        *,
        symbols: Sequence[str] | None = None,
        short_window: int = 10,
        long_window: int = 20,
        current_candidates: Sequence[Dict[str, Any]] | None = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        严格零未来函数计算指定交易日（及之前）每只标的主线 Top 20 入选频次与排名轨迹：
        - short_window=10：主展示窗口（近 10 个交易日，识别情绪龙头与回踩二波）；
        - long_window=20：跨月轨迹窗口（悬停展示历史入选日期、历次排名与首登至今涨幅）；
        - 分层规则：first(10日1次) / golden(10日2~4次) / veteran(10日>=5次)。
        """
        target_dt = str(as_of_date or "").strip()[:10]
        if not target_dt:
            return {}

        short_w = max(1, int(short_window))
        long_w = max(short_w, int(long_window))

        with self._connect() as conn:
            date_rows = conn.execute(
                """
                SELECT DISTINCT as_of_date FROM funnel_top20_history
                WHERE as_of_date <= ?
                ORDER BY as_of_date DESC
                LIMIT ?
                """,
                (target_dt, long_w + 5),
            ).fetchall()
            hist_dates_desc = [str(r["as_of_date"]) for r in date_rows]

            # 若当日候选尚未写入 DB，临时并入日期序列确保频次口径含当日
            if current_candidates and target_dt not in hist_dates_desc:
                hist_dates_desc = [target_dt] + hist_dates_desc

            long_dates_desc = hist_dates_desc[:long_w]
            short_dates_set = set(long_dates_desc[:short_w])
            long_dates_asc = list(reversed(long_dates_desc))
            long_min_dt = long_dates_asc[0] if long_dates_asc else target_dt

            hist_rows = conn.execute(
                """
                SELECT as_of_date, symbol, rank, close_price, final_score
                FROM funnel_top20_history
                WHERE as_of_date >= ? AND as_of_date <= ?
                ORDER BY as_of_date ASC, rank ASC
                """,
                (long_min_dt, target_dt),
            ).fetchall()

        # 按 symbol 聚合 (date -> record)
        by_sym: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in hist_rows:
            sym = str(r["symbol"])
            dt = str(r["as_of_date"])
            if dt not in long_dates_desc:
                continue
            by_sym.setdefault(sym, {})[dt] = {
                "date": dt,
                "rank": int(r["rank"]),
                "close": float(r["close_price"] or 0.0),
                "score": float(r["final_score"] or 0.0),
            }

        # 融合传入的当日实时候选（当日若尚未落库则补齐，已落库则以最新传入排名/价格为准）
        if current_candidates:
            for idx, c in enumerate(current_candidates, start=1):
                raw_sym = str(c.get("symbol") or "").strip()
                if not raw_sym:
                    continue
                sym = normalize_symbol(raw_sym)
                by_sym.setdefault(sym, {})[target_dt] = {
                    "date": target_dt,
                    "rank": int(c.get("rank") or idx),
                    "close": float(c.get("latest_close") or 0.0),
                    "score": float(c.get("final_score") or 0.0),
                }

        target_syms = (
            [normalize_symbol(s) for s in symbols if str(s or "").strip()]
            if symbols is not None
            else sorted(by_sym.keys())
        )

        # 构造截至 target_dt 的倒序交易日列表，用于计算连续上榜天数
        actual_short_days = len(short_dates_set)
        actual_long_days = len(long_dates_desc)
        result: Dict[str, Dict[str, Any]] = {}
        for sym in target_syms:
            date_map = by_sym.get(sym, {})
            trail = [date_map[d] for d in long_dates_asc if d in date_map]
            appear_20d = len(trail)
            appear_10d = sum(1 for item in trail if item["date"] in short_dates_set)

            # 连续上榜天数（从 target_dt 往回连续命中）
            consec = 0
            for d in long_dates_desc:
                if d in date_map:
                    consec += 1
                else:
                    break

            cur_rec = date_map.get(target_dt)
            prev_recs = [item for item in trail if item["date"] < target_dt]
            prev_rank = int(prev_recs[-1]["rank"]) if prev_recs else None
            rank_delta = (
                int(prev_rank - int(cur_rec["rank"]))
                if (cur_rec is not None and prev_rank is not None)
                else None
            )

            first_rec = trail[0] if trail else None
            first_date = first_rec["date"] if first_rec else None
            first_price = float(first_rec["close"]) if first_rec else None
            cur_price = float(cur_rec["close"]) if cur_rec else (float(trail[-1]["close"]) if trail else None)
            gain_since_first = (
                round((cur_price / first_price - 1.0) * 100.0, 2)
                if (first_price and first_price > 0 and cur_price and cur_price > 0)
                else None
            )

            if appear_10d >= 5:
                tier = "veteran"
                tier_label = f"连续老龙(10日{appear_10d}次·防追高)"
            elif appear_10d >= 2:
                tier = "golden"
                tier_label = f"重复上榜(10日{appear_10d}次)"
            else:
                tier = "first"
                tier_label = "首次上榜(首选)"

            result[sym] = {
                "symbol": sym,
                "as_of_date": target_dt,
                "appear_10d": appear_10d,
                "appear_20d": appear_20d,
                "consecutive_days": consec,
                "prev_rank": prev_rank,
                "rank_delta": rank_delta,
                "freq_tier": tier,
                "freq_label": tier_label,
                "first_seen_date_20d": first_date,
                "first_seen_price_20d": first_price,
                "gain_since_first_seen_pct": gain_since_first,
                "window_10d_days": actual_short_days,
                "window_20d_days": actual_long_days,
                "history_trail": trail,
            }
        return result

    # =====================================================================
    # 领涨主线 Top 15 × 概念内 Top 10 每日双表归档与持续性/共振统计（零未来函数）
    # =====================================================================
    def save_hot_concept_top10_snapshot(
        self,
        as_of_date: str,
        concepts: Sequence[Dict[str, Any]],
        flat_records: Sequence[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        按交易日原子落库领涨主线 Top 15 概念表与各概念 Top 10 股票表。
        同日重跑先删除当日旧快照再批量写入，确保无历史残留僵尸行。
        """
        dt = str(as_of_date or "").strip()[:10]
        if not dt or not concepts:
            return {"as_of_date": dt, "concept_rows": 0, "stock_rows": 0}

        now = datetime.now(TZ_SH).isoformat(timespec="seconds")
        concept_rows: List[tuple] = []
        stock_rows: List[tuple] = []
        seen_concepts: set[str] = set()
        seen_stock_keys: set[tuple[str, str]] = set()

        def _append_stock_row(item: Dict[str, Any], default_c_code: str, default_c_name: str, default_c_rank: int, default_rk: int) -> None:
            raw_sym = str(item.get("symbol") or "").strip()
            c_name = str(item.get("concept_name") or default_c_name).strip()
            if not raw_sym or not c_name:
                return
            norm_sym = normalize_symbol(raw_sym)
            key = (c_name, norm_sym)
            if key in seen_stock_keys:
                return
            seen_stock_keys.add(key)

            def _opt_float(v: Any) -> float | None:
                if v is None:
                    return None
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None

            def _opt_int(v: Any) -> int | None:
                if v is None:
                    return None
                try:
                    iv = int(v)
                    return iv if iv > 0 else None
                except (TypeError, ValueError):
                    return None

            v2_tags = item.get("v2_reject_tags")
            if not isinstance(v2_tags, list):
                v2_tags = []
            matched_c = item.get("matched_concepts")
            if not isinstance(matched_c, list):
                matched_c = [c_name]
            top10_c = item.get("top10_concepts")
            if not isinstance(top10_c, list):
                top10_c = [c_name]

            stock_rows.append(
                (
                    dt,
                    str(item.get("concept_code") or default_c_code),
                    c_name,
                    int(item.get("concept_rank") or default_c_rank),
                    int(item.get("rank_in_concept") or default_rk),
                    norm_sym,
                    str(item.get("stock_name") or item.get("name") or norm_sym),
                    float(item.get("mainline_score") or 0.0),
                    float(item.get("close_price") or item.get("latest_close") or 0.0),
                    _opt_float(item.get("pct_chg_1d")),
                    _opt_float(item.get("ret_5d_pct")),
                    _opt_float(item.get("rps_5")),
                    _opt_float(item.get("rps_20")),
                    _opt_float(item.get("rps_60")),
                    _opt_float(item.get("latest_turnover")),
                    _opt_float(item.get("avg_turnover_5d")),
                    _opt_float(item.get("bias_ma5_pct")),
                    _opt_float(item.get("vol_ratio_5_20")),
                    _opt_float(item.get("median_amount_20d_yi")),
                    _opt_float(item.get("cyq_score")),
                    _opt_float(item.get("czsc_score")),
                    str(item.get("zs_position_label") or ""),
                    1 if bool(item.get("v2_qualified", False)) else 0,
                    json.dumps(v2_tags, ensure_ascii=False),
                    max(1, int(item.get("cross_concept_count") or len(top10_c) or 1)),
                    json.dumps(matched_c, ensure_ascii=False),
                    json.dumps(top10_c, ensure_ascii=False),
                    _opt_int(item.get("hot_rank")),
                    _opt_int(item.get("skyrocket_rank")),
                    _opt_float(item.get("mine_score")),
                    str(item.get("mine_risk_tier") or "unknown"),
                    int(item.get("planned_shares") or 0),
                    float(item.get("capital_utilization_pct") or 0.0),
                    now,
                )
            )

        for idx, c in enumerate(concepts, start=1):
            c_name = str(c.get("concept_name") or c.get("name") or "").strip()
            if not c_name or c_name in seen_concepts:
                continue
            seen_concepts.add(c_name)
            c_code = str(c.get("concept_code") or c.get("index_code") or "").strip()
            c_rank = int(c.get("concept_rank") or idx)
            c_items = c.get("items") if isinstance(c.get("items"), list) else []
            concept_rows.append(
                (
                    dt,
                    c_code,
                    c_name,
                    c_rank,
                    float(c.get("ret_5d_pct") or 0.0),
                    int(c.get("constituent_total") or 0),
                    int(c.get("mainboard_count") or 0),
                    int(c.get("qualified_count") or 0),
                    int(c.get("top10_count") if c.get("top10_count") is not None else len(c_items)),
                    str(c.get("source_status") or "ths"),
                    now,
                )
            )
            if flat_records is None:
                for rk, it in enumerate(c_items, start=1):
                    if isinstance(it, dict):
                        _append_stock_row(it, c_code, c_name, c_rank, rk)

        if flat_records is not None:
            for rk, it in enumerate(flat_records, start=1):
                if isinstance(it, dict):
                    _append_stock_row(
                        it,
                        str(it.get("concept_code") or ""),
                        str(it.get("concept_name") or ""),
                        int(it.get("concept_rank") or 1),
                        int(it.get("rank_in_concept") or rk),
                    )

        with self._connect() as conn:
            conn.execute("DELETE FROM hot_concept_daily_history WHERE as_of_date = ?", (dt,))
            conn.execute("DELETE FROM hot_concept_top10_history WHERE as_of_date = ?", (dt,))
            if concept_rows:
                conn.executemany(
                    """
                    INSERT INTO hot_concept_daily_history (
                        as_of_date, concept_code, concept_name, concept_rank, ret_5d_pct,
                        constituent_total, mainboard_count, qualified_count, top10_count,
                        source_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    concept_rows,
                )
            if stock_rows:
                conn.executemany(
                    """
                    INSERT INTO hot_concept_top10_history (
                        as_of_date, concept_code, concept_name, concept_rank, rank_in_concept,
                        symbol, stock_name, mainline_score, close_price, pct_chg_1d, ret_5d_pct,
                        rps_5, rps_20, rps_60, latest_turnover, avg_turnover_5d, bias_ma5_pct,
                        vol_ratio_5_20, median_amount_20d_yi, cyq_score, czsc_score,
                        zs_position_label, v2_qualified, v2_reject_tags_json,
                        cross_concept_count, matched_concepts_json, top10_concepts_json,
                        hot_rank, skyrocket_rank, mine_score, mine_risk_tier,
                        planned_shares, capital_utilization_pct, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    stock_rows,
                )

        return {
            "as_of_date": dt,
            "concept_rows": len(concept_rows),
            "stock_rows": len(stock_rows),
        }

    def list_hot_concept_dates(self) -> List[str]:
        """返回已落库主线 Top 15 历史快照的全部交易日列表（降序）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT as_of_date FROM hot_concept_daily_history ORDER BY as_of_date DESC"
            ).fetchall()
        return [str(r["as_of_date"]) for r in rows]

    def list_hot_concept_daily_history(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        concept_name: str | None = None,
    ) -> List[Dict[str, Any]]:
        """按日期区间或概念名称读取领涨主线 Top 15 每日归档记录（按日期升序、排名升序）。"""
        clauses: List[str] = []
        params: List[Any] = []
        if start_date:
            clauses.append("as_of_date >= ?")
            params.append(str(start_date).strip()[:10])
        if end_date:
            clauses.append("as_of_date <= ?")
            params.append(str(end_date).strip()[:10])
        if concept_name:
            clauses.append("concept_name = ?")
            params.append(str(concept_name).strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM hot_concept_daily_history
            {where_sql}
            ORDER BY as_of_date ASC, concept_rank ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def list_hot_concept_top10_history(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        concept_name: str | None = None,
        symbol: str | None = None,
    ) -> List[Dict[str, Any]]:
        """按日期区间、概念名称或股票代码读取主线概念 Top 10 历史记录（自动解析 JSON 字段）。"""
        clauses: List[str] = []
        params: List[Any] = []
        if start_date:
            clauses.append("as_of_date >= ?")
            params.append(str(start_date).strip()[:10])
        if end_date:
            clauses.append("as_of_date <= ?")
            params.append(str(end_date).strip()[:10])
        if concept_name:
            clauses.append("concept_name = ?")
            params.append(str(concept_name).strip())
        if symbol:
            clauses.append("symbol = ?")
            params.append(normalize_symbol(symbol))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM hot_concept_top10_history
            {where_sql}
            ORDER BY as_of_date ASC, concept_rank ASC, rank_in_concept ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["v2_qualified"] = bool(item.get("v2_qualified"))
            for json_col, clean_key in (
                ("v2_reject_tags_json", "v2_reject_tags"),
                ("matched_concepts_json", "matched_concepts"),
                ("top10_concepts_json", "top10_concepts"),
            ):
                raw_j = item.pop(json_col, "[]")
                try:
                    parsed = json.loads(raw_j) if raw_j else []
                    item[clean_key] = parsed if isinstance(parsed, list) else []
                except json.JSONDecodeError:
                    item[clean_key] = []
            item["name"] = item.get("stock_name") or item.get("symbol")
            item["latest_close"] = item.get("close_price")
            out.append(item)
        return out

    def compute_hot_concept_persistence(
        self,
        as_of_date: str,
        *,
        short_window: int = 10,
    ) -> Dict[str, Any]:
        """
        严格零未来函数（仅使用 as_of_date 及之前的归档日）计算主线持续性与个股上榜频次：
        - 概念近 N 日上榜天数、连续霸榜天数（streak_days）与平均排名；
        - 个股在当前概念内近 N 日上榜频次与跨全部主线总上榜天数；
        - 近 N 日霸榜概念总榜（concept_leaderboard_10d）。
        """
        target_dt = str(as_of_date or "").strip()[:10]
        if not target_dt:
            return {
                "as_of_date": "",
                "window_days": 0,
                "concept_stats": {},
                "symbol_concept_stats": {},
                "symbol_global_stats": {},
                "concept_leaderboard_10d": [],
            }
        win = max(1, int(short_window))
        with self._connect() as conn:
            date_rows = conn.execute(
                """
                SELECT DISTINCT as_of_date FROM hot_concept_daily_history
                WHERE as_of_date <= ?
                ORDER BY as_of_date DESC
                LIMIT ?
                """,
                (target_dt, win),
            ).fetchall()
            win_dates_desc = [str(r["as_of_date"]) for r in date_rows]
            if not win_dates_desc:
                return {
                    "as_of_date": target_dt,
                    "window_days": 0,
                    "concept_stats": {},
                    "symbol_concept_stats": {},
                    "symbol_global_stats": {},
                    "concept_leaderboard_10d": [],
                }
            min_dt = win_dates_desc[-1]
            c_rows = conn.execute(
                """
                SELECT as_of_date, concept_code, concept_name, concept_rank, ret_5d_pct, top10_count, source_status
                FROM hot_concept_daily_history
                WHERE as_of_date >= ? AND as_of_date <= ?
                ORDER BY as_of_date ASC, concept_rank ASC
                """,
                (min_dt, target_dt),
            ).fetchall()
            s_rows = conn.execute(
                """
                SELECT as_of_date, concept_name, rank_in_concept, symbol
                FROM hot_concept_top10_history
                WHERE as_of_date >= ? AND as_of_date <= ?
                ORDER BY as_of_date ASC, concept_rank ASC, rank_in_concept ASC
                """,
                (min_dt, target_dt),
            ).fetchall()

        win_dates_set = set(win_dates_desc)
        # 1. 概念持续性统计
        by_concept: Dict[str, Dict[str, Dict[str, Any]]] = {}
        concept_meta_latest: Dict[str, Dict[str, Any]] = {}
        for r in c_rows:
            dt = str(r["as_of_date"])
            if dt not in win_dates_set:
                continue
            cname = str(r["concept_name"])
            entry = {
                "date": dt,
                "rank": int(r["concept_rank"]),
                "ret_5d_pct": float(r["ret_5d_pct"] or 0.0),
                "top10_count": int(r["top10_count"] or 0),
                "concept_code": str(r["concept_code"] or ""),
                "source_status": str(r["source_status"] or "ths"),
            }
            by_concept.setdefault(cname, {})[dt] = entry
            concept_meta_latest[cname] = entry

        concept_stats: Dict[str, Dict[str, Any]] = {}
        leaderboard: List[Dict[str, Any]] = []
        for cname, dt_map in by_concept.items():
            appear_cnt = len(dt_map)
            streak = 0
            for d in win_dates_desc:
                if d in dt_map:
                    streak += 1
                else:
                    break
            avg_rank = round(sum(x["rank"] for x in dt_map.values()) / max(1, appear_cnt), 2)
            latest_info = concept_meta_latest[cname]
            in_today = target_dt in dt_map
            stat_obj = {
                "concept_name": cname,
                "concept_code": latest_info["concept_code"],
                "appear_10d": appear_cnt,
                "streak_days": streak,
                "avg_rank_10d": avg_rank,
                "in_latest_top15": in_today,
                "latest_date": latest_info["date"],
                "latest_rank": latest_info["rank"],
                "latest_ret_5d_pct": latest_info["ret_5d_pct"],
                "window_days": len(win_dates_desc),
                "history_dates": sorted(dt_map.keys()),
            }
            concept_stats[cname] = stat_obj
            leaderboard.append(stat_obj)

        leaderboard.sort(
            key=lambda x: (
                int(x["appear_10d"]),
                int(x["streak_days"]),
                1 if x["in_latest_top15"] else 0,
                -float(x["avg_rank_10d"]),
            ),
            reverse=True,
        )

        # 2. 个股在概念内 & 跨主线近 N 日频次统计
        by_sym_concept: Dict[tuple[str, str], Dict[str, int]] = {}
        by_sym_global: Dict[str, Dict[str, List[str]]] = {}
        for r in s_rows:
            dt = str(r["as_of_date"])
            if dt not in win_dates_set:
                continue
            cname = str(r["concept_name"])
            sym = str(r["symbol"])
            rk = int(r["rank_in_concept"])
            by_sym_concept.setdefault((cname, sym), {})[dt] = rk
            by_sym_global.setdefault(sym, {}).setdefault(dt, []).append(cname)

        symbol_concept_stats: Dict[tuple[str, str], Dict[str, Any]] = {}
        for key, dt_rk_map in by_sym_concept.items():
            streak = 0
            for d in win_dates_desc:
                if d in dt_rk_map:
                    streak += 1
                else:
                    break
            symbol_concept_stats[key] = {
                "appear_10d": len(dt_rk_map),
                "streak_days": streak,
                "best_rank_10d": min(dt_rk_map.values()),
            }

        symbol_global_stats: Dict[str, Dict[str, Any]] = {}
        for sym, dt_concepts in by_sym_global.items():
            streak = 0
            for d in win_dates_desc:
                if d in dt_concepts:
                    streak += 1
                else:
                    break
            all_c: List[str] = []
            for cl in dt_concepts.values():
                for cn in cl:
                    if cn not in all_c:
                        all_c.append(cn)
            symbol_global_stats[sym] = {
                "appear_10d_days": len(dt_concepts),
                "streak_days": streak,
                "concepts_10d": all_c,
            }

        return {
            "as_of_date": target_dt,
            "window_days": len(win_dates_desc),
            "concept_stats": concept_stats,
            "symbol_concept_stats": symbol_concept_stats,
            "symbol_global_stats": symbol_global_stats,
            "concept_leaderboard_10d": leaderboard[:25],
        }

    def get_hot_concept_snapshot(
        self,
        as_of_date: str | None = None,
        *,
        short_window: int = 10,
    ) -> Dict[str, Any]:
        """
        读取指定交易日（默认最新归档日）的领涨主线 Top 15 × 概念 Top 10 完整快照，
        并自动注入概念连榜/10日上榜数、个股概念内10日频次与当日跨主线共振总榜。
        """
        avail_dates = self.list_hot_concept_dates()
        target_dt = (as_of_date or "").strip()[:10] or (avail_dates[0] if avail_dates else "")
        if not target_dt or target_dt not in avail_dates:
            return {
                "status": "empty",
                "as_of_date": target_dt or None,
                "available_dates": avail_dates,
                "window_days": 0,
                "concepts": [],
                "cross_concept_leaders": [],
                "concept_leaderboard_10d": [],
                "summary": {
                    "concept_count": 0,
                    "unique_symbols_count": 0,
                    "v2_qualified_unique_count": 0,
                    "multi_concept_symbols_count": 0,
                },
            }

        c_rows = self.list_hot_concept_daily_history(start_date=target_dt, end_date=target_dt)
        s_rows = self.list_hot_concept_top10_history(start_date=target_dt, end_date=target_dt)
        pers = self.compute_hot_concept_persistence(target_dt, short_window=short_window)
        c_stats = pers["concept_stats"]
        sc_stats = pers["symbol_concept_stats"]
        sg_stats = pers["symbol_global_stats"]

        items_by_concept: Dict[str, List[Dict[str, Any]]] = {}
        leader_by_sym: Dict[str, Dict[str, Any]] = {}

        for it in s_rows:
            cname = str(it["concept_name"])
            sym = str(it["symbol"])
            sc_st = sc_stats.get((cname, sym), {})
            sg_st = sg_stats.get(sym, {})
            enriched = {
                **it,
                "appear_10d_in_concept": int(sc_st.get("appear_10d", 1)),
                "streak_in_concept": int(sc_st.get("streak_days", 1)),
                "appear_10d_any_mainline": int(sg_st.get("appear_10d_days", 1)),
                "streak_any_mainline": int(sg_st.get("streak_days", 1)),
                "low_utilization_warning": bool(
                    float(it.get("capital_utilization_pct") or 0.0) > 0.0
                    and float(it.get("capital_utilization_pct") or 0.0) < 0.75
                ),
            }
            items_by_concept.setdefault(cname, []).append(enriched)

            prev = leader_by_sym.get(sym)
            if prev is None or (
                float(enriched.get("mainline_score") or 0.0),
                -int(enriched.get("rank_in_concept") or 99),
                -int(enriched.get("concept_rank") or 99),
            ) > (
                float(prev.get("mainline_score") or 0.0),
                -int(prev.get("best_rank_in_concept") or 99),
                -int(prev.get("best_concept_rank") or 99),
            ):
                best_rk = min(int(prev["best_rank_in_concept"]), int(enriched["rank_in_concept"])) if prev else int(enriched["rank_in_concept"])
                best_c_rk = min(int(prev["best_concept_rank"]), int(enriched["concept_rank"])) if prev else int(enriched["concept_rank"])
                leader_by_sym[sym] = {
                    **enriched,
                    "best_rank_in_concept": best_rk,
                    "best_concept_rank": best_c_rk,
                    "primary_concept": cname,
                }
            else:
                prev["best_rank_in_concept"] = min(int(prev["best_rank_in_concept"]), int(enriched["rank_in_concept"]))
                prev["best_concept_rank"] = min(int(prev["best_concept_rank"]), int(enriched["concept_rank"]))

        concepts_out: List[Dict[str, Any]] = []
        for c in c_rows:
            cname = str(c["concept_name"])
            cst = c_stats.get(cname, {})
            c_items = items_by_concept.get(cname, [])
            concepts_out.append(
                {
                    **c,
                    "name": cname,
                    "index_code": c.get("concept_code") or "",
                    "appear_10d": int(cst.get("appear_10d", 1)),
                    "streak_days": int(cst.get("streak_days", 1)),
                    "avg_rank_10d": float(cst.get("avg_rank_10d", c.get("concept_rank", 1))),
                    "v2_qualified_count": sum(1 for x in c_items if x.get("v2_qualified")),
                    "items": c_items,
                }
            )

        cross_leaders = sorted(
            leader_by_sym.values(),
            key=lambda x: (
                int(x.get("cross_concept_count") or 1),
                float(x.get("mainline_score") or 0.0),
                -int(x.get("best_rank_in_concept") or 99),
                float(x.get("rps_20") or 0.0),
            ),
            reverse=True,
        )
        for idx, ld in enumerate(cross_leaders, start=1):
            ld["resonance_rank"] = idx

        return {
            "status": "ok",
            "as_of_date": target_dt,
            "available_dates": avail_dates,
            "window_days": int(pers["window_days"]),
            "concepts": concepts_out,
            "cross_concept_leaders": cross_leaders[:50],
            "concept_leaderboard_10d": pers["concept_leaderboard_10d"],
            "summary": {
                "concept_count": len(concepts_out),
                "unique_symbols_count": len(leader_by_sym),
                "v2_qualified_unique_count": sum(1 for v in leader_by_sym.values() if v.get("v2_qualified")),
                "multi_concept_symbols_count": sum(
                    1 for v in leader_by_sym.values() if int(v.get("cross_concept_count") or 1) >= 2
                ),
            },
        }
