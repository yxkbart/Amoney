"""大盘宽基体制刷新、历史冗余安全清理与独立打板观察雷达领域服务。"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.czsc_engine.funnel import _load_latest_cached_stock_names
from src.data.market_regime import (
    BROAD_INDEX_BENCHMARKS,
    evaluate_market_regime_from_bars,
)
from src.data.normalizer import normalize_symbol, to_plain_code
from src.data.providers.fuyao_provider import FuyaoProvider, ms_to_shanghai_date_str
from src.data.universe import UniversePolicy, check_symbol_allowed
from src.factors.intraday_surge import (
    compute_local_stock_baselines,
    evaluate_intraday_surge_snapshots,
)
from src.factors.limit_up import evaluate_limit_up_pool, time_to_minutes

from .context import (
    _CHART_DATE_RE,
    _DATE_DIR_RE,
    TZ_SH,
    ServiceContext,
    _atomic_write_json,
    _now_sh_iso,
)

logger = logging.getLogger(__name__)


class RadarService:
    """负责五大宽基大盘体制水位刷新、历史数据安全清理与独立反量化打板观察雷达。"""

    def __init__(self, ctx: ServiceContext) -> None:
        self.ctx = ctx

    def refresh_market_regime(self, offline: bool = False) -> Dict[str, Any]:
        """
        拉取沪深 300、上证、深成指、创业板、中证 500 五大宽基日 K，
        计算各宽基 MA20 位置与站上家数，生成绿/黄/红大盘水位状态并缓存落盘。
        """
        t0 = time.perf_counter()
        now_sh = datetime.now(TZ_SH)
        end_date = now_sh.strftime("%Y-%m-%d")
        start_date = (now_sh - timedelta(days=140)).strftime("%Y-%m-%d")

        codes = [sym for sym, _ in BROAD_INDEX_BENCHMARKS]
        bars_map: Dict[str, pd.DataFrame] = {}
        provider_map: Dict[str, str] = {}
        errors: List[str] = []

        # 1. 优先一次批量请求 Fuyao 指数日 K（5 大宽基只需 1 次请求）
        if not offline:
            fuyao_client, owns_fuyao = self.ctx.build_fuyao_client()
            if fuyao_client is not None:
                try:
                    batch_dfs = fuyao_client.fetch_index_daily_bars_batch(
                        symbols=codes,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    for sym, df in batch_dfs.items():
                        if df is not None and not df.empty:
                            bars_map[sym] = df
                            provider_map[sym] = "fuyao"
                            try:
                                self.ctx.bench_store.save_bars(df, symbol=sym)
                            except Exception as exc:
                                logger.warning("缓存宽基 %s Parquet 失败: %s", sym, exc)
                except Exception as exc:
                    errors.append(f"fuyao_batch: {exc}")
                    logger.warning("Fuyao 批量拉取宽基指数失败，将逐只降级: %s", exc)
                finally:
                    if owns_fuyao:
                        fuyao_client.close()

        # 2. 对未命中的宽基逐只降级（BenchmarkStore: Fuyao单指 → AkShare → Baostock → 本地缓存）
        for sym, _ in BROAD_INDEX_BENCHMARKS:
            if sym in bars_map and not bars_map[sym].empty:
                continue
            sync_res = self.ctx.bench_store.sync_benchmark(
                symbol=sym,
                start_date=start_date,
                end_date=end_date,
                offline=offline,
                force_refresh=not offline,
            )
            df = self.ctx.bench_store.load_bars(symbol=sym, start_date=start_date, end_date=end_date)
            if not df.empty:
                bars_map[sym] = df
                provider_map[sym] = str(sync_res.get("provider") or "local_parquet")
            elif sync_res.get("errors"):
                errors.extend([f"{sym}: {e}" for e in sync_res["errors"]])

        # 3. 复用共享大盘体制评估引擎计算各宽基 MA5 / MA20 / MA60 与三档门控水位
        payload = evaluate_market_regime_from_bars(
            bars_map=bars_map,
            provider_map=provider_map,
            as_of_date=None,
            errors=errors,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )

        if int(payload.get("valid_indices") or 0) > 0:
            _atomic_write_json(self.ctx.settings.data_store_dir / "market_regime_latest.json", payload)
        return payload

    def cleanup_history(
        self,
        keep_chart_days: int = 3,
        keep_cache_days: int = 3,
        clear_mock_recs: bool = False,
    ) -> Dict[str, Any]:
        """
        一键安全清理历史冗余文件：
        1. 清理 data_store/cache/<ns>/<YYYY-MM-DD> 中早于最近 keep_cache_days 个日期的按日缓存；
        2. 清理 data_store/charts/*_YYYY-MM-DD.html 中早于最近 keep_chart_days 个交易日/图表日的旧 HTML 图；
        3. 若 clear_mock_recs=True，仅清除 SQLite 中 is_mock=1 的演练记录（及 is_mock=True 的 ai_decisions.json）；
        严格保护红线：绝不删除任何 data_store/parquet/ 真实行情与 is_mock=0 真实推荐记录！
        """
        cfg = self.ctx.settings
        keep_charts = max(0, int(keep_chart_days))
        keep_cache = max(0, int(keep_cache_days))

        deleted_cache_files = 0
        deleted_cache_dirs = 0
        freed_cache_bytes = 0
        deleted_cache_items: List[str] = []

        # 1. 清理过期按日缓存（仅扫描 cache_dir/<namespace>/<YYYY-MM-DD>）
        cache_root = cfg.cache_dir
        if cache_root.exists():
            for ns_dir in sorted(cache_root.iterdir()):
                if not ns_dir.is_dir():
                    continue
                date_dirs = sorted(
                    [d for d in ns_dir.iterdir() if d.is_dir() and _DATE_DIR_RE.match(d.name)],
                    key=lambda p: p.name,
                    reverse=True,
                )
                to_remove = date_dirs[keep_cache:] if keep_cache > 0 else date_dirs
                for old_dir in to_remove:
                    dir_files = [f for f in old_dir.rglob("*") if f.is_file()]
                    dir_bytes = sum(f.stat().st_size for f in dir_files if f.exists())
                    shutil.rmtree(old_dir, ignore_errors=False)
                    deleted_cache_files += len(dir_files)
                    deleted_cache_dirs += 1
                    freed_cache_bytes += dir_bytes
                    deleted_cache_items.append(f"{ns_dir.name}/{old_dir.name}")

        # 2. 清理超过近 N 个交易日的旧 HTML 缠论图（仅处理 charts_dir/*.html）
        charts_root = cfg.charts_dir
        deleted_chart_files = 0
        kept_chart_files = 0
        freed_chart_bytes = 0
        deleted_charts_list: List[str] = []
        chart_cutoff_date: Optional[str] = None

        if charts_root.exists():
            html_files = sorted(charts_root.glob("*.html"))
            parsed_charts: List[Tuple[Path, Optional[str]]] = []
            chart_dates_set: set[str] = set()
            for f in html_files:
                m = _CHART_DATE_RE.search(f.name)
                dt_str = m.group(1) if m else None
                parsed_charts.append((f, dt_str))
                if dt_str:
                    chart_dates_set.add(dt_str)

            recent_trade_days = self.ctx.get_recent_trading_days(limit=max(10, keep_charts + 5))
            if keep_charts > 0:
                if len(recent_trade_days) >= keep_charts:
                    chart_cutoff_date = recent_trade_days[keep_charts - 1]
                elif chart_dates_set:
                    sorted_chart_dates = sorted(chart_dates_set, reverse=True)
                    idx = min(keep_charts - 1, len(sorted_chart_dates) - 1)
                    chart_cutoff_date = sorted_chart_dates[idx]

            for f, dt_str in parsed_charts:
                if dt_str is None:
                    kept_chart_files += 1
                    continue
                should_delete = (keep_charts == 0) or (
                    chart_cutoff_date is not None and dt_str < chart_cutoff_date
                )
                if should_delete:
                    sz = f.stat().st_size if f.exists() else 0
                    f.unlink(missing_ok=True)
                    deleted_chart_files += 1
                    freed_chart_bytes += sz
                    deleted_charts_list.append(f.name)
                else:
                    kept_chart_files += 1

        # 3. 可选清除 is_mock=1 演练记录（严格保留 is_mock=0 真实推荐）
        real_recs_before = len(self.ctx.rec_repo.list_recommendations(include_mock=False))
        mock_cleanup: Dict[str, Any] = {
            "enabled": bool(clear_mock_recs),
            "deleted_recommendations": 0,
            "deleted_evals": 0,
            "remaining_real_recommendations": real_recs_before,
            "removed_mock_ai_json": False,
        }
        if clear_mock_recs:
            db_res = self.ctx.rec_repo.delete_mock_recommendations()
            mock_cleanup.update(db_res)
            ai_json_path = cfg.data_store_dir / "ai_decisions.json"
            if ai_json_path.exists():
                ai_data = self.ctx.read_json_if_exists(ai_json_path)
                if ai_data.get("is_mock") is True:
                    ai_json_path.unlink(missing_ok=True)
                    mock_cleanup["removed_mock_ai_json"] = True

        total_freed_bytes = freed_cache_bytes + freed_chart_bytes
        return {
            "status": "ok",
            "cleaned_at": _now_sh_iso(),
            "params": {
                "keep_chart_days": keep_charts,
                "keep_cache_days": keep_cache,
                "clear_mock_recs": bool(clear_mock_recs),
            },
            "cache_cleanup": {
                "deleted_dirs": deleted_cache_dirs,
                "deleted_files": deleted_cache_files,
                "freed_kb": round(freed_cache_bytes / 1024.0, 2),
                "removed_buckets": deleted_cache_items,
            },
            "chart_cleanup": {
                "chart_cutoff_date": chart_cutoff_date,
                "deleted_files": deleted_chart_files,
                "kept_files": kept_chart_files,
                "freed_kb": round(freed_chart_bytes / 1024.0, 2),
                "removed_files": deleted_charts_list[:30],
            },
            "mock_cleanup": mock_cleanup,
            "total_deleted_files": deleted_cache_files + deleted_chart_files,
            "total_freed_kb": round(total_freed_bytes / 1024.0, 2),
            "protected": {
                "parquet_untouched": True,
                "real_recommendations_preserved": mock_cleanup["remaining_real_recommendations"],
            },
        }

    def get_limit_up_radar(self) -> Dict[str, Any]:
        """读取最新一次落盘的独立打板观察雷达结果；尚无缓存时返回标准空结构与大盘门控。"""
        cfg = self.ctx.settings
        path = self.ctx.limit_up_radar_path()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("has_data", True)
                    return data
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("读取打板观察雷达缓存失败: %s", exc)
        empty_eval = evaluate_limit_up_pool(
            [],
            {},
            sh_ret_pct=0.0,
            universe_policy=UniversePolicy.from_settings(cfg),
            risk_cfg=cfg.small_cap_risk,
            max_stock_price=cfg.max_stock_price,
            market_regime=self.ctx.load_market_regime_cache(),
        )
        return {
            "status": "empty",
            "has_data": False,
            "trade_date": None,
            "updated_at": None,
            "limit_stats": {},
            **empty_eval,
        }

    def _load_safe_float_shares_map(self, eff_date: str) -> Dict[str, float]:
        """纯离线加载截至 eff_date（零未来函数）的最新流通股本映射，用于补全涨停池真实换手率。"""
        adata_dir = Path(self.ctx.settings.cache_dir) / "adata"
        if not adata_dir.exists():
            return {}
        merged: Dict[str, float] = {}
        for p in sorted(adata_dir.glob("*/float_shares_map.parquet")):
            date_dir = p.parent.name
            if not _DATE_DIR_RE.match(date_dir) or date_dir > eff_date:
                continue
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty or "symbol" not in df.columns or "float_shares" not in df.columns:
                continue
            for sym, fs in zip(df["symbol"].astype(str), df["float_shares"]):
                if pd.notna(fs) and float(fs) > 0.0:
                    merged[sym] = float(fs)
        return merged

    def _load_safe_mainline_concepts_map(self, eff_date: str) -> Dict[str, List[str]]:
        """加载 eff_date 当日领涨主线 Top 15 概念归属映射，供打板黄金池标注主线共振。"""
        concept_map: Dict[str, List[str]] = {}

        def _add_entry(sym_raw: Any, cname_raw: Any) -> None:
            cname = str(cname_raw or "").strip()
            raw_sym = str(sym_raw or "").strip()
            if not cname or not raw_sym:
                return
            try:
                norm_sym = normalize_symbol(raw_sym)
            except ValueError:
                return
            bucket = concept_map.setdefault(norm_sym, [])
            if cname not in bucket:
                bucket.append(cname)

        snap = self.ctx.rec_repo.get_hot_concept_snapshot(as_of_date=eff_date, short_window=10)
        if snap.get("status") == "ok" and str(snap.get("as_of_date") or "")[:10] == eff_date:
            concepts = list(snap.get("concepts") or [])
            leaders = list(snap.get("cross_concept_leaders") or [])
        else:
            latest_ml = self.ctx.load_mainline_latest_file()
            if str(latest_ml.get("as_of_date") or "")[:10] == eff_date:
                concepts = list(latest_ml.get("concepts") or [])
                leaders = list(latest_ml.get("cross_concept_leaders") or [])
            else:
                concepts, leaders = [], []

        for c in concepts:
            cname = c.get("concept_name") or c.get("name") or ""
            for item in c.get("items") or []:
                _add_entry(item.get("symbol"), cname)
        for ld in leaders:
            sym = ld.get("symbol")
            for mc in ld.get("matched_concepts") or []:
                _add_entry(sym, mc)
        return concept_map

    @staticmethod
    def _parse_mine_df(symbol: str, df: pd.DataFrame) -> Dict[str, Any]:
        """从本地缓存的通达信扫雷明细表离线解析红黄牌与安全分（与 ADataClient 口径一致）。"""
        severe_keywords = ("退市", "财务造假", "非标", "保留意见", "无法表示意见", "否定意见", "资不抵债", "立案处罚")
        if df.empty:
            return {
                "symbol": symbol,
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
        severe_hits: List[str] = []
        for it in items:
            text = " ".join(str(it.get(k, "")) for k in ("f_type", "s_type", "t_type", "reason"))
            for kw in severe_keywords:
                if kw in text:
                    severe_hits.append(f"{kw}:{it.get('s_type') or it.get('f_type') or ''}")
                    break
        has_high_risk = (score_val < 55.0 or bool(severe_hits)) if score_val is not None else (len(items) > 0)
        return {
            "symbol": symbol,
            "status": "ok",
            "score": score_val,
            "risk_count": len(items),
            "has_high_risk": has_high_risk,
            "severe_hits": severe_hits,
            "risk_items": items,
        }

    def _load_cached_mine_summary(self, symbol: str, eff_date: str) -> Dict[str, Any] | None:
        """优先从本地 adata/<date<=eff_date>/mine_clearance_tdx_<code6>.parquet 读取离线扫雷摘要。"""
        adata_dir = Path(self.ctx.settings.cache_dir) / "adata"
        if not adata_dir.exists():
            return None
        code = to_plain_code(symbol)
        date_dirs = sorted(
            (d for d in adata_dir.iterdir() if d.is_dir() and _DATE_DIR_RE.match(d.name) and d.name <= eff_date),
            key=lambda p: p.name,
            reverse=True,
        )
        for d in date_dirs:
            pq_path = d / f"mine_clearance_tdx_{code}.parquet"
            if pq_path.exists():
                try:
                    df = pd.read_parquet(pq_path)
                    return self._parse_mine_df(symbol, df)
                except Exception:
                    continue
        return None

    @staticmethod
    def _filter_non_intraday_trap_symbols(
        pool_items: List[Dict[str, Any]],
        bars_by_symbol: Dict[str, pd.DataFrame],
        target_syms: List[str],
        sh_ret_pct: float,
    ) -> List[str]:
        """预筛未触发日内明显死亡雷区（尾盘/大盘强多炸板/非龙一字/20cm剧震/超薄封成比）的候选列表，控制排雷接口调用量。"""
        by_sym: Dict[str, Dict[str, Any]] = {}
        for item in pool_items:
            raw_code = str(item.get("thscode") or item.get("symbol") or "").strip()
            if not raw_code:
                continue
            try:
                by_sym[normalize_symbol(raw_code)] = item
            except ValueError:
                continue

        shortlist: List[str] = []
        for sym in target_syms:
            item = by_sym.get(sym)
            df_sym = bars_by_symbol.get(sym)
            if item is None or df_sym is None or len(df_sym) < 2:
                continue
            tail2 = df_sym.sort_values("dt").tail(2)
            pc = float(tail2.iloc[0]["close"])
            last = tail2.iloc[1]
            h, l, o = float(last["high"]), float(last["low"]), float(last["open"])
            amp_pct = (h - l) / pc * 100.0 if pc > 0 else 0.0
            turn_yi = float(last.get("amount") or 0.0) / 1e8
            is_one_word = (abs(o - h) < 1e-6 and abs(l - h) < 1e-6) or amp_pct < 0.3
            lu_min = time_to_minutes(str(item.get("limit_up_time") or ""))
            open_times = int(item.get("open_times") or 0)
            board_cnt = int(item.get("continue_day_cnt") or 1)
            seal_wan = float(item.get("seal_money") or 0.0) / 1e4
            seal_ratio_pct = (seal_wan / (turn_yi * 1e4) * 100.0) if turn_yi > 0 else None

            if lu_min >= 14 * 60 + 30:
                continue
            if amp_pct >= 20.0:
                continue
            if sh_ret_pct > 0.5 and open_times >= 3:
                continue
            if is_one_word and board_cnt < 4:
                continue
            if seal_ratio_pct is not None and seal_ratio_pct < 1.5 and seal_wan < 3000.0 and not is_one_word:
                continue
            shortlist.append(sym)
        return shortlist

    def _load_radar_mine_and_financials(
        self,
        shortlist_syms: List[str],
        *,
        eff_date: str,
        fuyao: FuyaoProvider,
        allow_live_adata: bool,
        include_financials: bool = False,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """
        为预筛候选补充通达信扫雷摘要（仅防退市/ST/造假/立案/非标等恶性黑天鹅）：
        - V2 纯技术打板彻底解耦常规季报，默认 include_financials=False，不再发起 Fuyao 财报请求，提速扫描并节省配额。
        """
        if not shortlist_syms:
            return {}, {}

        financials_map: Dict[str, Dict[str, Any]] = {}
        if include_financials:
            try:
                fin_res, _ = fuyao.fetch_financial_indicators_batch(
                    shortlist_syms,
                    as_of_date=eff_date,
                    offline=False,
                )
                financials_map = fin_res or {}
            except Exception as exc:
                logger.warning("打板雷达拉取候选财报失败，降级跳过: %s", exc)

        mine_map: Dict[str, Dict[str, Any]] = {}
        adata_client = None
        can_query_adata = (self.ctx._adata_override is not None) or allow_live_adata
        for sym in shortlist_syms:
            cached_mine = self._load_cached_mine_summary(sym, eff_date)
            if cached_mine is not None:
                mine_map[sym] = cached_mine
                continue
            if can_query_adata:
                try:
                    if adata_client is None:
                        adata_client = self.ctx.build_adata_client()
                    mine_map[sym] = adata_client.get_mine_clearance_summary(
                        sym,
                        min_safe_score=55.0,
                        cache_date=eff_date,
                    )
                except Exception as exc:
                    logger.warning("打板雷达通达信扫雷查询失败 (%s)，跳过: %s", sym, exc)
        return financials_map, mine_map

    def scan_limit_up_radar(
        self,
        *,
        trade_date: str | None = None,
        max_stocks: int = 80,
        fuyao_override: FuyaoProvider | None = None,
    ) -> Dict[str, Any]:
        """
        扫描全市场主板非 ST 涨停池，执行四大死亡雷区排雷与 M1/M2/M3 黄金模型筛选，
        结合 2 万元主板单票满仓口径与五大宽基大盘红黄绿门控，独立落盘至 limit_up_radar_latest.json。
        """
        cfg = self.ctx.settings
        if fuyao_override is not None:
            fuyao, owns_client = fuyao_override, False
        else:
            fuyao, owns_client = self.ctx.build_fuyao_client()
        if fuyao is None:
            raise ValueError("未配置 FUYAO_API_KEY，无法拉取同花顺全市场涨停池数据。")

        today_str = datetime.now(TZ_SH).strftime("%Y-%m-%d")
        cap = max(1, min(200, int(max_stocks)))
        try:
            eff_date = (trade_date or "").strip()[:10]
            if not eff_date:
                cal = fuyao.fetch_trade_calendar(
                    start_date=(datetime.now(TZ_SH) - timedelta(days=30)).strftime("%Y-%m-%d"),
                    end_date=today_str,
                )
                valid_days = [d for d in cal if d <= today_str]
                eff_date = valid_days[-1] if valid_days else today_str

            pool_items = fuyao.fetch_limit_up_pool(trade_date=eff_date)
            limit_stats = fuyao.fetch_limit_up_statistics(trade_date=eff_date)

            # 1. 拉取上证指数 000001.SH 当日涨跌幅（严格截断 <= eff_date）
            sh_ret_pct = 0.0
            start_15d = (datetime.strptime(eff_date, "%Y-%m-%d") - timedelta(days=20)).strftime("%Y-%m-%d")
            sh_df = pd.DataFrame()
            try:
                idx_map = fuyao.fetch_index_daily_bars_batch(["000001.SH"], start_date=start_15d, end_date=eff_date)
                sh_df = idx_map.get("000001.SH", pd.DataFrame())
            except Exception as exc:
                logger.warning("Fuyao 拉取上证指数失败，尝试回退本地基准缓存: %s", exc)
            if sh_df.empty:
                sh_df = self.ctx.bench_store.load_bars("000001.SH", as_of_date=eff_date)
            if not sh_df.empty and len(sh_df) >= 2:
                tail2 = sh_df.sort_values("dt").tail(2)
                c_prev = float(tail2.iloc[0]["close"])
                c_now = float(tail2.iloc[1]["close"])
                if c_prev > 0:
                    sh_ret_pct = round((c_now - c_prev) / c_prev * 100.0, 2)

            # 2. 筛选主板非 ST 代码，优先复用本地 Parquet 近 360 日全历史（满足缠论与 210 日 CYQ 计算），缺失时批量补齐
            policy = UniversePolicy.from_settings(cfg)
            target_syms: List[str] = []
            seen_syms: set[str] = set()
            for item in pool_items:
                raw_code = str(item.get("thscode") or item.get("symbol") or "").strip()
                name = str(item.get("name") or "").strip()
                if not raw_code:
                    continue
                try:
                    sym = normalize_symbol(raw_code)
                except ValueError:
                    continue
                ok, _ = check_symbol_allowed(sym, name=name, policy=policy)
                if not ok or sym in seen_syms:
                    continue
                seen_syms.add(sym)
                target_syms.append(sym)
                if len(target_syms) >= cap:
                    break

            start_360d = (datetime.strptime(eff_date, "%Y-%m-%d") - timedelta(days=360)).strftime("%Y-%m-%d")
            bars_by_symbol: Dict[str, pd.DataFrame] = {}
            partial_local: Dict[str, pd.DataFrame] = {}
            need_fetch: List[str] = []
            if target_syms:
                local_df = self.ctx.parquet_store.query_daily_bars(
                    symbols=target_syms,
                    start_date=start_360d,
                    as_of_date=eff_date,
                    include_turnover_rate=True,
                )
                if not local_df.empty:
                    for sym, grp in local_df.groupby("symbol"):
                        g_sorted = grp.sort_values("dt")
                        latest_local = g_sorted["dt"].max().strftime("%Y-%m-%d")
                        if len(g_sorted) >= 2 and latest_local >= eff_date:
                            bars_by_symbol[str(sym)] = g_sorted
                        elif not g_sorted.empty:
                            partial_local[str(sym)] = g_sorted
                need_fetch = [s for s in target_syms if s not in bars_by_symbol]

            if need_fetch:
                need_topup = [s for s in need_fetch if len(partial_local.get(s, [])) >= 60]
                need_full = [s for s in need_fetch if s not in set(need_topup)]
                fetched_map: Dict[str, pd.DataFrame] = {}
                if need_topup:
                    fetched_map.update(
                        fuyao.fetch_daily_bars_batch_native(
                            need_topup,
                            start_date=start_15d,
                            end_date=eff_date,
                            adjust=cfg.default_adjust,
                        )
                    )
                if need_full:
                    fetched_map.update(
                        fuyao.fetch_daily_bars_batch_native(
                            need_full,
                            start_date=start_360d,
                            end_date=eff_date,
                            adjust=cfg.default_adjust,
                        )
                    )
                upsert_frames: List[pd.DataFrame] = []
                for sym, df_sym in fetched_map.items():
                    if df_sym is not None and not df_sym.empty:
                        upsert_frames.append(df_sym)
                        hist_df = partial_local.get(sym)
                        if hist_df is not None and not hist_df.empty:
                            merged = (
                                pd.concat([hist_df, df_sym], ignore_index=True)
                                .drop_duplicates(subset=["dt"], keep="last")
                                .sort_values("dt")
                            )
                            bars_by_symbol[sym] = merged
                        else:
                            bars_by_symbol[sym] = df_sym.sort_values("dt")
                if upsert_frames:
                    try:
                        self.ctx.parquet_store.upsert_daily_bars(pd.concat(upsert_frames, ignore_index=True))
                    except Exception as exc:
                        logger.warning("打板雷达顺手回补本地 Parquet 跳过: %s", exc)

            # 3. 装载零前视离线流通股本、领涨主线概念归属、同花顺飙升/热股人气信号与通达信扫雷红牌（彻底去除常规财报请求）
            float_shares_map = self._load_safe_float_shares_map(eff_date)
            mainline_concepts_map = self._load_safe_mainline_concepts_map(eff_date)
            hot_signals_map: Dict[str, Dict[str, Any]] = {}
            try:
                hot_signals_map, _ = fuyao.fetch_hot_stock_signals_as_of(as_of_date=eff_date)
            except Exception as exc:
                logger.warning("打板雷达拉取同花顺热股/飙升信号失败，降级跳过: %s", exc)

            shortlist_syms = self._filter_non_intraday_trap_symbols(
                pool_items,
                bars_by_symbol,
                target_syms,
                sh_ret_pct,
            )[:40]
            allow_live_adata = fuyao_override is None and self.ctx._fuyao_override is None
            _, mine_map = self._load_radar_mine_and_financials(
                shortlist_syms,
                eff_date=eff_date,
                fuyao=fuyao,
                allow_live_adata=allow_live_adata,
                include_financials=False,
            )

            eval_res = evaluate_limit_up_pool(
                pool_items,
                bars_by_symbol,
                sh_ret_pct=sh_ret_pct,
                universe_policy=policy,
                risk_cfg=cfg.small_cap_risk,
                max_stock_price=cfg.max_stock_price,
                market_regime=self.ctx.load_market_regime_cache(),
                float_shares_map=float_shares_map,
                mainline_concepts_map=mainline_concepts_map,
                financials_map=None,
                mine_map=mine_map,
                hot_signals_map=hot_signals_map,
            )
            result = {
                "status": "ok",
                "has_data": True,
                "trade_date": eff_date,
                "updated_at": datetime.now(TZ_SH).isoformat(timespec="seconds"),
                "max_stocks": cap,
                "limit_stats": limit_stats,
                **eval_res,
            }

            regime_level = str((result.get("regime_gate") or {}).get("level") or "unknown")
            saved_signals = self.ctx.rec_repo.upsert_limit_up_signals(
                trade_date=eff_date,
                gold_candidates=result.get("gold_candidates") or [],
                vetoed_samples=result.get("vetoed_samples") or [],
                sh_ret_pct=float(result.get("sh_ret_pct") or 0.0),
                regime_level=regime_level,
            )

            archive_path = cfg.data_store_dir / "limit_up_radar" / f"{eff_date}.json"
            result["archive_path"] = str(archive_path)
            result["saved_signals_count"] = int(saved_signals)

            out_path = self.ctx.limit_up_radar_path()
            _atomic_write_json(out_path, result)
            _atomic_write_json(archive_path, result)
            return result
        finally:
            if owns_client:
                fuyao.close()

    # =====================================================================
    # 模块二：盘中突发放量拉升 / 首板起爆与试盘反包扫描雷达
    # =====================================================================
    def _load_latest_mainline_concepts_map(self, eff_date: str) -> Dict[str, List[str]]:
        """加载截至 eff_date 最新一期已归档的领涨主线 Top 15 概念归属映射（盘中扫描无缝复用前一日主线）。"""
        exact = self._load_safe_mainline_concepts_map(eff_date)
        if exact:
            return exact

        concept_map: Dict[str, List[str]] = {}

        def _add_entry(sym_raw: Any, cname_raw: Any) -> None:
            cname = str(cname_raw or "").strip()
            raw_sym = str(sym_raw or "").strip()
            if not cname or not raw_sym:
                return
            try:
                norm_sym = normalize_symbol(raw_sym)
            except ValueError:
                return
            bucket = concept_map.setdefault(norm_sym, [])
            if cname not in bucket:
                bucket.append(cname)

        latest_ml = self.ctx.load_mainline_latest_file()
        ml_dt = str(latest_ml.get("as_of_date") or "")[:10]
        if latest_ml and (not ml_dt or ml_dt <= eff_date):
            for c in latest_ml.get("concepts") or []:
                cname = c.get("concept_name") or c.get("name") or ""
                for item in c.get("items") or []:
                    _add_entry(item.get("symbol"), cname)
            for ld in latest_ml.get("cross_concept_leaders") or []:
                sym = ld.get("symbol")
                for mc in ld.get("matched_concepts") or []:
                    _add_entry(sym, mc)
        return concept_map

    def get_intraday_surge_radar(self) -> Dict[str, Any]:
        """读取最新一次落盘的盘中突发放量拉升 / 试盘反包扫描结果；尚无缓存时返回标准空结构。"""
        cfg = self.ctx.settings
        path = self.ctx.intraday_surge_path()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("has_data", True)
                    return data
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("读取盘中放量起爆雷达缓存失败: %s", exc)

        empty_eval = evaluate_intraday_surge_snapshots(
            {},
            {},
            market_regime=self.ctx.load_market_regime_cache(),
            risk_cfg=cfg.small_cap_risk,
            max_stock_price=cfg.max_stock_price,
            universe_policy=UniversePolicy.from_settings(cfg),
        )
        return {
            "status": "empty",
            "has_data": False,
            "scope": "hot_mainline",
            "trade_date": None,
            "updated_at": None,
            "pool_size": 0,
            "elapsed_sec": 0.0,
            **empty_eval,
        }

    def scan_intraday_surge_radar(
        self,
        *,
        scope: str = "hot_mainline",
        max_symbols: int = 300,
        fuyao_override: FuyaoProvider | None = None,
        now_override: datetime | None = None,
    ) -> Dict[str, Any]:
        """
        执行盘中突发放量拉升 / 首板起爆与巨量试盘反包扫描（彻底去常规财报，仅留扫雷红牌）：
        - scope='hot_mainline'（极速模式，<2秒）：聚合飙升榜 Top 30 + 小时/24h热股 Top 30 + 领涨主线 Top 15 成分 + 自选股；
        - scope='mainboard_active'（广域模式）：叠加本地近 5 日日均成交额 >= 1.5 亿且现价 <= 155 元的主板活跃股；
        - 批量拉取 Fuyao 实时快照（每批 100 只）并结合本地前 5 日均量/MA20 基线与 U 型分时进度归一化实时量比。
        """
        t0 = time.perf_counter()
        cfg = self.ctx.settings
        clean_scope = "mainboard_active" if str(scope or "").strip().lower() == "mainboard_active" else "hot_mainline"
        cap = max(20, min(600, int(max_symbols)))

        if fuyao_override is not None:
            fuyao, owns_client = fuyao_override, False
        else:
            fuyao, owns_client = self.ctx.build_fuyao_client()
        if fuyao is None:
            raise ValueError("未配置 FUYAO_API_KEY，无法拉取同花顺实时行情快照。")

        now_sh = now_override.astimezone(TZ_SH) if (now_override and now_override.tzinfo) else (
            now_override.replace(tzinfo=TZ_SH) if now_override else datetime.now(TZ_SH)
        )
        eff_date = now_sh.strftime("%Y-%m-%d")
        policy = UniversePolicy.from_settings(cfg)

        try:
            stock_names: Dict[str, str] = dict(_load_latest_cached_stock_names(cfg.cache_dir) or {})
            target_syms: List[str] = []
            seen: set[str] = set()

            def _try_add(raw_code: Any, raw_name: Any = "") -> None:
                code_s = str(raw_code or "").strip()
                if not code_s:
                    return
                try:
                    sym = normalize_symbol(code_s)
                except ValueError:
                    return
                nm = str(raw_name or stock_names.get(sym) or "").strip()
                if nm and sym not in stock_names:
                    stock_names[sym] = nm
                ok, _ = check_symbol_allowed(sym, name=nm, policy=policy)
                if ok and sym not in seen:
                    seen.add(sym)
                    target_syms.append(sym)

            # 1. 拉取飙升榜 + 小时热股榜 + 24h 热股信号（优先构建高活性候选池）
            hot_signals_map: Dict[str, Dict[str, Any]] = {}
            try:
                hot_signals_map, _ = fuyao.fetch_hot_stock_signals_as_of(as_of_date=eff_date)
            except Exception as exc:
                logger.warning("盘中放量扫描拉取热股/飙升信号失败，继续尝试单项接口: %s", exc)

            for sym, h_item in hot_signals_map.items():
                _try_add(sym, h_item.get("name"))

            try:
                hour_hot = fuyao.fetch_hot_stock_list(period="hour", cache_date=eff_date)
                for item in hour_hot or []:
                    sym_h = str(item.get("symbol") or "").strip()
                    _try_add(sym_h, item.get("name"))
                    if sym_h and sym_h not in hot_signals_map:
                        hot_signals_map[sym_h] = {
                            "symbol": sym_h,
                            "name": item.get("name", ""),
                            "hot_rank": item.get("rank"),
                            "skyrocket_rank": None,
                            "rank_change": int(item.get("rank_change") or 0),
                            "is_skyrocket": False,
                        }
            except Exception as exc:
                logger.debug("盘中放量扫描拉取小时热股榜跳过: %s", exc)

            # 2. 合并领涨主线 Top 15 成分股与我的自选股
            mainline_concepts_map = self._load_latest_mainline_concepts_map(eff_date)
            for sym in mainline_concepts_map.keys():
                _try_add(sym)

            try:
                for wl in self.ctx.app_sqlite.list_watchlist():
                    _try_add(wl.get("symbol"), wl.get("name"))
            except Exception as exc:
                logger.debug("盘中放量扫描读取自选股跳过: %s", exc)

            # 3. 若选广域模式或高活性池为空，从本地 Parquet 补充近 5 日高活性主板池（均额>=1.5亿且<=155元）
            start_60d = (now_sh - timedelta(days=60)).strftime("%Y-%m-%d")
            recent_bars_cache: pd.DataFrame | None = None
            if clean_scope == "mainboard_active" or not target_syms:
                start_20d = (now_sh - timedelta(days=25)).strftime("%Y-%m-%d")
                recent_df = self.ctx.parquet_store.query_daily_bars(
                    start_date=start_20d,
                    as_of_date=eff_date,
                    include_turnover_rate=False,
                )
                recent_bars_cache = recent_df
                if not recent_df.empty:
                    recent_df = recent_df.sort_values(["symbol", "dt"], ascending=True)
                    active_ranked: List[Tuple[float, str]] = []
                    min_amt_yi = 1.5 if clean_scope == "mainboard_active" else 0.5
                    for sym, grp in recent_df.groupby("symbol", sort=False):
                        sym_s = str(sym)
                        nm = stock_names.get(sym_s, "")
                        ok, _ = check_symbol_allowed(sym_s, name=nm, policy=policy)
                        if not ok:
                            continue
                        tail5 = grp.tail(5)
                        last_c = float(tail5["close"].iloc[-1])
                        if last_c <= 0.0 or last_c > float(cfg.max_stock_price):
                            continue
                        avg_amt_yi = float(pd.to_numeric(tail5["amount"], errors="coerce").fillna(0.0).mean()) / 1e8
                        if avg_amt_yi >= min_amt_yi:
                            active_ranked.append((avg_amt_yi, sym_s))
                    active_ranked.sort(key=lambda kv: kv[0], reverse=True)
                    for _, sym_s in active_ranked:
                        if len(target_syms) >= cap:
                            break
                        _try_add(sym_s)

            target_syms = target_syms[:cap]
            if not target_syms:
                empty_res = self.get_intraday_surge_radar()
                empty_res["status"] = "empty"
                empty_res["scope"] = clean_scope
                empty_res["trade_date"] = eff_date
                empty_res["updated_at"] = now_sh.isoformat(timespec="seconds")
                return empty_res

            # 4. 批量拉取 Fuyao 实时行情快照（每批 100 只，通常仅 2~3 次请求）
            snapshots = fuyao.fetch_prices_snapshot(target_syms)

            # 从快照时间戳校准有效交易日，确保 exclude_date 准确剥离当日已入库日 K
            snap_trade_date = eff_date
            for sn in snapshots.values():
                ts_val = sn.get("timestamp")
                if ts_val:
                    try:
                        snap_trade_date = ms_to_shanghai_date_str(ts_val)
                        break
                    except Exception:
                        pass

            # 5. 加载本地近 60 自然日历史日 K 计算昨日基线（严格排除 snap_trade_date 当日）
            hist_df = self.ctx.parquet_store.query_daily_bars(
                symbols=target_syms,
                start_date=start_60d,
                as_of_date=snap_trade_date,
                include_turnover_rate=False,
            )
            if hist_df.empty and recent_bars_cache is not None and not recent_bars_cache.empty:
                hist_df = recent_bars_cache.loc[recent_bars_cache["symbol"].isin(target_syms)]
            baselines = compute_local_stock_baselines(hist_df, exclude_date=snap_trade_date)

            # 6. 加载离线流通股本、当日涨停热门题材（板块助攻）及本地缓存扫雷摘要
            float_shares_map = self._load_safe_float_shares_map(snap_trade_date)
            lu_themes_count: Dict[str, int] = {}
            cached_lu = self.get_limit_up_radar()
            if cached_lu.get("has_data") and str(cached_lu.get("trade_date") or "")[:10] == snap_trade_date:
                for th in cached_lu.get("top_themes") or []:
                    th_name = str(th.get("theme") or "").strip()
                    if th_name:
                        lu_themes_count[th_name] = int(th.get("count") or 0)

            mine_map: Dict[str, Dict[str, Any]] = {}
            for sym in target_syms:
                cm = self._load_cached_mine_summary(sym, snap_trade_date)
                if cm is not None:
                    mine_map[sym] = cm

            eval_res = evaluate_intraday_surge_snapshots(
                snapshots,
                baselines,
                stock_names=stock_names,
                float_shares_map=float_shares_map,
                mainline_concepts_map=mainline_concepts_map,
                hot_signals_map=hot_signals_map,
                mine_map=mine_map,
                limit_up_themes_count=lu_themes_count,
                now_sh=now_sh,
                market_regime=self.ctx.load_market_regime_cache(),
                risk_cfg=cfg.small_cap_risk,
                max_stock_price=cfg.max_stock_price,
                universe_policy=policy,
            )

            # 两阶段扫雷补查：对命中的少量起爆/试盘候选（且本地无扫雷缓存）补查通达信扫雷红牌
            allow_live_adata = fuyao_override is None and self.ctx._fuyao_override is None
            can_query_adata = (self.ctx._adata_override is not None) or allow_live_adata
            hit_syms = list(
                dict.fromkeys(
                    [r["symbol"] for r in (eval_res.get("surge_candidates") or [])]
                    + [r["symbol"] for r in (eval_res.get("trial_rebound_candidates") or [])]
                )
            )
            missing_mine_hits = [s for s in hit_syms if s not in mine_map]
            if can_query_adata and missing_mine_hits:
                adata_client = None
                newly_loaded = False
                for sym in missing_mine_hits[:20]:
                    try:
                        if adata_client is None:
                            adata_client = self.ctx.build_adata_client()
                        mine_map[sym] = adata_client.get_mine_clearance_summary(
                            sym,
                            min_safe_score=55.0,
                            cache_date=snap_trade_date,
                        )
                        newly_loaded = True
                    except Exception as exc:
                        logger.debug("盘中放量扫描补查扫雷失败 (%s): %s", sym, exc)
                if newly_loaded:
                    eval_res = evaluate_intraday_surge_snapshots(
                        snapshots,
                        baselines,
                        stock_names=stock_names,
                        float_shares_map=float_shares_map,
                        mainline_concepts_map=mainline_concepts_map,
                        hot_signals_map=hot_signals_map,
                        mine_map=mine_map,
                        limit_up_themes_count=lu_themes_count,
                        now_sh=now_sh,
                        market_regime=self.ctx.load_market_regime_cache(),
                        risk_cfg=cfg.small_cap_risk,
                        max_stock_price=cfg.max_stock_price,
                        universe_policy=policy,
                    )

            result = {
                "status": "ok",
                "has_data": True,
                "scope": clean_scope,
                "trade_date": snap_trade_date,
                "updated_at": now_sh.isoformat(timespec="seconds"),
                "pool_size": len(target_syms),
                "snapshot_count": len(snapshots),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                **eval_res,
            }
            _atomic_write_json(self.ctx.intraday_surge_path(), result)
            return result
        finally:
            if owns_client:
                fuyao.close()
