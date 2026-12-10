"""多池聚合、账户状态感知与「每日 3 分钟聚焦行动台（Daily Focus Plan）」确定性规划引擎。

核心职责：
1. 只读读取根目录 portfolio.md 感知实盘状态（空仓待机 vs 持仓应对优先），严禁写实盘账本；
2. 统一汇总四大候选池：V2_TREND Top 20 + 用户自选池 + 领涨主线 Top 15×10 低乖离共振精选 + 独立打板观察雷达黄金标签；
3. 结合近 10 日 Top 20 首登记录、通达信扫雷红黄牌与已披露财报亏损护栏执行确定性预排雷，分离健康候选与淘汰警示清单；
4. 融合外部 Antigravity 深度研判或本地 AI/规则结果，严格收口为 3~4 支次日焦点股，并逐只附加两段式右侧建仓精确手数卡；
5. 原子落盘至 data_store/daily_focus_plan.json 供看板首屏与 MCP 读取。
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from src.backtest.position_sizer import calculate_staged_position_plan
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings, get_settings
from src.data.market_regime import load_safe_market_regime
from src.data.normalizer import normalize_symbol
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore

from .schemas import (
    AccountModeSnapshot,
    DailyFocusPlan,
    EliminatedWarningItem,
    FocusStockPick,
    FocusTierLiteral,
)

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))

DAILY_FOCUS_PLAN_FILENAME = "daily_focus_plan.json"
FOCUS_AI_REVIEW_PACK_FILENAME = "focus_ai_review_pack.json"
DEFAULT_MAX_FOCUS_PICKS = 4
DEFAULT_MAX_MAINLINE_EXTRA = 80

_TIER_META: List[Tuple[FocusTierLiteral, str]] = [
    ("primary", "🥇 唯一首选"),
    ("backup", "🥈 强备选"),
    ("hedge", "🥉 机动强攻/替补"),
    ("watchlist_check", "🛡️ 自选盯盘"),
]


def _now_sh_iso() -> str:
    """返回东八区 ISO-8601 秒级时间戳。"""
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """原子落盘 JSON 文件，避免并发读取出现半写内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _safe_float(value: Any) -> float | None:
    """安全转为浮点数，非法值或 NaN 返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _normalize_turnover_ratio(val: Any) -> float | None:
    """将换手率统一转为小数口径（如 6.5% -> 0.065）。"""
    num = _safe_float(val)
    if num is None or num < 0:
        return None
    return num / 100.0 if num > 1.5 else num


def _load_json_dict(path: Path) -> Dict[str, Any]:
    """安全读取本地 JSON 字典，缺失或损坏返回空字典。"""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug("读取 JSON 失败 (%s): %s", path, exc)
        return {}


def load_account_mode_snapshot(settings: AppSettings | None = None) -> AccountModeSnapshot:
    """
    严格只读解析共享 portfolio.md，判定当前账户处于「空仓待机」还是「持仓应对优先」模式。
    严禁对账本执行任何写入或修改操作。
    """
    cfg = settings or get_settings()
    default_cap = float(cfg.small_cap_risk.account_capital)
    try:
        from src.web.portfolio import get_portfolio_overview

        pf = get_portfolio_overview(settings=cfg, refresh_quotes=False)
        summary = pf.get("summary") or {}
        raw_holdings = pf.get("holdings") or []
    except Exception as exc:
        logger.debug("只读解析 portfolio.md 降级使用配置默认本金: %s", exc)
        summary = {}
        raw_holdings = []

    total_assets = _safe_float(summary.get("total_assets") or summary.get("total_asset"))
    available_cash = _safe_float(summary.get("available_cash"))
    market_value = _safe_float(summary.get("market_value")) or 0.0

    active_holdings: List[Dict[str, Any]] = []
    for h in raw_holdings:
        if not isinstance(h, dict):
            continue
        shares = int(_safe_float(h.get("shares")) or 0)
        if shares <= 0:
            continue
        sym_raw = str(h.get("symbol") or "").strip()
        try:
            sym = normalize_symbol(sym_raw) if sym_raw else sym_raw
        except ValueError:
            sym = sym_raw
        active_holdings.append(
            {
                "symbol": sym,
                "name": str(h.get("name") or sym),
                "shares": shares,
                "available_shares": int(_safe_float(h.get("available_shares")) or 0),
                "cost_price": _safe_float(h.get("cost_price")),
                "current_price": _safe_float(h.get("current_price") or h.get("latest_price")),
                "market_value": _safe_float(h.get("market_value")) or 0.0,
                "pnl_pct": _safe_float(h.get("pnl_pct")),
                "sector": str(h.get("sector") or ""),
            }
        )

    eff_total = total_assets if (total_assets is not None and total_assets > 0.0) else default_cap
    eff_cash = available_cash if (available_cash is not None and available_cash >= 0.0) else (
        eff_total if not active_holdings else max(0.0, eff_total - market_value)
    )

    if active_holdings:
        held_desc = "、".join(f"{h['symbol']} {h['name']}({h['shares']}股)" for h in active_holdings)
        guidance = (
            f"📌 当前已持仓：{held_desc}（剩余可用现金 {eff_cash:,.2f} 元）。"
            "单票上限 MAX=1，请优先执行现有持仓的右侧确认加仓（若为半仓底仓且浮盈）/止盈/止损剧本；清仓前严禁新开第二只股票。"
        )
        return AccountModeSnapshot(
            account_mode="holding_stock",
            total_assets=round(eff_total, 2),
            available_cash=round(eff_cash, 2),
            market_value=round(market_value, 2),
            holdings_count=len(active_holdings),
            holdings=active_holdings,
            guidance=guidance,
        )

    guidance = (
        f"💰 当前空仓待机（可用资金 {eff_cash:,.2f} 元）。"
        "按协同方案 A（V2 主导两段式 + 仅绿灯 V2 踏空时爆发轨轻量替补，不因凑利用率重排 Top 1）紧盯下方 3~4 支焦点股，"
        "严守「50%底仓试错 → 确认右侧浮盈>=+1.5%再加仓至满仓，严禁亏损补仓」；"
        "若当日无合意买点或红灯空仓过夜，尾盘 14:55 前将闲置现金配置 1 天期国债逆回购（沪 204001 / 深 131810，T+1 早盘可用不误买股）。"
    )
    return AccountModeSnapshot(
        account_mode="empty_cash",
        total_assets=round(eff_total, 2),
        available_cash=round(eff_cash, 2),
        market_value=0.0,
        holdings_count=0,
        holdings=[],
        guidance=guidance,
    )


def _format_financial_brief(fin: Mapping[str, Any] | None) -> Tuple[str, bool, str]:
    """
    提取财报一句话摘要及是否命中主业亏损/负毛利红线。
    返回：(简短健康度文案, 是否亏损/负毛利, 详细风险原因)。
    """
    if not isinstance(fin, Mapping) or not fin:
        return "财报待补查", False, ""

    report_label = str(fin.get("report_label") or fin.get("report") or "最新财报").strip()
    roe = _safe_float(fin.get("roe_deduct_pct"))
    np_yoy = _safe_float(fin.get("net_profit_yoy_pct"))
    rev_yoy = _safe_float(fin.get("revenue_yoy_pct"))
    gm = _safe_float(fin.get("gross_margin_pct"))
    nm = _safe_float(fin.get("net_margin_pct"))
    is_loss_flag = bool(fin.get("is_loss"))
    risk_flags = [str(x).strip() for x in (fin.get("risk_flags") or []) if str(x).strip()]

    loss_reasons: List[str] = []
    if is_loss_flag:
        loss_reasons.append("财报标记主业亏损")
    if roe is not None and roe < 0.0:
        loss_reasons.append(f"扣非ROE {roe:.1f}%<0")
    if nm is not None and nm < 0.0:
        loss_reasons.append(f"净利率 {nm:.1f}%<0")
    if gm is not None and gm < 0.0:
        loss_reasons.append(f"毛利率 {gm:.1f}%<0")

    is_loss = bool(loss_reasons)
    parts: List[str] = [report_label]
    if roe is not None:
        parts.append(f"扣非ROE {roe:+.1f}%")
    if np_yoy is not None:
        parts.append(f"净利同比 {np_yoy:+.1f}%")
    elif rev_yoy is not None:
        parts.append(f"营收同比 {rev_yoy:+.1f}%")
    if gm is not None:
        parts.append(f"毛利 {gm:.1f}%")

    if is_loss:
        reason = "；".join(loss_reasons or risk_flags)
        return f"⚠️亏损({report_label}: {reason})", True, f"{report_label} 命中基本面亏损风险（{reason}）"
    return "｜".join(parts), False, ""


def _is_short_burst_candidate(cand: Mapping[str, Any], cfg: AppSettings | None = None) -> bool:
    """判定标的当前是否归属短线进攻轨（爆发波段/打板/热榜飙升/强主线活跃股）。"""
    del cfg  # 保留参数签名兼容性；单标判定严禁受全局 strategy_version 污染
    track = str(cand.get("strategy_track") or cand.get("scoring_mode") or "").strip().lower()
    if track in ("burst_swing", "limit_up_relay"):
        return True
    if track == "v2_trend" and not bool(cand.get("is_dual_hot")):
        return False
    sel = str(cand.get("selection_source") or "").strip().lower()
    if sel in ("burst_swing", "limit_up_gold", "hot_list"):
        return True
    sources = cand.get("pool_sources") or []
    if any(
        str(s).startswith(("爆发", "热股", "飙升", "⚡双榜")) or str(s) == "打板黄金"
        for s in sources
    ):
        return True
    # 跨主线共振且当日明显走强的活跃龙头按短线进攻口径容忍涨幅/换手
    pct_1d = _safe_float(cand.get("pct_chg_1d"))
    if int(cand.get("cross_concept_count") or 0) >= 2 and pct_1d is not None and pct_1d >= 4.0:
        return True
    return False


def _evaluate_candidate_pre_filter(
    cand: Mapping[str, Any],
    *,
    cfg: AppSettings,
    is_watchlist: bool,
) -> Tuple[bool, str, str]:
    """
    对多池归并后的单只标的执行确定性预排雷判定（不触发任何网络调用）。
    返回：(是否通过进入健康候选池, 淘汰类别, 淘汰原因)。
    注意：用户自选股即使命中基本面/过热瑕疵也保留在 AI 核查与关注流中（由 AI 明确告知如何规避），不静默丢失。
    """
    close_px = _safe_float(cand.get("latest_close") or (cand.get("factors") or {}).get("latest_close")) or 0.0
    if close_px <= 0.0:
        return False, "price_cap", "缺少有效收盘价，无法测算 2 万元仓位"
    if close_px > float(cfg.max_stock_price):
        return False, "price_cap", f"股价 {close_px:.2f} 元超过 2 万元上限 {cfg.max_stock_price:.0f} 元"

    # 1. 扫雷红牌一票否决（全轨道通用：退市/ST/立案/造假/高危条款零容忍）
    mine = cand.get("mine_clearance") if isinstance(cand.get("mine_clearance"), Mapping) else {}
    mine_score = _safe_float(mine.get("score"))
    mine_severe = mine.get("severe_hits") or []
    mine_tier = str(mine.get("risk_tier") or "").strip().lower()
    if (
        mine_tier == "red_veto"
        or bool(mine.get("has_high_risk"))
        or bool(mine_severe)
        or (mine_score is not None and mine_score < float(cfg.min_tdx_safe_score))
    ):
        reason = (
            f"通达信扫雷红牌一票否决（安全分={mine_score if mine_score is not None else 'N/A'}，"
            f"严重项={len(mine_severe)}）"
        )
        return False, "mine_red", reason

    is_burst_track = _is_short_burst_candidate(cand, cfg=cfg)

    # 2. 已披露财报主业亏损/负毛利预排雷（V2_TREND 严格拦截；BURST_SWING 按 q3_loss_policy 分轨标黄或拦截）
    fin = cand.get("financial") if isinstance(cand.get("financial"), Mapping) else cand.get("financials")
    _, is_loss, loss_reason = _format_financial_brief(fin if isinstance(fin, Mapping) else None)
    burst_loss_policy = str(getattr(cfg.burst_swing_filter, "q3_loss_policy", "yellow_warn") or "yellow_warn").strip().lower()
    if is_loss and not is_watchlist:
        if not (is_burst_track and burst_loss_policy in ("yellow_warn", "allow")):
            return False, "financial_loss", loss_reason

    # 3. 明显追高过热或天量换手派发预筛（仅针对非自选股；按策略轨道区分 V2 低吸 vs 短线爆发）
    factors = cand.get("factors") if isinstance(cand.get("factors"), Mapping) else {}
    bias_ma5 = _safe_float(cand.get("bias_ma5_pct") if cand.get("bias_ma5_pct") is not None else factors.get("bias_ma5_pct"))
    turn_ratio = _normalize_turnover_ratio(
        cand.get("latest_turnover") if cand.get("latest_turnover") is not None else factors.get("latest_turnover")
    )
    pct_1d = _safe_float(cand.get("pct_chg_1d") if cand.get("pct_chg_1d") is not None else factors.get("pct_chg_1d"))
    cs_val = _safe_float(cand.get("close_strength") if cand.get("close_strength") is not None else factors.get("close_strength"))
    if not is_watchlist:
        if is_burst_track:
            b_cfg = cfg.burst_swing_filter
            if turn_ratio is not None and turn_ratio > float(b_cfg.max_turnover):
                return False, "overheated", f"当日换手率 {turn_ratio * 100:.1f}% > {b_cfg.max_turnover * 100:.0f}% 极端爆量出货风险"
            if bias_ma5 is not None and bias_ma5 > float(b_cfg.max_bias_ma5_pct):
                return False, "overheated", f"MA5 乖离率 +{bias_ma5:.1f}% > {b_cfg.max_bias_ma5_pct:.0f}% 严重透支"
            if (
                turn_ratio is not None
                and turn_ratio > 0.22
                and cs_val is not None
                and cs_val < 0.35
                and pct_1d is not None
                and pct_1d < 2.0
            ):
                return False, "overheated", f"放量长上影滞涨（换手 {turn_ratio * 100:.1f}%, cs={cs_val:.2f}）"
        else:
            if turn_ratio is not None and turn_ratio > 0.18:
                return False, "overheated", f"当日换手率 {turn_ratio * 100:.1f}% > 18% 天量派发风险"
            if bias_ma5 is not None and bias_ma5 > 10.0:
                return False, "overheated", f"MA5 乖离率 +{bias_ma5:.1f}% > 10% 短期严重超买"
            if pct_1d is not None and pct_1d >= 9.6:
                return False, "overheated", f"当日涨停/逼近涨停（{pct_1d:+.1f}%），不符合 V2_TREND 低换手非追高纪律"

    return True, "", ""


def _load_top20_appear_10d_map(
    repo: RecommendationRepository | None,
    as_of_date: str | None,
) -> Dict[str, int]:
    """零未来函数查询截至 as_of_date 近 10 个快照日各标的入选 Top 20 的次数。"""
    if repo is None or not as_of_date:
        return {}
    try:
        with repo._connect() as conn:
            date_rows = conn.execute(
                """
                SELECT DISTINCT as_of_date
                FROM funnel_top20_history
                WHERE as_of_date <= ?
                ORDER BY as_of_date DESC
                LIMIT 10
                """,
                (str(as_of_date)[:10],),
            ).fetchall()
            dates = [str(r["as_of_date"]) for r in date_rows]
            if not dates:
                return {}
            placeholders = ",".join("?" for _ in dates)
            rows = conn.execute(
                f"""
                SELECT symbol, COUNT(DISTINCT as_of_date) AS cnt
                FROM funnel_top20_history
                WHERE as_of_date IN ({placeholders})
                GROUP BY symbol
                """,
                dates,
            ).fetchall()
            return {normalize_symbol(str(r["symbol"])): int(r["cnt"]) for r in rows if r["symbol"]}
    except Exception as exc:
        logger.debug("查询近 10 日 Top 20 入选频次失败，降级忽略: %s", exc)
        return {}


def _load_safe_mainline_items(
    cfg: AppSettings,
    repo: RecommendationRepository | None,
    as_of_date: str | None,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    严格按 as_of_date 防未来函数加载当日领涨主线 Top 15×10 个股列表（去重并记录共振概念数）。
    返回：(去重后的主线个股列表, 原始总记录数)。
    """
    dt = str(as_of_date or "").strip()[:10]
    if not dt:
        return [], 0

    snap: Dict[str, Any] = {}
    if repo is not None:
        try:
            snap = repo.get_hot_concept_snapshot(as_of_date=dt, short_window=10)
        except Exception:
            snap = {}

    if snap.get("status") != "ok":
        ml_json = _load_json_dict(cfg.data_store_dir / "mainline_top15_top10_latest.json")
        if str(ml_json.get("as_of_date") or "").strip()[:10] == dt and ml_json.get("concepts"):
            snap = {
                "status": "ok",
                "concepts": ml_json.get("concepts") or [],
                "cross_concept_leaders": ml_json.get("cross_concept_leaders") or [],
            }

    if snap.get("status") != "ok":
        return [], 0

    by_sym: Dict[str, Dict[str, Any]] = {}
    raw_count = 0
    for c in snap.get("concepts") or []:
        c_name = str(c.get("concept_name") or c.get("name") or "").strip()
        for it in c.get("items") or []:
            raw_count += 1
            sym_raw = str(it.get("symbol") or "").strip()
            if not sym_raw:
                continue
            try:
                sym = normalize_symbol(sym_raw)
            except ValueError:
                continue
            prev = by_sym.get(sym)
            if prev is None:
                by_sym[sym] = {
                    "symbol": sym,
                    "name": str(it.get("stock_name") or it.get("name") or sym),
                    "latest_close": _safe_float(it.get("close_price") or it.get("latest_close")) or 0.0,
                    "pct_chg_1d": _safe_float(it.get("pct_chg_1d")),
                    "bias_ma5_pct": _safe_float(it.get("bias_ma5_pct")),
                    "latest_turnover": _safe_float(it.get("latest_turnover")),
                    "rps_20": _safe_float(it.get("rps_20")),
                    "rps_60": _safe_float(it.get("rps_60")),
                    "final_score": _safe_float(it.get("mainline_score")) or 0.0,
                    "v2_qualified": bool(it.get("v2_qualified", False)),
                    "main_concept": c_name or "主线Top15",
                    "matched_concepts": [c_name] if c_name else [],
                    "cross_concept_count": 1,
                }
            else:
                if c_name and c_name not in prev["matched_concepts"]:
                    prev["matched_concepts"].append(c_name)
                    prev["cross_concept_count"] = len(prev["matched_concepts"])
                sc = _safe_float(it.get("mainline_score")) or 0.0
                if sc > float(prev.get("final_score") or 0.0):
                    prev["final_score"] = sc
                if bool(it.get("v2_qualified", False)):
                    prev["v2_qualified"] = True

    items = list(by_sym.values())
    items.sort(
        key=lambda x: (
            bool(x.get("v2_qualified")),
            int(x.get("cross_concept_count") or 1),
            float(x.get("final_score") or 0.0),
        ),
        reverse=True,
    )
    return items, raw_count


def _load_safe_limit_up_gold_symbols(cfg: AppSettings, as_of_date: str | None) -> List[str]:
    """严格按 as_of_date 读取当日独立打板观察雷达的黄金池股票代码（绝不跨日泄漏）。"""
    dt = str(as_of_date or "").strip()[:10]
    if not dt:
        return []
    raw = _load_json_dict(cfg.data_store_dir / "limit_up_radar_latest.json")
    if str(raw.get("trade_date") or "").strip()[:10] != dt:
        return []
    out: List[str] = []
    for item in raw.get("gold_candidates") or []:
        if not isinstance(item, dict):
            continue
        sym_raw = str(item.get("symbol") or item.get("code") or "").strip()
        if not sym_raw:
            continue
        try:
            out.append(normalize_symbol(sym_raw))
        except ValueError:
            continue
    return out


def _load_cached_financial_for_date(cfg: AppSettings, as_of_date: str | None) -> Dict[str, Dict[str, Any]]:
    """尝试从本地按日财报缓存文件加载已缓存的财报核心指标（零外网请求）。"""
    out: Dict[str, Dict[str, Any]] = {}
    if not cfg.cache_dir.exists():
        return out
    dt = str(as_of_date or "").strip()[:10]
    candidate_dirs: List[Path] = []
    if dt and (cfg.cache_dir / dt).is_dir():
        candidate_dirs.append(cfg.cache_dir / dt)
    else:
        for d in sorted(cfg.cache_dir.iterdir(), reverse=True):
            if d.is_dir() and len(d.name) == 10 and d.name[4] == "-":
                if not dt or d.name <= dt:
                    candidate_dirs.append(d)
                    break

    for cdir in candidate_dirs:
        for fp in cdir.glob("*financial*.json"):
            payload = _load_json_dict(fp)
            if not payload:
                continue
            for k, v in payload.items():
                if isinstance(v, dict) and ("roe_deduct_pct" in v or "net_profit_yoy_pct" in v or "is_loss" in v):
                    try:
                        out[normalize_symbol(k)] = v
                    except ValueError:
                        continue
    return out


def aggregate_multi_pool_candidates(
    *,
    settings: AppSettings | None = None,
    v2_candidates: Sequence[Dict[str, Any]] | None = None,
    burst_candidates: Sequence[Dict[str, Any]] | None = None,
    as_of_date: str | None = None,
    repository: RecommendationRepository | None = None,
    app_sqlite: AppSQLiteStore | None = None,
    extra_candidates: Sequence[Dict[str, Any]] | None = None,
    financials_map: Mapping[str, Mapping[str, Any]] | None = None,
    max_mainline_extra: int = DEFAULT_MAX_MAINLINE_EXTRA,
    include_mainline: bool = True,
    include_limit_up: bool = True,
) -> Dict[str, Any]:
    """
    聚合多候选池（V2 稳健对照池 + BURST_SWING 短线爆发池 + 自选池 + 领涨主线精选 + 打板黄金标签），
    执行去重打源标签与分轨确定性预排雷，返回按健康优先级排序的候选队列与淘汰警示清单。
    """
    cfg = settings or get_settings()
    top_file = _load_json_dict(cfg.data_store_dir / "top20_candidates.json")
    raw_v2 = list(v2_candidates) if v2_candidates is not None else list(top_file.get("candidates") or [])
    burst_file = _load_json_dict(cfg.data_store_dir / "burst_top20_candidates.json") if cfg.enable_burst_swing_track else {}
    raw_burst = (
        list(burst_candidates)
        if burst_candidates is not None
        else list(burst_file.get("candidates") or [])
    )

    eff_date = (
        str(as_of_date or "").strip()[:10]
        or str(top_file.get("as_of_date") or top_file.get("market_latest_date") or "").strip()[:10]
        or (str(raw_v2[0].get("latest_date") or "")[:10] if raw_v2 else "")
        or datetime.now(TZ_SH).strftime("%Y-%m-%d")
    )

    rec_repo = repository
    if rec_repo is None and cfg.sqlite_path.exists():
        try:
            rec_repo = RecommendationRepository(cfg.sqlite_path)
        except Exception:
            rec_repo = None

    sqlite_store = app_sqlite
    if sqlite_store is None and cfg.sqlite_path.exists():
        try:
            sqlite_store = AppSQLiteStore(cfg.sqlite_path)
        except Exception:
            sqlite_store = None

    # 1. 加载近 10 日 Top 20 频次与缓存财报
    appear_10d_map = _load_top20_appear_10d_map(rec_repo, eff_date)
    merged_fin: Dict[str, Dict[str, Any]] = _load_cached_financial_for_date(cfg, eff_date)
    if financials_map:
        for k, v in financials_map.items():
            if isinstance(v, Mapping):
                try:
                    merged_fin[normalize_symbol(k)] = dict(v)
                except ValueError:
                    continue

    # 从已有 pending_ai_pack 中复用同日已拉取的财报（纯离线兜底）
    pack_cache = _load_json_dict(cfg.data_store_dir / "pending_ai_pack.json")
    if str(pack_cache.get("as_of_date") or "")[:10] == eff_date:
        for it in pack_cache.get("items") or []:
            if isinstance(it, dict) and it.get("symbol") and isinstance(it.get("financial"), dict):
                try:
                    s_key = normalize_symbol(str(it["symbol"]))
                    merged_fin.setdefault(s_key, dict(it["financial"]))
                except ValueError:
                    continue

    pool_map: Dict[str, Dict[str, Any]] = {}
    pool_order: List[str] = []

    def _upsert_entry(sym: str, data: Dict[str, Any], source_tag: str) -> Dict[str, Any]:
        if sym not in pool_map:
            entry = dict(data)
            entry["symbol"] = sym
            entry["pool_sources"] = [source_tag]
            pool_map[sym] = entry
            pool_order.append(sym)
            return entry
        entry = pool_map[sym]
        if source_tag not in entry["pool_sources"]:
            entry["pool_sources"].append(source_tag)
        # 保留较丰富的结构化字段
        for field in ("factors", "czsc", "mine_clearance", "scores", "financial", "valuation"):
            if not entry.get(field) and data.get(field):
                entry[field] = data[field]
        return entry

    # 2. 注入池 A：V2_TREND Top 20
    for idx, c in enumerate(raw_v2, start=1):
        sym_raw = str(c.get("symbol") or "").strip()
        if not sym_raw:
            continue
        try:
            sym = normalize_symbol(sym_raw)
        except ValueError:
            continue
        rank_val = int(c.get("rank") or idx)
        entry = _upsert_entry(sym, dict(c), f"V2 #{rank_val}")
        entry["v2_rank"] = rank_val
        entry["selection_source"] = str(c.get("selection_source") or "top_n")
        cnt_10d = int(appear_10d_map.get(sym, 1))
        entry["appear_10d"] = cnt_10d
        entry["is_first_entry_10d"] = cnt_10d <= 1

    # 2b. 注入短线爆发池：BURST_SWING Top 20（打板+爆发波段专属池；双池重合股保留 V2_TREND 主轨，不覆写成短线爆发）
    for idx, bc in enumerate(raw_burst, start=1):
        sym_raw = str(bc.get("symbol") or "").strip()
        if not sym_raw:
            continue
        try:
            sym = normalize_symbol(sym_raw)
        except ValueError:
            continue
        b_rank = int(bc.get("rank") or idx)
        entry = _upsert_entry(sym, dict(bc), f"爆发波段 #{b_rank}")
        entry["burst_rank"] = b_rank
        if entry.get("v2_rank") is None:
            entry["strategy_track"] = str(bc.get("strategy_track") or "burst_swing")
            entry.setdefault("selection_source", "burst_swing")
        else:
            entry["strategy_track"] = str(entry.get("strategy_track") or "v2_trend")

    # 3. 注入池 B：用户自选股（SQLite + 传入的 extra_candidates）
    watchlist_notes: Dict[str, str] = {}
    watchlist_names: Dict[str, str] = {}
    watchlist_syms: List[str] = []
    if sqlite_store is not None:
        try:
            for row in sqlite_store.list_watchlist(order_by="added_at"):
                raw_s = str(row.get("symbol") or "").strip()
                if not raw_s:
                    continue
                try:
                    ns = normalize_symbol(raw_s)
                except ValueError:
                    continue
                watchlist_syms.append(ns)
                watchlist_notes[ns] = str(row.get("note") or "").strip()
                if row.get("name"):
                    watchlist_names[ns] = str(row["name"])
        except Exception:
            pass

    for ex in extra_candidates or []:
        if not isinstance(ex, dict) or not ex.get("symbol"):
            continue
        try:
            ns = normalize_symbol(str(ex["symbol"]))
        except ValueError:
            continue
        if ns not in watchlist_syms:
            watchlist_syms.append(ns)
        note_txt = str(ex.get("watchlist_note") or ex.get("note") or "").strip()
        if note_txt:
            watchlist_notes[ns] = note_txt
        ex_copy = dict(ex)
        if ns in pool_map:
            entry = _upsert_entry(ns, ex_copy, "自选")
            entry["selection_source"] = "top_and_watchlist"
            if note_txt and not entry.get("watchlist_note"):
                entry["watchlist_note"] = note_txt
        else:
            entry = _upsert_entry(ns, ex_copy, "自选")
            entry["selection_source"] = str(ex_copy.get("selection_source") or "watchlist_only")
            entry["watchlist_note"] = note_txt

    missing_wl_syms: List[str] = []
    for ns in watchlist_syms:
        if ns in pool_map:
            entry = pool_map[ns]
            if "自选" not in entry["pool_sources"]:
                entry["pool_sources"].append("自选")
            if entry.get("v2_rank") is not None:
                entry["selection_source"] = "top_and_watchlist"
            if watchlist_notes.get(ns) and not entry.get("watchlist_note"):
                entry["watchlist_note"] = watchlist_notes[ns]
        else:
            missing_wl_syms.append(ns)

    # 若自选股未在 V2 或 extra_candidates 中，自动从本地 Parquet 轻量补读最新收盘价与当日涨跌幅（零外网、严格 <= eff_date）
    if missing_wl_syms and cfg.daily_bars_dir.exists():
        try:
            p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
            wl_df = p_store.query_daily_bars(
                symbols=missing_wl_syms,
                as_of_date=eff_date,
                include_turnover_rate=False,
            )
            if not wl_df.empty:
                for ns, grp in wl_df.groupby("symbol", sort=False):
                    g = grp.sort_values("dt")
                    if g.empty:
                        continue
                    last_row = g.iloc[-1]
                    last_c = float(last_row["close"])
                    prev_c = float(g.iloc[-2]["close"]) if len(g) >= 2 else last_c
                    pct_1d = round((last_c - prev_c) / prev_c * 100.0, 2) if prev_c > 0 else 0.0
                    wl_entry = {
                        "symbol": str(ns),
                        "name": watchlist_names.get(str(ns), str(ns)),
                        "latest_date": last_row["dt"].strftime("%Y-%m-%d"),
                        "latest_close": round(last_c, 2),
                        "pct_chg_1d": pct_1d,
                        "final_score": 68.0,
                        "main_concept": "我的自选",
                        "selection_source": "watchlist_only",
                        "watchlist_note": watchlist_notes.get(str(ns), ""),
                    }
                    _upsert_entry(str(ns), wl_entry, "自选")
        except Exception as exc:
            logger.debug("从本地 Parquet 轻量补齐自选股收盘价跳过: %s", exc)

    # 4. 注入池 C：领涨主线 Top 15×10 全量宽进（覆盖跨主线共振 + 全部 15 条主线前排龙头）
    mainline_items, mainline_raw_count = (
        _load_safe_mainline_items(cfg, rec_repo, eff_date) if include_mainline else ([], 0)
    )
    mainline_added = 0
    for ml in mainline_items:
        sym = ml["symbol"]
        cross_cnt = int(ml.get("cross_concept_count") or 1)
        tag = f"跨{cross_cnt}主线" if cross_cnt >= 2 else "主线Top10"
        if sym in pool_map:
            existing = pool_map[sym]
            if tag not in existing["pool_sources"]:
                existing["pool_sources"].append(tag)
            existing["cross_concept_count"] = max(int(existing.get("cross_concept_count") or 0), cross_cnt)
            if ml.get("matched_concepts"):
                existing["matched_concepts"] = list(ml["matched_concepts"])
            cur_concept = str(existing.get("main_concept") or "").strip()
            if not cur_concept or cur_concept in ("非主线", "非Top15主线", "我的自选", "-"):
                existing["main_concept"] = ml.get("main_concept") or cur_concept
            continue
        if mainline_added >= max(0, int(max_mainline_extra)):
            continue
        close_px = _safe_float(ml.get("latest_close")) or 0.0
        if not (0.0 < close_px <= float(cfg.max_stock_price)):
            continue
        ml_copy = dict(ml)
        if not ml_copy.get("final_score"):
            ml_copy["final_score"] = 72.0 if cross_cnt >= 2 else 68.0
        entry = _upsert_entry(sym, ml_copy, tag)
        entry["selection_source"] = "mainline_extra"
        entry["cross_concept_count"] = cross_cnt
        mainline_added += 1

    # 5. 注入池 D：独立打板观察雷达黄金池（情绪强化标签）
    lu_gold_syms = _load_safe_limit_up_gold_symbols(cfg, eff_date) if include_limit_up else []
    for g_sym in lu_gold_syms:
        if g_sym in pool_map and "打板黄金" not in pool_map[g_sym]["pool_sources"]:
            pool_map[g_sym]["pool_sources"].append("打板黄金")

    # 5b. 注入池 E：同花顺热股榜 Top 10 & 飙升榜 Top 10（短线人气与双榜共振活口）
    raw_hot_top10 = [x for x in (top_file.get("hot_stocks_top10") or []) if isinstance(x, dict)]
    raw_sky_top10 = [x for x in (top_file.get("skyrocket_stocks_top10") or []) if isinstance(x, dict)]
    hot_rank_map: Dict[str, Dict[str, Any]] = {}
    sky_rank_map: Dict[str, Dict[str, Any]] = {}
    for idx, it in enumerate(raw_hot_top10, start=1):
        s_raw = str(it.get("symbol") or "").strip()
        if not s_raw:
            continue
        try:
            ns = normalize_symbol(s_raw)
        except ValueError:
            continue
        hot_rank_map[ns] = {"rank": int(it.get("rank") or idx), "name": str(it.get("name") or ns), "heat": _safe_float(it.get("heat"))}
    for idx, it in enumerate(raw_sky_top10, start=1):
        s_raw = str(it.get("symbol") or "").strip()
        if not s_raw:
            continue
        try:
            ns = normalize_symbol(s_raw)
        except ValueError:
            continue
        sky_rank_map[ns] = {"rank": int(it.get("rank") or idx), "name": str(it.get("name") or ns), "heat": _safe_float(it.get("heat"))}

    dual_hot_syms = set(hot_rank_map.keys()) & set(sky_rank_map.keys())
    all_hot_syms = list(dict.fromkeys([*hot_rank_map.keys(), *sky_rank_map.keys()]))
    missing_hot_syms: List[str] = []
    for ns in all_hot_syms:
        h_info = hot_rank_map.get(ns)
        s_info = sky_rank_map.get(ns)
        is_dual = ns in dual_hot_syms
        if ns in pool_map:
            entry = pool_map[ns]
            if is_dual and "⚡双榜共振" not in entry["pool_sources"]:
                entry["pool_sources"].append("⚡双榜共振")
            if h_info:
                entry["hot_rank"] = h_info["rank"]
                h_tag = f"热股#{h_info['rank']}"
                if h_tag not in entry["pool_sources"]:
                    entry["pool_sources"].append(h_tag)
            if s_info:
                entry["skyrocket_rank"] = s_info["rank"]
                s_tag = f"飙升#{s_info['rank']}"
                if s_tag not in entry["pool_sources"]:
                    entry["pool_sources"].append(s_tag)
            entry["is_dual_hot"] = is_dual
        else:
            missing_hot_syms.append(ns)

    hot_extra_added = 0
    if missing_hot_syms and cfg.daily_bars_dir.exists():
        try:
            p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
            hot_df = p_store.query_daily_bars(
                symbols=missing_hot_syms,
                as_of_date=eff_date,
                include_turnover_rate=True,
            )
            if not hot_df.empty:
                for ns, grp in hot_df.groupby("symbol", sort=False):
                    ns_str = str(ns)
                    g = grp.sort_values("dt")
                    if g.empty:
                        continue
                    last_row = g.iloc[-1]
                    last_c = float(last_row["close"])
                    if not (0.0 < last_c <= float(cfg.max_stock_price)):
                        continue
                    prev_c = float(g.iloc[-2]["close"]) if len(g) >= 2 else last_c
                    pct_1d = round((last_c - prev_c) / prev_c * 100.0, 2) if prev_c > 0 else 0.0
                    ma5 = float(g["close"].tail(5).mean()) if len(g) >= 5 else last_c
                    bias_5 = round((last_c / ma5 - 1.0) * 100.0, 2) if ma5 > 0 else 0.0
                    turn_v = _safe_float(last_row.get("turnover_rate"))
                    h_info = hot_rank_map.get(ns_str)
                    s_info = sky_rank_map.get(ns_str)
                    is_dual = ns_str in dual_hot_syms
                    nm = (h_info or s_info or {}).get("name") or ns_str
                    src_tag = "⚡双榜共振" if is_dual else (f"热股#{h_info['rank']}" if h_info else f"飙升#{s_info['rank']}")
                    hot_entry = {
                        "symbol": ns_str,
                        "name": nm,
                        "latest_date": last_row["dt"].strftime("%Y-%m-%d"),
                        "latest_close": round(last_c, 2),
                        "pct_chg_1d": pct_1d,
                        "bias_ma5_pct": bias_5,
                        "latest_turnover": turn_v if (turn_v is not None and turn_v > 0) else None,
                        "final_score": 74.0 if is_dual else 70.0,
                        "main_concept": "人气双榜" if is_dual else ("热股人气" if h_info else "飙升异动"),
                        "selection_source": "hot_list",
                        "strategy_track": "burst_swing",
                        "hot_rank": h_info["rank"] if h_info else None,
                        "skyrocket_rank": s_info["rank"] if s_info else None,
                        "is_dual_hot": is_dual,
                    }
                    entry = _upsert_entry(ns_str, hot_entry, src_tag)
                    if is_dual and h_info:
                        entry["pool_sources"].append(f"热股#{h_info['rank']}")
                    if is_dual and s_info:
                        entry["pool_sources"].append(f"飙升#{s_info['rank']}")
                    hot_extra_added += 1
        except Exception as exc:
            logger.debug("从本地 Parquet 轻量补齐热榜/飙升股行情跳过: %s", exc)

    # 6. 统一补齐缓存财报、执行确定性预排雷与优先级评分
    qualified: List[Dict[str, Any]] = []
    eliminated: List[EliminatedWarningItem] = []

    for sym in pool_order:
        cand = pool_map[sym]
        if not cand.get("financial") and sym in merged_fin:
            cand["financial"] = merged_fin[sym]
        is_wl = "自选" in (cand.get("pool_sources") or [])
        passed, rej_cat, rej_reason = _evaluate_candidate_pre_filter(cand, cfg=cfg, is_watchlist=is_wl)
        if not passed:
            rank_hint = f"V2 #{cand['v2_rank']}" if cand.get("v2_rank") else (cand["pool_sources"][0] if cand.get("pool_sources") else "候选池")
            eliminated.append(
                EliminatedWarningItem(
                    symbol=sym,
                    name=str(cand.get("name") or sym),
                    pool_sources=list(cand.get("pool_sources") or []),
                    rank_hint=rank_hint,
                    reject_category=rej_cat,
                    reject_reason=rej_reason,
                )
            )
            continue

        # 计算短线热点进攻优先综合分（方案 A：主线共振 + 热榜/飙升人气 + 多池交叉 + 健康启动）
        base_score = _safe_float(cand.get("final_score")) or 62.0
        bonus = 0.0
        pool_srcs = list(cand.get("pool_sources") or [])
        cross_cnt = int(cand.get("cross_concept_count") or 0)
        main_concept_str = str(cand.get("main_concept") or "").strip()
        is_in_mainline = bool(
            cross_cnt >= 1
            or (main_concept_str and main_concept_str not in ("非主线", "非Top15主线", "我的自选", "主板趋势", "-"))
            or any(str(s).startswith(("跨", "主线")) for s in pool_srcs)
        )
        is_dual_hot = bool(cand.get("is_dual_hot"))
        hot_rk = cand.get("hot_rank")
        sky_rk = cand.get("skyrocket_rank")
        has_hot_signal = bool(is_dual_hot or hot_rk is not None or sky_rk is not None)
        is_burst_track = _is_short_burst_candidate(cand, cfg=cfg)

        # 1) 主线共振加权（主线核心显著优先，纯冷门非主线慢票降权）
        if cross_cnt >= 5:
            bonus += 10.0
        elif cross_cnt >= 3:
            bonus += 7.5
        elif cross_cnt >= 2:
            bonus += 5.0
        elif is_in_mainline:
            bonus += 3.0
        elif not has_hot_signal and not is_burst_track and not is_wl:
            bonus -= 4.5

        # 2) 同花顺热股榜 / 飙升榜 / 双榜共振人气加权
        if is_dual_hot:
            bonus += 8.5
        elif has_hot_signal:
            bonus += 4.5
            best_rk = min(int(hot_rk or 99), int(sky_rk or 99))
            if best_rk <= 5:
                bonus += 1.5

        # 3) 多池交叉验证加权 & 首登加分
        if len(pool_srcs) >= 3:
            bonus += 5.0
        elif len(pool_srcs) >= 2:
            bonus += 2.5
        if bool(cand.get("is_first_entry_10d")) and cand.get("v2_rank") is not None:
            bonus += 2.0

        # 4) 健康启动区加分（红盘且未严重追高）
        factors_m = cand.get("factors") if isinstance(cand.get("factors"), Mapping) else {}
        bias_v = _safe_float(cand.get("bias_ma5_pct") if cand.get("bias_ma5_pct") is not None else factors_m.get("bias_ma5_pct"))
        pct_v = _safe_float(cand.get("pct_chg_1d") if cand.get("pct_chg_1d") is not None else factors_m.get("pct_chg_1d"))
        if bias_v is not None and bias_v <= 8.5 and pct_v is not None and pct_v > 0.0:
            bonus += 2.5

        fin_brief, fin_loss, _ = _format_financial_brief(
            cand.get("financial") if isinstance(cand.get("financial"), Mapping) else None
        )
        cand["financial_brief"] = fin_brief
        cand["burst_loss_warn"] = False
        if fin_loss:
            loss_policy = str(getattr(cfg.burst_swing_filter, "q3_loss_policy", "yellow_warn") or "yellow_warn").strip().lower()
            if is_burst_track and not is_wl and loss_policy in ("yellow_warn", "allow"):
                bonus -= 6.0 if loss_policy == "yellow_warn" else 0.0
                cand["burst_loss_warn"] = loss_policy == "yellow_warn"
                cand["financial_brief"] = f"{fin_brief}｜短博禁格局"
            else:
                bonus -= 12.0  # 自选或严格亏损股压低进攻优先级并重点警示
        elif isinstance(cand.get("financial"), Mapping) and cand.get("financial"):
            roe = _safe_float(cand["financial"].get("roe_deduct_pct"))
            np_yoy = _safe_float(cand["financial"].get("net_profit_yoy_pct"))
            if (roe is not None and roe >= 5.0) or (np_yoy is not None and np_yoy > 0.0):
                bonus += 3.0

        mine = cand.get("mine_clearance") if isinstance(cand.get("mine_clearance"), Mapping) else {}
        mine_sc = _safe_float(mine.get("score"))
        if mine_sc is not None and 55.0 <= mine_sc < 70.0:
            bonus -= 4.0

        close_px = _safe_float(cand.get("latest_close")) or 0.0
        use_single_shot = bool(
            cfg.small_cap_risk.short_term_single_shot_on_breakout
            and _is_short_burst_candidate(cand, cfg=cfg)
        )
        eff_rcfg = (
            cfg.small_cap_risk.model_copy(update={"entry_sizing_mode": "single_shot"})
            if use_single_shot
            else cfg.small_cap_risk
        )
        # 注：仅对物理不可拆分的 1 手高价股(>95~155元)轻微降权；绝不因凑 >=75% 资金利用率而重排 Top 1 选股顺位
        sp = calculate_staged_position_plan(close_px, eff_rcfg)
        if sp.fallback_single_shot and not use_single_shot:
            bonus -= 3.0

        cand["focus_priority_score"] = round(base_score + bonus, 2)
        cand["staged_position_preview"] = sp.model_dump()
        qualified.append(cand)

    qualified.sort(
        key=lambda x: (
            float(x.get("focus_priority_score") or 0.0),
            float(x.get("final_score") or 0.0),
        ),
        reverse=True,
    )

    stats = {
        "as_of_date": eff_date,
        "v2_pool_count": len(raw_v2),
        "burst_pool_count": len(raw_burst),
        "watchlist_pool_count": len(watchlist_syms),
        "mainline_raw_count": mainline_raw_count,
        "mainline_unique_count": len(mainline_items),
        "mainline_extra_added": mainline_added,
        "hot_list_pool_count": len(all_hot_syms),
        "hot_list_extra_added": hot_extra_added,
        "dual_hot_count": len(dual_hot_syms),
        "limit_up_gold_count": len(lu_gold_syms),
        "raw_total_across_pools": len(raw_v2) + len(raw_burst) + len(watchlist_syms) + len(mainline_items) + len(all_hot_syms) + len(lu_gold_syms),
        "dedup_merged_count": len(pool_order),
        "pre_eliminated_count": len(eliminated),
        "qualified_count": len(qualified),
    }

    return {
        "as_of_date": eff_date,
        "qualified": qualified,
        "eliminated": eliminated,
        "pool_funnel_stats": stats,
        "watchlist_symbols": watchlist_syms,
    }


def _build_holding_action_plan(
    account_snapshot: AccountModeSnapshot,
    cfg: AppSettings,
    ai_by_sym: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any] | None:
    """当账户处于持仓状态时，构建优先执行的持仓应对剧本（严禁诱导新开第二票）。"""
    if account_snapshot.account_mode != "holding_stock" or not account_snapshot.holdings:
        return None
    primary_h = account_snapshot.holdings[0]
    sym = str(primary_h.get("symbol") or "")
    name = str(primary_h.get("name") or sym)
    shares = int(primary_h.get("shares") or 0)
    cost_px = _safe_float(primary_h.get("cost_price")) or 0.0
    curr_px = _safe_float(primary_h.get("current_price")) or cost_px
    pnl_pct = round((curr_px - cost_px) / cost_px * 100.0, 2) if cost_px > 0 and curr_px > 0 else _safe_float(primary_h.get("pnl_pct"))
    avail_cash = float(account_snapshot.available_cash)

    # 判断是否还有余钱可用于右侧确认加仓（如当前仅建了约 50% 底仓）
    can_addon_lots = int(avail_cash // (curr_px * 100.0 + cfg.small_cap_risk.min_commission)) if curr_px > 0 else 0
    addon_threshold_pct = round(float(cfg.small_cap_risk.addon_min_profit_pct) * 100.0, 1)
    if can_addon_lots >= 1:
        if pnl_pct is not None and pnl_pct >= addon_threshold_pct:
            addon_advice = (
                f"✅ 当前持仓已浮盈 {pnl_pct:+.2f}%（>= +{addon_threshold_pct:.1f}%），"
                f"剩余现金约 {avail_cash:,.0f} 元（可加 {can_addon_lots * 100} 股），若盘中右侧放量突破且站稳均价线可按纪律补足满仓，"
                "加仓后综合止损立刻上移至底仓成本或综合均价 -3%。"
            )
        else:
            addon_advice = (
                f"⛔ 当前持仓浮盈 {pnl_pct if pnl_pct is not None else 0.0:+.2f}% 未达 +{addon_threshold_pct:.1f}% 右侧加仓门槛，"
                "严禁亏损补仓！仅按底仓 -5% 硬止损与时间止损防守。"
            )
    ai_rec = ai_by_sym.get(sym)
    ai_note = ""
    if isinstance(ai_rec, Mapping):
        dash = ai_rec.get("dashboard") if isinstance(ai_rec.get("dashboard"), Mapping) else {}
        ai_note = str(dash.get("core_conclusion") or "")

    if can_addon_lots < 1:
        ai_track = str((ai_rec or {}).get("strategy_track") or "").strip().lower()
        is_mr_holding = ai_track in ("burst_swing", "limit_up_relay") or cfg.small_cap_risk.primary_exit_mode == "momentum_ride"
        if is_mr_holding:
            addon_advice = (
                "当前已接近单票满仓，无余仓可加；短线持仓严格执行 Momentum Ride（涨停/站稳 MA5 守仓，"
                "-5% 硬止损、冲高长上影滞涨或断板收阴/破 MA5 即撤）。"
            )
        else:
            addon_advice = "当前已接近单票满仓，无余仓可加；按固定 T+3（-5% 硬止损）或收盘版 Hybrid V2 执行止盈止损即可。"

    hard_stop = round(cost_px * (1.0 + cfg.small_cap_risk.hard_stop_loss_pct), 2) if cost_px > 0 else None
    return {
        "symbol": sym,
        "name": name,
        "shares": shares,
        "cost_price": cost_px,
        "current_price": curr_px,
        "pnl_pct": pnl_pct,
        "available_cash": round(avail_cash, 2),
        "can_addon_shares": can_addon_lots * 100,
        "hard_stop_price": hard_stop,
        "addon_or_defense_advice": addon_advice,
        "ai_latest_note": ai_note,
    }


def _build_single_focus_pick(
    *,
    rank: int,
    tier: FocusTierLiteral,
    tier_label: str,
    cand: Mapping[str, Any],
    ai_rec: Mapping[str, Any] | None,
    override_item: Mapping[str, Any] | None,
    cfg: AppSettings,
    budget_cash: float,
    is_weak_market: bool,
    is_holding_mode: bool,
    market_regime_level: str = "unknown",
    has_v2_primary: bool = False,
) -> FocusStockPick:
    """为单只焦点股确定性组装行动卡（含两段式右侧建仓精确手数与止损价）。"""
    sym = normalize_symbol(str(cand.get("symbol") or (ai_rec or {}).get("symbol") or ""))
    name = str(cand.get("name") or (ai_rec or {}).get("stock_name") or sym)
    factors = cand.get("factors") if isinstance(cand.get("factors"), Mapping) else {}
    latest_close = _safe_float(
        cand.get("latest_close")
        or (ai_rec or {}).get("ref_close_price")
        or factors.get("latest_close")
    ) or 0.0
    pct_1d = _safe_float(cand.get("pct_chg_1d") if cand.get("pct_chg_1d") is not None else factors.get("pct_chg_1d"))

    dash = (ai_rec.get("dashboard") if isinstance(ai_rec, Mapping) and isinstance(ai_rec.get("dashboard"), Mapping) else {}) or {}
    t1_plan = dash.get("t1_plan") if isinstance(dash.get("t1_plan"), Mapping) else {}
    kl = dash.get("key_levels") if isinstance(dash.get("key_levels"), Mapping) else {}

    eff_rcfg = cfg.small_cap_risk.model_copy(
        update={"account_capital": budget_cash if budget_cash >= 1000.0 else float(cfg.small_cap_risk.account_capital)}
    )
    is_short_burst = _is_short_burst_candidate(cand, cfg=cfg)
    raw_entry_mode_preview = str(t1_plan.get("entry_mode") or "")
    regime_norm = str(market_regime_level or "unknown").strip().lower()
    pool_srcs_norm = list(cand.get("pool_sources") or [])
    is_mainline_or_hot = bool(
        int(cand.get("cross_concept_count") or 0) >= 1
        or bool(cand.get("is_dual_hot"))
        or cand.get("hot_rank") is not None
        or cand.get("skyrocket_rank") is not None
        or any(str(s).startswith(("跨", "主线", "热股", "飙升", "⚡双榜")) for s in pool_srcs_norm)
    )
    # 黄灯（结构轮动期）对主线核心/高人气短线股降级为两段式 50% 底仓试错（不强行单笔满仓，也不一刀切禁买）
    yellow_trial_mode = bool(
        is_short_burst
        and not is_weak_market
        and not is_holding_mode
        and regime_norm != "strong"
        and is_mainline_or_hot
    )
    use_single_shot_pick = bool(
        eff_rcfg.short_term_single_shot_on_breakout
        and (is_short_burst or raw_entry_mode_preview == "limit_up_relay")
        and not yellow_trial_mode
    )
    if use_single_shot_pick:
        eff_rcfg = eff_rcfg.model_copy(update={"entry_sizing_mode": "single_shot"})
    elif yellow_trial_mode:
        eff_rcfg = eff_rcfg.model_copy(update={"entry_sizing_mode": "two_stage"})
    max_hard_stop = (
        round(math.floor(latest_close * (1.0 + eff_rcfg.hard_stop_loss_pct) * 100.0) / 100.0, 2)
        if latest_close > 0.0
        else 0.0
    )
    raw_stop = _safe_float(t1_plan.get("hard_stop_price") or kl.get("stop_loss_price"))
    eff_stop = round(min(raw_stop, max_hard_stop), 2) if (raw_stop and raw_stop > 0 and max_hard_stop > 0) else max_hard_stop
    staged_plan = calculate_staged_position_plan(latest_close, eff_rcfg, stop_loss_price=eff_stop or None)

    ma = factors.get("ma") if isinstance(factors.get("ma"), Mapping) else {}
    support_px = _safe_float(kl.get("support_price")) or _safe_float(ma.get("MA5")) or (
        round(latest_close * 0.975, 2) if latest_close > 0 else None
    )
    resistance_px = _safe_float(kl.get("resistance_price")) or (
        round(latest_close * 1.06, 2) if latest_close > 0 else None
    )

    fin_brief, _, _ = _format_financial_brief(
        cand.get("financial") if isinstance(cand.get("financial"), Mapping) else None
    )
    if cand.get("financial_brief") and "短博禁格局" in str(cand.get("financial_brief")):
        fin_brief = str(cand["financial_brief"])
    pool_sources = list(cand.get("pool_sources") or [])
    if not pool_sources and cand.get("v2_rank") is not None:
        pool_sources = [f"V2 #{cand['v2_rank']}"]

    eff_track = str(cand.get("strategy_track") or ("burst_swing" if is_short_burst else "v2_trend")).strip().lower()
    burst_loss_warn = bool(cand.get("burst_loss_warn", False))
    regime_defense_warn = bool(
        is_short_burst
        and not is_weak_market
        and not is_holding_mode
        and getattr(cfg.burst_swing_filter, "require_green_regime_for_attack", True)
        and regime_norm != "strong"
    )
    # 仅非主线/非热点的纯爆发股在黄灯期锁死 watch_only；主线核心/高人气股允许黄灯 50% 底仓两段式试错
    block_yellow_burst = bool(regime_defense_warn and not yellow_trial_mode)

    ump_status = str((ai_rec or {}).get("ump_status") or (ai_rec or {}).get("ump_verdict", {}).get("status") or "pre_screened")
    final_rating = str((ai_rec or {}).get("final_rating") or ("观望" if is_weak_market else "待确认关注"))
    ai_score = _safe_float((ai_rec or {}).get("ai_score"))
    quant_score = round(_safe_float(cand.get("final_score") or (ai_rec or {}).get("quant_score")) or 0.0, 2)

    default_mode = (
        "intraday_pullback"
        if yellow_trial_mode
        else (("limit_up_relay" if (pct_1d is not None and pct_1d >= 9.5) else "breakout_follow") if is_short_burst else "intraday_pullback")
    )
    entry_mode = str(t1_plan.get("entry_mode") or default_mode)
    if is_weak_market or is_holding_mode or block_yellow_burst or final_rating in ("回避", "观望"):
        entry_mode = "watch_only"

    is_synergy_burst_fallback = bool(
        is_short_burst and has_v2_primary and not is_weak_market and not is_holding_mode and not regime_defense_warn
    )

    # 一句话核心逻辑（优先外部聚焦覆盖 → AI 结论 → 确定性因子拼接）
    override_thesis = str((override_item or {}).get("one_line_thesis") or "").strip()
    ai_conclusion = str(dash.get("core_conclusion") or "").strip()
    if override_thesis:
        thesis = override_thesis
    elif ai_conclusion:
        thesis = ai_conclusion
    elif is_short_burst:
        concept = str(cand.get("main_concept") or "短线主线")
        loss_tip = "（⚠️ 亏损题材仅限短线快出，严禁格局）" if burst_loss_warn else ""
        if is_synergy_burst_fallback:
            thesis = (
                f"【协同方案A·绿灯踏空替补｜{concept}】量化 {quant_score:.1f} 分，{fin_brief}；"
                f"仅当 V2 首选/备选次日竞价越界或一字踏空时方可替补单笔满仓击球（严禁重仓独立主攻），上涨守MA5走弱即撤{loss_tip}。"
            )
        else:
            thesis = f"【{concept}·短线爆发】量化 {quant_score:.1f} 分，{fin_brief}，按强转强/分时确认单笔满仓击球，上涨守MA5不动，走弱即撤{loss_tip}。"
    else:
        concept = str(cand.get("main_concept") or "主板趋势")
        first_tag = "近10日首登" if bool(cand.get("is_first_entry_10d")) else f"近10日第{int(cand.get('appear_10d') or 1)}次"
        thesis = f"【{concept}】{first_tag}，量化 {quant_score:.1f} 分，{fin_brief}，适合按冷静区承接试错。"

    # 明确底仓触发与放弃/走弱撤退红线
    override_trig = str((override_item or {}).get("action_trigger") or "").strip()
    mr_gap_min = float(cfg.small_cap_risk.mr_open_gap_min_pct)
    mr_gap_max = float(cfg.small_cap_risk.mr_open_gap_max_pct)
    mr_stag_days = int(cfg.small_cap_risk.mr_stagnation_days)
    mr_dd_pct = round(float(cfg.small_cap_risk.mr_trail_dd_pct) * 100.0, 1)

    if is_weak_market:
        action_trigger = "🔴 大盘红灯弱市，纪律要求 100% 空仓观望，仅观察盘面承接不开仓（14:55 前配置 1 天期国债逆回购）。"
    elif is_holding_mode:
        action_trigger = "📌 当前已有实盘持仓（MAX=1），本标的仅作换仓备选观察，清仓前严禁开仓。"
    elif override_trig:
        action_trigger = override_trig
    elif block_yellow_burst:
        action_trigger = (
            f"🟨【非绿灯防御观望】大盘未满4/5宽基绿灯且非主线核心，当前仅观望不开仓；"
            f"仅待重回绿灯且竞价冷静承接 [{mr_gap_min:+.1f}%, {mr_gap_max:+.1f}%] 转强时，再参考单笔 {staged_plan.initial_shares} 股。"
        )
    elif yellow_trial_mode:
        action_trigger = (
            f"🟨【黄灯主线试错】大盘结构轮动期，严禁追高！仅当早盘竞价冷静承接 [{mr_gap_min:+.1f}%, +4.0%] 且分时均价线不破转强时，"
            f"先建 50% 底仓 {staged_plan.initial_shares} 股（约 {staged_plan.initial_amount:.0f} 元，-5%硬止损 {eff_stop:.2f} 元）；"
            f"确认浮盈 >= +{staged_plan.addon_min_profit_pct * 100:.1f}% 且放量走强再补足余仓。"
        )
    elif t1_plan.get("trigger_condition"):
        action_trigger = str(t1_plan["trigger_condition"])
    elif use_single_shot_pick:
        ma5_ref = _safe_float(ma.get("MA5")) or support_px
        ma5_txt = f"（MA5 生命线 {ma5_ref:.2f} 元）" if ma5_ref else ""
        fallback_prefix = "【仅当 V2 首选/备选竞价越界或一字踏空时替补上车】" if is_synergy_burst_fallback else ""
        action_trigger = (
            f"{fallback_prefix}早盘竞价冷静承接 [{mr_gap_min:+.1f}%, {mr_gap_max:+.1f}%] 且分时均价线不破转强/放量扫板回封时，单笔满仓 {staged_plan.initial_shares} 股"
            f"（约 {staged_plan.initial_amount:.0f} 元）；买入后涨停或稳站 MA5{ma5_txt} 锁仓不动。"
        )
    else:
        if staged_plan.can_split:
            action_trigger = (
                f"竞价守住 -1.5% 下限（优先 [-1.5%, +3.0%] 冷静回踩，强势突破可放宽承接至 +8.0%）且分时均价线承接不破时，先建底仓 {staged_plan.initial_shares} 股"
                f"（约 {staged_plan.initial_amount:.0f} 元）；确认浮盈 >= +{staged_plan.addon_min_profit_pct * 100:.1f}% 且右侧放量突破后再加仓 {staged_plan.addon_shares} 股。"
            )
        else:
            action_trigger = (
                f"竞价守住 -1.5% 下限（优先 [-1.5%, +3.0%]，强势突破承接上限 +8.0%）回踩企稳时严格小仓/单笔 {staged_plan.initial_shares} 股介入（{staged_plan.note}）。"
            )

    override_abandon = str((override_item or {}).get("abandon_condition") or "").strip()
    default_abandon = (
        f"竞价低开 < {mr_gap_min:+.1f}% 或高开 > {mr_gap_max:+.1f}%（抢筹大面陷阱）直接放弃；"
        f"持股期触及 -5% 止损({eff_stop:.2f}元)、{mr_stag_days}日滞涨、冲高长上影、断板收阴、破MA5或浮盈>=10%回撤{mr_dd_pct:.1f}%即撤。"
        if is_short_burst
        else "竞价低开 < -1.5%（核按钮）或高开 > +8.0%（接近一字极度一致）直接放弃，底仓买后浮亏走弱坚决不补仓，跌破硬止损即刻离场。"
    )
    abandon_cond = (
        override_abandon
        or str(t1_plan.get("invalid_condition") or "").strip()
        or default_abandon
    )

    as_of_dt = str(cand.get("as_of_date") or cand.get("latest_date") or (ai_rec or {}).get("as_of_date") or "").strip()[:10]
    safe_sym = sym.replace(".", "_")
    chart_file = cfg.charts_dir / f"{safe_sym}_{as_of_dt}.html" if as_of_dt else None
    chart_url = f"/charts/{chart_file.name}" if (chart_file is not None and chart_file.exists()) else f"/api/stocks/{sym}/chart"

    return FocusStockPick(
        rank=rank,
        tier=tier,
        tier_label=tier_label,
        symbol=sym,
        name=name,
        latest_close=round(latest_close, 2),
        pct_chg_1d=round(pct_1d, 2) if pct_1d is not None else None,
        main_concept=str(cand.get("main_concept") or "非Top15主线"),
        pool_sources=pool_sources,
        v2_rank=cand.get("v2_rank"),
        is_first_entry_10d=bool(cand.get("is_first_entry_10d", False)),
        appear_10d=int(cand.get("appear_10d") or 0),
        quant_score=quant_score,
        ai_score=round(ai_score, 1) if ai_score is not None else None,
        final_rating=final_rating,
        ump_status=ump_status,
        financial_brief=fin_brief,
        one_line_thesis=thesis[:240],
        entry_mode=entry_mode,
        action_trigger=action_trigger[:260],
        abandon_condition=abandon_cond[:260],
        key_prices={
            "support_price": round(support_px, 2) if support_px is not None else None,
            "resistance_price": round(resistance_px, 2) if resistance_px is not None else None,
            "trial_stop_loss_price": staged_plan.trial_stop_loss_price,
            "addon_ref_price": staged_plan.addon_ref_price,
            "post_addon_stop_price": staged_plan.post_addon_stop_price,
        },
        staged_position=staged_plan.model_dump(),
        chart_url=chart_url,
        strategy_track=eff_track,
        burst_loss_warn=burst_loss_warn,
        regime_defense_warn=regime_defense_warn,
    )


def build_daily_focus_plan(
    *,
    settings: AppSettings | None = None,
    as_of_date: str | None = None,
    v2_candidates: Sequence[Dict[str, Any]] | None = None,
    burst_candidates: Sequence[Dict[str, Any]] | None = None,
    extra_candidates: Sequence[Dict[str, Any]] | None = None,
    ai_decisions: Sequence[Mapping[str, Any]] | None = None,
    market_regime: Mapping[str, Any] | None = None,
    repository: RecommendationRepository | None = None,
    app_sqlite: AppSQLiteStore | None = None,
    financials_map: Mapping[str, Mapping[str, Any]] | None = None,
    external_focus_override: Mapping[str, Any] | None = None,
    source: str = "rule_auto",
    model_name: str = "",
    max_picks: int = DEFAULT_MAX_FOCUS_PICKS,
    save_to_disk: bool = True,
) -> DailyFocusPlan:
    """
    综合四大候选池、只读实盘账本状态、大盘水位与 AI/UMP 裁决，确定性生成并可选落盘「每日 3 分钟聚焦行动台」。
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()

    agg = aggregate_multi_pool_candidates(
        settings=cfg,
        v2_candidates=v2_candidates,
        burst_candidates=burst_candidates,
        as_of_date=as_of_date,
        repository=repository,
        app_sqlite=app_sqlite,
        extra_candidates=extra_candidates,
        financials_map=financials_map,
    )
    plan_date = str(agg["as_of_date"])
    account_snap = load_account_mode_snapshot(cfg)

    # 加载同日防未来函数大盘水位
    regime_dict: Dict[str, Any] = dict(market_regime) if isinstance(market_regime, Mapping) else {}
    if not regime_dict:
        regime_dict = (
            load_safe_market_regime(data_store_dir=cfg.data_store_dir, as_of_date=plan_date, benchmark_store=None)
            or {}
        )
    regime_level = str(regime_dict.get("level") or "unknown").lower()
    is_weak_market = regime_level == "weak"

    # 汇总同日 AI 决策（传入优先，否则读取 SQLite 同日真实/最新记录）
    ai_by_sym: Dict[str, Dict[str, Any]] = {}
    if ai_decisions is not None:
        for item in ai_decisions:
            if isinstance(item, Mapping) and item.get("symbol"):
                try:
                    ai_by_sym[normalize_symbol(str(item["symbol"]))] = dict(item)
                except ValueError:
                    continue
    else:
        rec_repo = repository
        if rec_repo is None and cfg.sqlite_path.exists():
            try:
                rec_repo = RecommendationRepository(cfg.sqlite_path)
            except Exception:
                rec_repo = None
        if rec_repo is not None:
            try:
                recs = rec_repo.list_recommendations(as_of_date=plan_date, include_mock=True)
                for r in recs:
                    sym = normalize_symbol(str(r["symbol"]))
                    prev = ai_by_sym.get(sym)
                    if prev is None or (not r.get("is_mock"), int(r.get("id") or 0)) >= (
                        not prev.get("is_mock"),
                        int(prev.get("id") or 0),
                    ):
                        ai_by_sym[sym] = dict(r)
            except Exception as exc:
                logger.debug("读取同日 AI 推荐失败，降级使用纯量化聚焦: %s", exc)

    # 把 AI/UMP 明确 veto 或回避的标的从健康聚焦池转入淘汰警示区
    eliminated_list: List[EliminatedWarningItem] = list(agg["eliminated"])
    eliminated_syms = {e.symbol for e in eliminated_list}
    cand_by_sym: Dict[str, Dict[str, Any]] = {}
    healthy_pool: List[Dict[str, Any]] = []

    for c in agg["qualified"]:
        sym = normalize_symbol(str(c["symbol"]))
        cand_by_sym[sym] = c
        rec = ai_by_sym.get(sym)
        if rec is not None:
            ump_st = str(rec.get("ump_status") or rec.get("ump_verdict", {}).get("status") or "")
            f_rating = str(rec.get("final_rating") or "")
            is_wl = "自选" in (c.get("pool_sources") or [])
            if ump_st == "veto" or (f_rating == "回避" and not is_wl):
                if sym not in eliminated_syms:
                    ump_reasons = rec.get("ump_reasons") or (rec.get("ump_verdict") or {}).get("hits") or []
                    hit_txt = "；".join(
                        str(h.get("rule_name") or h.get("reason") or "")
                        for h in ump_reasons
                        if isinstance(h, Mapping)
                    )
                    eliminated_list.append(
                        EliminatedWarningItem(
                            symbol=sym,
                            name=str(c.get("name") or rec.get("stock_name") or sym),
                            pool_sources=list(c.get("pool_sources") or []),
                            rank_hint=f"V2 #{c['v2_rank']}" if c.get("v2_rank") else "AI核查",
                            reject_category="ump_veto",
                            reject_reason=f"AI/UMP 裁决为「{f_rating}」：{hit_txt or '风控规则一票否决'}",
                        )
                    )
                    eliminated_syms.add(sym)
                continue
        healthy_pool.append(c)

    # 兜底检查所有未在 agg["qualified"] 中但存在 UMP veto / 回避 裁决的 AI 标的，严防外部 focus_plan 绕过 UMP 一票否决
    for sym, rec in ai_by_sym.items():
        if sym in eliminated_syms:
            continue
        ump_st = str(rec.get("ump_status") or (rec.get("ump_verdict") or {}).get("status") or "")
        f_rating = str(rec.get("final_rating") or "")
        if ump_st == "veto" or f_rating == "回避":
            ump_reasons = rec.get("ump_reasons") or (rec.get("ump_verdict") or {}).get("hits") or []
            hit_txt = "；".join(
                str(h.get("rule_name") or h.get("reason") or "")
                for h in ump_reasons
                if isinstance(h, Mapping)
            )
            eliminated_list.append(
                EliminatedWarningItem(
                    symbol=sym,
                    name=str(rec.get("stock_name") or sym),
                    pool_sources=["AI核查"],
                    rank_hint="AI核查",
                    reject_category="ump_veto",
                    reject_reason=f"AI/UMP 裁决为「{f_rating}」：{hit_txt or '风控规则一票否决'}",
                )
            )
            eliminated_syms.add(sym)

    # 短线热点进攻优先（方案 A）：取消“V2 非主线霸占首位”的死板锁死，六池按 AI 评级 + 短线实战综合分统一竞榜
    # 纯自选兜底股默认排在进攻候选之后（并由下方保底逻辑稳占第 4 席“自选盯盘”）；若自选股同时命中主线/热榜/爆发/V2 则凭实力参与前 3 竞榜
    def _rank_key(c: Dict[str, Any]) -> Tuple[int, float, int, float, float]:
        sym = normalize_symbol(str(c["symbol"]))
        rec = ai_by_sym.get(sym)
        srcs = list(c.get("pool_sources") or [])
        is_wl_only_c = ("自选" in srcs) and len(srcs) == 1 and c.get("v2_rank") is None and not _is_short_burst_candidate(c, cfg=cfg)
        attack_slot_priority = 0 if is_wl_only_c else 1
        rating_boost = 0
        ai_sc = 0.0
        if rec is not None:
            fr = str(rec.get("final_rating") or "")
            if fr == "强烈看多":
                rating_boost = 3
            elif fr == "谨慎看多":
                rating_boost = 2
            elif fr == "观望":
                rating_boost = 0
            else:
                rating_boost = -1
            ai_sc = _safe_float(rec.get("ai_score")) or 0.0
        return (rating_boost, ai_sc, attack_slot_priority, float(c.get("focus_priority_score") or 0.0), float(c.get("final_score") or 0.0))

    healthy_pool.sort(key=_rank_key, reverse=True)

    # 选择最终 3~4 支焦点股：若外部 Bridge 提供了 focus_plan.picks 则优先按其指定顺序（但绝不放行已被 veto/红牌淘汰的票）
    eff_max = max(1, min(6, int(max_picks)))
    selected_tuples: List[Tuple[Dict[str, Any], Mapping[str, Any] | None]] = []
    chosen_syms: set[str] = set()

    if isinstance(external_focus_override, Mapping):
        for ov in external_focus_override.get("picks") or external_focus_override.get("focus_picks") or []:
            if not isinstance(ov, Mapping) or not ov.get("symbol"):
                continue
            try:
                ov_sym = normalize_symbol(str(ov["symbol"]))
            except ValueError:
                continue
            if ov_sym in chosen_syms or ov_sym in eliminated_syms:
                continue
            base_c = cand_by_sym.get(ov_sym)
            if base_c is None and ov_sym in ai_by_sym:
                r = ai_by_sym[ov_sym]
                base_c = {
                    "symbol": ov_sym,
                    "name": r.get("stock_name") or ov_sym,
                    "latest_close": r.get("ref_close_price") or 0.0,
                    "final_score": r.get("quant_score") or 0.0,
                    "pool_sources": ["AI聚焦指定"],
                }
            if base_c is not None:
                selected_tuples.append((base_c, ov))
                chosen_syms.add(ov_sym)
                if len(selected_tuples) >= eff_max:
                    break

    # 补足剩余席位（确保尽量覆盖前 3 优质主线/健康标的 + 1 个未涵盖的自选观察席位）
    for c in healthy_pool:
        if len(selected_tuples) >= eff_max:
            break
        sym = normalize_symbol(str(c["symbol"]))
        if sym in chosen_syms:
            continue
        selected_tuples.append((c, None))
        chosen_syms.add(sym)

    # 若用户有自选股尚未出现在前 3 中且还有 1 席位，确保在最后 1 席展示自选股状态
    wl_healthy = [
        c for c in healthy_pool
        if "自选" in (c.get("pool_sources") or []) and normalize_symbol(str(c["symbol"])) not in chosen_syms
    ]
    if wl_healthy and len(selected_tuples) == eff_max and eff_max >= 4:
        # 仅当第 4 席不是自选股且不是外部强指定时替换为自选股
        last_c, last_ov = selected_tuples[-1]
        if last_ov is None and "自选" not in (last_c.get("pool_sources") or []):
            selected_tuples[-1] = (wl_healthy[0], None)
            chosen_syms = {normalize_symbol(str(c["symbol"])) for c, _ in selected_tuples}

    # 大盘绿灯强攻期下，若短线爆发池有健康强股且当前聚焦席位尚无纯 BURST_SWING 标的，保留 1 席短线副攻位置
    if (
        cfg.enable_burst_swing_track
        and regime_level == "strong"
        and not is_weak_market
        and account_snap.account_mode != "holding_stock"
        and not any(_is_short_burst_candidate(c, cfg=cfg) for c, _ in selected_tuples)
    ):
        burst_healthy = [
            c
            for c in healthy_pool
            if _is_short_burst_candidate(c, cfg=cfg)
            and normalize_symbol(str(c["symbol"])) not in chosen_syms
            and "自选" not in (c.get("pool_sources") or [])
            and (float(c.get("final_score") or 0.0) >= 70.0)
        ]
        if burst_healthy:
            if len(selected_tuples) < eff_max:
                selected_tuples.append((burst_healthy[0], None))
            elif eff_max >= 2:
                # 尽量替换非外部指定、非首位首选、非纯自选观察席位的最后一个普通 V2 备选
                replace_idx: int | None = None
                for pos_i in range(len(selected_tuples) - 1, 0, -1):
                    cand_i, ov_i = selected_tuples[pos_i]
                    if ov_i is not None:
                        continue
                    is_wl_only_i = "自选" in (cand_i.get("pool_sources") or []) and cand_i.get("v2_rank") is None
                    if not is_wl_only_i:
                        replace_idx = pos_i
                        break
                if replace_idx is not None:
                    selected_tuples[replace_idx] = (burst_healthy[0], None)

    budget_cash = (
        float(account_snap.available_cash)
        if account_snap.account_mode == "empty_cash" and account_snap.available_cash >= 1000.0
        else float(cfg.small_cap_risk.account_capital)
    )
    has_v2_in_selected = any(
        not _is_short_burst_candidate(c, cfg=cfg)
        and (
            c.get("v2_rank") is not None
            or str(c.get("selection_source") or "") in ("top_n", "top_and_watchlist", "mainline_extra")
        )
        for c, _ in selected_tuples
    )
    focus_picks: List[FocusStockPick] = []
    for idx, (cand_item, ov_item) in enumerate(selected_tuples, start=1):
        sym = normalize_symbol(str(cand_item["symbol"]))
        is_wl_item = "自选" in (cand_item.get("pool_sources") or [])
        is_wl_only = is_wl_item and cand_item.get("v2_rank") is None
        is_burst_item = _is_short_burst_candidate(cand_item, cfg=cfg)
        if isinstance(ov_item, Mapping) and ov_item.get("tier") in ("primary", "backup", "hedge", "watchlist_check"):
            tier_val: FocusTierLiteral = ov_item["tier"]  # type: ignore[assignment]
            tier_lbl = next((lbl for t, lbl in _TIER_META if t == tier_val), f"#{idx} 焦点")
        elif idx <= 3:
            tier_val, tier_lbl = _TIER_META[idx - 1]
            if is_wl_only and idx == 3:
                tier_val, tier_lbl = "watchlist_check", "🛡️ 自选盯盘"
        elif idx == 4 and is_wl_item:
            tier_val, tier_lbl = "watchlist_check", "🛡️ 自选盯盘"
        else:
            tier_val, tier_lbl = "backup", f"🎯 备选 #{idx}"

        focus_picks.append(
            _build_single_focus_pick(
                rank=idx,
                tier=tier_val,
                tier_label=tier_lbl,
                cand=cand_item,
                ai_rec=ai_by_sym.get(sym),
                override_item=ov_item,
                cfg=cfg,
                budget_cash=budget_cash,
                is_weak_market=is_weak_market,
                is_holding_mode=(account_snap.account_mode == "holding_stock"),
                market_regime_level=regime_level,
                has_v2_primary=has_v2_in_selected,
            )
        )

    # 汇总大盘与外围总基调
    ext_macro = str((external_focus_override or {}).get("macro_brief") or "").strip() if isinstance(external_focus_override, Mapping) else ""
    if ext_macro:
        macro_brief = ext_macro
    else:
        reg_lbl = str(regime_dict.get("label") or "大盘水位待校准")
        above_cnt = regime_dict.get("above_ma20_count")
        valid_cnt = regime_dict.get("valid_indices")
        reg_tag = f"（五大宽基 {above_cnt}/{valid_cnt} 站上 MA20）" if above_cnt is not None and valid_cnt else ""
        if is_weak_market:
            macro_brief = (
                f"🔴 大盘处于{reg_lbl}{reg_tag}：严格执行总仓红灯空仓纪律，明日仅观察不新开仓；"
                "空仓现金于尾盘 14:55 前全额配置 1 天期国债逆回购（沪 204001 / 深 131810）。"
            )
        elif account_snap.account_mode == "holding_stock":
            macro_brief = f"📌 大盘处于{reg_lbl}{reg_tag}；您当前已有实盘持仓，优先按持仓应对剧本处理，清仓前不开第二票。"
        else:
            st = agg["pool_funnel_stats"]
            pool_desc = (
                f"六池去重 {st['dedup_merged_count']} 股"
                f"（主线 {st.get('mainline_unique_count', 0)} + 热榜/飙升 {st.get('hot_list_pool_count', 0)}"
                f" + 爆发 {st.get('burst_pool_count', 0)} + V2 {st.get('v2_pool_count', 0)} + 自选 {st.get('watchlist_pool_count', 0)}）"
            )
            review_hint = (
                "已完成 AI 终审定榜。"
                if source in ("antigravity_bridge", "llm_auto")
                else "当前为规则初筛，建议点击右上角「🤖 导出AI终审包」交由 AI 复核外围催化与缠论买点后定榜。"
            )
            macro_brief = (
                f"🎯 大盘处于{reg_lbl}{reg_tag}，账户空仓待机（短线热点进攻优先：黄灯期主线核心允许50%底仓试错，红灯严格空仓）。"
                f"已从{pool_desc}预排雷剔除 {len(eliminated_list)} 股，收口以下 {len(focus_picks)} 支焦点股；{review_hint}"
            )

    eff_source = source if source in ("antigravity_bridge", "llm_auto", "rule_auto") else "rule_auto"
    pool_stats = {
        **agg["pool_funnel_stats"],
        "final_eliminated_count": len(eliminated_list),
        "final_focus_count": len(focus_picks),
        "ai_reviewed": eff_source in ("antigravity_bridge", "llm_auto"),
    }
    plan = DailyFocusPlan(
        plan_date=plan_date,
        generated_at=_now_sh_iso(),
        source=eff_source,  # type: ignore[arg-type]
        model_name=model_name or ("rule-focus-planner-v1" if eff_source == "rule_auto" else eff_source),
        account_snapshot=account_snap,
        market_regime={
            "level": regime_dict.get("level", "unknown"),
            "color": regime_dict.get("color", "gray"),
            "label": regime_dict.get("label", "大盘水位未校准"),
            "above_ma20_count": regime_dict.get("above_ma20_count"),
            "valid_indices": regime_dict.get("valid_indices"),
            "position_cap": regime_dict.get("position_cap", ""),
            "is_climax_day": bool(regime_dict.get("is_climax_day", False)),
            "as_of_date": regime_dict.get("as_of_date", plan_date),
        },
        pool_funnel_stats=pool_stats,
        macro_brief=macro_brief,
        holding_action_plan=_build_holding_action_plan(account_snap, cfg, ai_by_sym),
        focus_picks=focus_picks,
        eliminated_warnings=eliminated_list[:16],
        staged_entry_rules={
            "synergy_mode": "dual_v2_first_burst_repo",
            "entry_sizing_mode": cfg.small_cap_risk.entry_sizing_mode,
            "initial_tranche_ratio": cfg.small_cap_risk.initial_tranche_ratio,
            "addon_min_profit_pct": cfg.small_cap_risk.addon_min_profit_pct,
            "addon_max_window_days": cfg.small_cap_risk.addon_max_window_days,
            "post_addon_stop_pct": cfg.small_cap_risk.post_addon_stop_pct,
            "hard_stop_loss_pct": cfg.small_cap_risk.hard_stop_loss_pct,
            "idle_cash_repo_rule": "空仓过夜或红灯观望日，14:55 前全额配置 1 天期国债逆回购（沪 204001 / 深 131810，T+1 早盘可用不误买股）。",
            "rule_summary": (
                "协同方案 A 终版（MAX=1）：V2 两段式主导（竞价守 -1.5% 下限，冷静优先 [-1.5%,+3.0%]/强势放宽承接至 +8.0%，第1笔 {int(round(cfg.small_cap_risk.initial_tranche_ratio * 100))}% 底仓试错 → "
                f"底仓浮盈 >= +{cfg.small_cap_risk.addon_min_profit_pct * 100:.1f}% 且 T+0尾盘/T+{cfg.small_cap_risk.addon_max_window_days} 右侧突破补足余仓；"
                "严禁亏损补仓；加仓后综合止损上移至 max(底仓成本, 综合均价×0.97)）；"
                "仅绿灯期 V2 踏空时由 BURST 轻量替补；不因凑利用率改变 Top 1 优先级；空仓过夜 14:55 前买 1 天期逆回购。"
            ),
        },
    )

    if save_to_disk:
        save_daily_focus_plan(plan, settings=cfg)
    return plan


def save_daily_focus_plan(plan: DailyFocusPlan, settings: AppSettings | None = None) -> Path:
    """将每日聚焦行动台原子落盘至 data_store/daily_focus_plan.json。"""
    cfg = settings or get_settings()
    out_path = cfg.data_store_dir / DAILY_FOCUS_PLAN_FILENAME
    _atomic_write_json(out_path, plan.model_dump())
    return out_path


def load_daily_focus_plan(settings: AppSettings | None = None) -> Dict[str, Any]:
    """读取已落盘的 data_store/daily_focus_plan.json，缺失时返回空字典。"""
    cfg = settings or get_settings()
    return _load_json_dict(cfg.data_store_dir / DAILY_FOCUS_PLAN_FILENAME)


def build_focus_ai_review_pack(
    *,
    settings: AppSettings | None = None,
    as_of_date: str | None = None,
    repository: RecommendationRepository | None = None,
    app_sqlite: AppSQLiteStore | None = None,
    max_attack_candidates: int = 15,
    save_to_disk: bool = True,
) -> Dict[str, Any]:
    """
    从六池宽进聚合结果中收口高纯度精筛包（Top 15 进攻候选 + 全部自选股），
    落盘至 data_store/focus_ai_review_pack.json 并生成 Antigravity 终审提示词，
    供 AI 结合外围催化/板块梯队/公告排雷/缠论买点最终定榜 3 进攻 + 1 自选。
    """
    cfg = settings or get_settings()
    cfg.ensure_directories()

    agg = aggregate_multi_pool_candidates(
        settings=cfg,
        as_of_date=as_of_date,
        repository=repository,
        app_sqlite=app_sqlite,
    )
    eff_date = str(agg["as_of_date"])
    account_snap = load_account_mode_snapshot(cfg)
    regime_dict = (
        load_safe_market_regime(data_store_dir=cfg.data_store_dir, as_of_date=eff_date, benchmark_store=None)
        or {}
    )
    qualified = list(agg["qualified"])
    wl_syms_set = set(agg.get("watchlist_symbols") or [])

    # 精选 Top N 进攻候选（同时保证至少保留前排主线、双榜热股、爆发与 V2 代表，避免单一分支刷屏）
    selected_attack: List[Dict[str, Any]] = []
    selected_syms: set[str] = set()
    concept_quota: Dict[str, int] = {}

    for c in qualified:
        if len(selected_attack) >= max(6, int(max_attack_candidates)):
            break
        sym = normalize_symbol(str(c["symbol"]))
        srcs = list(c.get("pool_sources") or [])
        is_wl_only = ("自选" in srcs) and len(srcs) == 1
        if is_wl_only or sym in selected_syms:
            continue
        mc = str(c.get("main_concept") or "其他").strip()
        # 同一细分概念在精筛包内最多占 5 席，留出空间给其他独立主线龙头与双榜热股
        if concept_quota.get(mc, 0) >= 5 and len(selected_attack) < max_attack_candidates - 2:
            continue
        selected_attack.append(c)
        selected_syms.add(sym)
        concept_quota[mc] = concept_quota.get(mc, 0) + 1

    # 补齐全部用户自选股（无论是否已在进攻池，都确保 AI 过目）
    watchlist_items: List[Dict[str, Any]] = []
    for c in qualified:
        sym = normalize_symbol(str(c["symbol"]))
        if sym in wl_syms_set or "自选" in (c.get("pool_sources") or []):
            watchlist_items.append(c)

    def _slim_item(c: Mapping[str, Any]) -> Dict[str, Any]:
        factors = c.get("factors") if isinstance(c.get("factors"), Mapping) else {}
        return {
            "symbol": normalize_symbol(str(c["symbol"])),
            "name": str(c.get("name") or c["symbol"]),
            "latest_close": _safe_float(c.get("latest_close")),
            "pct_chg_1d": _safe_float(c.get("pct_chg_1d") if c.get("pct_chg_1d") is not None else factors.get("pct_chg_1d")),
            "bias_ma5_pct": _safe_float(c.get("bias_ma5_pct") if c.get("bias_ma5_pct") is not None else factors.get("bias_ma5_pct")),
            "latest_turnover": _normalize_turnover_ratio(c.get("latest_turnover") if c.get("latest_turnover") is not None else factors.get("latest_turnover")),
            "main_concept": str(c.get("main_concept") or "非主线"),
            "matched_concepts": list(c.get("matched_concepts") or [])[:4],
            "cross_concept_count": int(c.get("cross_concept_count") or 0),
            "pool_sources": list(c.get("pool_sources") or []),
            "hot_rank": c.get("hot_rank"),
            "skyrocket_rank": c.get("skyrocket_rank"),
            "is_dual_hot": bool(c.get("is_dual_hot", False)),
            "quant_score": round(_safe_float(c.get("final_score")) or 0.0, 2),
            "focus_priority_score": round(_safe_float(c.get("focus_priority_score")) or 0.0, 2),
            "financial_brief": str(c.get("financial_brief") or "财报待补查"),
            "watchlist_note": str(c.get("watchlist_note") or ""),
            "strategy_track": str(c.get("strategy_track") or ("burst_swing" if _is_short_burst_candidate(c, cfg=cfg) else "v2_trend")),
        }

    slim_attack = [_slim_item(c) for c in selected_attack]
    slim_wl = [_slim_item(c) for c in watchlist_items]
    pack_path = cfg.data_store_dir / FOCUS_AI_REVIEW_PACK_FILENAME
    pack_payload = {
        "as_of_date": eff_date,
        "generated_at": _now_sh_iso(),
        "account_snapshot": account_snap.model_dump(),
        "market_regime": regime_dict,
        "pool_funnel_stats": agg["pool_funnel_stats"],
        "attack_candidates": slim_attack,
        "watchlist_candidates": slim_wl,
        "eliminated_sample": [e.model_dump() for e in agg["eliminated"][:10]],
    }
    if save_to_disk:
        _atomic_write_json(pack_path, pack_payload)

    attack_lines = "\n".join(
        f"- {it['symbol']} {it['name']}｜{it['main_concept']}｜来源:{','.join(it['pool_sources'][:4])}｜"
        f"收:{it['latest_close']}({(it['pct_chg_1d'] or 0):+.2f}%)｜乖离:{it['bias_ma5_pct'] if it['bias_ma5_pct'] is not None else '-'}%｜"
        f"实战分:{it['focus_priority_score']}｜{it['financial_brief']}"
        for it in slim_attack
    )
    wl_lines = "\n".join(
        f"- {it['symbol']} {it['name']}｜收:{it['latest_close']}({(it['pct_chg_1d'] or 0):+.2f}%)｜备注:{it['watchlist_note'] or '无'}"
        for it in slim_wl
    )
    prompt_text = (
        f"请担任我的 A 股短线主攻手，对我今日（{eff_date}）的「六池精筛终审包」进行 AI 终审定榜（3 只明日进攻焦点股 + 1 只自选盯盘股）。\n"
        f"1. 精筛包文件：`fusion_quant/data_store/{FOCUS_AI_REVIEW_PACK_FILENAME}`（大盘水位：{regime_dict.get('label', '待校准')}，账户状态：{account_snap.account_mode}，可用现金 {account_snap.available_cash:,.2f} 元）。\n"
        f"2. 请结合本地缠论结构（可调用 `analyze_stock_quant`）、外围政策/产业链催化、板块梯队地位与最新公告/减持/问询函排雷，从以下 {len(slim_attack)} 只进攻候选中精选 **3 只明日最强进攻股**，并从我的 {len(slim_wl)} 只自选股中挑选 **1 只最值得明日盯盘的自选股**（共 3+1）：\n"
        f"【六池精筛进攻候选 ({len(slim_attack)}只)】\n{attack_lines or '（无）'}\n"
        f"【我的自选池 ({len(slim_wl)}只)】\n{wl_lines or '（无）'}\n"
        f"3. 审定后请将严格符合 DecisionDashboardOutput Schema（含顶层 `focus_plan.picks` 精确 3+1 排位、`one_line_thesis`、`action_trigger`、`abandon_condition`）的 JSON 写入 `fusion_quant/data_store/antigravity_decisions.json`，写完后提示我在 :8866 行动台点击「📥 导入AI定榜」刷新。"
    )

    return {
        "status": "ok",
        "as_of_date": eff_date,
        "pack_path": str(pack_path),
        "attack_count": len(slim_attack),
        "watchlist_count": len(slim_wl),
        "pool_funnel_stats": agg["pool_funnel_stats"],
        "prompt": prompt_text,
        "attack_candidates": slim_attack,
        "watchlist_candidates": slim_wl,
    }
