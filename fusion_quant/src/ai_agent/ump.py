"""独立于主 LLM 的 UMP 短线接盘陷阱与打板雷区精准拦截裁判器（不误伤健康强势加速突破）。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from src.backtest.position_sizer import calculate_staged_position_plan
from src.config import SmallCapRiskConfig
from src.data.normalizer import normalize_symbol
from src.factors.limit_up import classify_limit_up_candidate, time_to_minutes

from .schemas import (
    DecisionDashboardOutput,
    RatingLiteral,
    StagedEntryPlan,
    T1ExecutionPlan,
    UMPRuleHit,
    UMPStatusLiteral,
    UMPVerdict,
    downgrade_rating,
)


@dataclass
class UMPConfig:
    """短线接盘陷阱 UMP 独立规则拦截阈值配置。"""

    # 陷阱 ①：高位爆量换手派发 / 高位天量滞涨 / V2 反天量换手防线
    high_turnover_threshold: float = 0.25  # 极端爆量换手阈值（小数口径，0.25=25%）
    v2_high_turnover_downgrade: float = 0.14  # Step 2 实证换手上限（>14% 裸 T+5 转负，追高型自动降级收紧）
    long_upper_shadow_close_strength: float = 0.35  # 长上影线收盘强度上限（(C-L)/(H-L) < 0.35）
    stagnation_max_pct_chg: float = 3.0  # 爆量换手但当日涨幅低于 3.0% 视为高位天量滞涨
    crash_vol_ratio_threshold: float = 2.5  # 异常放量杀跌量比下限
    crash_pct_chg_threshold: float = -4.0  # 异常放量杀跌跌幅上限（%）

    # 陷阱 ②：近 3 日主力连续大幅净流出且量价背离（仅在有真实资金流数据时生效）
    outflow_3d_ratio_downgrade: float = -0.03  # 3 日累计净流出占单日中位成交额 <= -3%
    outflow_3d_ratio_veto: float = -0.08  # 3 日累计净流出占比 <= -8% 且弱势直接否决
    outflow_3d_abs_threshold_yuan: float = -30_000_000.0  # 3 日累计净流出 <= -3000 万元
    capital_outflow_ratio_threshold: float = -0.08  # 兼容摘要单字段主力净流出占比阈值

    # 陷阱 ③：通达信扫雷红黄牌分层或近 1 个月大额限售解禁
    # 红牌（<55 或命中退市/造假/非标/立案严重项）一票否决；黄牌（55~70）仅降级收紧为分时低吸，不误杀纯情绪龙头
    mine_veto_score: float = 55.0
    mine_warn_score: float = 70.0
    max_lifting_ratio_pct: float = 5.0

    # 总闸门 ④：大盘体制门控与反透支/高潮防线（经 9 个月跨周期与锁死样本外参数高原验证）
    # 红灯弱市（五大宽基站上 MA20 < 2/5）默认一票否决看多信号转空仓观望；
    # 黄灯震荡（2~3/5 站上 MA20）或大盘单日普涨高潮（>= +1.5%）自动将追高计划降级收紧为分时承接低吸；
    # T0 MA5 乖离率 > 12% 属样本外负期望透支区，对追高型计划自动降级收紧为分时低吸
    enable_market_regime_gate: bool = True
    weak_regime_veto: bool = True
    neutral_regime_downgrade_chase: bool = True
    climax_day_downgrade_chase: bool = True
    climax_avg_pct_chg_threshold: float = 1.5
    overextended_bias_ma5_pct: float = 12.0
    bias_ma5_warn_pct: float = 8.0  # 短期 MA5 乖离率偏高轻度预警阈值（%）

    # 护栏 ⑦：基本面财报排雷护栏（仅在明确拉取到财报数据时触发，缺失时静默跳过）
    enable_financial_risk_gate: bool = True
    financial_high_debt_pct: float = 75.0
    financial_low_quick_ratio: float = 0.4

    # 护栏 ⑧：短线主攻轨（BURST_SWING / LIMIT_UP_RELAY）分轨风控参数（默认 v2_trend 保持旧契约兼容）
    strategy_track: str = "v2_trend"  # v2_trend | burst_swing | limit_up_relay
    burst_high_turnover_threshold: float = 0.28
    burst_overextended_bias_ma5_pct: float = 16.0
    burst_neutral_downgrade_chase: bool = False  # 短线轨不强拆成 V2 分时低吸，但非绿灯由下条硬护栏收紧观望
    burst_require_green_for_attack: bool = True  # 188 日盲测：BURST_MR_RED 黄灯 OOS 亏 -33.49%，非绿灯自动防御降级观望


def _resolve_strategy_track(
    *,
    explicit_track: str | None = None,
    candidate: Mapping[str, Any] | None = None,
    entry_mode: str | None = None,
    cfg: UMPConfig | None = None,
) -> str:
    """统一判定当前审计所处的策略轨道（v2_trend 稳健慢牛 vs burst_swing/limit_up_relay 短线主攻）。"""
    if explicit_track and str(explicit_track).strip():
        return str(explicit_track).strip().lower()
    if isinstance(candidate, Mapping):
        for k in ("strategy_track", "scoring_mode"):
            val = str(candidate.get(k) or "").strip().lower()
            if val in ("v2_trend", "burst_swing", "limit_up_relay"):
                return val
        sel = str(candidate.get("selection_source") or "").strip().lower()
        if sel in ("burst_swing", "limit_up_gold"):
            return sel if sel == "burst_swing" else "limit_up_relay"
    if str(entry_mode or "").strip().lower() == "limit_up_relay":
        return "limit_up_relay"
    return str((cfg.strategy_track if cfg else "") or "v2_trend").strip().lower()


def _extract_financial_risk_state(
    financial: Mapping[str, Any] | None,
    cfg: UMPConfig,
) -> Dict[str, Any] | None:
    """从候选股财报摘要中提取确定性风险标志（无有效财报数据时返回 None 静默跳过）。"""
    if not isinstance(financial, Mapping) or not financial:
        return None
    has_any_metric = any(
        financial.get(k) is not None
        for k in (
            "roe_deduct_pct",
            "roe_weighted_pct",
            "gross_margin_pct",
            "net_margin_pct",
            "net_profit_yoy_pct",
            "debt_to_asset_pct",
            "quick_ratio",
        )
    )
    if not has_any_metric and not financial.get("is_loss") and not financial.get("risk_flags"):
        return None

    roe_deduct = float(financial["roe_deduct_pct"]) if financial.get("roe_deduct_pct") is not None else None
    roe_weighted = float(financial["roe_weighted_pct"]) if financial.get("roe_weighted_pct") is not None else None
    gross_margin = float(financial["gross_margin_pct"]) if financial.get("gross_margin_pct") is not None else None
    net_margin = float(financial["net_margin_pct"]) if financial.get("net_margin_pct") is not None else None
    debt_ratio = float(financial["debt_to_asset_pct"]) if financial.get("debt_to_asset_pct") is not None else None
    quick_ratio = float(financial["quick_ratio"]) if financial.get("quick_ratio") is not None else None

    is_loss = bool(financial.get("is_loss")) or bool(
        (roe_deduct is not None and roe_deduct < 0.0)
        or (net_margin is not None and net_margin < 0.0)
        or (roe_weighted is not None and roe_weighted < 0.0)
    )
    is_neg_gm = bool(financial.get("is_negative_gross_margin")) or bool(
        gross_margin is not None and gross_margin < 0.0
    )
    deduct_water = bool(financial.get("deduct_water_warning")) or bool(
        roe_weighted is not None
        and roe_deduct is not None
        and (
            (roe_weighted >= 3.0 and roe_deduct < roe_weighted * 0.5)
            or (roe_weighted > 0.0 and roe_deduct <= 0.0)
        )
    )
    severe_debt = bool(
        debt_ratio is not None
        and debt_ratio >= float(cfg.financial_high_debt_pct)
        and quick_ratio is not None
        and quick_ratio < float(cfg.financial_low_quick_ratio)
    )
    return {
        "report_label": str(financial.get("report_label") or financial.get("report") or "最新财报"),
        "is_loss": is_loss,
        "is_negative_gross_margin": is_neg_gm,
        "deduct_water_warning": deduct_water,
        "severe_debt": severe_debt,
        "roe_deduct_pct": roe_deduct,
        "roe_weighted_pct": roe_weighted,
        "gross_margin_pct": gross_margin,
        "net_margin_pct": net_margin,
        "debt_to_asset_pct": debt_ratio,
        "quick_ratio": quick_ratio,
        "risk_flags": list(financial.get("risk_flags") or []),
    }


def _to_turnover_ratio(raw_val: Any) -> float | None:
    """将换手率统一转换为小数口径（如 0.3398 表示 33.98%）。"""
    if raw_val is None:
        return None
    val = float(raw_val)
    if val < 0.0:
        return None
    return val / 100.0 if val > 1.5 else val


@dataclass(frozen=True)
class SingleStockGuardResult:
    """单股硬风控与 Fact-Check 护栏统一评估结果（供 MCP 与 UMP 共享单一真相源）。"""

    passed_hard_guards: bool
    blockers: Tuple[str, ...]
    warnings: Tuple[str, ...]
    category: str

    def to_fact_check_dict(self) -> Dict[str, Any]:
        """转换为标准 fact_check 字典结构，保证 MCP 返回口径 100% 兼容。"""
        return {
            "passed_hard_guards": self.passed_hard_guards,
            "blockers": list(self.blockers),
            "warnings": list(self.warnings),
        }


def evaluate_single_stock_guards(
    *,
    latest_close: float,
    quant_score: float = 0.0,
    median_amount_20d: float = 0.0,
    bias_ma5_pct: float = 0.0,
    latest_turnover: Any = None,
    pct_chg_1d: float | None = None,
    close_strength: float | None = None,
    mine_clearance: Mapping[str, Any] | None = None,
    financial: Mapping[str, Any] | None = None,
    is_intraday: bool = False,
    max_stock_price: float = 155.0,
    min_median_amount_20d: float = 100_000_000.0,
    ump_config: UMPConfig | None = None,
    strategy_track: str | None = None,
) -> SingleStockGuardResult:
    """
    单股硬护栏与 Fact-Check 统一评估函数（严格复用 UMPConfig 阈值单一真相源）：
    - 统一校验 2 万主板股价硬上限、近 20 日中位成交额门槛、通达信扫雷红黄牌、
      高位爆量派发（经 _to_turnover_ratio 归一化换手率口径）、MA5 乖离率透支/预警及盘中口径提示；
    - 输出与 MCP analyze_stock_quant 完全一致的 category 与 fact_check 判定结果。
    """
    cfg = ump_config or UMPConfig()
    mine = mine_clearance or {}

    blockers: List[str] = []
    warnings: List[str] = []

    close_val = float(latest_close or 0.0)
    median_amt_val = float(median_amount_20d or 0.0)
    bias5_val = float(bias_ma5_pct or 0.0)
    turn_ratio = _to_turnover_ratio(latest_turnover)
    pct_val = float(pct_chg_1d) if pct_chg_1d is not None else None
    cs_val = float(close_strength) if close_strength is not None else None

    if close_val > float(max_stock_price):
        blockers.append(
            f"股价 {close_val:.2f} 元超过 2 万主板硬上限 {float(max_stock_price):.1f} 元（次日涨停不足买 1 手）"
        )
    if median_amt_val > 0.0 and median_amt_val < float(min_median_amount_20d):
        blockers.append(
            f"近 20 日成交额中位数 {median_amt_val / 1e8:.2f} 亿元低于硬门槛 {float(min_median_amount_20d) / 1e8:.2f} 亿元"
        )

    mine_score = mine.get("score")
    mine_high_risk = bool(mine.get("has_high_risk", False))
    mine_severe = list(mine.get("severe_hits") or [])
    if mine_high_risk or mine_severe or (
        mine_score is not None and float(mine_score) < float(cfg.mine_veto_score)
    ):
        blockers.append(
            f"通达信扫雷红牌一票否决（安全分={mine_score}，高危={mine.get('has_high_risk')}）"
        )
    elif mine_score is not None and float(mine_score) < float(cfg.mine_warn_score):
        warnings.append(
            f"通达信扫雷黄牌预警（安全分={mine_score} < {cfg.mine_warn_score:g}），建议收紧为分时低吸"
        )

    is_negative_day = pct_val is not None and pct_val < 0.0
    is_long_upper_shadow = (
        cs_val is not None and cs_val < float(cfg.long_upper_shadow_close_strength)
    )
    eff_track = _resolve_strategy_track(explicit_track=strategy_track, cfg=cfg)
    is_short_track = eff_track in ("burst_swing", "limit_up_relay")
    eff_high_turn = float(cfg.burst_high_turnover_threshold if is_short_track else cfg.high_turnover_threshold)
    eff_over_bias = float(cfg.burst_overextended_bias_ma5_pct if is_short_track else cfg.overextended_bias_ma5_pct)

    if (
        turn_ratio is not None
        and turn_ratio > eff_high_turn
        and (is_negative_day or is_long_upper_shadow)
    ):
        blockers.append(
            f"高位爆量派发陷阱（换手 {turn_ratio * 100:.1f}% > {eff_high_turn * 100:.0f}% 且收阴/长上影）"
        )
    elif (not is_short_track) and turn_ratio is not None and turn_ratio > float(cfg.v2_high_turnover_downgrade):
        warnings.append(
            f"V2 天量换手预警：当日换手 {turn_ratio * 100:.1f}% > {cfg.v2_high_turnover_downgrade * 100:.0f}%（Step 2 大样本证实 >14% 期望转负，Top 1 违规应空仓不顺延）"
        )

    if (not is_short_track) and pct_val is not None and pct_val >= 9.5:
        warnings.append(
            f"V2 高潮防追预警：当日涨幅 {pct_val:+.2f}% 处于涨停加速高潮（V2 主线漏斗已剔除，如做打板接力请切换至独立打板雷达并严守四大雷区）"
        )

    if bias5_val > eff_over_bias:
        warnings.append(
            f"短线情绪透支：MA5 乖离率 {bias5_val:.2f}% > {eff_over_bias:g}%，谨防获利盘集中兑现"
        )
    elif (not is_short_track) and bias5_val > float(cfg.bias_ma5_warn_pct):
        warnings.append(f"V2 乖离超限预警：MA5 乖离率 {bias5_val:.2f}% > {cfg.bias_ma5_warn_pct:g}%（超出 V2 甜点上限，严禁追高）")

    if is_intraday:
        warnings.append("当前为盘中实时分析口径：日线未收盘，量能与分型结构以收盘确认为准")

    fin_state = _extract_financial_risk_state(financial, cfg)
    if fin_state is not None:
        rep_lbl = fin_state["report_label"]
        if fin_state["is_loss"] or fin_state["is_negative_gross_margin"]:
            detail_flags = "；".join(fin_state["risk_flags"]) or "主业亏损/负毛利率"
            warnings.append(f"财报排雷预警（{rep_lbl}）：{detail_flags}，严禁盲目重仓追高")
        elif fin_state["deduct_water_warning"] or fin_state["severe_debt"]:
            detail_flags = "；".join(fin_state["risk_flags"]) or "扣非利润水分大或高负债低偿债"
            warnings.append(f"财报质量预警（{rep_lbl}）：{detail_flags}")

    passed_hard = len(blockers) == 0
    q_score = float(quant_score or 0.0)
    if not passed_hard:
        category = "⛔ 触发硬排雷/风控熔断"
    elif q_score >= 70.0:
        category = "🔥 主线强攻可买候选"
    elif q_score >= 55.0:
        category = "🟡 结构跟踪观察"
    else:
        category = "⛔ 弹性/动能不足回避"

    return SingleStockGuardResult(
        passed_hard_guards=passed_hard,
        blockers=tuple(blockers),
        warnings=tuple(warnings),
        category=category,
    )


# 打板接力专属观测键（严格避开普通主线候选顶层字段，防止误判为打板特征）
_LIMIT_UP_EXCLUSIVE_KEYS: Tuple[str, ...] = (
    "lu_min",
    "limit_up_time",
    "amp_pct",
    "turn_yi",
    "turnover_yi",
    "is_one_word",
    "vr_1",
    "open_times",
    "board_cnt",
    "continue_day_cnt",
    "seal_wan",
)


def _extract_limit_up_features(candidate: Mapping[str, Any]) -> Tuple[Dict[str, Any], float | None] | None:
    """
    提取并安全归一化打板接力观测特征：
    - 优先读取 candidate["limit_up_features"]，否则检测 candidate 顶层是否含打板专属键；
    - 缺失的可选观测字段一律填充安全中性哨兵值（lu_min=0、amp_pct=5.0、turn_yi=5.0、is_one_word=False），
      严防缺字段落入 limit_up.py 雷区默认值造成误杀；
    - 返回 (safe_feat, explicit_sh_ret_pct)；无有效打板特征时返回 None。
    """
    raw_feat: Mapping[str, Any] | None = None
    nested = candidate.get("limit_up_features")
    if isinstance(nested, Mapping) and len(nested) > 0:
        has_valid_nested = any(
            nested.get(k) is not None and (not isinstance(nested.get(k), str) or bool(nested.get(k).strip()))
            for k in (*_LIMIT_UP_EXCLUSIVE_KEYS, "sh_ret_pct")
        )
        if has_valid_nested:
            raw_feat = nested
    else:
        top_hits: Dict[str, Any] = {}
        for k in _LIMIT_UP_EXCLUSIVE_KEYS:
            val = candidate.get(k)
            if val is not None and (not isinstance(val, str) or bool(val.strip())):
                top_hits[k] = val
        if top_hits:
            if candidate.get("sh_ret_pct") is not None:
                top_hits["sh_ret_pct"] = candidate.get("sh_ret_pct")
            raw_feat = top_hits

    if raw_feat is None:
        return None

    # 安全中性哨兵默认值，确保仅对真实提供的观测维度执行雷区判定
    lu_min = 0
    if raw_feat.get("lu_min") is not None:
        lu_min = int(raw_feat["lu_min"])
    elif isinstance(raw_feat.get("limit_up_time"), str) and raw_feat["limit_up_time"].strip():
        lu_min = time_to_minutes(raw_feat["limit_up_time"].strip())

    amp_pct = 5.0
    if raw_feat.get("amp_pct") is not None:
        amp_pct = float(raw_feat["amp_pct"])

    turn_yi = 5.0
    if raw_feat.get("turn_yi") is not None:
        turn_yi = float(raw_feat["turn_yi"])
    elif raw_feat.get("turnover_yi") is not None:
        turn_yi = float(raw_feat["turnover_yi"])

    is_one_word = bool(raw_feat.get("is_one_word", False))
    safe_feat: Dict[str, Any] = {
        "lu_min": lu_min,
        "amp_pct": amp_pct,
        "turn_yi": turn_yi,
        "is_one_word": is_one_word,
    }
    if raw_feat.get("vr_1") is not None:
        safe_feat["vr_1"] = float(raw_feat["vr_1"])
    if raw_feat.get("open_times") is not None:
        safe_feat["open_times"] = int(raw_feat["open_times"])
    if raw_feat.get("board_cnt") is not None:
        safe_feat["board_cnt"] = int(raw_feat["board_cnt"])
    elif raw_feat.get("continue_day_cnt") is not None:
        safe_feat["board_cnt"] = int(raw_feat["continue_day_cnt"])

    explicit_sh_ret: float | None = None
    if raw_feat.get("sh_ret_pct") is not None:
        explicit_sh_ret = float(raw_feat["sh_ret_pct"])

    return safe_feat, explicit_sh_ret


def _resolve_sh_ret_pct(
    explicit_sh_ret: float | None,
    market_regime: Mapping[str, Any] | None,
) -> float:
    """按优先级提取上证指数当日涨跌幅：显式特征 sh_ret_pct → market_regime['indices'] 中 000001.SH → 默认 0.0。"""
    if explicit_sh_ret is not None:
        return float(explicit_sh_ret)
    if isinstance(market_regime, Mapping):
        indices = market_regime.get("indices")
        if isinstance(indices, list):
            for idx_item in indices:
                if not isinstance(idx_item, Mapping):
                    continue
                if str(idx_item.get("symbol") or "").strip().upper() == "000001.SH":
                    pct = idx_item.get("pct_chg_1d")
                    if pct is not None:
                        return float(pct)
                    break
    return 0.0


def load_safe_limit_up_features_map(
    data_store_dir: str | Path,
    as_of_date: str | None,
) -> Dict[str, Dict[str, Any]]:
    """
    零未来函数加载本地打板雷达特征映射（按标准化 symbol 索引）：
    仅当 data_store/limit_up_radar_latest.json 存在且 trade_date 严格等于 as_of_date 时返回，
    历史日期或日期不匹配时返回空字典，严禁读取并防止未来函数泄漏。
    """
    target_date = str(as_of_date or "").strip()[:10]
    if not target_date:
        return {}
    radar_path = Path(data_store_dir) / "limit_up_radar_latest.json"
    if not radar_path.exists():
        return {}
    try:
        payload = json.loads(radar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    radar_date = str(payload.get("trade_date") or "").strip()[:10]
    if radar_date != target_date:
        return {}

    sh_ret = payload.get("sh_ret_pct")
    out: Dict[str, Dict[str, Any]] = {}
    records = list(payload.get("gold_candidates") or []) + list(payload.get("vetoed_samples") or [])
    for item in records:
        if not isinstance(item, Mapping):
            continue
        raw_sym = str(item.get("symbol") or item.get("code") or "").strip()
        if not raw_sym:
            continue
        try:
            norm_sym = normalize_symbol(raw_sym)
        except ValueError:
            norm_sym = raw_sym.upper()

        feat: Dict[str, Any] = {}
        if item.get("lu_min") is not None:
            feat["lu_min"] = int(item["lu_min"])
        elif isinstance(item.get("limit_up_time"), str) and item["limit_up_time"].strip():
            lu_str = item["limit_up_time"].strip()
            feat["limit_up_time"] = lu_str
            feat["lu_min"] = time_to_minutes(lu_str)
        if item.get("amp_pct") is not None:
            feat["amp_pct"] = float(item["amp_pct"])
        if item.get("turn_yi") is not None:
            feat["turn_yi"] = float(item["turn_yi"])
        elif item.get("turnover_yi") is not None:
            feat["turn_yi"] = float(item["turnover_yi"])
        if item.get("is_one_word") is not None:
            feat["is_one_word"] = bool(item["is_one_word"])
        elif feat.get("amp_pct") is not None:
            feat["is_one_word"] = bool(float(feat["amp_pct"]) < 0.3)
        if item.get("vr_1") is not None:
            feat["vr_1"] = float(item["vr_1"])
        if item.get("open_times") is not None:
            feat["open_times"] = int(item["open_times"])
        if item.get("board_cnt") is not None:
            feat["board_cnt"] = int(item["board_cnt"])
        if sh_ret is not None:
            feat["sh_ret_pct"] = float(sh_ret)
        if feat:
            out[norm_sym] = feat
    return out


class UMPRiskUmpire:
    """
    独立短线风控裁判（Umpire）：
    与主 LLM 完全解耦，彻底废除旧稳健低乖离/低位限制，仅精准拦截三类短线接盘陷阱：
    1. 高位爆量派发（当日换手 > 25% 且收阴或长上影 → veto；当日/5日均换手 > 25% 且涨幅 < 3% 滞涨 → downgrade）；
    2. 近 3 日主力资金连续大幅净流出且量价背离（资金流降级缺失时静默跳过，不报错、不误伤）；
    3. 通达信扫雷命中高风险或近 1 个月大额限售解禁（≥ 5% → veto）。
    """

    def __init__(self, config: UMPConfig | None = None) -> None:
        self.config = config or UMPConfig()

    def evaluate(
        self,
        candidate: Dict[str, Any],
        dashboard: DecisionDashboardOutput,
        capital_flow_summary: Dict[str, Any] | None = None,
        market_regime: Dict[str, Any] | None = None,
        strategy_track: str | None = None,
    ) -> UMPVerdict:
        """执行短线三类接盘陷阱与大盘体制门控独立审计并输出 UMPVerdict（支持 V2 稳健轨与短线爆发轨分流）。"""
        cfg = self.config
        eff_track = _resolve_strategy_track(
            explicit_track=strategy_track,
            candidate=candidate,
            entry_mode=dashboard.t1_plan.entry_mode if strategy_track is None and candidate.get("strategy_track") is None and candidate.get("scoring_mode") is None else None,
            cfg=cfg,
        )
        # 仅当显式标注或配置为短线爆发/打板轨，才豁免 V2 专属窄约束；保持既有 v2_trend 单测契约完整
        is_short_track = eff_track in ("burst_swing", "limit_up_relay") and (
            strategy_track is not None
            or str(candidate.get("strategy_track") or candidate.get("scoring_mode") or "").strip().lower() in ("burst_swing", "limit_up_relay")
            or str(cfg.strategy_track).strip().lower() in ("burst_swing", "limit_up_relay")
        )
        eff_neutral_downgrade = (
            cfg.burst_neutral_downgrade_chase if is_short_track else cfg.neutral_regime_downgrade_chase
        )
        eff_climax_downgrade = (False if is_short_track else cfg.climax_day_downgrade_chase)
        eff_over_bias = float(cfg.burst_overextended_bias_ma5_pct if is_short_track else cfg.overextended_bias_ma5_pct)
        eff_high_turn = float(cfg.burst_high_turnover_threshold if is_short_track else cfg.high_turnover_threshold)

        factors = candidate.get("factors") or {}
        mine = candidate.get("mine_clearance") or {}

        hits: List[UMPRuleHit] = []

        # === 总闸门 ④：大盘体制门控（红灯弱市强压制转空仓，黄灯震荡收紧追高为分时低吸） ===
        if (
            cfg.enable_market_regime_gate
            and isinstance(market_regime, dict)
            and market_regime.get("status") == "ok"
            and int(market_regime.get("valid_indices") or 0) > 0
        ):
            r_level = str(market_regime.get("level") or "").strip().lower()
            above_cnt = int(market_regime.get("above_ma20_count") or 0)
            valid_cnt = int(market_regime.get("valid_indices") or 0)
            r_label = str(market_regime.get("label") or r_level)
            if r_level == "weak" and dashboard.rating in ("强烈看多", "谨慎看多"):
                hits.append(
                    UMPRuleHit(
                        rule_code="GATE_MARKET_REGIME_WEAK",
                        rule_name="大盘红灯弱市门控强制空仓",
                        action="veto" if cfg.weak_regime_veto else "downgrade",
                        reason=(
                            f"当前大盘处于「{r_label}」（五大宽基仅 {above_cnt}/{valid_cnt} 站上 MA20），"
                            "样本外验证弱市逆势追高胜率崩塌，触发大盘总闸门强制转为空仓观望"
                        ),
                        actual_value=f"level={r_level}, above_ma20={above_cnt}/{valid_cnt}",
                        threshold="红灯弱市（宽基站上MA20<2/5）禁止主动满仓追高",
                    )
                )
            elif (
                is_short_track
                and r_level == "neutral"
                and cfg.burst_require_green_for_attack
                and dashboard.rating in ("强烈看多", "谨慎看多")
                and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
            ):
                hits.append(
                    UMPRuleHit(
                        rule_code="GATE_BURST_NON_GREEN_DEFENSE",
                        rule_name="短线爆发非绿灯黄灯防御降级",
                        action="downgrade",
                        reason=(
                            f"当前大盘处于「{r_label}」（五大宽基 {above_cnt}/{valid_cnt} 站上 MA20，未满 4/5 绿灯门槛），"
                            "188 日盲测证实黄灯短线爆发 OOS 回撤显著放大（-33.49%），触发非绿灯防御收紧为观望等待"
                        ),
                        actual_value=f"level={r_level}, above_ma20={above_cnt}/{valid_cnt}, mode={dashboard.t1_plan.entry_mode}",
                        threshold="短线爆发仅绿灯（>=4/5 宽基站上 MA20）放行主动强攻",
                    )
                )
            elif (
                r_level == "neutral"
                and eff_neutral_downgrade
                and dashboard.rating == "强烈看多"
                and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
            ):
                hits.append(
                    UMPRuleHit(
                        rule_code="GATE_MARKET_REGIME_NEUTRAL",
                        rule_name="大盘黄灯震荡收紧追高为分时低吸",
                        action="downgrade",
                        reason=(
                            f"当前大盘处于「{r_label}」（五大宽基 {above_cnt}/{valid_cnt} 站上 MA20，未满 4/5 绿灯门槛），"
                            "自动将追高型计划降级并收紧为分时承接低吸"
                        ),
                        actual_value=f"level={r_level}, above_ma20={above_cnt}/{valid_cnt}, mode={dashboard.t1_plan.entry_mode}",
                        threshold="黄灯震荡（2~3/5 站上 MA20）禁止无脑追高打板/追突破",
                    )
                )

            # 大盘单日普涨高潮预警（样本外证实在普涨高潮次日盲追均亏 -3.07%，V2 模式下收紧；短线主攻轨按强弱分流放行）
            avg_idx_pct = market_regime.get("avg_pct_chg_1d")
            is_climax = bool(market_regime.get("is_climax_day")) or (
                avg_idx_pct is not None and float(avg_idx_pct) >= cfg.climax_avg_pct_chg_threshold
            )
            if (
                eff_climax_downgrade
                and r_level != "weak"
                and is_climax
                and dashboard.rating in ("强烈看多", "谨慎看多")
                and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
                and not any(h.rule_code == "GATE_MARKET_REGIME_NEUTRAL" for h in hits)
            ):
                hits.append(
                    UMPRuleHit(
                        rule_code="GATE_MARKET_CLIMAX_DAY",
                        rule_name="大盘普涨高潮次日防一致兑现收紧",
                        action="downgrade",
                        reason=(
                            f"当日宽基均涨 {avg_idx_pct if avg_idx_pct is not None else '>=1.5'}% 触发大盘高潮日预警，"
                            "次日极易出现获利盘一致兑现，自动将追高计划降级收紧为冷静平开/分时承接低吸"
                        ),
                        actual_value=f"avg_pct_chg_1d={avg_idx_pct}, mode={dashboard.t1_plan.entry_mode}",
                        threshold=f"宽基均涨 >= +{cfg.climax_avg_pct_chg_threshold:.1f}% 时严禁次日高开盲追",
                    )
                )

        # === 护栏 ⑤：T0 短期 MA5 乖离过热防线（Step 2 实证：>12% 严重透支，8%~12% 超出 V2 甜点上限，均禁高开追买） ===
        bias5_raw = candidate.get("bias_ma5_pct", factors.get("bias_ma5_pct"))
        bias5_val = float(bias5_raw) if bias5_raw is not None else None
        if (
            bias5_val is not None
            and dashboard.rating in ("强烈看多", "谨慎看多")
            and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
        ):
            if bias5_val > eff_over_bias:
                hits.append(
                    UMPRuleHit(
                        rule_code="TRAP_SHORT_TERM_OVEREXTENDED",
                        rule_name="短期MA5乖离过度透支防追高收紧",
                        action="downgrade",
                        reason=(
                            f"T0 收盘 MA5 乖离率达 {bias5_val:+.2f}%（>{eff_over_bias:.0f}% 严重透支线），"
                            "短期获利盘偏重，严禁次日高开盲追，自动收紧为平开冷静区或分时回踩低吸"
                        ),
                        actual_value=f"bias_ma5={bias5_val:+.2f}%, mode={dashboard.t1_plan.entry_mode}",
                        threshold=f"bias_ma5_pct > {eff_over_bias:.0f}% 时禁止高开追买",
                    )
                )
            elif (not is_short_track) and bias5_val > cfg.bias_ma5_warn_pct:
                hits.append(
                    UMPRuleHit(
                        rule_code="TRAP_V2_BIAS_OVER_8PCT",
                        rule_name="V2超8%乖离上限防追高收紧",
                        action="downgrade",
                        reason=(
                            f"T0 收盘 MA5 乖离率 {bias5_val:+.2f}% 超出 V2_TREND 实证上限 {cfg.bias_ma5_warn_pct:.0f}%，"
                            "自动将追高计划降级收紧为冷静区或分时回踩低吸（若为 Top 1 违规应空仓不顺延）"
                        ),
                        actual_value=f"bias_ma5={bias5_val:+.2f}%, mode={dashboard.t1_plan.entry_mode}",
                        threshold=f"V2 实证要求 bias_ma5_pct <= {cfg.bias_ma5_warn_pct:.0f}%",
                    )
                )

        # === 陷阱 ①：高位爆量换手派发（阴线/长上影）或高位天量滞涨 ===
        latest_turn = _to_turnover_ratio(
            candidate.get("latest_turnover", factors.get("latest_turnover"))
        )
        avg_turn_5d = _to_turnover_ratio(
            candidate.get("avg_turnover_5d", factors.get("avg_turnover_5d"))
        )
        pct_1d_raw = candidate.get("pct_chg_1d", factors.get("pct_chg_1d"))
        close_strength_raw = candidate.get("close_strength", factors.get("close_strength"))
        vol_ratio_today_raw = factors.get("vol_ratio_today", factors.get("volume_ratio_20d"))

        pct_1d = float(pct_1d_raw) if pct_1d_raw is not None else None
        close_strength = float(close_strength_raw) if close_strength_raw is not None else None
        vol_ratio_today = float(vol_ratio_today_raw) if vol_ratio_today_raw is not None else None

        if latest_turn is not None and latest_turn > eff_high_turn:
            is_negative_day = pct_1d is not None and pct_1d < 0.0
            is_long_upper_shadow = (
                close_strength is not None and close_strength < cfg.long_upper_shadow_close_strength
            )
            if is_negative_day or is_long_upper_shadow:
                hits.append(
                    UMPRuleHit(
                        rule_code="TRAP_HIGH_TURNOVER_DUMP",
                        rule_name="高位爆量换手派发（收阴/长上影）",
                        action="veto",
                        reason=(
                            f"当日换手率高达 {latest_turn * 100:.2f}%（>{eff_high_turn * 100:.0f}%）"
                            f"且出现{'收阴' if is_negative_day else '长上影回落'}（涨幅 {pct_1d if pct_1d is not None else 'N/A'}%，"
                            f"收盘强度 {close_strength if close_strength is not None else 'N/A'}），疑似高位天量出货"
                        ),
                        actual_value=(
                            f"latest_turn={latest_turn * 100:.2f}%, pct1d={pct_1d}, cs={close_strength}"
                        ),
                        threshold=(
                            f"turnover>{eff_high_turn * 100:.0f}% 且 (pct1d<0 或 cs<{cfg.long_upper_shadow_close_strength})"
                        ),
                    )
                )
            elif pct_1d is not None and pct_1d < cfg.stagnation_max_pct_chg:
                avg_t_str = f"{avg_turn_5d * 100:.2f}%" if avg_turn_5d is not None else "N/A"
                hits.append(
                    UMPRuleHit(
                        rule_code="TRAP_HIGH_TURNOVER_STAGNATION",
                        rule_name="高位爆量天量换手滞涨预警",
                        action="downgrade",
                        reason=(
                            f"当日换手率达 {latest_turn * 100:.2f}%（5日均换手 {avg_t_str}），"
                            f"但单日涨幅仅 {pct_1d:+.2f}%（<{cfg.stagnation_max_pct_chg:.1f}%），"
                            "高位巨量换手推不动价格，存在筹码松动接盘风险"
                        ),
                        actual_value=(
                            f"latest_turn={latest_turn * 100:.2f}%, avg_turn5={avg_t_str}, pct1d={pct_1d:+.2f}%"
                        ),
                        threshold=(
                            f"turnover>{eff_high_turn * 100:.0f}% 且 pct1d<{cfg.stagnation_max_pct_chg:.1f}%"
                        ),
                    )
                )
        elif (
            avg_turn_5d is not None
            and avg_turn_5d > eff_high_turn
            and pct_1d is not None
            and pct_1d < cfg.stagnation_max_pct_chg
        ):
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_HIGH_TURNOVER_STAGNATION",
                    rule_name="持续高换手高位滞涨预警",
                    action="downgrade",
                    reason=(
                        f"近 5 日日均换手高达 {avg_turn_5d * 100:.2f}% 但当日仅涨 {pct_1d:+.2f}%，"
                        "连续天量换手下动能衰竭，谨防高位派发"
                    ),
                    actual_value=f"avg_turn5={avg_turn_5d * 100:.2f}%, pct1d={pct_1d:+.2f}%",
                    threshold=f"avg_turn5>{eff_high_turn * 100:.0f}% 且 pct1d<{cfg.stagnation_max_pct_chg:.1f}%",
                )
            )

        # V2 实证反天量换手护栏（14%~25% 区间）：仅在 V2 趋势轨道下生效，短线爆发轨允许健康活跃换手
        if (
            (not is_short_track)
            and not any(h.rule_code in ("TRAP_HIGH_TURNOVER_DUMP", "TRAP_HIGH_TURNOVER_STAGNATION") for h in hits)
            and latest_turn is not None
            and latest_turn > cfg.v2_high_turnover_downgrade
            and dashboard.rating in ("强烈看多", "谨慎看多")
            and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
        ):
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_V2_EXCESSIVE_TURNOVER",
                    rule_name="V2超14%高换手禁区防追高收紧",
                    action="downgrade",
                    reason=(
                        f"当日换手率 {latest_turn * 100:.2f}% 超出 V2_TREND 实证健康上限 {cfg.v2_high_turnover_downgrade * 100:.0f}%，"
                        "自动将追高计划降级收紧为分时低吸（若为当日 Top 1 违规，按纪律应空仓不顺延）"
                    ),
                    actual_value=f"latest_turn={latest_turn * 100:.2f}%, mode={dashboard.t1_plan.entry_mode}",
                    threshold=f"V2 实证要求 latest_turnover <= {cfg.v2_high_turnover_downgrade * 100:.0f}%",
                )
            )

        # 补充兜底：未达 25% 换手但放量重挫大阴线派发
        if (
            not any(h.rule_code == "TRAP_HIGH_TURNOVER_DUMP" for h in hits)
            and vol_ratio_today is not None
            and pct_1d is not None
            and vol_ratio_today >= cfg.crash_vol_ratio_threshold
            and pct_1d <= cfg.crash_pct_chg_threshold
            and (close_strength is None or close_strength < cfg.long_upper_shadow_close_strength)
        ):
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_VOLUME_DUMP_CRASH",
                    rule_name="放量重挫杀跌派发",
                    action="veto",
                    reason=(
                        f"当日量比放大至 {vol_ratio_today:.2f} 且大跌 {pct_1d:.2f}%，筹码明显松动出货"
                    ),
                    actual_value=f"vr={vol_ratio_today:.2f}, pct1d={pct_1d:.2f}%",
                    threshold=f"vr>={cfg.crash_vol_ratio_threshold} 且 pct1d<={cfg.crash_pct_chg_threshold}%",
                )
            )

        # === 陷阱 ②：近 3 日主力资金连续大幅净流出且量价背离（无数据/降级态静默跳过） ===
        cap_sum = capital_flow_summary or candidate.get("capital_flow_summary") or {}
        daily_3d_raw = candidate.get("main_net_inflow_daily_3d")
        if not daily_3d_raw and isinstance(cap_sum, dict):
            daily_3d_raw = cap_sum.get("main_net_inflow_daily_3d")

        median_amt_yuan = float(
            factors.get("median_amount_20d")
            or float(candidate.get("median_amount_20d_yi") or 0.0) * 1e8
        )

        outflow_triggered = False
        if isinstance(daily_3d_raw, list) and len(daily_3d_raw) >= 3:
            last3 = [float(x) for x in daily_3d_raw[-3:]]
            if all(v < 0.0 for v in last3):
                sum_3d = sum(last3)
                outflow_ratio = (sum_3d / median_amt_yuan) if median_amt_yuan > 0.0 else 0.0
                is_heavy_outflow = (
                    (median_amt_yuan > 0.0 and outflow_ratio <= cfg.outflow_3d_ratio_downgrade)
                    or sum_3d <= cfg.outflow_3d_abs_threshold_yuan
                )
                is_pv_divergence = (
                    (pct_1d is not None and pct_1d <= 2.5)
                    or (close_strength is not None and close_strength < 0.60)
                    or (vol_ratio_today is not None and vol_ratio_today >= 1.5)
                )
                if is_heavy_outflow and is_pv_divergence:
                    outflow_triggered = True
                    severe_veto = (
                        (median_amt_yuan > 0.0 and outflow_ratio <= cfg.outflow_3d_ratio_veto)
                        or (pct_1d is not None and pct_1d < 0.0)
                    )
                    hits.append(
                        UMPRuleHit(
                            rule_code="TRAP_CONTINUOUS_MAIN_OUTFLOW",
                            rule_name="近3日主力连续大幅净流出且量价背离",
                            action="veto" if severe_veto else "downgrade",
                            reason=(
                                f"近 3 日主力资金连续净流出合计 {sum_3d / 1e4:.1f} 万元"
                                f"（占20日中位成交额 {outflow_ratio * 100:.1f}%），叠加量价背离，疑似主力借拉升出货"
                            ),
                            actual_value=(
                                f"sum3d={sum_3d / 1e4:.1f}万, ratio={outflow_ratio * 100:.1f}%, pct1d={pct_1d}"
                            ),
                            threshold=(
                                f"连续3日<0 且 (占比<={cfg.outflow_3d_ratio_downgrade * 100:.0f}% 或 流出<={cfg.outflow_3d_abs_threshold_yuan / 1e4:.0f}万)"
                            ),
                        )
                    )

        if not outflow_triggered and isinstance(cap_sum, dict):
            net_ratio = cap_sum.get("main_net_ratio")
            if net_ratio is not None and float(net_ratio) <= cfg.capital_outflow_ratio_threshold:
                nr = float(net_ratio)
                action_flow = "veto" if (nr <= -0.12 and pct_1d is not None and pct_1d < 0.0) else "downgrade"
                hits.append(
                    UMPRuleHit(
                        rule_code="TRAP_MAIN_CAPITAL_OUTFLOW",
                        rule_name="主力资金大幅净流出",
                        action=action_flow,
                        reason=f"主力净流出占成交额比例达 {nr * 100:.1f}%，资金面显著承压",
                        actual_value=f"main_net_ratio={nr * 100:.1f}%",
                        threshold=f"<={cfg.capital_outflow_ratio_threshold * 100:.1f}%",
                    )
                )

        # === 陷阱 ③：通达信扫雷命中高风险或近 1 个月大额限售解禁 ===
        mine_status = str(mine.get("status") or "")
        mine_score = mine.get("score")
        mine_high_risk = bool(mine.get("has_high_risk", False))
        mine_severe = list(mine.get("severe_hits") or [])

        if mine_high_risk or mine_severe or (
            mine_status == "ok" and mine_score is not None and float(mine_score) < cfg.mine_veto_score
        ):
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_MINE_CLEARANCE_VETO",
                    rule_name="通达信扫雷高风险一票否决",
                    action="veto",
                    reason=(
                        f"通达信扫雷命中高风险（安全分={mine_score}，严重项={mine_severe or '高风险阈值'}），禁止单票满仓博弈"
                    ),
                    actual_value=f"score={mine_score}, severe={len(mine_severe)}",
                    threshold=f"score<{cfg.mine_veto_score} 或 has_high_risk=True",
                )
            )
        elif mine_status == "ok" and mine_score is not None and float(mine_score) < cfg.mine_warn_score:
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_MINE_CLEARANCE_WARN",
                    rule_name="通达信扫雷安全分偏低",
                    action="downgrade",
                    reason=f"通达信扫雷安全分偏低（{float(mine_score):.1f} < {cfg.mine_warn_score:.0f}），下调进攻评级",
                    actual_value=f"score={float(mine_score):.1f}",
                    threshold=f"score<{cfg.mine_warn_score}",
                )
            )

        lifting_ratio = candidate.get("lifting_ratio_pct")
        if lifting_ratio is None:
            lifting_ratio = mine.get("lifting_ratio_pct")
        if lifting_ratio is None and isinstance(candidate.get("lifting_info"), dict):
            lifting_ratio = candidate["lifting_info"].get("ratio_pct")

        if lifting_ratio is not None and float(lifting_ratio) >= cfg.max_lifting_ratio_pct:
            lr = float(lifting_ratio)
            hits.append(
                UMPRuleHit(
                    rule_code="TRAP_LIFTING_VETO",
                    rule_name="近1个月大额限售解禁一票否决",
                    action="veto",
                    reason=f"近 1 个月存在占总股本 {lr:.2f}%（>={cfg.max_lifting_ratio_pct:.1f}%）的大额限售解禁，严防砸盘减持",
                    actual_value=f"lifting_ratio={lr:.2f}%",
                    threshold=f">={cfg.max_lifting_ratio_pct:.1f}%",
                )
            )

        # === 闸门 ⑥：打板四大死亡雷区精准否决（仅 limit_up_relay 且含有效打板观测特征时生效） ===
        if dashboard.t1_plan.entry_mode == "limit_up_relay":
            extracted_lu = _extract_limit_up_features(candidate)
            if extracted_lu is not None:
                safe_lu_feat, explicit_sh_ret = extracted_lu
                sh_ret_pct = _resolve_sh_ret_pct(explicit_sh_ret, market_regime)
                _, lu_traps, _ = classify_limit_up_candidate(safe_lu_feat, sh_ret_pct)
                if lu_traps:
                    hits.append(
                        UMPRuleHit(
                            rule_code="GATE_LIMIT_UP_TRAP_VETO",
                            rule_name="打板四大死亡雷区一票否决",
                            action="veto",
                            reason=f"打板接力计划触发反量化雷区：{'；'.join(lu_traps)}",
                            actual_value=(
                                f"lu_min={safe_lu_feat['lu_min']}, amp_pct={safe_lu_feat['amp_pct']:.2f}%, "
                                f"turn_yi={safe_lu_feat['turn_yi']:.2f}亿, sh_ret_pct={sh_ret_pct:+.2f}%"
                            ),
                            threshold="limit_up_relay 模式严禁触碰打板四大雷区与微盘低流动性陷阱",
                        )
                    )

        # === 护栏 ⑦：最新已披露财报亏损/负毛利与财务质量预警降级（仅当明确传入财报时生效） ===
        if cfg.enable_financial_risk_gate and dashboard.rating in ("强烈看多", "谨慎看多"):
            fin_raw = candidate.get("financial") if isinstance(candidate.get("financial"), Mapping) else candidate.get("financials")
            fin_state = _extract_financial_risk_state(fin_raw if isinstance(fin_raw, Mapping) else None, cfg)
            if fin_state is not None:
                rep_lbl = fin_state["report_label"]
                if fin_state["is_loss"] or fin_state["is_negative_gross_margin"]:
                    loss_detail = "；".join(fin_state["risk_flags"]) or (
                        f"扣非ROE={fin_state['roe_deduct_pct']}%, 净利率={fin_state['net_margin_pct']}%, 毛利率={fin_state['gross_margin_pct']}%"
                    )
                    hits.append(
                        UMPRuleHit(
                            rule_code="TRAP_FINANCIAL_LOSS_RISK",
                            rule_name="最新财报主业亏损/负毛利风险降级",
                            action="downgrade",
                            reason=(
                                f"{rep_lbl} 财报命中亏损或负毛利风险（{loss_detail}），"
                                "小资金单票满仓严防基本面地雷，自动下调评级并收紧计划"
                            ),
                            actual_value=(
                                f"report={rep_lbl}, roe_deduct={fin_state['roe_deduct_pct']}, "
                                f"gross_margin={fin_state['gross_margin_pct']}, net_margin={fin_state['net_margin_pct']}"
                            ),
                            threshold="最新已披露财报出现扣非ROE<0、净利率<0或毛利率<0时禁止无条件看多",
                        )
                    )
                elif (
                    (fin_state["deduct_water_warning"] or fin_state["severe_debt"])
                    and dashboard.t1_plan.entry_mode in ("limit_up_relay", "breakout_follow")
                ):
                    qual_detail = "；".join(fin_state["risk_flags"]) or "扣非水分偏大或高负债低速动"
                    hits.append(
                        UMPRuleHit(
                            rule_code="TRAP_FINANCIAL_QUALITY_WARN",
                            rule_name="财报质量预警收紧追高为分时低吸",
                            action="downgrade",
                            reason=(
                                f"{rep_lbl} 财报存在质量瑕疵（{qual_detail}），"
                                "自动将追高计划降级收紧为分时承接低吸"
                            ),
                            actual_value=(
                                f"report={rep_lbl}, debt={fin_state['debt_to_asset_pct']}%, "
                                f"quick={fin_state['quick_ratio']}, mode={dashboard.t1_plan.entry_mode}"
                            ),
                            threshold="存在明显扣非水分或高负债低偿债风险时禁止开盘追高",
                        )
                    )

        original_rating: RatingLiteral = dashboard.rating
        has_veto = any(h.action == "veto" for h in hits)
        downgrade_hits = [h for h in hits if h.action == "downgrade"]

        if has_veto:
            status: UMPStatusLiteral = "veto"
            final_rating: RatingLiteral = "回避"
            summary = f"UMP 一票否决（命中 {len(hits)} 条陷阱规则）：评级由「{original_rating}」强降为「回避」"
        elif downgrade_hits:
            status = "downgrade"
            steps = 2 if len(downgrade_hits) >= 2 else 1
            final_rating = downgrade_rating(original_rating, steps=steps)
            summary = (
                f"UMP 短线陷阱降级（命中 {len(downgrade_hits)} 条规则）："
                f"评级由「{original_rating}」调整为「{final_rating}」"
            )
        else:
            status = "pass"
            final_rating = original_rating
            summary = f"UMP 短线陷阱审查通过：维持主 LLM 评级「{original_rating}」"

        return UMPVerdict(
            status=status,
            original_rating=original_rating,
            final_rating=final_rating,
            hits=hits,
            summary=summary,
        )


_FORBIDDEN_AVERAGING_DOWN_KEYWORDS: Tuple[str, ...] = (
    "亏损补仓",
    "浮亏补仓",
    "下跌补仓",
    "跌破加仓",
    "逢低补仓",
    "摊低成本",
    "补仓摊平",
    "越跌越买",
)


def build_deterministic_staged_entry(
    ref_close: float,
    safe_hard_stop: float,
    risk_cfg: SmallCapRiskConfig,
    existing_staged: StagedEntryPlan | None = None,
    *,
    is_watch_only: bool = False,
    base_trigger_condition: str = "",
    force_single_shot: bool = False,
) -> Tuple[StagedEntryPlan, str | None]:
    """
    基于确定性仓位引擎校直或自动补齐两段式右侧建仓计划，并拦截任何“亏损补仓/摊低成本”违规措辞。

    返回：(校直后的 StagedEntryPlan, 可选的违规纠偏风险提示文案)。
    """
    if is_watch_only or ref_close <= 0.0:
        return (
            StagedEntryPlan(
                mode="single_shot",
                initial_ratio=0.0,
                initial_shares=0,
                addon_shares=0,
                total_target_shares=0,
                fallback_single_shot=False,
                initial_entry_condition="空仓观望，禁止建仓。",
                addon_trigger_condition="空仓观望，无加仓计划。",
                addon_window="无",
                addon_invalid_condition="空仓观望阶段严禁试错或补仓。",
                post_addon_stop_rule=f"观察参考止损位 {safe_hard_stop:.2f} 元。",
            ),
            None,
        )

    eff_risk_cfg = (
        risk_cfg.model_copy(update={"entry_sizing_mode": "single_shot"})
        if force_single_shot
        else risk_cfg
    )
    sp = calculate_staged_position_plan(
        ref_close,
        eff_risk_cfg,
        stop_loss_price=safe_hard_stop,
    )
    min_profit_pct = round(float(risk_cfg.addon_min_profit_pct) * 100.0, 1)
    window_txt = (
        "仅限 T+0 尾盘(14:30-14:50)"
        if int(risk_cfg.addon_max_window_days) == 0
        else f"T+0 尾盘(14:30-14:50)或 T+{int(risk_cfg.addon_max_window_days)} 确认"
    )

    violation_alert: str | None = None
    raw_addon_cond = (existing_staged.addon_trigger_condition.strip() if existing_staged else "")
    if raw_addon_cond and any(kw in raw_addon_cond for kw in _FORBIDDEN_AVERAGING_DOWN_KEYWORDS):
        violation_alert = "UMP两段式护栏纠偏：检测到疑似亏损补仓/摊低成本表述，已强制更正为「仅底仓浮盈右侧确认加仓，严禁亏损补仓」"
        raw_addon_cond = ""

    if sp.mode == "two_stage_right_side" and sp.can_split:
        init_cond = (
            (existing_staged.initial_entry_condition.strip() if existing_staged else "")
            or base_trigger_condition
            or f"满足冷静区/分时承接条件时先建 {sp.initial_shares} 股底仓（约 {sp.initial_amount:.0f} 元）试错"
        )[:255]
        addon_cond = (
            raw_addon_cond
            or f"仅在底仓浮盈 >= +{min_profit_pct:.1f}%（约 >= {sp.addon_ref_price:.2f} 元）且右侧放量突破/站稳分时均价线时，加仓 {sp.addon_shares} 股至满仓 {sp.total_target_shares} 股"
        )[:255]
        invalid_cond = (
            (existing_staged.addon_invalid_condition.strip() if existing_staged else "")
            or f"底仓浮亏、跌破均价线或超过 {window_txt} 仍未走强，严禁补仓，按底仓硬止损 {sp.trial_stop_loss_price:.2f} 元执行"
        )[:255]
        post_stop_rule = (
            (existing_staged.post_addon_stop_rule.strip() if existing_staged else "")
            or f"加仓成交后综合止损立刻上移至 {sp.post_addon_stop_price:.2f} 元（max(底仓成本, 综合均价×{1.0 + risk_cfg.post_addon_stop_pct:.2f})），严防盈利单变大亏"
        )[:255]
    else:
        init_cond = (
            (existing_staged.initial_entry_condition.strip() if existing_staged else "")
            or base_trigger_condition
            or f"{sp.note}"
        )[:255]
        addon_cond = (
            f"⚠️ 资金仅够 {sp.total_target_shares} 股（{sp.total_target_lots} 手），物理无法拆为两笔，无第二笔加仓"
            if sp.fallback_single_shot
            else "单笔满仓模式，无第二笔加仓"
        )[:255]
        invalid_cond = "单笔降级标的容错率较低，若开盘/分时不符预期直接放弃，绝不勉强满仓"[:255]
        post_stop_rule = f"严守机械硬止损 {sp.trial_stop_loss_price:.2f} 元（-5%），绝不硬扛。"[:255]

    return (
        StagedEntryPlan(
            mode=sp.mode,
            initial_ratio=sp.initial_ratio_actual,
            initial_shares=sp.initial_shares,
            addon_shares=sp.addon_shares,
            total_target_shares=sp.total_target_shares,
            fallback_single_shot=sp.fallback_single_shot,
            initial_entry_condition=init_cond,
            addon_trigger_condition=addon_cond,
            addon_window=(existing_staged.addon_window.strip() if existing_staged and existing_staged.addon_window.strip() else window_txt)[:115],
            addon_invalid_condition=invalid_cond,
            post_addon_stop_rule=post_stop_rule,
        ),
        violation_alert,
    )


def reconcile_t1_plan_with_ump(
    dashboard: DecisionDashboardOutput,
    verdict: UMPVerdict,
    ref_close: float,
    risk_cfg: SmallCapRiskConfig | None = None,
    *,
    strategy_track: str | None = None,
) -> DecisionDashboardOutput:
    """
    依据 UMP 独立裁决结果对 T1ExecutionPlan 执行机械风控联动，确保执行计划与最终评级严格一致：
    1. 任何情况下强制校直 hard_stop_price <= floor(ref_close * (1 + hard_stop_loss_pct))；
    2. 当 UMP 裁决导致最终评级为「回避」或「观望」时，强制切换为 watch_only 空仓观望并清零建仓股数；
    3. 当 UMP 触发 downgrade 且最终评级降为「谨慎看多」时，将激进打板/突破收紧为分时承接低吸并附注预警；
    4. 短线打板/爆发突破轨若开启 short_term_single_shot_on_breakout，直接输出条件触发单笔满仓击球，否则保持两段式右侧建仓。
    """
    rcfg = risk_cfg or SmallCapRiskConfig()
    plan = dashboard.t1_plan
    eff_track = str(strategy_track or "").strip().lower()
    use_single_shot = bool(
        rcfg.short_term_single_shot_on_breakout
        and (
            plan.entry_mode == "limit_up_relay"
            or (eff_track in ("burst_swing", "limit_up_relay") and plan.entry_mode == "breakout_follow")
        )
    )
    max_hard_stop = (
        max(0.01, math.floor(float(ref_close) * (1.0 + rcfg.hard_stop_loss_pct) * 100.0) / 100.0)
        if ref_close > 0.0
        else plan.hard_stop_price
    )
    safe_hard_stop = round(min(plan.hard_stop_price, max_hard_stop), 2)

    hit_reasons = "；".join(h.rule_name for h in verdict.hits)
    staged_alert: str | None = None

    bearish = verdict.final_rating in ("回避", "观望")
    burst_non_green_blocked = (
        eff_track in ("burst_swing", "limit_up_relay")
        and any(h.rule_code == "GATE_BURST_NON_GREEN_DEFENSE" for h in verdict.hits)
    )
    if (bearish or burst_non_green_blocked) and verdict.status in ("veto", "downgrade"):
        if verdict.status == "veto":
            prefix = "[UMP一票否决转空仓]"
        elif burst_non_green_blocked:
            prefix = "[非绿灯防御转观望]"
        else:
            prefix = "[UMP降级转观望]"
        staged_zero, _ = build_deterministic_staged_entry(ref_close, safe_hard_stop, rcfg, is_watch_only=True)
        updated_plan = T1ExecutionPlan(
            entry_mode="watch_only",
            position_ratio=0.0,
            planned_shares=0,
            capital_utilization_pct=0.0,
            trigger_condition=(
                f"{prefix} 命中「{hit_reasons or '风控降级'}」，T+1 强制空仓观望，严禁强行接盘。"
            )[:255],
            invalid_condition=(
                f"仅在次日彻底化解「{hit_reasons or '风险预警'}」并重新通过盘后模型复审前保持空仓。"
            )[:255],
            hard_stop_price=safe_hard_stop,
            trailing_stop_rule=plan.trailing_stop_rule,
            time_stop_days=plan.time_stop_days,
            staged_entry=staged_zero,
        )
    elif bearish and verdict.status == "pass":
        if plan.entry_mode == "watch_only":
            # UMP 审查通过且原执行计划本身为空仓观望：完整保留原始条件与文案，仅校直止损价与清零已有非空分批手数
            need_zero_staged = plan.staged_entry is not None and (
                plan.staged_entry.initial_shares > 0 or plan.staged_entry.addon_shares > 0
            )
            if abs(safe_hard_stop - plan.hard_stop_price) < 1e-6 and not need_zero_staged:
                return dashboard
            staged_upd = (
                build_deterministic_staged_entry(ref_close, safe_hard_stop, rcfg, is_watch_only=True)[0]
                if need_zero_staged
                else plan.staged_entry
            )
            updated_plan = plan.model_copy(update={"hard_stop_price": safe_hard_stop, "staged_entry": staged_upd})
        else:
            # LLM 输出「观望/回避」评级但 t1_plan 给出了进攻模式：中性校直为空仓，严禁冒充 UMP 降级
            staged_zero, _ = build_deterministic_staged_entry(ref_close, safe_hard_stop, rcfg, is_watch_only=True)
            updated_plan = T1ExecutionPlan(
                entry_mode="watch_only",
                position_ratio=0.0,
                planned_shares=0,
                capital_utilization_pct=0.0,
                trigger_condition=(
                    f"[评级计划校直] 最终评级为「{verdict.final_rating}」，同步收口为空仓观望；原条件：{plan.trigger_condition}"
                )[:255],
                invalid_condition=plan.invalid_condition,
                hard_stop_price=safe_hard_stop,
                trailing_stop_rule=plan.trailing_stop_rule,
                time_stop_days=plan.time_stop_days,
                staged_entry=staged_zero,
            )
    elif verdict.status == "downgrade" and plan.entry_mode != "watch_only":
        tightened_mode = (
            "intraday_pullback"
            if plan.entry_mode in ("limit_up_relay", "breakout_follow")
            else plan.entry_mode
        )
        trig_txt = (
            f"[UMP降级收紧为分时低吸] 命中「{hit_reasons}」，禁止开盘无脑追高，仅在分时回踩均价线承接缩量企稳后择机介入。"
        )[:255]
        staged_ok, staged_alert = build_deterministic_staged_entry(
            ref_close,
            safe_hard_stop,
            rcfg,
            existing_staged=plan.staged_entry,
            is_watch_only=False,
            base_trigger_condition=trig_txt,
        )
        updated_plan = T1ExecutionPlan(
            entry_mode=tightened_mode,
            position_ratio=plan.position_ratio,
            planned_shares=plan.planned_shares,
            capital_utilization_pct=plan.capital_utilization_pct,
            trigger_condition=trig_txt,
            invalid_condition=(
                f"[UMP警戒] 若次日继续爆量滞涨或跌破分时均线且触发「{hit_reasons}」延续，果断放弃。"
            )[:255],
            hard_stop_price=safe_hard_stop,
            trailing_stop_rule=plan.trailing_stop_rule,
            time_stop_days=plan.time_stop_days,
            staged_entry=staged_ok,
        )
    else:
        staged_ok, staged_alert = build_deterministic_staged_entry(
            ref_close,
            safe_hard_stop,
            rcfg,
            existing_staged=plan.staged_entry,
            is_watch_only=(plan.entry_mode == "watch_only"),
            base_trigger_condition=plan.trigger_condition,
            force_single_shot=use_single_shot,
        )
        if abs(safe_hard_stop - plan.hard_stop_price) < 1e-6 and plan.staged_entry == staged_ok and not staged_alert:
            return dashboard
        updated_plan = plan.model_copy(
            update={
                "hard_stop_price": safe_hard_stop,
                "staged_entry": staged_ok,
            }
        )

    new_alerts = list(dashboard.risk_alerts)
    if staged_alert and staged_alert not in new_alerts:
        new_alerts = ([staged_alert] + new_alerts)[:6]
    if verdict.hits:
        alert_line = f"UMP风控拦截({verdict.status})：{hit_reasons}"
        if alert_line not in new_alerts:
            new_alerts = ([alert_line] + new_alerts)[:6]

    new_key_levels = dashboard.key_levels.model_copy(update={"stop_loss_price": safe_hard_stop})
    return dashboard.model_copy(
        update={
            "t1_plan": updated_plan,
            "risk_alerts": new_alerts,
            "key_levels": new_key_levels,
        }
    )
