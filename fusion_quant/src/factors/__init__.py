"""Phase 2 激进主线高弹性因子与初筛引擎模块（动量爆发、归一化 CYQ、激进硬筛与四维聚合）。"""

from .cyq import CYQResult, calc_cyq_distribution, score_cyq_breakout
from .filters import (
    BaseFilterConfig,
    UniverseFilterResult,
    apply_mine_clearance_filter,
    build_lifting_risk_map,
    run_base_universe_filter,
)
from .intraday_surge import (
    compute_local_stock_baselines,
    estimate_intraday_volume_fraction,
    evaluate_intraday_surge_snapshots,
)
from .limit_up import (
    classify_limit_up_candidate,
    evaluate_limit_up_pool,
    time_to_minutes,
)
from .momentum import (
    compute_cross_section_momentum,
    evaluate_v2_contraction_signals,
    score_flow_resonance,
    score_trend_v2_control,
)
from .stock_context import (
    SingleStockFactorEval,
    SingleStockMarketContext,
    evaluate_single_stock_factors_with_context,
    load_cached_stock_names,
    resolve_single_stock_context,
    resolve_stock_chinese_name,
)
from .strategies import (
    WEIGHT_CYQ_BREAKOUT,
    WEIGHT_CZSC_RIGHT,
    WEIGHT_FLOW_RESONANCE,
    WEIGHT_MOMENTUM_GENE,
    StrategyEvalResult,
    compute_final_aggressive_score,
    evaluate_stock_factors,
    screen_universe_factors,
)

__all__ = [
    "BaseFilterConfig",
    "CYQResult",
    "SingleStockFactorEval",
    "SingleStockMarketContext",
    "StrategyEvalResult",
    "UniverseFilterResult",
    "WEIGHT_CYQ_BREAKOUT",
    "WEIGHT_CZSC_RIGHT",
    "WEIGHT_FLOW_RESONANCE",
    "WEIGHT_MOMENTUM_GENE",
    "apply_mine_clearance_filter",
    "build_lifting_risk_map",
    "calc_cyq_distribution",
    "classify_limit_up_candidate",
    "compute_cross_section_momentum",
    "compute_final_aggressive_score",
    "compute_local_stock_baselines",
    "estimate_intraday_volume_fraction",
    "evaluate_intraday_surge_snapshots",
    "evaluate_limit_up_pool",
    "evaluate_single_stock_factors_with_context",
    "evaluate_stock_factors",
    "evaluate_v2_contraction_signals",
    "load_cached_stock_names",
    "resolve_single_stock_context",
    "resolve_stock_chinese_name",
    "run_base_universe_filter",
    "score_cyq_breakout",
    "score_flow_resonance",
    "score_trend_v2_control",
    "screen_universe_factors",
    "time_to_minutes",
]
