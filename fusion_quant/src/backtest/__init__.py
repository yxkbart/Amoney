"""Phase 3 沪深 300 基准同步、2 万元单票仓位摩擦计算、SQLite 推荐入库与短线扣费硬止损回测模块。"""

from typing import Any

from .benchmark import DEFAULT_BENCHMARK_SYMBOL, BenchmarkStore
from .portfolio_curve import simulate_single_slot_portfolio
from .position_sizer import (
    LOW_UTILIZATION_THRESHOLD,
    PositionPlan,
    apply_execution_slippage,
    calc_buy_fee,
    calc_sell_fee,
    calculate_net_trade_return,
    calculate_single_stock_position,
)
from .repository import RecommendationRepository

_LAZY_EVAL_EXPORTS = {
    "DEFAULT_HORIZONS",
    "VALID_ENTRY_MODES",
    "evaluate_recommendations",
    "is_one_word_limit_down",
    "is_one_word_limit_up",
    "run_historical_replay",
    "simulate_trend_ride_exit",
}
_LAZY_LIMIT_UP_EXPORTS = {
    "DEFAULT_LIMIT_UP_HORIZONS",
    "VETOED_CONTROL_NOTE",
    "evaluate_limit_up_signals",
    "parse_limit_up_model_groups",
}


def __getattr__(name: str) -> Any:
    """按需懒加载 CLI 回测引擎与打板回测引擎，避免 python -m 触发 runpy 警告。"""
    if name in _LAZY_EVAL_EXPORTS:
        from . import evaluator

        return getattr(evaluator, name)
    if name in _LAZY_LIMIT_UP_EXPORTS:
        from . import limit_up_evaluator

        return getattr(limit_up_evaluator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BenchmarkStore",
    "DEFAULT_BENCHMARK_SYMBOL",
    "DEFAULT_HORIZONS",
    "DEFAULT_LIMIT_UP_HORIZONS",
    "LOW_UTILIZATION_THRESHOLD",
    "PositionPlan",
    "RecommendationRepository",
    "VALID_ENTRY_MODES",
    "VETOED_CONTROL_NOTE",
    "apply_execution_slippage",
    "calc_buy_fee",
    "calc_sell_fee",
    "calculate_net_trade_return",
    "calculate_single_stock_position",
    "evaluate_limit_up_signals",
    "evaluate_recommendations",
    "is_one_word_limit_down",
    "is_one_word_limit_up",
    "parse_limit_up_model_groups",
    "run_historical_replay",
    "simulate_single_slot_portfolio",
    "simulate_trend_ride_exit",
]
