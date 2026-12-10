"""Phase 2 缠论结构引擎与 3 级量化漏斗模块（基于 czsc==1.0.2）。"""

from .adapter import (
    MultiPeriodCzscResult,
    PeriodCzscReport,
    analyze_multi_period,
    analyze_single_period,
    build_chan_trade_advice,
    compute_key_price_levels,
    df_to_raw_bars,
    resample_daily_to_weekly,
)
from .chart import (
    CHART_TEMPLATE_VERSION,
    compute_ai_decision_fingerprint,
    export_czsc_chart_html,
    is_chart_html_current,
    read_chart_ai_fingerprint,
)
from .funnel import FunnelConfig, run_screening_funnel

__all__ = [
    "CHART_TEMPLATE_VERSION",
    "FunnelConfig",
    "MultiPeriodCzscResult",
    "PeriodCzscReport",
    "analyze_multi_period",
    "analyze_single_period",
    "build_chan_trade_advice",
    "compute_ai_decision_fingerprint",
    "compute_key_price_levels",
    "df_to_raw_bars",
    "export_czsc_chart_html",
    "is_chart_html_current",
    "read_chart_ai_fingerprint",
    "resample_daily_to_weekly",
    "run_screening_funnel",
]
