"""Phase 3 AI 决策仪表盘、T+1 机械执行计划、防未来函数新闻聚合与 UMP 短线陷阱拦截模块。"""

from typing import Any

from .llm_client import (
    BaseLLMClient,
    MockLLMClient,
    OpenAICompatibleClient,
    extract_json_object,
    parse_and_validate_dashboard,
)
from .news import (
    NewsAggregator,
    filter_news_for_as_of_date,
    parse_verified_published_date,
)
from .prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT_TEMPLATE,
    USER_PROMPT_TEMPLATE,
    build_decision_messages,
    compute_prompt_template_hash,
)
from .schemas import (
    ActionChecklistItem,
    AIDecisionRecord,
    DecisionDashboardOutput,
    KeyLevels,
    NewsBundle,
    NewsItem,
    T1ExecutionPlan,
    UMPRuleHit,
    UMPVerdict,
    downgrade_rating,
)
from .ump import UMPConfig, UMPRiskUmpire, reconcile_t1_plan_with_ump

_LAZY_PIPELINE_EXPORTS = {"AIPipelineConfig", "build_llm_client", "run_ai_decision_pipeline"}
_LAZY_BRIDGE_EXPORTS = {"export_pending_ai_pack", "import_antigravity_decisions"}


def __getattr__(name: str) -> Any:
    """按需懒加载 CLI 编排与桥接模块，避免 python -m 运行子模块触发 runpy 警告。"""
    if name in _LAZY_PIPELINE_EXPORTS:
        from . import pipeline

        return getattr(pipeline, name)
    if name in _LAZY_BRIDGE_EXPORTS:
        from . import bridge

        return getattr(bridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AIDecisionRecord",
    "AIPipelineConfig",
    "ActionChecklistItem",
    "BaseLLMClient",
    "DecisionDashboardOutput",
    "KeyLevels",
    "MockLLMClient",
    "NewsAggregator",
    "NewsBundle",
    "NewsItem",
    "OpenAICompatibleClient",
    "PROMPT_VERSION",
    "SYSTEM_PROMPT_TEMPLATE",
    "T1ExecutionPlan",
    "UMPConfig",
    "UMPRiskUmpire",
    "UMPRuleHit",
    "UMPVerdict",
    "USER_PROMPT_TEMPLATE",
    "build_decision_messages",
    "build_llm_client",
    "compute_prompt_template_hash",
    "downgrade_rating",
    "export_pending_ai_pack",
    "extract_json_object",
    "filter_news_for_as_of_date",
    "import_antigravity_decisions",
    "parse_and_validate_dashboard",
    "parse_verified_published_date",
    "reconcile_t1_plan_with_ump",
    "run_ai_decision_pipeline",
]
