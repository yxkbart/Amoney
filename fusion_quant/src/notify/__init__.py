"""Phase 4 多渠道 Webhook 推送模块（飞书/企业微信/Telegram + --dry-run 本地预览）。"""

from typing import Any

from .channels import (
    BaseNotifyChannel,
    ChannelResult,
    FeishuChannel,
    TelegramChannel,
    WeComChannel,
    compute_feishu_sign,
)
from .formatter import FormattedReport, build_daily_digest, truncate_chars, truncate_utf8_bytes


def __getattr__(name: str) -> Any:
    """按需懒加载 CLI 调度器，避免 python -m src.notify.dispatcher 触发 runpy 警告。"""
    if name == "NotifyDispatcher":
        from . import dispatcher

        return dispatcher.NotifyDispatcher
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseNotifyChannel",
    "ChannelResult",
    "FeishuChannel",
    "FormattedReport",
    "NotifyDispatcher",
    "TelegramChannel",
    "WeComChannel",
    "build_daily_digest",
    "compute_feishu_sign",
    "truncate_chars",
    "truncate_utf8_bytes",
]
