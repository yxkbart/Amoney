"""多渠道 Webhook 推送实现（飞书含可选 HMAC-SHA256 加签 / 企业微信 / Telegram）。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple

import httpx

from .formatter import FormattedReport, truncate_chars, truncate_utf8_bytes

logger = logging.getLogger(__name__)

# 可注入的 HTTP POST 回调签名：(url, json_payload, timeout_sec) -> (status_code, response_json_or_text)
HttpPostFn = Callable[[str, Dict[str, Any], float], Tuple[int, Any]]


def _default_http_post(url: str, payload: Dict[str, Any], timeout_sec: float) -> Tuple[int, Any]:
    """默认基于 httpx 的同步带超时 JSON POST 请求。"""
    resp = httpx.post(url, json=payload, timeout=max(1.0, float(timeout_sec)))
    try:
        body: Any = resp.json()
    except Exception:
        body = resp.text
    return int(resp.status_code), body


def compute_feishu_sign(timestamp: str, secret: str) -> str:
    """
    按照飞书自定义机器人官方规范计算 HMAC-SHA256 签名：
    将 `timestamp + "\\n" + secret` 作为密钥，对空消息计算 HmacSHA256 后 Base64 编码。
    """
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


@dataclass
class ChannelResult:
    """单渠道推送执行结果。"""

    channel: str
    status: str  # sent | dry_run | skipped_unconfigured | failed
    detail: str = ""
    http_status: int | None = None
    payload_preview: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel,
            "status": self.status,
            "detail": self.detail,
            "http_status": self.http_status,
            "payload_preview": self.payload_preview,
        }


class BaseNotifyChannel(ABC):
    """推送渠道抽象基类。"""

    name: str = "base"

    def __init__(self, timeout_sec: float = 10.0, http_post: HttpPostFn | None = None) -> None:
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.http_post: HttpPostFn = http_post or _default_http_post

    @abstractmethod
    def is_configured(self) -> bool:
        """返回该渠道是否已配置有效凭证/Webhook 地址。"""

    @abstractmethod
    def build_payload(self, report: FormattedReport) -> Dict[str, Any]:
        """构建发送至该渠道的 JSON 请求体。"""

    @abstractmethod
    def get_endpoint_url(self) -> str:
        """返回该渠道的推送目标 URL。"""

    @abstractmethod
    def validate_response(self, http_status: int, body: Any) -> Tuple[bool, str]:
        """校验第三方 Webhook 返回状态是否成功。"""

    def send(self, report: FormattedReport, dry_run: bool = False) -> ChannelResult:
        """统一执行配置校验、--dry-run 拦截或真实发送（单渠道异常绝不外溢）。"""
        payload = self.build_payload(report)
        if dry_run:
            return ChannelResult(
                channel=self.name,
                status="dry_run",
                detail="dry-run 演练模式：已渲染推送载荷，未发起外部网络请求",
                payload_preview=payload,
            )

        if not self.is_configured():
            return ChannelResult(
                channel=self.name,
                status="skipped_unconfigured",
                detail="未配置该渠道 Webhook/Token，已自动跳过",
            )

        try:
            status_code, body = self.http_post(self.get_endpoint_url(), payload, self.timeout_sec)
            ok, msg = self.validate_response(status_code, body)
            if ok:
                return ChannelResult(
                    channel=self.name,
                    status="sent",
                    detail=msg or "推送成功",
                    http_status=status_code,
                )
            logger.warning("推送渠道 [%s] 返回失败 (HTTP %s): %s", self.name, status_code, msg)
            return ChannelResult(
                channel=self.name,
                status="failed",
                detail=msg,
                http_status=status_code,
            )
        except Exception as exc:
            logger.warning("推送渠道 [%s] 请求异常（已隔离不中断主流程）: %s", self.name, exc)
            return ChannelResult(
                channel=self.name,
                status="failed",
                detail=str(exc),
            )


class FeishuChannel(BaseNotifyChannel):
    """飞书自定义机器人 Webhook 渠道（支持互动卡片与可选 HMAC-SHA256 加签）。"""

    name = "feishu"

    def __init__(
        self,
        webhook_url: str = "",
        secret: str = "",
        timeout_sec: float = 10.0,
        http_post: HttpPostFn | None = None,
        timestamp_provider: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, http_post=http_post)
        self.webhook_url = webhook_url.strip()
        self.secret = secret.strip()
        self._ts_provider = timestamp_provider or (lambda: int(time.time()))

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def get_endpoint_url(self) -> str:
        return self.webhook_url

    def build_payload(self, report: FormattedReport) -> Dict[str, Any]:
        elements = []
        for idx, sec in enumerate(report.feishu_sections):
            elements.append(
                {
                    "tag": "markdown",
                    "content": truncate_chars(sec, max_chars=2400),
                }
            )
            if idx < len(report.feishu_sections) - 1:
                elements.append({"tag": "hr"})

        payload: Dict[str, Any] = {
            "msg_type": "interactive",
            "card": {
                "config": {"wide_screen_mode": True},
                "header": {
                    "template": "blue",
                    "title": {"tag": "plain_text", "content": report.title},
                },
                "elements": elements,
            },
        }
        if self.secret:
            ts = str(int(self._ts_provider()))
            payload["timestamp"] = ts
            payload["sign"] = compute_feishu_sign(ts, self.secret)
        return payload

    def validate_response(self, http_status: int, body: Any) -> Tuple[bool, str]:
        if http_status < 200 or http_status >= 300:
            return False, f"HTTP 状态异常: {http_status}"
        if isinstance(body, dict):
            code = body.get("code", body.get("StatusCode", 0))
            if int(code) == 0:
                return True, "飞书推送成功"
            return False, f"飞书接口错误: code={code}, msg={body.get('msg') or body.get('StatusMessage')}"
        return True, "飞书推送成功"


class WeComChannel(BaseNotifyChannel):
    """企业微信群机器人 Markdown Webhook 渠道。"""

    name = "wecom"

    def __init__(
        self,
        webhook_url: str = "",
        timeout_sec: float = 10.0,
        http_post: HttpPostFn | None = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, http_post=http_post)
        self.webhook_url = webhook_url.strip()

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def get_endpoint_url(self) -> str:
        return self.webhook_url

    def build_payload(self, report: FormattedReport) -> Dict[str, Any]:
        safe_md = truncate_utf8_bytes(report.markdown, max_bytes=3900)
        return {
            "msgtype": "markdown",
            "markdown": {"content": safe_md},
        }

    def validate_response(self, http_status: int, body: Any) -> Tuple[bool, str]:
        if http_status < 200 or http_status >= 300:
            return False, f"HTTP 状态异常: {http_status}"
        if isinstance(body, dict):
            errcode = int(body.get("errcode", 0))
            if errcode == 0:
                return True, "企业微信推送成功"
            return False, f"企业微信接口错误: errcode={errcode}, errmsg={body.get('errmsg')}"
        return True, "企业微信推送成功"


class TelegramChannel(BaseNotifyChannel):
    """Telegram Bot API 推送渠道（HTML 格式化 + 自动防转义异常）。"""

    name = "telegram"

    def __init__(
        self,
        bot_token: str = "",
        chat_id: str = "",
        timeout_sec: float = 10.0,
        http_post: HttpPostFn | None = None,
    ) -> None:
        super().__init__(timeout_sec=timeout_sec, http_post=http_post)
        self.bot_token = bot_token.strip()
        self.chat_id = chat_id.strip()

    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def get_endpoint_url(self) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

    def build_payload(self, report: FormattedReport) -> Dict[str, Any]:
        return {
            "chat_id": self.chat_id or "<UNCONFIGURED_CHAT_ID>",
            "text": truncate_chars(report.telegram_html, max_chars=3900),
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }

    def validate_response(self, http_status: int, body: Any) -> Tuple[bool, str]:
        if http_status < 200 or http_status >= 300:
            return False, f"HTTP 状态异常: {http_status}"
        if isinstance(body, dict):
            if body.get("ok") is True:
                return True, "Telegram 推送成功"
            return False, f"Telegram 接口错误: {body.get('description', body)}"
        return True, "Telegram 推送成功"
