"""多渠道统一推送调度器与 CLI 入口（强制支持 --dry-run 本地预览与单渠道故障隔离）。"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.backtest.evaluator import evaluate_recommendations
from src.config import AppSettings, get_settings

from .channels import (
    BaseNotifyChannel,
    FeishuChannel,
    HttpPostFn,
    TelegramChannel,
    WeComChannel,
)
from .formatter import FormattedReport, build_daily_digest

logger = logging.getLogger(__name__)
TZ_SH = timezone(timedelta(hours=8))


class NotifyDispatcher:
    """
    统一多渠道推送调度器：
    - dry_run=True：不发起任何网络请求，渲染完整文案与渠道载荷并落盘本地预览；
    - dry_run=False：依次向已配置的飞书 / 企业微信 / Telegram 推送，单渠道失败记录日志并继续其余渠道。
    """

    def __init__(
        self,
        channels: Sequence[BaseNotifyChannel],
        preview_dir: str | Path,
    ) -> None:
        self.channels: List[BaseNotifyChannel] = list(channels)
        self.preview_dir = Path(preview_dir)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(
        cls,
        settings: AppSettings | None = None,
        http_post: HttpPostFn | None = None,
    ) -> "NotifyDispatcher":
        cfg = settings or get_settings()
        cfg.ensure_directories()
        channels: List[BaseNotifyChannel] = [
            FeishuChannel(
                webhook_url=cfg.webhook_feishu_url,
                secret=cfg.webhook_feishu_secret,
                timeout_sec=cfg.notify_timeout_sec,
                http_post=http_post,
            ),
            WeComChannel(
                webhook_url=cfg.webhook_wecom_url,
                timeout_sec=cfg.notify_timeout_sec,
                http_post=http_post,
            ),
            TelegramChannel(
                bot_token=cfg.webhook_telegram_bot_token,
                chat_id=cfg.webhook_telegram_chat_id,
                timeout_sec=cfg.notify_timeout_sec,
                http_post=http_post,
            ),
        ]
        return cls(channels=channels, preview_dir=cfg.notify_preview_dir)

    def dispatch(self, report: FormattedReport, dry_run: bool = False) -> Dict[str, Any]:
        """执行全渠道推送或 --dry-run 本地预览落盘。"""
        results = [ch.send(report, dry_run=dry_run) for ch in self.channels]

        preview_md_path: Path | None = None
        preview_json_path: Path | None = None
        if dry_run:
            ts = datetime.now(TZ_SH).strftime("%H%M%S")
            safe_date = report.trade_date.replace("/", "-")
            preview_md_path = self.preview_dir / f"notify_{safe_date}_{ts}.md"
            preview_json_path = self.preview_dir / f"notify_{safe_date}_{ts}.json"
            preview_md_path.write_text(report.markdown, encoding="utf-8")
            preview_json_path.write_text(
                json.dumps(
                    {
                        "trade_date": report.trade_date,
                        "title": report.title,
                        "dry_run": True,
                        "channels": [r.to_dict() for r in results],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        sent_count = sum(1 for r in results if r.status == "sent")
        failed_count = sum(1 for r in results if r.status == "failed")
        skipped_count = sum(1 for r in results if r.status == "skipped_unconfigured")

        return {
            "dry_run": bool(dry_run),
            "trade_date": report.trade_date,
            "title": report.title,
            "sent_count": sent_count,
            "failed_count": failed_count,
            "skipped_count": skipped_count,
            "preview_markdown_path": str(preview_md_path) if preview_md_path else None,
            "preview_json_path": str(preview_json_path) if preview_json_path else None,
            "channels": [
                {
                    "channel": r.channel,
                    "status": r.status,
                    "detail": r.detail,
                    "http_status": r.http_status,
                }
                for r in results
            ],
            "markdown_preview": report.markdown if dry_run else None,
        }


def main() -> None:
    """Phase 4 独立推送测试与 --dry-run 演练命令行入口。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="渲染并推送盘后复盘简报（支持飞书/企微/Telegram 与 --dry-run）")
    parser.add_argument("--dry-run", action="store_true", help="演练模式：仅渲染并保存本地预览，不发真实网络请求")
    parser.add_argument("--ai-json", type=str, default="", help="AI 决策 JSON 路径（默认 data_store/ai_decisions.json）")
    parser.add_argument("--funnel-json", type=str, default="", help="Phase 2 漏斗 JSON 路径（默认 data_store/top20_candidates.json）")
    args = parser.parse_args()

    settings = get_settings()
    ai_path = Path(args.ai_json.strip()) if args.ai_json.strip() else settings.data_store_dir / "ai_decisions.json"
    funnel_path = (
        Path(args.funnel_json.strip())
        if args.funnel_json.strip()
        else settings.data_store_dir / "top20_candidates.json"
    )

    ai_data = json.loads(ai_path.read_text(encoding="utf-8")) if ai_path.exists() else {}
    funnel_data = json.loads(funnel_path.read_text(encoding="utf-8")) if funnel_path.exists() else {}

    trade_date = (
        ai_data.get("as_of_date")
        or funnel_data.get("market_latest_date")
        or datetime.now(TZ_SH).strftime("%Y-%m-%d")
    )
    bt_summary = evaluate_recommendations(
        settings=settings,
        entry_mode=settings.backtest_entry_mode,
        sync_benchmark=False,
        offline=True,
        save_evals=False,
    )
    dashboard_url = f"http://{settings.web_host}:{settings.web_port}"
    report = build_daily_digest(
        trade_date=trade_date,
        funnel_stats=funnel_data.get("funnel_stats"),
        decisions=ai_data.get("decisions"),
        backtest_summary=bt_summary,
        dashboard_url=dashboard_url,
        is_mock=bool(ai_data.get("is_mock", False)),
    )

    dispatcher = NotifyDispatcher.from_settings(settings)
    summary = dispatcher.dispatch(report, dry_run=args.dry_run)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
