"""Phase 4 多渠道 Webhook 推送单元测试（飞书加签 / 企微 / Telegram / --dry-run / 单渠道隔离）。"""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.notify.channels import (
    FeishuChannel,
    TelegramChannel,
    WeComChannel,
    compute_feishu_sign,
)
from src.notify.dispatcher import NotifyDispatcher
from src.notify.formatter import build_daily_digest, truncate_chars, truncate_utf8_bytes


def _sample_report() -> Any:
    return build_daily_digest(
        trade_date="2026-11-27",
        funnel_stats={
            "universe_total": 50,
            "stage1_passed": 48,
            "stage2_shortlist": 48,
            "stage3_passed_mine": 46,
            "top_n": 20,
        },
        decisions=[
            {
                "symbol": "600276.SH",
                "stock_name": "恒瑞医药<测试>",
                "ref_close_price": 48.87,
                "quant_score": 78.18,
                "llm_rating": "强烈看多",
                "final_rating": "强烈看多",
                "ump_verdict": {"status": "pass", "hits": []},
                "dashboard": {
                    "core_conclusion": "量价与缠论结构共振，具备顺势跟踪价值。",
                    "key_levels": {"support_price": 47.4, "resistance_price": 51.8, "stop_loss_price": 45.98},
                },
            },
            {
                "symbol": "600809.SH",
                "stock_name": "山西汾酒",
                "ref_close_price": 131.23,
                "quant_score": 71.37,
                "llm_rating": "谨慎看多",
                "final_rating": "观望",
                "ump_verdict": {
                    "status": "downgrade",
                    "hits": [{"rule_code": "CZSC_DAILY_TOP_DIVERGENCE", "rule_name": "日线缠论顶背驰警示"}],
                },
                "dashboard": {
                    "core_conclusion": "短线存在顶背驰，等待回踩确认。",
                    "key_levels": {"support_price": 125.6, "resistance_price": 139.1, "stop_loss_price": 121.8},
                },
            },
        ],
        backtest_summary={
            "entry_mode": "next_open",
            "recommendation_count": 5,
            "by_horizon": {
                "T+3": {
                    "total_records": 5,
                    "evaluated_count": 5,
                    "avg_return_pct": 1.95,
                    "win_rate_pct": 100.0,
                    "avg_excess_return_pct": 2.84,
                    "outperform_rate_pct": 100.0,
                    "untradable_limit_up_count": 0,
                }
            },
        },
        dashboard_url="http://127.0.0.1:8866",
        is_mock=True,
    )


class TestFormatterAndChannels:
    """测试战报脱水格式化、超长截断与飞书加签算法。"""

    def test_formatter_and_truncation(self) -> None:
        report = _sample_report()
        assert "2026-11-27" in report.title
        assert "[Mock演练]" in report.title
        assert "600276.SH" in report.markdown
        assert "⚠️UMP降级(日线缠论顶背驰警示)" in report.markdown
        assert "谨慎看多→观望" in report.markdown
        assert "T+3" in report.markdown
        # Telegram HTML 必须对尖括号安全转义
        assert "恒瑞医药&lt;测试&gt;" in report.telegram_html

        long_cn = "中文测试内容" * 1000
        cut_bytes = truncate_utf8_bytes(long_cn, max_bytes=200)
        assert len(cut_bytes.encode("utf-8")) <= 200
        cut_chars = truncate_chars(long_cn, max_chars=100)
        assert len(cut_chars) <= 100

    def test_feishu_hmac_signature_and_payload(self) -> None:
        ts = "1732788000"
        secret = "my_feishu_secret"
        expected = base64.b64encode(
            hmac.new(f"{ts}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256).digest()
        ).decode("utf-8")
        assert compute_feishu_sign(ts, secret) == expected

        report = _sample_report()
        ch_signed = FeishuChannel(
            webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/demo",
            secret=secret,
            timestamp_provider=lambda: int(ts),
        )
        payload = ch_signed.build_payload(report)
        assert payload["msg_type"] == "interactive"
        assert payload["timestamp"] == ts
        assert payload["sign"] == expected

        ch_unsigned = FeishuChannel(webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/demo", secret="")
        payload_unsigned = ch_unsigned.build_payload(report)
        assert "sign" not in payload_unsigned

    def test_formatter_renders_market_regime_hot_yellow_and_hybrid_backtest(self) -> None:
        report = build_daily_digest(
            trade_date="2026-11-30",
            decisions=[
                {
                    "symbol": "600584.SH",
                    "stock_name": "长电科技",
                    "ref_close_price": 57.84,
                    "quant_score": 81.86,
                    "llm_rating": "强烈看多",
                    "final_rating": "强烈看多",
                    "ump_verdict": {"status": "pass", "hits": []},
                    "dashboard": {
                        "core_conclusion": "先进封装核心龙头，热榜飙升共振。",
                        "t1_plan": {
                            "entry_mode": "limit_up_relay",
                            "planned_shares": 300,
                            "capital_utilization_pct": 0.868,
                            "hard_stop_price": 54.94,
                            "trigger_condition": "竞价高开+1%~+4%放量突破接力",
                        },
                    },
                }
            ],
            candidates=[
                {
                    "symbol": "600584.SH",
                    "main_concept": "国家大基金持股",
                    "hot_rank": 20,
                    "hot_rank_change": 11,
                    "mine_clearance": {"score": 65.0, "has_high_risk": False, "risk_tier": "yellow_warn"},
                }
            ],
            backtest_summary={
                "entry_mode": "next_open",
                "recommendation_count": 10,
                "by_horizon": {
                    "T+1": {
                        "total_records": 10,
                        "evaluated_count": 8,
                        "avg_return_pct": 1.2,
                        "win_rate_pct": 62.5,
                        "avg_excess_return_pct": 0.9,
                        "avg_total_fees": 18.5,
                    }
                },
                "by_trend_ride": {
                    "total_records": 10,
                    "evaluated_count": 8,
                    "avg_return_pct": 9.85,
                    "win_rate_pct": 50.0,
                    "avg_excess_return_pct": 8.42,
                    "avg_total_fees": 19.2,
                },
            },
            market_regime={
                "status": "ok",
                "level": "strong",
                "color": "green",
                "label": "主线强攻期",
                "position_cap": "100% 单票满仓出击（启用混合两段式）",
                "above_ma20_count": 5,
                "valid_indices": 5,
                "as_of_date": "2026-11-30",
            },
        )
        assert "大盘体制门控" in report.markdown
        assert "绿灯 主线强攻期" in report.markdown
        assert "🔥热榜#20/飙+11" in report.markdown
        assert "🟨扫雷黄牌(65分)" in report.markdown
        assert "Hybrid 混合两段式" in report.markdown
        assert "+9.85%" in report.markdown
        assert "Hybrid两段式" in report.telegram_html


class TestNotifyDispatcher:
    """测试 --dry-run 演练落盘预览与多渠道故障隔离。"""

    def test_dry_run_never_calls_http_and_writes_preview(self, tmp_path: Path) -> None:
        http_called = 0

        def forbid_http(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, Any]:
            nonlocal http_called
            http_called += 1
            raise AssertionError("dry-run 模式严禁发起任何外部 HTTP 请求")

        dispatcher = NotifyDispatcher(
            channels=[
                FeishuChannel(webhook_url="https://feishu.test/hook", secret="sec", http_post=forbid_http),
                WeComChannel(webhook_url="https://wecom.test/hook", http_post=forbid_http),
                TelegramChannel(bot_token="tok", chat_id="123", http_post=forbid_http),
            ],
            preview_dir=tmp_path / "previews",
        )
        summary = dispatcher.dispatch(_sample_report(), dry_run=True)

        assert http_called == 0
        assert summary["dry_run"] is True
        assert summary["sent_count"] == 0
        assert summary["failed_count"] == 0
        assert all(c["status"] == "dry_run" for c in summary["channels"])
        assert summary["preview_markdown_path"] and Path(summary["preview_markdown_path"]).exists()
        assert summary["preview_json_path"] and Path(summary["preview_json_path"]).exists()

    def test_single_channel_failure_and_unconfigured_isolated(self, tmp_path: Path) -> None:
        calls: List[str] = []

        def mock_post(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, Any]:
            calls.append(url)
            if "feishu" in url:
                return 200, {"code": 0, "msg": "success"}
            if "wecom" in url:
                raise TimeoutError("模拟企业微信网络超时")
            return 200, {"ok": True}

        dispatcher = NotifyDispatcher(
            channels=[
                FeishuChannel(webhook_url="https://feishu.test/hook", http_post=mock_post),
                WeComChannel(webhook_url="https://wecom.test/hook", http_post=mock_post),
                TelegramChannel(bot_token="", chat_id="", http_post=mock_post),  # 未配置
            ],
            preview_dir=tmp_path / "previews",
        )
        summary = dispatcher.dispatch(_sample_report(), dry_run=False)

        assert summary["sent_count"] == 1
        assert summary["failed_count"] == 1
        assert summary["skipped_count"] == 1
        status_by_ch = {c["channel"]: c["status"] for c in summary["channels"]}
        assert status_by_ch == {
            "feishu": "sent",
            "wecom": "failed",
            "telegram": "skipped_unconfigured",
        }
        assert len(calls) == 2
