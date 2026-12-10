"""Phase 3 + P0 融合单元测试：统一本地 Stdio MCP Server（11 工具只读账本契约、离线闭环与真实子进程 stdio 冒烟）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.config import AppSettings
from src.data.storage import ParquetDuckDBStore
from src.mcp_server import FusionQuantMcpAdapter, StdioMcpServer
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

> **最新同步时点**：`2026-11-30 17:55`

---

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **19,938.20** | `100.0%` | 基准资金 |
| **可用资金（含逆回购本金）** | **19,938.20** | **`100.0%`** | 全部现金可用 |
| **持仓总市值** | **0.00** | **`0.0%`** | **当前空仓** |
| **已实现/参考累计盈亏** | **0.00** | **`0.00%`** | 初始值 |

---

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 全部资金处于可用状态 |

---

## 三、2 万元主板单票满仓激进进攻纪律

- 严守单票满仓（MAX_HOLDINGS=1）与 5 元最低佣金约束。
"""

SAMPLE_TRADE_LOG_MD = """# A 股交易日志

---

## 2026-11-27（基线）
- 空仓待机。
"""


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造完全离线隔离的配置，不读 .env，不触碰真实档案。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text(SAMPLE_PORTFOLIO_MD, encoding="utf-8")
    tl.write_text(SAMPLE_TRADE_LOG_MD, encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
    )
    cfg.ensure_directories()
    return cfg


def _seed_stock_and_benchmarks(cfg: AppSettings) -> str:
    """在临时仓写入 50 日个股与五大宽基 Parquet，返回最新交易日。"""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=50)]
    p_store = ParquetDuckDBStore(cfg.daily_bars_dir)

    frames = []
    # 1. 正常高弹性主板标的（现价 ~36 元，20 日中位成交额 > 2 亿）
    rows_ok = []
    for i, dt_s in enumerate(dates):
        c = round(30.0 + i * 0.14 + np.sin(i * 0.5) * 1.1, 2)
        o = round(c * 0.99, 2)
        rows_ok.append(
            {
                "symbol": "600487.SH",
                "dt": pd.Timestamp(dt_s),
                "open": o,
                "high": round(max(o, c) * 1.025, 2),
                "low": round(min(o, c) * 0.975, 2),
                "close": c,
                "volume": 8_000_000.0,
                "amount": c * 8_000_000.0,
                "turnover_rate": 4.8,
            }
        )
    frames.append(pd.DataFrame(rows_ok))

    # 2. 超高价标的（现价 ~220 元，触发 >155 元硬护栏）
    rows_hi = []
    for i, dt_s in enumerate(dates):
        c = round(210.0 + i * 0.25, 2)
        rows_hi.append(
            {
                "symbol": "600519.SH",
                "dt": pd.Timestamp(dt_s),
                "open": c - 1.0,
                "high": c + 2.0,
                "low": c - 2.0,
                "close": c,
                "volume": 2_000_000.0,
                "amount": c * 2_000_000.0,
                "turnover_rate": 1.2,
            }
        )
    frames.append(pd.DataFrame(rows_hi))
    p_store.upsert_daily_bars(pd.concat(frames, ignore_index=True))

    # 3. 五大宽基本地 Parquet（全部上行站上 MA20 -> strong 绿灯）
    for sym, base in [
        ("000300.SH", 3900.0),
        ("000001.SH", 3300.0),
        ("399001.SZ", 10500.0),
        ("399006.SZ", 2150.0),
        ("000905.SH", 5800.0),
    ]:
        idx_rows = []
        for i, dt_s in enumerate(dates):
            c = round(base + i * 6.0, 2)
            idx_rows.append(
                {
                    "symbol": sym,
                    "dt": pd.Timestamp(dt_s),
                    "open": c - 5.0,
                    "high": c + 8.0,
                    "low": c - 8.0,
                    "close": c,
                    "volume": 1e9,
                    "amount": 3e11,
                }
            )
        safe = sym.replace(".", "_")
        pd.DataFrame(idx_rows).to_parquet(cfg.benchmarks_dir / f"{safe}.parquet", index=False)

    return dates[-1]


def _call_tool(server: StdioMcpServer, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """辅助通过 JSON-RPC tools/call 调用 MCP 工具并解析返回的脱水 JSON。"""
    resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
    )
    assert resp is not None
    assert "result" in resp
    assert resp["result"]["isError"] is False, resp["result"]["content"][0]["text"]
    return json.loads(resp["result"]["content"][0]["text"])


class TestUnifiedMcpProtocolAndTools:
    """测试统一 Stdio MCP 协议握手、11 工具只读账本清单及全部工具离线闭环。"""

    def test_protocol_handshake_and_11_tools_registered(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        server = StdioMcpServer(FusionQuantMcpAdapter(settings=cfg))

        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None and init["result"]["serverInfo"]["name"] == "a-share-quant"

        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

        tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        expected_legacy_9 = {
            "get_market_regime",
            "analyze_stock_quant",
            "screen_stocks_batch",
            "render_stock_chart",
            "scan_limit_up_today",
            "check_position_sizing",
            "get_portfolio_status",
            "track_recommendations",
            "cleanup_old_data",
        }
        expected_fusion_2 = {
            "run_funnel_screening",
            "get_backtest_report",
        }
        assert expected_legacy_9.issubset(tool_names)
        assert expected_fusion_2.issubset(tool_names)
        assert "record_portfolio_trade" not in tool_names
        assert len(tool_names) == 11

        # 调用已移除的写账本工具 record_portfolio_trade 及未知工具必须返回标准 JSON-RPC -32601
        blocked_trade = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "record_portfolio_trade",
                    "arguments": {"side": "buy", "symbol": "600487.SH", "price": 35.0, "shares": 100},
                },
            }
        )
        assert blocked_trade is not None and blocked_trade["error"]["code"] == -32601

        unk = server.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "no_such_tool"}})
        assert unk is not None and unk["error"]["code"] == -32601

    def test_end_to_end_offline_tools_workflow(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        latest_dt = _seed_stock_and_benchmarks(cfg)
        svc = DashboardService(settings=cfg)
        server = StdioMcpServer(FusionQuantMcpAdapter(settings=cfg, service=svc))

        # 1. 大盘体制（离线零前视）
        regime = _call_tool(server, "get_market_regime", {"trade_date": latest_dt, "offline": True})
        assert regime["regime"] == "strong"
        assert regime["above_ma20_count"] == 5

        # 2. 单股体检（离线）与硬护栏验证
        a_ok = _call_tool(server, "analyze_stock_quant", {"code": "600487.SH", "refresh": False, "include_mine": False, "is_intraday": True})
        assert a_ok["symbol"] == "600487.SH"
        assert a_ok["fact_check"]["passed_hard_guards"] is True
        assert any("盘中" in w for w in a_ok["fact_check"]["warnings"])

        a_hi = _call_tool(server, "analyze_stock_quant", {"code": "600519.SH", "refresh": False, "include_mine": False})
        assert a_hi["fact_check"]["passed_hard_guards"] is False
        assert any("155" in b for b in a_hi["fact_check"]["blockers"])

        # 3. 批量分流
        batch = _call_tool(server, "screen_stocks_batch", {"codes": ["600487.SH", "600519.SH"], "refresh": False, "include_mine": False})
        assert batch["total_scanned"] == 2
        assert len(batch["rejected"]) == 1 and batch["rejected"][0]["symbol"] == "600519.SH"

        # 4. AI 确认版离线复盘图（含 custom_markers）
        chart = _call_tool(
            server,
            "render_stock_chart",
            {
                "code": "600487.SH",
                "name": "亨通光电",
                "stop_loss": 33.5,
                "buy_price": 35.2,
                "advice_summary": "回踩低吸确认",
                "custom_markers": [{"date": latest_dt, "label": "AI确认买点", "kind": "buy"}],
                "refresh": False,
            },
        )
        assert Path(chart["chart_path"]).exists()
        assert chart["custom_markers_count"] == 1
        assert chart["chan_advice"]["source"] == "confirmed"

        # 5. 仓位测算（2 万单票满仓 + 红灯弱市拦截 + 非法止损拦截）
        pos_strong = _call_tool(
            server,
            "check_position_sizing",
            {"code": "600487.SH", "buy_price": 35.0, "stop_loss": 33.25, "target_price": 40.0, "regime": "strong"},
        )
        assert pos_strong["blocked"] is False
        assert pos_strong["total_asset"] == pytest.approx(19938.20)
        assert pos_strong["suggested_shares"] == 500
        assert pos_strong["risk_reward_ratio"] == pytest.approx(2.86)

        pos_weak = _call_tool(
            server,
            "check_position_sizing",
            {"code": "600487.SH", "buy_price": 35.0, "stop_loss": 33.25, "regime": "weak"},
        )
        assert pos_weak["blocked"] is True
        assert pos_weak["suggested_shares"] == 0

        # 非法 stop_loss >= buy_price 必须报错 isError=True
        bad_pos = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "check_position_sizing", "arguments": {"code": "600487.SH", "buy_price": 35.0, "stop_loss": 36.0}},
            }
        )
        assert bad_pos["result"]["isError"] is True

        # 6. 实盘持仓只读查询 + 模拟 :8866 看板人工建仓 + 再次仓位测算被 MAX_HOLDINGS=1 拦截
        pf0 = _call_tool(server, "get_portfolio_status", {"refresh_quotes": False})
        assert pf0["summary"]["available_cash"] == pytest.approx(19938.20)

        trade_res = svc.record_portfolio_trade(
            side="buy",
            symbol="600487.SH",
            price=35.0,
            shares=500,
            name="亨通光电",
            industry="光通信",
            note="看板人工录入建仓验证",
            trade_date=latest_dt,
        )
        assert trade_res["portfolio"]["summary"]["position_count"] == 1

        # MCP 录入后只读核对持仓已同步更新
        pf1 = _call_tool(server, "get_portfolio_status", {"refresh_quotes": False})
        assert pf1["summary"]["position_count"] == 1

        # 已持有 600487.SH，拟买入第二只票 002156.SZ 必须被单票满仓拦截
        pos_second = _call_tool(
            server,
            "check_position_sizing",
            {"code": "002156.SZ", "buy_price": 20.0, "stop_loss": 19.0, "regime": "strong"},
        )
        assert pos_second["blocked"] is True
        assert any("MAX_HOLDINGS=1" in n for n in pos_second["notes"])

        # 7. 推荐留痕（含多余未知字段不抛 TypeError）+ list + evaluate + get_backtest_report
        rec_saved = _call_tool(
            server,
            "track_recommendations",
            {
                "action": "record",
                "code": "600487.SH",
                "name": "亨通光电",
                "trigger_price": 35.5,
                "stop_loss": 33.7,
                "target_price": 41.0,
                "score": 82.0,
                "notes": "回踩承接低吸",
                "as_of_date": latest_dt,
                "extra_unused_field": "should_not_crash",
            },
        )
        assert rec_saved["status"] == "saved"
        listed = _call_tool(server, "track_recommendations", {"action": "list", "include_mock": False})
        assert listed["count"] == 1
        eval_res = _call_tool(server, "track_recommendations", {"action": "evaluate", "include_mock": False})
        assert eval_res["recommendation_count"] == 1
        bt_rep = _call_tool(server, "get_backtest_report", {"include_mock": False})
        assert "summary" in bt_rep and "records" in bt_rep

        # 8. 安全清理
        clean = _call_tool(server, "cleanup_old_data", {"keep_trading_days": 3})
        assert clean["status"] == "ok"

    def test_real_subprocess_stdio_smoke(self) -> None:
        """真实拉起 run_mcp.py 子进程，验证 stdin/stdout JSON-RPC 帧零污染。"""
        messages = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            + "\n"
        )
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "run_mcp.py")],
            input=messages,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"run_mcp.py 退出码异常: {proc.stderr}"
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2, f"预期严格返回 2 行纯净 JSON-RPC 响应，实际 stdout={proc.stdout!r}"
        r1 = json.loads(lines[0])
        r2 = json.loads(lines[1])
        assert r1["result"]["serverInfo"]["name"] == "a-share-quant"
        assert r1["result"]["serverInfo"]["version"] == "1.0.0"
        assert len(r2["result"]["tools"]) == 11

    def test_mcp_dual_track_strategy_params_and_isolation(self, tmp_path: Path) -> None:
        """校验 MCP 工具暴露并透传 strategy_track / strategy_version，同时严格保持 11 工具数量。"""
        cfg = _make_isolated_settings(tmp_path)
        latest_dt = _seed_stock_and_benchmarks(cfg)
        svc = DashboardService(settings=cfg)
        server = StdioMcpServer(FusionQuantMcpAdapter(settings=cfg, service=svc))

        burst_check = _call_tool(
            server,
            "analyze_stock_quant",
            {"code": "600487.SH", "refresh": False, "include_mine": False, "strategy_track": "burst_swing"},
        )
        assert burst_check["strategy_track"] == "burst_swing"
        assert burst_check["staged_position"]["mode"] == "single_shot"

        funnel_both = _call_tool(
            server,
            "run_funnel_screening",
            {"as_of_date": latest_dt, "top_n": 10, "offline": True, "strategy_version": "both"},
        )
        assert funnel_both["strategy_version"] == "both"
        assert "burst_candidates" in funnel_both
        assert "burst_stats" in funnel_both

        rec_b = _call_tool(
            server,
            "track_recommendations",
            {
                "action": "record",
                "code": "600487.SH",
                "name": "亨通光电",
                "track": "breakout_follow",
                "strategy_track": "burst_swing",
                "trigger_price": 35.5,
                "stop_loss": 33.7,
                "score": 88.0,
                "notes": "短线爆发强转强",
                "as_of_date": latest_dt,
            },
        )
        assert rec_b["strategy_track"] == "burst_swing"
        listed = _call_tool(server, "track_recommendations", {"action": "list", "include_mock": False})
        assert listed["recommendations"][0]["strategy_track"] == "burst_swing"
        assert listed["recommendations"][0]["prompt_version"] == "mcp_burst_track_v1"
