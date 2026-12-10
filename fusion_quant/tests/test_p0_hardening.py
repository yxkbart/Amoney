"""P0 安全与底座硬加固专项回归测试套件（100% 离线隔离，零外网请求，严禁触碰真实档案）。"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ai_agent.bridge import import_antigravity_decisions
from src.ai_agent.llm_client import BaseLLMClient
from src.ai_agent.news import NewsAggregator
from src.ai_agent.pipeline import AIPipelineConfig, run_ai_decision_pipeline
from src.ai_agent.schemas import (
    AIDecisionRecord,
    DecisionDashboardOutput,
    NewsBundle,
    UMPVerdict,
)
from src.ai_agent.ump import (
    SingleStockGuardResult,
    UMPConfig,
    UMPRiskUmpire,
    evaluate_single_stock_guards,
    reconcile_t1_plan_with_ump,
)
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings
from src.data.rate_limit import DailyLocalCache
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.mcp_server import FusionQuantMcpAdapter, StdioMcpServer
from src.web import service as service_mod
from src.web.app import create_app
from src.web.portfolio import (
    _portfolio_file_lock,
    append_trade_log_entry,
    parse_portfolio_md,
    parse_trade_log_detail,
    record_trade,
)
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

> **最新同步时点**：`2026-12-01 09:00`

---

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **200,000.00** | `100.0%` | P0 并发测试基准资金 |
| **可用资金（含逆回购本金）** | **200,000.00** | **`100.0%`** | 全部现金可用 |
| **持仓总市值** | **0.00** | **`0.0%`** | **当前空仓** |
| **已实现/参考累计盈亏** | **0.00** | **`0.00%`** | 初始值 |

---

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 全部资金处于可用状态 |

---

## 三、2 万元主板单票满仓激进进攻纪律

- 严守单票满仓与跨进程原子记账。
"""

SAMPLE_TRADE_LOG_MD = """# 投研决策与个股跟踪日志（Trade Log）

---

## 2026-11-30（基线）
- 初始空仓基线记录。
"""


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造完全离线隔离的配置，不读 .env，绝不触碰真实档案。"""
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


def _make_dashboard(
    *,
    rating: str = "强烈看多",
    entry_mode: str = "limit_up_relay",
    ref_close: float = 20.0,
) -> DecisionDashboardOutput:
    """构造通过 Pydantic 强校验的测试用决策仪表盘对象。"""
    hard_stop = round(ref_close * 0.95, 2)
    is_watch = entry_mode == "watch_only"
    return DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": "测试打板与主线决策仪表盘核心结论。",
            "rating": rating,
            "ai_score": 85.0,
            "catalysts": ["测试主线强催化"],
            "risk_alerts": [f"跌破硬止损 {hard_stop} 元无条件离场"],
            "key_levels": {
                "support_price": round(ref_close * 0.96, 2),
                "resistance_price": round(ref_close * 1.10, 2),
                "stop_loss_price": hard_stop,
            },
            "t1_plan": {
                "entry_mode": entry_mode,
                "position_ratio": 0.0 if is_watch else 1.0,
                "planned_shares": 0 if is_watch else 900,
                "capital_utilization_pct": 0.0 if is_watch else 0.90,
                "trigger_condition": "次日竞价符合打板/主线确认纪律即按单票满仓出击。",
                "invalid_condition": "若次日核按钮或触碰四大死亡雷区无条件放弃。",
                "hard_stop_price": hard_stop,
                "trailing_stop_rule": "阶段一 -5% 硬止损；阶段二 MA10 生命线。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "仓位校验", "status": "pass", "detail": "单票满仓合规"},
                {"item": "风控校验", "status": "pass", "detail": "待 UMP 独立复核"},
            ],
            "news_digest": "测试离线资讯无重大利空。",
        }
    )


def _make_clean_candidate(
    *,
    symbol: str = "600487.SH",
    latest_date: str = "2026-12-01",
    latest_close: float = 20.0,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """构造各项常规风控均健康的测试候选字典（聚焦检验打板雷区闸门）。"""
    base: Dict[str, Any] = {
        "symbol": symbol,
        "name": "测试龙头",
        "latest_date": latest_date,
        "latest_close": latest_close,
        "pct_chg_1d": 10.0,
        "final_score": 86.0,
        "factors": {
            "latest_turnover": 0.09,
            "avg_turnover_5d": 0.07,
            "pct_chg_1d": 10.0,
            "close_strength": 1.0,
            "bias_ma5_pct": 6.5,
            "median_amount_20d": 5.0e8,
        },
        "mine_clearance": {"status": "ok", "score": 92.0, "has_high_risk": False, "severe_hits": []},
    }
    if extra:
        base.update(extra)
    return base


class _FixedDashboardLLM(BaseLLMClient):
    """离线固定返回指定 DecisionDashboardOutput 的桩 LLM，用于检验 pipeline 雷达联动。"""

    def __init__(self, dashboard: DecisionDashboardOutput) -> None:
        self._dashboard = dashboard
        self.model_name = "stub-limit-up-llm"
        self.is_mock = True

    def generate_decision(
        self,
        candidate: Dict[str, Any],
        news_bundle: NewsBundle,
        messages: List[Dict[str, str]],
    ) -> DecisionDashboardOutput:
        return self._dashboard


# =====================================================================
# 1. MCP 11 工具只读收敛与 record_portfolio_trade 拒调
# =====================================================================
class TestMcpReadOnlyLedgerConvergence:
    """验证 MCP 严格收敛为 11 工具、禁止调用写账本工具且看板人工录入接口保留可用。"""

    def test_mcp_11_tools_and_record_portfolio_trade_rejected_with_32601(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        svc = DashboardService(settings=cfg)
        server = StdioMcpServer(FusionQuantMcpAdapter(settings=cfg, service=svc))

        resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert resp is not None
        tools = resp["result"]["tools"]
        names = [t["name"] for t in tools]
        expected = {
            "get_market_regime",
            "analyze_stock_quant",
            "screen_stocks_batch",
            "render_stock_chart",
            "scan_limit_up_today",
            "check_position_sizing",
            "get_portfolio_status",
            "track_recommendations",
            "cleanup_old_data",
            "run_funnel_screening",
            "get_backtest_report",
        }
        assert len(names) == 11
        assert set(names) == expected
        assert "record_portfolio_trade" not in server.handlers

        # 调用 record_portfolio_trade 必须返回标准 JSON-RPC -32601 且不得改写账本
        call_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "record_portfolio_trade",
                    "arguments": {"side": "buy", "symbol": "600487.SH", "price": 20.0, "shares": 100},
                },
            }
        )
        assert call_resp is not None
        assert call_resp["error"]["code"] == -32601
        assert parse_portfolio_md(cfg.portfolio_md_path).holdings == []

        # :8866 看板 POST /api/portfolio/trade 仍保留专供用户人工录入
        tc = TestClient(create_app(settings=cfg, service=svc))
        web_res = tc.post(
            "/api/portfolio/trade",
            json={
                "side": "buy",
                "symbol": "600487.SH",
                "price": 20.0,
                "shares": 100,
                "name": "亨通光电",
                "note": "看板人工录入验证",
                "trade_date": "2026-12-01",
            },
        )
        assert web_res.status_code == 200
        assert web_res.json()["portfolio"]["summary"]["position_count"] == 1


# =====================================================================
# 2. 双进程 SQLite 全覆盖 WAL + busy_timeout=15000 与多线程并发读写
# =====================================================================
class TestSqliteWalAndConcurrentReadWrite:
    """验证 RecommendationRepository 与 AppSQLiteStore 同库 WAL、busy_timeout 与高并发读写。"""

    def test_both_stores_enable_wal_busy_timeout_and_survive_concurrent_threads(self, tmp_path: Path) -> None:
        db_path = tmp_path / "app.db"
        app_store = AppSQLiteStore(db_path)
        rec_repo = RecommendationRepository(db_path)

        with app_store._connect() as c1:
            assert str(c1.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
            assert int(c1.execute("PRAGMA busy_timeout;").fetchone()[0]) == 15000
            assert int(c1.execute("PRAGMA synchronous;").fetchone()[0]) == 1  # NORMAL

        with rec_repo._connect() as c2:
            assert str(c2.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
            assert int(c2.execute("PRAGMA busy_timeout;").fetchone()[0]) == 15000
            assert int(c2.execute("PRAGMA synchronous;").fetchone()[0]) == 1  # NORMAL
            assert int(c2.execute("PRAGMA foreign_keys;").fetchone()[0]) == 1

        dash = _make_dashboard(entry_mode="breakout_follow", ref_close=25.0)
        errors: List[BaseException] = []

        def _worker(idx: int) -> None:
            try:
                sym = f"60{idx:04d}.SH"
                app_store.upsert_watchlist([{"symbol": sym, "name": f"并发股{idx}", "note": "wal"}])
                app_store.log_sync_run(
                    task_name=f"task_{idx}",
                    total_symbols=1,
                    success_count=1,
                    fail_count=0,
                    elapsed_sec=0.01,
                )
                rec = AIDecisionRecord(
                    run_id=f"run_{idx}",
                    as_of_date="2026-12-01",
                    symbol=sym,
                    stock_name=f"并发股{idx}",
                    ref_close_price=25.0,
                    quant_score=80.0,
                    llm_rating="强烈看多",
                    final_rating="强烈看多",
                    ai_score=85.0,
                    ump_verdict=UMPVerdict(
                        status="pass",
                        original_rating="强烈看多",
                        final_rating="强烈看多",
                        hits=[],
                        summary="pass",
                    ),
                    dashboard=dash,
                    news_status="empty",
                    news_count=0,
                    model_name="concurrent-test",
                    prompt_version="v1",
                    prompt_hash=f"hash_{idx}",
                    is_mock=True,
                    created_at="2026-12-01T18:00:00+08:00",
                )
                rec_repo.save_recommendations([rec])
                _ = app_store.list_watchlist()
                _ = rec_repo.list_recommendations(include_mock=True)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker, i) for i in range(24)]
            for f in futs:
                f.result()

        assert not errors
        assert len(app_store.list_watchlist()) == 24
        assert len(rec_repo.list_recommendations(include_mock=True)) == 24


# =====================================================================
# 3. 纯标准库跨进程账本锁（多线程并发、同线程嵌套重入、跨进程超时）
# =====================================================================
class TestPortfolioFileLock:
    """验证 _portfolio_file_lock 并发序列化、同线程嵌套重入不死锁及跨进程持锁触发 TimeoutError。"""

    def test_multithread_concurrent_record_trade_consistency(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        n_trades = 12

        def _buy_one(idx: int) -> None:
            record_trade(
                side="buy",
                symbol="600487.SH",
                price=10.0,
                shares=100,
                name="亨通光电",
                industry="光通信",
                note=f"并发第{idx}笔",
                trade_date="2026-12-01",
                settings=cfg,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_buy_one, range(n_trades)))

        doc = parse_portfolio_md(cfg.portfolio_md_path)
        assert len(doc.holdings) == 1
        assert doc.holdings[0].shares == n_trades * 100
        # 每笔成交 1000 元，佣金最低 5 元 + 过户费 0.01 元 = 5.01 元
        expected_cash = round(200_000.0 - n_trades * (1000.0 + 5.01), 2)
        assert doc.available_cash == pytest.approx(expected_cash, abs=0.02)

        tl = parse_trade_log_detail(cfg.trade_log_md_path, limit_trades=50)
        assert tl["trade_count"] == n_trades
        assert (cfg.portfolio_md_path.parent / ".portfolio_ledger.lock").exists()

    def test_same_thread_reentrant_lock_no_deadlock(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        with _portfolio_file_lock(cfg.portfolio_md_path, timeout=2.0):
            with _portfolio_file_lock(cfg.portfolio_md_path, timeout=2.0):
                # 内层直接调用 record_trade 与 append_trade_log_entry 均会再次重入，绝不可死锁
                res = record_trade(
                    side="buy",
                    symbol="600487.SH",
                    price=20.0,
                    shares=100,
                    name="亨通光电",
                    note="重入验证",
                    trade_date="2026-12-01",
                    settings=cfg,
                )
                assert res["portfolio"]["summary"]["position_count"] == 1
                append_trade_log_entry(
                    trade_log_path=cfg.trade_log_md_path,
                    trade_date="2026-12-01",
                    side="buy",
                    symbol="600487.SH",
                    name="亨通光电",
                    price=20.0,
                    shares=100,
                    amount=2000.0,
                    total_fee=5.02,
                    realized_pnl_delta=None,
                    cash_after=197994.98,
                    total_assets_after=199994.98,
                    note="外层直接追加重入验证",
                )
        tl = parse_trade_log_detail(cfg.trade_log_md_path, limit_trades=20)
        assert tl["trade_count"] == 2

    def test_cross_process_lock_holder_triggers_timeout_error_in_main_process(self, tmp_path: Path) -> None:
        target_pf = tmp_path / "portfolio.md"
        target_pf.write_text("# 跨进程锁测试\n", encoding="utf-8")

        holder_code = (
            "import sys\n"
            "from pathlib import Path\n"
            "from src.web.portfolio import _portfolio_file_lock\n"
            "p = Path(sys.argv[1])\n"
            "with _portfolio_file_lock(p, timeout=5.0):\n"
            "    print('LOCKED', flush=True)\n"
            "    sys.stdin.readline()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code, str(target_pf)],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            assert ready_line == "LOCKED", f"子进程加锁失败: stderr={proc.stderr.read() if proc.stderr else ''}"

            t0 = time.monotonic()
            with pytest.raises(TimeoutError):
                with _portfolio_file_lock(target_pf, timeout=0.25, poll_interval=0.03):
                    pass
            elapsed = time.monotonic() - t0
            assert 0.15 <= elapsed < 3.0

            # 通知子进程释放锁后，主进程应能立刻成功拿锁
            assert proc.stdin is not None
            proc.stdin.write("release\n")
            proc.stdin.flush()
            proc.wait(timeout=5.0)

            with _portfolio_file_lock(target_pf, timeout=1.0, poll_interval=0.02):
                acquired = True
            assert acquired is True
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)


# =====================================================================
# 4. 风控单一真相源（UMPConfig + evaluate_single_stock_guards + MCP 联动）
# =====================================================================
class TestSingleSourceGuardAndMcpLinkage:
    """验证自定义 UMPConfig 阈值下 evaluate_single_stock_guards 与 MCP analyze_stock_quant 严格联动一致。"""

    def test_custom_ump_config_linkage_between_guard_and_mcp_analyze(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-03", periods=40)]
        rows = []
        for i, dt_s in enumerate(dates):
            c = round(20.0 + i * 0.12, 2)
            o = round(c * 0.99, 2)
            hi = round(c * 1.015, 2)
            lo = round(c * 0.985, 2)
            turn = 4.5
            if i == len(dates) - 1:
                # 末日设置：换手 16%（低于默认 25% 但高于自定义 12%），长上影收阴，MA5 乖离率偏高
                c = round(rows[-1]["close"] * 0.99, 2)
                o = round(c * 1.01, 2)
                hi = round(c * 1.07, 2)
                lo = round(c * 0.98, 2)
                turn = 16.0
            rows.append(
                {
                    "symbol": "600487.SH",
                    "dt": pd.Timestamp(dt_s),
                    "open": o,
                    "high": hi,
                    "low": lo,
                    "close": c,
                    "volume": 10_000_000.0,
                    "amount": c * 10_000_000.0,
                    "turnover_rate": turn,
                }
            )
        ParquetDuckDBStore(cfg.daily_bars_dir).upsert_daily_bars(pd.DataFrame(rows))

        class _StubMineAdata:
            def get_mine_clearance_summary(self, symbol: str) -> Dict[str, Any]:
                # 安全分 62：在默认阈值(veto=55, warn=70)为黄牌；在自定义阈值(veto=65, warn=85)为红牌！
                return {
                    "symbol": symbol,
                    "status": "ok",
                    "score": 62.0,
                    "risk_count": 1,
                    "has_high_risk": False,
                    "severe_hits": [],
                    "risk_items": [],
                }

        svc = DashboardService(settings=cfg, adata_client=_StubMineAdata())  # type: ignore[arg-type]

        # 1. 默认 UMPConfig：16% 换手不触发 25% 熔断，扫雷 62 分仅触发黄牌警告
        default_adapter = FusionQuantMcpAdapter(settings=cfg, service=svc)
        res_default = default_adapter.analyze_stock_quant("600487.SH", refresh=False, include_mine=True)
        assert res_default["fact_check"]["passed_hard_guards"] is True
        assert any("黄牌" in w for w in res_default["fact_check"]["warnings"])

        # 2. 自定义 UMPConfig：收紧换手至 12%、扫雷红牌至 65、乖离预警至 1.0%
        custom_ump = UMPConfig(
            high_turnover_threshold=0.12,
            long_upper_shadow_close_strength=0.40,
            mine_veto_score=65.0,
            mine_warn_score=85.0,
            overextended_bias_ma5_pct=5.0,
            bias_ma5_warn_pct=1.0,
        )
        custom_adapter = FusionQuantMcpAdapter(settings=cfg, service=svc, ump_config=custom_ump)
        res_custom = custom_adapter.analyze_stock_quant("600487.SH", refresh=False, include_mine=True)

        # 直接调用 evaluate_single_stock_guards 核对与 MCP 返回完全一致
        fac = res_custom["factors"]
        direct: SingleStockGuardResult = evaluate_single_stock_guards(
            latest_close=float(res_custom["latest_close"]),
            quant_score=float(res_custom["quant_score"]),
            median_amount_20d=float(fac["median_amount_20d"]),
            bias_ma5_pct=float(fac["bias_ma5_pct"]),
            latest_turnover=fac["latest_turnover"],
            pct_chg_1d=res_custom["pct_chg_1d"],
            close_strength=fac["close_strength"],
            mine_clearance=res_custom["mine_clearance"],
            is_intraday=False,
            max_stock_price=float(cfg.max_stock_price),
            min_median_amount_20d=float(cfg.min_median_amount_20d),
            ump_config=custom_ump,
        )
        assert res_custom["category"] == direct.category == "⛔ 触发硬排雷/风控熔断"
        assert res_custom["fact_check"] == direct.to_fact_check_dict()
        assert res_custom["fact_check"]["passed_hard_guards"] is False
        assert any("扫雷红牌" in b for b in res_custom["fact_check"]["blockers"])
        assert any("高位爆量派发" in b for b in res_custom["fact_check"]["blockers"])

        # 额外验证换手率百分比与小数双口径归一化一致（28.0 == 0.28）
        g_pct = evaluate_single_stock_guards(
            latest_close=30.0,
            quant_score=80.0,
            latest_turnover=28.0,
            pct_chg_1d=-1.5,
            close_strength=0.2,
            ump_config=UMPConfig(),
        )
        g_dec = evaluate_single_stock_guards(
            latest_close=30.0,
            quant_score=80.0,
            latest_turnover=0.28,
            pct_chg_1d=-1.5,
            close_strength=0.2,
            ump_config=UMPConfig(),
        )
        assert g_pct == g_dec
        assert g_pct.passed_hard_guards is False


# =====================================================================
# 5. UMP 精准接入 GATE_LIMIT_UP_TRAP_VETO + 零未来函数雷达特征匹配
# =====================================================================
class TestUmpLimitUpTrapVetoGate:
    """验证打板四大雷区逐项拦截、market_regime 提取 000001.SH、防缺省误杀与零未来函数雷达匹配。"""

    @pytest.mark.parametrize(
        "feat,expected_keyword",
        [
            ({"limit_up_time": "14:38:00", "amp_pct": 5.2, "turn_yi": 6.0}, "雷区1"),
            ({"lu_min": 600, "amp_pct": 1.1, "turn_yi": 6.0}, "雷区2"),
            ({"lu_min": 600, "amp_pct": 5.2, "turn_yi": 6.0, "sh_ret_pct": 0.85}, "雷区3"),
            ({"lu_min": 600, "amp_pct": 5.2, "turn_yi": 34.5}, "雷区4"),
            ({"lu_min": 600, "amp_pct": 5.2, "turn_yi": 0.85, "is_one_word": False}, "微盘低流动性"),
        ],
    )
    def test_each_fatal_trap_vetoes_and_reconciles_to_watch_only(
        self,
        feat: Dict[str, Any],
        expected_keyword: str,
    ) -> None:
        ump = UMPRiskUmpire()
        dash = _make_dashboard(rating="强烈看多", entry_mode="limit_up_relay", ref_close=20.0)
        cand = _make_clean_candidate(extra={"limit_up_features": feat})

        verdict = ump.evaluate(cand, dash)
        assert verdict.status == "veto"
        assert verdict.final_rating == "回避"
        lu_hits = [h for h in verdict.hits if h.rule_code == "GATE_LIMIT_UP_TRAP_VETO"]
        assert len(lu_hits) == 1
        assert expected_keyword in lu_hits[0].reason

        reconciled = reconcile_t1_plan_with_ump(dash, verdict, ref_close=20.0)
        assert reconciled.t1_plan.entry_mode == "watch_only"
        assert reconciled.t1_plan.position_ratio == 0.0
        assert reconciled.t1_plan.planned_shares == 0

    def test_extracts_sh_ret_pct_from_market_regime_indices_to_trigger_trap3(self) -> None:
        ump = UMPRiskUmpire()
        dash = _make_dashboard(rating="强烈看多", entry_mode="limit_up_relay", ref_close=20.0)
        # limit_up_features 不含 sh_ret_pct，应自动回退读取 market_regime["indices"] 中 000001.SH 的 pct_chg_1d
        cand = _make_clean_candidate(extra={"limit_up_features": {"lu_min": 600, "amp_pct": 4.8, "turn_yi": 5.5}})
        regime = {
            "status": "ok",
            "level": "strong",
            "valid_indices": 5,
            "above_ma20_count": 5,
            "avg_pct_chg_1d": 0.65,
            "is_climax_day": False,
            "indices": [
                {"symbol": "000300.SH", "pct_chg_1d": 0.40},
                {"symbol": "000001.SH", "pct_chg_1d": 0.72},
            ],
        }
        verdict = ump.evaluate(cand, dash, market_regime=regime)
        assert verdict.status == "veto"
        assert any(h.rule_code == "GATE_LIMIT_UP_TRAP_VETO" and "雷区3" in h.reason for h in verdict.hits)

    def test_partial_features_do_not_false_veto_and_non_relay_never_triggers(self) -> None:
        ump = UMPRiskUmpire()
        dash_relay = _make_dashboard(rating="强烈看多", entry_mode="limit_up_relay", ref_close=20.0)

        # 1. 仅传部分健康打板特征（缺失 lu_min/turn_yi/amp_pct 自动填安全中性哨兵值，严防误杀）
        for partial in (
            {"limit_up_features": {"amp_pct": 5.5}},
            {"limit_up_features": {"lu_min": 610}},
            {"limit_up_features": {"turn_yi": 8.2}},
            {"limit_up_time": "10:05:00"},
        ):
            cand_partial = _make_clean_candidate(extra=partial)
            v_ok = ump.evaluate(cand_partial, dash_relay)
            assert v_ok.status == "pass", f"部分打板特征 {partial} 不应误杀: {v_ok}"
            assert not any(h.rule_code == "GATE_LIMIT_UP_TRAP_VETO" for h in v_ok.hits)

        # 2. limit_up_relay 但无任何打板特征 -> 不触发
        cand_none = _make_clean_candidate()
        v_none = ump.evaluate(cand_none, dash_relay)
        assert v_none.status == "pass"

        # 3. 非 limit_up_relay（如 breakout_follow / intraday_pullback）即使含雷区特征也严禁触发
        for other_mode in ("breakout_follow", "intraday_pullback"):
            dash_other = _make_dashboard(rating="强烈看多", entry_mode=other_mode, ref_close=20.0)
            cand_trap = _make_clean_candidate(
                extra={"limit_up_features": {"lu_min": 885, "amp_pct": 0.5, "turn_yi": 45.0, "sh_ret_pct": 1.2}}
            )
            v_other = ump.evaluate(cand_trap, dash_other)
            assert not any(h.rule_code == "GATE_LIMIT_UP_TRAP_VETO" for h in v_other.hits)
            assert v_other.status == "pass"

    def test_pipeline_and_bridge_zero_lookahead_radar_matching(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        radar_payload = {
            "status": "ok",
            "has_data": True,
            "trade_date": "2026-12-01",
            "sh_ret_pct": 0.15,
            "gold_candidates": [],
            "vetoed_samples": [
                {
                    "symbol": "600487.SH",
                    "limit_up_time": "14:42:00",  # 雷区 1 尾盘偷袭
                    "amp_pct": 5.0,
                    "turnover_yi": 6.2,
                }
            ],
        }
        (cfg.data_store_dir / "limit_up_radar_latest.json").write_text(
            json.dumps(radar_payload, ensure_ascii=False),
            encoding="utf-8",
        )

        dash_relay = _make_dashboard(rating="强烈看多", entry_mode="limit_up_relay", ref_close=20.0)
        llm = _FixedDashboardLLM(dash_relay)
        news = NewsAggregator(cache=DailyLocalCache(cfg.cache_dir))

        # A1. pipeline 同日匹配（2026-12-01 == trade_date）-> 自动补齐特征并触发 GATE_LIMIT_UP_TRAP_VETO
        rep_match = run_ai_decision_pipeline(
            candidates=[_make_clean_candidate(symbol="600487.SH", latest_date="2026-12-01")],
            settings=cfg,
            config=AIPipelineConfig(as_of_date="2026-12-01", offline=True, save_to_db=False),
            llm_client=llm,
            news_aggregator=news,
        )
        d_match = rep_match["decisions"][0]
        assert d_match["ump_verdict"]["status"] == "veto"
        assert any(h["rule_code"] == "GATE_LIMIT_UP_TRAP_VETO" for h in d_match["ump_verdict"]["hits"])
        assert d_match["dashboard"]["t1_plan"]["entry_mode"] == "watch_only"

        # A2. pipeline 历史日期不匹配（2026-11-25 != 2026-12-01）-> 零未来函数，严禁读取雷达，放行 pass
        rep_hist = run_ai_decision_pipeline(
            candidates=[_make_clean_candidate(symbol="600487.SH", latest_date="2026-11-25")],
            settings=cfg,
            config=AIPipelineConfig(as_of_date="2026-11-25", offline=True, save_to_db=False),
            llm_client=llm,
            news_aggregator=news,
        )
        d_hist = rep_hist["decisions"][0]
        assert d_hist["ump_verdict"]["status"] == "pass"

        # B. bridge import 同理验证日期匹配与历史隔离
        pack_path = cfg.data_store_dir / "pending_ai_pack.json"
        pack_path.write_text(
            json.dumps(
                {
                    "as_of_date": "2026-12-01",
                    "items": [_make_clean_candidate(symbol="600487.SH", latest_date="2026-12-01")],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        dec_match_file = cfg.data_store_dir / "dec_match.json"
        dec_match_file.write_text(
            json.dumps(
                {
                    "as_of_date": "2026-12-01",
                    "decisions": [{"symbol": "600487.SH", "dashboard": dash_relay.model_dump()}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res_bridge_match = import_antigravity_decisions(
            input_path=dec_match_file,
            pack_path=pack_path,
            settings=cfg,
            offline=True,
            run_backtest=False,
            sync_ai_decisions_json=False,
        )
        assert res_bridge_match["ump_summary"]["veto"] == 1

        # 历史日期导入：严禁偷看 2026-12-01 雷达
        dec_hist_file = cfg.data_store_dir / "dec_hist.json"
        dec_hist_file.write_text(
            json.dumps(
                {
                    "as_of_date": "2026-11-25",
                    "decisions": [
                        {
                            "symbol": "600487.SH",
                            "as_of_date": "2026-11-25",
                            "ref_close_price": 20.0,
                            "dashboard": dash_relay.model_dump(),
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        res_bridge_hist = import_antigravity_decisions(
            input_path=dec_hist_file,
            pack_path=pack_path,
            settings=cfg,
            offline=True,
            run_backtest=False,
            sync_ai_decisions_json=False,
        )
        assert res_bridge_hist["ump_summary"]["pass"] == 1


# =====================================================================
# 6. src/web/service.py 薄门面瘦身与全量方法存在性验收
# =====================================================================
class TestServiceFacadeDecomposition:
    """验证 src/web/service.py 瘦身至 <= 450 行、全量 37 方法完整与模块级测试注入符号兼容。"""

    def test_service_py_line_limit_exports_and_all_37_methods(self, tmp_path: Path) -> None:
        service_file = PROJECT_ROOT / "src" / "web" / "service.py"
        src_text = service_file.read_text(encoding="utf-8")
        line_count = len(src_text.splitlines())
        assert line_count <= 450, f"src/web/service.py 行数超限：{line_count} > 450"

        # 校验模块顶层测试注入兼容符号全部存在
        for export_name in (
            "BROAD_INDEX_BENCHMARKS",
            "import_antigravity_decisions",
            "evaluate_recommendations",
            "export_czsc_chart_html",
            "DashboardService",
        ):
            assert hasattr(service_mod, export_name), f"src.web.service 缺失顶层导出符号: {export_name}"

        expected_37_methods = {
            "__init__",
            "_build_fuyao_client",
            "_build_router",
            "_build_adata_client",
            "_read_json_if_exists",
            "_load_top_candidates_file",
            "_load_ai_decisions_file",
            "_load_market_regime_cache",
            "_load_pending_ai_pack_file",
            "_get_bridge_status",
            "_list_available_dates",
            "_get_recent_trading_days",
            "_find_cached_chart",
            "get_overview",
            "get_daily_candidates",
            "ensure_stock_chart",
            "render_custom_stock_chart",
            "get_stock_detail",
            "run_stock_checkup",
            "refresh_market_regime",
            "cleanup_history",
            "_update_job",
            "get_job",
            "list_jobs",
            "start_batch_job",
            "get_portfolio",
            "record_portfolio_trade",
            "get_trade_log",
            "get_pending_ai_pack",
            "import_bridge_decisions",
            "start_ai_pipeline_job",
            "get_backtest_report",
            "get_backtest_summary",
            "get_backtest_records",
            "_limit_up_radar_path",
            "get_limit_up_radar",
            "scan_limit_up_radar",
        }
        tree = ast.parse(src_text)
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DashboardService")
        defined_methods = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        assert expected_37_methods.issubset(defined_methods)

        # 校验可独立隔离实例化且基础查询可用
        cfg = _make_isolated_settings(tmp_path)
        svc = DashboardService(settings=cfg)
        for m_name in expected_37_methods:
            assert callable(getattr(svc, m_name))
        assert svc.get_overview()["storage_summary"]["total_rows"] == 0
        assert svc.get_limit_up_radar()["has_data"] is False
