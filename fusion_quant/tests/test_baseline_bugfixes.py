"""Phase 0a 融合前母体排雷回归测试套件（100% 离线隔离，零外网请求）。"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pandas as pd
import pytest

from src.ai_agent.schemas import DecisionDashboardOutput, UMPRuleHit, UMPVerdict
from src.ai_agent.ump import reconcile_t1_plan_with_ump
from src.backtest.benchmark import BenchmarkStore
from src.config import AppSettings, get_settings
from src.data.providers import baostock_provider
from src.data.providers.baostock_provider import BaostockProvider
from src.data.storage import ParquetDuckDBStore
from src.web import portfolio as portfolio_mod
from src.web.portfolio import record_trade
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

> **最新同步时点**：`2026-11-30 17:55`

---

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **100,000.00** | `100.0%` | 测试用基准资金 |
| **可用资金（含逆回购本金）** | **100,000.00** | **`100.0%`** | 全部现金可用 |
| **持仓总市值** | **0.00** | **`0.0%`** | **当前空仓** |
| **已实现/参考累计盈亏** | **0.00** | **`0.00%`** | 初始值 |

---

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 全部资金处于可用状态 |

---

## 三、2 万元主板单票满仓激进进攻纪律

- 严守止损与摩擦成本核算。
"""

SAMPLE_TRADE_LOG_MD = """# A 股交易日志

---

## 2026-11-27（历史基线）
- 保持空仓等待。
"""


def _make_dashboard(
    *,
    rating: str = "观望",
    entry_mode: str = "watch_only",
    ref_close: float = 50.0,
    hard_stop: float | None = None,
    trigger_condition: str = "等待缩量回踩 MA5 企稳信号，当前保持空仓。",
    invalid_condition: str = "若跌破 20 日均线则彻底取消跟踪。",
) -> DecisionDashboardOutput:
    """构造通过 Pydantic 强校验的测试用决策仪表盘对象。"""
    stop_px = round(ref_close * 0.95, 2) if hard_stop is None else hard_stop
    is_watch = entry_mode == "watch_only"
    return DecisionDashboardOutput.model_validate(
        {
            "core_conclusion": "测试决策仪表盘核心结论。",
            "rating": rating,
            "ai_score": 68.0,
            "catalysts": ["测试催化事件"],
            "risk_alerts": ["测试风险警示"],
            "key_levels": {
                "support_price": round(ref_close * 0.96, 2),
                "resistance_price": round(ref_close * 1.10, 2),
                "stop_loss_price": stop_px,
            },
            "t1_plan": {
                "entry_mode": entry_mode,
                "position_ratio": 0.0 if is_watch else 1.0,
                "planned_shares": 0 if is_watch else 300,
                "capital_utilization_pct": 0.0 if is_watch else 0.75,
                "trigger_condition": trigger_condition,
                "invalid_condition": invalid_condition,
                "hard_stop_price": stop_px,
                "trailing_stop_rule": "阶段一 -5% 硬止损；阶段二 MA10 生命线。",
                "time_stop_days": 3,
            },
            "action_checklist": [
                {"item": "仓位校验", "status": "pass", "detail": "符合单票满仓约束"},
                {"item": "风控校验", "status": "pass", "detail": "未触发高危接盘陷阱"},
            ],
            "news_digest": "测试新闻摘要无异常。",
        }
    )


def _make_isolated_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    """构造完全隔离的测试配置，禁用本地 .env 读取且绝不触碰真实实盘档案。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf_path = tmp_path / "portfolio.md"
    tl_path = tmp_path / "trade_log.md"
    pf_path.write_text(SAMPLE_PORTFOLIO_MD, encoding="utf-8")
    tl_path.write_text(SAMPLE_TRADE_LOG_MD, encoding="utf-8")
    return AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf_path,
        trade_log_md_path=tl_path,
        **overrides,
    )


class TestAppJsRealtimeSnapshotFix:
    """回归测试 1：单股实时盘口字段名对齐与 0 值渲染保护。"""

    def test_app_js_uses_standard_fuyao_snapshot_keys_and_valid_syntax(self) -> None:
        static_dir = PROJECT_ROOT / "src" / "web" / "static"
        js_files = [static_dir / "app.js"] + sorted((static_dir / "js").glob("*.js"))
        text = "\n".join(f.read_text(encoding="utf-8") for f in js_files)

        assert "snap.open_price" in text
        assert "snap.high_price" in text
        assert "snap.low_price" in text
        assert "snap.turnover" in text
        # 确认旧失配写法已彻底清除
        assert not re.search(r"fmtNum\(snap\.(open|high|low),", text)
        assert "snap.amount ?" not in text

        node_bin = shutil.which("node")
        assert node_bin is not None, "预期本机已安装 Node.js 以校验前端语法"
        for js_file in js_files:
            chk = subprocess.run(
                [node_bin, "--input-type=module", "--check"],
                input=js_file.read_text(encoding="utf-8"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert chk.returncode == 0, f"node --input-type=module --check 失败 ({js_file.name}): {chk.stderr}"

        # 在 Node 中直接验证新字段优先、旧字段兜底、0 值不误判为 '-' 以及空串/NaN 显示 '-'
        probe_js = r"""
        function fmtNum(v, digits = 2) {
          if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
          return Number(v).toFixed(digits);
        }
        function fmtYuanCompact(v, signed = true) {
          if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
          const num = Number(v);
          const abs = Math.abs(num);
          const sign = signed ? (num > 0 ? "+" : num < 0 ? "-" : "") : num < 0 ? "-" : "";
          let body = abs >= 1e8 ? `${(abs / 1e8).toFixed(2)}亿` : abs >= 1e4 ? `${(abs / 1e4).toFixed(1)}万` : `${abs.toFixed(0)}元`;
          return `${sign}${body}`;
        }
        const pickSnapNum = (...vals) =>
          vals.find((v) => v !== null && v !== undefined && v !== "" && !Number.isNaN(Number(v)));

        // 标准字段含 0 值场景
        const s1 = { open_price: 0, high_price: 12.5, low_price: "", turnover: 0 };
        if (fmtNum(pickSnapNum(s1.open_price, s1.open), 2) !== "0.00") process.exit(11);
        if (fmtNum(pickSnapNum(s1.high_price, s1.high), 2) !== "12.50") process.exit(12);
        if (fmtNum(pickSnapNum(s1.low_price, s1.low), 2) !== "-") process.exit(13);
        if (fmtYuanCompact(pickSnapNum(s1.turnover, s1.amount), false) !== "0元") process.exit(14);

        // 旧字段兜底场景
        const s2 = { open: 10.2, high: 10.8, low: 9.9, amount: 250000000 };
        if (fmtNum(pickSnapNum(s2.open_price, s2.open), 2) !== "10.20") process.exit(15);
        if (fmtYuanCompact(pickSnapNum(s2.turnover, s2.amount), false) !== "2.50亿") process.exit(16);
        console.log("PROBE_OK");
        """
        res = subprocess.run([node_bin, "-e", probe_js], capture_output=True, text=True, check=False)
        assert res.returncode == 0 and "PROBE_OK" in res.stdout, res.stderr


class TestUmpReconcilePassPreserve:
    """回归测试 2：UMP 放行观望/回避单时不脏写 [UMP降级转观望]，且保留降级/否决与自相矛盾校直逻辑。"""

    def test_pass_watch_only_preserves_original_conditions(self) -> None:
        orig_trigger = "板块分化加剧，等待缩量回踩 10 日线后再行评估。"
        orig_invalid = "若放量阴包阳跌破启动低点则彻底放弃。"
        dash = _make_dashboard(
            rating="观望",
            entry_mode="watch_only",
            ref_close=50.0,
            hard_stop=47.5,
            trigger_condition=orig_trigger,
            invalid_condition=orig_invalid,
        )
        verdict = UMPVerdict(
            status="pass",
            original_rating="观望",
            final_rating="观望",
            hits=[],
            summary="UMP 短线陷阱审查通过：维持主 LLM 评级「观望」",
        )
        out = reconcile_t1_plan_with_ump(dash, verdict, ref_close=50.0)
        assert out.t1_plan.entry_mode == "watch_only"
        assert out.t1_plan.position_ratio == 0.0
        assert out.t1_plan.planned_shares == 0
        assert out.t1_plan.trigger_condition == orig_trigger
        assert out.t1_plan.invalid_condition == orig_invalid
        assert "[UMP降级转观望]" not in out.t1_plan.trigger_condition

    def test_pass_avoid_watch_only_tightens_stop_without_dirty_text(self) -> None:
        orig_trigger = "基本面承压，主动回避不参与。"
        orig_invalid = "季报拐点确认前维持回避。"
        # 故意给出偏松的止损价 49.0（高于 50 * 0.95 = 47.5），验证只校直止损价不改写文案
        dash = _make_dashboard(
            rating="回避",
            entry_mode="watch_only",
            ref_close=50.0,
            hard_stop=49.0,
            trigger_condition=orig_trigger,
            invalid_condition=orig_invalid,
        )
        verdict = UMPVerdict(
            status="pass",
            original_rating="回避",
            final_rating="回避",
            hits=[],
            summary="UMP 短线陷阱审查通过：维持主 LLM 评级「回避」",
        )
        out = reconcile_t1_plan_with_ump(dash, verdict, ref_close=50.0)
        assert out.t1_plan.hard_stop_price == pytest.approx(47.5)
        assert out.key_levels.stop_loss_price == pytest.approx(47.5)
        assert out.t1_plan.trigger_condition == orig_trigger
        assert out.t1_plan.invalid_condition == orig_invalid
        assert "[UMP降级转观望]" not in out.t1_plan.trigger_condition

    def test_pass_contradictory_watch_with_attack_plan_uses_neutral_reconcile(self) -> None:
        orig_trigger = "高开 2% 突破买入"
        orig_invalid = "低开 -2% 取消"
        dash = _make_dashboard(
            rating="观望",
            entry_mode="breakout_follow",
            ref_close=50.0,
            trigger_condition=orig_trigger,
            invalid_condition=orig_invalid,
        )
        verdict = UMPVerdict(
            status="pass",
            original_rating="观望",
            final_rating="观望",
            hits=[],
            summary="审查通过",
        )
        out = reconcile_t1_plan_with_ump(dash, verdict, ref_close=50.0)
        assert out.t1_plan.entry_mode == "watch_only"
        assert out.t1_plan.position_ratio == 0.0
        assert out.t1_plan.planned_shares == 0
        assert out.t1_plan.capital_utilization_pct == 0.0
        assert out.t1_plan.trigger_condition.startswith("[评级计划校直]")
        assert "[UMP降级转观望]" not in out.t1_plan.trigger_condition
        assert out.t1_plan.invalid_condition == orig_invalid

    def test_downgrade_and_veto_still_rewrite_plan(self) -> None:
        dash = _make_dashboard(rating="谨慎看多", entry_mode="breakout_follow", ref_close=50.0)
        hit = UMPRuleHit(
            rule_code="TRAP_HIGH_TURNOVER_STAGNATION",
            rule_name="天量换手滞涨警示",
            action="downgrade",
            reason="测试降级命中",
        )
        v_down = UMPVerdict(
            status="downgrade",
            original_rating="谨慎看多",
            final_rating="观望",
            hits=[hit],
            summary="降级为观望",
        )
        out_down = reconcile_t1_plan_with_ump(dash, v_down, ref_close=50.0)
        assert out_down.t1_plan.entry_mode == "watch_only"
        assert out_down.t1_plan.trigger_condition.startswith("[UMP降级转观望]")

        v_veto = UMPVerdict(
            status="veto",
            original_rating="谨慎看多",
            final_rating="回避",
            hits=[
                UMPRuleHit(
                    rule_code="GATE_MARKET_REGIME_WEAK",
                    rule_name="大盘红灯弱市空仓总闸门",
                    action="veto",
                    reason="测试红灯否决",
                )
            ],
            summary="否决为回避",
        )
        out_veto = reconcile_t1_plan_with_ump(dash, v_veto, ref_close=50.0)
        assert out_veto.t1_plan.entry_mode == "watch_only"
        assert out_veto.t1_plan.trigger_condition.startswith("[UMP一票否决转空仓]")


class TestBridgeImportChartRefresh:
    """回归测试 3：Bridge 导入后按 decisions_preview 真实触发复盘图重建。"""

    def test_import_bridge_decisions_refreshes_charts_using_decisions_preview(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = _make_isolated_settings(tmp_path)
        svc = DashboardService(settings=cfg)

        def _fake_import(**kwargs: Any) -> Dict[str, Any]:
            # 刻意仅返回 bridge.py 真实键名 decisions_preview（不包含 decisions）
            return {
                "status": "ok",
                "imported_count": 2,
                "decisions_preview": [
                    {"symbol": "600487.SH", "as_of_date": "2026-12-01"},
                    {"symbol": "002156.SZ", "as_of_date": "2026-12-01"},
                ],
            }

        rebuilt: List[Dict[str, Any]] = []

        def _fake_ensure_chart(symbol: str, as_of_date: str | None = None, force_rebuild: bool = False, **kw: Any) -> Path:
            rebuilt.append({"symbol": symbol, "as_of_date": as_of_date, "force_rebuild": force_rebuild})
            return tmp_path / f"{symbol}.html"

        monkeypatch.setattr("src.web.service.import_antigravity_decisions", _fake_import)
        monkeypatch.setattr(svc, "ensure_stock_chart", _fake_ensure_chart)

        res = svc.import_bridge_decisions(decisions_payload={"decisions": []}, run_backtest=False)
        assert res["imported_count"] == 2
        assert rebuilt == [
            {"symbol": "600487.SH", "as_of_date": "2026-12-01", "force_rebuild": True},
            {"symbol": "002156.SZ", "as_of_date": "2026-12-01", "force_rebuild": True},
        ]

        # 同时验证旧键 decisions 兜底仍然生效
        rebuilt.clear()

        def _fake_import_legacy(**kwargs: Any) -> Dict[str, Any]:
            return {
                "status": "ok",
                "imported_count": 1,
                "decisions": [{"symbol": "600522.SH", "as_of_date": "2026-12-01"}],
            }

        monkeypatch.setattr("src.web.service.import_antigravity_decisions", _fake_import_legacy)
        svc.import_bridge_decisions(decisions_payload={"decisions": []}, run_backtest=False)
        assert rebuilt == [
            {"symbol": "600522.SH", "as_of_date": "2026-12-01", "force_rebuild": True},
        ]


class TestPortfolioFeeSingleSource:
    """回归测试 4：实盘记账费率移除硬编码，统一读取 config.py 费率真相源。"""

    def test_record_trade_follows_config_commission_rate_and_env_override(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 确认顶部旧硬编码常量已彻底删除
        assert not hasattr(portfolio_mod, "DEFAULT_COMMISSION_RATE")
        assert not hasattr(portfolio_mod, "DEFAULT_MIN_COMMISSION")
        assert not hasattr(portfolio_mod, "DEFAULT_STAMP_DUTY_SELL")
        assert not hasattr(portfolio_mod, "DEFAULT_TRANSFER_FEE_RATE")

        # 1. 使用默认 AppSettings（万 2.5），成交额 50,000 元应收取 12.50 元佣金（而非旧万 1.5 的 7.50 元）
        cfg_default = _make_isolated_settings(tmp_path / "case1")
        r_default = record_trade(
            side="buy",
            symbol="600487.SH",
            price=500.0,
            shares=100,
            trade_date="2026-12-01",
            settings=cfg_default,
        )
        assert r_default["trade"]["fees"]["commission"] == pytest.approx(12.50)
        assert r_default["trade"]["fees"]["transfer_fee"] == pytest.approx(0.50)

        # 2. 注入自定义费率配置（万 5），校验动态对齐
        cfg_custom = _make_isolated_settings(
            tmp_path / "case2",
            commission_rate=0.0005,
            min_commission=5.0,
            stamp_duty_rate=0.001,
            transfer_fee_rate=0.00002,
        )
        r_custom_buy = record_trade(
            side="buy",
            symbol="600487.SH",
            price=500.0,
            shares=100,
            trade_date="2026-12-01",
            settings=cfg_custom,
        )
        assert r_custom_buy["trade"]["fees"]["commission"] == pytest.approx(25.00)
        assert r_custom_buy["trade"]["fees"]["transfer_fee"] == pytest.approx(1.00)

        r_custom_sell = record_trade(
            side="sell",
            symbol="600487.SH",
            price=500.0,
            shares=100,
            trade_date="2026-12-02",
            settings=cfg_custom,
        )
        assert r_custom_sell["trade"]["fees"]["commission"] == pytest.approx(25.00)
        assert r_custom_sell["trade"]["fees"]["stamp_duty"] == pytest.approx(50.00)

        # 3. 验证环境变量 COMMISSION_RATE 通过 get_settings() 生效（不触碰真实档案路径）
        case3_dir = tmp_path / "case3"
        case3_pf = case3_dir / "portfolio.md"
        case3_tl = case3_dir / "trade_log.md"
        case3_dir.mkdir(parents=True, exist_ok=True)
        case3_pf.write_text(SAMPLE_PORTFOLIO_MD, encoding="utf-8")
        case3_tl.write_text(SAMPLE_TRADE_LOG_MD, encoding="utf-8")

        monkeypatch.setenv("COMMISSION_RATE", "0.0004")
        monkeypatch.setenv("DATA_STORE_DIR", str(case3_dir / "data_store"))
        monkeypatch.setenv("PORTFOLIO_MD_PATH", str(case3_pf))
        monkeypatch.setenv("TRADE_LOG_MD_PATH", str(case3_tl))
        get_settings.cache_clear()
        try:
            r_env = record_trade(
                side="buy",
                symbol="600487.SH",
                price=500.0,
                shares=100,
                trade_date="2026-12-01",
            )
            assert r_env["trade"]["fees"]["commission"] == pytest.approx(20.00)
        finally:
            get_settings.cache_clear()

        # 4. 显式传入单次覆盖费率时仍向后兼容
        cfg_override = _make_isolated_settings(tmp_path / "case4")
        r_override = record_trade(
            side="buy",
            symbol="600487.SH",
            price=500.0,
            shares=100,
            trade_date="2026-12-01",
            settings=cfg_override,
            commission_rate=0.0006,
        )
        assert r_override["trade"]["fees"]["commission"] == pytest.approx(30.00)


class TestBaostockSharedSession:
    """回归测试 5：BenchmarkStore 与 BaostockProvider 共享会话，无死锁、状态一致、断线自动重登。"""

    def test_shared_session_no_deadlock_and_auto_relogin(self, tmp_path: Path) -> None:
        class _FakeRS:
            def __init__(self, rows: List[List[str]], fields: List[str], error_code: str = "0", error_msg: str = "ok") -> None:
                self._rows = rows
                self._idx = -1
                self.fields = fields
                self.error_code = error_code
                self.error_msg = error_msg

            def next(self) -> bool:
                self._idx += 1
                return self._idx < len(self._rows)

            def get_row_data(self) -> List[str]:
                return self._rows[self._idx]

        class _FakeBS:
            def __init__(self) -> None:
                self.login_calls = 0
                self.logout_calls = 0
                self.fail_next_query = False

            def login(self) -> Any:
                self.login_calls += 1
                return SimpleNamespace(error_code="0", error_msg="success")

            def logout(self) -> Any:
                self.logout_calls += 1
                return SimpleNamespace(error_code="0", error_msg="success")

            def query_history_k_data_plus(self, code: str, fields: str, **kwargs: Any) -> Any:
                if self.fail_next_query:
                    self.fail_next_query = False
                    return _FakeRS([], [], error_code="10001001", error_msg="session expired")
                if "turn" in fields:
                    return _FakeRS(
                        [["2026-10-12", "10.0", "10.5", "9.9", "10.2", "100000", "1020000", "2.1"]],
                        ["date", "open", "high", "low", "close", "volume", "amount", "turn"],
                    )
                return _FakeRS(
                    [["2026-10-12", "3900.0", "3950.0", "3880.0", "3920.0", "1000000", "500000000"]],
                    ["date", "open", "high", "low", "close", "volume", "amount"],
                )

        baostock_provider._BAOSTOCK_LOGGED_IN = False
        fake_bs = _FakeBS()
        provider = BaostockProvider(min_interval_sec=0.0, bs_module=fake_bs)
        bench = BenchmarkStore(benchmarks_dir=tmp_path / "benchmarks", min_interval_sec=0.0, bs_module=fake_bs)
        errors: List[BaseException] = []

        def _worker() -> None:
            try:
                # 1. Provider 首次登录
                df_stock = provider.fetch_daily_bars("600487.SH", "2026-10-01", "2026-10-15")
                assert len(df_stock) == 1
                assert baostock_provider._BAOSTOCK_LOGGED_IN is True
                assert fake_bs.login_calls == 1
                assert fake_bs.logout_calls == 0

                # 2. Benchmark 复用已登录会话（不得登出、不得重登、不得死锁）
                df_idx = bench._fetch_from_baostock("000300.SH", "2026-10-01", "2026-10-15")
                assert len(df_idx) == 1
                assert baostock_provider._BAOSTOCK_LOGGED_IN is True
                assert fake_bs.login_calls == 1
                assert fake_bs.logout_calls == 0

                # 3. 模拟会话失效，验证 Benchmark 自动 force_relogin 重试恢复
                fake_bs.fail_next_query = True
                df_idx2 = bench._fetch_from_baostock("000300.SH", "2026-10-01", "2026-10-15")
                assert len(df_idx2) == 1
                assert baostock_provider._BAOSTOCK_LOGGED_IN is True
                assert fake_bs.logout_calls == 1
                assert fake_bs.login_calls == 2

                # 4. 统一由 provider.close() 安全登出并复位状态
                provider.close()
                assert baostock_provider._BAOSTOCK_LOGGED_IN is False
                assert fake_bs.logout_calls == 2
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        try:
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive(), "Baostock 共享会话发生死锁（超过 5 秒未退出）"
            assert not errors, f"工作线程执行失败: {errors[0]!r}"
        finally:
            baostock_provider._BAOSTOCK_LOGGED_IN = False


class TestDuckDbUnionByNameAndTrendEnv:
    """回归测试 6 & 7：跨列数分区 DuckDB union_by_name 兼容 + 7 个 TREND_* 环境变量透传。"""

    def test_mixed_9col_and_8col_parquet_partitions_query_cleanly(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        bars_dir = cfg.daily_bars_dir
        (bars_dir / "year=2025").mkdir(parents=True, exist_ok=True)
        (bars_dir / "year=2026").mkdir(parents=True, exist_ok=True)

        # 刻意让 9 列分区（含 turnover_rate）排在前、8 列旧分区排在后——不带 union_by_name=true 必报错
        df_9col = pd.DataFrame(
            {
                "symbol": ["600487.SH"],
                "dt": pd.to_datetime(["2025-12-30"]),
                "open": [20.0],
                "high": [21.0],
                "low": [19.8],
                "close": [20.5],
                "volume": [1000000.0],
                "amount": [20500000.0],
                "turnover_rate": [3.5],
            }
        )
        df_8col = pd.DataFrame(
            {
                "symbol": ["600487.SH"],
                "dt": pd.to_datetime(["2026-01-05"]),
                "open": [20.6],
                "high": [21.5],
                "low": [20.2],
                "close": [21.2],
                "volume": [1200000.0],
                "amount": [25440000.0],
            }
        )
        df_9col.to_parquet(bars_dir / "year=2025" / "data.parquet", index=False)
        df_8col.to_parquet(bars_dir / "year=2026" / "data.parquet", index=False)

        store = ParquetDuckDBStore(bars_dir)
        latest = store.get_latest_dates()
        assert latest == {"600487.SH": "2026-01-05"}

        summary = store.get_storage_summary()
        assert summary["total_rows"] == 2
        assert summary["symbol_count"] == 1
        assert summary["min_date"] == "2025-12-30"
        assert summary["max_date"] == "2026-01-05"

        svc = DashboardService(settings=cfg)
        recent_days = svc._get_recent_trading_days(limit=10)
        assert recent_days == ["2026-01-05", "2025-12-30"]

    def test_seven_trend_env_vars_override_small_cap_risk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 先验证未设置环境变量时的默认值保持不变
        env_keys = [
            "TREND_PHASE2_ACTIVATE_PCT",
            "TREND_PHASE2_PROFIT_FLOOR_PCT",
            "TREND_TRAIL_DD_PCT",
            "TREND_SUPER_ACTIVATE_PCT",
            "TREND_SUPER_TRAIL_DD_PCT",
            "TREND_MA_EXIT_WINDOW",
            "TREND_MAX_HOLD_DAYS",
        ]
        for k in env_keys:
            monkeypatch.delenv(k, raising=False)

        default_risk = AppSettings(_env_file=None).small_cap_risk
        assert default_risk.trend_phase2_activate_pct == pytest.approx(0.15)
        assert default_risk.trend_phase2_profit_floor_pct == pytest.approx(0.05)
        assert default_risk.trend_trail_dd_pct == pytest.approx(0.10)
        assert default_risk.trend_super_activate_pct == pytest.approx(0.40)
        assert default_risk.trend_super_trail_dd_pct == pytest.approx(0.08)
        assert default_risk.trend_ma_exit_window == 10
        assert default_risk.trend_max_hold_days == 40

        # 设置全部 7 个环境变量后验证强类型解析与透传
        monkeypatch.setenv("TREND_PHASE2_ACTIVATE_PCT", "0.18")
        monkeypatch.setenv("TREND_PHASE2_PROFIT_FLOOR_PCT", "0.07")
        monkeypatch.setenv("TREND_TRAIL_DD_PCT", "0.12")
        monkeypatch.setenv("TREND_SUPER_ACTIVATE_PCT", "0.45")
        monkeypatch.setenv("TREND_SUPER_TRAIL_DD_PCT", "0.09")
        monkeypatch.setenv("TREND_MA_EXIT_WINDOW", "12")
        monkeypatch.setenv("TREND_MAX_HOLD_DAYS", "50")

        override_risk = AppSettings(_env_file=None).small_cap_risk
        assert override_risk.trend_phase2_activate_pct == pytest.approx(0.18)
        assert override_risk.trend_phase2_profit_floor_pct == pytest.approx(0.07)
        assert override_risk.trend_trail_dd_pct == pytest.approx(0.12)
        assert override_risk.trend_super_activate_pct == pytest.approx(0.45)
        assert override_risk.trend_super_trail_dd_pct == pytest.approx(0.09)
        assert override_risk.trend_ma_exit_window == 12
        assert override_risk.trend_max_hold_days == 50
