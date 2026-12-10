"""P2 收官验收测试套件：双模盘后编排、数据门禁双源兜底、MIME 护盾、前端 ES Module 拆分与 P1 可视化契约（100% 离线隔离）。"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backtest.benchmark import BenchmarkStore
from src.config import AppSettings
from src.data.normalizer import normalize_kline_df
from src.data.providers.router import BatchFetchResult
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_wave_bars(
    symbol: str,
    dates: Sequence[str],
    base: float = 20.0,
    include_turnover: bool = True,
) -> pd.DataFrame:
    """构造满足主板强动量筛选条件的离线合成前复权日 K。"""
    n = len(dates)
    x = np.arange(n, dtype=np.float64)
    closes = np.maximum(6.0, base + np.sin(x * 0.25) * 1.0 + x * 0.22)
    if n >= 15:
        closes[-5] = closes[-6] * 1.075
    if n >= 92:
        closes[85] = closes[84] * 1.075
    opens = closes * 0.992
    highs = np.maximum(opens, closes) * 1.032
    lows = np.minimum(opens, closes) * 0.968
    vols = np.full(n, 1.8e7)
    amounts = vols * closes
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": list(dates),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amounts,
            "turnover_rate": np.full(n, 6.5),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


def _make_isolated_settings(tmp_path: Path, **overrides: Any) -> AppSettings:
    """构造 100% 离线隔离配置，严禁读 .env 且绝不触碰真实账本。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 离线测试空账本\n", encoding="utf-8")
    tl.write_text("# 离线测试空日志\n", encoding="utf-8")
    overrides.setdefault("llm_api_key", "")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        **overrides,
    )
    cfg.ensure_directories()
    return cfg


class _FakeOfflineRouter:
    """可控覆盖率与日历的纯离线桩行情路由器（用于测试数据门禁 PASS / BLOCKED 链路）。"""

    def __init__(
        self,
        stock_rows: List[Dict[str, str]],
        bars_by_sym: Dict[str, pd.DataFrame],
        cal_days: List[str],
        fail_symbols: set[str] | None = None,
    ) -> None:
        self._stock_rows = stock_rows
        self._bars_by_sym = bars_by_sym
        self._cal_days = cal_days
        self._fail_symbols = set(fail_symbols or set())
        self.providers: List[Any] = []

    def fetch_stock_list(self) -> pd.DataFrame:
        return pd.DataFrame(self._stock_rows)

    def fetch_trade_calendar(self, start_date: str, end_date: str) -> List[str]:
        return [d for d in self._cal_days if start_date <= d <= end_date]

    def fetch_daily_bars_batch(
        self,
        symbol_date_ranges: Mapping[str, Tuple[str, str]],
        adjust: str = "qfq",
        max_workers: int | None = None,
    ) -> BatchFetchResult:
        frames: List[pd.DataFrame] = []
        provider_used: Dict[str, str] = {}
        errors: Dict[str, str] = {}
        for sym, (s_dt, e_dt) in symbol_date_ranges.items():
            if sym in self._fail_symbols or sym not in self._bars_by_sym:
                errors[sym] = "simulated_offline_fetch_failure"
                continue
            df = self._bars_by_sym[sym]
            dt_str = df["dt"].dt.strftime("%Y-%m-%d")
            sub = df.loc[(dt_str >= s_dt) & (dt_str <= e_dt)].copy()
            if not sub.empty:
                frames.append(sub)
                provider_used[sym] = "fake_offline"
            else:
                errors[sym] = "empty_range"
        merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        return BatchFetchResult(
            dataframe=merged,
            provider_used=provider_used,
            provider_counts={"fake_offline": len(provider_used)} if provider_used else {},
            fallback_events=[],
            errors=errors,
        )

    def close(self) -> None:
        return None


def _poll_job_until_done(client: TestClient, job_id: str, timeout_sec: float = 15.0) -> Dict[str, Any]:
    """轮询后台任务直至进入 completed / blocked / failed 终态。"""
    deadline = time.monotonic() + timeout_sec
    last_job: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/actions/jobs/{job_id}")
        assert resp.status_code == 200
        last_job = resp.json()
        if last_job.get("status") in ("completed", "blocked", "failed"):
            return last_job
        time.sleep(0.05)
    raise AssertionError(f"后台任务 {job_id} 超时未结束，最新状态：{last_job}")


class _StubNewsAggregator:
    """离线空新闻桩对象，杜绝任何外部资讯请求。"""

    def fetch_stock_news(self, **kwargs: Any) -> Any:
        from src.ai_agent.schemas import NewsBundle

        return NewsBundle(
            symbol=str(kwargs.get("symbol") or ""),
            as_of_date=str(kwargs.get("as_of_date") or ""),
            status="empty",
            items=[],
            note="offline_test_stub",
        )


class _StubAdataClient:
    """离线空扫雷与板块桩对象，避免触发外部网络访问。"""

    def get_mine_clearance_summary(self, symbol: str) -> Dict[str, Any]:
        return {
            "symbol": symbol,
            "status": "ok",
            "score": 92.0,
            "risk_count": 0,
            "has_high_risk": False,
            "severe_hits": [],
            "risk_items": [],
        }

    def get_hot_concepts(self, top_n: int = 15) -> List[Dict[str, Any]]:
        return []

    def get_hot_stocks_rankings(self) -> Dict[str, Any]:
        return {"hot_stocks": [], "skyrocket_stocks": []}

    def get_concept_constituents(self, concept_code: str) -> List[str]:
        return []

    def get_capital_flow_3d(self, symbol: str) -> Dict[str, Any]:
        return {"main_net_inflow_3d": 0.0, "daily_3d": []}


# =====================================================================
# 场景 1：POST /api/actions/run-postmarket 模式 B 全链路
# =====================================================================
class TestPostmarketModeBAndDataGate:
    """验证模式 B 全链路、last_sync_gate.json 落盘、overview.data_gate 与打板失败降级。"""

    def test_postmarket_mode_b_full_pipeline_and_data_gate_pass(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = _make_isolated_settings(tmp_path, sync_min_completeness_ratio=0.90)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-07-01", periods=100)]
        latest_dt = dates[-1]
        syms = ["600487.SH", "002156.SZ", "600522.SH"]
        bars_map = {s: _make_wave_bars(s, dates, base=22.0 + i * 5.0) for i, s in enumerate(syms)}
        stock_rows = [{"symbol": s, "name": f"主线测试{i}"} for i, s in enumerate(syms)]
        router = _FakeOfflineRouter(stock_rows=stock_rows, bars_by_sym=bars_map, cal_days=dates)

        # 预置大盘基准缓存，确保离线大盘水位可读
        b_store = BenchmarkStore(cfg.benchmarks_dir)
        for idx_sym in ("000300.SH", "000001.SH", "399001.SZ"):
            b_store.save_bars(_make_wave_bars(idx_sym, dates, base=3800.0, include_turnover=False), symbol=idx_sym)

        svc = DashboardService(
            settings=cfg,
            router=router,  # type: ignore[arg-type]
            adata_client=_StubAdataClient(),  # type: ignore[arg-type]
            news_aggregator=_StubNewsAggregator(),  # type: ignore[arg-type]
        )

        # 模拟 Step 2B 在线刷新返回有效绿灯，Step 2C 打板扫描正常返回
        monkeypatch.setattr(
            svc,
            "refresh_market_regime",
            lambda offline=False: {
                "status": "ok",
                "level": "strong",
                "color": "green",
                "label": "强趋势进攻期",
                "above_ma20_count": 4,
                "valid_indices": 5,
                "position_cap": "单票满仓",
                "as_of_date": latest_dt,
                "indices": [],
            },
        )
        lu_called: List[str | None] = []

        def _fake_scan_lu(trade_date: str | None = None, **kw: Any) -> Dict[str, Any]:
            lu_called.append(trade_date)
            return {
                "status": "ok",
                "trade_date": trade_date or latest_dt,
                "gold_count": 1,
                "vetoed_count": 2,
                "saved_signals_count": 3,
            }

        monkeypatch.setattr(svc, "scan_limit_up_radar", _fake_scan_lu)
        # 避免 run_screening_funnel 内部在未注入 adata 时发外网
        monkeypatch.setattr("src.czsc_engine.funnel.ADataClient", lambda *a, **kw: _StubAdataClient())

        client = TestClient(create_app(settings=cfg, service=svc))
        resp = client.post(
            "/api/actions/run-postmarket",
            json={
                "mode": "bridge_export",
                "universe": "all",
                "top_n": 5,
                "ai_top": 2,
                "export_charts": 1,
                "skip_sync": False,
                "offline": False,
                "as_of_date": latest_dt,
                "scan_limit_up": True,
                "ignore_data_gate": False,
            },
        )
        assert resp.status_code == 200
        job = _poll_job_until_done(client, resp.json()["job_id"])
        assert job["status"] == "completed", job
        assert job["finished_at"] is not None
        res = job["result"]
        assert res["mode"] == "bridge_export"
        assert res["data_gate_status"] == "PASS"
        assert lu_called == [latest_dt]
        assert res["step2c_limit_up_radar"]["status"] == "ok"
        prompt = res["antigravity_prompt"]
        assert isinstance(prompt, str) and "pending_ai_pack.json" in prompt and "antigravity_decisions.json" in prompt
        assert (cfg.data_store_dir / "pending_ai_pack.json").exists()

        # 校验 last_sync_gate.json 落盘与 GET /api/overview 返回 data_gate
        gate_file = cfg.data_store_dir / "last_sync_gate.json"
        assert gate_file.exists()
        gate_json = json.loads(gate_file.read_text(encoding="utf-8"))
        assert gate_json["data_gate_status"] == "PASS"
        assert gate_json["latest_coverage_ratio"] == pytest.approx(1.0)

        ov = client.get("/api/overview").json()
        assert "data_gate" in ov
        assert ov["data_gate"]["has_data"] is True
        assert ov["data_gate"]["data_gate_status"] == "PASS"


# =====================================================================
# 场景 2：数据门禁 BLOCKED 阻断 + ignore_data_gate=True 放行 + 双源兜底恢复
# =====================================================================
class TestDataGateBlockingAndDualSourceFallback:
    """验证覆盖率不足阻断、finished_at 非空、未跑漏斗、忽略门禁放行与 sync_logs 双源兜底。"""

    def test_blocked_then_ignore_gate_and_dual_source_recovery(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg = _make_isolated_settings(tmp_path, sync_min_completeness_ratio=0.90)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-07-01", periods=100)]
        latest_dt = dates[-1]
        syms = [f"60010{i}.SH" for i in range(5)]
        # 仅 1/5（20% < 90%）同步成功，其余 4 只拉取失败，必然触发全市场覆盖率 BLOCKED
        bars_map = {syms[0]: _make_wave_bars(syms[0], dates, base=25.0)}
        stock_rows = [{"symbol": s, "name": f"门禁测试{i}"} for i, s in enumerate(syms)]
        router = _FakeOfflineRouter(
            stock_rows=stock_rows,
            bars_by_sym=bars_map,
            cal_days=dates,
            fail_symbols=set(syms[1:]),
        )
        svc = DashboardService(
            settings=cfg,
            router=router,  # type: ignore[arg-type]
            adata_client=_StubAdataClient(),  # type: ignore[arg-type]
            news_aggregator=_StubNewsAggregator(),  # type: ignore[arg-type]
        )

        # 未同步前双源均空，应返回 UNKNOWN
        init_gate = svc._ctx.get_last_data_gate()
        assert init_gate["has_data"] is False
        assert init_gate["data_gate_status"] == "UNKNOWN"

        # 记录漏斗是否被调用
        from src.web.services import batch_runner as br_mod

        orig_funnel = br_mod.run_screening_funnel
        funnel_calls: List[int] = []

        def _spy_funnel(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            funnel_calls.append(1)
            return orig_funnel(*args, **kwargs)

        monkeypatch.setattr(br_mod, "run_screening_funnel", _spy_funnel)
        monkeypatch.setattr("src.czsc_engine.funnel.ADataClient", lambda *a, **kw: _StubAdataClient())
        monkeypatch.setattr(svc, "scan_limit_up_radar", lambda **kw: {"status": "ok", "gold_count": 0, "vetoed_count": 0})

        client = TestClient(create_app(settings=cfg, service=svc))

        # 1. 默认 ignore_data_gate=False -> 必须 BLOCKED 阻断，且不跑漏斗
        r_blk = client.post(
            "/api/actions/run-postmarket",
            json={
                "mode": "bridge_export",
                "universe": "all",
                "as_of_date": latest_dt,
                "scan_limit_up": False,
                "ignore_data_gate": False,
            },
        )
        assert r_blk.status_code == 200
        job_blk = _poll_job_until_done(client, r_blk.json()["job_id"])
        assert job_blk["status"] == "blocked"
        assert job_blk["stage"] == "data_gate_blocked"
        assert job_blk["finished_at"] is not None
        assert job_blk["result"]["data_gate_status"] == "BLOCKED"
        assert len(funnel_calls) == 0
        assert not (cfg.data_store_dir / "pending_ai_pack.json").exists()

        # 2. 显式 ignore_data_gate=True -> 放行执行漏斗并产出待研判包
        r_pass = client.post(
            "/api/actions/run-postmarket",
            json={
                "mode": "bridge_export",
                "universe": "all",
                "as_of_date": latest_dt,
                "top_n": 5,
                "ai_top": 2,
                "export_charts": 0,
                "scan_limit_up": False,
                "ignore_data_gate": True,
            },
        )
        assert r_pass.status_code == 200
        job_pass = _poll_job_until_done(client, r_pass.json()["job_id"])
        assert job_pass["status"] == "completed", job_pass
        assert len(funnel_calls) == 1
        assert (cfg.data_store_dir / "pending_ai_pack.json").exists()

        # 3. 删掉 last_sync_gate.json 后验证从 SQLite sync_logs 双源兜底恢复 data_gate
        gate_file = cfg.data_store_dir / "last_sync_gate.json"
        assert gate_file.exists()
        gate_file.unlink()
        assert not gate_file.exists()

        ov_recovered = client.get("/api/overview").json()
        dg = ov_recovered["data_gate"]
        assert dg["has_data"] is True
        assert dg["source"] == "sync_logs"
        assert dg["data_gate_status"] == "BLOCKED"
        assert dg["latest_coverage_ratio"] == pytest.approx(0.2)

        # 4. 验证较新时间戳的 sync_logs（模拟 CLI run_daily.py 跑完）可覆盖陈旧的 last_sync_gate.json
        svc._ctx.save_last_data_gate(
            {
                "updated_at": "2020-01-01T15:00:00+08:00",
                "data_gate_status": "PASS",
                "latest_coverage_ratio": 0.99,
            }
        )
        dg_latest = svc._ctx.get_last_data_gate()
        assert dg_latest["source"] == "sync_logs"
        assert dg_latest["data_gate_status"] == "BLOCKED"


# =====================================================================
# 场景 3：模式 A 无 Key 返 400 + mock_llm=True 跑通 AI + 刷新图 + 回测
# =====================================================================
class TestPostmarketModeA:
    """验证模式 A 缺 Key 防护（HTTP 400）及 Mock 演练全闭环。"""

    def test_mode_a_requires_key_and_runs_mock_full_pipeline(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path, llm_api_key="")
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=120)]
        hist_date = dates[90]

        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        p_store.upsert_daily_bars(
            pd.concat(
                [
                    _make_wave_bars("600487.SH", dates, base=28.0),
                    _make_wave_bars("002156.SZ", dates, base=35.0),
                ],
                ignore_index=True,
            )
        )
        b_store = BenchmarkStore(cfg.benchmarks_dir)
        b_store.save_bars(_make_wave_bars("000300.SH", dates, base=4000.0, include_turnover=False), symbol="000300.SH")

        svc = DashboardService(
            settings=cfg,
            adata_client=_StubAdataClient(),  # type: ignore[arg-type]
            news_aggregator=_StubNewsAggregator(),  # type: ignore[arg-type]
        )
        client = TestClient(create_app(settings=cfg, service=svc))

        # 1. 无 LLM_API_KEY 且 mock_llm=False 直接返回 HTTP 400
        r_400 = client.post(
            "/api/actions/run-postmarket",
            json={"mode": "api_full", "mock_llm": False, "offline": True, "skip_sync": True},
        )
        assert r_400.status_code == 400
        assert "LLM_API_KEY" in r_400.json()["detail"]

        # 2. mock_llm=True 跑通 AI 研判 + 刷新离线缠论图 + 离线回测
        r_ok = client.post(
            "/api/actions/run-postmarket",
            json={
                "mode": "api_full",
                "mock_llm": True,
                "offline": True,
                "skip_sync": True,
                "scan_limit_up": False,
                "top_n": 5,
                "ai_top": 2,
                "export_charts": 1,
                "as_of_date": hist_date,
            },
        )
        assert r_ok.status_code == 200
        job = _poll_job_until_done(client, r_ok.json()["job_id"])
        assert job["status"] == "completed", job
        assert job["finished_at"] is not None
        res = job["result"]
        assert res["mode"] == "api_full"
        assert res["step3_ai"]["evaluated_count"] == 2
        assert res["step3_ai"]["saved_db_count"] == 2
        assert len(res["refreshed_charts"]) == 2
        for c_path in res["refreshed_charts"]:
            assert Path(c_path).exists()
        assert res["step3_backtest"]["recommendation_count"] == 2
        assert "portfolio_curve" in res["step3_backtest"]


# =====================================================================
# 场景 4：静态 JS 资源 MIME 响应头校验
# =====================================================================
class TestStaticJsMimeHeaders:
    """验证 Windows 下 /static/app.js 与 /static/js/core.js 的 Content-Type 必含 javascript。"""

    def test_es_module_static_files_return_javascript_mime(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        client = TestClient(create_app(settings=cfg))
        for url in ("/static/app.js", "/static/js/core.js"):
            resp = client.get(url)
            assert resp.status_code == 200
            ctype = resp.headers.get("content-type", "").lower()
            assert "javascript" in ctype, f"{url} 返回了非法 MIME: {ctype}"
            assert "no-cache" in resp.headers.get("cache-control", "").lower()
        idx_resp = client.get("/")
        assert idx_resp.status_code == 200
        assert "no-cache" in idx_resp.headers.get("cache-control", "").lower()


# =====================================================================
# 场景 5：前端拆分红线、无环 DAG、Node ESM 语法、DOM 挂载点与 P1 计算契约
# =====================================================================
class TestFrontendDecompositionAndP1Contracts:
    """校验行数红线、8 个子模块无环 DAG、语法全绿、DOM 保留/新增与 P1 可视化计算正确性。"""

    def test_line_limits_dag_syntax_dom_and_p1_contracts(self) -> None:
        # 1. service.py 行数红线 <= 450
        svc_lines = len((PROJECT_ROOT / "src" / "web" / "service.py").read_text(encoding="utf-8").splitlines())
        assert svc_lines <= 450, f"service.py 行数超红线: {svc_lines} > 450"

        # 2. app.js <= 200 且 9 个子模块均 <= 600
        static_dir = PROJECT_ROOT / "src" / "web" / "static"
        app_js = static_dir / "app.js"
        js_dir = static_dir / "js"
        expected_modules = [
            "backtest.js",
            "backtest_dual_track.js",
            "candidates.js",
            "core.js",
            "focus_plan.js",
            "limitup.js",
            "portfolio.js",
            "postmarket.js",
            "stock_detail.js",
            "system.js",
        ]
        actual_modules = sorted(p.name for p in js_dir.glob("*.js"))
        assert actual_modules == expected_modules

        app_lines = len(app_js.read_text(encoding="utf-8").splitlines())
        assert app_lines <= 200, f"app.js 行数超红线: {app_lines} > 200"

        all_js = [app_js] + [js_dir / name for name in expected_modules]
        node_bin = shutil.which("node")
        assert node_bin is not None, "预期本机已安装 Node.js"

        for js_file in all_js:
            src = js_file.read_text(encoding="utf-8")
            if js_file != app_js:
                ln = len(src.splitlines())
                assert ln <= 600, f"{js_file.name} 行数超红线: {ln} > 600"
            chk = subprocess.run(
                [node_bin, "--input-type=module", "--check"],
                input=src,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert chk.returncode == 0, f"{js_file.name} ESM 语法检查失败: {chk.stderr}"

        # 3. 静态 import 依赖图无环（DAG）校验
        import_re = re.compile(r"""from\s+["'](\.[^"']+\.js)["']""")
        graph: Dict[str, List[str]] = {}
        for js_file in all_js:
            rel_key = js_file.relative_to(static_dir).as_posix()
            deps: List[str] = []
            for m in import_re.finditer(js_file.read_text(encoding="utf-8")):
                target = (js_file.parent / m.group(1)).resolve().relative_to(static_dir.resolve()).as_posix()
                deps.append(target)
            graph[rel_key] = deps

        visited: Dict[str, int] = {}

        def _dfs(node: str) -> None:
            visited[node] = 1
            for nxt in graph.get(node, []):
                st = visited.get(nxt, 0)
                assert st != 1, f"检测到前端 ES Module 循环依赖: {node} -> {nxt}"
                if st == 0:
                    _dfs(nxt)
            visited[node] = 2

        for k in graph:
            if visited.get(k, 0) == 0:
                _dfs(k)

        # 4. index.html 保留全部既有 DOM ID + 新增挂载点 + ES Module 入口
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        for marker in (
            'type="module" src="/static/app.js"',
            'id="batch-config-drawer"',
            'id="ai-bridge-drawer"',
            'data-tab="limitup"',
            "2 万元主板小资金进攻雷达",
            'id="postmarket-workbench"',
            'id="daily-focus-section"',
            'id="data-gate-badge"',
            'id="bt-portfolio-curve-section"',
            'id="lu-backtest-section"',
        ):
            assert marker in html, f"index.html 缺失关键标记: {marker}"

        # 5. backtest.js 与 limitup.js 契约检查
        bt_src = (js_dir / "backtest.js").read_text(encoding="utf-8")
        assert "/api/backtest/report?" in bt_src
        assert "/api/backtest/summary?" not in bt_src
        assert "/api/backtest/records?" not in bt_src
        assert "portfolio_curve" in bt_src

        lu_src = (js_dir / "limitup.js").read_text(encoding="utf-8")
        assert "/api/limit-up/backtest" in lu_src
        assert "by_model" in lu_src
        assert "model_groups" in lu_src
        assert "vetoed_control_note" in lu_src
        assert "∞" in lu_src

        # 6. 用 Node 直接导入前端模块校验 P1/P2 契约（含统一日期轴、复权修复数与探测缓存重置）
        lu_url = (js_dir / "limitup.js").resolve().as_uri()
        bt_url = (js_dir / "backtest.js").resolve().as_uri()
        core_url = (js_dir / "core.js").resolve().as_uri()
        pm_url = (js_dir / "postmarket.js").resolve().as_uri()
        fp_url = (js_dir / "focus_plan.js").resolve().as_uri()
        probe = f"""
        const domMap = new Map();
        const mkEl = (id) => ({{
          id,
          innerHTML: "",
          textContent: "",
          title: "",
          className: "",
          style: {{}},
          value: "",
          checked: true,
          disabled: false,
          querySelectorAll: () => [],
          classList: {{ toggle: () => {{}} }},
        }});
        [
          "bt-curve-meta",
          "bt-curve-kpis",
          "bt-curve-svg-wrap",
          "data-gate-badge",
          "pm-step1-state",
          "pm-step2-state",
          "pm-step3-state",
          "pm-step-3",
          "btn-pm-copy-prompt",
          "btn-pm-bridge-step3",
          "pm-probe-status",
          "pm-api-key-hint",
          "daily-focus-section",
          "focus-meta",
          "focus-account-bar",
          "focus-macro-brief",
          "focus-holding-wrap",
          "focus-cards-grid",
          "btn-toggle-focus-eliminated",
          "focus-eliminated-list",
        ].forEach((k) => domMap.set(k, mkEl(k)));
        const tbodyStub = mkEl("tbody");
        globalThis.document = {{
          getElementById: (id) => domMap.get(id) || null,
          querySelector: (sel) => (sel === "#bt-curve-trades-table tbody" ? tbodyStub : null),
          querySelectorAll: () => [],
        }};

        import {{ computeModelPayoffRatio }} from "{lu_url}";
        import {{ renderPortfolioCurveSection }} from "{bt_url}";
        import {{ formatExitReason, renderDataGateBadge, state }} from "{core_url}";
        import {{ syncWorkbenchOverview }} from "{pm_url}";
        import {{ renderDailyFocusPlan }} from "{fp_url}";

        const details = [
          {{ status: "evaluated", horizon_days: 2, model_groups: ["M1+"], stock_return_pct: 6.0 }},
          {{ status: "evaluated", horizon_days: 2, model_groups: ["M1+"], stock_return_pct: 4.0 }},
          {{ status: "evaluated", horizon_days: 2, model_groups: ["M2"], stock_return_pct: 8.0 }},
          {{ status: "evaluated", horizon_days: 2, model_groups: ["M2"], stock_return_pct: -4.0 }},
          {{ status: "evaluated", horizon_days: 2, model_groups: ["VETOED_CONTROL"], stock_return_pct: -3.0 }},
        ];
        if (computeModelPayoffRatio(details, "M1+", 2).text !== "∞") process.exit(21);
        if (computeModelPayoffRatio(details, "M2", 2).text !== "2.00") process.exit(22);
        if (computeModelPayoffRatio(details, "VETOED_CONTROL", 2).text !== "0.00") process.exit(23);
        if (computeModelPayoffRatio(details, "M3", 2).text !== "-") process.exit(24);

        // 0 点占位校验
        renderPortfolioCurveSection({{
          initial_capital: 20000,
          short_horizon: 3,
          tracks: {{
            trend_ride: {{ equity_curve: [], trades: [] }},
            fixed_short: {{ equity_curve: [], trades: [] }},
          }},
        }});
        if (!domMap.get("bt-curve-svg-wrap").innerHTML.includes("暂无单槽位复利净值点")) process.exit(25);

        // 1 点补 20,000 起点且绝无 NaN 校验
        renderPortfolioCurveSection({{
          initial_capital: 20000,
          short_horizon: 3,
          tracks: {{
            trend_ride: {{
              final_equity: 21500,
              total_return_pct: 7.5,
              total_net_pnl: 1500,
              max_drawdown_pct: 0,
              executed_trades: 1,
              win_rate_pct: 100,
              equity_curve: [{{ date: "2026-11-20", equity: 21500, cumulative_return_pct: 7.5, drawdown_pct: 0, symbol: "600487.SH" }}],
              trades: [],
            }},
            fixed_short: {{ equity_curve: [], trades: [] }},
          }},
        }});
        const svgHtml = domMap.get("bt-curve-svg-wrap").innerHTML;
        if (!svgHtml.includes("<svg") || !svgHtml.includes("20,000.00") || svgHtml.includes("NaN")) process.exit(26);

        // 双轨不等笔数时统一日期轴严格对齐校验（同交收日 cx 必须一致）
        renderPortfolioCurveSection({{
          initial_capital: 20000,
          short_horizon: 3,
          tracks: {{
            trend_ride: {{
              final_equity: 24000,
              total_return_pct: 20,
              total_net_pnl: 4000,
              max_drawdown_pct: 0,
              executed_trades: 2,
              win_rate_pct: 100,
              equity_curve: [
                {{ date: "2026-10-15", equity: 21800, cumulative_return_pct: 9, drawdown_pct: 0, symbol: "600487.SH" }},
                {{ date: "2026-11-20", equity: 24000, cumulative_return_pct: 20, drawdown_pct: 0, symbol: "002156.SZ" }},
              ],
              trades: [],
            }},
            fixed_short: {{
              final_equity: 22200,
              total_return_pct: 11,
              total_net_pnl: 2200,
              max_drawdown_pct: 1.5,
              executed_trades: 4,
              win_rate_pct: 75,
              equity_curve: [
                {{ date: "2026-10-10", equity: 20600, cumulative_return_pct: 3, drawdown_pct: 0, symbol: "600100.SH" }},
                {{ date: "2026-10-15", equity: 21200, cumulative_return_pct: 6, drawdown_pct: 0, symbol: "600101.SH" }},
                {{ date: "2026-11-01", equity: 20900, cumulative_return_pct: 4.5, drawdown_pct: 1.4, symbol: "600102.SH" }},
                {{ date: "2026-11-20", equity: 22200, cumulative_return_pct: 11, drawdown_pct: 0, symbol: "600103.SH" }},
              ],
              trades: [],
            }},
          }},
        }});
        const alignedSvg = domMap.get("bt-curve-svg-wrap").innerHTML;
        if (alignedSvg.includes("NaN") || !alignedSvg.includes("2026-10-10") || !alignedSvg.includes("2026-11-20")) process.exit(27);
        const circleCx = (label, dt) => {{
          const m = alignedSvg.match(new RegExp(`<circle cx="([0-9.]+)"[^>]*><title>${{label}} \\\\| ${{dt}}`));
          return m ? Number(m[1]) : null;
        }};
        const h15 = circleCx("Hybrid主升", "2026-10-15");
        const s10 = circleCx("短线 T\\\\+3", "2026-10-10");
        const s15 = circleCx("短线 T\\\\+3", "2026-10-15");
        const s01 = circleCx("短线 T\\\\+3", "2026-11-01");
        const h20 = circleCx("Hybrid主升", "2026-11-20");
        const s20 = circleCx("短线 T\\\\+3", "2026-11-20");
        if (h15 === null || s15 === null || h15 !== s15) process.exit(28);
        if (h20 === null || s20 === null || h20 !== s20) process.exit(29);
        if (!(s10 < s15 && s15 < s01 && s01 < s20)) process.exit(30);

        // 数据门禁徽章前复权漂移修复数文案与 title 校验
        renderDataGateBadge({{
          has_data: true,
          data_gate_status: "PASS",
          latest_coverage_ratio: 0.996,
          latest_trade_date: "2026-11-30",
          adj_drift_count: 3,
          adj_drift_repaired_count: 2,
          source: "last_sync_gate_json",
          updated_at: "2026-11-30T15:30:00+08:00",
        }});
        const gateEl = domMap.get("data-gate-badge");
        if (!gateEl.textContent.includes("复权修复 2/3") || !gateEl.title.includes("检出 3 / 修复 2")) process.exit(31);
        renderDataGateBadge({{
          has_data: true,
          data_gate_status: "PASS",
          latest_coverage_ratio: 1.0,
          latest_trade_date: "2026-11-30",
          adj_drift_count: 0,
          adj_drift_repaired_count: 0,
        }});
        if (!gateEl.textContent.includes("复权0漂移") || !gateEl.title.includes("检出 0 / 修复 0")) process.exit(32);

        // 决策文件删除后时间戳缓存重置校验
        syncWorkbenchOverview({{
          bridge_status: {{
            local_decisions: {{
              exists: true,
              decision_count: 3,
              as_of_date: "2026-11-30",
              updated_at: "2026-11-30T15:30:00+08:00",
            }},
          }},
        }});
        if (state.lastKnownDecisionsMtime !== "2026-11-30T15:30:00+08:00") process.exit(33);
        syncWorkbenchOverview({{
          bridge_status: {{
            local_decisions: {{
              exists: false,
              decision_count: 0,
              as_of_date: null,
              updated_at: null,
            }},
          }},
        }});
        if (state.lastKnownDecisionsMtime !== null) process.exit(34);

        // 每日 3 分钟聚焦行动台契约校验（空数据占位 + 空仓两段式 + 1手降级 + 持仓优先横幅）
        renderDailyFocusPlan(null);
        if (!domMap.get("focus-cards-grid").innerHTML.includes("暂无每日聚焦标的")) process.exit(35);
        renderDailyFocusPlan({{
          plan: {{
            plan_date: "2026-12-04",
            source: "antigravity_bridge",
            account_snapshot: {{ account_mode: "empty_cash", available_cash: 19938.2, total_assets: 19938.2 }},
            market_regime: {{ level: "neutral", color: "yellow", label: "黄灯结构轮动" }},
            pool_funnel_stats: {{ dedup_merged_count: 24, final_eliminated_count: 5 }},
            macro_brief: "测试空仓聚焦",
            focus_picks: [
              {{
                rank: 1, tier: "primary", tier_label: "🥇 唯一首选", symbol: "002983.SZ", name: "芯瑞达",
                latest_close: 30.5, pct_chg_1d: 2.8, main_concept: "MiniLED", pool_sources: ["V2 #6"], is_first_entry_10d: true,
                quant_score: 79.5, financial_brief: "三季报健康", one_line_thesis: "首登低估", entry_mode: "intraday_pullback",
                action_trigger: "冷静区低吸", abandon_condition: "低开放弃",
                key_prices: {{ support_price: 29.8, resistance_price: 32.5, trial_stop_loss_price: 28.98, addon_ref_price: 30.96, post_addon_stop_price: 30.5 }},
                staged_position: {{ can_split: true, fallback_single_shot: false, initial_shares: 300, initial_amount: 9150, addon_shares: 300, addon_amount: 9288, total_target_shares: 600, total_roundtrip_fee: 25.1, trial_stop_loss_price: 28.98, trial_max_loss_yuan: 468, addon_min_profit_pct: 0.015, addon_ref_price: 30.96, post_addon_stop_price: 30.5 }}
              }},
              {{
                rank: 2, tier: "backup", tier_label: "🥈 强备选", symbol: "603236.SH", name: "移远通信",
                latest_close: 105.0, pct_chg_1d: 1.5, main_concept: "端侧AI", pool_sources: ["V2 #8"], is_first_entry_10d: false,
                quant_score: 77.0, financial_brief: "高增", one_line_thesis: "1手降级样本", entry_mode: "intraday_pullback",
                action_trigger: "低吸", abandon_condition: "放弃",
                key_prices: {{ trial_stop_loss_price: 99.75 }},
                staged_position: {{ can_split: false, fallback_single_shot: true, initial_shares: 100, initial_amount: 10500, total_target_shares: 100, trial_stop_loss_price: 99.75, trial_max_loss_yuan: 540, note: "仅够1手降级" }}
              }},
              {{
                rank: 3, tier: "backup", tier_label: "🥉 爆发短线", symbol: "000888.SZ", name: "爆发龙头",
                latest_close: 20.0, pct_chg_1d: 10.0, main_concept: "算力", pool_sources: ["爆发波段 #1"], is_first_entry_10d: true,
                strategy_track: "burst_swing", regime_defense_warn: true, burst_loss_warn: true,
                quant_score: 91.0, financial_brief: "⚠️亏损｜短博禁格局", one_line_thesis: "爆发连板", entry_mode: "limit_up_relay",
                action_trigger: "强转强满仓", abandon_condition: "破MA5撤",
                key_prices: {{ trial_stop_loss_price: 19.0 }},
                staged_position: {{ mode: "single_shot", can_split: false, fallback_single_shot: false, initial_shares: 900, initial_amount: 18000, total_target_shares: 900, trial_stop_loss_price: 19.0, trial_max_loss_yuan: 920 }}
              }},
              {{
                rank: 4, tier: "backup", tier_label: "🟨 爆发观望", symbol: "000999.SZ", name: "爆发观望",
                latest_close: 18.0, pct_chg_1d: 8.0, main_concept: "芯片", pool_sources: ["爆发波段 #2"], is_first_entry_10d: true,
                strategy_track: "burst_swing", regime_defense_warn: true, burst_loss_warn: false,
                quant_score: 84.0, financial_brief: "三季报健康", one_line_thesis: "黄灯仅观察", entry_mode: "watch_only",
                action_trigger: "非绿灯观望", abandon_condition: "放弃",
                key_prices: {{ trial_stop_loss_price: 17.1 }},
                staged_position: {{ mode: "single_shot", can_split: false, fallback_single_shot: false, initial_shares: 1100, initial_amount: 19800, total_target_shares: 1100, trial_stop_loss_price: 17.1, trial_max_loss_yuan: 990 }}
              }}
            ],
            eliminated_warnings: [{{ symbol: "603516.SH", name: "淳中科技", rank_hint: "V2 #1", reject_reason: "亏损" }}]
          }}
        }});
        const fpCards = domMap.get("focus-cards-grid").innerHTML;
        if (!fpCards.includes("两段式右侧建仓") || !fpCards.includes("1 手高价股自动降级") || fpCards.includes("NaN")) process.exit(36);
        if (!fpCards.includes("条件单单笔满仓击球") || !fpCards.includes("非绿灯防高面")) process.exit(38);
        if (!fpCards.includes("非绿灯防御观望") || formatExitReason("mr_trail_stop(-4.0%)") !== "高盈回撤 4.0% 紧止盈") process.exit(40);
        if (formatExitReason("mr_weak_upper_shadow_dump") !== "冲高长上影放量滞涨撤") process.exit(39);
        if (!domMap.get("focus-eliminated-list").innerHTML.includes("603516.SH")) process.exit(37);
        console.log("P1_JS_CONTRACT_OK");
        """
        res = subprocess.run(
            [node_bin, "--input-type=module", "-e", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert res.returncode == 0 and "P1_JS_CONTRACT_OK" in res.stdout, res.stderr

        # 7. 验证四宫格平级按钮契约：无冗余两层工具栏，loadMainlineTop15 不污染概念过滤，4 视图切换仅单格高亮
        assert 'id="cand-pool-toolbar"' not in html
        for view_key in ("v2_trend", "burst_swing", "mainline", "watchlist"):
            assert f'data-list-view="{view_key}"' in html

        cand_url = (js_dir / "candidates.js").resolve().as_uri()
        sys_url = (js_dir / "system.js").resolve().as_uri()
        pool_probe = f"""
        const domMap = new Map();
        const mkEl = (id, ds = {{}}) => {{
          const cls = new Set();
          return {{
            id, innerHTML: "", textContent: "", style: {{}}, value: "", dataset: ds,
            closest: () => null, querySelectorAll: () => [], querySelector: () => null,
            classList: {{
              toggle: (c, force) => (force === undefined ? (cls.has(c) ? cls.delete(c) : cls.add(c)) : (force ? cls.add(c) : cls.delete(c))),
              add: (c) => cls.add(c),
              remove: (c) => cls.delete(c),
              contains: (c) => cls.has(c),
            }},
            addEventListener: () => {{}},
          }};
        }};
        ["sel-date", "sel-ump", "sel-rating", "watchlist-add-form", "mainline-toolbar",
         "candidate-list", "candidates-count-badge", "sel-mainline-concept", "chk-mainline-only-v2"].forEach((k) => domMap.set(k, mkEl(k)));
        domMap.get("sel-date").value = "2026-12-08";
        domMap.get("sel-ump").value = "all";
        domMap.get("sel-rating").value = "all";
        const gridBtns = [
          mkEl("b-v2", {{ listView: "v2_trend", listMode: "candidates", candPool: "v2_trend" }}),
          mkEl("b-burst", {{ listView: "burst_swing", listMode: "candidates", candPool: "burst_swing" }}),
          mkEl("b-ml", {{ listView: "mainline", listMode: "mainline" }}),
          mkEl("b-wl", {{ listView: "watchlist", listMode: "watchlist" }}),
        ];
        globalThis.document = {{
          getElementById: (id) => domMap.get(id) || null,
          querySelector: () => null,
          querySelectorAll: (sel) => (sel === "#list-mode-tabs .pane-mode-btn" ? gridBtns : []),
        }};
        const fetchedUrls = [];
        globalThis.fetch = async (url) => {{
          fetchedUrls.push(String(url));
          if (String(url).includes("/api/mainline/top15")) {{
            return {{ ok: true, json: async () => ({{ status: "ok", concepts: [{{ concept_name: "电子身份证", ret_5d_pct: 7.4, top10_count: 10 }}] }}) }};
          }}
          if (String(url).includes("/api/candidates")) {{
            const isBurst = String(url).includes("pool=burst_swing");
            return {{
              ok: true,
              json: async () => ({{
                pool: isBurst ? "burst_swing" : "v2_trend",
                source: isBurst ? "burst_swing_funnel+sqlite" : "funnel+sqlite",
                count: 1,
                items: [{{ rank: 1, symbol: isBurst ? "003010.SZ" : "600189.SH", name: isBurst ? "若羽臣" : "泉阳泉", strategy_track: isBurst ? "burst_swing" : "v2_trend" }}],
              }}),
            }};
          }}
          return {{ ok: true, json: async () => ({{}}) }};
        }};
        import {{ state }} from "{core_url}";
        import {{ loadMainlineTop15 }} from "{sys_url}";
        import {{ switchListMode, switchCandidatePool }} from "{cand_url}";

        const activeViews = () => gridBtns.filter((b) => b.classList.contains("active")).map((b) => b.dataset.listView);

        state.listMode = "candidates";
        state.candidatePool = "v2_trend";
        state.selectedConcept = "";
        await loadMainlineTop15("2026-12-08", false);
        if (state.selectedConcept !== "") process.exit(51);

        await switchListMode("mainline", false);
        if (activeViews().join(",") !== "mainline") process.exit(52);
        if (domMap.get("mainline-toolbar").style.display !== "flex") process.exit(53);

        await switchCandidatePool("burst_swing");
        if (state.listMode !== "candidates" || state.candidatePool !== "burst_swing") process.exit(54);
        if (state.selectedConcept !== "") process.exit(55);
        if (activeViews().join(",") !== "burst_swing") process.exit(56);
        if (domMap.get("mainline-toolbar").style.display !== "none") process.exit(57);
        if (!fetchedUrls.some((u) => u.includes("/api/candidates") && u.includes("pool=burst_swing"))) process.exit(58);
        if (!domMap.get("candidate-list").innerHTML.includes("若羽臣")) process.exit(59);

        await switchListMode("v2_trend", false);
        if (activeViews().join(",") !== "v2_trend") process.exit(60);
        if (!domMap.get("candidate-list").innerHTML.includes("泉阳泉")) process.exit(61);
        console.log("POOL_SWITCH_OK");
        """
        pool_res = subprocess.run(
            [node_bin, "--input-type=module", "-e", pool_probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert pool_res.returncode == 0 and "POOL_SWITCH_OK" in pool_res.stdout, pool_res.stderr
