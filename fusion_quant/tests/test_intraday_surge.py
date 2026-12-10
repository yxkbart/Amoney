"""盘中突发放量拉升 / 首板起爆与试盘反包纯技术扫描雷达单元测试。"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import AppSettings, SmallCapRiskConfig
from src.data.providers.fuyao_provider import FuyaoProvider, date_to_shanghai_ms
from src.data.rate_limit import DailyLocalCache
from src.factors.intraday_surge import (
    compute_local_stock_baselines,
    estimate_intraday_volume_fraction,
    evaluate_intraday_surge_snapshots,
)
from src.web.app import create_app
from src.web.service import DashboardService

TZ_SH = timezone(timedelta(hours=8))
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造完全隔离的离线测试配置。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 空账本\n", encoding="utf-8")
    tl.write_text("# 空日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        fuyao_api_key="sk-test-surge",
    )
    cfg.ensure_directories()
    return cfg


class TestIntradaySurgeCore:
    """验证 A 股 U 型分时进度归一化、严格排除当日的基线计算与双池纯技术筛选。"""

    def test_u_shaped_intraday_volume_fraction(self) -> None:
        """早盘 30 分钟快速爬升至 28%，午休锁定 55%，尾盘 30 分钟爬升至 100%，盘后/周末返回 1.0。"""
        # 2026-12-07 为周一
        f_pre, p_pre = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 9, 10, tzinfo=TZ_SH))
        assert f_pre == 1.0 and p_pre == "pre_market"

        f_auc, p_auc = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 9, 26, tzinfo=TZ_SH))
        assert f_auc == 0.03 and p_auc == "auction"

        f_945, p_945 = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 9, 45, tzinfo=TZ_SH))
        assert f_945 == pytest.approx(0.14, abs=0.005) and p_945 == "morning"

        f_1000, _ = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 10, 0, tzinfo=TZ_SH))
        assert f_1000 == pytest.approx(0.28, abs=0.005)

        f_noon, p_noon = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 12, 15, tzinfo=TZ_SH))
        assert f_noon == pytest.approx(0.55) and p_noon == "midday_break"

        f_1430, p_1430 = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 14, 30, tzinfo=TZ_SH))
        assert f_1430 == pytest.approx(0.80, abs=0.005) and p_1430 == "afternoon"

        f_post, p_post = estimate_intraday_volume_fraction(datetime(2026, 12, 7, 15, 5, tzinfo=TZ_SH))
        assert f_post == 1.0 and p_post == "post_market"

        # 周六返回 1.0
        f_wk, p_wk = estimate_intraday_volume_fraction(datetime(2026, 12, 5, 10, 15, tzinfo=TZ_SH))
        assert f_wk == 1.0 and p_wk == "post_market"

    def test_baselines_exclude_current_day_and_count_trial_gene(self) -> None:
        """计算本地基线时必须严格排除当日 K 线，避免当日巨量稀释 vol_ma5_prev。"""
        dts = pd.bdate_range("2026-11-01", periods=25)
        rows: List[Dict[str, Any]] = []
        for idx, dt in enumerate(dts):
            is_today = idx == 24
            is_trial = idx == 20
            rows.append(
                {
                    "symbol": "600100.SH",
                    "dt": dt,
                    "open": 10.0,
                    "high": 10.7 if is_trial else 10.2,
                    "low": 9.9,
                    "close": 10.1 if is_trial else 10.0,
                    "volume": 90_000_000.0 if is_today else 10_000_000.0,
                    "amount": 9.0e8 if is_today else 1.0e8,
                }
            )
        df = pd.DataFrame(rows)
        today_str = dts[-1].strftime("%Y-%m-%d")
        bl = compute_local_stock_baselines(df, exclude_date=today_str)
        assert "600100.SH" in bl
        assert bl["600100.SH"]["vol_ma5_prev"] == pytest.approx(10_000_000.0)
        assert bl["600100.SH"]["trial_gene_20d"] == 1
        assert bl["600100.SH"]["last_bar_date"] == dts[-2].strftime("%Y-%m-%d")

    def test_evaluate_dual_pools_red_mine_veto_and_regime_gate(self) -> None:
        """验证盘中起爆池、巨量试盘反包池、换手上限、扫雷红牌否决与红灯严格防守。"""
        # 设定 10:00（vol_frac = 0.28）
        now_1000 = datetime(2026, 12, 7, 10, 0, tzinfo=TZ_SH)
        baselines = {
            "600101.SH": {"prev_close": 10.0, "vol_ma5_prev": 10_000_000.0, "ma20_prev": 11.2, "ret_20d_prev": -5.0, "high_20d_prev": 11.5, "trial_gene_20d": 1},
            "600102.SH": {"prev_close": 10.0, "vol_ma5_prev": 10_000_000.0, "ma20_prev": 11.0, "ret_20d_prev": -2.0, "high_20d_prev": 11.0, "trial_gene_20d": 0},
            "600103.SH": {"prev_close": 10.0, "vol_ma5_prev": 10_000_000.0, "ma20_prev": 11.0, "ret_20d_prev": -3.0, "high_20d_prev": 11.2, "trial_gene_20d": 0},
            "600104.SH": {"prev_close": 10.0, "vol_ma5_prev": 10_000_000.0, "ma20_prev": 10.5, "ret_20d_prev": -4.0, "high_20d_prev": 11.0, "trial_gene_20d": 0},
            "600105.SH": {"prev_close": 10.0, "vol_ma5_prev": 10_000_000.0, "ma20_prev": 10.5, "ret_20d_prev": 2.0, "high_20d_prev": 11.0, "trial_gene_20d": 0},
        }
        snapshots = {
            # 600101: 低位起爆标杆（+6%, 高+6.5%, 量 10M / 0.28 -> vr5=3.57x, 预估换手 10M/300M/0.28 = 11.9%）
            "600101.SH": {"last_price": 10.60, "open_price": 10.05, "high_price": 10.65, "low_price": 10.00, "prev_price": 10.0, "volume": 10_000_000.0, "turnover": 1.05e8},
            # 600102: 巨量长上影试盘（冲高+7.5%, 回落至+2.5%, 分时强度 0.33 < 0.50, vr5=3.57x, 预估换手 11.9%）
            "600102.SH": {"last_price": 10.25, "open_price": 10.05, "high_price": 10.75, "low_price": 10.00, "prev_price": 10.0, "volume": 10_000_000.0, "turnover": 1.03e8},
            # 600103: 扫雷红牌高危，必须被剔除
            "600103.SH": {"last_price": 10.60, "open_price": 10.05, "high_price": 10.65, "low_price": 10.00, "prev_price": 10.0, "volume": 10_000_000.0, "turnover": 1.05e8},
            # 600104: 预估全天换手超限（10M/150M/0.28 = 23.8% > 18%），剔除
            "600104.SH": {"last_price": 10.60, "open_price": 10.05, "high_price": 10.65, "low_price": 10.00, "prev_price": 10.0, "volume": 10_000_000.0, "turnover": 1.05e8},
            # 600105: 创业板 300 开头测试源头过滤
            "300105.SZ": {"last_price": 10.60, "open_price": 10.05, "high_price": 10.65, "low_price": 10.00, "prev_price": 10.0, "volume": 10_000_000.0, "turnover": 1.05e8},
        }
        float_shares = {
            "600101.SH": 300_000_000.0,
            "600102.SH": 300_000_000.0,
            "600103.SH": 300_000_000.0,
            "600104.SH": 150_000_000.0,
        }
        weak_regime = {"level": "weak", "color": "red", "label": "弱势冰点防守期", "above_ma20_count": 1, "valid_indices": 5}
        res = evaluate_intraday_surge_snapshots(
            snapshots,
            baselines,
            stock_names={"600101.SH": "低位起爆测试", "600102.SH": "仙人指路测试", "600103.SH": "红牌立案测试", "600104.SH": "高换手测试"},
            float_shares_map=float_shares,
            mainline_concepts_map={"600101.SH": ["商业航天"]},
            hot_signals_map={"600101.SH": {"skyrocket_rank": 4, "is_skyrocket": True}},
            mine_map={"600103.SH": {"status": "ok", "score": 40.0, "has_high_risk": True, "severe_hits": ["立案处罚"]}},
            limit_up_themes_count={"商业航天": 4},
            now_sh=now_1000,
            market_regime=weak_regime,
            risk_cfg=SmallCapRiskConfig(account_capital=20000.0),
        )

        assert res["vol_fraction"] == pytest.approx(0.28)
        assert res["session_phase"] == "morning"
        assert res["mine_vetoed_count"] == 1
        assert res["regime_gate"]["allow_attack"] is False

        assert [r["symbol"] for r in res["surge_candidates"]] == ["600101.SH"]
        s0 = res["surge_candidates"][0]
        assert s0["realtime_vr5"] == pytest.approx(3.57, abs=0.05)
        assert s0["below_ma20"] is True
        assert s0["sector_assist_count"] == 4
        assert "红灯弱市" in s0["action_rule"]

        assert [r["symbol"] for r in res["trial_rebound_candidates"]] == ["600102.SH"]
        assert "红灯弱市" in res["trial_rebound_candidates"][0]["action_rule"]


class TestIntradaySurgeApiAndFrontend:
    """端到端测试 FastAPI 盘中放量起爆 API 与前端 ESM 渲染契约。"""

    def test_api_scan_and_get_intraday_surge(self, tmp_path: Path) -> None:
        cfg = _make_isolated_settings(tmp_path)
        cache = DailyLocalCache(cfg.cache_dir)
        svc_init = DashboardService(settings=cfg)

        # 预置 25 天本地 Parquet 基线数据（至 2026-12-04）与当日 2026-12-07 流通股本
        dts = pd.bdate_range("2026-11-02", periods=25)
        rows = []
        for sym in ("600501.SH", "600502.SH"):
            for dt in dts:
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "open": 10.0,
                        "high": 10.2,
                        "low": 9.9,
                        "close": 10.0,
                        "volume": 8_000_000.0,
                        "amount": 0.8e8,
                        "turnover_rate": 2.5,
                    }
                )
        svc_init.parquet_store.upsert_daily_bars(pd.DataFrame(rows))
        svc_init.app_sqlite.upsert_watchlist([{"symbol": "600501.SH", "name": "航天晨光测试", "note": "自选"}])

        adata_dir = cfg.cache_dir / "adata" / "2026-12-07"
        adata_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {"symbol": "600501.SH", "float_shares": 600_000_000.0},
                {"symbol": "600502.SH", "float_shares": 600_000_000.0},
            ]
        ).to_parquet(adata_dir / "float_shares_map.parquet", index=False)

        called_paths: List[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            called_paths.append(path)
            if path == "/api/a-share/special-data/hot-stock-list":
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": [{"thscode": "600501.SH", "name": "航天晨光测试", "rank": 5, "heat": 8800}]}},
                )
            if path == "/api/a-share/special-data/skyrocket-list":
                return httpx.Response(
                    200,
                    json={"code": 0, "data": {"item": [{"thscode": "600502.SH", "name": "试盘反包测试", "rank": 2, "heat": 9900}]}},
                )
            if path == "/api/a-share/prices/snapshot":
                ts_ms = date_to_shanghai_ms("2026-12-07")
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "data": {
                            "timestamp": ts_ms,
                            "item": [
                                {
                                    "thscode": "600501.SH",
                                    "last_price": 10.62,
                                    "open_price": 10.05,
                                    "high_price": 10.68,
                                    "low_price": 10.02,
                                    "prev_price": 10.0,
                                    "volume": 24_000_000.0,
                                    "turnover": 2.5e8,
                                },
                                {
                                    "thscode": "600502.SH",
                                    "last_price": 10.28,
                                    "open_price": 10.05,
                                    "high_price": 10.75,
                                    "low_price": 10.00,
                                    "prev_price": 10.0,
                                    "volume": 24_000_000.0,
                                    "turnover": 2.48e8,
                                },
                            ],
                        },
                    },
                )
            return httpx.Response(200, json={"code": 0, "data": {"item": []}})

        client_http = httpx.Client(base_url="https://fuyao.mock", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(
            api_key="sk-mock",
            api_base="https://fuyao.mock",
            min_interval_sec=0.0,
            http_client=client_http,
            cache=cache,
        )
        svc = DashboardService(settings=cfg, fuyao_provider=fuyao)
        try:
            tc = TestClient(create_app(settings=cfg, service=svc))
            r0 = tc.get("/api/limit-up/intraday-surge")
            assert r0.status_code == 200
            assert r0.json()["has_data"] is False

            r1 = tc.post("/api/actions/scan-intraday-surge", json={"scope": "hot_mainline", "max_symbols": 100})
            assert r1.status_code == 200
            body = r1.json()
            assert body["status"] == "ok"
            assert body["has_data"] is True
            assert body["surge_count"] == 1
            assert body["surge_candidates"][0]["symbol"] == "600501.SH"
            assert body["trial_rebound_count"] == 1
            assert body["trial_rebound_candidates"][0]["symbol"] == "600502.SH"
            # 严格去财报化：绝不触发财务接口
            assert "/api/a-share/financials/indicators" not in called_paths

            # 再次 GET 读取落盘缓存
            r2 = tc.get("/api/limit-up/intraday-surge")
            assert r2.status_code == 200
            assert r2.json()["has_data"] is True
            assert r2.json()["surge_count"] == 1
        finally:
            client_http.close()

    def test_frontend_intraday_surge_and_v2_limitup_contract(self) -> None:
        """用 Node.js 检验 renderIntradaySurge 与去财报化后的 renderLimitUpRadar DOM 契约。"""
        node_bin = shutil.which("node")
        assert node_bin is not None
        js_dir = PROJECT_ROOT / "src" / "web" / "static" / "js"
        lu_url = (js_dir / "limitup.js").resolve().as_uri()
        core_url = (js_dir / "core.js").resolve().as_uri()

        probe = f"""
        const domMap = new Map();
        const mkEl = (id) => ({{ id, innerHTML: "", textContent: "", style: {{}}, querySelectorAll: () => [] }});
        [
          "surge-meta-text", "surge-regime-gate", "surge-phase-text", "tab-surge-live", "tab-surge-trial",
          "lu-meta-text", "lu-regime-gate", "lu-themes-bar", "lu-veto-title"
        ].forEach((k) => domMap.set(k, mkEl(k)));
        const surgeTbody = mkEl("surge-tbody");
        const goldTbody = mkEl("gold-tbody");
        const vetoTbody = mkEl("veto-tbody");
        globalThis.document = {{
          getElementById: (id) => domMap.get(id) || null,
          querySelector: (sel) => {{
            if (sel === "#lu-surge-table tbody") return surgeTbody;
            if (sel === "#lu-gold-table tbody") return goldTbody;
            if (sel === "#lu-vetoed-table tbody") return vetoTbody;
            return null;
          }},
          querySelectorAll: () => [],
        }};

        import {{ renderIntradaySurge, renderLimitUpRadar }} from "{lu_url}";
        import {{ state }} from "{core_url}";

        renderIntradaySurge({{
          has_data: true,
          scope: "hot_mainline",
          trade_date: "2026-12-07",
          updated_at: "2026-12-07T10:15:00+08:00",
          pool_size: 120,
          scanned_count: 118,
          elapsed_sec: 1.2,
          vol_fraction: 0.35,
          session_phase: "morning",
          regime_gate: {{ allow_attack: false, gate_advice: "红灯防守" }},
          surge_candidates: [{{
            symbol: "600501.SH", name: "航天测试", last_price: 10.6, pct_chg: 6.0, high_pct: 6.5,
            realtime_vr5: 3.8, turnover_yi: 1.5, est_full_turnover_pct: 11.2, intraday_strength: 0.92,
            pullback_from_high_pct: 0.5, below_ma20: true, ret_20d_prev: -4.2, stop_loss_ref: 10.07,
            affordable: true, position_plan: {{ shares: 1800, capital_utilization_pct: 0.95 }},
            skyrocket_rank: 3, is_skyrocket: true, mainline_matched: ["商业航天"],
            pos_tags: ["低位(C<MA20)"], tech_warnings: [], action_rule: "盘中观察"
          }}],
          trial_rebound_candidates: []
        }});
        if (!surgeTbody.innerHTML.includes("600501.SH") || !surgeTbody.innerHTML.includes("vr5 3.80x")) {{
          throw new Error("surge table render failed");
        }}

        renderLimitUpRadar({{
          has_data: true,
          trade_date: "2026-12-07",
          total_main_board: 40,
          sh_ret_pct: -0.4,
          sh_climax_veto: false,
          gold_count: 1,
          vetoed_count: 0,
          regime_gate: {{ gate_advice: "红灯防守" }},
          top_themes: [{{ theme: "商业航天", count: 4 }}],
          gold_candidates: [{{
            symbol: "600501.SH", name: "航天测试", close: 11.0, next_limit_est: 12.1,
            board_cnt: 1, limit_up_time: "09:55:00", open_times: 0, seal_wan: 5200, seal_ratio_pct: 18.0,
            turnover_yi: 2.8, turnover_pct: 11.2, amp_pct: 4.5, vr_1: 2.1, vr_5: 3.4,
            below_ma20: true, ret_20d_prev: -5.0, theme_board_count: 4, top_theme_name: "商业航天",
            skyrocket_rank: 5, is_skyrocket: true, is_huge_vol_divergence: false,
            reason: "商业航天", mainline_matched: ["商业航天"], models_hit: ["M5低位放量起爆首板"],
            tech_warnings: [], next_day_rule: "次日竞价 +1%~+6%", affordable: true,
            position_plan: {{ shares: 1600, capital_utilization_pct: 0.96 }},
            financial_summary: {{ report_label: "2026Q3", net_profit_yoy_pct: -88.0, is_loss: true }}
          }}],
          vetoed_samples: []
        }});
        if (!goldTbody.innerHTML.includes("vr5:3.4x") || !goldTbody.innerHTML.includes("梯队:商业航天×4")) {{
          throw new Error("v2 limitup table missing vr5 or echelon tags");
        }}
        if (goldTbody.innerHTML.includes("净利YoY")) {{
          throw new Error("v2 limitup table should not render regular financial net_profit_yoy_pct");
        }}
        console.log("OK");
        """
        chk = subprocess.run(
            [node_bin, "--input-type=module", "-e", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert chk.returncode == 0, f"Node probe failed: {chk.stderr}\n{chk.stdout}"
        assert "OK" in chk.stdout
