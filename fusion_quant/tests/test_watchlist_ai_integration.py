"""主线 Top 20 单股一键自选 + 双模盘后操作台自动纳入自选池 AI 研判专项离线回归测试。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import AppSettings
from src.data.normalizer import normalize_kline_df
from src.data.storage import AppSQLiteStore, ParquetDuckDBStore
from src.web.app import create_app
from src.web.service import DashboardService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_active_bars(
    symbol: str,
    dates: Sequence[str],
    base: float = 20.0,
    slope: float = 0.08,
    turnover_pct: float = 6.5,
    amp_ratio: float = 0.032,
) -> pd.DataFrame:
    """构造可控振幅与换手率的离线合成前复权日 K。"""
    n = len(dates)
    x = np.arange(n, dtype=np.float64)
    closes = np.maximum(5.0, base + np.sin(x * 0.25) * 1.4 + x * slope)
    if amp_ratio >= 0.03 and n >= 15:
        closes[-5] = closes[-6] * 1.075
    opens = closes * 0.994
    highs = np.maximum(opens, closes) * (1.0 + amp_ratio)
    lows = np.minimum(opens, closes) * (1.0 - amp_ratio)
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
            "turnover_rate": np.full(n, turnover_pct),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=True)


def _make_isolated_settings(tmp_path: Path) -> AppSettings:
    """构造 100% 离线隔离测试配置。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pf = tmp_path / "portfolio.md"
    tl = tmp_path / "trade_log.md"
    pf.write_text("# 离线测试账本\n", encoding="utf-8")
    tl.write_text("# 离线测试日志\n", encoding="utf-8")
    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf,
        trade_log_md_path=tl,
        fuyao_api_key="",
        llm_api_key="",
    )
    cfg.ensure_directories()
    return cfg


def _wait_job_done(client: TestClient, job_id: str, timeout_sec: float = 20.0) -> Dict[str, Any]:
    """轮询后台任务直至到达终态。"""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        resp = client.get(f"/api/actions/jobs/{job_id}")
        assert resp.status_code == 200
        job = resp.json()
        if job["status"] in ("completed", "blocked", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError(f"后台任务 {job_id} 超时未结束")


def _seed_market_and_watchlist(cfg: AppSettings) -> List[str]:
    """写入 3 只活跃主板股 + 1 只未过 Stage 1 的低波蓝筹自选股。"""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-07-01", periods=90)]
    pstore = ParquetDuckDBStore(cfg.daily_bars_dir)
    # 3 只活跃股进入漏斗候选池（坡度区分排名，均满足 V2_TREND 多头主升）
    pstore.upsert_daily_bars(_make_active_bars("600101.SH", dates, base=18.0, slope=0.30))
    pstore.upsert_daily_bars(_make_active_bars("600102.SH", dates, base=22.0, slope=0.26))
    pstore.upsert_daily_bars(_make_active_bars("600103.SH", dates, base=25.0, slope=0.22))
    # 1 只低振幅低换手蓝筹（不会通过 Stage 1 硬筛，但用户加入了自选）
    pstore.upsert_daily_bars(
        _make_active_bars("600900.SH", dates, base=28.0, slope=0.01, turnover_pct=0.45, amp_ratio=0.008)
    )
    return dates


def test_watchlist_merge_three_cases_and_bridge_export(tmp_path: Path) -> None:
    """验证模式 B 导出包合并主线 Top N + 自选池三类场景（Top重叠 / 漏斗复用 / Top20外Parquet补算 / 缺数据跳过）。"""
    cfg = _make_isolated_settings(tmp_path)
    dates = _seed_market_and_watchlist(cfg)
    svc = DashboardService(settings=cfg)
    app = create_app(settings=cfg, service=svc)
    client = TestClient(app)

    # 先跑一次离线漏斗确定当前 Top 3 顺序，再按真实排位构造 3 类自选股
    svc_wl = AppSQLiteStore(cfg.sqlite_path)
    # 先跑无自选拿到真实排名
    r0 = client.post(
        "/api/actions/run-postmarket",
        json={
            "mode": "bridge_export",
            "top_n": 20,
            "ai_top": 2,
            "export_charts": 0,
            "skip_sync": True,
            "offline": True,
            "scan_limit_up": False,
            "include_watchlist": False,
        },
    )
    assert r0.status_code == 200
    j0 = _wait_job_done(client, r0.json()["job_id"])
    assert j0["status"] == "completed", j0
    top_json = json.loads((cfg.data_store_dir / "top20_candidates.json").read_text(encoding="utf-8"))
    ranked_syms = [c["symbol"] for c in top_json["candidates"]]
    assert len(ranked_syms) == 3
    top1_sym, top3_sym = ranked_syms[0], ranked_syms[2]

    # 写入 4 只自选：Top1 重叠、Top3（漏斗第3但不在ai_top=2）、Top20 外蓝筹 600900.SH、无日线 609999.SH
    svc_wl.replace_watchlist(
        [
            {"symbol": top1_sym, "name": "龙头一号", "note": "主线核心持仓"},
            {"symbol": top3_sym, "name": "潜伏三号", "note": "漏斗观察"},
            {"symbol": "600900.SH", "name": "长江电力模拟", "note": "防守自选"},
            {"symbol": "609999.SH", "name": "缺失样本", "note": "无行情测试"},
        ]
    )

    r1 = client.post(
        "/api/actions/run-postmarket",
        json={
            "mode": "bridge_export",
            "top_n": 20,
            "ai_top": 2,
            "export_charts": 0,
            "skip_sync": True,
            "offline": True,
            "scan_limit_up": False,
            "include_watchlist": True,
        },
    )
    assert r1.status_code == 200
    j1 = _wait_job_done(client, r1.json()["job_id"])
    assert j1["status"] == "completed", j1

    res = j1["result"]
    wl_sum = res["watchlist_merge_summary"]
    assert wl_sum["enabled"] is True
    assert wl_sum["watchlist_total"] == 4
    assert wl_sum["overlap_top_count"] == 1
    assert wl_sum["added_from_funnel"] == 1
    assert wl_sum["added_from_parquet"] == 1
    assert len(wl_sum["skipped"]) == 1
    assert wl_sum["skipped"][0]["symbol"] == "609999.SH"

    pack = json.loads((cfg.data_store_dir / "pending_ai_pack.json").read_text(encoding="utf-8"))
    assert pack["as_of_date"] == dates[-1]
    assert pack["top_n_count"] == 2
    assert pack["watchlist_added_count"] == 2
    assert pack["watchlist_overlap_count"] == 1
    assert pack["candidate_count"] == 4
    assert set(pack["watchlist_symbols"]) == {top1_sym, top3_sym, "600900.SH"}

    by_sym = {it["symbol"]: it for it in pack["items"]}
    assert by_sym[top1_sym]["selection_source"] == "top_and_watchlist"
    assert by_sym[top1_sym]["watchlist_note"] == "主线核心持仓"
    assert by_sym[ranked_syms[1]]["selection_source"] == "top_n"
    assert by_sym[top3_sym]["selection_source"] == "funnel_and_watchlist"
    assert by_sym["600900.SH"]["selection_source"] == "watchlist_only"
    assert by_sym["600900.SH"]["rank"] is None
    assert by_sym["600900.SH"]["latest_close"] > 0
    assert by_sym["600900.SH"]["czsc"]["daily"]["ok"] is True
    assert "用户自选关注池标注" in by_sym["600900.SH"]["prompt_user_view"]
    assert "防守自选" in by_sym["600900.SH"]["prompt_user_view"]

    assert "自选池额外 2 只" in res["antigravity_prompt"]
    assert "600900.SH" in res["antigravity_prompt"]

    # 校验 /api/overview 与 /api/bridge/pending-pack 透出拆分统计
    ov = client.get("/api/overview").json()
    assert ov["sqlite_counts"]["watchlist_count"] == 4
    assert ov["bridge_status"]["pending_pack"]["top_n_count"] == 2
    assert ov["bridge_status"]["pending_pack"]["watchlist_added_count"] == 2


def test_postmarket_api_full_and_bridge_import_with_watchlist(tmp_path: Path) -> None:
    """验证模式 A 全自动与 Bridge 导入均可对 Top 20 外自选股完成 UMP 裁决、入库、出图及自选页 AI 徽章拼接。"""
    cfg = _make_isolated_settings(tmp_path)
    dates = _seed_market_and_watchlist(cfg)
    svc = DashboardService(settings=cfg)
    app = create_app(settings=cfg, service=svc)
    client = TestClient(app)

    # 通过 API 独立添加 Top 20 之外的自选股
    r_add = client.post("/api/watchlist", json={"symbol": "600900.SH", "name": "稳健自选", "note": "重点跟踪"})
    assert r_add.status_code == 200
    assert r_add.json()["count"] == 1

    # 1. 模式 A（api_full + mock_llm）应同时研判 Top 1 + 自选 600900.SH（共 2 只）
    r_a = client.post(
        "/api/actions/run-postmarket",
        json={
            "mode": "api_full",
            "top_n": 20,
            "ai_top": 1,
            "export_charts": 0,
            "skip_sync": True,
            "offline": True,
            "scan_limit_up": False,
            "mock_llm": True,
            "include_watchlist": True,
        },
    )
    assert r_a.status_code == 200
    j_a = _wait_job_done(client, r_a.json()["job_id"])
    assert j_a["status"] == "completed", j_a
    assert j_a["result"]["step3_ai"]["evaluated_count"] == 2
    assert len(j_a["result"]["refreshed_charts"]) == 2

    # 校验 /api/watchlist 已拼接最新 AI 评级与 UMP 状态，且 600900.SH 已进入常规回测（选项 A）
    wl_data = client.get("/api/watchlist").json()
    wl_item = wl_data["items"][0]
    assert wl_item["symbol"] == "600900.SH"
    assert wl_item["has_ai_decision"] is True
    assert wl_item["final_rating"] in ("强烈看多", "谨慎看多", "观望", "回避")
    assert wl_item["ump_status"] in ("pass", "downgrade", "veto")
    assert wl_item["has_ai_chart"] is True

    # 2. 验证 Bridge 导入针对 Top 20 外自选股（600900.SH）能正常过 UMP 并以 is_mock=0 真实入库
    decisions_payload = {
        "as_of_date": dates[-1],
        "decisions": [
            {
                "symbol": "600900.SH",
                "dashboard": {
                    "core_conclusion": "自选股震荡承接，按分时低吸纪律跟踪。",
                    "rating": "谨慎看多",
                    "ai_score": 72.0,
                    "catalysts": ["用户自选重点跟踪，均线附近缩量企稳"],
                    "risk_alerts": ["弹性偏低，严格按 -5% 硬止损与 3 日时间止损执行"],
                    "key_levels": {"support_price": 27.5, "resistance_price": 30.2, "stop_loss_price": 26.8},
                    "t1_plan": {
                        "entry_mode": "intraday_pullback",
                        "position_ratio": 1.0,
                        "planned_shares": 600,
                        "capital_utilization_pct": 0.85,
                        "trigger_condition": "分时回踩均价线企稳低吸",
                        "invalid_condition": "放量跌破支撑位放弃",
                        "hard_stop_price": 26.8,
                        "trailing_stop_rule": "混合两段式止盈止损",
                        "time_stop_days": 3,
                    },
                    "action_checklist": [
                        {"item": "仓位校验", "status": "pass", "detail": "2万元可买600股"},
                        {"item": "风险排雷", "status": "pass", "detail": "无高危减持与立案风险"},
                    ],
                    "news_digest": "离线测试无异常利空。",
                },
            }
        ],
    }
    r_imp = client.post(
        "/api/bridge/import",
        json={"decisions_payload": decisions_payload, "model_name": "antigravity-gemini", "run_backtest": True},
    )
    assert r_imp.status_code == 200, r_imp.text
    imp_res = r_imp.json()
    assert imp_res["imported_count"] == 1

    bt = client.get("/api/backtest/report?entry_mode=next_open&include_mock=false").json()
    assert bt["summary"]["recommendation_count"] == 1
    assert bt["records"]["records"][0]["symbol"] == "600900.SH"


def test_frontend_watchlist_star_and_stale_step3_contract() -> None:
    """验证前端一键自选按钮、纳入自选复选框、Step 3 旧日期防误高亮与模块行数红线。"""
    html = (PROJECT_ROOT / "src" / "web" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="pm-b-include-wl"' in html
    assert 'id="pm-a-include-wl"' in html
    assert 'id="btn-detail-watchlist"' in html

    cand_js = (PROJECT_ROOT / "src" / "web" / "static" / "js" / "candidates.js").read_text(encoding="utf-8")
    assert "btn-wl-star" in cand_js
    assert "toggleWatchlistSymbol" in cand_js

    pm_js = (PROJECT_ROOT / "src" / "web" / "static" / "js" / "postmarket.js").read_text(encoding="utf-8")
    assert "include_watchlist" in pm_js
    assert "isStaleDecision" in pm_js

    # 架构行数红线守门
    assert len((PROJECT_ROOT / "src" / "web" / "service.py").read_text(encoding="utf-8").splitlines()) <= 450
    assert len((PROJECT_ROOT / "src" / "web" / "static" / "app.js").read_text(encoding="utf-8").splitlines()) <= 200
    for js_file in (PROJECT_ROOT / "src" / "web" / "static" / "js").glob("*.js"):
        assert len(js_file.read_text(encoding="utf-8").splitlines()) <= 600, f"{js_file.name} 超过 600 行红线"
