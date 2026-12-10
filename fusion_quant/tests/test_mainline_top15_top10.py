"""领涨主线 Top 15 × 概念内 Top 10 选股引擎、三层兜底、双表归档、扣费回测与 Web API 专项测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.ai_agent.bridge import export_pending_ai_pack
from src.backtest.benchmark import BenchmarkStore, DEFAULT_BENCHMARK_SYMBOL
from src.backtest.mainline_evaluator import evaluate_mainline_top10
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings
from src.data.adata_client import ADataClient
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.factors.mainline import MainlineFilterConfig, build_mainline_top15_top10
from src.factors.momentum import compute_cross_section_momentum
from src.web.app import create_app
from src.web.service import DashboardService


def _make_settings(tmp_path: Path) -> AppSettings:
    """构建完全隔离于临时目录的测试配置。"""
    settings = AppSettings(
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=tmp_path / "portfolio.md",
        trade_log_md_path=tmp_path / "trade_log.md",
        fuyao_api_key="",
        llm_api_key="",
        adata_min_interval_sec=0.0,
    )
    settings.ensure_directories()
    return settings


def _make_synthetic_bars(
    symbol: str,
    dates: pd.DatetimeIndex,
    *,
    base_price: float = 20.0,
    drift: float = 0.004,
    tail5_boost: float = 0.02,
    daily_amount: float = 2.0e8,
    turnover_pct: float = 5.0,
    one_word_last_day: bool = False,
) -> pd.DataFrame:
    """构造单只股票的合成日 K 线（支持控制末端涨幅、股价、成交额与一字涨停）。"""
    n = len(dates)
    closes = np.zeros(n, dtype=np.float64)
    opens = np.zeros(n, dtype=np.float64)
    highs = np.zeros(n, dtype=np.float64)
    lows = np.zeros(n, dtype=np.float64)
    vols = np.zeros(n, dtype=np.float64)
    amts = np.zeros(n, dtype=np.float64)
    trs = np.full(n, float(turnover_pct), dtype=np.float64)

    px = float(base_price)
    for i in range(n):
        step = tail5_boost if i >= n - 5 else drift
        prev = px
        px = round(max(1.0, prev * (1.0 + step)), 3)
        o = round(prev * (1.0 + step * 0.3), 3)
        h = round(max(o, px) * 1.018, 3)
        l = round(min(o, px) * 0.985, 3)
        if one_word_last_day and i == n - 1:
            px = round(prev * 1.10, 3)
            o = h = l = px
            trs[i] = 0.5
        opens[i] = o
        highs[i] = h
        lows[i] = l
        closes[i] = px
        amts[i] = float(daily_amount)
        vols[i] = max(100.0, amts[i] / max(px, 0.1))

    return pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": amts,
            "turnover_rate": trs,
        }
    )


def test_concept_constituents_three_tier_fallback(tmp_path: Path) -> None:
    """验证成分股三层兜底：L1 重试 → L2 东财同名/去后缀匹配 → L3 历史缓存回退 → 全空标注。"""
    cache = DailyLocalCache(tmp_path / "cache")
    # 预先写入历史日期缓存供 L3 命中
    hist_df = pd.DataFrame({"stock_code": ["600584", "002156"]})
    cache.set_dataframe("adata", "constituent_ths_885980", hist_df, cache_date="2026-12-01")

    call_counter = {"886001": 0}

    class _FakeInfo:
        def all_concept_code_east(self) -> pd.DataFrame:
            return pd.DataFrame(
                [
                    {"index_code": "BK0999", "name": "国家大基金概念"},
                ]
            )

        def concept_constituent_ths(self, index_code: str) -> pd.DataFrame:
            if index_code == "886001":
                call_counter["886001"] += 1
                # 第 1 次拉空，第 2 次重试成功
                if call_counter["886001"] == 1:
                    return pd.DataFrame()
                return pd.DataFrame({"stock_code": ["600410", "000158"]})
            return pd.DataFrame()

        def concept_constituent_east(self, index_code: str) -> pd.DataFrame:
            if index_code == "BK0999":
                return pd.DataFrame({"stock_code": ["603928", "603236"]})
            return pd.DataFrame()

    class _FakeStock:
        info = _FakeInfo()

    class _FakeAdata:
        stock = _FakeStock()

    client = ADataClient(cache=cache, min_interval_sec=0.0, adata_module=_FakeAdata())
    east_holder: Dict[str, Any] = {}

    # L1：同花顺重试成功
    s1, st1 = client.get_concept_constituents_with_fallback(
        "886001", "华为昇腾", cache_date="2026-12-03", east_maps_holder=east_holder
    )
    assert st1 == "ths"
    assert s1 == ["600410.SH", "000158.SZ"]

    # L2：同花顺两次空 -> 东财去后缀标准化匹配（国家大基金持股 <-> 国家大基金概念）
    s2, st2 = client.get_concept_constituents_with_fallback(
        "885893", "国家大基金持股", cache_date="2026-12-03", east_maps_holder=east_holder
    )
    assert st2 == "east_fallback"
    assert s2 == ["603928.SH", "603236.SH"]

    # L3：同花顺和东财皆空 -> 命中 2026-12-01 历史缓存
    s3, st3 = client.get_concept_constituents_with_fallback(
        "885980", "华为鲲鹏", cache_date="2026-12-03", east_maps_holder=east_holder
    )
    assert st3 == "cache_fallback"
    assert s3 == ["600584.SH", "002156.SZ"]

    # 彻底无数据 -> empty
    s4, st4 = client.get_concept_constituents_with_fallback(
        "889999", "完全不存在概念", cache_date="2026-12-03", east_maps_holder=east_holder
    )
    assert st4 == "empty"
    assert s4 == []


def test_build_mainline_top15_top10_filters_scoring_and_cross_resonance(tmp_path: Path) -> None:
    """验证主板实战准入底线、四维排序、V2 显性打标、扫雷缓存只读复用与跨主线共振计数。"""
    settings = _make_settings(tmp_path)
    dates = pd.bdate_range("2026-07-01", periods=95)
    as_of = dates[-1].strftime("%Y-%m-%d")

    dfs: List[pd.DataFrame] = []
    names: Dict[str, str] = {}
    # 12 只合规主板股（含 2 只跨两条主线的核心股）
    for i in range(12):
        sym = f"6001{i:02d}.SH"
        names[sym] = f"主线股{i:02d}"
        dfs.append(
            _make_synthetic_bars(
                sym,
                dates,
                base_price=15.0 + i * 2.0,
                drift=0.003 + i * 0.0004,
                tail5_boost=0.015 + i * 0.004,
                daily_amount=3.5e8,
                turnover_pct=6.5 if i != 11 else 18.0,  # 第 11 只故意超高换手触发非V2标签
            )
        )
    # 不合规对照标的：创业板、ST、超价>155元、低流动性<5000万、无量一字板
    dfs.append(_make_synthetic_bars("300100.SZ", dates, base_price=25.0, tail5_boost=0.06))
    names["300100.SZ"] = "创业龙头"
    dfs.append(_make_synthetic_bars("600901.SH", dates, base_price=12.0, tail5_boost=0.05))
    names["600901.SH"] = "*ST雷股"
    dfs.append(_make_synthetic_bars("600902.SH", dates, base_price=190.0, drift=0.0, tail5_boost=0.02))
    names["600902.SH"] = "高价中军"
    dfs.append(_make_synthetic_bars("600903.SH", dates, base_price=10.0, daily_amount=2.0e7, tail5_boost=0.05))
    names["600903.SH"] = "僵尸微盘"
    dfs.append(_make_synthetic_bars("600904.SH", dates, base_price=18.0, one_word_last_day=True))
    names["600904.SH"] = "一字板股"

    bars_df = pd.concat(dfs, ignore_index=True)

    # 概念 A 含 12 只合规股 + 5 只不合规对照股（应滤掉 5 只，截断 Top 10）
    concept_a_syms = [f"6001{i:02d}.SH" for i in range(12)] + [
        "300100.SZ", "600901.SH", "600902.SH", "600903.SH", "600904.SH"
    ]
    # 概念 B 含 600110.SH 和 600111.SH 两只跨主线共振股 + 600109.SH
    concept_b_syms = ["600110.SH", "600111.SH", "600109.SH"]
    hot_concept_map: Dict[str, List[str]] = {}
    for s in concept_a_syms:
        hot_concept_map.setdefault(s, []).append("存储芯片")
    for s in concept_b_syms:
        hot_concept_map.setdefault(s, []).append("先进封装")

    top_concepts = [
        {"index_code": "886042", "name": "存储芯片", "ret_5d_pct": 18.5, "source_status": "ths"},
        {"index_code": "886009", "name": "先进封装", "ret_5d_pct": 14.2, "source_status": "east_fallback"},
    ]
    mom_df = compute_cross_section_momentum(
        daily_df=bars_df,
        as_of_date=as_of,
        hot_concept_map=hot_concept_map,
        scoring_mode="v2_trend",
    )

    # 预写一只股票当日扫雷黄牌缓存，验证只读复用
    cache = DailyLocalCache(settings.cache_dir)
    cache.set_dataframe(
        "adata",
        "mine_clearance_tdx_600110",
        pd.DataFrame([{"score": 62.0, "f_type": "经营提示", "s_type": "应收账款偏高"}]),
        cache_date=as_of,
    )

    res = build_mainline_top15_top10(
        as_of_date=as_of,
        bars_df=bars_df,
        momentum_df=mom_df,
        top_concepts=top_concepts,
        hot_concept_map=hot_concept_map,
        concept_constituents_map={"存储芯片": concept_a_syms, "先进封装": concept_b_syms},
        stock_names=names,
        settings=settings,
        mainline_cfg=MainlineFilterConfig(per_concept_top_n=10),
        cache=cache,
    )

    assert res["concept_count"] == 2
    c_a = res["concepts"][0]
    c_b = res["concepts"][1]
    assert c_a["concept_name"] == "存储芯片"
    assert c_a["top10_count"] == 10
    assert c_a["qualified_count"] == 12
    assert c_b["concept_name"] == "先进封装"
    assert c_b["top10_count"] == 3
    assert c_b["source_status"] == "east_fallback"

    # 不合规 5 只股绝不能出现在任何概念 Top 10 中
    all_out_syms = {it["symbol"] for it in res["flat_records"]}
    for bad in ("300100.SZ", "600901.SH", "600902.SH", "600903.SH", "600904.SH"):
        assert bad not in all_out_syms

    # 跨主线共振股 600110.SH / 600111.SH 应标记 cross_concept_count == 2 并排在跨主线共振总榜前列
    leaders_by_sym = {x["symbol"]: x for x in res["cross_concept_leaders"]}
    assert leaders_by_sym["600110.SH"]["cross_concept_count"] == 2
    assert leaders_by_sym["600110.SH"]["mine_risk_tier"] == "yellow_warn"
    assert leaders_by_sym["600110.SH"]["mine_score"] == 62.0
    # 高换手 18% 的 600111.SH 不被淘汰但显性标出非 V2 风险标签
    assert leaders_by_sym["600111.SH"]["v2_qualified"] is False
    assert any("高换手" in t for t in leaders_by_sym["600111.SH"]["v2_reject_tags"])


def test_sqlite_persistence_zero_lookahead_and_mainline_backtest(tmp_path: Path) -> None:
    """验证 SQLite 双表幂等归档、零未来函数连榜/频次统计与主线 Top 10 扣费追踪回测。"""
    settings = _make_settings(tmp_path)
    repo = RecommendationRepository(settings.sqlite_path)
    pstore = ParquetDuckDBStore(settings.daily_bars_dir)
    bstore = BenchmarkStore.from_settings(settings)

    dates = pd.bdate_range("2026-10-01", periods=45)
    d1, d2, d3 = dates[20].strftime("%Y-%m-%d"), dates[21].strftime("%Y-%m-%d"), dates[22].strftime("%Y-%m-%d")

    # 写入 3 只主板测试股与基准指数日线（后续 20+ 交易日可用于 T+3 & Hybrid 结算）
    s_a = _make_synthetic_bars("600101.SH", dates, base_price=20.0, drift=0.012, tail5_boost=0.01)
    s_b = _make_synthetic_bars("600102.SH", dates, base_price=30.0, drift=-0.015, tail5_boost=-0.01)
    s_c = _make_synthetic_bars("600103.SH", dates, base_price=18.0, drift=0.008, tail5_boost=0.01)
    pstore.upsert_daily_bars(pd.concat([s_a, s_b, s_c], ignore_index=True))

    bench_df = _make_synthetic_bars(DEFAULT_BENCHMARK_SYMBOL, dates, base_price=3800.0, drift=0.001, tail5_boost=0.001)
    bstore.save_bars(bench_df, symbol=DEFAULT_BENCHMARK_SYMBOL)

    def _px(df: pd.DataFrame, dt_str: str) -> float:
        return float(df.loc[df["dt"] == pd.Timestamp(dt_str), "close"].iloc[0])

    # 落库 Day 1、Day 2、Day 3
    for dt_str, has_c2 in ((d1, True), (d2, True), (d3, False)):
        concepts_day = [
            {
                "concept_code": "886042",
                "concept_name": "存储芯片",
                "concept_rank": 1,
                "ret_5d_pct": 22.0,
                "constituent_total": 100,
                "mainboard_count": 40,
                "qualified_count": 20,
                "top10_count": 2,
                "source_status": "ths",
                "items": [
                    {
                        "symbol": "600101.SH",
                        "stock_name": "存储龙头A",
                        "rank_in_concept": 1,
                        "mainline_score": 88.5,
                        "close_price": _px(s_a, dt_str),
                        "pct_chg_1d": 2.1,
                        "ret_5d_pct": 11.2,
                        "rps_5": 92.0,
                        "rps_20": 95.0,
                        "rps_60": 88.0,
                        "v2_qualified": True,
                        "v2_reject_tags": ["V2低吸达标"],
                        "cross_concept_count": 2 if has_c2 else 1,
                        "top10_concepts": ["存储芯片", "先进封装"] if has_c2 else ["存储芯片"],
                        "planned_shares": 800,
                        "capital_utilization_pct": 0.85,
                    },
                    {
                        "symbol": "600102.SH",
                        "stock_name": "存储弱势B",
                        "rank_in_concept": 5,
                        "mainline_score": 71.0,
                        "close_price": _px(s_b, dt_str),
                        "pct_chg_1d": -1.2,
                        "ret_5d_pct": 3.0,
                        "rps_5": 70.0,
                        "rps_20": 72.0,
                        "rps_60": 60.0,
                        "v2_qualified": False,
                        "v2_reject_tags": ["RPS20<80"],
                        "cross_concept_count": 1,
                        "top10_concepts": ["存储芯片"],
                        "planned_shares": 600,
                        "capital_utilization_pct": 0.88,
                    },
                ],
            }
        ]
        if has_c2:
            concepts_day.append(
                {
                    "concept_code": "886009",
                    "concept_name": "先进封装",
                    "concept_rank": 2,
                    "ret_5d_pct": 19.0,
                    "constituent_total": 80,
                    "mainboard_count": 30,
                    "qualified_count": 15,
                    "top10_count": 2,
                    "source_status": "ths",
                    "items": [
                        {
                            "symbol": "600101.SH",
                            "stock_name": "存储龙头A",
                            "rank_in_concept": 2,
                            "mainline_score": 86.0,
                            "close_price": _px(s_a, dt_str),
                            "v2_qualified": True,
                            "v2_reject_tags": ["V2低吸达标"],
                            "cross_concept_count": 2,
                            "top10_concepts": ["存储芯片", "先进封装"],
                            "planned_shares": 800,
                            "capital_utilization_pct": 0.85,
                        },
                        {
                            "symbol": "600103.SH",
                            "stock_name": "封装补涨C",
                            "rank_in_concept": 8,
                            "mainline_score": 68.0,
                            "close_price": _px(s_c, dt_str),
                            "v2_qualified": False,
                            "v2_reject_tags": ["非多头/刚启动"],
                            "cross_concept_count": 1,
                            "top10_concepts": ["先进封装"],
                            "planned_shares": 1000,
                            "capital_utilization_pct": 0.90,
                        },
                    ],
                }
            )
        repo.save_hot_concept_top10_snapshot(dt_str, concepts_day)

    # 验证同日幂等覆写不产生重复行
    assert repo.list_hot_concept_dates() == [d3, d2, d1]

    # 严格零未来函数校验：看 d2 时存储芯片只能是连榜 2 天（绝不能看到 d3 的第 3 天）
    snap_d2 = repo.get_hot_concept_snapshot(as_of_date=d2)
    assert snap_d2["status"] == "ok"
    c_map_d2 = {c["concept_name"]: c for c in snap_d2["concepts"]}
    assert c_map_d2["存储芯片"]["appear_10d"] == 2
    assert c_map_d2["存储芯片"]["streak_days"] == 2
    assert c_map_d2["存储芯片"]["items"][0]["appear_10d_in_concept"] == 2

    # 看 d3 时存储芯片连榜 3 天，且历史退榜的先进封装在 10 日霸榜榜中仍可见
    snap_d3 = repo.get_hot_concept_snapshot(as_of_date=d3)
    assert snap_d3["concepts"][0]["streak_days"] == 3
    lb_names = [x["concept_name"] for x in snap_d3["concept_leaderboard_10d"]]
    assert lb_names == ["存储芯片", "先进封装"]

    # 验证主线 Top 10 扣费追踪回测（按 (date, symbol) 去重：d1=3只, d2=3只, d3=2只 => 共 8 条去重信号，原始 10 行）
    bt = evaluate_mainline_top10(
        settings=settings,
        repository=repo,
        parquet_store=pstore,
        benchmark_store=bstore,
        entry_mode="next_open",
        lookback_days=20,
    )
    assert bt["status"] == "ok"
    assert bt["raw_rows_count"] == 10
    assert bt["dedup_signals_count"] == 8
    assert bt["overall"]["t3"]["evaluated_count"] == 8
    v2_groups = {g["group_key"]: g for g in bt["by_v2_qualified"]}
    # 600101.SH（持续上涨，V2达标）3 笔应全胜，600102.SH（持续下跌，非V2）拉低非V2均收益
    assert v2_groups["v2_pass"]["t3"]["evaluated_count"] == 3
    assert v2_groups["v2_pass"]["t3"]["win_rate_pct"] == 100.0
    assert v2_groups["v2_pass"]["t3"]["avg_return_pct"] > v2_groups["v2_non_pass"]["t3"]["avg_return_pct"]
    assert len(bt["by_concept_rank"]) == 3
    assert len(bt["by_cross_resonance"]) == 3
    assert len(bt["by_concept_persistence"]) == 3


def test_web_api_and_bridge_mainline_context_integration(tmp_path: Path) -> None:
    """验证 /api/mainline/top15、/api/mainline/refresh、/api/backtest/mainline 与 pending_ai_pack 背景注入。"""
    settings = _make_settings(tmp_path)
    dates = pd.bdate_range("2026-08-01", periods=80)
    as_of = dates[-1].strftime("%Y-%m-%d")

    pstore = ParquetDuckDBStore(settings.daily_bars_dir)
    bars_list = [
        _make_synthetic_bars(f"6002{i:02d}.SH", dates, base_price=22.0 + i, drift=0.005, tail5_boost=0.02 + i * 0.002)
        for i in range(6)
    ]
    pstore.upsert_daily_bars(pd.concat(bars_list, ignore_index=True))

    # 构造离线缓存的热门概念，使 /api/mainline/refresh 可在纯离线模式下完整走通
    cache = DailyLocalCache(settings.cache_dir)
    syms = [f"6002{i:02d}.SH" for i in range(6)]
    cache.set_json(
        "adata",
        "hot_concepts_top15",
        {
            "as_of_date": as_of,
            "top_concepts": [
                {"index_code": "886058", "name": "华为昇腾", "ret_5d_pct": 25.0, "constituent_total": 6, "source_status": "ths"},
                {"index_code": "886042", "name": "存储芯片", "ret_5d_pct": 20.5, "constituent_total": 3, "source_status": "ths"},
            ],
            "symbol_concepts": {
                syms[0]: ["华为昇腾", "存储芯片"],
                syms[1]: ["华为昇腾", "存储芯片"],
                syms[2]: ["华为昇腾", "存储芯片"],
                syms[3]: ["华为昇腾"],
                syms[4]: ["华为昇腾"],
                syms[5]: ["华为昇腾"],
            },
            "concept_constituents": {
                "华为昇腾": syms,
                "存储芯片": syms[:3],
            },
        },
        cache_date=as_of,
    )

    svc = DashboardService(settings=settings)
    app = create_app(settings=settings, service=svc)
    client = TestClient(app)

    # 1. 触发轻量离线刷新并落库双表
    r_ref = client.post("/api/mainline/refresh", json={"as_of_date": as_of, "offline": True})
    assert r_ref.status_code == 200
    d_ref = r_ref.json()
    assert d_ref["status"] == "ok"
    assert d_ref["summary"]["concept_count"] == 2
    assert d_ref["summary"]["unique_symbols_count"] == 6
    assert d_ref["summary"]["multi_concept_symbols_count"] == 3
    assert d_ref["refresh_meta"]["saved_concept_rows"] == 2
    assert d_ref["refresh_meta"]["saved_stock_rows"] == 9

    # 2. 查询 /api/mainline/top15（含按概念筛选与 chart_url 补齐）
    r_get = client.get(f"/api/mainline/top15?as_of_date={as_of}&concept=存储芯片")
    assert r_get.status_code == 200
    d_get = r_get.json()
    assert d_get["selected_concept"] == "存储芯片"
    assert len(d_get["selected_items"]) == 3
    assert d_get["selected_items"][0]["chart_url"].startswith("/api/stocks/")

    # 3. 查询 /api/overview 应带出 mainline_summary 和增强后的 hot_concepts_top15
    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["mainline_summary"]["has_data"] is True
    assert ov["mainline_summary"]["concept_count"] == 2
    assert len(ov["hot_concepts_top15"]) == 2
    assert ov["hot_concepts_top15"][0]["top10_count"] == 6

    # 4. 查询 /api/backtest/mainline（单日归档无后续行情，应优雅提示待满期结算）
    r_bt = client.get("/api/backtest/mainline?entry_mode=next_open")
    assert r_bt.status_code == 200
    d_bt = r_bt.json()
    assert d_bt["status"] == "ok"
    assert d_bt["dedup_signals_count"] == 6
    assert d_bt["overall"]["t3"]["evaluated_count"] == 0
    assert "待后续交易日" in d_bt["message"]

    # 5. 验证 pending_ai_pack.json 仅注入精简 mainline_context 背景，不硬塞主线股进 items
    pack_res = export_pending_ai_pack(
        candidates=[
            {
                "rank": 1,
                "symbol": syms[0],
                "name": "测试票0",
                "latest_date": as_of,
                "latest_close": 25.0,
                "pct_chg_1d": 2.0,
                "final_score": 85.0,
                "scores": {"momentum_gene_score": 85.0, "flow_resonance_score": 80.0, "czsc_score": 80.0, "cyq_score": 80.0},
            }
        ],
        settings=settings,
        ai_top_n=1,
        as_of_date=as_of,
        offline=True,
        parquet_store=pstore,
    )
    pack_obj = json.loads(Path(pack_res["output_path"]).read_text(encoding="utf-8"))
    assert len(pack_obj["items"]) == 1
    ml_ctx = pack_obj["mainline_context"]
    assert ml_ctx["available"] is True
    assert len(ml_ctx["top15_concepts"]) == 2
    assert len(ml_ctx["cross_concept_top5"]) == 5
    assert ml_ctx["cross_concept_top5"][0]["cross_concept_count"] == 2


def test_ths_concept_index_code_historical_backfill(tmp_path: Path) -> None:
    """验证同花顺问财概念指数接口返回 index_code 全空时，能零前视从历史缓存回填并修复当日残缺缓存。"""
    from src.data.rate_limit import today_shanghai_str

    today_dt = today_shanghai_str()
    cache = DailyLocalCache(tmp_path / "cache")

    # 构造严格早于今日的历史健康概念表（含仅见于指数榜的概念及空格差异名 WiFi6）
    hist_df = pd.DataFrame(
        [
            {"index_code": "886058", "name": "华为昇腾", "concept_code": "309001", "source": "同花顺"},
            {"index_code": "885940", "name": "WiFi6", "concept_code": None, "source": "同花顺"},
            {"index_code": "886084", "name": "光纤概念", "concept_code": None, "source": "同花顺"},
        ]
    )
    cache.set_dataframe("adata", "all_concept_code_ths", hist_df, cache_date="2020-01-02")

    # 模拟今日已落盘了一张 index_code 全为 None 的残缺概念表
    broken_today_df = pd.DataFrame(
        [
            {"index_code": None, "name": "华为昇腾", "concept_code": "309001", "source": "同花顺"},
            {"index_code": None, "name": "WiFi 6", "concept_code": "308791", "source": "同花顺"},
        ]
    )
    cache.set_dataframe("adata", "all_concept_code_ths", broken_today_df, cache_date=today_dt)

    class _FakeInfo:
        def all_concept_code_ths(self) -> pd.DataFrame:
            return broken_today_df

        def concept_constituent_ths(self, index_code: str) -> pd.DataFrame:
            if index_code == "886058":
                return pd.DataFrame({"stock_code": ["600584", "002156"]})
            if index_code == "885940":
                return pd.DataFrame({"stock_code": ["600487"]})
            if index_code == "886084":
                return pd.DataFrame({"stock_code": ["600487"]})
            return pd.DataFrame()

        def all_concept_code_east(self) -> pd.DataFrame:
            return pd.DataFrame()

    class _FakeFuyao:
        def fetch_index_daily_bars_batch(self, symbols: List[str], start_date: str, end_date: str) -> Dict[str, pd.DataFrame]:
            assert all(not s.startswith("nan") and not s.startswith("None") for s in symbols)
            assert "886058.TI" in symbols
            assert "885940.TI" in symbols
            assert "886084.TI" in symbols
            dts = pd.bdate_range(end=end_date, periods=7)
            return {
                sym: pd.DataFrame({"dt": dts, "close": np.linspace(1000.0, 1080.0 + idx * 10, len(dts))})
                for idx, sym in enumerate(symbols)
            }

    class _FakeStock:
        info = _FakeInfo()

    class _FakeAdata:
        stock = _FakeStock()

    client = ADataClient(cache=cache, min_interval_sec=0.0, adata_module=_FakeAdata())
    sym_map, meta = client.get_hot_concepts_as_of(
        as_of_date=today_dt,
        top_n=15,
        fuyao_provider=_FakeFuyao(),
        offline=False,
    )
    assert meta["status"] == "ok"
    assert meta["concept_fallback"] is False
    assert len(meta["top_concepts"]) == 3
    assert "600584.SH" in sym_map
    assert "600487.SH" in sym_map

    # 当日缓存应已被自动回填修复并覆盖写盘
    repaired_cached = cache.get_dataframe("adata", "all_concept_code_ths", cache_date=today_dt)
    assert repaired_cached is not None
    assert repaired_cached["index_code"].notna().sum() == 3

