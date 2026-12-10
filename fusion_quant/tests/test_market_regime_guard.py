"""生产级大盘体制满 20 日真 MA20 防呆硬校验专项单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.backtest.benchmark import BenchmarkStore
from src.data.market_regime import (
    BROAD_INDEX_BENCHMARKS,
    MIN_MA20_BARS,
    compute_market_regime_offline,
    evaluate_market_regime_from_bars,
    load_safe_market_regime,
)


def _make_index_bars(symbol: str, dates: pd.DatetimeIndex, start_close: float, step: float) -> pd.DataFrame:
    """构造标准 8 列宽基指数日线 DataFrame。"""
    rows = []
    for i, d in enumerate(dates):
        c = float(start_close + i * step)
        rows.append(
            {
                "symbol": symbol,
                "dt": d,
                "open": c,
                "high": c * 1.005,
                "low": c * 0.995,
                "close": c,
                "volume": 1e9,
                "amount": 1e11,
            }
        )
    return pd.DataFrame(rows)


class TestMarketRegimeMinBarsGuard:
    """校验 src/data/market_regime.py 满 20 根有效 K 线硬校验，杜绝冷启动伪 MA20 误判。"""

    def test_all_indices_under_20_bars_blocked_from_fake_green(self) -> None:
        """全部宽基仅有 1 根或 19 根 K 线时，严禁输出伪绿灯/伪红灯，必须降级为 unavailable。"""
        for n_bars in (1, 19):
            dts = pd.bdate_range("2026-07-13", periods=n_bars)
            bars_map: Dict[str, pd.DataFrame] = {
                sym: _make_index_bars(sym, dts, start_close=3000.0, step=10.0)
                for sym, _ in BROAD_INDEX_BENCHMARKS
            }
            res = evaluate_market_regime_from_bars(bars_map, as_of_date=dts[-1].strftime("%Y-%m-%d"))
            assert MIN_MA20_BARS == 20
            assert res["status"] == "unavailable"
            assert res["level"] == "unknown"
            assert res["color"] == "yellow"
            assert res["label"] == "宽基K线不足"
            assert res["valid_indices"] == 0
            assert res["above_ma20_count"] == 0
            for item in res["indices"]:
                assert item["status"] == "insufficient_bars"
                assert item["above_ma20"] is None
                assert item["ma20"] is None
                assert item["bars_count"] == n_bars
                assert item["required_bars"] == 20

    def test_mixed_maturity_blocks_immature_1bar_indices_from_polluting_regime(self, tmp_path: Path) -> None:
        """1 只宽基满 20 根（下跌）+ 4 只宽基仅 1 根时，严禁被 1 根伪均线拉成 4/5 绿灯。"""
        bstore = BenchmarkStore(tmp_path / "benchmarks")
        dts_long = pd.bdate_range("2026-06-01", periods=50)
        bstore.save_bars(_make_index_bars("000300.SH", dts_long, start_close=5000.0, step=-10.0), "000300.SH")

        dts_short = dts_long[30:]
        for sym in ("000001.SH", "399001.SZ", "399006.SZ", "000905.SH"):
            bstore.save_bars(_make_index_bars(sym, dts_short, start_close=3000.0, step=-8.0), sym)

        day1 = dts_short[0].strftime("%Y-%m-%d")
        # min_valid_indices=2 时因仅 1 只满 20 根，离线安全降级返回 None
        assert compute_market_regime_offline(bstore, as_of_date=day1, min_valid_indices=2) is None

        # min_valid_indices=1 时仅计入已满 20 根的 000300.SH，其余 4 只为 insufficient_bars
        reg_one = compute_market_regime_offline(bstore, as_of_date=day1, min_valid_indices=1)
        assert reg_one is not None
        assert reg_one["valid_indices"] == 1
        assert reg_one["above_ma20_count"] == 0
        assert reg_one["level"] == "weak"
        assert reg_one["color"] == "red"
        insufficient_syms = {it["symbol"] for it in reg_one["indices"] if it["status"] == "insufficient_bars"}
        assert insufficient_syms == {"000001.SH", "399001.SZ", "399006.SZ", "000905.SH"}

        # 第 19 天仍只有 1 只满 20 根
        day19 = dts_short[18].strftime("%Y-%m-%d")
        assert compute_market_regime_offline(bstore, as_of_date=day19, min_valid_indices=2) is None

        # 第 20 天（dts_short[19]）5 只宽基全部满 20 根，正确放行判为 0/5 红灯
        day20 = dts_short[19].strftime("%Y-%m-%d")
        reg_ready = compute_market_regime_offline(bstore, as_of_date=day20, min_valid_indices=2)
        assert reg_ready is not None
        assert reg_ready["status"] == "ok"
        assert reg_ready["valid_indices"] == 5
        assert reg_ready["above_ma20_count"] == 0
        assert reg_ready["level"] == "weak"
        assert reg_ready["color"] == "red"

    def test_nan_closes_counted_strictly_against_min_bars(self) -> None:
        """总行数 21 但含 2 行 NaN 收盘价（实际有效 19 根）时，仍必须拦截为 insufficient_bars。"""
        dts = pd.bdate_range("2026-08-01", periods=21)
        bars_map: Dict[str, pd.DataFrame] = {}
        for sym, _ in BROAD_INDEX_BENCHMARKS:
            df = _make_index_bars(sym, dts, start_close=3000.0, step=5.0)
            df.loc[[2, 5], "close"] = np.nan
            bars_map[sym] = df

        res = evaluate_market_regime_from_bars(bars_map, as_of_date=dts[-1].strftime("%Y-%m-%d"))
        assert res["status"] == "unavailable"
        assert res["valid_indices"] == 0
        assert all(it["status"] == "insufficient_bars" and it["bars_count"] == 19 for it in res["indices"])

    def test_load_safe_market_regime_rejects_immature_cached_json(self, tmp_path: Path) -> None:
        """若旧缓存 JSON 中混入 bars_count < 20 的 ok 条目，load_safe_market_regime 须拒绝复用并回退重算。"""
        data_store = tmp_path / "data_store"
        data_store.mkdir(parents=True, exist_ok=True)
        bstore = BenchmarkStore(data_store / "parquet" / "benchmarks")

        dts = pd.bdate_range("2026-07-01", periods=30)
        for sym, _ in BROAD_INDEX_BENCHMARKS:
            # 真实宽基持续下跌 -> 应为红灯
            bstore.save_bars(_make_index_bars(sym, dts, start_close=4000.0, step=-10.0), sym)

        as_of = dts[-1].strftime("%Y-%m-%d")
        # 故意写入一份被 1 根伪 MA20 污染的假绿灯缓存
        dirty_cache = {
            "status": "ok",
            "level": "strong",
            "color": "green",
            "valid_indices": 5,
            "above_ma20_count": 5,
            "as_of_date": as_of,
            "indices": [
                {"symbol": sym, "status": "ok", "bars_count": 1, "above_ma20": True}
                for sym, _ in BROAD_INDEX_BENCHMARKS
            ],
        }
        (data_store / "market_regime_latest.json").write_text(
            json.dumps(dirty_cache, ensure_ascii=False),
            encoding="utf-8",
        )

        loaded = load_safe_market_regime(data_store, as_of_date=as_of, benchmark_store=bstore)
        assert loaded is not None
        assert loaded["level"] == "weak"
        assert loaded["color"] == "red"
        assert loaded["valid_indices"] == 5
        assert loaded["above_ma20_count"] == 0

    def test_walk_forward_cache_detects_benchmark_coverage_upgrade(self) -> None:
        """补齐宽基历史后，_cache_matches_request 传入新宽基覆盖指纹须识别变更，避免静默沿用残缺体制。"""
        from src.backtest.walk_forward import CACHE_SCHEMA_VERSION, _cache_matches_request

        cdates = ["2026-01-05", "2026-01-06"]
        old_cov = {"000300.SH": {"rows": 126, "min_date": "2026-06-01", "max_date": "2026-12-02"}}
        new_cov = {"000300.SH": {"rows": 303, "min_date": "2025-09-01", "max_date": "2026-12-02"}}
        cached = {
            "meta": {
                "cache_schema_version": CACHE_SCHEMA_VERSION,
                "warmup_days": 60,
                "benchmark_coverage": old_cov,
            },
            "complete_dates": cdates,
        }
        assert _cache_matches_request(cached, 60, cdates, expected_benchmark_coverage=old_cov) is True
        assert _cache_matches_request(cached, 60, cdates, expected_benchmark_coverage=new_cov) is False
