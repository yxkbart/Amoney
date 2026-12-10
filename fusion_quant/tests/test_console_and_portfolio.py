"""交互式控制台 4 项实时操作 API、安全清理保护边界与共享持仓原子记账单元测试。"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ai_agent.news import NewsAggregator
from src.ai_agent.schemas import (
    ActionChecklistItem,
    AIDecisionRecord,
    DecisionDashboardOutput,
    KeyLevels,
    T1ExecutionPlan,
    UMPVerdict,
)
from src.backtest.benchmark import BenchmarkStore
from src.backtest.repository import RecommendationRepository
from src.config import AppSettings
from src.data.normalizer import normalize_kline_df
from src.data.providers.base import MarketDataProvider
from src.data.providers.fuyao_provider import FuyaoProvider, date_to_shanghai_ms
from src.data.providers.router import FailoverMarketDataProvider
from src.data.rate_limit import DailyLocalCache
from src.data.storage import ParquetDuckDBStore
from src.web.app import create_app
from src.web.portfolio import (
    get_portfolio_overview,
    parse_portfolio_md,
    record_trade,
)
from src.web.service import BROAD_INDEX_BENCHMARKS, DashboardService

TZ_SH = timezone(timedelta(hours=8))

SAMPLE_PORTFOLIO_MD = """# 实盘账户持仓与风控档案（Portfolio）

> **最新同步时点**：`2026-11-27 19:30`（实盘账户截图核对同步；中天科技已清仓，当前空仓待机）  
> **账户特征**：主板权限（`60`/`00` 开头）、单笔交易存在 **5 元最低佣金** 约束  

---

## 一、账户资金总览

| 资产项目 | 数值（元） | 占总资产比例 | 备注说明 |
| :--- | :---: | :---: | :--- |
| **最新实盘总资产** | **19,938.20** | `100.0%` | 较昨日净增 |
| **可用资金（含逆回购本金）** | **19,938.20** | **`100.0%`** | 全部现金可用 |
| **持仓总市值** | **0.00** | **`0.0%`** | **当前空仓** |
| **已实现/参考累计盈亏** | **-1,062.96** | **`-32.21%`** | 历史参考累计盈亏 |

---

## 二、当前持仓明细

| 证券代码 | 证券名称 | 所属行业 / 主线 | 持仓 / 可用 | 成本 / 现价 | 持仓市值 | 占总资产比 | 单票处置定性 / 清仓记录 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| — | **当前空仓** | — | `0 / 0 股` | — | `0.00 元` | `0.0%` | 全部资金处于可用状态 |
| `600522.SH` | ~~中天科技~~（已清） | 光通信 / 海缆 | `0 / 0 股` | `33.000 / 22.950` | `0.00 元` | `0.0%` | **11/27 盘中已清仓** |

---

## 三、仓位红线与硬性风控纪律

- **最低 5 元佣金约束**：严禁日内做碎差价 T。
- **单一行业上限**：严控 `≤ 45%`。
"""

SAMPLE_TRADE_LOG_MD = """# 投研决策与个股跟踪日志（Trade Log）

> **格式规范**：按日期倒序记录。

---

## 2026-11-27（历史复盘基准）

- 历史记录必须完整保留，不可被新记账覆盖。
"""


def _make_bars_df(
    symbol: str,
    dates: List[str],
    base: float = 30.0,
    slope: float = 0.05,
    include_turnover: bool = True,
) -> pd.DataFrame:
    """构造具备足够波段与激进高弹性主板特征的模拟日线数据。"""
    n = len(dates)
    x = np.arange(n, dtype=np.float64)
    closes = np.maximum(2.0, base + x * slope + np.sin(x * 0.25) * (base * 0.03))
    if n >= 10:
        closes[-4] = closes[-5] * 1.072
    opens = closes * 0.992
    highs = np.maximum(opens, closes) * 1.032
    lows = np.minimum(opens, closes) * 0.968
    vols = np.full(n, 2.0e7)
    raw = pd.DataFrame(
        {
            "symbol": symbol,
            "dt": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "amount": vols * closes,
            "turnover_rate": np.full(n, 6.2),
        }
    )
    return normalize_kline_df(raw, symbol=symbol, include_turnover_rate=include_turnover)


def _df_to_fuyao_items(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """将标准日线 DataFrame 转为 Fuyao API item[] 列表。"""
    items: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        dt_str = pd.Timestamp(row["dt"]).strftime("%Y-%m-%d")
        items.append(
            {
                "date_ms": date_to_shanghai_ms(dt_str),
                "open_price": float(row["open"]),
                "high_price": float(row["high"]),
                "low_price": float(row["low"]),
                "close_price": float(row["close"]),
                "volume": float(row["volume"]),
                "turnover": float(row["amount"]),
            }
        )
    return items


def _make_mock_settings(tmp_path: Path) -> AppSettings:
    """构建完全隔离的离线测试配置（不加载本地 .env，不触碰真实 portfolio.md）。"""
    pf_path = tmp_path / "portfolio.md"
    tl_path = tmp_path / "trade_log.md"
    pf_path.write_text(SAMPLE_PORTFOLIO_MD, encoding="utf-8")
    tl_path.write_text(SAMPLE_TRADE_LOG_MD, encoding="utf-8")

    cfg = AppSettings(
        _env_file=None,
        data_store_dir=tmp_path / "data_store",
        portfolio_md_path=pf_path,
        trade_log_md_path=tl_path,
        fuyao_api_key="sk-test-offline-key",
        fuyao_min_interval_sec=0.0,
        adata_min_interval_sec=0.0,
    )
    cfg.ensure_directories()
    return cfg


def _make_dummy_rec(symbol: str, as_of_date: str, is_mock: bool) -> AIDecisionRecord:
    dash = DecisionDashboardOutput(
        core_conclusion="主线强势共振且右侧缠论站稳中枢上方，单票满仓执行突破跟随。",
        rating="谨慎看多",
        ai_score=75.0,
        catalysts=["主线动量加速"],
        risk_alerts=["跌破硬止损价无条件离场"],
        key_levels=KeyLevels(support_price=28.0, resistance_price=35.0, stop_loss_price=28.5),
        t1_plan=T1ExecutionPlan(
            entry_mode="breakout_follow",
            position_ratio=1.0,
            planned_shares=600,
            capital_utilization_pct=0.9003,
            trigger_condition="次日平开至高开+3%内放量突破前高单票满仓买入。",
            invalid_condition="若低开低于-2%或放量滞涨则放弃。",
            hard_stop_price=28.5,
            trailing_stop_rule="跌破成本-5%硬止损；浮盈>=6%移至+1%保本；浮盈>=12%回撤4%止盈。",
            time_stop_days=3,
        ),
        action_checklist=[
            ActionChecklistItem(item="满仓手数检查", status="pass", detail="可买 600 股，利用率 90.0%"),
            ActionChecklistItem(item="扫雷排雷", status="pass", detail="安全分达标无重大利空"),
        ],
        news_digest="消息面整体平稳，以主线动量与右侧缠论结构为主导依据。",
    )
    return AIDecisionRecord(
        run_id="mock_run" if is_mock else "real_run",
        as_of_date=as_of_date,
        symbol=symbol,
        stock_name="测试标的",
        ref_close_price=30.0,
        quant_score=72.0,
        llm_rating="谨慎看多",
        final_rating="谨慎看多",
        ai_score=75.0,
        ump_verdict=UMPVerdict(
            status="pass",
            original_rating="谨慎看多",
            final_rating="谨慎看多",
            hits=[],
            summary="UMP 确定性风控全部通过",
        ),
        dashboard=dash,
        news_status="ok",
        news_count=1,
        model_name="mock-llm" if is_mock else "antigravity-gemini",
        prompt_version="v1",
        prompt_hash="hash_test_001",
        is_mock=is_mock,
        created_at="2026-11-27T19:30:00+08:00",
    )


class _StubADataClient:
    """离线通达信扫雷与主线概念/资金流桩对象。"""

    def get_lifting_last_month(self, cache_date: str | None = None) -> pd.DataFrame:
        return pd.DataFrame()

    def get_hot_concepts_as_of(self, as_of_date: str, top_n: int = 15, **kwargs: Any) -> Any:
        return {}, {"concept_fallback": True, "top_concepts": []}

    def get_money_flow_as_of(self, symbols: Any, as_of_date: str, **kwargs: Any) -> Any:
        return {}, {"money_flow_fallback": True}

    def get_float_shares_as_of(self, symbols: Any, as_of_date: str, **kwargs: Any) -> Dict[str, float]:
        return {}

    def get_mine_clearance_summary(
        self,
        symbol: str,
        min_safe_score: float = 70.0,
        cache_date: str | None = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        return {
            "symbol": symbol,
            "status": "ok",
            "score": 92.0,
            "risk_count": 0,
            "has_high_risk": False,
            "severe_hits": [],
            "risk_items": [],
        }


class _StubRouterProvider(MarketDataProvider):
    """离线可控行情源，模拟 Fuyao 返回日 K 与股票列表。"""

    name = "fuyao"
    supports_60m = False

    def __init__(self, bars_by_sym: Dict[str, pd.DataFrame], names: Dict[str, str]) -> None:
        self._bars = bars_by_sym
        self._names = names

    def fetch_daily_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        return self._bars[symbol].copy()

    def fetch_60m_bars(self, symbol: str, start_date: str, end_date: str, adjust: str = "qfq") -> pd.DataFrame:
        raise NotImplementedError

    def fetch_stock_list(self) -> pd.DataFrame:
        return pd.DataFrame([{"symbol": k, "name": v} for k, v in self._names.items()])

    def fetch_trade_calendar(self, start_date: str | None = None, end_date: str | None = None) -> List[str]:
        return []


class TestFuyaoSnapshotsAndIndexBatch:
    """验证 FuyaoProvider 新增行情快照与宽基批量日 K 接口。"""

    def test_fetch_prices_snapshot_and_index_batch(self) -> None:
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-01", periods=30)]
        idx_df_1 = _make_bars_df("000300.SH", dts, base=4000.0, slope=5.0, include_turnover=False)
        idx_df_2 = _make_bars_df("000001.SH", dts, base=3500.0, slope=3.0, include_turnover=False)

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("X-api-key") == "sk-test-key"
            if request.url.path == "/api/a-share/prices/snapshot":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": 1795760000000,
                            "total": 1,
                            "item": [
                                {
                                    "thscode": "600487.SH",
                                    "ticker": "600487",
                                    "last_price": 38.13,
                                    "price_change": 3.47,
                                    "price_change_ratio_pct": 10.01,
                                    "open_price": 35.0,
                                    "high_price": 38.13,
                                    "low_price": 34.8,
                                    "prev_price": 34.66,
                                    "volume": 51200000,
                                    "turnover": 1920000000,
                                }
                            ],
                        },
                    },
                )
            if request.url.path == "/api/a-share-index/prices/historical-batch":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "interval": "1d",
                            "adjust": None,
                            "item": [
                                {"thscode": "000300.SH", "timestamp": 1795760000000, "item": _df_to_fuyao_items(idx_df_1)},
                                {"thscode": "000001.SH", "timestamp": 1795760000000, "item": _df_to_fuyao_items(idx_df_2)},
                            ],
                        },
                    },
                )
            return httpx.Response(404, json={"code": 404, "message": "not found"})

        client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        provider = FuyaoProvider(api_key="sk-test-key", min_interval_sec=0.0, http_client=client)

        snaps = provider.fetch_prices_snapshot(["600487.SH"])
        assert "600487.SH" in snaps
        assert snaps["600487.SH"]["last_price"] == 38.13
        assert snaps["600487.SH"]["price_change_ratio_pct"] == 10.01

        idx_map = provider.fetch_index_daily_bars_batch(["000300.SH", "000001.SH"], "2026-09-01", "2026-11-27")
        assert len(idx_map["000300.SH"]) == 30
        assert len(idx_map["000001.SH"]) == 30
        client.close()


class TestPortfolioParseAndAtomicAccounting:
    """验证根目录 ../portfolio.md 与 ../trade_log.md 解析、实时估值与原子买卖记账。"""

    def test_parse_real_style_empty_portfolio_and_preserve_sections(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)
        doc = parse_portfolio_md(cfg.portfolio_md_path)
        assert doc.exists is True
        assert doc.total_assets == pytest.approx(19938.20)
        assert doc.available_cash == pytest.approx(19938.20)
        assert doc.market_value == pytest.approx(0.0)
        assert doc.realized_pnl == pytest.approx(-1062.96)
        assert len(doc.holdings) == 0
        assert len(doc.closed_raw_rows) == 1
        assert "600522.SH" in doc.closed_raw_rows[0]
        assert "最低 5 元佣金约束" in doc.footer_markdown

    def test_buy_add_partial_sell_and_close_atomic_roundtrip(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)

        # 1. 买入 100 股亨通光电 @ 36.50（触发 5 元最低佣金 + 0.04 过户费 = 5.04）
        r1 = record_trade(
            side="buy",
            symbol="600487",
            price=36.50,
            shares=100,
            name="亨通光电",
            industry="光通信",
            note="回踩 MA5 低吸",
            trade_date="2026-11-30",
            settings=cfg,
        )
        assert r1["trade"]["symbol"] == "600487.SH"
        assert r1["trade"]["fees"]["commission"] == 5.0
        assert r1["trade"]["fees"]["stamp_duty"] == 0.0
        assert r1["portfolio"]["summary"]["position_count"] == 1
        assert r1["portfolio"]["summary"]["available_cash"] == pytest.approx(19938.20 - 3650.0 - r1["trade"]["fees"]["total_fee"])
        assert r1["portfolio"]["holdings"][0]["available_shares"] == 0  # T+1 冻结

        # 2. 资金不足应拒绝买入
        with pytest.raises(ValueError, match="可用资金不足"):
            record_trade(side="buy", symbol="600519.SH", price=1500.0, shares=100, settings=cfg)

        # 3. 加仓 100 股 @ 38.00，核对加权成本与总股数
        r2 = record_trade(
            side="buy",
            symbol="600487.SH",
            price=38.00,
            shares=100,
            note="右侧突破加仓",
            trade_date="2026-12-01",
            settings=cfg,
        )
        assert r2["portfolio"]["holdings"][0]["shares"] == 200
        assert r2["portfolio"]["holdings"][0]["cost_price"] > 37.25

        # 4. 超卖报错
        with pytest.raises(ValueError, match="超过当前持仓"):
            record_trade(side="sell", symbol="600487.SH", price=40.0, shares=300, settings=cfg)

        # 5. 清仓卖出 200 股 @ 41.00（计提佣金 5.0 + 印花税 4.10 + 过户费 0.08 = 9.18）
        r3 = record_trade(
            side="sell",
            symbol="600487.SH",
            price=41.00,
            shares=200,
            note="止盈落袋",
            trade_date="2026-12-02",
            settings=cfg,
        )
        assert r3["trade"]["fees"]["stamp_duty"] == pytest.approx(4.10)
        assert r3["trade"]["realized_pnl_delta"] > 0
        assert r3["portfolio"]["summary"]["position_count"] == 0

        # 6. 验证 portfolio.md 保留原有清仓行 + 新增清仓行 + 第三节风控正文未损坏
        pf_text = cfg.portfolio_md_path.read_text(encoding="utf-8")
        assert "~~亨通光电~~（已清）" in pf_text
        assert "~~中天科技~~（已清）" in pf_text
        assert "最低 5 元佣金约束" in pf_text

        # 7. 验证 trade_log.md 顶部插入了成交日志且历史基准日志 100% 保留
        tl_text = cfg.trade_log_md_path.read_text(encoding="utf-8")
        assert "2026-12-02（实盘成交记账）" in tl_text
        assert "600487.SH" in tl_text
        assert "历史记录必须完整保留，不可被新记账覆盖。" in tl_text
        assert tl_text.index("2026-12-02") < tl_text.index("2026-11-27（历史复盘基准）")

    def test_portfolio_live_quotes_via_fuyao_snapshot(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)
        record_trade(
            side="buy",
            symbol="600487.SH",
            price=36.00,
            shares=100,
            name="亨通光电",
            settings=cfg,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "message": "success",
                    "data": {
                        "timestamp": 1795800000000,
                        "item": [
                            {
                                "thscode": "600487.SH",
                                "last_price": 40.00,
                                "price_change_ratio_pct": 5.26,
                            }
                        ],
                    },
                },
            )

        client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, http_client=client)
        overview = get_portfolio_overview(settings=cfg, refresh_quotes=True, fuyao_provider=fuyao)
        client.close()

        assert overview["quote_status"] == "live_fuyao"
        assert overview["holdings"][0]["current_price"] == pytest.approx(40.0)
        assert overview["holdings"][0]["market_value"] == pytest.approx(4000.0)
        assert overview["summary"]["unrealized_pnl"] > 380.0


class TestConsoleInteractiveAPIs:
    """验证 4 项实时交互 API（checkup / refresh-market / cleanup / run-batch）与持仓端点。"""

    def test_checkup_action_generates_chart_and_metrics(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=130)]
        stock_df = _make_bars_df("600487.SH", dts, base=32.0, slope=0.06)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/a-share/valuations/snapshot":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": 1795760000000,
                            "item": [
                                {
                                    "thscode": "600487.SH",
                                    "name": "亨通光电",
                                    "pe_ttm": 13.4,
                                    "pe_mrq": 10.5,
                                    "pb_mrq": 2.45,
                                    "ps_ttm": 1.32,
                                    "pcf_ttm": 18.2,
                                }
                            ],
                        },
                    },
                )
            if request.url.path == "/api/a-share/prices/snapshot":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": 1795760000000,
                            "item": [{"thscode": "600487.SH", "last_price": 38.13, "price_change_ratio_pct": 10.01}],
                        },
                    },
                )
            return httpx.Response(404, json={"code": 404, "message": "not found"})

        http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, http_client=http_client)
        router = FailoverMarketDataProvider([_StubRouterProvider({"600487.SH": stock_df}, {"600487.SH": "亨通光电"})])
        svc = DashboardService(
            settings=cfg,
            fuyao_provider=fuyao,
            router=router,
            adata_client=_StubADataClient(),  # type: ignore[arg-type]
        )
        client = TestClient(create_app(settings=cfg, service=svc))

        resp = client.post("/api/actions/checkup", json={"symbol": "600487", "refresh": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["symbol"] == "600487.SH"
        assert body["name"] == "亨通光电"
        assert body["provider_used"] == "fuyao"
        assert body["valuation"]["pe_ttm"] == 13.4
        assert body["mine_clearance"]["score"] == 92.0
        assert "cyq" in body["factors"]
        assert "daily" in body["czsc"]
        assert body["chart_url"].startswith("/charts/600487_SH_")

        # 确认离线 HTML 图可被安全托管访问
        chart_resp = client.get(body["chart_url"])
        assert chart_resp.status_code == 200
        assert "lightweight-charts" in chart_resp.text
        http_client.close()

    @pytest.mark.parametrize(
        "above_flags,expected_level,expected_color",
        [
            ([True, True, True, True, True], "strong", "green"),
            ([True, True, True, False, False], "neutral", "yellow"),
            ([False, False, False, False, False], "weak", "red"),
        ],
    )
    def test_refresh_market_regime_green_yellow_red(
        self,
        tmp_path: Path,
        above_flags: List[bool],
        expected_level: str,
        expected_color: str,
    ) -> None:
        cfg = _make_mock_settings(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-08-01", periods=65)]

        batch_groups: List[Dict[str, Any]] = []
        for (sym, _cname), is_up in zip(BROAD_INDEX_BENCHMARKS, above_flags):
            slope = 8.0 if is_up else -8.0
            base = 3500.0 if is_up else 4500.0
            df = _make_bars_df(sym, dts, base=base, slope=slope, include_turnover=False)
            batch_groups.append(
                {
                    "thscode": sym,
                    "timestamp": 1795760000000,
                    "item": _df_to_fuyao_items(df),
                }
            )

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/a-share-index/prices/historical-batch"
            return httpx.Response(
                200,
                json={"code": 0, "message": "success", "data": {"interval": "1d", "adjust": None, "item": batch_groups}},
            )

        http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, http_client=http_client)
        svc = DashboardService(settings=cfg, fuyao_provider=fuyao)
        client = TestClient(create_app(settings=cfg, service=svc))

        resp = client.post("/api/actions/refresh-market", json={"offline": False})
        assert resp.status_code == 200
        data = resp.json()
        assert data["level"] == expected_level
        assert data["color"] == expected_color
        assert data["above_ma20_count"] == sum(above_flags)
        assert data["valid_indices"] == 5

        # 确认结果落盘并能从 /api/overview 回显
        ov = client.get("/api/overview").json()
        assert ov["market_regime"]["level"] == expected_level
        assert ov["market_regime"]["color"] == expected_color
        http_client.close()

    def test_cleanup_protects_real_parquet_and_real_recommendations(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)

        # 1. 写入真实日线 Parquet（最近 5 个交易日：11-23 ~ 11-27）与沪深 300 基准
        trade_dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
        p_store = ParquetDuckDBStore(cfg.daily_bars_dir)
        p_store.upsert_daily_bars(_make_bars_df("600487.SH", trade_dates, base=35.0))
        b_store = BenchmarkStore(cfg.benchmarks_dir)
        b_store.save_bars(_make_bars_df("000300.SH", trade_dates, base=4000.0, include_turnover=False), "000300.SH")

        # 2. 写入 5 天的按日缓存目录
        cache = DailyLocalCache(cfg.cache_dir)
        for d in trade_dates:
            cache.set_json("fuyao", "stock_list", {"d": d}, cache_date=d)

        # 3. 写入 5 个日期的离线 HTML 图表（其中 11-23 和 11-24 超过近 3 个交易日）
        for d in trade_dates:
            (cfg.charts_dir / f"600487_SH_{d}.html").write_text(f"<html>chart {d}</html>", encoding="utf-8")

        # 4. SQLite 同时写入 1 条真实推荐（is_mock=0）和 1 条演练推荐（is_mock=1）及其 evals
        repo = RecommendationRepository(cfg.sqlite_path)
        real_ids = repo.save_recommendations([_make_dummy_rec("600487.SH", "2026-11-27", is_mock=False)])
        mock_ids = repo.save_recommendations([_make_dummy_rec("600519.SH", "2026-11-27", is_mock=True)])
        repo.upsert_evaluations(
            [
                {"rec_id": real_ids[0], "horizon_days": 3, "entry_mode": "next_open", "status": "pending_future_bars"},
                {"rec_id": mock_ids[0], "horizon_days": 3, "entry_mode": "next_open", "status": "pending_future_bars"},
            ]
        )

        # 5. 第一次清理：clear_mock_recs=False，仅清旧缓存与 3 日前旧图
        client = TestClient(create_app(settings=cfg))
        r1 = client.post("/api/actions/cleanup", json={"keep_chart_days": 3, "keep_cache_days": 3, "clear_mock_recs": False})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["cache_cleanup"]["deleted_dirs"] == 2
        assert d1["chart_cleanup"]["deleted_files"] == 2
        assert d1["chart_cleanup"]["kept_files"] == 3
        assert d1["chart_cleanup"]["chart_cutoff_date"] == "2026-11-25"
        assert not (cfg.charts_dir / "600487_SH_2026-11-23.html").exists()
        assert not (cfg.charts_dir / "600487_SH_2026-11-24.html").exists()
        assert (cfg.charts_dir / "600487_SH_2026-11-25.html").exists()
        assert (cfg.charts_dir / "600487_SH_2026-11-27.html").exists()
        # 此时真实与 Mock 推荐均保留
        assert len(repo.list_recommendations(include_mock=True)) == 2

        # 6. 第二次清理：clear_mock_recs=True，仅清除 is_mock=1，真实推荐与真实 Parquet 100% 完好
        r2 = client.post("/api/actions/cleanup", json={"keep_chart_days": 3, "keep_cache_days": 3, "clear_mock_recs": True})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["mock_cleanup"]["deleted_recommendations"] == 1
        assert d2["mock_cleanup"]["deleted_evals"] == 1
        assert d2["mock_cleanup"]["remaining_real_recommendations"] == 1
        assert d2["protected"]["parquet_untouched"] is True

        # 验证数据库只剩真实推荐且 Parquet 完好无损
        remaining = repo.list_recommendations(include_mock=True)
        assert len(remaining) == 1
        assert remaining[0]["is_mock"] is False
        assert remaining[0]["symbol"] == "600487.SH"
        assert len(p_store.query_daily_bars(symbols=["600487.SH"])) == 5
        assert len(b_store.load_bars("000300.SH")) == 5

    def test_run_batch_background_job_and_polling(self, tmp_path: Path) -> None:
        cfg = _make_mock_settings(tmp_path)
        dts = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-05-01", periods=130)]
        bars_map = {
            "600487.SH": _make_bars_df("600487.SH", dts, base=32.0, slope=0.06),
            "600030.SH": _make_bars_df("600030.SH", dts, base=24.0, slope=0.05),
        }
        names_map = {"600487.SH": "亨通光电", "600030.SH": "中信证券"}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/a-share/valuations/snapshot":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "timestamp": 1795760000000,
                            "item": [
                                {"thscode": "600487.SH", "name": "亨通光电", "pe_ttm": 13.4, "pb_mrq": 2.4},
                                {"thscode": "600030.SH", "name": "中信证券", "pe_ttm": 10.8, "pb_mrq": 1.3},
                            ],
                        },
                    },
                )
            if request.url.path == "/api/a-share/special-data/anomaly-analysis-stock":
                return httpx.Response(200, json={"code": 0, "message": "success", "data": {"timestamp": 1795760000000, "item": []}})
            if request.url.path == "/api/news/stock/timeline-list":
                return httpx.Response(
                    200,
                    json={
                        "code": 0,
                        "message": "success",
                        "data": {
                            "items": [
                                {
                                    "title": "行业景气度持续提升",
                                    "publish_time_ms": date_to_shanghai_ms(dts[-1]),
                                    "source": "同花顺快讯",
                                }
                            ]
                        },
                    },
                )
            return httpx.Response(404, json={"code": 404, "message": "not found"})

        http_client = httpx.Client(base_url="https://fuyao.aicubes.cn", transport=httpx.MockTransport(handler))
        fuyao = FuyaoProvider(api_key="sk-test", min_interval_sec=0.0, http_client=http_client)
        router = FailoverMarketDataProvider([_StubRouterProvider(bars_map, names_map)])
        news_agg = NewsAggregator(cache=DailyLocalCache(cfg.cache_dir), fuyao_provider=fuyao)
        svc = DashboardService(
            settings=cfg,
            fuyao_provider=fuyao,
            router=router,
            adata_client=_StubADataClient(),  # type: ignore[arg-type]
            news_aggregator=news_agg,
        )
        client = TestClient(create_app(settings=cfg, service=svc))

        start_resp = client.post(
            "/api/actions/run-batch",
            json={"symbols": ["600487.SH", "600030.SH"], "top_n": 2, "ai_top": 2, "export_charts": 1},
        )
        assert start_resp.status_code == 200
        job_id = start_resp.json()["job_id"]

        final_job: Dict[str, Any] = {}
        for _ in range(80):
            poll_resp = client.get(f"/api/actions/jobs/{job_id}")
            assert poll_resp.status_code == 200
            final_job = poll_resp.json()
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert final_job["status"] == "completed", f"后台跑批失败: {final_job}"
        assert final_job["progress_pct"] == 100
        pack_path = Path(final_job["result"]["step3_bridge_export"]["output_path"])
        assert pack_path.exists()
        pack_data = json.loads(pack_path.read_text(encoding="utf-8"))
        assert pack_data["candidate_count"] == 2
        assert pack_data["fuyao_enrichment"]["valuation_count"] == 2

        # 顺带验证 /api/portfolio/trade REST 接口与未知 job_id 404
        assert client.get("/api/actions/jobs/nonexistent_job").status_code == 404
        trade_resp = client.post(
            "/api/portfolio/trade",
            json={
                "side": "buy",
                "symbol": "600030.SH",
                "price": 25.50,
                "shares": 100,
                "name": "中信证券",
                "industry": "券商",
                "note": "控制台接口测试买入",
            },
        )
        assert trade_resp.status_code == 200
        assert trade_resp.json()["portfolio"]["summary"]["position_count"] == 1

        # 验证新增接口 1：GET /api/portfolio/trades 解析结构化成交流水与历史日志分节
        trades_resp = client.get("/api/portfolio/trades")
        assert trades_resp.status_code == 200
        tl_data = trades_resp.json()
        assert tl_data["exists"] is True
        assert tl_data["trade_count"] >= 1
        assert tl_data["trade_records"][0]["symbol"] == "600030.SH"
        assert tl_data["trade_records"][0]["side"] == "buy"
        assert tl_data["trade_records"][0]["shares"] == 100
        assert tl_data["section_count"] >= 2

        # 验证新增接口 2：GET /api/bridge/pending-pack 与 GET /api/overview 新增元数据
        pack_resp = client.get("/api/bridge/pending-pack?include_raw=true")
        assert pack_resp.status_code == 200
        pk_body = pack_resp.json()
        assert pk_body["exists"] is True
        assert pk_body["candidate_count"] == 2
        assert len(pk_body["items_summary"]) == 2
        assert pk_body["pack"] is not None

        ov_resp = client.get("/api/overview")
        assert ov_resp.status_code == 200
        ov_body = ov_resp.json()
        assert ov_body["bridge_status"]["pending_pack"]["exists"] is True
        assert "mine_rejected_detail" in ov_body
        assert "funnel_timings_sec" in ov_body

        # 验证 /favicon.ico 返回内联 SVG（不再 404）
        fav_resp = client.get("/favicon.ico")
        assert fav_resp.status_code == 200
        assert "svg" in fav_resp.headers.get("content-type", "")

        # 验证个股详情自动零开销透出 pending_ai_pack 中的 Fuyao 估值快照与 v3 缠论操作参考
        detail_resp = client.get("/api/stocks/600487.SH")
        assert detail_resp.status_code == 200
        det_body = detail_resp.json()
        assert det_body["valuation"]["pe_ttm"] == pytest.approx(13.4)
        assert "main_net_inflow_3d" in det_body
        assert "rps_5" in det_body
        assert det_body["key_price_levels"]["stop_loss"] > 0
        assert det_body["chan_advice"]["phase"]

        # 验证新增接口 3：POST /api/bridge/import 粘贴 JSON 导入并过 UMP 真实入库
        sample_decision = {
            "as_of_date": dts[-1],
            "decisions": [
                {
                    "symbol": "600487.SH",
                    "dashboard": {
                        "core_conclusion": "光通信主线突破，2万元单票满仓跟随。",
                        "rating": "强烈看多",
                        "ai_score": 84.0,
                        "catalysts": ["主线领涨共振", "日线右侧结构强"],
                        "risk_alerts": ["严守 -5% 硬止损"],
                        "key_levels": {
                            "support_price": 34.5,
                            "resistance_price": 42.0,
                            "stop_loss_price": 33.8,
                        },
                        "t1_plan": {
                            "entry_mode": "breakout_follow",
                            "position_ratio": 1.0,
                            "planned_shares": 500,
                            "capital_utilization_pct": 0.88,
                            "trigger_condition": "平开至 +2% 内放量站稳均线介入",
                            "invalid_condition": "低开超 -2% 放弃",
                            "hard_stop_price": 33.8,
                            "trailing_stop_rule": "混合两段式止盈止损",
                            "time_stop_days": 3,
                        },
                        "action_checklist": [
                            {"item": "仓位核查", "status": "pass", "detail": "单票满仓利用率达标"},
                            {"item": "排雷与资金核查", "status": "pass", "detail": "无高危雷项且量价健康"},
                        ],
                        "news_digest": "行业景气度持续提升。",
                    },
                }
            ],
        }
        imp_resp = client.post(
            "/api/bridge/import",
            json={
                "decisions_json": json.dumps(sample_decision, ensure_ascii=False),
                "model_name": "antigravity-gemini",
                "run_backtest": True,
            },
        )
        assert imp_resp.status_code == 200, imp_resp.text
        assert imp_resp.json()["imported_count"] == 1

        # 顺带验证本地文件一键导入模式（use_local_file=True）
        local_imp_resp = client.post(
            "/api/bridge/import",
            json={"use_local_file": True, "model_name": "antigravity-gemini", "run_backtest": False},
        )
        assert local_imp_resp.status_code == 200, local_imp_resp.text
        assert local_imp_resp.json()["imported_count"] == 1

        # 验证新增接口 4：GET /api/backtest/summary 透出日期与模板哈希过滤元数据
        bt_resp = client.get("/api/backtest/summary?include_mock=true")
        assert bt_resp.status_code == 200
        bt_body = bt_resp.json()
        assert dts[-1] in bt_body["available_as_of_dates"]
        assert len(bt_body["available_prompt_hashes"]) >= 1

        # 验证新增接口 5：POST /api/actions/run-ai（无 Key 拒绝真实调用 + Mock 演练异步成功）
        no_key_resp = client.post("/api/actions/run-ai", json={"ai_top": 2, "mock_llm": False})
        assert no_key_resp.status_code == 400

        ai_job_resp = client.post(
            "/api/actions/run-ai",
            json={"ai_top": 2, "mock_llm": True, "offline": True},
        )
        assert ai_job_resp.status_code == 200
        ai_job_id = ai_job_resp.json()["job_id"]
        ai_final: Dict[str, Any] = {}
        for _ in range(80):
            ai_poll = client.get(f"/api/actions/jobs/{ai_job_id}")
            assert ai_poll.status_code == 200
            ai_final = ai_poll.json()
            if ai_final["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert ai_final["status"] == "completed", f"后台 AI 研判失败: {ai_final}"
        assert ai_final["result"]["evaluated_count"] >= 1
        http_client.close()
