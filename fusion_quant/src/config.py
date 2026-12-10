"""系统配置加载模块（基于 Pydantic Settings，唯一运行 2 万元主板主线高弹性单票满仓激进模式）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, List, Literal, Tuple

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AggressiveFilterConfig(BaseModel):
    """Phase 2 主线高弹性与 V2_TREND 趋势低换手硬筛强类型配置（不设 1 年低位上限与成交额上限）。"""

    strategy_version: str = Field(
        default="v2_trend",
        description="生产选股策略版本（v2_trend=Step2 验正胜出的趋势低换手主升型；v1_legacy=旧强动量基线，仅用于离线对照）",
    )
    max_stock_price: float = Field(
        default=155.0,
        gt=0.0,
        description="股价硬上限（元，155 元确保次日涨停 +10% 含手续费仍可买入 1 手 100 股）",
    )
    min_avg_amplitude_20d: float = Field(
        default=0.038,
        ge=0.0,
        description="近 20 日日均振幅下限（小数口径，0.038=3.8%）",
    )
    min_avg_turnover_5d: float = Field(
        default=0.03,
        ge=0.0,
        description="近 5 日日均换手率下限（小数口径，0.03=3.0%，精准滤除大金融低波蓝筹）",
    )
    min_single_day_gain_20d: float = Field(
        default=0.05,
        ge=0.0,
        description="近 20 日最大单日涨幅下限（小数口径，0.05=5.0%，确认爆发股性）",
    )
    min_median_amount_20d: float = Field(
        default=100_000_000.0,
        ge=0.0,
        description="近 20 日中位成交额下限（元，1 亿元；严禁设置成交额上限）",
    )
    max_lifting_ratio_pct: float = Field(
        default=5.0,
        ge=0.0,
        description="近 1 个月限售解禁占总股本比例剔除阈值（%）",
    )
    min_tdx_safe_score: float = Field(
        default=55.0,
        ge=0.0,
        le=100.0,
        description="通达信扫雷红牌硬剔除安全分阈值（<55 或命中退市/造假/非标/立案直接剔除；55~70 为黄牌软预警）",
    )
    # --- V2_TREND 趋势低换手去高潮化硬门控参数（经 184 天零缺口 IS/OOS 与 9 点参数高原验证）---
    v2_require_bull_ma: bool = Field(
        default=True,
        description="V2 趋势多头排列硬要求（close > MA20 > MA60 且 MA20 向上）",
    )
    v2_min_rps_20: float = Field(
        default=80.0,
        ge=0.0,
        le=100.0,
        description="V2 中短期相对强度 RPS20 下限（默认 80.0）",
    )
    v2_min_rps_60: float = Field(
        default=70.0,
        ge=0.0,
        le=100.0,
        description="V2 中长期相对强度 RPS60 下限（默认 70.0）",
    )
    v2_min_pct_chg_1d: float = Field(
        default=-4.0,
        ge=-20.0,
        le=20.0,
        description="V2 当日涨跌幅下限（%，默认 -4.0%，过滤破位杀跌）",
    )
    v2_max_pct_chg_1d: float = Field(
        default=6.5,
        ge=-20.0,
        le=20.0,
        description="V2 当日涨跌幅上限（%，默认 +6.5%，彻底剔除当日涨停追高潮）",
    )
    v2_max_bias_ma5_pct: float = Field(
        default=8.0,
        ge=0.0,
        le=50.0,
        description="V2 MA5 乖离率硬上限（%，默认 8.0%，9 点邻域高原 5.0%~8.0% 均 IS/OOS 双正）",
    )
    v2_max_turnover: float = Field(
        default=0.14,
        gt=0.0,
        le=1.0,
        description="V2 当日换手率硬上限（小数口径，默认 0.14=14%，彻底剔除天量高换手派发核坑）",
    )
    v2_max_limit_up_20d: int = Field(
        default=3,
        ge=0,
        le=20,
        description="V2 近 20 日涨停次数上限（默认 3 次，排除高位连板妖股透支）",
    )


class BurstSwingFilterConfig(BaseModel):
    """短线「打板 + 爆发波段（BURST_SWING）」专属硬筛配置，与 V2_TREND 慢牛轨解耦并行。"""

    max_stock_price: float = Field(default=155.0, gt=0.0, description="2万元资金单手硬上限（元）")
    min_pct_chg_1d: float = Field(
        default=-1.5, ge=-20.0, le=20.0, description="爆发波段当日涨跌幅下限（%，拒绝破位大跌股）"
    )
    max_pct_chg_1d: float = Field(
        default=10.5, ge=-20.0, le=20.0, description="爆发波段当日涨跌幅上限（%，放行首板、连板与强阳突破）"
    )
    max_bias_ma5_pct: float = Field(
        default=16.0, ge=0.0, le=50.0, description="MA5 乖离率短线容忍上限（%，放行刚起爆连续强阳，仅防极度透支）"
    )
    min_turnover: float = Field(
        default=0.04, ge=0.0, le=1.0, description="当日换手率下限（小数口径，默认 4%，确保有短线游资/活跃资金参与）"
    )
    max_turnover: float = Field(
        default=0.28, gt=0.0, le=1.0, description="当日换手率上限（小数口径，默认 28%，放行高换手分歧回封，仅拦天量出货）"
    )
    min_close_strength: float = Field(
        default=0.65, ge=0.0, le=1.0, description="当日收盘强度下限（>=0.65 要求光头强阳或稳封涨停，过滤长上影派发）"
    )
    min_rps_20: float = Field(
        default=60.0, ge=0.0, le=100.0, description="短线爆发相对强度 RPS20 下限（支持底部反转刚起爆首波，不过度卡高门槛）"
    )
    min_vol_ratio_5_20: float = Field(
        default=1.15, ge=0.0, description="5 日均量 / 20 日均量放量确认门槛"
    )
    min_burst_gene_20d: int = Field(
        default=1, ge=0, description="近 20 日至少出现过的涨停或 >=7% 大阳次数（确认具备爆发股性）"
    )
    require_above_ma20: bool = Field(
        default=True, description="是否要求当日收盘重新站上 MA20 生命线（不硬卡 MA60 慢牛多头，容忍底部二波起爆）"
    )
    min_median_amount_20d: float = Field(
        default=100_000_000.0, ge=0.0, description="近 20 日中位成交额下限（元，1 亿元流动性保障）"
    )
    q3_loss_policy: str = Field(
        default="yellow_warn",
        description="短线爆发轨面对最新财报亏损标的的处理口径（veto=一票踢出 / yellow_warn=保留并标黄警示 / allow=直接放行）",
    )
    require_green_regime_for_attack: bool = Field(
        default=True,
        description="是否仅在大盘绿灯（>=4/5宽基站上MA20）下对短线爆发发出强进攻提示（非绿灯显式加防御预警）",
    )


class SmallCapRiskConfig(BaseModel):
    """2 万元主板小资金单票满仓风控、真实摩擦成本与固定 T+3(-5%) 主轨 / 收盘版 Hybrid V2 次轨配置。"""

    account_capital: float = Field(default=20000.0, gt=0.0, description="实盘账户基准本金（元）")
    commission_rate: float = Field(default=0.00025, ge=0.0, description="双边券商佣金费率（万 2.5）")
    min_commission: float = Field(default=5.0, ge=0.0, description="单边最低佣金门槛（元）")
    stamp_duty_rate: float = Field(default=0.0005, ge=0.0, description="卖出单边印花税率（万 5）")
    transfer_fee_rate: float = Field(default=0.00001, ge=0.0, description="双边过户费率（十万分之一）")
    slippage_pct: float = Field(
        default=0.0015,
        ge=0.0,
        le=0.05,
        description="单边执行滑点比例（小数口径，默认 0.0015=0.15%，买入加价、卖出减价并钳位在涨跌停边界内）",
    )
    max_holdings: int = Field(default=1, ge=1, le=1, description="最大同时持股数（硬约束单票满仓单吊=1）")
    primary_exit_mode: str = Field(
        default="fixed_t3",
        description="生产主力退出模式（fixed_t3=固定T+3；hybrid_v2=混合两段式；momentum_ride=短线上涨不动走弱即撤）",
    )
    hard_stop_loss_pct: float = Field(default=-0.05, lt=0.0, description="机械硬止损幅度（小数口径，-0.05=-5%）")
    trailing_breakeven_pct: float = Field(default=0.06, gt=0.0, description="兼容旧版盘中保本浮盈参数（收盘版 Hybrid V2 默认停用）")
    trailing_activate_pct: float = Field(default=0.12, gt=0.0, description="短线移动回撤止盈激活浮盈比例")
    trailing_drawdown_pct: float = Field(default=0.04, gt=0.0, description="短线移动止盈回撤幅度")
    time_stop_days: int = Field(default=3, ge=1, description="固定短线持有/弱势时间止损交易日数（主轨固定 T+3）")
    # 收盘版 Hybrid V2 主升次轨参数（Step 2 修复：废除盘中摸 +6% 触发 +1% 毛刺保本，改为收盘 >= +8% 激活、收盘 <= +0.5% 离场）
    hybrid_use_close_breakeven: bool = Field(
        default=True,
        description="是否启用收盘版 Hybrid V2（废除盘中 +6% 毛刺保本，改为收盘 >= +8% 激活、收盘 <= +0.5% 离场）",
    )
    hybrid_close_be_activate_pct: float = Field(
        default=0.08,
        gt=0.0,
        description="收盘版 Hybrid V2 阶段一保本激活浮盈门槛（默认收盘 >= +8%）",
    )
    hybrid_close_be_floor_pct: float = Field(
        default=0.005,
        ge=0.0,
        description="收盘版 Hybrid V2 阶段一保本收盘离场底线（默认成本 +0.5%）",
    )
    trend_phase2_activate_pct: float = Field(
        default=0.15, gt=0.0, description="晋级阶段二主升格局模式的收盘浮盈门槛（默认 +15%）"
    )
    trend_phase2_profit_floor_pct: float = Field(
        default=0.05, ge=0.0, description="阶段二硬盈利底线保护（默认成本 +5%，杜绝大肉倒亏）"
    )
    trend_trail_dd_pct: float = Field(
        default=0.10, gt=0.0, description="阶段二常规主升最高收盘价回撤止盈幅度（默认 10%）"
    )
    trend_super_activate_pct: float = Field(
        default=0.40, gt=0.0, description="超级主升段收紧锁利浮盈门槛（默认 +40%）"
    )
    trend_super_trail_dd_pct: float = Field(
        default=0.08, gt=0.0, description="超级主升段最高收盘价回撤止盈幅度（默认 8%）"
    )
    trend_ma_exit_window: int = Field(
        default=10, ge=5, le=20, description="阶段二主升趋势生命线均线周期（默认 MA10，收盘跌破离场）"
    )
    trend_max_hold_days: int = Field(
        default=40, ge=5, le=120, description="主升趋势追踪最大持有交易日数（默认 40 日）"
    )
    trend_open_gap_min_pct: float | None = Field(
        default=None,
        ge=-10.5,
        le=10.5,
        description="T+1 集合竞价开盘涨幅下限（%，如 -1.5；留空默认关闭，推荐协同方案A守住 -1.5%）",
    )
    trend_open_gap_max_pct: float | None = Field(
        default=None,
        ge=-10.5,
        le=10.5,
        description="T+1 集合竞价开盘涨幅上限（%，如 8.0；留空默认关闭，推荐冷静优先[-1.5,+3.0%]/强势突破放宽至+8.0%）",
    )
    # 两段式右侧建仓配置（维持 MAX_HOLDINGS=1 单票终态满仓不变，先建底仓试错 → 确认右侧浮盈突破后再加仓至满仓）
    entry_sizing_mode: Literal["two_stage_right_side", "single_shot"] = Field(
        default="two_stage_right_side",
        description="建仓执行模式：two_stage_right_side(两段式右侧建仓，默认) / single_shot(一次性满仓)",
    )
    initial_tranche_ratio: float = Field(
        default=0.50,
        ge=0.30,
        le=0.70,
        description="两段式右侧建仓首笔底仓目标占比（默认 0.50，按整百股向下取整确保试错仓位可控）",
    )
    addon_min_profit_pct: float = Field(
        default=0.015,
        ge=0.005,
        le=0.10,
        description="触发第二笔右侧加仓的底仓最小浮盈门槛（小数口径，默认 0.015=+1.5%，严禁亏损补仓）",
    )
    addon_max_window_days: int = Field(
        default=1,
        ge=0,
        le=3,
        description="允许执行第二笔右侧加仓的最晚交易日窗口（0=仅T+0尾盘，1=T+0尾盘至T+1确认，超期放弃加仓）",
    )
    post_addon_stop_pct: float = Field(
        default=-0.03,
        ge=-0.06,
        le=0.0,
        description="右侧加仓成交后的综合成本硬止损幅度（与底仓成本价取更高者作为新硬止损线，默认 -0.03=-3%）",
    )
    # --- 短线专属退出引擎 Momentum Ride（只要在涨就不动，走弱立马撤退，已对齐 188 日 BURST_MR_GREEN_CALM 胜出参数） ---
    mr_stagnation_days: int = Field(
        default=2,
        ge=1,
        le=10,
        description="短线动量跟随假突破淘汰窗（买入后若持续不爆发未脱离成本，第 N 日收盘淘汰换仓；CALM 实证 2 日胜出）",
    )
    mr_min_burst_pct: float = Field(
        default=0.02,
        ge=0.0,
        le=0.15,
        description="假突破淘汰窗结束时要求的最低浮盈阈值（小数口径，默认 +2%）",
    )
    mr_life_ma_window: int = Field(
        default=5,
        ge=3,
        le=15,
        description="短线动量跟随核心生命线均线周期（默认 MA5，有效跌破立即撤退）",
    )
    mr_ma_break_tol: float = Field(
        default=0.995,
        ge=0.95,
        le=1.0,
        description="收盘有效跌破均线生命线的容差系数（默认 0.995）",
    )
    mr_trail_activate_pct: float = Field(
        default=0.10,
        gt=0.0,
        le=0.50,
        description="爆发股浮盈激活紧密回撤止盈的最高收盘收益门槛（默认 +10%）",
    )
    mr_trail_dd_pct: float = Field(
        default=0.04,
        gt=0.01,
        le=0.25,
        description="紧密移动回撤止盈幅度（从最高收盘价回撤 4.0% 立即撤退锁利；CALM 实证 4.0% 胜出）",
    )
    mr_open_gap_min_pct: float = Field(
        default=-1.5,
        ge=-10.5,
        le=10.5,
        description="短线爆发 T+1 集合竞价开盘跌幅冷静下限（%，默认 -1.5%）",
    )
    mr_open_gap_max_pct: float = Field(
        default=5.5,
        ge=-10.5,
        le=10.5,
        description="短线爆发 T+1 集合竞价追高冷静上限（%，默认 +5.5%；来自 BURST_MR_GREEN_CALM OOS 校验）",
    )
    mr_weak_upper_shadow_cs: float = Field(
        default=0.35,
        ge=0.0,
        le=0.60,
        description="冲高回落长上影弱收盘强度阈值（close_strength < 0.35 判定走弱滞涨）",
    )
    mr_weak_high_turnover: float = Field(
        default=0.22,
        ge=0.05,
        le=0.80,
        description="高位放量滞涨换手触发阈值（叠加长上影或收阴即触发当日走弱撤退）",
    )
    mr_max_hold_days: int = Field(
        default=25,
        ge=5,
        le=120,
        description="短线动量跟随最长持仓天数上限（默认 25 日）",
    )
    short_term_single_shot_on_breakout: bool = Field(
        default=True,
        description="打板与爆发突破策略是否按条件单一次性满仓击球（不强拆为 50% 低吸两段式）",
    )

    @field_validator("trend_open_gap_min_pct", "trend_open_gap_max_pct", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def _validate_open_gap_pair(self) -> "SmallCapRiskConfig":
        lo, hi = self.trend_open_gap_min_pct, self.trend_open_gap_max_pct
        if (lo is None) != (hi is None):
            raise ValueError("trend_open_gap_min_pct 与 trend_open_gap_max_pct 必须同时配置或同时留空")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"trend_open_gap_min_pct ({lo}) 不得大于 trend_open_gap_max_pct ({hi})")
        return self

    @property
    def trend_open_gap_range_pct(self) -> Tuple[float, float] | None:
        """返回生效的 Hybrid T+1 集合竞价冷静区间（%）；未配置时返回 None（默认关闭）。"""
        if self.trend_open_gap_min_pct is None or self.trend_open_gap_max_pct is None:
            return None
        return (float(self.trend_open_gap_min_pct), float(self.trend_open_gap_max_pct))


class AppSettings(BaseSettings):
    """全局运行配置，集中管理本地零运维数据仓、激进选股硬参数与 2 万元单票风控参数。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Field(default=PROJECT_ROOT, description="项目根目录")
    data_store_dir: Path = Field(
        default=PROJECT_ROOT / "data_store",
        description="本地零运维数据根目录（Parquet、缓存与 SQLite）",
    )
    portfolio_md_path: Path = Field(
        default=PROJECT_ROOT.parent / "portfolio.md",
        description="实盘账户持仓单一事实来源路径（与工作区根目录共享）",
    )
    trade_log_md_path: Path = Field(
        default=PROJECT_ROOT.parent / "trade_log.md",
        description="投研决策与实盘成交日志路径（与工作区根目录共享）",
    )

    # 数据源降级优先级（配置 FUYAO_API_KEY 时默认 fuyao 主 → akshare 备 → baostock 兜底）
    data_provider_priority: str = Field(
        default="fuyao,akshare,baostock",
        description="按逗号分隔的行情数据源优先级列表",
    )
    fuyao_api_base: str = Field(
        default="https://fuyao.aicubes.cn",
        description="同花顺 Fuyao 金融数据 API 基础地址",
    )
    fuyao_api_key: str = Field(
        default="",
        description="同花顺 Fuyao 金融数据 API Key（配置后自动作为第一主力数据源）",
    )
    fuyao_timeout_sec: float = Field(
        default=15.0,
        ge=1.0,
        description="同花顺 Fuyao 单次 HTTP 请求超时时间（秒）",
    )
    fuyao_min_interval_sec: float = Field(
        default=0.10,
        ge=0.0,
        description="同花顺 Fuyao 请求最小间隔（秒）",
    )
    fuyao_rate_limit_max_retries: int = Field(
        default=4,
        ge=0,
        le=10,
        description="Fuyao 触发 HTTP 429 或 code=4001 限流时的最大退避重试次数",
    )
    fuyao_rate_limit_base_backoff_sec: float = Field(
        default=1.5,
        ge=0.1,
        le=30.0,
        description="Fuyao 限流指数退避基础等待秒数",
    )
    akshare_min_interval_sec: float = Field(
        default=0.15, ge=0.0, description="AkShare 请求最小间隔（秒）"
    )
    baostock_min_interval_sec: float = Field(
        default=0.10, ge=0.0, description="Baostock 串行请求最小间隔（秒）"
    )
    adata_min_interval_sec: float = Field(
        default=0.25, ge=0.0, description="adata 请求最小间隔（秒）"
    )
    sync_max_workers: int = Field(
        default=6, ge=1, le=16, description="AkShare 批量抓取最大并发线程数"
    )
    sync_checkpoint_batch_size: int = Field(
        default=200,
        ge=10,
        le=1000,
        description="全市场分批同步落盘粒度（每同步多少只写盘 Parquet 并更新 SQLite 水位线）",
    )
    sync_overlap_days: int = Field(
        default=3,
        ge=0,
        le=30,
        description="增量同步前向重叠交易日数，用于多源降级与除权前复权漂移校验",
    )
    sync_adj_drift_threshold_pct: float = Field(
        default=0.005,
        ge=0.0,
        le=0.5,
        description="前复权重叠日最大相对价差漂移阈值（默认 0.005=0.5%，超出即拦截拼表并触发单股全量重刷）",
    )
    sync_min_completeness_ratio: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="全市场盘后同步到达最新交易日的最低覆盖率门禁阈值（默认 0.92=92%）",
    )
    sync_symbol_missing_threshold_pct: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="单股拉取区间内缺失交易日占比告警阈值（默认 0.10=10%）",
    )
    default_history_days: int = Field(
        default=365, ge=30, description="首次全量拉取默认回溯自然天数"
    )
    default_adjust: str = Field(
        default="qfq", description="默认复权口径（qfq=前复权）"
    )

    # --- 股票池与板块/ST 过滤配置（默认仅沪深主板非 ST） ---
    universe_mode: str = Field(
        default="main_board",
        description="股票池板块模式（main_board=仅沪深主板 600/601/603/605.SH & 000/001/002/003.SZ，all=全市场 A 股）",
    )
    exclude_st: bool = Field(
        default=True,
        description="是否按名称剔除 ST / *ST / 退市警示股票",
    )
    allow_chinext: bool = Field(
        default=False,
        description="main_board 模式下是否额外放开创业板（300/301/302.SZ）",
    )
    allow_star: bool = Field(
        default=False,
        description="main_board 模式下是否额外放开科创板（688/689.SH）",
    )
    allow_bse: bool = Field(
        default=False,
        description="main_board 模式下是否额外放开北交所（.BJ / 4/8/92 开头）",
    )

    # --- Phase 2：激进主线高弹性与 V2_TREND 趋势低换手硬筛环境变量 ---
    strategy_version: str = Field(default="v2_trend", description="生产选股策略版本（默认 v2_trend）")
    max_stock_price: float = Field(default=155.0, gt=0.0, description="股价硬上限（元）")
    min_avg_amplitude_20d: float = Field(default=0.038, ge=0.0, description="近 20 日日均振幅下限（小数）")
    min_avg_turnover_5d: float = Field(default=0.03, ge=0.0, description="近 5 日日均换手率下限（小数）")
    min_single_day_gain_20d: float = Field(default=0.05, ge=0.0, description="近 20 日最大单日涨幅下限（小数）")
    min_median_amount_20d: float = Field(default=100_000_000.0, ge=0.0, description="近 20 日中位成交额下限（元）")
    max_lifting_ratio_pct: float = Field(default=5.0, ge=0.0, description="近 1 个月大额解禁占比剔除阈值（%）")
    min_tdx_safe_score: float = Field(default=55.0, ge=0.0, le=100.0, description="通达信扫雷红牌硬剔除安全分阈值")
    v2_require_bull_ma: bool = Field(default=True, description="V2 均线多头排列硬要求（C>MA20>MA60 & MA20向上）")
    v2_min_rps_20: float = Field(default=80.0, ge=0.0, le=100.0, description="V2 RPS20 下限")
    v2_min_rps_60: float = Field(default=70.0, ge=0.0, le=100.0, description="V2 RPS60 下限")
    v2_min_pct_chg_1d: float = Field(default=-4.0, ge=-20.0, le=20.0, description="V2 当日涨跌幅下限（%）")
    v2_max_pct_chg_1d: float = Field(default=6.5, ge=-20.0, le=20.0, description="V2 当日涨跌幅上限（%，剔除涨停追高潮）")
    v2_max_bias_ma5_pct: float = Field(default=8.0, ge=0.0, le=50.0, description="V2 MA5 乖离率硬上限（%）")
    v2_max_turnover: float = Field(default=0.14, gt=0.0, le=1.0, description="V2 当日换手率硬上限（小数，0.14=14%）")
    v2_max_limit_up_20d: int = Field(default=3, ge=0, le=20, description="V2 近 20 日涨停次数上限")

    # --- Phase 3：2 万元小资金单票满仓风控与真实摩擦成本环境变量 ---
    account_capital: float = Field(default=20000.0, gt=0.0, description="实盘账户基准本金（元）")
    commission_rate: float = Field(default=0.00025, ge=0.0, description="券商佣金费率（双边）")
    min_commission: float = Field(default=5.0, ge=0.0, description="单边最低佣金（元）")
    stamp_duty_rate: float = Field(default=0.0005, ge=0.0, description="卖出印花税率（单边）")
    transfer_fee_rate: float = Field(default=0.00001, ge=0.0, description="过户费率（双边）")
    slippage_pct: float = Field(
        default=0.0015,
        ge=0.0,
        le=0.05,
        validation_alias=AliasChoices(
            "BACKTEST_SLIPPAGE_PCT",
            "backtest_slippage_pct",
            "SLIPPAGE_PCT",
            "slippage_pct",
        ),
        description="回测单边执行滑点比例（环境变量 BACKTEST_SLIPPAGE_PCT，默认 0.0015=0.15%）",
    )
    max_holdings: int = Field(default=1, ge=1, le=1, description="最大同时持股数（单票满仓=1）")
    primary_exit_mode: str = Field(default="fixed_t3", description="生产主力退出模式（fixed_t3 / hybrid_v2 / momentum_ride）")
    # --- 短线爆发波段（BURST_SWING）与 Momentum Ride 退出环境变量 ---
    enable_burst_swing_track: bool = Field(
        default=True, description="是否开启短线「打板 + 爆发波段（BURST_SWING）」并行主攻轨"
    )
    short_term_single_shot_on_breakout: bool = Field(
        default=True, description="打板与爆发突破是否采用条件确认后单笔满仓击球"
    )
    burst_min_pct_chg_1d: float = Field(default=-1.5, ge=-20.0, le=20.0, description="爆发波段当日涨跌幅下限（%）")
    burst_max_pct_chg_1d: float = Field(default=10.5, ge=-20.0, le=20.0, description="爆发波段当日涨跌幅上限（%）")
    burst_max_bias_ma5_pct: float = Field(default=16.0, ge=0.0, le=50.0, description="爆发波段 MA5 乖离上限（%）")
    burst_min_turnover: float = Field(default=0.04, ge=0.0, le=1.0, description="爆发波段当日换手率下限（小数）")
    burst_max_turnover: float = Field(default=0.28, gt=0.0, le=1.0, description="爆发波段当日换手率上限（小数）")
    burst_min_close_strength: float = Field(default=0.65, ge=0.0, le=1.0, description="爆发波段收盘强度下限")
    burst_min_rps_20: float = Field(default=60.0, ge=0.0, le=100.0, description="爆发波段 RPS20 下限")
    burst_q3_loss_policy: str = Field(
        default="yellow_warn",
        description="短线爆发轨财报亏损处理策略（veto / yellow_warn / allow）",
    )
    burst_require_green_regime_for_attack: bool = Field(
        default=True,
        description="是否要求仅在大盘绿灯（>=4/5宽基站上MA20）下对爆发波段给出强进攻建议",
    )
    mr_stagnation_days: int = Field(default=2, ge=1, le=10, description="短线动量假突破淘汰交易日数（CALM 实证 2 日）")
    mr_min_burst_pct: float = Field(default=0.02, ge=0.0, le=0.15, description="假突破淘汰期最低浮盈（小数）")
    mr_life_ma_window: int = Field(default=5, ge=3, le=15, description="短线动量生命线均线周期")
    mr_trail_activate_pct: float = Field(default=0.10, gt=0.0, le=0.50, description="紧密回撤止盈激活浮盈门槛")
    mr_trail_dd_pct: float = Field(default=0.04, gt=0.01, le=0.25, description="紧密移动回撤止盈幅度（CALM 实证 4.0%）")
    mr_open_gap_min_pct: float = Field(default=-1.5, ge=-10.5, le=10.5, description="短线爆发 T+1 竞价跌幅冷静下限（%）")
    mr_open_gap_max_pct: float = Field(default=5.5, ge=-10.5, le=10.5, description="短线爆发 T+1 竞价追高冷静上限（%）")
    mr_max_hold_days: int = Field(default=25, ge=5, le=120, description="短线动量最长持仓天数")
    hard_stop_loss_pct: float = Field(default=-0.05, lt=0.0, description="硬止损百分比（小数，-0.05=-5%）")
    trailing_breakeven_pct: float = Field(default=0.06, gt=0.0, description="兼容旧版盘中保本浮盈比例")
    trailing_activate_pct: float = Field(default=0.12, gt=0.0, description="移动回撤止盈激活浮盈比例")
    trailing_drawdown_pct: float = Field(default=0.04, gt=0.0, description="移动回撤止盈触发回撤比例")
    time_stop_days: int = Field(default=3, ge=1, description="时间止损/固定持有交易日数")
    hybrid_use_close_breakeven: bool = Field(
        default=True, description="是否启用收盘版 Hybrid V2（废除盘中 +6% 毛刺保本）"
    )
    hybrid_close_be_activate_pct: float = Field(
        default=0.08, gt=0.0, description="收盘版 Hybrid V2 阶段一收盘保本激活浮盈（默认 +8%）"
    )
    hybrid_close_be_floor_pct: float = Field(
        default=0.005, ge=0.0, description="收盘版 Hybrid V2 阶段一收盘保本离场底线（默认 +0.5%）"
    )
    # 混合两段式（Hybrid）主升浪持仓风控环境变量（与 SmallCapRiskConfig 严格对齐）
    trend_phase2_activate_pct: float = Field(
        default=0.15, gt=0.0, description="晋级阶段二主升格局模式的浮盈门槛（默认 +15%）"
    )
    trend_phase2_profit_floor_pct: float = Field(
        default=0.05, ge=0.0, description="阶段二硬盈利底线保护（默认成本 +5%）"
    )
    trend_trail_dd_pct: float = Field(
        default=0.10, gt=0.0, description="阶段二常规主升最高收盘价回撤止盈幅度（默认 10%）"
    )
    trend_super_activate_pct: float = Field(
        default=0.40, gt=0.0, description="超级主升段收紧锁利浮盈门槛（默认 +40%）"
    )
    trend_super_trail_dd_pct: float = Field(
        default=0.08, gt=0.0, description="超级主升段最高收盘价回撤止盈幅度（默认 8%）"
    )
    trend_ma_exit_window: int = Field(
        default=10, ge=5, le=20, description="阶段二主升趋势生命线均线周期（默认 MA10）"
    )
    trend_max_hold_days: int = Field(
        default=40, ge=5, le=120, description="主升趋势追踪最大持有交易日数（默认 40 日）"
    )
    trend_open_gap_min_pct: float | None = Field(
        default=None,
        ge=-10.5,
        le=10.5,
        description="Hybrid 轨道 T+1 集合竞价开盘涨幅下限（%，留空默认关闭）",
    )
    trend_open_gap_max_pct: float | None = Field(
        default=None,
        ge=-10.5,
        le=10.5,
        description="Hybrid 轨道 T+1 集合竞价开盘涨幅上限（%，留空默认关闭）",
    )

    @field_validator("trend_open_gap_min_pct", "trend_open_gap_max_pct", mode="before")
    @classmethod
    def _empty_str_to_none_settings(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def _validate_open_gap_pair_settings(self) -> "AppSettings":
        lo, hi = self.trend_open_gap_min_pct, self.trend_open_gap_max_pct
        if (lo is None) != (hi is None):
            raise ValueError("TREND_OPEN_GAP_MIN_PCT 与 TREND_OPEN_GAP_MAX_PCT 必须同时配置或同时留空")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"TREND_OPEN_GAP_MIN_PCT ({lo}) 不得大于 TREND_OPEN_GAP_MAX_PCT ({hi})")
        return self

    # --- Phase 3：OpenAI 兼容 LLM / 新闻聚合 / 短线推荐回测配置 ---
    llm_api_base: str = Field(
        default="https://api.deepseek.com/v1",
        description="OpenAI 兼容大模型接口基础地址（支持 DeepSeek / Gemini / 本地 Ollama）",
    )
    llm_api_key: str = Field(
        default="",
        description="OpenAI 兼容大模型 API Key（--mock-llm 演练模式下可为空）",
    )
    llm_model: str = Field(
        default="deepseek-chat",
        description="默认调用的模型名称",
    )
    llm_timeout_sec: float = Field(
        default=45.0, ge=3.0, description="单次 LLM 请求超时时间（秒）"
    )
    llm_max_retries: int = Field(
        default=2, ge=0, le=5, description="LLM 输出校验失败或瞬时异常最大重试次数"
    )
    llm_temperature: float = Field(
        default=0.2, ge=0.0, le=1.5, description="LLM 采样温度（低温度保证结构化输出稳定）"
    )
    ai_top_n: int = Field(
        default=10, ge=1, le=30, description="仅对 Phase 2 收窄后的前 N 只候选股调用 LLM"
    )
    news_timeout_sec: float = Field(
        default=8.0, ge=1.0, description="单只股票新闻/公告抓取超时时间（秒）"
    )
    news_max_items: int = Field(
        default=8, ge=1, le=30, description="单只股票注入 Prompt 的最大新闻/公告条数"
    )
    backtest_entry_mode: str = Field(
        default="next_open",
        description="推荐回测默认成交口径（统一以次交易日开盘价 T+1 open 撮合）",
    )
    benchmark_symbol: str = Field(
        default="000300.SH",
        description="超额收益对比基准指数代码（默认沪深 300）",
    )

    # --- Phase 4：本地 FastAPI 复盘看板与多渠道 Webhook 推送配置 ---
    web_host: str = Field(
        default="127.0.0.1",
        description="本地 FastAPI 看板监听主机（默认仅监听本机回环地址）",
    )
    web_port: int = Field(
        default=8866,
        ge=1024,
        le=65535,
        description="本地 FastAPI 看板监听端口（避开旧版 quant_sys 的 8765）",
    )
    webhook_feishu_url: str = Field(
        default="",
        description="飞书自定义机器人 Webhook URL",
    )
    webhook_feishu_secret: str = Field(
        default="",
        description="飞书自定义机器人可选签名密钥（启用加签校验时填写）",
    )
    webhook_wecom_url: str = Field(
        default="",
        description="企业微信群机器人 Webhook URL",
    )
    webhook_telegram_bot_token: str = Field(
        default="",
        description="Telegram Bot Token",
    )
    webhook_telegram_chat_id: str = Field(
        default="",
        description="Telegram 接收 Chat ID",
    )
    notify_timeout_sec: float = Field(
        default=10.0,
        ge=1.0,
        description="单次 Webhook 推送请求超时时间（秒）",
    )

    @property
    def aggressive_filter(self) -> AggressiveFilterConfig:
        """返回强类型激进主线与 V2_TREND 趋势低换手硬筛配置对象。"""
        return AggressiveFilterConfig(
            strategy_version=self.strategy_version,
            max_stock_price=self.max_stock_price,
            min_avg_amplitude_20d=self.min_avg_amplitude_20d,
            min_avg_turnover_5d=self.min_avg_turnover_5d,
            min_single_day_gain_20d=self.min_single_day_gain_20d,
            min_median_amount_20d=self.min_median_amount_20d,
            max_lifting_ratio_pct=self.max_lifting_ratio_pct,
            min_tdx_safe_score=self.min_tdx_safe_score,
            v2_require_bull_ma=self.v2_require_bull_ma,
            v2_min_rps_20=self.v2_min_rps_20,
            v2_min_rps_60=self.v2_min_rps_60,
            v2_min_pct_chg_1d=self.v2_min_pct_chg_1d,
            v2_max_pct_chg_1d=self.v2_max_pct_chg_1d,
            v2_max_bias_ma5_pct=self.v2_max_bias_ma5_pct,
            v2_max_turnover=self.v2_max_turnover,
            v2_max_limit_up_20d=self.v2_max_limit_up_20d,
        )

    @property
    def small_cap_risk(self) -> SmallCapRiskConfig:
        """返回强类型 2 万元小资金单票满仓风控与摩擦成本配置对象。"""
        return SmallCapRiskConfig(
            account_capital=self.account_capital,
            commission_rate=self.commission_rate,
            min_commission=self.min_commission,
            stamp_duty_rate=self.stamp_duty_rate,
            transfer_fee_rate=self.transfer_fee_rate,
            slippage_pct=self.slippage_pct,
            max_holdings=self.max_holdings,
            primary_exit_mode=self.primary_exit_mode,
            hard_stop_loss_pct=self.hard_stop_loss_pct,
            trailing_breakeven_pct=self.trailing_breakeven_pct,
            trailing_activate_pct=self.trailing_activate_pct,
            trailing_drawdown_pct=self.trailing_drawdown_pct,
            time_stop_days=self.time_stop_days,
            hybrid_use_close_breakeven=self.hybrid_use_close_breakeven,
            hybrid_close_be_activate_pct=self.hybrid_close_be_activate_pct,
            hybrid_close_be_floor_pct=self.hybrid_close_be_floor_pct,
            trend_phase2_activate_pct=self.trend_phase2_activate_pct,
            trend_phase2_profit_floor_pct=self.trend_phase2_profit_floor_pct,
            trend_trail_dd_pct=self.trend_trail_dd_pct,
            trend_super_activate_pct=self.trend_super_activate_pct,
            trend_super_trail_dd_pct=self.trend_super_trail_dd_pct,
            trend_ma_exit_window=self.trend_ma_exit_window,
            trend_max_hold_days=self.trend_max_hold_days,
            trend_open_gap_min_pct=self.trend_open_gap_min_pct,
            trend_open_gap_max_pct=self.trend_open_gap_max_pct,
            mr_stagnation_days=self.mr_stagnation_days,
            mr_min_burst_pct=self.mr_min_burst_pct,
            mr_life_ma_window=self.mr_life_ma_window,
            mr_trail_activate_pct=self.mr_trail_activate_pct,
            mr_trail_dd_pct=self.mr_trail_dd_pct,
            mr_open_gap_min_pct=self.mr_open_gap_min_pct,
            mr_open_gap_max_pct=self.mr_open_gap_max_pct,
            mr_max_hold_days=self.mr_max_hold_days,
            short_term_single_shot_on_breakout=self.short_term_single_shot_on_breakout,
        )

    @property
    def burst_swing_filter(self) -> BurstSwingFilterConfig:
        """返回短线「打板 + 爆发波段（BURST_SWING）」专属硬筛配置对象。"""
        return BurstSwingFilterConfig(
            max_stock_price=self.max_stock_price,
            min_pct_chg_1d=self.burst_min_pct_chg_1d,
            max_pct_chg_1d=self.burst_max_pct_chg_1d,
            max_bias_ma5_pct=self.burst_max_bias_ma5_pct,
            min_turnover=self.burst_min_turnover,
            max_turnover=self.burst_max_turnover,
            min_close_strength=self.burst_min_close_strength,
            min_rps_20=self.burst_min_rps_20,
            min_median_amount_20d=self.min_median_amount_20d,
            q3_loss_policy=self.burst_q3_loss_policy,
            require_green_regime_for_attack=self.burst_require_green_regime_for_attack,
        )

    @property
    def parquet_dir(self) -> Path:
        """Parquet 数据根目录。"""
        return self.data_store_dir / "parquet"

    @property
    def daily_bars_dir(self) -> Path:
        """日线行情按年分区 Parquet 目录。"""
        return self.parquet_dir / "daily_bars"

    @property
    def benchmarks_dir(self) -> Path:
        """基准指数独立 Parquet 目录（与全市场个股 daily_bars 严格隔离）。"""
        return self.parquet_dir / "benchmarks"

    @property
    def cache_dir(self) -> Path:
        """按日本地防反爬缓存目录。"""
        return self.data_store_dir / "cache"

    @property
    def charts_dir(self) -> Path:
        """缠论交互式 HTML 复盘图输出目录。"""
        return self.data_store_dir / "charts"

    @property
    def notify_preview_dir(self) -> Path:
        """推送 --dry-run 本地预览文件输出目录。"""
        return self.data_store_dir / "notify_previews"

    @property
    def sqlite_path(self) -> Path:
        """本地 SQLite 数据库路径。"""
        return self.data_store_dir / "app.db"

    @property
    def provider_priority_list(self) -> List[str]:
        """解析规范化后的数据源优先级列表。"""
        items = [x.strip().lower() for x in self.data_provider_priority.split(",") if x.strip()]
        return items or ["fuyao", "akshare", "baostock"]

    def ensure_directories(self) -> None:
        """确保本地存储与缓存目录存在。"""
        self.data_store_dir.mkdir(parents=True, exist_ok=True)
        self.daily_bars_dir.mkdir(parents=True, exist_ok=True)
        self.benchmarks_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.notify_preview_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """获取进程级缓存的系统配置实例。"""
    settings = AppSettings()
    settings.ensure_directories()
    return settings
