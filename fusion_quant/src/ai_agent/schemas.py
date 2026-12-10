"""Phase 3 AI 决策仪表盘、T+1 机械执行计划、新闻聚合与 UMP 短线风控裁判的强校验 Pydantic Schema。"""

from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RatingLiteral = Literal["强烈看多", "谨慎看多", "观望", "回避"]
UMPStatusLiteral = Literal["pass", "downgrade", "veto"]
NewsStatusLiteral = Literal["ok", "empty", "unavailable", "skipped_offline"]
ChecklistStatusLiteral = Literal["pass", "warn", "fail"]
T1EntryModeLiteral = Literal["limit_up_relay", "breakout_follow", "intraday_pullback", "watch_only"]

# 评级从高到低排序（用于 UMP 确定性降级运算）
RATING_ORDER: List[RatingLiteral] = ["强烈看多", "谨慎看多", "观望", "回避"]


def downgrade_rating(rating: RatingLiteral, steps: int = 1) -> RatingLiteral:
    """将操作评级按等级序列向下调降指定档位，最低不超过 '回避'。"""
    idx = RATING_ORDER.index(rating)
    new_idx = min(len(RATING_ORDER) - 1, idx + max(0, int(steps)))
    return RATING_ORDER[new_idx]


class NewsItem(BaseModel):
    """单条标准化个股新闻或公告记录。"""

    model_config = ConfigDict(extra="ignore")

    title: str = Field(..., min_length=1, description="新闻或公告标题")
    summary: str = Field(default="", description="精炼摘要")
    source: str = Field(default="unknown", description="资讯来源")
    published_at: str = Field(default="", description="原始发布时间文本")
    published_date: str | None = Field(
        default=None,
        description="核实后的标准发布日期（YYYY-MM-DD）；无法核实时为 None",
    )
    url: str = Field(default="", description="资讯链接")
    date_verified: bool = Field(
        default=False,
        description="是否成功解析出明确可核实的发布日期（历史回放红线字段）",
    )


class NewsBundle(BaseModel):
    """单只股票的新闻聚合与防未来函数截断审计结果。"""

    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(..., description="标准化股票代码")
    as_of_date: str | None = Field(default=None, description="评估截断日期 YYYY-MM-DD")
    status: NewsStatusLiteral = Field(default="empty", description="新闻获取状态")
    items: List[NewsItem] = Field(default_factory=list, description="合规截断后的新闻列表")
    fetched_count: int = Field(default=0, ge=0, description="上游原始返回条数")
    dropped_future_count: int = Field(default=0, ge=0, description="因晚于 as_of_date 被剔除的未来资讯条数")
    dropped_unverified_count: int = Field(
        default=0, ge=0, description="因历史回放中无法核实发布日期而被置空剔除的条数"
    )
    from_cache: bool = Field(default=False, description="是否命中按日本地缓存")
    provider: str = Field(default="", description="实际命中的新闻数据源（如 fuyao / akshare / custom / cache）")
    error: str | None = Field(default=None, description="降级时的错误摘要")


class KeyLevels(BaseModel):
    """关键技术价位参考（支撑位、压力位、止损参考位）。"""

    model_config = ConfigDict(extra="ignore")

    support_price: float | None = Field(default=None, gt=0.0, description="关键支撑价位")
    resistance_price: float | None = Field(default=None, gt=0.0, description="关键压力价位")
    stop_loss_price: float | None = Field(default=None, gt=0.0, description="纪律止损参考价位")

    @model_validator(mode="after")
    def _validate_price_ordering(self) -> "KeyLevels":
        if (
            self.support_price is not None
            and self.resistance_price is not None
            and self.resistance_price < self.support_price
        ):
            raise ValueError(
                f"压力位({self.resistance_price})不能低于支撑位({self.support_price})"
            )
        if (
            self.stop_loss_price is not None
            and self.resistance_price is not None
            and self.stop_loss_price > self.resistance_price
        ):
            raise ValueError(
                f"止损位({self.stop_loss_price})不能高于压力位({self.resistance_price})"
            )
        return self


class StagedEntryPlan(BaseModel):
    """2 万元主板单票终态满仓下的两段式右侧建仓执行拆解（底仓试错 → 右侧浮盈突破加仓至满仓，严禁亏损补仓）。"""

    model_config = ConfigDict(extra="ignore")

    mode: Literal["two_stage_right_side", "single_shot"] = Field(
        default="two_stage_right_side",
        description="实际建仓执行方式：two_stage_right_side(两段式右侧建仓) / single_shot(单笔满仓或1手降级)",
    )
    initial_ratio: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="第一笔底仓占目标满仓比例（小数，如 0.50；观望时为 0.0）",
    )
    initial_shares: int = Field(
        default=0,
        ge=0,
        description="第一笔底仓试错股数（100 股整数倍）",
    )
    addon_shares: int = Field(
        default=0,
        ge=0,
        description="第二笔右侧确认加仓股数（100 股整数倍；单笔降级或观望时为 0）",
    )
    total_target_shares: int = Field(
        default=0,
        ge=0,
        description="单票终态目标满仓总股数（initial_shares + addon_shares）",
    )
    fallback_single_shot: bool = Field(
        default=False,
        description="是否因仅够买 1 手物理无法拆手而自动降级为单笔模式",
    )
    initial_entry_condition: str = Field(
        default="",
        max_length=260,
        description="第一笔底仓试错的介入触发条件",
    )
    addon_trigger_condition: str = Field(
        default="",
        max_length=260,
        description="第二笔右侧确认加仓的明确触发条件（必须满足底仓浮盈 >= +1.5% 且放量突破/站稳均价线，严禁亏损补仓）",
    )
    addon_window: str = Field(
        default="T+0尾盘(14:30-14:50)或T+1确认",
        max_length=120,
        description="允许执行右侧加仓的时间窗口（超期放弃加仓）",
    )
    addon_invalid_condition: str = Field(
        default="底仓浮亏或走弱严禁补仓，直接按原底仓 -5% 硬止损离场",
        max_length=260,
        description="放弃加仓与禁止补仓的硬红线",
    )
    post_addon_stop_rule: str = Field(
        default="加仓成交后综合止损立刻上移至 max(底仓成本价, 综合均价×0.97)，严防盈利单变大亏",
        max_length=260,
        description="加仓后综合止损上移防守规则",
    )

    @model_validator(mode="after")
    def _validate_staged_lots(self) -> "StagedEntryPlan":
        if self.initial_shares % 100 != 0 or self.addon_shares % 100 != 0 or self.total_target_shares % 100 != 0:
            raise ValueError("两段式建仓各笔股数均必须为 100 股整数倍")
        if self.total_target_shares == 0 and (self.initial_shares + self.addon_shares) > 0:
            self.total_target_shares = self.initial_shares + self.addon_shares
        return self


class T1ExecutionPlan(BaseModel):
    """2 万元主板小资金单票终态满仓 T+1 盘前/分时机械执行计划（支持两段式右侧建仓，严禁多票分散与亏损补仓）。"""

    model_config = ConfigDict(extra="forbid")

    entry_mode: T1EntryModeLiteral = Field(
        ...,
        description="T+1 介入模式：limit_up_relay(弱转强/打板接力) / breakout_follow(放量突破跟随) / intraday_pullback(分时承接低吸) / watch_only(空仓观望)",
    )
    position_ratio: Literal[0.0, 1.0] = Field(
        ...,
        description="单票终态满仓纪律：仅允许 0.0（空仓观望）或 1.0（单票目标满仓），严禁分散买入多只股票",
    )
    planned_shares: int = Field(
        ...,
        ge=0,
        description="按 2 万元本金与 100 股整数倍测算的计划买入股数（观望时为 0）",
    )
    capital_utilization_pct: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="实际资金利用率小数比例（观望时为 0.0；进攻时处于 (0, 1.0]）",
    )
    trigger_condition: str = Field(
        ...,
        min_length=4,
        max_length=260,
        description="T+1 明确的盘前竞价或盘中分时介入触发条件",
    )
    invalid_condition: str = Field(
        ...,
        min_length=4,
        max_length=260,
        description="次日放弃介入的明确否定条件（如低开核按钮、竞价不及预期、放量滞涨）",
    )
    hard_stop_price: float = Field(
        ...,
        gt=0.0,
        description="机械硬止损价（严格不高于评估日收盘价 × 0.95，与启动阳线低点/5日线先到先止损）",
    )
    trailing_stop_rule: str = Field(
        ...,
        min_length=6,
        max_length=260,
        description="混合两段式（Hybrid）止盈止损规则：浮盈<15%严守-5%硬止损与+6%提+1%保本；浮盈>=15%切入+5%底线+收盘MA10与10%回撤(>=40%收紧至8%或阴破MA5)",
    )
    time_stop_days: int = Field(
        default=3,
        ge=1,
        le=5,
        description="时间止损交易日数（默认 3 个交易日未脱离成本区直接换仓）",
    )
    staged_entry: StagedEntryPlan | None = Field(
        default=None,
        description="可选：两段式右侧建仓执行拆解（底仓试错 + 右侧浮盈确认加仓至满仓，未提供时由 UMP 确定性自动补齐）",
    )

    @field_validator("position_ratio", mode="before")
    @classmethod
    def _normalize_position_ratio(cls, value: Any) -> float:
        """兼容 JSON 中的整数 0/1，同时严格拒绝任何非 0/1 的分仓数值。"""
        if isinstance(value, bool):
            raise ValueError("position_ratio 必须为数值 0.0 或 1.0，不能为布尔值")
        try:
            num = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"position_ratio 无法解析为数值: {value}") from exc
        if abs(num - 0.0) < 1e-9:
            return 0.0
        if abs(num - 1.0) < 1e-9:
            return 1.0
        raise ValueError(f"2 万元单票满仓纪律严禁分仓，position_ratio 仅允许 0.0 或 1.0，收到 {value}")

    @model_validator(mode="after")
    def _validate_execution_consistency(self) -> "T1ExecutionPlan":
        if self.planned_shares % 100 != 0:
            raise ValueError(f"A 股买入股数必须为 100 股整数倍，收到 planned_shares={self.planned_shares}")

        if self.entry_mode == "watch_only":
            if self.position_ratio != 0.0:
                raise ValueError("entry_mode='watch_only' 时 position_ratio 必须为 0.0")
            if self.planned_shares != 0:
                raise ValueError("entry_mode='watch_only' 时 planned_shares 必须为 0")
            if self.capital_utilization_pct > 1e-9:
                raise ValueError("entry_mode='watch_only' 时 capital_utilization_pct 必须为 0.0")
        else:
            if self.position_ratio != 1.0:
                raise ValueError(f"进攻模式({self.entry_mode})下 position_ratio 必须为 1.0（单票满仓）")
            if self.planned_shares < 100:
                raise ValueError(f"进攻模式({self.entry_mode})下 planned_shares 至少为 100 股")
            if self.capital_utilization_pct <= 0.0:
                raise ValueError(f"进攻模式({self.entry_mode})下 capital_utilization_pct 必须大于 0")
        return self


class ActionChecklistItem(BaseModel):
    """操作前逐项核对清单条目。"""

    model_config = ConfigDict(extra="ignore")

    item: str = Field(..., min_length=1, description="检查项名称")
    status: ChecklistStatusLiteral = Field(..., description="核查状态：pass/warn/fail")
    detail: str = Field(..., min_length=1, description="具体核查依据")


class DecisionDashboardOutput(BaseModel):
    """大模型强制结构化输出的「2 万元主板短线进攻决策仪表盘」Pydantic Schema。"""

    model_config = ConfigDict(extra="forbid")

    core_conclusion: str = Field(
        ..., min_length=8, max_length=320, description="一句话核心研判结论"
    )
    rating: RatingLiteral = Field(
        ..., description="操作评级：强烈看多 / 谨慎看多 / 观望 / 回避"
    )
    ai_score: float = Field(
        ..., ge=0.0, le=100.0, description="AI 综合进攻评分（0~100）"
    )
    catalysts: List[str] = Field(
        ..., min_length=1, max_length=6, description="主线催化、动量爆发与右侧结构优势"
    )
    risk_alerts: List[str] = Field(
        ..., min_length=1, max_length=6, description="短线接盘陷阱、量价背离与否决点"
    )
    key_levels: KeyLevels = Field(..., description="支撑/压力/止损关键价位")
    t1_plan: T1ExecutionPlan = Field(..., description="T+1 盘前/分时机械执行计划（单票满仓或空仓观望）")
    action_checklist: List[ActionChecklistItem] = Field(
        ..., min_length=2, max_length=8, description="执行前操作检查清单"
    )
    news_digest: str = Field(
        ..., min_length=2, max_length=400, description="资讯面与公告面精炼摘要（无新闻时须如实说明）"
    )

    @field_validator("catalysts", "risk_alerts")
    @classmethod
    def _strip_non_empty_list(cls, values: List[str]) -> List[str]:
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        if not cleaned:
            raise ValueError("列表至少需要包含 1 条非空内容")
        return cleaned


class UMPRuleHit(BaseModel):
    """单条 UMP 短线接盘陷阱拦截规则命中明细。"""

    model_config = ConfigDict(extra="ignore")

    rule_code: str = Field(..., description="规则编码")
    rule_name: str = Field(..., description="规则中文名")
    action: Literal["downgrade", "veto"] = Field(..., description="规则动作：downgrade 或 veto")
    reason: str = Field(..., description="具体拦截或降级原因")
    actual_value: str = Field(default="", description="触发时的实际指标值")
    threshold: str = Field(default="", description="触发阈值说明")


class UMPVerdict(BaseModel):
    """与主 LLM 解耦的 UMP 独立规则裁判结论。"""

    model_config = ConfigDict(extra="ignore")

    status: UMPStatusLiteral = Field(..., description="最终裁决状态：pass / downgrade / veto")
    original_rating: RatingLiteral = Field(..., description="主 LLM 原始评级")
    final_rating: RatingLiteral = Field(..., description="UMP 仲裁后的最终评级")
    hits: List[UMPRuleHit] = Field(default_factory=list, description="命中的风控规则列表")
    summary: str = Field(..., description="一句话裁判摘要")


class AIDecisionRecord(BaseModel):
    """写入 SQLite 与下游展示的完整单股 AI 决策快照。"""

    model_config = ConfigDict(extra="ignore")

    run_id: str = Field(..., description="本次批跑批次号")
    as_of_date: str = Field(..., description="评估日期 YYYY-MM-DD（防未来函数基准日）")
    symbol: str = Field(..., description="标准化股票代码")
    stock_name: str = Field(..., description="股票名称")
    ref_close_price: float = Field(..., gt=0.0, description="评估日收盘参考价（前复权）")
    quant_score: float = Field(..., ge=0.0, le=100.0, description="Phase 2 确定性量化综合分")
    llm_rating: RatingLiteral = Field(..., description="LLM 原始评级")
    final_rating: RatingLiteral = Field(..., description="经 UMP 裁决后的最终评级")
    ai_score: float = Field(..., ge=0.0, le=100.0, description="LLM 综合评分")
    ump_verdict: UMPVerdict = Field(..., description="UMP 独立风控裁判结果")
    dashboard: DecisionDashboardOutput = Field(..., description="LLM 结构化决策仪表盘（含 T+1 执行计划）")
    news_status: NewsStatusLiteral = Field(default="empty", description="新闻获取状态")
    news_count: int = Field(default=0, ge=0, description="注入的有效新闻条数")
    dropped_future_news: int = Field(default=0, ge=0, description="截断丢弃的未来新闻数")
    dropped_unverified_news: int = Field(default=0, ge=0, description="截断丢弃的未核实日期新闻数")
    model_name: str = Field(..., description="模型标识（Mock 模式为 mock-llm-v2）")
    prompt_version: str = Field(..., description="Prompt 模板版本号")
    prompt_hash: str = Field(..., description="仅针对 System/User Prompt 模板文本计算的 SHA-256")
    is_mock: bool = Field(default=False, description="是否为 --mock-llm 演练模式产出")
    strategy_track: str = Field(default="v2_trend", description="所属策略轨道：v2_trend / burst_swing / limit_up_relay")
    created_at: str = Field(..., description="记录生成时间（ISO 8601）")

    def to_compact_summary(self) -> Dict[str, Any]:
        """输出适合终端与日志呈现的脱水决策摘要。"""
        plan = self.dashboard.t1_plan
        return {
            "symbol": self.symbol,
            "name": self.stock_name,
            "as_of_date": self.as_of_date,
            "ref_close": self.ref_close_price,
            "quant_score": self.quant_score,
            "ai_score": self.ai_score,
            "llm_rating": self.llm_rating,
            "final_rating": self.final_rating,
            "ump_status": self.ump_verdict.status,
            "ump_rules": [h.rule_code for h in self.ump_verdict.hits],
            "news_status": self.news_status,
            "news_count": self.news_count,
            "core_conclusion": self.dashboard.core_conclusion,
            "key_levels": self.dashboard.key_levels.model_dump(),
            "t1_plan": plan.model_dump(),
            "low_utilization_warning": bool(0.0 < plan.capital_utilization_pct < 0.75),
            "model_name": self.model_name,
            "strategy_track": self.strategy_track,
            "prompt_hash": self.prompt_hash[:12],
        }


FocusTierLiteral = Literal["primary", "backup", "hedge", "watchlist_check"]


class AccountModeSnapshot(BaseModel):
    """只读读取 portfolio.md 得到的账户运行状态快照（绝不写实盘账本）。"""

    model_config = ConfigDict(extra="ignore")

    account_mode: Literal["empty_cash", "holding_stock"] = Field(
        default="empty_cash",
        description="账户模式：empty_cash(空仓待机选股) / holding_stock(持仓应对优先，严禁新开第二票)",
    )
    total_assets: float = Field(default=20000.0, ge=0.0, description="实盘总资产（元）")
    available_cash: float = Field(default=20000.0, ge=0.0, description="可用资金（元）")
    market_value: float = Field(default=0.0, ge=0.0, description="当前持仓市值（元）")
    holdings_count: int = Field(default=0, ge=0, description="当前持仓标的数")
    holdings: List[Dict[str, Any]] = Field(default_factory=list, description="精简持仓明细列表")
    guidance: str = Field(default="", description="账户状态操作引导文案")


class FocusStockPick(BaseModel):
    """每日聚焦行动台中的单只核心盯盘标的（严格收敛至 3~4 支）。"""

    model_config = ConfigDict(extra="ignore")

    rank: int = Field(..., ge=1, le=6, description="聚焦优先级排序（1=唯一首选）")
    tier: FocusTierLiteral = Field(..., description="席位角色：primary/backup/hedge/watchlist_check")
    tier_label: str = Field(default="", description="席位中文标签，如 🥇唯一首选")
    symbol: str = Field(..., description="标准化股票代码")
    name: str = Field(default="", description="股票名称")
    latest_close: float = Field(default=0.0, ge=0.0, description="评估日收盘价（元）")
    pct_chg_1d: float | None = Field(default=None, description="评估日涨跌幅（%）")
    main_concept: str = Field(default="", description="所属领涨主线概念")
    pool_sources: List[str] = Field(default_factory=list, description="来源候选池标签列表")
    v2_rank: int | None = Field(default=None, description="V2_TREND 漏斗排名（如入围）")
    is_first_entry_10d: bool = Field(default=False, description="是否近 10 日首登 Top 20")
    appear_10d: int = Field(default=0, ge=0, description="近 10 日入选 Top 20 次数")
    quant_score: float = Field(default=0.0, description="量化综合评分")
    ai_score: float | None = Field(default=None, description="AI 综合评分（如有）")
    final_rating: str = Field(default="", description="最终操作评级")
    ump_status: str = Field(default="", description="UMP 风控状态")
    financial_brief: str = Field(default="", description="最新财报一句话健康度摘要")
    one_line_thesis: str = Field(default="", description="一句话核心入选逻辑")
    entry_mode: str = Field(default="intraday_pullback", description="建议介入模式")
    action_trigger: str = Field(default="", description="明确买入/底仓触发条件")
    abandon_condition: str = Field(default="", description="明确放弃/否决红线")
    key_prices: Dict[str, Any] = Field(default_factory=dict, description="支撑/压力/底仓止损/加仓后上移止损价")
    staged_position: Dict[str, Any] = Field(default_factory=dict, description="两段式右侧建仓精确手数与费用卡")
    chart_url: str = Field(default="", description="离线缠论复盘图路径或接口链接")
    strategy_track: str = Field(default="v2_trend", description="所属策略轨道：v2_trend / burst_swing / limit_up_relay")
    burst_loss_warn: bool = Field(default=False, description="是否触发短线爆发轨业绩亏损黄标警示")
    regime_defense_warn: bool = Field(default=False, description="是否触发短线爆发非绿灯震荡防大面警示")


class EliminatedWarningItem(BaseModel):
    """被预排雷或 UMP 淘汰的前排热门股警示条目（折叠展示，消除遗漏焦虑）。"""

    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(..., description="股票代码")
    name: str = Field(default="", description="股票名称")
    pool_sources: List[str] = Field(default_factory=list, description="原始来源池")
    rank_hint: str = Field(default="", description="原排名位置提示，如 V2 #1")
    reject_category: str = Field(default="risk_filter", description="淘汰分类：financial_loss/mine_red/ump_veto/price_cap/overheated")
    reject_reason: str = Field(default="", description="一句话淘汰原因")


class DailyFocusPlan(BaseModel):
    """每日 3 分钟聚焦行动台完整落盘契约（data_store/daily_focus_plan.json）。"""

    model_config = ConfigDict(extra="ignore")

    plan_date: str = Field(..., description="基准评估交易日 YYYY-MM-DD")
    generated_at: str = Field(..., description="计划生成时间戳（ISO 8601）")
    source: Literal["antigravity_bridge", "llm_auto", "rule_auto"] = Field(
        default="rule_auto",
        description="聚焦计划生成来源：antigravity_bridge / llm_auto / rule_auto",
    )
    model_name: str = Field(default="", description="生成所用模型或规则引擎标识")
    account_snapshot: AccountModeSnapshot = Field(default_factory=AccountModeSnapshot)
    market_regime: Dict[str, Any] = Field(default_factory=dict, description="大盘五大宽基灯号与总仓门控摘要")
    pool_funnel_stats: Dict[str, Any] = Field(default_factory=dict, description="四大候选池汇总→去重→预排雷→最终聚焦漏斗统计")
    macro_brief: str = Field(default="", description="大盘水位与外围/主线操作总基调简报")
    holding_action_plan: Dict[str, Any] | None = Field(
        default=None,
        description="持仓应对优先剧本（仅当 account_mode=holding_stock 时非空）",
    )
    focus_picks: List[FocusStockPick] = Field(default_factory=list, description="严格收敛后的 3~4 支次日核心聚焦股")
    eliminated_warnings: List[EliminatedWarningItem] = Field(
        default_factory=list,
        description="被排雷淘汰的前排热门股警示列表",
    )
    staged_entry_rules: Dict[str, Any] = Field(
        default_factory=dict,
        description="当前生效的两段式右侧建仓核心纪律参数摘要",
    )
