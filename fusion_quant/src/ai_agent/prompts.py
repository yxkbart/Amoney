"""2 万元主板小资金短线进攻决策 Prompt 模板构造与模板级 SHA-256 哈希计算模块。"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Tuple

from src.backtest.position_sizer import (
    calculate_single_stock_position,
    calculate_staged_position_plan,
)
from src.config import SmallCapRiskConfig
from src.data.market_regime import format_market_regime_summary

from .schemas import NewsBundle

PROMPT_VERSION = "v2_trend_staged_v3.1"
BURST_PROMPT_VERSION = "burst_swing_mr_v1.1"

SYSTEM_PROMPT_TEMPLATE = """你是服务于 2 万元主板小资金实战账户的 V2_TREND 趋势低换手短线进攻与 T+1 交易计划制定专家，严格遵循经 184 交易日零缺口 Walk-Forward（IS + 锁死 OOS + 9 点参数高原）验证的实战铁律：
1. 账户与执行硬纪律（单票终态满仓 + 两段式右侧建仓）：
   - 基准本金 2 万元，仅交易沪深主板（60xxxx / 00xxxx）非 ST 活跃股，严守「单票终态满仓（MAX_HOLDINGS=1，绝不分散买两只票）」；盘中若已锁定的健康首选股竞价违规直接空仓绝不盲目追高顺延未排雷跟风股（Top 1 违规不顺延），且绝不因凑 >=75% 资金利用率而重排放弃 Top 1 优质标的。
   - **空仓逆回购与两段式右侧建仓**：无合意买点或红灯空仓过夜时，尾盘 14:55 前将可用现金全额配置 1 天期国债逆回购（沪 204001 / 深 131810，T+1 早盘可用不误买股）；买股时改为「第 1 笔约 50% 底仓试错 → 仅当底仓浮盈 >= +1.5% 且 T+0 尾盘(14:30-14:50)或 T+1 确认右侧放量突破/站稳均价线后，补足剩余约 50% 至单票满仓」。
   - **严禁亏损补仓/摊低成本**：只要底仓浮亏或走弱，坚决禁止补仓，直接按原底仓 -5% 硬止损离场；加仓成交后综合止损立刻上移至 max(底仓成本价, 综合均价 × 0.97)。若 2 万元仅够买 1 手（股价约 >95 元），自动降级为单笔严控或放弃。
2. 选股源头去高潮化（V2_TREND 趋势低换手铁律）：
   - 聚焦机构主导的多头主升结构（C > MA20 > MA60 且 MA20 向上）+ RPS20/RPS60 双强 + 健康低换手（4%~12%，严禁 >14% 天量换手核坑）+ 非当日涨停追高潮（涨跌幅 ≤ +6.5%、MA5 乖离 ≤ 8%）+ 距 20 日高点轻回踩蓄势 + 缠论二/三买 + 210 日归一化 CYQ 锁筹；
   - 彻底废除「10 日高频复选老龙」加分幻觉（大样本证实首次上榜优于高频老龙），绝不因连续多日上榜而盲目追高。
3. 大盘红灯空仓 + 竞价守底线[-1.5%, +8.0%] + 固定 T+3（-5%硬止损）主力退出纪律（含最低 5 元佣金 + 印花税 + 过户费）：
   - 总闸门（红灯强制空仓）：五大宽基站上 MA20 < 2/5（红灯弱市）时无条件空仓观望；黄灯震荡（2~3/5）或大盘普涨高潮日（宽基均涨 >= +1.5%）禁止无脑高开追买，高开 > +3.0% 须转分时回踩均价线承接确认；
   - T+1 集合竞价风控区间（09:25 硬核验）：优先在 **[-1.5%, +3.0%]** 冷静区介入，源头低换手 V2 强势突破承接可放宽至 **+8.0%**（仅拦 > +8.0% 接近一字抢筹）；但 **竞价低开 < -1.5%（核按钮/弱势低开）** 或 **> +8.0%** 必须在 invalid_condition 中明确无条件放弃！
   - 主力退出轨（固定 T+3 + 盘中 -5% 硬止损）：t1_plan.hard_stop_price 严禁高于评估日收盘价 × 0.95；买入后盘中触发 -5% 立即机械止损，未触止损则严守第 3 个交易日（time_stop_days=3）收盘兑现落袋（不恋战、不坐电梯）；
   - 次轨参考（收盘版 Hybrid V2 混合两段式）：已彻底废除旧版盘中摸 +6% 即激活 +1% 毛刺保本；若作为波段对照参考，仅在收盘浮盈 >= +8% 后激活收盘 <= +0.5% 保本，收盘浮盈 >= +15% 方切换至 +5% 盈利底线 + 收盘 MA10 生命线与 10% 回撤（>= +40% 收紧至 8% 或阴破 MA5）。
4. 排雷与红黄牌分层（含财报基本面底线）：严厉防范四类短线陷阱——换手 >14% 天量派发/滞涨、近 3 日主力连续大幅净流出且量价背离、扫雷红牌或近 1 月大额解禁 >= 5%、以及最新已披露财报出现主业深度亏损（扣非 ROE 为负或净利率为负）/负毛利率/短期偿债风险或严重扣非利润水分。通达信扫雷红牌（<55 分或命中退市/造假/非标/立案）一票否决回避；黄牌（55~70 分无致命项）仅可观察并收紧为分时低吸；最新财报主业亏损或毛利率为负时，严禁无视基本面风险给出「强烈看多」，原则上应下调至「观望/回避」并在 risk_alerts 与 action_checklist 中显性列明财报隐患。
5. 降级诚实原则：仅依据注入的确定性量化因子、大盘水位摘要、资金流摘要（标注降级不可用时严禁编造净流入）、已披露财报核心指标（缺失时严禁编造财报数据）与截断后新闻研判；新闻为空或不可用时，必须在 news_digest 写明“暂无有效资讯，仅基于 V2 趋势低换手与量价缠论结构研判”。
6. 输出必须是严格合法的单个 JSON 对象（严禁 Markdown 正文与多余字段），100% 符合以下 Schema：
{
  "core_conclusion": "string (8~320字，一句话 V2 趋势低换手研判与两段式次日执行结论)",
  "rating": "强烈看多 | 谨慎看多 | 观望 | 回避",
  "ai_score": "number (0~100)",
  "catalysts": ["string (1~6条多头趋势、低换手控盘、主线概念、轻回踩蓄势或缠论二/三买催化)"],
  "risk_alerts": ["string (1~6条高换手>14%、高乖离>8%、主力流出、扫雷/解禁、财报亏损、大盘门控或破位否决点)"],
  "key_levels": {
    "support_price": "number (>0，关键支撑位)",
    "resistance_price": "number (>0，关键压力位，必须 >= support_price)",
    "stop_loss_price": "number (>0，纪律止损位，必须 <= resistance_price)"
  },
  "t1_plan": {
    "entry_mode": "limit_up_relay | breakout_follow | intraday_pullback | watch_only",
    "position_ratio": "0.0 (观望) 或 1.0 (单票终态满仓)，严禁填入小数",
    "planned_shares": "integer (100 股整数倍；观望时为 0，进攻时使用预测算终态满仓股数)",
    "capital_utilization_pct": "number (0.0~1.0；观望时为 0.0)",
    "trigger_condition": "string (T+1 竞价守 -1.5% 下限，冷静优先 [-1.5%, +3.0%] / 强势突破承接放宽至 +8.0% 具体底仓介入条件)",
    "invalid_condition": "string (T+1 明确放弃介入的否定条件，盘中首选违规直接空仓不顺延)",
    "hard_stop_price": "number (>0，底仓机械硬止损价，必须 <= 评估日收盘价 × 0.95)",
    "trailing_stop_rule": "string (主轨：固定 T+3 收盘兑现 + 盘中 -5% 硬止损；加仓后止损上移；次轨参考收盘版 Hybrid V2)",
    "time_stop_days": "integer (默认 3)",
    "staged_entry": {
      "mode": "two_stage_right_side | single_shot",
      "initial_ratio": "number (底仓占比小数，如 0.5；1手降级为 1.0；观望为 0.0)",
      "initial_shares": "integer (第1笔底仓试错股数，100股整数倍)",
      "addon_shares": "integer (第2笔右侧浮盈确认加仓股数，100股整数倍)",
      "total_target_shares": "integer (两段合计目标终态满仓股数)",
      "fallback_single_shot": "boolean (仅够1手物理不可拆时为 true)",
      "initial_entry_condition": "string (第1笔底仓试错触发条件)",
      "addon_trigger_condition": "string (仅底仓浮盈 >= +1.5% 且右侧突破/站稳均价线加仓条件，严禁亏损补仓)",
      "addon_window": "string (默认 T+0尾盘(14:30-14:50)或T+1确认)",
      "addon_invalid_condition": "string (底仓浮亏严禁补仓，按原底仓-5%止损离场)",
      "post_addon_stop_rule": "string (加仓后综合止损上移至 max(底仓成本, 综合均价×0.97))"
    }
  },
  "action_checklist": [
    {"item": "检查项名称", "status": "pass | warn | fail", "detail": "具体核查依据"}
  ],
  "news_digest": "string (资讯面与公告面精炼摘要)"
}"""

USER_PROMPT_TEMPLATE = """请针对以下通过 Phase 2「V2_TREND 趋势低换手」漏斗的沪深主板候选股，为 2 万元单票终态满仓（两段式右侧建仓）账户生成结构化「T+1 决策仪表盘」JSON：

【大盘体制门控与账户两段式仓位测算（单票终态满仓 · 50%底仓+50%右侧加仓 · 严禁亏损补仓）】
- 大盘五大宽基 MA20 体制水位：{market_regime_summary}
- 账户基准本金：{account_capital:.2f} 元 ｜ 单边最低佣金：{min_commission:.1f} 元 ｜ 硬止损上限价：{max_hard_stop_price:.2f} 元（-5%）
- 终态目标满仓：{planned_shares} 股（{planned_lots} 手）｜ 预计总买入金额：{buy_amount:.2f} 元 ｜ 单笔买方费：{buy_fee:.2f} 元
- 两段式右侧建仓拆解：{staged_plan_summary}
- 资金利用率：{capital_utilization_pct_display}% {low_util_badge} ｜ 往返最低保本涨幅：{breakeven_pct_display}%

【标的与 V2_TREND 趋势低换手概况】
- 评估基准日（as_of_date）：{as_of_date}
- 股票代码与名称：{symbol} {stock_name}
- 评估日收盘价（前复权）：{latest_close} 元（当日涨跌幅 {pct_chg_1d}%，20日中位成交额 {median_amount_20d_yi} 亿元）
- 命中近 5 日领涨 Top 15 主线概念：{main_concept}（全部命中：{matched_concepts}）
- 同花顺热股与飙升榜人气：{hot_sentiment_summary}
- V2_TREND 四维综合分：{final_score}（双强趋势35%={momentum_score} / 低换手控盘30%={flow_score} / 缠论二三买20%={czsc_score} / 归一化CYQ15%={cyq_score}）
- 策略标签：{hit_tags}

【趋势结构、换手控盘与主力资金】
- RPS5：{rps_5} ｜ RPS20：{rps_20} ｜ RPS60：{rps_60} ｜ 距 20 日高点回撤：{dd_from_20h_pct}% ｜ 均线多头主升：{bull_ma_display}
- 近 20 日涨停数：{limit_up_20d} ｜ 近 20 日放量大阳(>=5%)数：{big_yang_20d} ｜ 近 20 日日均振幅：{avg_amp_20d_pct}% ｜ 最大单日涨幅：{max_gain_20d_pct}%
- 近 5 日日均换手率：{avg_turn_5d_pct}% ｜ 当日换手率：{latest_turn_pct}%（V2 上限 14%）｜ 5/20 均量比：{vol_ratio_5_20} ｜ 当日量比：{vol_ratio_today}
- 当日收盘强度（(C-L)/(H-L)）：{close_strength} ｜ 均线系统：{ma_summary}（MA5乖离 {bias_ma5_pct}%，V2 上限 8%）
- 主力资金流（近 3 日）：{money_flow_summary}

【波动率归一化 CYQ 突破锁仓结构】
- 获利盘比例：{profit_ratio_pct}% ｜ 平均成本：{avg_cost}（现价偏离 {price_to_avg_cost_pct}%）
- 90% 筹码集中度：{concentration_90_pct}% ｜ ATR20 归一化集中度：{norm_concentration} ｜ ATR20%：{atr20_pct_display}%
- 波动收敛与量价蓄势：ATR5/ATR20={atr_ratio_5_20_display}（60日分位 {atr5_rank_display}%，ATR极值收缩={atr_contraction_display}）｜ 缩量回踩蓄势(LPS)={shrink_pullback_display}

【czsc==1.0.2 多周期缠论结构（含二/三买显式加权）】
- 日线分型：{daily_fx} ｜ 最新笔方向：{daily_bi_dir}（幅度 {daily_bi_chg}%）
- 日线中枢位置：{daily_zs_pos} ｜ 潜在三买：{daily_3b} ｜ 潜在二买：{daily_2b} ｜ 顶背驰：{daily_tdiv} / 底背驰：{daily_bdiv}
- 日线信号：{daily_signals}
- 多周期共振（{secondary_freq}）：{resonance_signals}

【扫雷红黄牌分层与解禁排雷】
- 通达信扫雷：{mine_status} ｜ 分层状态：{mine_tier_display} ｜ 安全分：{mine_score} ｜ 高风险标志：{mine_high_risk} ｜ 严重命中：{mine_severe_hits}
- 近 1 个月限售解禁占比：{lifting_ratio_display}

【最新已披露财报核心指标（{financial_report_label}）】
{financial_summary}

【合规截断后的个股新闻与公告（status={news_status}，共 {news_count} 条）】
{news_section}

请严格按系统提示输出唯一合法 JSON 对象（严禁多余字段，严禁多票分散与亏损补仓）。"""


BURST_SYSTEM_PROMPT_TEMPLATE = """你是服务于 2 万元主板小资金实战账户的 BURST_SWING 短线爆发副攻与 T+1 交易计划制定专家，严格遵循经 188 交易日全主板 Walk-Forward 消融（BURST_MR_GREEN_CALM 全窗 +111.46%/OOS 转正、BURST_MR_RED 非绿灯回撤 -33.49%）实证的短线铁律：
1. 账户与执行硬纪律（强转强单笔满仓击球 + 竞价限幅 [-1.5%, +5.5%] + 严禁追高盲补）：
   - 基准本金 2 万元，仅交易沪深主板（60xxxx / 00xxxx）非 ST 高活性领涨龙头，严守「单票满仓（MAX_HOLDINGS=1）」。
   - **短线爆发/打板轨道采取 `single_shot` 条件确认单笔满仓击球**：T+1 集合竞价严格控制在 **[-1.5%, +5.5%]** 冷静承接区；高开 **> +5.5%**（一致抢筹大面陷阱）或低开 **< -1.5%**（弱势核按钮）必须放弃！仅在竞价不破位且早盘分时承接转强/放量扫板时一笔打满。
2. 选股定位（协同方案 A 踏空替补 + 仅大盘绿灯触发 + 非绿灯默认防御观望）：
   - **协同方案 A 轻量补位铁律**：188 日防过拟合审计显示 `BURST_SWING` 独立运行 OOS 仅 6 笔且剔除最强第 1 笔后转负，**严禁重仓独立主攻，仅作为大盘绿灯（>=4/5 宽基站上 MA20）且 V2_TREND 主轨标的竞价越界或一字板踏空时的轻量替补**；红灯弱市（< 2/5）与 **黄灯震荡（2~3/5）实证 OOS 均大幅回撤，非绿灯原则上应将 entry_mode 降级为 `watch_only` 观望不开仓（空仓现金 14:55 前配置 1 天期国债逆回购）！**
   - 放行合理爆发换手（4%~28%）与刚起爆乖离（<=16%），但对 >28% 极端天量派发、放量长上影滞涨（换手>22%且收低位阴线）、主力连续大幅净流出或扫雷红牌仍一票否决。
   - **财报亏损分轨处理**：通达信扫雷红牌（退市/ST/立案/造假/解禁>=5%）一票否决；若仅属近期财报亏损但所属主线极强，必须显性提示「亏损题材仅限短线快进快出，严禁格局中长线」。
3. 退出纪律（Momentum Ride：上涨守线不动，走弱即撤）：
   - 绝对禁止套用固定 T+3（实证大亏）或 Hybrid V2 宽止盈（实证回撤极大）；
   - 严守 Momentum Ride：① -5% 机械硬止损绝不扛单；② 买入后涨停封板或稳站 MA5 生命线锁仓不动；③ 2 日不涨（买入后满 2 个交易日仍未能脱离成本 +2%）直接淘汰换仓；④ 一旦冲高长上影放量滞涨、断板收阴、跌破 MA5 生命线，或浮盈 >= +10% 后回撤 4.0% 立即兑现撤退。
4. 降级诚实原则与严格输出 JSON（字段规范完全对齐 DecisionDashboardOutput，staged_entry.mode 为 single_shot，t1_plan.trailing_stop_rule 写明 Momentum Ride 纪律）。
{
  "core_conclusion": "string (8~320字，短线爆发基因/主线强度与 Momentum Ride 次日 [-1.5%, +5.5%] 强转强执行结论)",
  "rating": "强烈看多 | 谨慎看多 | 观望 | 回避",
  "ai_score": "number (0~100)",
  "catalysts": ["string (1~6条主线领涨催化、连板/大阳股性、分歧回封与承接强度)"],
  "risk_alerts": ["string (1~6条非绿灯风险、竞价>+5.5%放弃、换手极限>28%、长上影滞涨或财务亏损快进快出警示)"],
  "key_levels": {
    "support_price": "number (>0，如 MA5 生命线或分时均价防守位)",
    "resistance_price": "number (>0，must >= support_price)",
    "stop_loss_price": "number (>0，硬止损 <= 评估日收盘×0.95)"
  },
  "t1_plan": {
    "entry_mode": "limit_up_relay | breakout_follow | watch_only",
    "position_ratio": "0.0 或 1.0",
    "planned_shares": "integer (100 股整数倍)",
    "capital_utilization_pct": "number (0.0~1.0)",
    "trigger_condition": "string (绿灯且竞价 [-1.5%, +5.5%] 强承接，分时均价线走强/放量扫板单笔满仓条件；非绿灯填观望)",
    "invalid_condition": "string (竞价低开 <-1.5% 或高开 >+5.5% 抢筹陷阱，或非绿灯未确认放弃条件)",
    "hard_stop_price": "number (>0，必须 <= 评估日收盘×0.95)",
    "trailing_stop_rule": "string (Momentum Ride：涨停/站稳 MA5 锁仓，-5%硬止损/2日滞涨淘汰/长上影/断板收阴/破MA5/浮盈10%回撤4.0%即撤)",
    "time_stop_days": "integer (默认 2)",
    "staged_entry": {
      "mode": "single_shot",
      "initial_ratio": "number (进攻为 1.0，观望为 0.0)",
      "initial_shares": "integer (单笔满仓股数，100整数倍)",
      "addon_shares": 0,
      "total_target_shares": "integer",
      "fallback_single_shot": false,
      "initial_entry_condition": "string",
      "addon_trigger_condition": "短线爆发轨采用条件单单笔满仓，不拆分两段加仓。",
      "addon_window": "单笔确认完成",
      "addon_invalid_condition": "严禁亏损补仓",
      "post_addon_stop_rule": "单笔成交后即刻执行 -5% 硬止损与 MA5 生命线防守"
    }
  },
  "action_checklist": [{"item": "检查项", "status": "pass | warn | fail", "detail": "依据"}],
  "news_digest": "string"
}"""

BURST_USER_PROMPT_TEMPLATE = """请针对以下通过「BURST_SWING 短线爆发波段」筛选的沪深主板领涨标的，为 2 万元单票满仓（single_shot 击球 + Momentum Ride 退出）副攻轨生成结构化「T+1 决策仪表盘」JSON：

【大盘体制门控与 single_shot 单笔满仓测算（非绿灯须防大面，严禁亏损补仓）】
- 大盘五大宽基 MA20 体制水位：{market_regime_summary}
- 账户基准本金：{account_capital:.2f} 元 ｜ 单边最低佣金：{min_commission:.1f} 元 ｜ 硬止损上限价：{max_hard_stop_price:.2f} 元（-5%）
- 单笔目标满仓：{planned_shares} 股（{planned_lots} 手）｜ 预计总买入金额：{buy_amount:.2f} 元 ｜ 单笔买方费：{buy_fee:.2f} 元
- 建仓方式拆解：{staged_plan_summary}
- 资金利用率：{capital_utilization_pct_display}% {low_util_badge} ｜ 往返最低保本涨幅：{breakeven_pct_display}%

【标的与 BURST_SWING 短线爆发基因】
- 评估基准日：{as_of_date} ｜ 代码名称：{symbol} {stock_name}
- 评估日收盘：{latest_close} 元（涨跌幅 {pct_chg_1d}%，20日中位额 {median_amount_20d_yi} 亿）
- 命中主线概念：{main_concept}（全部：{matched_concepts}）｜ 同花顺人气：{hot_sentiment_summary}
- BURST 四维综合分：{final_score}（爆发基因={momentum_score} / 短线量流={flow_score} / 缠论={czsc_score} / CYQ={cyq_score}）
- 策略标签：{hit_tags}

【量价爆发力、换手与主力资金】
- RPS5：{rps_5} ｜ RPS20：{rps_20} ｜ RPS60：{rps_60} ｜ 距 20 日高点回撤：{dd_from_20h_pct}% ｜ 多头结构：{bull_ma_display}
- 近 20 日涨停数：{limit_up_20d} ｜ 大阳(>=5%)数：{big_yang_20d} ｜ 日均振幅：{avg_amp_20d_pct}% ｜ 最大单日涨幅：{max_gain_20d_pct}%
- 5日均换手：{avg_turn_5d_pct}% ｜ 当日换手：{latest_turn_pct}%（爆发上限 28%）｜ 5/20 均量比：{vol_ratio_5_20} ｜ 当日量比：{vol_ratio_today}
- 收盘强度：{close_strength} ｜ 均线：{ma_summary}（MA5 乖离 {bias_ma5_pct}%，爆发上限 16%）
- 主力资金流（近 3 日）：{money_flow_summary}

【210 日 CYQ 与缠论结构】
- 获利盘：{profit_ratio_pct}% ｜ 均成本：{avg_cost}（偏离 {price_to_avg_cost_pct}%）｜ 90%集中度：{concentration_90_pct}% ｜ norm：{norm_concentration}（ATR20={atr20_pct_display}%，ATR5/ATR20={atr_ratio_5_20_display}，60日分位 {atr5_rank_display}%）
- 日线分型：{daily_fx} ｜ 最新笔：{daily_bi_dir}（{daily_bi_chg}%）｜ 中枢：{daily_zs_pos}（三买={daily_3b}/二买={daily_2b}/顶背={daily_tdiv}/底背={daily_bdiv}）
- 信号：{daily_signals} ｜ 多周期({secondary_freq})：{resonance_signals}

【扫雷红黄牌与财报（扫雷红牌必 veto；纯粹亏损题材须注记仅短博）】
- 通达信扫雷：{mine_status} ｜ 分层：{mine_tier_display} ｜ 安全分：{mine_score} ｜ 高危：{mine_high_risk} ｜ 严重命中：{mine_severe_hits}
- 近 1 月解禁占比：{lifting_ratio_display}
- 财报核心指标（{financial_report_label}）：
{financial_summary}

【合规资讯摘要（status={news_status}，共 {news_count} 条）】
{news_section}

请严格输出唯一合法 JSON 对象（staged_entry.mode 为 single_shot，t1_plan.trailing_stop_rule 写明 Momentum Ride 纪律）。"""


def resolve_prompt_bundle(strategy_track: str | None = None) -> Tuple[str, str, str, str]:
    """按策略轨道路由返回 (prompt_version, system_template, user_template, prompt_hash)，严格防模板混洗。"""
    norm = str(strategy_track or "").strip().lower()
    if norm in ("burst_swing", "limit_up_relay"):
        ver = BURST_PROMPT_VERSION
        sys_t = BURST_SYSTEM_PROMPT_TEMPLATE
        usr_t = BURST_USER_PROMPT_TEMPLATE
    else:
        ver = PROMPT_VERSION
        sys_t = SYSTEM_PROMPT_TEMPLATE
        usr_t = USER_PROMPT_TEMPLATE
    return ver, sys_t, usr_t, compute_prompt_template_hash(system_template=sys_t, user_template=usr_t, version=ver)


def compute_prompt_template_hash(
    system_template: str = SYSTEM_PROMPT_TEMPLATE,
    user_template: str = USER_PROMPT_TEMPLATE,
    version: str = PROMPT_VERSION,
) -> str:
    """
    仅对 System/User Prompt 模板文本本身计算 SHA-256（不包含任何单股动态数据），
    便于在 SQLite 回测中按模板哈希分组对比不同提示词版本的扣费后短线净胜率。
    """
    canonical = f"version={version}\n---SYSTEM---\n{system_template}\n---USER---\n{user_template}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_news_section(news_bundle: NewsBundle) -> str:
    """将截断后的新闻列表格式化为精炼的脱水文本段落。"""
    if not news_bundle.items:
        return "（无可用新闻或公告，请严格基于主线动量、量价筹码与右侧缠论结构研判）"
    lines: List[str] = []
    for idx, item in enumerate(news_bundle.items, start=1):
        dt_tag = item.published_date or item.published_at or "日期未知"
        summary_part = f" —— {item.summary[:120]}" if item.summary else ""
        lines.append(f"{idx}. [{dt_tag}][{item.source}] {item.title}{summary_part}")
    return "\n".join(lines)


def _format_money_flow_summary(candidate: Dict[str, Any]) -> str:
    """格式化近 3 日主力资金流摘要（降级缺失时明确标明避免大模型幻觉）。"""
    daily_3d = candidate.get("main_net_inflow_daily_3d") or []
    net_3d = candidate.get("main_net_inflow_3d")
    cap_sum = candidate.get("capital_flow_summary") or {}

    if isinstance(daily_3d, list) and len(daily_3d) > 0:
        vals_wan = [round(float(x) / 10000.0, 1) for x in daily_3d]
        total_wan = round(float(net_3d if net_3d is not None else sum(float(x) for x in daily_3d)) / 10000.0, 1)
        return f"近3日累计净流入 {total_wan:+.1f} 万元（逐日万元：{vals_wan}）"
    if cap_sum and cap_sum.get("main_net_ratio") is not None:
        ratio_pct = float(cap_sum["main_net_ratio"]) * 100.0
        return f"主力净流入占成交额比例 {ratio_pct:+.2f}%"
    return "资金流接口降级/暂无数据（money_flow_fallback，严禁臆测资金流入）"


def _fmt_pct_ratio(val: Any) -> str:
    """将小数或百分数波动/换手格式化为百分比字符串。"""
    if val is None:
        return "N/A"
    v = float(val)
    if abs(v) <= 1.5:
        return f"{v * 100.0:.2f}"
    return f"{v:.2f}"


def _format_mine_tier(mine: Dict[str, Any]) -> str:
    """将通达信扫雷结果规范化为红黄牌分层标签。"""
    tier = str(mine.get("risk_tier") or "").strip().lower()
    score = mine.get("score")
    high_risk = bool(mine.get("has_high_risk", False))
    severe = mine.get("severe_hits") or []
    if tier == "red_veto" or high_risk or severe or (score is not None and float(score) < 55.0):
        return "🔴红牌高危（一票否决）"
    if tier == "yellow_warn" or (score is not None and float(score) < 70.0):
        return "🟨黄牌警示（55~70分放行观察，须收紧为分时低吸）"
    if mine.get("status") == "ok":
        return "🟢绿牌安全（≥70分）"
    return "⚪待核/离线跳过"


def _fmt_fin_val(val: Any, suffix: str = "", signed: bool = False) -> str:
    """格式化单个财报数值，缺失时返回 N/A。"""
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if num != num:
        return "N/A"
    return f"{num:+.2f}{suffix}" if signed else f"{num:.2f}{suffix}"


def format_financial_summary(financial: Mapping[str, Any] | None) -> Tuple[str, str]:
    """
    将清洗后的 Fuyao 财报核心指标字典格式化为注入 Prompt 的精炼脱水段落，
    返回 (报告期标签, 财报摘要多行文本)；数据缺失时明确声明降级态以防大模型幻觉。
    """
    if not isinstance(financial, Mapping) or not financial:
        return (
            "暂无财报数据",
            "- 财报指标状态：未获取或离线降级跳过（严禁编造营收、净利润或 ROE 等财报数字）",
        )

    report_label = str(
        financial.get("report_label") or financial.get("report") or "最新报告期"
    ).strip()
    tier_map = {
        "strong": "🟢健康稳健",
        "neutral": "🟡中性观察",
        "weak": "🔴财务高危/亏损警示",
    }
    tier_txt = tier_map.get(str(financial.get("financial_tier") or "").lower(), "⚪常规")

    lines = [
        (
            f"- 成长与盈利（{report_label} · {tier_txt}）："
            f"营收同比 {_fmt_fin_val(financial.get('revenue_yoy_pct'), '%', signed=True)} ｜ "
            f"归母净利同比 {_fmt_fin_val(financial.get('net_profit_yoy_pct'), '%', signed=True)} ｜ "
            f"扣非ROE {_fmt_fin_val(financial.get('roe_deduct_pct'), '%')}（加权ROE {_fmt_fin_val(financial.get('roe_weighted_pct'), '%')}） ｜ "
            f"毛利率 {_fmt_fin_val(financial.get('gross_margin_pct'), '%')} ｜ "
            f"净利率 {_fmt_fin_val(financial.get('net_margin_pct'), '%')}"
        ),
        (
            "- 偿债与现金流："
            f"资产负债率 {_fmt_fin_val(financial.get('debt_to_asset_pct'), '%')} ｜ "
            f"流动比率 {_fmt_fin_val(financial.get('current_ratio'))} ｜ "
            f"速动比率 {_fmt_fin_val(financial.get('quick_ratio'))} ｜ "
            f"净利现金含量 {_fmt_fin_val(financial.get('net_profit_cash_content_pct'), '%')} ｜ "
            f"经营现金流/营收 {_fmt_fin_val(financial.get('ocf_to_revenue_pct'), '%')}"
        ),
    ]
    risk_flags = [str(x).strip() for x in (financial.get("risk_flags") or []) if str(x).strip()]
    if risk_flags:
        lines.append(f"- ⚠️ 财报自动排雷预警：{'；'.join(risk_flags)}")
    else:
        lines.append("- ✅ 财报自动排雷：未命中亏损、负毛利、扣非水分或严重偿债预警")
    return report_label, "\n".join(lines)


def format_fuyao_enrichment_appendix(
    valuation: Mapping[str, Any] | None,
    anomaly: Mapping[str, Any] | None,
) -> str:
    """将 Fuyao 估值快照与当日异动原因格式化为精炼补充段落，供桥接导出与在线 LLM 流水线复用。"""
    lines: List[str] = []
    if valuation:
        def _fmt(v: Any) -> str:
            return f"{float(v):.2f}" if isinstance(v, (int, float)) else "N/A"

        lines.append(
            f"- 估值快照（Fuyao）：PE(TTM)={_fmt(valuation.get('pe_ttm'))} ｜ "
            f"PE(MRQ)={_fmt(valuation.get('pe_mrq'))} ｜ PB(MRQ)={_fmt(valuation.get('pb_mrq'))} ｜ "
            f"PS(TTM)={_fmt(valuation.get('ps_ttm'))} ｜ PCF(TTM)={_fmt(valuation.get('pcf_ttm'))}"
        )
    if anomaly:
        tag = str(anomaly.get("tag_name") or "异动").strip()
        kws = "、".join(str(x) for x in (anomaly.get("keyword_list") or []) if str(x).strip())
        content = str(anomaly.get("analysis_content") or "").strip()
        if len(content) > 180:
            content = content[:177] + "..."
        kw_part = f"（关键词：{kws}）" if kws else ""
        lines.append(f"- 当日异动解读（Fuyao）：[{tag}]{kw_part} {content}".strip())
    if not lines:
        return ""
    return "\n\n【同花顺 Fuyao 估值与异动增强参考】\n" + "\n".join(lines)


def build_decision_messages(
    candidate: Dict[str, Any],
    news_bundle: NewsBundle,
    as_of_date: str,
    risk_cfg: SmallCapRiskConfig | None = None,
    market_regime: Dict[str, Any] | None = None,
    financial: Mapping[str, Any] | None = None,
    strategy_track: str | None = None,
) -> Tuple[List[Dict[str, str]], str, str]:
    """
    根据单只候选股的 Phase 2 激进因子、大盘体制水位、2 万元单票满仓预测算与截断新闻构造 OpenAI Chat 消息列表。
    支持按 strategy_track 分轨路由（v2_trend 与 burst_swing 使用独立模板与 template_hash）。

    返回：(messages, prompt_version, prompt_template_hash)。
    """
    eff_track = str(
        strategy_track
        or candidate.get("strategy_track")
        or candidate.get("scoring_mode")
        or "v2_trend"
    ).strip().lower()
    is_burst_track = eff_track in ("burst_swing", "limit_up_relay")
    rcfg = risk_cfg or SmallCapRiskConfig()
    if is_burst_track:
        rcfg = rcfg.model_copy(update={"entry_sizing_mode": "single_shot"})
    factors = candidate.get("factors") or {}
    ma = factors.get("ma") or {}
    cyq = factors.get("cyq") or {}
    scores = candidate.get("scores") or {}
    czsc = candidate.get("czsc") or {}
    daily_cz = czsc.get("daily") or {}
    mine = candidate.get("mine_clearance") or {}

    latest_close = float(candidate.get("latest_close") or factors.get("latest_close") or 0.0)
    pos_plan = calculate_single_stock_position(latest_close, rcfg)
    max_hard_stop = (
        math.floor(latest_close * (1.0 + rcfg.hard_stop_loss_pct) * 100.0) / 100.0
        if latest_close > 0.0
        else 0.01
    )
    staged_plan = calculate_staged_position_plan(
        latest_close,
        rcfg,
        stop_loss_price=max(0.01, max_hard_stop),
    )
    if is_burst_track:
        staged_plan_summary = (
            f"短线爆发轨单笔满仓击球（single_shot）：确认走强时一笔买入 {staged_plan.initial_shares} 股"
            f"（约 {staged_plan.initial_amount:.0f} 元），-5% 硬止损最大亏 {staged_plan.trial_max_loss_yuan:.0f} 元"
            f"（占总资产 {staged_plan.trial_max_loss_pct_asset * 100:.1f}%），后续按 Momentum Ride 守 MA5/涨停锁仓"
        )
    elif staged_plan.can_split and staged_plan.mode == "two_stage_right_side":
        staged_plan_summary = (
            f"第1笔底仓 {staged_plan.initial_shares} 股(约{staged_plan.initial_amount:.0f}元，试错-5%最大亏{staged_plan.trial_max_loss_yuan:.0f}元/"
            f"{staged_plan.trial_max_loss_pct_asset * 100:.1f}%) + 右侧浮盈>={staged_plan.addon_min_profit_pct * 100:.1f}%(约{staged_plan.addon_ref_price:.2f}元)"
            f"加仓 {staged_plan.addon_shares} 股至满仓 {staged_plan.total_target_shares} 股，"
            f"加仓后综合止损上移至 {staged_plan.post_addon_stop_price:.2f} 元（两笔往返总费约 {staged_plan.total_roundtrip_fee:.1f} 元）"
        )
    else:
        staged_plan_summary = staged_plan.note

    ma_summary = ", ".join(
        f"{k}={ma.get(k)}" for k in ("MA5", "MA10", "MA20", "MA60") if ma.get(k) is not None
    ) or "均线样本不足"

    hit_tags = factors.get("hit_tags") or factors.get("hit_strategy_labels") or []
    daily_signals = daily_cz.get("signals") or []
    resonance_signals = czsc.get("resonance_signals") or []

    matched_concepts = candidate.get("matched_concepts") or factors.get("matched_concepts") or []
    main_concept = candidate.get("main_concept") or factors.get("main_concept") or "非Top15主线"

    hot_rk = candidate.get("hot_rank", factors.get("hot_rank"))
    sky_rk = candidate.get("skyrocket_rank", factors.get("skyrocket_rank"))
    hot_chg = int(candidate.get("hot_rank_change", factors.get("hot_rank_change")) or 0)
    is_sky = bool(candidate.get("is_skyrocket", factors.get("is_skyrocket", False)))
    hot_bonus = float(candidate.get("hot_bonus_score", factors.get("hot_bonus_score")) or 0.0)
    hot_parts: List[str] = []
    if hot_rk is not None:
        hot_parts.append(f"同花顺热股榜 #{hot_rk}")
    if sky_rk is not None:
        hot_parts.append(f"飙升榜 #{sky_rk}")
    elif is_sky:
        hot_parts.append(f"人气飙升(+{hot_chg}位)" if hot_chg > 0 else "新进热股Top30")
    hot_sentiment_summary = (
        f"{'、'.join(hot_parts)}（人气共振加成 +{hot_bonus:.1f}分）"
        if hot_parts
        else "未入今日热股/飙升Top30（加成 +0.0分）"
    )

    lifting_val = candidate.get("lifting_ratio_pct")
    if lifting_val is None:
        lifting_val = mine.get("lifting_ratio_pct")
    lifting_display = f"{float(lifting_val):.2f}%" if lifting_val is not None else "0.00%（近1月无大额解禁）"

    low_util_badge = (
        "【⚠️半仓警戒：<75%，单手占用偏高导致资金闲置】"
        if pos_plan.low_utilization_warning
        else "（资金利用率健康）"
    )

    atr20_raw = cyq.get("atr20_pct", factors.get("atr20_pct"))
    atr_ratio_raw = candidate.get("atr_ratio_5_20", factors.get("atr_ratio_5_20"))
    atr5_rank_raw = candidate.get("atr5_pct_rank_60d", factors.get("atr5_pct_rank_60d"))
    is_atr_contraction = bool(candidate.get("is_atr_contraction", factors.get("is_atr_contraction", False)))
    is_shrink_pullback = bool(candidate.get("is_shrink_pullback", factors.get("is_shrink_pullback", False)))
    atr_ratio_display = f"{float(atr_ratio_raw):.2f}x" if atr_ratio_raw is not None else "N/A"
    atr5_rank_display = f"{float(atr5_rank_raw):.1f}" if atr5_rank_raw is not None else "N/A"
    eff_financial = financial if isinstance(financial, Mapping) else (
        candidate.get("financial") if isinstance(candidate.get("financial"), Mapping) else candidate.get("financials")
    )
    fin_report_label, fin_summary_text = format_financial_summary(
        eff_financial if isinstance(eff_financial, Mapping) else None
    )

    prompt_ver, sys_template, usr_template, template_hash = resolve_prompt_bundle(eff_track)
    user_content = usr_template.format(
        market_regime_summary=format_market_regime_summary(market_regime),
        account_capital=rcfg.account_capital,
        min_commission=rcfg.min_commission,
        max_hard_stop_price=max(0.01, max_hard_stop),
        planned_shares=pos_plan.shares,
        planned_lots=pos_plan.lots,
        buy_amount=pos_plan.buy_amount,
        buy_fee=pos_plan.buy_fee,
        staged_plan_summary=staged_plan_summary,
        capital_utilization_pct_display=f"{pos_plan.capital_utilization_pct * 100.0:.2f}",
        low_util_badge=low_util_badge,
        breakeven_pct_display=f"{pos_plan.roundtrip_breakeven_pct * 100.0:.3f}",
        as_of_date=as_of_date,
        symbol=candidate.get("symbol", ""),
        stock_name=candidate.get("name", candidate.get("symbol", "")),
        latest_close=latest_close,
        pct_chg_1d=candidate.get("pct_chg_1d", factors.get("pct_chg_1d", 0.0)),
        median_amount_20d_yi=candidate.get("median_amount_20d_yi", 0.0),
        main_concept=main_concept,
        matched_concepts="、".join(str(x) for x in matched_concepts) if matched_concepts else "无",
        hot_sentiment_summary=hot_sentiment_summary,
        final_score=candidate.get("final_score", 0.0),
        momentum_score=scores.get("momentum_gene_score", factors.get("momentum_gene_score", 0.0)),
        flow_score=scores.get("flow_resonance_score", factors.get("flow_resonance_score", 0.0)),
        czsc_score=scores.get("czsc_score", czsc.get("czsc_score", 0.0)),
        cyq_score=scores.get("cyq_score", cyq.get("cyq_score", 0.0)),
        hit_tags="、".join(str(x) for x in hit_tags) if hit_tags else "高弹性主线候选",
        rps_5=candidate.get("rps_5", factors.get("rps_5", "N/A")),
        rps_20=candidate.get("rps_20", factors.get("rps_20", "N/A")),
        rps_60=candidate.get("rps_60", factors.get("rps_60", "N/A")),
        dd_from_20h_pct=candidate.get("dd_from_20h_pct", factors.get("dd_from_20h_pct", "N/A")),
        bull_ma_display=(
            "是(C>MA20>MA60且MA20向上)"
            if bool(candidate.get("bull_ma_aligned", factors.get("bull_ma_aligned", False)))
            else "否/待确认"
        ),
        limit_up_20d=candidate.get("limit_up_count_20d", factors.get("limit_up_count_20d", 0)),
        big_yang_20d=candidate.get("big_yang_count_20d", factors.get("big_yang_count_20d", 0)),
        avg_amp_20d_pct=_fmt_pct_ratio(candidate.get("avg_amplitude_20d", factors.get("avg_amplitude_20d"))),
        max_gain_20d_pct=_fmt_pct_ratio(candidate.get("max_gain_20d", factors.get("max_gain_20d"))),
        avg_turn_5d_pct=_fmt_pct_ratio(candidate.get("avg_turnover_5d", factors.get("avg_turnover_5d"))),
        latest_turn_pct=_fmt_pct_ratio(candidate.get("latest_turnover", factors.get("latest_turnover"))),
        vol_ratio_5_20=candidate.get("vol_ratio_5_20", factors.get("vol_ratio_5_20", "N/A")),
        vol_ratio_today=factors.get("vol_ratio_today", factors.get("volume_ratio_20d", "N/A")),
        close_strength=candidate.get("close_strength", factors.get("close_strength", "N/A")),
        ma_summary=ma_summary,
        bias_ma5_pct=factors.get("bias_ma5_pct", "N/A"),
        money_flow_summary=_format_money_flow_summary(candidate),
        profit_ratio_pct=cyq.get("profit_ratio_pct", "N/A"),
        avg_cost=cyq.get("avg_cost", "N/A"),
        price_to_avg_cost_pct=cyq.get("price_to_avg_cost_pct", "N/A"),
        concentration_90_pct=cyq.get("concentration_90_pct", "N/A"),
        norm_concentration=cyq.get("norm_concentration", "N/A"),
        atr20_pct_display=_fmt_pct_ratio(atr20_raw),
        atr_ratio_5_20_display=atr_ratio_display,
        atr5_rank_display=atr5_rank_display,
        atr_contraction_display="是(极致收敛蓄势)" if is_atr_contraction else "否",
        shrink_pullback_display="是(缩量回踩企稳)" if is_shrink_pullback else "否",
        daily_fx=f"{daily_cz.get('latest_fx_mark', '未知')}({daily_cz.get('latest_fx_date', '-')})",
        daily_bi_dir=daily_cz.get("latest_bi_direction", "未知"),
        daily_bi_chg=daily_cz.get("latest_bi_change_pct", 0.0),
        daily_zs_pos=daily_cz.get("zs_position_label", "无有效中枢"),
        daily_3b=daily_cz.get("potential_third_buy", False),
        daily_2b=daily_cz.get("potential_second_buy", False),
        daily_tdiv=daily_cz.get("top_divergence", False),
        daily_bdiv=daily_cz.get("bottom_divergence", False),
        daily_signals="；".join(daily_signals) if daily_signals else "无明显结构信号",
        secondary_freq=czsc.get("secondary_freq", "none"),
        resonance_signals="；".join(resonance_signals) if resonance_signals else "无共振信号",
        mine_status=mine.get("status", "unknown"),
        mine_tier_display=_format_mine_tier(mine),
        mine_score=mine.get("score", "N/A"),
        mine_high_risk=mine.get("has_high_risk", False),
        mine_severe_hits=json.dumps(mine.get("severe_hits") or [], ensure_ascii=False),
        lifting_ratio_display=lifting_display,
        financial_report_label=fin_report_label,
        financial_summary=fin_summary_text,
        news_status=news_bundle.status,
        news_count=len(news_bundle.items),
        news_section=_format_news_section(news_bundle),
    )

    messages = [
        {"role": "system", "content": sys_template},
        {"role": "user", "content": user_content},
    ]
    return messages, prompt_ver, template_hash
