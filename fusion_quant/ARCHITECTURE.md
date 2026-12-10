# Fusion Quant 重新融合项目架构拆解报告（ARCHITECTURE.md）

> **编制时间**：`2026-12-02`（Phase 0–3 全面融合 + P0/P1/P2 收官 + **Step 3 `V2_TREND` 策略正式上线**）  
> **覆盖范围**：唯一生产母体 [`fusion_quant/`](./) 与共享状态根目录 [`../`](../)  
> **核心铁律**：状态外置、引擎定量、AI 定性、UMP 裁决、数据门禁、结论落盘、全程零未来函数。

---

## 一、项目定位与代码体量盘点

### 1.1 一句话定位
面向 **2 万元沪深主板小资金 · 单票满仓（`MAX_HOLDINGS=1`）** 的纯本地、零重型运维融合量化与 AI 投研系统：以 `Parquet/DuckDB + SQLite(WAL) + 前复权漂移修复与覆盖率数据门禁 + czsc==1.0.2 + 210日归一化 CYQ + 独立打板雷达及自证回测 + 单槽位复利双轨曲线 + UMP 独立裁判 + FastAPI 双模盘后看板(:8866，前端 8 模块原生 ESM) + 零依赖统一 Stdio MCP(11工具，账本严格只读)` 为底座，严格恪守盘后离线分析与人工执行边界（不接入盘中自动下单，实盘账本仅由用户在 `:8866` 看板人工录入）。

### 1.2 实测代码规模分布
| 目录 / 子模块 | 核心职责 | 代码行数（实测） | 关键入口文件 |
| :--- | :--- | :---: | :--- |
| `fusion_quant/src/web/` | FastAPI 看板服务端、`DashboardService` 薄门面 + 5 子服务、原生零编译 8 模块 ESM 前端、双模盘后操作台、原子实盘记账 | **10,760 行** | [app.py](./src/web/app.py) (589) / [service.py](./src/web/service.py) (426) / `services/*` (3,040) / [portfolio.py](./src/web/portfolio.py) (1,124) / [app.js](./src/web/static/app.js) (193) / `static/js/*` (2,912) |
| `fusion_quant/src/data/` | 多源降级路由、Fuyao 主源、DuckDB/Parquet 存储、前复权漂移修复与覆盖率门禁、adata 防前视封装、五大宽基体制 | **5,306 行** | [fuyao_provider.py](./src/data/providers/fuyao_provider.py) (1,252) / [adata_client.py](./src/data/adata_client.py) (826) / [sync.py](./src/data/sync.py) (772) / [storage.py](./src/data/storage.py) (522) |
| `fusion_quant/src/ai_agent/` | 防未来新闻聚合、Pydantic 决策 Schema、LLM 客户端、Antigravity 零 API 桥接、UMP 独立裁判 | **3,753 行** | [ump.py](./src/ai_agent/ump.py) (859) / [bridge.py](./src/ai_agent/bridge.py) (838) / [news.py](./src/ai_agent/news.py) (534) / [llm_client.py](./src/ai_agent/llm_client.py) (406) / [pipeline.py](./src/ai_agent/pipeline.py) (405) |
| `fusion_quant/src/backtest/` | 单票满仓手数与滑点摩擦、沪深 300 基准、SQLite 推荐与打板仓储、短线 + Hybrid 回测、单槽位复利曲线、打板回测自证 | **3,597 行** | [evaluator.py](./src/backtest/evaluator.py) (1,305) / [repository.py](./src/backtest/repository.py) (771) / [limit_up_evaluator.py](./src/backtest/limit_up_evaluator.py) (434) / [benchmark.py](./src/backtest/benchmark.py) (427) / [portfolio_curve.py](./src/backtest/portfolio_curve.py) (336) / [position_sizer.py](./src/backtest/position_sizer.py) (253) |
| `fusion_quant/src/czsc_engine/` | `czsc==1.0.2` 多周期缠论适配、三级漏斗、100% 离线 `lightweight-charts` 复盘图 | **3,034 行** | [chart.py](./src/czsc_engine/chart.py) (1,261) / [adapter.py](./src/czsc_engine/adapter.py) (1,123) / [funnel.py](./src/czsc_engine/funnel.py) (612) |
| `fusion_quant/src/factors/` | 激进硬筛、四维强动量、210 日归一化 CYQ、独立反量化打板观察雷达 | **1,927 行** | [strategies.py](./src/factors/strategies.py) (466) / [momentum.py](./src/factors/momentum.py) (430) / [filters.py](./src/factors/filters.py) (362) / [limit_up.py](./src/factors/limit_up.py) (312) / [cyq.py](./src/factors/cyq.py) (307) |
| `fusion_quant/src/` (根模块) | 统一 Stdio MCP 服务端、Pydantic Settings 配置与费率/门禁唯一真相源 | **1,363 行** | [mcp_server.py](./src/mcp_server.py) (839) / [config.py](./src/config.py) (523) |
| `fusion_quant/src/notify/` | 飞书（含加签）/ 企微 / Telegram Webhook 多渠道推送与 `--dry-run` 预览 | **825 行** | [formatter.py](./src/notify/formatter.py) (340) / [channels.py](./src/notify/channels.py) (272) / [dispatcher.py](./src/notify/dispatcher.py) (176) |
| `fusion_quant/scripts/` | 盘后全链路闭环脚本（含数据门禁退出码与 `--scan-limit-up`）与看板启动器 | **601 行** | [run_daily.py](./scripts/run_daily.py) (556) / [run_dashboard.py](./scripts/run_dashboard.py) (45) |
| `fusion_quant/tests/` | 100% 离线隔离 pytest 回归套件（**184 用例全绿**） | **11,000+ 行** | 22 个测试模块（含 Phase 0–3、P0/P1/P2、Walk-Forward、Strategy V2 与 Step 3 生产上线专属回归） |

> **核心源码合计**：`fusion_quant/src/` 共 **30,565 行**（不含 `lightweight-charts.standalone.production.js` 第三方静态产物）。

---

## 二、本次「重新融合（Phase 0–3）」演进脉络与取舍

本次融合遵循 **“先排母体雷 → 再提核心性能 → 最后按统一风控口径吸收原 `quant_sys` 差异化精华”** 的四阶段路线：

### 2.1 四阶段融合明细

| 阶段 | 目标与核心改动 | 回归测试守门 |
| :--- | :--- | :--- |
| **Phase 0a**<br>母体排雷 | 修复 7 项基线缺陷：<br>1. 前端实时盘口字段名对齐（`open_price/high_price/low_price/turnover` 与 `0` 值防误判为 `-`）；<br>2. UMP 放行“观望/回避”单时不脏写 `[UMP降级转观望]`，仅在自相矛盾时中性校直；<br>3. Bridge 导入改读真实键 `decisions_preview`（兼容旧 `decisions`）确保图表重建生效；<br>4. 清除 `portfolio.py` 硬编码佣金/印花税常量，统一读取 `config.py` 费率真相源；<br>5. `BenchmarkStore` 与 `BaostockProvider` 共享登录会话，杜绝多线程死锁并支持断线自动重登；<br>6. DuckDB 跨年读 Parquet 启用 `union_by_name=true`，无缝兼容历史 8 列与新 9 列分区；<br>7. 补齐全部 7 个 `TREND_*` Hybrid 主升环境变量强类型透传。 | [test_baseline_bugfixes.py](./tests/test_baseline_bugfixes.py) |
| **Phase 0b**<br>性能与精准重建 | 落地 3 项底座增强：<br>1. 新增合并接口 `GET /api/backtest/report`，单次扫描回测引擎同时返回 `summary + records`，前端告别双扫；<br>2. 为离线 HTML 复盘图嵌入 `<!-- fusion_ai_fingerprint:... -->` 指纹注释，实现缓存命中零开销与 CLI 二次改价自动重建；<br>3. 增加可选 `TREND_OPEN_GAP_MIN_PCT / MAX_PCT` 集合竞价冷静区配置（默认关闭，半边配置自动拦截报错）。 | [test_phase0b_enhancements.py](./tests/test_phase0b_enhancements.py) |
| **Phase 1**<br>反量化打板雷达 | 将原 `quant_sys` 基于 40 交易日 1,871 笔主板实证回测的打板过滤模型迁入 [limit_up.py](./src/factors/limit_up.py)：<br>• 一票否决四大死亡雷区与低流动性微盘，输出 `M1+/M1/M2/M3` 黄金模型与涨停题材词频 Top 10；<br>• **严格隔离于主线四维 Top 20 打分**，不污染主线权重；<br>• 统一改造为 **2 万元单票满仓 + 五大宽基红黄绿大盘门控**，对接 Fuyao 涨停池分页接口与看板独立页签。 | [test_limit_up_radar.py](./tests/test_limit_up_radar.py) |
| **Phase 2**<br>离线图 AI 标注与安全转义 | 吸收原 `quant_sys` 离线复盘图可视化能力至 [chart.py](./src/czsc_engine/chart.py)：<br>• 支持 `custom_markers`（指定交易日 K 线买/卖/注标注）与 `ai_overrides`（AI 确认买点/减仓/支撑/压力/止损价位线与剧本卡片）；<br>• 补强脚本与 DOM 防注入转义（`</script>` → `<\/script>` + `escHtml`）；<br>• 暴露 `POST /api/stocks/{symbol}/chart/annotate` 并纳入决策指纹计算。 | [test_chart_ai_annotations.py](./tests/test_chart_ai_annotations.py) |
| **Phase 3**<br>统一 MCP 与 Skill 切管 | 在 [mcp_server.py](./src/mcp_server.py) 实现纯标准库零依赖 JSON-RPC 2.0 Stdio MCP：<br>• 100% 向下兼容原 `quant_sys` 9 个工具名 + 新增 2 个 `fusion_quant` 专属只读分析工具（严格收敛为 11 工具，MCP/AI 严禁写账本）；<br>• 执行期将意外 `stdout` 重定向至 `stderr`，防止污染 JSON-RPC 协议帧；<br>• 重写统一版 [SKILL.md](./skills/a-share-quant-pro/SKILL.md) 并将全局 `mcp_config.json` 与技能目录切至 `fusion_quant`。 | [test_mcp_server.py](./tests/test_mcp_server.py) |
| **P0 加固**<br>安全与底座硬加固 | 完成 4 项工程底盘加固：<br>1. MCP 彻底移除 `record_portfolio_trade` 收敛为 11 工具，账本写权限仅限 `:8866` 看板人工录入；<br>2. `RecommendationRepository` 与 `AppSQLiteStore` 统一开启 WAL + `busy_timeout=15000`，`portfolio.py` 新增纯标准库跨进程重入安全文件锁；<br>3. 抽离 `evaluate_single_stock_guards` 统一 MCP 与 UMP 风控真相源，并在 `UMPRiskUmpire` 精准接入 `GATE_LIMIT_UP_TRAP_VETO` 打板四大雷区与零未来函数雷达特征匹配；<br>4. 将 `src/web/service.py` 拆分为 `src/web/services/` 五大职责模块与 `<= 450` 行薄门面。 | [test_p0_hardening.py](./tests/test_p0_hardening.py) |
| **P1 量化闭环**<br>数据门禁、单槽位复利与打板自证 | 补齐实战级量化自证闭环：<br>1. 增量同步新增重叠区前复权漂移检测与单股全量重拉修复，并新增全市场覆盖率硬门禁（默认 `<92%` 触发 `BLOCKED`，CLI 返回退出码 `2`，双源落盘 `last_sync_gate.json` + `sync_logs`）；<br>2. 回测引入可配滑点与涨跌停板价位钳制，新增 [portfolio_curve.py](./src/backtest/portfolio_curve.py) 模拟 `MAX_HOLDINGS=1` 单槽位滚存复利、互斥交收与 Top 1 踏空不顺延铁律；<br>3. 新增 [limit_up_evaluator.py](./src/backtest/limit_up_evaluator.py) 与 `limit_up_radar_signals` 独立表，`run_daily.py` 新增 `--scan-limit-up`，实现 `M1+/M1/M2/M3` vs `VETOED_CONTROL` 隔离回测自证。 | [test_p1_quant_loop.py](./tests/test_p1_quant_loop.py) |
| **P2 收官与模块化**<br>双模操作台、ESM 拆分与视觉收口 | 完成操作台体验与前端架构收官：<br>1. 落地 `POST /api/actions/run-postmarket` 与双模盘后一站式操作台（模式 B 桥接导出 3 步向导 + 6 秒轻量自动探测 / 模式 A API 全自动 + `blocked` 终态）；<br>2. 修复 Windows 静态 JS MIME 响应头护盾，将前端 `app.js` 拆分为 `198` 行入口 + `static/js/` 8 个无环 ES Module（单文件均 `<= 600` 行）；<br>3. 看板接入原生 SVG 单槽位双轨净值折线图（**统一日期横轴**防笔数失真）、打板自证表与顶部数据门禁徽章（含前复权漂移检出/修复数）；文件删除后自动重置探测指纹缓存。 | [test_p2_console_workbench.py](./tests/test_p2_console_workbench.py) |
| **Step 3 上线**<br>`V2_TREND` 策略与固定 T+3 主轨切管 | 基于 184 天零缺口 Walk-Forward（IS/OOS）与五重防过拟合审计结论，将胜出方案正式切入生产：<br>1. 选股源头全面切换为 **`V2_TREND` 趋势低换手四维模型**（双强趋势 `RPS20/RPS60` 35% + 低换手控盘蓄势 30% + 缠论二/三买加权 20% + 归一化 CYQ 15%），并叠加去高潮化硬门控；<br>2. 退出机制确立 **固定 `T+3` 收盘兑现 + 盘中 `-5%` 硬止损** 为生产主力轨，并将 Hybrid 次轨修复为 **收盘版 Hybrid V2**；<br>3. 同步升级 UMP、Prompt `v2_trend_t3_v3.0`、看板与 MCP。 | [test_strategy_v2_production.py](./tests/test_strategy_v2_production.py) |
| **双轨实战重构**<br>`BURST_SWING` × `Momentum Ride` 全面打通 | 基于「稳定趋势低吸（`V2_TREND`）」与「短线打板/爆发波段（`BURST_SWING`）」实证分层结论完成双轨全链路贯通：<br>1. **双池并行产池与多池聚焦分轨**：`run_daily.py` 与看板批处理并行产出 `top20_candidates.json` 与 `burst_top20_candidates.json`；`focus_planner.py` 清除全局策略串台，按各自 `strategy_track` 执行两段式建仓（`v2_trend`）或 `single_shot` 单笔满仓（`burst_swing`），支持纯亏损爆发题材股按 `q3_loss_policy="yellow_warn"` 分轨警示及非绿灯防御标黄，修复前端误显「1 手高价股降级」；<br>2. **第 3 复利轨与 X3 接通看板**：`portfolio_curve.py` 新增 `momentum_ride` 第 3 条净值轨，`limit_up_evaluator.py` 补全 `X3` 真实持仓跟随组（`LU_SHORT_X3_GOLD` 等），`:8866` 看板接通 3 线复利图、187 日盲测对照表、`mr_*` 中文离场原因转译及左池 `V2 / BURST` 一键切换；<br>3. **提示词/SQLite/MCP 双轨隔离**：新增 `burst_swing_mr_v1.0` Prompt 模板与隔离 Hash、`ai_recommendations.strategy_track` 幂等迁徙、Bridge 双轨导出导入，MCP 保持严格 11 工具并在 `analyze_stock_quant` / `screen_stocks_batch` / `run_funnel_screening` / `track_recommendations` 暴露 `strategy_track`/`strategy_version`；<br>4. **盘中联动与 OOS 消融微调**：盘中突发放量起爆池与打板雷达一键透传 `"burst_swing"` 触发 `single_shot` 单笔体检及快捷自选；`short_burst_backtest.py` 新增 `mr_risk_overrides` 与 `BURST_MR_GREEN_CALM` 对照组（188 日实证全窗 `+111.46%`、IS `+105.44%`、OOS 转正 `+3.14%`、MTM 回撤收敛至 `29.70%`、胜率 `35.00%`、盈亏比 `4.73`、PF `2.00`、MC 正率 `89.3%`）。 | [test_short_burst_and_momentum_exit.py](./tests/test_short_burst_and_momentum_exit.py) |

### 2.2 明确舍弃的旧设计（原 `quant_sys/` 已彻底清退）
* **清除策略摇摆**：彻底不保留稳健/蓝筹双轨开关（`steady_swing`、`screener_tracks.py`）、1 年低位上限与日均成交额上限。
* **清除仓位割裂**：放弃原 `quant_sys` 的分仓与 `20%` 打板试错碎仓逻辑，全局唯一执行 **2 万元单票满仓（`MAX_HOLDINGS=1`）**。
* **清除双存储与双端口**：弃用 `quant_sys/data/quant.db` SQLite 行情表与 `8765` 旧端口，统一收口到 **Parquet/DuckDB + `app.db` + `8866` 看板**。

---

## 三、七层系统架构全景拆解

```mermaid
flowchart TB
    subgraph L7["⑦ 交互入口与 AI 协作层"]
        WEB["FastAPI 双模盘后看板 :8866\n(index.html / app.js + 9 个 ESM 子模块含明日聚焦行动台)"]
        MCP["统一 Stdio MCP (11工具 · 账本只读)\nrun_mcp.py / mcp_server.py"]
        CLI["盘后全链路 CLI (含数据门禁/打板)\nscripts/run_daily.py"]
        AG["协作规范与协议\nAGENTS.md / CONSOLE.md / SKILL.md"]
    end

    subgraph L6["⑥ 统一服务编排与外围输出层"]
        SVC["DashboardService 薄门面 + services/\nsrc/web/service.py & src/web/services/*"]
        PF["实盘原子记账（看板人工录入 + 跨进程锁）\nsrc/web/portfolio.py"]
        NTF["多渠道 Webhook 推送\n飞书 / 企微 / Telegram"]
    end

    subgraph L5["⑤ AI 研判、零API桥接与独立裁判层"]
        PIPE["OpenAI 兼容直连管线\npipeline.py / llm_client.py"]
        BRG["Antigravity 零API桥接 + 多池聚焦引擎\nbridge.py / focus_planner.py (Daily Focus Plan)"]
        UMP["独立 UMP 风控裁判\nump.py (7道陷阱/财报/两段式建仓校直闸门)"]
    end

    subgraph L4["④ 策略因子、缠论与双独立雷达层"]
        FNL["轨道A: 主线三级漏斗 (Top 20)\nfilters + momentum + cyq + czsc"]
        LUP["轨道B: 独立打板观察雷达\nlimit_up.py (四大雷区 + M1/M2/M3)"]
        CHT["100% 离线复盘图引擎\nchart.py (lightweight-charts + AI指纹)"]
    end

    subgraph L3["③ 扣费双轨回测、单槽位复利与打板自证层"]
        POS["单票满仓 + 两段式右侧建仓手数与摩擦成本\nposition_sizer.py"]
        EVAL["短线 + Hybrid + 两段式对比回测 & 单槽位复利\nevaluator.py / portfolio_curve.py"]
        LUEV["打板独立回测自证\nlimit_up_evaluator.py"]
    end

    subgraph L2["② 多源行情、数据门禁与大盘体制底座"]
        RTR["降级路由 + 漂移修复 + 覆盖率门禁\nproviders/router.py / sync.py"]
        ADT["adata 概念 / 资金流 / 扫雷 / 解禁\n(按日缓存防前视)"]
        REG["五大宽基 MA20 大盘体制\nmarket_regime.py"]
    end

    subgraph L1["① 本地零运维数据仓与共享状态层"]
        PQ["Parquet 按年分区 + DuckDB\ndata_store/parquet/"]
        SQL["SQLite 水位与推荐回测库\ndata_store/app.db"]
        MD["共享实盘单一事实源 (根目录)\n../portfolio.md & ../trade_log.md"]
    end

    AG --> MCP
    AG --> CLI
    WEB & MCP & CLI --> SVC
    SVC --> PF & NTF & FNL & LUP & CHT & EVAL & LUEV & BRG & PIPE
    BRG & PIPE --> UMP
    FNL & LUP & EVAL & LUEV --> POS
    FNL & LUP & REG --> RTR & ADT
    RTR --> PQ
    SVC & EVAL & LUEV & UMP --> SQL
    PF --> MD
```

### 3.1 第一层：配置、存储与共享实盘状态（唯一真相源）
* **全局配置中心**（[src/config.py](./src/config.py)）：通过 `AppSettings` 统一托管所有硬筛参数、2 万元单票满仓费率（万 2.5 佣金、单边最低 5 元、卖出万 5 印花税、十万分之一过户费）、滑点与数据门禁阈值、Hybrid 主升参数及数据源/推送开关。
* **本地零运维存储仓**（`data_store/`）：
  * `parquet/daily_bars/year=YYYY/`：按年分区存储沪深主板前复权日线，DuckDB 启用 `union_by_name=true` 聚合；
  * `parquet/benchmarks/`：五大宽基指数独立存放，避免混入全市场个股查询；
  * `app.db`：SQLite（WAL 模式）维护同步水位与 `sync_logs`、`ai_recommendations`（含 `strategy_track`、`prompt_hash` 与 `is_mock` 隔离）、`recommendation_evals` 与独立 `limit_up_radar_signals` 打板信号表；
  * `last_sync_gate.json`：记录最近一次全市场覆盖率门禁与前复权漂移修复快照（与 `sync_logs` 双源兜底）；
  * `cache/{adata,fuyao,akshare,baostock,news}/YYYY-MM-DD/`：按日防反爬、防未来缓存。
* **外置实盘档案**：根目录 [`../portfolio.md`](../portfolio.md) 与 [`../trade_log.md`](../trade_log.md) 由 [src/web/portfolio.py](./src/web/portfolio.py) 通过纯标准库跨进程重入锁（`.portfolio_ledger.lock`）+ 临时文件 `os.replace` 原子写回；**写权限严格收口至 `:8866` 看板人工录入**，MCP/AI 严禁写账本，录入后可调 `get_portfolio_status` 只读核对。

### 3.2 第二层：多源数据底座与大盘体制（`src/data/`）
* **三级行情降级链**（[router.py](./src/data/providers/router.py)）：
  1. `FuyaoProvider`（第一主力）：支持 10 股/批原生批拉、HTTP 429/`code=4001` 指数退避、估值快照（PE/PB/PS/PCF）、24h 热股/飙升榜、涨停池与交易日历；
  2. `AkShareProvider`（第二备源）：承担日线备份与 60 分钟 K 线抓取；
  3. `BaostockProvider`（兜底备源）：内置全局线程锁强制串行，并与 `BenchmarkStore` 共享会话。
* **源头股票池双保险与数据门禁**（[universe.py](./src/data/universe.py) + [sync.py](./src/data/sync.py)）：源头过滤仅留沪深主板非 ST（约 3,054 只），同步按每 200 只分批落盘 Parquet + 推进 SQLite 水位线，支持中断续传；增量同步自动抽检重叠交易日的前复权漂移并触发单股全量重拉修复，同步结束后按全市场覆盖率阈值（默认 `92%`）输出 `PASS / BLOCKED / SKIPPED_SAMPLE` 数据门禁并双源落盘至 `last_sync_gate.json` 与 SQLite `sync_logs`。
* **防前视外部因子**（[adata_client.py](./src/data/adata_client.py)）：历史日期查询 `get_hot_concepts_as_of` / `get_money_flow_as_of` 严格只读当日缓存，缺失时安全降级并标记 fallback，杜绝历史回测偷看当前概念。
* **五大宽基大盘体制**（[market_regime.py](./src/data/market_regime.py)）：监控沪深 300、上证、深成指、创业板、中证 500 站上 `MA20` 家数：
  * `4~5/5` → 🟢 `strong`（绿灯主线强攻）；
  * `2~3/5` → 🟡 `neutral`（黄灯结构轮动，收紧追高）；
  * `<2/5` → 🔴 `weak`（红灯弱市防守，强制空仓观望）；
  * 同步监测宽基均涨 `>= +1.5%` 的普涨高潮预警。

### 3.3 第三层：双独立量化轨道与离线复盘图（`src/factors/` + `src/czsc_engine/`）

#### 轨道 A：`V2_TREND` 趋势低换手三级漏斗（Top 20）
由 [funnel.py](./src/czsc_engine/funnel.py)、[filters.py](./src/factors/filters.py)、[strategies.py](./src/factors/strategies.py)、[momentum.py](./src/factors/momentum.py)、[cyq.py](./src/factors/cyq.py)、[adapter.py](./src/czsc_engine/adapter.py) 协同执行：
1. **Stage 1 基础弹性 + V2 去高潮硬门控**：沪深主板非 ST 非停牌 + 近 1 月解禁 `< 5%` + 股价 `<= 155 元` + 20 日中位成交额 `>= 1 亿`（无上限）+ 20 日均振幅 `>= 3.8%` + 5 日均换手 `>= 3.0%` + 20 日最大单日涨幅 `>= 5.0%` + **V2_TREND 硬门控**：多头主升（`C > MA20 > MA60` 且 `MA20` 向上）、`RPS20 >= 80`、`RPS60 >= 70`（横截面 `>= 30` 只时启用）、当日涨跌幅 `∈ [-4.0%, +6.5%]`（彻底剔除当日涨停高潮）、`MA5` 乖离率 `<= 8.0%`、当日换手率 `<= 14%`、20 日涨停次数 `<= 3`。
2. **Stage 2 `V2_TREND` 四维趋势综合打分（总分 100）**：
   * 双强趋势主升分（`RPS20 / RPS60` + 距 20 日高点温和回撤控制 + 趋势斜率）：**`35%`**；
   * 低换手控盘蓄势分（偏好 3%~10% 健康换手与温和量比，惩罚 >14% 天量派发；在线模式温和叠加主线/热榜/资金流共振封顶 `+10` 分，离线严格 `0` 分）：**`30%`**；
   * `czsc==1.0.2` 缠论二/三买显式加权分（基础结构分 + 日线二买 `+12` / 三买 `+12` / 底背驰 `+6` / 顶背驰 `-10` / 多周期二三买共振 `+6`）：**`20%`**；
   * `ATR20` 波动率归一化 210 日 CYQ 突破锁仓结构：**`15%`**。
3. **Stage 3A 通达信扫雷红黄牌分层**：安全分 `< 55` 或命中退市/造假/非标/立案直接**红牌一票否决**；`55~70` 分无致命项标 **`yellow_warn` 黄牌**放行，由 UMP 收紧为分时低吸。

#### 轨道 A2：`BURST_SWING` 短线爆发波段主攻伴生漏斗（Top 20 → `burst_top20_candidates.json`）
由 `run_burst_companion_funnel`（[funnel.py](./src/czsc_engine/funnel.py)）与 `evaluate_burst_swing_gate`（[filters.py](./src/factors/filters.py)）、`score_burst_swing_gene` / `score_burst_swing_flow`（[momentum.py](./src/factors/momentum.py)）协同执行，与轨道 A 并行产出而不混淆：
* 放开单日涨幅上限至 `+10.5%` 覆盖首板/二板突破，收紧收盘强度 `>= 0.65`、收盘站上 `MA20`、`MA5` 乖离 `<= 16%` 与活跃换手 `[4%, 28%]`；
* 采用 `RPS5/RPS20` 短线加速 + 封板换手接力评分，强制搭配 **`single_shot` 单笔满仓击球**与 **`Momentum Ride`（上涨/涨停/站稳 MA5 锁仓，走弱即撤）**；
* 纯亏损爆发题材股在聚焦台受 `q3_loss_policy="yellow_warn"` 保护（标黄提示禁格局），但通达信扫雷红牌仍一票否决。

#### 轨道 B：独立反量化打板观察雷达 & 盘中突发放量起爆雷达
位于 [limit_up.py](./src/factors/limit_up.py)，与主线 Top 20 完全解耦：
* **四大死亡雷区一票否决**（+ 微盘低流动性 `< 1.2 亿`）：
  1. 尾盘偷袭（封板 `>= 14:30`）；
  2. 一字/极窄幅断层（振幅 `< 2.0%`）；
  3. 大盘高潮日（上证涨幅 `> +0.5%`）；
  4. 大成交中军（当日成交额 `>= 30 亿元`）。
* **黄金观察模型**：`M1+`（温和换手 `2%~7%` 且量比 `1.2~3.5`）、`M1`（温和换手强板）、`M2`（`open_times >= 4` 烂板弱转强池）、`M3`（`>= 4` 板空间真龙），统一按次日涨停预估买价核算 2 万元单票满仓手数与 `affordable` 标记。

#### 100% 离线复盘图引擎
位于 [chart.py](./src/czsc_engine/chart.py)，内联 `lightweight-charts` JS 资产，支持自动叠加缠论笔/中枢/买卖点、AI 确认价位线（买点/减仓/支撑/压力/止损）、建议卡片与自定义日期 K 线标注，内嵌安全转义与 AI 决策指纹。

### 3.4 第四层：AI 研判、零 API 桥接与 UMP 独立裁判（`src/ai_agent/`）
* **双轨 AI 驱动**：支持 OpenAI 兼容 API 直连（[pipeline.py](./src/ai_agent/pipeline.py)）与 **Antigravity 零 API 桥接**（[bridge.py](./src/ai_agent/bridge.py) 导出 `pending_ai_pack.json` → 内置 Gemini + 同花顺 MCP 交叉排雷 → `bridge import` 校验入库）。
* **Pydantic 强契约**（[schemas.py](./src/ai_agent/schemas.py)）：强制产出含 `T1ExecutionPlan` 的 `DecisionDashboardOutput`，`strict_extra_forbid`，`position_ratio` 仅允许 `0.0` 或 `1.0`。
* **UMP 独立裁判**（[ump.py](./src/ai_agent/ump.py)）：与主 LLM 解耦，独立执行 **6 道风险闸门**：
  1. 大盘红灯弱市一票否决转空仓；黄灯震荡或普涨高潮日将追高计划收紧为分时低吸；
  2. `MA5` 乖离率 `> 12%` 透支防追高收紧；
  3. 当日换手 `> 25%` 且收阴/长上影（`close_strength < 0.35`）直接否决，高位爆量滞涨降级；
  4. 近 3 日主力大幅净流出且量价背离拦截；
  5. 扫雷红牌 / 近 1 月解禁 `>= 5%` 一票否决，扫雷黄牌收紧；
  6. `GATE_LIMIT_UP_TRAP_VETO` 精准对接同日打板四大死亡雷区（零未来函数匹配）；并调用 `reconcile_t1_plan_with_ump` 校直评级与执行计划。

### 3.5 第五层：扣费双轨回测、单槽位复利与打板自证引擎（`src/backtest/`）
* **仓位、滑点与摩擦测算**（[position_sizer.py](./src/backtest/position_sizer.py)）：按 2 万元本金、可配单边滑点（带涨跌停价位钳制）与最低 5 元双边佣金精确计算整百股数、往返保本涨幅及 `< 75%` 低资金利用率警告。
* **双轨扣费回测**（[evaluator.py](./src/backtest/evaluator.py)）：统一 `T+1 open` 撮合（剔除次日一字涨停买不进，持仓遇一字跌停自动顺延至首个开板日开盘卖出），并行输出：
  * **固定短线主轨（`T+3` 生产主力 + `T+1 / T+2 / T+5` 对照）**：严格执行 **固定 `T+3` 收盘兑现 + 盘中 `-5%` 硬止损**（跳空按开盘价、盘中按止损价）；
  * **收盘版 Hybrid V2 次轨（`by_trend_ride`）**：阶段一保留 `-5%` 盘中硬止损与 `3` 日时间止损，废除盘中 `+6%` 摸高误触发 `+1%` 毛刺保本，改为 **收盘 `>= +8%` 激活、收盘 `<= +0.5%` 离场**；仅当 **收盘 `>= +15%`** 晋级阶段二真主升（`+5%` 硬盈利底线 + 收盘 `MA10` 生命线 + `10%` 收盘回撤；`>= +40%` 收紧至 `8%` 回撤），叠加沪深 300 超额核算（保留 `hybrid_use_close_breakeven=False` 兼容历史消融）。
* **双轨提示词与多池聚焦（`prompts.py` + `bridge.py` + `focus_planner.py`）**：
  * `prompts.py` 隔离 **`v2_trend_t3_v3.0`**（两段式建仓 + 固定 T+3/Hybrid V2）与 **`burst_swing_mr_v1.0`**（`single_shot` + `Momentum Ride`）各自独立 Prompt 模板与 `prompt_hash`；
  * `bridge.py` 并发并入 `burst_candidates` 至 `pending_ai_pack.json`，导入时按每条记录的 `strategy_track` 隔离路由各自模板哈希、UMP 门控与 SQLite `strategy_track` 字段；
  * `focus_planner.py` 按轨道分流建仓卡片（`two_stage_right_side` vs `single_shot`），在非绿灯宏观下向爆发轨显式附加 `🟨【非绿灯防御警示】`（防重仓追高）。
* **单槽位复利三轨曲线（[portfolio_curve.py](./src/backtest/portfolio_curve.py)）**：严格执行 `MAX_HOLDINGS=1` 滚存复利、同日唯一 Top 1 锁定、持仓期互斥交收与 **Top 1 踏空/违规不顺延**铁律，并行输出 **`fixed_short (T+3)`**、**`by_trend_ride (Hybrid V2)`** 与 **`momentum_ride`** 三条复利净值序列、最大回撤、Calmar 比率与逐笔交收明细；`short_burst_backtest.py` 同步提供 187 日 Walk-Forward 消融实证对照（含 `mr_risk_overrides` 与 `BURST_MR_GREEN_CALM`）。
* **独立打板回测自证（[limit_up_evaluator.py](./src/backtest/limit_up_evaluator.py)）**：基于 `limit_up_radar_signals` 隔离表，按 `M1+ / M1 / M2 / M3`、雷区对照组 `VETOED_CONTROL` 与 **X3 真实持仓跟随组（`LU_SHORT_X3_GOLD` 等）** 分组核算 `T+1/2/3/5` 扣费净收益、封死/炸板率、可卖溢价与盈亏比。

### 3.6 第六/七层：双模 Web 看板、统一 MCP 与通知层
* **FastAPI 双模盘后看板（`127.0.0.1:8866`）**：[app.py](./src/web/app.py)（含静态 JS MIME 护盾）与原生 9 模块 ESM 前端（`backtest.js / candidates.js / core.js / focus_plan.js / limitup.js / portfolio.js / postmarket.js / stock_detail.js / system.js`）提供顶部双模盘后一站式操作台、左侧 `V2稳健池 / BURST爆发池` 一键切换、三线单槽位复利 SVG 折线图与 187 日爆发盲测表、盘中突发放量雷达一键透传 `"burst_swing"` 单笔体检与快捷自选。
* **统一 Stdio MCP（严格保持 11 工具 · 实盘账本严格只读）**：

| 分类 | 工具名 | 核心能力（含双轨参数扩展） |
| :--- | :--- | :--- |
| **向下兼容原 9 工具** | `get_market_regime` | 五大宽基 MA20 水位与高潮日判定（历史日期自动零前视重算） |
| | `analyze_stock_quant` | 单股全量体检（支持 `strategy_track="v2_trend"\|"burst_swing"` 切换打分与单笔/两段式满仓手数） |
| | `screen_stocks_batch` | 多股批量体检并分流至主线强攻池 / 观察池 / 回避池（支持 `strategy_track`） |
| | `render_stock_chart` | 输出带 AI 确认价位、建议卡片与自定义日期标注的离线复盘图 |
| | `scan_limit_up_today` | 独立反量化打板雷达扫描（四大雷区 + `M1/M2/M3` + 题材词频） |
| | `check_position_sizing` | 读取共享 `portfolio.md`，按单票满仓 + 统一费率测算手数与盈亏比 |
| | `get_portfolio_status` | 只读核对实盘总资产、可用资金与持仓明细（可选刷新 Fuyao 实时估值） |
| | `track_recommendations` | 管理 SQLite 推荐闭环（`list` / `record` / `evaluate`，支持传入与隔离 `strategy_track`） |
| | `cleanup_old_data` | 按日清理旧缓存与旧图，严格保护 Parquet 与真实推荐库 |
| **融合新增 2 专属工具** | `run_funnel_screening` | 基于本地主板 Parquet 仓执行三级漏斗（支持 `strategy_version="v2_trend"\|"burst_swing"\|"both"` 返回双池候选与 `burst_stats`） |
| | `get_backtest_report` | 单次扫描返回三轨单槽位复利曲线、`T+1/2/3/5` + Hybrid 扣费回测及 187 日爆发盲测对照 |

> **实盘账本安全边界**：MCP 已彻底移除 `record_portfolio_trade`（调用返回 JSON-RPC `-32601`）；实盘成交仅由用户在 `:8866` 看板人工录入（保留 `DashboardService.record_portfolio_trade` 与 `POST /api/portfolio/trade` 专供看板），AI 录入后可调用 `get_portfolio_status` 只读核对。

---

## 四、两条核心业务闭环

```mermaid
sequenceDiagram
    participant User as 用户 / 交易员
    participant AI as Antigravity (Gemini)
    participant CLI as run_daily / bridge / MCP
    participant Engine as fusion_quant 核心引擎
    participant Store as Parquet / app.db / portfolio.md

    Note over User,Store: 闭环 A：盘后全市场主线选股（@fusion_quant/CONSOLE.md 四步协议）
    User->>AI: 输入 @fusion_quant/CONSOLE.md
    AI->>Engine: ① 探测 :8866 看板 + 刷新五大宽基水位
    AI->>CLI: ② run_daily.py --export-only（全主板同步 + 三级漏斗）
    CLI->>Store: 写入 Parquet / 导出 pending_ai_pack.json
    AI->>AI: ③ 结合同花顺 MCP 核查财报/估值，生成 antigravity_decisions.json
    AI->>CLI: bridge import（Schema校验 + UMP独立裁判 + 入库 + 回测 + 重建图）
    CLI->>Store: 写入 app.db & 更新离线复盘图
    AI-->>User: ④ 输出脱水决策简报 + 8866 看板链接

    Note over User,Store: 闭环 B：对话式实时诊断、打板雷达与账本只读核对（a-share-quant-pro Skill）
    User->>AI: 问诊个股 / 扫描打板 / 核对最新持仓
    AI->>CLI: 调用统一 Stdio MCP（analyze / render_chart / scan_limit_up / get_portfolio_status）
    CLI->>Store: 只读 Parquet / 缓存 / portfolio.md（严禁写账本）
    AI-->>User: 输出 Fact-Check 脱水结论、离线确认图路径与 T+1 剧本（成交由用户在 :8866 看板人工录入）
```

---

## 五、代码级架构体检与后续优化建议

### 5.1 已验证的核心工程亮点
1. **防未来函数贯穿全链路**：K 线截断、按日缓存降级、新闻时间过滤、历史宽基离线重算、雷达特征按 `trade_date == stock_as_of` 严格匹配、次日一字涨停拒买与一字跌停顺延卖出，整条研究-回测-执行链路口径严格闭合。
2. **极低运维成本与双进程并发保护**：无 MySQL/Redis/MQ 等重型中间件；SQLite 全量启用 `WAL + synchronous=NORMAL + busy_timeout=15000`，实盘账本采用纯标准库跨进程重入锁保护；全套测试 100% 离线隔离运行。
3. **单一真相源与安全边界收紧**：MCP 严格收敛为 11 个工具且禁止写账本；单股硬护栏与 UMP 共享 `UMPConfig` 与 `evaluate_single_stock_guards`；`UMPRiskUmpire` 精准接入 `GATE_LIMIT_UP_TRAP_VETO` 打板雷区；`src/web/service.py` 瘦身为 `<= 450` 行薄门面。

### 5.2 实证工程债收敛状态（P0–P2 已全部清零）

| 序号 | 现状问题 / 工程项 | 当前状态 | 落盘说明 |
| :---: | :--- | :---: | :--- |
| **1** | **客户端 MCP 生效时机**：全局 `mcp_config.json` 已指向 `fusion_quant/run_mcp.py`。 | 运维提示 | 新会话自动加载 11 个只读/分析工具（含 `run_funnel_screening`、`get_backtest_report`，彻底移除 `record_portfolio_trade`）。 |
| **2** | **前后端大单体彻底解耦**：后端 [service.py](./src/web/service.py)（426 行）拆为 `services/` 5 子服务；前端 [app.js](./src/web/static/app.js)（193 行）拆为 `static/js/` 8 个无环 ES Module。 | ✅ 已完成（P0+P2） | 单模块均严守行数红线（`service.py <= 450`、`app.js <= 200`、JS 子模块均 `<= 600`），并经 Node ESM 语法、DAG 环检测与 MIME 护盾单测守门。 |
| **3** | **双进程并发写保护**：SQLite 全覆盖 WAL + 15s 忙等超时，实盘账本补齐纯标准库跨进程重入锁。 | ✅ 已完成（P0） | `RecommendationRepository` 与 `AppSQLiteStore` 统一开启 WAL；`portfolio.py` 单锁包裹 `portfolio.md` + `trade_log.md` 原子写入。 |
| **4** | **风控护栏单一真相源与打板雷区接入 UMP**：消除 `mcp_server.py` 与 `ump.py` 双处硬编码漂移。 | ✅ 已完成（P0） | 抽离 `evaluate_single_stock_guards`，UMP 接入 `GATE_LIMIT_UP_TRAP_VETO`（含防缺省误杀保护）。 |
| **5** | **数据门禁、单槽位复利曲线与打板自动化回测闭环**：补齐生产级自证与盘后一站式操作台。 | ✅ 已完成（P1+P2） | 新增前复权漂移修复与覆盖率门禁、`portfolio_curve.py`（统一日期轴 SVG 双轨图）、`limit_up_evaluator.py`（`--scan-limit-up` 自动归档自证）与双模盘后操作台（模式 B 6 秒探测 / 模式 A 全自动）。 |
