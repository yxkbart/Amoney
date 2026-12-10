# d:\Amoney — 大 A 投研与本地融合量化工作区索引

本工作区用于个人 A 股投研决策、实盘仓位风控管理与本地量化分析，核心遵循 **“状态外置、引擎定量、AI 定性、结论落盘”** 闭环机制。

> **融合架构状态（已完成 Phase 0–3 融合 + P0/P1/P2 收官封板 · 143 项单测全绿）**：已完成以 [fusion_quant/](./fusion_quant/) 为唯一生产母体的全面演进——前复权漂移修复与覆盖率数据门禁、反量化打板观察雷达及独立自证回测、单槽位滚存复利双轨曲线（统一日期轴 SVG）、双模盘后一站式操作台（模式 B 6 秒自动探测 / 模式 A 全自动）、前后端模块化拆分（`services/` 5 子服务 + `static/js/` 8 个原生 ES Module）、离线复盘图 AI 自定义标注与安全转义、以及统一本地 Stdio MCP（11 工具，对实盘账本严格只读）已全部落地封板；旧版 `quant_sys/` 历史归档与过时计划文档已清退。

---

## 一、根目录导航

| 路径 | 类型 | 用途与定位 |
| :--- | :---: | :--- |
| [README.md](./README.md) | 公共索引 | 本工作区总览索引与统一量化引擎常用命令 |
| [AGENTS.md](./AGENTS.md) | 公共规范 | AI 协作硬规范（先读实盘档案、数据脱水、账本只读红线、8 轮熔断） |
| [portfolio.md](./portfolio.md) | 共享状态 | 实盘账户资金、持仓明细与风控红线（**唯一事实来源**） |
| [trade_log.md](./trade_log.md) | 共享日志 | 按日期倒序记录实盘成交流水、选股评分与复盘记录 |
| [fusion_quant/](./fusion_quant/) | **唯一生产母体** | 2 万元主板单票满仓融合量化系统（多源降级、DuckDB/Parquet、`czsc==1.0.2`、210 日 CYQ、独立打板雷达、UMP 拦截、Hybrid 回测、FastAPI 看板 `8866`、Antigravity 零 API 桥接、统一 Stdio MCP 与 `a-share-quant-pro` Skill 源码） |

---

## 二、唯一生产系统：`fusion_quant/`（融合全景）

```text
fusion_quant/
├── ARCHITECTURE.md                # 系统架构白皮书（含 Phase 0–3 + P0/P1/P2 全量拆解）
├── CONSOLE.md                     # Antigravity 四步自动化控制台协议入口
├── pyproject.toml / uv.lock       # uv 虚拟环境与依赖（锁定 czsc==1.0.2）
├── .env.example                   # 环境变量配置模板（含数据门禁、滑点、7 个 TREND_* 与可选 TREND_OPEN_GAP_*）
├── run_mcp.py                     # 统一本地 Stdio MCP 服务入口（全局 mcp_config.json 已指向此处）
├── start_fusion_dashboard.bat     # 一键启动 FastAPI 本地复盘看板（127.0.0.1:8866）
├── run_fusion_daily.bat           # 交易日历感知的盘后一键闭环脚本
├── skills/a-share-quant-pro/      # 统一版 a-share-quant-pro Skill 源码（已同步至全局技能目录）
├── src/
│   ├── config.py                  # Pydantic Settings 全局唯一配置、费率与门禁真相源
│   ├── mcp_server.py              # 纯标准库 JSON-RPC 2.0 Stdio MCP（11 工具：兼容 9 工具 + 2 专属工具，账本严格只读）
│   ├── data/                      # 多源降级路由、Fuyao(热股/飙升/涨停池)、前复权漂移修复与覆盖率门禁、DuckDB/Parquet、adata、五大宽基体制
│   ├── factors/                   # 激进硬筛、四维强动量、210日归一化 CYQ、独立反量化打板雷达(limit_up.py)
│   ├── czsc_engine/               # czsc==1.0.2 多周期共振、三级漏斗、离线复盘图(含 AI 指纹、自定义标注与 XSS 转义)
│   ├── ai_agent/                  # 防未来新闻聚合、Pydantic 强校验、6 闸门独立 UMP 裁判与 Antigravity 零 API 桥接
│   ├── backtest/                  # 沪深 300 基准、滑点与单票满仓摩擦、短线 + Hybrid 回测、单槽位复利曲线(portfolio_curve.py)与打板回测自证(limit_up_evaluator.py)
│   ├── web/                       # FastAPI(:8866) 双模盘后操作台、薄门面 + 5 子服务(services/)、8 模块原生 ESM 前端(static/js/)与原子记账
│   └── notify/                    # 飞书（含加签）/ 企微 / Telegram Webhook（支持 --dry-run）
├── scripts/
│   ├── run_daily.py               # 交易日历感知盘后闭环（含覆盖率门禁退出码 2 与 --scan-limit-up）
│   └── run_dashboard.py           # FastAPI 看板启动脚本
├── tests/                         # 全量离线 pytest 单元测试套件（19 模块 143 用例全绿）
└── data_store/                    # 本地零运维数据仓（Parquet、benchmarks、charts、app.db、last_sync_gate.json、radar 缓存）
```

### 2.1 常用命令速查（均在 `d:\Amoney\fusion_quant\` 下执行）

| 场景 | 执行方式 |
| :--- | :--- |
| **一键打开本地复盘看板（8866）** | 双击 `d:\Amoney\fusion_quant\start_fusion_dashboard.bat`（访问 `http://127.0.0.1:8866`，顶部直接用「模式 B / 模式 A 双模盘后操作台」） |
| **Antigravity 控制台协议一键启动** | 在对话框输入 `@fusion_quant/CONSOLE.md` |
| **Antigravity 零 API 盘后导出（含打板扫描）** | `d:\Amoney\fusion_quant\run_fusion_daily.bat --export-only --ai-top 5 --scan-limit-up` |
| **Antigravity 研判结果导入看板** | 在看板点击 Step 3 一键导入，或运行 `uv run python -m src.ai_agent.bridge import --input data_store/antigravity_decisions.json --model-name antigravity-gemini` |
| **手动测试统一本地 MCP 服务** | `d:\Amoney\fusion_quant\.venv\Scripts\python.exe d:\Amoney\fusion_quant\run_mcp.py` |
| **实盘成交人工录入（看板专用）** | 打开 `http://127.0.0.1:8866` 在看板界面人工录入成交（MCP/AI 严禁写账本，录入后可调 `get_portfolio_status` 只读核对） |
| **运行全量单元测试（143 用例）** | `uv run pytest -q -p no:cacheprovider` |

---

## 三、状态联动与维护约定

1. **实盘单一源与写权限边界**：根目录 [portfolio.md](./portfolio.md) 与 [trade_log.md](./trade_log.md) 为实盘资金与持仓单一事实来源。**MCP 与 AI 严禁写账本**，实盘买卖成交仅由用户在本地复盘看板（`http://127.0.0.1:8866`，经跨进程文件锁 + 原子替换）人工录入；用户录入完成后，AI 可调用 `get_portfolio_status` 只读核对最新状态。
2. **全局 MCP 接管**：`~/.gemini/config/mcp_config.json` 中 `a-share-quant` 已指向 `d:\Amoney\fusion_quant\.venv\Scripts\python.exe` + `d:\Amoney\fusion_quant\run_mcp.py`（严格收敛为 11 个工具），重启客户端或新会话即自动加载新底座。
3. **全局 Skill 同步**：生效目录为 `~/.gemini/config/skills/a-share-quant-pro/`，仓库版本镜像保存在 `d:\Amoney\fusion_quant\skills\a-share-quant-pro\`。
