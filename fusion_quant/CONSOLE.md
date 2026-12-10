# Fusion Quant 自动化控制台唯一入口协议（CONSOLE.md）

> **使用方式**：在 Antigravity 对话框直接输入 **`@fusion_quant/CONSOLE.md`**（或附带自定义指令，如“重点复核 600487.SH”），Agent 须严格按以下 **四步闭环协议** 自动推进，全程简体中文、脱水输出、状态外置（单一事实来源为根目录 `../portfolio.md` 与 `../trade_log.md`，实盘账本仅由用户在 `:8866` 看板人工录入）。

---

## 环境与命令前缀约定

- **项目目录**：`d:\Amoney\fusion_quant`
- **Python 虚拟环境执行器**：优先使用 `uv`（Windows 路径若未入 `PATH` 则用 `& "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run ...`）
- **交互式复盘看板地址**：`http://127.0.0.1:8866`
- **共享实盘档案**：
  - 账户持仓：`d:\Amoney\portfolio.md`（相对路径 `../portfolio.md`）
  - 交易日志：`d:\Amoney\trade_log.md`（相对路径 `../trade_log.md`）

---

## 标准执行协议（① → ② → ③ → ④）

### 步骤 ①：检查本地控制台（`127.0.0.1:8866`）与刷新大盘水位

1. 先探测 `GET http://127.0.0.1:8866/api/health` 是否返回 `{"status": "ok"}`：
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:8866/api/health" -TimeoutSec 2
   ```
2. **若未启动**，以后台守护进程（`IsDaemon: true`）拉起本地看板，并等待 1~2 秒确认就绪：
   ```powershell
   & "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run python scripts/run_dashboard.py --host 127.0.0.1 --port 8866
   ```
3. 调用 `POST http://127.0.0.1:8866/api/actions/refresh-market` 拉取五大宽基（沪深 300、上证、深成指、创业板、中证 500），获取当前 **MA20 站上家数与绿/黄/红大盘水位**，定调当日总仓位上限。

---

### 步骤 ②：全市场沪深主板同步 + 数据门禁 → 三级漏斗 + 打板雷达 → 导出 `pending_ai_pack.json`

> **默认可交易池与数据门禁口径**：按 `.env` 中 `UNIVERSE_MODE=main_board` 与 `EXCLUDE_ST=true`，源头代码表与 Stage 1 漏斗**双保险拦截**创业板（`300/301/302`）、科创板（`688/689`）、北交所（`.BJ` / `4/8/92`）与 `ST/*ST/退`，仅保留全部沪深主板非 ST 股票（约 3,054 只）；增量同步内置重叠区前复权漂移自动重拉修复与全市场覆盖率硬门禁（默认 `<92%` 触发 `BLOCKED` 阻断后续流程，严禁带病选股）。

任选其一执行（**优先方式 A 双模盘后编排接口，一站式串联同步、数据门禁、漏斗出图、大盘水位、打板雷达与导出包**）：

- **方式 A（推荐 · `:8866` 双模盘后编排模式 B）**：
  - `POST http://127.0.0.1:8866/api/actions/run-postmarket`（Body: `{"mode":"bridge_export","universe":"all","top_n":20,"ai_top":5,"export_charts":3,"skip_sync":false,"offline":false,"scan_limit_up":true,"ignore_data_gate":false}`）→ 获取 `job_id`；
  - 轮询 `GET http://127.0.0.1:8866/api/actions/jobs/{job_id}` 至 `status == "completed"`（若返回 `status == "blocked"` 表示全市场覆盖率未达门禁，须立刻报告原因，严禁擅自勾选 `ignore_data_gate: true`）；
  - 页面可视化操作：直接在 `http://127.0.0.1:8866` 顶部「模式 B（桥接导出）」操作台点击 **Step 1 → Step 2 复制指令 → 待 6 秒自动探测高亮后点击 Step 3**。
- **方式 B（命令行全市场主板直出）**：
  ```powershell
  & "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run python scripts/run_daily.py --export-only --force --ai-top 5 --export-charts 3 --scan-limit-up
  ```
  - 如需快速调试，可附加 `--sample 50` 仅同步 50 只主板样本股；
  - 如需针对用户关注池（含当前持仓股）专项同步，可附加 `--symbols "600487.SH,601138.SH,600030.SH,..."`；
  - 若 CLI 因覆盖率门禁阻断将返回退出码 `2`（仅确认可接受缺口时才传 `--ignore-data-gate`）。

完成后确认已生成 `data_store/top20_candidates.json`（`V2_TREND` 稳健主线池）、`data_store/burst_top20_candidates.json`（`BURST_SWING` 短线爆发池）、`data_store/pending_ai_pack.json`（已按双轨自动匹配各自 Prompt 模板/Hash 与 Fuyao 估值/CYQ/扫雷/缠论/防未来新闻）、`data_store/last_sync_gate.json` 与同日 `data_store/limit_up_radar_latest.json`。

---

### 步骤 ③：内置 Gemini + 同花顺 Fuyao MCP 深度研判 → `bridge import` 入库与回测

1. 读取 `d:\Amoney\fusion_quant\data_store\pending_ai_pack.json`（重点关注 `items[]` 与 `output_schema_spec`）。
2. 对 Top 候选股逐只执行 **三轨交叉复核**，并直接调用已安装的同花顺 MCP 补齐深度底牌：
   - **财务排雷**：调用 `hithink-finance-a-share` → `get_a_share_financials_indicators` 核查 ROE、营收/扣非增速、毛利率、现金流质量与负债率；
   - **最新估值与行情核验**：调用 `get_a_share_valuations_snapshot` / `get_a_share_prices_snapshot`；
   - **必要时核查单股缠论图**：可通过 `POST http://127.0.0.1:8866/api/actions/checkup` 刷新任意自选股的离线 HTML 缠论图。
3. 严格按照 `DecisionDashboardOutput` JSON Schema（`strict_extra_forbid: true`，评级仅限 `强烈看多` / `谨慎看多` / `观望` / `回避`，按 `strategy_track` 分别输出 `v2_trend` 两段式右侧建仓或 `burst_swing` `single_shot` 单笔满仓 + `Momentum Ride` 退出，附顶层可选 `focus_plan.picks` 3~4 支次日焦点排位）生成决策文件：
   `d:\Amoney\fusion_quant\data_store\antigravity_decisions.json`
4. 执行桥接导入，**强制过按轨隔离的 Prompt Hash 与 UMP 独立风险裁判**、手数校直、以 `is_mock=0` 连同 `strategy_track` 写入 `data_store/app.db`，并自动刷新全套离线缠论图、首屏「🎯 明日聚焦行动台（`daily_focus_plan.json`）」与三轨单槽位复利扣费回测（以下两种方式等价）：
   - **HTTP 一键导入（推荐 · 与看板 Step 3 同源）**：`POST http://127.0.0.1:8866/api/bridge/import`（Body: `{"use_local_file":true,"model_name":"antigravity-gemini","run_backtest":true,"strict":true}`）
   - **CLI 导入**：
     ```powershell
     & "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run python -m src.ai_agent.bridge import --input data_store/antigravity_decisions.json --model-name antigravity-gemini
     ```

---

### 步骤 ④：汇总今日精选与账户持仓（实盘账本只读核对）

1. 调用 `GET http://127.0.0.1:8866/api/portfolio?refresh_quotes=true`（或 MCP `get_portfolio_status` 只读核对）获取最新总资产、可用资金、实时市值与持仓明细。
2. 向用户输出**精炼脱水决策简报**（严禁倾倒原始 JSON）：
   - **大盘水位与总仓上限**（绿/黄/红状态、站上 MA20 宽基数）；
   - **账户实盘状态**（总资产、可用资金、当前持仓与浮盈亏、单笔 5 元最低佣金约束提醒）；
   - **今日精选 Top 标的与 UMP 裁决汇总**（最终评级、核心逻辑、精准低吸/支撑/压力/止损价位及对应看板链接 `http://127.0.0.1:8866`）。
3. **实盘账本写权限边界（仅人工录入，AI 只读核对）**：
   - **MCP 与 AI 严禁写账本**：Agent 严禁代替用户调用任何 CLI、HTTP 接口或直接修改 `../portfolio.md` 与 `../trade_log.md`；
   - 当用户发生实盘买入或卖出成交时，请引导用户在本地看板 `http://127.0.0.1:8866` 界面人工录入成交；
   - 待用户人工录入完成后，Agent 可调用 `get_portfolio_status`（或 `GET http://127.0.0.1:8866/api/portfolio`）只读核对最新持仓、成本价与可用资金，再基于最新账本继续推演次日风控与做 T 计划。

---

## 常用维护快捷指令速查

| 场景 | 命令 / 接口 |
| :--- | :--- |
| 读取 / 刷新「🎯 明日聚焦行动台（3~4 支焦点股）」 | `GET http://127.0.0.1:8866/api/focus-plan` / `POST http://127.0.0.1:8866/api/focus-plan/refresh` |
| 双模盘后一站式编排（模式 B / 模式 A） | `POST http://127.0.0.1:8866/api/actions/run-postmarket` `{"mode":"bridge_export","universe":"all","scan_limit_up":true}` |
| 单独全市场沪深主板日 K 增量同步（含漂移修复与门禁） | `& "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run python -m src.data.sync --universe all --days 365` |
| 单股实时体检 + 缠论图 | `POST http://127.0.0.1:8866/api/actions/checkup` `{"symbol":"600487.SH"}` |
| 刷新大盘五大宽基水位 | `POST http://127.0.0.1:8866/api/actions/refresh-market` |
| 切换查看双候选池（`V2_TREND` / `BURST_SWING`） | `GET http://127.0.0.1:8866/api/candidates?pool=v2_trend` 或 `?pool=burst_swing` |
| 独立打板观察雷达 & 盘中突发放量起爆扫描与自证 | `POST http://127.0.0.1:8866/api/actions/scan-limit-up` / `/api/actions/scan-intraday-surge` / `GET /api/limit-up/backtest` |
| 单次合并拉取三轨复利回测 + 188 日爆发盲测对照 | `GET http://127.0.0.1:8866/api/backtest/report?entry_mode=next_open&include_mock=false` |
| 安全清理缓存与 3 日前旧图 | `POST http://127.0.0.1:8866/api/actions/cleanup` `{"keep_chart_days":3,"keep_cache_days":3,"clear_mock_recs":false}` |
| 查看当前实盘持仓快照 | `& "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run python -m src.web.portfolio status --refresh-quotes` |
| 运行全量单元测试 | `& "C:\Users\yxkxb\.local\bin\uv.exe" --directory d:\Amoney\fusion_quant run pytest -q -p no:cacheprovider` |
