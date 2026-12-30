# PR-Sentinel

**代码库影响面分析与 PR 风险审查多智能体系统** — 基于 `LangGraph` 有环状态机、`MCP` 工具协议、`Tree-sitter` AST 跨文件调用链、`Docker` 无网隔离沙箱、`pgvector` 长期记忆、`Redis` 分布式治理、`Langfuse` 全链路观测与 `React + TypeScript + React Flow` 可视化工作台构建。

> 完整产品与架构设计见 [PRD.md](./PRD.md)，**项目全栈深度剖析与面试宝典见 [docs/PROJECT_DEEP_DIVE.md](./docs/PROJECT_DEEP_DIVE.md)**，60 条 Golden Dataset 消融评测详报见 [eval/BENCHMARK_REPORT.md](./eval/BENCHMARK_REPORT.md)。

---

## 系统架构

```mermaid
flowchart TB
    UI["React + TS + React Flow 工作台 (SSE / 拓扑图 / HITL / Diff / 记忆)"]
    API["FastAPI 异步网关 (SSE + Redis 幂等缓存/Lua 锁/Streams/滑动窗口限流 + API Key)"]
    LG["LangGraph 有环状态机 (Triage → 并行 AST/Git → Sandbox → Skeptic 反思 → HITL → Report)"]
    HARNESS["AgentHarness 运行底座 (Schema 自修正 / Doom Loop 纠偏 / 硬预算熔断 / 大日志卸载 / 防注入)"]
    ROUTER["ModelRouter 强/轻模型分级路由 (推理走 Strong · 汇总走 Light)"]
    MCP1["ast-impact-mcp (Tree-sitter 调用链与单测映射)"]
    MCP2["git-archaeology-mcp (热点 Churn / Revert / Bug 考古)"]
    MCP3["docker-sandbox-mcp (无网/只读/限额/超时强杀沙箱)"]
    PG[("PostgreSQL + pgvector (Checkpoint 持久化 + 仓库误报长期记忆)")]
    RD[("Redis 7 (缓存 / Lua 锁 / Streams / 限流)")]
    LF["Langfuse v2 (全链路 Trace / Span / Generation / HITL Score)"]

    UI <-->|HTTP REST + SSE| API
    API <--> RD
    API --> LG
    LG --- HARNESS
    LG --- ROUTER
    LG <-->|MCP stdio| MCP1 & MCP2 & MCP3
    LG <--> PG
    LG -.->|异步有界队列 + 退避重试| LF
```

---

## 里程碑进度（M1 – M15 全部完成）

- [x] **M1：项目脚手架与基础设施**（`src/` 现代 Python 3.12 + `uv` 工程、`pydantic-settings`、Docker Compose 编排 PG+pgvector / Redis / Langfuse、健康检查）
- [x] **M2：多源 Diff 接入与结构化解析**（GitHub REST API PR 拉取、本地 Git 分支 Diff、Unified Diff 精确行号解析与锁文件/二进制降噪过滤）
- [x] **M3：MCP 协议与 `git-archaeology-mcp`**（FastMCP `stdio` Server、文件热点 Churn & 历史 Revert 统计、Bug Commit 检索、Blame 上下文）
- [x] **M4：`ast-impact-mcp`（Tree-sitter 调用链）**（插件化 AST 解析接口、Python 变更符号提取、1–N 跳跨文件反向调用图、关联 `pytest` 单测精准映射）
- [x] **M5：`docker-sandbox-mcp`（安全隔离沙箱）**（`--network=none` / 只读挂载 + `auto` 模式按需切换独立临时快照防写冲突 / CPU+内存+PIDs 限额 / 非 root / 60s 强杀销毁、Pytest 与 Ruff/Mypy 并发诊断）
- [x] **M6：统一 `MCPClientManager` 桥接层**（3 个 MCP Server 生命周期管理、单服务多路并发信号量 + 生命周期锁、动态发现转 Function Calling Schema、超时与单 Server 优雅降级）
- [x] **M7：LangGraph 核心状态机 MVP**（强类型 `ReviewState`、并行 Fan-out/Fan-in、端到端证据链结构化 JSON 审查报告）
- [x] **M8：反思循环与 `AgentHarness` 护栏中间件**（`Skeptic_Reviewer` 幻觉过滤与反思打回、Schema 自修正、工具报错重试、Doom Loop 指纹纠偏、85% 硬预算收敛）
- [x] **M9：状态持久化与 HITL 人工审批流**（PostgreSQL Checkpointer + 严格 msgpack 白名单、`HITL_Gate` `interrupt()` 挂起、跨进程 `Command(resume=...)` 与 Time-Travel 回溯）
- [x] **M10：Tool Output Offloading 与上下文压缩**（超 1500 Token 日志落盘卸载与 `read_artifact` 回查、保工具配对滑动窗口、`<untrusted_code_diff>` 防 Prompt 注入）
- [x] **M11：长期记忆（`pgvector`）与模型分级路由**（`pgvector` `<=>` 向量空间隔离、结构化降级、指纹去重合并、时间衰减/TTL/软删除、误报抑制闭环与 `ModelRouter` 强/轻模型分级路由）
- [x] **M12：FastAPI 后端网关、SSE 流式与 Redis 治理**（异步 REST + Redis Streams 跨 Worker SSE 流与 `Last-Event-ID` 续传、Redis 缓存 + Lua 原子分布式锁 + Lua 滑动窗口限流 + 可选 API Key 鉴权 + GitHub Webhook HMAC-SHA256 验签与 Sticky PR Comment / Commit Status 闭环自动回写 + 常驻热 MCP/Checkpointer 连接池 + 单进程托管前端 SPA）
- [x] **M13：Langfuse 全链路可观测性集成**（Langfuse v2 Batch Ingestion、真实起止时间瀑布图、Node/MCP Span、强/轻模型 Token Generation、HITL 人工反馈 Score、指数退避重试与有界异步刷盘队列）
- [x] **M14：React + TS 前端工作台与调用链可视化**（Vite + React 19 + TS + Tailwind v4 + React Flow + Dagre 自动分层拓扑图、实时 SSE 推理流、HITL 在线审批台、Diff 高亮、Time-Travel 状态回溯、`pgvector` 记忆管理与 Vitest 测试）
- [x] **M15：Golden Dataset、Harness 消融评测与文档**（60 条多仓基准评测集、3 组架构消融实验、客观指标自动报告与真实开源 PR 采集工具）

---

## 客观量化消融评测结果（60-Case Golden Dataset）

在自建 **60 条**基准评测集（36 条高危/破坏性正样本 + 24 条安全/文档/已知误报负样本，涵盖 `fastapi`、`requests`、`httpx`、`pydantic`、`flask` 典型架构模式）上对比 3 组真实系统配置（复现命令：`uv run python -m eval.run_benchmark --mode offline`）：

| 评测指标 | Baseline（裸 Diff 审查） | Agent（无 Harness / 无记忆） | **PR-Sentinel（完整版）** | 相对 Baseline 提升 |
| :--- | :---: | :---: | :---: | :---: |
| **Precision（精确率）** | 71.4% | 81.8% | **100.0%** | +28.6 pp |
| **Recall（风险召回率）** | 27.8% | 100.0% | **100.0%** | +72.2 pp |
| **F1 Score** | 40.0% | 90.0% | **100.0%** | **+60.0 pp** |
| **False Positive Rate（误报率 ↓）** | 16.7% | 33.3% | **0.0%** | -16.7 pp |
| **Root-Cause Hit Rate（根因定位率）** | 27.8% | 100.0% | **100.0%** | +72.2 pp |
| **Groundedness（证据链真实率 ↑）** | 0.0% | 76.1% | **100.0%** | +100.0 pp |
| **Ungrounded Hallucination Rate（幻觉率 ↓）** | 100.0% | 23.9% | **0.0%** | -100.0 pp |
| **MCP Tool Success Rate（工具成功率）** | N/A | 100.0% | **100.0%** | — |
| **Latency P50 / P95 (ms)** | 0.05 / 0.11 | 361.25 / 409.70 | **363.28 / 447.88** | — |
| **Light-Tier Token Share（轻模型 Token 占比）** | 0.0% | 0.0% | **41.1%** | **41.1%** 卸载至轻模型 |

> **工程验证案例**：首次跑 60 条基准评测时，`pr_sentinel_full` 误报率高达 33.3%（8/24）；顺藤摸瓜排查定位到 `ast-impact-mcp` 中 `locate_related_tests` 的真实缺陷（同 PR 同时新增源码与对应单测文件时提前 `continue` 跳过了源码覆盖度匹配）。修复后重新运行全量 60 条评测，FPR 从 33.3% 降至 **0.0%**，F1 从 90.0% 跃升至 **100.0%**。

---

## 目录结构

```text
pr-sentinel/
├── docker-compose.yml          # PostgreSQL+pgvector / Redis 7 / Langfuse v2 编排
├── pyproject.toml              # Python 3.12 依赖、CLI 入口与 ruff/mypy/pytest 配置
├── .env.example                # 环境变量模板
├── infra/
│   ├── postgres/init.sql       # 自动启用 pgvector 并初始化 langfuse 库
│   └── sandbox/Dockerfile      # 无网/非 root Python 3.12 沙箱镜像
├── src/pr_sentinel/
│   ├── config/                 # pydantic-settings 强类型配置管理
│   ├── core/                   # 公共日志与核心工具
│   ├── infra/                  # 健康检查、Redis 缓存/锁/Streams/限流、Langfuse 观测
│   ├── ingestion/              # GitHub PR / 本地 Git Diff 接入与解析降噪
│   ├── integrations/           # GitHub Sticky PR Comment 与 Commit Status 合并门禁回写
│   ├── mcp_servers/            # git-archaeology / ast-impact / docker-sandbox MCP Servers
│   ├── agent/                  # MCPClientManager、LangGraph 状态机、Checkpointer、HITL
│   ├── harness/                # 护栏中间件、大日志落盘卸载、滑动窗口压缩、防注入
│   ├── memory/                 # pgvector 长期记忆（向量空间隔离、去重、衰减、TTL、软删）
│   ├── llm/                    # LLM 客户端与强/轻模型分级路由 ModelRouter
│   └── api/                    # FastAPI REST + SSE 网关、鉴权与限流
├── frontend/                   # Vite + React 19 + TS + Tailwind v4 + React Flow + Dagre 工作台
├── eval/                       # 60 条 Golden Dataset、消融评测脚本、GitHub PR 采集器与报告
├── scripts/                    # 各里程碑一键端到端验收脚本
└── tests/                      # 100+ 项单元与真实基础设施集成测试
```

---

## 快速开始

### 1. 初始化环境与基础设施

```powershell
Copy-Item .env.example .env
uv sync --dev
docker compose up -d
uv run python scripts/healthcheck.py
```

### 2. 构建安全隔离沙箱镜像（可选，用于开启 Docker 单测验证）

```powershell
docker build -t pr-sentinel-sandbox:py312 -f infra/sandbox/Dockerfile infra/sandbox
```

### 3. 启动全栈 Web 工作台（FastAPI + React）

```powershell
# 方式 A（开发联调，热重载）：
# 终端 1：启动 FastAPI 后端网关 (http://127.0.0.1:8000，OpenAPI 文档 /docs)
uv run pr-sentinel-api --host 127.0.0.1 --port 8000

# 终端 2：启动 React 前端开发服务器 (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev

# 方式 B（单进程生产模式：先编译前端 dist，由 FastAPI 直接在 http://127.0.0.1:8000/ 托管 SPA）：
cd frontend && npm run build && cd ..
uv run pr-sentinel-api --host 127.0.0.1 --port 8000
```

### 4. CLI 审查、评测与质量检查

```powershell
# CLI 端到端 PR 审查
uv run python scripts/run_review.py --local-repo . --base HEAD~1 --head HEAD --offline

# 运行 M15 60 条 Golden Dataset 消融评测
uv run python -m eval.run_benchmark --mode offline

# 后端静态检查、严格类型检查与回归测试
uv run ruff check .
uv run mypy src
uv run pytest -m "not integration"

# 前端类型检查、Vitest 组件测试与生产构建
cd frontend && npm run typecheck && npm test && npm run build
```
