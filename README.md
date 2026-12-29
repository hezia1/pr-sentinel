# PR-Sentinel

**代码库影响面分析与 PR 风险审查多智能体系统** — 基于 `LangGraph` 状态机、`MCP` 工具协议、`Tree-sitter` AST 静态分析与 `Docker` 隔离沙箱构建。

详细设计见 [PRD.md](./PRD.md)。

## 当前进度

- [x] **M1：项目脚手架与基础设施**（现代 `src/` Python 工程结构、`pydantic-settings` 配置管理、Docker Compose 编排 PG+pgvector / Redis / Langfuse、基础设施健康检查）
- [x] **M2：多源 Diff 接入与结构化解析**（GitHub REST API PR 拉取与工作区浅克隆、本地 Git 分支 Diff 与文件快照、Unified Diff 精确行号解析与锁文件/二进制/生成物降噪过滤）
- [x] **M3：MCP 协议入门与 `git-archaeology-mcp`**（FastMCP `stdio` Server、文件热点与历史 Revert 统计、关联 Bug Commit 检索、按 Commit 聚合的行级 Blame 上下文）
- [x] **M4：`ast-impact-mcp`（Tree-sitter 调用链）**（插件化 AST 接口 + Python Tree-sitter 解析、变更符号定位、1~N 跳跨文件反向调用图、受影响 `pytest` 单测精准映射）
- [x] **M5：`docker-sandbox-mcp`（安全隔离沙箱）**（无网/只读/CPU+内存+PIDs 限额/非 root 隔离容器、硬超时强杀与自动清理、Pytest 结构化报错精简与 Ruff/Mypy 静态分析、并发信号量与优雅降级）
- [x] **M6：统一 `MCPClientManager` 桥接层**（3 个 MCP Server 统一生命周期管理、8 个工具动态发现并转 OpenAI Function Calling Schema、按 Server 过滤工具集、调用超时封装与单 Server 故障优雅降级）
- [x] **M7：LangGraph 核心状态机 MVP（主链路）**（强类型 `ReviewState` 含并行 Reducer、`Triage_Planner` → 并行 `Impact_Analyzer` / `Git_Archaeologist` → `Evidence_Aggregator` → `Sandbox_Verifier` → `Report_Generator`、带 AST/Git/Pytest/静态分析全证据链的结构化 JSON 审查报告）
- [x] **M8：反思循环与 `harness/` 护栏中间件**（`Skeptic_Reviewer` 证据交叉核验与无证据幻觉过滤、条件反思打回 `Impact_Analyzer` 深度追查、`AgentHarness` Pydantic 校验自动重试 + 工具报错自修正 + Doom Loop 指纹检测与 Steering Prompt + 85% 硬预算强制收敛）
- [x] **M9：状态持久化与 HITL 人工审批流**（`langgraph-checkpoint-postgres` 状态持久化 + 严格 msgpack 类型白名单、`HITL_Gate` 原生 `interrupt()` 挂起、跨进程 `Command(resume=...)` 审批/驳回/补充调查恢复、以及 Time-Travel 历史检查点回溯）
- [x] **M10：Tool Output Offloading 与上下文压缩**（超 1500 Token 工具大结果自动落盘卸载为 `artifact_id` 指针、本地 `read_artifact` 按行精准翻页回查、保工具配对的滑动窗口压缩、以及 `<untrusted_code_diff>` 标签逃逸净化与 Prompt 注入检测）
- [x] **M11：长期记忆（pgvector）与模型分级路由**（PostgreSQL `pgvector` `<=>` 余弦相似度召回、人工误报反馈学习与自动抑制闭环、`ModelRouter` 强/弱模型按任务分级路由与 Token 占比统计）
- [x] **M12：FastAPI 后端网关、SSE 流式与 Redis 治理**（异步 FastAPI REST + `text/event-stream` 实时 SSE 节点流与 `Last-Event-ID` 断点续传、Redis 幂等缓存与 Lua 原子分布式任务锁防重、HITL 在线审批恢复与长期记忆 REST 接口）
- [x] **M13：Langfuse 全链路可观测性集成**（Langfuse v2 Batch Ingestion + Query 客户端、PR 级 `Trace` / 节点与 MCP 工具 `Span` / 强弱模型 `Generation`（客观 Token 与延迟，无美元估价）以及 HITL 人工审批 `Score` 回传、故障 Fail-Open 隔离）
- [x] **M14：React + TS 前端工作台与调用链可视化**（Vite + React 19 + TypeScript + Tailwind v4 + React Flow 交互式 AST 影响面拓扑图、原生 `EventSource` SSE 实时推理流、结构化证据链报告与 Langfuse 直链、高危 PR HITL 在线审批台、Unified Diff 高亮与 `pgvector` 长期记忆控制台）
- [ ] **M15：Golden Dataset、Harness 消融评测与文档**

## 目录结构

```text
pr-sentinel/
├── docker-compose.yml          # PostgreSQL+pgvector / Redis / Langfuse 基础设施编排
├── pyproject.toml              # 项目元数据、依赖与 ruff/mypy/pytest 配置
├── .env.example                # 环境变量模板
├── infra/
│   └── postgres/init.sql       # 自动启用 pgvector 并初始化 langfuse 独立库
├── scripts/
│   └── healthcheck.py          # 基础设施连通性自检入口
├── src/pr_sentinel/
│   ├── config/                 # pydantic-settings 强类型配置管理
│   ├── core/                   # 日志等公共核心能力
│   ├── infra/                  # 健康检查、Redis 缓存与锁、Langfuse 观测
│   ├── ingestion/              # (M2) GitHub PR / 本地 Git Diff 接入与解析
│   ├── mcp_servers/            # (M3-M5) git-archaeology / ast-impact / docker-sandbox
│   ├── agent/                  # (M6-M9) MCP Client、LangGraph 状态机与节点
│   ├── harness/                # (M8, M10) 护栏中间件、大结果卸载、上下文压缩
│   ├── memory/                 # (M11) pgvector 仓库长期记忆
│   ├── llm/                    # (M11) 模型分级路由
│   └── api/                    # (M12) FastAPI REST & SSE 网关
└── tests/                      # 单元测试与集成测试
```

## 快速开始（M1 验收）

### 1. 初始化环境与依赖

```bash
cp .env.example .env
uv sync --dev
```

### 2. 启动基础设施（PostgreSQL + pgvector / Redis / Langfuse）

```bash
docker compose up -d
docker compose ps
```

> 若国内拉取镜像较慢，可在 `.env` 中通过 `POSTGRES_IMAGE` / `REDIS_IMAGE` / `LANGFUSE_IMAGE` 指定镜像源。

### 3. 运行健康检查、M2 Diff 接入与单元测试

```bash
# 验证 PostgreSQL (+ pgvector)、Redis、Langfuse 全部连通
uv run python scripts/healthcheck.py

# M2：接入本地 Git Diff 或公开 GitHub PR
uv run python scripts/ingest_diff.py --local-repo . --base HEAD~1 --head HEAD
uv run python scripts/ingest_diff.py --github-url https://github.com/psf/requests/pull/6700

# M3：通过真实 MCP stdio 协议独立调通 git-archaeology-mcp 全部 3 个工具
uv run python scripts/verify_git_mcp.py --repo . --file pyproject.toml --line-start 1 --line-end 15

# M4：通过真实 MCP stdio 协议调通 ast-impact-mcp（变更符号 -> 2 跳跨文件调用链 -> 关联单测）
uv run python scripts/verify_ast_mcp.py --repo . --file src/pr_sentinel/ingestion/diff_parser.py --start-line 449 --end-line 459 --symbol parse_unified_diff --max-depth 2

# M5：构建隔离沙箱镜像并通过真实 MCP stdio 验收单测、死循环强杀与静态检查
docker build -t pr-sentinel-sandbox:py312 -f infra/sandbox/Dockerfile infra/sandbox
uv run python scripts/verify_sandbox_mcp.py

# M6：通过 MCPClientManager 统一连接全部 3 个 MCP Server（支持模拟沙箱故障降级）
uv run python scripts/verify_mcp_manager.py
uv run python scripts/verify_mcp_manager.py --simulate-sandbox-down

# M7：端到端运行 LangGraph 状态机 MVP，输出带完整证据链的审查报告（支持 --json / --offline / --no-sandbox）
uv run python scripts/run_review.py --local-repo . --base HEAD~1 --head HEAD --offline
uv run python scripts/run_review.py --local-repo . --base HEAD~1 --head HEAD --offline --json

# M8：运行 AgentHarness 故障注入自检（Schema 自修正 / 工具报错重试 / Doom Loop 纠偏 / 硬预算收敛）
uv run python scripts/verify_harness.py

# M9：PostgreSQL 持久化 + 高危 PR 挂起 + 跨进程重启审批恢复 + Time-Travel 历史回溯
uv run python scripts/hitl_review.py start --local-repo . --base HEAD~1 --head HEAD --thread-id demo-m9 --offline --no-sandbox
uv run python scripts/hitl_review.py history --thread-id demo-m9
uv run python scripts/hitl_review.py resume --thread-id demo-m9 --action approve --comment "Verified" --offline

# M10：大日志落盘卸载 + read_artifact 回查 + 滑动窗口压缩 + 防 Prompt 注入自检
uv run python scripts/verify_context_engineering.py

# M11：实时 pgvector 误报学习闭环 + ModelRouter 强/弱模型路由自检
uv run python scripts/verify_memory_and_routing.py

# M12：FastAPI 后端网关 + 实时 SSE 流式 + 本地 Redis 缓存与锁自检（或启动 HTTP 服务）
uv run python scripts/verify_api_gateway.py
uv run pr-sentinel-api --host 127.0.0.1 --port 8000

# M13：真实 Langfuse v2 全链路 Trace / Span / Generation / HITL Score 埋点与回查自检
uv run python scripts/verify_observability.py

# M14：启动前后端全栈工作台（前端 http://127.0.0.1:5173 自动代理后端 http://127.0.0.1:8000）
uv run pr-sentinel-api --host 127.0.0.1 --port 8000
cd frontend && npm install && npm test && npm run dev

# 运行单元测试与代码质量检查
uv run pytest -m "not integration"
uv run ruff check .
uv run mypy src
```
