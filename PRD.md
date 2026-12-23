# PR-Sentinel：代码库影响面分析与 PR 风险审查多智能体系统 — PRD

> **建议仓库 / 文件夹名称**：`pr-sentinel`  
> **文档版本**：v1.0  
> **目标周期**：5–6 周（深度打磨精品版）  
> **核心定位**：面向 AI Agent 开发 / 大模型应用开发实习求职的**生产级垂直领域多智能体工程项目**

---

## 1. 项目背景与核心差异化

### 1.1 业务痛点
传统代码审查（Code Review）和市面上常见的“AI PR 审查工具”存在三大致命短板：
1. **只看 Diff 局部，不懂全局影响面**：仅把 `git diff` 塞给大模型，无法感知被修改的函数在代码库中被哪些上游模块调用，极易漏掉隐蔽的破坏性变更（Breaking Changes）。
2. **缺乏历史上下文（代码库考古缺失）**：不知道该模块历史上是否曾因类似修改引发过线上 Bug 或回滚（Revert），导致“踩重复的坑”。
3. **纯靠模型“嘴炮”，无事实校验与工程兜底**：大模型存在严重的代码幻觉，既不跑单测验证假设，遇到超长 Diff 又容易上下文溢出、遗漏关键细节，且缺乏高风险变更的人工介入（Human-in-the-loop）机制。

### 1.2 项目定位与差异化亮点
**PR-Sentinel** 不是一个简单的“Prompt + Diff 聊天框”，而是一个**基于 LangGraph 状态机、MCP 协议、AST 静态分析与 Docker 隔离沙箱的自主代码审查多智能体系统**。

| 维度 | 普通“套壳”AI Review | PR-Sentinel（本项目） |
| :--- | :--- | :--- |
| **分析深度** | 仅看当前 PR Diff 文本 | 基于 Tree-sitter AST 构建跨文件调用链影响图 + Git 历史 Bug 考古 |
| **事实校验** | 纯大模型口头猜测 | 通过 Docker 沙箱真实运行受影响的 `pytest` 用例，用执行结果驱动反思 |
| **架构范式** | 单次 LLM 调用 / 线性 Chain | LangGraph 有环状态机（规划 → 并行取证 → 沙箱验证 → 反思纠错 → 人工审批） |
| **工具集成** | 硬编码函数 | 标准化 **MCP（Model Context Protocol）** Server 解耦三大工具域 |
| **上下文管理** | 全量塞入 Prompt（易超限） | AST 符号级摘要压缩 + 滑动窗口 + 仓库长期规范记忆（pgvector） |
| **可信度与评测** | 凭感觉好坏，无数据 | 基于真实开源 Python 仓库历史 Bug PR 构建评测集，CI 自动化量化 Recall/F1/成本 |

---

## 2. 目标用户与使用场景

### 2.1 输入源（首期范围）
1. **GitHub PR URL 模式**：用户输入公开（或配置 Token 的私有）GitHub PR 链接，系统自动拉取元数据、Diff 与对应 Commit 快照。
2. **本地 Git 仓库 Diff 模式**：指定本地 Git 仓库路径及分支对比（如 `main...feature/xxx`）或上传 `.patch` 文件，支持完全离线可控调试。
3. **目标语言范围**：首期深度支持 **Python 仓库**（Tree-sitter-python + pytest 沙箱），底层 AST 与 Test Runner 接口按插件化抽象，预留 TypeScript/Go 等多语言扩展能力。

### 2.2 核心输出物
1. **实时审查过程流（SSE）**：前端实时展示 Agent 当前所处的状态机节点、调用的 MCP 工具、入参/出参、沙箱测试日志与反思过程。
2. **交互式影响面调用图**：可视化展示“被修改符号 → 直接调用方 → 间接影响模块 → 风险等级标注”。
3. **结构化 PR 风险审查报告**：
   - 总体风险评级（Low / Medium / High / Critical）
   - 逐条风险点（精确到 `文件:行号` + 风险类型 + **证据链溯源**：AST 调用路径 / Git 历史 Commit / 沙箱报错堆栈）
   - 可执行的最小修复建议
4. **人工审批决策（Human-in-the-loop）**：当判定为 High/Critical 风险或沙箱测试失败时，状态机自动挂起，等待工程师确认“放行 / 要求 Agent 补充调查 / 驳回 PR”。

---

## 3. 系统总体架构与技术栈

### 3.1 总体架构图

```mermaid
flowchart TB
    subgraph Frontend["前端 Web 应用 (React + TypeScript)"]
        UI_Input["PR / Local Git 任务提交"]
        UI_Stream["SSE 实时推理与工具调用流"]
        UI_Graph["AST 影响面调用图可视化"]
        UI_HITL["Human-in-the-loop 审批控制台"]
    end

    subgraph Backend["后端服务层 (FastAPI + Asyncio)"]
        API["REST & SSE Gateway"]
        RateLimit["Redis 限流 / 幂等 / 结果缓存"]
        Orchestrator["LangGraph 状态机编排引擎"]
        Memory["分层记忆与上下文压缩器"]
        Router["模型分级路由 (强模型规划 / 轻量模型摘要)"]
    end

    subgraph MCP_Layer["标准化 MCP 工具层 (MCP Servers)"]
        MCP_AST["ast-impact-mcp<br/>(Tree-sitter 符号与调用链解析)"]
        MCP_Git["git-archaeology-mcp<br/>(Git Blame / 历史 Revert / 关联 Commit)"]
        MCP_Sandbox["docker-sandbox-mcp<br/>(隔离容器内运行 pytest / 静态检查)"]
    end

    subgraph Infra["存储、沙箱与可观测性"]
        PG["PostgreSQL + pgvector<br/>(LangGraph Checkpointer + 长期规范记忆)"]
        Redis["Redis<br/>(高频 Diff 缓存 + 任务状态锁)"]
        Docker["Docker Engine<br/>(无网/限额/超时熔断沙箱)"]
        Langfuse["Langfuse<br/>(全链路 Trace + Token 成本监控)"]
    end

    UI_Input --> API
    API --> UI_Stream
    API --> UI_Graph
    UI_HITL --> API

    API --> RateLimit --> Orchestrator
    Orchestrator <--> Memory
    Orchestrator --> Router
    Orchestrator <--> MCP_AST
    Orchestrator <--> MCP_Git
    Orchestrator <--> MCP_Sandbox

    MCP_Sandbox --> Docker
    Orchestrator <--> PG
    Memory <--> PG
    RateLimit <--> Redis
    Orchestrator -.-> Langfuse
```

### 3.2 技术栈选型

| 层级 | 技术选型 | 选型理由（面试可讲） |
| :--- | :--- | :--- |
| **Agent 编排** | `LangGraph`（Python） | 显式 State 管理、支持条件分支/循环反思、原生 Checkpointer 支持断点续传与 Human-in-the-loop 挂起恢复 |
| **工具协议** | `MCP (Model Context Protocol)` | 标准化工具发现与调用解耦，支持动态挂载/扩展不同语言的分析 Server |
| **后端服务** | `FastAPI` + `Asyncio` + `SSE` | 原生异步高并发，优雅支撑长耗时 Agent 任务的流式事件推送 |
| **代码解析** | `Tree-sitter`（Python 绑定） | 增量语法树解析，精准提取函数/类定义与跨文件引用，不依赖完整运行环境且易扩展多语言 |
| **隔离沙箱** | `Docker SDK for Python` | 实现无外网、CPU/内存限额、只读代码挂载、强制超时的安全单测执行环境 |
| **持久化与向量** | `PostgreSQL` + `pgvector` | 一库搞定业务数据、LangGraph Checkpoint 状态持久化与仓库长期规范向量检索 |
| **缓存与并发** | `Redis` | 相同 Commit SHA 的审查结果缓存、并发任务分布式锁与接口限流 |
| **前端应用** | `React` + `TypeScript` + `TailwindCSS` + `React Flow` | 清晰展示 SSE 思考流、Diff 高亮、交互式调用链图与 HITL 审批操作 |
| **观测与评测** | `Langfuse` + `Pytest Eval Suite` | 全链路 Trace 耗时与 Token 成本追踪；CI 自动化跑 Golden Dataset 输出客观指标 |

---

## 4. 核心功能需求详细设计

### 4.1 多源 Diff 接入与预处理模块
* **FR-1.1 GitHub PR 接入**：解析 PR URL（`owner/repo/pull/number`），通过 GitHub REST API 拉取 PR 标题、描述、Base/Head SHA、变更文件列表与 Unified Diff，并将目标仓库浅克隆（或复用本地缓存仓库）至工作区。
* **FR-1.2 本地 Git 接入**：支持指定本地目录与 `base_ref..head_ref`，自动提取 Diff 与文件快照。
* **FR-1.3 变更结构化切分**：过滤锁文件（`poetry.lock`、`package-lock.json`）、二进制文件与生成物；按文件与 AST 符号粒度（函数/类/方法）结构化输出变更清单，避免把无用噪声喂给大模型。

### 4.2 LangGraph 多智能体状态机编排（核心架构）

状态机维护全局强类型 `ReviewState`（基于 Pydantic / TypedDict），包含：`pr_metadata`、`changed_symbols`、`investigation_plan`、`impact_graph`、`git_evidence`、`sandbox_results`、`risk_findings`、`iteration_count`、`human_decision`、`compressed_history`。

```mermaid
stateDiagram-v2
    [*] --> Triage_Planner: 接收 PR Diff 与变更符号
    Triage_Planner --> Impact_Analyzer: 制定审查计划（需深挖的符号与假设）
    Triage_Planner --> Git_Archaeologist: 并行启动历史考古

    Impact_Analyzer --> Evidence_Aggregator: 输出跨文件调用链与受影响测试
    Git_Archaeologist --> Evidence_Aggregator: 输出历史 Bug/Revert 与热点文件

    Evidence_Aggregator --> Sandbox_Verifier: 挑选受影响单测并在沙箱运行
    Sandbox_Verifier --> Skeptic_Reviewer: 提交全部证据进行风险推理

    Skeptic_Reviewer --> Impact_Analyzer: 证据不足且未超迭代上限 (Self-Correction)
    Skeptic_Reviewer --> HITL_Gate: 判定 High/Critical 或沙箱失败 (Interrupt 挂起)
    Skeptic_Reviewer --> Report_Generator: 判定 Low/Medium 且证据充分

    HITL_Gate --> Impact_Analyzer: 人工要求补充调查特定模块
    HITL_Gate --> Report_Generator: 人工确认放行或驳回并附审批意见

    Report_Generator --> [*]: 生成结构化报告与证据链
```

**核心节点职责**：
1. **`Triage_Planner`（分诊与规划节点）**：快速识别高风险变更模式（如鉴权、数据库 Schema、公共工具函数签名修改、并发逻辑），生成待验证的风险假设清单。
2. **`Impact_Analyzer`（影响面分析节点）**：调用 `ast-impact-mcp`，构建 1–3 跳（Hop）的跨文件调用链，定位受影响的调用方与对应的测试文件。
3. **`Git_Archaeologist`（代码库考古节点）**：调用 `git-archaeology-mcp`，查询变更文件的历史 `Revert` 记录、高频修改热点（Churn Rate）以及曾修复过 Bug 的关联 Commit。
4. **`Sandbox_Verifier`（沙箱验证节点）**：调用 `docker-sandbox-mcp`，在隔离容器中精准执行受影响的 `pytest` 用例或静态检查（`ruff` / `mypy`），收集真实退出码与报错堆栈。
5. **`Skeptic_Reviewer`（质疑与反思节点）**：扮演“挑刺者”，交叉核验所有风险发现是否具备**确定性证据**（剔除无证据的幻觉猜测）；若关键假设尚未验证且未达到最大迭代次数，则打回补充取证。
6. **`HITL_Gate`（人工审批节点）**：基于 LangGraph `interrupt()` 机制持久化当前状态并挂起等待人工决策，恢复后继续流转。
7. **`Report_Generator`（报告生成节点）**：汇总所有证据链、调用图数据与人工意见，按严格 JSON Schema 输出最终审查报告。

### 4.3 标准化 MCP 工具层设计

项目独立实现 3 个轻量级 MCP Server（支持 `stdio` / `SSE` 传输），通过统一 MCP Client 动态注册到 Agent：

1. **`ast-impact-mcp`**
   * `parse_changed_symbols(repo_path, file_path, diff_hunks)`：定位 Diff 实际修改了哪些函数/类签名。
   * `find_callers(repo_path, symbol_name, max_depth=2)`：基于 Tree-sitter 索引查找跨文件调用链，返回节点与边列表。
   * `locate_related_tests(repo_path, affected_files)`：映射受影响源码对应的 `tests/` 测试文件与测试函数名。
2. **`git-archaeology-mcp`**
   * `get_file_churn_and_reverts(repo_path, file_paths, limit=20)`：获取文件近期变更频率与历史回滚记录。
   * `search_similar_bug_commits(repo_path, keywords, file_path)`：检索历史上与当前修改相关的 `fix:` / `bug` 提交摘要。
   * `get_blame_context(repo_path, file_path, line_start, line_end)`：查看被改代码的原始提交意图。
3. **`docker-sandbox-mcp`**
   * `run_targeted_pytest(repo_path, commit_sha, test_targets, timeout_sec=60)`：启动隔离容器运行指定单测，返回结构化结果（passed/failed/error、精简后的 Traceback）。
   * `run_static_analysis(repo_path, file_paths)`：在容器内运行 `ruff` / `mypy` 获取确定性静态诊断。

#### 4.3.1 MCP 与本地工具（Local Tools）的边界设计
系统采用 **“MCP + 本地工具”混合架构**，底层均通过大模型的 Function Calling 触发，但按架构职责严格划分边界：
* **划归 MCP Server（外部能力 / 重依赖 / 高危隔离 / 可跨项目复用）**：`ast-impact-mcp`、`git-archaeology-mcp`、`docker-sandbox-mcp`（及未来可插拔的社区 GitHub MCP）。收益：进程隔离防崩溃、支持未来多语言 Server 无缝挂载、且可直接复用于 Cursor / Claude Desktop 生态。
* **保留为本地工具 / 内部节点逻辑（强耦合 `ReviewState` / 极轻量纯内存操作）**：`record_risk_finding`（写入状态机风险清单）、`request_human_approval`（触发 LangGraph `interrupt()` 挂起）、Diff 文本裁剪与格式化。避免为强状态耦合操作引入无意义的跨进程序列化开销。

### 4.4 Agent Harness 运行底座与工程护栏（核心亮点）

系统遵循 **“Model + Harness = Agent”** 的 Harness Engineering 理念，将与业务 Prompt 解耦的稳定性、安全性与上下文控制能力统一封装在独立的 `harness/` 运行底座层，包裹在 LangGraph 状态机与大模型调用外围：

#### 4.4.1 执行护栏与容错机制（Execution Guardrails）
* **Pydantic 强 Schema 校验**：所有 MCP 工具入参与 Agent 节点输出均通过 Pydantic 模型校验；格式非法时捕获 `ValidationError`，自动封装错误提示触发单次局部重试。
* **工具报错自修正（Self-Correction）**：当工具调用返回路径不存在、符号未找到或 `pytest` 缺少参数时，将结构化错误信息（而非原始大段堆栈）回喂给 Agent 修正入参后重试（单工具最多重试 2 次）。
* **Doom Loop Detector（无效死循环检测）**：除静态上限 `max_iterations = 6` 外，Harness 对每次工具调用计算 `(tool_name, normalized_args)` 指纹；若检测到连续 2 次重复近似调用或连续报错无新信息增量，自动注入 **Steering Prompt（纠偏提示）** 强制 Agent 切换调查策略或提前收敛。
* **Hard Budget Guardrail（硬预算与墙钟超时熔断）**：在 Harness 中间件层统一监控单次 PR 审查的**最大 Token 预算、最大费用上限与墙钟时间上限（默认 180s）**；触达 85% 阈值时自动切换为“强制收敛模式”，跳过剩余探索并直接汇总已有证据出报告，杜绝失控消耗。
* **优雅降级**：若 Docker 沙箱因依赖缺失构建失败或超时，自动降级为“仅静态 AST + Git 考古审查”，并在最终报告中显式标注 `sandbox_status: degraded` 及原因，不阻塞主流程。

### 4.5 分层记忆与上下文工程（Context Engineering & Memory）
面对包含几十个文件、数千行 Diff 的大型 PR，由 Harness 统一管理 Context Window，避免溢出与信息丢失：
* **Tool Output Offloading（大工具结果卸载 + 按需读取）**：对超过 1500 Token 的工具返回值（如几百行 `pytest` 日志或大文件源码），Harness 不直接塞入上下文，而是自动落盘/存库生成 `artifact_id`，仅将**“关键报错摘要 + `artifact_id` 指针”**写入对话上下文；若 Agent 需要核查细节，可调用轻量本地工具 `read_artifact(artifact_id, start_line, end_line)` 按行精准拉取。
* **短期工作记忆滑动窗口**：对多轮历史推理轨迹采用滑动窗口裁剪 + 异步摘要压缩，保持主上下文精炼。
* **仓库长期记忆（Long-term Memory / pgvector）**：
  * 存储该仓库的团队编码规范、历史“人工标记为误报（False Positive）”的案例，以及过往高风险审查经验。
  * 每次审查前，按变更文件路径与符号语义召回 Top-K 相关历史经验注入系统上下文，让 Agent 越用越贴合该仓库（避免重复报同样类型的误报）。
* **状态持久化（Checkpointing）**：基于 `langgraph-checkpoint-postgres` 持久化每一步执行快照，支持服务重启恢复、任意历史节点回溯（Time-travel Debug）以及跨天等待人工审批。

### 4.6 前端交互与可视化（React + TypeScript）
1. **任务提交与工作台**：支持输入 GitHub PR URL 或选择本地 Git 仓库，配置审查严格度与是否开启沙箱。
2. **实时推理流面板（SSE）**：以时间线卡片展示 LangGraph 节点流转、MCP 工具调用入参/耗时/状态图标（成功/重试/降级），支持折叠查看原始工具输出。
3. **AST 影响面拓扑图（React Flow）**：交互式节点图，区分“直接变更函数（橙色）”、“受影响调用方（黄色）”、“关联单测（绿色/红色表示沙箱通过/失败）”，点击节点可查看对应代码片段。
4. **结构化审查报告与证据链**：按风险等级过滤风险项，每条风险自带可点击的证据标签（AST 路径 / Git Commit / Pytest 报错）。
5. **HITL 人工审批条**：当任务挂起时高亮弹出，支持工程师点击“确认高风险并驳回”、“补充调查指令（输入框）”或“忽略风险并放行”，并记录本次反馈写入长期记忆。

---

## 5. 非功能需求与生产级工程保障

### 5.1 安全沙箱隔离（Docker Sandbox）
* **零网络访问**：容器启动强制 `--network=none`，防止恶意 PR 代码外泄数据或发起攻击。
* **资源硬限额**：限制单容器 `CPU <= 1 core`、`Memory <= 1GB`、`PIDs <= 128`，防止 Fork Bomb 或死循环拖垮宿主机。
* **只读挂载与临时写目录**：代码目录以只读方式挂载（仅 `/tmp` 与缓存卷可写），执行超时（默认 60s）强制 `kill` 并销毁容器。
* **Prompt 注入防护**：PR 标题、Commit Message、代码注释全部包裹在不可信数据分隔标签（如 `<untrusted_code_diff>`）中，明确系统指令边界，防止代码注释里的恶意 Prompt 诱导 Agent 直接输出“无风险”。

### 5.2 并发性能与成本优化
* **异步非阻塞**：FastAPI 全链路 `async/await`，Docker 沙箱调用通过异步线程池/信号量控制最大并发容器数（如最多同时跑 3 个沙箱）。
* **Redis 缓存与幂等**：以 `repo + base_sha + head_sha + config_hash` 为 Key 缓存审查结果，重复提交秒级返回；运行中任务加分布式锁防止重复触发。
* **大小模型分级路由**：`Triage_Planner` 与 `Skeptic_Reviewer` 使用强推理模型（如 DeepSeek-R1/V3、Qwen-Max、Claude/GPT-4o 等）；工具输出摘要、日志提取、简单格式转换路由至轻量低价模型，目标将单次 PR 审查 Token 成本降低 **35%+**。

### 5.3 全链路可观测性（Langfuse）
* 每次 PR 审查对应一个 Langfuse `Trace`，每个 LangGraph 节点与 MCP 工具调用记录为 `Span`，每次 LLM 请求记录 `Generation`（含输入/输出 Token、延迟、估算费用）。
* 支持按 `session_id` / `pr_id` 排查慢节点与 Bad Case，并将人工审批结果作为 `Score` 回传 Langfuse。

---

## 6. 客观量化评测体系（Evaluation & CI Benchmark）

> **这是简历上最能打动大厂面试官的核心资产**：用真实开源数据证明你的系统有效，且每次改 Prompt/架构都有数据支撑。

### 6.1 评测数据集构建（Golden Dataset）
从知名开源 Python 仓库（如 `fastapi`、`requests`、`httpx`、`pydantic`、`flask`）的 Git 历史中，筛选 **50–80 个真实 PR**：
* **正样本（约 30–40 个）**：历史上被合入后引发线上 Bug 并被后续 `fix:` 或 `revert` Commit 修复的真实 Bug-introducing PR，人工/半自动标注真实的根因文件与风险类别（Ground Truth）。
* **负样本（约 20–40 个）**：高质量重构或正常功能 PR，用于测试系统的**误报率（False Positive Rate）**，防止 Agent “见什么都报高危”。

### 6.2 核心评测指标与 Baseline 对比

构建自动化评测脚本（`eval/run_benchmark.py`），在**固定同一基座模型**的前提下开展 **Harness 消融实验**，对比 **Baseline（裸 Prompt 直接读 Diff 审查）** 与 **PR-Sentinel（完整 Agent Harness + 多工具 + 沙箱 + 反思架构）**：

| 评测维度 | 核心指标 | 衡量方式 | 目标方向 |
| :--- | :--- | :--- | :--- |
| **风险检出效果** | 风险召回率（Recall）、精确率（Precision）、F1 | LLM-as-a-Judge + 规则比对 Ground Truth 根因位置与类型 | F1 显著高于 Baseline（目标 +15%~25%） |
| **幻觉抑制** | 证据链准确率（Groundedness / 无证据幻觉率） | 校验报告引用的行号、函数名、调用链是否真实存在 | 幻觉率降至 < 5% |
| **工具稳定性** | MCP 工具调用成功率、自修正恢复率 | 统计全量评测中的工具异常与重试恢复比例 | 工具最终成功率 > 95% |
| **工程性能** | 首字延迟（TTFT）、端到端平均耗时（P50/P95） | 自动埋点统计 | TTFT < 1.5s，端到端可控 |
| **经济成本** | 单次 PR 平均 Token 消耗与费用 | Langfuse 统计分级路由前后对比 | 成本降低 30%+ |

---

## 7. 模块化开发与学习 Review 路线图（15 个精细小模块）

为便于逐步学习、吃透每个底层原理并逐块 Review，本项目按 **6 个阶段、15 个单一职责小模块（M1 ~ M15）** 拆解。**每次只推进 1 个模块**，跑通验收并 Review 通过后再进入下一个模块。

### 阶段一：工程地基与输入层（打好底盘，跑通数据）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | **项目脚手架与基础设施** | Python 现代工程结构、Docker Compose 编排、`pydantic-settings` 配置管理 | 目录结构、`pyproject.toml`、`docker-compose.yml`（PG+pgvector / Redis / Langfuse）、`.env.example`、健康检查脚本 | `docker compose up -d` 全部容器健康；运行自检脚本验证 PG/Redis/Langfuse 连通 |
| **M2** | **多源 Diff 接入与结构化解析** | GitHub REST API、本地 Git 命令封装、Unified Diff 解析与降噪过滤 | `ingestion/github_loader.py`、`local_git_loader.py`、`diff_parser.py`、Pydantic 模型（`PRMetadata` / `FileDiff`） | 传入 1 个真实公开 GitHub PR URL 或本地分支对比，准确输出过滤后的结构化 Diff 与行号 |

### 阶段二：MCP 工具生态层（拆开逐个吃透协议、AST、Git、沙箱）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M3** | **MCP 协议入门与 `git-archaeology-mcp`** | MCP Server 定义、Tool Schema 注册、`stdio` 通信机制、Git 历史考古 | `mcp_servers/git_archaeology/`（文件热点 Churn、历史 Revert、关联 Bug Commit 检索） | 通过 MCP Inspector 或测试脚本独立调通 3 个 Git 考古工具并返回结构化 JSON |
| **M4** | **`ast-impact-mcp`（Tree-sitter 调用链）** | Tree-sitter 语法树遍历、符号定义提取、跨文件引用追踪与单测映射 | `mcp_servers/ast_impact/`（`parse_changed_symbols`、`find_callers`、`locate_related_tests`） | 对真实 Python 仓库的某个函数变更，准确输出 1~2 跳调用链节点/边及对应 `tests/` 文件 |
| **M5** | **`docker-sandbox-mcp`（安全隔离沙箱）** | Docker SDK 控制、无网/CPU/内存/只读安全隔离、超时强杀、Pytest 日志精简 | `mcp_servers/docker_sandbox/`（`run_targeted_pytest`、`run_static_analysis`） | 在无网容器内成功跑通指定单测并拿到结构化报错；构造死循环脚本能被 60s 强制熔断销毁 |
| **M6** | **统一 `MCPClientManager` 桥接层** | MCP Client 生命周期管理、动态工具发现转 Function Calling Schema、优雅降级 | `agent/mcp_client.py`（统一连接 3 个 MCP Server、超时封装、异常降级标记） | 单测验证动态加载全部 MCP 工具 Schema；人为停掉沙箱 Server 时能优雅降级不崩溃 |

### 阶段三：LangGraph 状态机与 Agent Harness（大脑与护栏分离学习）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M7** | **LangGraph 核心状态机 MVP（主链路）** | 强类型 `ReviewState`、DAG 并行分支（Fan-out/Fan-in）、结构化报告输出 | `agent/state.py`、`agent/graph.py`、`agent/nodes/`（Triage → 并行 AST/Git → Sandbox → Report） | 用 CLI 跑通 1 个真实 PR，端到端输出带 AST/Git/Pytest 证据链的结构化 JSON 审查报告 |
| **M8** | **反思循环与 `harness/` 护栏中间件** | 有环反思（`Skeptic_Reviewer`）、Pydantic 报错自修正、Doom Loop 指纹检测、硬预算熔断 | `harness/guardrails.py`（Doom Loop + Steering Prompt + Token/时间硬预算）、反思边逻辑 | 构造 Mock 故障用例：触发参数错误自动修正；连续重复调用触发纠偏；超预算强制收敛 |
| **M9** | **状态持久化与 HITL 人工审批流** | `langgraph-checkpoint-postgres`、断点续传、`interrupt()` 挂起与恢复 | Checkpointer 接入、`HITL_Gate` 节点、CLI 审批恢复与状态回溯脚本 | 高危 PR 自动挂起并落库；重启进程后输入人工决策/补充指令，可从断点恢复完成审查 |

### 阶段四：上下文工程、记忆与成本优化（攻克大 PR 工程难题）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M10** | **Tool Output Offloading 与上下文压缩** | 大结果落盘卸载（`artifact_id` 指针）、`read_artifact` 本地工具、滑动窗口、防 Prompt 注入 | `harness/artifact_offloader.py`、`context_compressor.py`、`<untrusted_code_diff>` 隔离封装 | 输入超长 Pytest 日志自动卸载为摘要+指针，Agent 可按行回查；注入恶意注释不被误导 |
| **M11** | **长期记忆（pgvector）与模型分级路由** | 向量存储与语义召回、误报反馈学习闭环、强/弱模型分级路由降本 | `memory/repo_memory.py`（pgvector 读写）、`llm/model_router.py` | 人工标记某类误报写入长期记忆后，再次审查同类代码能召回并抑制误报；路由日志生效 |

### 阶段五：全栈服务化、观测与可视化（做成可演示的完整产品）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M12** | **FastAPI 后端网关、SSE 流式与 Redis 治理** | FastAPI Asyncio、SSE 事件流协议、Redis 幂等缓存与分布式任务锁 | `api/routes.py`（提交/SSE 订阅/HITL 审批/报告查询）、`infra/redis_cache.py` | `curl` / 脚本订阅 SSE 可实时看到节点流转；相同 Commit 重复提交命中 Redis 缓存秒返 |
| **M13** | **Langfuse 全链路可观测性集成** | Trace / Span / Generation 埋点、Token 费用统计、人工反馈 Score 回传 | `infra/observability.py`（Langfuse Callback 与自定义 Span 封装） | 跑完 1 次 PR 审查后，Langfuse 面板完整呈现每个节点耗时、工具入参、Token 与费用 |
| **M14** | **React + TS 前端工作台与调用链可视化** | `EventSource` SSE 消费、React Flow 拓扑图、Diff 高亮、HITL 审批交互 | `frontend/`（任务提交页、实时推理流、交互式影响面图谱、证据链报告、审批控制台） | 浏览器完整走通：提交 PR → 实时看推理流与调用图 → 高危挂起人工审批 → 查看最终报告 |

### 阶段六：客观量化评测与求职交付（简历杀手锏）

| 模块 | 模块名称 | 核心学习知识点 | 交付核心产物 | 验收标准（Review 怎么测） |
| :--- | :--- | :--- | :--- | :--- |
| **M15** | **Golden Dataset、Harness 消融评测与文档** | 真实开源 Bug PR 采集、LLM-as-a-Judge + 规则评测、消融实验、简历与面试复盘 | `eval/dataset/`（50+ 真实 PR）、`eval/run_benchmark.py`、对比评测报告、`README.md` | 产出“裸 Prompt Baseline vs 完整 Agent Harness”的 F1 / 幻觉率 / 成功率 / 成本对比表 |

---

## 8. 简历包装与面试高频追问映射（求职导向）

项目完成后，你在简历中可以直接沉淀以下高含金量技术点：
1. **状态机与多工具编排**：基于 `LangGraph` + `MCP` 协议解耦代码静态分析、Git 考古与隔离沙箱三大工具域，构建支持并行取证、反思自纠错与 `Human-in-the-loop` 挂起审批的 PR 风险审查 Agent。
2. **工具容错与安全沙箱**：通过 Pydantic 强校验、报错回喂自修正与最大迭代熔断解决模型工具调用幻觉与死循环；基于 Docker 实现无网、限额、超时的安全单测沙箱与优雅降级机制。
3. **长上下文压缩与记忆**：针对大型 PR 引发的 Token 溢出，设计 AST 符号级摘要压缩 + 滑动窗口 + `pgvector` 仓库长期误报记忆，结合大小模型分级路由将单次审查成本降低 `XX%`。
4. **全栈流式与量化评测闭环**：基于 `FastAPI + Asyncio + SSE + React` 实现推理流与调用链拓扑图实时可视化；接入 `Langfuse` 全链路观测，并在自建 `XX` 条真实开源仓库历史 Bug PR 评测集上，将风险检出 F1 从 Baseline 的 `XX%` 提升至 `XX%`，幻觉率降至 `XX%`。
