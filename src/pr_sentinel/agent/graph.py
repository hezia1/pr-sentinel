"""LangGraph multi-agent state machine (M7 parallel + M8 reflection + M9 Postgres/HITL)."""

from __future__ import annotations

import uuid
from functools import partial
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from pr_sentinel.agent.checkpointer import (
    CheckpointerBackend,
    inspect_thread_history,
    open_checkpointer,
)
from pr_sentinel.agent.mcp_client import MCPClientManager, MCPServerConfig
from pr_sentinel.agent.nodes import (
    evidence_aggregator_node,
    git_archaeologist_node,
    hitl_gate_node,
    impact_analyzer_node,
    report_generator_node,
    route_after_hitl,
    route_after_skeptic,
    sandbox_verifier_node,
    skeptic_reviewer_node,
    triage_planner_node,
)
from pr_sentinel.agent.state import (
    CheckpointSnapshotSummary,
    HITLInterruptPayload,
    HumanDecision,
    ReviewReport,
    ReviewRunResult,
    ReviewState,
)
from pr_sentinel.harness.guardrails import AgentHarness, BudgetConfig
from pr_sentinel.ingestion.models import PRDiffBundle
from pr_sentinel.llm.client import LLMClient, OpenAICompatibleLLMClient


def build_review_graph(
    *,
    mcp_manager: MCPClientManager,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the LangGraph PR review cyclic state machine with optional HITL.

    Topology:
      START -> triage_planner
            -> [impact_analyzer || git_archaeologist]    (parallel fan-out)
            -> evidence_aggregator                       (fan-in barrier)
            -> sandbox_verifier
            -> skeptic_reviewer
                 ├─ (request_more_evidence & in budget)  -> impact_analyzer (reflection cycle)
                 ├─ (require_human_approval)             -> hitl_gate (interrupt() suspension)
                 │     ├─ (investigate_more)             -> impact_analyzer
                 │     └─ (approve / reject)             -> report_generator
                 └─ (proceed_to_report / force_converge) -> report_generator -> END
    """
    active_harness = harness or AgentHarness()
    builder: StateGraph[Any, Any, Any, Any] = StateGraph(ReviewState)

    builder.add_node(
        "triage_planner",
        partial(triage_planner_node, llm=llm, harness=active_harness),
    )
    builder.add_node(
        "impact_analyzer",
        partial(impact_analyzer_node, mcp_manager=mcp_manager, llm=llm, harness=active_harness),
    )
    builder.add_node(
        "git_archaeologist",
        partial(git_archaeologist_node, mcp_manager=mcp_manager),
    )
    builder.add_node("evidence_aggregator", evidence_aggregator_node)
    builder.add_node(
        "sandbox_verifier",
        partial(sandbox_verifier_node, mcp_manager=mcp_manager),
    )
    builder.add_node(
        "skeptic_reviewer",
        partial(skeptic_reviewer_node, llm=llm, harness=active_harness),
    )
    builder.add_node("hitl_gate", hitl_gate_node)
    builder.add_node(
        "report_generator",
        partial(report_generator_node, llm=llm, harness=active_harness),
    )

    # Fan-out from triage_planner to parallel AST + Git branches
    builder.add_edge(START, "triage_planner")
    builder.add_edge("triage_planner", "impact_analyzer")
    builder.add_edge("triage_planner", "git_archaeologist")

    # Fan-in synchronization at evidence_aggregator
    builder.add_edge("impact_analyzer", "evidence_aggregator")
    builder.add_edge("git_archaeologist", "evidence_aggregator")

    # Verification -> Skeptic cross-examination -> Reflection / HITL / Report
    builder.add_edge("evidence_aggregator", "sandbox_verifier")
    builder.add_edge("sandbox_verifier", "skeptic_reviewer")
    builder.add_conditional_edges(
        "skeptic_reviewer",
        route_after_skeptic,
        {
            "impact_analyzer": "impact_analyzer",
            "hitl_gate": "hitl_gate",
            "report_generator": "report_generator",
        },
    )
    builder.add_conditional_edges(
        "hitl_gate",
        route_after_hitl,
        {
            "impact_analyzer": "impact_analyzer",
            "report_generator": "report_generator",
        },
    )
    builder.add_edge("report_generator", END)

    return builder.compile(checkpointer=checkpointer)


def _extract_interrupt_payload(raw_state: dict[str, Any]) -> HITLInterruptPayload | None:
    interrupts = raw_state.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, HITLInterruptPayload):
        return value
    if isinstance(value, dict):
        return HITLInterruptPayload.model_validate(value)
    return None


async def _latest_checkpoint_id(
    compiled: CompiledStateGraph[Any, Any, Any, Any],
    config: RunnableConfig,
) -> str | None:
    try:
        snapshot = await compiled.aget_state(config)
        cfg = snapshot.config.get("configurable", {})
        cid = cfg.get("checkpoint_id")
        return str(cid) if cid else None
    except Exception:
        return None


def _build_run_result(
    *,
    thread_id: str,
    raw_output: dict[str, Any],
    checkpoint_id: str | None,
) -> ReviewRunResult:
    interrupt_payload = _extract_interrupt_payload(raw_output)
    if interrupt_payload is not None:
        return ReviewRunResult(
            thread_id=thread_id,
            status="interrupted",
            interrupt_payload=interrupt_payload,
            checkpoint_id=checkpoint_id,
        )

    report = raw_output.get("final_report")
    if not isinstance(report, ReviewReport):
        raise RuntimeError("LangGraph pipeline finished without producing a valid ReviewReport.")
    return ReviewRunResult(
        thread_id=thread_id,
        status="completed",
        report=report,
        checkpoint_id=checkpoint_id,
    )


async def start_pr_review(
    diff_bundle: PRDiffBundle,
    *,
    thread_id: str | None = None,
    repo_path: str | Path | None = None,
    mcp_manager: MCPClientManager | None = None,
    server_configs: list[MCPServerConfig] | None = None,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
    budget_config: BudgetConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    checkpointer_backend: CheckpointerBackend = "postgres",
    postgres_dsn: str | None = None,
    use_llm: bool = True,
    enable_sandbox: bool = True,
    enable_hitl: bool = True,
    sandbox_timeout_sec: int = 60,
    max_call_depth: int = 2,
    max_iterations: int | None = None,
) -> ReviewRunResult:
    """Start a persisted LangGraph review that pauses at `HITL_Gate` on High/Critical risk."""
    resolved_repo = (
        Path(repo_path).expanduser().resolve()
        if repo_path is not None
        else (
            diff_bundle.metadata.repo_local_path.expanduser().resolve()
            if diff_bundle.metadata.repo_local_path is not None
            else None
        )
    )
    if resolved_repo is None:
        raise ValueError(
            "A local repository checkout path is required to run AST, Git, and Sandbox tools. "
            "Pass `repo_path` or load a GitHub PR with `checkout_repo=True`."
        )

    active_thread_id = thread_id or f"review-{uuid.uuid4().hex[:12]}"
    active_llm: LLMClient | None = (
        (llm if llm is not None else OpenAICompatibleLLMClient()) if use_llm else None
    )

    if harness is not None:
        active_harness = harness
    else:
        cfg = budget_config or BudgetConfig.from_settings()
        if max_iterations is not None:
            cfg = cfg.model_copy(update={"max_iterations": max_iterations})
        active_harness = AgentHarness(budget_config=cfg)

    effective_max_iterations = (
        max_iterations
        if max_iterations is not None
        else active_harness.budget.config.max_iterations
    )

    initial_state: ReviewState = {
        "thread_id": active_thread_id,
        "diff_bundle": diff_bundle,
        "repo_path": str(resolved_repo),
        "enable_sandbox": enable_sandbox,
        "enable_hitl": enable_hitl,
        "sandbox_timeout_sec": sandbox_timeout_sec,
        "max_call_depth": max_call_depth,
        "max_iterations": effective_max_iterations,
        "iteration_count": 1,
        "reflection_instructions": "",
        "reflection_target_symbols": [],
        "force_converged": False,
        "hitl_reason": "",
        "human_decision": None,
        "human_decision_history": [],
        "execution_trace": [],
        "tool_call_log": [],
        "guardrail_events": [],
        "degraded_components": [],
        "errors": [],
    }
    config: RunnableConfig = {"configurable": {"thread_id": active_thread_id}}

    async def _execute(
        active_mcp: MCPClientManager,
        active_saver: BaseCheckpointSaver[Any],
    ) -> ReviewRunResult:
        compiled = build_review_graph(
            mcp_manager=active_mcp,
            llm=active_llm,
            harness=active_harness,
            checkpointer=active_saver,
        )
        raw_output = await compiled.ainvoke(initial_state, config=config)
        checkpoint_id = await _latest_checkpoint_id(compiled, config)
        return _build_run_result(
            thread_id=active_thread_id,
            raw_output=raw_output,
            checkpoint_id=checkpoint_id,
        )

    if checkpointer is not None:
        if mcp_manager is not None:
            return await _execute(mcp_manager, checkpointer)
        async with MCPClientManager(server_configs) as managed_mcp:
            return await _execute(managed_mcp, checkpointer)

    async with open_checkpointer(checkpointer_backend, postgres_dsn=postgres_dsn) as saver:
        if mcp_manager is not None:
            return await _execute(mcp_manager, saver)
        async with MCPClientManager(server_configs) as managed_mcp:
            return await _execute(managed_mcp, saver)


async def resume_pr_review(
    thread_id: str,
    decision: HumanDecision,
    *,
    checkpoint_id: str | None = None,
    mcp_manager: MCPClientManager | None = None,
    server_configs: list[MCPServerConfig] | None = None,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
    budget_config: BudgetConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    checkpointer_backend: CheckpointerBackend = "postgres",
    postgres_dsn: str | None = None,
    use_llm: bool = True,
) -> ReviewRunResult:
    """Resume a suspended HITL review thread from its persisted checkpoint."""
    active_llm: LLMClient | None = (
        (llm if llm is not None else OpenAICompatibleLLMClient()) if use_llm else None
    )
    active_harness = harness or AgentHarness(
        budget_config=budget_config or BudgetConfig.from_settings()
    )

    configurable: dict[str, Any] = {"thread_id": thread_id}
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    config: RunnableConfig = {"configurable": configurable}

    async def _execute(
        active_mcp: MCPClientManager,
        active_saver: BaseCheckpointSaver[Any],
    ) -> ReviewRunResult:
        compiled = build_review_graph(
            mcp_manager=active_mcp,
            llm=active_llm,
            harness=active_harness,
            checkpointer=active_saver,
        )
        snapshot = await compiled.aget_state(config)
        if not snapshot.values:
            raise ValueError(
                f"No persisted checkpoint found for thread_id='{thread_id}'."
            )
        raw_output = await compiled.ainvoke(
            Command(resume=decision.model_dump()),
            config=config,
        )
        latest_cid = await _latest_checkpoint_id(
            compiled,
            {"configurable": {"thread_id": thread_id}},
        )
        return _build_run_result(
            thread_id=thread_id,
            raw_output=raw_output,
            checkpoint_id=latest_cid,
        )

    if checkpointer is not None:
        if mcp_manager is not None:
            return await _execute(mcp_manager, checkpointer)
        async with MCPClientManager(server_configs) as managed_mcp:
            return await _execute(managed_mcp, checkpointer)

    async with open_checkpointer(checkpointer_backend, postgres_dsn=postgres_dsn) as saver:
        if mcp_manager is not None:
            return await _execute(mcp_manager, saver)
        async with MCPClientManager(server_configs) as managed_mcp:
            return await _execute(managed_mcp, saver)


async def get_review_history(
    thread_id: str,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    checkpointer_backend: CheckpointerBackend = "postgres",
    postgres_dsn: str | None = None,
    limit: int = 20,
) -> list[CheckpointSnapshotSummary]:
    """Inspect persisted LangGraph checkpoint snapshots for a thread (Time-Travel view)."""
    # Reading history does not invoke any MCP tools; compile graph with an unstarted manager.
    dummy_mcp = MCPClientManager([])
    if checkpointer is not None:
        compiled = build_review_graph(mcp_manager=dummy_mcp, checkpointer=checkpointer)
        return await inspect_thread_history(compiled, thread_id, limit=limit)

    async with open_checkpointer(checkpointer_backend, postgres_dsn=postgres_dsn) as saver:
        compiled = build_review_graph(mcp_manager=dummy_mcp, checkpointer=saver)
        return await inspect_thread_history(compiled, thread_id, limit=limit)


async def run_pr_review(
    diff_bundle: PRDiffBundle,
    *,
    repo_path: str | Path | None = None,
    mcp_manager: MCPClientManager | None = None,
    server_configs: list[MCPServerConfig] | None = None,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
    budget_config: BudgetConfig | None = None,
    use_llm: bool = True,
    enable_sandbox: bool = True,
    sandbox_timeout_sec: int = 60,
    max_call_depth: int = 2,
    max_iterations: int | None = None,
) -> ReviewReport:
    """Execute a non-interactive end-to-end PR review (HITL disabled) and return `ReviewReport`."""
    result = await start_pr_review(
        diff_bundle,
        repo_path=repo_path,
        mcp_manager=mcp_manager,
        server_configs=server_configs,
        llm=llm,
        harness=harness,
        budget_config=budget_config,
        checkpointer_backend="memory",
        use_llm=use_llm,
        enable_sandbox=enable_sandbox,
        enable_hitl=False,
        sandbox_timeout_sec=sandbox_timeout_sec,
        max_call_depth=max_call_depth,
        max_iterations=max_iterations,
    )
    if result.report is None:
        raise RuntimeError("Non-interactive PR review did not return a ReviewReport.")
    return result.report
