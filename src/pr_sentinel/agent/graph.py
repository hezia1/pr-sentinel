"""LangGraph multi-agent state machine (M7 parallel + M8 reflection + M9 Postgres/HITL)."""

from __future__ import annotations

import asyncio
import inspect
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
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
    NodeExecutionEvent,
    ReviewReport,
    ReviewRunResult,
    ReviewState,
)
from pr_sentinel.harness.guardrails import AgentHarness, BudgetConfig
from pr_sentinel.infra.observability import ReviewTracer
from pr_sentinel.ingestion.models import PRDiffBundle
from pr_sentinel.llm.client import LLMClient, OpenAICompatibleLLMClient
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import RepoMemoryStore

GraphEventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class _TimedNode:
    """Callable wrapper stamping real wall-clock `started_at`/`ended_at` onto node traces."""

    def __init__(self, node_fn: Callable[[ReviewState], Awaitable[dict[str, Any]]]) -> None:
        self._node_fn = node_fn

    async def __call__(self, state: ReviewState) -> dict[str, Any]:
        started_at = datetime.now(tz=UTC).isoformat()
        result = await self._node_fn(state)
        ended_at = datetime.now(tz=UTC).isoformat()
        trace_items = result.get("execution_trace")
        if isinstance(trace_items, list):
            stamped: list[Any] = []
            for item in trace_items:
                if isinstance(item, NodeExecutionEvent):
                    stamped.append(
                        item.model_copy(
                            update={
                                "started_at": item.started_at or started_at,
                                "ended_at": item.ended_at or ended_at,
                            }
                        )
                    )
                else:
                    stamped.append(item)
            result = {**result, "execution_trace": stamped}
        return result


def _with_node_timestamps(
    node_fn: Callable[[ReviewState], Awaitable[dict[str, Any]]],
) -> _TimedNode:
    return _TimedNode(node_fn)


def build_review_graph(
    *,
    mcp_manager: MCPClientManager,
    llm: LLMClient | None = None,
    model_router: ModelRouter | None = None,
    memory_store: RepoMemoryStore | None = None,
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

    triage_llm: LLMClient | None = (
        model_router.for_task("triage_planning", node_name="triage_planner")
        if model_router is not None
        else llm
    )
    impact_llm: LLMClient | None = (
        model_router.for_task("impact_reasoning", node_name="impact_analyzer")
        if model_router is not None
        else llm
    )
    skeptic_llm: LLMClient | None = (
        model_router.for_task("skeptic_review", node_name="skeptic_reviewer")
        if model_router is not None
        else llm
    )
    report_llm: LLMClient | None = (
        model_router.for_task("report_synthesis", node_name="report_generator")
        if model_router is not None
        else llm
    )

    builder.add_node(
        "triage_planner",
        _with_node_timestamps(
            partial(
                triage_planner_node,
                llm=triage_llm,
                harness=active_harness,
                memory_store=memory_store,
            )
        ),
    )
    builder.add_node(
        "impact_analyzer",
        _with_node_timestamps(
            partial(
                impact_analyzer_node,
                mcp_manager=mcp_manager,
                llm=impact_llm,
                harness=active_harness,
            )
        ),
    )
    builder.add_node(
        "git_archaeologist",
        _with_node_timestamps(
            partial(git_archaeologist_node, mcp_manager=mcp_manager)
        ),
    )
    builder.add_node("evidence_aggregator", _with_node_timestamps(evidence_aggregator_node))
    builder.add_node(
        "sandbox_verifier",
        _with_node_timestamps(
            partial(sandbox_verifier_node, mcp_manager=mcp_manager)
        ),
    )
    builder.add_node(
        "skeptic_reviewer",
        _with_node_timestamps(
            partial(skeptic_reviewer_node, llm=skeptic_llm, harness=active_harness)
        ),
    )
    builder.add_node(
        "hitl_gate",
        _with_node_timestamps(partial(hitl_gate_node, memory_store=memory_store)),
    )
    builder.add_node(
        "report_generator",
        _with_node_timestamps(
            partial(
                report_generator_node,
                llm=report_llm,
                harness=active_harness,
                model_router=model_router,
            )
        ),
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


def _summarize_node_update(node_name: str, update: dict[str, Any]) -> dict[str, Any]:
    """Build a compact JSON-serializable SSE event payload from a LangGraph node update."""
    trace_items = update.get("execution_trace") or []
    latest_trace: NodeExecutionEvent | None = None
    if isinstance(trace_items, list) and trace_items:
        last = trace_items[-1]
        if isinstance(last, NodeExecutionEvent):
            latest_trace = last

    guardrails = update.get("guardrail_events") or []
    tool_logs = update.get("tool_call_log") or []
    tool_call_details: list[dict[str, Any]] = []
    if isinstance(tool_logs, list):
        for item in tool_logs[:20]:
            if hasattr(item, "model_dump"):
                tool_call_details.append(item.model_dump())
            elif isinstance(item, dict):
                tool_call_details.append(item)

    payload: dict[str, Any] = {
        "node": node_name,
        "status": latest_trace.status if latest_trace is not None else "ok",
        "duration_ms": latest_trace.duration_ms if latest_trace is not None else 0.0,
        "summary": latest_trace.summary if latest_trace is not None else f"{node_name} completed.",
        "tool_calls": latest_trace.tool_calls if latest_trace is not None else [],
        "tool_calls_count": len(tool_logs) if isinstance(tool_logs, list) else 0,
        "tool_call_details": tool_call_details,
        "guardrail_events_count": len(guardrails) if isinstance(guardrails, list) else 0,
    }
    if "iteration_count" in update:
        payload["iteration_count"] = update["iteration_count"]
    if "impact_graph" in update and hasattr(update["impact_graph"], "model_dump"):
        graph_data = update["impact_graph"]
        nodes = list(getattr(graph_data, "nodes", []))
        edges = list(getattr(graph_data, "edges", []))
        payload["impact_nodes_count"] = len(nodes)
        payload["impact_edges_count"] = len(edges)
        payload["impact_graph"] = {
            "nodes": nodes[:120],
            "edges": edges[:200],
            "affected_files": list(getattr(graph_data, "affected_files", [])),
        }
    if "related_tests" in update and isinstance(update["related_tests"], dict):
        payload["related_tests"] = list(update["related_tests"].get("related_tests") or [])[:40]
    if "sandbox_results" in update and hasattr(update["sandbox_results"], "model_dump"):
        sb = update["sandbox_results"]
        payload["sandbox_status"] = getattr(sb, "sandbox_status", "skipped")
        payload["pytest_result"] = getattr(sb, "pytest_result", None)
    if "final_report" in update and isinstance(update["final_report"], ReviewReport):
        payload["overall_risk"] = update["final_report"].overall_risk
        payload["findings_count"] = len(update["final_report"].findings)
    return payload


async def _emit_graph_event(
    callback: GraphEventCallback | None,
    event_payload: dict[str, Any],
) -> None:
    if callback is None:
        return
    res = callback(event_payload)
    if inspect.isawaitable(res):
        await res


async def _run_compiled_graph(
    compiled: CompiledStateGraph[Any, Any, Any, Any],
    graph_input: Any,
    config: RunnableConfig,
    *,
    thread_id: str,
    on_event: GraphEventCallback | None = None,
    tracer: ReviewTracer | None = None,
) -> ReviewRunResult:
    """Execute a compiled LangGraph via `ainvoke` or live `astream` updates."""
    thread_cfg: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    if on_event is None:
        raw_output = await compiled.ainvoke(graph_input, config=config)
        checkpoint_id = await _latest_checkpoint_id(compiled, thread_cfg)
        result = _build_run_result(
            thread_id=thread_id,
            raw_output=raw_output,
            checkpoint_id=checkpoint_id,
        )
        if tracer is not None and isinstance(raw_output, dict):
            tracer.sync_graph_state_spans(
                execution_trace=list(raw_output.get("execution_trace") or []),
                tool_call_log=list(raw_output.get("tool_call_log") or []),
            )
        return result

    captured_interrupt: HITLInterruptPayload | None = None
    async for chunk in compiled.astream(graph_input, config=config, stream_mode="updates"):
        if not isinstance(chunk, dict):
            continue
        for node_name, update in chunk.items():
            if node_name == "__interrupt__":
                interrupt_payload = _extract_interrupt_payload({"__interrupt__": update})
                if interrupt_payload is not None:
                    captured_interrupt = interrupt_payload
                    await _emit_graph_event(
                        on_event,
                        {
                            "event": "hitl_required",
                            "node": "hitl_gate",
                            "data": interrupt_payload.model_dump(),
                        },
                    )
                continue
            if isinstance(update, dict):
                await _emit_graph_event(
                    on_event,
                    {
                        "event": "node_completed",
                        "node": str(node_name),
                        "data": _summarize_node_update(str(node_name), update),
                    },
                )

    latest_cid = await _latest_checkpoint_id(compiled, thread_cfg)
    snapshot = await compiled.aget_state(thread_cfg)
    values = snapshot.values if isinstance(snapshot.values, dict) else {}
    if tracer is not None:
        tracer.sync_graph_state_spans(
            execution_trace=list(values.get("execution_trace") or []),
            tool_call_log=list(values.get("tool_call_log") or []),
        )
    if captured_interrupt is not None:
        return ReviewRunResult(
            thread_id=thread_id,
            status="interrupted",
            interrupt_payload=captured_interrupt,
            checkpoint_id=latest_cid,
        )

    return _build_run_result(
        thread_id=thread_id,
        raw_output=values,
        checkpoint_id=latest_cid,
    )


async def start_pr_review(
    diff_bundle: PRDiffBundle,
    *,
    thread_id: str | None = None,
    repo_path: str | Path | None = None,
    mcp_manager: MCPClientManager | None = None,
    server_configs: list[MCPServerConfig] | None = None,
    llm: LLMClient | None = None,
    model_router: ModelRouter | None = None,
    memory_store: RepoMemoryStore | None = None,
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
    on_event: GraphEventCallback | None = None,
    tracer: ReviewTracer | None = None,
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
    active_router: ModelRouter | None = model_router if use_llm else None
    active_llm: LLMClient | None = None
    if use_llm and active_router is None:
        if llm is not None:
            active_llm = llm
        else:
            default_client = OpenAICompatibleLLMClient()
            if default_client.is_configured:
                active_router = ModelRouter(strong_client=default_client)
            else:
                active_llm = default_client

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

    if tracer is not None:
        tracer.start_trace(
            tags=[
                f"repo:{diff_bundle.metadata.repo_full_name}",
                f"sandbox:{'on' if enable_sandbox else 'off'}",
                f"hitl:{'on' if enable_hitl else 'off'}",
            ],
            metadata={
                "thread_id": active_thread_id,
                "repo_full_name": diff_bundle.metadata.repo_full_name,
                "base_ref": diff_bundle.metadata.base_ref,
                "head_ref": diff_bundle.metadata.head_ref,
                "base_sha": diff_bundle.metadata.base_sha,
                "head_sha": diff_bundle.metadata.head_sha,
            },
            input_data={
                "pr_title": diff_bundle.metadata.title,
                "files_count": len(diff_bundle.files),
                "python_files_count": len(diff_bundle.python_files),
            },
        )
        if active_router is not None:
            active_router.set_tracer(tracer)

    async def _execute(
        active_mcp: MCPClientManager,
        active_saver: BaseCheckpointSaver[Any],
    ) -> ReviewRunResult:
        compiled = build_review_graph(
            mcp_manager=active_mcp,
            llm=active_llm,
            model_router=active_router,
            memory_store=memory_store,
            harness=active_harness,
            checkpointer=active_saver,
        )
        result = await _run_compiled_graph(
            compiled,
            initial_state,
            config,
            thread_id=active_thread_id,
            on_event=on_event,
            tracer=tracer,
        )
        if tracer is not None:
            if result.report is not None:
                result.report.trace_id = tracer.trace_id
                result.report.trace_url = tracer.trace_url
                tracer.record_review_outcome(result.report)
            await asyncio.to_thread(tracer.flush)
        return result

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
    model_router: ModelRouter | None = None,
    memory_store: RepoMemoryStore | None = None,
    harness: AgentHarness | None = None,
    budget_config: BudgetConfig | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    checkpointer_backend: CheckpointerBackend = "postgres",
    postgres_dsn: str | None = None,
    use_llm: bool = True,
    on_event: GraphEventCallback | None = None,
    tracer: ReviewTracer | None = None,
) -> ReviewRunResult:
    """Resume a suspended HITL review thread from its persisted checkpoint."""
    active_router: ModelRouter | None = model_router if use_llm else None
    active_llm: LLMClient | None = None
    if use_llm and active_router is None:
        active_llm = llm if llm is not None else OpenAICompatibleLLMClient()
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
            model_router=active_router,
            memory_store=memory_store,
            harness=active_harness,
            checkpointer=active_saver,
        )
        snapshot = await compiled.aget_state(config)
        if not snapshot.values:
            raise ValueError(
                f"No persisted checkpoint found for thread_id='{thread_id}'."
            )
        if tracer is not None:
            if active_router is not None:
                active_router.set_tracer(tracer)
            tracer.record_human_feedback_score(decision)
        result = await _run_compiled_graph(
            compiled,
            Command(resume=decision.model_dump()),
            config,
            thread_id=thread_id,
            on_event=on_event,
            tracer=tracer,
        )
        if tracer is not None:
            if result.report is not None:
                result.report.trace_id = tracer.trace_id
                result.report.trace_url = tracer.trace_url
                tracer.record_review_outcome(result.report)
            await asyncio.to_thread(tracer.flush)
        return result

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
    model_router: ModelRouter | None = None,
    memory_store: RepoMemoryStore | None = None,
    harness: AgentHarness | None = None,
    budget_config: BudgetConfig | None = None,
    use_llm: bool = True,
    enable_sandbox: bool = True,
    sandbox_timeout_sec: int = 60,
    max_call_depth: int = 2,
    max_iterations: int | None = None,
    tracer: ReviewTracer | None = None,
) -> ReviewReport:
    """Execute a non-interactive end-to-end PR review (HITL disabled) and return `ReviewReport`."""
    result = await start_pr_review(
        diff_bundle,
        repo_path=repo_path,
        mcp_manager=mcp_manager,
        server_configs=server_configs,
        llm=llm,
        model_router=model_router,
        memory_store=memory_store,
        harness=harness,
        budget_config=budget_config,
        checkpointer_backend="memory",
        use_llm=use_llm,
        enable_sandbox=enable_sandbox,
        enable_hitl=False,
        sandbox_timeout_sec=sandbox_timeout_sec,
        max_call_depth=max_call_depth,
        max_iterations=max_iterations,
        tracer=tracer,
    )
    if result.report is None:
        raise RuntimeError("Non-interactive PR review did not return a ReviewReport.")
    return result.report
