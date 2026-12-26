"""LangGraph multi-agent state machine (M7 parallel fan-out/fan-in + M8 cyclic reflection)."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from pr_sentinel.agent.mcp_client import MCPClientManager, MCPServerConfig
from pr_sentinel.agent.nodes import (
    evidence_aggregator_node,
    git_archaeologist_node,
    impact_analyzer_node,
    report_generator_node,
    route_after_skeptic,
    sandbox_verifier_node,
    skeptic_reviewer_node,
    triage_planner_node,
)
from pr_sentinel.agent.state import ReviewReport, ReviewState
from pr_sentinel.harness.guardrails import AgentHarness, BudgetConfig
from pr_sentinel.ingestion.models import PRDiffBundle
from pr_sentinel.llm.client import LLMClient, OpenAICompatibleLLMClient


def build_review_graph(
    *,
    mcp_manager: MCPClientManager,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile the LangGraph PR review cyclic state machine.

    Topology:
      START -> triage_planner
            -> [impact_analyzer || git_archaeologist]   (parallel fan-out)
            -> evidence_aggregator                      (fan-in barrier)
            -> sandbox_verifier
            -> skeptic_reviewer
                 ├─ (request_more_evidence & in budget) -> impact_analyzer (reflection cycle)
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

    # Verification -> Skeptic cross-examination -> Conditional reflection cycle or report
    builder.add_edge("evidence_aggregator", "sandbox_verifier")
    builder.add_edge("sandbox_verifier", "skeptic_reviewer")
    builder.add_conditional_edges(
        "skeptic_reviewer",
        route_after_skeptic,
        {
            "impact_analyzer": "impact_analyzer",
            "report_generator": "report_generator",
        },
    )
    builder.add_edge("report_generator", END)

    return builder.compile()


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
    """Execute the LangGraph cyclic review pipeline end-to-end and return a `ReviewReport`."""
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

    active_llm: LLMClient | None = None
    if use_llm:
        active_llm = llm if llm is not None else OpenAICompatibleLLMClient()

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
        "diff_bundle": diff_bundle,
        "repo_path": str(resolved_repo),
        "enable_sandbox": enable_sandbox,
        "sandbox_timeout_sec": sandbox_timeout_sec,
        "max_call_depth": max_call_depth,
        "max_iterations": effective_max_iterations,
        "iteration_count": 1,
        "reflection_instructions": "",
        "reflection_target_symbols": [],
        "force_converged": False,
        "execution_trace": [],
        "tool_call_log": [],
        "guardrail_events": [],
        "degraded_components": [],
        "errors": [],
    }

    if mcp_manager is not None:
        compiled = build_review_graph(
            mcp_manager=mcp_manager,
            llm=active_llm,
            harness=active_harness,
        )
        final_state = await compiled.ainvoke(initial_state)
    else:
        async with MCPClientManager(server_configs) as managed_mcp:
            compiled = build_review_graph(
                mcp_manager=managed_mcp,
                llm=active_llm,
                harness=active_harness,
            )
            final_state = await compiled.ainvoke(initial_state)

    report = final_state.get("final_report")
    if not isinstance(report, ReviewReport):
        raise RuntimeError("LangGraph pipeline finished without producing a valid ReviewReport.")
    return report
