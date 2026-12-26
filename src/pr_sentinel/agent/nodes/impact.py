"""Impact_Analyzer node: drives `ast-impact-mcp` to build symbol & cross-file call graph."""

from __future__ import annotations

import time
from typing import Any

from pr_sentinel.agent.mcp_client import MCPClientManager
from pr_sentinel.agent.nodes._helpers import invoke_mcp_tool
from pr_sentinel.agent.state import (
    GuardrailEvent,
    ImpactGraphData,
    NodeExecutionEvent,
    ReviewState,
    ToolCallAuditEntry,
)
from pr_sentinel.harness.guardrails import AgentHarness
from pr_sentinel.llm.client import LLMClient

MAX_AST_FILES = 12
MAX_CALLER_SYMBOLS = 10


async def impact_analyzer_node(
    state: ReviewState,
    *,
    mcp_manager: MCPClientManager,
    llm: LLMClient | None = None,
    harness: AgentHarness | None = None,
) -> dict[str, Any]:
    """Parallel branch 1 (and reflection target): extract symbols, trace callers, map tests."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    repo_path = state["repo_path"]
    max_depth = int(state.get("max_call_depth", 2))
    iteration = int(state.get("iteration_count", 1))
    reflection_targets = list(state.get("reflection_target_symbols") or [])
    reflection_instructions = str(state.get("reflection_instructions") or "")

    audit_log: list[ToolCallAuditEntry] = []
    guardrail_events: list[GuardrailEvent] = []
    called_names: list[str] = []
    degraded: list[str] = []
    errors: list[str] = []
    active_harness = harness or AgentHarness()

    ast_status = mcp_manager.server_statuses.get("ast-impact")
    if ast_status is None or ast_status.state != "connected":
        reason = ast_status.degraded_reason if ast_status else "ast-impact server unavailable"
        degraded.append("ast-impact")
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "changed_symbols": [],
            "impact_graph": ImpactGraphData(),
            "related_tests": {},
            "degraded_components": degraded,
            "execution_trace": [
                NodeExecutionEvent(
                    node="impact_analyzer",
                    status="degraded",
                    duration_ms=duration_ms,
                    summary=f"AST impact analysis degraded: {reason}",
                    tool_calls=[],
                )
            ],
            "tool_call_log": audit_log,
            "errors": errors,
        }

    # 1. Extract changed symbols (reuse cached symbols on reflection iterations if already parsed)
    prior_symbols = list(state.get("changed_symbols") or [])
    changed_symbols: list[dict[str, Any]] = list(prior_symbols) if iteration > 1 else []
    python_files = [
        f for f in bundle.python_files if f.status != "deleted"
    ][:MAX_AST_FILES]

    if not changed_symbols:
        for file_diff in python_files:
            ranges = file_diff.changed_new_line_ranges
            if not ranges:
                continue
            hunk_payload = [{"start_line": s, "end_line": e} for s, e in ranges[:20]]
            res = await invoke_mcp_tool(
                mcp_manager,
                node_name="impact_analyzer",
                tool_name="parse_changed_symbols",
                arguments={
                    "repo_path": repo_path,
                    "file_path": file_diff.path,
                    "diff_hunks": hunk_payload,
                },
                audit_log=audit_log,
                called_names=called_names,
            )
            if res.status == "ok" and isinstance(res.content, dict):
                for sym in res.content.get("changed_symbols", []):
                    if isinstance(sym, dict):
                        changed_symbols.append(sym)
            elif res.is_degraded:
                degraded.append("ast-impact")
                break
            elif res.error_message:
                errors.append(f"parse_changed_symbols({file_diff.path}): {res.error_message}")

    # 2. Trace 1..N hop cross-file callers (preserving prior graph on reflection iterations)
    prior_graph = state.get("impact_graph")
    merged_nodes: dict[str, dict[str, Any]] = {}
    merged_edges: dict[tuple[str, str, int], dict[str, Any]] = {}
    affected_files_set: set[str] = {f.path for f in python_files}
    truncated = False

    if prior_graph is not None and iteration > 1:
        for node in prior_graph.nodes:
            if isinstance(node, dict) and node.get("id"):
                merged_nodes[str(node["id"])] = node
        for edge in prior_graph.edges:
            if isinstance(edge, dict):
                ekey = (
                    str(edge.get("source", "")),
                    str(edge.get("target", "")),
                    int(edge.get("call_site_line", 0)),
                )
                merged_edges[ekey] = edge
        affected_files_set.update(prior_graph.affected_files)

    non_test_symbols = [
        sym for sym in changed_symbols if not sym.get("is_test", False)
    ][:MAX_CALLER_SYMBOLS]
    if reflection_targets and iteration > 1:
        targeted = [
            sym
            for sym in non_test_symbols
            if str(sym.get("name", "")) in reflection_targets
            or str(sym.get("qualified_name", "")) in reflection_targets
        ]
        symbols_to_trace = targeted or non_test_symbols
    else:
        symbols_to_trace = non_test_symbols

    if "ast-impact" not in degraded:
        for sym in symbols_to_trace:
            sym_query = str(sym.get("qualified_name") or sym.get("name") or "")
            sym_file = str(sym.get("file_path") or "")
            if not sym_query:
                continue
            res = await invoke_mcp_tool(
                mcp_manager,
                node_name="impact_analyzer",
                tool_name="find_callers",
                arguments={
                    "repo_path": repo_path,
                    "symbol_name": sym_query,
                    "max_depth": max_depth,
                    "file_path": sym_file or None,
                },
                audit_log=audit_log,
                called_names=called_names,
            )
            if res.status == "ok" and isinstance(res.content, dict):
                if res.content.get("truncated"):
                    truncated = True
                for node in res.content.get("nodes", []):
                    if isinstance(node, dict) and node.get("id"):
                        node_id = str(node["id"])
                        if node_id not in merged_nodes:
                            merged_nodes[node_id] = node
                        if node.get("role") == "caller" and isinstance(node.get("file_path"), str):
                            affected_files_set.add(node["file_path"])
                for edge in res.content.get("edges", []):
                    if isinstance(edge, dict):
                        key = (
                            str(edge.get("source", "")),
                            str(edge.get("target", "")),
                            int(edge.get("call_site_line", 0)),
                        )
                        merged_edges[key] = edge
            elif res.is_degraded:
                degraded.append("ast-impact")
                break
            elif res.error_message:
                errors.append(f"find_callers({sym_query}): {res.error_message}")

    # Optional harnessed LLM-guided follow-up loop scoped strictly to ast-impact tools
    if llm is not None and llm.is_configured and "ast-impact" not in degraded and non_test_symbols:
        plan = state.get("investigation_plan")
        plan_summary = plan.summary if plan else ""
        try:
            extra_results, loop_events = await active_harness.run_guarded_tool_loop(
                llm=llm,
                mcp_manager=mcp_manager,
                node_name="impact_analyzer",
                system_prompt=(
                    "You are the Impact_Analyzer specialist. You already have baseline AST "
                    "symbols and callers. Only call additional ast-impact tools if a deeper "
                    "caller trace is needed; otherwise reply 'done'."
                ),
                user_prompt=(
                    f"Repo: {repo_path}\nIteration: {iteration}\nPlan: {plan_summary}\n"
                    f"Reflection focus: {reflection_instructions or 'none'}\n"
                    f"Changed symbols: {[s.get('qualified_name') for s in non_test_symbols]}\n"
                    f"Current caller nodes: {len(merged_nodes)}"
                ),
                allowed_servers=["ast-impact"],
                audit_log=audit_log,
                called_names=called_names,
                max_rounds=3,
            )
            guardrail_events.extend(loop_events)
            for extra in extra_results:
                if extra.status == "ok" and isinstance(extra.content, dict):
                    for node in extra.content.get("nodes", []):
                        if isinstance(node, dict) and node.get("id"):
                            merged_nodes.setdefault(str(node["id"]), node)
                    for edge in extra.content.get("edges", []):
                        if isinstance(edge, dict):
                            key = (
                                str(edge.get("source", "")),
                                str(edge.get("target", "")),
                                int(edge.get("call_site_line", 0)),
                            )
                            merged_edges.setdefault(key, edge)
        except Exception as exc:
            errors.append(f"impact_analyzer LLM follow-up skipped: {exc}")

    # 3. Map affected files to related pytest targets
    related_tests: dict[str, Any] = {}
    affected_files_list = sorted(affected_files_set)
    if affected_files_list and "ast-impact" not in degraded:
        res = await invoke_mcp_tool(
            mcp_manager,
            node_name="impact_analyzer",
            tool_name="locate_related_tests",
            arguments={
                "repo_path": repo_path,
                "affected_files": affected_files_list,
                "changed_symbols": [str(s["name"]) for s in non_test_symbols if s.get("name")],
            },
            audit_log=audit_log,
            called_names=called_names,
        )
        if res.status == "ok" and isinstance(res.content, dict):
            related_tests = res.content
        elif res.is_degraded:
            degraded.append("ast-impact")
        elif res.error_message:
            errors.append(f"locate_related_tests: {res.error_message}")

    caller_nodes = [n for n in merged_nodes.values() if n.get("role") == "caller"]
    impact_graph = ImpactGraphData(
        nodes=list(merged_nodes.values()),
        edges=list(merged_edges.values()),
        affected_files=affected_files_list,
        caller_count=len(caller_nodes),
        truncated=truncated,
    )

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    pytest_count = len(related_tests.get("pytest_targets", []))
    event = NodeExecutionEvent(
        node="impact_analyzer",
        status="degraded" if degraded else "ok",
        duration_ms=duration_ms,
        summary=(
            f"Identified {len(changed_symbols)} changed symbol(s), "
            f"{len(caller_nodes)} upstream caller(s), {pytest_count} related pytest target(s)."
        ),
        tool_calls=called_names,
    )
    return {
        "changed_symbols": changed_symbols,
        "impact_graph": impact_graph,
        "related_tests": related_tests,
        "degraded_components": degraded,
        "guardrail_events": guardrail_events,
        "execution_trace": [event],
        "tool_call_log": audit_log,
        "errors": errors,
    }
