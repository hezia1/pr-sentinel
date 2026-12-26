"""Evidence_Aggregator node: Fan-in barrier combining AST impact and Git archaeology evidence."""

from __future__ import annotations

import time
from typing import Any

from pr_sentinel.agent.state import NodeExecutionEvent, ReviewState

MAX_SANDBOX_PYTEST_TARGETS = 20
MAX_SANDBOX_STATIC_FILES = 15


async def evidence_aggregator_node(state: ReviewState) -> dict[str, Any]:
    """Fan-in node merging parallel AST and Git evidence to select sandbox verification targets."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    related_tests = state.get("related_tests") or {}
    git_evidence = state.get("git_evidence")
    impact_graph = state.get("impact_graph")

    raw_pytest_targets = related_tests.get("pytest_targets", [])
    selected_pytest_targets: list[str] = [
        str(target) for target in raw_pytest_targets if isinstance(target, str)
    ][:MAX_SANDBOX_PYTEST_TARGETS]

    selected_static_files: list[str] = [
        f.path for f in bundle.python_files if f.status != "deleted"
    ][:MAX_SANDBOX_STATIC_FILES]

    caller_count = impact_graph.caller_count if impact_graph else 0
    high_risk_count = len(git_evidence.high_risk_files) if git_evidence else 0
    bug_commit_count = len(git_evidence.bug_commits) if git_evidence else 0

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    event = NodeExecutionEvent(
        node="evidence_aggregator",
        status="ok",
        duration_ms=duration_ms,
        summary=(
            f"Merged evidence ({caller_count} upstream caller(s), {high_risk_count} hotspot(s), "
            f"{bug_commit_count} historical bug commit(s)); selected "
            f"{len(selected_pytest_targets)} pytest target(s) and "
            f"{len(selected_static_files)} static analysis file(s)."
        ),
        tool_calls=[],
    )
    return {
        "selected_pytest_targets": selected_pytest_targets,
        "selected_static_files": selected_static_files,
        "execution_trace": [event],
    }
