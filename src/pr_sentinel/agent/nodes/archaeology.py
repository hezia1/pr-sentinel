"""Git_Archaeologist node: drives `git-archaeology-mcp` for churn, reverts, bugs, and blame."""

from __future__ import annotations

import time
from typing import Any

from pr_sentinel.agent.mcp_client import MCPClientManager
from pr_sentinel.agent.nodes._helpers import invoke_mcp_tool
from pr_sentinel.agent.state import (
    GitEvidenceBundle,
    NodeExecutionEvent,
    ReviewState,
    ToolCallAuditEntry,
)

MAX_CHURN_FILES = 15
MAX_BLAME_FILES = 5


async def git_archaeologist_node(
    state: ReviewState,
    *,
    mcp_manager: MCPClientManager,
) -> dict[str, Any]:
    """Parallel branch 2: gather historical churn, reverts, similar bug commits, and blame."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    plan = state.get("investigation_plan")
    repo_path = state["repo_path"]

    audit_log: list[ToolCallAuditEntry] = []
    called_names: list[str] = []
    degraded: list[str] = []
    errors: list[str] = []

    git_status = mcp_manager.server_statuses.get("git-archaeology")
    if git_status is None or git_status.state != "connected":
        reason = git_status.degraded_reason if git_status else "git-archaeology server unavailable"
        degraded.append("git-archaeology")
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "git_evidence": GitEvidenceBundle(),
            "degraded_components": degraded,
            "execution_trace": [
                NodeExecutionEvent(
                    node="git_archaeologist",
                    status="degraded",
                    duration_ms=duration_ms,
                    summary=f"Git archaeology degraded: {reason}",
                    tool_calls=[],
                )
            ],
            "tool_call_log": audit_log,
            "errors": errors,
        }

    priority_files = (
        plan.priority_files[:MAX_CHURN_FILES]
        if plan and plan.priority_files
        else [f.path for f in bundle.files[:MAX_CHURN_FILES]]
    )
    keywords = plan.search_keywords[:8] if plan and plan.search_keywords else []

    churn_reports: list[dict[str, Any]] = []
    missing_history_files: list[str] = []
    high_risk_files: list[str] = []
    bug_commits: list[dict[str, Any]] = []
    blame_contexts: list[dict[str, Any]] = []

    # 1. File churn & historical reverts
    if priority_files:
        churn_res = await invoke_mcp_tool(
            mcp_manager,
            node_name="git_archaeologist",
            tool_name="get_file_churn_and_reverts",
            arguments={
                "repo_path": repo_path,
                "file_paths": priority_files,
                "limit": 20,
            },
            audit_log=audit_log,
            called_names=called_names,
        )
        if churn_res.status == "ok" and isinstance(churn_res.content, dict):
            churn_reports = [
                item for item in churn_res.content.get("files", []) if isinstance(item, dict)
            ]
            missing_history_files = [
                str(p) for p in churn_res.content.get("missing_files", [])
            ]
            high_risk_files = [
                str(r["file_path"])
                for r in churn_reports
                if r.get("risk_level") == "high" and r.get("file_path")
            ]
        elif churn_res.is_degraded:
            degraded.append("git-archaeology")
        elif churn_res.error_message:
            errors.append(f"get_file_churn_and_reverts: {churn_res.error_message}")

    # 2. Search historical bugfix/revert commits related to keywords or top priority files
    seen_bug_shas: set[str] = set()
    if "git-archaeology" not in degraded and (keywords or priority_files):
        search_targets: list[tuple[list[str], str | None]] = []
        if keywords:
            search_targets.append((keywords[:6], None))
        for file_path in priority_files[:3]:
            if file_path not in missing_history_files:
                search_targets.append(([], file_path))

        for kws, scoped_file in search_targets:
            bug_res = await invoke_mcp_tool(
                mcp_manager,
                node_name="git_archaeologist",
                tool_name="search_similar_bug_commits",
                arguments={
                    "repo_path": repo_path,
                    "keywords": kws,
                    "file_path": scoped_file,
                    "limit": 10,
                },
                audit_log=audit_log,
                called_names=called_names,
            )
            if bug_res.status == "ok" and isinstance(bug_res.content, dict):
                for match in bug_res.content.get("matches", []):
                    if isinstance(match, dict):
                        sha = str(match.get("sha", ""))
                        if sha and sha not in seen_bug_shas:
                            seen_bug_shas.add(sha)
                            bug_commits.append(match)
            elif bug_res.is_degraded:
                degraded.append("git-archaeology")
                break
            elif bug_res.error_message:
                errors.append(f"search_similar_bug_commits: {bug_res.error_message}")

    # 3. Blame context on modified files' first changed hunk
    if "git-archaeology" not in degraded:
        blame_candidates = [
            f
            for f in bundle.files
            if f.status == "modified"
            and f.path not in missing_history_files
            and f.changed_new_line_ranges
        ][:MAX_BLAME_FILES]

        for file_diff in blame_candidates:
            start_line, end_line = file_diff.changed_new_line_ranges[0]
            clamped_end = min(end_line, start_line + 40)
            blame_res = await invoke_mcp_tool(
                mcp_manager,
                node_name="git_archaeologist",
                tool_name="get_blame_context",
                arguments={
                    "repo_path": repo_path,
                    "file_path": file_diff.path,
                    "line_start": start_line,
                    "line_end": clamped_end,
                    "ref": bundle.metadata.head_sha,
                },
                audit_log=audit_log,
                called_names=called_names,
            )
            if blame_res.status == "ok" and isinstance(blame_res.content, dict):
                blame_contexts.append(blame_res.content)
            elif blame_res.is_degraded:
                degraded.append("git-archaeology")
                break
            elif blame_res.error_message:
                errors.append(f"get_blame_context({file_diff.path}): {blame_res.error_message}")

    evidence = GitEvidenceBundle(
        churn_reports=churn_reports,
        bug_commits=bug_commits[:15],
        blame_contexts=blame_contexts,
        high_risk_files=high_risk_files,
        missing_history_files=missing_history_files,
    )

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    event = NodeExecutionEvent(
        node="git_archaeologist",
        status="degraded" if degraded else "ok",
        duration_ms=duration_ms,
        summary=(
            f"Analyzed {len(churn_reports)} file(s): {len(high_risk_files)} high-risk hotspot(s), "
            f"{len(bug_commits)} related bug commit(s), {len(blame_contexts)} blame context(s)."
        ),
        tool_calls=called_names,
    )
    return {
        "git_evidence": evidence,
        "degraded_components": degraded,
        "execution_trace": [event],
        "tool_call_log": audit_log,
        "errors": errors,
    }
