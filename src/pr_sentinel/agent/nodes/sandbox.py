"""Sandbox_Verifier node: drives `docker-sandbox-mcp` to verify tests and static diagnostics."""

from __future__ import annotations

import time
from typing import Any, Literal

from pr_sentinel.agent.mcp_client import MCPClientManager
from pr_sentinel.agent.nodes._helpers import invoke_mcp_tool
from pr_sentinel.agent.state import (
    NodeExecutionEvent,
    ReviewState,
    SandboxVerificationBundle,
    ToolCallAuditEntry,
)


async def sandbox_verifier_node(
    state: ReviewState,
    *,
    mcp_manager: MCPClientManager,
) -> dict[str, Any]:
    """Execute targeted pytest and ruff/mypy checks in the isolated Docker sandbox."""
    start = time.perf_counter()
    bundle = state["diff_bundle"]
    plan = state.get("investigation_plan")
    repo_path = state["repo_path"]
    enable_sandbox = bool(state.get("enable_sandbox", True))
    timeout_sec = int(state.get("sandbox_timeout_sec", 60))

    pytest_targets = list(state.get("selected_pytest_targets") or [])
    static_files = list(state.get("selected_static_files") or [])

    audit_log: list[ToolCallAuditEntry] = []
    called_names: list[str] = []
    degraded: list[str] = []
    errors: list[str] = []

    if not enable_sandbox or (plan is not None and not plan.run_sandbox):
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "sandbox_results": SandboxVerificationBundle(
                sandbox_status="skipped",
                pytest_targets=pytest_targets,
                static_target_files=static_files,
            ),
            "execution_trace": [
                NodeExecutionEvent(
                    node="sandbox_verifier",
                    status="skipped",
                    duration_ms=duration_ms,
                    summary="Sandbox verification disabled or no Python files to verify.",
                    tool_calls=[],
                )
            ],
            "tool_call_log": audit_log,
            "degraded_components": degraded,
            "errors": errors,
        }

    if not mcp_manager.sandbox_available:
        status_obj = mcp_manager.server_statuses.get("docker-sandbox")
        reason = (
            status_obj.degraded_reason
            if status_obj and status_obj.degraded_reason
            else "docker-sandbox MCP server is unavailable."
        )
        degraded.append("docker-sandbox")
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "sandbox_results": SandboxVerificationBundle(
                sandbox_status="degraded",
                pytest_targets=pytest_targets,
                static_target_files=static_files,
                degraded_reason=reason,
            ),
            "degraded_components": degraded,
            "execution_trace": [
                NodeExecutionEvent(
                    node="sandbox_verifier",
                    status="degraded",
                    duration_ms=duration_ms,
                    summary=f"Sandbox degraded: {reason}",
                    tool_calls=[],
                )
            ],
            "tool_call_log": audit_log,
            "errors": errors,
        }

    pytest_payload: dict[str, Any] | None = None
    static_payload: dict[str, Any] | None = None
    degraded_reason: str | None = None
    overall_status = "passed"

    if pytest_targets:
        res = await invoke_mcp_tool(
            mcp_manager,
            node_name="sandbox_verifier",
            tool_name="run_targeted_pytest",
            arguments={
                "repo_path": repo_path,
                "commit_sha": bundle.metadata.head_sha,
                "test_targets": pytest_targets,
                "timeout_sec": timeout_sec,
            },
            audit_log=audit_log,
            called_names=called_names,
            timeout_sec=float(timeout_sec + 15),
        )
        if res.status == "ok" and isinstance(res.content, dict):
            pytest_payload = res.content
            inner_status = str(res.content.get("sandbox_status", "passed"))
            if inner_status in {"failed", "timeout", "error", "degraded"}:
                overall_status = inner_status
                if inner_status == "degraded":
                    degraded_reason = str(res.content.get("degraded_reason") or "pytest degraded")
                    degraded.append("docker-sandbox:pytest")
        elif res.is_degraded:
            overall_status = "degraded"
            degraded_reason = res.error_message
            degraded.append("docker-sandbox")
        elif res.status == "timeout":
            overall_status = "timeout"
            degraded_reason = res.error_message
        elif res.error_message:
            overall_status = "error"
            errors.append(f"run_targeted_pytest: {res.error_message}")

    if static_files and "docker-sandbox" not in degraded:
        res = await invoke_mcp_tool(
            mcp_manager,
            node_name="sandbox_verifier",
            tool_name="run_static_analysis",
            arguments={
                "repo_path": repo_path,
                "file_paths": static_files,
                "tools": ["ruff", "mypy"],
                "timeout_sec": timeout_sec,
            },
            audit_log=audit_log,
            called_names=called_names,
            timeout_sec=float(timeout_sec + 15),
        )
        if res.status == "ok" and isinstance(res.content, dict):
            static_payload = res.content
            inner_status = str(res.content.get("sandbox_status", "passed"))
            if inner_status == "degraded" and overall_status == "passed":
                overall_status = "degraded"
                degraded_reason = str(res.content.get("degraded_reason") or "static degraded")
                degraded.append("docker-sandbox:static")
            elif inner_status == "failed" and overall_status == "passed":
                overall_status = "failed"
        elif res.is_degraded:
            if overall_status == "passed":
                overall_status = "degraded"
                degraded_reason = res.error_message
            degraded.append("docker-sandbox")
        elif res.error_message:
            errors.append(f"run_static_analysis: {res.error_message}")

    if not pytest_targets and not static_files:
        overall_status = "skipped"

    sandbox_bundle = SandboxVerificationBundle(
        sandbox_status=overall_status,
        pytest_targets=pytest_targets,
        static_target_files=static_files,
        pytest_result=pytest_payload,
        static_analysis_result=static_payload,
        degraded_reason=degraded_reason,
    )

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    node_status: Literal["ok", "degraded", "skipped", "error"] = (
        "degraded"
        if overall_status == "degraded"
        else "skipped"
        if overall_status == "skipped"
        else "ok"
    )
    event = NodeExecutionEvent(
        node="sandbox_verifier",
        status=node_status,
        duration_ms=duration_ms,
        summary=(
            f"Sandbox status='{overall_status}' "
            f"(pytest targets={len(pytest_targets)}, static files={len(static_files)})."
        ),
        tool_calls=called_names,
    )
    return {
        "sandbox_results": sandbox_bundle,
        "degraded_components": degraded,
        "execution_trace": [event],
        "tool_call_log": audit_log,
        "errors": errors,
    }
