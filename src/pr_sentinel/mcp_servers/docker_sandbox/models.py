"""Pydantic schemas for `docker-sandbox-mcp` isolated test and static analysis runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SandboxExecutionStatus = Literal["passed", "failed", "error", "timeout", "degraded"]
StaticToolName = Literal["ruff", "mypy"]
StaticDiagnosticSeverity = Literal["error", "warning", "note"]
WorkspaceIsolationMode = Literal["ro_mount", "ephemeral_copy"]
ConfiguredWorkspaceMode = Literal["ro_mount", "ephemeral_copy", "auto"]


class SandboxSecuritySpec(BaseModel):
    """Explicit container security posture attached to every sandbox execution result."""

    image: str
    network_mode: str = "none"
    read_only_root: bool = True
    workspace_read_only: bool = True
    workspace_isolation_mode: WorkspaceIsolationMode = "ro_mount"
    workspace_fallback_reason: str | None = None
    memory_limit: str = "1g"
    cpu_limit: float = 1.0
    pids_limit: int = 128
    timeout_sec: int = 60


class PytestFailureDetail(BaseModel):
    """Compacted failure or collection-error detail for a single pytest test case."""

    node_id: str
    summary: str
    traceback_excerpt: str = ""


class PytestRunResult(BaseModel):
    """Structured output for `run_targeted_pytest`."""

    repo_path: str
    commit_sha: str | None = None
    test_targets: list[str] = Field(default_factory=list)
    sandbox_status: SandboxExecutionStatus
    exit_code: int | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    passed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    failures: list[PytestFailureDetail] = Field(default_factory=list)
    log_excerpt: str = ""
    degraded_reason: str | None = None
    security: SandboxSecuritySpec


class StaticDiagnostic(BaseModel):
    """Single deterministic static analysis diagnostic from ruff or mypy."""

    tool: StaticToolName
    file_path: str
    line: int | None = None
    column: int | None = None
    code: str = ""
    severity: StaticDiagnosticSeverity = "error"
    message: str


class StaticAnalysisResult(BaseModel):
    """Structured output for `run_static_analysis`."""

    repo_path: str
    file_paths: list[str] = Field(default_factory=list)
    tools_run: list[StaticToolName] = Field(default_factory=list)
    sandbox_status: SandboxExecutionStatus
    duration_ms: float = Field(default=0.0, ge=0.0)
    diagnostics: list[StaticDiagnostic] = Field(default_factory=list)
    total_issues: int = Field(default=0, ge=0)
    degraded_reason: str | None = None
    security: SandboxSecuritySpec
