"""Strongly-typed LangGraph ReviewState and structured PR review report models."""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from pr_sentinel.ingestion.models import PRDiffBundle

RiskLevel = Literal["low", "medium", "high", "critical"]
RiskCategory = Literal[
    "breaking_change",
    "regression_risk",
    "security",
    "test_failure",
    "static_analysis",
    "missing_tests",
    "hotspot_churn",
    "other",
]
EvidenceType = Literal[
    "ast_call_chain",
    "git_history",
    "git_blame",
    "pytest_sandbox",
    "static_analysis",
    "diff_hunk",
]
LLMMode = Literal["llm", "heuristic_fallback"]
SkepticDecision = Literal[
    "proceed_to_report",
    "request_more_evidence",
    "require_human_approval",
]
HumanAction = Literal["approve", "reject", "investigate_more"]
GuardrailEventType = Literal[
    "schema_retry",
    "tool_self_correction",
    "doom_loop_steering",
    "budget_converge",
    "budget_exceeded",
    "reflection_retry",
    "hallucination_filtered",
    "hitl_interrupt",
    "hitl_resumed",
    "artifact_offloaded",
    "artifact_read",
    "context_compressed",
    "prompt_injection_detected",
    "false_positive_suppressed",
]


class GuardrailEvent(BaseModel):
    """Audit event emitted by AgentHarness or Skeptic_Reviewer guardrails."""

    event_type: GuardrailEventType
    node: str
    detail: str
    action_taken: str


class SkepticVerdict(BaseModel):
    """Structured decision produced by `Skeptic_Reviewer` after cross-examining evidence."""

    decision: SkepticDecision = "proceed_to_report"
    rationale: str = ""
    follow_up_focus: str = ""
    target_symbols: list[str] = Field(default_factory=list)
    deeper_call_depth: int | None = Field(default=None, ge=1, le=5)


class HumanDecision(BaseModel):
    """Structured human approval/rejection/follow-up decision resuming `HITL_Gate`."""

    action: HumanAction
    reviewer: str = "engineer"
    comment: str = ""
    follow_up_instructions: str = ""
    target_symbols: list[str] = Field(default_factory=list)
    false_positive_finding_ids: list[str] = Field(default_factory=list)
    decided_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())


def _default_human_actions() -> list[HumanAction]:
    return ["approve", "reject", "investigate_more"]


class HITLInterruptPayload(BaseModel):
    """Payload surfaced when LangGraph pauses at `HITL_Gate` awaiting human approval."""

    thread_id: str
    pr_title: str
    overall_risk: RiskLevel
    sandbox_status: str
    findings_count: int = Field(default=0, ge=0)
    top_findings: list[dict[str, Any]] = Field(default_factory=list)
    reason: str
    allowed_actions: list[HumanAction] = Field(default_factory=_default_human_actions)


class CheckpointSnapshotSummary(BaseModel):
    """Compact summary of a single persisted LangGraph checkpoint for time-travel debugging."""

    checkpoint_id: str
    parent_checkpoint_id: str | None = None
    step: int = 0
    next_nodes: list[str] = Field(default_factory=list)
    created_at: str | None = None
    iteration_count: int = 1
    findings_count: int = 0
    has_interrupt: bool = False
    last_node: str | None = None


class RiskHypothesis(BaseModel):
    """Initial risk hypothesis generated during triage to guide evidence gathering."""

    title: str
    category: RiskCategory = "other"
    file_path: str
    rationale: str
    keywords: list[str] = Field(default_factory=list)


class InvestigationPlan(BaseModel):
    """Structured triage plan specifying which files, symbols, and hypotheses to investigate."""

    summary: str
    priority_files: list[str] = Field(default_factory=list)
    search_keywords: list[str] = Field(default_factory=list)
    hypotheses: list[RiskHypothesis] = Field(default_factory=list)
    run_sandbox: bool = True


class ImpactGraphData(BaseModel):
    """Merged cross-file call graph across all changed symbols in the PR."""

    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)
    affected_files: list[str] = Field(default_factory=list)
    caller_count: int = 0
    truncated: bool = False


class GitEvidenceBundle(BaseModel):
    """Aggregated Git archaeology evidence across changed files."""

    churn_reports: list[dict[str, Any]] = Field(default_factory=list)
    bug_commits: list[dict[str, Any]] = Field(default_factory=list)
    blame_contexts: list[dict[str, Any]] = Field(default_factory=list)
    high_risk_files: list[str] = Field(default_factory=list)
    missing_history_files: list[str] = Field(default_factory=list)


class SandboxVerificationBundle(BaseModel):
    """Aggregated sandbox execution results from pytest and ruff/mypy static analysis."""

    sandbox_status: str = "skipped"
    pytest_targets: list[str] = Field(default_factory=list)
    static_target_files: list[str] = Field(default_factory=list)
    pytest_result: dict[str, Any] | None = None
    static_analysis_result: dict[str, Any] | None = None
    degraded_reason: str | None = None


class EvidenceReference(BaseModel):
    """Verifiable evidence citation backing a risk finding."""

    evidence_type: EvidenceType
    source: str
    summary: str
    line: int | None = None
    commit_sha: str | None = None


class RiskFinding(BaseModel):
    """Single structured PR risk finding with file/line location, evidence, and minimal fix."""

    id: str
    title: str
    risk_level: RiskLevel
    category: RiskCategory
    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    description: str
    evidence: list[EvidenceReference] = Field(default_factory=list)
    suggested_fix: str = ""


class NodeExecutionEvent(BaseModel):
    """Execution trace record emitted by each LangGraph node."""

    node: str
    status: Literal["ok", "degraded", "skipped", "error"] = "ok"
    duration_ms: float = Field(default=0.0, ge=0.0)
    started_at: str | None = None
    ended_at: str | None = None
    summary: str = ""
    tool_calls: list[str] = Field(default_factory=list)


class ToolCallAuditEntry(BaseModel):
    """Audit record for a single MCP tool invocation inside a LangGraph node."""

    node: str
    tool_name: str
    server_name: str
    status: str
    duration_ms: float = 0.0
    started_at: str | None = None
    ended_at: str | None = None
    is_degraded: bool = False
    error_message: str | None = None


class ReviewReport(BaseModel):
    """Final structured PR risk review report produced by `Report_Generator`."""

    repo_full_name: str
    pr_title: str
    pr_number: int | None = None
    base_ref: str
    head_ref: str
    base_sha: str
    head_sha: str
    overall_risk: RiskLevel
    executive_summary: str
    sandbox_status: str
    llm_mode: LLMMode
    findings: list[RiskFinding] = Field(default_factory=list)
    impact_summary: dict[str, Any] = Field(default_factory=dict)
    git_archaeology_summary: dict[str, Any] = Field(default_factory=dict)
    sandbox_summary: dict[str, Any] = Field(default_factory=dict)
    degraded_components: list[str] = Field(default_factory=list)
    thread_id: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    human_decision: HumanDecision | None = None
    human_decision_history: list[HumanDecision] = Field(default_factory=list)
    iterations_completed: int = 1
    recalled_memories_count: int = 0
    suppressed_findings_count: int = 0
    routing_summary: dict[str, Any] = Field(default_factory=dict)
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    execution_trace: list[NodeExecutionEvent] = Field(default_factory=list)


class ReviewRunResult(BaseModel):
    """Outcome of a checkpointed LangGraph review run (`completed` or `interrupted` at HITL)."""

    thread_id: str
    status: Literal["completed", "interrupted"]
    report: ReviewReport | None = None
    interrupt_payload: HITLInterruptPayload | None = None
    checkpoint_id: str | None = None


class ReviewState(TypedDict, total=False):
    """Global LangGraph state shared across the PR-Sentinel review pipeline.

    Parallel branches (`Impact_Analyzer` and `Git_Archaeologist`) write to disjoint
    domain fields and append concurrently to reducer-annotated audit lists.
    """

    # --- Input & configuration ---
    thread_id: str
    diff_bundle: PRDiffBundle
    repo_path: str
    enable_sandbox: bool
    enable_hitl: bool
    sandbox_timeout_sec: int
    max_call_depth: int

    # --- Triage planning & long-term memory ---
    investigation_plan: InvestigationPlan
    recalled_memories: list[dict[str, Any]]
    suppressed_findings: list[dict[str, Any]]
    llm_mode: LLMMode

    # --- Parallel branch 1: AST Impact ---
    changed_symbols: list[dict[str, Any]]
    impact_graph: ImpactGraphData
    related_tests: dict[str, Any]

    # --- Parallel branch 2: Git Archaeology ---
    git_evidence: GitEvidenceBundle

    # --- Fan-in aggregation ---
    selected_pytest_targets: list[str]
    selected_static_files: list[str]

    # --- Sandbox verification ---
    sandbox_results: SandboxVerificationBundle

    # --- Final report & control fields (extended in M8/M9) ---
    iteration_count: int
    max_iterations: int
    reflection_instructions: str
    reflection_target_symbols: list[str]
    skeptic_decision: SkepticDecision
    force_converged: bool
    hitl_reason: str
    human_decision: HumanDecision | None
    risk_findings: list[RiskFinding]
    final_report: ReviewReport

    # --- Concurrent fan-out/fan-in append-only reducers ---
    human_decision_history: Annotated[list[HumanDecision], operator.add]
    execution_trace: Annotated[list[NodeExecutionEvent], operator.add]
    tool_call_log: Annotated[list[ToolCallAuditEntry], operator.add]
    guardrail_events: Annotated[list[GuardrailEvent], operator.add]
    degraded_components: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
