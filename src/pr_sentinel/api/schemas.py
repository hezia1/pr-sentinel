"""Pydantic request/response schemas for the PR-Sentinel FastAPI gateway (M12)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from pr_sentinel.agent.state import (
    CheckpointSnapshotSummary,
    HITLInterruptPayload,
    HumanAction,
    ReviewReport,
)
from pr_sentinel.integrations.github_publisher import GitHubWritebackResult
from pr_sentinel.memory.repo_memory import MemoryEntry, MemoryKind, MemoryRecallHit

ReviewTaskStatus = Literal["queued", "running", "interrupted", "completed", "failed"]
ReviewSourceType = Literal["local_git", "github"]


class CreateReviewRequest(BaseModel):
    """Request body for `POST /api/v1/reviews`."""

    source: ReviewSourceType = "local_git"
    # Local Git fields
    repo_path: str | None = None
    base_ref: str = "main"
    head_ref: str = "HEAD"
    # GitHub PR fields
    pr_url: str | None = None
    checkout_repo: bool = True
    # Execution & governance options
    use_llm: bool = True
    enable_sandbox: bool = True
    enable_hitl: bool = True
    bypass_cache: bool = False
    sandbox_timeout_sec: int = Field(default=60, ge=5, le=600)
    max_call_depth: int = Field(default=2, ge=1, le=4)
    max_iterations: int | None = Field(default=None, ge=1, le=20)
    # Optional GitHub PR writeback overrides (used by webhooks or explicit API calls)
    publish_to_github: bool | None = None
    github_repo_full_name: str | None = None
    github_pr_number: int | None = Field(default=None, ge=1)
    github_head_sha: str | None = None

    @model_validator(mode="after")
    def _validate_source_fields(self) -> CreateReviewRequest:
        if self.source == "local_git" and not (self.repo_path and self.repo_path.strip()):
            raise ValueError("`repo_path` is required when `source='local_git'`.")
        if self.source == "github" and not (self.pr_url and self.pr_url.strip()):
            raise ValueError("`pr_url` is required when `source='github'`.")
        return self


class SSEEventRecord(BaseModel):
    """Single structured Server-Sent Event persisted in a task's replay buffer."""

    seq: int = Field(ge=1)
    event: str
    timestamp: str
    data: dict[str, Any] = Field(default_factory=dict)


class ReviewTaskResponse(BaseModel):
    """Status and payload envelope returned by review submission & query endpoints."""

    review_id: str
    repo_full_name: str
    pr_title: str
    base_sha: str
    head_sha: str
    status: ReviewTaskStatus
    cache_hit: bool = False
    deduplicated: bool = False
    cache_key: str = ""
    checkpoint_id: str | None = None
    stream_url: str
    report_url: str
    created_at: str
    updated_at: str
    events_count: int = 0
    interrupt_payload: HITLInterruptPayload | None = None
    report: ReviewReport | None = None
    github_writeback: GitHubWritebackResult | None = None
    error: str | None = None


class ReviewListResponse(BaseModel):
    """List of recent reviews managed by the gateway."""

    total: int
    items: list[ReviewTaskResponse] = Field(default_factory=list)


class ReviewHistoryResponse(BaseModel):
    """LangGraph checkpoint Time-Travel snapshots for a review thread."""

    review_id: str
    snapshots: list[CheckpointSnapshotSummary] = Field(default_factory=list)


class HITLDecisionRequest(BaseModel):
    """Request body for `POST /api/v1/reviews/{review_id}/decision`."""

    action: HumanAction
    reviewer: str = "engineer"
    comment: str = ""
    follow_up_instructions: str = ""
    target_symbols: list[str] = Field(default_factory=list)
    false_positive_finding_ids: list[str] = Field(default_factory=list)


class MemoryCreateRequest(BaseModel):
    """Request body for `POST /api/v1/memories`."""

    repo_full_name: str = Field(min_length=1)
    memory_kind: MemoryKind = "false_positive"
    file_pattern: str = ""
    symbol_name: str = ""
    category: str = ""
    content: str = Field(min_length=1)
    source_reviewer: str = "engineer"
    ttl_days: int | None = Field(default=None, ge=1, le=3650)


class MemoryRecallRequest(BaseModel):
    """Request body for `POST /api/v1/memories/recall`."""

    repo_full_name: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    min_similarity: float = Field(default=0.15, ge=0.0, le=1.0)
    memory_kinds: list[MemoryKind] | None = None


class MemoryRecallResponse(BaseModel):
    """Response body for `POST /api/v1/memories/recall`."""

    repo_full_name: str
    total: int
    hits: list[MemoryRecallHit] = Field(default_factory=list)


class MemoryDeleteResponse(BaseModel):
    """Response body for `DELETE /api/v1/memories/{memory_id}`."""

    memory_id: str
    deactivated: bool


class HealthResponse(BaseModel):
    """Response body for `GET /health`."""

    status: Literal["ok", "degraded"]
    service: str = "pr-sentinel-api"
    cache_backend: str
    cache_healthy: bool
    checkpointer_backend: str
    active_reviews: int


class GitHubWebhookResponse(BaseModel):
    """Response body for `POST /api/v1/webhooks/github`."""

    status: Literal["pong", "accepted", "ignored"]
    event: str
    action: str = ""
    reason: str = ""
    review: ReviewTaskResponse | None = None


__all__ = [
    "CreateReviewRequest",
    "GitHubWebhookResponse",
    "HITLDecisionRequest",
    "HealthResponse",
    "MemoryCreateRequest",
    "MemoryDeleteResponse",
    "MemoryEntry",
    "MemoryRecallRequest",
    "MemoryRecallResponse",
    "ReviewHistoryResponse",
    "ReviewListResponse",
    "ReviewTaskResponse",
    "ReviewTaskStatus",
    "SSEEventRecord",
]
