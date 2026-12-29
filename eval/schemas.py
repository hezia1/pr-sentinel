"""Typed schemas for PR-Sentinel Golden Dataset and Harness Ablation Benchmark (M15)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SystemVariant = Literal["baseline_diff_only", "agent_no_harness", "pr_sentinel_full"]
ExpectedRiskCategory = Literal[
    "breaking_change",
    "hotspot_churn",
    "missing_tests",
    "security",
    "regression_risk",
    "none",
]


class RepoFileSpec(BaseModel):
    """Source or test file present in a benchmark repository snapshot."""

    path: str
    content: str


class HistoricalCommitSpec(BaseModel):
    """Historical commit applied on base branch to create realistic Git archaeology signals."""

    message: str
    files: list[RepoFileSpec] = Field(default_factory=list)


class PriorMemorySpec(BaseModel):
    """Optional repository false-positive memory pre-seeded before running the benchmark case."""

    file_pattern: str
    symbol_name: str = ""
    category: str = ""
    rationale: str


class GoldenPRCase(BaseModel):
    """Single labeled PR evaluation case with reproducible repository history and Ground Truth."""

    case_id: str
    archetype_repo: str
    title: str
    description: str
    is_risky: bool
    expected_category: ExpectedRiskCategory
    root_cause_file: str
    expected_min_risk: Literal["low", "medium", "high", "critical"] = "medium"
    base_files: list[RepoFileSpec] = Field(default_factory=list)
    history_commits: list[HistoricalCommitSpec] = Field(default_factory=list)
    pr_files: list[RepoFileSpec] = Field(default_factory=list)
    prior_memories: list[PriorMemorySpec] = Field(default_factory=list)
    source_reference: str = ""
    tags: list[str] = Field(default_factory=list)


class GoldenDataset(BaseModel):
    """Collection of labeled positive and negative PR cases for objective evaluation."""

    version: str = "1.0.0"
    description: str
    positive_count: int
    negative_count: int
    cases: list[GoldenPRCase] = Field(default_factory=list)


class CaseEvalOutcome(BaseModel):
    """Per-case evaluation outcome for one system variant."""

    case_id: str
    variant: SystemVariant
    is_risky_gt: bool
    predicted_risky: bool
    predicted_overall_risk: str
    root_cause_hit: bool
    findings_count: int
    grounded_findings_count: int
    ungrounded_findings_count: int
    suppressed_false_positives: int = 0
    tool_calls_total: int = 0
    tool_calls_succeeded: int = 0
    total_tokens: int = 0
    light_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None


class SystemMetrics(BaseModel):
    """Aggregated objective metrics for a single benchmark variant (no USD cost estimates)."""

    variant: SystemVariant
    cases_evaluated: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    root_cause_hit_rate: float
    groundedness: float
    hallucination_rate: float
    tool_success_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_total_tokens: float
    light_token_ratio: float


class BenchmarkReport(BaseModel):
    """Complete ablation benchmark report comparing all evaluated variants."""

    dataset_version: str
    mode: Literal["offline", "llm"]
    generated_at: str
    cases_count: int
    positive_count: int
    negative_count: int
    summaries: dict[SystemVariant, SystemMetrics] = Field(default_factory=dict)
    deltas_vs_baseline: dict[str, Any] = Field(default_factory=dict)
    outcomes: list[CaseEvalOutcome] = Field(default_factory=list)
