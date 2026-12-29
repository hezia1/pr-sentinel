"""Tests for M15 Golden Dataset, metric calculation, and Harness ablation benchmark."""

from __future__ import annotations

from eval.dataset_builder import build_golden_dataset, load_golden_dataset
from eval.run_benchmark import (
    aggregate_metrics,
    render_markdown_report,
    run_ablation_benchmark,
)
from eval.schemas import CaseEvalOutcome, GoldenDataset


def test_golden_dataset_has_over_50_balanced_cases() -> None:
    dataset = load_golden_dataset()
    assert len(dataset.cases) >= 50
    assert dataset.positive_count >= 30
    assert dataset.negative_count >= 20
    assert dataset.positive_count + dataset.negative_count == len(dataset.cases)

    ids = [c.case_id for c in dataset.cases]
    assert len(ids) == len(set(ids))

    categories = {c.expected_category for c in dataset.cases}
    assert {
        "breaking_change",
        "hotspot_churn",
        "missing_tests",
        "security",
        "regression_risk",
        "none",
    }.issubset(categories)


def test_aggregate_metrics_computes_exact_precision_recall_f1_and_hallucination() -> None:
    outcomes = [
        CaseEvalOutcome(
            case_id="P1",
            variant="pr_sentinel_full",
            is_risky_gt=True,
            predicted_risky=True,
            predicted_overall_risk="high",
            root_cause_hit=True,
            findings_count=2,
            grounded_findings_count=2,
            ungrounded_findings_count=0,
            tool_calls_total=4,
            tool_calls_succeeded=4,
            total_tokens=1000,
            light_tokens=400,
            latency_ms=100.0,
        ),
        CaseEvalOutcome(
            case_id="P2",
            variant="pr_sentinel_full",
            is_risky_gt=True,
            predicted_risky=False,
            predicted_overall_risk="low",
            root_cause_hit=False,
            findings_count=0,
            grounded_findings_count=0,
            ungrounded_findings_count=0,
            tool_calls_total=4,
            tool_calls_succeeded=4,
            total_tokens=1000,
            light_tokens=400,
            latency_ms=200.0,
        ),
        CaseEvalOutcome(
            case_id="N1",
            variant="pr_sentinel_full",
            is_risky_gt=False,
            predicted_risky=False,
            predicted_overall_risk="low",
            root_cause_hit=False,
            findings_count=0,
            grounded_findings_count=0,
            ungrounded_findings_count=0,
            tool_calls_total=2,
            tool_calls_succeeded=2,
            total_tokens=1000,
            light_tokens=400,
            latency_ms=150.0,
        ),
        CaseEvalOutcome(
            case_id="N2",
            variant="pr_sentinel_full",
            is_risky_gt=False,
            predicted_risky=True,
            predicted_overall_risk="medium",
            root_cause_hit=False,
            findings_count=2,
            grounded_findings_count=1,
            ungrounded_findings_count=1,
            tool_calls_total=2,
            tool_calls_succeeded=1,
            total_tokens=1000,
            light_tokens=400,
            latency_ms=300.0,
        ),
    ]
    m = aggregate_metrics("pr_sentinel_full", outcomes)
    assert m.true_positives == 1
    assert m.false_positives == 1
    assert m.true_negatives == 1
    assert m.false_negatives == 1
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.f1 == 0.5
    assert m.false_positive_rate == 0.5
    assert m.groundedness == 0.75
    assert m.hallucination_rate == 0.25
    assert m.light_token_ratio == 0.4


async def test_ablation_benchmark_proves_pr_sentinel_beats_baseline_and_no_harness() -> None:
    """Run representative subset across all case archetypes (incl. co-modified test & FP memory)."""
    full_ds = build_golden_dataset()
    wanted_ids = {
        "POS-BC-01",
        "POS-GIT-01",
        "POS-MT-01",
        "POS-SEC-01",
        "NEG-DOC-01",
        "NEG-NEW-01",
        "NEG-FP-01",
        "NEG-DECOY-01",
    }
    subset = [c for c in full_ds.cases if c.case_id in wanted_ids]
    mini_ds = GoldenDataset(
        version="test-subset",
        description="Representative 8-case ablation subset",
        positive_count=4,
        negative_count=4,
        cases=subset,
    )

    report = await run_ablation_benchmark(mini_ds, mode="offline")
    base_m = report.summaries["baseline_diff_only"]
    no_h_m = report.summaries["agent_no_harness"]
    full_m = report.summaries["pr_sentinel_full"]

    assert full_m.f1 > base_m.f1
    assert full_m.f1 > no_h_m.f1
    assert full_m.false_positive_rate < no_h_m.false_positive_rate
    assert full_m.hallucination_rate < no_h_m.hallucination_rate
    assert full_m.groundedness == 1.0
    assert full_m.light_token_ratio > 0.3

    md = render_markdown_report(report)
    assert "PR-Sentinel（完整版）" in md
    assert "F1 Score" in md
