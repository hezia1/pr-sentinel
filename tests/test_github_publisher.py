"""Unit tests for GitHub Sticky PR Comment and Commit Status publisher."""

from __future__ import annotations

import json
from typing import Any

import httpx

from pr_sentinel.agent.state import (
    EvidenceReference,
    HITLInterruptPayload,
    HumanDecision,
    ReviewReport,
    RiskFinding,
)
from pr_sentinel.integrations.github_publisher import (
    STICKY_COMMENT_MARKER,
    GitHubPRTarget,
    GitHubReviewPublisher,
    decide_commit_status,
    render_hitl_comment_markdown,
    render_report_comment_markdown,
)


def _sample_report(overall_risk: str = "high") -> ReviewReport:
    return ReviewReport(
        repo_full_name="acme/shop",
        pr_title="Change token prefix",
        pr_number=42,
        base_ref="main",
        head_ref="feat/token",
        base_sha="1111111",
        head_sha="2222222",
        overall_risk=overall_risk,  # type: ignore[arg-type]
        executive_summary="Detected breaking prefix change impacting gateway callers.",
        sandbox_status="failed",
        llm_mode="heuristic_fallback",
        findings=[
            RiskFinding(
                id="F-001",
                title="Token prefix mismatch in `verify_token`",
                risk_level="high",
                category="breaking_change",
                file_path="src/auth.py",
                line_start=12,
                description="Callers still send 'tok_' while parser expects 'sec_'.",
                evidence=[
                    EvidenceReference(
                        evidence_type="ast_call_chain",
                        source="src/gateway.py:handle_request",
                        summary="Calls verify_token directly.",
                    )
                ],
                suggested_fix="Support both prefixes during rollout.",
            )
        ],
        suppressed_findings_count=1,
        trace_url="http://127.0.0.1:3000/trace/rev-123",
        human_decision=HumanDecision(
            action="approve",
            reviewer="alice",
            comment="Reviewed and acknowledged.",
        ),
        routing_summary={"total_tokens": 2400, "light_token_ratio": 0.42},
    )


def test_decide_commit_status_respects_block_on_risk_thresholds() -> None:
    assert decide_commit_status("critical", "high")[0] == "failure"
    assert decide_commit_status("high", "high")[0] == "failure"
    assert decide_commit_status("medium", "high")[0] == "success"
    assert decide_commit_status("low", "high")[0] == "success"

    assert decide_commit_status("high", "critical")[0] == "success"
    assert decide_commit_status("critical", "critical")[0] == "failure"
    assert decide_commit_status("critical", "none")[0] == "success"


def test_markdown_renderers_include_sticky_marker_and_omit_usd_costs() -> None:
    hitl = HITLInterruptPayload(
        thread_id="rev-hitl1",
        repo_full_name="acme/shop",
        pr_title="Change token prefix",
        overall_risk="high",
        sandbox_status="failed",
        findings_count=1,
        top_findings=[
            {
                "id": "F-001",
                "risk_level": "high",
                "file_path": "src/auth.py",
                "title": "Token prefix mismatch",
            }
        ],
        reason="High-risk breaking change detected.",
    )
    hitl_md = render_hitl_comment_markdown(
        review_id="rev-hitl1",
        interrupt_payload=hitl,
        target_url="https://sentinel.example.com/?review_id=rev-hitl1",
    )
    assert hitl_md.startswith(STICKY_COMMENT_MARKER)
    assert "https://sentinel.example.com/?review_id=rev-hitl1" in hitl_md
    assert "F-001" in hitl_md

    report_md = render_report_comment_markdown(
        review_id="rev-hitl1",
        report=_sample_report("high"),
        target_url="https://sentinel.example.com/?review_id=rev-hitl1",
    )
    assert report_md.startswith(STICKY_COMMENT_MARKER)
    assert "2,400" in report_md
    assert "42.0%" in report_md
    assert "http://127.0.0.1:3000/trace/rev-123" in report_md
    assert "$" not in report_md
    assert "USD" not in report_md


def test_publisher_creates_then_updates_sticky_comment_and_retries_transient_503() -> None:
    comments_store: list[dict[str, Any]] = []
    statuses_store: list[dict[str, Any]] = []
    calls: list[tuple[str, str]] = []
    transient_budget = {"503_left": 1}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path.endswith("/issues/42/comments"):
            return httpx.Response(200, json=comments_store)
        if request.method == "POST" and request.url.path.endswith("/issues/42/comments"):
            if transient_budget["503_left"] > 0:
                transient_budget["503_left"] -= 1
                return httpx.Response(503, text="Service temporarily unavailable")
            body = json.loads(request.content.decode("utf-8"))
            created = {
                "id": 9001,
                "body": body["body"],
                "html_url": "https://github.com/acme/shop/pull/42#issuecomment-9001",
            }
            comments_store.append(created)
            return httpx.Response(201, json=created)
        if request.method == "PATCH" and request.url.path.endswith("/issues/comments/9001"):
            body = json.loads(request.content.decode("utf-8"))
            comments_store[0]["body"] = body["body"]
            return httpx.Response(200, json=comments_store[0])
        if request.method == "POST" and "/statuses/" in request.url.path:
            body = json.loads(request.content.decode("utf-8"))
            statuses_store.append(body)
            return httpx.Response(201, json={"state": body["state"]})
        return httpx.Response(404, text="not found")

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    publisher = GitHubReviewPublisher(
        token="ghp_test_token",
        block_on_risk="high",
        retry_backoff_sec=0.0,
        client=client,
    )
    target = GitHubPRTarget(owner="acme", repo="shop", pr_number=42, head_sha="2222222")

    # 1. HITL pause creates Sticky Comment (surviving transient 503 retry) + pending status
    hitl = HITLInterruptPayload(
        thread_id="rev-42",
        repo_full_name="acme/shop",
        pr_title="Change token prefix",
        overall_risk="high",
        sandbox_status="failed",
        findings_count=1,
        reason="Awaiting human approval",
    )
    res_hitl = publisher.publish_hitl_interrupt(
        target,
        review_id="rev-42",
        interrupt_payload=hitl,
        target_url="https://sentinel.example.com/?review_id=rev-42",
    )
    assert res_hitl.published is True
    assert res_hitl.comment_action == "created"
    assert res_hitl.comment_id == 9001
    assert res_hitl.commit_status == "pending"
    assert len(comments_store) == 1

    # 2. Final report updates the SAME Sticky Comment via PATCH (no duplicate comment!) + failure
    res_final = publisher.publish_report(
        target,
        review_id="rev-42",
        report=_sample_report("high"),
        target_url="https://sentinel.example.com/?review_id=rev-42",
    )
    assert res_final.published is True
    assert res_final.comment_action == "updated"
    assert res_final.comment_id == 9001
    assert res_final.commit_status == "failure"
    assert len(comments_store) == 1
    assert "PR-Sentinel 风险审查报告" in comments_store[0]["body"]
    assert [s["state"] for s in statuses_store] == ["pending", "failure"]


def test_publisher_skips_without_token_and_degrades_on_403_without_retrying() -> None:
    target = GitHubPRTarget(owner="acme", repo="shop", pr_number=7, head_sha="aaaa111")

    no_token_pub = GitHubReviewPublisher(token="", retry_backoff_sec=0.0)
    skip_res = no_token_pub.publish_pending(target, review_id="rev-1")
    assert skip_res.skipped is True
    assert skip_res.published is False

    attempts = {"count": 0}

    def _forbidden(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(403, json={"message": "Resource not accessible by integration"})

    client = httpx.Client(transport=httpx.MockTransport(_forbidden))
    forbidden_pub = GitHubReviewPublisher(
        token="ghp_readonly",
        max_retries=2,
        retry_backoff_sec=0.0,
        client=client,
    )
    fail_res = forbidden_pub.publish_pending(target, review_id="rev-2")
    assert fail_res.published is False
    assert fail_res.skipped is False
    assert fail_res.error is not None and "403" in fail_res.error
    # 403 must NOT trigger retries
    assert attempts["count"] == 1
