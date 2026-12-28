"""Unit and live Langfuse v2 integration tests for M13 full-chain observability."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.agent.state import HumanDecision
from pr_sentinel.api.app import create_app
from pr_sentinel.infra.observability import (
    BoundedAsyncObservabilityBackend,
    InMemoryObservabilityBackend,
    LangfuseHTTPBackend,
    ReviewTracer,
    _build_langfuse_batch_events,
    create_review_tracer,
)
from pr_sentinel.infra.redis_cache import InMemoryReviewCache
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import LLMResponse, LLMUsage
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import InMemoryRepoMemoryStore


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


class _RoutedFakeLLM:
    @property
    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        chosen = model or "fake-model"
        sys_msg = str(messages[0].get("content", ""))
        if "Triage Planner" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps(
                    {
                        "summary": "Triaged PR.",
                        "priority_files": ["src/app/auth.py"],
                        "search_keywords": ["verify_token"],
                        "hypotheses": [],
                        "run_sandbox": False,
                    }
                ),
                usage=LLMUsage(prompt_tokens=150, completion_tokens=40, total_tokens=190),
            )
        if "Impact_Analyzer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content="done",
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            )
        if "Skeptic Reviewer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps({"decision": "proceed_to_report", "rationale": "verified"}),
                usage=LLMUsage(prompt_tokens=110, completion_tokens=30, total_tokens=140),
            )
        return LLMResponse(
            model=chosen,
            content=json.dumps(
                {"overall_risk": "high", "executive_summary": "Light-model final summary."}
            ),
            usage=LLMUsage(prompt_tokens=260, completion_tokens=60, total_tokens=320),
        )


@pytest.fixture
def obs_demo_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "obs_demo_repo"
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src" / "app" / "__init__.py").write_text("", encoding="utf-8")
    auth = repo / "src" / "app" / "auth.py"
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('ok_')\n",
        encoding="utf-8",
    )
    (repo / "src" / "app" / "routes.py").write_text(
        "from app.auth import verify_token\n\n"
        "def r1(t: str) -> bool:\n    return verify_token(t)\n\n"
        "def r2(t: str) -> bool:\n    return verify_token(t)\n\n"
        "def r3(t: str) -> bool:\n    return verify_token(t)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_auth.py").write_text(
        "from app.auth import verify_token\n\n"
        "def test_ok() -> None:\n    assert verify_token('ok_1') is True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: init auth")

    _git(repo, "checkout", "-b", "feat/prefix")
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('v2_')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: update token prefix")
    return repo


def test_review_tracer_records_batch_and_human_scores_without_usd_cost() -> None:
    sink = InMemoryObservabilityBackend()
    tracer = create_review_tracer(
        trace_id="trace-unit-01",
        session_id="acme/app@abc123",
        user_id="alice",
        backend=sink,
    )
    tracer.start_trace(tags=["repo:acme/app"], input_data={"pr_title": "Test PR"})
    node_span = tracer.record_node_span(
        "impact_analyzer",
        status="ok",
        duration_ms=42.5,
        summary="Found 3 callers",
        tool_calls=["find_callers"],
    )
    tracer.record_tool_span(
        "find_callers",
        server="ast-impact-mcp",
        status="ok",
        duration_ms=18.2,
        arguments={"symbol_name": "verify_token"},
        output_preview='{"callers": 3}',
        parent_span_id=node_span.span_id,
    )
    gen = tracer.record_generation(
        node_name="report_generator",
        task_type="report_synthesis",
        tier="light",
        model="deepseek-chat",
        prompt_tokens=200,
        completion_tokens=50,
        total_tokens=250,
        duration_ms=120.0,
    )
    tracer.record_human_feedback_score(
        HumanDecision(
            action="approve",
            reviewer="alice",
            comment="Looks safe",
            false_positive_finding_ids=["RISK-001"],
        )
    )

    # Verify serialized Langfuse batch has objective token usage & zero USD cost keys
    raw_batch = _build_langfuse_batch_events(
        traces=list(tracer._traces),
        spans=list(tracer._spans),
        generations=[gen],
        scores=list(tracer._scores),
    )
    gen_event = next(e for e in raw_batch if e["type"] == "generation-create")
    assert gen_event["body"]["usage"] == {
        "input": 200,
        "output": 50,
        "total": 250,
        "unit": "TOKENS",
    }
    assert "totalCost" not in gen_event["body"]["usage"]
    assert "inputCost" not in gen_event["body"]["usage"]

    summary = tracer.flush()
    assert summary.events_sent == 7  # 1 trace + 2 spans + 1 gen + 3 scores
    assert summary.events_succeeded == 7
    assert summary.events_failed == 0

    # Flushing again is idempotent (buffer cleared)
    summary2 = tracer.flush()
    assert summary2.events_sent == 0

    bundle = sink.get_trace_bundle("trace-unit-01")
    score_names = {s.name for s in bundle["scores"]}
    assert score_names == {"human_decision", "human_approval_score", "human_false_positive_count"}


async def test_langgraph_review_and_model_router_emit_full_trace_hierarchy(
    obs_demo_repo: Path,
) -> None:
    bundle = LocalGitLoader().load_diff(obs_demo_repo, base_ref="main", head_ref="feat/prefix")
    sink = InMemoryObservabilityBackend()
    tracer = ReviewTracer(trace_id="trace-graph-01", session_id="obs/repo@head", backend=sink)
    router = ModelRouter(
        strong_client=_RoutedFakeLLM(),
        strong_model="strong-v1",
        light_model="light-v1",
    )

    report = await run_pr_review(
        bundle,
        model_router=router,
        use_llm=True,
        enable_sandbox=False,
        tracer=tracer,
    )

    assert report.trace_id == "trace-graph-01"
    assert report.trace_url is not None and "trace-graph-01" in report.trace_url

    captured = sink.get_trace_bundle("trace-graph-01")
    assert len(captured["traces"]) >= 2  # initial start + final output update
    span_names = [s.name for s in captured["spans"]]
    assert "node.triage_planner" in span_names
    assert "node.impact_analyzer" in span_names
    assert "node.git_archaeologist" in span_names
    assert "node.skeptic_reviewer" in span_names
    assert "node.report_generator" in span_names
    assert any(name.startswith("mcp.") for name in span_names)

    # Real wall-clock chronological timestamps: triage starts/ends before report starts
    spans_by_name = {s.name: s for s in captured["spans"]}
    assert spans_by_name["node.triage_planner"].end_time <= (
        spans_by_name["node.report_generator"].start_time
    )
    assert spans_by_name["node.triage_planner"].start_time <= (
        spans_by_name["node.triage_planner"].end_time
    )

    # Strong + light generations recorded with token counts
    tiers = {g.tier for g in captured["generations"]}
    assert tiers == {"strong", "light"}
    assert all(g.total_tokens > 0 for g in captured["generations"])

    # Outcome scores recorded
    score_names = {s.name for s in captured["scores"]}
    assert {"overall_risk", "findings_count", "light_token_ratio"}.issubset(score_names)


async def test_gateway_hitl_flow_records_unified_trace_and_human_score(
    obs_demo_repo: Path,
) -> None:
    sink = InMemoryObservabilityBackend()
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=sink,
        checkpointer=MemorySaver(),
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            submit = await client.post(
                "/api/v1/reviews",
                json={
                    "source": "local_git",
                    "repo_path": str(obs_demo_repo),
                    "base_ref": "main",
                    "head_ref": "feat/prefix",
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": True,
                },
            )
            assert submit.status_code == 202
            review_id = submit.json()["review_id"]

            # Wait for HITL pause via SSE
            sse1 = await client.get(f"/api/v1/reviews/{review_id}/stream")
            assert "hitl_required" in sse1.text

            # Approve via HITL API -> should emit human_decision + human_approval_score
            res = await client.post(
                f"/api/v1/reviews/{review_id}/decision",
                json={
                    "action": "approve",
                    "reviewer": "staff-eng",
                    "comment": "Approved after caller review.",
                },
            )
            assert res.status_code == 202
            sse2 = await client.get(f"/api/v1/reviews/{review_id}/stream")
            assert "review_completed" in sse2.text

            report = (await client.get(f"/api/v1/reviews/{review_id}/report")).json()
            assert report["trace_id"] == review_id
    finally:
        await app.state.gateway_service.shutdown()

    captured = sink.get_trace_bundle(review_id)
    assert len(captured["spans"]) >= 6
    human_scores = [s for s in captured["scores"] if s.name == "human_decision"]
    assert len(human_scores) == 1
    assert human_scores[0].value == "approve"


def test_langfuse_backend_fails_open_when_unreachable() -> None:
    """Unreachable Langfuse server must NEVER raise or block the PR review pipeline."""
    backend = LangfuseHTTPBackend(
        host="http://127.0.0.1:1",
        public_key="pk-test",
        secret_key="sk-test",
        timeout_sec=0.3,
        max_retries=1,
        retry_base_delay_sec=0.01,
    )
    tracer = ReviewTracer(trace_id="trace-failopen", backend=backend)
    tracer.start_trace(input_data={"pr": "offline"})
    summary = tracer.flush()
    assert summary.events_sent == 1
    assert summary.events_succeeded == 0
    assert summary.events_failed == 1


def test_langfuse_exponential_backoff_retry_and_4xx_no_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient 503 retries and recovers; non-retryable 401 fails immediately without retrying."""
    calls: list[int] = []

    def _fake_post_transient(*args: Any, **kwargs: Any) -> httpx.Response:
        _ = args, kwargs
        calls.append(len(calls) + 1)
        if len(calls) < 3:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(207, json={"successes": [{"id": "1", "status": 201}], "errors": []})

    monkeypatch.setattr(httpx, "post", _fake_post_transient)
    backend = LangfuseHTTPBackend(
        host="http://127.0.0.1:3000",
        public_key="pk-test",
        secret_key="sk-test",
        max_retries=3,
        retry_base_delay_sec=0.005,
    )
    tracer = ReviewTracer(trace_id="trace-retry-ok", backend=backend)
    tracer.start_trace(input_data={"retry": True})
    summary = tracer.flush()
    assert summary.events_succeeded == 1
    assert summary.events_failed == 0
    assert len(calls) == 3

    # 401 Unauthorized must NOT be retried
    auth_calls: list[int] = []

    def _fake_post_401(*args: Any, **kwargs: Any) -> httpx.Response:
        _ = args, kwargs
        auth_calls.append(1)
        return httpx.Response(401, text="Unauthorized")

    monkeypatch.setattr(httpx, "post", _fake_post_401)
    tracer2 = ReviewTracer(trace_id="trace-401", backend=backend)
    tracer2.start_trace(input_data={"auth": "bad"})
    summary2 = tracer2.flush()
    assert summary2.events_failed == 1
    assert len(auth_calls) == 1


def test_bounded_async_observability_backend_drain_and_backpressure() -> None:
    """Bounded async queue delivers asynchronously on drain and drops safely when full."""
    inner = InMemoryObservabilityBackend()
    async_backend = BoundedAsyncObservabilityBackend(inner, max_queue_size=10)
    try:
        tracer = ReviewTracer(trace_id="trace-async-01", backend=async_backend)
        tracer.start_trace(input_data={"mode": "async"})
        tracer.record_node_span("triage_planner", status="ok", duration_ms=12.0)
        summary = tracer.flush()
        assert summary.events_sent == 2
        assert async_backend.drain(timeout_sec=3.0) is True
        assert async_backend.delivered_events == 2
        assert async_backend.dropped_batches == 0
        assert len(inner.get_trace_bundle("trace-async-01")["spans"]) == 1
    finally:
        async_backend.close(timeout_sec=2.0)

    # After close, further enqueues fail open & increment dropped_batches without raising
    tracer_after = ReviewTracer(trace_id="trace-after-close", backend=async_backend)
    tracer_after.start_trace()
    after_sum = tracer_after.flush()
    assert after_sum.events_failed == 1
    assert async_backend.dropped_batches == 1


@pytest.mark.integration
def test_live_langfuse_v2_ingestion_and_trace_query() -> None:
    """Live Langfuse v2 integration test verifying Trace, Span, Generation & Score persistence."""
    backend = LangfuseHTTPBackend()
    trace_id = f"test-lf-{uuid.uuid4().hex[:10]}"
    tracer = create_review_tracer(
        trace_id=trace_id,
        session_id="integration/pr-sentinel@live",
        user_id="pytest",
        backend=backend,
    )
    tracer.start_trace(
        tags=["integration-test", "m13"],
        input_data={"pr_title": "Live Langfuse M13 verification"},
    )
    node_span = tracer.record_node_span(
        "impact_analyzer",
        status="ok",
        duration_ms=35.0,
        summary="Traced 2 callers",
        tool_calls=["find_callers"],
    )
    tracer.record_tool_span(
        "find_callers",
        server="ast-impact-mcp",
        status="ok",
        duration_ms=14.0,
        arguments={"symbol_name": "verify_token"},
        output_preview='{"nodes": 3}',
        parent_span_id=node_span.span_id,
    )
    tracer.record_generation(
        node_name="skeptic_reviewer",
        task_type="skeptic_review",
        tier="strong",
        model="deepseek-reasoner",
        prompt_tokens=300,
        completion_tokens=80,
        total_tokens=380,
        duration_ms=420.0,
    )
    tracer.record_human_feedback_score(
        HumanDecision(action="approve", reviewer="qa-lead", comment="Live Langfuse check passed.")
    )

    summary = tracer.flush()
    assert summary.events_failed == 0
    assert summary.events_succeeded == 6

    remote = backend.fetch_trace(trace_id)
    assert remote is not None
    assert remote["id"] == trace_id
    obs_types = {o["type"] for o in (remote.get("observations") or [])}
    assert {"SPAN", "GENERATION"}.issubset(obs_types)
    score_names = {s["name"] for s in (remote.get("scores") or [])}
    assert {"human_decision", "human_approval_score"}.issubset(score_names)
