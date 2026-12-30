"""Unit and live Redis integration tests for M12 FastAPI Gateway, SSE, and Redis governance."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from pr_sentinel.agent.state import ReviewReport
from pr_sentinel.api.app import create_app
from pr_sentinel.infra.observability import NoOpObservabilityBackend
from pr_sentinel.infra.redis_cache import (
    InMemoryReviewCache,
    RedisReviewCache,
    build_review_cache_key,
    build_review_lock_key,
)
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


def _parse_sse(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    cur_id = ""
    cur_event = ""
    cur_data: list[str] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            if cur_event or cur_data:
                events.append(
                    {
                        "id": int(cur_id) if cur_id.isdigit() else 0,
                        "event": cur_event,
                        "data": json.loads("\n".join(cur_data)),
                    }
                )
            cur_id, cur_event, cur_data = "", "", []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id:"):
            cur_id = line[3:].strip()
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    return events


@pytest.fixture
def gateway_demo_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "gw_shop_repo"
    (repo / "src" / "shop").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    auth = repo / "src" / "shop" / "auth.py"
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('ok_')\n",
        encoding="utf-8",
    )
    (repo / "src" / "shop" / "api.py").write_text(
        "from shop.auth import verify_token\n\n"
        "def handle_request(token: str) -> bool:\n"
        "    return verify_token(token)\n\n"
        "def handle_webhook(token: str) -> bool:\n"
        "    return verify_token(token)\n\n"
        "def handle_admin(token: str) -> bool:\n"
        "    return verify_token(token)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_auth.py").write_text(
        "from shop.auth import verify_token\n\n"
        "def test_verify_token() -> None:\n"
        "    assert verify_token('ok_123') is True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: init auth")

    _git(repo, "checkout", "-b", "feat/token-prefix")
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('v2_')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: update auth token prefix")
    return repo


def test_cache_key_determinism_and_in_memory_lock_ownership() -> None:
    k1 = build_review_cache_key("acme/repo", "aaa", "bbb", {"a": 1, "b": 2})
    k2 = build_review_cache_key("ACME/REPO", "aaa", "bbb", {"b": 2, "a": 1})
    k3 = build_review_cache_key("acme/repo", "aaa", "ccc", {"a": 1, "b": 2})
    assert k1 == k2
    assert k1 != k3

    cache = InMemoryReviewCache()
    lock_key = build_review_lock_key("acme/repo", "aaa", "bbb", {"a": 1})
    assert cache.acquire_task_lock(lock_key, "worker-1", ttl_sec=60) is True
    assert cache.acquire_task_lock(lock_key, "worker-2", ttl_sec=60) is False
    assert cache.get_lock_owner(lock_key) == "worker-1"

    # Wrong owner must NOT release the lock
    assert cache.release_task_lock(lock_key, "worker-2") is False
    assert cache.release_task_lock(lock_key, "worker-1") is True
    assert cache.acquire_task_lock(lock_key, "worker-2", ttl_sec=60) is True


async def test_submit_review_streams_sse_and_hits_idempotent_cache(
    gateway_demo_repo: Path,
) -> None:
    cache = InMemoryReviewCache()
    app = create_app(
        cache=cache,
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            req_body = {
                "source": "local_git",
                "repo_path": str(gateway_demo_repo),
                "base_ref": "main",
                "head_ref": "feat/token-prefix",
                "use_llm": False,
                "enable_sandbox": False,
                "enable_hitl": False,
            }
            resp1 = await client.post("/api/v1/reviews", json=req_body)
            assert resp1.status_code == 202
            body1 = resp1.json()
            review_id = body1["review_id"]
            assert body1["cache_hit"] is False

            # Consume real-time SSE stream until review_completed
            stream_resp = await client.get(f"/api/v1/reviews/{review_id}/stream")
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]
            events = _parse_sse(stream_resp.text)
            event_names = [e["event"] for e in events]
            assert "review_queued" in event_names
            assert "node_completed" in event_names
            assert "review_completed" in event_names

            # Last-Event-ID replay returns only newer events
            last_seq = events[-2]["id"]
            replay_resp = await client.get(
                f"/api/v1/reviews/{review_id}/stream",
                headers={"Last-Event-ID": str(last_seq)},
            )
            replay_events = _parse_sse(replay_resp.text)
            assert len(replay_events) == 1
            assert replay_events[0]["event"] == "review_completed"

            # Direct report & history endpoints
            report_resp = await client.get(f"/api/v1/reviews/{review_id}/report")
            assert report_resp.status_code == 200
            assert report_resp.json()["overall_risk"] in {"high", "critical", "medium", "low"}

            history_resp = await client.get(f"/api/v1/reviews/{review_id}/history")
            assert history_resp.status_code == 200
            assert len(history_resp.json()["snapshots"]) >= 1

            # Second identical submission hits Redis/idempotent cache immediately (200 OK)
            resp2 = await client.post("/api/v1/reviews", json=req_body)
            assert resp2.status_code == 200
            body2 = resp2.json()
            assert body2["cache_hit"] is True
            assert body2["status"] == "completed"
            assert body2["report"] is not None
    finally:
        await app.state.gateway_service.shutdown()


async def test_concurrent_duplicate_submissions_coalesce_via_lock(
    gateway_demo_repo: Path,
) -> None:
    cache = InMemoryReviewCache()
    app = create_app(
        cache=cache,
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            req_body = {
                "source": "local_git",
                "repo_path": str(gateway_demo_repo),
                "base_ref": "main",
                "head_ref": "feat/token-prefix",
                "use_llm": False,
                "enable_sandbox": False,
                "enable_hitl": False,
            }
            resp1 = await client.post("/api/v1/reviews", json=req_body)
            resp2 = await client.post("/api/v1/reviews", json=req_body)
            assert resp1.status_code == 202
            assert resp2.status_code == 200
            assert resp2.json()["review_id"] == resp1.json()["review_id"]
            assert resp2.json()["deduplicated"] is True

            # Wait for completion via SSE stream so cleanup is clean
            await client.get(f"/api/v1/reviews/{resp1.json()['review_id']}/stream")
    finally:
        await app.state.gateway_service.shutdown()


async def test_hitl_interrupt_sse_and_resume_with_false_positive_memory(
    gateway_demo_repo: Path,
) -> None:
    memory_store = InMemoryRepoMemoryStore()
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=memory_store,
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # High-risk security file (`auth.py`) triggers HITL_Gate suspension!
            resp = await client.post(
                "/api/v1/reviews",
                json={
                    "source": "local_git",
                    "repo_path": str(gateway_demo_repo),
                    "base_ref": "main",
                    "head_ref": "feat/token-prefix",
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": True,
                },
            )
            assert resp.status_code == 202
            review_id = resp.json()["review_id"]

            # Stream stops cleanly at hitl_required
            sse1 = await client.get(f"/api/v1/reviews/{review_id}/stream")
            events1 = _parse_sse(sse1.text)
            assert any(e["event"] == "hitl_required" for e in events1)

            state_resp = await client.get(f"/api/v1/reviews/{review_id}")
            state_body = state_resp.json()
            assert state_body["status"] == "interrupted"
            assert state_body["interrupt_payload"] is not None
            top_findings = state_body["interrupt_payload"]["top_findings"]
            assert len(top_findings) >= 1
            fp_id = top_findings[0]["id"]

            # Report endpoint returns 409 while suspended
            not_ready = await client.get(f"/api/v1/reviews/{review_id}/report")
            assert not_ready.status_code == 409

            # Submit HITL approval + dismiss finding as false positive
            last_seq = events1[-1]["id"]
            resume_resp = await client.post(
                f"/api/v1/reviews/{review_id}/decision",
                json={
                    "action": "approve",
                    "reviewer": "sec-lead",
                    "comment": "Intentional v2 token prefix migration.",
                    "false_positive_finding_ids": [fp_id],
                },
            )
            assert resume_resp.status_code == 202

            # Stream remaining events after resume using Last-Event-ID
            sse2 = await client.get(
                f"/api/v1/reviews/{review_id}/stream",
                headers={"Last-Event-ID": str(last_seq)},
            )
            events2 = _parse_sse(sse2.text)
            assert any(e["event"] == "hitl_resumed" for e in events2)
            assert any(e["event"] == "review_completed" for e in events2)

            final_report = await client.get(f"/api/v1/reviews/{review_id}/report")
            assert final_report.status_code == 200
            report_json = final_report.json()
            assert report_json["human_decision"]["reviewer"] == "sec-lead"
            # Dismissed finding is immediately removed from current run's report
            assert not any(f["id"] == fp_id for f in report_json["findings"])
            assert report_json["suppressed_findings_count"] >= 1

            # Verify false-positive feedback was written to long-term memory with symbol precision
            hits = memory_store.recall(
                state_body["repo_full_name"],
                "src/shop/auth.py verify_token breaking_change",
                top_k=5,
                min_similarity=0.1,
            )
            assert len(hits) >= 1
            assert hits[0].entry.symbol_name == "verify_token"
    finally:
        await app.state.gateway_service.shutdown()


async def test_memory_routes_and_gateway_error_responses() -> None:
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Error responses: 404 & 422
            assert (await client.get("/api/v1/reviews/missing-id")).status_code == 404
            assert (await client.get("/api/v1/reviews/missing-id/stream")).status_code == 404
            assert (
                await client.post("/api/v1/reviews", json={"source": "local_git"})
            ).status_code == 422
            assert (
                await client.post(
                    "/api/v1/reviews",
                    json={"source": "local_git", "repo_path": "/nonexistent/repo/path/xyz"},
                )
            ).status_code == 422

            # 2. Memory create -> recall -> soft delete
            created = await client.post(
                "/api/v1/memories",
                json={
                    "repo_full_name": "acme/payments",
                    "memory_kind": "coding_standard",
                    "file_pattern": "src/payments/*.py",
                    "category": "security",
                    "content": "Always validate webhook HMAC signature with hmac.compare_digest.",
                    "source_reviewer": "staff-sec",
                },
            )
            assert created.status_code == 201
            mem_id = created.json()["id"]

            recalled = await client.post(
                "/api/v1/memories/recall",
                json={
                    "repo_full_name": "acme/payments",
                    "query_text": "src/payments/webhook.py HMAC signature security",
                    "top_k": 5,
                },
            )
            assert recalled.status_code == 200
            assert recalled.json()["total"] == 1
            assert recalled.json()["hits"][0]["entry"]["id"] == mem_id

            deleted = await client.delete(f"/api/v1/memories/{mem_id}")
            assert deleted.status_code == 200
            assert deleted.json()["deactivated"] is True

            # Deleting again returns 404
            deleted_again = await client.delete(f"/api/v1/memories/{mem_id}")
            assert deleted_again.status_code == 404
    finally:
        await app.state.gateway_service.shutdown()


@pytest.mark.integration
def test_live_redis_cache_and_lua_distributed_lock() -> None:
    """Live Redis test: report cache, Lua lock, shared task store, Streams & sliding rate limit."""
    cache = RedisReviewCache()
    assert cache.ping() is True

    nonce = uuid.uuid4().hex[:10]
    cache_key = build_review_cache_key(f"test/{nonce}", "base1", "head1", {"sandbox": False})
    lock_key = build_review_lock_key(f"test/{nonce}", "base1", "head1", {"sandbox": False})
    review_id = f"rev-live-{nonce}"
    rl_client = f"client-{nonce}"

    try:
        # 1. Report round-trip in live Redis
        sample_report = ReviewReport(
            repo_full_name=f"test/{nonce}",
            pr_title="Live Redis test PR",
            base_ref="main",
            head_ref="feat/live-redis",
            base_sha="base1",
            head_sha="head1",
            overall_risk="low",
            sandbox_status="skipped",
            llm_mode="heuristic_fallback",
            executive_summary="Verified live Redis serialization.",
        )
        cache.set_cached_report(cache_key, sample_report, ttl_sec=60)
        loaded = cache.get_cached_report(cache_key)
        assert loaded is not None
        assert loaded.pr_title == "Live Redis test PR"
        assert loaded.overall_risk == "low"

        # 2. Atomic SET NX EX + Lua compare-and-delete owner verification
        assert cache.acquire_task_lock(lock_key, "owner-A", ttl_sec=30) is True
        assert cache.acquire_task_lock(lock_key, "owner-B", ttl_sec=30) is False
        assert cache.get_lock_owner(lock_key) == "owner-A"
        assert cache.release_task_lock(lock_key, "owner-B") is False
        assert cache.release_task_lock(lock_key, "owner-A") is True
        assert cache.get_lock_owner(lock_key) is None

        # 3. Shared cross-worker task metadata + ZSET index
        task_payload = json.dumps({"review_id": review_id, "status": "running"})
        cache.save_task_record(review_id, task_payload, ttl_sec=60)
        assert cache.load_task_record(review_id) == task_payload
        assert task_payload in cache.list_task_records(limit=20)

        # 4. Real Redis Streams (INCR seq + XADD + XRANGE + XREAD)
        s1 = cache.next_stream_seq(review_id, ttl_sec=60)
        s2 = cache.next_stream_seq(review_id, ttl_sec=60)
        assert (s1, s2) == (1, 2)
        sid1 = cache.append_stream_event(
            review_id,
            seq=s1,
            event="review_started",
            timestamp="2026-12-28T00:00:00+00:00",
            data={"step": 1},
            ttl_sec=60,
        )
        cache.append_stream_event(
            review_id,
            seq=s2,
            event="review_completed",
            timestamp="2026-12-28T00:00:01+00:00",
            data={"step": 2},
            ttl_sec=60,
        )
        all_events = cache.read_stream_events(review_id, after_seq=0, block_ms=0)
        assert [e.event for e in all_events] == ["review_started", "review_completed"]
        delta_events = cache.read_stream_events(
            review_id,
            after_stream_id=sid1,
            after_seq=1,
            block_ms=0,
        )
        assert [e.event for e in delta_events] == ["review_completed"]

        # 5. Real Redis Lua sliding-window rate limiter
        r1 = cache.check_rate_limit("live_test", rl_client, limit=2, window_sec=30)
        r2 = cache.check_rate_limit("live_test", rl_client, limit=2, window_sec=30)
        r3 = cache.check_rate_limit("live_test", rl_client, limit=2, window_sec=30)
        assert r1.allowed is True and r1.remaining == 1
        assert r2.allowed is True and r2.remaining == 0
        assert r3.allowed is False and r3.retry_after_sec >= 1
    finally:
        cache.delete_cached_report(cache_key)
        cache.release_task_lock(lock_key, "owner-A")
        cache.delete_task_record(review_id)
        cache.delete_stream(review_id)
        cache._client.delete(f"pr_sentinel:ratelimit:live_test:{rl_client}")
        cache.close()


async def test_multi_worker_cross_instance_sse_and_restart_resilience(
    gateway_demo_repo: Path,
) -> None:
    """Worker A runs review; independent Worker B streams SSE & serves report from shared store."""
    shared_cache = InMemoryReviewCache()
    shared_memory = InMemoryRepoMemoryStore()
    shared_saver = MemorySaver()

    app_worker_a = create_app(
        cache=shared_cache,
        memory_store=shared_memory,
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=shared_saver,
    )
    app_worker_b = create_app(
        cache=shared_cache,
        memory_store=shared_memory,
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=shared_saver,
    )
    try:
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_worker_a),
                base_url="http://worker-a",
            ) as client_a,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_worker_b),
                base_url="http://worker-b",
            ) as client_b,
        ):
            # Submit to Worker A
            resp = await client_a.post(
                "/api/v1/reviews",
                json={
                    "source": "local_git",
                    "repo_path": str(gateway_demo_repo),
                    "base_ref": "main",
                    "head_ref": "feat/token-prefix",
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": False,
                },
            )
            assert resp.status_code == 202
            review_id = resp.json()["review_id"]

            # Subscribe to live SSE stream on completely separate Worker B!
            sse_resp = await client_b.get(f"/api/v1/reviews/{review_id}/stream")
            assert sse_resp.status_code == 200
            events = _parse_sse(sse_resp.text)
            event_names = [e["event"] for e in events]
            assert "node_completed" in event_names
            assert "review_completed" in event_names

            # Worker B reads task status, list, and report with zero local state from Worker A
            task_b = await client_b.get(f"/api/v1/reviews/{review_id}")
            assert task_b.status_code == 200
            assert task_b.json()["status"] == "completed"

            list_b = await client_b.get("/api/v1/reviews")
            assert list_b.status_code == 200
            assert any(item["review_id"] == review_id for item in list_b.json()["items"])

            report_b = await client_b.get(f"/api/v1/reviews/{review_id}/report")
            assert report_b.status_code == 200
            assert report_b.json()["overall_risk"] in {"high", "critical", "medium", "low"}
    finally:
        await app_worker_a.state.gateway_service.shutdown()
        await app_worker_b.state.gateway_service.shutdown()


async def test_api_key_auth_and_sliding_window_rate_limit(
    gateway_demo_repo: Path,
) -> None:
    """Verify constant-time API key auth (headers + SSE query param) and 429 rate limiting."""
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        api_auth_key="sentinel-secret-key",
        rate_limit_requests=2,
        rate_limit_window_sec=60,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # 1. /health stays open for infrastructure probes
            assert (await client.get("/health")).status_code == 200

            # 2. Unauthenticated or wrong key -> 401
            assert (await client.get("/api/v1/reviews")).status_code == 401
            assert (
                await client.get("/api/v1/reviews", headers={"X-API-Key": "wrong"})
            ).status_code == 401

            # 3. X-API-Key and Bearer auth succeed
            assert (
                await client.get("/api/v1/reviews", headers={"X-API-Key": "sentinel-secret-key"})
            ).status_code == 200
            assert (
                await client.get(
                    "/api/v1/reviews",
                    headers={"Authorization": "Bearer sentinel-secret-key"},
                )
            ).status_code == 200

            req_body = {
                "source": "local_git",
                "repo_path": str(gateway_demo_repo),
                "base_ref": "main",
                "head_ref": "feat/token-prefix",
                "use_llm": False,
                "enable_sandbox": False,
                "enable_hitl": False,
            }
            headers = {"X-API-Key": "sentinel-secret-key"}
            r1 = await client.post("/api/v1/reviews", json=req_body, headers=headers)
            assert r1.status_code == 202
            assert r1.headers["X-RateLimit-Remaining"] == "1"
            review_id = r1.json()["review_id"]

            # 4. SSE endpoint supports `?api_key=...` for browser EventSource compatibility
            sse_ok = await client.get(
                f"/api/v1/reviews/{review_id}/stream",
                params={"api_key": "sentinel-secret-key"},
            )
            assert sse_ok.status_code == 200
            assert any(e["event"] == "review_completed" for e in _parse_sse(sse_ok.text))

            # 5. 2nd submission succeeds (cache hit), 3rd trips sliding-window 429 + Retry-After
            r2 = await client.post("/api/v1/reviews", json=req_body, headers=headers)
            assert r2.status_code == 200
            assert r2.headers["X-RateLimit-Remaining"] == "0"

            r3 = await client.post("/api/v1/reviews", json=req_body, headers=headers)
            assert r3.status_code == 429
            assert int(r3.headers["Retry-After"]) >= 1
    finally:
        await app.state.gateway_service.shutdown()


async def test_warm_mcp_pool_reused_across_consecutive_reviews_and_clean_shutdown(
    gateway_demo_repo: Path,
) -> None:
    """Gateway reuses one warm MCPClientManager across reviews and exits cleanly on shutdown."""
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        serve_frontend=False,
    )
    svc = app.state.gateway_service
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            req_body = {
                "source": "local_git",
                "repo_path": str(gateway_demo_repo),
                "base_ref": "main",
                "head_ref": "feat/token-prefix",
                "use_llm": False,
                "enable_sandbox": False,
                "enable_hitl": False,
                "bypass_cache": True,
            }
            r1 = await client.post("/api/v1/reviews", json=req_body)
            assert r1.status_code == 202
            id1 = r1.json()["review_id"]
            await client.get(f"/api/v1/reviews/{id1}/stream")
            first_mcp = svc._warm_mcp
            assert first_mcp is not None

            # Second uncached review reuses the exact same warm MCPClientManager instance
            r2 = await client.post("/api/v1/reviews", json=req_body)
            assert r2.status_code == 202
            id2 = r2.json()["review_id"]
            await client.get(f"/api/v1/reviews/{id2}/stream")
            assert svc._warm_mcp is first_mcp
    finally:
        await svc.shutdown()
        assert svc._warm_mcp is None
        assert svc._pool_owner_task is None


async def test_github_webhook_hmac_verification_ping_filter_and_dispatch(
    gateway_demo_repo: Path,
) -> None:
    """Verify HMAC-SHA256 signature verification, ping, action/draft filters, and PR dispatch."""
    secret = "whsec_pr_sentinel_test"
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        github_webhook_secret=secret,
        serve_frontend=False,
    )

    def _sign(raw_bytes: bytes) -> str:
        return "sha256=" + hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # 1. Missing or invalid HMAC signature -> 401
            bad_body = json.dumps({"zen": "test"}).encode("utf-8")
            assert (
                await client.post(
                    "/api/v1/webhooks/github",
                    content=bad_body,
                    headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": "sha256=deadbeef"},
                )
            ).status_code == 401

            # 2. Valid HMAC ping -> 200 pong
            ping_resp = await client.post(
                "/api/v1/webhooks/github",
                content=bad_body,
                headers={"X-GitHub-Event": "ping", "X-Hub-Signature-256": _sign(bad_body)},
            )
            assert ping_resp.status_code == 200
            assert ping_resp.json()["status"] == "pong"

            # 3. Draft or closed PR -> 200 ignored
            draft_body = json.dumps(
                {
                    "action": "opened",
                    "pull_request": {"draft": True, "html_url": "https://github.com/a/b/pull/1"},
                }
            ).encode("utf-8")
            draft_resp = await client.post(
                "/api/v1/webhooks/github",
                content=draft_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": _sign(draft_body),
                },
            )
            assert draft_resp.status_code == 200
            assert draft_resp.json()["status"] == "ignored"

            # 4. Actionable opened PR -> 202 accepted and completes end-to-end
            pr_body = json.dumps(
                {
                    "action": "opened",
                    "local_repo_path": str(gateway_demo_repo),
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": False,
                    "pull_request": {
                        "draft": False,
                        "html_url": "https://github.com/acme/shop/pull/42",
                        "base": {"ref": "main"},
                        "head": {"ref": "feat/token-prefix"},
                    },
                }
            ).encode("utf-8")
            ok_resp = await client.post(
                "/api/v1/webhooks/github",
                content=pr_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": _sign(pr_body),
                },
            )
            assert ok_resp.status_code == 202
            body = ok_resp.json()
            assert body["status"] == "accepted"
            rid = body["review"]["review_id"]
            sse = await client.get(f"/api/v1/reviews/{rid}/stream")
            assert "review_completed" in sse.text
    finally:
        await app.state.gateway_service.shutdown()


async def test_single_process_spa_hosting_serves_index_and_api_routes(tmp_path: Path) -> None:
    """When frontend_dist_dir contains index.html & assets, FastAPI serves SPA and API together."""
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><div id='root'>PR-Sentinel</div>")
    (assets_dir / "bundle.js").write_text("console.log('ok');")

    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        serve_frontend=True,
        frontend_dist_dir=dist_dir,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            root_resp = await client.get("/")
            assert root_resp.status_code == 200
            assert "PR-Sentinel" in root_resp.text

            asset_resp = await client.get("/assets/bundle.js")
            assert asset_resp.status_code == 200
            assert "console.log('ok')" in asset_resp.text

            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
    finally:
        await app.state.gateway_service.shutdown()


async def test_github_webhook_hitl_and_resume_lifecycle_writeback(
    gateway_demo_repo: Path,
) -> None:
    """Webhook -> HITL pause -> human resume triggers pending, HITL card, and final writeback."""
    from pr_sentinel.agent.state import HITLInterruptPayload
    from pr_sentinel.integrations.github_publisher import (
        GitHubPRTarget,
        GitHubWritebackResult,
    )

    recorded_calls: list[tuple[str, GitHubPRTarget, str | None]] = []

    class _RecordingPublisher:
        def publish_pending(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            recorded_calls.append(("pending", target, target_url))
            return GitHubWritebackResult(
                published=True,
                stage="queued",
                comment_action="skipped",
                commit_status="pending",
                status_updated=True,
            )

        def publish_hitl_interrupt(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            interrupt_payload: HITLInterruptPayload,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            recorded_calls.append(("interrupted", target, target_url))
            return GitHubWritebackResult(
                published=True,
                stage="interrupted",
                comment_action="created",
                comment_id=501,
                commit_status="pending",
                status_updated=True,
            )

        def publish_report(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            report: ReviewReport,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            recorded_calls.append(("completed", target, target_url))
            return GitHubWritebackResult(
                published=True,
                stage="completed",
                comment_action="updated",
                comment_id=501,
                commit_status="success",
                status_updated=True,
            )

        def publish_failure(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            error_message: str,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            recorded_calls.append(("failed", target, target_url))
            return GitHubWritebackResult(
                published=True,
                stage="failed",
                comment_action="updated",
                comment_id=501,
                commit_status="error",
                status_updated=True,
            )

    secret = "whsec_hitl_writeback"
    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        github_webhook_secret=secret,
        github_publisher=_RecordingPublisher(),
        github_writeback_enabled=True,
        public_web_url="https://sentinel.example.com",
        serve_frontend=False,
    )

    def _sign(raw_bytes: bytes) -> str:
        return "sha256=" + hmac.new(secret.encode("utf-8"), raw_bytes, hashlib.sha256).hexdigest()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            pr_body = json.dumps(
                {
                    "action": "opened",
                    "local_repo_path": str(gateway_demo_repo),
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": True,
                    "repository": {"full_name": "acme/shop"},
                    "pull_request": {
                        "number": 88,
                        "draft": False,
                        "html_url": "https://github.com/acme/shop/pull/88",
                        "base": {"ref": "main"},
                        "head": {"ref": "feat/token-prefix", "sha": "deadbeef88"},
                    },
                }
            ).encode("utf-8")
            resp = await client.post(
                "/api/v1/webhooks/github",
                content=pr_body,
                headers={
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": _sign(pr_body),
                },
            )
            assert resp.status_code == 202
            rid = resp.json()["review"]["review_id"]

            # 1. Stream until HITL interrupt: writeback already ran BEFORE hitl_required
            sse_hitl = await client.get(f"/api/v1/reviews/{rid}/stream")
            ev_names = [e["event"] for e in _parse_sse(sse_hitl.text)]
            assert "github_writeback_succeeded" in ev_names
            assert "hitl_required" in ev_names

            task_paused = (await client.get(f"/api/v1/reviews/{rid}")).json()
            assert task_paused["status"] == "interrupted"
            assert task_paused["github_writeback"]["comment_action"] == "created"
            assert task_paused["github_writeback"]["stage"] == "interrupted"

            # 2. Submit HITL approval and stream to completion
            resume_resp = await client.post(
                f"/api/v1/reviews/{rid}/decision",
                json={"action": "approve", "reviewer": "tech-lead", "comment": "Ship with guard"},
            )
            assert resume_resp.status_code == 202
            sse_done = await client.get(f"/api/v1/reviews/{rid}/stream")
            assert "review_completed" in sse_done.text

            task_done = (await client.get(f"/api/v1/reviews/{rid}")).json()
            assert task_done["status"] == "completed"
            assert task_done["github_writeback"]["stage"] == "completed"
            assert task_done["github_writeback"]["comment_action"] == "updated"

            stages = [stage for stage, _, _ in recorded_calls]
            assert stages == ["pending", "interrupted", "completed"]
            for _, target, url in recorded_calls:
                assert target.owner == "acme"
                assert target.repo == "shop"
                assert target.pr_number == 88
                assert target.head_sha == "deadbeef88"
                assert url == f"https://sentinel.example.com/?review_id={rid}"
    finally:
        await app.state.gateway_service.shutdown()


async def test_github_writeback_failure_does_not_fail_review_task(
    gateway_demo_repo: Path,
) -> None:
    """A failing GitHub publisher emits `github_writeback_failed` but keeps task `completed`."""
    from pr_sentinel.agent.state import HITLInterruptPayload
    from pr_sentinel.integrations.github_publisher import (
        GitHubPRTarget,
        GitHubWritebackResult,
    )

    class _ExplodingPublisher:
        def publish_pending(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            raise RuntimeError("simulated 403 forbidden")

        def publish_hitl_interrupt(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            interrupt_payload: HITLInterruptPayload,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            raise RuntimeError("simulated 403 forbidden")

        def publish_report(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            report: ReviewReport,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            raise RuntimeError("simulated 403 forbidden")

        def publish_failure(
            self,
            target: GitHubPRTarget,
            *,
            review_id: str,
            error_message: str,
            target_url: str | None = None,
        ) -> GitHubWritebackResult:
            raise RuntimeError("simulated 403 forbidden")

    app = create_app(
        cache=InMemoryReviewCache(),
        memory_store=InMemoryRepoMemoryStore(),
        observability_backend=NoOpObservabilityBackend(),
        checkpointer=MemorySaver(),
        github_publisher=_ExplodingPublisher(),
        github_writeback_enabled=True,
        serve_frontend=False,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            r = await client.post(
                "/api/v1/reviews",
                json={
                    "source": "local_git",
                    "repo_path": str(gateway_demo_repo),
                    "base_ref": "main",
                    "head_ref": "feat/token-prefix",
                    "use_llm": False,
                    "enable_sandbox": False,
                    "enable_hitl": False,
                    "github_repo_full_name": "acme/shop",
                    "github_pr_number": 99,
                    "github_head_sha": "cafebabe99",
                },
            )
            assert r.status_code == 202
            rid = r.json()["review_id"]

            sse = await client.get(f"/api/v1/reviews/{rid}/stream")
            ev_names = [e["event"] for e in _parse_sse(sse.text)]
            assert "github_writeback_failed" in ev_names
            assert "review_completed" in ev_names

            task = (await client.get(f"/api/v1/reviews/{rid}")).json()
            assert task["status"] == "completed"
            assert task["github_writeback"]["published"] is False
            assert "403" in task["github_writeback"]["error"]

            report_resp = await client.get(f"/api/v1/reviews/{rid}/report")
            assert report_resp.status_code == 200
    finally:
        await app.state.gateway_service.shutdown()


# Keep asyncio imported for pytest-asyncio compatibility checks if extended
_ = asyncio
