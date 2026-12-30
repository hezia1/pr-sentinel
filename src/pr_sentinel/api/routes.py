"""FastAPI REST & SSE route definitions with optional API Key auth & sliding-window rate limit."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from pr_sentinel.agent.state import ReviewReport
from pr_sentinel.api.schemas import (
    CreateReviewRequest,
    GitHubWebhookResponse,
    HealthResponse,
    HITLDecisionRequest,
    MemoryCreateRequest,
    MemoryDeleteResponse,
    MemoryEntry,
    MemoryRecallRequest,
    MemoryRecallResponse,
    ReviewHistoryResponse,
    ReviewListResponse,
    ReviewTaskResponse,
)
from pr_sentinel.api.service import (
    ReviewConflictError,
    ReviewGatewayService,
    ReviewNotFoundError,
)

router = APIRouter()


def get_gateway_service(request: Request) -> ReviewGatewayService:
    """Resolve the `ReviewGatewayService` singleton attached to `app.state`."""
    svc = getattr(request.app.state, "gateway_service", None)
    if not isinstance(svc, ReviewGatewayService):
        raise RuntimeError("ReviewGatewayService is not initialized on FastAPI app.state.")
    return svc


GatewayDep = Annotated[ReviewGatewayService, Depends(get_gateway_service)]


def _extract_candidate_api_key(
    request: Request,
    x_api_key: str | None,
    authorization: str | None,
    query_api_key: str | None,
) -> str:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if query_api_key and query_api_key.strip():
        return query_api_key.strip()
    _ = request
    return ""


async def verify_api_key(
    request: Request,
    svc: GatewayDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    api_key: Annotated[str | None, Query(alias="api_key")] = None,
) -> str:
    """Enforce constant-time API Key check when `API_AUTH_KEY` is configured; open otherwise.

    Supports `X-API-Key`, `Authorization: Bearer <key>`, and `?api_key=<key>` (needed for browser
    `EventSource` SSE connections that cannot send custom HTTP headers).
    """
    expected = svc.api_auth_key
    if not expected:
        return "anonymous"

    candidate = _extract_candidate_api_key(request, x_api_key, authorization, api_key)
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:12]


AuthDep = Annotated[str, Depends(verify_api_key)]


async def enforce_submit_rate_limit(
    request: Request,
    response: Response,
    svc: GatewayDep,
    auth_subject: AuthDep,
) -> None:
    """Apply Redis sliding-window rate limiting to expensive PR review submissions."""
    if auth_subject != "anonymous":
        client_id = f"key:{auth_subject}"
    else:
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        client_host = request.client.host if request.client is not None else "unknown"
        client_id = f"ip:{forwarded or client_host}"

    decision = await svc.check_rate_limit("submit_review", client_id)
    response.headers["X-RateLimit-Limit"] = str(decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Rate limit exceeded ({decision.limit} review submissions per window). "
                f"Retry after {decision.retry_after_sec}s."
            ),
            headers={
                "Retry-After": str(decision.retry_after_sec),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )


RateLimitDep = Annotated[None, Depends(enforce_submit_rate_limit)]


def _format_sse_frame(event_id: int, event_name: str, data: dict[str, object]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"id: {event_id}\nevent: {event_name}\ndata: {payload}\n\n"


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(svc: GatewayDep) -> HealthResponse:
    return svc.health()


@router.post(
    "/api/v1/reviews",
    response_model=ReviewTaskResponse,
    tags=["reviews"],
)
async def submit_review(
    payload: CreateReviewRequest,
    response: Response,
    svc: GatewayDep,
    _rate_limit: RateLimitDep,
) -> ReviewTaskResponse:
    try:
        task_resp = await svc.submit_review(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ReviewConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    response.status_code = (
        status.HTTP_200_OK
        if (task_resp.cache_hit or task_resp.deduplicated)
        else status.HTTP_202_ACCEPTED
    )
    return task_resp


@router.get(
    "/api/v1/reviews",
    response_model=ReviewListResponse,
    tags=["reviews"],
)
async def list_reviews(
    svc: GatewayDep,
    _auth: AuthDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ReviewListResponse:
    items = await svc.list_reviews(limit=limit)
    return ReviewListResponse(total=len(items), items=items)


@router.get(
    "/api/v1/reviews/{review_id}",
    response_model=ReviewTaskResponse,
    tags=["reviews"],
)
async def get_review(
    review_id: str,
    svc: GatewayDep,
    _auth: AuthDep,
) -> ReviewTaskResponse:
    try:
        return await svc.get_review(review_id)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/api/v1/reviews/{review_id}/report",
    response_model=ReviewReport,
    tags=["reviews"],
)
async def get_review_report(
    review_id: str,
    svc: GatewayDep,
    _auth: AuthDep,
) -> ReviewReport:
    try:
        return await svc.get_report(review_id)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ReviewConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get(
    "/api/v1/reviews/{review_id}/history",
    response_model=ReviewHistoryResponse,
    tags=["reviews"],
)
async def get_review_history_route(
    review_id: str,
    svc: GatewayDep,
    _auth: AuthDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ReviewHistoryResponse:
    try:
        snapshots = await svc.get_history(review_id, limit=limit)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ReviewHistoryResponse(review_id=review_id, snapshots=snapshots)


@router.get(
    "/api/v1/reviews/{review_id}/stream",
    tags=["reviews"],
)
async def stream_review_events(
    review_id: str,
    svc: GatewayDep,
    _auth: AuthDep,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    # Verify existence before starting HTTP 200 SSE stream
    try:
        await svc.get_review(review_id)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    resume_seq = after_seq
    if last_event_id and last_event_id.strip().isdigit():
        resume_seq = max(resume_seq, int(last_event_id.strip()))

    async def _event_generator() -> AsyncIterator[str]:
        async for record in svc.subscribe_events(review_id, last_event_id=resume_seq):
            if record is None:
                yield ": heartbeat\n\n"
                continue
            yield _format_sse_frame(record.seq, record.event, record.data)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/api/v1/reviews/{review_id}/decision",
    response_model=ReviewTaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["reviews"],
)
async def submit_hitl_decision(
    review_id: str,
    payload: HITLDecisionRequest,
    svc: GatewayDep,
    _auth: AuthDep,
) -> ReviewTaskResponse:
    try:
        return await svc.submit_hitl_decision(review_id, payload)
    except ReviewNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ReviewConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/api/v1/memories",
    response_model=MemoryEntry,
    status_code=status.HTTP_201_CREATED,
    tags=["memories"],
)
async def create_memory(
    payload: MemoryCreateRequest,
    svc: GatewayDep,
    _auth: AuthDep,
) -> MemoryEntry:
    return await svc.create_memory(payload)


@router.post(
    "/api/v1/memories/recall",
    response_model=MemoryRecallResponse,
    tags=["memories"],
)
async def recall_memories(
    payload: MemoryRecallRequest,
    svc: GatewayDep,
    _auth: AuthDep,
) -> MemoryRecallResponse:
    hits = await svc.recall_memories(payload)
    return MemoryRecallResponse(
        repo_full_name=payload.repo_full_name,
        total=len(hits),
        hits=hits,
    )


@router.delete(
    "/api/v1/memories/{memory_id}",
    response_model=MemoryDeleteResponse,
    tags=["memories"],
)
async def deactivate_memory(
    memory_id: str,
    svc: GatewayDep,
    _auth: AuthDep,
) -> MemoryDeleteResponse:
    deactivated = await svc.deactivate_memory(memory_id)
    if not deactivated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active memory '{memory_id}' not found.",
        )
    return MemoryDeleteResponse(memory_id=memory_id, deactivated=True)


_ACTIONABLE_PR_WEBHOOK_ACTIONS = frozenset({"opened", "synchronize", "reopened"})


@router.post(
    "/api/v1/webhooks/github",
    response_model=GitHubWebhookResponse,
    tags=["webhooks"],
)
async def github_webhook(
    request: Request,
    response: Response,
    svc: GatewayDep,
    x_github_event: Annotated[str | None, Header(alias="X-GitHub-Event")] = None,
    x_hub_signature_256: Annotated[str | None, Header(alias="X-Hub-Signature-256")] = None,
) -> GitHubWebhookResponse:
    """Receive GitHub `pull_request` webhooks with HMAC-SHA256 verification and idempotency."""
    raw_body = await request.body()

    webhook_secret = svc.github_webhook_secret
    if webhook_secret:
        sig_header = (x_hub_signature_256 or "").strip()
        expected_sig = (
            "sha256="
            + hmac.new(
                webhook_secret.encode("utf-8"),
                raw_body,
                hashlib.sha256,
            ).hexdigest()
        )
        if not sig_header.startswith("sha256=") or not hmac.compare_digest(
            sig_header, expected_sig
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid GitHub webhook signature.",
            )

    try:
        payload_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON webhook payload: {exc}",
        ) from exc

    if not isinstance(payload_obj, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Webhook payload must be a JSON object.",
        )

    gh_event = (x_github_event or "").strip().lower()
    if gh_event == "ping":
        return GitHubWebhookResponse(
            status="pong",
            event="ping",
            reason="GitHub webhook verified.",
        )

    if gh_event != "pull_request":
        return GitHubWebhookResponse(
            status="ignored",
            event=gh_event or "unknown",
            reason="Unsupported GitHub event.",
        )

    action = str(payload_obj.get("action") or "").strip().lower()
    pr_obj = payload_obj.get("pull_request")
    if not isinstance(pr_obj, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Missing 'pull_request' object in webhook payload.",
        )

    if action not in _ACTIONABLE_PR_WEBHOOK_ACTIONS:
        return GitHubWebhookResponse(
            status="ignored",
            event="pull_request",
            action=action,
            reason=f"Ignored pull_request action '{action}'.",
        )

    if bool(pr_obj.get("draft")):
        return GitHubWebhookResponse(
            status="ignored",
            event="pull_request",
            action=action,
            reason="Skipped draft pull request.",
        )

    raw_repo = payload_obj.get("repository")
    repo_info: dict[str, object] = raw_repo if isinstance(raw_repo, dict) else {}
    raw_base = pr_obj.get("base")
    raw_head = pr_obj.get("head")
    base_info: dict[str, object] = raw_base if isinstance(raw_base, dict) else {}
    head_info: dict[str, object] = raw_head if isinstance(raw_head, dict) else {}

    raw_pr_number = pr_obj.get("number")
    pr_number: int | None = (
        int(raw_pr_number)
        if isinstance(raw_pr_number, int) and not isinstance(raw_pr_number, bool)
        and raw_pr_number >= 1
        else None
    )
    repo_full_name_str = str(repo_info.get("full_name") or "").strip() or None
    head_sha_str = str(head_info.get("sha") or "").strip() or None
    raw_publish = payload_obj.get("publish_to_github")
    publish_override: bool | None = raw_publish if isinstance(raw_publish, bool) else None

    local_repo_override = payload_obj.get("local_repo_path")
    if isinstance(local_repo_override, str) and local_repo_override.strip():
        review_req = CreateReviewRequest(
            source="local_git",
            repo_path=local_repo_override.strip(),
            base_ref=str(base_info.get("ref") or "main"),
            head_ref=str(head_info.get("ref") or "HEAD"),
            use_llm=bool(payload_obj.get("use_llm", True)),
            enable_sandbox=bool(payload_obj.get("enable_sandbox", True)),
            enable_hitl=bool(payload_obj.get("enable_hitl", True)),
            publish_to_github=publish_override,
            github_repo_full_name=repo_full_name_str,
            github_pr_number=pr_number,
            github_head_sha=head_sha_str,
        )
    else:
        pr_url = str(pr_obj.get("html_url") or "").strip()
        if not pr_url:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Missing 'pull_request.html_url' in webhook payload.",
            )
        review_req = CreateReviewRequest(
            source="github",
            pr_url=pr_url,
            checkout_repo=True,
            use_llm=bool(payload_obj.get("use_llm", True)),
            enable_sandbox=bool(payload_obj.get("enable_sandbox", True)),
            enable_hitl=bool(payload_obj.get("enable_hitl", True)),
            publish_to_github=publish_override,
            github_repo_full_name=repo_full_name_str,
            github_pr_number=pr_number,
            github_head_sha=head_sha_str,
        )

    try:
        task_resp = await svc.submit_review(review_req)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ReviewConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    response.status_code = (
        status.HTTP_200_OK
        if (task_resp.cache_hit or task_resp.deduplicated)
        else status.HTTP_202_ACCEPTED
    )
    return GitHubWebhookResponse(
        status="accepted",
        event="pull_request",
        action=action,
        reason="Review dispatched via GitHub webhook.",
        review=task_resp,
    )
