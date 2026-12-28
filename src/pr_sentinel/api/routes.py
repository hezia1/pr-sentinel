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
