"""FastAPI REST & SSE route definitions for PR-Sentinel (M12)."""

from __future__ import annotations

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
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ReviewListResponse:
    items = svc.list_reviews(limit=limit)
    return ReviewListResponse(total=len(items), items=items)


@router.get(
    "/api/v1/reviews/{review_id}",
    response_model=ReviewTaskResponse,
    tags=["reviews"],
)
async def get_review(
    review_id: str,
    svc: GatewayDep,
) -> ReviewTaskResponse:
    try:
        return svc.get_review(review_id)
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
) -> ReviewReport:
    try:
        return svc.get_report(review_id)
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
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    after_seq: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    # Verify existence before starting HTTP 200 SSE stream
    try:
        svc.get_review(review_id)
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
) -> MemoryDeleteResponse:
    deactivated = await svc.deactivate_memory(memory_id)
    if not deactivated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active memory '{memory_id}' not found.",
        )
    return MemoryDeleteResponse(memory_id=memory_id, deactivated=True)
