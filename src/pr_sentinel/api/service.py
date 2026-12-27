"""Async review orchestrator with Redis cache/locks, SSE fan-out, HITL & memory ops (M12)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

from pr_sentinel.agent.checkpointer import CheckpointerBackend
from pr_sentinel.agent.graph import get_review_history, resume_pr_review, start_pr_review
from pr_sentinel.agent.mcp_client import MCPClientManager, MCPServerConfig
from pr_sentinel.agent.state import (
    CheckpointSnapshotSummary,
    HITLInterruptPayload,
    HumanDecision,
    ReviewReport,
    ReviewRunResult,
)
from pr_sentinel.api.schemas import (
    CreateReviewRequest,
    HealthResponse,
    HITLDecisionRequest,
    MemoryCreateRequest,
    MemoryRecallRequest,
    ReviewTaskResponse,
    ReviewTaskStatus,
    SSEEventRecord,
)
from pr_sentinel.config import Settings, get_settings
from pr_sentinel.infra.redis_cache import (
    DEFAULT_CACHE_TTL_SEC,
    DEFAULT_LOCK_TTL_SEC,
    ReviewCacheBackend,
    build_review_cache,
    build_review_cache_key,
    build_review_lock_key,
)
from pr_sentinel.ingestion.github_loader import GitHubPRLoader
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.ingestion.models import PRDiffBundle
from pr_sentinel.llm.client import LLMClient
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import (
    MemoryEntry,
    MemoryRecallHit,
    PostgresRepoMemoryStore,
    RepoMemoryStore,
)

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES: frozenset[ReviewTaskStatus] = frozenset({"completed", "failed"})
_STREAM_STOP_STATUSES: frozenset[ReviewTaskStatus] = frozenset(
    {"interrupted", "completed", "failed"}
)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class ReviewNotFoundError(KeyError):
    """Raised when a requested `review_id` does not exist."""


class ReviewConflictError(RuntimeError):
    """Raised when an operation conflicts with the current review task state."""


@dataclass
class _ReviewTaskEntry:
    review_id: str
    repo_full_name: str
    pr_title: str
    base_sha: str
    head_sha: str
    cache_key: str
    lock_key: str
    status: ReviewTaskStatus
    created_at: str
    updated_at: str
    use_llm: bool = True
    cache_hit: bool = False
    deduplicated: bool = False
    checkpoint_id: str | None = None
    interrupt_payload: HITLInterruptPayload | None = None
    report: ReviewReport | None = None
    error: str | None = None
    events: list[SSEEventRecord] = field(default_factory=list)
    subscribers: set[asyncio.Queue[SSEEventRecord | None]] = field(default_factory=set)

    def to_response(self, *, deduplicated_override: bool | None = None) -> ReviewTaskResponse:
        return ReviewTaskResponse(
            review_id=self.review_id,
            repo_full_name=self.repo_full_name,
            pr_title=self.pr_title,
            base_sha=self.base_sha,
            head_sha=self.head_sha,
            status=self.status,
            cache_hit=self.cache_hit,
            deduplicated=(
                deduplicated_override
                if deduplicated_override is not None
                else self.deduplicated
            ),
            cache_key=self.cache_key,
            checkpoint_id=self.checkpoint_id,
            stream_url=f"/api/v1/reviews/{self.review_id}/stream",
            report_url=f"/api/v1/reviews/{self.review_id}/report",
            created_at=self.created_at,
            updated_at=self.updated_at,
            events_count=len(self.events),
            interrupt_payload=self.interrupt_payload,
            report=self.report,
            error=self.error,
        )


class ReviewGatewayService:
    """Central FastAPI gateway service coordinating Redis governance, SSE, HITL, and memory."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        cache: ReviewCacheBackend | None = None,
        memory_store: RepoMemoryStore | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        checkpointer_backend: CheckpointerBackend = "postgres",
        mcp_manager: MCPClientManager | None = None,
        server_configs: list[MCPServerConfig] | None = None,
        llm: LLMClient | None = None,
        model_router: ModelRouter | None = None,
        cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
        lock_ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
        max_concurrent_reviews: int = 3,
        sse_heartbeat_sec: float = 15.0,
    ) -> None:
        self._settings = settings or get_settings()
        self._cache: ReviewCacheBackend = (
            cache if cache is not None else build_review_cache(self._settings)
        )
        self._memory_store: RepoMemoryStore = (
            memory_store
            if memory_store is not None
            else self._init_default_memory_store()
        )
        self._checkpointer = checkpointer
        self._checkpointer_backend: CheckpointerBackend = checkpointer_backend
        self._mcp_manager = mcp_manager
        self._server_configs = server_configs
        self._llm = llm
        self._model_router = model_router
        self._cache_ttl_sec = cache_ttl_sec
        self._lock_ttl_sec = lock_ttl_sec
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_reviews))
        self._sse_heartbeat_sec = sse_heartbeat_sec

        self._tasks: dict[str, _ReviewTaskEntry] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()

    def _init_default_memory_store(self) -> RepoMemoryStore:
        store = PostgresRepoMemoryStore(settings=self._settings)
        try:
            store.ensure_schema()
        except Exception as exc:
            logger.warning("postgres_memory_ensure_schema_failed err=%s", exc)
        return store

    @property
    def cache(self) -> ReviewCacheBackend:
        return self._cache

    @property
    def memory_store(self) -> RepoMemoryStore:
        return self._memory_store

    def health(self) -> HealthResponse:
        cache_ok = self._cache.ping()
        active_count = sum(
            1 for entry in self._tasks.values() if entry.status in {"queued", "running"}
        )
        return HealthResponse(
            status="ok" if cache_ok else "degraded",
            cache_backend=self._cache.backend_name,
            cache_healthy=cache_ok,
            checkpointer_backend=(
                "custom" if self._checkpointer is not None else self._checkpointer_backend
            ),
            active_reviews=active_count,
        )

    def _publish_event(
        self,
        entry: _ReviewTaskEntry,
        event_name: str,
        data: dict[str, Any],
    ) -> SSEEventRecord:
        record = SSEEventRecord(
            seq=len(entry.events) + 1,
            event=event_name,
            timestamp=_utc_now_iso(),
            data=data,
        )
        entry.events.append(record)
        entry.updated_at = record.timestamp
        for queue in list(entry.subscribers):
            queue.put_nowait(record)
        return record

    def _close_subscribers(self, entry: _ReviewTaskEntry) -> None:
        for queue in list(entry.subscribers):
            queue.put_nowait(None)

    def _load_diff_bundle_sync(self, req: CreateReviewRequest) -> PRDiffBundle:
        if req.source == "local_git":
            assert req.repo_path is not None
            repo_dir = Path(req.repo_path).expanduser().resolve()
            if not repo_dir.exists():
                raise ValueError(f"Local repository path does not exist: '{repo_dir}'.")
            return LocalGitLoader().load_diff(
                repo_dir,
                base_ref=req.base_ref,
                head_ref=req.head_ref,
            )

        assert req.pr_url is not None
        loader = GitHubPRLoader(settings=self._settings)
        return loader.load_pr(
            req.pr_url,
            checkout_repo=req.checkout_repo,
        )

    def _build_config_fingerprint_dict(self, req: CreateReviewRequest) -> dict[str, Any]:
        return {
            "use_llm": req.use_llm,
            "enable_sandbox": req.enable_sandbox,
            "enable_hitl": req.enable_hitl,
            "max_call_depth": req.max_call_depth,
            "max_iterations": req.max_iterations,
            "strong_model": (
                self._model_router.strong_model
                if self._model_router is not None
                else self._settings.llm_strong_model
            ),
            "light_model": (
                self._model_router.light_model
                if self._model_router is not None
                else self._settings.llm_light_model
            ),
        }

    async def submit_review(self, req: CreateReviewRequest) -> ReviewTaskResponse:
        """Ingest diff, check Redis cache & distributed lock, and schedule background execution."""
        bundle = await asyncio.to_thread(self._load_diff_bundle_sync, req)
        meta = bundle.metadata
        cfg_dict = self._build_config_fingerprint_dict(req)

        cache_key = build_review_cache_key(
            meta.repo_full_name,
            meta.base_sha,
            meta.head_sha,
            cfg_dict,
        )
        lock_key = build_review_lock_key(
            meta.repo_full_name,
            meta.base_sha,
            meta.head_sha,
            cfg_dict,
        )

        # 1. Idempotent Redis cache lookup
        if not req.bypass_cache:
            cached_report = await asyncio.to_thread(self._cache.get_cached_report, cache_key)
            if cached_report is not None:
                review_id = f"rev-{uuid.uuid4().hex[:12]}"
                now_iso = _utc_now_iso()
                entry = _ReviewTaskEntry(
                    review_id=review_id,
                    repo_full_name=meta.repo_full_name,
                    pr_title=meta.title,
                    base_sha=meta.base_sha,
                    head_sha=meta.head_sha,
                    cache_key=cache_key,
                    lock_key=lock_key,
                    status="completed",
                    created_at=now_iso,
                    updated_at=now_iso,
                    use_llm=req.use_llm,
                    cache_hit=True,
                    report=cached_report,
                )
                self._tasks[review_id] = entry
                self._publish_event(
                    entry,
                    "cache_hit",
                    {
                        "review_id": review_id,
                        "cache_key": cache_key,
                        "overall_risk": cached_report.overall_risk,
                        "findings_count": len(cached_report.findings),
                    },
                )
                self._publish_event(
                    entry,
                    "review_completed",
                    {
                        "review_id": review_id,
                        "cache_hit": True,
                        "overall_risk": cached_report.overall_risk,
                        "findings_count": len(cached_report.findings),
                    },
                )
                return entry.to_response()

        # 2. Redis distributed task lock (single-flight coalescing for duplicate in-flight commits)
        review_id = f"rev-{uuid.uuid4().hex[:12]}"
        lock_acquired = await asyncio.to_thread(
            self._cache.acquire_task_lock,
            lock_key,
            review_id,
            ttl_sec=self._lock_ttl_sec,
        )
        if not lock_acquired:
            existing_owner = await asyncio.to_thread(self._cache.get_lock_owner, lock_key)
            if existing_owner and existing_owner in self._tasks:
                return self._tasks[existing_owner].to_response(deduplicated_override=True)
            raise ReviewConflictError(
                f"Another worker is currently reviewing this commit "
                f"(lock_key='{lock_key}', owner='{existing_owner or 'unknown'}')."
            )

        now_iso = _utc_now_iso()
        entry = _ReviewTaskEntry(
            review_id=review_id,
            repo_full_name=meta.repo_full_name,
            pr_title=meta.title,
            base_sha=meta.base_sha,
            head_sha=meta.head_sha,
            cache_key=cache_key,
            lock_key=lock_key,
            status="queued",
            created_at=now_iso,
            updated_at=now_iso,
            use_llm=req.use_llm,
        )
        self._tasks[review_id] = entry
        self._publish_event(
            entry,
            "review_queued",
            {
                "review_id": review_id,
                "repo_full_name": meta.repo_full_name,
                "pr_title": meta.title,
                "base_sha": meta.base_sha,
                "head_sha": meta.head_sha,
            },
        )

        task = asyncio.create_task(
            self._execute_review_task(entry, bundle, req),
            name=f"pr-sentinel-review-{review_id}",
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return entry.to_response()

    async def _execute_review_task(
        self,
        entry: _ReviewTaskEntry,
        bundle: PRDiffBundle,
        req: CreateReviewRequest,
    ) -> None:
        try:
            async with self._semaphore:
                entry.status = "running"
                self._publish_event(
                    entry,
                    "review_started",
                    {
                        "review_id": entry.review_id,
                        "repo_full_name": entry.repo_full_name,
                        "enable_sandbox": req.enable_sandbox,
                        "enable_hitl": req.enable_hitl,
                    },
                )

                async def _on_graph_event(payload: dict[str, Any]) -> None:
                    ev_name = str(payload.get("event", "node_completed"))
                    ev_data = payload.get("data")
                    data_dict = ev_data if isinstance(ev_data, dict) else {"value": ev_data}
                    self._publish_event(entry, ev_name, data_dict)

                result: ReviewRunResult = await start_pr_review(
                    bundle,
                    thread_id=entry.review_id,
                    mcp_manager=self._mcp_manager,
                    server_configs=self._server_configs,
                    llm=self._llm,
                    model_router=self._model_router,
                    memory_store=self._memory_store,
                    checkpointer=self._checkpointer,
                    checkpointer_backend=self._checkpointer_backend,
                    postgres_dsn=self._settings.postgres_dsn,
                    use_llm=req.use_llm,
                    enable_sandbox=req.enable_sandbox,
                    enable_hitl=req.enable_hitl,
                    sandbox_timeout_sec=req.sandbox_timeout_sec,
                    max_call_depth=req.max_call_depth,
                    max_iterations=req.max_iterations,
                    on_event=_on_graph_event,
                )
                await self._apply_run_result(entry, result)
        except Exception as exc:
            logger.exception("review_task_failed review_id=%s", entry.review_id)
            entry.status = "failed"
            entry.error = str(exc)
            self._publish_event(
                entry,
                "review_failed",
                {"review_id": entry.review_id, "error": str(exc)},
            )
            self._close_subscribers(entry)
        finally:
            await asyncio.to_thread(
                self._cache.release_task_lock,
                entry.lock_key,
                entry.review_id,
            )

    async def _apply_run_result(
        self,
        entry: _ReviewTaskEntry,
        result: ReviewRunResult,
    ) -> None:
        entry.checkpoint_id = result.checkpoint_id
        if result.status == "interrupted":
            entry.status = "interrupted"
            entry.interrupt_payload = result.interrupt_payload
            # Ensure at least one hitl_required event exists in the stream
            if not any(e.event == "hitl_required" for e in entry.events[-3:]):
                self._publish_event(
                    entry,
                    "hitl_required",
                    (
                        result.interrupt_payload.model_dump()
                        if result.interrupt_payload is not None
                        else {"review_id": entry.review_id}
                    ),
                )
            self._close_subscribers(entry)
            return

        entry.status = "completed"
        entry.interrupt_payload = None
        entry.report = result.report
        if result.report is not None:
            await asyncio.to_thread(
                self._cache.set_cached_report,
                entry.cache_key,
                result.report,
                ttl_sec=self._cache_ttl_sec,
            )
        self._publish_event(
            entry,
            "review_completed",
            {
                "review_id": entry.review_id,
                "cache_hit": False,
                "overall_risk": result.report.overall_risk if result.report else "low",
                "findings_count": len(result.report.findings) if result.report else 0,
                "suppressed_findings_count": (
                    result.report.suppressed_findings_count if result.report else 0
                ),
            },
        )
        self._close_subscribers(entry)

    async def submit_hitl_decision(
        self,
        review_id: str,
        req: HITLDecisionRequest,
    ) -> ReviewTaskResponse:
        """Resume a suspended HITL review asynchronously and stream subsequent node updates."""
        entry = self._tasks.get(review_id)
        if entry is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        if entry.status != "interrupted":
            raise ReviewConflictError(
                f"Review '{review_id}' is in status '{entry.status}', not 'interrupted'."
            )

        decision = HumanDecision(
            action=req.action,
            reviewer=req.reviewer,
            comment=req.comment,
            follow_up_instructions=req.follow_up_instructions,
            target_symbols=req.target_symbols,
            false_positive_finding_ids=req.false_positive_finding_ids,
        )
        entry.status = "running"
        self._publish_event(
            entry,
            "hitl_resumed",
            {
                "review_id": review_id,
                "action": decision.action,
                "reviewer": decision.reviewer,
                "comment": decision.comment,
            },
        )

        task = asyncio.create_task(
            self._execute_resume_task(entry, decision),
            name=f"pr-sentinel-resume-{review_id}",
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return entry.to_response()

    async def _execute_resume_task(
        self,
        entry: _ReviewTaskEntry,
        decision: HumanDecision,
    ) -> None:
        try:
            async with self._semaphore:
                async def _on_graph_event(payload: dict[str, Any]) -> None:
                    ev_name = str(payload.get("event", "node_completed"))
                    ev_data = payload.get("data")
                    data_dict = ev_data if isinstance(ev_data, dict) else {"value": ev_data}
                    self._publish_event(entry, ev_name, data_dict)

                result = await resume_pr_review(
                    entry.review_id,
                    decision,
                    mcp_manager=self._mcp_manager,
                    server_configs=self._server_configs,
                    llm=self._llm,
                    model_router=self._model_router,
                    memory_store=self._memory_store,
                    checkpointer=self._checkpointer,
                    checkpointer_backend=self._checkpointer_backend,
                    postgres_dsn=self._settings.postgres_dsn,
                    use_llm=entry.use_llm,
                    on_event=_on_graph_event,
                )
                await self._apply_run_result(entry, result)
        except Exception as exc:
            logger.exception("review_resume_failed review_id=%s", entry.review_id)
            entry.status = "failed"
            entry.error = str(exc)
            self._publish_event(
                entry,
                "review_failed",
                {"review_id": entry.review_id, "error": str(exc)},
            )
            self._close_subscribers(entry)

    def get_review(self, review_id: str) -> ReviewTaskResponse:
        entry = self._tasks.get(review_id)
        if entry is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        return entry.to_response()

    def list_reviews(self, *, limit: int = 50) -> list[ReviewTaskResponse]:
        ordered = sorted(
            self._tasks.values(),
            key=lambda e: e.created_at,
            reverse=True,
        )
        return [item.to_response() for item in ordered[: max(1, limit)]]

    def get_report(self, review_id: str) -> ReviewReport:
        entry = self._tasks.get(review_id)
        if entry is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        if entry.report is None:
            raise ReviewConflictError(
                f"Report for review '{review_id}' is not ready (status='{entry.status}')."
            )
        return entry.report

    async def get_history(
        self,
        review_id: str,
        *,
        limit: int = 20,
    ) -> list[CheckpointSnapshotSummary]:
        if review_id not in self._tasks:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        return await get_review_history(
            review_id,
            checkpointer=self._checkpointer,
            checkpointer_backend=self._checkpointer_backend,
            postgres_dsn=self._settings.postgres_dsn,
            limit=limit,
        )

    async def subscribe_events(
        self,
        review_id: str,
        *,
        last_event_id: int = 0,
    ) -> AsyncIterator[SSEEventRecord | None]:
        """Yield missed events (`seq > last_event_id`) then live events until stop/terminal.

        Yields `None` when a heartbeat timeout elapses so the SSE route can send `: keepalive`.
        """
        entry = self._tasks.get(review_id)
        if entry is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")

        queue: asyncio.Queue[SSEEventRecord | None] = asyncio.Queue()
        entry.subscribers.add(queue)
        sent_seq = max(0, last_event_id)
        try:
            # 1. Replay buffered events missed prior to subscription / reconnect
            for past in list(entry.events):
                if past.seq > sent_seq:
                    sent_seq = past.seq
                    yield past

            if entry.status in _STREAM_STOP_STATUSES:
                return

            # 2. Stream live events as LangGraph nodes complete
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=self._sse_heartbeat_sec)
                except TimeoutError:
                    yield None
                    continue

                if item is None:
                    # Drain any remaining buffered events before closing
                    for tail in list(entry.events):
                        if tail.seq > sent_seq:
                            sent_seq = tail.seq
                            yield tail
                    return

                if item.seq > sent_seq:
                    sent_seq = item.seq
                    yield item
        finally:
            entry.subscribers.discard(queue)

    async def create_memory(self, req: MemoryCreateRequest) -> MemoryEntry:
        expires_at = (
            (datetime.now(tz=UTC) + timedelta(days=req.ttl_days)).isoformat()
            if req.ttl_days is not None
            else None
        )
        entry = MemoryEntry(
            repo_full_name=req.repo_full_name,
            memory_kind=req.memory_kind,
            file_pattern=req.file_pattern,
            symbol_name=req.symbol_name,
            category=req.category,
            content=req.content,
            source_reviewer=req.source_reviewer,
            expires_at=expires_at,
        )
        return await asyncio.to_thread(self._memory_store.add_memory, entry)

    async def recall_memories(self, req: MemoryRecallRequest) -> list[MemoryRecallHit]:
        return await asyncio.to_thread(
            self._memory_store.recall,
            req.repo_full_name,
            req.query_text,
            top_k=req.top_k,
            min_similarity=req.min_similarity,
            memory_kinds=req.memory_kinds,
        )

    async def deactivate_memory(self, memory_id: str) -> bool:
        return await asyncio.to_thread(self._memory_store.deactivate_memory, memory_id)

    async def shutdown(self) -> None:
        """Cancel any in-flight background review tasks cleanly during ASGI shutdown."""
        pending = list(self._bg_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        close_fn = getattr(self._cache, "close", None)
        if callable(close_fn):
            close_fn()
