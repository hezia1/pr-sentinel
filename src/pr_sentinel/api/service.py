"""Async review orchestrator with shared Redis task store, Redis Streams SSE, auth & rate limit."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel

from pr_sentinel.agent.checkpointer import CheckpointerBackend, open_checkpointer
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
from pr_sentinel.infra.observability import (
    ObservabilityBackend,
    ReviewTracer,
    build_observability_backend,
    create_review_tracer,
)
from pr_sentinel.infra.redis_cache import (
    DEFAULT_CACHE_TTL_SEC,
    DEFAULT_LOCK_TTL_SEC,
    DEFAULT_STREAM_TTL_SEC,
    DEFAULT_TASK_TTL_SEC,
    RateLimitResult,
    ReviewCacheBackend,
    build_review_cache,
    build_review_cache_key,
    build_review_lock_key,
)
from pr_sentinel.ingestion.github_loader import GitHubPRLoader, parse_github_pr_url
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.ingestion.models import PRDiffBundle, PRMetadata
from pr_sentinel.integrations.github_publisher import (
    GitHubPRTarget,
    GitHubReviewPublisher,
    GitHubReviewPublisherProtocol,
    GitHubWritebackResult,
    WritebackStage,
)
from pr_sentinel.llm.client import LLMClient
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import (
    MemoryEntry,
    MemoryRecallHit,
    PostgresRepoMemoryStore,
    RepoMemoryStore,
)

logger = logging.getLogger(__name__)

_STREAM_STOP_STATUSES: frozenset[ReviewTaskStatus] = frozenset(
    {"interrupted", "completed", "failed"}
)
_STREAM_STOP_EVENTS: frozenset[str] = frozenset(
    {"hitl_required", "review_completed", "review_failed"}
)


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


class ReviewNotFoundError(KeyError):
    """Raised when a requested `review_id` does not exist."""


class ReviewConflictError(RuntimeError):
    """Raised when an operation conflicts with the current review task state."""


class _StoredReviewTask(BaseModel):
    """Serializable review metadata stored in Redis (or in-memory backend) for multi-worker use."""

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
    events_count: int = 0
    interrupt_payload: HITLInterruptPayload | None = None
    report: ReviewReport | None = None
    github_target: GitHubPRTarget | None = None
    publish_to_github: bool = False
    github_writeback: GitHubWritebackResult | None = None
    error: str | None = None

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
            events_count=self.events_count,
            interrupt_payload=self.interrupt_payload,
            report=self.report,
            github_writeback=self.github_writeback,
            error=self.error,
        )


class ReviewGatewayService:
    """Stateless-friendly FastAPI gateway backed by Redis shared tasks, Streams, locks & limits."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        cache: ReviewCacheBackend | None = None,
        memory_store: RepoMemoryStore | None = None,
        observability_backend: ObservabilityBackend | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        checkpointer_backend: CheckpointerBackend = "postgres",
        mcp_manager: MCPClientManager | None = None,
        server_configs: list[MCPServerConfig] | None = None,
        llm: LLMClient | None = None,
        model_router: ModelRouter | None = None,
        cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
        lock_ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
        task_ttl_sec: int = DEFAULT_TASK_TTL_SEC,
        stream_ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
        max_concurrent_reviews: int = 3,
        sse_heartbeat_sec: float = 15.0,
        api_auth_key: str | None = None,
        github_webhook_secret: str | None = None,
        github_publisher: GitHubReviewPublisherProtocol | None = None,
        github_writeback_enabled: bool | None = None,
        public_web_url: str | None = None,
        rate_limit_requests: int | None = None,
        rate_limit_window_sec: int | None = None,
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
        self._observability_backend: ObservabilityBackend = (
            observability_backend
            if observability_backend is not None
            else build_observability_backend(self._settings, async_queue=True)
        )
        self._checkpointer = checkpointer
        self._checkpointer_backend: CheckpointerBackend = checkpointer_backend
        self._mcp_manager = mcp_manager
        self._server_configs = server_configs
        self._llm = llm
        self._model_router = model_router
        self._cache_ttl_sec = cache_ttl_sec
        self._lock_ttl_sec = lock_ttl_sec
        self._task_ttl_sec = task_ttl_sec
        self._stream_ttl_sec = stream_ttl_sec
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent_reviews))
        self._sse_heartbeat_sec = sse_heartbeat_sec
        self._api_auth_key = (
            api_auth_key.strip()
            if api_auth_key is not None
            else self._settings.api_auth_key.get_secret_value().strip()
        )
        self._github_webhook_secret = (
            github_webhook_secret.strip()
            if github_webhook_secret is not None
            else self._settings.github_webhook_secret.get_secret_value().strip()
        )
        self._github_writeback_enabled = (
            github_writeback_enabled
            if github_writeback_enabled is not None
            else self._settings.github_writeback_enabled
        )
        self._public_web_url = (
            public_web_url.strip()
            if public_web_url is not None
            else self._settings.public_web_url.strip()
        )
        self._github_publisher: GitHubReviewPublisherProtocol = (
            github_publisher
            if github_publisher is not None
            else GitHubReviewPublisher(settings=self._settings)
        )
        self._rate_limit_requests = (
            rate_limit_requests
            if rate_limit_requests is not None
            else self._settings.api_rate_limit_requests
        )
        self._rate_limit_window_sec = (
            rate_limit_window_sec
            if rate_limit_window_sec is not None
            else self._settings.api_rate_limit_window_sec
        )

        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._pool_init_lock = asyncio.Lock()
        self._pool_stop_event: asyncio.Event | None = None
        self._pool_owner_task: asyncio.Task[None] | None = None
        self._warm_mcp: MCPClientManager | None = None
        self._warm_saver: BaseCheckpointSaver[Any] | None = None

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

    @property
    def api_auth_key(self) -> str:
        return self._api_auth_key

    @property
    def github_webhook_secret(self) -> str:
        return self._github_webhook_secret

    def _review_web_url(self, review_id: str) -> str | None:
        base = self._public_web_url.rstrip("/")
        if not base:
            return None
        return f"{base}/?review_id={review_id}"

    def _resolve_github_target(
        self,
        req: CreateReviewRequest,
        meta: PRMetadata,
    ) -> GitHubPRTarget | None:
        repo_name = (req.github_repo_full_name or "").strip()
        pr_number = req.github_pr_number
        head_sha = (req.github_head_sha or meta.head_sha or "").strip()

        if req.pr_url and (not repo_name or pr_number is None):
            try:
                parsed = parse_github_pr_url(req.pr_url)
                repo_name = repo_name or parsed.repo_full_name
                pr_number = pr_number or parsed.number
            except ValueError:
                pass

        if not repo_name and meta.source == "github_pr":
            repo_name = meta.repo_full_name
        if pr_number is None and meta.pr_number is not None:
            pr_number = meta.pr_number

        if not repo_name or pr_number is None or not head_sha:
            return None
        return GitHubPRTarget.from_repo_and_pr(repo_name, pr_number, head_sha)

    async def _maybe_publish_github(
        self,
        stored: _StoredReviewTask,
        *,
        stage: WritebackStage,
        interrupt_payload: HITLInterruptPayload | None = None,
        report: ReviewReport | None = None,
        error_message: str | None = None,
    ) -> GitHubWritebackResult | None:
        """Non-fatally publish Sticky PR Comment and Commit Status to GitHub when enabled."""
        if not stored.publish_to_github or stored.github_target is None:
            return None

        target = stored.github_target
        target_url = self._review_web_url(stored.review_id)
        try:
            if stage == "queued":
                res = await asyncio.to_thread(
                    self._github_publisher.publish_pending,
                    target,
                    review_id=stored.review_id,
                    target_url=target_url,
                )
            elif stage == "interrupted" and interrupt_payload is not None:
                res = await asyncio.to_thread(
                    self._github_publisher.publish_hitl_interrupt,
                    target,
                    review_id=stored.review_id,
                    interrupt_payload=interrupt_payload,
                    target_url=target_url,
                )
            elif stage == "completed" and report is not None:
                res = await asyncio.to_thread(
                    self._github_publisher.publish_report,
                    target,
                    review_id=stored.review_id,
                    report=report,
                    target_url=target_url,
                )
            elif stage == "failed":
                res = await asyncio.to_thread(
                    self._github_publisher.publish_failure,
                    target,
                    review_id=stored.review_id,
                    error_message=error_message or "Unknown review execution error.",
                    target_url=target_url,
                )
            else:
                return None
        except Exception as exc:
            logger.warning(
                "github_writeback_unexpected_error review_id=%s stage=%s err=%s",
                stored.review_id,
                stage,
                exc,
            )
            res = GitHubWritebackResult(
                published=False,
                stage=stage,
                error=str(exc),
            )

        stored.github_writeback = res
        await self._save_task(stored)
        if not res.skipped:
            event_name = (
                "github_writeback_succeeded" if res.published else "github_writeback_failed"
            )
            await self._publish_event(stored, event_name, res.model_dump())
        return res

    async def _resource_owner_loop(
        self,
        ready: asyncio.Event,
        stop: asyncio.Event,
        error_holder: list[BaseException],
    ) -> None:
        """Own warm MCP subprocesses & checkpointer inside one task (anyio cancel-scope safe)."""
        try:
            async with AsyncExitStack() as stack:
                if self._checkpointer is None:
                    self._warm_saver = await stack.enter_async_context(
                        open_checkpointer(
                            self._checkpointer_backend,
                            postgres_dsn=self._settings.postgres_dsn,
                        )
                    )
                if self._mcp_manager is None:
                    self._warm_mcp = await stack.enter_async_context(
                        MCPClientManager(self._server_configs)
                    )
                ready.set()
                await stop.wait()
        except BaseException as exc:
            error_holder.append(exc)
            ready.set()
        finally:
            self._warm_mcp = None
            self._warm_saver = None

    async def _ensure_warm_resources(
        self,
    ) -> tuple[MCPClientManager, BaseCheckpointSaver[Any]]:
        """Lazily start and reuse warm MCPClientManager & Checkpointer across reviews."""
        if self._mcp_manager is not None and self._checkpointer is not None:
            return self._mcp_manager, self._checkpointer

        async with self._pool_init_lock:
            if self._pool_owner_task is None or self._pool_owner_task.done():
                ready = asyncio.Event()
                stop = asyncio.Event()
                error_holder: list[BaseException] = []
                self._pool_stop_event = stop
                self._pool_owner_task = asyncio.create_task(
                    self._resource_owner_loop(ready, stop, error_holder),
                    name="pr-sentinel-warm-resource-owner",
                )
                await ready.wait()
                if error_holder:
                    raise error_holder[0]

        active_mcp = self._mcp_manager or self._warm_mcp
        active_saver = self._checkpointer or self._warm_saver
        if active_mcp is None or active_saver is None:
            raise RuntimeError("Failed to initialize warm MCP or checkpointer resources.")
        return active_mcp, active_saver

    def _save_task_sync(self, task: _StoredReviewTask, *, score: float | None = None) -> None:
        self._cache.save_task_record(
            task.review_id,
            task.model_dump_json(),
            score=score,
            ttl_sec=self._task_ttl_sec,
        )

    def _load_task_sync(self, review_id: str) -> _StoredReviewTask | None:
        raw = self._cache.load_task_record(review_id)
        if not raw:
            return None
        try:
            return _StoredReviewTask.model_validate_json(raw)
        except Exception as exc:
            logger.warning("corrupt_task_record review_id=%s err=%s", review_id, exc)
            return None

    async def _save_task(self, task: _StoredReviewTask, *, score: float | None = None) -> None:
        await asyncio.to_thread(self._save_task_sync, task, score=score)

    async def _load_task(self, review_id: str) -> _StoredReviewTask | None:
        return await asyncio.to_thread(self._load_task_sync, review_id)

    async def _publish_event(
        self,
        task: _StoredReviewTask,
        event_name: str,
        data: dict[str, Any],
    ) -> SSEEventRecord:
        now_iso = _utc_now_iso()

        def _append_sync() -> int:
            seq = self._cache.next_stream_seq(
                task.review_id,
                ttl_sec=self._stream_ttl_sec,
            )
            self._cache.append_stream_event(
                task.review_id,
                seq=seq,
                event=event_name,
                timestamp=now_iso,
                data=data,
                ttl_sec=self._stream_ttl_sec,
            )
            return seq

        seq = await asyncio.to_thread(_append_sync)
        task.events_count = max(task.events_count, seq)
        task.updated_at = now_iso
        await self._save_task(task)
        return SSEEventRecord(seq=seq, event=event_name, timestamp=now_iso, data=data)

    async def check_rate_limit(self, scope: str, client_id: str) -> RateLimitResult:
        """Apply distributed sliding-window rate limit for a client identity."""
        return await asyncio.to_thread(
            self._cache.check_rate_limit,
            scope,
            client_id,
            limit=self._rate_limit_requests,
            window_sec=self._rate_limit_window_sec,
        )

    def health(self) -> HealthResponse:
        cache_ok = self._cache.ping()
        return HealthResponse(
            status="ok" if cache_ok else "degraded",
            cache_backend=self._cache.backend_name,
            cache_healthy=cache_ok,
            checkpointer_backend=(
                "custom" if self._checkpointer is not None else self._checkpointer_backend
            ),
            active_reviews=len(self._bg_tasks),
        )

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
        github_target = self._resolve_github_target(req, meta)
        publish_to_github = (
            req.publish_to_github
            if req.publish_to_github is not None
            else self._github_writeback_enabled
        ) and github_target is not None

        if not req.bypass_cache:
            cached_report = await asyncio.to_thread(self._cache.get_cached_report, cache_key)
            if cached_report is not None:
                review_id = f"rev-{uuid.uuid4().hex[:12]}"
                now_iso = _utc_now_iso()
                stored = _StoredReviewTask(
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
                    github_target=github_target,
                    publish_to_github=publish_to_github,
                )
                await self._save_task(stored, score=time.time())
                await self._publish_event(
                    stored,
                    "cache_hit",
                    {
                        "review_id": review_id,
                        "cache_key": cache_key,
                        "overall_risk": cached_report.overall_risk,
                        "findings_count": len(cached_report.findings),
                    },
                )
                await self._maybe_publish_github(
                    stored,
                    stage="completed",
                    report=cached_report,
                )
                await self._publish_event(
                    stored,
                    "review_completed",
                    {
                        "review_id": review_id,
                        "cache_hit": True,
                        "overall_risk": cached_report.overall_risk,
                        "findings_count": len(cached_report.findings),
                    },
                )
                return stored.to_response()

        # 2. Redis distributed task lock (cross-worker single-flight coalescing)
        review_id = f"rev-{uuid.uuid4().hex[:12]}"
        lock_acquired = await asyncio.to_thread(
            self._cache.acquire_task_lock,
            lock_key,
            review_id,
            ttl_sec=self._lock_ttl_sec,
        )
        if not lock_acquired:
            existing_owner = await asyncio.to_thread(self._cache.get_lock_owner, lock_key)
            if existing_owner:
                existing_task = await self._load_task(existing_owner)
                if existing_task is not None:
                    return existing_task.to_response(deduplicated_override=True)
            raise ReviewConflictError(
                f"Another worker is currently reviewing this commit "
                f"(lock_key='{lock_key}', owner='{existing_owner or 'unknown'}')."
            )

        now_iso = _utc_now_iso()
        stored = _StoredReviewTask(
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
            github_target=github_target,
            publish_to_github=publish_to_github,
        )
        await self._save_task(stored, score=time.time())
        await self._publish_event(
            stored,
            "review_queued",
            {
                "review_id": review_id,
                "repo_full_name": meta.repo_full_name,
                "pr_title": meta.title,
                "base_sha": meta.base_sha,
                "head_sha": meta.head_sha,
            },
        )

        bg_task = asyncio.create_task(
            self._execute_review_task(stored, bundle, req),
            name=f"pr-sentinel-review-{review_id}",
        )
        self._bg_tasks.add(bg_task)
        bg_task.add_done_callback(self._bg_tasks.discard)
        return stored.to_response()

    def _build_review_tracer(self, stored: _StoredReviewTask) -> ReviewTracer:
        return create_review_tracer(
            trace_id=stored.review_id,
            session_id=f"{stored.repo_full_name}@{stored.head_sha[:12]}",
            settings=self._settings,
            backend=self._observability_backend,
        )

    async def _execute_review_task(
        self,
        stored: _StoredReviewTask,
        bundle: PRDiffBundle,
        req: CreateReviewRequest,
    ) -> None:
        try:
            async with self._semaphore:
                stored.status = "running"
                await self._publish_event(
                    stored,
                    "review_started",
                    {
                        "review_id": stored.review_id,
                        "repo_full_name": stored.repo_full_name,
                        "enable_sandbox": req.enable_sandbox,
                        "enable_hitl": req.enable_hitl,
                    },
                )
                await self._maybe_publish_github(stored, stage="queued")

                async def _on_graph_event(payload: dict[str, Any]) -> None:
                    ev_name = str(payload.get("event", "node_completed"))
                    # Defer `hitl_required` until `_apply_run_result` persists `status=interrupted`
                    if ev_name == "hitl_required":
                        return
                    ev_data = payload.get("data")
                    data_dict = ev_data if isinstance(ev_data, dict) else {"value": ev_data}
                    await self._publish_event(stored, ev_name, data_dict)

                active_mcp, active_saver = await self._ensure_warm_resources()
                tracer = self._build_review_tracer(stored)
                result: ReviewRunResult = await start_pr_review(
                    bundle,
                    thread_id=stored.review_id,
                    mcp_manager=active_mcp,
                    server_configs=self._server_configs,
                    llm=self._llm,
                    model_router=self._model_router,
                    memory_store=self._memory_store,
                    checkpointer=active_saver,
                    checkpointer_backend=self._checkpointer_backend,
                    postgres_dsn=self._settings.postgres_dsn,
                    use_llm=req.use_llm,
                    enable_sandbox=req.enable_sandbox,
                    enable_hitl=req.enable_hitl,
                    sandbox_timeout_sec=req.sandbox_timeout_sec,
                    max_call_depth=req.max_call_depth,
                    max_iterations=req.max_iterations,
                    on_event=_on_graph_event,
                    tracer=tracer,
                )
                await self._apply_run_result(stored, result)
        except Exception as exc:
            logger.exception("review_task_failed review_id=%s", stored.review_id)
            stored.status = "failed"
            stored.error = str(exc)
            await self._save_task(stored)
            await self._maybe_publish_github(
                stored,
                stage="failed",
                error_message=str(exc),
            )
            await self._publish_event(
                stored,
                "review_failed",
                {"review_id": stored.review_id, "error": str(exc)},
            )
        finally:
            await asyncio.to_thread(
                self._cache.release_task_lock,
                stored.lock_key,
                stored.review_id,
            )

    async def _apply_run_result(
        self,
        stored: _StoredReviewTask,
        result: ReviewRunResult,
    ) -> None:
        stored.checkpoint_id = result.checkpoint_id
        if result.status == "interrupted":
            stored.status = "interrupted"
            stored.interrupt_payload = result.interrupt_payload
            # Persist interrupted state & publish GitHub HITL card BEFORE `hitl_required`
            await self._save_task(stored)
            await self._maybe_publish_github(
                stored,
                stage="interrupted",
                interrupt_payload=result.interrupt_payload,
            )
            await self._publish_event(
                stored,
                "hitl_required",
                (
                    result.interrupt_payload.model_dump()
                    if result.interrupt_payload is not None
                    else {"review_id": stored.review_id}
                ),
            )
            return

        stored.status = "completed"
        stored.interrupt_payload = None
        stored.report = result.report
        if result.report is not None:
            await asyncio.to_thread(
                self._cache.set_cached_report,
                stored.cache_key,
                result.report,
                ttl_sec=self._cache_ttl_sec,
            )
        # Persist completed state & publish GitHub final Sticky Comment BEFORE `review_completed`
        await self._save_task(stored)
        await self._maybe_publish_github(
            stored,
            stage="completed",
            report=result.report,
        )
        await self._publish_event(
            stored,
            "review_completed",
            {
                "review_id": stored.review_id,
                "cache_hit": False,
                "overall_risk": result.report.overall_risk if result.report else "low",
                "findings_count": len(result.report.findings) if result.report else 0,
                "suppressed_findings_count": (
                    result.report.suppressed_findings_count if result.report else 0
                ),
            },
        )

    async def submit_hitl_decision(
        self,
        review_id: str,
        req: HITLDecisionRequest,
    ) -> ReviewTaskResponse:
        """Resume a suspended HITL review from any worker using shared Redis + PG checkpoint."""
        stored = await self._load_task(review_id)
        if stored is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        if stored.status != "interrupted":
            raise ReviewConflictError(
                f"Review '{review_id}' is in status '{stored.status}', not 'interrupted'."
            )

        decision = HumanDecision(
            action=req.action,
            reviewer=req.reviewer,
            comment=req.comment,
            follow_up_instructions=req.follow_up_instructions,
            target_symbols=req.target_symbols,
            false_positive_finding_ids=req.false_positive_finding_ids,
        )
        stored.status = "running"
        await self._publish_event(
            stored,
            "hitl_resumed",
            {
                "review_id": review_id,
                "action": decision.action,
                "reviewer": decision.reviewer,
                "comment": decision.comment,
            },
        )

        bg_task = asyncio.create_task(
            self._execute_resume_task(stored, decision),
            name=f"pr-sentinel-resume-{review_id}",
        )
        self._bg_tasks.add(bg_task)
        bg_task.add_done_callback(self._bg_tasks.discard)
        return stored.to_response()

    async def _execute_resume_task(
        self,
        stored: _StoredReviewTask,
        decision: HumanDecision,
    ) -> None:
        try:
            async with self._semaphore:
                async def _on_graph_event(payload: dict[str, Any]) -> None:
                    ev_name = str(payload.get("event", "node_completed"))
                    # Defer `hitl_required` until `_apply_run_result` persists `status=interrupted`
                    if ev_name == "hitl_required":
                        return
                    ev_data = payload.get("data")
                    data_dict = ev_data if isinstance(ev_data, dict) else {"value": ev_data}
                    await self._publish_event(stored, ev_name, data_dict)

                active_mcp, active_saver = await self._ensure_warm_resources()
                tracer = self._build_review_tracer(stored)
                result = await resume_pr_review(
                    stored.review_id,
                    decision,
                    mcp_manager=active_mcp,
                    server_configs=self._server_configs,
                    llm=self._llm,
                    model_router=self._model_router,
                    memory_store=self._memory_store,
                    checkpointer=active_saver,
                    checkpointer_backend=self._checkpointer_backend,
                    postgres_dsn=self._settings.postgres_dsn,
                    use_llm=stored.use_llm,
                    on_event=_on_graph_event,
                    tracer=tracer,
                )
                await self._apply_run_result(stored, result)
        except Exception as exc:
            logger.exception("review_resume_failed review_id=%s", stored.review_id)
            stored.status = "failed"
            stored.error = str(exc)
            await self._save_task(stored)
            await self._maybe_publish_github(
                stored,
                stage="failed",
                error_message=str(exc),
            )
            await self._publish_event(
                stored,
                "review_failed",
                {"review_id": stored.review_id, "error": str(exc)},
            )

    async def get_review(self, review_id: str) -> ReviewTaskResponse:
        stored = await self._load_task(review_id)
        if stored is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        return stored.to_response()

    async def list_reviews(self, *, limit: int = 50) -> list[ReviewTaskResponse]:
        raw_items = await asyncio.to_thread(self._cache.list_task_records, limit=limit)
        responses: list[ReviewTaskResponse] = []
        for raw in raw_items:
            try:
                responses.append(_StoredReviewTask.model_validate_json(raw).to_response())
            except Exception:
                continue
        return responses

    async def get_report(self, review_id: str) -> ReviewReport:
        stored = await self._load_task(review_id)
        if stored is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        if stored.report is None:
            raise ReviewConflictError(
                f"Report for review '{review_id}' is not ready (status='{stored.status}')."
            )
        return stored.report

    async def get_history(
        self,
        review_id: str,
        *,
        limit: int = 20,
    ) -> list[CheckpointSnapshotSummary]:
        stored = await self._load_task(review_id)
        if stored is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")
        return await get_review_history(
            review_id,
            checkpointer=self._checkpointer or self._warm_saver,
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
        """Stream events from shared Redis Streams (`XRANGE` replay + `XREAD` live tail).

        Works across multiple FastAPI workers and after restarts. Yields `None` on heartbeat
        interval so the SSE route emits `: heartbeat`.
        """
        stored = await self._load_task(review_id)
        if stored is None:
            raise ReviewNotFoundError(f"Review '{review_id}' not found.")

        sent_seq = max(0, last_event_id)
        cursor_stream_id = "0-0"

        # 1. Replay all buffered events from Redis Stream (handles late join & page refresh)
        #    Do NOT stop early on historical `hitl_required` if the review has already resumed.
        initial_entries = await asyncio.to_thread(
            self._cache.read_stream_events,
            review_id,
            after_stream_id="0-0",
            after_seq=sent_seq,
            block_ms=0,
        )
        for item in initial_entries:
            cursor_stream_id = item.stream_id
            if item.seq > sent_seq:
                sent_seq = item.seq
                yield SSEEventRecord(
                    seq=item.seq,
                    event=item.event,
                    timestamp=item.timestamp,
                    data=item.data,
                )

        latest = await self._load_task(review_id)
        if latest is None or latest.status in _STREAM_STOP_STATUSES:
            return

        # 2. Live tail via Redis Stream blocking reads with periodic heartbeat
        poll_block_ms = 500 if self._cache.backend_name == "redis" else 150
        last_activity = time.monotonic()

        while True:
            batch = await asyncio.to_thread(
                self._cache.read_stream_events,
                review_id,
                after_stream_id=cursor_stream_id,
                after_seq=sent_seq,
                block_ms=poll_block_ms,
            )
            if batch:
                last_activity = time.monotonic()
                for item in batch:
                    cursor_stream_id = item.stream_id
                    if item.seq > sent_seq:
                        sent_seq = item.seq
                        yield SSEEventRecord(
                            seq=item.seq,
                            event=item.event,
                            timestamp=item.timestamp,
                            data=item.data,
                        )
                        if item.event in _STREAM_STOP_EVENTS:
                            return
                continue

            # Check whether the task reached a terminal/stop state on another worker
            refreshed = await self._load_task(review_id)
            if refreshed is None or refreshed.status in _STREAM_STOP_STATUSES:
                tail = await asyncio.to_thread(
                    self._cache.read_stream_events,
                    review_id,
                    after_stream_id=cursor_stream_id,
                    after_seq=sent_seq,
                    block_ms=0,
                )
                for item in tail:
                    if item.seq > sent_seq:
                        sent_seq = item.seq
                        yield SSEEventRecord(
                            seq=item.seq,
                            event=item.event,
                            timestamp=item.timestamp,
                            data=item.data,
                        )
                return

            if time.monotonic() - last_activity >= self._sse_heartbeat_sec:
                last_activity = time.monotonic()
                yield None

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
        """Cancel in-flight tasks and cleanly close warm MCP/checkpointer pools on shutdown."""
        pending = list(self._bg_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self._pool_stop_event is not None and self._pool_owner_task is not None:
            self._pool_stop_event.set()
            await asyncio.gather(self._pool_owner_task, return_exceptions=True)
            self._pool_owner_task = None
            self._pool_stop_event = None
        close_obs = getattr(self._observability_backend, "close", None)
        if callable(close_obs):
            await asyncio.to_thread(close_obs)
        close_gh = getattr(self._github_publisher, "close", None)
        if callable(close_gh):
            close_gh()
        close_fn = getattr(self._cache, "close", None)
        if callable(close_fn):
            close_fn()
