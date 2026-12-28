"""Langfuse v2 full-chain observability: Trace, Span, Generation & HITL Score telemetry (M13)."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from pr_sentinel.agent.state import HumanDecision, ReviewReport
from pr_sentinel.config import Settings, get_settings

logger = logging.getLogger(__name__)

ObservationLevel = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]
ScoreDataType = Literal["NUMERIC", "CATEGORICAL"]

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_BATCH_SIZE = 40
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).isoformat()


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in _LOOPBACK_HOSTS


class TraceRecord(BaseModel):
    """Root Langfuse Trace representing one PR review session."""

    trace_id: str
    name: str = "pr_sentinel.review"
    session_id: str | None = None
    user_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    input_data: dict[str, Any] | None = None
    output_data: dict[str, Any] | None = None
    timestamp: str = Field(default_factory=_utc_iso)


class SpanRecord(BaseModel):
    """Langfuse Span representing a LangGraph node execution or MCP tool call."""

    span_id: str = Field(default_factory=lambda: f"span-{uuid.uuid4().hex[:12]}")
    trace_id: str
    parent_observation_id: str | None = None
    name: str
    start_time: str
    end_time: str
    duration_ms: float = 0.0
    level: ObservationLevel = "DEFAULT"
    status_message: str | None = None
    input_data: dict[str, Any] | None = None
    output_data: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationRecord(BaseModel):
    """Langfuse Generation representing an LLM call with objective token telemetry (no USD cost)."""

    generation_id: str = Field(default_factory=lambda: f"gen-{uuid.uuid4().hex[:12]}")
    trace_id: str
    parent_observation_id: str | None = None
    name: str
    model: str
    tier: str = "unknown"
    task_type: str = ""
    node_name: str = ""
    start_time: str
    end_time: str
    duration_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_preview: str | None = None
    output_preview: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoreRecord(BaseModel):
    """Langfuse Score capturing human approval feedback or structured review outcome metrics."""

    score_id: str = Field(default_factory=lambda: f"score-{uuid.uuid4().hex[:12]}")
    trace_id: str
    name: str
    value: float | str
    data_type: ScoreDataType = "NUMERIC"
    comment: str | None = None
    timestamp: str = Field(default_factory=_utc_iso)


class ObservabilityFlushSummary(BaseModel):
    """Result summary returned after flushing buffered telemetry events to a backend."""

    trace_id: str
    trace_url: str | None = None
    backend: str
    events_sent: int = 0
    events_succeeded: int = 0
    events_failed: int = 0
    spans_count: int = 0
    generations_count: int = 0
    scores_count: int = 0


class ObservabilityBackend(Protocol):
    """Protocol implemented by `LangfuseHTTPBackend`, `InMemoryObservabilityBackend`, and NoOp."""

    @property
    def backend_name(self) -> str: ...

    def build_trace_url(self, trace_id: str) -> str | None: ...

    def ingest_batch(
        self,
        *,
        traces: list[TraceRecord],
        spans: list[SpanRecord],
        generations: list[GenerationRecord],
        scores: list[ScoreRecord],
    ) -> tuple[int, int]:
        """Deliver buffered records and return `(succeeded_count, failed_count)`."""
        ...


class NoOpObservabilityBackend:
    """Zero-overhead sink used when observability is explicitly disabled."""

    @property
    def backend_name(self) -> str:
        return "noop"

    def build_trace_url(self, trace_id: str) -> str | None:
        _ = trace_id
        return None

    def ingest_batch(
        self,
        *,
        traces: list[TraceRecord],
        spans: list[SpanRecord],
        generations: list[GenerationRecord],
        scores: list[ScoreRecord],
    ) -> tuple[int, int]:
        total = len(traces) + len(spans) + len(generations) + len(scores)
        return total, 0


class InMemoryObservabilityBackend:
    """Thread-safe in-memory telemetry sink for deterministic unit tests and offline inspection."""

    def __init__(self, *, base_url: str = "http://127.0.0.1:3000") -> None:
        self._base_url = base_url.rstrip("/")
        self._lock = threading.Lock()
        self.traces: list[TraceRecord] = []
        self.spans: list[SpanRecord] = []
        self.generations: list[GenerationRecord] = []
        self.scores: list[ScoreRecord] = []

    @property
    def backend_name(self) -> str:
        return "memory"

    def build_trace_url(self, trace_id: str) -> str | None:
        return f"{self._base_url}/project/pr-sentinel-project/traces/{trace_id}"

    def ingest_batch(
        self,
        *,
        traces: list[TraceRecord],
        spans: list[SpanRecord],
        generations: list[GenerationRecord],
        scores: list[ScoreRecord],
    ) -> tuple[int, int]:
        with self._lock:
            self.traces.extend(traces)
            self.spans.extend(spans)
            self.generations.extend(generations)
            self.scores.extend(scores)
        total = len(traces) + len(spans) + len(generations) + len(scores)
        return total, 0

    def get_trace_bundle(self, trace_id: str) -> dict[str, Any]:
        """Inspect all captured telemetry for a given `trace_id`."""
        with self._lock:
            return {
                "traces": [t for t in self.traces if t.trace_id == trace_id],
                "spans": [s for s in self.spans if s.trace_id == trace_id],
                "generations": [g for g in self.generations if g.trace_id == trace_id],
                "scores": [sc for sc in self.scores if sc.trace_id == trace_id],
            }


def _build_langfuse_batch_events(
    *,
    traces: list[TraceRecord],
    spans: list[SpanRecord],
    generations: list[GenerationRecord],
    scores: list[ScoreRecord],
) -> list[dict[str, Any]]:
    """Convert strongly typed records into Langfuse v2 `/api/public/ingestion` batch events."""
    events: list[dict[str, Any]] = []

    for trace in traces:
        body: dict[str, Any] = {
            "id": trace.trace_id,
            "name": trace.name,
            "timestamp": trace.timestamp,
        }
        if trace.session_id:
            body["sessionId"] = trace.session_id
        if trace.user_id:
            body["userId"] = trace.user_id
        if trace.tags:
            body["tags"] = trace.tags
        if trace.metadata:
            body["metadata"] = trace.metadata
        if trace.input_data is not None:
            body["input"] = trace.input_data
        if trace.output_data is not None:
            body["output"] = trace.output_data
        events.append(
            {
                "id": str(uuid.uuid4()),
                "type": "trace-create",
                "timestamp": trace.timestamp,
                "body": body,
            }
        )

    for span in spans:
        span_body: dict[str, Any] = {
            "id": span.span_id,
            "traceId": span.trace_id,
            "name": span.name,
            "startTime": span.start_time,
            "endTime": span.end_time,
            "level": span.level,
            "metadata": {**span.metadata, "duration_ms": span.duration_ms},
        }
        if span.parent_observation_id:
            span_body["parentObservationId"] = span.parent_observation_id
        if span.status_message:
            span_body["statusMessage"] = span.status_message
        if span.input_data is not None:
            span_body["input"] = span.input_data
        if span.output_data is not None:
            span_body["output"] = span.output_data
        events.append(
            {
                "id": str(uuid.uuid4()),
                "type": "span-create",
                "timestamp": span.end_time,
                "body": span_body,
            }
        )

    for gen in generations:
        gen_body: dict[str, Any] = {
            "id": gen.generation_id,
            "traceId": gen.trace_id,
            "name": gen.name,
            "model": gen.model,
            "startTime": gen.start_time,
            "endTime": gen.end_time,
            "usage": {
                "input": gen.prompt_tokens,
                "output": gen.completion_tokens,
                "total": gen.total_tokens,
                "unit": "TOKENS",
            },
            "metadata": {
                **gen.metadata,
                "tier": gen.tier,
                "task_type": gen.task_type,
                "node_name": gen.node_name,
                "duration_ms": gen.duration_ms,
            },
        }
        if gen.parent_observation_id:
            gen_body["parentObservationId"] = gen.parent_observation_id
        if gen.input_preview is not None:
            gen_body["input"] = gen.input_preview
        if gen.output_preview is not None:
            gen_body["output"] = gen.output_preview
        events.append(
            {
                "id": str(uuid.uuid4()),
                "type": "generation-create",
                "timestamp": gen.end_time,
                "body": gen_body,
            }
        )

    for score in scores:
        score_body: dict[str, Any] = {
            "id": score.score_id,
            "traceId": score.trace_id,
            "name": score.name,
            "value": score.value,
            "dataType": score.data_type,
        }
        if score.comment:
            score_body["comment"] = score.comment
        events.append(
            {
                "id": str(uuid.uuid4()),
                "type": "score-create",
                "timestamp": score.timestamp,
                "body": score_body,
            }
        )

    return events


class LangfuseHTTPBackend:
    """Direct Langfuse v2 REST Batch Ingestion & Query backend with exponential backoff retry."""

    def __init__(
        self,
        *,
        host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
        project_id: str = "pr-sentinel-project",
        settings: Settings | None = None,
        timeout_sec: float = 5.0,
        max_retries: int = 3,
        retry_base_delay_sec: float = 0.2,
    ) -> None:
        active = settings or get_settings()
        self._host = (host or active.langfuse_host).rstrip("/")
        self._public_key = (
            public_key if public_key is not None else active.langfuse_public_key
        ).strip()
        self._secret_key = (
            secret_key
            if secret_key is not None
            else active.langfuse_secret_key.get_secret_value()
        ).strip()
        self._project_id = project_id
        self._timeout_sec = timeout_sec
        self._max_retries = max(0, max_retries)
        self._retry_base_delay_sec = max(0.0, retry_base_delay_sec)
        self._trust_env = not _is_loopback_url(self._host)

    @property
    def backend_name(self) -> str:
        return "langfuse"

    @property
    def is_configured(self) -> bool:
        return bool(self._host and self._public_key and self._secret_key)

    def build_trace_url(self, trace_id: str) -> str | None:
        return f"{self._host}/project/{self._project_id}/traces/{trace_id}"

    def _post_chunk_with_retry(
        self,
        url: str,
        auth: tuple[str, str],
        chunk: list[dict[str, Any]],
    ) -> tuple[int, int]:
        attempts = self._max_retries + 1
        for attempt in range(attempts):
            try:
                resp = httpx.post(
                    url,
                    auth=auth,
                    json={"batch": chunk},
                    timeout=self._timeout_sec,
                    trust_env=self._trust_env,
                )
            except Exception as exc:
                if attempt < self._max_retries:
                    delay = self._retry_base_delay_sec * (2**attempt)
                    logger.warning(
                        "langfuse_ingestion_retry attempt=%d/%d delay=%.2fs err=%s",
                        attempt + 1,
                        self._max_retries,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                logger.warning("langfuse_ingestion_unreachable host=%s err=%s", self._host, exc)
                return 0, len(chunk)

            if resp.status_code in {200, 201, 207}:
                payload = resp.json()
                ok_items = payload.get("successes") or []
                err_items = payload.get("errors") or []
                if err_items:
                    logger.warning(
                        "langfuse_ingestion_partial_errors count=%d sample=%s",
                        len(err_items),
                        err_items[0],
                    )
                return len(ok_items), len(err_items)

            # Retry only transient 429/5xx statuses; stop immediately on 4xx client/auth errors
            if resp.status_code in _RETRYABLE_HTTP_STATUSES and attempt < self._max_retries:
                delay = self._retry_base_delay_sec * (2**attempt)
                logger.warning(
                    "langfuse_ingestion_http_retry status=%d attempt=%d/%d delay=%.2fs",
                    resp.status_code,
                    attempt + 1,
                    self._max_retries,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            logger.warning(
                "langfuse_ingestion_http_error status=%d body=%s",
                resp.status_code,
                resp.text[:200],
            )
            return 0, len(chunk)

        return 0, len(chunk)

    def ingest_batch(
        self,
        *,
        traces: list[TraceRecord],
        spans: list[SpanRecord],
        generations: list[GenerationRecord],
        scores: list[ScoreRecord],
    ) -> tuple[int, int]:
        events = _build_langfuse_batch_events(
            traces=traces,
            spans=spans,
            generations=generations,
            scores=scores,
        )
        if not events:
            return 0, 0
        if not self.is_configured:
            logger.warning("langfuse_not_configured skipping %d events", len(events))
            return 0, len(events)

        succeeded = 0
        failed = 0
        url = f"{self._host}/api/public/ingestion"
        auth = (self._public_key, self._secret_key)

        for idx in range(0, len(events), _DEFAULT_BATCH_SIZE):
            chunk = events[idx : idx + _DEFAULT_BATCH_SIZE]
            ok_cnt, fail_cnt = self._post_chunk_with_retry(url, auth, chunk)
            succeeded += ok_cnt
            failed += fail_cnt

        return succeeded, failed

    def fetch_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Query a persisted trace (with observations & scores) from Langfuse public API."""
        if not self.is_configured:
            return None
        try:
            resp = httpx.get(
                f"{self._host}/api/public/traces/{trace_id}",
                auth=(self._public_key, self._secret_key),
                timeout=self._timeout_sec,
                trust_env=self._trust_env,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.warning("langfuse_fetch_trace_error trace_id=%s err=%s", trace_id, exc)
        return None


class BoundedAsyncObservabilityBackend:
    """Non-blocking bounded background-queue wrapper preventing latency & OOM on backend outages."""

    def __init__(
        self,
        inner: ObservabilityBackend,
        *,
        max_queue_size: int = 200,
    ) -> None:
        self._inner = inner
        self._queue: queue.Queue[
            tuple[
                list[TraceRecord],
                list[SpanRecord],
                list[GenerationRecord],
                list[ScoreRecord],
            ]
            | None
        ] = queue.Queue(maxsize=max(1, max_queue_size))
        self._stats_lock = threading.Lock()
        self._enqueued_batches = 0
        self._dropped_batches = 0
        self._delivered_events = 0
        self._failed_events = 0
        self._closed = False
        self._worker = threading.Thread(
            target=self._run_worker,
            name="pr-sentinel-observability-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def backend_name(self) -> str:
        return f"async:{self._inner.backend_name}"

    @property
    def dropped_batches(self) -> int:
        with self._stats_lock:
            return self._dropped_batches

    @property
    def delivered_events(self) -> int:
        with self._stats_lock:
            return self._delivered_events

    @property
    def failed_events(self) -> int:
        with self._stats_lock:
            return self._failed_events

    def build_trace_url(self, trace_id: str) -> str | None:
        return self._inner.build_trace_url(trace_id)

    def ingest_batch(
        self,
        *,
        traces: list[TraceRecord],
        spans: list[SpanRecord],
        generations: list[GenerationRecord],
        scores: list[ScoreRecord],
    ) -> tuple[int, int]:
        total = len(traces) + len(spans) + len(generations) + len(scores)
        if total == 0:
            return 0, 0
        if self._closed:
            with self._stats_lock:
                self._dropped_batches += 1
            return 0, total

        try:
            self._queue.put_nowait((list(traces), list(spans), list(generations), list(scores)))
        except queue.Full:
            with self._stats_lock:
                self._dropped_batches += 1
            logger.warning(
                "observability_queue_full backend=%s dropped_events=%d",
                self.backend_name,
                total,
            )
            return 0, total

        with self._stats_lock:
            self._enqueued_batches += 1
        return total, 0

    def _run_worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                traces, spans, generations, scores = item
                ok_cnt, fail_cnt = self._inner.ingest_batch(
                    traces=traces,
                    spans=spans,
                    generations=generations,
                    scores=scores,
                )
                with self._stats_lock:
                    self._delivered_events += ok_cnt
                    self._failed_events += fail_cnt
            except Exception as exc:
                logger.warning("observability_worker_error err=%s", exc)
            finally:
                self._queue.task_done()

    def drain(self, timeout_sec: float = 5.0) -> bool:
        """Wait until all currently queued telemetry batches finish delivering (bounded timeout)."""
        deadline = time.monotonic() + max(0.05, timeout_sec)
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        return self._queue.unfinished_tasks == 0

    def close(self, timeout_sec: float = 5.0) -> None:
        """Drain queued telemetry and gracefully stop the background worker thread."""
        if self._closed:
            return
        self._closed = True
        self.drain(timeout_sec=timeout_sec)
        with contextlib.suppress(queue.Full):
            self._queue.put(None, timeout=1.0)
        self._worker.join(timeout=max(0.5, timeout_sec))


class ReviewTracer:
    """Per-review observability session emitting Trace, Spans, Generations & HITL Scores."""

    def __init__(
        self,
        *,
        trace_id: str,
        session_id: str | None = None,
        user_id: str | None = None,
        backend: ObservabilityBackend | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.session_id = session_id
        self.user_id = user_id
        self._backend: ObservabilityBackend = backend or NoOpObservabilityBackend()
        self._lock = threading.Lock()
        self._traces: list[TraceRecord] = []
        self._spans: list[SpanRecord] = []
        self._generations: list[GenerationRecord] = []
        self._scores: list[ScoreRecord] = []
        self._emitted_trace_nodes = 0
        self._emitted_tool_calls = 0

    @property
    def backend_name(self) -> str:
        return self._backend.backend_name

    @property
    def trace_url(self) -> str | None:
        return self._backend.build_trace_url(self.trace_id)

    def start_trace(
        self,
        *,
        name: str = "pr_sentinel.review",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        input_data: dict[str, Any] | None = None,
    ) -> TraceRecord:
        record = TraceRecord(
            trace_id=self.trace_id,
            name=name,
            session_id=self.session_id,
            user_id=self.user_id,
            tags=list(tags or []),
            metadata=dict(metadata or {}),
            input_data=input_data,
        )
        with self._lock:
            self._traces.append(record)
        return record

    def update_trace_output(
        self,
        output_data: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TraceRecord:
        record = TraceRecord(
            trace_id=self.trace_id,
            name="pr_sentinel.review",
            session_id=self.session_id,
            user_id=self.user_id,
            metadata=dict(metadata or {}),
            output_data=output_data,
        )
        with self._lock:
            self._traces.append(record)
        return record

    def record_node_span(
        self,
        node_name: str,
        *,
        status: str = "ok",
        duration_ms: float = 0.0,
        start_time: str | None = None,
        end_time: str | None = None,
        summary: str = "",
        tool_calls: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SpanRecord:
        if start_time and end_time:
            resolved_start, resolved_end = start_time, end_time
        else:
            end_dt = _utc_now()
            start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
            resolved_start = start_time or _utc_iso(start_dt)
            resolved_end = end_time or _utc_iso(end_dt)

        level: ObservationLevel = (
            "ERROR" if status == "error" else ("WARNING" if status == "degraded" else "DEFAULT")
        )
        span = SpanRecord(
            trace_id=self.trace_id,
            name=f"node.{node_name}",
            start_time=resolved_start,
            end_time=resolved_end,
            duration_ms=round(duration_ms, 2),
            level=level,
            status_message=summary or status,
            output_data={"status": status, "summary": summary, "tool_calls": tool_calls or []},
            metadata={"node": node_name, **(metadata or {})},
        )
        with self._lock:
            self._spans.append(span)
        return span

    def record_tool_span(
        self,
        tool_name: str,
        *,
        server: str,
        status: str = "ok",
        duration_ms: float = 0.0,
        start_time: str | None = None,
        end_time: str | None = None,
        arguments: dict[str, Any] | None = None,
        output_preview: str = "",
        error: str | None = None,
        parent_span_id: str | None = None,
    ) -> SpanRecord:
        if start_time and end_time:
            resolved_start, resolved_end = start_time, end_time
        else:
            end_dt = _utc_now()
            start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
            resolved_start = start_time or _utc_iso(start_dt)
            resolved_end = end_time or _utc_iso(end_dt)

        level: ObservationLevel = (
            "ERROR" if status == "error" else ("WARNING" if status != "ok" else "DEFAULT")
        )
        span = SpanRecord(
            trace_id=self.trace_id,
            parent_observation_id=parent_span_id,
            name=f"mcp.{server}.{tool_name}",
            start_time=resolved_start,
            end_time=resolved_end,
            duration_ms=round(duration_ms, 2),
            level=level,
            status_message=error or status,
            input_data=arguments,
            output_data={"status": status, "preview": output_preview[:500], "error": error},
            metadata={"server": server, "tool_name": tool_name},
        )
        with self._lock:
            self._spans.append(span)
        return span

    def record_generation(
        self,
        *,
        node_name: str,
        task_type: str,
        tier: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        duration_ms: float,
        start_time: str | None = None,
        end_time: str | None = None,
        input_preview: str | None = None,
        output_preview: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GenerationRecord:
        if start_time and end_time:
            resolved_start, resolved_end = start_time, end_time
        else:
            end_dt = _utc_now()
            start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
            resolved_start = start_time or _utc_iso(start_dt)
            resolved_end = end_time or _utc_iso(end_dt)

        gen = GenerationRecord(
            trace_id=self.trace_id,
            name=f"llm.{node_name}.{task_type}",
            model=model,
            tier=tier,
            task_type=task_type,
            node_name=node_name,
            start_time=resolved_start,
            end_time=resolved_end,
            duration_ms=round(duration_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
            input_preview=input_preview[:800] if input_preview else None,
            output_preview=output_preview[:800] if output_preview else None,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._generations.append(gen)
        return gen

    def record_human_feedback_score(self, decision: HumanDecision) -> list[ScoreRecord]:
        """Convert a HITL `HumanDecision` into Langfuse categorical & numeric feedback Scores."""
        numeric_map = {"approve": 1.0, "investigate_more": 0.5, "reject": 0.0}
        comment = f"[{decision.reviewer}] {decision.comment}".strip()
        created: list[ScoreRecord] = [
            ScoreRecord(
                trace_id=self.trace_id,
                name="human_decision",
                value=decision.action,
                data_type="CATEGORICAL",
                comment=comment,
            ),
            ScoreRecord(
                trace_id=self.trace_id,
                name="human_approval_score",
                value=numeric_map.get(decision.action, 0.5),
                data_type="NUMERIC",
                comment=comment,
            ),
        ]
        if decision.false_positive_finding_ids:
            created.append(
                ScoreRecord(
                    trace_id=self.trace_id,
                    name="human_false_positive_count",
                    value=float(len(decision.false_positive_finding_ids)),
                    data_type="NUMERIC",
                    comment="Dismissed IDs: " + ", ".join(decision.false_positive_finding_ids),
                )
            )
        with self._lock:
            self._scores.extend(created)
        return created

    def record_review_outcome(self, report: ReviewReport) -> None:
        """Record final review risk & routing metrics as Trace output and Langfuse Scores."""
        self.update_trace_output(
            {
                "overall_risk": report.overall_risk,
                "findings_count": len(report.findings),
                "suppressed_findings_count": report.suppressed_findings_count,
                "recalled_memories_count": report.recalled_memories_count,
                "sandbox_status": report.sandbox_status,
                "iterations_completed": report.iterations_completed,
                "routing_summary": report.routing_summary,
            }
        )
        outcome_scores: list[ScoreRecord] = [
            ScoreRecord(
                trace_id=self.trace_id,
                name="overall_risk",
                value=report.overall_risk,
                data_type="CATEGORICAL",
                comment=report.executive_summary[:240],
            ),
            ScoreRecord(
                trace_id=self.trace_id,
                name="findings_count",
                value=float(len(report.findings)),
                data_type="NUMERIC",
            ),
        ]
        light_ratio = report.routing_summary.get("light_token_ratio")
        if isinstance(light_ratio, (int, float)):
            outcome_scores.append(
                ScoreRecord(
                    trace_id=self.trace_id,
                    name="light_token_ratio",
                    value=float(light_ratio),
                    data_type="NUMERIC",
                    comment="Share of total tokens handled by light model tier",
                )
            )
        with self._lock:
            self._scores.extend(outcome_scores)

    def sync_graph_state_spans(
        self,
        *,
        execution_trace: list[Any],
        tool_call_log: list[Any],
    ) -> None:
        """Emit Langfuse Spans for any newly completed LangGraph nodes & MCP tool calls."""
        node_span_ids: dict[str, str] = {}
        new_nodes = execution_trace[self._emitted_trace_nodes :]
        for item in new_nodes:
            node_name = str(getattr(item, "node", "unknown"))
            span = self.record_node_span(
                node_name,
                status=str(getattr(item, "status", "ok")),
                duration_ms=float(getattr(item, "duration_ms", 0.0)),
                start_time=getattr(item, "started_at", None),
                end_time=getattr(item, "ended_at", None),
                summary=str(getattr(item, "summary", "")),
                tool_calls=list(getattr(item, "tool_calls", []) or []),
            )
            node_span_ids[node_name] = span.span_id
        self._emitted_trace_nodes = len(execution_trace)

        new_tools = tool_call_log[self._emitted_tool_calls :]
        for rec in new_tools:
            if isinstance(rec, dict):
                tool_name = str(rec.get("tool_name", "unknown"))
                server = str(rec.get("server_name") or rec.get("server") or "mcp")
                parent_node = str(rec.get("node") or "")
                status = str(rec.get("status", "ok"))
                duration_ms = float(rec.get("duration_ms", 0.0))
                tool_start = rec.get("started_at")
                tool_end = rec.get("ended_at")
                arguments = (
                    rec.get("arguments") if isinstance(rec.get("arguments"), dict) else None
                )
                output_preview = str(rec.get("output_preview", ""))
                err_val = rec.get("error_message") or rec.get("error")
                error = str(err_val) if err_val else None
            else:
                tool_name = str(getattr(rec, "tool_name", "unknown"))
                server = str(getattr(rec, "server_name", "mcp"))
                parent_node = str(getattr(rec, "node", ""))
                status = str(getattr(rec, "status", "ok"))
                duration_ms = float(getattr(rec, "duration_ms", 0.0))
                tool_start = getattr(rec, "started_at", None)
                tool_end = getattr(rec, "ended_at", None)
                arguments = None
                output_preview = ""
                err_val = getattr(rec, "error_message", None)
                error = str(err_val) if err_val else None

            self.record_tool_span(
                tool_name,
                server=server,
                status=status,
                duration_ms=duration_ms,
                start_time=str(tool_start) if tool_start else None,
                end_time=str(tool_end) if tool_end else None,
                arguments=arguments,
                output_preview=output_preview,
                error=error,
                parent_span_id=node_span_ids.get(parent_node),
            )
        self._emitted_tool_calls = len(tool_call_log)

    def flush(self) -> ObservabilityFlushSummary:
        """Flush all currently buffered records to the configured backend (idempotent)."""
        with self._lock:
            traces = list(self._traces)
            spans = list(self._spans)
            generations = list(self._generations)
            scores = list(self._scores)
            self._traces.clear()
            self._spans.clear()
            self._generations.clear()
            self._scores.clear()

        total = len(traces) + len(spans) + len(generations) + len(scores)
        succeeded, failed = self._backend.ingest_batch(
            traces=traces,
            spans=spans,
            generations=generations,
            scores=scores,
        )
        return ObservabilityFlushSummary(
            trace_id=self.trace_id,
            trace_url=self.trace_url,
            backend=self._backend.backend_name,
            events_sent=total,
            events_succeeded=succeeded,
            events_failed=failed,
            spans_count=len(spans),
            generations_count=len(generations),
            scores_count=len(scores),
        )


def build_observability_backend(
    settings: Settings | None = None,
    *,
    async_queue: bool = False,
    max_queue_size: int = 200,
) -> ObservabilityBackend:
    """Create `LangfuseHTTPBackend` (optionally wrapped in bounded async queue); else `NoOp`."""
    active = settings or get_settings()
    if not active.langfuse_enabled:
        return NoOpObservabilityBackend()
    backend = LangfuseHTTPBackend(settings=active)
    if not backend.is_configured:
        return NoOpObservabilityBackend()
    if async_queue:
        return BoundedAsyncObservabilityBackend(backend, max_queue_size=max_queue_size)
    return backend


def create_review_tracer(
    trace_id: str,
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    settings: Settings | None = None,
    backend: ObservabilityBackend | None = None,
) -> ReviewTracer:
    """Factory creating a `ReviewTracer` bound to Langfuse or an injected backend."""
    active_backend = backend if backend is not None else build_observability_backend(settings)
    return ReviewTracer(
        trace_id=trace_id,
        session_id=session_id,
        user_id=user_id,
        backend=active_backend,
    )
