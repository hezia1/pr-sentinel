"""Langfuse v2 full-chain observability: Trace, Span, Generation & HITL Score telemetry (M13)."""

from __future__ import annotations

import logging
import threading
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
    """Direct Langfuse v2 REST Batch Ingestion & Query backend over `httpx` (fail-open)."""

    def __init__(
        self,
        *,
        host: str | None = None,
        public_key: str | None = None,
        secret_key: str | None = None,
        project_id: str = "pr-sentinel-project",
        settings: Settings | None = None,
        timeout_sec: float = 5.0,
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
        self._trust_env = not _is_loopback_url(self._host)

    @property
    def backend_name(self) -> str:
        return "langfuse"

    @property
    def is_configured(self) -> bool:
        return bool(self._host and self._public_key and self._secret_key)

    def build_trace_url(self, trace_id: str) -> str | None:
        return f"{self._host}/project/{self._project_id}/traces/{trace_id}"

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
            try:
                resp = httpx.post(
                    url,
                    auth=auth,
                    json={"batch": chunk},
                    timeout=self._timeout_sec,
                    trust_env=self._trust_env,
                )
                if resp.status_code in {200, 201, 207}:
                    payload = resp.json()
                    ok_items = payload.get("successes") or []
                    err_items = payload.get("errors") or []
                    succeeded += len(ok_items)
                    failed += len(err_items)
                    if err_items:
                        logger.warning(
                            "langfuse_ingestion_partial_errors count=%d sample=%s",
                            len(err_items),
                            err_items[0],
                        )
                else:
                    logger.warning(
                        "langfuse_ingestion_http_error status=%d body=%s",
                        resp.status_code,
                        resp.text[:200],
                    )
                    failed += len(chunk)
            except Exception as exc:
                logger.warning("langfuse_ingestion_unreachable host=%s err=%s", self._host, exc)
                failed += len(chunk)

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
        summary: str = "",
        tool_calls: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SpanRecord:
        end_dt = _utc_now()
        start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
        level: ObservationLevel = (
            "ERROR" if status == "error" else ("WARNING" if status == "degraded" else "DEFAULT")
        )
        span = SpanRecord(
            trace_id=self.trace_id,
            name=f"node.{node_name}",
            start_time=_utc_iso(start_dt),
            end_time=_utc_iso(end_dt),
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
        arguments: dict[str, Any] | None = None,
        output_preview: str = "",
        error: str | None = None,
        parent_span_id: str | None = None,
    ) -> SpanRecord:
        end_dt = _utc_now()
        start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
        level: ObservationLevel = (
            "ERROR" if status == "error" else ("WARNING" if status != "ok" else "DEFAULT")
        )
        span = SpanRecord(
            trace_id=self.trace_id,
            parent_observation_id=parent_span_id,
            name=f"mcp.{server}.{tool_name}",
            start_time=_utc_iso(start_dt),
            end_time=_utc_iso(end_dt),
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
        input_preview: str | None = None,
        output_preview: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GenerationRecord:
        end_dt = _utc_now()
        start_dt = end_dt - timedelta(milliseconds=max(0.0, duration_ms))
        gen = GenerationRecord(
            trace_id=self.trace_id,
            name=f"llm.{node_name}.{task_type}",
            model=model,
            tier=tier,
            task_type=task_type,
            node_name=node_name,
            start_time=_utc_iso(start_dt),
            end_time=_utc_iso(end_dt),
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
                arguments = None
                output_preview = ""
                err_val = getattr(rec, "error_message", None)
                error = str(err_val) if err_val else None

            self.record_tool_span(
                tool_name,
                server=server,
                status=status,
                duration_ms=duration_ms,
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
) -> ObservabilityBackend:
    """Create `LangfuseHTTPBackend` when enabled and configured; otherwise `NoOp`."""
    active = settings or get_settings()
    if not active.langfuse_enabled:
        return NoOpObservabilityBackend()
    backend = LangfuseHTTPBackend(settings=active)
    if backend.is_configured:
        return backend
    return NoOpObservabilityBackend()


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
