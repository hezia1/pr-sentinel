"""Strong/light model tier routing for PR-Sentinel LLM workloads (M11)."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.llm.client import LLMClient, LLMResponse, OpenAICompatibleLLMClient

logger = logging.getLogger(__name__)


class GenerationRecorder(Protocol):
    """Minimal protocol implemented by `ReviewTracer` for LLM generation telemetry."""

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
    ) -> Any: ...

ModelTier = Literal["strong", "light"]
TaskType = Literal[
    "triage_planning",
    "skeptic_review",
    "impact_reasoning",
    "report_synthesis",
    "context_summary",
    "log_extraction",
    "format_conversion",
]

DEFAULT_TASK_TIER_MAP: dict[TaskType, ModelTier] = {
    "triage_planning": "strong",
    "skeptic_review": "strong",
    "impact_reasoning": "strong",
    "report_synthesis": "light",
    "context_summary": "light",
    "log_extraction": "light",
    "format_conversion": "light",
}


class RoutingLogEntry(BaseModel):
    """Audit record for a single routed LLM call."""

    task_type: TaskType
    node_name: str
    tier: ModelTier
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_ms: float = 0.0


class RoutingSummary(BaseModel):
    """Aggregated strong vs. light routing statistics across a PR review run."""

    strong_model: str
    light_model: str
    strong_calls: int = 0
    light_calls: int = 0
    strong_tokens: int = 0
    light_tokens: int = 0
    total_tokens: int = 0
    light_call_ratio: float = 0.0
    light_token_ratio: float = 0.0
    entries: list[RoutingLogEntry] = Field(default_factory=list)


class TaskScopedLLMClient:
    """`LLMClient` adapter bound to a fixed `(task_type, node_name)` routed via `ModelRouter`."""

    def __init__(
        self,
        router: ModelRouter,
        *,
        task_type: TaskType,
        node_name: str,
    ) -> None:
        self._router = router
        self._task_type: TaskType = task_type
        self._node_name = node_name

    @property
    def is_configured(self) -> bool:
        return self._router.is_configured

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        return await self._router.complete_for_task(
            self._task_type,
            messages,
            node_name=self._node_name,
            model_override=model,
            tools=tools,
            json_mode=json_mode,
            temperature=temperature,
        )


class ModelRouter:
    """Routes high-reasoning tasks to strong models and summarization/formatting to light models."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        strong_client: LLMClient | None = None,
        light_client: LLMClient | None = None,
        strong_model: str | None = None,
        light_model: str | None = None,
        task_tier_map: dict[TaskType, ModelTier] | None = None,
        tracer: GenerationRecorder | None = None,
    ) -> None:
        active_settings = settings or get_settings()
        self.strong_model = strong_model or active_settings.llm_strong_model
        self.light_model = light_model or active_settings.llm_light_model
        self._task_tier_map: dict[TaskType, ModelTier] = {
            **DEFAULT_TASK_TIER_MAP,
            **(task_tier_map or {}),
        }
        self._strong_client: LLMClient = (
            strong_client
            if strong_client is not None
            else OpenAICompatibleLLMClient(
                settings=active_settings,
                default_model=self.strong_model,
            )
        )
        self._light_client: LLMClient = (
            light_client if light_client is not None else self._strong_client
        )
        self._tracer: GenerationRecorder | None = tracer
        self._entries: list[RoutingLogEntry] = []

    def set_tracer(self, tracer: GenerationRecorder | None) -> None:
        """Attach or detach an observability tracer (e.g. `ReviewTracer`) for LLM telemetry."""
        self._tracer = tracer

    @property
    def is_configured(self) -> bool:
        return self._strong_client.is_configured or self._light_client.is_configured

    @property
    def entries(self) -> list[RoutingLogEntry]:
        return list(self._entries)

    def resolve_model(self, task_type: TaskType) -> tuple[ModelTier, str]:
        """Resolve `(tier, model_name)` for a given `TaskType`."""
        tier = self._task_tier_map.get(task_type, "strong")
        model = self.strong_model if tier == "strong" else self.light_model
        return tier, model

    def for_task(self, task_type: TaskType, *, node_name: str) -> TaskScopedLLMClient:
        """Create an `LLMClient`-compatible view that routes calls for a specific node/task."""
        return TaskScopedLLMClient(self, task_type=task_type, node_name=node_name)

    async def complete_for_task(
        self,
        task_type: TaskType,
        messages: list[dict[str, Any]],
        *,
        node_name: str,
        model_override: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """Dispatch an LLM call to the appropriate strong/light tier and log routing telemetry."""
        tier, resolved_model = self.resolve_model(task_type)
        target_model = model_override or resolved_model
        client = self._strong_client if tier == "strong" else self._light_client

        start = time.perf_counter()
        started_at = datetime.now(tz=UTC).isoformat()
        response = await client.complete(
            messages,
            model=target_model,
            tools=tools,
            json_mode=json_mode,
            temperature=temperature,
        )
        ended_at = datetime.now(tz=UTC).isoformat()
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        usage = response.usage
        total_tokens = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
        entry = RoutingLogEntry(
            task_type=task_type,
            node_name=node_name,
            tier=tier,
            model=response.model or target_model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=total_tokens,
            duration_ms=duration_ms,
        )
        self._entries.append(entry)
        if self._tracer is not None:
            input_preview = (
                str(messages[-1].get("content", ""))[:500] if messages else None
            )
            self._tracer.record_generation(
                node_name=node_name,
                task_type=task_type,
                tier=tier,
                model=entry.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=total_tokens,
                duration_ms=duration_ms,
                start_time=started_at,
                end_time=ended_at,
                input_preview=input_preview,
                output_preview=response.content[:500] if response.content else None,
            )
        logger.info(
            "model_router node=%s task=%s tier=%s model=%s tokens=%d latency_ms=%.1f",
            node_name,
            task_type,
            tier,
            entry.model,
            total_tokens,
            duration_ms,
        )
        return response

    def get_summary(self) -> RoutingSummary:
        """Aggregate strong vs. light call counts and token shares."""
        strong_calls = sum(1 for e in self._entries if e.tier == "strong")
        light_calls = sum(1 for e in self._entries if e.tier == "light")
        strong_tokens = sum(e.total_tokens for e in self._entries if e.tier == "strong")
        light_tokens = sum(e.total_tokens for e in self._entries if e.tier == "light")
        total_calls = strong_calls + light_calls
        total_tokens = strong_tokens + light_tokens

        return RoutingSummary(
            strong_model=self.strong_model,
            light_model=self.light_model,
            strong_calls=strong_calls,
            light_calls=light_calls,
            strong_tokens=strong_tokens,
            light_tokens=light_tokens,
            total_tokens=total_tokens,
            light_call_ratio=round(light_calls / total_calls, 4) if total_calls else 0.0,
            light_token_ratio=round(light_tokens / total_tokens, 4) if total_tokens else 0.0,
            entries=list(self._entries),
        )
