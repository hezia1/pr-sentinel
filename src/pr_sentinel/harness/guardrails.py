"""Agent Harness execution guardrails: Pydantic retry, tool self-correction, doom loop, budget."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from pr_sentinel.agent.mcp_client import MCPClientManager, MCPToolCallResult
from pr_sentinel.agent.state import GuardrailEvent, GuardrailEventType, ToolCallAuditEntry
from pr_sentinel.config import Settings, get_settings
from pr_sentinel.harness.artifact_offloader import ArtifactError, ArtifactOffloader
from pr_sentinel.harness.context_compressor import ContextWindowCompressor, extract_json_object
from pr_sentinel.llm.client import LLMClient, LLMUsage

TModel = TypeVar("TModel", bound=BaseModel)


class BudgetConfig(BaseModel):
    """Hard budget and loop-control limits enforced by `AgentHarness`."""

    max_iterations: int = Field(default=6, ge=1, le=30)
    max_tokens: int = Field(default=120_000, ge=100)
    max_wall_time_sec: float = Field(default=180.0, gt=0.0)
    convergence_ratio: float = Field(default=0.85, ge=0.5, le=1.0)
    max_tool_retries: int = Field(default=2, ge=0, le=5)
    doom_loop_repeat_threshold: int = Field(default=2, ge=2, le=5)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> BudgetConfig:
        active = settings or get_settings()
        return cls(
            max_iterations=active.harness_max_iterations,
            max_tokens=active.harness_max_tokens,
            max_wall_time_sec=float(active.harness_max_wall_time_sec),
        )


class BudgetStatus(BaseModel):
    """Snapshot of current resource consumption and convergence trigger state."""

    elapsed_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    iterations_used: int = 0
    token_ratio: float = 0.0
    time_ratio: float = 0.0
    iteration_ratio: float = 0.0
    force_converge: bool = False
    hard_exceeded: bool = False
    reason: str | None = None


class HardBudgetGuardrail:
    """Monitors token count, wall-clock time, and review iterations."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or BudgetConfig()
        self._clock = clock or time.monotonic
        self._started_at = self._clock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.iterations_used = 0

    def record_llm_usage(self, usage: LLMUsage) -> None:
        self.prompt_tokens += max(0, usage.prompt_tokens)
        self.completion_tokens += max(0, usage.completion_tokens)
        added_total = usage.total_tokens or (usage.prompt_tokens + usage.completion_tokens)
        self.total_tokens += max(0, added_total)

    def record_iteration(self, iteration_count: int) -> None:
        self.iterations_used = max(self.iterations_used, iteration_count)

    def check(self) -> BudgetStatus:
        elapsed_sec = max(0.0, self._clock() - self._started_at)
        token_ratio = self.total_tokens / self.config.max_tokens
        time_ratio = elapsed_sec / self.config.max_wall_time_sec
        iteration_ratio = self.iterations_used / self.config.max_iterations

        reasons: list[str] = []
        threshold = self.config.convergence_ratio
        if token_ratio >= threshold:
            reasons.append(
                f"tokens {self.total_tokens}/{self.config.max_tokens} ({token_ratio:.0%})"
            )
        if time_ratio >= threshold:
            reasons.append(
                f"wall_time {elapsed_sec:.1f}s/{self.config.max_wall_time_sec:.1f}s "
                f"({time_ratio:.0%})"
            )
        if self.iterations_used >= self.config.max_iterations:
            reasons.append(
                f"iterations {self.iterations_used}/{self.config.max_iterations} (100%)"
            )

        hard_exceeded = (
            token_ratio >= 1.0
            or time_ratio >= 1.0
            or self.iterations_used >= self.config.max_iterations
        )
        force_converge = bool(reasons) or hard_exceeded

        return BudgetStatus(
            elapsed_sec=round(elapsed_sec, 3),
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            iterations_used=self.iterations_used,
            token_ratio=round(token_ratio, 4),
            time_ratio=round(time_ratio, 4),
            iteration_ratio=round(iteration_ratio, 4),
            force_converge=force_converge,
            hard_exceeded=hard_exceeded,
            reason="; ".join(reasons) if reasons else None,
        )


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k).strip(): _normalize_value(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, str):
        return value.strip()
    return value


def compute_tool_fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for `(tool_name, normalized_args)`."""
    normalized = _normalize_value(arguments)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(f"{tool_name.strip()}:{canonical}".encode()).hexdigest()
    return digest[:16]


@dataclass(frozen=True, slots=True)
class DoomLoopSignal:
    """Detection outcome from `DoomLoopDetector` with optional Steering Prompt."""

    triggered: bool
    kind: Literal["duplicate_call", "consecutive_errors"] | None = None
    fingerprint: str = ""
    steering_prompt: str | None = None


class DoomLoopDetector:
    """Detects repetitive identical tool calls or consecutive zero-progress errors."""

    def __init__(self, repeat_threshold: int = 2) -> None:
        self._repeat_threshold = max(2, repeat_threshold)
        self._recent_fingerprints: list[str] = []
        self._consecutive_error_tools: list[tuple[str, str]] = []
        self.trigger_count: int = 0

    def check_before_call(self, tool_name: str, arguments: dict[str, Any]) -> DoomLoopSignal:
        """Check whether issuing `(tool_name, arguments)` repeats prior calls consecutively."""
        fp = compute_tool_fingerprint(tool_name, arguments)
        # Count trailing matches of this exact fingerprint
        trailing = 0
        for prev_fp in reversed(self._recent_fingerprints):
            if prev_fp == fp:
                trailing += 1
            else:
                break

        self._recent_fingerprints.append(fp)
        if trailing + 1 >= self._repeat_threshold:
            self.trigger_count += 1
            steering = (
                f"[HARNESS STEERING] Detected repetitive identical call to '{tool_name}' "
                f"(fingerprint={fp}, repeated {trailing + 1} times). Do NOT repeat this call "
                "with the same arguments. Either switch to a different tool/argument or stop "
                "exploring and summarize using the evidence already collected."
            )
            return DoomLoopSignal(
                triggered=True,
                kind="duplicate_call",
                fingerprint=fp,
                steering_prompt=steering,
            )
        return DoomLoopSignal(triggered=False, fingerprint=fp)

    def record_outcome(
        self,
        tool_name: str,
        *,
        status: str,
        error_message: str | None = None,
    ) -> DoomLoopSignal:
        """Track consecutive tool failures with no new progress and emit steering if stuck."""
        if status == "ok":
            self._consecutive_error_tools.clear()
            return DoomLoopSignal(triggered=False)

        if status in {"tool_error", "timeout"}:
            err_sig = (error_message or status)[:120].strip()
            self._consecutive_error_tools.append((tool_name, err_sig))
            trailing = 0
            for prev_tool, _ in reversed(self._consecutive_error_tools):
                if prev_tool == tool_name:
                    trailing += 1
                else:
                    break
            if trailing >= self._repeat_threshold:
                self.trigger_count += 1
                steering = (
                    f"[HARNESS STEERING] Tool '{tool_name}' failed {trailing} times in a row "
                    f"without new progress (last error: {err_sig}). Stop retrying this tool and "
                    "proceed with an alternative investigation path or finalize your findings."
                )
                return DoomLoopSignal(
                    triggered=True,
                    kind="consecutive_errors",
                    steering_prompt=steering,
                )
        return DoomLoopSignal(triggered=False)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic ValidationError into a compact, actionable single-paragraph hint."""
    parts: list[str] = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "root"
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts)


class AgentHarness:
    """Unified runtime harness wrapping LLM calls and MCP tool loops with safety guardrails."""

    def __init__(
        self,
        *,
        budget_config: BudgetConfig | None = None,
        clock: Callable[[], float] | None = None,
        offloader: ArtifactOffloader | None = None,
        compressor: ContextWindowCompressor | None = None,
    ) -> None:
        self.budget = HardBudgetGuardrail(config=budget_config, clock=clock)
        self.offloader = offloader or ArtifactOffloader()
        self.compressor = compressor or ContextWindowCompressor()
        self.events: list[GuardrailEvent] = []

    def record_event(
        self,
        *,
        event_type: GuardrailEventType,
        node: str,
        detail: str,
        action_taken: str,
    ) -> GuardrailEvent:
        event = GuardrailEvent(
            event_type=event_type,
            node=node,
            detail=detail,
            action_taken=action_taken,
        )
        self.events.append(event)
        return event

    async def complete_structured(
        self,
        *,
        llm: LLMClient,
        messages: list[dict[str, Any]],
        schema_model: type[TModel],
        node_name: str,
        model: str | None = None,
    ) -> tuple[TModel | None, list[GuardrailEvent]]:
        """Invoke LLM expecting JSON matching `schema_model`, with 1 local self-correction retry."""
        local_events: list[GuardrailEvent] = []
        budget_state = self.budget.check()
        if budget_state.hard_exceeded:
            ev = self.record_event(
                event_type="budget_exceeded",
                node=node_name,
                detail=f"Hard budget exceeded before LLM call: {budget_state.reason}",
                action_taken="skipped_llm_call",
            )
            local_events.append(ev)
            return None, local_events

        working_messages = list(messages)
        for attempt in range(2):
            response = await llm.complete(working_messages, model=model, json_mode=True)
            self.budget.record_llm_usage(response.usage)
            parsed = extract_json_object(response.content)
            if parsed is None:
                error_feedback = "Response did not contain a valid JSON object."
            else:
                try:
                    return schema_model.model_validate(parsed), local_events
                except ValidationError as exc:
                    error_feedback = _format_validation_error(exc)

            if attempt == 0:
                ev = self.record_event(
                    event_type="schema_retry",
                    node=node_name,
                    detail=f"Pydantic schema validation failed for {schema_model.__name__}: "
                    f"{error_feedback}",
                    action_taken="triggered_local_schema_retry",
                )
                local_events.append(ev)
                working_messages.append({"role": "assistant", "content": response.content[:1500]})
                working_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[HARNESS SCHEMA CORRECTION] Your previous JSON failed "
                            f"{schema_model.__name__} validation: {error_feedback}. "
                            "Return ONLY a corrected JSON object matching the required schema."
                        ),
                    }
                )

        return None, local_events

    async def run_guarded_tool_loop(
        self,
        *,
        llm: LLMClient,
        mcp_manager: MCPClientManager,
        node_name: str,
        system_prompt: str,
        user_prompt: str,
        allowed_servers: list[str],
        audit_log: list[ToolCallAuditEntry],
        called_names: list[str],
        max_rounds: int = 4,
    ) -> tuple[list[MCPToolCallResult], list[GuardrailEvent]]:
        """Run a harnessed ReAct tool loop with doom-loop steering, error retry, and budget cap."""
        local_events: list[GuardrailEvent] = []
        if not llm.is_configured:
            return [], local_events

        tools = mcp_manager.get_openai_tools(servers=allowed_servers)
        if not tools:
            return [], local_events

        # Expose lightweight local `read_artifact` tool alongside MCP tools (PRD 4.5)
        all_tools = [*tools, self.offloader.get_read_artifact_openai_schema()]

        detector = DoomLoopDetector(repeat_threshold=self.budget.config.doom_loop_repeat_threshold)
        per_tool_retries: dict[str, int] = {}
        max_retries = self.budget.config.max_tool_retries

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        collected: list[MCPToolCallResult] = []

        for _ in range(max_rounds):
            budget_status = self.budget.check()
            if budget_status.force_converge:
                ev = self.record_event(
                    event_type="budget_converge",
                    node=node_name,
                    detail=f"Budget threshold reached in tool loop: {budget_status.reason}",
                    action_taken="forced_loop_convergence",
                )
                local_events.append(ev)
                break

            comp = self.compressor.compress(messages)
            if comp.compressed:
                messages = comp.messages
                ev = self.record_event(
                    event_type="context_compressed",
                    node=node_name,
                    detail=(
                        f"Evicted {comp.evicted_count} older message(s): "
                        f"{comp.original_tokens} -> {comp.compressed_tokens} est. tokens"
                    ),
                    action_taken="applied_sliding_window_compression",
                )
                local_events.append(ev)

            response = await llm.complete(messages, tools=all_tools)
            self.budget.record_llm_usage(response.usage)
            if not response.tool_calls:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            steering_messages: list[str] = []
            force_break = False

            for tc in response.tool_calls:
                pre_signal = detector.check_before_call(tc.name, tc.arguments)
                if pre_signal.triggered and pre_signal.steering_prompt:
                    ev = self.record_event(
                        event_type="doom_loop_steering",
                        node=node_name,
                        detail=(
                            f"Duplicate call blocked for '{tc.name}' "
                            f"(fp={pre_signal.fingerprint})"
                        ),
                        action_taken="injected_steering_prompt",
                    )
                    local_events.append(ev)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(
                                {
                                    "status": "blocked_by_doom_loop_detector",
                                    "message": pre_signal.steering_prompt,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    steering_messages.append(pre_signal.steering_prompt)
                    if detector.trigger_count >= 2:
                        force_break = True
                    continue

                if tc.name == "read_artifact":
                    called_names.append("read_artifact")
                    try:
                        read_res = self.offloader.read_artifact(
                            artifact_id=str(tc.arguments.get("artifact_id", "")),
                            start_line=int(tc.arguments.get("start_line", 1)),
                            end_line=(
                                int(tc.arguments["end_line"])
                                if tc.arguments.get("end_line") is not None
                                else None
                            ),
                        )
                        ev = self.record_event(
                            event_type="artifact_read",
                            node=node_name,
                            detail=(
                                f"Read {read_res.artifact_id} "
                                f"L{read_res.start_line}-{read_res.end_line}/{read_res.total_lines}"
                            ),
                            action_taken="returned_artifact_slice",
                        )
                        local_events.append(ev)
                        local_payload = read_res.model_dump_json()
                    except (ArtifactError, ValueError, TypeError) as exc:
                        local_payload = json.dumps(
                            {"status": "tool_error", "error": str(exc)},
                            ensure_ascii=False,
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": local_payload,
                        }
                    )
                    continue

                call_result = await mcp_manager.call_tool(tc.name, tc.arguments)
                called_names.append(tc.name)
                audit_log.append(
                    ToolCallAuditEntry(
                        node=node_name,
                        tool_name=tc.name,
                        server_name=call_result.server_name,
                        status=call_result.status,
                        duration_ms=call_result.duration_ms,
                        started_at=call_result.started_at,
                        ended_at=call_result.ended_at,
                        is_degraded=call_result.is_degraded,
                        error_message=call_result.error_message,
                    )
                )
                collected.append(call_result)

                if call_result.status == "tool_error":
                    used = per_tool_retries.get(tc.name, 0) + 1
                    per_tool_retries[tc.name] = used
                    remaining = max(0, max_retries - used)
                    compact_error = (call_result.error_message or "tool error")[:300]
                    ev = self.record_event(
                        event_type="tool_self_correction",
                        node=node_name,
                        detail=f"Tool '{tc.name}' returned error ({compact_error}); "
                        f"attempt {used}/{max_retries}",
                        action_taken=(
                            "fed_structured_error_for_retry"
                            if remaining > 0
                            else "retry_budget_exhausted"
                        ),
                    )
                    local_events.append(ev)
                    tool_payload = json.dumps(
                        {
                            "status": "tool_error",
                            "error": compact_error,
                            "retries_remaining": remaining,
                            "instruction": (
                                "Fix the invalid argument based on the error message and retry."
                                if remaining > 0
                                else "Retry limit reached for this tool; switch strategy or finish."
                            ),
                        },
                        ensure_ascii=False,
                    )
                elif call_result.status == "degraded":
                    tool_payload = json.dumps(
                        {
                            "status": "degraded",
                            "error": (call_result.error_message or "server degraded")[:300],
                            "instruction": "Server is degraded; do not retry this tool.",
                        },
                        ensure_ascii=False,
                    )
                elif call_result.content is not None:
                    raw_serialized = (
                        call_result.content
                        if isinstance(call_result.content, str)
                        else json.dumps(call_result.content, ensure_ascii=False)
                    )
                    tool_payload, offloaded_ref = self.offloader.maybe_offload(
                        tc.name,
                        raw_serialized,
                    )
                    if offloaded_ref is not None:
                        ev = self.record_event(
                            event_type="artifact_offloaded",
                            node=node_name,
                            detail=(
                                f"Offloaded '{tc.name}' ({offloaded_ref.estimated_tokens} est. "
                                f"tokens, {offloaded_ref.total_lines} lines) -> "
                                f"{offloaded_ref.artifact_id}"
                            ),
                            action_taken="replaced_with_summary_and_artifact_id",
                        )
                        local_events.append(ev)
                else:
                    tool_payload = call_result.error_message or call_result.status

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_payload,
                    }
                )

                post_signal = detector.record_outcome(
                    tc.name,
                    status=call_result.status,
                    error_message=call_result.error_message,
                )
                if post_signal.triggered and post_signal.steering_prompt:
                    ev = self.record_event(
                        event_type="doom_loop_steering",
                        node=node_name,
                        detail=f"Consecutive errors detected on '{tc.name}'",
                        action_taken="injected_steering_prompt",
                    )
                    local_events.append(ev)
                    steering_messages.append(post_signal.steering_prompt)

            if steering_messages:
                messages.append({"role": "user", "content": "\n".join(steering_messages)})

            if force_break:
                break

        return collected, local_events
