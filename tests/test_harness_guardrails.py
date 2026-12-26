"""Unit and fault-injection tests for M8 `harness/guardrails.py`."""

import json
from typing import Any

from pydantic import BaseModel, Field

from pr_sentinel.agent.mcp_client import MCPToolCallResult
from pr_sentinel.agent.state import ToolCallAuditEntry
from pr_sentinel.harness.guardrails import (
    AgentHarness,
    BudgetConfig,
    DoomLoopDetector,
    HardBudgetGuardrail,
    compute_tool_fingerprint,
)
from pr_sentinel.llm.client import LLMResponse, LLMToolCall, LLMUsage


class _DemoSchema(BaseModel):
    risk: str
    score: int = Field(ge=1, le=10)


class _ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.received_messages: list[list[dict[str, Any]]] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        return self._responses.pop(0)


class _FakeMCPManager:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get_openai_tools(self, servers: Any = None) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "find_callers",
                    "description": "Find callers",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: float | None = None,
    ) -> MCPToolCallResult:
        self.calls.append((tool_name, arguments))
        return self._handler(tool_name, arguments)


def test_tool_fingerprint_normalizes_key_order_and_whitespace() -> None:
    fp1 = compute_tool_fingerprint("find_callers", {"b": " foo ", "a": 2})
    fp2 = compute_tool_fingerprint("find_callers", {"a": 2, "b": "foo"})
    fp3 = compute_tool_fingerprint("find_callers", {"a": 3, "b": "foo"})
    assert fp1 == fp2
    assert fp1 != fp3


def test_doom_loop_detector_catches_duplicate_calls_and_consecutive_errors() -> None:
    detector = DoomLoopDetector(repeat_threshold=2)

    s1 = detector.check_before_call("find_callers", {"symbol_name": "foo"})
    assert s1.triggered is False
    s2 = detector.check_before_call("find_callers", {"symbol_name": " foo "})
    assert s2.triggered is True
    assert s2.kind == "duplicate_call"
    assert s2.steering_prompt is not None and "HARNESS STEERING" in s2.steering_prompt

    # Consecutive error no-progress detection
    e1 = detector.record_outcome("get_blame_context", status="tool_error", error_message="bad line")
    assert e1.triggered is False
    e2 = detector.record_outcome("get_blame_context", status="tool_error", error_message="bad line")
    assert e2.triggered is True
    assert e2.kind == "consecutive_errors"
    assert e2.steering_prompt is not None


def test_hard_budget_guardrail_triggers_85_percent_convergence_and_hard_limit() -> None:
    now = [100.0]
    guardrail = HardBudgetGuardrail(
        config=BudgetConfig(
            max_tokens=1_000,
            max_wall_time_sec=100.0,
            max_iterations=4,
            convergence_ratio=0.85,
        ),
        clock=lambda: now[0],
    )

    assert guardrail.check().force_converge is False

    # 860 / 1000 = 86% >= 85% -> force_converge True, hard_exceeded False
    guardrail.record_llm_usage(LLMUsage(prompt_tokens=800, completion_tokens=60, total_tokens=860))
    st = guardrail.check()
    assert st.force_converge is True
    assert st.hard_exceeded is False
    assert st.reason is not None and "tokens" in st.reason

    # Advance wall clock past 100s -> hard_exceeded True
    now[0] = 205.0
    st2 = guardrail.check()
    assert st2.hard_exceeded is True
    assert st2.reason is not None and "wall_time" in st2.reason


async def test_complete_structured_auto_retries_pydantic_validation_error() -> None:
    llm = _ScriptedLLM(
        [
            # Attempt 1: invalid score=99 (violates le=10)
            LLMResponse(
                content=json.dumps({"risk": "high", "score": 99}),
                usage=LLMUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70),
            ),
            # Attempt 2: corrected valid JSON
            LLMResponse(
                content=json.dumps({"risk": "high", "score": 8}),
                usage=LLMUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
        ]
    )
    harness = AgentHarness()

    result, events = await harness.complete_structured(
        llm=llm,
        messages=[{"role": "user", "content": "rate risk"}],
        schema_model=_DemoSchema,
        node_name="triage_planner",
    )

    assert result is not None
    assert result.risk == "high"
    assert result.score == 8
    assert len(events) == 1
    assert events[0].event_type == "schema_retry"
    assert "HARNESS SCHEMA CORRECTION" in llm.received_messages[1][-1]["content"]
    assert harness.budget.total_tokens == 170


async def test_guarded_tool_loop_self_corrects_bad_argument_and_steers_doom_loop() -> None:
    def mcp_handler(tool_name: str, args: dict[str, Any]) -> MCPToolCallResult:
        if args.get("symbol_name") == "wrong_name":
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name="ast-impact",
                status="tool_error",
                error_message="Symbol 'wrong_name' was not found",
            )
        return MCPToolCallResult(
            tool_name=tool_name,
            server_name="ast-impact",
            status="ok",
            content={"nodes": [{"id": "a.py::real_fn"}], "edges": []},
        )

    llm = _ScriptedLLM(
        [
            # Round 1: wrong symbol name -> triggers tool_error + self-correction hint
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="find_callers",
                        arguments={"symbol_name": "wrong_name"},
                    )
                ],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
            ),
            # Round 2: LLM corrects symbol name -> succeeds!
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="find_callers",
                        arguments={"symbol_name": "real_fn"},
                    )
                ],
                usage=LLMUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
            ),
            # Round 3: LLM repeats identical call -> DoomLoopDetector blocks & injects Steering!
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="find_callers",
                        arguments={"symbol_name": " real_fn "},
                    )
                ],
                usage=LLMUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
            ),
            # Round 4: LLM obeys steering prompt and finishes
            LLMResponse(
                content="done",
                usage=LLMUsage(prompt_tokens=140, completion_tokens=10, total_tokens=150),
            ),
        ]
    )
    fake_mcp = _FakeMCPManager(mcp_handler)
    harness = AgentHarness()
    audit_log: list[ToolCallAuditEntry] = []
    called_names: list[str] = []

    results, events = await harness.run_guarded_tool_loop(
        llm=llm,
        mcp_manager=fake_mcp,  # type: ignore[arg-type]
        node_name="impact_analyzer",
        system_prompt="Analyze callers",
        user_prompt="Check real_fn",
        allowed_servers=["ast-impact"],
        audit_log=audit_log,
        called_names=called_names,
        max_rounds=5,
    )

    # Round 3 duplicate call was blocked before hitting MCP!
    assert len(fake_mcp.calls) == 2
    assert len(results) == 2
    assert results[0].status == "tool_error"
    assert results[1].status == "ok"

    event_types = [e.event_type for e in events]
    assert "tool_self_correction" in event_types
    assert "doom_loop_steering" in event_types
    assert any(
        "HARNESS STEERING" in str(m.get("content", ""))
        for m in llm.received_messages[-1]
    )


async def test_guarded_tool_loop_force_converges_when_budget_reached() -> None:
    llm = _ScriptedLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c1", name="find_callers", arguments={"symbol_name": "a"})
                ],
                usage=LLMUsage(prompt_tokens=850, completion_tokens=50, total_tokens=900),
            ),
            # Should NEVER be called because budget hit 90% >= 85% after Round 1!
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="find_callers", arguments={"symbol_name": "b"})
                ],
            ),
        ]
    )
    fake_mcp = _FakeMCPManager(
        lambda name, args: MCPToolCallResult(
            tool_name=name, server_name="ast-impact", status="ok", content={}
        )
    )
    harness = AgentHarness(budget_config=BudgetConfig(max_tokens=1_000, convergence_ratio=0.85))

    results, events = await harness.run_guarded_tool_loop(
        llm=llm,
        mcp_manager=fake_mcp,  # type: ignore[arg-type]
        node_name="impact_analyzer",
        system_prompt="Analyze",
        user_prompt="Run",
        allowed_servers=["ast-impact"],
        audit_log=[],
        called_names=[],
        max_rounds=4,
    )

    assert len(results) == 1
    assert any(e.event_type == "budget_converge" for e in events)
