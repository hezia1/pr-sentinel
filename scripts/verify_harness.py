"""Fault-injection demonstration script for M8 Agent Harness guardrails & reflection loop."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from pr_sentinel.agent.mcp_client import MCPToolCallResult
from pr_sentinel.harness.guardrails import AgentHarness, BudgetConfig
from pr_sentinel.llm.client import LLMResponse, LLMToolCall, LLMUsage


class _DemoTriage(BaseModel):
    summary: str
    risk_score: int = Field(ge=1, le=10)


class _FaultInjectionLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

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
        return self._responses.pop(0)


class _FaultInjectionMCP:
    def get_openai_tools(self, servers: Any = None) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "find_callers",
                    "description": "Trace cross-file callers",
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
        if arguments.get("symbol_name") == "bad_sym":
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name="ast-impact",
                status="tool_error",
                error_message="Symbol 'bad_sym' was not found",
            )
        return MCPToolCallResult(
            tool_name=tool_name,
            server_name="ast-impact",
            status="ok",
            content={"nodes": [{"id": "src/app.py::good_sym"}], "edges": []},
        )


async def _run_demo() -> int:
    console = Console()
    harness = AgentHarness(
        budget_config=BudgetConfig(max_tokens=1_000, convergence_ratio=0.85, max_iterations=6)
    )

    # 1. Pydantic ValidationError -> automatic local self-correction retry
    schema_llm = _FaultInjectionLLM(
        [
            LLMResponse(
                content=json.dumps({"summary": "bad", "risk_score": 999}),
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            LLMResponse(
                content=json.dumps({"summary": "corrected triage", "risk_score": 7}),
                usage=LLMUsage(prompt_tokens=120, completion_tokens=20, total_tokens=140),
            ),
        ]
    )
    triage_obj, _ = await harness.complete_structured(
        llm=schema_llm,
        messages=[{"role": "user", "content": "triage PR"}],
        schema_model=_DemoTriage,
        node_name="triage_planner",
    )
    console.print(f"[bold green]1. Schema Retry Recovered:[/bold green] {triage_obj}")

    # 2 & 3. Tool arg error self-correction + Doom Loop duplicate steering + Budget 85% converge
    loop_llm = _FaultInjectionLLM(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c1", name="find_callers", arguments={"symbol_name": "bad_sym"})
                ],
                usage=LLMUsage(prompt_tokens=150, completion_tokens=30, total_tokens=180),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="find_callers", arguments={"symbol_name": "good_sym"})
                ],
                usage=LLMUsage(prompt_tokens=180, completion_tokens=30, total_tokens=210),
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="find_callers",
                        arguments={"symbol_name": " good_sym "},
                    )
                ],
                usage=LLMUsage(prompt_tokens=220, completion_tokens=30, total_tokens=250),
            ),
            # Budget now at 900/1000 = 90% >= 85% -> loop forces convergence before Round 4!
            LLMResponse(content="should not execute"),
        ]
    )
    await harness.run_guarded_tool_loop(
        llm=loop_llm,
        mcp_manager=_FaultInjectionMCP(),  # type: ignore[arg-type]
        node_name="impact_analyzer",
        system_prompt="Analyze callers",
        user_prompt="Check good_sym",
        allowed_servers=["ast-impact"],
        audit_log=[],
        called_names=[],
        max_rounds=5,
    )

    table = Table(title="M8 AgentHarness Guardrail Events (Fault-Injection Verification)")
    table.add_column("Event Type", style="bold cyan")
    table.add_column("Node")
    table.add_column("Action Taken", style="green")
    table.add_column("Detail")
    for ev in harness.events:
        table.add_row(ev.event_type, ev.node, ev.action_taken, ev.detail)
    console.print(table)
    console.print(f"[bold]Final Budget Status:[/bold] {harness.budget.check().model_dump()}")
    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    sys.exit(main())
