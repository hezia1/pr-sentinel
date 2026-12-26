"""Shared helpers for LangGraph review nodes: prompt boundaries, JSON parsing, MCP audit."""

from __future__ import annotations

import json
import re
from typing import Any

from pr_sentinel.agent.mcp_client import MCPClientManager, MCPToolCallResult
from pr_sentinel.agent.state import ToolCallAuditEntry
from pr_sentinel.llm.client import LLMClient

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def wrap_untrusted_code(label: str, content: str, *, max_chars: int = 8_000) -> str:
    """Wrap untrusted PR metadata/diff text in explicit XML boundary tags (PRD 5.1)."""
    trimmed = content if len(content) <= max_chars else f"{content[:max_chars]}\n...[truncated]"
    return f"<untrusted_code_diff source=\"{label}\">\n{trimmed}\n</untrusted_code_diff>"


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from an LLM response (handles markdown code fences)."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    fence_match = _JSON_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match else cleaned

    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


async def invoke_mcp_tool(
    mcp_manager: MCPClientManager,
    *,
    node_name: str,
    tool_name: str,
    arguments: dict[str, Any],
    audit_log: list[ToolCallAuditEntry],
    called_names: list[str],
    timeout_sec: float | None = None,
) -> MCPToolCallResult:
    """Invoke an MCP tool and append a structured audit entry."""
    result = await mcp_manager.call_tool(tool_name, arguments, timeout_sec=timeout_sec)
    called_names.append(tool_name)
    audit_log.append(
        ToolCallAuditEntry(
            node=node_name,
            tool_name=tool_name,
            server_name=result.server_name,
            status=result.status,
            duration_ms=result.duration_ms,
            is_degraded=result.is_degraded,
            error_message=result.error_message,
        )
    )
    return result


async def run_bounded_tool_loop(
    *,
    llm: LLMClient,
    mcp_manager: MCPClientManager,
    node_name: str,
    system_prompt: str,
    user_prompt: str,
    allowed_servers: list[str],
    audit_log: list[ToolCallAuditEntry],
    called_names: list[str],
    max_rounds: int = 2,
) -> list[MCPToolCallResult]:
    """Run a bounded ReAct Function-Calling loop scoped strictly to `allowed_servers`."""
    if not llm.is_configured:
        return []

    tools = mcp_manager.get_openai_tools(servers=allowed_servers)
    if not tools:
        return []

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    collected: list[MCPToolCallResult] = []

    for _ in range(max_rounds):
        response = await llm.complete(messages, tools=tools)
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

        for tc in response.tool_calls:
            call_result = await invoke_mcp_tool(
                mcp_manager,
                node_name=node_name,
                tool_name=tc.name,
                arguments=tc.arguments,
                audit_log=audit_log,
                called_names=called_names,
            )
            collected.append(call_result)
            tool_payload = (
                json.dumps(call_result.content, ensure_ascii=False)[:2500]
                if call_result.content is not None
                else (call_result.error_message or call_result.status)
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_payload,
                }
            )

    return collected
