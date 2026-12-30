"""Unified MCP Client Manager bridging all PR-Sentinel MCP servers to the Agent layer."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

ServerState = Literal["connected", "degraded", "disconnected"]
ToolCallStatus = Literal["ok", "tool_error", "timeout", "degraded"]


class MCPServerConfig(BaseModel):
    """Configuration for launching and managing a single stdio MCP server."""

    name: str = Field(min_length=1)
    command: str = Field(default_factory=lambda: sys.executable)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    optional: bool = False
    startup_timeout_sec: float = Field(default=15.0, gt=0.0, le=120.0)
    call_timeout_sec: float = Field(default=60.0, gt=0.0, le=600.0)


class MCPServerStatus(BaseModel):
    """Runtime health and degradation status for a managed MCP server."""

    name: str
    state: ServerState = "disconnected"
    tool_count: int = Field(default=0, ge=0)
    tools: list[str] = Field(default_factory=list)
    degraded_reason: str | None = None
    protocol_version: str | None = None
    server_version: str | None = None


class DiscoveredMCPTool(BaseModel):
    """Normalized metadata for a dynamically discovered MCP tool."""

    server_name: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] | None = None
    read_only: bool = True

    def to_openai_tool_schema(self) -> dict[str, Any]:
        """Convert this MCP tool into an OpenAI-compatible Function Calling tool schema."""
        params: dict[str, Any] = dict(self.input_schema) if self.input_schema else {}
        if params.get("type") != "object":
            params["type"] = "object"
        params.setdefault("properties", {})
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or f"MCP tool '{self.name}' ({self.server_name})",
                "parameters": params,
            },
        }


class MCPToolCallResult(BaseModel):
    """Structured outcome of invoking an MCP tool through `MCPClientManager`."""

    tool_name: str
    server_name: str
    status: ToolCallStatus
    content: Any = None
    raw_text: str = ""
    error_message: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    started_at: str | None = None
    ended_at: str | None = None
    is_degraded: bool = False


@dataclass(slots=True)
class _ManagedServerConnection:
    config: MCPServerConfig
    stack: AsyncExitStack
    session: ClientSession
    in_flight_semaphore: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(8))
    lifecycle_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def default_mcp_server_configs(python_executable: str | None = None) -> list[MCPServerConfig]:
    """Return default configurations for the 3 core PR-Sentinel MCP servers."""
    py = python_executable or sys.executable
    return [
        MCPServerConfig(
            name="git-archaeology",
            command=py,
            args=["-m", "pr_sentinel.mcp_servers.git_archaeology"],
            optional=False,
            startup_timeout_sec=15.0,
            call_timeout_sec=30.0,
        ),
        MCPServerConfig(
            name="ast-impact",
            command=py,
            args=["-m", "pr_sentinel.mcp_servers.ast_impact"],
            optional=False,
            startup_timeout_sec=15.0,
            call_timeout_sec=30.0,
        ),
        MCPServerConfig(
            name="docker-sandbox",
            command=py,
            args=["-m", "pr_sentinel.mcp_servers.docker_sandbox"],
            optional=True,
            startup_timeout_sec=15.0,
            call_timeout_sec=90.0,
        ),
    ]


def _extract_mcp_payload(result: CallToolResult) -> tuple[Any, str]:
    """Extract structured JSON content and raw text from an MCP `CallToolResult`."""
    text_chunks = [
        block.text for block in result.content if isinstance(block, TextContent)
    ]
    raw_text = "\n".join(text_chunks).strip()

    if result.structuredContent is not None:
        return result.structuredContent, raw_text

    if raw_text:
        try:
            return json.loads(raw_text), raw_text
        except json.JSONDecodeError:
            return raw_text, raw_text

    return None, ""


def _tool_to_discovered(server_name: str, tool: Tool) -> DiscoveredMCPTool:
    read_only = True
    if tool.annotations is not None and tool.annotations.readOnlyHint is not None:
        read_only = bool(tool.annotations.readOnlyHint)

    input_schema = dict(tool.inputSchema) if isinstance(tool.inputSchema, dict) else {}
    output_schema = (
        dict(tool.outputSchema) if isinstance(tool.outputSchema, dict) else None
    )

    return DiscoveredMCPTool(
        server_name=server_name,
        name=tool.name,
        description=(tool.description or "").strip(),
        input_schema=input_schema,
        output_schema=output_schema,
        read_only=read_only,
    )


class MCPClientManager:
    """Manages connections, dynamic tool discovery, timeouts, and degradation across MCP servers."""

    def __init__(
        self,
        server_configs: Sequence[MCPServerConfig] | None = None,
        *,
        strict_required_servers: bool = False,
        max_in_flight_per_server: int = 8,
    ) -> None:
        configs = (
            list(server_configs)
            if server_configs is not None
            else default_mcp_server_configs()
        )
        seen_names: set[str] = set()
        for cfg in configs:
            if cfg.name in seen_names:
                raise ValueError(f"Duplicate MCP server name in configuration: '{cfg.name}'.")
            seen_names.add(cfg.name)

        self._configs: dict[str, MCPServerConfig] = {cfg.name: cfg for cfg in configs}
        self._strict_required = strict_required_servers
        self._max_in_flight_per_server = max(1, max_in_flight_per_server)
        self._connections: dict[str, _ManagedServerConnection] = {}
        self._statuses: dict[str, MCPServerStatus] = {
            cfg.name: MCPServerStatus(name=cfg.name, state="disconnected") for cfg in configs
        }
        self._tools: dict[str, DiscoveredMCPTool] = {}

    @property
    def server_statuses(self) -> dict[str, MCPServerStatus]:
        """Return a snapshot of connection/degradation status for every configured server."""
        return {name: status.model_copy() for name, status in self._statuses.items()}

    @property
    def degraded_servers(self) -> list[str]:
        """Names of configured servers currently in `degraded` state."""
        return [
            name for name, status in self._statuses.items() if status.state == "degraded"
        ]

    @property
    def connected_servers(self) -> list[str]:
        """Names of configured servers currently connected and healthy."""
        return [
            name for name, status in self._statuses.items() if status.state == "connected"
        ]

    @property
    def sandbox_available(self) -> bool:
        """Convenience indicator for whether `docker-sandbox` MCP server is connected."""
        status = self._statuses.get("docker-sandbox")
        return status is not None and status.state == "connected"

    async def __aenter__(self) -> MCPClientManager:
        await self.connect_all()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close_all()

    async def connect_all(self) -> dict[str, MCPServerStatus]:
        """Start and handshake all configured MCP servers, degrading gracefully on failures."""
        for cfg in self._configs.values():
            await self._connect_single_server(cfg)
        return self.server_statuses

    async def _connect_single_server(self, cfg: MCPServerConfig) -> None:
        stack = AsyncExitStack()
        params = StdioServerParameters(
            command=cfg.command,
            args=cfg.args,
            env=cfg.env,
        )
        try:
            read_stream, write_stream = await asyncio.wait_for(
                stack.enter_async_context(stdio_client(params)),
                timeout=cfg.startup_timeout_sec,
            )
            session = await asyncio.wait_for(
                stack.enter_async_context(ClientSession(read_stream, write_stream)),
                timeout=cfg.startup_timeout_sec,
            )
            init_res = await asyncio.wait_for(
                session.initialize(),
                timeout=cfg.startup_timeout_sec,
            )
            tools_res = await asyncio.wait_for(
                session.list_tools(),
                timeout=cfg.startup_timeout_sec,
            )
        except Exception as exc:
            with contextlib.suppress(Exception):
                await stack.aclose()
            reason = f"Failed to start/initialize MCP server '{cfg.name}': {exc}"
            logger.warning(reason)
            self._statuses[cfg.name] = MCPServerStatus(
                name=cfg.name,
                state="degraded",
                degraded_reason=reason,
            )
            if self._strict_required and not cfg.optional:
                await self.close_all()
                raise RuntimeError(reason) from exc
            return

        discovered_names: list[str] = []
        for tool in tools_res.tools:
            discovered = _tool_to_discovered(cfg.name, tool)
            if discovered.name in self._tools:
                logger.warning(
                    "Duplicate MCP tool name '%s' from server '%s' overrides '%s'.",
                    discovered.name,
                    cfg.name,
                    self._tools[discovered.name].server_name,
                )
            self._tools[discovered.name] = discovered
            discovered_names.append(discovered.name)

        self._connections[cfg.name] = _ManagedServerConnection(
            config=cfg,
            stack=stack,
            session=session,
            in_flight_semaphore=asyncio.Semaphore(self._max_in_flight_per_server),
        )
        self._statuses[cfg.name] = MCPServerStatus(
            name=cfg.name,
            state="connected",
            tool_count=len(discovered_names),
            tools=discovered_names,
            protocol_version=str(init_res.protocolVersion),
            server_version=str(init_res.serverInfo.version),
        )

    async def mark_server_degraded(self, server_name: str, reason: str) -> None:
        """Close a failing server connection and mark it degraded without impacting siblings."""
        conn = self._connections.pop(server_name, None)
        if conn is not None:
            async with conn.lifecycle_lock:
                with contextlib.suppress(Exception):
                    await conn.stack.aclose()

        previous = self._statuses.get(server_name)
        self._statuses[server_name] = MCPServerStatus(
            name=server_name,
            state="degraded",
            tool_count=0,
            tools=[],
            degraded_reason=reason,
            protocol_version=previous.protocol_version if previous else None,
            server_version=previous.server_version if previous else None,
        )

    async def close_all(self) -> None:
        """Gracefully shut down all active MCP server subprocesses and sessions."""
        names = list(self._connections.keys())
        for name in reversed(names):
            conn = self._connections.pop(name, None)
            if conn is not None:
                with contextlib.suppress(Exception):
                    await conn.stack.aclose()
            status = self._statuses.get(name)
            if status is not None and status.state == "connected":
                self._statuses[name] = status.model_copy(update={"state": "disconnected"})

    def list_tools(self, servers: Sequence[str] | None = None) -> list[DiscoveredMCPTool]:
        """Return currently active discovered tools, optionally filtered by server names."""
        allowed_servers = set(servers) if servers is not None else None
        active: list[DiscoveredMCPTool] = []
        for tool in self._tools.values():
            status = self._statuses.get(tool.server_name)
            if status is None or status.state != "connected":
                continue
            if allowed_servers is not None and tool.server_name not in allowed_servers:
                continue
            active.append(tool)
        active.sort(key=lambda item: (item.server_name, item.name))
        return active

    def get_openai_tools(
        self,
        servers: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Export active MCP tools as OpenAI Function Calling tool schemas."""
        return [tool.to_openai_tool_schema() for tool in self.list_tools(servers=servers)]

    def get_health_summary(self) -> dict[str, Any]:
        """Return a structured JSON-serializable summary of server health and active tools."""
        return {
            "connected_servers": self.connected_servers,
            "degraded_servers": self.degraded_servers,
            "active_tool_count": len(self.list_tools()),
            "sandbox_available": self.sandbox_available,
            "servers": {
                name: status.model_dump() for name, status in self._statuses.items()
            },
        }

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: float | None = None,
    ) -> MCPToolCallResult:
        """Invoke a discovered MCP tool with timeout enforcement and graceful degradation."""
        start = time.perf_counter()
        started_at = datetime.now(tz=UTC).isoformat()
        discovered = self._tools.get(tool_name)
        if discovered is None:
            # Check if a degraded server might have owned this tool
            degraded_hint = (
                f" Degraded servers: {', '.join(self.degraded_servers)}."
                if self.degraded_servers
                else ""
            )
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name="unknown",
                status="degraded" if self.degraded_servers else "tool_error",
                error_message=f"Tool '{tool_name}' is not available.{degraded_hint}",
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                started_at=started_at,
                ended_at=datetime.now(tz=UTC).isoformat(),
                is_degraded=bool(self.degraded_servers),
            )

        server_name = discovered.server_name
        conn = self._connections.get(server_name)
        status = self._statuses.get(server_name)
        if conn is None or status is None or status.state != "connected":
            reason = (
                status.degraded_reason
                if status and status.degraded_reason
                else f"MCP server '{server_name}' is not connected."
            )
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name=server_name,
                status="degraded",
                error_message=reason,
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                started_at=started_at,
                ended_at=datetime.now(tz=UTC).isoformat(),
                is_degraded=True,
            )

        effective_timeout = (
            timeout_sec if timeout_sec is not None else conn.config.call_timeout_sec
        )

        try:
            async with conn.in_flight_semaphore:
                mcp_result = await asyncio.wait_for(
                    conn.session.call_tool(tool_name, arguments),
                    timeout=effective_timeout,
                )
        except TimeoutError:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name=server_name,
                status="timeout",
                error_message=(
                    f"MCP tool '{tool_name}' on server '{server_name}' "
                    f"timed out after {effective_timeout}s."
                ),
                duration_ms=elapsed_ms,
                started_at=started_at,
                ended_at=datetime.now(tz=UTC).isoformat(),
                is_degraded=False,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            reason = (
                f"MCP server '{server_name}' failed during '{tool_name}': {exc}"
            )
            logger.warning(reason)
            await self.mark_server_degraded(server_name, reason)
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name=server_name,
                status="degraded",
                error_message=reason,
                duration_ms=elapsed_ms,
                started_at=started_at,
                ended_at=datetime.now(tz=UTC).isoformat(),
                is_degraded=True,
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        ended_at = datetime.now(tz=UTC).isoformat()
        payload, raw_text = _extract_mcp_payload(mcp_result)

        if mcp_result.isError:
            error_msg = raw_text or str(payload) or f"MCP tool '{tool_name}' reported an error."
            return MCPToolCallResult(
                tool_name=tool_name,
                server_name=server_name,
                status="tool_error",
                content=payload,
                raw_text=raw_text,
                error_message=error_msg,
                duration_ms=elapsed_ms,
                started_at=started_at,
                ended_at=ended_at,
                is_degraded=False,
            )

        return MCPToolCallResult(
            tool_name=tool_name,
            server_name=server_name,
            status="ok",
            content=payload,
            raw_text=raw_text,
            duration_ms=elapsed_ms,
            started_at=started_at,
            ended_at=ended_at,
            is_degraded=False,
        )
