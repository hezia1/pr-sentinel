"""Tests for unified MCPClientManager lifecycle, schema conversion, timeout, and degradation."""

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

from pr_sentinel.agent.mcp_client import (
    DiscoveredMCPTool,
    MCPClientManager,
    MCPServerConfig,
    default_mcp_server_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_discovered_tool_converts_to_openai_function_schema() -> None:
    tool = DiscoveredMCPTool(
        server_name="ast-impact",
        name="find_callers",
        description="Trace callers across files.",
        input_schema={
            "type": "object",
            "properties": {"symbol_name": {"type": "string"}},
            "required": ["symbol_name"],
        },
    )
    schema = tool.to_openai_tool_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "find_callers"
    assert schema["function"]["description"] == "Trace callers across files."
    assert schema["function"]["parameters"]["type"] == "object"
    assert schema["function"]["parameters"]["required"] == ["symbol_name"]


def test_duplicate_server_name_raises_value_error() -> None:
    cfg = MCPServerConfig(name="dup", command=sys.executable, args=[])
    with pytest.raises(ValueError, match="Duplicate MCP server name"):
        MCPClientManager([cfg, cfg])


async def test_mcp_client_manager_connects_all_three_servers_and_exports_schemas() -> None:
    """Verify dynamic discovery of all 8 MCP tools and cross-server tool calls."""
    async with MCPClientManager(default_mcp_server_configs()) as manager:
        assert set(manager.connected_servers) == {
            "git-archaeology",
            "ast-impact",
            "docker-sandbox",
        }
        assert manager.degraded_servers == []
        assert manager.sandbox_available is True

        all_tools = manager.list_tools()
        assert len(all_tools) == 8
        assert {t.name for t in all_tools} == {
            "get_file_churn_and_reverts",
            "search_similar_bug_commits",
            "get_blame_context",
            "parse_changed_symbols",
            "find_callers",
            "locate_related_tests",
            "run_targeted_pytest",
            "run_static_analysis",
        }

        # OpenAI Function Calling export (full + server-filtered)
        openai_all = manager.get_openai_tools()
        assert len(openai_all) == 8
        for item in openai_all:
            assert item["type"] == "function"
            assert item["function"]["parameters"]["type"] == "object"
            assert "properties" in item["function"]["parameters"]

        ast_only = manager.get_openai_tools(servers=["ast-impact"])
        assert {item["function"]["name"] for item in ast_only} == {
            "parse_changed_symbols",
            "find_callers",
            "locate_related_tests",
        }

        # Live unified calls across git-archaeology and ast-impact
        git_res = await manager.call_tool(
            "get_file_churn_and_reverts",
            {"repo_path": str(REPO_ROOT), "file_paths": ["pyproject.toml"], "limit": 5},
        )
        assert git_res.status == "ok"
        assert git_res.is_degraded is False
        assert git_res.content["files"][0]["file_path"] == "pyproject.toml"

        ast_res = await manager.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(REPO_ROOT),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 459}],
            },
        )
        assert ast_res.status == "ok"
        assert any(s["name"] == "parse_unified_diff" for s in ast_res.content["changed_symbols"])

        # Tool-level validation error returns `tool_error` without degrading the server
        err_res = await manager.call_tool(
            "get_file_churn_and_reverts",
            {"repo_path": str(REPO_ROOT), "file_paths": ["../escape.py"]},
        )
        assert err_res.status == "tool_error"
        assert err_res.is_degraded is False
        assert "git-archaeology" in manager.connected_servers

    # After exiting async context, connections are cleanly closed
    assert manager.connected_servers == []


async def test_mcp_client_manager_degrades_gracefully_when_sandbox_server_fails_startup() -> None:
    """When docker-sandbox fails to start, manager degrades it and keeps AST + Git operational."""
    configs = [
        MCPServerConfig(
            name="docker-sandbox",
            command=sys.executable,
            args=["-c", "import sys; sys.exit(1)"],
            optional=True,
            startup_timeout_sec=5.0,
        )
        if cfg.name == "docker-sandbox"
        else cfg
        for cfg in default_mcp_server_configs()
    ]

    async with MCPClientManager(configs) as manager:
        assert set(manager.connected_servers) == {"git-archaeology", "ast-impact"}
        assert manager.degraded_servers == ["docker-sandbox"]
        assert manager.sandbox_available is False
        assert len(manager.list_tools()) == 6

        # Calling unavailable sandbox tool degrades cleanly without raising
        sandbox_res = await manager.call_tool(
            "run_targeted_pytest",
            {"repo_path": str(REPO_ROOT), "test_targets": ["tests/test_settings.py"]},
        )
        assert sandbox_res.status == "degraded"
        assert sandbox_res.is_degraded is True
        assert sandbox_res.error_message is not None

        # Sibling servers remain 100% healthy
        ast_res = await manager.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(REPO_ROOT),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 459}],
            },
        )
        assert ast_res.status == "ok"


async def test_mcp_client_manager_handles_mid_session_crash_and_timeout() -> None:
    """Verify runtime crash degrades only that server and timeout returns cleanly."""

    class _CrashingSession:
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            raise BrokenPipeError("simulated sandbox server process terminated")

    class _SlowSession:
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            await asyncio.sleep(2.0)
            return None

    async with MCPClientManager(default_mcp_server_configs()) as manager:
        assert manager.sandbox_available is True

        # 1. Inject a slow session to verify timeout enforcement
        ast_conn = manager._connections["ast-impact"]
        original_ast_session = ast_conn.session
        ast_conn.session = _SlowSession()  # type: ignore[assignment]
        timeout_res = await manager.call_tool(
            "find_callers",
            {"repo_path": str(REPO_ROOT), "symbol_name": "parse_unified_diff"},
            timeout_sec=0.05,
        )
        assert timeout_res.status == "timeout"
        assert timeout_res.is_degraded is False
        assert timeout_res.error_message is not None and "timed out" in timeout_res.error_message
        ast_conn.session = original_ast_session

        # 2. Simulate mid-session crash of docker-sandbox
        sandbox_conn = manager._connections["docker-sandbox"]
        sandbox_conn.session = _CrashingSession()  # type: ignore[assignment]
        crash_res = await manager.call_tool(
            "run_targeted_pytest",
            {"repo_path": str(REPO_ROOT), "test_targets": ["tests/test_settings.py"]},
        )
        assert crash_res.status == "degraded"
        assert crash_res.is_degraded is True
        assert manager.sandbox_available is False
        assert manager.degraded_servers == ["docker-sandbox"]
        assert len(manager.list_tools()) == 6

        # Sibling AST server still works cleanly
        ok_res = await manager.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(REPO_ROOT),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 459}],
            },
        )
        assert ok_res.status == "ok"


async def test_strict_required_servers_raises_when_non_optional_fails() -> None:
    bad_required = MCPServerConfig(
        name="required-broken",
        command=sys.executable,
        args=["-c", "import sys; sys.exit(1)"],
        optional=False,
        startup_timeout_sec=5.0,
    )
    manager = MCPClientManager([bad_required], strict_required_servers=True)
    with pytest.raises(RuntimeError, match="Failed to start/initialize MCP server"):
        await manager.connect_all()


async def test_same_server_concurrent_calls_multiplex_without_serial_lock() -> None:
    """Verify two concurrent calls to the same MCP server overlap instead of serializing."""
    from mcp.types import CallToolResult, TextContent

    active = 0
    peak = 0

    class _ConcurrentSession:
        async def call_tool(self, name: str, args: dict[str, Any]) -> CallToolResult:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.12)
                return CallToolResult(
                    content=[TextContent(type="text", text=f'{{"tool": "{name}"}}')],
                    isError=False,
                )
            finally:
                active -= 1

    async with MCPClientManager(default_mcp_server_configs()) as manager:
        # 1. Real stdio JSON-RPC multiplexing on ast-impact
        live_a, live_b = await asyncio.gather(
            manager.call_tool(
                "parse_changed_symbols",
                {
                    "repo_path": str(REPO_ROOT),
                    "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                    "diff_hunks": [{"start_line": 449, "end_line": 459}],
                },
            ),
            manager.call_tool(
                "find_callers",
                {
                    "repo_path": str(REPO_ROOT),
                    "symbol_name": "parse_unified_diff",
                },
            ),
        )
        assert live_a.status == "ok"
        assert live_b.status == "ok"

        # 2. Prove two tools on docker-sandbox overlap concurrently (peak >= 2)
        sbx_conn = manager._connections["docker-sandbox"]
        sbx_conn.session = _ConcurrentSession()  # type: ignore[assignment]
        res_pytest, res_static = await asyncio.gather(
            manager.call_tool(
                "run_targeted_pytest",
                {"repo_path": str(REPO_ROOT), "test_targets": ["tests/test_settings.py"]},
            ),
            manager.call_tool(
                "run_static_analysis",
                {"repo_path": str(REPO_ROOT), "file_paths": ["src/pr_sentinel/config/settings.py"]},
            ),
        )
        assert res_pytest.status == "ok"
        assert res_static.status == "ok"
        assert peak >= 2
