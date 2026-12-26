"""MCP stdio protocol and live Docker isolation tests for `docker-sandbox-mcp`."""

import json
import sys
from pathlib import Path
from typing import Any

import docker
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent


def _decode_tool_result(result: CallToolResult) -> dict[str, Any]:
    if isinstance(result.structuredContent, dict):
        return result.structuredContent
    for block in result.content:
        if isinstance(block, TextContent):
            parsed = json.loads(block.text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Could not decode JSON dict from MCP CallToolResult: {result}")


async def test_docker_sandbox_mcp_stdio_handshake_and_validation(tmp_path: Path) -> None:
    """Verify MCP stdio handshake, tool schema registration, and input guardrails."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.docker_sandbox"],
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_res = await session.initialize()
        assert init_res.serverInfo.name == "docker-sandbox-mcp"

        tools_res = await session.list_tools()
        tools_by_name = {tool.name: tool for tool in tools_res.tools}
        assert set(tools_by_name) == {"run_targeted_pytest", "run_static_analysis"}
        for tool in tools_by_name.values():
            assert tool.annotations is not None
            assert tool.annotations.readOnlyHint is True
            assert tool.inputSchema["type"] == "object"

        bad_res = await session.call_tool(
            "run_targeted_pytest",
            {"repo_path": str(tmp_path), "test_targets": ["../escape.py"]},
        )
        assert bad_res.isError is True


@pytest.mark.integration
async def test_docker_sandbox_mcp_live_isolation_failure_timeout_and_static(
    tmp_path: Path,
) -> None:
    """Live Docker integration test verifying network isolation, RO mount, kill, & ruff/mypy."""
    repo = tmp_path / "live_sandbox_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "calc.py").write_text(
        "import os\n"
        "\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def bad_mul(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def wrong_type(x: int) -> str:\n"
        "    return x\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "import socket\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from calc import add, bad_mul\n"
        "\n"
        "def test_ok() -> None:\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "def test_no_network() -> None:\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
        "\n"
        "def test_read_only_workspace() -> None:\n"
        "    with pytest.raises(OSError):\n"
        "        Path('/workspace/pwn.txt').write_text('no', encoding='utf-8')\n"
        "\n"
        "def test_fail() -> None:\n"
        "    assert bad_mul(3, 4) == 12\n"
        "\n"
        "def test_infinite_loop() -> None:\n"
        "    while True:\n"
        "        pass\n",
        encoding="utf-8",
    )

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.docker_sandbox"],
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()

        # 1. Passing + security isolation assertions inside container
        pass_res = await session.call_tool(
            "run_targeted_pytest",
            {
                "repo_path": str(repo),
                "test_targets": [
                    "tests/test_calc.py::test_ok",
                    "tests/test_calc.py::test_no_network",
                    "tests/test_calc.py::test_read_only_workspace",
                ],
                "timeout_sec": 30,
            },
        )
        assert pass_res.isError is False
        pass_data = _decode_tool_result(pass_res)
        assert pass_data["sandbox_status"] == "passed"
        assert pass_data["passed_count"] == 3
        assert pass_data["security"]["network_mode"] == "none"

        # 2. Failing test returns structured traceback
        fail_res = await session.call_tool(
            "run_targeted_pytest",
            {
                "repo_path": str(repo),
                "test_targets": ["tests/test_calc.py::test_fail"],
                "timeout_sec": 30,
            },
        )
        assert fail_res.isError is False
        fail_data = _decode_tool_result(fail_res)
        assert fail_data["sandbox_status"] == "failed"
        assert fail_data["failed_count"] == 1
        assert len(fail_data["failures"]) == 1
        assert "test_fail" in fail_data["failures"][0]["node_id"]

        # 3. Infinite loop forcibly killed at 3s timeout
        timeout_res = await session.call_tool(
            "run_targeted_pytest",
            {
                "repo_path": str(repo),
                "test_targets": ["tests/test_calc.py::test_infinite_loop"],
                "timeout_sec": 3,
            },
        )
        assert timeout_res.isError is False
        timeout_data = _decode_tool_result(timeout_res)
        assert timeout_data["sandbox_status"] == "timeout"

        # 4. Static analysis catches ruff F401 + mypy return-value
        static_res = await session.call_tool(
            "run_static_analysis",
            {
                "repo_path": str(repo),
                "file_paths": ["src/calc.py"],
                "tools": ["ruff", "mypy"],
                "timeout_sec": 30,
            },
        )
        assert static_res.isError is False
        static_data = _decode_tool_result(static_res)
        assert static_data["sandbox_status"] == "failed"
        codes = {(d["tool"], d["code"]) for d in static_data["diagnostics"]}
        assert ("ruff", "F401") in codes
        assert ("mypy", "return-value") in codes

    # Verify zero leftover sandbox containers remain on host Docker engine
    client = docker.from_env()
    try:
        leftovers = client.containers.list(
            all=True,
            filters={"label": "component=docker-sandbox-mcp"},
        )
        assert leftovers == []
    finally:
        client.close()
