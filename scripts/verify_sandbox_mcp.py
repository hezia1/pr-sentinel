"""Standalone MCP stdio smoke verification for `docker-sandbox-mcp`.

Demonstrates:
1. Targeted pytest pass + failure traceback extraction inside `--network=none` container
2. Hard wall-clock timeout kill & container cleanup on an infinite-loop test
3. Read-only filesystem & network isolation verification
4. Deterministic ruff + mypy static analysis inside the sandbox
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult, TextContent
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax


def _extract_payload(result: CallToolResult) -> Any:
    if result.structuredContent is not None:
        return result.structuredContent
    for block in result.content:
        if isinstance(block, TextContent):
            try:
                return json.loads(block.text)
            except json.JSONDecodeError:
                return block.text
    return None


def _create_demo_workspace(base_dir: Path) -> Path:
    repo = base_dir / "sandbox_demo_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "math_ops.py").write_text(
        "import os\n"
        "\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def buggy_multiply(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def bad_types(x: int) -> str:\n"
        "    return x\n",
        encoding="utf-8",
    )

    (repo / "tests" / "test_math_ops.py").write_text(
        "import socket\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from math_ops import add, buggy_multiply\n"
        "\n"
        "def test_add_passes() -> None:\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "def test_network_is_disabled() -> None:\n"
        "    with pytest.raises(OSError):\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=1)\n"
        "\n"
        "def test_workspace_is_read_only() -> None:\n"
        "    with pytest.raises(OSError):\n"
        "        Path('/workspace/should_fail.txt').write_text('x', encoding='utf-8')\n"
        "\n"
        "def test_buggy_multiply_fails() -> None:\n"
        "    assert buggy_multiply(3, 4) == 12\n"
        "\n"
        "def test_infinite_loop() -> None:\n"
        "    while True:\n"
        "        pass\n",
        encoding="utf-8",
    )
    return repo


async def _run_demo() -> int:
    console = Console()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.docker_sandbox"],
    )

    with tempfile.TemporaryDirectory(prefix="pr_sentinel_sandbox_demo_") as tmp_dir:
        demo_repo = _create_demo_workspace(Path(tmp_dir))

        async with (
            stdio_client(server_params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            init_res = await session.initialize()
            tools_res = await session.list_tools()
            tool_names = [t.name for t in tools_res.tools]
            console.print(
                Panel(
                    f"[bold]Server:[/bold] {init_res.serverInfo.name} "
                    f"v{init_res.serverInfo.version}\n"
                    f"[bold]Protocol:[/bold] {init_res.protocolVersion}\n"
                    f"[bold]Tools ({len(tool_names)}):[/bold] {', '.join(tool_names)}",
                    title="MCP stdio Handshake OK",
                )
            )

            scenarios: list[tuple[str, str, dict[str, Any]]] = [
                (
                    "1. Pytest Pass + Isolation Checks (no-network & read-only /workspace)",
                    "run_targeted_pytest",
                    {
                        "repo_path": str(demo_repo),
                        "test_targets": [
                            "tests/test_math_ops.py::test_add_passes",
                            "tests/test_math_ops.py::test_network_is_disabled",
                            "tests/test_math_ops.py::test_workspace_is_read_only",
                        ],
                        "timeout_sec": 30,
                    },
                ),
                (
                    "2. Pytest Failure with Compacted Structured Traceback",
                    "run_targeted_pytest",
                    {
                        "repo_path": str(demo_repo),
                        "test_targets": ["tests/test_math_ops.py::test_buggy_multiply_fails"],
                        "timeout_sec": 30,
                    },
                ),
                (
                    "3. Infinite-Loop Kill Circuit Breaker (timeout_sec=3)",
                    "run_targeted_pytest",
                    {
                        "repo_path": str(demo_repo),
                        "test_targets": ["tests/test_math_ops.py::test_infinite_loop"],
                        "timeout_sec": 3,
                    },
                ),
                (
                    "4. Static Analysis (ruff + mypy inside offline sandbox)",
                    "run_static_analysis",
                    {
                        "repo_path": str(demo_repo),
                        "file_paths": ["src/math_ops.py"],
                        "tools": ["ruff", "mypy"],
                        "timeout_sec": 30,
                    },
                ),
            ]

            for label, tool_name, arguments in scenarios:
                result = await session.call_tool(tool_name, arguments)
                payload = _extract_payload(result)
                console.print(f"\n[bold cyan]{label}[/bold cyan]")
                rendered = json.dumps(payload, indent=2, ensure_ascii=False)
                console.print(Syntax(rendered, "json", theme="monokai", word_wrap=True))

    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    sys.exit(main())
