"""Standalone MCP stdio client smoke test for `git-archaeology-mcp`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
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


async def _run_verification(
    repo_path: Path,
    file_path: str,
    keywords: list[str],
    line_start: int,
    line_end: int,
) -> int:
    console = Console()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.git_archaeology"],
    )

    async with (
        stdio_client(server_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        init_result = await session.initialize()
        tools_result = await session.list_tools()

        tool_names = [tool.name for tool in tools_result.tools]
        console.print(
            Panel(
                f"[bold]Server:[/bold] {init_result.serverInfo.name} "
                f"v{init_result.serverInfo.version}\n"
                f"[bold]Protocol:[/bold] {init_result.protocolVersion}\n"
                f"[bold]Tools ({len(tool_names)}):[/bold] {', '.join(tool_names)}",
                title="MCP stdio Handshake OK",
            )
        )

        calls: list[tuple[str, dict[str, Any]]] = [
            (
                "get_file_churn_and_reverts",
                {
                    "repo_path": str(repo_path),
                    "file_paths": [file_path],
                    "limit": 20,
                },
            ),
            (
                "search_similar_bug_commits",
                {
                    "repo_path": str(repo_path),
                    "keywords": keywords,
                    "file_path": file_path,
                    "limit": 10,
                },
            ),
            (
                "get_blame_context",
                {
                    "repo_path": str(repo_path),
                    "file_path": file_path,
                    "line_start": line_start,
                    "line_end": line_end,
                },
            ),
        ]

        has_error = False
        for tool_name, arguments in calls:
            result = await session.call_tool(tool_name, arguments)
            payload = _extract_payload(result)
            status = (
                "[bold red]ERROR[/bold red]"
                if result.isError
                else "[bold green]OK[/bold green]"
            )
            if result.isError:
                has_error = True
            rendered = json.dumps(payload, indent=2, ensure_ascii=False)
            console.print(f"\n[bold cyan]Tool:[/bold cyan] {tool_name} ({status})")
            console.print(Syntax(rendered, "json", theme="monokai", word_wrap=True))

        return 1 if has_error else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify `git-archaeology-mcp` over real MCP stdio transport."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local Git repository path.")
    parser.add_argument(
        "--file",
        default="pyproject.toml",
        help="Repository-relative file path to inspect (default: pyproject.toml).",
    )
    parser.add_argument(
        "--keywords",
        nargs="*",
        default=["fix", "bug", "revert"],
        help="Keywords for search_similar_bug_commits.",
    )
    parser.add_argument("--line-start", type=int, default=1, help="Blame start line (1-based).")
    parser.add_argument("--line-end", type=int, default=15, help="Blame end line (1-based).")
    args = parser.parse_args()

    return asyncio.run(
        _run_verification(
            repo_path=args.repo.expanduser().resolve(),
            file_path=args.file,
            keywords=args.keywords,
            line_start=args.line_start,
            line_end=args.line_end,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
