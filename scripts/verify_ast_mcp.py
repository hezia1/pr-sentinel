"""Standalone MCP stdio client smoke test for `ast-impact-mcp`."""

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
    start_line: int,
    end_line: int,
    symbol_name: str,
    max_depth: int,
) -> int:
    console = Console()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "pr_sentinel.mcp_servers.ast_impact"],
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

        # 1. parse_changed_symbols
        sym_res = await session.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(repo_path),
                "file_path": file_path,
                "diff_hunks": [{"start_line": start_line, "end_line": end_line}],
            },
        )
        sym_payload = _extract_payload(sym_res)

        # 2. find_callers
        callers_res = await session.call_tool(
            "find_callers",
            {
                "repo_path": str(repo_path),
                "symbol_name": symbol_name,
                "max_depth": max_depth,
                "file_path": file_path,
            },
        )
        callers_payload = _extract_payload(callers_res)

        # Collect affected files from caller graph to feed locate_related_tests
        affected_files = [file_path]
        if isinstance(callers_payload, dict):
            for node in callers_payload.get("nodes", []):
                if (
                    isinstance(node, dict)
                    and node.get("role") == "caller"
                    and isinstance(node.get("file_path"), str)
                    and node["file_path"] not in affected_files
                ):
                    affected_files.append(node["file_path"])

        # 3. locate_related_tests
        tests_res = await session.call_tool(
            "locate_related_tests",
            {
                "repo_path": str(repo_path),
                "affected_files": affected_files,
                "changed_symbols": [symbol_name],
            },
        )
        tests_payload = _extract_payload(tests_res)

        results = [
            ("parse_changed_symbols", sym_res, sym_payload),
            ("find_callers", callers_res, callers_payload),
            ("locate_related_tests", tests_res, tests_payload),
        ]

        has_error = False
        for tool_name, res, payload in results:
            status = (
                "[bold red]ERROR[/bold red]"
                if res.isError
                else "[bold green]OK[/bold green]"
            )
            if res.isError:
                has_error = True
            rendered = json.dumps(payload, indent=2, ensure_ascii=False)
            console.print(f"\n[bold cyan]Tool:[/bold cyan] {tool_name} ({status})")
            console.print(Syntax(rendered, "json", theme="monokai", word_wrap=True))

        return 1 if has_error else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify `ast-impact-mcp` over real MCP stdio transport."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local repository path.")
    parser.add_argument(
        "--file",
        default="src/pr_sentinel/ingestion/diff_parser.py",
        help="Repository-relative Python file path.",
    )
    parser.add_argument("--start-line", type=int, default=449, help="Hunk start line (1-based).")
    parser.add_argument("--end-line", type=int, default=459, help="Hunk end line (1-based).")
    parser.add_argument(
        "--symbol",
        default="parse_unified_diff",
        help="Target symbol name to trace callers for.",
    )
    parser.add_argument("--max-depth", type=int, default=2, help="Caller traversal depth (1..5).")
    args = parser.parse_args()

    return asyncio.run(
        _run_verification(
            repo_path=args.repo.expanduser().resolve(),
            file_path=args.file,
            start_line=args.start_line,
            end_line=args.end_line,
            symbol_name=args.symbol,
            max_depth=args.max_depth,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
