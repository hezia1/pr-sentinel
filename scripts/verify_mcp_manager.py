"""Standalone verification script for `MCPClientManager` across all 3 MCP servers."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.agent.mcp_client import (
    MCPClientManager,
    MCPServerConfig,
    default_mcp_server_configs,
)


async def _run_demo(*, repo_path: Path, simulate_sandbox_down: bool) -> int:
    console = Console()
    configs = default_mcp_server_configs()
    if simulate_sandbox_down:
        configs = [
            MCPServerConfig(
                name="docker-sandbox",
                command=sys.executable,
                args=[
                    "-c",
                    "import sys; sys.stderr.write('simulated sandbox crash\\n'); sys.exit(1)",
                ],
                optional=True,
                startup_timeout_sec=5.0,
            )
            if cfg.name == "docker-sandbox"
            else cfg
            for cfg in configs
        ]

    async with MCPClientManager(configs) as manager:
        summary = manager.get_health_summary()
        connected_text = ", ".join(summary["connected_servers"]) or "-"
        degraded_text = ", ".join(summary["degraded_servers"]) or "none"
        console.print(
            Panel(
                f"[bold]Connected Servers:[/bold] {connected_text}\n"
                f"[bold]Degraded Servers:[/bold] {degraded_text}\n"
                f"[bold]Active MCP Tools:[/bold] {summary['active_tool_count']}\n"
                f"[bold]Sandbox Available:[/bold] {summary['sandbox_available']}",
                title="MCPClientManager Unified Bridge Status",
            )
        )

        server_table = Table(title="Managed MCP Servers")
        server_table.add_column("Server", style="bold cyan")
        server_table.add_column("State")
        server_table.add_column("Tools", justify="right")
        server_table.add_column("Detail")
        for status in manager.server_statuses.values():
            state_style = "green" if status.state == "connected" else "yellow"
            detail = (
                ", ".join(status.tools)
                if status.state == "connected"
                else (status.degraded_reason or status.state)
            )
            server_table.add_row(
                status.name,
                f"[{state_style}]{status.state}[/{state_style}]",
                str(status.tool_count),
                detail,
            )
        console.print(server_table)

        openai_tools = manager.get_openai_tools()
        console.print(
            f"\n[bold]Exported OpenAI Function Calling Schemas:[/bold] {len(openai_tools)} tools"
        )
        for schema in openai_tools:
            fn = schema["function"]
            required = fn["parameters"].get("required", [])
            console.print(f"  - [cyan]{fn['name']}[/cyan] (required: {required})")

        # Demonstrate live unified calls across git-archaeology & ast-impact
        git_res = await manager.call_tool(
            "get_file_churn_and_reverts",
            {"repo_path": str(repo_path), "file_paths": ["pyproject.toml"], "limit": 5},
        )
        ast_res = await manager.call_tool(
            "parse_changed_symbols",
            {
                "repo_path": str(repo_path),
                "file_path": "src/pr_sentinel/ingestion/diff_parser.py",
                "diff_hunks": [{"start_line": 449, "end_line": 459}],
            },
        )
        sandbox_res = await manager.call_tool(
            "run_targeted_pytest",
            {
                "repo_path": str(repo_path),
                "test_targets": ["tests/test_diff_parser.py::test_load_patch_file"],
                "timeout_sec": 30,
            },
        )

        console.print("\n[bold]Sample Unified Tool Invocations:[/bold]")
        for label, res in [
            ("git-archaeology -> get_file_churn_and_reverts", git_res),
            ("ast-impact -> parse_changed_symbols", ast_res),
            ("docker-sandbox -> run_targeted_pytest", sandbox_res),
        ]:
            preview = (
                json.dumps(res.content, ensure_ascii=False)[:180]
                if res.content is not None
                else (res.error_message or "")
            )
            console.print(
                f"  - {label}: [bold]{res.status}[/bold] "
                f"(degraded={res.is_degraded}, {res.duration_ms:.1f}ms) | {preview}"
            )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify unified MCPClientManager across all 3 PR-Sentinel MCP servers."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Local repository path.")
    parser.add_argument(
        "--simulate-sandbox-down",
        action="store_true",
        help="Simulate docker-sandbox server failure to verify graceful degradation.",
    )
    args = parser.parse_args()
    return asyncio.run(
        _run_demo(
            repo_path=args.repo.expanduser().resolve(),
            simulate_sandbox_down=args.simulate_sandbox_down,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
