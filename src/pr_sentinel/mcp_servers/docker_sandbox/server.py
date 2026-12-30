"""FastMCP server exposing hardened Docker sandbox verification tools over stdio / HTTP."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from pr_sentinel.mcp_servers.docker_sandbox.models import (
    ConfiguredWorkspaceMode,
    PytestRunResult,
    StaticAnalysisResult,
    StaticToolName,
)
from pr_sentinel.mcp_servers.docker_sandbox.service import (
    MAX_SANDBOX_TIMEOUT_SEC,
    DockerSandboxService,
)

TransportMode = Literal["stdio", "sse", "streamable-http"]

_SANDBOX_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def _configure_stderr_logging(level: str = "WARNING") -> None:
    """Route all server logs strictly to stderr so stdout stays pure JSON-RPC for stdio MCP."""
    numeric_level = getattr(logging, level.upper(), logging.WARNING)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def create_server(service: DockerSandboxService | None = None) -> FastMCP:
    """Create and configure the `docker-sandbox-mcp` FastMCP server instance."""
    sandbox = service or DockerSandboxService()
    mcp = FastMCP(
        name="docker-sandbox-mcp",
        instructions=(
            "Hardened, network-isolated Docker sandbox tools for PR risk verification: execute "
            "targeted pytest cases and ruff/mypy static analysis against read-only repository "
            "mounts with CPU/memory/PIDs caps and hard wall-clock timeout termination."
        ),
    )

    @mcp.tool(
        name="run_targeted_pytest",
        description=(
            "Run specified pytest targets inside an offline (--network=none), read-only, "
            "resource-capped Docker container and return structured pass/fail counts and "
            "compacted failure tracebacks."
        ),
        annotations=_SANDBOX_ANNOTATIONS,
        structured_output=True,
    )
    async def run_targeted_pytest(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to the local repository root."),
        ],
        test_targets: Annotated[
            list[str],
            Field(
                description=(
                    "Repository-relative pytest paths or node IDs "
                    "(e.g. ['tests/test_diff_parser.py::test_load_patch_file'])."
                )
            ),
        ],
        commit_sha: Annotated[
            str | None,
            Field(
                default=None,
                description="Optional commit SHA recorded in the structured verification result.",
            ),
        ] = None,
        timeout_sec: Annotated[
            int,
            Field(
                default=60,
                ge=1,
                le=MAX_SANDBOX_TIMEOUT_SEC,
                description=(
                    "Hard wall-clock timeout in seconds before container kill (default 60)."
                ),
            ),
        ] = 60,
        workspace_mode: Annotated[
            ConfiguredWorkspaceMode | None,
            Field(
                default=None,
                description=(
                    "Optional workspace isolation mode override: 'ro_mount', 'ephemeral_copy', "
                    "or 'auto'."
                ),
            ),
        ] = None,
    ) -> PytestRunResult:
        return await asyncio.to_thread(
            sandbox.run_targeted_pytest,
            repo_path=repo_path,
            test_targets=test_targets,
            commit_sha=commit_sha,
            timeout_sec=timeout_sec,
            workspace_mode=workspace_mode,
        )

    @mcp.tool(
        name="run_static_analysis",
        description=(
            "Run deterministic ruff and/or mypy static analysis on specified repository files "
            "inside an offline, read-only Docker sandbox container."
        ),
        annotations=_SANDBOX_ANNOTATIONS,
        structured_output=True,
    )
    async def run_static_analysis(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to the local repository root."),
        ],
        file_paths: Annotated[
            list[str],
            Field(description="Repository-relative Python file paths to analyze (POSIX style)."),
        ],
        tools: Annotated[
            list[StaticToolName] | None,
            Field(
                default=None,
                description="Static analysis tools to run: subset of ['ruff', 'mypy'].",
            ),
        ] = None,
        timeout_sec: Annotated[
            int,
            Field(
                default=60,
                ge=1,
                le=MAX_SANDBOX_TIMEOUT_SEC,
                description="Per-tool wall-clock timeout in seconds (default 60).",
            ),
        ] = 60,
    ) -> StaticAnalysisResult:
        return await asyncio.to_thread(
            sandbox.run_static_analysis,
            repo_path=repo_path,
            file_paths=file_paths,
            tools=tools,
            timeout_sec=timeout_sec,
        )

    return mcp


server = create_server()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching `docker-sandbox-mcp`."""
    parser = argparse.ArgumentParser(
        description="Run the PR-Sentinel docker-sandbox-mcp server."
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity written to stderr (default: WARNING).",
    )
    args = parser.parse_args(argv)

    _configure_stderr_logging(args.log_level)
    transport: TransportMode = args.transport
    server.run(transport=transport)
    return 0


if __name__ == "__main__":
    sys.exit(main())
