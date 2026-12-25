"""FastMCP server exposing Tree-sitter AST impact analysis tools over stdio / HTTP."""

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

from pr_sentinel.mcp_servers.ast_impact.models import (
    ChangedSymbolsResult,
    DiffHunkRange,
    FindCallersResult,
    RelatedTestsResult,
)
from pr_sentinel.mcp_servers.ast_impact.service import (
    MAX_CALL_DEPTH,
    ASTImpactService,
)

TransportMode = Literal["stdio", "sse", "streamable-http"]

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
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


def create_server(service: ASTImpactService | None = None) -> FastMCP:
    """Create and configure the `ast-impact-mcp` FastMCP server instance."""
    impact_service = service or ASTImpactService()
    mcp = FastMCP(
        name="ast-impact-mcp",
        instructions=(
            "Read-only Tree-sitter AST impact analysis tools for PR risk review: extract "
            "changed functions/classes from diff line hunks, trace 1-to-N hop cross-file callers, "
            "and map affected source files to concrete pytest targets."
        ),
    )

    @mcp.tool(
        name="parse_changed_symbols",
        description=(
            "Parse a source file with Tree-sitter and identify which functions, methods, or "
            "classes intersect the given diff hunk line ranges."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def parse_changed_symbols(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to the local repository root."),
        ],
        file_path: Annotated[
            str,
            Field(description="Repository-relative source file path (POSIX style)."),
        ],
        diff_hunks: Annotated[
            list[DiffHunkRange],
            Field(
                description=(
                    "List of 1-based inclusive {start_line, end_line} line ranges modified in the "
                    "file."
                )
            ),
        ],
    ) -> ChangedSymbolsResult:
        return await asyncio.to_thread(
            impact_service.parse_changed_symbols,
            repo_path=repo_path,
            file_path=file_path,
            diff_hunks=diff_hunks,
        )

    @mcp.tool(
        name="find_callers",
        description=(
            "Build a 1..N hop cross-file reverse call graph for a symbol using Tree-sitter AST "
            "and import-guided resolution, returning nodes and directed edges."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def find_callers(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to the local repository root."),
        ],
        symbol_name: Annotated[
            str,
            Field(
                description=(
                    "Target symbol name (e.g. 'parse_unified_diff', 'LocalGitLoader.load_diff', "
                    "or module-qualified name)."
                )
            ),
        ],
        max_depth: Annotated[
            int,
            Field(
                default=2,
                ge=1,
                le=MAX_CALL_DEPTH,
                description="Maximum caller hop depth to traverse (default: 2).",
            ),
        ] = 2,
        file_path: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Optional repository-relative file path to disambiguate common symbol names."
                ),
            ),
        ] = None,
    ) -> FindCallersResult:
        return await asyncio.to_thread(
            impact_service.find_callers,
            repo_path=repo_path,
            symbol_name=symbol_name,
            max_depth=max_depth,
            file_path=file_path,
        )

    @mcp.tool(
        name="locate_related_tests",
        description=(
            "Map affected source files (and optional changed symbols) to relevant test files and "
            "pytest node IDs using AST import graphs, call sites, and naming conventions."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def locate_related_tests(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to the local repository root."),
        ],
        affected_files: Annotated[
            list[str],
            Field(description="Repository-relative paths of modified or impacted source files."),
        ],
        changed_symbols: Annotated[
            list[str] | None,
            Field(
                default=None,
                description=(
                    "Optional list of changed symbol names to narrow down specific test functions."
                ),
            ),
        ] = None,
    ) -> RelatedTestsResult:
        return await asyncio.to_thread(
            impact_service.locate_related_tests,
            repo_path=repo_path,
            affected_files=affected_files,
            changed_symbols=changed_symbols,
        )

    return mcp


server = create_server()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching `ast-impact-mcp`."""
    parser = argparse.ArgumentParser(
        description="Run the PR-Sentinel ast-impact-mcp server."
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
