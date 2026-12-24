"""FastMCP server exposing Git historical archaeology tools over stdio / HTTP."""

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

from pr_sentinel.mcp_servers.git_archaeology.models import (
    BlameContextResult,
    BugCommitSearchResult,
    ChurnAndRevertsResult,
)
from pr_sentinel.mcp_servers.git_archaeology.service import (
    MAX_BLAME_LINE_SPAN,
    MAX_CHURN_LIMIT,
    MAX_SEARCH_LIMIT,
    GitArchaeologyService,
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


def create_server(service: GitArchaeologyService | None = None) -> FastMCP:
    """Create and configure the `git-archaeology-mcp` FastMCP server instance."""
    archaeology = service or GitArchaeologyService()
    mcp = FastMCP(
        name="git-archaeology-mcp",
        instructions=(
            "Read-only Git history archaeology tools for PR risk review: inspect file churn "
            "and historical reverts, search past bugfix commits, and query line-level git blame."
        ),
    )

    @mcp.tool(
        name="get_file_churn_and_reverts",
        description=(
            "Analyze recent commit frequency (churn), author diversity, bugfix counts, and "
            "historical revert commits for one or more repository-relative file paths."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def get_file_churn_and_reverts(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to local Git repo."),
        ],
        file_paths: Annotated[
            list[str],
            Field(description="Repository-relative file paths to inspect (POSIX style)."),
        ],
        limit: Annotated[
            int,
            Field(
                default=20,
                ge=1,
                le=MAX_CHURN_LIMIT,
                description="Maximum number of recent commits per file to inspect.",
            ),
        ] = 20,
    ) -> ChurnAndRevertsResult:
        return await asyncio.to_thread(
            archaeology.get_file_churn_and_reverts,
            repo_path=repo_path,
            file_paths=file_paths,
            limit=limit,
        )

    @mcp.tool(
        name="search_similar_bug_commits",
        description=(
            "Search historical bugfix and revert commits matching keywords and/or scoped to a "
            "specific file path to uncover recurring failure patterns."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def search_similar_bug_commits(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to local Git repo."),
        ],
        keywords: Annotated[
            list[str],
            Field(
                description=(
                    "Keywords (symbol names, error terms, subsystem names) to match against "
                    "historical bugfix/revert commit messages and touched paths."
                )
            ),
        ],
        file_path: Annotated[
            str | None,
            Field(
                default=None,
                description="Optional repository-relative file path to scope the search.",
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(
                default=15,
                ge=1,
                le=MAX_SEARCH_LIMIT,
                description="Maximum number of matched historical bug commits to return.",
            ),
        ] = 15,
    ) -> BugCommitSearchResult:
        return await asyncio.to_thread(
            archaeology.search_similar_bug_commits,
            repo_path=repo_path,
            keywords=keywords,
            file_path=file_path,
            limit=limit,
        )

    @mcp.tool(
        name="get_blame_context",
        description=(
            "Retrieve grouped git blame history (commit SHA, author, timestamp, summary, and code) "
            "for a line range in a file to understand the original intent of modified lines."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    async def get_blame_context(
        repo_path: Annotated[
            str,
            Field(description="Absolute or relative path to local Git repo."),
        ],
        file_path: Annotated[
            str,
            Field(description="Repository-relative file path to blame (POSIX style)."),
        ],
        line_start: Annotated[
            int,
            Field(ge=1, description="1-based inclusive start line number."),
        ],
        line_end: Annotated[
            int,
            Field(
                ge=1,
                description=(
                    f"1-based inclusive end line number (max span {MAX_BLAME_LINE_SPAN} lines)."
                ),
            ),
        ],
        ref: Annotated[
            str,
            Field(default="HEAD", description="Git ref or commit SHA to blame against."),
        ] = "HEAD",
    ) -> BlameContextResult:
        return await asyncio.to_thread(
            archaeology.get_blame_context,
            repo_path=repo_path,
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            ref=ref,
        )

    return mcp


server = create_server()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching `git-archaeology-mcp`."""
    parser = argparse.ArgumentParser(
        description="Run the PR-Sentinel git-archaeology-mcp server."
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
