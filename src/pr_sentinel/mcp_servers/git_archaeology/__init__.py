"""`git-archaeology-mcp` package: Git history churn, revert, bug search, and blame tools."""

from pr_sentinel.mcp_servers.git_archaeology.models import (
    BlameContextResult,
    BlameHunk,
    BugCommitMatch,
    BugCommitSearchResult,
    ChurnAndRevertsResult,
    ChurnRiskLevel,
    CommitSummary,
    FileChurnReport,
)
from pr_sentinel.mcp_servers.git_archaeology.server import create_server, server
from pr_sentinel.mcp_servers.git_archaeology.service import (
    GitArchaeologyError,
    GitArchaeologyService,
    is_bugfix_message,
    is_revert_message,
)

__all__ = [
    "BlameContextResult",
    "BlameHunk",
    "BugCommitMatch",
    "BugCommitSearchResult",
    "ChurnAndRevertsResult",
    "ChurnRiskLevel",
    "CommitSummary",
    "FileChurnReport",
    "GitArchaeologyError",
    "GitArchaeologyService",
    "create_server",
    "is_bugfix_message",
    "is_revert_message",
    "server",
]
