"""Multi-source PR / Git diff ingestion and structured parsing (M2)."""

from pr_sentinel.ingestion.diff_parser import (
    DiffFilterConfig,
    classify_filter_reason,
    detect_language,
    filter_file_diffs,
    load_patch_file,
    parse_hunks,
    parse_unified_diff,
)
from pr_sentinel.ingestion.github_loader import (
    GitHubAPIError,
    GitHubPRLoader,
    InvalidGitHubPRUrlError,
    ParsedPRUrl,
    parse_github_pr_url,
)
from pr_sentinel.ingestion.local_git_loader import LocalGitError, LocalGitLoader
from pr_sentinel.ingestion.models import (
    DiffHunk,
    DiffLine,
    DiffLineType,
    DiffSourceType,
    FileChangeStatus,
    FileDiff,
    PRDiffBundle,
    PRMetadata,
)

__all__ = [
    "DiffFilterConfig",
    "DiffHunk",
    "DiffLine",
    "DiffLineType",
    "DiffSourceType",
    "FileChangeStatus",
    "FileDiff",
    "GitHubAPIError",
    "GitHubPRLoader",
    "InvalidGitHubPRUrlError",
    "LocalGitError",
    "LocalGitLoader",
    "PRDiffBundle",
    "PRMetadata",
    "ParsedPRUrl",
    "classify_filter_reason",
    "detect_language",
    "filter_file_diffs",
    "load_patch_file",
    "parse_github_pr_url",
    "parse_hunks",
    "parse_unified_diff",
]
