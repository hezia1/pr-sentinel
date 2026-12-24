"""Pydantic schemas for git-archaeology-mcp inputs and structured outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ChurnRiskLevel = Literal["low", "medium", "high"]


class CommitSummary(BaseModel):
    """Compact representation of a historical Git commit."""

    sha: str
    short_sha: str
    author: str
    date: str
    subject: str
    is_revert: bool = False
    is_bugfix: bool = False


class FileChurnReport(BaseModel):
    """Historical churn, revert, and bugfix metrics for a single file."""

    file_path: str
    commit_count: int = Field(ge=0)
    distinct_authors: int = Field(ge=0)
    total_additions: int = Field(default=0, ge=0)
    total_deletions: int = Field(default=0, ge=0)
    revert_count: int = Field(default=0, ge=0)
    bugfix_count: int = Field(default=0, ge=0)
    risk_level: ChurnRiskLevel = "low"
    reverts: list[CommitSummary] = Field(default_factory=list)
    recent_commits: list[CommitSummary] = Field(default_factory=list)


class ChurnAndRevertsResult(BaseModel):
    """Structured output for `get_file_churn_and_reverts`."""

    repo_path: str
    limit: int = Field(ge=1)
    files: list[FileChurnReport] = Field(default_factory=list)
    missing_files: list[str] = Field(default_factory=list)


class BugCommitMatch(BaseModel):
    """Historical bugfix or revert commit matched against keywords/file scope."""

    sha: str
    short_sha: str
    author: str
    date: str
    subject: str
    body_snippet: str = ""
    matched_keywords: list[str] = Field(default_factory=list)
    touched_files: list[str] = Field(default_factory=list)


class BugCommitSearchResult(BaseModel):
    """Structured output for `search_similar_bug_commits`."""

    repo_path: str
    file_path: str | None = None
    keywords: list[str] = Field(default_factory=list)
    total_matches: int = Field(ge=0)
    matches: list[BugCommitMatch] = Field(default_factory=list)


class BlameHunk(BaseModel):
    """Consecutive source lines attributed to the same originating commit."""

    sha: str
    short_sha: str
    author: str
    author_time: str
    summary: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    code_lines: list[str] = Field(default_factory=list)


class BlameContextResult(BaseModel):
    """Structured output for `get_blame_context`."""

    repo_path: str
    file_path: str
    ref: str
    requested_line_start: int = Field(ge=1)
    requested_line_end: int = Field(ge=1)
    total_file_lines: int = Field(ge=0)
    hunks: list[BlameHunk] = Field(default_factory=list)
