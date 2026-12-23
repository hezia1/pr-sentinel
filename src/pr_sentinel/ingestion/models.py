"""Pydantic data models for multi-source PR/Git diff ingestion."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DiffSourceType = Literal["github_pr", "local_git", "patch_file"]
FileChangeStatus = Literal["added", "modified", "deleted", "renamed", "copied"]
DiffLineType = Literal["context", "addition", "deletion"]


def _compress_line_ranges(line_numbers: list[int]) -> list[tuple[int, int]]:
    """Merge sorted positive line numbers into contiguous (start, end) ranges."""
    if not line_numbers:
        return []
    sorted_nums = sorted(set(line_numbers))
    ranges: list[tuple[int, int]] = []
    start = prev = sorted_nums[0]
    for num in sorted_nums[1:]:
        if num == prev + 1:
            prev = num
        else:
            ranges.append((start, prev))
            start = prev = num
    ranges.append((start, prev))
    return ranges


class DiffLine(BaseModel):
    """Single line inside a unified diff hunk with exact old/new line numbers."""

    line_type: DiffLineType
    content: str
    old_lineno: int | None = None
    new_lineno: int | None = None


class DiffHunk(BaseModel):
    """Contiguous change block (`@@ -a,b +c,d @@`) within a file diff."""

    old_start: int = Field(ge=0)
    old_count: int = Field(ge=0)
    new_start: int = Field(ge=0)
    new_count: int = Field(ge=0)
    header: str
    section_heading: str | None = None
    lines: list[DiffLine] = Field(default_factory=list)

    @property
    def added_lines(self) -> list[int]:
        """Sorted 1-based line numbers added in the new file."""
        return [
            line.new_lineno
            for line in self.lines
            if line.line_type == "addition" and line.new_lineno is not None
        ]

    @property
    def deleted_lines(self) -> list[int]:
        """Sorted 1-based line numbers removed from the old file."""
        return [
            line.old_lineno
            for line in self.lines
            if line.line_type == "deletion" and line.old_lineno is not None
        ]

    @property
    def changed_new_line_ranges(self) -> list[tuple[int, int]]:
        """Contiguous (start, end) line ranges for additions in the new file."""
        return _compress_line_ranges(self.added_lines)


class FileDiff(BaseModel):
    """Structured diff metadata and hunks for a single changed file."""

    path: str
    old_path: str | None = None
    status: FileChangeStatus = "modified"
    language: str | None = None
    is_binary: bool = False
    is_filtered: bool = False
    filter_reason: str | None = None
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)
    hunks: list[DiffHunk] = Field(default_factory=list)

    @property
    def changed_new_lines(self) -> list[int]:
        """All added 1-based line numbers across all hunks in this file."""
        lines: list[int] = []
        for hunk in self.hunks:
            lines.extend(hunk.added_lines)
        return sorted(set(lines))

    @property
    def changed_new_line_ranges(self) -> list[tuple[int, int]]:
        """Contiguous added line ranges across all hunks in this file."""
        return _compress_line_ranges(self.changed_new_lines)


class PRMetadata(BaseModel):
    """Normalized metadata for a GitHub PR, local Git diff, or patch input."""

    source: DiffSourceType
    repo_full_name: str
    pr_number: int | None = None
    title: str
    description: str = ""
    author: str = ""
    url: str | None = None
    base_ref: str
    head_ref: str
    base_sha: str
    head_sha: str
    repo_local_path: Path | None = None


class PRDiffBundle(BaseModel):
    """Complete structured output produced by M2 ingestion loaders."""

    metadata: PRMetadata
    files: list[FileDiff] = Field(default_factory=list)
    filtered_files: list[FileDiff] = Field(default_factory=list)

    @property
    def total_files_changed(self) -> int:
        return len(self.files) + len(self.filtered_files)

    @property
    def total_additions(self) -> int:
        return sum(file_diff.additions for file_diff in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(file_diff.deletions for file_diff in self.files)

    @property
    def python_files(self) -> list[FileDiff]:
        return [file_diff for file_diff in self.files if file_diff.language == "python"]
