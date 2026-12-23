"""Unified Diff parser and noise filtering for PR-Sentinel."""

from __future__ import annotations

import fnmatch
import posixpath
import re
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field

from pr_sentinel.ingestion.models import (
    DiffHunk,
    DiffLine,
    FileChangeStatus,
    FileDiff,
    PRDiffBundle,
    PRMetadata,
)

_DIFF_GIT_HEADER_RE = re.compile(
    r'^diff --git (?:"a/(?P<q_old>.+)"|a/(?P<old>\S+)) (?:"b/(?P<q_new>.+)"|b/(?P<new>\S+))$'
)
_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<heading>.*)$"
)

DEFAULT_LOCKFILES: frozenset[str] = frozenset(
    {
        "poetry.lock",
        "uv.lock",
        "pipfile.lock",
        "pdm.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "bun.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "flake.lock",
        "gradle.lockfile",
    }
)

DEFAULT_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".mp3",
        ".mp4",
        ".mov",
        ".avi",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".parquet",
        ".feather",
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
    }
)

DEFAULT_GENERATED_PATTERNS: tuple[str, ...] = (
    "*.min.js",
    "*.min.css",
    "*.map",
    "*_pb2.py",
    "*_pb2.pyi",
    "*_pb2_grpc.py",
    "*.pb.go",
    "*.generated.*",
    "*.snap",
)

DEFAULT_VENDORED_DIRS: frozenset[str] = frozenset(
    {
        "node_modules",
        "dist",
        "build",
        "vendor",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)

_EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".sh": "shell",
    ".bash": "shell",
    ".ps1": "powershell",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".md": "markdown",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
}


class DiffFilterConfig(BaseModel):
    """Configurable noise-filtering rules applied to parsed file diffs."""

    filter_lockfiles: bool = True
    filter_binary: bool = True
    filter_generated: bool = True
    filter_vendored: bool = True
    max_changed_lines_per_file: int | None = Field(default=None, ge=1)
    extra_ignore_patterns: list[str] = Field(default_factory=list)


def normalize_diff_path(raw_path: str) -> str:
    """Normalize a diff path to POSIX format without `a/` or `b/` prefixes."""
    path = raw_path.strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        path = path[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if path.startswith(("a/", "b/")):
        path = path[2:]
    normalized = posixpath.normpath(path.replace("\\", "/"))
    return "" if normalized == "." else normalized


def detect_language(file_path: str) -> str | None:
    """Infer a coarse programming/config language label from a file path."""
    pure = PurePosixPath(file_path)
    name_lower = pure.name.lower()
    if name_lower == "dockerfile" or name_lower.startswith("dockerfile."):
        return "dockerfile"
    if name_lower == "makefile":
        return "makefile"
    return _EXTENSION_LANGUAGE_MAP.get(pure.suffix.lower())


def classify_filter_reason(
    file_diff: FileDiff,
    config: DiffFilterConfig | None = None,
) -> str | None:
    """Return a filter reason string if the file should be excluded as noise."""
    active_config = config or DiffFilterConfig()
    pure = PurePosixPath(file_diff.path)
    basename_lower = pure.name.lower()
    suffix_lower = pure.suffix.lower()
    parts_lower = {part.lower() for part in pure.parts[:-1]}

    if active_config.filter_binary and (
        file_diff.is_binary or suffix_lower in DEFAULT_BINARY_EXTENSIONS
    ):
        return "binary"

    if active_config.filter_lockfiles and basename_lower in DEFAULT_LOCKFILES:
        return "lockfile"

    if active_config.filter_vendored and (parts_lower & DEFAULT_VENDORED_DIRS):
        return "vendored"

    if active_config.filter_generated and any(
        fnmatch.fnmatch(basename_lower, pattern) for pattern in DEFAULT_GENERATED_PATTERNS
    ):
        return "generated"

    for pattern in active_config.extra_ignore_patterns:
        if fnmatch.fnmatch(file_diff.path, pattern) or fnmatch.fnmatch(pure.name, pattern):
            return f"custom_ignore:{pattern}"

    if (
        active_config.max_changed_lines_per_file is not None
        and (file_diff.additions + file_diff.deletions) > active_config.max_changed_lines_per_file
    ):
        return "oversized_diff"

    return None


def _strip_diff_prefix(header_path: str) -> str:
    """Strip git `--- a/...` or `+++ b/...` metadata value (including tab timestamps)."""
    value = header_path.split("\t", 1)[0].strip()
    if value == "/dev/null":
        return "/dev/null"
    return normalize_diff_path(value)


def parse_hunks(patch_text: str) -> list[DiffHunk]:
    """Parse unified diff hunks (`@@ ... @@`) into structured `DiffHunk` objects."""
    hunks: list[DiffHunk] = []
    current_hunk: DiffHunk | None = None
    old_line = 0
    new_line = 0

    for raw_line in patch_text.splitlines():
        hunk_match = _HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            old_start = int(hunk_match.group("old_start"))
            old_count_str = hunk_match.group("old_count")
            new_start = int(hunk_match.group("new_start"))
            new_count_str = hunk_match.group("new_count")
            old_count = int(old_count_str) if old_count_str is not None else 1
            new_count = int(new_count_str) if new_count_str is not None else 1
            heading = hunk_match.group("heading").strip() or None

            current_hunk = DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header=raw_line,
                section_heading=heading,
                lines=[],
            )
            hunks.append(current_hunk)
            old_line = old_start
            new_line = new_start
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("\\ No newline at end of file"):
            continue

        if raw_line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(
                    line_type="addition",
                    content=raw_line[1:],
                    old_lineno=None,
                    new_lineno=new_line,
                )
            )
            new_line += 1
        elif raw_line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(
                    line_type="deletion",
                    content=raw_line[1:],
                    old_lineno=old_line,
                    new_lineno=None,
                )
            )
            old_line += 1
        elif raw_line.startswith(" "):
            current_hunk.lines.append(
                DiffLine(
                    line_type="context",
                    content=raw_line[1:],
                    old_lineno=old_line,
                    new_lineno=new_line,
                )
            )
            old_line += 1
            new_line += 1
        elif raw_line == "":
            # Some tools strip the trailing space on empty context lines.
            current_hunk.lines.append(
                DiffLine(
                    line_type="context",
                    content="",
                    old_lineno=old_line,
                    new_lineno=new_line,
                )
            )
            old_line += 1
            new_line += 1

    return hunks


def _split_git_diff_blocks(diff_text: str) -> list[list[str]]:
    """Split a full git unified diff into per-file line blocks."""
    blocks: list[list[str]] = []
    current: list[str] = []

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)

    if current:
        blocks.append(current)
    return blocks


def _parse_single_file_block(lines: list[str]) -> FileDiff | None:
    """Parse one `diff --git ...` file section into a `FileDiff`."""
    if not lines:
        return None

    header_match = _DIFF_GIT_HEADER_RE.match(lines[0])
    if not header_match:
        return None

    raw_old = header_match.group("q_old") or header_match.group("old") or ""
    raw_new = header_match.group("q_new") or header_match.group("new") or ""
    old_path = normalize_diff_path(raw_old)
    new_path = normalize_diff_path(raw_new)

    status: FileChangeStatus = "modified"
    is_binary = False
    rename_from: str | None = None
    rename_to: str | None = None
    hunk_start_idx: int | None = None

    for idx, line in enumerate(lines[1:], start=1):
        if line.startswith("@@ "):
            hunk_start_idx = idx
            break
        if line.startswith("new file mode "):
            status = "added"
        elif line.startswith("deleted file mode "):
            status = "deleted"
        elif line.startswith("rename from "):
            status = "renamed"
            rename_from = normalize_diff_path(line[len("rename from ") :])
        elif line.startswith("rename to "):
            status = "renamed"
            rename_to = normalize_diff_path(line[len("rename to ") :])
        elif line.startswith("copy from "):
            status = "copied"
            rename_from = normalize_diff_path(line[len("copy from ") :])
        elif line.startswith("copy to "):
            status = "copied"
            rename_to = normalize_diff_path(line[len("copy to ") :])
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            is_binary = True
        elif line.startswith("--- "):
            minus_path = _strip_diff_prefix(line[4:])
            if minus_path == "/dev/null":
                status = "added"
            elif minus_path:
                old_path = minus_path
        elif line.startswith("+++ "):
            plus_path = _strip_diff_prefix(line[4:])
            if plus_path == "/dev/null":
                status = "deleted"
            elif plus_path:
                new_path = plus_path

    if rename_from is not None:
        old_path = rename_from
    if rename_to is not None:
        new_path = rename_to

    canonical_path = old_path if status == "deleted" else new_path
    tracked_old_path: str | None = None
    if status in ("renamed", "copied") or (old_path and old_path != canonical_path):
        tracked_old_path = old_path

    hunks = parse_hunks("\n".join(lines[hunk_start_idx:])) if hunk_start_idx is not None else []
    additions = sum(len(hunk.added_lines) for hunk in hunks)
    deletions = sum(len(hunk.deleted_lines) for hunk in hunks)

    return FileDiff(
        path=canonical_path,
        old_path=tracked_old_path,
        status=status,
        language=None if is_binary else detect_language(canonical_path),
        is_binary=is_binary,
        additions=additions,
        deletions=deletions,
        hunks=hunks,
    )


def filter_file_diffs(
    file_diffs: list[FileDiff],
    filter_config: DiffFilterConfig | None = None,
) -> tuple[list[FileDiff], list[FileDiff]]:
    """Partition parsed `FileDiff` entries into `(kept_files, filtered_files)`."""
    kept: list[FileDiff] = []
    filtered: list[FileDiff] = []

    for item in file_diffs:
        reason = classify_filter_reason(item, config=filter_config)
        if reason is not None:
            filtered.append(
                item.model_copy(
                    update={
                        "is_filtered": True,
                        "filter_reason": reason,
                        "hunks": [],
                    }
                )
            )
        else:
            kept.append(item)

    return kept, filtered


def parse_unified_diff(
    diff_text: str,
    filter_config: DiffFilterConfig | None = None,
) -> tuple[list[FileDiff], list[FileDiff]]:
    """Parse a unified git diff string and separate signal files from filtered noise."""
    raw_files: list[FileDiff] = []
    for block in _split_git_diff_blocks(diff_text):
        parsed = _parse_single_file_block(block)
        if parsed is not None:
            raw_files.append(parsed)
    return filter_file_diffs(raw_files, filter_config=filter_config)


def load_patch_file(
    patch_path: Path,
    filter_config: DiffFilterConfig | None = None,
) -> PRDiffBundle:
    """Load and parse a standalone `.patch` / `.diff` file into a `PRDiffBundle`."""
    resolved = patch_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Patch file does not exist: {resolved}")

    raw_text = resolved.read_text(encoding="utf-8", errors="replace")
    files, filtered_files = parse_unified_diff(raw_text, filter_config=filter_config)

    metadata = PRMetadata(
        source="patch_file",
        repo_full_name=resolved.stem,
        title=f"Patch: {resolved.name}",
        base_ref="patch-base",
        head_ref="patch-head",
        base_sha="0" * 40,
        head_sha="0" * 40,
    )
    return PRDiffBundle(metadata=metadata, files=files, filtered_files=filtered_files)
