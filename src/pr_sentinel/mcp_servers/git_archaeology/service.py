"""Core Git archaeology queries backing `git-archaeology-mcp`."""

from __future__ import annotations

import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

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

_REVERT_RE = re.compile(r"\b(?:revert(?:ed|s|ing)?|rollback|roll\s+back|backout)\b", re.IGNORECASE)
_BUGFIX_RE = re.compile(
    r"(?:^fix(?:\([^)]+\))?!?:|"
    r"\b(?:bug(?:fix)?|hotfix|regression|crash|panic|deadlock|"
    r"race\s+condition|memory\s+leak|null\s+pointer|security\s+fix|cve-\d{4}-\d+)\b|"
    r"\bfix(?:ed|es|ing)?\b)",
    re.IGNORECASE,
)

MAX_CHURN_LIMIT = 200
MAX_SEARCH_LIMIT = 50
MAX_BLAME_LINE_SPAN = 200


class GitArchaeologyError(RuntimeError):
    """Raised when a Git archaeology query fails or receives invalid inputs."""


def is_revert_message(text: str) -> bool:
    """Detect whether a commit subject/body indicates a revert or rollback."""
    return bool(_REVERT_RE.search(text))


def is_bugfix_message(text: str) -> bool:
    """Detect whether a commit subject/body indicates a bugfix or regression fix."""
    return bool(_BUGFIX_RE.search(text))


def _normalize_repo_relative_path(file_path: str) -> str:
    """Normalize a repository-relative path and block path traversal (`..`)."""
    cleaned = file_path.strip().replace("\\", "/")
    if not cleaned:
        raise GitArchaeologyError("file_path cannot be empty.")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise GitArchaeologyError(
            f"file_path must be relative to the repository root, got '{file_path}'."
        )
    parts = PurePosixPath(cleaned).parts
    if ".." in parts:
        raise GitArchaeologyError(
            f"Path traversal ('..') is not allowed in file_path: '{file_path}'."
        )
    normalized = "/".join(part for part in parts if part not in {"", "."})
    if not normalized:
        raise GitArchaeologyError(f"Invalid repository-relative file_path: '{file_path}'.")
    return normalized


def _classify_churn_risk(
    *,
    commit_count: int,
    revert_count: int,
    bugfix_count: int,
) -> ChurnRiskLevel:
    if revert_count >= 1 or bugfix_count >= 3 or commit_count >= 10:
        return "high"
    if bugfix_count >= 1 or commit_count >= 5:
        return "medium"
    return "low"


def _run_git(
    repo_path: Path,
    args: list[str],
    *,
    timeout_sec: float = 30.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a git subprocess safely without invoking a shell."""
    cmd = ["git", "-C", str(repo_path), "-c", "core.quotepath=false", *args]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GitArchaeologyError("Git executable was not found on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitArchaeologyError(
            f"Git command timed out after {timeout_sec}s: {' '.join(args)}"
        ) from exc

    if check and completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise GitArchaeologyError(f"Git command failed ({' '.join(args)}): {stderr}")
    return completed


def _validate_git_repo(repo_path: str | Path, timeout_sec: float = 30.0) -> Path:
    resolved = Path(repo_path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise GitArchaeologyError(f"Repository directory does not exist: {resolved}")
    proc = _run_git(
        resolved,
        ["rev-parse", "--is-inside-work-tree"],
        timeout_sec=timeout_sec,
        check=False,
    )
    if proc.returncode != 0 or proc.stdout.strip().lower() != "true":
        raise GitArchaeologyError(f"Path is not a valid Git repository: {resolved}")
    return resolved


def _parse_porcelain_blame(raw_output: str, line_start: int) -> list[BlameHunk]:
    """Parse `git blame --porcelain` output and coalesce adjacent lines per commit."""
    commit_meta: dict[str, dict[str, str]] = {}
    parsed_lines: list[tuple[str, int, str]] = []

    current_sha: str | None = None
    current_final_line = line_start

    for raw_line in raw_output.splitlines():
        if raw_line.startswith("\t"):
            if current_sha is not None:
                parsed_lines.append((current_sha, current_final_line, raw_line[1:]))
            continue

        if current_sha is None or re.match(r"^[0-9a-f]{40}\s+\d+\s+\d+", raw_line):
            parts = raw_line.split()
            if len(parts) >= 3 and re.match(r"^[0-9a-f]{40}$", parts[0]):
                current_sha = parts[0]
                current_final_line = int(parts[2])
                commit_meta.setdefault(
                    current_sha,
                    {"author": "unknown", "author_time": "", "summary": ""},
                )
                continue

        if current_sha is None:
            continue

        meta = commit_meta[current_sha]
        if raw_line.startswith("author "):
            meta["author"] = raw_line[len("author ") :].strip()
        elif raw_line.startswith("author-time "):
            ts_str = raw_line[len("author-time ") :].strip()
            if ts_str.isdigit():
                meta["author_time"] = datetime.fromtimestamp(int(ts_str), tz=UTC).isoformat()
        elif raw_line.startswith("summary "):
            meta["summary"] = raw_line[len("summary ") :].strip()

    hunks: list[BlameHunk] = []
    for sha, lineno, code in parsed_lines:
        meta = commit_meta.get(sha, {})
        if hunks and hunks[-1].sha == sha and hunks[-1].line_end + 1 == lineno:
            hunks[-1].line_end = lineno
            hunks[-1].code_lines.append(code)
        else:
            hunks.append(
                BlameHunk(
                    sha=sha,
                    short_sha=sha[:8],
                    author=meta.get("author", "unknown"),
                    author_time=meta.get("author_time", ""),
                    summary=meta.get("summary", ""),
                    line_start=lineno,
                    line_end=lineno,
                    code_lines=[code],
                )
            )
    return hunks


class GitArchaeologyService:
    """Provides structured historical Git insights for PR risk analysis."""

    def __init__(self, timeout_sec: float = 30.0) -> None:
        self._timeout_sec = timeout_sec

    def get_file_churn_and_reverts(
        self,
        repo_path: str | Path,
        file_paths: list[str],
        *,
        limit: int = 20,
    ) -> ChurnAndRevertsResult:
        """Compute recent commit churn, author diversity, bugfixes, and reverts per file."""
        if not file_paths:
            raise GitArchaeologyError("file_paths must contain at least one relative file path.")
        if limit < 1 or limit > MAX_CHURN_LIMIT:
            raise GitArchaeologyError(
                f"limit must be between 1 and {MAX_CHURN_LIMIT}, got {limit}."
            )

        resolved_repo = _validate_git_repo(repo_path, timeout_sec=self._timeout_sec)
        reports: list[FileChurnReport] = []
        missing_files: list[str] = []

        seen_paths: set[str] = set()
        for raw_path in file_paths:
            rel_path = _normalize_repo_relative_path(raw_path)
            if rel_path in seen_paths:
                continue
            seen_paths.add(rel_path)

            proc = _run_git(
                resolved_repo,
                [
                    "log",
                    f"-n{limit}",
                    "--follow",
                    "--numstat",
                    "--format=\x1e%H\x1f%an\x1f%aI\x1f%s",
                    "--",
                    rel_path,
                ],
                timeout_sec=self._timeout_sec,
            )

            records = [chunk for chunk in proc.stdout.split("\x1e") if chunk.strip()]
            if not records:
                missing_files.append(rel_path)
                continue

            commits: list[CommitSummary] = []
            reverts: list[CommitSummary] = []
            authors: set[str] = set()
            total_additions = 0
            total_deletions = 0
            bugfix_count = 0

            for record in records:
                lines = record.splitlines()
                header_parts = lines[0].split("\x1f")
                if len(header_parts) < 4:
                    continue
                sha, author, date_iso, subject = (
                    header_parts[0].strip(),
                    header_parts[1].strip(),
                    header_parts[2].strip(),
                    header_parts[3].strip(),
                )
                revert_flag = is_revert_message(subject)
                bugfix_flag = is_bugfix_message(subject)

                summary = CommitSummary(
                    sha=sha,
                    short_sha=sha[:8],
                    author=author,
                    date=date_iso,
                    subject=subject,
                    is_revert=revert_flag,
                    is_bugfix=bugfix_flag,
                )
                commits.append(summary)
                authors.add(author)
                if revert_flag:
                    reverts.append(summary)
                if bugfix_flag:
                    bugfix_count += 1

                for stat_line in lines[1:]:
                    stat_parts = stat_line.split("\t")
                    if len(stat_parts) >= 3:
                        if stat_parts[0].isdigit():
                            total_additions += int(stat_parts[0])
                        if stat_parts[1].isdigit():
                            total_deletions += int(stat_parts[1])

            reports.append(
                FileChurnReport(
                    file_path=rel_path,
                    commit_count=len(commits),
                    distinct_authors=len(authors),
                    total_additions=total_additions,
                    total_deletions=total_deletions,
                    revert_count=len(reverts),
                    bugfix_count=bugfix_count,
                    risk_level=_classify_churn_risk(
                        commit_count=len(commits),
                        revert_count=len(reverts),
                        bugfix_count=bugfix_count,
                    ),
                    reverts=reverts,
                    recent_commits=commits[:5],
                )
            )

        return ChurnAndRevertsResult(
            repo_path=str(resolved_repo),
            limit=limit,
            files=reports,
            missing_files=missing_files,
        )

    def search_similar_bug_commits(
        self,
        repo_path: str | Path,
        keywords: list[str],
        *,
        file_path: str | None = None,
        limit: int = 15,
    ) -> BugCommitSearchResult:
        """Search historical bugfix/revert commits related to keywords and optional file path."""
        if limit < 1 or limit > MAX_SEARCH_LIMIT:
            raise GitArchaeologyError(
                f"limit must be between 1 and {MAX_SEARCH_LIMIT}, got {limit}."
            )

        resolved_repo = _validate_git_repo(repo_path, timeout_sec=self._timeout_sec)
        normalized_file = (
            _normalize_repo_relative_path(file_path) if file_path and file_path.strip() else None
        )
        cleaned_keywords = [kw.strip() for kw in keywords if kw.strip()]
        if not cleaned_keywords and normalized_file is None:
            raise GitArchaeologyError(
                "Provide at least one keyword or a file_path to scope bug commit search."
            )

        scan_limit = max(limit * 15, 200)
        git_args = [
            "log",
            f"-n{scan_limit}",
            "--name-only",
            "--format=\x1e%H\x1f%an\x1f%aI\x1f%s\x1f%b\x1d",
        ]
        if normalized_file is not None:
            git_args.extend(["--follow", "--", normalized_file])

        proc = _run_git(resolved_repo, git_args, timeout_sec=self._timeout_sec)

        scored_matches: list[tuple[int, int, BugCommitMatch]] = []
        records = [chunk for chunk in proc.stdout.split("\x1e") if chunk.strip()]

        for recency_idx, record in enumerate(records):
            if "\x1d" not in record:
                continue
            header_blob, files_blob = record.split("\x1d", 1)
            fields = header_blob.split("\x1f")
            if len(fields) < 5:
                continue

            sha = fields[0].strip()
            author = fields[1].strip()
            date_iso = fields[2].strip()
            subject = fields[3].strip()
            body = fields[4].strip()
            combined_text = f"{subject}\n{body}"
            combined_lower = combined_text.lower()

            bug_or_revert = is_bugfix_message(combined_text) or is_revert_message(combined_text)
            if not bug_or_revert:
                continue

            touched_files = [
                line.strip() for line in files_blob.splitlines() if line.strip()
            ]
            searchable_blob = f"{combined_lower}\n" + "\n".join(f.lower() for f in touched_files)

            matched_keywords = [
                kw for kw in cleaned_keywords if kw.lower() in searchable_blob
            ]
            if cleaned_keywords and not matched_keywords:
                continue

            snippet = body[:300].strip()
            if len(body) > 300:
                snippet = f"{snippet}..."

            match = BugCommitMatch(
                sha=sha,
                short_sha=sha[:8],
                author=author,
                date=date_iso,
                subject=subject,
                body_snippet=snippet,
                matched_keywords=matched_keywords,
                touched_files=touched_files[:10],
            )
            scored_matches.append((len(matched_keywords), -recency_idx, match))

        scored_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_matches = [item[2] for item in scored_matches[:limit]]

        return BugCommitSearchResult(
            repo_path=str(resolved_repo),
            file_path=normalized_file,
            keywords=cleaned_keywords,
            total_matches=len(scored_matches),
            matches=top_matches,
        )

    def get_blame_context(
        self,
        repo_path: str | Path,
        file_path: str,
        line_start: int,
        line_end: int,
        *,
        ref: str = "HEAD",
    ) -> BlameContextResult:
        """Retrieve grouped git blame history for a line range to understand original intent."""
        if line_start < 1:
            raise GitArchaeologyError(f"line_start must be >= 1, got {line_start}.")
        if line_end < line_start:
            raise GitArchaeologyError(
                f"line_end ({line_end}) must be >= line_start ({line_start})."
            )
        if (line_end - line_start + 1) > MAX_BLAME_LINE_SPAN:
            raise GitArchaeologyError(
                f"Requested line span ({line_end - line_start + 1}) exceeds maximum "
                f"allowed span of {MAX_BLAME_LINE_SPAN} lines."
            )

        resolved_repo = _validate_git_repo(repo_path, timeout_sec=self._timeout_sec)
        rel_path = _normalize_repo_relative_path(file_path)

        show_proc = _run_git(
            resolved_repo,
            ["show", f"{ref}:{rel_path}"],
            timeout_sec=self._timeout_sec,
            check=False,
        )
        if show_proc.returncode != 0:
            raise GitArchaeologyError(
                f"File '{rel_path}' does not exist at ref '{ref}': {show_proc.stderr.strip()}"
            )

        total_lines = len(show_proc.stdout.splitlines())
        if total_lines == 0:
            raise GitArchaeologyError(f"File '{rel_path}' at ref '{ref}' is empty.")
        if line_start > total_lines:
            raise GitArchaeologyError(
                f"line_start ({line_start}) exceeds total line count ({total_lines}) "
                f"of '{rel_path}' at ref '{ref}'."
            )

        effective_end = min(line_end, total_lines)
        blame_proc = _run_git(
            resolved_repo,
            [
                "blame",
                "--porcelain",
                "-L",
                f"{line_start},{effective_end}",
                ref,
                "--",
                rel_path,
            ],
            timeout_sec=self._timeout_sec,
        )
        hunks = _parse_porcelain_blame(blame_proc.stdout, line_start=line_start)

        return BlameContextResult(
            repo_path=str(resolved_repo),
            file_path=rel_path,
            ref=ref,
            requested_line_start=line_start,
            requested_line_end=effective_end,
            total_file_lines=total_lines,
            hunks=hunks,
        )
