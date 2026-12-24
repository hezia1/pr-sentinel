"""Local Git repository diff extraction and file snapshot loader."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from pr_sentinel.ingestion.diff_parser import DiffFilterConfig, parse_unified_diff
from pr_sentinel.ingestion.models import PRDiffBundle, PRMetadata

DiffMode = Literal["merge_base", "two_dot"]


class LocalGitError(RuntimeError):
    """Raised when a local Git repository or ref operation fails."""


def _run_git(
    repo_path: Path,
    args: list[str],
    *,
    timeout_sec: float = 30.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a git command safely without invoking a shell."""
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
        raise LocalGitError("Git executable was not found on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise LocalGitError(
            f"Git command timed out after {timeout_sec}s: {' '.join(args)}"
        ) from exc

    if check and completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        raise LocalGitError(f"Git command failed ({' '.join(args)}): {stderr}")
    return completed


class LocalGitLoader:
    """Loads structured diffs and commit file snapshots from a local Git repo."""

    def __init__(self, timeout_sec: float = 30.0) -> None:
        self._timeout_sec = timeout_sec

    def _validate_repo(self, repo_path: Path) -> Path:
        resolved = repo_path.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise LocalGitError(f"Repository path does not exist or is not a directory: {resolved}")
        result = _run_git(
            resolved,
            ["rev-parse", "--is-inside-work-tree"],
            timeout_sec=self._timeout_sec,
            check=False,
        )
        if result.returncode != 0 or result.stdout.strip().lower() != "true":
            raise LocalGitError(f"Not a valid Git working tree: {resolved}")
        return resolved

    def resolve_commit(self, repo_path: Path, ref: str) -> str:
        """Resolve a branch, tag, or commit expression to a full 40-char commit SHA."""
        resolved_repo = self._validate_repo(repo_path)
        completed = _run_git(
            resolved_repo,
            ["rev-parse", "--verify", f"{ref}^{{commit}}"],
            timeout_sec=self._timeout_sec,
        )
        return completed.stdout.strip()

    def read_file_at_ref(self, repo_path: Path, ref: str, file_path: str) -> str | None:
        """Read UTF-8 text snapshot of `file_path` at `ref`, returning `None` if absent."""
        resolved_repo = self._validate_repo(repo_path)
        posix_path = file_path.replace("\\", "/").lstrip("/")
        completed = _run_git(
            resolved_repo,
            ["show", f"{ref}:{posix_path}"],
            timeout_sec=self._timeout_sec,
            check=False,
        )
        if completed.returncode != 0:
            stderr = completed.stderr.lower()
            if (
                "does not exist" in stderr
                or "exists on disk, but not in" in stderr
                or "path '" in stderr
            ):
                return None
            raise LocalGitError(
                f"Failed to read '{posix_path}' at ref '{ref}': {completed.stderr.strip()}"
            )
        return completed.stdout

    def _has_merge_base(self, repo_path: Path, base_sha: str, head_sha: str) -> bool:
        result = _run_git(
            repo_path,
            ["merge-base", base_sha, head_sha],
            timeout_sec=self._timeout_sec,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip())

    def _read_commit_summary(self, repo_path: Path, sha: str) -> tuple[str, str, str]:
        """Return `(subject, body, author_name)` for a commit SHA."""
        completed = _run_git(
            repo_path,
            ["log", "-1", "--format=%s%x1f%b%x1f%an", sha],
            timeout_sec=self._timeout_sec,
        )
        parts = completed.stdout.split("\x1f")
        subject = parts[0].strip() if len(parts) > 0 else f"Diff {sha[:8]}"
        body = parts[1].strip() if len(parts) > 1 else ""
        author = parts[2].strip() if len(parts) > 2 else ""
        return subject, body, author

    def load_diff(
        self,
        repo_path: Path,
        base_ref: str,
        head_ref: str = "HEAD",
        *,
        diff_mode: DiffMode = "merge_base",
        filter_config: DiffFilterConfig | None = None,
        title: str | None = None,
    ) -> PRDiffBundle:
        """Extract and parse structured diff between `base_ref` and `head_ref`."""
        resolved_repo = self._validate_repo(repo_path)
        base_sha = self.resolve_commit(resolved_repo, base_ref)
        head_sha = self.resolve_commit(resolved_repo, head_ref)

        use_three_dot = diff_mode == "merge_base" and self._has_merge_base(
            resolved_repo, base_sha, head_sha
        )
        range_spec = f"{base_sha}...{head_sha}" if use_three_dot else f"{base_sha}..{head_sha}"

        diff_proc = _run_git(
            resolved_repo,
            ["diff", "--unified=3", "--find-renames", "--no-color", range_spec],
            timeout_sec=self._timeout_sec,
        )
        files, filtered_files = parse_unified_diff(
            diff_proc.stdout,
            filter_config=filter_config,
        )

        subject, body, author = self._read_commit_summary(resolved_repo, head_sha)
        metadata = PRMetadata(
            source="local_git",
            repo_full_name=resolved_repo.name,
            title=title or subject or f"{base_ref}..{head_ref}",
            description=body,
            author=author,
            base_ref=base_ref,
            head_ref=head_ref,
            base_sha=base_sha,
            head_sha=head_sha,
            repo_local_path=resolved_repo,
        )
        return PRDiffBundle(
            metadata=metadata,
            files=files,
            filtered_files=filtered_files,
        )

    def get_file_snapshots(
        self,
        bundle: PRDiffBundle,
    ) -> dict[str, tuple[str | None, str | None]]:
        """Load `(base_content, head_content)` snapshots for each kept file in `bundle`."""
        repo_path = bundle.metadata.repo_local_path
        if repo_path is None:
            raise LocalGitError("PRDiffBundle.metadata.repo_local_path is required for snapshots.")

        snapshots: dict[str, tuple[str | None, str | None]] = {}
        for file_diff in bundle.files:
            base_path = file_diff.old_path or file_diff.path
            base_content = (
                None
                if file_diff.status == "added"
                else self.read_file_at_ref(repo_path, bundle.metadata.base_sha, base_path)
            )
            head_content = (
                None
                if file_diff.status == "deleted"
                else self.read_file_at_ref(repo_path, bundle.metadata.head_sha, file_diff.path)
            )
            snapshots[file_diff.path] = (base_content, head_content)
        return snapshots
