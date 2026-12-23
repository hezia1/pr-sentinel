"""GitHub Pull Request REST API ingestion and workspace shallow-clone manager."""

from __future__ import annotations

import base64
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.ingestion.diff_parser import (
    DiffFilterConfig,
    detect_language,
    filter_file_diffs,
    normalize_diff_path,
    parse_hunks,
    parse_unified_diff,
)
from pr_sentinel.ingestion.models import FileChangeStatus, FileDiff, PRDiffBundle, PRMetadata

_GITHUB_SHORTHAND_RE = re.compile(
    r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)(?:#|/pull/)(?P<number>\d+)$"
)
_GITHUB_PATH_RE = re.compile(
    r"^/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/pull/(?P<number>\d+)(?:/.*)?$"
)
_GITHUB_STATUS_MAP: dict[str, FileChangeStatus] = {
    "added": "added",
    "modified": "modified",
    "changed": "modified",
    "removed": "deleted",
    "renamed": "renamed",
    "copied": "copied",
}


class InvalidGitHubPRUrlError(ValueError):
    """Raised when a GitHub PR URL or shorthand cannot be parsed."""


class GitHubAPIError(RuntimeError):
    """Raised when GitHub REST API returns an error or network failure occurs."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ParsedPRUrl:
    """Normalized components extracted from a GitHub Pull Request URL."""

    owner: str
    repo: str
    number: int

    @property
    def repo_full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def canonical_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}/pull/{self.number}"


def parse_github_pr_url(raw_url: str) -> ParsedPRUrl:
    """Parse a GitHub PR URL or shorthand (`owner/repo#123`) into structured components."""
    candidate = raw_url.strip()
    if not candidate:
        raise InvalidGitHubPRUrlError("GitHub PR URL cannot be empty.")

    shorthand_match = _GITHUB_SHORTHAND_RE.match(candidate)
    if shorthand_match:
        number = int(shorthand_match.group("number"))
        if number <= 0:
            raise InvalidGitHubPRUrlError(f"Invalid PR number in '{raw_url}'.")
        return ParsedPRUrl(
            owner=shorthand_match.group("owner"),
            repo=shorthand_match.group("repo"),
            number=number,
        )

    if candidate.startswith("github.com/"):
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in {"github.com", "www.github.com"}:
        raise InvalidGitHubPRUrlError(
            f"Unsupported GitHub PR URL '{raw_url}'. "
            "Expected format: https://github.com/<owner>/<repo>/pull/<number>"
        )

    path_match = _GITHUB_PATH_RE.match(parsed.path.rstrip("/"))
    if not path_match:
        raise InvalidGitHubPRUrlError(
            f"Could not extract owner/repo/pull/number from '{raw_url}'."
        )

    number = int(path_match.group("number"))
    if number <= 0:
        raise InvalidGitHubPRUrlError(f"Invalid PR number in '{raw_url}'.")

    return ParsedPRUrl(
        owner=path_match.group("owner"),
        repo=path_match.group("repo"),
        number=number,
    )


class GitHubPRLoader:
    """Fetches GitHub PR metadata/diffs via REST API and manages local shallow clones."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        token: str | None = None,
        timeout_sec: float = 20.0,
        api_base_url: str = "https://api.github.com",
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._token = (
            token
            if token is not None
            else self._settings.github_token.get_secret_value().strip()
        )
        self._timeout_sec = timeout_sec
        self._api_base_url = api_base_url.rstrip("/")
        self._external_client = client
        self._client = client or httpx.Client(
            timeout=timeout_sec,
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._external_client is None:
            self._client.close()

    def __enter__(self) -> GitHubPRLoader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _headers(self, accept: str) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "pr-sentinel/0.1.0",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _raise_for_error(self, response: httpx.Response, context: str) -> None:
        if response.is_success:
            return

        detail = ""
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("message"):
                detail = str(payload["message"])
        except Exception:
            detail = response.text[:300].strip()

        status = response.status_code
        if status == 403 and response.headers.get("x-ratelimit-remaining") == "0":
            reset_raw = response.headers.get("x-ratelimit-reset")
            reset_hint = ""
            if reset_raw and reset_raw.isdigit():
                reset_dt = datetime.fromtimestamp(int(reset_raw), tz=UTC)
                reset_hint = f" (resets at {reset_dt.isoformat()})"
            raise GitHubAPIError(
                f"GitHub API rate limit exceeded while {context}{reset_hint}. "
                "Configure GITHUB_TOKEN in .env for higher limits.",
                status_code=status,
            )

        if status == 401:
            raise GitHubAPIError(
                f"GitHub authentication failed while {context}: {detail or 'invalid token'}",
                status_code=status,
            )

        if status == 404:
            raise GitHubAPIError(
                f"GitHub resource not found while {context}. "
                "Check the PR URL or verify GITHUB_TOKEN access for private repositories.",
                status_code=status,
            )

        reason = detail or response.reason_phrase
        raise GitHubAPIError(
            f"GitHub API returned HTTP {status} while {context}: {reason}",
            status_code=status,
        )

    def _fetch_pr_json(self, parsed: ParsedPRUrl) -> dict[str, Any]:
        url = f"{self._api_base_url}/repos/{parsed.owner}/{parsed.repo}/pulls/{parsed.number}"
        try:
            response = self._client.get(
                url,
                headers=self._headers("application/vnd.github+json"),
            )
        except httpx.HTTPError as exc:
            raise GitHubAPIError(f"Network error fetching PR metadata: {exc}") from exc

        self._raise_for_error(response, f"fetching PR {parsed.repo_full_name}#{parsed.number}")
        data = response.json()
        if not isinstance(data, dict):
            raise GitHubAPIError("Unexpected non-object JSON payload for GitHub PR metadata.")
        return data

    def _fetch_files_paginated(
        self,
        parsed: ParsedPRUrl,
        filter_config: DiffFilterConfig | None,
    ) -> tuple[list[FileDiff], list[FileDiff]]:
        """Fallback path when unified diff endpoint returns 406 (diff too large)."""
        raw_files: list[FileDiff] = []
        page = 1
        while True:
            url = (
                f"{self._api_base_url}/repos/{parsed.owner}/{parsed.repo}"
                f"/pulls/{parsed.number}/files"
            )
            try:
                response = self._client.get(
                    url,
                    params={"per_page": 100, "page": page},
                    headers=self._headers("application/vnd.github+json"),
                )
            except httpx.HTTPError as exc:
                raise GitHubAPIError(f"Network error fetching PR files page {page}: {exc}") from exc

            self._raise_for_error(
                response, f"fetching files page {page} for {parsed.repo_full_name}#{parsed.number}"
            )
            items = response.json()
            if not isinstance(items, list) or not items:
                break

            for entry in items:
                if not isinstance(entry, dict):
                    continue
                path = normalize_diff_path(str(entry.get("filename", "")))
                old_raw = entry.get("previous_filename")
                old_path = normalize_diff_path(str(old_raw)) if old_raw else None
                status = _GITHUB_STATUS_MAP.get(str(entry.get("status", "modified")), "modified")
                patch_text = entry.get("patch")
                hunks = parse_hunks(str(patch_text)) if isinstance(patch_text, str) else []
                additions = int(entry.get("additions", 0))
                deletions = int(entry.get("deletions", 0))
                is_binary = (
                    patch_text is None
                    and additions == 0
                    and deletions == 0
                    and status != "renamed"
                )

                raw_files.append(
                    FileDiff(
                        path=path,
                        old_path=old_path,
                        status=status,
                        language=None if is_binary else detect_language(path),
                        is_binary=is_binary,
                        additions=additions,
                        deletions=deletions,
                        hunks=hunks,
                    )
                )

            if len(items) < 100:
                break
            page += 1

        return filter_file_diffs(raw_files, filter_config=filter_config)

    def _fetch_pr_files(
        self,
        parsed: ParsedPRUrl,
        filter_config: DiffFilterConfig | None,
    ) -> tuple[list[FileDiff], list[FileDiff]]:
        url = f"{self._api_base_url}/repos/{parsed.owner}/{parsed.repo}/pulls/{parsed.number}"
        try:
            response = self._client.get(
                url,
                headers=self._headers("application/vnd.github.v3.diff"),
            )
        except httpx.HTTPError as exc:
            raise GitHubAPIError(f"Network error fetching PR unified diff: {exc}") from exc

        if response.status_code == 406:
            return self._fetch_files_paginated(parsed, filter_config=filter_config)

        self._raise_for_error(
            response, f"fetching unified diff for {parsed.repo_full_name}#{parsed.number}"
        )
        return parse_unified_diff(response.text, filter_config=filter_config)

    def _git_auth_args(self) -> list[str]:
        """Build transient git auth header without persisting credentials in .git/config."""
        if not self._token:
            return []
        basic = base64.b64encode(f"x-access-token:{self._token}".encode("ascii")).decode("ascii")
        return ["-c", f"http.https://github.com/.extraheader=AUTHORIZATION: Basic {basic}"]

    def _run_git_cmd(self, args: list[str], *, cwd: Path | None = None) -> None:
        cmd = ["git", *self._git_auth_args(), *args]
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120.0,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GitHubAPIError("Git executable was not found on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise GitHubAPIError(f"Git operation timed out: {' '.join(args)}") from exc

        if completed.returncode != 0:
            stderr = completed.stderr.strip() or completed.stdout.strip()
            raise GitHubAPIError(f"Git clone/checkout failed ({' '.join(args)}): {stderr}")

    def ensure_repo_checkout(
        self,
        parsed: ParsedPRUrl,
        *,
        clone_url: str,
        base_sha: str,
        head_sha: str,
        clone_depth: int = 50,
    ) -> Path:
        """Shallow-clone or update cached repository and checkout `head_sha` in workspace."""
        workspace_root = self._settings.workspace_dir.expanduser().resolve()
        workspace_root.mkdir(parents=True, exist_ok=True)
        repo_dir = workspace_root / f"{parsed.owner}__{parsed.repo}"

        if not (repo_dir / ".git").exists():
            self._run_git_cmd(
                [
                    "clone",
                    f"--depth={clone_depth}",
                    "--no-tags",
                    clone_url,
                    str(repo_dir),
                ]
            )

        # Fetch the PR head ref (works even for fork PRs) and base SHA.
        self._run_git_cmd(
            [
                "-C",
                str(repo_dir),
                "fetch",
                f"--depth={clone_depth}",
                "origin",
                f"pull/{parsed.number}/head",
                base_sha,
            ]
        )
        self._run_git_cmd(
            ["-C", str(repo_dir), "checkout", "--detach", "--force", head_sha]
        )
        return repo_dir

    def load_pr(
        self,
        pr_url: str,
        *,
        filter_config: DiffFilterConfig | None = None,
        checkout_repo: bool = False,
        clone_depth: int = 50,
    ) -> PRDiffBundle:
        """Load metadata, filtered structured diff, and optional local checkout for a GitHub PR."""
        parsed = parse_github_pr_url(pr_url)
        pr_data = self._fetch_pr_json(parsed)
        files, filtered_files = self._fetch_pr_files(parsed, filter_config=filter_config)

        base_info = pr_data.get("base") or {}
        head_info = pr_data.get("head") or {}
        user_info = pr_data.get("user") or {}
        base_repo_info = base_info.get("repo") or {}

        base_ref = str(base_info.get("ref", ""))
        head_ref = str(head_info.get("ref", ""))
        base_sha = str(base_info.get("sha", ""))
        head_sha = str(head_info.get("sha", ""))
        clone_url = str(
            base_repo_info.get("clone_url")
            or f"https://github.com/{parsed.owner}/{parsed.repo}.git"
        )

        repo_local_path: Path | None = None
        if checkout_repo:
            repo_local_path = self.ensure_repo_checkout(
                parsed,
                clone_url=clone_url,
                base_sha=base_sha,
                head_sha=head_sha,
                clone_depth=clone_depth,
            )

        metadata = PRMetadata(
            source="github_pr",
            repo_full_name=parsed.repo_full_name,
            pr_number=parsed.number,
            title=str(pr_data.get("title", "")),
            description=str(pr_data.get("body") or ""),
            author=str(user_info.get("login", "")),
            url=str(pr_data.get("html_url") or parsed.canonical_url),
            base_ref=base_ref,
            head_ref=head_ref,
            base_sha=base_sha,
            head_sha=head_sha,
            repo_local_path=repo_local_path,
        )
        return PRDiffBundle(
            metadata=metadata,
            files=files,
            filtered_files=filtered_files,
        )
