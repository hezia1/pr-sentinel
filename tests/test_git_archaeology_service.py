"""Unit tests for GitArchaeologyService against an isolated multi-commit Git repo."""

import subprocess
from pathlib import Path

import pytest

from pr_sentinel.mcp_servers.git_archaeology.service import (
    GitArchaeologyError,
    GitArchaeologyService,
    is_bugfix_message,
    is_revert_message,
)


def _git(repo: Path, *args: str, author: str | None = None) -> str:
    env_args: list[str] = []
    if author:
        env_args = ["-c", f"user.name={author}", "-c", f"user.email={author.lower()}@example.com"]
    completed = subprocess.run(
        ["git", "-C", str(repo), *env_args, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def archaeology_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "archaeology_demo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src").mkdir()
    auth_file = repo / "src" / "auth.py"
    auth_file.write_text(
        "def verify(token: str) -> bool:\n"
        "    return bool(token)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(auth): initial token verifier", author="Alice")

    # Commit 2: bugfix commit touching auth timeout/expiry
    auth_file.write_text(
        "def verify(token: str) -> bool:\n"
        "    if not token or token.startswith('expired_'):\n"
        "        return False\n"
        "    return True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(
        repo,
        "commit",
        "-m",
        "fix(auth): reject expired token during session verify",
        "-m",
        "Fixes race condition where expired tokens passed authentication.",
        author="Bob",
    )

    # Commit 3: feature that gets reverted next
    auth_file.write_text(
        "def verify(token: str) -> bool:\n"
        "    if not token or token.startswith('expired_'):\n"
        "        return False\n"
        "    if token == 'bypass':\n"
        "        return True\n"
        "    return True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(auth): add debug bypass", author="Charlie")

    # Commit 4: revert commit
    auth_file.write_text(
        "def verify(token: str) -> bool:\n"
        "    if not token or token.startswith('expired_'):\n"
        "        return False\n"
        "    return True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(
        repo,
        "commit",
        "-m",
        'Revert "feat(auth): add debug bypass"',
        "-m",
        "Reverted due to security regression in production.",
        author="Alice",
    )

    # Commit 5: unrelated file with a bugfix
    cache_file = repo / "src" / "cache.py"
    cache_file.write_text("TTL = 60\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "fix(cache): avoid memory leak on stale keys", author="Bob")

    return repo


def test_message_classifiers_avoid_common_false_positives() -> None:
    assert is_revert_message('Revert "feat: enable flag"') is True
    assert is_revert_message("rollback migration 004") is True
    assert is_revert_message("feat: add user profile") is False

    assert is_bugfix_message("fix(auth): handle empty token") is True
    assert is_bugfix_message("hotfix: resolve race condition") is True
    assert is_bugfix_message("chore: update pytest fixtures and prefix helper") is False


def test_get_file_churn_and_reverts(archaeology_repo: Path) -> None:
    service = GitArchaeologyService()
    result = service.get_file_churn_and_reverts(
        archaeology_repo,
        ["src/auth.py", "src/does_not_exist.py"],
        limit=20,
    )

    assert result.missing_files == ["src/does_not_exist.py"]
    assert len(result.files) == 1
    report = result.files[0]
    assert report.file_path == "src/auth.py"
    assert report.commit_count == 4
    assert report.distinct_authors == 3
    assert report.revert_count == 1
    assert report.bugfix_count >= 1
    assert report.risk_level == "high"
    assert report.total_additions > 0
    assert len(report.reverts) == 1
    assert "Revert" in report.reverts[0].subject


def test_search_similar_bug_commits_with_keywords_and_file_scope(archaeology_repo: Path) -> None:
    service = GitArchaeologyService()

    # Repo-wide keyword search
    repo_wide = service.search_similar_bug_commits(
        archaeology_repo,
        keywords=["expired", "race condition"],
    )
    assert repo_wide.total_matches == 1
    match = repo_wide.matches[0]
    assert "reject expired token" in match.subject
    assert set(match.matched_keywords) == {"expired", "race condition"}
    assert "src/auth.py" in match.touched_files

    # File-scoped search without keywords returns all bugfix/revert commits on that file
    scoped = service.search_similar_bug_commits(
        archaeology_repo,
        keywords=[],
        file_path="src/auth.py",
    )
    assert scoped.total_matches == 2
    subjects = [item.subject for item in scoped.matches]
    assert any("Revert" in s for s in subjects)
    assert any("reject expired token" in s for s in subjects)


def test_get_blame_context_groups_adjacent_commit_lines(archaeology_repo: Path) -> None:
    service = GitArchaeologyService()
    result = service.get_blame_context(
        archaeology_repo,
        file_path="src/auth.py",
        line_start=1,
        line_end=10,  # exceeds 4 lines -> should clamp cleanly to 4
    )

    assert result.total_file_lines == 4
    assert result.requested_line_start == 1
    assert result.requested_line_end == 4
    assert len(result.hunks) == 2
    assert result.hunks[0].author == "Alice"
    assert result.hunks[0].line_start == 1
    assert result.hunks[0].line_end == 1
    assert result.hunks[1].author == "Bob"
    assert result.hunks[1].line_start == 2
    assert result.hunks[1].line_end == 4
    assert "reject expired token" in result.hunks[1].summary
    assert len(result.hunks[1].code_lines) == 3


def test_security_and_validation_guards(archaeology_repo: Path, tmp_path: Path) -> None:
    service = GitArchaeologyService()

    # Path traversal blocked
    with pytest.raises(GitArchaeologyError, match="Path traversal"):
        service.get_file_churn_and_reverts(archaeology_repo, ["../secret.txt"])

    # Invalid repo blocked
    plain_dir = tmp_path / "not_git"
    plain_dir.mkdir()
    with pytest.raises(GitArchaeologyError, match="not a valid Git repository"):
        service.get_file_churn_and_reverts(plain_dir, ["a.py"])

    # Out-of-range blame start line gives actionable error
    with pytest.raises(GitArchaeologyError, match="exceeds total line count"):
        service.get_blame_context(archaeology_repo, "src/auth.py", line_start=99, line_end=100)

    # Inverted blame range blocked
    with pytest.raises(GitArchaeologyError, match="must be >="):
        service.get_blame_context(archaeology_repo, "src/auth.py", line_start=5, line_end=2)

    # Excessive blame span blocked
    with pytest.raises(GitArchaeologyError, match="exceeds maximum allowed span"):
        service.get_blame_context(archaeology_repo, "src/auth.py", line_start=1, line_end=500)
