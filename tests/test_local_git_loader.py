"""Unit tests for LocalGitLoader using an isolated temporary Git repository."""

import subprocess
from pathlib import Path

import pytest

from pr_sentinel.ingestion.local_git_loader import LocalGitError, LocalGitLoader


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return completed.stdout.strip()


@pytest.fixture
def sample_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Reviewer")
    _git(repo, "config", "user.email", "reviewer@example.com")

    (repo / "src").mkdir()
    (repo / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo / "src" / "old_util.py").write_text("FLAG = True\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "chore: initial commit")

    _git(repo, "checkout", "-b", "feature/math-guard")
    (repo / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    if a < 0 or b < 0:\n"
        "        raise ValueError('negative')\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (repo / "src" / "old_util.py").unlink()
    (repo / "src" / "new_util.py").write_text("FLAG = True\n", encoding="utf-8")
    (repo / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    (repo / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: guard negative inputs in add")

    return repo


def test_local_git_loader_extracts_diff_and_snapshots(sample_git_repo: Path) -> None:
    loader = LocalGitLoader()
    bundle = loader.load_diff(sample_git_repo, base_ref="main", head_ref="feature/math-guard")

    assert bundle.metadata.source == "local_git"
    assert bundle.metadata.repo_full_name == "demo_repo"
    assert bundle.metadata.title == "feat: guard negative inputs in add"
    assert bundle.metadata.author == "Test Reviewer"
    assert len(bundle.metadata.base_sha) == 40
    assert len(bundle.metadata.head_sha) == 40
    assert bundle.metadata.base_sha != bundle.metadata.head_sha

    kept_by_path = {f.path: f for f in bundle.files}
    filtered_by_path = {f.path: f for f in bundle.filtered_files}

    assert set(kept_by_path) == {"src/calc.py", "src/new_util.py"}
    assert set(filtered_by_path) == {"uv.lock", "logo.png"}
    assert filtered_by_path["uv.lock"].filter_reason == "lockfile"
    assert filtered_by_path["logo.png"].filter_reason == "binary"

    calc_diff = kept_by_path["src/calc.py"]
    assert calc_diff.status == "modified"
    assert calc_diff.language == "python"
    assert calc_diff.additions == 2
    assert calc_diff.deletions == 0
    assert calc_diff.changed_new_line_ranges == [(2, 3)]

    util_diff = kept_by_path["src/new_util.py"]
    assert util_diff.status == "renamed"
    assert util_diff.old_path == "src/old_util.py"

    snapshots = loader.get_file_snapshots(bundle)
    base_calc, head_calc = snapshots["src/calc.py"]
    assert base_calc is not None and "raise ValueError" not in base_calc
    assert head_calc is not None and "raise ValueError" in head_calc

    base_util, head_util = snapshots["src/new_util.py"]
    assert base_util == "FLAG = True\n"
    assert head_util == "FLAG = True\n"


def test_local_git_loader_rejects_invalid_repo_and_unknown_ref(
    sample_git_repo: Path,
    tmp_path: Path,
) -> None:
    loader = LocalGitLoader()
    not_a_repo = tmp_path / "plain_dir"
    not_a_repo.mkdir()

    with pytest.raises(LocalGitError, match="Not a valid Git working tree"):
        loader.load_diff(not_a_repo, base_ref="main", head_ref="HEAD")

    with pytest.raises(LocalGitError, match="Git command failed"):
        loader.load_diff(sample_git_repo, base_ref="nonexistent-branch", head_ref="HEAD")
