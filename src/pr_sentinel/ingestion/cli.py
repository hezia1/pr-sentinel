"""CLI entrypoint for inspecting structured diffs from GitHub PRs, local Git, or patch files."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.ingestion.diff_parser import DiffFilterConfig, load_patch_file
from pr_sentinel.ingestion.github_loader import (
    GitHubAPIError,
    GitHubPRLoader,
    InvalidGitHubPRUrlError,
)
from pr_sentinel.ingestion.local_git_loader import DiffMode, LocalGitError, LocalGitLoader
from pr_sentinel.ingestion.models import PRDiffBundle


def _format_ranges(ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return "-"
    formatted = [f"L{start}" if start == end else f"L{start}-{end}" for start, end in ranges]
    return ", ".join(formatted)


def render_bundle(bundle: PRDiffBundle, console: Console | None = None) -> None:
    """Render a `PRDiffBundle` summary to the terminal with Rich tables."""
    active_console = console or Console()
    meta = bundle.metadata

    header_lines = [
        f"[bold]Source:[/bold] {meta.source}",
        f"[bold]Repo:[/bold] {meta.repo_full_name}"
        + (f"  [bold]PR:[/bold] #{meta.pr_number}" if meta.pr_number is not None else ""),
        f"[bold]Title:[/bold] {meta.title}",
        f"[bold]Refs:[/bold] {meta.base_ref} ({meta.base_sha[:8]}) -> "
        f"{meta.head_ref} ({meta.head_sha[:8]})",
        f"[bold]Summary:[/bold] {len(bundle.files)} kept / "
        f"{len(bundle.filtered_files)} filtered "
        f"(+{bundle.total_additions} / -{bundle.total_deletions})",
    ]
    if meta.url:
        header_lines.append(f"[bold]URL:[/bold] {meta.url}")
    if meta.repo_local_path:
        header_lines.append(f"[bold]Local Checkout:[/bold] {meta.repo_local_path}")

    active_console.print(Panel("\n".join(header_lines), title="PR-Sentinel Ingestion Summary"))

    kept_table = Table(title="Kept Files (Signal)")
    kept_table.add_column("File", style="cyan")
    kept_table.add_column("Status")
    kept_table.add_column("Lang")
    kept_table.add_column("Delta", justify="right")
    kept_table.add_column("Hunks", justify="right")
    kept_table.add_column("Added Line Ranges")

    for file_diff in bundle.files:
        display_path = (
            f"{file_diff.old_path} -> {file_diff.path}"
            if file_diff.old_path and file_diff.old_path != file_diff.path
            else file_diff.path
        )
        kept_table.add_row(
            display_path,
            file_diff.status,
            file_diff.language or "-",
            f"+{file_diff.additions}/-{file_diff.deletions}",
            str(len(file_diff.hunks)),
            _format_ranges(file_diff.changed_new_line_ranges),
        )
    active_console.print(kept_table)

    if bundle.filtered_files:
        filtered_table = Table(title="Filtered Files (Noise Excluded)")
        filtered_table.add_column("File", style="dim")
        filtered_table.add_column("Status")
        filtered_table.add_column("Reason", style="yellow")
        for file_diff in bundle.filtered_files:
            filtered_table.add_row(
                file_diff.path,
                file_diff.status,
                file_diff.filter_reason or "filtered",
            )
        active_console.print(filtered_table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting GitHub PR URL, local Git repo, and `.patch` inputs."""
    parser = argparse.ArgumentParser(
        description="Ingest and parse structured diffs from GitHub PR, local Git, or patch file."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--github-url",
        help="GitHub PR URL or shorthand (e.g. https://github.com/owner/repo/pull/123).",
    )
    source_group.add_argument(
        "--local-repo",
        type=Path,
        help="Path to a local Git repository.",
    )
    source_group.add_argument(
        "--patch-file",
        type=Path,
        help="Path to a local .patch / .diff file.",
    )

    parser.add_argument(
        "--base",
        default="HEAD~1",
        help="Base Git ref for --local-repo mode (default: HEAD~1).",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Head Git ref for --local-repo mode (default: HEAD).",
    )
    parser.add_argument(
        "--two-dot",
        action="store_true",
        help="Use direct base..head diff instead of merge-base (base...head) in --local-repo mode.",
    )
    parser.add_argument(
        "--clone",
        action="store_true",
        help="Also shallow-clone and checkout the PR head SHA locally in --github-url mode.",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable lockfile/binary/generated/vendored noise filtering.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output the full structured PRDiffBundle as JSON.",
    )

    args = parser.parse_args(argv)
    filter_config = (
        DiffFilterConfig(
            filter_lockfiles=False,
            filter_binary=False,
            filter_generated=False,
            filter_vendored=False,
        )
        if args.no_filter
        else DiffFilterConfig()
    )

    try:
        if args.github_url:
            with GitHubPRLoader() as loader:
                bundle = loader.load_pr(
                    args.github_url,
                    filter_config=filter_config,
                    checkout_repo=args.clone,
                )
        elif args.local_repo:
            diff_mode: DiffMode = "two_dot" if args.two_dot else "merge_base"
            bundle = LocalGitLoader().load_diff(
                args.local_repo,
                base_ref=args.base,
                head_ref=args.head,
                diff_mode=diff_mode,
                filter_config=filter_config,
            )
        else:
            bundle = load_patch_file(args.patch_file, filter_config=filter_config)
    except (InvalidGitHubPRUrlError, GitHubAPIError, LocalGitError, FileNotFoundError) as exc:
        Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    if args.as_json:
        print(bundle.model_dump_json(indent=2))
    else:
        render_bundle(bundle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
