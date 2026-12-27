"""CLI for persisted LangGraph reviews, HITL interrupt/resume, and Time-Travel history (M9)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.agent.checkpointer import CheckpointerBackend
from pr_sentinel.agent.cli import render_review_report
from pr_sentinel.agent.graph import get_review_history, resume_pr_review, start_pr_review
from pr_sentinel.agent.state import CheckpointSnapshotSummary, HumanDecision, ReviewRunResult
from pr_sentinel.ingestion.github_loader import (
    GitHubAPIError,
    GitHubPRLoader,
    InvalidGitHubPRUrlError,
)
from pr_sentinel.ingestion.local_git_loader import DiffMode, LocalGitError, LocalGitLoader


def render_run_result(result: ReviewRunResult, console: Console | None = None) -> None:
    """Render either a suspended HITL interrupt prompt or a completed `ReviewReport`."""
    active_console = console or Console()
    if result.status == "interrupted" and result.interrupt_payload is not None:
        payload = result.interrupt_payload
        lines = [
            f"[bold]Thread ID:[/bold] {result.thread_id}",
            f"[bold]Checkpoint ID:[/bold] {result.checkpoint_id or '-'}",
            f"[bold]PR Title:[/bold] {payload.pr_title}",
            f"[bold]Overall Risk:[/bold] [bold red]{payload.overall_risk.upper()}[/bold red]  "
            f"[bold]Sandbox:[/bold] {payload.sandbox_status}  "
            f"[bold]Findings:[/bold] {payload.findings_count}",
            f"[bold]Trigger Reason:[/bold] {payload.reason}",
            f"[bold]Allowed Actions:[/bold] {', '.join(payload.allowed_actions)}",
            "",
            "[bold cyan]Resume in a new process with:[/bold cyan]",
            f"  uv run python scripts/hitl_review.py resume --thread-id {result.thread_id} "
            '--action approve --comment "Verified and approved"',
            f"  uv run python scripts/hitl_review.py resume --thread-id {result.thread_id} "
            '--action reject --comment "Blocked due to breaking change"',
            f"  uv run python scripts/hitl_review.py resume --thread-id {result.thread_id} "
            '--action investigate_more --instructions "Check transitive callers"',
        ]
        active_console.print(
            Panel(
                "\n".join(lines),
                title="HITL Gate — Review Suspended & Persisted",
                border_style="yellow",
            )
        )
        if payload.top_findings:
            table = Table(title="Top Findings Awaiting Human Decision")
            table.add_column("ID", style="bold")
            table.add_column("Risk", style="red")
            table.add_column("Location", style="cyan")
            table.add_column("Title")
            for item in payload.top_findings:
                loc = str(item.get("file_path", ""))
                if item.get("line_start"):
                    loc += f":L{item['line_start']}"
                table.add_row(
                    str(item.get("id", "")),
                    str(item.get("risk_level", "")).upper(),
                    loc,
                    str(item.get("title", "")),
                )
            active_console.print(table)
        return

    if result.report is not None:
        render_review_report(result.report, console=active_console)


def render_history(
    thread_id: str,
    snapshots: list[CheckpointSnapshotSummary],
    console: Console | None = None,
) -> None:
    """Render persisted checkpoint history for Time-Travel inspection."""
    active_console = console or Console()
    table = Table(title=f"Checkpoint History (Time-Travel) — thread_id={thread_id}")
    table.add_column("Step", justify="right")
    table.add_column("Checkpoint ID", style="cyan")
    table.add_column("Last Node")
    table.add_column("Next Nodes")
    table.add_column("Iter", justify="right")
    table.add_column("Findings", justify="right")
    table.add_column("HITL?", justify="center")

    for snap in snapshots:
        table.add_row(
            str(snap.step),
            snap.checkpoint_id,
            snap.last_node or "-",
            ", ".join(snap.next_nodes) or "END",
            str(snap.iteration_count),
            str(snap.findings_count),
            "[bold yellow]PAUSED[/bold yellow]" if snap.has_interrupt else "-",
        )
    active_console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting `start`, `resume`, and `history` subcommands."""
    parser = argparse.ArgumentParser(
        description="Manage persisted PR-Sentinel reviews with PostgreSQL checkpoints and HITL."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Subcommand: start ---
    start_parser = subparsers.add_parser(
        "start", help="Start a new checkpointed review (pauses at HITL_Gate on High/Critical)."
    )
    src_group = start_parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--local-repo", type=Path, help="Path to local Git repository.")
    src_group.add_argument("--github-url", help="GitHub PR URL or shorthand.")
    start_parser.add_argument("--base", default="HEAD~1", help="Base ref for --local-repo.")
    start_parser.add_argument("--head", default="HEAD", help="Head ref for --local-repo.")
    start_parser.add_argument("--two-dot", action="store_true", help="Use base..head diff.")
    start_parser.add_argument("--thread-id", default=None, help="Explicit thread_id to persist.")
    start_parser.add_argument(
        "--backend",
        choices=["postgres", "memory"],
        default="postgres",
        help="Checkpointer backend (default: postgres).",
    )
    start_parser.add_argument("--no-sandbox", action="store_true", help="Skip Docker sandbox.")
    start_parser.add_argument("--offline", action="store_true", help="Run heuristic mode.")
    start_parser.add_argument("--max-depth", type=int, default=2, help="Initial AST call depth.")
    start_parser.add_argument("--json", action="store_true", dest="as_json")

    # --- Subcommand: resume ---
    resume_parser = subparsers.add_parser(
        "resume", help="Resume a suspended HITL review thread from its persisted checkpoint."
    )
    resume_parser.add_argument("--thread-id", required=True, help="Persisted review thread_id.")
    resume_parser.add_argument(
        "--action",
        required=True,
        choices=["approve", "reject", "investigate_more"],
        help="Human review decision.",
    )
    resume_parser.add_argument("--reviewer", default="engineer", help="Reviewer identity.")
    resume_parser.add_argument("--comment", default="", help="Approval/rejection comment.")
    resume_parser.add_argument(
        "--instructions",
        default="",
        help="Follow-up investigation instructions (for --action investigate_more).",
    )
    resume_parser.add_argument(
        "--target-symbols",
        nargs="*",
        default=[],
        help="Optional target symbol names to focus follow-up investigation.",
    )
    resume_parser.add_argument(
        "--checkpoint-id",
        default=None,
        help="Optional historical checkpoint_id for Time-Travel resume.",
    )
    resume_parser.add_argument(
        "--backend",
        choices=["postgres", "memory"],
        default="postgres",
        help="Checkpointer backend (default: postgres).",
    )
    resume_parser.add_argument("--offline", action="store_true", help="Run heuristic mode.")
    resume_parser.add_argument("--json", action="store_true", dest="as_json")

    # --- Subcommand: history ---
    hist_parser = subparsers.add_parser(
        "history", help="Inspect persisted checkpoint history for a thread (Time-Travel)."
    )
    hist_parser.add_argument("--thread-id", required=True, help="Persisted review thread_id.")
    hist_parser.add_argument("--limit", type=int, default=20, help="Max checkpoints to show.")
    hist_parser.add_argument(
        "--backend",
        choices=["postgres", "memory"],
        default="postgres",
    )
    hist_parser.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    stderr_console = Console(stderr=True)
    backend: CheckpointerBackend = args.backend

    try:
        if args.command == "start":
            if args.github_url:
                with GitHubPRLoader() as gh_loader:
                    bundle = gh_loader.load_pr(args.github_url, checkout_repo=True)
            else:
                diff_mode: DiffMode = "two_dot" if args.two_dot else "merge_base"
                bundle = LocalGitLoader().load_diff(
                    args.local_repo,
                    base_ref=args.base,
                    head_ref=args.head,
                    diff_mode=diff_mode,
                )
            result = asyncio.run(
                start_pr_review(
                    bundle,
                    thread_id=args.thread_id,
                    checkpointer_backend=backend,
                    use_llm=not args.offline,
                    enable_sandbox=not args.no_sandbox,
                    enable_hitl=True,
                    max_call_depth=args.max_depth,
                )
            )
            if args.as_json:
                print(result.model_dump_json(indent=2))
            else:
                render_run_result(result)
            return 0

        if args.command == "resume":
            decision = HumanDecision(
                action=args.action,
                reviewer=args.reviewer,
                comment=args.comment,
                follow_up_instructions=args.instructions,
                target_symbols=list(args.target_symbols),
            )
            result = asyncio.run(
                resume_pr_review(
                    args.thread_id,
                    decision,
                    checkpoint_id=args.checkpoint_id,
                    checkpointer_backend=backend,
                    use_llm=not args.offline,
                )
            )
            if args.as_json:
                print(result.model_dump_json(indent=2))
            else:
                render_run_result(result)
            return 0

        if args.command == "history":
            snapshots = asyncio.run(
                get_review_history(
                    args.thread_id,
                    checkpointer_backend=backend,
                    limit=args.limit,
                )
            )
            if args.as_json:
                print("[" + ",\n".join(s.model_dump_json(indent=2) for s in snapshots) + "]")
            else:
                render_history(args.thread_id, snapshots)
            return 0
    except (
        InvalidGitHubPRUrlError,
        GitHubAPIError,
        LocalGitError,
        ValueError,
        RuntimeError,
    ) as exc:
        stderr_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
