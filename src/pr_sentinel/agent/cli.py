"""CLI entrypoint for running end-to-end PR-Sentinel LangGraph reviews (M7)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.agent.state import ReviewReport
from pr_sentinel.ingestion.github_loader import (
    GitHubAPIError,
    GitHubPRLoader,
    InvalidGitHubPRUrlError,
)
from pr_sentinel.ingestion.local_git_loader import DiffMode, LocalGitError, LocalGitLoader

_RISK_STYLES = {
    "low": "bold green",
    "medium": "bold yellow",
    "high": "bold red",
    "critical": "bold white on red",
}


def render_review_report(report: ReviewReport, console: Console | None = None) -> None:
    """Render a `ReviewReport` cleanly with Rich panels and tables."""
    active_console = console or Console()
    risk_style = _RISK_STYLES.get(report.overall_risk, "bold")

    header = (
        f"[bold]Repo:[/bold] {report.repo_full_name}"
        + (f"  [bold]PR:[/bold] #{report.pr_number}" if report.pr_number is not None else "")
        + f"\n[bold]Title:[/bold] {report.pr_title}\n"
        f"[bold]Refs:[/bold] {report.base_ref} ({report.base_sha[:8]}) -> "
        f"{report.head_ref} ({report.head_sha[:8]})\n"
        f"[bold]Overall Risk:[/bold] [{risk_style}]{report.overall_risk.upper()}[/{risk_style}]  "
        f"[bold]Sandbox:[/bold] {report.sandbox_status}  "
        f"[bold]LLM Mode:[/bold] {report.llm_mode}\n"
        f"[bold]Summary:[/bold] {report.executive_summary}"
    )
    if report.degraded_components:
        header += f"\n[bold yellow]Degraded:[/bold yellow] {', '.join(report.degraded_components)}"

    active_console.print(Panel(header, title="PR-Sentinel Review Report"))

    findings_table = Table(title=f"Risk Findings ({len(report.findings)})")
    findings_table.add_column("ID", style="bold")
    findings_table.add_column("Risk")
    findings_table.add_column("Category")
    findings_table.add_column("Location", style="cyan")
    findings_table.add_column("Title & Evidence")

    for finding in report.findings:
        loc = finding.file_path
        if finding.line_start is not None:
            loc += (
                f":L{finding.line_start}"
                if finding.line_end in (None, finding.line_start)
                else f":L{finding.line_start}-{finding.line_end}"
            )
        ev_tags = ", ".join(sorted({ev.evidence_type for ev in finding.evidence}))
        detail = finding.title
        if ev_tags:
            detail += f"\n[dim]Evidence: {ev_tags}[/dim]"
        findings_table.add_row(
            finding.id,
            f"[{_RISK_STYLES.get(finding.risk_level, '')}]{finding.risk_level.upper()}[/]",
            finding.category,
            loc,
            detail,
        )
    active_console.print(findings_table)

    trace_table = Table(title="LangGraph Node Execution Trace")
    trace_table.add_column("Node", style="bold cyan")
    trace_table.add_column("Status")
    trace_table.add_column("Duration (ms)", justify="right")
    trace_table.add_column("Tools", justify="right")
    trace_table.add_column("Summary")

    for step in report.execution_trace:
        trace_table.add_row(
            step.node,
            step.status,
            f"{step.duration_ms:.1f}",
            str(len(step.tool_calls)),
            step.summary,
        )
    active_console.print(trace_table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running a complete PR-Sentinel LangGraph review."""
    parser = argparse.ArgumentParser(
        description="Run PR-Sentinel LangGraph multi-agent review on a GitHub PR or local Git diff."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--github-url",
        help="GitHub PR URL or shorthand (clones repo into workspace for AST/Git/Sandbox).",
    )
    source_group.add_argument(
        "--local-repo",
        type=Path,
        help="Path to a local Git repository.",
    )

    parser.add_argument("--base", default="HEAD~1", help="Base Git ref for --local-repo mode.")
    parser.add_argument("--head", default="HEAD", help="Head Git ref for --local-repo mode.")
    parser.add_argument(
        "--two-dot",
        action="store_true",
        help="Use direct base..head diff instead of merge-base (base...head).",
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Skip Docker sandbox execution.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable external LLM API calls and run deterministic heuristic mode.",
    )
    parser.add_argument(
        "--sandbox-timeout",
        type=int,
        default=60,
        help="Per-run Docker sandbox timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum AST call-graph traversal hops (default: 2).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output the full structured ReviewReport as JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON ReviewReport artifact.",
    )

    args = parser.parse_args(argv)
    stderr_console = Console(stderr=True)

    try:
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

        report = asyncio.run(
            run_pr_review(
                bundle,
                use_llm=not args.offline,
                enable_sandbox=not args.no_sandbox,
                sandbox_timeout_sec=args.sandbox_timeout,
                max_call_depth=args.max_depth,
            )
        )
    except (
        InvalidGitHubPRUrlError,
        GitHubAPIError,
        LocalGitError,
        ValueError,
        RuntimeError,
    ) as exc:
        stderr_console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1

    json_text = report.model_dump_json(indent=2)
    if args.output is not None:
        args.output.expanduser().resolve().write_text(json_text, encoding="utf-8")

    if args.as_json:
        print(json_text)
    else:
        render_review_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
