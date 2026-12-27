"""Standalone M11 verification: live pgvector false-positive learning loop & ModelRouter audit."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import LLMResponse, LLMUsage
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import PostgresRepoMemoryStore


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


class _TierRecordingFakeLLM:
    """Fake LLM recording which model (`strong` vs `light`) was dispatched for each node."""

    @property
    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float = 0.1,
    ) -> LLMResponse:
        sys_prompt = str(messages[0].get("content", ""))
        used_model = model or "unknown"
        if "Triage Planner" in sys_prompt:
            return LLMResponse(
                model=used_model,
                content=json.dumps(
                    {
                        "summary": "Triaged pricing helper edit.",
                        "priority_files": ["src/shop/pricing.py"],
                        "search_keywords": ["calc_price"],
                        "hypotheses": [],
                        "run_sandbox": False,
                    }
                ),
                usage=LLMUsage(prompt_tokens=300, completion_tokens=80, total_tokens=380),
            )
        if "Impact_Analyzer" in sys_prompt:
            return LLMResponse(
                model=used_model,
                content="done",
                usage=LLMUsage(prompt_tokens=200, completion_tokens=20, total_tokens=220),
            )
        if "Skeptic Reviewer" in sys_prompt:
            return LLMResponse(
                model=used_model,
                content=json.dumps({"decision": "proceed_to_report", "rationale": "ok"}),
                usage=LLMUsage(prompt_tokens=250, completion_tokens=40, total_tokens=290),
            )
        return LLMResponse(
            model=used_model,
            content=json.dumps(
                {
                    "overall_risk": "low",
                    "executive_summary": "Concise light-model report summary.",
                }
            ),
            usage=LLMUsage(prompt_tokens=450, completion_tokens=90, total_tokens=540),
        )


def _create_sample_repo(base_dir: Path, repo_name: str) -> Path:
    repo = base_dir / repo_name
    (repo / "src" / "shop").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Demo")
    _git(repo, "config", "user.email", "demo@example.com")

    (repo / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    pricing = repo / "src" / "shop" / "pricing.py"
    pricing.write_text(
        "def calc_price(x: float) -> float:\n    return round(x * 0.9, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "shop" / "service.py").write_text(
        "from shop.pricing import calc_price\n\n"
        "def quote(x: float) -> float:\n    return calc_price(x)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from shop.pricing import calc_price\n\n"
        "def test_calc() -> None:\n    assert calc_price(10) == 9.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: init pricing")

    _git(repo, "checkout", "-b", "feat/tweak")
    pricing.write_text(
        "def calc_price(x: float) -> float:\n    return round(x * 0.85, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: adjust calc_price factor")
    return repo


async def _run_demo() -> int:
    console = Console()
    store = PostgresRepoMemoryStore()
    store.ensure_schema()

    repo_name = f"demo_m11_{uuid.uuid4().hex[:8]}"
    try:
        with tempfile.TemporaryDirectory(prefix="pr_sentinel_m11_") as tmp_dir:
            repo = _create_sample_repo(Path(tmp_dir), repo_name)
            bundle = LocalGitLoader().load_diff(repo, base_ref="main", head_ref="feat/tweak")

            # Run 1: No prior memory -> reports `breaking_change` finding on `calc_price`
            router1 = ModelRouter(
                strong_client=_TierRecordingFakeLLM(),
                strong_model="deepseek-reasoner",
                light_model="deepseek-chat",
            )
            report1 = await run_pr_review(
                bundle,
                model_router=router1,
                memory_store=store,
                enable_sandbox=False,
            )

            # Engineer dismisses the breaking_change alert as a false positive -> save to pgvector
            fp_finding = next(f for f in report1.findings if f.category == "breaking_change")
            saved_mem = store.record_false_positive_feedback(
                repo_full_name=bundle.metadata.repo_full_name,
                file_pattern=fp_finding.file_path,
                symbol_name="calc_price",
                category="breaking_change",
                rationale=(
                    "Internal discount constant updates in calc_price do not break callers; "
                    "suppress breaking_change alerts unless signature changes."
                ),
                reviewer="hezia1",
            )

            # Run 2: Same PR -> pgvector recalls memory and suppresses the false positive!
            router2 = ModelRouter(
                strong_client=_TierRecordingFakeLLM(),
                strong_model="deepseek-reasoner",
                light_model="deepseek-chat",
            )
            report2 = await run_pr_review(
                bundle,
                model_router=router2,
                memory_store=store,
                enable_sandbox=False,
            )

            console.print(
                Panel(
                    f"[bold]Repo:[/bold] {repo_name}\n"
                    f"[bold]Run 1 (Before Memory):[/bold] overall_risk={report1.overall_risk}, "
                    f"findings={len(report1.findings)}, "
                    f"suppressed={report1.suppressed_findings_count}\n"
                    f"[bold]Stored pgvector Memory:[/bold] {saved_mem.id} "
                    f"(file={saved_mem.file_pattern}, cat={saved_mem.category})\n"
                    f"[bold]Run 2 (After pgvector Recall):[/bold] "
                    f"overall_risk={report2.overall_risk}, "
                    f"recalled={report2.recalled_memories_count}, "
                    f"suppressed={report2.suppressed_findings_count}, "
                    f"remaining_findings={len(report2.findings)}",
                    title="1. pgvector Long-Term False-Positive Learning Closed Loop",
                )
            )

            routing = router2.get_summary()
            table = Table(title="2. ModelRouter Strong vs. Light Tier Dispatch Log")
            table.add_column("Node", style="cyan")
            table.add_column("Task Type")
            table.add_column("Tier", style="bold")
            table.add_column("Model")
            table.add_column("Tokens", justify="right")
            for entry in routing.entries:
                tier_tag = (
                    "[magenta]STRONG[/magenta]"
                    if entry.tier == "strong"
                    else "[green]LIGHT[/green]"
                )
                table.add_row(
                    entry.node_name,
                    entry.task_type,
                    tier_tag,
                    entry.model,
                    str(entry.total_tokens),
                )
            console.print(table)
            console.print(
                f"[bold]Routing Summary:[/bold] strong_calls={routing.strong_calls} "
                f"({routing.strong_tokens} tok), light_calls={routing.light_calls} "
                f"({routing.light_tokens} tok), light_token_ratio={routing.light_token_ratio:.1%}"
            )
    finally:
        store.delete_repo_memories(repo_name)

    return 0


def main() -> int:
    return asyncio.run(_run_demo())


if __name__ == "__main__":
    sys.exit(main())
