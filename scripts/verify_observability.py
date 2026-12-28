"""Live M13 verification: LangGraph + ModelRouter + HITL -> Langfuse v2 Trace/Span/Gen/Score."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.agent.graph import resume_pr_review, start_pr_review
from pr_sentinel.agent.state import HumanDecision
from pr_sentinel.infra.observability import LangfuseHTTPBackend, create_review_tracer
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import LLMResponse, LLMUsage
from pr_sentinel.llm.model_router import ModelRouter


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


class _RoutedDemoLLM:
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
        chosen = model or "demo-model"
        sys_msg = str(messages[0].get("content", ""))
        if "Triage Planner" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps(
                    {
                        "summary": "Identified high-impact auth token verification change.",
                        "priority_files": ["src/app/auth.py"],
                        "search_keywords": ["verify_token"],
                        "hypotheses": [],
                        "run_sandbox": False,
                    }
                ),
                usage=LLMUsage(prompt_tokens=280, completion_tokens=70, total_tokens=350),
            )
        if "Impact_Analyzer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content="AST analysis complete.",
                usage=LLMUsage(prompt_tokens=190, completion_tokens=30, total_tokens=220),
            )
        if "Skeptic Reviewer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps(
                    {"decision": "proceed_to_report", "rationale": "All evidence verified."}
                ),
                usage=LLMUsage(prompt_tokens=240, completion_tokens=50, total_tokens=290),
            )
        return LLMResponse(
            model=chosen,
            content=json.dumps(
                {
                    "overall_risk": "high",
                    "executive_summary": (
                        "Modified verify_token affects 3 upstream callers; human approval recorded."
                    ),
                }
            ),
            usage=LLMUsage(prompt_tokens=410, completion_tokens=95, total_tokens=505),
        )


def _create_sample_repo(base_dir: Path, name: str) -> Path:
    repo = base_dir / name
    (repo / "src" / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Demo")
    _git(repo, "config", "user.email", "demo@example.com")

    (repo / "src" / "app" / "__init__.py").write_text("", encoding="utf-8")
    auth = repo / "src" / "app" / "auth.py"
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('v1_')\n",
        encoding="utf-8",
    )
    (repo / "src" / "app" / "routes.py").write_text(
        "from app.auth import verify_token\n\n"
        "def login(t: str) -> bool:\n    return verify_token(t)\n\n"
        "def webhook(t: str) -> bool:\n    return verify_token(t)\n\n"
        "def admin(t: str) -> bool:\n    return verify_token(t)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_auth.py").write_text(
        "from app.auth import verify_token\n\n"
        "def test_verify() -> None:\n    assert verify_token('v1_ok') is True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: init auth")

    _git(repo, "checkout", "-b", "feat/v2-token")
    auth.write_text(
        "def verify_token(token: str) -> bool:\n    return token.startswith('v2_')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: migrate token prefix to v2")
    return repo


async def _run_demo() -> int:
    console = Console()
    backend = LangfuseHTTPBackend()
    trace_id = f"trace-m13-{uuid.uuid4().hex[:10]}"
    saver = MemorySaver()

    with tempfile.TemporaryDirectory(prefix="pr_sentinel_m13_") as tmp_dir:
        repo_name = f"demo_m13_{uuid.uuid4().hex[:6]}"
        repo = _create_sample_repo(Path(tmp_dir), repo_name)
        bundle = LocalGitLoader().load_diff(repo, base_ref="main", head_ref="feat/v2-token")

        tracer = create_review_tracer(
            trace_id=trace_id,
            session_id=f"{bundle.metadata.repo_full_name}@{bundle.metadata.head_sha[:10]}",
            user_id="hezia1",
            backend=backend,
        )
        router = ModelRouter(
            strong_client=_RoutedDemoLLM(),
            strong_model="deepseek-reasoner",
            light_model="deepseek-chat",
        )

        # Phase 1: Start review -> pauses at HITL_Gate and flushes initial spans & generations
        start_res = await start_pr_review(
            bundle,
            thread_id=trace_id,
            model_router=router,
            checkpointer=saver,
            enable_sandbox=False,
            enable_hitl=True,
            tracer=tracer,
        )
        assert start_res.status == "interrupted"

        # Phase 2: Engineer approves via HITL -> emits Human Feedback Score + final report
        resume_res = await resume_pr_review(
            trace_id,
            HumanDecision(
                action="approve",
                reviewer="hezia1",
                comment="Verified v2 token rollout plan with gateway team.",
            ),
            model_router=router,
            checkpointer=saver,
            tracer=tracer,
        )
        assert resume_res.status == "completed" and resume_res.report is not None

    # Query Langfuse v2 REST API to confirm server-side persistence
    remote_trace = backend.fetch_trace(trace_id)
    if remote_trace is None:
        console.print(
            "[red]Failed to fetch trace from local Langfuse. "
            "Check `docker compose up -d langfuse`.[/red]"
        )
        return 1

    observations = remote_trace.get("observations") or []
    scores = remote_trace.get("scores") or []
    spans = [o for o in observations if o.get("type") == "SPAN"]
    generations = [o for o in observations if o.get("type") == "GENERATION"]

    console.print(
        Panel(
            f"[bold]Trace ID:[/bold] {trace_id}\n"
            f"[bold]Session ID:[/bold] {remote_trace.get('sessionId')}\n"
            f"[bold]Langfuse UI URL:[/bold] {backend.build_trace_url(trace_id)}\n"
            f"[bold]Persisted Observations:[/bold] {len(observations)} total "
            f"({len(spans)} Spans, {len(generations)} Generations)\n"
            f"[bold]Persisted Scores:[/bold] {len(scores)} "
            f"({', '.join(str(s.get('name')) for s in scores)})",
            title="1. Live Langfuse v2 Trace Verification",
        )
    )

    gen_table = Table(title="2. Persisted LLM Generations in Langfuse (Token Telemetry)")
    gen_table.add_column("Generation", style="cyan")
    gen_table.add_column("Model")
    gen_table.add_column("Tier", style="bold")
    gen_table.add_column("Prompt", justify="right")
    gen_table.add_column("Completion", justify="right")
    gen_table.add_column("Total Tokens", justify="right")
    for gen in generations:
        usage = gen.get("usage") or {}
        meta = gen.get("metadata") or {}
        gen_table.add_row(
            str(gen.get("name", "")),
            str(gen.get("model", "")),
            str(meta.get("tier", "unknown")).upper(),
            str(usage.get("input", 0)),
            str(usage.get("output", 0)),
            str(usage.get("total", 0)),
        )
    console.print(gen_table)

    score_table = Table(title="3. Persisted Scores (HITL Feedback & Outcome)")
    score_table.add_column("Score Name", style="green")
    score_table.add_column("Type")
    score_table.add_column("Value")
    score_table.add_column("Comment")
    for sc in scores:
        val = sc.get("stringValue") if sc.get("dataType") == "CATEGORICAL" else sc.get("value")
        score_table.add_row(
            str(sc.get("name", "")),
            str(sc.get("dataType", "")),
            str(val),
            str(sc.get("comment") or "")[:70],
        )
    console.print(score_table)

    assert len(spans) >= 5
    assert len(generations) >= 3
    assert any(s.get("name") == "human_decision" for s in scores)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_run_demo()))
