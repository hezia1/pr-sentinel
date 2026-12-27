"""Tests for M9 LangGraph checkpoint persistence, HITL interrupt/resume, and Time-Travel."""

import subprocess
import uuid
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from pr_sentinel.agent.checkpointer import build_checkpoint_serializer
from pr_sentinel.agent.graph import get_review_history, resume_pr_review, start_pr_review
from pr_sentinel.agent.nodes.skeptic import should_require_hitl
from pr_sentinel.agent.state import EvidenceReference, HumanDecision, RiskFinding
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


@pytest.fixture
def high_risk_pr_repo(tmp_path: Path) -> Path:
    """Create a Git repo with a historical revert + cross-file callers to trigger HIGH risk HITL."""
    repo = tmp_path / "hitl_repo"
    (repo / "src" / "payments").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src" / "payments" / "__init__.py").write_text("", encoding="utf-8")
    ledger = repo / "src" / "payments" / "ledger.py"
    ledger.write_text(
        "def settle(amount: float) -> float:\n    return round(amount, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "payments" / "service.py").write_text(
        "from payments.ledger import settle\n"
        "\n"
        "def process_charge(amount: float) -> float:\n"
        "    return settle(amount)\n",
        encoding="utf-8",
    )
    (repo / "src" / "payments" / "api.py").write_text(
        "from payments.service import process_charge\n"
        "\n"
        "def handle_payment(amount: float) -> dict[str, float]:\n"
        "    return {'settled': process_charge(amount)}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_ledger.py").write_text(
        "from payments.ledger import settle\n"
        "\n"
        "def test_settle() -> None:\n"
        "    assert settle(10.5) == 10.5\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(payments): initial ledger")

    ledger.write_text(
        "def settle(amount: float) -> float:\n    return round(max(0.0, amount), 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "fix(payments): clamp negative amounts")

    ledger.write_text(
        "def settle(amount: float) -> float:\n    return round(amount, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", 'Revert "fix(payments): clamp negative amounts"')

    _git(repo, "checkout", "-b", "feat/new-rounding")
    ledger.write_text(
        "def settle(amount: float) -> float:\n    return round(amount, 4)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(payments): change settlement precision")
    return repo


def test_should_require_hitl_trigger_rules() -> None:
    high_finding = RiskFinding(
        id="RISK-001",
        title="Revert hotspot",
        risk_level="high",
        category="hotspot_churn",
        file_path="a.py",
        description="Hotspot",
        evidence=[EvidenceReference(evidence_type="git_history", source="a.py", summary="revert")],
    )
    med_finding = high_finding.model_copy(update={"risk_level": "medium"})

    assert should_require_hitl([high_finding], "passed", enable_hitl=False)[0] is False
    assert should_require_hitl([high_finding], "passed", enable_hitl=True)[0] is True
    assert should_require_hitl([med_finding], "failed", enable_hitl=True)[0] is True
    assert should_require_hitl([med_finding], "timeout", enable_hitl=True)[0] is True
    assert should_require_hitl([med_finding], "passed", enable_hitl=True)[0] is False


async def test_hitl_suspend_resume_investigate_more_and_final_approve(
    high_risk_pr_repo: Path,
) -> None:
    """Verify high-risk PR pauses at HITL_Gate, loops on `investigate_more`, then approves."""
    bundle = LocalGitLoader().load_diff(
        high_risk_pr_repo,
        base_ref="main",
        head_ref="feat/new-rounding",
    )
    saver = MemorySaver(serde=build_checkpoint_serializer())
    thread_id = f"test-hitl-{uuid.uuid4().hex[:8]}"

    # 1. Start review -> must suspend at HITL_Gate because ledger.py is a reverted hotspot (HIGH)
    paused = await start_pr_review(
        bundle,
        thread_id=thread_id,
        checkpointer=saver,
        use_llm=False,
        enable_sandbox=False,
        enable_hitl=True,
        max_call_depth=2,
    )
    assert paused.status == "interrupted"
    assert paused.report is None
    assert paused.interrupt_payload is not None
    assert paused.interrupt_payload.overall_risk == "high"
    assert paused.interrupt_payload.thread_id == thread_id

    # 2. Resume with `investigate_more` -> loops back to impact_analyzer and re-suspends for signoff
    re_paused = await resume_pr_review(
        thread_id,
        HumanDecision(
            action="investigate_more",
            reviewer="alice",
            follow_up_instructions="Double-check transitive callers in payments.api",
            target_symbols=["settle"],
        ),
        checkpointer=saver,
        use_llm=False,
    )
    assert re_paused.status == "interrupted"
    assert re_paused.interrupt_payload is not None

    # 3. Resume with `approve` -> finishes report_generator with full human decision history
    finished = await resume_pr_review(
        thread_id,
        HumanDecision(
            action="approve",
            reviewer="alice",
            comment="Reviewed transitive callers; precision change is backward-compatible.",
        ),
        checkpointer=saver,
        use_llm=False,
    )
    assert finished.status == "completed"
    assert finished.report is not None
    assert finished.report.thread_id == thread_id
    assert finished.report.human_decision is not None
    assert finished.report.human_decision.action == "approve"
    assert [d.action for d in finished.report.human_decision_history] == [
        "investigate_more",
        "approve",
    ]
    assert finished.report.iterations_completed >= 2
    assert "APPROVE" in finished.report.executive_summary

    # 4. Time-Travel checkpoint history inspection
    history = await get_review_history(thread_id, checkpointer=saver, limit=25)
    assert len(history) >= 6
    assert any(snap.has_interrupt for snap in history)


async def test_hitl_resume_reject_completes_report(high_risk_pr_repo: Path) -> None:
    bundle = LocalGitLoader().load_diff(
        high_risk_pr_repo,
        base_ref="main",
        head_ref="feat/new-rounding",
    )
    saver = MemorySaver(serde=build_checkpoint_serializer())
    thread_id = f"test-reject-{uuid.uuid4().hex[:8]}"

    paused = await start_pr_review(
        bundle,
        thread_id=thread_id,
        checkpointer=saver,
        use_llm=False,
        enable_sandbox=False,
        enable_hitl=True,
    )
    assert paused.status == "interrupted"

    rejected = await resume_pr_review(
        thread_id,
        HumanDecision(
            action="reject",
            reviewer="sec-lead",
            comment="Precision change breaks billing invoice rounding contract.",
        ),
        checkpointer=saver,
        use_llm=False,
    )
    assert rejected.status == "completed"
    assert rejected.report is not None
    assert rejected.report.human_decision is not None
    assert rejected.report.human_decision.action == "reject"
    assert "REJECT" in rejected.report.executive_summary


@pytest.mark.integration
async def test_postgres_checkpoint_suspend_and_resume_across_fresh_connections(
    high_risk_pr_repo: Path,
) -> None:
    """Live PostgreSQL integration test simulating process restart between suspend and resume."""
    bundle = LocalGitLoader().load_diff(
        high_risk_pr_repo,
        base_ref="main",
        head_ref="feat/new-rounding",
    )
    thread_id = f"pg-hitl-{uuid.uuid4().hex[:10]}"

    # Phase 1: open Postgres connection pool, run until HITL_Gate interrupt, then close completely
    paused = await start_pr_review(
        bundle,
        thread_id=thread_id,
        checkpointer_backend="postgres",
        use_llm=False,
        enable_sandbox=False,
        enable_hitl=True,
    )
    assert paused.status == "interrupted"
    assert paused.interrupt_payload is not None
    assert paused.checkpoint_id

    # Phase 2: brand-new Postgres connection pool inspects Time-Travel history
    history_mid = await get_review_history(
        thread_id,
        checkpointer_backend="postgres",
        limit=20,
    )
    assert len(history_mid) >= 4
    assert history_mid[0].has_interrupt is True
    assert history_mid[0].next_nodes == ["hitl_gate"]

    # Phase 3: brand-new Postgres connection pool resumes from persisted checkpoint & completes
    resumed = await resume_pr_review(
        thread_id,
        HumanDecision(
            action="approve",
            reviewer="lead-eng",
            comment="Approved after verifying checkpoint recovery from PostgreSQL.",
        ),
        checkpointer_backend="postgres",
        use_llm=False,
    )
    assert resumed.status == "completed"
    assert resumed.report is not None
    assert resumed.report.thread_id == thread_id
    assert resumed.report.human_decision is not None
    assert resumed.report.human_decision.action == "approve"
    assert resumed.report.human_decision.reviewer == "lead-eng"
