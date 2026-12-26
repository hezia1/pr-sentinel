"""Tests for M8 cyclic LangGraph reflection (`skeptic_reviewer` -> `impact_analyzer`)."""

import subprocess
from pathlib import Path

import pytest

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.agent.nodes.skeptic import filter_ungrounded_findings
from pr_sentinel.agent.state import EvidenceReference, RiskFinding
from pr_sentinel.harness.guardrails import AgentHarness, BudgetConfig
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import LLMUsage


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
def two_hop_pr_repo(tmp_path: Path) -> Path:
    """Create a repo with 2-hop cross-file call chain so depth=1 triggers reflection to depth=2."""
    repo = tmp_path / "two_hop_repo"
    (repo / "src" / "shop").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Bob")
    _git(repo, "config", "user.email", "bob@example.com")

    (repo / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    core = repo / "src" / "shop" / "pricing.py"
    core.write_text(
        "def calc_price(base: float) -> float:\n    return round(base * 0.9, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "shop" / "service.py").write_text(
        "from shop.pricing import calc_price\n"
        "\n"
        "def quote_cart(base: float) -> float:\n"
        "    return calc_price(base)\n",
        encoding="utf-8",
    )
    (repo / "src" / "shop" / "api.py").write_text(
        "from shop.service import quote_cart\n"
        "\n"
        "def checkout_endpoint(base: float) -> dict[str, float]:\n"
        "    return {'price': quote_cart(base)}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from shop.pricing import calc_price\n"
        "\n"
        "def test_calc_price() -> None:\n"
        "    assert calc_price(100.0) == 90.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: initial shop pricing")

    _git(repo, "checkout", "-b", "feat/change-rate")
    core.write_text(
        "def calc_price(base: float) -> float:\n    return round(base * 0.85, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(pricing): adjust default discount rate")
    return repo


async def test_skeptic_reviewer_triggers_reflection_cycle_and_deepens_call_graph(
    two_hop_pr_repo: Path,
) -> None:
    """Starting at max_call_depth=1 triggers Skeptic reflection to impact_analyzer (depth=2)."""
    bundle = LocalGitLoader().load_diff(
        two_hop_pr_repo,
        base_ref="main",
        head_ref="feat/change-rate",
    )

    report = await run_pr_review(
        bundle,
        use_llm=False,
        enable_sandbox=False,
        max_call_depth=1,
        max_iterations=3,
    )

    assert report.iterations_completed == 2
    nodes_visited = [step.node for step in report.execution_trace]
    assert nodes_visited.count("impact_analyzer") == 2
    assert nodes_visited.count("skeptic_reviewer") == 2
    assert nodes_visited[-1] == "report_generator"

    # Depth 2 reflection uncovered transitive caller in `src/shop/api.py`
    assert "src/shop/api.py" in report.impact_summary["affected_files"]
    assert any(ev.event_type == "reflection_retry" for ev in report.guardrail_events)


async def test_hard_budget_guardrail_forces_convergence_and_skips_reflection(
    two_hop_pr_repo: Path,
) -> None:
    """When budget is already >= 85%, Skeptic Reviewer skips reflection and forces convergence."""
    bundle = LocalGitLoader().load_diff(
        two_hop_pr_repo,
        base_ref="main",
        head_ref="feat/change-rate",
    )
    harness = AgentHarness(
        budget_config=BudgetConfig(max_tokens=1_000, convergence_ratio=0.85, max_iterations=4)
    )
    # Pre-consume 90% of token budget
    harness.budget.record_llm_usage(
        LLMUsage(prompt_tokens=800, completion_tokens=100, total_tokens=900)
    )

    report = await run_pr_review(
        bundle,
        harness=harness,
        use_llm=False,
        enable_sandbox=False,
        max_call_depth=1,
    )

    assert report.iterations_completed == 1
    nodes_visited = [step.node for step in report.execution_trace]
    assert nodes_visited.count("impact_analyzer") == 1
    assert nodes_visited.count("skeptic_reviewer") == 1
    assert any(ev.event_type == "budget_converge" for ev in report.guardrail_events)
    assert report.budget_summary["force_converge"] is True


def test_filter_ungrounded_findings_removes_hallucinated_citations() -> None:
    harness = AgentHarness()
    findings = [
        RiskFinding(
            id="RISK-001",
            title="Valid grounded finding",
            risk_level="high",
            category="breaking_change",
            file_path="src/shop/pricing.py",
            line_start=1,
            description="Real caller impact",
            evidence=[
                EvidenceReference(
                    evidence_type="ast_call_chain",
                    source="src/shop/service.py::quote_cart",
                    summary="Calls calc_price",
                    line=4,
                )
            ],
        ),
        RiskFinding(
            id="RISK-002",
            title="Hallucinated finding with no evidence",
            risk_level="critical",
            category="security",
            file_path="src/shop/pricing.py",
            description="Invented SQL injection",
            evidence=[],
        ),
        RiskFinding(
            id="RISK-003",
            title="Hallucinated finding referencing nonexistent file",
            risk_level="high",
            category="other",
            file_path="src/shop/nonexistent_ghost.py",
            description="Ghost file reference",
            evidence=[
                EvidenceReference(
                    evidence_type="diff_hunk",
                    source="ghost",
                    summary="ghost",
                )
            ],
        ),
    ]

    kept, events = filter_ungrounded_findings(
        findings,
        known_files={"src/shop/pricing.py", "src/shop/service.py"},
        harness=harness,
    )

    assert [f.id for f in kept] == ["RISK-001"]
    assert len(events) == 2
    assert all(ev.event_type == "hallucination_filtered" for ev in events)
