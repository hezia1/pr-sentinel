"""End-to-end tests for M7 LangGraph state machine, parallel fan-out/fan-in, and LLM client."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.agent.mcp_client import MCPServerConfig, default_mcp_server_configs
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import (
    LLMClientError,
    LLMResponse,
    LLMToolCall,
    OpenAICompatibleLLMClient,
)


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
def realistic_buggy_pr_repo(tmp_path: Path) -> Path:
    """Create a Git repo with revert history, cross-file callers, and a buggy PR branch."""
    repo = tmp_path / "billing_repo"
    (repo / "src" / "billing").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src" / "billing" / "__init__.py").write_text("", encoding="utf-8")
    pricing_file = repo / "src" / "billing" / "pricing.py"
    pricing_file.write_text(
        "def compute_total(subtotal: float, discount: float = 0.0) -> float:\n"
        "    if discount < 0:\n"
        "        raise ValueError('discount must be non-negative')\n"
        "    return round(subtotal - discount, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "billing" / "checkout.py").write_text(
        "from billing.pricing import compute_total\n"
        "\n"
        "def finalize_order(subtotal: float, discount: float) -> float:\n"
        "    return compute_total(subtotal, discount)\n",
        encoding="utf-8",
    )
    (repo / "src" / "billing" / "api.py").write_text(
        "from billing.checkout import finalize_order\n"
        "\n"
        "def post_checkout(subtotal: float, discount: float) -> dict[str, float]:\n"
        "    return {'total': finalize_order(subtotal, discount)}\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from billing.pricing import compute_total\n"
        "\n"
        "def test_compute_total_applies_discount() -> None:\n"
        "    assert compute_total(100.0, 15.0) == 85.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat(billing): initial pricing and checkout pipeline")

    # Add a historical bugfix + revert on pricing.py so Git Archaeology flags it as a hotspot
    pricing_file.write_text(
        "def compute_total(subtotal: float, discount: float = 0.0) -> float:\n"
        "    if discount < 0:\n"
        "        raise ValueError('discount must be non-negative')\n"
        "    return round(max(0.0, subtotal - discount), 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "fix(billing): clamp negative total after discount")

    pricing_file.write_text(
        "def compute_total(subtotal: float, discount: float = 0.0) -> float:\n"
        "    if discount < 0:\n"
        "        raise ValueError('discount must be non-negative')\n"
        "    return round(subtotal - discount, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", 'Revert "fix(billing): clamp negative total after discount"')

    # Feature branch PR introducing a breaking regression + mypy type error
    _git(repo, "checkout", "-b", "feat/broken-discount")
    pricing_file.write_text(
        "def compute_total(subtotal: float, discount: float = 0.0) -> float:\n"
        "    # BUG: accidentally adds discount instead of subtracting\n"
        "    return round(subtotal + discount, 2)\n"
        "\n"
        "def bad_helper(x: int) -> str:\n"
        "    return x\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "refactor(billing): simplify compute_total calculation")

    return repo


class _FakeLLMClient:
    """Deterministic fake LLM testing triage JSON, AST tool-calling loop, and report refinement."""

    def __init__(self, repo_path: Path) -> None:
        self._repo_path = repo_path
        self.calls: int = 0
        self._did_tool_call = False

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
        self.calls += 1
        system_msg = str(messages[0].get("content", ""))

        if "Triage Planner" in system_msg:
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "LLM triaged high-impact pricing refactor.",
                        "priority_files": ["src/billing/pricing.py"],
                        "search_keywords": ["discount", "compute_total"],
                        "hypotheses": [
                            {
                                "title": "Discount sign inversion in compute_total",
                                "category": "regression_risk",
                                "file_path": "src/billing/pricing.py",
                                "rationale": "Pricing logic changed on a reverted hotspot file.",
                                "keywords": ["discount"],
                            }
                        ],
                        "run_sandbox": True,
                    }
                )
            )

        if "Impact_Analyzer" in system_msg and tools:
            if not self._did_tool_call:
                self._did_tool_call = True
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id="call_ast_1",
                            name="find_callers",
                            arguments={
                                "repo_path": str(self._repo_path),
                                "symbol_name": "compute_total",
                                "max_depth": 2,
                                "file_path": "src/billing/pricing.py",
                            },
                        )
                    ],
                )
            return LLMResponse(content="done")

        if "Skeptic Reviewer" in system_msg:
            return LLMResponse(
                content=json.dumps(
                    {
                        "decision": "proceed_to_report",
                        "rationale": "All key AST and Git evidence verified.",
                    }
                )
            )

        # Report generator tries to downgrade to "low" — safety guard must preserve baseline risk!
        return LLMResponse(
            content=json.dumps(
                {
                    "overall_risk": "low",
                    "executive_summary": "LLM-refined summary grounded in AST & Git evidence.",
                }
            )
        )


async def test_langgraph_pipeline_runs_parallel_branches_and_llm_tool_loop(
    realistic_buggy_pr_repo: Path,
) -> None:
    """Verify full M7 StateGraph topology with real AST+Git MCP servers and fake LLM."""
    bundle = LocalGitLoader().load_diff(
        realistic_buggy_pr_repo,
        base_ref="main",
        head_ref="feat/broken-discount",
    )
    fake_llm = _FakeLLMClient(realistic_buggy_pr_repo)

    report = await run_pr_review(
        bundle,
        llm=fake_llm,
        use_llm=True,
        enable_sandbox=False,  # Fast deterministic run without Docker
    )

    assert report.llm_mode == "llm"
    assert report.sandbox_status == "skipped"
    assert report.overall_risk == "high"  # Safety guard prevents LLM downgrade below baseline high
    assert report.executive_summary == "LLM-refined summary grounded in AST & Git evidence."
    assert fake_llm.calls >= 3

    # Verify topological order: triage -> parallel(impact, git) -> aggregator -> sandbox -> report
    node_order = [step.node for step in report.execution_trace]
    assert node_order[0] == "triage_planner"
    assert set(node_order[1:3]) == {"impact_analyzer", "git_archaeologist"}
    assert node_order[3:] == [
        "evidence_aggregator",
        "sandbox_verifier",
        "skeptic_reviewer",
        "report_generator",
    ]

    # Verify both AST call chain and Git revert evidence are present in findings
    evidence_types = {ev.evidence_type for f in report.findings for ev in f.evidence}
    assert "ast_call_chain" in evidence_types
    assert "git_history" in evidence_types
    assert report.impact_summary["upstream_callers_count"] >= 2
    assert "src/billing/pricing.py" in report.git_archaeology_summary["high_risk_files"]


async def test_langgraph_pipeline_degrades_gracefully_when_sandbox_server_down(
    realistic_buggy_pr_repo: Path,
) -> None:
    """If docker-sandbox MCP server fails to start, LangGraph still finishes with AST+Git report."""
    bundle = LocalGitLoader().load_diff(
        realistic_buggy_pr_repo,
        base_ref="main",
        head_ref="feat/broken-discount",
    )
    configs = [
        MCPServerConfig(
            name="docker-sandbox",
            command=sys.executable,
            args=["-c", "import sys; sys.exit(1)"],
            optional=True,
            startup_timeout_sec=5.0,
        )
        if cfg.name == "docker-sandbox"
        else cfg
        for cfg in default_mcp_server_configs()
    ]

    report = await run_pr_review(
        bundle,
        server_configs=configs,
        use_llm=False,
        enable_sandbox=True,
    )

    assert report.sandbox_status == "degraded"
    assert "docker-sandbox" in report.degraded_components
    assert report.llm_mode == "heuristic_fallback"
    assert len(report.findings) >= 2


@pytest.mark.integration
async def test_langgraph_pipeline_live_end_to_end_with_docker_sandbox(
    realistic_buggy_pr_repo: Path,
) -> None:
    """Full live M7 acceptance test combining AST + Git + Docker pytest/mypy into ReviewReport."""
    bundle = LocalGitLoader().load_diff(
        realistic_buggy_pr_repo,
        base_ref="main",
        head_ref="feat/broken-discount",
    )

    report = await run_pr_review(
        bundle,
        use_llm=False,
        enable_sandbox=True,
        sandbox_timeout_sec=30,
    )

    assert report.sandbox_status == "failed"
    assert report.overall_risk == "high"

    evidence_types = {ev.evidence_type for f in report.findings for ev in f.evidence}
    assert "ast_call_chain" in evidence_types
    assert "git_history" in evidence_types
    assert "pytest_sandbox" in evidence_types
    assert "static_analysis" in evidence_types

    categories = {f.category for f in report.findings}
    assert "test_failure" in categories
    assert "static_analysis" in categories
    assert "breaking_change" in categories
    assert "hotspot_churn" in categories


async def test_openai_compatible_llm_client_parses_content_tool_calls_and_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("model") == "bad-model":
            return httpx.Response(401, text="Unauthorized", request=request)
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {
                            "content": "Checking callers.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "find_callers",
                                        "arguments": '{"symbol_name": "foo"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as async_http:
        client = OpenAICompatibleLLMClient(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            client=async_http,
        )
        assert client.is_configured is True

        res = await client.complete([{"role": "user", "content": "hi"}])
        assert res.content == "Checking callers."
        assert len(res.tool_calls) == 1
        assert res.tool_calls[0].name == "find_callers"
        assert res.tool_calls[0].arguments == {"symbol_name": "foo"}
        assert res.usage.total_tokens == 125

        with pytest.raises(LLMClientError, match="HTTP 401"):
            await client.complete([{"role": "user", "content": "hi"}], model="bad-model")
