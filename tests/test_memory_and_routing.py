"""Unit and live pgvector integration tests for M11 RepoMemoryStore and ModelRouter."""

import json
import subprocess
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from pr_sentinel.agent.graph import run_pr_review
from pr_sentinel.config.settings import Settings
from pr_sentinel.ingestion.local_git_loader import LocalGitLoader
from pr_sentinel.llm.client import LLMResponse, LLMUsage
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import (
    DeterministicHashEmbedder,
    EmbeddingUnavailableError,
    InMemoryRepoMemoryStore,
    MemoryEntry,
    OpenAICompatibleEmbedder,
    PostgresRepoMemoryStore,
    build_embedder,
    compute_effective_score,
    cosine_similarity,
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


class _RecordingLLM:
    def __init__(self) -> None:
        self.seen_models: list[str] = []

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
        chosen = model or "default-model"
        self.seen_models.append(chosen)
        sys_msg = str(messages[0].get("content", ""))

        if "Triage Planner" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps(
                    {
                        "summary": "Triaged PR.",
                        "priority_files": ["src/shop/pricing.py"],
                        "search_keywords": ["calc_price"],
                        "hypotheses": [],
                        "run_sandbox": False,
                    }
                ),
                usage=LLMUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
            )
        if "Impact_Analyzer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content="done",
                usage=LLMUsage(prompt_tokens=80, completion_tokens=10, total_tokens=90),
            )
        if "Skeptic Reviewer" in sys_msg:
            return LLMResponse(
                model=chosen,
                content=json.dumps({"decision": "proceed_to_report", "rationale": "complete"}),
                usage=LLMUsage(prompt_tokens=90, completion_tokens=20, total_tokens=110),
            )
        return LLMResponse(
            model=chosen,
            content=json.dumps(
                {"overall_risk": "low", "executive_summary": "Light-model summary."}
            ),
            usage=LLMUsage(prompt_tokens=200, completion_tokens=50, total_tokens=250),
        )


class _FlakyRemoteEmbedder:
    """Embedder stub simulating a remote model that fails during query time."""

    def __init__(self, *, fail_next: bool = False, model_id: str = "openai:text-emb:256") -> None:
        self.fail_next = fail_next
        self._model_id = model_id
        self._inner = DeterministicHashEmbedder(dimension=256)

    @property
    def dimension(self) -> int:
        return 256

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, text: str) -> list[float]:
        if self.fail_next:
            raise EmbeddingUnavailableError("Simulated remote /embeddings outage")
        return self._inner.embed(text)


@pytest.fixture
def memory_demo_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "mem_shop_repo"
    (repo / "src" / "shop").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Alice")
    _git(repo, "config", "user.email", "alice@example.com")

    (repo / "src" / "shop" / "__init__.py").write_text("", encoding="utf-8")
    pricing = repo / "src" / "shop" / "pricing.py"
    pricing.write_text(
        "def calc_price(x: float) -> float:\n    return round(x * 0.9, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "shop" / "service.py").write_text(
        "from shop.pricing import calc_price\n"
        "\n"
        "def quote(x: float) -> float:\n"
        "    return calc_price(x)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_pricing.py").write_text(
        "from shop.pricing import calc_price\n"
        "\n"
        "def test_calc_price() -> None:\n"
        "    assert calc_price(10.0) == 9.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: initial pricing")

    _git(repo, "checkout", "-b", "feat/rate-change")
    pricing.write_text(
        "def calc_price(x: float) -> float:\n    return round(x * 0.85, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: update default rate")
    return repo


def test_deterministic_hash_embedder_ranks_matching_file_and_symbol_highest() -> None:
    embedder = DeterministicHashEmbedder(dimension=256)
    q = embedder.embed("src/shop/pricing.py calc_price breaking_change")
    v_match = embedder.embed("file:src/shop/pricing.py symbol:calc_price category:breaking_change")
    v_other = embedder.embed("file:infra/docker/network.yml symbol:nginx_proxy category:security")

    assert cosine_similarity(q, v_match) > cosine_similarity(q, v_other)
    assert cosine_similarity(q, v_match) > 0.4


def test_in_memory_repo_store_recall_and_repo_isolation() -> None:
    store = InMemoryRepoMemoryStore()
    store.record_false_positive_feedback(
        repo_full_name="acme/shop",
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Internal rate adjustments in calc_price are expected and safe.",
    )
    store.add_memory(
        MemoryEntry(
            repo_full_name="other/repo",
            memory_kind="false_positive",
            file_pattern="src/shop/pricing.py",
            category="breaking_change",
            content="Belongs to another repo and must not leak.",
        )
    )

    hits = store.recall("acme/shop", "src/shop/pricing.py calc_price breaking_change", top_k=5)
    assert len(hits) == 1
    assert hits[0].entry.repo_full_name == "acme/shop"
    assert hits[0].entry.symbol_name == "calc_price"
    assert hits[0].recall_mode == "vector"


def test_memory_deduplication_decay_ttl_and_soft_delete() -> None:
    store = InMemoryRepoMemoryStore()
    first = store.record_false_positive_feedback(
        repo_full_name="acme/shop",
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Initial dismissal.",
        reviewer="alice",
    )
    second = store.record_false_positive_feedback(
        repo_full_name="acme/shop",
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Confirmed again by Bob.",
        reviewer="bob",
    )
    # Upsert dedup: same ID preserved, confirm_count incremented, content updated
    assert second.id == first.id
    assert second.confirm_count == 2
    assert second.content == "Confirmed again by Bob."

    # Time decay & confirmation boost math
    now = datetime.now(tz=UTC)
    fresh_score = compute_effective_score(0.8, updated_at=now, confirm_count=2, now=now)
    stale_score = compute_effective_score(
        0.8,
        updated_at=now - timedelta(days=180),
        confirm_count=1,
        now=now,
    )
    assert fresh_score > 0.8
    assert stale_score == pytest.approx(0.2, abs=0.01)

    # Expired memory is excluded automatically
    store.add_memory(
        MemoryEntry(
            repo_full_name="acme/shop",
            memory_kind="false_positive",
            file_pattern="src/shop/legacy.py",
            category="regression_risk",
            content="Expired legacy dismissal.",
            expires_at=(now - timedelta(days=1)).isoformat(),
        )
    )
    expired_hits = store.recall("acme/shop", "src/shop/legacy.py regression_risk", top_k=5)
    assert not any(h.entry.file_pattern == "src/shop/legacy.py" for h in expired_hits)

    # Soft delete hides entry; re-confirming reactivates it
    assert store.deactivate_memory(first.id) is True
    assert store.recall("acme/shop", "src/shop/pricing.py calc_price breaking_change") == []

    reactivated = store.record_false_positive_feedback(
        repo_full_name="acme/shop",
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Re-confirmed.",
    )
    assert reactivated.id == first.id
    assert reactivated.is_active is True
    assert reactivated.confirm_count == 3


def test_embedding_space_isolation_factory_and_structured_fallback() -> None:
    # Factory chooses remote embedder only when dedicated embedding config is set
    offline_settings = Settings(llm_api_key=SecretStr("deepseek-only-key"))
    assert isinstance(build_embedder(offline_settings), DeterministicHashEmbedder)

    dedicated_settings = Settings(
        llm_embedding_base_url="https://embeddings.example.com/v1",
        llm_embedding_api_key=SecretStr("emb-key"),
        llm_embedding_model="bge-m3",
        llm_embedding_dim=512,
    )
    remote = build_embedder(dedicated_settings)
    assert isinstance(remote, OpenAICompatibleEmbedder)
    assert remote.model_id == "openai:bge-m3:512"

    # Strict embedding-space isolation + structured fallback when remote embedder fails
    flaky = _FlakyRemoteEmbedder(fail_next=False, model_id="openai:text-emb:256")
    store = InMemoryRepoMemoryStore(embedder=flaky)
    store.record_false_positive_feedback(
        repo_full_name="acme/shop",
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Safe internal constant update.",
    )

    # Simulate remote outage during recall -> structured fallback activates cleanly
    flaky.fail_next = True
    fallback_hits = store.recall(
        "acme/shop",
        "src/shop/pricing.py calc_price breaking_change",
        top_k=5,
    )
    assert len(fallback_hits) == 1
    assert fallback_hits[0].recall_mode == "structured_fallback"
    assert fallback_hits[0].effective_score >= 0.5

    # Simulate switching embedder model_id without re-embedding -> isolated (no mixed-space noise)
    other_space = _FlakyRemoteEmbedder(fail_next=False, model_id="openai:other-model:256")
    store._embedder = other_space
    assert store.recall("acme/shop", "src/shop/pricing.py calc_price breaking_change") == []


async def test_model_router_dispatches_strong_vs_light_and_tracks_tokens() -> None:
    fake_llm = _RecordingLLM()
    router = ModelRouter(
        strong_client=fake_llm,
        strong_model="strong-model-v1",
        light_model="light-model-v1",
    )

    assert router.resolve_model("triage_planning") == ("strong", "strong-model-v1")
    assert router.resolve_model("skeptic_review") == ("strong", "strong-model-v1")
    assert router.resolve_model("report_synthesis") == ("light", "light-model-v1")
    assert router.resolve_model("log_extraction") == ("light", "light-model-v1")

    await router.complete_for_task(
        "triage_planning",
        [{"role": "system", "content": "Triage Planner"}],
        node_name="triage_planner",
    )
    await router.complete_for_task(
        "report_synthesis",
        [{"role": "system", "content": "Report Generator"}],
        node_name="report_generator",
    )

    assert fake_llm.seen_models == ["strong-model-v1", "light-model-v1"]
    summary = router.get_summary()
    assert summary.strong_calls == 1
    assert summary.light_calls == 1
    assert summary.strong_tokens == 130
    assert summary.light_tokens == 250
    assert summary.light_call_ratio == 0.5
    assert summary.light_token_ratio > 0.6


async def test_closed_loop_false_positive_suppression_and_routed_graph(
    memory_demo_repo: Path,
) -> None:
    """Verify: Run 1 flags finding -> save false positive -> Run 2 suppresses it + routes tiers."""
    bundle = LocalGitLoader().load_diff(
        memory_demo_repo,
        base_ref="main",
        head_ref="feat/rate-change",
    )
    store = InMemoryRepoMemoryStore()

    # Run 1 without memory
    report1 = await run_pr_review(
        bundle,
        memory_store=store,
        use_llm=False,
        enable_sandbox=False,
    )
    breaking = [f for f in report1.findings if f.category == "breaking_change"]
    assert len(breaking) == 1
    assert report1.suppressed_findings_count == 0

    # Record human false-positive dismissal
    store.record_false_positive_feedback(
        repo_full_name=bundle.metadata.repo_full_name,
        file_pattern="src/shop/pricing.py",
        symbol_name="calc_price",
        category="breaking_change",
        rationale="Constant discount tweaks in calc_price are safe.",
        reviewer="alice",
    )

    # Run 2 with memory + ModelRouter
    router = ModelRouter(
        strong_client=_RecordingLLM(),
        strong_model="strong-reasoner",
        light_model="light-summarizer",
    )
    report2 = await run_pr_review(
        bundle,
        model_router=router,
        memory_store=store,
        use_llm=True,
        enable_sandbox=False,
    )

    assert report2.recalled_memories_count >= 1
    assert report2.suppressed_findings_count == 1
    assert not any(f.category == "breaking_change" for f in report2.findings)
    assert any(ev.event_type == "false_positive_suppressed" for ev in report2.guardrail_events)

    # Verify routing logs recorded both strong (triage/impact/skeptic) and light (report) tiers
    assert report2.routing_summary["strong_calls"] >= 2
    assert report2.routing_summary["light_calls"] == 1
    assert report2.routing_summary["light_model"] == "light-summarizer"
    assert report2.routing_summary["strong_model"] == "strong-reasoner"


@pytest.mark.integration
def test_live_postgres_pgvector_memory_write_recall_and_cleanup() -> None:
    """Live PostgreSQL + pgvector test: schema migration, upsert dedup, recall, soft-delete."""
    store = PostgresRepoMemoryStore()
    store.ensure_schema()

    repo_name = f"test_pgvec_{uuid.uuid4().hex[:10]}"
    try:
        saved1 = store.record_false_positive_feedback(
            repo_full_name=repo_name,
            file_pattern="src/billing/pricing.py",
            symbol_name="compute_total",
            category="breaking_change",
            rationale="Verified backward compatible pricing helper refactor.",
            reviewer="qa-lead",
        )
        # Re-confirm same false positive -> atomic upsert merges row & increments confirm_count
        saved2 = store.record_false_positive_feedback(
            repo_full_name=repo_name,
            file_pattern="src/billing/pricing.py",
            symbol_name="compute_total",
            category="breaking_change",
            rationale="Confirmed twice: pricing refactor is safe.",
            reviewer="staff-eng",
        )
        assert saved2.id == saved1.id
        assert saved2.confirm_count == 2

        store.add_memory(
            MemoryEntry(
                repo_full_name=repo_name,
                memory_kind="coding_standard",
                file_pattern="src/auth/*.py",
                category="security",
                content="Always enforce constant-time HMAC signature verification.",
            )
        )

        hits = store.recall(
            repo_name,
            "src/billing/pricing.py compute_total breaking_change",
            top_k=5,
            min_similarity=0.15,
            memory_kinds=["false_positive"],
        )
        assert len(hits) == 1
        assert hits[0].entry.id == saved1.id
        assert hits[0].entry.confirm_count == 2
        assert hits[0].effective_score >= hits[0].similarity
        assert hits[0].recall_mode == "vector"

        # Soft-delete removes it from active recalls immediately
        assert store.deactivate_memory(saved1.id) is True
        after_revoke = store.recall(
            repo_name,
            "src/billing/pricing.py compute_total breaking_change",
            top_k=5,
            min_similarity=0.15,
            memory_kinds=["false_positive"],
        )
        assert after_revoke == []
    finally:
        deleted = store.delete_repo_memories(repo_name)
        assert deleted == 2
