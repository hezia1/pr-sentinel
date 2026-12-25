"""Unit tests for Tree-sitter Python AST analysis, call graph traversal, and test mapping."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from pr_sentinel.mcp_servers.ast_impact.models import DiffHunkRange
from pr_sentinel.mcp_servers.ast_impact.service import (
    ASTImpactError,
    ASTImpactService,
    infer_python_module_name,
)


@pytest.fixture
def sample_python_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_py_repo"
    (repo / "src" / "acme").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "acme" / "__init__.py").write_text(
        "from acme.core import compute_discount\n",
        encoding="utf-8",
    )

    # Core module with top-level constant, decorated function, async function, and class methods
    (repo / "src" / "acme" / "core.py").write_text(
        "DEFAULT_RATE = 0.1\n"
        "\n"
        "def trace(fn):\n"
        "    return fn\n"
        "\n"
        "@trace\n"
        "def compute_discount(amount: float, rate: float = DEFAULT_RATE) -> float:\n"
        "    return round(amount * rate, 2)\n"
        "\n"
        "class PricingEngine:\n"
        "    TAX = 0.08\n"
        "\n"
        "    async def quote(self, amount: float) -> float:\n"
        "        discount = compute_discount(amount)\n"
        "        return amount - discount\n"
        "\n"
        "def ping(n: int) -> int:\n"
        "    return pong(n - 1) if n > 0 else 0\n"
        "\n"
        "def pong(n: int) -> int:\n"
        "    return ping(n - 1) if n > 0 else 0\n",
        encoding="utf-8",
    )

    # 1-hop caller importing from package re-export and relative import
    (repo / "src" / "acme" / "checkout.py").write_text(
        "from acme import compute_discount as calc_disc\n"
        "from .core import PricingEngine\n"
        "\n"
        "def apply_coupon(total: float) -> float:\n"
        "    return total - calc_disc(total)\n"
        "\n"
        "async def build_invoice(total: float) -> float:\n"
        "    engine = PricingEngine()\n"
        "    return await engine.quote(total)\n",
        encoding="utf-8",
    )

    # 2-hop caller (API route) calling checkout.apply_coupon
    (repo / "src" / "acme" / "api.py").write_text(
        "from acme import checkout\n"
        "\n"
        "def handle_order_request(total: float) -> float:\n"
        "    return checkout.apply_coupon(total)\n",
        encoding="utf-8",
    )

    # Unrelated module with a same-named function that should NOT produce false positives
    (repo / "src" / "acme" / "unrelated.py").write_text(
        "def compute_discount(x: int) -> int:\n"
        "    return x\n"
        "\n"
        "def unrelated_caller() -> int:\n"
        "    return compute_discount(10)\n",
        encoding="utf-8",
    )

    # Module without any tests
    (repo / "src" / "acme" / "orphan.py").write_text(
        "def lonely() -> int:\n    return 42\n",
        encoding="utf-8",
    )

    # Tests covering core & checkout
    (repo / "tests" / "test_core.py").write_text(
        "from acme.core import compute_discount\n"
        "\n"
        "def test_compute_discount_basic() -> None:\n"
        "    assert compute_discount(100.0) == 10.0\n"
        "\n"
        "class TestPricing:\n"
        "    def test_discount_zero(self) -> None:\n"
        "        assert compute_discount(0.0) == 0.0\n",
        encoding="utf-8",
    )

    (repo / "tests" / "test_checkout.py").write_text(
        "from acme.checkout import apply_coupon\n"
        "\n"
        "def test_apply_coupon() -> None:\n"
        "    assert apply_coupon(100.0) == 90.0\n",
        encoding="utf-8",
    )

    return repo


def test_infer_python_module_name_handles_src_and_init() -> None:
    assert infer_python_module_name("src/pr_sentinel/ingestion/diff_parser.py") == (
        "pr_sentinel.ingestion.diff_parser"
    )
    assert infer_python_module_name("src/pr_sentinel/ingestion/__init__.py") == (
        "pr_sentinel.ingestion"
    )
    assert infer_python_module_name("tests/test_core.py") == "tests.test_core"


def test_parse_changed_symbols_handles_decorators_methods_class_attrs_and_module_lines(
    sample_python_repo: Path,
) -> None:
    service = ASTImpactService()
    result = service.parse_changed_symbols(
        sample_python_repo,
        "src/acme/core.py",
        [
            DiffHunkRange(start_line=1, end_line=1),  # DEFAULT_RATE (module level)
            DiffHunkRange(start_line=6, end_line=7),  # @trace + def compute_discount
            DiffHunkRange(start_line=11, end_line=11),  # PricingEngine.TAX (class attr)
            DiffHunkRange(start_line=14, end_line=14),  # async def quote body
        ],
    )

    assert result.language == "python"
    assert result.module_level_changed_lines == [1]

    by_qname = {sym.qualified_name: sym for sym in result.changed_symbols}
    assert set(by_qname) == {"compute_discount", "PricingEngine", "PricingEngine.quote"}

    discount_sym = by_qname["compute_discount"]
    assert discount_sym.kind == "function"
    assert discount_sym.decorators == ["@trace"]
    assert discount_sym.start_line == 6

    quote_sym = by_qname["PricingEngine.quote"]
    assert quote_sym.kind == "async_method"
    assert quote_sym.parent_class == "PricingEngine"


def test_find_callers_traces_two_hops_with_aliases_and_avoids_false_positives(
    sample_python_repo: Path,
) -> None:
    service = ASTImpactService()
    result = service.find_callers(
        sample_python_repo,
        "compute_discount",
        max_depth=2,
        file_path="src/acme/core.py",
    )

    assert len(result.target_nodes) == 1
    assert result.target_nodes[0].id == "src/acme/core.py::compute_discount"

    nodes_by_id = {node.id: node for node in result.nodes}
    # Depth 1 callers: PricingEngine.quote (same file), checkout.apply_coupon (alias import),
    # plus direct test callers in tests/test_core.py
    assert "src/acme/core.py::PricingEngine.quote" in nodes_by_id
    assert nodes_by_id["src/acme/core.py::PricingEngine.quote"].depth == 1
    assert "src/acme/checkout.py::apply_coupon" in nodes_by_id
    assert nodes_by_id["src/acme/checkout.py::apply_coupon"].depth == 1
    assert "tests/test_core.py::test_compute_discount_basic" in nodes_by_id
    assert nodes_by_id["tests/test_core.py::test_compute_discount_basic"].role == "test"

    # Depth 2 callers: api.handle_order_request -> checkout.apply_coupon,
    # checkout.build_invoice -> PricingEngine.quote, tests/test_checkout.py::test_apply_coupon
    assert "src/acme/api.py::handle_order_request" in nodes_by_id
    assert nodes_by_id["src/acme/api.py::handle_order_request"].depth == 2
    assert "src/acme/checkout.py::build_invoice" in nodes_by_id
    assert nodes_by_id["src/acme/checkout.py::build_invoice"].depth == 2
    assert "tests/test_checkout.py::test_apply_coupon" in nodes_by_id
    assert nodes_by_id["tests/test_checkout.py::test_apply_coupon"].role == "test"

    # Unrelated file's `unrelated_caller` must NOT be falsely linked
    assert "src/acme/unrelated.py::unrelated_caller" not in nodes_by_id


def test_find_callers_terminates_cleanly_on_mutual_recursion(sample_python_repo: Path) -> None:
    service = ASTImpactService()
    result = service.find_callers(
        sample_python_repo,
        "ping",
        max_depth=4,
        file_path="src/acme/core.py",
    )
    node_ids = {node.id for node in result.nodes}
    assert node_ids == {"src/acme/core.py::ping", "src/acme/core.py::pong"}
    edge_pairs = {(edge.source, edge.target) for edge in result.edges}
    assert edge_pairs == {
        ("src/acme/core.py::pong", "src/acme/core.py::ping"),
        ("src/acme/core.py::ping", "src/acme/core.py::pong"),
    }


def test_locate_related_tests_maps_pytest_targets_and_unmatched_files(
    sample_python_repo: Path,
) -> None:
    service = ASTImpactService()
    result = service.locate_related_tests(
        sample_python_repo,
        affected_files=["src/acme/core.py", "src/acme/checkout.py", "src/acme/orphan.py"],
        changed_symbols=["compute_discount", "apply_coupon"],
    )

    assert result.unmatched_files == ["src/acme/orphan.py"]
    assert "tests/test_core.py::test_compute_discount_basic" in result.pytest_targets
    assert "tests/test_core.py::TestPricing::test_discount_zero" in result.pytest_targets
    assert "tests/test_checkout.py::test_apply_coupon" in result.pytest_targets


def test_validation_and_security_guards(sample_python_repo: Path) -> None:
    service = ASTImpactService()

    with pytest.raises(ValidationError):
        DiffHunkRange(start_line=10, end_line=5)

    with pytest.raises(ASTImpactError, match="Path traversal"):
        service.parse_changed_symbols(
            sample_python_repo,
            "../outside.py",
            [DiffHunkRange(start_line=1, end_line=2)],
        )

    with pytest.raises(ASTImpactError, match="Unsupported file extension"):
        service.parse_changed_symbols(
            sample_python_repo,
            "README.md",
            [DiffHunkRange(start_line=1, end_line=2)],
        )

    with pytest.raises(ASTImpactError, match="was not found"):
        service.find_callers(sample_python_repo, "nonexistent_symbol_xyz")
