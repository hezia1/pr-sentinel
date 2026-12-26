"""Unit tests for Docker sandbox parsers, security kwargs, and service guardrails."""

from pathlib import Path

import pytest

from pr_sentinel.config.settings import Settings
from pr_sentinel.mcp_servers.docker_sandbox.models import SandboxSecuritySpec
from pr_sentinel.mcp_servers.docker_sandbox.parsers import (
    compact_log_excerpt,
    parse_mypy_output,
    parse_pytest_output,
    parse_ruff_json,
)
from pr_sentinel.mcp_servers.docker_sandbox.service import (
    ContainerExecutionResult,
    DockerSandboxError,
    DockerSandboxService,
    _build_container_kwargs,
)

SAMPLE_PYTEST_FAILURE = """\
F.
=================================== FAILURES ===================================
___________________________ test_buggy_multiply ____________________________
tests/test_math.py:12: in test_buggy_multiply
    assert buggy_multiply(3, 4) == 12
E   assert 7 == 12
E    +  where 7 = buggy_multiply(3, 4)
=========================== short test summary info ============================
FAILED tests/test_math.py::test_buggy_multiply - assert 7 == 12
========================= 1 failed, 1 passed in 0.08s ==========================
"""

SAMPLE_PYTEST_MISSING_DEP = """\
==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_web.py ________________________
ImportError while importing test module '/workspace/tests/test_web.py'.
E   ModuleNotFoundError: No module named 'fastapi'
=========================== short test summary info ============================
ERROR tests/test_web.py
========================= 1 error in 0.05s =====================================
"""


class _FakeRunner:
    def __init__(self, responses: list[ContainerExecutionResult]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[Path, list[str], SandboxSecuritySpec]] = []

    def run(
        self,
        *,
        repo_root: Path,
        command: list[str],
        security: SandboxSecuritySpec,
    ) -> ContainerExecutionResult:
        self.calls.append((repo_root, command, security))
        return self._responses.pop(0)


def test_parse_pytest_output_extracts_counts_and_compacted_traceback() -> None:
    parsed = parse_pytest_output(SAMPLE_PYTEST_FAILURE, exit_code=1)
    assert parsed.status == "failed"
    assert parsed.passed_count == 1
    assert parsed.failed_count == 1
    assert len(parsed.failures) == 1
    assert parsed.failures[0].node_id == "tests/test_math.py::test_buggy_multiply"
    assert "assert 7 == 12" in parsed.failures[0].summary
    assert "buggy_multiply(3, 4)" in parsed.failures[0].traceback_excerpt


def test_parse_pytest_output_detects_missing_dependency_degradation() -> None:
    parsed = parse_pytest_output(SAMPLE_PYTEST_MISSING_DEP, exit_code=2)
    assert parsed.status == "degraded"
    assert parsed.missing_module == "fastapi"


def test_compact_log_excerpt_truncates_middle_preserving_head_and_tail() -> None:
    huge = "HEAD_MARKER\n" + ("x" * 5000) + "\nTAIL_MARKER"
    compacted = compact_log_excerpt(huge, max_chars=400)
    assert "HEAD_MARKER" in compacted
    assert "TAIL_MARKER" in compacted
    assert "omitted" in compacted
    assert len(compacted) <= 450


def test_parse_ruff_json_and_mypy_output_normalize_workspace_paths() -> None:
    ruff_stdout = (
        '[{"code": "F401", "filename": "/workspace/src/app.py", '
        '"location": {"row": 1, "column": 8}, "message": "`os` imported but unused"}]'
    )
    ruff_diags = parse_ruff_json(ruff_stdout)
    assert len(ruff_diags) == 1
    assert ruff_diags[0].tool == "ruff"
    assert ruff_diags[0].file_path == "src/app.py"
    assert ruff_diags[0].line == 1
    assert ruff_diags[0].code == "F401"

    mypy_stdout = (
        "/workspace/src/app.py:10:12: error: Incompatible return value type "
        '(got "int", expected "str")  [return-value]\n'
    )
    mypy_diags = parse_mypy_output(mypy_stdout)
    assert len(mypy_diags) == 1
    assert mypy_diags[0].tool == "mypy"
    assert mypy_diags[0].file_path == "src/app.py"
    assert mypy_diags[0].line == 10
    assert mypy_diags[0].column == 12
    assert mypy_diags[0].code == "return-value"


def test_container_kwargs_enforce_hardened_isolation(tmp_path: Path) -> None:
    spec = SandboxSecuritySpec(
        image="pr-sentinel-sandbox:py312",
        network_mode="none",
        read_only_root=True,
        workspace_read_only=True,
        memory_limit="1g",
        cpu_limit=1.0,
        pids_limit=128,
        timeout_sec=60,
    )
    kwargs = _build_container_kwargs(
        repo_root=tmp_path,
        command=["python", "-m", "pytest"],
        security=spec,
    )
    assert kwargs["network_mode"] == "none"
    assert kwargs["read_only"] is True
    assert kwargs["mem_limit"] == "1g"
    assert kwargs["memswap_limit"] == "1g"
    assert kwargs["nano_cpus"] == 1_000_000_000
    assert kwargs["pids_limit"] == 128
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges:true"]
    assert kwargs["volumes"][str(tmp_path)] == {"bind": "/workspace", "mode": "ro"}
    assert "/tmp" in kwargs["tmpfs"]


def test_service_runs_pytest_timeout_degraded_and_static_analysis(tmp_path: Path) -> None:
    runner = _FakeRunner(
        [
            ContainerExecutionResult(
                exit_code=1,
                output=SAMPLE_PYTEST_FAILURE,
                timed_out=False,
                duration_ms=120.5,
            ),
            ContainerExecutionResult(
                exit_code=None,
                output="hanging...",
                timed_out=True,
                duration_ms=3005.0,
            ),
            ContainerExecutionResult(
                exit_code=None,
                output="",
                timed_out=False,
                duration_ms=5.0,
                degraded_reason="Docker daemon unreachable",
            ),
            ContainerExecutionResult(
                exit_code=1,
                output=(
                    '[{"code": "F401", "filename": "/workspace/src/a.py", '
                    '"location": {"row": 1, "column": 1}, "message": "unused"}]'
                ),
                timed_out=False,
                duration_ms=80.0,
            ),
            ContainerExecutionResult(
                exit_code=1,
                output="src/a.py:5: error: Bad type  [assignment]\n",
                timed_out=False,
                duration_ms=110.0,
            ),
        ]
    )
    service = DockerSandboxService(settings=Settings(_env_file=None), runner=runner)

    fail_res = service.run_targeted_pytest(tmp_path, ["tests/test_math.py::test_buggy_multiply"])
    assert fail_res.sandbox_status == "failed"
    assert fail_res.failed_count == 1
    assert fail_res.security.network_mode == "none"

    timeout_res = service.run_targeted_pytest(tmp_path, ["tests/test_hang.py"], timeout_sec=3)
    assert timeout_res.sandbox_status == "timeout"
    assert timeout_res.degraded_reason is not None and "timeout" in timeout_res.degraded_reason

    degraded_res = service.run_targeted_pytest(tmp_path, ["tests/test_math.py"])
    assert degraded_res.sandbox_status == "degraded"
    assert degraded_res.degraded_reason == "Docker daemon unreachable"

    static_res = service.run_static_analysis(tmp_path, ["src/a.py"], tools=["ruff", "mypy"])
    assert static_res.sandbox_status == "failed"
    assert static_res.total_issues == 2
    assert {d.tool for d in static_res.diagnostics} == {"ruff", "mypy"}


def test_service_blocks_path_traversal_and_flag_injection(tmp_path: Path) -> None:
    service = DockerSandboxService(settings=Settings(_env_file=None), runner=_FakeRunner([]))

    with pytest.raises(DockerSandboxError, match="Path traversal"):
        service.run_targeted_pytest(tmp_path, ["../outside/test_x.py"])

    with pytest.raises(DockerSandboxError, match="cannot start with '-'"):
        service.run_targeted_pytest(tmp_path, ["-k", "test_all"])

    with pytest.raises(DockerSandboxError, match="Path traversal"):
        service.run_static_analysis(tmp_path, ["../../etc/passwd"])

    with pytest.raises(DockerSandboxError, match="timeout_sec"):
        service.run_targeted_pytest(tmp_path, ["tests/test_a.py"], timeout_sec=999)
