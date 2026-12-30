"""Unit tests for Docker sandbox parsers, security kwargs, and service guardrails."""

import threading
import time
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
    service = DockerSandboxService(
        settings=Settings(_env_file=None, sandbox_workspace_mode="ro_mount"),
        runner=runner,
        parallel_static_tools=False,
    )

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


def test_auto_mode_retries_in_ephemeral_copy_without_mutating_host_repo(tmp_path: Path) -> None:
    """In `auto` mode, Read-only FS failure retries once in an isolated copy and cleans up."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.txt").write_text("skip me", encoding="utf-8")

    observed_mounts: list[tuple[Path, SandboxSecuritySpec]] = []

    class _ReadOnlyRetryRunner:
        def run(
            self,
            *,
            repo_root: Path,
            command: list[str],
            security: SandboxSecuritySpec,
        ) -> ContainerExecutionResult:
            observed_mounts.append((repo_root, security))
            if security.workspace_isolation_mode == "ro_mount":
                return ContainerExecutionResult(
                    exit_code=1,
                    output="OSError: [Errno 30] Read-only file system: '/workspace/test.db'",
                    timed_out=False,
                    duration_ms=42.0,
                )
            # Inside isolated copy: verify `.venv` skipped and write a temp artifact safely
            assert (repo_root / "src" / "app.py").is_file()
            assert not (repo_root / ".venv").exists()
            (repo_root / "test.db").write_text("ephemeral write ok", encoding="utf-8")
            return ContainerExecutionResult(
                exit_code=0,
                output="========================= 1 passed in 0.05s ==========================\n",
                timed_out=False,
                duration_ms=65.0,
            )

    service = DockerSandboxService(
        settings=Settings(_env_file=None, sandbox_workspace_mode="auto"),
        runner=_ReadOnlyRetryRunner(),
    )
    res = service.run_targeted_pytest(tmp_path, ["tests/test_db.py"])
    assert res.sandbox_status == "passed"
    assert res.passed_count == 1
    assert len(observed_mounts) == 2

    first_root, first_sec = observed_mounts[0]
    second_root, second_sec = observed_mounts[1]
    assert first_root == tmp_path.resolve()
    assert first_sec.workspace_isolation_mode == "ro_mount"
    assert first_sec.workspace_read_only is True

    assert second_root != tmp_path.resolve()
    assert second_sec.workspace_isolation_mode == "ephemeral_copy"
    assert second_sec.workspace_read_only is False
    assert second_sec.read_only_root is True
    assert second_sec.network_mode == "none"
    assert second_sec.workspace_fallback_reason is not None
    # Host repo remains untouched and temporary copy is cleaned up after run
    assert not (tmp_path / "test.db").exists()
    assert not second_root.exists()


def test_ephemeral_copy_size_guard_falls_back_to_ro_mount(tmp_path: Path) -> None:
    """Repositories exceeding `sandbox_copy_max_mb` fall back cleanly to `ro_mount`."""
    (tmp_path / "big.bin").write_bytes(b"a" * (1_200_000))
    runner = _FakeRunner(
        [
            ContainerExecutionResult(
                exit_code=0,
                output="1 passed in 0.02s\n",
                timed_out=False,
                duration_ms=20.0,
            )
        ]
    )
    service = DockerSandboxService(
        settings=Settings(
            _env_file=None,
            sandbox_workspace_mode="ephemeral_copy",
            sandbox_copy_max_mb=1,
        ),
        runner=runner,
    )
    res = service.run_targeted_pytest(tmp_path, ["tests/test_a.py"])
    assert res.sandbox_status == "passed"
    assert res.security.workspace_isolation_mode == "ro_mount"
    assert res.security.workspace_read_only is True
    assert res.security.workspace_fallback_reason is not None
    assert "sandbox_copy_max_mb" in res.security.workspace_fallback_reason


def test_static_analysis_runs_ruff_and_mypy_concurrently(tmp_path: Path) -> None:
    """Verify `run_static_analysis` executes ruff and mypy concurrently in deterministic order."""
    lock = threading.Lock()
    active = 0
    peak = 0

    class _ParallelStaticRunner:
        def run(
            self,
            *,
            repo_root: Path,
            command: list[str],
            security: SandboxSecuritySpec,
        ) -> ContainerExecutionResult:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.12)
                if command[0] == "ruff":
                    return ContainerExecutionResult(
                        exit_code=1,
                        output=(
                            '[{"code": "F401", "filename": "/workspace/src/a.py", '
                            '"location": {"row": 1, "column": 1}, "message": "unused"}]'
                        ),
                        timed_out=False,
                        duration_ms=120.0,
                    )
                return ContainerExecutionResult(
                    exit_code=1,
                    output="src/a.py:5: error: Bad type  [assignment]\n",
                    timed_out=False,
                    duration_ms=120.0,
                )
            finally:
                with lock:
                    active -= 1

    service = DockerSandboxService(
        settings=Settings(_env_file=None),
        runner=_ParallelStaticRunner(),
        parallel_static_tools=True,
    )
    res = service.run_static_analysis(tmp_path, ["src/a.py"], tools=["ruff", "mypy"])
    assert peak >= 2
    assert res.sandbox_status == "failed"
    assert [d.tool for d in res.diagnostics] == ["ruff", "mypy"]
    assert res.security.workspace_isolation_mode == "ro_mount"
