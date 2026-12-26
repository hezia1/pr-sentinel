"""Hardened Docker sandbox execution engine for targeted pytest and static analysis."""

from __future__ import annotations

import contextlib
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

import docker
from docker.errors import APIError, DockerException, ImageNotFound, NotFound
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.mcp_servers.docker_sandbox.models import (
    PytestRunResult,
    SandboxExecutionStatus,
    SandboxSecuritySpec,
    StaticAnalysisResult,
    StaticDiagnostic,
    StaticToolName,
)
from pr_sentinel.mcp_servers.docker_sandbox.parsers import (
    parse_mypy_output,
    parse_pytest_output,
    parse_ruff_json,
)

MAX_SANDBOX_TIMEOUT_SEC = 300
MAX_TARGETS_PER_RUN = 50

_SAFE_NODE_SELECTOR_RE = re.compile(r"^[A-Za-z0-9_.\-\[\],:= /]+$")


class DockerSandboxError(RuntimeError):
    """Raised on invalid user inputs before launching a sandbox container."""


@dataclass(frozen=True, slots=True)
class ContainerExecutionResult:
    """Low-level result returned by the isolated container runner."""

    exit_code: int | None
    output: str
    timed_out: bool
    duration_ms: float
    degraded_reason: str | None = None


class ContainerRunner(Protocol):
    """Abstraction over Docker container execution to enable deterministic unit testing."""

    def run(
        self,
        *,
        repo_root: Path,
        command: list[str],
        security: SandboxSecuritySpec,
    ) -> ContainerExecutionResult: ...


def _validate_repo_dir(repo_path: str | Path) -> Path:
    resolved = Path(repo_path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise DockerSandboxError(f"Repository directory does not exist: {resolved}")
    return resolved


def _validate_relative_path(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise DockerSandboxError("Path cannot be empty.")
    if cleaned.startswith(("/", "-")) or re.match(r"^[A-Za-z]:", cleaned):
        raise DockerSandboxError(
            f"Path must be a repository-relative POSIX path without leading '-': '{raw_path}'."
        )
    parts = PurePosixPath(cleaned).parts
    if ".." in parts:
        raise DockerSandboxError(f"Path traversal ('..') is not allowed: '{raw_path}'.")
    normalized = "/".join(part for part in parts if part not in {"", "."})
    if not normalized:
        raise DockerSandboxError(f"Invalid relative path: '{raw_path}'.")
    return normalized


def _validate_pytest_target(raw_target: str) -> str:
    cleaned = raw_target.strip()
    if not cleaned:
        raise DockerSandboxError("Pytest target cannot be empty.")
    if cleaned.startswith("-"):
        raise DockerSandboxError(f"Pytest target cannot start with '-': '{raw_target}'.")

    file_part, sep, selector_part = cleaned.partition("::")
    normalized_file = _validate_relative_path(file_part)
    if not sep:
        return normalized_file

    if not selector_part or not _SAFE_NODE_SELECTOR_RE.match(selector_part):
        raise DockerSandboxError(f"Invalid pytest node selector in target: '{raw_target}'.")
    return f"{normalized_file}::{selector_part}"


def _build_container_kwargs(
    *,
    repo_root: Path,
    command: list[str],
    security: SandboxSecuritySpec,
) -> dict[str, Any]:
    """Build hardened Docker SDK `containers.create` kwargs enforcing PRD 5.1 isolation."""
    return {
        "image": security.image,
        "command": command,
        "working_dir": "/workspace",
        "network_mode": security.network_mode,
        "mem_limit": security.memory_limit,
        "memswap_limit": security.memory_limit,
        "nano_cpus": int(security.cpu_limit * 1_000_000_000),
        "pids_limit": security.pids_limit,
        "read_only": security.read_only_root,
        "tmpfs": {"/tmp": "rw,nosuid,nodev,size=256m"},
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "volumes": {
            str(repo_root): {
                "bind": "/workspace",
                "mode": "ro" if security.workspace_read_only else "rw",
            }
        },
        "environment": {
            "PYTHONPATH": "/workspace/src:/workspace",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "RUFF_CACHE_DIR": "/tmp/.ruff_cache",
            "MYPY_CACHE_DIR": "/tmp/.mypy_cache",
        },
        "labels": {
            "managed-by": "pr-sentinel",
            "component": "docker-sandbox-mcp",
        },
        "detach": True,
        "stdin_open": False,
        "tty": False,
    }


class DockerSDKRunner:
    """Executes commands in ephemeral, hardened Docker containers with strict timeout kill."""

    def __init__(self, max_concurrency: int = 3) -> None:
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrency))

    def run(
        self,
        *,
        repo_root: Path,
        command: list[str],
        security: SandboxSecuritySpec,
    ) -> ContainerExecutionResult:
        start = time.perf_counter()
        with self._semaphore:
            client: docker.DockerClient | None = None
            container: Any = None
            try:
                client = docker.from_env(timeout=max(10, security.timeout_sec + 10))
                client.ping()
            except DockerException as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000
                return ContainerExecutionResult(
                    exit_code=None,
                    output="",
                    timed_out=False,
                    duration_ms=round(elapsed_ms, 2),
                    degraded_reason=f"Docker daemon unreachable: {exc}",
                )

            try:
                client.images.get(security.image)
            except ImageNotFound:
                elapsed_ms = (time.perf_counter() - start) * 1000
                client.close()
                return ContainerExecutionResult(
                    exit_code=None,
                    output="",
                    timed_out=False,
                    duration_ms=round(elapsed_ms, 2),
                    degraded_reason=(
                        f"Sandbox image '{security.image}' is not built locally. "
                        f"Run: docker build -t {security.image} "
                        "-f infra/sandbox/Dockerfile infra/sandbox"
                    ),
                )
            except DockerException as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000
                client.close()
                return ContainerExecutionResult(
                    exit_code=None,
                    output="",
                    timed_out=False,
                    duration_ms=round(elapsed_ms, 2),
                    degraded_reason=f"Docker image lookup failed: {exc}",
                )

            timed_out = False
            exit_code: int | None = None
            raw_logs = ""
            try:
                kwargs = _build_container_kwargs(
                    repo_root=repo_root,
                    command=command,
                    security=security,
                )
                container = client.containers.create(**kwargs)
                container.start()
                try:
                    wait_res = container.wait(timeout=security.timeout_sec)
                    if isinstance(wait_res, dict) and wait_res.get("StatusCode") is not None:
                        exit_code = int(wait_res["StatusCode"])
                except (ReadTimeout, RequestsConnectionError, TimeoutError):
                    timed_out = True
                    with contextlib.suppress(APIError):
                        container.kill()

                try:
                    logs_bytes = container.logs(stdout=True, stderr=True)
                    raw_logs = logs_bytes.decode("utf-8", errors="replace")
                except APIError:
                    raw_logs = ""
            except DockerException as exc:
                elapsed_ms = (time.perf_counter() - start) * 1000
                return ContainerExecutionResult(
                    exit_code=None,
                    output=raw_logs,
                    timed_out=False,
                    duration_ms=round(elapsed_ms, 2),
                    degraded_reason=f"Docker container execution error: {exc}",
                )
            finally:
                if container is not None:
                    with contextlib.suppress(NotFound, APIError):
                        container.remove(force=True)
                if client is not None:
                    client.close()

            elapsed_ms = (time.perf_counter() - start) * 1000
            return ContainerExecutionResult(
                exit_code=exit_code,
                output=raw_logs,
                timed_out=timed_out,
                duration_ms=round(elapsed_ms, 2),
            )


class DockerSandboxService:
    """Runs targeted pytest suites and static analysis inside hardened Docker containers."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        runner: ContainerRunner | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._runner: ContainerRunner = runner or DockerSDKRunner(
            max_concurrency=self._settings.sandbox_max_concurrency
        )

    def _build_security_spec(self, timeout_sec: int) -> SandboxSecuritySpec:
        return SandboxSecuritySpec(
            image=self._settings.sandbox_image,
            network_mode="none",
            read_only_root=True,
            workspace_read_only=True,
            memory_limit=self._settings.sandbox_memory_limit,
            cpu_limit=self._settings.sandbox_cpu_limit,
            pids_limit=self._settings.sandbox_pids_limit,
            timeout_sec=timeout_sec,
        )

    def run_targeted_pytest(
        self,
        repo_path: str | Path,
        test_targets: list[str],
        *,
        commit_sha: str | None = None,
        timeout_sec: int | None = None,
    ) -> PytestRunResult:
        """Execute targeted pytest cases in an offline, resource-capped Docker container."""
        if not test_targets:
            raise DockerSandboxError("test_targets must contain at least one pytest target.")
        if len(test_targets) > MAX_TARGETS_PER_RUN:
            raise DockerSandboxError(
                f"Too many test_targets ({len(test_targets)}); max is {MAX_TARGETS_PER_RUN}."
            )

        effective_timeout = (
            timeout_sec if timeout_sec is not None else self._settings.sandbox_timeout_sec
        )
        if effective_timeout < 1 or effective_timeout > MAX_SANDBOX_TIMEOUT_SEC:
            raise DockerSandboxError(
                f"timeout_sec must be between 1 and {MAX_SANDBOX_TIMEOUT_SEC}, "
                f"got {effective_timeout}."
            )

        repo_root = _validate_repo_dir(repo_path)
        validated_targets = [_validate_pytest_target(t) for t in test_targets]
        security = self._build_security_spec(effective_timeout)

        cmd = [
            "python",
            "-m",
            "pytest",
            "-o",
            "cache_dir=/tmp/.pytest_cache",
            "--tb=short",
            "-rfE",
            "--no-header",
            "--",
            *validated_targets,
        ]
        exec_res = self._runner.run(repo_root=repo_root, command=cmd, security=security)

        if exec_res.degraded_reason is not None:
            return PytestRunResult(
                repo_path=str(repo_root),
                commit_sha=commit_sha,
                test_targets=validated_targets,
                sandbox_status="degraded",
                exit_code=exec_res.exit_code,
                duration_ms=exec_res.duration_ms,
                log_excerpt=exec_res.output[:1000],
                degraded_reason=exec_res.degraded_reason,
                security=security,
            )

        parsed = parse_pytest_output(
            exec_res.output,
            exec_res.exit_code,
            timed_out=exec_res.timed_out,
        )
        degraded_reason: str | None = None
        if parsed.status == "degraded" and parsed.missing_module:
            degraded_reason = (
                f"Missing Python dependency inside offline sandbox: '{parsed.missing_module}'"
            )
        elif parsed.status == "timeout":
            degraded_reason = (
                f"Container exceeded hard wall-clock timeout ({effective_timeout}s) and was killed."
            )

        return PytestRunResult(
            repo_path=str(repo_root),
            commit_sha=commit_sha,
            test_targets=validated_targets,
            sandbox_status=parsed.status,
            exit_code=exec_res.exit_code,
            duration_ms=exec_res.duration_ms,
            passed_count=parsed.passed_count,
            failed_count=parsed.failed_count,
            error_count=parsed.error_count,
            skipped_count=parsed.skipped_count,
            failures=parsed.failures,
            log_excerpt=parsed.log_excerpt,
            degraded_reason=degraded_reason,
            security=security,
        )

    def run_static_analysis(
        self,
        repo_path: str | Path,
        file_paths: list[str],
        *,
        tools: list[StaticToolName] | None = None,
        timeout_sec: int | None = None,
    ) -> StaticAnalysisResult:
        """Run deterministic `ruff` and/or `mypy` checks inside the isolated Docker sandbox."""
        if not file_paths:
            raise DockerSandboxError("file_paths must contain at least one relative file path.")
        if len(file_paths) > MAX_TARGETS_PER_RUN:
            raise DockerSandboxError(
                f"Too many file_paths ({len(file_paths)}); max is {MAX_TARGETS_PER_RUN}."
            )

        effective_timeout = (
            timeout_sec if timeout_sec is not None else self._settings.sandbox_timeout_sec
        )
        if effective_timeout < 1 or effective_timeout > MAX_SANDBOX_TIMEOUT_SEC:
            raise DockerSandboxError(
                f"timeout_sec must be between 1 and {MAX_SANDBOX_TIMEOUT_SEC}, "
                f"got {effective_timeout}."
            )

        selected_tools: list[StaticToolName] = list(dict.fromkeys(tools or ["ruff", "mypy"]))
        if not selected_tools:
            raise DockerSandboxError("tools must specify at least one of 'ruff' or 'mypy'.")

        repo_root = _validate_repo_dir(repo_path)
        validated_files = [_validate_relative_path(path) for path in file_paths]
        security = self._build_security_spec(effective_timeout)

        diagnostics: list[StaticDiagnostic] = []
        total_duration_ms = 0.0

        for tool in selected_tools:
            if tool == "ruff":
                cmd = [
                    "ruff",
                    "check",
                    "--output-format=json",
                    "--cache-dir=/tmp/.ruff_cache",
                    "--",
                    *validated_files,
                ]
            else:
                cmd = [
                    "mypy",
                    "--cache-dir=/tmp/.mypy_cache",
                    "--show-error-codes",
                    "--no-color-output",
                    "--no-error-summary",
                    "--ignore-missing-imports",
                    "--",
                    *validated_files,
                ]

            exec_res = self._runner.run(repo_root=repo_root, command=cmd, security=security)
            total_duration_ms += exec_res.duration_ms

            if exec_res.degraded_reason is not None:
                return StaticAnalysisResult(
                    repo_path=str(repo_root),
                    file_paths=validated_files,
                    tools_run=selected_tools,
                    sandbox_status="degraded",
                    duration_ms=round(total_duration_ms, 2),
                    diagnostics=diagnostics,
                    total_issues=len(diagnostics),
                    degraded_reason=exec_res.degraded_reason,
                    security=security,
                )

            if exec_res.timed_out:
                return StaticAnalysisResult(
                    repo_path=str(repo_root),
                    file_paths=validated_files,
                    tools_run=selected_tools,
                    sandbox_status="timeout",
                    duration_ms=round(total_duration_ms, 2),
                    diagnostics=diagnostics,
                    total_issues=len(diagnostics),
                    degraded_reason=(
                        f"Static analysis tool '{tool}' exceeded timeout ({effective_timeout}s) "
                        "and was killed."
                    ),
                    security=security,
                )

            if tool == "ruff":
                diagnostics.extend(parse_ruff_json(exec_res.output))
            else:
                diagnostics.extend(parse_mypy_output(exec_res.output))

        status: SandboxExecutionStatus = "failed" if diagnostics else "passed"
        return StaticAnalysisResult(
            repo_path=str(repo_root),
            file_paths=validated_files,
            tools_run=selected_tools,
            sandbox_status=status,
            duration_ms=round(total_duration_ms, 2),
            diagnostics=diagnostics,
            total_issues=len(diagnostics),
            security=security,
        )
