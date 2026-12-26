"""Output parsers and log compactors for pytest, ruff, and mypy inside the sandbox."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pr_sentinel.mcp_servers.docker_sandbox.models import (
    PytestFailureDetail,
    SandboxExecutionStatus,
    StaticDiagnostic,
    StaticDiagnosticSeverity,
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SUMMARY_COUNT_RE = re.compile(r"\b(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)\b")
_SHORT_SUMMARY_LINE_RE = re.compile(r"^(FAILED|ERROR)\s+(\S+)(?:\s+-\s+(.*))?$")
_FAILURE_SECTION_HEADER_RE = re.compile(r"^_{3,}\s+(.+?)\s+_{3,}$")
_MISSING_MODULE_RE = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([^'\"]+)['\"]")
_MYPY_LINE_RE = re.compile(
    r"^(?P<path>[^:]+):(?P<line>\d+)(?::(?P<col>\d+))?:\s+"
    r"(?P<severity>error|warning|note):\s+(?P<message>.+?)(?:\s+\[(?P<code>[^\]]+)\])?$"
)

MAX_LOG_EXCERPT_CHARS = 3_500
MAX_TRACEBACK_EXCERPT_CHARS = 1_200


@dataclass(slots=True)
class ParsedPytestOutput:
    """Intermediate parsed representation of raw pytest console output."""

    status: SandboxExecutionStatus
    passed_count: int = 0
    failed_count: int = 0
    error_count: int = 0
    skipped_count: int = 0
    failures: list[PytestFailureDetail] = field(default_factory=list)
    log_excerpt: str = ""
    missing_module: str | None = None


def strip_ansi(text: str) -> str:
    """Remove terminal ANSI escape sequences."""
    return _ANSI_ESCAPE_RE.sub("", text)


def compact_log_excerpt(raw_text: str, max_chars: int = MAX_LOG_EXCERPT_CHARS) -> str:
    """Keep both beginning and end of verbose logs within a hard character budget."""
    cleaned = strip_ansi(raw_text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = max_chars // 3
    tail_len = max_chars - head_len - 48
    omitted = len(cleaned) - head_len - tail_len
    return (
        f"{cleaned[:head_len]}\n"
        f"... [{omitted} chars omitted by sandbox log compactor] ...\n"
        f"{cleaned[-tail_len:]}"
    )


def _extract_failure_blocks(cleaned_text: str) -> dict[str, str]:
    """Extract per-test condensed traceback blocks from pytest's FAILURES / ERRORS sections."""
    blocks: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in cleaned_text.splitlines():
        if line.startswith("===") and ("short test summary" in line or " in " in line):
            if current_name is not None:
                blocks[current_name] = "\n".join(buffer).strip()
                current_name = None
                buffer = []
            continue

        header_match = _FAILURE_SECTION_HEADER_RE.match(line.strip())
        if header_match:
            if current_name is not None:
                blocks[current_name] = "\n".join(buffer).strip()
            current_name = header_match.group(1).strip()
            buffer = []
            continue

        if current_name is not None:
            buffer.append(line)

    if current_name is not None:
        blocks[current_name] = "\n".join(buffer).strip()
    return blocks


def _match_traceback_block(node_id: str, blocks: dict[str, str]) -> str:
    """Find the best matching traceback block for a pytest node ID."""
    test_part = node_id.split("::", 1)[-1].replace("::", ".")
    candidates = [node_id, test_part, test_part.split(".")[-1]]
    for candidate in candidates:
        if candidate in blocks:
            return compact_log_excerpt(blocks[candidate], max_chars=MAX_TRACEBACK_EXCERPT_CHARS)
    for key, body in blocks.items():
        if test_part and (test_part in key or key in test_part):
            return compact_log_excerpt(body, max_chars=MAX_TRACEBACK_EXCERPT_CHARS)
    return ""


def parse_pytest_output(
    raw_output: str,
    exit_code: int | None,
    *,
    timed_out: bool = False,
) -> ParsedPytestOutput:
    """Parse raw pytest output into counts, condensed failures, and execution status."""
    cleaned = strip_ansi(raw_output)
    excerpt = compact_log_excerpt(cleaned)

    if timed_out:
        return ParsedPytestOutput(
            status="timeout",
            log_excerpt=excerpt,
        )

    passed = failed = errors = skipped = 0
    # Scan bottom-up for pytest's final `=== ... in 0.12s ===` summary line
    summary_line = ""
    for line in reversed(cleaned.splitlines()):
        stripped = line.strip()
        if stripped.startswith("===") and stripped.endswith("===") and " in " in stripped:
            summary_line = stripped
            break

    for count_str, label in _SUMMARY_COUNT_RE.findall(summary_line):
        count = int(count_str)
        if label == "passed":
            passed = count
        elif label == "failed":
            failed = count
        elif label.startswith("error"):
            errors = count
        elif label == "skipped":
            skipped = count

    traceback_blocks = _extract_failure_blocks(cleaned)
    failures: list[PytestFailureDetail] = []
    seen_nodes: set[str] = set()
    for line in cleaned.splitlines():
        match = _SHORT_SUMMARY_LINE_RE.match(line.strip())
        if not match:
            continue
        kind, node_id, summary_text = match.group(1), match.group(2), (match.group(3) or "").strip()
        if node_id in seen_nodes:
            continue
        seen_nodes.add(node_id)
        failures.append(
            PytestFailureDetail(
                node_id=node_id,
                summary=summary_text or f"Test {kind.lower()}",
                traceback_excerpt=_match_traceback_block(node_id, traceback_blocks),
            )
        )

    missing_mod_match = _MISSING_MODULE_RE.search(cleaned)
    missing_module = missing_mod_match.group(1) if missing_mod_match else None

    status: SandboxExecutionStatus
    if exit_code == 0:
        status = "passed"
    elif exit_code == 1:
        status = "failed"
    elif exit_code in {2, 3, 4} and missing_module is not None:
        status = "degraded"
    else:
        status = "error" if (failed == 0 and exit_code != 1) else "failed"

    return ParsedPytestOutput(
        status=status,
        passed_count=passed,
        failed_count=failed or (len(failures) if status == "failed" else 0),
        error_count=errors,
        skipped_count=skipped,
        failures=failures,
        log_excerpt=excerpt,
        missing_module=missing_module,
    )


def _normalize_container_path(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned.startswith("/workspace/"):
        return cleaned[len("/workspace/") :]
    if cleaned.startswith("./"):
        return cleaned[2:]
    return cleaned


def parse_ruff_json(raw_stdout: str) -> list[StaticDiagnostic]:
    """Parse `ruff check --output-format=json` stdout into `StaticDiagnostic` entries."""
    cleaned = strip_ansi(raw_stdout).strip()
    if not cleaned:
        return []

    # Locate JSON array in case any non-JSON warning preceded stdout
    start_idx = cleaned.find("[")
    end_idx = cleaned.rfind("]")
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return []

    try:
        payload = json.loads(cleaned[start_idx : end_idx + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []

    diagnostics: list[StaticDiagnostic] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        loc = item.get("location") or {}
        line = int(loc["row"]) if isinstance(loc, dict) and loc.get("row") is not None else None
        col = (
            int(loc["column"])
            if isinstance(loc, dict) and loc.get("column") is not None
            else None
        )
        diagnostics.append(
            StaticDiagnostic(
                tool="ruff",
                file_path=_normalize_container_path(str(item.get("filename", ""))),
                line=line,
                column=col,
                code=str(item.get("code") or ""),
                severity="error",
                message=str(item.get("message") or "").strip(),
            )
        )
    return diagnostics


def parse_mypy_output(raw_stdout: str) -> list[StaticDiagnostic]:
    """Parse `mypy --show-error-codes --no-color-output` stdout into `StaticDiagnostic` entries."""
    diagnostics: list[StaticDiagnostic] = []
    for line in strip_ansi(raw_stdout).splitlines():
        match = _MYPY_LINE_RE.match(line.strip())
        if not match:
            continue
        severity_raw = match.group("severity")
        severity: StaticDiagnosticSeverity = (
            "warning"
            if severity_raw == "warning"
            else "note"
            if severity_raw == "note"
            else "error"
        )
        col_raw = match.group("col")
        diagnostics.append(
            StaticDiagnostic(
                tool="mypy",
                file_path=_normalize_container_path(match.group("path")),
                line=int(match.group("line")),
                column=int(col_raw) if col_raw is not None else None,
                code=(match.group("code") or "").strip(),
                severity=severity,
                message=match.group("message").strip(),
            )
        )
    return diagnostics
