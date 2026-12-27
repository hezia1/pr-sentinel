"""Tool Output Offloading: spill oversized tool outputs and page back via `read_artifact`."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_SAFE_ARTIFACT_ID_RE = re.compile(r"^art_[a-f0-9]{12}$")
_HIGH_SIGNAL_LINE_RE = re.compile(
    r"(?:^FAILED\b|^ERROR\b|AssertionError|TypeError|ValueError|RuntimeError|"
    r"ModuleNotFoundError|Traceback\b|^\s*E\s+|error:|CRITICAL|HIGH)",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively without external tokenizer binaries.

    ASCII characters average ~4 chars/token; non-ASCII (e.g. CJK) averages ~1.5 chars/token.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    est = (ascii_chars / 4.0) + (non_ascii_chars / 1.5)
    return max(1, round(est))


class OffloadedArtifactRef(BaseModel):
    """Metadata pointer returned to the Agent when a large tool output is offloaded."""

    artifact_id: str
    tool_name: str
    file_path: str
    total_lines: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    estimated_tokens: int = Field(ge=0)
    summary_excerpt: str


class ArtifactReadResult(BaseModel):
    """Line-numbered slice returned by the local `read_artifact` tool."""

    artifact_id: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    total_lines: int = Field(ge=0)
    has_more: bool = False
    content: str = ""


class ArtifactError(ValueError):
    """Raised when `read_artifact` receives an invalid ID or line range."""


def _build_smart_summary(raw_text: str, *, max_summary_chars: int = 1_200) -> str:
    """Build an error-prioritized summary combining head, high-signal lines, and tail."""
    lines = raw_text.splitlines()
    if not lines:
        return ""

    head = lines[:8]
    tail = lines[-10:] if len(lines) > 18 else []

    signal_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if _HIGH_SIGNAL_LINE_RE.search(line):
            signal_lines.append(f"L{idx}: {line.strip()[:160]}")
        if len(signal_lines) >= 12:
            break

    sections: list[str] = ["[HEAD]\n" + "\n".join(head)]
    if signal_lines:
        sections.append("[KEY SIGNALS / ERRORS]\n" + "\n".join(signal_lines))
    if tail:
        sections.append("[TAIL]\n" + "\n".join(tail))

    combined = "\n---\n".join(sections)
    if len(combined) > max_summary_chars:
        return f"{combined[: max_summary_chars - 24]}\n...[summary truncated]"
    return combined


class ArtifactOffloader:
    """Offloads tool outputs exceeding `token_threshold` to disk and serves line-ranged reads."""

    def __init__(
        self,
        *,
        storage_dir: Path | None = None,
        token_threshold: int = 1_500,
        max_read_lines: int = 120,
    ) -> None:
        base_dir = storage_dir or (
            Path(".pr_sentinel_data/artifacts") / f"session_{uuid.uuid4().hex[:8]}"
        )
        self._storage_dir = base_dir.expanduser().resolve()
        self.token_threshold = max(100, token_threshold)
        self.max_read_lines = max(10, max_read_lines)
        self._registry: dict[str, OffloadedArtifactRef] = {}

    @property
    def storage_dir(self) -> Path:
        return self._storage_dir

    @property
    def artifacts(self) -> dict[str, OffloadedArtifactRef]:
        return dict(self._registry)

    def maybe_offload(
        self,
        tool_name: str,
        raw_output: str,
    ) -> tuple[str, OffloadedArtifactRef | None]:
        """Return `(context_payload, artifact_ref)` — offloading if output exceeds threshold."""
        tokens = estimate_tokens(raw_output)
        if tokens <= self.token_threshold:
            return raw_output, None

        self._storage_dir.mkdir(parents=True, exist_ok=True)
        artifact_id = f"art_{uuid.uuid4().hex[:12]}"
        file_path = self._storage_dir / f"{artifact_id}.log"
        file_path.write_text(raw_output, encoding="utf-8")

        lines = raw_output.splitlines()
        summary = _build_smart_summary(raw_output)
        ref = OffloadedArtifactRef(
            artifact_id=artifact_id,
            tool_name=tool_name,
            file_path=str(file_path),
            total_lines=len(lines),
            total_chars=len(raw_output),
            estimated_tokens=tokens,
            summary_excerpt=summary,
        )
        self._registry[artifact_id] = ref

        pointer_payload = json.dumps(
            {
                "status": "offloaded",
                "artifact_id": artifact_id,
                "tool_name": tool_name,
                "total_lines": len(lines),
                "estimated_tokens": tokens,
                "summary": summary,
                "instruction": (
                    f"Output exceeded {self.token_threshold} tokens and was offloaded to disk. "
                    f"Call local tool `read_artifact(artifact_id='{artifact_id}', "
                    "start_line=<int>, end_line=<int>)` to inspect specific lines."
                ),
            },
            ensure_ascii=False,
        )
        return pointer_payload, ref

    def read_artifact(
        self,
        artifact_id: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> ArtifactReadResult:
        """Read a bounded 1-based inclusive line window from an offloaded artifact."""
        cleaned_id = artifact_id.strip()
        if not _SAFE_ARTIFACT_ID_RE.match(cleaned_id):
            raise ArtifactError(f"Invalid artifact_id format: '{artifact_id}'.")

        ref = self._registry.get(cleaned_id)
        if ref is None:
            raise ArtifactError(f"Unknown artifact_id: '{cleaned_id}'.")

        if start_line < 1:
            raise ArtifactError(f"start_line must be >= 1, got {start_line}.")

        target_end = end_line if end_line is not None else (start_line + self.max_read_lines - 1)
        if target_end < start_line:
            raise ArtifactError(
                f"end_line ({target_end}) must be >= start_line ({start_line})."
            )

        if (target_end - start_line + 1) > self.max_read_lines:
            target_end = start_line + self.max_read_lines - 1

        artifact_path = Path(ref.file_path)
        if not artifact_path.is_file():
            raise ArtifactError(f"Artifact backing file is missing for '{cleaned_id}'.")

        lines = artifact_path.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        if total_lines == 0 or start_line > total_lines:
            raise ArtifactError(
                f"start_line ({start_line}) exceeds artifact line count ({total_lines})."
            )

        clamped_end = min(target_end, total_lines)
        width = max(4, len(str(total_lines)))
        numbered = [
            f"L{idx:0{width}d}: {lines[idx - 1]}" for idx in range(start_line, clamped_end + 1)
        ]

        return ArtifactReadResult(
            artifact_id=cleaned_id,
            start_line=start_line,
            end_line=clamped_end,
            total_lines=total_lines,
            has_more=clamped_end < total_lines,
            content="\n".join(numbered),
        )

    @staticmethod
    def get_read_artifact_openai_schema() -> dict[str, Any]:
        """Return OpenAI Function Calling tool schema for the local `read_artifact` tool."""
        return {
            "type": "function",
            "function": {
                "name": "read_artifact",
                "description": (
                    "Read a specific 1-based line range from an offloaded large tool output "
                    "artifact using its `artifact_id`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "artifact_id": {
                            "type": "string",
                            "description": "The artifact_id returned in the offloaded summary.",
                        },
                        "start_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based inclusive start line number.",
                        },
                        "end_line": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "1-based inclusive end line number (capped per call).",
                        },
                    },
                    "required": ["artifact_id", "start_line", "end_line"],
                },
            },
        }
