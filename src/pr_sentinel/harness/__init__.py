"""Agent Harness runtime guardrails, artifact offloader, and context compression (M8, M10)."""

from pr_sentinel.harness.artifact_offloader import (
    ArtifactError,
    ArtifactOffloader,
    ArtifactReadResult,
    OffloadedArtifactRef,
    estimate_tokens,
)
from pr_sentinel.harness.context_compressor import (
    CompressionResult,
    ContextWindowCompressor,
    InjectionScanResult,
    detect_prompt_injection_patterns,
    estimate_messages_tokens,
    sanitize_untrusted_text,
    wrap_untrusted_code,
)
from pr_sentinel.harness.guardrails import (
    AgentHarness,
    BudgetConfig,
    BudgetStatus,
    DoomLoopDetector,
    DoomLoopSignal,
    HardBudgetGuardrail,
    compute_tool_fingerprint,
)

__all__ = [
    "AgentHarness",
    "ArtifactError",
    "ArtifactOffloader",
    "ArtifactReadResult",
    "BudgetConfig",
    "BudgetStatus",
    "CompressionResult",
    "ContextWindowCompressor",
    "DoomLoopDetector",
    "DoomLoopSignal",
    "HardBudgetGuardrail",
    "InjectionScanResult",
    "OffloadedArtifactRef",
    "compute_tool_fingerprint",
    "detect_prompt_injection_patterns",
    "estimate_messages_tokens",
    "estimate_tokens",
    "sanitize_untrusted_text",
    "wrap_untrusted_code",
]
