"""LLM client abstractions and strong/light model tier routing (M7, M11)."""

from pr_sentinel.llm.client import (
    LLMClient,
    LLMClientError,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
    OpenAICompatibleLLMClient,
)
from pr_sentinel.llm.model_router import (
    DEFAULT_TASK_TIER_MAP,
    ModelRouter,
    ModelTier,
    RoutingLogEntry,
    RoutingSummary,
    TaskScopedLLMClient,
    TaskType,
)

__all__ = [
    "DEFAULT_TASK_TIER_MAP",
    "LLMClient",
    "LLMClientError",
    "LLMResponse",
    "LLMToolCall",
    "LLMUsage",
    "ModelRouter",
    "ModelTier",
    "OpenAICompatibleLLMClient",
    "RoutingLogEntry",
    "RoutingSummary",
    "TaskScopedLLMClient",
    "TaskType",
]
