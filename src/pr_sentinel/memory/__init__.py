"""Long-term repository memory backed by PostgreSQL + pgvector (M11)."""

from pr_sentinel.memory.repo_memory import (
    DEFAULT_EMBEDDING_DIM,
    DeterministicHashEmbedder,
    EmbeddingProvider,
    InMemoryRepoMemoryStore,
    MemoryEntry,
    MemoryKind,
    MemoryRecallHit,
    OpenAICompatibleEmbedder,
    PostgresRepoMemoryStore,
    RepoMemoryStore,
    cosine_similarity,
)

__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DeterministicHashEmbedder",
    "EmbeddingProvider",
    "InMemoryRepoMemoryStore",
    "MemoryEntry",
    "MemoryKind",
    "MemoryRecallHit",
    "OpenAICompatibleEmbedder",
    "PostgresRepoMemoryStore",
    "RepoMemoryStore",
    "cosine_similarity",
]
