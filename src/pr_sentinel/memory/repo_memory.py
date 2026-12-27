"""Long-term repository memory backed by PostgreSQL + pgvector (M11)."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal, Protocol

import httpx
import psycopg
from pydantic import BaseModel, Field

from pr_sentinel.config import Settings, get_settings

MemoryKind = Literal["false_positive", "coding_standard", "past_risk_lesson"]

DEFAULT_EMBEDDING_DIM = 256
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


class MemoryEntry(BaseModel):
    """Single long-term repository memory record stored in PostgreSQL + pgvector."""

    id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    repo_full_name: str
    memory_kind: MemoryKind
    file_pattern: str = ""
    symbol_name: str = ""
    category: str = ""
    content: str
    source_reviewer: str = "engineer"
    created_at: str = Field(default_factory=lambda: datetime.now(tz=UTC).isoformat())

    def to_embedding_text(self) -> str:
        """Build normalized text representation for semantic embedding."""
        parts = [
            f"kind:{self.memory_kind}",
            f"file:{self.file_pattern}" if self.file_pattern else "",
            f"symbol:{self.symbol_name}" if self.symbol_name else "",
            f"category:{self.category}" if self.category else "",
            self.content,
        ]
        return " | ".join(p for p in parts if p)


class MemoryRecallHit(BaseModel):
    """Recalled memory entry paired with its cosine similarity score (0..1)."""

    entry: MemoryEntry
    similarity: float = Field(ge=-1.0, le=1.0)


class EmbeddingProvider(Protocol):
    """Protocol for converting text into fixed-dimension L2-normalized vectors."""

    @property
    def dimension(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...


def _extract_feature_tokens(text: str) -> list[str]:
    """Extract normalized unigrams and bigrams (splitting snake_case & camelCase)."""
    raw_words = _TOKEN_SPLIT_RE.findall(text)
    tokens: list[str] = []
    for word in raw_words:
        # Split camelCase then snake_case into semantic sub-tokens
        expanded = _CAMEL_SPLIT_RE.sub("_", word)
        for part in expanded.split("_"):
            cleaned = part.lower().strip()
            if len(cleaned) >= 2:
                tokens.append(cleaned)
    bigrams = [f"{tokens[i]}::{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return [*tokens, *bigrams]


class DeterministicHashEmbedder:
    """Zero-dependency signed feature-hashing embedder for offline & deterministic recall."""

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIM) -> None:
        self._dim = max(32, dimension)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _extract_feature_tokens(text)
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class OpenAICompatibleEmbedder:
    """Embedding provider calling an OpenAI-compatible `/embeddings` endpoint with safe fallback."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        dimension: int = DEFAULT_EMBEDDING_DIM,
        timeout_sec: float = 15.0,
    ) -> None:
        active = settings or get_settings()
        self._api_key = active.llm_api_key.get_secret_value().strip()
        self._base_url = active.llm_base_url.rstrip("/")
        self._model = active.llm_embedding_model
        self._dim = max(32, dimension)
        self._timeout_sec = timeout_sec
        self._fallback = DeterministicHashEmbedder(dimension=self._dim)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        if not self._api_key:
            return self._fallback.embed(text)
        try:
            response = httpx.post(
                f"{self._base_url}/embeddings",
                json={
                    "model": self._model,
                    "input": text[:6000],
                    "dimensions": self._dim,
                },
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._timeout_sec,
            )
            response.raise_for_status()
            data = response.json().get("data") or []
            if data and isinstance(data[0].get("embedding"), list):
                raw_vec = [float(x) for x in data[0]["embedding"]]
                if len(raw_vec) == self._dim:
                    return raw_vec
        except Exception:
            pass
        return self._fallback.embed(text)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _format_pgvector_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class RepoMemoryStore(Protocol):
    """Protocol implemented by both `PostgresRepoMemoryStore` and `InMemoryRepoMemoryStore`."""

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry: ...

    def record_false_positive_feedback(
        self,
        *,
        repo_full_name: str,
        file_pattern: str,
        category: str,
        rationale: str,
        symbol_name: str = "",
        reviewer: str = "engineer",
    ) -> MemoryEntry: ...

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
    ) -> list[MemoryRecallHit]: ...


class InMemoryRepoMemoryStore:
    """Pure-Python vector memory store mirroring pgvector cosine search for fast unit tests."""

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self._embedder: EmbeddingProvider = embedder or DeterministicHashEmbedder()
        self._records: list[tuple[MemoryEntry, list[float]]] = []

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry:
        vec = self._embedder.embed(entry.to_embedding_text())
        self._records.append((entry, vec))
        return entry

    def record_false_positive_feedback(
        self,
        *,
        repo_full_name: str,
        file_pattern: str,
        category: str,
        rationale: str,
        symbol_name: str = "",
        reviewer: str = "engineer",
    ) -> MemoryEntry:
        entry = MemoryEntry(
            repo_full_name=repo_full_name,
            memory_kind="false_positive",
            file_pattern=file_pattern,
            symbol_name=symbol_name,
            category=category,
            content=rationale,
            source_reviewer=reviewer,
        )
        return self.add_memory(entry)

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
    ) -> list[MemoryRecallHit]:
        query_vec = self._embedder.embed(query_text)
        allowed_kinds = set(memory_kinds) if memory_kinds is not None else None
        hits: list[MemoryRecallHit] = []

        for entry, vec in self._records:
            if entry.repo_full_name != repo_full_name:
                continue
            if allowed_kinds is not None and entry.memory_kind not in allowed_kinds:
                continue
            sim = round(cosine_similarity(query_vec, vec), 4)
            if sim >= min_similarity:
                hits.append(MemoryRecallHit(entry=entry, similarity=sim))

        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits[: max(1, top_k)]


class PostgresRepoMemoryStore:
    """PostgreSQL + pgvector store for repository coding standards and false-positive feedback."""

    def __init__(
        self,
        *,
        postgres_dsn: str | None = None,
        settings: Settings | None = None,
        embedder: EmbeddingProvider | None = None,
        table_name: str = "repo_memories",
    ) -> None:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_name):
            raise ValueError(f"Invalid SQL table name: '{table_name}'.")
        self._dsn = postgres_dsn or (settings or get_settings()).postgres_dsn
        self._embedder: EmbeddingProvider = embedder or DeterministicHashEmbedder()
        self._table = table_name

    def ensure_schema(self) -> None:
        """Create the `vector` extension, `repo_memories` table, and repo index idempotently."""
        dim = self._embedder.dimension
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    id TEXT PRIMARY KEY,
                    repo_full_name TEXT NOT NULL,
                    memory_kind TEXT NOT NULL,
                    file_pattern TEXT NOT NULL DEFAULT '',
                    symbol_name TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    source_reviewer TEXT NOT NULL DEFAULT 'engineer',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    embedding vector({dim}) NOT NULL
                );
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_repo_kind
                ON {self._table} (repo_full_name, memory_kind);
                """
            )

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry:
        """Embed and persist a `MemoryEntry` into PostgreSQL + pgvector."""
        vec_literal = _format_pgvector_literal(self._embedder.embed(entry.to_embedding_text()))
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self._table} (
                    id, repo_full_name, memory_kind, file_pattern, symbol_name,
                    category, content, source_reviewer, created_at, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (id) DO UPDATE SET
                    file_pattern = EXCLUDED.file_pattern,
                    symbol_name = EXCLUDED.symbol_name,
                    category = EXCLUDED.category,
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding
                """,
                (
                    entry.id,
                    entry.repo_full_name,
                    entry.memory_kind,
                    entry.file_pattern,
                    entry.symbol_name,
                    entry.category,
                    entry.content,
                    entry.source_reviewer,
                    entry.created_at,
                    vec_literal,
                ),
            )
        return entry

    def record_false_positive_feedback(
        self,
        *,
        repo_full_name: str,
        file_pattern: str,
        category: str,
        rationale: str,
        symbol_name: str = "",
        reviewer: str = "engineer",
    ) -> MemoryEntry:
        """Persist a human-dismissed false positive so future reviews recall and suppress it."""
        entry = MemoryEntry(
            repo_full_name=repo_full_name,
            memory_kind="false_positive",
            file_pattern=file_pattern,
            symbol_name=symbol_name,
            category=category,
            content=rationale,
            source_reviewer=reviewer,
        )
        return self.add_memory(entry)

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
    ) -> list[MemoryRecallHit]:
        """Retrieve Top-K semantically similar memories via pgvector cosine distance (`<=>`)."""
        vec_literal = _format_pgvector_literal(self._embedder.embed(query_text))
        kind_clause = ""
        params: list[object] = [vec_literal, repo_full_name]
        if memory_kinds:
            kind_clause = "AND memory_kind = ANY(%s)"
            params.append(list(memory_kinds))
        params.extend([vec_literal, max(1, top_k)])

        query_sql = f"""
            SELECT
                id, repo_full_name, memory_kind, file_pattern, symbol_name,
                category, content, source_reviewer, created_at,
                1.0 - (embedding <=> %s::vector) AS similarity
            FROM {self._table}
            WHERE repo_full_name = %s
              {kind_clause}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """

        hits: list[MemoryRecallHit] = []
        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(query_sql, tuple(params))
            for row in cur.fetchall():
                sim = round(float(row[9]), 4)
                if sim < min_similarity:
                    continue
                created_val = row[8]
                created_iso = (
                    created_val.isoformat()
                    if hasattr(created_val, "isoformat")
                    else str(created_val)
                )
                entry = MemoryEntry(
                    id=str(row[0]),
                    repo_full_name=str(row[1]),
                    memory_kind=row[2],
                    file_pattern=str(row[3]),
                    symbol_name=str(row[4]),
                    category=str(row[5]),
                    content=str(row[6]),
                    source_reviewer=str(row[7]),
                    created_at=created_iso,
                )
                hits.append(MemoryRecallHit(entry=entry, similarity=sim))
        return hits

    def delete_repo_memories(self, repo_full_name: str) -> int:
        """Delete all memories for a specific repository (useful for test cleanup)."""
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self._table} WHERE repo_full_name = %s",
                (repo_full_name,),
            )
            return int(cur.rowcount or 0)
