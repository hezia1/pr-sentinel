"""Long-term repository memory backed by PostgreSQL + pgvector (M11)."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

import httpx
import psycopg
from pydantic import BaseModel, Field

from pr_sentinel.config import Settings, get_settings

logger = logging.getLogger(__name__)

MemoryKind = Literal["false_positive", "coding_standard", "past_risk_lesson"]
RecallMode = Literal["vector", "structured_fallback"]

DEFAULT_EMBEDDING_DIM = 256
DEFAULT_HALF_LIFE_DAYS = 90.0
DEFAULT_FP_TTL_DAYS = 180

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


class EmbeddingUnavailableError(RuntimeError):
    """Raised when a remote embedding provider is unconfigured, unreachable, or mismatched."""


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso_datetime(value: str | datetime | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def compute_memory_fingerprint(
    *,
    repo_full_name: str,
    memory_kind: MemoryKind,
    file_pattern: str = "",
    symbol_name: str = "",
    category: str = "",
    content: str = "",
) -> str:
    """Compute a deterministic deduplication key for a repository memory entry."""
    norm_repo = repo_full_name.strip().lower()
    norm_file = file_pattern.strip().lower()
    norm_sym = symbol_name.strip().lower()
    norm_cat = category.strip().lower()
    parts = [norm_repo, memory_kind, norm_file, norm_sym, norm_cat]
    # If no structural anchor exists, include normalized content so distinct general rules survive
    if not (norm_file or norm_sym or norm_cat):
        parts.append(" ".join(content.strip().lower().split()))
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def compute_effective_score(
    base_similarity: float,
    *,
    updated_at: str | datetime | None,
    confirm_count: int = 1,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    now: datetime | None = None,
) -> float:
    """Combine base similarity with exponential half-life decay and confirmation reinforcement."""
    clamped_sim = max(0.0, float(base_similarity))
    if clamped_sim == 0.0:
        return 0.0

    ref_now = now or _utc_now()
    updated_dt = _parse_iso_datetime(updated_at)
    if updated_dt is not None and half_life_days > 0:
        age_days = max(0.0, (ref_now - updated_dt).total_seconds() / 86400.0)
        decay = math.pow(0.5, age_days / half_life_days)
    else:
        decay = 1.0

    boost = 1.0 + 0.1 * math.log(max(1, confirm_count))
    return round(clamped_sim * decay * boost, 4)


def _is_expired(expires_at: str | datetime | None, now: datetime | None = None) -> bool:
    exp_dt = _parse_iso_datetime(expires_at)
    if exp_dt is None:
        return False
    return exp_dt <= (now or _utc_now())


class MemoryEntry(BaseModel):
    """Single long-term repository memory record stored in PostgreSQL + pgvector."""

    id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    fingerprint: str = ""
    repo_full_name: str
    memory_kind: MemoryKind
    file_pattern: str = ""
    symbol_name: str = ""
    category: str = ""
    content: str
    source_reviewer: str = "engineer"
    embedding_model: str = ""
    confirm_count: int = Field(default=1, ge=1)
    is_active: bool = True
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    expires_at: str | None = None

    def ensure_fingerprint(self) -> str:
        """Return existing fingerprint or compute canonical deduplication fingerprint."""
        if self.fingerprint.strip():
            return self.fingerprint.strip()
        return compute_memory_fingerprint(
            repo_full_name=self.repo_full_name,
            memory_kind=self.memory_kind,
            file_pattern=self.file_pattern,
            symbol_name=self.symbol_name,
            category=self.category,
            content=self.content,
        )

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
    """Recalled memory entry paired with raw similarity and time-decayed effective score."""

    entry: MemoryEntry
    similarity: float = Field(ge=-1.0, le=1.0)
    effective_score: float = Field(default=0.0, ge=0.0)
    recall_mode: RecallMode = "vector"


class EmbeddingProvider(Protocol):
    """Protocol for converting text into fixed-dimension L2-normalized vectors."""

    @property
    def dimension(self) -> int: ...

    @property
    def model_id(self) -> str: ...

    def embed(self, text: str) -> list[float]: ...


def _extract_feature_tokens(text: str) -> list[str]:
    """Extract normalized unigrams and bigrams (splitting snake_case & camelCase)."""
    raw_words = _TOKEN_SPLIT_RE.findall(text)
    tokens: list[str] = []
    for word in raw_words:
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

    @property
    def model_id(self) -> str:
        return f"hash-v1-{self._dim}"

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
    """Embedding provider calling an OpenAI-compatible `/embeddings` endpoint.

    Raises `EmbeddingUnavailableError` on network/config/dimension errors instead of silently
    returning a hash vector from an incompatible vector space.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        dimension: int | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        active = settings or get_settings()
        emb_key = active.llm_embedding_api_key.get_secret_value().strip()
        fallback_key = active.llm_api_key.get_secret_value().strip()
        self._api_key = emb_key or fallback_key
        self._base_url = (active.llm_embedding_base_url.strip() or active.llm_base_url).rstrip("/")
        self._model = active.llm_embedding_model.strip() or "text-embedding-3-small"
        self._dim = max(32, dimension if dimension is not None else active.llm_embedding_dim)
        self._timeout_sec = timeout_sec

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return f"openai:{self._model}:{self._dim}"

    def embed(self, text: str) -> list[float]:
        if not self._api_key:
            raise EmbeddingUnavailableError(
                "No LLM_EMBEDDING_API_KEY or LLM_API_KEY configured for OpenAICompatibleEmbedder."
            )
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
            payload = response.json()
        except Exception as exc:
            raise EmbeddingUnavailableError(
                f"Remote embedding request to '{self._base_url}/embeddings' failed: {exc}"
            ) from exc

        data = payload.get("data") or []
        if not data or not isinstance(data[0].get("embedding"), list):
            raise EmbeddingUnavailableError(
                "Remote embedding response missing 'data[0].embedding'."
            )
        raw_vec = [float(x) for x in data[0]["embedding"]]
        if len(raw_vec) != self._dim:
            raise EmbeddingUnavailableError(
                f"Embedding dimension mismatch: expected {self._dim}, got {len(raw_vec)}."
            )
        return raw_vec


def build_embedder(
    settings: Settings | None = None,
    *,
    prefer_remote: bool = False,
) -> EmbeddingProvider:
    """Create the appropriate `EmbeddingProvider` from `Settings`.

    Uses `OpenAICompatibleEmbedder` when dedicated `LLM_EMBEDDING_API_KEY` or
    `LLM_EMBEDDING_BASE_URL` is configured (or when `prefer_remote=True` with `LLM_API_KEY`);
    otherwise uses offline `DeterministicHashEmbedder`.
    """
    active = settings or get_settings()
    has_dedicated = bool(
        active.llm_embedding_api_key.get_secret_value().strip()
        or active.llm_embedding_base_url.strip()
    )
    has_shared_key = bool(active.llm_api_key.get_secret_value().strip())
    if has_dedicated or (prefer_remote and has_shared_key):
        return OpenAICompatibleEmbedder(settings=active)
    return DeterministicHashEmbedder(dimension=active.llm_embedding_dim)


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


def _structured_match_score(entry: MemoryEntry, query_text: str) -> float:
    """Fallback lexical & structural anchor score used when remote embeddings are unavailable."""
    query_lower = query_text.lower()
    score = 0.0
    if entry.file_pattern and entry.file_pattern.lower() in query_lower:
        score += 0.45
    if entry.symbol_name and entry.symbol_name.lower() in query_lower:
        score += 0.30
    if entry.category and entry.category.lower() in query_lower:
        score += 0.20

    q_tokens = set(_extract_feature_tokens(query_text))
    e_tokens = set(_extract_feature_tokens(entry.to_embedding_text()))
    if q_tokens and e_tokens:
        overlap = len(q_tokens & e_tokens) / max(1, min(len(q_tokens), len(e_tokens)))
        score += 0.35 * overlap
    return round(min(1.0, score), 4)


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
        ttl_days: int | None = DEFAULT_FP_TTL_DAYS,
    ) -> MemoryEntry: ...

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
        half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    ) -> list[MemoryRecallHit]: ...

    def deactivate_memory(self, memory_id: str) -> bool: ...


class InMemoryRepoMemoryStore:
    """Pure-Python vector memory store mirroring pgvector isolation, dedup, decay & fallback."""

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self._embedder: EmbeddingProvider = embedder or DeterministicHashEmbedder()
        self._records: dict[str, tuple[MemoryEntry, list[float]]] = {}

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry:
        fp = entry.ensure_fingerprint()
        now_iso = _utc_now_iso()
        vec = self._embedder.embed(entry.to_embedding_text())

        existing_pair = self._records.get(fp)
        if existing_pair is not None:
            existing, _ = existing_pair
            merged = existing.model_copy(
                update={
                    "file_pattern": entry.file_pattern,
                    "symbol_name": entry.symbol_name,
                    "category": entry.category,
                    "content": entry.content,
                    "source_reviewer": entry.source_reviewer,
                    "embedding_model": self._embedder.model_id,
                    "confirm_count": existing.confirm_count + 1,
                    "is_active": True,
                    "updated_at": entry.updated_at or now_iso,
                    "expires_at": entry.expires_at,
                }
            )
            self._records[fp] = (merged, vec)
            return merged

        stored = entry.model_copy(
            update={
                "fingerprint": fp,
                "embedding_model": self._embedder.model_id,
                "updated_at": entry.updated_at or now_iso,
            }
        )
        self._records[fp] = (stored, vec)
        return stored

    def record_false_positive_feedback(
        self,
        *,
        repo_full_name: str,
        file_pattern: str,
        category: str,
        rationale: str,
        symbol_name: str = "",
        reviewer: str = "engineer",
        ttl_days: int | None = DEFAULT_FP_TTL_DAYS,
    ) -> MemoryEntry:
        expires_at = (
            (_utc_now() + timedelta(days=ttl_days)).isoformat()
            if ttl_days is not None and ttl_days > 0
            else None
        )
        entry = MemoryEntry(
            repo_full_name=repo_full_name,
            memory_kind="false_positive",
            file_pattern=file_pattern,
            symbol_name=symbol_name,
            category=category,
            content=rationale,
            source_reviewer=reviewer,
            expires_at=expires_at,
        )
        return self.add_memory(entry)

    def deactivate_memory(self, memory_id: str) -> bool:
        """Soft-delete a memory entry so it is excluded from future recalls."""
        now_iso = _utc_now_iso()
        for fp, (entry, vec) in self._records.items():
            if entry.id == memory_id and entry.is_active:
                self._records[fp] = (
                    entry.model_copy(update={"is_active": False, "updated_at": now_iso}),
                    vec,
                )
                return True
        return False

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
        half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        now: datetime | None = None,
    ) -> list[MemoryRecallHit]:
        ref_now = now or _utc_now()
        allowed_kinds = set(memory_kinds) if memory_kinds is not None else None
        mode: RecallMode = "vector"
        query_vec: list[float] | None = None
        try:
            query_vec = self._embedder.embed(query_text)
        except EmbeddingUnavailableError as exc:
            logger.warning(
                "memory_recall_fallback repo=%s mode=structured_fallback reason=%s",
                repo_full_name,
                exc,
            )
            mode = "structured_fallback"

        hits: list[MemoryRecallHit] = []
        for entry, vec in self._records.values():
            if entry.repo_full_name != repo_full_name:
                continue
            if not entry.is_active or _is_expired(entry.expires_at, ref_now):
                continue
            if allowed_kinds is not None and entry.memory_kind not in allowed_kinds:
                continue

            if mode == "vector" and query_vec is not None:
                # Strict embedding-space isolation: never mix vectors from different models
                if entry.embedding_model != self._embedder.model_id:
                    continue
                sim = round(cosine_similarity(query_vec, vec), 4)
            else:
                sim = _structured_match_score(entry, query_text)

            effective = compute_effective_score(
                sim,
                updated_at=entry.updated_at,
                confirm_count=entry.confirm_count,
                half_life_days=half_life_days,
                now=ref_now,
            )
            if effective >= min_similarity:
                hits.append(
                    MemoryRecallHit(
                        entry=entry,
                        similarity=sim,
                        effective_score=effective,
                        recall_mode=mode,
                    )
                )

        hits.sort(key=lambda h: (h.effective_score, h.similarity), reverse=True)
        return hits[: max(1, top_k)]


class PostgresRepoMemoryStore:
    """PostgreSQL + pgvector store with model-space isolation, upsert dedup, decay, and TTL."""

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
        active = settings or get_settings()
        self._dsn = postgres_dsn or active.postgres_dsn
        self._embedder: EmbeddingProvider = embedder or build_embedder(active)
        self._table = table_name

    def ensure_schema(self) -> None:
        """Idempotently create or migrate the `repo_memories` pgvector schema and indexes."""
        dim = self._embedder.dimension
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL DEFAULT '',
                    repo_full_name TEXT NOT NULL,
                    memory_kind TEXT NOT NULL,
                    file_pattern TEXT NOT NULL DEFAULT '',
                    symbol_name TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    source_reviewer TEXT NOT NULL DEFAULT 'engineer',
                    embedding_model TEXT NOT NULL DEFAULT '',
                    confirm_count INTEGER NOT NULL DEFAULT 1,
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    expires_at TIMESTAMPTZ NULL,
                    embedding vector({dim}) NOT NULL
                );
                """
            )
            # Safe idempotent migration for pre-existing tables created before M11.1 hardening
            cur.execute(
                f"""
                ALTER TABLE {self._table}
                    ADD COLUMN IF NOT EXISTS fingerprint TEXT NOT NULL DEFAULT '',
                    ADD COLUMN IF NOT EXISTS embedding_model TEXT NOT NULL DEFAULT '',
                    ADD COLUMN IF NOT EXISTS confirm_count INTEGER NOT NULL DEFAULT 1,
                    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ NULL;
                """
            )
            cur.execute(
                f"UPDATE {self._table} SET fingerprint = id WHERE fingerprint = '';"
            )
            cur.execute(
                f"""
                CREATE UNIQUE INDEX IF NOT EXISTS uq_{self._table}_fingerprint
                ON {self._table} (fingerprint);
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_repo_active_model
                ON {self._table} (repo_full_name, is_active, embedding_model);
                """
            )

    def add_memory(self, entry: MemoryEntry) -> MemoryEntry:
        """Embed and atomically upsert a `MemoryEntry` (merging duplicates via `fingerprint`)."""
        fp = entry.ensure_fingerprint()
        now_iso = entry.updated_at or _utc_now_iso()
        vec_literal = _format_pgvector_literal(self._embedder.embed(entry.to_embedding_text()))
        model_id = self._embedder.model_id

        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self._table} (
                    id, fingerprint, repo_full_name, memory_kind, file_pattern, symbol_name,
                    category, content, source_reviewer, embedding_model, confirm_count,
                    is_active, created_at, updated_at, expires_at, embedding
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector
                )
                ON CONFLICT (fingerprint) DO UPDATE SET
                    file_pattern = EXCLUDED.file_pattern,
                    symbol_name = EXCLUDED.symbol_name,
                    category = EXCLUDED.category,
                    content = EXCLUDED.content,
                    source_reviewer = EXCLUDED.source_reviewer,
                    embedding_model = EXCLUDED.embedding_model,
                    confirm_count = {self._table}.confirm_count + 1,
                    is_active = TRUE,
                    updated_at = EXCLUDED.updated_at,
                    expires_at = EXCLUDED.expires_at,
                    embedding = EXCLUDED.embedding
                RETURNING id, confirm_count, created_at, updated_at
                """,
                (
                    entry.id,
                    fp,
                    entry.repo_full_name,
                    entry.memory_kind,
                    entry.file_pattern,
                    entry.symbol_name,
                    entry.category,
                    entry.content,
                    entry.source_reviewer,
                    model_id,
                    entry.confirm_count,
                    entry.is_active,
                    entry.created_at,
                    now_iso,
                    entry.expires_at,
                    vec_literal,
                ),
            )
            row = cur.fetchone()

        assert row is not None
        created_val = row[2]
        updated_val = row[3]
        return entry.model_copy(
            update={
                "id": str(row[0]),
                "fingerprint": fp,
                "embedding_model": model_id,
                "confirm_count": int(row[1]),
                "is_active": True,
                "created_at": (
                    created_val.isoformat()
                    if hasattr(created_val, "isoformat")
                    else str(created_val)
                ),
                "updated_at": (
                    updated_val.isoformat()
                    if hasattr(updated_val, "isoformat")
                    else str(updated_val)
                ),
            }
        )

    def record_false_positive_feedback(
        self,
        *,
        repo_full_name: str,
        file_pattern: str,
        category: str,
        rationale: str,
        symbol_name: str = "",
        reviewer: str = "engineer",
        ttl_days: int | None = DEFAULT_FP_TTL_DAYS,
    ) -> MemoryEntry:
        """Persist or reinforce a human-dismissed false positive with optional TTL expiry."""
        expires_at = (
            (_utc_now() + timedelta(days=ttl_days)).isoformat()
            if ttl_days is not None and ttl_days > 0
            else None
        )
        entry = MemoryEntry(
            repo_full_name=repo_full_name,
            memory_kind="false_positive",
            file_pattern=file_pattern,
            symbol_name=symbol_name,
            category=category,
            content=rationale,
            source_reviewer=reviewer,
            expires_at=expires_at,
        )
        return self.add_memory(entry)

    def deactivate_memory(self, memory_id: str) -> bool:
        """Soft-delete a memory row (`is_active = FALSE`) while preserving audit history."""
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE {self._table}
                SET is_active = FALSE, updated_at = NOW()
                WHERE id = %s AND is_active = TRUE
                """,
                (memory_id,),
            )
            return int(cur.rowcount) > 0

    def _row_to_entry(self, row: tuple[Any, ...]) -> MemoryEntry:
        created_val = row[11]
        updated_val = row[12]
        expires_val = row[13]
        return MemoryEntry(
            id=str(row[0]),
            fingerprint=str(row[1]),
            repo_full_name=str(row[2]),
            memory_kind=row[3],
            file_pattern=str(row[4]),
            symbol_name=str(row[5]),
            category=str(row[6]),
            content=str(row[7]),
            source_reviewer=str(row[8]),
            embedding_model=str(row[9]),
            confirm_count=int(row[10]),
            is_active=True,
            created_at=(
                created_val.isoformat() if hasattr(created_val, "isoformat") else str(created_val)
            ),
            updated_at=(
                updated_val.isoformat() if hasattr(updated_val, "isoformat") else str(updated_val)
            ),
            expires_at=(
                None
                if expires_val is None
                else (
                    expires_val.isoformat()
                    if hasattr(expires_val, "isoformat")
                    else str(expires_val)
                )
            ),
        )

    def _structured_recall_postgres(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int,
        min_similarity: float,
        memory_kinds: Sequence[MemoryKind] | None,
        half_life_days: float,
        now: datetime,
    ) -> list[MemoryRecallHit]:
        """Degraded SQL recall when remote embeddings fail: matches active rows by anchors."""
        kind_clause = ""
        params: list[object] = [repo_full_name]
        if memory_kinds:
            kind_clause = "AND memory_kind = ANY(%s)"
            params.append(list(memory_kinds))

        query_sql = f"""
            SELECT
                id, fingerprint, repo_full_name, memory_kind, file_pattern, symbol_name,
                category, content, source_reviewer, embedding_model, confirm_count,
                created_at, updated_at, expires_at
            FROM {self._table}
            WHERE repo_full_name = %s
              AND is_active = TRUE
              AND (expires_at IS NULL OR expires_at > NOW())
              {kind_clause}
            ORDER BY confirm_count DESC, updated_at DESC
            LIMIT 100
        """
        hits: list[MemoryRecallHit] = []
        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(query_sql, tuple(params))
            for row in cur.fetchall():
                entry = self._row_to_entry(row)
                sim = _structured_match_score(entry, query_text)
                effective = compute_effective_score(
                    sim,
                    updated_at=entry.updated_at,
                    confirm_count=entry.confirm_count,
                    half_life_days=half_life_days,
                    now=now,
                )
                if effective >= min_similarity:
                    hits.append(
                        MemoryRecallHit(
                            entry=entry,
                            similarity=sim,
                            effective_score=effective,
                            recall_mode="structured_fallback",
                        )
                    )
        hits.sort(key=lambda h: (h.effective_score, h.similarity), reverse=True)
        return hits[: max(1, top_k)]

    def recall(
        self,
        repo_full_name: str,
        query_text: str,
        *,
        top_k: int = 5,
        min_similarity: float = 0.2,
        memory_kinds: Sequence[MemoryKind] | None = None,
        half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
        now: datetime | None = None,
    ) -> list[MemoryRecallHit]:
        """Retrieve Top-K active, non-expired memories in the same embedding space with decay."""
        ref_now = now or _utc_now()
        try:
            vec_literal = _format_pgvector_literal(self._embedder.embed(query_text))
        except EmbeddingUnavailableError as exc:
            logger.warning(
                "pgvector_recall_fallback repo=%s mode=structured_fallback reason=%s",
                repo_full_name,
                exc,
            )
            return self._structured_recall_postgres(
                repo_full_name,
                query_text,
                top_k=top_k,
                min_similarity=min_similarity,
                memory_kinds=memory_kinds,
                half_life_days=half_life_days,
                now=ref_now,
            )

        kind_clause = ""
        params: list[object] = [vec_literal, repo_full_name, self._embedder.model_id]
        if memory_kinds:
            kind_clause = "AND memory_kind = ANY(%s)"
            params.append(list(memory_kinds))
        candidate_limit = max(top_k * 3, 15)
        params.extend([vec_literal, candidate_limit])

        query_sql = f"""
            SELECT
                id, fingerprint, repo_full_name, memory_kind, file_pattern, symbol_name,
                category, content, source_reviewer, embedding_model, confirm_count,
                created_at, updated_at, expires_at,
                1.0 - (embedding <=> %s::vector) AS similarity
            FROM {self._table}
            WHERE repo_full_name = %s
              AND is_active = TRUE
              AND (expires_at IS NULL OR expires_at > NOW())
              AND embedding_model = %s
              {kind_clause}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """

        hits: list[MemoryRecallHit] = []
        with psycopg.connect(self._dsn) as conn, conn.cursor() as cur:
            cur.execute(query_sql, tuple(params))
            for row in cur.fetchall():
                entry = self._row_to_entry(row[:14])
                sim = round(float(row[14]), 4)
                effective = compute_effective_score(
                    sim,
                    updated_at=entry.updated_at,
                    confirm_count=entry.confirm_count,
                    half_life_days=half_life_days,
                    now=ref_now,
                )
                if effective < min_similarity:
                    continue
                hits.append(
                    MemoryRecallHit(
                        entry=entry,
                        similarity=sim,
                        effective_score=effective,
                        recall_mode="vector",
                    )
                )

        hits.sort(key=lambda h: (h.effective_score, h.similarity), reverse=True)
        return hits[: max(1, top_k)]

    def delete_repo_memories(self, repo_full_name: str) -> int:
        """Hard-delete all memories for a specific repository (useful for test cleanup)."""
        with psycopg.connect(self._dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self._table} WHERE repo_full_name = %s",
                (repo_full_name,),
            )
            return int(cur.rowcount)
