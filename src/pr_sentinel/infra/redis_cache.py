"""Redis cache, Lua locks, shared task store, Redis Streams & sliding-window rate limit (M12)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import threading
import time
import uuid
from typing import Any, Protocol

import redis
from pydantic import BaseModel, Field

from pr_sentinel.agent.state import ReviewReport
from pr_sentinel.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_CACHE_TTL_SEC = 3600
DEFAULT_LOCK_TTL_SEC = 300
DEFAULT_TASK_TTL_SEC = 7 * 86400
DEFAULT_STREAM_TTL_SEC = 86400

_CACHE_KEY_PREFIX = "pr_sentinel:review:cache:"
_LOCK_KEY_PREFIX = "pr_sentinel:review:lock:"
_TASK_KEY_PREFIX = "pr_sentinel:review:task:"
_TASK_INDEX_KEY = "pr_sentinel:review:index"
_STREAM_KEY_PREFIX = "pr_sentinel:review:stream:"
_STREAM_SEQ_PREFIX = "pr_sentinel:review:seq:"
_RATELIMIT_KEY_PREFIX = "pr_sentinel:ratelimit:"

# Atomic compare-and-delete Lua script: prevents releasing another worker's lock after TTL expiry.
_RELEASE_LOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""

# Atomic sliding-window rate limiter using Redis ZSET (avoids fixed-window boundary bursts).
_SLIDING_WINDOW_RATE_LIMIT_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call("ZREMRANGEBYSCORE", key, "-inf", now_ms - window_ms)
local current = tonumber(redis.call("ZCARD", key))
if current >= limit then
    local oldest = redis.call("ZRANGE", key, 0, 0, "WITHSCORES")
    local retry_ms = window_ms
    if oldest and oldest[2] then
        retry_ms = math.max(1000, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, current, retry_ms}
end
redis.call("ZADD", key, now_ms, member)
redis.call("PEXPIRE", key, window_ms)
return {1, current + 1, 0}
"""


class StreamEntry(BaseModel):
    """Single event persisted in a review's Redis Stream (or in-memory mirror)."""

    stream_id: str
    seq: int = Field(ge=1)
    event: str
    timestamp: str
    data: dict[str, Any] = Field(default_factory=dict)


class RateLimitResult(BaseModel):
    """Decision returned by the sliding-window distributed rate limiter."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_sec: int = 0


def build_review_fingerprint(
    repo_full_name: str,
    base_sha: str,
    head_sha: str,
    config_params: dict[str, Any] | None = None,
) -> str:
    """Build deterministic SHA-256 fingerprint for `(repo, base_sha, head_sha, config_hash)`."""
    canonical_cfg = json.dumps(config_params or {}, sort_keys=True, separators=(",", ":"))
    raw = f"{repo_full_name.strip().lower()}|{base_sha.strip()}|{head_sha.strip()}|{canonical_cfg}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_review_cache_key(
    repo_full_name: str,
    base_sha: str,
    head_sha: str,
    config_params: dict[str, Any] | None = None,
) -> str:
    """Return Redis cache key for an idempotent PR review result."""
    fp = build_review_fingerprint(repo_full_name, base_sha, head_sha, config_params)
    return f"{_CACHE_KEY_PREFIX}{fp}"


def build_review_lock_key(
    repo_full_name: str,
    base_sha: str,
    head_sha: str,
    config_params: dict[str, Any] | None = None,
) -> str:
    """Return Redis distributed lock key guarding duplicate in-flight reviews."""
    fp = build_review_fingerprint(repo_full_name, base_sha, head_sha, config_params)
    return f"{_LOCK_KEY_PREFIX}{fp}"


class ReviewCacheBackend(Protocol):
    """Protocol implemented by both `RedisReviewCache` and `InMemoryReviewCache`."""

    @property
    def backend_name(self) -> str: ...

    def ping(self) -> bool: ...

    # --- Idempotent report cache ---
    def get_cached_report(self, cache_key: str) -> ReviewReport | None: ...

    def set_cached_report(
        self,
        cache_key: str,
        report: ReviewReport,
        *,
        ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    ) -> None: ...

    def delete_cached_report(self, cache_key: str) -> bool: ...

    # --- Distributed task locks ---
    def acquire_task_lock(
        self,
        lock_key: str,
        owner_token: str,
        *,
        ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    ) -> bool: ...

    def get_lock_owner(self, lock_key: str) -> str | None: ...

    def release_task_lock(self, lock_key: str, owner_token: str) -> bool: ...

    # --- Shared cross-worker task metadata ---
    def save_task_record(
        self,
        review_id: str,
        payload_json: str,
        *,
        score: float | None = None,
        ttl_sec: int = DEFAULT_TASK_TTL_SEC,
    ) -> None: ...

    def load_task_record(self, review_id: str) -> str | None: ...

    def list_task_records(self, *, limit: int = 50) -> list[str]: ...

    def delete_task_record(self, review_id: str) -> bool: ...

    # --- Cross-worker SSE event Streams ---
    def next_stream_seq(
        self,
        review_id: str,
        *,
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> int: ...

    def append_stream_event(
        self,
        review_id: str,
        *,
        seq: int,
        event: str,
        timestamp: str,
        data: dict[str, Any],
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> str: ...

    def read_stream_events(
        self,
        review_id: str,
        *,
        after_stream_id: str = "0-0",
        after_seq: int = 0,
        block_ms: int = 0,
        count: int = 100,
    ) -> list[StreamEntry]: ...

    def delete_stream(self, review_id: str) -> bool: ...

    # --- Sliding-window rate limiter ---
    def check_rate_limit(
        self,
        scope: str,
        client_id: str,
        *,
        limit: int,
        window_sec: int,
    ) -> RateLimitResult: ...


class InMemoryReviewCache:
    """Thread-safe pure-Python mirror of Redis cache, locks, Streams, task store & rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream_cond = threading.Condition(self._lock)
        self._reports: dict[str, tuple[str, float]] = {}
        self._locks: dict[str, tuple[str, float]] = {}
        self._tasks: dict[str, tuple[str, float, float]] = {}  # review_id -> (json, score, exp)
        self._streams: dict[str, list[StreamEntry]] = {}
        self._stream_seqs: dict[str, int] = {}
        self._rate_windows: dict[str, list[float]] = {}

    @property
    def backend_name(self) -> str:
        return "memory"

    def ping(self) -> bool:
        return True

    def _evict_expired_unlocked(self) -> None:
        now = time.monotonic()
        for k in [k for k, (_, exp) in self._reports.items() if exp <= now]:
            self._reports.pop(k, None)
        for k in [k for k, (_, exp) in self._locks.items() if exp <= now]:
            self._locks.pop(k, None)
        for k in [k for k, (_, _, exp) in self._tasks.items() if exp <= now]:
            self._tasks.pop(k, None)

    def get_cached_report(self, cache_key: str) -> ReviewReport | None:
        with self._lock:
            self._evict_expired_unlocked()
            item = self._reports.get(cache_key)
            if item is None:
                return None
            raw = item[0]
        return ReviewReport.model_validate_json(raw)

    def set_cached_report(
        self,
        cache_key: str,
        report: ReviewReport,
        *,
        ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    ) -> None:
        raw = report.model_dump_json()
        with self._lock:
            self._evict_expired_unlocked()
            self._reports[cache_key] = (raw, time.monotonic() + max(1, ttl_sec))

    def delete_cached_report(self, cache_key: str) -> bool:
        with self._lock:
            return self._reports.pop(cache_key, None) is not None

    def acquire_task_lock(
        self,
        lock_key: str,
        owner_token: str,
        *,
        ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    ) -> bool:
        with self._lock:
            self._evict_expired_unlocked()
            if lock_key in self._locks:
                return False
            self._locks[lock_key] = (owner_token, time.monotonic() + max(1, ttl_sec))
            return True

    def get_lock_owner(self, lock_key: str) -> str | None:
        with self._lock:
            self._evict_expired_unlocked()
            item = self._locks.get(lock_key)
            return item[0] if item is not None else None

    def release_task_lock(self, lock_key: str, owner_token: str) -> bool:
        with self._lock:
            self._evict_expired_unlocked()
            item = self._locks.get(lock_key)
            if item is None or item[0] != owner_token:
                return False
            self._locks.pop(lock_key, None)
            return True

    def save_task_record(
        self,
        review_id: str,
        payload_json: str,
        *,
        score: float | None = None,
        ttl_sec: int = DEFAULT_TASK_TTL_SEC,
    ) -> None:
        with self._lock:
            self._evict_expired_unlocked()
            existing = self._tasks.get(review_id)
            effective_score = (
                score
                if score is not None
                else (existing[1] if existing is not None else time.time())
            )
            self._tasks[review_id] = (
                payload_json,
                effective_score,
                time.monotonic() + max(1, ttl_sec),
            )

    def load_task_record(self, review_id: str) -> str | None:
        with self._lock:
            self._evict_expired_unlocked()
            item = self._tasks.get(review_id)
            return item[0] if item is not None else None

    def list_task_records(self, *, limit: int = 50) -> list[str]:
        with self._lock:
            self._evict_expired_unlocked()
            ordered = sorted(self._tasks.values(), key=lambda x: x[1], reverse=True)
            return [item[0] for item in ordered[: max(1, limit)]]

    def delete_task_record(self, review_id: str) -> bool:
        with self._lock:
            return self._tasks.pop(review_id, None) is not None

    def next_stream_seq(
        self,
        review_id: str,
        *,
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> int:
        _ = ttl_sec
        with self._lock:
            nxt = self._stream_seqs.get(review_id, 0) + 1
            self._stream_seqs[review_id] = nxt
            return nxt

    def append_stream_event(
        self,
        review_id: str,
        *,
        seq: int,
        event: str,
        timestamp: str,
        data: dict[str, Any],
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> str:
        _ = ttl_sec
        with self._stream_cond:
            entries = self._streams.setdefault(review_id, [])
            stream_id = f"{int(time.time() * 1000)}-{seq}"
            entries.append(
                StreamEntry(
                    stream_id=stream_id,
                    seq=seq,
                    event=event,
                    timestamp=timestamp,
                    data=data,
                )
            )
            self._stream_cond.notify_all()
            return stream_id

    def read_stream_events(
        self,
        review_id: str,
        *,
        after_stream_id: str = "0-0",
        after_seq: int = 0,
        block_ms: int = 0,
        count: int = 100,
    ) -> list[StreamEntry]:
        _ = after_stream_id
        deadline = time.monotonic() + (max(0, block_ms) / 1000.0)
        with self._stream_cond:
            while True:
                entries = self._streams.get(review_id, [])
                matched = [e for e in entries if e.seq > after_seq]
                if matched or block_ms <= 0:
                    return matched[: max(1, count)]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                self._stream_cond.wait(timeout=remaining)

    def delete_stream(self, review_id: str) -> bool:
        with self._lock:
            existed = review_id in self._streams or review_id in self._stream_seqs
            self._streams.pop(review_id, None)
            self._stream_seqs.pop(review_id, None)
            return existed

    def check_rate_limit(
        self,
        scope: str,
        client_id: str,
        *,
        limit: int,
        window_sec: int,
    ) -> RateLimitResult:
        now = time.monotonic()
        key = f"{scope}:{client_id}"
        cutoff = now - window_sec
        with self._lock:
            timestamps = [t for t in self._rate_windows.get(key, []) if t > cutoff]
            if len(timestamps) >= limit:
                retry_sec = max(1, math.ceil(window_sec - (now - timestamps[0])))
                self._rate_windows[key] = timestamps
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_sec=retry_sec,
                )
            timestamps.append(now)
            self._rate_windows[key] = timestamps
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=max(0, limit - len(timestamps)),
                retry_after_sec=0,
            )


class RedisReviewCache:
    """Production Redis backend: report cache, Lua locks, shared tasks, Streams & rate limiting."""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        settings: Settings | None = None,
        socket_timeout_sec: float = 3.0,
    ) -> None:
        active = settings or get_settings()
        self._redis_url = redis_url or active.redis_url
        self._socket_timeout = socket_timeout_sec
        self._client: redis.Redis = redis.Redis.from_url(
            self._redis_url,
            decode_responses=True,
            socket_connect_timeout=socket_timeout_sec,
            socket_timeout=socket_timeout_sec,
        )

    @property
    def backend_name(self) -> str:
        return "redis"

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._client.close()

    # --- Idempotent report cache ---
    def get_cached_report(self, cache_key: str) -> ReviewReport | None:
        try:
            raw = self._client.get(cache_key)
        except Exception as exc:
            logger.warning("redis_get_cache_error key=%s err=%s", cache_key, exc)
            return None
        if not isinstance(raw, str) or not raw:
            return None
        try:
            return ReviewReport.model_validate_json(raw)
        except Exception as exc:
            logger.warning("redis_cached_report_corrupt key=%s err=%s", cache_key, exc)
            return None

    def set_cached_report(
        self,
        cache_key: str,
        report: ReviewReport,
        *,
        ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    ) -> None:
        try:
            self._client.set(cache_key, report.model_dump_json(), ex=max(1, ttl_sec))
        except Exception as exc:
            logger.warning("redis_set_cache_error key=%s err=%s", cache_key, exc)

    def delete_cached_report(self, cache_key: str) -> bool:
        try:
            deleted = self._client.delete(cache_key)
            return bool(isinstance(deleted, int) and deleted > 0)
        except Exception as exc:
            logger.warning("redis_delete_cache_error key=%s err=%s", cache_key, exc)
            return False

    # --- Distributed task locks ---
    def acquire_task_lock(
        self,
        lock_key: str,
        owner_token: str,
        *,
        ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    ) -> bool:
        """Atomically acquire a distributed lock using `SET key value NX EX ttl`."""
        try:
            acquired = self._client.set(lock_key, owner_token, nx=True, ex=max(1, ttl_sec))
            return bool(acquired)
        except Exception as exc:
            logger.warning("redis_acquire_lock_error key=%s err=%s", lock_key, exc)
            return True

    def get_lock_owner(self, lock_key: str) -> str | None:
        try:
            val = self._client.get(lock_key)
            return val if isinstance(val, str) and val else None
        except Exception as exc:
            logger.warning("redis_get_lock_owner_error key=%s err=%s", lock_key, exc)
            return None

    def release_task_lock(self, lock_key: str, owner_token: str) -> bool:
        """Atomically release lock only when current Redis value matches `owner_token`."""
        try:
            res: object = self._client.eval(_RELEASE_LOCK_LUA, 1, lock_key, owner_token)
            return res == 1 or res == "1"
        except Exception as exc:
            logger.warning("redis_release_lock_error key=%s err=%s", lock_key, exc)
            return False

    # --- Shared cross-worker task metadata ---
    def save_task_record(
        self,
        review_id: str,
        payload_json: str,
        *,
        score: float | None = None,
        ttl_sec: int = DEFAULT_TASK_TTL_SEC,
    ) -> None:
        task_key = f"{_TASK_KEY_PREFIX}{review_id}"
        try:
            pipe = self._client.pipeline()
            pipe.set(task_key, payload_json, ex=max(1, ttl_sec))
            if score is not None:
                pipe.zadd(_TASK_INDEX_KEY, {review_id: score})
            else:
                pipe.zadd(_TASK_INDEX_KEY, {review_id: time.time()}, nx=True)
            pipe.execute()
        except Exception as exc:
            logger.warning("redis_save_task_error review_id=%s err=%s", review_id, exc)

    def load_task_record(self, review_id: str) -> str | None:
        task_key = f"{_TASK_KEY_PREFIX}{review_id}"
        try:
            raw = self._client.get(task_key)
            return raw if isinstance(raw, str) and raw else None
        except Exception as exc:
            logger.warning("redis_load_task_error review_id=%s err=%s", review_id, exc)
            return None

    def list_task_records(self, *, limit: int = 50) -> list[str]:
        try:
            raw_ids = self._client.zrevrange(_TASK_INDEX_KEY, 0, max(0, limit - 1))
            if not isinstance(raw_ids, list) or not raw_ids:
                return []
            ids = [str(item) for item in raw_ids]
            keys = [f"{_TASK_KEY_PREFIX}{rid}" for rid in ids]
            raw_vals = self._client.mget(keys)
            if not isinstance(raw_vals, list):
                return []
            results: list[str] = []
            expired_ids: list[str] = []
            for rid, val in zip(ids, raw_vals, strict=True):
                if isinstance(val, str) and val:
                    results.append(val)
                else:
                    expired_ids.append(rid)
            if expired_ids:
                self._client.zrem(_TASK_INDEX_KEY, *expired_ids)
            return results
        except Exception as exc:
            logger.warning("redis_list_tasks_error err=%s", exc)
            return []

    def delete_task_record(self, review_id: str) -> bool:
        task_key = f"{_TASK_KEY_PREFIX}{review_id}"
        try:
            pipe = self._client.pipeline()
            pipe.delete(task_key)
            pipe.zrem(_TASK_INDEX_KEY, review_id)
            res = pipe.execute()
            return bool(res and isinstance(res[0], int) and res[0] > 0)
        except Exception as exc:
            logger.warning("redis_delete_task_error review_id=%s err=%s", review_id, exc)
            return False

    # --- Cross-worker SSE event Streams ---
    def next_stream_seq(
        self,
        review_id: str,
        *,
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> int:
        seq_key = f"{_STREAM_SEQ_PREFIX}{review_id}"
        try:
            val: object = self._client.incr(seq_key)
            self._client.expire(seq_key, max(1, ttl_sec))
            return int(val) if isinstance(val, int) else int(str(val))
        except Exception as exc:
            logger.warning("redis_next_seq_error review_id=%s err=%s", review_id, exc)
            return int(time.time() * 1000)

    def append_stream_event(
        self,
        review_id: str,
        *,
        seq: int,
        event: str,
        timestamp: str,
        data: dict[str, Any],
        ttl_sec: int = DEFAULT_STREAM_TTL_SEC,
    ) -> str:
        stream_key = f"{_STREAM_KEY_PREFIX}{review_id}"
        fields: dict[Any, Any] = {
            "seq": str(seq),
            "event": event,
            "timestamp": timestamp,
            "data": json.dumps(data, ensure_ascii=False, default=str),
        }
        try:
            stream_id: object = self._client.xadd(stream_key, fields)
            self._client.expire(stream_key, max(1, ttl_sec))
            return str(stream_id)
        except Exception as exc:
            logger.warning("redis_xadd_error review_id=%s err=%s", review_id, exc)
            return f"0-{seq}"

    @staticmethod
    def _parse_stream_entry(stream_id: object, fields: object) -> StreamEntry | None:
        if not isinstance(fields, dict):
            return None
        raw_seq = fields.get("seq", "0")
        seq = int(raw_seq) if str(raw_seq).isdigit() else 0
        if seq <= 0:
            return None
        raw_data = fields.get("data", "{}")
        try:
            parsed_data = json.loads(str(raw_data)) if raw_data else {}
        except json.JSONDecodeError:
            parsed_data = {"raw": str(raw_data)}
        if not isinstance(parsed_data, dict):
            parsed_data = {"value": parsed_data}
        return StreamEntry(
            stream_id=str(stream_id),
            seq=seq,
            event=str(fields.get("event", "message")),
            timestamp=str(fields.get("timestamp", "")),
            data=parsed_data,
        )

    def read_stream_events(
        self,
        review_id: str,
        *,
        after_stream_id: str = "0-0",
        after_seq: int = 0,
        block_ms: int = 0,
        count: int = 100,
    ) -> list[StreamEntry]:
        stream_key = f"{_STREAM_KEY_PREFIX}{review_id}"
        results: list[StreamEntry] = []
        try:
            if block_ms > 0:
                # Keep each blocking read shorter than socket_timeout for clean cancellation
                safe_block_ms = min(block_ms, max(200, int(self._socket_timeout * 1000) - 500))
                raw_reply: object = self._client.xread(
                    {stream_key: after_stream_id},
                    count=max(1, count),
                    block=safe_block_ms,
                )
                if isinstance(raw_reply, list):
                    for stream_pair in raw_reply:
                        if not isinstance(stream_pair, (list, tuple)) or len(stream_pair) != 2:
                            continue
                        messages = stream_pair[1]
                        if not isinstance(messages, list):
                            continue
                        for msg_id, fields in messages:
                            parsed = self._parse_stream_entry(msg_id, fields)
                            if parsed is not None and parsed.seq > after_seq:
                                results.append(parsed)
                return results

            # Non-blocking replay from the stream
            start_id = "-" if after_stream_id == "0-0" else f"({after_stream_id}"
            raw_range: object = self._client.xrange(
                stream_key,
                min=start_id,
                max="+",
                count=max(1, count),
            )
            if isinstance(raw_range, list):
                for msg_id, fields in raw_range:
                    parsed = self._parse_stream_entry(msg_id, fields)
                    if parsed is not None and parsed.seq > after_seq:
                        results.append(parsed)
        except Exception as exc:
            logger.warning("redis_read_stream_error review_id=%s err=%s", review_id, exc)
        return results

    def delete_stream(self, review_id: str) -> bool:
        stream_key = f"{_STREAM_KEY_PREFIX}{review_id}"
        seq_key = f"{_STREAM_SEQ_PREFIX}{review_id}"
        try:
            deleted = self._client.delete(stream_key, seq_key)
            return bool(isinstance(deleted, int) and deleted > 0)
        except Exception as exc:
            logger.warning("redis_delete_stream_error review_id=%s err=%s", review_id, exc)
            return False

    # --- Sliding-window rate limiter ---
    def check_rate_limit(
        self,
        scope: str,
        client_id: str,
        *,
        limit: int,
        window_sec: int,
    ) -> RateLimitResult:
        """Enforce atomic sliding-window rate limit using a Redis ZSET + Lua script."""
        key = f"{_RATELIMIT_KEY_PREFIX}{scope}:{client_id}"
        now_ms = int(time.time() * 1000)
        window_ms = max(1, window_sec) * 1000
        member = f"{now_ms}-{uuid.uuid4().hex[:8]}"
        try:
            raw: object = self._client.eval(
                _SLIDING_WINDOW_RATE_LIMIT_LUA,
                1,
                key,
                str(now_ms),
                str(window_ms),
                str(limit),
                member,
            )
            if isinstance(raw, list) and len(raw) == 3:
                allowed = int(raw[0]) == 1
                used = int(raw[1])
                retry_ms = int(raw[2])
                return RateLimitResult(
                    allowed=allowed,
                    limit=limit,
                    remaining=max(0, limit - used) if allowed else 0,
                    retry_after_sec=math.ceil(retry_ms / 1000.0) if not allowed else 0,
                )
        except Exception as exc:
            logger.warning("redis_rate_limit_error key=%s err=%s", key, exc)
        # Fail open on Redis outage so core reviews are never bricked
        return RateLimitResult(allowed=True, limit=limit, remaining=limit, retry_after_sec=0)


def build_review_cache(settings: Settings | None = None) -> ReviewCacheBackend:
    """Return a connected `RedisReviewCache`, falling back to `InMemoryReviewCache` if offline."""
    redis_cache = RedisReviewCache(settings=settings)
    if redis_cache.ping():
        return redis_cache
    logger.warning("Redis unavailable; falling back to InMemoryReviewCache.")
    redis_cache.close()
    return InMemoryReviewCache()
