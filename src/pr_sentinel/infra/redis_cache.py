"""Redis idempotent review cache and Lua-safe distributed task locks (M12)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import time
from typing import Any, Protocol

import redis

from pr_sentinel.agent.state import ReviewReport
from pr_sentinel.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_CACHE_TTL_SEC = 3600
DEFAULT_LOCK_TTL_SEC = 300
_CACHE_KEY_PREFIX = "pr_sentinel:review:cache:"
_LOCK_KEY_PREFIX = "pr_sentinel:review:lock:"

# Atomic compare-and-delete Lua script: prevents releasing another worker's lock after TTL expiry.
_RELEASE_LOCK_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
else
    return 0
end
"""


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

    def get_cached_report(self, cache_key: str) -> ReviewReport | None: ...

    def set_cached_report(
        self,
        cache_key: str,
        report: ReviewReport,
        *,
        ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    ) -> None: ...

    def delete_cached_report(self, cache_key: str) -> bool: ...

    def acquire_task_lock(
        self,
        lock_key: str,
        owner_token: str,
        *,
        ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    ) -> bool: ...

    def get_lock_owner(self, lock_key: str) -> str | None: ...

    def release_task_lock(self, lock_key: str, owner_token: str) -> bool: ...


class InMemoryReviewCache:
    """Pure-Python TTL cache & owner-checked lock mirroring Redis semantics for unit tests."""

    def __init__(self) -> None:
        self._reports: dict[str, tuple[str, float]] = {}
        self._locks: dict[str, tuple[str, float]] = {}

    @property
    def backend_name(self) -> str:
        return "memory"

    def ping(self) -> bool:
        return True

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired_reports = [k for k, (_, exp) in self._reports.items() if exp <= now]
        for k in expired_reports:
            self._reports.pop(k, None)
        expired_locks = [k for k, (_, exp) in self._locks.items() if exp <= now]
        for k in expired_locks:
            self._locks.pop(k, None)

    def get_cached_report(self, cache_key: str) -> ReviewReport | None:
        self._evict_expired()
        item = self._reports.get(cache_key)
        if item is None:
            return None
        return ReviewReport.model_validate_json(item[0])

    def set_cached_report(
        self,
        cache_key: str,
        report: ReviewReport,
        *,
        ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    ) -> None:
        self._evict_expired()
        expires_at = time.monotonic() + max(1, ttl_sec)
        self._reports[cache_key] = (report.model_dump_json(), expires_at)

    def delete_cached_report(self, cache_key: str) -> bool:
        return self._reports.pop(cache_key, None) is not None

    def acquire_task_lock(
        self,
        lock_key: str,
        owner_token: str,
        *,
        ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    ) -> bool:
        self._evict_expired()
        if lock_key in self._locks:
            return False
        self._locks[lock_key] = (owner_token, time.monotonic() + max(1, ttl_sec))
        return True

    def get_lock_owner(self, lock_key: str) -> str | None:
        self._evict_expired()
        item = self._locks.get(lock_key)
        return item[0] if item is not None else None

    def release_task_lock(self, lock_key: str, owner_token: str) -> bool:
        self._evict_expired()
        item = self._locks.get(lock_key)
        if item is None or item[0] != owner_token:
            return False
        self._locks.pop(lock_key, None)
        return True


class RedisReviewCache:
    """Production Redis cache & atomic Lua distributed lock for PR-Sentinel gateway."""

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
            # Fail open so a transient Redis outage does not block PR reviews completely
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


def build_review_cache(settings: Settings | None = None) -> ReviewCacheBackend:
    """Return a connected `RedisReviewCache`, falling back to `InMemoryReviewCache` if offline."""
    redis_cache = RedisReviewCache(settings=settings)
    if redis_cache.ping():
        return redis_cache
    logger.warning("Redis unavailable; falling back to InMemoryReviewCache.")
    redis_cache.close()
    return InMemoryReviewCache()
