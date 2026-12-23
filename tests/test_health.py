"""Unit and integration tests for infrastructure health checks."""

from typing import Any

import httpx
import pytest

from pr_sentinel.config.settings import Settings
from pr_sentinel.infra import health


class _FakeCursor:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, query: str, params: tuple[Any, ...]) -> None:
        self.last_query = query
        self.last_params = params

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class _FakeConnection:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._row)


class _FakeRedis:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._store[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self._store.get(key)

    def delete(self, key: str) -> int:
        return int(self._store.pop(key, None) is not None)

    def info(self, section: str) -> dict[str, str]:
        return {"redis_version": "7.4.0"}

    def close(self) -> None:
        return None


def test_check_postgres_success(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    monkeypatch.setattr(
        health.psycopg,
        "connect",
        lambda dsn, connect_timeout: _FakeConnection(("16.4", "0.8.0", True)),
    )

    result = health.check_postgres(settings)
    assert result.healthy is True
    assert "pgvector 0.8.0" in result.detail
    assert "langfuse" in result.detail


def test_check_postgres_missing_pgvector(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    monkeypatch.setattr(
        health.psycopg,
        "connect",
        lambda dsn, connect_timeout: _FakeConnection(("16.4", None, True)),
    )

    result = health.check_postgres(settings)
    assert result.healthy is False
    assert "pgvector" in result.detail


def test_check_redis_success(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    monkeypatch.setattr(
        health.redis.Redis,
        "from_url",
        lambda *args, **kwargs: _FakeRedis(),
    )

    result = health.check_redis(settings)
    assert result.healthy is True
    assert "7.4.0" in result.detail


def test_check_langfuse_success(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    captured_trust_env: list[bool] = []

    class _FakeHttpClient:
        def __init__(self, *, timeout: float, follow_redirects: bool, trust_env: bool) -> None:
            captured_trust_env.append(trust_env)

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            request = httpx.Request("GET", url)
            return httpx.Response(
                200,
                json={"status": "OK", "version": "2.95.0"},
                request=request,
            )

    monkeypatch.setattr(health.httpx, "Client", _FakeHttpClient)

    result = health.check_langfuse(settings)
    assert result.healthy is True
    assert "2.95.0" in result.detail
    assert captured_trust_env == [False]


def test_check_langfuse_skipped_when_disabled() -> None:
    settings = Settings(_env_file=None, langfuse_enabled=False)
    result = health.check_langfuse(settings)
    assert result.healthy is True
    assert "Skipped" in result.detail


def test_health_report_aggregates_failures() -> None:
    report = health.HealthReport(
        checks=[
            health.ServiceCheckResult(
                service="postgres", healthy=True, latency_ms=1.0, detail="ok"
            ),
            health.ServiceCheckResult(
                service="redis", healthy=False, latency_ms=2.0, detail="down"
            ),
        ]
    )
    assert report.all_healthy is False


@pytest.mark.integration
def test_live_infrastructure_health() -> None:
    report = health.run_all_checks()
    assert report.all_healthy, report.model_dump()
