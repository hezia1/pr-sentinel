"""Infrastructure health checks for PostgreSQL (+pgvector), Redis, and Langfuse."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from urllib.parse import urlparse

import httpx
import psycopg
import redis
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from pr_sentinel.config import Settings, get_settings


class ServiceCheckResult(BaseModel):
    """Structured health check result for a single infrastructure dependency."""

    service: str
    healthy: bool
    latency_ms: float
    detail: str


class HealthReport(BaseModel):
    """Aggregated health status across all required infrastructure services."""

    checks: list[ServiceCheckResult]

    @property
    def all_healthy(self) -> bool:
        return all(check.healthy for check in self.checks)


def check_postgres(settings: Settings, timeout_sec: float = 5.0) -> ServiceCheckResult:
    """Verify PostgreSQL connectivity, pgvector extension, and Langfuse database."""
    start = time.perf_counter()
    try:
        with (
            psycopg.connect(
                settings.postgres_dsn,
                connect_timeout=max(1, int(timeout_sec)),
            ) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                SELECT
                    current_setting('server_version'),
                    (SELECT extversion FROM pg_extension WHERE extname = 'vector'),
                    EXISTS(SELECT 1 FROM pg_database WHERE datname = %s)
                """,
                (settings.langfuse_db,),
            )
            row = cur.fetchone()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ServiceCheckResult(
            service="postgres",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail=f"Connection failed: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    if row is None:
        return ServiceCheckResult(
            service="postgres",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail="Unexpected empty result from PostgreSQL health query",
        )

    pg_version, pgvector_version, has_langfuse_db = row
    if not pgvector_version:
        return ServiceCheckResult(
            service="postgres",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail=f"PostgreSQL {pg_version} reachable, but pgvector extension is NOT installed",
        )

    if settings.langfuse_enabled and not has_langfuse_db:
        return ServiceCheckResult(
            service="postgres",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail=(
                f"PostgreSQL {pg_version} (pgvector {pgvector_version}) reachable, "
                f"but database '{settings.langfuse_db}' does not exist"
            ),
        )

    detail = f"PostgreSQL {pg_version}, pgvector {pgvector_version}"
    if settings.langfuse_enabled:
        detail += f", db '{settings.langfuse_db}' ready"

    return ServiceCheckResult(
        service="postgres",
        healthy=True,
        latency_ms=round(elapsed_ms, 2),
        detail=detail,
    )


def check_redis(settings: Settings, timeout_sec: float = 5.0) -> ServiceCheckResult:
    """Verify Redis connectivity with PING and a short-lived read/write probe."""
    start = time.perf_counter()
    probe_key = "pr_sentinel:healthcheck:probe"
    client: redis.Redis | None = None
    try:
        client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=timeout_sec,
            socket_timeout=timeout_sec,
            decode_responses=True,
        )
        pong = client.ping()
        if not pong:
            raise RuntimeError("Redis PING returned falsy response")
        client.set(probe_key, "ok", ex=10)
        value = client.get(probe_key)
        client.delete(probe_key)
        if value != "ok":
            raise RuntimeError(f"Redis read/write probe mismatch: expected 'ok', got {value!r}")
        server_info = client.info("server")
        redis_version = (
            str(server_info.get("redis_version", "unknown"))
            if isinstance(server_info, dict)
            else "unknown"
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ServiceCheckResult(
            service="redis",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail=f"Connection failed: {exc}",
        )
    finally:
        if client is not None:
            client.close()

    elapsed_ms = (time.perf_counter() - start) * 1000
    return ServiceCheckResult(
        service="redis",
        healthy=True,
        latency_ms=round(elapsed_ms, 2),
        detail=f"Redis {redis_version}, PING + R/W probe OK",
    )


def check_langfuse(settings: Settings, timeout_sec: float = 5.0) -> ServiceCheckResult:
    """Verify self-hosted Langfuse health endpoint responds with HTTP 200 OK."""
    start = time.perf_counter()
    if not settings.langfuse_enabled:
        return ServiceCheckResult(
            service="langfuse",
            healthy=True,
            latency_ms=0.0,
            detail="Skipped (LANGFUSE_ENABLED=false)",
        )

    try:
        parsed_host = (urlparse(settings.langfuse_health_url).hostname or "").lower()
        is_loopback = parsed_host in {"127.0.0.1", "localhost", "::1"}
        with httpx.Client(
            timeout=timeout_sec,
            follow_redirects=True,
            trust_env=not is_loopback,
        ) as client:
            response = client.get(settings.langfuse_health_url)
        response.raise_for_status()
        payload = response.json()
        status = str(payload.get("status", ""))
        version = str(payload.get("version", "unknown"))
        if status.upper() != "OK":
            raise RuntimeError(f"Unexpected Langfuse health payload: {payload}")
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ServiceCheckResult(
            service="langfuse",
            healthy=False,
            latency_ms=round(elapsed_ms, 2),
            detail=f"Health endpoint {settings.langfuse_health_url} failed: {exc}",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    return ServiceCheckResult(
        service="langfuse",
        healthy=True,
        latency_ms=round(elapsed_ms, 2),
        detail=f"Langfuse {version} OK ({settings.langfuse_health_url})",
    )


def run_all_checks(
    settings: Settings | None = None,
    timeout_sec: float = 5.0,
) -> HealthReport:
    """Run all infrastructure health checks sequentially and return an aggregated report."""
    active_settings = settings or get_settings()
    checks = [
        check_postgres(active_settings, timeout_sec=timeout_sec),
        check_redis(active_settings, timeout_sec=timeout_sec),
        check_langfuse(active_settings, timeout_sec=timeout_sec),
    ]
    return HealthReport(checks=checks)


def render_report(report: HealthReport, console: Console | None = None) -> None:
    """Render the health check report as a Rich table."""
    active_console = console or Console()
    table = Table(title="PR-Sentinel Infrastructure Health Check")
    table.add_column("Service", style="bold cyan")
    table.add_column("Status", justify="center")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Detail")

    for item in report.checks:
        status_label = (
            "[bold green]PASS[/bold green]" if item.healthy else "[bold red]FAIL[/bold red]"
        )
        table.add_row(item.service, status_label, f"{item.latency_ms:.2f}", item.detail)

    active_console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for infrastructure health checks."""
    parser = argparse.ArgumentParser(
        description="Verify connectivity to PostgreSQL (+pgvector), Redis, and Langfuse."
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Per-service connection timeout in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output the health report as JSON instead of a table.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    report = run_all_checks(settings=settings, timeout_sec=args.timeout)

    if args.as_json:
        print(report.model_dump_json(indent=2))
    else:
        render_report(report)

    return 0 if report.all_healthy else 1


if __name__ == "__main__":
    sys.exit(main())
