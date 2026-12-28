"""Live end-to-end M12 verification: FastAPI Gateway + real-time SSE + live Redis cache/lock."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_sentinel.api.app import create_app
from pr_sentinel.infra.redis_cache import RedisReviewCache
from pr_sentinel.memory.repo_memory import InMemoryRepoMemoryStore


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )


def _create_demo_repo(base_dir: Path, name: str) -> Path:
    repo = base_dir / name
    (repo / "src" / "billing").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Demo")
    _git(repo, "config", "user.email", "demo@example.com")

    (repo / "src" / "billing" / "__init__.py").write_text("", encoding="utf-8")
    tax = repo / "src" / "billing" / "tax.py"
    tax.write_text(
        "def compute_tax(amount: float) -> float:\n    return round(amount * 0.1, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "billing" / "checkout.py").write_text(
        "from billing.tax import compute_tax\n\n"
        "def total_with_tax(amount: float) -> float:\n"
        "    return amount + compute_tax(amount)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_tax.py").write_text(
        "from billing.tax import compute_tax\n\n"
        "def test_compute_tax() -> None:\n"
        "    assert compute_tax(100.0) == 10.0\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: init billing tax")

    _git(repo, "checkout", "-b", "feat/tax-rate")
    tax.write_text(
        "def compute_tax(amount: float) -> float:\n    return round(amount * 0.12, 2)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "feat: adjust default tax rate")
    return repo


def _parse_sse_frames(lines: list[str]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    cur_id = ""
    cur_event = ""
    cur_data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if cur_event or cur_data:
                data_str = "\n".join(cur_data)
                try:
                    parsed: Any = json.loads(data_str)
                except json.JSONDecodeError:
                    parsed = {"raw": data_str}
                frames.append({"id": cur_id, "event": cur_event, "data": parsed})
            cur_id, cur_event, cur_data = "", "", []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id:"):
            cur_id = line[3:].strip()
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    return frames


async def _run_demo() -> int:
    console = Console()
    redis_cache = RedisReviewCache()
    if not redis_cache.ping():
        console.print("[red]Redis is unreachable. Run `docker compose up -d redis` first.[/red]")
        return 1

    app = create_app(
        cache=redis_cache,
        memory_store=InMemoryRepoMemoryStore(),
        checkpointer_backend="memory",
    )
    created_cache_key = ""
    created_review_ids: list[str] = []

    try:
        with tempfile.TemporaryDirectory(prefix="pr_sentinel_m12_") as tmp_dir:
            repo_name = f"demo_m12_{uuid.uuid4().hex[:8]}"
            repo = _create_demo_repo(Path(tmp_dir), repo_name)
            transport = httpx.ASGITransport(app=app)

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://pr-sentinel.local",
                timeout=60.0,
            ) as client:
                health = (await client.get("/health")).json()

                # 1. First submission -> 202 Accepted + real-time SSE stream
                t0 = time.perf_counter()
                submit_resp = await client.post(
                    "/api/v1/reviews",
                    json={
                        "source": "local_git",
                        "repo_path": str(repo),
                        "base_ref": "main",
                        "head_ref": "feat/tax-rate",
                        "use_llm": False,
                        "enable_sandbox": False,
                        "enable_hitl": False,
                    },
                )
                assert submit_resp.status_code == 202, submit_resp.text
                task1 = submit_resp.json()
                review_id = task1["review_id"]
                created_cache_key = task1["cache_key"]
                created_review_ids.append(review_id)

                raw_lines: list[str] = []
                async with client.stream("GET", f"/api/v1/reviews/{review_id}/stream") as stream:
                    assert stream.status_code == 200
                    async for line in stream.aiter_lines():
                        raw_lines.append(line)
                first_elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                frames = _parse_sse_frames(raw_lines)

                # 2. Second identical submission -> 200 OK instant Redis cache hit!
                t1 = time.perf_counter()
                cached_resp = await client.post(
                    "/api/v1/reviews",
                    json={
                        "source": "local_git",
                        "repo_path": str(repo),
                        "base_ref": "main",
                        "head_ref": "feat/tax-rate",
                        "use_llm": False,
                        "enable_sandbox": False,
                        "enable_hitl": False,
                    },
                )
                second_elapsed_ms = round((time.perf_counter() - t1) * 1000, 1)
                assert cached_resp.status_code == 200, cached_resp.text
                task2 = cached_resp.json()
                created_review_ids.append(task2["review_id"])

                # 3. Error handling verification (404 & 422)
                missing_resp = await client.get("/api/v1/reviews/rev-nonexistent")
                bad_req_resp = await client.post("/api/v1/reviews", json={"source": "github"})

            table = Table(title="1. Real-Time SSE Event Stream (Run 1)")
            table.add_column("Seq", justify="right", style="cyan")
            table.add_column("SSE Event", style="bold")
            table.add_column("Node / Detail")
            for frame in frames:
                data = frame["data"]
                detail = (
                    f"{data.get('node', '')}: {data.get('summary', '')}"
                    if frame["event"] == "node_completed"
                    else json.dumps(data, ensure_ascii=False)[:90]
                )
                table.add_row(str(frame["id"]), str(frame["event"]), detail)
            console.print(table)

            console.print(
                Panel(
                    f"[bold]Gateway Health:[/bold] status={health['status']}, "
                    f"cache={health['cache_backend']} (healthy={health['cache_healthy']})\n"
                    f"[bold]Run 1 (Cold MCP + LangGraph):[/bold] status=202, "
                    f"sse_events={len(frames)}, total_time={first_elapsed_ms} ms\n"
                    f"[bold]Run 2 (Redis Idempotent Cache Hit):[/bold] status=200, "
                    f"cache_hit={task2['cache_hit']}, risk={task2['report']['overall_risk']}, "
                    f"response_time={second_elapsed_ms} ms\n"
                    f"[bold]Error Guards:[/bold] unknown_id={missing_resp.status_code}, "
                    f"invalid_payload={bad_req_resp.status_code}",
                    title="2. M12 FastAPI + SSE + Live Redis Governance Summary",
                )
            )
            assert task2["cache_hit"] is True
            assert missing_resp.status_code == 404
            assert bad_req_resp.status_code == 422
            return 0
    finally:
        if created_cache_key:
            redis_cache.delete_cached_report(created_cache_key)
        for rid in created_review_ids:
            redis_cache.delete_task_record(rid)
            redis_cache.delete_stream(rid)
        await app.state.gateway_service.shutdown()
        redis_cache.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(_run_demo()))
