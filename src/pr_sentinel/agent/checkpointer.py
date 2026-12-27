"""LangGraph Checkpointer factory (PostgreSQL + Memory) and Time-Travel history utilities (M9)."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from pr_sentinel.agent.state import CheckpointSnapshotSummary
from pr_sentinel.config import Settings, get_settings

CheckpointerBackend = Literal["postgres", "memory"]

# Explicit msgpack deserialization allowlist for LangGraph 4.x checkpoint security
CHECKPOINT_ALLOWED_TYPES: tuple[tuple[str, str], ...] = (
    ("pathlib", "Path"),
    ("pathlib", "PosixPath"),
    ("pathlib", "WindowsPath"),
    ("pr_sentinel.ingestion.models", "PRDiffBundle"),
    ("pr_sentinel.ingestion.models", "PRMetadata"),
    ("pr_sentinel.ingestion.models", "FileDiff"),
    ("pr_sentinel.ingestion.models", "DiffHunk"),
    ("pr_sentinel.ingestion.models", "DiffLine"),
    ("pr_sentinel.agent.state", "InvestigationPlan"),
    ("pr_sentinel.agent.state", "RiskHypothesis"),
    ("pr_sentinel.agent.state", "ImpactGraphData"),
    ("pr_sentinel.agent.state", "GitEvidenceBundle"),
    ("pr_sentinel.agent.state", "SandboxVerificationBundle"),
    ("pr_sentinel.agent.state", "EvidenceReference"),
    ("pr_sentinel.agent.state", "RiskFinding"),
    ("pr_sentinel.agent.state", "NodeExecutionEvent"),
    ("pr_sentinel.agent.state", "ToolCallAuditEntry"),
    ("pr_sentinel.agent.state", "GuardrailEvent"),
    ("pr_sentinel.agent.state", "SkepticVerdict"),
    ("pr_sentinel.agent.state", "HumanDecision"),
    ("pr_sentinel.agent.state", "HITLInterruptPayload"),
    ("pr_sentinel.agent.state", "ReviewReport"),
    ("pr_sentinel.memory.repo_memory", "MemoryEntry"),
    ("pr_sentinel.memory.repo_memory", "MemoryRecallHit"),
)


def build_checkpoint_serializer() -> JsonPlusSerializer:
    """Build a strict JsonPlusSerializer allowing PR-Sentinel's typed state models."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)


class AsyncCompatPostgresSaver(PostgresSaver):
    """Async-compatible wrapper around sync `PostgresSaver` for Windows ProactorEventLoop.

    On Windows, `mcp.client.stdio` requires `ProactorEventLoop` (for `create_subprocess_exec`),
    whereas `psycopg` async requires `SelectorEventLoop`. Delegating sync pool operations via
    `asyncio.to_thread` lets MCP stdio servers and PostgreSQL checkpoints coexist seamlessly.
    """

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


@asynccontextmanager
async def open_checkpointer(
    backend: CheckpointerBackend = "postgres",
    *,
    postgres_dsn: str | None = None,
    settings: Settings | None = None,
) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """Open a configured LangGraph checkpointer (`postgres` or `memory`) and initialize tables."""
    serde = build_checkpoint_serializer()

    if backend == "memory":
        yield MemorySaver(serde=serde)
        return

    dsn = postgres_dsn or (settings or get_settings()).postgres_dsn

    if sys.platform == "win32":
        pool: ConnectionPool[Any] = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=4,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=False,
        )
        await asyncio.to_thread(pool.open, True)
        try:
            saver = AsyncCompatPostgresSaver(conn=pool, serde=serde)
            await asyncio.to_thread(saver.setup)
            yield saver
        finally:
            await asyncio.to_thread(pool.close)
        return

    # POSIX: use native AsyncPostgresSaver directly
    async with AsyncPostgresSaver.from_conn_string(dsn) as async_saver:
        async_saver.serde = serde
        await async_saver.setup()
        yield async_saver


async def inspect_thread_history(
    compiled_graph: Any,
    thread_id: str,
    *,
    limit: int = 20,
) -> list[CheckpointSnapshotSummary]:
    """Read persisted LangGraph checkpoints for `thread_id` (newest first) for Time-Travel."""
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    snapshots: list[CheckpointSnapshotSummary] = []

    async for state_snapshot in compiled_graph.aget_state_history(config, limit=limit):
        cfg_meta = state_snapshot.config.get("configurable", {})
        parent_cfg = (
            state_snapshot.parent_config.get("configurable", {})
            if state_snapshot.parent_config
            else {}
        )
        values = state_snapshot.values if isinstance(state_snapshot.values, dict) else {}
        trace = values.get("execution_trace") or []
        last_node: str | None = None
        if trace:
            last_entry = trace[-1]
            last_node = (
                last_entry.node
                if hasattr(last_entry, "node")
                else last_entry.get("node")
                if isinstance(last_entry, dict)
                else None
            )

        has_interrupt = any(
            bool(getattr(task, "interrupts", None)) for task in (state_snapshot.tasks or ())
        )
        meta_dict = state_snapshot.metadata if isinstance(state_snapshot.metadata, dict) else {}
        step_num = int(meta_dict.get("step", 0)) if meta_dict.get("step") is not None else 0

        snapshots.append(
            CheckpointSnapshotSummary(
                checkpoint_id=str(cfg_meta.get("checkpoint_id", "")),
                parent_checkpoint_id=(
                    str(parent_cfg["checkpoint_id"])
                    if parent_cfg.get("checkpoint_id")
                    else None
                ),
                step=step_num,
                next_nodes=[str(n) for n in (state_snapshot.next or ())],
                created_at=str(state_snapshot.created_at) if state_snapshot.created_at else None,
                iteration_count=int(values.get("iteration_count", 1)),
                findings_count=len(values.get("risk_findings") or []),
                has_interrupt=has_interrupt,
                last_node=last_node,
            )
        )

    return snapshots
