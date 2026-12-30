"""FastAPI application factory, CORS setup, lifespan hooks, and Uvicorn entrypoint (M12)."""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.base import BaseCheckpointSaver

from pr_sentinel.agent.checkpointer import CheckpointerBackend
from pr_sentinel.agent.mcp_client import MCPClientManager, MCPServerConfig
from pr_sentinel.api.routes import router
from pr_sentinel.api.service import ReviewGatewayService
from pr_sentinel.config import Settings, get_settings
from pr_sentinel.infra.observability import ObservabilityBackend
from pr_sentinel.infra.redis_cache import (
    DEFAULT_CACHE_TTL_SEC,
    DEFAULT_LOCK_TTL_SEC,
    ReviewCacheBackend,
)
from pr_sentinel.integrations.github_publisher import GitHubReviewPublisherProtocol
from pr_sentinel.llm.client import LLMClient
from pr_sentinel.llm.model_router import ModelRouter
from pr_sentinel.memory.repo_memory import RepoMemoryStore


def create_app(
    *,
    settings: Settings | None = None,
    service: ReviewGatewayService | None = None,
    cache: ReviewCacheBackend | None = None,
    memory_store: RepoMemoryStore | None = None,
    observability_backend: ObservabilityBackend | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    checkpointer_backend: CheckpointerBackend = "postgres",
    mcp_manager: MCPClientManager | None = None,
    server_configs: list[MCPServerConfig] | None = None,
    llm: LLMClient | None = None,
    model_router: ModelRouter | None = None,
    cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    lock_ttl_sec: int = DEFAULT_LOCK_TTL_SEC,
    max_concurrent_reviews: int = 3,
    sse_heartbeat_sec: float = 15.0,
    api_auth_key: str | None = None,
    github_webhook_secret: str | None = None,
    github_publisher: GitHubReviewPublisherProtocol | None = None,
    github_writeback_enabled: bool | None = None,
    public_web_url: str | None = None,
    rate_limit_requests: int | None = None,
    rate_limit_window_sec: int | None = None,
    serve_frontend: bool = True,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Build a configured PR-Sentinel FastAPI application with DI-friendly gateway service."""
    active_settings = settings or get_settings()
    gateway_service = service or ReviewGatewayService(
        settings=active_settings,
        cache=cache,
        memory_store=memory_store,
        observability_backend=observability_backend,
        checkpointer=checkpointer,
        checkpointer_backend=checkpointer_backend,
        mcp_manager=mcp_manager,
        server_configs=server_configs,
        llm=llm,
        model_router=model_router,
        cache_ttl_sec=cache_ttl_sec,
        lock_ttl_sec=lock_ttl_sec,
        max_concurrent_reviews=max_concurrent_reviews,
        sse_heartbeat_sec=sse_heartbeat_sec,
        api_auth_key=api_auth_key,
        github_webhook_secret=github_webhook_secret,
        github_publisher=github_publisher,
        github_writeback_enabled=github_writeback_enabled,
        public_web_url=public_web_url,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_sec=rate_limit_window_sec,
    )

    @asynccontextmanager
    async def _lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.gateway_service = gateway_service
        try:
            yield
        finally:
            await gateway_service.shutdown()

    application = FastAPI(
        title="PR-Sentinel API Gateway",
        version="0.1.0",
        description=(
            "Async FastAPI gateway for PR-Sentinel multi-agent PR risk review: "
            "SSE live event streaming, Redis idempotent caching & distributed locks, "
            "HITL resume controls, and pgvector long-term memory management."
        ),
        lifespan=_lifespan,
    )
    application.state.gateway_service = gateway_service
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)

    # Optionally serve compiled React SPA (`frontend/dist`) from the same process in production
    dist_dir = frontend_dist_dir or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
    index_html = dist_dir / "index.html"
    if serve_frontend and index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/", include_in_schema=False)
        async def serve_spa_root() -> FileResponse:
            return FileResponse(index_html)

    return application


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PR-Sentinel FastAPI Gateway server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for dev")
    args = parser.parse_args(argv)

    uvicorn.run(
        "pr_sentinel.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
