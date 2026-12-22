"""FastAPI application factory with lifespan warmup, health, and latency endpoints."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.guardrails.middleware import (
    LatencyMetricsStore,
    RequestContextMiddleware,
    SlidingWindowRateLimiter,
)
from app.rag.embeddings import get_embedding_engine

logger = get_logger(__name__)


async def _warmup_resources(app: FastAPI) -> None:
    """Preload local embeddings on startup so queries avoid cold-start latency."""
    embedding_status = await asyncio.to_thread(get_embedding_engine().warmup)
    app.state.embedding_status = embedding_status
    app.state.warmed_up = True
    logger.info(
        "Application warmup completed",
        extra={
            "stage": "startup_warmup",
            "metadata": {"warmed_up": True, "embeddings": embedding_status},
        },
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage structured logging initialization, warmup, and clean shutdown."""
    setup_logging()
    app.state.startup_time_utc = datetime.now(timezone.utc).isoformat()
    await _warmup_resources(app)
    try:
        yield
    finally:
        logger.info(
            "Application shutdown complete",
            extra={"stage": "shutdown"},
        )


def create_app() -> FastAPI:
    """Create and configure the Nova Retail IT Support Co-Pilot FastAPI application."""
    settings = get_settings()

    fastapi_app = FastAPI(
        title=settings.APP_NAME,
        version="0.1.0",
        lifespan=lifespan,
    )

    latency_metrics = LatencyMetricsStore()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
        window_seconds=60.0,
    )
    fastapi_app.state.latency_metrics = latency_metrics
    fastapi_app.state.rate_limiter = rate_limiter
    fastapi_app.state.warmed_up = False
    fastapi_app.state.startup_time_utc = ""
    fastapi_app.state.embedding_status = None

    fastapi_app.add_middleware(
        RequestContextMiddleware,
        rate_limiter=rate_limiter,
        metrics_store=latency_metrics,
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/health", tags=["system"])
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "warmed_up": bool(getattr(fastapi_app.state, "warmed_up", False)),
            "startup_time_utc": str(getattr(fastapi_app.state, "startup_time_utc", "")),
            "embeddings": getattr(fastapi_app.state, "embedding_status", None),
            "config": get_settings().safe_summary(),
        }

    @fastapi_app.get("/metrics/latency", tags=["system"])
    async def latency_snapshot() -> dict[str, float | int]:
        return fastapi_app.state.latency_metrics.snapshot()

    return fastapi_app


app = create_app()
