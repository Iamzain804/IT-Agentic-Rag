"""Latency budgeting, sliding-window rate limiting, and request context middleware."""

from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict, deque
from collections.abc import Awaitable
from typing import TypeVar
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response
from starlette.types import ASGIApp

from app.core.config import get_settings
from app.core.logging import get_logger, request_id_ctx, set_request_id

T = TypeVar("T")

logger = get_logger(__name__)


class ToolBudgetExceededError(RuntimeError):
    """Raised when an agent turn exceeds its maximum permitted tool call count."""


class StageTimeoutError(TimeoutError):
    """Raised when an orchestration or retrieval stage exceeds its latency budget."""


class ToolCallBudget:
    """Bounded per-turn counter enforcing MAX_TOOL_CALLS_PER_TURN."""

    def __init__(self, max_calls: int | None = None) -> None:
        self.max_calls: int = (
            max_calls if max_calls is not None else get_settings().MAX_TOOL_CALLS_PER_TURN
        )
        self._used: int = 0

    def consume(self, tool_name: str) -> int:
        """Increment tool call counter or raise ToolBudgetExceededError if over budget."""
        if self._used >= self.max_calls:
            raise ToolBudgetExceededError(
                f"Tool budget exceeded ({self.max_calls} max calls) while calling '{tool_name}'."
            )
        self._used += 1
        return self._used

    @property
    def remaining(self) -> int:
        """Return the number of tool calls still permitted in this turn."""
        return max(0, self.max_calls - self._used)


async def run_with_timeout(
    coro: Awaitable[T],
    timeout_seconds: float,
    stage_name: str,
) -> tuple[T, float]:
    """Execute an awaitable within a strict timeout and return (result, elapsed_ms)."""
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise StageTimeoutError(
            f"Stage '{stage_name}' timed out after {timeout_seconds}s"
        ) from exc
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


class SlidingWindowRateLimiter:
    """In-memory per-client sliding window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds) for the given client identifier."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._requests[client_key]

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(0.1, round(bucket[0] + self.window_seconds - now, 2))
            return False, retry_after

        bucket.append(now)
        return True, 0.0


class LatencyMetricsStore:
    """Bounded rolling latency window and request counter metrics store."""

    def __init__(self, maxlen: int = 500) -> None:
        self._latencies: deque[float] = deque(maxlen=maxlen)
        self.total_requests: int = 0
        self.rate_limited_requests: int = 0

    def record(self, latency_ms: float) -> None:
        """Record a completed request latency in milliseconds."""
        self.total_requests += 1
        self._latencies.append(latency_ms)

    def record_rate_limited(self) -> None:
        """Increment the count of HTTP 429 rate-limited requests."""
        self.rate_limited_requests += 1

    def snapshot(self) -> dict[str, float | int]:
        """Return aggregate request counts, average latency, and p95 latency in ms."""
        if not self._latencies:
            return {
                "total_requests": self.total_requests,
                "rate_limited_requests": self.rate_limited_requests,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }

        ordered = sorted(self._latencies)
        avg_ms = round(sum(ordered) / len(ordered), 2)
        p95_index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
        p95_ms = round(ordered[p95_index], 2)

        return {
            "total_requests": self.total_requests,
            "rate_limited_requests": self.rate_limited_requests,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
        }


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns correlation IDs, enforces rate limits, and logs request latency."""

    _EXEMPT_PATHS = frozenset({"/health", "/metrics/latency"})

    def __init__(
        self,
        app: ASGIApp,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        metrics_store: LatencyMetricsStore | None = None,
    ) -> None:
        super().__init__(app)
        self._rate_limiter = rate_limiter
        self._metrics_store = metrics_store

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        set_request_id(req_id)

        limiter = self._rate_limiter or getattr(request.app.state, "rate_limiter", None)
        metrics = self._metrics_store or getattr(request.app.state, "latency_metrics", None)
        start = time.perf_counter()

        try:
            if limiter is not None and request.url.path not in self._EXEMPT_PATHS:
                client_key = request.client.host if request.client else "unknown"
                allowed, retry_after = limiter.check(client_key)
                if not allowed:
                    if metrics is not None:
                        metrics.record_rate_limited()
                    logger.warning(
                        "Request blocked by sliding-window rate limiter",
                        extra={
                            "stage": "rate_limit",
                            "metadata": {"client": client_key, "path": request.url.path},
                        },
                    )
                    return JSONResponse(
                        status_code=429,
                        content={
                            "detail": "Rate limit exceeded",
                            "retry_after_seconds": retry_after,
                        },
                        headers={
                            "Retry-After": str(math.ceil(retry_after)),
                            "X-Request-ID": req_id,
                        },
                    )

            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

            if metrics is not None:
                metrics.record(elapsed_ms)

            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"

            logger.info(
                "%s %s -> %s",
                request.method,
                request.url.path,
                response.status_code,
                extra={
                    "stage": "http_request",
                    "latency_ms": elapsed_ms,
                    "metadata": {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                    },
                },
            )
            return response
        finally:
            request_id_ctx.reset(token)
