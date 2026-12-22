"""Structured JSON logging with request-scoped tracing and secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from app.core.config import get_settings

request_id_ctx: ContextVar[str] = ContextVar("request_id_ctx", default="system")

_SENSITIVE_KEY_MARKERS = ("api_key", "secret", "token", "password")


def set_request_id(request_id: str) -> None:
    """Bind a request correlation ID to the current async/thread execution context."""
    request_id_ctx.set(request_id)


def get_request_id() -> str:
    """Return the active request correlation ID from context."""
    return request_id_ctx.get()


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with automatic secret redaction."""

    @classmethod
    def _redact_value(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return cls._redact_dict(value)
        if isinstance(value, list):
            return [cls._redact_value(item) for item in value]
        return value

    @classmethod
    def _redact_dict(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Replace sensitive field values with '[REDACTED]' recursively."""
        redacted: dict[str, Any] = {}
        for key, value in data.items():
            key_lower = str(key).lower()
            if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = cls._redact_value(value)
        return redacted

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_request_id(),
            "message": record.getMessage(),
        }

        stage = getattr(record, "stage", None)
        if stage is not None:
            payload["stage"] = stage

        latency_ms = getattr(record, "latency_ms", None)
        if latency_ms is not None:
            payload["latency_ms"] = latency_ms

        metadata = getattr(record, "metadata", None)
        if isinstance(metadata, dict):
            payload["metadata"] = self._redact_dict(metadata)
        elif metadata is not None:
            payload["metadata"] = metadata

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(level: str | None = None) -> None:
    """Configure root JSON stream logging idempotently without duplicate handlers."""
    target_level_name = (level or get_settings().LOG_LEVEL).upper()
    numeric_level = getattr(logging, target_level_name, logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler) and isinstance(
            handler.formatter, JsonLogFormatter
        ):
            handler.setLevel(numeric_level)
            return

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(JsonLogFormatter())
    root_logger.addHandler(stream_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger instance."""
    return logging.getLogger(name)
