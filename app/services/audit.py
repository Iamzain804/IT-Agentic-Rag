"""Thread-safe, PII-redacted SQLite audit trail service for background execution."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.input_guard import redact_pii_and_secrets

logger = get_logger(__name__)


class AuditRecord(BaseModel):
    """Structured audit record persisted for every Nova Retail IT Co-Pilot interaction."""

    id: int | None = None
    request_id: str
    thread_id: str = "default"
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    question: str
    source_type: str
    guardrail_status: str
    citations: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    trace: dict[str, Any] = Field(default_factory=dict)


class AuditService:
    """Thread-safe SQLite audit logger and analytics reader."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = Path(db_path) if db_path is not None else Path(get_settings().AUDIT_DB_PATH)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path: Path = resolved
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        thread_id TEXT NOT NULL,
                        created_at_utc TEXT NOT NULL,
                        question TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        guardrail_status TEXT NOT NULL,
                        citations_json TEXT NOT NULL,
                        latency_ms REAL NOT NULL,
                        retry_count INTEGER NOT NULL,
                        trace_json TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_audit_created_at
                        ON audit_logs(created_at_utc DESC);
                    CREATE INDEX IF NOT EXISTS idx_audit_request_id
                        ON audit_logs(request_id);
                    """
                )
        finally:
            conn.close()

    def log_interaction(self, record: AuditRecord) -> int:
        """Redact PII/secrets in question, write audit record to SQLite, and return row_id."""
        safe_question, _ = redact_pii_and_secrets(record.question)
        citations_json = json.dumps(record.citations, ensure_ascii=False)
        trace_json = json.dumps(record.trace, default=str, ensure_ascii=False)

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO audit_logs (
                            request_id,
                            thread_id,
                            created_at_utc,
                            question,
                            source_type,
                            guardrail_status,
                            citations_json,
                            latency_ms,
                            retry_count,
                            trace_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.request_id,
                            record.thread_id,
                            record.created_at_utc,
                            safe_question,
                            record.source_type,
                            record.guardrail_status,
                            citations_json,
                            float(record.latency_ms),
                            int(record.retry_count),
                            trace_json,
                        ),
                    )
                    row_id = int(cursor.lastrowid or 0)
            finally:
                conn.close()

        logger.info(
            "Audit log persisted",
            extra={
                "stage": "audit_write",
                "metadata": {"audit_id": row_id, "source_type": record.source_type},
            },
        )
        return row_id

    @staticmethod
    def _derive_guardrail_status(
        in_guard: dict[str, Any],
        out_guard: dict[str, Any],
    ) -> str:
        if in_guard and not in_guard.get("allowed", True):
            return f"blocked:{in_guard.get('category', 'blocked')}"
        if out_guard and not out_guard.get("allowed", True):
            return f"blocked:{out_guard.get('category', 'toxicity')}"
        if out_guard.get("category") == "false_claim":
            return "scrubbed:false_claim"
        if in_guard.get("category") == "pii" or out_guard.get("category") == "pii":
            return "sanitized:pii"
        return "allowed"

    def log_from_agent_state(self, state: dict[str, Any]) -> int:
        """Convert an AgentState dict into an AuditRecord safely for BackgroundTasks."""
        try:
            in_guard = dict(state.get("input_guard") or {})
            out_guard = dict(state.get("output_guard") or {})
            latency_info = dict(state.get("latency") or {})

            trace_payload: dict[str, Any] = {
                "todos": list(state.get("todos") or []),
                "active_skills": list(state.get("active_skills") or []),
                "stages_ms": dict(latency_info.get("stages_ms") or {}),
                "cache_hit": bool(latency_info.get("cache_hit", False)),
                "input_layers": list(in_guard.get("layers") or []),
                "output_layers": list(out_guard.get("layers") or []),
            }
            if state.get("eval_scorecard") is not None:
                trace_payload["eval_scorecard"] = state["eval_scorecard"]

            record = AuditRecord(
                request_id=str(state.get("request_id") or "unknown"),
                thread_id=str(state.get("thread_id") or "default"),
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                question=str(state.get("user_query") or ""),
                source_type=str(state.get("source_type") or "kb"),
                guardrail_status=self._derive_guardrail_status(in_guard, out_guard),
                citations=[str(item) for item in (state.get("citations") or [])],
                latency_ms=max(0.0, float(latency_info.get("total_ms", 0.0))),
                retry_count=max(0, int(state.get("retry_count", 0))),
                trace=trace_payload,
            )
            return self.log_interaction(record)
        except Exception as exc:
            logger.error(
                "Background audit write failed",
                extra={"stage": "audit_write_error", "metadata": {"error": str(exc)}},
            )
            return 0

    def list_recent(
        self,
        limit: int = 50,
        source_type: str | None = None,
    ) -> list[AuditRecord]:
        """Return newest-first AuditRecords clamped between 1 and 200."""
        clamped_limit = max(1, min(200, int(limit)))

        with self._lock:
            conn = self._connect()
            try:
                if source_type is not None:
                    rows = conn.execute(
                        """
                        SELECT id, request_id, thread_id, created_at_utc, question,
                               source_type, guardrail_status, citations_json,
                               latency_ms, retry_count, trace_json
                        FROM audit_logs
                        WHERE source_type = ?
                        ORDER BY created_at_utc DESC, id DESC
                        LIMIT ?
                        """,
                        (source_type, clamped_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, request_id, thread_id, created_at_utc, question,
                               source_type, guardrail_status, citations_json,
                               latency_ms, retry_count, trace_json
                        FROM audit_logs
                        ORDER BY created_at_utc DESC, id DESC
                        LIMIT ?
                        """,
                        (clamped_limit,),
                    ).fetchall()
            finally:
                conn.close()

        records: list[AuditRecord] = []
        for row in rows:
            records.append(
                AuditRecord(
                    id=int(row[0]),
                    request_id=str(row[1]),
                    thread_id=str(row[2]),
                    created_at_utc=str(row[3]),
                    question=str(row[4]),
                    source_type=str(row[5]),
                    guardrail_status=str(row[6]),
                    citations=json.loads(row[7] or "[]"),
                    latency_ms=float(row[8]),
                    retry_count=int(row[9]),
                    trace=json.loads(row[10] or "{}"),
                )
            )
        return records

    def summary_stats(self) -> dict[str, Any]:
        """Return aggregate audit analytics across all recorded interactions."""
        with self._lock:
            conn = self._connect()
            try:
                agg_row = conn.execute(
                    """
                    SELECT
                        COUNT(*),
                        SUM(CASE WHEN source_type = 'blocked' OR guardrail_status LIKE 'blocked:%' THEN 1 ELSE 0 END),
                        SUM(CASE WHEN source_type = 'cache' THEN 1 ELSE 0 END),
                        COALESCE(AVG(latency_ms), 0.0)
                    FROM audit_logs
                    """
                ).fetchone()
                grouped = conn.execute(
                    "SELECT source_type, COUNT(*) FROM audit_logs GROUP BY source_type"
                ).fetchall()
            finally:
                conn.close()

        total_queries = int(agg_row[0] or 0) if agg_row else 0
        blocked_count = int(agg_row[1] or 0) if agg_row else 0
        cache_hits = int(agg_row[2] or 0) if agg_row else 0
        avg_latency = round(float(agg_row[3] or 0.0), 2) if agg_row else 0.0
        cache_hit_rate_pct = (
            round((cache_hits / total_queries) * 100.0, 2) if total_queries > 0 else 0.0
        )
        by_source_type = {str(src): int(cnt) for src, cnt in grouped}

        return {
            "total_queries": total_queries,
            "by_source_type": by_source_type,
            "blocked_count": blocked_count,
            "cache_hit_rate_pct": cache_hit_rate_pct,
            "avg_latency_ms": avg_latency,
        }


@lru_cache(maxsize=1)
def get_audit_service() -> AuditService:
    """Return the cached AuditService singleton."""
    return AuditService()
