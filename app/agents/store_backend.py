"""Persistent cross-thread RAM + SQLite memory store and fast answer cache."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_NON_WORD_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


class PersistentStoreBackend:
    """Thread-safe RAM + SQLite key-value memory store with TTL and fast answer cache."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._settings = get_settings()
        resolved = Path(db_path) if db_path is not None else Path(self._settings.STORE_SYNC_DB_PATH)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path: Path = resolved
        self._lock = threading.Lock()
        self._ram: dict[tuple[str, ...], dict[str, tuple[dict[str, Any], float | None]]] = {}
        self._lg_store: Any = None

        try:
            from langgraph.store.memory import InMemoryStore

            self._lg_store = InMemoryStore()
        except Exception:
            self._lg_store = None

        self._init_db()
        self._hydrate_from_sqlite()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    @staticmethod
    def _encode_namespace(namespace: tuple[str, ...]) -> str:
        return json.dumps(list(namespace), ensure_ascii=False)

    @staticmethod
    def _decode_namespace(raw: str) -> tuple[str, ...]:
        return tuple(str(part) for part in json.loads(raw))

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS kv_store (
                        namespace TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value_json TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        expires_at REAL,
                        PRIMARY KEY (namespace, key)
                    )
                    """
                )
        finally:
            conn.close()

    def _hydrate_from_sqlite(self) -> None:
        now = time.time()
        conn = self._connect()
        try:
            with self._lock:
                rows = conn.execute(
                    "SELECT namespace, key, value_json, expires_at FROM kv_store"
                ).fetchall()
                expired_keys: list[tuple[str, str]] = []

                for ns_raw, key, value_json, expires_at in rows:
                    if expires_at is not None and now >= expires_at:
                        expired_keys.append((ns_raw, key))
                        continue
                    ns_tuple = self._decode_namespace(ns_raw)
                    value = json.loads(value_json)
                    self._ram.setdefault(ns_tuple, {})[key] = (value, expires_at)
                    if self._lg_store is not None:
                        self._lg_store.put(ns_tuple, key, copy.deepcopy(value))

                if expired_keys:
                    with conn:
                        conn.executemany(
                            "DELETE FROM kv_store WHERE namespace = ? AND key = ?",
                            expired_keys,
                        )
        finally:
            conn.close()

    def _delete_sqlite_row(self, ns_raw: str, key: str) -> bool:
        conn = self._connect()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM kv_store WHERE namespace = ? AND key = ?",
                    (ns_raw, key),
                )
                return cursor.rowcount > 0
        finally:
            conn.close()

    def put(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        """Store a JSON-serializable dict in RAM, optional InMemoryStore, and SQLite."""
        ns_tuple = tuple(namespace)
        now = time.time()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        value_json = json.dumps(value, ensure_ascii=False)
        parsed_copy = json.loads(value_json)
        ns_raw = self._encode_namespace(ns_tuple)

        with self._lock:
            self._ram.setdefault(ns_tuple, {})[key] = (parsed_copy, expires_at)
            if self._lg_store is not None:
                self._lg_store.put(ns_tuple, key, copy.deepcopy(parsed_copy))

            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO kv_store
                            (namespace, key, value_json, updated_at, expires_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (ns_raw, key, value_json, now, expires_at),
                    )
            finally:
                conn.close()

    def get(self, namespace: tuple[str, ...], key: str) -> dict[str, Any] | None:
        """Retrieve a value from RAM, automatically purging expired TTL entries."""
        ns_tuple = tuple(namespace)
        with self._lock:
            ns_bucket = self._ram.get(ns_tuple)
            if not ns_bucket or key not in ns_bucket:
                return None

            value, expires_at = ns_bucket[key]
            if expires_at is not None and time.time() >= expires_at:
                ns_bucket.pop(key, None)
                if not ns_bucket:
                    self._ram.pop(ns_tuple, None)
                if self._lg_store is not None:
                    self._lg_store.delete(ns_tuple, key)
                self._delete_sqlite_row(self._encode_namespace(ns_tuple), key)
                return None

            return copy.deepcopy(value)

    def delete(self, namespace: tuple[str, ...], key: str) -> bool:
        """Delete a key from RAM and persistent SQLite storage."""
        ns_tuple = tuple(namespace)
        ns_raw = self._encode_namespace(ns_tuple)
        with self._lock:
            ns_bucket = self._ram.get(ns_tuple)
            existed_ram = bool(ns_bucket and key in ns_bucket)
            if ns_bucket is not None:
                ns_bucket.pop(key, None)
                if not ns_bucket:
                    self._ram.pop(ns_tuple, None)
            if self._lg_store is not None:
                self._lg_store.delete(ns_tuple, key)
            existed_db = self._delete_sqlite_row(ns_raw, key)
            return existed_ram or existed_db

    def list_namespace(self, namespace: tuple[str, ...]) -> list[tuple[str, dict[str, Any]]]:
        """Return all non-expired (key, value) pairs within the given namespace."""
        ns_tuple = tuple(namespace)
        now = time.time()
        results: list[tuple[str, dict[str, Any]]] = []
        expired: list[str] = []

        with self._lock:
            ns_bucket = self._ram.get(ns_tuple, {})
            for key, (value, expires_at) in list(ns_bucket.items()):
                if expires_at is not None and now >= expires_at:
                    expired.append(key)
                    continue
                results.append((key, copy.deepcopy(value)))

            if expired:
                ns_raw = self._encode_namespace(ns_tuple)
                for key in expired:
                    ns_bucket.pop(key, None)
                    if self._lg_store is not None:
                        self._lg_store.delete(ns_tuple, key)
                    self._delete_sqlite_row(ns_raw, key)
                if not ns_bucket:
                    self._ram.pop(ns_tuple, None)

        return results

    @staticmethod
    def _normalize_query_key(query: str) -> str:
        """Normalize query casing/punctuation and return a 16-char SHA-256 hex key."""
        cleaned = _NON_WORD_RE.sub(" ", query.lower())
        collapsed = _WHITESPACE_RE.sub(" ", cleaned).strip()
        return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()[:16]

    def cache_answer(
        self,
        query: str,
        payload: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> str:
        """Cache a verified answer payload under ('cache', 'answers')."""
        ttl = ttl_seconds if ttl_seconds is not None else self._settings.SEMANTIC_CACHE_TTL_SECONDS
        cache_key = self._normalize_query_key(query)
        self.put(("cache", "answers"), cache_key, payload, ttl_seconds=ttl)
        return cache_key

    def get_cached_answer(self, query: str) -> dict[str, Any] | None:
        """Look up a cached answer and log structured hit/miss telemetry."""
        start = time.perf_counter()
        cache_key = self._normalize_query_key(query)
        cached = self.get(("cache", "answers"), cache_key)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        stage = "store_cache_hit" if cached is not None else "store_cache_miss"

        logger.info(
            "Fast answer cache lookup",
            extra={
                "stage": stage,
                "latency_ms": latency_ms,
                "metadata": {"cache_key": cache_key, "hit": cached is not None},
            },
        )
        return cached

    def stats(self) -> dict[str, Any]:
        """Return non-sensitive store counts and database path."""
        with self._lock:
            total_entries = sum(len(bucket) for bucket in self._ram.values())
            cached_answers = len(self._ram.get(("cache", "answers"), {}))
        return {
            "db_path": str(self.db_path),
            "total_entries": total_entries,
            "cached_answers": cached_answers,
        }


@lru_cache(maxsize=1)
def get_store_backend() -> PersistentStoreBackend:
    """Return the cached PersistentStoreBackend singleton."""
    return PersistentStoreBackend()
