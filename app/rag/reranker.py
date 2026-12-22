"""Local Cross-Encoder reranker with deterministic lexical-hybrid fallback."""

from __future__ import annotations

import math
import re
import threading
import time
from functools import lru_cache
from typing import Any, Literal

from app.agents.state import RetrievedChunk
from app.core.logging import get_logger

logger = get_logger(__name__)

RerankerMode = Literal["cross_encoder", "lexical_hybrid_fallback", "uninitialized"]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class RerankerError(RuntimeError):
    """Raised when the reranker fails to load and fallback is disabled."""


class RerankerEngine:
    """Two-stage precision reranker using ms-marco CrossEncoder or lexical hybrid fallback."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        allow_fallback: bool = True,
    ) -> None:
        self.model_name: str = model_name
        self.allow_fallback: bool = allow_fallback
        self._model: Any = None
        self._lock = threading.Lock()
        self.mode: RerankerMode = "uninitialized"

    def _ensure_loaded(self) -> None:
        """Lazily load CrossEncoder on first use or activate lexical hybrid fallback."""
        if self.mode != "uninitialized":
            return

        with self._lock:
            if self.mode != "uninitialized":
                return

            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
                self.mode = "cross_encoder"
            except Exception as exc:
                if not self.allow_fallback:
                    raise RerankerError(
                        f"Failed to load reranker model '{self.model_name}': {exc}"
                    ) from exc

                self._model = None
                self.mode = "lexical_hybrid_fallback"
                logger.warning(
                    "CrossEncoder unavailable; using lexical_hybrid_fallback reranker",
                    extra={
                        "stage": "rag_rerank_fallback",
                        "metadata": {"model_name": self.model_name, "error": str(exc)},
                    },
                )

    @staticmethod
    def _sigmoid(raw_score: float) -> float:
        bounded = max(-60.0, min(60.0, float(raw_score)))
        return 1.0 / (1.0 + math.exp(-bounded))

    @staticmethod
    def _lexical_hybrid_score(query: str, chunk: RetrievedChunk) -> float:
        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        if not query_tokens:
            return max(0.0, min(1.0, float(chunk.score)))
        doc_tokens = set(_TOKEN_RE.findall(f"{chunk.title} {chunk.content}".lower()))
        overlap_ratio = len(query_tokens & doc_tokens) / len(query_tokens)
        blended = (0.60 * float(chunk.score)) + (0.40 * overlap_ratio)
        return max(0.0, min(1.0, blended))

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks by relevance and return updated copies sorted descending."""
        if not chunks:
            return []

        start = time.perf_counter()
        self._ensure_loaded()

        updated: list[RetrievedChunk] = []
        if self.mode == "cross_encoder" and self._model is not None:
            pairs = [(query, f"{chunk.title}\n{chunk.content}") for chunk in chunks]
            raw_scores = self._model.predict(pairs)
            for chunk, raw in zip(chunks, raw_scores):
                score = round(self._sigmoid(float(raw)), 6)
                updated.append(chunk.model_copy(update={"score": score}))
        else:
            for chunk in chunks:
                score = round(self._lexical_hybrid_score(query, chunk), 6)
                updated.append(chunk.model_copy(update={"score": score}))

        updated.sort(key=lambda item: item.score, reverse=True)
        results = updated[:top_k] if top_k is not None else updated

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Completed chunk reranking",
            extra={
                "stage": "rag_rerank",
                "latency_ms": elapsed_ms,
                "metadata": {
                    "mode": self.mode,
                    "input_chunks": len(chunks),
                    "output_chunks": len(results),
                },
            },
        )
        return results


@lru_cache(maxsize=1)
def get_reranker() -> RerankerEngine:
    """Return the cached RerankerEngine singleton."""
    return RerankerEngine()
