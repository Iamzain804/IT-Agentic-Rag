"""Local 384-dim embeddings engine with deterministic offline fallback."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from functools import lru_cache
from typing import Any, Literal

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

EmbeddingMode = Literal["local_hf", "hash_fallback", "uninitialized"]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingError(RuntimeError):
    """Raised when embedding initialization or vector generation fails."""


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] for two equal-length vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vectors must be non-empty and equal length (got {len(vec_a)} and {len(vec_b)})."
        )

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, similarity))


def _hash_embed(text: str, dimension: int = 384) -> list[float]:
    """Deterministically embed text into an L2-normalized vector via blake2b buckets."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        stripped = text.strip()
        if not stripped:
            raise ValueError("Cannot hash-embed blank text.")
        tokens = [stripped]

    vec = [0.0] * dimension
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        bucket = value % dimension
        sign = 1.0 if ((value >> 8) & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [x / norm for x in vec]


class EmbeddingEngine:
    """Local sentence-transformers embedding engine with idempotent startup warmup."""

    def __init__(
        self,
        model_name: str | None = None,
        dimension: int | None = None,
        allow_fallback: bool = True,
    ) -> None:
        settings = get_settings()
        self.model_name: str = model_name or settings.EMBEDDING_MODEL_NAME
        self.dimension: int = dimension if dimension is not None else settings.EMBEDDING_DIMENSION
        self.allow_fallback: bool = allow_fallback
        self._model: Any = None
        self._lock = threading.Lock()
        self.mode: EmbeddingMode = "uninitialized"
        self.warmed_up: bool = False

    def status(self) -> dict[str, Any]:
        """Return non-sensitive embedding engine status metadata."""
        return {
            "mode": self.mode,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "warmed_up": self.warmed_up,
        }

    def warmup(self) -> dict[str, Any]:
        """Load local HF embeddings idempotently or activate deterministic fallback."""
        if self.warmed_up:
            return self.status()

        with self._lock:
            if self.warmed_up:
                return self.status()

            start = time.perf_counter()
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device="cpu")
                probe = model.encode(["warmup"], normalize_embeddings=True)
                probe_len = len(probe[0]) if len(probe) > 0 else 0
                if probe_len != self.dimension:
                    raise EmbeddingError(
                        f"Expected embedding dimension {self.dimension}, got {probe_len}."
                    )
                self._model = model
                self.mode = "local_hf"
            except Exception as exc:
                if not self.allow_fallback:
                    raise EmbeddingError(
                        f"Failed to warm up embedding model '{self.model_name}': {exc}"
                    ) from exc

                self._model = None
                self.mode = "hash_fallback"
                logger.warning(
                    "Local HF embeddings unavailable; activating hash_fallback mode",
                    extra={
                        "stage": "embedding_warmup_fallback",
                        "metadata": {
                            "model_name": self.model_name,
                            "error": str(exc),
                        },
                    },
                )

            self.warmed_up = True
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.info(
                "Embedding engine warmup complete",
                extra={
                    "stage": "embedding_warmup",
                    "latency_ms": elapsed_ms,
                    "metadata": {
                        "mode": self.mode,
                        "dimension": self.dimension,
                    },
                },
            )
            return self.status()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of non-empty strings into L2-normalized vectors."""
        if not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("texts must be a non-empty list of non-blank strings.")

        if not self.warmed_up:
            self.warmup()

        cleaned = [t.strip() for t in texts]
        if self.mode == "local_hf" and self._model is not None:
            encoded = self._model.encode(cleaned, normalize_embeddings=True)
            vectors = [[float(x) for x in row] for row in encoded]
        else:
            vectors = [_hash_embed(text, dimension=self.dimension) for text in cleaned]

        for vec in vectors:
            if len(vec) != self.dimension:
                raise EmbeddingError(
                    f"Embedding dimension mismatch: expected {self.dimension}, got {len(vec)}."
                )

        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single non-empty search query into a normalized vector."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        return self.embed_texts([query.strip()])[0]


@lru_cache(maxsize=1)
def get_embedding_engine() -> EmbeddingEngine:
    """Return the cached EmbeddingEngine singleton."""
    return EmbeddingEngine()
