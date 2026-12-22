"""Resilient Pinecone vector store client with strict timeouts and local cosine fallback."""

from __future__ import annotations

import asyncio
import time
from functools import lru_cache
from typing import Any, Literal

from app.agents.state import RetrievedChunk
from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.middleware import StageTimeoutError, run_with_timeout
from app.rag.embeddings import EmbeddingEngine, cosine_similarity, get_embedding_engine
from app.rag.ingestion import DocumentChunk
from app.rag.reranker import RerankerEngine, get_reranker

logger = get_logger(__name__)

VectorBackendMode = Literal["pinecone", "local_memory"]


class VectorStoreError(RuntimeError):
    """Raised when vector store indexing, upsert, query, or delete fails."""


class VectorStoreClient:
    """Unified vector store supporting Pinecone free-tier and local in-memory fallback."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine | None = None,
        force_local: bool = False,
        reranker: RerankerEngine | None = None,
    ) -> None:
        self._settings = get_settings()
        self.index_name: str = self._settings.PINECONE_INDEX_NAME
        self.default_namespace: str = self._settings.PINECONE_NAMESPACE
        self.dimension: int = self._settings.EMBEDDING_DIMENSION
        self.embedding_engine: EmbeddingEngine = embedding_engine or get_embedding_engine()
        self.reranker: RerankerEngine = reranker or get_reranker()
        self._local_store: dict[str, dict[str, dict[str, Any]]] = {}
        self._pc_index: Any = None
        self._pinecone_cls: Any = None
        self._serverless_spec_cls: Any = None
        self.mode: VectorBackendMode = "local_memory"

        if not force_local and self._settings.is_pinecone_configured:
            try:
                from pinecone import Pinecone, ServerlessSpec

                self._pinecone_cls = Pinecone
                self._serverless_spec_cls = ServerlessSpec
                self.mode = "pinecone"
            except Exception as exc:
                logger.warning(
                    "Pinecone SDK unavailable; using local_memory vector store",
                    extra={
                        "stage": "vectorstore_init_fallback",
                        "metadata": {"error": str(exc)},
                    },
                )

    def _ensure_pinecone_index(self) -> Any:
        """Lazily connect to Pinecone and auto-create the serverless cosine index if absent."""
        if self._pc_index is not None:
            return self._pc_index

        if self._pinecone_cls is None or self._serverless_spec_cls is None:
            raise VectorStoreError("Pinecone client is not initialized.")

        try:
            pc = self._pinecone_cls(
                api_key=self._settings.PINECONE_API_KEY.get_secret_value()
            )
            existing = pc.list_indexes()
            existing_names = (
                set(existing.names())
                if hasattr(existing, "names")
                else {item["name"] for item in existing}
            )

            if self.index_name not in existing_names:
                pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=self._serverless_spec_cls(cloud="aws", region="us-east-1"),
                )
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    desc = pc.describe_index(self.index_name)
                    status = getattr(desc, "status", None) or {}
                    if isinstance(status, dict) and status.get("ready"):
                        break
                    if getattr(status, "ready", False):
                        break
                    time.sleep(0.5)

            self._pc_index = pc.Index(self.index_name)
            return self._pc_index
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize Pinecone index '{self.index_name}': {exc}") from exc

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Embed and upsert document chunks idempotently into Pinecone or local memory."""
        ns = namespace or self.default_namespace
        if not chunks:
            return {"upserted": 0, "namespace": ns, "backend": self.mode}

        start = time.perf_counter()
        vectors = self.embedding_engine.embed_texts([chunk.content for chunk in chunks])

        if self.mode == "pinecone":
            index = self._ensure_pinecone_index()
            records = [
                {
                    "id": chunk.chunk_id,
                    "values": vec,
                    "metadata": {**chunk.metadata, "content": chunk.content},
                }
                for chunk, vec in zip(chunks, vectors)
            ]
            try:
                for batch_start in range(0, len(records), 50):
                    index.upsert(
                        vectors=records[batch_start : batch_start + 50],
                        namespace=ns,
                    )
            except Exception as exc:
                raise VectorStoreError(f"Pinecone upsert failed: {exc}") from exc
        else:
            bucket = self._local_store.setdefault(ns, {})
            for chunk, vec in zip(chunks, vectors):
                bucket[chunk.chunk_id] = {
                    "vector": vec,
                    "metadata": {**chunk.metadata, "content": chunk.content},
                }

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Upserted chunks into vector store",
            extra={
                "stage": "vectorstore_upsert",
                "latency_ms": elapsed_ms,
                "metadata": {
                    "backend": self.mode,
                    "upserted": len(chunks),
                    "namespace": ns,
                },
            },
        )
        return {"upserted": len(chunks), "namespace": ns, "backend": self.mode}

    @staticmethod
    def _to_retrieved_chunk(
        chunk_id: str,
        raw_score: float,
        metadata: dict[str, Any],
    ) -> RetrievedChunk:
        clamped_score = max(0.0, min(1.0, float(raw_score)))
        return RetrievedChunk(
            chunk_id=chunk_id,
            source=str(metadata.get("source", "")),
            title=str(metadata.get("title", "")),
            content=str(metadata.get("content", "")),
            score=round(clamped_score, 6),
            origin="kb",
        )

    def _search_local_sync(
        self,
        query_vec: list[float],
        top_k: int,
        namespace: str,
    ) -> list[RetrievedChunk]:
        bucket = self._local_store.get(namespace, {})
        hits: list[RetrievedChunk] = []
        for chunk_id, entry in bucket.items():
            score = cosine_similarity(query_vec, entry["vector"])
            hits.append(self._to_retrieved_chunk(chunk_id, score, entry["metadata"]))
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    def _search_pinecone_sync(
        self,
        query_vec: list[float],
        top_k: int,
        namespace: str,
    ) -> list[RetrievedChunk]:
        index = self._ensure_pinecone_index()
        response = index.query(
            vector=query_vec,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
        )
        matches = (
            response.get("matches", [])
            if isinstance(response, dict)
            else getattr(response, "matches", []) or []
        )
        hits: list[RetrievedChunk] = []
        for match in matches:
            if isinstance(match, dict):
                chunk_id = str(match.get("id", ""))
                score = float(match.get("score", 0.0))
                meta = match.get("metadata") or {}
            else:
                chunk_id = str(getattr(match, "id", ""))
                score = float(getattr(match, "score", 0.0))
                meta = getattr(match, "metadata", None) or {}
            hits.append(self._to_retrieved_chunk(chunk_id, score, meta))
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits

    async def aquery(
        self,
        query: str,
        top_k: int | None = None,
        namespace: str | None = None,
        timeout_seconds: float | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Run a bounded-timeout semantic vector query with optional 2-stage reranking."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        k = top_k if top_k is not None else self._settings.RETRIEVAL_TOP_K
        candidate_k = min(k * 2, 20) if use_reranker else k
        ns = namespace or self.default_namespace
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.PINECONE_TIMEOUT_SECONDS
        )

        cleaned_query = query.strip()
        query_vec = await asyncio.to_thread(self.embedding_engine.embed_query, cleaned_query)

        search_fn = (
            self._search_pinecone_sync if self.mode == "pinecone" else self._search_local_sync
        )
        try:
            candidates, elapsed_ms = await run_with_timeout(
                asyncio.to_thread(search_fn, query_vec, candidate_k, ns),
                timeout_seconds=timeout,
                stage_name="pinecone_query",
            )
        except StageTimeoutError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Vector query failed in '{self.mode}' mode: {exc}") from exc

        if use_reranker and candidates:
            results = await asyncio.to_thread(self.reranker.rerank, cleaned_query, candidates, k)
        else:
            candidates.sort(key=lambda item: item.score, reverse=True)
            results = candidates[:k]

        top_score = round(results[0].score, 4) if results else 0.0
        logger.info(
            "Completed vector store query",
            extra={
                "stage": "vectorstore_query",
                "latency_ms": round(elapsed_ms, 2),
                "metadata": {
                    "backend": self.mode,
                    "matches": len(results),
                    "top_score": top_score,
                },
            },
        )
        return results

    def delete_by_source(self, source: str, namespace: str | None = None) -> int:
        """Delete all vectors matching a source filename in the target namespace."""
        ns = namespace or self.default_namespace
        if self.mode == "pinecone":
            index = self._ensure_pinecone_index()
            try:
                index.delete(filter={"source": {"$eq": source}}, namespace=ns)
            except Exception as exc:
                raise VectorStoreError(f"Pinecone delete_by_source failed: {exc}") from exc
            logger.info(
                "Submitted Pinecone delete by source filter",
                extra={
                    "stage": "vectorstore_delete",
                    "metadata": {"backend": self.mode, "source": source, "namespace": ns},
                },
            )
            return 1

        bucket = self._local_store.get(ns, {})
        matching_ids = [
            cid for cid, entry in bucket.items() if entry["metadata"].get("source") == source
        ]
        for cid in matching_ids:
            del bucket[cid]

        logger.info(
            "Deleted source vectors from local_memory store",
            extra={
                "stage": "vectorstore_delete",
                "metadata": {
                    "backend": self.mode,
                    "source": source,
                    "namespace": ns,
                    "deleted": len(matching_ids),
                },
            },
        )
        return len(matching_ids)

    def stats(self) -> dict[str, Any]:
        """Return non-sensitive vector store backend metadata and local counts."""
        local_count = sum(len(ns_map) for ns_map in self._local_store.values())
        return {
            "backend": self.mode,
            "index_name": self.index_name,
            "namespace": self.default_namespace,
            "local_vectors_count": local_count,
        }


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStoreClient:
    """Return the cached VectorStoreClient singleton."""
    return VectorStoreClient()
