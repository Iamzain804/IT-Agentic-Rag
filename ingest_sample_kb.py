"""CLI entrypoint to ingest Nova Retail IT knowledge base documents into the vector store."""

from __future__ import annotations

import argparse
import asyncio

from app.core.logging import setup_logging
from app.rag.ingestion import ingest_directory
from app.rag.vectorstore import VectorStoreClient, get_vector_store


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for knowledge base ingestion and optional smoke query."""
    parser = argparse.ArgumentParser(
        description="Ingest Nova Retail IT KB documents into Pinecone or local memory."
    )
    parser.add_argument(
        "--dir",
        default="data/sample_kb",
        help="Directory containing .md, .txt, or .pdf KB documents.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force local in-memory vector store for offline dry runs.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional test query to execute after ingestion and print top-2 matches.",
    )
    return parser.parse_args()


def main() -> None:
    """Run KB ingestion and optional post-ingestion similarity query."""
    setup_logging()
    args = parse_args()

    chunks = ingest_directory(args.dir)
    store = VectorStoreClient(force_local=True) if args.local else get_vector_store()
    result = store.upsert_chunks(chunks)

    print(
        f"Ingested {result['upserted']} chunks into backend='{result['backend']}' "
        f"(namespace='{result['namespace']}')."
    )

    if args.query:
        hits = asyncio.run(store.aquery(args.query, top_k=2))
        print(f"Top {len(hits)} matches for query: {args.query!r}")
        for idx, hit in enumerate(hits, start=1):
            print(f"  {idx}. [{hit.score:.4f}] {hit.source} | {hit.title}")


if __name__ == "__main__":
    main()
