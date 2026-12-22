"""Idempotent, section-aware document ingestion and chunking for .md, .txt, and .pdf files."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
_H2_HEADING_RE = re.compile(r"^##\s+(.+)$")


class IngestionError(RuntimeError):
    """Raised when a document cannot be read, parsed, or chunked cleanly."""


class DocumentChunk(BaseModel):
    """Deterministic, Pinecone-safe document chunk produced by ingestion."""

    chunk_id: str
    source: str
    title: str
    content: str
    chunk_index: int = Field(ge=0)
    char_count: int = Field(gt=0)
    metadata: dict[str, str | int]


def _compute_chunk_id(source: str, chunk_index: int, content: str) -> str:
    """Compute a deterministic 16-char SHA-256 hex digest for idempotent upserts."""
    digest_input = f"{source}:{chunk_index}:{content[:120]}".encode("utf-8")
    return hashlib.sha256(digest_input).hexdigest()[:16]


def load_document(file_path: str | Path) -> tuple[str, str]:
    """Load UTF-8 text from .md, .txt, or .pdf files and return (text, file_type)."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file extension '{suffix or '<none>'}' for '{path.name}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if not path.is_file():
        raise IngestionError(f"Document file not found: '{path}'")

    file_type = suffix.lstrip(".")

    if suffix in {".md", ".txt"}:
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise IngestionError(f"Failed to read '{path}': {exc}") from exc
    else:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise IngestionError("pypdf package is required to ingest .pdf files.") from exc

        try:
            reader = PdfReader(str(path))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            raw_text = "\n\n".join(page for page in pages if page)
        except Exception as exc:
            raise IngestionError(f"Failed to extract text from PDF '{path}': {exc}") from exc

    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise IngestionError(f"Document '{path.name}' contains no extractable text.")

    return normalized, file_type


def _has_meaningful_body(lines: list[str]) -> bool:
    """Return True if lines contain content beyond a bare H1 title or divider."""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# ") or stripped == "---":
            continue
        return True
    return False


def _split_by_h2_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    """Split Markdown text into (section_title, section_body) tuples by ## headings."""
    sections: list[tuple[str, str]] = []
    current_title = default_title
    current_lines: list[str] = []

    for line in text.split("\n"):
        match = _H2_HEADING_RE.match(line.strip())
        if match:
            if _has_meaningful_body(current_lines):
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = match.group(1).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if _has_meaningful_body(current_lines):
        sections.append((current_title, "\n".join(current_lines).strip()))

    if not sections and text.strip():
        sections.append((default_title, text.strip()))

    return sections


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Locate a clean paragraph, sentence, line, or word boundary before max_end."""
    min_search = start + max(1, (max_end - start) // 2)
    window = text[min_search:max_end]

    for sep, offset in (
        ("\n\n", 2),
        (". ", 1),
        ("? ", 1),
        ("! ", 1),
        ("\n", 1),
        (" ", 0),
    ):
        pos = window.rfind(sep)
        if pos != -1:
            return min_search + pos + offset

    return max_end


def _split_section_text(
    section_text: str,
    title: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split an oversized section cleanly with overlap and section-context headers."""
    cleaned = section_text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(total_len, start + chunk_size)
        if end < total_len:
            cut = _find_split_point(cleaned, start, end)
            if cut <= start:
                cut = end
        else:
            cut = total_len

        piece = cleaned[start:cut].strip()
        if piece:
            if len(pieces) > 0 and not piece.startswith(f"## {title}"):
                piece = f"[Section: {title}]\n{piece}"
            pieces.append(piece)

        if cut >= total_len:
            break

        next_start = max(start + 1, cut - chunk_overlap)
        while next_start < cut and not cleaned[next_start - 1].isspace():
            next_start += 1
        if next_start >= cut:
            next_start = max(start + 1, cut - chunk_overlap)
        start = next_start

    return pieces


def chunk_document(
    text: str,
    source: str,
    file_type: str = "md",
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Chunk text deterministically by ## sections with bounded overlap."""
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise IngestionError(
            f"Invalid chunk parameters: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}. "
            "Require chunk_size > chunk_overlap >= 0."
        )

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise IngestionError(f"Cannot chunk empty document '{source}'.")

    default_title = Path(source).stem
    sections = _split_by_h2_sections(normalized, default_title=default_title)

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for title, section_body in sections:
        for piece in _split_section_text(section_body, title, chunk_size, chunk_overlap):
            content = piece.strip()
            if not content:
                continue
            chunk_id = _compute_chunk_id(source, chunk_index, content)
            char_count = len(content)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source=source,
                    title=title,
                    content=content,
                    chunk_index=chunk_index,
                    char_count=char_count,
                    metadata={
                        "source": source,
                        "title": title,
                        "chunk_index": chunk_index,
                        "file_type": file_type,
                        "char_count": char_count,
                    },
                )
            )
            chunk_index += 1

    if not chunks:
        raise IngestionError(f"No chunks produced for document '{source}'.")

    return chunks


def ingest_file(
    file_path: str | Path,
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Load and deterministically chunk a single .md, .txt, or .pdf document."""
    path = Path(file_path)
    text, file_type = load_document(path)
    return chunk_document(
        text=text,
        source=path.name,
        file_type=file_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def ingest_directory(
    directory_path: str | Path = "data/sample_kb",
    chunk_size: int = 650,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Walk sorted supported files in directory_path and return all chunks."""
    start = time.perf_counter()
    dir_path = Path(directory_path)
    if not dir_path.is_dir():
        raise IngestionError(f"Knowledge base directory not found: '{dir_path}'")

    files = sorted(
        p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise IngestionError(f"No supported KB files found in '{dir_path}'.")

    all_chunks: list[DocumentChunk] = []
    for file_path in files:
        all_chunks.extend(
            ingest_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    logger.info(
        "Completed directory ingestion",
        extra={
            "stage": "rag_ingestion",
            "latency_ms": elapsed_ms,
            "metadata": {"files": len(files), "chunks": len(all_chunks)},
        },
    )
    return all_chunks
