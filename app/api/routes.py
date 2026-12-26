"""FastAPI v1 endpoints for OAuth2 auth, guarded chat/SSE, Document CRUD, audit, and system status."""

from __future__ import annotations

import asyncio
import hmac
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from app.agents.graph import run_agentic_rag
from app.agents.store_backend import PersistentStoreBackend, get_store_backend
from app.core.config import get_settings
from app.core.llm_factory import provider_routing_summary
from app.core.logging import get_request_id
from app.core.security import (
    TokenPayload,
    create_access_token,
    get_optional_user,
    require_admin,
)
from app.evals.judge_agent import judge_interaction
from app.rag.ingestion import SUPPORTED_EXTENSIONS, IngestionError, ingest_file
from app.rag.vectorstore import VectorStoreClient, get_vector_store
from app.services.audit import AuditService, get_audit_service

router = APIRouter(prefix="/api/v1", tags=["copilot-v1"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_SAMPLE_KB_DIR = Path("data/sample_kb")
_UPLOADS_DIR = Path("data/uploads")


class TokenResponse(BaseModel):
    """OAuth2 Bearer token response."""

    access_token: str
    token_type: str = "bearer"
    role: Literal["employee", "admin"]
    expires_in: int


class ChatRequest(BaseModel):
    """Employee IT support query payload."""

    query: str
    thread_id: str = "default"


class ChatResponse(BaseModel):
    """Synchronous guarded Agentic RAG response payload."""

    request_id: str
    thread_id: str
    answer: str
    source_type: str
    citations: list[str] = Field(default_factory=list)
    active_skills: list[str] = Field(default_factory=list)
    todos: list[str] = Field(default_factory=list)
    retry_count: int = 0
    latency: dict[str, Any] = Field(default_factory=dict)
    guardrails: dict[str, Any] = Field(default_factory=dict)


class DocumentInfo(BaseModel):
    """Knowledge base or uploaded document metadata."""

    filename: str
    location: Literal["sample_kb", "uploads"]
    file_type: str
    size_bytes: int


class DocumentListResponse(BaseModel):
    """List of indexed/uploaded KB documents."""

    count: int
    documents: list[DocumentInfo] = Field(default_factory=list)


class IngestResponse(BaseModel):
    """Result of uploading and embedding a KB document."""

    status: str
    filename: str
    namespace: str
    chunks_upserted: int
    backend: str


class UpdateDocResponse(BaseModel):
    """Result of replacing an existing KB document."""

    status: str
    filename: str
    namespace: str
    deleted_old_chunks: int
    chunks_upserted: int
    backend: str


class DeleteDocResponse(BaseModel):
    """Result of deleting a KB document from vector store and uploads."""

    status: str
    filename: str
    namespace: str
    deleted_chunks: int
    file_removed: bool


def _get_store(request: Request) -> VectorStoreClient:
    return getattr(request.app.state, "vector_store", None) or get_vector_store()


def _get_audit(request: Request) -> AuditService:
    return getattr(request.app.state, "audit_service", None) or get_audit_service()


def _get_store_backend(request: Request) -> PersistentStoreBackend:
    return getattr(request.app.state, "store_backend", None) or get_store_backend()


def _get_llm_invoker(request: Request) -> Callable[..., Any] | None:
    return getattr(request.app.state, "llm_invoker", None)


def _get_web_search_fn(request: Request) -> Callable[..., Any] | None:
    return getattr(request.app.state, "web_search_fn", None)


def _sanitize_filename(raw_name: str | None) -> str:
    candidate = Path(raw_name or "").name.strip()
    if not candidate or candidate in {".", ".."} or "\x00" in candidate:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document filename.",
        )
    if "/" in candidate or "\\" in candidate:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal is not permitted in filename.",
        )
    suffix = Path(candidate).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    return candidate


async def _read_bounded_upload(upload: UploadFile) -> bytes:
    raw_bytes = await upload.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return raw_bytes


def _scan_documents() -> list[DocumentInfo]:
    docs: list[DocumentInfo] = []
    for location, base_dir in (("sample_kb", _SAMPLE_KB_DIR), ("uploads", _UPLOADS_DIR)):
        if not base_dir.is_dir():
            continue
        for file_path in sorted(base_dir.iterdir()):
            if not file_path.is_file():
                continue
            suffix = file_path.suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            docs.append(
                DocumentInfo(
                    filename=file_path.name,
                    location=location,  # type: ignore[arg-type]
                    file_type=suffix.lstrip("."),
                    size_bytes=file_path.stat().st_size,
                )
            )
    return docs


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _background_eval_and_audit(
    audit_service: AuditService,
    state: dict[str, Any],
) -> None:
    """Run 4-type Judge evaluation and SQLite audit logging off the user latency path."""
    try:
        scorecard = await judge_interaction(state, eval_case=None)
        state["eval_scorecard"] = {
            "overall_score": scorecard.overall_score,
            "passed_gate": scorecard.passed_gate,
            "root_cause_rule": scorecard.root_cause_rule,
        }
    except Exception as exc:
        state["eval_scorecard"] = {
            "overall_score": 0.0,
            "passed_gate": False,
            "root_cause_rule": f"Online eval error: {exc}",
        }
    await asyncio.to_thread(audit_service.log_from_agent_state, state)


@router.post("/auth/token", response_model=TokenResponse)
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
) -> TokenResponse:
    """Issue an HS256 OAuth2 Bearer JWT for admin or employee accounts."""
    admin_secret = get_settings().ADMIN_API_KEY.get_secret_value()
    role: Literal["employee", "admin"]

    if form_data.username == "admin" and hmac.compare_digest(form_data.password, admin_secret):
        role = "admin"
    elif form_data.username.startswith("emp") and bool(form_data.password):
        role = "employee"
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = create_access_token(subject=form_data.username, role=role, expires_seconds=3600)
    return TokenResponse(access_token=token, role=role, expires_in=3600)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user: TokenPayload | None = Depends(get_optional_user),
) -> ChatResponse:
    """Execute the guarded Agentic RAG pipeline and persist audit logs in BackgroundTasks."""
    audit = _get_audit(request)
    final_state = await run_agentic_rag(
        query=payload.query,
        thread_id=payload.thread_id,
        request_id=get_request_id(),
        vector_store=_get_store(request),
        store_backend=_get_store_backend(request),
        llm_invoker=_get_llm_invoker(request),
        web_search_fn=_get_web_search_fn(request),
    )

    background_tasks.add_task(_background_eval_and_audit, audit, dict(final_state))

    return ChatResponse(
        request_id=str(final_state.get("request_id") or get_request_id()),
        thread_id=str(final_state.get("thread_id") or payload.thread_id),
        answer=str(final_state.get("final_answer") or ""),
        source_type=str(final_state.get("source_type") or "kb"),
        citations=list(final_state.get("citations") or []),
        active_skills=list(final_state.get("active_skills") or []),
        todos=list(final_state.get("todos") or []),
        retry_count=int(final_state.get("retry_count", 0)),
        latency=dict(final_state.get("latency") or {}),
        guardrails={
            "input": final_state.get("input_guard") or {},
            "output": final_state.get("output_guard") or {},
            "actor": user.sub if user else "anonymous",
        },
    )


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user: TokenPayload | None = Depends(get_optional_user),
) -> StreamingResponse:
    """Stream live status stages, response tokens, and completion metadata over SSE."""
    store = _get_store(request)
    store_backend = _get_store_backend(request)
    audit = _get_audit(request)
    llm_invoker = _get_llm_invoker(request)
    web_search_fn = _get_web_search_fn(request)
    req_id = get_request_id()

    async def event_generator() -> AsyncIterator[str]:
        yield _sse_event("status", {"stage": "input_guard", "message": "Checking guardrails..."})
        yield _sse_event("status", {"stage": "retrieve", "message": "Searching Nova Retail KB..."})

        final_state = await run_agentic_rag(
            query=payload.query,
            thread_id=payload.thread_id,
            request_id=req_id,
            vector_store=store,
            store_backend=store_backend,
            llm_invoker=llm_invoker,
            web_search_fn=web_search_fn,
        )
        background_tasks.add_task(_background_eval_and_audit, audit, dict(final_state))

        yield _sse_event("status", {"stage": "verify", "message": "Verifying groundedness..."})

        answer = str(final_state.get("final_answer") or "")
        words = answer.split(" ")
        for idx in range(0, len(words), 4):
            chunk = " ".join(words[idx : idx + 4])
            if idx + 4 < len(words):
                chunk += " "
            yield _sse_event("token", {"token": chunk})

        yield _sse_event(
            "done",
            {
                "request_id": str(final_state.get("request_id") or req_id),
                "thread_id": str(final_state.get("thread_id") or payload.thread_id),
                "source_type": str(final_state.get("source_type") or "kb"),
                "citations": list(final_state.get("citations") or []),
                "todos": list(final_state.get("todos") or []),
                "latency": dict(final_state.get("latency") or {}),
                "actor": user.sub if user else "anonymous",
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=background_tasks,
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    namespace: str | None = Form(default=None),
    admin: TokenPayload = Depends(require_admin),
) -> IngestResponse:
    """Admin-only document upload: validate, store in data/uploads, chunk, embed, and upsert."""
    safe_name = _sanitize_filename(file.filename)
    raw_bytes = await _read_bounded_upload(file)

    _UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = _UPLOADS_DIR / safe_name
    await asyncio.to_thread(target_path.write_bytes, raw_bytes)

    try:
        chunks = await asyncio.to_thread(ingest_file, target_path)
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    store = _get_store(request)
    upsert_res = await asyncio.to_thread(store.upsert_chunks, chunks, namespace)
    return IngestResponse(
        status="ingested",
        filename=safe_name,
        namespace=str(upsert_res["namespace"]),
        chunks_upserted=int(upsert_res["upserted"]),
        backend=str(upsert_res["backend"]),
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    admin: TokenPayload = Depends(require_admin),
) -> DocumentListResponse:
    """Admin-only listing of sample KB and uploaded documents."""
    docs = await asyncio.to_thread(_scan_documents)
    return DocumentListResponse(count=len(docs), documents=docs)


@router.put("/documents/{source_name}", response_model=UpdateDocResponse)
async def update_document(
    source_name: str,
    request: Request,
    file: UploadFile = File(...),
    namespace: str | None = Form(default=None),
    admin: TokenPayload = Depends(require_admin),
) -> UpdateDocResponse:
    """Admin-only document replacement: delete old vectors, re-ingest, and upsert."""
    safe_name = _sanitize_filename(source_name)
    if file.filename:
        _sanitize_filename(file.filename)
    raw_bytes = await _read_bounded_upload(file)

    store = _get_store(request)
    deleted_old = await asyncio.to_thread(store.delete_by_source, safe_name, namespace)

    _UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = _UPLOADS_DIR / safe_name
    await asyncio.to_thread(target_path.write_bytes, raw_bytes)

    try:
        chunks = await asyncio.to_thread(ingest_file, target_path)
    except IngestionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    upsert_res = await asyncio.to_thread(store.upsert_chunks, chunks, namespace)
    return UpdateDocResponse(
        status="updated",
        filename=safe_name,
        namespace=str(upsert_res["namespace"]),
        deleted_old_chunks=deleted_old,
        chunks_upserted=int(upsert_res["upserted"]),
        backend=str(upsert_res["backend"]),
    )


@router.delete("/documents/{source_name}", response_model=DeleteDocResponse)
async def delete_document(
    source_name: str,
    request: Request,
    namespace: str | None = Query(default=None),
    admin: TokenPayload = Depends(require_admin),
) -> DeleteDocResponse:
    """Admin-only deletion of document vectors and uploaded file."""
    safe_name = _sanitize_filename(source_name)
    store = _get_store(request)
    deleted = await asyncio.to_thread(store.delete_by_source, safe_name, namespace)

    upload_path = _UPLOADS_DIR / safe_name
    file_removed = False
    if upload_path.is_file():
        await asyncio.to_thread(upload_path.unlink)
        file_removed = True

    return DeleteDocResponse(
        status="deleted",
        filename=safe_name,
        namespace=namespace or store.default_namespace,
        deleted_chunks=deleted,
        file_removed=file_removed,
    )


@router.get("/audit")
async def get_audit_logs(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    source_type: str | None = Query(default=None),
    admin: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    """Admin-only audit log query and aggregate ops summary."""
    audit = _get_audit(request)
    summary = await asyncio.to_thread(audit.summary_stats)
    records = await asyncio.to_thread(audit.list_recent, limit, source_type)
    return {
        "summary": summary,
        "records": [record.model_dump() for record in records],
    }


@router.get("/system/status")
async def get_system_status(
    request: Request,
    admin: TokenPayload = Depends(require_admin),
) -> dict[str, Any]:
    """Admin-only non-secret runtime diagnostics."""
    return {
        "llm_routing": provider_routing_summary(),
        "vectorstore": _get_store(request).stats(),
        "store_backend": _get_store_backend(request).stats(),
        "latency_metrics": request.app.state.latency_metrics.snapshot(),
    }
