"""FastAPI server for chunk-free document ingestion, indexing, and retrieval.

Supports both programmatic creation (:func:`create_app`) and direct ASGI launch::

    uvicorn ar.server:app --host 0.0.0.0 --port 8000

Environment variables (used when launched directly via ``uvicorn ar.server:app``):
  - ``AR_KB_DIR``: knowledge-base directory (default: ``kb``)
  - ``AR_COLBERT_DIR``: built ColBERT checkpoint dir (default: ``models/built/colbert``)
  - ``AR_RERANKER_DIR``: built opt-in reranker dir (default: ``models/built/reranker``)
  - ``AR_ENCODE_DEVICE``: ``auto`` | ``cuda`` | ``cpu`` (default: ``auto``)
  - ``AR_N_THREADS``: CPU threads for ONNX/AVX2 serving (default: ``8``)
  - ``AR_PRELOAD_RERANKER``: ``1`` to preload Stage-2 reranker at startup (default: ``0``)
  - ``AR_PRELOAD_RERANKER_DEVICE``: ``cpu`` | ``cuda`` | ``auto`` (default: ``cpu``)
  - ``AR_PDF_PARSER``: ``auto`` | ``liteparse`` | ``pymupdf`` (default: ``auto``)
  - ``AR_PDF_OCR``: ``1`` to enable LiteParse OCR for scanned PDFs (default: ``0``)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from ar.engine import (
    SUPPORTED_EXTENSIONS,
    DocumentExtractionError,
    DocumentRetrievalEngine,
    ModelNotReadyError,
)

# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class TextIngestRequest(BaseModel):
    title: str = Field(default="document.txt", min_length=1, max_length=256)
    text: str = Field(..., min_length=1, description="Raw document text (plain text or Markdown).")
    doc_id: str | None = Field(default=None, description="Optional custom document ID.")
    rebuild: bool = Field(default=True, description="Rebuild serving index immediately.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DirectoryIngestRequest(BaseModel):
    path: str = Field(..., min_length=1, description="Server-side directory path to ingest.")
    recursive: bool = Field(default=True)
    extensions: list[str] | None = Field(
        default=None,
        description="Optional list of file extensions (defaults to all supported extensions).",
    )
    rebuild: bool = Field(default=True)


class QueryOptions(BaseModel):
    budget_tokens: int = Field(default=2048, ge=64, le=16384)
    top_k: int | None = Field(default=None, ge=1, le=200)
    use_reranker: bool = Field(
        default=False,
        description="Opt-in Stage-2 distilled cross-encoder reranker (disabled by default).",
    )
    reranker_device: Literal["cpu", "cuda", "auto"] = Field(
        default="cpu",
        description="Device for opt-in Stage-2 reranker ('cpu' ONNX INT8 or 'cuda' fp16/bf16).",
    )
    reranker_top_k: int = Field(default=48, ge=1, le=160)
    reranker_max_length: int = Field(default=320, ge=64, le=1024)
    s1_weight: float = Field(default=0.45, ge=0.0, le=5.0)
    lam: float = Field(default=0.5, ge=0.0, le=5.0)
    doc_ids: list[str] | None = Field(
        default=None, description="Optional whitelist of doc_ids to search within."
    )
    include_page_markers: bool = Field(default=False)
    complete_units: bool = Field(
        default=True,
        description=(
            "Expand returned spans to complete logical units (full tables, lists, code blocks, "
            "paragraphs) instead of fixed token slices."
        ),
    )
    max_unit_tokens: int | None = Field(
        default=None,
        ge=64,
        le=16384,
        description="Optional max tokens for a single expanded logical unit (e.g. giant table).",
    )


class QueryRequest(QueryOptions):
    query: str = Field(..., min_length=1, description="Natural-language query.")


class BatchQueryRequest(QueryOptions):
    queries: list[str] = Field(..., min_length=1, max_length=128)


class PassageResponse(BaseModel):
    rank: int
    doc_id: str
    filename: str
    text: str
    n_tokens: int
    char_start: int
    char_end: int
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str = ""
    unit_types: list[str] = Field(default_factory=list)


class QueryResponse(BaseModel):
    query: str
    passages: list[PassageResponse]
    total_tokens: int
    used_reranker: bool
    reranker_device: str | None
    doc_count: int
    latency_ms: dict[str, float]


class BatchQueryResponse(BaseModel):
    results: list[QueryResponse]


class DocumentResponse(BaseModel):
    doc_id: str
    filename: str
    sha256: str
    n_chars: int
    n_tokens: int
    n_pages: int
    source_path: str | None = None
    created_at: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(BaseModel):
    count: int
    documents: list[DocumentResponse]


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------


def _build_engine_from_env() -> DocumentRetrievalEngine:
    return DocumentRetrievalEngine(
        kb_dir=os.environ.get("AR_KB_DIR", "kb"),
        colbert_dir=os.environ.get("AR_COLBERT_DIR") or None,
        reranker_dir=os.environ.get("AR_RERANKER_DIR") or None,
        encode_device=os.environ.get("AR_ENCODE_DEVICE", "auto"),
        n_threads=int(os.environ.get("AR_N_THREADS", "8")),
        preload_reranker=os.environ.get("AR_PRELOAD_RERANKER", "0").lower() in {"1", "true", "yes"},
        preload_reranker_device=os.environ.get("AR_PRELOAD_RERANKER_DEVICE", "cpu"),
        pdf_parser=os.environ.get("AR_PDF_PARSER", "auto"),
        pdf_ocr=os.environ.get("AR_PDF_OCR", "0").lower() in {"1", "true", "yes"},
    )


def _map_engine_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ModelNotReadyError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (DocumentExtractionError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Internal retrieval error: {exc}")


def create_app(
    engine: DocumentRetrievalEngine | None = None,
    *,
    manage_lifecycle: bool = False,
) -> FastAPI:
    """Create a configured FastAPI application bound to a :class:`DocumentRetrievalEngine`."""
    state: dict[str, DocumentRetrievalEngine | None] = {"engine": engine}

    def _get_engine() -> DocumentRetrievalEngine:
        eng = state["engine"]
        if eng is None:
            eng = _build_engine_from_env()
            state["engine"] = eng
        return eng

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            state["engine"] = _build_engine_from_env()
        try:
            yield
        finally:
            if (engine is None or manage_lifecycle) and state["engine"] is not None:
                state["engine"].close()
                state["engine"] = None

    app = FastAPI(
        title="Attention-Retrieval API",
        version="0.1.0",
        description=(
            "Chunk-free long-document retrieval engine (100% CPU Stage-1 Phase A + "
            "opt-in Stage-2 distilled multilingual reranker)."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root() -> str:
        st = _get_engine().stats()
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Attention-Retrieval API</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      max-width: 760px; margin: 48px auto; padding: 0 20px;
      color: #18181b; line-height: 1.5;
    }}
    code {{ background: #f4f4f5; padding: 2px 6px; border-radius: 4px; }}
    .card {{ border: 1px solid #e4e4e7; border-radius: 10px; padding: 18px 22px; margin: 18px 0; }}
    a {{ color: #2563eb; text-decoration: none; font-weight: 600; }}
    a:hover {{ text-decoration: underline; }}
  </style>
</head>
<body>
  <h1>Attention-Retrieval API</h1>
  <p>
    Chunk-free long-document indexing and querying server
    (Phase A CPU + opt-in Stage-2 reranker).
  </p>
  <div class="card">
    <strong>Knowledge Base Status</strong><br/>
    Documents: <code>{st['n_docs']}</code> &middot;
    Tokens: <code>{st['n_tokens']:,}</code> &middot;
    Index: <code>{st['index_mode']}</code> ({st['index_disk_mb']} MB)<br/>
    ColBERT ready: <code>{st['colbert_ready']}</code> &middot;
    Opt-in Reranker ready: <code>{st['reranker_ready']}</code>
  </div>
  <p>
    <a href="/docs">Open Swagger UI (/docs)</a> &middot;
    <a href="/redoc">ReDoc (/redoc)</a> &middot;
    <a href="/health">Health JSON (/health)</a> &middot;
    <a href="/documents">Documents (/documents)</a>
  </p>
</body>
</html>"""

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        st = _get_engine().stats()
        return {
            "status": "ok",
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
            **st,
        }

    @app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents() -> DocumentListResponse:
        docs = [DocumentResponse(**rec.to_dict()) for rec in _get_engine().list_documents()]
        return DocumentListResponse(count=len(docs), documents=docs)

    @app.get("/documents/{doc_id}", tags=["documents"])
    def get_document(
        doc_id: str,
        include_text: Annotated[bool, Query(description="Include full extracted text.")] = False,
    ) -> dict[str, Any]:
        doc = _get_engine().get_document(doc_id, include_text=include_text)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        return doc

    @app.post("/documents/upload", tags=["documents"])
    async def upload_documents(
        files: Annotated[
            list[UploadFile], File(description="One or more PDF, MD, HTML, or TXT files.")
        ],
        rebuild: Annotated[
            bool, Query(description="Rebuild serving index after upload.")
        ] = True,
        doc_id: Annotated[
            str | None,
            Query(
                description="Optional custom doc_id (allowed only when uploading a single file)."
            ),
        ] = None,
    ) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="At least one file must be uploaded.")
        if doc_id is not None and len(files) > 1:
            raise HTTPException(
                status_code=400,
                detail="Custom doc_id can only be used with a single uploaded file.",
            )

        payloads: list[tuple[str, bytes]] = []
        for uf in files:
            fname = uf.filename or "upload.txt"
            data = await uf.read()
            payloads.append((fname, data))

        def _ingest_all() -> dict[str, Any]:
            eng = _get_engine()
            uploaded: list[dict[str, Any]] = []
            errors: list[dict[str, str]] = []
            for fname, raw in payloads:
                try:
                    rec = eng.ingest_bytes(raw, filename=fname, doc_id=doc_id, rebuild=False)
                    uploaded.append(rec.to_dict())
                except ModelNotReadyError:
                    raise
                except Exception as exc:
                    errors.append({"filename": fname, "error": str(exc)})
            if not uploaded and errors:
                raise DocumentExtractionError(
                    f"No uploaded files could be ingested: {errors[0]['error']}"
                )
            idx_stats = eng.rebuild_index() if (rebuild and uploaded) else {}
            return {
                "uploaded_count": len(uploaded),
                "uploaded": uploaded,
                "errors": errors,
                "index": idx_stats,
            }

        try:
            return await run_in_threadpool(_ingest_all)
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    @app.post("/documents/text", tags=["documents"])
    def ingest_text(req: TextIngestRequest) -> dict[str, Any]:
        try:
            eng = _get_engine()
            rec = eng.ingest_text(
                req.text,
                title=req.title,
                doc_id=req.doc_id,
                rebuild=req.rebuild,
                metadata=req.metadata,
            )
            return {"document": rec.to_dict(), "stats": eng.stats()}
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    @app.post("/documents/ingest-dir", tags=["documents"])
    def ingest_directory(req: DirectoryIngestRequest) -> dict[str, Any]:
        try:
            return _get_engine().ingest_directory(
                req.path,
                recursive=req.recursive,
                extensions=req.extensions,
                rebuild=req.rebuild,
            )
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    @app.delete("/documents/{doc_id}", tags=["documents"])
    def delete_document(
        doc_id: str,
        rebuild: Annotated[bool, Query(description="Rebuild serving index after deletion.")] = True,
    ) -> dict[str, Any]:
        eng = _get_engine()
        deleted = eng.delete_document(doc_id, rebuild=rebuild)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        return {"deleted": doc_id, "stats": eng.stats()}

    @app.post("/index/rebuild", tags=["index"])
    def rebuild_index() -> dict[str, Any]:
        try:
            return _get_engine().rebuild_index()
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    @app.post("/models/unload-encoder", tags=["system"])
    def unload_encoder() -> dict[str, Any]:
        """Release PyTorch document encoder VRAM/RAM while keeping CPU query serving live."""
        eng = _get_engine()
        eng.unload_encoder()
        return {"status": "unloaded", "stats": eng.stats()}

    @app.post("/query", response_model=QueryResponse, tags=["query"])
    def query(req: QueryRequest) -> QueryResponse:
        try:
            res = _get_engine().query(
                req.query,
                budget_tokens=req.budget_tokens,
                top_k=req.top_k,
                use_reranker=req.use_reranker,
                reranker_device=req.reranker_device,
                reranker_top_k=req.reranker_top_k,
                reranker_max_length=req.reranker_max_length,
                s1_weight=req.s1_weight,
                lam=req.lam,
                doc_ids=req.doc_ids,
                include_page_markers=req.include_page_markers,
                complete_units=req.complete_units,
                max_unit_tokens=req.max_unit_tokens,
            )
            return QueryResponse(**res.to_dict())
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    @app.post("/query/batch", response_model=BatchQueryResponse, tags=["query"])
    def query_batch(req: BatchQueryRequest) -> BatchQueryResponse:
        try:
            results = _get_engine().query_batch(
                req.queries,
                budget_tokens=req.budget_tokens,
                top_k=req.top_k,
                use_reranker=req.use_reranker,
                reranker_device=req.reranker_device,
                reranker_top_k=req.reranker_top_k,
                reranker_max_length=req.reranker_max_length,
                s1_weight=req.s1_weight,
                lam=req.lam,
                doc_ids=req.doc_ids,
                include_page_markers=req.include_page_markers,
                complete_units=req.complete_units,
                max_unit_tokens=req.max_unit_tokens,
            )
            return BatchQueryResponse(results=[QueryResponse(**r.to_dict()) for r in results])
        except Exception as exc:
            raise _map_engine_error(exc) from exc

    return app


app = create_app()
