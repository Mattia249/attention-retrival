"""Production Python API for chunk-free document indexing and querying.

Provides :class:`DocumentRetrievalEngine`, a self-contained, persistent knowledge-base engine
combining:
  - Native PDF (``pymupdf``), Markdown, and plain-text ingestion with page bounds & layout headings.
  - Incremental per-document caching of chunk-free ColBERT token embeddings (``mLateOn`` + WiSE-FT).
  - Compact 2-bit FastPlaid + zero-decompression AVX2 ADC Stage-1 search (100% CPU, Phase A).
  - Multi-field ``DocRouterBM25F`` + ``ContextualPassageBM25`` lexical-semantic hybrid routing.
  - Opt-in Stage-2 distilled multilingual cross-encoder reranker (CPU ONNX INT8 or GPU fp16/bf16),
    disabled by default so callers choose the latency/quality profile per query.
"""

from __future__ import annotations

import bisect
import gc
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cr.logical_units import (
    LogicalUnit,
    delimited_to_markdown,
    html_to_markdown,
    is_liteparse_available,
    pack_complete_logical_units,
    parse_logical_units_from_text,
    parse_pdf_liteparse,
    strip_page_markers_clean,
    units_to_table_metas,
)
from cr.search import colbert_long as CL
from cr.search.doc_router import (
    ContextualPassageBM25,
    DocRouterBM25F,
    log_softmax_prior,
)
from cr.search.reranker_cpu import (
    OnnxCrossEncoderReranker,
    RerankerFusionConfig,
    TorchCrossEncoderReranker,
    build_doc_headers_cache,
    rerank_candidates_fused,
)
from cr.search.submodular_decoder import PhaseAConfig
from cr.train import data as D
from cr.train import fast_eval as E

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLBERT_DIR = REPO_ROOT / "models" / "built" / "colbert"
DEFAULT_RERANKER_DIR = REPO_ROOT / "models" / "built" / "reranker"

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".csv",
        ".tsv",
        ".json",
        ".log",
        ".html",
        ".htm",
    }
)

_PAGE_LINE_RE = re.compile(r"^\[\[(?:page|pagina)\s+\d+\]\]\s*\n?", re.IGNORECASE | re.MULTILINE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$", re.MULTILINE)
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_MIN_PLAID_TOKENS = 64
_VALID_PDF_PARSERS: frozenset[str] = frozenset({"auto", "liteparse", "pymupdf"})


class ModelNotReadyError(RuntimeError):
    """Raised when a required built checkpoint is missing from ``models/built/``."""


class DocumentExtractionError(ValueError):
    """Raised when a document cannot be extracted or contains no searchable text."""


@dataclass(frozen=True)
class PageBound:
    """Character range of a 1-indexed page inside a document's normalized text."""

    page: int
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, int]:
        return {"page": self.page, "char_start": self.char_start, "char_end": self.char_end}


@dataclass
class ExtractedDocument:
    """Normalized document text plus structural page, heading, and logical-unit metadata."""

    text: str
    filename: str
    n_pages: int
    page_bounds: list[PageBound] = field(default_factory=list)
    headings: list[tuple[int, int, str]] = field(default_factory=list)
    units: list[LogicalUnit] = field(default_factory=list)
    title: str = ""
    parser_used: str = ""


@dataclass(frozen=True)
class DocumentRecord:
    """Public metadata for an indexed document stored in the knowledge base."""

    doc_id: str
    filename: str
    sha256: str
    n_chars: int
    n_tokens: int
    n_pages: int
    source_path: str | None = None
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PassageHit:
    """Single retrieved passage returned by :meth:`DocumentRetrievalEngine.query`."""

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
    unit_types: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryResult:
    """Structured retrieval result with passages and per-stage latency telemetry."""

    query: str
    passages: list[PassageHit]
    total_tokens: int
    used_reranker: bool
    reranker_device: str | None
    doc_count: int
    latency_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "passages": [p.to_dict() for p in self.passages],
            "total_tokens": self.total_tokens,
            "used_reranker": self.used_reranker,
            "reranker_device": self.reranker_device,
            "doc_count": self.doc_count,
            "latency_ms": self.latency_ms,
        }


# ---------------------------------------------------------------------------
# Document extraction (PDF / Markdown / HTML / Plain Text)
# ---------------------------------------------------------------------------


def _normalize_text(raw: str) -> str:
    txt = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    # Collapse excessive vertical whitespace while keeping paragraph breaks
    txt = re.sub(r"\n{4,}", "\n\n\n", txt)
    return txt.strip()


def _extract_markdown_headings(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for m in _MD_HEADING_RE.finditer(text):
        h = " ".join(m.group(2).split())[:140]
        if len(h) >= 2:
            out.append((m.start(), m.end(), h))
    return out


def _extract_pdf_pymupdf_bytes(data: bytes, filename: str) -> ExtractedDocument:
    import pymupdf

    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to open PDF {filename!r}: {exc}") from exc

    parts: list[str] = []
    page_bounds: list[PageBound] = []
    headings: list[tuple[int, int, str]] = []
    cursor = 0
    n_pages = len(pdf)

    try:
        # First pass: estimate median body font size for lightweight heading detection
        font_sizes: list[float] = []
        page_dicts: list[dict[str, Any]] = []
        for page in pdf:
            d = page.get_text("dict")
            page_dicts.append(d)
            for blk in d.get("blocks", ()):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", ()):
                    for sp in line.get("spans", ()):
                        txt = str(sp.get("text", "")).strip()
                        sz = float(sp.get("size", 0.0))
                        if len(txt) >= 3 and sz > 0:
                            font_sizes.append(sz)
        med_font = float(np.median(font_sizes)) if font_sizes else 11.0
        hdr_thr = med_font * 1.15

        for p_idx, (page, p_dict) in enumerate(zip(pdf, page_dicts, strict=True), start=1):
            raw_page = _normalize_text(page.get_text("text"))
            if not raw_page:
                continue
            marker = f"[[page {p_idx}]]\n"
            if parts:
                parts.append("\n\n")
                cursor += 2
            page_start = cursor
            parts.append(marker)
            cursor += len(marker)
            body_start = cursor
            parts.append(raw_page)
            cursor += len(raw_page)
            page_bounds.append(PageBound(page=p_idx, char_start=page_start, char_end=cursor))

            # Collect candidate headings on this page
            search_from = 0
            for blk in p_dict.get("blocks", ()):
                if blk.get("type") != 0:
                    continue
                for line in blk.get("lines", ()):
                    spans = line.get("spans", ())
                    if not spans:
                        continue
                    line_txt = " ".join(str(sp.get("text", "")).strip() for sp in spans).strip()
                    if not (3 <= len(line_txt) <= 130):
                        continue
                    max_sz = max(float(sp.get("size", 0.0)) for sp in spans)
                    if max_sz >= hdr_thr:
                        pos = raw_page.find(line_txt[:40], search_from)
                        if pos >= 0:
                            headings.append(
                                (body_start + pos, body_start + pos + len(line_txt), line_txt[:140])
                            )
                            search_from = pos + len(line_txt[:40])
    finally:
        pdf.close()

    full_text = "".join(parts)
    if not full_text.strip():
        raise DocumentExtractionError(
            f"PDF {filename!r} contains no selectable text "
            "(it may be a scanned image requiring OCR)."
        )
    units = parse_logical_units_from_text(full_text)
    title = headings[0][2] if headings else Path(filename).stem
    return ExtractedDocument(
        text=full_text,
        filename=filename,
        n_pages=n_pages,
        page_bounds=page_bounds,
        headings=headings,
        units=units,
        title=title[:120],
        parser_used="pymupdf",
    )


def _extract_pdf_bytes(
    data: bytes,
    filename: str,
    *,
    pdf_parser: str = "auto",
    pdf_ocr: bool = False,
) -> ExtractedDocument:
    mode = str(pdf_parser).strip().lower()
    if mode not in _VALID_PDF_PARSERS:
        raise ValueError(
            f"Unsupported pdf_parser={pdf_parser!r}; "
            f"expected one of {sorted(_VALID_PDF_PARSERS)}"
        )

    use_lp = mode == "liteparse" or (mode == "auto" and is_liteparse_available())
    if use_lp:
        if not is_liteparse_available():
            raise DocumentExtractionError(
                "pdf_parser='liteparse' requested, but `liteparse` is not installed. "
                "Install it with `pip install liteparse` or use pdf_parser='pymupdf'."
            )
        try:
            payload = parse_pdf_liteparse(
                data,
                filename,
                ocr_enabled=bool(pdf_ocr),
                keep_headers_footers=False,
            )
            if payload.text.strip():
                return ExtractedDocument(
                    text=payload.text,
                    filename=filename,
                    n_pages=payload.n_pages,
                    page_bounds=[
                        PageBound(page=p, char_start=cs, char_end=ce)
                        for p, cs, ce in payload.page_bounds
                    ],
                    headings=payload.headings,
                    units=payload.units,
                    title=payload.title,
                    parser_used="liteparse",
                )
            if mode == "liteparse":
                raise DocumentExtractionError(
                    f"PDF {filename!r} contains no selectable text "
                    "(it may be a scanned image requiring OCR)."
                )
        except DocumentExtractionError:
            raise
        except Exception as exc:
            if mode == "liteparse":
                raise DocumentExtractionError(
                    f"LiteParse failed on PDF {filename!r}: {exc}"
                ) from exc
            # In 'auto' mode, fall back cleanly to PyMuPDF if LiteParse hit a quirky PDF

    return _extract_pdf_pymupdf_bytes(data, filename)


def extract_document_from_text(text: str, filename: str = "document.txt") -> ExtractedDocument:
    """Wrap raw UTF-8 text into an :class:`ExtractedDocument` with logical units."""
    norm = _normalize_text(text)
    if not norm:
        raise DocumentExtractionError(f"Document {filename!r} is empty.")
    ext = Path(filename).suffix.lower()
    headings = (
        _extract_markdown_headings(norm)
        if ext in (".md", ".markdown", ".html", ".htm")
        else _extract_markdown_headings(norm)
    )
    units = parse_logical_units_from_text(norm)
    title = headings[0][2] if headings else Path(filename).stem
    return ExtractedDocument(
        text=norm,
        filename=filename,
        n_pages=1,
        page_bounds=[],
        headings=headings,
        units=units,
        title=title[:120],
        parser_used="markdown" if ext in (".md", ".markdown") else "text",
    )


def extract_document_from_bytes(
    data: bytes,
    filename: str,
    *,
    pdf_parser: str = "auto",
    pdf_ocr: bool = False,
) -> ExtractedDocument:
    """Extract normalized text and structural logical units from raw file bytes."""
    if not data:
        raise DocumentExtractionError(f"Uploaded file {filename!r} is empty (0 bytes).")
    ext = Path(filename).suffix.lower()
    if ext == ".pdf" or data[:5] == b"%PDF-":
        return _extract_pdf_bytes(data, filename, pdf_parser=pdf_parser, pdf_ocr=pdf_ocr)
    if ext and ext not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file extension {ext!r} for {filename!r}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1", errors="replace")
    parser_tag = "text"
    if ext in (".html", ".htm"):
        raw = html_to_markdown(raw)
        parser_tag = "html_markdown"
    elif ext == ".csv":
        raw = delimited_to_markdown(raw, delimiter=",")
        parser_tag = "csv_markdown"
    elif ext == ".tsv":
        raw = delimited_to_markdown(raw, delimiter="\t")
        parser_tag = "tsv_markdown"
    elif ext in (".md", ".markdown"):
        parser_tag = "markdown"
    doc = extract_document_from_text(raw, filename=filename)
    doc.parser_used = parser_tag
    return doc


def extract_document_from_path(
    path: Path | str,
    *,
    pdf_parser: str = "auto",
    pdf_ocr: bool = False,
) -> ExtractedDocument:
    """Read and extract a supported document file from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Document file not found: {p}")
    return extract_document_from_bytes(
        p.read_bytes(), filename=p.name, pdf_parser=pdf_parser, pdf_ocr=pdf_ocr
    )


# ---------------------------------------------------------------------------
# Helpers for IDs, page lookup, and path resolution
# ---------------------------------------------------------------------------


def _make_doc_id(filename: str, sha256_hex: str) -> str:
    stem = _SLUG_RE.sub("-", Path(filename).stem).strip("-_").lower()[:48] or "doc"
    return f"{stem}_{sha256_hex[:8]}"


def _sanitize_doc_id(doc_id: str) -> str:
    cleaned = _SLUG_RE.sub("-", doc_id.strip()).strip("-_")
    if not cleaned:
        raise ValueError(f"Invalid doc_id: {doc_id!r}")
    return cleaned[:96]


def _page_range_for_chars(
    page_bounds: Sequence[PageBound], char_start: int, char_end: int
) -> tuple[int | None, int | None]:
    if not page_bounds:
        return None, None
    starts = [pb.char_start for pb in page_bounds]
    i0 = max(0, bisect.bisect_right(starts, char_start) - 1)
    i1 = max(i0, bisect.bisect_right(starts, max(char_start, char_end - 1)) - 1)
    return int(page_bounds[i0].page), int(page_bounds[i1].page)


def _resolve_model_dir(explicit: Path | str | None, env_var: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_v = os.environ.get(env_var)
    if env_v:
        return Path(env_v)
    return default


def _resolve_device(device: str) -> str:
    d = str(device).strip().lower()
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if d.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return d


# ---------------------------------------------------------------------------
# Production Document Retrieval Engine
# ---------------------------------------------------------------------------


class DocumentRetrievalEngine:
    """Persistent, thread-safe chunk-free retrieval engine for user document collections.

    - **Indexing**: Encodes each document once chunk-free (4K sliding windows with 256-token
      overlap margins and hierarchical section prefixes) into per-token embeddings cached inside
      ``kb_dir/docs/<doc_id>/``, then builds a compact 2-bit FastPlaid + BM25F + Contextual BM25
      serving index.
    - **Stage-1 Querying (default)**: 100% CPU via ONNX INT8 ``mLateOn`` + FastPlaid + AVX2 ADC +
      Phase A mathematical decoding (exact Bayesian factorization, cover-saturation attenuation,
      per-document submodular 2K selection, sentence snapping).
    - **Stage-2 Reranking (opt-in)**: Pass ``use_reranker=True`` on any query to refine top-K
      passages with the distilled ``Horizon-Labs/multilingual-reranker-small`` cross-encoder on
      CPU (ONNX INT8) or GPU (PyTorch bf16/fp16) using calibrated ``S1 + S2`` score fusion.
    """

    def __init__(
        self,
        kb_dir: Path | str = "kb",
        *,
        colbert_dir: Path | str | None = None,
        reranker_dir: Path | str | None = None,
        encode_device: str = "auto",
        n_threads: int = 8,
        bucket_tokens: int = 192,
        nbits: int = 2,
        phase_a_cfg: PhaseAConfig | None = None,
        preload_reranker: bool = False,
        preload_reranker_device: str = "cpu",
        pdf_parser: str = "auto",
        pdf_ocr: bool = False,
    ) -> None:
        self.kb_dir = Path(kb_dir).resolve()
        self.docs_dir = self.kb_dir / "docs"
        self.index_root = self.kb_dir / "index"
        self.manifest_path = self.kb_dir / "manifest.json"
        self.active_index_path = self.index_root / "active_index.json"

        self.colbert_dir = _resolve_model_dir(colbert_dir, "CR_COLBERT_DIR", DEFAULT_COLBERT_DIR)
        self.reranker_dir = _resolve_model_dir(
            reranker_dir, "CR_RERANKER_DIR", DEFAULT_RERANKER_DIR
        )
        self.encode_device = _resolve_device(encode_device)
        self.n_threads = max(1, int(n_threads))
        self.bucket_tokens = int(bucket_tokens)
        self.nbits = int(nbits)
        self.phase_a_cfg = phase_a_cfg if phase_a_cfg is not None else PhaseAConfig()
        pdf_mode = str(pdf_parser).strip().lower()
        if pdf_mode not in _VALID_PDF_PARSERS:
            raise ValueError(
                f"Unsupported pdf_parser={pdf_parser!r}; "
                f"expected one of {sorted(_VALID_PDF_PARSERS)}"
            )
        self.pdf_parser = pdf_mode
        self.pdf_ocr = bool(pdf_ocr)

        self._lock = threading.RLock()
        self._tokenizer: Any | None = None
        self._doc_encoder: CL.ColBERTLongEncoder | None = None
        self._q_encoder: CL.OnnxColBERTQueryEncoder | None = None
        self._reranker_cpu: OnnxCrossEncoderReranker | None = None
        self._reranker_gpu: TorchCrossEncoderReranker | None = None

        # Active in-memory serving state
        self._records: dict[str, DocumentRecord] = {}
        self._page_bounds: dict[str, list[PageBound]] = {}
        self._units: dict[str, list[LogicalUnit]] = {}
        self._layouts: dict[str, CL.DocLayout] = {}
        self._corpus: E.DevCorpus | None = None
        self._plaid: CL.PlaidChunkFreeIndex | None = None
        # Exact fallback vectors for tiny KBs (<64 valid tokens)
        self._tiny_vecs: list[np.ndarray] | None = None
        self._tiny_qw: list[np.ndarray] | None = None
        self._doc_router: DocRouterBM25F | None = None
        self._passage_bm25: ContextualPassageBM25 | None = None
        self._doc_headers: list[str] = []
        self._index_rev: int = 0
        self._active_plaid_dir: Path | None = None

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_root.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(self.n_threads)

        self._load_existing_kb()
        if preload_reranker:
            self._get_reranker(preload_reranker_device)

    def __enter__(self) -> DocumentRetrievalEngine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Model loading helpers
    # ------------------------------------------------------------------

    def _require_colbert_dir(self, *, need_onnx: bool = False, need_weights: bool = False) -> Path:
        if not self.colbert_dir.is_dir():
            raise ModelNotReadyError(
                f"ColBERT checkpoint directory not found at {self.colbert_dir}. "
                "Run `python scripts/setup_models.py` first."
            )
        if need_onnx and not (self.colbert_dir / "model_int8.onnx").is_file():
            raise ModelNotReadyError(
                f"Missing {self.colbert_dir / 'model_int8.onnx'}. "
                "Run `python scripts/setup_models.py --only colbert`."
            )
        if need_weights and not (self.colbert_dir / "model.safetensors").is_file():
            raise ModelNotReadyError(
                f"Missing {self.colbert_dir / 'model.safetensors'}. "
                "Run `python scripts/setup_models.py --only colbert`."
            )
        return self.colbert_dir

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            cdir = self._require_colbert_dir()
            self._tokenizer = AutoTokenizer.from_pretrained(str(cdir), local_files_only=True)
        return self._tokenizer

    def _get_doc_encoder(self) -> CL.ColBERTLongEncoder:
        if self._doc_encoder is None:
            cdir = self._require_colbert_dir(need_weights=True)
            self._doc_encoder = CL.ColBERTLongEncoder(
                str(cdir), device=self.encode_device, local_files_only=True
            )
            self._tokenizer = self._doc_encoder.tok
        return self._doc_encoder

    def _get_query_encoder(self) -> CL.OnnxColBERTQueryEncoder:
        if self._q_encoder is None:
            cdir = self._require_colbert_dir(need_onnx=True)
            self._q_encoder = CL.OnnxColBERTQueryEncoder(
                str(cdir),
                onnx_filename="model_int8.onnx",
                n_threads=self.n_threads,
                local_files_only=True,
            )
        return self._q_encoder

    def _get_reranker(
        self, device: str = "cpu"
    ) -> tuple[OnnxCrossEncoderReranker | TorchCrossEncoderReranker, str]:
        req = str(device).strip().lower()
        if req == "auto":
            req = "cuda" if torch.cuda.is_available() else "cpu"

        if req.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ModelNotReadyError(
                    "reranker_device='cuda' requested, but CUDA is unavailable."
                )
            if self._reranker_gpu is None:
                if not (self.reranker_dir / "model.safetensors").is_file():
                    raise ModelNotReadyError(
                        f"Reranker checkpoint not found at {self.reranker_dir}. "
                        "Run `python scripts/setup_models.py --only reranker`."
                    )
                self._reranker_gpu = TorchCrossEncoderReranker(
                    self.reranker_dir, device="cuda", local_files_only=True
                )
            return self._reranker_gpu, "cuda"

        if self._reranker_cpu is None:
            if not (self.reranker_dir / "model_int8.onnx").is_file():
                raise ModelNotReadyError(
                    f"ONNX INT8 reranker not found at {self.reranker_dir / 'model_int8.onnx'}. "
                    "Run `python scripts/setup_models.py --only reranker`."
                )
            self._reranker_cpu = OnnxCrossEncoderReranker(
                self.reranker_dir,
                onnx_filename="model_int8.onnx",
                n_threads=self.n_threads,
                local_files_only=True,
            )
        return self._reranker_cpu, "cpu"

    def unload_encoder(self) -> None:
        """Release PyTorch document encoder weights (freeing VRAM/RAM after batch ingestion)."""
        with self._lock:
            self._doc_encoder = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def close(self) -> None:
        """Close open memory-mapped index handles and release model sessions cleanly."""
        with self._lock:
            if self._plaid is not None:
                self._plaid.close()
                self._plaid = None
            self._doc_encoder = None
            self._q_encoder = None
            self._reranker_cpu = None
            self._reranker_gpu = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # KB persistence & loading
    # ------------------------------------------------------------------

    def _save_manifest(self) -> None:
        payload = {
            "schema_version": 1,
            "colbert_dir": str(self.colbert_dir),
            "index_rev": self._index_rev,
            "docs": {did: rec.to_dict() for did, rec in sorted(self._records.items())},
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _build_corpus_from_disk(self) -> tuple[E.DevCorpus | None, list[str]]:
        doc_ids = sorted(self._records.keys())
        if not doc_ids:
            return None, []
        offsets: list[np.ndarray] = []
        excluded_parts: list[np.ndarray] = []
        texts: dict[str, str] = {}
        bounds = [0]
        layouts: dict[str, CL.DocLayout] = {}
        page_bounds_map: dict[str, list[PageBound]] = {}
        units_map: dict[str, list[LogicalUnit]] = {}

        for did in doc_ids:
            ddir = self.docs_dir / did
            txt = (ddir / "text.txt").read_text("utf-8")
            off = np.load(ddir / "offsets.npy").astype(np.int32, copy=False)
            esc_path = ddir / "excluded.npy"
            if not esc_path.is_file():
                esc_path = ddir / "esclusi.npy"
            esc = np.load(esc_path).astype(bool, copy=False)
            meta = json.loads((ddir / "meta.json").read_text("utf-8"))
            pbs = [PageBound(**pb) for pb in meta.get("page_bounds", [])]
            hdgs = [(int(h[0]), int(h[1]), str(h[2])) for h in meta.get("headings", [])]
            raw_units = meta.get("units")
            if isinstance(raw_units, list) and raw_units:
                doc_units = [LogicalUnit.from_dict(u) for u in raw_units]
            else:
                doc_units = parse_logical_units_from_text(txt)
            units_map[did] = doc_units
            table_metas = units_to_table_metas(doc_units, txt)
            layouts[did] = CL.DocLayout(
                doc_id=did,
                title=str(meta.get("title") or Path(meta.get("filename", did)).stem),
                headings=hdgs,
                tables=table_metas,
            )
            page_bounds_map[did] = pbs
            offsets.append(off)
            excluded_parts.append(esc)
            texts[did] = txt
            bounds.append(bounds[-1] + len(off))

        self._layouts = layouts
        self._page_bounds = page_bounds_map
        self._units = units_map
        corpus = E.DevCorpus(
            hidden_dir=self.kb_dir,
            doc_ids=doc_ids,
            bounds=np.asarray(bounds, dtype=np.int64),
            offsets=offsets,
            excluded=np.concatenate(excluded_parts) if excluded_parts else np.zeros(0, dtype=bool),
            texts=texts,
        )
        return corpus, doc_ids

    def _build_lexical_structures(self, corpus: E.DevCorpus | None) -> None:
        if corpus is None or not corpus.doc_ids:
            self._doc_router = None
            self._passage_bm25 = None
            self._doc_headers = []
            return
        self._doc_router = DocRouterBM25F.from_corpus(corpus, layouts=self._layouts)
        self._passage_bm25 = ContextualPassageBM25(corpus, layouts=self._layouts)
        self._doc_headers = build_doc_headers_cache(corpus, max_chars=240)

    def _load_existing_kb(self) -> None:
        if not self.manifest_path.is_file():
            return
        data = json.loads(self.manifest_path.read_text("utf-8"))
        self._index_rev = int(data.get("index_rev", 0))
        loaded: dict[str, DocumentRecord] = {}
        for did, raw in data.get("docs", {}).items():
            ddir = self.docs_dir / did
            if (
                (ddir / "text.txt").is_file()
                and (ddir / "offsets.npy").is_file()
                and (ddir / "vectors.npz").is_file()
            ):
                loaded[did] = DocumentRecord(
                    doc_id=str(raw["doc_id"]),
                    filename=str(raw["filename"]),
                    sha256=str(raw["sha256"]),
                    n_chars=int(raw["n_chars"]),
                    n_tokens=int(raw["n_tokens"]),
                    n_pages=int(raw["n_pages"]),
                    source_path=raw.get("source_path"),
                    created_at=str(raw.get("created_at", "")),
                    metadata=dict(raw.get("metadata") or {}),
                )
        self._records = loaded
        if not self._records:
            return

        corpus, _ = self._build_corpus_from_disk()
        self._corpus = corpus
        self._build_lexical_structures(corpus)

        # Load active compact FastPlaid index if present, else rebuild from cached doc vectors
        active_dir: Path | None = None
        if self.active_index_path.is_file():
            info = json.loads(self.active_index_path.read_text("utf-8"))
            mode = info.get("mode", "plaid")
            if mode == "tiny":
                self._load_tiny_vectors(corpus)
                return
            cand = self.index_root / str(info.get("dir", ""))
            if cand.is_dir() and (
                (cand / "cr_bucket_meta.npz").is_file() or (cand / "ar_bucket_meta.npz").is_file()
            ):
                active_dir = cand

        if active_dir is not None and corpus is not None:
            self._plaid = CL.PlaidChunkFreeIndex.load(
                active_dir, corpus, device="cpu", low_memory=False
            )
            self._active_plaid_dir = active_dir
        elif corpus is not None:
            self.rebuild_index()

    def _load_tiny_vectors(self, corpus: E.DevCorpus | None) -> None:
        if corpus is None:
            self._tiny_vecs = None
            self._tiny_qw = None
            return
        vecs: list[np.ndarray] = []
        qws: list[np.ndarray] = []
        for did in corpus.doc_ids:
            z = np.load(self.docs_dir / did / "vectors.npz")
            ok = z["ok"].astype(bool)
            v = z["vecs"].astype(np.float32)[ok]
            q = z["qw"].astype(np.int64)[ok]
            vecs.append(v)
            qws.append(q)
        self._tiny_vecs = vecs
        self._tiny_qw = qws

    # ------------------------------------------------------------------
    # Document encoding & incremental storage
    # ------------------------------------------------------------------

    def _store_and_encode_docs(
        self,
        items: list[tuple[str, ExtractedDocument, str | None, dict[str, Any]]],
    ) -> list[DocumentRecord]:
        """Encode one or more extracted documents into cached per-doc ``vectors.npz`` files."""
        if not items:
            return []

        enc = self._get_doc_encoder()
        tok = enc.tok
        eff_window = min(4096, enc.max_pos)
        fixed_special = 2 + len(enc.dmark_ids)
        prefix_tokens = 128

        # Prepare per-doc token grids + encoding window jobs across the whole batch
        prepared: list[dict[str, Any]] = []
        jobs: list[tuple[int, int, int, int, list[int]]] = []

        for idx, (doc_id, ext_doc, source_path, extra_meta) in enumerate(items):
            text = ext_doc.text
            t_out = tok(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )
            ids: list[int] = t_out["input_ids"]
            off = np.asarray(t_out["offset_mapping"], dtype=np.int32).reshape(-1, 2)
            n = len(ids)
            if n == 0:
                raise DocumentExtractionError(
                    f"Document {ext_doc.filename!r} produced 0 tokens after tokenization."
                )
            excluded = D.excluded_token_mask(text, off)
            ok = (~excluded) & (off[:, 1] > off[:, 0])
            if not bool(ok.any()):
                # Fallback if every token looked excluded (e.g. unusual punctuation-only doc)
                ok = off[:, 1] > off[:, 0]
                excluded = ~ok

            doc_units = ext_doc.units if ext_doc.units else parse_logical_units_from_text(text)
            layout = CL.DocLayout(
                doc_id=doc_id,
                title=ext_doc.title or Path(ext_doc.filename).stem,
                headings=list(ext_doc.headings),
                tables=units_to_table_metas(doc_units, text),
            )
            win_reserved = fixed_special + prefix_tokens
            windows = CL.compute_windows(
                n, eff_window, margin_tokens=256, reserved_tokens=win_reserved
            )
            for a, b, ws, we in windows:
                p_str = layout.hierarchical_prefix(int(off[a, 0]))
                p_ids = (
                    tok(p_str, add_special_tokens=False)["input_ids"][:prefix_tokens]
                    if p_str
                    else []
                )
                seq = [enc.start_id, *enc.dmark_ids, *p_ids, *ids[ws:we], enc.end_id]
                offset = 1 + len(enc.dmark_ids) + len(p_ids) + (a - ws)
                jobs.append((idx, a, b, offset, seq))

            prepared.append(
                {
                    "doc_id": doc_id,
                    "ext_doc": ext_doc,
                    "source_path": source_path,
                    "extra_meta": extra_meta,
                    "off": off,
                    "excluded": excluded,
                    "ok": ok,
                    "vecs": torch.empty((n, enc.dim), dtype=torch.float16),
                }
            )

        # Length-sorted dynamic token-budget batching (zero wasted padding)
        jobs.sort(key=lambda x: -len(x[4]))
        max_batch_tokens = 16384 if str(enc.device).startswith("cuda") else 4096
        max_bsz = 64
        i = 0
        while i < len(jobs):
            max_l = len(jobs[i][4])
            take = max(1, min(max_bsz, max_batch_tokens // max(1, max_l)))
            batch = jobs[i : i + take]
            i += len(batch)
            h_cpu = enc._forward_batch([jb[4] for jb in batch]).to(
                device="cpu", dtype=torch.float16
            )
            for row, (doc_idx, a, b, offset, _) in enumerate(batch):
                prepared[doc_idx]["vecs"][a:b] = h_cpu[row, offset : offset + (b - a)]

        now_iso = datetime.now(UTC).isoformat(timespec="seconds")
        records: list[DocumentRecord] = []
        for entry in prepared:
            doc_id = entry["doc_id"]
            ext_doc: ExtractedDocument = entry["ext_doc"]
            off: np.ndarray = entry["off"]
            excluded: np.ndarray = entry["excluded"]
            ok: np.ndarray = entry["ok"]
            vecs_np = entry["vecs"].numpy()
            qw_np = np.arange(len(off), dtype=np.int32)
            sha = D.sha256_text(ext_doc.text)

            ddir = self.docs_dir / doc_id
            ddir.mkdir(parents=True, exist_ok=True)
            (ddir / "text.txt").write_text(ext_doc.text, encoding="utf-8")
            np.save(ddir / "offsets.npy", off)
            np.save(ddir / "excluded.npy", excluded)
            np.savez(ddir / "vectors.npz", vecs=vecs_np, ok=ok, qw=qw_np)

            rec = DocumentRecord(
                doc_id=doc_id,
                filename=ext_doc.filename,
                sha256=sha,
                n_chars=len(ext_doc.text),
                n_tokens=len(off),
                n_pages=ext_doc.n_pages,
                source_path=entry["source_path"],
                created_at=now_iso,
                metadata=dict(entry["extra_meta"]),
            )
            doc_units = (
                ext_doc.units if ext_doc.units else parse_logical_units_from_text(ext_doc.text)
            )
            meta_obj = {
                **rec.to_dict(),
                "title": ext_doc.title,
                "parser_used": ext_doc.parser_used,
                "page_bounds": [pb.to_dict() for pb in ext_doc.page_bounds],
                "headings": [[a, b, h] for a, b, h in ext_doc.headings],
                "units": [u.to_dict() for u in doc_units],
            }
            (ddir / "meta.json").write_text(
                json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._records[doc_id] = rec
            records.append(rec)

        self._save_manifest()
        return records

    # ------------------------------------------------------------------
    # Public ingestion & management API
    # ------------------------------------------------------------------

    def ingest_text(
        self,
        text: str,
        *,
        title: str = "document.txt",
        doc_id: str | None = None,
        rebuild: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """Ingest raw text directly into the knowledge base."""
        ext = extract_document_from_text(text, filename=title)
        return self._ingest_extracted(
            ext, doc_id=doc_id, source_path=None, rebuild=rebuild, metadata=metadata
        )

    def ingest_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        doc_id: str | None = None,
        rebuild: bool = True,
        source_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """Ingest raw bytes of a supported file (PDF, Markdown, TXT, HTML, etc.)."""
        ext = extract_document_from_bytes(
            data, filename=filename, pdf_parser=self.pdf_parser, pdf_ocr=self.pdf_ocr
        )
        return self._ingest_extracted(
            ext, doc_id=doc_id, source_path=source_path, rebuild=rebuild, metadata=metadata
        )

    def ingest_file(
        self,
        path: Path | str,
        *,
        doc_id: str | None = None,
        rebuild: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentRecord:
        """Ingest a single file from disk."""
        p = Path(path).resolve()
        ext = extract_document_from_path(
            p, pdf_parser=self.pdf_parser, pdf_ocr=self.pdf_ocr
        )
        return self._ingest_extracted(
            ext, doc_id=doc_id, source_path=str(p), rebuild=rebuild, metadata=metadata
        )

    def _ingest_extracted(
        self,
        ext: ExtractedDocument,
        *,
        doc_id: str | None,
        source_path: str | None,
        rebuild: bool,
        metadata: dict[str, Any] | None,
    ) -> DocumentRecord:
        sha = D.sha256_text(ext.text)
        final_id = _sanitize_doc_id(doc_id) if doc_id else _make_doc_id(ext.filename, sha)
        with self._lock:
            existing = self._records.get(final_id)
            if existing is not None and existing.sha256 == sha:
                # Exact duplicate content already indexed under this doc_id
                if rebuild and self._corpus is None:
                    self.rebuild_index()
                return existing
            recs = self._store_and_encode_docs([(final_id, ext, source_path, dict(metadata or {}))])
            if rebuild:
                self.rebuild_index()
            return recs[0]

    def ingest_directory(
        self,
        dir_path: Path | str,
        *,
        recursive: bool = True,
        extensions: Sequence[str] | None = None,
        rebuild: bool = True,
    ) -> dict[str, Any]:
        """Batch-ingest all supported documents in a folder (skipping unchanged files)."""
        root = Path(dir_path).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")
        allowed = (
            {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
            if extensions is not None
            else SUPPORTED_EXTENSIONS
        )
        pattern = "**/*" if recursive else "*"
        files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in allowed)

        t0 = time.perf_counter()
        to_encode: list[tuple[str, ExtractedDocument, str | None, dict[str, Any]]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []

        with self._lock:
            for fp in files:
                try:
                    ext = extract_document_from_path(
                        fp, pdf_parser=self.pdf_parser, pdf_ocr=self.pdf_ocr
                    )
                    sha = D.sha256_text(ext.text)
                    did = _make_doc_id(fp.name, sha)
                    existing = self._records.get(did)
                    if existing is not None and existing.sha256 == sha:
                        skipped.append(did)
                        continue
                    rel = str(fp.relative_to(root))
                    to_encode.append((did, ext, str(fp), {"relative_path": rel}))
                except Exception as exc:
                    errors.append({"file": str(fp), "error": str(exc)})

            indexed_recs = self._store_and_encode_docs(to_encode) if to_encode else []
            index_stats: dict[str, Any] = {}
            if rebuild and (indexed_recs or (self._records and self._corpus is None)):
                index_stats = self.rebuild_index()

        return {
            "directory": str(root),
            "files_found": len(files),
            "indexed": [r.to_dict() for r in indexed_recs],
            "skipped_unchanged": len(skipped),
            "errors": errors,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "index": index_stats,
        }

    def delete_document(self, doc_id: str, *, rebuild: bool = True) -> bool:
        """Delete a document from the knowledge base and optionally rebuild the serving index."""
        with self._lock:
            if doc_id not in self._records:
                return False
            del self._records[doc_id]
            ddir = self.docs_dir / doc_id
            if ddir.exists():
                shutil.rmtree(ddir, ignore_errors=True)
            self._save_manifest()
            if rebuild:
                self.rebuild_index()
            return True

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            return [self._records[k] for k in sorted(self._records.keys())]

    def get_document(self, doc_id: str, *, include_text: bool = True) -> dict[str, Any] | None:
        with self._lock:
            rec = self._records.get(doc_id)
            if rec is None:
                return None
            out = rec.to_dict()
            if include_text:
                tp = self.docs_dir / doc_id / "text.txt"
                out["text"] = tp.read_text("utf-8") if tp.is_file() else ""
            return out

    def rebuild_index(self) -> dict[str, Any]:
        """Rebuild the compact FastPlaid + BM25F + Contextual BM25 index from cached docs."""
        t0 = time.perf_counter()
        with self._lock:
            corpus, doc_ids = self._build_corpus_from_disk()
            if corpus is None or not doc_ids:
                if self._plaid is not None:
                    self._plaid.close()
                    self._plaid = None
                self._corpus = None
                self._tiny_vecs = None
                self._tiny_qw = None
                self._doc_router = None
                self._passage_bm25 = None
                self._doc_headers = []
                self._units = {}
                self._active_plaid_dir = None
                if self.active_index_path.is_file():
                    self.active_index_path.unlink()
                return {"n_docs": 0, "n_tokens": 0, "mode": "empty", "elapsed_seconds": 0.0}

            doc_vecs: list[torch.Tensor] = []
            doc_offs: list[np.ndarray] = []
            doc_qw: list[np.ndarray] = []
            doc_ok: list[np.ndarray] = []
            dim = 128

            for i, did in enumerate(doc_ids):
                z = np.load(self.docs_dir / did / "vectors.npz")
                v = torch.from_numpy(np.array(z["vecs"], dtype=np.float16, copy=True))
                ok = np.array(z["ok"], dtype=bool, copy=True)
                qw = np.array(z["qw"], dtype=np.int64, copy=True)
                if v.ndim == 2 and v.shape[1] > 0:
                    dim = int(v.shape[1])
                doc_vecs.append(v)
                doc_offs.append(corpus.offsets[i].astype(np.int64, copy=False))
                doc_qw.append(qw)
                doc_ok.append(ok)

            total_valid = sum(int(m.sum()) for m in doc_ok)
            self._corpus = corpus
            self._build_lexical_structures(corpus)

            # Tiny-corpus exact fallback (< 64 valid tokens cannot train FastPlaid KMeans codec)
            if total_valid < _MIN_PLAID_TOKENS:
                if self._plaid is not None:
                    self._plaid.close()
                    self._plaid = None
                self._active_plaid_dir = None
                self._tiny_vecs = [
                    doc_vecs[i][doc_ok[i]].float().numpy() for i in range(len(doc_ids))
                ]
                self._tiny_qw = [doc_qw[i][doc_ok[i]] for i in range(len(doc_ids))]
                self.active_index_path.write_text(
                    json.dumps({"mode": "tiny", "n_docs": len(doc_ids)}, indent=2),
                    encoding="utf-8",
                )
                self._save_manifest()
                return {
                    "n_docs": len(doc_ids),
                    "n_tokens": corpus.n_token,
                    "n_valid_tokens": total_valid,
                    "mode": "tiny_exact",
                    "disk_mb": 0.0,
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                }

            store = CL.TokenDocStore(
                corpus=corpus,
                dim=dim,
                doc_vecs=doc_vecs,
                doc_offs=doc_offs,
                doc_qw=doc_qw,
                doc_ok=doc_ok,
            )

            next_rev = self._index_rev + 1
            raw_dir = self.index_root / f"_raw_v{next_rev}"
            compact_dir = self.index_root / f"plaid_v{next_rev}"

            raw_plaid = CL.PlaidChunkFreeIndex.build(
                store,
                raw_dir,
                bucket_tokens=self.bucket_tokens,
                nbits=self.nbits,
                kmeans_niters=4,
                build_device=self.encode_device,
                query_device="cpu",
                low_memory=False,
            )
            raw_plaid.export_compact_serving(compact_dir)
            raw_plaid.close()
            shutil.rmtree(raw_dir, ignore_errors=True)

            new_plaid = CL.PlaidChunkFreeIndex.load(
                compact_dir, corpus, device="cpu", low_memory=False
            )

            # Atomic swap + clean close of old Windows mmap handles
            old_plaid = self._plaid
            old_dir = self._active_plaid_dir
            self._plaid = new_plaid
            self._tiny_vecs = None
            self._tiny_qw = None
            self._index_rev = next_rev
            self._active_plaid_dir = compact_dir
            self.active_index_path.write_text(
                json.dumps({"mode": "plaid", "dir": compact_dir.name, "rev": next_rev}, indent=2),
                encoding="utf-8",
            )
            self._save_manifest()

            if old_plaid is not None:
                old_plaid.close()
            if old_dir is not None and old_dir != compact_dir:
                shutil.rmtree(old_dir, ignore_errors=True)

            disk_mb = round(new_plaid.disk_bytes() / (1024**2), 2)
            return {
                "n_docs": len(doc_ids),
                "n_tokens": corpus.n_token,
                "n_valid_tokens": total_valid,
                "mode": "plaid_compact_2bit",
                "disk_mb": disk_mb,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }

    # ------------------------------------------------------------------
    # Querying (Stage-1 CPU Phase A + Opt-In Stage-2 Reranker)
    # ------------------------------------------------------------------

    def _search_tiny_exact(
        self,
        q_vec: torch.Tensor,
        *,
        allowed_idx: set[int] | None,
    ) -> list[tuple[int, int, int]]:
        assert self._corpus is not None and self._tiny_vecs is not None
        q_np = q_vec.detach().cpu().float().numpy()
        scored: list[tuple[float, int, int, int]] = []
        for d, dv in enumerate(self._tiny_vecs):
            if allowed_idx is not None and d not in allowed_idx:
                continue
            if dv.shape[0] == 0:
                continue
            sim = q_np @ dv.T
            sc = float(sim.max(axis=1).sum())
            s, e = int(self._corpus.bounds[d]), int(self._corpus.bounds[d + 1])
            scored.append((sc, d, s, e))
        scored.sort(key=lambda x: -x[0])
        return [(d, a, b) for _, d, a, b in scored]

    def query(
        self,
        question: str,
        *,
        budget_tokens: int = 2048,
        top_k: int | None = None,
        use_reranker: bool = False,
        reranker_device: str = "cpu",
        reranker_top_k: int = 48,
        reranker_max_length: int = 320,
        s1_weight: float = 0.45,
        lam: float = 0.5,
        doc_ids: Sequence[str] | None = None,
        include_page_markers: bool = False,
        complete_units: bool = True,
        max_unit_tokens: int | None = None,
    ) -> QueryResult:
        """Search the knowledge base and return ranked, budget-packed document passages."""
        q_text = question.strip()
        if not q_text:
            raise ValueError("Query must be a non-empty string.")
        if budget_tokens <= 0:
            raise ValueError("budget_tokens must be > 0.")

        t_total = time.perf_counter()
        with self._lock:
            corpus = self._corpus
            if corpus is None or not corpus.doc_ids:
                return QueryResult(
                    query=q_text,
                    passages=[],
                    total_tokens=0,
                    used_reranker=False,
                    reranker_device=None,
                    doc_count=0,
                    latency_ms={
                        "total": 0.0,
                        "query_encode": 0.0,
                        "stage1_search": 0.0,
                        "rerank": 0.0,
                    },
                )

            allowed_idx: set[int] | None = None
            if doc_ids is not None:
                pos_map = {did: i for i, did in enumerate(corpus.doc_ids)}
                allowed_idx = {pos_map[d] for d in doc_ids if d in pos_map}
                if not allowed_idx:
                    return QueryResult(
                        query=q_text,
                        passages=[],
                        total_tokens=0,
                        used_reranker=False,
                        reranker_device=None,
                        doc_count=len(corpus.doc_ids),
                        latency_ms={
                            "total": round((time.perf_counter() - t_total) * 1000.0, 2),
                            "query_encode": 0.0,
                            "stage1_search": 0.0,
                            "rerank": 0.0,
                        },
                    )

            # 1. Encode query on CPU (ONNX INT8 mLateOn); exclude one-time session init from latency
            q_enc = self._get_query_encoder()
            t0 = time.perf_counter()
            q_vec = q_enc.encode_query(q_text)
            ms_qenc = (time.perf_counter() - t0) * 1000.0

            # 2. Stage-1 CPU Phase A search (DocRouterBM25F + ContextualPassageBM25 + FastPlaid ADC)
            t1 = time.perf_counter()
            if self._plaid is None:
                wins = self._search_tiny_exact(q_vec, allowed_idx=allowed_idx)
            else:
                lp: np.ndarray | None = None
                if self._doc_router is not None and len(corpus.doc_ids) > 1:
                    raw_bm25f = self._doc_router.score(q_text)
                    if allowed_idx is not None:
                        # Restrict prior exclusively to requested doc_ids so Pillar 1 scans them
                        sub_mask = np.zeros(len(corpus.doc_ids), dtype=bool)
                        for idx_a in allowed_idx:
                            sub_mask[idx_a] = True
                        lp = np.full(len(corpus.doc_ids), -1e6, dtype=np.float64)
                        if sub_mask.sum() == 1:
                            lp[sub_mask] = 0.0
                        else:
                            lp[sub_mask] = log_softmax_prior(raw_bm25f[sub_mask], temperature=1.0)
                    else:
                        lp = log_softmax_prior(raw_bm25f, temperature=1.0)

                lex_hits = (
                    self._passage_bm25.search(q_text, top_k=int(self.phase_a_cfg.lex_inject_k))
                    if self._passage_bm25 is not None
                    else []
                )
                if allowed_idx is not None and lex_hits:
                    lex_hits = [h for h in lex_hits if h[0] in allowed_idx]

                eff_cfg = (
                    self.phase_a_cfg
                    if int(budget_tokens) == int(self.phase_a_cfg.budget_tokens)
                    else PhaseAConfig(
                        **{**asdict(self.phase_a_cfg), "budget_tokens": int(budget_tokens)}
                    )
                )
                wins = self._plaid.search(
                    q_vec,
                    lp=lp,
                    lam=float(lam) if lp is not None else 0.0,
                    multiscale=True,
                    refine_sliding=True,
                    refine_buckets=80,
                    expand_margin=96,
                    n_full_scores=1024,
                    prior_probe_docs=8,
                    prior_probe_k=24,
                    layouts=self._layouts,
                    attach_table_headers=False,
                    phase_a_cfg=eff_cfg,
                    lexical_hits=lex_hits,
                )
                if allowed_idx is not None:
                    wins = [w for w in wins if w[0] in allowed_idx]
            ms_s1 = (time.perf_counter() - t1) * 1000.0

            # 3. Opt-in Stage-2 distilled cross-encoder reranker (disabled by default)
            ms_rr = 0.0
            used_rr = False
            rr_dev_used: str | None = None
            if use_reranker and wins:
                rr_model, rr_dev_used = self._get_reranker(reranker_device)
                t2 = time.perf_counter()
                rr_cfg = RerankerFusionConfig(
                    top_k=max(1, int(reranker_top_k)),
                    max_length=max(64, int(reranker_max_length)),
                    s1_weight=float(s1_weight),
                    budget_tokens=int(budget_tokens),
                )
                wins = rerank_candidates_fused(
                    q_text,
                    wins,
                    corpus,
                    rr_model,
                    layouts=self._layouts,
                    doc_headers=self._doc_headers,
                    cfg=rr_cfg,
                    attach_table_headers=not complete_units,
                )
                used_rr = True
                ms_rr = (time.perf_counter() - t2) * 1000.0
            elif not complete_units:
                wins = CL._attach_table_headers(wins, corpus, self._layouts)

            # 4. Pack spans up to budget_tokens (complete logical units by default) & format hits
            t3 = time.perf_counter()
            hits: list[PassageHit] = []
            tot_toks = 0
            if complete_units:
                packed_units = pack_complete_logical_units(
                    wins,
                    corpus,
                    self._units,
                    budget_tokens=int(budget_tokens),
                    max_unit_tokens=max_unit_tokens,
                    top_k=top_k,
                )
                for rank, ps in enumerate(packed_units, start=1):
                    did = corpus.doc_ids[ps.doc_idx]
                    rec = self._records[did]
                    raw_span = (
                        ps.override_text
                        if ps.override_text is not None
                        else corpus.texts[did][ps.char_start : ps.char_end]
                    )
                    disp = (
                        raw_span if include_page_markers else strip_page_markers_clean(raw_span)
                    )
                    p_start, p_end = _page_range_for_chars(
                        self._page_bounds.get(did, ()), ps.char_start, ps.char_end
                    )
                    lay = self._layouts.get(did)
                    hdg = lay.active_heading(ps.char_start) if lay is not None else ""
                    tot_toks += ps.n_tokens
                    hits.append(
                        PassageHit(
                            rank=rank,
                            doc_id=did,
                            filename=rec.filename,
                            text=disp,
                            n_tokens=ps.n_tokens,
                            char_start=ps.char_start,
                            char_end=ps.char_end,
                            page_start=p_start,
                            page_end=p_end,
                            section_heading=hdg,
                            unit_types=list(ps.unit_types),
                        )
                    )
            else:
                packed = E.apply_budget(wins, int(budget_tokens))
                if top_k is not None and top_k > 0:
                    packed = packed[: int(top_k)]

                for rank, (d, a, b) in enumerate(packed, start=1):
                    did = corpus.doc_ids[d]
                    rec = self._records[did]
                    s0 = int(corpus.bounds[d])
                    off = corpus.offsets[d]
                    la = max(0, min(len(off) - 1, a - s0))
                    lb = max(la + 1, min(len(off), b - s0))
                    c0, c1 = int(off[la, 0]), int(off[lb - 1, 1])
                    raw_span = corpus.texts[did][c0:c1]
                    disp = (
                        raw_span
                        if include_page_markers
                        else _PAGE_LINE_RE.sub("", raw_span).strip()
                    )
                    p_start, p_end = _page_range_for_chars(
                        self._page_bounds.get(did, ()), c0, c1
                    )
                    lay = self._layouts.get(did)
                    hdg = lay.active_heading(c0) if lay is not None else ""
                    ntok = int(b - a)
                    tot_toks += ntok
                    hits.append(
                        PassageHit(
                            rank=rank,
                            doc_id=did,
                            filename=rec.filename,
                            text=disp,
                            n_tokens=ntok,
                            char_start=c0,
                            char_end=c1,
                            page_start=p_start,
                            page_end=p_end,
                            section_heading=hdg,
                            unit_types=[],
                        )
                    )

            ms_post = (time.perf_counter() - t3) * 1000.0
            ms_tot = ms_qenc + ms_s1 + ms_rr + ms_post
            return QueryResult(
                query=q_text,
                passages=hits,
                total_tokens=tot_toks,
                used_reranker=used_rr,
                reranker_device=rr_dev_used,
                doc_count=len(corpus.doc_ids),
                latency_ms={
                    "total": round(ms_tot, 2),
                    "query_encode": round(ms_qenc, 2),
                    "stage1_search": round(ms_s1, 2),
                    "rerank": round(ms_rr, 2),
                },
            )

    def query_batch(self, questions: Sequence[str], **kwargs: Any) -> list[QueryResult]:
        """Run multiple queries sequentially sharing the loaded in-memory index and encoders."""
        return [self.query(q, **kwargs) for q in questions]

    def stats(self) -> dict[str, Any]:
        """Return operational status of the knowledge base and models."""
        with self._lock:
            n_docs = len(self._records)
            n_tokens = int(self._corpus.n_token) if self._corpus is not None else 0
            disk_mb = (
                round(self._plaid.disk_bytes() / (1024**2), 2)
                if self._plaid is not None
                else 0.0
            )
            indexed_docs = len(self._corpus.doc_ids) if self._corpus is not None else 0
            return {
                "kb_dir": str(self.kb_dir),
                "n_docs": n_docs,
                "n_indexed_docs": indexed_docs,
                "index_dirty": n_docs != indexed_docs,
                "n_tokens": n_tokens,
                "index_mode": (
                    "plaid_compact_2bit"
                    if self._plaid is not None
                    else ("tiny_exact" if self._tiny_vecs is not None else "empty")
                ),
                "index_disk_mb": disk_mb,
                "encode_device": self.encode_device,
                "cuda_available": bool(torch.cuda.is_available()),
                "n_threads": self.n_threads,
                "pdf_parser": self.pdf_parser,
                "pdf_ocr": self.pdf_ocr,
                "liteparse_available": is_liteparse_available(),
                "colbert_ready": (self.colbert_dir / "model_int8.onnx").is_file()
                and (self.colbert_dir / "model.safetensors").is_file(),
                "reranker_ready": (self.reranker_dir / "model_int8.onnx").is_file(),
                "reranker_loaded_cpu": self._reranker_cpu is not None,
                "reranker_loaded_gpu": self._reranker_gpu is not None,
            }
