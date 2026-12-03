"""Online Closed-Loop Information-Theoretic Retrieval Engine (``HyperRetrievalEngine``).

Integrates ALL gathered research mechanisms over the 4-view ``HyperIndex``:
  1. **Query Analyzer**: extracts codes, acronyms (+ corpus alias expansion), entities, years,
     scope constraints, visual/table/multi-hop/exception cues, and atomic ``QueryFacet``s.
  2. **Stage 1 Multi-View Orthogonal Recall**:
       - ``DocRouterBM25F`` + ``PageIndex`` Document Tree hierarchical routing
       - Exact Symbolic / Code Postings + Alias-Expanded FTS5 (``DCI``)
       - Structured Relational SQLite Table Store (scope/year-disambiguated rows)
       - Native Visual / Chart Store (Heron bboxes + captions + embedded labels + VLM summary)
       - Optional High-Rank Multi-Vector ColBERT (``mLateOn`` + FastPlaid)
       - ``HippoRAG 2`` hub-damped CSR Personalized PageRank
  3. **Closed-Loop ``BED-LLM`` EIG Hop 2–3 Controller**:
       - Evaluates missing-facet coverage & dangling pointers on Hop-1 evidence state
       - Executes targeted high-EIG actions: Deterministic Cross-Ref Jump, Bridge Entity /
         Cross-Doc Multi-Hop Expansion, Spread-Table & Footnote/Exception Pull, and
         On-Demand VLM Visual Crop Inspection.
  4. **Stage 2 Deep Joint Verification + ``InfoGain-RAG`` DIG (``Qwen3-Reranker-4B``)**:
       - Calibrated Stage-1 + Stage-2 fusion (preserving exact code/routing signal!)
       - Joint multi-hop pair chain verification (scores Hop1 + Hop2 together!)
       - Marginal DIG utility calibration + Counter-Evidence / Exception verification.
  5. **Stage 3 ``QUITO-X``/``QRHead`` Pruning, ``Dartboard`` & ``Sufficient Context`` Gate**:
       - Information-Bottleneck sentence pruning (preserving headers, codes, footnotes)
       - Exact ``Dartboard`` Relevant Information Gain submodular budget packing
       - Explicit ``Sufficient Context`` abstention verdict (``senza_risposta``).
"""

from __future__ import annotations

import contextlib
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cr.hyper.decision_model import (
    CandidateSignalRow,
    HyperDecisionModel,
    audit_facets_for_abstention,
    extract_candidate_features,
)
from cr.hyper.doc_tree import DocumentTreeStore, detect_scopes
from cr.hyper.fast_bm25 import FastBM25TableIndex, FastBM25UnitIndex
from cr.hyper.graph_ppr import AssociativeGraphIndex
from cr.hyper.reranker_verifier import (
    INSTRUCT_MULTIHOP_CHAIN,
    INSTRUCT_RELEVANCE,
    DartboardCandidate,
    EvidenceVerifier,
    LexicalHeuristicVerifier,
    QRHeadSaliencePruner,
    SufficiencyGate,
    check_facet_grounding,
    dartboard_select,
)
from cr.hyper.symbolic_index import SymbolicStore
from cr.hyper.table_store import StructuredTableStore
from cr.hyper.text_clean import (
    canonicalize_code,
    clean_text_fast,
    detect_language,
    estimate_tokens,
    extract_acronyms,
    extract_codes,
    extract_cross_refs,
    extract_entities,
    extract_numbered_categories,
    extract_periods,
    extract_years,
    is_exception_or_footnote,
)
from cr.hyper.types import (
    CanonicalUnit,
    EvidenceItem,
    HyperQueryResult,
    QueryFacet,
    QueryProfile,
)
from cr.hyper.visual_index import (
    HeronLayoutDetector,
    NullVisualBackend,
    VisualBackend,
    VisualStore,
    extract_chart_embedded_labels,
    render_pdf_region,
)
from cr.search.doc_router import DocRouterBM25F, log_softmax_prior

_VISUAL_QUERY_RE = re.compile(
    r"\b(?:"
    r"fig\.?|chart|graph|plot|figure|diagram|schematic|flowchart|bar\s+chart|stacked\s+bar|"
    r"waterfall|donut|pie\s+chart|line\s+chart|histogram|visual|bandiera|bandiere|flag|"
    r"grafico|grafici|figura|figure|schema|schemi|diagramma|istogramma|torta|barre|"
    r"curva|andamento\s+grafico|blocchi|circuito|mappa|slide|infografic[ah]|infographic"
    r")\b",
    re.IGNORECASE,
)

_TABLE_QUERY_RE = re.compile(
    r"\b(?:"
    r"table|tabella|prospetto|colonna|column|riga|row|breakdown|ripartizione|"
    r"ebitda|ebit|ricavi|revenue|revenues|fatturato|utile|net\s+income|capex|pfn|"
    r"net\s+debt|indebitamento|emissioni|emissions|scope\s*[123]|mwh|gwh|tco2|"
    r"dipendenti|employees|headcount|margin|margine|percentage|percentuale|totale|total"
    r")\b",
    re.IGNORECASE,
)

_MULTIHOP_QUERY_RE = re.compile(
    r"\b(?:"
    r"secondo\s+il\s+riferimento|in\s+base\s+a|combinando|confronto\s+tra|rispetto\s+al\s+piano|"
    r"controllata|capogruppo|subsidiary|parent\s+company|compared\s+to|versus|vs\.?|"
    r"difference\s+between|differenza\s+tra|both|entrambe|entrambi|restated|riespost|"
    r"cross-reference|riferimento|nota\s+\d+|note\s+\d+|then|poi|quindi|and\s+what\s+is"
    r")\b",
    re.IGNORECASE,
)

_EXCEPTION_QUERY_RE = re.compile(
    r"\b(?:"
    r"eccezion|derog|salvo|esclus|esclud|limite|soglia|requisit|condizion|obblig|diviet|"
    r"except|unless|exclud|derogat|waiver|threshold|limit|cap|minimum|maximum|penalty|"
    r"sanzion|penale|nota|footnote|restated|riespost|aggiornat|revised|validit"
    r")\b",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"\b(\d+(?:[.,]\d+)?%)\b")


@dataclass
class EngineConfig:
    """Hyper-precision retrieval parameters (all generic principles, zero test-set tuning)."""

    max_hops: int = 2
    stage1_top_k: int = 72
    stage2a_top_k: int = 132  # Wide diverse candidate pool for fast screening (0.6B or GBDT)
    rerank_top_k: int = 38  # Deep verifier pool (with reserved quotas for Hop-2 bridges & visuals)
    dig_shortlist_k: int = 8
    s1_weight: float = 0.25  # Preserve calibrated Stage-1 exact-code/routing signal (docs/15!)
    max_unit_prune_tokens: int = 420
    enable_dig: bool = True
    enable_pair_verification: bool = True
    enable_exception_check: bool = True
    enable_visual_inspection: bool = True
    enable_on_demand_heron: bool = True
    enable_pruning: bool = True
    parallel_stage1: bool = True  # Multi-thread ColBERT + bm25s + PPR + SQLite on CPU
    fast_cpu_mode: bool = False  # Sub-second CPU profile (lean ColBERT, adaptive Hop-2, no Heron)
    sufficiency_threshold: float = 0.45
    min_top1_prob: float = 0.28
    strict_code_grounding: bool = True
    colbert_dir: str | None = None


def _rrf(rank: int, k: int = 40) -> float:
    return 1.0 / float(k + rank)


def _format_candidate_for_verifier(unit: CanonicalUnit, doc_meta: dict[str, Any] | None) -> str:
    """Lossless structural breadcrumb wrapper so the verifier never loses document/scope context."""
    parts: list[str] = []
    if doc_meta:
        if doc_meta.get("issuer"):
            parts.append(f"Issuer: {doc_meta['issuer']}")
        if doc_meta.get("title"):
            parts.append(f"Doc: {str(doc_meta['title'])[:110]}")
        if doc_meta.get("doc_type"):
            parts.append(f"Type: {doc_meta['doc_type']}")
    if unit.section_path:
        parts.append(f"Section: {unit.section_path[:150]}")
    parts.append(f"Kind: {unit.kind} | Page: {unit.page_start + 1}")
    header = " | ".join(parts)
    return f"[{header}]\n{unit.clean_text}"


class _DecisionSufficiencyProxy:
    """Proxy verifier injecting Decision Model ``P(answerable)`` into ``SufficiencyGate``."""

    def __init__(self, p_sufficiency: float) -> None:
        self._p = float(np.clip(p_sufficiency, 0.0, 1.0))

    def score_logits(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        return np.zeros(len(passages), dtype=np.float32)

    def score_probs(
        self, query: str, passages: Sequence[str], *, instruct: str | None = None
    ) -> np.ndarray:
        return np.full(len(passages), self._p, dtype=np.float32)

    def score_marginal_dig(
        self, query: str, selected_context: str, candidates: Sequence[str]
    ) -> np.ndarray:
        return np.zeros(len(candidates), dtype=np.float32)

    def score_sufficiency(self, query: str, evidence_context: str) -> float:
        return self._p

    def score_exception_update(
        self, query: str, base_evidence: str, candidate_notes: Sequence[str]
    ) -> np.ndarray:
        return np.zeros(len(candidate_notes), dtype=np.float32)


class HyperRetrievalEngine:
    """Full 4-view closed-loop information-theoretic retrieval engine."""

    def __init__(
        self,
        index_dir: Path | str,
        *,
        config: EngineConfig | None = None,
        verifier: EvidenceVerifier | None = None,
        fast_verifier: EvidenceVerifier | None = None,
        decision_model: HyperDecisionModel | None = None,
        visual_backend: VisualBackend | None = None,
        heron_detector: HeronLayoutDetector | None = None,
        pruner: QRHeadSaliencePruner | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.cfg = config or EngineConfig()
        db_path = self.index_dir / "hyper.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"HyperIndex database not found: {db_path}")

        self.sym = SymbolicStore(db_path, read_only=True)
        self.tree = DocumentTreeStore(self.sym.conn, read_only=True)
        self.tables = StructuredTableStore(self.sym.conn, read_only=True)
        self.visuals = VisualStore(self.sym.conn, read_only=True)
        self.graph = AssociativeGraphIndex.load(self.index_dir)
        self.bm25_units: FastBM25UnitIndex | None = FastBM25UnitIndex.load(
            self.index_dir / "bm25s_units", mmap=True
        )
        self.bm25_tables: FastBM25TableIndex | None = FastBM25TableIndex.load(
            self.index_dir / "bm25s_tables", mmap=True
        )

        self.verifier: EvidenceVerifier = verifier or LexicalHeuristicVerifier()
        self.fast_verifier: EvidenceVerifier | None = fast_verifier
        self.decision_model: HyperDecisionModel | None = decision_model
        self.visual_backend: VisualBackend = visual_backend or NullVisualBackend()
        self._heron_detector: HeronLayoutDetector | None = heron_detector
        self._heron_page_cache: dict[tuple[str, int], list[CanonicalUnit]] = {}
        self._virtual_units: dict[int, CanonicalUnit] = {}
        self._next_virtual_uid: int = -1
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=3) if self.cfg.parallel_stage1 else None
        )
        self.pruner: QRHeadSaliencePruner = pruner or QRHeadSaliencePruner(use_gpu_qrhead=False)
        self.sufficiency_gate = SufficiencyGate(
            sufficiency_threshold=self.cfg.sufficiency_threshold,
            min_top1_prob=self.cfg.min_top1_prob,
            strict_code_grounding=self.cfg.strict_code_grounding,
        )

        # Build lightweight in-memory DocRouterBM25F over documents (< 200 ms even at 20M!)
        self._doc_meta: dict[str, dict[str, Any]] = {}
        self._doc_header_cache: dict[str, str] = {}
        doc_ids: list[str] = []
        doc_texts: dict[str, str] = {}
        rows = self.sym.conn.execute(
            """
            SELECT doc_id, title, lang, issuer, doc_type, n_pages, n_tokens,
                   pdf_path, cover_excerpt, clean_text
            FROM documents ORDER BY doc_id
            """
        ).fetchall()
        for r in rows:
            did = str(r["doc_id"])
            doc_ids.append(did)
            prefix = " ".join(p for p in (str(r["issuer"]), str(r["title"])) if p).strip()
            body = str(r["clean_text"])
            doc_texts[did] = f"{prefix}\n{body}" if prefix else body
            self._doc_meta[did] = {
                "doc_id": did,
                "title": str(r["title"]),
                "lang": str(r["lang"]),
                "issuer": str(r["issuer"]),
                "doc_type": str(r["doc_type"]),
                "n_pages": int(r["n_pages"]),
                "n_tokens": int(r["n_tokens"]),
                "pdf_path": str(r["pdf_path"]),
                "cover_excerpt": str(r["cover_excerpt"]),
            }
            self._doc_header_cache[did] = (
                f"{r['issuer'] or ''} {r['title'] or ''} {r['cover_excerpt'] or ''}"
            )
        self._doc_ids = doc_ids
        self._doc_router = DocRouterBM25F(doc_ids, doc_texts) if doc_ids else None

        # In-memory unit span & doc-id lookup (<3MB at 20M) for lock-free ColBERT mapping
        self._unit_doc_map: dict[int, str] = {}
        self._doc_unit_spans: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        span_buckets: dict[str, tuple[list[int], list[int], list[int]]] = {}
        for ur in self.sym.conn.execute(
            "SELECT unit_id, doc_id, char_start, char_end FROM units ORDER BY doc_id, char_start"
        ):
            uid_i = int(ur[0])
            did_s = str(ur[1])
            cs_i, ce_i = int(ur[2]), int(ur[3])
            self._unit_doc_map[uid_i] = did_s
            if cs_i >= 0 and ce_i > cs_i:
                b = span_buckets.get(did_s)
                if b is None:
                    span_buckets[did_s] = ([cs_i], [ce_i], [uid_i])
                else:
                    b[0].append(cs_i)
                    b[1].append(ce_i)
                    b[2].append(uid_i)
        for did_s, (cs_l, ce_l, u_l) in span_buckets.items():
            self._doc_unit_spans[did_s] = (
                np.asarray(cs_l, dtype=np.int64),
                np.asarray(ce_l, dtype=np.int64),
                np.asarray(u_l, dtype=np.int64),
            )

        # Optional multi-vector ColBERT view (loaded lazily if present)
        self._colbert_plaid: Any = None
        self._colbert_qenc: Any = None
        self._colbert_bounds: np.ndarray | None = None
        self._colbert_offsets: np.ndarray | None = None
        self._colbert_doc_ids: list[str] = []
        self._init_optional_colbert()

    def _init_optional_colbert(self) -> None:
        cdir = Path(self.cfg.colbert_dir) if self.cfg.colbert_dir else (self.index_dir / "colbert")
        meta_p = cdir / "corpus_meta.npz"
        if not (cdir.is_dir() and meta_p.is_file()):
            return
        try:
            from cr.search import colbert_long as CL
            from cr.train.fast_eval import DevCorpus

            meta = np.load(meta_p, allow_pickle=True)
            self._colbert_doc_ids = [str(x) for x in meta["doc_ids"].tolist()]
            self._colbert_bounds = np.asarray(meta["bounds"], dtype=np.int64)
            off_p = cdir / "offsets_i32.npy"
            offsets_views: list[np.ndarray] = []
            if off_p.is_file():
                self._colbert_offsets = np.load(off_p, mmap_mode="r")
                for i in range(len(self._colbert_doc_ids)):
                    s, e = int(self._colbert_bounds[i]), int(self._colbert_bounds[i + 1])
                    offsets_views.append(self._colbert_offsets[s:e])
            stub_corpus = DevCorpus(
                hidden_dir=cdir,
                doc_ids=self._colbert_doc_ids,
                bounds=self._colbert_bounds,
                offsets=offsets_views,
                excluded=np.zeros(0, dtype=bool),
                texts={},
            )
            self._colbert_plaid = CL.PlaidChunkFreeIndex.load(cdir, stub_corpus, device="cpu")
            ckpt = Path("models/built/colbert")
            if not (ckpt / "model_int8.onnx").is_file():
                alt = Path(__file__).resolve().parents[3] / "models" / "built" / "colbert"
                if (alt / "model_int8.onnx").is_file():
                    ckpt = alt
            if (ckpt / "model_int8.onnx").is_file():
                self._colbert_qenc = CL.OnnxColBERTQueryEncoder(str(ckpt), local_files_only=True)
        except Exception as exc:
            import sys

            print(
                f"[hyper] Warning: failed to load ColBERT view from {cdir}: {exc}", file=sys.stderr
            )
            self._colbert_plaid = None
            self._colbert_qenc = None

    def close(self) -> None:
        if self._executor is not None:
            with contextlib.suppress(Exception):
                self._executor.shutdown(wait=False)
            self._executor = None
        if self._colbert_plaid is not None:
            with contextlib.suppress(Exception):
                self._colbert_plaid.close()
        self.sym.close()

    def _get_units_any(self, unit_ids: Sequence[int]) -> dict[int, CanonicalUnit]:
        """Resolve both SQLite units (``uid > 0``) and virtual Heron units (``uid < 0``)."""
        pos = [int(u) for u in unit_ids if int(u) > 0]
        out = self.sym.get_units(pos) if pos else {}
        for u in unit_ids:
            iu = int(u)
            if iu < 0 and iu in self._virtual_units:
                out[iu] = self._virtual_units[iu]
        return out

    def _get_unit_any(self, uid: int) -> CanonicalUnit | None:
        iu = int(uid)
        if iu < 0:
            return self._virtual_units.get(iu)
        return self.sym.get_unit(iu)

    def _resolve_text_cross_refs(
        self, doc_ids: Sequence[str], text: str, *, max_per_ref: int = 4
    ) -> list[tuple[CanonicalUnit, str]]:
        """Resolve explicit page/section/table/figure pointers inside ``text`` on ``doc_ids``."""
        refs = extract_cross_refs(text)
        if not refs or not doc_ids:
            return []
        hits: list[tuple[CanonicalUnit, str]] = []
        seen_uids: set[int] = set()
        for xr in refs[:8]:
            for did in doc_ids:
                dmeta = self._doc_meta.get(did)
                n_pages = int(dmeta.get("n_pages", 0)) if dmeta else 0
                cand_units: list[CanonicalUnit] = []
                if xr.ref_kind == "page":
                    # Handle both "293" and hyphenated catalog numbers like "2-60" -> 60
                    tail_num = xr.target.split("-")[-1].split(".")[-1]
                    if tail_num.isdigit():
                        p_num = int(tail_num)
                        for p0 in (p_num - 1, p_num, p_num - 2):
                            if p0 >= 0 and (n_pages <= 0 or p0 < n_pages):
                                cand_units.extend(
                                    self.sym.find_doc_units_by_page(did, p0, limit=max_per_ref)
                                )
                                if len(cand_units) >= max_per_ref * 2:
                                    break
                elif xr.ref_kind == "section":
                    rows = self.sym.conn.execute(
                        """
                        SELECT page_start FROM tree_nodes
                        WHERE doc_id = ? AND (section_num = ? OR title LIKE ?)
                        ORDER BY level DESC LIMIT 2
                        """,
                        (did, xr.target, f"%{xr.target}%"),
                    ).fetchall()
                    for r in rows:
                        cand_units.extend(
                            self.sym.find_doc_units_by_page(
                                did, int(r["page_start"]), limit=max_per_ref
                            )
                        )
                else:
                    if self.bm25_units is not None:
                        fts_r = self.bm25_units.search(
                            xr.raw_match, doc_ids=[did], top_k=max_per_ref
                        )
                    else:
                        fts_r = self.sym.search_fts(xr.raw_match, doc_ids=[did], top_k=max_per_ref)
                    if fts_r:
                        umap = self.sym.get_units([u for u, _ in fts_r])
                        cand_units.extend(umap[u] for u, _ in fts_r if u in umap)

                for cu in cand_units[:max_per_ref]:
                    if cu.unit_id not in seen_uids:
                        seen_uids.add(cu.unit_id)
                        hits.append((cu, f"{xr.ref_kind}:{xr.raw_match}"))
        return hits

    def _detect_heron_page_units(self, doc_id: str, page_idx: int) -> list[CanonicalUnit]:
        """On-demand GPU Heron chart/figure detection for a candidate PDF page (cached)."""
        key = (doc_id, int(page_idx))
        if key in self._heron_page_cache:
            return self._heron_page_cache[key]

        dmeta = self._doc_meta.get(doc_id)
        pdf_p = dmeta.get("pdf_path", "") if dmeta else ""
        if not pdf_p or not Path(pdf_p).is_file():
            self._heron_page_cache[key] = []
            return []

        try:
            import pymupdf

            doc = pymupdf.open(pdf_p)
            try:
                if page_idx < 0 or page_idx >= len(doc):
                    self._heron_page_cache[key] = []
                    return []
                rect = doc[page_idx].rect
                pw, ph = float(rect.width), float(rect.height)
            finally:
                doc.close()

            if self._heron_detector is None:
                self._heron_detector = HeronLayoutDetector()

            img = render_pdf_region(pdf_p, page_idx, None, dpi=115)
            dets = self._heron_detector.detect_page(
                img, page_width_pt=pw, page_height_pt=ph, want_labels=("picture",)
            )
        except Exception:
            self._heron_page_cache[key] = []
            return []

        if not dets:
            self._heron_page_cache[key] = []
            return []

        # Sort by area * score descending and keep top 3 real visual regions
        dets.sort(
            key=lambda d: (
                -(
                    max(1.0, (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
                    * float(d["score"])
                )
            )
        )
        page_units = self.sym.find_doc_units_by_page(doc_id, page_idx, limit=24)
        doc_title = str(dmeta.get("title", doc_id)) if dmeta else doc_id
        sec_path = next((u.section_path for u in page_units if u.section_path), "")

        # Pick best caption/heading candidate on this page for char-span grounding
        cap_cands = [u for u in page_units if u.kind == "caption" and u.char_start >= 0]
        if not cap_cands:
            cap_cands = [
                u
                for u in page_units
                if u.char_start >= 0
                and (
                    u.kind == "heading"
                    or bool(
                        re.search(
                            r"\b(?:fig\.?|figura|figure|grafico|chart|diagram|schema)\b",
                            u.clean_text[:180],
                            re.IGNORECASE,
                        )
                    )
                )
            ]

        out: list[CanonicalUnit] = []
        for idx_d, det in enumerate(dets[:3]):
            bbox = det["bbox"]
            emb_labels = ""
            with contextlib.suppress(Exception):
                emb_labels = extract_chart_embedded_labels(pdf_p, page_idx, bbox)

            # Match caption unit by lexical overlap with chart labels or ordinal position
            matched_cap: CanonicalUnit | None = None
            if cap_cands:
                if emb_labels:
                    lbl_low = emb_labels.lower()
                    best_ov = -1
                    for cu in cap_cands:
                        toks = [w for w in cu.clean_text.lower().split() if len(w) >= 4]
                        ov = sum(1 for w in toks if w in lbl_low)
                        if ov > best_ov:
                            best_ov = ov
                            matched_cap = cu
                if matched_cap is None:
                    matched_cap = cap_cands[min(idx_d, len(cap_cands) - 1)]

            cap_txt = matched_cap.clean_text[:280] if matched_cap is not None else ""
            cs = matched_cap.char_start if matched_cap is not None else -1
            ce = matched_cap.char_end if matched_cap is not None else -1
            parts = [f"[Visual Figure (Heron) | {doc_title} | {sec_path} | Page {page_idx + 1}]"]
            if cap_txt:
                parts.append(f"Caption: {cap_txt}")
            if emb_labels:
                parts.append(f"Chart Labels: {emb_labels}")
            c_txt = "\n".join(parts)

            v_uid = self._next_virtual_uid
            self._next_virtual_uid -= 1
            vu = CanonicalUnit(
                unit_id=v_uid,
                doc_id=doc_id,
                kind="figure",
                char_start=cs,
                char_end=ce,
                page_start=page_idx,
                page_end=page_idx,
                clean_text=c_txt,
                raw_text=c_txt,
                section_path=sec_path,
                title=cap_txt[:120] or doc_title,
                bbox=bbox,
                n_tokens=estimate_tokens(c_txt),
                metadata={"source": "heron_on_demand", "confidence": round(float(det["score"]), 3)},
            )
            self._virtual_units[v_uid] = vu
            out.append(vu)

        self._heron_page_cache[key] = out
        return out

    @staticmethod
    def _select_diverse_pool(
        cand_scores: dict[int, float],
        cand_channels: dict[int, set[str]],
        *,
        limit: int,
    ) -> list[int]:
        """Build a channel-balanced candidate pool so no single channel/doc starves others."""
        if len(cand_scores) <= limit:
            return [u for u, _ in sorted(cand_scores.items(), key=lambda x: -x[1])]

        global_order = [u for u, _ in sorted(cand_scores.items(), key=lambda x: -x[1])]
        selected: list[int] = []
        seen: set[int] = set()

        def _take(uids: Sequence[int], cap: int) -> None:
            added = 0
            for u in uids:
                if u in seen:
                    continue
                seen.add(u)
                selected.append(u)
                added += 1
                if added >= cap or len(selected) >= limit:
                    break

        # 1. Core global leaders
        _take(global_order, max(24, limit // 3))

        # 2. Guaranteed orthogonal channel quotas
        channel_quotas = (
            ("colbert_multivector", 22),
            ("per_doc_fts", 16),
            ("structured_table", 14),
            ("per_doc_table", 10),
            ("exact_code", 14),
            ("visual_chart", 12),
            ("query_pointer", 10),
            ("hipporag_ppr", 14),
            ("pageindex_tree", 10),
        )
        for ch_name, q_cap in channel_quotas:
            if len(selected) >= limit:
                break
            ch_uids = [u for u in global_order if ch_name in cand_channels.get(u, ())]
            _take(ch_uids, q_cap)

        # 3. Fill any remaining slots by global score
        if len(selected) < limit:
            _take(global_order, limit - len(selected))
        return selected[:limit]

    # ------------------------------------------------------------------
    # Phase 0: Structured Query Analyzer
    # ------------------------------------------------------------------

    def analyze_query(self, question: str) -> QueryProfile:
        """Analyze query into codes, acronyms, periods, categories, entities, and facets."""
        q_clean = clean_text_fast(question).strip()
        lang = detect_language(q_clean)
        # Extract codes before en-dash normalization so ranges (DMG7000–DMG9000) split cleanly
        codes = extract_codes(question)
        canon_codes = [canonicalize_code(c) for c in codes]
        periods = extract_periods(q_clean)
        period_keys = {re.sub(r"\s+", "", p).upper() for p in periods}
        numbered_cats = extract_numbered_categories(q_clean)
        acronyms = [a for a in extract_acronyms(q_clean) if a.upper() not in period_keys]
        # Expand acronyms from corpus-mined dictionary
        expanded = self.sym.expand_acronyms(acronyms)
        entities = extract_entities(q_clean, max_entities=12)
        years = extract_years(q_clean)
        numbers = _NUMBER_RE.findall(q_clean)
        scopes = detect_scopes(q_clean)

        # Also attempt reverse lookup for multi-word entities that match known acronyms
        for ent in entities:
            rev = self.sym.reverse_lookup_acronym(ent)
            for a in rev:
                if a not in acronyms and a.upper() not in period_keys:
                    acronyms.append(a)
                    expanded.setdefault(a, []).append(ent)

        needs_visual = bool(_VISUAL_QUERY_RE.search(q_clean))
        needs_table = bool(_TABLE_QUERY_RE.search(q_clean))
        needs_multihop = bool(_MULTIHOP_QUERY_RE.search(q_clean)) or len(entities) >= 2
        needs_exception = bool(_EXCEPTION_QUERY_RE.search(q_clean))

        facets: list[QueryFacet] = []
        seen_f: set[tuple[str, str]] = set()

        def _add_facet(
            kind: Any,
            val: str,
            canon: str,
            aliases: Sequence[str] = (),
            weight: float = 1.0,
            required: bool = True,
        ) -> None:
            key = (kind, canon)
            if not canon or key in seen_f:
                return
            seen_f.add(key)
            facets.append(
                QueryFacet(
                    kind=kind,
                    value=val,
                    canonical=canon,
                    aliases=tuple(aliases),
                    weight=weight,
                    required=required,
                )
            )

        for c, cc in zip(codes, canon_codes, strict=False):
            _add_facet("code", c, cc, weight=2.4, required=True)
        for acr in acronyms:
            _add_facet(
                "acronym",
                acr,
                acr.lower(),
                aliases=expanded.get(acr, ()),
                weight=1.5,
                required=True,
            )
        for per in periods:
            _add_facet("period", per, re.sub(r"\s+", "", per).lower(), weight=1.7, required=True)
        for nc in numbered_cats:
            _add_facet("category", nc, canonicalize_code(nc), weight=1.6, required=True)
        for ent in entities:
            _add_facet("entity", ent, ent.lower(), weight=1.4, required=True)
        for y in years:
            _add_facet("year", y, y, weight=1.15, required=True)
        for sc in scopes:
            _add_facet("scope", sc, sc, weight=1.25, required=False)

        return QueryProfile(
            raw_query=question,
            clean_query=q_clean,
            lang=lang,
            exact_codes=codes,
            canonical_codes=canon_codes,
            acronyms=acronyms,
            expanded_aliases=expanded,
            entities=entities,
            years=years,
            periods=periods,
            numbered_categories=numbered_cats,
            numbers=numbers,
            scope_terms=scopes,
            facets=facets,
            needs_table=needs_table,
            needs_visual=needs_visual,
            needs_multihop=needs_multihop,
            needs_exception_check=needs_exception,
        )

    # ------------------------------------------------------------------
    # Main Closed-Loop Query Pipeline
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        *,
        budget_tokens: int = 2048,
        top_k: int | None = None,
        doc_ids: Sequence[str] | None = None,
        collect_diagnostics: dict[str, Any] | None = None,
    ) -> HyperQueryResult:
        """Execute full 4-view closed-loop information-theoretic retrieval."""
        t_start = time.perf_counter()
        profile = self.analyze_query(question)
        trace: list[dict[str, Any]] = []
        allowed_docs = list(doc_ids) if doc_ids is not None else None

        # Candidate state keyed by unit_id
        cand_scores: dict[int, float] = {}
        cand_channels: dict[int, set[str]] = {}
        cand_channel_scores: dict[int, dict[str, float]] = {}
        cand_hop: dict[int, int] = {}
        cand_bridges: dict[int, list[int]] = {}
        bridge_pairs: list[tuple[int, int, str]] = []  # (hop1_uid, hop2_uid, reason)

        def _add_cand(uid: int, score: float, channel: str, hop: int = 1) -> None:
            if uid == 0 or score <= 0.0:
                return
            sc_f = float(score)
            cand_scores[uid] = cand_scores.get(uid, 0.0) + sc_f
            cand_channels.setdefault(uid, set()).add(channel)
            ch_sc = cand_channel_scores.setdefault(uid, {})
            ch_sc[channel] = ch_sc.get(channel, 0.0) + sc_f
            if uid not in cand_hop:
                cand_hop[uid] = hop

        # ==============================================================
        # HOP 1: Multi-View Orthogonal Recall (Parallelized on CPU!)
        # ==============================================================
        t_s1 = time.perf_counter()

        # 1A. Document Router (BM25F, ~0.1 ms)
        doc_priors: dict[str, float] = {}
        doc_rank_map: dict[str, int] = {}
        top_routed_docs: list[str] = []
        colbert_lp: np.ndarray | None = None
        if self._doc_router is not None and len(self._doc_ids) > 0:
            exp_str = " ".join(e for exps in profile.expanded_aliases.values() for e in exps[:2])
            router_q = f"{profile.clean_query} {exp_str}".strip()
            raw_bm = self._doc_router.score(router_q)
            lp = log_softmax_prior(raw_bm, temperature=1.0)
            probs = np.exp(lp - lp.max())
            probs /= max(float(probs.sum()), 1e-12)
            lp_by_doc: dict[str, float] = {}
            for did, p_val, lp_val in zip(self._doc_ids, probs, lp, strict=False):
                lp_by_doc[did] = float(lp_val)
                if allowed_docs is not None and did not in allowed_docs:
                    continue
                doc_priors[did] = float(p_val)
            ranked_docs = sorted(doc_priors.items(), key=lambda x: -x[1])
            top_routed_docs = [d for d, _ in ranked_docs[:12]]
            doc_rank_map = {d: r for r, (d, _) in enumerate(ranked_docs, start=1)}
            if allowed_docs is None and len(self._colbert_doc_ids) > 1:
                min_lp = float(lp.min()) if len(lp) > 0 else -10.0
                colbert_lp = np.asarray(
                    [lp_by_doc.get(d, min_lp) for d in self._colbert_doc_ids], dtype=np.float64
                )

        extra_alias_terms = [e for exps in profile.expanded_aliases.values() for e in exps[:2]]
        n_bal_docs = 4 if profile.needs_multihop else 3
        bal_docs = [
            did
            for d_rank, did in enumerate(top_routed_docs[:n_bal_docs], start=1)
            if d_rank <= 2 or doc_priors.get(did, 0.0) >= 0.025
        ]
        seed_concepts = self.graph.match_query_concepts(
            codes=profile.exact_codes,
            acronyms=profile.acronyms,
            entities=profile.entities,
            expanded_aliases=profile.expanded_aliases,
        )

        # Launch GIL-releasing C++/Rust/NumPy channels concurrently while main thread runs SQLite!
        fut_colbert = None
        fut_bm25 = None
        fut_ppr = None
        if self._executor is not None:
            if self._colbert_plaid is not None and self._colbert_qenc is not None:
                fut_colbert = self._executor.submit(
                    self._colbert_search_lockfree,
                    profile.clean_query,
                    allowed_docs,
                    max_wins=50 if self.cfg.fast_cpu_mode else 60,
                    fast=self.cfg.fast_cpu_mode,
                    lp=colbert_lp,
                )
            if self.bm25_units is not None and self.bm25_tables is not None:
                fut_bm25 = self._executor.submit(
                    self._bm25s_stage1_search,
                    profile,
                    extra_alias_terms,
                    allowed_docs,
                    bal_docs,
                )
            if seed_concepts:
                fut_ppr = self._executor.submit(
                    self.graph.personalized_pagerank,
                    seed_units=None,
                    seed_concepts=seed_concepts,
                    restart_prob=0.20,
                    max_iter=8 if self.cfg.fast_cpu_mode else 10,
                    top_k=48,
                )

        # Main thread runs lightweight SQLite channels (100% single-thread SQLite safety!)
        tree_hits = self.tree.route_sections(
            profile.clean_query,
            doc_ids=allowed_docs,
            years=profile.years,
            scopes=profile.scope_terms,
            top_k=20,
        )
        for rank, th in enumerate(tree_hits[:12], start=1):
            branch_units = self.sym.find_doc_units_by_page(th["doc_id"], th["page_start"], limit=4)
            for bu in branch_units:
                if bu.char_start < 0 or (
                    bu.char_start < th["char_end"] and bu.char_end > th["char_start"]
                ):
                    _add_cand(bu.unit_id, 0.90 * _rrf(rank, k=30), "pageindex_tree", hop=1)

        if top_routed_docs:
            q_ptr_hits = self._resolve_text_cross_refs(
                top_routed_docs[:3], profile.clean_query, max_per_ref=4
            )
            for rank, (cu, _lbl) in enumerate(q_ptr_hits[:16], start=1):
                _add_cand(cu.unit_id, 1.30 * _rrf(rank, k=20), "query_pointer", hop=1)

        code_hits = self.sym.search_exact_codes(
            profile.exact_codes,
            acronyms=profile.acronyms,
            doc_ids=allowed_docs,
            top_k=self.cfg.stage1_top_k,
        )
        for rank, (uid, _sc, matched) in enumerate(code_hits, start=1):
            has_exact_code = any(m in profile.exact_codes for m in matched)
            w = 3.2 if has_exact_code else 1.5
            _add_cand(uid, w * _rrf(rank, k=20), "exact_code", hop=1)

        vis_hits = self.visuals.search_visuals(
            f"{profile.clean_query} {' '.join(extra_alias_terms)}",
            doc_ids=allowed_docs,
            top_k=24,
        )
        vis_w = 2.8 if profile.needs_visual else 1.0
        for rank, vh in enumerate(vis_hits, start=1):
            _add_cand(int(vh["unit_id"]), vis_w * _rrf(rank, k=20), "visual_chart", hop=1)

        if profile.needs_visual and top_routed_docs:
            for d_rank, did in enumerate(top_routed_docs[:4], start=1):
                doc_vis = self.sym.conn.execute(
                    "SELECT unit_id FROM visual_units WHERE doc_id = ? LIMIT 10", (did,)
                ).fetchall()
                for vr in doc_vis:
                    _add_cand(
                        int(vr["unit_id"]), 0.7 * _rrf(d_rank, k=20), "visual_doc_pool", hop=1
                    )

        # Collect or run BM25s / SQLite FTS5 + Table channels
        seen_tbl_u: set[int] = set()
        if fut_bm25 is not None:
            fts_hits, per_doc_fts, tbl_hits, per_doc_tbl = fut_bm25.result()
        elif self.bm25_units is not None and self.bm25_tables is not None:
            fts_hits, per_doc_fts, tbl_hits, per_doc_tbl = self._bm25s_stage1_search(
                profile, extra_alias_terms, allowed_docs, bal_docs
            )
        else:
            fts_hits = self.sym.search_fts(
                profile.clean_query,
                extra_terms=extra_alias_terms,
                doc_ids=allowed_docs,
                top_k=self.cfg.stage1_top_k,
            )
            per_doc_fts = {}
            per_doc_tbl = {}
            if len(self._doc_ids) >= 2 and bal_docs:
                for did in bal_docs:
                    per_doc_fts[did] = self.sym.search_fts(
                        profile.clean_query,
                        extra_terms=extra_alias_terms,
                        doc_ids=[did],
                        top_k=12,
                    )
                    per_doc_tbl[did] = self.tables.search_table_rows(
                        profile.clean_query,
                        doc_ids=[did],
                        years=profile.years,
                        scopes=profile.scope_terms,
                        top_k=8,
                    )
            tbl_hits = self.tables.search_table_rows(
                profile.clean_query,
                doc_ids=allowed_docs,
                years=profile.years,
                scopes=profile.scope_terms,
                top_k=44,
            )

        for rank, (uid, _sc) in enumerate(fts_hits, start=1):
            _add_cand(uid, 1.6 * _rrf(rank, k=30), "symbolic_fts", hop=1)
        for _did, d_fts in per_doc_fts.items():
            for rank, (uid, _sc) in enumerate(d_fts, start=1):
                _add_cand(uid, 1.15 * _rrf(rank, k=25), "per_doc_fts", hop=1)
        for _did, d_tbl in per_doc_tbl.items():
            seen_dt: set[int] = set()
            dt_r = 0
            for th in d_tbl:
                uid = int(th["unit_id"])
                if uid in seen_dt:
                    continue
                seen_dt.add(uid)
                dt_r += 1
                _add_cand(uid, 1.35 * _rrf(dt_r, k=25), "per_doc_table", hop=1)
        tbl_w = 2.4 if profile.needs_table else 1.25
        t_rank = 0
        for th in tbl_hits:
            uid = int(th["unit_id"])
            if uid in seen_tbl_u:
                continue
            seen_tbl_u.add(uid)
            t_rank += 1
            _add_cand(uid, tbl_w * _rrf(t_rank, k=25), "structured_table", hop=1)

        # Collect or run ColBERT multi-vector channel
        if fut_colbert is not None:
            cb_pairs = fut_colbert.result()
        elif self._colbert_plaid is not None and self._colbert_qenc is not None:
            cb_pairs = self._colbert_search_lockfree(
                profile.clean_query,
                allowed_docs,
                max_wins=50 if self.cfg.fast_cpu_mode else 60,
                fast=self.cfg.fast_cpu_mode,
                lp=colbert_lp,
            )
        else:
            cb_pairs = []
        for uid, cb_sc in cb_pairs:
            _add_cand(uid, cb_sc, "colbert_multivector", hop=1)

        # Collect or run HippoRAG 2 PPR
        if fut_ppr is not None:
            ppr_hits = fut_ppr.result()
        else:
            top_hop1_anchors = sorted(cand_scores.items(), key=lambda x: -x[1])[:12]
            seed_units = {uid: sc for uid, sc in top_hop1_anchors}
            ppr_hits = self.graph.personalized_pagerank(
                seed_units=seed_units,
                seed_concepts=seed_concepts,
                restart_prob=0.20,
                max_iter=8 if self.cfg.fast_cpu_mode else 10,
                top_k=48,
            )
        for rank, ph in enumerate(ppr_hits, start=1):
            _add_cand(ph.unit_id, 1.35 * _rrf(rank, k=28), "hipporag_ppr", hop=1)

        # Apply mild calibrated document-prior boost in O(1) RAM (zero SQLite roundtrip!)
        if doc_priors:
            for uid in list(cand_scores.keys()):
                did = self._unit_doc_map.get(uid)
                if did is None:
                    vu = self._virtual_units.get(uid)
                    did = vu.doc_id if vu is not None else None
                if did is None:
                    continue
                if allowed_docs is not None and did not in allowed_docs:
                    cand_scores.pop(uid, None)
                    continue
                dp = doc_priors.get(did, 0.0)
                if dp > 0.0:
                    cand_scores[uid] *= 1.0 + 0.35 * min(1.0, dp * 3.0)

        ms_s1 = (time.perf_counter() - t_s1) * 1000.0
        trace.append(
            {
                "phase": "hop1_multiview",
                "n_candidates": len(cand_scores),
                "top_docs": top_routed_docs[:5],
                "n_code_hits": len(code_hits),
                "n_table_hits": len(seen_tbl_u),
                "n_visual_hits": len(vis_hits),
                "n_colbert_hits": len(cb_pairs),
                "n_ppr_hits": len(ppr_hits),
            }
        )

        # Helper to pack CandidateSignalRow for the sub-2ms Decision Model
        def _build_signal_rows(
            uids: Sequence[int], umap: dict[int, CanonicalUnit]
        ) -> list[CandidateSignalRow]:
            out_r: list[CandidateSignalRow] = []
            for u_i in uids:
                u_obj = umap[u_i]
                did = u_obj.doc_id
                out_r.append(
                    CandidateSignalRow(
                        unit=u_obj,
                        stage1_score=float(cand_scores.get(u_i, 0.0)),
                        channels=cand_channels.get(u_i, set()),
                        channel_scores=cand_channel_scores.get(u_i, {}),
                        hop=cand_hop.get(u_i, 1),
                        doc_prior=float(doc_priors.get(did, 0.0)),
                        doc_rank=int(doc_rank_map.get(did, 99)),
                        doc_header_text=self._doc_header_cache.get(did, ""),
                    )
                )
            return out_r

        # ==============================================================
        # STAGE 2A: Wide Channel-Balanced Screening (0.6B OR Decision Model)
        # ==============================================================
        s2a_pool = self._select_diverse_pool(
            cand_scores, cand_channels, limit=int(self.cfg.stage2a_top_k)
        )
        s2a_units_map = self._get_units_any(s2a_pool)
        s2a_pool = [u for u in s2a_pool if u in s2a_units_map]
        s2a_score_map: dict[int, float] = {}
        s2a_dm_probs: np.ndarray = np.zeros(0, dtype=np.float32)

        if self.fast_verifier is not None and s2a_pool:
            s2a_texts = [
                _format_candidate_for_verifier(
                    s2a_units_map[u], self._doc_meta.get(s2a_units_map[u].doc_id)
                )
                for u in s2a_pool
            ]
            f_logits = self.fast_verifier.score_logits(
                profile.raw_query, s2a_texts, instruct=INSTRUCT_RELEVANCE
            )
            s1_arr = np.asarray([cand_scores[u] for u in s2a_pool], dtype=np.float64)
            s1_z_a = (
                (s1_arr - s1_arr.mean()) / max(float(s1_arr.std()), 1e-6)
                if len(s1_arr) > 1
                else np.zeros_like(s1_arr)
            )
            f_z = (
                (f_logits - f_logits.mean()) / max(float(f_logits.std()), 1e-6)
                if len(f_logits) > 1
                else np.zeros_like(f_logits)
            )
            comb_a = 0.72 * f_z + 0.28 * s1_z_a
            if profile.canonical_codes:
                for i, uid in enumerate(s2a_pool):
                    uc = canonicalize_code(s2a_units_map[uid].clean_text)
                    if any(cc in uc for cc in profile.canonical_codes):
                        comb_a[i] += 0.60
            for uid, val in zip(s2a_pool, comb_a, strict=False):
                s2a_score_map[uid] = float(val)
            s2a_ranked = sorted(s2a_pool, key=lambda u: -s2a_score_map[u])
        elif self.decision_model is not None and s2a_pool:
            s2a_rows = _build_signal_rows(s2a_pool, s2a_units_map)
            dm_logits_a, s2a_dm_probs, _ = self.decision_model.score_candidates(profile, s2a_rows)
            for uid, val in zip(s2a_pool, dm_logits_a, strict=False):
                s2a_score_map[uid] = float(val)
            s2a_ranked = sorted(s2a_pool, key=lambda u: -s2a_score_map[u])
        else:
            for uid in s2a_pool:
                s2a_score_map[uid] = float(cand_scores.get(uid, 0.0))
            s2a_ranked = list(s2a_pool)

        # Select diverse Hop-1 anchors (ensuring multi-doc representation on cross-doc queries)
        hop1_top_uids: list[int] = list(s2a_ranked[:8])
        if profile.needs_multihop and len(s2a_ranked) > 8:
            seen_h1 = set(hop1_top_uids)
            doc_counts: dict[str, int] = {}
            for u in hop1_top_uids:
                d = s2a_units_map[u].doc_id
                doc_counts[d] = doc_counts.get(d, 0) + 1
            for u in s2a_ranked[8:40]:
                d = s2a_units_map[u].doc_id
                if doc_counts.get(d, 0) < 2 and len(hop1_top_uids) < 12 and u not in seen_h1:
                    seen_h1.add(u)
                    hop1_top_uids.append(u)
                    doc_counts[d] = doc_counts.get(d, 0) + 1
        hop1_units = {u: s2a_units_map[u] for u in hop1_top_uids if u in s2a_units_map}

        # ==============================================================
        # HOP 2–3: Closed-Loop BED-LLM EIG Controller (Guided by Verified Anchors)
        # ==============================================================
        t_loop = time.perf_counter()
        hops_executed = 1
        hop1_baseline_set = set(s2a_ranked[:26])
        hop2_new_uids: list[int] = []
        hop2_new_seen: set[int] = set()
        hop2_visual_uids: list[int] = []
        hop2_subqueries: dict[int, str] = {}
        exc_candidates: list[int] = []
        visual_notes: dict[int, str] = {}

        def _register_hop2(uid: int, score: float, channel: str, sub_q: str = "") -> None:
            _add_cand(uid, score, channel, hop=2)
            if uid not in hop1_baseline_set and uid not in hop2_new_seen:
                hop2_new_seen.add(uid)
                hop2_new_uids.append(uid)
            if sub_q and uid not in hop2_subqueries:
                hop2_subqueries[uid] = sub_q

        if self.cfg.max_hops >= 2 and hop1_top_uids:
            # Diagnose current evidence state: which facets are still uncovered?
            top_text_blob = "\n".join(
                hop1_units[u].clean_text for u in hop1_top_uids[:6] if u in hop1_units
            )
            hop1_doc_hdr = "\n".join(
                dict.fromkeys(
                    self._doc_header_cache.get(hop1_units[u].doc_id, "")
                    for u in hop1_top_uids[:6]
                    if u in hop1_units
                )
            )
            uncovered_facets = [
                f
                for f in profile.facets
                if not check_facet_grounding(f, top_text_blob, doc_headers_text=hop1_doc_hdr)
            ]

            # Action A: Deterministic Cross-Reference Jumps (DB tree_xrefs + Live Text XRefs)
            pos_h1 = [u for u in hop1_top_uids[:8] if u > 0]
            xrefs = self.tree.get_unit_cross_refs(pos_h1) if pos_h1 else []
            xref_added = 0
            for xr in xrefs[:16]:
                tgt_pg = xr["target_page"] if xr["target_page"] is not None else xr["page_start"]
                if tgt_pg is None:
                    continue
                tgt_units = self.sym.find_doc_units_by_page(xr["doc_id"], int(tgt_pg), limit=4)
                for tu in tgt_units:
                    if tu.unit_id == int(xr["src_unit_id"]):
                        continue
                    _register_hop2(tu.unit_id, 0.085, "hop2_xref_jump")
                    cand_bridges.setdefault(tu.unit_id, []).append(int(xr["src_unit_id"]))
                    bridge_pairs.append(
                        (int(xr["src_unit_id"]), tu.unit_id, f"xref:{xr['raw_match']}")
                    )
                    xref_added += 1

            for src_u in hop1_top_uids[:6]:
                u = hop1_units.get(src_u)
                if u is None:
                    continue
                live_xrs = self._resolve_text_cross_refs([u.doc_id], u.clean_text, max_per_ref=3)
                for tu, lbl in live_xrs[:8]:
                    if tu.unit_id == src_u:
                        continue
                    _register_hop2(tu.unit_id, 0.09, "hop2_live_xref")
                    cand_bridges.setdefault(tu.unit_id, []).append(src_u)
                    bridge_pairs.append((src_u, tu.unit_id, f"live_xref:{lbl}"))
                    xref_added += 1

            # Action B: Bridge-Entity, Code & Cross-Doc Multi-Hop Expansion
            if self.cfg.fast_cpu_mode and self.decision_model is not None and len(s2a_dm_probs) > 0:
                should_bridge = self.decision_model.should_run_full_hop2(
                    profile,
                    s2a_dm_probs,
                    n_uncovered_facets=len(uncovered_facets),
                    has_xrefs=xref_added > 0,
                )
            else:
                should_bridge = bool(uncovered_facets) or profile.needs_multihop or xref_added > 0
            bridge_added = 0
            if should_bridge:
                hops_executed = 2
                q_concept_keys = {
                    *(f"code:{c}" for c in profile.canonical_codes),
                    *(f"acr:{a.lower()}" for a in profile.acronyms),
                    *(f"ent:{e.lower()}" for e in profile.entities),
                }
                q_low_terms = {
                    *(c.lower() for c in profile.exact_codes),
                    *(a.lower() for a in profile.acronyms),
                    *(e.lower() for e in profile.entities),
                }
                bridge_concepts = self.graph.top_bridge_concepts_for_units(
                    [u for u in hop1_top_uids[:6] if u > 0],
                    exclude_concepts=q_concept_keys,
                    top_k=6,
                )

                # Also extract novel bridge codes, acronyms & entities from verified Hop-1 text
                live_bridges: list[tuple[str, str, int]] = []  # (kind, label, anchor_uid)
                seen_bl: set[str] = set()
                for anchor_u in hop1_top_uids[:6]:
                    au = hop1_units.get(anchor_u)
                    if au is None:
                        continue
                    for bc in extract_codes(au.clean_text)[:4]:
                        kl = bc.lower()
                        if kl not in q_low_terms and kl not in seen_bl:
                            seen_bl.add(kl)
                            live_bridges.append(("code", bc, anchor_u))
                    for ba in extract_acronyms(au.clean_text)[:4]:
                        kl = ba.lower()
                        if len(ba) >= 3 and kl not in q_low_terms and kl not in seen_bl:
                            seen_bl.add(kl)
                            live_bridges.append(("acr", ba, anchor_u))
                    for be in extract_entities(au.clean_text, max_entities=6):
                        kl = be.lower()
                        if len(be) >= 5 and kl not in q_low_terms and kl not in seen_bl:
                            seen_bl.add(kl)
                            live_bridges.append(("ent", be, anchor_u))

                # Cross-doc PPR seeded on verified Hop-1 anchors + discovered bridge concepts
                b_c_seeds: dict[int, float] = {}
                for ck, bw in bridge_concepts:
                    cidx = self.graph.concept_to_idx.get(ck)
                    if cidx is not None:
                        b_c_seeds[cidx] = bw
                ppr_seed_u = {
                    u: max(0.1, cand_scores.get(u, 0.1)) for u in hop1_top_uids[:5] if u > 0
                }
                ppr2 = self.graph.personalized_pagerank(
                    seed_units=ppr_seed_u,
                    seed_concepts=b_c_seeds,
                    restart_prob=0.14,
                    max_iter=8 if self.cfg.fast_cpu_mode else 10,
                    top_k=32,
                    exclude_seed_units=True,
                    cross_doc_boost=1.45,
                )
                anchor0 = hop1_top_uids[0]
                for rank, ph in enumerate(ppr2[:16], start=1):
                    _register_hop2(ph.unit_id, 1.45 * _rrf(rank, k=22), "hop2_ppr_bridge")
                    cand_bridges.setdefault(ph.unit_id, []).append(anchor0)
                    bridge_pairs.append(
                        (anchor0, ph.unit_id, f"ppr_bridge:{','.join(ph.bridges[:2])}")
                    )
                    bridge_added += 1

                # Combine graph + live-text bridges for residual FTS/Code/Table/ColBERT search
                uncov_str = " ".join(f.value for f in uncovered_facets[:4])
                search_bridges: list[tuple[str, str, int]] = []
                seen_sb: set[str] = set()
                for b_kind, b_lbl, anc in live_bridges[:4]:
                    if b_lbl.lower() not in seen_sb:
                        seen_sb.add(b_lbl.lower())
                        search_bridges.append((b_kind, b_lbl, anc))
                for ck, _bw in bridge_concepts[:3]:
                    b_kind, b_lbl = ck.split(":", 1) if ":" in ck else ("ent", ck)
                    if b_lbl.lower() not in seen_sb:
                        seen_sb.add(b_lbl.lower())
                        search_bridges.append((b_kind, b_lbl, anchor0))

                max_bridges = 3 if self.cfg.fast_cpu_mode else 5
                max_cb_bridges = 1 if self.cfg.fast_cpu_mode else 2
                for b_idx, (b_kind, b_label, anc) in enumerate(search_bridges[:max_bridges]):
                    sub_q = f"{b_label} {uncov_str}".strip()
                    if len(sub_q) < 3:
                        continue
                    if b_kind in ("code", "acr"):
                        c_res = self.sym.search_exact_codes(
                            [b_label] if b_kind == "code" else [],
                            acronyms=[b_label] if b_kind == "acr" else [],
                            doc_ids=allowed_docs,
                            top_k=8,
                        )
                        for rank, (uid, _sc, _m) in enumerate(c_res[:6], start=1):
                            if uid != anc:
                                _register_hop2(
                                    uid, 1.55 * _rrf(rank, k=20), "hop2_bridge_code", sub_q=sub_q
                                )
                                cand_bridges.setdefault(uid, []).append(anc)
                                bridge_pairs.append((anc, uid, f"bridge_code:{b_label}"))
                                bridge_added += 1
                    if self.bm25_units is not None:
                        sub_fts = self.bm25_units.search(sub_q, doc_ids=allowed_docs, top_k=10)
                    else:
                        sub_fts = self.sym.search_fts(sub_q, doc_ids=allowed_docs, top_k=10)
                    for rank, (uid, _sc) in enumerate(sub_fts[:6], start=1):
                        if uid != anc and uid not in hop1_top_uids[:3]:
                            _register_hop2(
                                uid, 1.20 * _rrf(rank, k=25), "hop2_bridge_fts", sub_q=sub_q
                            )
                            cand_bridges.setdefault(uid, []).append(anc)
                            bridge_pairs.append((anc, uid, f"bridge_fts:{b_label}"))
                            bridge_added += 1
                    if self.bm25_tables is not None:
                        sub_tbl, _ = self.bm25_tables.search_global_and_per_doc(
                            sub_q,
                            allowed_docs=allowed_docs,
                            years=profile.years,
                            scopes=profile.scope_terms,
                            global_k=8,
                        )
                    else:
                        sub_tbl = self.tables.search_table_rows(
                            sub_q,
                            doc_ids=allowed_docs,
                            years=profile.years,
                            scopes=profile.scope_terms,
                            top_k=8,
                        )
                    for rank, th in enumerate(sub_tbl[:4], start=1):
                        uid = int(th["unit_id"])
                        if uid != anc and uid not in hop1_top_uids[:3]:
                            _register_hop2(
                                uid, 1.30 * _rrf(rank, k=25), "hop2_bridge_table", sub_q=sub_q
                            )
                            cand_bridges.setdefault(uid, []).append(anc)
                            bridge_pairs.append((anc, uid, f"bridge_tbl:{b_label}"))
                            bridge_added += 1
                    # Probe ColBERT with bridge sub-queries for semantic cross-lingual hops
                    if (
                        b_idx < max_cb_bridges
                        and profile.needs_multihop
                        and self._colbert_plaid is not None
                        and self._colbert_qenc is not None
                    ):
                        h2_cb = self._colbert_search_lockfree(
                            sub_q,
                            allowed_docs,
                            weight=1.35,
                            max_wins=16 if self.cfg.fast_cpu_mode else 20,
                            fast=self.cfg.fast_cpu_mode,
                        )
                        for u_id, sc in h2_cb:
                            if u_id != anc:
                                _register_hop2(u_id, sc, "hop2_bridge_colbert", sub_q=sub_q)
                                cand_bridges.setdefault(u_id, []).append(anc)
                                bridge_pairs.append((anc, u_id, f"bridge_colbert:{b_label}"))

            # Action C: Same-Page Adjacent Context + Spread-Table + Exception/Footnote Pull
            # Prevents fragmented micro-units (captions/headings on hit page) from dropping
            seen_same_pg: set[tuple[str, int]] = set()
            for uid in hop1_top_uids[:6]:
                u = hop1_units.get(uid)
                if u is None:
                    continue
                pg_key = (u.doc_id, u.page_start)
                if pg_key not in seen_same_pg:
                    seen_same_pg.add(pg_key)
                    pg_units = self.sym.find_doc_units_by_page(u.doc_id, u.page_start, limit=14)
                    # Prioritize captions/figures/headings/footnotes and spatially closest units
                    pg_units.sort(
                        key=lambda nu: (
                            0
                            if nu.kind in ("caption", "figure", "footnote")
                            else (1 if nu.kind in ("heading", "table") else 2),
                            abs(nu.char_start - u.char_start)
                            if (nu.char_start >= 0 and u.char_start >= 0)
                            else 10**9,
                        )
                    )
                    for nu in pg_units[:5]:
                        if nu.unit_id == uid:
                            continue
                        _register_hop2(nu.unit_id, 0.075, "hop2_same_page")
                        if nu.kind in ("caption", "figure"):
                            hop2_visual_uids.append(nu.unit_id)
                            bridge_pairs.append((uid, nu.unit_id, "same_page_visual"))
                # Pull footnotes/exceptions on same or adjacent page
                nb_exc = self.sym.find_neighbor_units(
                    u.doc_id, u.page_start, u.page_end, page_margin=1, only_exceptions=True, limit=6
                )
                for nu in nb_exc:
                    if nu.unit_id != uid:
                        _register_hop2(nu.unit_id, 0.055, "hop2_exception_pull")
                        exc_candidates.append(nu.unit_id)
                # Pull adjacent page tables (spread/continuation safety net)
                if u.kind == "table":
                    nb_tbl = self.sym.find_neighbor_units(
                        u.doc_id, u.page_start, u.page_end, page_margin=1, kinds=("table",), limit=4
                    )
                    for nt in nb_tbl:
                        if nt.unit_id != uid:
                            _register_hop2(nt.unit_id, 0.075, "hop2_table_spread")
                            bridge_pairs.append((uid, nt.unit_id, "table_spread"))

            # Action D: On-Demand Heron Visual Detection (+ Optional VLM Inspection) on Visual Pages
            if (
                profile.needs_visual
                and self.cfg.enable_on_demand_heron
                and not self.cfg.fast_cpu_mode
            ):
                vis_pages: list[tuple[str, int, int]] = []  # (doc_id, page, anchor_uid)
                seen_vp: set[tuple[str, int]] = set()
                # Prioritize pages whose Stage-2A hits are captions/figures, then remaining top hits
                vis_order = [
                    u
                    for u in s2a_ranked[:16]
                    if u in s2a_units_map and s2a_units_map[u].kind in ("caption", "figure")
                ] + list(hop1_top_uids[:10])
                for uid in vis_order:
                    u = s2a_units_map.get(uid) or hop1_units.get(uid)
                    if u is None:
                        continue
                    pk = (u.doc_id, u.page_start)
                    if pk not in seen_vp:
                        seen_vp.add(pk)
                        vis_pages.append((u.doc_id, u.page_start, uid))
                    if len(vis_pages) >= 4:
                        break
                for did, pg, anc_uid in vis_pages:
                    h_units = self._detect_heron_page_units(did, pg)
                    for hu in h_units:
                        _register_hop2(hu.unit_id, 0.14, "hop2_heron_visual")
                        hop2_visual_uids.append(hu.unit_id)
                        cand_bridges.setdefault(hu.unit_id, []).append(anc_uid)
                        bridge_pairs.append((anc_uid, hu.unit_id, "heron_page_figure"))

            if (
                self.cfg.enable_visual_inspection
                and not isinstance(self.visual_backend, NullVisualBackend)
                and (
                    profile.needs_visual
                    or any(
                        hop1_units[u].kind == "figure" for u in hop1_top_uids[:6] if u in hop1_units
                    )
                )
            ):
                inspected = 0
                vis_inspect_pool = list(
                    dict.fromkeys(
                        hop2_visual_uids
                        + [u for u, _ in sorted(cand_scores.items(), key=lambda x: -x[1])[:16]]
                    )
                )
                for uid in vis_inspect_pool:
                    u = self._get_unit_any(uid)
                    if u is None or u.kind != "figure" or u.bbox is None:
                        continue
                    dmeta = self._doc_meta.get(u.doc_id)
                    pdf_p = dmeta.get("pdf_path", "") if dmeta else ""
                    if not pdf_p or not Path(pdf_p).is_file():
                        continue
                    try:
                        crop = render_pdf_region(pdf_p, u.page_start, u.bbox, dpi=150)
                        v_ans, v_rel = self.visual_backend.inspect_for_query(
                            crop, profile.raw_query, context=u.section_path
                        )
                        if v_ans:
                            visual_notes[uid] = v_ans
                            _register_hop2(uid, 0.12 * v_rel, "hop2_vlm_inspect")
                            inspected += 1
                    except Exception:
                        pass
                    if inspected >= 4:
                        break

            trace.append(
                {
                    "phase": "hop2_closed_loop",
                    "uncovered_after_hop1": [f.value for f in uncovered_facets],
                    "xref_added": xref_added,
                    "bridge_added": bridge_added,
                    "hop2_new_total": len(hop2_new_uids),
                    "heron_visuals": len([u for u in hop2_visual_uids if u < 0]),
                    "exception_pulls": len(exc_candidates),
                    "vlm_inspected": len(visual_notes),
                }
            )

        ms_loop = (time.perf_counter() - t_loop) * 1000.0

        # ==============================================================
        # STAGE 2B: Deep Joint Verification (Qwen-4B) with Reserved Hop-2 & Visual Quotas
        # ==============================================================
        t_s2 = time.perf_counter()
        max_pool = int(self.cfg.rerank_top_k)

        # Rank new Hop-2 candidates with fast_verifier or Decision Model so genuine bridges survive
        hop2_ranked: list[int] = []
        h2_umap: dict[int, CanonicalUnit] = {}
        if hop2_new_uids:
            h2_umap = self._get_units_any(hop2_new_uids)
            valid_h2 = [u for u in hop2_new_uids if u in h2_umap]
            if self.fast_verifier is not None and valid_h2:
                h2_texts = [
                    _format_candidate_for_verifier(
                        h2_umap[u], self._doc_meta.get(h2_umap[u].doc_id)
                    )
                    for u in valid_h2
                ]
                h2_logits = self.fast_verifier.score_logits(
                    profile.raw_query, h2_texts, instruct=INSTRUCT_RELEVANCE
                )
                # Keep bridge & visual Hop-2 clues competitive with global Hop-1 hits
                h2_scores = h2_logits.astype(np.float64)
                for idx_h, u in enumerate(valid_h2):
                    if u in hop2_visual_uids:
                        h2_scores[idx_h] += 1.2
                hop2_ranked = [
                    u
                    for u, _ in sorted(zip(valid_h2, h2_scores, strict=False), key=lambda x: -x[1])
                ]
            elif self.decision_model is not None and valid_h2:
                h2_rows = _build_signal_rows(valid_h2, h2_umap)
                h2_dm_logits, _, _ = self.decision_model.score_candidates(profile, h2_rows)
                h2_scores = h2_dm_logits.astype(np.float64)
                for idx_h, u in enumerate(valid_h2):
                    if u in hop2_visual_uids:
                        h2_scores[idx_h] += 0.9
                hop2_ranked = [
                    u
                    for u, _ in sorted(zip(valid_h2, h2_scores, strict=False), key=lambda x: -x[1])
                ]
            else:
                hop2_ranked = sorted(valid_h2, key=lambda u: -cand_scores.get(u, 0.0))

        # Capture full Stage-2A + Hop-2 training pool cleanly when requested (zero train/serve skew)
        if collect_diagnostics is not None:
            wide_uids = list(dict.fromkeys(s2a_pool + hop2_ranked))
            wide_umap = dict(s2a_units_map)
            wide_umap.update(h2_umap)
            missing_w = [u for u in wide_uids if u not in wide_umap]
            if missing_w:
                wide_umap.update(self._get_units_any(missing_w))
            wide_uids = [u for u in wide_uids if u in wide_umap]
            wide_rows = _build_signal_rows(wide_uids, wide_umap)
            collect_diagnostics["profile"] = profile
            collect_diagnostics["wide_uids"] = wide_uids
            collect_diagnostics["wide_units"] = [wide_umap[u] for u in wide_uids]
            collect_diagnostics["wide_X"] = extract_candidate_features(profile, wide_rows)

        # Assemble Stage-2B pool with explicit reserved quotas:
        #   - up to 26 from Stage-2A (0.6B / Decision Model / Stage-1)
        #   - up to 6 dedicated visual / Heron / same-page caption units
        #   - up to 12 dedicated Hop-2 bridge / xref / same-page / spread units
        pool_uids: list[int] = []
        seen_pool: set[int] = set()

        def _append_pool(uids: Sequence[int], cap: int) -> None:
            added = 0
            for u in uids:
                if u in seen_pool:
                    continue
                seen_pool.add(u)
                pool_uids.append(u)
                added += 1
                if added >= cap or len(pool_uids) >= max_pool:
                    break

        s2a_cap = (
            max(10, max_pool - max(6, max_pool // 3))
            if (hop2_ranked or hop2_visual_uids)
            else max_pool
        )
        _append_pool(s2a_ranked, s2a_cap)
        if profile.needs_visual and hop2_visual_uids:
            # Prefer Heron virtual figures (<0) first, then same-page captions/figures
            vis_prio = [u for u in hop2_visual_uids if u < 0] + [
                u for u in hop2_visual_uids if u > 0
            ]
            _append_pool(vis_prio, min(6, max(2, max_pool // 5)))
        if hop2_ranked:
            _append_pool(hop2_ranked, min(12, max(4, max_pool // 3)))
        if len(pool_uids) < max_pool:
            _append_pool(s2a_ranked, max_pool - len(pool_uids))
        if len(pool_uids) < max_pool:
            _append_pool(hop2_ranked, max_pool - len(pool_uids))

        units_map = self._get_units_any(pool_uids)
        pool_uids = [u for u in pool_uids if u in units_map]
        if not pool_uids:
            empty_verdict = self.sufficiency_gate.evaluate(
                profile, [], top1_prob=0.0, verifier=self.verifier
            )
            return HyperQueryResult(
                query=question,
                profile=profile,
                evidence=[],
                sufficiency=empty_verdict,
                total_tokens=0,
                hops_executed=hops_executed,
                latency_ms={"total": round((time.perf_counter() - t_start) * 1000.0, 2)},
                trace=trace,
            )

        # Format units with lossless breadcrumbs (+ on-demand VLM visual notes if any)
        formatted_texts: list[str] = []
        for uid in pool_uids:
            u = units_map[uid]
            txt = _format_candidate_for_verifier(u, self._doc_meta.get(u.doc_id))
            if uid in visual_notes:
                txt = f"{txt}\n[Visual Inspection]: {visual_notes[uid]}"
            formatted_texts.append(txt)

        is_pure_decision = self.decision_model is not None and isinstance(
            self.verifier, LexicalHeuristicVerifier
        )
        X_pool: np.ndarray | None = None
        dm_probs_pool: np.ndarray | None = None

        if is_pure_decision and self.decision_model is not None:
            pool_rows = _build_signal_rows(pool_uids, units_map)
            dm_logits, dm_probs, X_pool = self.decision_model.score_candidates(profile, pool_rows)
            dm_probs_pool = dm_probs
            s2_logits = dm_logits
            s2_probs = dm_probs
            fused_scores = dm_logits.astype(np.float64)
            if profile.canonical_codes:
                for i, uid in enumerate(pool_uids):
                    u_canon = canonicalize_code(units_map[uid].clean_text)
                    if any(cc in u_canon for cc in profile.canonical_codes):
                        fused_scores[i] += 0.40
        else:
            s2_logits = self.verifier.score_logits(
                profile.raw_query, formatted_texts, instruct=INSTRUCT_RELEVANCE
            )
            s2_probs = 1.0 / (1.0 + np.exp(-np.clip(s2_logits, -30.0, 30.0)))

            s2_z = (
                (s2_logits - s2_logits.mean()) / max(float(s2_logits.std()), 1e-6)
                if len(s2_logits) > 1
                else np.zeros_like(s2_logits)
            )
            if self.decision_model is not None:
                pool_rows = _build_signal_rows(pool_uids, units_map)
                dm_logits, dm_probs, X_pool = self.decision_model.score_candidates(
                    profile, pool_rows
                )
                dm_probs_pool = dm_probs
                dm_z = (
                    (dm_logits - dm_logits.mean()) / max(float(dm_logits.std()), 1e-6)
                    if len(dm_logits) > 1
                    else np.zeros_like(dm_logits)
                )
                fused_scores = 0.65 * s2_z + 0.35 * dm_z
                s2_probs = (0.65 * s2_probs + 0.35 * dm_probs).astype(np.float32)
            else:
                # Calibrated Stage-1 + Stage-2 Fusion (prevents Stage-1 routing/code collapse!)
                s1_raw = np.asarray(
                    [cand_scores.get(u, 0.0) for u in pool_uids], dtype=np.float64
                )
                s1_z = (
                    (s1_raw - s1_raw.mean()) / max(float(s1_raw.std()), 1e-6)
                    if len(s1_raw) > 1
                    else np.zeros_like(s1_raw)
                )
                w1 = float(self.cfg.s1_weight)
                fused_scores = (1.0 - w1) * s2_z + w1 * s1_z

            # Exact-code grounding boost for queries containing explicit codes
            if profile.canonical_codes:
                for i, uid in enumerate(pool_uids):
                    u_canon = canonicalize_code(units_map[uid].clean_text)
                    if any(cc in u_canon for cc in profile.canonical_codes):
                        fused_scores[i] += 0.85 if self.decision_model is None else 0.60

        uid_to_pool_idx = {u: i for i, u in enumerate(pool_uids)}

        # Joint Multi-Hop Pair Chain Verification (skip extra neural forwards in fast_cpu_mode)
        bridge_group_map: dict[int, int] = {}
        next_gid = 1
        skip_heavy_s2_extras = bool(self.cfg.fast_cpu_mode) or is_pure_decision
        if self.cfg.enable_pair_verification and bridge_pairs:
            cand_pairs: list[tuple[float, int, int, str]] = []
            seen_p: set[tuple[int, int]] = set()
            for a, b, reason in bridge_pairs:
                if a in uid_to_pool_idx and b in uid_to_pool_idx and a != b:
                    key = (min(a, b), max(a, b))
                    if key not in seen_p:
                        seen_p.add(key)
                        ia, ib = uid_to_pool_idx[a], uid_to_pool_idx[b]
                        prio = max(float(s2_probs[ia]), float(s2_probs[ib]))
                        cand_pairs.append((prio, a, b, reason))
            cand_pairs.sort(key=lambda x: -x[0])
            max_pairs = 10 if profile.needs_multihop else 4
            valid_pairs = [(a, b, r) for _, a, b, r in cand_pairs[:max_pairs]]
            if valid_pairs and not skip_heavy_s2_extras:
                pair_docs = [
                    f"[HOP 1]\n{formatted_texts[uid_to_pool_idx[a]][:1100]}\n\n"
                    f"[HOP 2 — {reason}]\n{formatted_texts[uid_to_pool_idx[b]][:1100]}"
                    for a, b, reason in valid_pairs
                ]
                pair_probs = self.verifier.score_probs(
                    profile.raw_query, pair_docs, instruct=INSTRUCT_MULTIHOP_CHAIN
                )
                for (a, b, _), pp in zip(valid_pairs, pair_probs, strict=False):
                    ia, ib = uid_to_pool_idx[a], uid_to_pool_idx[b]
                    best_iso = max(float(s2_probs[ia]), float(s2_probs[ib]))
                    if float(pp) >= max(0.55, best_iso + 0.05):
                        boost = 0.65 * float(pp)
                        fused_scores[ia] += boost
                        fused_scores[ib] += boost
                        bridge_group_map[a] = next_gid
                        bridge_group_map[b] = next_gid
                        next_gid += 1
            elif valid_pairs and profile.needs_multihop:
                # Zero-cost structural multi-hop grouping for Dartboard in CPU / Decision mode
                for a, b, _ in valid_pairs[:4]:
                    ia, ib = uid_to_pool_idx[a], uid_to_pool_idx[b]
                    if max(float(s2_probs[ia]), float(s2_probs[ib])) >= 0.45:
                        bridge_group_map[a] = next_gid
                        bridge_group_map[b] = next_gid
                        next_gid += 1

        # On visual queries, link figure bbox units atomically with the top same-page hit
        if profile.needs_visual and pool_uids:
            top_s2_order = list(np.argsort(-fused_scores))
            top_vis_pages = {
                (units_map[pool_uids[i]].doc_id, units_map[pool_uids[i]].page_start): pool_uids[i]
                for i in top_s2_order[:4]
            }
            for i, uid in enumerate(pool_uids):
                u = units_map[uid]
                if u.kind in ("figure", "caption") and (u.doc_id, u.page_start) in top_vis_pages:
                    anc = top_vis_pages[(u.doc_id, u.page_start)]
                    if anc != uid:
                        fused_scores[i] += 0.55 if u.bbox is not None else 0.35
                        gid = bridge_group_map.get(anc, next_gid)
                        if anc not in bridge_group_map:
                            bridge_group_map[anc] = gid
                            next_gid += 1
                        bridge_group_map[uid] = gid

        # InfoGain-RAG DIG Marginal Utility Scoring on top shortlist
        dig_gains = np.zeros(len(pool_uids), dtype=np.float32)
        order_s2 = list(np.argsort(-fused_scores))
        if self.cfg.enable_dig and not skip_heavy_s2_extras and len(order_s2) >= 2:
            top0 = order_s2[0]
            short_idx = order_s2[1 : min(len(order_s2), int(self.cfg.dig_shortlist_k))]
            short_docs = [formatted_texts[i] for i in short_idx]
            mg = self.verifier.score_marginal_dig(
                profile.raw_query, formatted_texts[top0], short_docs
            )
            dig_gains[top0] = max(0.0, float(s2_logits[top0]))
            for idx_i, g_val in zip(short_idx, mg, strict=False):
                dig_gains[idx_i] = float(g_val)

        # Counter-Evidence / Exception / Restatement Verification
        counter_checked = False
        attached_notes_map: dict[int, list[str]] = {}
        if self.cfg.enable_exception_check and not skip_heavy_s2_extras and order_s2:
            top0_uid = pool_uids[order_s2[0]]
            exc_pool = [
                uid
                for uid in pool_uids
                if uid != top0_uid
                and (
                    units_map[uid].kind == "footnote"
                    or uid in exc_candidates
                    or is_exception_or_footnote(units_map[uid].clean_text)
                )
            ][:6]
            if exc_pool:
                counter_checked = True
                note_texts = [formatted_texts[uid_to_pool_idx[u]] for u in exc_pool]
                exc_probs = self.verifier.score_exception_update(
                    profile.raw_query, formatted_texts[order_s2[0]], note_texts
                )
                for e_uid, ep in zip(exc_pool, exc_probs, strict=False):
                    if float(ep) >= 0.58:
                        ei = uid_to_pool_idx[e_uid]
                        fused_scores[ei] += 0.70 * float(ep)
                        attached_notes_map.setdefault(top0_uid, []).append(
                            units_map[e_uid].clean_text[:280]
                        )

        ms_s2 = (time.perf_counter() - t_s2) * 1000.0

        # ==============================================================
        # STAGE 3: QUITO-X/QRHead Pruning, Dartboard Packing & Sufficiency Gate
        # ==============================================================
        t_s3 = time.perf_counter()

        # Precompute covered query facets per candidate + optional QUITO-X/QRHead pruning
        pruned_texts: list[str] = []
        pruned_tokens: list[int] = []
        qr_concs: list[float] = []
        dart_cands: list[DartboardCandidate] = []

        for i, uid in enumerate(pool_uids):
            u = units_map[uid]
            base_txt = u.clean_text
            if uid in visual_notes:
                base_txt = f"{base_txt}\n[Visual Inspection]: {visual_notes[uid]}"

            if self.cfg.enable_pruning and u.n_tokens > self.cfg.max_unit_prune_tokens:
                p_txt, qrc = self.pruner.prune_text(
                    profile.raw_query,
                    profile,
                    base_txt,
                    kind=u.kind,
                    max_tokens=self.cfg.max_unit_prune_tokens,
                )
                if qrc is not None:
                    qr_concs.append(qrc)
            else:
                p_txt = base_txt

            p_tok = max(1, estimate_tokens(p_txt))
            pruned_texts.append(p_txt)
            pruned_tokens.append(p_tok)

            cov_f = frozenset(
                fi for fi, fac in enumerate(profile.facets) if check_facet_grounding(fac, p_txt)
            )
            dart_cands.append(
                DartboardCandidate(
                    unit_id=uid,
                    doc_id=u.doc_id,
                    char_start=u.char_start,
                    char_end=u.char_end,
                    n_tokens=p_tok,
                    relevance_score=float(fused_scores[i]),
                    rerank_prob=float(s2_probs[i]),
                    dig_gain=float(dig_gains[i]),
                    text=p_txt,
                    covered_facets=cov_f,
                    bridge_group=bridge_group_map.get(uid),
                )
            )

        selected_idx = dartboard_select(
            dart_cands,
            budget_tokens=int(budget_tokens),
            max_items=top_k,
        )

        evidence: list[EvidenceItem] = []
        total_tok = 0
        for rank, idx in enumerate(selected_idx, start=1):
            uid = pool_uids[idx]
            u = units_map[uid]
            toks = pruned_tokens[idx]
            total_tok += toks
            evidence.append(
                EvidenceItem(
                    rank=rank,
                    unit_id=uid,
                    doc_id=u.doc_id,
                    kind=u.kind,
                    char_start=u.char_start,
                    char_end=u.char_end,
                    page_start=u.page_start,
                    page_end=u.page_end,
                    bbox=u.bbox,
                    section_path=u.section_path,
                    text=pruned_texts[idx],
                    n_tokens=toks,
                    score=float(fused_scores[idx]),
                    rerank_prob=float(s2_probs[idx]),
                    stage1_score=float(cand_scores.get(uid, 0.0)),
                    dig_gain=float(dig_gains[idx]),
                    hop=cand_hop.get(uid, 1),
                    channels=sorted(cand_channels.get(uid, ())),
                    bridge_from=list(dict.fromkeys(cand_bridges.get(uid, ()))),
                    attached_footnotes=attached_notes_map.get(uid, []),
                    visual_description=visual_notes.get(uid, ""),
                    metadata=dict(u.metadata),
                )
            )

        # Pass document header metadata (issuer, title, cover) for date/issuer grounding
        ev_doc_ids = list(dict.fromkeys(ev.doc_id for ev in evidence))
        doc_hdr_parts = []
        for did in ev_doc_ids:
            dm = self._doc_meta.get(did)
            if dm:
                doc_hdr_parts.append(
                    f"{dm.get('issuer', '')} {dm.get('title', '')} {dm.get('cover_excerpt', '')}"
                )
        doc_headers_text = "\n".join(doc_hdr_parts)

        top1_prob = max((ev.rerank_prob for ev in evidence), default=0.0)
        mean_qr = float(np.mean(qr_concs)) if qr_concs else None
        ev_texts = [ev.text for ev in evidence]

        gate_verifier: Any = self.verifier
        if self.decision_model is not None and X_pool is not None:
            cov_dm, n_miss_dm, n_hard_dm, n_req_dm = audit_facets_for_abstention(
                profile, ev_texts, doc_headers_text=doc_headers_text
            )
            probs_for_dm = dm_probs_pool if dm_probs_pool is not None else s2_probs
            p_dm_suff = self.decision_model.predict_answerable_prob(
                probs_for_dm,
                X_pool,
                constraint_coverage=cov_dm,
                n_missing_total=n_miss_dm,
                n_missing_hard=n_hard_dm,
                n_req_facets=n_req_dm,
            )
            if is_pure_decision:
                gate_verifier = _DecisionSufficiencyProxy(p_dm_suff)
            else:
                joint_ev_str = "\n\n---\n\n".join(ev_texts)
                p_neural_suff = float(
                    self.verifier.score_sufficiency(profile.raw_query, joint_ev_str)
                )
                gate_verifier = _DecisionSufficiencyProxy(
                    0.50 * p_dm_suff + 0.50 * p_neural_suff
                )

        verdict = self.sufficiency_gate.evaluate(
            profile,
            ev_texts,
            top1_prob=top1_prob,
            verifier=gate_verifier,
            counter_evidence_checked=counter_checked,
            qr_concentration=mean_qr,
            doc_headers_text=doc_headers_text,
        )

        if collect_diagnostics is not None:
            if X_pool is None:
                pool_rows_d = _build_signal_rows(pool_uids, units_map)
                X_pool = extract_candidate_features(profile, pool_rows_d)
            collect_diagnostics["pool_uids"] = pool_uids
            collect_diagnostics["pool_units"] = [units_map[u] for u in pool_uids]
            collect_diagnostics["pool_X"] = X_pool
            collect_diagnostics["evidence_texts"] = ev_texts
            collect_diagnostics["doc_headers_text"] = doc_headers_text
            collect_diagnostics["verdict"] = verdict

        ms_s3 = (time.perf_counter() - t_s3) * 1000.0
        ms_tot = (time.perf_counter() - t_start) * 1000.0
        trace.append(
            {
                "phase": "stage3_dartboard_sufficiency",
                "selected_units": len(evidence),
                "total_tokens": total_tok,
                "sufficient": verdict.sufficient,
                "abstain": verdict.abstain,
                "confidence": verdict.confidence,
                "missing_constraints": list(verdict.missing_constraints),
            }
        )

        return HyperQueryResult(
            query=question,
            profile=profile,
            evidence=evidence,
            sufficiency=verdict,
            total_tokens=total_tok,
            hops_executed=hops_executed,
            latency_ms={
                "total": round(ms_tot, 2),
                "stage1_multiview": round(ms_s1, 2),
                "closed_loop_hops": round(ms_loop, 2),
                "stage2_verify_dig": round(ms_s2, 2),
                "stage3_dartboard_gate": round(ms_s3, 2),
            },
            trace=trace,
        )

    def _bm25s_stage1_search(
        self,
        profile: QueryProfile,
        extra_alias_terms: Sequence[str],
        allowed_docs: Sequence[str] | None,
        bal_docs: Sequence[str],
    ) -> tuple[
        list[tuple[int, float]],
        dict[str, list[tuple[int, float]]],
        list[dict[str, Any]],
        dict[str, list[dict[str, Any]]],
    ]:
        """Thread-safe vectorized BM25s Stage-1 search (global + per-doc units & tables)."""
        assert self.bm25_units is not None and self.bm25_tables is not None
        fts_hits, per_doc_fts = self.bm25_units.search_global_and_per_doc(
            profile.clean_query,
            extra_terms=extra_alias_terms,
            allowed_docs=allowed_docs,
            per_doc_ids=bal_docs if len(self._doc_ids) >= 2 else (),
            global_k=int(self.cfg.stage1_top_k),
            per_doc_k=12,
        )
        tbl_hits, per_doc_tbl = self.bm25_tables.search_global_and_per_doc(
            profile.clean_query,
            allowed_docs=allowed_docs,
            per_doc_ids=bal_docs if len(self._doc_ids) >= 2 else (),
            years=profile.years,
            scopes=profile.scope_terms,
            global_k=44,
            per_doc_k=8,
        )
        return fts_hits, per_doc_fts, tbl_hits, per_doc_tbl

    def _colbert_search_lockfree(
        self,
        query_text: str,
        allowed_docs: list[str] | None,
        *,
        weight: float = 1.95,
        max_wins: int = 60,
        fast: bool = False,
        lp: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Thread-safe zero-SQLite ColBERT multi-vector search mapped via in-memory span arrays."""
        if (
            self._colbert_plaid is None
            or self._colbert_qenc is None
            or self._colbert_bounds is None
        ):
            return []
        try:
            q_vec = self._colbert_qenc.encode_query(query_text)
            if fast:
                # Entropy-adaptive IVF probe: when BM25F prior is peaked, AVX2 centroid rescue
                # scans top-8 prior docs exhaustively in ~2 ms, so ivf_probe=2 keeps full recall.
                ivf_p = 3
                if lp is not None and len(lp) > 1:
                    z_gap = float(lp.max() - np.median(lp))
                    if z_gap >= 2.2:
                        ivf_p = 2
                wins = self._colbert_plaid.search(
                    q_vec,
                    lp=lp,
                    lam=0.25 if lp is not None else 0.0,
                    top_k_buckets=72,
                    n_out=max(max_wins * 2, 96),
                    multiscale=True,
                    refine_sliding=True,
                    refine_buckets=36,
                    n_ivf_probe=ivf_p,
                    n_full_scores=384,
                    prior_probe_docs=8,
                    prior_probe_k=28,
                )
            else:
                wins = self._colbert_plaid.search(
                    q_vec,
                    lp=lp,
                    lam=0.25 if lp is not None else 0.0,
                    multiscale=True,
                    refine_sliding=True,
                    prior_probe_docs=6,
                    prior_probe_k=20,
                )
            if not wins:
                return []
            out: list[tuple[int, float]] = []
            rank = 0
            for d_idx, a_tok, b_tok in wins[:max_wins]:
                if d_idx < 0 or d_idx >= len(self._colbert_doc_ids):
                    continue
                did = self._colbert_doc_ids[d_idx]
                if allowed_docs is not None and did not in allowed_docs:
                    continue
                spans = self._doc_unit_spans.get(did)
                if spans is None:
                    continue
                d_s = int(self._colbert_bounds[d_idx])
                d_e = int(self._colbert_bounds[d_idx + 1])
                if self._colbert_offsets is not None and d_e > d_s:
                    ga = max(d_s, min(d_e - 1, int(a_tok)))
                    gb = max(ga + 1, min(d_e, int(b_tok)))
                    c0 = int(self._colbert_offsets[ga, 0])
                    c1 = int(self._colbert_offsets[gb - 1, 1])
                else:
                    continue
                lo = max(0, c0 - 50)
                hi = max(c0 + 50, c1)
                cs_arr, ce_arr, uid_arr = spans
                hi_idx = int(np.searchsorted(cs_arr, hi, side="left"))
                if hi_idx <= 0:
                    continue
                hit_idx = np.flatnonzero(ce_arr[:hi_idx] > lo)
                if hit_idx.size == 0:
                    continue
                if hit_idx.size > 3:
                    ov = np.minimum(ce_arr[hit_idx], hi) - np.maximum(cs_arr[hit_idx], lo)
                    top3 = np.argsort(-ov)[:3]
                    hit_idx = hit_idx[top3]
                rank += 1
                sc = weight * _rrf(rank, k=25)
                for hi_i in hit_idx:
                    out.append((int(uid_arr[hi_i]), sc))
            return out
        except Exception:
            return []

    def _run_colbert_channel(
        self,
        query_text: str,
        allowed_docs: list[str] | None,
        add_cand: Any,
        *,
        channel: str = "colbert_multivector",
        hop: int = 1,
        weight: float = 1.95,
        max_wins: int = 60,
    ) -> None:
        """Query optional chunk-free multi-vector ColBERT index and map spans to units."""
        pairs = self._colbert_search_lockfree(
            query_text,
            allowed_docs,
            weight=weight,
            max_wins=max_wins,
            fast=self.cfg.fast_cpu_mode,
        )
        for uid, sc in pairs:
            add_cand(uid, sc, channel, hop=hop)
