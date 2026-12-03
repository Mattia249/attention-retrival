"""Offline 4-View Lossless Corpus Compiler for ``cr.hyper``.

Compiles either a frozen corpus manifest (e.g. ``data/eval/golden_v1/corpus_20m.json`` +
``data/extracted/<doc_id>/``) or raw in-memory/file documents into a single synchronized
``HyperIndex`` directory:
  1. ``hyper.sqlite``: Canonical units + FTS5 + exact code postings + acronym aliases +
     ``PageIndex`` Document Tree & resolved cross-references + Structured SQLite Tables
     (with multi-page spread stitching) + Visual/Chart Units (Heron or geometric-clustered).
  2. ``graph_*.npz`` + ``graph_meta.json``: ``HippoRAG 2`` hub-damped CSR Associative Graph.
  3. Optional ``colbert/``: Reuses ``cr.search.colbert_long.PlaidChunkFreeIndex`` (``mLateOn``).
  4. ``manifest.json``: Schema metadata and build diagnostics.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cr.hyper.doc_tree import (
    DocumentTreeStore,
    TreeNode,
    _page_starts_from_text,
    build_document_tree,
    page_for_char,
)
from cr.hyper.graph_ppr import AssociativeGraphIndex, extract_unit_concepts
from cr.hyper.symbolic_index import SymbolicStore
from cr.hyper.table_store import (
    ParsedTable,
    StructuredTableStore,
    extract_tables_from_blocks,
    parse_markdown_tables,
)
from cr.hyper.text_clean import (
    PAGE_MARKER_RE,
    canonicalize_code,
    clean_text_fast,
    detect_language,
    estimate_tokens,
    extract_acronym_aliases,
    is_exception_or_footnote,
)
from cr.hyper.types import CanonicalUnit, UnitKind
from cr.hyper.visual_index import (
    HeronLayoutDetector,
    NullVisualBackend,
    VisualBackend,
    VisualStore,
    extract_chart_embedded_labels,
    filter_and_cluster_figure_blocks,
    find_nearest_caption,
    render_pdf_region,
)


@dataclass
class RawDocInput:
    """Self-contained document input for compiling synthetic, file, or extracted corpora."""

    doc_id: str
    raw_text: str
    title: str = ""
    lang: str = ""
    issuer: str = ""
    doc_type: str = ""
    n_pages: int = 0
    pdf_path: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompilerConfig:
    """Controls offline 4-view compilation trade-offs (all quality features opt-in/default-on)."""

    max_unit_chars: int = 1800
    min_unit_chars: int = 40
    use_heron_layout: bool = False  # GPU neural picture/caption detector (requires PDF)
    use_vlm_offline: bool = False  # Run VisualBackend.describe_region offline on detected charts
    heron_max_pages_per_doc: int = 120
    heron_dpi: int = 110
    vlm_dpi: int = 150
    vlm_max_regions_per_doc: int = 40
    extract_pdf_toc: bool = True
    extract_chart_labels: bool = True
    build_colbert: bool = False
    colbert_ckpt: str = "models/built/colbert"
    colbert_device: str = "cuda"
    hub_alpha: float = 0.50


def _clean_cover_excerpt(text: str, *, max_chars: int = 500) -> str:
    head = PAGE_MARKER_RE.sub(" ", clean_text_fast(text[: max_chars * 4]))
    head = " ".join(head.split()).strip()
    if len(head) <= max_chars:
        return head
    cut = head.rfind(" ", 0, max_chars)
    return head[: cut if cut > max_chars // 2 else max_chars]


def _active_tree_path(nodes: Sequence[TreeNode], char_pos: int) -> str:
    best = ""
    best_level = -1
    best_span = 10**12
    for n in nodes:
        if n.char_start <= char_pos < n.char_end:
            span = n.char_end - n.char_start
            if n.level > best_level or (n.level == best_level and span < best_span):
                best = n.section_path
                best_level = n.level
                best_span = span
    return best


def _extract_pdf_toc_safe(pdf_path: str) -> list[tuple[int, str, int]]:
    if not pdf_path or not Path(pdf_path).is_file():
        return []
    try:
        import pymupdf

        doc = pymupdf.open(pdf_path)
        try:
            toc = doc.get_toc(simple=True) or []
            return [(int(lvl), str(title), int(pg)) for lvl, title, pg in toc if title]
        finally:
            doc.close()
    except Exception:
        return []


def _get_pdf_page_dims(pdf_path: str) -> dict[int, tuple[float, float]]:
    if not pdf_path or not Path(pdf_path).is_file():
        return {}
    try:
        import pymupdf

        doc = pymupdf.open(pdf_path)
        try:
            return {i: (float(p.rect.width), float(p.rect.height)) for i, p in enumerate(doc)}
        finally:
            doc.close()
    except Exception:
        return {}


def _build_prose_units_from_blocks(
    doc: RawDocInput,
    tree_nodes: Sequence[TreeNode],
    table_ranges: Sequence[tuple[int, int]],
    page_starts: Sequence[tuple[int, int]],
    *,
    start_unit_id: int,
    max_unit_chars: int,
) -> list[CanonicalUnit]:
    """Group non-table layout blocks into paragraph/footnote units with exact char spans."""
    raw = doc.raw_text
    n_chars = len(raw)

    def _overlaps_table(cs: int, ce: int) -> bool:
        return any(cs < te and ts < ce for ts, te in table_ranges)

    # Collect ordered non-table textual blocks
    text_blocks: list[tuple[int, int, int, str, tuple[float, float, float, float] | None]] = []
    for b in doc.blocks:
        btype = str(b.get("type", "text"))
        if btype in ("figure", "table", "table_row"):
            continue
        cs, ce = int(b.get("char_start", -1)), int(b.get("char_end", -1))
        if cs < 0 or ce <= cs or ce > n_chars:
            continue
        if _overlaps_table(cs, ce):
            continue
        pg = int(b.get("page", page_for_char(page_starts, cs)))
        bbox = None
        if all(k in b for k in ("x0", "y0", "x1", "y1")):
            bbox = (float(b["x0"]), float(b["y0"]), float(b["x1"]), float(b["y1"]))
        text_blocks.append((cs, ce, pg, btype, bbox))

    # Fallback when no blocks are supplied (raw text/markdown documents)
    if not text_blocks:
        return _build_prose_units_from_plain_text(
            doc,
            tree_nodes,
            table_ranges,
            page_starts,
            start_unit_id=start_unit_id,
            max_unit_chars=max_unit_chars,
        )

    text_blocks.sort(key=lambda x: x[0])
    units: list[CanonicalUnit] = []
    next_uid = start_unit_id

    cur_cs = -1
    cur_ce = -1
    cur_ps = 0
    cur_pe = 0
    cur_kind: UnitKind = "text"
    cur_sec = ""

    def _flush() -> None:
        nonlocal next_uid, cur_cs, cur_ce
        if cur_cs < 0 or cur_ce <= cur_cs:
            return
        r_txt = raw[cur_cs:cur_ce]
        c_txt = clean_text_fast(PAGE_MARKER_RE.sub(" ", r_txt)).strip()
        if len(c_txt) >= 12:
            kind_final: UnitKind = (
                "footnote"
                if (cur_kind == "text" and len(c_txt) <= 450 and is_exception_or_footnote(c_txt))
                else cur_kind
            )
            units.append(
                CanonicalUnit(
                    unit_id=next_uid,
                    doc_id=doc.doc_id,
                    kind=kind_final,
                    char_start=cur_cs,
                    char_end=cur_ce,
                    page_start=cur_ps,
                    page_end=cur_pe,
                    clean_text=c_txt,
                    raw_text=r_txt,
                    section_path=cur_sec,
                    title=doc.title,
                    n_tokens=estimate_tokens(c_txt),
                )
            )
            next_uid += 1
        cur_cs = -1
        cur_ce = -1

    for cs, ce, pg, btype, _bbox in text_blocks:
        sec = _active_tree_path(tree_nodes, cs)
        is_break_type = btype in ("heading", "caption")
        seg_raw = raw[cs:ce]
        # Keep footnotes/captions standalone so exception/caption retrieval stays crisp
        if btype == "caption":
            _flush()
            c_txt = clean_text_fast(PAGE_MARKER_RE.sub(" ", seg_raw)).strip()
            if len(c_txt) >= 8:
                units.append(
                    CanonicalUnit(
                        unit_id=next_uid,
                        doc_id=doc.doc_id,
                        kind="caption",
                        char_start=cs,
                        char_end=ce,
                        page_start=pg,
                        page_end=pg,
                        clean_text=c_txt,
                        raw_text=seg_raw,
                        section_path=sec,
                        title=doc.title,
                        n_tokens=estimate_tokens(c_txt),
                    )
                )
                next_uid += 1
            continue

        can_merge = (
            cur_cs >= 0
            and not is_break_type
            and sec == cur_sec
            and (pg - cur_pe) <= 1
            and (ce - cur_cs) <= max_unit_chars
            and (cs - cur_ce) <= 120
        )
        if can_merge:
            cur_ce = max(cur_ce, ce)
            cur_pe = max(cur_pe, pg)
            if cur_kind == "heading" and btype == "text":
                cur_kind = "text"
        else:
            _flush()
            cur_cs = cs
            cur_ce = ce
            cur_ps = pg
            cur_pe = pg
            cur_sec = sec
            cur_kind = (
                "list_item"
                if btype == "list_item"
                else ("heading" if btype == "heading" else "text")
            )
            # Split oversized single blocks cleanly on sentence/newline boundaries
            if (cur_ce - cur_cs) > max_unit_chars * 1.6:
                _emit_split_span(
                    units,
                    doc=doc,
                    cs=cur_cs,
                    ce=cur_ce,
                    page_starts=page_starts,
                    sec=sec,
                    start_uid=next_uid,
                    max_chars=max_unit_chars,
                )
                next_uid = units[-1].unit_id + 1 if units else next_uid
                cur_cs = -1
                cur_ce = -1

    _flush()
    return units


def _emit_split_span(
    out: list[CanonicalUnit],
    *,
    doc: RawDocInput,
    cs: int,
    ce: int,
    page_starts: Sequence[tuple[int, int]],
    sec: str,
    start_uid: int,
    max_chars: int,
) -> None:
    raw = doc.raw_text
    pos = cs
    uid = start_uid
    while pos < ce:
        end = min(ce, pos + max_chars)
        if end < ce:
            nl = raw.rfind("\n", pos + max_chars // 2, end)
            if nl > pos:
                end = nl + 1
            else:
                dot = raw.rfind(". ", pos + max_chars // 2, end)
                if dot > pos:
                    end = dot + 2
        seg = raw[pos:end]
        c_txt = clean_text_fast(PAGE_MARKER_RE.sub(" ", seg)).strip()
        if len(c_txt) >= 12:
            out.append(
                CanonicalUnit(
                    unit_id=uid,
                    doc_id=doc.doc_id,
                    kind="text",
                    char_start=pos,
                    char_end=end,
                    page_start=page_for_char(page_starts, pos),
                    page_end=page_for_char(page_starts, max(pos, end - 1)),
                    clean_text=c_txt,
                    raw_text=seg,
                    section_path=sec,
                    title=doc.title,
                    n_tokens=estimate_tokens(c_txt),
                )
            )
            uid += 1
        pos = end


def _build_prose_units_from_plain_text(
    doc: RawDocInput,
    tree_nodes: Sequence[TreeNode],
    table_ranges: Sequence[tuple[int, int]],
    page_starts: Sequence[tuple[int, int]],
    *,
    start_unit_id: int,
    max_unit_chars: int,
) -> list[CanonicalUnit]:
    """Paragraph-based unit builder for plain text/markdown documents (no blocks.parquet)."""
    raw = doc.raw_text
    # Split on blank lines or page markers preserving exact offsets
    para_spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\r?\n[ \t]*\r?\n+|\[\[(?:page|pagina)\s+\d+\]\]", raw, re.IGNORECASE):
        if m.start() > pos:
            para_spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(raw):
        para_spans.append((pos, len(raw)))

    units: list[CanonicalUnit] = []
    uid = start_unit_id
    cur_cs = -1
    cur_ce = -1
    cur_sec = ""

    def _flush() -> None:
        nonlocal uid, cur_cs, cur_ce
        if cur_cs < 0 or cur_ce <= cur_cs:
            return
        seg = raw[cur_cs:cur_ce]
        c_txt = clean_text_fast(PAGE_MARKER_RE.sub(" ", seg)).strip()
        if len(c_txt) >= 8:
            kind: UnitKind = (
                "footnote" if (len(c_txt) <= 400 and is_exception_or_footnote(c_txt)) else "text"
            )
            units.append(
                CanonicalUnit(
                    unit_id=uid,
                    doc_id=doc.doc_id,
                    kind=kind,
                    char_start=cur_cs,
                    char_end=cur_ce,
                    page_start=page_for_char(page_starts, cur_cs),
                    page_end=page_for_char(page_starts, max(cur_cs, cur_ce - 1)),
                    clean_text=c_txt,
                    raw_text=seg,
                    section_path=cur_sec,
                    title=doc.title,
                    n_tokens=estimate_tokens(c_txt),
                )
            )
            uid += 1
        cur_cs = -1
        cur_ce = -1

    for cs, ce in para_spans:
        # Trim leading/trailing whitespace while keeping exact offsets
        while cs < ce and raw[cs].isspace():
            cs += 1
        while ce > cs and raw[ce - 1].isspace():
            ce -= 1
        if cs >= ce:
            continue
        if any(cs < te and ts < ce for ts, te in table_ranges):
            _flush()
            continue
        sec = _active_tree_path(tree_nodes, cs)
        seg_clean = clean_text_fast(raw[cs:ce]).strip()
        if is_exception_or_footnote(seg_clean) and len(seg_clean) <= 360:
            # Keep footnotes/exceptions crisp and standalone
            _flush()
            units.append(
                CanonicalUnit(
                    unit_id=uid,
                    doc_id=doc.doc_id,
                    kind="footnote",
                    char_start=cs,
                    char_end=ce,
                    page_start=page_for_char(page_starts, cs),
                    page_end=page_for_char(page_starts, max(cs, ce - 1)),
                    clean_text=seg_clean,
                    raw_text=raw[cs:ce],
                    section_path=sec,
                    title=doc.title,
                    n_tokens=estimate_tokens(seg_clean),
                )
            )
            uid += 1
            continue

        if cur_cs >= 0 and sec == cur_sec and (ce - cur_cs) <= max_unit_chars:
            cur_ce = ce
        else:
            _flush()
            cur_cs, cur_ce, cur_sec = cs, ce, sec
            if (cur_ce - cur_cs) > max_unit_chars * 1.5:
                _emit_split_span(
                    units,
                    doc=doc,
                    cs=cur_cs,
                    ce=cur_ce,
                    page_starts=page_starts,
                    sec=sec,
                    start_uid=uid,
                    max_chars=max_unit_chars,
                )
                uid = units[-1].unit_id + 1 if units else uid
                cur_cs, cur_ce = -1, -1
    _flush()
    return units


def load_corpus_manifest_docs(
    manifest_path: Path | str,
    *,
    extracted_dir: Path | str = "data/extracted",
    repo_root: Path | str = ".",
    max_docs: int | None = None,
    load_words: bool = True,
) -> list[RawDocInput]:
    """Load documents defined in a corpus manifest JSON (such as ``corpus_20m.json``)."""
    import pyarrow.parquet as pq

    mpath = Path(manifest_path)
    root = Path(repo_root)
    ext_root = Path(extracted_dir)
    if not ext_root.is_absolute():
        ext_root = root / ext_root

    data = json.loads(mpath.read_text(encoding="utf-8"))
    entries = data.get("documents", data if isinstance(data, list) else [])
    if max_docs is not None and max_docs > 0:
        entries = entries[: int(max_docs)]

    docs: list[RawDocInput] = []
    for entry in entries:
        did = str(entry["doc_id"])
        ddir = ext_root / did
        txt_p = ddir / "text.txt"
        if not txt_p.is_file():
            continue
        raw_text = txt_p.read_text(encoding="utf-8", errors="replace")

        blocks: list[dict[str, Any]] = []
        blk_p = ddir / "blocks.parquet"
        if blk_p.is_file():
            blocks = pq.read_table(blk_p).to_pylist()

        words: list[dict[str, Any]] = []
        w_p = ddir / "words.parquet"
        if load_words and w_p.is_file():
            cols = [c for c in ("block_id", "x0", "x1", "text") if c in pq.read_schema(w_p).names]
            if len(cols) == 4:
                # Only keep words belonging to table_row blocks to keep RAM tiny on 20M corpora!
                tbl_bids = {
                    int(b["block_id"])
                    for b in blocks
                    if b.get("type") == "table_row" and "block_id" in b
                }
                if tbl_bids:
                    w_tbl = pq.read_table(w_p, columns=cols)
                    bids_col = w_tbl["block_id"].to_pylist()
                    x0_col = w_tbl["x0"].to_pylist()
                    x1_col = w_tbl["x1"].to_pylist()
                    txt_col = w_tbl["text"].to_pylist()
                    for bid, x0, x1, txt in zip(bids_col, x0_col, x1_col, txt_col, strict=False):
                        if int(bid) in tbl_bids:
                            words.append(
                                {
                                    "block_id": int(bid),
                                    "x0": float(x0),
                                    "x1": float(x1),
                                    "text": str(txt),
                                }
                            )

        rel_pdf = str(entry.get("path", ""))
        pdf_p = str(root / rel_pdf) if rel_pdf and not Path(rel_pdf).is_absolute() else rel_pdf
        docs.append(
            RawDocInput(
                doc_id=did,
                raw_text=raw_text,
                title=str(entry.get("title", "")),
                lang=str(entry.get("lingua", entry.get("lang", ""))),
                issuer=str(entry.get("emittente", entry.get("issuer", ""))),
                doc_type=str(entry.get("tipo", entry.get("doc_type", ""))),
                n_pages=int(entry.get("pagine", entry.get("n_pages", 0))),
                pdf_path=pdf_p if pdf_p and Path(pdf_p).is_file() else "",
                blocks=blocks,
                words=words,
                metadata={k: v for k, v in entry.items() if k not in ("doc_id", "path")},
            )
        )
    return docs


class HyperCorpusCompiler:
    """Compiles documents into a unified 4-view ``HyperIndex`` directory."""

    def __init__(
        self,
        config: CompilerConfig | None = None,
        *,
        visual_backend: VisualBackend | None = None,
    ) -> None:
        self.cfg = config or CompilerConfig()
        self.visual_backend: VisualBackend = visual_backend or NullVisualBackend()
        self._heron: HeronLayoutDetector | None = (
            HeronLayoutDetector() if self.cfg.use_heron_layout else None
        )

    def compile(
        self,
        docs: Sequence[RawDocInput],
        out_dir: Path | str,
        *,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Compile all 4 synchronized offline views and persist to ``out_dir``."""
        t0 = time.perf_counter()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        db_path = out / "hyper.sqlite"
        if db_path.exists():
            db_path.unlink()

        sym = SymbolicStore(db_path, read_only=False)
        tree_store = DocumentTreeStore(sym.conn, read_only=False)
        tbl_store = StructuredTableStore(sym.conn, read_only=False)
        vis_store = VisualStore(sym.conn, read_only=False)

        next_uid = 1
        next_tid = 1
        next_nid = 1

        graph_unit_records: list[tuple[int, str, list[tuple[str, float]]]] = []
        graph_xref_edges: list[tuple[int, int, float]] = []
        graph_alias_edges: list[tuple[str, str, float]] = []

        total_tables = 0
        total_visuals = 0
        total_aliases = 0
        total_xrefs = 0

        try:
            for d_idx, doc in enumerate(docs):
                clean_full = clean_text_fast(doc.raw_text)
                lang = doc.lang or detect_language(clean_full[:3000])
                p_starts = _page_starts_from_text(doc.raw_text)
                n_pages = doc.n_pages or (max((p for _, p in p_starts), default=0) + 1)

                # 1. Extract headings from blocks + PDF TOC -> build PageIndex Document Tree
                blk_headings: list[tuple[int, int, str, int | None]] = []
                for b in doc.blocks:
                    if b.get("type") == "heading":
                        cs, ce = int(b.get("char_start", -1)), int(b.get("char_end", -1))
                        if 0 <= cs < ce <= len(doc.raw_text):
                            blk_headings.append((cs, ce, doc.raw_text[cs:ce], None))
                pdf_toc = _extract_pdf_toc_safe(doc.pdf_path) if self.cfg.extract_pdf_toc else []
                doc_title = doc.title or (
                    clean_text_fast(blk_headings[0][2])[:120] if blk_headings else doc.doc_id
                )

                tree_nodes = build_document_tree(
                    doc.doc_id,
                    doc.raw_text,
                    title=doc_title,
                    headings=blk_headings,
                    pdf_toc=pdf_toc,
                    page_starts=p_starts,
                    start_node_id=next_nid,
                )
                next_nid = tree_nodes[-1].node_id + 1 if tree_nodes else next_nid
                tree_store.add_nodes(tree_nodes)
                node_by_id = {n.node_id: n for n in tree_nodes}

                # Register document metadata + mine offline acronym <-> expansion alias table
                sym.add_document(
                    doc_id=doc.doc_id,
                    title=doc_title,
                    lang=lang,
                    issuer=doc.issuer,
                    doc_type=doc.doc_type,
                    n_pages=n_pages,
                    n_tokens=estimate_tokens(clean_full),
                    pdf_path=doc.pdf_path,
                    raw_text=doc.raw_text,
                    clean_text=clean_full,
                    cover_excerpt=_clean_cover_excerpt(doc.raw_text),
                    metadata=doc.metadata,
                )
                aliases = extract_acronym_aliases(clean_full)
                if aliases:
                    sym.add_acronym_aliases(doc.doc_id, aliases)
                    total_aliases += sum(len(v) for v in aliases.values())
                    for acr, exps in aliases.items():
                        for exp in exps:
                            graph_alias_edges.append(
                                (f"acr:{acr.lower()}", f"ent:{' '.join(exp.lower().split())}", 2.2)
                            )

                # 2. Extract structured multi-column + stitched spread tables
                parsed_tables: list[ParsedTable] = []
                if doc.blocks:
                    parsed_tables = extract_tables_from_blocks(
                        doc.doc_id,
                        doc.raw_text,
                        doc.blocks,
                        doc.words,
                        start_table_id=next_tid,
                    )
                if not parsed_tables:
                    parsed_tables = parse_markdown_tables(
                        doc.doc_id, doc.raw_text, start_table_id=next_tid
                    )
                if parsed_tables:
                    next_tid = parsed_tables[-1].table_id + 1

                doc_units: list[CanonicalUnit] = []
                table_ranges: list[tuple[int, int]] = []
                for tbl in parsed_tables:
                    sec = _active_tree_path(tree_nodes, tbl.char_start)
                    tbl.section_path = sec
                    tbl.unit_id = next_uid
                    md = tbl.to_markdown()
                    # Prepend context header + append footnotes so table units are self-contained
                    ctx_hdr = " | ".join(
                        p
                        for p in (
                            doc_title,
                            sec,
                            tbl.title,
                            tbl.units_currency,
                            " ".join(tbl.scopes),
                        )
                        if p
                    )
                    c_txt = f"[{ctx_hdr}]\n{md}" if ctx_hdr else md
                    if tbl.footnotes:
                        c_txt = f"{c_txt}\nNote: {tbl.footnotes}"
                    r_txt = doc.raw_text[tbl.char_start : tbl.char_end]
                    doc_units.append(
                        CanonicalUnit(
                            unit_id=next_uid,
                            doc_id=doc.doc_id,
                            kind="table",
                            char_start=tbl.char_start,
                            char_end=tbl.char_end,
                            page_start=tbl.page_start,
                            page_end=tbl.page_end,
                            clean_text=c_txt,
                            raw_text=r_txt,
                            section_path=sec,
                            title=tbl.title or doc_title,
                            n_tokens=estimate_tokens(c_txt),
                            metadata={
                                "table_id": tbl.table_id,
                                "n_cols": tbl.n_cols,
                                "n_rows": len(tbl.rows),
                                "units_currency": tbl.units_currency,
                                "scopes": tbl.scopes,
                                "years": tbl.years,
                            },
                        )
                    )
                    table_ranges.append((tbl.char_start, tbl.char_end))
                    next_uid += 1

                tbl_store.add_tables(parsed_tables)
                total_tables += len(parsed_tables)

                # 3. Extract prose / footnote / caption units outside table spans
                prose_units = _build_prose_units_from_blocks(
                    doc,
                    tree_nodes,
                    table_ranges,
                    p_starts,
                    start_unit_id=next_uid,
                    max_unit_chars=self.cfg.max_unit_chars,
                )
                if prose_units:
                    next_uid = prose_units[-1].unit_id + 1
                    doc_units.extend(prose_units)

                # 4. Detect & index native Visual / Chart / Diagram regions (bug-proof!)
                vis_units, next_uid = self._compile_visuals_for_doc(
                    doc=doc,
                    tree_nodes=tree_nodes,
                    page_starts=p_starts,
                    vis_store=vis_store,
                    start_unit_id=next_uid,
                    doc_title=doc_title,
                )
                if vis_units:
                    doc_units.extend(vis_units)
                    total_visuals += len(vis_units)

                # Commit all canonical units for this doc into SymbolicStore (units + FTS5 + codes)
                sym.add_units_batch(doc_units)

                # 5. Resolve cross-references & collect graph concepts + edges for HippoRAG 2 CSR
                page_to_uids: dict[int, list[int]] = {}
                for u in doc_units:
                    for pg in range(u.page_start, u.page_end + 1):
                        page_to_uids.setdefault(pg, []).append(u.unit_id)

                for u in doc_units:
                    concepts = extract_unit_concepts(
                        u.clean_text,
                        issuer=doc.issuer,
                        section_path=u.section_path,
                    )
                    # Add canonical codes explicitly for exact cross-doc linkage
                    graph_unit_records.append((u.unit_id, doc.doc_id, concepts))

                    resolved_xrefs = tree_store.register_unit_cross_refs(
                        doc.doc_id, u.unit_id, u.clean_text, tree_nodes, n_pages=n_pages
                    )
                    total_xrefs += len(resolved_xrefs)
                    for src_u, tgt_nid, tgt_pg in resolved_xrefs:
                        targets: list[int] = []
                        if tgt_nid is not None and tgt_nid in node_by_id:
                            tn = node_by_id[tgt_nid]
                            targets.extend(page_to_uids.get(tn.page_start, [])[:4])
                        elif tgt_pg is not None:
                            targets.extend(page_to_uids.get(tgt_pg, [])[:4])
                        for dst_u in targets:
                            if dst_u != src_u:
                                graph_xref_edges.append((src_u, dst_u, 2.8))

                    # Link visual figure units to text/caption units on the same page
                    if u.kind == "figure":
                        for peer_u in page_to_uids.get(u.page_start, [])[:6]:
                            if peer_u != u.unit_id:
                                graph_xref_edges.append((peer_u, u.unit_id, 1.8))

                    # Link footnote/exception units to tables/prose on the same page
                    if u.kind == "footnote":
                        for peer_u in page_to_uids.get(u.page_start, [])[:8]:
                            if peer_u != u.unit_id:
                                graph_xref_edges.append((peer_u, u.unit_id, 1.9))

                sym.commit()
                if progress_cb is not None:
                    progress_cb(d_idx + 1, len(docs), doc.doc_id)

            # Build & save HippoRAG 2 hub-damped CSR Associative Graph
            graph = AssociativeGraphIndex.build(
                graph_unit_records,
                xref_edges=graph_xref_edges,
                alias_edges=graph_alias_edges,
                hub_alpha=self.cfg.hub_alpha,
            )
            graph.save(out)

            # Optional: build multi-vector ColBERT (mLateOn + FastPlaid) view
            colbert_built = False
            if self.cfg.build_colbert and docs:
                colbert_built = self._build_colbert_view(docs, out / "colbert")

            manifest = {
                "version": "hyper_v1",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "n_docs": len(docs),
                "n_units": len(graph_unit_records),
                "n_tables": total_tables,
                "n_visuals": total_visuals,
                "n_aliases": total_aliases,
                "n_xrefs": total_xrefs,
                "n_graph_concepts": graph.n_concepts,
                "colbert_built": colbert_built,
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
            }
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest
        finally:
            sym.close()

    def _compile_visuals_for_doc(
        self,
        *,
        doc: RawDocInput,
        tree_nodes: Sequence[TreeNode],
        page_starts: Sequence[tuple[int, int]],
        vis_store: VisualStore,
        start_unit_id: int,
        doc_title: str,
    ) -> tuple[list[CanonicalUnit], int]:
        """Detect real visual/chart/diagram regions (Heron or bug-proof geometric clustering)."""
        uid = start_unit_id
        units: list[CanonicalUnit] = []
        blocks_by_page: dict[int, list[dict[str, Any]]] = {}
        for b in doc.blocks:
            blocks_by_page.setdefault(int(b.get("page", 0)), []).append(b)

        page_dims = _get_pdf_page_dims(doc.pdf_path) if doc.pdf_path else {}
        regions_by_page: dict[int, list[tuple[tuple[float, float, float, float], str, float]]] = {}

        # Primary: Geometric filter/cluster on blocks.parquet (instant & kills 714K vector bug!)
        fig_blocks = [b for b in doc.blocks if b.get("type") == "figure"]
        if fig_blocks:
            figs_by_pg: dict[int, list[dict[str, Any]]] = {}
            for fb in fig_blocks:
                figs_by_pg.setdefault(int(fb.get("page", 0)), []).append(fb)
            for pg, p_figs in figs_by_pg.items():
                pw, ph = page_dims.get(pg, page_dims.get(0, (595.0, 842.0)))
                clustered = filter_and_cluster_figure_blocks(p_figs, page_width=pw, page_height=ph)
                for c_pg, boxes in clustered.items():
                    for bb in boxes:
                        regions_by_page.setdefault(c_pg, []).append((bb, "geometric_cluster", 0.8))

        # Upgrade/augment with Heron neural object detector when enabled & PDF exists
        if self._heron is not None and doc.pdf_path and Path(doc.pdf_path).is_file():
            # Focus Heron on pages with candidate figures OR up to heron_max_pages_per_doc
            cand_pages = sorted(regions_by_page.keys())
            if not cand_pages:
                cand_pages = list(range(min(len(page_dims), self.cfg.heron_max_pages_per_doc)))
            else:
                cand_pages = cand_pages[: self.cfg.heron_max_pages_per_doc]

            for pg in cand_pages:
                pw, ph = page_dims.get(pg, (595.0, 842.0))
                try:
                    img = render_pdf_region(doc.pdf_path, pg, None, dpi=self.cfg.heron_dpi)
                    dets = self._heron.detect_page(
                        img, page_width_pt=pw, page_height_pt=ph, want_labels=("picture",)
                    )
                except Exception:
                    continue
                if dets:
                    # Replace geometric clusters on this page with Heron picture detections
                    regions_by_page[pg] = [(d["bbox"], "heron", float(d["score"])) for d in dets]

        vlm_count = 0
        page_char_map = {pg: cs for cs, pg in page_starts}
        for pg in sorted(regions_by_page.keys()):
            p_blks = blocks_by_page.get(pg, [])
            p_char = page_char_map.get(pg, 0)
            sec = _active_tree_path(tree_nodes, p_char)

            for bbox, source, conf in regions_by_page[pg]:
                caption, cap_cs, cap_ce = find_nearest_caption(p_blks, doc.raw_text, bbox)
                emb_labels = ""
                if self.cfg.extract_chart_labels and doc.pdf_path and Path(doc.pdf_path).is_file():
                    try:
                        emb_labels = extract_chart_embedded_labels(doc.pdf_path, pg, bbox)
                    except Exception:
                        emb_labels = ""

                vlm_desc = ""
                if (
                    self.cfg.use_vlm_offline
                    and doc.pdf_path
                    and Path(doc.pdf_path).is_file()
                    and vlm_count < self.cfg.vlm_max_regions_per_doc
                    and not isinstance(self.visual_backend, NullVisualBackend)
                ):
                    try:
                        crop = render_pdf_region(doc.pdf_path, pg, bbox, dpi=self.cfg.vlm_dpi)
                        vlm_desc = self.visual_backend.describe_region(
                            crop, context=f"{doc_title} | {sec} | {caption}"
                        )
                        vlm_count += 1
                    except Exception:
                        vlm_desc = ""

                # Skip empty decorative images with no caption, embedded labels, or VLM summary
                if not (caption or emb_labels or vlm_desc):
                    continue

                vis_store.add_visual_unit(
                    doc_id=doc.doc_id,
                    unit_id=uid,
                    page=pg,
                    bbox=bbox,
                    source=source,
                    confidence=conf,
                    section_path=sec,
                    caption=caption,
                    embedded_labels=emb_labels,
                    vlm_description=vlm_desc,
                    char_start=cap_cs,
                    char_end=cap_ce,
                )

                parts = [f"[Visual Figure | {doc_title} | {sec} | Page {pg + 1}]"]
                if caption:
                    parts.append(f"Caption: {caption}")
                if emb_labels:
                    parts.append(f"Chart Labels: {emb_labels}")
                if vlm_desc:
                    parts.append(f"Visual Summary: {vlm_desc}")
                c_txt = "\n".join(parts)

                units.append(
                    CanonicalUnit(
                        unit_id=uid,
                        doc_id=doc.doc_id,
                        kind="figure",
                        char_start=cap_cs,
                        char_end=cap_ce,
                        page_start=pg,
                        page_end=pg,
                        clean_text=c_txt,
                        raw_text=c_txt,
                        section_path=sec,
                        title=caption[:120] or doc_title,
                        bbox=bbox,
                        n_tokens=estimate_tokens(c_txt),
                        metadata={
                            "source": source,
                            "confidence": round(conf, 3),
                            "has_vlm": bool(vlm_desc),
                            "canonical_codes": [canonicalize_code(c) for c in ()],
                        },
                    )
                )
                uid += 1

        return units, uid

    def build_colbert_for_existing_index(self, index_dir: Path | str) -> dict[str, Any]:
        """Build/rebuild ONLY the ``colbert/`` view on top of an already-compiled ``HyperIndex``."""
        import sqlite3

        t0 = time.perf_counter()
        out = Path(index_dir)
        db_path = out / "hyper.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"HyperIndex database not found: {db_path}")

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT doc_id, title, raw_text FROM documents ORDER BY doc_id"
            ).fetchall()
        finally:
            conn.close()

        docs = [
            RawDocInput(
                doc_id=str(r["doc_id"]),
                title=str(r["title"] or ""),
                raw_text=str(r["raw_text"] or ""),
            )
            for r in rows
        ]
        ok = self._build_colbert_view(docs, out / "colbert", raise_on_error=True)

        manifest_p = out / "manifest.json"
        manifest = (
            json.loads(manifest_p.read_text(encoding="utf-8"))
            if manifest_p.is_file()
            else {"version": "hyper_v1", "n_docs": len(docs)}
        )
        manifest["colbert_built"] = bool(ok)
        manifest["colbert_build_seconds"] = round(time.perf_counter() - t0, 2)
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def build_bm25s_for_existing_index(self, index_dir: Path | str) -> dict[str, Any]:
        """Build fast in-memory ``bm25s`` unit & table indexes on an existing ``HyperIndex``."""
        from cr.hyper.fast_bm25 import FastBM25TableIndex, FastBM25UnitIndex

        t0 = time.perf_counter()
        out = Path(index_dir)
        db_path = out / "hyper.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"HyperIndex database not found: {db_path}")

        u_idx = FastBM25UnitIndex.build_from_sqlite(db_path, out / "bm25s_units")
        t_idx = FastBM25TableIndex.build_from_sqlite(db_path, out / "bm25s_tables")

        manifest_p = out / "manifest.json"
        manifest = (
            json.loads(manifest_p.read_text(encoding="utf-8"))
            if manifest_p.is_file()
            else {"version": "hyper_v1"}
        )
        manifest["bm25s_built"] = True
        manifest["bm25s_units"] = u_idx.n_units
        manifest["bm25s_tables"] = t_idx.n_tables
        manifest["bm25s_build_seconds"] = round(time.perf_counter() - t0, 2)
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def _build_colbert_view(
        self,
        docs: Sequence[RawDocInput],
        colbert_dir: Path,
        *,
        raise_on_error: bool = True,
    ) -> bool:
        """Build/reuse chunk-free multi-vector ``mLateOn`` + FastPlaid index."""
        try:
            import gc

            import numpy as np
            import torch

            from cr.search import colbert_long as CL
            from cr.train import data as D
            from cr.train.fast_eval import DevCorpus

            ckpt = Path(self.cfg.colbert_ckpt)
            if not ckpt.is_dir():
                if raise_on_error:
                    raise FileNotFoundError(f"ColBERT checkpoint directory not found: {ckpt}")
                return False

            colbert_dir.mkdir(parents=True, exist_ok=True)
            doc_ids = [d.doc_id for d in docs]
            texts = {d.doc_id: d.raw_text for d in docs}

            enc = CL.ColBERTLongEncoder(
                str(ckpt),
                device=self.cfg.colbert_device,
                local_files_only=True,
                use_flex=False,
            )
            # Build DevCorpus offsets + excluded masks using ColBERT's own tokenizer
            bounds = [0]
            offsets_list: list[np.ndarray] = []
            excluded_list: list[np.ndarray] = []
            for did in doc_ids:
                raw_t = texts[did]
                t_enc = enc.tok(
                    raw_t,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    verbose=False,
                )
                off = np.asarray(t_enc["offset_mapping"], dtype=np.int32).reshape(-1, 2)
                offsets_list.append(off)
                excluded_list.append(D.excluded_token_mask(raw_t, off))
                bounds.append(bounds[-1] + len(off))

            excluded_all = (
                np.concatenate(excluded_list) if excluded_list else np.zeros(0, dtype=bool)
            )
            corpus = DevCorpus(
                hidden_dir=colbert_dir,
                doc_ids=doc_ids,
                bounds=np.asarray(bounds, dtype=np.int64),
                offsets=offsets_list,
                excluded=excluded_all,
                texts=texts,
            )
            store = CL.TokenDocStore.encode_corpus(
                corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=0
            )
            del enc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            plaid = CL.PlaidChunkFreeIndex.build(
                store,
                colbert_dir,
                nbits=2,
                build_device=self.cfg.colbert_device,
                query_device="cpu",
                use_triton_kmeans=False,
            )
            plaid.close()
            # Persist exact int32 char offsets + doc bounds for lossless ColBERT span alignment
            flat_offsets = (
                np.vstack(offsets_list) if offsets_list else np.zeros((0, 2), dtype=np.int32)
            )
            np.save(colbert_dir / "offsets_i32.npy", flat_offsets)
            np.savez_compressed(
                colbert_dir / "corpus_meta.npz",
                doc_ids=np.asarray(doc_ids, dtype=object),
                bounds=corpus.bounds,
            )
            return True
        except Exception:
            if raise_on_error:
                raise
            return False
