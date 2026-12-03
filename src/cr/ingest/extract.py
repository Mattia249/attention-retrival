"""PDF text, per-word bounding boxes, and layout block extraction.

Phase: M0-S1-T3. Contract: docs/01-architecture-and-repository.md §``cr.ingest`` and
docs/02-data-formats.md §``blocks.parquet``.

Outputs
-------
- **Reading-order text** with **page markers** (``[[page N]]``): markers live in
  the text stream, **outside** any block span;
- For each block, **``char_start``/``char_end``** offsets in the extracted text:
  ``text[char_start:char_end]`` is the block's text (M0-S1-T3 acceptance criterion);
- **Per-word bboxes** with word character offsets;
- Typed blocks (``text``, ``heading``, ``table``, ``table_row``, ``figure``,
  ``caption``, ``list_item``) inferred from PyMuPDF geometry.

The layout model is swappable behind the ``LayoutModel.predict(page)`` interface
(docs/01): ``PyMuPdfLayout`` is the baseline implementation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from cr.types import Block, BlockType

NO_CHAR = -1  # blocks without text (figures): docs/02, figures carry page and bbox
# Page marker in extracted text: lives in text, OUTSIDE every block
PAGE_MARKER_PREFIX = "[[page"
PAGE_MARKER = PAGE_MARKER_PREFIX + " {n}]]"
PAGE_MARKER_RE = re.compile(r"\[\[(?:page|pagina)\s+\d+\]\]", re.IGNORECASE)
_WORD_SPLIT = re.compile(r"\s+")
_CAPTION_START = re.compile(
    r"^(fig\.?|figura|tab\.?|tabella|table|figure|schema|grafico)\b", re.IGNORECASE
)
_BULLET = re.compile(r"^[•‣◦∙*\-–]\s")

__all__ = [
    "Block",
    "ExtractedDoc",
    "LayoutModel",
    "PyMuPdfLayout",
    "doc_id_for_path",
    "extract_pdf",
    "extract_pages",
    "validate_extraction",
    "blocks_as_dicts",
    "words_as_dicts",
]


class LayoutModel(Protocol):
    """Layout model interface (docs/01: ``LayoutModel.predict(page)``).

    Returns page blocks in **reading order**, without character offsets
    (assigned by :func:`extract_pdf`). ``page`` is a ``pymupdf.Page`` object.
    """

    def predict(self, page) -> list[Block]: ...


@dataclass
class Word:
    """Word with bbox and offsets in the document's extracted text."""

    page: int
    text: str
    bbox: tuple[float, float, float, float]
    char_start: int
    char_end: int
    block_id: int
    line: int


@dataclass
class ExtractedDoc:
    """Extraction result for a single document."""

    doc_id: str
    path: str
    title: str
    lang: str
    n_pages: int
    text: str
    blocks: list[Block] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    page_char_start: list[int] = field(default_factory=list)
    n_tables: int = 0
    n_table_rows: int = 0
    n_figures: int = 0


# ----------------------------------------------------------------------------------
# baseline layout: PyMuPDF geometry
# ----------------------------------------------------------------------------------


@dataclass
class _RawBlock:
    bbox: tuple[float, float, float, float]
    type: BlockType
    lines: list[list[tuple[str, tuple[float, float, float, float]]]]  # lines of words
    size: float = 0.0
    bold: bool = False


class PyMuPdfLayout:
    """Layout blocks from geometry: columns, tables (``find_tables``), figures, headings.

    Parameters
    ----------
    column_gap_fraction:
        Minimum width (fraction of page width) of the vertical gap separating two columns;
        below this threshold, blocks belong to the same column.
    heading_size_factor:
        A block is marked ``heading`` when its median span size exceeds this factor
        multiplied by the page's median span size.
    use_tables:
        Use ``page.find_tables()`` for ``table``/``table_row`` blocks.
    min_table_rows:
        Minimum rows to treat a candidate as a real table (filters grid layouts).
    """

    def __init__(
        self,
        *,
        column_gap_fraction: float = 0.12,
        heading_size_factor: float = 1.15,
        use_tables: bool = True,
        min_table_rows: int = 2,
        table_row_sep: str = " | ",
        pages_without_tables: Iterable[int] = (),
        sentinel: str | Path | None = None,
    ) -> None:
        self.column_gap_fraction = column_gap_fraction
        self.heading_size_factor = heading_size_factor
        self.use_tables = use_tables
        self.min_table_rows = min_table_rows
        self.table_row_sep = table_row_sep
        # 0-based pages on which ``find_tables`` crashes MuPDF (uncatchable native access
        # violation): extract the rest of the page without tables
        self.pages_without_tables = frozenset(pages_without_tables)
        # File written with the current page before ``find_tables``: pinpoints crashes
        self.sentinel = Path(sentinel) if sentinel else None

    # ------------------------------------------------------------------ public

    def predict(self, page) -> list[Block]:
        """Page blocks in reading order, without character offsets."""
        raws = self._text_blocks(page)
        figures = self._figures(page)
        tables = self._protected_tables(page) if self.use_tables else []

        occupied = [t.bbox for t in tables] + [f.bbox for f in figures]
        raws = [r for r in raws if not self._covered(r.bbox, occupied)]

        ordered = self._reading_order(raws, page)
        blocks: list[Block] = []
        for raw in ordered:
            blocks.append(
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=raw.bbox,
                    type=raw.type,
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            )
        # Tables and figures are inserted in vertical page order
        for tab in tables:
            blocks.extend(tab.blocks)
        blocks.extend(figures)
        blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        return blocks

    # ------------------------------------------------------------------ internals

    def _text_blocks(self, page) -> list[_RawBlock]:
        """Group PyMuPDF words into blocks with block type and span size."""
        words = page.get_text("words")  # x0,y0,x1,y1,word,block_no,line_no,word_no,dir
        if not words:
            return []
        by_block: dict[int, dict[int, list]] = {}
        for w in words:
            x0, y0, x1, y1, text, blk, line_no = w[0], w[1], w[2], w[3], w[4], w[5], w[6]
            by_block.setdefault(blk, {}).setdefault(line_no, []).append(
                (text, (x0, y0, x1, y1))
            )

        size_per_block = self._span_sizes(page)
        median = _median(sorted(size_per_block.values())) if size_per_block else 0.0

        raws: list[_RawBlock] = []
        for blk, lines in by_block.items():
            ordered_lines = []
            for line_no in sorted(lines):
                line_words = sorted(lines[line_no], key=lambda p: (p[1][0], p[1][1]))
                ordered_lines.append([(p[0], p[1]) for p in line_words])
            bbox = _union([p[1] for r in ordered_lines for p in r])
            text = "\n".join(" ".join(p[0] for p in r) for r in ordered_lines)
            size = size_per_block.get(blk, median)
            btype: BlockType = "text"
            if median and size >= median * self.heading_size_factor:
                btype = "heading"
            if _CAPTION_START.match(text.strip()):
                btype = "caption"
            elif _BULLET.match(text.strip()):
                btype = "list_item"
            raws.append(_RawBlock(bbox=bbox, type=btype, lines=ordered_lines, size=size))
        return raws

    @staticmethod
    def _span_sizes(page) -> dict[int, float]:
        """Median character size per block (from ``dict`` output)."""
        d = page.get_text("dict")
        out: dict[int, float] = {}
        for i, b in enumerate(d.get("blocks", [])):
            if b.get("type") != 0:
                continue
            sizes = [
                span.get("size", 0.0)
                for line in b.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            if sizes:
                out[i] = _median(sorted(sizes))
        return out

    def _protected_tables(self, page) -> list:
        """Run ``_tables`` unless the page is known to crash MuPDF; record active page."""
        if page.number in self.pages_without_tables:
            return []
        if self.sentinel is not None:
            self.sentinel.write_text(str(page.number), encoding="utf-8")
        return self._tables(page)

    def _tables(self, page) -> list:
        """``table`` + ``table_row`` blocks from tables detected by PyMuPDF."""
        import pymupdf  # noqa: F401  (needed for find_tables return types)

        class _Tab:
            def __init__(self, bbox, blocks):
                self.bbox = bbox
                self.blocks = blocks

        out = []
        for tab in page.find_tables().tables:
            rows = list(tab.rows)
            if len(rows) < self.min_table_rows:
                continue
            blocks = [
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=tuple(tab.bbox),
                    type="table",
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            ]
            for row in rows:
                cells = [c for c in (row.cells or []) if c]
                if not cells:
                    continue
                row_bbox = row.bbox if row.bbox else tab.bbox
                blocks.append(
                    Block(
                        block_id=0,
                        doc_id="",
                        page=page.number,
                        bbox=tuple(row_bbox),
                        type="table_row",
                        char_start=NO_CHAR,
                        char_end=NO_CHAR,
                    )
                )
            out.append(_Tab(tuple(tab.bbox), blocks))
        return out

    @staticmethod
    def _figures(page) -> list[Block]:
        """``figure`` blocks from page images (bbox, no text)."""
        out = []
        for info in page.get_image_info(xrefs=True):
            bbox = info.get("bbox")
            if not bbox:
                continue
            out.append(
                Block(
                    block_id=0,
                    doc_id="",
                    page=page.number,
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    type="figure",
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                )
            )
        return out

    def _covered(self, bbox, occupied: Sequence[tuple]) -> bool:
        """True if block falls inside a table or figure (duplicate text)."""
        for reg in occupied:
            inter = _intersection_area(bbox, reg)
            if inter >= 0.5 * _area(bbox):
                return True
        return False

    def _reading_order(self, raws: list[_RawBlock], page) -> list[_RawBlock]:
        """Split columns by vertical gap, then top-to-bottom; columns left-to-right.

        A block joins the first column whose right edge (plus minimum gap) reaches
        its left edge; otherwise starts a new column.
        """
        if not raws:
            return []
        gap = self.column_gap_fraction * page.rect.width
        columns: list[list[_RawBlock]] = []
        for raw in sorted(raws, key=lambda r: (r.bbox[0], r.bbox[1])):
            for col in columns:
                x1_col = max(b.bbox[2] for b in col)
                if raw.bbox[0] <= x1_col + gap:
                    col.append(raw)
                    break
            else:
                columns.append([raw])
        columns.sort(key=lambda col: min(b.bbox[0] for b in col))
        out: list[_RawBlock] = []
        for col in columns:
            out.extend(sorted(col, key=lambda b: (b.bbox[1], b.bbox[0])))
        return out


# ----------------------------------------------------------------------------------
# extraction
# ----------------------------------------------------------------------------------


def doc_id_for_path(path: str | Path) -> str:
    """``doc_id`` = first 16 hex chars of SHA-256 of PDF bytes (docs/02)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def extract_pdf(
    path: str | Path,
    layout_model: LayoutModel | None = None,
    *,
    lang: str = "it",
    title: str | None = None,
    page_marker: str = PAGE_MARKER,
) -> ExtractedDoc:
    """Extract reading-order text, typed blocks, and per-word bboxes.

    Character offsets live in **this document's extracted text**; the evaluation
    set anchors directly to them (docs/02 §Evaluation Set).
    """
    import pymupdf

    path = Path(path)
    layout = layout_model or PyMuPdfLayout()
    doc = pymupdf.open(path)
    extracted = ExtractedDoc(
        doc_id=doc_id_for_path(path),
        path=str(path).replace("\\", "/"),
        title=title or (doc.metadata.get("title") or path.stem),
        lang=lang,
        n_pages=doc.page_count,
        text="",
    )

    text_parts: list[str] = []
    pos = 0
    blocks: list[Block] = []
    words: list[Word] = []
    bid = 0
    for page in doc:
        marker = page_marker.format(n=page.number) + "\n"
        text_parts.append(marker)
        pos += len(marker)
        extracted.page_char_start.append(pos)

        for block in layout.predict(page):
            if block.type in ("table", "figure"):
                # Table and figure carry page and bbox; table rows (type table_row)
                # hold the text with per-row bboxes (docs/02)
                blocks.append(dataclasses.replace(block, block_id=bid, doc_id=extracted.doc_id))
                bid += 1
                continue

            block_words = _words_inside(page, block.bbox)
            if not block_words:
                continue

            lines = _group_by_line(block_words)
            for w in (w for r in lines for w in r):
                w.block_id = bid

            start = pos
            for i, line in enumerate(lines):
                if i:
                    text_parts.append("\n")
                    pos += 1
                for j, w in enumerate(line):
                    if j:
                        text_parts.append(" ")
                        pos += 1
                    w.char_start = pos
                    w.char_end = pos + len(w.text)
                    text_parts.append(w.text)
                    pos += len(w.text)
                    words.append(w)
            end = pos
            blocks.append(
                dataclasses.replace(
                    block, block_id=bid, doc_id=extracted.doc_id, char_start=start, char_end=end
                )
            )
            bid += 1
            text_parts.append("\n")
            pos += 1

    doc.close()
    extracted.blocks = blocks
    extracted.words = words
    extracted.text = "".join(text_parts)
    extracted.n_tables = sum(1 for b in blocks if b.type == "table")
    extracted.n_table_rows = sum(1 for b in blocks if b.type == "table_row")
    extracted.n_figures = sum(1 for b in blocks if b.type == "figure")
    return extracted


def extract_pages(path: str | Path, layout_model: LayoutModel | None = None) -> list[str]:
    """Per-page text in reading order (for annotator and checks)."""
    extracted = extract_pdf(path, layout_model)
    pages = [""] * extracted.n_pages
    for i, start in enumerate(extracted.page_char_start):
        end = (
            extracted.page_char_start[i + 1]
            if i + 1 < len(extracted.page_char_start)
            else len(extracted.text)
        )
        pages[i] = extracted.text[start:end]
    return pages


def _words_inside(page, bbox) -> list[Word]:
    """Page words whose center lies inside ``bbox``, in reading order."""
    x0, y0, x1, y1 = bbox
    out: list[Word] = []
    for w in page.get_text("words"):
        wx0, wy0, wx1, wy1, text = w[0], w[1], w[2], w[3], w[4]
        cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1 and text.strip():
            out.append(
                Word(
                    page=page.number,
                    text=text.strip(),
                    bbox=(float(wx0), float(wy0), float(wx1), float(wy1)),
                    char_start=NO_CHAR,
                    char_end=NO_CHAR,
                    block_id=-1,
                    line=int(w[6]),
                )
            )
    return out


def _group_by_line(words: Iterable[Word]) -> list[list[Word]]:
    """Group words into lines: cluster by center y, then sort by x."""
    items = list(words)
    if not items:
        return []
    items.sort(key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2, w.bbox[0]))
    lines: list[list[Word]] = []
    heights = sorted((w.bbox[3] - w.bbox[1]) for w in items)
    thresh = max(1.0, _median(heights) * 0.6)
    for w in items:
        y = (w.bbox[1] + w.bbox[3]) / 2
        if lines and abs(y - (lines[-1][0].bbox[1] + lines[-1][0].bbox[3]) / 2) <= thresh:
            lines[-1].append(w)
        else:
            lines.append([w])
    for r in lines:
        r.sort(key=lambda w: w.bbox[0])
    return lines


# ----------------------------------------------------------------------------------
# validation & serialization
# ----------------------------------------------------------------------------------

# Columns of blocks.parquet (docs/02 §blocks.parquet)
BLOCK_COLUMNS = (
    "block_id",
    "doc_id",
    "page",
    "x0",
    "y0",
    "x1",
    "y1",
    "type",
    "char_start",
    "char_end",
    "token_start",
    "token_end",
)
WORD_COLUMNS = (
    "doc_id",
    "page",
    "block_id",
    "line",
    "x0",
    "y0",
    "x1",
    "y1",
    "text",
    "char_start",
    "char_end",
)


def blocks_as_dicts(doc: ExtractedDoc) -> list[dict]:
    """Rows for ``blocks.parquet``: flatten ``Block`` dataclass fields into columns."""
    return [
        {
            "block_id": b.block_id,
            "doc_id": b.doc_id,
            "page": b.page,
            "x0": b.bbox[0],
            "y0": b.bbox[1],
            "x1": b.bbox[2],
            "y1": b.bbox[3],
            "type": b.type,
            "char_start": b.char_start,
            "char_end": b.char_end,
            "token_start": b.token_start,
            "token_end": b.token_end,
        }
        for b in doc.blocks
    ]


def words_as_dicts(doc: ExtractedDoc) -> list[dict]:
    return [
        {
            "doc_id": w.doc_id if hasattr(w, "doc_id") else doc.doc_id,
            "page": w.page,
            "block_id": w.block_id,
            "line": w.line,
            "x0": w.bbox[0],
            "y0": w.bbox[1],
            "x1": w.bbox[2],
            "y1": w.bbox[3],
            "text": w.text,
            "char_start": w.char_start,
            "char_end": w.char_end,
        }
        for w in doc.words
    ]


def validate_extraction(doc: ExtractedDoc) -> dict:
    """M0-S1-T3 acceptance checks with diagnostic metrics.

    - Each text block: ``text[char_start:char_end]`` is non-empty and never crosses
      page boundaries;
    - Intervals are ordered and **non-overlapping**;
    - Coverage: fraction of text covered by blocks (page markers and inter-block
      separators remain outside by contract).
    """
    per_page = _text_per_page(doc)
    issues: list[str] = []
    block_chars = 0
    seen_spans: list[tuple[int, int]] = []
    by_type: dict[str, int] = {}
    for b in doc.blocks:
        by_type[b.type] = by_type.get(b.type, 0) + 1
        if b.type in ("figure", "table"):
            continue
        if not (0 <= b.char_start < b.char_end <= len(doc.text)):
            issues.append(
                f"block {b.block_id}: range {b.char_start}..{b.char_end} out of text bounds"
            )
            continue
        slice_text = doc.text[b.char_start : b.char_end]
        if not slice_text.strip():
            issues.append(f"block {b.block_id}: empty span")
        if PAGE_MARKER_RE.search(slice_text):
            issues.append(f"block {b.block_id}: crosses a page marker")
        if b.page not in per_page:
            issues.append(f"block {b.block_id}: non-existent page {b.page}")
        elif not _contained_in_page(b, per_page):
            issues.append(f"block {b.block_id}: text outside its assigned page")
        seen_spans.append((b.char_start, b.char_end))
        block_chars += b.char_end - b.char_start

    seen_spans.sort()
    overlaps = sum(
        1 for (_a0, a1), (b0, _b1) in zip(seen_spans, seen_spans[1:], strict=False) if b0 < a1
    )
    n_text = sum(1 for b in doc.blocks if b.type not in ("figure", "table"))
    return {
        "doc_id": doc.doc_id,
        "pages": doc.n_pages,
        "blocks": len(doc.blocks),
        "text_blocks": n_text,
        "by_type": by_type,
        "words": len(doc.words),
        "chars": len(doc.text),
        "page_markers": len(PAGE_MARKER_RE.findall(doc.text)),
        "tables": doc.n_tables,
        "table_rows": doc.n_table_rows,
        "figures": doc.n_figures,
        "text_coverage": round(block_chars / max(1, len(doc.text)), 4),
        "overlapping_spans": overlaps,
        "issues": issues,
        "valid": not issues and overlaps == 0,
    }


def _text_per_page(doc: ExtractedDoc) -> dict[int, tuple[int, int]]:
    out: dict[int, tuple[int, int]] = {}
    for i, start in enumerate(doc.page_char_start):
        end = (
            doc.page_char_start[i + 1]
            if i + 1 < len(doc.page_char_start)
            else len(doc.text)
        )
        out[i] = (start, end)
    return out


def _contained_in_page(block: Block, per_page: dict[int, tuple[int, int]]) -> bool:
    start, end = per_page[block.page]
    return start <= block.char_start and block.char_end <= end


# ----------------------------------------------------------------------------------
# geometric helpers
# ----------------------------------------------------------------------------------


def _area(bbox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection_area(a, b) -> float:
    x0, x1 = max(a[0], b[0]), min(a[2], b[2])
    y0, y1 = max(a[1], b[1]), min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _union(bboxes: Sequence[tuple]) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    n = len(values)
    return float(values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2)
