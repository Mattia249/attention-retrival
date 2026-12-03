"""Structural document parsing (LiteParse for PDF + Markdown/HTML/CSV/TXT) and complete
logical-unit span expansion.

Ensures retrieved passages always preserve complete logical document structures — e.g. if a
retrieval hit lands on any cell or row of a table, the entire table is returned (including its
header and all rows), never sliced mid-table, mid-list, mid-code-block, or mid-paragraph.
"""

from __future__ import annotations

import bisect
import csv
import html
import io
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np

from cr.search import colbert_long as CL
from cr.train import data as D

# ---------------------------------------------------------------------------
# Public constants & regexes
# ---------------------------------------------------------------------------

UNIT_KINDS: frozenset[str] = frozenset(
    {"heading", "paragraph", "table", "grid_fallback", "list", "code"}
)

_PAGE_MARKER_LINE_RE = re.compile(r"^\[\[(?:page|pagina)\s+\d+\]\]\s*$", re.IGNORECASE)
_PAGE_MARKER_INLINE_RE = re.compile(r"\[\[(?:page|pagina)\s+\d+\]\]\s*\n?", re.IGNORECASE)
_PAGE_MARKER_TABLE_BRIDGE_RE = re.compile(
    r"(\|[^\n]*)\n+\[\[(?:page|pagina)\s+\d+\]\]\s*\n(\|)", re.IGNORECASE
)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_LIST_ITEM_RE = re.compile(
    r"^(\s*)(?:[-*+•‣◦●○▪–]|\d+[.)]|[a-zA-Z]\)|\([a-zA-Z0-9]{1,3}\))\s+\S"
)
_INLINE_U_TAG_RE = re.compile(r"</?u\b[^>]*>", re.IGNORECASE)
_EMPTY_FENCE_RE = re.compile(r"^`{3,}[a-zA-Z0-9_-]*\s*\n*\s*`{3,}$")
_MD_INLINE_CLEAN_RE = re.compile(r"[*_`]+")
_SENTENCE_END_RE = re.compile(r"[.?!;](?:\s+|\n|$)")

_MAX_CROSS_PAGE_TABLE_CHARS = 8000

# Thread-safe cache of native LiteParse (Rust + PDFium) instances keyed by config
_LP_LOCK = threading.Lock()
_LP_INSTANCES: dict[tuple[bool, bool], Any] = {}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogicalUnit:
    """Single structural logical unit inside a document's normalized text."""

    kind: str  # heading | paragraph | table | grid_fallback | list | code
    char_start: int
    char_end: int
    header_end: int | None = None
    sub_spans: tuple[tuple[int, int], ...] = ()
    n_cols: int = 0
    page_start: int | None = None
    page_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
        }
        if self.header_end is not None:
            out["header_end"] = int(self.header_end)
        if self.sub_spans:
            out["sub_spans"] = [[int(a), int(b)] for a, b in self.sub_spans]
        if self.n_cols > 0:
            out["n_cols"] = int(self.n_cols)
        if self.page_start is not None:
            out["page_start"] = int(self.page_start)
        if self.page_end is not None:
            out["page_end"] = int(self.page_end)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LogicalUnit:
        subs = tuple((int(pair[0]), int(pair[1])) for pair in raw.get("sub_spans", ()))
        return cls(
            kind=str(raw["kind"]),
            char_start=int(raw["char_start"]),
            char_end=int(raw["char_end"]),
            header_end=int(raw["header_end"]) if raw.get("header_end") is not None else None,
            sub_spans=subs,
            n_cols=int(raw.get("n_cols", 0)),
            page_start=int(raw["page_start"]) if raw.get("page_start") is not None else None,
            page_end=int(raw["page_end"]) if raw.get("page_end") is not None else None,
        )


@dataclass(frozen=True)
class PackedSpan:
    """Retrieved passage span aligned to complete logical unit boundaries."""

    doc_idx: int
    tok_start: int
    tok_end: int
    char_start: int
    char_end: int
    n_tokens: int
    unit_types: tuple[str, ...] = ()
    override_text: str | None = None


@dataclass
class ParsedPdfPayload:
    """Low-level output of PDF parsing (LiteParse or PyMuPDF) consumed by ``cr.engine``."""

    text: str
    n_pages: int
    page_bounds: list[tuple[int, int, int]]  # (page_1idx, char_start, char_end)
    headings: list[tuple[int, int, str]]
    units: list[LogicalUnit]
    title: str
    parser_used: str


# ---------------------------------------------------------------------------
# LiteParse availability & PDF extraction
# ---------------------------------------------------------------------------


def is_liteparse_available() -> bool:
    """Return True if LlamaIndex ``liteparse`` is installed and importable."""
    try:
        import liteparse  # noqa: F401

        return True
    except Exception:
        return False


def _get_liteparse(ocr_enabled: bool, keep_headers_footers: bool):
    from liteparse import LiteParse

    key = (bool(ocr_enabled), bool(keep_headers_footers))
    inst = _LP_INSTANCES.get(key)
    if inst is None:
        inst = LiteParse(
            output_format="markdown",
            extract_blocks=True,
            ocr_enabled=bool(ocr_enabled),
            keep_headers_footers=bool(keep_headers_footers),
            quiet=True,
        )
        _LP_INSTANCES[key] = inst
    return inst


def _clean_lp_inline(text: str) -> str:
    s = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    s = _INLINE_U_TAG_RE.sub("", s)
    return s


def _clean_heading_label(text: str) -> str:
    s = _MD_INLINE_CLEAN_RE.sub("", _clean_lp_inline(text))
    return " ".join(s.split())[:140]


def _format_md_cell(cell_text: str) -> str:
    s = " ".join(_clean_lp_inline(cell_text).split())
    return s.replace("|", "\\|")


def _normalize_list_marker(marker: str | None, ordered: bool | None) -> str:
    m = (marker or "").strip()
    if not m:
        return "1." if ordered else "-"
    if m in {"•", "‣", "◦", "∙", "●", "○", "▪", "▫", "■", "□", "–", "—", "*"}:
        return "-"
    return m


def _render_liteparse_table(
    header_cells: Sequence[Any] | None,
    body_rows: Sequence[Sequence[Any]] | None,
    base_offset: int,
    *,
    continuation_of_header: str | None = None,
) -> tuple[str, int, tuple[tuple[int, int], ...], int, str] | None:
    """Render a LiteParse ``table`` block to GFM Markdown with exact header/row char spans.

    When ``continuation_of_header`` is given (cross-page table continuation with matching column
    count):
      - If row 0 matches ``continuation_of_header``, renders normally so page-marker stripping can
        deduplicate the repeated header.
      - Otherwise treats all rows as continuation body rows (omitting a spurious ``| --- |`` line
        after row 0) so the stitched multi-page table is valid continuous GFM Markdown.
    """
    raw_rows: list[list[str]] = []
    if header_cells:
        raw_rows.append([_format_md_cell(c.text) for c in header_cells])
    for row in body_rows or ():
        raw_rows.append([_format_md_cell(c.text) for c in row])

    # Drop completely empty rows
    non_empty = [r for r in raw_rows if any(cell for cell in r)]
    if not non_empty:
        return None

    n_cols = max(len(r) for r in non_empty)
    if n_cols == 0:
        return None

    padded = [r + [""] * (n_cols - len(r)) for r in non_empty]
    first_line = "| " + " | ".join(padded[0]) + " |"
    norm_first = " ".join(first_line.split())

    if continuation_of_header is not None and norm_first != continuation_of_header:
        # Pure continuation rows (no repeated header on page N+1)
        lines: list[str] = []
        row_spans: list[tuple[int, int]] = []
        cursor = base_offset
        for idx_r, row in enumerate(padded):
            if idx_r > 0:
                cursor += 1
            row_line = "| " + " | ".join(row) + " |"
            lines.append(row_line)
            row_spans.append((cursor, cursor + len(row_line)))
            cursor += len(row_line)
        return "\n".join(lines), base_offset, tuple(row_spans), n_cols, norm_first

    sep_line = "| " + " | ".join(["---"] * n_cols) + " |"
    lines = [first_line, sep_line]
    cursor = base_offset + len(first_line) + 1 + len(sep_line)
    header_end = cursor

    row_spans = []
    for row in padded[1:]:
        cursor += 1  # '\n' before this row
        row_line = "| " + " | ".join(row) + " |"
        lines.append(row_line)
        row_spans.append((cursor, cursor + len(row_line)))
        cursor += len(row_line)

    return "\n".join(lines), header_end, tuple(row_spans), n_cols, norm_first


def _try_merge_cross_page_table(
    units: list[LogicalUnit],
    prev_last_idx: int | None,
    new_unit: LogicalUnit,
    *,
    prev_page: int | None,
    cur_page: int,
) -> bool:
    """Merge a continuation table on ``cur_page`` with the trailing table of ``prev_page``."""
    if (
        prev_last_idx is None
        or prev_page is None
        or cur_page != prev_page + 1
        or new_unit.kind != "table"
    ):
        return False
    prev_u = units[prev_last_idx]
    if prev_u.kind != "table":
        return False
    if prev_u.n_cols < 2 or prev_u.n_cols != new_unit.n_cols:
        return False
    if (new_unit.char_end - prev_u.char_start) > _MAX_CROSS_PAGE_TABLE_CHARS:
        return False

    # Combine sub_spans (keeping page 2 header row as a body row if it differs or as part of range)
    merged_subs = prev_u.sub_spans + new_unit.sub_spans
    units[prev_last_idx] = LogicalUnit(
        kind="table",
        char_start=prev_u.char_start,
        char_end=new_unit.char_end,
        header_end=prev_u.header_end,
        sub_spans=merged_subs,
        n_cols=prev_u.n_cols,
        page_start=prev_u.page_start,
        page_end=cur_page,
    )
    return True


def parse_pdf_liteparse(
    data: bytes,
    filename: str,
    *,
    ocr_enabled: bool = False,
    keep_headers_footers: bool = False,
) -> ParsedPdfPayload:
    """Parse PDF bytes with LlamaIndex ``LiteParse`` preserving exact logical units and tables."""
    with _LP_LOCK:
        parser = _get_liteparse(ocr_enabled=ocr_enabled, keep_headers_footers=keep_headers_footers)
        result = parser.parse(data)

    parts: list[str] = []
    page_bounds: list[tuple[int, int, int]] = []
    headings: list[tuple[int, int, str]] = []
    units: list[LogicalUnit] = []
    cursor = 0
    n_pages = int(result.total_pages or len(result.pages))

    prev_page_num: int | None = None
    prev_page_tail_table_idx: int | None = None
    prev_page_tail_table_hdr: str | None = None

    for pg in result.pages:
        p_idx = int(pg.page_num)
        blocks = list(pg.blocks or ())

        # Render blocks for this page into a local buffer first so empty pages are cleanly skipped
        page_buf: list[str] = []
        page_units_local: list[LogicalUnit] = []
        page_headings_local: list[tuple[int, int, str]] = []
        page_table_hdrs_local: dict[int, str] = {}
        local_pos = 0

        def _append_chunk(chunk: str, _buf: list[str] = page_buf) -> tuple[int, int]:
            nonlocal local_pos
            if _buf:
                _buf.append("\n\n")
                local_pos += 2
            s = local_pos
            _buf.append(chunk)
            local_pos += len(chunk)
            return s, local_pos

        bi = 0
        while bi < len(blocks):
            blk = blocks[bi]
            kind = str(blk.kind or "")

            if kind == "heading":
                raw_h = _clean_lp_inline(blk.text or "").strip()
                if raw_h:
                    lvl = max(1, min(6, int(blk.level or 2)))
                    rendered = f"{'#' * lvl} {raw_h}"
                    cs, ce = _append_chunk(rendered)
                    page_units_local.append(
                        LogicalUnit(
                            kind="heading",
                            char_start=cs,
                            char_end=ce,
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                    lbl = _clean_heading_label(raw_h)
                    if len(lbl) >= 2:
                        page_headings_local.append((cs, ce, lbl))
                bi += 1
                continue

            if kind == "paragraph":
                txt = _clean_lp_inline(blk.text or "").strip()
                if txt:
                    cs, ce = _append_chunk(txt)
                    page_units_local.append(
                        LogicalUnit(
                            kind="paragraph",
                            char_start=cs,
                            char_end=ce,
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                bi += 1
                continue

            if kind == "list_item":
                # Group consecutive list items on the same page into one complete list unit
                items: list[str] = []
                while bi < len(blocks) and str(blocks[bi].kind or "") == "list_item":
                    lb = blocks[bi]
                    item_txt = _clean_lp_inline(lb.text or "").strip()
                    if item_txt:
                        indent = "  " * max(0, int(lb.level or 0))
                        mk = _normalize_list_marker(lb.marker, lb.ordered)
                        items.append(f"{indent}{mk} {item_txt}")
                    bi += 1
                if items:
                    if page_buf:
                        page_buf.append("\n\n")
                        local_pos += 2
                    list_cs = local_pos
                    item_spans: list[tuple[int, int]] = []
                    for idx_it, line in enumerate(items):
                        if idx_it > 0:
                            page_buf.append("\n")
                            local_pos += 1
                        is0 = local_pos
                        page_buf.append(line)
                        local_pos += len(line)
                        item_spans.append((is0, local_pos))
                    page_units_local.append(
                        LogicalUnit(
                            kind="list",
                            char_start=list_cs,
                            char_end=local_pos,
                            sub_spans=tuple(item_spans),
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                continue

            if kind == "table":
                preview_pos = local_pos + (2 if page_buf else 0)
                # Detect cross-page continuation if this is the very first rendered block on p_idx
                cont_hdr: str | None = None
                if (
                    not page_units_local
                    and prev_page_tail_table_idx is not None
                    and prev_page_num is not None
                    and p_idx == prev_page_num + 1
                ):
                    prev_u = units[prev_page_tail_table_idx]
                    cand_rows = ([blk.header] if blk.header else []) + list(blk.rows or ())
                    cand_cols = max(
                        (len(r) for r in cand_rows if any(c.text.strip() for c in r)),
                        default=0,
                    )
                    est_chars = sum(len(c.text) + 3 for r in cand_rows for c in r) + 64
                    if (
                        cand_cols >= 2
                        and cand_cols == prev_u.n_cols
                        and (cursor - prev_u.char_start + est_chars) <= _MAX_CROSS_PAGE_TABLE_CHARS
                    ):
                        cont_hdr = prev_page_tail_table_hdr

                rendered_tbl = _render_liteparse_table(
                    blk.header,
                    blk.rows,
                    preview_pos,
                    continuation_of_header=cont_hdr,
                )
                if rendered_tbl is not None:
                    tbl_md, hdr_end, row_spans, n_cols, norm_hdr = rendered_tbl
                    cs, ce = _append_chunk(tbl_md)
                    page_table_hdrs_local[len(page_units_local)] = (
                        prev_page_tail_table_hdr
                        if (cont_hdr is not None and prev_page_tail_table_hdr is not None)
                        else norm_hdr
                    )
                    page_units_local.append(
                        LogicalUnit(
                            kind="table",
                            char_start=cs,
                            char_end=ce,
                            header_end=hdr_end,
                            sub_spans=row_spans,
                            n_cols=n_cols,
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                bi += 1
                continue

            if kind == "grid_fallback":
                raw_lines = list(blk.lines) if blk.lines else (blk.text or "").splitlines()
                clean_lines = [
                    _clean_lp_inline(ln).rstrip() for ln in raw_lines if ln and ln.strip()
                ]
                if clean_lines:
                    if page_buf:
                        page_buf.append("\n\n")
                        local_pos += 2
                    g_cs = local_pos
                    line_spans: list[tuple[int, int]] = []
                    for idx_ln, ln in enumerate(clean_lines):
                        if idx_ln > 0:
                            page_buf.append("\n")
                            local_pos += 1
                        ls0 = local_pos
                        page_buf.append(ln)
                        local_pos += len(ln)
                        line_spans.append((ls0, local_pos))
                    page_units_local.append(
                        LogicalUnit(
                            kind="grid_fallback",
                            char_start=g_cs,
                            char_end=local_pos,
                            header_end=line_spans[0][1] if line_spans else local_pos,
                            sub_spans=tuple(line_spans),
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                bi += 1
                continue

            if kind == "code":
                raw_lines = list(blk.lines) if blk.lines else (blk.text or "").splitlines()
                clean_lines = [_clean_lp_inline(ln).rstrip() for ln in raw_lines]
                if any(ln.strip() for ln in clean_lines):
                    lang = (blk.lang or "").strip()
                    if page_buf:
                        page_buf.append("\n\n")
                        local_pos += 2
                    c_cs = local_pos
                    open_fence = f"```{lang}\n"
                    page_buf.append(open_fence)
                    local_pos += len(open_fence)
                    line_spans = []
                    for idx_ln, ln in enumerate(clean_lines):
                        if idx_ln > 0:
                            page_buf.append("\n")
                            local_pos += 1
                        ls0 = local_pos
                        page_buf.append(ln)
                        local_pos += len(ln)
                        line_spans.append((ls0, local_pos))
                    close_fence = "\n```"
                    page_buf.append(close_fence)
                    local_pos += len(close_fence)
                    page_units_local.append(
                        LogicalUnit(
                            kind="code",
                            char_start=c_cs,
                            char_end=local_pos,
                            sub_spans=tuple(line_spans),
                            page_start=p_idx,
                            page_end=p_idx,
                        )
                    )
                bi += 1
                continue

            # rule / figure / unknown: keep text only if explicitly present
            if blk.text and blk.text.strip():
                txt = _clean_lp_inline(blk.text).strip()
                cs, ce = _append_chunk(txt)
                page_units_local.append(
                    LogicalUnit(
                        kind="paragraph",
                        char_start=cs,
                        char_end=ce,
                        page_start=p_idx,
                        page_end=p_idx,
                    )
                )
            bi += 1

        # Per-page fallback when LiteParse returned no structured blocks but did return text
        page_text = "".join(page_buf).strip()
        if not page_text:
            fb_raw = _clean_lp_inline((pg.markdown or pg.text or "").strip())
            if fb_raw and not _EMPTY_FENCE_RE.match(fb_raw):
                page_text = re.sub(r"\n{4,}", "\n\n\n", fb_raw).strip()
                page_units_local = parse_logical_units_from_text(page_text, page_num=p_idx)
                page_headings_local = [
                    (
                        u.char_start,
                        u.char_end,
                        _clean_heading_label(page_text[u.char_start : u.char_end].lstrip("# ")),
                    )
                    for u in page_units_local
                    if u.kind == "heading"
                ]

        if not page_text:
            prev_page_tail_table_idx = None
            prev_page_tail_table_hdr = None
            continue

        marker = f"[[page {p_idx}]]\n"
        if parts:
            parts.append("\n\n")
            cursor += 2
        page_start = cursor
        parts.append(marker)
        cursor += len(marker)
        body_start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        page_bounds.append((p_idx, page_start, cursor))

        # Shift local offsets to global document offsets
        for hs, he, htxt in page_headings_local:
            headings.append((body_start + hs, body_start + he, htxt))

        first_on_page = True
        last_unit_idx_on_page: int | None = None
        last_local_idx_on_page: int | None = None
        for loc_i, u in enumerate(page_units_local):
            shifted = LogicalUnit(
                kind=u.kind,
                char_start=body_start + u.char_start,
                char_end=body_start + u.char_end,
                header_end=(body_start + u.header_end) if u.header_end is not None else None,
                sub_spans=tuple((body_start + a, body_start + b) for a, b in u.sub_spans),
                n_cols=u.n_cols,
                page_start=p_idx,
                page_end=p_idx,
            )
            if first_on_page and _try_merge_cross_page_table(
                units,
                prev_page_tail_table_idx,
                shifted,
                prev_page=prev_page_num,
                cur_page=p_idx,
            ):
                last_unit_idx_on_page = prev_page_tail_table_idx
                last_local_idx_on_page = loc_i
            else:
                units.append(shifted)
                last_unit_idx_on_page = len(units) - 1
                last_local_idx_on_page = loc_i
            first_on_page = False

        prev_page_num = p_idx
        if (
            last_unit_idx_on_page is not None
            and units[last_unit_idx_on_page].kind == "table"
        ):
            prev_page_tail_table_idx = last_unit_idx_on_page
            prev_page_tail_table_hdr = page_table_hdrs_local.get(last_local_idx_on_page or -1)
        else:
            prev_page_tail_table_idx = None
            prev_page_tail_table_hdr = None

    full_text = "".join(parts)
    title = headings[0][2] if headings else Path(filename).stem
    return ParsedPdfPayload(
        text=full_text,
        n_pages=n_pages,
        page_bounds=page_bounds,
        headings=headings,
        units=units,
        title=title[:120],
        parser_used="liteparse",
    )


# ---------------------------------------------------------------------------
# Structure-preserving HTML & CSV/TSV converters
# ---------------------------------------------------------------------------


class _StructuredHTMLToMarkdown(HTMLParser):
    """Stdlib HTML -> Markdown converter preserving tables, headings, lists, and code."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._blocks: list[str] = []
        self._cur: list[str] = []

        # Heading state
        self._heading_level: int | None = None
        # Code / pre state
        self._in_pre = False
        self._pre_buf: list[str] = []
        # List state
        self._list_stack: list[tuple[str, int]] = []  # ("ul"|"ol", counter)
        self._in_li = False
        self._li_buf: list[str] = []
        self._list_lines: list[str] = []
        # Table state
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None

    def _flush_paragraph(self) -> None:
        if self._cur:
            txt = " ".join("".join(self._cur).split())
            if txt:
                self._blocks.append(txt)
            self._cur.clear()

    def _flush_list(self) -> None:
        if self._list_lines:
            self._blocks.append("\n".join(self._list_lines))
            self._list_lines.clear()

    def _flush_table(self) -> None:
        rows = [r for r in self._table_rows if any(c for c in r)]
        self._table_rows.clear()
        if not rows:
            return
        n_cols = max(len(r) for r in rows)
        if n_cols == 0:
            return
        padded = [r + [""] * (n_cols - len(r)) for r in rows]
        lines = [
            "| " + " | ".join(padded[0]) + " |",
            "| " + " | ".join(["---"] * n_cols) + " |",
        ]
        for r in padded[1:]:
            lines.append("| " + " | ".join(r) + " |")
        self._blocks.append("\n".join(lines))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg", "template"}:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if t in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._flush_paragraph()
            self._flush_list()
            self._heading_level = int(t[1])
            return
        if t == "pre":
            self._flush_paragraph()
            self._flush_list()
            self._in_pre = True
            self._pre_buf.clear()
            return
        if t == "table":
            self._flush_paragraph()
            self._flush_list()
            self._in_table = True
            self._table_rows.clear()
            return
        if t == "tr" and self._in_table:
            self._cur_row = []
            return
        if t in {"th", "td"} and self._in_table:
            if self._cur_row is None:
                self._cur_row = []
            self._cur_cell = []
            return
        if t in {"ul", "ol"}:
            self._flush_paragraph()
            self._list_stack.append((t, 0))
            return
        if t == "li":
            if self._in_li and self._li_buf:
                self._finish_li()
            self._in_li = True
            self._li_buf.clear()
            return
        if (
            t in {"p", "div", "section", "article", "header", "footer", "blockquote"}
            and not self._in_table
            and not self._in_li
        ):
            self._flush_paragraph()
        elif t == "br":
            if self._cur_cell is not None:
                self._cur_cell.append(" ")
            elif self._in_pre:
                self._pre_buf.append("\n")
            elif self._in_li:
                self._li_buf.append(" ")
            else:
                self._cur.append("\n")

    def _finish_li(self) -> None:
        txt = " ".join("".join(self._li_buf).split())
        self._li_buf.clear()
        self._in_li = False
        if not txt:
            return
        depth = max(0, len(self._list_stack) - 1)
        indent = "  " * depth
        if self._list_stack and self._list_stack[-1][0] == "ol":
            ltype, cnt = self._list_stack[-1]
            cnt += 1
            self._list_stack[-1] = (ltype, cnt)
            self._list_lines.append(f"{indent}{cnt}. {txt}")
        else:
            self._list_lines.append(f"{indent}- {txt}")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style", "noscript", "svg", "template"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if t in {"h1", "h2", "h3", "h4", "h5", "h6"} and self._heading_level is not None:
            txt = " ".join("".join(self._cur).split())
            self._cur.clear()
            if txt:
                self._blocks.append(f"{'#' * self._heading_level} {txt}")
            self._heading_level = None
            return
        if t == "pre" and self._in_pre:
            code_txt = "".join(self._pre_buf).strip("\n")
            self._pre_buf.clear()
            self._in_pre = False
            if code_txt.strip():
                self._blocks.append(f"```\n{code_txt}\n```")
            return
        if t in {"th", "td"} and self._cur_cell is not None:
            cell = " ".join("".join(self._cur_cell).split()).replace("|", "\\|")
            if self._cur_row is not None:
                self._cur_row.append(cell)
            self._cur_cell = None
            return
        if t == "tr" and self._in_table:
            if self._cur_row is not None:
                self._table_rows.append(self._cur_row)
                self._cur_row = None
            return
        if t == "table" and self._in_table:
            self._in_table = False
            self._flush_table()
            return
        if t == "li" and self._in_li:
            self._finish_li()
            return
        if t in {"ul", "ol"}:
            if self._in_li:
                self._finish_li()
            if self._list_stack:
                self._list_stack.pop()
            if not self._list_stack:
                self._flush_list()
            return
        if (
            t in {"p", "div", "section", "article", "header", "footer", "blockquote"}
            and not self._in_table
            and not self._in_li
        ):
            self._flush_paragraph()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self._pre_buf.append(data)
        elif self._cur_cell is not None:
            self._cur_cell.append(data)
        elif self._in_li:
            self._li_buf.append(data)
        else:
            self._cur.append(data)

    def render(self) -> str:
        if self._in_li:
            self._finish_li()
        self._flush_list()
        if self._in_table:
            self._flush_table()
        self._flush_paragraph()
        return "\n\n".join(b for b in self._blocks if b.strip())


def html_to_markdown(raw_html: str) -> str:
    """Convert HTML into structure-preserving Markdown (headings, tables, lists, code)."""
    parser = _StructuredHTMLToMarkdown()
    parser.feed(raw_html)
    parser.close()
    md = html.unescape(parser.render())
    return re.sub(r"\n{4,}", "\n\n\n", md).strip()


def delimited_to_markdown(raw: str, *, delimiter: str = ",") -> str:
    """Convert CSV/TSV text into a GFM Markdown table when it has a clean tabular structure."""
    try:
        rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
    except Exception:
        return raw.strip()
    non_empty = [
        [c.strip().replace("|", "\\|") for c in r]
        for r in rows
        if any(c.strip() for c in r)
    ]
    if len(non_empty) < 2:
        return raw.strip()
    n_cols = max(len(r) for r in non_empty)
    if not (2 <= n_cols <= 32):
        return raw.strip()
    padded = [r + [""] * (n_cols - len(r)) for r in non_empty]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * n_cols) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Universal Markdown / Plain-text Logical Unit Parser
# ---------------------------------------------------------------------------


def _count_pipe_cols(line: str) -> int:
    s = line.strip()
    if "|" not in s:
        return 0
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return len(s.split("|"))


def _is_pipe_table_row(line: str) -> bool:
    s = line.strip()
    if not s or "|" not in s:
        return False
    # Exclude single pipe inside prose unless explicitly bordered with leading/trailing pipe
    n_pipes = s.count("|") - s.count("\\|")
    if s.startswith("|") and s.endswith("|") and n_pipes >= 2:
        return True
    return n_pipes >= 2


def parse_logical_units_from_text(
    text: str,
    *,
    page_num: int | None = None,
) -> list[LogicalUnit]:
    """Deterministically segment Markdown / plain text into non-overlapping ``LogicalUnit``s.

    Never modifies ``text``; every ``(char_start, char_end)`` is an exact slice of ``text``.
    """
    if not text:
        return []

    # Split preserving exact char offsets of every line (without trailing '\n')
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for raw_ln in text.splitlines(keepends=True):
        ln_body = raw_ln.rstrip("\r\n")
        lines.append((pos, pos + len(ln_body), ln_body))
        pos += len(raw_ln)

    units: list[LogicalUnit] = []
    n = len(lines)
    i = 0

    while i < n:
        s0, e0, ln = lines[i]
        stripped = ln.strip()

        # Skip blank lines and page markers (kept outside all units by contract)
        if not stripped or _PAGE_MARKER_LINE_RE.match(stripped):
            i += 1
            continue

        # 1. Fenced code block (``` or ~~~)
        fm = _FENCE_RE.match(ln)
        if fm:
            fence_char = fm.group(1)[0]
            fence_len = len(fm.group(1))
            code_start = s0
            sub_spans: list[tuple[int, int]] = []
            j = i + 1
            while j < n:
                js, je, jln = lines[j]
                jstr = jln.strip()
                if jstr.startswith(fence_char * fence_len) and set(jstr) == {fence_char}:
                    code_end = je
                    j += 1
                    break
                sub_spans.append((js, je))
                j += 1
            else:
                code_end = lines[j - 1][1]
            units.append(
                LogicalUnit(
                    kind="code",
                    char_start=code_start,
                    char_end=code_end,
                    sub_spans=tuple(sub_spans),
                    page_start=page_num,
                    page_end=page_num,
                )
            )
            i = j
            continue

        # 2. GFM Markdown pipe table (header + |---| separator + body rows)
        if (
            i + 1 < n
            and "|" in ln
            and _MD_TABLE_SEP_RE.match(lines[i + 1][2])
        ):
            t_start = s0
            n_cols = max(2, _count_pipe_cols(ln))
            header_end = lines[i + 1][1]
            row_spans: list[tuple[int, int]] = []
            j = i + 2
            while j < n:
                js, je, jln = lines[j]
                if not jln.strip() or _PAGE_MARKER_LINE_RE.match(jln.strip()):
                    break
                if "|" not in jln:
                    break
                row_spans.append((js, je))
                j += 1
            t_end = row_spans[-1][1] if row_spans else header_end
            units.append(
                LogicalUnit(
                    kind="table",
                    char_start=t_start,
                    char_end=t_end,
                    header_end=header_end,
                    sub_spans=tuple(row_spans),
                    n_cols=n_cols,
                    page_start=page_num,
                    page_end=page_num,
                )
            )
            i = j
            continue

        # 3. Unseparated pipe table (>= 2 consecutive pipe rows with matching column count)
        if _is_pipe_table_row(ln) and i + 1 < n and _is_pipe_table_row(lines[i + 1][2]):
            cols0 = _count_pipe_cols(ln)
            if cols0 >= 2 and _count_pipe_cols(lines[i + 1][2]) == cols0:
                t_start = s0
                header_end = e0
                row_spans = []
                j = i + 1
                while j < n and _is_pipe_table_row(lines[j][2]):
                    if _count_pipe_cols(lines[j][2]) != cols0:
                        break
                    row_spans.append((lines[j][0], lines[j][1]))
                    j += 1
                t_end = row_spans[-1][1]
                units.append(
                    LogicalUnit(
                        kind="table",
                        char_start=t_start,
                        char_end=t_end,
                        header_end=header_end,
                        sub_spans=tuple(row_spans),
                        n_cols=cols0,
                        page_start=page_num,
                        page_end=page_num,
                    )
                )
                i = j
                continue

        # 4. Tab-separated table (>= 2 consecutive rows with matching >= 2 tab-separated cols)
        if "\t" in ln and i + 1 < n and "\t" in lines[i + 1][2]:
            tcols0 = len([c for c in ln.split("\t")])
            if tcols0 >= 2 and len(lines[i + 1][2].split("\t")) == tcols0:
                t_start = s0
                header_end = e0
                row_spans = []
                j = i + 1
                while j < n and "\t" in lines[j][2] and len(lines[j][2].split("\t")) == tcols0:
                    row_spans.append((lines[j][0], lines[j][1]))
                    j += 1
                t_end = row_spans[-1][1]
                units.append(
                    LogicalUnit(
                        kind="table",
                        char_start=t_start,
                        char_end=t_end,
                        header_end=header_end,
                        sub_spans=tuple(row_spans),
                        n_cols=tcols0,
                        page_start=page_num,
                        page_end=page_num,
                    )
                )
                i = j
                continue

        # 5. Markdown heading (# .. ######)
        if _MD_HEADING_RE.match(stripped):
            units.append(
                LogicalUnit(
                    kind="heading",
                    char_start=s0,
                    char_end=e0,
                    page_start=page_num,
                    page_end=page_num,
                )
            )
            i += 1
            continue

        # 6. Bullet / numbered list (contiguous items + indented continuation lines)
        if _LIST_ITEM_RE.match(ln):
            list_start = s0
            item_spans: list[tuple[int, int]] = []
            cur_item_start = s0
            cur_item_end = e0
            j = i + 1
            while j < n:
                js, je, jln = lines[j]
                jstr = jln.strip()
                if not jstr or _PAGE_MARKER_LINE_RE.match(jstr):
                    break
                if _LIST_ITEM_RE.match(jln):
                    item_spans.append((cur_item_start, cur_item_end))
                    cur_item_start = js
                    cur_item_end = je
                    j += 1
                elif jln.startswith(("  ", "\t")) and not _FENCE_RE.match(jln):
                    # Indented continuation line of current list item
                    cur_item_end = je
                    j += 1
                else:
                    break
            item_spans.append((cur_item_start, cur_item_end))
            units.append(
                LogicalUnit(
                    kind="list",
                    char_start=list_start,
                    char_end=cur_item_end,
                    sub_spans=tuple(item_spans),
                    page_start=page_num,
                    page_end=page_num,
                )
            )
            i = j
            continue

        # 7. Paragraph: contiguous prose lines until blank line / structural boundary
        p_start = s0
        p_end = e0
        j = i + 1
        while j < n:
            js, je, jln = lines[j]
            jstr = jln.strip()
            if not jstr or _PAGE_MARKER_LINE_RE.match(jstr):
                break
            if (
                _FENCE_RE.match(jln)
                or _MD_HEADING_RE.match(jstr)
                or _LIST_ITEM_RE.match(jln)
                or (j + 1 < n and "|" in jln and _MD_TABLE_SEP_RE.match(lines[j + 1][2]))
                or (_is_pipe_table_row(jln) and j + 1 < n and _is_pipe_table_row(lines[j + 1][2]))
            ):
                break
            p_end = je
            j += 1
        units.append(
            LogicalUnit(
                kind="paragraph",
                char_start=p_start,
                char_end=p_end,
                page_start=page_num,
                page_end=page_num,
            )
        )
        i = j

    # Merge adjacent cross-page tables separated solely by whitespace + a single page marker
    if len(units) >= 2:
        merged: list[LogicalUnit] = [units[0]]
        for u in units[1:]:
            prev = merged[-1]
            if (
                prev.kind == "table"
                and u.kind == "table"
                and prev.n_cols >= 2
                and prev.n_cols == u.n_cols
                and (u.char_end - prev.char_start) <= _MAX_CROSS_PAGE_TABLE_CHARS
            ):
                gap = text[prev.char_end : u.char_start]
                gap_clean = _PAGE_MARKER_INLINE_RE.sub("", gap).strip()
                if not gap_clean:
                    merged[-1] = LogicalUnit(
                        kind="table",
                        char_start=prev.char_start,
                        char_end=u.char_end,
                        header_end=prev.header_end,
                        sub_spans=prev.sub_spans + u.sub_spans,
                        n_cols=prev.n_cols,
                        page_start=prev.page_start,
                        page_end=u.page_end,
                    )
                    continue
            merged.append(u)
        units = merged

    return units


def units_to_table_metas(units: Sequence[LogicalUnit], text: str) -> list[CL.TableMeta]:
    """Build ``CL.TableMeta`` entries from ``table`` and ``grid_fallback`` logical units."""
    out: list[CL.TableMeta] = []
    tlen = len(text)
    for u in units:
        if u.kind not in ("table", "grid_fallback"):
            continue
        cs = max(0, min(tlen, u.char_start))
        ce = max(cs, min(tlen, u.char_end))
        if ce <= cs:
            continue
        he = u.header_end if u.header_end is not None else min(ce, cs + 220)
        he = max(cs, min(ce, he))
        hdr_raw = text[cs:he]
        hdr_clean = " ".join(_PAGE_MARKER_INLINE_RE.sub(" ", hdr_raw).split())[:220]
        out.append(
            CL.TableMeta(
                header_start=cs,
                header_end=he,
                body_start=cs,
                body_end=ce,
                header_text=hdr_clean,
            )
        )
    return out


def strip_page_markers_clean(span_text: str) -> str:
    """Remove ``[[page N]]`` / ``[[pagina N]]`` markers while stitching cross-page Markdown tables seamlessly."""
    # Stitch consecutive table rows split by a page marker (and deduplicate repeated table header)
    s = _PAGE_MARKER_TABLE_BRIDGE_RE.sub(r"\1\n\2", span_text)
    s = _PAGE_MARKER_INLINE_RE.sub("", s)
    # Deduplicate repeated table header + |---| separator mid-table after page stitching
    lines = s.splitlines()
    cleaned: list[str] = []
    cur_tbl_hdr: str | None = None
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        if (
            idx + 1 < len(lines)
            and "|" in ln
            and _MD_TABLE_SEP_RE.match(lines[idx + 1])
        ):
            norm_hdr = " ".join(ln.split())
            if cur_tbl_hdr is not None and norm_hdr == cur_tbl_hdr:
                # Repeated continuation header on next page -> drop header + separator
                idx += 2
                continue
            cur_tbl_hdr = norm_hdr
            cleaned.append(ln)
            cleaned.append(lines[idx + 1])
            idx += 2
            continue
        if "|" not in ln:
            cur_tbl_hdr = None
        cleaned.append(ln)
        idx += 1
    return "\n".join(cleaned).strip()


# ---------------------------------------------------------------------------
# Complete Logical-Unit Span Expansion & Budget Packing
# ---------------------------------------------------------------------------


def _nonws_count(s: str) -> int:
    return sum(1 for ch in s if not ch.isspace())


def _trim_span_chars(text: str, c0: int, c1: int) -> tuple[int, int]:
    """Trim leading/trailing whitespace and page markers before checking unit overlap."""
    n = len(text)
    c0 = max(0, min(n, c0))
    c1 = max(c0, min(n, c1))
    # Trim leading whitespace / page markers
    while c0 < c1:
        if text[c0].isspace():
            c0 += 1
            continue
        m = _PAGE_MARKER_INLINE_RE.match(text, c0)
        if m and m.end() <= c1:
            c0 = m.end()
            continue
        break
    # Trim trailing whitespace / page markers
    while c1 > c0 and text[c1 - 1].isspace():
        c1 -= 1
    return c0, c1


def _chars_to_local_tokens(off: np.ndarray, c0: int, c1: int) -> tuple[int, int] | None:
    if len(off) == 0 or c1 <= c0:
        return None
    sp = D.span_to_tokens(off, c0, c1)
    if sp is not None and sp[1] > sp[0]:
        return sp
    # Fallback via searchsorted on token ends/starts
    a = int(np.searchsorted(off[:, 1], c0, side="right"))
    b = int(np.searchsorted(off[:, 0], c1, side="left"))
    a = max(0, min(len(off) - 1, a))
    b = max(a + 1, min(len(off), b))
    return a, b


def _interval_subtract(
    a: int, b: int, covered: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    segs = [(a, b)]
    for ca, cb in covered:
        nxt: list[tuple[int, int]] = []
        for x, y in segs:
            if cb <= x or ca >= y:
                nxt.append((x, y))
            else:
                if x < ca:
                    nxt.append((x, ca))
                if cb < y:
                    nxt.append((cb, y))
        segs = nxt
        if not segs:
            break
    return segs


def _snap_sentence_window(
    text: str,
    off: np.ndarray,
    unit_c0: int,
    unit_c1: int,
    hit_c0: int,
    hit_c1: int,
    max_tokens: int,
) -> tuple[int, int, int, int]:
    """Slice a degenerate giant wall-of-text paragraph strictly at sentence boundaries."""
    body = text[unit_c0:unit_c1]
    sent_bounds: list[tuple[int, int]] = []
    prev = 0
    for m in _SENTENCE_END_RE.finditer(body):
        end = m.end()
        s_txt = body[prev:end].strip()
        if s_txt:
            lead = len(body[prev:end]) - len(body[prev:end].lstrip())
            trail = len(body[prev:end]) - len(body[prev:end].rstrip())
            sent_bounds.append((unit_c0 + prev + lead, unit_c0 + end - trail))
        prev = end
    if prev < len(body) and body[prev:].strip():
        lead = len(body[prev:]) - len(body[prev:].lstrip())
        trail = len(body[prev:]) - len(body[prev:].rstrip())
        sent_bounds.append((unit_c0 + prev + lead, unit_c1 - trail))

    if not sent_bounds:
        tok = _chars_to_local_tokens(off, hit_c0, hit_c1)
        assert tok is not None
        la, lb = tok
        if lb - la > max_tokens:
            mid = (la + lb) // 2
            la = max(0, mid - max_tokens // 2)
            lb = min(len(off), la + max_tokens)
        return la, lb, int(off[la, 0]), int(off[lb - 1, 1])

    # Find sentences overlapping the hit (or nearest sentence to hit midpoint)
    hit_mid = (hit_c0 + hit_c1) // 2
    ov_idx = [
        idx
        for idx, (sc0, sc1) in enumerate(sent_bounds)
        if sc0 < hit_c1 and hit_c0 < sc1
    ]
    if not ov_idx:
        best_i = min(
            range(len(sent_bounds)),
            key=lambda idx: abs((sent_bounds[idx][0] + sent_bounds[idx][1]) // 2 - hit_mid),
        )
        ov_idx = [best_i]

    lo = ov_idx[0]
    hi = ov_idx[-1]

    # Shrink if the overlapping sentences themselves exceed max_tokens
    while hi > lo:
        tok = _chars_to_local_tokens(off, sent_bounds[lo][0], sent_bounds[hi][1])
        if tok is not None and (tok[1] - tok[0]) <= max_tokens:
            break
        d_lo = abs((sent_bounds[lo][0] + sent_bounds[lo][1]) // 2 - hit_mid)
        d_hi = abs((sent_bounds[hi][0] + sent_bounds[hi][1]) // 2 - hit_mid)
        if d_lo >= d_hi:
            lo += 1
        else:
            hi -= 1

    # Expand outward to complete sentences while staying within max_tokens
    while True:
        expanded = False
        for cand_lo, cand_hi in ((lo - 1, hi), (lo, hi + 1)):
            if cand_lo < 0 or cand_hi >= len(sent_bounds):
                continue
            tok = _chars_to_local_tokens(off, sent_bounds[cand_lo][0], sent_bounds[cand_hi][1])
            if tok is not None and (tok[1] - tok[0]) <= max_tokens:
                lo, hi = cand_lo, cand_hi
                expanded = True
                break
        if not expanded:
            break

    c0_out, c1_out = sent_bounds[lo][0], sent_bounds[hi][1]
    tok_out = _chars_to_local_tokens(off, c0_out, c1_out)
    assert tok_out is not None
    la, lb = tok_out
    if lb - la > max_tokens:
        lb = la + max_tokens
        c1_out = int(off[lb - 1, 1])
    return la, lb, c0_out, c1_out


def _slice_oversized_unit(
    unit: LogicalUnit,
    text: str,
    off: np.ndarray,
    hit_c0: int,
    hit_c1: int,
    max_tokens: int,
) -> tuple[int, int, int, int, int, str | None]:
    """Gracefully slice a monster unit (> max_unit_tokens) strictly at sub-unit boundaries.

    Returns ``(loc_a, loc_b, char_start, char_end, n_tokens, override_text)``.
    For oversized tables, ALWAYS preserves the table header + complete contiguous rows around hit.
    """
    if unit.kind == "table" and unit.sub_spans and unit.header_end is not None:
        hdr_tok = _chars_to_local_tokens(off, unit.char_start, unit.header_end)
        hdr_ntok = (hdr_tok[1] - hdr_tok[0]) if hdr_tok is not None else 0
        rem_for_rows = max(32, max_tokens - hdr_ntok)
        subs = unit.sub_spans
        hit_mid = (hit_c0 + hit_c1) // 2
        best_r = min(
            range(len(subs)),
            key=lambda idx: (
                0 if (subs[idx][0] < hit_c1 and hit_c0 < subs[idx][1]) else 1,
                abs((subs[idx][0] + subs[idx][1]) // 2 - hit_mid),
            ),
        )
        lo = hi = best_r
        # Expand symmetrically row by row while staying within rem_for_rows
        while True:
            grew = False
            for c_lo, c_hi in ((lo - 1, hi), (lo, hi + 1)):
                if c_lo < 0 or c_hi >= len(subs):
                    continue
                rt = _chars_to_local_tokens(off, subs[c_lo][0], subs[c_hi][1])
                if rt is not None and (rt[1] - rt[0]) <= rem_for_rows:
                    lo, hi = c_lo, c_hi
                    grew = True
            if not grew:
                break

        rows_c0, rows_c1 = subs[lo][0], subs[hi][1]
        if lo == 0:
            # Contiguous from table header through row hi!
            tok = _chars_to_local_tokens(off, unit.char_start, rows_c1)
            assert tok is not None
            return tok[0], tok[1], unit.char_start, rows_c1, tok[1] - tok[0], None
        # Non-contiguous: stitch exact header + matched complete rows
        hdr_txt = text[unit.char_start : unit.header_end]
        rows_txt = text[rows_c0:rows_c1]
        rt = _chars_to_local_tokens(off, rows_c0, rows_c1)
        assert rt is not None
        ntok = hdr_ntok + (rt[1] - rt[0])
        return rt[0], rt[1], rows_c0, rows_c1, ntok, f"{hdr_txt}\n{rows_txt}"

    if unit.sub_spans and unit.kind in ("list", "grid_fallback", "code"):
        subs = unit.sub_spans
        hit_mid = (hit_c0 + hit_c1) // 2
        best_i = min(
            range(len(subs)),
            key=lambda idx: (
                0 if (subs[idx][0] < hit_c1 and hit_c0 < subs[idx][1]) else 1,
                abs((subs[idx][0] + subs[idx][1]) // 2 - hit_mid),
            ),
        )
        lo = hi = best_i
        while True:
            grew = False
            for c_lo, c_hi in ((lo - 1, hi), (lo, hi + 1)):
                if c_lo < 0 or c_hi >= len(subs):
                    continue
                rt = _chars_to_local_tokens(off, subs[c_lo][0], subs[c_hi][1])
                if rt is not None and (rt[1] - rt[0]) <= max_tokens:
                    lo, hi = c_lo, c_hi
                    grew = True
            if not grew:
                break
        c0_out, c1_out = subs[lo][0], subs[hi][1]
        rt = _chars_to_local_tokens(off, c0_out, c1_out)
        assert rt is not None
        override: str | None = None
        if unit.kind == "code":
            # Preserve fenced code syntax cleanly
            first_nl = text.find("\n", unit.char_start, unit.char_end)
            open_fence = text[unit.char_start : first_nl] if first_nl > unit.char_start else "```"
            override = f"{open_fence}\n{text[c0_out:c1_out]}\n```"
        return rt[0], rt[1], c0_out, c1_out, rt[1] - rt[0], override

    la, lb, c0_out, c1_out = _snap_sentence_window(
        text, off, unit.char_start, unit.char_end, hit_c0, hit_c1, max_tokens
    )
    return la, lb, c0_out, c1_out, lb - la, None


def pack_complete_logical_units(
    wins: Sequence[tuple[int, int, int]],
    corpus: Any,
    units_by_doc: dict[str, list[LogicalUnit]],
    *,
    budget_tokens: int = 2048,
    max_unit_tokens: int | None = None,
    max_paragraph_tokens: int = 512,
    top_k: int | None = None,
) -> list[PackedSpan]:
    """Expand ranked token spans to complete logical units and pack cleanly within token budget.

    Guarantees:
      - Any hit touching a ``table``, ``grid_fallback``, ``list``, ``code`` block, or normal
        ``paragraph`` expands to the ENTIRE logical unit (e.g., whole table including header and
        all rows).
      - No duplicate units are ever emitted across overlapping Stage-1/Stage-2 windows.
      - No logical unit is ever truncated mid-way to squeeze into leftover budget (oversized
        trailing candidates are skipped so smaller complete units can fill remaining budget).
      - Rank #1 complete unit is allowed up to ``max_unit_tokens`` (default
        ``max(budget_tokens, 2048)``); truly massive monster tables exceeding ``max_unit_tokens``
        fall back gracefully to table header + complete contiguous rows centered on the hit.
    """
    if not wins or budget_tokens <= 0:
        return []

    eff_max_unit = (
        int(max_unit_tokens) if max_unit_tokens is not None else max(int(budget_tokens), 2048)
    )
    eff_max_para = max(128, int(max_paragraph_tokens))

    # Precompute unit start arrays for O(log U) binary lookup per doc
    unit_starts_by_doc: dict[str, list[int]] = {
        did: [u.char_start for u in ulist] for did, ulist in units_by_doc.items()
    }
    covered_units: dict[int, set[int]] = {}
    covered_toks: dict[int, list[tuple[int, int]]] = {}
    out: list[PackedSpan] = []
    used_tokens = 0

    for d, a, b in wins:
        if top_k is not None and top_k > 0 and len(out) >= int(top_k):
            break
        if used_tokens >= budget_tokens:
            break

        did = corpus.doc_ids[d]
        text = corpus.texts[did]
        off = corpus.offsets[d]
        s0 = int(corpus.bounds[d])
        n_off = len(off)
        if n_off == 0:
            continue

        la_raw = max(0, min(n_off - 1, a - s0))
        lb_raw = max(la_raw + 1, min(n_off, b - s0))
        raw_c0, raw_c1 = _trim_span_chars(text, int(off[la_raw, 0]), int(off[lb_raw - 1, 1]))
        if raw_c1 <= raw_c0:
            raw_c0, raw_c1 = int(off[la_raw, 0]), int(off[lb_raw - 1, 1])

        units = units_by_doc.get(did)
        if not units:
            # Fallback if no structural units exist for this document
            rem = budget_tokens - used_tokens
            segs = _interval_subtract(la_raw, lb_raw, covered_toks.get(d, ()))
            for sx, sy in segs:
                if used_tokens >= budget_tokens:
                    break
                if sy - sx > rem:
                    if used_tokens > 0:
                        continue
                    sy = sx + rem
                covered_toks.setdefault(d, []).append((sx, sy))
                out.append(
                    PackedSpan(
                        doc_idx=d,
                        tok_start=s0 + sx,
                        tok_end=s0 + sy,
                        char_start=int(off[sx, 0]),
                        char_end=int(off[sy - 1, 1]),
                        n_tokens=sy - sx,
                        unit_types=("paragraph",),
                    )
                )
                used_tokens += sy - sx
                rem = budget_tokens - used_tokens
            continue

        # 1. Locate units overlapping [raw_c0, raw_c1) with meaningful non-whitespace overlap
        starts = unit_starts_by_doc[did]
        idx_hi = bisect.bisect_left(starts, raw_c1)
        idx_lo = max(0, bisect.bisect_right(starts, raw_c0) - 2)
        overlaps: list[tuple[int, int, int]] = []  # (unit_idx, nonws_overlap, unit_nonws)
        for ui in range(idx_lo, min(len(units), idx_hi + 1)):
            u = units[ui]
            if u.char_end <= raw_c0:
                continue
            if u.char_start >= raw_c1:
                break
            ov_s = max(raw_c0, u.char_start)
            ov_e = min(raw_c1, u.char_end)
            nw_ov = _nonws_count(text[ov_s:ov_e])
            nw_u = max(1, _nonws_count(text[u.char_start : u.char_end]))
            overlaps.append((ui, nw_ov, nw_u))

        if not overlaps:
            # Span landed in whitespace/page marker between units: snap to nearest unit
            near = max(0, min(len(units) - 1, bisect.bisect_right(starts, raw_c0) - 1))
            overlaps = [(near, 1, 1)]

        # Filter out negligible 1-2 char edge touches when a real body unit is also touched
        kept = [ui for ui, nw_ov, nw_u in overlaps if nw_ov >= min(8, max(1, nw_u // 2))]
        if not kept:
            kept = [max(overlaps, key=lambda x: x[1])[0]]

        u0, u1 = min(kept), max(kept)

        # Trim trailing orphan headings (never end a passage with a dangling section title)
        while u1 > u0 and units[u1].kind == "heading":
            u1 -= 1
        # Expand bare heading forward to include its immediate body unit (paragraph / table / list)
        if u0 == u1 and units[u0].kind == "heading" and u1 + 1 < len(units):
            u1 += 1

        # 2. Remove units already covered by higher-ranked passages -> contiguous uncovered runs
        cov_set = covered_units.setdefault(d, set())
        runs: list[tuple[int, int]] = []
        cur_r0: int | None = None
        for ui in range(u0, u1 + 1):
            if ui not in cov_set:
                if cur_r0 is None:
                    cur_r0 = ui
            else:
                if cur_r0 is not None:
                    runs.append((cur_r0, ui - 1))
                    cur_r0 = None
        if cur_r0 is not None:
            runs.append((cur_r0, u1))
        if not runs:
            continue

        # Prioritize uncovered run with largest overlap against original raw hit
        ov_map = {ui: nw_ov for ui, nw_ov, _ in overlaps}
        runs.sort(
            key=lambda r: -sum(ov_map.get(ui, 0) for ui in range(r[0], r[1] + 1))
        )

        # 3. Emit complete logical units per uncovered run
        for r0, r1 in runs:
            if top_k is not None and top_k > 0 and len(out) >= int(top_k):
                break
            remaining = budget_tokens - used_tokens
            if remaining <= 0:
                break

            # Trim trailing orphan heading inside uncovered run as well
            while r1 > r0 and units[r1].kind == "heading":
                r1 -= 1

            # Compute token span of this candidate run
            run_tok = _chars_to_local_tokens(off, units[r0].char_start, units[r1].char_end)
            if run_tok is None:
                continue
            run_ntok = run_tok[1] - run_tok[0]

            # Shrink oversized multi-unit runs strictly along unit boundaries
            if r1 > r0 and run_ntok > remaining:
                core_u = max(range(r0, r1 + 1), key=lambda ui: ov_map.get(ui, 0))
                core_tok = _chars_to_local_tokens(
                    off, units[core_u].char_start, units[core_u].char_end
                )
                if core_tok is not None and (core_tok[1] - core_tok[0]) <= remaining:
                    s_lo = s_hi = core_u
                    while True:
                        best_cand: tuple[int, int, int] | None = None
                        for c_lo, c_hi in ((s_lo - 1, s_hi), (s_lo, s_hi + 1)):
                            if c_lo < r0 or c_hi > r1:
                                continue
                            ct = _chars_to_local_tokens(
                                off, units[c_lo].char_start, units[c_hi].char_end
                            )
                            if ct is not None and (ct[1] - ct[0]) <= remaining:
                                add_u = c_lo if c_lo < s_lo else c_hi
                                score = ov_map.get(add_u, 0)
                                if best_cand is None or score > best_cand[0]:
                                    best_cand = (score, c_lo, c_hi)
                        if best_cand is None:
                            break
                        s_lo, s_hi = best_cand[1], best_cand[2]
                    while s_hi > s_lo and units[s_hi].kind == "heading":
                        s_hi -= 1
                    r0, r1 = s_lo, s_hi
                    run_tok = _chars_to_local_tokens(
                        off, units[r0].char_start, units[r1].char_end
                    )
                    if run_tok is None:
                        continue
                    run_ntok = run_tok[1] - run_tok[0]
                else:
                    # Focus strictly on the single core unit for single-unit handling below
                    r0 = r1 = core_u
                    run_tok = core_tok
                    if run_tok is None:
                        continue
                    run_ntok = run_tok[1] - run_tok[0]

            # Degenerate giant wall-of-text paragraph (> max_paragraph_tokens): sentence slice
            if (
                r0 == r1
                and units[r0].kind == "paragraph"
                and run_ntok > eff_max_para
            ):
                cap = (
                    min(remaining, eff_max_para)
                    if used_tokens > 0
                    else min(eff_max_unit, eff_max_para)
                )
                if cap < 32 and used_tokens > 0:
                    continue
                la, lb, sc0, sc1 = _snap_sentence_window(
                    text,
                    off,
                    units[r0].char_start,
                    units[r0].char_end,
                    raw_c0,
                    raw_c1,
                    max(32, cap),
                )
                # Ensure no overlap with earlier sentence slices of the same wall-of-text paragraph
                segs = _interval_subtract(la, lb, covered_toks.get(d, ()))
                if not segs:
                    continue
                best_seg = max(segs, key=lambda pair: pair[1] - pair[0])
                la, lb = best_seg
                if lb - la > remaining and used_tokens > 0:
                    continue
                sc0, sc1 = int(off[la, 0]), int(off[lb - 1, 1])
                covered_toks.setdefault(d, []).append((la, lb))
                out.append(
                    PackedSpan(
                        doc_idx=d,
                        tok_start=s0 + la,
                        tok_end=s0 + lb,
                        char_start=sc0,
                        char_end=sc1,
                        n_tokens=lb - la,
                        unit_types=("paragraph",),
                    )
                )
                used_tokens += lb - la
                continue

            # Normal case: complete logical unit(s) fit cleanly within remaining budget!
            if run_ntok <= remaining:
                for ui in range(r0, r1 + 1):
                    cov_set.add(ui)
                covered_toks.setdefault(d, []).append((run_tok[0], run_tok[1]))
                utypes = tuple(dict.fromkeys(units[ui].kind for ui in range(r0, r1 + 1)))
                out.append(
                    PackedSpan(
                        doc_idx=d,
                        tok_start=s0 + run_tok[0],
                        tok_end=s0 + run_tok[1],
                        char_start=units[r0].char_start,
                        char_end=units[r1].char_end,
                        n_tokens=run_ntok,
                        unit_types=utypes,
                    )
                )
                used_tokens += run_ntok
                continue

            # Single atomic unit exceeds remaining budget:
            if used_tokens == 0:
                u_single = units[r0]
                if run_ntok <= eff_max_unit:
                    # Rank #1 complete-unit guarantee (e.g. whole table even on small budget)
                    cov_set.add(r0)
                    covered_toks.setdefault(d, []).append((run_tok[0], run_tok[1]))
                    out.append(
                        PackedSpan(
                            doc_idx=d,
                            tok_start=s0 + run_tok[0],
                            tok_end=s0 + run_tok[1],
                            char_start=u_single.char_start,
                            char_end=u_single.char_end,
                            n_tokens=run_ntok,
                            unit_types=(u_single.kind,),
                        )
                    )
                    used_tokens += run_ntok
                else:
                    # Monster unit > max_unit_tokens: header + complete rows / items around hit
                    la, lb, sc0, sc1, ntok, override = _slice_oversized_unit(
                        u_single, text, off, raw_c0, raw_c1, eff_max_unit
                    )
                    cov_set.add(r0)
                    covered_toks.setdefault(d, []).append((la, lb))
                    out.append(
                        PackedSpan(
                            doc_idx=d,
                            tok_start=s0 + la,
                            tok_end=s0 + lb,
                            char_start=sc0,
                            char_end=sc1,
                            n_tokens=ntok,
                            unit_types=(u_single.kind,),
                            override_text=override,
                        )
                    )
                    used_tokens += ntok
            # Else (used_tokens > 0): never chop an atomic unit mid-way; skip & try smaller hits!

    return out
