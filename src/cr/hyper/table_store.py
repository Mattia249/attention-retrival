"""Structured Relational Table Store (SQLite + FTS5) with multi-page spread stitching.

Solves three systematic table failures in standard RAG / flattened PDF extraction:
  1. Lost column alignment: infers multi-column structure via PyMuPDF ``find_tables()`` OR
     ``words.parquet`` x-coordinate column clustering (with exact ``text.txt`` char spans).
  2. Split multi-page / 2-page spread tables: stitches consecutive-page tables that share
     column geometry or continuation headers.
  3. Scope/unit confusions (Consolidated vs Statutory, EUR vs local currency, €k vs €m):
     explicitly extracts and binds table title, headers, units, currency, scope, and nearby
     footnotes into contextualized row linearizations indexed in SQLite FTS5.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from cr.hyper.doc_tree import detect_scopes
from cr.hyper.text_clean import (
    PAGE_MARKER_RE,
    canonicalize_code,
    clean_text_fast,
    extract_codes,
    extract_years,
    tokenize_terms,
)

_TABLE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS structured_tables (
    table_id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    unit_id INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    section_path TEXT NOT NULL DEFAULT '',
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    n_cols INTEGER NOT NULL DEFAULT 0,
    n_rows INTEGER NOT NULL DEFAULT 0,
    headers_json TEXT NOT NULL DEFAULT '[]',
    units_currency TEXT NOT NULL DEFAULT '',
    scopes_json TEXT NOT NULL DEFAULT '[]',
    years_json TEXT NOT NULL DEFAULT '[]',
    footnotes TEXT NOT NULL DEFAULT '',
    markdown TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_stbl_doc ON structured_tables(doc_id, page_start, page_end);
CREATE INDEX IF NOT EXISTS idx_stbl_unit ON structured_tables(unit_id);

CREATE TABLE IF NOT EXISTS structured_table_rows (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_id INTEGER NOT NULL,
    doc_id TEXT NOT NULL,
    unit_id INTEGER NOT NULL,
    row_idx INTEGER NOT NULL,
    page INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    row_label TEXT NOT NULL DEFAULT '',
    cells_json TEXT NOT NULL DEFAULT '[]',
    linearized TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_strow_tbl ON structured_table_rows(table_id);
CREATE INDEX IF NOT EXISTS idx_strow_doc ON structured_table_rows(doc_id, page);

CREATE VIRTUAL TABLE IF NOT EXISTS structured_table_rows_fts USING fts5(
    linearized,
    row_label,
    table_context,
    content='structured_table_rows',
    content_rowid='row_id',
    tokenize="unicode61 tokenchars '-_#./%'"
);
"""

_UNIT_CURRENCY_RE = re.compile(
    r"(?:"
    r"(?:EUR|USD|GBP|CHF|€|\$|£)\s*(?:mln|mld|bn|m|k|milioni|migliaia|million|thousand|billion)?\b"
    r"|\b(?:in\s+)?(?:milioni|migliaia|miliardi|millions?|thousands?|billions?)\s+(?:di\s+|of\s+)?(?:euro|eur|usd|€|\$)\b"
    r"|\b(?:MWh|GWh|kWh|tCO2e?|ktCO2e?|MtCO2e?|GJ|TJ|MW|kW|GW|m3|kg|tonn?e?s?|%|bps|FTE)\b"
    r")",
    re.IGNORECASE,
)

_MD_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")
_MD_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")


@dataclass
class ParsedTableRow:
    row_idx: int
    page: int
    char_start: int
    char_end: int
    cells: list[str]


@dataclass
class ParsedTable:
    table_id: int
    doc_id: str
    unit_id: int
    title: str
    section_path: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    headers: list[str]
    rows: list[ParsedTableRow]
    units_currency: str = ""
    scopes: list[str] = field(default_factory=list)
    years: list[str] = field(default_factory=list)
    footnotes: str = ""

    @property
    def n_cols(self) -> int:
        c = len(self.headers)
        for r in self.rows:
            if len(r.cells) > c:
                c = len(r.cells)
        return c

    def to_markdown(self) -> str:
        ncols = self.n_cols
        if ncols <= 0:
            return ""
        hdr = (self.headers + [""] * ncols)[:ncols]
        lines = [
            "| " + " | ".join(h.replace("|", "\\|") for h in hdr) + " |",
            "| " + " | ".join(["---"] * ncols) + " |",
        ]
        for r in self.rows:
            padded = (r.cells + [""] * ncols)[:ncols]
            lines.append("| " + " | ".join(c.replace("|", "\\|") for c in padded) + " |")
        return "\n".join(lines)


def _detect_units_currency(text: str) -> str:
    seen: list[str] = []
    for m in _UNIT_CURRENCY_RE.finditer(text):
        val = " ".join(m.group(0).split())
        if val.lower() not in {s.lower() for s in seen}:
            seen.append(val)
            if len(seen) >= 5:
                break
    return ", ".join(seen)


def _digit_ratio(text: str) -> float:
    alnum = [c for c in text if c.isalnum()]
    if not alnum:
        return 0.0
    return sum(c.isdigit() for c in alnum) / len(alnum)


def _cluster_x_columns(word_rows: list[list[tuple[float, float, str]]]) -> list[float]:
    """Infer column start x-coordinates from horizontal word positions across table rows."""
    # Collect x0 of every horizontal segment (words separated by >= 8pt horizontally form cells)
    cell_x0s: list[float] = []
    for wrow in word_rows:
        if not wrow:
            continue
        sorted_w = sorted(wrow, key=lambda t: t[0])
        prev_x1: float | None = None
        for x0, x1, _txt in sorted_w:
            if prev_x1 is None or (x0 - prev_x1) >= 8.0:
                cell_x0s.append(x0)
            prev_x1 = x1
    if not cell_x0s:
        return [0.0]

    cell_x0s.sort()
    # Greedy 1D clustering with 18pt tolerance
    clusters: list[list[float]] = [[cell_x0s[0]]]
    for x in cell_x0s[1:]:
        if x - clusters[-1][-1] <= 18.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])

    # Keep clusters supported by at least 2 rows (or all if tiny table)
    min_sup = 2 if len(word_rows) >= 3 else 1
    centers = [sum(c) / len(c) for c in clusters if len(c) >= min_sup]
    return centers if centers else [sum(c) / len(c) for c in clusters[:8]]


def _assign_words_to_columns(
    words: list[tuple[float, float, str]], col_starts: list[float]
) -> list[str]:
    """Assign ``(x0, x1, text)`` tokens on one row into ``len(col_starts)`` aligned columns."""
    n = max(1, len(col_starts))
    buckets: list[list[str]] = [[] for _ in range(n)]
    for x0, _x1, txt in sorted(words, key=lambda t: t[0]):
        best_c = 0
        best_dist = abs(x0 - col_starts[0])
        for ci in range(1, n):
            d = abs(x0 - col_starts[ci])
            if d < best_dist:
                best_dist = d
                best_c = ci
        buckets[best_c].append(txt)
    return [" ".join(b).strip() for b in buckets]


def parse_markdown_tables(
    doc_id: str, raw_text: str, *, start_table_id: int = 1
) -> list[ParsedTable]:
    """Extract GFM Markdown tables (used for markdown/CSV docs and synthetic tests)."""
    lines = raw_text.splitlines(keepends=True)
    tables: list[ParsedTable] = []
    cur_lines: list[tuple[int, int, str]] = []
    cursor = 0
    next_tid = start_table_id

    def _flush() -> None:
        nonlocal next_tid
        if len(cur_lines) < 2:
            cur_lines.clear()
            return
        parsed_rows: list[tuple[int, int, list[str]]] = []
        for cs, ce, line in cur_lines:
            if _MD_SEP_RE.match(line):
                continue
            m = _MD_ROW_RE.match(line)
            if not m:
                continue
            cells = [clean_text_fast(c.strip()) for c in m.group(1).split("|")]
            parsed_rows.append((cs, ce, cells))
        if len(parsed_rows) < 2:
            cur_lines.clear()
            return

        c_start = cur_lines[0][0]
        c_end = cur_lines[-1][1]
        pre_lo = max(0, c_start - 300)
        if tables:
            pre_lo = max(pre_lo, tables[-1].char_end)
        pre_ctx = raw_text[pre_lo:c_start]
        pm_pre = list(PAGE_MARKER_RE.finditer(pre_ctx))
        if pm_pre:
            pre_ctx = pre_ctx[pm_pre[-1].end() :]
        post_ctx = raw_text[c_end : min(len(raw_text), c_end + 240)]
        pm_post = PAGE_MARKER_RE.search(post_ctx)
        if pm_post:
            post_ctx = post_ctx[: pm_post.start()]
        # Stop post_ctx before next markdown table or blank-line-separated heading
        next_tbl_pos = post_ctx.find("\n|")
        if next_tbl_pos >= 0:
            post_ctx = post_ctx[:next_tbl_pos]
        title_lines = [ln.strip(" #") for ln in pre_ctx.splitlines() if ln.strip()]
        title = clean_text_fast(title_lines[-1])[:140] if title_lines else ""

        headers = parsed_rows[0][2]
        body_rows = [
            ParsedTableRow(row_idx=i, page=0, char_start=cs, char_end=ce, cells=cells)
            for i, (cs, ce, cells) in enumerate(parsed_rows[1:])
        ]
        full_ctx = pre_ctx + "\n" + raw_text[c_start:c_end]
        tables.append(
            ParsedTable(
                table_id=next_tid,
                doc_id=doc_id,
                unit_id=-1,
                title=title,
                section_path="",
                page_start=0,
                page_end=0,
                char_start=c_start,
                char_end=c_end,
                headers=headers,
                rows=body_rows,
                units_currency=_detect_units_currency(full_ctx),
                scopes=detect_scopes(full_ctx),
                years=extract_years(full_ctx)[:8],
                footnotes=clean_text_fast(post_ctx)[:220]
                if re.search(r"(?:nota|note|\*|fonte|source)", post_ctx, re.I)
                else "",
            )
        )
        next_tid += 1
        cur_lines.clear()

    for line in lines:
        ln_len = len(line)
        if _MD_ROW_RE.match(line):
            cur_lines.append((cursor, cursor + ln_len, line))
        else:
            if cur_lines:
                _flush()
        cursor += ln_len
    if cur_lines:
        _flush()
    return tables


def extract_tables_from_blocks(
    doc_id: str,
    raw_text: str,
    blocks: Sequence[dict[str, Any]],
    words: Sequence[dict[str, Any]] | None = None,
    *,
    start_table_id: int = 1,
) -> list[ParsedTable]:
    """Reconstruct multi-column tables from ``blocks.parquet`` (+ optional ``words.parquet``).

    Includes automatic **cross-page & 2-page spread table stitching** when consecutive
    pages hold compatible column grids.
    """
    # Group contiguous `table_row` blocks per page/table
    raw_groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    last_page: int | None = None
    last_end = -1

    for b in blocks:
        btype = b.get("type")
        if btype == "table":
            if cur:
                raw_groups.append(cur)
                cur = []
            last_page = int(b.get("page", 0))
            last_end = -1
            continue
        if btype == "table_row":
            cs, ce = int(b.get("char_start", -1)), int(b.get("char_end", -1))
            if cs < 0 or ce <= cs or ce > len(raw_text):
                continue
            pg = int(b.get("page", 0))
            if cur and (pg != last_page or (last_end >= 0 and cs - last_end > 450)):
                raw_groups.append(cur)
                cur = []
            cur.append(b)
            last_page = pg
            last_end = ce
        elif cur and btype in ("heading", "text", "figure"):
            raw_groups.append(cur)
            cur = []
            last_end = -1
    if cur:
        raw_groups.append(cur)

    # Index words by block_id for fast O(1) column inference when available
    words_by_block: dict[int, list[tuple[float, float, str]]] = {}
    if words:
        for w in words:
            bid = int(w.get("block_id", -1))
            if bid >= 0:
                words_by_block.setdefault(bid, []).append(
                    (float(w.get("x0", 0.0)), float(w.get("x1", 0.0)), str(w.get("text", "")))
                )

    parsed: list[ParsedTable] = []
    next_tid = start_table_id

    for grp in raw_groups:
        if len(grp) < 2:
            continue
        grp.sort(key=lambda r: int(r["char_start"]))
        word_rows = [words_by_block.get(int(r.get("block_id", -1)), []) for r in grp]
        has_words = sum(1 for wr in word_rows if wr) >= max(2, len(grp) // 2)
        col_starts = _cluster_x_columns(word_rows) if has_words else []

        row_cells: list[tuple[int, int, int, list[str]]] = []
        for b, wrow in zip(grp, word_rows, strict=False):
            cs, ce, pg = int(b["char_start"]), int(b["char_end"]), int(b.get("page", 0))
            if has_words and len(col_starts) >= 2 and wrow:
                cells = [clean_text_fast(c) for c in _assign_words_to_columns(wrow, col_starts)]
            else:
                txt = clean_text_fast(raw_text[cs:ce])
                # Split on multi-space or tab gaps if present; otherwise keep single line split
                if "\t" in txt:
                    cells = [c.strip() for c in txt.split("\t") if c.strip()]
                elif "  " in txt:
                    cells = [c.strip() for c in re.split(r"\s{2,}", txt) if c.strip()]
                else:
                    cells = [txt.strip()]
            if any(cells):
                row_cells.append((pg, cs, ce, cells))

        if len(row_cells) < 2:
            continue

        # Detect 1-row or 2-row header
        hdr_rows = 1
        if len(row_cells) >= 3:
            r1_txt = " ".join(row_cells[1][3])
            if len(r1_txt) <= 180 and _digit_ratio(r1_txt) < 0.30:
                hdr_rows = 2

        if hdr_rows == 1:
            headers = row_cells[0][3]
            body_start_idx = 1
        else:
            n_c = max(len(row_cells[0][3]), len(row_cells[1][3]))
            h0 = (row_cells[0][3] + [""] * n_c)[:n_c]
            h1 = (row_cells[1][3] + [""] * n_c)[:n_c]
            headers = [f"{a} {b}".strip() for a, b in zip(h0, h1, strict=False)]
            body_start_idx = 2

        t_cs = row_cells[0][1]
        t_ce = row_cells[-1][2]
        p_s = row_cells[0][0]
        p_e = row_cells[-1][0]

        # Bound pre_ctx strictly to the current page & after previous table (no scope bleed)
        pre_lo = max(0, t_cs - 360)
        if parsed:
            pre_lo = max(pre_lo, parsed[-1].char_end)
        pre_slice = raw_text[pre_lo:t_cs]
        pm_matches = list(PAGE_MARKER_RE.finditer(pre_slice))
        if pm_matches:
            pre_slice = pre_slice[pm_matches[-1].end() :]
        pre_ctx = pre_slice

        # Bound post_ctx strictly before the next page marker
        post_slice = raw_text[t_ce : min(len(raw_text), t_ce + 320)]
        pm_next = PAGE_MARKER_RE.search(post_slice)
        if pm_next:
            post_slice = post_slice[: pm_next.start()]
        post_ctx = post_slice

        pre_lines = [ln.strip() for ln in pre_ctx.splitlines() if ln.strip()]
        title = clean_text_fast(pre_lines[-1])[:150] if pre_lines else ""
        footnotes = ""
        post_clean = clean_text_fast(post_ctx).strip()
        if post_clean and re.search(
            r"(?:^\*|\(\d\)|\bnota\b|\bnote\b|\bfonte\b|\bsource\b|\briespost|\brestated)",
            post_clean,
            re.IGNORECASE,
        ):
            footnotes = post_clean[:280]

        full_ctx = pre_ctx + "\n" + raw_text[t_cs:t_ce] + "\n" + post_ctx
        body = [
            ParsedTableRow(row_idx=idx, page=pg, char_start=cs, char_end=ce, cells=cells)
            for idx, (pg, cs, ce, cells) in enumerate(row_cells[body_start_idx:])
        ]

        tbl = ParsedTable(
            table_id=next_tid,
            doc_id=doc_id,
            unit_id=-1,
            title=title,
            section_path="",
            page_start=p_s,
            page_end=p_e,
            char_start=t_cs,
            char_end=t_ce,
            headers=headers,
            rows=body,
            units_currency=_detect_units_currency(full_ctx),
            scopes=detect_scopes(full_ctx),
            years=extract_years(full_ctx)[:8],
            footnotes=footnotes,
        )

        # Cross-page & 2-page spread table stitching!
        if parsed and _should_stitch_tables(parsed[-1], tbl):
            prev = parsed[-1]
            # Merge rows and extend bounds
            base_idx = len(prev.rows)
            # Include continuation table's first row as data if it is not a repeated header
            if (
                _norm_hdr(tbl.headers) != _norm_hdr(prev.headers)
                and _digit_ratio(" ".join(tbl.headers)) > 0.2
            ):
                prev.rows.append(
                    ParsedTableRow(
                        row_idx=base_idx,
                        page=tbl.page_start,
                        char_start=tbl.char_start,
                        char_end=tbl.rows[0].char_start if tbl.rows else tbl.char_end,
                        cells=tbl.headers,
                    )
                )
                base_idx += 1
            for offset, r in enumerate(tbl.rows):
                prev.rows.append(
                    ParsedTableRow(
                        row_idx=base_idx + offset,
                        page=r.page,
                        char_start=r.char_start,
                        char_end=r.char_end,
                        cells=r.cells,
                    )
                )
            prev.page_end = max(prev.page_end, tbl.page_end)
            prev.char_end = max(prev.char_end, tbl.char_end)
            for y in tbl.years:
                if y not in prev.years:
                    prev.years.append(y)
            for sc in tbl.scopes:
                if sc not in prev.scopes:
                    prev.scopes.append(sc)
            if tbl.footnotes and tbl.footnotes not in prev.footnotes:
                prev.footnotes = (prev.footnotes + " " + tbl.footnotes).strip()[:360]
        else:
            parsed.append(tbl)
            next_tid += 1

    return parsed


def _norm_hdr(headers: Sequence[str]) -> str:
    return " ".join(" ".join(h.lower().split()) for h in headers if h.strip())


def _should_stitch_tables(prev: ParsedTable, nxt: ParsedTable) -> bool:
    """Detect whether ``nxt`` on page ``p+1`` continues ``prev`` on page ``p``."""
    if nxt.page_start != prev.page_end + 1:
        return False
    if (nxt.char_end - prev.char_start) > 35000:
        return False
    # Never stitch tables that have conflicting financial scopes (e.g. Consolidated vs Statutory)
    prev_s, nxt_s = set(prev.scopes), set(nxt.scopes)
    if ("consolidated" in prev_s and "statutory" in nxt_s) or (
        "statutory" in prev_s and "consolidated" in nxt_s
    ):
        return False
    # Never stitch when page p+1 has a distinct new table title (unless explicit continuation)
    if nxt.title:
        nt_low = nxt.title.lower()
        pt_low = prev.title.lower()
        is_cont = any(k in nt_low for k in ("cont", "segue", "seguito"))
        if not is_cont and pt_low and nt_low != pt_low:
            return False
    # Exact repeated header across page break
    if prev.headers and nxt.headers and _norm_hdr(prev.headers) == _norm_hdr(nxt.headers):
        return True
    # Compatible multi-column grid with small gap (<= 600 chars between tables)
    return bool(
        prev.n_cols >= 2
        and abs(prev.n_cols - nxt.n_cols) <= 1
        and (nxt.char_start - prev.char_end) <= 600
    )


def linearize_table_row(tbl: ParsedTable, row: ParsedTableRow) -> tuple[str, str, str]:
    """Produce ``(row_label, linearized_text, table_context)`` binding headers, units & scope."""
    cells = row.cells
    row_label = cells[0] if cells else ""
    pairs: list[str] = []
    for ci, val in enumerate(cells):
        v = val.strip()
        if not v:
            continue
        hdr = tbl.headers[ci].strip() if ci < len(tbl.headers) else f"Col{ci + 1}"
        if ci == 0:
            pairs.append(f"{hdr}: {v}" if hdr else v)
        else:
            pairs.append(f"{hdr}={v}" if hdr else v)

    ctx_parts = [
        p for p in (tbl.section_path, tbl.title, tbl.units_currency, " ".join(tbl.scopes)) if p
    ]
    table_ctx = " | ".join(ctx_parts)
    prefix = f"[{table_ctx}] " if table_ctx else ""
    linearized = prefix + " | ".join(pairs)
    return row_label, linearized, table_ctx


class StructuredTableStore:
    """SQLite + FTS5 relational store for multi-column tables and linearized rows."""

    def __init__(self, conn: sqlite3.Connection, *, read_only: bool = False) -> None:
        self.conn = conn
        if not read_only:
            self.conn.executescript(_TABLE_SCHEMA_SQL)

    def next_table_id(self) -> int:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(table_id), 0) FROM structured_tables"
        ).fetchone()
        return int(row[0]) + 1

    def add_tables(self, tables: Sequence[ParsedTable]) -> None:
        if not tables:
            return
        for tbl in tables:
            md = tbl.to_markdown()
            self.conn.execute(
                """
                INSERT OR REPLACE INTO structured_tables(
                    table_id, doc_id, unit_id, title, section_path,
                    page_start, page_end, char_start, char_end,
                    n_cols, n_rows, headers_json, units_currency,
                    scopes_json, years_json, footnotes, markdown
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(tbl.table_id),
                    tbl.doc_id,
                    int(tbl.unit_id),
                    tbl.title,
                    tbl.section_path,
                    int(tbl.page_start),
                    int(tbl.page_end),
                    int(tbl.char_start),
                    int(tbl.char_end),
                    int(tbl.n_cols),
                    len(tbl.rows),
                    json.dumps(tbl.headers, ensure_ascii=False),
                    tbl.units_currency,
                    json.dumps(tbl.scopes),
                    json.dumps(tbl.years),
                    tbl.footnotes,
                    md,
                ),
            )
            for r in tbl.rows:
                row_label, lin, tbl_ctx = linearize_table_row(tbl, r)
                cur = self.conn.execute(
                    """
                    INSERT INTO structured_table_rows(
                        table_id, doc_id, unit_id, row_idx, page,
                        char_start, char_end, row_label, cells_json, linearized
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(tbl.table_id),
                        tbl.doc_id,
                        int(tbl.unit_id),
                        int(r.row_idx),
                        int(r.page),
                        int(r.char_start),
                        int(r.char_end),
                        row_label,
                        json.dumps(r.cells, ensure_ascii=False),
                        lin,
                    ),
                )
                rid = int(cur.lastrowid or 0)
                self.conn.execute(
                    """
                    INSERT INTO structured_table_rows_fts(
                        rowid, linearized, row_label, table_context
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (rid, lin, row_label, tbl_ctx),
                )

    def search_table_rows(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        years: Sequence[str] = (),
        scopes: Sequence[str] = (),
        top_k: int = 40,
    ) -> list[dict[str, Any]]:
        """Search contextualized table rows with explicit year & scope disambiguation."""
        q_clean = clean_text_fast(query)
        tokens: list[str] = []
        seen: set[str] = set()
        for c in extract_codes(q_clean):
            for v in (c, canonicalize_code(c)):
                if v and v.lower() not in seen:
                    seen.add(v.lower())
                    tokens.append(v)
        for t in tokenize_terms(q_clean):
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                tokens.append(t)
        if not tokens:
            return []

        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:36])
        where = ["structured_table_rows_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if doc_ids:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"r.doc_id IN ({ph})")
            params.extend(doc_ids)

        sql = f"""
            SELECT r.row_id, r.table_id, r.doc_id, r.unit_id, r.page,
                   r.char_start, r.char_end, r.row_label, r.linearized,
                   t.title, t.headers_json, t.units_currency, t.scopes_json,
                   t.years_json, t.footnotes,
                   -bm25(structured_table_rows_fts, 1.5, 2.2, 1.3) AS base_score
            FROM structured_table_rows_fts
            JOIN structured_table_rows r ON r.row_id = structured_table_rows_fts.rowid
            JOIN structured_tables t ON t.table_id = r.table_id
            WHERE {" AND ".join(where)}
            ORDER BY base_score DESC
            LIMIT ?
        """
        params.append(int(top_k * 2))
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []

        want_years = set(years)
        want_scopes = set(scopes)
        # Disambiguation penalty for conflicting scopes (e.g. statutory vs consolidated)
        results: list[dict[str, Any]] = []
        for r in rows:
            sc = float(r["base_score"])
            t_years = set(json.loads(r["years_json"] or "[]"))
            t_scopes = set(json.loads(r["scopes_json"] or "[]"))
            if want_years:
                hit_y = len(want_years & t_years)
                sc += 1.5 * hit_y
            if want_scopes:
                hit_s = len(want_scopes & t_scopes)
                sc += 2.5 * hit_s
                if (
                    "statutory" in want_scopes
                    and "consolidated" in t_scopes
                    and "statutory" not in t_scopes
                ):
                    sc -= 2.0
                if (
                    "consolidated" in want_scopes
                    and "statutory" in t_scopes
                    and "consolidated" not in t_scopes
                ):
                    sc -= 2.0
            results.append(
                {
                    "row_id": int(r["row_id"]),
                    "table_id": int(r["table_id"]),
                    "doc_id": str(r["doc_id"]),
                    "unit_id": int(r["unit_id"]),
                    "page": int(r["page"]),
                    "char_start": int(r["char_start"]),
                    "char_end": int(r["char_end"]),
                    "row_label": str(r["row_label"]),
                    "linearized": str(r["linearized"]),
                    "table_title": str(r["title"]),
                    "units_currency": str(r["units_currency"]),
                    "footnotes": str(r["footnotes"]),
                    "score": sc,
                }
            )
        results.sort(key=lambda x: -x["score"])
        return results[: int(top_k)]

    def get_table_for_unit(self, unit_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM structured_tables WHERE unit_id = ? LIMIT 1", (int(unit_id),)
        ).fetchone()
        return dict(row) if row is not None else None
