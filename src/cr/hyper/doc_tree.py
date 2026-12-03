"""Hierarchical Document Tree (``PageIndex``-style) and cross-reference resolver.

Builds a structured section tree per document (Root -> Chapters -> Subsections)
combining PDF TOC bookmarks, layout heading blocks, and numbered/typographic heading
heuristics. Every tree node stores exact char/page bounds, scope/year/code metadata,
a compact extractive summary, and resolved intra-document cross-references
(``Nota 14``, ``Section 18.3``, ``vedi pag. 2-59``, ``Rif. 10``).
"""

from __future__ import annotations

import bisect
import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from cr.hyper.text_clean import (
    PAGE_MARKER_RE,
    CrossRef,
    clean_text_fast,
    extract_codes,
    extract_cross_refs,
    extract_entities,
    extract_years,
    tokenize_terms,
)

_TREE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tree_nodes (
    node_id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    parent_id INTEGER,
    level INTEGER NOT NULL,
    section_num TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    section_path TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    years_json TEXT NOT NULL DEFAULT '[]',
    scopes_json TEXT NOT NULL DEFAULT '[]',
    codes_json TEXT NOT NULL DEFAULT '[]',
    entities_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_tree_doc ON tree_nodes(doc_id, char_start, char_end);
CREATE INDEX IF NOT EXISTS idx_tree_doc_page ON tree_nodes(doc_id, page_start, page_end);

CREATE VIRTUAL TABLE IF NOT EXISTS tree_nodes_fts USING fts5(
    title,
    section_path,
    summary,
    meta_tokens,
    content='tree_nodes',
    content_rowid='node_id',
    tokenize="unicode61 tokenchars '-_#./'"
);

CREATE TABLE IF NOT EXISTS tree_xrefs (
    xref_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    src_unit_id INTEGER NOT NULL,
    ref_kind TEXT NOT NULL,
    target_key TEXT NOT NULL,
    target_node_id INTEGER,
    target_page INTEGER,
    raw_match TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_xref_src ON tree_xrefs(src_unit_id);
CREATE INDEX IF NOT EXISTS idx_xref_doc ON tree_xrefs(doc_id, ref_kind, target_key);
"""

_SEC_NUM_RE = re.compile(
    r"^(?:(?:section|sec\.?|chapter|cap\.?|capitolo|art\.?|articolo|nota|note|allegato|appendix)\s+)?"
    r"(\d+(?:\.\d+){0,3}|[A-Z](?:\.\d+){1,2})\b",
    re.IGNORECASE,
)

_SCOPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("consolidated", re.compile(r"\b(?:consolidated|consolidat[oaie])\b", re.IGNORECASE)),
    (
        "statutory",
        re.compile(r"\b(?:statutory|separate|separat[oaie]|d'esercizio)\b", re.IGNORECASE),
    ),
    ("parent", re.compile(r"\b(?:parent\s+company|capogruppo|holding)\b", re.IGNORECASE)),
    ("scope1", re.compile(r"\bscope\s*1\b", re.IGNORECASE)),
    ("scope2", re.compile(r"\bscope\s*2\b", re.IGNORECASE)),
    ("scope3", re.compile(r"\bscope\s*3\b", re.IGNORECASE)),
    ("restated", re.compile(r"\b(?:restated|riespost[oaie]|rideterminat[oaie])\b", re.IGNORECASE)),
    (
        "guidance",
        re.compile(
            r"\b(?:guidance|outlook|target|piano\s+strategico|strategic\s+plan)\b", re.IGNORECASE
        ),
    ),
]


@dataclass
class TreeNode:
    node_id: int
    doc_id: str
    parent_id: int | None
    level: int
    section_num: str
    title: str
    section_path: str
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    summary: str = ""
    years: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)


def detect_scopes(text: str) -> list[str]:
    return [name for name, pat in _SCOPE_PATTERNS if pat.search(text)]


def infer_heading_level(title: str, explicit_level: int | None = None) -> tuple[int, str]:
    """Infer hierarchical heading level (1..4) and optional section number."""
    clean = " ".join(PAGE_MARKER_RE.sub(" ", title).split()).strip()
    m = _SEC_NUM_RE.match(clean)
    sec_num = m.group(1) if m else ""
    if explicit_level is not None and explicit_level >= 1:
        return (min(4, int(explicit_level)), sec_num)
    if sec_num:
        depth = sec_num.count(".") + 1
        return (min(4, max(1, depth)), sec_num)
    if clean.isupper() and len(clean) <= 90:
        return (1, "")
    return (2, "")


def _build_extractive_summary(text: str, *, max_chars: int = 360) -> str:
    clean = " ".join(PAGE_MARKER_RE.sub(" ", clean_text_fast(text)).split())
    if len(clean) <= max_chars:
        return clean
    cut = clean.rfind(". ", 0, max_chars)
    if cut > max_chars // 2:
        return clean[: cut + 1]
    cut = clean.rfind(" ", 0, max_chars)
    return clean[: cut if cut > max_chars // 2 else max_chars]


def _page_starts_from_text(raw_text: str) -> list[tuple[int, int]]:
    """Return sorted ``[(char_pos, page_idx_0based)]`` from ``[[page N]]`` / ``[[pagina N]]``."""
    out: list[tuple[int, int]] = []
    for m in PAGE_MARKER_RE.finditer(raw_text):
        # Extract integer; handle both 0-based and 1-based markers gracefully
        p_num = int(m.group(1))
        out.append((m.start(), p_num))
    if not out:
        return [(0, 0)]
    # Normalize 1-based markers (if min marker == 1, shift to 0-based)
    min_p = min(p for _, p in out)
    if min_p == 1:
        out = [(pos, p - 1) for pos, p in out]
    return out


def page_for_char(page_starts: Sequence[tuple[int, int]], char_pos: int) -> int:
    if not page_starts:
        return 0
    positions = [p[0] for p in page_starts]
    idx = bisect.bisect_right(positions, max(0, int(char_pos))) - 1
    if idx < 0:
        return page_starts[0][1]
    return page_starts[idx][1]


def build_document_tree(
    doc_id: str,
    raw_text: str,
    *,
    title: str = "",
    headings: Sequence[tuple[int, int, str, int | None]] = (),
    pdf_toc: Sequence[tuple[int, str, int]] = (),
    page_starts: Sequence[tuple[int, int]] | None = None,
    start_node_id: int = 1,
) -> list[TreeNode]:
    """Construct a complete hierarchical ``TreeNode`` list for one document.

    Parameters
    ----------
    headings:
        Sequence of ``(char_start, char_end, heading_text, optional_level)``.
    pdf_toc:
        Optional PyMuPDF ``doc.get_toc()`` triples ``(level, title, page_1based)``.
    """
    n_chars = len(raw_text)
    p_starts = list(page_starts) if page_starts is not None else _page_starts_from_text(raw_text)
    max_page = max((p for _, p in p_starts), default=0)
    page_to_char: dict[int, int] = {}
    for cpos, pg in p_starts:
        page_to_char.setdefault(pg, cpos)

    # Merge explicit headings and PDF TOC anchors cleanly
    candidates: list[tuple[int, int, str]] = []
    seen_anchors: set[tuple[int, str]] = set()

    for cs, _ce, htxt, lvl in headings:
        clean_h = " ".join(PAGE_MARKER_RE.sub(" ", clean_text_fast(htxt)).split()).strip()
        if len(clean_h) < 3 or len(clean_h) > 150:
            continue
        inf_lvl, _ = infer_heading_level(clean_h, lvl)
        key = (cs // 40, clean_h.lower()[:40])
        if key not in seen_anchors:
            seen_anchors.add(key)
            candidates.append((max(0, min(n_chars, int(cs))), inf_lvl, clean_h))

    for toc_lvl, toc_title, toc_page_1 in pdf_toc:
        clean_h = " ".join(clean_text_fast(str(toc_title)).split()).strip()
        if len(clean_h) < 2 or len(clean_h) > 150:
            continue
        pg0 = max(0, int(toc_page_1) - 1)
        cpos = page_to_char.get(pg0, 0)
        # Try to refine exact char position inside that page
        next_cpos = page_to_char.get(pg0 + 1, n_chars)
        needle = clean_h[:28].lower()
        found = raw_text.lower().find(needle, cpos, min(n_chars, next_cpos + 200))
        if found >= 0:
            cpos = found
        key = (cpos // 40, clean_h.lower()[:40])
        if key not in seen_anchors:
            seen_anchors.add(key)
            candidates.append((cpos, max(1, min(4, int(toc_lvl))), clean_h))

    # Fallback: lightweight numbered/markdown/uppercase heading scan if almost no headings
    if len(candidates) < 2:
        cursor = 0
        for line in raw_text.splitlines(keepends=True):
            s = line.strip()
            if 4 <= len(s) <= 110 and not s.startswith("[["):
                md_m = re.match(r"^(#{1,4})\s+(.+)$", s)
                if md_m:
                    candidates.append((cursor, len(md_m.group(1)), md_m.group(2).strip()))
                elif (
                    not s.endswith((".", ",", ";"))
                    and len(s.split()) <= 12
                    and (
                        _SEC_NUM_RE.match(s)
                        or (any(c.isalpha() for c in s) and s.isupper() and len(s) >= 5)
                    )
                ):
                    inf_lvl, _ = infer_heading_level(s)
                    candidates.append((cursor, inf_lvl, s))
            cursor += len(line)

    candidates.sort(key=lambda x: (x[0], x[1]))

    # Deduplicate near-identical consecutive positions
    deduped: list[tuple[int, int, str]] = []
    for cs, lvl, htxt in candidates:
        if (
            deduped
            and abs(cs - deduped[-1][0]) < 15
            and htxt.lower()[:25] == deduped[-1][2].lower()[:25]
        ):
            continue
        deduped.append((cs, lvl, htxt))

    doc_title = title.strip() or (deduped[0][2] if deduped else doc_id)
    root_id = int(start_node_id)
    root_body = raw_text[: min(n_chars, 3000)]
    root = TreeNode(
        node_id=root_id,
        doc_id=doc_id,
        parent_id=None,
        level=0,
        section_num="",
        title=doc_title[:140],
        section_path=doc_title[:140],
        char_start=0,
        char_end=n_chars,
        page_start=0,
        page_end=max_page,
        summary=_build_extractive_summary(root_body),
        years=extract_years(root_body)[:8],
        scopes=detect_scopes(root_body),
        codes=extract_codes(root_body)[:12],
        entities=extract_entities(root_body, max_entities=12),
    )

    nodes: list[TreeNode] = [root]
    # Stack of active ancestor nodes: [(level, node)]
    stack: list[tuple[int, TreeNode]] = [(0, root)]
    next_id = root_id + 1

    for idx, (cs, lvl, htxt) in enumerate(deduped):
        # Determine char_end: starts at next heading of same-or-higher level, or end of doc
        ce = n_chars
        for j in range(idx + 1, len(deduped)):
            if deduped[j][1] <= lvl:
                ce = deduped[j][0]
                break
        if ce <= cs:
            ce = min(n_chars, cs + 400)

        while len(stack) > 1 and stack[-1][0] >= lvl:
            stack.pop()
        parent = stack[-1][1]
        _, sec_num = infer_heading_level(htxt, lvl)
        path_parts = (
            [parent.section_path, htxt[:90]] if parent.level > 0 else [doc_title[:70], htxt[:90]]
        )
        sec_path = " > ".join(p for p in path_parts if p)

        # Sample section content for metadata without huge memory copies
        sample_txt = raw_text[cs : min(ce, cs + 4000)]
        p_s = page_for_char(p_starts, cs)
        p_e = page_for_char(p_starts, max(cs, ce - 1))

        node = TreeNode(
            node_id=next_id,
            doc_id=doc_id,
            parent_id=parent.node_id,
            level=lvl,
            section_num=sec_num,
            title=htxt[:140],
            section_path=sec_path[:280],
            char_start=cs,
            char_end=ce,
            page_start=p_s,
            page_end=max(p_s, p_e),
            summary=_build_extractive_summary(sample_txt),
            years=extract_years(sample_txt)[:8],
            scopes=detect_scopes(sample_txt),
            codes=extract_codes(sample_txt)[:12],
            entities=extract_entities(sample_txt, max_entities=12),
        )
        nodes.append(node)
        stack.append((lvl, node))
        next_id += 1

    return nodes


class DocumentTreeStore:
    """SQLite-backed ``PageIndex`` Document Tree & Cross-Reference Router."""

    def __init__(self, conn: sqlite3.Connection, *, read_only: bool = False) -> None:
        self.conn = conn
        if not read_only:
            self.conn.executescript(_TREE_SCHEMA_SQL)

    def next_node_id(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(node_id), 0) FROM tree_nodes").fetchone()
        return int(row[0]) + 1

    def add_nodes(self, nodes: Sequence[TreeNode]) -> None:
        if not nodes:
            return
        rows = []
        fts_rows = []
        for n in nodes:
            meta_tokens = " ".join([*n.years, *n.scopes, *n.codes, *n.entities, n.section_num])
            rows.append(
                (
                    int(n.node_id),
                    n.doc_id,
                    int(n.parent_id) if n.parent_id is not None else None,
                    int(n.level),
                    n.section_num,
                    n.title,
                    n.section_path,
                    int(n.char_start),
                    int(n.char_end),
                    int(n.page_start),
                    int(n.page_end),
                    n.summary,
                    json.dumps(n.years),
                    json.dumps(n.scopes),
                    json.dumps(n.codes),
                    json.dumps(n.entities, ensure_ascii=False),
                )
            )
            fts_rows.append((int(n.node_id), n.title, n.section_path, n.summary, meta_tokens))

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO tree_nodes(
                node_id, doc_id, parent_id, level, section_num, title, section_path,
                char_start, char_end, page_start, page_end, summary,
                years_json, scopes_json, codes_json, entities_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO tree_nodes_fts(rowid, title, section_path, summary, meta_tokens)
            VALUES (?, ?, ?, ?, ?)
            """,
            fts_rows,
        )

    def register_unit_cross_refs(
        self,
        doc_id: str,
        unit_id: int,
        clean_text: str,
        doc_nodes: Sequence[TreeNode],
        *,
        n_pages: int = 0,
    ) -> list[tuple[int, int | None, int | None]]:
        """Extract and resolve explicit cross-references from a unit into ``tree_xrefs``.

        Returns list of ``(src_unit_id, target_node_id, target_page)`` for graph edge creation.
        """
        xrefs = extract_cross_refs(clean_text)
        if not xrefs:
            return []

        resolved: list[tuple[int, int | None, int | None]] = []
        rows = []
        for xr in xrefs:
            tgt_node, tgt_page = self._resolve_in_doc(xr, doc_nodes, n_pages=n_pages)
            if tgt_node is None and tgt_page is None:
                continue
            rows.append(
                (
                    doc_id,
                    int(unit_id),
                    xr.ref_kind,
                    xr.target.lower(),
                    tgt_node,
                    tgt_page,
                    xr.raw_match,
                )
            )
            resolved.append((int(unit_id), tgt_node, tgt_page))

        if rows:
            self.conn.executemany(
                """
                INSERT INTO tree_xrefs(
                    doc_id, src_unit_id, ref_kind, target_key,
                    target_node_id, target_page, raw_match
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return resolved

    @staticmethod
    def _resolve_in_doc(
        xr: CrossRef, doc_nodes: Sequence[TreeNode], *, n_pages: int = 0
    ) -> tuple[int | None, int | None]:
        key = xr.target.strip().lower()
        if xr.ref_kind == "page":
            # Support plain page "142" or chapter-page "2-59" (keep trailing/plain page hint)
            if key.isdigit():
                pg = int(key) - 1  # human page numbers are usually 1-based
                if 0 <= pg < max(1, n_pages or 10000):
                    return (None, pg)
            return (None, None)

        if xr.ref_kind in ("section", "note"):
            for n in doc_nodes:
                if n.level == 0:
                    continue
                if n.section_num and n.section_num.lower() == key:
                    return (n.node_id, n.page_start)
                tl = n.title.lower()
                if (
                    xr.ref_kind == "note"
                    and re.search(rf"\b(?:nota|note|rif\.?)\s*{re.escape(key)}\b", tl)
                ) or (
                    xr.ref_kind == "section" and re.search(rf"^{re.escape(key)}(?:\s|[.:-])", tl)
                ):
                    return (n.node_id, n.page_start)
            return (None, None)

        # Table or figure reference: match heading/title mentioning it
        for n in doc_nodes:
            if n.level == 0:
                continue
            if re.search(
                rf"\b(?:tab|table|tabella|fig|figure|figura|grafico)\S*\s*{re.escape(key)}\b",
                n.title.lower(),
            ):
                return (n.node_id, n.page_start)
        return (None, None)

    def active_section_path(self, doc_id: str, char_pos: int) -> str:
        row = self.conn.execute(
            """
            SELECT section_path FROM tree_nodes
            WHERE doc_id = ? AND char_start <= ? AND char_end > ?
            ORDER BY level DESC, (char_end - char_start) ASC
            LIMIT 1
            """,
            (doc_id, int(char_pos), int(char_pos)),
        ).fetchone()
        return str(row["section_path"]) if row is not None else ""

    def route_sections(
        self,
        query: str,
        *,
        doc_ids: Sequence[str] | None = None,
        years: Sequence[str] = (),
        scopes: Sequence[str] = (),
        top_k: int = 24,
    ) -> list[dict[str, Any]]:
        """Hierarchical ``PageIndex`` section routing via FTS5 + year/scope metadata boost."""
        toks = list(dict.fromkeys(t for t in tokenize_terms(clean_text_fast(query)) if len(t) >= 2))
        if not toks:
            return []
        fts_expr = " OR ".join(f'"{t}"' for t in toks[:32])
        where = ["tree_nodes_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if doc_ids:
            ph = ",".join("?" for _ in doc_ids)
            where.append(f"n.doc_id IN ({ph})")
            params.extend(doc_ids)

        sql = f"""
            SELECT n.*, -bm25(tree_nodes_fts, 2.5, 2.0, 1.0, 1.8) AS base_score
            FROM tree_nodes_fts
            JOIN tree_nodes n ON n.node_id = tree_nodes_fts.rowid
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
        scored: list[dict[str, Any]] = []
        for r in rows:
            sc = float(r["base_score"])
            n_years = set(json.loads(r["years_json"] or "[]"))
            n_scopes = set(json.loads(r["scopes_json"] or "[]"))
            if want_years and (want_years & n_years):
                sc += 1.5 * len(want_years & n_years)
            if want_scopes and (want_scopes & n_scopes):
                sc += 2.0 * len(want_scopes & n_scopes)
            # Slight preference for focused subsections over giant document root
            if int(r["level"]) > 0:
                sc += 0.6
            scored.append(
                {
                    "node_id": int(r["node_id"]),
                    "doc_id": str(r["doc_id"]),
                    "level": int(r["level"]),
                    "title": str(r["title"]),
                    "section_path": str(r["section_path"]),
                    "char_start": int(r["char_start"]),
                    "char_end": int(r["char_end"]),
                    "page_start": int(r["page_start"]),
                    "page_end": int(r["page_end"]),
                    "score": sc,
                }
            )
        scored.sort(key=lambda x: -x["score"])
        return scored[: int(top_k)]

    def get_unit_cross_refs(self, unit_ids: Sequence[int]) -> list[dict[str, Any]]:
        """Return resolved cross-reference jump targets for a set of units."""
        if not unit_ids:
            return []
        ph = ",".join("?" for _ in unit_ids)
        rows = self.conn.execute(
            f"""
            SELECT x.doc_id, x.src_unit_id, x.ref_kind, x.target_key,
                   x.target_node_id, x.target_page, x.raw_match,
                   n.char_start, n.char_end, n.page_start, n.page_end, n.section_path
            FROM tree_xrefs x
            LEFT JOIN tree_nodes n ON n.node_id = x.target_node_id
            WHERE x.src_unit_id IN ({ph})
            """,
            [int(u) for u in unit_ids],
        ).fetchall()
        return [dict(r) for r in rows]
