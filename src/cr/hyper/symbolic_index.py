"""Exact Symbolic / Code / Acronym / DCI Engine backed by SQLite FTS5.

Implements the exact-precision retrieval channel motivated by:
  - Weller et al. (LIMIT, arXiv:2508.21038): exact combinatorial/code/entity matching
    cannot be reliably captured by fixed-dimension dense embeddings alone.
  - Direct Corpus Interaction (DCI / GrepSeek): exact symbolic search, regex grep,
    canonicalized code postings, corpus-mined acronym expansion, and lossless window reads.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cr.hyper.text_clean import (
    canonicalize_code,
    clean_text_fast,
    extract_acronyms,
    extract_codes,
    is_exception_or_footnote,
    tokenize_terms,
)
from cr.hyper.types import CanonicalUnit, UnitKind

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    lang TEXT NOT NULL DEFAULT 'en',
    issuer TEXT NOT NULL DEFAULT '',
    doc_type TEXT NOT NULL DEFAULT '',
    n_pages INTEGER NOT NULL DEFAULT 0,
    n_tokens INTEGER NOT NULL DEFAULT 0,
    pdf_path TEXT NOT NULL DEFAULT '',
    raw_text TEXT NOT NULL DEFAULT '',
    clean_text TEXT NOT NULL DEFAULT '',
    cover_excerpt TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS units (
    unit_id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    bbox_json TEXT,
    section_path TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    clean_text TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    n_tokens INTEGER NOT NULL DEFAULT 0,
    is_exception INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_units_doc_char ON units(doc_id, char_start, char_end);
CREATE INDEX IF NOT EXISTS idx_units_doc_page ON units(doc_id, page_start, page_end);
CREATE INDEX IF NOT EXISTS idx_units_doc_kind ON units(doc_id, kind);

CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
    clean_text,
    section_path,
    title,
    codes_str,
    content='units',
    content_rowid='unit_id',
    tokenize="unicode61 tokenchars '-_#./'"
);

CREATE TABLE IF NOT EXISTS code_postings (
    canonical_code TEXT NOT NULL,
    raw_code TEXT NOT NULL,
    unit_id INTEGER NOT NULL,
    doc_id TEXT NOT NULL,
    PRIMARY KEY (canonical_code, unit_id)
);
CREATE INDEX IF NOT EXISTS idx_code_postings_code ON code_postings(canonical_code);
CREATE INDEX IF NOT EXISTS idx_code_postings_doc ON code_postings(doc_id);

CREATE TABLE IF NOT EXISTS acronym_aliases (
    acronym TEXT NOT NULL,
    expansion TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (acronym, expansion, doc_id)
);
CREATE INDEX IF NOT EXISTS idx_acronym_acr ON acronym_aliases(acronym);
CREATE INDEX IF NOT EXISTS idx_acronym_exp ON acronym_aliases(expansion);
"""


def _fts_escape_token(tok: str) -> str:
    cleaned = tok.replace('"', "").strip()
    return f'"{cleaned}"' if cleaned else ""


class SymbolicStore:
    """Unified SQLite store for canonical units, FTS5 search, exact codes, aliases, and DCI."""

    def __init__(self, db_path: Path | str, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = bool(read_only)
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(_SCHEMA_SQL)
            self.conn.commit()
        else:
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()

    # ------------------------------------------------------------------
    # Write / Compile API
    # ------------------------------------------------------------------

    def add_document(
        self,
        *,
        doc_id: str,
        title: str,
        lang: str,
        issuer: str,
        doc_type: str,
        n_pages: int,
        n_tokens: int,
        pdf_path: str,
        raw_text: str,
        clean_text: str,
        cover_excerpt: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO documents(
                doc_id, title, lang, issuer, doc_type, n_pages, n_tokens,
                pdf_path, raw_text, clean_text, cover_excerpt, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                title,
                lang,
                issuer,
                doc_type,
                int(n_pages),
                int(n_tokens),
                pdf_path,
                raw_text,
                clean_text,
                cover_excerpt,
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )

    def add_units_batch(self, units: Sequence[CanonicalUnit]) -> None:
        """Bulk-insert canonical units, FTS5 entries, and exact code postings."""
        unit_rows = []
        fts_rows = []
        code_rows: list[tuple[str, str, int, str]] = []

        for u in units:
            codes = extract_codes(u.clean_text)
            acrs = extract_acronyms(u.clean_text)
            # Store canonicalized codes in FTS so both "A02B-0323" and "a02b0323" match
            codes_str = " ".join(
                dict.fromkeys([*codes, *(canonicalize_code(c) for c in codes), *acrs])
            )
            bbox_json = json.dumps(list(u.bbox)) if u.bbox is not None else None
            is_exc = 1 if (u.kind == "footnote" or is_exception_or_footnote(u.clean_text)) else 0
            unit_rows.append(
                (
                    int(u.unit_id),
                    u.doc_id,
                    u.kind,
                    int(u.char_start),
                    int(u.char_end),
                    int(u.page_start),
                    int(u.page_end),
                    bbox_json,
                    u.section_path,
                    u.title,
                    u.clean_text,
                    u.raw_text,
                    int(u.n_tokens),
                    is_exc,
                    json.dumps(u.metadata, ensure_ascii=False),
                )
            )
            fts_rows.append((int(u.unit_id), u.clean_text, u.section_path, u.title, codes_str))
            for raw_c in codes:
                cc = canonicalize_code(raw_c)
                if cc:
                    code_rows.append((cc, raw_c, int(u.unit_id), u.doc_id))
            # Also index high-specificity acronyms/registers in code_postings under `acr:<lower>`
            for acr in acrs:
                code_rows.append((f"acr:{acr.lower()}", acr, int(u.unit_id), u.doc_id))

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO units(
                unit_id, doc_id, kind, char_start, char_end, page_start, page_end,
                bbox_json, section_path, title, clean_text, raw_text, n_tokens,
                is_exception, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            unit_rows,
        )
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO units_fts(rowid, clean_text, section_path, title, codes_str)
            VALUES (?, ?, ?, ?, ?)
            """,
            fts_rows,
        )
        if code_rows:
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO code_postings(canonical_code, raw_code, unit_id, doc_id)
                VALUES (?, ?, ?, ?)
                """,
                code_rows,
            )

    def add_acronym_aliases(self, doc_id: str, aliases: dict[str, list[str]]) -> None:
        rows: list[tuple[str, str, str]] = []
        for acr, exps in aliases.items():
            for exp in exps:
                rows.append((acr.upper(), exp, doc_id))
        if rows:
            self.conn.executemany(
                """
                INSERT INTO acronym_aliases(acronym, expansion, doc_id, count)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(acronym, expansion, doc_id) DO UPDATE SET count = count + 1
                """,
                rows,
            )

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------------
    # Read / Query / DCI Primitives
    # ------------------------------------------------------------------

    def get_unit(self, unit_id: int) -> CanonicalUnit | None:
        row = self.conn.execute("SELECT * FROM units WHERE unit_id = ?", (int(unit_id),)).fetchone()
        return self._row_to_unit(row) if row is not None else None

    def get_units(self, unit_ids: Sequence[int]) -> dict[int, CanonicalUnit]:
        if not unit_ids:
            return {}
        uniq = list(dict.fromkeys(int(u) for u in unit_ids))
        out: dict[int, CanonicalUnit] = {}
        # Chunk for SQLite variable limits
        for s in range(0, len(uniq), 500):
            chunk = uniq[s : s + 500]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT * FROM units WHERE unit_id IN ({ph})", chunk
            ).fetchall()
            for r in rows:
                u = self._row_to_unit(r)
                out[u.unit_id] = u
        return out

    def get_document_meta(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            """
            SELECT doc_id, title, lang, issuer, doc_type, n_pages, n_tokens,
                   pdf_path, cover_excerpt, metadata_json
            FROM documents WHERE doc_id = ?
            """,
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT doc_id, title, lang, issuer, doc_type, n_pages, n_tokens,
                   pdf_path, cover_excerpt
            FROM documents ORDER BY doc_id
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def expand_acronyms(
        self, acronyms: Sequence[str], *, doc_ids: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        """Resolve acronyms to corpus-grounded expansions (prefers scoped docs if given)."""
        out: dict[str, list[str]] = {}
        for acr in acronyms:
            key = acr.strip().upper()
            if not key:
                continue
            if doc_ids:
                ph = ",".join("?" for _ in doc_ids)
                rows = self.conn.execute(
                    f"""
                    SELECT expansion, SUM(count) AS c
                    FROM acronym_aliases
                    WHERE acronym = ? AND doc_id IN ({ph})
                    GROUP BY expansion ORDER BY c DESC LIMIT 4
                    """,
                    [key, *doc_ids],
                ).fetchall()
            else:
                rows = []
            if not rows:
                rows = self.conn.execute(
                    """
                    SELECT expansion, SUM(count) AS c
                    FROM acronym_aliases
                    WHERE acronym = ?
                    GROUP BY expansion ORDER BY c DESC LIMIT 4
                    """,
                    (key,),
                ).fetchall()
            if rows:
                out[key] = [str(r["expansion"]) for r in rows]
        return out

    def reverse_lookup_acronym(self, phrase: str) -> list[str]:
        """Find acronyms whose corpus expansion matches ``phrase``."""
        cleaned = " ".join(phrase.strip().split())
        if len(cleaned) < 4:
            return []
        rows = self.conn.execute(
            """
            SELECT acronym, SUM(count) AS c
            FROM acronym_aliases
            WHERE LOWER(expansion) LIKE ?
            GROUP BY acronym ORDER BY c DESC LIMIT 5
            """,
            (f"%{cleaned.lower()}%",),
        ).fetchall()
        return [str(r["acronym"]) for r in rows]

    def search_exact_codes(
        self,
        codes: Sequence[str],
        *,
        acronyms: Sequence[str] = (),
        doc_ids: Sequence[str] | None = None,
        top_k: int = 80,
    ) -> list[tuple[int, float, list[str]]]:
        """Exact & canonicalized code/register posting lookup weighted by inverse unit frequency."""
        keys: list[tuple[str, float, str]] = []
        seen: set[str] = set()
        for c in codes:
            cc = canonicalize_code(c)
            if cc and cc not in seen:
                seen.add(cc)
                keys.append((cc, 3.0, c))
                # Also allow prefix match on long part numbers (e.g. A02B-0323-J802#35 -> a02b0323)
                if len(cc) >= 10:
                    pref = cc[:8]
                    if pref not in seen:
                        seen.add(pref)
                        keys.append((pref, 0.9, c))
        for acr in acronyms:
            ak = f"acr:{acr.lower()}"
            if ak not in seen:
                seen.add(ak)
                keys.append((ak, 1.35, acr))

        if not keys:
            return []

        n_units = getattr(self, "_n_units_cache", 0)
        if n_units <= 0:
            n_units = max(1, int(self.conn.execute("SELECT COUNT(*) FROM units").fetchone()[0]))
            self._n_units_cache = n_units
        scores: dict[int, float] = {}
        matched_map: dict[int, list[str]] = {}
        doc_filter = set(doc_ids) if doc_ids else None

        for key, base_w, label in keys:
            if key.startswith("acr:") or len(key) < 8:
                rows = self.conn.execute(
                    "SELECT unit_id, doc_id FROM code_postings WHERE canonical_code = ?",
                    (key,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT unit_id, doc_id FROM code_postings WHERE canonical_code = ? "
                    "OR canonical_code LIKE ?",
                    (key, f"{key}%"),
                ).fetchall()
            if not rows:
                continue
            df = len(rows)
            idf = math.log(1.0 + n_units / (df + 0.5))
            w = base_w * idf
            for r in rows:
                if doc_filter is not None and r["doc_id"] not in doc_filter:
                    continue
                uid = int(r["unit_id"])
                scores[uid] = scores.get(uid, 0.0) + w
                lst = matched_map.setdefault(uid, [])
                if label not in lst:
                    lst.append(label)

        ranked = sorted(scores.items(), key=lambda x: -x[1])[: int(top_k)]
        return [(uid, sc, matched_map[uid]) for uid, sc in ranked]

    def search_fts(
        self,
        query: str,
        *,
        extra_terms: Sequence[str] = (),
        doc_ids: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        top_k: int = 64,
    ) -> list[tuple[int, float]]:
        """BM25-ranked SQLite FTS5 search over cleaned text, section paths, titles, and codes."""
        q_clean = clean_text_fast(query)
        raw_tokens = tokenize_terms(q_clean)
        codes = extract_codes(q_clean)
        # Keep informative terms (>=2 chars, deduped)
        tokens: list[str] = []
        seen: set[str] = set()
        for c in codes:
            for variant in (c, canonicalize_code(c)):
                v = variant.lower()
                if v and v not in seen:
                    seen.add(v)
                    tokens.append(variant)
        for t in raw_tokens:
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                tokens.append(t)
        for et in extra_terms:
            for t in tokenize_terms(et):
                if len(t) >= 3 and t not in seen:
                    seen.add(t)
                    tokens.append(t)
        if not tokens:
            return []

        fts_expr = " OR ".join(_fts_escape_token(t) for t in tokens[:40] if _fts_escape_token(t))
        if not fts_expr:
            return []

        where_parts = ["units_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if doc_ids:
            ph = ",".join("?" for _ in doc_ids)
            where_parts.append(f"u.doc_id IN ({ph})")
            params.extend(doc_ids)
        if kinds:
            ph = ",".join("?" for _ in kinds)
            where_parts.append(f"u.kind IN ({ph})")
            params.extend(kinds)

        sql = f"""
            SELECT u.unit_id, -bm25(units_fts, 1.0, 1.8, 2.0, 2.5) AS score
            FROM units_fts
            JOIN units u ON u.unit_id = units_fts.rowid
            WHERE {" AND ".join(where_parts)}
            ORDER BY score DESC
            LIMIT ?
        """
        params.append(int(top_k))
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(int(r["unit_id"]), float(r["score"])) for r in rows]

    def grep_regex(
        self,
        pattern: str,
        *,
        doc_ids: Sequence[str] | None = None,
        ignore_case: bool = True,
        max_hits: int = 30,
        pad_chars: int = 240,
    ) -> list[dict[str, Any]]:
        """Direct Corpus Interaction (DCI) exact regex grep returning matched units & snippets."""
        flags = re.IGNORECASE if ignore_case else 0
        try:
            rx = re.compile(pattern, flags)
        except re.error:
            rx = re.compile(re.escape(pattern), flags)

        if doc_ids:
            ph = ",".join("?" for _ in doc_ids)
            docs = self.conn.execute(
                f"SELECT doc_id, raw_text FROM documents WHERE doc_id IN ({ph})",
                list(doc_ids),
            ).fetchall()
        else:
            docs = self.conn.execute("SELECT doc_id, raw_text FROM documents").fetchall()

        hits: list[dict[str, Any]] = []
        for drow in docs:
            did = str(drow["doc_id"])
            raw = str(drow["raw_text"])
            for m in rx.finditer(raw):
                cs, ce = m.start(), m.end()
                u_row = self.conn.execute(
                    """
                    SELECT unit_id, page_start, char_start, char_end
                    FROM units
                    WHERE doc_id = ? AND char_start >= 0 AND char_start <= ? AND char_end >= ?
                    ORDER BY (char_end - char_start) ASC
                    LIMIT 1
                    """,
                    (did, ce, cs),
                ).fetchone()
                lo = max(0, cs - pad_chars)
                hi = min(len(raw), ce + pad_chars)
                hits.append(
                    {
                        "doc_id": did,
                        "unit_id": int(u_row["unit_id"]) if u_row is not None else -1,
                        "page": int(u_row["page_start"]) if u_row is not None else 0,
                        "char_start": cs,
                        "char_end": ce,
                        "match": m.group(0),
                        "snippet": raw[lo:hi],
                    }
                )
                if len(hits) >= max_hits:
                    return hits
        return hits

    def read_window(
        self, doc_id: str, char_start: int, char_end: int, *, pad_chars: int = 600
    ) -> str:
        """DCI lossless window reader returning verbatim text around a span."""
        row = self.conn.execute(
            "SELECT raw_text FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return ""
        raw = str(row["raw_text"])
        lo = max(0, int(char_start) - int(pad_chars))
        hi = min(len(raw), int(char_end) + int(pad_chars))
        return raw[lo:hi]

    def find_neighbor_units(
        self,
        doc_id: str,
        page_start: int,
        page_end: int,
        *,
        page_margin: int = 1,
        only_exceptions: bool = False,
        kinds: Sequence[str] | None = None,
        limit: int = 16,
    ) -> list[CanonicalUnit]:
        """Fetch neighboring units (footnotes, derogations, continuation pages)."""
        lo_p = max(0, int(page_start) - int(page_margin))
        hi_p = int(page_end) + int(page_margin)
        where = ["doc_id = ?", "page_start <= ?", "page_end >= ?"]
        params: list[Any] = [doc_id, hi_p, lo_p]
        if only_exceptions:
            where.append("(is_exception = 1 OR kind = 'footnote')")
        if kinds:
            ph = ",".join("?" for _ in kinds)
            where.append(f"kind IN ({ph})")
            params.extend(kinds)
        sql = f"""
            SELECT * FROM units
            WHERE {" AND ".join(where)}
            ORDER BY page_start ASC, char_start ASC
            LIMIT ?
        """
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_unit(r) for r in rows]

    def find_doc_units_by_page(
        self, doc_id: str, page: int, *, limit: int = 24
    ) -> list[CanonicalUnit]:
        rows = self.conn.execute(
            """
            SELECT * FROM units
            WHERE doc_id = ? AND page_start <= ? AND page_end >= ?
            ORDER BY char_start ASC
            LIMIT ?
            """,
            (doc_id, int(page), int(page), int(limit)),
        ).fetchall()
        return [self._row_to_unit(r) for r in rows]

    @staticmethod
    def _row_to_unit(row: sqlite3.Row) -> CanonicalUnit:
        bbox_raw = row["bbox_json"]
        bbox: tuple[float, float, float, float] | None = None
        if bbox_raw:
            vals = json.loads(bbox_raw)
            if isinstance(vals, list) and len(vals) == 4:
                bbox = (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
        kind_val: UnitKind = row["kind"]
        return CanonicalUnit(
            unit_id=int(row["unit_id"]),
            doc_id=str(row["doc_id"]),
            kind=kind_val,
            char_start=int(row["char_start"]),
            char_end=int(row["char_end"]),
            page_start=int(row["page_start"]),
            page_end=int(row["page_end"]),
            clean_text=str(row["clean_text"]),
            raw_text=str(row["raw_text"]),
            section_path=str(row["section_path"]),
            title=str(row["title"]),
            bbox=bbox,
            n_tokens=int(row["n_tokens"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
