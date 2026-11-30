"""Multi-field document router (BM25F) and lightweight contextual passage bm25s hybrid index.

100% CPU at query-time (< 5 ms total), zero GPU required, Apache 2.0 / MIT compatible.
Implements:
  - Pillar 2: ``DocRouterBM25F`` (Robertson-Zaragoza BM25F over Cover + Section Headings + Body)
    returning calibrated document log-posteriors ``lp = log P(D | q)`` and normalized entropy
    ``H_norm(q) in [0, 1]``.
  - Pillar 4B: ``ContextualPassageBM25`` using ``bm25s`` over contiguous Qwen-token passages
    enriched with compact document cover + section/table metadata, yielding both candidate
    token spans for Stage 1.5 ADC injection and normalized lexical passage scores for convex fusion.
"""

from __future__ import annotations

import collections
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_PAGE_MARK_RE = re.compile(r"\[\[pagina\s+\d+\]\]", re.IGNORECASE)


def tokenize_lexical(text: str) -> list[str]:
    """Language-agnostic alphanumeric word tokenizer (IT/EN/multilingual, lowercase)."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def clean_cover_excerpt(text: str, *, max_chars: int = 240) -> str:
    """Extract a clean compact cover/header excerpt from the start of a document."""
    head = _PAGE_MARK_RE.sub(" ", text[: max_chars * 4])
    head = " ".join(head.replace("\ufeff", " ").split()).strip()
    if len(head) <= max_chars:
        return head
    cut = head.rfind(" ", 0, max_chars)
    return head[: cut if cut > max_chars // 2 else max_chars]


def extract_structural_headings(
    text: str,
    layout: Any | None = None,
    *,
    max_chars: int = 2000,
) -> str:
    """Extract section headings from ``DocLayout`` (or lightweight line heuristics for plain text)."""
    parts: list[str] = []
    seen: set[str] = set()
    total = 0

    def _add(h: str) -> bool:
        nonlocal total
        hc = " ".join(_PAGE_MARK_RE.sub(" ", h).split()).strip()
        if len(hc) < 3 or len(hc) > 120:
            return False
        key = hc.lower()
        if key in seen:
            return False
        seen.add(key)
        parts.append(hc)
        total += len(hc) + 1
        return total >= max_chars

    if layout is not None and getattr(layout, "headings", None):
        for _, _, h in layout.headings:
            if _add(str(h)):
                break
        if parts:
            return " ".join(parts)

    # Lightweight plain-text heading extraction (short standalone lines not ending in sentence punctuation)
    for line in text.splitlines():
        s = line.strip()
        if 4 <= len(s) <= 95 and not s.endswith((".", ",", ";", ":")) and not s.startswith("[["):
            # Require at least 1 alphabetic char and relatively few words (heading-like)
            words = s.split()
            if 1 <= len(words) <= 12 and any(ch.isalpha() for ch in s):
                # Prefer numbered sections, ALL CAPS, or Title Case headings
                is_num = bool(re.match(r"^(?:article|section|clause|art\.?|cap\.?|\d+(?:\.\d+)*)\b", s, re.I))
                alpha = [ch for ch in s if ch.isalpha()]
                upper_ratio = sum(ch.isupper() for ch in alpha) / max(1, len(alpha))
                title_ratio = sum(w[0].isupper() for w in words if w and w[0].isalpha()) / max(1, len(words))
                if is_num or upper_ratio >= 0.65 or (len(words) <= 8 and title_ratio >= 0.7):
                    if _add(s):
                        break
    return " ".join(parts)


def log_softmax_prior(scores: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Standardized log-softmax document prior ``log P(D | q)``."""
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    std = float(s.std())
    if std < 1e-12:
        return np.full(n, -math.log(n), dtype=np.float64)
    z = (s / (std + 1e-9)) / max(float(temperature), 1e-6)
    z_max = float(z.max())
    lse = z_max + float(np.log(np.exp(z - z_max).sum()))
    return z - lse


def prior_entropy_norm(lp: np.ndarray | None) -> float:
    """Normalized Shannon entropy ``H(P(D|q)) / log(N)`` in ``[0, 1]``."""
    if lp is None or len(lp) <= 1:
        return 0.0
    lp_arr = np.asarray(lp, dtype=np.float64)
    lp_max = float(lp_arr.max())
    p = np.exp(lp_arr - lp_max)
    p /= max(float(p.sum()), 1e-12)
    h = -float(np.sum(p * np.log(np.maximum(p, 1e-12))))
    return float(np.clip(h / math.log(len(lp_arr)), 0.0, 1.0))


class DocRouterBM25F:
    """Robertson-Zaragoza multi-field BM25F document router (Cover + Headings + Body).

    Applies saturation ``k1`` *after* summing length-normalized field frequencies so that
    document identifiers (parties, issuer, title, year, section titles) in the Cover/Headings
    fields are never drowned out by tens of thousands of tokens of shared boilerplate in Body.
    """

    def __init__(
        self,
        doc_ids: Sequence[str],
        texts: dict[str, str],
        *,
        layouts: dict[str, Any] | None = None,
        cover_chars: int = 1400,
        heading_max_chars: int = 2000,
        w_cover: float = 3.5,
        w_heading: float = 1.5,
        w_body: float = 1.0,
        b_cover: float = 0.45,
        b_heading: float = 0.50,
        b_body: float = 0.75,
        k1: float = 1.2,
    ) -> None:
        self.doc_ids = list(doc_ids)
        self.n_docs = len(self.doc_ids)
        self.pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.k1 = float(k1)
        self.w_cover = float(w_cover)
        self.w_heading = float(w_heading)
        self.w_body = float(w_body)
        self.b_cover = float(b_cover)
        self.b_heading = float(b_heading)
        self.b_body = float(b_body)

        len_c = np.zeros(self.n_docs, dtype=np.float64)
        len_h = np.zeros(self.n_docs, dtype=np.float64)
        len_b = np.zeros(self.n_docs, dtype=np.float64)

        post_c: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        post_h: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        post_b: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        df_sets: dict[str, set[int]] = collections.defaultdict(set)

        for i, did in enumerate(self.doc_ids):
            txt = texts[did]
            lay = layouts.get(did) if layouts is not None else None

            c_toks = tokenize_lexical(clean_cover_excerpt(txt, max_chars=cover_chars))
            h_txt = extract_structural_headings(txt, lay, max_chars=heading_max_chars)
            h_toks = tokenize_lexical(h_txt) if h_txt else []
            b_toks = tokenize_lexical(_PAGE_MARK_RE.sub(" ", txt))

            len_c[i] = max(1, len(c_toks))
            len_h[i] = max(1, len(h_toks))
            len_b[i] = max(1, len(b_toks))

            for w, f in collections.Counter(c_toks).items():
                post_c[w].append((i, f))
                df_sets[w].add(i)
            for w, f in collections.Counter(h_toks).items():
                post_h[w].append((i, f))
                df_sets[w].add(i)
            for w, f in collections.Counter(b_toks).items():
                post_b[w].append((i, f))
                df_sets[w].add(i)

        avg_c = float(len_c.mean()) if self.n_docs else 1.0
        avg_h = float(len_h.mean()) if self.n_docs else 1.0
        avg_b = float(len_b.mean()) if self.n_docs else 1.0

        norm_c = (1.0 - self.b_cover) + self.b_cover * (len_c / max(avg_c, 1.0))
        norm_h = (1.0 - self.b_heading) + self.b_heading * (len_h / max(avg_h, 1.0))
        norm_b = (1.0 - self.b_body) + self.b_body * (len_b / max(avg_b, 1.0))

        # Precompute compact vectorized postings per term: (doc_idx_arr, pseudo_tf_arr, idf)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        n_f = float(self.n_docs)
        for w, dset in df_sets.items():
            df = len(dset)
            idf = math.log(1.0 + (n_f - df + 0.5) / (df + 0.5))
            tf_map: dict[int, float] = {}
            if self.w_body != 0.0:
                for di, f in post_b.get(w, ()):
                    tf_map[di] = tf_map.get(di, 0.0) + self.w_body * (f / norm_b[di])
            if self.w_cover != 0.0:
                for di, f in post_c.get(w, ()):
                    tf_map[di] = tf_map.get(di, 0.0) + self.w_cover * (f / norm_c[di])
            if self.w_heading != 0.0:
                for di, f in post_h.get(w, ()):
                    tf_map[di] = tf_map.get(di, 0.0) + self.w_heading * (f / norm_h[di])
            if not tf_map:
                continue
            d_arr = np.fromiter(tf_map.keys(), dtype=np.int32, count=len(tf_map))
            t_arr = np.fromiter(tf_map.values(), dtype=np.float64, count=len(tf_map))
            # Apply BM25F saturation once at index time! (exact for unique query terms)
            sat = idf * ((self.k1 + 1.0) * t_arr) / (self.k1 + t_arr)
            self._postings[w] = (d_arr, sat, idf)

    @classmethod
    def from_corpus(
        cls,
        corpus: Any,
        *,
        layouts: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> DocRouterBM25F:
        return cls(corpus.doc_ids, corpus.testi, layouts=layouts, **kwargs)

    def score(self, query: str) -> np.ndarray:
        """Return raw BM25F scores ``[n_docs]`` in ``corpus.doc_ids`` order (< 0.3 ms CPU)."""
        sc = np.zeros(self.n_docs, dtype=np.float64)
        for w in set(tokenize_lexical(query)):
            entry = self._postings.get(w)
            if entry is not None:
                d_arr, sat, _ = entry
                sc[d_arr] += sat
        return sc

    def log_prior(self, query: str, *, temperature: float = 1.0) -> np.ndarray:
        """Return calibrated document log-posterior ``log P(D | q)``."""
        return log_softmax_prior(self.score(query), temperature=temperature)


class ContextualPassageBM25:
    """Lightweight CPU ``bm25s`` lexical index over contextualized Qwen-token passages.

    Provides exact-term recall and entity-anchored passage matching in ~2-5 ms CPU,
    returning ``(doc_idx, a_qwen, b_qwen, raw_bm25_score)`` tuples ready for Stage 1.5
    candidate injection and convex score fusion.
    """

    def __init__(
        self,
        corpus: Any,
        *,
        layouts: dict[str, Any] | None = None,
        chunk_tokens: int = 256,
        overlap: int = 64,
        doc_ctx_chars: int = 240,
        include_doc_prefix: bool = True,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        import bm25s
        from ar.eval.baselines import chunk_rag as CR

        self.chunk_tokens = int(chunk_tokens)
        self.overlap = int(overlap)
        self.include_doc_prefix = bool(include_doc_prefix)

        chunks = CR.costruisci_chunk(
            corpus, token_chunk=self.chunk_tokens, sovrapposizione=self.overlap
        )
        self.chunks = np.asarray(chunks, dtype=np.int64).reshape(-1, 3)
        doc_ctx = (
            [clean_cover_excerpt(corpus.testi[did], max_chars=doc_ctx_chars) for did in corpus.doc_ids]
            if include_doc_prefix
            else [""] * len(corpus.doc_ids)
        )

        tokenized: list[list[str]] = []
        for di, a, b_end in chunks:
            s0 = int(corpus.limiti[di])
            body = _PAGE_MARK_RE.sub(" ", CR.testo_chunk(corpus, (di, a, b_end)))
            parts: list[str] = []
            # Avoid duplicating the cover excerpt onto chunk 0 (which already starts with the cover!),
            # otherwise chunk 0 gets an artificial 2x TF boost on all document-header tokens.
            if doc_ctx[di] and int(a) > s0:
                parts.append(doc_ctx[di])
            if layouts is not None:
                lay = layouts.get(corpus.doc_ids[di])
                if lay is not None:
                    off = corpus.offsets[di]
                    c0, c1 = int(off[a - s0, 0]), int(off[b_end - s0 - 1, 1])
                    hdg = lay.active_heading(c0)
                    if hdg:
                        parts.append(hdg)
                    hdr = lay.table_header_for_char_span(c0, c1)
                    if hdr is not None:
                        ht = " ".join(corpus.testi[corpus.doc_ids[di]][hdr[0] : hdr[1]].split())[:160]
                        if ht:
                            parts.append(ht)
            full_txt = (" ".join(parts) + " " + body) if parts else body
            toks = tokenize_lexical(full_txt)
            tokenized.append(toks if toks else ["_empty_"])

        self._retriever = bm25s.BM25(k1=float(k1), b=float(b))
        self._retriever.index(tokenized, show_progress=False)

    def search(self, query: str, *, top_k: int = 64) -> list[tuple[int, int, int, float]]:
        """Return top-K contextual passages as ``(doc_i, a_qwen, b_qwen, score)`` (~2-5 ms CPU)."""
        n = len(self.chunks)
        if n == 0 or top_k <= 0:
            return []
        q_toks = tokenize_lexical(query)
        if not q_toks:
            return []
        k_req = min(int(top_k), n)
        res_ids, res_sc = self._retriever.retrieve([q_toks], k=k_req, show_progress=False)
        ids = res_ids[0]
        scs = res_sc[0]
        out: list[tuple[int, int, int, float]] = []
        for idx, sc in zip(ids.tolist(), scs.tolist()):
            sc_f = float(sc)
            if sc_f <= 0.0:
                continue
            d, a, b = int(self.chunks[idx, 0]), int(self.chunks[idx, 1]), int(self.chunks[idx, 2])
            out.append((d, a, b, sc_f))
        return out
