"""Lexical (BM25) difficulty estimation for dev set questions.

For each question: rank in a BM25 ranking of text windows of the first window
that overlaps the answer span (across the full corpus and within the single document),
window-level recall@k, difficulty label, and question/answer lexical overlap
(to flag trivially copy-answerable questions).

Conventions reused across the repository:

* ``bm25s`` tokenization with language ``Stemmer`` and stopwords, matching
  ``scripts/checks_bm25.py`` (V9);
* windows are measured in *extracted-text characters* (like spans, docs/02); tokens are
  converted using ``cr.data.synth.CHARS_PER_TOKEN`` (3.0 chars/token);
* ``[[page N]]`` / ``[[pagina N]]`` lines in extracted text are excluded from indexing.

Score ties: the rank is *pessimistic* (all windows with score >= the gold window score
precede or tie it), so a question sharing no terms has rank = number of windows, not 1.

This module does not use the GPU.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cr.data.synth import CHARS_PER_TOKEN

KS = (1, 5, 20, 100)
EASY_THRESHOLD = 5
MEDIUM_THRESHOLD = 50
COPY_THRESHOLD = 0.8  # overlap with gold window (window-size dependent)
ANSWER_COPY_THRESHOLD = 0.6  # overlap with answer text alone (window-independent)
STOPWORDS = {"it": "italian", "en": "english"}
STEMMER = {"it": "italian", "en": "english"}

_PAGE_MARKER_RE = re.compile(r"^\[\[(?:page|pagina)\s+\d+\]\]$", re.IGNORECASE | re.MULTILINE)
_SPACES_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


def chars_from_tokens(tokens: int) -> int:
    return int(tokens * CHARS_PER_TOKEN)


def text_windows(text: str, size: int) -> list[tuple[int, int]]:
    """Contiguous, non-overlapping ``[start, end)`` character windows.

    Splits occur on the first whitespace character starting from ``size`` (words are not
    broken); the final window contains the remainder. Empty text yields no windows.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    n = len(text)
    out: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + size, n)
        while end < n and not text[end].isspace():
            end += 1
        out.append((start, end))
        start = end
    return out


def indexable_text(text: str) -> str:
    """Text with page marker lines replaced by spaces (preserving character offsets)."""
    return _PAGE_MARKER_RE.sub(lambda m: " " * len(m.group(0)), text)


def gold_windows(windows: Sequence[tuple[int, int]], spans: Sequence[Sequence[int]]) -> list[int]:
    """Indices of windows that overlap at least one span."""
    return [
        i
        for i, (start, end) in enumerate(windows)
        if any(start < b and a < end for a, b in spans)
    ]


def _normalize(text: str) -> str:
    return _SPACES_RE.sub(" ", text).strip().lower()


def data_spans(text: str, spans: Sequence[Sequence[int]], header_text: str | None):
    """Spans excluding the table header span (when identifiable).

    In table questions, one span corresponds to the column header (``header_text``),
    which may sit far from the target cell. If all spans would be discarded, returns
    all spans.
    """
    spans = [list(s) for s in spans]
    if not header_text or len(spans) < 2:
        return spans
    h = _normalize(header_text)
    data = [s for s in spans if h and h not in _normalize(text[s[0] : s[1]])]
    return data or spans


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------


def tokenize(texts: list[str], language: str, stemmer=None) -> list[list[str]]:
    """Token strings matching ``scripts/checks_bm25.py``: lowercased, stopwords, stemmed."""
    import bm25s

    if stemmer is None:
        stemmer = create_stemmer(language)
    return bm25s.tokenize(
        texts,
        stopwords=STOPWORDS[language],
        stemmer=stemmer,
        lower=True,
        return_ids=False,
        show_progress=False,
    )


def create_stemmer(language: str):
    import Stemmer

    return Stemmer.Stemmer(STEMMER[language])


@dataclass
class WindowIndex:
    """BM25 index over multi-document text windows for one stemming language."""

    language: str
    doc_ids: list[str]  # per window
    bounds: list[tuple[int, int]]  # per window, character offsets in document text
    texts: list[str]  # window text (with page markers blanked out)
    index: object
    stemmer: object

    @classmethod
    def build(
        cls, windows_by_doc: dict[str, tuple[str, list[tuple[int, int]]]], language: str
    ):
        import bm25s

        stemmer = create_stemmer(language)
        doc_ids: list[str] = []
        bounds: list[tuple[int, int]] = []
        texts: list[str] = []
        for doc_id, (text, windows) in windows_by_doc.items():
            cleaned = indexable_text(text)
            for a, b in windows:
                doc_ids.append(doc_id)
                bounds.append((a, b))
                texts.append(cleaned[a:b])
        index = bm25s.BM25()
        index.index(tokenize(texts, language, stemmer), show_progress=False)
        return cls(language, doc_ids, bounds, texts, index, stemmer)

    def __len__(self) -> int:
        return len(self.texts)

    def scores(self, question: str) -> np.ndarray:
        """BM25 score for every window (zero if no term appears in the vocabulary)."""
        tokens = tokenize([question], self.language, self.stemmer)[0]
        if not tokens:
            return np.zeros(len(self), dtype=np.float32)
        return np.asarray(self.index.get_scores(tokens), dtype=np.float32)

    def doc_windows(self, doc_id: str) -> np.ndarray:
        return np.fromiter((i for i, d in enumerate(self.doc_ids) if d == doc_id), dtype=np.int64)


def rank_position(scores: np.ndarray, gold_index: int, scope: np.ndarray | None = None) -> int:
    """Pessimistic rank (1 = first) of window ``gold_index``.

    ``scope``: indices of competing windows (all if ``None``). Defined as the count of
    windows in scope with score >= the gold window score (inclusive of gold).
    """
    s = scores if scope is None else scores[scope]
    return int((s >= scores[gold_index]).sum())


def best_gold(scores: np.ndarray, gold: Sequence[int], scope: np.ndarray | None = None) -> int:
    """Rank of the earliest (best-scoring) gold window; ``len(scope) + 1`` if none."""
    n = len(scores) if scope is None else len(scope)
    if not len(gold):
        return n + 1
    return min(rank_position(scores, i, scope) for i in gold)


# ---------------------------------------------------------------------------
# Labels and lexical overlap
# ---------------------------------------------------------------------------


def difficulty_label(rank: int) -> str:
    if rank <= EASY_THRESHOLD:
        return "easy"
    if rank <= MEDIUM_THRESHOLD:
        return "medium"
    return "hard"


def overlap(question_tokens: Sequence[str], text_tokens: Sequence[str]) -> float | None:
    """Fraction of *distinct* stemmed content terms from the question present in the text."""
    q = set(question_tokens)
    if not q:
        return None
    return len(q & set(text_tokens)) / len(q)


def overlap_bucket(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= COPY_THRESHOLD:
        return ">=0.8 (copy)"
    if value >= 0.5:
        return "0.5-0.8"
    return "<0.5"


def answer_overlap_bucket(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= ANSWER_COPY_THRESHOLD:
        return ">=0.6 (copy)"
    if value >= 0.4:
        return "0.4-0.6"
    if value >= 0.2:
        return "0.2-0.4"
    return "<0.2"


# ---------------------------------------------------------------------------
# Single question
# ---------------------------------------------------------------------------


def eval_question(
    question: dict, text: str, index: WindowIndex, doc_range: np.ndarray
) -> dict:
    """Metrics for one question on one index (one window size, one language)."""
    spans = question["answer_char_spans"]
    q = question["question"]
    sc = index.scores(q)
    # document windows are contiguous: ``doc_range`` = indices of its windows
    doc_bounds = [index.bounds[i] for i in doc_range]
    gold_loc = gold_windows(doc_bounds, spans)
    gold = [int(doc_range[i]) for i in gold_loc]
    data_loc = gold_windows(doc_bounds, data_spans(text, spans, question.get("header_text")))
    data = [int(doc_range[i]) for i in data_loc]

    r_corpus = best_gold(sc, gold)
    r_doc = best_gold(sc, gold, doc_range)
    r_data = best_gold(sc, data)
    # best-ranked gold window (used for lexical overlap)
    best = min(gold, key=lambda i: rank_position(sc, i)) if gold else None

    tok_q = tokenize([q], index.language, index.stemmer)[0]
    tok_gold = tokenize([index.texts[best]], index.language, index.stemmer)[0] if gold else []
    answer = " ".join(text[a:b] for a, b in spans)
    tok_ans = tokenize([answer], index.language, index.stemmer)[0]
    ov = overlap(tok_q, tok_gold)
    ov_ans = overlap(tok_q, tok_ans)
    return {
        "rank_corpus": r_corpus,
        "rank_doc": r_doc,
        "rank_corpus_data": r_data,
        "n_gold_windows": len(gold),
        "gold_score": float(sc[best]) if best is not None else None,
        "max_score": float(sc.max()) if len(sc) else None,
        "difficulty": difficulty_label(r_corpus),
        "window_overlap": ov,
        "answer_overlap": ov_ans,
        "trivial_copy": bool(ov is not None and ov >= COPY_THRESHOLD),
        "answer_copy": bool(ov_ans is not None and ov_ans >= ANSWER_COPY_THRESHOLD),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap(
    values: Sequence[float], groups: Sequence[str], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI of the mean via document-cluster resampling.

    Questions from the same document are not independent; cluster bootstrap yields a
    more realistic interval than question-level Wilson intervals.
    """
    v = np.asarray(values, dtype=float)
    if not len(v):
        return (float("nan"), float("nan"))
    names = sorted(set(groups))
    idx = {g: np.flatnonzero(np.asarray(groups) == g) for g in names}
    sums = np.array([v[idx[g]].sum() for g in names])
    counts = np.array([len(idx[g]) for g in names], dtype=float)
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(names), size=(n, len(names)))
    means = sums[choices].sum(axis=1) / counts[choices].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _recall(rows: list[dict], key: str, k: int) -> dict:
    n = len(rows)
    ok = [1.0 if r[key] <= k else 0.0 for r in rows]
    lo, hi = wilson(int(sum(ok)), n)
    out = {"value": (sum(ok) / n) if n else None, "wilson95": [lo, hi]}
    if n:
        bl, bh = cluster_bootstrap(ok, [r["doc_id"] for r in rows])
        out["bootstrap_doc95"] = [bl, bh]
    return out


def summarize_group(rows: list[dict]) -> dict:
    """Recall@k, median rank, and difficulty label distribution for a group."""
    n = len(rows)
    if not n:
        return {"n": 0}
    ranks = np.array([r["rank_corpus"] for r in rows])
    labels = [r["difficulty"] for r in rows]
    return {
        "n": n,
        "recall_corpus": {f"@{k}": _recall(rows, "rank_corpus", k) for k in KS},
        "recall_doc": {f"@{k}": _recall(rows, "rank_doc", k) for k in KS},
        "recall_corpus_without_header": {
            f"@{k}": _recall(rows, "rank_corpus_data", k) for k in KS
        },
        "rank_corpus_median": float(np.median(ranks)),
        "rank_corpus_p90": float(np.percentile(ranks, 90)),
        "difficulty": {e: labels.count(e) for e in ("easy", "medium", "hard")},
        "trivial_copy": sum(1 for r in rows if r["trivial_copy"]),
        "answer_copy": sum(1 for r in rows if r["answer_copy"]),
    }


def summarize(rows: list[dict]) -> dict:
    """Full summary broken down by type, language, lexical overlap, and difficulty label.

    ``rows``: flat dicts with ``doc_id``, ``type``, ``language`` (or legacy ``lingua``),
    and the keys from ``eval_question`` for a single window size.
    """

    def by(key_fn) -> dict:
        values = sorted({str(key_fn(r)) for r in rows})
        return {v: summarize_group([r for r in rows if str(key_fn(r)) == v]) for v in values}

    def row_lang(r: dict) -> str:
        return str(r.get("language") or r.get("lingua", ""))

    out = {
        "total": summarize_group(rows),
        "by_type": by(lambda r: r["type"]),
        "by_language": by(row_lang),
        "by_type_language": by(lambda r: f"{r['type']}/{row_lang(r)}"),
        "by_window_overlap": by(lambda r: overlap_bucket(r["window_overlap"])),
        "by_answer_overlap": by(lambda r: answer_overlap_bucket(r["answer_overlap"])),
        "by_label": by(lambda r: r["difficulty"]),
    }
    for key, threshold in (
        ("trivial_copy", COPY_THRESHOLD),
        ("answer_copy", ANSWER_COPY_THRESHOLD),
    ):
        copies = [r for r in rows if r[key]]
        rest = [r for r in rows if not r[key]]
        out[key] = {
            "threshold": threshold,
            "n": len(copies),
            "fraction": len(copies) / len(rows) if rows else None,
            "labels": {
                e: sum(1 for r in copies if r["difficulty"] == e)
                for e in ("easy", "medium", "hard")
            },
            "recall_corpus": {
                f"@{k}": _recall(copies, "rank_corpus", k)["value"] if copies else None
                for k in KS
            },
            "recall_corpus_rest": {
                f"@{k}": _recall(rest, "rank_corpus", k)["value"] if rest else None for k in KS
            },
        }
    return out
