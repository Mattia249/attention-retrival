"""Indexer training dataset: questions, 8K-token contexts, and question encoding.

Phase: M3-S10-T3. Contract: ``docs/01-architecture-and-repository.md`` (``cr.train.data``)
and ``data/jobs/piano-addestramento-indexer.md`` (Data and Training Examples sections).

Conventions (shared with ``hidden_dev.py`` and ``fast_eval.py``, which import from here):

* Document text is ALWAYS read with :func:`read_text` (``Path.read_text("utf-8")``,
  universal newlines: ``\\r\\n`` -> ``\\n``). Character spans in ``answer_char_spans`` are
  offsets into that text; opening with ``newline=''`` shifts all offsets.
* Each document is tokenized ONCE in full (:func:`tokenize_document`, no special tokens,
  with character offsets) and tokens/offsets are cached (LRU + optional per-doc ``.npz``
  keyed by text SHA-256).
* Character span -> token span: from first token with ``end > a`` to last token with
  ``start < b`` (half-open). An example is kept only if the text covered by its token span
  contains ``answer_text`` (modulo whitespace); others are dropped and counted.
* Excluded tokens (never used as positives or negatives): ``[[page N]]`` / ``[[pagina N]]``
  lines (with trailing newline) and blank lines (:func:`excluded_token_mask`).
* The answer span is ``answer_char_spans[0]``; for tables, ``answer_char_spans[1]``
  (or ``header_char_spans[0]`` in v2) is the table header.

Dataset v2 options (all defaulting to v1 behavior): explicit header (``header_char_spans``,
:func:`header_char_span`); ``multihop2`` questions excluded unless ``include_multihop=True``
(multi-span is future work: uses ``hop_spans[0]``); ``question_alt`` used with probability
``alt_fraction`` (deterministic hash, no global RNG); base-grouped batches (``bases``,
:func:`_order_by_bases`); in-base duplicate filtering (:func:`filter_in_base_duplicates`);
v2 loader (:func:`read_v2_questions`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

QUERY_TEMPLATE = "Query: {q}"
MAX_QUERY_TOKENS = 64
CONTEXT_TOKENS = 8192
ALLOWED_TYPES = ("puntuale", "tabella")
V2_TYPES = ("puntuale", "tabella", "multihop2")
DEFAULT_EXCLUDED_REGIMES = ("grande",)  # the full-split base

_PAGE_MARKER_RE = re.compile(r"^\[\[(?:page|pagina) \d+\]\]\n?", re.MULTILINE)
_EMPTY_LINE_RE = re.compile(r"^[ \t]*\n", re.MULTILINE)
_SPACES_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# document text and tokenization
# ---------------------------------------------------------------------------


def extracted_dir(extracted: str | Path | None = None) -> Path:
    if extracted is not None:
        return Path(extracted)
    from cr.paths import extracted_dir as _default_extracted_dir

    return _default_extracted_dir()


def read_text(doc_id: str, extracted: str | Path | None = None) -> str:
    """``data/extracted/<doc_id>/text.txt`` with universal newlines (offsets rely on this)."""
    return (extracted_dir(extracted) / doc_id / "text.txt").read_text("utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def tokenize_document(tokenizer, text: str) -> tuple[np.ndarray, np.ndarray]:
    """``(ids int32 [N], offsets int32 [N, 2])``: full text in one call, no special tokens."""
    if not text:
        return np.zeros(0, np.int32), np.zeros((0, 2), np.int32)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    off = np.asarray(enc["offset_mapping"], dtype=np.int32).reshape(-1, 2)
    return ids, off


def excluded_char_mask(text: str) -> np.ndarray:
    """Bool [len(text)]: ``[[page N]]`` / ``[[pagina N]]`` lines (with newline) and blank lines."""
    m = np.zeros(len(text), dtype=bool)
    for r in (_PAGE_MARKER_RE, _EMPTY_LINE_RE):
        for x in r.finditer(text):
            m[x.start() : x.end()] = True
    return m


def excluded_token_mask(text: str, offsets: np.ndarray) -> np.ndarray:
    """Bool [N]: excluded tokens.

    Excluded if all characters are excluded (page-marker line or blank line), or if
    the token is whitespace-only with at least two newlines (BPE merges ``\\n\\n`` into
    one token that includes the preceding line's newline). Zero-length tokens are not excluded.
    """
    n = len(offsets)
    out = np.zeros(n, dtype=bool)
    if n == 0 or not text:
        return out
    cm = excluded_char_mask(text)
    cum = np.concatenate([[0], np.cumsum(cm, dtype=np.int64)])
    a = np.clip(offsets[:, 0].astype(np.int64), 0, len(text))
    b = np.clip(offsets[:, 1].astype(np.int64), 0, len(text))
    length = b - a
    out = (length > 0) & ((cum[b] - cum[a]) == length)
    # Whitespace tokens with >= 2 newlines: inspect text only where plausible
    for i in np.flatnonzero((length >= 2) & ~out):
        s = text[a[i] : b[i]]
        if s.count("\n") >= 2 and not s.strip():
            out[i] = True
    return out


class TokenizedDoc(NamedTuple):
    doc_id: str
    ids: np.ndarray  # int32 [N]
    offsets: np.ndarray  # int32 [N, 2]
    excluded: np.ndarray  # bool [N]
    sha_text: str
    n_chars: int


class DocumentCache:
    """Per-document tokenization cache (LRU + optional ``.npz`` on disk)."""

    def __init__(
        self,
        tokenizer,
        *,
        extracted: str | Path | None = None,
        cache_dir: str | Path | None = None,
        max_in_memory: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.extracted = extracted_dir(extracted)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_in_memory = max_in_memory
        self._lru: OrderedDict[str, TokenizedDoc] = OrderedDict()
        self.n_tokenizations = 0
        self.n_disk_reads = 0

    @staticmethod
    def tokenizer_label(tokenizer) -> str:
        name = str(getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__)
        return re.sub(r"[^A-Za-z0-9._-]+", "_", name)

    def text(self, doc_id: str) -> str:
        return read_text(doc_id, self.extracted)

    def get(self, doc_id: str) -> TokenizedDoc:
        if doc_id in self._lru:
            self._lru.move_to_end(doc_id)
            return self._lru[doc_id]
        text = self.text(doc_id)
        sha = sha256_text(text)
        doc = self._from_disk(doc_id, sha, len(text))
        if doc is None:
            ids, off = tokenize_document(self.tokenizer, text)
            doc = TokenizedDoc(
                doc_id, ids, off, excluded_token_mask(text, off), sha, len(text)
            )
            self.n_tokenizations += 1
            self._to_disk(doc)
        self._lru[doc_id] = doc
        while len(self._lru) > self.max_in_memory:
            self._lru.popitem(last=False)
        return doc

    def _file(self, doc_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self.tokenizer_label(self.tokenizer) / f"{doc_id}.npz"

    def _from_disk(self, doc_id: str, sha: str, n_chars: int) -> TokenizedDoc | None:
        f = self._file(doc_id)
        if f is None or not f.is_file():
            return None
        try:
            with np.load(f, allow_pickle=False) as z:
                # Support legacy Italian NPZ keys in existing data/cache_token files
                stored_sha = str(z["sha_text"] if "sha_text" in z else z["sha_testo"])
                if stored_sha != sha:
                    return None
                excl = z["excluded"] if "excluded" in z else z["esclusi"]
                self.n_disk_reads += 1
                return TokenizedDoc(doc_id, z["ids"], z["offsets"], excl, sha, n_chars)
        except (OSError, ValueError, KeyError):
            return None

    def _to_disk(self, doc: TokenizedDoc) -> None:
        f = self._file(doc.doc_id)
        if f is None:
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            ids=doc.ids,
            offsets=doc.offsets,
            excluded=doc.excluded,
            sha_text=np.array(doc.sha_text),
        )
        tmp.replace(f)


# ---------------------------------------------------------------------------
# character <-> token mapping
# ---------------------------------------------------------------------------


def span_to_tokens(offsets: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    """Half-open token interval ``[i, j)`` covering characters ``[a, b)``; ``None`` if empty."""
    if b <= a or len(offsets) == 0:
        return None
    # Match offset dtype so numpy avoids upcasting the whole array to Python int
    t = offsets.dtype.type
    i = int(np.searchsorted(offsets[:, 1], t(a), side="right"))  # first token with end > a
    j = int(np.searchsorted(offsets[:, 0], t(b), side="left"))  # tokens with start < b: 0..j-1
    if i >= j or i >= len(offsets):
        return None
    return i, j


def span_to_chars(offsets: np.ndarray, i: int, j: int) -> tuple[int, int]:
    """Character span ``[start, end)`` of tokens ``[i, j)`` (first to last)."""
    return int(offsets[i, 0]), int(offsets[j - 1, 1])


def normalize_spaces(s: str) -> str:
    return _SPACES_RE.sub(" ", s).strip()


def matches(text: str, offsets: np.ndarray, span_tok: tuple[int, int], answer: str) -> bool:
    """Whether the text covered by ``span_tok`` contains ``answer`` (modulo whitespace)."""
    a, b = span_to_chars(offsets, *span_tok)
    return normalize_spaces(answer) in normalize_spaces(text[a:b])


# ---------------------------------------------------------------------------
# questions
# ---------------------------------------------------------------------------


def document_splits(documents_csv: str | Path | None = None) -> dict[str, str]:
    """``doc_id -> split`` from ``data/splits/documents.csv``."""
    if documents_csv is None:
        from cr.paths import data_dir

        documents_csv = data_dir() / "splits" / "documents.csv"
    with Path(documents_csv).open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r["split"] for r in csv.DictReader(f)}


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(r) for r in f if r.strip()]


def load_questions(
    paths: str | Path | Iterable[str | Path],
    split: str = "train",
    *,
    documents_csv: str | Path | None = None,
    dropped: dict | None = None,
) -> list[dict]:
    """Load questions from jsonl files belonging to documents in ``split``.

    Drops documents outside ``split`` (``documents.csv``), disallowed types, duplicate
    ``qid``s (first wins), and records lacking spans. Populates ``dropped`` if provided.
    """
    if isinstance(paths, str | Path):
        paths = [paths]
    split_of = document_splits(documents_csv)
    seen: set[str] = set()
    out: list[dict] = []
    counts = {
        "read": 0,
        "wrong_split": 0,
        "type": 0,
        "duplicate": 0,
        "no_span": 0,
        "kept": 0,
    }
    for p in paths:
        for r in read_jsonl(p):
            counts["read"] += 1
            if split_of.get(r["doc_id"]) != split:
                counts["wrong_split"] += 1
            elif r.get("type") not in ALLOWED_TYPES:
                counts["type"] += 1
            elif r["qid"] in seen:
                counts["duplicate"] += 1
            elif not r.get("answer_char_spans"):
                counts["no_span"] += 1
            else:
                seen.add(r["qid"])
                out.append(r)
    counts["kept"] = len(out)
    if dropped is not None:
        dropped.update(counts)
    return out


def verify_disjointness(
    questions_by_split: dict[str, Iterable[dict]],
    documents_csv: str | Path | None = None,
    *,
    check_groups: bool = True,
) -> dict[str, set[str]]:
    """Verify train/dev/test disjointness (run by tests and before every training run).

    ``questions_by_split``: ``{"train": [...], "dev": [...], "test": [...]}``.
    Checks: (1) every doc in ``questions_by_split[s]`` has ``split == s`` in
    ``documents.csv`` (and matching ``q["split"]`` if present); (2) ``doc_id`` sets
    are pairwise disjoint; (3) if ``check_groups``, no issuer/near-duplicate group
    appears in multiple splits. Raises ``ValueError`` on issues; returns ``{split: {doc_id}}``.
    """
    if documents_csv is None:
        from cr.paths import data_dir

        documents_csv = data_dir() / "splits" / "documents.csv"
    with Path(documents_csv).open(encoding="utf-8", newline="") as f:
        rows = {r["doc_id"]: r for r in csv.DictReader(f)}
    issues: list[str] = []
    sets: dict[str, set[str]] = {}
    for name, questions in questions_by_split.items():
        docs: set[str] = set()
        for q in questions:
            d = q["doc_id"]
            docs.add(d)
            if "split" in q and q["split"] not in (None, name):
                issues.append(f"{q.get('qid')}: split={q['split']} inside '{name}'")
        sets[name] = docs
        for d in sorted(docs):
            if d not in rows:
                issues.append(f"{d}: missing from documents.csv ('{name}')")
            elif rows[d]["split"] != name:
                issues.append(f"{d}: split {rows[d]['split']} inside '{name}'")
    names = list(sets)
    for i, x in enumerate(names):
        for y in names[i + 1 :]:
            common = sets[x] & sets[y]
            if common:
                issues.append(f"shared doc_id between '{x}' and '{y}': {sorted(common)[:5]}")
    if check_groups:
        groups: dict[str, set[str]] = {}
        for name, docs in sets.items():
            for d in docs:
                if d in rows and rows[d].get("ruolo") == "principale":
                    groups.setdefault(rows[d]["gruppo"], set()).add(name)
        for g, g_names in sorted(groups.items()):
            if len(g_names) > 1:
                issues.append(f"group {g} in multiple splits: {sorted(g_names)}")
    if issues:
        raise ValueError("disjointness violated:\n" + "\n".join(issues))
    return sets


# ---------------------------------------------------------------------------
# question encoding
# ---------------------------------------------------------------------------


def _encode(tokenizer, q: str, template: str, max_tokens: int) -> tuple[np.ndarray, int, bool]:
    text = template.format(q=q)
    prefix = template.index("{q}")  # characters before the question (template)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    truncated = len(ids) > max_tokens
    ids = ids[:max_tokens]
    off = off[:max_tokens]
    # First token ending past the template: BPE may merge the leading space with word 1
    start = int(np.searchsorted(off[:, 1], prefix, side="right")) if len(off) else 0
    start = min(start, max(len(ids) - 1, 0))
    return ids, start, truncated


def encode_question(
    tokenizer, q: str, template: str = QUERY_TEMPLATE, max_tokens: int = MAX_QUERY_TOKENS
) -> tuple[np.ndarray, int]:
    """``(ids int32 [n], start)``: templated question capped at ``max_tokens``.

    ``start`` is the index of the first real question token: template prefix tokens
    (``ids[:start]``) provide context but do not participate in scoring.
    """
    ids, start, _ = _encode(tokenizer, q, template, max_tokens)
    return ids, start


def count_truncated(
    tokenizer,
    questions: Iterable[dict],
    template: str = QUERY_TEMPLATE,
    max_tokens: int = MAX_QUERY_TOKENS,
) -> dict:
    """Count questions exceeding ``max_tokens`` and compute mean token length (incl. template)."""
    n = tr = tot = 0
    for d in questions:
        enc = tokenizer(template.format(q=d["question"]), add_special_tokens=False)
        length = len(enc["input_ids"])
        n += 1
        tot += min(length, max_tokens)
        tr += max_tokens < length
    return {
        "n": n,
        "truncated": tr,
        "fraction": (tr / n) if n else 0.0,
        "mean_tokens": tot / max(n, 1),
    }


# ---------------------------------------------------------------------------
# contexts
# ---------------------------------------------------------------------------


class TrainQuestion(NamedTuple):
    """A question inside a context. ``span`` and ``header_span`` are in CROP tokens."""

    qid: str
    text: str
    span: tuple[int, int]
    qtype: str
    lang: str
    header_span: tuple[int, int] | None = None


@dataclass
class TrainContext:
    doc_id: str
    window: tuple[int, int]  # document character range
    token_start: int  # crop offset inside the document (tokens)
    ids: np.ndarray  # int32 [T]
    excluded: np.ndarray  # bool [T]
    questions: list[TrainQuestion] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)


def _seed_for(seed: int, epoch: int, doc_id: str, window: tuple[int, int]) -> int:
    h = hashlib.sha256(f"{seed}:{epoch}:{doc_id}:{window[0]}-{window[1]}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def _uniform(seed: int, epoch: int, *key) -> float:
    """Deterministic float in [0, 1) keyed by ``(seed, epoch, *key)`` (no global RNG)."""
    msg = ":".join(str(x) for x in (seed, epoch, *key))
    return int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8], "little") / 2**64


def header_char_span(q: dict) -> tuple[int, int] | None:
    """Character span of table header, or ``None`` if absent.

    v2 record: ``header_char_spans[0]`` if non-empty. Legacy record: ``answer_char_spans[1]``
    only for ``type == "tabella"``. Other hops of a multihop are NOT headers.
    """
    hc = q.get("header_char_spans")
    if hc:
        return int(hc[0][0]), int(hc[0][1])
    spans = q.get("answer_char_spans") or []
    if q.get("type") == "tabella" and len(spans) > 1:
        return int(spans[1][0]), int(spans[1][1])
    return None


def _first_base(bases: list[list[str]]) -> dict[str, int]:
    """``doc_id -> index of first base containing it``."""
    first: dict[str, int] = {}
    for k, base in enumerate(bases):
        for d in base:
            first.setdefault(d, k)
    return first


def build_contexts(
    questions: list[dict],
    tokenizer,
    *,
    context_tokens: int = CONTEXT_TOKENS,
    seed: int = 0,
    epoch: int = 0,
    extracted: str | Path | None = None,
    cache: DocumentCache | None = None,
    cache_dir: str | Path | None = None,
    include_multihop: bool = False,
    alt_fraction: float = 0.0,
) -> tuple[list[TrainContext], dict]:
    """Group questions by ``(doc_id, window)`` and crop one context per group.

    Each crop is contiguous, ``context_tokens`` long (or whole document if shorter),
    contains the entire question ``finestra``, and picks a random admissible offset
    deterministically from ``(seed, epoch, doc_id, window)`` (order-independent).
    Questions whose covered tokens fail to match ``answer_text`` are DROPPED and
    counted in ``stats``. Returns ``(contexts, stats)`` sorted by ``(doc_id, window)``.

    v2 options: ``include_multihop=False`` drops ``multihop2`` (counted in
    ``dropped_multihop``); with ``True`` uses ``hop_spans[0]``. ``alt_fraction`` uses
    ``question_alt`` and ``lingua_alt`` deterministically with probability ``alt_fraction``.
    """
    if not 0.0 <= alt_fraction <= 1.0:
        raise ValueError(f"alt_fraction out of [0, 1]: {alt_fraction}")
    if cache is None:
        cache = DocumentCache(tokenizer, extracted=extracted, cache_dir=cache_dir)
    groups: dict[tuple[str, int, int], list[dict]] = {}
    for q in questions:
        fa, fb = q["finestra"]
        groups.setdefault((q["doc_id"], int(fa), int(fb)), []).append(q)

    st = {
        "n_questions_in": len(questions),
        "n_questions": 0,
        "n_contexts": 0,
        "dropped_span_mismatch": 0,  # text[span] != answer_text
        "dropped_token_mismatch": 0,  # span tokens do not cover answer_text
        "dropped_out_of_crop": 0,
        "dropped_empty_span": 0,
        "header_out_of_crop": 0,
        "empty_contexts": 0,
        "context_tokens_total": 0,
        "dropped_multihop": 0,
        "n_query_alt": 0,
    }
    contexts: list[TrainContext] = []
    window_lengths: list[int] = []
    for (doc_id, fa, fb), qs in sorted(groups.items()):
        doc = cache.get(doc_id)
        text = cache.text(doc_id)
        N = len(doc.ids)
        T = min(context_tokens, N)
        fw = span_to_tokens(doc.offsets, fa, fb)
        if fw is None:
            st["dropped_empty_span"] += len(qs)
            continue
        window_lengths.append(fw[1] - fw[0])
        lo = max(0, fw[1] - T)
        hi = min(fw[0], N - T)
        if lo > hi:  # window longer than crop: anchor to window start
            lo = hi = min(max(fw[0], 0), N - T)
        rng = np.random.default_rng(_seed_for(seed, epoch, doc_id, (fa, fb)))
        start = int(rng.integers(lo, hi + 1))

        kept: list[TrainQuestion] = []
        for q in qs:
            spans = q["answer_char_spans"]
            if q.get("type") == "multihop2":
                if not include_multihop:
                    st["dropped_multihop"] += 1
                    continue
                # First hop only (multi-span is future work)
                a, b = (q.get("hop_spans") or spans)[0]
            else:
                a, b = spans[0]
            if normalize_spaces(q["answer_text"]) != normalize_spaces(text[a:b]):
                st["dropped_span_mismatch"] += 1
                continue
            s = span_to_tokens(doc.offsets, a, b)
            if s is None:
                st["dropped_empty_span"] += 1
                continue
            if not matches(text, doc.offsets, s, q["answer_text"]):
                st["dropped_token_mismatch"] += 1
                continue
            if s[0] < start or s[1] > start + T:
                st["dropped_out_of_crop"] += 1
                continue
            sh = None
            hs = header_char_span(q)
            if hs is not None:
                h = span_to_tokens(doc.offsets, *hs)
                if h is not None and h[0] >= start and h[1] <= start + T:
                    sh = (h[0] - start, h[1] - start)
                else:
                    st["header_out_of_crop"] += 1
            q_text, q_lang = q["question"], q.get("lingua", "")
            alt = q.get("question_alt") or ""
            if (
                alt_fraction > 0.0
                and alt.strip()
                and _uniform(seed, epoch, "alt", q["qid"]) < alt_fraction
            ):
                q_text, q_lang = alt, q.get("lingua_alt") or q.get("lingua", "")
                st["n_query_alt"] += 1
            kept.append(
                TrainQuestion(
                    q["qid"],
                    q_text,
                    (s[0] - start, s[1] - start),
                    q["type"],
                    q_lang,
                    sh,
                )
            )
        if not kept:
            st["empty_contexts"] += 1
            continue
        contexts.append(
            TrainContext(
                doc_id,
                (fa, fb),
                start,
                doc.ids[start : start + T].copy(),
                doc.excluded[start : start + T].copy(),
                kept,
            )
        )
        st["n_questions"] += len(kept)
    st["n_contexts"] = len(contexts)
    st["context_tokens_total"] = int(sum(len(c) for c in contexts))
    st["mean_context_length"] = st["context_tokens_total"] / max(len(contexts), 1)
    st["questions_per_context"] = st["n_questions"] / max(len(contexts), 1)
    st["mean_window_tokens"] = float(np.mean(window_lengths)) if window_lengths else 0.0
    st["excluded_token_share"] = (
        float(np.mean(np.concatenate([c.excluded for c in contexts]))) if contexts else 0.0
    )
    st["n_dropped_total"] = st["n_questions_in"] - st["n_questions"]
    return contexts, st


# ---------------------------------------------------------------------------
# dataset and batches
# ---------------------------------------------------------------------------


@dataclass
class Batch:
    contexts: list[TrainContext]

    @property
    def n_questions(self) -> int:
        return sum(len(c.questions) for c in self.contexts)


class TrainDataset:
    """Training questions -> per-epoch contexts -> batches of B contexts (deterministic order)."""

    def __init__(
        self,
        questions: list[dict],
        tokenizer,
        *,
        context_tokens: int = CONTEXT_TOKENS,
        seed: int = 0,
        template: str = QUERY_TEMPLATE,
        max_query_tokens: int = MAX_QUERY_TOKENS,
        extracted: str | Path | None = None,
        cache_dir: str | Path | None = None,
        include_multihop: bool = False,
        alt_fraction: float = 0.0,
        bases: list[list[str]] | None = None,
    ) -> None:
        self.include_multihop = include_multihop
        self.alt_fraction = alt_fraction
        self.bases = [list(b) for b in bases] if bases is not None else None
        self.questions = questions
        self.tokenizer = tokenizer
        self.context_tokens = context_tokens
        self.seed = seed
        self.template = template
        self.max_query_tokens = max_query_tokens
        self.cache = DocumentCache(tokenizer, extracted=extracted, cache_dir=cache_dir)
        self._by_epoch: dict[int, tuple[list[TrainContext], dict]] = {}
        self._encodings: dict[str, tuple[np.ndarray, int]] = {}
        self._truncated: dict | None = None

    def contexts(self, epoch: int = 0) -> list[TrainContext]:
        """Contexts for ``epoch`` (different crops per epoch, same groups). Retains last."""
        if epoch not in self._by_epoch:
            self._by_epoch = {}  # keep one epoch in memory at a time
            self._by_epoch[epoch] = build_contexts(
                self.questions,
                self.tokenizer,
                context_tokens=self.context_tokens,
                seed=self.seed,
                epoch=epoch,
                cache=self.cache,
                include_multihop=self.include_multihop,
                alt_fraction=self.alt_fraction,
            )
        return self._by_epoch[epoch][0]

    def stats(self, epoch: int = 0) -> dict:
        self.contexts(epoch)
        st = dict(self._by_epoch[epoch][1])
        if self._truncated is None:
            self._truncated = count_truncated(
                self.tokenizer, self.questions, self.template, self.max_query_tokens
            )
        st["question_mean_tokens"] = self._truncated["mean_tokens"]
        st["questions_truncated"] = self._truncated["truncated"]
        st["question_truncated_share"] = self._truncated["fraction"]
        return st

    def __len__(self) -> int:
        return len(self.contexts(0))

    def encode(self, question_text: str) -> tuple[np.ndarray, int]:
        """``encode_question`` with dataset template/max (cached per question string)."""
        if question_text not in self._encodings:
            self._encodings[question_text] = encode_question(
                self.tokenizer, question_text, self.template, self.max_query_tokens
            )
        return self._encodings[question_text]

    def batch_stats(
        self,
        epoch: int = 0,
        batch_contexts: int = 1,
        bases: list[list[str]] | None = None,
    ) -> dict:
        """Same-base context share and duplicate doc counts across ``batches``."""
        b = bases if bases is not None else self.bases
        batches = list(self.batches(epoch, batch_contexts))
        dups = sum(1 for x in batches if len({c.doc_id for c in x.contexts}) < len(x.contexts))
        return {
            "n_batches": len(batches),
            "batches_with_duplicate_doc": dups,
            "same_base_share": same_base_share(batches, b) if b is not None else None,
        }

    def batches(
        self, epoch: int = 0, batch_contexts: int = 1, *, drop_last: bool = False
    ) -> Iterator[Batch]:
        """Batches of ``batch_contexts`` contexts, deterministically shuffled in (seed, epoch).

        Avoids placing two crops of the same document in one batch whenever possible,
        since another crop from the same doc may contain the answer (false negative).
        With ``bases``, batches sample from a base first (:func:`_order_by_bases`).
        """
        c = self.contexts(epoch)
        if self.bases is not None:
            for chosen in _order_by_bases(
                c, self.bases, batch_contexts, self.seed, epoch, drop_last
            ):
                yield Batch([c[k] for k in chosen])
            return
        order = np.random.default_rng(_seed_for(self.seed, epoch, "order", (0, 0))).permutation(
            len(c)
        )
        rest = [int(k) for k in order]
        while rest:
            if drop_last and len(rest) < batch_contexts:
                return
            chosen: list[int] = []
            docs: set[str] = set()
            for k in rest:
                if len(chosen) == batch_contexts:
                    break
                if c[k].doc_id not in docs:
                    chosen.append(k)
                    docs.add(c[k].doc_id)
            for k in rest:
                if len(chosen) == batch_contexts:
                    break
                if k not in chosen:
                    chosen.append(k)
            taken = set(chosen)
            rest = [k for k in rest if k not in taken]
            if drop_last and len(chosen) < batch_contexts:
                return
            yield Batch([c[k] for k in chosen])


def default_train_paths() -> list[Path]:
    """The two p3l2 blocks (``data/synth/train-p3-luna-blocco{1,2}``)."""
    from cr.paths import data_dir

    base = data_dir() / "synth"
    return [base / f"train-p3-luna-blocco{k}" / f"train-p3-luna-blocco{k}.jsonl" for k in (1, 2)]


def make_dataset(
    cfg,
    *,
    tokenizer=None,
    paths: Iterable[str | Path] | None = None,
    split: str = "train",
    context_tokens: int | None = None,
    extracted: str | Path | None = None,
    cache_dir: str | Path | None = None,
    documents_csv: str | Path | None = None,
    question_limit: int | None = None,
    questions: list[dict] | None = None,
    include_multihop: bool = False,
    alt_fraction: float = 0.0,
    bases: list[list[str]] | None = None,
) -> TrainDataset:
    """Build a training dataset from a resolved config (``cr.config.load``).

    Verifies disjointness with dev/test before returning (raises ``ValueError``).
    """
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.backbone.model, revision=cfg.backbone.revision or None, local_files_only=True
        )
    if cache_dir is None:
        from cr.paths import data_dir

        cache_dir = data_dir() / "cache_token"
    if questions is not None:
        if paths is not None:
            raise ValueError("questions and paths are mutually exclusive")
        questions = list(questions)
    else:
        paths = list(paths) if paths is not None else default_train_paths()
        questions = load_questions(paths, split, documents_csv=documents_csv)
    verify_disjointness({split: questions}, documents_csv)
    if question_limit:
        questions = questions[:question_limit]
    lengths = cfg.train.teacher.length_tokens
    T = context_tokens or int(lengths["short"])
    q = cfg.search.query
    return TrainDataset(
        questions,
        tokenizer,
        context_tokens=T,
        seed=cfg.train.seed,
        template=q.template,
        max_query_tokens=q.max_vectors,
        extracted=extracted,
        cache_dir=cache_dir,
        include_multihop=include_multihop,
        alt_fraction=alt_fraction,
        bases=bases,
    )


# ---------------------------------------------------------------------------
# dataset v2: bases, in-base duplicates, v2 loader
# ---------------------------------------------------------------------------


def load_bases(
    path: str | Path,
    split: str = "train",
    regimes: Iterable[str] | str | None = None,
) -> list[list[str]]:
    """``doc_ids`` for each base of ``split`` in ``basi.json``, preserving file order.

    ``regimes``: regimes to keep, IN PRIORITY ORDER (e.g. ``("difficile", "tipica")``);
    ``None`` = all except ``"grande"`` (the full-split base).
    """
    per_split = json.loads(Path(path).read_text("utf-8"))["per_split"]
    if split not in per_split:
        raise ValueError(f"split '{split}' not present in {path}")
    if isinstance(regimes, str):
        regimes = (regimes,)
    allowed = set(regimes) if regimes is not None else None
    priority = {r: i for i, r in enumerate(regimes)} if regimes is not None else {}
    picks: list[tuple[int, int, list[str]]] = []
    for n, b in enumerate(per_split[split]):
        regime = b.get("regime")
        if allowed is None:
            if regime in DEFAULT_EXCLUDED_REGIMES:
                continue
        elif regime not in allowed:
            continue
        picks.append((priority.get(regime, 0), n, [str(d) for d in b["doc_ids"]]))
    picks.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in picks]


def _order_by_bases(
    contexts: list[TrainContext],
    bases: list[list[str]],
    batch_contexts: int,
    seed: int,
    epoch: int,
    drop_last: bool,
) -> list[list[int]]:
    """Context indices grouped into batches where each batch starts from one base."""
    n_bases = len(bases)
    first = _first_base(bases)
    group = [first.get(c.doc_id, n_bases + i) for i, c in enumerate(contexts)]
    perm = np.random.default_rng(_seed_for(seed, epoch, "bases-order", (0, 0))).permutation(
        len(contexts)
    )
    queue: dict[int, list[int]] = {}
    for k in perm:
        queue.setdefault(group[int(k)], []).append(int(k))
    rng = np.random.default_rng(_seed_for(seed, epoch, "bases-pick", (0, 0)))
    remaining = len(contexts)
    out: list[list[int]] = []
    while remaining > 0:
        if drop_last and remaining < batch_contexts:
            break
        keys = sorted(queue)
        weights = np.array([len(queue[g]) for g in keys], dtype=float)
        g = keys[int(rng.choice(len(keys), p=weights / weights.sum()))]
        others = sorted((h for h in keys if h != g), key=lambda h: (-len(queue[h]), h))
        chosen: list[int] = []
        taken: set[int] = set()
        docs: set[str] = set()
        passes = [(g, True), *((h, True) for h in others), (g, False), *((h, False) for h in others)]
        for h, distinct in passes:
            for k in queue[h]:
                if len(chosen) == batch_contexts:
                    break
                if k in taken or (distinct and contexts[k].doc_id in docs):
                    continue
                chosen.append(k)
                taken.add(k)
                docs.add(contexts[k].doc_id)
            if len(chosen) == batch_contexts:
                break
        for h in {group[k] for k in taken}:
            queue[h] = [k for k in queue[h] if k not in taken]
            if not queue[h]:
                del queue[h]
        remaining -= len(chosen)
        out.append(chosen)
    return out


def same_base_share(batches: Iterable[Batch], bases: list[list[str]]) -> float:
    """Mean share of contexts per batch belonging to the first context's base."""
    first = _first_base(bases)
    shares: list[float] = []
    for b in batches:
        if not b.contexts:
            continue
        base0 = first.get(b.contexts[0].doc_id)
        if base0 is None:
            shares.append(0.0)
            continue
        shares.append(sum(first.get(c.doc_id) == base0 for c in b.contexts) / len(b.contexts))
    return float(np.mean(shares)) if shares else 0.0


def filter_in_base_duplicates(
    questions: list[dict],
    bases: list[list[str]],
    extracted: str | Path | None = None,
    min_chars: int = 40,
) -> tuple[list[dict], dict]:
    """Drop questions whose answer appears in ANOTHER document of the same base.

    Answer = normalized ``answer_text`` (lowercase), when length >= ``min_chars``.
    Returns ``(kept_questions, stats)``; ``examples`` lists up to 20 dropped records.
    """
    neighbors: dict[str, set[str]] = {}
    for base in bases:
        members = set(base)
        for d in members:
            neighbors.setdefault(d, set()).update(members - {d})
    st = {
        "n_questions_in": len(questions),
        "candidates": 0,
        "no_neighbors": 0,
        "missing_doc_text": 0,
    }
    to_search: dict[str, list[tuple[int, str]]] = {}
    for i, q in enumerate(questions):
        ans = normalize_spaces(q["answer_text"])
        if len(ans) < min_chars:
            continue
        st["candidates"] += 1
        others = neighbors.get(q["doc_id"])
        if not others:
            st["no_neighbors"] += 1
            continue
        for e in others:
            to_search.setdefault(e, []).append((i, ans.lower()))
    dropped: dict[int, str] = {}
    for e in sorted(to_search):
        try:
            text = normalize_spaces(read_text(e, extracted)).lower()
        except FileNotFoundError:
            st["missing_doc_text"] += 1
            continue
        K = 8
        words = text.split(" ")
        kgrams = set(zip(*(words[j:] for j in range(K)), strict=False))
        for i, ans in to_search[e]:
            if i in dropped:
                continue
            ans_words = ans.split(" ")
            if len(ans_words) >= K + 2 and tuple(ans_words[1 : K + 1]) not in kgrams:
                continue
            if ans in text:
                dropped[i] = e
    kept = [q for i, q in enumerate(questions) if i not in dropped]
    st["dropped"] = len(dropped)
    st["n_questions_out"] = len(kept)
    st["examples"] = [
        {"qid": questions[i]["qid"], "doc_id": questions[i]["doc_id"], "found_in": e}
        for i, e in sorted(dropped.items())[:20]
    ]
    return kept, st


def _sample_key(seed: int, qid: str) -> str:
    return hashlib.sha256(f"{seed}:p3:{qid}".encode()).hexdigest()


def read_v2_questions(
    v2_paths: list[str | Path],
    valid_path: str | Path | None = None,
    p3_paths: list[str | Path] | None = None,
    p3_share: float = 0.15,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """Load training questions from v2 dataset with optional quality filter and p3 sample."""
    if not 0.0 <= p3_share < 1.0:
        raise ValueError(f"p3_share out of [0, 1): {p3_share}")
    judgments: dict[str, dict] | None = None
    if valid_path is not None:
        judgments = {}
        for r in read_jsonl(valid_path):
            judgments.setdefault(r["qid"], r)
    st = {
        "n_v2_in": 0,
        "duplicate": 0,
        "type": 0,
        "no_span": 0,
        "dropped_no_judgment": 0,
        "dropped_invalid": 0,
    }
    seen: set[str] = set()
    v2: list[dict] = []
    for p in v2_paths:
        for r in read_jsonl(p):
            st["n_v2_in"] += 1
            if r["qid"] in seen:
                st["duplicate"] += 1
                continue
            if r.get("type") not in V2_TYPES:
                st["type"] += 1
                continue
            if not r.get("answer_char_spans"):
                st["no_span"] += 1
                continue
            if judgments is not None:
                qual = (judgments.get(r["qid"]) or {}).get("qualita")
                if not isinstance(qual, dict):
                    st["dropped_no_judgment"] += 1
                    continue
                if qual.get("risponde") != "si" or qual.get("ambigua") == "si":
                    st["dropped_invalid"] += 1
                    continue
            seen.add(r["qid"])
            v2.append(r)
    p3_all: list[dict] = []
    st["n_p3_in"] = 0
    for p in p3_paths or []:
        for r in read_jsonl(p):
            st["n_p3_in"] += 1
            if r.get("type") not in ALLOWED_TYPES or not r.get("answer_char_spans"):
                continue
            if r["qid"] in seen:
                continue
            seen.add(r["qid"])
            p3_all.append(r)
    n_requested = int(round(len(v2) * p3_share / (1.0 - p3_share))) if p3_share > 0 else 0
    sample = sorted(p3_all, key=lambda r: _sample_key(seed, r["qid"]))[:n_requested]
    out = v2 + sample
    st.update(
        n_v2_kept=len(v2),
        n_p3_available=len(p3_all),
        n_p3_requested=n_requested,
        n_p3=len(sample),
        n_questions=len(out),
        p3_actual_share=len(sample) / len(out) if out else 0.0,
    )
    return out, st
