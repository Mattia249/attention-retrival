"""Late chunking baseline (jina-embeddings-v3).

Phase: M0-S3-T3 (license and adapter: V10).
Contract: docs/01-architecture-and-repository.md#creval-m0 and docs/04 (Baseline).

Late chunking encodes the full document in overlapping windows of at most 8,192 jina
tokens (including task prefix), and averages the post-transformer token embeddings per piece.
Pieces are layout block slices from ``E.block_pieces`` (same granularity as BM25 and the head).
Metrics and budgets come from ``cr.train.fast_eval``.

Verified in V10 (runs/2026-11-23-embeddings/REPORT.md):
- loaded with ``trust_remote_code`` and ``torch_dtype`` (passing ``dtype`` can fail);
- task adapter selected via ``adapter_mask`` on forward (``model._adaptation_map``);
  for passages, the task prefix (``model._task_instructions``) is prepended to text;
- for queries, ``encode(task=...)`` prepends the prefix internally (``modeling_lora.py``).

The model is injected (protocol :class:`EncoderModel`): tests pass fakes, real weights are
loaded via :func:`load_jina` and never run inside unit tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from cr.train import data as D
from cr.train import fast_eval as E

MODEL = "jinaai/jina-embeddings-v3"
TASK_PASSAGE = "retrieval.passage"
TASK_QUERY = "retrieval.query"
MAX_TOKENS = 8192
OVERLAP = 1024
TOP_K = 400
EXTRA_BUDGETS = (1024, 4096, 8192, 12288)
# Bump whenever windowing, containment, or pooling changes to invalidate disk caches
CACHE_VERSION = 1


class EncoderModel(Protocol):
    """Model protocol implemented by both real Jina wrapper and test fakes."""

    name: str
    revision: str
    passage_prefix: str
    dim: int

    def token_embeddings(self, ids: list[int], task: str) -> np.ndarray:
        """Per-token embeddings ``[len(ids), dim]`` from forward with ``task`` adapter."""
        ...

    def encode(self, texts: list[str], task: str) -> np.ndarray:
        """Sentence embeddings ``[n, dim]`` using model pooling and task prefix."""
        ...


def _length(jina_tokenized_text) -> int:
    if isinstance(jina_tokenized_text, (int, np.integer)):
        return int(jina_tokenized_text)
    return len(jina_tokenized_text)


# ---------------------------------------------------------------------------
# Document windows and piece assignment (pure, unit-tested helpers)
# ---------------------------------------------------------------------------


def doc_windows(
    jina_tokenized_text,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
    *,
    fixed_tokens: int = 0,
) -> list[tuple[int, int]]:
    """Windows ``[s, e)`` over body tokens (excluding CLS, task prefix, and SEP).

    ``jina_tokenized_text``: jina token IDs or token count. ``fixed_tokens`` accounts for
    special/prefix tokens added per forward pass so ``(e - s) + fixed_tokens <= max_tokens``.
    Consecutive windows overlap by ``overlap`` tokens (tail window may overlap more).
    """
    n = _length(jina_tokenized_text)
    w = max_tokens - fixed_tokens
    if fixed_tokens < 0 or not 0 <= overlap < w:
        raise ValueError(
            f"windows: max_tokens={max_tokens}, fixed_tokens={fixed_tokens}, overlap={overlap}"
        )
    if n == 0:
        return []
    step = w - overlap
    out: list[tuple[int, int]] = []
    s = 0
    while True:
        e = min(s + w, n)
        out.append((s, e))
        if e >= n:
            return out
        s += step


def assign_windows(
    intervals: list[tuple[int, int] | None], windows: list[tuple[int, int]]
) -> list[int | None]:
    """Assign each ``[i, j)`` piece to the window that contains it most centrally.

    Maximizes ``min(i - s, e - j)`` (ties broken by earlier window). ``None`` remains ``None``.
    Raises ``ValueError`` if any non-None piece does not fit inside any window.
    """
    out: list[int | None] = []
    for iv in intervals:
        if iv is None:
            out.append(None)
            continue
        i, j = iv
        best: int | None = None
        dist = -1
        for k, (s, e) in enumerate(windows):
            if s <= i and j <= e:
                d = min(i - s, e - j)
                if d > dist:
                    best, dist = k, d
        if best is None:
            raise ValueError(f"token piece {i}:{j} not contained in any window")
        out.append(best)
    return out


# ---------------------------------------------------------------------------
# Document tokenization (prefix + text tokenized together, matching V10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JinaDoc:
    cls: int
    sep: int
    prefix: list[int]  # task-prefix token IDs (excluding specials)
    text_ids: list[int]  # body token IDs (excluding specials and prefix)
    ts: np.ndarray  # int64 [n]: trimmed token start char offset in body text
    te: np.ndarray  # int64 [n]: trimmed token end char offset (== ts if whitespace-only)


def _clean_span(text: str, s: int, e: int) -> tuple[int, int]:
    """Strip leading/trailing whitespace from tokenizer offsets."""
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def tokenize_doc_jina(tokenizer, prefix: str, text: str) -> JinaDoc:
    """Tokenize prefix + body together and return character offsets relative to ``text``."""
    full = prefix + text
    lp = len(prefix)
    enc = tokenizer(full, return_offsets_mapping=True, add_special_tokens=True)
    ids = [int(i) for i in enc["input_ids"]]
    offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    if len(ids) < 2 or len(ids) != len(offs) or offs[0] != (0, 0) or offs[-1] != (0, 0):
        raise ValueError("tokenizer must emit CLS and SEP with (0, 0) offsets")
    k = 1
    while k < len(ids) - 1 and offs[k][1] <= lp:
        k += 1
    ts: list[int] = []
    te: list[int] = []
    text_ids: list[int] = []
    for i in range(k, len(ids) - 1):
        s, e = _clean_span(full, *offs[i])
        if s < lp:
            raise ValueError(f"token {i} crosses prefix boundary: offset {offs[i]}")
        text_ids.append(ids[i])
        ts.append(s - lp)
        te.append(e - lp)
    return JinaDoc(
        cls=ids[0],
        sep=ids[-1],
        prefix=ids[1:k],
        text_ids=text_ids,
        ts=np.asarray(ts, dtype=np.int64),
        te=np.asarray(te, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Per-document late-chunking index and disk cache
# ---------------------------------------------------------------------------


def _local_spans(corpus, doc_idx: int, doc_pieces: list[tuple[int, int, int]]):
    """Character ``(start, end)`` span for each piece using corpus Qwen offsets."""
    s = int(corpus.bounds[doc_idx])
    off = corpus.offsets[doc_idx]
    return [(int(off[a - s, 0]), int(off[b - s - 1, 1])) for _, a, b in doc_pieces]


def _doc_matrix(
    doc_idx: int,
    corpus,
    model: EncoderModel,
    tokenizer,
    spans: list[tuple[int, int]],
    max_tokens: int,
    overlap: int,
) -> np.ndarray:
    text = corpus.texts[corpus.doc_ids[doc_idx]]
    dt = tokenize_doc_jina(tokenizer, model.passage_prefix, text)
    fixed = 2 + len(dt.prefix)  # CLS, task prefix, SEP
    windows = doc_windows(dt.text_ids, max_tokens, overlap, fixed_tokens=fixed)
    contained: list[np.ndarray] = []
    for cs, ce in spans:
        j = np.flatnonzero((dt.ts >= cs) & (dt.te <= ce) & (dt.te > dt.ts))
        contained.append(j)
    intervals = [(int(j[0]), int(j[-1]) + 1) if j.size else None for j in contained]
    assigned = assign_windows(intervals, windows)

    dim = int(model.dim)
    mat = np.zeros((len(spans), dim), dtype=np.float32)
    by_win: dict[int, list[int]] = {}
    for p, k in enumerate(assigned):
        if k is not None:
            by_win.setdefault(k, []).append(p)
    for k in sorted(by_win):
        s, e = windows[k]
        ids = [dt.cls, *dt.prefix, *dt.text_ids[s:e], dt.sep]
        if len(ids) > max_tokens:
            raise ValueError(f"window of {len(ids)} tokens exceeds maximum {max_tokens}")
        h = np.asarray(model.token_embeddings(ids, TASK_PASSAGE), dtype=np.float32)
        if h.shape != (len(ids), dim):
            raise ValueError(f"forward shape {h.shape}, expected {(len(ids), dim)}")
        for p in by_win[k]:
            pos = 1 + len(dt.prefix) + (contained[p] - s)
            v = h[pos].mean(axis=0)
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                mat[p] = v / nrm
    return mat


def _cache_key(
    model: EncoderModel, tokenizer, text: str, spans, max_tokens: int, overlap: int
) -> str:
    data = {
        "version": CACHE_VERSION,
        "model": model.name,
        "revision": model.revision,
        "tokenizer": str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__)),
        "prefix": model.passage_prefix,
        "max_tokens": max_tokens,
        "overlap": overlap,
        "text_sha256": D.sha256_text(text),
        "pieces": [[cs, ce] for cs, ce in spans],  # doc-local spans, not global token IDs
    }
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_cache(path: Path, n: int, dim: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as z:
            key = "matrix" if "matrix" in z else "matrice"
            mat = np.asarray(z[key], dtype=np.float32)
    except (OSError, KeyError, ValueError):
        return None
    return mat if mat.shape == (n, dim) else None


def _write_cache(path: Path, mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")  # np.savez requires .npz suffix
    np.savez(tmp, matrix=mat)
    os.replace(tmp, path)


def index_document(
    doc_idx: int,
    corpus,
    model: EncoderModel,
    tokenizer,
    *,
    pieces: list[tuple[int, int, int]],
    cache_dir: str | Path | None = None,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """``(matrix [n_pieces, dim] float32 L2-normalized, [(doc, a, b)])`` for one document.

    Pieces are filtered to ``doc == doc_idx`` in original order using global corpus token
    indices. Pieces without any Jina tokens have zero rows and are never returned by
    :func:`rank_pieces`. If ``cache_dir`` is set, caches by model, params, text, and spans.
    """
    dim = int(model.dim)
    doc_pieces = [(int(d), int(a), int(b)) for d, a, b in pieces if int(d) == doc_idx]
    if not doc_pieces:
        return np.zeros((0, dim), dtype=np.float32), []
    spans = _local_spans(corpus, doc_idx, doc_pieces)
    text = corpus.texts[corpus.doc_ids[doc_idx]]
    cache_file: Path | None = None
    if cache_dir is not None:
        key = _cache_key(model, tokenizer, text, spans, max_tokens, overlap)
        cache_file = Path(cache_dir) / f"{key}.npz"
        mat = _read_cache(cache_file, len(doc_pieces), dim)
        if mat is not None:
            return mat, doc_pieces
    mat = _doc_matrix(doc_idx, corpus, model, tokenizer, spans, max_tokens, overlap)
    if cache_file is not None:
        _write_cache(cache_file, mat)
    return mat, doc_pieces


# ---------------------------------------------------------------------------
# Query encoding and ranking
# ---------------------------------------------------------------------------


def embed_queries(questions: list[str], model: EncoderModel, tokenizer) -> np.ndarray:
    """L2-normalized question vectors ``[n, dim]`` using adapter ``retrieval.query``.

    ``model.encode`` prepends the query task prefix internally; passing it manually would
    duplicate it. ``tokenizer`` is accepted to satisfy the baseline contract signature.
    """
    if not questions:
        return np.zeros((0, int(model.dim)), dtype=np.float32)
    v = np.asarray(model.encode(list(questions), TASK_QUERY), dtype=np.float32)
    v = v.reshape(len(questions), -1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def rank_pieces(
    question_vec,
    all_matrix: np.ndarray,
    pieces: list[tuple[int, int, int]],
    *,
    top_k: int = TOP_K,
    valid: np.ndarray | None = None,
) -> list[tuple[int, int, int, float]]:
    """Top ``top_k`` corpus pieces by cosine similarity: ``[(doc, a, b, score)]``.

    Sorted descending with lowest index tie-break. Zero rows (no Jina tokens) get ``-inf``
    and are never returned even if valid pieces have negative cosine similarity.
    """
    m = np.asarray(all_matrix, dtype=np.float32)
    if m.shape[0] != len(pieces):
        raise ValueError(f"matrix has {m.shape[0]} rows, expected {len(pieces)} pieces")
    q = np.asarray(question_vec, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-9)
    scores = m @ q
    if valid is None:
        valid = np.linalg.norm(m, axis=1) > 0
    scores = np.where(valid, scores, -np.inf)
    k = min(top_k, int(valid.sum()))
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(pieces[i][0]), int(pieces[i][1]), int(pieces[i][2]), float(scores[i])) for i in order]


def eval_late_chunking(
    corpus,
    questions: list[dict],
    system: str = "late_chunking",
    *,
    model: EncoderModel,
    tokenizer,
    pieces: list[tuple[int, int, int]] | None = None,
    extracted: str | Path | None = None,
    cache_dir: str | Path | None = None,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP,
    budget: int = E.BUDGET,
    extra_budgets: tuple[int, ...] = EXTRA_BUDGETS,
    top_k: int = TOP_K,
) -> list[dict]:
    """One metrics row per question matching :func:`cr.train.fast_eval.evaluate_bm25`."""
    t0 = time.perf_counter()
    if pieces is None:
        pieces = E.block_pieces(corpus, extracted)
    mats: list[np.ndarray] = []
    all_pieces: list[tuple[int, int, int]] = []
    for di in range(len(corpus.doc_ids)):
        m, pz = index_document(
            di,
            corpus,
            model,
            tokenizer,
            pieces=pieces,
            cache_dir=cache_dir,
            max_tokens=max_tokens,
            overlap=overlap,
        )
        mats.append(m)
        all_pieces.extend(pz)
    matrix = np.concatenate(mats) if mats else np.zeros((0, int(model.dim)), np.float32)
    index_seconds = time.perf_counter() - t0

    budgets = sorted({budget, *extra_budgets})
    valid = np.linalg.norm(matrix, axis=1) > 0
    rows: list[dict] = []
    for q in questions:
        t1 = time.perf_counter()
        qv = embed_queries([q["question"]], model, tokenizer)[0]
        win = rank_pieces(qv, matrix, all_pieces, top_k=top_k, valid=valid)
        r = E._base(q, system)
        r.update(E._metrics_row(win, corpus, q, budgets, budget))
        r["latency_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        rows.append(r)
    if rows:
        rows[0]["corpus_index_seconds"] = round(index_seconds, 2)
    return rows


# ---------------------------------------------------------------------------
# Real model loading (not run in unit tests: requires GPU/weights)
# ---------------------------------------------------------------------------


class JinaModel:
    """Adapter for ``jina-embeddings-v3`` implementing :class:`EncoderModel`."""

    name = MODEL

    def __init__(
        self,
        model,
        device: str,
        revision: str,
        *,
        load_dtype: str = "unrecorded",
        load_errors: list[str] | None = None,
    ):
        self._model = model
        self._device = device
        self.revision = revision
        self.load_dtype = load_dtype
        self.load_errors = list(load_errors or [])
        self.passage_prefix = model._task_instructions[TASK_PASSAGE]
        self.dim = int(model.config.hidden_size)

    def token_embeddings(self, ids: list[int], task: str) -> np.ndarray:
        import torch

        x = torch.tensor([ids], dtype=torch.long, device=self._device)
        mask = torch.ones_like(x)
        adapter = torch.full(
            (1,), self._model._adaptation_map[task], dtype=torch.int32, device=self._device
        )
        with torch.inference_mode():
            out = self._model(input_ids=x, attention_mask=mask, adapter_mask=adapter)
        return out[0][0].float().cpu().numpy()

    def encode(self, texts: list[str], task: str) -> np.ndarray:
        return np.asarray(self._model.encode(texts, task=task, convert_to_numpy=True, batch_size=1))


def _dtype_variants(torch, cuda: bool) -> list[tuple[str, dict]]:
    """Fallback loading kwargs as in V10: ``(description, kwargs)``."""
    obj = torch.float16 if cuda else torch.float32
    name = "float16" if cuda else "float32"
    return [
        (f"dtype={name}", {"dtype": obj}),
        (f"torch_dtype='{name}'", {"torch_dtype": name}),
        (f"torch_dtype={name} (object)", {"torch_dtype": obj}),
        ("default", {}),
    ]


def _load_cascading(auto_model, torch, cuda: bool):
    """``(model, variant_desc, errors)``: returns the first variant that loads cleanly."""
    errors: list[str] = []
    for desc, kwargs in _dtype_variants(torch, cuda):
        try:
            model = auto_model.from_pretrained(
                MODEL, trust_remote_code=True, local_files_only=True, **kwargs
            )
        except (TypeError, ValueError, AttributeError) as e:
            errors.append(f"{desc}: {type(e).__name__}: {str(e)[:120]}")
            continue
        return model, desc, errors
    raise RuntimeError("no loading variant succeeded: " + "; ".join(errors))


def _align_dtype(model, cuda: bool) -> None:
    """Ensure fp16 on CUDA and fp32 on CPU after loading."""
    import torch

    dtype = next(iter(model.parameters())).dtype
    if cuda and dtype != torch.float16:
        model.half()
    if not cuda and dtype != torch.float32:
        model.float()


def load_jina(device: str = "cpu"):
    """``(JinaModel, tokenizer)`` from local cache (``local_files_only``).

    On CUDA: fp16 and checks ``reject_if_strata_active``. On CPU: fp32.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer, PreTrainedModel

    # transformers 5.x reads ``all_tied_weights_keys`` post-load; Jina's remote code omits it.
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}

    cuda = device.startswith("cuda")
    if cuda:
        from cr.gpu_guard import reject_if_strata_active

        reject_if_strata_active("late_chunking")
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    model, desc, errors = _load_cascading(AutoModel, torch, cuda)
    model = model.to(device)
    _align_dtype(model, cuda)
    model = model.eval()
    revision = getattr(model.config, "_commit_hash", None) or "unknown"
    jm = JinaModel(
        model,
        device,
        revision=revision,
        load_dtype=desc,
        load_errors=errors,
    )
    return jm, tok
