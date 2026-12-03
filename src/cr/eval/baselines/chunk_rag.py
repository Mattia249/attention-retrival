"""Chunk-based RAG baseline with cross-encoder reranker (M0-S3-T3; prompts & pooling from V12).

Pipeline (docs/04, "Baseline"): ``CHUNK_TOKENS``-token chunks with ``OVERLAP`` overlap over
``DevCorpus`` global tokens matching the rest of the codebase; dense embeddings with
Qwen3-Embedding-0.6B (last-token pooling + L2); top-``K_DENSE`` by cosine similarity;
optional hybrid fusion with BM25 over the same chunks via RRF (k=60); reranking of the
top ``N_RERANK`` candidates with Qwen3-Reranker-0.6B. Output rows follow the schema of
``cr.train.fast_eval.evaluate_bm25``.

Embedder prompt and pooling are copied from ``scripts/checks_embeddings.py`` (``v12``):
``scripts`` is not a package so constants are not imported across. The reranker uses the
OFFICIAL Qwen3-Reranker format by default (from snapshot README); ``rerank_format="v12"``
is the legacy format for comparison only. Models are loaded lazily on first use with
``local_files_only=True``; CUDA loads check the Strata GPU guard first.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from cr.train import fast_eval as E

CHUNK_TOKENS = 512
OVERLAP = 64
K_DENSE = 50
K_RRF = 60
N_RERANK = 50
MAX_LEN_CHUNK = 640  # embedder tokens for one chunk (512 Qwen tokens + margin)
MAX_LEN_QUERY = 8192  # matching v12
MAX_LEN_RERANK = 1024
BATCH = 8
BUDGETS = [1024, 2048, 4096, 8192, 12288]
BUDGET = 2048

QWEN_EMB = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RERANK = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

# Reranker prompt format. "official" (default): template from Qwen3-Reranker-0.6B README and
# chat_template.jinja. "v12": format from scripts/checks_embeddings.py for comparison only.
RERANK_FORMAT_DEFAULT = "official"
RERANK_FORMATS = ("official", "v12")
PREFIX_OFFICIAL = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX_OFFICIAL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Count of inputs truncated at model max length (for reporting only).
TRUNCATED = {"chunk_embedder": 0, "rerank_passages": 0}


# ---------------------------------------------------------------------------
# Chunks and text (pure, unit-tested helpers)
# ---------------------------------------------------------------------------


def build_chunks(
    corpus: E.DevCorpus, chunk_tokens: int = CHUNK_TOKENS, overlap: int = OVERLAP
) -> list[tuple[int, int, int]]:
    """``[(doc, a, b)]`` in global tokens, sorted by document and start position.

    Stride ``chunk_tokens - overlap``: consecutive chunks overlap by exactly ``overlap`` tokens.
    The trailing chunk stops at document end and may be shorter, while always exceeding
    ``overlap`` tokens when possible (never contained in the previous chunk). Empty documents
    yield no chunks; chunks whose tokens are all excluded are skipped; chunks never cross docs.
    """
    if chunk_tokens <= 0 or not 0 <= overlap < chunk_tokens:
        raise ValueError("must have 0 <= overlap < chunk_tokens")
    step = chunk_tokens - overlap
    out: list[tuple[int, int, int]] = []
    for di in range(len(corpus.doc_ids)):
        s, e = int(corpus.bounds[di]), int(corpus.bounds[di + 1])
        if e == s:
            continue
        a = s
        while True:
            b = min(a + chunk_tokens, e)
            if not corpus.excluded[a:b].all():
                out.append((di, a, b))
            if b == e:
                break
            a += step
    return out


def chunk_text(corpus: E.DevCorpus, chunk: tuple[int, int, int]) -> str:
    """Chunk text from first/last token character offsets (no re-tokenization).

    Matches ``E.BM25Index`` and ``E.gold_coverage`` so all three use identical bounds.
    """
    di, a, b = chunk
    s = int(corpus.bounds[di])
    if not s <= a < b <= int(corpus.bounds[di + 1]):
        raise ValueError(f"chunk {chunk} outside document {di}")
    off = corpus.offsets[di]
    text = corpus.texts[corpus.doc_ids[di]]
    return text[int(off[a - s, 0]) : int(off[b - s - 1, 1])]


def _dtype_for(device: str) -> str:
    """fp16 on CUDA, fp32 elsewhere: model compute dtype (part of cache key)."""
    return "float16" if str(device).startswith("cuda") else "float32"


def cache_key(
    model_name: str,
    chunk_tokens: int,
    overlap: int,
    chunks: list[tuple[int, int, int]],
    texts: list[str],
    dtype: str = "float32",
) -> str:
    """Hash over everything determining chunk vectors: model, stride, slices, texts, max_len, dtype."""
    chunks_arr = np.asarray(chunks, dtype=np.int64).reshape(-1, 3)
    payload = {
        "model": model_name,
        "chunk_tokens": chunk_tokens,
        "overlap": overlap,
        "max_length": MAX_LEN_CHUNK,
        "dtype": dtype,
        "chunks": hashlib.sha256(chunks_arr.tobytes()).hexdigest(),
        "texts": hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _top_k(scores: np.ndarray, k: int) -> list[int]:
    """Indices of top ``k`` scores descending (lowest index wins ties)."""
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def _rrf_chunk(lists: list[list[int]], k: int = K_RRF) -> list[tuple[int, float]]:
    """RRF across chunk index lists (1-based rank): ``[(idx, score)]`` without duplicates."""
    score: dict[int, float] = {}
    first: dict[int, int] = {}
    for lst in lists:
        for r, i in enumerate(lst):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
            first.setdefault(i, len(first))
    order = sorted(score, key=lambda i: (-score[i], first[i]))
    return [(i, score[i]) for i in order]


def _by_length(items: list, fn, batch: int) -> np.ndarray:
    """Run ``fn`` over length-sorted batches to cut padding; return in original order."""
    if not items:
        return np.zeros((0,), np.float32)
    order = sorted(range(len(items)), key=lambda i: -len(items[i]))
    out = None
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        res = np.asarray(fn([items[i] for i in idx]), dtype=np.float32)
        if out is None:
            out = np.zeros((len(items), *res.shape[1:]), dtype=np.float32)
        out[idx] = res
    return out


# ---------------------------------------------------------------------------
# Models (loaded lazily on first use; never in unit tests)
# ---------------------------------------------------------------------------


def _check_gpu(device: str) -> None:
    if str(device).startswith("cuda"):
        from cr.gpu_guard import reject_if_strata_active

        reject_if_strata_active("chunk_rag")


@functools.lru_cache(maxsize=4)
def _tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    tok.padding_side = "left"  # pooling and final logit inspect the last position
    return tok


@functools.lru_cache(maxsize=4)
def _model(name: str, causal: bool, device: str):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM

    _check_gpu(device)
    cls = AutoModelForCausalLM if causal else AutoModel
    dtype = getattr(torch, _dtype_for(device))
    return cls.from_pretrained(name, dtype=dtype, local_files_only=True).to(device).eval()


# ---------------------------------------------------------------------------
# Embedder (v12 prompt and last-token pooling)
# ---------------------------------------------------------------------------


def _query_text(question: str) -> str:
    return f"Instruct: {INSTRUCT}\nQuery: {question}"


def _last_nonpad(hidden, mask):
    """Vector at the last non-pad token (supports both left and right padding)."""
    import torch

    flipped = mask.flip(1)
    offset = torch.argmax(flipped, dim=1)
    indices = mask.size(1) - 1 - offset
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]


def _encode_embeddings(texts: list[str], *, max_length: int, name: str, device: str) -> np.ndarray:
    import torch

    tok = _tokenizer(name)
    mod = _model(name, False, device)
    data = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(
        device
    )
    with torch.inference_mode():
        hidden = mod(**data).last_hidden_state
        v = _last_nonpad(hidden, data["attention_mask"])
        v = torch.nn.functional.normalize(v.float(), dim=-1)
    return v.cpu().numpy()


def embed_queries(
    questions: list[str], *, device: str = "cpu", model_name: str = QWEN_EMB, batch: int = BATCH
) -> np.ndarray:
    """L2-normalized question vectors ``[n, d]`` float32; instruction prefix goes here only."""
    texts = [_query_text(q) for q in questions]
    return _by_length(
        texts,
        lambda b: _encode_embeddings(b, max_length=MAX_LEN_QUERY, name=model_name, device=device),
        batch,
    )


def embed_chunks(
    texts: list[str], *, device: str = "cpu", model_name: str = QWEN_EMB, batch: int = BATCH
) -> np.ndarray:
    """L2-normalized chunk vectors ``[n, d]`` float32, no instruction prefix."""
    if not texts:
        return np.zeros((0, 0), np.float32)
    tok = _tokenizer(model_name)
    TRUNCATED["chunk_embedder"] += sum(
        len(x) > MAX_LEN_CHUNK for x in tok(list(texts), add_special_tokens=True)["input_ids"]
    )
    return _by_length(
        list(texts),
        lambda b: _encode_embeddings(b, max_length=MAX_LEN_CHUNK, name=model_name, device=device),
        batch,
    )


def _validate_embeddings(arr: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError(f"embeddings have shape {arr.shape}, expected {n} vectors")
    return arr


def embed_chunks_cached(
    corpus: E.DevCorpus,
    chunks: list[tuple[int, int, int]],
    *,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap: int = OVERLAP,
    cache_dir: str | Path | None = None,
    encode_fn=None,
    model_name: str = QWEN_EMB,
    device: str = "cpu",
    dtype: str | None = None,
) -> np.ndarray:
    """Chunk vectors with optional disk cache in ``cache_dir`` (one ``.npy`` file per key).

    ``encode_fn(texts) -> array`` can be injected in tests; defaults to :func:`embed_chunks`.
    Unreadable or shape-mismatched files are treated as cache misses and recomputed.
    """
    if not chunks:
        raise ValueError("no chunks to embed")
    texts = [chunk_text(corpus, c) for c in chunks]
    if encode_fn is None:

        def encode_fn(t: list[str]) -> np.ndarray:
            return embed_chunks(t, device=device, model_name=model_name)

    if cache_dir is None:
        return _validate_embeddings(encode_fn(texts), len(chunks))
    dtype = _dtype_for(device) if dtype is None else dtype
    key = cache_key(model_name, chunk_tokens, overlap, chunks, texts, dtype)
    f = Path(cache_dir) / f"chunk-{key}.npy"
    if f.is_file():
        try:
            return _validate_embeddings(np.load(f), len(chunks))
        except (OSError, ValueError, EOFError):
            pass
    arr = _validate_embeddings(encode_fn(texts), len(chunks))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.tmp.npy")
    np.save(tmp, arr)
    tmp.replace(f)
    return arr


# ---------------------------------------------------------------------------
# Reranker (batched yes/no logits)
# ---------------------------------------------------------------------------


def _normalize_format(rerank_format: str) -> str:
    if rerank_format == "ufficiale":
        return "official"
    if rerank_format not in RERANK_FORMATS:
        raise ValueError(f"rerank_format {rerank_format!r}: expected one of {RERANK_FORMATS}")
    return rerank_format


def _official_body(question: str, passage: str) -> str:
    """Official format body (README ``format_instruction``): instruct, query, doc."""
    return f"<Instruct>: {INSTRUCT}\n<Query>: {question}\n<Document>: {passage}"


def _rerank_message(
    question: str, passage: str, rerank_format: str = RERANK_FORMAT_DEFAULT
) -> str:
    """Full prompt string for the selected format (used in tests and comparisons)."""
    fmt = _normalize_format(rerank_format)
    if fmt == "v12":
        body = f"Instruct: {INSTRUCT}\nQuery: {question}\nPassage: {passage}"
        return f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    return PREFIX_OFFICIAL + _official_body(question, passage) + SUFFIX_OFFICIAL


def _truncate_passage_v12(tok, question: str, text: str) -> tuple[str, bool]:
    """Fit v12 message within ``MAX_LEN_RERANK`` tokens by trimming the passage, never the suffix."""
    msg = _rerank_message(question, text, "v12")
    n = len(tok(msg)["input_ids"])
    if n <= MAX_LEN_RERANK:
        return msg, False
    pieces = tok(text, add_special_tokens=False)["input_ids"]
    k = len(pieces) - (n - MAX_LEN_RERANK)
    while k > 0:
        cand = _rerank_message(question, tok.decode(pieces[:k]), "v12")
        if len(tok(cand)["input_ids"]) <= MAX_LEN_RERANK:
            return cand, True
        k -= 1
    raise ValueError("question and instruction exceed reranker max length")


def _rerank_ids(
    tok, question: str, text: str, rerank_format: str = RERANK_FORMAT_DEFAULT
) -> tuple[list[int], bool]:
    """Encoded message token IDs (<= ``MAX_LEN_RERANK``) and truncation flag."""
    fmt = _normalize_format(rerank_format)
    if fmt == "v12":
        msg, truncated = _truncate_passage_v12(tok, question, text)
        return tok(msg)["input_ids"], truncated
    pre = tok(PREFIX_OFFICIAL, add_special_tokens=False)["input_ids"]
    suf = tok(SUFFIX_OFFICIAL, add_special_tokens=False)["input_ids"]
    budget = MAX_LEN_RERANK - len(pre) - len(suf)
    body = tok(_official_body(question, text), add_special_tokens=False)["input_ids"]
    if len(body) <= budget:
        return pre + body + suf, False
    doc = tok(text, add_special_tokens=False)["input_ids"]
    k = len(doc) - (len(body) - budget)
    while k > 0:
        cand = tok(_official_body(question, tok.decode(doc[:k])), add_special_tokens=False)
        if len(cand["input_ids"]) <= budget:
            return pre + cand["input_ids"] + suf, True
        k -= 1
    raise ValueError("question and instruction exceed reranker max length")


def _left_pad(seqs: list[list[int]], pad_id: int):
    """Left padding with attention mask and zero-based RoPE ``position_ids``."""
    import torch

    length = max(len(s) for s in seqs)
    ids = torch.tensor([[pad_id] * (length - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (length - len(s)) + [1] * len(s) for s in seqs])
    pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
    return ids, mask, pos


def rerank(
    question: str,
    texts: list[str],
    *,
    device: str = "cpu",
    model_name: str = QWEN_RERANK,
    batch: int = BATCH,
    rerank_format: str = RERANK_FORMAT_DEFAULT,
    model=None,
) -> np.ndarray:
    """Probability of ``yes`` per passage (softmax over yes/no logits), float32 ``[n]``."""
    import torch

    fmt = _normalize_format(rerank_format)
    if not texts:
        return np.zeros((0,), np.float32)
    tok = _tokenizer(model_name)
    mod = _model(model_name, True, device) if model is None else model
    id_yes = tok.convert_tokens_to_ids("yes")
    id_no = tok.convert_tokens_to_ids("no")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = []
    for t in texts:
        ids, truncated = _rerank_ids(tok, question, t, fmt)
        seqs.append(ids)
        TRUNCATED["rerank_passages"] += int(truncated)

    def score_batch(b: list[list[int]]) -> np.ndarray:
        ids, mask, pos = _left_pad(b, pad)
        with torch.inference_mode():
            logits = mod(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                position_ids=pos.to(device),
                logits_to_keep=1,
            ).logits[:, -1, :]
        vals = torch.stack([logits[:, id_yes], logits[:, id_no]], dim=1).float()
        return torch.softmax(vals, dim=1)[:, 0].cpu().numpy()

    return _by_length(seqs, score_batch, batch)


# ---------------------------------------------------------------------------
# Search: dense, hybrid (RRF), rerank
# ---------------------------------------------------------------------------


class ChunkRAG:
    """Chunk RAG system: ``rank(question, language) -> [(doc, a, b, score)]``.

    ``chunk_emb`` ``[n_chunks, d]`` (L2-normalized here). ``embed_query_fn(question) -> [d]``
    and ``rerank_fn(question, texts, rerank_format=...) -> [n]`` are injectable for tests.
    Non-reranked tail chunks carry score ``-inf``: order matters, magnitude does not.
    """

    def __init__(
        self,
        corpus: E.DevCorpus,
        chunks: list[tuple[int, int, int]],
        chunk_emb,
        *,
        embed_query_fn=None,
        rerank_fn=None,
        device: str = "cpu",
    ) -> None:
        self.corpus = corpus
        self.chunks = [tuple(int(x) for x in c) for c in chunks]
        emb = np.asarray(chunk_emb, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(self.chunks):
            raise ValueError(f"chunk_emb shape {emb.shape} does not match {len(self.chunks)} chunks")
        self.chunk_emb = _normalize(emb)
        self._pos = {c: i for i, c in enumerate(self.chunks)}
        self._bm25 = None
        self.embed_query_fn = embed_query_fn or (lambda q: embed_queries([q], device=device)[0])
        self.rerank_fn = rerank_fn or (
            lambda q, t, rerank_format=RERANK_FORMAT_DEFAULT: rerank(
                q, t, device=device, rerank_format=rerank_format
            )
        )

    @property
    def bm25(self) -> E.BM25Index:
        """BM25 index over the same chunks, constructed lazily on first hybrid query."""
        if self._bm25 is None:
            self._bm25 = E.BM25Index(self.corpus, self.chunks)
        return self._bm25

    def warmup(
        self,
        *,
        hybrid: bool = False,
        rerank: bool = True,
        rerank_format: str = RERANK_FORMAT_DEFAULT,
    ) -> None:
        """Preload models and index before latency measurement."""
        self.embed_query_fn("warmup")
        if hybrid:
            _ = self.bm25
        if rerank:
            self.rerank_fn("warmup", ["warmup"], rerank_format=rerank_format)

    def rank(
        self,
        question: str,
        language: str,
        k_dense: int = K_DENSE,
        hybrid: bool = False,
        rerank: bool = True,
        rerank_format: str = RERANK_FORMAT_DEFAULT,
    ) -> list[tuple[int, int, int, float]]:
        fmt = _normalize_format(rerank_format)
        q = _normalize(
            np.asarray(self.embed_query_fn(question), dtype=np.float32).reshape(1, -1)
        )[0]
        if q.shape[0] != self.chunk_emb.shape[1]:
            raise ValueError("query dimension does not match chunk dimension")
        sim = self.chunk_emb @ q
        dense = _top_k(sim, k_dense)
        if hybrid:
            lexical = [
                self._pos[(d, a, b)]
                for d, a, b, _ in self.bm25.windows(question, language, k_dense)
            ]
            pool = _rrf_chunk([dense, lexical])
        else:
            pool = [(i, float(sim[i])) for i in dense]
        if not rerank or not pool:
            return [(*self.chunks[i], s) for i, s in pool]
        n = min(N_RERANK, len(pool))
        texts = [chunk_text(self.corpus, self.chunks[i]) for i, _ in pool[:n]]
        scores = np.asarray(
            self.rerank_fn(question, texts, rerank_format=fmt), dtype=np.float64
        ).reshape(-1)
        if scores.shape[0] != n:
            raise ValueError(f"rerank_fn returned {scores.shape[0]} scores for {n} passages")
        order = sorted(range(n), key=lambda j: -scores[j])  # stable tie-break on pool rank
        head = [(*self.chunks[pool[j][0]], float(scores[j])) for j in order]
        tail = [(*self.chunks[i], -math.inf) for i, _ in pool[n:]]
        return head + tail


# ---------------------------------------------------------------------------
# Evaluation: rows matching fast_eval (+ document length & relative position)
# ---------------------------------------------------------------------------


def eval_chunk_rag(
    corpus: E.DevCorpus,
    questions: list[dict],
    system: ChunkRAG,
    *,
    name: str | None = None,
    k_dense: int = K_DENSE,
    hybrid: bool = False,
    rerank: bool = True,
    rerank_format: str = RERANK_FORMAT_DEFAULT,
    budgets: list[int] | None = None,
    budget: int = BUDGET,
) -> list[dict]:
    """One metrics row per question; models warm up before the loop, latency covers query+rank."""
    fmt = _normalize_format(rerank_format)
    if name is None:
        name = "chunk_rag" + ("_hybrid" if hybrid else "") + ("" if rerank else "_no_rerank")
        name += "_v12" if rerank and fmt == "v12" else ""
    budgets = sorted({budget, *(BUDGETS if budgets is None else budgets)})
    system.warmup(hybrid=hybrid, rerank=rerank, rerank_format=fmt)
    rows = []
    for q in questions:
        t1 = time.perf_counter()
        lang = q.get("language") or q.get("lingua")
        win = system.rank(
            q["question"],
            lang,
            k_dense=k_dense,
            hybrid=hybrid,
            rerank=rerank,
            rerank_format=fmt,
        )
        r = E._base(q, name)
        r.update(E._metrics_row(win, corpus, q, budgets, budget))
        di = corpus.doc_ids.index(q["doc_id"])
        r["doc_len"] = int(corpus.bounds[di + 1] - corpus.bounds[di])
        r["rel_pos"] = q["answer_char_spans"][0][0] / max(1, len(corpus.texts[q["doc_id"]]))
        r["latency_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        rows.append(r)
    return rows
