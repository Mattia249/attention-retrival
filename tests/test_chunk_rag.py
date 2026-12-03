"""Baseline chunk_rag (M0-S3-T3): chunks, text from char-offsets, budget, hybrid, cache, rows.

No real models: embedder and reranker are mocked (no GPU, no network). Only local-cache
tokenizers (Qwen3.5 and Qwen3-Reranker) are loaded, skipping if absent.
"""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from cr.eval.baselines import chunk_rag as C
from cr.train import data as D
from cr.train import fast_eval as E

ROOT = Path(__file__).resolve().parents[1]


def _corpus(texts: list[str], excluded: list[np.ndarray] | None = None) -> E.DevCorpus:
    """Manual DevCorpus: one token = one word (``\\S+``), character offsets."""
    offsets = [[(m.start(), m.end()) for m in re.finditer(r"\S+", t)] for t in texts]
    return _corpus_from(texts, offsets, excluded)


def _corpus_from(texts, offsets, excluded=None) -> E.DevCorpus:
    bounds = np.cumsum([0] + [len(o) for o in offsets]).astype(np.int64)
    ids = [f"d{i}" for i in range(len(texts))]
    if excluded is None:
        excluded = [np.zeros(len(o), bool) for o in offsets]
    return E.DevCorpus(
        hidden_dir=None,
        doc_ids=ids,
        bounds=bounds,
        offsets=[np.asarray(o, np.int32).reshape(-1, 2) for o in offsets],
        excluded=np.concatenate(excluded) if excluded else np.zeros(0, bool),
        texts=dict(zip(ids, texts, strict=True)),
    )


def _words(n: int, prefix: str = "pa") -> str:
    return " ".join(f"{prefix}{i:05d}" for i in range(n))


def _fake_emb(texts: list[str]) -> np.ndarray:
    """Deterministic vectors (unnormalized: cache must not depend on normalization)."""
    return np.array([[len(t), sum(map(ord, t)) % 97 + 1, 1.0] for t in texts], np.float32)


def _question(corpus, doc_id: str, token: int, lang: str, qid: str) -> dict:
    """Question whose answer is the word at ``token`` in ``doc_id``."""
    di = corpus.doc_ids.index(doc_id)
    off = corpus.offsets[di]
    ca, cb = int(off[token, 0]), int(off[token, 1])
    word = corpus.texts[doc_id][ca:cb]
    return {
        "qid": qid,
        "doc_id": doc_id,
        "type": "puntuale",
        "lingua": lang,
        "question": word,
        "answer_char_spans": [[ca, cb]],
        "answer_text": word,
        "header_text": None,
    }


def _chunk_idx_with_token(chunks, global_tok: int) -> int:
    return next(i for i, (_, a, b) in enumerate(chunks) if a <= global_tok < b)


def _fake_rerank(question, texts, rerank_format=None):
    return np.zeros(len(texts))


# ---------------------------------------------------------------------------
# (a) chunks: coverage, overlap, document boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lengths",
    [[1], [511], [512], [513], [960], [1408], [1200], [0, 1000, 0, 2000], [3, 0]],
)
def test_chunks_cover_tokens_with_64_overlap(lengths):
    corpus = _corpus([_words(n, f"p{i}") for i, n in enumerate(lengths)])
    chunks = C.build_chunks(corpus, 512, 64)
    assert [d for d, _, _ in chunks] == sorted(d for d, _, _ in chunks)
    for di, n in enumerate(lengths):
        s = int(corpus.bounds[di])
        mine = [(a, b) for d, a, b in chunks if d == di]
        if n == 0:
            assert mine == []
            continue
        cov = np.zeros(n, int)
        for a, b in mine:
            assert s <= a < b <= s + n  # never crosses document boundaries
            assert b - a <= 512
            cov[a - s : b - s] += 1
        assert cov.min() >= 1  # no token lost
        assert cov.max() <= 2  # shared tokens appear in at most two chunks
        assert mine[0][0] == s and mine[-1][1] == s + n  # last chunk reaches the end
        for (a1, _), (a2, _) in zip(mine, mine[1:], strict=False):
            assert a2 - a1 == 448  # stride chunk_tokens - overlap
        for (_, b1), (a2, _) in zip(mine, mine[1:], strict=False):
            assert b1 - a2 == 64  # exact overlap between consecutive chunks
        if len(mine) > 1:
            assert mine[-1][1] - mine[-1][0] > 64  # tail is never contained in previous chunk


def test_512_token_doc_is_single_chunk():
    corpus = _corpus([_words(512)])
    assert C.build_chunks(corpus) == [(0, 0, 512)]


def test_only_fully_excluded_chunks_are_skipped():
    n = 1200
    exc = np.zeros(n, bool)
    exc[:960] = True  # chunks [0,512) and [448,960) fully excluded; [896,1200) is not
    assert C.build_chunks(_corpus([_words(n)], [exc])) == [(0, 896, 1200)]
    exc2 = np.zeros(n, bool)
    exc2[:100] = True  # first chunk only partially excluded: kept
    assert [c[1] for c in C.build_chunks(_corpus([_words(n)], [exc2]))] == [0, 448, 896]


def test_invalid_chunk_params():
    corpus = _corpus([_words(10)])
    with pytest.raises(ValueError):
        C.build_chunks(corpus, 512, 512)
    with pytest.raises(ValueError):
        C.build_chunks(corpus, 0, 0)


# ---------------------------------------------------------------------------
# (b) text from char-offsets
# ---------------------------------------------------------------------------


def test_chunk_text_reconstructs_from_char_offsets():
    # tokens: Ciao(0) è(1) già(2) perché(3) città(4) €100(5) naïve(6) áb(7) fine(8)
    text = "Ciao è già\n\nperché città\n€100 naïve áb fine"
    corpus = _corpus([text])
    assert C.chunk_text(corpus, (0, 1, 4)) == "è già\n\nperché"
    assert C.chunk_text(corpus, (0, 3, 6)) == "perché città\n€100"
    assert C.chunk_text(corpus, (0, 7, 8)) == "áb"
    assert C.chunk_text(corpus, (0, 0, 9)) == text
    with pytest.raises(ValueError):
        C.chunk_text(corpus, (0, 5, 10))


def test_chunk_text_global_coords_across_docs():
    corpus = _corpus(["one two", "three four five"])
    assert C.chunk_text(corpus, (1, 3, 5)) == "four five"
    with pytest.raises(ValueError):
        C.chunk_text(corpus, (0, 1, 3))  # crosses document 0 boundary


def _qwen35_tokenizer():
    from transformers import AutoTokenizer

    cfg = yaml.safe_load((ROOT / "configs" / "backbone.yaml").read_text("utf-8"))
    try:
        return AutoTokenizer.from_pretrained(
            cfg["model"], revision=cfg["revision"], local_files_only=True
        )
    except OSError as e:
        pytest.skip(f"Qwen3.5 tokenizer not in cache: {e}")


def test_chunks_on_qwen35_tokenizer_offsets_are_aligned():
    fixture = ROOT / "data" / "fixtures" / "doc6k.json"
    if not fixture.is_file():
        pytest.skip("doc6k fixture missing")
    raw = json.loads(fixture.read_text("utf-8"))
    text = raw.get("text") if "text" in raw else raw["testo"]
    tok = _qwen35_tokenizer()
    ids, off = D.tokenize_document(tok, text)
    corpus = _corpus_from([text], [off], [D.excluded_token_mask(text, off)])
    chunks = C.build_chunks(corpus)
    n = len(ids)
    assert len(chunks) == 1 + -(-(n - 512) // 448)  # n > 512: stride 448 to the end
    for _, a, b in chunks:
        # Re-decoding chunk tokens matches chunk_text with zero drift
        assert tok.decode(ids[a:b].tolist()) == C.chunk_text(corpus, (0, a, b))


# ---------------------------------------------------------------------------
# (c) budget: overlapping tokens are not double-counted
# ---------------------------------------------------------------------------


def test_budget_does_not_double_count_overlapping_tokens():
    corpus = _corpus([_words(1408)])
    chunks = C.build_chunks(corpus)  # [0,512), [448,960), [896,1408)
    assert len(chunks) == 3
    windows = [(d, a, b, 1.0 - 0.1 * i) for i, (d, a, b) in enumerate(chunks)]
    two = E.apply_budget(windows[:2], 1024)
    assert sum(b - a for _, a, b in two) == 960  # 512 + 448 new tokens, not 1024
    three = E.apply_budget(windows, 1024)
    assert sum(b - a for _, a, b in three) == 1024  # third chunk truncated to 64 new tokens
    assert sum(b - a for _, a, b in E.apply_budget(windows, 960)) == 960


# ---------------------------------------------------------------------------
# (d) RRF and hybrid: deduplicated union
# ---------------------------------------------------------------------------


def test_rrf_union_without_duplicates_and_order():
    out = C._rrf_chunk([[5, 1, 7], [1, 9]])
    idx = [i for i, _ in out]
    assert idx == [1, 5, 9, 7]  # 1 is in both; 5 (rank 1) before 9 (rank 2 in B)
    assert len(idx) == len(set(idx)) == 4
    assert dict(out)[1] == pytest.approx(1 / 61 + 1 / 62)


def test_hybrid_merges_dense_and_bm25_without_duplicates():
    corpus = _corpus([_words(1500, "pa"), _words(1500, "pb")])
    chunks = C.build_chunks(corpus)  # doc0: 0..3, doc1: 4..7
    n = len(chunks)
    eye = np.eye(n, dtype=np.float32)
    # Dense: query matches last chunk of doc1 (index 6); "pa00700" is only in chunk 1
    system = C.ChunkRAG(
        corpus,
        chunks,
        eye,
        embed_query_fn=lambda q: eye[6],
        rerank_fn=_fake_rerank,
    )
    assert [c[:3] for c in system.rank("pa00700", "it", k_dense=2, rerank=False)] == [
        chunks[6],
        chunks[0],
    ]
    out = system.rank("pa00700", "it", k_dense=2, hybrid=True, rerank=False)
    assert [c[:3] for c in out] == [chunks[6], chunks[1], chunks[0]]
    assert len({c[:3] for c in out}) == len(out) == 3


# ---------------------------------------------------------------------------
# (e) cache: second pass skips recomputation
# ---------------------------------------------------------------------------


def test_chunk_cache_skips_recomputation_on_second_call(tmp_path):
    corpus = _corpus([_words(1200)])
    chunks = C.build_chunks(corpus)
    calls: list[int] = []

    def encode(texts):
        calls.append(len(texts))
        return _fake_emb(texts)

    first = C.embed_chunks_cached(corpus, chunks, cache_dir=tmp_path, encode_fn=encode)
    second = C.embed_chunks_cached(corpus, chunks, cache_dir=tmp_path, encode_fn=encode)
    assert calls == [len(chunks)]
    assert np.array_equal(first, second)
    assert len(list(tmp_path.glob("chunk-*.npy"))) == 1
    # Different overlap: different chunks, different key, recomputes
    others = C.build_chunks(corpus, 512, 32)
    C.embed_chunks_cached(
        corpus, others, chunk_tokens=512, overlap=32, cache_dir=tmp_path, encode_fn=encode
    )
    assert len(calls) == 2
    # Corrupt cache file: miss, recompute and rewrite; then cache hit again
    for f in tmp_path.glob("chunk-*.npy"):
        f.write_bytes(b"not an npy")
    repaired = C.embed_chunks_cached(corpus, chunks, cache_dir=tmp_path, encode_fn=encode)
    assert len(calls) == 3 and np.array_equal(repaired, first)
    C.embed_chunks_cached(corpus, chunks, cache_dir=tmp_path, encode_fn=encode)
    assert len(calls) == 3
    # Same chunks, different dtype: different key, recomputes
    C.embed_chunks_cached(
        corpus, chunks, cache_dir=tmp_path, encode_fn=encode, dtype="float16"
    )
    assert len(calls) == 4


def test_cache_key_depends_on_model_stride_and_texts():
    corpus = _corpus([_words(1200)])
    chunks = C.build_chunks(corpus)
    texts = [C.chunk_text(corpus, c) for c in chunks]
    base = C.cache_key(C.QWEN_EMB, 512, 64, chunks, texts)
    assert base == C.cache_key(C.QWEN_EMB, 512, 64, list(chunks), list(texts))
    assert base != C.cache_key("other/model", 512, 64, chunks, texts)
    assert base != C.cache_key(C.QWEN_EMB, 512, 32, chunks, texts)
    assert base != C.cache_key(C.QWEN_EMB, 512, 64, chunks, texts[::-1])
    # dtype is part of key: fp16 (GPU) and fp32 (CPU) never collide
    assert base != C.cache_key(C.QWEN_EMB, 512, 64, chunks, texts, dtype="float16")
    assert C.cache_key(C.QWEN_EMB, 512, 64, chunks, texts, dtype="float16") != (
        C.cache_key(C.QWEN_EMB, 512, 64, chunks, texts, dtype="float32")
    )


# ---------------------------------------------------------------------------
# (f) output row format (matching E.evaluate_bm25)
# ---------------------------------------------------------------------------


def test_rows_match_evaluate_bm25_format():
    corpus = _corpus([_words(1500, "pa"), _words(1500, "pb")])
    chunks = C.build_chunks(corpus)
    n = len(chunks)
    eye = np.eye(n, dtype=np.float32)
    questions = [_question(corpus, "d0", 700, "it", "q1"), _question(corpus, "d1", 1400, "en", "q2")]
    oracle = {
        q["question"]: eye[_chunk_idx_with_token(chunks, di * 1500 + q_tok)]
        for q, di, q_tok in ((questions[0], 0, 700), (questions[1], 1, 1400))
    }
    # "warmup" is not a question: returns any vector
    system = C.ChunkRAG(
        corpus,
        chunks,
        eye,
        embed_query_fn=lambda q: oracle.get(q, eye[0]),
        rerank_fn=_fake_rerank,
    )
    rows = C.eval_chunk_rag(corpus, questions, system, rerank=False)
    assert len(rows) == 2
    expected = {
        "qid",
        "system",
        "doc_id",
        "type",
        "language",
        "recall",
        "coverage",
        "coverage_with_header",
        "n_returned_tokens",
        "gold_rank",
        "n_windows",
        "doc_len",
        "rel_pos",
        "latency_ms",
        "recall@1K",
        "coverage@12K",
    }
    for r, q in zip(rows, questions, strict=True):
        assert expected <= set(r)
        assert r["system"] == "chunk_rag_no_rerank"
        assert r["qid"] == q["qid"] and r["doc_id"] == q["doc_id"] and r["language"] == q["lingua"]
        assert r["recall"] == 1.0 and r["coverage"] == 1.0 and r["gold_rank"] == 1
        assert r["recall@1K"] == 1.0 and r["n_returned_tokens"] <= 2048
        assert r["doc_len"] == 1500
        assert 0.0 <= r["rel_pos"] < 1.0 and r["latency_ms"] >= 0.0
    assert rows[0]["rel_pos"] == pytest.approx(
        questions[0]["answer_char_spans"][0][0] / len(corpus.texts["d0"])
    )


# ---------------------------------------------------------------------------
# (g) rerank: top 50 reordered, tail keeps pool order
# ---------------------------------------------------------------------------


def test_rerank_reorders_top_50_and_preserves_tail_order():
    corpus = _corpus([_words(1000)])
    chunks = C.build_chunks(corpus, 10, 2)  # stride 8: ~125 small chunks
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(chunks), 16)).astype(np.float32)
    query = emb[3] + 0.01 * rng.normal(size=16).astype(np.float32)
    seen: list[list[str]] = []

    def increasing_rerank(question, texts, rerank_format=None):
        seen.append(list(texts))
        return np.arange(len(texts), dtype=np.float64)  # last item in batch scores highest

    system = C.ChunkRAG(
        corpus, chunks, emb, embed_query_fn=lambda q: query, rerank_fn=increasing_rerank
    )
    pool = system.rank("q", "it", k_dense=60, rerank=False)
    assert len(pool) == 60
    out = system.rank("q", "it", k_dense=60, rerank=True)
    assert len(seen) == 1 and len(seen[0]) == 50
    assert seen[0][0] == C.chunk_text(corpus, pool[0][:3])
    assert [c[:3] for c in out[:50]] == [c[:3] for c in pool[:50][::-1]]
    assert all(c[3] > -1 for c in out[:50])  # reranker scores
    assert [c[:3] for c in out[50:]] == [c[:3] for c in pool[50:]]
    assert all(c[3] == -np.inf for c in out[50:])


# ---------------------------------------------------------------------------
# (h) prompts and pooling: parity with scripts/check_embeddings.py (V12)
# ---------------------------------------------------------------------------


def _v12_source() -> str:
    return (ROOT / "scripts" / "check_embeddings.py").read_text("utf-8")


def test_instruction_and_v12_format_match_check_embeddings_source():
    """``v12`` format (comparison only) and instruction match ``scripts/check_embeddings.py``."""
    src = _v12_source()
    inst = re.search(r'^INSTRUCT = "(.+)"$', src, re.MULTILINE)
    assert inst and inst.group(1) == C.INSTRUCT
    assert 'f"Instruct: {INSTRUCT}\\nQuery: {t}"' in src
    assert "f\"Instruct: {INSTRUCT}\\nQuery: {q0['query']}\\nPassage: {text}\"" in src
    assert "<|im_start|>user\\n{body}<|im_end|>\\n<|im_start|>assistant\\n" in src
    assert C._rerank_message("hello", "passage", "v12") == (
        "<|im_start|>user\n"
        f"Instruct: {C.INSTRUCT}\nQuery: hello\nPassage: passage"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    assert C.QWEN_EMB == "Qwen/Qwen3-Embedding-0.6B"
    assert C.QWEN_RERANK == "Qwen/Qwen3-Reranker-0.6B"


def test_query_prompt():
    assert C._query_text("hello") == f"Instruct: {C.INSTRUCT}\nQuery: hello"


def test_official_format_matches_handbuilt_readme_prompt():
    expected = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct "
        'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
        "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
        "<Query>: hello\n"
        "<Document>: passage"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert C._rerank_message("hello", "passage") == expected
    assert C._rerank_message("hello", "passage", "official") == expected
    assert C.RERANK_FORMAT_DEFAULT == "official"
    assert C.RERANK_FORMATS == ("official", "v12")


def _reranker_readme() -> str | None:
    """Local snapshot README of Qwen3-Reranker (read-only), or None if absent."""
    folder = Path.home() / ".cache" / "huggingface" / "hub"
    found = sorted(
        (folder / "models--Qwen--Qwen3-Reranker-0.6B" / "snapshots").glob("*/README.md")
    )
    return found[0].read_text("utf-8") if found else None


def test_official_prefix_and_suffix_match_readme():
    readme = _reranker_readme()
    if readme is None:
        pytest.skip("Qwen3-Reranker README not in cache")
    # README contains Python source: strings have escaped newlines (raw here)
    readme_prefix = (
        r"<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
        r"and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
        r"<|im_end|>\n<|im_start|>user\n"
    )
    readme_suffix = r"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert readme_prefix in readme
    assert readme_suffix in readme
    assert readme_prefix.encode().decode("unicode_escape") == C.PREFIX_OFFICIAL
    assert readme_suffix.encode().decode("unicode_escape") == C.SUFFIX_OFFICIAL


def test_invalid_format_raises_explicit_error():
    with pytest.raises(ValueError):
        C._rerank_message("a", "b", "invented")
    corpus = _corpus([_words(600)])
    chunks = C.build_chunks(corpus)
    eye = np.eye(len(chunks), dtype=np.float32)
    system = C.ChunkRAG(
        corpus, chunks, eye, embed_query_fn=lambda q: eye[0], rerank_fn=_fake_rerank
    )
    with pytest.raises(ValueError):
        system.rank("x", "it", rerank_format="invented")
    with pytest.raises(ValueError):
        C.eval_chunk_rag(corpus, [], system, rerank_format="invented")


def test_format_propagates_from_rank_and_eval_to_reranker():
    corpus = _corpus([_words(1000)])
    chunks = C.build_chunks(corpus)
    eye = np.eye(len(chunks), dtype=np.float32)
    formats: list[str] = []

    def recording_rerank(question, texts, rerank_format=None):
        formats.append(rerank_format)
        return np.zeros(len(texts))

    system = C.ChunkRAG(
        corpus, chunks, eye, embed_query_fn=lambda q: eye[0], rerank_fn=recording_rerank
    )
    system.rank("x", "it")
    assert formats[-1] == "official"
    system.rank("x", "it", rerank_format="v12")
    assert formats[-1] == "v12"
    question = {
        "qid": "q",
        "doc_id": "d0",
        "type": "puntuale",
        "lingua": "it",
        "question": "x",
        "answer_char_spans": [[0, 2]],
        "answer_text": "x",
        "header_text": None,
    }
    rows = C.eval_chunk_rag(corpus, [question], system, rerank_format="v12")
    assert rows[0]["system"] == "chunk_rag_v12" and formats[-1] == "v12"


def test_last_nonpad_with_right_and_left_padding():
    torch = pytest.importorskip("torch")
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    left = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    assert torch.equal(C._last_nonpad(hidden, right), torch.stack([hidden[0, 2], hidden[1, 3]]))
    assert torch.equal(C._last_nonpad(hidden, left), torch.stack([hidden[0, 3], hidden[1, 3]]))


def _rerank_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(C.QWEN_RERANK, local_files_only=True)
    except OSError as e:
        pytest.skip(f"reranker tokenizer not in cache: {e}")


def test_reranker_yes_no_ids():
    tok = _rerank_tokenizer()
    assert tok.convert_tokens_to_ids("yes") == 9693
    assert tok.convert_tokens_to_ids("no") == 2152


def test_official_format_truncates_only_document_preserving_prefix_and_suffix():
    tok = _rerank_tokenizer()
    pre = tok(C.PREFIX_OFFICIAL, add_special_tokens=False)["input_ids"]
    suf = tok(C.SUFFIX_OFFICIAL, add_special_tokens=False)["input_ids"]
    # Short document: no truncation; token IDs match full message
    ids, truncated = C._rerank_ids(tok, "hello", "short passage, numbers 42.")
    assert not truncated
    assert ids == tok(C._rerank_message("hello", "short passage, numbers 42."))["input_ids"]
    # Long document: truncated to fit MAX_LEN_RERANK while keeping prefix and suffix intact
    long_doc = " ".join(f"tok{i:05d}" for i in range(3000))
    ids, truncated = C._rerank_ids(tok, "question", long_doc)
    assert truncated and len(ids) <= C.MAX_LEN_RERANK
    assert ids[: len(pre)] == pre
    assert ids[-len(suf) :] == suf  # final logit stays at the answer token
    decoded = tok.decode(ids)
    assert "<Instruct>: " + C.INSTRUCT + "\n<Query>: question\n<Document>: tok00000" in decoded
    assert "tok02999" not in decoded  # document tail was truncated


def test_v12_format_truncation_preserves_suffix():
    tok = _rerank_tokenizer()
    msg, truncated = C._truncate_passage_v12(tok, "question", "pa00001 pa00002")
    assert not truncated and msg == C._rerank_message("question", "pa00001 pa00002", "v12")
    long_doc = " ".join(f"tok{i:05d}" for i in range(3000))
    msg, truncated = C._truncate_passage_v12(tok, "question", long_doc)
    assert truncated
    ids = tok(msg)["input_ids"]
    assert len(ids) <= C.MAX_LEN_RERANK
    suffix = tok("<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
    assert ids[-len(suffix) :] == suffix  # final logit stays at the answer token
    assert "Query: question\nPassage: tok00000" in msg


# ---------------------------------------------------------------------------
# (j) length-sorted batching: results return in original order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 4, 7, 100])
def test_by_length_restores_original_order(batch):
    rng = np.random.default_rng(1)
    texts = ["".join(rng.choice(list("abcd"), size=int(n))) for n in rng.integers(1, 60, 23)]

    def fn(chunk_batch):
        return np.array([[len(t), sum(map(ord, t)) % 1009] for t in chunk_batch], np.float32)

    expected = np.array([[len(t), sum(map(ord, t)) % 1009] for t in texts], np.float32)
    assert np.array_equal(C._by_length(texts, fn, batch), expected)


def test_by_length_empty():
    assert C._by_length([], lambda chunk_batch: np.zeros((len(chunk_batch), 2)), 4).shape == (0,)


# ---------------------------------------------------------------------------
# (k) validation, CPU defaults, counters
# ---------------------------------------------------------------------------


def test_chunk_rag_validates_shapes_and_normalizes():
    corpus = _corpus([_words(600)])
    chunks = C.build_chunks(corpus)
    with pytest.raises(ValueError):
        C.ChunkRAG(corpus, chunks, np.ones((3, 4)), embed_query_fn=None, rerank_fn=_fake_rerank)
    system = C.ChunkRAG(
        corpus,
        chunks,
        np.array([[3.0, 4.0], [0.0, 2.0]]),
        embed_query_fn=lambda q: np.array([0.0, 1.0]),
        rerank_fn=_fake_rerank,
    )
    assert np.allclose(np.linalg.norm(system.chunk_emb, axis=1), 1.0)
    assert [c[:3] for c in system.rank("x", "it", k_dense=2, rerank=False)] == [
        chunks[1],
        chunks[0],
    ]
    # Query dimension mismatch raises explicit error
    wrong_dim = C.ChunkRAG(
        corpus,
        chunks,
        np.eye(2, 3),
        embed_query_fn=lambda q: np.array([1.0, 0.0]),
        rerank_fn=_fake_rerank,
    )
    with pytest.raises(ValueError):
        wrong_dim.rank("x", "it", rerank=False)


def test_cpu_defaults_and_counters():
    for fn in (C.embed_queries, C.embed_chunks, C.rerank, C.embed_chunks_cached):
        assert inspect.signature(fn).parameters["device"].default == "cpu", fn.__name__
    assert inspect.signature(C.ChunkRAG).parameters["device"].default == "cpu"
    assert inspect.signature(C.rerank).parameters["rerank_format"].default == "official"
    assert inspect.signature(C.ChunkRAG.rank).parameters["rerank_format"].default == "official"
    assert inspect.signature(C.eval_chunk_rag).parameters["rerank_format"].default == "official"
    assert inspect.signature(C.embed_chunks_cached).parameters["dtype"].default is None
    assert C._dtype_for("cpu") == "float32" and C._dtype_for("cuda:0") == "float16"
    assert set(C.TRUNCATED) == {"chunk_embedder", "rerank_passages"}
    assert C.BUDGETS == [1024, 2048, 4096, 8192, 12288] and C.BUDGET == 2048
