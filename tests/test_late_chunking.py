"""``cr.eval.baselines.late_chunking``: windows, containment, pooling, ranking, cache, rows.

In these tests the model is mocked (one-hot vector per id, sentinel for special tokens) and
the tokenizer is word-based with HF-style offsets. The real jina tokenizer is used only for
tokenization (test d), and Qwen only for offsets. No real forward pass, GPU, or network.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cr.eval.baselines import late_chunking as LC
from cr.train import data as D
from cr.train import fast_eval as E

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures"
PREFIX = "Represent the document for retrieval: "  # as in V10 (retrieval.passage)
DIM = 5200  # one dim per word (id % (DIM - 1)) plus sentinel at the end
FAKE_SPECIALS = frozenset({0, 2, *range(900, 1000)})  # CLS, SEP, and FakeTok prefix

TEXT_A = (
    "Pluto is a dwarf planet in the solar system. It was discovered in 1930 by astronomer "
    "Tombaugh. In 2006 the International Astronomical Union reclassified it."
)
TEXT_B = "The table shows 2019 revenues and the code ZEBRA-42 for the primary supplier."


def word_id(word: str) -> int:
    return 1000 + zlib.crc32(word.encode("utf-8")) % 4096


class FakeTok:
    """Word tokenizer with HF-style offsets: CLS=0 and SEP=2 with offset (0, 0).

    Task-prefix words get ids 900+k (sentinel); other words get ``word_id``.
    """

    name_or_path = "fake/words"

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=True):
        lp = len(PREFIX) if text.startswith(PREFIX) else 0
        ids, offs, k = [], [], 0
        for m in re.finditer(r"\S+", text):
            if m.end() <= lp:
                ids.append(900 + k)
                k += 1
            else:
                ids.append(word_id(m.group()))
            offs.append((m.start(), m.end()))
        if add_special_tokens:
            ids, offs = [0, *ids, 2], [(0, 0), *offs, (0, 0)]
        return {"input_ids": ids, "offset_mapping": offs}


class FakeModel:
    """Same interface as ``LC.EncoderModel``. Each token is one-hot on ``id % (dim - 1)``;
    ids in ``specials`` carry a huge sentinel in the last dim so any leak of special or
    prefix tokens into pooling is immediately caught."""

    name = "fake/jina"
    revision = "rev-test"
    passage_prefix = PREFIX

    def __init__(self, dim: int = DIM, specials: frozenset = FAKE_SPECIALS):
        self.dim = dim
        self.specials = specials
        self.forwards: list[tuple[list[int], str]] = []
        self.encode_calls: list[tuple[list[str], str]] = []

    def _vec(self, i: int) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        if i in self.specials:
            v[-1] = 1e6
        else:
            v[i % (self.dim - 1)] = 1.0
        return v

    def token_embeddings(self, ids, task):
        self.forwards.append((list(ids), task))
        return np.stack([self._vec(int(i)) for i in ids])

    def encode(self, texts, task):
        self.encode_calls.append((list(texts), task))
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for m in re.finditer(r"\S+", t):
                v += self._vec(word_id(m.group()))
            out.append(v / max(float(np.linalg.norm(v)), 1e-9))
        return np.stack(out)


def corpus_from_offsets(tmp_path, texts: dict[str, str], offsets: list[np.ndarray]) -> E.DevCorpus:
    doc_ids = list(texts)
    bounds = [0]
    for off in offsets:
        bounds.append(bounds[-1] + len(off))
    return E.DevCorpus(
        tmp_path,
        doc_ids,
        np.asarray(bounds, dtype=np.int64),
        [np.asarray(o, dtype=np.int32).reshape(-1, 2) for o in offsets],
        np.zeros(bounds[-1], dtype=bool),
        dict(texts),
    )


def corpus_of(tmp_path, texts: dict[str, str]) -> E.DevCorpus:
    """Qwen-style offsets: one token per word, no leading spaces."""
    offsets = [[m.span() for m in re.finditer(r"\S+", texts[d])] for d in texts]
    return corpus_from_offsets(tmp_path, texts, offsets)


def grouped_pieces(corpus, k: int) -> list[tuple[int, int, int]]:
    out = []
    for di in range(len(corpus.doc_ids)):
        base = int(corpus.bounds[di])
        n = int(corpus.bounds[di + 1]) - base
        out.extend((di, base + a, base + min(a + k, n)) for a in range(0, n, k))
    return out


def expected_from_tokens(model: FakeModel, tokens, cs: int, ce: int):
    """Oracle: L2-normalized mean of tokens ``(start, end, id)`` inside ``[cs, ce)``."""
    vs = [model._vec(i) for s, e, i in tokens if s < e and cs <= s and e <= ce]
    if not vs:
        return None
    v = np.mean(np.stack(vs), axis=0)
    return v / np.linalg.norm(v)


def word_tokens(text: str):
    return [(m.start(), m.end(), word_id(m.group())) for m in re.finditer(r"\S+", text)]


# ---------------------------------------------------------------------------
# (a) windows
# ---------------------------------------------------------------------------


def test_windows_cover_every_piece_and_respect_max_tokens():
    fixed = 2 + 5  # CLS, SEP, and task prefix
    wins = LC.doc_windows(20000, 8192, 1024, fixed_tokens=fixed)
    assert len(wins) == 3
    assert wins[0][0] == 0 and wins[-1][1] == 20000
    assert all((e - s) + fixed <= 8192 for s, e in wins)
    for (s1, e1), (s2, _) in zip(wins, wins[1:], strict=False):
        assert s1 < s2 and e1 - s2 >= 1024  # overlap at least 1024
    rng = np.random.default_rng(0)
    pieces = []
    for _ in range(2000):
        a = int(rng.integers(0, 20000 - 300))
        pieces.append((a, a + int(rng.integers(1, 300))))
    for (a, b), k in zip(pieces, LC.assign_windows(pieces, wins), strict=True):
        s, e = wins[k]
        assert s <= a and b <= e


def test_windows_short_doc_and_invalid_params():
    assert LC.doc_windows(10, 8192, 1024) == [(0, 10)]
    assert LC.doc_windows(0) == []
    with pytest.raises(ValueError):
        LC.doc_windows(10, 100, 100)  # overlap >= window
    with pytest.raises(ValueError):
        LC.doc_windows(10, 100, 10, fixed_tokens=95)


# ---------------------------------------------------------------------------
# (c) most centered window
# ---------------------------------------------------------------------------


def test_assign_window_picks_most_centered():
    wins = [(0, 8182), (7158, 12000)]
    assigned = LC.assign_windows([(7200, 7250), (8000, 8050), (7170, 7180), None, (7000, 7010)], wins)
    assert assigned == [0, 1, 0, None, 0]
    # Tie breaks to first window
    assert LC.assign_windows([(40, 60)], [(0, 100), (0, 100)]) == [0]
    # Piece fitting in no window raises ValueError
    with pytest.raises(ValueError):
        LC.assign_windows([(50, 150)], [(0, 100)])


# ---------------------------------------------------------------------------
# (b) pooling: exact mean of tokens inside piece, without prefix or specials
# ---------------------------------------------------------------------------


def test_pooling_is_exact_mean_without_prefix_or_specials(tmp_path):
    corpus = corpus_of(tmp_path, {"a": TEXT_A})
    pieces = grouped_pieces(corpus, 3)
    m = FakeModel()
    mat, pz = LC.index_document(0, corpus, m, FakeTok(), pieces=pieces)
    assert mat.shape == (len(pieces), DIM) and pz == pieces
    toks = word_tokens(TEXT_A)
    for p, (_, a, b) in enumerate(pz):
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        np.testing.assert_allclose(mat[p], expected_from_tokens(m, toks, cs, ce), atol=1e-6)
    # Single forward: [CLS] + prefix + text + [SEP], passage task
    assert len(m.forwards) == 1
    ids, task = m.forwards[0]
    assert task == "retrieval.passage"
    assert ids[0] == 0 and ids[-1] == 2
    assert ids[1:6] == [900, 901, 902, 903, 904]
    assert len(ids) == 2 + 5 + len(toks)


def test_pooling_across_multiple_windows_uses_right_positions(tmp_path):
    text = " ".join(f"w{k}" for k in range(120))
    corpus = corpus_of(tmp_path, {"a": text})
    pieces = grouped_pieces(corpus, 5)
    m = FakeModel()
    mat, pz = LC.index_document(
        0, corpus, m, FakeTok(), pieces=pieces, max_tokens=40, overlap=8
    )
    assert len(m.forwards) > 3
    assert all(len(ids) <= 40 for ids, _ in m.forwards)
    toks = word_tokens(text)
    for p, (_, a, b) in enumerate(pz):
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        exp = expected_from_tokens(m, toks, cs, ce)
        np.testing.assert_allclose(mat[p], exp, atol=1e-6)


def test_long_document_with_real_8192_limit(tmp_path):
    text = " ".join(f"word{k % 997}" for k in range(20000))
    corpus = corpus_of(tmp_path, {"long": text})
    pieces = grouped_pieces(corpus, 12)
    m = FakeModel(dim=8, specials=frozenset({0, 2, *range(900, 1000)}))
    mat, pz = LC.index_document(0, corpus, m, FakeTok(), pieces=pieces)
    assert len(m.forwards) == 3
    assert all(len(ids) <= 8192 for ids, _ in m.forwards)
    assert all(ids[0] == 0 and ids[-1] == 2 for ids, _ in m.forwards)
    assert all(task == "retrieval.passage" for _, task in m.forwards)
    # Oracle every 37th piece: each piece fits whole inside a window
    toks = word_tokens(text)
    for p in range(0, len(pz), 37):
        _, a, b = pz[p]
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        np.testing.assert_allclose(mat[p], expected_from_tokens(m, toks, cs, ce), atol=1e-6)


# ---------------------------------------------------------------------------
# Pieces without jina tokens, ranking, query embedding
# ---------------------------------------------------------------------------


def test_piece_without_tokens_has_zero_row_and_is_never_returned(tmp_path):
    text = "one   two"
    corpus = corpus_from_offsets(tmp_path, {"d": text}, [[(0, 3), (3, 6), (6, 9)]])
    pieces = [(0, 0, 1), (0, 1, 2), (0, 2, 3)]  # second piece covers spaces only
    m = FakeModel()
    mat, pz = LC.index_document(0, corpus, m, FakeTok(), pieces=pieces)
    assert np.all(mat[1] == 0)
    np.testing.assert_allclose(np.linalg.norm(mat[[0, 2]], axis=1), 1.0, atol=1e-6)
    out = LC.rank_pieces(np.ones(DIM, dtype=np.float32), mat, pz)
    assert {(d, a, b) for d, a, b, _ in out} == {(0, 0, 1), (0, 2, 3)}
    # Document with no pieces: no forward pass
    mat0, pz0 = LC.index_document(0, corpus, m, FakeTok(), pieces=[])
    assert mat0.shape == (0, DIM) and pz0 == []


def test_rank_pieces_excludes_zero_sorts_and_keeps_negatives():
    matrix = np.array([[1, 0], [0, 0], [-1, 0], [0.6, 0.8], [1, 0]], dtype=np.float32)
    pieces = [(0, 0, 3), (0, 3, 6), (1, 0, 3), (1, 3, 6), (1, 6, 9)]
    out = LC.rank_pieces(np.array([1, 0], dtype=np.float32), matrix, pieces, top_k=10)
    # Row 1 (zero) never returned; cosine -1 still included; ties break by smaller index
    assert [x[:3] for x in out] == [(0, 0, 3), (1, 6, 9), (1, 3, 6), (1, 0, 3)]
    assert all(x[:3] != (0, 3, 6) for x in out)
    assert LC.rank_pieces(np.array([1, 0]), matrix, pieces, top_k=2)[1][:3] == (1, 6, 9)
    assert LC.rank_pieces(np.array([1, 0]), np.zeros((0, 2)), []) == []


def test_embed_queries_calls_encode_without_extra_prefix(tmp_path):
    m = FakeModel()
    v = LC.embed_queries(["code ZEBRA-42", "planet"], m, FakeTok())
    assert m.encode_calls == [(["code ZEBRA-42", "planet"], "retrieval.query")]
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_tokenization_separates_prefix_and_text():
    dt = LC.tokenize_doc_jina(FakeTok(), PREFIX, TEXT_B)
    words = [m.group() for m in re.finditer(r"\S+", TEXT_B)]
    assert dt.prefix == [900, 901, 902, 903, 904]
    assert dt.text_ids == [word_id(p) for p in words]
    assert [TEXT_B[s:e] for s, e in zip(dt.ts, dt.te, strict=True)] == words
    assert dt.cls == 0 and dt.sep == 2


# ---------------------------------------------------------------------------
# (d) Qwen offsets -> chars -> jina tokens on real text (accents, newlines)
# ---------------------------------------------------------------------------

ACCENT_TEXT = "Città e perché: n° 3 €, «fine».\n\nNuova riga — ‘virgolette’ e Ångström.\n"


@pytest.fixture(scope="module")
def qwen_tok():
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    except (OSError, ValueError, ImportError) as e:
        pytest.skip(f"Qwen tokenizer not in local cache: {e}")


@pytest.fixture(params=["real_jina", "fake"])
def tok_jina(request):
    if request.param == "fake":
        return FakeTok()
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            "jinaai/jina-embeddings-v3", trust_remote_code=True, local_files_only=True
        )
    except (OSError, ValueError, ImportError) as e:
        pytest.skip(f"jina tokenizer not in local cache: {e}")


def test_qwen_jina_offsets_aligned_on_real_text(qwen_tok, tok_jina, tmp_path):
    d = json.loads((FIXTURE / "doc6k.json").read_text(encoding="utf-8"))
    raw_text = d.get("text") if "text" in d else d["testo"]
    text = raw_text + "\n" + ACCENT_TEXT
    _, off_q = D.tokenize_document(qwen_tok, text)
    corpus = corpus_from_offsets(tmp_path, {"doc6k": text}, [off_q])
    pieces = grouped_pieces(corpus, 96)  # 96-token Qwen groups, matching E
    real = not isinstance(tok_jina, FakeTok)
    model = FakeModel(specials=frozenset({0, 2}) if real else FAKE_SPECIALS)

    dt = LC.tokenize_doc_jina(tok_jina, PREFIX, text)
    # Independent reference: raw offsets, whitespace trimmed, relative to body text
    lp = len(PREFIX)
    enc = tok_jina(PREFIX + text, return_offsets_mapping=True, add_special_tokens=True)
    ref_ts, ref_te, ref_ids = [], [], []
    for i in range(1, len(enc["input_ids"]) - 1):
        s, e = (int(x) for x in enc["offset_mapping"][i])
        if s < lp:  # prefix token
            continue
        while s < e and (PREFIX + text)[s].isspace():
            s += 1
        while e > s and (PREFIX + text)[e - 1].isspace():
            e -= 1
        ref_ts.append(s - lp)
        ref_te.append(max(e, s) - lp)
        ref_ids.append(int(enc["input_ids"][i]))
    assert list(dt.ts) == ref_ts and list(dt.te) == ref_te
    assert dt.text_ids == ref_ids

    ts, te = np.asarray(ref_ts), np.asarray(ref_te)
    non_space = np.array([not c.isspace() for c in text])
    lost = 0
    tokens_per_piece = []
    for _, a, b in pieces:
        cs = int(corpus.offsets[0][a, 0])
        ce = int(corpus.offsets[0][b - 1, 1])
        inside = [j for j in range(len(ts)) if cs <= ts[j] and te[j] <= ce and te[j] > ts[j]]
        tokens_per_piece.append(inside)
        # Every non-space char not covered by an inner token must lie in a boundary-crossing token
        covered = np.zeros(len(text), dtype=bool)
        for j in inside:
            covered[ts[j] : te[j]] = True
        for p in range(cs, ce):
            if non_space[p] and not covered[p]:
                lost += 1
                assert any(ts[j] <= p < te[j] and j not in inside for j in range(len(ts))), (
                    f"char {p} lost without boundary token"
                )
    assert lost < len(pieces) * 4  # minor boundary losses only

    mat, pz = LC.index_document(
        0, corpus, model, tok_jina, pieces=pieces, max_tokens=512, overlap=192
    )
    assert len(model.forwards) > 5
    assert all(len(ids) <= 512 for ids, _ in model.forwards)
    assert all(ids[1 : 1 + len(dt.prefix)] == dt.prefix for ids, _ in model.forwards)
    for p, inside in enumerate(tokens_per_piece):
        if not inside:
            assert np.all(mat[p] == 0)
            continue
        exp = expected_from_tokens(
            model,
            [(ref_ts[j], ref_te[j], ref_ids[j]) for j in range(len(ref_ts))],
            *_char_span(corpus, pieces[p]),
        )
        np.testing.assert_allclose(mat[p], exp, atol=1e-5)


def _char_span(corpus, piece):
    _, a, b = piece
    return int(corpus.offsets[0][a, 0]), int(corpus.offsets[0][b - 1, 1])


# ---------------------------------------------------------------------------
# (e) cache
# ---------------------------------------------------------------------------


def test_cache_skips_recompute_and_uses_local_key(tmp_path):
    texts = {"a": TEXT_A, "b": TEXT_B}
    corpus = corpus_of(tmp_path, texts)
    pieces = grouped_pieces(corpus, 4)
    cache = tmp_path / "cache"
    m = FakeModel(dim=64)
    mat1, p1 = LC.index_document(0, corpus, m, FakeTok(), pieces=pieces, cache_dir=cache)
    fwd = len(m.forwards)
    assert fwd >= 1 and len(list(cache.glob("*.npz"))) == 1
    mat2, p2 = LC.index_document(0, corpus, m, FakeTok(), pieces=pieces, cache_dir=cache)
    assert len(m.forwards) == fwd  # from cache, zero forwards
    np.testing.assert_array_equal(mat1, mat2)
    assert p1 == p2

    # Extra document prepended: different global indices, same local spans -> same cache key
    corpus2 = corpus_of(tmp_path, {"zero": "one two three", **texts})
    pieces2 = grouped_pieces(corpus2, 4)
    mat3, p3 = LC.index_document(1, corpus2, m, FakeTok(), pieces=pieces2, cache_dir=cache)
    assert len(m.forwards) == fwd
    np.testing.assert_array_equal(mat1, mat3)
    assert p3 == [p for p in pieces2 if p[0] == 1]

    # Different params: new key, recomputes
    LC.index_document(0, corpus, m, FakeTok(), pieces=pieces, cache_dir=cache, overlap=512)
    assert len(m.forwards) > fwd
    assert len(list(cache.glob("*.npz"))) == 2

    # Different text: new key
    corpus_c = corpus_of(tmp_path, {"a": TEXT_A + " More."})
    fwd2 = len(m.forwards)
    pieces_c = grouped_pieces(corpus_c, 4)
    LC.index_document(0, corpus_c, m, FakeTok(), pieces=pieces_c, cache_dir=cache)
    assert len(m.forwards) > fwd2


# ---------------------------------------------------------------------------
# (f) metric rows
# ---------------------------------------------------------------------------


def test_eval_rows_format_and_retrieval(tmp_path):
    texts = {
        "d1": "Pluto is a dwarf planet in the solar system. Discovered in 1930.",
        "d2": "The table shows 2019 revenues and the code ZEBRA-42 for the supplier.",
    }
    corpus = corpus_of(tmp_path, texts)
    pieces = grouped_pieces(corpus, 6)
    i2 = texts["d2"].index("ZEBRA-42")
    i1 = texts["d1"].index("dwarf")
    questions = [
        {
            "qid": "q1",
            "doc_id": "d2",
            "question": "code ZEBRA-42",
            "type": "puntuale",
            "lingua": "it",
            "answer_char_spans": [[i2, i2 + len("ZEBRA-42")]],
        },
        {
            "qid": "q2",
            "doc_id": "d1",
            "question": "dwarf planet",
            "type": "puntuale",
            "lingua": "it",
            "answer_char_spans": [[i1, i1 + len("dwarf planet")]],
        },
    ]
    rows = LC.eval_late_chunking(
        corpus, questions, "late_chunking", model=FakeModel(), tokenizer=FakeTok(), pieces=pieces
    )
    assert [r["qid"] for r in rows] == ["q1", "q2"]
    assert all(r["system"] == "late_chunking" for r in rows)
    budgets = [1024, 2048, 4096, 8192, 12288]
    expected_keys = (
        set(E._base(questions[0], "x"))
        | set(E._metrics_row([], corpus, questions[0], budgets, 2048))
        | {"latency_ms"}
    )
    assert set(rows[0]) - {"corpus_index_seconds"} == expected_keys
    assert "corpus_index_seconds" in rows[0] and "corpus_index_seconds" not in rows[1]
    for name in ("1K", "2K", "4K", "8K", "12K"):
        assert f"recall@{name}" in rows[0]
    assert all(r["recall"] == 1.0 and r["gold_rank"] == 1 for r in rows)
    assert all(0.0 <= r["coverage"] <= 1.0 and r["latency_ms"] >= 0 for r in rows)
    assert all(r["n_windows"] <= LC.TOP_K for r in rows)


# ---------------------------------------------------------------------------
# Cascading loader (mocked: no real model, no GPU, no network)
# ---------------------------------------------------------------------------


class _FakeLoadedModel:
    """Mock loaded model: parameter dtype reflects simulated loading."""

    def __init__(self, dtype):
        import torch

        self._p = torch.zeros(2, dtype=dtype)
        self.config = SimpleNamespace(hidden_size=8, _commit_hash="fake-rev")
        self._task_instructions = {LC.TASK_PASSAGE: PREFIX}
        self._adaptation_map = {LC.TASK_PASSAGE: 1}
        self.events: list[str] = []

    def to(self, device):
        self.events.append(f"to:{device}")
        return self

    def eval(self):
        self.events.append("eval")
        return self

    def half(self):
        self.events.append("half")
        self._p = self._p.half()
        return self

    def float(self):
        self.events.append("float")
        self._p = self._p.float()
        return self

    def parameters(self):
        return [self._p]


class _FakeAutoModel:
    """Mock ``from_pretrained``: raises TypeError while ``fails(kwargs)`` is True."""

    def __init__(self, fails, loaded_dtype):
        self.fails = fails
        self.loaded_dtype = loaded_dtype
        self.calls: list[dict] = []
        self.last: _FakeLoadedModel | None = None

    def from_pretrained(self, name, **kwargs):
        assert name == LC.MODEL
        self.calls.append(kwargs)
        if self.fails(kwargs):
            raise TypeError("attribute name must be string, not 'torch.dtype'")
        self.last = _FakeLoadedModel(self.loaded_dtype)
        return self.last


class _FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(name, **kwargs):
        assert name == LC.MODEL and kwargs.get("local_files_only") is True
        return "fake-tokenizer"


def _mount_loader(monkeypatch, auto_model):
    import transformers

    monkeypatch.setattr(transformers, "AutoModel", auto_model)
    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeAutoTokenizer)


def test_dtype_cascade_falls_back_to_string_variant(monkeypatch):
    import torch

    # As in remote code: torch.dtype in "dtype" fails, string "float32" succeeds
    auto = _FakeAutoModel(lambda kw: "dtype" in kw, torch.float32)
    _mount_loader(monkeypatch, auto)
    jm, tok = LC.load_jina("cpu")
    assert tok == "fake-tokenizer"
    assert [sorted(kw) for kw in auto.calls] == [
        ["dtype", "local_files_only", "trust_remote_code"],
        ["local_files_only", "torch_dtype", "trust_remote_code"],
    ]
    assert auto.calls[1]["torch_dtype"] == "float32"
    assert all(kw["trust_remote_code"] is True for kw in auto.calls)
    assert jm.load_dtype == "torch_dtype='float32'"
    assert len(jm.load_errors) == 1
    assert jm.load_errors[0].startswith("dtype=float32: TypeError")
    # Already fp32 on cpu: no cast; single to and single eval
    assert auto.last.events == ["to:cpu", "eval"]
    assert jm.passage_prefix == PREFIX and jm.dim == 8
    assert jm.revision == "fake-rev"


def test_cascade_aligns_dtype_when_loaded_fp16_on_cpu(monkeypatch):
    import torch

    # First three variants fail, last ({}) loads in fp16
    def fails(kw):
        return "dtype" in kw or "torch_dtype" in kw

    auto = _FakeAutoModel(fails, torch.float16)
    _mount_loader(monkeypatch, auto)
    jm, _ = LC.load_jina("cpu")
    assert jm.load_dtype == "default"
    assert len(auto.calls) == 4 and auto.calls[-1] == {
        "trust_remote_code": True,
        "local_files_only": True,
    }
    assert len(jm.load_errors) == 3
    assert auto.last.events == ["to:cpu", "float", "eval"]
    assert auto.last._p.dtype == torch.float32


def test_cascade_raises_when_all_variants_fail(monkeypatch):
    _mount_loader(monkeypatch, _FakeAutoModel(lambda kw: True, None))
    with pytest.raises(RuntimeError, match="no loading variant succeeded"):
        LC.load_jina("cpu")


def test_align_dtype_on_cuda_casts_to_fp16_without_touching_gpu():
    import torch

    # Mock objects: cuda flag only selects cast method, no tensor moves to GPU
    fp32 = _FakeLoadedModel(torch.float32)
    LC._align_dtype(fp32, cuda=True)
    assert fp32.events == ["half"]
    fp16 = _FakeLoadedModel(torch.float16)
    LC._align_dtype(fp16, cuda=True)
    assert fp16.events == []
