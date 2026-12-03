"""``cr.train.fast_eval`` and ``cr.train.hidden``: smoothing, peaks, budgets, coverage, BM25, runs."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cr.eval.bootstrap import decide, paired_bootstrap  # noqa: E402
from cr.train import data as D  # noqa: E402
from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402


class FakeTok:
    name_or_path = "fake"
    _RE = re.compile(r"[ \t]*\n+|[ \t]*\S+")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = list(self._RE.finditer(text))
        out = {"input_ids": [(hash(m.group()) % 997) for m in pieces]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in pieces]
        return out


class FakeHead(torch.nn.Module):
    """Same interface as IndexerHead (keys, queries, score); identity projection."""

    def __init__(self, d: int, sign: float = 1.0):
        super().__init__()
        self.Wk = torch.nn.Parameter(torch.eye(d), requires_grad=False)
        self.Wq = torch.nn.Parameter(torch.eye(d), requires_grad=False)
        self.sign = sign

    def keys(self, h):
        return h @ self.Wk

    def queries(self, h):
        return (h @ self.Wq)[:, None, :], torch.full((h.shape[0], 1), self.sign)

    def score(self, q, w, k):
        s = torch.einsum("tjd,sd->tjs", q, k).relu()
        return (w[:, :, None] * s).sum((0, 1))


def test_token_char_spans_and_all_spans():
    from types import SimpleNamespace

    corpus = SimpleNamespace(
        doc_ids=["doc"],
        bounds=np.array([0, 4]),
        offsets=[np.array([[0, 10], [10, 11], [11, 12], [12, 13]], dtype=np.int32)],
    )
    q = {"doc_id": "doc", "answer_char_spans": [[0, 12], [12, 13]]}
    r = E._metrics_row([(0, 0, 1)], corpus, q, [2], 2)
    assert r["recall@2"] == 1
    assert r["recall_token_first@2"] == 0
    r = E._metrics_row([(0, 0, 2)], corpus, q, [2], 2)
    assert r["recall_token_first@2"] == 1
    assert r["recall_token_every_span@2"] == 0


def test_coverage_does_not_double_count_shared_char():
    from types import SimpleNamespace

    corpus = SimpleNamespace(bounds=[0, 2], offsets=[np.array([[0, 1], [0, 1]])])
    intervals = [(0, 0, 1), (0, 1, 2)]
    assert E.gold_coverage(intervals, corpus, 0, [(0, 1)]) == 1.0


# ---------------------------------------------------------------------------
# Window plan for hidden_dev
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 99, 100, 101, 250, 1000])
def test_window_plan_has_no_gaps_or_duplicates(n):
    plan = H.window_plan(n, 100, 20)
    kept = np.zeros(n, int)
    for start, end, keep in plan:
        assert 0 <= start <= keep <= end <= n and end - start <= 100
        kept[keep:end] += 1
    assert (kept == 1).all()
    if n <= 100:
        assert plan == [(0, n, 0)]
    else:  # windows overlap by 20 tokens and only the non-overlapping suffix is kept
        assert all(plan[i + 1][0] == plan[i][1] - 20 for i in range(len(plan) - 1))
    assert H.window_plan(0, 100, 20) == []
    with pytest.raises(ValueError):
        H.window_plan(10, 20, 20)


def test_bf16_round_trip(tmp_path):
    x = torch.randn(7, 16).bfloat16()
    bits = H.from_torch_bf16(x)
    assert bits.dtype == np.uint16
    H.write_npy_atomic(tmp_path / "a.npy", bits)
    y = H.to_torch_bf16(H.read_hidden(tmp_path, "a"))
    assert y.dtype == torch.bfloat16 and torch.equal(x, y)


# ---------------------------------------------------------------------------
# Smoothing, peaks, budgets
# ---------------------------------------------------------------------------


def _ref_smooth(x, valid, bounds, width):
    r = width // 2
    out = np.full(len(x), -np.inf)
    for d in range(len(bounds) - 1):
        s, e = bounds[d], bounds[d + 1]
        for i in range(s, e):
            if not valid[i]:
                continue
            a, b = max(i - r, s), min(i + width - 1 - r, e - 1)
            v = [x[j] for j in range(a, b + 1) if valid[j]]
            out[i] = np.mean(v)
    return out


@pytest.mark.parametrize("width", [1, 5, 15])
def test_smooth_matches_naive_reference(width):
    rng = np.random.default_rng(0)
    bounds = np.array([0, 40, 41, 100])
    x = rng.normal(size=100).astype(np.float32)
    valid = rng.random(100) > 0.2
    lo, hi = E.smoothing_indices(bounds, width, "cpu")
    sm = E.smooth_scores(torch.from_numpy(x), torch.from_numpy(valid), lo, hi).numpy()
    ref = _ref_smooth(x, valid, bounds, width)
    assert np.array_equal(np.isinf(sm), np.isinf(ref))
    assert np.allclose(sm[~np.isinf(sm)], ref[~np.isinf(ref)], atol=1e-5)


def test_smooth_never_crosses_docs_and_drops_excluded():
    bounds = np.array([0, 10, 20])
    x = torch.cat([torch.zeros(10), torch.full((10,), 100.0)])
    valid = torch.ones(20, dtype=torch.bool)
    valid[3] = False
    lo, hi = E.smoothing_indices(bounds, 15, "cpu")
    sm = E.smooth_scores(x, valid, lo, hi)
    assert torch.all(sm[:10][valid[:10]] == 0)  # doc at 100 does not bleed into first doc
    assert torch.all(sm[10:] == 100)
    assert sm[3] == -math.inf


def test_pick_windows_nms_edges_and_short_docs():
    bounds = np.array([0, 300, 310, 600])
    sm = torch.zeros(600)
    sm[100] = 5.0
    sm[130] = 4.9  # within 96 tokens of first peak: suppressed
    sm[250] = 4.0
    sm[2] = 3.0  # near edge: window shifts inside doc
    sm[305] = 2.0  # 10-token doc: whole document
    sm[590] = 1.0
    wins = E.pick_windows(sm, bounds, 96, 10)
    positions = [(d, a, b) for d, a, b, _ in wins[:5]]
    assert positions[0] == (0, 52, 148) and positions[1] == (0, 202, 298)
    assert [v for *_, v in wins[:3]] == [5.0, 4.0, 3.0]
    assert (0, 0, 96) in positions  # peak at 2 -> window [0, 96)
    assert (1, 300, 310) in positions
    assert all(b - a <= 96 for _, a, b, _ in wins)
    # Peak at 130 (30 tokens from first) is suppressed: no window centered near it
    assert not any(d == 0 and 130 - 20 < (a + b) // 2 < 130 + 20 for d, a, b, _ in wins)
    # All -inf: no windows
    assert E.pick_windows(torch.full((600,), -math.inf), bounds, 96, 5) == []


def test_apply_budget_overlaps_and_truncation():
    # Two overlapping windows: shared tokens counted once
    iv = E.apply_budget([(0, 0, 100, 1.0), (0, 50, 150, 0.9)], budget=1000)
    assert sum(b - a for _, a, b in iv) == 150
    # Truncation on the last unit: 100 + 20
    iv = E.apply_budget([(0, 0, 100, 1.0), (0, 500, 600, 0.9), (1, 0, 100, 0.8)], budget=120)
    assert sum(b - a for _, a, b in iv) == 120
    assert iv[0] == (0, 0, 100) and iv[1] == (0, 540, 560)  # truncated unit stays centered
    assert E.apply_budget([], 10) == []
    # Exact budget: no extra window
    iv = E.apply_budget([(0, 0, 100, 1.0), (0, 200, 300, 0.9)], budget=100)
    assert iv == [(0, 0, 100)]


def _manual_corpus(offsets_per_doc):
    bounds = np.cumsum([0] + [len(o) for o in offsets_per_doc]).astype(np.int64)
    return E.DevCorpus(
        hidden_dir=None,
        doc_ids=[f"d{i}" for i in range(len(offsets_per_doc))],
        bounds=bounds,
        offsets=offsets_per_doc,
        excluded=np.zeros(int(bounds[-1]), bool),
        texts={},
    )


def test_char_coverage():
    off = np.array([(i * 10, i * 10 + 10) for i in range(50)], dtype=np.int32)  # 10 chars/token
    c = _manual_corpus([off, off])
    gold = [(100, 200)]  # tokens 10..19 of doc 0
    assert E.gold_coverage([(0, 10, 20)], c, 0, gold) == 1.0
    assert E.gold_coverage([(0, 10, 15)], c, 0, gold) == 0.5
    assert E.gold_coverage([(0, 12, 14), (0, 15, 17)], c, 0, gold) == 0.4
    assert E.gold_coverage([(1, 60, 70)], c, 0, gold) == 0.0  # window from another doc
    # Second doc: token indices are global (offset 50)
    assert E.gold_coverage([(1, 60, 70)], c, 1, gold) == 1.0
    # Multiple spans (header): coverage over total characters
    assert E.gold_coverage([(0, 10, 20)], c, 0, [(100, 200), (0, 100)]) == 0.5


# ---------------------------------------------------------------------------
# Mini corpus: perfect score gives recall 1
# ---------------------------------------------------------------------------


def _make_text(n_par: int, seed: int):
    rng = np.random.default_rng(seed)
    parts, pars, pos = [], [], 0
    for i in range(n_par):
        if i % 10 == 0:
            m = f"[[page {i // 10 + 1}]]\n"
            parts.append(m)
            pos += len(m)
        p = " ".join(f"par{seed}x{i}x{int(x)}" for x in rng.integers(0, 30, 40))
        pars.append((pos, pos + len(p), p))
        parts.append(p + "\n\n")
        pos += len(p) + 2
    return "".join(parts), pars


@pytest.fixture()
def mini(tmp_path):
    """3 docs of ~1,800 tokens, 6 questions (2 per doc), one-hot hidden states on gold."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ext, hid = tmp_path / "extracted", tmp_path / "hidden"
    hid.mkdir()
    tok = FakeTok()
    questions, gold_per_doc = [], {}
    d_feat = 7  # 6 questions + 1 spare
    k = 0
    for di in range(3):
        name = f"doc{di}"
        text, pars = _make_text(45, seed=di)
        (ext / name).mkdir(parents=True)
        (ext / name / "text.txt").write_bytes(text.replace("\n", "\r\n").encode())
        ids, off = D.tokenize_document(tok, text)
        h = np.zeros((len(ids), d_feat), dtype=np.float32)
        golds = []
        for j, ip in enumerate((12, 31)):
            a, b, p = pars[ip]
            words = p.split(" ")
            ans = " ".join(words[5:11])
            ca = a + p.index(ans)
            sp = [[ca, ca + len(ans)]]
            qtype = "puntuale"
            if j == 1:  # table: header is a second distant span
                sp.append([pars[ip - 5][0], pars[ip - 5][0] + 10])
                qtype = "tabella"
            s0, s1 = D.span_to_tokens(off, *sp[0])
            h[s0:s1, k] = 1.0
            questions.append(
                {
                    "qid": f"q{k}",
                    "doc_id": name,
                    "type": qtype,
                    "lingua": "it" if k % 2 == 0 else "en",
                    "question": ans,
                    "answer_char_spans": sp,
                    "answer_text": ans,
                    "header_text": None,
                }
            )
            golds.append((s0, s1))
            k += 1
        gold_per_doc[name] = golds
        H.write_npy_atomic(hid / f"{name}.npy", H.from_torch_bf16(torch.from_numpy(h).bfloat16()))
        H.write_npy_atomic(hid / f"{name}.offsets.npy", off.astype(np.int32))
        # blocks.parquet: one block per paragraph + one figure without text
        cs = [a for a, _, _ in pars] + [-1]
        ce = [b for _, b, _ in pars] + [-1]
        pq.write_table(pa.table({"char_start": cs, "char_end": ce}), ext / name / "blocks.parquet")
    hq = {}
    for i, q in enumerate(questions):
        v = torch.zeros(5, d_feat)
        v[:, i] = 1.0  # all question tokens point to the question's feature
        v[0, :] = 0.0
        v[0, (i + 1) % 6] = 1.0  # template token must NOT influence scoring
        hq[q["qid"]] = (v.bfloat16(), 1)
    return ext, hid, questions, hq


KW = dict(budget=64, smoothing=5, window=32, extra_budgets=(32, 128), device="cpu")


def test_perfect_score_gives_recall_1(mini):
    ext, hid, questions, hq = mini
    rows = E.evaluate(FakeHead(7), hid, questions, question_hidden=hq, extracted=ext, **KW)
    assert len(rows) == 6
    assert all(r["recall"] == 1.0 and r["coverage"] == 1.0 for r in rows)
    assert all(r["gold_rank"] == 1 for r in rows)
    assert {r["system"] for r in rows} == {"head"}
    # Under 64-token budget: two 32-token windows; 32-token budget: only one
    assert all(r["recall@32"] == 1.0 and r["n_returned_tokens"] == 64 for r in rows)
    # Coverage with header (second span) applies to tables only and stays < 1
    tab = [r for r in rows if r["type"] == "tabella"]
    assert all(r["coverage_with_header"] < 1.0 for r in tab)
    assert all(r["coverage_with_header"] == 1.0 for r in rows if r["type"] == "puntuale")


def test_inverted_score_gives_recall_0_and_template_is_ignored(mini):
    ext, hid, questions, hq = mini
    rows = E.evaluate(FakeHead(7, sign=-1.0), hid, questions, question_hidden=hq, extracted=ext, **KW)
    assert all(r["recall"] == 0.0 for r in rows)
    # q0's template points to feature 1 (gold of q1): if counted, q0 would hit q1's gold
    r0 = E.evaluate(FakeHead(7), hid, questions[:1], question_hidden=hq, extracted=ext, **KW)[0]
    assert r0["coverage"] == 1.0


def test_random_head_is_reproducible_and_distinct(mini):
    ext, hid, questions, hq = mini
    h = FakeHead(7)
    a, b, c = E.random_head(h, 0), E.random_head(h, 0), E.random_head(h, 1)
    assert torch.equal(a.Wk, b.Wk) and torch.equal(a.Wq, b.Wq)
    assert not torch.equal(a.Wk, c.Wk) and not torch.equal(a.Wk, h.Wk)
    assert not torch.equal(a.Wk, a.Wq)  # query and key re-sampled independently
    assert torch.equal(h.Wk, torch.eye(7))  # original head is untouched
    rows = E.evaluate(a, hid, questions, question_hidden=hq, extracted=ext, **KW)
    assert np.mean([r["recall"] for r in rows]) < 1.0


def test_smaller_budget_never_increases_recall(mini):
    ext, hid, questions, hq = mini
    rows = E.evaluate(
        E.random_head(FakeHead(7), 3), hid, questions, question_hidden=hq, extracted=ext, **KW
    )
    for r in rows:
        assert r["coverage@32"] <= r["coverage"] <= r["coverage@128"] + 1e-9


def test_questions_from_missing_docs_raise_key_error(mini):
    ext, hid, questions, hq = mini
    corpus = E.DevCorpus.load(hid, ["doc0"], ext)
    with pytest.raises(KeyError):
        E.evaluate(FakeHead(7), hid, questions, question_hidden=hq, corpus=corpus, extracted=ext, **KW)


def test_corpus_checks_manifest(mini):
    ext, hid, _, _ = mini
    H.write_manifest(hid, {"documents": {"doc0": {"sha256_text": "x", "n_tokens": 1}}})
    with pytest.raises(ValueError, match="changed"):
        E.DevCorpus.load(hid, ["doc0"], ext)


# ---------------------------------------------------------------------------
# BM25 over blocks
# ---------------------------------------------------------------------------


def test_block_pieces_split_at_96(mini):
    ext, hid, _, _ = mini
    corpus = E.DevCorpus.load(hid, ["doc0", "doc1"], ext)
    pieces = E.block_pieces(corpus, ext, 96)
    # ~40-token paragraphs: no splitting; figure without text is skipped
    assert all(b - a <= 96 for _, a, b in pieces) and len(pieces) >= 90
    pieces_20 = E.block_pieces(corpus, ext, 20)
    assert len(pieces_20) > len(pieces) and all(b - a <= 20 for _, a, b in pieces_20)
    # Pieces of a split block are contiguous and cover all its tokens
    per_doc = [(a, b) for d, a, b in pieces_20 if d == 0]
    assert all(per_doc[i][1] <= per_doc[i + 1][0] for i in range(len(per_doc) - 1))


def test_bm25_finds_right_paragraph(mini):
    ext, hid, questions, _ = mini
    corpus = E.DevCorpus.load(hid, sorted({q["doc_id"] for q in questions}), ext)
    rows = E.evaluate_bm25(corpus, questions, extracted=ext, budget=64, extra_budgets=(32, 128))
    assert len(rows) == 6 and {r["system"] for r in rows} == {"bm25_blocks"}
    assert all(r["recall"] == 1.0 for r in rows)
    assert all(r["gold_rank"] == 1 for r in rows)


# ---------------------------------------------------------------------------
# Summary, bootstrap, run record
# ---------------------------------------------------------------------------


def test_paired_bootstrap_and_decide():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 1] * 40, float)
    b = np.zeros_like(a)
    r = paired_bootstrap(a, b, n=2000, seed=1)
    assert r.lo > 0 and r.lo <= r.mean <= r.hi and decide(r, 0.03) == "beats"
    assert decide(paired_bootstrap(b, a, n=2000), 0.03) == "loses"
    r0 = paired_bootstrap(a, a, n=500)
    assert (r0.mean, r0.lo, r0.hi) == (0.0, 0.0, 0.0) and decide(r0, 0.03) == "tie"
    noise = np.random.default_rng(0).normal(0, 1, 20)
    assert decide(paired_bootstrap(noise, np.zeros(20), n=1000), 0.03) == "inconclusive"
    assert paired_bootstrap(a, b, n=300, seed=3) == paired_bootstrap(a, b, n=300, seed=3)
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


def test_eval_checkpoint_writes_run_record(mini, tmp_path):
    ext, hid, questions, hq = mini
    out = E.eval_checkpoint(
        FakeHead(7),
        hid,
        questions,
        "test_run",
        question_hidden=hq,
        extracted=ext,
        runs_dir=tmp_path / "runs",
        day="2026-11-25",
        **{k: v for k, v in KW.items() if k in ("budget", "smoothing", "window", "device")},
    )
    run_dir = out["run_dir"]
    assert run_dir.name == "2026-11-25-test_run"
    for f in ("config.yaml", "meta.json", "per_question.jsonl", "summary.json"):
        assert (run_dir / f).is_file()
    rows = [json.loads(r) for r in (run_dir / "per_question.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 18 and {r["system"] for r in rows} == {"head", "random", "bm25_blocks"}
    s = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert s["systems"]["head"]["recall"] == 1.0 and s["systems"]["head"]["n"] == 6
    assert set(s["systems"]["head"]["by_type"]) == {"puntuale", "tabella"}
    assert set(s["systems"]["head"]["by_language"]) == {"it", "en"}
    assert set(s["comparisons"]) == {"head_vs_random", "head_vs_bm25_blocks"}
    assert s["comparisons"]["head_vs_random"]["recall"]["difference"] > 0
    assert s["margin"] == 0.03


def test_compare_requires_identical_questions():
    a = [{"qid": "1", "recall": 1.0, "coverage": 1.0}]
    b = [{"qid": "2", "recall": 1.0, "coverage": 1.0}]
    with pytest.raises(ValueError):
        E.compare(a, b)


def test_same_smoothing_and_peaks_as_loss():
    """Fast eval and training loss (``cr.train.losses``) share the exact same scorer."""
    losses = pytest.importorskip("cr.train.losses")
    rng = np.random.default_rng(1)
    n = 700
    bounds = np.array([0, 250, 260, 700])
    x = torch.from_numpy(rng.normal(size=n).astype(np.float32))
    excluded = torch.from_numpy(rng.random(n) < 0.1)
    lo, hi = E.smoothing_indices(bounds, 15, "cpu")
    mine = E.smooth_scores(x, ~excluded, lo, hi)
    theirs = losses.smooth_scores(x, bounds, excluded, 15)
    assert torch.equal(torch.isinf(mine), torch.isinf(theirs))
    fin = torch.isfinite(mine)
    assert torch.allclose(mine[fin], theirs[fin], atol=1e-5)
    # Peaks inside a single document: same indices and same order
    d0 = slice(260, 700)
    my_wins = E.pick_windows(mine[d0], np.array([0, 440]), 96, 8)
    their_peaks = losses.top_peaks(theirs[d0], 8, 96)
    assert len(my_wins) == len(their_peaks)
    for (_, a, _b, v), p in zip(my_wins, their_peaks.tolist(), strict=True):
        assert v == pytest.approx(float(theirs[d0][p]), abs=1e-5)
        assert a == min(max(p - 48, 0), 440 - 96)
