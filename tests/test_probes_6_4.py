"""Probes 6 and 4 (scripts/probe6_*.py, probe4_likelihood.py): pure functions on synthetic data. CPU only, no model.

Covers: term normalization, 96-token view, pairwise accuracy with ties, IDF-weighted window score,
control sampling (same bin, never in question), S2 order and RRF of orders (consistency with ``cr.search.reorder``),
criterion G, pair SHA verification, and locating question tokens after the separator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import probe4_likelihood as S4  # noqa: E402
import probe6_common as C  # noqa: E402
import probe6_dev1 as DV  # noqa: E402
import probe6_logit_lens as S6  # noqa: E402

from cr.search import reorder as R  # noqa: E402


def test_norm_term():
    assert S6.norm_term(" Motore") == "motore"
    assert S6.norm_term("Ġx") is None and S6.norm_term("ab") is None and S6.norm_term("a1b2") is None
    assert S6.norm_term("\n") is None and S6.norm_term("àèì") == "àèì"


def test_view_96():
    assert C.view(10, 106, 1000) == (10, 106)  # 96 tokens: unchanged
    a, b = C.view(500, 520, 1000)  # 20 tokens: expanded and centered
    assert b - a == 96 and a <= 500 and b >= 520
    assert C.view(0, 5, 1000) == (0, 96)  # left clip
    assert C.view(995, 1000, 1000) == (904, 1000)  # right clip
    assert C.view(0, 10, 50) == (0, 50)  # shorter document


def test_pair_acc_ties():
    assert list(C.pair_acc([1, 1, 0], [0, 1, 1])) == [1.0, 0.5, 0.0]


def test_cluster_bootstrap_constant():
    m, lo, hi = C.cluster_bootstrap([1, 1, 1, 1], ["a", "a", "b", "c"], n_boot=50)
    assert m == lo == hi == 1.0


def test_window_score_idf_and_set_presence():
    idf = np.array([0.0, 1.0, 2.0, 4.0])
    terms = np.array([1, 3, 2], dtype=np.int32)
    w = np.array([1, 2], dtype=np.int32)
    assert S6.window_score(terms, w, idf) == 3.0  # terms 1 and 2 present
    assert S6.window_score(terms, w, None) == 2.0
    # controls [R, k]
    assert S6.window_score(np.array([[1, 3], [0, 3]], np.int32), w, idf).tolist() == [1.0, 0.0]


def test_idf_and_bin():
    df = np.array([0, 1, 2, 3, 4, 8], np.int32)
    assert S6.bin_df(df, np.arange(6)).tolist() == [0, 0, 1, 1, 2, 3]
    assert S6.lang_idf(df, 9)[0] > S6.lang_idf(df, 9)[5]


def test_controls_same_bin_and_never_in_question():
    rng = np.random.default_rng(0)
    df = np.zeros(200, np.int32)
    df[10:60] = 1
    df[60:100] = 5
    pop = S6.control_populations({"it": df})["it"]
    terms = np.array([12, 70, 80], np.int32)  # bins 0, 2, 2
    excl = np.array([13, 14, 71], np.int32)
    c = S6.extract_controls(rng, terms, df, pop, excl, n=20)
    assert c.shape == (20, 3)
    assert (df[c[:, 0]] == 1).all() and (df[c[:, 1:]] == 5).all()
    assert not set(c.ravel().tolist()) & (set(excl.tolist()) | set(terms.tolist()))


def test_top_terms_excludes_and_deduplicates():
    torch = pytest.importorskip("torch")
    nid = torch.tensor([0, 1, 1, -1, 2, 3])  # tokens 1 & 2 are variants of term 1; token 3 is not a term
    delta = torch.tensor([5.0, 9.0, 8.0, 100.0, 7.0, 6.0])
    out = S6.top_terms(delta, nid, torch.tensor([2]), k=3)  # term 2 (token 4) is in the question
    assert out.tolist() == [1, 3, 0]


def test_s2_orders_consistent_with_reorder():
    rng = np.random.default_rng(1)
    k = 20
    cand = [(0, i * 10, i * 10 + 5, 1.0) for i in range(k)]
    pp = rng.random(k)
    expected = [tuple(x[:3]) for x in R.rerank_windows_s2(cand, pp, k)]
    ind = DV.s2_order_indices(pp, k)
    assert [tuple(x[:3]) for x in DV.list_from_indices(cand, ind, k)] == expected
    # RRF(prod, nuovo) via rrf_order_from_orders with order A = prod matches S2 on the new score
    assert DV.rrf_order_from_orders(np.arange(k), pp, k).tolist() == ind.tolist()
    # with A = S2 and B = the same order (score = -position), the order does not change
    pos = np.empty(k)
    pos[ind] = np.arange(k)
    assert DV.rrf_order_from_orders(ind, -pos, k).tolist() == ind.tolist()


def test_criterion_g():
    def block(d_s2, d_p):
        return {"diff_vs_S2": d_s2, "diff_vs_prod": d_p}

    st = {
        "recall@2K": {
            "RRF(S2,nuovo)": block([1.5, 0.2, 2.8], [2.0, 0.0, 4.0]),
            "RRF(prod,nuovo)": block([0.5, -1, 2], [1, 0, 2]),
            "nuovo": block([-3, -4, -2], [-5, -6, -4]),
        }
    }
    g = DV.criterion_g(st)
    assert (
        g["RRF(S2,nuovo)"]["passes_G"] is True
        and g["RRF(prod,nuovo)"]["passes_G"] is False
        and g["nuovo"]["passes_G"] is False
    )
    st["recall@2K"]["RRF(S2,nuovo)"] = block([1.5, -0.2, 2.8], [2.0, 0.0, 4.0])
    assert DV.criterion_g(st)["RRF(S2,nuovo)"]["passes_G"] is False
    st["recall@2K"]["RRF(S2,nuovo)"] = block([1.5, 0.2, 2.8], [-0.1, -2, 4.0])
    assert DV.criterion_g(st)["RRF(S2,nuovo)"]["passes_G"] is False  # drop vs production


def test_pair_sha():
    if not C.PAIRS.is_file():
        pytest.skip("pairs absent")
    assert C.verify_sha() == C.PAIR_SHAS


def test_overlaps():
    p = {"doc": "d", "a": 100, "b": 196}
    assert C.overlaps({"doc": "d", "a": 150, "b": 246}, p)
    assert not C.overlaps({"doc": "d", "a": 196, "b": 292}, p)
    assert not C.overlaps({"doc": "e", "a": 100, "b": 196}, p)
    assert not C.overlaps(None, p)


def test_question_tokens_after_separator():
    class Tok:  # fake tokenizer: one word per token, leading space merged into next word
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
            import re

            parts = [(m.start(), m.end()) for m in re.finditer(r"\s*\S+", text)]
            return {"input_ids": list(range(len(parts))), "offset_mapping": parts}

    ids, n_sep = S4.sep_question_ids(Tok(), "\n\nQuery:", "How are you?")
    assert n_sep == 1 and len(ids) == 4  # "Query:" is the separator (1 token), then 3 words
    # space merged with first word does not shift the boundary
    ids2, n2 = S4.sep_question_ids(
        Tok(), "\n\nA question answered by the text above:", "Which?"
    )
    assert len(ids2) - n2 == 1
