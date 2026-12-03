"""Multi-vector reordering tests (pure functions, no disk I/O)."""

from __future__ import annotations

import numpy as np
import torch

from cr.indexer.head import IndexerHead
from cr.search import reorder as R


def _data(t=5, h=4, d=8, s=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, d, generator=g)
    w = torch.randn(t, h, generator=g)  # signed
    k = torch.randn(s, d, generator=g)
    return q, w, k


def test_t1_matches_max_per_token_score():
    """(a) with a single query vector, sum-then-max and max-then-sum coincide."""
    for seed in range(5):
        q, w, k = _data(t=1, seed=seed)
        head = IndexerHead(hidden=16, n_heads=4, dim=8)
        per_token = head.score(q, w, k)  # production score, [S]
        assert torch.allclose(R.maxsim_single_window_score(q, w, k), per_token.max(), atol=1e-5)
        assert torch.allclose(R.g_per_token(q, w, k).sum(0), per_token, atol=1e-5)


def test_invariance_to_zero_weight_padding():
    """(b) query vectors appended with w = 0 (even with huge q) do not change the score."""
    q, w, k = _data(t=4)
    base = R.maxsim_single_window_score(q, w, k)
    qp = torch.cat([q, 1e3 * torch.randn(3, q.shape[1], q.shape[2])])
    wp = torch.cat([w, torch.zeros(3, w.shape[1])])
    assert torch.allclose(R.maxsim_single_window_score(qp, wp, k), base, atol=1e-5)
    # window token padding (mask) is also invariant
    kf = torch.stack([k, k])
    kpad = torch.cat([kf, 1e3 * torch.randn(2, 5, k.shape[1])], dim=1)
    mask = torch.cat([torch.ones(2, k.shape[0], dtype=torch.bool), torch.zeros(2, 5, dtype=torch.bool)], dim=1)
    out = R.maxsim_window_scores(q, w, kpad, mask)
    assert torch.allclose(out, base.expand(2), atol=1e-5)


def test_prior_shifts_order_in_expected_direction():
    """(c) on equal MaxSim, higher document prior wins; score differences still count."""
    cand = [(0, 0, 96, 0.0), (1, 0, 96, 0.0), (2, 0, 96, 0.0)]
    scores = [1.0, 1.0, 0.0]
    lp = [-5.0, -1.0, -5.0]  # doc 1 has the best prior among the two tied candidates
    ordered, pp = R.rerank_windows(cand, scores, lp, 3, lam=0.5)
    assert [c[0] for c in ordered][:2] == [1, 0]
    assert pp[1] > pp[0]
    # lam = 0: no shift, initial order preserved on ties
    ordered0, _ = R.rerank_windows(cand, scores, lp, 3, lam=0.0)
    assert [c[0] for c in ordered0] == [0, 1, 2]
    # a large prior can overturn a small score lead: sigma sets the scale
    ordered2, _ = R.rerank_windows(cand[:2], [1.0, 1.01], [-0.0, -50.0], 2, lam=0.5)
    assert [c[0] for c in ordered2] == [0, 1]


def test_k_zero_leaves_list_unchanged():
    """(d) K = 0 (and negative K): same list; K beyond length: uses all."""
    cand = [(i, i, i + 3, 0.0) for i in range(6)]
    scores = [3.0, 1.0, 2.0, 0.5, 9.0, 4.0]
    assert R.rerank_windows(cand, scores, [0.0] * 6, 0)[0] == cand
    assert R.rerank_windows(cand, [], [0.0] * 6, -3)[0] == cand
    assert R.rerank_windows_s2(cand, [], 0) == cand
    res, _ = R.rerank_windows(cand, scores, [0.0] * 6, 100)
    assert [c[0] for c in res] == [4, 5, 0, 2, 1, 3]


def test_beyond_k_remains_in_rrf_order():
    cand = [(i, 0, 96, 0.0) for i in range(6)]
    scores = [0.0, 5.0, 1.0, 9.0, 9.0, 9.0]  # entries beyond K=3 must not count
    res, _ = R.rerank_windows(cand, scores, [0.0] * 6, 3)
    assert [c[0] for c in res] == [1, 2, 0, 3, 4, 5]


def test_ties_preserve_rrf_order():
    """(e) all scores equal (and prior equal): final order is RRF order, even with S2."""
    cand = [(i % 3, i, i + 96, 0.1 * i) for i in range(10)]
    res, pp = R.rerank_windows(cand, [2.5] * 10, [-1.0, -1.0, -1.0], 10)
    assert res == cand
    assert R.rerank_windows_s2(cand, pp, 10) == cand
    res4, pp4 = R.rerank_windows(cand, [2.5] * 10, [-1.0, -1.0, -1.0], 4)
    assert res4 == cand


def test_s2_rrf_between_both_ranks():
    cand = [(i, 0, 96, 0.0) for i in range(4)]
    # new rank: [4, 3, 2, 1] -> with 1:1 weights the reciprocal sum is symmetric at the extremes
    pp = [0.0, 1.0, 2.0, 3.0]
    s2 = R.rerank_windows_s2(cand, pp, 4)
    # 1/(60+r1)+1/(60+r2): (1,4)=(4,1) and (2,3)=(3,2) tie; broken by production rank
    # 1/61+1/64 = 0.032018 vs 1/62+1/63 = 0.032002: extremes precede middle elements
    assert [c[0] for c in s2] == [0, 3, 1, 2]


def _naive(q, w, k):
    """Four loops: sum_t max_s sum_j w[t,j] * relu(sum_d q[t,j,d] * k[s,d])."""
    t_, h_, d_ = q.shape
    tot = 0.0
    for t in range(t_):
        best = -np.inf
        for s in range(k.shape[0]):
            g = 0.0
            for j in range(h_):
                dot = 0.0
                for d in range(d_):
                    dot += float(q[t, j, d]) * float(k[s, d])
                g += float(w[t, j]) * max(dot, 0.0)
            best = max(best, g)
        tot += best
    return tot


def test_sum_before_max_vs_naive_implementation():
    """(f) sum over heads is BEFORE max, over tokens is AFTER; distinct from per-head max."""
    q, w, k = _data(t=3, h=3, d=4, s=6, seed=3)
    expected = _naive(q.double(), w.double(), k.double())
    assert abs(float(R.maxsim_single_window_score(q, w, k)) - expected) < 1e-4
    # not (sum over t of) sum_j max_s: that would give a different number
    per_head = (torch.relu(q.reshape(-1, 4) @ k.T).view(3, 3, -1).max(dim=2).values * w).sum()
    assert abs(float(per_head) - expected) > 1e-3
    # and not max of sum over t (production), which for T > 1 is <= expected
    prod = float(IndexerHead(hidden=16, n_heads=3, dim=4).score(q, w, k).max())
    assert prod <= expected + 1e-5


def test_batch_matches_single_and_blocks():
    q, w, k = _data(t=4, s=10)
    kf = torch.stack([k + 0.1 * i for i in range(7)])
    batch = R.maxsim_window_scores(q, w, kf, block=3)
    singles = torch.stack([R.maxsim_single_window_score(q, w, kf[i]) for i in range(7)])
    assert torch.allclose(batch, singles, atol=1e-5)
