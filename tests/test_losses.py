"""Tests for ``cr.train.losses`` (M3-S10-T2): CPU-only, minimal cases."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from cr.indexer.head import IndexerHead
from cr.train.losses import (
    infonce_span,
    kl_document,
    smooth_scores,
    span_score,
    top_peaks,
)

# ------------------------------------------------------------------ smoothing and span


def _naive_box(x: list[float], width: int) -> list[float]:
    r = width // 2
    return [
        sum(x[max(0, i - r) : i + r + 1]) / len(x[max(0, i - r) : i + r + 1]) for i in range(len(x))
    ]


def test_smooth_matches_naive_box_with_short_edges():
    torch.manual_seed(0)
    x = torch.randn(40)
    got = smooth_scores(x, width=15)
    torch.testing.assert_close(
        got, torch.tensor(_naive_box(x.tolist(), 15)), atol=1e-5, rtol=1e-5
    )


def test_smooth_does_not_cross_document_boundaries():
    x = torch.cat([torch.zeros(20), torch.full((20,), 100.0)])
    got = smooth_scores(x, doc_bounds=[0, 20, 40], width=15)
    assert torch.all(got[:20] == 0) and torch.allclose(got[20:], torch.tensor(100.0))
    # without boundaries, values bleed across the boundary
    dirty = smooth_scores(x, width=15)
    assert dirty[19] > 0 and dirty[20] < 100
    # per-document == smoothing each document independently
    y = torch.randn(40)
    per_doc = torch.cat([smooth_scores(y[:13], width=5), smooth_scores(y[13:], width=5)])
    torch.testing.assert_close(smooth_scores(y, doc_bounds=[0, 13, 40], width=5), per_doc)


def test_smooth_invalid_doc_bounds():
    with pytest.raises(ValueError):
        smooth_scores(torch.zeros(10), doc_bounds=[0, 5, 9])


def test_smooth_masks_excluded_tokens():
    x = torch.tensor([1.0, 1.0, 1000.0, 1.0, 1.0])
    exc = torch.tensor([False, False, True, False, False])
    got = smooth_scores(x, exclude=exc, width=5)
    assert got[2] == -math.inf
    torch.testing.assert_close(got[[0, 1, 3, 4]], torch.ones(4))  # 1000 does not contribute


def test_smooth_is_differentiable():
    x = torch.randn(30, requires_grad=True)
    smooth_scores(x, width=5).pow(2).sum().backward()
    assert x.grad is not None and bool(x.grad.abs().sum() > 0)


def test_span_score_half_open_max():
    s = torch.tensor([0.0, 5.0, 1.0, 9.0, 2.0])
    assert float(span_score(s, (0, 3))) == 5.0
    assert float(span_score(s, (2, 3))) == 1.0  # exclusive end: 9.0 at index 3 is excluded
    assert float(span_score(s, (2, 4))) == 9.0
    s[3] = -math.inf
    assert float(span_score(s, (3, 4))) == -math.inf
    with pytest.raises(ValueError):
        span_score(s, (3, 3))


def test_top_peaks_nms_and_forbidden_zones():
    s = torch.zeros(300)
    s[50], s[60], s[200], s[120] = 5.0, 9.0, 7.0, 1.0
    pk = top_peaks(s, 3, separation=96)
    assert pk.tolist()[:2] == [60, 200]  # 50 is suppressed by 60 (distance < 96)
    assert 50 not in pk.tolist()
    pk2 = top_peaks(s, 2, separation=96, forbidden=[(0, 100)])
    assert pk2.tolist()[0] == 200
    s[:] = -math.inf
    assert top_peaks(s, 3).numel() == 0


# ------------------------------------------------------------------------- KL


def _label(idx, p, resid):
    return SimpleNamespace(topk_idx=tuple(idx), topk_p=tuple(p), residual_mass=resid)


def _target(n, idx, p, resid):
    t = torch.full((n,), resid / (n - len(idx)))
    t[list(idx)] = torch.tensor(p)
    return t


def test_kl_is_zero_when_student_and_teacher_match():
    idx, p, resid, n = [1, 4, 7], [0.5, 0.2, 0.2], 0.1, 10
    t = _target(n, idx, p, resid)
    assert abs(float(t.sum()) - 1.0) < 1e-6
    kl = kl_document(t.log(), _label(idx, p, resid))
    assert abs(float(kl)) < 1e-6
    # shift-invariant (does not constrain absolute score level)
    assert abs(float(kl_document(t.log() + 123.0, _label(idx, p, resid)))) < 1e-4


def test_kl_positive_when_different_and_decreases_with_optimization():
    idx, p, resid, n = [1, 4, 7], [0.5, 0.2, 0.2], 0.1, 10
    lab = _label(idx, p, resid)
    s = torch.zeros(n, requires_grad=True)
    assert float(kl_document(s, lab).detach()) > 0.1
    opt = torch.optim.Adam([s], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        kl_document(s, lab).backward()
        opt.step()
    assert float(kl_document(s, lab).detach()) < 1e-3


def test_kl_with_mask_and_renormalization():
    # token 3 is excluded: target falls only on valid tokens and sums to 1
    idx, p, resid = [1, 3], [0.4, 0.4], 0.2
    exc = torch.zeros(8, dtype=torch.bool)
    exc[3] = True
    # target = {1: 0.4, other 6 valid: 0.2/6}, renormalized over 0.4 + 0.2 = 0.6
    t = torch.full((8,), 0.2 / 6)
    t[1] = 0.4
    t[3] = 0.0
    t = t / t.sum()
    s = t.clamp_min(1e-30).log()
    assert abs(float(kl_document(s, _label(idx, p, resid), exclude=exc))) < 1e-6


def test_kl_empty_target():
    with pytest.raises(ValueError):
        kl_document(torch.zeros(5), _label([0], [0.0], 0.0))


# --------------------------------------------------------------------- InfoNCE


def _mk(points, n=300, bg=0.0):
    """Synthetic smoothed scores: flat background, peaks at {index: value}."""
    s = torch.full((n,), bg)
    for i, v in points.items():
        s[i] = v
    return s


def test_infonce_prefers_positive():
    # one context: answer at 100..110 with peak 5, one hard negative at 250 with 1
    good = _mk({105: 5.0, 250: 1.0})
    bad = _mk({105: 1.0, 250: 5.0})
    l_good, d_good = infonce_span([[good]], [0], [[(100, 110)]], tau=1.0)
    l_bad, d_bad = infonce_span([[bad]], [0], [[(100, 110)]], tau=1.0)
    assert float(l_good) < float(l_bad)
    assert d_good["acc_top1"] == 1.0 and d_bad["acc_top1"] == 0.0
    assert d_good["pos_mean"] == 5.0 and d_good["neg_mean"] < 5.0


def test_infonce_hand_computed_value():
    # positive 2, single negative 0 (all other positions are -inf or in span), tau 1
    s = torch.full((200,), -math.inf)
    s[10:20] = 2.0
    s[150] = 0.0
    loss, d = infonce_span([[s]], [0], [[(10, 20)]], tau=1.0, n_hard_same=3, n_cross_topk=0)
    assert float(loss) == pytest.approx(math.log(1 + math.exp(-2.0)), rel=1e-6)
    assert d["n_neg_mean"] == 1.0


def test_infonce_hard_negatives_far_from_answer():
    # peak just outside the span (within margin) is NOT a valid negative
    s = _mk({105: 3.0, 115: 100.0, 250: 1.0})
    loss, d = infonce_span([[s]], [0], [[(100, 110)]], tau=1.0, margin=96, n_cross_topk=0)
    assert d["acc_top1"] == 1.0  # 115 is within span + margin: ignored
    assert d["neg_mean"] < 3.0


def test_infonce_cross_context_negatives_for_same_question():
    # question 0 (context 0) sees a high peak in context 1: negative (b)
    s00 = _mk({105: 2.0})
    s01 = _mk({77: 8.0})
    loss_c, d_c = infonce_span(
        [[s00, s01]], [0], [[(100, 110)]], tau=1.0, n_hard_same=0, n_cross_topk=1
    )
    assert d_c["acc_top1"] == 0.0 and d_c["margin_mean"] == pytest.approx(-6.0)
    loss_n, _ = infonce_span([[s00, None]], [0], [[(100, 110)]], tau=1.0, n_hard_same=1)
    assert float(loss_c) > float(loss_n)


def test_infonce_masks_excluded_tokens_never_candidates():
    x = _mk({105: 2.0, 250: 1.0})
    x[200] = 999.0  # huge score on an excluded token
    exc = torch.zeros(300, dtype=torch.bool)
    exc[200] = True
    sm = smooth_scores(x, exclude=exc, width=15)
    assert sm[200] == -math.inf
    _, d = infonce_span([[sm]], [0], [[(100, 110)]], tau=1.0, n_cross_topk=0)
    assert d["acc_top1"] == 1.0 and d["neg_mean"] < 100.0
    # positive entirely excluded: question skipped, 0 loss with grad
    pos_exc = torch.zeros(300, dtype=torch.bool)
    pos_exc[100:110] = True
    sm2 = smooth_scores(x, exclude=pos_exc, width=1).requires_grad_()
    loss, d2 = infonce_span([[sm2]], [0], [[(100, 110)]], tau=1.0)
    assert d2["n_skipped"] == 1.0 and d2["n_queries"] == 0.0
    assert float(loss) == 0.0
    loss.backward()  # must not raise


def test_infonce_multiple_spans_and_questions():
    a = _mk({105: 4.0, 160: 3.0, 280: 1.0})  # context 0, answer in two spans
    b = _mk({40: 6.0, 200: 0.5})  # context 1
    # question 0 -> context 0 (spans (100,110) and (155,165)), question 1 -> context 1
    sm = [[a, b - 8.0], [a - 8.0, b]]
    loss, d = infonce_span(sm, [0, 1], [[(100, 110), (155, 165)], [(35, 45)]], tau=0.5)
    assert d["n_queries"] == 2.0 and d["acc_top1"] == 1.0
    assert math.isfinite(float(loss))


def test_infonce_loss_decreases_when_optimizing_synthetic_scores():
    torch.manual_seed(0)
    n = 400
    # independent raw scores per (question, context) pair: raw[i][c]
    raw = [[torch.randn(n, requires_grad=True) for _ in range(2)] for _ in range(2)]
    spans = [(100, 110), (250, 260)]
    opt = torch.optim.Adam([t for row in raw for t in row], lr=0.1)

    def step():
        sm = [[smooth_scores(t, width=15) for t in row] for row in raw]
        return infonce_span(sm, [0, 1], [[spans[0]], [spans[1]]], tau=0.5)

    l0, d0 = step()
    for _ in range(60):
        opt.zero_grad()
        loss, _ = step()
        loss.backward()
        opt.step()
    l1, d1 = step()
    assert float(l1) < float(l0) * 0.5
    assert d1["acc_top1"] == 1.0 and d1["margin_mean"] > d0["margin_mean"]


def test_gradients_only_on_indexer_parameters_end_to_end():
    torch.manual_seed(3)
    head = IndexerHead(hidden=16, n_heads=2, dim=4)
    ctx = [torch.randn(120, 16), torch.randn(90, 16)]  # frozen hidden states
    q_hidden = torch.randn(5, 16)
    q, w = head.queries(q_hidden)
    sm = []
    for c in ctx:
        sc = head.score(q, w, head.keys(c), chunk=32)
        sm.append(smooth_scores(sc, width=7))
    loss, _ = infonce_span([[sm[0], sm[1]]], [0], [[(40, 48)]], tau=0.3, window=16, margin=16)
    loss.backward()
    assert all(not c.requires_grad and c.grad is None for c in ctx)
    for name, p in head.named_parameters():
        assert p.grad is not None and bool(p.grad.abs().sum() > 0), name
