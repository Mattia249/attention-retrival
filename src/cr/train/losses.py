"""Losses: in-document KL (distillation) and span-level InfoNCE.

Phase: M3-S10-T2.
Contract: docs/phases/M3-indexer-training.md (S10-T2), docs/02-data-formats.md
(Teacher Labels), and data/jobs/piano-addestramento-indexer.md (Loss section).

Pure torch functions (no I/O, no state), all differentiable w.r.t. student scores:

* ``smooth_scores``: per-document box filter of width ``width``, never crossing boundaries;
* ``span_score``: maximum smoothed score over a span ("stage 1");
* ``top_peaks``: peaks with non-maximum suppression (selection, detached);
* ``kl_document``: KL(teacher target || student softmax) within a context;
* ``infonce_span``: span-level InfoNCE with same-context and cross-context negatives.

Conventions:

* A span is ``(start, end)`` in context TOKENS, half-open: ``[start, end)``.
* An excluded token (``[[page N]]`` / ``[[pagina N]]``, blank lines) has smoothed score
  ``-inf``: never a peak, positive, or negative candidate.
* Training uses one document per context, so ``doc_bounds=None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

NEG_INF = float("-inf")


# --------------------------------------------------------------------- smoothing & spans


def _segments(n: int, doc_bounds: Tensor | Sequence[int] | None) -> list[tuple[int, int]]:
    """Document segments [a, b). ``doc_bounds`` = cumulative offsets [n_docs + 1]."""
    if doc_bounds is None:
        return [(0, n)]
    b = [int(x) for x in (doc_bounds.tolist() if isinstance(doc_bounds, Tensor) else doc_bounds)]
    if b[0] != 0 or b[-1] != n or any(y < x for x, y in zip(b, b[1:], strict=False)):
        raise ValueError(f"invalid doc_bounds for S={n}: {b[:3]}...{b[-3:]}")
    return [(x, y) for x, y in zip(b, b[1:], strict=False) if y > x]


def smooth_scores(
    scores: Tensor,
    doc_bounds: Tensor | Sequence[int] | None = None,
    exclude: Tensor | None = None,
    width: int = 15,
) -> Tensor:
    """Per-document box smoothing of scores: [S] -> [S] fp32.

    Each token's value is the mean of valid token scores in a centered ``width``-token
    window (``width // 2`` per side), CLIPPED at document boundaries (no contribution from
    neighboring docs; at edges, averaged over remaining valid tokens). ``doc_bounds``:
    cumulative offsets [n_docs + 1] (``None`` = single doc). ``exclude`` (bool [S], True =
    excluded): excluded tokens do not contribute to neighbors and receive ``-inf``.
    Differentiable.
    """
    if scores.ndim != 1:
        raise ValueError("scores must be [S]")
    if width < 1 or width % 2 == 0:
        raise ValueError("width must be odd and >= 1")
    s = scores.float()
    n = s.shape[0]
    valid = torch.ones(n, dtype=torch.bool, device=s.device) if exclude is None else ~exclude
    r = width // 2
    x = torch.where(valid, s, torch.zeros_like(s))
    v = valid.to(s.dtype)
    out = torch.empty_like(s)
    for a, b in _segments(n, doc_bounds):
        xs = x[a:b][None, None]
        vs = v[a:b][None, None]
        tot = F.avg_pool1d(xs, width, stride=1, padding=r, count_include_pad=True)[0, 0] * width
        cnt = F.avg_pool1d(vs, width, stride=1, padding=r, count_include_pad=True)[0, 0] * width
        out[a:b] = tot / cnt.clamp_min(1.0)
    return torch.where(valid, out, torch.full_like(out, NEG_INF))


def span_score(smoothed: Tensor, span: tuple[int, int]) -> Tensor:
    """Span score (stage 1): max of smoothed scores in ``[start, end)``.

    ``-inf`` if all span tokens are excluded. Clamped to [0, S).
    """
    a, b = max(0, int(span[0])), min(smoothed.shape[0], int(span[1]))
    if b <= a:
        raise ValueError(f"empty or out-of-bounds span: {span} (S={smoothed.shape[0]})")
    return smoothed[a:b].max()


def top_peaks(
    smoothed: Tensor,
    k: int,
    separation: int = 96,
    forbidden: Sequence[tuple[int, int]] = (),
) -> Tensor:
    """Indices of top ``k`` peaks with non-maximum suppression (no grad).

    Greedy: pick argmax, suppress tokens within distance < ``separation`` (so two peaks
    are >= ``separation`` apart and centered windows of width ``separation`` do not overlap),
    repeat. ``forbidden``: ``[a, b)`` intervals ineligible as peaks. ``-inf`` tokens are
    never picked (may return fewer than ``k`` indices). Returns LongTensor [<= k].
    """
    work = smoothed.detach().clone().float()
    n = work.shape[0]
    for a, b in forbidden:
        work[max(0, int(a)) : min(n, int(b))] = NEG_INF
    picks: list[int] = []
    for _ in range(k):
        p = int(torch.argmax(work))
        if not bool(torch.isfinite(work[p])):
            break
        picks.append(p)
        work[max(0, p - separation + 1) : min(n, p + separation)] = NEG_INF
    return torch.tensor(picks, dtype=torch.long, device=smoothed.device)


# --------------------------------------------------------------------------- KL


def kl_document(scores: Tensor, labels: Any, exclude: Tensor | None = None) -> Tensor:
    """KL(teacher target || student softmax) inside one context: scalar >= 0.

    ``scores``: raw student scores [S] (stage 1, unsmoothed). ``labels``: any object with
    ``topk_idx`` (context positions), ``topk_p`` (calibrated probabilities), and
    ``residual_mass`` (like ``cr.types.TeacherLabel`` and docs/02 "Teacher Labels").
    Target puts ``topk_p`` on top-k positions and spreads ``residual_mass`` UNIFORMLY
    over remaining valid tokens; renormalizes if sum != 1 or top-k tokens are excluded.
    ``exclude`` (bool [S]): excluded tokens masked out of softmax.
    Shift-invariant wrt raw score level.
    """
    s = scores.float()
    n = s.shape[0]
    dev = s.device
    valid = torch.ones(n, dtype=torch.bool, device=dev) if exclude is None else ~exclude
    idx = torch.as_tensor(labels.topk_idx, dtype=torch.long, device=dev)
    p = torch.as_tensor(labels.topk_p, dtype=torch.float32, device=dev)
    keep = valid[idx]
    idx, p = idx[keep], p[keep]
    in_top = torch.zeros(n, dtype=torch.bool, device=dev)
    in_top[idx] = True
    others = valid & ~in_top
    target = torch.zeros(n, dtype=torch.float32, device=dev)
    target[idx] = p
    n_oth = int(others.sum())
    resid = float(labels.residual_mass)
    if n_oth > 0 and resid > 0:
        target[others] = resid / n_oth
    total = target.sum()
    if not bool(total > 0):
        raise ValueError("empty teacher target")
    target = target / total
    logp = torch.log_softmax(s.masked_fill(~valid, NEG_INF), dim=0)
    pos = target > 0
    return (target[pos] * (target[pos].log() - logp[pos])).sum()


# --------------------------------------------------------------------------- InfoNCE


def infonce_span(
    smoothed: Sequence[Sequence[Tensor | None]],
    home: Sequence[int],
    answer_spans: Sequence[Sequence[tuple[int, int]]],
    *,
    tau: float,
    n_hard_same: int = 4,
    n_cross_topk: int = 1,
    margin: int = 96,
    window: int = 96,
) -> tuple[Tensor, dict[str, float]]:
    """Span-level InfoNCE (M3-S10-T2). REFERENCE SIGNATURE for dataloader and train loop.

    A batch has ``C`` contexts (one per doc, length ``S_c`` tokens) and ``Q`` questions;
    question ``i`` belongs to context ``home[i]``.

    Args:
        smoothed: ``smoothed[i][c]`` = SMOOTHED scores (``smooth_scores`` with ``exclude``,
            hence ``-inf`` on excluded tokens) of question ``i`` on context ``c``, tensor
            [S_c] with grad. Provided for each ``(i, c)`` with ``c != home[i]`` used as a
            cross-context negative; ``None`` skips that negative. ``smoothed[i][home[i]]``
            is required.
        home: ``home[i]`` = context index for question ``i`` (length ``Q``).
        answer_spans: ``answer_spans[i]`` = list of ``(start, end)`` answer spans in
            tokens of ``home[i]``, half-open; positive = max over spans. At least one span.
        tau: fixed temperature (logit = smoothed score / tau).
        n_hard_same: same-doc negatives (a), per question: peaks of ``home[i]``
            (non-max suppression distance ``window``) outside ``[start - margin, end + margin)``
            of EVERY answer span.
        n_cross_topk: cross-doc negatives (b), per other context: top-k smoothed peaks.
        margin, window: in tokens (default 96 = stage-1 windows).

    Returns ``(loss, diag)``. ``loss`` = mean cross-entropy over valid questions with
    positive at index 0 (scalar with grad; 0 with grad if none valid). Questions with
    ``-inf`` positive or zero negatives are skipped (``n_skipped``).
    """
    losses: list[Tensor] = []
    acc: list[float] = []
    pos_m: list[float] = []
    neg_m: list[float] = []
    gap: list[float] = []
    n_neg: list[int] = []
    skipped = 0
    for i, c0 in enumerate(home):
        sm_home = smoothed[i][c0]
        if sm_home is None:
            raise ValueError(f"smoothed[{i}][{c0}] (question's home context) is required")
        spans = list(answer_spans[i])
        if not spans:
            raise ValueError(f"question {i}: no answer spans")
        pos = torch.stack([span_score(sm_home, sp) for sp in spans]).max()
        negs: list[Tensor] = []
        if n_hard_same > 0:
            forb = [(a - margin, b + margin) for a, b in spans]
            pk = top_peaks(sm_home, n_hard_same, window, forb)
            if pk.numel():
                negs.append(sm_home[pk])
        if n_cross_topk > 0:
            for c, sm in enumerate(smoothed[i]):
                if c == c0 or sm is None:
                    continue
                pk = top_peaks(sm, n_cross_topk, window)
                if pk.numel():
                    negs.append(sm[pk])
        if not bool(torch.isfinite(pos)) or not negs:
            skipped += 1
            continue
        neg = torch.cat(negs)
        logits = torch.cat([pos.reshape(1), neg]) / tau
        losses.append(
            F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=logits.device))
        )
        acc.append(float(bool(pos.detach() > neg.detach().max())))
        pos_m.append(float(pos.detach()))
        neg_m.append(float(neg.detach().mean()))
        gap.append(float(pos.detach() - neg.detach().max()))
        n_neg.append(int(neg.numel()))
    n = len(losses)
    if n:
        loss = torch.stack(losses).mean()
    else:
        ref = next((t for row in smoothed for t in row if t is not None), None)
        # No valid questions: zero with grad (safe backward), avoiding NaN from -inf * 0
        loss = ref.nan_to_num(0.0, 0.0, 0.0).sum() * 0.0 if ref is not None else torch.zeros(())

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    diag = {
        "acc_top1": mean(acc),
        "pos_mean": mean(pos_m),
        "neg_mean": mean(neg_m),
        "margin_mean": mean(gap),
        "n_queries": float(n),
        "n_skipped": float(skipped),
        "n_neg_mean": mean([float(x) for x in n_neg]),
    }
    return loss, diag
