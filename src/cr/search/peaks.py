"""Exact per-document peak selection with non-maximum suppression."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
import torch


def peak_windows(scores, bounds, width, radius, max_windows):
    """Reproduce repeated argmax over finite scores with excluded positions at -inf.

    Each peak suppresses at most ``2 * radius - 1`` positions, so sorting the
    top ``K * (2 * radius - 1)`` positions suffices to extract ``K`` peaks.
    Ties prefer the leftmost token.
    """
    if radius < 1 or width < 1:
        raise ValueError("Radius and width must be positive")
    if max_windows <= 0 or scores.numel() == 0:
        return []

    count = min(scores.numel(), max_windows * (2 * radius - 1))
    vals, indices = torch.topk(scores, count, sorted=False)
    threshold = vals.min()
    above = vals > threshold
    ties_needed = int(count - above.sum().item())
    # CUDA topk does not necessarily pick the earliest tokens on score ties.
    ties = torch.nonzero(scores == threshold, as_tuple=True)[0][:ties_needed]
    chosen = torch.cat((indices[above], ties))
    pos = chosen.cpu().numpy()
    val = scores[chosen]
    if val.dtype == torch.bfloat16:
        val = val.float()
    val = val.cpu().numpy()
    order = np.lexsort((pos, -val))
    bounds_list = bounds.tolist()
    taken = {}
    out = []
    for i in order:
        v = float(val[i])
        if v == -float("inf"):
            break
        p = int(pos[i])
        d = bisect_right(bounds_list, p) - 1
        cell = p // radius
        if any(
            abs(p - taken.get((d, c), -2 * radius)) < radius for c in range(cell - 1, cell + 2)
        ):
            continue
        taken[d, cell] = p
        s, e = bounds_list[d], bounds_list[d + 1]
        a = min(max(p - width // 2, s), max(s, e - width))
        out.append((d, a, min(a + width, e), v))
        if len(out) == max_windows:
            break
    return out
