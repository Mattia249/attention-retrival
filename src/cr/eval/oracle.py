"""Candidate pool oracle (CPU-only, pure functions).

For a question with a single gold document and the FIRST gold span ``[cs, ce)``
(document character offsets), given a pool of windows ``(a, b, c0, c1)`` from
the same document (tokens ``[a, b)`` and characters ``[c0, c1)`` covered),
computes how much of the gold span can be covered:

* ``union_coverage``: all windows combined without budget (is gold in the pool?);
* ``returnable_oracle``: best selection of WHOLE windows with unique token cost <= budget
  (same rule as ``apply_budget``: overlapping tokens are counted once);
* ``gold_distance``: character distance between gold and the nearest window.

Miss classification (``miss_class``) distinguishes: gold absent from pool (a),
pool close but windows fail to reach threshold (b: boundaries), gold returnable within
budget but not returned by production ranking (c: ordering), gold unreturnable within budget (d).

Definitions fixed in ``runs/2026-11-27-oracolo-pool/PREREG.md`` prior to inspection.
"""

from __future__ import annotations

from itertools import combinations

WindowSpan = tuple[int, int, int, int]  # a, b (global tokens), c0, c1 (doc characters)

BOUNDARY_DISTANCE = 400  # chars: within this distance a window is "near gold" (b)


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for x, y in sorted(i for i in intervals if i[1] > i[0]):
        if out and x <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], y))
        else:
            out.append((x, y))
    return out


def _covered_chars(windows: list[WindowSpan] | tuple[WindowSpan, ...], cs: int, ce: int) -> int:
    """Characters of ``[cs, ce)`` covered by the union of window ``[c0, c1)`` intervals."""
    tot = 0
    for x, y in _union([(w[2], w[3]) for w in windows]):
        tot += max(0, min(y, ce) - max(x, cs))
    return tot


def union_coverage(windows: list[WindowSpan], cs: int, ce: int) -> float:
    """Fraction of gold ``[cs, ce)`` covered by the union of all windows (unbudgeted)."""
    length = ce - cs
    return _covered_chars(windows, cs, ce) / length if length > 0 else 0.0


def gold_distance(windows: list[WindowSpan], cs: int, ce: int) -> int | None:
    """Minimum character distance between gold and windows; 0 if overlapping; None if empty."""
    if not windows:
        return None

    def dist(w: WindowSpan) -> int:
        if w[3] <= cs:
            return cs - w[3]
        if w[2] >= ce:
            return w[2] - ce
        return 0

    return min(dist(w) for w in windows)


def token_cost(windows: list[WindowSpan] | tuple[WindowSpan, ...]) -> int:
    """Unique tokens in the union of windows (overlaps counted once)."""
    return sum(y - x for x, y in _union([(w[0], w[1]) for w in windows]))


def returnable_oracle(
    windows: list[WindowSpan], cs: int, ce: int, budget: int, max_exact: int = 16
) -> tuple[float, bool]:
    """Max gold coverage using whole pool windows at unique-token cost <= ``budget``.

    Returns ``(coverage, greedy_used)``. Only windows touching gold are considered
    (others add zero coverage). If the union of all touching windows fits within
    ``budget``, returns union coverage directly. Otherwise uses exhaustive subset
    search up to ``max_exact`` touching windows, falling back to greedy (marginal
    character gain per token) with ``greedy_used=True``.
    """
    length = ce - cs
    if length <= 0:
        return 0.0, False
    touching = sorted({w for w in windows if min(ce, w[3]) > max(cs, w[2])})
    if not touching:
        return 0.0, False
    if token_cost(touching) <= budget:
        return _covered_chars(touching, cs, ce) / length, False
    if len(touching) <= max_exact:
        best = (0, 0)  # (covered_chars, -cost)
        for k in range(1, len(touching) + 1):
            for sub in combinations(touching, k):
                c = token_cost(sub)
                if c > budget:
                    continue
                cand = (_covered_chars(sub, cs, ce), -c)
                if cand > best:
                    best = cand
        return best[0] / length, False
    chosen: list[WindowSpan] = []
    covered = 0
    remaining = list(touching)
    while remaining:
        current = token_cost(chosen)
        best_step = None
        for w in remaining:
            nxt = chosen + [w]
            cost = token_cost(nxt)
            if cost > budget:
                continue
            gain = _covered_chars(nxt, cs, ce) - covered
            dc = max(1, cost - current)
            score = gain / dc
            if gain > 0 and (best_step is None or score > best_step[0]):
                best_step = (score, w)
        if best_step is None:
            break
        chosen.append(best_step[1])
        remaining.remove(best_step[1])
        covered = _covered_chars(chosen, cs, ce)
    return covered / length, True


def miss_class(
    p: float,
    u: float,
    r: float,
    d: int | None,
    threshold: float = 0.5,
    dist: int = BOUNDARY_DISTANCE,
) -> str:
    """'ok' if production covers >= threshold, else 'a' (absent), 'b' (boundaries),
    'c' (ranking), or 'd' (budget). ``p``: production coverage at budget; ``u``: pool
    union coverage; ``r``: budgeted oracle; ``d``: distance to gold."""
    if p >= threshold:
        return "ok"
    if u < threshold:
        return "b" if (d is not None and d <= dist) else "a"
    return "c" if r >= threshold else "d"
