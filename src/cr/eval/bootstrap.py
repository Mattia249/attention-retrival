"""Paired bootstrap and margin decision rule.

Phase: M0-S2-T5.
Contract: docs/01-architecture-and-repository.md#creval-m0 and
docs/04-evaluation-protocol.md §Comparing Two Systems.

The ``decide`` margin uses the same units as the metric (recall in [0, 1]: the
provisional +-3 points in ``configs/eval.yaml: bootstrap.margin_points`` is ``margin = 0.03``).
"""

from __future__ import annotations

import numpy as np

from cr.types import BootstrapResult


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> BootstrapResult:
    """95% interval of the mean per-question difference ``a - b`` (docs/04)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"a and b must be 1D vectors of the same length: {a.shape} {b.shape}")
    if len(a) == 0:
        raise ValueError("bootstrap on zero questions")
    rng = np.random.default_rng(seed)
    d = a - b
    # Process in row chunks: n x len(d) integer indices can be large (10,000 x 1,115 = 89 MB)
    boots = np.empty(n, dtype=float)
    step = max(1, 4_000_000 // len(d))
    for i in range(0, n, step):
        k = min(step, n - i)
        boots[i : i + k] = d[rng.integers(0, len(d), size=(k, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return BootstrapResult(mean=float(d.mean()), lo=float(lo), hi=float(hi), n=n, seed=seed)


def decide(res: BootstrapResult, margin: float) -> str:
    """``beats`` / ``loses`` / ``tie`` / ``inconclusive`` (docs/04)."""
    if res.lo > 0:
        return "beats"
    if res.hi < 0:
        return "loses"
    if -margin <= res.lo and res.hi <= margin:
        return "tie"
    return "inconclusive"
