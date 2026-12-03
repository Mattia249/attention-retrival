"""Teacher labels: top-512 + residual mass.

Phase: M3-S9-T2, M3-S10.
Contract: docs/01-architecture-and-repository.md#crteacher-m1-m3
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def make_labels(backbone, heads, example, *, topk: int = 512):
    raise NI("M3-S9-T4: format in docs/02 §Teacher Labels")
