"""Stage 1: scoring over all keys (PyTorch reference).

Phase: M2-S7-T1 (fused kernel: M4-S12-T1).
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def score_all(enc, index, *, cached=None, only_new: bool = False):
    """Per-token score [N] fp16. only_new: evaluate only new vectors, add cached."""
    raise NI("M2-S7-T1")
