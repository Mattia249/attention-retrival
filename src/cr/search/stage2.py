"""Stage 2: reranking with QRHead and ICR.

Phase: M2-S8-T1 (trained: M6-S17).
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Window

NI = NotImplementedError


def rerank(
    question: str, windows: list[Window], backbone, heads, *, icr: bool = True, mask: str = "causal"
) -> list[Window]:
    """Windows pass through once in best_near_question order, followed by two
    continuations (true question and null query) for ICR."""
    raise NI("M2-S8-T1")
