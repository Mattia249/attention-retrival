"""Stage 1.5 variant: MaxSim with fp16 keys over 1,000 windows.

Phase: M2-S8-T3 (gate G2).
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Window

NI = NotImplementedError


def maxsim(enc, windows: list[Window], index, *, n_out: int) -> list[Window]:
    """fp16 keys read from pinned RAM; max per query vector, then sum."""
    raise NI("M2-S8-T3")
