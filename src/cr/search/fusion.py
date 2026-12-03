"""Candidate fusion: Reciprocal Rank Fusion.

Phase: M2-S7-T4.
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Window

NI = NotImplementedError


def rrf(*lists: list[Window], k: int = 60, cap: int = 128) -> list[Window]:
    """Sum 1/(k + rank) at block level; cap merged windows after fusion."""
    raise NI("M2-S7-T4")
