"""Layout-boundary expansion and result mapping.

Phase: M2-S8-T2.
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Result, Window

NI = NotImplementedError


def to_results(windows: list[Window], index, *, budget_tokens: int) -> list[Result]:
    """Expand to blocks, merge overlaps, enforce token budget (docs/04)."""
    raise NI("M2-S8-T2")
