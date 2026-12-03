"""Smoothing, peaks, windows, deduplication.

Phase: M2-S7-T2.
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Window

NI = NotImplementedError


def pick_windows(scores, index, *, n: int, width: int, smoothing: int) -> list[Window]:
    """Per-document box smoothing (never across doc boundaries), non-max-suppressed
    peaks, centered windows, deduplication."""
    raise NI("M2-S7-T2")
