"""Excluded token rules and flag bytes.

Phase: M2-S6-T1 (default decided by M0-S1-T4).
Contract: docs/01-architecture-and-repository.md#crindex-m2
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def flags_for(token_ids, meta, exclude: list[str]):
    """Flags byte (docs/02 §flags.bin); tokens with bit 0 set receive score 0."""
    raise NI("M2-S6-T1")


def token_norms(backbone, token_stream, layers: list[int]) -> dict:
    """Percentiles of norm(h) by token category: decides index.exclude (M0-S1-T4)."""
    raise NI("M0-S1-T4")
