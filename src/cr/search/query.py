"""Encode the question into query vectors.

Phase: M2-S7-T1.
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def encode_query(backbone, head, question: str, cfg):
    """Template "Query: {q}", capped at query.max_vectors: returns QueryEncoding."""
    raise NI("M2-S7-T1")
