"""BM25 baseline on full documents and chunks.

Phase: M0-S3-T3 (stemming: V9).
Contract: docs/01-architecture-and-repository.md#creval-m0
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def search(question: str, corpus, k: int = 50):
    raise NI("M0-S3-T3")
