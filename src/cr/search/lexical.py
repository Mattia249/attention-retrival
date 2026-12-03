"""BM25 over layout blocks.

Phase: M2-S7-T3.
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Window

NI = NotImplementedError


def build_lexical_index(blocks, *, lang: str = "it"):
    """bm25s index built during ingestion (Italian stemming: V9)."""
    raise NI("M2-S7-T3")


def bm25_search(question: str, k: int) -> list[Window]:
    raise NI("M2-S7-T3: on blocks, split at ~96 tokens")
