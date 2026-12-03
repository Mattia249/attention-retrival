"""High-level retrieval API.

Phase: M2-S8-T4 (multi-hop M6, API M6-S18).
Contract: docs/01-architecture-and-repository.md#crsearch-m2-m4-m6
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Result

NI = NotImplementedError


class Retriever:
    def search(self, question: str, *, budget_tokens: int = 2048) -> list[Result]:
        raise NI("M2-S8-T4")

    def search_multihop(self, question: str, *, budget_tokens: int = 4096) -> list[Result]:
        raise NI("M6-S16-T3")
