"""API di alto livello della ricerca.

Fase: M2-S8-T4 (multi-hop M6, API M6-S18).
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Result

NI = NotImplementedError


class Retriever:
    def search(self, question: str, *, budget_tokens: int = 2048) -> list[Result]:
        raise NI("M2-S8-T4")

    def search_multihop(self, question: str, *, budget_tokens: int = 4096) -> list[Result]:
        raise NI("M6-S16-T3")
