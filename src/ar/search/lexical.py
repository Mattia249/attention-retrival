"""BM25 sui blocchi di layout.

Fase: M2-S7-T3.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Window

NI = NotImplementedError


def build_lexical_index(blocks, *, lang: str = "it"):
    """Indice bm25s costruito durante l'ingestion (stemming italiano: V9)."""
    raise NI("M2-S7-T3")


def bm25_search(question: str, k: int) -> list[Window]:
    raise NI("M2-S7-T3: su blocchi, tagliati a ~96 token")
