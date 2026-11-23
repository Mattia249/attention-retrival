"""Codifica della domanda in vettori di query.

Fase: M2-S7-T1.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def encode_query(backbone, head, question: str, cfg):
    """Template "Query: {q}", tetto a query.max_vectors: ritorna QueryEncoding."""
    raise NI("M2-S7-T1")
