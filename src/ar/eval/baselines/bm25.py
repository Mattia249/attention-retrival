"""Baseline BM25 su documenti interi e su chunk.

Fase: M0-S3-T3 (stemming: V9).
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def search(question: str, corpus, k: int = 50):
    raise NI("M0-S3-T3")
