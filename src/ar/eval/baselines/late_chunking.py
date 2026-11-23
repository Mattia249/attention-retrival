"""Baseline late chunking (jina-embeddings-v3).

Fase: M0-S3-T3 (licenza e adapter: V10).
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def index_document(doc, model):
    """Un vettore per blocco di layout, pooling dopo il contesto di 8.192 token."""
    raise NI("M0-S3-T3")
