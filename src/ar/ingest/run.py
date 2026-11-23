"""Orchestrazione di un documento: estrai -> forward -> key -> scrivi.

Fase: M2-S6-T4.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def ingest_document(doc, index_writer, backbone, head, cfg) -> dict:
    """Un documento dall'inizio alla fine; ritorna i tempi per fase."""
    raise NI("M2-S6-T4")
