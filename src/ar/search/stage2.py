"""Stadio 2: rerank con QRHead e ICR.

Fase: M2-S8-T1 (addestrato: M6-S17).
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Window

NI = NotImplementedError


def rerank(
    question: str, windows: list[Window], backbone, heads, *, icr: bool = True, mask: str = "causal"
) -> list[Window]:
    """Le finestre passano una volta sola, in ordine best_near_question; poi due
    continuazioni (domanda vera e query neutra) per l'ICR."""
    raise NI("M2-S8-T1")
