"""Smoothing, picchi, finestre, deduplicazione.

Fase: M2-S7-T2.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Window

NI = NotImplementedError


def pick_windows(scores, index, *, n: int, width: int, smoothing: int) -> list[Window]:
    """Smoothing a box per documento (mai attraverso i confini), picchi con
    soppressione dei non-massimi, finestre centrate, deduplicazione."""
    raise NI("M2-S7-T2")
