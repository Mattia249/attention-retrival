"""Fusione dei candidati: Reciprocal Rank Fusion.

Fase: M2-S7-T4.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Window

NI = NotImplementedError


def rrf(*lists: list[Window], k: int = 60, cap: int = 128) -> list[Window]:
    """Somma 1/(k + rango) a livello di blocco; tetto di cap finestre dopo la fusione."""
    raise NI("M2-S7-T4")
