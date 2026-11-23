"""Documenti piu lunghi della finestra del modello.

Fase: M2-S6-T1.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def split_windows(token_ids, *, window: int, overlap: int):
    """Finestre da ~200K token con 4K di sovrapposizione; bit 5 sui duplicati."""
    raise NI("M2-S6-T1")
