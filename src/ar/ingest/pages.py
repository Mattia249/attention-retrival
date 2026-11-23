"""Selezione e render delle pagine con tabelle e figure.

Fase: M5-S14-T1.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def select_pages(doc_id, blocks, *, max_pages: int = 30) -> list[int]:
    """Pagine da renderizzare: solo quelle con tabelle complesse o figure."""
    raise NI("M5-S14-T1")


def render_pages(path, pages: list[int], *, dpi: int = 100) -> list[bytes]:
    """Render PNG delle pagine selezionate."""
    raise NI("M5-S14-T1")
