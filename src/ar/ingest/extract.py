"""Estrazione di testo, bbox e blocchi di layout da PDF.

Fase: M0-S1-T3.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Block

NI = NotImplementedError


def extract_pdf(path, layout_model=None) -> tuple[str, list[Block]]:
    """Testo in ordine di lettura (con marcatori di pagina) e blocchi di layout."""
    raise NI("M0-S1-T3: PyMuPDF per testo/bbox + LayoutModel.predict(page)")


def extract_pages(path) -> list[str]:
    """Testo di ogni pagina, in ordine di lettura, con offset di carattere."""
    raise NI("M0-S1-T3")
