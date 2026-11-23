"""Costruzione della sequenza di token e della mappa token -> blocco.

Fase: M2-S6-T1.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def build_sequence(doc, blocks, tokenizer, *, title_first: bool = True):
    """Titolo e indice in testa, testo in ordine di lettura, marcatori di pagina."""
    raise NI("M2-S6-T1: token_block, flags e offset per ogni token")
