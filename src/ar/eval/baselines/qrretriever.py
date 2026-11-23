"""Baseline QRRetriever in-context: il tetto del progetto.

Fase: M1-S4-T4, M1-S5-T1 (gate G1).
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def localize(document_ids, question: str, budget_tokens: int = 2048):
    """Documento + domanda nello stesso contesto; punteggio per token dalle QRHead."""
    raise NI("M1-S4-T4")
