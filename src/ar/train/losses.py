"""Loss: KL nel documento (distillazione) e InfoNCE a livello di span.

Fase: M3-S10-T2, M3-S10-T2.
Contratto: docs/01-architettura-e-repository.md#artrain
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def kl_document(scores, labels):
    """KL sulla distribuzione top-512 + massa residua uniforme."""
    raise NI("M3-S10-T2")


def infonce_span(scores, answer_spans, negatives):
    """Rende i punteggi confrontabili tra documenti."""
    raise NI("M3-S10-T2")
