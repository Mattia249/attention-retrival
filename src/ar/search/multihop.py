"""Multi-hop: hop iterativi, beam, cache dei punteggi della domanda.

Fase: M6-S16.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def search_multihop(question: str, index, *, budget_tokens: int = 4096):
    raise NI("M6-S16-T3")
