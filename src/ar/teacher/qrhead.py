"""Punteggio e selezione delle teste di attenzione (T0).

Fase: M1-S4-T3.
Contratto: docs/01-architettura-e-repository.md#arteacher-m1-m3
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def score_heads(backbone, examples, *, icr: bool = True):
    """Per ogni (layer, testa): massa calibrata dalla domanda allo span di risposta."""
    raise NI("M1-S4-T3")


def select_heads(scores, k: int = 16) -> list[tuple[int, int]]:
    raise NI("M1-S4-T3")
