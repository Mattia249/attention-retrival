"""Stadio 1: punteggio su tutte le key (riferimento PyTorch).

Fase: M2-S7-T1 (kernel fuso: M4-S12-T1).
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def score_all(enc, index, *, cached=None, only_new: bool = False):
    """Punteggio per token [N] fp16. only_new: valuta solo i vettori nuovi, somma cached."""
    raise NI("M2-S7-T1")
