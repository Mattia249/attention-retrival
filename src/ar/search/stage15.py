"""Variante stadio 1.5: MaxSim con key fp16 su 1.000 finestre.

Fase: M2-S8-T3 (gate G2).
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Window

NI = NotImplementedError


def maxsim(enc, windows: list[Window], index, *, n_out: int) -> list[Window]:
    """Key fp16 lette dalla RAM in memoria pinned; massimo per vettore, poi somma."""
    raise NI("M2-S8-T3")
