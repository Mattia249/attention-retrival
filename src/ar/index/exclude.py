"""Regole dei token esclusi e byte dei flags.

Fase: M2-S6-T1 (default deciso da M0-S1-T4).
Contratto: docs/01-architettura-e-repository.md#arindex-m2
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations
NI = NotImplementedError




def flags_for(token_ids, meta, exclude: list[str]):
    """Byte di flags (docs/02 §flags.bin); i token con il bit 0 hanno punteggio 0."""
    raise NI("M2-S6-T1")


def token_norms(backbone, token_stream, layers: list[int]) -> dict:
    """Percentili di norma(h) per categoria di token: decide index.exclude (M0-S1-T4)."""
    raise NI("M0-S1-T4")
