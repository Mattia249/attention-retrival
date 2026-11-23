"""Calibrazione ICR: domanda meno query neutra.

Fase: M1-S4-T2.
Contratto: docs/01-architettura-e-repository.md#arteacher-m1-m3
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def icr_calibrate(attn_q, attn_null, *, min_mass: float):
    """max(0, attn_q - attn_null) rinormalizzata sui token del documento, piu la
    diagnostica (massa calibrata, miscela applicata, esempio scartato)."""
    raise NI("M1-S4-T2")
