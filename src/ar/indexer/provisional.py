"""Indice provvisorio con le key delle QRHead.

Fase: M2-S6-T2.
Contratto: docs/01-architettura-e-repository.md#aringest
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


class ProvisionalHead:
    """Key = k della testa KV della migliore QRHead; query = q delle QRHead di quel layer."""

    def __init__(
        self, backbone, heads: list[tuple[int, int]], layer: int, *, use_rope_keys: bool = False
    ) -> None:
        raise NI("M2-S6-T2")

    def keys(self, h):
        raise NI("M2-S6-T2")

    def queries(self, h):
        raise NI("M2-S6-T2")

    def score(self, q, w, k):
        raise NI("M2-S6-T2: deve coincidere con il punteggio zero-shot di M1-S5-T2")
