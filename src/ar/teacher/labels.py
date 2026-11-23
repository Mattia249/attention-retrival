"""Etichette del teacher: top-512 + massa residua.

Fase: M3-S9-T2, M3-S10.
Contratto: docs/01-architettura-e-repository.md#arteacher-m1-m3
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def make_labels(backbone, heads, example, *, topk: int = 512):
    raise NI("M3-S9-T4: formato in docs/02 §Etichette del teacher")
