"""Bootstrap appaiato e regola dei margini.

Fase: M0-S2-T5.
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import BootstrapResult

NI = NotImplementedError


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> BootstrapResult:
    """Intervallo al 95% della differenza, domanda per domanda (docs/04)."""
    raise NI("M0-S2-T5")


def decide(res: BootstrapResult, margin: float) -> str:
    """batte / perde / pareggio / inconclusivo."""
    raise NI("M0-S2-T5")
