"""Espansione ai confini di layout e mappatura in risultati.

Fase: M2-S8-T2.
Contratto: docs/01-architettura-e-repository.md#arsearch-m2-m4-m6
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.types import Result, Window

NI = NotImplementedError


def to_results(windows: list[Window], index, *, budget_tokens: int) -> list[Result]:
    """Espande ai blocchi, fonde le sovrapposizioni, rispetta il budget (docs/04)."""
    raise NI("M2-S8-T2")
