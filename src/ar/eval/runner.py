"""Esecuzione di un sistema su un set e scrittura del record.

Fase: M0-S2-T5.
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def run(system, questions, out_dir, *, budgets=(1024, 2048, 4096)):
    """Scrive per_question.jsonl, summary.json, config.yaml, meta.json (docs/02)."""
    raise NI("M0-S2-T5")
