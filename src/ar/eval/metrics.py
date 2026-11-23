"""Metriche: recall a budget, copertura, recall@k, nDCG.

Fase: M0-S2-T5.
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def recall_at_budget(results, gold, budget, tokenizer) -> float:
    """Troncamento all'ultima unita, sovrapposizioni contate una volta sola (docs/04)."""
    raise NI("M0-S2-T5")


def coverage(results, gold, budget, tokenizer) -> float:
    raise NI("M0-S2-T5")


def all_hops_covered(results, gold, budget, tokenizer, min_cov: float = 0.5) -> bool:
    raise NI("M0-S2-T5")


def recall_at_k(results, gold, k: int, threshold: float = 0.5) -> float:
    raise NI("M0-S2-T5")


def ndcg_at_k(results, gold, k: int = 10) -> float:
    raise NI("M0-S2-T5")
