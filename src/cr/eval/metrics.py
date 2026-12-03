"""Metrics: recall at budget, coverage, recall@k, nDCG.

Phase: M0-S2-T5.
Contract: docs/01-architecture-and-repository.md#creval-m0
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def recall_at_budget(results, gold, budget, tokenizer) -> float:
    """Truncates at the last unit; overlaps counted only once (docs/04)."""
    raise NI("M0-S2-T5")


def coverage(results, gold, budget, tokenizer) -> float:
    raise NI("M0-S2-T5")


def all_hops_covered(results, gold, budget, tokenizer, min_cov: float = 0.5) -> bool:
    raise NI("M0-S2-T5")


def recall_at_k(results, gold, k: int, threshold: float = 0.5) -> float:
    raise NI("M0-S2-T5")


def ndcg_at_k(results, gold, k: int = 10) -> float:
    raise NI("M0-S2-T5")
