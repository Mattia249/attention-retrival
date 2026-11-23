"""Baseline RAG a chunk con reranker.

Fase: M0-S3-T3 (Qwen3-Embedding/Reranker: V12).
Contratto: docs/01-architettura-e-repository.md#areval-m0
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def search(question: str, corpus, budget_tokens: int = 2048):
    raise NI("M0-S3-T3")
