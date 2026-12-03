"""Document ingestion orchestration: extract -> forward -> keys -> write.

Phase: M2-S6-T4.
Contract: docs/01-architecture-and-repository.md#cringest
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def ingest_document(doc, index_writer, backbone, head, cfg) -> dict:
    """Ingest one document end-to-end; returns per-phase timings."""
    raise NI("M2-S6-T4")
