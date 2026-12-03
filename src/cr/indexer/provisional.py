"""Provisional indexer using QRHead keys.

Phase: M2-S6-T2.
Contract: docs/01-architecture-and-repository.md#cringest
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


class ProvisionalHead:
    """Key = KV head k of best QRHead; query = QRHead q on that layer."""

    def __init__(
        self, backbone, heads: list[tuple[int, int]], layer: int, *, use_rope_keys: bool = False
    ) -> None:
        raise NI("M2-S6-T2")

    def keys(self, h):
        raise NI("M2-S6-T2")

    def queries(self, h):
        raise NI("M2-S6-T2")

    def score(self, q, w, k):
        raise NI("M2-S6-T2: must match M1-S5-T2 zero-shot score")
