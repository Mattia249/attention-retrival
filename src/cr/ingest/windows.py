"""Documents longer than the model context window.

Phase: M2-S6-T1.
Contract: docs/01-architecture-and-repository.md#cringest
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def split_windows(token_ids, *, window: int, overlap: int):
    """~200K-token windows with 4K overlap; bit 5 set on duplicates."""
    raise NI("M2-S6-T1")
