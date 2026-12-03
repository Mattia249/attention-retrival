"""Token sequence and token -> block map construction.

Phase: M2-S6-T1.
Contract: docs/01-architecture-and-repository.md#cringest
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def build_sequence(doc, blocks, tokenizer, *, title_first: bool = True):
    """Title and table of contents first, text in reading order, page markers."""
    raise NI("M2-S6-T1: token_block, flags, and offsets for every token")
