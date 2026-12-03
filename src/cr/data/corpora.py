"""Nested corpora: 1M subset of 10M subset of 50M tokens.

Phase: M0-S3-T4.
Contract: docs/01-architecture-and-repository.md#crdata
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def build_nested(out_dir: str, sizes=(1_000_000, 10_000_000, 50_000_000)):
    raise NI("M0-S3-T4: distractors must match document type only")
