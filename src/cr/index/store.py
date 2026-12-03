"""On-disk index reading and writing (shards, manifest, hashes).

Phase: M2-S6-T3.
Contract: docs/01-architecture-and-repository.md#crindex-m2
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

from cr.types import Block, Manifest

NI = NotImplementedError


class IndexWriter:
    def __init__(self, root, manifest: Manifest) -> None:
        raise NI("M2-S6-T3")

    def add_document(self, doc, blocks: list[Block], token_ids, keys_fp16, flags, token_block) -> None:
        raise NI("M2-S6-T3")

    def close(self) -> None:
        """Writes manifest, tables, and verifies hashes."""
        raise NI("M2-S6-T3")


class IndexReader:
    """keys_int8 / scales / flags / doc_bounds in VRAM; keys_fp16 in RAM (stage 1.5)."""

    def __init__(self, root, *, device: str = "cuda", load_fp16: bool = False) -> None:
        raise NI("M2-S6-T3: reject indices with mismatched indexer hash")

    def keys_fp16(self, spans):
        raise NI("M2-S6-T3")

    def blocks_for(self, token_start: int, token_end: int) -> list[Block]:
        raise NI("M2-S6-T3")

    def text(self, token_start: int, token_end: int) -> str:
        raise NI("M2-S6-T3")
