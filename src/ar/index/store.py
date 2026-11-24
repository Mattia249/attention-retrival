"""Scrittura e lettura dell'indice su disco (shard, manifest, hash).

Fase: M2-S6-T3.
Contratto: docs/01-architettura-e-repository.md#arindex-m2
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations




from ar.types import Block, Manifest
NI = NotImplementedError


class IndexWriter:
    def __init__(self, root, manifest: Manifest) -> None:
        raise NI("M2-S6-T3")

    def add_document(self, doc, blocks: list[Block], token_ids, keys_fp16, flags, token_block) -> None:
        raise NI("M2-S6-T3")

    def close(self) -> None:
        """Scrive manifest, tabelle e controlla gli hash."""
        raise NI("M2-S6-T3")


class IndexReader:
    """keys_int8 / scales / flags / doc_bounds in VRAM; keys_fp16 in RAM (stadio 1.5)."""

    def __init__(self, root, *, device: str = "cuda", load_fp16: bool = False) -> None:
        raise NI("M2-S6-T3: rifiuta indici con hash dell'indexer diverso")

    def keys_fp16(self, spans):
        raise NI("M2-S6-T3")

    def blocks_for(self, token_start: int, token_end: int) -> list[Block]:
        raise NI("M2-S6-T3")

    def text(self, token_start: int, token_end: int) -> str:
        raise NI("M2-S6-T3")
