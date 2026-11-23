"""Backbone Qwen3.5-0.8B congelato, troncato a L.

Fase: M0-S1-T2, esteso in M1-S4-T2.
Contratto: docs/01-architettura-e-repository.md#armodelbackbone-m0-esteso-in-m1
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

from ar.config import BackboneCfg
from ar.types import PrefixCache

NI = NotImplementedError


class Backbone:
    """Qwen3.5-0.8B in bf16, decoder layer troncati a L, nessuna LM head."""

    def __init__(self, cfg: BackboneCfg) -> None:
        raise NI("M0-S1-T2: caricamento (V1), troncamento a L, attn_impl")

    def encode(self, input_ids, *, pixel_values=None, image_grid=None):
        """Hidden state in uscita dal layer L: [T, 1024] bf16."""
        raise NI("M0-S1-T2: confronto con hidden_states[L] del modello intero")

    def encode_prefix(self, input_ids) -> PrefixCache:
        """KV dei layer di attenzione piena + stato DeltaNet, da riusare."""
        raise NI("M1-S4-T2")

    def encode_continuation(self, cache: PrefixCache, input_ids):
        """Hidden state al layer L dei soli token nuovi, condizionati sul prefisso."""
        raise NI("M1-S4-T2")

    def full_attention_layers(self) -> list[int]:
        """Indici dei layer di attenzione piena fino a L (dal config, V2)."""
        raise NI("M0-S1-T2: lettura del campo layer_types della config (V2)")
