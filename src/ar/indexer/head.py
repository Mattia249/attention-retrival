"""IndexerHead: proiezioni di query, key e pesi.

Fase: M3-S10-T1 (versione provvisoria in M2).
Contratto: docs/01-architettura-e-repository.md#armodelbackbone-m0-esteso-in-m1
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


class IndexerHead:
    """In M3 sara un nn.Module; qui solo il contratto. Interfaccia identica a
    ``ar.indexer.provisional``, cosi M3 sostituisce senza toccare il resto."""

    def __init__(
        self,
        hidden: int = 1024,
        n_heads: int = 16,
        dim: int = 128,
        key_norm: str = "rmsnorm",
        activation: str = "relu",
        key_mlp: bool = False,
    ) -> None:
        raise NI("M3-S10-T1")

    def keys(self, h):
        """[T, 1024] -> [T, d_I]."""
        raise NI("M3-S10-T1")

    def queries(self, h):
        """[T, 1024] -> (q [T, H_I, d_I], w [T, H_I])."""
        raise NI("M3-S10-T1")

    def score(self, q, w, k):
        """Riferimento esatto in fp32: somma_t somma_j w[t,j] * act(q[t,j] . k[s]) -> [S]."""
        raise NI("M3-S10-T1: e il riferimento dei test contro lo scoring int8")
