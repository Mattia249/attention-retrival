"""Ricalcolo dell'attenzione delle righe di query.

Fase: M1-S4-T1 (test numerico: V3).
Contratto: docs/01-architettura-e-repository.md#armodelattention-m1
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations

NI = NotImplementedError


def query_rows_attention(backbone, context_ids, query_ids, heads):
    """Attenzione dalle righe della domanda a tutte le posizioni precedenti.

    heads: lista di (layer, head). Ritorna [n_heads, n_q, n_ctx] fp32.
    Mai materializzare n_ctx x n_ctx: si calcola a blocchi di 32K posizioni.
    """
    raise NI("M1-S4-T1: hook su q/k, norme, RoPE parziale, mappa GQA (V3)")
