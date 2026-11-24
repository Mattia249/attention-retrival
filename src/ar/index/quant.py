"""Quantizzazione delle key: scale per canale, int8, int4, PQ, 1 bit.

Fase: M2-S6-T3 (int8); M4-S12 (int4/PQ).
Contratto: docs/01-architettura-e-repository.md#arindex-m2
e il file della fase citato nei ``NotImplementedError``.

Segnaposto dello scheletro (M0-S1-T1): le firme sono quelle del contratto,
i corpi si scrivono nello sprint indicato.
"""

from __future__ import annotations
NI = NotImplementedError




def fit_channel_scales(keys_sample):
    """[d_I] = max|k_c| / 127, stimate su un campione e poi fisse per index_version."""
    raise NI("M2-S6-T3")


def quantize_int8(keys, scales):
    """int8 [T, d_I]."""
    raise NI("M2-S6-T3")


def fold_query(q, scales):
    """q'_c = q_c * s_c, poi int8 per vettore: (q_int8, s_q)."""
    raise NI("M2-S6-T3")
