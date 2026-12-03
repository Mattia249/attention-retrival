"""Key quantization: per-channel scales, int8, int4, PQ, 1-bit.

Phase: M2-S6-T3 (int8); M4-S12 (int4/PQ).
Contract: docs/01-architecture-and-repository.md#crindex-m2
and the phase file cited in ``NotImplementedError``.

Skeleton placeholder (M0-S1-T1): signatures match the contract; bodies are
implemented in the referenced sprint.
"""

from __future__ import annotations

NI = NotImplementedError


def fit_channel_scales(keys_sample):
    """[d_I] = max|k_c| / 127, estimated on a sample and fixed per index_version."""
    raise NI("M2-S6-T3")


def quantize_int8(keys, scales):
    """int8 [T, d_I]."""
    raise NI("M2-S6-T3")


def fold_query(q, scales):
    """q'_c = q_c * s_c, then per-vector int8: (q_int8, s_q)."""
    raise NI("M2-S6-T3")
