"""Attention head scoring and selection (QRHead, T0) — M1-S4-T3, PREREG gate B.

Contract: docs/01-architecture-and-repository.md#crteacher-m1-m3.

For each example (~8K context tokens, question with ``Query: {q}`` template,
answer span in context tokens), the context is processed ONCE
(:func:`cr.model.attention.build_prefix`), then query rows for the question and
null query ``Query: N/A`` are evaluated against the same cache. A head's score
on an example is the ICR mass (:func:`cr.teacher.icr.icr_calibrate`) placed by
the question rows onto the answer span. Ranking averages across examples.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "QRExample",
    "ALL_HEADS",
    "example_from_text",
    "jaccard",
    "score_heads",
    "select_heads",
    "heads_table",
]

FULL_LAYERS = (3, 7, 11, 15, 19, 23)
ALL_HEADS = [(li, h) for li in FULL_LAYERS for h in range(8)]


@dataclass
class QRExample:
    """One example: context, templated question, null query, answer span (context tokens)."""

    ctx_ids: np.ndarray
    q_ids: np.ndarray
    q_start: int  # first real question token (after template): rows < q_start are ignored
    null_ids: np.ndarray
    null_start: int
    span: tuple[int, int]  # context token range [a, b)
    meta: dict = field(default_factory=dict)


def example_from_text(
    tokenizer, ctx_ids, question: str, span: tuple[int, int], *, meta=None, template=None
):
    """Build a :class:`QRExample` with the production question template and null query."""
    from cr.teacher.icr import NULL_QUERY
    from cr.train import data as D

    template = template or D.QUERY_TEMPLATE
    q_ids, q_start = D.encode_question(tokenizer, question, template, D.MAX_QUERY_TOKENS)
    n_ids, n_start = D.encode_question(tokenizer, NULL_QUERY, template, D.MAX_QUERY_TOKENS)
    return QRExample(
        ctx_ids=np.asarray(ctx_ids),
        q_ids=q_ids,
        q_start=int(q_start),
        null_ids=n_ids,
        null_start=int(n_start),
        span=(int(span[0]), int(span[1])),
        meta=dict(meta or {}),
    )


def heads_table(matrix: np.ndarray, heads=ALL_HEADS, n_discarded=None):
    """DataFrame (layer, head, mean ICR mass, standard error) from ``[n_examples, n_heads]``."""
    import pandas as pd

    m = np.asarray(matrix, dtype=np.float64)
    n = m.shape[0]
    se = m.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(m.shape[1], np.nan)
    df = pd.DataFrame(
        {
            "layer": [t[0] for t in heads],
            "head": [t[1] for t in heads],
            "mean_icr_mass": m.mean(axis=0),
            "std_error": se,
            "n_examples": n,
            "n_discarded": 0 if n_discarded is None else np.asarray(n_discarded, dtype=int),
        }
    )
    df["rank"] = df["mean_icr_mass"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("rank").reset_index(drop=True)


def score_heads(
    backbone,
    examples: list[QRExample],
    *,
    icr: bool = True,
    heads=None,
    min_mass: float | None = None,
    block: int = 8192,
    progress=None,
):
    """For each full-attention (layer, head): calibrated mass from question to answer span,
    averaged over examples. Returns DataFrame sorted by rank; ``df.attrs["per_example"]``
    holds the ``[n_examples, n_heads]`` matrix and ``df.attrs["heads"]`` lists the heads.

    ``icr=False``: question attention mass (row mean, renormalized over document)
    without subtracting the null query.
    """
    import torch

    from cr.model.attention import build_prefix
    from cr.teacher.icr import MIN_MASS_DEFAULT, icr_calibrate

    heads = list(heads or ALL_HEADS)
    min_mass = MIN_MASS_DEFAULT if min_mass is None else min_mass
    masses = np.zeros((len(examples), len(heads)))
    discarded = np.zeros(len(heads), dtype=int)
    timings = {"n_prefill_tokens": 0, "prefill_s": 0.0, "n_continuations": 0, "continuations_s": 0.0}
    for e, ex in enumerate(examples):
        a, b = ex.span
        if not (0 <= a < b <= len(ex.ctx_ids)):
            raise ValueError(
                f"example {e}: span {ex.span} out of bounds for {len(ex.ctx_ids)} tokens"
            )
        pf = build_prefix(backbone, ex.ctx_ids, block=block)
        aq = pf.continue_with(ex.q_ids, heads)[:, ex.q_start :, :]
        if icr:
            an = pf.continue_with(ex.null_ids, heads)[:, ex.null_start :, :]
            cal, diag = icr_calibrate(aq, an, min_mass=min_mass)
            discarded += diag["discarded"].cpu().numpy().astype(int)
        else:
            m = aq.mean(dim=1)
            cal = m / m.sum(-1, keepdim=True).clamp_min(1e-30)
        masses[e] = cal[:, a:b].sum(-1).cpu().numpy()
        timings["n_prefill_tokens"] += pf.n_ctx
        timings["prefill_s"] += pf.seconds
        timings["n_continuations"] += pf.n_continuations
        timings["continuations_s"] += pf.continuation_seconds
        del pf, aq
        if progress is not None:
            progress(e + 1, len(examples))
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    df = heads_table(masses, heads, discarded)
    df.attrs["per_example"] = masses
    df.attrs["heads"] = heads
    df.attrs["timings"] = timings
    return df


def select_heads(scores, k: int = 16) -> list[tuple[int, int]]:
    """Top ``k`` heads by mean ICR mass (tie-break: lowest layer, then head)."""
    d = scores.sort_values(["mean_icr_mass", "layer", "head"], ascending=[False, True, True])
    return [(int(r.layer), int(r.head)) for r in d.head(k).itertuples()]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0
