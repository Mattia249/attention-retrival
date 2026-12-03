"""ICR calibration: question minus null query (M1-S4-T2).

Contract: docs/01-architecture-and-repository.md#crteacher-m1-m3.

For each head: ``max(0, attn_q - attn_null)`` over document tokens, then
renormalized to sum to 1 over document tokens. ``attn_q`` and ``attn_null`` are
MEAN attention over query rows (and neutral query ``"N/A"``, same template):
averaging makes both scales comparable (the question has more tokens than the
null query). Attention to the first token (sink) and other hubs cancels out.

Because renormalizing tiny mass amplifies noise, below ``min_mass`` a MIXTURE is
applied: ``lam = min(1, mass / min_mass)`` weights the calibrated distribution and
``1 - lam`` weights the uncalibrated distribution (query attention renormalized on
the document). When mass is 0, the head does not discriminate on that example: the
uncalibrated distribution is used and the example is flagged as discarded.
"""

from __future__ import annotations

__all__ = ["MIN_MASS_DEFAULT", "NULL_QUERY", "icr_calibrate"]

NULL_QUERY = "N/A"
MIN_MASS_DEFAULT = 1e-3  # absolute attention mass (sum of ReLU diff), fixed a priori


def _mean_rows(a):
    return a.mean(dim=1) if a.dim() == 3 else a


def icr_calibrate(attn_q, attn_null, *, min_mass: float = MIN_MASS_DEFAULT):
    """``max(0, attn_q - attn_null)`` renormalized on document tokens, plus diagnostics.

    ``attn_q`` ``[H, n_q, n_ctx]`` and ``attn_null`` ``[H, n_null, n_ctx]`` (or already
    averaged over rows: ``[H, n_ctx]``), fp32. Returns ``(calibrated [H, n_ctx], diag)``:

    * ``raw`` ``[H, n_ctx]``: ``max(0, mean_q - mean_null)`` WITHOUT renormalization;
    * ``mass`` ``[H]``: sum of ``raw`` (calibrated mass);
    * ``mix`` ``[H]``: calibrated distribution weight (1 = calibrated only);
    * ``discarded`` ``[H]`` bool: zero mass, fell back to uncalibrated distribution.
    """
    import torch

    aq = _mean_rows(attn_q).float()
    an = _mean_rows(attn_null).float()
    if aq.shape != an.shape:
        raise ValueError(f"shape mismatch: {tuple(aq.shape)} vs {tuple(an.shape)}")
    raw = (aq - an).clamp_min(0.0)
    mass = raw.sum(-1)
    discarded = mass <= 0
    cal = raw / mass.clamp_min(1e-30).unsqueeze(-1)
    uncal = aq / aq.sum(-1, keepdim=True).clamp_min(1e-30)
    lam = (mass / max(min_mass, 1e-30)).clamp(max=1.0)
    out = lam.unsqueeze(-1) * cal + (1.0 - lam).unsqueeze(-1) * uncal
    return out, {"raw": raw, "mass": mass, "mix": lam, "discarded": discarded}
