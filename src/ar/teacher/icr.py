"""Calibrazione ICR: domanda meno query neutra (M1-S4-T2).

Contratto: docs/01-architettura-e-repository.md#arteacher-m1-m3.

Per ogni testa: ``max(0, attn_domanda - attn_neutra)`` sui token del documento, poi rinormalizzata a
somma 1 sui token del documento. ``attn_domanda`` e ``attn_neutra`` sono l'attenzione MEDIA sulle righe
della domanda (rispettivamente della query neutra ``"N/A"``, stesso template): la media rende le due
scale confrontabili (la domanda ha piu' token della query neutra). L'attenzione al primo token
(sink) e agli altri hub si cancella nella differenza.

Poiche' la rinormalizzazione di una massa minuscola amplifica il rumore, sotto ``min_mass`` si
applica una MISCELA: ``lam = min(1, massa / min_mass)`` pesa la distribuzione calibrata e ``1 - lam``
la distribuzione non calibrata (attenzione della domanda rinormalizzata sul documento). Con massa 0
la testa non discrimina per quell'esempio: si usa la distribuzione non calibrata e l'esempio e'
segnalato come scartato (``scartato``).
"""

from __future__ import annotations

__all__ = ["MIN_MASS_DEFAULT", "NEUTRA", "icr_calibrate"]

NEUTRA = "N/A"
MIN_MASS_DEFAULT = 1e-3  # massa assoluta di attenzione (somma del ReLU della differenza), fissata a priori


def _media_righe(a):
    return a.mean(dim=1) if a.dim() == 3 else a


def icr_calibrate(attn_q, attn_null, *, min_mass: float = MIN_MASS_DEFAULT):
    """``max(0, attn_q - attn_null)`` rinormalizzata sui token del documento, piu' la diagnostica.

    ``attn_q`` ``[H, n_q, n_ctx]`` e ``attn_null`` ``[H, n_null, n_ctx]`` (o gia' mediate sulle righe:
    ``[H, n_ctx]``), fp32. Ritorna ``(calibrata [H, n_ctx], diag)``; ``diag``:

    * ``grezza`` ``[H, n_ctx]``: ``max(0, media_q - media_null)`` SENZA rinormalizzare (massa assoluta);
    * ``massa`` ``[H]``: somma di ``grezza`` (massa calibrata);
    * ``miscela`` ``[H]``: peso della distribuzione calibrata (1 = solo calibrata);
    * ``scartato`` ``[H]`` bool: massa nulla, uso della distribuzione non calibrata.
    """
    import torch

    aq = _media_righe(attn_q).float()
    an = _media_righe(attn_null).float()
    if aq.shape != an.shape:
        raise ValueError(f"forme diverse: {tuple(aq.shape)} contro {tuple(an.shape)}")
    grezza = (aq - an).clamp_min(0.0)
    massa = grezza.sum(-1)
    scartato = massa <= 0
    cal = grezza / massa.clamp_min(1e-30).unsqueeze(-1)
    non_cal = aq / aq.sum(-1, keepdim=True).clamp_min(1e-30)
    lam = (massa / max(min_mass, 1e-30)).clamp(max=1.0)
    out = lam.unsqueeze(-1) * cal + (1.0 - lam).unsqueeze(-1) * non_cal
    return out, {"grezza": grezza, "massa": massa, "miscela": lam, "scartato": scartato}
