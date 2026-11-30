"""Punteggio e selezione delle teste di attenzione (QRHead, T0) — M1-S4-T3, cancello B della PREREG.

Contratto: docs/01-architettura-e-repository.md#arteacher-m1-m3.

Per ogni esempio (contesto di ~8K token, domanda col template ``Query: {q}``, span di risposta in token
del contesto) si processa il contesto UNA volta (:func:`ar.model.attention.costruisci_prefisso`), poi
si calcolano le righe di query della domanda e della query neutra ``Query: N/A`` contro la stessa cache.
Il punteggio di una testa su un esempio e' la massa ICR (:func:`ar.teacher.icr.icr_calibrate`) che le
righe della domanda mettono sullo span di risposta. La classifica e' la media sugli esempi.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "QRExample",
    "TUTTE_LE_TESTE",
    "esempio_da_testo",
    "jaccard",
    "score_heads",
    "select_heads",
    "tabella_teste",
]

LAYER_PIENI = (3, 7, 11, 15, 19, 23)
TUTTE_LE_TESTE = [(li, h) for li in LAYER_PIENI for h in range(8)]


@dataclass
class QRExample:
    """Un esempio: contesto, domanda col template, query neutra, span di risposta (token del contesto)."""

    ctx_ids: np.ndarray
    q_ids: np.ndarray
    q_start: int  # primo token della domanda vera (dopo il template): le righe < q_start non contano
    null_ids: np.ndarray
    null_start: int
    span: tuple[int, int]  # token del contesto [a, b)
    meta: dict = field(default_factory=dict)


def esempio_da_testo(tokenizer, ctx_ids, question: str, span: tuple[int, int], *, meta=None, template=None):
    """Costruisce un :class:`QRExample` con la domanda del template di produzione e la query neutra."""
    from ar.teacher.icr import NEUTRA
    from ar.train import data as D

    template = template or D.TEMPLATE_DOMANDA
    q_ids, q_ini = D.codifica_domanda(tokenizer, question, template, D.MAX_TOKEN_DOMANDA)
    n_ids, n_ini = D.codifica_domanda(tokenizer, NEUTRA, template, D.MAX_TOKEN_DOMANDA)
    return QRExample(
        ctx_ids=np.asarray(ctx_ids),
        q_ids=q_ids,
        q_start=int(q_ini),
        null_ids=n_ids,
        null_start=int(n_ini),
        span=(int(span[0]), int(span[1])),
        meta=dict(meta or {}),
    )


def tabella_teste(matrice: np.ndarray, teste=TUTTE_LE_TESTE, n_scartati=None):
    """DataFrame (layer, head, massa media, errore standard) da una matrice ``[n_esempi, n_teste]``."""
    import pandas as pd

    m = np.asarray(matrice, dtype=np.float64)
    n = m.shape[0]
    se = m.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(m.shape[1], np.nan)
    df = pd.DataFrame(
        {
            "layer": [t[0] for t in teste],
            "head": [t[1] for t in teste],
            "massa_icr_media": m.mean(axis=0),
            "errore_standard": se,
            "n_esempi": n,
            "n_scartati": 0 if n_scartati is None else np.asarray(n_scartati, dtype=int),
        }
    )
    df["rango"] = df["massa_icr_media"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("rango").reset_index(drop=True)


def score_heads(
    backbone,
    examples: list[QRExample],
    *,
    icr: bool = True,
    teste=None,
    min_mass: float | None = None,
    blocco: int = 8192,
    progresso=None,
):
    """Per ogni (layer, testa) dei layer di attenzione piena: massa calibrata dalla domanda allo span di
    risposta, media sugli esempi. DataFrame ordinato per rango; ``df.attrs["per_esempio"]`` e' la matrice
    ``[n_esempi, n_teste]`` delle masse e ``df.attrs["teste"]`` l'elenco delle teste nell'ordine delle colonne.

    ``icr=False``: massa dell'attenzione della domanda (media sulle righe, rinormalizzata sul documento)
    senza sottrarre la query neutra.
    """
    import torch

    from ar.model.attention import costruisci_prefisso
    from ar.teacher.icr import MIN_MASS_DEFAULT, icr_calibrate

    teste = list(teste or TUTTE_LE_TESTE)
    min_mass = MIN_MASS_DEFAULT if min_mass is None else min_mass
    masse = np.zeros((len(examples), len(teste)))
    scartati = np.zeros(len(teste), dtype=int)
    tempi = {"n_token_prefill": 0, "prefill_s": 0.0, "n_continuazioni": 0, "continuazioni_s": 0.0}
    for e, ex in enumerate(examples):
        a, b = ex.span
        if not (0 <= a < b <= len(ex.ctx_ids)):
            raise ValueError(f"esempio {e}: span {ex.span} fuori dal contesto di {len(ex.ctx_ids)} token")
        pf = costruisci_prefisso(backbone, ex.ctx_ids, blocco=blocco)
        aq = pf.continua(ex.q_ids, teste)[:, ex.q_start :, :]
        if icr:
            an = pf.continua(ex.null_ids, teste)[:, ex.null_start :, :]
            cal, diag = icr_calibrate(aq, an, min_mass=min_mass)
            scartati += diag["scartato"].cpu().numpy().astype(int)
        else:
            m = aq.mean(dim=1)
            cal = m / m.sum(-1, keepdim=True).clamp_min(1e-30)
        masse[e] = cal[:, a:b].sum(-1).cpu().numpy()
        tempi["n_token_prefill"] += pf.n_ctx
        tempi["prefill_s"] += pf.secondi
        tempi["n_continuazioni"] += pf.n_continuazioni
        tempi["continuazioni_s"] += pf.secondi_continuazioni
        del pf, aq
        if progresso is not None:
            progresso(e + 1, len(examples))
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    df = tabella_teste(masse, teste, scartati)
    df.attrs["per_esempio"] = masse
    df.attrs["teste"] = teste
    df.attrs["tempi"] = tempi
    return df


def select_heads(scores, k: int = 16) -> list[tuple[int, int]]:
    """Le ``k`` teste con la massa ICR media piu' alta (a parita': layer, poi testa piu' bassi)."""
    d = scores.sort_values(["massa_icr_media", "layer", "head"], ascending=[False, True, True])
    return [(int(r.layer), int(r.head)) for r in d.head(k).itertuples()]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0
