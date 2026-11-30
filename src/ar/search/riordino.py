"""Riordino multi-vettore a profondita' K (stile MaxSim), funzioni pure.

Definizioni fissate in ``runs/2026-11-27-riordino-multivettore/PREREG.md`` §1 prima del codice.

La produzione somma sui vettori di query ``t`` per OGNI token del corpus, poi prende il massimo
sulla finestra: ``max_s sum_t g_t(s)``. Qui si inverte l'ordine: per ogni vettore ``t`` si prende il
massimo sui token della finestra, poi si somma: ``sum_t max_s g_t(s)``, con
``g_t(s) = sum_j w[t, j] * act(q[t, j] . k[s])`` (somma pesata sulle teste PRIMA del massimo; ``w``
lineare e con segno). Con un solo vettore di query (T = 1) i due coincidono.

Il prior di documento e' quello di produzione: ``punteggio' = punteggio + lam * sigma * logp(doc)``,
con ``sigma`` = deviazione standard (``ddof = 0``) dei ``punteggio`` delle K candidate della domanda.
Ordine finale: le K candidate per ``punteggio'`` decrescente (parita': ordine della lista di
partenza, ordinamento stabile), poi le finestre oltre K nell'ordine originale.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

K_RRF = 60  # costante dell'RRF di produzione (scripts/diagnosi_indexer.py)


def _act(x: Tensor, activation: str) -> Tensor:
    return torch.relu(x) if activation == "relu" else x


def g_per_token(q: Tensor, w: Tensor, k: Tensor, activation: str = "relu") -> Tensor:
    """``g[t, s] = sum_j w[t, j] * act(q[t, j] . k[s])``: ``q`` [T, H, d], ``w`` [T, H], ``k`` [S, d] -> [T, S].

    La somma sui t di ``g`` e' il punteggio per token della produzione (``IndexerHead.score``).
    I vettori di query con ``w = 0`` (padding) hanno ``g = 0`` per ogni ``s``.
    """
    q = q.float()
    w = w.float()
    k = k.float()
    t, h, d = q.shape
    a = _act(q.reshape(t * h, d) @ k.T, activation)  # [T*H, S]
    return (a.view(t, h, -1) * w.unsqueeze(-1)).sum(dim=1)


def punteggi_finestre_maxsim(
    q: Tensor,
    w: Tensor,
    k_finestre: Tensor,
    maschera: Tensor | None = None,
    activation: str = "relu",
    blocco: int = 128,
) -> Tensor:
    """Punteggio MaxSim di ``K`` finestre: ``k_finestre`` [K, S, d] (S = lunghezza massima, con padding).

    ``maschera`` [K, S] bool: True per i token veri (i token di padding non entrano nel massimo).
    Ritorna ``[K]``: ``sum_t max_{s in finestra} g_t(s)``. A blocchi di ``blocco`` finestre.
    """
    n, s, d = k_finestre.shape
    out = []
    for i in range(0, n, blocco):
        kb = k_finestre[i : i + blocco]
        nb = kb.shape[0]
        g = g_per_token(q, w, kb.reshape(nb * s, d), activation).view(q.shape[0], nb, s)
        if maschera is not None:
            g = g.masked_fill(~maschera[i : i + blocco].unsqueeze(0), float("-inf"))
        out.append(g.max(dim=2).values.sum(dim=0))
    return torch.cat(out) if out else torch.zeros(0, device=q.device)


def punteggio_finestra_maxsim(q: Tensor, w: Tensor, k_finestra: Tensor, activation: str = "relu") -> Tensor:
    """Punteggio MaxSim di UNA finestra ``k_finestra`` [S, d] (scalare)."""
    return punteggi_finestre_maxsim(q, w, k_finestra.unsqueeze(0), None, activation)[0]


def punteggio_prior(punteggi: Sequence[float], lp_doc: Sequence[float], lam: float = 0.5) -> np.ndarray:
    """``punteggio + lam * sigma * logp(doc)``, ``sigma`` = std (ddof=0) di ``punteggi`` (le K candidate)."""
    p = np.asarray(punteggi, dtype=np.float64)
    if p.size == 0:
        return p
    sigma = float(p.std())
    return p + lam * sigma * np.asarray(lp_doc, dtype=np.float64)


def riordina(
    candidati: Sequence[tuple],
    punteggi: Sequence[float],
    lp: Sequence[float],
    k: int,
    lam: float = 0.5,
) -> tuple[list[tuple], np.ndarray]:
    """Riordina le prime ``k`` finestre di ``candidati`` (ognuna ``(doc, a, b, ...)``).

    ``punteggi``: MaxSim delle prime ``k`` (o piu': si usano le prime ``k``); ``lp``: log-prior per
    indice di documento. Ritorna ``(lista, punteggio_con_prior)``: la lista ha la stessa lunghezza di
    ``candidati``; ``punteggio_con_prior`` ha una voce per ciascuna delle K riordinate (nell'ordine di
    partenza, non ordinato). ``k <= 0``: lista invariata.
    """
    cand = list(candidati)
    k = max(0, min(int(k), len(cand)))
    if k == 0:
        return cand, np.zeros(0)
    p = np.asarray(punteggi[:k], dtype=np.float64)
    lpd = np.array([lp[c[0]] for c in cand[:k]], dtype=np.float64)
    pp = punteggio_prior(p, lpd, lam)
    ordine = np.argsort(-pp, kind="stable")  # parita': ordine originale
    return [cand[i] for i in ordine] + cand[k:], pp


def riordina_s2(
    candidati: Sequence[tuple], punteggio_con_prior: Sequence[float], k: int, k_rrf: int = K_RRF
) -> list[tuple]:
    """Variante S2: RRF (``k_rrf``, pesi 1:1) tra il rango di produzione e il rango per ``punteggio'``.

    Le finestre sono le stesse nelle due liste, quindi il rango si prende per identita' (indice), non
    per sovrapposizione; le oltre-K restano nell'ordine originale. Parita': rango di produzione.
    """
    cand = list(candidati)
    k = max(0, min(int(k), len(cand)))
    if k == 0:
        return cand
    pp = np.asarray(punteggio_con_prior[:k], dtype=np.float64)
    ordine = np.argsort(-pp, kind="stable")
    rango_nuovo = np.empty(k, dtype=np.int64)
    rango_nuovo[ordine] = np.arange(1, k + 1)
    rrf = 1.0 / (k_rrf + np.arange(1, k + 1)) + 1.0 / (k_rrf + rango_nuovo)
    fin = np.argsort(-rrf, kind="stable")
    return [cand[i] for i in fin] + cand[k:]
