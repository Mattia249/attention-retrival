"""Selezione esatta di picchi con soppressione per documento."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
import torch


def finestre_picchi(punteggi, limiti, larghezza, raggio, massimo):
    """Riproduce argmax ripetuto per punteggi finiti e posizioni escluse a -inf.

    Ogni picco elimina al più 2*raggio-1 posizioni. Per ottenere K picchi basta
    ordinare il prefisso K*(2*raggio-1). A parità precede il token più a sinistra.
    """
    if raggio < 1 or larghezza < 1:
        raise ValueError("Raggio e larghezza devono essere positivi")
    if massimo <= 0 or punteggi.numel() == 0:
        return []

    quanti = min(punteggi.numel(), massimo * (2 * raggio - 1))
    valori, posizioni = torch.topk(punteggi, quanti, sorted=False)
    soglia = valori.min()
    sopra = valori > soglia
    uguali = int(quanti - sopra.sum().item())
    # Un topk CUDA non sceglie necessariamente i primi token a pari score.
    pari = torch.nonzero(punteggi == soglia, as_tuple=True)[0][:uguali]
    scelte = torch.cat((posizioni[sopra], pari))
    pos = scelte.cpu().numpy()
    val = punteggi[scelte]
    if val.dtype == torch.bfloat16:
        val = val.float()
    val = val.cpu().numpy()
    ordine = np.lexsort((pos, -val))
    limiti = limiti.tolist()
    presi = {}
    out = []
    for i in ordine:
        v = float(val[i])
        if v == -float("inf"):
            break
        p = int(pos[i])
        d = bisect_right(limiti, p) - 1
        cella = p // raggio
        if any(
            abs(p - presi.get((d, c), -2 * raggio)) < raggio for c in range(cella - 1, cella + 2)
        ):
            continue
        presi[d, cella] = p
        s, e = limiti[d], limiti[d + 1]
        a = min(max(p - larghezza // 2, s), max(s, e - larghezza))
        out.append((d, a, min(a + larghezza, e), v))
        if len(out) == massimo:
            break
    return out
