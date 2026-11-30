"""Baseline QRRetriever in-context: il tetto del progetto (M1-S4-T4, M1-S5-T1, cancello C della PREREG QRHead).

Il documento (a finestre di 32K con 4K di sovrapposizione, come la produzione: ``piano_finestre``) si
processa UNA volta per finestra con una cache (:func:`ar.model.attention.costruisci_prefisso`); poi,
per ogni domanda del documento, le righe di query (template ``Query: {q}``) si processano contro la cache
e si ricava l'attenzione delle teste selezionate sui token della finestra. La query neutra ``N/A`` si
calcola una volta per finestra e vale per tutte le domande. Punteggio per token:

* PRIMARIO: somma sulle teste della massa ICR GREZZA ``max(0, media_domanda - media_neutra)`` (non
  rinormalizzata: le finestre sono flussi indipendenti e la rinormalizzazione per finestra cancellerebbe
  l'evidenza fra finestre);
* SECONDARIO: somma sulle teste della distribuzione ICR rinormalizzata per testa e per finestra.

Per ogni token si tiene il punteggio della finestra che lo possiede (``[tieni_da, fine)``, come gli
hidden w32k di produzione). Poi smoothing (media mobile per documento sui token validi), picchi con
soppressione dei non-massimi, finestre da 96 token (stesse funzioni della produzione).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

__all__ = ["ConfigQR", "QRRetriever", "scegli_finestre_raggio", "localize"]


@dataclass
class ConfigQR:
    finestra: int = 32768
    sovrapposizione: int = 4096
    blocco: int = 8192
    smoothing: int = 15
    raggio_nms: int = 48
    larghezza: int = 96
    n_picchi: int = 300
    min_mass: float = 1e-3


def scegli_finestre_raggio(sm, limiti: np.ndarray, finestra: int, raggio: int, n_max: int):
    """Come ``scripts/dump_candidati.py::scegli_finestre_raggio`` (copia: la libreria non importa gli script).

    Dopo ogni picco ``p`` si sopprimono i token con ``|t - p| < raggio`` dentro lo stesso documento; la
    finestra restituita e' di larghezza ``finestra`` centrata su ``p`` e spinta dentro il documento.
    """
    import math
    from bisect import bisect_right

    import torch

    sm = sm.clone()
    lim = limiti.tolist()
    out = []
    for _ in range(n_max):
        p = int(torch.argmax(sm))
        v = float(sm[p])
        if v == -math.inf:
            break
        d = bisect_right(lim, p) - 1
        s, e = lim[d], lim[d + 1]
        a = min(max(p - finestra // 2, s), max(s, e - finestra))
        out.append((d, a, min(a + finestra, e), v))
        sm[max(p - raggio + 1, s) : min(p + raggio, e)] = -math.inf
    return out


@dataclass
class TempiQR:
    n_token_prefill: int = 0
    prefill_s: float = 0.0
    n_neutre: int = 0
    neutra_s: float = 0.0
    n_domande_finestra: int = 0  # coppie (domanda, finestra)
    continuazioni_s: float = 0.0
    n_domande: int = 0
    secondi_picchi: float = 0.0
    log: list = field(default_factory=list)

    def somma(self, altro: TempiQR) -> None:
        for k in ("n_token_prefill", "prefill_s", "n_neutre", "neutra_s", "n_domande_finestra", "continuazioni_s", "n_domande", "secondi_picchi"):
            setattr(self, k, getattr(self, k) + getattr(altro, k))


class QRRetriever:
    def __init__(self, bb, tokenizer, heads, cfg: ConfigQR | None = None, *, scegli_finestre=None):
        self.bb = bb
        self.tok = tokenizer
        self.heads = [tuple(h) for h in heads]
        self.cfg = cfg or ConfigQR()
        self.scegli_finestre = scegli_finestre or scegli_finestre_raggio

    # ------------------------------------------------------------------ punteggi per token

    def punteggi_documento(self, ids, domande: list[str]):
        """``(primario [nq, n], secondario [nq, n], tempi)`` su GPU, per ``domande`` sul documento ``ids``.

        ``ids``: token del documento (tokenizzazione del backbone, senza speciali).
        """
        import torch

        from ar.model.attention import costruisci_prefisso
        from ar.teacher.icr import NEUTRA, icr_calibrate
        from ar.train import data as D
        from ar.train.hidden import piano_finestre

        c = self.cfg
        dev = next(self.bb.model.parameters()).device
        ids = torch.as_tensor(np.asarray(ids)).to(torch.long)
        n = int(ids.shape[0])
        enc = [D.codifica_domanda(self.tok, q, D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA) for q in domande]
        nul_ids, nul_ini = D.codifica_domanda(self.tok, NEUTRA, D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
        prim = torch.zeros((len(domande), n), dtype=torch.float32, device=dev)
        sec = torch.zeros_like(prim)
        t = TempiQR(n_domande=len(domande))
        for inizio, fine, tieni in piano_finestre(n, c.finestra, c.sovrapposizione):
            pf = costruisci_prefisso(self.bb, ids[inizio:fine], blocco=c.blocco)
            t.n_token_prefill += fine - inizio
            t.prefill_s += pf.secondi
            s0 = pf.secondi_continuazioni
            an = pf.continua(nul_ids, self.heads)[:, nul_ini:, :].mean(1)
            t.n_neutre += 1
            t.neutra_s += pf.secondi_continuazioni - s0
            s1 = pf.secondi_continuazioni
            k0 = tieni - inizio
            for i, (q_ids, q_ini) in enumerate(enc):
                aq = pf.continua(q_ids, self.heads)[:, q_ini:, :].mean(1)
                cal, diag = icr_calibrate(aq, an, min_mass=c.min_mass)
                prim[i, tieni:fine] = diag["grezza"][:, k0:].sum(0)
                sec[i, tieni:fine] = cal[:, k0:].sum(0)
                t.n_domande_finestra += 1
                del aq, cal, diag
            t.continuazioni_s += pf.secondi_continuazioni - s1
            del pf, an
        return prim, sec, t

    # ------------------------------------------------------------------ dai punteggi alle finestre

    def finestre(self, punteggio, esclusi=None):
        """Smoothing + picchi: ``[(0, a, b, valore)]`` in token del documento, per valore decrescente."""
        import torch

        from ar.train import eval_rapida as E

        c = self.cfg
        n = int(punteggio.shape[0])
        dev = punteggio.device
        lim = np.array([0, n], dtype=np.int64)
        validi = torch.ones(n, dtype=torch.bool, device=dev)
        if esclusi is not None:
            validi = torch.from_numpy(~np.asarray(esclusi)).to(dev)
        lo, hi = E.indici_smoothing(lim, c.smoothing, dev)
        sm = E.smussa(punteggio, validi, lo, hi)
        return self.scegli_finestre(sm, lim, c.larghezza, c.raggio_nms, c.n_picchi)

    def localize(self, ids, question: str, budget_tokens: int = 2048, *, esclusi=None):
        """Intervalli ``(0, a, b)`` (token del documento) restituiti entro ``budget_tokens`` per una domanda."""
        from ar.train import eval_rapida as E

        prim, _, _ = self.punteggi_documento(ids, [question])
        t0 = time.perf_counter()
        f = self.finestre(prim[0], esclusi)
        self._ultimo_picchi_s = time.perf_counter() - t0
        return E.applica_budget(f, budget_tokens)


def localize(ids, question: str, budget_tokens: int = 2048, *, retriever: QRRetriever, esclusi=None):
    """Documento + domanda nello stesso contesto; punteggio per token dalle QRHead (contratto di docs/01)."""
    return retriever.localize(ids, question, budget_tokens, esclusi=esclusi)
