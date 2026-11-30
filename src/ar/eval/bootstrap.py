"""Bootstrap appaiato e regola dei margini.

Fase: M0-S2-T5.
Contratto: docs/01-architettura-e-repository.md#areval-m0 e
docs/04-protocollo-di-valutazione.md §Confronto tra due sistemi.

Il margine di ``decide`` e` nella stessa unita` della metrica (recall in [0, 1]: il +-3 punti
provvisorio di ``configs/eval.yaml: bootstrap.margin_points`` e` ``margin = 0.03``).
"""

from __future__ import annotations

import numpy as np

from ar.types import BootstrapResult


def paired_bootstrap(a, b, n: int = 10_000, seed: int = 0) -> BootstrapResult:
    """Intervallo al 95% della differenza media ``a - b``, domanda per domanda (docs/04)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"a e b devono essere vettori della stessa lunghezza: {a.shape} {b.shape}")
    if len(a) == 0:
        raise ValueError("bootstrap su zero domande")
    rng = np.random.default_rng(seed)
    d = a - b
    # a blocchi di righe: n x len(d) indici interi puo' essere grande (10.000 x 1.115 = 89 MB)
    boots = np.empty(n, dtype=float)
    passo = max(1, 4_000_000 // len(d))
    for i in range(0, n, passo):
        k = min(passo, n - i)
        boots[i : i + k] = d[rng.integers(0, len(d), size=(k, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return BootstrapResult(mean=float(d.mean()), lo=float(lo), hi=float(hi), n=n, seed=seed)


def decide(res: BootstrapResult, margin: float) -> str:
    """``batte`` / ``perde`` / ``pareggio`` / ``inconclusivo`` (docs/04)."""
    if res.lo > 0:
        return "batte"
    if res.hi < 0:
        return "perde"
    if -margin <= res.lo and res.hi <= margin:
        return "pareggio"
    return "inconclusivo"
