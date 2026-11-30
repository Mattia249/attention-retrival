"""Benchmark NMS su GPU alta priorità con verifica di equivalenza prima dei tempi."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ar.search.picchi import finestre_picchi
from dump_candidati import scegli_finestre_raggio
from sistema_finale import _priorita_processo


def misura(fun, scores, corpus):
    tempi = []
    for _ in range(16):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fun(scores, corpus, 96, 48, 300)
        torch.cuda.synchronize()
        tempi.append(1000 * (time.perf_counter() - t0))
    return np.percentile(tempi[3:], [50, 95]).tolist()


def main():
    priorita = _priorita_processo()
    print(priorita, flush=True)
    torch.manual_seed(20261128)
    risultati = {"priorita": priorita, "misure": {}}
    for n in (1_000_000, 10_000_000):
        corpus = np.arange(0, n + 1, 20_000)
        esito = {}
        for nome, scores in (
            ("continui", torch.randn(n, device="cuda")),
            ("molte_parita", torch.randint(0, 4, (n,), device="cuda").float()),
        ):

            assert scegli_finestre_raggio(scores, corpus, 96, 48, 300) == finestre_picchi(
                scores, corpus, 96, 48, 300
            )
            esito[nome] = {
                "storico": misura(scegli_finestre_raggio, scores, corpus),
                "topk": misura(finestre_picchi, scores, corpus),
            }
        risultati["misure"][str(n)] = esito
        print(n, esito, flush=True)
    out = Path(__file__).resolve().parents[1] / "runs/2026-11-28-audit-studente"
    (out / "picchi_latenza.json").write_text(json.dumps(risultati, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
