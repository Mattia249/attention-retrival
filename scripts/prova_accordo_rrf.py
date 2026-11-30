"""RRF con accordo per sovrapposizione, a candidati fissi sul dev interno."""

from __future__ import annotations

import csv
import json

import numpy as np

import sonda6_dev1 as dev
from ar.train import eval_rapida as E
from sonda6_comune import RADICE, bootstrap_cluster

OUT = RADICE / "runs/2026-11-28-audit-studente"


def rrf_due(sinistra, destra, min_meta):
    ordinati = []
    for lato, (lista, altra) in enumerate(((sinistra, destra), (destra, sinistra))):
        cand = np.asarray([w[:3] for w in altra], dtype=np.int64).reshape(-1, 3)
        doc, a, b = cand.T
        for i, (d, x, y, *_) in enumerate(lista):
            sovrapposti = np.minimum(b, y) - np.maximum(a, x)
            ok = (doc == d) & (sovrapposti > 0)
            if min_meta:
                ok &= sovrapposti * 2 >= np.minimum(y - x, b - a)
            score = 1 / (61 + i)
            if ok.any():
                score += 1 / (61 + int(np.argmax(ok)))
            ordinati.append((-score, lato, i, (d, x, y)))
    # sort tuple usa la stessa risoluzione delle parità di ranghi della produzione
    senza_dup = dict.fromkeys(item[-1] for item in sorted(ordinati))
    return list(senza_dup)[:400]


def main():
    meta, righe = dev.carica_dump(dev.CHECKPOINT["vecchio"][0])
    valide = set(dev.qid_validi())
    corpus = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        famiglie = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    records = []
    for r in righe:
        if r["qid"] not in valide:
            continue
        head, bm25 = r["head"][:300], r["bm25"]
        assert rrf_due(head, bm25, False) == [tuple(w[:3]) for w in r["rrf"]]
        fusioni = {"base": r["rrf"], "meta": rrf_due(head, bm25, True)}
        esito = {"gruppo": famiglie[r["doc_id"]]}
        for nome, lista in fusioni.items():
            iv = E.applica_budget(lista, 2048)
            per_span = E.coperture_span_token(iv, corpus, r["di"], r["oro"]["spans"])
            esito[nome] = [per_span[0] >= 0.5, min(per_span) >= 0.5]
        records.append(esito)
    assert len(records) == len(valide)
    report = {"n": len(records)}
    for i, nome in enumerate(("primo", "ogni")):
        a, b = [np.array([r[s][i] for r in records], float) for s in ("base", "meta")]
        report[nome] = {
            "base": float(a.mean()),
            "soglia_meta": float(b.mean()),
            "delta_ic95": bootstrap_cluster(b - a, [r["gruppo"] for r in records]),
        }
    (OUT / "accordo_rrf.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
