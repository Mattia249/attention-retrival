"""Prova di confini di restituzione a parità di indice e ranking."""

from __future__ import annotations

import csv
import json
import re

import numpy as np

import sonda6_dev1 as dev
from ar.train import eval_rapida as E
from sonda6_comune import RADICE, bootstrap_cluster

OUT = RADICE / "runs/2026-11-28-audit-studente"
FINE_SEGMENTO = re.compile(r"\n+|[.?!;](?=\s|$)")


def confini(corpus):
    out = []
    for doc_id, off, base in zip(corpus.doc_ids, corpus.offsets, corpus.limiti[:-1], strict=True):
        testo = corpus.testi[doc_id]
        caratteri = [x.end() for x in FINE_SEGMENTO.finditer(testo)]
        token = np.searchsorted(off[:, 1], caratteri, side="right")
        out.append(base + np.unique(np.r_[0, token, len(off)]))
    return out


def riscrivi(lista, limiti_segmenti):
    for d, a, b, *_ in lista:
        lim = limiti_segmenti[d]
        centro = (a + b - 1) // 2
        i = np.searchsorted(lim, centro, side="right") - 1
        s, e = map(int, lim[i : i + 2])
        yield (d, s, e) if 24 <= e - s <= 144 else (d, a, b)


def main():
    meta, rows = dev.carica_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    limiti_segmenti = confini(corpus)
    valide = set(dev.qid_validi())
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        famiglie = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    records = []
    for r in rows:
        if r["qid"] not in valide:
            continue
        spans = r["oro"]["spans"]
        record = {"qid": r["qid"], "gruppo": famiglie[r["doc_id"]]}
        ordini = {"base": r["rrf"], "confini": riscrivi(r["rrf"], limiti_segmenti)}
        for nome, lista in ordini.items():
            coperture = E.coperture_span_token(
                E.applica_budget(lista, 2048), corpus, r["di"], spans
            )
            record[nome] = {"primo": coperture[0], "ogni": min(coperture)}
        records.append(record)
    assert len(records) == len(valide)
    report = {"n": len(records)}
    for met in ("primo", "ogni"):
        base, modifica = [
            np.array([r[nome][met] >= 0.5 for r in records], float) for nome in ("base", "confini")
        ]
        report[met] = {
            "base": base.mean(),
            "confini": modifica.mean(),
            "delta_ic95": bootstrap_cluster(modifica - base, [r["gruppo"] for r in records]),
        }
    (OUT / "confini.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
