"""Prova multiscala sugli stessi vettori per token, solo dev1."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import zip_longest

import numpy as np
import torch

import sonda6_dev1 as dev
from ar.search.semantico import TILE, Encoder, Indice, alterna
from ar.train import data
from ar.train import eval_rapida as E
from sistema_finale import _priorita_processo
from sonda6_comune import RADICE, bootstrap_cluster

OUT = RADICE / "runs/2026-11-28-audit-studente"


class Scala:
    def __init__(self, indice, larghezza):
        span = indice.spans
        # Una finestra corta copre tre gruppi. L'ultima corta inizia L-3 gruppi dopo.
        salto = larghezza - 3
        partenze = np.flatnonzero(span[:-salto, 0] == span[salto:, 0])
        ultime = partenze + salto
        self.spans = np.column_stack([span[partenze, 0], span[partenze, 1], span[ultime, 2]])
        self.docs = torch.as_tensor(self.spans[:, 0], device="cuda")
        self.tile = indice.tiles[partenze, 0]
        self.larghezza = larghezza

    def cerca(self, ridotti, prior, n=16):
        # Riduzione progressiva per tenere in VRAM una sola matrice query x finestre.
        best = ridotti[:, self.tile]
        for t in range(1, self.larghezza):
            torch.maximum(best, ridotti[:, self.tile + t], out=best)
        score = best.float().sum(0)
        validi = torch.isfinite(score)
        score += 0.5 * score[validi].std(unbiased=False) * prior[self.docs]
        sc = score.cpu().numpy()
        raggio = TILE * self.larghezza // 2
        occupati = defaultdict(list)
        out = []
        for i in np.argsort(-sc, kind="stable"):
            if not np.isfinite(sc[i]):
                break
            d, a, b = map(int, self.spans[i])
            c = (a + b) // 2
            if any(abs(c - p) < raggio for p in occupati[d]):
                continue
            occupati[d].append(c)
            out.append((d, a, b))
            if len(out) == n:
                break
        return out


def massimi(indice, q):
    blocchi = []
    for a in range(0, len(indice.vec), 131072):
        sim = q @ indice.vec[a : a + 131072].T
        sim.masked_fill_(~indice.ok[None, a : a + 131072], float("-inf"))
        blocchi.append(sim.reshape(len(q), -1, TILE).amax(2))
    return torch.cat(blocchi, dim=1)


def miscela(lista, media, lunga):
    # Mantiene l'ordine interno di ciascuna scala e il suffisso del mix originario.
    out = []
    for i, coppia in enumerate(zip_longest(media, lunga)):
        out.extend(lista[6 * i : 6 * (i + 1)])
        out.extend(w for w in coppia if w is not None)
    out.extend(lista[6 * max(len(media), len(lunga)) :])
    uniche = {}
    for w in out:
        uniche.setdefault(tuple(w[:3]), w)
    return list(uniche.values())


@torch.inference_mode()
def main():
    priorita = _priorita_processo()
    print(priorita, flush=True)
    torch.set_num_threads(3)
    meta, righe = dev.carica_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    domande = {q["qid"]: q["question"] for q in data.leggi_jsonl(dev.DOMANDE_JSONL)}
    valide = set(dev.qid_validi())
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        gruppi = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    encoder = Encoder()
    indice = Indice(corpus, encoder)
    scale = [Scala(indice, larghezza) for larghezza in (6, 12)]
    records = []
    for r in righe:
        qid = r["qid"]
        if qid not in valide:
            continue
        q = encoder.query(domande[qid])
        mix = alterna(r["rrf"], indice.cerca(q, r["lp"]))
        rid = massimi(indice, q)
        prior = torch.as_tensor(r["lp"], device="cuda", dtype=torch.float32)
        nuova = miscela(mix, *(s.cerca(rid, prior) for s in scale))
        record = {"gruppo": gruppi[r["doc_id"]]}
        for nome, lista in (("mix", mix), ("multi", nuova)):
            for k in (128, 256):
                iv = [w[:3] for w in lista[:k]]
                record[nome, f"pool{k}"] = E.coperture_span_token(
                    iv, corpus, r["di"], r["oro"]["spans"][:1]
                )[0]
            cov = E.coperture_span_token(
                E.applica_budget(lista, 2048), corpus, r["di"], r["oro"]["spans"]
            )
            record[nome, "primo"] = cov[0]
            record[nome, "ogni"] = min(cov)
        records.append(record)
        if len(records) % 100 == 0:
            print(len(records), "domande", flush=True)
    assert len(records) == len(valide)
    report = {"n": len(records), "priorita": priorita}
    for met in ("pool128", "pool256", "primo", "ogni"):
        a, b = [
            np.array([r[nome, met] >= 0.5 for r in records], float) for nome in ("mix", "multi")
        ]
        report[met] = {
            "mix": float(a.mean()),
            "multi": float(b.mean()),
            "delta_ic95": bootstrap_cluster(b - a, [r["gruppo"] for r in records]),
        }
    (OUT / "multiscala.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
