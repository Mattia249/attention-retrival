"""Generatore posizionale su token di documento, prova di sviluppo a K=128.

Eseguire dalla radice con .venv/Scripts/python scripts/prova_pool_posizionale.py.
Regole congelate in runs/2026-11-28-audit-studente/PROTOCOLLO_GENERATORE.txt.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import defaultdict

import numpy as np

import sonda6_dev1 as dev
from ar.train import data
from ar.train import eval_rapida as E
from sonda6_comune import RADICE, bootstrap_cluster

PAROLA = re.compile(r"[^\W_]+", re.UNICODE)
OUT = RADICE / "runs/2026-11-28-audit-studente"


class IndicePosizionale:
    def __init__(self, corpus):
        self.lim = corpus.limiti
        self.post = defaultdict(dict)
        for d, doc_id in enumerate(corpus.doc_ids):
            parole, inizi = [], []
            for m in PAROLA.finditer(corpus.testi[doc_id]):
                parole.append(m.group().casefold())
                inizi.append(m.start())
            tok = np.searchsorted(corpus.offsets[d][:, 1], inizi, side="right")
            pos = defaultdict(list)
            for p, t in zip(parole, tok, strict=True):
                if t < len(corpus.offsets[d]) and not corpus.esclusi[self.lim[d] + t]:
                    pos[p].append(t)
            for p, lista in pos.items():
                self.post[p][d] = np.array(lista, np.int32)
        self.idf = {
            p: math.log((len(corpus.doc_ids) + 1) / (len(v) + 0.5)) for p, v in self.post.items()
        }

    def proponi(self, domanda, prior, esistenti, n=32):
        termini = {p.casefold() for p in PAROLA.findall(domanda)} & self.idf.keys()
        termini = sorted(termini, key=lambda p: (-self.idf[p], p))[:12]
        inizi, valori, documenti = [], [], []
        for d, (s, e) in enumerate(zip(self.lim[:-1], self.lim[1:], strict=True)):
            occ = [(self.post[p][d], self.idf[p]) for p in termini if d in self.post[p]]
            if not occ:
                continue
            a = np.unique(
                np.clip(np.concatenate([pos for pos, _ in occ]) - 48, 0, max(0, e - s - 96))
            )
            score = np.zeros(len(a))
            for pos, idf in occ:
                tf = pos.searchsorted(a + 96) - pos.searchsorted(a)
                score += idf * tf / (1 + tf)
            inizi.append(a + s)
            valori.append(score)
            documenti.append(np.full(len(a), d))
        if not valori:
            return []
        a, sc, doc = map(np.concatenate, (inizi, valori, documenti))
        sc += 0.5 * sc.std() * np.asarray(prior)[doc]
        visti = defaultdict(list)
        for d, x, y, *_ in esistenti:
            visti[d].append((x, y))
        uscita = []
        for i in np.argsort(-sc, kind="stable"):
            d, x = int(doc[i]), int(a[i])
            y = min(x + 96, int(self.lim[d + 1]))
            if any(2 * (min(y, b) - max(x, a0)) >= min(y - x, b - a0) for a0, b in visti[d]):
                continue
            uscita.append((d, x, y))
            visti[d].append((x, y))
            if len(uscita) >= n:
                break
        return uscita


def miscela(lista, nuove):
    out = []
    for i, finestra in enumerate(lista[:96]):
        out.append(finestra)
        if (i + 1) % 3 == 0 and i // 3 < len(nuove):
            out.append(nuove[i // 3])
    viste = {tuple(w[:3]) for w in out}
    return out + [w for w in lista[96:] if tuple(w[:3]) not in viste]


def main():
    meta, rows = dev.carica_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    qs = {q["qid"]: q["question"] for q in data.leggi_jsonl(dev.DOMANDE_JSONL)}
    valide = set(dev.qid_validi())
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        gruppi = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    t0 = time.perf_counter()
    indice = IndicePosizionale(corpus)
    print(f"Indice pronto in {time.perf_counter() - t0:.1f} s", flush=True)
    risultati = []
    for r in rows:
        if r["qid"] not in valide:
            continue
        lista = r["rrf"]
        t0 = time.perf_counter()
        nuove = indice.proponi(qs[r["qid"]], r["lp"], lista[:96])
        mix = miscela(lista, nuove)
        record = dict(
            qid=r["qid"], gruppo=gruppi[r["doc_id"]], ms=1000 * (time.perf_counter() - t0)
        )
        for nome, ordine in (("base", lista), ("mix", mix)):
            for met, iv in (
                ("pool", [w[:3] for w in ordine[:128]]),
                ("2K", E.applica_budget(ordine, 2048)),
            ):
                cov = E.coperture_span_token(iv, corpus, r["di"], r["oro"]["spans"][:1])
                record[f"{nome}_{met}"] = cov[0]
        risultati.append(record)
    assert {r["qid"] for r in risultati} == valide and len(risultati) == len(valide)
    with (OUT / "generatore_domande.jsonl").open("w", encoding="utf8") as f:
        for r in risultati:
            print(json.dumps(r), file=f)
    out = {
        "ms_p50_p95": np.percentile([r["ms"] for r in risultati], [50, 95]).tolist(),
        "n": len(risultati),
    }
    for met in ["pool", "2K"]:
        vec, new = [
            np.array([r[f"{nome}_{met}"] >= 0.5 for r in risultati], float)
            for nome in ["base", "mix"]
        ]
        out[met] = {
            "base": vec.mean(),
            "mix": new.mean(),
            "guadagni": int((new > vec).sum()),
            "perdite": int((new < vec).sum()),
            "delta_IC": bootstrap_cluster(new - vec, [r["gruppo"] for r in risultati]),
        }
    (OUT / "generatore.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
