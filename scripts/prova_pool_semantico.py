"""Prova di generazione semantica per token sul corpus intero di dev1."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

import sonda6_dev1 as dev
from ar.search.semantico import Encoder, Indice, alterna
from ar.train import data
from ar.train import eval_rapida as E
from sonda6_comune import RADICE, bootstrap_cluster

OUT = RADICE / "runs/2026-11-28-audit-studente"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data_run = dev.CHECKPOINT["vecchio"][0]
    meta, rows = dev.carica_dump(data_run)
    c = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    qs = {q["qid"]: q["question"] for q in data.leggi_jsonl(dev.DOMANDE_JSONL)}
    valide = set(dev.qid_validi())
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        gruppi = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    encoder = Encoder()
    t0 = time.perf_counter()
    indice = Indice(c, encoder)
    torch.cuda.synchronize()
    tempi_indice = time.perf_counter() - t0
    print(
        f"Indice pronto, {len(indice.vec)} posizioni compreso padding in {tempi_indice:.1f} s",
        flush=True,
    )
    risultati = []
    for r in rows:
        if r["qid"] not in valide:
            continue
        t0 = time.perf_counter()
        sem = indice.cerca(encoder.query(qs[r["qid"]]), r["lp"])
        mix = alterna(r["rrf"], sem)
        rec = dict(qid=r["qid"], gruppo=gruppi[r["doc_id"]], ms=1000 * (time.perf_counter() - t0))
        for nome, lista in (("base", r["rrf"]), ("sem", sem), ("mix", mix)):
            for met, iv in (
                ("pool", [w[:3] for w in lista[:128]]),
                ("2K", E.applica_budget(lista, 2048)),
            ):
                rec[f"{nome}_{met}"] = E.coperture_span_token(
                    iv, c, r["di"], r["oro"]["spans"][:1]
                )[0]
        risultati.append(rec)
        if len(risultati) % 100 == 0:
            print(len(risultati), "domande", flush=True)
    assert len(risultati) == len(valide) == len({r["qid"] for r in risultati})
    with (OUT / "semantico_domande.jsonl").open("w", encoding="utf8") as f:
        for r in risultati:
            print(json.dumps(r), file=f)
    out = {
        "n": len(risultati),
        "ms_p50_p95": np.percentile([r["ms"] for r in risultati[10:]], [50, 95]).tolist(),
        "secondi_indice": tempi_indice,
        "dimensione_vettori_byte": indice.vec.nbytes,
    }
    for met in ("pool", "2K"):
        v = {
            nome: np.array([r[f"{nome}_{met}"] >= 0.5 for r in risultati], float)
            for nome in ("base", "sem", "mix")
        }
        out[met] = {nome: float(val.mean()) for nome, val in v.items()}
        out[met]["delta_IC"] = bootstrap_cluster(
            v["mix"] - v["base"], [r["gruppo"] for r in risultati]
        )
        out[met]["guadagni"] = int((v["mix"] > v["base"]).sum())
        out[met]["perdite"] = int((v["mix"] < v["base"]).sum())
    (OUT / "semantico.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
