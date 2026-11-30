"""Distillazione esplorativa della sonda 4 e replay del dev1 sul pool di produzione.

Uso dalla radice: .venv/Scripts/python -X utf8 scripts/studente_sonda4.py
Parametri e criterio congelati in runs/2026-11-28-audit-studente/PROTOCOLLO.txt.
"""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import riordino_multivettore as mv
import sonda6_dev1 as dev
from ar.search import riordino
from ar.train import eval_rapida as evalr
from ar.train import hidden
from sonda6_comune import NEGATIVI, RADICE, bootstrap_cluster, carica_coppie, vista

OUT = RADICE / "runs/2026-11-28-audit-studente"
TEACHER = RADICE / "runs/2026-11-28-sonda4"
TRAIN = RADICE / "runs/2026-11-27-sonde-meccanismi"
DIM = 64
SEED = 20261128


def proietta(h, matrice):
    h = h.float()
    return F.normalize((h.sign() * h.abs().sqrt()) @ matrice, dim=-1).half()


def caratteristiche(q, finestre):
    # Le viste di una stessa domanda hanno qui tutte 96 token.
    sim = (finestre @ q.T).float()
    migliore = sim.amax(dim=1)
    top = sim.topk(4, dim=1).values.mean(dim=1)
    return torch.stack(
        [
            migliore.mean(1),
            migliore.amin(1),
            migliore.amax(1),
            migliore.std(1, unbiased=False),
            top.mean(1),
            top.amin(1),
            top.amax(1),
            sim.amax(2).mean(1),
            sim.mean((1, 2)),
            sim.std((1, 2), unbiased=False),
            F.cosine_similarity(finestre.float().mean(1), q.float().mean(0)[None]),
        ],
        dim=1,
    )


def fit(matrice):
    rows, meta = carica_coppie()
    base = dict(zip(meta["doc_ids"], meta["limiti"][:-1], strict=True))
    voci = torch.load(TRAIN / "domande-train-cpu.pt", weights_only=False, map_location="cpu")[
        "voci"
    ]
    with np.load(TEACHER / "punteggi_train.npz") as z:
        assert z["qid"].tolist() == [r["qid"] for r in rows]
        targets = z["L_chiede"]
    docs = {}
    X, y = [], []
    for r, target in zip(rows, targets, strict=True):
        h, inizio = voci[r["qid"]]
        q = proietta(h[inizio:].cuda(), matrice)
        finestre, valori = [], []
        for i, nome in enumerate(("positivo", *NEGATIVI)):
            w = r[nome]
            if w is None:
                continue
            d = w["doc"]
            if d not in docs:
                docs[d] = hidden.leggi_hidden(RADICE / "data/hidden/train-L12-w32k", d)
            a, b = w["a"] - base[d], w["b"] - base[d]
            finestre.append(docs[d][a:b])
            valori.append(target[i])
        vettori = proietta(hidden.a_torch_bf16(np.stack(finestre), "cuda"), matrice)
        x = caratteristiche(q, vettori).double().cpu().numpy()
        X.extend(x - x.mean(0))
        y.extend(valori - np.mean(valori))
    X, y = np.asarray(X), np.asarray(y)
    scala = X.std(0).clip(1e-8)
    X /= scala
    pesi = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y) / scala
    np.savez(OUT / "studente.npz", pesi=pesi, seed=SEED, dimensione=DIM)
    return torch.tensor(pesi, device="cuda", dtype=torch.float32)


def indice(meta, matrice):
    chiavi = torch.empty((meta["limiti"][-1], DIM), device="cuda", dtype=torch.float16)
    for d, s in zip(meta["doc_ids"], meta["limiti"][:-1], strict=True):
        h = hidden.leggi_hidden(meta["hidden_dir"], d)
        for a in range(0, len(h), 8192):
            blocco = hidden.a_torch_bf16(h[a : a + 8192], "cuda")
            chiavi[s + a : s + a + len(blocco)] = proietta(blocco, matrice)
    return chiavi


def misure(lista, ctx, r):
    di = r["di"]
    spans = r["oro"]["spans"]
    iv = evalr.applica_budget(lista, 2048)
    char = evalr.copertura_oro(iv, ctx["corpus"], di, spans[:1])
    aggregata = evalr.copertura_oro(iv, ctx["corpus"], di, spans)
    token = evalr.coperture_span_token(iv, ctx["corpus"], di, spans)
    return dict(car=char, aggregata=aggregata, token=token[0], ogni=min(token))


def leggi_jsonl(file):
    with file.open(encoding="utf8") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(SEED)
    matrice = torch.randn(1024, DIM, generator=gen).cuda() / DIM**0.5
    pesi = fit(matrice)
    print("Fit completato sulle 300 domande di train.", flush=True)
    voci = torch.load(dev.CACHE_DOMANDE, weights_only=False, map_location="cpu")["voci"]
    teacher = leggi_jsonl(TEACHER / "punteggi_dev1_sonda4.jsonl")
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        famiglia = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    risultati = {}
    chiavi = None
    for ck in dev.CHECKPOINT:
        ctx = dev.contesto_checkpoint(ck, print)
        meta, corpus = ctx["meta"], ctx["corpus"]
        if chiavi is None:
            chiavi = indice(meta, matrice)
            identita = (meta["hidden_dir"], meta["doc_ids"], meta["limiti"])
        assert identita == (meta["hidden_dir"], meta["doc_ids"], meta["limiti"])
        ref = leggi_jsonl(TEACHER / f"per_question_dev1_{ck}.jsonl")
        assert set(ref) == set(dev.qid_validi()) == set(teacher)
        records, tempi = [], []
        max_diff = 0.0
        for r in ctx["righe"]:
            qid = r["qid"]
            if qid not in ref:
                continue
            cand = r["rrf"]
            k = dev.K
            qq, ww = ctx["query"](qid)
            score = mv.maxsim_candidati(ctx["head"], qq, ww, ctx["keys"], cand, k)
            _, pp = riordino.riordina(cand, score, r["lp"], k)
            s2 = dev.ordine_s2_indici(pp, k)
            torch.cuda.synchronize()
            start = time.perf_counter()
            viste = []
            for d, a, b, *_ in cand[:k]:
                s = meta["limiti"][d]
                va, vb = vista(a - s, b - s, meta["limiti"][d + 1] - s)
                viste.append((d, s + va, s + vb))
            inizi = torch.tensor([v[1] for v in viste], device="cuda")
            assert all(b - a == 96 for _, a, b in viste)
            finestre = chiavi[inizi[:, None] + torch.arange(96, device="cuda")]
            h, iniz = voci[qid]
            q = proietta(h[iniz:].cuda(), matrice)
            score = (caratteristiche(q, finestre) @ pesi).cpu().numpy()
            docs = [v[0] for v in viste]
            lp = np.asarray(r["lp"])[docs]
            nuovo = dev.ordine_rrf_di_ordini(s2, riordino.punteggio_prior(score, lp), k)
            lista = dev.lista_da_indici(cand, nuovo, k)
            tempi.append((time.perf_counter() - start) * 1000)
            tab = {tuple(v[:3]): v[3] for v in teacher[qid]["v"]}
            tscore = [tab[v] for v in viste]
            ordine_t = dev.ordine_rrf_di_ordini(s2, riordino.punteggio_prior(tscore, lp), k)
            liste = {
                "prod": cand,
                "S2": dev.lista_da_indici(cand, s2, k),
                "docente": dev.lista_da_indici(cand, ordine_t, k),
                "studente": lista,
            }
            valori = {nome: misure(ordine, ctx, r) for nome, ordine in liste.items()}
            for nome, storico in (("prod", "prod"), ("S2", "S2"), ("docente", "RRF(S2,nuovo)")):
                max_diff = max(max_diff, abs(valori[nome]["car"] - ref[qid]["cov"][storico][1]))
            records.append(
                dict(
                    qid=qid,
                    gruppo=famiglia[r["doc_id"]],
                    doc=r["doc_id"],
                    span=len(r["oro"]["spans"]),
                    prior_std=float(np.std(r["lp"])),
                    valori=valori,
                )
            )
        assert len({r["qid"] for r in records}) == len(records) == len(ref)
        with (OUT / f"domande_{ck}.jsonl").open("w", encoding="utf8") as f:
            for r in records:
                print(json.dumps(r), file=f)
        gruppi = [r["gruppo"] for r in records]
        res = {
            "n": len(records),
            "n_famiglie": len(set(gruppi)),
            "scarto_max_copertura_storica": max_diff,
            "studente_ms_p50_p95": np.percentile(tempi[10:], [50, 95]).tolist(),
            "std_prior_dev_p10_p50_p90": np.percentile(
                [r["prior_std"] for r in records], [10, 50, 90]
            ).tolist(),
        }
        for met in ["car", "token", "ogni"]:
            v = {
                nome: np.array([r["valori"][nome][met] >= 0.5 for r in records], float)
                for nome in liste
            }
            res[met] = {nome: float(arr.mean()) for nome, arr in v.items()}
            for nome in ["docente", "studente"]:
                res[met][nome + "_delta_S2"] = bootstrap_cluster(v[nome] - v["S2"], gruppi)
        risultati[ck] = res
        print(ck, json.dumps(res), flush=True)
        del ctx, corpus
        torch.cuda.empty_cache()
    (OUT / "risultati.json").write_text(json.dumps(risultati, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
