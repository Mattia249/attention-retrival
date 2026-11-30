"""Cross-encoder sui candidati del mix per token. Solo sviluppo."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import sonda6_dev1 as dev
from ar.eval.baselines.chunk_rag import QWEN_RERANK, rerank, testo_chunk
from ar.gpu_guard import SOGLIA_MIB_LIBERA, GpuOccupata, stato
from ar.search.semantico import Encoder, Indice, alterna
from ar.train import data
from ar.train import eval_rapida as E
from sistema_finale import _priorita_processo
from sonda6_comune import RADICE, bootstrap_cluster

OUT = RADICE / "runs/2026-11-28-audit-studente"
K = 128


@torch.inference_mode()
def main():
    priorita = _priorita_processo()
    print("Priorita' processo (letta):", priorita, flush=True)
    torch.set_num_threads(3)
    uso = stato()
    memoria = uso["gpu_usata_mib"]
    if memoria is None or memoria > SOGLIA_MIB_LIBERA or uso["processi_di_calcolo"]:
        raise GpuOccupata(f"GPU occupata o memoria non rilevabile: {uso}")
    torch.cuda.set_per_process_memory_fraction(0.9)
    modello = (
        AutoModelForCausalLM.from_pretrained(
            QWEN_RERANK, dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    meta, righe = dev.carica_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.CorpusDev.carica(meta["hidden_dir"], meta["doc_ids"])
    domande = {q["qid"]: q["question"] for q in data.leggi_jsonl(dev.DOMANDE_JSONL)}
    valide = set(dev.qid_validi())
    with (RADICE / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        gruppi = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}
    encoder = Encoder()
    indice = Indice(corpus, encoder)
    rerank(
        "Prova di inizializzazione", ["Un brano di prova"], device="cuda", batch=32, modello=modello
    )
    records = []
    for r in righe:
        qid = r["qid"]
        if qid not in valide:
            continue
        q = domande[qid]
        sem = indice.cerca(encoder.query(q), r["lp"])
        mix = alterna(r["rrf"], sem)
        k = min(K, len(mix))
        t0 = time.perf_counter()
        testi = [testo_chunk(corpus, tuple(w[:3])) for w in mix[:k]]
        score = rerank(q, testi, device="cuda", batch=32, modello=modello)
        ordine = dev.ordine_s2_indici(score, k)
        lista = dev.lista_da_indici(mix, ordine, k)
        ms = (time.perf_counter() - t0) * 1e3
        spans = r["oro"]["spans"]
        di = r["di"]
        out = {"qid": qid, "gruppo": gruppi[r["doc_id"]], "rerank_ms": ms}
        for nome, finestre in (("mix", mix), ("rerank", lista)):
            coperture = E.coperture_span_token(E.applica_budget(finestre, 2048), corpus, di, spans)
            out[nome] = {"primo": coperture[0], "ogni": min(coperture)}
        for n in (128, 256):
            out[f"pool{n}"] = E.coperture_span_token(
                [w[:3] for w in mix[:n]], corpus, di, spans[:1]
            )[0]
        records.append(out)
        if len(records) % 50 == 0:
            print(len(records), "domande", flush=True)
    assert len(records) == len(valide) == len({r["qid"] for r in records})
    with (OUT / "reranker_domande.jsonl").open("w", encoding="utf8") as f:
        for record in records:
            print(json.dumps(record), file=f)
    report = {
        "priorita": priorita,
        "n": len(records),
        "ms_p50_p95": np.percentile([r["rerank_ms"] for r in records[10:]], [50, 95]).tolist(),
    }
    for met in ("primo", "ogni"):
        v = {
            nome: np.array([r[nome][met] >= 0.5 for r in records], float)
            for nome in ("mix", "rerank")
        }
        report[met] = {nome: float(x.mean()) for nome, x in v.items()}
        report[met]["delta_ic95"] = bootstrap_cluster(
            v["rerank"] - v["mix"], [r["gruppo"] for r in records]
        )
    for n in (128, 256):
        report[f"pool{n}"] = float(np.mean([r[f"pool{n}"] >= 0.5 for r in records]))
    (OUT / "reranker.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
