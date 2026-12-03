"""Cross-encoder reranking over per-token semantic mix candidates (dev only)."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import probe6_dev1 as dev
from cr.eval.baselines.chunk_rag import QWEN_RERANK, chunk_text, rerank
from cr.gpu_guard import FREE_MIB_THRESHOLD, GpuBusyError, status
from cr.search.semantic import Encoder, SemanticIndex, interleave
from cr.train import data
from cr.train import fast_eval as E
from final_system import _process_priority
from probe6_common import ROOT, cluster_bootstrap

OUT = ROOT / "runs/2026-11-28-audit-studente"
K = 128


@torch.inference_mode()
def main():
    priority = _process_priority()
    print("Process priority (observed):", priority, flush=True)
    torch.set_num_threads(3)
    usage = status()
    mem = usage["gpu_used_mib"]
    if mem is None or mem > FREE_MIB_THRESHOLD or usage["compute_processes"]:
        raise GpuBusyError(f"GPU busy or memory unavailable: {usage}")
    torch.cuda.set_per_process_memory_fraction(0.9)
    model = (
        AutoModelForCausalLM.from_pretrained(
            QWEN_RERANK, dtype=torch.float16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    questions = {q["qid"]: q["question"] for q in data.read_jsonl(dev.QUESTIONS_JSONL)}
    valid = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    encoder = Encoder()
    index = SemanticIndex(corpus, encoder)
    rerank(
        "Warmup query", ["Warmup passage"], device="cuda", batch=32, model=model
    )
    records = []
    for r in rows:
        qid = r["qid"]
        if qid not in valid:
            continue
        q = questions[qid]
        sem = index.search(encoder.query(q), r["lp"])
        mix = interleave(r["rrf"], sem)
        k = min(K, len(mix))
        t0 = time.perf_counter()
        texts = [chunk_text(corpus, tuple(w[:3])) for w in mix[:k]]
        score = rerank(q, texts, device="cuda", batch=32, model=model)
        order = dev.s2_order_indices(score, k)
        wlist = dev.list_from_indices(mix, order, k)
        ms = (time.perf_counter() - t0) * 1e3
        spans = (r.get("gold") or r["oro"])["spans"]
        di = r["di"]
        out = {"qid": qid, "group": groups[r["doc_id"]], "rerank_ms": ms}
        for name, windows in (("mix", mix), ("rerank", wlist)):
            coverages = E.token_span_coverages(E.apply_budget(windows, 2048), corpus, di, spans)
            out[name] = {"first": coverages[0], "every": min(coverages)}
        for n in (128, 256):
            out[f"pool{n}"] = E.token_span_coverages(
                [w[:3] for w in mix[:n]], corpus, di, spans[:1]
            )[0]
        records.append(out)
        if len(records) % 50 == 0:
            print(len(records), "questions", flush=True)
    assert len(records) == len(valid) == len({r["qid"] for r in records})
    with (OUT / "reranker_questions.jsonl").open("w", encoding="utf8") as f:
        for record in records:
            print(json.dumps(record), file=f)
    report = {
        "priority": priority,
        "n": len(records),
        "ms_p50_p95": np.percentile([r["rerank_ms"] for r in records[10:]], [50, 95]).tolist(),
    }
    for met in ("first", "every"):
        v = {
            name: np.array([r[name][met] >= 0.5 for r in records], float)
            for name in ("mix", "rerank")
        }
        report[met] = {name: float(x.mean()) for name, x in v.items()}
        report[met]["delta_ci95"] = cluster_bootstrap(
            v["rerank"] - v["mix"], [r["group"] for r in records]
        )
    for n in (128, 256):
        report[f"pool{n}"] = float(np.mean([r[f"pool{n}"] >= 0.5 for r in records]))
    (OUT / "reranker.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
