"""Per-token semantic candidate generation over the full dev1 corpus."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

import probe6_dev1 as dev
from cr.search.semantic import Encoder, SemanticIndex, interleave
from cr.train import data
from cr.train import fast_eval as E
from probe6_common import ROOT, cluster_bootstrap

OUT = ROOT / "runs/2026-11-28-audit-studente"


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    data_run = dev.CHECKPOINT["vecchio"][0]
    meta, rows = dev.load_dump(data_run)
    c = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    qs = {q["qid"]: q["question"] for q in data.read_jsonl(dev.QUESTIONS_JSONL)}
    valid = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    encoder = Encoder()
    t0 = time.perf_counter()
    index = SemanticIndex(c, encoder)
    torch.cuda.synchronize()
    index_seconds = time.perf_counter() - t0
    print(
        f"Index ready, {len(index.vec)} positions incl. padding in {index_seconds:.1f} s",
        flush=True,
    )
    results = []
    for r in rows:
        if r["qid"] not in valid:
            continue
        t0 = time.perf_counter()
        sem = index.search(encoder.query(qs[r["qid"]]), r["lp"])
        mix = interleave(r["rrf"], sem)
        rec = dict(qid=r["qid"], group=groups[r["doc_id"]], ms=1000 * (time.perf_counter() - t0))
        spans = (r.get("gold") or r["oro"])["spans"]
        for name, wlist in (("base", r["rrf"]), ("sem", sem), ("mix", mix)):
            for met, iv in (
                ("pool", [w[:3] for w in wlist[:128]]),
                ("2K", E.apply_budget(wlist, 2048)),
            ):
                rec[f"{name}_{met}"] = E.token_span_coverages(
                    iv, c, r["di"], spans[:1]
                )[0]
        results.append(rec)
        if len(results) % 100 == 0:
            print(len(results), "questions", flush=True)
    assert len(results) == len(valid) == len({r["qid"] for r in results})
    with (OUT / "semantic_questions.jsonl").open("w", encoding="utf8") as f:
        for r in results:
            print(json.dumps(r), file=f)
    out = {
        "n": len(results),
        "ms_p50_p95": np.percentile([r["ms"] for r in results[10:]], [50, 95]).tolist(),
        "index_seconds": index_seconds,
        "vector_bytes": index.vec.nbytes,
    }
    for met in ("pool", "2K"):
        v = {
            name: np.array([r[f"{name}_{met}"] >= 0.5 for r in results], float)
            for name in ("base", "sem", "mix")
        }
        out[met] = {name: float(val.mean()) for name, val in v.items()}
        out[met]["delta_ci"] = cluster_bootstrap(
            v["mix"] - v["base"], [r["group"] for r in results]
        )
        out[met]["gains"] = int((v["mix"] > v["base"]).sum())
        out[met]["losses"] = int((v["mix"] < v["base"]).sum())
    (OUT / "semantic.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
