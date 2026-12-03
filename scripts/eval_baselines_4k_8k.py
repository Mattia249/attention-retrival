#!/usr/bin/env python
"""Compute exact ``@2K / @4K / @8K / @12K`` recall across all 10 external standard benchmarks
from saved Stage-1 pools (``Ours_PhaseA_CPU`` vs ``RAG_SOTA_Stage1_CPU``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ALL_SOURCES = (
    "privacy_qa",
    "contractnli",
    "qasper",
    "maud",
    "cuad",
    "covid_qa",
    "techqa",
    "repliqa",
    "tydiqa_en",
    "tydiqa_multi",
)


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _eval_pool(
    pool_map: dict[str, list[tuple[int, int, int]]],
    corpus: Any,
    items: list[dict[str, Any]],
) -> dict[str, float]:
    from cr.train import fast_eval as E

    r2, r4, r8, r12 = [], [], [], []
    o4, o8 = [], []
    for it in items:
        wins = pool_map.get(it["qid"], [])
        di = it["di"]
        spans = it["spans"]
        c2 = E.token_span_coverages(E.apply_budget(wins, 2048), corpus, di, spans)
        c4 = E.token_span_coverages(E.apply_budget(wins, 4096), corpus, di, spans)
        c8 = E.token_span_coverages(E.apply_budget(wins, 8192), corpus, di, spans)
        c12 = E.token_span_coverages(E.apply_budget(wins, 12288), corpus, di, spans)
        r2.append(float(c2[0] >= 0.5))
        r4.append(float(c4[0] >= 0.5))
        r8.append(float(c8[0] >= 0.5))
        r12.append(float(c12[0] >= 0.5))
        o4.append(float(min(c4) >= 0.5))
        o8.append(float(min(c8) >= 0.5))
    return {
        "r2k": round(100.0 * float(np.mean(r2)), 2),
        "r4k": round(100.0 * float(np.mean(r4)), 2),
        "r8k": round(100.0 * float(np.mean(r8)), 2),
        "r12k": round(100.0 * float(np.mean(r12)), 2),
        "ogni4k": round(100.0 * float(np.mean(o4)), 2),
        "ogni8k": round(100.0 * float(np.mean(o8)), 2),
    }


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    import eval_colbert_externals as EC
    from cr.eval.baselines import chunk_rag as CR
    from cr.search import colbert_long as CL

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", default=list(ALL_SOURCES))
    p.add_argument("--out", default="runs/hyper_cpu_externals/baselines_4k_8k.json")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    out: dict[str, Any] = {}

    print(
        f"{'Source':13s} | {'Qs':>4s} | {'RAG@4K':>7s} | {'RAG@8K':>7s} | "
        f"{'PhaseA@4K':>9s} | {'PhaseA@8K':>9s} | {'Delta@4K':>8s} | {'Delta@8K':>8s}",
        flush=True,
    )
    print("-" * 88, flush=True)

    for src in args.sources:
        corpus, items, est_dir = EC._load_external_corpus(src, tok)
        layouts = CL.load_doc_layouts(corpus, est_dir)

        pa_p1 = ROOT / "runs/2026-11-30-phase-a-esterni" / src / "b1_phase_a_pools.jsonl"
        pa_p2 = ROOT / "runs/2026-11-30-nonlegali-vs-rag" / src / "ours_phase_a_pools.jsonl"
        pa_path = pa_p2 if pa_p2.is_file() else pa_p1
        pa_rows = _load_jsonl(pa_path)
        pa_map: dict[str, list[tuple[int, int, int]]] = {}
        for r in pa_rows:
            wins_raw = [(int(w[0]), int(w[1]), int(w[2])) for w in r["wins"]]
            pa_map[r["qid"]] = CL._attach_table_headers(wins_raw, corpus, layouts)
        pa_m = _eval_pool(pa_map, corpus, items)

        rag_p1 = ROOT / "runs/2026-11-30-esterni-rag-sota" / src / "rag_pools.jsonl"
        rag_p2 = ROOT / "runs/2026-11-30-nonlegali-vs-rag" / src / "rag_sota_pools.jsonl"
        rag_path = rag_p2 if rag_p2.is_file() else rag_p1
        chunks = CR.build_chunks(corpus, chunk_tokens=256, overlap=64)
        rag_rows = _load_jsonl(rag_path)
        rag_map: dict[str, list[tuple[int, int, int]]] = {}
        for r in rag_rows:
            rag_map[r["qid"]] = [
                chunks[int(cid)] for cid in r["cids"] if 0 <= int(cid) < len(chunks)
            ]
        rag_m = _eval_pool(rag_map, corpus, items)

        d4 = round(pa_m["r4k"] - rag_m["r4k"], 2)
        d8 = round(pa_m["r8k"] - rag_m["r8k"], 2)
        out[src] = {
            "n_queries": len(items),
            "rag_sota_cpu": rag_m,
            "ours_phase_a_cpu": pa_m,
            "delta_4k": d4,
            "delta_8k": d8,
        }
        print(
            f"{src:13s} | {len(items):4d} | {rag_m['r4k']:6.2f}% | {rag_m['r8k']:6.2f}% | "
            f"{pa_m['r4k']:8.2f}% | {pa_m['r8k']:8.2f}% | {d4:+7.2f}% | {d8:+7.2f}%",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
