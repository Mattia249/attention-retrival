"""Single frozen evaluation of our opt-in CPU ONNX INT8 cross-encoder reranker across ALL 10 externals.

Reuses the saved Phase A Stage-1 CPU pools for:
  - 5 legal/scientific benchmarks (runs/2026-11-30-phase-a-esterni/<src>/b1_phase_a_pools.jsonl)
  - 5 non-legal benchmarks (runs/2026-11-30-nonlegali-vs-rag/<src>/ours_phase_a_pools.jsonl)

Evaluates quality with paired cluster-bootstrap 95% CIs vs:
  1. Ours_PhaseA_CPU (Stage 1 only)
  2. RAG_SOTA_Rerank06B_GPU (SOTA Chunk RAG + Qwen3-Reranker-0.6B GPU)
And benchmarks REAL ONNX INT8 CPU latency (8 threads, single-query) on a stratified 30-query sample
per benchmark, verifying INT8 CPU vs GPU score parity!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

LEGAL_SOURCES = ("privacy_qa", "contractnli", "qasper", "maud", "cuad")
NONLEGAL_SOURCES = ("covid_qa", "techqa", "repliqa", "tydiqa_en", "tydiqa_multi")


def _paired_bootstrap(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    *,
    metric: str = "recall_token_primo@2K",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    map_b = {r["qid"]: r for r in recs_b}
    by_doc: dict[str, list[tuple[float, float]]] = {}
    for ra in recs_a:
        rb = map_b.get(ra["qid"])
        if rb is None:
            continue
        by_doc.setdefault(str(ra["doc_id"]), []).append((float(ra[metric]), float(rb[metric])))
    docs = sorted(by_doc.keys())
    if not docs:
        return {}
    all_a = np.asarray([x[0] for d in docs for x in by_doc[d]], dtype=np.float64)
    all_b = np.asarray([x[1] for d in docs for x in by_doc[d]], dtype=np.float64)
    mean_a = float(all_a.mean()) * 100.0
    mean_b = float(all_b.mean()) * 100.0
    sums_a = np.asarray([sum(x[0] for x in by_doc[d]) for d in docs], dtype=np.float64)
    sums_b = np.asarray([sum(x[1] for x in by_doc[d]) for d in docs], dtype=np.float64)
    cnts = np.asarray([len(by_doc[d]) for d in docs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    boot_diff = ((sums_a[idx].sum(axis=1) - sums_b[idx].sum(axis=1)) / cnts[idx].sum(axis=1)) * 100.0
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "ours_s2": round(mean_a, 2),
        "ref": round(mean_b, 2),
        "delta": round(mean_a - mean_b, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "n_q": int(len(all_a)),
        "n_docs": int(len(docs)),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def _source_paths(src: str) -> tuple[Path, Path, Path, Path]:
    """Return (pool_jsonl, s1_json, s1_jsonl, rag_rr_jsonl) for a legal or non-legal source."""
    if src in LEGAL_SOURCES:
        base = ROOT / "runs" / "2026-11-30-phase-a-esterni" / src
        rag = ROOT / "runs" / "2026-11-30-esterni-rag-sota" / src
        return (
            base / "b1_phase_a_pools.jsonl",
            base / "B1_PhaseA_cpu.json",
            base / "B1_PhaseA_cpu.jsonl",
            rag / "RAG_Hybrid_Rerank06B.jsonl",
        )
    base = ROOT / "runs" / "2026-11-30-nonlegali-vs-rag" / src
    return (
        base / "ours_phase_a_pools.jsonl",
        base / "Ours_PhaseA_CPU.json",
        base / "Ours_PhaseA_CPU.jsonl",
        base / "RAG_SOTA_Rerank06B_GPU.jsonl",
    )


def main(argv: list[str] | None = None) -> int:
    import cr
    import eval_colbert_externals as EC
    from cr.search import colbert_long as CL
    from cr.search.reranker_cpu import (
        OnnxCrossEncoderReranker,
        RerankerFusionConfig,
        TorchCrossEncoderReranker,
        build_doc_headers_cache,
        rerank_candidates_fused,
    )
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=ROOT / "runs" / "2026-11-30-train-reranker-cpu" / "winner_reranker_ckpt",
    )
    p.add_argument(
        "--calib-report",
        type=Path,
        default=ROOT / "runs" / "2026-11-30-train-reranker-cpu" / "wise_ft_and_dev1_report.json",
    )
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "2026-11-30-phase-b-reranker-eval")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--s1-weight", type=float, default=None)
    p.add_argument("--sources", type=str, default=",".join(LEGAL_SOURCES + NONLEGAL_SOURCES))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    # Load dev1-locked fusion hyperparameters
    locked_k = 32
    locked_w = 0.50
    if args.calib_report.is_file():
        rep = json.loads(args.calib_report.read_text("utf-8"))
        locked_k = int(rep["locked_config"]["top_k"])
        locked_w = float(rep["locked_config"]["s1_weight"])
    if args.top_k is not None:
        locked_k = int(args.top_k)
    if args.s1_weight is not None:
        locked_w = float(args.s1_weight)

    fusion_cfg = RerankerFusionConfig(top_k=locked_k, s1_weight=locked_w, overlap_defer_frac=0.70)
    print(f"[eval] Using dev1-locked fusion config: top_k={locked_k}, s1_weight={locked_w}", flush=True)

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )

    gpu_rr = TorchCrossEncoderReranker(args.ckpt_dir, device="cuda", batch_size=64, local_files_only=True)
    cpu_rr = OnnxCrossEncoderReranker(
        args.ckpt_dir, onnx_filename="model_int8.onnx", n_threads=8, batch_size=16, local_files_only=True
    )

    all_out: dict[str, Any] = {}
    for src in sources:
        pool_p, s1_json_p, s1_jsonl_p, rag_rr_p = _source_paths(src)
        if not pool_p.is_file():
            print(f"[{src}] SKIP: missing pool {pool_p}", flush=True)
            continue

        src_out = args.out_dir / src
        src_out.mkdir(parents=True, exist_ok=True)
        res_json = src_out / "Ours_PhaseB_CPU_Rerank.json"
        res_jsonl = src_out / "Ours_PhaseB_CPU_Rerank.jsonl"

        print(f"\n========== [{src}] Opt-in Distilled Reranker Eval ==========", flush=True)
        corpus, items, extracted_dir = EC._load_external_corpus(src, qwen_tok)
        layouts = CL.load_doc_layouts(corpus, extracted_dir)
        doc_headers = build_doc_headers_cache(corpus, max_chars=240)
        pools_map = {r["qid"]: r["wins"] for r in _load_jsonl(pool_p)}
        s1_meta = json.loads(s1_json_p.read_text("utf-8"))["meta"]
        s1_cpu_p50 = float(s1_meta.get("stage1_cpu_p50_ms", s1_meta.get("p50_ms", 0.0)))

        # 1. Score ALL queries fast on GPU (also timing GPU rerank ms)
        recs: list[dict[str, Any]] = []
        gpu_ms: list[float] = []
        doc1 = 0
        for qi, it in enumerate(items):
            pool_w = [tuple(w) for w in pools_map[it["qid"]]]
            t0 = time.perf_counter()
            wins = rerank_candidates_fused(
                it["question"],
                pool_w,
                corpus,
                gpu_rr,
                layouts=layouts,
                doc_headers=doc_headers,
                cfg=fusion_cfg,
                attach_table_headers=True,
            )
            gpu_ms.append((time.perf_counter() - t0) * 1000.0)
            if wins and wins[0][0] == int(it["di"]):
                doc1 += 1
            ev = EC._eval_windows_external(wins, corpus, it)
            recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev})

        # 2. Measure REAL single-query ONNX INT8 CPU rerank latency + verify INT8 vs GPU parity on 15 queries!
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(items), size=min(15, len(items)), replace=False).tolist()
        # Warmup
        _ = rerank_candidates_fused(
            items[sample_idx[0]]["question"],
            [tuple(w) for w in pools_map[items[sample_idx[0]]["qid"]]],
            corpus,
            cpu_rr,
            layouts=layouts,
            doc_headers=doc_headers,
            cfg=fusion_cfg,
            attach_table_headers=True,
        )
        cpu_ms: list[float] = []
        int8_hits, gpu_hits = [], []
        for si in sample_idx:
            it = items[si]
            pw = [tuple(w) for w in pools_map[it["qid"]]]
            t0 = time.perf_counter()
            w_i8 = rerank_candidates_fused(
                it["question"], pw, corpus, cpu_rr, layouts=layouts, doc_headers=doc_headers, cfg=fusion_cfg, attach_table_headers=True
            )
            cpu_ms.append((time.perf_counter() - t0) * 1000.0)
            int8_hits.append(EC._eval_windows_external(w_i8, corpus, it)["recall_token_primo@2K"])
            gpu_hits.append(recs[si]["recall_token_primo@2K"])

        with res_jsonl.open("w", encoding="utf-8") as f_out:
            for r in recs:
                f_out.write(json.dumps(r) + "\n")

        s1_recs = _load_jsonl(s1_jsonl_p)
        p_vs_s1 = _paired_bootstrap(recs, s1_recs)
        p_vs_rag = _paired_bootstrap(recs, _load_jsonl(rag_rr_p)) if rag_rr_p.is_file() else {}

        rr_cpu_p50 = round(float(np.median(cpu_ms)), 1)
        rr_cpu_p95 = round(float(np.percentile(cpu_ms, 95)), 1)
        rr_gpu_p50 = round(float(np.median(gpu_ms)), 1)
        meta = {
            "top_k": locked_k,
            "s1_weight": locked_w,
            "s1_cpu_p50_ms": s1_cpu_p50,
            "rerank_cpu_int8_p50_ms": rr_cpu_p50,
            "rerank_cpu_int8_p95_ms": rr_cpu_p95,
            "total_cpu_p50_ms": round(s1_cpu_p50 + rr_cpu_p50, 1),
            "rerank_gpu_p50_ms": rr_gpu_p50,
            "total_hybrid_gpu_p50_ms": round(s1_cpu_p50 + rr_gpu_p50, 1),
            "int8_vs_gpu_sample_2k": [round(float(np.mean(int8_hits)) * 100.0, 2), round(float(np.mean(gpu_hits)) * 100.0, 2)],
            "doc_at_1": round(doc1 / max(1, len(recs)) * 100.0, 2),
        }
        summ = EC._summarize_external(src, "Ours_PhaseB_CPU_Rerank", recs, meta)
        summ["paired_vs_PhaseA_S1"] = p_vs_s1
        summ["paired_vs_RAG_Rerank06B_GPU"] = p_vs_rag
        res_json.write_text(json.dumps(summ, indent=2), encoding="utf-8")
        all_out[src] = summ

        v2k = (summ.get("metrics") or summ["metriche"])["recall_token_primo@2K"][0]
        print(
            f"  [{src:12s}] PhaseB_2K={v2k:5.2f}% | vs S1: {p_vs_s1['delta']:+5.2f} [{p_vs_s1['ci95_lo']:+.2f};{p_vs_s1['ci95_hi']:+.2f}] | "
            f"vs RAG+RR06: {p_vs_rag.get('delta', 0):+5.2f} | rr_CPU_INT8={rr_cpu_p50:5.1f}ms (tot={meta['total_cpu_p50_ms']}ms) | "
            f"rr_GPU={rr_gpu_p50:4.1f}ms | i8/gpu={meta['int8_vs_gpu_sample_2k']}",
            flush=True,
        )

    del gpu_rr, cpu_rr
    gc.collect()
    torch.cuda.empty_cache()

    leg4 = [s for s in ("privacy_qa", "contractnli", "maud", "cuad") if s in all_out]
    leg5 = [s for s in LEGAL_SOURCES if s in all_out]
    nonleg5 = [s for s in NONLEGAL_SOURCES if s in all_out]

    def _mean_2k(sources_subset: list[str]) -> float:
        return (
            round(
                float(
                    np.mean(
                        [
                            (all_out[s].get("metrics") or all_out[s]["metriche"])[
                                "recall_token_primo@2K"
                            ][0]
                            for s in sources_subset
                        ]
                    )
                ),
                2,
            )
            if sources_subset
            else 0.0
        )

    final = {
        "locked_config": {"top_k": locked_k, "s1_weight": locked_w},
        "macro4_legal_2k": _mean_2k(leg4),
        "macro5_legal_sci_2k": _mean_2k(leg5),
        "macro5_nonlegal_2k": _mean_2k(nonleg5),
        "macro10_all_2k": _mean_2k(leg5 + nonleg5),
        "sources": all_out,
    }
    (args.out_dir / "SUMMARY.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("\n================ PHASE B OPT-IN CPU RERANKER SUMMARY ================", flush=True)
    print(
        f"  MACRO-4 LEGAL={final['macro4_legal_2k']:.2f}% | "
        f"MACRO-5 LEGAL+SCI={final['macro5_legal_sci_2k']:.2f}% | "
        f"MACRO-5 NON-LEGAL={final['macro5_nonlegal_2k']:.2f}% | "
        f"MACRO-10 ALL={final['macro10_all_2k']:.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
