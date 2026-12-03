#!/usr/bin/env python
"""Apples-to-apples evaluation of ``HyperRetrievalEngine`` (100% CPU at query time)
across standard public external retrieval benchmarks.

Uses the EXACT same corpora, Qwen3.5 token offsets, gold spans, token budgets (@2K/@4K/@12K),
and document-clustered 95% bootstrap metrics as:
  - ``scripts/eval_rag_sota_externals.py`` (Qwen3-Embedding-0.6B + bm25s + Qwen3-Reranker-0.6B)
  - ``scripts/eval_phase_a_externals.py`` (Phase A mLateOn CPU)
  - ``scripts/bench_nonlegal_vs_rag.py`` (5 non-legal cross-domain benchmarks)

Zero hyperparameter tuning on externals: runs the exact frozen CPU configuration from ``golden_v1``.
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
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_SOURCES = (
    "privacy_qa",
    "contractnli",
    "qasper",
    "techqa",
    "covid_qa",
    "repliqa",
    "tydiqa_multi",
)

RAG_LEGAL_DIR = ROOT / "runs" / "2026-11-30-esterni-rag-sota"
PHASEA_LEGAL_DIR = ROOT / "runs" / "2026-11-30-phase-a-esterni"
NONLEGAL_DIR = ROOT / "runs" / "2026-11-30-nonlegali-vs-rag"


def _paired_cluster_bootstrap(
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
        if rb is None or metric not in rb:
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
    boot_diff = (
        (sums_a[idx].sum(axis=1) - sums_b[idx].sum(axis=1)) / cnts[idx].sum(axis=1)
    ) * 100.0
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "ours": round(mean_a, 2),
        "ref": round(mean_b, 2),
        "delta": round(mean_a - mean_b, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "n_q": int(len(all_a)),
        "n_docs": int(len(docs)),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _find_baseline_files(source: str) -> dict[str, tuple[Path, Path]]:
    """Return ``name -> (summary_json, per_question_jsonl)`` for existing baselines on disk."""
    out: dict[str, tuple[Path, Path]] = {}
    if (NONLEGAL_DIR / source / "RAG_SOTA_Stage1_CPU.json").is_file():
        d = NONLEGAL_DIR / source
        for nm in ("RAG_SOTA_Stage1_CPU", "RAG_SOTA_Rerank06B_GPU", "Ours_PhaseA_CPU"):
            jp, jl = d / f"{nm}.json", d / f"{nm}.jsonl"
            if jp.is_file() and jl.is_file():
                out[nm] = (jp, jl)
    else:
        for nm, sub, base in (
            ("RAG_SOTA_Stage1_CPU", RAG_LEGAL_DIR / source, "RAG_Hybrid_Stage1"),
            ("RAG_SOTA_Rerank06B_GPU", RAG_LEGAL_DIR / source, "RAG_Hybrid_Rerank06B"),
            ("Ours_PhaseA_CPU", PHASEA_LEGAL_DIR / source, "B1_PhaseA_cpu"),
        ):
            jp, jl = sub / f"{base}.json", sub / f"{base}.jsonl"
            if jp.is_file() and jl.is_file():
                out[nm] = (jp, jl)
    return out


def _compile_or_reuse_hyper_index(
    source: str,
    corpus: Any,
    idx_dir: Path,
    *,
    build_colbert: bool,
    colbert_device: str,
) -> dict[str, Any]:
    from cr.hyper.compiler import CompilerConfig, HyperCorpusCompiler, RawDocInput

    man_p = idx_dir / "manifest.json"
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        has_bm = (idx_dir / "bm25s_units" / "unit_meta.npz").is_file()
        has_cb = (idx_dir / "colbert" / "corpus_meta.npz").is_file()
        if has_bm and (not build_colbert or has_cb):
            print(f"[{source}] Reusing existing HyperIndex at {idx_dir}", flush=True)
            return man

    docs: list[RawDocInput] = []
    for did in corpus.doc_ids:
        raw_t = corpus.texts[did]
        first_line = next((ln.strip() for ln in raw_t[:400].splitlines() if ln.strip()), did)
        docs.append(
            RawDocInput(
                doc_id=did,
                raw_text=raw_t,
                title=first_line[:140],
                doc_type=source,
            )
        )

    t0 = time.perf_counter()
    comp = HyperCorpusCompiler(
        CompilerConfig(
            use_heron_layout=False,
            build_colbert=build_colbert,
            colbert_device=colbert_device,
            extract_pdf_toc=False,
        )
    )
    man = comp.compile(docs, idx_dir)
    man = comp.build_bm25s_for_existing_index(idx_dir)
    man["total_compile_seconds"] = round(time.perf_counter() - t0, 2)
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[{source}] Compiled HyperIndex (colbert={man.get('colbert_built')}, "
        f"units={man.get('n_units')}, tables={man.get('n_tables')}, "
        f"time={man['total_compile_seconds']}s)",
        flush=True,
    )
    return man


def _evidence_to_token_windows(
    evidence: list[Any], corpus: Any, doc_idx_map: dict[str, int]
) -> list[tuple[int, int, int]]:
    from cr.train import data as D

    wins: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for ev in evidence:
        di = doc_idx_map.get(ev.doc_id)
        if di is None:
            continue
        cs = int(ev.char_start)
        ce = int(ev.char_end)
        if cs < 0 or ce <= cs:
            continue
        ts = D.span_to_tokens(corpus.offsets[di], cs, ce)
        if ts is None:
            continue
        s0 = int(corpus.bounds[di])
        a_g = s0 + int(ts[0])
        b_g = s0 + int(ts[1])
        if b_g <= a_g:
            continue
        key = (di, a_g, b_g)
        if key not in seen:
            seen.add(key)
            wins.append(key)
    return wins


def eval_source(
    source: str,
    *,
    mode: str,
    idx_dir: Path,
    out_dir: Path,
    qwen_tok: Any,
    colbert_device: str,
    decision_model_path: Path,
    budget_tokens: int = 8192,
    rerank_top_k: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    import eval_colbert_externals as EC
    from cr.hyper import (
        EngineConfig,
        HyperDecisionModel,
        HyperRetrievalEngine,
        LexicalHeuristicVerifier,
    )
    from cr.train import fast_eval as E

    src_out = out_dir / source
    src_out.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}_b{budget_tokens}" if budget_tokens != 4096 else mode
    res_json = src_out / f"{tag}.json"
    res_jsonl = src_out / f"{tag}.jsonl"
    if res_json.is_file() and res_jsonl.is_file() and limit is None:
        print(f"[{source} | {tag}] Reusing cached results from {res_json}", flush=True)
        return json.loads(res_json.read_text(encoding="utf-8"))

    corpus, items, _ = EC._load_external_corpus(source, qwen_tok)
    if limit is not None:
        items = items[: int(limit)]
    doc_idx_map = {d: i for i, d in enumerate(corpus.doc_ids)}
    n_tok = int(corpus.bounds[-1])
    print(
        f"\n========== [{source} | {tag}] {len(corpus.doc_ids)} docs ({n_tok:,} tok), "
        f"{len(items)} queries ==========",
        flush=True,
    )

    use_colbert = mode != "hyper_cpu_no_colbert"
    man = _compile_or_reuse_hyper_index(
        source,
        corpus,
        idx_dir,
        build_colbert=use_colbert,
        colbert_device=colbert_device,
    )

    dm = None
    if mode == "hyper_cpu_decision":
        dm_p = decision_model_path
        if not dm_p.is_file():
            alt_dm = ROOT / "models" / "adapters" / "hyper_decision_model.joblib"
            if alt_dm.is_file():
                dm_p = alt_dm
        dm = HyperDecisionModel.load(dm_p)
    eff_rk = int(rerank_top_k) if rerank_top_k is not None else (96 if budget_tokens >= 8192 else 38)
    cfg = EngineConfig(
        fast_cpu_mode=True,
        enable_on_demand_heron=False,
        rerank_top_k=eff_rk,
        colbert_dir="__disabled__" if not use_colbert else None,
    )
    eng = HyperRetrievalEngine(
        idx_dir,
        config=cfg,
        verifier=LexicalHeuristicVerifier(),
        decision_model=dm,
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    doc_at_1_hits: list[float] = []
    t_q0 = time.perf_counter()

    try:
        # Warmup 1 query so mmap / ONNX CPU runtime caches are warm for fair latency timing
        if items:
            _ = eng.query(items[0]["question"], budget_tokens=budget_tokens)

        for qi, it in enumerate(items, start=1):
            t0 = time.perf_counter()
            res = eng.query(it["question"], budget_tokens=budget_tokens)
            dt = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt)

            wins = _evidence_to_token_windows(res.evidence, corpus, doc_idx_map)
            ev_m = EC._eval_windows_external(wins, corpus, it)
            iv4k = E.apply_budget(wins, 4096)
            iv8k = E.apply_budget(wins, 8192)
            c4k_all = E.token_span_coverages(iv4k, corpus, it["di"], it["spans"])
            c8k_all = E.token_span_coverages(iv8k, corpus, it["di"], it["spans"])
            ev_m["recall_token_primo@8K"] = float(c8k_all[0] >= 0.5)
            ev_m["recall_token_ogni_span@4K"] = float(min(c4k_all) >= 0.5)
            ev_m["recall_token_ogni_span@8K"] = float(min(c8k_all) >= 0.5)

            d1 = 1.0 if (res.evidence and res.evidence[0].doc_id == it["doc_id"]) else 0.0
            doc_at_1_hits.append(d1)

            rec = {
                "qid": it["qid"],
                "doc_id": it["doc_id"],
                "doc_at_1": d1,
                "latency_ms": round(dt, 2),
                "hops": res.hops_executed,
                **ev_m,
            }
            records.append(rec)
            if qi == 1 or qi % 200 == 0 or qi == len(items):
                r4k = 100.0 * sum(r["recall_token_primo@4K"] for r in records) / len(records)
                r8k = 100.0 * sum(r["recall_token_primo@8K"] for r in records) / len(records)
                print(
                    f"  [{source} | {tag}] {qi}/{len(items)} "
                    f"R@4K={r4k:.2f}% R@8K={r8k:.2f}% "
                    f"p50={float(np.median(latencies)):.1f}ms ({time.perf_counter() - t_q0:.1f}s)",
                    flush=True,
                )
    finally:
        eng.close()

    meta: dict[str, Any] = {
        "mode": mode,
        "budget_tokens": int(budget_tokens),
        "rerank_top_k": eff_rk,
        "query_device": "cpu",
        "colbert_enabled": use_colbert and bool(man.get("colbert_built", False)),
        "index_compile_s": man.get("total_compile_seconds"),
        "n_docs": len(corpus.doc_ids),
        "n_tokens": n_tok,
        "p50_ms": round(float(np.median(latencies)), 1) if latencies else 0.0,
        "p95_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
        "mean_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "doc_at_1": round(100.0 * float(np.mean(doc_at_1_hits)), 2) if doc_at_1_hits else 0.0,
    }
    summary = EC._summarize_external(source, tag, records, meta)
    from probe6_common import cluster_bootstrap

    docs_list = [r["doc_id"] for r in records]
    for extra_m in ("recall_token_primo@8K", "recall_token_ogni_span@4K", "recall_token_ogni_span@8K"):
        vals = np.asarray([r[extra_m] for r in records], dtype=np.float64)
        mean_v, lo_v, hi_v = cluster_bootstrap(vals, docs_list, seed=0, n_boot=2000)
        summary["metriche"][extra_m] = [
            round(100 * mean_v, 2),
            round(100 * lo_v, 2),
            round(100 * hi_v, 2),
        ]

    # Paired bootstrap comparisons against all existing baselines on disk
    baselines = _find_baseline_files(source)
    paired_vs_sota: dict[str, Any] = {}
    for b_name, (_jp, jl) in baselines.items():
        b_recs = _load_jsonl(jl)
        paired_vs_sota[b_name] = {
            "2K": _paired_cluster_bootstrap(records, b_recs, metric="recall_token_primo@2K"),
            "4K": _paired_cluster_bootstrap(records, b_recs, metric="recall_token_primo@4K"),
        }
    summary["paired_vs_baselines"] = paired_vs_sota

    if limit is None:
        res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with res_jsonl.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    m = summary["metriche"]
    print(
        f"==> [{source} | {tag}] "
        f"R@4K={m['recall_token_primo@4K'][0]:.2f}% "
        f"R@8K={m['recall_token_primo@8K'][0]:.2f}% "
        f"(ogni@8K={m['recall_token_ogni_span@8K'][0]:.2f}%) "
        f"doc@1={meta['doc_at_1']:.2f}% "
        f"p50={meta['p50_ms']:.1f}ms p95={meta['p95_ms']:.1f}ms",
        flush=True,
    )
    for b_name, pd in paired_vs_sota.items():
        d2 = pd.get("2K", {})
        d4 = pd.get("4K", {})
        if d2 and d4:
            print(
                f"    vs {b_name:24s}: "
                f"@2K {d2['delta']:+6.2f}pp [{d2['ci95_lo']:+.2f}; {d2['ci95_hi']:+.2f}] | "
                f"@4K {d4['delta']:+6.2f}pp [{d4['ci95_lo']:+.2f}; {d4['ci95_hi']:+.2f}]",
                flush=True,
            )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES))
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("hyper_cpu_lexical", "hyper_cpu_decision", "hyper_cpu_no_colbert"),
        default=["hyper_cpu_lexical"],
    )
    p.add_argument("--index-root", default="index/hyper_externals")
    p.add_argument("--out-dir", default="runs/hyper_cpu_externals")
    p.add_argument("--colbert-device", default="cuda")
    p.add_argument("--decision-model", default="models/built/hyper_decision_model.joblib")
    p.add_argument("--budget-tokens", type=int, default=8192)
    p.add_argument("--rerank-top-k", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    from transformers import AutoTokenizer

    qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_root = Path(args.index_root)
    idx_root.mkdir(parents=True, exist_ok=True)
    dm_path = Path(args.decision_model)

    summary_path = out_dir / "SUMMARY.json"
    agg: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else {"results": {}}
    )

    for src in args.sources:
        agg["results"].setdefault(src, {})
        sub_idx = idx_root / src
        for mode in args.modes:
            tag = f"{mode}_b{args.budget_tokens}" if args.budget_tokens != 4096 else mode
            s = eval_source(
                src,
                mode=mode,
                idx_dir=sub_idx,
                out_dir=out_dir,
                qwen_tok=qwen_tok,
                colbert_device=args.colbert_device,
                decision_model_path=dm_path,
                budget_tokens=args.budget_tokens,
                rerank_top_k=args.rerank_top_k,
                limit=args.limit,
            )
            agg["results"][src][tag] = s
            if args.limit is None:
                summary_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
