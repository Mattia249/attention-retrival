"""Single frozen external benchmark evaluation for Phase A (100% CPU at query-time).

Evaluates ``winner_ckpt`` (mLateOn Ep2 WiSE-FT alpha=0.75, ONNX INT8 CPU) upgraded with
strictly internal-locked Phase A (calibrated on dev1 tuning subset, verified on untouched dev1 confirmation subset,
ZERO external tuning):
  - Pillar 1: Entropy-adaptive Full-Doc AVX2 centroid matrix scan (fixes doc_counts >= 4)
  - Pillar 2: Multi-field BM25F Document Router (Cover + Headings + Body)
  - Pillar 3: Exact Bayesian Factorization S_Bayes + Per-doc Submodular 2K decoder
  - Pillar 4: Energy-guided tile extension + O(log 25) natural clause/sentence boundary snapping
  - Pillar 4B: Lightweight Contextual Passage bm25s candidate injection + convex fusion (w_lex=0.25)

Also records QASPER in both corpus-wide anonymous mode (historical) and paper-identified
(single-doc) mode, saves B1_PhaseA candidate pools (for Phase B CPU reranker reuse), and
computes paired cluster-bootstrap 95% CIs against trained B1_cpu_plaid2b and SOTA Chunk RAG.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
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

SOURCES = ("privacy_qa", "contractnli", "qasper", "maud", "cuad")
WINNER_CKPT = ROOT / "runs" / "2026-11-29-train-definitivo" / "winner_ckpt"
PREV_B1_DIR = ROOT / "runs" / "2026-11-29-esterni-colbert-trained"
RAG_SOTA_DIR = ROOT / "runs" / "2026-11-30-esterni-rag-sota"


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
    diff = mean_a - mean_b

    # Cluster-level sums & counts for fast vectorized bootstrap
    sums_a = np.asarray([sum(x[0] for x in by_doc[d]) for d in docs], dtype=np.float64)
    sums_b = np.asarray([sum(x[1] for x in by_doc[d]) for d in docs], dtype=np.float64)
    cnts = np.asarray([len(by_doc[d]) for d in docs], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
    tot_c = cnts[idx].sum(axis=1)
    boot_diff = ((sums_a[idx].sum(axis=1) - sums_b[idx].sum(axis=1)) / tot_c) * 100.0
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    return {
        "a": round(mean_a, 2),
        "b": round(mean_b, 2),
        "delta": round(diff, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "n_q": int(len(all_a)),
        "n_docs": int(len(docs)),
    }


def eval_source_phase_a(
    source: str,
    out_dir: Path,
    *,
    ckpt_dir: Path = WINNER_CKPT,
    q_enc: Any,
    qwen_tok: Any,
) -> dict[str, Any]:
    import eval_colbert_externals as EC
    from cr.search import colbert_long as CL
    from cr.search.doc_router import ContextualPassageBM25, DocRouterBM25F
    from cr.search.submodular_decoder import PhaseAConfig

    src_out = out_dir / source
    src_out.mkdir(parents=True, exist_ok=True)
    res_json = src_out / "B1_PhaseA_cpu.json"
    res_jsonl = src_out / "B1_PhaseA_cpu.jsonl"
    pool_jsonl = src_out / "b1_phase_a_pools.jsonl"

    if res_json.is_file() and res_jsonl.is_file() and pool_jsonl.is_file():
        print(f"[{source}] Reusing completed Phase A results from {res_json}", flush=True)
        return json.loads(res_json.read_text("utf-8"))

    print(f"\n========== [{source}] Phase A Frozen External Evaluation ==========", flush=True)
    corpus, items, extracted_dir = EC._load_external_corpus(source, qwen_tok)
    layouts = CL.load_doc_layouts(corpus, extracted_dir)
    n_tok = int(corpus.bounds[-1])
    print(f"[{source}] Loaded {len(corpus.doc_ids)} docs ({n_tok:,} tok), {len(items)} queries", flush=True)

    # Pillar 2: Multi-field BM25F Document Router (0 GPU, <1s build)
    t0 = time.perf_counter()
    router = DocRouterBM25F.from_corpus(corpus, layouts=layouts)
    t_router = time.perf_counter() - t0
    print(f"[{source}] Built DocRouterBM25F in {t_router:.2f}s", flush=True)

    # Pillar 4B: Lightweight Contextual Passage bm25s (0 GPU)
    t0 = time.perf_counter()
    lex_idx = ContextualPassageBM25(
        corpus, layouts=layouts, chunk_tokens=256, overlap=64, doc_ctx_chars=240
    )
    t_lex = time.perf_counter() - t0
    print(f"[{source}] Built ContextualPassageBM25 ({len(lex_idx.chunks)} chunks) in {t_lex:.2f}s", flush=True)

    # Build FastPlaid 2-bit compact index once on GPU (identical index format as B1_cpu_plaid2b!)
    enc = CL.ColBERTLongEncoder(str(ckpt_dir), device="cuda", local_files_only=True)
    t0 = time.perf_counter()
    store = CL.TokenDocStore.encode_corpus(
        corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=layouts
    )
    t_enc_corpus = time.perf_counter() - t0
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    tmp_root = Path(tempfile.mkdtemp(prefix=f"cr_phase_a_{source}_"))
    try:
        raw_plaid = CL.PlaidChunkFreeIndex.build(
            store,
            tmp_root / "raw",
            bucket_tokens=192,
            nbits=2,
            kmeans_niters=4,
            build_device="cuda",
            query_device="cpu",
            low_memory=False,
        )
        cmp_dir = tmp_root / "compact"
        raw_plaid.export_compact_serving(cmp_dir)
        t_build = raw_plaid.build_seconds
        raw_plaid.close()
        del store
        gc.collect()

        plaid = CL.PlaidChunkFreeIndex.load(cmp_dir, corpus, device="cpu", low_memory=False)
        disk_mb = round(plaid.disk_bytes() / (1024**2), 2)
        print(
            f"[{source}] Built compact FastPlaid ({disk_mb} MB) in encode={t_enc_corpus:.1f}s + index={t_build:.1f}s",
            flush=True,
        )

        # Locked PhaseAConfig (calibrated on dev1 tuning subset, verified on untouched confirmation subset)
        pa_cfg = PhaseAConfig()
        torch.set_num_threads(8)

        # Warmup
        _q0 = q_enc.encode_query(items[0]["question"])
        _lp0 = router.log_prior(items[0]["question"])
        _lx0 = lex_idx.search(items[0]["question"], top_k=64)
        _ = plaid.search(
            _q0,
            lp=_lp0,
            lam=0.5,
            multiscale=True,
            refine_sliding=True,
            refine_buckets=80,
            expand_margin=96,
            n_full_scores=1024,
            phase_a_cfg=pa_cfg,
            lexical_hits=_lx0,
        )

        recs: list[dict[str, Any]] = []
        lat_ms: list[float] = []
        doc_at_1 = 0
        bm25f_doc_at_1 = 0
        drown_r1 = 0
        miss_after5 = 0
        doc_lens = np.diff(corpus.bounds)

        # Optional QASPER well-posed paper-identified mode (single-doc prior oracle, docs/15 §6)
        qasper_single_recs: list[dict[str, Any]] = []
        n_docs = len(corpus.doc_ids)

        with pool_jsonl.open("w", encoding="utf-8") as f_pool:
            for idx_q, it in enumerate(items):
                t0 = time.perf_counter()
                qv = q_enc.encode_query(it["question"])
                lp = router.log_prior(it["question"])
                lex_hits = lex_idx.search(it["question"], top_k=64)
                wins_raw = plaid.search(
                    qv,
                    lp=lp,
                    lam=0.5,
                    multiscale=True,
                    refine_sliding=True,
                    refine_buckets=80,
                    expand_margin=96,
                    n_full_scores=1024,
                    layouts=layouts,
                    attach_table_headers=False,
                    phase_a_cfg=pa_cfg,
                    lexical_hits=lex_hits,
                )
                wins = CL._attach_table_headers(wins_raw, corpus, layouts)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lat_ms.append(dt_ms)

                di = int(it["di"])
                if int(np.argmax(lp)) == di:
                    bm25f_doc_at_1 += 1
                if wins and wins[0][0] == di:
                    doc_at_1 += 1

                ev = EC._eval_windows_external(wins, corpus, it)
                rec = {"qid": it["qid"], "doc_id": it["doc_id"], **ev}
                recs.append(rec)

                # Entity-drowning check
                d_s = int(corpus.bounds[di])
                d_len = max(1, int(doc_lens[di]))
                if it["spans"]:
                    g_pos = (int(it["spans"][0][0]) - d_s) / d_len
                    if g_pos > 0.05 and ev["recall_token_primo@2K"] < 0.5:
                        miss_after5 += 1
                        if wins and wins[0][0] == di and ((wins[0][1] - d_s) / d_len) <= 0.05:
                            drown_r1 += 1

                f_pool.write(
                    json.dumps(
                        {
                            "qid": it["qid"],
                            "doc_id": it["doc_id"],
                            "wins": [[int(d), int(a), int(b)] for d, a, b in wins_raw[:160]],
                        }
                    )
                    + "\n"
                )

                # For QASPER, also measure well-posed paper-identified localization (known paper ID)
                if source == "qasper":
                    lp_gold = np.full(n_docs, -50.0, dtype=np.float64)
                    lp_gold[di] = 0.0
                    lex_gold = [h for h in lex_hits if h[0] == di]
                    wins_gold = plaid.search(
                        qv,
                        lp=lp_gold,
                        lam=0.5,
                        multiscale=True,
                        refine_sliding=True,
                        refine_buckets=80,
                        expand_margin=96,
                        n_full_scores=1024,
                        layouts=layouts,
                        attach_table_headers=False,
                        phase_a_cfg=pa_cfg,
                        lexical_hits=lex_gold,
                    )
                    wins_gold = [w for w in wins_gold if w[0] == di]
                    ev_g = EC._eval_windows_external(wins_gold, corpus, it)
                    qasper_single_recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev_g})

                if (idx_q + 1) % 500 == 0 or (idx_q + 1) == len(items):
                    cur_2k = float(np.mean([r["recall_token_primo@2K"] for r in recs])) * 100.0
                    print(
                        f"  [{source}] {idx_q + 1}/{len(items)} | 2K={cur_2k:.2f}% | "
                        f"p50={np.median(lat_ms):.1f}ms",
                        flush=True,
                    )

        plaid.close()
        with res_jsonl.open("w", encoding="utf-8") as f_out:
            for r in recs:
                f_out.write(json.dumps(r) + "\n")

        meta = {
            "p50_ms": round(float(np.median(lat_ms)), 1),
            "p95_ms": round(float(np.percentile(lat_ms, 95)), 1),
            "disk_mb": disk_mb,
            "bm25f_doc_at_1": round(bm25f_doc_at_1 / max(1, len(recs)) * 100.0, 2),
            "doc_at_1": round(doc_at_1 / max(1, len(recs)) * 100.0, 2),
            "drown_r1_first5_on_miss": round(drown_r1 / max(1, miss_after5) * 100.0, 2),
            "miss_after5_count": miss_after5,
        }
        summary = EC._summarize_external(source, "B1_PhaseA_cpu", recs, meta)
        if qasper_single_recs:
            s_q = EC._summarize_external(source, "B1_PhaseA_cpu_paper_identified", qasper_single_recs, {})
            summary["qasper_paper_identified"] = s_q
            (src_out / "B1_PhaseA_cpu_paper_identified.json").write_text(
                json.dumps(s_q, indent=2), encoding="utf-8"
            )
            mq = s_q.get("metrics") or s_q["metriche"]
            print(
                f"  [qasper paper-identified] 2K={mq['recall_token_primo@2K'][0]:.2f}% "
                f"4K={mq['recall_token_primo@4K'][0]:.2f}% 12K={mq['recall_token_primo@12K'][0]:.2f}%",
                flush=True,
            )

        res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        ms = summary.get("metrics") or summary["metriche"]
        print(
            f"[{source} DONE] 2K={ms['recall_token_primo@2K'][0]:.2f}% 4K={ms['recall_token_primo@4K'][0]:.2f}% "
            f"12K={ms['recall_token_primo@12K'][0]:.2f}% p128={ms['pool128_token_primo'][0]:.2f}% | "
            f"bm25f@1={meta['bm25f_doc_at_1']:.1f}% doc@1={meta['doc_at_1']:.1f}% "
            f"drownR1={meta['drown_r1_first5_on_miss']:.1f}% | p50={meta['p50_ms']}ms",
            flush=True,
        )
        return summary
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import cr
    from cr.search import colbert_long as CL
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "2026-11-30-phase-a-esterni")
    p.add_argument("--ckpt", type=Path, default=WINNER_CKPT)
    p.add_argument("--sources", type=str, default=",".join(SOURCES))
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    q_enc = CL.OnnxColBERTQueryEncoder(
        str(args.ckpt), onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
    )

    summaries: dict[str, Any] = {}
    paired_vs_prev: dict[str, Any] = {}
    paired_vs_rag_s1: dict[str, Any] = {}
    paired_vs_rag_rr: dict[str, Any] = {}

    for src in sources:
        summaries[src] = eval_source_phase_a(
            src, args.out_dir, ckpt_dir=args.ckpt, q_enc=q_enc, qwen_tok=qwen_tok
        )
        cur_recs = [
            json.loads(l)
            for l in (args.out_dir / src / "B1_PhaseA_cpu.jsonl").read_text("utf-8").splitlines()
            if l.strip()
        ]
        prev_p = PREV_B1_DIR / src / "B1_cpu_plaid2b.jsonl"
        if prev_p.is_file():
            prev_recs = [json.loads(l) for l in prev_p.read_text("utf-8").splitlines() if l.strip()]
            paired_vs_prev[src] = _paired_cluster_bootstrap(cur_recs, prev_recs)
        rag_s1_p = RAG_SOTA_DIR / src / "RAG_Hybrid_Stage1.jsonl"
        if rag_s1_p.is_file():
            rag_recs = [json.loads(l) for l in rag_s1_p.read_text("utf-8").splitlines() if l.strip()]
            paired_vs_rag_s1[src] = _paired_cluster_bootstrap(cur_recs, rag_recs)
        rag_rr_p = RAG_SOTA_DIR / src / "RAG_Hybrid_Rerank06B.jsonl"
        if rag_rr_p.is_file():
            rr_recs = [json.loads(l) for l in rag_rr_p.read_text("utf-8").splitlines() if l.strip()]
            paired_vs_rag_rr[src] = _paired_cluster_bootstrap(cur_recs, rr_recs)

    def _m(src: str) -> dict[str, Any]:
        return summaries[src].get("metrics") or summaries[src]["metriche"]

    legal4 = [s for s in ("privacy_qa", "contractnli", "maud", "cuad") if s in summaries]
    macro5 = round(float(np.mean([_m(s)["recall_token_primo@2K"][0] for s in sources])), 2)
    macro4 = round(float(np.mean([_m(s)["recall_token_primo@2K"][0] for s in legal4])), 2) if legal4 else 0.0
    macro4_p128 = round(float(np.mean([_m(s)["pool128_token_primo"][0] for s in legal4])), 2) if legal4 else 0.0

    final = {
        "sources": summaries,
        "macro5_2k": macro5,
        "macro4_legal_2k": macro4,
        "macro4_legal_p128": macro4_p128,
        "paired_vs_prev_B1_cpu": paired_vs_prev,
        "paired_vs_RAG_Stage1_cpu": paired_vs_rag_s1,
        "paired_vs_RAG_Rerank06B_gpu": paired_vs_rag_rr,
    }
    (args.out_dir / "SUMMARY.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    print("\n================ PHASE A FROZEN EXTERNAL SUMMARY ================", flush=True)
    for src in sources:
        s = summaries[src]
        ms = _m(src)
        mt = s["meta"]
        pv = paired_vs_prev.get(src, {})
        rs = paired_vs_rag_s1.get(src, {})
        rr = paired_vs_rag_rr.get(src, {})
        print(
            f"  {src:12s} | PhaseA_CPU={ms['recall_token_primo@2K'][0]:5.2f}% "
            f"(p128={ms['pool128_token_primo'][0]:5.2f}%, p50={mt['p50_ms']:5.1f}ms) | "
            f"vs B1: {pv.get('delta', 0):+6.2f} [{pv.get('ci95_lo', 0):+.2f};{pv.get('ci95_hi', 0):+.2f}] | "
            f"vs RAG_S1: {rs.get('delta', 0):+6.2f} | vs RAG+RR06: {rr.get('delta', 0):+6.2f}",
            flush=True,
        )
    print(f"  MACRO-5 (with anon qasper): {macro5:.2f}% | MACRO-4 LEGAL: {macro4:.2f}% (p128={macro4_p128:.2f}%)", flush=True)
    if "qasper" in summaries and "qasper_paper_identified" in summaries["qasper"]:
        q_pi_s = summaries["qasper"]["qasper_paper_identified"]
        q_pi = (q_pi_s.get("metrics") or q_pi_s["metriche"])["recall_token_primo@2K"][0]
        m5_wp = round(
            float(np.mean([_m(s)["recall_token_primo@2K"][0] for s in legal4] + [q_pi])),
            2,
        )
        print(f"  QASPER paper-identified: {q_pi:.2f}% -> MACRO-5 well-posed: {m5_wp:.2f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
