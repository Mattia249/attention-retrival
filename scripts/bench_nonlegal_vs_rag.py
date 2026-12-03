"""Head-to-head non-legal cross-domain benchmark: Best Chunk RAG (SOTA) vs Our Best System (Phase A).

Evaluates BOTH quality (recall_token_primo@2K/4K/12K, p128, doc@1, paired cluster-bootstrap 95% CIs)
AND speed/cost (GPU indexing time, index MB, real 100%-CPU Stage-1 p50/p95 ms, GPU Stage-2 rerank ms)
across 5 completely non-legal, zero-contamination long-document benchmarks:
  1. ``covid_qa``     (Biomedical / Clinical full-text PMC papers)
  2. ``techqa``       (IT Technical Support & Engineering manuals)
  3. ``repliqa``      (Multi-domain zero-contamination reports, 17 topics)
  4. ``tydiqa_en``    (Long encyclopedic Wikipedia full articles, English)
  5. ``tydiqa_multi`` (Multilingual long articles: Finnish + Russian + Indonesian)

Four systems compared strictly apples-to-apples (all hyperparameters locked on dev1, ZERO tuning):
  - ``RAG_SOTA_Stage1_CPU``:      Qwen3-Embedding-0.6B (exact cosine) + contextual bm25s (256/64) + DocBM25 convex fusion
  - ``Ours_PhaseA_CPU``:          winner_ckpt mLateOn ONNX INT8 + DocRouterBM25F + Phase A (P1-P4 + P4B)
  - ``RAG_SOTA_Rerank06B_GPU``:   RAG_SOTA_Stage1 + Qwen3-Reranker-0.6B Cascade GPU top-64 (with [Document: ...] header)
  - ``Ours_PhaseA_Rerank06B_GPU``: Ours_PhaseA_CPU + SAME Qwen3-Reranker-0.6B Cascade GPU top-64 (with [Document: ...] header)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

SOURCES = ("covid_qa", "techqa", "repliqa", "tydiqa_en", "tydiqa_multi")
WINNER_CKPT = ROOT / "runs" / "2026-11-29-train-definitivo" / "winner_ckpt"
_UNI_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _uni_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in _UNI_WORD_RE.finditer(text)]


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
        "ours": round(mean_a, 2),
        "rag": round(mean_b, 2),
        "delta": round(mean_a - mean_b, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
        "n_q": int(len(all_a)),
        "n_docs": int(len(docs)),
    }


def _benchmark_rag_cpu_encode_ms(
    cpu_emb: Any,
    questions: list[str],
    *,
    n_sample: int = 40,
    seed: int = 0,
) -> tuple[float, float]:
    """Measure real single-query CPU encoding latency (8 threads) of Qwen3-Embedding-0.6B."""
    torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(questions), size=min(n_sample, len(questions)), replace=False)
    # Warmup
    _ = cpu_emb.encode([questions[int(idxs[0])]], is_query=True, max_length=512, max_batch_size=1)
    lats: list[float] = []
    for i in idxs.tolist():
        t0 = time.perf_counter()
        _ = cpu_emb.encode([questions[i]], is_query=True, max_length=512, max_batch_size=1)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(lats)), 1), round(float(np.percentile(lats, 95)), 1)


def _save_jsonl(path: Path, recs: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def run_benchmark_source(
    source: str,
    out_dir: Path,
    *,
    qwen_tok: Any,
    q_enc: Any,
    ckpt_dir: Path = WINNER_CKPT,
) -> dict[str, Any]:
    import eval_colbert_externals as EC
    import eval_rag_sota_externals as RS
    from cr.search import colbert_long as CL
    from cr.search.doc_router import ContextualPassageBM25, DocRouterBM25F
    from cr.search.submodular_decoder import PhaseAConfig

    # Ensure RAG's bm25s uses Unicode tokenizer too (fair for Russian Cyrillic on tydiqa_multi!)
    RS._bm25_tokens = _uni_tokens

    src_out = out_dir / source
    src_out.mkdir(parents=True, exist_ok=True)
    done_p = src_out / "SOURCE_REPORT.json"
    if done_p.is_file():
        print(f"[{source}] Reusing completed report from {done_p}", flush=True)
        return json.loads(done_p.read_text("utf-8"))

    print(f"\n==================== [{source}] HEAD-TO-HEAD NON-LEGAL ====================", flush=True)
    corpus, items, extracted_dir = EC._load_external_corpus(source, qwen_tok)
    layouts = CL.load_doc_layouts(corpus, extracted_dir)
    questions = [it["question"] for it in items]
    n_tok = int(corpus.bounds[-1])
    doc_lens = np.diff(corpus.bounds)
    print(
        f"[{source}] {len(corpus.doc_ids)} docs ({n_tok:,} tok, med={int(np.median(doc_lens)):,} "
        f"p90={int(np.percentile(doc_lens, 90)):,}), {len(items)} queries",
        flush=True,
    )

    # =========================================================================
    # PART 1: OUR BEST SYSTEM — Stage 1 CPU (Phase A)
    # =========================================================================
    ours_s1_json = src_out / "Ours_PhaseA_CPU.json"
    ours_s1_jsonl = src_out / "Ours_PhaseA_CPU.jsonl"
    ours_pool_jsonl = src_out / "ours_phase_a_pools.jsonl"

    if ours_s1_json.is_file() and ours_s1_jsonl.is_file() and ours_pool_jsonl.is_file():
        ours_s1_sum = json.loads(ours_s1_json.read_text("utf-8"))
        ours_s1_recs = _load_jsonl(ours_s1_jsonl)
        ours_pools = [json.loads(l)["wins"] for l in ours_pool_jsonl.read_text("utf-8").splitlines() if l.strip()]
        ours_m = ours_s1_sum.get("metrics") or ours_s1_sum["metriche"]
        print(f"  [Ours_PhaseA_CPU] Reused cached 2K={ours_m['recall_token_primo@2K'][0]:.2f}%", flush=True)
    else:
        t0 = time.perf_counter()
        router = DocRouterBM25F.from_corpus(corpus, layouts=layouts)
        lex_idx = ContextualPassageBM25(
            corpus, layouts=layouts, chunk_tokens=256, overlap=64, doc_ctx_chars=240
        )
        t_lex_build = time.perf_counter() - t0

        enc = CL.ColBERTLongEncoder(str(ckpt_dir), device="cuda", local_files_only=True)
        t0 = time.perf_counter()
        store = CL.TokenDocStore.encode_corpus(
            corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=layouts
        )
        t_col_enc = time.perf_counter() - t0
        del enc
        gc.collect()
        torch.cuda.empty_cache()

        tmp_root = Path(tempfile.mkdtemp(prefix=f"cr_nonleg_{source}_"))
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
            t_plaid_build = raw_plaid.build_seconds
            raw_plaid.close()
            del store
            gc.collect()

            plaid = CL.PlaidChunkFreeIndex.load(cmp_dir, corpus, device="cpu", low_memory=False)
            ours_disk_mb = round(plaid.disk_bytes() / (1024**2), 2)
            pa_cfg = PhaseAConfig()
            torch.set_num_threads(8)

            # Warmup
            _ = plaid.search(
                q_enc.encode_query(questions[0]),
                lp=router.log_prior(questions[0]),
                lam=0.5,
                multiscale=True,
                refine_sliding=True,
                refine_buckets=80,
                expand_margin=96,
                n_full_scores=1024,
                layouts=layouts,
                attach_table_headers=False,
                phase_a_cfg=pa_cfg,
                lexical_hits=lex_idx.search(questions[0], top_k=64),
            )

            ours_s1_recs = []
            ours_pools = []
            ours_lat_ms = []
            ours_doc1 = 0
            with ours_pool_jsonl.open("w", encoding="utf-8") as fp:
                for qi, it in enumerate(items):
                    t0 = time.perf_counter()
                    qv = q_enc.encode_query(it["question"])
                    lp = router.log_prior(it["question"])
                    lh = lex_idx.search(it["question"], top_k=64)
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
                        lexical_hits=lh,
                    )
                    wins = CL._attach_table_headers(wins_raw, corpus, layouts)
                    ours_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    if wins and wins[0][0] == int(it["di"]):
                        ours_doc1 += 1
                    ev = EC._eval_windows_external(wins, corpus, it)
                    ours_s1_recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev})
                    w_top = [[int(d), int(a), int(b)] for d, a, b in wins_raw[:160]]
                    ours_pools.append(w_top)
                    fp.write(json.dumps({"qid": it["qid"], "doc_id": it["doc_id"], "wins": w_top}) + "\n")
                    if (qi + 1) % 500 == 0 or (qi + 1) == len(items):
                        cur = float(np.mean([r["recall_token_primo@2K"] for r in ours_s1_recs])) * 100.0
                        print(f"  [Ours_PhaseA_CPU] {qi+1}/{len(items)} | 2K={cur:.2f}% | p50={np.median(ours_lat_ms):.1f}ms", flush=True)
            plaid.close()
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        _save_jsonl(ours_s1_jsonl, ours_s1_recs)
        ours_s1_meta = {
            "stage1_cpu_p50_ms": round(float(np.median(ours_lat_ms)), 1),
            "stage1_cpu_p95_ms": round(float(np.percentile(ours_lat_ms, 95)), 1),
            "index_gpu_s": round(t_col_enc + t_plaid_build, 1),
            "index_lex_cpu_s": round(t_lex_build, 2),
            "index_total_s": round(t_col_enc + t_plaid_build + t_lex_build, 1),
            "index_mb": ours_disk_mb,
            "doc_at_1": round(ours_doc1 / max(1, len(ours_s1_recs)) * 100.0, 2),
        }
        ours_s1_sum = EC._summarize_external(source, "Ours_PhaseA_CPU", ours_s1_recs, ours_s1_meta)
        ours_s1_json.write_text(json.dumps(ours_s1_sum, indent=2), encoding="utf-8")

    # =========================================================================
    # PART 2: BEST CHUNK RAG (SOTA) — Stage 1 CPU
    # =========================================================================
    rag_s1_json = src_out / "RAG_SOTA_Stage1_CPU.json"
    rag_s1_jsonl = src_out / "RAG_SOTA_Stage1_CPU.jsonl"
    rag_pool_jsonl = src_out / "rag_sota_pools.jsonl"

    t0_chk = time.perf_counter()
    chunks, chunk_texts, chunk_docs = RS.build_contextual_chunks(
        corpus, layouts, chunk_tokens=256, overlap=64, doc_ctx_chars=320
    )
    t_chk_s = time.perf_counter() - t0_chk

    if rag_s1_json.is_file() and rag_s1_jsonl.is_file() and rag_pool_jsonl.is_file():
        rag_s1_sum = json.loads(rag_s1_json.read_text("utf-8"))
        rag_s1_recs = _load_jsonl(rag_s1_jsonl)
        rag_pools_cids = [json.loads(l)["cids"] for l in rag_pool_jsonl.read_text("utf-8").splitlines() if l.strip()]
        rag_m = rag_s1_sum.get("metrics") or rag_s1_sum["metriche"]
        print(f"  [RAG_SOTA_Stage1] Reused cached 2K={rag_m['recall_token_primo@2K'][0]:.2f}%", flush=True)
    else:
        t0 = time.perf_counter()
        bm25_idx = RS.build_bm25s_index(chunk_texts)
        t_bm25_s = time.perf_counter() - t0

        emb_gpu = RS.FastQwenEmbedder(RS.EMB_MODEL, device="cuda")
        t0 = time.perf_counter()
        chunk_embs = emb_gpu.encode(chunk_texts, is_query=False, max_length=512, max_batch_tokens=16384, max_batch_size=128)
        t_emb_gpu_s = time.perf_counter() - t0
        q_embs = emb_gpu.encode(questions, is_query=True, max_length=512, max_batch_tokens=8192, max_batch_size=64)
        rag_index_mb = round(chunk_embs.astype(np.float16).nbytes / (1024**2), 2)
        del emb_gpu
        gc.collect()
        torch.cuda.empty_cache()

        lps_doc = [it["lp"] for it in items]
        torch.set_num_threads(8)
        # dev1-locked SOTA config: convex fusion w_bm25=0.5, w_doc=0.4
        rag_cids, rag_scs, search_lats_ms = RS.hybrid_stage1_search(
            q_embs,
            chunk_embs,
            chunk_docs,
            bm25_idx,
            questions,
            lps_doc,
            w_bm25=0.5,
            w_doc=0.4,
            top_k_dense=256,
            top_k_bm25=256,
            n_out=160,
            mode="convex",
        )
        del chunk_embs, q_embs, bm25_idx
        gc.collect()

        # Measure REAL single-query CPU encoding time for Qwen3-Embedding-0.6B on this benchmark's queries!
        emb_cpu = RS.FastQwenEmbedder(RS.EMB_MODEL, device="cpu")
        cpu_enc_p50, cpu_enc_p95 = _benchmark_rag_cpu_encode_ms(emb_cpu, questions, n_sample=40, seed=0)
        del emb_cpu
        gc.collect()

        search_p50 = round(float(np.median(search_lats_ms)), 1)
        search_p95 = round(float(np.percentile(search_lats_ms, 95)), 1)

        rag_s1_recs = []
        rag_pools_cids = []
        rag_doc1 = 0
        with rag_pool_jsonl.open("w", encoding="utf-8") as fp:
            for qi, it in enumerate(items):
                cids = rag_cids[qi]
                wins = [chunks[c] for c in cids]
                if wins and wins[0][0] == int(it["di"]):
                    rag_doc1 += 1
                ev = EC._eval_windows_external(wins, corpus, it)
                rag_s1_recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev})
                rag_pools_cids.append(cids[:160])
                fp.write(json.dumps({"qid": it["qid"], "doc_id": it["doc_id"], "cids": cids[:160]}) + "\n")

        _save_jsonl(rag_s1_jsonl, rag_s1_recs)
        rag_s1_meta = {
            "cpu_encode_p50_ms": cpu_enc_p50,
            "cpu_encode_p95_ms": cpu_enc_p95,
            "cpu_search_p50_ms": search_p50,
            "cpu_search_p95_ms": search_p95,
            "stage1_cpu_p50_ms": round(cpu_enc_p50 + search_p50, 1),
            "stage1_cpu_p95_ms": round(cpu_enc_p95 + search_p95, 1),
            "index_gpu_s": round(t_emb_gpu_s, 1),
            "index_lex_cpu_s": round(t_chk_s + t_bm25_s, 2),
            "index_total_s": round(t_emb_gpu_s + t_chk_s + t_bm25_s, 1),
            "index_mb": rag_index_mb,
            "n_chunks": len(chunks),
            "doc_at_1": round(rag_doc1 / max(1, len(rag_s1_recs)) * 100.0, 2),
        }
        rag_s1_sum = EC._summarize_external(source, "RAG_SOTA_Stage1_CPU", rag_s1_recs, rag_s1_meta)
        rag_s1_json.write_text(json.dumps(rag_s1_sum, indent=2), encoding="utf-8")
        rag_m = rag_s1_sum.get("metrics") or rag_s1_sum["metriche"]
        print(
            f"  [RAG_SOTA_Stage1] 2K={rag_m['recall_token_primo@2K'][0]:.2f}% "
            f"p128={rag_m['pool128_token_primo'][0]:.2f}% | "
            f"CPU p50={rag_s1_meta['stage1_cpu_p50_ms']}ms (enc={cpu_enc_p50}ms + srch={search_p50}ms)",
            flush=True,
        )

    # =========================================================================
    # PART 3: STAGE 2 — IDENTICAL Qwen3-Reranker-0.6B Cascade GPU top-64 on BOTH!
    # =========================================================================
    ours_s2_json = src_out / "Ours_PhaseA_Rerank06B_GPU.json"
    ours_s2_jsonl = src_out / "Ours_PhaseA_Rerank06B_GPU.jsonl"
    rag_s2_json = src_out / "RAG_SOTA_Rerank06B_GPU.json"
    rag_s2_jsonl = src_out / "RAG_SOTA_Rerank06B_GPU.jsonl"

    need_ours_s2 = not (ours_s2_json.is_file() and ours_s2_jsonl.is_file())
    need_rag_s2 = not (rag_s2_json.is_file() and rag_s2_jsonl.is_file())

    if need_ours_s2 or need_rag_s2:
        rr = CL.QwenPrefixCachedRerankerGPU(
            device="cuda",
            batch_size=64,
            max_batch_tokens=6144,
            max_doc_tokens=512,
            use_cascade=True,
            local_files_only=True,
        )
        # Warmup
        _ = rr.score(questions[0], [chunk_texts[c] for c in rag_pools_cids[0][:16]])

        if need_ours_s2:
            # Build exact same [Document: <320 chars>]\n<passage> format for Ours_PhaseA pools!
            doc_ctx = [RS._clean_doc_context(corpus.texts[did], 320) for did in corpus.doc_ids]
            ours_s2_recs = []
            ours_rr_ms = []
            ours_s2_doc1 = 0
            for qi, it in enumerate(items):
                pool_w = [tuple(w) for w in ours_pools[qi]]
                top_w = pool_w[:64]
                rest_w = pool_w[64:]
                passages = []
                for d, a, b in top_w:
                    body = CL.passage_text_for_reranker(
                        corpus, (d, a, b), layouts=layouts, include_doc_title=False
                    )
                    if doc_ctx[d]:
                        passages.append(f"[Document: {doc_ctx[d]}]\n{body}")
                    else:
                        passages.append(body)
                t0 = time.perf_counter()
                scs = rr.score(it["question"], passages) if passages else []
                ord_i = np.argsort(-np.asarray(scs, dtype=np.float64), kind="stable")
                reranked = [top_w[i] for i in ord_i.tolist()] + rest_w
                wins = CL._attach_table_headers(reranked, corpus, layouts)
                ours_rr_ms.append((time.perf_counter() - t0) * 1000.0)
                if wins and wins[0][0] == int(it["di"]):
                    ours_s2_doc1 += 1
                ev = EC._eval_windows_external(wins, corpus, it)
                ours_s2_recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev})
                if (qi + 1) % 500 == 0 or (qi + 1) == len(items):
                    cur = float(np.mean([r["recall_token_primo@2K"] for r in ours_s2_recs])) * 100.0
                    print(f"  [Ours_PhaseA+RR06] {qi+1}/{len(items)} | 2K={cur:.2f}% | rr_p50={np.median(ours_rr_ms):.1f}ms", flush=True)
            _save_jsonl(ours_s2_jsonl, ours_s2_recs)
            rr_p50 = round(float(np.median(ours_rr_ms)), 1)
            rr_p95 = round(float(np.percentile(ours_rr_ms, 95)), 1)
            s1_p50 = float(ours_s1_sum["meta"]["stage1_cpu_p50_ms"])
            ours_s2_meta = {
                "rerank_gpu_p50_ms": rr_p50,
                "rerank_gpu_p95_ms": rr_p95,
                "total_p50_ms": round(s1_p50 + rr_p50, 1),
                "doc_at_1": round(ours_s2_doc1 / max(1, len(ours_s2_recs)) * 100.0, 2),
            }
            ours_s2_sum = EC._summarize_external(source, "Ours_PhaseA_Rerank06B_GPU", ours_s2_recs, ours_s2_meta)
            ours_s2_json.write_text(json.dumps(ours_s2_sum, indent=2), encoding="utf-8")
        else:
            ours_s2_sum = json.loads(ours_s2_json.read_text("utf-8"))
            ours_s2_recs = _load_jsonl(ours_s2_jsonl)

        if need_rag_s2:
            rag_s2_recs = []
            rag_rr_ms = []
            rag_s2_doc1 = 0
            for qi, it in enumerate(items):
                cids = rag_pools_cids[qi]
                top_c = cids[:64]
                rest_c = cids[64:]
                passages = [chunk_texts[c] for c in top_c]
                t0 = time.perf_counter()
                scs = rr.score(it["question"], passages) if passages else []
                ord_i = np.argsort(-np.asarray(scs, dtype=np.float64), kind="stable")
                reranked_c = [top_c[i] for i in ord_i.tolist()] + rest_c
                wins = [chunks[c] for c in reranked_c]
                rag_rr_ms.append((time.perf_counter() - t0) * 1000.0)
                if wins and wins[0][0] == int(it["di"]):
                    rag_s2_doc1 += 1
                ev = EC._eval_windows_external(wins, corpus, it)
                rag_s2_recs.append({"qid": it["qid"], "doc_id": it["doc_id"], **ev})
                if (qi + 1) % 500 == 0 or (qi + 1) == len(items):
                    cur = float(np.mean([r["recall_token_primo@2K"] for r in rag_s2_recs])) * 100.0
                    print(f"  [RAG_SOTA+RR06]    {qi+1}/{len(items)} | 2K={cur:.2f}% | rr_p50={np.median(rag_rr_ms):.1f}ms", flush=True)
            _save_jsonl(rag_s2_jsonl, rag_s2_recs)
            rr_p50 = round(float(np.median(rag_rr_ms)), 1)
            rr_p95 = round(float(np.percentile(rag_rr_ms, 95)), 1)
            s1_p50 = float(rag_s1_sum["meta"]["stage1_cpu_p50_ms"])
            rag_s2_meta = {
                "rerank_gpu_p50_ms": rr_p50,
                "rerank_gpu_p95_ms": rr_p95,
                "total_p50_ms": round(s1_p50 + rr_p50, 1),
                "doc_at_1": round(rag_s2_doc1 / max(1, len(rag_s2_recs)) * 100.0, 2),
            }
            rag_s2_sum = EC._summarize_external(source, "RAG_SOTA_Rerank06B_GPU", rag_s2_recs, rag_s2_meta)
            rag_s2_json.write_text(json.dumps(rag_s2_sum, indent=2), encoding="utf-8")
        else:
            rag_s2_sum = json.loads(rag_s2_json.read_text("utf-8"))
            rag_s2_recs = _load_jsonl(rag_s2_jsonl)

        del rr
        gc.collect()
        torch.cuda.empty_cache()
    else:
        ours_s2_sum = json.loads(ours_s2_json.read_text("utf-8"))
        ours_s2_recs = _load_jsonl(ours_s2_jsonl)
        rag_s2_sum = json.loads(rag_s2_json.read_text("utf-8"))
        rag_s2_recs = _load_jsonl(rag_s2_jsonl)

    paired_s1 = _paired_bootstrap(ours_s1_recs, rag_s1_recs)
    paired_s2 = _paired_bootstrap(ours_s2_recs, rag_s2_recs)

    report = {
        "source": source,
        "n_docs": len(corpus.doc_ids),
        "n_tokens": n_tok,
        "n_queries": len(items),
        "Ours_PhaseA_CPU": ours_s1_sum,
        "RAG_SOTA_Stage1_CPU": rag_s1_sum,
        "Ours_PhaseA_Rerank06B_GPU": ours_s2_sum,
        "RAG_SOTA_Rerank06B_GPU": rag_s2_sum,
        "paired_stage1_ours_minus_rag": paired_s1,
        "paired_stage2_ours_minus_rag": paired_s2,
    }
    done_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[{source} SUMMARY] "
        f"S1 CPU: Ours={paired_s1['ours']:.2f}% ({ours_s1_sum['meta']['stage1_cpu_p50_ms']}ms) vs "
        f"RAG={paired_s1['rag']:.2f}% ({rag_s1_sum['meta']['stage1_cpu_p50_ms']}ms) "
        f"[Δ={paired_s1['delta']:+.2f} {paired_s1['ci95_lo']:+.2f}..{paired_s1['ci95_hi']:+.2f}] | "
        f"S2 GPU: Ours={paired_s2['ours']:.2f}% ({ours_s2_sum['meta']['total_p50_ms']}ms) vs "
        f"RAG={paired_s2['rag']:.2f}% ({rag_s2_sum['meta']['total_p50_ms']}ms) "
        f"[Δ={paired_s2['delta']:+.2f} {paired_s2['ci95_lo']:+.2f}..{paired_s2['ci95_hi']:+.2f}]",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    import cr
    from cr.search import colbert_long as CL
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "2026-11-30-nonlegali-vs-rag")
    p.add_argument("--sources", type=str, default=",".join(SOURCES))
    p.add_argument("--ckpt", type=Path, default=WINNER_CKPT)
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

    all_rep: dict[str, Any] = {}
    for src in sources:
        all_rep[src] = run_benchmark_source(
            src, args.out_dir, qwen_tok=qwen_tok, q_enc=q_enc, ckpt_dir=args.ckpt
        )

    def _macro(key: str) -> float:
        return round(
            float(
                np.mean(
                    [
                        (all_rep[s][key].get("metrics") or all_rep[s][key]["metriche"])[
                            "recall_token_primo@2K"
                        ][0]
                        for s in sources
                    ]
                )
            ),
            2,
        )

    def _macro_p128(key: str) -> float:
        return round(
            float(
                np.mean(
                    [
                        (all_rep[s][key].get("metrics") or all_rep[s][key]["metriche"])[
                            "pool128_token_primo"
                        ][0]
                        for s in sources
                    ]
                )
            ),
            2,
        )

    summary = {
        "sources": all_rep,
        "macro5_nonlegal_2k": {
            "Ours_PhaseA_CPU": _macro("Ours_PhaseA_CPU"),
            "RAG_SOTA_Stage1_CPU": _macro("RAG_SOTA_Stage1_CPU"),
            "Ours_PhaseA_Rerank06B_GPU": _macro("Ours_PhaseA_Rerank06B_GPU"),
            "RAG_SOTA_Rerank06B_GPU": _macro("RAG_SOTA_Rerank06B_GPU"),
        },
        "macro5_nonlegal_p128": {
            "Ours_PhaseA_CPU": _macro_p128("Ours_PhaseA_CPU"),
            "RAG_SOTA_Stage1_CPU": _macro_p128("RAG_SOTA_Stage1_CPU"),
        },
    }
    (args.out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n==================== FINAL NON-LEGAL 5-BENCHMARK SUMMARY ====================", flush=True)
    for src in sources:
        r = all_rep[src]
        p1 = r["paired_stage1_ours_minus_rag"]
        p2 = r["paired_stage2_ours_minus_rag"]
        o1_ms = r["Ours_PhaseA_CPU"]["meta"]["stage1_cpu_p50_ms"]
        r1_ms = r["RAG_SOTA_Stage1_CPU"]["meta"]["stage1_cpu_p50_ms"]
        o2_ms = r["Ours_PhaseA_Rerank06B_GPU"]["meta"]["total_p50_ms"]
        r2_ms = r["RAG_SOTA_Rerank06B_GPU"]["meta"]["total_p50_ms"]
        print(
            f"  {src:13s} | S1 CPU: Ours={p1['ours']:5.2f}% ({o1_ms:5.1f}ms) vs RAG={p1['rag']:5.2f}% ({r1_ms:5.1f}ms) [Δ={p1['delta']:+6.2f}] | "
            f"S2 GPU: Ours={p2['ours']:5.2f}% ({o2_ms:5.1f}ms) vs RAG={p2['rag']:5.2f}% ({r2_ms:5.1f}ms) [Δ={p2['delta']:+6.2f}]",
            flush=True,
        )
    m = summary["macro5_nonlegal_2k"]
    mp = summary["macro5_nonlegal_p128"]
    print(
        f"  MACRO-5 NON-LEGAL | S1 CPU: Ours={m['Ours_PhaseA_CPU']:.2f}% vs RAG={m['RAG_SOTA_Stage1_CPU']:.2f}% "
        f"(Δ={m['Ours_PhaseA_CPU'] - m['RAG_SOTA_Stage1_CPU']:+.2f} pt) | "
        f"S2 GPU: Ours={m['Ours_PhaseA_Rerank06B_GPU']:.2f}% vs RAG={m['RAG_SOTA_Rerank06B_GPU']:.2f}% "
        f"(Δ={m['Ours_PhaseA_Rerank06B_GPU'] - m['RAG_SOTA_Rerank06B_GPU']:+.2f} pt) | "
        f"p128: Ours={mp['Ours_PhaseA_CPU']:.2f}% vs RAG={mp['RAG_SOTA_Stage1_CPU']:.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
