"""Locked external benchmark baseline for Option 1 (mLateOn w4096+pref, B1 CPU PLAID+S1.5, B3 GPU).

Strictly zero hyperparameter tuning on externals: runs the exact configurations selected and
locked on internal ``dev1``:
  1. ``mlateon_exact_gpu``: lightonai/mLateOn (Apache 2.0), w4096+prefix, multiscale (96/192/384),
     lam=0.5 (corpus-only DocBM25 per external corpus), table-header attach.
  2. ``B1_cpu_plaid2b``: 100% CPU serving on the single FastPlaid 2-bit index (btok=192) +
     zero-overhead Stage 1.5 sliding-window multiscale (n_full_scores=1024, refine_buckets=80,
     expand_margin=96, lam=0.5) + ONNX INT8 CPU query encoder (model_int8.onnx).
  3. ``B3_gpu_plaid_k64``: shared B1 PLAID Stage 1 candidate pool + Qwen/Qwen3-Reranker-0.6B GPU
     with exact prefix KV-cache + 2-row lm_head (top_k=64, batch_size=32, max_doc_tokens=512).

Evaluates all 5 external benchmarks (``privacy_qa``, ``contractnli``, ``qasper``, ``maud``, ``cuad``)
using the exact corpus (including distractor docs), Qwen3.5 tokenization, spans, and metrics of
``scripts/valuta_esterno.py`` & ``scripts/audit_semantico_esterni.py``, computing paired
document-clustered 95% bootstrap CIs against archived runs in ``runs/2026-11-28-audit-studente/``.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/esterni_colbert.py --phase stage1
  .venv/Scripts/python.exe -X utf8 scripts/esterni_colbert.py --phase b3
  .venv/Scripts/python.exe -X utf8 scripts/esterni_colbert.py --phase summary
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

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

OUT_DIR = RADICE / "runs" / "2026-11-29-esterni-colbert"
AUDIT_DIR = RADICE / "runs" / "2026-11-28-audit-studente"
PREP_ROOT = RADICE / "data" / "esterno-preparato"

MLATEON_REPO = "lightonai/mLateOn"
SOURCES = ("privacy_qa", "contractnli", "qasper", "maud", "cuad")
LOCKED_CFG = {
    "encoder": MLATEON_REPO,
    "license": "Apache-2.0",
    "window_tokens": 4096,
    "margin_tokens": 256,
    "prefix_tokens": 128,
    "scales": (3, 6, 12),
    "mode": "stratified",
    "lam": 0.5,
    "plaid_nbits": 2,
    "plaid_bucket_tokens": 192,
    "plaid_n_full_scores": 1024,
    "plaid_refine_buckets": 80,
    "plaid_expand_margin": 96,
    "plaid_prior_probe_docs": 8,
    "plaid_prior_probe_k": 24,
    "plaid_adc_inv_norm": True,
    "b3_reranker": "Qwen/Qwen3-Reranker-0.6B",
    "b3_top_k": 64,
    "b3_max_doc_tokens": 512,
    "b3_batch_size": 64,
    "b3_max_batch_tokens": 6144,
    "b3_use_cascade": True,
}


def _load_external_corpus(sorgente: str, qwen_tok):
    """Exact same corpus loading as ``scripts/valuta_esterno.py`` (includes distractors!)."""
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from sistema_finale import DocBM25, log_softmax_prior

    prep = PREP_ROOT / sorgente
    est = prep / "estratti"
    domande = D.leggi_jsonl(str(prep / "domande.jsonl"))
    doc_ids = sorted(d for d in os.listdir(est) if (est / d / "text.txt").is_file())
    doc_idx = {d: i for i, d in enumerate(doc_ids)}

    cache_doc = D.CacheDocumenti(qwen_tok, estrazioni=est, max_in_memoria=1)
    ids_len: list[int] = []
    offsets: list[np.ndarray] = []
    esclusi: list[np.ndarray] = []
    testi: dict[str, str] = {}
    for d in doc_ids:
        doc = cache_doc.get(d)
        testi[d] = D.leggi_testo(d, est)
        ids_len.append(len(doc.ids))
        offsets.append(doc.offsets)
        esclusi.append(doc.esclusi)

    lim = np.zeros(len(doc_ids) + 1, dtype=np.int64)
    lim[1:] = np.cumsum(ids_len, dtype=np.int64)
    corpus = E.CorpusDev(
        est,
        doc_ids,
        lim,
        offsets,
        np.concatenate(esclusi) if esclusi else np.zeros(0, bool),
        testi,
    )

    # Verify exact token & question parity with archived audit summary
    audit_sum_path = AUDIT_DIR / f"esterno-{sorgente}" / "summary.json"
    if audit_sum_path.is_file():
        asum = json.loads(audit_sum_path.read_text("utf-8"))
        assert int(corpus.n_token) == int(asum["n_token_corpus"]), (
            f"{sorgente}: corpus tokens {corpus.n_token} != audit {asum['n_token_corpus']}"
        )
        assert len(domande) == int(asum["n_domande"]), (
            f"{sorgente}: questions {len(domande)} != audit {asum['n_domande']}"
        )

    # Corpus-only DocBM25 (identical to valuta_esterno.py line 536)
    bmdoc = DocBM25(est)
    pos_corpus = np.asarray([bmdoc.pos[d] for d in doc_ids], dtype=np.int64)

    items: list[dict[str, Any]] = []
    for q in domande:
        lp = log_softmax_prior(bmdoc.punteggi(q["question"]))[pos_corpus].astype(np.float32)
        items.append(
            {
                "qid": q["qid"],
                "question": q["question"],
                "doc_id": q["doc_id"],
                "di": doc_idx[q["doc_id"]],
                "spans": [tuple(sp) for sp in q["answer_char_spans"]],
                "lp": lp,
            }
        )
    return corpus, items, est


def _eval_windows_external(
    wins: list[tuple[int, int, int]], corpus, item: dict[str, Any]
) -> dict[str, float]:
    from ar.train import eval_rapida as E

    di = item["di"]
    spans = item["spans"]
    iv2k = E.applica_budget(wins, 2048)
    iv4k = E.applica_budget(wins, 4096)
    iv12k = E.applica_budget(wins, 12288)

    c2k_tok = E.coperture_span_token(iv2k, corpus, di, spans)
    c4k_tok = E.coperture_span_token(iv4k, corpus, di, spans)
    c12k_tok = E.coperture_span_token(iv12k, corpus, di, spans)
    pool128_tok = E.coperture_span_token([w[:3] for w in wins[:128]], corpus, di, spans[:1])[0]
    cov2k_char = E.copertura_oro(iv2k, corpus, di, spans[:1])

    return {
        "recall_token_primo@2K": float(c2k_tok[0] >= 0.5),
        "recall_token_ogni_span@2K": float(min(c2k_tok) >= 0.5),
        "recall_token_primo@4K": float(c4k_tok[0] >= 0.5),
        "recall_token_primo@12K": float(c12k_tok[0] >= 0.5),
        "pool128_token_primo": float(pool128_tok >= 0.5),
        "recall@2K": float(cov2k_char >= 0.5),
        "copertura@2K": float(cov2k_char),
    }


def _summarize_external(
    sorgente: str,
    sys_name: str,
    records: list[dict[str, Any]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    from sonda6_comune import bootstrap_cluster

    docs = [r["doc_id"] for r in records]
    metrics = (
        "recall_token_primo@2K",
        "recall_token_ogni_span@2K",
        "recall_token_primo@4K",
        "recall_token_primo@12K",
        "pool128_token_primo",
        "recall@2K",
    )
    out: dict[str, Any] = {
        "sorgente": sorgente,
        "sistema": sys_name,
        "n": len(records),
        "n_docs_with_q": len(set(docs)),
        "meta": meta,
        "metriche": {},
    }
    for m in metrics:
        vals = np.asarray([r[m] for r in records], dtype=np.float64)
        mean, lo, hi = bootstrap_cluster(vals, docs, seed=0, n_boot=2000)
        out["metriche"][m] = [round(100 * mean, 2), round(100 * lo, 2), round(100 * hi, 2)]

    # Paired bootstrap vs archived runs in runs/2026-11-28-audit-studente/esterno-<sorgente>/
    audit_pq = AUDIT_DIR / f"esterno-{sorgente}" / "per_question.jsonl"
    if audit_pq.is_file():
        ref_by_sys: dict[str, dict[str, dict]] = {
            "rrf_prior_g1": {},
            "semantico": {},
            "mix_semantico_g1": {},
        }
        with audit_pq.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["sistema"] in ref_by_sys:
                    ref_by_sys[r["sistema"]][r["qid"]] = r
        rec_map = {r["qid"]: r for r in records}
        qids = sorted(rec_map)
        doc_ord = [rec_map[q]["doc_id"] for q in qids]
        paired: dict[str, dict[str, Any]] = {}
        for ref_name, ref_map in ref_by_sys.items():
            if len(ref_map) != len(qids):
                continue
            p_sys: dict[str, Any] = {}
            for m in ("recall_token_primo@2K", "recall_token_ogni_span@2K", "pool128_token_primo"):
                a = np.asarray([rec_map[q][m] for q in qids], dtype=np.float64)
                b = np.asarray([ref_map[q][m] for q in qids], dtype=np.float64)
                d_mean, d_lo, d_hi = bootstrap_cluster(a - b, doc_ord, seed=0, n_boot=2000)
                p_sys[m] = {
                    "ref": round(100 * float(b.mean()), 2),
                    "ours": round(100 * float(a.mean()), 2),
                    "delta_ic95": [round(100 * d_mean, 2), round(100 * d_lo, 2), round(100 * d_hi, 2)],
                    "guadagni": int(np.count_nonzero(a > b)),
                    "perdite": int(np.count_nonzero(a < b)),
                }
            paired[ref_name] = p_sys
        out["paired_vs_audit"] = paired
    return out


def _print_ext_summary(s: dict[str, Any]) -> None:
    m = s["metriche"]
    meta = s["meta"]
    p_old = s.get("paired_vs_audit", {}).get("rrf_prior_g1", {}).get("recall_token_primo@2K")
    delta_str = ""
    if p_old:
        d = p_old["delta_ic95"]
        delta_str = f" | vs prod({p_old['ref']:.1f}): {d[0]:+5.2f} [{d[1]:+5.2f};{d[2]:+5.2f}]"
    lat_str = f" | p50={meta.get('p50_ms', 0):.1f}ms" if "p50_ms" in meta else ""
    print(
        f"[{s['sorgente']:11s} | {s['sistema']:18s}] "
        f"2K={m['recall_token_primo@2K'][0]:5.2f} | ogni={m['recall_token_ogni_span@2K'][0]:5.2f} | "
        f"4K={m['recall_token_primo@4K'][0]:5.2f} | 12K={m['recall_token_primo@12K'][0]:5.2f} | "
        f"p128={m['pool128_token_primo'][0]:5.2f}{lat_str}{delta_str}",
        flush=True,
    )


def _save_ext(sorgente: str, sys_name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    d = OUT_DIR / sorgente
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sys_name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (d / f"{sys_name}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_stage1_all(
    sources: tuple[str, ...], skip_done: bool = True, b1_only: bool = False
) -> None:
    import ar
    from ar.search import colbert_long as CL
    from transformers import AutoTokenizer

    print("\n================ EXTERNAL BASELINE — PHASE 1: mLateOn EXACT GPU + B1 CPU PLAID ================", flush=True)
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )

    ml_enc = CL.ColBERTLongEncoder(MLATEON_REPO, device="cuda", local_files_only=True)
    q_enc_cpu_8t = CL.OnnxColBERTQueryEncoder(
        MLATEON_REPO, onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
    )
    q_enc_cpu_4t = CL.OnnxColBERTQueryEncoder(
        MLATEON_REPO, onnx_filename="model_int8.onnx", n_threads=4, local_files_only=True
    )

    for sorgente in sources:
        sdir = OUT_DIR / sorgente
        exact_done = (b1_only or skip_done) and (sdir / "mlateon_exact_gpu.json").is_file()
        b1_done = skip_done and (sdir / "B1_cpu_plaid2b.json").is_file() and (sdir / "b1_pools.jsonl").is_file()
        if exact_done and b1_done:
            _print_ext_summary(json.loads((sdir / "mlateon_exact_gpu.json").read_text("utf-8")))
            _print_ext_summary(json.loads((sdir / "B1_cpu_plaid2b.json").read_text("utf-8")))
            continue

        print(f"\n--- Loading external benchmark: {sorgente} ---", flush=True)
        corpus, items, est = _load_external_corpus(sorgente, qwen_tok)
        layouts = CL.load_doc_layouts(corpus, est)
        print(
            f"{sorgente}: {len(corpus.doc_ids)} docs ({corpus.n_token:,} Qwen tokens), {len(items)} questions",
            flush=True,
        )

        # Encode corpus once with locked mLateOn w4096+prefix
        q_gpu = ml_enc.encode_queries([it["question"] for it in items], batch_size=32)
        store = CL.TokenDocStore.encode_corpus(
            corpus,
            ml_enc,
            window_tokens=LOCKED_CFG["window_tokens"],
            margin_tokens=LOCKED_CFG["margin_tokens"],
            prefix_tokens=LOCKED_CFG["prefix_tokens"],
            layouts=layouts,
        )
        print(
            f"Encoded {sorgente}: {store.n_tokens_total:,} mLateOn tok ({store.n_tokens_valid:,} valid) "
            f"in {store.encode_seconds:.1f}s ({store.raw_bytes_fp16 / (1024**2):.1f} MB fp16)",
            flush=True,
        )

        # 1. Exact GPU Stage 1
        if not exact_done:
            idx = CL.MultiscaleTokenIndex(store, scales=LOCKED_CFG["scales"], device="cuda")
            recs_ex: list[dict[str, Any]] = []
            lats_ex: list[float] = []
            for i, item in enumerate(items):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wins = idx.search(
                    q_gpu[i],
                    lp=item["lp"],
                    lam=LOCKED_CFG["lam"],
                    scales=LOCKED_CFG["scales"],
                    mode=LOCKED_CFG["mode"],
                    n_out=160,
                    layouts=layouts,
                    attach_table_headers=True,
                )
                torch.cuda.synchronize()
                lats_ex.append((time.perf_counter() - t0) * 1000.0)
                recs_ex.append(
                    {
                        "qid": item["qid"],
                        "doc_id": item["doc_id"],
                        **_eval_windows_external(wins, corpus, item),
                    }
                )
                if (i + 1) % 1000 == 0:
                    print(f"  [{sorgente} exact] {i + 1}/{len(items)}", flush=True)
            warm = min(10, max(0, len(lats_ex) - 1))
            meta_ex = {
                **LOCKED_CFG,
                "n_docs_corpus": len(corpus.doc_ids),
                "n_tokens_qwen": int(corpus.n_token),
                "n_tokens_enc": store.n_tokens_total,
                "n_tokens_valid": store.n_tokens_valid,
                "encode_s": round(store.encode_seconds, 2),
                "raw_mb_fp16": round(store.raw_bytes_fp16 / (1024**2), 2),
                "p50_ms": round(float(np.percentile(lats_ex[warm:], 50)), 2),
                "p95_ms": round(float(np.percentile(lats_ex[warm:], 95)), 2),
            }
            s_ex = _summarize_external(sorgente, "mlateon_exact_gpu", recs_ex, meta_ex)
            _save_ext(sorgente, "mlateon_exact_gpu", s_ex, recs_ex)
            _print_ext_summary(s_ex)
            del idx
            gc.collect()
            torch.cuda.empty_cache()

        # 2. Profile B1 (100% CPU serving: FastPlaid 2-bit btok=192 + Stage 1.5 sliding + ONNX INT8 qenc)
        if not b1_done:
            tmp_plaid = tempfile.mkdtemp(prefix=f"ar_ext_{sorgente}_")
            plaid = None
            try:
                plaid = CL.PlaidChunkFreeIndex.build(
                    store,
                    tmp_plaid,
                    bucket_tokens=LOCKED_CFG["plaid_bucket_tokens"],
                    nbits=LOCKED_CFG["plaid_nbits"],
                    kmeans_niters=4,
                    build_device="cuda",
                    query_device="cpu",
                    low_memory=False,
                )
                srv_mb = round(plaid.serving_disk_bytes() / (1024 * 1024), 2)
                bpt = round(plaid.serving_disk_bytes() / max(1, store.n_tokens_valid), 2)
                print(
                    f"Built {sorgente} FastPlaid 2b: {plaid.build_seconds:.1f}s | {len(plaid.bucket_spans)} buckets | "
                    f"serving={srv_mb} MB ({bpt} B/tok)",
                    flush=True,
                )

                # Measure 4-thread E2E CPU latency on first min(100, N) queries
                n_t4 = min(100, len(items))
                torch.set_num_threads(4)
                t4_e2e = []
                for i in range(n_t4):
                    t0 = time.perf_counter()
                    qv4 = q_enc_cpu_4t.encode_query(items[i]["question"])
                    _ = plaid.search(
                        qv4,
                        lp=items[i]["lp"],
                        lam=LOCKED_CFG["lam"],
                        multiscale=True,
                        refine_sliding=True,
                        refine_buckets=LOCKED_CFG["plaid_refine_buckets"],
                        expand_margin=LOCKED_CFG["plaid_expand_margin"],
                        n_full_scores=LOCKED_CFG["plaid_n_full_scores"],
                        prior_probe_docs=LOCKED_CFG["plaid_prior_probe_docs"],
                        prior_probe_k=LOCKED_CFG["plaid_prior_probe_k"],
                        layouts=layouts,
                        attach_table_headers=True,
                    )
                    t4_e2e.append((time.perf_counter() - t0) * 1000.0)
                w4 = min(10, max(0, len(t4_e2e) - 1))
                cpu4_p50 = round(float(np.percentile(t4_e2e[w4:], 50)), 2)
                cpu4_p95 = round(float(np.percentile(t4_e2e[w4:], 95)), 2)

                # Full benchmark evaluation on 8 threads + save clean Stage 1 pools for B3
                torch.set_num_threads(8)
                recs_b1: list[dict[str, Any]] = []
                lats_8t: list[float] = []
                sdir.mkdir(parents=True, exist_ok=True)
                with (sdir / "b1_pools.jsonl").open("w", encoding="utf-8") as fp_pool:
                    for i, item in enumerate(items):
                        t0 = time.perf_counter()
                        qv = q_enc_cpu_8t.encode_query(item["question"])
                        wins_raw = plaid.search(
                            qv,
                            lp=item["lp"],
                            lam=LOCKED_CFG["lam"],
                            multiscale=True,
                            refine_sliding=True,
                            refine_buckets=LOCKED_CFG["plaid_refine_buckets"],
                            expand_margin=LOCKED_CFG["plaid_expand_margin"],
                            n_full_scores=LOCKED_CFG["plaid_n_full_scores"],
                            prior_probe_docs=LOCKED_CFG["plaid_prior_probe_docs"],
                            prior_probe_k=LOCKED_CFG["plaid_prior_probe_k"],
                            layouts=layouts,
                            attach_table_headers=False,
                        )
                        wins_b1 = CL._attach_table_headers(wins_raw, corpus, layouts)
                        lats_8t.append((time.perf_counter() - t0) * 1000.0)
                        fp_pool.write(
                            json.dumps({"qid": item["qid"], "wins": [list(w) for w in wins_raw]}) + "\n"
                        )
                        recs_b1.append(
                            {
                                "qid": item["qid"],
                                "doc_id": item["doc_id"],
                                **_eval_windows_external(wins_b1, corpus, item),
                            }
                        )
                        if (i + 1) % 500 == 0:
                            print(f"  [{sorgente} B1 CPU] {i + 1}/{len(items)}", flush=True)
                w8 = min(10, max(0, len(lats_8t) - 1))
                meta_b1 = {
                    **LOCKED_CFG,
                    "n_docs_corpus": len(corpus.doc_ids),
                    "n_tokens_qwen": int(corpus.n_token),
                    "n_tokens_valid": store.n_tokens_valid,
                    "encode_s": round(store.encode_seconds, 2),
                    "plaid_build_s": round(plaid.build_seconds, 2),
                    "n_buckets": len(plaid.bucket_spans),
                    "serving_disk_mb": srv_mb,
                    "bytes_per_valid_tok": bpt,
                    "p50_ms": round(float(np.percentile(lats_8t[w8:], 50)), 2),
                    "p95_ms": round(float(np.percentile(lats_8t[w8:], 95)), 2),
                    "cpu_4t_p50_ms": cpu4_p50,
                    "cpu_4t_p95_ms": cpu4_p95,
                    "cpu_8t_p50_ms": round(float(np.percentile(lats_8t[w8:], 50)), 2),
                    "cpu_8t_p95_ms": round(float(np.percentile(lats_8t[w8:], 95)), 2),
                }
                s_b1 = _summarize_external(sorgente, "B1_cpu_plaid2b", recs_b1, meta_b1)
                _save_ext(sorgente, "B1_cpu_plaid2b", s_b1, recs_b1)
                _print_ext_summary(s_b1)
            finally:
                if plaid is not None:
                    plaid.close()
                    del plaid
                gc.collect()
                shutil.rmtree(tmp_plaid, ignore_errors=True)

        del store, q_gpu, corpus, items, layouts
        gc.collect()
        torch.cuda.empty_cache()

    del ml_enc, q_enc_cpu_8t, q_enc_cpu_4t
    gc.collect()
    torch.cuda.empty_cache()


def run_b3_all(sources: tuple[str, ...], skip_done: bool = True) -> None:
    import ar
    from ar.search import colbert_long as CL
    from transformers import AutoTokenizer

    print("\n================ EXTERNAL BASELINE — PHASE 2: B3 GPU QWEN3-RERANKER (SHARED PLAID POOL) ================", flush=True)
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    rr_gpu = CL.QwenPrefixCachedRerankerGPU(
        device="cuda",
        batch_size=LOCKED_CFG["b3_batch_size"],
        max_batch_tokens=LOCKED_CFG["b3_max_batch_tokens"],
        max_doc_tokens=LOCKED_CFG["b3_max_doc_tokens"],
        use_cascade=LOCKED_CFG["b3_use_cascade"],
        local_files_only=True,
    )

    for sorgente in sources:
        sdir = OUT_DIR / sorgente
        if skip_done and (sdir / "B3_gpu_plaid_k64.json").is_file():
            _print_ext_summary(json.loads((sdir / "B3_gpu_plaid_k64.json").read_text("utf-8")))
            continue

        pool_path = sdir / "b1_pools.jsonl"
        assert pool_path.is_file(), f"Run --phase stage1 first for {sorgente} (missing {pool_path})"

        corpus, items, est = _load_external_corpus(sorgente, qwen_tok)
        layouts = CL.load_doc_layouts(corpus, est)
        pools: dict[str, list[tuple[int, int, int]]] = {}
        with pool_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pools[r["qid"]] = [tuple(w) for w in r["wins"]]

        # Resumable per-question cache inside B3 in case of interruption on CUAD (4,034 q)
        cache_path = sdir / "B3_gpu_plaid_k64.partial.jsonl"
        done_map: dict[str, dict[str, Any]] = {}
        if cache_path.is_file():
            with cache_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done_map[r["qid"]] = r
        print(
            f"\n--- Running B3 on {sorgente}: {len(items)} questions (resuming from {len(done_map)}) ---",
            flush=True,
        )

        lats: list[float] = []
        t_wall = time.perf_counter()
        with cache_path.open("a", encoding="utf-8") as fp_part:
            for i, item in enumerate(items):
                qid = item["qid"]
                if qid in done_map:
                    continue
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                s_fn = rr_gpu.score_logits if LOCKED_CFG.get("b3_prior_weight", 0.0) > 0.0 else rr_gpu.score
                wins = CL.rerank_candidates(
                    item["question"],
                    pools[qid],
                    corpus,
                    s_fn,
                    top_k=LOCKED_CFG["b3_top_k"],
                    layouts=layouts,
                    enrich_context=True,
                    include_doc_title=bool(LOCKED_CFG.get("b3_doc_title", False)),
                    lp=item["lp"] if LOCKED_CFG.get("b3_prior_weight", 0.0) > 0.0 else None,
                    prior_weight=float(LOCKED_CFG.get("b3_prior_weight", 0.0)),
                    attach_table_headers=True,
                )
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                lats.append(ms)
                rec = {
                    "qid": qid,
                    "doc_id": item["doc_id"],
                    "rerank_ms": round(ms, 2),
                    **_eval_windows_external(wins, corpus, item),
                }
                done_map[qid] = rec
                fp_part.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (i + 1) % 250 == 0 or (i + 1) == len(items):
                    fp_part.flush()
                    elapsed = time.perf_counter() - t_wall
                    print(f"  [{sorgente} B3] {i + 1}/{len(items)} ({elapsed:.0f}s)", flush=True)

        recs = [done_map[it["qid"]] for it in items]
        all_lats = [r.get("rerank_ms", 0.0) for r in recs]
        w = min(10, max(0, len(all_lats) - 1))
        meta_b3 = {
            **LOCKED_CFG,
            "stage1_pool": "B1_cpu_plaid2b",
            "p50_ms": round(float(np.percentile(all_lats[w:], 50)), 2),
            "p95_ms": round(float(np.percentile(all_lats[w:], 95)), 2),
        }
        s_b3 = _summarize_external(sorgente, "B3_gpu_plaid_k64", recs, meta_b3)
        _save_ext(sorgente, "B3_gpu_plaid_k64", s_b3, recs)
        _print_ext_summary(s_b3)
        if cache_path.is_file():
            cache_path.unlink()

        del corpus, items, layouts, pools
        gc.collect()

    del rr_gpu
    gc.collect()
    torch.cuda.empty_cache()


def write_summary(sources: tuple[str, ...]) -> None:
    agg: dict[str, Any] = {"locked_config": LOCKED_CFG, "benchmarks": {}}
    print("\n================ EXTERNAL BASELINE SUMMARY ================", flush=True)
    for s in sources:
        sdir = OUT_DIR / s
        b: dict[str, Any] = {}
        for sys_name in ("mlateon_exact_gpu", "B1_cpu_plaid2b", "B3_gpu_plaid_k64"):
            p = sdir / f"{sys_name}.json"
            if p.is_file():
                d = json.loads(p.read_text("utf-8"))
                b[sys_name] = d
                _print_ext_summary(d)
        agg["benchmarks"][s] = b
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "SUMMARY.json").write_text(
        json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {OUT_DIR / 'SUMMARY.json'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    global OUT_DIR, MLATEON_REPO
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("stage1", "b3", "all", "summary"), default="all")
    p.add_argument("--sources", nargs="*", default=list(SOURCES))
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--b1-only", action="store_true", help="Keep cached mlateon_exact_gpu and re-run B1 only")
    p.add_argument("--out-dir", type=Path, default=None, help="Override output directory")
    p.add_argument("--encoder-model", type=str, default=None, help="Override mLateOn encoder path (e.g. trained checkpoint)")
    p.add_argument("--b3-doc-title", action="store_true", help="Include [Document: title] in B3 reranker passage context")
    p.add_argument("--b3-prior-weight", type=float, default=0.0, help="Stage 1 log-prior fusion weight added to B3 logits")
    args = p.parse_args(argv)

    if args.out_dir is not None:
        OUT_DIR = Path(args.out_dir)
    if args.encoder_model is not None:
        MLATEON_REPO = str(args.encoder_model)
        LOCKED_CFG["encoder"] = MLATEON_REPO
    LOCKED_CFG["b3_doc_title"] = bool(args.b3_doc_title)
    LOCKED_CFG["b3_prior_weight"] = float(args.b3_prior_weight)

    sources = tuple(args.sources)
    if args.phase == "summary":
        write_summary(sources)
        return 0

    from sistema_finale import _priorita_processo
    from sonda6_comune import guardia_gpu

    prio = _priorita_processo()
    print(f"Process priority (read back): {prio}", flush=True)
    guardia_gpu("esterni_colbert")

    skip_done = not args.no_skip
    if args.phase in ("stage1", "all"):
        run_stage1_all(sources, skip_done=skip_done, b1_only=args.b1_only)
    if args.phase in ("b3", "all"):
        run_b3_all(sources, skip_done=skip_done)
    write_summary(sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
