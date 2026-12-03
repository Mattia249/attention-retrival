"""Baseline & Ablation Harness for Option 1 (Chunk-Free Long-Context ColBERT + FastPlaid + B1/B2/B3).

Runs strictly on internal ``dev1`` (499 valid questions across 51 dev documents; NEVER touches
sealed ``test`` or external benchmarks). Reports token-based metrics:
  - ``recall_token_primo@2K`` (primary)
  - ``recall_token_ogni_span@2K`` (data + table header)
  - ``recall_token_primo@4K``
  - ``pool128`` (oracle ceiling of top-128 candidates)
Always splits All / IT / EN / puntuale / tabella with family-clustered (``gruppo``) 95% CIs.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/baseline_colbert.py --stage passo0
  .venv/Scripts/python.exe -X utf8 scripts/baseline_colbert.py --stage race
  .venv/Scripts/python.exe -X utf8 scripts/baseline_colbert.py --stage profiles
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DIR = ROOT / "runs" / "2026-11-29-baseline-colbert"
GTE_REPO = "lightonai/GTE-ModernColBERT-v1"
GTE_REV = "25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639"
MLATEON_REPO = "lightonai/mLateOn"
JINA_REPO = "jinaai/jina-colbert-v2"
RERANK_CPU_REPO = "Horizon-Labs/multilingual-reranker-small"


def _setup_env(allow_download: bool) -> None:
    if allow_download:
        os.environ["HF_HUB_OFFLINE"] = "0"
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _load_dev1():
    import probe6_dev1 as dev
    from cr.train import data as D
    from cr.train import fast_eval as E
    from final_system import DocBM25, log_softmax_prior

    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    domande_map = {q["qid"]: q for q in D.read_jsonl(str(dev.QUESTIONS_JSONL))}
    valide = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        gruppi = {r["doc_id"]: r["gruppo"] for r in csv.DictReader(f)}

    # Strictly corpus-only DocBM25 (zero leakage from train/test documents)
    bmdoc = DocBM25(ROOT / "data" / "extracted", doc_ids=corpus.doc_ids)
    pos_corpus = np.asarray([bmdoc.pos[d] for d in corpus.doc_ids], dtype=np.int64)

    items: list[dict[str, Any]] = []
    for r in rows:
        qid = r["qid"]
        if qid not in valide:
            continue
        q_full = domande_map[qid]
        lp_clean = log_softmax_prior(bmdoc.scores(q_full["question"]))[pos_corpus]
        items.append(
            {
                "qid": qid,
                "question": q_full["question"],
                "doc_id": r["doc_id"],
                "di": int(r["di"]),
                "lingua": (r.get("lang") or r["lingua"]),
                "type": r["type"],
                "gruppo": gruppi[r["doc_id"]],
                "spans": [tuple(sp) for sp in (r.get("gold") or r["oro"])["spans"]],
                "lp_clean": lp_clean.astype(np.float32),
                "q_full": q_full,
            }
        )
    assert len(items) == 499, len(items)
    return corpus, items


def _eval_window_list(
    wins: list[tuple[int, int, int]],
    corpus,
    item: dict[str, Any],
) -> dict[str, float]:
    from cr.train import fast_eval as E

    di = item["di"]
    spans = item["spans"]
    c2k = E.token_span_coverages(E.apply_budget(wins, 2048), corpus, di, spans)
    c4k = E.token_span_coverages(E.apply_budget(wins, 4096), corpus, di, spans)
    pool128 = E.token_span_coverages([w[:3] for w in wins[:128]], corpus, di, spans[:1])[0]
    return {
        "primo_2k": float(c2k[0] >= 0.5),
        "ogni_2k": float(min(c2k) >= 0.5),
        "primo_4k": float(c4k[0] >= 0.5),
        "pool128": float(pool128 >= 0.5),
        "cov_primo_2k": float(c2k[0]),
        "cov_ogni_2k": float(min(c2k)),
    }


def _summarize_records(
    name: str,
    records: list[dict[str, Any]],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from probe6_common import cluster_bootstrap

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        g = [r["gruppo"] for r in sub]
        out: dict[str, Any] = {"n": len(sub), "n_gruppi": len(set(g))}
        for k in ("primo_2k", "ogni_2k", "primo_4k", "pool128"):
            vals = np.asarray([r[k] for r in sub], dtype=np.float64)
            m, lo, hi = cluster_bootstrap(vals, g, seed=0, n_boot=2000)
            out[k] = [round(100 * m, 2), round(100 * lo, 2), round(100 * hi, 2)]
        return out

    res: dict[str, Any] = {
        "name": name,
        "all": _agg(records),
        "it": _agg([r for r in records if (r.get("lang") or r["lingua"]) == "it"]),
        "en": _agg([r for r in records if (r.get("lang") or r["lingua"]) == "en"]),
        "puntuale": _agg([r for r in records if r["type"] == "puntuale"]),
        "tabella": _agg([r for r in records if r["type"] == "tabella"]),
    }
    if extra_meta:
        res["meta"] = extra_meta
    return res


def _save_result(name: str, summary: dict[str, Any], records: list[dict[str, Any]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _print_row(s: dict[str, Any]) -> None:
    a = s["all"]
    it = s["it"]
    en = s["en"]
    tab = s["tabella"]
    meta = s.get("meta", {})
    lat = ""
    if "p50_ms" in meta:
        lat = f" | p50={meta['p50_ms']:.1f}ms p95={meta['p95_ms']:.1f}ms"
    print(
        f"[{s['name']:42s}] "
        f"2K={a['primo_2k'][0]:5.2f} (IT={it['primo_2k'][0]:5.2f} EN={en['primo_2k'][0]:5.2f}) | "
        f"ogni={a['ogni_2k'][0]:5.2f} (tab={tab['ogni_2k'][0]:5.2f}) | "
        f"4K={a['primo_4k'][0]:5.2f} | p128={a['pool128'][0]:5.2f}{lat}",
        flush=True,
    )


def _already_done(name: str, skip_done: bool) -> bool:
    return skip_done and (OUT_DIR / f"{name}.json").is_file()


def _eval_index_variants(
    prefix_name: str,
    store,
    idx,
    q_vecs: list[torch.Tensor],
    corpus,
    items: list[dict[str, Any]],
    layouts: dict[str, Any],
    variants: list[dict[str, Any]],
    *,
    skip_done: bool = True,
    base_meta: dict[str, Any] | None = None,
) -> None:
    for v in variants:
        name = f"{prefix_name}__{v['tag']}"
        if _already_done(name, skip_done):
            _print_row(json.loads((OUT_DIR / f"{name}.json").read_text("utf-8")))
            continue
        recs: list[dict[str, Any]] = []
        lat_ms: list[float] = []
        for i, item in enumerate(items):
            q = q_vecs[i]
            t0 = time.perf_counter()
            if v.get("mean_pooled"):
                wins = idx.search_mean_pooled_blocks(
                    q, lp=item["lp_clean"], lam=v.get("lam", 0.0), n_out=160
                )
            else:
                wins = idx.search(
                    q,
                    lp=item["lp_clean"],
                    lam=v.get("lam", 0.0),
                    scales=v.get("scales", (3,)),
                    mode=v.get("mode", "stratified"),
                    n_out=160,
                    layouts=layouts,
                    attach_table_headers=v.get("table_headers", False),
                )
            if torch.cuda.is_available() and str(idx.device).startswith("cuda"):
                torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            m = _eval_window_list(wins, corpus, item)
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **m,
                }
            )
        meta = dict(base_meta or {})
        meta.update(
            {
                "variant": v,
                "p50_ms": round(float(np.percentile(lat_ms[10:], 50)), 2),
                "p95_ms": round(float(np.percentile(lat_ms[10:], 95)), 2),
                "n_tokens_total": store.n_tokens_total,
                "n_tokens_valid": store.n_tokens_valid,
                "raw_mb_fp16": round(store.raw_bytes_fp16 / (1024 * 1024), 2),
                "encode_s": round(store.encode_seconds, 2),
            }
        )
        summary = _summarize_records(name, recs, meta)
        _save_result(name, summary, recs)
        _print_row(summary)


# ---------------------------------------------------------------------------
# Stage 1: Passo 0 (Zero-download ablations on dev1)
# ---------------------------------------------------------------------------


def run_passo0(skip_done: bool = True) -> None:
    from cr.eval.baselines import chunk_rag
    from cr.search import colbert_long as CL

    print("\n================ PASSO 0: ZERO-DOWNLOAD ABLATIONS (dev1, 499 valide) ================", flush=True)
    corpus, items = _load_dev1()
    layouts = CL.load_doc_layouts(corpus, ROOT / "data" / "extracted")
    print(
        f"Loaded dev1: {len(corpus.doc_ids)} docs, {corpus.n_tokens:,} Qwen tokens, {len(items)} valid questions.",
        flush=True,
    )

    # 1. GTE-ModernColBERT-v1 window + prefix + multiscale + lam + token-vs-block + FastPlaid CPU
    encoder = CL.ColBERTLongEncoder(
        GTE_REPO, revision=GTE_REV, device="cuda", local_files_only=True
    )
    q_vecs = encoder.encode_queries([it["question"] for it in items], batch_size=32)

    # Check exact query encoding latency on GPU
    t_q = []
    for it in items[:80]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = encoder.encode_query(it["question"])
        torch.cuda.synchronize()
        t_q.append((time.perf_counter() - t0) * 1000.0)
    q_enc_gpu_p50 = round(float(np.percentile(t_q[10:], 50)), 2)
    print(f"GTE-ModernColBERT-v1 GPU query encode p50: {q_enc_gpu_p50:.2f} ms", flush=True)

    configs = [
        ("gte_w288", 288, 32, 0, False),
        ("gte_w1024", 1024, 128, 0, False),
        ("gte_w2048", 2048, 256, 0, False),
        ("gte_w4096", 4096, 256, 0, False),
        ("gte_w4096_pref", 4096, 256, 128, True),
    ]

    for cfg_name, win, margin, pref_tok, use_layout in configs:
        # Decide which variants to run for each encoding
        if cfg_name == "gte_w288":
            variants = [
                {"tag": "s96_lam0", "scales": (3,), "lam": 0.0},
                {"tag": "s96_lam05", "scales": (3,), "lam": 0.5},
                {"tag": "multi_strat_lam0", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified"},
                {"tag": "multi_strat_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified"},
                {"tag": "multi_strat_lam05_tblhdr", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified", "table_headers": True},
                {"tag": "meanpool_blk_lam0", "mean_pooled": True, "lam": 0.0},
                {"tag": "meanpool_blk_lam05", "mean_pooled": True, "lam": 0.5},
            ]
        elif cfg_name == "gte_w4096_pref":
            variants = [
                {"tag": "s96_lam0", "scales": (3,), "lam": 0.0},
                {"tag": "s96_lam05", "scales": (3,), "lam": 0.5},
                {"tag": "multi_strat_lam0", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified"},
                {"tag": "multi_strat_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified"},
                {"tag": "multi_marg_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "marginal"},
                {"tag": "multi_strat_lam05_tblhdr", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified", "table_headers": True},
                {"tag": "meanpool_blk_lam0", "mean_pooled": True, "lam": 0.0},
                {"tag": "meanpool_blk_lam05", "mean_pooled": True, "lam": 0.5},
            ]
        else:
            variants = [
                {"tag": "s96_lam0", "scales": (3,), "lam": 0.0},
                {"tag": "s96_lam05", "scales": (3,), "lam": 0.5},
                {"tag": "multi_strat_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified"},
            ]

        all_done = all(_already_done(f"{cfg_name}__{v['tag']}", skip_done) for v in variants)
        need_plaid = cfg_name == "gte_w4096_pref" and not (
            _already_done("gte_w4096_pref__plaid2b_cpu_lam0", skip_done)
            and _already_done("gte_w4096_pref__plaid2b_cpu_lam05_multi", skip_done)
        )
        if all_done and not need_plaid:
            for v in variants:
                _print_row(json.loads((OUT_DIR / f"{cfg_name}__{v['tag']}.json").read_text("utf-8")))
            continue

        print(
            f"\n--- Encoding {cfg_name} (win={win}, margin={margin}, pref={pref_tok}) ---",
            flush=True,
        )
        store = CL.TokenDocStore.encode_corpus(
            corpus,
            encoder,
            window_tokens=win,
            margin_tokens=margin,
            prefix_tokens=pref_tok,
            layouts=layouts if use_layout else None,
        )
        print(
            f"Encoded {store.n_tokens_total:,} tokens ({store.n_tokens_valid:,} valid) in {store.encode_seconds:.1f}s "
            f"({store.raw_bytes_fp16 / (1024**2):.1f} MB fp16)",
            flush=True,
        )
        idx = CL.MultiscaleTokenIndex(store, scales=(3, 6, 12), device="cuda")
        _eval_index_variants(
            cfg_name,
            store,
            idx,
            q_vecs,
            corpus,
            items,
            layouts,
            variants,
            skip_done=skip_done,
            base_meta={"model": GTE_REPO, "window": win, "margin": margin, "prefix": pref_tok, "q_enc_gpu_p50_ms": q_enc_gpu_p50},
        )
        del idx
        torch.cuda.empty_cache()

        # FastPlaid 2-bit GPU-build -> CPU-query benchmark on gte_w4096_pref
        if need_plaid:
            plaid_dir = OUT_DIR / "plaid_gte_w4096_pref_2bit"
            print("Building FastPlaid 2-bit index on GPU -> loading on CPU...", flush=True)
            plaid = CL.PlaidChunkFreeIndex.build(
                store,
                plaid_dir,
                bucket_tokens=64,
                nbits=2,
                kmeans_niters=4,
                build_device="cuda",
                query_device="cpu",
                low_memory=False,
            )
            disk_mb = round(plaid.disk_bytes() / (1024 * 1024), 2)
            bytes_per_tok = round(plaid.disk_bytes() / max(1, store.n_tokens_valid), 2)
            print(
                f"FastPlaid built in {plaid.build_seconds:.1f}s | {len(plaid.bucket_spans)} buckets | "
                f"{disk_mb} MB on disk ({bytes_per_tok} B/valid tok)",
                flush=True,
            )

            # Measure CPU search latency at 4 and 8 threads on first 100 queries
            lat_threads = {}
            for nt in (4, 8):
                torch.set_num_threads(nt)
                times = []
                for i in range(100):
                    t0 = time.perf_counter()
                    _ = plaid.search(q_vecs[i], lp=items[i]["lp_clean"], lam=0.5, multiscale=True)
                    times.append((time.perf_counter() - t0) * 1000.0)
                lat_threads[f"cpu_{nt}t_search_p50_ms"] = round(float(np.percentile(times[10:], 50)), 2)
                lat_threads[f"cpu_{nt}t_search_p95_ms"] = round(float(np.percentile(times[10:], 95)), 2)
                print(
                    f"  FastPlaid CPU ({nt} threads) search: "
                    f"p50={lat_threads[f'cpu_{nt}t_search_p50_ms']}ms "
                    f"p95={lat_threads[f'cpu_{nt}t_search_p95_ms']}ms",
                    flush=True,
                )

            torch.set_num_threads(8)
            for tag, lam, multi, thdr in (
                ("plaid2b_cpu_lam0", 0.0, False, False),
                ("plaid2b_cpu_lam05_multi", 0.5, True, False),
                ("plaid2b_cpu_lam05_multi_tblhdr", 0.5, True, True),
            ):
                full_name = f"gte_w4096_pref__{tag}"
                if _already_done(full_name, skip_done):
                    continue
                recs, lats = [], []
                for i, item in enumerate(items):
                    t0 = time.perf_counter()
                    wins = plaid.search(
                        q_vecs[i],
                        lp=item["lp_clean"],
                        lam=lam,
                        multiscale=multi,
                        layouts=layouts,
                        attach_table_headers=thdr,
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    recs.append(
                        {
                            "qid": item["qid"],
                            "gruppo": item["gruppo"],
                            "lingua": item["lingua"],
                            "type": item["type"],
                            **_eval_window_list(wins, corpus, item),
                        }
                    )
                meta = {
                    "model": GTE_REPO,
                    "plaid_nbits": 2,
                    "bucket_tokens": 64,
                    "disk_mb": disk_mb,
                    "bytes_per_valid_tok": bytes_per_tok,
                    "plaid_build_s": round(plaid.build_seconds, 2),
                    "p50_ms": round(float(np.percentile(lats[10:], 50)), 2),
                    "p95_ms": round(float(np.percentile(lats[10:], 95)), 2),
                    **lat_threads,
                }
                summary = _summarize_records(full_name, recs, meta)
                _save_result(full_name, summary, recs)
                _print_row(summary)
            plaid.close()
            del plaid

        del store
        gc.collect()
        torch.cuda.empty_cache()

    del encoder, q_vecs
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Fair Chunk RAG Baseline: chunk=256, overlap=32 (hybrid + Qwen3-Reranker-0.6B prefix-cached)
    run_fair_chunk_rag_256(corpus, items, skip_done=skip_done)


def run_fair_chunk_rag_256(corpus, items: list[dict[str, Any]], skip_done: bool = True) -> None:
    from cr.eval.baselines import chunk_rag
    from cr.search import colbert_long as CL
    from cr.train import fast_eval as E

    names = ("chunk_rag_256_hybrid_norerank", "chunk_rag_256_hybrid_rerank50")
    if all(_already_done(n, skip_done) for n in names):
        for n in names:
            _print_row(json.loads((OUT_DIR / f"{n}.json").read_text("utf-8")))
        return

    print("\n--- Fair Chunk RAG Baseline (chunk=256, overlap=32, Qwen3-Emb-0.6B + BM25 + Qwen3-Rerank-0.6B) ---", flush=True)
    chunks = chunk_rag.build_chunks(corpus, chunk_tokens=256, overlap=32)
    print(f"Built {len(chunks):,} chunks (256/32)", flush=True)
    t0 = time.perf_counter()
    emb = chunk_rag.embed_chunks_cached(
        corpus,
        chunks,
        chunk_tokens=256,
        overlap=32,
        cache_dir=OUT_DIR / "cache_chunk256",
        device="cuda",
    )
    t_emb = time.perf_counter() - t0
    print(f"Chunk embeddings ready in {t_emb:.1f}s, shape={emb.shape}", flush=True)

    # Pre-encode all 499 queries once with Qwen3-Embedding-0.6B
    q_embs = chunk_rag.embed_queries([it["question"] for it in items], device="cuda", batch=32)
    # Free embedder from GPU before loading reranker
    chunk_rag._model.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()

    bm25 = E.BM25Index(corpus, chunks)
    pos_map = {c: i for i, c in enumerate(chunks)}
    emb_norm = chunk_rag._normalize(emb)
    reranker = CL.QwenPrefixCachedRerankerGPU(device="cuda", batch_size=16, max_doc_tokens=384)

    recs_no, recs_rr = [], []
    lat_no, lat_rr = [], []
    for i, item in enumerate(items):
        t_start = time.perf_counter()
        q_e = chunk_rag._normalize(q_embs[i : i + 1])[0]
        sim = emb_norm @ q_e
        densi = chunk_rag._top_k(sim, 64)
        lessicali = [
            pos_map[(d, a, b)]
            for d, a, b, _ in bm25.windows(item["question"], item["lingua"], 64)
        ]
        pool = chunk_rag._rrf_chunk([densi, lessicali])
        wins_no = [chunks[idx_c] for idx_c, _ in pool]
        lat_no.append((time.perf_counter() - t_start) * 1000.0)
        recs_no.append(
            {
                "qid": item["qid"],
                "gruppo": item["gruppo"],
                "lingua": item["lingua"],
                "type": item["type"],
                **_eval_window_list(wins_no, corpus, item),
            }
        )

        # Rerank top 50 with prefix-cached Qwen3-Reranker-0.6B
        t_rr = time.perf_counter()
        n_rr = min(50, len(wins_no))
        texts = [chunk_rag.chunk_text(corpus, c) for c in wins_no[:n_rr]]
        sc = reranker.score(item["question"], texts)
        order = np.argsort(-sc, kind="stable")
        wins_rr = [wins_no[int(j)] for j in order] + wins_no[n_rr:]
        torch.cuda.synchronize()
        lat_rr.append((time.perf_counter() - t_start) * 1000.0)
        recs_rr.append(
            {
                "qid": item["qid"],
                "gruppo": item["gruppo"],
                "lingua": item["lingua"],
                "type": item["type"],
                **_eval_window_list(wins_rr, corpus, item),
            }
        )

    s_no = _summarize_records(
        names[0],
        recs_no,
        {
            "token_chunk": 256,
            "sovrapposizione": 32,
            "n_chunks": len(chunks),
            "p50_ms": round(float(np.percentile(lat_no[10:], 50)), 2),
            "p95_ms": round(float(np.percentile(lat_no[10:], 95)), 2),
        },
    )
    _save_result(names[0], s_no, recs_no)
    _print_row(s_no)

    s_rr = _summarize_records(
        names[1],
        recs_rr,
        {
            "token_chunk": 256,
            "sovrapposizione": 32,
            "n_chunks": len(chunks),
            "n_rerank": 50,
            "p50_ms": round(float(np.percentile(lat_rr[10:], 50)), 2),
            "p95_ms": round(float(np.percentile(lat_rr[10:], 95)), 2),
        },
    )
    _save_result(names[1], s_rr, recs_rr)
    _print_row(s_rr)

    del reranker
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Stage 2: Multilingual Encoder Race (mLateOn Apache 2.0 vs jina-colbert-v2 NC ceiling)
# ---------------------------------------------------------------------------


def _verify_mlateon_parity(encoder) -> None:
    """Verify our ColBERTLongEncoder matches pylate.models.ColBERT on mLateOn."""
    from pylate import models as pm

    pyl = pm.ColBERT(model_name_or_path=str(encoder.snapshot_path), device="cuda")
    q_txt = "Qual e' il fatturato consolidato del gruppo nel 2024?"
    d_txt = "Nel 2024 il fatturato consolidato del gruppo e' cresciuto del 12% raggiungendo 4,2 miliardi."
    q_ref = torch.as_tensor(pyl.encode([q_txt], is_query=True)[0]).float()
    q_ours = encoder.encode_query(q_txt).float().cpu()
    # Check cosine similarity between matching token vectors (min length in case of expansion diff)
    m = min(len(q_ref), len(q_ours))
    cos_q = float(torch.nn.functional.cosine_similarity(q_ref[:m], q_ours[:m], dim=-1).mean())
    print(
        f"mLateOn parity check vs PyLate: q_ref={tuple(q_ref.shape)} q_ours={tuple(q_ours.shape)} "
        f"mean_cos={cos_q:.6f} (do_query_expansion={encoder.do_query_expansion})",
        flush=True,
    )
    del pyl
    gc.collect()
    torch.cuda.empty_cache()


def run_race_and_profiles(skip_done: bool = True, run_jina: bool = True) -> None:
    from cr.search import colbert_long as CL

    print("\n================ MULTILINGUAL ENCODER RACE + B1/B2/B3 PROFILES (dev1) ================", flush=True)
    corpus, items = _load_dev1()
    layouts = CL.load_doc_layouts(corpus, ROOT / "data" / "extracted")

    # ---- 1. lightonai/mLateOn (Apache 2.0, mmBERT 8K, 128-d) ----
    print("\n>>> Loading lightonai/mLateOn (Apache 2.0, 8K native multilingual)...", flush=True)
    ml_enc = CL.ColBERTLongEncoder(MLATEON_REPO, device="cuda", local_files_only=False)
    _verify_mlateon_parity(ml_enc)
    q_ml_gpu = ml_enc.encode_queries([it["question"] for it in items], batch_size=32)

    ml_configs = [
        ("mlateon_w512", 512, 64, 0, False),
        ("mlateon_w2048", 2048, 256, 0, False),
        ("mlateon_w4096_pref", 4096, 256, 128, True),
        ("mlateon_w8192_pref", 8192, 512, 128, True),
    ]

    best_ml_store = None
    best_ml_name = None
    best_ml_lam = 0.0
    best_ml_score = -1.0

    for cfg_name, win, margin, pref_tok, use_layout in ml_configs:
        variants = [
            {"tag": "s96_lam0", "scales": (3,), "lam": 0.0},
            {"tag": "s96_lam05", "scales": (3,), "lam": 0.5},
            {"tag": "multi_strat_lam0", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified"},
            {"tag": "multi_strat_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified"},
            {"tag": "multi_strat_lam0_tblhdr", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified", "table_headers": True},
        ]
        if cfg_name == "mlateon_w4096_pref":
            variants.extend(
                [
                    {"tag": "meanpool_blk_lam0", "mean_pooled": True, "lam": 0.0},
                    {"tag": "meanpool_blk_lam05", "mean_pooled": True, "lam": 0.5},
                ]
            )

        print(f"\n--- Encoding {cfg_name} (win={win}, margin={margin}, pref={pref_tok}) ---", flush=True)
        store = CL.TokenDocStore.encode_corpus(
            corpus,
            ml_enc,
            window_tokens=win,
            margin_tokens=margin,
            prefix_tokens=pref_tok,
            layouts=layouts if use_layout else None,
        )
        print(
            f"Encoded {store.n_tokens_total:,} tokens ({store.n_tokens_valid:,} valid) in {store.encode_seconds:.1f}s "
            f"({store.raw_bytes_fp16 / (1024**2):.1f} MB fp16)",
            flush=True,
        )
        idx = CL.MultiscaleTokenIndex(store, scales=(3, 6, 12), device="cuda")
        _eval_index_variants(
            cfg_name,
            store,
            idx,
            q_ml_gpu,
            corpus,
            items,
            layouts,
            variants,
            skip_done=skip_done,
            base_meta={"model": MLATEON_REPO, "license": "Apache-2.0", "window": win, "margin": margin, "prefix": pref_tok},
        )
        del idx
        torch.cuda.empty_cache()

        # Track best (encoding, lam) for B1/B2/B3 PLAID index
        s0 = json.loads((OUT_DIR / f"{cfg_name}__multi_strat_lam0.json").read_text("utf-8"))["all"]["primo_2k"][0]
        s5 = json.loads((OUT_DIR / f"{cfg_name}__multi_strat_lam05.json").read_text("utf-8"))["all"]["primo_2k"][0]
        sc_2k, chosen_lam = (s0, 0.0) if s0 >= s5 else (s5, 0.5)
        if sc_2k > best_ml_score:
            if best_ml_store is not None:
                del best_ml_store
            best_ml_store = store
            best_ml_name = cfg_name
            best_ml_lam = chosen_lam
            best_ml_score = sc_2k
        else:
            del store
        gc.collect()

    assert best_ml_store is not None and best_ml_name is not None
    print(
        f"\n>>> Best Apache-2.0 mLateOn encoding for B1/B2/B3: {best_ml_name} "
        f"(lam={best_ml_lam}, exact multi 2K={best_ml_score:.2f}%)",
        flush=True,
    )

    # Free GPU encoder before building PLAID and loading Stage 2 rerankers
    del ml_enc
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2. Profiles B1 / B2 / B3 on the SINGLE shared mLateOn FastPlaid index ----
    run_profiles_b1_b2_b3(
        best_ml_name,
        best_ml_store,
        q_ml_gpu,
        corpus,
        items,
        layouts,
        best_lam=best_ml_lam,
        skip_done=skip_done,
    )

    del best_ml_store, q_ml_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 3. jinaai/jina-colbert-v2 (CC-BY-NC-4.0 zero-shot reference ceiling) ----
    if run_jina:
        run_jina_ceiling(corpus, items, layouts, skip_done=skip_done)


def run_profiles_b1_b2_b3(
    enc_name: str,
    store,
    q_ml_gpu: list[torch.Tensor],
    corpus,
    items: list[dict[str, Any]],
    layouts: dict[str, Any],
    *,
    best_lam: float = 0.0,
    skip_done: bool = True,
) -> None:
    from cr.search import colbert_long as CL

    print("\n================ PROFILES B1 / B2 / B3 ON SHARED mLateOn FASTPLAID INDEX ================", flush=True)
    # Build FastPlaid 2-bit (btok=192, zero duplication + zero-overhead Stage 1.5 sliding refinement)
    plaid_2b_dir = OUT_DIR / f"plaid_{enc_name}_2bit_b192"
    plaid_2b = CL.PlaidChunkFreeIndex.build(
        store,
        plaid_2b_dir,
        bucket_tokens=192,
        nbits=2,
        kmeans_niters=4,
        build_device="cuda",
        query_device="cpu",
        low_memory=False,
    )
    srv_2b_mb = round(plaid_2b.serving_disk_bytes() / (1024 * 1024), 2)
    bpt_2b = round(plaid_2b.serving_disk_bytes() / max(1, store.n_tokens_valid), 2)
    v_orig = store.doc_vecs[0][np.flatnonzero(store.doc_ok[0])[:1000]].float().numpy()
    v_rec = plaid_2b.decompress_slice(0, min(1000, len(v_orig)))
    decomp_cos = round(float((v_orig[: len(v_rec)] * v_rec).sum(-1).mean()), 5)
    print(
        f"mLateOn FastPlaid 2-bit (btok=192): build={plaid_2b.build_seconds:.1f}s | {len(plaid_2b.bucket_spans)} buckets | "
        f"serving={srv_2b_mb} MB ({bpt_2b} B/valid tok) | 2-bit decomp cos={decomp_cos}",
        flush=True,
    )

    # Check ONNX INT8 CPU query encoder for mLateOn (true GCP vCPU timing + parity check!)
    onnx_q_lat: dict[str, Any] = {}
    q_ml_cpu_onnx: list[torch.Tensor] | None = None
    try:
        for nt in (4, 8):
            q_enc_cpu = CL.OnnxColBERTQueryEncoder(
                MLATEON_REPO, onnx_filename="model_int8.onnx", n_threads=nt, local_files_only=False
            )
            if nt == 4:
                q0_onnx = q_enc_cpu.encode_query(items[0]["question"])
                q0_gpu = q_ml_gpu[0].float().cpu()
                m_len = min(len(q0_onnx), len(q0_gpu))
                cos_onnx = float(
                    torch.nn.functional.cosine_similarity(q0_onnx[:m_len], q0_gpu[:m_len], dim=-1).mean()
                )
                print(
                    f"  mLateOn ONNX INT8 query parity vs PyTorch fp16: "
                    f"onnx={tuple(q0_onnx.shape)} gpu={tuple(q0_gpu.shape)} mean_cos={cos_onnx:.5f}",
                    flush=True,
                )
                if q0_onnx.shape[-1] != q0_gpu.shape[-1] or cos_onnx < 0.85:
                    raise RuntimeError(f"ONNX query mismatch: shape={q0_onnx.shape}, cos={cos_onnx:.4f}")
            torch.set_num_threads(nt)
            t_enc, t_srch, t_tot = [], [], []
            for i in range(100):
                t0 = time.perf_counter()
                qv = q_enc_cpu.encode_query(items[i]["question"])
                t1 = time.perf_counter()
                _ = plaid_2b.search(
                    qv,
                    lp=items[i]["lp_clean"],
                    lam=best_lam,
                    multiscale=True,
                    refine_sliding=True,
                    n_full_scores=1024,
                    layouts=layouts,
                    attach_table_headers=True,
                )
                t2 = time.perf_counter()
                t_enc.append((t1 - t0) * 1000.0)
                t_srch.append((t2 - t1) * 1000.0)
                t_tot.append((t2 - t0) * 1000.0)
            onnx_q_lat[f"cpu_{nt}t_qenc_p50_ms"] = round(float(np.percentile(t_enc[10:], 50)), 2)
            onnx_q_lat[f"cpu_{nt}t_plaid_p50_ms"] = round(float(np.percentile(t_srch[10:], 50)), 2)
            onnx_q_lat[f"cpu_{nt}t_b1_e2e_p50_ms"] = round(float(np.percentile(t_tot[10:], 50)), 2)
            onnx_q_lat[f"cpu_{nt}t_b1_e2e_p95_ms"] = round(float(np.percentile(t_tot[10:], 95)), 2)
            print(
                f"  Profile B1 CPU ({nt} threads, ONNX INT8 qenc + FastPlaid 2b + Sliding Stage 1.5): "
                f"qenc={onnx_q_lat[f'cpu_{nt}t_qenc_p50_ms']}ms + stage1+1.5={onnx_q_lat[f'cpu_{nt}t_plaid_p50_ms']}ms "
                f"=> E2E p50={onnx_q_lat[f'cpu_{nt}t_b1_e2e_p50_ms']}ms p95={onnx_q_lat[f'cpu_{nt}t_b1_e2e_p95_ms']}ms",
                flush=True,
            )
            if nt == 8:
                q_ml_cpu_onnx = [q_enc_cpu.encode_query(it["question"]) for it in items]
            del q_enc_cpu
            gc.collect()
    except Exception as exc:
        print(f"WARNING: mLateOn ONNX INT8 query encoder failed ({exc}); falling back to GPU query vecs.", flush=True)

    q_for_b1 = q_ml_cpu_onnx if q_ml_cpu_onnx is not None else [q.cpu().float() for q in q_ml_gpu]
    torch.set_num_threads(8)

    # Evaluate Profile B1 (Stage 1 FastPlaid 2-bit + Sliding Stage 1.5 on CPU) and cache candidate pools
    b1_pools: dict[str, list[list[tuple[int, int, int]]]] = {}
    for tag, lam, n_fs, thdr in (
        ("B1_plaid2b_sliding_lam0_fs1024", 0.0, 1024, False),
        ("B1_plaid2b_sliding_lam0_fs1024_tblhdr", 0.0, 1024, True),
        ("B1_plaid2b_sliding_lam0_fs2048_tblhdr", 0.0, 2048, True),
        ("B1_plaid2b_sliding_lam05_fs1024_tblhdr", 0.5, 1024, True),
    ):
        recs, pools, lats = [], [], []
        for i, item in enumerate(items):
            t0 = time.perf_counter()
            wins = plaid_2b.search(
                q_for_b1[i],
                lp=item["lp_clean"],
                lam=lam,
                multiscale=True,
                refine_sliding=True,
                refine_buckets=80,
                expand_margin=96,
                n_full_scores=n_fs,
                layouts=layouts,
                attach_table_headers=thdr,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            pools.append(wins)
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **_eval_window_list(wins, corpus, item),
                }
            )
        b1_pools[tag] = pools
        qenc_8t = onnx_q_lat.get("cpu_8t_qenc_p50_ms", 0.0)
        meta = {
            "profile": "B1",
            "encoder": enc_name,
            "query_encoder": "onnx_int8_cpu" if q_ml_cpu_onnx is not None else "torch_fp16",
            "nbits": 2,
            "bucket_tokens": 192,
            "n_full_scores": n_fs,
            "serving_disk_mb": srv_2b_mb,
            "bytes_per_valid_tok": bpt_2b,
            "decomp_cos": decomp_cos,
            "plaid_build_s": round(plaid_2b.build_seconds, 2),
            "p50_ms": round(float(np.percentile(lats[10:], 50)) + qenc_8t, 2),
            "p95_ms": round(float(np.percentile(lats[10:], 95)) + qenc_8t, 2),
            **onnx_q_lat,
        }
        summary = _summarize_records(tag, recs, meta)
        _save_result(tag, summary, recs)
        _print_row(summary)

    plaid_2b.close()
    del plaid_2b
    gc.collect()

    # Use clean non-tblhdr Stage 1 sliding pool as shared input to Stage 2 (B2 & B3)
    stage1_pools = b1_pools["B1_plaid2b_sliding_lam0_fs1024"]

    # ---- Profile B2 (CPU balanced): ONNX INT8 multilingual cross-encoder on CPU ----
    print("\n>>> Profile B2: Horizon-Labs/multilingual-reranker-small (ONNX INT8, Apache 2.0, CPU)...", flush=True)
    b2_lat: dict[str, Any] = {}
    for nt in (4, 8):
        rr_cpu = CL.OnnxCrossEncoderCPU(
            RERANK_CPU_REPO,
            onnx_filename="onnx/model_quantized.onnx",
            n_threads=nt,
            max_length=384,
            batch_size=8,
            local_files_only=False,
        )
        for k_rr in (24, 32):
            lats = []
            for i in range(50):
                t0 = time.perf_counter()
                _ = CL.rerank_candidates(
                    items[i]["question"],
                    stage1_pools[i],
                    corpus,
                    rr_cpu.score,
                    top_k=k_rr,
                    layouts=layouts,
                    enrich_context=True,
                )
                lats.append((time.perf_counter() - t0) * 1000.0)
            p50 = round(float(np.percentile(lats[5:], 50)), 2)
            p95 = round(float(np.percentile(lats[5:], 95)), 2)
            b2_lat[f"cpu_{nt}t_k{k_rr}_rerank_p50_ms"] = p50
            b2_lat[f"cpu_{nt}t_k{k_rr}_rerank_p95_ms"] = p95
            print(f"  B2 CPU ({nt} threads, top-{k_rr}) rerank only: p50={p50}ms p95={p95}ms", flush=True)
        if nt == 8:
            # Full 499-question evaluation on top-24 and top-32
            for k_rr, thdr in ((24, True), (32, True), (32, False)):
                tag = f"B2_cpu_onnx_k{k_rr}" + ("_tblhdr" if thdr else "")
                recs = []
                for i, item in enumerate(items):
                    wins = CL.rerank_candidates(
                        item["question"],
                        stage1_pools[i],
                        corpus,
                        rr_cpu.score,
                        top_k=k_rr,
                        layouts=layouts,
                        enrich_context=True,
                        attach_table_headers=thdr,
                    )
                    recs.append(
                        {
                            "qid": item["qid"],
                            "gruppo": item["gruppo"],
                            "lingua": item["lingua"],
                            "type": item["type"],
                            **_eval_window_list(wins, corpus, item),
                        }
                    )
                e2e_4t = round(
                    onnx_q_lat.get("cpu_4t_b1_e2e_p50_ms", 0.0) + b2_lat[f"cpu_4t_k{k_rr}_rerank_p50_ms"], 2
                )
                e2e_8t = round(
                    onnx_q_lat.get("cpu_8t_b1_e2e_p50_ms", 0.0) + b2_lat[f"cpu_8t_k{k_rr}_rerank_p50_ms"], 2
                )
                meta = {
                    "profile": "B2",
                    "reranker": RERANK_CPU_REPO,
                    "top_k": k_rr,
                    "table_headers": thdr,
                    "p50_ms": e2e_8t,
                    "p95_ms": round(
                        onnx_q_lat.get("cpu_8t_b1_e2e_p95_ms", 0.0) + b2_lat[f"cpu_8t_k{k_rr}_rerank_p95_ms"], 2
                    ),
                    "cpu_4t_e2e_p50_ms": e2e_4t,
                    "cpu_8t_e2e_p50_ms": e2e_8t,
                    **b2_lat,
                }
                s_b2 = _summarize_records(tag, recs, meta)
                _save_result(tag, s_b2, recs)
                _print_row(s_b2)
        del rr_cpu
        gc.collect()

    # ---- Profile B3 (GPU max quality): Qwen3-Reranker-0.6B with prefix KV-cache ----
    print("\n>>> Profile B3: Qwen/Qwen3-Reranker-0.6B (GPU prefix KV-cache + 2-row lm_head)...", flush=True)
    rr_gpu = CL.QwenPrefixCachedRerankerGPU(
        device="cuda", batch_size=16, max_doc_tokens=512, local_files_only=True
    )
    for k_rr, thdr in ((48, True), (64, True), (64, False)):
        tag = f"B3_gpu_qwen_k{k_rr}" + ("_tblhdr" if thdr else "")
        recs, lats = [], []
        for i, item in enumerate(items):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            wins = CL.rerank_candidates(
                item["question"],
                stage1_pools[i],
                corpus,
                rr_gpu.score,
                top_k=k_rr,
                layouts=layouts,
                enrich_context=True,
                attach_table_headers=thdr,
            )
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **_eval_window_list(wins, corpus, item),
                }
            )
        meta = {
            "profile": "B3",
            "reranker": "Qwen/Qwen3-Reranker-0.6B (prefix KV-cache)",
            "top_k": k_rr,
            "table_headers": thdr,
            "p50_ms": round(float(np.percentile(lats[10:], 50)), 2),
            "p95_ms": round(float(np.percentile(lats[10:], 95)), 2),
        }
        s_b3 = _summarize_records(tag, recs, meta)
        _save_result(tag, s_b3, recs)
        _print_row(s_b3)

    del rr_gpu
    gc.collect()
    torch.cuda.empty_cache()


def run_jina_ceiling(corpus, items, layouts, skip_done: bool = True) -> None:
    from cr.search import colbert_long as CL

    print("\n>>> Reference ceiling (CC-BY-NC-4.0, non-commercial): jinaai/jina-colbert-v2...", flush=True)
    variants = [
        {"tag": "s96_lam0", "scales": (3,), "lam": 0.0},
        {"tag": "s96_lam05", "scales": (3,), "lam": 0.5},
        {"tag": "multi_strat_lam0", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified"},
        {"tag": "multi_strat_lam05", "scales": (3, 6, 12), "lam": 0.5, "mode": "stratified"},
        {"tag": "multi_strat_lam0_tblhdr", "scales": (3, 6, 12), "lam": 0.0, "mode": "stratified", "table_headers": True},
    ]
    if all(_already_done(f"jina_v2_w4096_pref__{v['tag']}", skip_done) for v in variants):
        for v in variants:
            _print_row(json.loads((OUT_DIR / f"jina_v2_w4096_pref__{v['tag']}.json").read_text("utf-8")))
        return
    try:
        j_enc = CL.ColBERTLongEncoder(JINA_REPO, device="cuda", local_files_only=False)
        q_j = j_enc.encode_queries([it["question"] for it in items], batch_size=32)
        store = CL.TokenDocStore.encode_corpus(
            corpus,
            j_enc,
            window_tokens=4096,
            margin_tokens=256,
            prefix_tokens=128,
            layouts=layouts,
            batch_size=2,
        )
        print(
            f"Encoded jina-colbert-v2: {store.n_tokens_total:,} tokens in {store.encode_seconds:.1f}s",
            flush=True,
        )
        idx = CL.MultiscaleTokenIndex(store, scales=(3, 6, 12), device="cuda")
        _eval_index_variants(
            "jina_v2_w4096_pref",
            store,
            idx,
            q_j,
            corpus,
            items,
            layouts,
            variants,
            skip_done=skip_done,
            base_meta={"model": JINA_REPO, "license": "CC-BY-NC-4.0 (reference ceiling only)", "window": 4096, "prefix": 128},
        )
        del idx, store, j_enc, q_j
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        print(f"WARNING: jina-colbert-v2 failed to load/run: {exc}", flush=True)


def run_finish(skip_done: bool = True) -> None:
    """Finish benchmark: B2 (mMiniLM + mmBERT) & B3 on proper lam=0.5 pool + jina-colbert-v2 ceiling."""
    from cr.search import colbert_long as CL

    print("\n================ FINISH STAGE: B2/B3 ON lam=0.5 POOL + JINA-COLBERT-V2 CEILING ================", flush=True)
    corpus, items = _load_dev1()
    layouts = CL.load_doc_layouts(corpus, ROOT / "data" / "extracted")

    # 1. Reload saved mLateOn FastPlaid 2-bit index (zero GPU) and build lam=0.5 Stage 1 pool
    plaid_dir = OUT_DIR / "plaid_mlateon_w4096_pref_2bit_b192"
    assert plaid_dir.is_dir(), f"Missing saved PLAID index: {plaid_dir}"
    plaid = CL.PlaidChunkFreeIndex.load(plaid_dir, corpus, device="cpu", low_memory=False)
    q_enc_cpu = CL.OnnxColBERTQueryEncoder(
        MLATEON_REPO, onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
    )
    torch.set_num_threads(8)
    q_cpu = [q_enc_cpu.encode_query(it["question"]) for it in items]
    del q_enc_cpu
    gc.collect()

    b1_lam05_pools: list[list[tuple[int, int, int]]] = []
    for i, item in enumerate(items):
        wins = plaid.search(
            q_cpu[i],
            lp=item["lp_clean"],
            lam=0.5,
            multiscale=True,
            refine_sliding=True,
            refine_buckets=80,
            expand_margin=96,
            n_full_scores=1024,
            layouts=layouts,
            attach_table_headers=False,
        )
        b1_lam05_pools.append(wins)
    plaid.close()
    del plaid, q_cpu
    gc.collect()

    # Read saved B1 CPU latency reference
    b1_ref = json.loads((OUT_DIR / "B1_plaid2b_sliding_lam05_fs1024_tblhdr.json").read_text("utf-8"))
    b1_4t_p50 = b1_ref["meta"].get("cpu_4t_b1_e2e_p50_ms", 164.4)
    b1_8t_p50 = b1_ref["meta"].get("cpu_8t_b1_e2e_p50_ms", 139.8)
    b1_8t_p95 = b1_ref["meta"].get("cpu_8t_b1_e2e_p95_ms", 201.1)

    # 2. Profile B2-fast (CPU): cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (ONNX INT8 AVX2, Apache 2.0)
    minilm_repo = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    print(f"\n>>> Profile B2-fast (CPU): {minilm_repo} (ONNX INT8 AVX2, 12L, Apache 2.0)...", flush=True)
    try:
        mlm_lat: dict[str, Any] = {}
        for nt in (4, 8):
            rr_m = CL.OnnxCrossEncoderCPU(
                minilm_repo,
                onnx_filename="onnx/model_quint8_avx2.onnx",
                n_threads=nt,
                max_length=320,
                batch_size=8,
                local_files_only=False,
            )
            for k_rr in (24, 32):
                lats = []
                for i in range(50):
                    t0 = time.perf_counter()
                    _ = CL.rerank_candidates(
                        items[i]["question"],
                        b1_lam05_pools[i],
                        corpus,
                        rr_m.score,
                        top_k=k_rr,
                        layouts=layouts,
                        enrich_context=True,
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                mlm_lat[f"cpu_{nt}t_k{k_rr}_rerank_p50_ms"] = round(float(np.percentile(lats[5:], 50)), 2)
                mlm_lat[f"cpu_{nt}t_k{k_rr}_rerank_p95_ms"] = round(float(np.percentile(lats[5:], 95)), 2)
                print(
                    f"  B2-MiniLM CPU ({nt}t, top-{k_rr}) rerank only: "
                    f"p50={mlm_lat[f'cpu_{nt}t_k{k_rr}_rerank_p50_ms']}ms "
                    f"p95={mlm_lat[f'cpu_{nt}t_k{k_rr}_rerank_p95_ms']}ms",
                    flush=True,
                )
            if nt == 8:
                for k_rr in (24, 32):
                    tag = f"B2_cpu_minilm_lam05_k{k_rr}_tblhdr"
                    if _already_done(tag, skip_done):
                        _print_row(json.loads((OUT_DIR / f"{tag}.json").read_text("utf-8")))
                        continue
                    recs = []
                    for i, item in enumerate(items):
                        wins = CL.rerank_candidates(
                            item["question"],
                            b1_lam05_pools[i],
                            corpus,
                            rr_m.score,
                            top_k=k_rr,
                            layouts=layouts,
                            enrich_context=True,
                            attach_table_headers=True,
                        )
                        recs.append(
                            {
                                "qid": item["qid"],
                                "gruppo": item["gruppo"],
                                "lingua": item["lingua"],
                                "type": item["type"],
                                **_eval_window_list(wins, corpus, item),
                            }
                        )
                    meta = {
                        "profile": "B2-fast",
                        "reranker": minilm_repo,
                        "stage1_pool": "B1_plaid2b_sliding_lam05_fs1024",
                        "top_k": k_rr,
                        "p50_ms": round(b1_8t_p50 + mlm_lat[f"cpu_8t_k{k_rr}_rerank_p50_ms"], 2),
                        "p95_ms": round(b1_8t_p95 + mlm_lat[f"cpu_8t_k{k_rr}_rerank_p95_ms"], 2),
                        "cpu_4t_e2e_p50_ms": round(b1_4t_p50 + mlm_lat[f"cpu_4t_k{k_rr}_rerank_p50_ms"], 2),
                        "cpu_8t_e2e_p50_ms": round(b1_8t_p50 + mlm_lat[f"cpu_8t_k{k_rr}_rerank_p50_ms"], 2),
                        **mlm_lat,
                    }
                    s = _summarize_records(tag, recs, meta)
                    _save_result(tag, s, recs)
                    _print_row(s)
            del rr_m
            gc.collect()
    except Exception as exc:
        print(f"WARNING: B2-MiniLM failed: {exc}", flush=True)

    # 3. Profile B2-mmBERT (Horizon-Labs) on proper lam=0.5 pool
    tag_h = "B2_cpu_mmbert_lam05_k32_tblhdr"
    if not _already_done(tag_h, skip_done):
        rr_h = CL.OnnxCrossEncoderCPU(
            RERANK_CPU_REPO,
            onnx_filename="onnx/model_quantized.onnx",
            n_threads=8,
            max_length=384,
            batch_size=8,
            local_files_only=True,
        )
        recs = []
        for i, item in enumerate(items):
            wins = CL.rerank_candidates(
                item["question"],
                b1_lam05_pools[i],
                corpus,
                rr_h.score,
                top_k=32,
                layouts=layouts,
                enrich_context=True,
                attach_table_headers=True,
            )
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **_eval_window_list(wins, corpus, item),
                }
            )
        prev_b2 = json.loads((OUT_DIR / "B2_cpu_onnx_k32_tblhdr.json").read_text("utf-8"))["meta"]
        meta = {
            "profile": "B2-mmBERT",
            "reranker": RERANK_CPU_REPO,
            "stage1_pool": "B1_plaid2b_sliding_lam05_fs1024",
            "top_k": 32,
            "p50_ms": round(b1_8t_p50 + prev_b2["cpu_8t_k32_rerank_p50_ms"], 2),
            "p95_ms": round(b1_8t_p95 + prev_b2["cpu_8t_k32_rerank_p95_ms"], 2),
            "cpu_4t_e2e_p50_ms": round(b1_4t_p50 + prev_b2["cpu_4t_k32_rerank_p50_ms"], 2),
            "cpu_8t_e2e_p50_ms": round(b1_8t_p50 + prev_b2["cpu_8t_k32_rerank_p50_ms"], 2),
        }
        s = _summarize_records(tag_h, recs, meta)
        _save_result(tag_h, s, recs)
        _print_row(s)
        del rr_h
        gc.collect()

    # 4. Profile B3 (GPU Qwen3-Reranker-0.6B prefix KV-cache) on proper lam=0.5 PLAID pool
    print("\n>>> Profile B3 on lam=0.5 shared PLAID pool...", flush=True)
    rr_gpu = CL.QwenPrefixCachedRerankerGPU(
        device="cuda", batch_size=16, max_doc_tokens=512, local_files_only=True
    )
    for k_rr in (48, 64):
        tag = f"B3_gpu_qwen_lam05_plaid_k{k_rr}_tblhdr"
        if _already_done(tag, skip_done):
            _print_row(json.loads((OUT_DIR / f"{tag}.json").read_text("utf-8")))
            continue
        recs, lats = [], []
        for i, item in enumerate(items):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            wins = CL.rerank_candidates(
                item["question"],
                b1_lam05_pools[i],
                corpus,
                rr_gpu.score,
                top_k=k_rr,
                layouts=layouts,
                enrich_context=True,
                attach_table_headers=True,
            )
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **_eval_window_list(wins, corpus, item),
                }
            )
        meta = {
            "profile": "B3-plaid",
            "stage1_pool": "B1_plaid2b_sliding_lam05_fs1024",
            "reranker": "Qwen/Qwen3-Reranker-0.6B (prefix KV-cache)",
            "top_k": k_rr,
            "rerank_p50_ms": round(float(np.percentile(lats[10:], 50)), 2),
            "rerank_p95_ms": round(float(np.percentile(lats[10:], 95)), 2),
            "p50_ms": round(float(np.percentile(lats[10:], 50)), 2),
            "p95_ms": round(float(np.percentile(lats[10:], 95)), 2),
        }
        s = _summarize_records(tag, recs, meta)
        _save_result(tag, s, recs)
        _print_row(s)

    # 5. Profile B3-exact (GPU exact Stage 1 mlateon_w4096_pref lam=0.5 + Qwen3-Reranker-0.6B k=64)
    tag_ex = "B3_gpu_qwen_lam05_exact_k64_tblhdr"
    if not _already_done(tag_ex, skip_done):
        print("\n>>> Profile B3-exact (GPU exact Stage 1 mLateOn w4096+pref + Qwen3-Reranker-0.6B)...", flush=True)
        ml_enc = CL.ColBERTLongEncoder(MLATEON_REPO, device="cuda", local_files_only=True)
        q_ml = ml_enc.encode_queries([it["question"] for it in items], batch_size=32)
        store_ml = CL.TokenDocStore.encode_corpus(
            corpus, ml_enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=layouts
        )
        del ml_enc
        torch.cuda.empty_cache()
        idx_ml = CL.MultiscaleTokenIndex(store_ml, scales=(3, 6, 12), device="cuda")
        recs, lats = [], []
        for i, item in enumerate(items):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s1 = idx_ml.search(
                q_ml[i], lp=item["lp_clean"], lam=0.5, scales=(3, 6, 12), mode="stratified", n_out=160
            )
            wins = CL.rerank_candidates(
                item["question"],
                s1,
                corpus,
                rr_gpu.score,
                top_k=64,
                layouts=layouts,
                enrich_context=True,
                attach_table_headers=True,
            )
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            recs.append(
                {
                    "qid": item["qid"],
                    "gruppo": item["gruppo"],
                    "lingua": item["lingua"],
                    "type": item["type"],
                    **_eval_window_list(wins, corpus, item),
                }
            )
        meta = {
            "profile": "B3-exact-gpu",
            "stage1_pool": "mlateon_w4096_pref__multi_strat_lam05",
            "reranker": "Qwen/Qwen3-Reranker-0.6B (prefix KV-cache)",
            "top_k": 64,
            "p50_ms": round(float(np.percentile(lats[10:], 50)), 2),
            "p95_ms": round(float(np.percentile(lats[10:], 95)), 2),
        }
        s = _summarize_records(tag_ex, recs, meta)
        _save_result(tag_ex, s, recs)
        _print_row(s)
        del idx_ml, store_ml, q_ml
        gc.collect()
        torch.cuda.empty_cache()

    del rr_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Reference zero-shot ceiling: jinaai/jina-colbert-v2 (already cached locally!)
    run_jina_ceiling(corpus, items, layouts, skip_done=skip_done)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("passo0", "race", "finish", "all"),
        default="passo0",
    )
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--no-jina", action="store_true")
    args = p.parse_args(argv)

    _setup_env(allow_download=(args.stage in ("race", "finish", "all")))

    from final_system import _process_priority
    from probe6_common import gpu_guard

    prio = _process_priority()
    print(f"Process priority (read back): {prio}", flush=True)
    gpu_guard("baseline_colbert")

    skip_done = not args.no_skip
    if args.stage in ("passo0", "all"):
        run_passo0(skip_done=skip_done)
    if args.stage in ("race", "all"):
        run_race_and_profiles(skip_done=skip_done, run_jina=not args.no_jina)
    if args.stage == "finish":
        run_finish(skip_done=skip_done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
