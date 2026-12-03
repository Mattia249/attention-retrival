"""Evaluate base mLateOn or WiSE-FT merged adapters on dev1, train_unseen_q (51-doc matched), OOD canary, and B1 CPU.

Never touches sealed internal ``test`` or external benchmarks. Designed for principled checkpoint
and WiSE-FT ``alpha`` selection across:
  1. ``dev1`` (499 valid queries across 51 unseen docs — internal target generalization)
  2. ``train_unseen_q`` (held-out unseen queries across a matched 51-doc train subset — memorization probe)
  3. ``ood_canary`` (``mldr_it_dev`` + ``mldr_en_dev`` + ``tatqa_dev`` — real OOD anti-forgetting guard)
  4. Optional ``B1`` 100% CPU check (compact FastPlaid 2-bit + re-exported ONNX INT8 query encoder)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _encode_texts_colbert(
    enc,
    texts: list[str],
    *,
    max_tokens: int = 4096,
    max_batch_tokens: int = 16384,
) -> tuple[torch.Tensor, np.ndarray]:
    """Encode a list of documents into concatenated GPU fp16 L2-normalized token vectors + offsets.

    Uses ``enc``'s compiled ``flex_attention`` bucketing cleanly (single 4K window per doc, matching
    MLDR/TAT-QA retrieval evaluation).
    """
    tok = enc.tok
    start_id, end_id = enc.start_id, enc.end_id
    dmark_ids = enc.dmark_ids
    body_cap = max_tokens - 2 - len(dmark_ids)

    seqs: list[list[int]] = []
    for txt in texts:
        ids = tok(txt, add_special_tokens=False)["input_ids"][:body_cap]
        seqs.append([start_id, *dmark_ids, *ids, end_id])

    # Sort by length for minimal padding waste
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    per_doc_vecs: list[torch.Tensor | None] = [None] * len(seqs)
    skip_head = 1 + len(dmark_ids)

    idx = 0
    while idx < len(order):
        batch_indices: list[int] = []
        max_l = 0
        while idx < len(order):
            cand = order[idx]
            cl = len(seqs[cand])
            new_max = max(max_l, cl)
            if batch_indices and new_max * (len(batch_indices) + 1) > max_batch_tokens:
                break
            batch_indices.append(cand)
            max_l = new_max
            idx += 1
            if len(batch_indices) >= 32:
                break

        batch_seqs = [seqs[orig_i] for orig_i in batch_indices]
        with torch.no_grad():
            embs = enc._forward_batch(batch_seqs)  # [B, max_l, D] normalized on GPU
        for bi, orig_i in enumerate(batch_indices):
            n = len(seqs[orig_i])
            # Keep only body tokens (exclude [CLS], [D], [SEP])
            a, b = skip_head, max(skip_head + 1, n - 1)
            per_doc_vecs[orig_i] = embs[bi, a:b].to(torch.float16).contiguous()

    lens = np.asarray([int(v.shape[0]) for v in per_doc_vecs], dtype=np.int64)
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens)
    all_vecs = torch.cat([v for v in per_doc_vecs if v is not None], dim=0).contiguous()
    return all_vecs, offsets


@torch.no_grad()
def _score_colbert_pool_gpu(
    q_embs: list[torch.Tensor],
    doc_vecs: torch.Tensor,
    doc_offsets: np.ndarray,
    *,
    chunk_tokens: int = 131072,
) -> np.ndarray:
    """Exact ColBERT MaxSim matrix ``[n_q, n_docs]`` computed on GPU via chunked matmul."""
    n_q = len(q_embs)
    n_d = len(doc_offsets) - 1
    doc_ids_per_tok = np.empty(int(doc_offsets[-1]), dtype=np.int32)
    for d in range(n_d):
        doc_ids_per_tok[int(doc_offsets[d]) : int(doc_offsets[d + 1])] = d
    doc_ids_gpu = torch.from_numpy(doc_ids_per_tok).to(doc_vecs.device, dtype=torch.long)
    scores = np.zeros((n_q, n_d), dtype=np.float32)

    # Pre-split doc chunks aligned to doc boundaries
    chunks: list[tuple[int, int, int, int]] = []  # (d_start, d_end, t_start, t_end)
    ds = 0
    while ds < n_d:
        ts = int(doc_offsets[ds])
        de = ds + 1
        while de < n_d and int(doc_offsets[de + 1]) - ts <= chunk_tokens:
            de += 1
        chunks.append((ds, de, ts, int(doc_offsets[de])))
        ds = de

    for qi, qv in enumerate(q_embs):
        q_fp16 = qv.to(doc_vecs.device, dtype=torch.float16)  # [Lq, D]
        Lq = int(q_fp16.shape[0])
        for ds, de, ts, te in chunks:
            dv = doc_vecs[ts:te]  # [T, D]
            sim = torch.matmul(q_fp16, dv.T).float()  # [Lq, T]
            local_d = doc_ids_gpu[ts:te] - ds
            n_loc = de - ds
            max_per_q = torch.full((Lq, n_loc), -1e4, device=doc_vecs.device, dtype=torch.float32)
            max_per_q.scatter_reduce_(
                1, local_d.unsqueeze(0).expand(Lq, -1), sim, reduce="amax", include_self=True
            )
            scores[qi, ds:de] = max_per_q.sum(dim=0).cpu().numpy()
    return scores


def eval_ood_canary(enc, canary_path: Path) -> dict[str, Any]:
    """Evaluate exact GPU retrieval on ``mldr_it_dev``, ``mldr_en_dev``, and ``tatqa_dev``."""
    canary = json.loads(canary_path.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    t0_all = time.perf_counter()

    for sname, sdata in canary.get("sets", {}).items():
        t0 = time.perf_counter()
        docs_dict: dict[str, str] = sdata["docs"]
        doc_ids = sorted(docs_dict.keys())
        doc_to_idx = {d: i for i, d in enumerate(doc_ids)}
        doc_texts = [docs_dict[d] for d in doc_ids]
        queries = sdata["queries"]
        q_texts = [q["query"] for q in queries]

        max_tok = 4096 if sdata.get("kind") == "long_doc" else 1024
        doc_vecs, doc_off = _encode_texts_colbert(enc, doc_texts, max_tokens=max_tok)
        q_embs = enc.encode_queries(q_texts, batch_size=32)
        sc_mat = _score_colbert_pool_gpu(q_embs, doc_vecs, doc_off)

        r1, r5, mrr10, ndcg10 = 0.0, 0.0, 0.0, 0.0
        hn_acc1, hn_cnt = 0, 0
        for qi, qobj in enumerate(queries):
            pos_set = {doc_to_idx[d] for d in qobj["pos_doc_ids"] if d in doc_to_idx}
            if not pos_set:
                continue
            row = sc_mat[qi]
            order = np.argsort(-row, kind="stable")
            top10 = order[:10].tolist()
            if top10[0] in pos_set:
                r1 += 1.0
            if any(d in pos_set for d in top10[:5]):
                r5 += 1.0
            for rank, d in enumerate(top10, 1):
                if d in pos_set:
                    mrr10 += 1.0 / rank
                    break
            dcg = sum(1.0 / math.log2(rank + 1) for rank, d in enumerate(top10, 1) if d in pos_set)
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(10, len(pos_set)) + 1))
            ndcg10 += dcg / max(idcg, 1e-9)

            hn_ids = [doc_to_idx[d] for d in qobj.get("hard_neg_doc_ids") or [] if d in doc_to_idx]
            if hn_ids:
                best_pos = max(float(row[p]) for p in pos_set)
                best_neg = max(float(row[n]) for n in hn_ids)
                if best_pos > best_neg:
                    hn_acc1 += 1
                hn_cnt += 1

        nq = max(1, len(queries))
        res = {
            "n_queries": len(queries),
            "n_docs": len(doc_ids),
            "recall_1": round(100.0 * r1 / nq, 2),
            "recall_5": round(100.0 * r5 / nq, 2),
            "mrr_10": round(100.0 * mrr10 / nq, 2),
            "ndcg_10": round(100.0 * ndcg10 / nq, 2),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        if hn_cnt > 0:
            res["hard_neg_acc1"] = round(100.0 * hn_acc1 / hn_cnt, 2)
        results[sname] = res
        del doc_vecs, q_embs, sc_mat
        gc.collect()
        torch.cuda.empty_cache()

    # Composite macro average across the 3 OOD canaries (MRR@10 & Recall@1)
    vals_mrr = [v["mrr_10"] for v in results.values()]
    vals_r1 = [v["recall_1"] for v in results.values()]
    results["_macro"] = {
        "mrr_10": round(float(np.mean(vals_mrr)), 2),
        "recall_1": round(float(np.mean(vals_r1)), 2),
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    return results


def _load_matched_train_unseen_probe(n_docs_target: int = 51):
    """Build a 51-doc train corpus (matched in size to dev1's 51 docs) + all held-out train_unseen_q on it."""
    import cr
    from cr.search import colbert_long as CL
    from cr.train import data as D
    from cr.train import fast_eval as E
    from cr.train.colbert_distill import load_split_registry
    from final_system import DocBM25, log_softmax_prior
    from transformers import AutoTokenizer

    unseen_p = ROOT / "data" / "training_colbert" / "train_unseen_q.jsonl"
    unseen = [json.loads(l) for l in unseen_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = Counter(r["doc_id"] for r in unseen)
    # Deterministic top-51 train docs with most held-out unseen queries (~180-200 queries, matched 51-doc corpus!)
    chosen_docs = sorted(d for d, _ in counts.most_common(n_docs_target))
    chosen_set = set(chosen_docs)
    probe_qs = [r for r in unseen if r["doc_id"] in chosen_set]

    extracted_dir = ROOT / "data" / "extracted"
    reg = load_split_registry(ROOT / "data" / "splits" / "documents.csv")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    cache_doc = D.DocumentCache(qwen_tok, extracted=extracted_dir, max_in_memory=1)
    ids_len, offsets, excluded, texts = [], [], [], {}
    for d in chosen_docs:
        doc = cache_doc.get(d)
        texts[d] = D.read_text(d, extracted_dir)
        ids_len.append(len(doc.ids))
        offsets.append(doc.offsets)
        excluded.append(doc.excluded)
    bounds = np.zeros(len(chosen_docs) + 1, dtype=np.int64)
    bounds[1:] = np.cumsum(ids_len, dtype=np.int64)
    corpus = E.DevCorpus(
        extracted_dir, chosen_docs, bounds, offsets, np.concatenate(excluded) if excluded else np.zeros(0, bool), texts
    )
    layouts = CL.load_doc_layouts(corpus, extracted_dir)

    bmdoc = DocBM25(extracted_dir, doc_ids=chosen_docs)
    pos_c = np.asarray([bmdoc.pos[d] for d in chosen_docs], dtype=np.int64)
    doc_to_i = {d: i for i, d in enumerate(chosen_docs)}

    items = []
    for r in probe_qs:
        did = r["doc_id"]
        di = doc_to_i[did]
        spans = [(int(ca), int(cb)) for ca, cb in r["answer_char_spans"]]
        if not spans:
            continue
        lp = log_softmax_prior(bmdoc.scores(r["question"]))[pos_c]
        lang = r.get("lang") or r.get("lingua") or reg.get(did, {}).get("lang") or reg.get(did, {}).get("lingua", "en")
        group = reg.get(did, {}).get("group") or reg.get(did, {}).get("gruppo", did)
        items.append(
            {
                "qid": r["qid"],
                "doc_id": did,
                "di": int(di),
                "lang": lang,
                "type": r.get("type", "puntuale"),
                "gruppo": group,
                "question": r["question"],
                "spans": spans,
                "lp_clean": lp.astype(np.float32),
            }
        )
    return corpus, layouts, items


def _eval_corpus_exact(enc, corpus, layouts, items, label: str) -> dict[str, Any]:
    import baseline_colbert as BC
    from cr.search import colbert_long as CL

    q_gpu = enc.encode_queries([it["question"] for it in items], batch_size=32)
    store = CL.TokenDocStore.encode_corpus(
        corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=layouts
    )
    # Also measure embedding-cone anisotropy on valid L2-normalized doc tokens across docs
    samp_parts = []
    for dv, ok in zip(store.doc_vecs, store.doc_ok):
        if dv is not None and len(dv) > 0:
            v_ok = dv[ok] if ok is not None and len(ok) == len(dv) else dv
            if len(v_ok) > 0:
                step = max(1, len(v_ok) // 12)
                samp_parts.append(torch.as_tensor(v_ok[::step][:12], dtype=torch.float32))
    if samp_parts:
        samp = torch.nn.functional.normalize(torch.cat(samp_parts, dim=0)[:512].cuda(), dim=-1)
        gram = samp @ samp.T
        cone_cos = float(((gram.sum() - gram.diagonal().sum()) / max(1, gram.shape[0] * (gram.shape[0] - 1))).item())
        del samp, gram
    else:
        cone_cos = 0.0

    idx = CL.MultiscaleTokenIndex(store, scales=(3, 6, 12), device="cuda")
    recs = []
    for i, it in enumerate(items):
        wins = idx.search(
            q_gpu[i],
            lp=it["lp_clean"],
            lam=0.5,
            scales=(3, 6, 12),
            mode="stratified",
            n_out=160,
            layouts=layouts,
            attach_table_headers=True,
        )
        recs.append(
            {
                "qid": it["qid"],
                "doc_id": it["doc_id"],
                "lang": it.get("lang") or it["lingua"],
                "type": it["type"],
                "gruppo": it.get("group") or it["gruppo"],
                **BC._eval_window_list(wins, corpus, it),
            }
        )
    s = BC._summarize_records(label, recs)
    s["cone_cos_512"] = round(cone_cos, 4)
    s["encode_s"] = round(float(store.encode_seconds), 1)
    del idx, store, q_gpu
    gc.collect()
    torch.cuda.empty_cache()
    return s


def export_onnx_int8_for_checkpoint(ckpt_dir: Path, max_words: int = 400) -> Path:
    """Export FP32 ONNX + INT8 dynamic-quantized ONNX query encoder using LightOn's official script."""
    script = ckpt_dir / "export_onnx.py"
    if not script.is_file():
        raise FileNotFoundError(f"Missing {script}")
    py = sys.executable
    for cmd_name in ("export", "quantize"):
        cmd = [
            py,
            "-X",
            "utf8",
            str(script),
            cmd_name,
            "--model-id",
            str(ckpt_dir),
            "--out-dir",
            str(ckpt_dir),
            "--max-words",
            str(int(max_words)),
        ]
        print(f"[ONNX] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    int8_p = ckpt_dir / "model_int8.onnx"
    if not int8_p.is_file():
        raise FileNotFoundError(f"Expected {int8_p} after quantize")
    return int8_p


def eval_b1_and_b3_on_dev1(
    ckpt_dir: Path,
    *,
    dev_corpus,
    dev_layouts,
    dev_items,
    export_onnx: bool = True,
    b3_configs: list[tuple[bool, float]] | None = None,
) -> dict[str, Any]:
    """Full end-to-end B1 (100% CPU compact FastPlaid 2-bit + matching ONNX INT8) and B3 GPU on dev1."""
    import baseline_colbert as BC
    from cr.search import colbert_long as CL

    if b3_configs is None:
        b3_configs = [(False, 0.0)]

    if export_onnx and not (ckpt_dir / "model_int8.onnx").is_file():
        export_onnx_int8_for_checkpoint(ckpt_dir)

    enc = CL.ColBERTLongEncoder(str(ckpt_dir), device="cuda", local_files_only=True)
    store = CL.TokenDocStore.encode_corpus(
        dev_corpus, enc, window_tokens=4096, margin_tokens=256, prefix_tokens=128, layouts=dev_layouts
    )
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    tmp_root = Path(tempfile.mkdtemp(prefix="cr_eval_b1_"))
    try:
        raw_p = tmp_root / "raw"
        cmp_p = tmp_root / "compact"
        raw_plaid = CL.PlaidChunkFreeIndex.build(
            store,
            raw_p,
            bucket_tokens=192,
            nbits=2,
            kmeans_niters=4,
            build_device="cuda",
            query_device="cpu",
            low_memory=False,
        )
        raw_plaid.export_compact_serving(cmp_p)
        raw_plaid.close()
        del store
        gc.collect()

        plaid = CL.PlaidChunkFreeIndex.load(cmp_p, dev_corpus, device="cpu", low_memory=False)
        disk_mb = round(plaid.disk_bytes() / (1024**2), 2)
        q_enc = CL.OnnxColBERTQueryEncoder(
            str(ckpt_dir), onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
        )
        torch.set_num_threads(8)

        # Warmup
        _ = plaid.search(
            q_enc.encode_query(dev_items[0]["question"]),
            lp=dev_items[0]["lp_clean"],
            lam=0.5,
            multiscale=True,
            refine_sliding=True,
            refine_buckets=80,
            expand_margin=96,
            n_full_scores=1024,
            prior_probe_docs=8,
            prior_probe_k=24,
            layouts=dev_layouts,
            attach_table_headers=False,
        )

        b1_recs, b1_pools, b1_lat = [], [], []
        for it in dev_items:
            t0 = time.perf_counter()
            qv = q_enc.encode_query(it["question"])
            wins_raw = plaid.search(
                qv,
                lp=it["lp_clean"],
                lam=0.5,
                multiscale=True,
                refine_sliding=True,
                refine_buckets=80,
                expand_margin=96,
                n_full_scores=1024,
                prior_probe_docs=8,
                prior_probe_k=24,
                layouts=dev_layouts,
                attach_table_headers=False,
            )
            wins_b1 = CL._attach_table_headers(wins_raw, dev_corpus, dev_layouts)
            b1_lat.append((time.perf_counter() - t0) * 1000.0)
            b1_pools.append(wins_raw)
            b1_recs.append(
                {
                    "qid": it["qid"],
                    "doc_id": it["doc_id"],
                    "lang": it.get("lang") or it["lingua"],
                    "type": it["type"],
                    "gruppo": it.get("group") or it["gruppo"],
                    **BC._eval_window_list(wins_b1, dev_corpus, it),
                }
            )
        plaid.close()
        b1_sum = BC._summarize_records("B1_cpu", b1_recs)
        b1_sum["p50_ms"] = round(float(np.median(b1_lat)), 1)
        b1_sum["p95_ms"] = round(float(np.percentile(b1_lat, 95)), 1)
        b1_sum["disk_mb"] = disk_mb

        # B3 Cascade GPU on shared B1 pool (supports sweeping title/prior on dev1 only)
        rr = CL.QwenPrefixCachedRerankerGPU(
            device="cuda",
            batch_size=64,
            max_batch_tokens=6144,
            max_doc_tokens=512,
            use_cascade=True,
            local_files_only=True,
        )
        b3_all: dict[str, Any] = {}
        for idx_cfg, (b3_doc_title, b3_prior_weight) in enumerate(b3_configs):
            tag = f"title{int(b3_doc_title)}_pw{b3_prior_weight:g}"
            s_fn = rr.score_logits if b3_prior_weight > 0 else rr.score
            if idx_cfg == 0:
                _ = CL.rerank_candidates(
                    dev_items[0]["question"],
                    b1_pools[0],
                    dev_corpus,
                    s_fn,
                    top_k=64,
                    layouts=dev_layouts,
                    include_doc_title=b3_doc_title,
                    lp=dev_items[0]["lp_clean"] if b3_prior_weight > 0 else None,
                    prior_weight=b3_prior_weight,
                    attach_table_headers=True,
                )
            b3_recs, b3_lat = [], []
            for it, pool in zip(dev_items, b1_pools):
                t0 = time.perf_counter()
                wins = CL.rerank_candidates(
                    it["question"],
                    pool,
                    dev_corpus,
                    s_fn,
                    top_k=64,
                    layouts=dev_layouts,
                    include_doc_title=b3_doc_title,
                    lp=it["lp_clean"] if b3_prior_weight > 0 else None,
                    prior_weight=b3_prior_weight,
                    attach_table_headers=True,
                )
                b3_lat.append((time.perf_counter() - t0) * 1000.0)
                b3_recs.append(
                    {
                        "qid": it["qid"],
                        "doc_id": it["doc_id"],
                        "lang": it.get("lang") or it["lingua"],
                        "type": it["type"],
                        "gruppo": it.get("group") or it["gruppo"],
                        **BC._eval_window_list(wins, dev_corpus, it),
                    }
                )
            b3_sum = BC._summarize_records(f"B3_{tag}", b3_recs)
            b3_sum["p50_ms"] = round(float(np.median(b3_lat)), 1)
            b3_sum["p95_ms"] = round(float(np.percentile(b3_lat, 95)), 1)
            b3_sum["b3_doc_title"] = bool(b3_doc_title)
            b3_sum["b3_prior_weight"] = float(b3_prior_weight)
            b3_all[tag] = b3_sum
            print(
                f"  [B3 {tag}] 2K={b3_sum['all']['primo_2k'][0]:.2f} "
                f"(IT={b3_sum['it']['primo_2k'][0]:.2f} EN={b3_sum['en']['primo_2k'][0]:.2f} | "
                f"point={b3_sum['puntuale']['primo_2k'][0]:.2f} table={b3_sum['tabella']['primo_2k'][0]:.2f}) "
                f"p50={b3_sum['p50_ms']}ms",
                flush=True,
            )
        del rr
        gc.collect()
        torch.cuda.empty_cache()
        first_tag = next(iter(b3_all))
        return {"B1": b1_sum, "B3": b3_all[first_tag], "B3_sweep": b3_all}
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import baseline_colbert as BC
    from cr.search import colbert_long as CL
    from cr.train.colbert_distill import export_wise_ft_checkpoint
    from probe6_common import gpu_guard

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=None, help="Path to adapter_*.pt (omit to eval base mLateOn)")
    p.add_argument("--alphas", type=str, default="0.25,0.5,0.75,1.0", help="Comma-separated WiSE-FT alpha sweep")
    p.add_argument("--base-model", type=str, default="lightonai/mLateOn")
    p.add_argument("--canary", type=Path, default=ROOT / "data" / "training_colbert" / "ood_canary.json")
    p.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    p.add_argument("--skip-unseen", action="store_true")
    p.add_argument("--eval-b1-best", action="store_true", help="Also run full B1 CPU + ONNX INT8 + B3 on winner")
    p.add_argument("--b3-sweep", action="store_true", help="Sweep B3 (doc_title, prior_weight) configs on dev1")
    p.add_argument("--only-b1-b3", action="store_true", help="Skip exact/OOD sweep; export single alpha and eval B1+B3 on dev1")
    p.add_argument("--export-winner-dir", type=Path, default=None, help="Persist winning merged checkpoint here")
    args = p.parse_args(argv)

    gpu_guard("eval_wise_ft")
    dev_corpus, dev_items = BC._load_dev1()
    dev_layouts = CL.load_doc_layouts(dev_corpus, ROOT / "data" / "extracted")

    b3_cfgs = (
        [(False, 0.0), (True, 0.0), (True, 0.25), (True, 0.5), (True, 1.0)]
        if args.b3_sweep
        else [(False, 0.0)]
    )

    if args.only_b1_b3:
        assert args.export_winner_dir is not None, "--only-b1-b3 requires --export-winner-dir"
        if args.adapter is not None:
            alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
            assert len(alphas) == 1, "--only-b1-b3 expects a single alpha"
            print(f"[EXPORT] Materializing {args.adapter} @ alpha={alphas[0]} -> {args.export_winner_dir}", flush=True)
            export_wise_ft_checkpoint(args.adapter, args.export_winner_dir, wise_alpha=alphas[0], base_model=args.base_model)
        b1b3 = eval_b1_and_b3_on_dev1(
            args.export_winner_dir,
            dev_corpus=dev_corpus,
            dev_layouts=dev_layouts,
            dev_items=dev_items,
            export_onnx=True,
            b3_configs=b3_cfgs,
        )
        print(
            f"  [WINNER B1 CPU] 2K={b1b3['B1']['all']['primo_2k'][0]:.2f} "
            f"(IT={b1b3['B1']['it']['primo_2k'][0]:.2f} EN={b1b3['B1']['en']['primo_2k'][0]:.2f} | "
            f"point={b1b3['B1']['puntuale']['primo_2k'][0]:.2f} table={b1b3['B1']['tabella']['primo_2k'][0]:.2f}) "
            f"p128={b1b3['B1']['all']['pool128'][0]:.2f} p50={b1b3['B1']['p50_ms']}ms disk={b1b3['B1']['disk_mb']}MB",
            flush=True,
        )
        out_obj = {
            "adapter": str(args.adapter) if args.adapter else None,
            "alphas": args.alphas,
            "winner_dir": str(args.export_winner_dir),
            "dev1_b1_b3": b1b3,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[SAVED] {args.out}", flush=True)
        return 0

    probe = None if args.skip_unseen else _load_matched_train_unseen_probe(51)

    if args.adapter is None:
        configs = [("base_zeroshot", None, 0.0)]
    else:
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        configs = [(f"alpha_{a:.2f}", args.adapter, a) for a in alphas]

    all_res: dict[str, Any] = {"adapter": str(args.adapter) if args.adapter else None, "runs": {}}
    tmp_dir = Path(tempfile.mkdtemp(prefix="cr_wise_sweep_"))
    try:
        for tag, ad_p, alpha in configs:
            print(f"\n================ EVAL {tag} ================", flush=True)
            if ad_p is None:
                model_ref = args.base_model
            else:
                ckpt_d = tmp_dir / tag
                export_wise_ft_checkpoint(ad_p, ckpt_d, wise_alpha=alpha, base_model=args.base_model)
                model_ref = str(ckpt_d)

            enc = CL.ColBERTLongEncoder(model_ref, device="cuda", local_files_only=True)
            dev1_res = _eval_corpus_exact(enc, dev_corpus, dev_layouts, dev_items, f"dev1_{tag}")
            d_all = dev1_res["all"]
            print(
                f"  [dev1] 2K={d_all['primo_2k'][0]:.2f} (IT={dev1_res['it']['primo_2k'][0]:.2f} "
                f"EN={dev1_res['en']['primo_2k'][0]:.2f} | point={dev1_res['puntuale']['primo_2k'][0]:.2f} "
                f"table={dev1_res['tabella']['primo_2k'][0]:.2f}) | p128={d_all['pool128'][0]:.2f} | "
                f"cone={dev1_res['cone_cos_512']:.4f}",
                flush=True,
            )

            unseen_res = None
            if probe is not None:
                p_corp, p_lay, p_items = probe
                unseen_res = _eval_corpus_exact(enc, p_corp, p_lay, p_items, f"unseen51_{tag}")
                u_all = unseen_res["all"]
                print(
                    f"  [train_unseen_q 51-doc] n={len(p_items)} | 2K={u_all['primo_2k'][0]:.2f} | "
                    f"p128={u_all['pool128'][0]:.2f} | gap(unseen-dev1)={u_all['primo_2k'][0] - d_all['primo_2k'][0]:+.2f}",
                    flush=True,
                )

            ood_res = eval_ood_canary(enc, args.canary)
            print(
                f"  [OOD canary] macro MRR@10={ood_res['_macro']['mrr_10']:.2f} R@1={ood_res['_macro']['recall_1']:.2f} | "
                f"mldr_it={ood_res['mldr_it_dev']['mrr_10']:.2f} mldr_en={ood_res['mldr_en_dev']['mrr_10']:.2f} "
                f"tatqa={ood_res['tatqa_dev']['mrr_10']:.2f}",
                flush=True,
            )

            del enc
            gc.collect()
            torch.cuda.empty_cache()

            all_res["runs"][tag] = {
                "alpha": alpha,
                "dev1": dev1_res,
                "train_unseen_q_51": unseen_res,
                "ood_canary": ood_res,
            }
            if ad_p is not None:
                shutil.rmtree(tmp_dir / tag, ignore_errors=True)

        # Pick best candidate: maximize (dev1 2K + 0.5 * OOD macro MRR@10) with strict anti-forgetting preference
        if args.adapter is not None and args.export_winner_dir is not None:
            best_tag = max(
                all_res["runs"].keys(),
                key=lambda k: (
                    all_res["runs"][k]["dev1"]["all"]["primo_2k"][0]
                    + 0.5 * all_res["runs"][k]["ood_canary"]["_macro"]["mrr_10"]
                ),
            )
            best_alpha = all_res["runs"][best_tag]["alpha"]
            print(f"\n[WINNER] {best_tag} (alpha={best_alpha}) -> exporting to {args.export_winner_dir}", flush=True)
            export_wise_ft_checkpoint(args.adapter, args.export_winner_dir, wise_alpha=best_alpha, base_model=args.base_model)
            all_res["winner"] = {"tag": best_tag, "alpha": best_alpha, "dir": str(args.export_winner_dir)}
            if args.eval_b1_best:
                b1b3 = eval_b1_and_b3_on_dev1(
                    args.export_winner_dir,
                    dev_corpus=dev_corpus,
                    dev_layouts=dev_layouts,
                    dev_items=dev_items,
                    export_onnx=True,
                    b3_configs=b3_cfgs,
                )
                all_res["winner"]["dev1_b1_b3"] = b1b3
                print(
                    f"  [WINNER B1 CPU] 2K={b1b3['B1']['all']['primo_2k'][0]:.2f} "
                    f"(IT={b1b3['B1']['it']['primo_2k'][0]:.2f} EN={b1b3['B1']['en']['primo_2k'][0]:.2f}) "
                    f"p128={b1b3['B1']['all']['pool128'][0]:.2f} p50={b1b3['B1']['p50_ms']}ms",
                    flush=True,
                )
                print(
                    f"  [WINNER B3 GPU] 2K={b1b3['B3']['all']['primo_2k'][0]:.2f} "
                    f"(IT={b1b3['B3']['it']['primo_2k'][0]:.2f} EN={b1b3['B3']['en']['primo_2k'][0]:.2f}) "
                    f"p50={b1b3['B3']['p50_ms']}ms",
                    flush=True,
                )

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
