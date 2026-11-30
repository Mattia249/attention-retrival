"""Offline training preparation for mLateOn distillation (assemble -> mine -> teacher score).

Strictly operates ONLY on ``split == 'train'`` documents (353 principal docs); hard-asserts zero
doc_id and zero gruppo overlap with ``dev`` (51 docs) and sealed ``test`` (53 docs).

Stages (all resumable):
  1. ``--stage assemble``: Audits splits, assembles leak-free ``train_queries.jsonl`` (p4t valide
     + optional p3) and ``train_unseen_q.jsonl`` (500 held-out p4t questions on train docs for
     measuring memorization vs dev1 generalization).
  2. ``--stage mine``: Encodes the 353 train docs once with mLateOn (flex_attention), builds a
     reusable compact FastPlaid 2-bit index on train docs, and mines 7 hard negatives per query
     (up to 3 same-doc non-overlapping + 4 cross-doc confusable windows) -> ``mined_candidates.jsonl``.
  3. ``--stage teacher``: Scores ``(query, [pos, neg_1..neg_7])`` with Triton+Cascade
     ``Qwen/Qwen3-Reranker-0.6B`` raw ``logit_yes - logit_no`` -> ``distill_train.jsonl``.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/prepara_training_colbert.py --stage assemble
  .venv/Scripts/python.exe -X utf8 scripts/prepara_training_colbert.py --stage mine --only-p4t
  .venv/Scripts/python.exe -X utf8 scripts/prepara_training_colbert.py --stage teacher
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

OUT_DIR = RADICE / "data" / "training_colbert"
MLATEON_REPO = "lightonai/mLateOn"


def _char_overlap(a0: int, b0: int, a1: int, b1: int, margin: int = 100) -> bool:
    return min(b0 + margin, b1) > max(a0 - margin, a1)


def _overlaps_any_gold(cs: int, ce: int, gold_spans: list[list[int]], margin: int = 100) -> bool:
    return any(_char_overlap(int(ga), int(gb), cs, ce, margin=margin) for ga, gb in gold_spans)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stage_assemble(
    out_dir: Path,
    *,
    include_p3: bool = True,
    holdout_unseen_q: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    from ar.train.colbert_distill import assemble_train_queries

    out_dir.mkdir(parents=True, exist_ok=True)
    train_q, unseen_q, report = assemble_train_queries(
        RADICE,
        include_p4t=True,
        include_p3=include_p3,
        holdout_unseen_q=holdout_unseen_q,
        seed=seed,
    )
    _write_jsonl(out_dir / "train_queries.jsonl", train_q)
    _write_jsonl(out_dir / "train_unseen_q.jsonl", unseen_q)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "include_p3": include_p3,
        "holdout_unseen_q": holdout_unseen_q,
        "seed": seed,
        "audit": report,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[ASSEMBLE] train={len(train_q):,} (p4t={report['p4t_train']:,}, p3={report['p3_train']:,}) "
        f"| train_unseen_q={len(unseen_q)} | train_docs={report['train']['n_train_docs']} "
        f"| dev/test overlap: docs={report['train']['dev_test_doc_overlap']} groups={report['train']['dev_test_group_overlap']}",
        flush=True,
    )
    return manifest


def _load_train_corpus_and_layouts():
    import ar
    from ar.search import colbert_long as CL
    from ar.train import data as D
    from ar.train import eval_rapida as E
    from ar.train.colbert_distill import load_split_registry
    from transformers import AutoTokenizer

    registry = load_split_registry(RADICE / "data" / "splits" / "documents.csv")
    est = RADICE / "data" / "extracted"
    doc_ids = sorted(
        d
        for d, r in registry.items()
        if r.get("split") == "train"
        and r.get("ruolo") == "principale"
        and (est / d / "text.txt").is_file()
    )
    # Hard safety check: zero dev or test docs
    for d in doc_ids:
        assert registry[d]["split"] == "train", f"Leakage: {d}"

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    qwen_tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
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
    layouts = CL.load_doc_layouts(corpus, est)
    return corpus, layouts, {d: i for i, d in enumerate(doc_ids)}


def stage_mine(
    out_dir: Path,
    *,
    only_p4t: bool = True,
    limit: int | None = None,
    n_same_doc: int = 3,
    n_cross_doc: int = 4,
    seed: int = 42,
) -> None:
    from ar.search import colbert_long as CL
    from ar.train.colbert_distill import extract_gold_passage
    from sistema_finale import DocBM25, log_softmax_prior

    q_path = out_dir / "train_queries.jsonl"
    assert q_path.is_file(), f"Run --stage assemble first (missing {q_path})"
    queries = _load_jsonl(q_path)
    if only_p4t:
        queries = [q for q in queries if q["source"] == "p4t_valide"]
    if limit is not None:
        queries = queries[: int(limit)]

    mined_path = out_dir / "mined_candidates.jsonl"
    done_qids = {r["qid"] for r in _load_jsonl(mined_path)}
    todo = [q for q in queries if q["qid"] not in done_qids]
    print(f"[MINE] total={len(queries):,} | already_done={len(done_qids):,} | todo={len(todo):,}", flush=True)
    if not todo:
        return

    corpus, layouts, doc_idx = _load_train_corpus_and_layouts()
    print(f"[MINE] Loaded train corpus: {len(corpus.doc_ids)} docs ({corpus.n_token:,} Qwen tokens)", flush=True)

    # Build or reload compact FastPlaid index strictly on the 353 train docs
    # Use GPU for offline FastPlaid mining when available (~25x faster than CPU on 42M tokens)
    mine_device = "cuda" if torch.cuda.is_available() else "cpu"
    plaid_cmp_dir = out_dir / "train_plaid_compact"
    if (plaid_cmp_dir / "ar_compact_manifest.json").is_file():
        print(f"[MINE] Reloading cached train FastPlaid index from {plaid_cmp_dir} on {mine_device}", flush=True)
        plaid = CL.PlaidChunkFreeIndex.load(plaid_cmp_dir, corpus, device=mine_device, low_memory=False)
    else:
        import shutil
        import tempfile

        ml_enc = CL.ColBERTLongEncoder(MLATEON_REPO, device="cuda", local_files_only=True)
        print("[MINE] Encoding 353 train docs with mLateOn (flex_attention w4096+prefix)...", flush=True)
        store = CL.TokenDocStore.encode_corpus(
            corpus,
            ml_enc,
            window_tokens=4096,
            margin_tokens=256,
            prefix_tokens=128,
            layouts=layouts,
        )
        print(
            f"[MINE] Encoded train corpus: {store.n_tokens_total:,} tok ({store.n_tokens_valid:,} valid) "
            f"in {store.encode_seconds:.1f}s",
            flush=True,
        )
        del ml_enc
        gc.collect()
        torch.cuda.empty_cache()

        tmp_raw = tempfile.mkdtemp(prefix="ar_train_plaid_")
        try:
            raw_plaid = CL.PlaidChunkFreeIndex.build(
                store,
                tmp_raw,
                bucket_tokens=192,
                nbits=2,
                kmeans_niters=4,
                build_device="cuda",
                query_device="cpu",
                low_memory=False,
            )
            raw_plaid.export_compact_serving(plaid_cmp_dir)
            raw_plaid.close()
        finally:
            shutil.rmtree(tmp_raw, ignore_errors=True)
        del store
        gc.collect()
        plaid = CL.PlaidChunkFreeIndex.load(plaid_cmp_dir, corpus, device=mine_device, low_memory=False)
        print(
            f"[MINE] Built & cached compact train FastPlaid: {plaid.disk_bytes()/(1024**2):.1f} MB ({mine_device})",
            flush=True,
        )

    from ar.search import _adc_native as ADC

    bmdoc = DocBM25(RADICE / "data" / "extracted", doc_ids=corpus.doc_ids)
    pos_corpus = np.asarray([bmdoc.pos[d] for d in corpus.doc_ids], dtype=np.int64)
    q_enc = CL.OnnxColBERTQueryEncoder(
        MLATEON_REPO, onnx_filename="model_int8.onnx", n_threads=8, local_files_only=True
    )
    torch.set_num_threads(8)
    rng = random.Random(seed)
    n_neg_target = n_same_doc + n_cross_doc
    t_wall = time.perf_counter()

    def _bucket_to_passage(bid: int) -> tuple[int, str, str, int, int]:
        d, a, b = (
            int(plaid.bucket_spans[bid, 0]),
            int(plaid.bucket_spans[bid, 1]),
            int(plaid.bucket_spans[bid, 2]),
        )
        did = corpus.doc_ids[d]
        s = int(corpus.limiti[d])
        off = corpus.offsets[d]
        c0 = int(off[max(0, a - s), 0])
        c1 = int(off[min(len(off) - 1, max(0, b - s - 1)), 1])
        text = corpus.testi[did]
        pref = layouts[did].hierarchical_prefix(c0) if did in layouts else ""
        return d, pref, text[c0:c1], c0, c1

    # Process queries in large batches to saturate GPU FastPlaid (or CPU Rayon threadpool)
    q_batch_size = 256 if mine_device == "cuda" else 64
    done_cnt = 0
    with mined_path.open("a", encoding="utf-8") as fp:
        for b_start in range(0, len(todo), q_batch_size):
            batch_q = todo[b_start : b_start + q_batch_size]
            q_vecs = [q_enc.encode_query(q["question"]) for q in batch_q]
            max_ql = max(int(v.shape[0]) for v in q_vecs)
            dim = int(q_vecs[0].shape[1])
            q_pad = torch.zeros((len(batch_q), max_ql, dim), dtype=torch.float32)
            for j, v in enumerate(q_vecs):
                q_pad[j, : v.shape[0]] = v

            # One batched Rust FastPlaid search for all 64 queries simultaneously
            batch_hits = plaid.plaid.search(
                queries_embeddings=q_pad,
                top_k=min(64, len(plaid.bucket_spans)),
                n_ivf_probe=8,
                n_full_scores=512,
                show_progress=False,
            )

            for q, qv, hits in zip(batch_q, q_vecs, batch_hits):
                did = q["doc_id"]
                di = doc_idx[did]
                q_np = qv.numpy()
                gold_all = list(q["answer_char_spans"]) + list(q.get("header_char_spans") or [])
                pos_pref, pos_body, pos_c0, pos_c1 = extract_gold_passage(
                    corpus.testi[did],
                    q["answer_char_spans"],
                    layouts.get(did),
                    target_chars=1000,
                    header_spans=q.get("header_char_spans"),
                )

                # 1) Same-doc hard negatives: global hits in di + ~0.3ms AVX2 centroid scan of di
                same_bids: list[int] = [
                    int(bid) for bid, _ in hits if int(plaid.bucket_spans[int(bid), 0]) == di
                ]
                if len(same_bids) < n_same_doc + 3:
                    all_doc_bids = plaid._doc_bucket_ids[di]
                    if all_doc_bids:
                        sc_doc = ADC.centroid_bucket_maxsim(
                            q_np, plaid._centroids, plaid._codes, plaid.bucket_tok_bounds, all_doc_bids
                        )
                        order_d = np.argsort(-sc_doc, kind="stable")[: n_same_doc + 8]
                        seen_sb = set(same_bids)
                        for oi in order_d.tolist():
                            bid = all_doc_bids[oi]
                            if bid not in seen_sb:
                                seen_sb.add(bid)
                                same_bids.append(bid)

                same_negs: list[dict[str, Any]] = []
                used_same_spans: list[tuple[int, int]] = [(pos_c0, pos_c1)]
                for bid in same_bids:
                    _, pref, body, c0, c1 = _bucket_to_passage(bid)
                    if len(body.strip()) < 60:
                        continue
                    if _overlaps_any_gold(c0, c1, gold_all, margin=120):
                        continue
                    if any(_char_overlap(ua, ub, c0, c1, margin=40) for ua, ub in used_same_spans):
                        continue
                    used_same_spans.append((c0, c1))
                    same_negs.append(
                        {"doc_id": did, "prefix": pref, "text": body, "is_pos": False, "neg_type": "same_doc"}
                    )
                    if len(same_negs) >= n_same_doc:
                        break

                # 2) Cross-doc hard negatives: 2 semantic (FastPlaid) + 2 BM25-confusable (AVX2 centroid)
                cross_negs: list[dict[str, Any]] = []
                seen_cross_docs: set[int] = set()
                for bid, _ in hits:
                    d = int(plaid.bucket_spans[int(bid), 0])
                    if d == di or d in seen_cross_docs:
                        continue
                    _, pref, body, _, _ = _bucket_to_passage(int(bid))
                    if len(body.strip()) < 60:
                        continue
                    seen_cross_docs.add(d)
                    cross_negs.append(
                        {
                            "doc_id": corpus.doc_ids[d],
                            "prefix": pref,
                            "text": body,
                            "is_pos": False,
                            "neg_type": "cross_doc_sem",
                        }
                    )
                    if len(cross_negs) >= max(2, n_cross_doc - 2):
                        break

                # Add BM25-confusable cross-doc negatives via ~0.3ms AVX2 centroid scan
                if len(cross_negs) < n_cross_doc:
                    lp = log_softmax_prior(bmdoc.punteggi(q["question"]))[pos_corpus]
                    top_bm_docs = np.argpartition(-lp, min(6, len(lp) - 1))[:6]
                    top_bm_docs = top_bm_docs[np.argsort(-lp[top_bm_docs], kind="stable")]
                    for cd in top_bm_docs.tolist():
                        if cd == di or cd in seen_cross_docs:
                            continue
                        cbids = plaid._doc_bucket_ids[cd]
                        if not cbids:
                            continue
                        sc_c = ADC.centroid_bucket_maxsim(
                            q_np, plaid._centroids, plaid._codes, plaid.bucket_tok_bounds, cbids
                        )
                        best_bid = cbids[int(np.argmax(sc_c))]
                        _, pref, body, _, _ = _bucket_to_passage(best_bid)
                        if len(body.strip()) < 60:
                            continue
                        seen_cross_docs.add(cd)
                        cross_negs.append(
                            {
                                "doc_id": corpus.doc_ids[cd],
                                "prefix": pref,
                                "text": body,
                                "is_pos": False,
                                "neg_type": "cross_doc_bm25",
                            }
                        )
                        if len(cross_negs) >= n_cross_doc:
                            break

                negs = same_negs + cross_negs
                # Backfill from remaining global hits or random train docs so every row has K passages
                for bid, _ in hits:
                    if len(negs) >= n_neg_target:
                        break
                    d = int(plaid.bucket_spans[int(bid), 0])
                    if d == di or d in seen_cross_docs:
                        continue
                    _, pref, body, _, _ = _bucket_to_passage(int(bid))
                    if len(body.strip()) < 60:
                        continue
                    seen_cross_docs.add(d)
                    negs.append(
                        {"doc_id": corpus.doc_ids[d], "prefix": pref, "text": body, "is_pos": False, "neg_type": "cross_doc_extra"}
                    )

                attempts = 0
                while len(negs) < n_neg_target and attempts < 30:
                    attempts += 1
                    rd = rng.randrange(len(corpus.doc_ids))
                    if rd == di:
                        continue
                    rdid = corpus.doc_ids[rd]
                    rtxt = corpus.testi[rdid]
                    if len(rtxt) < 200:
                        continue
                    c0 = rng.randrange(0, max(1, len(rtxt) - 800))
                    body = rtxt[c0 : c0 + 900]
                    pref = layouts[rdid].hierarchical_prefix(c0) if rdid in layouts else ""
                    negs.append(
                        {"doc_id": rdid, "prefix": pref, "text": body, "is_pos": False, "neg_type": "random_doc"}
                    )

                passages = [
                    {"doc_id": did, "prefix": pos_pref, "text": pos_body, "is_pos": True, "neg_type": "gold"},
                    *negs[:n_neg_target],
                ]
                rec = {
                    "qid": q["qid"],
                    "doc_id": did,
                    "source": q["source"],
                    "type": q["type"],
                    "lingua": q["lingua"],
                    "question": q["question"],
                    "question_alt": q.get("question_alt", ""),
                    "passages": passages,
                }
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_cnt += 1

            fp.flush()
            if done_cnt % 512 < q_batch_size or done_cnt == len(todo):
                elapsed = time.perf_counter() - t_wall
                rate = done_cnt / max(elapsed, 1e-3)
                print(
                    f"  [MINE] {done_cnt}/{len(todo)} ({elapsed:.0f}s, {rate:.1f} q/s)",
                    flush=True,
                )

    plaid.close()


def stage_teacher(
    out_dir: Path,
    *,
    limit: int | None = None,
    public_jsonl: Path | None = None,
) -> None:
    from ar.search import colbert_long as CL

    mined_path = out_dir / "mined_candidates.jsonl"
    assert mined_path.is_file(), f"Run --stage mine first (missing {mined_path})"
    rows = _load_jsonl(mined_path)
    if public_jsonl is not None and public_jsonl.is_file():
        pub = _load_jsonl(public_jsonl)
        print(f"[TEACHER] Merging {len(pub):,} optional public training items from {public_jsonl}", flush=True)
        rows.extend(pub)
    if limit is not None:
        rows = rows[: int(limit)]

    out_path = out_dir / "distill_train.jsonl"
    done_qids = {r["qid"] for r in _load_jsonl(out_path)}
    todo = [r for r in rows if r["qid"] not in done_qids]
    print(f"[TEACHER] total={len(rows):,} | already_done={len(done_qids):,} | todo={len(todo):,}", flush=True)
    if not todo:
        return

    rr = CL.QwenPrefixCachedRerankerGPU(
        device="cuda",
        batch_size=64,
        max_batch_tokens=6144,
        max_doc_tokens=384,
        use_cascade=True,
        local_files_only=True,
    )
    t_wall = time.perf_counter()
    pos_higher = 0
    with out_path.open("a", encoding="utf-8") as fp:
        for idx, rec in enumerate(todo):
            p_texts = [
                (p["prefix"] + p["text"]) if p.get("prefix") else p["text"]
                for p in rec["passages"]
            ]
            logits = rr.score_logits(rec["question"], p_texts)
            rec_out = dict(rec)
            rec_out["teacher_logits"] = [round(float(x), 4) for x in logits.tolist()]
            if len(logits) >= 2 and float(logits[0]) > float(np.max(logits[1:])):
                pos_higher += 1
            fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            if (idx + 1) % 250 == 0 or (idx + 1) == len(todo):
                fp.flush()
                elapsed = time.perf_counter() - t_wall
                rate = (idx + 1) / max(elapsed, 1e-3)
                print(
                    f"  [TEACHER] {idx + 1}/{len(todo)} ({elapsed:.0f}s, {rate:.1f} q/s, "
                    f"teacher_top1_pos={100.0 * pos_higher / (idx + 1):.1f}%)",
                    flush=True,
                )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("assemble", "mine", "teacher", "all"), default="assemble")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--no-p3", action="store_true", help="Exclude p3 Luna questions during assemble")
    p.add_argument("--include-p3-mine", action="store_true", help="Also mine p3 questions (default: p4t valide only)")
    p.add_argument("--holdout-unseen-q", type=int, default=500)
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of queries (e.g. for pilot prep)")
    p.add_argument("--public-jsonl", type=Path, default=None, help="Optional public multilingual triplets JSONL")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    if args.stage in ("assemble", "all"):
        stage_assemble(
            args.out_dir,
            include_p3=not args.no_p3,
            holdout_unseen_q=args.holdout_unseen_q,
            seed=args.seed,
        )
    if args.stage in ("mine", "all"):
        from sonda6_comune import guardia_gpu

        guardia_gpu("prepara_training_mine")
        stage_mine(
            args.out_dir,
            only_p4t=not args.include_p3_mine,
            limit=args.limit,
            seed=args.seed,
        )
    if args.stage in ("teacher", "all"):
        from sonda6_comune import guardia_gpu

        guardia_gpu("prepara_training_teacher")
        stage_teacher(
            args.out_dir,
            limit=args.limit,
            public_jsonl=args.public_jsonl,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
