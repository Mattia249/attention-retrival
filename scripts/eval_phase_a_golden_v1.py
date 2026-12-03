#!/usr/bin/env python
"""Evaluate ``Ours_PhaseA_CPU`` (100% CPU at query time) on ``data/eval/golden_v1``.

Reuses the prebuilt 2-bit FastPlaid ``colbert/`` view and raw documents inside an
existing ``HyperIndex`` directory (e.g. ``index/hyper_golden_20m``) so ``Ours_PhaseA_CPU``
and ``HyperRetrievalEngine`` can be compared strictly apples-to-apples on the exact same
20.26M-token corpus, questions, and ``@2K / @4K / @8K`` token budgets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

_PAGE_RE = re.compile(r"\[\[(?:page|pagina)\s+(\d+)\]\]", re.IGNORECASE)


def _page_starts(raw_text: str) -> list[tuple[int, int]]:
    out = [(0, 0)]
    for m in _PAGE_RE.finditer(raw_text):
        out.append((m.start(), max(0, int(m.group(1)) - 1)))
    return out


def _char_to_page(p_starts: list[tuple[int, int]], char_pos: int) -> int:
    pg = 0
    for off, p in p_starts:
        if off <= char_pos:
            pg = p
        else:
            break
    return pg


def main(argv: list[str] | None = None) -> int:
    import eval_golden_v1 as EG
    from cr.search import colbert_long as CL
    from cr.search.doc_router import ContextualPassageBM25, DocRouterBM25F
    from cr.search.submodular_decoder import PhaseAConfig
    from cr.train.fast_eval import DevCorpus

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dir", default="index/hyper_golden_20m")
    p.add_argument("--questions", default="data/eval/golden_v1/questions.jsonl")
    p.add_argument("--colbert-ckpt", default="models/built/colbert")
    p.add_argument("--out-dir", default="runs/golden_v1_phase_a_cpu")
    p.add_argument("--budgets", nargs="+", type=int, default=[2048, 4096, 8192])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)

    idx_dir = Path(args.index_dir)
    cdir = idx_dir / "colbert"
    meta = np.load(cdir / "corpus_meta.npz", allow_pickle=True)
    doc_ids = [str(x) for x in meta["doc_ids"].tolist()]
    bounds = np.asarray(meta["bounds"], dtype=np.int64)
    offsets_flat = np.load(cdir / "offsets_i32.npy", mmap_mode="r")
    offsets_views = [
        offsets_flat[int(bounds[i]) : int(bounds[i + 1])] for i in range(len(doc_ids))
    ]

    conn = sqlite3.connect(str(idx_dir / "hyper.sqlite"))
    texts: dict[str, str] = {}
    p_starts_map: dict[str, list[tuple[int, int]]] = {}
    try:
        for did, raw_t in conn.execute("SELECT doc_id, raw_text FROM documents"):
            s_did = str(did)
            texts[s_did] = str(raw_t or "")
            p_starts_map[s_did] = _page_starts(texts[s_did])
    finally:
        conn.close()

    corpus = DevCorpus(
        hidden_dir=cdir,
        doc_ids=doc_ids,
        bounds=bounds,
        offsets=offsets_views,
        excluded=np.zeros(int(bounds[-1]), dtype=bool),
        texts=texts,
    )

    t0 = time.perf_counter()
    router = DocRouterBM25F.from_corpus(corpus, layouts=None)
    lex_idx = ContextualPassageBM25(
        corpus, layouts=None, chunk_tokens=256, overlap=64, doc_ctx_chars=240
    )
    plaid = CL.PlaidChunkFreeIndex.load(cdir, corpus, device="cpu", low_memory=False)
    q_enc = CL.OnnxColBERTQueryEncoder(args.colbert_ckpt, local_files_only=True)
    pa_cfg = PhaseAConfig()
    print(f"[phase_a_gv1] Loaded PhaseA CPU in {time.perf_counter() - t0:.1f}s", flush=True)

    torch.set_num_threads(int(args.threads))
    with Path(args.questions).open(encoding="utf-8") as fh:
        qs = [json.loads(line) for line in fh if line.strip()]
    if args.limit:
        qs = qs[: int(args.limit)]

    # Warmup 1 query so mmap / ONNX caches are warm
    if qs:
        _qv = q_enc.encode_query(qs[0]["question"])
        _lp = router.log_prior(qs[0]["question"])
        _lx = lex_idx.search(qs[0]["question"], top_k=64)
        _ = plaid.search(
            _qv,
            lp=_lp,
            lam=0.5,
            multiscale=True,
            refine_sliding=True,
            refine_buckets=80,
            expand_margin=96,
            n_full_scores=1024,
            phase_a_cfg=pa_cfg,
            lexical_hits=_lx,
        )

    max_collect = max(int(b) for b in args.budgets) + 800
    predictions: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    try:
        for i, q in enumerate(qs, start=1):
            t0 = time.perf_counter()
            qv = q_enc.encode_query(q["question"])
            lp = router.log_prior(q["question"])
            lx = lex_idx.search(q["question"], top_k=64)
            wins = plaid.search(
                qv,
                lp=lp,
                lam=0.5,
                multiscale=True,
                refine_sliding=True,
                refine_buckets=80,
                expand_margin=96,
                n_full_scores=1024,
                phase_a_cfg=pa_cfg,
                lexical_hits=lx,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt)

            spans: list[dict[str, Any]] = []
            used_tok = 0
            for rank, (di, a_tok, b_tok) in enumerate(wins, start=1):
                did = doc_ids[di]
                ds = int(bounds[di])
                de = int(bounds[di + 1])
                ga = max(ds, min(de - 1, int(a_tok)))
                gb = max(ga + 1, min(de, int(b_tok)))
                c0 = int(offsets_flat[ga, 0])
                c1 = int(offsets_flat[gb - 1, 1])
                nt = max(1, gb - ga)
                ps = _char_to_page(p_starts_map[did], c0)
                pe = _char_to_page(p_starts_map[did], max(c0, c1 - 1))
                spans.append(
                    {
                        "rank": rank,
                        "doc_id": did,
                        "char_start": c0,
                        "char_end": c1,
                        "page_start": ps,
                        "page_end": pe,
                        "bbox": None,
                        "n_tokens": nt,
                    }
                )
                used_tok += nt
                if used_tok >= max_collect:
                    break

            predictions[q["qid"]] = {
                "qid": q["qid"],
                "category": q.get("category"),
                "abstain": False,
                "confidence": 1.0,
                "hops": 1,
                "latency_ms": round(dt, 2),
                "spans": spans,
            }
            if i == 1 or i % 20 == 0 or i == len(qs):
                print(f"[phase_a_gv1] {i}/{len(qs)} {q['qid']} ({dt:.0f} ms)", flush=True)
    finally:
        plaid.close()

    summary = EG.evaluate_predictions(qs, predictions, budgets=tuple(args.budgets))
    summary["system"] = "ours_phase_a_cpu"
    s_lat = sorted(latencies)
    summary["mean_latency_ms"] = round(sum(s_lat) / max(1, len(s_lat)), 2)
    if s_lat:
        summary["p50_latency_ms"] = round(s_lat[len(s_lat) // 2], 2)
        summary["p95_latency_ms"] = round(s_lat[min(len(s_lat) - 1, int(0.95 * len(s_lat)))], 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(predictions[q["qid"]], ensure_ascii=False) for q in qs) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
