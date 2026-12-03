"""G3 baselines on dev: chunk RAG (+ reranker, + hybrid variant) and late chunking (jina-v3).

Same metric and token counting as ``diagnose_indexer`` (>= 50% gold span coverage within budget,
Qwen3.5 tokens), so ``per_question.jsonl`` can be compared question-by-question against head,
RRF, and prior via paired bootstrap (docs/04).

Usage (GPU free, no Strata, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/baseline_rag.py --name baseline-p2r1 \
      [--questions <jsonl>] [--systems chunk_dense chunk_rag chunk_rag_hybrid late_chunking] \
      [--max-questions 50] [--rerank-format official|v12]

Systems: ``chunk_dense`` (Qwen3-Embedding, no reranker), ``chunk_rag`` (+ Qwen3-Reranker on top 50),
``chunk_rag_hybrid`` (pool = dense U chunk BM25, RRF, then reranker), ``late_chunking`` (jina-v3,
pooling per layout block). Searches the FULL dev corpus without document routing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SYSTEMS = ("chunk_dense", "chunk_rag", "chunk_rag_hybrid", "late_chunking")
BUDGETS = (1024, 2048, 4096, 8192, 12288)


def summarize(rows: list[dict]) -> dict:
    from cr.train import fast_eval as E

    keys = [f"recall@{E._budget_name(b)}" for b in BUDGETS]
    out = {"n": len(rows), **{c: float(np.mean([r[c] for r in rows])) for c in keys}}
    for qtype in sorted({r["type"] for r in rows}):
        sel = [r for r in rows if r["type"] == qtype]
        out[f"type={qtype}"] = {
            "n": len(sel),
            "recall@2K": float(np.mean([r["recall@2K"] for r in sel])),
            "recall@12K": float(np.mean([r["recall@12K"] for r in sel])),
        }
    out["latency_ms_p50"] = float(np.median([r["latency_ms"] for r in rows]))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--questions", default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--systems", nargs="*", default=list(SYSTEMS), choices=SYSTEMS)
    p.add_argument("--cache-dir", default=str(ROOT / "data/baselines_cache"))
    p.add_argument("--max-questions", type=int, default=0, help="only first N questions (smoke test)")
    p.add_argument("--rerank-format", default="official", choices=("official", "v12"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    import torch

    from cr.eval.baselines import chunk_rag as C
    from cr.eval.baselines import late_chunking as LC
    from cr.gpu_guard import reject_if_strata_active
    from cr.train import data as D
    from cr.train import fast_eval as E

    if a.device.startswith("cuda"):
        reject_if_strata_active("baseline_rag")
    questions = D.read_jsonl(a.questions)
    if a.max_questions:
        questions = questions[: a.max_questions]
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
    out_dir = ROOT / "runs" / f"2026-11-26-{a.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache_dir)
    print(f"{len(questions)} questions, {len(doc_ids)} documents, {corpus.n_tokens} tokens", flush=True)

    all_rows: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    if any(s.startswith("chunk") for s in a.systems):
        chunks = C.build_chunks(corpus, 512, 64)
        emb = C.embed_chunks_cached(corpus, chunks, cache_dir=cache, device=a.device)
        print(f"chunks: {len(chunks)}, embeddings ready ({time.perf_counter() - t0:.0f} s)", flush=True)
        sys_rag = C.ChunkRAG(corpus, chunks, emb, device=a.device)
        cfg = {
            "chunk_dense": dict(hybrid=False, rerank=False),
            "chunk_rag": dict(hybrid=False, rerank=True),
            "chunk_rag_hybrid": dict(hybrid=True, rerank=True),
        }
        for name in a.systems:
            if name not in cfg:
                continue
            r = C.eval_chunk_rag(
                corpus, questions, sys_rag, name=name, rerank_format=a.rerank_format, **cfg[name]
            )
            all_rows[name] = r
            print(name, {k: round(v, 3) for k, v in summarize(r).items() if k.startswith("recall@")}, flush=True)
        del sys_rag
        torch.cuda.empty_cache()
    if "late_chunking" in a.systems:
        model, tok = LC.load_jina(a.device)
        r = LC.eval_late_chunking(
            corpus, questions, "late_chunking", model=model, tokenizer=tok, cache_dir=cache
        )
        all_rows["late_chunking"] = r
        print(
            "late_chunking",
            {k: round(v, 3) for k, v in summarize(r).items() if k.startswith("recall@")},
            "index",
            r[0].get("corpus_index_seconds") if r else None,
            "s",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rows in all_rows.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {
        "n_questions": len(questions),
        "questions": str(a.questions),
        "rerank_format": a.rerank_format,
        "systems": {k: summarize(v) for k, v in all_rows.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), "utf-8")
    print("record:", out_dir, f"({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
