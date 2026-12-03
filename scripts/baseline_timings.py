"""Baseline timings on dev: one-time corpus indexing and query latency (p50/p95).

Systems: ``chunk_dense`` (Qwen3-Embedding, no reranker), ``chunk_rag`` (+ official-format reranker
on top 50), ``chunk_rag_hybrid`` (dense U chunk BM25, RRF, reranker), ``late_chunking`` (jina-v3,
ranking over all pieces), ``bm25_blocks`` (search only).

Same question slice as ``final_system``: ``questions[::max(1, len//latency_n)][:latency_n]``. Per
docs/04, the first ``--warmup`` questions warm up the system and are NOT timed: measured questions
are ``latency_n - warmup``.

Indexing (one-time, wall-clock with CUDA synchronization):
  ``chunk_embedding``       chunks + embeddings into a NEW empty temporary cache dir
                            (measures actual computation, not disk cache hits)
  ``chunk_bm25_index``      BM25 index over chunks (used by hybrid)
  ``block_bm25_index``      layout pieces + BM25 index (the ``bm25_blocks`` system)
  ``late_chunking_index``   layout pieces + jina ``index_document`` across all docs, fresh cache
Model loading (Qwen embedder, Qwen reranker, jina) goes into ``load_s`` and is excluded from
indexing time. ``tokens_per_s`` = corpus_tokens / seconds.

VRAM: ``torch.cuda.max_memory_allocated`` (PyTorch-allocated only, not nvidia-smi), per block;
``base`` is memory already allocated before the block (loaded models stay in memory), ``peak`` is
the maximum during the block. On CPU, ``null``.

Usage (GPU free, no Strata, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/baseline_timings.py --name baseline-timings-p2r1 \
      [--questions <jsonl>] [--hidden-dir <dir>] [--latency-n 220] [--warmup 20] [--device cuda]

Writes ``runs/2026-11-26-<name>/timings.json``.
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import statistics as stt
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import _process_priority  # noqa: E402

FORMAT = "official"  # reranker prompt format (ChunkRAG default in cr.eval.baselines.chunk_rag)


def _sync(dev: str) -> None:
    if dev.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def _timed(fn, dev: str):
    """``(result, seconds)`` with CUDA synchronization before and after ``fn``."""
    _sync(dev)
    t0 = time.perf_counter()
    out = fn()
    _sync(dev)
    return out, time.perf_counter() - t0


def _with_memory(fn, dev: str, memory: dict, name: str):
    """Run ``fn`` and record base and peak VRAM (MiB) in ``memory[name]``."""
    if not dev.startswith("cuda"):
        memory[name] = {"base": None, "peak": None}
        return fn()
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    memory[name] = {
        "base": round(base / 2**20, 1),
        "peak": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    return out


def _summarize(rows: list[dict]) -> dict:
    """For each stage: p50 and p95 in ms (p95 matching ``final_system``)."""
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        v = sorted(r[key] for r in rows)
        out[key] = {
            "p50": round(float(stt.median(v)), 1),
            "p95": round(float(v[max(0, int(0.95 * len(v)) - 1)]), 1),
        }
    return out


def _query_loop(sample: list[dict], run_one, warmup: int) -> dict:
    """The first ``warmup`` questions warm up the system and are not timed."""
    for q in sample[:warmup]:
        run_one(q)
    return _summarize([run_one(q) for q in sample[warmup:]])


def _block(name: str, run_one, sample, warmup: int, dev: str, memory: dict) -> dict:
    return _with_memory(
        functools.partial(_query_loop, sample, run_one, warmup), dev, memory, name
    )


def _temp_dir(prefix: str, cleanup_list: list[Path]) -> Path:
    """Fresh empty directory, queued for cleanup at exit."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    cleanup_list.append(d)
    return d


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument(
        "--questions", default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument("--latency-n", type=int, default=220)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.latency_n <= a.warmup:
        p.error("--latency-n must exceed --warmup")
    priority = _process_priority()  # before loading any model
    print("process priority (observed):", priority, flush=True)
    if priority != "high":
        print(
            "WARNING: timings under non-high priority. OBSERVED PRIORITY: " + priority.upper(),
            flush=True,
        )

    from cr.eval.baselines import chunk_rag as C
    from cr.eval.baselines import late_chunking as LC
    from cr.gpu_guard import reject_if_strata_active
    from cr.train import data as D
    from cr.train import fast_eval as E

    dev = a.device
    if dev.startswith("cuda"):
        reject_if_strata_active("baseline_timings")
    questions = D.read_jsonl(a.questions)
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
    n_tok = corpus.n_tokens
    sample = questions[:: max(1, len(questions) // a.latency_n)][: a.latency_n]
    print(f"{len(questions)} questions, {len(doc_ids)} documents, {n_tok} tokens", flush=True)

    load_s: dict[str, float] = {}
    indexing_s: dict[str, float] = {}
    memory: dict[str, dict] = {}
    query_ms: dict[str, dict] = {}
    temp_dirs: list[Path] = []
    try:
        # ---- model loading (excluded from indexing time) ---------------------------------------
        s = _timed(functools.partial(C.embed_chunks, ["warmup"], device=dev), dev)[1]
        load_s["load_qwen_embedder"] = round(s, 2)
        s = _timed(
            functools.partial(
                C.rerank, "warmup", ["warmup"], device=dev, rerank_format=FORMAT
            ),
            dev,
        )[1]
        load_s["load_qwen_reranker"] = round(s, 2)

        # ---- chunk indexing: chunking + embeddings (fresh cache), then BM25 index --------------
        chunk_cache = _temp_dir("timings-cache-chunk-", temp_dirs)

        def index_chunks():
            ch = C.build_chunks(corpus, C.CHUNK_TOKENS, C.OVERLAP)
            em = C.embed_chunks_cached(corpus, ch, cache_dir=chunk_cache, device=dev)
            return ch, em

        (chunks, emb), s = _with_memory(
            functools.partial(_timed, index_chunks, dev), dev, memory, "index_chunks"
        )
        indexing_s["chunk_embedding"] = round(s, 2)
        print(f"chunk_embedding: {len(chunks)} chunks, {s:.1f} s", flush=True)

        temp: dict[str, list[float]] = {"emb": [], "rer": []}

        def embed_question(question: str):
            t0 = time.perf_counter()
            v = C.embed_queries([question], device=dev)[0]
            _sync(dev)
            temp["emb"].append(time.perf_counter() - t0)
            return v

        def rerank_passages(question: str, texts: list[str], rerank_format: str = FORMAT):
            t0 = time.perf_counter()
            r = C.rerank(question, texts, device=dev, rerank_format=rerank_format)
            _sync(dev)
            temp["rer"].append(time.perf_counter() - t0)
            return r

        sys_rag = C.ChunkRAG(
            corpus,
            chunks,
            emb,
            embed_query_fn=embed_question,
            rerank_fn=rerank_passages,
            device=dev,
        )
        _, s = _timed(lambda: sys_rag.bm25, dev)
        indexing_s["chunk_bm25_index"] = round(s, 2)
        print(f"chunk_bm25_index: {s:.1f} s", flush=True)

        # ---- chunk queries: dense, RAG w/ rerank, hybrid w/ rerank -----------------------------
        def measure_chunk(hybrid: bool, rerank: bool):
            def run_one(q: dict) -> dict:
                temp["emb"].clear()
                temp["rer"].clear()
                lang = q.get("language") or q.get("lingua")
                t0 = time.perf_counter()
                sys_rag.rank(
                    q["question"],
                    lang,
                    hybrid=hybrid,
                    rerank=rerank,
                    rerank_format=FORMAT,
                )
                _sync(dev)
                tot = (time.perf_counter() - t0) * 1e3
                emb_ms = sum(temp["emb"]) * 1e3
                rer_ms = sum(temp["rer"]) * 1e3
                out = {"TOTAL": tot, "query embedding": emb_ms}
                if rerank:
                    out["rerank (top 50)"] = rer_ms
                search_name = "search (dense + BM25 + RRF)" if hybrid else "search (cosine)"
                out[search_name] = tot - emb_ms - rer_ms
                return out

            sys_rag.warmup(hybrid=hybrid, rerank=rerank, rerank_format=FORMAT)
            return run_one

        query_ms["chunk_dense"] = _block(
            "chunk_dense", measure_chunk(False, False), sample, a.warmup, dev, memory
        )
        query_ms["chunk_rag"] = _block(
            "chunk_rag", measure_chunk(False, True), sample, a.warmup, dev, memory
        )
        query_ms["chunk_rag_hybrid"] = _block(
            "chunk_rag_hybrid", measure_chunk(True, True), sample, a.warmup, dev, memory
        )
        print("chunk queries measured", flush=True)

        # ---- block BM25 indexing (CPU) and query -----------------------------------------------
        def index_bm25_blocks():
            pz = E.block_pieces(corpus)
            return pz, E.BM25Index(corpus, pz)

        (block_pieces, block_index), s = _timed(index_bm25_blocks, dev)
        indexing_s["block_bm25_index"] = round(s, 2)
        n_max = max({E.BUDGET, *E.EXTRA_BUDGETS}) + 5  # matching E.evaluate_bm25

        def run_one_bm25(q: dict) -> dict:
            lang = q.get("language") or q.get("lingua")
            t0 = time.perf_counter()
            block_index.windows(q["question"], lang, n_max)
            ms = (time.perf_counter() - t0) * 1e3
            return {"TOTAL": ms, "search (block BM25)": ms}

        query_ms["bm25_blocks"] = _block(
            "bm25_blocks", run_one_bm25, sample, a.warmup, dev, memory
        )

        # ---- late chunking: load jina (separate), corpus-wide index, query ---------------------
        lc_cache = _temp_dir("timings-cache-lc-", temp_dirs)
        ((jm, tok_jina), s) = _timed(lambda: LC.load_jina(dev), dev)
        load_s["load_jina"] = round(s, 2)

        def index_lc():
            pz = E.block_pieces(corpus)
            mats, all_pz = [], []
            for di in range(len(corpus.doc_ids)):
                m, doc_pz = LC.index_document(
                    di, corpus, jm, tok_jina, pieces=pz, cache_dir=lc_cache
                )
                mats.append(m)
                all_pz.extend(doc_pz)
            return np.concatenate(mats), all_pz

        (matrix, lc_pieces), s = _with_memory(
            functools.partial(_timed, index_lc, dev),
            dev,
            memory,
            "index_late_chunking",
        )
        indexing_s["late_chunking_index"] = round(s, 2)
        print(f"late_chunking_index: {len(lc_pieces)} pieces, {s:.1f} s", flush=True)
        valid = np.linalg.norm(matrix, axis=1) > 0

        def run_one_lc(q: dict) -> dict:
            t0 = time.perf_counter()
            qv = LC.embed_queries([q["question"]], jm, tok_jina)[0]
            t1 = time.perf_counter()
            LC.rank_pieces(qv, matrix, lc_pieces, top_k=LC.TOP_K, valid=valid)
            t2 = time.perf_counter()
            return {
                "TOTAL": (t2 - t0) * 1e3,
                "query embedding (jina)": (t1 - t0) * 1e3,
                "ranking (cosine over all pieces)": (t2 - t1) * 1e3,
            }

        query_ms["late_chunking"] = _block(
            "late_chunking", run_one_lc, sample, a.warmup, dev, memory
        )
        print("late_chunking and bm25_blocks queries measured", flush=True)

        # ---- record ----------------------------------------------------------------------------
        timings = {
            "name": a.name,
            "device": dev,
            "process_priority": priority,
            "rerank_format": FORMAT,
            "corpus_tokens": n_tok,
            "n_documents": len(doc_ids),
            "n_questions": len(questions),
            "n_measured_questions": len(sample) - a.warmup,
            "warmup_discarded": a.warmup,
            "n_chunks": len(chunks),
            "n_block_pieces": len(block_pieces),
            "load_s": load_s,
            "indexing_s": indexing_s,
            "tokens_per_s": {k: round(n_tok / v, 1) for k, v in indexing_s.items() if v > 0},
            "query_ms": query_ms,
            "vram_mib": memory,
            "note": (
                "wall-clock with CUDA synchronization; indexing caches in fresh empty temp dirs "
                "(true computation); model loading excluded from indexing; "
                "memory = torch.cuda.max_memory_allocated (PyTorch only, not nvidia-smi)"
            ),
        }
        out = ROOT / "runs" / f"2026-11-26-{a.name}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=1), "utf-8")
        print(json.dumps(timings, ensure_ascii=False, indent=1))
        print("record:", out / "timings.json")
    finally:
        for d in temp_dirs:
            shutil.rmtree(d, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
