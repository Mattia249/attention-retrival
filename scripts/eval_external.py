#!/usr/bin/env python
"""External benchmark evaluation (LegalBench-RAG, QASPER, FinanceBench) of our system and baselines.

Reads the folder produced by ``prepare_external.py`` (``extracted/`` or ``estratti/``,
``questions.jsonl`` or ``domande.jsonl``) and evaluates over the FULL source corpus, including
distractor documents without questions. Systems:

* ``ours``: windowed 32K head (keys via ``keys_with_fallback`` from ``production_benchmark``),
  BM25 document prior (``DocBM25`` matching ``final_system``), 96-token window peaks, and RRF
  with block BM25 (400). Rows ``head_prior`` and ``rrf_prior``.
* ``chunk_hybrid``: ``chunk_rag`` with 512-token chunks and 64-token overlap, dense + BM25, RRF,
  and Qwen3 reranker (official format). Row ``chunk_rag_hybrid``.
* ``bm25_blocks``: BM25 over layout blocks (~96-token pieces), same budget and metric.

Metrics: matching ``fast_eval`` (recall@K = coverage of ``answer_char_spans[0]`` >= 50% within
budget K in Qwen3.5 tokens). ``recall_all_spans@K`` applies the threshold to aggregate character
coverage across all spans. ``recall_token_every_span@K`` requires 50% of the tokens of every span.
``recall_token_first@K`` uses tokens of the first span.

Writes ``runs/2026-11-26-<name>/``: ``per_question.jsonl`` (one row per question and system, field
``system``) and ``summary.json`` (system means, breakdowns by type and language, per-stage timings,
errors). Files are rewritten after each system. If a GPU system fails (OOM or unprocessable doc),
the error is recorded in ``summary.json`` and evaluation continues with remaining systems.

With ``--prior-oracle``, our system's document prior is replaced by the gold document (0 for gold
doc, -50 for others): rows become ``head_prior_oracle`` and ``rrf_prior_oracle`` and summary sets
``prior_oracle: true``. Measures the ceiling with a perfect document prior.

With ``--g1``, our system also emits a second peak set from the SAME scores (no extra backbone
forward or key computation): ``select_radius_windows`` from ``dump_candidates`` with suppression
radius 48 tokens and 300 peaks. Rows ``head_prior_g1`` and ``rrf_prior_g1`` (with
``--prior-oracle``: ``head_prior_oracle_g1`` and ``rrf_prior_oracle_g1``), carrying the same fields
except ``latency_ms`` (latency remains that of the base system). Summary sets ``g1: true``.

Usage (GPU free, no Strata, high priority):
    .venv/Scripts/python.exe -X utf8 scripts/eval_external.py \
        --prepared data/esterno-preparato/privacy_qa --name external-privacy-p2r1 \
        [--systems ours chunk_hybrid bm25_blocks] [--max-questions 0] [--warmup] \
        [--prior-oracle] [--g1]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import _process_priority  # noqa: E402

BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET = 2048
SYSTEMS = ("ours", "chunk_hybrid", "bm25_blocks")
MEMORY_FRACTION = 0.9  # matching production_benchmark: without cap, WDDM spills VRAM into RAM
PEAK_WINDOW = 96  # matching final_system
MAX_PEAKS = 150
G1_RADIUS = 48  # --g1: suppression radius after each peak (tokens), windows of PEAK_WINDOW
G1_PEAKS = 300  # --g1: peaks in the G1 head list
BM25_WINDOWS = 400
SMOOTHING = 15
WARMUP_TOKENS = 8192
DEFAULT_CHECKPOINT = ROOT / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
CACHE_DEFAULT = (
    ROOT / "data" / "baselines_cache" / "external"
    if (ROOT / "data" / "baselines_cache" / "external").is_dir()
    or not (ROOT / "data" / "baselines_cache" / "esterno").is_dir()
    else ROOT / "data" / "baselines_cache" / "esterno"
)
NOTE = (
    "Qwen3.5 tokens (backbone L=12). ours: query truncated at MAX_QUERY_TOKENS=64 as in training "
    "(truncation count in query_truncation); chunk_rag: full query (up to 8192 tokens). Wall-clock "
    "timings with torch.cuda.synchronize before each read. Benchmark spans are character offsets in "
    "universal-newline text (prepare_external)."
)


class SystemFailed(RuntimeError):
    """Raised when a system cannot finish (e.g., a document exceeds memory)."""


# ---------------------------------------------------------------------------
# metrics (per-row helpers matching fast_eval conventions)
# ---------------------------------------------------------------------------


def all_span_metrics(windows, corpus, q: dict, budgets) -> dict:
    """Historical fields measuring aggregate character coverage across all spans."""
    from cr.train import fast_eval as E

    gold_doc = corpus.doc_ids.index(q["doc_id"])
    spans = [tuple(s) for s in q["answer_char_spans"]]
    r: dict = {}
    for b in budgets:
        name = E._budget_name(b)
        cov = E.gold_coverage(E.apply_budget(windows, b), corpus, gold_doc, spans)
        r[f"coverage_all_spans@{name}"] = cov
        r[f"recall_all_spans@{name}"] = float(cov >= E.COVERAGE_THRESHOLD)
    return r


def doc_fields(r: dict, q: dict, corpus) -> None:
    di = corpus.doc_ids.index(q["doc_id"])
    r["doc_len"] = int(corpus.bounds[di + 1] - corpus.bounds[di])
    r["rel_pos"] = q["answer_char_spans"][0][0] / max(1, len(corpus.texts[q["doc_id"]]))


def verify_row(r: dict) -> None:
    """Consistency check: at 2K, all-span coverage equals coverage_with_header."""
    if abs(r["coverage_all_spans@2K"] - r["coverage_with_header"]) > 1e-9:
        raise RuntimeError(f"{r['system']} {r['qid']}: coverage_all_spans != coverage_with_header")


def gold_doc_share(windows, corpus, gold_doc_idx: int, budget: int) -> float:
    """Fraction of returned tokens within ``budget`` (``apply_budget``) inside the gold document."""
    from cr.train import fast_eval as E

    iv = E.apply_budget(windows, budget)
    tot = sum(y - x for _, x, y in iv)
    if tot == 0:
        return 0.0
    return float(sum(y - x for d, x, y in iv if d == gold_doc_idx) / tot)


def diag_top1(fh, fr, corpus, gold_doc_idx: int) -> dict:
    """Per-question diagnostics for ``ours``: top-1 head/RRF doc and gold-doc budget share.

    Windows are ``(doc, a, b, v)`` with corpus index ``doc``; comparison with ``gold_doc_idx``
    is performed by index rather than name. Empty list yields ``None``/False.
    """
    d_h = int(fh[0][0]) if len(fh) else None
    d_r = int(fr[0][0]) if len(fr) else None
    return {
        "doc_top1_head": corpus.doc_ids[d_h] if d_h is not None else None,
        "doc_top1_ok_head": d_h == gold_doc_idx,
        "doc_top1_ok_rrf": d_r == gold_doc_idx,
        "budget_2K_gold_doc_share": gold_doc_share(fr, corpus, gold_doc_idx, 2048),
        "budget_12K_gold_doc_share": gold_doc_share(fr, corpus, gold_doc_idx, 12288),
    }


def summarize_system(rows: list[dict]) -> dict:
    from cr.train import fast_eval as E

    out = E.summarize_system(rows)
    for b in BUDGETS:
        name = E._budget_name(b)
        for key in (f"recall_all_spans@{name}", f"coverage_all_spans@{name}"):
            out[key] = float(np.mean([r[key] for r in rows]))
    out["n_documents"] = len({r["doc_id"] for r in rows})
    return out


# ---------------------------------------------------------------------------
# systems
# ---------------------------------------------------------------------------


def ours_rows(
    *,
    torch,
    D,
    E,
    cfg,
    tok,
    corpus,
    doc_token_ids,
    questions,
    index,
    bmdoc,
    checkpoint,
    lam,
    window,
    overlap,
    warmup,
    dev,
    timings,
    prior_oracle: bool = False,
    g1: bool = False,
    semantic: bool = False,
) -> dict[str, list[dict]]:
    """Our system: windowed head, doc prior, peaks, RRF with block BM25.

    With ``prior_oracle``, the ``lp`` vector (in ``bmdoc`` order) is 0 for the gold doc and -50
    for all others; real prior accuracy is still logged in ``prior_top1_ok`` beforehand.
    With ``g1``, adds ``*_g1`` rows (second peak set, see module docstring).
    """
    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone
    from cr.paths import truncated_dir
    from diagnose_indexer import rrf
    from final_system import log_softmax_prior
    from production_benchmark import keys_with_fallback

    if g1:
        from dump_candidates import select_radius_windows

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    del st
    dt = E._param_dtype(head)
    t0 = time.perf_counter()
    copy_l12 = truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
    bb = Backbone.from_copy(str(copy_l12), device=dev, attn_impl="sdpa")
    impl = getattr(bb.model.config, "_attn_implementation", None)
    if impl != "sdpa":
        raise SystemFailed(f"attn_implementation={impl}, expected sdpa")
    timings["load_head_backbone_s"] = round(time.perf_counter() - t0, 2)
    if warmup:
        with torch.no_grad():
            x = torch.randint(0, bb.embed_tokens.num_embeddings, (1, WARMUP_TOKENS), device=dev)
            head.keys(bb.encode(x)[0].to(dt))  # discarded: warms up backbone and head
        bb._captured.pop("h", None)
        torch.cuda.synchronize()

    # fp16 keys across full corpus on GPU; pre-allocated to avoid doubling peak VRAM on maud
    lim = corpus.bounds
    n_tok = int(lim[-1])
    keys = torch.empty((n_tok, head.dim), dtype=torch.float16, device=dev)
    t_bb = t_k = t_wasted = 0.0
    n_fallback = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, d in enumerate(corpus.doc_ids):
            if len(doc_token_ids[i]) == 0:
                continue
            r = keys_with_fallback(bb, head, dt, doc_token_ids[i], window, overlap)
            t_wasted += r["wasted_s"]
            if r["keys"] is None:
                raise SystemFailed(f"{d} ({len(doc_token_ids[i])} tokens) failed: {r['error']}")
            n_fallback += int(r["fallback"])
            keys[int(lim[i]) : int(lim[i + 1])] = r["keys"]
            t_bb += r["t"]["backbone"]
            t_k += r["t"]["keys"]
            del r
    torch.cuda.synchronize()
    timings["backbone_s"] = round(t_bb, 3)
    timings["head_keys_s"] = round(t_k, 3)
    timings["oom_wasted_s"] = round(t_wasted, 3)
    timings["n_docs_oom_fallback"] = n_fallback
    timings["backbone_keys_wall_s"] = round(time.perf_counter() - t0, 3)

    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(lim, SMOOTHING, dev)
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    pos_dev = np.array([bmdoc.pos[d] for d in corpus.doc_ids])
    sfx = "_oracle" if prior_oracle else ""
    name_head, name_rrf = f"head_prior{sfx}", f"rrf_prior{sfx}"
    name_head_g1, name_rrf_g1 = f"head_prior{sfx}_g1", f"rrf_prior{sfx}_g1"
    rows: dict[str, list[dict]] = {name_head: [], name_rrf: []}
    if g1:
        rows[name_head_g1], rows[name_rrf_g1] = [], []
    if semantic:
        from cr.search.peaks import peak_windows
        from cr.search.semantic import Encoder, SemanticIndex, interleave

        t0 = time.perf_counter()
        sem_encoder = Encoder()
        sem_index = SemanticIndex(corpus, sem_encoder)
        torch.cuda.synchronize()
        timings["semantic_index_s"] = round(time.perf_counter() - t0, 3)
        timings["semantic_vectors_bytes"] = sem_index.vec.nbytes
        timings["peaks_topk_equivalent"] = False
        rows["semantic"], rows["mix_semantic_g1"] = [], []
    latencies: list[float] = []
    latencies_g1, latencies_mix = [], []
    with torch.no_grad():
        for i, q in enumerate(questions):
            t1 = time.perf_counter()
            ids_q, start = D.encode_question(tok, q["question"], D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
            x = torch.from_numpy(ids_q.astype(np.int64)).unsqueeze(0).to(dev)
            h = bb.encode(x)[0]
            qq, ww = head.queries(h.to(dt))
            bb._captured.pop("h", None)
            qq, ww = qq[start:].float(), ww[start:].float()
            sm = E.smooth_scores(E.token_scores(head, qq, ww, keys), valid, lo, hi)
            sig = float(sm[valid].std())
            lp = log_softmax_prior(bmdoc.scores(q["question"]))
            # lp is in bmdoc order (pos_dev maps it to corpus order): gold doc index is bmdoc.pos
            i_gold_lp = bmdoc.pos[q["doc_id"]]
            # real prior measured BEFORE oracle replacement: top-1 must be unique
            max_lp = lp.max()
            prior_top1_ok = bool(lp[i_gold_lp] == max_lp and np.count_nonzero(lp == max_lp) == 1)
            if prior_oracle:
                lp = np.full_like(lp, -50.0)
                lp[i_gold_lp] = 0.0
            pr = torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]
            smp = torch.where(torch.isinf(sm), sm, sm + lam * sig * pr)
            if semantic:
                torch.cuda.synchronize()
                t_score = time.perf_counter() - t1
                fh = peak_windows(smp, lim, PEAK_WINDOW, PEAK_WINDOW, MAX_PEAKS)
            else:
                fh = E.pick_windows(smp, lim, PEAK_WINDOW, MAX_PEAKS)
            t_bm25 = time.perf_counter()
            lang = q.get("language") or q.get("lingua")
            fb = index.windows(q["question"], lang, BM25_WINDOWS)
            dur_bm25 = time.perf_counter() - t_bm25
            fr = rrf([fh, fb])
            latencies.append((time.perf_counter() - t1) * 1000)
            gold_di = corpus.doc_ids.index(q["doc_id"])
            fields = {"prior_top1_ok": prior_top1_ok, **diag_top1(fh, fr, corpus, gold_di)}
            for name, wlist in ((name_head, fh), (name_rrf, fr)):
                r = E._base(q, name)
                r.update(E._metrics_row(wlist, corpus, q, list(BUDGETS), BUDGET))
                r.update(all_span_metrics(wlist, corpus, q, BUDGETS))
                doc_fields(r, q, corpus)
                r.update(fields)
                r["latency_ms"] = round(latencies[-1], 1)
                verify_row(r)
                rows[name].append(r)
            if g1:
                # Reuse smp (E.pick_windows does not mutate it) and fb: only radius changes.
                # Runs after latencies.append so base latency stays isolated.
                if semantic:
                    t_g1 = time.perf_counter()
                    fh_g1 = peak_windows(smp, lim, PEAK_WINDOW, G1_RADIUS, G1_PEAKS)
                    if i == 0:
                        if fh != E.pick_windows(smp, lim, PEAK_WINDOW, MAX_PEAKS):
                            raise RuntimeError("Top-k diverged from reference peak selection")
                        if fh_g1 != select_radius_windows(
                            smp, lim, PEAK_WINDOW, G1_RADIUS, G1_PEAKS
                        ):
                            raise RuntimeError("Top-k diverged from reference G1 peak selection")
                        timings["peaks_topk_equivalent"] = True
                else:
                    fh_g1 = select_radius_windows(smp, lim, PEAK_WINDOW, G1_RADIUS, G1_PEAKS)
                fr_g1 = rrf([fh_g1, fb])
                if semantic:
                    dur_g1 = t_score + dur_bm25 + time.perf_counter() - t_g1
                    latencies_g1.append(1000 * dur_g1)
                fields_g1 = {"prior_top1_ok": prior_top1_ok, **diag_top1(fh_g1, fr_g1, corpus, gold_di)}
                ordered = [(name_head_g1, fh_g1), (name_rrf_g1, fr_g1)]
                if semantic:
                    t_sem = time.perf_counter()
                    sem = sem_index.search(sem_encoder.query(q["question"]), lp[pos_dev])
                    mix = interleave(fr_g1, sem)
                    latencies_mix.append(1000 * (dur_g1 + time.perf_counter() - t_sem))
                    ordered.extend([("semantic", sem), ("mix_semantic_g1", mix)])
                for name, wlist in ordered:
                    r = E._base(q, name)
                    r.update(E._metrics_row(wlist, corpus, q, list(BUDGETS), BUDGET))
                    r.update(all_span_metrics(wlist, corpus, q, BUDGETS))
                    doc_fields(r, q, corpus)
                    if name in (name_head_g1, name_rrf_g1):
                        r.update(fields_g1)
                    if semantic:
                        spans = q["answer_char_spans"][:1]
                        cov = E.token_span_coverages([w[:3] for w in wlist[:128]], corpus, gold_di, spans)
                        r["pool128_token_first"] = float(cov[0] >= E.COVERAGE_THRESHOLD)
                    verify_row(r)
                    rows[name].append(r)
                if semantic and (i + 1) % 200 == 0:
                    print(f"{i + 1}/{len(questions)} questions evaluated", flush=True)
    timings["query_latency_ms_p50_ours"] = round(float(np.median(latencies)), 1)
    if semantic:
        for name, meas in (("g1", latencies_g1), ("mix", latencies_mix)):
            sample = meas[10:] or meas
            timings[f"latency_{name}_ms_p50_p95"] = np.percentile(sample, [50, 95]).tolist()
    return rows


def chunk_rows(*, dev, corpus, questions, cache_dir: Path, timings) -> dict[str, list[dict]]:
    """Hybrid chunk_rag baseline (512/64, dense + BM25, RRF, reranker), via ``eval_chunk_rag``."""
    from cr.eval.baselines import chunk_rag as C

    t0 = time.perf_counter()
    chunks = C.build_chunks(corpus, 512, 64)
    emb = C.embed_chunks_cached(corpus, chunks, cache_dir=cache_dir, device=dev)
    sys_rag = C.ChunkRAG(corpus, chunks, emb, device=dev)
    timings["chunk_embedding_s"] = round(time.perf_counter() - t0, 2)
    timings["n_chunks"] = len(chunks)
    # eval_chunk_rag does not return intervals: capture each rank() call
    # (warmup never calls rank, so the i-th recorded output matches the i-th row)
    recorded: list[list] = []
    orig_rank = sys_rag.rank

    def recording_rank(question, language, **kw):
        out = orig_rank(question, language, **kw)
        recorded.append(out)
        return out

    sys_rag.rank = recording_rank
    rows = C.eval_chunk_rag(
        corpus,
        questions,
        sys_rag,
        name="chunk_rag_hybrid",
        hybrid=True,
        rerank=True,
        rerank_format="official",
    )
    if len(rows) != len(questions) or len(recorded) != len(questions):
        raise RuntimeError("eval_chunk_rag: row or rank count mismatch against questions")
    for r, win, q in zip(rows, recorded, questions):
        if r["qid"] != q["qid"]:
            raise RuntimeError("eval_chunk_rag: row order mismatch against questions")
        r.update(all_span_metrics(win, corpus, q, BUDGETS))
        verify_row(r)
    return {"chunk_rag_hybrid": rows}


def bm25_rows(*, corpus, questions, index) -> dict[str, list[dict]]:
    """BM25 over layout blocks: matches ``E.evaluate_bm25``, adding all-span metrics."""
    from cr.train import fast_eval as E

    rows = []
    latencies = []
    for q in questions:
        lang = q.get("language") or q.get("lingua")
        t1 = time.perf_counter()
        win = index.windows(q["question"], lang, max(BUDGETS) + 5)
        latencies.append((time.perf_counter() - t1) * 1000)
        r = E._base(q, "bm25_blocks")
        r.update(E._metrics_row(win, corpus, q, list(BUDGETS), BUDGET))
        r.update(all_span_metrics(win, corpus, q, BUDGETS))
        doc_fields(r, q, corpus)
        r["latency_ms"] = round(latencies[-1], 1)
        verify_row(r)
        rows.append(r)
    return {"bm25_blocks": rows}


def free_gpu(torch) -> None:
    """Models in ``chunk_rag`` are held by ``lru_cache``: without ``cache_clear`` they stay in VRAM."""
    gc.collect()
    try:
        from cr.eval.baselines import chunk_rag as C

        C._model.cache_clear()
        C._tokenizer.cache_clear()
    except ImportError:
        pass
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------


def write_outputs(folder: Path, rows_by_sys: dict[str, list[dict]], summary: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rows in rows_by_sys.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), "utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", required=True, help="directory prepared by prepare_external.py")
    p.add_argument("--name", required=True, help="output dir: runs/2026-11-26-<name>/")
    p.add_argument("--out", type=Path, help="explicit output directory")
    p.add_argument("--semantic", action="store_true", help="add ModernColBERT token search and 1:1 mix")
    p.add_argument("--systems", nargs="*", choices=SYSTEMS, default=list(SYSTEMS))
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--window", type=int, default=32768)
    p.add_argument("--overlap", type=int, default=4096)
    p.add_argument("--max-questions", type=int, default=0, help="0 = all (first N in order)")
    p.add_argument("--cache-dir", default=str(CACHE_DEFAULT))
    p.add_argument("--warmup", action="store_true", help="discarded forward on 8192 random tokens")
    p.add_argument(
        "--prior-oracle",
        action="store_true",
        help="our system: oracle doc prior (gold doc 0, others -50); emits *_prior_oracle rows",
    )
    p.add_argument(
        "--g1",
        action="store_true",
        help="our system: second peak set (radius 48, 300 peaks) on same scores; emits *_g1 rows",
    )
    a = p.parse_args(argv)
    if a.semantic and (not a.g1 or a.prior_oracle or "ours" not in a.systems):
        p.error("--semantic requires --g1, the 'ours' system, and the real prior")
    if a.window <= a.overlap:
        p.error("--window must exceed --overlap")

    priority = _process_priority()  # before loading any model
    print("process priority (observed):", priority, flush=True)
    if priority != "high":
        print("WARNING: timings under non-high priority. OBSERVED PRIORITY: " + priority.upper(), flush=True)

    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.gpu_guard import FREE_MIB_THRESHOLD, GpuBusyError, reject_if_strata_active, status
    from cr.train import data as D
    from cr.train import fast_eval as E
    from final_system import DocBM25

    if a.semantic:
        usage = status()
        mem = usage["gpu_used_mib"]
        if mem is None or mem > FREE_MIB_THRESHOLD or usage["compute_processes"]:
            raise GpuBusyError(f"Semantic index: GPU busy or memory unreadable: {usage}")
    else:
        reject_if_strata_active("eval_external")
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)

    prep = Path(a.prepared).resolve()
    est = prep / "extracted"
    if not est.is_dir():
        est = prep / "estratti"
    q_path = prep / "questions.jsonl"
    if not q_path.is_file():
        q_path = prep / "domande.jsonl"
    questions = D.read_jsonl(q_path)
    if a.max_questions:
        questions = questions[: a.max_questions]
    if not questions:
        raise SystemExit(f"no questions found in {q_path}")
    doc_ids = sorted(d for d in os.listdir(est) if (est / d / "text.txt").is_file())
    missing = {q["doc_id"] for q in questions} - set(doc_ids)
    if missing:
        raise SystemExit(f"question documents missing from {est}: {sorted(missing)[:3]}")
    langs = tuple(sorted({q.get("language") or q.get("lingua") for q in questions}))
    source = None
    prep_sum = prep / "prepare_summary.json"
    if not prep_sum.is_file():
        prep_sum = prep / "riepilogo_preparazione.json"
    if prep_sum.is_file():
        ps = json.loads(prep_sum.read_text("utf-8"))
        source = ps.get("source") or ps.get("sorgente")

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    truncation = D.count_truncated(tok, questions)
    timings: dict = {}

    # ---- corpus: tokenize all documents (including distractors) -------------------------------
    doc_cache = D.DocumentCache(tok, extracted=est, max_in_memory=1)
    doc_token_ids, offsets, excluded, texts = [], [], [], {}
    t_tok = 0.0
    for d in doc_ids:
        t0 = time.perf_counter()
        doc = doc_cache.get(d)
        t_tok += time.perf_counter() - t0
        texts[d] = D.read_text(d, est)
        doc_token_ids.append(doc.ids)
        offsets.append(doc.offsets)
        excluded.append(doc.excluded)
    lim = np.zeros(len(doc_ids) + 1, dtype=np.int64)
    lim[1:] = np.cumsum([len(x) for x in doc_token_ids], dtype=np.int64)
    corpus = E.DevCorpus(
        est, doc_ids, lim, offsets, np.concatenate(excluded) if excluded else np.zeros(0, bool), texts
    )
    timings["tokenization_s"] = round(t_tok, 3)
    n_tok = int(lim[-1])

    # ---- BM25 indexes (CPU), shared across systems -------------------------------------------
    t0 = time.perf_counter()
    pieces = E.block_pieces(corpus, est)
    index = E.BM25Index(corpus, pieces, languages=langs)
    timings["block_bm25_index_s"] = round(time.perf_counter() - t0, 3)
    bmdoc = None
    if "ours" in a.systems:
        t0 = time.perf_counter()
        bmdoc = DocBM25(est)
        timings["doc_bm25_index_s"] = round(time.perf_counter() - t0, 3)

    order = [s for s in SYSTEMS if s in a.systems]
    rows_by_sys: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    errors: dict[str, dict] = {}
    folder = a.out or ROOT / "runs" / f"2026-11-26-{a.name}"

    def build_summary() -> dict:
        return {
            "name": a.name,
            "source": source,
            "metrics_version": "char-union-v2+token-per-span-v1",
            "prepared": str(prep),
            "requested_systems": order,
            "checkpoint": str(a.checkpoint),
            "lam": a.lam,
            "prior_oracle": bool(a.prior_oracle),
            "semantic": bool(a.semantic),
            **({"g1": True} if a.g1 else {}),  # present only with --g1 so flag-off summary stays identical
            "window": a.window,
            "overlap": a.overlap,
            "n_questions": len(questions),
            "n_documents": len(doc_ids),
            "n_corpus_tokens": n_tok,
            "n_block_pieces": len(pieces),
            "query_truncation": truncation,
            "timings_s": timings,
            "process_priority": priority,
            "systems": summaries,
            "errors": errors,
            "note": NOTE,
        }

    for s in order:
        groups = None
        try:
            if s == "ours":
                groups = ours_rows(
                    torch=torch,
                    D=D,
                    E=E,
                    cfg=cfg,
                    tok=tok,
                    corpus=corpus,
                    doc_token_ids=doc_token_ids,
                    questions=questions,
                    index=index,
                    bmdoc=bmdoc,
                    checkpoint=a.checkpoint,
                    lam=a.lam,
                    window=a.window,
                    overlap=a.overlap,
                    warmup=a.warmup,
                    dev=dev,
                    timings=timings,
                    prior_oracle=a.prior_oracle,
                    g1=a.g1,
                    semantic=a.semantic,
                )
            elif s == "chunk_hybrid":
                groups = chunk_rows(
                    dev=dev, corpus=corpus, questions=questions, cache_dir=Path(a.cache_dir), timings=timings
                )
            else:
                groups = bm25_rows(corpus=corpus, questions=questions, index=index)
        except Exception as e:  # OOM or similar: record, free VRAM, continue
            errors[s] = {"type": type(e).__name__, "message": str(e)[:500]}
            print(f"system {s} FAILED: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr, flush=True)
            traceback.print_exc()
        # traceback holds references to tensors: free GPU only after except block exits
        if s != "bm25_blocks":
            free_gpu(torch)
        if groups:
            for name, rows in groups.items():
                rows_by_sys[name] = rows
                summaries[name] = summarize_system(rows)
                print(
                    name,
                    {
                        f"recall@{E._budget_name(b)}": round(summaries[name][f"recall@{E._budget_name(b)}"], 4)
                        for b in BUDGETS
                    },
                    {
                        f"every_span_token@{E._budget_name(b)}": round(
                            summaries[name][f"recall_token_every_span@{E._budget_name(b)}"], 4
                        )
                        for b in BUDGETS
                    },
                    flush=True,
                )
        write_outputs(folder, rows_by_sys, build_summary())
        del groups

    write_outputs(folder, rows_by_sys, build_summary())
    print(json.dumps({k: v for k, v in build_summary().items() if k != "systems"}, ensure_ascii=False, indent=1))
    print("record:", folder, flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
