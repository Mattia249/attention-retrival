"""End-to-end PRODUCTION query latency across corpus sizes (GPU free, high priority).

Identical code path to ``scripts/final_system.py`` (tokenization, 12-layer backbone forward,
head.queries + BM25 document prior, full-corpus scoring + smoothing + NMS peaks, block BM25 + RRF):
only the dev document SUBSET varies (w32k hidden cache). ``DocBM25``, ``log_softmax_prior``, and
``_process_priority`` are imported from ``final_system``.

For each target size: 20 warmup questions (untimed) + 220 measured; p50/p95/p99/mean per stage.
A second pass (same questions) splits stage 4 into scoring / smoothing / peaks to show how each
scales (excluded from end-to-end totals).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/latency_baseline.py [--targets 0.25,0.5,1,2,3.2,0]
(target 0 = full 5.44M-token corpus). Writes runs/2026-11-27-latency-baseline/timings.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import DocBM25, _process_priority, log_softmax_prior  # noqa: E402


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    # linear interpolation percentile (numpy); p95/p99 over 220 points
    return float(np.percentile(np.asarray(s), p))


def summary_stats(v: list[float]) -> dict:
    return {
        "p50": round(pct(v, 50), 2),
        "p95": round(pct(v, 95), 2),
        "p99": round(pct(v, 99), 2),
        "mean": round(float(np.mean(v)), 2),
        "max": round(max(v), 2),
        "n": len(v),
    }


def choose_documents(manifest_docs: dict, target_tokens: int, seed: int) -> list[str]:
    """Deterministic subset: fixed-seed shuffle, greedily adds docs staying <= 1.1x target."""
    ids = sorted(manifest_docs)
    if target_tokens <= 0:
        return ids
    rng = random.Random(seed)
    rng.shuffle(ids)
    tot, out = 0, []
    for d in ids:
        entry = manifest_docs[d]
        n = entry["n_tokens"] if "n_tokens" in entry else entry["n_token"]
        if tot + n <= target_tokens * 1.1:
            out.append(d)
            tot += n
        if tot >= target_tokens * 0.97:
            break
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "runs/2026-11-27-latency-baseline"))
    p.add_argument("--checkpoint", default=str(ROOT / "runs/2026-11-25-indexer-32k/ultimo.pt"))
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--questions", default=str(ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"))
    p.add_argument("--question-cache", default=str(ROOT / "data/hidden/domande-p4-dev1.pt"))
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n", type=int, default=220)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--targets", default="0.25,0.5,1,2,3.2,0", help="million tokens; 0 = full corpus")
    p.add_argument("--seed", type=int, default=20261127)
    a = p.parse_args(argv)

    priority = _process_priority()
    print("process priority (observed):", priority, flush=True)

    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone
    from cr.paths import truncated_dir
    from cr.train import data as D
    from cr.train import fast_eval as E
    from cr.train import hidden as H
    from diagnose_indexer import rrf

    reject_if_strata_active("latency_baseline")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def sync():
        torch.cuda.synchronize()

    all_questions = D.read_jsonl(a.questions)
    hq_all = E.cached_questions(a.question_cache, all_questions)
    if hq_all is None:
        raise SystemExit("question cache missing")
    step = max(1, len(all_questions) // (a.n + a.warmup))
    sample = all_questions[::step][: a.n + a.warmup]
    print("questions in sample:", len(sample), "(warmup", a.warmup, ")", flush=True)

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    tok_ = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    copy_l12 = truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
    bb = Backbone.from_copy(str(copy_l12), device=dev, attn_impl="sdpa")
    t = time.perf_counter()
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    print(f"document BM25 index ({len(bmdoc.docs)} docs): {time.perf_counter() - t:.1f}s", flush=True)

    manifest_raw = H.read_manifest(a.hidden_dir)
    manifest_docs = manifest_raw.get("documents") or manifest_raw.get("documenti")
    results: dict = {
        "process_priority": priority,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint": str(Path(a.checkpoint).relative_to(ROOT)),
        "lam": a.lam,
        "hidden_dir": str(Path(a.hidden_dir).relative_to(ROOT)),
        "n_measured_questions": a.n,
        "n_warmup": a.warmup,
        "configs": [],
    }

    for target_m in [float(x) for x in a.targets.split(",")]:
        doc_ids = choose_documents(manifest_docs, int(target_m * 1e6), a.seed)
        corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
        lim = corpus.bounds
        n_tok = int(lim[-1])
        print(f"\n=== target {target_m}M: {len(doc_ids)} documents, {n_tok} tokens ===", flush=True)
        sync()
        t0 = time.perf_counter()
        keys = E.compute_keys(head, corpus, dev)
        sync()
        t_keys = time.perf_counter() - t0
        valid = torch.from_numpy(~corpus.excluded).to(dev)
        lo, hi = E.smoothing_indices(lim, 15, dev)
        t0 = time.perf_counter()
        index = E.BM25Index(corpus, E.block_pieces(corpus))
        t_bm = time.perf_counter() - t0
        pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
        dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)

        def prior_per_token(question: str):
            lp = log_softmax_prior(bmdoc.scores(question))
            return torch.tensor(lp[pos_dev], dtype=torch.float32, device=dev)[dtok]

        def head_score(qq, ww):
            sc = E.token_scores(head, qq, ww, keys)
            return E.smooth_scores(sc, valid, lo, hi)

        T: dict[str, list[float]] = collections.defaultdict(list)
        S: dict[str, list[float]] = collections.defaultdict(list)

        def run_one(q, record: bool):
            t0 = time.perf_counter()
            ids, start = D.encode_question(tok_, q["question"], D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
            t1 = time.perf_counter()
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(dev)
            h = bb.encode(x)[0]
            sync()
            t2 = time.perf_counter()
            qq, ww = head.queries(h.to(dt))
            qq, ww = qq[start:].float(), ww[start:].float()
            pr = prior_per_token(q["question"])
            sync()
            t3 = time.perf_counter()
            sm = head_score(qq, ww)
            sig = float(sm[valid].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
            fh = E.pick_windows(smp, lim, 96, 150)
            sync()
            t4 = time.perf_counter()
            lang = q.get("language") or q.get("lingua")
            fb = index.windows(q["question"], lang, 400)
            rrf([fh, fb])
            t5 = time.perf_counter()
            if record:
                for k, v in (
                    ("1 query tokenization", t1 - t0),
                    ("2 query backbone forward (12 layers)", t2 - t1),
                    ("3 head.queries + doc BM25 + prior", t3 - t2),
                    ("4 full-corpus scoring + smoothing + peaks", t4 - t3),
                    ("5 block BM25 + RRF", t5 - t4),
                    ("TOTAL end-to-end", t5 - t0),
                ):
                    T[k].append(v * 1e3)

        def sub_stage4(q):
            """Breakdown of stage 4 (scaling diagnostic only)."""
            h = hq_all[q["qid"]]
            qq, ww = head.queries(h[0].to(dev).to(dt))
            qq, ww = qq[h[1] :].float(), ww[h[1] :].float()
            pr = prior_per_token(q["question"])
            sync()
            t0 = time.perf_counter()
            sc = E.token_scores(head, qq, ww, keys)
            sync()
            t1 = time.perf_counter()
            sm = E.smooth_scores(sc, valid, lo, hi)
            sig = float(sm[valid].std())
            smp = torch.where(torch.isinf(sm), sm, sm + a.lam * sig * pr)
            sync()
            t2 = time.perf_counter()
            E.pick_windows(smp, lim, 96, 150)
            sync()
            t3 = time.perf_counter()
            for k, v in (
                ("4a head.score across all tokens", t1 - t0),
                ("4b smoothing + prior + sigma", t2 - t1),
                ("4c NMS peaks (150)", t3 - t2),
            ):
                S[k].append(v * 1e3)

        with torch.no_grad():
            for q in sample[: a.warmup]:
                run_one(q, False)
            for q in sample[a.warmup :]:
                run_one(q, True)
            for q in sample[: a.warmup]:
                sub_stage4(q)
            for q in sample[a.warmup :]:
                sub_stage4(q)
        peak = torch.cuda.max_memory_allocated() / 2**20
        rec = {
            "target_Mtokens": target_m,
            "n_documents": len(doc_ids),
            "corpus_tokens": n_tok,
            "documents": doc_ids,
            "indexing_s": {"head_keys_from_hidden": round(t_keys, 2), "block_bm25_index": round(t_bm, 2)},
            "query_ms": {k: summary_stats(v) for k, v in T.items()},
            "stage4_sub_ms": {k: summary_stats(v[a.warmup :]) for k, v in S.items()},
            "peak_vram_MiB": round(peak, 0),
            "process_priority_end": _process_priority(),
        }
        results["configs"].append(rec)
        tot = rec["query_ms"]["TOTAL end-to-end"]
        print(f"  TOTAL p50/p95/p99 = {tot['p50']}/{tot['p95']}/{tot['p99']} ms", flush=True)
        for k, v in rec["query_ms"].items():
            print(f"    {k:55s} p50 {v['p50']:7.2f}  p95 {v['p95']:7.2f}  p99 {v['p99']:7.2f}", flush=True)
        for k, v in rec["stage4_sub_ms"].items():
            print(f"      {k:53s} p50 {v['p50']:7.2f}  p95 {v['p95']:7.2f}", flush=True)
        del keys, index, corpus
        torch.cuda.empty_cache()
        (out / "timings.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")

    print("\nwrote", out / "timings.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
