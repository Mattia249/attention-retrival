#!/usr/bin/env python
"""GPU verification of blockwise prefill (``cr.model.prefill``): equivalence, downstream, VRAM.

Two modes (both require a free GPU via ``cr.gpu_guard``, aborting if Strata/llama-server runs):

``--mode equivalence`` (default): for each single-window dev document in the read-only
cache ``data/hidden/qwen3.5-0.8b-L12``:
  1. rerun today's monolithic forward (``bb.encode``) and compare to cached hidden states
     to measure the determinism/noise floor (other comparisons are read against THIS);
  2. run blockwise prefill (``--block``, at least 3 blocks) and compare against both the
     cache and today's monolithic forward per token: cosine, max |diff| across channels,
     relative error, aggregated by DISTANCE from block start (a single lost state causes
     a spike right after the boundary);
  3. downstream check: evaluate the dev questions for that document using ``--checkpoint``
     (read-only) on cached vs new hidden states (recall/coverage/gold rank, score
     correlation, peak agreement);
  4. report peak VRAM for blockwise prefill vs monolithic forward.
New hidden states are written ONLY under ``--out-dir`` (never into protected caches).

``--mode large --doc <id>``: blockwise prefill on a very long document (e.g.
``38687e6731abe1a4``, 597,881 tokens): peak VRAM and per-block runtime as a function of
cached tokens, configurable ``--over-limit`` (default ``windows``). ``--max-tokens N``
truncates for a shorter probe. ``--save`` writes hidden states to ``--out-dir``.

Usage::

    python scripts/verify_prefill.py
    python scripts/verify_prefill.py --mode large --doc 38687e6731abe1a4 --over-limit windows
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

HIDDEN_DIR = ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"
DEV_QUESTIONS = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
_CKPT_DIR = ROOT / "runs" / "2026-11-25-indexer-32k"
CHECKPOINT = _CKPT_DIR / ("latest.pt" if (_CKPT_DIR / "latest.pt").is_file() else "ultimo.pt")
_COPY_NAME = "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
COPY_L12 = (
    ROOT / "resources" / "truncated" / _COPY_NAME
    if (ROOT / "resources" / "truncated" / _COPY_NAME).is_file()
    else ROOT / "resources" / "troncati" / _COPY_NAME
)
OUT_DEFAULT = ROOT / "runs" / "2026-11-26-verify-prefill"
# Single-window dev docs (from cache manifest): 126,977 and 109,085 tokens
DEFAULT_DOCS = ["0704eff86e303236", "19e41dc5154176f6"]
MEMORY_FRACTION = 0.9
BINS = [0, 1, 2, 4, 8, 16, 64, 256, 1024, 4096, 1 << 62]  # distance from block start


def strata_processes() -> list[str]:
    out = subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout
    return [r for r in out.splitlines() if "llama-server" in r.lower() or "strata" in r.lower()]


# ---------------------------------------------------------------------------- metrics


def token_metrics(new, ref, *, chunk: int = 16384):
    """``(cos, maxabs, rel)`` per token, numpy float64 [N]; ``new``/``ref`` torch [N, H] (CPU)."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    cos, mx, rel = [], [], []
    for i in range(0, ref.shape[0], chunk):
        a, b = new[i : i + chunk].float(), ref[i : i + chunk].float()
        d = a - b
        cos.append(F.cosine_similarity(a, b, dim=-1).double())
        mx.append(d.abs().amax(dim=-1).double())
        rel.append((d.norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).double())
    cat = lambda x: torch.cat(x).numpy() if x else np.zeros(0)  # noqa: E731
    return cat(cos), cat(mx), cat(rel)


def distance_from_block(n: int, plan: list[tuple[int, int]]):
    import numpy as np

    d = np.empty(n, dtype=np.int64)
    for a, b in plan:
        d[a:b] = np.arange(b - a)
    return d


def table_by_distance(cos, mx, rel, dist) -> list[dict]:
    import numpy as np

    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
        sel = (dist >= lo) & (dist < hi)
        if not sel.any():
            continue
        rows.append(
            {
                "from": lo,
                "to": None if hi >= 1 << 60 else hi,
                "n": int(sel.sum()),
                "mean_1_minus_cos": float(np.mean(1 - cos[sel])),
                "max_1_minus_cos": float(np.max(1 - cos[sel])),
                "mean_maxabs": float(np.mean(mx[sel])),
                "p99_maxabs": float(np.percentile(mx[sel], 99)),
                "max_maxabs": float(np.max(mx[sel])),
                "mean_rel": float(np.mean(rel[sel])),
            }
        )
    return rows


def summarize_metrics(cos, mx, rel) -> dict:
    import numpy as np

    return {
        "mean_cos": float(np.mean(cos)),
        "min_cos": float(np.min(cos)),
        "mean_maxabs": float(np.mean(mx)),
        "max_maxabs": float(np.max(mx)),
        "mean_rel": float(np.mean(rel)),
        "max_rel": float(np.max(rel)),
    }


def print_table(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(
        f"{'dist from block start':>22s} {'n':>8s} {'mean 1-cos':>12s} {'max 1-cos':>10s} "
        f"{'mean maxabs':>13s} {'p99':>8s} {'max':>8s} {'mean rel':>10s}"
    )
    for r in rows:
        interval = f"[{r['from']}, {r['to'] if r['to'] is not None else 'end'})"
        print(
            f"{interval:>22s} {r['n']:8d} {r['mean_1_minus_cos']:12.2e} {r['max_1_minus_cos']:10.2e} "
            f"{r['mean_maxabs']:13.4f} {r['p99_maxabs']:8.4f} {r['max_maxabs']:8.4f} "
            f"{r['mean_rel']:10.2e}"
        )


def peak_ratio(rows: list[dict]) -> float | None:
    """(mean 1-cos for dist < 4) / (mean 1-cos for dist >= 1024): >> 1 means lost state."""
    near = [r for r in rows if r["to"] is not None and r["to"] <= 4]
    far = [r for r in rows if r["from"] >= 1024]
    if not near or not far:
        return None
    nv = sum(r["n"] for r in near)
    nl = sum(r["n"] for r in far)
    mv = sum(r["mean_1_minus_cos"] * r["n"] for r in near) / nv
    ml = sum(r["mean_1_minus_cos"] * r["n"] for r in far) / nl
    return mv / max(ml, 1e-30)


# ---------------------------------------------------------------------------- downstream


def downstream_comparison(head, cfg, doc_id, doc_questions, hq, dir_stored, dir_new, extracted, dev):
    """Recall/coverage on cached vs new hidden states, same head, same questions."""
    import numpy as np
    import torch

    from cr.train import fast_eval as E

    corpus_s = E.DevCorpus.load(dir_stored, [doc_id], extracted)
    corpus_n = E.DevCorpus.load(dir_new, [doc_id], extracted, verify_manifest=False)
    rows_s = E.evaluate(
        head, dir_stored, doc_questions, question_hidden=hq, corpus=corpus_s, device=dev
    )
    rows_n = E.evaluate(
        head, dir_new, doc_questions, question_hidden=hq, corpus=corpus_n, device=dev
    )
    keys = [k for k in rows_s[0] if k.startswith(("recall@", "coverage@"))]
    means = {
        k: {
            "cache": float(np.mean([r[k] for r in rows_s])),
            "new": float(np.mean([r[k] for r in rows_n])),
        }
        for k in keys
    }
    rank_s = [r["gold_rank"] for r in rows_s]
    rank_n = [r["gold_rank"] for r in rows_n]
    same_rank = sum(a == b for a, b in zip(rank_s, rank_n, strict=True))

    # Per-token scores and peaks: correlation and agreement on top-1 / top-5 windows
    dt = E._param_dtype(head)
    keys_s = E.compute_keys(head, corpus_s, dev)
    keys_n = E.compute_keys(head, corpus_n, dev)
    valid = torch.from_numpy(~corpus_s.excluded).to(dev)
    lo, hi = E.smoothing_indices(corpus_s.bounds, E.SMOOTHING, dev)
    corr, max_diff, top1, overlap5 = [], [], [], []
    with torch.no_grad():
        for q in doc_questions:
            h, start = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            qq, ww = qq[start:].float(), ww[start:].float()
            sc_s = E.token_scores(head, qq, ww, keys_s)
            sc_n = E.token_scores(head, qq, ww, keys_n)
            v = valid
            corr.append(float(np.corrcoef(sc_s[v].cpu().numpy(), sc_n[v].cpu().numpy())[0, 1]))
            max_diff.append(float((sc_s - sc_n).abs().max()))
            f_s = E.pick_windows(E.smooth_scores(sc_s, valid, lo, hi), corpus_s.bounds, E.WINDOW, 5)
            f_n = E.pick_windows(E.smooth_scores(sc_n, valid, lo, hi), corpus_s.bounds, E.WINDOW, 5)
            top1.append(float(f_s[0][1] == f_n[0][1]) if f_s and f_n else 0.0)
            tok_s = {t for _, a, b, *_ in f_s for t in range(a, b)}
            tok_n = {t for _, a, b, *_ in f_n for t in range(a, b)}
            overlap5.append(len(tok_s & tok_n) / max(1, len(tok_s | tok_n)))
    return {
        "n_questions": len(doc_questions),
        "means": means,
        "same_gold_rank": f"{same_rank}/{len(doc_questions)}",
        "mean_score_corr": float(np.mean(corr)),
        "min_score_corr": float(np.min(corr)),
        "max_score_diff": float(np.max(max_diff)),
        "same_top1_peak": float(np.mean(top1)),
        "mean_top5_window_iou": float(np.mean(overlap5)),
    }


# ---------------------------------------------------------------------------- modes


def _resolve_checkpoint(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_dir():
        cand = p / "latest.pt"
        return cand if cand.is_file() else (p / "ultimo.pt")
    return p


def mode_equivalence(a, bb, tok, cfg, dev) -> dict:
    import numpy as np
    import torch

    from cr.indexer.head import IndexerHead
    from cr.model import prefill as PF
    from cr.train import data as D
    from cr.train import fast_eval as E
    from cr.train import hidden as H

    out_dir = Path(a.out_dir)
    manifest_raw = H.read_manifest(a.hidden_dir)
    manifest = manifest_raw.get("documents") or manifest_raw.get("documenti", {})
    questions = D.read_jsonl(a.questions)
    cache = D.DocumentCache(tok, extracted=a.extracted)

    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(_resolve_checkpoint(a.checkpoint), map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    head.eval()

    report: dict = {"documents": {}, "block": a.block}
    for d in a.doc:
        entry = manifest.get(d)
        n_win = (
            entry.get("n_windows")
            if entry and "n_windows" in entry
            else (entry.get("n_finestre") if entry else None)
        )
        if entry is None or n_win != 1:
            raise SystemExit(
                f"{d}: not a single-window document in cache ({n_win})"
            )
        doc = cache.get(d)
        n = len(doc.ids)
        n_cached = entry.get("n_tokens") if "n_tokens" in entry else entry.get("n_token")
        if n != n_cached:
            raise SystemExit(
                f"{d}: {n} tokens now vs {n_cached} in cache: tokenization mismatch"
            )
        off_cache = H.read_offsets(a.hidden_dir, d)
        if not np.array_equal(off_cache, doc.offsets):
            raise SystemExit(f"{d}: offsets differ from cache")
        stored = H.to_torch_bf16(H.read_hidden(a.hidden_dir, d))  # bf16 CPU
        rep_doc: dict = {"n_tokens": n}
        print(f"\n=== {d}: {n} tokens ===", flush=True)

        # 1) Today's monolithic forward: noise / determinism baseline
        single = None
        if not a.no_single:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            x = torch.from_numpy(doc.ids.astype(np.int64)).unsqueeze(0).to(dev)
            single = bb.encode(x)[0].cpu()
            torch.cuda.synchronize()
            rep_doc["single_forward"] = {
                "seconds": round(time.perf_counter() - t0, 1),
                "peak_MiB": round(torch.cuda.max_memory_allocated() / 2**20),
            }
            del x
            torch.cuda.empty_cache()
            c, m, r = token_metrics(single, stored)
            rep_doc["single_vs_cache"] = summarize_metrics(c, m, r)
            print(
                "single forward today vs cache:",
                json.dumps(rep_doc["single_vs_cache"]),
                "| peak",
                rep_doc["single_forward"]["peak_MiB"],
                "MiB",
                flush=True,
            )

        # 2) Blockwise prefill
        torch.cuda.empty_cache()
        h, stats = PF.encode_blocks_with_stats(
            bb, doc.ids, block=a.block, attention=a.attention, over_limit="error"
        )
        rep_doc["prefill"] = stats.to_dict()
        print(
            f"prefill: {stats.n_blocks} blocks of {a.block}, {stats.seconds:.1f} s, "
            f"peak {stats.peak_MiB:.0f} MiB, attention {stats.attention}",
            flush=True,
        )
        if stats.n_blocks < 3:
            print("WARNING: fewer than 3 blocks, test is weak (lower --block)")
        plan = PF.block_plan(n, a.block)
        dist = distance_from_block(n, plan)
        for name, ref in (("cache", stored), ("single_forward", single)):
            if ref is None:
                continue
            c, m, r = token_metrics(h, ref)
            rows = table_by_distance(c, m, r, dist)
            rep_doc[f"prefill_vs_{name}"] = {
                "summary": summarize_metrics(c, m, r),
                "by_distance": rows,
                "peak_ratio": peak_ratio(rows),
            }
            print(f"\nprefill vs {name}: {json.dumps(summarize_metrics(c, m, r))}")
            print_table(f"by distance from block start (vs {name})", rows)
            print(f"peak ratio (1-cos near/far): {peak_ratio(rows)}")
            # Worst block boundaries
            block_c = {}
            for k, (x0, x1) in enumerate(plan[1:], 1):
                s = slice(x0, min(x0 + 8, x1))
                block_c[k] = float(np.mean(1 - c[s]))
            worst = sorted(block_c.items(), key=lambda kv: -kv[1])[:3]
            rep_doc[f"prefill_vs_{name}"]["worst_boundaries"] = worst
            print("worst boundaries (block index, mean 1-cos of first 8 tokens):", worst)

        # 3) Downstream check: write ONLY to verification directory
        dir_new = out_dir / f"hidden-b{a.block}"
        dir_new.mkdir(parents=True, exist_ok=True)
        H.write_npy_atomic(dir_new / f"{d}.npy", H.from_torch_bf16(h.to(torch.bfloat16)))
        H.write_npy_atomic(dir_new / f"{d}.offsets.npy", doc.offsets.astype(np.int32))
        doc_qs = [q for q in questions if q["doc_id"] == d]
        if a.max_questions:
            doc_qs = doc_qs[: a.max_questions]
        q_cache = Path(a.hidden_dir) / "questions.pt"
        if not q_cache.is_file() and (Path(a.hidden_dir) / "domande.pt").is_file():
            q_cache = Path(a.hidden_dir) / "domande.pt"
        hq = E.cached_questions(q_cache, doc_qs)  # read-only
        if hq is None:
            print("question cache missing: skipping downstream check")
        elif doc_qs:
            rep_doc["downstream"] = downstream_comparison(
                head, cfg, d, doc_qs, hq, a.hidden_dir, dir_new, a.extracted, dev
            )
            print("\ndownstream (cache vs new):", json.dumps(rep_doc["downstream"], indent=1), flush=True)
        report["documents"][d] = rep_doc
        del h, stored, single
        torch.cuda.empty_cache()
    return report


def mode_large(a, bb, tok, dev) -> dict:
    import torch

    from cr.model import prefill as PF
    from cr.train import data as D
    from cr.train import hidden as H

    d = a.doc[0]
    cache = D.DocumentCache(tok, extracted=a.extracted)
    doc = cache.get(d)
    ids = doc.ids[: a.max_tokens] if a.max_tokens else doc.ids
    print(
        f"{d}: {len(ids)} tokens (of {len(doc.ids)}), block {a.block}, "
        f"over_limit={a.over_limit}",
        flush=True,
    )
    torch.cuda.empty_cache()
    h, stats = PF.encode_blocks_with_stats(
        bb,
        ids,
        block=a.block,
        attention=a.attention,
        over_limit=a.over_limit,
        max_window=a.max_window,
        overlap=a.overlap,
        progress=lambda f, t: print(f"  block {f}/{t}", flush=True) if f % 8 == 0 else None,
    )
    s = stats.to_dict(detail=True)
    n_b = len(stats.block_seconds)
    print(
        f"\n{len(ids)} tokens, {stats.n_blocks} blocks, {stats.n_streams} streams, "
        f"{stats.seconds:.1f} s ({len(ids) / stats.seconds:.0f} tok/s), "
        f"peak {stats.peak_MiB:.0f} MiB, attention {stats.attention}"
    )
    if n_b >= 3:
        k = [0, n_b // 2, n_b - 1]
        print(
            "block (cached tokens -> seconds, peak MiB):",
            [
                (stats.block_tokens[i], stats.block_seconds[i], stats.block_peak_MiB[i])
                for i in k
            ],
        )
    if a.save:
        out = Path(a.out_dir) / "hidden-large"
        out.mkdir(parents=True, exist_ok=True)
        H.write_npy_atomic(out / f"{d}.npy", H.from_torch_bf16(h))
        print("hidden states written to", out)
    return {"doc": d, "n_tokens": len(ids), "over_limit": a.over_limit, "stats": s}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode", choices=("equivalence", "large"), default="equivalence")
    p.add_argument("--doc", nargs="*", default=None, help=f"default {DEFAULT_DOCS} (equivalence)")
    p.add_argument("--block", type=int, default=8192)
    p.add_argument("--attention", choices=("auto", "sdpa", "manual", "native"), default="auto")
    p.add_argument(
        "--hidden-dir", default=str(HIDDEN_DIR), help="reference cache to compare against (READ-ONLY)"
    )
    p.add_argument("--questions", default=str(DEV_QUESTIONS))
    p.add_argument("--checkpoint", default=str(CHECKPOINT))
    p.add_argument("--copy", default=str(COPY_L12))
    p.add_argument("--out-dir", default=str(OUT_DEFAULT))
    p.add_argument("--extracted", default=None)
    p.add_argument("--no-single", action="store_true", help="skip today's monolithic forward")
    p.add_argument("--max-questions", type=int, default=0, help="0 = all questions for the doc")
    p.add_argument(
        "--over-limit", choices=("error", "extrapolate", "windows"), default="windows"
    )
    p.add_argument("--max-window", type=int, default=262144)
    p.add_argument("--overlap", type=int, default=32768)
    p.add_argument("--max-tokens", type=int, default=0, help="(large) truncate document length")
    p.add_argument("--save", action="store_true", help="(large) write hidden states to disk")
    a = p.parse_args(argv)
    if a.doc is None:
        a.doc = ["38687e6731abe1a4"] if a.mode == "large" else list(DEFAULT_DOCS)

    out_dir = Path(a.out_dir).resolve()
    for protected in (HIDDEN_DIR, ROOT / "data" / "hidden" / "train51-qwen3.5-0.8b-L12"):
        if protected.resolve() in (out_dir, *out_dir.parents):
            print(f"{out_dir}: inside a protected pipeline cache; choose another --out-dir")
            return 5

    from cr.gpu_guard import reject_if_strata_active

    found = strata_processes()
    if found:
        print("Strata/llama-server running: no GPU jobs allowed.\n" + "\n".join(found))
        return 3
    reject_if_strata_active("verify_prefill.py")

    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.model.backbone import Backbone

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    bcfg = cfg.backbone
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    tok = AutoTokenizer.from_pretrained(bcfg.model, revision=bcfg.revision, local_files_only=True)
    bb = Backbone.from_copy(a.copy, device=dev, attn_impl="sdpa")
    print(f"backbone L={bb.L} loaded; GPU {torch.cuda.get_device_name(0)}", flush=True)

    report = (
        mode_equivalence(a, bb, tok, cfg, dev)
        if a.mode == "equivalence"
        else mode_large(a, bb, tok, dev)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"report-{a.mode}.json"
    f.write_text(json.dumps(report, indent=1, ensure_ascii=False), "utf-8")
    print("\nreport:", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
