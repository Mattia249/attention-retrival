"""Offline diagnosis of a trained head on dev: head vs BM25 vs RRF, in-document, by stratum.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/diagnose_indexer.py --name diagnose-indexer-p3l2 \\
      --checkpoint runs/2026-11-25-indexer-p3l2/latest.pt

Systems (same metric as ``cr.train.fast_eval``: >= 50% gold span coverage within budget):
  head, bm25_blocks, rrf (RRF k=60 across the two window lists), head_in_doc / bm25_in_doc
  (restricted to gold doc), oracle_union (head OR bm25: effectively 2x budget).
Budgets: 1K, 2K, 4K, 8K, 12K (12288 = 128 windows of 96 tokens, docs/05 criterion).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BUDGETS = (1024, 2048, 4096, 8192, 12288)
K_RRF = 60
N_HEAD = 150  # head candidate windows (>= 128 + margin)
N_BM25 = 400


def rrf(lists: list[list[tuple]], k: int = K_RRF, n_out: int = 400) -> list[tuple]:
    """Reciprocal Rank Fusion over already-ranked window lists ``(doc, a, b, score)``.

    Every candidate window receives the sum over all lists of ``1 / (k + rank)`` for the
    highest-ranked overlapping window in each list (same text, even with shifted boundaries).
    """
    arr = [
        np.array([(d, x, y) for d, x, y, *_ in lst], dtype=np.int64).reshape(-1, 3)
        for lst in lists
    ]
    items = []
    for li, lst in enumerate(lists):
        for ri, (d, a, b, *_) in enumerate(lst):
            s = 0.0
            for lj, other in enumerate(arr):
                if len(other) == 0:
                    continue
                if lj == li:
                    s += 1.0 / (k + ri + 1)
                    continue
                m = (other[:, 0] == d) & (other[:, 1] < b) & (other[:, 2] > a)
                if m.any():
                    s += 1.0 / (k + int(np.argmax(m)) + 1)
            items.append((-s, li, ri, (d, a, b, s)))
    items.sort(key=lambda t: t[:3])
    seen, out = set(), []
    for _, _, _, w in items:
        if w[:3] in seen:
            continue
        seen.add(w[:3])
        out.append(w)
        if len(out) >= n_out:
            break
    return out


def main(argv=None) -> int:
    import torch

    import cr
    from cr.eval.bootstrap import decide, paired_bootstrap
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.paths import ROOT
    from cr.train import data as D
    from cr.train import fast_eval as E

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--questions", default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    a = p.parse_args(argv)

    reject_if_strata_active("diagnose_indexer")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    questions = D.read_jsonl(a.questions)
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
    hq = E.cached_questions(Path(a.hidden_dir) / "domande.pt", questions)
    if hq is None:
        raise SystemExit("Question cache missing: run cr.train.fast_eval first")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    head.eval()
    dt = E._param_dtype(head)
    keys = E.compute_keys(head, corpus, dev)
    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(corpus.bounds, E.SMOOTHING, dev)
    index = E.BM25Index(corpus, E.block_pieces(corpus))
    doc_len = {d: int(corpus.bounds[i + 1] - corpus.bounds[i]) for i, d in enumerate(doc_ids)}

    rows: dict[str, list[dict]] = {
        k: [] for k in ("head", "bm25_blocks", "rrf", "head_in_doc", "bm25_in_doc", "oracle_union")
    }
    t0 = time.perf_counter()
    with torch.no_grad():
        for n, q in enumerate(questions):
            h, start = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sc = E.token_scores(head, qq[start:].float(), ww[start:].float(), keys)
            sm = E.smooth_scores(sc, valid, lo, hi)
            f_head = E.pick_windows(sm, corpus.bounds, E.WINDOW, N_HEAD)
            di = doc_ids.index(q["doc_id"])
            sm_d = torch.full_like(sm, -math.inf)
            s0, e0 = int(corpus.bounds[di]), int(corpus.bounds[di + 1])
            sm_d[s0:e0] = sm[s0:e0]
            f_head_d = E.pick_windows(sm_d, corpus.bounds, E.WINDOW, N_HEAD)
            lang = q.get("language") or q.get("lingua")
            f_bm = index.windows(q["question"], lang, N_BM25)
            f_bm_d = [w for w in f_bm if w[0] == di]
            f_rrf = rrf([f_head, f_bm])
            for name, wlist in (
                ("head", f_head),
                ("bm25_blocks", f_bm),
                ("rrf", f_rrf),
                ("head_in_doc", f_head_d),
                ("bm25_in_doc", f_bm_d),
            ):
                r = E._base(q, name)
                r.update(E._metrics_row(wlist, corpus, q, list(BUDGETS), 2048))
                spans = q["answer_char_spans"][0]
                r["doc_len"] = doc_len[q["doc_id"]]
                r["rel_pos"] = spans[0] / max(1, len(corpus.texts[q["doc_id"]]))
                rows[name].append(r)
            rh, rb = rows["head"][-1], rows["bm25_blocks"][-1]
            u = E._base(q, "oracle_union")
            for k, v in rh.items():
                if k.startswith(("recall@", "coverage@")) or k in ("recall", "coverage"):
                    u[k] = max(v, rb[k])
            u["doc_len"], u["rel_pos"] = rh["doc_len"], rh["rel_pos"]
            rows["oracle_union"].append(u)
            if (n + 1) % 200 == 0:
                print(f"{n + 1}/{len(questions)}  {time.perf_counter() - t0:.0f}s", flush=True)

    def mean(rs, c):
        return float(np.mean([r[c] for r in rs])) if rs else float("nan")

    keys_r = [f"recall@{E._budget_name(b)}" for b in BUDGETS]
    out: dict = {"n_questions": len(questions), "checkpoint": str(a.checkpoint), "systems": {}}
    print(f"\n{'system':16s} " + " ".join(f"{c[7:]:>7s}" for c in keys_r))
    for name, rs in rows.items():
        out["systems"][name] = {c: mean(rs, c) for c in keys_r}
        print(f"{name:16s} " + " ".join(f"{out['systems'][name][c]:7.3f}" for c in keys_r))

    def stratum(rs_h, rs_b, rs_r, label, sel):
        idx = [i for i, r in enumerate(rs_h) if sel(r)]
        if not idx:
            return None
        row = {"n": len(idx)}
        for name, rs in (("head", rs_h), ("bm25", rs_b), ("rrf", rs_r)):
            row[name] = {c: mean([rs[i] for i in idx], c) for c in ("recall@2K", "recall@12K")}
        print(
            f"  {label:28s} n={len(idx):4d}  2K h/b/r = "
            f"{row['head']['recall@2K']:.3f}/{row['bm25']['recall@2K']:.3f}/{row['rrf']['recall@2K']:.3f}"
            f"   12K h/b/r = {row['head']['recall@12K']:.3f}/{row['bm25']['recall@12K']:.3f}/{row['rrf']['recall@12K']:.3f}"
        )
        return row

    h_, b_, r_ = rows["head"], rows["bm25_blocks"], rows["rrf"]
    out["strata"] = {}
    print("\nBy stratum (head / bm25 / rrf):")
    lengths = np.array([r["doc_len"] for r in h_])
    q1, q2, q3 = np.percentile(lengths, [25, 50, 75])
    spec = [
        ("type=puntuale", lambda r: r["type"] == "puntuale"),
        ("type=tabella", lambda r: r["type"] == "tabella"),
        ("lang=it", lambda r: r["language"] == "it"),
        ("lang=en", lambda r: r["language"] == "en"),
        (f"doc <= {int(q1)} tok", lambda r: r["doc_len"] <= q1),
        (f"doc {int(q1)}-{int(q2)}", lambda r: q1 < r["doc_len"] <= q2),
        (f"doc {int(q2)}-{int(q3)}", lambda r: q2 < r["doc_len"] <= q3),
        (f"doc > {int(q3)}", lambda r: r["doc_len"] > q3),
        ("answer in 1st third", lambda r: r["rel_pos"] < 1 / 3),
        ("answer in 2nd third", lambda r: 1 / 3 <= r["rel_pos"] < 2 / 3),
        ("answer in 3rd third", lambda r: r["rel_pos"] >= 2 / 3),
    ]
    for label, sel in spec:
        out["strata"][label] = stratum(h_, b_, r_, label, sel)

    for name in ("head", "bm25_blocks", "rrf"):
        rg = [r["gold_rank"] for r in rows[name]]
        found = [x for x in rg if x is not None]
        out["systems"][name]["gold_rank_median"] = float(np.median(found)) if found else None
        out["systems"][name]["gold_never_found"] = float(np.mean([x is None for x in rg]))
        out["systems"][name]["gold_within_128"] = float(np.mean([x is not None and x <= 128 for x in rg]))
    print("\nGold rank (first window touching gold span):")
    for name in ("head", "bm25_blocks", "rrf"):
        s = out["systems"][name]
        print(
            f"  {name:14s} median {s['gold_rank_median']}  within 128: {s['gold_within_128']:.3f}"
            f"  never found: {s['gold_never_found']:.3f}"
        )

    print("\nPaired bootstrap (a - b), margin 0.03:")
    out["bootstrap"] = {}
    comparisons = [("head", "bm25_blocks"), ("rrf", "bm25_blocks"), ("rrf", "head")]
    for x, y in comparisons:
        for c in ("recall@2K", "recall@4K", "recall@12K"):
            ra = np.array([r[c] for r in rows[x]])
            rb = np.array([r[c] for r in rows[y]])
            res = paired_bootstrap(ra, rb, 10_000, 0)
            v = decide(res, 0.03)
            out["bootstrap"][f"{x}_vs_{y}@{c[7:]}"] = {
                "diff": res.mean, "ci95": [res.lo, res.hi], "verdict": v,
            }
            print(f"  {x:5s} - {y:12s} {c:10s} {res.mean:+.3f}  [{res.lo:+.3f}, {res.hi:+.3f}]  {v}")

    run_dir = E.write_run(
        a.name, rows, out,
        {"diagnosis": {"budgets": list(BUDGETS), "k_rrf": K_RRF, "n_head": N_HEAD, "n_bm25": N_BM25}},
        meta={"checkpoint": str(a.checkpoint)},
    )
    print("\nrecord:", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
