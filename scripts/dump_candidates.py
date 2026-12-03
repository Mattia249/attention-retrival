"""Dump final-system candidates for offline CPU analysis: one JSONL row per question.

Matches ``final_system`` logic (same checkpoints, hidden cache, ``lam``, ``pick_windows``, block
BM25, production RRF) while serializing candidates and diagnostics instead of timing metrics.

Writes to ``runs/2026-11-26-<name>/``:
  candidates.jsonl  per-question ``sig``, ``lp`` (dev doc log-prior), ``head``, ``bm25``,
                    ``rrf``, ``gold``, and ``diag``
  meta.json         parameters, version, and ``recall_rrf_prior_check``

Each window is ``[doc, a, b, score, c0, c1]`` where ``a``/``b`` are global corpus token indices
and ``c0``/``c1`` are document-local character offsets in ``text.txt``.

Usage (GPU free, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/dump_candidates.py --name dump-p2r1 [--limit 20]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_indexer import rrf  # noqa: E402
from final_system import DocBM25, _process_priority, log_softmax_prior  # noqa: E402

VERSION = "dump_candidates-v1"
RUN_DATE = "2026-11-26"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
WINDOW = 96
N_BM25 = 400
DEFAULT_QUESTIONS = ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"
DEFAULT_HIDDEN = ROOT / "data/hidden/qwen3.5-0.8b-L12-w32k"
DEFAULT_CHECKPOINT = ROOT / "runs/2026-11-25-indexer-32k/ultimo.pt"
NOTE = (
    "c0/c1 are DOCUMENT-local char offsets (in that document's text.txt), not concatenated corpus "
    "offsets; a/b are global tokens (bounds[d] + local token). 'head' is the n_head prefix of the "
    "long n_diag_peaks list; 'rrf' is production rrf([head[:{n_prod}], bm25]). With --limit the "
    "full corpus index is preserved and checks cover only the first n_questions."
)


def _chars(corpus, d: int, a: int, b: int) -> tuple[int, int]:
    """Document-local character span ``[c0, c1)`` for global tokens ``[a, b)``."""
    s = int(corpus.bounds[d])
    off = corpus.offsets[d]
    return int(off[a - s, 0]), int(off[b - s - 1, 1])


def _windows_json(corpus, windows, decimals: int = 5) -> list[list]:
    """Serialize ``(doc, a, b, score, ...)`` windows as ``[doc, a, b, score, c0, c1]``."""
    out = []
    for d, a, b, v, *_ in windows:
        c0, c1 = _chars(corpus, int(d), int(a), int(b))
        out.append([int(d), int(a), int(b), round(float(v), decimals), c0, c1])
    return out


def _gold_distance(corpus, windows, di: int, cs: int, ce: int) -> int | None:
    """Minimum char distance between gold span ``[cs, ce)`` and windows on doc ``di``."""
    dist = None
    for d, a, b, *_ in windows:
        if int(d) != di:
            continue
        c0, c1 = _chars(corpus, int(d), int(a), int(b))
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def _max_finite(t) -> float | None:
    fin = t[t.isfinite()]
    return float(fin.max()) if fin.numel() else None


def _r5(x: float | None) -> float | None:
    return None if x is None else round(float(x), 5)


def select_radius_windows(sm, bounds: np.ndarray, window: int, radius: int, n_max: int):
    """Peak selection with configurable suppression ``radius`` (tokens) around each peak."""
    import torch

    sm = sm.clone()
    lim = bounds.tolist()
    out = []
    for _ in range(n_max):
        p = int(torch.argmax(sm))
        v = float(sm[p])
        if v == -math.inf:
            break
        d = bisect_right(lim, p) - 1
        s, e = lim[d], lim[d + 1]
        a = min(max(p - window // 2, s), max(s, e - window))
        out.append((d, a, min(a + window, e), v))
        sm[max(p - radius + 1, s) : min(p + radius, e)] = -math.inf
    return out


def main(argv: list[str] | None = None) -> int:
    """Dump ``final_system`` candidates for every dev question."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    p.add_argument("--hidden-dir", default=str(DEFAULT_HIDDEN))
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--prior-corpus-only", action="store_true", help="compute DocBM25 only over queried docs")
    p.add_argument("--question-cache", default=None, help="default: <hidden-dir>/domande.pt")
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n-head", type=int, default=400, help="head peaks saved in 'head'")
    p.add_argument("--n-diag-peaks", type=int, default=1000, help="long peak list length for diagnostics")
    p.add_argument("--n-prod", type=int, default=150, help="head prefix length fed into production RRF")
    p.add_argument("--nms-radius", type=int, default=WINDOW, help="suppression radius (tokens) around peaks")
    p.add_argument("--limit", type=int, default=None, help="only first N questions (full index retained)")
    args = p.parse_args(argv)
    if args.question_cache is None:
        args.question_cache = str(Path(args.hidden_dir) / "domande.pt")
    if args.n_prod < 1:
        p.error("--n-prod must be >= 1")
    if args.n_diag_peaks < args.n_prod:
        p.error(f"--n-diag-peaks must be >= --n-prod ({args.n_prod})")
    if not 1 <= args.n_head <= args.n_diag_peaks:
        p.error("--n-head must be between 1 and --n-diag-peaks")
    if args.nms_radius < 1:
        p.error("--nms-radius must be >= 1")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")

    t_start = time.perf_counter()
    priority = _process_priority()
    print("process priority:", priority, flush=True)
    if priority != "high":
        print("WARNING: non-high priority. OBSERVED: " + priority.upper(), flush=True)

    import torch

    import cr
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.train import data as D
    from cr.train import fast_eval as E

    reject_if_strata_active("dump_candidates")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    dev = "cuda"

    questions = D.read_jsonl(args.questions)
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(args.hidden_dir, doc_ids)
    lim = corpus.bounds
    n_tok = int(lim[-1])
    hq = E.cached_questions(Path(args.question_cache), questions)
    if hq is None:
        raise SystemExit("Question cache missing: run cr.train.fast_eval first")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)

    keys = E.compute_keys(head, corpus, dev)
    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(lim, E.SMOOTHING, dev)
    index = E.BM25Index(corpus, E.block_pieces(corpus))
    bmdoc = DocBM25(ROOT / "data" / "extracted", doc_ids if args.prior_corpus_only else None)
    pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    pieces_ord = [index.pieces[i] for i in index.order]
    p_doc = np.array([x[0] for x in pieces_ord], dtype=np.int64)
    p_a = np.array([x[1] for x in pieces_ord], dtype=np.int64)
    p_b = np.array([x[2] for x in pieces_ord], dtype=np.int64)
    recall_keys = [f"recall@{E._budget_name(b)}" for b in BUDGETS]

    def head_score(qq, ww):
        sc = E.token_scores(head, qq, ww, keys)
        return E.smooth_scores(sc, valid, lo, hi)

    verified = False

    def dump_question(q: dict) -> tuple[dict, dict]:
        nonlocal verified
        h, ini = hq[q["qid"]]
        qq, ww = head.queries(h.to(dev).to(dt))
        sm = head_score(qq[ini:].float(), ww[ini:].float())
        sig = float(sm[valid].std())
        lp = log_softmax_prior(bmdoc.scores(q["question"]))[pos_dev]
        prior = torch.tensor(lp, dtype=torch.float32, device=dev)[dtok]
        smp = torch.where(torch.isinf(sm), sm, sm + args.lam * sig * prior)
        if not verified:
            ref = E.pick_windows(smp, lim, WINDOW, args.n_diag_peaks)
            copy = select_radius_windows(smp, lim, WINDOW, WINDOW, args.n_diag_peaks)
            if copy != ref:
                raise RuntimeError("select_radius_windows with radius == window diverges from fast_eval")
            verified = True
        fh_diag = select_radius_windows(smp, lim, WINDOW, args.nms_radius, args.n_diag_peaks)
        fh = fh_diag[: args.n_prod]
        lang = q.get("language") or q.get("lingua")
        fb = index.windows(q["question"], lang, N_BM25)
        rrf_list = rrf([fh, fb])

        di = doc_idx[q["doc_id"]]
        s = int(lim[di])
        span0 = q["answer_char_spans"][0]
        cs, ce = int(span0[0]), int(span0[1])
        sp = D.span_to_tokens(corpus.offsets[di], cs, ce)
        t0, t1 = (None, None) if sp is None else (s + int(sp[0]), s + int(sp[1]))

        sm_max = smp_max = None
        if t0 is not None:
            sm_max = _max_finite(sm[t0:t1])
            smp_max = _max_finite(smp[t0:t1])
        above = beyond = None
        if smp_max is not None:
            above = sum(1 for x in fh_diag if x[3] > smp_max)
            beyond = above == args.n_diag_peaks
        head_rank = None
        for i, x in enumerate(fh_diag, 1):
            if E.gold_coverage([(int(x[0]), int(x[1]), int(x[2]))], corpus, di, [(cs, ce)]) > 0:
                head_rank = i
                break

        sc = index.indexes[lang].get_scores(q["question"]) if hasattr(index, "indexes") else index.indici[lang].punteggi(q["question"])
        if len(sc) != len(p_doc):
            raise RuntimeError("BM25: scores and pieces misaligned")
        bm_n_pos = int(np.count_nonzero(sc > 0))
        bm_score = bm_rank = None
        if t0 is not None:
            gold_pieces = np.flatnonzero((p_doc == di) & (p_a < t1) & (p_b > t0))
            if gold_pieces.size:
                bm_score = float(sc[gold_pieces].max())
                if bm_score > 0:
                    bm_rank = 1 + int(np.count_nonzero(sc > bm_score))

        prior_rank = 1 + int(np.count_nonzero(lp > lp[di]))
        prior_top1 = bool(int(np.argmax(lp)) == di)

        rec = E._metrics_row(rrf_list, corpus, q, list(BUDGETS), 2048)
        recall = {k: float(rec[k]) for k in recall_keys}

        row = {
            "qid": q["qid"],
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lang": lang,
            "di": di,
            "sig": _r5(sig),
            "lp": [round(float(x), 4) for x in lp],
            "head": _windows_json(corpus, fh_diag[: args.n_head]),
            "bm25": _windows_json(corpus, fb),
            "rrf": _windows_json(corpus, rrf_list, decimals=9),
            "gold": {
                "d": di,
                "cs": cs,
                "ce": ce,
                "t0": t0,
                "t1": t1,
                "spans": [[int(x), int(y)] for x, y in q["answer_char_spans"]],
            },
            "diag": {
                "head_gold_sm_max": _r5(sm_max),
                "head_gold_smp_max": _r5(smp_max),
                "head_gold_peaks_above": above,
                "head_gold_beyond_list": beyond,
                "head_gold_rank": head_rank,
                "bm25_gold_score": _r5(bm_score),
                "bm25_gold_rank": bm_rank,
                "bm25_n_positive": bm_n_pos,
                "dist_cand_head150": _gold_distance(corpus, fh, di, cs, ce),
                "dist_cand_bm25": _gold_distance(corpus, fb, di, cs, ce),
                "dist_cand_rrf": _gold_distance(corpus, rrf_list, di, cs, ce),
                "dist_ret_2K": _gold_distance(corpus, E.apply_budget(rrf_list, 2048), di, cs, ce),
                "dist_ret_12K": _gold_distance(corpus, E.apply_budget(rrf_list, 12288), di, cs, ce),
                "prior_gold_doc_rank": prior_rank,
                "prior_top1_ok": prior_top1,
            },
        }
        return row, recall

    todo = questions if args.limit is None else questions[: args.limit]
    run_dir = ROOT / "runs" / f"{RUN_DATE}-{args.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    sums = {k: 0.0 for k in recall_keys}
    with torch.no_grad():
        with (run_dir / "candidates.jsonl").open("w", encoding="utf-8") as f:
            for n, q in enumerate(todo, 1):
                row, recall = dump_question(q)
                for k in recall_keys:
                    sums[k] += recall[k]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    f.flush()
                    print(f"{n}/{len(todo)}  {time.perf_counter() - t_start:.0f}s", flush=True)

    n_done = len(todo)
    check = {k: round(v / n_done, 5) for k, v in sums.items()} if n_done else None
    print("recall rrf_prior check (mean):", check, flush=True)
    meta = {
        "name": args.name,
        "version": VERSION,
        "questions": args.questions,
        "n_questions": n_done,
        "n_questions_total": len(questions),
        "limit": args.limit,
        "doc_ids": doc_ids,
        "bounds": lim.tolist(),
        "lam": args.lam,
        "window": WINDOW,
        "n_prod": args.n_prod,
        "nms_radius": args.nms_radius,
        "n_bm25": N_BM25,
        "n_head": args.n_head,
        "n_diag_peaks": args.n_diag_peaks,
        "checkpoint": str(args.checkpoint),
        "prior_corpus_only": args.prior_corpus_only,
        "n_prior_docs": len(bmdoc.docs),
        "hidden_dir": str(args.hidden_dir),
        "process_priority": priority,
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "recall_rrf_prior_check": check,
        "note": NOTE.format(n_prod=args.n_prod),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("record:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
