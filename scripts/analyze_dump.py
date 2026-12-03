"""Offline candidate dump analysis (CPU only, no torch, no GPU).

Reads ``runs/2026-11-26-<dump>/candidates.jsonl`` (or legacy ``candidati.jsonl``) +
``meta.json`` (produced by ``scripts/dump_candidates.py``) and, for each dump, computes:

  A) sanity check: the saved RRF list is reproduced by ``weighted_rrf`` (1:1 weights,
     k=60, head[:150] and bm25[:400]) and metrics match ``cr.train.fast_eval``;
  B) miss taxonomy at 2K and 12K (why gold is absent from returned tokens);
  C) fusion variants (weights, k, list lengths) and returned-window expansions;
  D) 2-block document validation, with gain vs V0 and document-cluster bootstrap CI;
  E) V7: per-type head:bm25 weight ratio chosen on the opposite block (out-of-fold);
  F) stopping rule on the maximum 2K gain;
  G) pre-registered families (R1, R2/R2b, and G1 when paired with a G1 dump).

Output: ``<out>/results.json`` (one block per dump) and summary tables printed to stdout.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/analyze_dump.py --dump dump-p2r1-w32k dump-lunadev-w32k
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402

RUN_DATE = "2026-11-26"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = [E._budget_name(b) for b in BUDGETS]  # 1K 2K 4K 8K 12K
IB2K, IB12K = 1, 4  # indices of 2K and 12K in BUDGETS
THRESHOLD = E.COVERAGE_THRESHOLD
NEAR_RETURN_DIST = 400  # characters: category 1 threshold
LONG_LIST_RANK = 1000  # head peaks / diagnostic windows for categories 3-5

# Fusion variants: weights (head, bm25), k, head length, bm25 length.
RRF_VARIANTS = {
    "V0": dict(weights=(1.0, 1.0), k=60, nh=150, nb=400),
    "V1": dict(weights=(1.0, 0.5), k=60, nh=150, nb=400),
    "V2": dict(weights=(1.0, 2.0), k=60, nh=150, nb=400),
    "V3": dict(weights=(1.0, 1.0), k=30, nh=150, nb=400),
    "V4": dict(weights=(1.0, 1.0), k=120, nh=150, nb=400),
    "V5": dict(weights=(1.0, 1.0), k=60, nh=400, nb=400),
    "V6": dict(weights=(1.0, 1.0), k=60, nh=150, nb=100),
}
# Expansions of the V0 returned list: (back, forward) in tokens before apply_budget.
EXPANSIONS = {
    "X1": (0, 48),
    "X2": (0, 96),
    "X3": (24, 48),
    "X4": (48, 48),
    "X5": (0, 192),
}
# Head shifts (tokens), BM25 unchanged: S = weighted_rrf 1:1 k=60 on shifted head[:150]
# and bm25[:400]. Windows preserve their length (budget unchanged).
HEAD_SHIFTS = {"S1": 16, "S2": 32, "S3": -16}
# Pre-registered families (coordinator). R1: BM25 reordered with document prior. R2 and R2b:
# head-derived document routing prior (R2b subtracts the BM25 prior first). G1: dump head
# with NMS radius 48, head[:300]. INFO_G1: head[:150] and head[:400] of the same dump, info only.
FAMILIES = {"R1": ["R1"], "R2": ["R2", "R2b"], "G1": ["G1"]}
INFO_G1 = ["G1i150", "G1i400"]
# Rows computed per question (cov/ntok): saved dump list, V0..V6, X1..X5, S1..S3,
# families R1/R2/R2b/G1 and info G1 (G1 rows are empty if no G1 dump is supplied).
COMPUTED_NAMES = [
    "SAVED",
    *RRF_VARIANTS,
    *EXPANSIONS,
    *HEAD_SHIFTS,
    "R1",
    "R2",
    "R2b",
    "G1",
    *INFO_G1,
]
VARIANT_ORDER = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", *EXPANSIONS, *HEAD_SHIFTS]
DESCRIPTIONS = {
    "V0": "baseline RRF 1:1 k=60 head[:150] bm25[:400]",
    "V1": "weights head:bm25 = 1:0.5",
    "V2": "weights head:bm25 = 1:2",
    "V3": "k=30",
    "V4": "k=120",
    "V5": "head[:400]",
    "V6": "bm25[:100]",
    "V7": "per-type weights (out-of-fold)",
    "X1": "expand back 0, forward 48",
    "X2": "expand back 0, forward 96",
    "X3": "expand back 24, forward 48",
    "X4": "expand back 48, forward 48",
    "X5": "expand back 0, forward 192",
    "S1": "head[:150] +16 tokens, RRF 1:1 k=60, BM25 unchanged",
    "S2": "head[:150] +32 tokens, RRF 1:1 k=60, BM25 unchanged",
    "S3": "head[:150] -16 tokens (negative control), RRF 1:1 k=60",
    "R1": "BM25[:400] reordered by score + 0.5*std*lp[doc], RRF 1:1 k=60, head[:150] unchanged",
    "R2": "head[:150] reordered by v + 0.5*sig*lpH[doc] (head routing), BM25 unchanged",
    "R2b": "like R2, but BM25 prior subtracted first: (v-0.5*sig*lp) + 0.5*sig*lpH",
    "G1": "NMS 48 dump: head[:300] from G1 dump, BM25 unchanged, RRF 1:1 k=60",
    "G1i150": "info: head[:150] from G1 dump (NMS 48), RRF 1:1 k=60",
    "G1i400": "info: head[:400] from G1 dump (NMS 48), RRF 1:1 k=60",
}
# V7 ratios (head:bm25 weights) and the variant implementing each.
# Order also breaks ties: 1:1 wins.
V7_RATIOS = [("1:1", "V0"), ("1:2", "V2"), ("1:0.5", "V1")]

CATEGORIES = [
    "1_near_returned",
    "2_candidate_not_returned",
    "3_gold_outside_head_ok",
    "4_gold_outside_bm25_ok",
    "5_both_weak",
    "6_other",
]
DISTANCE_BUCKETS = ("0", "(0,200]", "(200,400]", "(400,1000]", ">1000", "no window in doc")


@dataclass
class CorpusStub:
    """Minimal corpus view needed by ``E.apply_budget`` and ``E.gold_coverage``."""

    bounds: np.ndarray  # int64 [n_doc + 1]
    offsets: list  # per document, int32 [N, 2] char spans


_CTX: CorpusStub | None = None


def _set_context(corpus: CorpusStub) -> None:
    global _CTX
    _CTX = corpus


# ---------------------------------------------------------------------------
# Vectorized weighted RRF: same sum order, tie-breaking, and deduplication
# as scripts/diagnose_indexer.rrf, with per-list weights.
# ---------------------------------------------------------------------------


def weighted_rrf(
    lists: list[np.ndarray], weights: tuple[float, ...], k: int = 60, n_out: int = 400
) -> np.ndarray:
    """Weighted RRF over ``[doc, a, b]`` window lists (int64, rank order).

    For each list ``j``, each window receives ``weights[j] / (k + rank)`` from the
    highest-ranked overlapping window in that list (its own list uses its own rank).
    Sorted by descending score, then lower list index, then rank. Exact duplicates are
    removed (first occurrence kept). Returns ``[<=n_out, 3]`` int64.
    """
    lengths = [len(lst) for lst in lists]
    if sum(lengths) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    all_win = np.concatenate([lst.reshape(-1, 3) for lst in lists], axis=0)
    list_idx = np.concatenate([np.full(n, j, dtype=np.int64) for j, n in enumerate(lengths)])
    rank_idx = np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])
    score = np.zeros(len(all_win), dtype=np.float64)
    win_d, win_a, win_b = all_win[:, 0:1], all_win[:, 1:2], all_win[:, 2:3]
    for lj, arr in enumerate(lists):
        if len(arr) == 0:
            continue
        arr = arr.reshape(-1, 3)
        overlaps = (win_d == arr[None, :, 0]) & (arr[None, :, 1] < win_b) & (arr[None, :, 2] > win_a)
        first = overlaps.argmax(axis=1)
        has_hit = overlaps.any(axis=1)
        other_term = np.where(has_hit, 1.0 / (k + first + 1), 0.0)
        term = np.where(list_idx == lj, 1.0 / (k + rank_idx + 1), other_term)
        score += weights[lj] * term
    order = np.lexsort((rank_idx, list_idx, -score))
    ordered = all_win[order]
    _, first_occ = np.unique(ordered, axis=0, return_index=True)
    kept = np.sort(first_occ)[:n_out]
    return ordered[kept]


def expand_windows(win_arr: np.ndarray, back: int, forward: int, bounds: np.ndarray) -> np.ndarray:
    """Expand each ``[a, b)`` window to ``[max(doc_start, a-back), min(doc_end, b+forward))``."""
    d = win_arr[:, 0]
    a = np.maximum(bounds[d], win_arr[:, 1] - back)
    b = np.minimum(bounds[d + 1], win_arr[:, 2] + forward)
    return np.stack([d, a, b], axis=1).astype(np.int64)


def shift_windows(win_arr: np.ndarray, shift: int, bounds: np.ndarray) -> np.ndarray:
    """Shift ``[a, b)`` windows by ``shift`` tokens, clamped inside document bounds.

    Preserves window length (96 when possible): ``a`` stays in
    ``[doc_start, doc_end - length]``, matching ``pick_windows``. Order unchanged.
    """
    arr = np.asarray(win_arr, dtype=np.int64).reshape(-1, 3)
    d, a, b = arr[:, 0], arr[:, 1], arr[:, 2]
    length = b - a
    s, e = bounds[d], bounds[d + 1]
    a2 = np.minimum(np.maximum(a + shift, s), np.maximum(s, e - length))
    b2 = np.minimum(a2 + length, e)
    return np.stack([d, a2, b2], axis=1).astype(np.int64)


def gold_distance(corpus: CorpusStub, windows: np.ndarray, di: int, cs: int, ce: int) -> int | None:
    """Minimum char distance between gold span ``[cs, ce)`` and windows on doc ``di``."""
    off = corpus.offsets[di]
    s = int(corpus.bounds[di])
    dist = None
    for d, a, b in np.asarray(windows, dtype=np.int64).reshape(-1, 3).tolist():
        if d != di:
            continue
        c0 = int(off[a - s, 0])
        c1 = int(off[b - s - 1, 1])
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def rerank_bm25_prior(bm: np.ndarray, scores: np.ndarray, lp: np.ndarray) -> np.ndarray:
    """R1: reorder BM25 list by ``score + 0.5 * std(score) * lp[doc]``.

    Uses sample std (ddof=1), matching ``sig`` in the dump (torch.std). ``lp`` is the
    per-document log-prior in ``doc_ids`` order; ``bm[:, 0]`` is the document index.
    """
    if len(scores) == 0:
        return bm
    sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    updated = scores + 0.5 * sd * lp[bm[:, 0]]
    return bm[np.argsort(-updated, kind="stable")]


def head_routing(hd: np.ndarray, hv: np.ndarray, lp: np.ndarray, sig: float):
    """For R2: ``(raw, lpH)``.

    ``raw = v - 0.5*sig*lp[doc]`` per peak (head score without BM25 prior). Per document:
    ``sm`` = mean of the top-3 raw peaks in that doc (or all if <3); if a document has no
    peaks in the list, ``min(raw) - sig``. ``lpH`` = log_softmax across all docs of ``sm / sig``.
    """
    d = hd[:, 0]
    raw = hv - 0.5 * sig * lp[d]
    floor = float(raw.min()) - sig if len(raw) else -sig
    sm = np.empty(len(lp), dtype=np.float64)
    for doc in range(len(lp)):
        vals = raw[d == doc]
        sm[doc] = np.sort(vals)[::-1][:3].mean() if len(vals) else floor
    x = sm / sig
    m = x.max()
    lph = x - (m + np.log(np.exp(x - m).sum()))
    return raw, lph


# ---------------------------------------------------------------------------
# per-question computation (executed in worker processes)
# ---------------------------------------------------------------------------


def _eval_question(p: dict) -> dict:
    corpus = _CTX
    di = p["di"]
    spans = [(p["cs"], p["ce"])]
    lists: dict[str, np.ndarray] = {"SAVED": p["saved"]}
    for name, par in RRF_VARIANTS.items():
        lists[name] = weighted_rrf(
            [p["head"][: par["nh"]], p["bm25"][: par["nb"]]], par["weights"], par["k"]
        )
    v0 = lists["V0"]
    for name, (back, forward) in EXPANSIONS.items():
        lists[name] = expand_windows(v0, back, forward, corpus.bounds)
    for name, shift in HEAD_SHIFTS.items():
        lists[name] = weighted_rrf(
            [shift_windows(p["head"][:150], shift, corpus.bounds), p["bm25"][:400]],
            (1.0, 1.0),
            60,
        )

    # Pre-registered families: R1 (BM25 with prior), R2/R2b (head routing), G1 (NMS 48 dump)
    lp, sig, hv = p["lp"], p["sig"], p["head_v"]
    bm = p["bm25"][:400]
    lists["R1"] = weighted_rrf(
        [p["head"][:150], rerank_bm25_prior(bm, p["bm25_s"][:400], lp)], (1.0, 1.0), 60
    )
    raw, lph = head_routing(p["head"], hv, lp, sig)
    hd150 = p["head"][:150]
    for name, src in (("R2", hv), ("R2b", raw)):
        v_pr = src[:150] + 0.5 * sig * lph[hd150[:, 0]]
        lists[name] = weighted_rrf([hd150[np.argsort(-v_pr, kind="stable")], bm], (1.0, 1.0), 60)
    hg = p.get("head_g1")
    if hg is not None:
        lists["G1"] = weighted_rrf([hg[:300], bm], (1.0, 1.0), 60)
        lists["G1i150"] = weighted_rrf([hg[:150], bm], (1.0, 1.0), 60)
        lists["G1i400"] = weighted_rrf([hg[:400], bm], (1.0, 1.0), 60)
    else:
        for name in ["G1", *INFO_G1]:
            lists[name] = np.zeros((0, 3), dtype=np.int64)

    cov = np.zeros((len(COMPUTED_NAMES), len(BUDGETS)), dtype=np.float64)
    ntok = np.zeros((len(COMPUTED_NAMES), len(BUDGETS)), dtype=np.int64)
    for i, name in enumerate(COMPUTED_NAMES):
        windows = [tuple(x) for x in lists[name].tolist()]
        for j, budget in enumerate(BUDGETS):
            iv = E.apply_budget(windows, budget)
            cov[i, j] = E.gold_coverage(iv, corpus, di, spans)
            ntok[i, j] = sum(y - x for _, x, y in iv)

    saved = p["saved"]
    same_shape = v0.shape == saved.shape
    first_diff = -2
    if same_shape:
        diffs = np.flatnonzero(np.any(v0 != saved, axis=1))
        first_diff = int(diffs[0]) if diffs.size else -1

    # Diagnostics for taxonomy: recomputed distances (validated against dump) and, for S variants,
    # the rank of the first shifted window overlapping gold in shifted head[:400].
    cs, ce = spans[0]
    tax = {}
    for name in ["SAVED", *HEAD_SHIFTS]:
        lst = lists[name]
        ret = np.asarray(
            E.apply_budget([tuple(x) for x in lst.tolist()], 2048), dtype=np.int64
        ).reshape(-1, 3)
        entry = {
            "dist_cand_rrf": gold_distance(corpus, lst, di, cs, ce),
            "dist_ret_2K": gold_distance(corpus, ret, di, cs, ce),
            "head_rank": None,
        }
        if name in HEAD_SHIFTS:
            shifted = shift_windows(p["head"], HEAD_SHIFTS[name], corpus.bounds)
            for idx_w, (d, a, b) in enumerate(shifted.tolist(), 1):
                if E.gold_coverage([(d, a, b)], corpus, di, spans) > 0:
                    entry["head_rank"] = idx_w
                    break
        tax[name] = entry

    # Unique tokens and windows within 12K for head alone (for the G1 family)
    info = {}
    iv = E.apply_budget([tuple(x) for x in p["head"][:150].tolist()], BUDGETS[-1])
    info["base150"] = [len(iv), sum(y - x for _, x, y in iv)]
    if hg is not None:
        iv = E.apply_budget([tuple(x) for x in hg[:300].tolist()], BUDGETS[-1])
        info["g1_300"] = [len(iv), sum(y - x for _, x, y in iv)]

    return {
        "cov": cov,
        "ntok": ntok,
        "equal": bool(first_diff == -1),
        "first_diff": first_diff,
        "n_v0": int(len(v0)),
        "n_saved": int(len(saved)),
        "tax": tax,
        "info": info,
    }


# ---------------------------------------------------------------------------
# dump loading
# ---------------------------------------------------------------------------


def dump_dir(name: str) -> Path:
    c = ROOT / "runs" / f"{RUN_DATE}-{name}"
    if c.is_dir():
        return c
    if Path(name).is_dir():
        return Path(name)
    raise SystemExit(f"dump not found: {c}")


def _windows_array(lst: list) -> np.ndarray:
    """``[[doc, a, b, ...], ...]`` from jsonl -> int64 [n, 3]."""
    if not lst:
        return np.zeros((0, 3), dtype=np.int64)
    return np.array([[w[0], w[1], w[2]] for w in lst], dtype=np.int64)


def _cand_file(folder: Path) -> Path:
    p = folder / "candidates.jsonl"
    if p.is_file():
        return p
    return folder / "candidati.jsonl"


def _meta_bounds(meta: dict) -> list[int]:
    return meta["bounds"] if "bounds" in meta else meta["limiti"]


def _norm_diag(raw_diag: dict) -> dict:
    d = dict(raw_diag)
    if "head_gold_rank" not in d and "head_rango_oro" in d:
        d["head_gold_rank"] = d["head_rango_oro"]
    if "bm25_gold_rank" not in d and "bm25_oro_rango" in d:
        d["bm25_gold_rank"] = d["bm25_oro_rango"]
    return d


def load_dump(folder: Path):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    doc_ids = meta["doc_ids"]
    bounds = np.asarray(_meta_bounds(meta), dtype=np.int64)
    offsets = [H.read_offsets(meta["hidden_dir"], d) for d in doc_ids]
    for i, off in enumerate(offsets):
        if len(off) != bounds[i + 1] - bounds[i]:
            raise SystemExit(f"{doc_ids[i]}: offsets ({len(off)}) != meta bounds")
    corpus = CorpusStub(bounds=bounds, offsets=offsets)

    payload: list[dict] = []
    diag: list[dict] = []
    with _cand_file(folder).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            di = int(r["di"])
            if doc_ids[di] != r["doc_id"]:
                raise SystemExit(f"doc_id {r['doc_id']} does not match meta.doc_ids[{di}]")
            gold = r.get("gold") or r["oro"]
            payload.append(
                {
                    "di": di,
                    "cs": int(gold["cs"]),
                    "ce": int(gold["ce"]),
                    "head": _windows_array(r["head"]),
                    "bm25": _windows_array(r["bm25"]),
                    "saved": _windows_array(r["rrf"]),
                    "head_v": np.array([w[3] for w in r["head"]], dtype=np.float64),
                    "bm25_s": np.array([w[3] for w in r["bm25"]], dtype=np.float64),
                    "lp": np.asarray(r["lp"], dtype=np.float64),
                    "sig": float(r["sig"]),
                    "head_g1": None,
                }
            )
            diag.append(
                {
                    "qid": r["qid"],
                    "doc_id": r["doc_id"],
                    "type": r["type"],
                    "di": di,
                    **_norm_diag(r["diag"]),
                }
            )
    n_expected = meta["n_questions"] if "n_questions" in meta else meta["n_domande"]
    if len(payload) != n_expected:
        raise SystemExit(f"{len(payload)} rows, meta says {n_expected}")
    return meta, corpus, payload, diag


def load_g1(g1_name: str, base_meta: dict, base_qids: list[str]):
    """Head peaks (400) from G1 dump (NMS radius 48) in question order, with pair checks.

    The G1 dump must have ``nms_radius == 48``, identical ``doc_ids`` and ``bounds`` as the
    base dump, and identical questions (qid, in the same order).
    """
    folder = dump_dir(g1_name)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    nms_radius = meta.get("nms_radius", meta.get("raggio_nms"))
    if nms_radius != 48:
        raise SystemExit(f"{g1_name}: nms_radius = {nms_radius}, expected 48")
    if meta["doc_ids"] != base_meta["doc_ids"] or _meta_bounds(meta) != _meta_bounds(base_meta):
        raise SystemExit(f"{g1_name}: doc_ids or bounds differ from base dump")
    n_head = meta.get("n_head", meta.get("n_testa", 0))
    if n_head < 300:
        raise SystemExit(f"{g1_name}: n_head={n_head} < 300")
    heads, qids = [], []
    with _cand_file(folder).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qids.append(r["qid"])
            heads.append(_windows_array(r["head"][:400]))
    if qids != base_qids:
        raise SystemExit(f"{g1_name}: qids differ from base (n={len(qids)} vs {len(base_qids)})")
    return folder, meta, heads


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def cluster_ci(g: np.ndarray, doc: np.ndarray, n_boot: int, seed: int = 0):
    """Mean of ``g`` and 95% CI via document-cluster bootstrap (resampling documents)."""
    if g.size == 0:
        return float("nan"), float("nan"), float("nan")
    docs, pos = np.unique(doc, return_inverse=True)
    nd = len(docs)
    total = np.bincount(pos, weights=g, minlength=nd)
    count = np.bincount(pos, minlength=nd).astype(np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, nd, size=(n_boot, nd))
    means = total[samples].sum(axis=1) / count[samples].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(g.mean()), float(lo), float(hi)


def miss_category(dg: dict, budget_name: str) -> str:
    """Miss category at ``budget_name`` (precedence 1..6). ``dist_*`` None = infinite distance."""
    dret = dg[f"dist_ret_{budget_name}"]
    dc_rrf, dc_bm = dg["dist_cand_rrf"], dg["dist_cand_bm25"]
    hr, br = dg["head_gold_rank"], dg["bm25_gold_rank"]
    if dret is not None and dret <= NEAR_RETURN_DIST:
        return CATEGORIES[0]
    if dc_rrf == 0:
        return CATEGORIES[1]
    if hr is not None:
        return CATEGORIES[2]
    if br is not None and br <= LONG_LIST_RANK and dc_bm != 0:
        return CATEGORIES[3]
    if br is None or br > LONG_LIST_RANK:
        return CATEGORIES[4]
    return CATEGORIES[5]


def distance_bucket(d) -> str:
    if d is None:
        return "no window in doc"
    if d == 0:
        return "0"
    if d <= 200:
        return "(0,200]"
    if d <= 400:
        return "(200,400]"
    if d <= 1000:
        return "(400,1000]"
    return ">1000"


def quantiles(values: list) -> dict:
    v = [x for x in values if x is not None]
    nulls = len(values) - len(v)
    if not v:
        return {"n": 0, "nulls": nulls}
    return {
        "n": len(v),
        "nulls": nulls,
        "median": float(np.median(v)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
    }


def choose_v7(R: dict, block: np.ndarray, qtype: np.ndarray, n: int):
    """V7: per block, choose head:bm25 ratio per type on the opposite block (recall@2K)."""
    R7 = np.zeros((n, len(BUDGETS)), dtype=np.float64)
    choices: dict[str, dict[str, str]] = {}
    types = sorted(set(qtype.tolist()))
    for cur in (0, 1):
        ref = 1 - cur
        per_type = {}
        for t in types:
            m_ref = (block == ref) & (qtype == t)
            m_cur = (block == cur) & (qtype == t)
            if m_ref.any():
                pts = [R[name][m_ref, IB2K].mean() for _, name in V7_RATIOS]
                j = int(np.argmax(pts))
            else:
                j = 0
            label, name = V7_RATIOS[j]
            per_type[t] = label
            if m_cur.any():
                R7[m_cur] = R[name][m_cur]
        choices[f"applied_to_block_{'AB'[cur]}__chosen_on_{'AB'[ref]}"] = per_type
    return R7, choices


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------


def _print_taxonomy(budget_name: str, cats: list[str], types: list[str], prior: list[bool]) -> dict:
    """Counts by category; ``types`` and ``prior`` are per miss (same length as ``cats``)."""
    tot = Counter(cats)
    by_type = Counter(zip(cats, types))
    by_prior = Counter(zip(cats, prior))
    type_cols = sorted(set(types))
    cols = ["total"] + type_cols + ["prior_top1_ok=True", "prior_top1_ok=False"]
    print(f"\n  misses at {budget_name}: n={len(cats)}")
    print("  " + "category".ljust(32) + "".join(c.rjust(20) for c in cols))
    out = {}
    for c in CATEGORIES:
        row_vals = [tot[c], *[by_type[(c, t)] for t in type_cols], by_prior[(c, True)], by_prior[(c, False)]]
        print("  " + c.ljust(32) + "".join(str(x).rjust(20) for x in row_vals))
        out[c] = dict(zip(cols, row_vals))
    return out


def ci_text(c: dict) -> str:
    return f"{c['points']:+.2f} [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]"


# ---------------------------------------------------------------------------
# analyze a dump
# ---------------------------------------------------------------------------


def analyze(name: str, n_boot: int, workers: int, g1_name: str | None = None) -> dict:
    folder = dump_dir(name)
    meta, corpus, payload, diag = load_dump(folder)
    n = len(payload)
    if g1_name:
        _, meta_g1, heads_g1 = load_g1(g1_name, meta, [d["qid"] for d in diag])
        for p_, h_ in zip(payload, heads_g1):
            p_["head_g1"] = h_
        n_head_g1 = meta_g1.get("n_head", meta_g1.get("n_testa"))
        print(f"  G1 dump {g1_name}: nms_radius=48, n_head={n_head_g1}, qids match base ({n})")
    doc_ids = meta["doc_ids"]
    n_head_meta = meta.get("n_head", meta.get("n_testa", 400))
    if n_head_meta < 400:
        print(f"WARNING: n_head={n_head_meta} < 400, V5 uses fewer peaks")

    # Blocks: sorted doc_ids, even index = A, odd index = B
    doc_order = sorted(range(len(doc_ids)), key=lambda i: doc_ids[i])
    doc_block = np.zeros(len(doc_ids), dtype=np.int64)
    for rank, i in enumerate(doc_order):
        doc_block[i] = rank % 2
    di = np.array([p["di"] for p in payload], dtype=np.int64)
    block = doc_block[di]  # 0 = A, 1 = B
    qtype = np.array([d["type"] for d in diag])
    prior_ok = [bool(d["prior_top1_ok"]) for d in diag]
    docs_a = [doc_ids[i] for i in doc_order[0::2]]
    docs_b = [doc_ids[i] for i in doc_order[1::2]]
    n_diag_peaks = meta.get("n_diag_peaks", meta.get("n_picchi_diag"))

    print("=" * 100)
    print(f"DUMP {name}: {n} questions, {len(doc_ids)} documents (block A {len(docs_a)} docs, B {len(docs_b)} docs)")
    print(f"  folder: {folder}")
    print(f"  n_head={n_head_meta} n_bm25={meta.get('n_bm25')} n_diag_peaks={n_diag_peaks} lam={meta.get('lam')}")

    # ---- computation (parallel processes on Windows: spawn, context passed via initializer)
    t0 = time.perf_counter()
    if workers <= 1:
        _set_context(corpus)
        res = [_eval_question(p) for p in payload]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_set_context, initargs=(corpus,)
        ) as ex:
            res = list(ex.map(_eval_question, payload, chunksize=8))
    print(f"  variants computed in {time.perf_counter() - t0:.1f}s using {workers} workers")

    COV = np.stack([r["cov"] for r in res])  # [n, rows, budget]
    NT = np.stack([r["ntok"] for r in res])
    EQ = np.array([r["equal"] for r in res])
    FIRST_DIFF = np.array([r["first_diff"] for r in res])

    # Check: recomputed distances on the production list must match diag
    mism_rrf = sum(1 for r, d in zip(res, diag) if r["tax"]["SAVED"]["dist_cand_rrf"] != d["dist_cand_rrf"])
    mism_ret = sum(1 for r, d in zip(res, diag) if r["tax"]["SAVED"]["dist_ret_2K"] != d["dist_ret_2K"])
    dist_check = {"dist_cand_rrf_mismatch": mism_rrf, "dist_ret_2K_mismatch": mism_ret, "n": n}
    idx = {k: i for i, k in enumerate(COMPUTED_NAMES)}
    R = {k: (COV[:, idx[k], :] >= THRESHOLD).astype(np.float64) for k in COMPUTED_NAMES}

    # ---- A) check ----------------------------------------------------------------------------
    print("\n[A] CHECK: saved RRF list vs weighted_rrf (1:1, k=60, head[:150], bm25[:400])")
    s, v0 = R["SAVED"], R["V0"]
    diff_q = np.abs(s - v0).max(axis=1)
    diff_cov = float(np.abs(COV[:, idx["SAVED"], :] - COV[:, idx["V0"], :]).max())
    print(f"  questions with different list (windows or order): {int((~EQ).sum())} / {n}")
    print(f"  questions with different recall (any budget): {int((diff_q > 0).sum())} / {n}")
    print(f"  max recall difference: {float(diff_q.max()):.5f}")
    print(f"  max coverage difference: {diff_cov:.3e}")
    means_s = s.mean(axis=0)
    ctrl_meta = meta.get("recall_rrf_prior_check") or meta["controllo_recall_rrf_prior"]
    print("  mean saved recall vs meta.json recall_rrf_prior_check:")
    diff_meta = 0.0
    for j, nb in enumerate(BUDGET_NAMES):
        expected = ctrl_meta[f"recall@{nb}"]
        diff_meta = max(diff_meta, abs(round(float(means_s[j]), 5) - expected))
        print(f"    recall@{nb}: recomputed {means_s[j]:.5f}  meta {expected:.5f}")
    viol = int((NT > np.asarray(BUDGETS)[None, None, :]).sum())
    print(f"  budget violations (returned tokens > budget), all rows: {viol}")
    check_a = {
        "questions_list_diff": int((~EQ).sum()),
        "questions_recall_diff": int((diff_q > 0).sum()),
        "max_recall_diff": float(diff_q.max()),
        "max_coverage_diff": diff_cov,
        "max_mean_diff_vs_meta": float(diff_meta),
        "first_diff_index_per_question": FIRST_DIFF.tolist(),
        "budget_violations": viol,
        "mean_n_v0": float(np.mean([r["n_v0"] for r in res])),
        "mean_n_saved": float(np.mean([r["n_saved"] for r in res])),
    }

    # ---- B) miss taxonomy --------------------------------------------------------------------
    print("\n[B] MISS TAXONOMY (recall=0 at budget, production list)")
    print(
        f"  recomputed vs diag distances: dist_cand_rrf mismatches {mism_rrf}, "
        f"dist_ret_2K mismatches {mism_ret} (out of {n})"
    )
    taxonomy = {}
    for bname, bi in (("2K", IB2K), ("12K", IB12K)):
        miss = np.flatnonzero(R["SAVED"][:, bi] == 0)
        cats = [miss_category(diag[i], bname) for i in miss]
        types_m = [diag[i]["type"] for i in miss]
        prior_m = [prior_ok[i] for i in miss]
        tab = _print_taxonomy(bname, cats, types_m, prior_m)
        taxonomy[bname] = {"n_miss": int(len(miss)), "categories": tab}
        if bname == "2K":
            hr = [diag[i]["head_gold_rank"] for i in miss]
            br = [diag[i]["bm25_gold_rank"] for i in miss]
            dret = [diag[i]["dist_ret_2K"] for i in miss]
            taxonomy["2K_head_gold_rank"] = quantiles(hr)
            taxonomy["2K_bm25_gold_rank"] = quantiles(br)
            taxonomy["2K_dist_ret_2K_distribution"] = dict(Counter(distance_bucket(x) for x in dret))
            taxonomy["2K_other_bm25_in_list_but_cut_by_rrf"] = int(
                sum(1 for c, i in zip(cats, miss) if c == CATEGORIES[5] and diag[i]["dist_cand_bm25"] == 0)
            )
            print(f"\n  misses at 2K, head rank (1000 peaks): {quantiles(hr)}")
            print(f"  misses at 2K, BM25 rank (piece ranking): {quantiles(br)}")
            print("  misses at 2K, returned distance from gold (dist_ret_2K):")
            for b_ in DISTANCE_BUCKETS:
                print(f"    {b_:26s} {taxonomy['2K_dist_ret_2K_distribution'].get(b_, 0)}")
            print(f"  category 6 with BM25 in list but cut by RRF: {taxonomy['2K_other_bm25_in_list_but_cut_by_rrf']}")
    print("  (category 5 covers misses without head hit and with BM25 > 1000 or absent)")

    # ---- C/D) variants and block validation --------------------------------------------------
    R["V7"], v7_choices = choose_v7(R, block, qtype, n)
    sets = {"all": np.ones(n, dtype=bool), "A": block == 0, "B": block == 1}

    print("\n[C] VARIANTS: recall@1K..12K over all questions (V7 out-of-fold)")
    print("  " + "variant".ljust(8) + "".join(f"@{nb}".rjust(9) for nb in BUDGET_NAMES) + "  description")
    rec = {}
    for v in VARIANT_ORDER:
        rec[v] = {sname: R[v][m].mean(axis=0).tolist() for sname, m in sets.items()}
        row = "".join(f"{x:9.4f}" for x in rec[v]["all"])
        print(f"  {v:8s}{row}  {DESCRIPTIONS[v]}")

    print("\n[D] 2-BLOCK VALIDATION (recall@1K..12K per block)")
    for sname in ("A", "B"):
        print(f"  block {sname}:")
        for v in VARIANT_ORDER:
            row = "".join(f"{x:9.4f}" for x in rec[v][sname])
            print(f"    {v:8s}{row}")

    gain = {}
    print(
        "\n  gain vs V0 in recall points, 95% document-cluster bootstrap CI "
        f"({n_boot} resamples, seed 0):"
    )
    print(
        f"  {'variant':8s} {'@2K all [CI95]':24s} {'@2K A':>8s} {'@2K B':>8s}"
        f"   {'@12K all [CI95]':24s} {'@12K A':>8s} {'@12K B':>8s}"
    )
    for v in VARIANT_ORDER:
        g = R[v] - R["V0"]
        gain[v] = {}
        for sname, m in sets.items():
            for j, label in ((IB2K, "2K"), (IB12K, "12K")):
                gm, lo, hi = cluster_ci(g[m, j], di[m], n_boot)
                gain[v][f"{label}_{sname}"] = {"points": 100 * gm, "ci95": [100 * lo, 100 * hi]}
        print(
            f"  {v:8s} {ci_text(gain[v]['2K_all']):24s} {gain[v]['2K_A']['points']:>+8.2f}"
            f" {gain[v]['2K_B']['points']:>+8.2f}   {ci_text(gain[v]['12K_all']):24s}"
            f" {gain[v]['12K_A']['points']:>+8.2f} {gain[v]['12K_B']['points']:>+8.2f}"
        )

    # ---- taxonomy of best S variant (2K gain > 0 on both blocks) -----------------------------
    qualified = [
        v
        for v in HEAD_SHIFTS
        if gain[v]["2K_all"]["points"] > 0
        and gain[v]["2K_A"]["points"] > 0
        and gain[v]["2K_B"]["points"] > 0
    ]
    variant_taxonomy = None
    print("\n[D2] TAXONOMY of best S variant (2K gain > 0 on A and B)")
    if not qualified:
        print("  no S variant with 2K gain > 0 on both blocks: taxonomy not re-run")
    else:
        best = max(qualified, key=lambda v: gain[v]["2K_all"]["points"])
        miss_v = np.flatnonzero(R[best][:, IB2K] == 0)
        cats_v, types_v, prior_v, dret_v, hr_v, br_v = [], [], [], [], [], []
        for i in miss_v:
            t = res[i]["tax"][best]
            dg = dict(
                diag[i],
                dist_ret_2K=t["dist_ret_2K"],
                dist_cand_rrf=t["dist_cand_rrf"],
                head_gold_rank=t["head_rank"],
            )
            cats_v.append(miss_category(dg, "2K"))
            types_v.append(diag[i]["type"])
            prior_v.append(prior_ok[i])
            dret_v.append(t["dist_ret_2K"])
            hr_v.append(t["head_rank"])
            br_v.append(diag[i]["bm25_gold_rank"])
        miss_prod = int((R["SAVED"][:, IB2K] == 0).sum())
        print(f"  variant {best} ({DESCRIPTIONS[best]}): misses at 2K = {len(miss_v)} (production {miss_prod})")
        tab = _print_taxonomy(f"2K, {best}", cats_v, types_v, prior_v)
        hr_q = quantiles(hr_v)
        br_q = quantiles(br_v)
        dist_dist = dict(Counter(distance_bucket(x) for x in dret_v))
        print(f"  shifted head rank (head[:400]): {hr_q}")
        print(f"  BM25 rank (piece ranking): {br_q}")
        print("  variant dist_ret_2K:")
        for b_ in DISTANCE_BUCKETS:
            print(f"    {b_:26s} {dist_dist.get(b_, 0)}")
        variant_taxonomy = {
            "variant": best,
            "n_miss_2K": int(len(miss_v)),
            "n_miss_2K_prod": miss_prod,
            "categories": tab,
            "head_gold_rank_head400": hr_q,
            "bm25_gold_rank": br_q,
            "dist_ret_2K": dist_dist,
        }

    # ---- E) V7 choices -----------------------------------------------------------------------
    print("\n[E] V7: per-type head:bm25 ratio chosen on opposite block (recall@2K)")
    for key, choice in v7_choices.items():
        print(f"  {key}: {choice}")
    print(f"  overall V7 recall (out-of-fold): {[round(x, 4) for x in rec['V7']['all']]}")

    # ---- F) stopping rule --------------------------------------------------------------------
    candidates = [(gain[v]["2K_all"]["points"], v) for v in VARIANT_ORDER if v != "V0"]
    best_pts, best_v = max(candidates)
    print("\n[F] STOPPING RULE")
    print(f"MAX 2K GAIN: {best_pts:+.2f} points ({best_v}, {DESCRIPTIONS[best_v]})")
    stop = best_pts < 1.0
    if stop:
        print("STOP: below 1 point")

    # ---- G) pre-registered families: R1, R2/R2b on base dump; G1 on G1 dump ------------------
    fam_vars = {f: vs for f, vs in FAMILIES.items() if f != "G1" or g1_name}
    family_variants = [v for vs in fam_vars.values() for v in vs]
    info_vars = list(INFO_G1) if g1_name else []
    print("\n[G] PRE-REGISTERED FAMILIES (reference: base dump V0; same 2-block & bootstrap)")
    rec_f = {
        v: {s_: R[v][m].mean(axis=0).tolist() for s_, m in sets.items()}
        for v in family_variants + info_vars
    }
    print("  recall @1K..12K over all questions, then block A and block B:")
    for label, sel in (("all", "all"), ("block A", "A"), ("block B", "B")):
        print(f"  {label}:")
        for v in family_variants + info_vars:
            note = "   (info, non-candidate)" if v in info_vars else ""
            print(f"    {v:8s}" + "".join(f"{x:9.4f}" for x in rec_f[v][sel]) + note)
    gain_f = {}
    print(
        "\n  gain vs V0 in recall points, 95% document-cluster bootstrap CI "
        f"({n_boot} resamples, seed 0):"
    )
    print(
        f"  {'variant':8s} {'@2K all [CI95]':24s} {'@2K A':>8s} {'@2K B':>8s}"
        f"   {'@12K all [CI95]':24s} {'@12K A':>8s} {'@12K B':>8s}"
    )
    for v in family_variants:
        g = R[v] - R["V0"]
        gain_f[v] = {}
        for s_, m in sets.items():
            for j, label in ((IB2K, "2K"), (IB12K, "12K")):
                gm, lo, hi = cluster_ci(g[m, j], di[m], n_boot)
                gain_f[v][f"{label}_{s_}"] = {"points": 100 * gm, "ci95": [100 * lo, 100 * hi]}
        print(
            f"  {v:8s} {ci_text(gain_f[v]['2K_all']):24s} {gain_f[v]['2K_A']['points']:>+8.2f}"
            f" {gain_f[v]['2K_B']['points']:>+8.2f}   {ci_text(gain_f[v]['12K_all']):24s}"
            f" {gain_f[v]['12K_A']['points']:>+8.2f} {gain_f[v]['12K_B']['points']:>+8.2f}"
        )
    idx_fam = [idx[v] for v in family_variants + info_vars]
    viol_f = int((NT[:, idx_fam, :] > np.asarray(BUDGETS)[None, None, :]).sum())
    print(f"  budget violations (returned tokens > budget), family and info rows: {viol_f}")
    info_out = {}
    for key in ["base150"] + (["g1_300"] if g1_name else []):
        n_win = np.array([r["info"][key][0] for r in res], dtype=np.float64)
        tok = np.array([r["info"][key][1] for r in res], dtype=np.float64)
        info_out[key] = {
            "mean_windows_within_12K_per_question": float(n_win.mean()),
            "unique_tokens_per_window": float(tok.sum() / max(1.0, n_win.sum())),
        }
        label = "base head[:150]" if key == "base150" else "G1 dump head[:300]"
        print(
            f"  {label}: windows within 12K per question (mean) {n_win.mean():.2f}; "
            f"unique tokens per window {info_out[key]['unique_tokens_per_window']:.2f}"
        )
    verdicts = {}
    for f, vs in fam_vars.items():
        pts, var = max((gain_f[v]["2K_all"]["points"], v) for v in vs)
        stop_f = pts < 1.0
        verdicts[f] = {"points_2K": pts, "variant": var, "stop": bool(stop_f)}
        print(f"MAX 2K GAIN (family {f}): {pts:+.2f} points ({var}, {DESCRIPTIONS[var]})")
        print("STOP: below 1 point" if stop_f else "no stop: >= 1 point")
    fam_out = {
        "dump_g1": g1_name,
        "recall": rec_f,
        "gain_vs_V0": gain_f,
        "info_head": info_out,
        "budget_violations": viol_f,
        "verdicts": verdicts,
    }

    return {
        "dump": name,
        "families": fam_out,
        "folder": str(folder),
        "n_questions": n,
        "n_documents": len(doc_ids),
        "block_A_documents": docs_a,
        "block_B_documents": docs_b,
        "dump_params": {
            "n_head": n_head_meta,
            "n_bm25": meta.get("n_bm25"),
            "n_diag_peaks": n_diag_peaks,
            "lam": meta.get("lam"),
            "checkpoint": meta.get("checkpoint"),
        },
        "check_A": check_a,
        "taxonomy": taxonomy,
        "distance_check": dist_check,
        "variant_taxonomy": variant_taxonomy,
        "recall": rec,
        "gain_vs_V0": gain,
        "v7_choices": v7_choices,
        "max_gain_2K": {"points": best_pts, "variant": best_v},
        "stop_below_1_point": bool(stop),
        "notes": [
            "blocks: sorted doc_ids, even index = A, odd index = B",
            "S variants: shifted head is computed on head[:400] (dump saves 400 peaks); head rank is over 400, not production's 1000",
            "S variants: bm25_gold_rank and dist_cand_bm25 come from production (BM25 unchanged)",
            "dist_* None = no window in document, treated as infinite distance",
            "category 1 mixes dist_ret = 0 (window overlapping gold with <50% coverage) and dist_ret in (0,400]",
            "category 4 uses bm25_gold_rank <= 1000 (BM25 list has 400 entries: 401..1000 is the 'ok' case)",
            "category 6 collects unexpected cases (BM25 in list but cut by RRF)",
            "expansion: tokens in token units (not characters); preserves V0 ordering",
            "V7: selects the ratio with highest recall@2K on the opposite block; ties -> 1:1",
            "bootstrap: document resampling with replacement, seed 0, 2.5th and 97.5th percentiles",
            "R1: sample std (ddof=1) of the 400 BM25 scores; BM25 list is reordered, not re-searched",
            "R2/R2b: routing uses all saved head peaks (400); reordered head[:150] keeps original peak positions (approximation)",
            "G1: head[:300] from NMS 48 dump (possibly overlapping windows; exact dedupe only); BM25 unchanged; info head[:150] and head[:400]",
            "families: stopping rule is per family (max mean 2K gain across registered variants, excluding info); V/S max stays as before",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", nargs="+", default=None, help="base dump (alias for --dump-base)")
    p.add_argument(
        "--dump-base", nargs="+", default=None, help="base dump(s), e.g. dump-p2r1-w32k dump-lunadev-w32k"
    )
    p.add_argument(
        "--dump-g1",
        nargs="+",
        default=None,
        help="G1 dump (NMS radius 48), paired positionally with --dump-base",
    )
    p.add_argument("--out", default="runs/2026-11-26-analyze-dump")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = p.parse_args(argv)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    bases = args.dump_base or args.dump
    if not bases:
        p.error("--dump-base (or --dump) is required")
    g1s = args.dump_g1 or [None] * len(bases)
    if len(g1s) != len(bases):
        p.error("--dump-g1 must have the same number of names as --dump-base")
    results = {}
    for name, g1 in zip(bases, g1s):
        results[name] = analyze(name, args.n_boot, args.workers, g1_name=g1)
    (out / "results.json").write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=1,
            default=lambda o: o.item() if isinstance(o, np.generic) else o.tolist(),
        ),
        encoding="utf-8",
    )
    print("\nresults:", out / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
