"""Which tokens the indexer head targets, using raw per-token scores (before smoothing and prior).

For every question across two sets (p2r1 and Luna-dev, same 51-document corpus), computes
``sc = E.token_scores(head, q, w, keys)`` over the entire corpus and compares the highest-scoring
tokens against the corpus base rate and gold spans. No hidden states and no backbone: keys are
read from ``runs/2026-11-26-elaborazione-produzione-32k/chiavi`` (fp16, as in production),
questions from the ``domande.pt`` / ``questions.pt`` cache, and parameters/comparison lists
from ``runs/2026-11-26-dump-*``.

Token classes (mutually exclusive, in order): page_marker, newline, space, empty (zero length),
punct:<c>, punct_other, number, word. Tokens excluded by ``cr.train.data.excluded_token_mask``
are omitted from all ranking and base-rate counts; their per-class counts are reported separately.

Per-class metrics (valid tokens only): corpus base rate; share in global top-K and in
gold-document top-K; LIFT = top_share / corpus_share; PRECISION = fraction of class tokens in
top-K falling within gold span +- 48 tokens (same document), compared against ``word``.
HUB: tokens appearing in global top-K for multiple questions whose gold document differs.
NEAR-MISS: questions with recall@2K = 0 and dist_ret_2K <= 400 (from dumps): highest-scoring raw
token in the gold document, with class and position relative to gold span, vs recall@2K = 1.
CHECK: on the first 20 questions, recomputes smoothing, prior, and peaks and compares against
the ``head`` list in the dump.

Usage (GPU free, no Strata, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/analyze_tokens.py
Lightweight CPU check (output outside repo):
  .venv/Scripts/python.exe -X utf8 -B scripts/analyze_tokens.py --device cpu --limit 3 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cr.train import data as D  # noqa: E402
from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402
from final_system import _process_priority  # noqa: E402

VERSION = "analyze_tokens-v1"
RUN_DATE = "2026-11-26"
QUESTIONS = {
    "p2r1": ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl",
    "lunadev": ROOT / "data/synth/dev-p3-luna-luna-dev8/dev-p3-luna-luna-dev8.jsonl",
}


def _default_keys_dir() -> Path:
    cand = ROOT / "runs" / f"{RUN_DATE}-production-32k" / "keys"
    if cand.is_dir():
        return cand
    return ROOT / "runs" / f"{RUN_DATE}-elaborazione-produzione-32k" / "chiavi"


KEYS_DIR = _default_keys_dir()
CHECKPOINT = ROOT / "runs/2026-11-25-indexer-32k/ultimo.pt"
KEY_DIM = 128
PM = 48  # token radius around gold span
CONTEXT_CHARS = 40  # characters of context per side for hubs
N_CHECK = 20
N_CHECK_PEAKS = 150  # matching final_system and dump_candidates
NEAR_MISS_THRESHOLD = 400  # characters: dist_ret_2K
HUB_REPEATS = 5
N_HUB = 30
N_FREQUENT_PRINT = 20
CPU_THREADS = 4  # CPU test mode: avoid saturating the host during another run
BUDGET_2K = 2048
PUNCTUATION = (":", ";", ",", ".", "|", "(", ")", "-")
CLASSES = [
    "page_marker",
    "newline",
    "space",
    "empty",
    *[f"punct:{c}" for c in PUNCTUATION],
    "punct_other",
    "number",
    "word",
]
IDX = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
_MARKER_RE = re.compile(r"\[\[(?:page|pagina) \d+\]\]")
POSITIONS = [
    "inside",
    "before 1-8",
    "before 9-32",
    "before 33-96",
    "before >96",
    "after 1-8",
    "after 9-32",
    "after 33-96",
    "after >96",
    "gold unmapped",
]


# ---------------------------------------------------------------------------
# token classes
# ---------------------------------------------------------------------------


def text_class(s: str) -> str:
    """Class of a token from its text (excluding page markers, handled separately)."""
    if not s:
        return "empty"
    if "\n" in s:
        return "newline"
    u = s.strip()
    if not u:
        return "space"
    if len(u) == 1 and u in PUNCTUATION:
        return f"punct:{u}"
    if not any(c.isalnum() for c in u):
        return "punct_other"
    if any(c.isdigit() for c in u):
        return "number"
    return "word"


def classify_doc(text: str, off: np.ndarray) -> np.ndarray:
    """Int8 class code for every token in a document; page marker takes precedence."""
    n = len(off)
    if n == 0:
        return np.zeros(0, dtype=np.int8)
    a = np.clip(off[:, 0].astype(np.int64), 0, len(text))
    b = np.clip(off[:, 1].astype(np.int64), 0, len(text))
    mk = np.zeros(len(text), dtype=np.int64)
    for m in _MARKER_RE.finditer(text):
        mk[m.start() : m.end()] = 1
    cum = np.concatenate([[0], np.cumsum(mk)])
    marker = (b > a) & ((cum[b] - cum[a]) > 0)
    cache: dict[str, int] = {}
    codes = []
    for x, y in zip(a.tolist(), b.tolist()):
        s = text[x:y]
        c = cache.get(s)
        if c is None:
            c = IDX[text_class(s)]
            cache[s] = c
        codes.append(c)
    out = np.array(codes, dtype=np.int8)
    out[marker] = IDX["page_marker"]
    return out


# ---------------------------------------------------------------------------
# lightweight corpus: text, offsets, excluded mask, classes (no hidden states)
# ---------------------------------------------------------------------------


@dataclass
class CorpusData:
    doc_ids: list[str]
    bounds: np.ndarray  # int64 [n_doc + 1]
    offsets: list[np.ndarray]  # per document, int32 [N, 2] in characters
    texts: list[str]
    excluded: np.ndarray  # bool [N_tot]
    cls: np.ndarray  # int8 [N_tot]
    dtok: np.ndarray  # int32 [N_tot]: document index (doc_ids order)

    @property
    def n_tokens(self) -> int:
        return int(self.bounds[-1])


def load_corpus(doc_ids: list[str], hidden_dir: str | Path) -> CorpusData:
    manifest_raw = H.read_manifest(hidden_dir)
    manifest = manifest_raw.get("documents") or manifest_raw.get("documenti", {})
    offsets, texts, excl, cls, lengths = [], [], [], [], []
    for d in doc_ids:
        text = D.read_text(d)
        off = H.read_offsets(hidden_dir, d)
        entry = manifest.get(d)
        if entry:
            expected_sha = entry.get("sha256_text") or entry.get("sha256_testo")
            if expected_sha != D.sha256_text(text):
                raise SystemExit(f"{d}: text.txt changed after hidden states were computed")
            expected_tok = entry["n_tokens"] if "n_tokens" in entry else entry.get("n_token")
            if expected_tok != len(off):
                raise SystemExit(f"{d}: manifest n_tokens != offsets length")
        offsets.append(off)
        texts.append(text)
        excl.append(D.excluded_token_mask(text, off))
        cls.append(classify_doc(text, off))
        lengths.append(len(off))
    bounds = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    dtok = np.repeat(np.arange(len(doc_ids), dtype=np.int32), lengths)
    return CorpusData(
        list(doc_ids),
        bounds,
        offsets,
        texts,
        np.concatenate(excl),
        np.concatenate(cls),
        dtok,
    )


def describe_token(corpus: CorpusData, t: int) -> dict:
    """Document, position, token text, and CONTEXT_CHARS characters of surrounding context."""
    d = int(corpus.dtok[t])
    loc = t - int(corpus.bounds[d])
    c0, c1 = (int(x) for x in corpus.offsets[d][loc])
    text = corpus.texts[d]
    return {
        "doc_id": corpus.doc_ids[d],
        "local_token": loc,
        "chars": [c0, c1],
        "class": CLASSES[int(corpus.cls[t])],
        "excluded": bool(corpus.excluded[t]),
        "text": text[c0:c1],
        "before": text[max(0, c0 - CONTEXT_CHARS) : c0],
        "after": text[c1 : c1 + CONTEXT_CHARS],
    }


def gold_distance(corpus: CorpusData, windows, di: int, cs: int, ce: int) -> int | None:
    """Minimum char distance between gold span and windows on doc ``di`` (matches dump)."""
    off = corpus.offsets[di]
    s = int(corpus.bounds[di])
    dist = None
    for d, a, b in windows:
        if d != di:
            continue
        c0 = int(off[a - s, 0])
        c1 = int(off[b - s - 1, 1])
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def token_position(t: int, t0: int, t1: int) -> str:
    """Distance-bucketed position of token ``t`` relative to gold span ``[t0, t1)``."""
    if t0 <= t < t1:
        return "inside"
    if t < t0:
        side, d = "before", t0 - t
    else:
        side, d = "after", t - t1 + 1
    if d <= 8:
        b = "1-8"
    elif d <= 32:
        b = "9-32"
    elif d <= 96:
        b = "33-96"
    else:
        b = ">96"
    return f"{side} {b}"


# ---------------------------------------------------------------------------
# dump: loading, recall@2K from saved list, consistency check
# ---------------------------------------------------------------------------


def dump_dir(name: str) -> Path:
    c = ROOT / "runs" / f"{RUN_DATE}-{name}"
    if c.is_dir():
        return c
    if Path(name).is_dir():
        return Path(name)
    raise SystemExit(f"dump not found: {c}")


def read_dump(name: str) -> tuple[dict, dict[str, dict]]:
    folder = dump_dir(name)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    cand_file = folder / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = folder / "candidati.jsonl"
    rows: dict[str, dict] = {}
    with cand_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["qid"]] = r
    return meta, rows


def dump_info(corpus: CorpusData, questions: list[dict], rows: dict[str, dict]) -> dict[str, dict]:
    """Per-question recall@2K and coverage of the saved RRF list, plus distance checks."""
    doc_idx = {d: i for i, d in enumerate(corpus.doc_ids)}
    out: dict[str, dict] = {}
    for q in questions:
        r = rows.get(q["qid"])
        if r is None:
            raise SystemExit(f"qid {q['qid']} missing from dump")
        di = doc_idx[q["doc_id"]]
        cs, ce = (int(x) for x in q["answer_char_spans"][0])
        iv = E.apply_budget(r["rrf"], BUDGET_2K)
        cov = E.gold_coverage(iv, corpus, di, [(cs, ce)])
        out[q["qid"]] = {
            "rec2k": 1 if cov >= E.COVERAGE_THRESHOLD else 0,
            "cov2k": cov,
            "recomputed_dist": gold_distance(corpus, iv, di, cs, ce),
            "diag_dist": r["diag"]["dist_ret_2K"],
        }
    return out


def check_consistency(sc, row: dict, ctx: dict, qid: str) -> dict:
    """Smoothing + prior (dump sig and lp) + peaks compared against dump ``head``."""
    import torch

    dev = ctx["dev"]
    sm = E.smooth_scores(sc, ctx["valid"], ctx["lo"], ctx["hi"])
    sig_c = float(sm[ctx["valid"]].std())
    sig_d = float(row["sig"])
    lp = torch.tensor(row["lp"], dtype=torch.float32, device=dev)
    prior = lp[ctx["dtok_t"]]

    def peaks(sig: float):
        smp = torch.where(torch.isinf(sm), sm, sm + ctx["lam"] * sig * prior)
        return E.pick_windows(smp, ctx["corpus"].bounds, E.WINDOW, N_CHECK_PEAKS)[:5]

    win_d = peaks(sig_d)  # spec: sig and lp from dump
    win_c = peaks(sig_c)  # diagnostic: recomputed sig
    dump5 = [(int(x[0]), int(x[1]), int(x[2]), float(x[3])) for x in row["head"][:5]]

    def compare(win):
        n = min(len(win), len(dump5))
        trip = [(int(d), int(a), int(b)) for d, a, b, _ in win[:n]]
        dtrip = [x[:3] for x in dump5[:n]]
        first = next((i for i in range(n) if trip[i] != dtrip[i]), None)
        dv = max(abs(win[i][3] - dump5[i][3]) for i in range(n)) if n else 0.0
        detail = None
        if first is not None:
            detail = {
                "position": first,
                "recomputed": {"window": trip[first], "v": round(float(win[first][3]), 5)},
                "dump": {"window": dtrip[first], "v": dump5[first][3]},
            }
        return first is None and n == 5, first, float(dv), detail

    ok_d, first_d, dv_d, det_d = compare(win_d)
    ok_c, first_c, dv_c, _ = compare(win_c)
    return {
        "qid": qid,
        "sig_recomputed": sig_c,
        "sig_dump": sig_d,
        "abs_diff_sig": abs(sig_c - sig_d),
        "ok_sig_dump": ok_d,
        "ok_sig_recomputed": ok_c,
        "first_diff_sig_dump": first_d,
        "max_abs_diff_v_sig_dump": dv_d,
        "detail_sig_dump": det_d,
        "first_diff_sig_recomputed": first_c,
        "max_abs_diff_v_sig_recomputed": dv_c,
    }


def summarize_checks(items: list[dict]) -> dict:
    n = len(items)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "top5_match_sig_dump": sum(x["ok_sig_dump"] for x in items),
        "top5_match_sig_recomputed": sum(x["ok_sig_recomputed"] for x in items),
        "max_abs_diff_sig": max(x["abs_diff_sig"] for x in items),
        "max_abs_diff_v_sig_dump": max(x["max_abs_diff_v_sig_dump"] for x in items),
        "questions": items,
    }


# ---------------------------------------------------------------------------
# set processing
# ---------------------------------------------------------------------------


def process_set(name, dump_name, questions, rows, ctx, top, n_check, print_every):
    import torch

    corpus: CorpusData = ctx["corpus"]
    head, keys, dev, dtype_head = ctx["head"], ctx["keys"], ctx["dev"], ctx["dtype_head"]
    valid = ctx["valid"]
    bounds = corpus.bounds
    total_tokens = corpus.n_tokens
    doc_idx = {d: i for i, d in enumerate(corpus.doc_ids)}
    info = dump_info(corpus, questions, rows)

    acc = {k: np.zeros(K, dtype=np.int64) for k in ("g_n", "g_pm", "g_span", "i_n", "i_pm", "i_span")}
    glob = {"entries": 0, "in_span": 0, "in_pm": 0, "questions_with_pm": 0}
    cnt_g = np.zeros(total_tokens, dtype=np.int32)  # questions where token hits global top-K
    cnt_i = np.zeros(total_tokens, dtype=np.int32)  # ... in-document top-K
    cnt_other = np.zeros(total_tokens, dtype=np.int32)  # ... global top-K with different gold doc
    recs: list[dict] = []
    checks: list[dict] = []
    t_set = time.perf_counter()
    with torch.no_grad():
        for n, q in enumerate(questions, 1):
            t_q = time.perf_counter()
            qid = q["qid"]
            di = doc_idx[q["doc_id"]]
            s, e = int(bounds[di]), int(bounds[di + 1])
            h, start = ctx["hq"][qid]
            qq, ww = head.queries(h.to(dev).to(dtype_head))
            qq = qq[start:].float()
            ww = ww[start:].float()
            sc = E.token_scores(head, qq, ww, keys)  # raw per-token score across full corpus
            scm = sc.masked_fill(~valid, float("-inf"))
            vg, tg = torch.topk(scm, top)
            vi, ti = torch.topk(scm[s:e], top)
            vg_np = vg.cpu().numpy()
            vi_np = vi.cpu().numpy()
            ig = tg.cpu().numpy().astype(np.int64)[np.isfinite(vg_np)]
            ii = ti.cpu().numpy().astype(np.int64)[np.isfinite(vi_np)] + s

            cs, ce = (int(x) for x in q["answer_char_spans"][0])
            sp = D.span_to_tokens(corpus.offsets[di], cs, ce)
            t0 = t1 = None
            if sp is not None:
                t0, t1 = s + int(sp[0]), s + int(sp[1])

            cls_g = corpus.cls[ig].astype(np.intp)
            doc_g = corpus.dtok[ig]
            cls_i = corpus.cls[ii].astype(np.intp)
            acc["g_n"] += np.bincount(cls_g, minlength=K)
            acc["i_n"] += np.bincount(cls_i, minlength=K)
            if t0 is not None:
                span_g = (doc_g == di) & (ig >= t0) & (ig < t1)
                pm_g = (doc_g == di) & (ig >= t0 - PM) & (ig < t1 + PM)
                span_i = (ii >= t0) & (ii < t1)
                pm_i = (ii >= t0 - PM) & (ii < t1 + PM)
            else:
                span_g = pm_g = np.zeros(len(ig), dtype=bool)
                span_i = pm_i = np.zeros(len(ii), dtype=bool)
            acc["g_pm"] += np.bincount(cls_g[pm_g], minlength=K)
            acc["g_span"] += np.bincount(cls_g[span_g], minlength=K)
            acc["i_pm"] += np.bincount(cls_i[pm_i], minlength=K)
            acc["i_span"] += np.bincount(cls_i[span_i], minlength=K)
            glob["entries"] += int(len(ig))
            glob["in_span"] += int(span_g.sum())
            glob["in_pm"] += int(pm_g.sum())
            glob["questions_with_pm"] += int(pm_g.any())
            cnt_g[ig] += 1
            cnt_i[ii] += 1
            cnt_other[ig[doc_g != di]] += 1

            # highest-scoring token in the gold document: position relative to span
            if len(ii):
                best = int(ii[0])
                best_cls = CLASSES[int(corpus.cls[best])]
                bucket = token_position(best, t0, t1) if t0 is not None else "gold unmapped"
            else:
                best_cls, bucket = None, None
            inf = info[qid]
            near = inf["rec2k"] == 0 and inf["diag_dist"] is not None and inf["diag_dist"] <= NEAR_MISS_THRESHOLD
            recs.append(
                {
                    "qid": qid,
                    "type": q.get("type"),
                    "rec2k": inf["rec2k"],
                    "near": bool(near),
                    "best_cls": best_cls,
                    "position": bucket,
                }
            )

            if n <= n_check:
                checks.append(check_consistency(sc, rows[qid], ctx, qid))

            dt_q = time.perf_counter() - t_q
            if n <= 3 or n % print_every == 0 or n == len(questions):
                print(
                    f"  [{name}] {n}/{len(questions)} qid={qid} {dt_q:.1f}s "
                    f"(set {time.perf_counter() - t_set:.0f}s)",
                    flush=True,
                )

    seconds = time.perf_counter() - t_set
    valid_np = ctx["valid_np"]
    base = np.bincount(corpus.cls[valid_np].astype(np.intp), minlength=K)
    classes = class_table(acc, base)

    cand_other = np.flatnonzero(cnt_other > 0)
    hub_order = cand_other[np.argsort(-cnt_other[cand_other], kind="stable")][:N_HUB]
    hubs = []
    for t in hub_order:
        x = describe_token(corpus, int(t))
        x["other_count"] = int(cnt_other[t])
        x["global_top_total_count"] = int(cnt_g[t])
        hubs.append(x)
    repeated = np.flatnonzero(cnt_other >= HUB_REPEATS)
    cls_rep = np.bincount(corpus.cls[repeated].astype(np.intp), minlength=K)
    repeated_hubs = {
        "distinct_tokens": int(len(repeated)),
        "classes": {
            CLASSES[k]: {
                "n": int(cls_rep[k]),
                "share": (cls_rep[k] / len(repeated)) if len(repeated) else None,
            }
            for k in range(K)
            if cls_rep[k] > 0
        },
    }

    near_g = [r for r in recs if r["near"]]
    rec1_g = [r for r in recs if r["rec2k"] == 1]
    other_g = [r for r in recs if r["rec2k"] == 0 and not r["near"]]
    return {
        "name": name,
        "dump": dump_name,
        "n_questions": len(questions),
        "mean_recall2k": float(np.mean([r["rec2k"] for r in recs])) if recs else None,
        "seconds": round(seconds, 1),
        "seconds_per_question": round(seconds / max(1, len(questions)), 2),
        "top": top,
        "classes": classes,
        "global_totals": glob,
        "frequent_global": frequent_tokens(corpus, cnt_g, top),
        "frequent_intra": frequent_tokens(corpus, cnt_i, top),
        "hubs": hubs,
        "repeated_hubs": repeated_hubs,
        "near_miss": {
            "near": group_stats(near_g),
            "recall2k_1": group_stats(rec1_g),
            "other_misses": group_stats(other_g),
        },
        "check": summarize_checks(checks),
        "dump_distances": {
            "n": len(questions),
            "recomputed_diff_from_diag": sum(
                1 for x in questions if info[x["qid"]]["recomputed_dist"] != info[x["qid"]]["diag_dist"]
            ),
        },
    }


def class_table(acc: dict, base: np.ndarray) -> dict:
    tot_base = int(base.sum())
    tot_g = int(acc["g_n"].sum())
    tot_i = int(acc["i_n"].sum())
    out = {}
    for k, c in enumerate(CLASSES):
        qb = base[k] / tot_base if tot_base else None
        qg = acc["g_n"][k] / tot_g if tot_g else None
        qi = acc["i_n"][k] / tot_i if tot_i else None
        out[c] = {
            "corpus_n": int(base[k]),
            "corpus_share": qb,
            "global_n": int(acc["g_n"][k]),
            "global_share": qg,
            "global_lift": (qg / qb) if (qg is not None and qb) else None,
            "global_precision": (acc["g_pm"][k] / acc["g_n"][k]) if acc["g_n"][k] else None,
            "global_in_span": int(acc["g_span"][k]),
            "intra_n": int(acc["i_n"][k]),
            "intra_share": qi,
            "intra_lift": (qi / qb) if (qi is not None and qb) else None,
            "intra_precision": (acc["i_pm"][k] / acc["i_n"][k]) if acc["i_n"][k] else None,
            "intra_in_span": int(acc["i_span"][k]),
        }
    return out


def frequent_tokens(corpus: CorpusData, cnt: np.ndarray, top: int) -> list[dict]:
    cand = np.flatnonzero(cnt > 0)
    order = cand[np.argsort(-cnt[cand], kind="stable")][:top]
    out = []
    for t in order:
        x = describe_token(corpus, int(t))
        x["count"] = int(cnt[t])
        out.append(x)
    return out


def group_stats(recs: list[dict]) -> dict:
    n = len(recs)
    pos = Counter(r["position"] for r in recs if r["position"] is not None)
    cls = Counter(r["best_cls"] for r in recs if r["best_cls"] is not None)
    return {
        "n": n,
        "position": {
            p: {"n": pos.get(p, 0), "share": (pos.get(p, 0) / n) if n else None} for p in POSITIONS
        },
        "max_token_class": {
            c: {"n": cls[c], "share": (cls[c] / n) if n else None} for c in CLASSES if cls.get(c, 0)
        },
    }


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------


def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}"


def _lf(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def _rep(x: str) -> str:
    return repr(x)


def print_corpus(corpus: CorpusData, base_excluded: np.ndarray) -> None:
    valid = int((~corpus.excluded).sum())
    print("=" * 110)
    print(
        f"CORPUS: {len(corpus.doc_ids)} documents, {corpus.n_tokens} tokens, valid {valid}, "
        f"excluded {int(corpus.excluded.sum())}"
    )
    print("  excluded by class (dropped by excluded_token_mask, not counted elsewhere):")
    for k, c in enumerate(CLASSES):
        if base_excluded[k]:
            print(f"    {c:24s} {int(base_excluded[k])}")


def print_set(r: dict) -> None:
    print("=" * 110)
    print(
        f"SET {r['name']}: {r['n_questions']} questions, dump {r['dump']}, top {r['top']}, "
        f"{r['seconds']} s ({r['seconds_per_question']} s/question)"
    )
    print(
        "[1] RATES BY CLASS (valid tokens). glob/intra = share in top; LIFT = top_share / "
        "corpus_share; PREC = % of class in top within gold+-48"
    )
    print(
        f"  {'class':24s}{'corpus%':>9s}{'glob%':>8s}{'LIFT':>7s}{'PREC%':>8s}"
        f"{'intra%':>9s}{'LIFT':>7s}{'PREC%':>8s}"
    )
    for c in CLASSES:
        x = r["classes"][c]
        if x["corpus_n"] == 0 and x["global_n"] == 0 and x["intra_n"] == 0:
            continue
        print(
            f"  {c:24s}{_pct(x['corpus_share']):>9s}{_pct(x['global_share']):>8s}"
            f"{_lf(x['global_lift']):>7s}{_pct(x['global_precision']):>8s}"
            f"{_pct(x['intra_share']):>9s}{_lf(x['intra_lift']):>7s}"
            f"{_pct(x['intra_precision']):>8s}"
        )
    g = r["global_totals"]
    print(
        f"  global top: {g['entries']} entries; in gold span {g['in_span']}; in gold+-{PM}: "
        f"{g['in_pm']}; questions with >=1 token in gold+-{PM}: {g['questions_with_pm']}/{r['n_questions']}"
    )

    print(f"[2] FREQUENT in global top (first {N_FREQUENT_PRINT} of {r['top']}; count = questions)")
    for x in r["frequent_global"][:N_FREQUENT_PRINT]:
        print(f"  {x['count']:4d} {x['class']:22s} {x['doc_id']} tok{x['local_token']:>7d} {_rep(x['text'])}")
    print(f"[2b] FREQUENT in intra-doc top (first {N_FREQUENT_PRINT})")
    for x in r["frequent_intra"][:N_FREQUENT_PRINT]:
        print(f"  {x['count']:4d} {x['class']:22s} {x['doc_id']} tok{x['local_token']:>7d} {_rep(x['text'])}")

    print(
        f"[3] HUBS: {N_HUB} tokens in global top for most questions with gold in another document "
        "(other = questions, total = questions with token in global top)"
    )
    for h in r["hubs"]:
        print(
            f"  {h['other_count']:4d} {h['global_top_total_count']:4d} {h['class']:22s} "
            f"{h['doc_id']} tok{h['local_token']:>7d}  {_rep(h['before'])} [{_rep(h['text'])}] {_rep(h['after'])}"
        )
    hr = r["repeated_hubs"]
    print(f"  distinct tokens with >= {HUB_REPEATS} questions (different gold doc): {hr['distinct_tokens']}")
    for c, v in hr["classes"].items():
        print(f"    {c:24s} n={v['n']:6d} share={_pct(v['share'])}%")

    nm = r["near_miss"]
    print(
        f"[4] NEAR-MISS: near (rec2K=0, dist<={NEAR_MISS_THRESHOLD}) n={nm['near']['n']}; "
        f"rec2K=1 n={nm['recall2k_1']['n']}; other misses n={nm['other_misses']['n']}"
    )
    print(f"  {'max token position (gold)':28s}{'near%':>8s}{'rec2K=1%':>10s}{'other%':>9s}")
    for p in POSITIONS:
        print(
            f"  {p:28s}{_pct(nm['near']['position'][p]['share']):>8s}"
            f"{_pct(nm['recall2k_1']['position'][p]['share']):>10s}"
            f"{_pct(nm['other_misses']['position'][p]['share']):>9s}"
        )
    print(f"  {'max token class':28s}")
    all_cls = sorted(
        set(nm["near"]["max_token_class"])
        | set(nm["recall2k_1"]["max_token_class"])
        | set(nm["other_misses"]["max_token_class"])
    )
    for c in all_cls:
        print(
            f"  {c:28s}{_pct(nm['near']['max_token_class'].get(c, {}).get('share')):>8s}"
            f"{_pct(nm['recall2k_1']['max_token_class'].get(c, {}).get('share')):>10s}"
            f"{_pct(nm['other_misses']['max_token_class'].get(c, {}).get('share')):>9s}"
        )

    c = r["check"]
    print(f"[5] CONSISTENCY CHECK (first {c['n']} questions), top-5 peaks (doc,a,b) vs dump head:")
    if c["n"]:
        print(
            f"  match with dump sig and lp: {c['top5_match_sig_dump']}/{c['n']}; "
            f"with recomputed sig: {c['top5_match_sig_recomputed']}/{c['n']}; "
            f"max |recomputed sig - dump sig| = {c['max_abs_diff_sig']:.2e}; "
            f"max |v - dump v| on top-5 = {c['max_abs_diff_v_sig_dump']:.2e}"
        )
        for x in c["questions"]:
            if not x["ok_sig_dump"]:
                print(
                    f"  MISMATCH {x['qid']}: sig {x['sig_recomputed']:.6f} vs dump {x['sig_dump']:.5f}; "
                    f"first diff {x['first_diff_sig_dump']}: {x['detail_sig_dump']}"
                )
    d = r["dump_distances"]
    print(
        f"  recomputed gold distance vs diag: mismatches {d['recomputed_diff_from_diag']}/{d['n']}"
    )
    rm = r.get("mean_recall2k")
    print(
        "  recall@2K reconstructed from saved list: "
        f"{'-' if rm is None else f'{rm:.5f}'}; dump meta: {r.get('recall2k_meta')}"
    )


# ---------------------------------------------------------------------------
# loading: keys, head
# ---------------------------------------------------------------------------


def load_keys(corpus: CorpusData, keys_dir: Path, dev: str):
    import torch

    parts = []
    for i, d in enumerate(corpus.doc_ids):
        n = int(corpus.bounds[i + 1] - corpus.bounds[i])
        k = np.load(keys_dir / f"{d}.keys.npy")
        if k.dtype != np.float16 or k.shape != (n, KEY_DIM):
            raise SystemExit(f"{d}: keys {k.dtype} {k.shape}, expected float16 ({n}, {KEY_DIM})")
        parts.append(k)
    arr = np.concatenate(parts)
    del parts
    t = torch.from_numpy(arr)
    if dev == "cuda":
        t = t.to(dev).float()  # fp32 in VRAM: matching E.compute_keys
    return t


def load_head(dev: str):
    import torch

    import cr
    from cr.indexer.head import IndexerHead

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(CHECKPOINT, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    return head


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON-serializable: {type(o)}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--limit", type=int, default=None, help="first N questions per set")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--out", default="runs/2026-11-26-analyze-tokens")
    p.add_argument("--keys-dir", default=str(KEYS_DIR))
    p.add_argument("--dump-p2r1", default="dump-p2r1-w32k")
    p.add_argument("--dump-lunadev", default="dump-lunadev-w32k")
    a = p.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be >= 1")
    if a.top < 1:
        p.error("--top must be >= 1")

    t_start = time.perf_counter()
    import torch

    from cr.gpu_guard import reject_if_strata_active

    dev = a.device
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA not available")
        priority = _process_priority()  # before loading any model
        print("process priority (observed):", priority, flush=True)
        if priority != "high":
            print("WARNING: non-high priority. OBSERVED PRIORITY: " + priority.upper(), flush=True)
        reject_if_strata_active("analyze_tokens")
    else:
        torch.set_num_threads(CPU_THREADS)
        priority = "not raised (cpu device: avoiding contention with another measurement)"
        print("process priority:", priority, f"; torch threads: {CPU_THREADS}", flush=True)

    # ---- dumps: same corpus, same parameters --------------------------------------------------
    meta_p, rows_p = read_dump(a.dump_p2r1)
    meta_l, rows_l = read_dump(a.dump_lunadev)
    bounds_p = meta_p["bounds"] if "bounds" in meta_p else meta_p["limiti"]
    bounds_l = meta_l["bounds"] if "bounds" in meta_l else meta_l["limiti"]
    if meta_p["doc_ids"] != meta_l["doc_ids"] or bounds_p != bounds_l:
        raise SystemExit("the two dumps do not share the same documents: expected one shared corpus")
    doc_ids = meta_p["doc_ids"]
    hidden_dir = meta_p["hidden_dir"]
    lam = float(meta_p["lam"])
    if Path(meta_p["checkpoint"]).resolve() != CHECKPOINT.resolve():
        print(f"WARNING: dump checkpoint {meta_p['checkpoint']} differs from {CHECKPOINT}")
    win_p = meta_p.get("window", meta_p.get("finestra"))
    if win_p != E.WINDOW:
        raise SystemExit(f"dump window {win_p} != {E.WINDOW}")

    # ---- questions and cache: single read of questions cache ----------------------------------
    all_questions = {k: D.read_jsonl(v) for k, v in QUESTIONS.items()}
    qid_p = {q["qid"] for q in all_questions["p2r1"]}
    qid_l = {q["qid"] for q in all_questions["lunadev"]}
    if qid_p & qid_l:
        print(
            f"WARNING: {len(qid_p & qid_l)} overlapping qids between sets: "
            "question cache is keyed by qid only"
        )
    q_cache = Path(hidden_dir) / "questions.pt"
    if not q_cache.is_file() and (Path(hidden_dir) / "domande.pt").is_file():
        q_cache = Path(hidden_dir) / "domande.pt"
    hq = E.cached_questions(q_cache, all_questions["p2r1"] + all_questions["lunadev"])
    if hq is None:
        raise SystemExit("question cache missing or incomplete (questions.pt / domande.pt)")

    # ---- corpus, keys, head -------------------------------------------------------------------
    corpus = load_corpus(doc_ids, hidden_dir)
    if not np.array_equal(corpus.bounds, np.asarray(bounds_p, dtype=np.int64)):
        raise SystemExit("corpus bounds differ from dump meta")
    for name, dl in all_questions.items():
        missing = {q["doc_id"] for q in dl} - set(doc_ids)
        if missing:
            raise SystemExit(f"{name}: documents missing from corpus: {sorted(missing)[:3]}")
    keys_dir = Path(a.keys_dir)
    keys = load_keys(corpus, keys_dir, dev)
    if keys.shape[0] != corpus.n_tokens:
        raise SystemExit(f"keys {keys.shape[0]} != tokens {corpus.n_tokens}")
    head = load_head(dev)
    dtype_head = E._param_dtype(head)
    valid_np = ~corpus.excluded
    ctx = {
        "corpus": corpus,
        "head": head,
        "keys": keys,
        "dev": dev,
        "dtype_head": dtype_head,
        "hq": hq,
        "lam": lam,
        "valid_np": valid_np,
        "valid": torch.from_numpy(valid_np).to(dev),
        "dtok_t": torch.from_numpy(corpus.dtok.astype(np.int64)).to(dev),
    }
    ctx["lo"], ctx["hi"] = E.smoothing_indices(corpus.bounds, E.SMOOTHING, dev)
    print(
        f"corpus {len(doc_ids)} docs, {corpus.n_tokens} tokens; keys {tuple(keys.shape)} {keys.dtype} "
        f"on {dev}; load {time.perf_counter() - t_start:.0f}s",
        flush=True,
    )

    n_check = N_CHECK
    set_results = {}
    for name, meta, rows, dump_name in (
        ("p2r1", meta_p, rows_p, a.dump_p2r1),
        ("lunadev", meta_l, rows_l, a.dump_lunadev),
    ):
        dl = all_questions[name]
        if a.limit is not None:
            dl = dl[: a.limit]
        print(f"PROCESSING {name}: {len(dl)} questions", flush=True)
        set_results[name] = process_set(
            name,
            dump_name,
            dl,
            rows,
            ctx,
            a.top,
            n_check,
            print_every=200,
        )
        set_results[name]["questions_file"] = str(QUESTIONS[name])
        # consistency check: reconstructed recall@2K vs dump meta (full set only)
        meta_check = meta.get("recall_rrf_prior_check") or meta.get("controllo_recall_rrf_prior") or {}
        set_results[name]["recall2k_meta"] = (
            meta_check.get("recall@2K") if a.limit is None else None
        )

    base_excluded = np.bincount(corpus.cls[corpus.excluded].astype(np.intp), minlength=K)
    print_corpus(corpus, base_excluded)
    for name in set_results:
        print_set(set_results[name])

    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "version": VERSION,
        "device": dev,
        "limit": a.limit,
        "top": a.top,
        "params": {
            "pm": PM,
            "context_chars": CONTEXT_CHARS,
            "n_check": n_check,
            "n_check_peaks": N_CHECK_PEAKS,
            "near_miss_threshold_chars": NEAR_MISS_THRESHOLD,
            "hub_repeats": HUB_REPEATS,
            "n_hub": N_HUB,
            "lam": lam,
            "smoothing": E.SMOOTHING,
            "window": E.WINDOW,
            "keys_dir": str(keys_dir),
            "checkpoint": str(CHECKPOINT),
            "hidden_dir": str(hidden_dir),
            "process_priority": priority,
        },
        "corpus": {
            "n_documents": len(doc_ids),
            "n_tokens": corpus.n_tokens,
            "n_valid": int(valid_np.sum()),
            "n_excluded": int(corpus.excluded.sum()),
            "excluded_by_class": {CLASSES[k]: int(base_excluded[k]) for k in range(K)},
            "base_valid_by_class": {
                CLASSES[k]: int(np.sum(corpus.cls[valid_np] == k)) for k in range(K)
            },
        },
        "sets": set_results,
        "total_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8"
    )
    print("\nresults:", out / "results.json", f"({results['total_seconds']} s)")
    if dev == "cuda":
        del keys, head, ctx
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
