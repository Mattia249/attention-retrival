"""System recall on dev v2 by base regime, over valid questions only (CPU only, no torch).

Reads dump ``runs/<date>-<dump>/candidates.jsonl`` (or legacy ``candidati.jsonl``; production RRF
list per question) and ``valide.jsonl`` from ``validate_v2.py``. For each valid (question, base):

  * ``grande`` regime: full RRF list (base = entire split, matching the dump);
  * ``tipica`` / ``difficile`` regimes: same RRF list *filtered* to documents in that base
    (approximation: the dump was computed over the whole split; head, BM25, and prior are not
    recomputed on the base alone, so the estimate is conservative for the list but optimistic for
    the prior, which picks the right document more easily among fewer docs).

Metrics per budget 1K..12K: recall (first gold span coverage >= 50%), mean coverage, share of
questions with coverage >= 90%. Document-cluster bootstrap intervals (seed 0).
Slices: type, language, lexical overlap tertile.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/eval_dev_v2.py --dump dump-p4dev1-w32k \\
      --questions data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valid data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-eval-dev1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402

BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = [E._budget_name(b) for b in BUDGETS]


def _minimal_corpus(meta: dict, hidden_dir: Path):
    """Only ``bounds`` and ``offsets`` (all ``gold_coverage`` needs): no hidden states or texts."""
    bounds = meta["bounds"] if "bounds" in meta else meta["limiti"]
    return SimpleNamespace(
        bounds=np.array(bounds, dtype=np.int64),
        offsets=[H.read_offsets(hidden_dir, d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )


def _ci(v: np.ndarray, doc: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean and 95% CI by document-cluster resampling."""
    if len(v) == 0:
        return None
    ud, inv = np.unique(doc, return_inverse=True)
    total = np.bincount(inv, weights=v, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = total[idx].sum(1) / n[idx].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _fmt(x) -> str:
    return "      -        " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def _lexical_overlap(q: dict) -> float:
    return float(q["lexical_overlap"] if "lexical_overlap" in q else q["sovrapposizione_lessicale"])


def _lang(q: dict) -> str | None:
    return q.get("language") or q.get("lingua")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--questions", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--bases", default=str(ROOT / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--hidden-dir", default=str(ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--list", default="rrf", choices=("rrf", "head", "bm25"), help="dump list to evaluate")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    folder = ROOT / "runs" / f"{args.data_run}-{args.dump}"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    corpus = _minimal_corpus(meta, Path(args.hidden_dir))
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}

    questions = {}
    for r in map(json.loads, Path(args.questions).read_text(encoding="utf-8").splitlines()):
        questions[r["qid"]] = r
    valid_map = {}
    for r in map(json.loads, Path(args.valid).read_text(encoding="utf-8").splitlines()):
        valid_map[r["qid"]] = r
    bases = {
        b["id"]: b
        for b in json.loads(Path(args.bases).read_text(encoding="utf-8"))["per_split"][args.split]
    }

    # overlap tertiles over all questions in the dump file
    ov = np.array([_lexical_overlap(questions[q]) for q in questions])
    t1, t2 = np.quantile(ov, [1 / 3, 2 / 3])

    def metrics(row: dict, q: dict, allowed: set[int] | None) -> dict:
        wlist = [tuple(x[:4]) for x in row[args.list]]
        if allowed is not None:
            wlist = [x for x in wlist if x[0] in allowed]
        di = doc_idx[q["doc_id"]]
        span = [tuple(q["answer_char_spans"][0])]
        out = {}
        for b, name in zip(BUDGETS, BUDGET_NAMES):
            iv = E.apply_budget(wlist, b)
            out[name] = E.gold_coverage(iv, corpus, di, span)
        return out

    cand_file = folder / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = folder / "candidati.jsonl"
    dump_rows = {}
    for line in cand_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            dump_rows[r["qid"]] = r

    records = []
    for qid, r in dump_rows.items():
        q = questions[qid]
        v = valid_map.get(qid)
        vb = ((v or {}).get("valid_in_bases") or (v or {}).get("valida_in_basi")) or {}
        # large regime: always available, including unvalidated questions ("all" row)
        m_all = metrics(r, q, None)
        records.append(dict(qid=qid, regime="grande_all", base="grande", doc=q["doc_id"], q=q, cov=m_all))
        if v is None:
            continue
        for bid, val in vb.items():
            b = bases[bid]
            allowed = None if b["regime"] == "grande" else {doc_idx[d] for d in b["doc_ids"] if d in doc_idx}
            m = m_all if allowed is None else metrics(r, q, allowed)
            reg = b["regime"]
            records.append(
                dict(
                    qid=qid,
                    regime=reg,
                    base=bid,
                    doc=q["doc_id"],
                    q=q,
                    cov=m,
                    valid=(True if val is True else False if val is False else None),
                )
            )

    def in_slice(q: dict, kind: str):
        return {
            "puntuale": q["type"] == "puntuale",
            "tabella": q["type"] == "tabella",
            "it": _lang(q) == "it",
            "en": _lang(q) == "en",
            "ov_low": _lexical_overlap(q) <= t1,
            "ov_mid": t1 < _lexical_overlap(q) <= t2,
            "ov_high": _lexical_overlap(q) > t2,
        }[kind]

    slices = ["all", "puntuale", "tabella", "it", "en", "ov_low", "ov_mid", "ov_high"]

    def table_row(sel: list[dict]):
        if not sel:
            return None
        doc = np.array([hash(s["doc"]) for s in sel])
        out = {"n": len(sel), "n_questions": len({s["qid"] for s in sel})}
        for name in BUDGET_NAMES:
            c = np.array([s["cov"][name] for s in sel])
            out[f"recall@{name}"] = _ci((c >= E.COVERAGE_THRESHOLD).astype(float), doc)
            out[f"cov@{name}"] = _ci(c, doc)
            out[f"q90@{name}"] = _ci((c >= 0.9).astype(float), doc)
        return out

    results = {}
    sets = {
        "large, all questions (unvalidated)": [r for r in records if r["regime"] == "grande_all"],
        "large, valid": [r for r in records if r["regime"] == "grande" and r["valid"] is True],
        "typical, valid": [r for r in records if r["regime"] == "tipica" and r["valid"] is True],
        "hard, valid": [r for r in records if r["regime"] == "difficile" and r["valid"] is True],
        "typical, all (unvalidated)": [r for r in records if r["regime"] == "tipica"],
        "hard, all (unvalidated)": [r for r in records if r["regime"] == "difficile"],
    }
    for name, sel in sets.items():
        results[name] = {}
        print(f"\n== {name}: {len(sel)} pairs ==")
        print(
            f"{'slice':10s} {'n':>5s}  "
            + "  ".join(f"{'rec@' + k:>16s}" for k in ("1K", "2K", "12K"))
            + f"  {'cov@2K':>16s}  {'>=90%@2K':>16s}"
        )
        for f in slices:
            s = sel if f == "all" else [x for x in sel if in_slice(x["q"], f)]
            t = table_row(s)
            results[name][f] = t
            if t is None:
                continue
            print(
                f"{f:10s} {t['n']:5d}  "
                + "  ".join(_fmt(t[f"recall@{k}"]) for k in ("1K", "2K", "12K"))
                + f"  {_fmt(t['cov@2K'])}  {_fmt(t['q90@2K'])}"
            )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote", out / "results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
