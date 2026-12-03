"""Non-preregistered descriptive details from the candidate-pool oracle (CPU only).

Reads ``runs/2026-11-27-oracle-pool/<name>/per_question.jsonl`` (or legacy
``runs/2026-11-27-oracolo-pool/<name>/per_question.jsonl``) and the corresponding candidate dump,
computing:

1. effective production depth at 2K: how many RRF windows are consumed to fill the budget
   (median, quartiles), to read alongside oracle depths K;
2. type-(c) misses (ranking) broken down by minimum depth at which gold is recoverable:
   within rrf[:50], rrf[:128], rrf[:400], or full pool only;
3. cross-tabulation of 2K misses against docs/06 §13 taxonomy (``dist_ret_2K <= 400``: returned
   window near gold) and classes (a)-(d);
4. how many questions have production coverage > 1 (``gold_coverage`` quirk: adjacent intervals
   may share a character and their count is not merged).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/oracle_details.py --name p4dev1-old --dump dump-p4dev1-w32k
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.train import fast_eval as E  # noqa: E402

B2K = 2048


def effective_depth(wlist, budget: int = B2K) -> int:
    """Number of windows from ``wlist`` consumed to fill ``budget`` unique tokens."""
    used = 0
    by_doc: dict[int, list[tuple[int, int]]] = {}
    for idx, (d, a, b, *_) in enumerate(wlist, 1):
        taken = by_doc.setdefault(d, [])
        new_parts = E._subtract(a, b, taken)
        for x, y in new_parts:
            taken.append((x, y))
            used += y - x
        if used >= budget:
            return idx
    return len(wlist)


def _is_valid(row: dict) -> bool:
    return bool(row["valid"] if "valid" in row else row["valida"])


def _class50(row: dict) -> str:
    return row.get("class50") or row["classe50"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="subfolder under runs/2026-11-27-oracle-pool/")
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--valid-only", action="store_true")
    args = p.parse_args(argv)

    base = ROOT / "runs" / "2026-11-27-oracle-pool" / args.name
    if not base.is_dir():
        base = ROOT / "runs" / "2026-11-27-oracolo-pool" / args.name
    pq = [json.loads(line) for line in (base / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    folder = ROOT / "runs" / f"{args.data_run}-{args.dump}"
    cand_file = folder / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = folder / "candidati.jsonl"
    dump = {}
    with cand_file.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                dump[r["qid"]] = r
    if args.valid_only:
        pq = [x for x in pq if _is_valid(x)]

    depth = np.array([effective_depth(dump[x["qid"]]["rrf"]) for x in pq])
    q1, q2, q3 = np.percentile(depth, [25, 50, 75])
    p_gt1 = sum(1 for x in pq for v in x["P"].values() if v > 1 + 1e-9)
    p_gt1_2k = sum(1 for x in pq if x["P"]["2K"] > 1 + 1e-9)

    miss = [x for x in pq if _class50(x) != "ok"]
    c = [x for x in miss if _class50(x) == "c"]

    def level(x):
        pr = x["prof"]
        for k in ("50", "128", "400"):
            if pr[k]["R2K"] >= 0.5:
                return f"<=rrf[:{k}]"
        return "full pool only"

    levels = Counter(level(x) for x in c)
    # cross-tab against docs/06 §13 taxonomy (dist_ret_2K <= 400 = returned window near gold)
    near = Counter()
    for x in miss:
        d = dump[x["qid"]]["diag"].get("dist_ret_2K")
        v = "returned near (<=400)" if d is not None and d <= 400 else "returned far or none (>400)"
        near[(v, _class50(x))] += 1

    print(
        f"== {args.name} ({'valid' if args.valid_only else 'all'}): "
        f"n={len(pq)}, misses at 2K (50%)={len(miss)}, of which (c)={len(c)}"
    )
    print(
        f"effective production depth at 2K (RRF windows consumed): "
        f"median {q2:.0f}, quartiles {q1:.0f}-{q3:.0f}, min {depth.min()}, max {depth.max()}"
    )
    print("misses (c) by minimum recovery depth:", dict(levels))
    for v in ("returned near (<=400)", "returned far or none (>400)"):
        row = {c_: near[(v, c_)] for c_ in "abcd" if near[(v, c_)]}
        print(f"  {v:32s} {sum(row.values()):4d}  by class: {row}")

    # wrong document vs wrong position inside gold document? dist_ret_2K None = no window
    # returned (within 2K) in the gold document
    doc_ret = Counter()
    for x in c:
        d = dump[x["qid"]]["diag"].get("dist_ret_2K")
        if d is None:
            doc_ret["no window returned in gold doc (wrong document)"] += 1
        elif d <= 400:
            doc_ret["returned in gold doc, near (<=400 chars)"] += 1
        else:
            doc_ret["returned in gold doc, far (>400 chars)"] += 1
    print("misses (c): where the 2K returned tokens go:", dict(doc_ret))
    print(
        f"questions with production coverage > 1 (gold_coverage quirk): "
        f"{p_gt1_2k} at 2K ({p_gt1} across all budgets)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
