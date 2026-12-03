"""RRF with overlap agreement on fixed dev1 candidates."""

from __future__ import annotations

import csv
import json

import numpy as np

import probe6_dev1 as dev
from cr.train import fast_eval as E
from probe6_common import ROOT, cluster_bootstrap

OUT = ROOT / "runs/2026-11-28-audit-studente"


def rrf_two(left, right, min_half):
    ranked = []
    for side, (wlist, other) in enumerate(((left, right), (right, left))):
        cand = np.asarray([w[:3] for w in other], dtype=np.int64).reshape(-1, 3)
        doc, a, b = cand.T
        for i, (d, x, y, *_) in enumerate(wlist):
            overlap = np.minimum(b, y) - np.maximum(a, x)
            ok = (doc == d) & (overlap > 0)
            if min_half:
                ok &= overlap * 2 >= np.minimum(y - x, b - a)
            score = 1 / (61 + i)
            if ok.any():
                score += 1 / (61 + int(np.argmax(ok)))
            ranked.append((-score, side, i, (d, x, y)))
    # Tuple sort uses the same rank tie-breaking as production.
    dedup = dict.fromkeys(item[-1] for item in sorted(ranked))
    return list(dedup)[:400]


def main():
    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    valid = set(dev.valid_qids())
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        families = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    records = []
    for r in rows:
        if r["qid"] not in valid:
            continue
        head, bm25 = r["head"][:300], r["bm25"]
        assert rrf_two(head, bm25, False) == [tuple(w[:3]) for w in r["rrf"]]
        fusions = {"base": r["rrf"], "half": rrf_two(head, bm25, True)}
        outcome = {"group": families[r["doc_id"]]}
        spans = (r.get("gold") or r["oro"])["spans"]
        for name, wlist in fusions.items():
            iv = E.apply_budget(wlist, 2048)
            per_span = E.token_span_coverages(iv, corpus, r["di"], spans)
            outcome[name] = [per_span[0] >= 0.5, min(per_span) >= 0.5]
        records.append(outcome)
    assert len(records) == len(valid)
    report = {"n": len(records)}
    for i, name in enumerate(("first", "every")):
        a, b = [np.array([r[s][i] for r in records], float) for s in ("base", "half")]
        report[name] = {
            "base": float(a.mean()),
            "half_threshold": float(b.mean()),
            "delta_ci95": cluster_bootstrap(b - a, [r["group"] for r in records]),
        }
    (OUT / "rrf_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
