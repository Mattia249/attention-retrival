"""Boundary snapping experiment at fixed index and ranking."""

from __future__ import annotations

import csv
import json
import re

import numpy as np

import probe6_dev1 as dev
from cr.train import fast_eval as E
from probe6_common import ROOT, cluster_bootstrap

OUT = ROOT / "runs/2026-11-28-audit-studente"
SEGMENT_END = re.compile(r"\n+|[.?!;](?=\s|$)")


def segment_bounds(corpus):
    out = []
    for doc_id, off, base in zip(corpus.doc_ids, corpus.offsets, corpus.bounds[:-1], strict=True):
        text = corpus.texts[doc_id]
        chars = [x.end() for x in SEGMENT_END.finditer(text)]
        tokens = np.searchsorted(off[:, 1], chars, side="right")
        out.append(base + np.unique(np.r_[0, tokens, len(off)]))
    return out


def rewrite_windows(wlist, seg_bounds):
    for d, a, b, *_ in wlist:
        bounds = seg_bounds[d]
        center = (a + b - 1) // 2
        i = np.searchsorted(bounds, center, side="right") - 1
        s, e = map(int, bounds[i : i + 2])
        yield (d, s, e) if 24 <= e - s <= 144 else (d, a, b)


def main():
    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    seg_bounds = segment_bounds(corpus)
    valid = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        families = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    records = []
    for r in rows:
        if r["qid"] not in valid:
            continue
        spans = (r.get("gold") or r["oro"])["spans"]
        record = {"qid": r["qid"], "group": families[r["doc_id"]]}
        orders = {"base": r["rrf"], "boundaries": rewrite_windows(r["rrf"], seg_bounds)}
        for name, wlist in orders.items():
            coverages = E.token_span_coverages(
                E.apply_budget(wlist, 2048), corpus, r["di"], spans
            )
            record[name] = {"first": coverages[0], "every": min(coverages)}
        records.append(record)
    assert len(records) == len(valid)
    report = {"n": len(records)}
    for met in ("first", "every"):
        base, modified = [
            np.array([r[name][met] >= 0.5 for r in records], float) for name in ("base", "boundaries")
        ]
        report[met] = {
            "base": float(base.mean()),
            "boundaries": float(modified.mean()),
            "delta_ci95": cluster_bootstrap(modified - base, [r["group"] for r in records]),
        }
    (OUT / "boundaries.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
