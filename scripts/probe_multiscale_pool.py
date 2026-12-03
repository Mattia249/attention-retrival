"""Multiscale pooling probe over the same per-token vectors, dev1 only."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import zip_longest

import numpy as np
import torch

import probe6_dev1 as dev
from cr.search.semantic import TILE, Encoder, SemanticIndex, interleave
from cr.train import data
from cr.train import fast_eval as E
from final_system import _process_priority
from probe6_common import ROOT, cluster_bootstrap

OUT = ROOT / "runs/2026-11-28-audit-studente"


class Scale:
    def __init__(self, index: SemanticIndex, width: int):
        spans = index.spans
        # A short window spans 3 tiles. The longer window starts (width - 3) tiles later.
        step = width - 3
        starts = np.flatnonzero(spans[:-step, 0] == spans[step:, 0])
        ends = starts + step
        self.spans = np.column_stack([spans[starts, 0], spans[starts, 1], spans[ends, 2]])
        self.docs = torch.as_tensor(self.spans[:, 0], device="cuda")
        self.tile = index.tiles[starts, 0]
        self.width = width

    def search(self, reduced, prior, n=16):
        # Progressive max-reduction keeps only one query x windows tensor in VRAM.
        best = reduced[:, self.tile]
        for t in range(1, self.width):
            torch.maximum(best, reduced[:, self.tile + t], out=best)
        score = best.float().sum(0)
        valid = torch.isfinite(score)
        score += 0.5 * score[valid].std(unbiased=False) * prior[self.docs]
        sc = score.cpu().numpy()
        radius = TILE * self.width // 2
        occupied = defaultdict(list)
        out = []
        for i in np.argsort(-sc, kind="stable"):
            if not np.isfinite(sc[i]):
                break
            d, a, b = map(int, self.spans[i])
            c = (a + b) // 2
            if any(abs(c - p) < radius for p in occupied[d]):
                continue
            occupied[d].append(c)
            out.append((d, a, b))
            if len(out) == n:
                break
        return out


def tile_maxima(index: SemanticIndex, q):
    blocks = []
    for a in range(0, len(index.vec), 131072):
        sim = q @ index.vec[a : a + 131072].T
        sim.masked_fill_(~index.ok[None, a : a + 131072], float("-inf"))
        blocks.append(sim.reshape(len(q), -1, TILE).amax(2))
    return torch.cat(blocks, dim=1)


def blend(wlist, mid, long_wins):
    # Preserve internal ordering of each scale and the trailing suffix of the original mix.
    out = []
    for i, pair in enumerate(zip_longest(mid, long_wins)):
        out.extend(wlist[6 * i : 6 * (i + 1)])
        out.extend(w for w in pair if w is not None)
    out.extend(wlist[6 * max(len(mid), len(long_wins)) :])
    unique = {}
    for w in out:
        unique.setdefault(tuple(w[:3]), w)
    return list(unique.values())


@torch.inference_mode()
def main():
    priority = _process_priority()
    print(priority, flush=True)
    torch.set_num_threads(3)
    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    questions = {q["qid"]: q["question"] for q in data.read_jsonl(dev.QUESTIONS_JSONL)}
    valid = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    encoder = Encoder()
    index = SemanticIndex(corpus, encoder)
    scales = [Scale(index, width) for width in (6, 12)]
    records = []
    for r in rows:
        qid = r["qid"]
        if qid not in valid:
            continue
        q = encoder.query(questions[qid])
        mix = interleave(r["rrf"], index.search(q, r["lp"]))
        red = tile_maxima(index, q)
        prior = torch.as_tensor(r["lp"], device="cuda", dtype=torch.float32)
        updated = blend(mix, *(s.search(red, prior) for s in scales))
        record = {"group": groups[r["doc_id"]]}
        spans = (r.get("gold") or r["oro"])["spans"]
        for name, wlist in (("mix", mix), ("multi", updated)):
            for k in (128, 256):
                iv = [w[:3] for w in wlist[:k]]
                record[name, f"pool{k}"] = E.token_span_coverages(
                    iv, corpus, r["di"], spans[:1]
                )[0]
            cov = E.token_span_coverages(
                E.apply_budget(wlist, 2048), corpus, r["di"], spans
            )
            record[name, "first"] = cov[0]
            record[name, "every"] = min(cov)
        records.append(record)
        if len(records) % 100 == 0:
            print(len(records), "questions", flush=True)
    assert len(records) == len(valid)
    report = {"n": len(records), "priority": priority}
    for met in ("pool128", "pool256", "first", "every"):
        a, b = [
            np.array([r[name, met] >= 0.5 for r in records], float) for name in ("mix", "multi")
        ]
        report[met] = {
            "mix": float(a.mean()),
            "multi": float(b.mean()),
            "delta_ci95": cluster_bootstrap(b - a, [r["group"] for r in records]),
        }
    (OUT / "multiscale.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
