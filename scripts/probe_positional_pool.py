"""Positional generator over document tokens, dev1 experiment at K=128.

Run from repo root: .venv/Scripts/python scripts/probe_positional_pool.py.
Rules frozen in runs/2026-11-28-audit-studente/PROTOCOLLO_GENERATORE.txt.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections import defaultdict

import numpy as np

import probe6_dev1 as dev
from cr.train import data
from cr.train import fast_eval as E
from probe6_common import ROOT, cluster_bootstrap

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
OUT = ROOT / "runs/2026-11-28-audit-studente"


class PositionalIndex:
    def __init__(self, corpus):
        self.bounds = corpus.bounds
        self.post = defaultdict(dict)
        for d, doc_id in enumerate(corpus.doc_ids):
            words, starts = [], []
            for m in WORD_RE.finditer(corpus.texts[doc_id]):
                words.append(m.group().casefold())
                starts.append(m.start())
            tok = np.searchsorted(corpus.offsets[d][:, 1], starts, side="right")
            pos = defaultdict(list)
            for w, t in zip(words, tok, strict=True):
                if t < len(corpus.offsets[d]) and not corpus.excluded[self.bounds[d] + t]:
                    pos[w].append(t)
            for w, positions in pos.items():
                self.post[w][d] = np.array(positions, np.int32)
        self.idf = {
            w: math.log((len(corpus.doc_ids) + 1) / (len(v) + 0.5)) for w, v in self.post.items()
        }

    def propose(self, question, prior, existing, n=32):
        terms = {w.casefold() for w in WORD_RE.findall(question)} & self.idf.keys()
        terms = sorted(terms, key=lambda w: (-self.idf[w], w))[:12]
        starts, values, doc_arr = [], [], []
        for d, (s, e) in enumerate(zip(self.bounds[:-1], self.bounds[1:], strict=True)):
            occ = [(self.post[w][d], self.idf[w]) for w in terms if d in self.post[w]]
            if not occ:
                continue
            a = np.unique(
                np.clip(np.concatenate([pos for pos, _ in occ]) - 48, 0, max(0, e - s - 96))
            )
            score = np.zeros(len(a))
            for pos, idf in occ:
                tf = pos.searchsorted(a + 96) - pos.searchsorted(a)
                score += idf * tf / (1 + tf)
            starts.append(a + s)
            values.append(score)
            doc_arr.append(np.full(len(a), d))
        if not values:
            return []
        a, sc, doc = map(np.concatenate, (starts, values, doc_arr))
        sc += 0.5 * sc.std() * np.asarray(prior)[doc]
        seen = defaultdict(list)
        for d, x, y, *_ in existing:
            seen[d].append((x, y))
        out = []
        for i in np.argsort(-sc, kind="stable"):
            d, x = int(doc[i]), int(a[i])
            y = min(x + 96, int(self.bounds[d + 1]))
            if any(2 * (min(y, b) - max(x, a0)) >= min(y - x, b - a0) for a0, b in seen[d]):
                continue
            out.append((d, x, y))
            seen[d].append((x, y))
            if len(out) >= n:
                break
        return out


def blend(wlist, new_wins):
    out = []
    for i, window in enumerate(wlist[:96]):
        out.append(window)
        if (i + 1) % 3 == 0 and i // 3 < len(new_wins):
            out.append(new_wins[i // 3])
    seen = {tuple(w[:3]) for w in out}
    return out + [w for w in wlist[96:] if tuple(w[:3]) not in seen]


def main():
    meta, rows = dev.load_dump(dev.CHECKPOINT["vecchio"][0])
    corpus = E.DevCorpus.load(meta["hidden_dir"], meta["doc_ids"])
    qs = {q["qid"]: q["question"] for q in data.read_jsonl(dev.QUESTIONS_JSONL)}
    valid = set(dev.valid_qids())
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        groups = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    t0 = time.perf_counter()
    index = PositionalIndex(corpus)
    print(f"Index ready in {time.perf_counter() - t0:.1f} s", flush=True)
    results = []
    for r in rows:
        if r["qid"] not in valid:
            continue
        wlist = r["rrf"]
        t0 = time.perf_counter()
        new_wins = index.propose(qs[r["qid"]], r["lp"], wlist[:96])
        mix = blend(wlist, new_wins)
        record = dict(
            qid=r["qid"], group=groups[r["doc_id"]], ms=1000 * (time.perf_counter() - t0)
        )
        spans = (r.get("gold") or r["oro"])["spans"]
        for name, order in (("base", wlist), ("mix", mix)):
            for met, iv in (
                ("pool", [w[:3] for w in order[:128]]),
                ("2K", E.apply_budget(order, 2048)),
            ):
                cov = E.token_span_coverages(iv, corpus, r["di"], spans[:1])
                record[f"{name}_{met}"] = cov[0]
        results.append(record)
    assert {r["qid"] for r in results} == valid and len(results) == len(valid)
    with (OUT / "generator_questions.jsonl").open("w", encoding="utf8") as f:
        for r in results:
            print(json.dumps(r), file=f)
    out = {
        "ms_p50_p95": np.percentile([r["ms"] for r in results], [50, 95]).tolist(),
        "n": len(results),
    }
    for met in ["pool", "2K"]:
        old, new = [
            np.array([r[f"{name}_{met}"] >= 0.5 for r in results], float)
            for name in ["base", "mix"]
        ]
        out[met] = {
            "base": float(old.mean()),
            "mix": float(new.mean()),
            "gains": int((new > old).sum()),
            "losses": int((new < old).sum()),
            "delta_ci": cluster_bootstrap(new - old, [r["group"] for r in results]),
        }
    (OUT / "generator.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
