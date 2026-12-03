"""Why does the head pick the wrong document? Top-5 analysis on 'in-doc ok, corpus ko' questions.

Measures: (1) hubness (the same windows win across many distinct questions), (2) how often
wrong winners still contain the answer text (false errors / duplicate documents),
(3) breakdown by document vs wrong-position-in-same-document, (4) readable examples.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main(argv=None) -> int:
    import torch

    import cr
    from cr.indexer.head import IndexerHead
    from cr.paths import ROOT
    from cr.train import data as D
    from cr.train import fast_eval as E

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--diagnosis", required=True, help="runs/.../ folder containing per_question.jsonl")
    p.add_argument("--hidden-dir", default=str(ROOT / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument("--questions", default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"))
    p.add_argument("--examples", type=int, default=12)
    a = p.parse_args(argv)

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    questions = D.read_jsonl(a.questions)
    doc_ids = sorted({q["doc_id"] for q in questions})
    corpus = E.DevCorpus.load(a.hidden_dir, doc_ids)
    q_cache = Path(a.hidden_dir) / "questions.pt"
    if not q_cache.is_file() and (Path(a.hidden_dir) / "domande.pt").is_file():
        q_cache = Path(a.hidden_dir) / "domande.pt"
    hq = E.cached_questions(q_cache, questions)
    if hq is None:
        raise SystemExit(f"Question cache missing or incomplete: {q_cache}")
    dev = "cuda"
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.compute_keys(head, corpus, dev)
    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(corpus.bounds, E.SMOOTHING, dev)

    with (Path(a.diagnosis) / "per_question.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    per = {(r.get("system") or r.get("sistema"), r["qid"]): r for r in rows}
    sel = [
        q
        for q in questions
        if per[("head_in_doc", q["qid"])]["recall@2K"] == 1 and per[("head", q["qid"])]["recall@2K"] == 0
    ]
    print(f"questions in-doc ok / corpus ko: {len(sel)} of {len(questions)}")

    def window_text(d, x, y):
        s = int(corpus.bounds[d])
        off = corpus.offsets[d]
        return corpus.texts[doc_ids[d]][int(off[x - s, 0]) : int(off[y - s - 1, 1])]

    # top-1 across ALL questions for hubness
    top1_all = []
    top5_sel = {}
    with torch.no_grad():
        for q in questions:
            h, start = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sc = E.token_scores(head, qq[start:].float(), ww[start:].float(), keys)
            sm = E.smooth_scores(sc, valid, lo, hi)
            win = E.pick_windows(sm, corpus.bounds, E.WINDOW, 5)
            top1_all.append((q["qid"], win[0] if win else None))
            top5_sel[q["qid"]] = win

    # (1) hubness: top-1 windows coinciding (same doc, centers < 96 tokens apart) across questions
    centers = [(qid, f[0], (f[1] + f[2]) // 2) for qid, f in top1_all if f]
    clusters = []  # greedy clustering
    for qid, d, c in centers:
        for k in clusters:
            if k["d"] == d and abs(k["c"] - c) < 96:
                k["n"] += 1
                k["qids"].append(qid)
                break
        else:
            clusters.append({"d": d, "c": c, "n": 1, "qids": [qid]})
    clusters.sort(key=lambda k: -k["n"])
    n_hub = sum(k["n"] for k in clusters if k["n"] >= 3)
    print(
        f"\n(1) hubness: {len(clusters)} distinct top-1 regions across {len(centers)} questions; "
        f"{n_hub} questions ({n_hub / max(1, len(centers)):.1%}) have a top-1 region winning >=3 times"
    )
    for k in clusters[:8]:
        t = window_text(k["d"], k["c"] - 48, k["c"] + 48)
        print(f"   {k['n']:3d} questions  doc={doc_ids[k['d']][:40]}  «{norm(t)[:110]}»")

    # (2)-(4) over in-doc ok / corpus ko cases
    same_doc = other_doc = 0
    contains = 0
    winning_docs = Counter()
    examples = []
    for q in sel:
        win = top5_sel[q["qid"]]
        if not win:
            continue
        d0, x0, y0, _ = win[0]
        if doc_ids[d0] == q["doc_id"]:
            same_doc += 1
        else:
            other_doc += 1
        winning_docs[doc_ids[d0]] += 1
        ans = norm(q["answer_text"])
        txt = norm(" ".join(window_text(d, x, y) for d, x, y, _ in win))
        if ans and ans in txt:
            contains += 1
        if len(examples) < a.examples:
            examples.append((q, win, d0, x0, y0))
    n = max(1, same_doc + other_doc)
    print(
        f"\n(2) wrong top-1: same document (wrong offset) {same_doc} ({same_doc / n:.0%}), "
        f"other document {other_doc} ({other_doc / n:.0%})"
    )
    print(
        f"    answer text still appears in wrong top-5: {contains}/{len(sel)} "
        f"({contains / max(1, len(sel)):.0%})  [false errors: duplicates or repeated answers]"
    )
    print(
        f"(3) documents winning erroneously: {len(winning_docs)} distinct; top 5: "
        f"{[(d[:28], c) for d, c in winning_docs.most_common(5)]}"
    )

    # topical: same company? check doc_id prefix
    pref = lambda s: re.split(r"[_\-\. ]", s)[0]
    same_family = sum(
        1
        for q in sel
        if top5_sel[q["qid"]] and pref(doc_ids[top5_sel[q["qid"]][0][0]]) == pref(q["doc_id"])
    )
    print(f"    winner shares doc_id prefix with gold (same family?): {same_family}/{len(sel)}")
    print("\n(4) examples:")
    for q, _win, d0, x0, y0 in examples:
        print(f"- [{q['type']}] Q: {q['question'][:150]}")
        print(f"    gold : doc={q['doc_id'][:34]} «{norm(q['answer_text'])[:100]}»")
        print(f"    top-1: doc={doc_ids[d0][:34]} «{norm(window_text(d0, x0, y0))[:130]}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
