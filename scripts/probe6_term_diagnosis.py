"""Probe 6, post-hoc diagnostic (descriptive only): what are the new terms of the chosen config?

On the 300 training questions, with configuration locked in ``scelta_sonda6.json``: share of new terms
that are morphological variants of a question word (common prefix >= 4 chars), non-Latin share, and
pairwise accuracy (IDF weight, confoundable negatives excluding overlaps) using all terms vs only
NON-variant terms, with the same frequency-matched control (controls re-sampled over remaining terms).
No dev1 numbers. Writes ``runs/2026-11-28-sonda6/term_diagnosis.json``.
"""

from __future__ import annotations

import json

import numpy as np

from probe6_common import (
    Log,
    cluster_bootstrap,
    fmt,
    gpu_guard,
    load_pairs,
    overlaps,
    pair_acc,
    pair_window_ids,
)
from probe6_logit_lens import (
    CONFOUNDABLE,
    CONTROL_SEED,
    OUT,
    SUFFIXES,
    Lens,
    control_populations,
    extract_controls,
    lang_idf,
    prepare,
    question_excluded,
    top_terms,
    window_score,
    window_terms,
    words,
)


def is_variant(term: str, q_words: list[str]) -> bool:
    return any(len(w) >= 4 and len(term) >= 4 and (term[:4] == w[:4]) for w in q_words)


def is_non_latin(s: str) -> bool:
    return any(ord(c) > 0x024F for c in s)


def main() -> None:
    import torch

    log = Log(OUT / "log_term_diagnosis.txt")
    sc = json.loads((OUT / "scelta_sonda6.json").read_text("utf-8"))
    sfx_name = sc.get("suffix") or sc["suffisso"]
    layer = sc["layer"]
    chosen = sc.get("chosen") or sc["scelto"]
    gpu_guard("probe6_term_diagnosis")
    rows, meta = load_pairs()
    m, tok, nid, names, index, docs, df, n_doc = prepare(log)
    lens = Lens(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    idf = {lg: lang_idf(df[lg], n_doc[lg]) for lg in df}
    pop = control_populations(df)
    base = {}
    stat = {"n_terms": 0, "variants": 0, "non_latin": 0, "absent_in_lang_train": 0}
    vals = {k: [] for k in ("all_new", "all_ctrl", "no_variants_new", "no_variants_ctrl")}
    for r in rows:
        lg = r.get("lang") or r["lingua"]
        q = (r.get("question") or r["domanda"]).strip()
        sfx = SUFFIXES[sfx_name][lg]
        if (sfx_name, lg) not in base:
            hb = lens.forward(tok(sfx, add_special_tokens=False)["input_ids"])
            base[(sfx_name, lg)] = {ly: lens.logit(hb[ly]) for ly in ("L12", "finale")}
        hh = lens.forward(tok(q + sfx, add_special_tokens=False)["input_ids"])
        delta = lens.logit(hh[layer]) - base[(sfx_name, lg)][layer]
        excl = question_excluded(tok, q, nid, index)
        term = top_terms(delta, nid_t, torch.from_numpy(excl).to("cuda").long())
        pq = words(q)
        var = np.array([is_variant(names[t], pq) for t in term])
        stat["n_terms"] += len(term)
        stat["variants"] += int(var.sum())
        stat["non_latin"] += sum(is_non_latin(names[t]) for t in term)
        stat["absent_in_lang_train"] += int((df[lg][term] == 0).sum())
        rng = np.random.default_rng(int.from_bytes(f"{CONTROL_SEED}:{r['qid']}:diag".encode(), "little") % (2**63))
        sets = {"all": term, "no_variants": term[~var]}
        pos_w = r.get("positive") or r["positivo"]
        pos = window_terms(pair_window_ids(docs, meta, pos_w), nid)
        for name, T in sets.items():
            if len(T) == 0:
                continue
            ctrl = extract_controls(rng, T, df[lg], pop[lg], excl)
            for n in CONFOUNDABLE:
                w = r[n]
                if w is None or overlaps(w, pos_w):
                    continue
                neg = window_terms(pair_window_ids(docs, meta, w), nid)
                s_p, s_n = window_score(T, pos, idf[lg]), window_score(T, neg, idf[lg])
                c_p, c_n = window_score(ctrl, pos, idf[lg]), window_score(ctrl, neg, idf[lg])
                key = "all" if name == "all" else "no_variants"
                vals[f"{key}_new"].append((float(pair_acc(s_p, s_n)), r["doc_id"]))
                vals[f"{key}_ctrl"].append((float(pair_acc(c_p, c_n).mean()), r["doc_id"]))
    out = {"config": chosen, "term_stats": dict(stat)}
    out["term_stats"]["variant_share"] = stat["variants"] / stat["n_terms"]
    out["term_stats"]["non_latin_share"] = stat["non_latin"] / stat["n_terms"]
    out["term_stats"]["absent_in_lang_train_share"] = stat["absent_in_lang_train"] / stat["n_terms"]
    for key in ("all", "no_variants"):
        n_ = np.array([v for v, _ in vals[f"{key}_new"]])
        c_ = np.array([v for v, _ in vals[f"{key}_ctrl"]])
        cl_ = np.array([d for _, d in vals[f"{key}_new"]])
        out[key] = {
            "n": int(len(n_)),
            "new": cluster_bootstrap(n_, cl_),
            "control": cluster_bootstrap(c_, cl_, seed=1),
            "delta": cluster_bootstrap(n_ - c_, cl_, seed=2),
        }
        log(f"{key:15s} n={len(n_)} new {fmt(out[key]['new'])} ctrl {fmt(out[key]['control'])} delta {fmt(out[key]['delta'])}")
    log(json.dumps(out["term_stats"]))
    (OUT / "term_diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")


if __name__ == "__main__":
    main()
