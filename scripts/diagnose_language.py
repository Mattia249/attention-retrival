"""Language diagnostics on candidate dumps (CPU only): language filter and Italian vs English.

Product hypothesis (docs/11, memory): the question is in the same language as its target document.
Each document's language is therefore inferred by majority vote of the questions whose gold lies in
that document (no language detector), and the RRF list saved in the dump is filtered to documents
matching the question's language. APPROXIMATION (as in docs/09 #2): head, BM25, and prior are not
recomputed on that language subset alone, so this is an estimate rather than the exact system run.

Measurements:
  1. per-document language purity and document count per language;
  2. recall@1K..12K of the full RRF list vs filtered to the question's language;
  3. Italian vs English stratified by question type and lexical overlap (tertiles), with the
     stratified difference (mean of per-cell differences weighted by Italian question counts).

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/diagnose_language.py --dump dump-p4dev1-w32k \\
      --questions data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valid data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-diagnose-language/p4dev1-old
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402
from oracle_pool import _ratio_ci, valid_large  # noqa: E402

BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = [E._budget_name(b) for b in BUDGETS]


def _fmt(x) -> str:
    return "     -          " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--questions", required=True)
    p.add_argument("--valid", default=None)
    p.add_argument("--bases", default=str(ROOT / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)

    folder = ROOT / "runs" / f"{args.data_run}-{args.dump}"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    bounds = meta["bounds"] if "bounds" in meta else meta["limiti"]
    corpus = SimpleNamespace(
        bounds=np.array(bounds, dtype=np.int64),
        offsets=[H.read_offsets(meta["hidden_dir"], d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    questions = {
        r["qid"]: r
        for r in map(json.loads, Path(args.questions).read_text(encoding="utf-8").splitlines())
    }
    allowed = valid_large(Path(args.valid), Path(args.bases), args.split) if args.valid else None
    cand_file = folder / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = folder / "candidati.jsonl"
    rows = [json.loads(line) for line in cand_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    # 1. document language = majority language of questions whose gold lies in that doc
    by_doc: dict[int, Counter] = defaultdict(Counter)
    for r in rows:
        r_lang = r.get("lang") or r["lingua"]
        by_doc[doc_idx[r["doc_id"]]][r_lang] += 1
    doc_lang = {d: c.most_common(1)[0][0] for d, c in by_doc.items()}
    purity = {d: c.most_common(1)[0][1] / sum(c.values()) for d, c in by_doc.items()}
    mixed = [meta["doc_ids"][d] for d, v in purity.items() if v < 1.0]
    n_doc_lang = Counter(doc_lang.values())
    n_doc_no_q = len(meta["doc_ids"]) - len(doc_lang)
    print(
        f"docs with questions: {len(doc_lang)} (it {n_doc_lang['it']}, en {n_doc_lang['en']}); "
        f"without questions (unknown lang, kept by filter): {n_doc_no_q}; mixed-lang questions: {len(mixed)}"
    )

    # 2. full vs filtered recall
    ov = np.array(
        [
            questions[q]["lexical_overlap"]
            if "lexical_overlap" in questions[q]
            else questions[q].get("sovrapposizione_lessicale", np.nan)
            for q in questions
        ],
        dtype=float,
    )
    t1, t2 = np.nanquantile(ov, [1 / 3, 2 / 3]) if np.isfinite(ov).any() else (np.nan, np.nan)
    recs = []
    for r in rows:
        di = doc_idx[r["doc_id"]]
        gold = r.get("gold") or r["oro"]
        cs, ce = int(gold["cs"]), int(gold["ce"])
        r_lang = r.get("lang") or r["lingua"]
        q = questions[r["qid"]]
        wlist = [tuple(x[:4]) for x in r["rrf"]]
        # documents with no questions remain (unknown language)
        filtered = [w for w in wlist if doc_lang.get(w[0], r_lang) == r_lang]
        c0 = {n: E.gold_coverage(E.apply_budget(wlist, b), corpus, di, [(cs, ce)]) for b, n in zip(BUDGETS, BUDGET_NAMES)}
        c1 = {n: E.gold_coverage(E.apply_budget(filtered, b), corpus, di, [(cs, ce)]) for b, n in zip(BUDGETS, BUDGET_NAMES)}
        q_ov = q["lexical_overlap"] if "lexical_overlap" in q else q.get("sovrapposizione_lessicale")
        recs.append(
            {
                "qid": r["qid"],
                "doc": r["doc_id"],
                "lang": r_lang,
                "type": r["type"],
                "ov": q_ov,
                "valid": allowed is None or r["qid"] in allowed,
                "c0": c0,
                "c1": c1,
                "prior_top1_ok": bool(r["diag"].get("prior_top1_ok")),
                "other_lang_docs_in_top40": sum(
                    1 for w in wlist[:40] if doc_lang.get(w[0], r_lang) != r_lang
                ),
            }
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "dump": args.dump,
        "checkpoint": meta.get("checkpoint"),
        "approximation": "post-hoc filtered RRF list",
        "n_doc_per_lang": dict(n_doc_lang),
        "mixed_docs": mixed,
    }

    def ov_slice(x, name):
        s = x["ov"]
        if s is None or not np.isfinite(t1):
            return False
        return {"ov_low": s <= t1, "ov_mid": t1 < s <= t2, "ov_high": s > t2}[name]

    sets = {"all": lambda x: True}
    if allowed is not None:
        sets = {"valid": lambda x: x["valid"], "all": lambda x: True}
    for sname, sel in sets.items():
        S0 = [x for x in recs if sel(x)]
        print(f"\n== {args.dump}: set {sname}, n={len(S0)} ==")
        results[sname] = {}
        for lang in ("all", "it", "en"):
            S = [x for x in S0 if lang == "all" or x["lang"] == lang]
            doc = np.array([hash(x["doc"]) for x in S])
            ones = np.ones(len(S))
            row = {"n": len(S)}
            for n in BUDGET_NAMES:
                row[f"full@{n}"] = _ratio_ci(np.array([x["c0"][n] >= 0.5 for x in S], float), ones, doc, args.n_boot)
                row[f"filtered@{n}"] = _ratio_ci(np.array([x["c1"][n] >= 0.5 for x in S], float), ones, doc, args.n_boot)
                row[f"diff@{n}"] = _ratio_ci(
                    np.array([(x["c1"][n] >= 0.5) - (x["c0"][n] >= 0.5) for x in S], float),
                    ones,
                    doc,
                    args.n_boot,
                )
            row["prior_top1"] = _ratio_ci(np.array([x["prior_top1_ok"] for x in S], float), ones, doc, args.n_boot)
            row["other_lang_docs_in_top40"] = float(np.mean([x["other_lang_docs_in_top40"] for x in S])) if S else 0.0
            results[sname][lang] = row
            print(
                f" {lang:5s} n={len(S):4d} prior top-1 {_fmt(row['prior_top1'])} | other-lang doc windows in top 40: "
                f"{row['other_lang_docs_in_top40']:.2f}"
            )
            print("       recall @1K/2K/4K/12K full     : " + "  ".join(_fmt(row[f"full@{n}"]) for n in ("1K", "2K", "4K", "12K")))
            print("       recall @1K/2K/4K/12K filtered : " + "  ".join(_fmt(row[f"filtered@{n}"]) for n in ("1K", "2K", "4K", "12K")))
            print("       filtered - full               : " + "  ".join(_fmt(row[f"diff@{n}"]) for n in ("1K", "2K", "4K", "12K")))

        # 3. Italian vs English matched on type and overlap (full list, @2K)
        cells = {}
        for qtype in ("puntuale", "tabella"):
            for sb in ("ov_low", "ov_mid", "ov_high"):
                for lang in ("it", "en"):
                    S = [x for x in S0 if x["type"] == qtype and ov_slice(x, sb) and x["lang"] == lang]
                    cells[(qtype, sb, lang)] = [float(x["c0"]["2K"] >= 0.5) for x in S]
        print("\n Italian vs English @2K matched on type and overlap (full list):")
        print("   cell                       n_it  rec_it   n_en  rec_en   diff(it-en)")
        num = den = 0.0
        table = {}
        for qtype in ("puntuale", "tabella"):
            for sb in ("ov_low", "ov_mid", "ov_high"):
                a, b = cells[(qtype, sb, "it")], cells[(qtype, sb, "en")]
                if a and b:
                    d = np.mean(a) - np.mean(b)
                    num += len(a) * d
                    den += len(a)
                    print(f"   {qtype:9s} {sb:10s}   {len(a):5d} {100 * np.mean(a):6.1f} {len(b):6d} {100 * np.mean(b):6.1f}   {100 * d:+6.1f}")
                    table[f"{qtype}/{sb}"] = {
                        "n_it": len(a),
                        "rec_it": float(np.mean(a)),
                        "n_en": len(b),
                        "rec_en": float(np.mean(b)),
                    }
                else:
                    print(f"   {qtype:9s} {sb:10s}   {len(a):5d}      - {len(b):6d}      -   (empty cell)")
        raw_diff = np.mean([x["c0"]["2K"] >= 0.5 for x in S0 if x["lang"] == "it"]) - np.mean(
            [x["c0"]["2K"] >= 0.5 for x in S0 if x["lang"] == "en"]
        )
        stratified = num / den if den else float("nan")
        print(
            f"   raw diff it-en: {100 * raw_diff:+.1f}; stratified (weights = Italian questions per cell): {100 * stratified:+.1f}"
        )

        # CI: document-cluster bootstrap, resampling IT and EN docs separately
        # (languages belong to disjoint documents), recomputing stratified diff.
        def _cell_rows(qs):
            return [
                (
                    x["type"],
                    next((n for n in ("ov_low", "ov_mid", "ov_high") if ov_slice(x, n)), None),
                    float(x["c0"]["2K"] >= 0.5),
                )
                for x in qs
            ]

        by_doc_lang = {lg: defaultdict(list) for lg in ("it", "en")}
        for x in S0:
            by_doc_lang[x["lang"]][x["doc"]].append(x)
        rng = np.random.default_rng(0)
        doc_l = {lg: list(v) for lg, v in by_doc_lang.items()}

        def _strat(qit, qen):
            ci, ce_ = _cell_rows(qit), _cell_rows(qen)
            nn = dd = 0.0
            for qtype in ("puntuale", "tabella"):
                for sb in ("ov_low", "ov_mid", "ov_high"):
                    a = [v for t_, s_, v in ci if t_ == qtype and s_ == sb]
                    b = [v for t_, s_, v in ce_ if t_ == qtype and s_ == sb]
                    if a and b:
                        nn += len(a) * (np.mean(a) - np.mean(b))
                        dd += len(a)
            return nn / dd if dd else np.nan

        boot = []
        for _ in range(args.n_boot):
            qit = [q for d in rng.choice(doc_l["it"], size=len(doc_l["it"])) for q in by_doc_lang["it"][d]]
            qen = [q for d in rng.choice(doc_l["en"], size=len(doc_l["en"])) for q in by_doc_lang["en"][d]]
            boot.append(_strat(qit, qen))
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        print(
            f"   stratified diff it-en with 95% CI (doc bootstrap): {100 * stratified:+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]"
        )
        results[sname]["it_vs_en"] = {
            "raw": float(raw_diff),
            "stratified": float(stratified),
            "stratified_ci95": [float(lo), float(hi)],
            "cells": table,
        }
        for lang in ("it", "en"):
            per = defaultdict(list)
            for x in S0:
                if x["lang"] == lang:
                    per[x["doc"]].append(float(x["c0"]["2K"] >= 0.5))
            means = [np.mean(v) for v in per.values()]
            print(
                f"   {lang}: {len(per)} docs with questions; per-doc recall @2K: median {100 * np.median(means):.0f}%, "
                f"min {100 * min(means):.0f}%, max {100 * max(means):.0f}%"
            )

    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
