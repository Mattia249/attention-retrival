"""Candidate pool oracle and miss classification (CPU only, no torch).

Reads a dump from ``dump_candidates.py`` (``runs/<date>-<dump>/candidati.jsonl``) and measures
(on the FIRST gold span): production P(B) coverage from saved ``rrf``; pool union U (unbudgeted);
returnable oracle R(B) (whole windows, <= B unique tokens, exact DP/search); and gold distance D
from the nearest window. Classifies 2K misses into: (a) absent from pool, (b) near pool but
coverage < threshold, (c) returnable but not returned (ranking), (d) unreturnable within budget.

Definitions are fixed in ``runs/2026-11-27-oracolo-pool/PREREG.md`` prior to inspection.
Reproduction gates run first; if they fail, the script exits with code 2.

Usage:
  .venv/Scripts/python.exe -X utf8 scripts/oracle_pool.py --dump dump-p4dev1-caldo-w32k \\
      --questions data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valid data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-oracolo-pool/p4dev1-caldo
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

from cr.eval import oracle as O  # noqa: E402
from cr.train import fast_eval as E  # noqa: E402
from cr.train import hidden as H  # noqa: E402

VERSION = "oracle_pool-v1"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = [E._budget_name(b) for b in BUDGETS]
B2K = 2048
THRESHOLDS = (0.5, 0.9)
POOL_NAMES = ("prod", "head300", "head400", "bm25")
DEPTH_K = (10, 20, 50, 128, 400)  # descriptive reranking depths
TOL_GATE = 2e-5
EPS = 1e-9


def _minimal_corpus(meta: dict, hidden_dir: Path):
    bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    return SimpleNamespace(
        bounds=np.array(bounds, dtype=np.int64),
        offsets=[H.read_offsets(hidden_dir, d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )


def _ratio_ci(num: np.ndarray, den: np.ndarray, doc: np.ndarray, n_boot: int, seed: int = 0):
    """Ratio sum(num)/sum(den) and 95% cluster-bootstrap CI over documents."""
    if len(num) == 0 or den.sum() == 0:
        return None
    ud, inv = np.unique(doc, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(ud))
    sd = np.bincount(inv, weights=den, minlength=len(ud))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    d = sd[idx].sum(1)
    ok = d > 0
    m = sn[idx].sum(1)[ok] / d[ok]
    return float(num.sum() / den.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _fmt(x) -> str:
    return "     -          " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def valid_large(valid_path: Path, bases_path: Path, split: str) -> set[str]:
    b = {x["id"]: x for x in json.loads(bases_path.read_text(encoding="utf-8"))["per_split"][split]}
    out = set()
    for r in map(json.loads, valid_path.read_text(encoding="utf-8").splitlines()):
        for bid, val in ((r.get("valida_in_basi")) or {}).items():
            if b[bid]["regime"] == "grande" and val is True:
                out.add(r["qid"])
    return out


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

    run_dir = ROOT / "runs" / f"{args.data_run}-{args.dump}"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = _minimal_corpus(meta, Path(meta["hidden_dir"]))
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    n_prod = int(meta.get("n_prod", meta.get("n_produzione")))
    n_head = int(meta.get("n_head", meta.get("n_testa")))
    nms_radius = meta.get("nms_radius", meta.get("raggio_nms"))
    if nms_radius != 48 or n_prod != 300:
        raise SystemExit(f"{args.dump}: nms_radius={nms_radius} n_prod={n_prod}")

    questions = {r["qid"]: r for r in map(json.loads, Path(args.questions).read_text(encoding="utf-8").splitlines())}
    ov = np.array([questions[q].get("sovrapposizione_lessicale", np.nan) for q in questions], dtype=float)
    t1, t2 = np.nanquantile(ov, [1 / 3, 2 / 3]) if np.isfinite(ov).any() else (np.nan, np.nan)
    allowed_valid = valid_large(Path(args.valid), Path(args.bases), args.split) if args.valid else None

    cand_file = run_dir / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = run_dir / "candidati.jsonl"
    rows = [json.loads(line) for line in cand_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    p_mat = np.zeros((len(rows), len(BUDGETS)))
    for i, r in enumerate(rows):
        di = doc_idx[r["doc_id"]]
        gold_info = r.get("gold") or r["oro"]
        cs, ce = int(gold_info["cs"]), int(gold_info["ce"])
        wlist = [tuple(x[:4]) for x in r["rrf"]]
        for j, b in enumerate(BUDGETS):
            p_mat[i, j] = E.gold_coverage(E.apply_budget(wlist, b), corpus, di, [(cs, ce)])
    recall = {f"recall@{n}": float((p_mat[:, j] >= E.COVERAGE_THRESHOLD).mean()) for j, n in enumerate(BUDGET_NAMES)}
    expected = meta.get("recall_rrf_prior_check") or meta["controllo_recall_rrf_prior"]
    delta = {k: abs(recall[k] - expected[k]) for k in recall}
    gate1 = max(delta.values()) <= TOL_GATE
    discord_span = [
        r["qid"]
        for r in rows
        if tuple(questions[r["qid"]]["answer_char_spans"][0])
        != (int((r.get("gold") or r["oro"])["cs"]), int((r.get("gold") or r["oro"])["ce"]))
    ]
    outside_pool = 0
    for r in rows:
        pool_set = {(w[0], w[1], w[2]) for w in r["head"][:n_prod]} | {(w[0], w[1], w[2]) for w in r["bm25"][:400]}
        outside_pool += sum(1 for w in r["rrf"] if (w[0], w[1], w[2]) not in pool_set)
    gate = {
        "dump": args.dump,
        "n_rows": len(rows),
        "recomputed_recall": recall,
        "meta_recall": {k: expected[k] for k in recall},
        "max_delta": max(delta.values()),
        "gate_recall_ok": gate1,
        "mismatched_gold_spans": discord_span,
        "rrf_windows_outside_pool": outside_pool,
    }
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    if not gate1 or discord_span:
        print("REPRODUCTION GATE FAILED: skipping oracle computation.", file=sys.stderr)
        print(json.dumps(gate, ensure_ascii=False, indent=1), file=sys.stderr)
        return 2
    print(f"gate recall ok (max delta {max(delta.values()):.2e}); rrf windows outside pool: {outside_pool}")

    def doc_windows(wlist, di):
        return [O.WindowSpan(int(w[1]), int(w[2]), int(w[4]), int(w[5])) for w in wlist if int(w[0]) == di]

    pq = []
    violations = {name: [] for name in BUDGET_NAMES}
    n_greedy = 0
    for i, r in enumerate(rows):
        di = doc_idx[r["doc_id"]]
        gold_info = r.get("gold") or r["oro"]
        cs, ce = int(gold_info["cs"]), int(gold_info["ce"])
        pool = {
            "prod": doc_windows(r["head"][:n_prod] + r["bm25"][:400], di),
            "head300": doc_windows(r["head"][:n_prod], di),
            "head400": doc_windows(r["head"][:n_head], di),
            "bm25": doc_windows(r["bm25"][:400], di),
        }
        q = questions[r["qid"]]
        rec = {
            "qid": r["qid"], "doc": r["doc_id"], "type": r["type"], "lang": r.get("lang") or r["lingua"],
            "ov": q.get("sovrapposizione_lessicale"), "valid": (allowed_valid is None) or (r["qid"] in allowed_valid),
            "P": {n: float(p_mat[i, j]) for j, n in enumerate(BUDGET_NAMES)},
        }
        for name, fw in pool.items():
            u = O.union_coverage(fw, cs, ce)
            d = O.gold_distance(fw, cs, ce)
            bud = BUDGETS if name == "prod" else (B2K,)
            rr = {}
            for b in bud:
                cov, greedy = O.returnable_oracle(fw, cs, ce, b)
                n_greedy += int(greedy)
                rr[E._budget_name(b)] = cov
            rec[name] = {
                "U": u, "D": d, "R": rr,
                "n_touching": sum(1 for f in fw if min(ce, f.char_end) > max(cs, f.char_start)),
            }
        rec["prof"] = {}
        for k in DEPTH_K:
            fk = doc_windows(r["rrf"][:k], di)
            cov_k, greedy = O.returnable_oracle(fk, cs, ce, B2K)
            n_greedy += int(greedy)
            rec["prof"][str(k)] = {"U": O.union_coverage(fk, cs, ce), "R2K": cov_k}
        for j, name in enumerate(BUDGET_NAMES):
            if rec["prod"]["R"][name] + EPS < p_mat[i, j]:
                violations[name].append(r["qid"])
        for s in THRESHOLDS:
            sn = "50" if s == 0.5 else "90"
            rec[f"class{sn}"] = O.miss_class(
                p_mat[i, 1], rec["prod"]["U"], rec["prod"]["R"]["2K"], rec["prod"]["D"], threshold=s
            )
        pq.append(rec)
    gate["violations_R_lt_P"] = dict(violations)
    gate["n_greedy_solutions"] = n_greedy
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rec in pq:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def in_slice(rec, name):
        if name == "all":
            return True
        if name in ("puntuale", "tabella"):
            return rec["type"] == name
        if name in ("it", "en"):
            return rec["lang"] == name
        s = rec["ov"]
        if s is None or not np.isfinite(t1):
            return False
        return {"ov_low": s <= t1, "ov_mid": t1 < s <= t2, "ov_high": s > t2}[name]

    slices = ["all", "puntuale", "tabella", "it", "en", "ov_low", "ov_mid", "ov_high"]
    sets_map = {"all": lambda rec: True}
    if allowed_valid is not None:
        sets_map = {"valid": lambda rec: rec["valid"], "all": lambda rec: True}
    results = {"meta": {"dump": args.dump, "version": VERSION, "checkpoint": meta.get("checkpoint"),
                        "t_ov": [float(t1), float(t2)]}}
    n_boot = args.n_boot
    for sname, sel in sets_map.items():
        results[sname] = {}
        for sl_name in slices:
            sub = [x for x in pq if sel(x) and in_slice(x, sl_name)]
            if not sub:
                continue
            doc = np.array([hash(x["doc"]) for x in sub])
            ones = np.ones(len(sub))
            t = {"n": len(sub), "n_doc": len({x["doc"] for x in sub})}
            for n in ("1K", "2K", "4K", "12K"):
                t[f"P@{n}"] = _ratio_ci(np.array([x["P"][n] >= 0.5 for x in sub], float), ones, doc, n_boot)
                t[f"P90@{n}"] = _ratio_ci(np.array([x["P"][n] >= 0.9 for x in sub], float), ones, doc, n_boot)
            for pn in POOL_NAMES:
                t[f"U50[{pn}]"] = _ratio_ci(np.array([x[pn]["U"] >= 0.5 for x in sub], float), ones, doc, n_boot)
                t[f"R50@2K[{pn}]"] = _ratio_ci(np.array([x[pn]["R"]["2K"] >= 0.5 for x in sub], float), ones, doc, n_boot)
                t[f"U90[{pn}]"] = _ratio_ci(np.array([x[pn]["U"] >= 0.9 for x in sub], float), ones, doc, n_boot)
                t[f"R90@2K[{pn}]"] = _ratio_ci(np.array([x[pn]["R"]["2K"] >= 0.9 for x in sub], float), ones, doc, n_boot)
            for k in DEPTH_K:
                t[f"prof{k}_R50"] = _ratio_ci(np.array([x["prof"][str(k)]["R2K"] >= 0.5 for x in sub], float), ones, doc, n_boot)
                t[f"prof{k}_R90"] = _ratio_ci(np.array([x["prof"][str(k)]["R2K"] >= 0.9 for x in sub], float), ones, doc, n_boot)
            for sn in ("50", "90"):
                miss = np.array([x[f"class{sn}"] != "ok" for x in sub], float)
                t[f"n_miss{sn}"] = int(miss.sum())
                for c in "abcd":
                    isc = np.array([x[f"class{sn}"] == c for x in sub], float)
                    t[f"share_{c}{sn}_of_miss"] = _ratio_ci(isc, miss, doc, n_boot)
                    t[f"n_{c}{sn}"] = int(isc.sum())
            results[sname][sl_name] = t
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n== {args.dump} ({meta.get('checkpoint')}) ==  greedy oracle: {n_greedy}; "
          f"violations R<P: { {k: len(v) for k, v in violations.items() if v} or 'none' }")
    for sname in results:
        if sname == "meta":
            continue
        t = results[sname].get("all")
        if not t:
            continue
        print(f"\n-- set {sname}: n={t['n']} (docs {t['n_doc']}) --")
        print("  production recall@1K/2K/4K/12K :", "  ".join(_fmt(t[f"P@{n}"]) for n in ("1K", "2K", "4K", "12K")))
        print("  production >=90%  @1K/2K/4K/12K :", "  ".join(_fmt(t[f"P90@{n}"]) for n in ("1K", "2K", "4K", "12K")))
        for pn in POOL_NAMES:
            print(f"  pool {pn:8s} U>=50%: {_fmt(t[f'U50[{pn}]'])}   R(2K)>=50%: {_fmt(t[f'R50@2K[{pn}]'])}"
                  f"   U>=90%: {_fmt(t[f'U90[{pn}]'])}   R(2K)>=90%: {_fmt(t[f'R90@2K[{pn}]'])}")
        print("  [descriptive] depth-K RRF oracle R(2K)>=50% / >=90%:  " + "   ".join(
            f"K={k}: {_fmt(t[f'prof{k}_R50'])} / {_fmt(t[f'prof{k}_R90'])}" for k in DEPTH_K))
        for sn, label in (("50", "threshold 50%"), ("90", "threshold 90%")):
            q = "  ".join(f"({c}) {t[f'n_{c}{sn}']:3d} {_fmt(t[f'share_{c}{sn}_of_miss'])}" for c in "abcd")
            print(f"  misses at 2K, {label}: {t[f'n_miss{sn}']} -> {q}")
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
