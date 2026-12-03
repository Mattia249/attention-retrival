"""Multi-vector reranking at depth K on dumps from ``dump_candidates.py`` (no LLM, no training).

Definitions, criterion, and stopping rule: ``runs/2026-11-27-riordino-multivettore/PREREG.md``.
Re-ranks the top-K windows of the production RRF list using MaxSim (``cr.search.reorder``), packs
via ``apply_budget`` at 1K/2K/4K/8K/12K, and reports recall (>=50%) and q90 (>=90%) with
cluster bootstrap by document against production.

Reproduction gates (PREREG §2) run first into ``gate.json``; failure exits with code 2:
  (a) token scores recomputed via ``g_per_token`` reproduce dumped ``head`` windows (rel err <= 1e-2);
  (b) K=0 reproduces dumped production recalls (delta <= 2e-5);
  (c) T=1 MaxSim equals per-token max over the window on real data.

Usage (free GPU, high priority, never alongside Strata):
  .venv/Scripts/python.exe -X utf8 scripts/multivector_rerank.py --dump dump-p4dev1-w32k \\
      --set-name p4dev1-vecchio --question-cache data/hidden/domande-p4-dev1.pt \\
      --valid data/synth-v2/dev-p4-valida-dev1/valide.jsonl
  .venv/Scripts/python.exe -X utf8 scripts/multivector_rerank.py --summary
"""

from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import _process_priority  # noqa: E402
from oracle_pool import _ratio_ci, valid_large  # noqa: E402

VERSION = "multivector_rerank-v1"
RUN = ROOT / "runs" / "2026-11-27-riordino-multivettore"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = ["1K", "2K", "4K", "8K", "12K"]
KS = (128, 400)
TOL_GATE_A = 1e-2
TOL_GATE_B = 2e-5
N_GATE = 20
SETS = {
    "p4dev1-vecchio": "dump-p4dev1-w32k",
    "p2r1-vecchio": "dump-g1-p2r1-w32k",
    "lunadev-vecchio": "dump-g1-lunadev-w32k",
    "p4dev1-caldo": "dump-p4dev1-caldo-w32k",
    "p2r1-caldo": "dump-p2r1-caldo-w32k",
    "lunadev-caldo": "dump-lunadev-caldo-w32k",
    "p4dev1-freddo": "dump-p4dev1-freddo-w32k",
    "p2r1-freddo": "dump-p2r1-freddo-w32k",
    "lunadev-freddo": "dump-lunadev-freddo-w32k",
}


def _path(p: str) -> Path:
    x = Path(p)
    return x if x.is_absolute() else ROOT / x


class Log:
    def __init__(self, path: Path):
        self.f = path.open("w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def candidate_maxsim(head, qq, ww, keys, cand, k: int):
    """Compute MaxSim (float64 ``[k]``) over the top ``k`` candidates ``(doc, a, b, ...)``."""
    import torch

    from cr.search import reorder as R

    k = min(k, len(cand))
    a = np.array([c[1] for c in cand[:k]], dtype=np.int64)
    b = np.array([c[2] for c in cand[:k]], dtype=np.int64)
    width = int((b - a).max())
    idx = a[:, None] + np.arange(width)[None, :]
    mask = idx < b[:, None]
    idx = np.minimum(idx, keys.shape[0] - 1)
    dev = keys.device
    kf = keys[torch.from_numpy(idx).to(dev)]
    s = R.maxsim_window_scores(qq, ww, kf.float(), torch.from_numpy(mask).to(dev), head.activation)
    return s.double().cpu().numpy()


def gate(ctx, log) -> dict:
    """Run reproduction gates (a), (b), (c); return ``gate.json`` payload."""
    import torch

    from cr.search import reorder as R
    from cr.train import fast_eval as E
    from dump_candidates import select_radius_windows

    head, corpus, keys, dev = ctx["head"], ctx["corpus"], ctx["keys"], ctx["dev"]
    lim = corpus.bounds
    n_tok = int(lim[-1])
    valid = torch.from_numpy(~corpus.excluded).to(dev)
    lo, hi = E.smoothing_indices(lim, E.SMOOTHING, dev)
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    lam = float(ctx["meta"]["lam"])
    nms_radius = int(ctx["meta"].get("nms_radius") or ctx["meta"]["raggio_nms"])
    n_diag_peaks = int(ctx["meta"].get("n_diag_peaks") or ctx["meta"]["n_picchi_diag"])

    err_max, id_ok, n_comp, sig_err = 0.0, 0, 0, 0.0
    details = []
    t1_err = 0.0
    with torch.no_grad():
        for r in ctx["rows"][:N_GATE]:
            qq, ww = ctx["query"](r["qid"])
            f = torch.cat(
                [
                    R.g_per_token(qq, ww, keys[i : i + 65536], head.activation).sum(0)
                    for i in range(0, n_tok, 65536)
                ]
            )
            sm = E.smooth_scores(f, valid, lo, hi)
            sig = float(sm[valid].std())
            lp = torch.tensor(r["lp"], dtype=torch.float32, device=dev)[dtok]
            smp = torch.where(torch.isinf(sm), sm, sm + lam * sig * lp)
            fh = select_radius_windows(smp, lim, 96, nms_radius, n_diag_peaks)
            dump_h = r["head"]
            n = min(len(fh), len(dump_h))
            e = 0.0
            for (d, a, b, v), w in zip(fh[:n], dump_h[:n], strict=True):
                id_ok += int((d, a, b) == tuple(w[:3]))
                e = max(e, abs(v - w[3]) / max(abs(w[3]), 1e-9))
            err_max = max(err_max, e)
            n_comp += n
            sig_err = max(sig_err, abs(sig - r["sig"]) / abs(r["sig"]))
            details.append({"qid": r["qid"], "n_windows_compared": n, "n_dump": len(dump_h), "max_rel_err": e})
            q1, w1 = qq[:1], ww[:1]
            for c in r["rrf"][:30]:
                a, b = int(c[1]), int(c[2])
                kw = keys[a:b].float()
                ms = float(R.maxsim_single_window_score(q1, w1, kw, head.activation))
                pt = float(head.score(q1, w1, kw).max())
                t1_err = max(t1_err, abs(ms - pt) / max(abs(pt), 1e-6))
    gate_a = err_max <= TOL_GATE_A and n_comp > 0

    cov0 = ctx["coverage"](None)
    recall = {f"recall@{n}": float((cov0[:, j] >= E.COVERAGE_THRESHOLD).mean()) for j, n in enumerate(BUDGET_NAMES)}
    expected = ctx["meta"].get("recall_rrf_prior_check") or ctx["meta"]["controllo_recall_rrf_prior"]
    delta = {k: abs(recall[k] - expected[k]) for k in recall}
    gate_b = max(delta.values()) <= TOL_GATE_B
    gate_c = t1_err <= TOL_GATE_A
    g = {
        "dump": ctx["dump"],
        "version": VERSION,
        "a": {
            "description": "g_per_token + smoothing 15 + prior vs dumped head windows by rank",
            "n_questions": min(N_GATE, len(ctx["rows"])),
            "n_windows_compared": n_comp,
            "identical_windows_by_rank": id_ok,
            "max_rel_error": err_max,
            "max_sig_rel_error": sig_err,
            "tolerance": TOL_GATE_A,
            "ok": bool(gate_a),
            "per_question": details,
        },
        "b": {
            "recomputed_recall_K0": recall,
            "meta_recall": {k: expected[k] for k in recall},
            "max_delta": max(delta.values()),
            "tolerance": TOL_GATE_B,
            "ok": bool(gate_b),
        },
        "c": {
            "description": "T=1: |MaxSim - max_s token_score| / |.| on top 30 RRF windows of 20 real questions",
            "max_rel_error": t1_err,
            "tolerance": TOL_GATE_A,
            "ok": bool(gate_c),
        },
    }
    g["ok"] = bool(gate_a and gate_b and gate_c)
    return g


def _pt(x):
    return None if x is None else [round(100 * v, 3) for v in x]


def _set_stats(sub: list[dict], n_boot: int) -> dict:
    doc = np.array([x["doc"] for x in sub])
    ones = np.ones(len(sub))
    out: dict = {"n": len(sub), "n_doc": len(set(doc.tolist()))}
    for kk in sorted(sub[0]["k"], key=int):
        for var in ("riord", "s2"):
            block = {}
            for thresh, tag in ((0.5, "recall"), (0.9, "q90")):
                for j, n in enumerate(BUDGET_NAMES):
                    p = np.array([x["prod"][j] >= thresh for x in sub], float)
                    v = np.array([x["k"][kk][var][j] >= thresh for x in sub], float)
                    block[f"{tag}@{n}"] = {
                        "prod": _pt(_ratio_ci(p, ones, doc, n_boot)),
                        var: _pt(_ratio_ci(v, ones, doc, n_boot)),
                        "diff_points": _pt(_ratio_ci(v - p, ones, doc, n_boot)),
                    }
            out[f"K{kk}_{var}"] = block
    return out


def summarize() -> int:
    rs = {}
    for name in SETS:
        p = RUN / name / "results.json"
        if not p.is_file():
            p = RUN / name / "risultati.json"
        if p.is_file():
            rs[name] = json.loads(p.read_text(encoding="utf-8"))
    lines = []

    def fm(x):
        return "-" if x is None else f"{x[0]:+6.2f} [{x[1]:+6.2f};{x[2]:+6.2f}]"

    def fr(x):
        return "-" if x is None else f"{x[0]:6.2f}"

    def _sets_of(r):
        return r.get("sets") or r.get("insiemi", {})

    def _diff_pts(b):
        return b.get("diff_points") or b.get("diff_punti")

    for var in ("riord", "s2"):
        lines.append(f"\n=== Delta recall@2K (points, 95% doc-cluster bootstrap CI), variant {var} ===")
        lines.append(f"{'set':18s} {'subset':8s} {'n':>5s} {'K':>4s} {'prod@2K':>8s} {'new@2K':>9s}  {'delta@2K':>22s}")
        for name, r in rs.items():
            for ins, t in _sets_of(r).items():
                for kk in KS:
                    b = t.get(f"K{kk}_{var}", {}).get("recall@2K")
                    if b:
                        lines.append(
                            f"{name:18s} {ins:8s} {t['n']:5d} {kk:4d} {fr(b['prod']):>8s} {fr(b[var]):>9s}  {fm(_diff_pts(b)):>22s}"
                        )
    lines.append("\n=== Recall @1K/2K/4K/8K/12K and q90, production -> rerank K=128 ===")
    for name, r in rs.items():
        for ins, t in _sets_of(r).items():
            b = t.get("K128_riord")
            if not b:
                continue
            for tag in ("recall", "q90"):
                cell = "  ".join(
                    f"{n}:{fr(b[f'{tag}@{n}']['prod'])}->{fr(b[f'{tag}@{n}']['riord'])}({_diff_pts(b[f'{tag}@{n}'])[0]:+.1f})"
                    for n in BUDGET_NAMES
                )
                lines.append(f"{name:18s} {ins:8s} {tag:6s} {cell}")

    v: dict = {"criterion": "PREREG §3 (primary: dev1 valid, K=128, vecchio checkpoint)"}
    prim = None
    if "p4dev1-vecchio" in rs:
        s_map = _sets_of(rs["p4dev1-vecchio"])
        sub_v = s_map.get("valid") or s_map.get("valide", {})
        prim = sub_v.get("K128_riord", {}).get("recall@2K")
    if prim:
        d, lo, hi = _diff_pts(prim)
        v["primary"] = {"delta_2K_pts": d, "ci95": [lo, hi], "ok_delta_ge_1": d >= 1.0, "ok_lo_gt_0": lo > 0}
    losses = {}
    for s in ("p2r1", "lunadev"):
        for c in ("vecchio", "caldo", "freddo"):
            r = rs.get(f"{s}-{c}")
            if r:
                s_map = _sets_of(r)
                sub_all = s_map.get("all") or s_map.get("tutte", {})
                dp = _diff_pts(sub_all["K128_riord"]["recall@2K"])
                losses[f"{s}-{c}"] = {"delta_2K_pts": dp[0], "ci95": [dp[1], dp[2]], "loss_over_1_pt": dp[0] < -1.0}
    v["secondary_p2r1_lunadev_K128"] = losses
    r_main = rs.get("p4dev1-vecchio", {})
    tm = (r_main.get("rerank_time_ms") or r_main.get("tempo_riordino_ms") or {}).get("K128")
    if tm:
        v["cost_K128_ms"] = {**tm, "ok_p95_le_30": tm["p95"] <= 30.0, "ok_p50_le_30": tm["p50"] <= 30.0}
    v["prod_query_p95_limit"] = "not evaluated here (PREREG evaluates rerank overhead only)"
    if prim and losses and tm:
        dp0 = _diff_pts(prim)
        ok = (
            dp0[0] >= 1.0
            and dp0[1] > 0
            and not any(x["loss_over_1_pt"] for x in losses.values())
            and tm["p95"] <= 30.0
        )
        v["passes_primary"] = bool(ok)
    lines.append("\n=== Verdict per PREREG ===\n" + json.dumps(v, ensure_ascii=False, indent=1))
    text = "\n".join(lines)
    print(text)
    (RUN / "summary.txt").write_text(text, encoding="utf-8")
    (RUN / "summary.json").write_text(json.dumps({"verdict": v}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump")
    p.add_argument("--set-name")
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--question-cache", default=None, help="default: <hidden_dir>/domande.pt")
    p.add_argument("--valid", default=None)
    p.add_argument("--bases", default=str(ROOT / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--gate-only", action="store_true")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args(argv)
    if a.summary:
        return summarize()
    if not a.dump or not a.set_name:
        p.error("--dump and --set-name are required")

    priority = _process_priority()
    out = RUN / a.set_name
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    log("process priority:", priority, "| dump", a.dump, "| set", a.set_name)
    if priority != "high":
        log("WARNING: non-high priority. OBSERVED: " + priority.upper())

    import torch

    import cr
    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.search import reorder as R
    from cr.train import data as D
    from cr.train import fast_eval as E

    reject_if_strata_active("multivector_rerank")
    t_start = time.perf_counter()
    run_dir = ROOT / "runs" / f"{a.data_run}-{a.dump}"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    nms_radius = meta.get("nms_radius", meta.get("raggio_nms"))
    n_prod = int(meta.get("n_prod", meta.get("n_produzione")))
    if nms_radius != 48 or n_prod != 300:
        raise SystemExit(f"{a.dump}: nms_radius={nms_radius} n_prod={n_prod}")
    cand_file = run_dir / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = run_dir / "candidati.jsonl"
    rows = [json.loads(x) for x in cand_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    q_path = meta.get("questions") or meta["domande"]
    questions = D.read_jsonl(str(_path(q_path)))
    dq = {q["qid"]: q for q in questions}
    doc_ids = list(meta["doc_ids"])
    dev = "cuda"
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    corpus = E.DevCorpus.load(meta["hidden_dir"], doc_ids)
    expected_bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    if corpus.bounds.tolist() != list(expected_bounds):
        raise SystemExit("corpus bounds != dump meta.json")
    cache = Path(a.question_cache) if a.question_cache else Path(meta["hidden_dir"]) / "domande.pt"
    cache = _path(str(cache))
    hq = E.cached_questions(cache, [dq[r["qid"]] for r in rows])
    if hq is None:
        raise SystemExit(f"Question cache missing or incomplete: {cache}")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(_path(meta["checkpoint"]), map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.compute_keys(head, corpus, dev)
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    log(f"corpus {corpus.n_tokens} tokens, {len(doc_ids)} docs, {len(rows)} questions, cache {cache.name}, checkpoint {meta['checkpoint']}")

    def query(qid):
        h, ini = hq[qid]
        qq, ww = head.queries(h.to(dev).to(dt))
        return qq[ini:].float(), ww[ini:].float()

    def cov_list(r, wlist):
        di = doc_idx[r["doc_id"]]
        gold_info = r.get("gold") or r["oro"]
        sp = [(int(gold_info["cs"]), int(gold_info["ce"]))]
        return [E.gold_coverage(E.apply_budget(wlist, b), corpus, di, sp) for b in BUDGETS]

    def coverage(k):
        res = []
        for r in rows:
            wlist = [tuple(x) for x in r["rrf"]]
            if k is None:
                wlist, _ = R.rerank_windows(wlist, [], r["lp"], 0)
            res.append(cov_list(r, wlist))
        return np.array(res)

    ctx = {"dump": a.dump, "meta": meta, "rows": rows, "head": head, "corpus": corpus, "keys": keys, "dev": dev,
           "query": query, "coverage": coverage}

    with torch.no_grad():
        g = gate(ctx, log)
    (out / "gate.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    if not g["ok"]:
        log("REPRODUCTION GATE FAILED: aborting without metrics.")
        log(json.dumps({k: g[k] for k in ("a", "b", "c")}, ensure_ascii=False, indent=1)[:3000])
        return 2
    log(f"gate ok: (a) max rel err {g['a']['max_rel_error']:.2e} on {g['a']['n_windows_compared']} windows; "
        f"(b) max delta {g['b']['max_delta']:.2e}; (c) T=1 err {g['c']['max_rel_error']:.2e}")
    if a.gate_only:
        return 0

    allowed = valid_large(_path(a.valid), _path(a.bases), a.split) if a.valid else None

    prod_cov = coverage(None)
    pq = []
    timings = {f"K{k}": [] for k in KS}
    with torch.no_grad():
        for i, r in enumerate(rows):
            wlist = [tuple(x) for x in r["rrf"]]
            qq, ww = query(r["qid"])
            rec = {
                "qid": r["qid"], "doc": r["doc_id"], "type": r["type"], "lang": r.get("lang") or r["lingua"],
                "valid": (allowed is None) or (r["qid"] in allowed), "prod": [float(x) for x in prod_cov[i]], "k": {},
            }
            for k in KS:
                t0 = time.perf_counter()
                s = candidate_maxsim(head, qq, ww, keys, wlist, k)
                new_list, pp = R.rerank_windows(wlist, s, r["lp"], k)
                t1 = time.perf_counter()
                s2 = R.rerank_windows_s2(wlist, pp, k)
                if i >= 10:
                    timings[f"K{k}"].append((t1 - t0) * 1e3)
                rec["k"][str(k)] = {"riord": cov_list(r, new_list), "s2": cov_list(r, s2), "ms": round((t1 - t0) * 1e3, 3)}
            pq.append(rec)
            if (i + 1) % 200 == 0:
                log(f"{i + 1}/{len(rows)}  {time.perf_counter() - t_start:.0f}s")

    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rec in pq:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    subsets = {"valid": [x for x in pq if x["valid"]], "all": pq} if allowed is not None else {"all": pq}
    res = {
        "version": VERSION,
        "dump": a.dump,
        "set_name": a.set_name,
        "checkpoint": meta["checkpoint"],
        "questions": q_path,
        "n_questions": len(pq),
        "ks": list(KS),
        "gate_ok": True,
        "process_priority": priority,
        "rerank_time_ms": {
            k: {"p50": round(stt.median(v), 2), "p95": round(sorted(v)[max(0, int(np.ceil(0.95 * len(v))) - 1)], 2),
                "mean": round(float(np.mean(v)), 2), "n": len(v)}
            for k, v in timings.items()
        },
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "sets": {name: _set_stats(S, a.n_boot) for name, S in subsets.items() if S},
    }
    res["process_priority_after_run"] = _process_priority()
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, t in res["sets"].items():
        for k in KS:
            for var in ("riord", "s2"):
                b = t[f"K{k}_{var}"]["recall@2K"]
                d = b["diff_points"]
                log(f"[{a.set_name}/{name} n={t['n']}] K={k} {var}: recall@2K prod {b['prod'][0]:.2f} -> {b[var][0]:.2f}  "
                    f"delta {d[0]:+.2f} [{d[1]:+.2f}; {d[2]:+.2f}]")
    log("rerank ms:", json.dumps(res["rerank_time_ms"]), "| priority", priority, "| record", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
