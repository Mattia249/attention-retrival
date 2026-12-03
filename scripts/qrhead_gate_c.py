"""Gate C of QRHead PREREG: in-context QRRetriever vs current head, inside the gold document.

Phases (each skips work already done):
  1. speed     24-layer prefill throughput (tokens/s) and ms/query for prefix attention
  2. run       QRRetriever on the 499 valid dev1 questions (32K windows, 4K overlap);
               saves candidate windows to ``cancello_c/qr_windows.jsonl`` (resumable)
  3. analysis  (CPU-only) recall@2K, q90@2K, mean rank, doc-cluster CIs, paired diffs vs
               vecchio and caldo heads restricted to the gold doc; ``results.json``,
               ``per_question.jsonl``

Free choices: ``runs/2026-11-27-qrhead/costanti_congelate.json`` (frozen prior to execution).
Usage (free GPU): .venv/Scripts/python.exe -X utf8 scripts/qrhead_gate_c.py [--analysis-only]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

OUT = ROOT / "runs" / "2026-11-27-qrhead"
GATE_DIR = OUT / "cancello_c"
CONSTANTS = json.loads((OUT / "costanti_congelate.json").read_text(encoding="utf-8"))
QUESTIONS = ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"
VALID_PATH = ROOT / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl"
BASES = ROOT / "data/synth-v2/basi.json"
DUMPS = {"vecchio": "runs/2026-11-26-dump-p4dev1-w32k", "caldo": "runs/2026-11-26-dump-p4dev1-caldo-w32k"}
BUDGETS = (1024, 2048, 4096)
N_BOOT = 2000
VERDICT_MARGIN = 0.03


def load_context():
    """Dump metadata, minimal corpus, dev1 questions, and valid subset (499)."""
    import oracle_pool as O

    meta = json.loads((ROOT / DUMPS["caldo"] / "meta.json").read_text(encoding="utf-8"))
    meta_bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    for name, folder in DUMPS.items():
        m = json.loads((ROOT / folder / "meta.json").read_text(encoding="utf-8"))
        m_bounds = m.get("bounds") if "bounds" in m else m["limiti"]
        assert m["doc_ids"] == meta["doc_ids"] and m_bounds == meta_bounds, f"{name}: corpus mismatch"
        nms_radius = m.get("nms_radius", m.get("raggio_nms"))
        n_prod = int(m.get("n_prod", m.get("n_produzione")))
        assert nms_radius == 48 and n_prod == 300
    corpus = O._minimal_corpus(meta, Path(meta["hidden_dir"]))
    questions = {r["qid"]: r for r in map(json.loads, QUESTIONS.read_text(encoding="utf-8").splitlines())}
    # valid_large also includes questions from other files (multihop); the 499 are single-hop
    valid = O.valid_large(VALID_PATH, BASES, "dev") & set(questions)
    assert len(valid) == 499, f"valid_large & single-hop = {len(valid)} questions, expected 499"
    return meta, corpus, questions, valid


# --------------------------------------------------------------------------- 1. speed


def measure_speed(cfg, tok, heads, result: dict) -> None:
    """Prefill tokens/s (24 layers, 32K windows in 8K blocks) and ms/query on prefix."""
    import torch

    from cr.model.attention import build_prefix
    from cr.model.backbone import Backbone
    from cr.train import data as D

    doc = "0704eff86e303236"  # long dev1 doc (127K tokens): used for timing only, not heads
    ids, _ = D.tokenize_document(tok, D.read_text(doc))
    ids = torch.as_tensor(ids[:32768]).long()
    q_ids, _ = D.encode_question(tok, "Quali sono le condizioni previste per il rimborso delle spese?")
    out: dict = {"benchmark_doc": doc, "window_tokens": int(len(ids))}
    assert len(ids) == 32768, len(ids)
    for L in sorted({24, max(l for l, _ in heads) + 1}):
        bcfg = dataclasses.replace(cfg.backbone, layer=L)
        bb = Backbone(bcfg, device="cuda", attn_impl="sdpa")
        all_heads = [(l, h) for l in (3, 7, 11, 15, 19, 23) if l < L for h in range(8)]
        build_prefix(bb, ids[:8192], block=8192)  # warmup
        reps = []
        for _ in range(3):
            pf = build_prefix(bb, ids, block=8192)
            reps.append(pf.seconds)
        pf.continue_with(torch.as_tensor(q_ids), heads if L != 24 else all_heads)  # warmup
        res = {"layer": L, "prefill_32K_s": reps, "tokens_per_s": float(len(ids) / np.median(reps))}
        for name, head_subset in (("selected_heads", [h for h in heads if h[0] < L]), ("all_loaded_layer_heads", all_heads)):
            ms = []
            for _ in range(10):
                s0 = pf.continuation_seconds
                pf.continue_with(torch.as_tensor(q_ids), head_subset)
                ms.append(1e3 * (pf.continuation_seconds - s0))
            res[f"ms_query_{name}_prefix_32K"] = {
                "n_heads": len(head_subset),
                "median": float(np.median(ms)),
                "p95": float(np.percentile(ms, 95)),
                "n_query_tokens": int(len(q_ids)),
            }
        pf8 = build_prefix(bb, ids[:8192], block=8192)
        ms8 = []
        for _ in range(10):
            s0 = pf8.continuation_seconds
            pf8.continue_with(torch.as_tensor(q_ids), [h for h in heads if h[0] < L])
            ms8.append(1e3 * (pf8.continuation_seconds - s0))
        res["ms_query_selected_heads_prefix_8K"] = float(np.median(ms8))
        res["peak_memory_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        out[f"L{L}"] = res
        print(f"speed L={L}: {res['tokens_per_s']:.0f} tokens/s; {res}", flush=True)
        del bb, pf, pf8
        torch.cuda.empty_cache()
    result["speed"] = out


# --------------------------------------------------------------------------- 2. execution


def run_eval(cfg, tok, heads, questions, valid, corpus, args) -> None:
    import torch

    from cr.eval.baselines.qrretriever import ConfigQR, QRRetriever
    from cr.model.backbone import Backbone
    from cr.train import data as D
    from cr.train import fast_eval as E
    from dump_candidates import select_radius_windows

    c = CONSTANTS["cancello_C"]
    assert c["smoothing"] == 15 and c["budget"] == 2048
    path = GATE_DIR / "qr_windows.jsonl"
    if not path.is_file() and (GATE_DIR / "qr_finestre.jsonl").is_file():
        path = GATE_DIR / "qr_finestre.jsonl"
    done: set[str] = set()
    if path.exists():
        done = {json.loads(r)["qid"] for r in path.read_text(encoding="utf-8").splitlines() if r.strip()}
    L = max(l for l, _ in heads) + 1
    bb = Backbone(dataclasses.replace(cfg.backbone, layer=L), device="cuda", attn_impl="sdpa")
    qr = QRRetriever(bb, tok, heads, ConfigQR(), pick_windows=select_radius_windows)
    doc_ids = corpus.doc_ids
    doc_timings = []
    verified = False
    t_start = time.perf_counter()
    timings_path = GATE_DIR / "doc_timings.jsonl"
    if not timings_path.is_file() and (GATE_DIR / "tempi_documenti.jsonl").is_file():
        timings_path = GATE_DIR / "tempi_documenti.jsonl"
    for di, d in enumerate(doc_ids):
        qs = sorted((q for q in questions.values() if q["doc_id"] == d and q["qid"] in valid), key=lambda q: q["qid"])
        qs = [q for q in qs if q["qid"] not in done]
        if not qs:
            continue
        if args.max_docs and len(doc_timings) >= args.max_docs:
            break
        text = D.read_text(d)
        ids, off = D.tokenize_document(tok, text)
        assert off.shape == corpus.offsets[di].shape and np.array_equal(off, corpus.offsets[di]), f"{d}: tokenization mismatch vs w32k hidden states"
        excluded = D.excluded_token_mask(text, off)
        t0 = time.perf_counter()
        prim, sec, t = qr.document_scores(ids, [q["question"] for q in qs])
        torch.cuda.synchronize()
        t_score = time.perf_counter() - t0
        base = int(corpus.bounds[di])
        rows = []
        t1 = time.perf_counter()
        for i, q in enumerate(qs):
            rec = {"qid": q["qid"], "doc_id": d, "di": di}
            for name, sc in (("prim", prim[i]), ("sec", sec[i])):
                f = qr.windows(sc, excluded)
                if not verified:  # local copy must match dump_candidates
                    bounds = np.array([0, len(ids)], dtype=np.int64)
                    lo, hi = E.smoothing_indices(bounds, 15, sc.device)
                    sm = E.smooth_scores(sc, torch.from_numpy(~excluded).to(sc.device), lo, hi)
                    ref = select_radius_windows(sm, bounds, 96, 48, 300)
                    assert [x[:3] for x in ref] == [x[:3] for x in f], "NMS: QRRetriever and dump_candidates diverge"
                    verified = True
                rec[name] = [[base + a, base + b, round(float(v), 8)] for (_d, a, b, v) in f]
            rows.append(rec)
        t_peaks = time.perf_counter() - t1
        with path.open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        info = {
            "doc": d,
            "n_tokens": int(len(ids)),
            "n_questions": len(qs),
            "n_windows": int(t.n_nulls),
            "prefill_s": t.prefill_s,
            "null_s": t.null_s,
            "continuations_s": t.continuations_s,
            "n_window_questions": t.n_window_questions,
            "scores_s": t_score,
            "peaks_s": t_peaks,
        }
        doc_timings.append(info)
        print(
            f"[{di + 1}/{len(doc_ids)}] {d}: {len(ids)} tokens, {len(qs)} questions, {t.n_nulls} windows, "
            f"prefill {t.prefill_s:.1f}s ({t.n_prefill_tokens / max(t.prefill_s, 1e-9):.0f} tok/s), "
            f"{1e3 * t.continuations_s / max(1, t.n_window_questions):.0f} ms/(question,window), peaks {t_peaks:.1f}s "
            f"(elapsed {time.perf_counter() - t_start:.0f}s)",
            flush=True,
        )
        with timings_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        del prim, sec
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 3. analysis


def _list_metrics(windows, corpus, q, di):
    """Compute metrics for window list ``(d, a, b, v)`` (global tokens) using production evaluation."""
    from cr.train import fast_eval as E

    r = E._metrics_row(windows, corpus, q, list(BUDGETS), 2048)
    r["q90@2K"] = float(r["coverage@2K"] >= 0.9)
    n = r["n_windows"]
    r["gold_rank_penalized"] = r["gold_rank"] if r["gold_rank"] is not None else n + 1
    r["returned_tokens_2K"] = r["n_returned_tokens"]
    return r


def analyze(questions, valid, corpus, meta) -> dict:
    import oracle_pool as O
    from cr.train import fast_eval as E

    c = CONSTANTS["cancello_C"]
    doc_idx = {d: i for i, d in enumerate(corpus.doc_ids)}
    qr_path = GATE_DIR / "qr_windows.jsonl"
    if not qr_path.is_file() and (GATE_DIR / "qr_finestre.jsonl").is_file():
        qr_path = GATE_DIR / "qr_finestre.jsonl"
    qr_rows = {}
    for r in qr_path.read_text(encoding="utf-8").splitlines():
        if r.strip():
            x = json.loads(r)
            qr_rows[x["qid"]] = x
    missing = sorted(valid - set(qr_rows))
    if missing:
        raise SystemExit(f"{len(missing)} valid questions missing QRRetriever windows (incomplete run)")

    # --- reproduction gate on dumps (like oracle_pool): recompute recall of full RRF list ---
    dumps = {}
    gate = {}
    for name, folder in DUMPS.items():
        m = json.loads((ROOT / folder / "meta.json").read_text(encoding="utf-8"))
        cand_file = ROOT / folder / "candidates.jsonl"
        if not cand_file.is_file():
            cand_file = ROOT / folder / "candidati.jsonl"
        rows = {}
        for line in cand_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line)
                rows[x["qid"]] = x
        P = np.zeros((len(rows), 5))
        bud = (1024, 2048, 4096, 8192, 12288)
        for i, x in enumerate(rows.values()):
            di = doc_idx[x["doc_id"]]
            gold_info = x.get("gold") or x["oro"]
            cs, ce = int(gold_info["cs"]), int(gold_info["ce"])
            wlist = [tuple(w[:4]) for w in x["rrf"]]
            for j, b in enumerate(bud):
                P[i, j] = E.gold_coverage(E.apply_budget(wlist, b), corpus, di, [(cs, ce)])
        names = [E._budget_name(b) for b in bud]
        rec = {f"recall@{n}": float((P[:, j] >= E.COVERAGE_THRESHOLD).mean()) for j, n in enumerate(names)}
        expected = m.get("recall_rrf_prior_check") or m["controllo_recall_rrf_prior"]
        diff = max(abs(rec[k] - expected[k]) for k in rec)
        gate[name] = {"max_diff": diff, "recomputed": rec}
        assert diff <= 2e-5, f"reproduction gate failed for {name}: {diff}"
        dumps[name] = rows

    systems: dict[str, dict[str, dict]] = {}

    def add_row(name, qid, r, q, extra=None):
        r = dict(r)
        r.update({"qid": qid, "doc_id": q["doc_id"], "type": q["type"], "lang": q.get("lang") or q.get("lingua"), "system": name})
        if extra:
            r.update(extra)
        systems.setdefault(name, {})[qid] = r

    qids = sorted(valid)
    for qid in qids:
        q = questions[qid]
        di = doc_idx[q["doc_id"]]
        x = qr_rows[qid]
        assert x["di"] == di
        for name, key in (("qrretriever", "prim"), ("qrretriever_norm", "sec")):
            f = [(di, a, b, v) for a, b, v in x[key]]
            add_row(name, qid, _list_metrics(f, corpus, q, di), q)
        for ck, rows in dumps.items():
            r = rows[qid]
            rrf_doc = [tuple(w[:4]) for w in r["rrf"] if int(w[0]) == di]
            head_doc = [tuple(w[:4]) for w in r["head"] if int(w[0]) == di]
            add_row(f"head_{ck}_rrf_doc", qid, _list_metrics(rrf_doc, corpus, q, di), q)
            add_row(f"head_{ck}_head_doc", qid, _list_metrics(head_doc, corpus, q, di), q)
            glob = [tuple(w[:4]) for w in r["rrf"]]
            add_row(f"head_{ck}_rrf_global", qid, _list_metrics(glob, corpus, q, di), q)

    doc_num = {d: i for i, d in enumerate(sorted({questions[q]["doc_id"] for q in qids}))}
    cluster = np.array([doc_num[questions[q]["doc_id"]] for q in qids])
    ones = np.ones(len(qids))

    def vec(sys_name, key):
        return np.array([float(systems[sys_name][q][key]) for q in qids])

    def ci(x):
        return O._ratio_ci(x, ones, cluster, N_BOOT)

    results: dict = {"constants": c, "reproduction_gate": gate, "n_questions": len(qids), "n_docs": len(doc_num), "systems": {}}
    for name in systems:
        rg = np.array([systems[name][q]["gold_rank"] if systems[name][q]["gold_rank"] is not None else np.nan for q in qids])
        pen = vec(name, "gold_rank_penalized")
        tok = vec(name, "returned_tokens_2K")
        results["systems"][name] = {
            "recall@1K": ci(vec(name, "recall@1K")),
            "recall@2K": ci(vec(name, "recall@2K")),
            "recall@4K": ci(vec(name, "recall@4K")),
            "q90@2K": ci(vec(name, "q90@2K")),
            "mean_rank_when_hit": float(np.nanmean(rg)),
            "median_rank_when_hit": float(np.nanmedian(rg)),
            "miss_rate_no_touch": float(np.isnan(rg).mean()),
            "mean_penalized_rank": float(pen.mean()),
            "share_list_under_2048_tokens": float((tok < 2048).mean()),
            "mean_returned_tokens": float(tok.mean()),
            "mean_n_windows": float(np.mean([systems[name][q]["n_windows"] for q in qids])),
        }
    # --- paired differences (clustered by document) --------------------------------------------------
    comparisons = {}
    for var in ("qrretriever", "qrretriever_norm"):
        for ck in ("caldo", "vecchio"):
            for wlist in ("rrf_doc", "head_doc"):
                b = f"head_{ck}_{wlist}"
                d = {}
                for metric in ("recall@2K", "q90@2K", "recall@1K", "recall@4K"):
                    d[metric] = O._ratio_ci(vec(var, metric) - vec(b, metric), ones, cluster, N_BOOT)
                comparisons[f"{var} - {b}"] = d
    # Per type (descriptive)
    by_type = {}
    for qtype in sorted({questions[q]["type"] for q in qids}):
        sel = np.array([questions[q]["type"] == qtype for q in qids])
        by_type[qtype] = {
            "n": int(sel.sum()),
            "qrretriever_recall@2K": float(vec("qrretriever", "recall@2K")[sel].mean()),
            "head_caldo_rrf_doc_recall@2K": float(vec("head_caldo_rrf_doc", "recall@2K")[sel].mean()),
            "head_vecchio_rrf_doc_recall@2K": float(vec("head_vecchio_rrf_doc", "recall@2K")[sel].mean()),
        }
    results["paired_comparisons"] = comparisons
    results["by_type"] = by_type
    prim = comparisons["qrretriever - head_caldo_rrf_doc"]["recall@2K"]
    passes = prim is not None and prim[0] >= VERDICT_MARGIN and prim[1] > 0
    results["verdict"] = {
        "criterion": c["verdetto"],
        "diff_recall@2K_vs_caldo_rrf_doc": prim,
        "outcome": "PASS" if passes else "FAIL",
    }
    with (GATE_DIR / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for name in systems:
            for q in qids:
                f.write(json.dumps(systems[name][q], ensure_ascii=False) + "\n")
    return results


def print_summary(res: dict) -> None:
    def f(x):
        return "-" if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:5.1f};{100 * x[2]:5.1f}]"

    print(f"\n== gate C: {res['n_questions']} questions, {res['n_docs']} docs ==")
    print(f"{'system':28s} {'recall@2K':>22s} {'q90@2K':>22s} {'rank (hit)':>16s} {'never hit':>9s} {'<2048tok':>9s}")
    for name, s in res["systems"].items():
        print(
            f"{name:28s} {f(s['recall@2K']):>22s} {f(s['q90@2K']):>22s} "
            f"{s['mean_rank_when_hit']:16.2f} {100 * s['miss_rate_no_touch']:8.1f}% {100 * s['share_list_under_2048_tokens']:8.1f}%"
        )
    print("\npaired differences (points, doc-cluster 95% CI):")
    for k, d in res["paired_comparisons"].items():
        print(f"  {k:52s} recall@2K {f(d['recall@2K'])}   q90@2K {f(d['q90@2K'])}")
    print("\nverdict:", res["verdict"]["outcome"], f(res["verdict"]["diff_recall@2K_vs_caldo_rrf_doc"]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis-only", action="store_true")
    p.add_argument("--skip-speed", action="store_true")
    p.add_argument("--speed-only", action="store_true")
    p.add_argument("--max-docs", type=int, default=0, help="smoke test: only first N documents (not for verdict)")
    args = p.parse_args(argv)
    GATE_DIR.mkdir(parents=True, exist_ok=True)

    from final_system import _process_priority

    priority = _process_priority()
    print("process priority (observed):", priority, flush=True)
    meta, corpus, questions, valid = load_context()
    speed_path = GATE_DIR / "speed.json"
    if not speed_path.is_file() and (GATE_DIR / "velocita.json").is_file():
        speed_path = GATE_DIR / "velocita.json"
    if not args.analysis_only:
        import cr
        from transformers import AutoTokenizer

        cfg = cr.config.load(ROOT / "configs", verbose=False)
        tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
        rt_path = OUT / "head_results.json"
        if not rt_path.is_file() and (OUT / "risultati_teste.json").is_file():
            rt_path = OUT / "risultati_teste.json"
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        heads = [tuple(h) for h in (rt.get("selected_set") or rt["insieme_usato"])]
        print("selected heads:", heads, flush=True)
        if args.speed_only:
            ev: dict = {"process_priority": priority}
            measure_speed(cfg, tok, heads, ev)
            (GATE_DIR / "speed.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
            return 0
        if not args.skip_speed and not speed_path.exists():
            ev: dict = {"process_priority": priority}
            measure_speed(cfg, tok, heads, ev)
            (GATE_DIR / "speed.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
        run_eval(cfg, tok, heads, questions, valid, corpus, args)
        if args.max_docs:
            return 0
    res = analyze(questions, valid, corpus, meta)
    res["process_priority"] = priority
    if speed_path.exists():
        res["speed"] = json.loads(speed_path.read_text(encoding="utf-8"))
    timings_path = GATE_DIR / "doc_timings.jsonl"
    if not timings_path.is_file() and (GATE_DIR / "tempi_documenti.jsonl").is_file():
        timings_path = GATE_DIR / "tempi_documenti.jsonl"
    timings = [json.loads(r) for r in timings_path.read_text(encoding="utf-8").splitlines() if r.strip()] if timings_path.is_file() else []
    if timings:
        n_wq = sum(t.get("n_window_questions", t.get("n_domande_finestra", 0)) for t in timings)
        cont_s = sum(t.get("continuations_s", t.get("continuazioni_s", 0.0)) for t in timings)
        res["execution_timings"] = {
            "n_docs": len(timings),
            "prefill_tokens": sum(t.get("n_tokens", t.get("n_token", 0)) for t in timings),
            "prefill_s": sum(t["prefill_s"] for t in timings),
            "null_s": sum(t.get("null_s", t.get("neutra_s", 0.0)) for t in timings),
            "continuations_s": cont_s,
            "n_window_questions": n_wq,
            "ms_per_window_question": 1e3 * cont_s / max(1, n_wq),
            "total_score_s": sum(t.get("scores_s", t.get("secondi_punteggi", 0.0)) for t in timings),
            "peaks_s": sum(t.get("peaks_s", t.get("secondi_picchi", 0.0)) for t in timings),
        }
    (GATE_DIR / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
