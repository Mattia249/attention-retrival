"""Exploratory distillation of probe 4 and dev1 replay on the production pool.

Usage from repo root: .venv/Scripts/python -X utf8 scripts/probe4_student.py
Parameters and criterion frozen in runs/2026-11-28-audit-studente/PROTOCOLLO.txt.
"""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import multivector_rerank as mv
import probe6_dev1 as dev
from cr.search import reorder
from cr.train import fast_eval as evalr
from cr.train import hidden
from probe6_common import NEGATIVES, ROOT, cluster_bootstrap, load_pairs, view

OUT = ROOT / "runs/2026-11-28-audit-studente"
TEACHER = ROOT / "runs/2026-11-28-sonda4"
TRAIN = ROOT / "runs/2026-11-27-sonde-meccanismi"
DIM = 64
SEED = 20261128


def project(h, matrix):
    h = h.float()
    return F.normalize((h.sign() * h.abs().sqrt()) @ matrix, dim=-1).half()


def features(q, windows):
    # All views for a given question here have 96 tokens.
    sim = (windows @ q.T).float()
    best = sim.amax(dim=1)
    top = sim.topk(4, dim=1).values.mean(dim=1)
    return torch.stack(
        [
            best.mean(1),
            best.amin(1),
            best.amax(1),
            best.std(1, unbiased=False),
            top.mean(1),
            top.amin(1),
            top.amax(1),
            sim.amax(2).mean(1),
            sim.mean((1, 2)),
            sim.std((1, 2), unbiased=False),
            F.cosine_similarity(windows.float().mean(1), q.float().mean(0)[None]),
        ],
        dim=1,
    )


def fit(matrix):
    rows, meta = load_pairs()
    bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    base = dict(zip(meta["doc_ids"], bounds[:-1], strict=True))
    q_cache = torch.load(TRAIN / "domande-train-cpu.pt", weights_only=False, map_location="cpu")
    entries = q_cache.get("entries") or q_cache["voci"]
    scores_path = TEACHER / "train_scores.npz"
    if not scores_path.is_file():
        scores_path = TEACHER / "punteggi_train.npz"
    with np.load(scores_path) as z:
        assert z["qid"].tolist() == [r["qid"] for r in rows]
        targets = z["L_chiede"]
    docs = {}
    X, y = [], []
    for r, target in zip(rows, targets, strict=True):
        h, start = entries[r["qid"]]
        q = project(h[start:].cuda(), matrix)
        windows, values = [], []
        for i, name in enumerate(("positivo", *NEGATIVES)):
            w = r.get("positive") if name == "positivo" and "positive" in r else r[name]
            if w is None:
                continue
            d = w["doc"]
            if d not in docs:
                docs[d] = hidden.read_hidden(ROOT / "data/hidden/train-L12-w32k", d)
            a, b = w["a"] - base[d], w["b"] - base[d]
            windows.append(docs[d][a:b])
            values.append(target[i])
        vectors = project(hidden.to_torch_bf16(np.stack(windows), "cuda"), matrix)
        x = features(q, vectors).double().cpu().numpy()
        X.extend(x - x.mean(0))
        y.extend(values - np.mean(values))
    X, y = np.asarray(X), np.asarray(y)
    scale = X.std(0).clip(1e-8)
    X /= scale
    weights = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y) / scale
    np.savez(OUT / "student.npz", weights=weights, seed=SEED, dim=DIM)
    return torch.tensor(weights, device="cuda", dtype=torch.float32)


def build_index(meta, matrix):
    bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    keys = torch.empty((bounds[-1], DIM), device="cuda", dtype=torch.float16)
    for d, s in zip(meta["doc_ids"], bounds[:-1], strict=True):
        h = hidden.read_hidden(meta["hidden_dir"], d)
        for a in range(0, len(h), 8192):
            block = hidden.to_torch_bf16(h[a : a + 8192], "cuda")
            keys[s + a : s + a + len(block)] = project(block, matrix)
    return keys


def compute_metrics(wlist, ctx, r):
    di = r["di"]
    spans = (r.get("gold") or r["oro"])["spans"]
    iv = evalr.apply_budget(wlist, 2048)
    char = evalr.gold_coverage(iv, ctx["corpus"], di, spans[:1])
    agg = evalr.gold_coverage(iv, ctx["corpus"], di, spans)
    token = evalr.token_span_coverages(iv, ctx["corpus"], di, spans)
    return dict(char=char, agg=agg, token=token[0], every=min(token))


def read_jsonl_by_qid(path):
    with path.open(encoding="utf8") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(SEED)
    matrix = torch.randn(1024, DIM, generator=gen).cuda() / DIM**0.5
    weights = fit(matrix)
    print("Fit completed on the 300 training questions.", flush=True)
    q_cache = torch.load(dev.QUESTION_CACHE, weights_only=False, map_location="cpu")
    entries = q_cache.get("entries") or q_cache["voci"]
    teacher_path = TEACHER / "scores_dev1_sonda4.jsonl"
    if not teacher_path.is_file():
        teacher_path = TEACHER / "punteggi_dev1_sonda4.jsonl"
    teacher = read_jsonl_by_qid(teacher_path)
    with (ROOT / "data/splits/documents.csv").open(encoding="utf-8-sig", newline="") as f:
        family = {r["doc_id"]: (r.get("group") or r["gruppo"]) for r in csv.DictReader(f)}
    results = {}
    keys = None
    for ck in dev.CHECKPOINT:
        ctx = dev.checkpoint_context(ck, print)
        meta, corpus = ctx["meta"], ctx["corpus"]
        bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
        if keys is None:
            keys = build_index(meta, matrix)
            identity = (meta["hidden_dir"], meta["doc_ids"], bounds)
        assert identity == (meta["hidden_dir"], meta["doc_ids"], bounds)
        ref = read_jsonl_by_qid(TEACHER / f"per_question_dev1_{ck}.jsonl")
        assert set(ref) == set(dev.valid_qids()) == set(teacher)
        records, timings = [], []
        max_diff = 0.0
        for r in ctx["rows"]:
            qid = r["qid"]
            if qid not in ref:
                continue
            cand = r["rrf"]
            k = dev.K
            qq, ww = ctx["query"](qid)
            score = mv.candidate_maxsim(ctx["head"], qq, ww, ctx["keys"], cand, k)
            _, pp = reorder.rerank_windows(cand, score, r["lp"], k)
            s2 = dev.s2_order_indices(pp, k)
            torch.cuda.synchronize()
            start = time.perf_counter()
            views = []
            for d, a, b, *_ in cand[:k]:
                s = bounds[d]
                va, vb = view(a - s, b - s, bounds[d + 1] - s)
                views.append((d, s + va, s + vb))
            starts = torch.tensor([v[1] for v in views], device="cuda")
            assert all(b - a == 96 for _, a, b in views)
            windows = keys[starts[:, None] + torch.arange(96, device="cuda")]
            h, start_tok = entries[qid]
            q = project(h[start_tok:].cuda(), matrix)
            score = (features(q, windows) @ weights).cpu().numpy()
            docs = [v[0] for v in views]
            lp = np.asarray(r["lp"])[docs]
            new_ord = dev.rrf_order_from_orders(s2, reorder.prior_score(score, lp), k)
            wlist = dev.list_from_indices(cand, new_ord, k)
            timings.append((time.perf_counter() - start) * 1000)
            tab = {tuple(v[:3]): v[3] for v in teacher[qid]["v"]}
            tscore = [tab[v] for v in views]
            ord_t = dev.rrf_order_from_orders(s2, reorder.prior_score(tscore, lp), k)
            lists = {
                "prod": cand,
                "S2": dev.list_from_indices(cand, s2, k),
                "teacher": dev.list_from_indices(cand, ord_t, k),
                "student": wlist,
            }
            values = {name: compute_metrics(order, ctx, r) for name, order in lists.items()}
            gold_info = r.get("gold") or r["oro"]
            for name, hist in (("prod", "prod"), ("S2", "S2"), ("teacher", "RRF(S2,nuovo)")):
                max_diff = max(max_diff, abs(values[name]["char"] - ref[qid]["cov"][hist][1]))
            records.append(
                dict(
                    qid=qid,
                    group=family[r["doc_id"]],
                    doc=r["doc_id"],
                    span=len(gold_info["spans"]),
                    prior_std=float(np.std(r["lp"])),
                    values=values,
                )
            )
        assert len({r["qid"] for r in records}) == len(records) == len(ref)
        with (OUT / f"student_questions_{ck}.jsonl").open("w", encoding="utf8") as f:
            for r in records:
                print(json.dumps(r), file=f)
        groups = [r["group"] for r in records]
        res = {
            "n": len(records),
            "n_families": len(set(groups)),
            "max_historical_cov_diff": max_diff,
            "student_ms_p50_p95": np.percentile(timings[10:], [50, 95]).tolist(),
            "prior_std_dev_p10_p50_p90": np.percentile(
                [r["prior_std"] for r in records], [10, 50, 90]
            ).tolist(),
        }
        for met in ["char", "token", "every"]:
            v = {
                name: np.array([r["values"][name][met] >= 0.5 for r in records], float)
                for name in lists
            }
            res[met] = {name: float(arr.mean()) for name, arr in v.items()}
            for name in ["teacher", "student"]:
                res[met][name + "_delta_S2"] = cluster_bootstrap(v[name] - v["S2"], groups)
        results[ck] = res
        print(ck, json.dumps(res), flush=True)
        del ctx, corpus
        torch.cuda.empty_cache()
    (OUT / "student_results.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
