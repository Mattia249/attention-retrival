"""Shared dev1 evaluation for probes 6 and 4 (PREREG §4 and criterion G).

Pool and tail match production: for each valid question (499), the top 128 windows of the
production RRF list (``dump-p4dev1-w32k`` primary, ``dump-p4dev1-caldo-w32k`` sensitivity) are
reranked by probe score (+ doc prior ``lambda*sigma*logp(doc)``, lambda=0.5), packed with
``apply_budget`` at 1K/2K/4K/8K/12K, evaluated by >=50% coverage on the first gold span.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from probe6_common import ROOT, Documents, Log, view

QUESTIONS_JSONL = ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"
QUESTION_CACHE = ROOT / "data/hidden/domande-p4-dev1.pt"
BASES = ROOT / "data/synth-v2/basi.json"
VALID = ROOT / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl"
RUN_MV = ROOT / "runs/2026-11-27-riordino-multivettore"
CHECKPOINT = {
    "vecchio": ("dump-p4dev1-w32k", "p4dev1-vecchio"),
    "caldo": ("dump-p4dev1-caldo-w32k", "p4dev1-caldo"),
}
K = 128
LAMBDA = 0.5
K_RRF = 60
BUDGETS = (1024, 2048, 4096, 8192, 12288)
BUDGET_NAMES = ["1K", "2K", "4K", "8K", "12K"]
VARIANTS = ("prod", "S2", "nuovo", "RRF(prod,nuovo)", "RRF(S2,nuovo)")


def s2_order_indices(pp, k: int) -> np.ndarray:
    """Indices ``0..k-1`` in S2 order (1:1 RRF between production rank and ``pp`` rank)."""
    pp = np.asarray(pp, dtype=np.float64)[:k]
    order = np.argsort(-pp, kind="stable")
    new_rank = np.empty(k, dtype=np.int64)
    new_rank[order] = np.arange(1, k + 1)
    rrf = 1.0 / (K_RRF + np.arange(1, k + 1)) + 1.0 / (K_RRF + new_rank)
    return np.argsort(-rrf, kind="stable")


def rrf_order_from_orders(order_a: np.ndarray, pp_b, k: int) -> np.ndarray:
    """1:1 RRF (k=60) between ``order_a`` and rank induced by ``pp_b``; ties follow ``order_a``."""
    pos_a = np.empty(k, dtype=np.int64)
    pos_a[np.asarray(order_a)] = np.arange(1, k + 1)
    ob = np.argsort(-np.asarray(pp_b, dtype=np.float64)[:k], kind="stable")
    pos_b = np.empty(k, dtype=np.int64)
    pos_b[ob] = np.arange(1, k + 1)
    rrf = 1.0 / (K_RRF + pos_a) + 1.0 / (K_RRF + pos_b)
    base = np.asarray(order_a)
    return base[np.argsort(-rrf[base], kind="stable")]


def list_from_indices(cand: list, order: np.ndarray, k: int) -> list:
    return [cand[i] for i in order] + cand[k:]


def criterion_g(stat: dict, primary: str = "RRF(S2,nuovo)") -> dict:
    """Evaluate criterion G against ``stat['recall@2K']``."""
    b = stat["recall@2K"]

    def g(name):
        d_s2, d_p = b[name]["diff_vs_S2"], b[name]["diff_vs_prod"]
        return {
            "delta_vs_S2": d_s2,
            "delta_vs_prod": d_p,
            "ok_delta_vs_S2_ge_1": bool(d_s2[0] >= 1.0),
            "ok_lo_gt_0": bool(d_s2[1] > 0),
            "ok_no_drop_vs_prod": bool(d_p[0] >= 0),
            "passes_G": bool(d_s2[0] >= 1.0 and d_s2[1] > 0 and d_p[0] >= 0),
        }

    out = {"primary": primary, primary: g(primary)}
    for name in ("RRF(prod,nuovo)", "nuovo"):
        out[name] = g(name)
    return out


def load_dump(dump_name: str, data_run: str = "2026-11-26"):
    run_dir = ROOT / "runs" / f"{data_run}-{dump_name}"
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    nms_radius = meta.get("nms_radius", meta.get("raggio_nms"))
    n_prod = int(meta.get("n_prod", meta.get("n_produzione")))
    if nms_radius != 48 or n_prod != 300:
        raise SystemExit(f"{dump_name}: nms_radius={nms_radius} n_prod={n_prod}")
    cand_file = run_dir / "candidates.jsonl"
    if not cand_file.is_file():
        cand_file = run_dir / "candidati.jsonl"
    rows = [json.loads(x) for x in cand_file.read_text("utf-8").splitlines() if x.strip()]
    return meta, rows


def references(set_name: str) -> dict:
    """Load MaxSim reference metrics per question (``prod``, ``s2``, ``riord`` at K=128)."""
    out = {}
    for r in map(json.loads, (RUN_MV / set_name / "per_question.jsonl").read_text("utf-8").splitlines()):
        valid = r["valid"] if "valid" in r else r["valida"]
        out[r["qid"]] = {"valid": valid, "prod": r["prod"], "s2": r["k"]["128"]["s2"], "riord": r["k"]["128"]["riord"]}
    return out


def valid_qids() -> list[str]:
    from oracle_pool import valid_large

    allowed = valid_large(VALID, BASES, "dev")
    ref = references(CHECKPOINT["vecchio"][1])
    v = sorted(q for q, x in ref.items() if x["valid"])
    assert set(v) == set(allowed) & set(ref) and len(v) == 499, (len(v), len(allowed))
    return v


def question_views(rows_per_ck: dict, meta0: dict, docs: Documenti, qid: str):
    """Deduplicated centered views ``(d, a_glob, b_glob)`` for top-128 windows across checkpoints."""
    lim = meta0.get("bounds") if "bounds" in meta0 else meta0["limiti"]
    mapping, views = {}, {}
    for rows in rows_per_ck.values():
        r = rows[qid]
        for c in r["rrf"][:K]:
            d, a, b = int(c[0]), int(c[1]), int(c[2])
            if (d, a, b) in mapping:
                continue
            s = lim[d]
            n = lim[d + 1] - s
            va, vb = view(a - s, b - s, n)
            v = (d, va + s, vb + s)
            mapping[(d, a, b)] = v
            views[v] = None
    return sorted(views), mapping


def scores_phase(out: Path, name: str, score_fn, tok, log: Log) -> dict:
    """Score the union of views across checkpoints for every valid dev1 question (resumable)."""
    from cr.train import data as D

    qv = valid_qids()
    meta0, _ = load_dump(CHECKPOINT["vecchio"][0])
    meta1, _ = load_dump(CHECKPOINT["caldo"][0])
    lim0 = meta0.get("bounds") if "bounds" in meta0 else meta0["limiti"]
    lim1 = meta1.get("bounds") if "bounds" in meta1 else meta1["limiti"]
    assert lim0 == lim1 and meta0["doc_ids"] == meta1["doc_ids"]
    rows = {ck: {r["qid"]: r for r in load_dump(d)[1]} for ck, (d, _) in CHECKPOINT.items()}
    dq = {q["qid"]: q for q in D.read_jsonl(str(QUESTIONS_JSONL))}
    docs = Documents(tok)
    for d, di in zip(meta0["doc_ids"], range(len(meta0["doc_ids"])), strict=True):
        n = lim0[di + 1] - lim0[di]
        assert len(docs.ids(d)) == n, f"{d}: {len(docs.ids(d))} tokens vs {n}"
    cache = out / f"scores_dev1_{name}.jsonl"
    if not cache.is_file() and (out / f"punteggi_dev1_{name}.jsonl").is_file():
        cache = out / f"punteggi_dev1_{name}.jsonl"
    done: dict[str, dict] = {}
    if cache.is_file():
        for r in map(json.loads, cache.read_text("utf-8").splitlines()):
            done[r["qid"]] = {tuple(v[:3]): v[3] for v in r["v"]}
    t0 = time.perf_counter()
    with cache.open("a", encoding="utf-8") as f:
        for i, qid in enumerate(qv):
            if qid in done:
                continue
            views, _ = question_views(rows, meta0, docs, qid)
            ids_list = [docs.ids(meta0["doc_ids"][d])[a - lim0[d] : b - lim0[d]] for d, a, b in views]
            r0 = rows["vecchio"][qid]
            lang = r0.get("lang") or r0["lingua"]
            s = score_fn(qid, dq[qid]["question"], lang, ids_list)
            assert len(s) == len(views)
            done[qid] = {v: float(x) for v, x in zip(views, s, strict=True)}
            f.write(json.dumps({"qid": qid, "v": [[*v, float(x)] for v, x in zip(views, s, strict=True)]}) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                log(f"scores {i + 1}/{len(qv)} ({time.perf_counter() - t0:.0f}s)")
    return done


def checkpoint_context(ck: str, log: Log):
    """Load corpus, head, keys, and questions for ``ck``."""
    import torch

    import cr
    from cr.indexer.head import IndexerHead
    from cr.train import data as D
    from cr.train import fast_eval as E

    dump_name, _ = CHECKPOINT[ck]
    meta, rows = load_dump(dump_name)
    q_path = meta.get("questions") or meta["domande"]
    questions = D.read_jsonl(str(ROOT / q_path))
    dq = {q["qid"]: q for q in questions}
    dev = "cuda"
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    corpus = E.DevCorpus.load(meta["hidden_dir"], list(meta["doc_ids"]))
    expected_bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    assert corpus.bounds.tolist() == list(expected_bounds)
    hq = E.cached_questions(QUESTION_CACHE, [dq[r["qid"]] for r in rows])
    assert hq is not None, "Question cache missing"
    head = IndexerHead.from_config(cfg).to(dev)
    ckp = Path(meta["checkpoint"])
    ckp = ckp if ckp.is_absolute() else ROOT / ckp
    st = torch.load(ckp, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.compute_keys(head, corpus, dev)
    log(f"[{ck}] corpus {corpus.n_tokens} tokens, {len(rows)} questions, checkpoint {meta['checkpoint']}")

    def query(qid):
        h, ini = hq[qid]
        qq, ww = head.queries(h.to(dev).to(dt))
        return qq[ini:].float(), ww[ini:].float()

    return {"meta": meta, "rows": rows, "corpus": corpus, "head": head, "keys": keys, "query": query}


def variant_stats(sub: list[dict], n_boot: int) -> dict:
    """Recall (>=50%) and q90 (>=90%) per budget and variant; paired diffs vs prod & S2."""
    from oracle_pool import _ratio_ci

    doc = np.array([x["doc"] for x in sub])
    ones = np.ones(len(sub))
    pt = lambda x: None if x is None else [round(100 * v, 3) for v in x]
    out: dict = {"n": len(sub), "n_doc": len(set(doc.tolist()))}
    for thresh, tag in ((0.5, "recall"), (0.9, "q90")):
        for j, n in enumerate(BUDGET_NAMES):
            v = {name: np.array([x["cov"][name][j] >= thresh for x in sub], float) for name in VARIANTS}
            block = {}
            for name in VARIANTS:
                block[name] = {
                    "value": pt(_ratio_ci(v[name], ones, doc, n_boot)),
                    "diff_vs_prod": pt(_ratio_ci(v[name] - v["prod"], ones, doc, n_boot)),
                    "diff_vs_S2": pt(_ratio_ci(v[name] - v["S2"], ones, doc, n_boot)),
                }
            out[f"{tag}@{n}"] = block
    return out


def rerank_phase(out: Path, name: str, scores: dict, _tok, log: Log, n_boot: int = 2000) -> dict:
    """Rerank both checkpoints using probe scores and verify prod/S2 reproduction gates."""
    import torch

    import multivector_rerank as MR
    from cr.search import reorder as R
    from cr.train import fast_eval as E

    qv = valid_qids()
    res = {"name": name, "K": K, "lambda": LAMBDA, "checkpoint": {}}
    for ck, (_, set_name) in CHECKPOINT.items():
        ctx = checkpoint_context(ck, log)
        rows = {r["qid"]: r for r in ctx["rows"]}
        meta, corpus, head, keys = ctx["meta"], ctx["corpus"], ctx["head"], ctx["keys"]
        doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
        lim = meta.get("bounds") if "bounds" in meta else meta["limiti"]
        ref = references(set_name)

        def cov(r, wlist):
            di = doc_idx[r["doc_id"]]
            gold_info = r.get("gold") or r["oro"]
            sp = [(int(gold_info["cs"]), int(gold_info["ce"]))]
            return [float(E.gold_coverage(E.apply_budget(wlist, b), corpus, di, sp)) for b in BUDGETS]

        rec, mism_prod, mism_s2, t0 = [], 0, 0, time.perf_counter()
        with torch.no_grad():
            for i, qid in enumerate(qv):
                r = rows[qid]
                wlist = [tuple(x) for x in r["rrf"]]
                qq, ww = ctx["query"](qid)
                s_ms = MR.candidate_maxsim(head, qq, ww, keys, wlist, K)
                _, pp_ms = R.rerank_windows(wlist, s_ms, r["lp"], K)
                ord_s2 = s2_order_indices(pp_ms, K)
                s2_list = list_from_indices(wlist, ord_s2, K)
                assert [tuple(x[:3]) for x in s2_list] == [tuple(x[:3]) for x in R.rerank_windows_s2(wlist, pp_ms, K)], "S2 mismatch"
                sc = scores[qid]
                s_new = []
                for c in wlist[:K]:
                    d, a, b = int(c[0]), int(c[1]), int(c[2])
                    s = lim[d]
                    va, vb = view(a - s, b - s, lim[d + 1] - s)
                    s_new.append(sc[(d, va + s, vb + s)])
                new_list, pp_new = R.rerank_windows(wlist, np.asarray(s_new), r["lp"], K)
                ord_pn = s2_order_indices(pp_new, K)
                ord_sn = rrf_order_from_orders(ord_s2, pp_new, K)
                cv = {
                    "prod": cov(r, wlist),
                    "S2": cov(r, s2_list),
                    "nuovo": cov(r, new_list),
                    "RRF(prod,nuovo)": cov(r, list_from_indices(wlist, ord_pn, K)),
                    "RRF(S2,nuovo)": cov(r, list_from_indices(wlist, ord_sn, K)),
                }
                mism_prod += int(cv["prod"] != [float(x) for x in ref[qid]["prod"]])
                mism_s2 += int(cv["S2"] != [float(x) for x in ref[qid]["s2"]])
                rec.append({
                    "qid": qid, "doc": r["doc_id"], "type": r["type"],
                    "lang": r.get("lang") or r["lingua"], "cov": cv,
                })
                if (i + 1) % 100 == 0:
                    log(f"[{ck}] reranks {i + 1}/{len(qv)} ({time.perf_counter() - t0:.0f}s)")
        gate = {
            "n": len(qv),
            "prod_mismatches": mism_prod,
            "S2_mismatches": mism_s2,
            "rule": "prod exact; S2 within 1%",
            "ok": bool(mism_prod == 0 and mism_s2 <= 0.01 * len(qv)),
        }
        log(f"[{ck}] reproduction gate: {json.dumps(gate)}")
        with (out / f"per_question_dev1_{ck}.jsonl").open("w", encoding="utf-8") as f:
            for x in rec:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        res["checkpoint"][ck] = {"reproduction_gate": gate, "stats": None, "G": None}
        if not gate["ok"]:
            log(f"[{ck}] GATE FAILED: skipping metrics")
            continue
        st = variant_stats(rec, n_boot)
        res["checkpoint"][ck]["stats"] = st
        res["checkpoint"][ck]["G"] = criterion_g(st)
        sub = {}
        for key, pred in (
            ("puntuale", lambda x: x["type"] == "puntuale"),
            ("tabella", lambda x: x["type"] == "tabella"),
            ("it", lambda x: x["lang"] == "it"),
            ("en", lambda x: x["lang"] == "en"),
        ):
            sub_rows = [x for x in rec if pred(x)]
            if sub_rows:
                sub[key] = {k: v for k, v in variant_stats(sub_rows, n_boot).items() if k in ("n", "n_doc", "recall@2K")}
        res["checkpoint"][ck]["per_subset"] = sub
        del ctx, keys, head
        torch.cuda.empty_cache()
    return res


def log_print(res: dict, log: Log) -> None:
    f = lambda x: "-" if x is None else f"{x[0]:6.2f} [{x[1]:6.2f};{x[2]:6.2f}]"
    for ck, v in res["checkpoint"].items():
        log(f"\n=== {res['name']} dev1 ({ck}) gate: {v['reproduction_gate']} ===")
        if v["stats"] is None:
            continue
        st = v["stats"]
        for tag in ("recall", "q90"):
            for n in BUDGET_NAMES:
                b = st[f"{tag}@{n}"]
                log(f"{tag}@{n}: " + " | ".join(f"{k} {b[k]['value'][0]:5.1f}" for k in VARIANTS))
        b = st["recall@2K"]
        for k in VARIANTS[2:]:
            log(f"recall@2K {k:16s} val {f(b[k]['value'])}  vs prod {f(b[k]['diff_vs_prod'])}  vs S2 {f(b[k]['diff_vs_S2'])}")
        log("G:", json.dumps(v["G"], ensure_ascii=False))
