"""Probe 3 (part 2): DeltaNet recurrent state as a document prior vs document BM25.

Definitions (Probe 3 PREREG + brief, frozen before computing numbers):
  e(l,h,t) = || q_t^T S_d(l,h) ||^2 over query tokens t (after the "Query: " template);
  E(d,q,l) = mean over heads and tokens; s(d,q,l) = E(d,q,l) - mean_{q' in B} E(d,q',l)
  (B = 100 background training questions, seed 20261127, disjoint from the 300 pairs).
  Non-primary variant: E / mean_h ||S_d(l,h)||_F^2 before background subtraction.
  "Layer mean" = average of raw s across the 9 DeltaNet layers.
  1:1 RRF fusion (k=60) between document BM25 rank and document state rank.
  Layer selection rule (locked before inspecting dev1): layer with the highest routing top-1
  on the training pairs; ties fall back to the mean across layers.

Phases:
  --phase train  frozen training pairs (SHA-verified): pairwise accuracy, routing over 344 docs,
                 BM25, fusion, tertiles; SELECTS the layer and writes runs/2026-11-27-sonda3/layer_choice.json
  --phase dev1   one-shot evaluation with locked config (aborts without layer choice file)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import DocBM25, _process_priority, log_softmax_prior  # noqa: E402

OUT = ROOT / "runs/2026-11-27-sonda3"
PAIRS = ROOT / "runs/2026-11-27-sonde-meccanismi/coppie.jsonl"
PAIRS_SHA256 = "450c6eab562437696b8cd4d539d355f1a565fd7db968b83337d227d299cf1f7f"
BG_SEED = 20261127
N_BG = 100
K_RRF = 60
LAYERS = (0, 1, 2, 4, 5, 6, 8, 9, 10)
LAYER_NAMES = [f"L{l}" for l in LAYERS] + ["mean"]
HIDDEN_TRAIN = ROOT / "data/hidden/train-L12-w32k"
HIDDEN_DEV = ROOT / "data/hidden/qwen3.5-0.8b-L12-w32k"
N_BOOT = 2000


# ------------------------------------------------------------------ statistics (CPU, numpy)


def topk_credit(scores: np.ndarray, gold: np.ndarray, k: int) -> np.ndarray:
    """Expected top-k credit under uniform tie-breaking: ``scores`` [N, D], ``gold`` [N] (col index)."""
    g = scores[np.arange(len(gold)), gold][:, None]
    greater = (scores > g).sum(1)
    ties = (scores == g).sum(1)  # includes gold
    return np.clip((k - greater) / ties, 0.0, 1.0)


def ordinal_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ordinal rank per row (descending score, stable tie-breaking by column index)."""
    order = np.argsort(-scores, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(1, scores.shape[1] + 1)[None, :].repeat(len(scores), 0), axis=1)
    return r


def rrf_doc(scores_a: np.ndarray, scores_b: np.ndarray) -> np.ndarray:
    """1:1 RRF (k=60) over ordinal ranks of two document score matrices."""
    return 1.0 / (K_RRF + ordinal_ranks(scores_a)) + 1.0 / (K_RRF + ordinal_ranks(scores_b))


def cluster_bootstrap(values: np.ndarray, cluster: np.ndarray, seed: int = 0, n_boot: int = N_BOOT):
    """Mean and 95% cluster-bootstrap percentile CI grouped by document."""
    values = np.asarray(values, float)
    ud, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return float(values.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt(x) -> str:
    return f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def tertile(pos: np.ndarray) -> np.ndarray:
    return np.minimum((pos * 3).astype(int), 2)


# ------------------------------------------------------------------ model and states


def load_states(doc_ids: list[str], device="cuda"):
    """Load ``S`` [D, 9, 16, 128, 128] fp32 on device and per-document info."""
    import torch

    parts, infos = [], []
    for d in doc_ids:
        f = torch.load(OUT / "stati" / f"{d}.pt", weights_only=False)
        assert f["info"]["layers"] == list(LAYERS), d
        parts.append(f.get("states") if "states" in f else f["stati"])
        infos.append(f["info"])
    return torch.stack(parts).to(device), infos


def encode_queries(bb, tok, texts: list[str]):
    """For each question: ``{layer: q [T', 16, 128] fp32 GPU}`` for tokens after the template."""
    import torch

    from cr.model import deltanet_state as SD
    from cr.train import data as D

    out = []
    with SD.capture_q(bb, LAYERS) as qs, torch.no_grad():
        for t in texts:
            ids, start = D.encode_question(tok, t, D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
            x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to("cuda")
            bb.encode(x)
            out.append({l: qs[l][start:].clone() for l in LAYERS})
    return out


def energies(qs: list[dict], S, doc_block: int = 128) -> np.ndarray:
    """``E`` [Nq, D, 9]: mean over heads and tokens of ``|| q_t^T S ||^2``."""
    import torch

    D = S.shape[0]
    E = np.zeros((len(qs), D, len(LAYERS)), dtype=np.float64)
    with torch.no_grad():
        for i, q in enumerate(qs):
            for li, l in enumerate(LAYERS):
                qh = q[l].permute(1, 0, 2)[None]  # [1, H, T, dk]
                for a in range(0, D, doc_block):
                    Sl = S[a : a + doc_block, li]  # [d, H, dk, dv]
                    o = torch.matmul(qh, Sl)  # [d, H, T, dv]
                    E[i, a : a + doc_block, li] = (o * o).sum(-1).mean((1, 2)).double().cpu().numpy()
    return E


def frobenius(S) -> np.ndarray:
    """mean_h ||S_d(l,h)||_F^2: [D, 9]."""
    return (S * S).sum((-1, -2)).mean(-1).double().cpu().numpy()


def score_s(E_q: np.ndarray, E_bg: np.ndarray) -> np.ndarray:
    """s = E - background mean, per document and layer; ``E_q`` [Nq, D, 9] -> [Nq, D, 9]."""
    return E_q - E_bg.mean(0, keepdims=True)


def with_layer_mean(s: np.ndarray) -> np.ndarray:
    """[Nq, D, 9] -> [Nq, D, 10]: append mean across layers as the last column."""
    return np.concatenate([s, s.mean(-1, keepdims=True)], axis=-1)


def load_model():
    from transformers import AutoTokenizer

    import cr
    from cr.model.backbone import Backbone

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.from_copy(
        str(cr.paths.truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device="cuda", attn_impl="sdpa"
    )
    return bb, tok


def background_questions() -> list[dict]:
    """100 background training questions (fixed seed), outside the 300 pairs."""
    f = OUT / "background.json"
    if not f.is_file() and (OUT / "sfondo.json").is_file():
        f = OUT / "sfondo.json"
    if f.is_file():
        return json.loads(f.read_text("utf-8"))
    excl = {json.loads(r)["qid"] for r in PAIRS.read_text("utf-8").splitlines() if r.strip()}
    valid = set()
    for r in map(json.loads, (ROOT / "data/synth-v2/train-v2-valide.jsonl").read_text("utf-8").splitlines()):
        if r.get("valida") is True:
            valid.add(r["qid"])
    pool = {}
    for name in ("train-p4t-luna-full-puntuale", "train-p4t-luna-full-tabella"):
        p = ROOT / f"data/synth-v2/{name}/{name}.jsonl"
        for r in map(json.loads, p.read_text("utf-8").splitlines()):
            if r["qid"] in valid and r["qid"] not in excl:
                pool[r["qid"]] = {
                    "qid": r["qid"],
                    "doc_id": r["doc_id"],
                    "question": r["question"],
                    "lang": r.get("lang") or r["lingua"],
                }
    chosen = random.Random(BG_SEED).sample(sorted(pool), N_BG)
    out = [pool[q] for q in chosen]
    (OUT / "background.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    return out


def train_doc_pool() -> list[str]:
    """The 344 training documents with valid questions (routing pool for the pairs)."""
    ids = set()
    for r in map(json.loads, (ROOT / "data/synth-v2/train-v2-valide.jsonl").read_text("utf-8").splitlines()):
        if r.get("valida") is True:
            ids.add(r["doc_id"])
    return sorted(ids)


def gold_token_pos(hid_dir: Path, doc_id: str, c0: int) -> int:
    from cr.train import hidden as H

    off = H.read_offsets(hid_dir, doc_id)
    return int(np.searchsorted(off[:, 1], c0, side="right"))


# ------------------------------------------------------------------ shared analysis


def analyze(s10, sN10, bm, gold, cluster, title):
    """Per-layer metrics (10 columns) and fusions. ``s10`` [N, D, 10], ``bm`` [N, D], ``gold`` [N]."""
    n = len(gold)
    r = {"title": title, "n": int(n)}
    cred = lambda p, k: topk_credit(p, gold, k)
    r["bm25"] = {k: cluster_bootstrap(cred(bm, k), cluster) for k in (1, 3)}
    r["state"], r["state_norm"], r["fusion"], r["fusion_norm"] = {}, {}, {}, {}
    for j, name in enumerate(LAYER_NAMES):
        for key, M in (("state", s10), ("state_norm", sN10)):
            r[key][name] = {k: cluster_bootstrap(cred(M[:, :, j], k), cluster) for k in (1, 3)}
        for key, M in (("fusion", s10), ("fusion_norm", sN10)):
            f = rrf_doc(bm, M[:, :, j])
            r[key][name] = {k: cluster_bootstrap(cred(f, k), cluster) for k in (1, 3)}
    return r


def by_tertile(scores_by_sys: dict[str, np.ndarray], gold, cluster, rel_pos, covered):
    """top-1 by gold relative-position tertile and by whether gold is covered by state."""
    out = {}
    ter = tertile(rel_pos)
    for name, p in scores_by_sys.items():
        c1 = topk_credit(p, gold, 1)
        d = {}
        for t in range(3):
            m = ter == t
            d[f"tertile{t + 1}"] = {"n": int(m.sum()), "top1": cluster_bootstrap(c1[m], cluster[m]) if m.sum() else None}
        for nm, m in (("gold_covered", covered), ("gold_uncovered", ~covered)):
            d[nm] = {"n": int(m.sum()), "top1": cluster_bootstrap(c1[m], cluster[m]) if m.sum() >= 2 else None}
        out[name] = d
    return out


def paired_diffs(bm, st, fus, gold, cluster, rel_pos):
    """Paired differences (clustered by document): fusion-BM25 and state-BM25, top-1/top-3 and tertiles 1/3."""
    dif = {}
    for k in (1, 3):
        b = topk_credit(bm, gold, k)
        dif[f"fusion-bm25 top{k}"] = cluster_bootstrap(topk_credit(fus, gold, k) - b, cluster, seed=1)
        dif[f"state-bm25 top{k}"] = cluster_bootstrap(topk_credit(st, gold, k) - b, cluster, seed=2)
    b = topk_credit(bm, gold, 1)
    for name, m in (("tertile3", tertile(rel_pos) == 2), ("tertile1", tertile(rel_pos) == 0)):
        dif[f"fusion-bm25 top1 {name}"] = cluster_bootstrap((topk_credit(fus, gold, 1) - b)[m], cluster[m], seed=3)
        dif[f"state-bm25 top1 {name}"] = cluster_bootstrap((topk_credit(st, gold, 1) - b)[m], cluster[m], seed=4)
    return dif


def print_summary(r):
    print(f"\n== {r['title']} (n={r['n']}) ==  top-1 / top-3 with 95% CI (doc cluster)")
    print(f"  Document BM25            top-1 {fmt(r['bm25'][1])}   top-3 {fmt(r['bm25'][3])}")
    for key, label in (
        ("state", "state"),
        ("fusion", "RRF 1:1 BM25+state"),
        ("state_norm", "[non-primary] state/||S||^2"),
        ("fusion_norm", "[non-primary] RRF with state/||S||^2"),
    ):
        for name in LAYER_NAMES:
            v = r[key][name]
            print(f"  {label:36s} {name:6s} top-1 {fmt(v[1])}   top-3 {fmt(v[3])}")


# ------------------------------------------------------------------ train phase


def train_phase():
    import torch

    from cr.train import data as D

    t_start = time.perf_counter()
    sha = hashlib.sha256(PAIRS.read_bytes()).hexdigest()
    if sha != PAIRS_SHA256:
        raise SystemExit(f"coppie.jsonl modified: {sha}")
    rows = [json.loads(r) for r in PAIRS.read_text("utf-8").splitlines() if r.strip()]
    pool = train_doc_pool()
    assert len(pool) == 344, len(pool)
    assert all(r["doc_id"] in set(pool) for r in rows), "gold doc outside 344-doc pool"
    print(f"pairs {len(rows)} (SHA ok), routing pool {len(pool)} docs", flush=True)
    man = json.loads((HIDDEN_TRAIN / "manifest.json").read_text("utf-8"))
    all_docs = sorted(man.get("documents") or man["documenti"])
    assert set(pool) <= set(all_docs)
    # States on GPU for all 348 docs (negative pairs may sample outside the 344 pool)
    S, infos = load_states(all_docs)
    col = {d: i for i, d in enumerate(all_docs)}
    colpool = np.array([col[d] for d in pool])
    bg = background_questions()
    print(f"background: {len(bg)} questions over {len({x['doc_id'] for x in bg})} docs", flush=True)

    bb, tok = load_model()
    qs = encode_queries(bb, tok, [r.get("question") or r["domanda"] for r in rows] + [x["question"] for x in bg])
    E = energies(qs, S)  # [400, 348, 9]
    Eq, Ebg = E[: len(rows)], E[len(rows) :]
    fro = frobenius(S)  # [348, 9]
    s = score_s(Eq, Ebg)
    sN = score_s(Eq / fro[None], Ebg / fro[None])
    s10, sN10 = with_layer_mean(s), with_layer_mean(sN)

    # Pairs: gold vs negative document
    i_gold = np.array([col[r["doc_id"]] for r in rows])
    i_neg = np.array([col[r["neg_altro_doc"]["doc"]] for r in rows])
    cluster = np.array([stable_hash(r["doc_id"]) for r in rows])
    idx = np.arange(len(rows))
    pairwise = {}
    for key, M in (("state", s10), ("state_norm", sN10)):
        pairwise[key] = {}
        for j, name in enumerate(LAYER_NAMES):
            v = (M[idx, i_gold, j] > M[idx, i_neg, j]).astype(float) + 0.5 * (M[idx, i_gold, j] == M[idx, i_neg, j])
            pairwise[key][name] = cluster_bootstrap(v, cluster)
    # Routing over the 344 docs
    gold_p = np.array([pool.index(r["doc_id"]) for r in rows])
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    bm = np.stack([bmdoc.scores(r.get("question") or r["domanda"])[[bmdoc.pos[d] for d in pool]] for r in rows])
    s10p, sN10p = s10[:, colpool], sN10[:, colpool]
    res = analyze(s10p, sN10p, bm, gold_p, cluster, "train: routing over 344 documents")
    res["pairwise_accuracy_gold_vs_other_doc"] = pairwise

    # Layer choice: highest routing top-1 on training pairs; tie -> mean across layers (LOCKED RULE)
    top1 = np.array([topk_credit(s10p[:, :, j], gold_p, 1).sum() for j in range(len(LAYERS))])
    mx = top1.max()
    best = [i for i in range(len(LAYERS)) if abs(top1[i] - mx) < 1e-9]
    if len(best) == 1:
        chosen, reason = f"L{LAYERS[best[0]]}", "layer with highest routing top-1 on training pairs"
    else:
        chosen, reason = "mean", f"tie among {[f'L{LAYERS[i]}' for i in best]}: mean across layers"
    choice = {
        "chosen": chosen,
        "reason": reason,
        "rule": "layer with highest routing top-1 on training pairs; ties select layer mean",
        "top1_routing_train_per_layer": {f"L{LAYERS[i]}": round(float(top1[i]) / len(rows), 4) for i in range(len(LAYERS))},
        "top1_routing_train_layer_mean": round(float(topk_credit(s10p[:, :, 9], gold_p, 1).mean()), 4),
        "sha256_pairs": sha,
        "n_pairs": len(rows),
        "pool": len(pool),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "layer_choice.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1), "utf-8")
    print("CHOICE:", json.dumps(choice, ensure_ascii=False), flush=True)

    # Tertiles and coverage (gold position); for chosen layer and BM25/fusion
    rel_pos, covered, long_docs = [], [], []
    for r, inf in zip(rows, [infos[col[r["doc_id"]]] for r in rows], strict=True):
        text = D.read_text(r["doc_id"])
        c0 = (r.get("gold_span") or r["span_oro"])[0]
        rel_pos.append(c0 / max(1, len(text)))
        start_tok = inf.get("start", inf.get("inizio", 0))
        covered.append(gold_token_pos(HIDDEN_TRAIN, r["doc_id"], c0) >= start_tok)
        long_docs.append(start_tok > 0)
    rel_pos, covered, long_docs = np.array(rel_pos), np.array(covered), np.array(long_docs)
    j = 9 if chosen in ("mean", "media") else LAYERS.index(int(chosen[1:]))
    scores_by_sys = {"bm25": bm, f"state[{chosen}]": s10p[:, :, j], f"fusion[{chosen}]": rrf_doc(bm, s10p[:, :, j])}
    res["tertiles"] = by_tertile(scores_by_sys, gold_p, cluster, rel_pos, covered)
    res["docs_over_limit"] = {
        "n_pairs_with_doc_over_262144": int(long_docs.sum()),
        "n_pairs_with_uncovered_gold": int((~covered).sum()),
    }
    res["by_length"] = by_tertile(
        {k: v for k, v in scores_by_sys.items()}, gold_p, cluster, np.where(long_docs, 0.9, 0.1), covered
    )
    res["paired_diffs"] = paired_diffs(bm, scores_by_sys[f"state[{chosen}]"], scores_by_sys[f"fusion[{chosen}]"], gold_p, cluster, rel_pos)
    res["choice"] = choice
    res["seconds"] = round(time.perf_counter() - t_start, 1)
    (OUT / "results_train.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    np.savez_compressed(
        OUT / "train_energies.npz", E=E, frob=fro, doc_ids=np.array(all_docs), pool=np.array(pool),
        qid=np.array([r["qid"] for r in rows]), qid_bg=np.array([x["qid"] for x in bg]), layers=np.array(LAYERS),
    )
    print_summary(res)
    print("\npairwise accuracy (gold vs neg_altro_doc):")
    for key in ("state", "state_norm"):
        print("  ", key, {n: fmt(v) for n, v in pairwise[key].items()})
    print("tertiles:", json.dumps(res["tertiles"], default=float)[:3000])
    print("paired diffs (train):", {k: fmt(v) for k, v in res["paired_diffs"].items()})
    print("over limit:", res["docs_over_limit"])
    print(f"time {res['seconds']}s, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


# ------------------------------------------------------------------ dev1 phase


def dev1_phase():
    from cr.train import data as D
    from oracle_pool import valid_large

    t_start = time.perf_counter()
    sc_path = OUT / "layer_choice.json"
    if not sc_path.is_file() and (OUT / "scelta_layer.json").is_file():
        sc_path = OUT / "scelta_layer.json"
    if not sc_path.is_file():
        raise SystemExit("layer_choice.json missing: run --phase train first")
    if (OUT / "results_dev1.json").is_file() or (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 is single-shot: results file already exists")
    choice = json.loads(sc_path.read_text("utf-8"))
    chosen = choice.get("chosen") or choice["scelto"]
    print("locked configuration:", json.dumps(choice, ensure_ascii=False), flush=True)
    allowed = valid_large(
        ROOT / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl", ROOT / "data/synth-v2/basi.json", "dev"
    )
    questions = [
        r for r in map(json.loads, (ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl").read_text("utf-8").splitlines())
        if r["qid"] in allowed
    ]
    assert len(questions) == 499, len(questions)
    man = json.loads((HIDDEN_DEV / "manifest.json").read_text("utf-8"))
    docs = sorted(man.get("documents") or man["documenti"])
    col = {d: i for i, d in enumerate(docs)}
    S, infos = load_states(docs)
    bg = background_questions()
    bb, tok = load_model()
    qs = encode_queries(bb, tok, [r["question"] for r in questions] + [x["question"] for x in bg])
    E = energies(qs, S)
    Eq, Ebg = E[: len(questions)], E[len(questions) :]
    fro = frobenius(S)
    s10 = with_layer_mean(score_s(Eq, Ebg))
    sN10 = with_layer_mean(score_s(Eq / fro[None], Ebg / fro[None]))
    gold = np.array([col[r["doc_id"]] for r in questions])
    cluster = np.array([stable_hash(r["doc_id"]) for r in questions])
    bmdoc = DocBM25(ROOT / "data" / "extracted")
    cols_bm = [bmdoc.pos[d] for d in docs]
    bm_raw = np.stack([bmdoc.scores(r["question"]) for r in questions])  # [499, 488]
    bm = bm_raw[:, cols_bm]
    res = analyze(s10, sN10, bm, gold, cluster, "dev1: routing over 51 documents (499 valid)")

    rel_pos, covered, long_docs = [], [], []
    for r in questions:
        text = D.read_text(r["doc_id"])
        c0 = r["answer_char_spans"][0][0]
        rel_pos.append(c0 / max(1, len(text)))
        inf = infos[col[r["doc_id"]]]
        start_tok = inf.get("start", inf.get("inizio", 0))
        covered.append(gold_token_pos(HIDDEN_DEV, r["doc_id"], c0) >= start_tok)
        long_docs.append(start_tok > 0)
    rel_pos, covered, long_docs = np.array(rel_pos), np.array(covered), np.array(long_docs)
    j = 9 if chosen in ("mean", "media") else LAYERS.index(int(chosen[1:]))
    st = s10[:, :, j]
    fus = rrf_doc(bm, st)
    scores_by_sys = {"bm25": bm, f"state[{chosen}]": st, f"fusion[{chosen}]": fus}
    res["tertiles"] = by_tertile(scores_by_sys, gold, cluster, rel_pos, covered)
    res["by_length"] = by_tertile(scores_by_sys, gold, cluster, np.where(long_docs, 0.9, 0.1), covered)
    res["docs_over_limit"] = {
        "n_dev_docs_over_262144": int(sum(1 for i in infos if i.get("start", i.get("inizio", 0)) > 0)),
        "n_questions_with_doc_over": int(long_docs.sum()),
        "n_questions_with_uncovered_gold": int((~covered).sum()),
    }
    dif = paired_diffs(bm, st, fus, gold, cluster, rel_pos)
    res["paired_diffs"] = dif
    # BM25 check: 51-doc pool vs 488-doc corpus
    res["bm25_top1_pool_488"] = float(
        topk_credit(bm_raw, np.array([bmdoc.pos[docs[i]] for i in gold]), 1).mean()
    )
    res["choice"] = choice
    res["seconds"] = round(time.perf_counter() - t_start, 1)
    (OUT / "results_dev1.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_watched.json").write_text(
        json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "layer_choice_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1),
        "utf-8",
    )

    lsm = lambda M: np.stack([log_softmax_prior(r) for r in M])
    np.savez_compressed(
        OUT / "dev1_doc_scores.npz",
        qid=np.array([r["qid"] for r in questions]),
        doc_ids=np.array(docs),
        doc_gold=np.array([docs[i] for i in gold]),
        state_lsm=lsm(st),
        bm25_lsm_prod=np.stack([log_softmax_prior(r)[cols_bm] for r in bm_raw]),
        bm25_lsm_pool=lsm(bm),
        state_s_chosen=st,
        state_s_per_layer=s10[:, :, :9],
        chosen_layer=np.array(chosen),
        layers=np.array(LAYERS),
        note=np.array(
            "state_lsm = log_softmax_prior(s) (s/std over 51 docs, then log-softmax: matches production prior); "
            "bm25_lsm_prod = log_softmax_prior over 488 extracted docs, sliced to the 51 dev cols (as in final_system); "
            "bm25_lsm_pool = log_softmax_prior restricted to the 51 dev docs; state_s_per_layer = raw s for the 9 layers"
        ),
    )
    print_summary(res)
    print("\ntertiles:", json.dumps(res["tertiles"], default=float))
    print("\npaired diffs:", {k: fmt(v) for k, v in dif.items()})
    print("over limit:", res["docs_over_limit"], "| BM25 top-1 on 488 pool:", round(res["bm25_top1_pool_488"], 4))
    print(f"time {res['seconds']}s")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("train", "dev1"), required=True)
    a = p.parse_args(argv)
    print("process priority (observed):", _process_priority(), flush=True)
    from probe3_states import gpu_guard

    gpu_guard("probe3_eval")
    OUT.mkdir(parents=True, exist_ok=True)
    {"train": train_phase, "dev1": dev1_phase}[a.phase]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
