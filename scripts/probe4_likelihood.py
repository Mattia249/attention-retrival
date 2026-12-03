"""Probe 4: causal likelihood of the question given the passage (PREREG probes §3.4, addendum §8; teacher/diagnostic).

Definitions FROZEN in ``runs/2026-11-28-sonda4/costanti_congelate.json`` before any numbers (``--phase freeze``):

* ``L(W,q) = |q|^-1 sum_t log p(q_t | W, sep, q_<t)``, frozen 24-layer Qwen3.5-0.8B model (tied head), bf16,
  teacher forcing, one forward pass per (window, question), no answer or generation. ``W`` = the 96 window
  tokens (document IDs); ``sep + " " + q`` is tokenized as ONE string and question tokens are those ending
  past ``len(sep) + 1`` chars (BPE may merge the space with the first word). Logits are computed only at
  question positions (fp32, chunked). Right-padded batching (safe: causal model, read positions precede padding).
* Separators (3, per language): ``query`` ("\\n\\nQuery:"), ``domanda`` ("\\n\\nDomanda sul testo precedente:" /
  "\\n\\nQuestion about the text above:"), ``chiede`` ("\\n\\nUna domanda a cui il testo precedente risponde:" /
  "\\n\\nA question answered by the text above:"). Selected on train ONLY: max pairwise accuracy on confoundable
  negatives (``neg_bm25`` + ``neg_head``, excluding windows overlapping the positive); ties -> first listed.
* Pairwise accuracy: positive has higher L than negative (ties 0.5), per negative type, with and without windows
  overlapping the positive (15 neg_bm25, 4 neg_head, 1 neg_casuale), and separately for low lexical overlap
  (``lexical_overlap <= 0.25`` between question and positive window: 39% of pairs).
* STOP RULE: accuracy <= 50% (point estimate) on confoundable negatives (as above) for the chosen config.
  Lower 95% CI bound (doc-cluster bootstrap) is reported. ``neg_casuale`` and ``neg_altro_doc`` are easy controls.
* Cost: p50/p95 over 30 questions (after warmup, with ``synchronize``) for a 128-candidate forward (96-token views)
  + question; tokens/s; compared against 30 ms (reranking, qrhead PREREG §0), 50 ms (stage 1 at 1M, docs/05), and
  600 ms (end-to-end). Exceeding the budgets implies "teacher-only" usage.
* dev1 (only if train passes): one-shot, locked config, same protocol and criterion G as probe 6
  (``probe6_dev1``): score is ``L`` over 96-token views; document prior applied as for MaxSim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from probe6_common import (  # noqa: I001
    LOW_OVERLAP_THRESHOLD,
    NEGATIVES,
    ROOT,
    Documents,
    Log,
    cluster_bootstrap,
    fmt,
    gpu_guard,
    load_lm,
    load_pairs,
    overlaps,
    pair_acc,
    pair_window_ids,
    read_priority,
    tied,
    verify_sha,
)

OUT = ROOT / "runs/2026-11-28-sonda4"
SEPARATORS = {
    "query": {"it": "\n\nQuery:", "en": "\n\nQuery:"},
    "domanda": {"it": "\n\nDomanda sul testo precedente:", "en": "\n\nQuestion about the text above:"},
    "chiede": {"it": "\n\nUna domanda a cui il testo precedente risponde:", "en": "\n\nA question answered by the text above:"},
}
CONFOUNDABLE = ("neg_bm25", "neg_head")
BATCH = 128
N_LATENCY = 30
BUDGET_MS = {"riordino_k128_ms": 30.0, "stadio1_1M_ms": 50.0, "end_to_end_ms": 600.0, "prefill_token_s_minimo": 8000}

CONSTANTS = {
    "versione": "sonda4-v1",
    "congelato_il": None,
    "formula": "L(W,q) = media_t log p(q_t | W, sep, q_<t); W = 96 token; teacher forcing; nessuna risposta",
    "separatori": SEPARATORS,
    "tokenizzazione": "sep+' '+q in una stringa; token della domanda = quelli con fine > len(sep)+1 caratteri",
    "regola_scelta": "max accuratezza su neg_bm25+neg_head escluse le sovrapposte; parita' -> primo elencato",
    "pareggi": 0.5,
    "arresto": "accuratezza puntuale <= 0,5 sui negativi confondibili (escluse le sovrapposte) della configurazione scelta; "
    "si riporta il limite inferiore IC95 (bootstrap per documento)",
    "bassa_sovrapposizione": LOW_OVERLAP_THRESHOLD,
    "latenza": {"n_domande": N_LATENCY, "candidati": 128, "viste_token": 96, "budget": BUDGET_MS},
    "dev1": {
        "k": 128,
        "lambda_prior": 0.5,
        "varianti": ["nuovo", "RRF(prod,nuovo)", "S2", "RRF(S2,nuovo)"],
        "criterio_G": "primario RRF(S2,nuovo): >= +1 punto di recall@2K vs S2, limite inferiore IC95 appaiato per documento > 0, "
        "Delta puntuale >= 0 vs produzione; descrittivi RRF(prod,nuovo) vs S2 e nuovo da solo",
        "checkpoint": "primario vecchio; controllo caldo; 499 valide",
    },
    "lettura_costo": "se supera i budget: solo docente (distillazione), non servizio",
}


# ---------------------------------------------------------------------------------------- scoring


def sep_question_ids(tok, sep: str, q: str) -> tuple[list[int], int]:
    """Token IDs of ``sep + ' ' + q`` and index of the first question token (``n_sep``)."""
    q = q.strip()
    text = sep + " " + q
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    ends = [e for _, e in enc["offset_mapping"]]
    n_sep = next(i for i, e in enumerate(ends) if e > len(sep) + 1)
    assert 0 < n_sep < len(ids)
    return ids, n_sep


class LikelihoodScorer:
    """Compute ``L(W,q)`` over batches of windows sharing the same question."""

    def __init__(self, m):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True  # exact bf16 products, fp32 accumulation
        self.m, self.torch = m, torch
        self.E = m.lm_head.weight.float()

    def scores(self, windows: list[np.ndarray], q_ids: list[int], n_sep: int, row_block: int = 1024) -> np.ndarray:
        torch = self.torch
        nq = len(q_ids) - n_sep
        lens = [len(w) + len(q_ids) for w in windows]
        T = max(lens)
        x = torch.zeros((len(windows), T), dtype=torch.long)
        for i, w in enumerate(windows):
            x[i, : lens[i]] = torch.from_numpy(np.concatenate([w.astype(np.int64), np.asarray(q_ids, dtype=np.int64)]))
        x = x.to("cuda")
        with torch.no_grad():
            h = self.m.model(input_ids=x, use_cache=False).last_hidden_state  # [B, T, 1024], post final norm
            b_idx, t_idx, tgt = [], [], []
            for i, w in enumerate(windows):
                s = len(w) + n_sep
                for p in range(s, lens[i]):
                    b_idx.append(i)
                    t_idx.append(p - 1)
                    tgt.append(int(x[i, p]))
            b_idx = torch.tensor(b_idx, device="cuda")
            t_idx = torch.tensor(t_idx, device="cuda")
            tgt = torch.tensor(tgt, device="cuda")
            hs = h[b_idx, t_idx].float()
            lp = torch.empty(len(tgt), device="cuda")
            for a in range(0, len(tgt), row_block):
                lg = hs[a : a + row_block] @ self.E.T
                lp[a : a + row_block] = lg.gather(1, tgt[a : a + row_block, None])[:, 0] - torch.logsumexp(lg, dim=1)
            total = torch.zeros(len(windows), device="cuda").index_add_(0, b_idx, lp)
        return (total / nq).cpu().numpy()


def score_batches(scorer: LikelihoodScorer, windows, q_ids, n_sep, batch: int = BATCH) -> np.ndarray:
    return np.concatenate([scorer.scores(windows[a : a + batch], q_ids, n_sep) for a in range(0, len(windows), batch)])


def model_checks(scorer: LikelihoodScorer, tok, docs: Documents, rows, meta, log) -> dict:
    """Verify (1) tied weights; (2) full ``m(...).logits`` matches chunked log-probs; (3) batched == unbatched."""
    import torch

    assert tied(scorer.m)
    r = rows[0]
    w = pair_window_ids(docs, meta, r.get("positive") or r["positivo"])
    wn = pair_window_ids(docs, meta, r["neg_head"])
    q_text = r.get("question") or r["domanda"]
    lang = r.get("lang") or r["lingua"]
    q_ids, n_sep = sep_question_ids(tok, SEPARATORS["query"][lang], q_text)
    # (2) full-model reference
    x = torch.tensor([np.concatenate([w.astype(np.int64), np.asarray(q_ids)])], device="cuda")
    with torch.no_grad():
        lg = scorer.m(input_ids=x, use_cache=False).logits[0].float()
    lp = torch.log_softmax(lg, -1)
    s = len(w) + n_sep
    ref = float(np.mean([float(lp[p - 1, int(x[0, p])]) for p in range(s, x.shape[1])]))
    mine1 = float(scorer.scores([w], q_ids, n_sep)[0])
    # (3) 5-window padded batch (shortened windows included) vs single-window calls
    win = [w, wn, pair_window_ids(docs, meta, r["neg_casuale"]), w[:70], wn[:40]]
    b = scorer.scores(win, q_ids, n_sep)
    singles = np.array([scorer.scores([f], q_ids, n_sep)[0] for f in win])
    out = {
        "tied": True,
        "model_ref": ref,
        "mine": mine1,
        "ref_diff": abs(ref - mine1),
        "max_batch_vs_single_diff": float(np.abs(b - singles).max()),
    }
    log("model check:", json.dumps(out))
    assert out["ref_diff"] < 0.02 and out["max_batch_vs_single_diff"] < 0.03, out
    return out


# ---------------------------------------------------------------------------------------- phases


def freeze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "costanti_congelate.json"
    if f.is_file():
        raise SystemExit("costanti_congelate.json already exists")
    c = dict(CONSTANTS)
    c["congelato_il"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    c["sha256_coppie"] = verify_sha()
    f.write_text(json.dumps(c, ensure_ascii=False, indent=1), "utf-8")
    print("wrote", f)


def verify_frozen() -> dict:
    f = OUT / "costanti_congelate.json"
    if not f.is_file():
        raise SystemExit("costanti_congelate.json missing: run --phase freeze first")
    c = json.loads(f.read_text("utf-8"))
    for k, v in CONSTANTS.items():
        if k != "congelato_il" and json.loads(json.dumps(v, ensure_ascii=False)) != c[k]:
            raise SystemExit(f"constant '{k}' differs from frozen value")
    return c


def train_phase() -> None:
    log = Log(OUT / "log_train.txt")
    verify_frozen()
    log("constants verified; process priority (observed):", read_priority())
    gpu_guard("probe4_likelihood")
    rows, meta = load_pairs()
    log(f"pairs {len(rows)} (SHA ok)")
    m, tok = load_lm()
    scorer = LikelihoodScorer(m)
    docs = Documents(tok)
    ctl = model_checks(scorer, tok, docs, rows, meta, log)
    pos_of = lambda r: r.get("positive") or r["positivo"]
    ov = {n: np.array([overlaps(r[n], pos_of(r)) if n != "neg_altro_doc" else False for r in rows]) for n in NEGATIVES}
    nulls = {n: np.array([r[n] is None for r in rows]) for n in NEGATIVES}
    log("overlaps:", {n: int(v.sum()) for n, v in ov.items()}, "| nulls:", {n: int(v.sum()) for n, v in nulls.items()})
    cluster = np.array([r["doc_id"] for r in rows])
    # Materialize windows
    win = []
    for r in rows:
        d = {"pos": pair_window_ids(docs, meta, pos_of(r))}
        for n in NEGATIVES:
            d[n] = None if r[n] is None else pair_window_ids(docs, meta, r[n])
        win.append(d)

    acc = {}
    all_scores = {}
    t0 = time.perf_counter()
    for sn in SEPARATORS:
        a = {n: np.full(len(rows), np.nan) for n in NEGATIVES}
        sc = np.full((len(rows), 5), np.nan)
        for qi, r in enumerate(rows):
            lang = r.get("lang") or r["lingua"]
            q_text = r.get("question") or r["domanda"]
            q_ids, n_sep = sep_question_ids(tok, SEPARATORS[sn][lang], q_text)
            names = ["pos"] + [n for n in NEGATIVES if win[qi][n] is not None]
            s = score_batches(scorer, [win[qi][n] for n in names], q_ids, n_sep)
            d = dict(zip(names, s, strict=True))
            sc[qi, 0] = d["pos"]
            for j, n in enumerate(NEGATIVES):
                if n in d:
                    a[n][qi] = float(pair_acc(d["pos"], d[n]))
                    sc[qi, 1 + j] = d[n]
        acc[sn] = a
        all_scores[sn] = sc
        log(f"separator {sn} done ({time.perf_counter() - t0:.0f}s)")

    def ok(n, exclude):
        mk = ~nulls[n]
        if exclude:
            mk = mk & ~ov[n]
        return mk

    def pool(a, kinds, exclude=True, extra=None):
        vs, cs = [], []
        for n in kinds:
            mk = ok(n, exclude and n != "neg_altro_doc")
            if extra is not None:
                mk = mk & extra
            vs.append(a[n][mk])
            cs.append(cluster[mk])
        return np.concatenate(vs), np.concatenate(cs)

    tab = {sn: float(pool(acc[sn], CONFOUNDABLE)[0].mean()) for sn in SEPARATORS}
    chosen = max(tab, key=lambda k: (round(tab[k], 12), -list(tab).index(k)))
    choice = {
        "chosen": chosen,
        "rule": CONSTANTS["regola_scelta"],
        "confoundable_acc_per_separator": {k: round(v, 4) for k, v in tab.items()},
        "sha256_pairs": verify_sha(),
        "n_pairs": len(rows),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "scelta_sonda4.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1), "utf-8")
    log("CHOICE:", json.dumps(choice, ensure_ascii=False))

    ov_scores = np.array([r.get("lexical_overlap", r.get("sovrapposizione_lessicale")) for r in rows])
    low_ov = ov_scores <= LOW_OVERLAP_THRESHOLD
    subsets = {
        "all": np.ones(len(rows), bool),
        "low_overlap": low_ov,
        "high_overlap": ~low_ov,
        "it": np.array([(r.get("lang") or r["lingua"]) == "it" for r in rows]),
        "en": np.array([(r.get("lang") or r["lingua"]) == "en" for r in rows]),
        "puntuale": np.array([(r.get("type") or r["tipo"]) == "puntuale" for r in rows]),
        "tabella": np.array([(r.get("type") or r["tipo"]) == "tabella" for r in rows]),
    }
    out = {"model_check": ctl, "choice": choice, "separators": {}, "chosen_separator_details": {}}
    for sn in SEPARATORS:
        b = {}
        for kind in NEGATIVES + ("confoundable",):
            kinds = CONFOUNDABLE if kind == "confoundable" else (kind,)
            for excl in (False, True):
                if kind == "neg_altro_doc" and excl:
                    continue
                v, c = pool(acc[sn], kinds, excl)
                b[f"{kind}|{'no_overlap' if excl else 'all'}"] = {"n": int(len(v)), "acc": cluster_bootstrap(v, c)}
        out["separators"][sn] = b
    for name, extra in subsets.items():
        d = {}
        for kind in NEGATIVES + ("confoundable",):
            kinds = CONFOUNDABLE if kind == "confoundable" else (kind,)
            v, c = pool(acc[chosen], kinds, True, extra)
            d[kind] = {"n": int(len(v)), "acc": cluster_bootstrap(v, c)}
        out["chosen_separator_details"][name] = d
    # Descriptive score averages
    sc = all_scores[chosen]
    out["L_mean"] = {"positive": float(np.nanmean(sc[:, 0])), **{n: float(np.nanmean(sc[:, 1 + j])) for j, n in enumerate(NEGATIVES)}}
    b = out["separators"][chosen]["confoundable|no_overlap"]["acc"]
    out["stop"] = {
        "rule": CONSTANTS["arresto"],
        "accuracy": b,
        "stop_triggered": bool(b[0] <= 0.5),
        "lower_bound_gt_50": bool(b[1] > 0.5),
    }
    # Latency
    out["latency"] = latency(scorer, tok, docs, rows, meta, win, chosen, log)
    out["sha256_pairs"] = verify_sha()
    out["process_priority"] = read_priority()
    np.savez_compressed(OUT / "train_scores.npz", **{f"L_{k}": v for k, v in all_scores.items()}, qid=np.array([r["qid"] for r in rows]))
    (OUT / "train_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    print_train(out, log)


def latency(scorer: LikelihoodScorer, tok, docs, rows, meta, win, chosen: str, log, n: int = N_LATENCY) -> dict:
    """Real cost: forward of 128 candidates (96-token views) + question, p50/p95 over ``n`` questions (post-warmup)."""
    import torch

    pool_w = [f for d in win for f in d.values() if f is not None]
    ms, tokens = [], 0
    for i, r in enumerate(rows[: n + 3]):
        lang = r.get("lang") or r["lingua"]
        q_text = r.get("question") or r["domanda"]
        q_ids, n_sep = sep_question_ids(tok, SEPARATORS[chosen][lang], q_text)
        cand = [pool_w[(i * 7 + j) % len(pool_w)] for j in range(128)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scorer.scores(cand, q_ids, n_sep)  # single batch of 128
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= 3:
            ms.append(1e3 * dt)
            tokens = 128 * (96 + len(q_ids))
    ms_a = np.array(ms)
    p50, p95 = float(np.percentile(ms_a, 50)), float(np.percentile(ms_a, 95))
    res = {
        "n_questions": len(ms),
        "candidates": 128,
        "tokens_per_question": tokens,
        "ms_p50": round(p50, 1),
        "ms_p95": round(p95, 1),
        "tokens_per_s_p50": round(tokens / (p50 / 1e3)),
        "exceeds_rerank_30ms": bool(p50 > BUDGET_MS["riordino_k128_ms"]),
        "exceeds_end_to_end_600ms_alone": bool(p95 > BUDGET_MS["end_to_end_ms"]),
        "below_8k_tokens_s": bool(tokens / (p50 / 1e3) < BUDGET_MS["prefill_token_s_minimo"]),
        "note": "full 24-layer forward (torch fallback for DeltaNet: fla/causal_conv1d not installed) over 128 sequences "
        "[96-token window + sep + question], single batch, free GPU; excludes candidate generation (~45 ms at 1M, docs/14 §4)",
    }
    res["cost_verdict"] = "teacher-only" if (res["exceeds_rerank_30ms"] or res["exceeds_end_to_end_600ms_alone"]) else "servable as stage 2"
    log("LATENCY:", json.dumps(res, ensure_ascii=False))
    return res


def print_train(out: dict, log: Log) -> None:
    log("\n=== PROBE 4, train: pairwise accuracy (higher L for positive), 95% doc CI ===")
    for sn, b in out["separators"].items():
        for key, v in b.items():
            log(f"{sn:8s} {key:36s} n={v['n']:4d} acc {fmt(v['acc'])}")
    log("\nchosen separator details (excluding overlaps):")
    for name, d in out["chosen_separator_details"].items():
        log(f"{name:24s} " + " | ".join(f"{t.replace('neg_', '')} {fmt(v['acc'])} (n={v['n']})" for t, v in d.items()))
    log("L mean:", json.dumps(out["L_mean"]))
    log("CHOICE:", out["choice"]["chosen"])
    log("STOP:", json.dumps(out["stop"], ensure_ascii=False, default=float))


def dev1_phase() -> None:
    import probe6_dev1 as DV

    verify_frozen()
    sc_path = OUT / "scelta_sonda4.json"
    rt = OUT / "train_results.json"
    if not rt.is_file():
        rt = OUT / "risultati_train.json"
    if not sc_path.is_file() or not rt.is_file():
        raise SystemExit("scelta_sonda4.json / train results missing: run --phase train first")
    rt_obj = json.loads(rt.read_text("utf-8"))
    stop_info = rt_obj.get("stop") or rt_obj["arresto"]
    if stop_info.get("stop_triggered", stop_info.get("arresto_scattato")):
        raise SystemExit("stop triggered on train: dev1 will not run")
    if (OUT / "dev1_results.json").is_file() or (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 is single-shot: results file already exists")
    choice = json.loads(sc_path.read_text("utf-8"))
    sn = choice.get("chosen") or choice["scelto"]
    log = Log(OUT / "log_dev1.txt")
    log("locked configuration:", json.dumps(choice, ensure_ascii=False), "| priority:", read_priority())
    gpu_guard("probe4_likelihood")
    m, tok = load_lm()
    scorer = LikelihoodScorer(m)
    t_start = time.perf_counter()

    def score_fn(qid, q, lang, ids_list):
        q_ids, n_sep = sep_question_ids(tok, SEPARATORS[sn][lang], q)
        return score_batches(scorer, ids_list, q_ids, n_sep)

    scores = DV.scores_phase(OUT, "sonda4", score_fn, tok, log)
    log(f"dev1 scores computed in {time.perf_counter() - t_start:.0f}s")
    res = DV.rerank_phase(OUT, "probe 4 (likelihood)", scores, tok, log)
    res["choice"] = choice
    res["process_priority"] = read_priority()
    (OUT / "dev1_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_watched.json").write_text(
        json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "choice_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1),
        "utf-8",
    )
    DV.log_print(res, log)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("freeze", "train", "dev1"), required=True)
    a = p.parse_args(argv)
    {"freeze": freeze, "train": train_phase, "dev1": dev1_phase}[a.phase]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
