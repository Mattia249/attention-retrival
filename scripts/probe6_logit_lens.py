"""Probe 6: tied-embedding logit lens on the query side (PREREG §3.6, addendum §8).

Definitions frozen in ``runs/2026-11-28-sonda6/costanti_congelate.json`` prior to running
(``--phase freeze``):

* Model: 24-layer Qwen3.5-0.8B with tied ``lm_head`` (``lm_head.weight`` shares storage with
  ``embed_tokens.weight``), bf16, sdpa. At the final position of ``question + suffix``, reads
  hidden states at layer 12 or final norm input, computes ``E @ Norm(h)`` in fp32, and subtracts
  raw suffix-only logits (same language & layer).
* Terms: decoded token, stripped, lowercased, alpha-only, length >= 3 (``norm_term``), excluding
  tokens/words already in the question; selects top ``K_TERMS = 32`` distinct terms by delta.
* Window score: IDF-weighted (or uniform) set sum over new terms present in the 96-token view;
  ties count 0.5; control draws 20 frequency-matched terms per new term from the same ``df`` bin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from probe6_common import (  # noqa: I001
    NEGATIVES,
    ROOT,
    LOW_OVERLAP_THRESHOLD,
    WINDOW,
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

OUT = ROOT / "runs/2026-11-28-sonda6"
K_TERMS = 32
N_CONTROLS = 20
CONTROL_SEED = 20261128
LAMBDA_PRIOR = 0.5
SUFFIXES = {
    "a_capo": {"it": "\n", "en": "\n"},
    "parole_chiave": {"it": "\nParole chiave:", "en": "\nKeywords:"},
    "risposta": {"it": "\nRisposta:", "en": "\nAnswer:"},
}
LAYERS = ("L12", "finale")
CONFIGS = [(s, ly) for s in SUFFIXES for ly in LAYERS]
CONFOUNDABLE = ("neg_bm25", "neg_head")

CONSTANTS = {
    "versione": "sonda6-v1",
    "congelato_il": None,
    "k_termini": K_TERMS,
    "n_controlli": N_CONTROLS,
    "seme_controllo": CONTROL_SEED,
    "suffissi": SUFFIXES,
    "layers": list(LAYERS),
    "configurazioni": [f"{s}|{ly}" for s, ly in CONFIGS],
    "termine": "decode del token, strip, lower, solo lettere (str.isalpha), lunghezza >= 3; esclusi quelli della domanda",
    "punteggio_primario": "somma idf dei termini nuovi presenti nella vista di 96 token (insieme); idf=ln((N_l+1)/(df_l+1)), documenti di training della lingua",
    "punteggio_secondario": "peso 1 (numero di termini presenti)",
    "pareggi": 0.5,
    "controllo": "stessa forma, stessa lingua (documenti di training), stesso bin floor(log2(df_l)), 20 estrazioni",
    "regola_scelta": "max acc_nuovi (idf) su neg_bm25+neg_head escluse le sovrapposte; parita' -> prima configurazione elencata",
    "arresto": "Delta=acc_nuovi-acc_controllo <= 0 (puntuale) oppure acc_nuovi <= 0,5 sulla configurazione scelta, negativi confondibili; "
    "si riporta anche il limite inferiore IC95 (bootstrap per documento) > 0",
    "bassa_sovrapposizione": LOW_OVERLAP_THRESHOLD,
    "finestre_dev1": "vista di 96 token centrata sulla finestra RRF (le finestre piu' corte si estendono nel documento)",
    "dev1": {
        "k": 128,
        "lambda_prior": LAMBDA_PRIOR,
        "punteggio_con_prior": "punteggio + lambda*sigma*logp(doc) (riordino.punteggio_prior; sigma = std dei punteggi delle 128)",
        "parita": "ordine di produzione (ordinamento stabile)",
        "varianti": {
            "nuovo": "riordino col solo nuovo punteggio (+prior)",
            "RRF(prod,nuovo)": "RRF 1:1 k=60 tra rango di produzione e rango nuovo (riordina_s2 sul nuovo punteggio)",
            "S2": "S2 esistente (MaxSim) ricalcolato e riprodotto contro per_question.jsonl",
            "RRF(S2,nuovo)": "RRF 1:1 k=60 tra rango S2 e rango nuovo (PREREG sonde §4: aggiunta preregistrata a S2) = PRIMARIO",
        },
        "criterio_G": "primario RRF(S2,nuovo): >= +1 punto di recall@2K vs S2, limite inferiore IC95 appaiato per documento > 0, "
        "e Delta puntuale >= 0 vs produzione; letture descrittive: RRF(prod,nuovo) vs S2, nuovo da solo",
        "checkpoint": "primario: vecchio (dump-p4dev1-w32k); controllo: caldo (dump-p4dev1-caldo-w32k); 499 valide",
    },
    "latenza": "ms per domanda (forward domanda+suffisso fino al layer 12 o 24, logit, top-k, presenza nelle 128 viste) p50/p95",
    "budget": "forward query 12 layer ~20 ms (docs/14 §4); riordino <= 30 ms a K=128 (qrhead PREREG §0); 600 ms end-to-end 10M",
}


def norm_term(s: str) -> str | None:
    t = s.strip().lower()
    return t if len(t) >= 3 and t.isalpha() else None


def term_table(tok, n_vocab: int):
    """Build ``nid`` ``[n_vocab]``, term name list ``names``, and ``index`` ``term -> id``."""
    nid = np.full(n_vocab, -1, np.int32)
    names: list[str] = []
    index: dict[str, int] = {}
    n_tok = len(tok)
    texts = tok.batch_decode([[v] for v in range(min(n_tok, n_vocab))])
    for v, s in enumerate(texts):
        t = norm_term(s)
        if t is None:
            continue
        j = index.get(t)
        if j is None:
            j = len(names)
            index[t] = j
            names.append(t)
        nid[v] = j
    return nid, names, index


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W\d_]+", text.lower()) if len(w) >= 3]


def question_excluded(tok, q: str, nid: np.ndarray, index: dict) -> np.ndarray:
    """Sorted unique term IDs already present in question tokens or normalized words."""
    ids = tok(q, add_special_tokens=False)["input_ids"]
    s = {int(x) for x in nid[np.asarray(ids, dtype=np.int64)] if x >= 0}
    s |= {index[w] for w in words(q) if w in index}
    return np.array(sorted(s), dtype=np.int32)


def top_terms(delta, nid_t, excl_t, k: int = K_TERMS) -> np.ndarray:
    """Return top ``k`` distinct term IDs ordered by ``delta`` excluding question/invalid terms."""
    import torch

    m = delta.clone()
    m[nid_t < 0] = float("-inf")
    if len(excl_t):
        m[torch.isin(nid_t, excl_t)] = float("-inf")
    n_cand = min(8 * k, len(m))
    vals, idx = m.topk(n_cand)
    out, seen = [], set()
    for v, i in zip(vals.tolist(), idx.tolist(), strict=True):
        if v == float("-inf"):
            break
        t = int(nid_t[i])
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
        if len(out) == k:
            break
    return np.array(out, dtype=np.int32)


def train_stats(docs: Documents, nid: np.ndarray, n_terms: int):
    """Per-language ``df`` ``[n_terms]`` and doc counts across training docs with unique lang."""
    from cr.train import hidden as H

    doc_lang: dict[str, set] = {}
    for p in (
        ROOT / "data/synth-v2/train-p4t-luna-full-puntuale/train-p4t-luna-full-puntuale.jsonl",
        ROOT / "data/synth-v2/train-p4t-luna-full-tabella/train-p4t-luna-full-tabella.jsonl",
    ):
        for r in map(json.loads, p.read_text("utf-8").splitlines()):
            doc_lang.setdefault(r["doc_id"], set()).add(r.get("lang") or r["lingua"])
    man = H.read_manifest(ROOT / "data/hidden/train-L12-w32k")
    train_docs = sorted(man.get("documents") or man.get("documenti", {}))
    df: dict[str, np.ndarray] = {}
    n_doc: dict[str, int] = {}
    unassigned = []
    for d in train_docs:
        ls = doc_lang.get(d, set())
        if len(ls) != 1:
            unassigned.append((d, sorted(ls)))
            continue
        (lg,) = ls
        u = np.unique(nid[docs.ids(d)])
        u = u[u >= 0]
        df.setdefault(lg, np.zeros(n_terms, np.int32))[u] += 1
        n_doc[lg] = n_doc.get(lg, 0) + 1
    return df, n_doc, unassigned


def control_populations(df: dict[str, np.ndarray]):
    """Group terms per language by ``floor(log2(df))`` bin."""
    pop: dict[str, dict[int, np.ndarray]] = {}
    for lg, d in df.items():
        ok = np.nonzero(d >= 1)[0]
        bins = np.floor(np.log2(d[ok])).astype(int)
        pop[lg] = {int(b): ok[bins == b].astype(np.int32) for b in np.unique(bins)}
    return pop


def bin_df(df_l: np.ndarray, terms: np.ndarray) -> np.ndarray:
    return np.floor(np.log2(np.maximum(df_l[terms], 1))).astype(int)


def extract_controls(rng, terms: np.ndarray, df_l: np.ndarray, pop_l: dict, excl: np.ndarray, n: int = N_CONTROLS) -> np.ndarray:
    """Sample ``[n, k]`` matched-frequency control term IDs excluding question & query terms."""
    forbidden = set(excl.tolist()) | set(terms.tolist())
    out = np.zeros((n, len(terms)), np.int32)
    for j, b in enumerate(bin_df(df_l, terms)):
        cand = pop_l[int(b)]
        for r in range(n):
            for _ in range(20):
                c = int(cand[rng.integers(len(cand))])
                if c not in forbidden:
                    break
            out[r, j] = c
    return out


def lang_idf(df_l: np.ndarray, n_l: int) -> np.ndarray:
    return np.log((n_l + 1.0) / (df_l + 1.0))


def window_score(terms: np.ndarray, window_terms_arr: np.ndarray, weight: np.ndarray | None) -> np.ndarray:
    pres = np.isin(terms, window_terms_arr)
    return (pres * (1.0 if weight is None else weight[terms])).sum(-1)


def window_terms(ids: np.ndarray, nid: np.ndarray) -> np.ndarray:
    u = np.unique(nid[ids])
    return u[u >= 0]


class Lens:
    """Capture hidden states at layer 12 and final norm input and project via ``E @ Norm(h)``."""

    def __init__(self, m, tok):
        import torch

        self.m, self.tok, self.torch = m, tok, torch
        self.E = m.lm_head.weight.float()
        self.cat: dict = {}
        self.stop12 = False

        class _Stop(Exception):
            pass

        self._Stop = _Stop

        def h12(_mod, _args, out):
            o = out[0] if isinstance(out, tuple) else out
            self.cat["L12"] = o
            if self.stop12:
                raise _Stop

        def pre_norm(_mod, args):
            self.cat["finale"] = args[0]

        m.model.layers[11].register_forward_hook(h12)
        m.model.norm.register_forward_pre_hook(pre_norm)

    def forward(self, ids: list[int], only12: bool = False) -> dict:
        torch = self.torch
        self.stop12 = only12
        self.cat.clear()
        x = torch.tensor([ids], device="cuda")
        try:
            with torch.no_grad():
                self.m.model(input_ids=x, use_cache=False)
        except self._Stop:
            pass
        finally:
            self.stop12 = False
        return {k: v[0, -1].clone() for k, v in self.cat.items()}

    def logit(self, h):
        torch = self.torch
        with torch.no_grad():
            n = self.m.model.norm(h.view(1, 1, -1)).float().view(-1)
            return self.E @ n

    def model_logit(self, ids: list[int]):
        torch = self.torch
        with torch.no_grad():
            hs = self.m.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0, -1]
            return self.m.lm_head(hs).float()


def model_checks(lens: Lens, tok, log) -> dict:
    """Verify tied weights and agreement between ``lens.logit`` and ``lm_head``."""
    assert tied(lens.m), "lm_head is not tied to embed_tokens"
    out = {"tied": True, "cases": []}
    for t in ("Quale sigla identifica il parametro della velocita' del motore?\nRisposta:", "What is the notice period?\nAnswer:"):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        hh = lens.forward(ids)
        mine = lens.logit(hh["finale"])
        ref = lens.model_logit(ids)
        d = float((mine - ref).abs().max())
        top5_eq = bool(set(mine.topk(5).indices.tolist()) == set(ref.topk(5).indices.tolist()))
        out["cases"].append({"max_abs_diff": d, "top5_equal": top5_eq, "argmax_equal": int(mine.argmax()) == int(ref.argmax())})
        assert out["cases"][-1]["argmax_equal"] and d < 0.5, out["cases"][-1]
    log("model checks:", json.dumps(out))
    return out


def freeze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "costanti_congelate.json"
    if f.is_file():
        raise SystemExit("costanti_congelate.json already exists (will not overwrite)")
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
    for k, v in dict(CONSTANTS).items():
        if k == "congelato_il":
            continue
        if json.loads(json.dumps(v, ensure_ascii=False)) != c[k]:
            raise SystemExit(f"constant '{k}' differs from frozen value")
    return c


def prepare(log: Log):
    m, tok = load_lm()
    n_vocab = m.lm_head.weight.shape[0]
    nid, names, index = term_table(tok, n_vocab)
    log(f"vocab {n_vocab}, term-tokens {int((nid >= 0).sum())}, distinct terms {len(names)}")
    docs = Documents(tok)
    t0 = time.perf_counter()
    df, n_doc, unassigned = train_stats(docs, nid, len(names))
    log(f"training stats: docs by lang {n_doc}, unassigned {unassigned}, {time.perf_counter() - t0:.0f}s")
    return m, tok, nid, names, index, docs, df, n_doc


def train_phase() -> None:
    import torch

    log = Log(OUT / "log_train.txt")
    verify_frozen()
    log("constants verified; process priority:", read_priority())
    gpu_guard("probe6_logit_lens")
    rows, meta = load_pairs()
    log(f"pairs {len(rows)} (SHA ok)")
    m, tok, nid, names, index, docs, df, n_doc = prepare(log)
    lens = Lens(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    ctl = model_checks(lens, tok, log)
    idf = {lg: lang_idf(df[lg], n_doc[lg]) for lg in df}
    pop = control_populations(df)

    views: list[dict] = []
    for r in rows:
        v = {"pos": window_terms(pair_window_ids(docs, meta, r["positivo"]), nid)}
        for n in NEGATIVES:
            w = r[n]
            v[n] = None if w is None else window_terms(pair_window_ids(docs, meta, w), nid)
        views.append(v)
    ov = {n: [overlaps(r[n], r["positivo"]) if n != "neg_altro_doc" else False for r in rows] for n in NEGATIVES}
    log("overlapping positives:", {n: int(sum(x)) for n, x in ov.items()}, "| null neg_bm25:", sum(r["neg_bm25"] is None for r in rows))

    base: dict = {}
    results = {}
    examples = {}
    t0 = time.perf_counter()
    for ci, config in enumerate(CONFIGS):
        sfx_name, layer = config
        acc = {v: {n: np.full(len(rows), np.nan) for n in NEGATIVES} for v in ("nuovi_idf", "ctrl_idf", "nuovi_uni", "ctrl_uni")}
        ties = {n: np.full(len(rows), np.nan) for n in NEGATIVES}
        for qi, r in enumerate(rows):
            lg = r["lingua"]
            sfx = SUFFIXES[sfx_name][lg]
            if (sfx_name, lg) not in base:
                hb = lens.forward(tok(sfx, add_special_tokens=False)["input_ids"])
                base[(sfx_name, lg)] = {ly: lens.logit(hb[ly]) for ly in LAYERS}
            q = r["domanda"].strip()
            ids = tok(q + sfx, add_special_tokens=False)["input_ids"]
            hh = lens.forward(ids)
            delta = lens.logit(hh[layer]) - base[(sfx_name, lg)][layer]
            excl = question_excluded(tok, q, nid, index)
            term = top_terms(delta, nid_t, torch.from_numpy(excl).to("cuda").long())
            if qi < 4:
                examples.setdefault(f"{sfx_name}|{layer}", []).append(
                    {"q": q, "lang": lg, "terms": [names[t] for t in term[:16]]}
                )
            rng = np.random.default_rng(int.from_bytes(f"{CONTROL_SEED}:{r['qid']}:{ci}".encode(), "little") % (2**63))
            ctrl = extract_controls(rng, term, df[lg], pop[lg], excl)
            for n in NEGATIVES:
                if views[qi][n] is None:
                    continue
                for var, weight in (("idf", idf[lg]), ("uni", None)):
                    sp = window_score(term, views[qi]["pos"], weight)
                    sn = window_score(term, views[qi][n], weight)
                    acc[f"nuovi_{var}"][n][qi] = float(pair_acc(sp, sn))
                    cp = window_score(ctrl, views[qi]["pos"], weight)
                    cn = window_score(ctrl, views[qi][n], weight)
                    acc[f"ctrl_{var}"][n][qi] = float(pair_acc(cp, cn).mean())
                    if var == "idf":
                        ties[n][qi] = float(sp == sn)
        results[f"{sfx_name}|{layer}"] = {"acc": acc, "ties": ties}
        log(f"config {sfx_name}|{layer} done ({time.perf_counter() - t0:.0f}s)")

    cluster = np.array([r["doc_id"] for r in rows])

    def ok(n, exclude_overlaps: bool):
        m_ = np.array([r[n] is not None for r in rows])
        if exclude_overlaps:
            m_ &= ~np.array(ov[n])
        return m_

    def pool(accd, types_, exclude=True):
        vs, cs = [], []
        for n in types_:
            mk = ok(n, exclude)
            vs.append(accd[n][mk])
            cs.append(cluster[mk])
        return np.concatenate(vs), np.concatenate(cs)

    tab = {}
    for name, res in results.items():
        v, _ = pool(res["acc"]["nuovi_idf"], CONFOUNDABLE)
        tab[name] = float(v.mean())
    chosen = max(tab, key=lambda k: (round(tab[k], 12), -list(tab).index(k)))
    choice = {
        "chosen": chosen,
        "suffix": chosen.split("|")[0],
        "layer": chosen.split("|")[1],
        "rule": CONSTANTS["regola_scelta"],
        "new_idf_acc_confoundable": {k: round(v, 4) for k, v in tab.items()},
        "k_terms": K_TERMS,
        "sha256_pairs": verify_sha(),
        "n_pairs": len(rows),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "scelta_sonda6.json").write_text(json.dumps(choice, ensure_ascii=False, indent=1), "utf-8")
    log("CHOICE:", json.dumps(choice, ensure_ascii=False))

    out = {"model_check": ctl, "choice": choice, "configs": {}, "term_examples": examples}
    for name, res in results.items():
        acc, ties = res["acc"], res["ties"]
        block = {}
        for kind in NEGATIVES + ("confoundable",):
            kinds = CONFOUNDABLE if kind == "confoundable" else (kind,)
            for excl_ in (False, True):
                if kind == "neg_altro_doc" and excl_:
                    continue
                b = {}
                for var in ("idf", "uni"):
                    vn, cl = pool(acc[f"nuovi_{var}"], kinds, excl_)
                    vc, _ = pool(acc[f"ctrl_{var}"], kinds, excl_)
                    b[var] = {
                        "n": int(len(vn)),
                        "new": cluster_bootstrap(vn, cl),
                        "control": cluster_bootstrap(vc, cl, seed=1),
                        "delta": cluster_bootstrap(vn - vc, cl, seed=2),
                    }
                vp, _ = pool(ties, kinds, excl_)
                b["tie_rate_idf"] = float(vp.mean())
                block[f"{kind}{'|no_overlap' if excl_ else '|all'}"] = b
        out["configs"][name] = block

    res = results[chosen]
    acc = res["acc"]
    ov_scores = np.array([r["sovrapposizione_lessicale"] for r in rows])
    low_ov = ov_scores <= LOW_OVERLAP_THRESHOLD
    details = {}
    for sub_name, mask in (
        ("it", np.array([r["lingua"] == "it" for r in rows])),
        ("en", np.array([r["lingua"] == "en" for r in rows])),
        ("puntuale", np.array([r["tipo"] == "puntuale" for r in rows])),
        ("tabella", np.array([r["tipo"] == "tabella" for r in rows])),
        ("low_overlap", low_ov),
        ("high_overlap", ~low_ov),
    ):
        d = {}
        for kind in NEGATIVES + ("confoundable",):
            kinds = CONFOUNDABLE if kind == "confoundable" else (kind,)
            vs, cs, vc = [], [], []
            for n in kinds:
                mk = ok(n, n != "neg_altro_doc") & mask
                vs.append(acc["nuovi_idf"][n][mk])
                vc.append(acc["ctrl_idf"][n][mk])
                cs.append(cluster[mk])
            vn, vc_, cl = np.concatenate(vs), np.concatenate(vc), np.concatenate(cs)
            d[kind] = {
                "n": int(len(vn)),
                "new": cluster_bootstrap(vn, cl),
                "control": cluster_bootstrap(vc_, cl, seed=1),
                "delta": cluster_bootstrap(vn - vc_, cl, seed=2),
            }
        details[sub_name] = d
    out["chosen_config_details"] = details

    b = out["configs"][chosen]["confoundable|no_overlap"]["idf"]
    new_ci, delta_ci = b["new"], b["delta"]
    stop = bool(delta_ci[0] <= 0 or new_ci[0] <= 0.5)
    out["stop"] = {
        "rule": CONSTANTS["arresto"],
        "acc_new": new_ci,
        "delta": delta_ci,
        "stop_triggered": stop,
        "robust_pass_lo_gt_0": bool(delta_ci[1] > 0 and not stop),
    }
    out["latency"] = latency(lens, tok, nid_t, nid, index, rows, chosen, base)
    out["sha256_pairs"] = verify_sha()
    out["process_priority"] = read_priority()
    (OUT / "train_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    print_train(out, log)


def latency(lens: Lens, tok, nid_t, nid, index, rows, chosen: str, base: dict, n: int = 100) -> dict:
    """Per-question model-side latency (forward to L12/final norm, logits, subtraction, top-k)."""
    import torch

    sfx_name, layer = chosen.split("|")
    ms_forward, ms_tot = [], []
    for i, r in enumerate(rows[: n + 10]):
        lg = r["lingua"]
        q = r["domanda"].strip()
        ids = tok(q + SUFFIXES[sfx_name][lg], add_special_tokens=False)["input_ids"]
        excl = question_excluded(tok, q, nid, index)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hh = lens.forward(ids, only12=(layer == "L12"))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        delta = lens.logit(hh[layer]) - base[(sfx_name, lg)][layer]
        top_terms(delta, nid_t, torch.from_numpy(excl).to("cuda").long())
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 10:
            ms_forward.append(1e3 * (t1 - t0))
            ms_tot.append(1e3 * (t2 - t0))
    f = lambda v: {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2), "n": len(v)}
    return {
        "config": chosen,
        "forward_ms": f(ms_forward),
        "forward_logit_topk_ms": f(ms_tot),
        "note": "model-side latency, one question at a time; excludes term posting lookup and prior",
    }


def dev1_phase_probe6() -> None:
    """Single-shot dev1 check with frozen config (if training did not trigger stop)."""
    import torch

    import probe6_dev1 as DV

    verify_frozen()
    sc_path = OUT / "scelta_sonda6.json"
    rt = OUT / "train_results.json"
    if not rt.is_file():
        rt = OUT / "risultati_train.json"
    if not sc_path.is_file() or not rt.is_file():
        raise SystemExit("scelta_sonda6.json / train results missing: run --phase train first")
    rt_obj = json.loads(rt.read_text("utf-8"))
    stop_info = rt_obj.get("stop") or rt_obj["arresto"]
    if stop_info.get("stop_triggered", stop_info.get("arresto_scattato")):
        raise SystemExit("training stop rule triggered: skipping dev1")
    if (OUT / "dev1_results.json").is_file() or (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 already inspected: results file exists")
    choice = json.loads(sc_path.read_text("utf-8"))
    sfx_name = choice.get("suffix") or choice["suffisso"]
    layer = choice["layer"]
    log = Log(OUT / "log_dev1.txt")
    log("locked config:", json.dumps(choice, ensure_ascii=False), "| priority:", read_priority())
    gpu_guard("probe6_logit_lens")
    m, tok, nid, _names, index, _docs_tr, df, n_doc = prepare(log)
    lens = Lens(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    model_checks(lens, tok, log)
    idf = {lg: lang_idf(df[lg], n_doc[lg]) for lg in df}
    base: dict = {}

    def score_fn(_qid, q, lang, ids_list):
        q = q.strip()
        sfx = SUFFIXES[sfx_name][lang]
        if (sfx_name, lang) not in base:
            hb = lens.forward(tok(sfx, add_special_tokens=False)["input_ids"])
            base[(sfx_name, lang)] = {ly: lens.logit(hb[ly]) for ly in LAYERS}
        hh = lens.forward(tok(q + sfx, add_special_tokens=False)["input_ids"])
        delta = lens.logit(hh[layer]) - base[(sfx_name, lang)][layer]
        excl = question_excluded(tok, q, nid, index)
        term = top_terms(delta, nid_t, torch.from_numpy(excl).to("cuda").long())
        return np.array([window_score(term, window_terms(x, nid), idf[lang]) for x in ids_list])

    scores = DV.scores_phase(OUT, "sonda6", score_fn, tok, log)
    res = DV.rerank_phase(OUT, "probe 6 (logit lens)", scores, tok, log)
    res["choice"] = choice
    res["process_priority"] = read_priority()
    (OUT / "dev1_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_watched.json").write_text(
        json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "choice_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1),
        "utf-8",
    )
    DV.log_print(res, log)


def print_train(out: dict, log: Log) -> None:
    log("\n=== PROBE 6 train: pairwise accuracy (idf weight), new / control / delta, 95% doc CI ===")
    for name, block in out["configs"].items():
        for key in ("neg_bm25|no_overlap", "neg_head|no_overlap", "confoundable|no_overlap", "neg_casuale|no_overlap", "neg_altro_doc|all"):
            b = block[key]["idf"]
            log(f"{name:22s} {key:30s} n={b['n']:4d} new {fmt(b['new'])}  ctrl {fmt(b['control'])}  delta {fmt(b['delta'])}  ties {100 * block[key]['tie_rate_idf']:.0f}%")
    log("\nCHOICE:", out["choice"]["chosen"])
    log("STOP:", json.dumps(out["stop"], ensure_ascii=False, default=float))
    log("LATENCY:", json.dumps(out["latency"], ensure_ascii=False))
    for key, v in out["term_examples"].items():
        if key == out["choice"]["chosen"]:
            for e in v:
                log("example:", json.dumps(e, ensure_ascii=False))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("freeze", "train", "dev1"), required=True)
    a = p.parse_args(argv)
    if a.phase == "freeze":
        freeze()
    elif a.phase == "train":
        train_phase()
    else:
        dev1_phase_probe6()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
