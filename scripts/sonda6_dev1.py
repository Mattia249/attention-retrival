"""Controllo su dev1 (una volta, configurazione bloccata) per le sonde 6 e 4: PREREG sonde §4 e criterio G.

Pool e coda come la produzione: per ogni domanda valida (499) le prime 128 finestre della lista RRF di produzione
(dump ``dump-p4dev1-w32k`` = checkpoint vecchio, primario; ``dump-p4dev1-caldo-w32k`` = caldo, controllo di sensibilita')
si riordinano con il punteggio della sonda (+ prior di documento ``lambda*sigma*logp(doc)``, lambda=0,5, come il MaxSim),
la coda oltre 128 resta; impacchettamento ``applica_budget`` a 1K/2K/4K/8K/12K, recall = copertura >= 50% del primo
span oro. Varianti: ``nuovo`` (solo il nuovo ordine), ``RRF(prod,nuovo)`` (RRF 1:1 k=60 col rango di produzione),
``S2`` (MaxSim S2 esistente, RICALCOLATO e riprodotto contro ``per_question.jsonl``), ``RRF(S2,nuovo)`` (PRIMARIO:
l'aggiunta preregistrata a S2 della PREREG §4). Le finestre RRF piu' corte di 96 token si valutano sulla vista di 96
token centrata (``sonda6_comune.vista``); il riordino riguarda le finestre originali.

Criterio G (primario): RRF(S2,nuovo) - S2 >= +1 punto di recall@2K, limite inferiore dell'IC 95% appaiato per documento
> 0, e Delta puntuale >= 0 rispetto alla produzione. Letture descrittive: RRF(prod,nuovo) contro S2, nuovo da solo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sonda6_comune import RADICE, Documenti, Log, vista

DOMANDE_JSONL = RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"
CACHE_DOMANDE = RADICE / "data/hidden/domande-p4-dev1.pt"
BASI = RADICE / "data/synth-v2/basi.json"
VALIDE = RADICE / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl"
RUN_MV = RADICE / "runs/2026-11-27-riordino-multivettore"
CHECKPOINT = {
    "vecchio": ("dump-p4dev1-w32k", "p4dev1-vecchio"),
    "caldo": ("dump-p4dev1-caldo-w32k", "p4dev1-caldo"),
}
K = 128
LAMBDA = 0.5
K_RRF = 60
BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI = ["1K", "2K", "4K", "8K", "12K"]
VARIANTI = ("prod", "S2", "nuovo", "RRF(prod,nuovo)", "RRF(S2,nuovo)")


# ------------------------------------------------------------------------------------------- funzioni pure


def ordine_s2_indici(pp, k: int) -> np.ndarray:
    """Indici (0..k-1) nell'ordine S2: RRF 1:1 tra rango di produzione (indice) e rango per ``pp``; parita' = produzione."""
    pp = np.asarray(pp, dtype=np.float64)[:k]
    ordine = np.argsort(-pp, kind="stable")
    rango_nuovo = np.empty(k, dtype=np.int64)
    rango_nuovo[ordine] = np.arange(1, k + 1)
    rrf = 1.0 / (K_RRF + np.arange(1, k + 1)) + 1.0 / (K_RRF + rango_nuovo)
    return np.argsort(-rrf, kind="stable")


def ordine_rrf_di_ordini(ordine_a: np.ndarray, pp_b, k: int) -> np.ndarray:
    """RRF 1:1 (k=60) tra l'ordine ``ordine_a`` (indici, miglior primo) e l'ordine per ``pp_b``; parita' = ordine A."""
    pos_a = np.empty(k, dtype=np.int64)
    pos_a[np.asarray(ordine_a)] = np.arange(1, k + 1)
    ob = np.argsort(-np.asarray(pp_b, dtype=np.float64)[:k], kind="stable")
    pos_b = np.empty(k, dtype=np.int64)
    pos_b[ob] = np.arange(1, k + 1)
    rrf = 1.0 / (K_RRF + pos_a) + 1.0 / (K_RRF + pos_b)
    # parita' -> ordine A: si ordina stabilmente gli indici gia' messi nell'ordine A
    base = np.asarray(ordine_a)
    return base[np.argsort(-rrf[base], kind="stable")]


def lista_da_indici(cand: list, ordine: np.ndarray, k: int) -> list:
    return [cand[i] for i in ordine] + cand[k:]


def criterio_G(stat: dict, primario: str = "RRF(S2,nuovo)") -> dict:
    """``stat['K128']['recall@2K'][variante]`` = {'diff_vs_prod': [d, lo, hi], 'diff_vs_S2': [...]} (punti)."""
    b = stat["recall@2K"]

    def g(nome):
        d_s2, d_p = b[nome]["diff_vs_S2"], b[nome]["diff_vs_prod"]
        return {
            "delta_vs_S2": d_s2,
            "delta_vs_prod": d_p,
            "ok_delta_vs_S2_ge_1": bool(d_s2[0] >= 1.0),
            "ok_limite_inferiore_gt_0": bool(d_s2[1] > 0),
            "ok_nessun_calo_vs_prod": bool(d_p[0] >= 0),
            "passa_G": bool(d_s2[0] >= 1.0 and d_s2[1] > 0 and d_p[0] >= 0),
        }

    out = {"primario": primario, primario: g(primario)}
    for nome in ("RRF(prod,nuovo)", "nuovo"):
        out[nome] = g(nome)
    return out


# ------------------------------------------------------------------------------------------- dati


def carica_dump(nome_dump: str, data_run: str = "2026-11-26"):
    cart = RADICE / "runs" / f"{data_run}-{nome_dump}"
    meta = json.loads((cart / "meta.json").read_text("utf-8"))
    if meta.get("raggio_nms") != 48 or int(meta["n_produzione"]) != 300:
        raise SystemExit(f"{nome_dump}: raggio_nms={meta.get('raggio_nms')} n_produzione={meta['n_produzione']}")
    righe = [json.loads(x) for x in (cart / "candidati.jsonl").read_text("utf-8").splitlines() if x.strip()]
    return meta, righe


def riferimenti(nome_set: str) -> dict:
    """``per_question.jsonl`` del riordino MaxSim: qid -> {valida, prod[5], s2[5], riord[5]} (K=128)."""
    out = {}
    for r in map(json.loads, (RUN_MV / nome_set / "per_question.jsonl").read_text("utf-8").splitlines()):
        out[r["qid"]] = {"valida": r["valida"], "prod": r["prod"], "s2": r["k"]["128"]["s2"], "riord": r["k"]["128"]["riord"]}
    return out


def qid_validi() -> list[str]:
    from oracolo_pool import valide_grande

    ammesse = valide_grande(VALIDE, BASI, "dev")
    ref = riferimenti(CHECKPOINT["vecchio"][1])
    v = sorted(q for q, x in ref.items() if x["valida"])
    assert set(v) == set(ammesse) & set(ref) and len(v) == 499, (len(v), len(ammesse))
    return v


# ------------------------------------------------------------------------------------------- fase A: punteggi


def viste_domanda(rows_per_ck: dict, meta0: dict, docs: Documenti, qid: str):
    """Elenco ordinato delle viste distinte (d, a_glob, b_glob) delle prime 128 finestre di ogni checkpoint e mappa
    finestra originale (d, a, b) -> vista."""
    lim = meta0["limiti"]
    mappa, viste = {}, {}
    for righe in rows_per_ck.values():
        r = righe[qid]
        for c in r["rrf"][:K]:
            d, a, b = int(c[0]), int(c[1]), int(c[2])
            if (d, a, b) in mappa:
                continue
            s = lim[d]
            n = lim[d + 1] - s
            va, vb = vista(a - s, b - s, n)
            v = (d, va + s, vb + s)
            mappa[(d, a, b)] = v
            viste[v] = None
    return sorted(viste), mappa


def fase_punteggi(out: Path, nome: str, score_fn, tok, log: Log) -> dict:
    """Per ogni domanda valida punteggia l'UNIONE delle viste dei due checkpoint. Riprendibile (jsonl). Ritorna
    ``{qid: {(d,a,b): punteggio}}`` sulle viste."""
    from ar.train import data as D

    qv = qid_validi()
    meta0, _ = carica_dump(CHECKPOINT["vecchio"][0])
    meta1, _ = carica_dump(CHECKPOINT["caldo"][0])
    assert meta0["limiti"] == meta1["limiti"] and meta0["doc_ids"] == meta1["doc_ids"]
    rows = {ck: {r["qid"]: r for r in carica_dump(d)[1]} for ck, (d, _) in CHECKPOINT.items()}
    dq = {q["qid"]: q for q in D.leggi_jsonl(str(DOMANDE_JSONL))}
    docs = Documenti(tok)
    for d, di in zip(meta0["doc_ids"], range(len(meta0["doc_ids"])), strict=True):
        n = meta0["limiti"][di + 1] - meta0["limiti"][di]
        assert len(docs.ids(d)) == n, f"{d}: {len(docs.ids(d))} token contro {n}"
    cache = out / f"punteggi_dev1_{nome}.jsonl"
    fatti: dict[str, dict] = {}
    if cache.is_file():
        for r in map(json.loads, cache.read_text("utf-8").splitlines()):
            fatti[r["qid"]] = {tuple(v[:3]): v[3] for v in r["v"]}
    t0 = time.perf_counter()
    with cache.open("a", encoding="utf-8") as f:
        for i, qid in enumerate(qv):
            if qid in fatti:
                continue
            viste, _ = viste_domanda(rows, meta0, docs, qid)
            lim = meta0["limiti"]
            ids_list = []
            for d, a, b in viste:
                ids_list.append(docs.ids(meta0["doc_ids"][d])[a - lim[d] : b - lim[d]])
            r0 = rows["vecchio"][qid]
            s = score_fn(qid, dq[qid]["question"], r0["lingua"], ids_list)
            assert len(s) == len(viste)
            fatti[qid] = {v: float(x) for v, x in zip(viste, s, strict=True)}
            f.write(json.dumps({"qid": qid, "v": [[*v, float(x)] for v, x in zip(viste, s, strict=True)]}) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                log(f"punteggi {i + 1}/{len(qv)} ({time.perf_counter() - t0:.0f}s)")
    return fatti


# ------------------------------------------------------------------------------------------- fase B: riordini e statistiche


def contesto_checkpoint(ck: str, log: Log):
    """Corpus, head, chiavi e domande del checkpoint (come ``riordino_multivettore.main``)."""
    import torch

    import ar
    from ar.indexer.head import IndexerHead
    from ar.train import data as D
    from ar.train import eval_rapida as E

    nome_dump, _ = CHECKPOINT[ck]
    meta, righe = carica_dump(nome_dump)
    domande = D.leggi_jsonl(str(RADICE / meta["domande"]))
    dq = {q["qid"]: q for q in domande}
    dev = "cuda"
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    corpus = E.CorpusDev.carica(meta["hidden_dir"], list(meta["doc_ids"]))
    assert corpus.limiti.tolist() == list(meta["limiti"])
    hq = E.domande_in_cache(CACHE_DOMANDE, [dq[r["qid"]] for r in righe])
    assert hq is not None, "cache delle domande mancante"
    head = IndexerHead.from_config(cfg).to(dev)
    ckp = Path(meta["checkpoint"])
    ckp = ckp if ckp.is_absolute() else RADICE / ckp
    st = torch.load(ckp, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.calcola_keys(head, corpus, dev)
    log(f"[{ck}] corpus {corpus.n_token} token, {len(righe)} domande, checkpoint {meta['checkpoint']}")

    def query(qid):
        h, ini = hq[qid]
        qq, ww = head.queries(h.to(dev).to(dt))
        return qq[ini:].float(), ww[ini:].float()

    return {"meta": meta, "righe": righe, "corpus": corpus, "head": head, "keys": keys, "query": query}


def stat_varianti(S: list[dict], n_boot: int) -> dict:
    """Recall (>=50%) e q90 (>=90%) a ogni budget per variante; differenze appaiate (punti) contro prod e S2."""
    from oracolo_pool import _ic_rapporto

    doc = np.array([x["doc"] for x in S])
    uno = np.ones(len(S))
    pt = lambda x: None if x is None else [round(100 * v, 3) for v in x]
    out: dict = {"n": len(S), "n_doc": len(set(doc.tolist()))}
    for soglia, tag in ((0.5, "recall"), (0.9, "q90")):
        for j, n in enumerate(NOMI):
            v = {nome: np.array([x["cov"][nome][j] >= soglia for x in S], float) for nome in VARIANTI}
            blocco = {}
            for nome in VARIANTI:
                blocco[nome] = {
                    "valore": pt(_ic_rapporto(v[nome], uno, doc, n_boot)),
                    "diff_vs_prod": pt(_ic_rapporto(v[nome] - v["prod"], uno, doc, n_boot)),
                    "diff_vs_S2": pt(_ic_rapporto(v[nome] - v["S2"], uno, doc, n_boot)),
                }
            out[f"{tag}@{n}"] = blocco
    return out


def fase_riordini(out: Path, nome: str, punteggi: dict, tok, log: Log, n_boot: int = 2000) -> dict:
    """Riordini per i due checkpoint con i punteggi della sonda; gate di riproduzione di prod e S2."""
    import torch

    import riordino_multivettore as RM
    from ar.search import riordino as R
    from ar.train import eval_rapida as E

    qv = qid_validi()
    ris = {"nome": nome, "K": K, "lambda": LAMBDA, "checkpoint": {}}
    for ck, (nome_dump, nome_set) in CHECKPOINT.items():
        ctx = contesto_checkpoint(ck, log)
        righe = {r["qid"]: r for r in ctx["righe"]}
        meta, corpus, head, keys = ctx["meta"], ctx["corpus"], ctx["head"], ctx["keys"]
        doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}
        lim = meta["limiti"]
        ref = riferimenti(nome_set)
        def cov(r, lista):
            di = doc_idx[r["doc_id"]]
            sp = [(int(r["oro"]["cs"]), int(r["oro"]["ce"]))]
            return [float(E.copertura_oro(E.applica_budget(lista, b), corpus, di, sp)) for b in BUDGETS]

        rec, mism_prod, mism_s2, t0 = [], 0, 0, time.perf_counter()
        with torch.no_grad():
            for i, qid in enumerate(qv):
                r = righe[qid]
                lista = [tuple(x) for x in r["rrf"]]
                qq, ww = ctx["query"](qid)
                s_ms = RM.maxsim_candidati(head, qq, ww, keys, lista, K)
                _, pp_ms = R.riordina(lista, s_ms, r["lp"], K)
                ord_s2 = ordine_s2_indici(pp_ms, K)
                s2_list = lista_da_indici(lista, ord_s2, K)
                assert [tuple(x[:3]) for x in s2_list] == [tuple(x[:3]) for x in R.riordina_s2(lista, pp_ms, K)], "S2 diverso"
                sc = punteggi[qid]
                s_new = []
                for c in lista[:K]:
                    d, a, b = int(c[0]), int(c[1]), int(c[2])
                    s = lim[d]
                    va, vb = vista(a - s, b - s, lim[d + 1] - s)
                    s_new.append(sc[(d, va + s, vb + s)])
                nuova, pp_new = R.riordina(lista, np.asarray(s_new), r["lp"], K)
                ord_pn = ordine_s2_indici(pp_new, K)  # RRF(prod, nuovo)
                ord_sn = ordine_rrf_di_ordini(ord_s2, pp_new, K)  # RRF(S2, nuovo)
                cv = {
                    "prod": cov(r, lista),
                    "S2": cov(r, s2_list),
                    "nuovo": cov(r, nuova),
                    "RRF(prod,nuovo)": cov(r, lista_da_indici(lista, ord_pn, K)),
                    "RRF(S2,nuovo)": cov(r, lista_da_indici(lista, ord_sn, K)),
                }
                mism_prod += int(cv["prod"] != [float(x) for x in ref[qid]["prod"]])
                mism_s2 += int(cv["S2"] != [float(x) for x in ref[qid]["s2"]])
                rec.append({"qid": qid, "doc": r["doc_id"], "type": r["type"], "lingua": r["lingua"], "cov": cv})
                if (i + 1) % 100 == 0:
                    log(f"[{ck}] riordini {i + 1}/{len(qv)} ({time.perf_counter() - t0:.0f}s)")
        gate = {
            "n": len(qv),
            "prod_copertura_diversa_dal_riferimento": mism_prod,
            "S2_copertura_diversa_dal_riferimento": mism_s2,
            "regola": "prod identica su tutte; S2 identica su >= 99% delle domande",
            "ok": bool(mism_prod == 0 and mism_s2 <= 0.01 * len(qv)),
        }
        log(f"[{ck}] gate di riproduzione: {json.dumps(gate)}")
        with (out / f"per_question_dev1_{ck}.jsonl").open("w", encoding="utf-8") as f:
            for x in rec:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        ris["checkpoint"][ck] = {"gate_riproduzione": gate, "statistiche": None, "G": None}
        if not gate["ok"]:
            log(f"[{ck}] GATE FALLITO: nessun numero calcolato per questo checkpoint")
            continue
        st = stat_varianti(rec, n_boot)
        ris["checkpoint"][ck]["statistiche"] = st
        ris["checkpoint"][ck]["G"] = criterio_G(st)
        # per tipo e lingua (descrittivo)
        sub = {}
        for chiave, f_ in (("puntuale", lambda x: x["type"] == "puntuale"), ("tabella", lambda x: x["type"] == "tabella"), ("it", lambda x: x["lingua"] == "it"), ("en", lambda x: x["lingua"] == "en")):
            S = [x for x in rec if f_(x)]
            if S:
                sub[chiave] = {k: v for k, v in stat_varianti(S, n_boot).items() if k in ("n", "n_doc", "recall@2K")}
        ris["checkpoint"][ck]["per_sottoinsieme"] = sub
        del ctx, keys, head
        torch.cuda.empty_cache()
    return ris


def stampa(ris: dict, log: Log) -> None:
    f = lambda x: "-" if x is None else f"{x[0]:6.2f} [{x[1]:6.2f};{x[2]:6.2f}]"
    for ck, v in ris["checkpoint"].items():
        log(f"\n=== {ris['nome']} dev1 ({ck}) gate: {v['gate_riproduzione']} ===")
        if v["statistiche"] is None:
            continue
        st = v["statistiche"]
        for tag in ("recall", "q90"):
            for n in NOMI:
                b = st[f"{tag}@{n}"]
                log(f"{tag}@{n}: " + " | ".join(f"{k} {b[k]['valore'][0]:5.1f}" for k in VARIANTI))
        b = st["recall@2K"]
        for k in VARIANTI[2:]:
            log(f"recall@2K {k:16s} valore {f(b[k]['valore'])}  vs prod {f(b[k]['diff_vs_prod'])}  vs S2 {f(b[k]['diff_vs_S2'])}")
        log("G:", json.dumps(v["G"], ensure_ascii=False))
