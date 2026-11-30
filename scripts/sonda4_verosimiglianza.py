"""Sonda 4: likelihood causale della domanda dato il testo (PREREG sonde §3.4, addendum §8; diagnostica/docente).

Definizioni CONGELATE in ``runs/2026-11-28-sonda4/costanti_congelate.json`` prima di qualsiasi numero (``--fase congela``):

* ``L(W,q) = |q|^-1 sum_t log p(q_t | W, sep, q_<t)``, modello Qwen3.5-0.8B a 24 layer congelato (testa tied), bf16,
  teacher forcing, un forward per (finestra, domanda), nessuna risposta, nessuna generazione. ``W`` = i 96 token della
  finestra (id del documento); ``sep+" "+q`` si tokenizza come UNA stringa e i token della domanda sono quelli che
  finiscono oltre ``len(sep)+1`` caratteri (il BPE puo' fondere lo spazio con la prima parola). I logit si calcolano solo
  alle posizioni della domanda (fp32, a blocchi). Batch con padding a destra (sicuro: il modello e' causale e le posizioni
  lette stanno prima del padding).
* Separatori (3, per lingua): ``query`` ("\\n\\nQuery:"), ``domanda`` ("\\n\\nDomanda sul testo precedente:" / "\\n\\nQuestion
  about the text above:"), ``chiede`` ("\\n\\nUna domanda a cui il testo precedente risponde:" / "\\n\\nA question answered by
  the text above:"). Scelta SOLO sul train: massima accuratezza a coppie sui negativi confondibili (neg_bm25 + neg_head insieme,
  escluse le finestre che si sovrappongono alla positiva); parita' -> il primo elencato.
* Accuratezza a coppie: positivo con L piu' alta del negativo (parita' 0,5), per tipo di negativo, con e senza le finestre
  sovrapposte alla positiva (15 neg_bm25, 4 neg_head, 1 neg_casuale), e a parte per bassa sovrapposizione lessicale
  (``sovrapposizione_lessicale`` <= 0,25 tra domanda e finestra positiva: 39% delle coppie).
* ARRESTO: accuratezza <= 50% (stima puntuale) sui negativi confondibili (come sopra) sulla configurazione scelta. Si riporta
  il limite inferiore dell'IC 95% (bootstrap per documento). neg_casuale e neg_altro_doc sono controlli facili e non
  decidono.
* Costo: p50/p95 su 30 domande (dopo riscaldamento, con ``synchronize``) di un forward a 128 candidati (viste di 96 token) +
  domanda; token/s; confronto con 30 ms (riordino, qrhead PREREG §0), 50 ms (stadio 1 a 1M, docs/05) e 600 ms (end-to-end).
  Se supera i budget la lettura e' "solo docente".
* dev1 (solo se passa il train): una volta, configurazione bloccata, stesso protocollo e criterio G della sonda 6
  (``sonda6_dev1``): il punteggio e' ``L`` sulle viste di 96 token; il prior di documento si applica come per il MaxSim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from sonda6_comune import (  # noqa: I001
    NEGATIVI,
    RADICE,
    SOGLIA_BASSA_SOVRAPPOSIZIONE,
    Documenti,
    Log,
    acc_coppia,
    bootstrap_cluster,
    carica_coppie,
    carica_lm,
    fmt,
    guardia_gpu,
    ids_finestra_coppia,
    priorita_letta,
    sovrapposta,
    tied,
    verifica_sha,
)

OUT = RADICE / "runs/2026-11-28-sonda4"
SEPARATORI = {
    "query": {"it": "\n\nQuery:", "en": "\n\nQuery:"},
    "domanda": {"it": "\n\nDomanda sul testo precedente:", "en": "\n\nQuestion about the text above:"},
    "chiede": {"it": "\n\nUna domanda a cui il testo precedente risponde:", "en": "\n\nA question answered by the text above:"},
}
CONFONDIBILI = ("neg_bm25", "neg_head")
BATCH = 128
N_LATENZA = 30
BUDGET_MS = {"riordino_k128_ms": 30.0, "stadio1_1M_ms": 50.0, "end_to_end_ms": 600.0, "prefill_token_s_minimo": 8000}

COSTANTI = {
    "versione": "sonda4-v1",
    "congelato_il": None,
    "formula": "L(W,q) = media_t log p(q_t | W, sep, q_<t); W = 96 token; teacher forcing; nessuna risposta",
    "separatori": SEPARATORI,
    "tokenizzazione": "sep+' '+q in una stringa; token della domanda = quelli con fine > len(sep)+1 caratteri",
    "regola_scelta": "max accuratezza su neg_bm25+neg_head escluse le sovrapposte; parita' -> primo elencato",
    "pareggi": 0.5,
    "arresto": "accuratezza puntuale <= 0,5 sui negativi confondibili (escluse le sovrapposte) della configurazione scelta; "
    "si riporta il limite inferiore IC95 (bootstrap per documento)",
    "bassa_sovrapposizione": SOGLIA_BASSA_SOVRAPPOSIZIONE,
    "latenza": {"n_domande": N_LATENZA, "candidati": 128, "viste_token": 96, "budget": BUDGET_MS},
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


# ---------------------------------------------------------------------------------------- calcolo


def ids_sep_domanda(tok, sep: str, q: str) -> tuple[list[int], int]:
    """Token di ``sep + ' ' + q`` e indice del primo token della domanda (``n_sep``)."""
    q = q.strip()
    testo = sep + " " + q
    enc = tok(testo, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    ends = [e for _, e in enc["offset_mapping"]]
    n_sep = next(i for i, e in enumerate(ends) if e > len(sep) + 1)
    assert 0 < n_sep < len(ids)
    return ids, n_sep


class Verosimiglianza:
    """Punteggio ``L(W,q)`` per batch di finestre con la stessa domanda."""

    def __init__(self, m):
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True  # prodotti bf16 esatti, accumulo fp32
        self.m, self.torch = m, torch
        self.E = m.lm_head.weight.float()

    def punteggi(self, finestre: list[np.ndarray], ids_q: list[int], n_sep: int, blocco_righe: int = 1024) -> np.ndarray:
        torch = self.torch
        nq = len(ids_q) - n_sep
        lens = [len(w) + len(ids_q) for w in finestre]
        T = max(lens)
        x = torch.zeros((len(finestre), T), dtype=torch.long)
        for i, w in enumerate(finestre):
            x[i, : lens[i]] = torch.from_numpy(np.concatenate([w.astype(np.int64), np.asarray(ids_q, dtype=np.int64)]))
        x = x.to("cuda")
        with torch.no_grad():
            h = self.m.model(input_ids=x, use_cache=False).last_hidden_state  # [B, T, 1024], dopo la norma finale
            b_idx, t_idx, tgt = [], [], []
            for i, w in enumerate(finestre):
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
            for a in range(0, len(tgt), blocco_righe):
                lg = hs[a : a + blocco_righe] @ self.E.T
                lp[a : a + blocco_righe] = (lg.gather(1, tgt[a : a + blocco_righe, None])[:, 0] - torch.logsumexp(lg, dim=1))
            somma = torch.zeros(len(finestre), device="cuda").index_add_(0, b_idx, lp)
        return (somma / nq).cpu().numpy()


def punteggi_batch(vero: Verosimiglianza, finestre, ids_q, n_sep, batch: int = BATCH) -> np.ndarray:
    return np.concatenate([vero.punteggi(finestre[a : a + batch], ids_q, n_sep) for a in range(0, len(finestre), batch)])


def controlli_modello(vero: Verosimiglianza, tok, docs: Documenti, righe, meta, log) -> dict:
    """(1) tied; (2) log-prob dal modello (``m(...).logits``) = log-prob del calcolo a blocchi; (3) batch = non batch."""
    import torch

    assert tied(vero.m)
    r = righe[0]
    w = ids_finestra_coppia(docs, meta, r["positivo"])
    wn = ids_finestra_coppia(docs, meta, r["neg_head"])
    ids_q, n_sep = ids_sep_domanda(tok, SEPARATORI["query"][r["lingua"]], r["domanda"])
    # (2) riferimento completo dal modello
    x = torch.tensor([np.concatenate([w.astype(np.int64), np.asarray(ids_q)])], device="cuda")
    with torch.no_grad():
        lg = vero.m(input_ids=x, use_cache=False).logits[0].float()
    lp = torch.log_softmax(lg, -1)
    s = len(w) + n_sep
    ref = float(np.mean([float(lp[p - 1, int(x[0, p])]) for p in range(s, x.shape[1])]))
    mio1 = float(vero.punteggi([w], ids_q, n_sep)[0])
    # (3) batch con 5 finestre e con padding (una finestra accorciata) contro singole
    fin = [w, wn, ids_finestra_coppia(docs, meta, r["neg_casuale"]), w[:70], wn[:40]]
    b = vero.punteggi(fin, ids_q, n_sep)
    singoli = np.array([vero.punteggi([f], ids_q, n_sep)[0] for f in fin])
    out = {
        "tied": True,
        "riferimento_modello": ref,
        "mio": mio1,
        "scarto_riferimento": abs(ref - mio1),
        "scarto_max_batch_vs_singolo": float(np.abs(b - singoli).max()),
    }
    log("controllo modello:", json.dumps(out))
    assert out["scarto_riferimento"] < 0.02 and out["scarto_max_batch_vs_singolo"] < 0.03, out
    return out


# ---------------------------------------------------------------------------------------- fasi


def congela() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "costanti_congelate.json"
    if f.is_file():
        raise SystemExit("costanti_congelate.json esiste gia'")
    c = dict(COSTANTI)
    c["congelato_il"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    c["sha256_coppie"] = verifica_sha()
    f.write_text(json.dumps(c, ensure_ascii=False, indent=1), "utf-8")
    print("scritto", f)


def verifica_congelate() -> dict:
    f = OUT / "costanti_congelate.json"
    if not f.is_file():
        raise SystemExit("costanti_congelate.json assente: prima --fase congela")
    c = json.loads(f.read_text("utf-8"))
    for k, v in COSTANTI.items():
        if k != "congelato_il" and json.loads(json.dumps(v, ensure_ascii=False)) != c[k]:
            raise SystemExit(f"costante '{k}' diversa da quella congelata")
    return c


def fase_train() -> None:
    log = Log(OUT / "log_train.txt")
    verifica_congelate()
    log("costanti verificate; priorita' processo (letta):", priorita_letta())
    guardia_gpu("sonda4_verosimiglianza")
    righe, meta = carica_coppie()
    log(f"coppie {len(righe)} (SHA ok)")
    m, tok = carica_lm()
    vero = Verosimiglianza(m)
    docs = Documenti(tok)
    ctl = controlli_modello(vero, tok, docs, righe, meta, log)
    ov = {n: np.array([sovrapposta(r[n], r["positivo"]) if n != "neg_altro_doc" else False for r in righe]) for n in NEGATIVI}
    nulli = {n: np.array([r[n] is None for r in righe]) for n in NEGATIVI}
    log("sovrapposte:", {n: int(v.sum()) for n, v in ov.items()}, "| nulli:", {n: int(v.sum()) for n, v in nulli.items()})
    cluster = np.array([r["doc_id"] for r in righe])
    # finestre
    fin = []
    for r in righe:
        d = {"pos": ids_finestra_coppia(docs, meta, r["positivo"])}
        for n in NEGATIVI:
            d[n] = None if r[n] is None else ids_finestra_coppia(docs, meta, r[n])
        fin.append(d)

    acc = {}
    punteggi_tutti = {}
    t0 = time.perf_counter()
    for sn in SEPARATORI:
        a = {n: np.full(len(righe), np.nan) for n in NEGATIVI}
        sc = np.full((len(righe), 5), np.nan)
        for qi, r in enumerate(righe):
            ids_q, n_sep = ids_sep_domanda(tok, SEPARATORI[sn][r["lingua"]], r["domanda"])
            nomi = ["pos"] + [n for n in NEGATIVI if fin[qi][n] is not None]
            s = punteggi_batch(vero, [fin[qi][n] for n in nomi], ids_q, n_sep)
            d = dict(zip(nomi, s, strict=True))
            sc[qi, 0] = d["pos"]
            for j, n in enumerate(NEGATIVI):
                if n in d:
                    a[n][qi] = float(acc_coppia(d["pos"], d[n]))
                    sc[qi, 1 + j] = d[n]
        acc[sn] = a
        punteggi_tutti[sn] = sc
        log(f"separatore {sn} fatto ({time.perf_counter() - t0:.0f}s)")

    def ok(n, escludi):
        mk = ~nulli[n]
        if escludi:
            mk = mk & ~ov[n]
        return mk

    def pool(a, tipi, escludi=True, extra=None):
        vs, cs = [], []
        for n in tipi:
            mk = ok(n, escludi and n != "neg_altro_doc")
            if extra is not None:
                mk = mk & extra
            vs.append(a[n][mk])
            cs.append(cluster[mk])
        return np.concatenate(vs), np.concatenate(cs)

    tab = {sn: float(pool(acc[sn], CONFONDIBILI)[0].mean()) for sn in SEPARATORI}
    scelto = max(tab, key=lambda k: (round(tab[k], 12), -list(tab).index(k)))
    scelta = {
        "scelto": scelto,
        "regola": COSTANTI["regola_scelta"],
        "accuratezza_confondibili_per_separatore": {k: round(v, 4) for k, v in tab.items()},
        "sha256_coppie": verifica_sha(),
        "n_coppie": len(righe),
        "scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (OUT / "scelta_sonda4.json").write_text(json.dumps(scelta, ensure_ascii=False, indent=1), "utf-8")
    log("SCELTA:", json.dumps(scelta, ensure_ascii=False))

    sov = np.array([r["sovrapposizione_lessicale"] for r in righe])
    bassa = sov <= SOGLIA_BASSA_SOVRAPPOSIZIONE
    sottoinsiemi = {
        "tutte": np.ones(len(righe), bool),
        "bassa_sovrapposizione": bassa,
        "alta_sovrapposizione": ~bassa,
        "it": np.array([r["lingua"] == "it" for r in righe]),
        "en": np.array([r["lingua"] == "en" for r in righe]),
        "puntuale": np.array([r["tipo"] == "puntuale" for r in righe]),
        "tabella": np.array([r["tipo"] == "tabella" for r in righe]),
    }
    out = {"controllo_modello": ctl, "scelta": scelta, "separatori": {}, "dettagli_separatore_scelto": {}}
    for sn in SEPARATORI:
        b = {}
        for tipo in NEGATIVI + ("confondibili",):
            tipi = CONFONDIBILI if tipo == "confondibili" else (tipo,)
            for escl in (False, True):
                if tipo == "neg_altro_doc" and escl:
                    continue
                v, c = pool(acc[sn], tipi, escl)
                b[f"{tipo}|{'senza_sovrapposte' if escl else 'tutte'}"] = {"n": int(len(v)), "acc": bootstrap_cluster(v, c)}
        out["separatori"][sn] = b
    for nome, extra in sottoinsiemi.items():
        d = {}
        for tipo in NEGATIVI + ("confondibili",):
            tipi = CONFONDIBILI if tipo == "confondibili" else (tipo,)
            v, c = pool(acc[scelto], tipi, True, extra)
            d[tipo] = {"n": int(len(v)), "acc": bootstrap_cluster(v, c)}
        out["dettagli_separatore_scelto"][nome] = d
    # statistica descrittiva del punteggio
    sc = punteggi_tutti[scelto]
    out["L_media"] = {"positivo": float(np.nanmean(sc[:, 0])), **{n: float(np.nanmean(sc[:, 1 + j])) for j, n in enumerate(NEGATIVI)}}
    b = out["separatori"][scelto]["confondibili|senza_sovrapposte"]["acc"]
    out["arresto"] = {
        "regola": COSTANTI["arresto"],
        "accuratezza": b,
        "arresto_scattato": bool(b[0] <= 0.5),
        "limite_inferiore_gt_50": bool(b[1] > 0.5),
    }
    # costo
    out["latenza"] = latenza(vero, tok, docs, righe, meta, fin, scelto, log)
    out["sha256_coppie"] = verifica_sha()
    out["priorita_processo_riletta"] = priorita_letta()
    np.savez_compressed(OUT / "punteggi_train.npz", **{f"L_{k}": v for k, v in punteggi_tutti.items()}, qid=np.array([r["qid"] for r in righe]))
    (OUT / "risultati_train.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    stampa_train(out, log)


def latenza(vero: Verosimiglianza, tok, docs, righe, meta, fin, scelto: str, log, n: int = N_LATENZA) -> dict:
    """Costo reale: forward di 128 candidati (viste di 96 token) + domanda, p50/p95 su ``n`` domande (dopo riscaldamento)."""
    import torch

    # 128 finestre da 96 token reali (positivi e negativi delle coppie)
    pool_f = [f for d in fin for f in d.values() if f is not None]
    ms, tokens = [], 0
    for i, r in enumerate(righe[: n + 3]):
        ids_q, n_sep = ids_sep_domanda(tok, SEPARATORI[scelto][r["lingua"]], r["domanda"])
        cand = [pool_f[(i * 7 + j) % len(pool_f)] for j in range(128)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        vero.punteggi(cand, ids_q, n_sep)  # un solo batch da 128
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= 3:
            ms.append(1e3 * dt)
            tokens = 128 * (96 + len(ids_q))
    ms_a = np.array(ms)
    p50, p95 = float(np.percentile(ms_a, 50)), float(np.percentile(ms_a, 95))
    res = {
        "n_domande": len(ms),
        "candidati": 128,
        "token_per_domanda": tokens,
        "ms_p50": round(p50, 1),
        "ms_p95": round(p95, 1),
        "token_al_secondo_p50": round(tokens / (p50 / 1e3)),
        "supera_riordino_30ms": bool(p50 > BUDGET_MS["riordino_k128_ms"]),
        "supera_end_to_end_600ms_da_solo": bool(p95 > BUDGET_MS["end_to_end_ms"]),
        "supera_8k_token_s": bool(tokens / (p50 / 1e3) < BUDGET_MS["prefill_token_s_minimo"]),
        "nota": "forward completo a 24 layer (torch fallback per DeltaNet: fla/causal_conv1d non installati) di 128 sequenze "
        "[finestra 96 + sep + domanda], batch unico, GPU libera; esclude la generazione dei candidati (~45 ms a 1M, docs/14 §4)",
    }
    res["lettura"] = "solo docente" if (res["supera_riordino_30ms"] or res["supera_end_to_end_600ms_da_solo"]) else "servibile come secondo stadio"
    log("LATENZA:", json.dumps(res, ensure_ascii=False))
    return res


def stampa_train(out: dict, log: Log) -> None:
    log("\n=== SONDA 4, train: accuratezza a coppie (L piu' alta del positivo), IC95 per documento ===")
    for sn, b in out["separatori"].items():
        for chiave, v in b.items():
            log(f"{sn:8s} {chiave:36s} n={v['n']:4d} acc {fmt(v['acc'])}")
    log("\ndettagli separatore scelto (escluse le sovrapposte):")
    for nome, d in out["dettagli_separatore_scelto"].items():
        log(f"{nome:24s} " + " | ".join(f"{t.replace('neg_', '')} {fmt(v['acc'])} (n={v['n']})" for t, v in d.items()))
    log("L media:", json.dumps(out["L_media"]))
    log("SCELTA:", out["scelta"]["scelto"])
    log("ARRESTO:", json.dumps(out["arresto"], ensure_ascii=False, default=float))


def fase_dev1() -> None:
    import sonda6_dev1 as DV

    verifica_congelate()
    sc_path = OUT / "scelta_sonda4.json"
    rt = OUT / "risultati_train.json"
    if not sc_path.is_file() or not rt.is_file():
        raise SystemExit("scelta_sonda4.json / risultati_train.json assenti: prima la fase train")
    if json.loads(rt.read_text("utf-8"))["arresto"]["arresto_scattato"]:
        raise SystemExit("arresto scattato sul train: dev1 non si esegue")
    if (OUT / "risultati_dev1.json").is_file():
        raise SystemExit("dev1 si guarda UNA volta: risultati_dev1.json esiste gia'")
    scelta = json.loads(sc_path.read_text("utf-8"))
    sn = scelta["scelto"]
    log = Log(OUT / "log_dev1.txt")
    log("configurazione bloccata:", json.dumps(scelta, ensure_ascii=False), "| priorita':", priorita_letta())
    guardia_gpu("sonda4_verosimiglianza")
    m, tok = carica_lm()
    vero = Verosimiglianza(m)
    t_ini = time.perf_counter()

    def score_fn(qid, q, lingua, ids_list):
        ids_q, n_sep = ids_sep_domanda(tok, SEPARATORI[sn][lingua], q)
        return punteggi_batch(vero, ids_list, ids_q, n_sep)

    punteggi = DV.fase_punteggi(OUT, "sonda4", score_fn, tok, log)
    log(f"punteggi dev1 calcolati in {time.perf_counter() - t_ini:.0f}s")
    ris = DV.fase_riordini(OUT, "sonda 4 (likelihood)", punteggi, tok, log)
    ris["scelta"] = scelta
    ris["priorita_processo_riletta"] = priorita_letta()
    (OUT / "risultati_dev1.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1, default=float), "utf-8")
    (OUT / "dev1_guardato.json").write_text(
        json.dumps({"scritto": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scelta_sha256": hashlib.sha256(sc_path.read_bytes()).hexdigest()}, indent=1),
        "utf-8",
    )
    DV.stampa(ris, log)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fase", choices=("congela", "train", "dev1"), required=True)
    a = p.parse_args(argv)
    {"congela": congela, "train": fase_train, "dev1": fase_dev1}[a.fase]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
