"""Sonda 6, diagnostica POST-HOC (descrittiva, non decide nulla): che cosa sono i termini nuovi della configurazione scelta?

Sulle 300 domande di train, configurazione bloccata in ``scelta_sonda6.json``: quota di termini nuovi che sono varianti
morfologiche di una parola della domanda (prefisso comune >= 4 lettere), quota non latina, e accuratezza a coppie
(peso idf, negativi confondibili senza sovrapposte) con tutti i termini contro i soli termini NON varianti, con
lo stesso controllo appaiato per frequenza (le estrazioni di controllo si ripetono sui soli termini rimasti).
Nessun numero di dev1. Scrive ``runs/2026-11-28-sonda6/diagnosi_termini.json``.
"""

from __future__ import annotations

import json

import numpy as np

from sonda6_comune import (
    NEGATIVI,
    Documenti,
    Log,
    acc_coppia,
    bootstrap_cluster,
    carica_coppie,
    fmt,
    guardia_gpu,
    ids_finestra_coppia,
    sovrapposta,
)
from sonda6_logit_lens import (
    CONFIDONDIBILI,
    OUT,
    SEME_CONTROLLO,
    SUFFISSI,
    Lente,
    esclusi_domanda,
    estrai_controlli,
    idf_lingua,
    parole,
    popolazioni_controllo,
    prepara,
    punteggio_finestra,
    termini_della_finestra,
    top_termini,
)


def e_variante(termine: str, parole_q: list[str]) -> bool:
    return any(len(w) >= 4 and len(termine) >= 4 and (termine[:4] == w[:4]) for w in parole_q)


def non_latino(s: str) -> bool:
    return any(ord(c) > 0x024F for c in s)


def main() -> None:
    import torch

    log = Log(OUT / "log_diagnosi_termini.txt")
    sc = json.loads((OUT / "scelta_sonda6.json").read_text("utf-8"))
    sfx_nome, layer = sc["suffisso"], sc["layer"]
    guardia_gpu("sonda6_diagnosi_termini")
    righe, meta = carica_coppie()
    m, tok, nid, nomi, indice, docs, df, n_doc = prepara(log)
    lente = Lente(m, tok)
    nid_t = torch.from_numpy(nid).to("cuda").long()
    idf = {lg: idf_lingua(df[lg], n_doc[lg]) for lg in df}
    pop = popolazioni_controllo(df)
    base = {}
    stat = {"n_termini": 0, "varianti": 0, "non_latini": 0, "assenti_nel_training_della_lingua": 0}
    vals = {k: [] for k in ("tutti_nuovi", "tutti_ctrl", "senza_varianti_nuovi", "senza_varianti_ctrl")}
    cl = []
    for qi, r in enumerate(righe):
        lg, q = r["lingua"], r["domanda"].strip()
        sfx = SUFFISSI[sfx_nome][lg]
        if (sfx_nome, lg) not in base:
            hb = lente.forward(tok(sfx, add_special_tokens=False)["input_ids"])
            base[(sfx_nome, lg)] = {ly: lente.logit(hb[ly]) for ly in ("L12", "finale")}
        hh = lente.forward(tok(q + sfx, add_special_tokens=False)["input_ids"])
        delta = lente.logit(hh[layer]) - base[(sfx_nome, lg)][layer]
        escl = esclusi_domanda(tok, q, nid, indice)
        term = top_termini(delta, nid_t, torch.from_numpy(escl).to("cuda").long())
        pq = parole(q)
        var = np.array([e_variante(nomi[t], pq) for t in term])
        stat["n_termini"] += len(term)
        stat["varianti"] += int(var.sum())
        stat["non_latini"] += sum(non_latino(nomi[t]) for t in term)
        stat["assenti_nel_training_della_lingua"] += int((df[lg][term] == 0).sum())
        rng = np.random.default_rng(int.from_bytes(f"{SEME_CONTROLLO}:{r['qid']}:diag".encode(), "little") % (2**63))
        sets = {"tutti": term, "senza_varianti": term[~var]}
        pos = termini_della_finestra(ids_finestra_coppia(docs, meta, r["positivo"]), nid)
        a = {k: [] for k in vals}
        for nome, T in sets.items():
            if len(T) == 0:
                continue
            ctrl = estrai_controlli(rng, T, df[lg], pop[lg], escl)
            for n in CONFIDONDIBILI:
                w = r[n]
                if w is None or sovrapposta(w, r["positivo"]):
                    continue
                neg = termini_della_finestra(ids_finestra_coppia(docs, meta, w), nid)
                s_p, s_n = punteggio_finestra(T, pos, idf[lg]), punteggio_finestra(T, neg, idf[lg])
                c_p, c_n = punteggio_finestra(ctrl, pos, idf[lg]), punteggio_finestra(ctrl, neg, idf[lg])
                key = "tutti" if nome == "tutti" else "senza_varianti"
                vals[f"{key}_nuovi"].append((float(acc_coppia(s_p, s_n)), r["doc_id"]))
                vals[f"{key}_ctrl"].append((float(acc_coppia(c_p, c_n).mean()), r["doc_id"]))
    out = {"configurazione": sc["scelto"], "descrizione_termini": {k: v for k, v in stat.items()}}
    out["descrizione_termini"]["quota_varianti"] = stat["varianti"] / stat["n_termini"]
    out["descrizione_termini"]["quota_non_latini"] = stat["non_latini"] / stat["n_termini"]
    out["descrizione_termini"]["quota_assenti_nel_training_della_lingua"] = stat["assenti_nel_training_della_lingua"] / stat["n_termini"]
    for key in ("tutti", "senza_varianti"):
        n_ = np.array([v for v, _ in vals[f"{key}_nuovi"]])
        c_ = np.array([v for v, _ in vals[f"{key}_ctrl"]])
        cl_ = np.array([d for _, d in vals[f"{key}_nuovi"]])
        out[key] = {"n": int(len(n_)), "nuovi": bootstrap_cluster(n_, cl_), "controllo": bootstrap_cluster(c_, cl_, seed=1), "delta": bootstrap_cluster(n_ - c_, cl_, seed=2)}
        log(f"{key:15s} n={len(n_)} nuovi {fmt(out[key]['nuovi'])} ctrl {fmt(out[key]['controllo'])} delta {fmt(out[key]['delta'])}")
    log(json.dumps(out["descrizione_termini"]))
    (OUT / "diagnosi_termini.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")


if __name__ == "__main__":
    main()
