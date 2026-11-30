"""Analisi offline dei dump dei candidati (solo CPU, nessun torch, nessuna GPU).

Legge ``runs/2026-11-26-<dump>/candidati.jsonl`` + ``meta.json`` (prodotti da
``scripts/dump_candidati.py``) e, per ogni dump:

  A) controllo: la lista RRF salvata si riproduce con ``rrf_pesato`` (pesi 1:1, k=60, head[:150]
     e bm25[:400]) e le metriche coincidono con quelle di ``ar.train.eval_rapida``;
  B) tassonomia dei miss a 2K e a 12K (perche' l'oro non e' nei token restituiti);
  C) varianti di fusione (pesi, k, lunghezze) ed espansione delle finestre restituite;
  D) validazione a 2 blocchi di documenti, con guadagno vs V0 e bootstrap a cluster per documento;
  E) V7: rapporto di pesi head:bm25 per tipo, scelto sul blocco opposto (stima out-of-fold);
  F) regola di stop sul guadagno massimo a 2K.

Output: ``<out>/risultati.json`` (un blocco per dump) e riepilogo stampato in tabelle di testo.

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/analisi_dump.py --dump dump-p2r1-w32k dump-lunadev-w32k
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402

DATA_RUN = "2026-11-26"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI_BUDGET = [E._nome_budget(b) for b in BUDGETS]  # 1K 2K 4K 8K 12K
IB2K, IB12K = 1, 4  # indici di 2K e 12K in BUDGETS
SOGLIA = E.SOGLIA_COPERTURA
DIST_RESTITUITO_VICINO = 400  # caratteri: soglia della categoria 1
RANGO_LISTA_LUNGA = 1000  # picchi della head / finestre diagnostiche della categoria 3-5

# Varianti di fusione: pesi (head, bm25), k, lunghezza head, lunghezza bm25.
VARIANTI_RRF = {
    "V0": dict(pesi=(1.0, 1.0), k=60, nh=150, nb=400),
    "V1": dict(pesi=(1.0, 0.5), k=60, nh=150, nb=400),
    "V2": dict(pesi=(1.0, 2.0), k=60, nh=150, nb=400),
    "V3": dict(pesi=(1.0, 1.0), k=30, nh=150, nb=400),
    "V4": dict(pesi=(1.0, 1.0), k=120, nh=150, nb=400),
    "V5": dict(pesi=(1.0, 1.0), k=60, nh=400, nb=400),
    "V6": dict(pesi=(1.0, 1.0), k=60, nh=150, nb=100),
}
# Espansioni della lista restituita di V0: (indietro, avanti) in token, prima di applica_budget.
ESPANSIONI = {
    "X1": (0, 48),
    "X2": (0, 96),
    "X3": (24, 48),
    "X4": (48, 48),
    "X5": (0, 192),
}
# Spostamenti della head (token), BM25 invariato: S = rrf_pesato 1:1 k=60 su head[:150] spostata
# e bm25[:400]. Le finestre tengono la lunghezza (budget invariato).
SPOSTAMENTI_HEAD = {"S1": 16, "S2": 32, "S3": -16}
# Famiglie PRE-REGISTRATE (coordinatore). R1: BM25 riordinata col prior di documento. R2 e R2b:
# routing dalla head sul prior di documento (R2b toglie prima il prior BM25). G1: head del dump
# con raggio NMS 48, head[:300]. INFO_G1: head[:150] e head[:400] dello stesso dump, solo info.
FAMIGLIE = {"R1": ["R1"], "R2": ["R2", "R2b"], "G1": ["G1"]}
INFO_G1 = ["G1i150", "G1i400"]
# Righe calcolate per domanda (cov/ntok): la lista salvata nel dump, V0..V6, X1..X5, S1..S3,
# famiglie R1/R2/R2b/G1 e info G1 (le righe G1 sono vuote se manca il dump G1).
NOMI_CALCOLATI = [
    "SALVATA", *VARIANTI_RRF, *ESPANSIONI, *SPOSTAMENTI_HEAD,
    "R1", "R2", "R2b", "G1", *INFO_G1,
]
ORDINE_VARIANTI = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", *ESPANSIONI, *SPOSTAMENTI_HEAD]
DESCRIZIONI = {
    "V0": "baseline RRF 1:1 k=60 head[:150] bm25[:400]",
    "V1": "pesi head:bm25 = 1:0.5",
    "V2": "pesi head:bm25 = 1:2",
    "V3": "k=30",
    "V4": "k=120",
    "V5": "head[:400]",
    "V6": "bm25[:100]",
    "V7": "pesi per tipo (out-of-fold)",
    "X1": "espansione indietro 0, avanti 48",
    "X2": "espansione indietro 0, avanti 96",
    "X3": "espansione indietro 24, avanti 48",
    "X4": "espansione indietro 48, avanti 48",
    "X5": "espansione indietro 0, avanti 192",
    "S1": "head[:150] +16 token, RRF 1:1 k=60, BM25 invariato",
    "S2": "head[:150] +32 token, RRF 1:1 k=60, BM25 invariato",
    "S3": "head[:150] -16 token (controllo negativo), RRF 1:1 k=60",
    "R1": "BM25[:400] riordinata con score + 0.5*std*lp[doc], RRF 1:1 k=60, head[:150] invariata",
    "R2": "head[:150] riordinata con v + 0.5*sig*lpH[doc] (routing dalla head), BM25 invariata",
    "R2b": "come R2, ma il prior BM25 tolto prima: (v-0.5*sig*lp) + 0.5*sig*lpH",
    "G1": "dump NMS 48: head[:300] del dump G1, BM25 invariata, RRF 1:1 k=60",
    "G1i150": "info: head[:150] del dump G1 (NMS 48), RRF 1:1 k=60",
    "G1i400": "info: head[:400] del dump G1 (NMS 48), RRF 1:1 k=60",
}
# Rapporti di V7 (pesi head:bm25 come nella notazione dello spec) e la variante che li realizza.
# L'ordine e' anche la priorita' nei pareggi: vince 1:1.
RAPPORTI_V7 = [("1:1", "V0"), ("1:2", "V2"), ("1:0.5", "V1")]

CATEGORIE = [
    "1_tra_i_restituiti_quasi",
    "2_candidato_non_restituito",
    "3_oro_fuori_candidati_head_ok",
    "4_oro_fuori_candidati_bm25_ok",
    "5_entrambi_deboli",
    "6_altro",
]


@dataclass
class Corpo:
    """Quanto basta a ``E.applica_budget`` e ``E.copertura_oro`` (``limiti`` e ``offsets``)."""

    limiti: np.ndarray  # int64 [n_doc + 1]
    offsets: list  # per documento, int32 [N, 2] in caratteri


_CTX: Corpo | None = None


def _imposta_contesto(corpo: Corpo) -> None:
    global _CTX
    _CTX = corpo


# ---------------------------------------------------------------------------
# RRF pesata, vettorizzata. Stessa somma (stesso ordine), stesso ordinamento e stessa
# deduplicazione di scripts/diagnosi_indexer.rrf, con pesi per lista.
# ---------------------------------------------------------------------------


def rrf_pesato(
    liste: list[np.ndarray], pesi: tuple[float, ...], k: int = 60, n_out: int = 400
) -> np.ndarray:
    """RRF pesata su liste di finestre ``[doc, a, b]`` (int64, ordine di rango).

    Ogni finestra riceve, per ogni lista ``j``, ``pesi[j] / (k + rango)`` della finestra meglio
    classificata della lista che la sovrappone (la propria lista usa il proprio rango).
    Ordine: punteggio decrescente, a parita' lista di indice piu' basso, poi rango. Niente
    duplicati esatti (si tiene la prima occorrenza). Restituisce ``[<=n_out, 3]`` int64.
    """
    lunghezze = [len(L) for L in liste]
    if sum(lunghezze) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    I = np.concatenate([L.reshape(-1, 3) for L in liste], axis=0)
    li = np.concatenate([np.full(n, j, dtype=np.int64) for j, n in enumerate(lunghezze)])
    ri = np.concatenate([np.arange(n, dtype=np.int64) for n in lunghezze])
    s = np.zeros(len(I), dtype=np.float64)
    Id, Ia, Ib = I[:, 0:1], I[:, 1:2], I[:, 2:3]
    for lj, A in enumerate(liste):
        if len(A) == 0:
            continue
        A = A.reshape(-1, 3)
        sovrappone = (Id == A[None, :, 0]) & (A[None, :, 1] < Ib) & (A[None, :, 2] > Ia)
        primo = sovrappone.argmax(axis=1)
        ha = sovrappone.any(axis=1)
        termine_altrui = np.where(ha, 1.0 / (k + primo + 1), 0.0)
        termine = np.where(li == lj, 1.0 / (k + ri + 1), termine_altrui)
        s += pesi[lj] * termine
    ordine = np.lexsort((ri, li, -s))
    ordinate = I[ordine]
    _, prime = np.unique(ordinate, axis=0, return_index=True)
    tenute = np.sort(prime)[:n_out]
    return ordinate[tenute]


def espandi(L: np.ndarray, indietro: int, avanti: int, limiti: np.ndarray) -> np.ndarray:
    """Ogni finestra ``[a, b)`` diventa ``[max(inizio doc, a-indietro), min(fine doc, b+avanti))``.

    L'ordine di rango resta quello della lista di partenza.
    """
    d = L[:, 0]
    a = np.maximum(limiti[d], L[:, 1] - indietro)
    b = np.minimum(limiti[d + 1], L[:, 2] + avanti)
    return np.stack([d, a, b], axis=1).astype(np.int64)


def sposta_finestre(L: np.ndarray, spostamento: int, limiti: np.ndarray) -> np.ndarray:
    """Finestre ``[a, b)`` spostate di ``spostamento`` token, tagliate ai limiti del documento.

    La lunghezza resta quella di partenza (96 quando possibile): ``a`` sta in
    ``[inizio doc, fine doc - lunghezza]``, come in ``scegli_finestre``. Ordine invariato.
    """
    L = np.asarray(L, dtype=np.int64).reshape(-1, 3)
    d, a, b = L[:, 0], L[:, 1], L[:, 2]
    lung = b - a
    s, e = limiti[d], limiti[d + 1]
    a2 = np.minimum(np.maximum(a + spostamento, s), np.maximum(s, e - lung))
    b2 = np.minimum(a2 + lung, e)
    return np.stack([d, a2, b2], axis=1).astype(np.int64)


def distanza_oro(corpo: Corpo, finestre: np.ndarray, di: int, cs: int, ce: int) -> int | None:
    """Stessa definizione di ``_distanza_oro`` in scripts/dump_candidati.py: distanza minima in
    caratteri fra lo span oro ``[cs, ce)`` e le finestre del documento ``di``; None se nessuna."""
    off = corpo.offsets[di]
    s = int(corpo.limiti[di])
    dist = None
    for d, a, b in np.asarray(finestre, dtype=np.int64).reshape(-1, 3).tolist():
        if d != di:
            continue
        c0 = int(off[a - s, 0])
        c1 = int(off[b - s - 1, 1])
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def riordina_bm25_prior(bm: np.ndarray, punteggi: np.ndarray, lp: np.ndarray) -> np.ndarray:
    """R1: lista BM25 riordinata per ``score + 0.5 * std(score) * lp[doc]``.

    ``std`` e' campionaria (ddof=1), come ``sig`` del dump (torch.std). ``lp`` e' il log-prior
    per documento nell'ordine di ``doc_ids``; ``bm[:, 0]`` e' l'indice del documento.
    """
    if len(punteggi) == 0:
        return bm
    sd = float(np.std(punteggi, ddof=1)) if len(punteggi) > 1 else 0.0
    nuovo = punteggi + 0.5 * sd * lp[bm[:, 0]]
    return bm[np.argsort(-nuovo, kind="stable")]


def routing_head(hd: np.ndarray, hv: np.ndarray, lp: np.ndarray, sig: float):
    """Per R2: ``(grezzo, lpH)``.

    ``grezzo = v - 0.5*sig*lp[doc]`` per picco (la head senza il prior BM25). Per documento:
    ``sm`` = media dei 3 migliori grezzi del documento (o tutti, se meno di 3); se il documento non
    ha picchi nella lista, ``min(grezzo) - sig``. ``lpH`` = log_softmax su tutti i documenti di
    ``sm / sig``.
    """
    d = hd[:, 0]
    grezzo = hv - 0.5 * sig * lp[d]
    minimo = float(grezzo.min()) - sig if len(grezzo) else -sig
    sm = np.empty(len(lp), dtype=np.float64)
    for doc in range(len(lp)):
        vals = grezzo[d == doc]
        sm[doc] = np.sort(vals)[::-1][:3].mean() if len(vals) else minimo
    x = sm / sig
    m = x.max()
    lpH = x - (m + np.log(np.exp(x - m).sum()))
    return grezzo, lpH


# ---------------------------------------------------------------------------
# calcolo per domanda (eseguito in processi separati)
# ---------------------------------------------------------------------------


def _calcola_domanda(p: dict) -> dict:
    corpo = _CTX
    di = p["di"]
    spans = [(p["cs"], p["ce"])]
    liste: dict[str, np.ndarray] = {"SALVATA": p["salvata"]}
    for nome, par in VARIANTI_RRF.items():
        liste[nome] = rrf_pesato(
            [p["head"][: par["nh"]], p["bm25"][: par["nb"]]], par["pesi"], par["k"]
        )
    v0 = liste["V0"]
    for nome, (indietro, avanti) in ESPANSIONI.items():
        liste[nome] = espandi(v0, indietro, avanti, corpo.limiti)
    for nome, spostamento in SPOSTAMENTI_HEAD.items():
        liste[nome] = rrf_pesato(
            [sposta_finestre(p["head"][:150], spostamento, corpo.limiti), p["bm25"][:400]],
            (1.0, 1.0),
            60,
        )

    # famiglie pre-registrate: R1 (BM25 con prior), R2/R2b (routing dalla head), G1 (dump NMS 48)
    lp, sig, hv = p["lp"], p["sig"], p["head_v"]
    bm = p["bm25"][:400]
    liste["R1"] = rrf_pesato(
        [p["head"][:150], riordina_bm25_prior(bm, p["bm25_s"][:400], lp)], (1.0, 1.0), 60
    )
    grezzo, lpH = routing_head(p["head"], hv, lp, sig)
    hd150 = p["head"][:150]
    for nome, sorgente in (("R2", hv), ("R2b", grezzo)):
        v_pr = sorgente[:150] + 0.5 * sig * lpH[hd150[:, 0]]
        liste[nome] = rrf_pesato([hd150[np.argsort(-v_pr, kind="stable")], bm], (1.0, 1.0), 60)
    hg = p.get("head_g1")
    if hg is not None:
        liste["G1"] = rrf_pesato([hg[:300], bm], (1.0, 1.0), 60)
        liste["G1i150"] = rrf_pesato([hg[:150], bm], (1.0, 1.0), 60)
        liste["G1i400"] = rrf_pesato([hg[:400], bm], (1.0, 1.0), 60)
    else:
        for nome in ["G1", *INFO_G1]:
            liste[nome] = np.zeros((0, 3), dtype=np.int64)

    cov = np.zeros((len(NOMI_CALCOLATI), len(BUDGETS)), dtype=np.float64)
    ntok = np.zeros((len(NOMI_CALCOLATI), len(BUDGETS)), dtype=np.int64)
    for i, nome in enumerate(NOMI_CALCOLATI):
        finestre = [tuple(x) for x in liste[nome].tolist()]
        for j, budget in enumerate(BUDGETS):
            iv = E.applica_budget(finestre, budget)
            cov[i, j] = E.copertura_oro(iv, corpo, di, spans)
            ntok[i, j] = sum(y - x for _, x, y in iv)

    salvata = p["salvata"]
    stessa_forma = v0.shape == salvata.shape
    primo_diverso = -2
    if stessa_forma:
        diversi = np.flatnonzero(np.any(v0 != salvata, axis=1))
        primo_diverso = int(diversi[0]) if diversi.size else -1
    # diagnostica per la tassonomia: distanze ricalcolate (validate sul dump) e, per le varianti S,
    # il rango del primo spostamento che sovrappone l'oro nella head spostata (400 picchi)
    cs, ce = spans[0]
    tax = {}
    for nome in ["SALVATA", *SPOSTAMENTI_HEAD]:
        lst = liste[nome]
        ritorno = np.asarray(
            E.applica_budget([tuple(x) for x in lst.tolist()], 2048), dtype=np.int64
        ).reshape(-1, 3)
        voce = {
            "dist_cand_rrf": distanza_oro(corpo, lst, di, cs, ce),
            "dist_ret_2K": distanza_oro(corpo, ritorno, di, cs, ce),
            "head_rango": None,
        }
        if nome in SPOSTAMENTI_HEAD:
            testa = sposta_finestre(p["head"], SPOSTAMENTI_HEAD[nome], corpo.limiti)
            for i, (d, a, b) in enumerate(testa.tolist(), 1):
                if E.copertura_oro([(d, a, b)], corpo, di, spans) > 0:
                    voce["head_rango"] = i
                    break
        tax[nome] = voce

    # token nuovi e finestre entro 12K della sola head (per la famiglia G1)
    info = {}
    iv = E.applica_budget([tuple(x) for x in p["head"][:150].tolist()], BUDGETS[-1])
    info["base150"] = [len(iv), sum(y - x for _, x, y in iv)]
    if hg is not None:
        iv = E.applica_budget([tuple(x) for x in hg[:300].tolist()], BUDGETS[-1])
        info["g1_300"] = [len(iv), sum(y - x for _, x, y in iv)]

    return {
        "cov": cov,
        "ntok": ntok,
        "uguale": bool(primo_diverso == -1),
        "primo_diverso": primo_diverso,
        "n_v0": int(len(v0)),
        "n_salvata": int(len(salvata)),
        "tax": tax,
        "info": info,
    }


# ---------------------------------------------------------------------------
# caricamento del dump
# ---------------------------------------------------------------------------


def cartella_dump(nome: str) -> Path:
    c = RADICE / "runs" / f"{DATA_RUN}-{nome}"
    if c.is_dir():
        return c
    if Path(nome).is_dir():
        return Path(nome)
    raise SystemExit(f"dump non trovato: {c}")


def _finestre_arr(lista: list) -> np.ndarray:
    """``[[doc, a, b, ...], ...]`` del jsonl -> int64 [n, 3]."""
    if not lista:
        return np.zeros((0, 3), dtype=np.int64)
    return np.array([[w[0], w[1], w[2]] for w in lista], dtype=np.int64)


def carica_dump(cart: Path):
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    doc_ids = meta["doc_ids"]
    limiti = np.asarray(meta["limiti"], dtype=np.int64)
    offsets = [H.leggi_offsets(meta["hidden_dir"], d) for d in doc_ids]
    for i, off in enumerate(offsets):
        if len(off) != limiti[i + 1] - limiti[i]:
            raise SystemExit(f"{doc_ids[i]}: offsets ({len(off)}) != limiti del meta")
    corpo = Corpo(limiti=limiti, offsets=offsets)

    payload: list[dict] = []
    diag: list[dict] = []
    with (cart / "candidati.jsonl").open(encoding="utf-8") as f:
        for riga in f:
            if not riga.strip():
                continue
            r = json.loads(riga)
            di = int(r["di"])
            if doc_ids[di] != r["doc_id"]:
                raise SystemExit(f"doc_id {r['doc_id']} non coincide con meta.doc_ids[{di}]")
            payload.append(
                {
                    "di": di,
                    "cs": int(r["oro"]["cs"]),
                    "ce": int(r["oro"]["ce"]),
                    "head": _finestre_arr(r["head"]),
                    "bm25": _finestre_arr(r["bm25"]),
                    "salvata": _finestre_arr(r["rrf"]),
                    "head_v": np.array([w[3] for w in r["head"]], dtype=np.float64),
                    "bm25_s": np.array([w[3] for w in r["bm25"]], dtype=np.float64),
                    "lp": np.asarray(r["lp"], dtype=np.float64),
                    "sig": float(r["sig"]),
                    "head_g1": None,
                }
            )
            diag.append(
                {"qid": r["qid"], "doc_id": r["doc_id"], "type": r["type"], "di": di, **r["diag"]}
            )
    if len(payload) != meta["n_domande"]:
        raise SystemExit(f"{len(payload)} righe, meta dice {meta['n_domande']}")
    return meta, corpo, payload, diag


def carica_g1(nome_g1: str, meta_base: dict, qids_base: list[str]):
    """Teste head (400) del dump G1 (raggio NMS 48) in ordine di domanda, con i controlli di coppia.

    Il dump G1 deve avere ``raggio_nms == 48``, gli stessi ``doc_ids`` e ``limiti`` del base e le
    stesse domande (qid, nello stesso ordine).
    """
    cart = cartella_dump(nome_g1)
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    if meta.get("raggio_nms") != 48:
        raise SystemExit(f"{nome_g1}: raggio_nms = {meta.get('raggio_nms')}, atteso 48")
    if meta["doc_ids"] != meta_base["doc_ids"] or meta["limiti"] != meta_base["limiti"]:
        raise SystemExit(f"{nome_g1}: doc_ids o limiti diversi dal dump base")
    if meta.get("n_testa", 0) < 300:
        raise SystemExit(f"{nome_g1}: n_testa={meta.get('n_testa')} < 300")
    teste, qids = [], []
    with (cart / "candidati.jsonl").open(encoding="utf-8") as f:
        for riga in f:
            if not riga.strip():
                continue
            r = json.loads(riga)
            qids.append(r["qid"])
            teste.append(_finestre_arr(r["head"][:400]))
    if qids != qids_base:
        raise SystemExit(f"{nome_g1}: qid diversi dal base (n={len(qids)} contro {len(qids_base)})")
    return cart, meta, teste


# ---------------------------------------------------------------------------
# statistiche
# ---------------------------------------------------------------------------


def ci_cluster(g: np.ndarray, doc: np.ndarray, n_boot: int, seed: int = 0):
    """Media di ``g`` e IC 95% con bootstrap a cluster per documento (ricampionamento dei doc)."""
    if g.size == 0:
        return float("nan"), float("nan"), float("nan")
    docs, pos = np.unique(doc, return_inverse=True)
    nd = len(docs)
    somma = np.bincount(pos, weights=g, minlength=nd)
    conteggio = np.bincount(pos, minlength=nd).astype(np.float64)
    rng = np.random.default_rng(seed)
    campioni = rng.integers(0, nd, size=(n_boot, nd))
    medie = somma[campioni].sum(axis=1) / conteggio[campioni].sum(axis=1)
    lo, hi = np.percentile(medie, [2.5, 97.5])
    return float(g.mean()), float(lo), float(hi)


def categoria_miss(dg: dict, K: str) -> str:
    """Categoria di un miss al budget ``K`` (precedenza 1..6). ``dist_*`` None = nessuna finestra
    nel documento (trattata come distanza infinita)."""
    dret = dg[f"dist_ret_{K}"]
    dc_rrf, dc_bm = dg["dist_cand_rrf"], dg["dist_cand_bm25"]
    hr, br = dg["head_rango_oro"], dg["bm25_oro_rango"]
    if dret is not None and dret <= DIST_RESTITUITO_VICINO:
        return CATEGORIE[0]
    if dc_rrf == 0:
        return CATEGORIE[1]
    if hr is not None:
        return CATEGORIE[2]
    if br is not None and br <= RANGO_LISTA_LUNGA and dc_bm != 0:
        return CATEGORIE[3]
    if br is None or br > RANGO_LISTA_LUNGA:
        return CATEGORIE[4]
    return CATEGORIE[5]


def bucket_distanza(d) -> str:
    if d is None:
        return "nessuna finestra nel doc"
    if d == 0:
        return "0"
    if d <= 200:
        return "(0,200]"
    if d <= 400:
        return "(200,400]"
    if d <= 1000:
        return "(400,1000]"
    return ">1000"


def quantili(valori: list) -> dict | None:
    v = [x for x in valori if x is not None]
    nulli = len(valori) - len(v)
    if not v:
        return {"n": 0, "nulli": nulli}
    return {
        "n": len(v),
        "nulli": nulli,
        "mediana": float(np.median(v)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
    }


def scegli_v7(R: dict, blocco: np.ndarray, tipo: np.ndarray, n: int):
    """V7: per ogni blocco, rapporto head:bm25 per tipo scelto sull'altro blocco (recall@2K)."""
    R7 = np.zeros((n, len(BUDGETS)), dtype=np.float64)
    scelte: dict[str, dict[str, str]] = {}
    tipi = sorted(set(tipo.tolist()))
    for cur in (0, 1):
        ref = 1 - cur
        per_tipo = {}
        for t in tipi:
            m_ref = (blocco == ref) & (tipo == t)
            m_cur = (blocco == cur) & (tipo == t)
            if m_ref.any():
                punti = [R[nome][m_ref, IB2K].mean() for _, nome in RAPPORTI_V7]
                j = int(np.argmax(punti))
            else:
                j = 0
            etichetta, nome = RAPPORTI_V7[j]
            per_tipo[t] = etichetta
            if m_cur.any():
                R7[m_cur] = R[nome][m_cur]
        scelte[f"applicate_al_blocco_{'AB'[cur]}__scelte_su_{'AB'[ref]}"] = per_tipo
    return R7, scelte


# ---------------------------------------------------------------------------
# stampa
# ---------------------------------------------------------------------------


def _stampa_tassonomia(K: str, cats: list[str], tipi: list[str], prior: list[bool]) -> dict:
    """Conteggi per categoria; ``tipi`` e ``prior`` sono per miss (stessa lunghezza di ``cats``)."""
    tot = Counter(cats)
    per_tipo = Counter(zip(cats, tipi))
    per_prior = Counter(zip(cats, prior))
    tipi_col = sorted(set(tipi))
    colonne = ["totale"] + tipi_col + ["prior_top1_ok=True", "prior_top1_ok=False"]
    print(f"\n  miss a {K}: n={len(cats)}")
    print("  " + "categoria".ljust(32) + "".join(c.rjust(20) for c in colonne))
    out = {}
    for c in CATEGORIE:
        righe = [tot[c], *[per_tipo[(c, t)] for t in tipi_col], per_prior[(c, True)], per_prior[(c, False)]]
        print("  " + c.ljust(32) + "".join(str(x).rjust(20) for x in righe))
        out[c] = dict(zip(colonne, righe))
    return out


def ci_text(c: dict) -> str:
    return f"{c['punti']:+.2f} [{c['ic95'][0]:+.2f},{c['ic95'][1]:+.2f}]"


# ---------------------------------------------------------------------------
# analisi di un dump
# ---------------------------------------------------------------------------


def analizza(nome: str, n_boot: int, workers: int, nome_g1: str | None = None) -> dict:
    cart = cartella_dump(nome)
    meta, corpo, payload, diag = carica_dump(cart)
    n = len(payload)
    if nome_g1:
        _, meta_g1, teste_g1 = carica_g1(nome_g1, meta, [d["qid"] for d in diag])
        for p_, h_ in zip(payload, teste_g1):
            p_["head_g1"] = h_
        print(f"  dump G1 {nome_g1}: raggio_nms=48, n_testa={meta_g1.get('n_testa')}, qid identici al base ({n})")
    doc_ids = meta["doc_ids"]
    if meta.get("n_testa", 400) < 400:
        print(f"ATTENZIONE: n_testa={meta.get('n_testa')} < 400, la V5 usa meno picchi")

    # blocchi: doc_id ordinati, indice pari = A, dispari = B
    ordine_doc = sorted(range(len(doc_ids)), key=lambda i: doc_ids[i])
    blocco_doc = np.zeros(len(doc_ids), dtype=np.int64)
    for rango, i in enumerate(ordine_doc):
        blocco_doc[i] = rango % 2
    di = np.array([p["di"] for p in payload], dtype=np.int64)
    blocco = blocco_doc[di]  # 0 = A, 1 = B
    tipo = np.array([d["type"] for d in diag])
    prior_ok = [bool(d["prior_top1_ok"]) for d in diag]
    docs_A = [doc_ids[i] for i in ordine_doc[0::2]]
    docs_B = [doc_ids[i] for i in ordine_doc[1::2]]

    print("=" * 100)
    print(f"DUMP {nome}: {n} domande, {len(doc_ids)} documenti (blocco A {len(docs_A)} doc, B {len(docs_B)} doc)")
    print(f"  cartella: {cart}")
    print(f"  n_testa={meta.get('n_testa')} n_bm25={meta.get('n_bm25')} n_picchi_diag={meta.get('n_picchi_diag')} lam={meta.get('lam')}")

    # ---- calcolo (processi paralleli su Windows: spawn, il contesto arriva via initializer)
    t0 = time.perf_counter()
    if workers <= 1:
        _imposta_contesto(corpo)
        res = [_calcola_domanda(p) for p in payload]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_imposta_contesto, initargs=(corpo,)
        ) as ex:
            res = list(ex.map(_calcola_domanda, payload, chunksize=8))
    print(f"  calcolo varianti: {time.perf_counter() - t0:.1f}s con {workers} processi")

    COV = np.stack([r["cov"] for r in res])  # [n, righe, budget]
    NT = np.stack([r["ntok"] for r in res])
    UG = np.array([r["uguale"] for r in res])
    PRIMO = np.array([r["primo_diverso"] for r in res])
    # verifica: le distanze ricalcolate sulla lista di produzione devono coincidere con diag
    mism_rrf = sum(1 for r, d in zip(res, diag) if r["tax"]["SALVATA"]["dist_cand_rrf"] != d["dist_cand_rrf"])
    mism_ret = sum(1 for r, d in zip(res, diag) if r["tax"]["SALVATA"]["dist_ret_2K"] != d["dist_ret_2K"])
    verifica_distanze = {"dist_cand_rrf_diverse": mism_rrf, "dist_ret_2K_diverse": mism_ret, "n": n}
    idx = {k: i for i, k in enumerate(NOMI_CALCOLATI)}
    R = {k: (COV[:, idx[k], :] >= SOGLIA).astype(np.float64) for k in NOMI_CALCOLATI}

    # ---- A) controllo ------------------------------------------------------------------------
    print("\n[A] CONTROLLO: lista RRF salvata vs rrf_pesato (1:1, k=60, head[:150], bm25[:400])")
    s, v0 = R["SALVATA"], R["V0"]
    diff_q = np.abs(s - v0).max(axis=1)
    diff_cop = float(np.abs(COV[:, idx["SALVATA"], :] - COV[:, idx["V0"], :]).max())
    print(f"  domande con lista diversa (finestre o ordine): {int((~UG).sum())} / {n}")
    print(f"  domande con recall diverso (qualunque budget): {int((diff_q > 0).sum())} / {n}")
    print(f"  differenza massima di recall: {float(diff_q.max()):.5f}")
    print(f"  differenza massima di copertura: {diff_cop:.3e}")
    medie_s = s.mean(axis=0)
    ctrl_meta = meta["controllo_recall_rrf_prior"]
    print("  recall medio salvata vs controllo_recall_rrf_prior di meta.json:")
    diff_meta = 0.0
    for j, nb in enumerate(NOMI_BUDGET):
        atteso = ctrl_meta[f"recall@{nb}"]
        diff_meta = max(diff_meta, abs(round(float(medie_s[j]), 5) - atteso))
        print(f"    recall@{nb}: ricalcolato {medie_s[j]:.5f}  meta {atteso:.5f}")
    viol = int((NT > np.asarray(BUDGETS)[None, None, :]).sum())
    print(f"  violazioni del budget (token restituiti > budget), tutte le righe: {viol}")
    controllo_A = {
        "domande_lista_diversa": int((~UG).sum()),
        "domande_recall_diverso": int((diff_q > 0).sum()),
        "differenza_massima_recall": float(diff_q.max()),
        "differenza_massima_copertura": diff_cop,
        "differenza_max_medie_vs_meta": float(diff_meta),
        "primo_indice_diverso_per_domanda": PRIMO.tolist(),
        "violazioni_budget": viol,
        "n_v0_medio": float(np.mean([r["n_v0"] for r in res])),
        "n_salvata_medio": float(np.mean([r["n_salvata"] for r in res])),
    }

    # ---- B) tassonomia dei miss --------------------------------------------------------------
    print("\n[B] TASSONOMIA dei miss (recall=0 al budget, lista di produzione)")
    print(
        f"  verifica distanze ricalcolate vs diag: dist_cand_rrf diverse {mism_rrf}, "
        f"dist_ret_2K diverse {mism_ret} (su {n})"
    )
    tassonomia = {}
    for K, bi in (("2K", IB2K), ("12K", IB12K)):
        miss = np.flatnonzero(R["SALVATA"][:, bi] == 0)
        cats = [categoria_miss(diag[i], K) for i in miss]
        tipi_m = [diag[i]["type"] for i in miss]
        prior_m = [prior_ok[i] for i in miss]
        tab = _stampa_tassonomia(K, cats, tipi_m, prior_m)
        tassonomia[K] = {"n_miss": int(len(miss)), "categorie": tab}
        if K == "2K":
            hr = [diag[i]["head_rango_oro"] for i in miss]
            br = [diag[i]["bm25_oro_rango"] for i in miss]
            dret = [diag[i]["dist_ret_2K"] for i in miss]
            tassonomia["2K_head_rango_oro"] = quantili(hr)
            tassonomia["2K_bm25_oro_rango"] = quantili(br)
            tassonomia["2K_dist_ret_2K_distribuzione"] = dict(Counter(bucket_distanza(x) for x in dret))
            tassonomia["2K_altro_bm25_in_lista_ma_fuori_rrf"] = int(
                sum(1 for c, i in zip(cats, miss) if c == CATEGORIE[5] and diag[i]["dist_cand_bm25"] == 0)
            )
            print(f"\n  miss a 2K, rango nella head (1000 picchi): {quantili(hr)}")
            print(f"  miss a 2K, rango BM25 (classifica pezzi): {quantili(br)}")
            print("  miss a 2K, distanza dei restituiti dall'oro (dist_ret_2K):")
            for b_ in ("0", "(0,200]", "(200,400]", "(400,1000]", ">1000", "nessuna finestra nel doc"):
                print(f"    {b_:26s} {tassonomia['2K_dist_ret_2K_distribuzione'].get(b_, 0)}")
            print(f"  categoria 6 con BM25 in lista ma tagliato dall'RRF: {tassonomia['2K_altro_bm25_in_lista_ma_fuori_rrf']}")
    print("  (categoria 5 comprende i miss senza head e con BM25 oltre 1000 o assente)")

    # ---- C/D) varianti e validazione a blocchi ----------------------------------------------
    R["V7"], scelte_v7 = scegli_v7(R, blocco, tipo, n)
    insiemi = {"tutto": np.ones(n, dtype=bool), "A": blocco == 0, "B": blocco == 1}

    print("\n[C] VARIANTI: recall@1K..12K su tutte le domande (V7 out-of-fold)")
    print("  " + "variante".ljust(8) + "".join(f"@{nb}".rjust(9) for nb in NOMI_BUDGET) + "  descrizione")
    rec = {}
    for v in ORDINE_VARIANTI:
        rec[v] = {nome_s: R[v][m].mean(axis=0).tolist() for nome_s, m in insiemi.items()}
        riga = "".join(f"{x:9.4f}" for x in rec[v]["tutto"])
        print(f"  {v:8s}{riga}  {DESCRIZIONI[v]}")

    print("\n[D] VALIDAZIONE a 2 blocchi (recall@1K..12K per blocco)")
    for nome_s in ("A", "B"):
        print(f"  blocco {nome_s}:")
        for v in ORDINE_VARIANTI:
            riga = "".join(f"{x:9.4f}" for x in rec[v][nome_s])
            print(f"    {v:8s}{riga}")

    gain = {}
    print("\n  guadagno vs V0 in punti di recall, IC95 bootstrap a cluster per documento "
          f"({n_boot} ricampionamenti, seed 0):")
    print(
        f"  {'variante':8s} {'@2K tutto [IC95]':24s} {'@2K A':>8s} {'@2K B':>8s}"
        f"   {'@12K tutto [IC95]':24s} {'@12K A':>8s} {'@12K B':>8s}"
    )
    for v in ORDINE_VARIANTI:
        g = R[v] - R["V0"]
        gain[v] = {}
        for nome_s, m in insiemi.items():
            for j, etich in ((IB2K, "2K"), (IB12K, "12K")):
                gm, lo, hi = ci_cluster(g[m, j], di[m], n_boot)
                gain[v][f"{etich}_{nome_s}"] = {"punti": 100 * gm, "ic95": [100 * lo, 100 * hi]}
        print(
            f"  {v:8s} {ci_text(gain[v]['2K_tutto']):24s} {gain[v]['2K_A']['punti']:>+8.2f}"
            f" {gain[v]['2K_B']['punti']:>+8.2f}   {ci_text(gain[v]['12K_tutto']):24s}"
            f" {gain[v]['12K_A']['punti']:>+8.2f} {gain[v]['12K_B']['punti']:>+8.2f}"
        )

    # ---- tassonomia della variante S migliore (guadagno 2K > 0 su entrambi i blocchi) -------
    qualificate = [
        v
        for v in SPOSTAMENTI_HEAD
        if gain[v]["2K_tutto"]["punti"] > 0
        and gain[v]["2K_A"]["punti"] > 0
        and gain[v]["2K_B"]["punti"] > 0
    ]
    tassonomia_variante = None
    print("\n[D2] TASSONOMIA della variante S migliore (guadagno 2K > 0 su A e B)")
    if not qualificate:
        print("  nessuna variante S con guadagno 2K > 0 su entrambi i blocchi: tassonomia non ri-eseguita")
    else:
        best = max(qualificate, key=lambda v: gain[v]["2K_tutto"]["punti"])
        miss_v = np.flatnonzero(R[best][:, IB2K] == 0)
        cats_v, tipi_v, prior_v, dret_v, hr_v, br_v = [], [], [], [], [], []
        for i in miss_v:
            t = res[i]["tax"][best]
            dg = dict(diag[i], dist_ret_2K=t["dist_ret_2K"], dist_cand_rrf=t["dist_cand_rrf"],
                      head_rango_oro=t["head_rango"])
            cats_v.append(categoria_miss(dg, "2K"))
            tipi_v.append(diag[i]["type"])
            prior_v.append(prior_ok[i])
            dret_v.append(t["dist_ret_2K"])
            hr_v.append(t["head_rango"])
            br_v.append(diag[i]["bm25_oro_rango"])
        miss_prod = int((R["SALVATA"][:, IB2K] == 0).sum())
        print(f"  variante {best} ({DESCRIZIONI[best]}): miss a 2K = {len(miss_v)} (produzione {miss_prod})")
        tab = _stampa_tassonomia(f"2K, {best}", cats_v, tipi_v, prior_v)
        hr_q = quantili(hr_v)
        br_q = quantili(br_v)
        dist_dist = dict(Counter(bucket_distanza(x) for x in dret_v))
        print(f"  rango head spostata (head[:400]): {hr_q}")
        print(f"  rango BM25 (classifica pezzi): {br_q}")
        print("  dist_ret_2K della variante:")
        for b_ in ("0", "(0,200]", "(200,400]", "(400,1000]", ">1000", "nessuna finestra nel doc"):
            print(f"    {b_:26s} {dist_dist.get(b_, 0)}")
        tassonomia_variante = {
            "variante": best,
            "n_miss_2K": int(len(miss_v)),
            "n_miss_2K_produzione": miss_prod,
            "categorie": tab,
            "head_rango_oro_head400": hr_q,
            "bm25_oro_rango": br_q,
            "dist_ret_2K": dist_dist,
        }

    # ---- E) scelte di V7 --------------------------------------------------------------------
    print("\n[E] V7: rapporto head:bm25 per tipo, scelto sul blocco opposto (recall@2K)")
    for chiave, scelta in scelte_v7.items():
        print(f"  {chiave}: {scelta}")
    print(f"  recall V7 complessivo (out-of-fold): {[round(x, 4) for x in rec['V7']['tutto']]}")

    # ---- F) regola di stop --------------------------------------------------------------------
    candidati = [(gain[v]["2K_tutto"]["punti"], v) for v in ORDINE_VARIANTI if v != "V0"]
    miglior_punti, miglior_v = max(candidati)
    print("\n[F] REGOLA DI STOP")
    print(f"GUADAGNO MASSIMO a 2K: {miglior_punti:+.2f} punti ({miglior_v}, {DESCRIZIONI[miglior_v]})")
    stop = miglior_punti < 1.0
    if stop:
        print("STOP: sotto 1 punto")

    # ---- G) famiglie pre-registrate: R1, R2/R2b sul dump base; G1 sul dump G1 ------------------
    fam_vars = {f: vs for f, vs in FAMIGLIE.items() if f != "G1" or nome_g1}
    varianti_fam = [v for vs in fam_vars.values() for v in vs]
    info_vars = list(INFO_G1) if nome_g1 else []
    print("\n[G] FAMIGLIE PRE-REGISTRATE (riferimento: V0 del dump base; stesso 2-blocchi e bootstrap)")
    rec_f = {
        v: {s_: R[v][m].mean(axis=0).tolist() for s_, m in insiemi.items()}
        for v in varianti_fam + info_vars
    }
    print("  recall @1K..12K su tutte le domande, poi blocco A e blocco B:")
    for etichetta, sel in (("tutto", "tutto"), ("blocco A", "A"), ("blocco B", "B")):
        print(f"  {etichetta}:")
        for v in varianti_fam + info_vars:
            nota = "   (info, non candidata)" if v in info_vars else ""
            print(f"    {v:8s}" + "".join(f"{x:9.4f}" for x in rec_f[v][sel]) + nota)
    gain_f = {}
    print("\n  guadagno vs V0 in punti di recall, IC95 bootstrap a cluster per documento "
          f"({n_boot} ricampionamenti, seed 0):")
    print(
        f"  {'variante':8s} {'@2K tutto [IC95]':24s} {'@2K A':>8s} {'@2K B':>8s}"
        f"   {'@12K tutto [IC95]':24s} {'@12K A':>8s} {'@12K B':>8s}"
    )
    for v in varianti_fam:
        g = R[v] - R["V0"]
        gain_f[v] = {}
        for s_, m in insiemi.items():
            for j, etich in ((IB2K, "2K"), (IB12K, "12K")):
                gm, lo, hi = ci_cluster(g[m, j], di[m], n_boot)
                gain_f[v][f"{etich}_{s_}"] = {"punti": 100 * gm, "ic95": [100 * lo, 100 * hi]}
        print(
            f"  {v:8s} {ci_text(gain_f[v]['2K_tutto']):24s} {gain_f[v]['2K_A']['punti']:>+8.2f}"
            f" {gain_f[v]['2K_B']['punti']:>+8.2f}   {ci_text(gain_f[v]['12K_tutto']):24s}"
            f" {gain_f[v]['12K_A']['punti']:>+8.2f} {gain_f[v]['12K_B']['punti']:>+8.2f}"
        )
    idx_fam = [idx[v] for v in varianti_fam + info_vars]
    viol_f = int((NT[:, idx_fam, :] > np.asarray(BUDGETS)[None, None, :]).sum())
    print(f"  violazioni del budget (token restituiti > budget), righe di famiglia e info: {viol_f}")
    info_out = {}
    for chiave in ["base150"] + (["g1_300"] if nome_g1 else []):
        n_fin = np.array([r["info"][chiave][0] for r in res], dtype=np.float64)
        tok = np.array([r["info"][chiave][1] for r in res], dtype=np.float64)
        info_out[chiave] = {
            "finestre_entro_12K_media_per_domanda": float(n_fin.mean()),
            "token_nuovi_per_finestra": float(tok.sum() / max(1.0, n_fin.sum())),
        }
        etich = "head[:150] del base" if chiave == "base150" else "head[:300] del dump G1"
        print(
            f"  {etich}: finestre entro 12K per domanda (media) {n_fin.mean():.2f}; "
            f"token nuovi per finestra {info_out[chiave]['token_nuovi_per_finestra']:.2f}"
        )
    verdetti = {}
    for f, vs in fam_vars.items():
        pun, var = max((gain_f[v]["2K_tutto"]["punti"], v) for v in vs)
        stop_f = pun < 1.0
        verdetti[f] = {"punti_2K": pun, "variante": var, "stop": bool(stop_f)}
        print(f"GUADAGNO MASSIMO a 2K (famiglia {f}): {pun:+.2f} punti ({var}, {DESCRIZIONI[var]})")
        print("STOP: sotto 1 punto" if stop_f else "nessuno stop: >= 1 punto")
    fam_out = {
        "dump_g1": nome_g1,
        "recall": rec_f,
        "guadagno_vs_V0": gain_f,
        "info_head": info_out,
        "violazioni_budget": viol_f,
        "verdetti": verdetti,
    }

    return {
        "dump": nome,
        "famiglie": fam_out,
        "cartella": str(cart),
        "n_domande": n,
        "n_documenti": len(doc_ids),
        "blocco_A_documenti": docs_A,
        "blocco_B_documenti": docs_B,
        "parametri_dump": {k: meta.get(k) for k in ("n_testa", "n_bm25", "n_picchi_diag", "lam", "checkpoint")},
        "controllo_A": controllo_A,
        "tassonomia": tassonomia,
        "verifica_distanze": verifica_distanze,
        "tassonomia_variante": tassonomia_variante,
        "recall": rec,
        "guadagno_vs_V0": gain,
        "v7_scelte": scelte_v7,
        "guadagno_massimo_2K": {"punti": miglior_punti, "variante": miglior_v},
        "stop_sotto_1_punto": bool(stop),
        "note": [
            "blocchi: doc_id ordinati, indice pari = A, dispari = B",
            "variante S: la head spostata e' calcolata su head[:400] (il dump salva 400 picchi): il rango head e' su 400, non sui 1000 della produzione",
            "variante S: bm25_oro_rango e dist_cand_bm25 sono quelli di produzione (BM25 invariato)",
            "dist_* None = nessuna finestra nel documento, trattata come distanza infinita",
            "categoria 1 mescola dist_ret = 0 (finestra che sovrappone l'oro ma copre <50%) e dist_ret in (0,400]",
            "categoria 4 usa bm25_oro_rango <= 1000 (la lista BM25 e' di 400: 401..1000 e' il caso 'ok')",
            "categoria 6 raccoglie i casi non previsti dallo spec (BM25 in lista ma tagliato dall'RRF)",
            "espansione: token in unita' di token (non caratteri); 'riordinata' letto come ordine di V0",
            "V7: la scelta sceglie il rapporto con recall@2K piu' alto sul blocco opposto; parita' -> 1:1",
            "bootstrap: ricampionamento dei documenti con reinserimento, seed 0, percentili 2.5 e 97.5",
            "R1: std campionaria (ddof=1) dei 400 score BM25; la lista BM25 e' riordinata, non ri-ricercata",
            "R2/R2b: il routing usa tutti i picchi della head salvati (400); la riga 'head[:150]' riordinata mantiene le posizioni originali dei picchi (approssimazione)",
            "G1: head[:300] del dump con NMS 48 (finestre possibilmente sovrapposte; dedupe solo esatto); BM25 invariata; info head[:150] e head[:400] del dump G1",
            "famiglie: la regola di stop e' per famiglia (max del guadagno medio a 2K sulle varianti registrate, esclusa l'info); il massimo delle V/S resta come prima",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", nargs="+", default=None, help="dump base (come --dump-base)")
    p.add_argument("--dump-base", nargs="+", default=None, help="dump base, es. dump-p2r1-w32k dump-lunadev-w32k")
    p.add_argument(
        "--dump-g1", nargs="+", default=None,
        help="dump G1 (raggio NMS 48), in coppia posizionale con --dump-base",
    )
    p.add_argument("--out", default="runs/2026-11-26-analisi-dump")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = p.parse_args(argv)

    out = Path(args.out)
    if not out.is_absolute():
        out = RADICE / out
    out.mkdir(parents=True, exist_ok=True)
    basi = args.dump_base or args.dump
    if not basi:
        p.error("servono --dump-base (o --dump)")
    g1s = args.dump_g1 or [None] * len(basi)
    if len(g1s) != len(basi):
        p.error("--dump-g1 deve avere lo stesso numero di nomi di --dump-base")
    risultati = {}
    for nome, g1 in zip(basi, g1s):
        risultati[nome] = analizza(nome, args.n_boot, args.workers, nome_g1=g1)
    (out / "risultati.json").write_text(
        json.dumps(risultati, ensure_ascii=False, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else o.tolist()),
        encoding="utf-8",
    )
    print("\nrisultati:", out / "risultati.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
