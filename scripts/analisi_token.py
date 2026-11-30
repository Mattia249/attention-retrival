"""Quali token la head dell'indexer punta, con il punteggio grezzo per token (prima di smoothing e prior).

Per ogni domanda di due insiemi (p2r1 e Luna-dev, stesso corpus di 51 documenti) calcola
``sc = E.punteggi_token(head, q, w, chiavi)`` su tutto il corpus e confronta i token piu' alti con il
tasso base del corpus e con l'oro. Nessun hidden state e nessun backbone: le chiavi vengono da
``runs/2026-11-26-elaborazione-produzione-32k/chiavi`` (fp16, come in produzione), le domande dalla
cache ``domande.pt``, i parametri e le liste di confronto dai dump ``runs/2026-11-26-dump-*``.

Classi di token (mutuamente esclusive, in quest'ordine): marcatore_pagina, a_capo, spazio, vuoto
(lunghezza zero), punteggiatura:<c>, punteggiatura_altra, numero, parola. I token esclusi da
``ar.train.data.maschera_token_esclusi`` non entrano in nessun conteggio (classifica e tassi base):
ne viene riportato il numero per classe.

Metriche per classe (solo token validi): tasso base nel corpus; quota nei top-K globali e nei top-K
dentro il documento oro; LIFT = quota_top / quota_corpus; PRECISIONE = frazione dei token della classe
nei top che cadono nello span oro +- 48 token (stesso documento), confrontata con quella di ``parola``.
HUB: token che entrano nel top-K globale per piu' domande il cui documento oro e' diverso dal loro.
NEAR-MISS: domande con recall@2K = 0 e dist_ret_2K <= 400 (dai dump): il token col punteggio grezzo
massimo nel documento oro, con classe e posizione rispetto allo span, confrontato con recall@2K = 1.
CONTROLLO: sulle prime 20 domande si ricalcolano smussatura, prior e picchi e si confrontano con la
lista ``head`` del dump.

Uso (GPU libera, nessun Strata, priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/analisi_token.py
Prova leggera senza GPU (cartella di output fuori dal repo):
  .venv/Scripts/python.exe -X utf8 -B scripts/analisi_token.py --device cpu --limite 3 --out <cartella>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from ar.train import data as D  # noqa: E402
from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402
from sistema_finale import _priorita_processo  # noqa: E402

VERSIONE = "analisi_token-v1"
DATA_RUN = "2026-11-26"
DOMANDE = {
    "p2r1": RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl",
    "lunadev": RADICE / "data/synth/dev-p3-luna-luna-dev8/dev-p3-luna-luna-dev8.jsonl",
}
CHIAVI = RADICE / "runs" / f"{DATA_RUN}-elaborazione-produzione-32k" / "chiavi"
CHECKPOINT = RADICE / "runs/2026-11-25-indexer-32k/ultimo.pt"
DIM_CHIAVI = 128
PM = 48  # raggio in token dello span oro
CONTESTO_CAR = 40  # caratteri di contesto per l'hub
N_CONTROLLO = 20
N_PICCHI_CONTROLLO = 150  # come sistema_finale e dump_candidati
SOGLIA_NEAR_MISS = 400  # caratteri: dist_ret_2K
RIPETIZIONI_HUB = 5
N_HUB = 30
N_FREQUENTI_STAMPA = 20
THREADS_CPU = 4  # prova su CPU: non saturare la macchina mentre gira un'altra misura
BUDGET_2K = 2048
PUNTEGGIATURA = (":", ";", ",", ".", "|", "(", ")", "-")
CLASSI = [
    "marcatore_pagina",
    "a_capo",
    "spazio",
    "vuoto",
    *[f"punteggiatura:{c}" for c in PUNTEGGIATURA],
    "punteggiatura_altra",
    "numero",
    "parola",
]
IDX = {c: i for i, c in enumerate(CLASSI)}
K = len(CLASSI)
_RE_MARCATORE = re.compile(r"\[\[pagina \d+\]\]")
POSIZIONI = [
    "dentro",
    "prima 1-8",
    "prima 9-32",
    "prima 33-96",
    "prima >96",
    "dopo 1-8",
    "dopo 9-32",
    "dopo 33-96",
    "dopo >96",
    "oro non mappato",
]


# ---------------------------------------------------------------------------
# classi di token
# ---------------------------------------------------------------------------


def classe_testo(s: str) -> str:
    """Classe di un token dal suo testo (senza il marcatore di pagina, gestito a parte)."""
    if not s:
        return "vuoto"
    if "\n" in s:
        return "a_capo"
    u = s.strip()
    if not u:
        return "spazio"
    if len(u) == 1 and u in PUNTEGGIATURA:
        return f"punteggiatura:{u}"
    if not any(c.isalnum() for c in u):
        return "punteggiatura_altra"
    if any(c.isdigit() for c in u):
        return "numero"
    return "parola"


def classifica_doc(testo: str, off: np.ndarray) -> np.ndarray:
    """Codice di classe (int8) di ogni token del documento; il marcatore vince su tutto."""
    n = len(off)
    if n == 0:
        return np.zeros(0, dtype=np.int8)
    a = np.clip(off[:, 0].astype(np.int64), 0, len(testo))
    b = np.clip(off[:, 1].astype(np.int64), 0, len(testo))
    mk = np.zeros(len(testo), dtype=np.int64)
    for m in _RE_MARCATORE.finditer(testo):
        mk[m.start() : m.end()] = 1
    cum = np.concatenate([[0], np.cumsum(mk)])
    marcatore = (b > a) & ((cum[b] - cum[a]) > 0)
    cache: dict[str, int] = {}
    cod = []
    for x, y in zip(a.tolist(), b.tolist()):
        s = testo[x:y]
        c = cache.get(s)
        if c is None:
            c = IDX[classe_testo(s)]
            cache[s] = c
        cod.append(c)
    out = np.array(cod, dtype=np.int8)
    out[marcatore] = IDX["marcatore_pagina"]
    return out


# ---------------------------------------------------------------------------
# corpo leggero: testo, offset, esclusi, classi. Nessun hidden state.
# ---------------------------------------------------------------------------


@dataclass
class Corpo:
    doc_ids: list[str]
    limiti: np.ndarray  # int64 [n_doc + 1]
    offsets: list[np.ndarray]  # per documento, int32 [N, 2] in caratteri
    testi: list[str]
    esclusi: np.ndarray  # bool [N_tot]
    cls: np.ndarray  # int8 [N_tot]
    dtok: np.ndarray  # int32 [N_tot]: indice del documento (ordine doc_ids)

    @property
    def n_token(self) -> int:
        return int(self.limiti[-1])


def carica_corpo(doc_ids: list[str], hidden_dir: str | Path) -> Corpo:
    manifest = H.leggi_manifest(hidden_dir).get("documenti", {})
    offsets, testi, esc, cls, lung = [], [], [], [], []
    for d in doc_ids:
        testo = D.leggi_testo(d)
        off = H.leggi_offsets(hidden_dir, d)
        voce = manifest.get(d)
        if voce:
            if voce["sha256_testo"] != D.sha256_testo(testo):
                raise SystemExit(f"{d}: text.txt cambiato dopo il calcolo degli hidden")
            if voce["n_token"] != len(off):
                raise SystemExit(f"{d}: n_token del manifest != offsets")
        offsets.append(off)
        testi.append(testo)
        esc.append(D.maschera_token_esclusi(testo, off))
        cls.append(classifica_doc(testo, off))
        lung.append(len(off))
    limiti = np.concatenate([[0], np.cumsum(lung)]).astype(np.int64)
    dtok = np.repeat(np.arange(len(doc_ids), dtype=np.int32), lung)
    return Corpo(
        list(doc_ids),
        limiti,
        offsets,
        testi,
        np.concatenate(esc),
        np.concatenate(cls),
        dtok,
    )


def descrivi(corpo: Corpo, t: int) -> dict:
    """Documento, posizione, testo del token e contesto di CONTESTO_CAR caratteri per lato."""
    d = int(corpo.dtok[t])
    loc = t - int(corpo.limiti[d])
    c0, c1 = (int(x) for x in corpo.offsets[d][loc])
    testo = corpo.testi[d]
    return {
        "doc_id": corpo.doc_ids[d],
        "token_locale": loc,
        "carat": [c0, c1],
        "classe": CLASSI[int(corpo.cls[t])],
        "esclusa": bool(corpo.esclusi[t]),
        "testo": testo[c0:c1],
        "prima": testo[max(0, c0 - CONTESTO_CAR) : c0],
        "dopo": testo[c1 : c1 + CONTESTO_CAR],
    }


def distanza_oro(corpo: Corpo, finestre, di: int, cs: int, ce: int) -> int | None:
    """Distanza minima in caratteri fra lo span oro e le finestre del documento ``di`` (come dump)."""
    off = corpo.offsets[di]
    s = int(corpo.limiti[di])
    dist = None
    for d, a, b in finestre:
        if d != di:
            continue
        c0 = int(off[a - s, 0])
        c1 = int(off[b - s - 1, 1])
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def posizione(t: int, t0: int, t1: int) -> str:
    """Posizione del token ``t`` rispetto allo span oro ``[t0, t1)``, in bucket di distanza."""
    if t0 <= t < t1:
        return "dentro"
    if t < t0:
        lato, d = "prima", t0 - t
    else:
        lato, d = "dopo", t - t1 + 1
    if d <= 8:
        b = "1-8"
    elif d <= 32:
        b = "9-32"
    elif d <= 96:
        b = "33-96"
    else:
        b = ">96"
    return f"{lato} {b}"


# ---------------------------------------------------------------------------
# dump: lettura, recall@2K dalla lista salvata, controllo di coerenza
# ---------------------------------------------------------------------------


def cartella_dump(nome: str) -> Path:
    c = RADICE / "runs" / f"{DATA_RUN}-{nome}"
    if c.is_dir():
        return c
    if Path(nome).is_dir():
        return Path(nome)
    raise SystemExit(f"dump non trovato: {c}")


def leggi_dump(nome: str) -> tuple[dict, dict[str, dict]]:
    cart = cartella_dump(nome)
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    righe: dict[str, dict] = {}
    with (cart / "candidati.jsonl").open(encoding="utf-8") as f:
        for riga in f:
            if riga.strip():
                r = json.loads(riga)
                righe[r["qid"]] = r
    return meta, righe


def info_dump(corpo: Corpo, domande: list[dict], righe: dict[str, dict]) -> dict[str, dict]:
    """Per domanda: recall@2K e copertura della lista RRF salvata, distanza dall'oro (ricalcolata
    e quella del dump, per verifica)."""
    doc_idx = {d: i for i, d in enumerate(corpo.doc_ids)}
    out: dict[str, dict] = {}
    for q in domande:
        r = righe.get(q["qid"])
        if r is None:
            raise SystemExit(f"qid {q['qid']} non presente nel dump")
        di = doc_idx[q["doc_id"]]
        cs, ce = (int(x) for x in q["answer_char_spans"][0])
        iv = E.applica_budget(r["rrf"], BUDGET_2K)
        cov = E.copertura_oro(iv, corpo, di, [(cs, ce)])
        out[q["qid"]] = {
            "rec2k": 1 if cov >= E.SOGLIA_COPERTURA else 0,
            "cov2k": cov,
            "dist_ricalcolata": distanza_oro(corpo, iv, di, cs, ce),
            "dist_diag": r["diag"]["dist_ret_2K"],
        }
    return out


def controlla(sc, row: dict, ctx: dict, qid: str) -> dict:
    """Smussatura + prior (sig e lp del dump) + picchi, confrontati con ``head`` del dump."""
    import torch

    dev = ctx["dev"]
    sm = E.smussa(sc, ctx["validi"], ctx["lo"], ctx["hi"])
    sig_c = float(sm[ctx["validi"]].std())
    sig_d = float(row["sig"])
    lp = torch.tensor(row["lp"], dtype=torch.float32, device=dev)
    prior = lp[ctx["dtok_t"]]

    def picchi(sig: float):
        smp = torch.where(torch.isinf(sm), sm, sm + ctx["lam"] * sig * prior)
        return E.scegli_finestre(smp, ctx["corpo"].limiti, E.FINESTRA, N_PICCHI_CONTROLLO)[:5]

    fin_d = picchi(sig_d)  # come da specifica: sig e lp del dump
    fin_c = picchi(sig_c)  # diagnostica: sig ricalcolato
    dump5 = [(int(x[0]), int(x[1]), int(x[2]), float(x[3])) for x in row["head"][:5]]

    def confronto(fin):
        n = min(len(fin), len(dump5))
        trip = [(int(d), int(a), int(b)) for d, a, b, _ in fin[:n]]
        dtrip = [x[:3] for x in dump5[:n]]
        primo = next((i for i in range(n) if trip[i] != dtrip[i]), None)
        dv = max(abs(fin[i][3] - dump5[i][3]) for i in range(n)) if n else 0.0
        dett = None
        if primo is not None:
            dett = {
                "posizione": primo,
                "ricalcolato": {"finestra": trip[primo], "v": round(float(fin[primo][3]), 5)},
                "dump": {"finestra": dtrip[primo], "v": dump5[primo][3]},
            }
        return primo is None and n == 5, primo, float(dv), dett

    ok_d, primo_d, dv_d, dett_d = confronto(fin_d)
    ok_c, primo_c, dv_c, dett_c = confronto(fin_c)
    return {
        "qid": qid,
        "sig_ricalcolato": sig_c,
        "sig_dump": sig_d,
        "abs_diff_sig": abs(sig_c - sig_d),
        "ok_sig_dump": ok_d,
        "ok_sig_ricalcolato": ok_c,
        "primo_diverso_sig_dump": primo_d,
        "max_abs_diff_v_sig_dump": dv_d,
        "dettaglio_sig_dump": dett_d,
        "primo_diverso_sig_ricalcolato": primo_c,
        "max_abs_diff_v_sig_ricalcolato": dv_c,
    }


def riassumi_controllo(lista: list[dict]) -> dict:
    n = len(lista)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "top5_coincidono_sig_dump": sum(x["ok_sig_dump"] for x in lista),
        "top5_coincidono_sig_ricalcolato": sum(x["ok_sig_ricalcolato"] for x in lista),
        "max_abs_diff_sig": max(x["abs_diff_sig"] for x in lista),
        "max_abs_diff_v_sig_dump": max(x["max_abs_diff_v_sig_dump"] for x in lista),
        "domande": lista,
    }


# ---------------------------------------------------------------------------
# calcolo di un insieme
# ---------------------------------------------------------------------------


def elabora_insieme(nome, dump_nome, domande, righe, ctx, top, n_controllo, stampa_ogni):
    import torch

    corpo: Corpo = ctx["corpo"]
    head, keys, dev, dtype_head = ctx["head"], ctx["keys"], ctx["dev"], ctx["dtype_head"]
    validi = ctx["validi"]
    lo, hi = ctx["lo"], ctx["hi"]
    lim = corpo.limiti
    N = corpo.n_token
    doc_idx = {d: i for i, d in enumerate(corpo.doc_ids)}
    info = info_dump(corpo, domande, righe)

    acc = {k: np.zeros(K, dtype=np.int64) for k in ("g_n", "g_pm", "g_span", "i_n", "i_pm", "i_span")}
    glob = {"entrate": 0, "in_span": 0, "in_pm": 0, "domande_con_pm": 0}
    cnt_g = np.zeros(N, dtype=np.int32)  # domande in cui il token entra nel top globale
    cnt_i = np.zeros(N, dtype=np.int32)  # ... nel top intra-documento
    cnt_alt = np.zeros(N, dtype=np.int32)  # ... nel top globale con documento oro diverso
    recs: list[dict] = []
    controlli: list[dict] = []
    t_insieme = time.perf_counter()
    with torch.no_grad():
        for n, q in enumerate(domande, 1):
            t_q = time.perf_counter()
            qid = q["qid"]
            di = doc_idx[q["doc_id"]]
            s, e = int(lim[di]), int(lim[di + 1])
            h, ini = ctx["hq"][qid]
            qq, ww = head.queries(h.to(dev).to(dtype_head))
            qq = qq[ini:].float()
            ww = ww[ini:].float()
            sc = E.punteggi_token(head, qq, ww, keys)  # punteggio grezzo, tutto il corpus
            scm = sc.masked_fill(~validi, float("-inf"))
            vg, tg = torch.topk(scm, top)
            vi, ti = torch.topk(scm[s:e], top)
            vg_np = vg.cpu().numpy()
            vi_np = vi.cpu().numpy()
            ig = tg.cpu().numpy().astype(np.int64)[np.isfinite(vg_np)]
            ii = ti.cpu().numpy().astype(np.int64)[np.isfinite(vi_np)] + s

            cs, ce = (int(x) for x in q["answer_char_spans"][0])
            sp = D.span_in_token(corpo.offsets[di], cs, ce)
            t0 = t1 = None
            if sp is not None:
                t0, t1 = s + int(sp[0]), s + int(sp[1])

            cls_g = corpo.cls[ig].astype(np.intp)
            doc_g = corpo.dtok[ig]
            cls_i = corpo.cls[ii].astype(np.intp)
            acc["g_n"] += np.bincount(cls_g, minlength=K)
            acc["i_n"] += np.bincount(cls_i, minlength=K)
            if t0 is not None:
                span_g = (doc_g == di) & (ig >= t0) & (ig < t1)
                pm_g = (doc_g == di) & (ig >= t0 - PM) & (ig < t1 + PM)
                span_i = (ii >= t0) & (ii < t1)
                pm_i = (ii >= t0 - PM) & (ii < t1 + PM)
            else:
                span_g = pm_g = np.zeros(len(ig), dtype=bool)
                span_i = pm_i = np.zeros(len(ii), dtype=bool)
            acc["g_pm"] += np.bincount(cls_g[pm_g], minlength=K)
            acc["g_span"] += np.bincount(cls_g[span_g], minlength=K)
            acc["i_pm"] += np.bincount(cls_i[pm_i], minlength=K)
            acc["i_span"] += np.bincount(cls_i[span_i], minlength=K)
            glob["entrate"] += int(len(ig))
            glob["in_span"] += int(span_g.sum())
            glob["in_pm"] += int(pm_g.sum())
            glob["domande_con_pm"] += int(pm_g.any())
            cnt_g[ig] += 1
            cnt_i[ii] += 1
            cnt_alt[ig[doc_g != di]] += 1

            # token massimo nel documento oro: posizione rispetto allo span
            if len(ii):
                best = int(ii[0])
                best_cls = CLASSI[int(corpo.cls[best])]
                bucket = posizione(best, t0, t1) if t0 is not None else "oro non mappato"
            else:
                best, best_cls, bucket = None, None, None
            inf = info[qid]
            near = inf["rec2k"] == 0 and inf["dist_diag"] is not None and inf["dist_diag"] <= SOGLIA_NEAR_MISS
            recs.append(
                {
                    "qid": qid,
                    "tipo": q.get("type"),
                    "rec2k": inf["rec2k"],
                    "near": bool(near),
                    "best_cls": best_cls,
                    "posizione": bucket,
                }
            )

            if n <= n_controllo:
                controlli.append(controlla(sc, righe[qid], ctx, qid))

            dt_q = time.perf_counter() - t_q
            if n <= 3 or n % stampa_ogni == 0 or n == len(domande):
                print(
                    f"  [{nome}] {n}/{len(domande)} qid={qid} {dt_q:.1f}s "
                    f"(insieme {time.perf_counter() - t_insieme:.0f}s)",
                    flush=True,
                )

    secondi = time.perf_counter() - t_insieme
    valid_np = ctx["valid_np"]
    base = np.bincount(corpo.cls[valid_np].astype(np.intp), minlength=K)
    classi = tabella_classi(acc, base)

    cand_alt = np.flatnonzero(cnt_alt > 0)
    ordine_hub = cand_alt[np.argsort(-cnt_alt[cand_alt], kind="stable")][:N_HUB]
    hub = []
    for t in ordine_hub:
        x = descrivi(corpo, int(t))
        x["conteggio_altro"] = int(cnt_alt[t])
        x["conteggio_totale_top_globale"] = int(cnt_g[t])
        hub.append(x)
    ripetuti = np.flatnonzero(cnt_alt >= RIPETIZIONI_HUB)
    cls_rip = np.bincount(corpo.cls[ripetuti].astype(np.intp), minlength=K)
    hub_ripetuti = {
        "token_distinti": int(len(ripetuti)),
        "classi": {
            CLASSI[k]: {
                "n": int(cls_rip[k]),
                "quota": (cls_rip[k] / len(ripetuti)) if len(ripetuti) else None,
            }
            for k in range(K)
            if cls_rip[k] > 0
        },
    }

    near_g = [r for r in recs if r["near"]]
    rec1_g = [r for r in recs if r["rec2k"] == 1]
    altri_g = [r for r in recs if r["rec2k"] == 0 and not r["near"]]
    return {
        "nome": nome,
        "dump": dump_nome,
        "n_domande": len(domande),
        "recall2k_medio": float(np.mean([r["rec2k"] for r in recs])) if recs else None,
        "secondi": round(secondi, 1),
        "secondi_per_domanda": round(secondi / max(1, len(domande)), 2),
        "top": top,
        "classi": classi,
        "globale_totali": glob,
        "frequenti_globali": frequenti(corpo, cnt_g, top),
        "frequenti_intra": frequenti(corpo, cnt_i, top),
        "hub": hub,
        "hub_ripetuti": hub_ripetuti,
        "near_miss": {
            "near": statistiche_gruppo(near_g),
            "recall2k_1": statistiche_gruppo(rec1_g),
            "altri_miss": statistiche_gruppo(altri_g),
        },
        "controllo": riassumi_controllo(controlli),
        "distanze_dump": {
            "n": len(domande),
            "ricalcolata_diversa_da_diag": sum(
                1 for x in domande if info[x["qid"]]["dist_ricalcolata"] != info[x["qid"]]["dist_diag"]
            ),
        },
    }


def tabella_classi(acc: dict, base: np.ndarray) -> dict:
    tot_base = int(base.sum())
    tot_g = int(acc["g_n"].sum())
    tot_i = int(acc["i_n"].sum())
    out = {}
    for k, c in enumerate(CLASSI):
        qb = base[k] / tot_base if tot_base else None
        qg = acc["g_n"][k] / tot_g if tot_g else None
        qi = acc["i_n"][k] / tot_i if tot_i else None
        out[c] = {
            "corpus_n": int(base[k]),
            "corpus_quota": qb,
            "globale_n": int(acc["g_n"][k]),
            "globale_quota": qg,
            "globale_lift": (qg / qb) if (qg is not None and qb) else None,
            "globale_precisione": (acc["g_pm"][k] / acc["g_n"][k]) if acc["g_n"][k] else None,
            "globale_in_span": int(acc["g_span"][k]),
            "intra_n": int(acc["i_n"][k]),
            "intra_quota": qi,
            "intra_lift": (qi / qb) if (qi is not None and qb) else None,
            "intra_precisione": (acc["i_pm"][k] / acc["i_n"][k]) if acc["i_n"][k] else None,
            "intra_in_span": int(acc["i_span"][k]),
        }
    return out


def frequenti(corpo: Corpo, cnt: np.ndarray, top: int) -> list[dict]:
    cand = np.flatnonzero(cnt > 0)
    ordine = cand[np.argsort(-cnt[cand], kind="stable")][:top]
    out = []
    for t in ordine:
        x = descrivi(corpo, int(t))
        x["conteggio"] = int(cnt[t])
        out.append(x)
    return out


def statistiche_gruppo(recs: list[dict]) -> dict:
    n = len(recs)
    pos = Counter(r["posizione"] for r in recs if r["posizione"] is not None)
    cls = Counter(r["best_cls"] for r in recs if r["best_cls"] is not None)
    return {
        "n": n,
        "posizione": {
            p: {"n": pos.get(p, 0), "quota": (pos.get(p, 0) / n) if n else None} for p in POSIZIONI
        },
        "classe_token_max": {
            c: {"n": cls[c], "quota": (cls[c] / n) if n else None} for c in CLASSI if cls.get(c, 0)
        },
    }


# ---------------------------------------------------------------------------
# stampa
# ---------------------------------------------------------------------------


def _pc(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}"


def _lf(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def _rep(x: str) -> str:
    return repr(x)


def stampa_corpo(corpo: Corpo, base_esclusi: np.ndarray) -> None:
    valid = int((~corpo.esclusi).sum())
    print("=" * 110)
    print(
        f"CORPO: {len(corpo.doc_ids)} documenti, {corpo.n_token} token, validi {valid}, "
        f"esclusi {int(corpo.esclusi.sum())}"
    )
    print("  esclusi per classe (token esclusi da maschera_token_esclusi, non contati altrove):")
    for k, c in enumerate(CLASSI):
        if base_esclusi[k]:
            print(f"    {c:24s} {int(base_esclusi[k])}")


def stampa_insieme(r: dict) -> None:
    print("=" * 110)
    print(
        f"INSIEME {r['nome']}: {r['n_domande']} domande, dump {r['dump']}, top {r['top']}, "
        f"{r['secondi']} s ({r['secondi_per_domanda']} s/domanda)"
    )
    print(
        "[1] TASSI PER CLASSE (token validi). glob/intra = quota nei top; LIFT = quota_top / "
        "quota_corpus; PREC = % della classe nei top in oro+-48"
    )
    print(
        f"  {'classe':24s}{'corpus%':>9s}{'glob%':>8s}{'LIFT':>7s}{'PREC%':>8s}"
        f"{'intra%':>9s}{'LIFT':>7s}{'PREC%':>8s}"
    )
    for c in CLASSI:
        x = r["classi"][c]
        if x["corpus_n"] == 0 and x["globale_n"] == 0 and x["intra_n"] == 0:
            continue
        print(
            f"  {c:24s}{_pc(x['corpus_quota']):>9s}{_pc(x['globale_quota']):>8s}"
            f"{_lf(x['globale_lift']):>7s}{_pc(x['globale_precisione']):>8s}"
            f"{_pc(x['intra_quota']):>9s}{_lf(x['intra_lift']):>7s}"
            f"{_pc(x['intra_precisione']):>8s}"
        )
    g = r["globale_totali"]
    print(
        f"  top globale: {g['entrate']} ingressi; in span oro {g['in_span']}; in oro+-{PM}: "
        f"{g['in_pm']}; domande con almeno un token in oro+-{PM}: {g['domande_con_pm']}/{r['n_domande']}"
    )

    print(f"[2] FREQUENTI nel top globale (primi {N_FREQUENTI_STAMPA} di {r['top']}; conteggio = domande)")
    for x in r["frequenti_globali"][:N_FREQUENTI_STAMPA]:
        print(f"  {x['conteggio']:4d} {x['classe']:22s} {x['doc_id']} tok{x['token_locale']:>7d} {_rep(x['testo'])}")
    print(f"[2b] FREQUENTI nel top intra-documento (primi {N_FREQUENTI_STAMPA})")
    for x in r["frequenti_intra"][:N_FREQUENTI_STAMPA]:
        print(f"  {x['conteggio']:4d} {x['classe']:22s} {x['doc_id']} tok{x['token_locale']:>7d} {_rep(x['testo'])}")

    print(
        f"[3] HUB: {N_HUB} token del top globale per piu' domande con oro in un altro documento "
        "(altro = domande, totale = domande con il token nel top globale)"
    )
    for h in r["hub"]:
        print(
            f"  {h['conteggio_altro']:4d} {h['conteggio_totale_top_globale']:4d} {h['classe']:22s} "
            f"{h['doc_id']} tok{h['token_locale']:>7d}  {_rep(h['prima'])} [{_rep(h['testo'])}] {_rep(h['dopo'])}"
        )
    hr = r["hub_ripetuti"]
    print(f"  token distinti con >= {RIPETIZIONI_HUB} domande (doc oro diverso): {hr['token_distinti']}")
    for c, v in hr["classi"].items():
        print(f"    {c:24s} n={v['n']:6d} quota={_pc(v['quota'])}%")

    nm = r["near_miss"]
    print(
        f"[4] NEAR-MISS: near (rec2K=0, dist<={SOGLIA_NEAR_MISS}) n={nm['near']['n']}; "
        f"rec2K=1 n={nm['recall2k_1']['n']}; altri miss n={nm['altri_miss']['n']}"
    )
    print(f"  {'posizione del token max (oro)':28s}{'near%':>8s}{'rec2K=1%':>10s}{'altri%':>9s}")
    for p in POSIZIONI:
        print(
            f"  {p:28s}{_pc(nm['near']['posizione'][p]['quota']):>8s}"
            f"{_pc(nm['recall2k_1']['posizione'][p]['quota']):>10s}"
            f"{_pc(nm['altri_miss']['posizione'][p]['quota']):>9s}"
        )
    print(f"  {'classe del token max':28s}")
    tutte = sorted(
        set(nm["near"]["classe_token_max"]) | set(nm["recall2k_1"]["classe_token_max"])
        | set(nm["altri_miss"]["classe_token_max"])
    )
    for c in tutte:
        print(
            f"  {c:28s}{_pc(nm['near']['classe_token_max'].get(c, {}).get('quota')):>8s}"
            f"{_pc(nm['recall2k_1']['classe_token_max'].get(c, {}).get('quota')):>10s}"
            f"{_pc(nm['altri_miss']['classe_token_max'].get(c, {}).get('quota')):>9s}"
        )

    c = r["controllo"]
    print(f"[5] CONTROLLO di coerenza (prime {c['n']} domande), primi 5 picchi (doc,a,b) vs dump head:")
    if c["n"]:
        print(
            f"  coincidono con sig e lp del dump: {c['top5_coincidono_sig_dump']}/{c['n']}; "
            f"con sig ricalcolato: {c['top5_coincidono_sig_ricalcolato']}/{c['n']}; "
            f"max |sig ricalcolato - sig dump| = {c['max_abs_diff_sig']:.2e}; "
            f"max |v - v dump| sui primi 5 = {c['max_abs_diff_v_sig_dump']:.2e}"
        )
        for x in c["domande"]:
            if not x["ok_sig_dump"]:
                print(
                    f"  NON COINCIDE {x['qid']}: sig {x['sig_ricalcolato']:.6f} vs dump {x['sig_dump']:.5f}; "
                    f"primo diverso {x['primo_diverso_sig_dump']}: {x['dettaglio_sig_dump']}"
                )
    d = r["distanze_dump"]
    print(
        f"  distanza dell'oro ricalcolata vs diag: diverse {d['ricalcolata_diversa_da_diag']}/{d['n']}"
    )
    rm = r.get("recall2k_medio")
    print(
        "  recall@2K ricostruito dalla lista salvata: "
        f"{'-' if rm is None else f'{rm:.5f}'}; meta del dump: {r.get('recall2k_meta')}"
    )


# ---------------------------------------------------------------------------
# caricamento: chiavi, head, domande
# ---------------------------------------------------------------------------


def carica_chiavi(corpo: Corpo, dev: str):
    import torch

    pezzi = []
    for i, d in enumerate(corpo.doc_ids):
        n = int(corpo.limiti[i + 1] - corpo.limiti[i])
        k = np.load(CHIAVI / f"{d}.keys.npy")
        if k.dtype != np.float16 or k.shape != (n, DIM_CHIAVI):
            raise SystemExit(f"{d}: chiavi {k.dtype} {k.shape}, attese float16 ({n}, {DIM_CHIAVI})")
        pezzi.append(k)
    arr = np.concatenate(pezzi)
    del pezzi
    t = torch.from_numpy(arr)
    if dev == "cuda":
        t = t.to(dev).float()  # fp32 in VRAM: come E.calcola_keys
    return t


def carica_head(dev: str):
    import torch

    import ar
    from ar.indexer.head import IndexerHead

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(CHECKPOINT, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    return head


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"non serializzabile: {type(o)}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--limite", type=int, default=None, help="prime N domande per insieme")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--out", default="runs/2026-11-26-analisi-token")
    p.add_argument("--dump-p2r1", default="dump-p2r1-w32k")
    p.add_argument("--dump-lunadev", default="dump-lunadev-w32k")
    a = p.parse_args(argv)
    if a.limite is not None and a.limite < 1:
        p.error("--limite deve essere >= 1")
    if a.top < 1:
        p.error("--top deve essere >= 1")

    t_inizio = time.perf_counter()
    import torch

    from ar.gpu_guard import rifiuta_se_strata

    dev = a.device
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA non disponibile")
        priorita = _priorita_processo()  # prima di qualunque caricamento
        print("priorita' processo (letta):", priorita, flush=True)
        if priorita != "alta":
            print("ATTENZIONE: priorita' non alta. PRIORITA' LETTA: " + priorita.upper(), flush=True)
        rifiuta_se_strata("analisi_token")
    else:
        torch.set_num_threads(THREADS_CPU)
        priorita = "non alzata (device cpu: non tolgo CPU a un'altra misura in corso)"
        print("priorita' processo:", priorita, f"; thread torch: {THREADS_CPU}", flush=True)

    # ---- dump: stesso corpus, stessi parametri ---------------------------------------------
    meta_p, righe_p = leggi_dump(a.dump_p2r1)
    meta_l, righe_l = leggi_dump(a.dump_lunadev)
    if meta_p["doc_ids"] != meta_l["doc_ids"] or meta_p["limiti"] != meta_l["limiti"]:
        raise SystemExit("i due dump non hanno gli stessi documenti: serve un corpus per insieme")
    doc_ids = meta_p["doc_ids"]
    hidden_dir = meta_p["hidden_dir"]
    lam = float(meta_p["lam"])
    if Path(meta_p["checkpoint"]).resolve() != CHECKPOINT.resolve():
        print(f"ATTENZIONE: checkpoint del dump {meta_p['checkpoint']} diverso da {CHECKPOINT}")
    if meta_p["finestra"] != E.FINESTRA:
        raise SystemExit(f"finestra del dump {meta_p['finestra']} != {E.FINESTRA}")

    # ---- domande e cache: una sola lettura di domande.pt --------------------------------------
    domande_tutte = {k: D.leggi_jsonl(v) for k, v in DOMANDE.items()}
    qid_p = {q["qid"] for q in domande_tutte["p2r1"]}
    qid_l = {q["qid"] for q in domande_tutte["lunadev"]}
    if qid_p & qid_l:
        print(
            f"ATTENZIONE: {len(qid_p & qid_l)} qid in comune fra i due insiemi: "
            "la cache domande e' indicizzata solo per qid"
        )
    hq = E.domande_in_cache(Path(hidden_dir) / "domande.pt", domande_tutte["p2r1"] + domande_tutte["lunadev"])
    if hq is None:
        raise SystemExit("cache delle domande mancante o incompleta (domande.pt)")

    # ---- corpo, chiavi, head -----------------------------------------------------------------
    corpo = carica_corpo(doc_ids, hidden_dir)
    if not np.array_equal(corpo.limiti, np.asarray(meta_p["limiti"], dtype=np.int64)):
        raise SystemExit("limiti del corpo diversi dal meta del dump")
    for nome, dl in domande_tutte.items():
        mancanti = {q["doc_id"] for q in dl} - set(doc_ids)
        if mancanti:
            raise SystemExit(f"{nome}: documenti non nel corpo: {sorted(mancanti)[:3]}")
    keys = carica_chiavi(corpo, dev)
    if keys.shape[0] != corpo.n_token:
        raise SystemExit(f"chiavi {keys.shape[0]} != token {corpo.n_token}")
    head = carica_head(dev)
    dtype_head = E._param_dtype(head)
    valid_np = ~corpo.esclusi
    ctx = {
        "corpo": corpo,
        "head": head,
        "keys": keys,
        "dev": dev,
        "dtype_head": dtype_head,
        "hq": hq,
        "lam": lam,
        "valid_np": valid_np,
        "validi": torch.from_numpy(valid_np).to(dev),
        "dtok_t": torch.from_numpy(corpo.dtok.astype(np.int64)).to(dev),
    }
    ctx["lo"], ctx["hi"] = E.indici_smoothing(corpo.limiti, E.SMOOTHING, dev)
    print(
        f"corpo {len(doc_ids)} doc, {corpo.n_token} token; chiavi {tuple(keys.shape)} {keys.dtype} "
        f"su {dev}; caricamento {time.perf_counter() - t_inizio:.0f}s",
        flush=True,
    )

    n_controllo = N_CONTROLLO
    risultati_insiemi = {}
    for nome, meta, righe, dump_nome in (
        ("p2r1", meta_p, righe_p, a.dump_p2r1),
        ("lunadev", meta_l, righe_l, a.dump_lunadev),
    ):
        dl = domande_tutte[nome]
        if a.limite is not None:
            dl = dl[: a.limite]
        print(f"ELABORAZIONE {nome}: {len(dl)} domande", flush=True)
        risultati_insiemi[nome] = elabora_insieme(
            nome,
            dump_nome,
            dl,
            righe,
            ctx,
            a.top,
            n_controllo,
            stampa_ogni=200,
        )
        risultati_insiemi[nome]["domande_file"] = str(DOMANDE[nome])
        # confronto di controllo: recall@2K ricostruito vs meta del dump (solo sull'insieme intero)
        risultati_insiemi[nome]["recall2k_meta"] = (
            (meta.get("controllo_recall_rrf_prior") or {}).get("recall@2K") if a.limite is None else None
        )

    base_esclusi = np.bincount(corpo.cls[corpo.esclusi].astype(np.intp), minlength=K)
    stampa_corpo(corpo, base_esclusi)
    for nome in risultati_insiemi:
        stampa_insieme(risultati_insiemi[nome])

    out = Path(a.out)
    if not out.is_absolute():
        out = RADICE / out
    out.mkdir(parents=True, exist_ok=True)
    risultati = {
        "versione": VERSIONE,
        "device": dev,
        "limite": a.limite,
        "top": a.top,
        "parametri": {
            "pm": PM,
            "contesto_car": CONTESTO_CAR,
            "n_controllo": n_controllo,
            "n_picchi_controllo": N_PICCHI_CONTROLLO,
            "soglia_near_miss_car": SOGLIA_NEAR_MISS,
            "ripetizioni_hub": RIPETIZIONI_HUB,
            "n_hub": N_HUB,
            "lam": lam,
            "smoothing": E.SMOOTHING,
            "finestra": E.FINESTRA,
            "chiavi": str(CHIAVI),
            "checkpoint": str(CHECKPOINT),
            "hidden_dir": str(hidden_dir),
            "priorita_processo": priorita,
        },
        "corpo": {
            "n_documenti": len(doc_ids),
            "n_token": corpo.n_token,
            "n_validi": int(valid_np.sum()),
            "n_esclusi": int(corpo.esclusi.sum()),
            "esclusi_per_classe": {CLASSI[k]: int(base_esclusi[k]) for k in range(K)},
            "base_per_classe_validi": {
                CLASSI[k]: int(np.sum(corpo.cls[valid_np] == k)) for k in range(K)
            },
        },
        "insiemi": risultati_insiemi,
        "secondi_totali": round(time.perf_counter() - t_inizio, 1),
    }
    (out / "risultati.json").write_text(
        json.dumps(risultati, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8"
    )
    print("\nrisultati:", out / "risultati.json", f"({risultati['secondi_totali']} s)")
    if dev == "cuda":
        del keys, head, ctx
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
