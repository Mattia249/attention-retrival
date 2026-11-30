"""Riordino multi-vettore a profondita' K sui dump di ``dump_candidati.py`` (nessun LLM, nessun training).

Definizioni, criterio e arresto: ``runs/2026-11-27-riordino-multivettore/PREREG.md`` (scritto PRIMA del
codice). Per ogni domanda del dump si riordinano le prime K finestre della lista RRF di produzione con il
punteggio MaxSim (``ar.search.riordino``), si impacchetta con ``applica_budget`` a 1K/2K/4K/8K/12K e si
misurano recall (copertura >= 50% del primo span) e q90 (copertura >= 90%) col confronto appaiato con la
produzione (bootstrap a cluster per documento).

Gate di riproduzione (PREREG §2), eseguito PRIMA di qualsiasi risultato, esito in ``gate.json``; se
fallisce lo script si ferma con codice 2 e non calcola nessun numero:
  (a) su 20 domande il punteggio per token di produzione ricalcolato con ``g_per_token`` (hidden + head +
      query), con smoothing e prior di documento come produzione, riproduce le finestre ``head`` del dump
      (errore relativo massimo <= 1e-2);
  (b) K = 0 (nessun riordino) riproduce i recall del ``meta.json`` del dump (scarto <= 2e-5);
  (c) T = 1 ==> il MaxSim coincide col massimo sulla finestra del punteggio per token (anche su dati reali).

Uso (una run per dump; GPU libera, mai Strata):
  .venv/Scripts/python.exe -X utf8 scripts/riordino_multivettore.py --dump dump-p4dev1-w32k \\
      --nome-set p4dev1-vecchio --cache-domande data/hidden/domande-p4-dev1.pt \\
      --valide data/synth-v2/dev-p4-valida-dev1/valide.jsonl
  .venv/Scripts/python.exe -X utf8 scripts/riordino_multivettore.py --riepilogo
"""

from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from oracolo_pool import _ic_rapporto, valide_grande  # noqa: E402
from sistema_finale import _priorita_processo  # noqa: E402

VERSIONE = "riordino_multivettore-v1"
RUN = RADICE / "runs" / "2026-11-27-riordino-multivettore"
BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI = ["1K", "2K", "4K", "8K", "12K"]
KS = (128, 400)
TOL_GATE_A = 1e-2
TOL_GATE_B = 2e-5
N_GATE = 20
SETS = {
    "p4dev1-vecchio": "dump-p4dev1-w32k",
    "p2r1-vecchio": "dump-g1-p2r1-w32k",
    "lunadev-vecchio": "dump-g1-lunadev-w32k",
    "p4dev1-caldo": "dump-p4dev1-caldo-w32k",
    "p2r1-caldo": "dump-p2r1-caldo-w32k",
    "lunadev-caldo": "dump-lunadev-caldo-w32k",
    "p4dev1-freddo": "dump-p4dev1-freddo-w32k",
    "p2r1-freddo": "dump-p2r1-freddo-w32k",
    "lunadev-freddo": "dump-lunadev-freddo-w32k",
}


def _percorso(p: str) -> Path:
    x = Path(p)
    return x if x.is_absolute() else RADICE / x


class Log:
    """Stampa e scrive su ``log.txt`` nella cartella di output."""

    def __init__(self, path: Path):
        self.f = path.open("w", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


# ---------------------------------------------------------------------------------------------------
# punteggi MaxSim delle finestre candidate
# ---------------------------------------------------------------------------------------------------


def maxsim_candidati(head, qq, ww, keys, cand, k: int):
    """MaxSim (numpy float64 [k]) delle prime ``k`` finestre ``cand`` (``(doc, a, b, ...)``, token globali)."""
    import torch

    from ar.search import riordino as R

    k = min(k, len(cand))
    a = np.array([c[1] for c in cand[:k]], dtype=np.int64)
    b = np.array([c[2] for c in cand[:k]], dtype=np.int64)
    lung = int((b - a).max())
    idx = a[:, None] + np.arange(lung)[None, :]
    maschera = idx < b[:, None]
    idx = np.minimum(idx, keys.shape[0] - 1)
    dev = keys.device
    kf = keys[torch.from_numpy(idx).to(dev)]  # [k, lung, d] fp16
    s = R.punteggi_finestre_maxsim(qq, ww, kf.float(), torch.from_numpy(maschera).to(dev), head.activation)
    return s.double().cpu().numpy()


# ---------------------------------------------------------------------------------------------------
# gate di riproduzione
# ---------------------------------------------------------------------------------------------------


def gate(ctx, log) -> dict:
    """Esegue (a), (b), (c); ritorna il dizionario di ``gate.json`` (con ``ok``)."""
    import torch

    from ar.search import riordino as R
    from ar.train import eval_rapida as E
    from dump_candidati import scegli_finestre_raggio

    head, corpus, keys, dev = ctx["head"], ctx["corpus"], ctx["keys"], ctx["dev"]
    lim = corpus.limiti
    n_tok = int(lim[-1])
    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(lim, E.SMOOTHING, dev)
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    lam = float(ctx["meta"]["lam"])

    # ---- (a) punteggio per token ricalcolato con g_per_token, vs finestre 'head' del dump -------------
    err_max, id_ok, n_conf, sig_err = 0.0, 0, 0, 0.0
    dettagli = []
    t1_err = 0.0
    with torch.no_grad():
        for r in ctx["righe"][:N_GATE]:
            qq, ww = ctx["query"](r["qid"])
            f = torch.cat(
                [
                    R.g_per_token(qq, ww, keys[i : i + 65536], head.activation).sum(0)
                    for i in range(0, n_tok, 65536)
                ]
            )
            sm = E.smussa(f, validi, lo, hi)
            sig = float(sm[validi].std())
            lp = torch.tensor(r["lp"], dtype=torch.float32, device=dev)[dtok]
            smp = torch.where(torch.isinf(sm), sm, sm + lam * sig * lp)
            fh = scegli_finestre_raggio(smp, lim, 96, int(ctx["meta"]["raggio_nms"]), int(ctx["meta"]["n_picchi_diag"]))
            dump_h = r["head"]
            n = min(len(fh), len(dump_h))
            e = 0.0
            for (d, a, b, v), w in zip(fh[:n], dump_h[:n], strict=True):
                id_ok += int((d, a, b) == tuple(w[:3]))
                e = max(e, abs(v - w[3]) / max(abs(w[3]), 1e-9))
            err_max = max(err_max, e)
            n_conf += n
            sig_err = max(sig_err, abs(sig - r["sig"]) / abs(r["sig"]))
            dettagli.append({"qid": r["qid"], "n_finestre_confrontate": n, "n_dump": len(dump_h), "errore_rel_max": e})
            # ---- (c) T = 1 su dati reali: MaxSim di una finestra == max del punteggio per token ----------
            q1, w1 = qq[:1], ww[:1]
            for c in r["rrf"][:30]:
                a, b = int(c[1]), int(c[2])
                kw = keys[a:b].float()
                ms = float(R.punteggio_finestra_maxsim(q1, w1, kw, head.activation))
                pt = float(head.score(q1, w1, kw).max())
                t1_err = max(t1_err, abs(ms - pt) / max(abs(pt), 1e-6))
    gate_a = err_max <= TOL_GATE_A and n_conf > 0

    # ---- (b) K = 0 sull'intero dump: recall == meta['controllo_recall_rrf_prior'] ---------------------
    cov0 = ctx["copertura"](None)  # lista [n, 5] di copertura con la lista invariata (K = 0)
    recall = {f"recall@{n}": float((cov0[:, j] >= E.SOGLIA_COPERTURA).mean()) for j, n in enumerate(NOMI)}
    atteso = ctx["meta"]["controllo_recall_rrf_prior"]
    scarto = {k: abs(recall[k] - atteso[k]) for k in recall}
    gate_b = max(scarto.values()) <= TOL_GATE_B
    gate_c = t1_err <= TOL_GATE_A
    g = {
        "dump": ctx["dump"],
        "versione": VERSIONE,
        "a": {
            "descrizione": (
                "punteggio per token ricalcolato con ar.search.riordino.g_per_token (somma sui t), smoothing 15 e "
                "prior di documento come produzione (sm + lam*sig*lp, con sig ricalcolato e lp dal dump, "
                "arrotondato a 4 decimali), picchi NMS (raggio del meta) vs le finestre 'head' del dump: "
                "confronto per posizione di rango del punteggio salvato nel dump (che include il prior)"
            ),
            "n_domande": min(N_GATE, len(ctx["righe"])),
            "n_finestre_confrontate": n_conf,
            "finestre_identiche_per_rango": id_ok,
            "errore_relativo_max": err_max,
            "errore_relativo_sig_max": sig_err,
            "tolleranza": TOL_GATE_A,
            "ok": bool(gate_a),
            "per_domanda": dettagli,
        },
        "b": {
            "recall_ricalcolato_K0": recall,
            "recall_meta": {k: atteso[k] for k in recall},
            "scarto_max": max(scarto.values()),
            "tolleranza": TOL_GATE_B,
            "ok": bool(gate_b),
        },
        "c": {
            "descrizione": "T=1: |MaxSim - max_s punteggio_per_token| / |.| sulle prime 30 finestre RRF di 20 domande reali; "
            "e test unitario tests/test_riordino.py::test_t1_coincide_col_massimo_del_punteggio_per_token",
            "errore_relativo_max": t1_err,
            "tolleranza": TOL_GATE_A,
            "ok": bool(gate_c),
        },
    }
    g["ok"] = bool(gate_a and gate_b and gate_c)
    return g


# ---------------------------------------------------------------------------------------------------
# statistiche
# ---------------------------------------------------------------------------------------------------


def _pt(x):
    return None if x is None else [round(100 * v, 3) for v in x]


def _stat_insieme(S: list[dict], n_boot: int) -> dict:
    """Per ogni K e variante: recall (>=50%) e q90 (>=90%) a ogni budget, produzione/nuovo/differenza (punti)."""
    doc = np.array([x["doc"] for x in S])
    uno = np.ones(len(S))
    out: dict = {"n": len(S), "n_doc": len(set(doc.tolist()))}
    for kk in sorted(S[0]["k"], key=int):
        for var in ("riord", "s2"):
            blocco = {}
            for soglia, tag in ((0.5, "recall"), (0.9, "q90")):
                for j, n in enumerate(NOMI):
                    p = np.array([x["prod"][j] >= soglia for x in S], float)
                    v = np.array([x["k"][kk][var][j] >= soglia for x in S], float)
                    blocco[f"{tag}@{n}"] = {
                        "prod": _pt(_ic_rapporto(p, uno, doc, n_boot)),
                        var: _pt(_ic_rapporto(v, uno, doc, n_boot)),
                        "diff_punti": _pt(_ic_rapporto(v - p, uno, doc, n_boot)),
                    }
            out[f"K{kk}_{var}"] = blocco
    return out


# ---------------------------------------------------------------------------------------------------
# riepilogo e verdetto (PREREG §3)
# ---------------------------------------------------------------------------------------------------


def riepilogo() -> int:
    rs = {}
    for nome in SETS:
        p = RUN / nome / "risultati.json"
        if p.is_file():
            rs[nome] = json.loads(p.read_text(encoding="utf-8"))
    righe = []

    def fm(x):
        return "-" if x is None else f"{x[0]:+6.2f} [{x[1]:+6.2f};{x[2]:+6.2f}]"

    def fr(x):
        return "-" if x is None else f"{x[0]:6.2f}"

    for var in ("riord", "s2"):
        righe.append(f"\n=== Delta recall@2K (punti, IC 95% appaiato a cluster per documento), variante {var} ===")
        righe.append(f"{'set':18s} {'insieme':8s} {'n':>5s} {'K':>4s} {'prod@2K':>8s} {'nuovo@2K':>9s}  {'delta@2K':>22s}")
        for nome, r in rs.items():
            for ins, t in r["insiemi"].items():
                for kk in KS:
                    b = t.get(f"K{kk}_{var}", {}).get("recall@2K")
                    if b:
                        righe.append(
                            f"{nome:18s} {ins:8s} {t['n']:5d} {kk:4d} {fr(b['prod']):>8s} {fr(b[var]):>9s}  {fm(b['diff_punti']):>22s}"
                        )
    righe.append("\n=== Recall @1K/2K/4K/8K/12K e q90, produzione -> riordino K=128 (insiemi primari) ===")
    for nome, r in rs.items():
        for ins, t in r["insiemi"].items():
            b = t.get("K128_riord")
            if not b:
                continue
            for tag in ("recall", "q90"):
                cel = "  ".join(
                    f"{n}:{fr(b[f'{tag}@{n}']['prod'])}->{fr(b[f'{tag}@{n}']['riord'])}({b[f'{tag}@{n}']['diff_punti'][0]:+.1f})"
                    for n in NOMI
                )
                righe.append(f"{nome:18s} {ins:8s} {tag:6s} {cel}")

    # ---- verdetto ---------------------------------------------------------------------------------
    v: dict = {"criterio": "PREREG §3 (primario: dev1 valide, K=128, checkpoint vecchio)"}
    prim = None
    if "p4dev1-vecchio" in rs:
        prim = rs["p4dev1-vecchio"]["insiemi"].get("valide", {}).get("K128_riord", {}).get("recall@2K")
    if prim:
        d, lo, hi = prim["diff_punti"]
        v["primario"] = {"delta_2K_punti": d, "ic95": [lo, hi], "ok_delta_ge_1": d >= 1.0, "ok_limite_inferiore_gt_0": lo > 0}
    perdite = {}
    for s in ("p2r1", "lunadev"):
        for c in ("vecchio", "caldo", "freddo"):
            r = rs.get(f"{s}-{c}")
            if r:
                b = r["insiemi"]["tutte"]["K128_riord"]["recall@2K"]["diff_punti"]
                perdite[f"{s}-{c}"] = {"delta_2K_punti": b[0], "ic95": [b[1], b[2]], "perdita_oltre_1_punto": b[0] < -1.0}
    v["secondari_p2r1_lunadev_K128"] = perdite
    tm = rs.get("p4dev1-vecchio", {}).get("tempo_riordino_ms", {}).get("K128")
    if tm:
        v["costo_K128_ms"] = {**tm, "ok_p95_le_30": tm["p95"] <= 30.0, "ok_p50_le_30": tm["p50"] <= 30.0}
    v["limite_p95_query_di_prodotto"] = "non valutato qui: il limite di prodotto non e' nella PREREG (solo il costo del riordino)"
    if prim and perdite and tm:
        ok = (
            prim["diff_punti"][0] >= 1.0
            and prim["diff_punti"][1] > 0
            and not any(x["perdita_oltre_1_punto"] for x in perdite.values())
            and tm["p95"] <= 30.0
        )
        v["supera_il_primario"] = bool(ok)
        v["nota"] = "solo applicazione del criterio fissato; la promozione non e' decisa qui"
    righe.append("\n=== Verdetto secondo la PREREG ===\n" + json.dumps(v, ensure_ascii=False, indent=1))
    testo = "\n".join(righe)
    print(testo)
    (RUN / "riepilogo.txt").write_text(testo, encoding="utf-8")
    (RUN / "riepilogo.json").write_text(json.dumps({"verdetto": v}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump")
    p.add_argument("--nome-set")
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--cache-domande", default=None, help="default: <hidden_dir>/domande.pt")
    p.add_argument("--valide", default=None)
    p.add_argument("--basi", default=str(RADICE / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--solo-gate", action="store_true")
    p.add_argument("--riepilogo", action="store_true")
    a = p.parse_args(argv)
    if a.riepilogo:
        return riepilogo()
    if not a.dump or not a.nome_set:
        p.error("servono --dump e --nome-set")

    priorita = _priorita_processo()
    out = RUN / a.nome_set
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    log("priorita' processo (letta):", priorita, "| dump", a.dump, "| set", a.nome_set)
    if priorita != "alta":
        log("ATTENZIONE: priorita' non alta. PRIORITA' LETTA: " + priorita.upper())

    import torch

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.search import riordino as R
    from ar.train import data as D
    from ar.train import eval_rapida as E

    rifiuta_se_strata("riordino_multivettore")
    t_inizio = time.perf_counter()
    cart = RADICE / "runs" / f"{a.data_run}-{a.dump}"
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    if meta.get("raggio_nms") != 48 or int(meta["n_produzione"]) != 300:
        raise SystemExit(f"{a.dump}: raggio_nms={meta.get('raggio_nms')} n_produzione={meta['n_produzione']}")
    righe = [json.loads(x) for x in (cart / "candidati.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    domande = D.leggi_jsonl(str(_percorso(meta["domande"])))
    dq = {q["qid"]: q for q in domande}
    doc_ids = list(meta["doc_ids"])
    dev = "cuda"
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    corpus = E.CorpusDev.carica(meta["hidden_dir"], doc_ids)
    if corpus.limiti.tolist() != list(meta["limiti"]):
        raise SystemExit("limiti del corpus != meta.json del dump")
    cache = Path(a.cache_domande) if a.cache_domande else Path(meta["hidden_dir"]) / "domande.pt"
    cache = _percorso(str(cache))
    hq = E.domande_in_cache(cache, [dq[r["qid"]] for r in righe])
    if hq is None:
        raise SystemExit(f"cache delle domande mancante o incompleta: {cache}")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(_percorso(meta["checkpoint"]), map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.calcola_keys(head, corpus, dev)
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    log(f"corpus {corpus.n_token} token, {len(doc_ids)} documenti, {len(righe)} domande, cache {cache.name}, checkpoint {meta['checkpoint']}")

    def query(qid):
        h, ini = hq[qid]
        qq, ww = head.queries(h.to(dev).to(dt))
        return qq[ini:].float(), ww[ini:].float()

    def cov_lista(r, lista):
        di = doc_idx[r["doc_id"]]
        sp = [(int(r["oro"]["cs"]), int(r["oro"]["ce"]))]
        return [E.copertura_oro(E.applica_budget(lista, b), corpus, di, sp) for b in BUDGETS]

    def copertura(k):
        """Copertura a ogni budget della lista di produzione (k=None: invariata == riordino con K=0)."""
        res = []
        for r in righe:
            lista = [tuple(x) for x in r["rrf"]]
            if k is None:
                lista, _ = R.riordina(lista, [], r["lp"], 0)
            res.append(cov_lista(r, lista))
        return np.array(res)

    ctx = {"dump": a.dump, "meta": meta, "righe": righe, "head": head, "corpus": corpus, "keys": keys, "dev": dev,
           "query": query, "copertura": copertura}

    with torch.no_grad():
        g = gate(ctx, log)
    (out / "gate.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    if not g["ok"]:
        log("GATE DI RIPRODUZIONE FALLITO: nessun risultato calcolato.")
        log(json.dumps({k: g[k] for k in ("a", "b", "c")}, ensure_ascii=False, indent=1)[:3000])
        return 2
    log(f"gate ok: (a) err rel max {g['a']['errore_relativo_max']:.2e} su {g['a']['n_finestre_confrontate']} finestre "
        f"({g['a']['finestre_identiche_per_rango']} identiche per rango); (b) scarto max {g['b']['scarto_max']:.2e}; "
        f"(c) T=1 err {g['c']['errore_relativo_max']:.2e}")
    if a.solo_gate:
        return 0

    # ---- insiemi -----------------------------------------------------------------------------------
    ammesse = valide_grande(_percorso(a.valide), _percorso(a.basi), a.split) if a.valide else None

    # ---- passata: riordino, impacchettamento, tempi ------------------------------------------------
    prod_cov = copertura(None)
    pq = []
    tempi = {f"K{k}": [] for k in KS}
    with torch.no_grad():
        for i, r in enumerate(righe):
            lista = [tuple(x) for x in r["rrf"]]
            qq, ww = query(r["qid"])
            rec = {"qid": r["qid"], "doc": r["doc_id"], "type": r["type"], "lingua": r["lingua"],
                   "valida": (ammesse is None) or (r["qid"] in ammesse), "prod": [float(x) for x in prod_cov[i]], "k": {}}
            for k in KS:
                t0 = time.perf_counter()
                s = maxsim_candidati(head, qq, ww, keys, lista, k)  # include gather + matmul + max + sync (.cpu())
                nuova, pp = R.riordina(lista, s, r["lp"], k)
                t1 = time.perf_counter()
                s2 = R.riordina_s2(lista, pp, k)
                if i >= 10:  # le prime domande scaldano la GPU
                    tempi[f"K{k}"].append((t1 - t0) * 1e3)
                rec["k"][str(k)] = {"riord": cov_lista(r, nuova), "s2": cov_lista(r, s2), "ms": round((t1 - t0) * 1e3, 3)}
            pq.append(rec)
            if (i + 1) % 200 == 0:
                log(f"{i + 1}/{len(righe)}  {time.perf_counter() - t_inizio:.0f}s")

    with (out / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rec in pq:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    insiemi = {"valide": [x for x in pq if x["valida"]], "tutte": pq} if ammesse is not None else {"tutte": pq}
    ris = {
        "versione": VERSIONE,
        "dump": a.dump,
        "nome_set": a.nome_set,
        "checkpoint": meta["checkpoint"],
        "domande": meta["domande"],
        "n_domande": len(pq),
        "ks": list(KS),
        "definizioni": {
            "recall": "copertura >= 50% del primo span oro, dopo applica_budget",
            "q90": "copertura >= 90% del primo span oro, dopo applica_budget",
            "sigma": "deviazione standard (ddof=0) dei punteggi MaxSim delle K candidate; prior lam=0.5",
            "s2": "RRF k=60 pesi 1:1 tra rango di produzione e rango del riordino (per identita' di finestra)",
            "diff_punti": f"riordino - produzione, appaiato per domanda; IC 95 per cento, bootstrap a cluster per documento (n_boot={a.n_boot})",
        },
        "gate_ok": True,
        "priorita_processo": priorita,
        "tempo_riordino_ms": {
            k: {"p50": round(stt.median(v), 2), "p95": round(sorted(v)[max(0, int(np.ceil(0.95 * len(v))) - 1)], 2),
                "media": round(float(np.mean(v)), 2), "n": len(v)}
            for k, v in tempi.items()
        },
        "tempo_nota": "ms per domanda: gather delle chiavi delle K finestre + MaxSim su GPU + riordino/prior (sync inclusa); "
        "esclusi head.queries e la costruzione della lista RRF (identici alla produzione); GPU RTX 3090, chiavi fp16 in VRAM",
        "secondi_totali": round(time.perf_counter() - t_inizio, 1),
        "insiemi": {nome: _stat_insieme(S, a.n_boot) for nome, S in insiemi.items() if S},
    }
    # priorita' riletta a fine run (il valore all'avvio e' quello sopra)
    ris["priorita_processo_riletta_a_fine_run"] = _priorita_processo()
    (out / "risultati.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")
    for nome, t in ris["insiemi"].items():
        for k in KS:
            for var in ("riord", "s2"):
                b = t[f"K{k}_{var}"]["recall@2K"]
                d = b["diff_punti"]
                log(f"[{a.nome_set}/{nome} n={t['n']}] K={k} {var}: recall@2K prod {b['prod'][0]:.2f} -> {b[var][0]:.2f}  "
                    f"delta {d[0]:+.2f} [{d[1]:+.2f}; {d[2]:+.2f}]")
    log("tempo riordino ms:", json.dumps(ris["tempo_riordino_ms"]), "| priorita'", priorita, "| record", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
