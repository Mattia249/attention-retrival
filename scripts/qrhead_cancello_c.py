"""Cancello C della PREREG QRHead: QRRetriever in-context contro la head attuale, dentro il documento oro.

Fasi (ognuna salta il lavoro gia' fatto):
  1. velocita'   prefill a 24 layer (token/s) e ms per domanda del calcolo dell'attenzione sul prefisso
  2. esecuzione  QRRetriever sulle 499 domande valide di dev1 (finestre da 32K, 4K di sovrapposizione);
                 salva le finestre candidate in ``cancello_c/qr_finestre.jsonl`` (riprendibile)
  3. analisi     (solo CPU) recall@2K, q90@2K, rango medio, IC a cluster per documento, differenza appaiata
                 contro la head vecchia e calda, ristretta al documento oro; ``risultati.json``,
                 ``per_question.jsonl``

Scelte libere: ``runs/2026-11-27-qrhead/costanti_congelate.json`` (congelate prima di eseguire).
Uso (GPU libera): .venv/Scripts/python.exe -X utf8 scripts/qrhead_cancello_c.py [--solo-analisi]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

USCITA = RADICE / "runs" / "2026-11-27-qrhead"
CART = USCITA / "cancello_c"
COSTANTI = json.loads((USCITA / "costanti_congelate.json").read_text(encoding="utf-8"))
DOMANDE = RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl"
VALIDE = RADICE / "data/synth-v2/dev-p4-valida-dev1/valide.jsonl"
BASI = RADICE / "data/synth-v2/basi.json"
DUMP = {"vecchio": "runs/2026-11-26-dump-p4dev1-w32k", "caldo": "runs/2026-11-26-dump-p4dev1-caldo-w32k"}
BUDGETS = (1024, 2048, 4096)
N_BOOT = 2000
MARGINE_VERDETTO = 0.03


def carica_contesto():
    """Meta del dump, corpus minimo, domande dev1 e sottoinsieme valido (499)."""
    import oracolo_pool as O

    meta = json.loads((RADICE / DUMP["caldo"] / "meta.json").read_text(encoding="utf-8"))
    for nome, cartella in DUMP.items():
        m = json.loads((RADICE / cartella / "meta.json").read_text(encoding="utf-8"))
        assert m["doc_ids"] == meta["doc_ids"] and m["limiti"] == meta["limiti"], f"{nome}: corpus diverso"
        assert m["raggio_nms"] == 48 and m["n_produzione"] == 300
    corpus = O._corpus_minimo(meta, Path(meta["hidden_dir"]))
    domande = {r["qid"]: r for r in map(json.loads, DOMANDE.read_text(encoding="utf-8").splitlines())}
    # valide_grande copre anche domande di altri file (multi-hop): le 499 sono quelle del file singolo-salto
    valide = O.valide_grande(VALIDE, BASI, "dev") & set(domande)
    assert len(valide) == 499, f"valide_grande & singolo-salto = {len(valide)} domande, attese 499"
    return meta, corpus, domande, valide


# --------------------------------------------------------------------------- 1. velocita'


def misura_velocita(cfg, tok, heads, esito: dict) -> None:
    """Token/s del prefill (24 layer, finestre 32K a blocchi da 8K) e ms per domanda sul prefisso."""
    import torch

    from ar.model.attention import costruisci_prefisso
    from ar.model.backbone import Backbone
    from ar.train import data as D

    doc = "0704eff86e303236"  # documento di dev1 lungo (127K token): serve solo ai tempi, non alle teste
    ids, _ = D.tokenizza_documento(tok, D.leggi_testo(doc))
    ids = torch.as_tensor(ids[:32768]).long()
    q_ids, _ = D.codifica_domanda(tok, "Quali sono le condizioni previste per il rimborso delle spese?")
    out: dict = {"documento_di_prova": doc, "n_token_finestra": int(len(ids))}
    assert len(ids) == 32768, len(ids)
    for L in sorted({24, max(l for l, _ in heads) + 1}):
        bcfg = dataclasses.replace(cfg.backbone, layer=L)
        bb = Backbone(bcfg, device="cuda", attn_impl="sdpa")
        tutte = [(l, h) for l in (3, 7, 11, 15, 19, 23) if l < L for h in range(8)]
        costruisci_prefisso(bb, ids[:8192], blocco=8192)  # riscaldamento
        reps = []
        for _ in range(3):
            pf = costruisci_prefisso(bb, ids, blocco=8192)
            reps.append(pf.secondi)
        pf.continua(torch.as_tensor(q_ids), heads if L != 24 else tutte)  # riscaldamento
        res = {"layer": L, "prefill_32K_s": reps, "token_s": float(len(ids) / np.median(reps))}
        for nome, teste in (("teste_selezionate", [h for h in heads if h[0] < L]), ("tutte_le_teste_dei_layer_caricati", tutte)):
            ms = []
            for _ in range(10):
                s0 = pf.secondi_continuazioni
                pf.continua(torch.as_tensor(q_ids), teste)
                ms.append(1e3 * (pf.secondi_continuazioni - s0))
            res[f"ms_domanda_{nome}_prefisso_32K"] = {"n_teste": len(teste), "mediana": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "n_token_domanda": int(len(q_ids))}
        pf8 = costruisci_prefisso(bb, ids[:8192], blocco=8192)
        ms8 = []
        for _ in range(10):
            s0 = pf8.secondi_continuazioni
            pf8.continua(torch.as_tensor(q_ids), [h for h in heads if h[0] < L])
            ms8.append(1e3 * (pf8.secondi_continuazioni - s0))
        res["ms_domanda_teste_selezionate_prefisso_8K"] = float(np.median(ms8))
        res["picco_memoria_GiB"] = torch.cuda.max_memory_allocated() / 2**30
        out[f"L{L}"] = res
        print(f"velocita' L={L}: {res['token_s']:.0f} token/s; {res}", flush=True)
        del bb, pf, pf8
        torch.cuda.empty_cache()
    esito["velocita"] = out


# --------------------------------------------------------------------------- 2. esecuzione


def esegui(cfg, tok, heads, domande, valide, corpus, args) -> None:
    import torch

    from ar.eval.baselines.qrretriever import ConfigQR, QRRetriever
    from ar.model.backbone import Backbone
    from ar.train import data as D
    from dump_candidati import scegli_finestre_raggio

    c = COSTANTI["cancello_C"]
    assert c["smoothing"] == 15 and c["budget"] == 2048
    percorso = CART / "qr_finestre.jsonl"
    fatte: set[str] = set()
    if percorso.exists():
        fatte = {json.loads(r)["qid"] for r in percorso.read_text(encoding="utf-8").splitlines() if r.strip()}
    L = max(l for l, _ in heads) + 1
    bb = Backbone(dataclasses.replace(cfg.backbone, layer=L), device="cuda", attn_impl="sdpa")
    qr = QRRetriever(bb, tok, heads, ConfigQR(), scegli_finestre=scegli_finestre_raggio)
    doc_ids = corpus.doc_ids
    tempi_doc = []
    verificato = False
    t_inizio = time.perf_counter()
    for di, d in enumerate(doc_ids):
        qs = sorted((q for q in domande.values() if q["doc_id"] == d and q["qid"] in valide), key=lambda q: q["qid"])
        qs = [q for q in qs if q["qid"] not in fatte]
        if not qs:
            continue
        if args.max_docs and len(tempi_doc) >= args.max_docs:
            break
        testo = D.leggi_testo(d)
        ids, off = D.tokenizza_documento(tok, testo)
        assert off.shape == corpus.offsets[di].shape and np.array_equal(off, corpus.offsets[di]), f"{d}: tokenizzazione diversa dagli hidden w32k"
        esclusi = D.maschera_token_esclusi(testo, off)
        t0 = time.perf_counter()
        prim, sec, t = qr.punteggi_documento(ids, [q["question"] for q in qs])
        torch.cuda.synchronize()
        t_pun = time.perf_counter() - t0
        base = int(corpus.limiti[di])
        righe = []
        t1 = time.perf_counter()
        for i, q in enumerate(qs):
            rec = {"qid": q["qid"], "doc_id": d, "di": di}
            for nome, sc in (("prim", prim[i]), ("sec", sec[i])):
                f = qr.finestre(sc, esclusi)
                if not verificato:  # la copia locale coincide con la funzione di dump_candidati
                    lim = np.array([0, len(ids)], dtype=np.int64)
                    import ar.train.eval_rapida as E

                    lo, hi = E.indici_smoothing(lim, 15, sc.device)
                    sm = E.smussa(sc, torch.from_numpy(~esclusi).to(sc.device), lo, hi)
                    ref = scegli_finestre_raggio(sm, lim, 96, 48, 300)
                    assert [x[:3] for x in ref] == [x[:3] for x in f], "NMS: copia e dump_candidati divergono"
                    verificato = True
                rec[nome] = [[base + a, base + b, round(float(v), 8)] for (_d, a, b, v) in f]
            righe.append(rec)
        t_picchi = time.perf_counter() - t1
        with percorso.open("a", encoding="utf-8") as fh:
            for r in righe:
                fh.write(json.dumps(r) + "\n")
        info = {
            "doc": d,
            "n_token": int(len(ids)),
            "n_domande": len(qs),
            "n_finestre": int(t.n_neutre),
            "prefill_s": t.prefill_s,
            "neutra_s": t.neutra_s,
            "continuazioni_s": t.continuazioni_s,
            "n_domande_finestra": t.n_domande_finestra,
            "secondi_punteggi": t_pun,
            "secondi_picchi": t_picchi,
        }
        tempi_doc.append(info)
        print(
            f"[{di + 1}/{len(doc_ids)}] {d}: {len(ids)} token, {len(qs)} domande, {t.n_neutre} finestre, "
            f"prefill {t.prefill_s:.1f}s ({t.n_token_prefill / max(t.prefill_s, 1e-9):.0f} tok/s), "
            f"{1e3 * t.continuazioni_s / max(1, t.n_domande_finestra):.0f} ms/(domanda,finestra), picchi {t_picchi:.1f}s "
            f"(totale {time.perf_counter() - t_inizio:.0f}s)",
            flush=True,
        )
        with (CART / "tempi_documenti.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        del prim, sec
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 3. analisi


def _metriche_lista(finestre, corpus, q, di):
    """Metriche dalla lista di finestre ``(d, a, b, v)`` (token globali) con il codice di produzione."""
    from ar.train import eval_rapida as E

    r = E._riga_metriche(finestre, corpus, q, list(BUDGETS), 2048)
    r["q90@2K"] = float(r["copertura@2K"] >= 0.9)
    n = r["n_finestre"]
    r["rango_oro_penalizzato"] = r["rango_oro"] if r["rango_oro"] is not None else n + 1
    r["token_restituiti_2K"] = r["n_token_restituiti"]
    return r


def analisi(domande, valide, corpus, meta) -> dict:
    import oracolo_pool as O
    from ar.train import eval_rapida as E

    c = COSTANTI["cancello_C"]
    doc_idx = {d: i for i, d in enumerate(corpus.doc_ids)}
    qr_righe = {}
    for r in (CART / "qr_finestre.jsonl").read_text(encoding="utf-8").splitlines():
        if r.strip():
            x = json.loads(r)
            qr_righe[x["qid"]] = x
    mancanti = sorted(valide - set(qr_righe))
    if mancanti:
        raise SystemExit(f"{len(mancanti)} domande valide senza finestre QRRetriever (esecuzione incompleta)")

    # --- gate di riproduzione sui dump (come oracolo_pool): ricalcolo del recall della lista RRF intera ---
    dumps = {}
    gate = {}
    for nome, cartella in DUMP.items():
        m = json.loads((RADICE / cartella / "meta.json").read_text(encoding="utf-8"))
        righe = {}
        for riga in (RADICE / cartella / "candidati.jsonl").read_text(encoding="utf-8").splitlines():
            if riga.strip():
                x = json.loads(riga)
                righe[x["qid"]] = x
        P = np.zeros((len(righe), 5))
        bud = (1024, 2048, 4096, 8192, 12288)
        for i, x in enumerate(righe.values()):
            di = doc_idx[x["doc_id"]]
            cs, ce = int(x["oro"]["cs"]), int(x["oro"]["ce"])
            lista = [tuple(w[:4]) for w in x["rrf"]]
            for j, b in enumerate(bud):
                P[i, j] = E.copertura_oro(E.applica_budget(lista, b), corpus, di, [(cs, ce)])
        nomi = [E._nome_budget(b) for b in bud]
        rec = {f"recall@{n}": float((P[:, j] >= E.SOGLIA_COPERTURA).mean()) for j, n in enumerate(nomi)}
        scarto = max(abs(rec[k] - m["controllo_recall_rrf_prior"][k]) for k in rec)
        gate[nome] = {"scarto_max": scarto, "ricalcolato": rec}
        assert scarto <= 2e-5, f"gate di riproduzione fallito per {nome}: {scarto}"
        dumps[nome] = righe

    sistemi: dict[str, dict[str, dict]] = {}

    def aggiungi(nome, qid, r, q, extra=None):
        r = dict(r)
        r.update({"qid": qid, "doc_id": q["doc_id"], "type": q["type"], "lingua": q.get("lingua"), "sistema": nome})
        if extra:
            r.update(extra)
        sistemi.setdefault(nome, {})[qid] = r

    qids = sorted(valide)
    for qid in qids:
        q = domande[qid]
        di = doc_idx[q["doc_id"]]
        x = qr_righe[qid]
        assert x["di"] == di
        for nome, chiave in (("qrretriever", "prim"), ("qrretriever_norm", "sec")):
            f = [(di, a, b, v) for a, b, v in x[chiave]]
            aggiungi(nome, qid, _metriche_lista(f, corpus, q, di), q)
        for ck, righe in dumps.items():
            r = righe[qid]
            rrf_doc = [tuple(w[:4]) for w in r["rrf"] if int(w[0]) == di]
            head_doc = [tuple(w[:4]) for w in r["head"] if int(w[0]) == di]
            aggiungi(f"head_{ck}_rrf_doc", qid, _metriche_lista(rrf_doc, corpus, q, di), q)
            aggiungi(f"head_{ck}_head_doc", qid, _metriche_lista(head_doc, corpus, q, di), q)
            glob = [tuple(w[:4]) for w in r["rrf"]]
            aggiungi(f"head_{ck}_rrf_globale", qid, _metriche_lista(glob, corpus, q, di), q)

    doc_num = {d: i for i, d in enumerate(sorted({domande[q]["doc_id"] for q in qids}))}
    cluster = np.array([doc_num[domande[q]["doc_id"]] for q in qids])
    uno = np.ones(len(qids))

    def vett(sis, chiave):
        return np.array([float(sistemi[sis][q][chiave]) for q in qids])

    def ic(x):
        return O._ic_rapporto(x, uno, cluster, N_BOOT)

    risultati: dict = {"costanti": c, "gate_riproduzione": gate, "n_domande": len(qids), "n_documenti": len(doc_num), "sistemi": {}}
    for nome in sistemi:
        rg = np.array([sistemi[nome][q]["rango_oro"] if sistemi[nome][q]["rango_oro"] is not None else np.nan for q in qids])
        pen = vett(nome, "rango_oro_penalizzato")
        tok = vett(nome, "token_restituiti_2K")
        risultati["sistemi"][nome] = {
            "recall@1K": ic(vett(nome, "recall@1K")),
            "recall@2K": ic(vett(nome, "recall@2K")),
            "recall@4K": ic(vett(nome, "recall@4K")),
            "q90@2K": ic(vett(nome, "q90@2K")),
            "rango_medio_con_oro_toccato": float(np.nanmean(rg)),
            "rango_mediano_con_oro_toccato": float(np.nanmedian(rg)),
            "quota_oro_mai_toccato": float(np.isnan(rg).mean()),
            "rango_medio_penalizzato": float(pen.mean()),
            "quota_lista_sotto_2048_token": float((tok < 2048).mean()),
            "token_medi_restituiti": float(tok.mean()),
            "n_finestre_medio": float(np.mean([sistemi[nome][q]["n_finestre"] for q in qids])),
        }
    # --- differenze appaiate (a cluster per documento) -------------------------------------------------
    confronti = {}
    for var in ("qrretriever", "qrretriever_norm"):
        for ck in ("caldo", "vecchio"):
            for lista in ("rrf_doc", "head_doc"):
                b = f"head_{ck}_{lista}"
                d = {}
                for metrica in ("recall@2K", "q90@2K", "recall@1K", "recall@4K"):
                    d[metrica] = O._ic_rapporto(vett(var, metrica) - vett(b, metrica), uno, cluster, N_BOOT)
                confronti[f"{var} - {b}"] = d
    # per tipo (descrittivo)
    per_tipo = {}
    for tipo in sorted({domande[q]["type"] for q in qids}):
        sel = np.array([domande[q]["type"] == tipo for q in qids])
        per_tipo[tipo] = {
            "n": int(sel.sum()),
            "qrretriever_recall@2K": float(vett("qrretriever", "recall@2K")[sel].mean()),
            "head_caldo_rrf_doc_recall@2K": float(vett("head_caldo_rrf_doc", "recall@2K")[sel].mean()),
            "head_vecchio_rrf_doc_recall@2K": float(vett("head_vecchio_rrf_doc", "recall@2K")[sel].mean()),
        }
    risultati["confronti_appaiati"] = confronti
    risultati["per_tipo"] = per_tipo
    prim = confronti["qrretriever - head_caldo_rrf_doc"]["recall@2K"]
    passa = prim is not None and prim[0] >= MARGINE_VERDETTO and prim[1] > 0
    risultati["verdetto"] = {
        "criterio": c["verdetto"],
        "differenza_recall@2K_vs_caldo_rrf_doc": prim,
        "esito": "PASSA" if passa else "NON PASSA",
    }
    with (CART / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for nome in sistemi:
            for q in qids:
                f.write(json.dumps(sistemi[nome][q], ensure_ascii=False) + "\n")
    return risultati


def stampa(ris: dict) -> None:
    def f(x):
        return "-" if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:5.1f};{100 * x[2]:5.1f}]"

    print(f"\n== cancello C: {ris['n_domande']} domande, {ris['n_documenti']} documenti ==")
    print(f"{'sistema':28s} {'recall@2K':>22s} {'q90@2K':>22s} {'rango (toccato)':>16s} {'oro mai':>8s} {'<2048tok':>9s}")
    for nome, s in ris["sistemi"].items():
        print(f"{nome:28s} {f(s['recall@2K']):>22s} {f(s['q90@2K']):>22s} {s['rango_medio_con_oro_toccato']:16.2f} {100 * s['quota_oro_mai_toccato']:7.1f}% {100 * s['quota_lista_sotto_2048_token']:8.1f}%")
    print("\ndifferenze appaiate (punti, IC a cluster per documento):")
    for k, d in ris["confronti_appaiati"].items():
        print(f"  {k:52s} recall@2K {f(d['recall@2K'])}   q90@2K {f(d['q90@2K'])}")
    print("\nverdetto:", ris["verdetto"]["esito"], f(ris["verdetto"]["differenza_recall@2K_vs_caldo_rrf_doc"]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solo-analisi", action="store_true")
    p.add_argument("--salta-velocita", action="store_true")
    p.add_argument("--solo-velocita", action="store_true")
    p.add_argument("--max-docs", type=int, default=0, help="prova: solo i primi N documenti (non per il verdetto)")
    args = p.parse_args(argv)
    CART.mkdir(parents=True, exist_ok=True)

    from sistema_finale import _priorita_processo

    priorita = _priorita_processo()
    print("priorita' processo (letta):", priorita, flush=True)
    meta, corpus, domande, valide = carica_contesto()
    esito_path = CART / "velocita.json"
    if not args.solo_analisi:
        import ar
        from transformers import AutoTokenizer

        cfg = ar.config.load(RADICE / "configs", verbose=False)
        tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
        rt = json.loads((USCITA / "risultati_teste.json").read_text(encoding="utf-8"))
        heads = [tuple(h) for h in rt["insieme_usato"]]
        print("teste usate:", heads, flush=True)
        if args.solo_velocita:
            ev: dict = {"priorita_processo": priorita}
            misura_velocita(cfg, tok, heads, ev)
            esito_path.write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
            return 0
        if not args.salta_velocita and not esito_path.exists():
            ev: dict = {"priorita_processo": priorita}
            misura_velocita(cfg, tok, heads, ev)
            esito_path.write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
        esegui(cfg, tok, heads, domande, valide, corpus, args)
        if args.max_docs:
            return 0
    ris = analisi(domande, valide, corpus, meta)
    ris["priorita_processo"] = priorita
    if esito_path.exists():
        ris["velocita"] = json.loads(esito_path.read_text(encoding="utf-8"))
    tempi = [json.loads(r) for r in (CART / "tempi_documenti.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    if tempi:
        ris["tempi_esecuzione"] = {
            "n_documenti": len(tempi),
            "token_prefill": sum(t["n_token"] for t in tempi),
            "prefill_s": sum(t["prefill_s"] for t in tempi),
            "neutra_s": sum(t["neutra_s"] for t in tempi),
            "continuazioni_s": sum(t["continuazioni_s"] for t in tempi),
            "n_domande_finestra": sum(t["n_domande_finestra"] for t in tempi),
            "ms_per_domanda_finestra": 1e3 * sum(t["continuazioni_s"] for t in tempi) / sum(t["n_domande_finestra"] for t in tempi),
            "secondi_totali_punteggi": sum(t["secondi_punteggi"] for t in tempi),
            "secondi_picchi": sum(t["secondi_picchi"] for t in tempi),
        }
    (CART / "risultati.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")
    stampa(ris)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
