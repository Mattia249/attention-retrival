"""Dump dei candidati del sistema finale per l'analisi offline su CPU: una riga per domanda.

Stessa logica di ``sistema_finale`` (stessi checkpoint, hidden, ``lam``, ``scegli_finestre``, indice
BM25 a blocchi, RRF di produzione): cambia solo l'output. Al posto di tempi e metriche salva per ogni
domanda i candidati e le diagnostiche, cosi' che l'analisi si possa rifare senza GPU.

Scrive in ``runs/2026-11-26-<nome>/``:
  candidati.jsonl  una riga per domanda: ``sig``, ``lp`` (log-prior dei documenti dev), ``head``
                   (primi ``--n-testa`` picchi della lista lunga ``--n-picchi-diag``), ``bm25``
                   (400 pezzi), ``rrf`` (lista di produzione, 400), ``oro`` e ``diag``
  meta.json        parametri, versione, ``controllo_recall_rrf_prior`` (medie di recall@1K..12K della
                   lista RRF di produzione: devono coincidere con ``sistema_finale``)

Ogni finestra e' ``[doc, a, b, punteggio, c0, c1]``: ``a``/``b`` sono token globali del corpus,
``c0``/``c1`` sono caratteri DENTRO il documento (offset nel ``text.txt`` di quel documento).

Uso (GPU libera, priorita' alta):
  .venv/Scripts/python.exe -X utf8 scripts/dump_candidati.py --nome dump-p2r1 [--limite 20]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

from diagnosi_indexer import rrf  # noqa: E402
from sistema_finale import DocBM25, _priorita_processo, log_softmax_prior  # noqa: E402

VERSIONE = "dump_candidati-v1"
DATA_RUN = "2026-11-26"
BUDGETS = (1024, 2048, 4096, 8192, 12288)  # come sistema_finale
FINESTRA = 96
N_BM25 = 400  # finestre BM25 (come sistema_finale)
DOMANDE_DEFAULT = RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"
HIDDEN_DEFAULT = RADICE / "data/hidden/qwen3.5-0.8b-L12-w32k"
CHECKPOINT_DEFAULT = RADICE / "runs/2026-11-25-indexer-32k/ultimo.pt"
NOTA = (
    "c0/c1 sono caratteri DENTRO il documento (offset del text.txt di quel documento), non del "
    "corpus concatenato; a/b sono token globali (limiti[d] + token locale). 'head' e' il prefisso "
    "di n_testa della lista lunga n_picchi_diag; 'rrf' e' la lista di produzione "
    "rrf([head[:{n_produzione}], bm25]). Con --limite il corpus resta quello completo e il "
    "controllo riguarda solo le prime n_domande."
)


def _car(corpus, d: int, a: int, b: int) -> tuple[int, int]:
    """Caratteri ``[c0, c1)`` dentro il documento ``d`` dei token globali ``[a, b)``."""
    s = int(corpus.limiti[d])
    off = corpus.offsets[d]
    return int(off[a - s, 0]), int(off[b - s - 1, 1])


def _finestre_json(corpus, finestre, decimali: int = 5) -> list[list]:
    """``[doc, a, b, punteggio, c0, c1]`` per le finestre ``(doc, a, b, punteggio, ...)``.

    Per l'RRF servono piu' decimali: a rango alto la differenza fra due posizioni vicine e'
    sotto 1e-5, e 5 decimali pareggerebbero candidati distinti.
    """
    out = []
    for d, a, b, v, *_ in finestre:
        c0, c1 = _car(corpus, int(d), int(a), int(b))
        out.append([int(d), int(a), int(b), round(float(v), decimali), c0, c1])
    return out


def _distanza_oro(corpus, finestre, di: int, cs: int, ce: int) -> int | None:
    """Distanza minima in caratteri fra lo span oro ``[cs, ce)`` e le finestre del documento ``di``.

    0 se una finestra si sovrappone all'oro; ``None`` se nessuna finestra sta nel documento.
    """
    dist = None
    for d, a, b, *_ in finestre:
        if int(d) != di:
            continue
        c0, c1 = _car(corpus, int(d), int(a), int(b))
        g = max(0, cs - c1, c0 - ce)
        dist = g if dist is None else min(dist, g)
    return dist


def _max_finito(t) -> float | None:
    """Massimo dei valori finiti di un tensore 1-D (``-inf`` esclusi); ``None`` se non ce ne sono."""
    fin = t[t.isfinite()]
    return float(fin.max()) if fin.numel() else None


def _r5(x: float | None) -> float | None:
    """Arrotondamento a 5 decimali per l'output; ``None`` resta ``None``."""
    return None if x is None else round(float(x), 5)


def scegli_finestre_raggio(sm, limiti: np.ndarray, finestra: int, raggio: int, n_max: int):
    """Copia di ``E.scegli_finestre`` in cui la soppressione dopo ogni picco usa ``raggio``.

    Dopo ogni picco ``p`` si sopprimono i token con ``|t - p| < raggio`` dentro lo stesso
    documento. La finestra restituita resta di larghezza ``finestra``, centrata su ``p`` e spinta
    dentro il documento. Con ``raggio == finestra`` il risultato e' quello di ``E.scegli_finestre``.
    ``sm`` e' modificato in copia.
    """
    import torch

    sm = sm.clone()
    lim = limiti.tolist()
    out = []
    for _ in range(n_max):
        p = int(torch.argmax(sm))
        v = float(sm[p])
        if v == -math.inf:
            break
        d = bisect_right(lim, p) - 1
        s, e = lim[d], lim[d + 1]
        a = min(max(p - finestra // 2, s), max(s, e - finestra))
        out.append((d, a, min(a + finestra, e), v))
        sm[max(p - raggio + 1, s) : min(p + raggio, e)] = -math.inf
    return out


def main(argv: list[str] | None = None) -> int:
    """Dump dei candidati di ``sistema_finale`` per ogni domanda del dev (passata come lì)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nome", required=True)
    p.add_argument("--domande", default=str(DOMANDE_DEFAULT))
    p.add_argument("--hidden-dir", default=str(HIDDEN_DEFAULT))
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DEFAULT))
    p.add_argument("--prior-solo-corpus", action="store_true",
                   help="calcola IDF e normalizzazione del prior sui soli documenti interrogabili")
    p.add_argument(
        "--cache-domande",
        default=None,
        help="cache torch degli hidden delle domande (default: <hidden-dir>/domande.pt)",
    )
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--n-testa", type=int, default=400, help="picchi della head salvati in 'head'")
    p.add_argument(
        "--n-picchi-diag",
        type=int,
        default=1000,
        help="lunghezza della lista di picchi per la diagnostica dell'oro",
    )
    p.add_argument(
        "--n-produzione",
        type=int,
        default=150,
        help="picchi della head nel prefisso della lista RRF di produzione (e dist_cand_head150)",
    )
    p.add_argument(
        "--raggio-nms",
        type=int,
        default=FINESTRA,
        help="raggio di soppressione (token) dopo ogni picco della lista lunga (default: finestra)",
    )
    p.add_argument(
        "--limite",
        type=int,
        default=None,
        help="solo le prime N domande; il corpus e l'indice restano quelli completi",
    )
    args = p.parse_args(argv)
    if args.cache_domande is None:
        args.cache_domande = str(Path(args.hidden_dir) / "domande.pt")
    if args.n_produzione < 1:
        p.error("--n-produzione deve essere >= 1")
    if args.n_picchi_diag < args.n_produzione:
        p.error(f"--n-picchi-diag deve essere >= --n-produzione ({args.n_produzione})")
    if not 1 <= args.n_testa <= args.n_picchi_diag:
        p.error("--n-testa deve essere fra 1 e --n-picchi-diag")
    if args.raggio_nms < 1:
        p.error("--raggio-nms deve essere >= 1")
    if args.limite is not None and args.limite < 1:
        p.error("--limite deve essere >= 1")

    t_inizio = time.perf_counter()
    priorita = _priorita_processo()  # prima di qualunque caricamento di modello
    print("priorita' processo (letta):", priorita, flush=True)
    if priorita != "alta":
        print("ATTENZIONE: priorita' non alta. PRIORITA' LETTA: " + priorita.upper(), flush=True)

    import torch

    import ar
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.train import data as D
    from ar.train import eval_rapida as E

    rifiuta_se_strata("dump_candidati")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    dev = "cuda"

    # le domande complete decidono corpus, indice BM25 e prior: --limite taglia solo il ciclo
    domande = D.leggi_jsonl(args.domande)
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(args.hidden_dir, doc_ids)
    lim = corpus.limiti
    n_tok = int(lim[-1])
    hq = E.domande_in_cache(Path(args.cache_domande), domande)
    if hq is None:
        raise SystemExit("cache delle domande mancante: lancia prima eval_rapida")
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)

    # ---- elaborazione (come sistema_finale) -----------------------------------------------------
    keys = E.calcola_keys(head, corpus, dev)
    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(lim, E.SMOOTHING, dev)
    indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
    bmdoc = DocBM25(RADICE / "data" / "extracted", doc_ids if args.prior_solo_corpus else None)
    pos_dev = np.array([bmdoc.pos[d] for d in doc_ids])
    dtok = torch.from_numpy(np.searchsorted(lim[1:], np.arange(n_tok), side="right")).to(dev)
    doc_idx = {d: i for i, d in enumerate(doc_ids)}
    # sc[i] di IndiceFinestre e' il pezzo pezzi[ordine[i]]: stesse coordinate di finestre()
    pezzi_ord = [indice.pezzi[i] for i in indice.ordine]
    P_doc = np.array([x[0] for x in pezzi_ord], dtype=np.int64)
    P_a = np.array([x[1] for x in pezzi_ord], dtype=np.int64)
    P_b = np.array([x[2] for x in pezzi_ord], dtype=np.int64)
    chiavi_recall = [f"recall@{E._nome_budget(b)}" for b in BUDGETS]

    def punteggio_head(qq, ww):
        sc = E.punteggi_token(head, qq, ww, keys)
        return E.smussa(sc, validi, lo, hi)

    verificata = False  # il controllo di coerenza di scegli_finestre_raggio si fa una volta

    def dump_domanda(q: dict) -> tuple[dict, dict]:
        """Riga di ``candidati.jsonl`` per la domanda ``q`` e i recall di controllo (RRF di produzione)."""
        nonlocal verificata
        h, ini = hq[q["qid"]]
        qq, ww = head.queries(h.to(dev).to(dt))
        sm = punteggio_head(qq[ini:].float(), ww[ini:].float())
        sig = float(sm[validi].std())
        lp = log_softmax_prior(bmdoc.punteggi(q["question"]))[pos_dev]
        prior = torch.tensor(lp, dtype=torch.float32, device=dev)[dtok]
        smp = torch.where(torch.isinf(sm), sm, sm + args.lam * sig * prior)
        if not verificata:
            # con raggio == finestra la copia deve coincidere con E.scegli_finestre (una domanda)
            ref = E.scegli_finestre(smp, lim, FINESTRA, args.n_picchi_diag)
            copia = scegli_finestre_raggio(smp, lim, FINESTRA, FINESTRA, args.n_picchi_diag)
            if copia != ref:
                raise RuntimeError("scegli_finestre_raggio con raggio == finestra diverge da E")
            verificata = True
        fh_diag = scegli_finestre_raggio(smp, lim, FINESTRA, args.raggio_nms, args.n_picchi_diag)
        fh = fh_diag[: args.n_produzione]  # prefisso = lista di produzione (default 150)
        fb = indice.finestre(q["question"], q["lingua"], N_BM25)
        lista_rrf = rrf([fh, fb])

        # ---- oro: primo span, in caratteri e in token globali ----
        di = doc_idx[q["doc_id"]]
        s = int(lim[di])
        span0 = q["answer_char_spans"][0]
        cs, ce = int(span0[0]), int(span0[1])
        sp = D.span_in_token(corpus.offsets[di], cs, ce)
        t0, t1 = (None, None) if sp is None else (s + int(sp[0]), s + int(sp[1]))

        # ---- diagnostica: punteggi della head sull'oro e posizione nella lista lunga ----
        sm_max = smp_max = None
        if t0 is not None:
            sm_max = _max_finito(sm[t0:t1])
            smp_max = _max_finito(smp[t0:t1])
        sopra = oltre = None
        if smp_max is not None:
            sopra = sum(1 for x in fh_diag if x[3] > smp_max)
            oltre = sopra == args.n_picchi_diag
        rango_head = None
        for i, x in enumerate(fh_diag, 1):
            if E.copertura_oro([(int(x[0]), int(x[1]), int(x[2]))], corpus, di, [(cs, ce)]) > 0:
                rango_head = i
                break

        # ---- diagnostica BM25 sull'intera classifica dei pezzi ----
        sc = indice.indici[q["lingua"]].punteggi(q["question"])
        if len(sc) != len(P_doc):
            raise RuntimeError("BM25: punteggi e pezzi non allineati")
        bm_n_pos = int(np.count_nonzero(sc > 0))
        bm_pun = bm_rango = None
        if t0 is not None:
            oro_pezzi = np.flatnonzero((P_doc == di) & (P_a < t1) & (P_b > t0))
            if oro_pezzi.size:
                bm_pun = float(sc[oro_pezzi].max())
                if bm_pun > 0:
                    bm_rango = 1 + int(np.count_nonzero(sc > bm_pun))

        # ---- prior di documento: rango del documento oro fra i documenti dev ----
        prior_rango = 1 + int(np.count_nonzero(lp > lp[di]))
        prior_top1 = bool(int(np.argmax(lp)) == di)

        # ---- controllo: recall della lista di produzione, come sistema_finale ----
        rec = E._riga_metriche(lista_rrf, corpus, q, list(BUDGETS), 2048)
        recall = {k: float(rec[k]) for k in chiavi_recall}

        riga = {
            "qid": q["qid"],
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q.get("lingua"),
            "di": di,
            "sig": _r5(sig),
            "lp": [round(float(x), 4) for x in lp],
            "head": _finestre_json(corpus, fh_diag[: args.n_testa]),
            "bm25": _finestre_json(corpus, fb),
            "rrf": _finestre_json(corpus, lista_rrf, decimali=9),
            "oro": {
                "d": di,
                "cs": cs,
                "ce": ce,
                "t0": t0,
                "t1": t1,
                "spans": [[int(x), int(y)] for x, y in q["answer_char_spans"]],
            },
            "diag": {
                "head_oro_sm_max": _r5(sm_max),
                "head_oro_smp_max": _r5(smp_max),
                "head_oro_picchi_sopra": sopra,
                "head_oro_oltre_lista": oltre,
                "head_rango_oro": rango_head,
                "bm25_oro_punteggio": _r5(bm_pun),
                "bm25_oro_rango": bm_rango,
                "bm25_n_positivi": bm_n_pos,
                "dist_cand_head150": _distanza_oro(corpus, fh, di, cs, ce),
                "dist_cand_bm25": _distanza_oro(corpus, fb, di, cs, ce),
                "dist_cand_rrf": _distanza_oro(corpus, lista_rrf, di, cs, ce),
                "dist_ret_2K": _distanza_oro(
                    corpus, E.applica_budget(lista_rrf, 2048), di, cs, ce
                ),
                "dist_ret_12K": _distanza_oro(
                    corpus, E.applica_budget(lista_rrf, 12288), di, cs, ce
                ),
                "prior_rango_doc_oro": prior_rango,
                "prior_top1_ok": prior_top1,
            },
        }
        return riga, recall

    # ---- passata: una riga per domanda, scrittura in streaming -----------------------------------
    da_fare = domande if args.limite is None else domande[: args.limite]
    cartella = RADICE / "runs" / f"{DATA_RUN}-{args.nome}"
    cartella.mkdir(parents=True, exist_ok=True)
    somme = {k: 0.0 for k in chiavi_recall}
    with torch.no_grad():
        with (cartella / "candidati.jsonl").open("w", encoding="utf-8") as f:
            for n, q in enumerate(da_fare, 1):
                riga, recall = dump_domanda(q)
                for k in chiavi_recall:
                    somme[k] += recall[k]
                f.write(json.dumps(riga, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    f.flush()
                    print(f"{n}/{len(da_fare)}  {time.perf_counter() - t_inizio:.0f}s", flush=True)

    n_fatte = len(da_fare)
    controllo = {k: round(v / n_fatte, 5) for k, v in somme.items()} if n_fatte else None
    print("controllo recall rrf_prior (medie):", controllo, flush=True)
    meta = {
        "nome": args.nome,
        "versione": VERSIONE,
        "domande": args.domande,
        "n_domande": n_fatte,
        "n_domande_totali": len(domande),
        "limite": args.limite,
        "doc_ids": doc_ids,
        "limiti": lim.tolist(),
        "lam": args.lam,
        "finestra": FINESTRA,
        "n_produzione": args.n_produzione,
        "n_max_produzione": args.n_produzione,  # alias del nome precedente: meta resta additivo
        "raggio_nms": args.raggio_nms,
        "n_bm25": N_BM25,
        "n_testa": args.n_testa,
        "n_picchi_diag": args.n_picchi_diag,
        "checkpoint": str(args.checkpoint),
        "prior_solo_corpus": args.prior_solo_corpus,
        "n_documenti_prior": len(bmdoc.docs),
        "hidden_dir": str(args.hidden_dir),
        "priorita_processo": priorita,
        "secondi_totali": round(time.perf_counter() - t_inizio, 1),
        "controllo_recall_rrf_prior": controllo,
        "nota": NOTA.format(n_produzione=args.n_produzione),
    }
    (cartella / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("record:", cartella)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
