"""Diagnosi offline di una head addestrata sul dev: head vs BM25 vs RRF, in-documento, per fascia.

Uso: .venv/Scripts/python.exe -X utf8 scripts/diagnosi_indexer.py --nome diagnosi-indexer-p3l2 \
        --checkpoint runs/2026-11-25-indexer-p3l2/ultimo.pt

Sistemi (stessa metrica di ``ar.train.eval_rapida``: copertura dello span oro >= 50% entro il budget):
  head, bm25_blocchi, rrf (RRF k=60 tra le due liste di finestre), head_in_doc / bm25_in_doc
  (ricerca ristretta al documento giusto), unione_oracolo (head OR bm25: vale 2x il budget).
Budget: 1K, 2K, 4K, 8K, 12K (12288 = 128 finestre da 96 token, criterio docs/05).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BUDGETS = (1024, 2048, 4096, 8192, 12288)
K_RRF = 60
N_HEAD = 150  # finestre candidate della head (>= 128 + margine)
N_BM25 = 400


def rrf(liste: list[list[tuple]], k: int = K_RRF, n_out: int = 400) -> list[tuple]:
    """RRF tra liste di finestre ``(doc, a, b, punteggio)`` gia' ordinate (rango 1..).

    Ogni finestra candidata (di una qualunque lista) riceve la somma, su tutte le liste, di
    ``1 / (k + rango)`` della finestra meglio classificata di quella lista che la SOVRAPPONE
    (lo stesso testo, anche con confini diversi). Ordine: punteggio decrescente, a parita'
    prima la lista con indice piu' basso.
    """
    arr = []
    for L in liste:
        a = np.array([(d, x, y) for d, x, y, *_ in L], dtype=np.int64).reshape(-1, 3)
        arr.append(a)
    items = []
    for li, L in enumerate(liste):
        for ri, (d, a, b, *_) in enumerate(L):
            s = 0.0
            for lj, A in enumerate(arr):
                if len(A) == 0:
                    continue
                if lj == li:
                    s += 1.0 / (k + ri + 1)
                    continue
                m = (A[:, 0] == d) & (A[:, 1] < b) & (A[:, 2] > a)
                if m.any():
                    s += 1.0 / (k + int(np.argmax(m)) + 1)
            items.append((-s, li, ri, (d, a, b, s)))
    items.sort(key=lambda t: t[:3])
    # niente duplicati esatti
    visti, out = set(), []
    for _, _, _, w in items:
        if w[:3] in visti:
            continue
        visti.add(w[:3])
        out.append(w)
        if len(out) >= n_out:
            break
    return out


def main(argv=None) -> int:
    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.eval.bootstrap import decide, paired_bootstrap
    from ar.gpu_guard import rifiuta_se_strata
    from ar.indexer.head import IndexerHead
    from ar.paths import RADICE
    from ar.train import data as D
    from ar.train import eval_rapida as E

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nome", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument(
        "--domande", default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl")
    )
    a = p.parse_args(argv)

    rifiuta_se_strata("diagnosi_indexer")
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    domande = D.leggi_jsonl(a.domande)
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
    hq = E.domande_in_cache(Path(a.hidden_dir) / "domande.pt", domande)
    if hq is None:
        raise SystemExit("cache delle domande mancante: lancia prima eval_rapida")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    head.eval()
    dt = E._param_dtype(head)
    keys = E.calcola_keys(head, corpus, dev)
    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(corpus.limiti, E.SMOOTHING, dev)
    indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
    lung_doc = {d: int(corpus.limiti[i + 1] - corpus.limiti[i]) for i, d in enumerate(doc_ids)}

    righe: dict[str, list[dict]] = {
        k: [] for k in ("head", "bm25_blocchi", "rrf", "head_in_doc", "bm25_in_doc", "unione_oracolo")
    }
    t0 = time.perf_counter()
    with torch.no_grad():
        for n, q in enumerate(domande):
            h, inizio = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sc = E.punteggi_token(head, qq[inizio:].float(), ww[inizio:].float(), keys)
            sm = E.smussa(sc, validi, lo, hi)
            f_head = E.scegli_finestre(sm, corpus.limiti, E.FINESTRA, N_HEAD)
            # in-documento: tutto fuori dal documento oro a -inf
            di = doc_ids.index(q["doc_id"])
            sm_d = torch.full_like(sm, -math.inf)
            s0, e0 = int(corpus.limiti[di]), int(corpus.limiti[di + 1])
            sm_d[s0:e0] = sm[s0:e0]
            f_head_d = E.scegli_finestre(sm_d, corpus.limiti, E.FINESTRA, N_HEAD)
            f_bm = indice.finestre(q["question"], q["lingua"], N_BM25)
            f_bm_d = [w for w in f_bm if w[0] == di]
            f_rrf = rrf([f_head, f_bm])
            for nome, f in (
                ("head", f_head),
                ("bm25_blocchi", f_bm),
                ("rrf", f_rrf),
                ("head_in_doc", f_head_d),
                ("bm25_in_doc", f_bm_d),
            ):
                r = E._base(q, nome)
                r.update(E._riga_metriche(f, corpus, q, list(BUDGETS), 2048))
                spans = q["answer_char_spans"][0]
                r["lung_doc"] = lung_doc[q["doc_id"]]
                r["pos_relativa"] = spans[0] / max(1, len(corpus.testi[q["doc_id"]]))
                righe[nome].append(r)
            rh, rb = righe["head"][-1], righe["bm25_blocchi"][-1]
            u = E._base(q, "unione_oracolo")
            for k, v in rh.items():
                if k.startswith(("recall@", "copertura@")) or k in ("recall", "copertura"):
                    u[k] = max(v, rb[k])
            u["lung_doc"], u["pos_relativa"] = rh["lung_doc"], rh["pos_relativa"]
            righe["unione_oracolo"].append(u)
            if (n + 1) % 200 == 0:
                print(f"{n + 1}/{len(domande)}  {time.perf_counter() - t0:.0f}s", flush=True)

    def media(rs, c):
        return float(np.mean([r[c] for r in rs])) if rs else float("nan")

    chiavi = [f"recall@{E._nome_budget(b)}" for b in BUDGETS]
    out: dict = {"n_domande": len(domande), "checkpoint": str(a.checkpoint), "sistemi": {}}
    print(f"\n{'sistema':16s} " + " ".join(f"{c[7:]:>7s}" for c in chiavi))
    for nome, rs in righe.items():
        out["sistemi"][nome] = {c: media(rs, c) for c in chiavi}
        print(f"{nome:16s} " + " ".join(f"{out['sistemi'][nome][c]:7.3f}" for c in chiavi))

    def fascia(rs_h, rs_b, rs_r, etichetta, sel):
        idx = [i for i, r in enumerate(rs_h) if sel(r)]
        if not idx:
            return None
        riga = {"n": len(idx)}
        for nome, rs in (("head", rs_h), ("bm25", rs_b), ("rrf", rs_r)):
            riga[nome] = {c: media([rs[i] for i in idx], c) for c in ("recall@2K", "recall@12K")}
        print(
            f"  {etichetta:28s} n={len(idx):4d}  2K h/b/r = "
            f"{riga['head']['recall@2K']:.3f}/{riga['bm25']['recall@2K']:.3f}/{riga['rrf']['recall@2K']:.3f}"
            f"   12K h/b/r = {riga['head']['recall@12K']:.3f}/{riga['bm25']['recall@12K']:.3f}/{riga['rrf']['recall@12K']:.3f}"
        )
        return riga

    H_, B_, R_ = righe["head"], righe["bm25_blocchi"], righe["rrf"]
    out["fasce"] = {}
    print("\nPer fascia (head / bm25 / rrf):")
    lunghezze = np.array([r["lung_doc"] for r in H_])
    q1, q2, q3 = np.percentile(lunghezze, [25, 50, 75])
    spec = [
        ("tipo=puntuale", lambda r: r["type"] == "puntuale"),
        ("tipo=tabella", lambda r: r["type"] == "tabella"),
        ("lingua=it", lambda r: r["lingua"] == "it"),
        ("lingua=en", lambda r: r["lingua"] == "en"),
        (f"doc <= {int(q1)} token", lambda r: r["lung_doc"] <= q1),
        (f"doc {int(q1)}-{int(q2)}", lambda r: q1 < r["lung_doc"] <= q2),
        (f"doc {int(q2)}-{int(q3)}", lambda r: q2 < r["lung_doc"] <= q3),
        (f"doc > {int(q3)}", lambda r: r["lung_doc"] > q3),
        ("risposta nel 1o terzo", lambda r: r["pos_relativa"] < 1 / 3),
        ("risposta nel 2o terzo", lambda r: 1 / 3 <= r["pos_relativa"] < 2 / 3),
        ("risposta nel 3o terzo", lambda r: r["pos_relativa"] >= 2 / 3),
    ]
    for et, sel in spec:
        out["fasce"][et] = fascia(H_, B_, R_, et, sel)

    # rango dell'oro: quante domande hanno l'oro oltre la finestra 128 / non trovato
    for nome in ("head", "bm25_blocchi", "rrf"):
        rg = [r["rango_oro"] for r in righe[nome]]
        trovati = [x for x in rg if x is not None]
        out["sistemi"][nome]["rango_oro_mediana"] = float(np.median(trovati)) if trovati else None
        out["sistemi"][nome]["oro_mai_trovato"] = float(np.mean([x is None for x in rg]))
        out["sistemi"][nome]["oro_entro_128"] = float(np.mean([x is not None and x <= 128 for x in rg]))
    print("\nRango dell'oro (prima finestra che tocca lo span oro):")
    for nome in ("head", "bm25_blocchi", "rrf"):
        s = out["sistemi"][nome]
        print(
            f"  {nome:14s} mediana {s['rango_oro_mediana']}  entro 128: {s['oro_entro_128']:.3f}"
            f"  mai trovato: {s['oro_mai_trovato']:.3f}"
        )

    # bootstrap appaiato
    print("\nBootstrap appaiato (a - b), margine 0.03:")
    out["bootstrap"] = {}
    confronti = [("head", "bm25_blocchi"), ("rrf", "bm25_blocchi"), ("rrf", "head")]
    for x, y in confronti:
        for c in ("recall@2K", "recall@4K", "recall@12K"):
            ra = np.array([r[c] for r in righe[x]])
            rb = np.array([r[c] for r in righe[y]])
            res = paired_bootstrap(ra, rb, 10_000, 0)
            v = decide(res, 0.03)
            out["bootstrap"][f"{x}_vs_{y}@{c[7:]}"] = {
                "differenza": res.mean, "ic95": [res.lo, res.hi], "verdetto": v,
            }
            print(f"  {x:5s} - {y:12s} {c:10s} {res.mean:+.3f}  [{res.lo:+.3f}, {res.hi:+.3f}]  {v}")

    cartella = E.scrivi_run(
        a.nome, righe, out,
        {"diagnosi": {"budgets": list(BUDGETS), "k_rrf": K_RRF, "n_head": N_HEAD, "n_bm25": N_BM25}},
        meta={"checkpoint": str(a.checkpoint)},
    )
    print("\nrecord:", cartella)
    return 0


if __name__ == "__main__":
    sys.exit(main())
