"""Perche' la head sbaglia documento? Analisi dei top-5 della head sulle domande 'in-doc ok, corpus ko'.

Misura: (1) hubness (le stesse finestre vincono per molte domande diverse), (2) quanto i vincitori
sbagliati contengano comunque il testo della risposta (falsi errori / documenti duplicati),
(3) distribuzione per documento e stesso-documento-diverso-punto, (4) esempi leggibili.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def main(argv=None) -> int:
    import torch

    import ar
    from ar.indexer.head import IndexerHead
    from ar.paths import RADICE
    from ar.train import data as D
    from ar.train import eval_rapida as E

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--diagnosi", required=True, help="cartella runs/.../ con per_question.jsonl")
    p.add_argument("--hidden-dir", default=str(RADICE / "data/hidden/qwen3.5-0.8b-L12"))
    p.add_argument("--domande", default=str(RADICE / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"))
    p.add_argument("--esempi", type=int, default=12)
    a = p.parse_args(argv)

    cfg = ar.config.load(RADICE / "configs", verbose=False)
    domande = D.leggi_jsonl(a.domande)
    doc_ids = sorted({q["doc_id"] for q in domande})
    corpus = E.CorpusDev.carica(a.hidden_dir, doc_ids)
    hq = E.domande_in_cache(Path(a.hidden_dir) / "domande.pt", domande)
    dev = "cuda"
    head = IndexerHead.from_config(cfg).to(dev)
    st = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    head.load_state_dict(st.get("head", st))
    head.eval()
    dt = E._param_dtype(head)
    keys = E.calcola_keys(head, corpus, dev)
    validi = torch.from_numpy(~corpus.esclusi).to(dev)
    lo, hi = E.indici_smoothing(corpus.limiti, E.SMOOTHING, dev)

    righe = [json.loads(x) for x in open(Path(a.diagnosi) / "per_question.jsonl", encoding="utf-8")]
    per = {(r["sistema"], r["qid"]): r for r in righe}
    sel = [
        q for q in domande
        if per[("head_in_doc", q["qid"])]["recall@2K"] == 1 and per[("head", q["qid"])]["recall@2K"] == 0
    ]
    print(f"domande in-doc ok / corpus ko: {len(sel)} su {len(domande)}")

    def testo_finestra(d, x, y):
        s = int(corpus.limiti[d])
        off = corpus.offsets[d]
        return corpus.testi[doc_ids[d]][int(off[x - s, 0]): int(off[y - s - 1, 1])]

    # top-1 su TUTTE le domande per la hubness
    top1_tutti = []
    top5_sel = {}
    with torch.no_grad():
        for q in domande:
            h, ini = hq[q["qid"]]
            qq, ww = head.queries(h.to(dev).to(dt))
            sc = E.punteggi_token(head, qq[ini:].float(), ww[ini:].float(), keys)
            sm = E.smussa(sc, validi, lo, hi)
            fin = E.scegli_finestre(sm, corpus.limiti, E.FINESTRA, 5)
            top1_tutti.append((q["qid"], fin[0] if fin else None))
            top5_sel[q["qid"]] = fin

    # (1) hubness: finestre top-1 che coincidono (stesso doc, centri a < 96 token) tra domande diverse
    centri = [(qid, f[0], (f[1] + f[2]) // 2) for qid, f in top1_tutti if f]
    cl = []  # cluster greedy
    for qid, d, c in centri:
        for k in cl:
            if k["d"] == d and abs(k["c"] - c) < 96:
                k["n"] += 1
                k["qids"].append(qid)
                break
        else:
            cl.append({"d": d, "c": c, "n": 1, "qids": [qid]})
    cl.sort(key=lambda k: -k["n"])
    n_hub = sum(k["n"] for k in cl if k["n"] >= 3)
    print(f"\n(1) hubness: {len(cl)} regioni diverse come top-1 su {len(centri)} domande; "
          f"{n_hub} domande ({n_hub/len(centri):.1%}) hanno come top-1 una regione che vince per >=3 domande")
    for k in cl[:8]:
        t = testo_finestra(k["d"], k["c"] - 48, k["c"] + 48)
        print(f"   {k['n']:3d} domande  doc={doc_ids[k['d']][:40]}  «{norm(t)[:110]}»")

    # (2)-(4) sui casi in-doc ok / corpus ko
    stesso_doc = altro_doc = 0
    contiene = 0
    docs_vinc = Counter()
    esempi = []
    for q in sel:
        fin = top5_sel[q["qid"]]
        if not fin:
            continue
        d0, x0, y0, _ = fin[0]
        if doc_ids[d0] == q["doc_id"]:
            stesso_doc += 1
        else:
            altro_doc += 1
        docs_vinc[doc_ids[d0]] += 1
        ans = norm(q["answer_text"])
        txt = norm(" ".join(testo_finestra(d, x, y) for d, x, y, _ in fin))
        if ans and ans in txt:
            contiene += 1
        if len(esempi) < a.esempi:
            esempi.append((q, fin, d0, x0, y0))
    n = max(1, stesso_doc + altro_doc)
    print(f"\n(2) top-1 sbagliato: stesso documento (altro punto) {stesso_doc} ({stesso_doc/n:.0%}), "
          f"altro documento {altro_doc} ({altro_doc/n:.0%})")
    print(f"    il testo della risposta compare comunque nei top-5 sbagliati: {contiene}/{len(sel)} "
          f"({contiene/max(1,len(sel)):.0%})  [falsi errori: duplicati o risposta ripetuta altrove]")
    print(f"(3) documenti che vincono sbagliando: {len(docs_vinc)} distinti; i 5 piu' frequenti: "
          f"{[(d[:28], c) for d, c in docs_vinc.most_common(5)]}")
    # topical: stessa azienda? confronto del prefisso del doc_id
    pref = lambda s: re.split(r"[_\-\. ]", s)[0]
    stessa_famiglia = sum(1 for q in sel if top5_sel[q["qid"]] and pref(doc_ids[top5_sel[q["qid"]][0][0]]) == pref(q["doc_id"]))
    print(f"    vincitore con lo stesso prefisso di doc_id dell'oro (stessa famiglia?): {stessa_famiglia}/{len(sel)}")
    print("\n(4) esempi:")
    for q, fin, d0, x0, y0 in esempi:
        print(f"- [{q['type']}] Q: {q['question'][:150]}")
        print(f"    oro  : doc={q['doc_id'][:34]} «{norm(q['answer_text'])[:100]}»")
        print(f"    top-1: doc={doc_ids[d0][:34]} «{norm(testo_finestra(d0, x0, y0))[:130]}»")
    return 0


if __name__ == "__main__":
    sys.exit(main())
