"""Dettagli NON pre-registrati dell'oracolo del pool (descrittivi, solo CPU).

Legge ``runs/2026-11-27-oracolo-pool/<nome>/per_question.jsonl`` e il dump corrispondente e calcola:

1. profondita' effettiva della produzione a 2K: quante finestre della lista RRF servono per riempire
   il budget (mediana, quartili), da leggere accanto alle profondita' K dell'oracolo;
2. i miss di tipo (c) (ordinamento) divisi per profondita' minima a cui l'oro e' recuperabile:
   entro rrf[:50], rrf[:128], rrf[:400], solo dal pool completo;
3. incrocio dei miss a 2K con la tassonomia di docs/06 §13 (``dist_ret_2K <= 400``: finestra restituita
   vicina all'oro) e le classi (a)-(d);
4. quante domande hanno copertura di produzione > 1 (quirk di ``copertura_oro``: due intervalli adiacenti
   possono condividere un carattere e il conteggio non li fonde).

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/oracolo_dettagli.py --nome p4dev1-vecchio --dump dump-p4dev1-w32k
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.train import eval_rapida as E  # noqa: E402

B2K = 2048


def profondita_effettiva(lista, budget: int = B2K) -> int:
    """Numero di finestre della lista consumate per riempire ``budget`` token unici."""
    usati = 0
    per_doc: dict[int, list[tuple[int, int]]] = {}
    for idx, (d, a, b, *_) in enumerate(lista, 1):
        presi = per_doc.setdefault(d, [])
        nuovi = E._sottrai(a, b, presi)
        for x, y in nuovi:
            presi.append((x, y))
            usati += y - x
        if usati >= budget:
            return idx
    return len(lista)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nome", required=True, help="cartella in runs/2026-11-27-oracolo-pool/")
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--solo-valide", action="store_true")
    args = p.parse_args(argv)

    base = RADICE / "runs" / "2026-11-27-oracolo-pool" / args.nome
    pq = [json.loads(l) for l in (base / "per_question.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cart = RADICE / "runs" / f"{args.data_run}-{args.dump}"
    dump = {}
    with (cart / "candidati.jsonl").open(encoding="utf-8") as f:
        for riga in f:
            if riga.strip():
                r = json.loads(riga)
                dump[r["qid"]] = r
    if args.solo_valide:
        pq = [x for x in pq if x["valida"]]

    prof = np.array([profondita_effettiva(dump[x["qid"]]["rrf"]) for x in pq])
    q1, q2, q3 = np.percentile(prof, [25, 50, 75])
    p_sup1 = sum(1 for x in pq for v in x["P"].values() if v > 1 + 1e-9)
    p_sup1_2k = sum(1 for x in pq if x["P"]["2K"] > 1 + 1e-9)

    miss = [x for x in pq if x["classe50"] != "ok"]
    c = [x for x in miss if x["classe50"] == "c"]

    def livello(x):
        pr = x["prof"]
        for k in ("50", "128", "400"):
            if pr[k]["R2K"] >= 0.5:
                return f"<=rrf[:{k}]"
        return "solo pool completo"

    liv = Counter(livello(x) for x in c)
    # incrocio con la tassonomia di docs/06 §13 (dist_ret_2K <= 400 = restituito vicino all'oro)
    vicino = Counter()
    for x in miss:
        d = dump[x["qid"]]["diag"].get("dist_ret_2K")
        v = "restituito vicino (<=400)" if d is not None and d <= 400 else "restituito lontano o nulla (>400)"
        vicino[(v, x["classe50"])] += 1

    print(f"== {args.nome} ({'valide' if args.solo_valide else 'tutte'}): n={len(pq)}, miss a 2K (50%)={len(miss)}, di cui (c)={len(c)}")
    print(f"profondita' effettiva della produzione a 2K (finestre RRF consumate): mediana {q2:.0f}, quartili {q1:.0f}-{q3:.0f}, min {prof.min()}, max {prof.max()}")
    print("miss (c) per profondita' minima di recupero:", dict(liv))
    for v in ("restituito vicino (<=400)", "restituito lontano o nulla (>400)"):
        riga = {c_: vicino[(v, c_)] for c_ in "abcd" if vicino[(v, c_)]}
        print(f"  {v:36s} {sum(riga.values()):4d}  per classe: {riga}")
    # documento sbagliato o ordinamento dentro il documento? dist_ret_2K None = nessuna finestra
    # restituita (entro 2K) nel documento oro
    doc_ret = Counter()
    for x in c:
        d = dump[x["qid"]]["diag"].get("dist_ret_2K")
        if d is None:
            doc_ret["nessuna finestra restituita nel documento oro (documento sbagliato)"] += 1
        elif d <= 400:
            doc_ret["restituito nel documento oro, vicino (<=400 car.)"] += 1
        else:
            doc_ret["restituito nel documento oro, lontano (>400 car.)"] += 1
    print("miss (c): dove vanno a finire i 2K restituiti:", dict(doc_ret))
    print(f"domande con copertura di produzione > 1 (quirk copertura_oro): {p_sup1_2k} a 2K ({p_sup1} su tutti i budget)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
