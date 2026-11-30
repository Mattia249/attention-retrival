#!/usr/bin/env python
"""Difficolta` BM25 del set dev congelato (solo CPU).

Per ogni domanda calcola, su finestre di ~512 e ~2048 token-equivalenti (3,0 car/token,
``ar.data.synth.CARATTERI_PER_TOKEN``) dei 51 documenti dev, la posizione BM25 della prima
finestra che si sovrappone alla risposta (corpus intero e stesso documento), l'etichetta
di difficolta` e la sovrapposizione lessicale domanda/risposta. Scrive:

* ``difficolta_bm25.jsonl``: una riga per domanda;
* ``difficolta_bm25.json``: riepilogo con intervalli al 95% (Wilson e bootstrap per documento).

Uso::

    python scripts/difficolta_bm25.py
    python scripts/difficolta_bm25.py --token 512 2048 --limite 50   # prova rapida
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

FASE2 = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "fase2"
DOMANDE = FASE2 / "dev-p2r1-fase2.finale.jsonl"


def documenti_dev(file_documenti: Path) -> list[str]:
    with file_documenti.open(encoding="utf-8", newline="") as f:
        return [r["doc_id"] for r in csv.DictReader(f) if r["split"] == "dev"]


def lavoro(args: tuple) -> tuple[int, str, list[dict], int]:
    """Un indice (dimensione, lingua) e le domande di quella lingua; gira in un processo."""
    from ar.eval import difficolta as d

    dimensione, lingua, estrazioni, doc_ids, domande = args
    per_doc = {}
    for doc in doc_ids:
        testo = (Path(estrazioni) / doc / "text.txt").read_text("utf-8")
        per_doc[doc] = (testo, d.finestre_testo(testo, dimensione))
    indice = d.IndiceFinestre.costruisci(per_doc, lingua)
    intervalli: dict[str, list[int]] = {}
    for i, doc in enumerate(indice.doc_ids):
        intervalli.setdefault(doc, []).append(i)
    risultati = []
    for dom in domande:
        doc_range = intervalli.get(dom["doc_id"])
        if doc_range is None:
            raise KeyError(f"documento {dom['doc_id']} (domanda {dom['qid']}) non e` nei dev")
        r = d.valuta_domanda(dom, per_doc[dom["doc_id"]][0], indice, _np(doc_range))
        r["qid"] = dom["qid"]
        risultati.append(r)
    return dimensione, lingua, risultati, len(indice)


def _np(valori):
    import numpy as np

    return np.asarray(valori, dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domande", default=str(DOMANDE))
    p.add_argument("--documenti", default=str(ROOT / "data" / "splits" / "documents.csv"))
    p.add_argument("--estrazioni", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--out-dir", default=str(FASE2))
    p.add_argument("--token", type=int, nargs="+", default=[512, 2048])
    p.add_argument("--limite", type=int, default=0, help="solo le prime N domande (prova)")
    p.add_argument("--processi", type=int, default=0, help="0 = uno per lavoro")
    a = p.parse_args(argv)

    from ar.eval import difficolta as d

    domande = [json.loads(r) for r in Path(a.domande).read_text("utf-8").splitlines() if r.strip()]
    if a.limite:
        domande = domande[: a.limite]
    doc_ids = documenti_dev(Path(a.documenti))
    mancanti = {x["doc_id"] for x in domande} - set(doc_ids)
    if mancanti:
        print(f"documenti non dev: {sorted(mancanti)}", file=sys.stderr)
        return 2

    lavori = []
    for token in a.token:
        for lingua in ("it", "en"):
            sel = [x for x in domande if x["lingua"] == lingua]
            if sel:
                lavori.append(
                    (d.caratteri_da_token(token), lingua, a.estrazioni, doc_ids, sel, token)
                )
    # il quinto elemento e` la dimensione in token (chiave di uscita): lo si sposta in coda
    args_lavori = [(c, ling, est, ids, sel) for c, ling, est, ids, sel, _ in lavori]
    token_di = {(c, ling): tok for c, ling, _e, _i, _s, tok in lavori}
    n_proc = a.processi or len(args_lavori)
    per_qid: dict[str, dict] = {x["qid"]: {} for x in domande}
    n_finestre: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=n_proc) as pool:
        for car, lingua, risultati, n_fin in pool.map(lavoro, args_lavori):
            tok = token_di[(car, lingua)]
            n_finestre[f"w{tok}/{lingua}"] = n_fin
            for r in risultati:
                per_qid[r.pop("qid")][f"w{tok}"] = r
            print(f"finestre {tok} token ({car} car), {lingua}: {n_fin} finestre", flush=True)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffisso = "" if not a.limite else f".limite{a.limite}"
    righe = []
    for x in domande:
        riga = {k: x[k] for k in ("qid", "doc_id", "type", "lingua")}
        riga["n_span"] = len(x["answer_char_spans"])
        riga.update(per_qid[x["qid"]])
        righe.append(riga)
    (out_dir / f"difficolta_bm25{suffisso}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), "utf-8"
    )

    import bm25s

    riepiloghi = {}
    for token in a.token:
        piatte = [
            {**{k: r[k] for k in ("doc_id", "type", "lingua")}, **r[f"w{token}"]} for r in righe
        ]
        riepiloghi[f"w{token}"] = {
            "token_equivalenti": token,
            "caratteri": d.caratteri_da_token(token),
            "n_finestre": {k: v for k, v in n_finestre.items() if k.startswith(f"w{token}/")},
            **d.riepilogo(piatte),
        }
    riepilogo = {
        "domande": str(
            Path(a.domande).relative_to(ROOT) if Path(a.domande).is_relative_to(ROOT) else a.domande
        ),
        "n_domande": len(righe),
        "n_documenti_dev": len(doc_ids),
        "metodo": {
            "bm25s": bm25s.__version__,
            "stemmer": d.STEMMER,
            "stopwords": d.STOPWORDS,
            "caratteri_per_token": d.CARATTERI_PER_TOKEN,
            "finestre": "contigue, senza sovrapposizione, taglio al primo spazio dopo la dimensione; "
            "righe [[pagina N]] escluse dall'indice",
            "indice": "uno per lingua di stemming (it/en) su tutte le finestre dei 51 dev; "
            "la domanda usa l'indice della sua lingua",
            "oro": "finestre che si sovrappongono a un qualunque answer_char_span; la posizione "
            "e` quella della migliore. 'senza_intestazione' esclude lo span dell'intestazione "
            "di tabella",
            "parita`": "pessimistica: posizione = numero di finestre con punteggio >= a quello d'oro",
            "etichette": f"facile <= {d.SOGLIA_FACILE}, medio <= {d.SOGLIA_MEDIO}, difficile > "
            f"{d.SOGLIA_MEDIO} (posizione nel corpus)",
            "copia_banale": f"sovrapposizione >= {d.SOGLIA_COPIA}: quota dei termini distinti "
            "(stemmati, senza stopwords) della domanda presenti nella finestra d'oro migliore; "
            "cresce con la dimensione della finestra",
            "copia_risposta": f"stessa quota, ma sul solo testo degli span di risposta, soglia "
            f"{d.SOGLIA_COPIA_RISPOSTA} (indipendente dalla dimensione della finestra)",
            "intervalli": "Wilson sulle domande; bootstrap percentile (2000) ricampionando i documenti",
        },
        "dimensioni": riepiloghi,
    }
    (out_dir / f"difficolta_bm25{suffisso}.json").write_text(
        json.dumps(riepilogo, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    for chiave, r in riepiloghi.items():
        t = r["totale"]
        rec = " ".join(f"R{k}={v['valore']:.3f}" for k, v in t["recall_corpus"].items())
        print(
            f"{chiave}: n={t['n']} {rec} mediana={t['rank_corpus_mediana']:.0f} {t['difficolta']}"
        )
    print(f"scritto: {out_dir / f'difficolta_bm25{suffisso}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
