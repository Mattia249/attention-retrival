#!/usr/bin/env python
"""Revisione delle domande sintetiche con revisori LLM (lotti + controlli negativi) e aggregazione.

Non e' il controllo umano che il piano prescrive: e' una revisione automatica con una misura della
sua affidabilita' (controlli negativi non etichettati). Serve per filtrare e per capire dove la
generazione sbaglia; ~20 domande vanno comunque riviste a mano dall'utente.

    python scripts/revisione_domande.py prepara --run dev-2026-11-24 --out <cartella> [--lotti 16]
    # ... un sottoagente per lotto legge lotto_NN.md e scrive lotto_NN.verdetti.jsonl ...
    python scripts/revisione_domande.py aggrega --run dev-2026-11-24 --out <cartella> [--filtra]

``aggrega --filtra`` scrive ``data/synth/<run>.buone.jsonl`` (le domande reali giudicate buone,
con il campo ``revisione``) accanto all'originale, che non viene toccato.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "data" / "synth"
MARGINE = 500

PROMPT_REVISORE = """\
Sei un revisore di domande per un sistema di ricerca su documenti aziendali. Rivedi il lotto {n}.

FILE DA LEGGERE (solo questo): {file}
Contiene item, ognuno cosi': "=== ITEM rNNNN ===", Documento, Domanda, Risposta proposta, Contesto (la risposta proposta e' tra [ e ]; "⏎" = a capo). Se la lettura e' troncata o rifiutata per le dimensioni, leggi a blocchi con offset e limit di 100 righe e prendi nota dei verdetti man mano.

PER OGNI ITEM decidi tre cose basandoti SOLO sul contesto fornito (non sulla tua conoscenza del mondo):
1. "corretta": "si" se il passo marcato contiene l'informazione che la domanda chiede, in modo completo; "parziale" se ne contiene solo una parte (manca un dato, e' tagliato, risponde a una sfumatura diversa) oppure la risposta completa sta nel contesto accanto ma non nel passo marcato; "no" se il passo non risponde (altro argomento, soggetto, anno, grandezza, o passo di un altro documento).
2. "autonoma": "si" se, letta SENZA il documento, la domanda nomina abbastanza contesto (emittente, prodotto, anno, oggetto specifico) da individuare un fatto preciso in un grande archivio di documenti aziendali; "no" se rimanda al testo ("secondo il testo", "nella tabella"), se e' troppo generica o ambigua.
3. "problema": al massimo 12 parole sul difetto principale, oppure "".

Sii severo: una domanda plausibile la cui risposta NON sta nel passo marcato e' "no". Alcuni item sono costruiti apposta con una risposta che non c'entra: se non risponde, e' "no". Per le righe di tabella: se il numero cercato non e' identificabile (colonna o anno non indicati nel passo) e' "parziale".

USCITA: con Write crea {out} con UNA riga JSON per item, nell'ordine del file, nessun altro testo:
{{"id":"r0001","corretta":"si","autonoma":"no","problema":"..."}}
Prima di scrivere conta gli item del file: le righe devono essere quante gli item. Non leggere ne' modificare altri file. Rapporto finale: una riga, "lotto {n}: scritte N righe".
"""


def _leggi(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def prepara(run: str, out: Path, n_lotti: int, quota_controlli: float = 0.10, seed: int = 20261124):
    recs = _leggi(SYNTH / f"{run}.jsonl")
    manifest = {}
    for r in (ROOT / "data/raw/corpus/manifest.jsonl").read_text("utf-8").splitlines():
        if r.strip():
            m = json.loads(r)
            manifest[m["doc_id"]] = m
    testi = {
        d: (ROOT / "data/extracted" / d / "text.txt").read_text("utf-8")
        for d in {r["doc_id"] for r in recs}
    }
    rng = random.Random(seed)

    def contesto(rec):
        t = testi[rec["doc_id"]]
        s, e = rec["answer_char_spans"][0]
        return (t[max(0, s - MARGINE) : s] + "⟦" + t[s:e] + "⟧" + t[e : e + MARGINE]).replace(
            "\n", " ⏎ "
        )

    def meta(doc_id):
        m = manifest.get(doc_id, {})
        return f"{m.get('emittente') or '?'} — {m.get('titolo') or '?'} ({m.get('anno') or '?'}), tipo: {m.get('tipo') or '?'}"

    items = [{"origine": r["qid"], "dom": r, "ris": r, "controllo": None} for r in recs]
    for i, r in enumerate(rng.sample(recs, round(quota_controlli * len(recs)))):
        if i % 2 == 0:
            cand = [
                x for x in recs if x["doc_id"] == r["doc_id"] and x["finestra"] != r["finestra"]
            ]
        else:
            cand = [x for x in recs if x["doc_id"] != r["doc_id"]]
        cand = cand or [x for x in recs if x["qid"] != r["qid"] and x["finestra"] != r["finestra"]]
        altro = rng.choice(cand)
        tipo = "stesso_documento" if altro["doc_id"] == r["doc_id"] else "altro_documento"
        items.append({"origine": r["qid"], "dom": r, "ris": altro, "controllo": tipo})

    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    chiave, lotti = {}, [[] for _ in range(n_lotti)]
    for n, it in enumerate(items):
        iid = f"r{n + 1:04d}"
        chiave[iid] = {
            "qid_domanda": it["origine"],
            "qid_risposta": it["ris"]["qid"],
            "controllo": it["controllo"],
            "doc_id": it["dom"]["doc_id"],
            "type": it["dom"]["type"],
        }
        lotti[n % n_lotti].append(
            f"=== ITEM {iid} ===\nDocumento: {meta(it['ris']['doc_id'])}; lingua: {it['dom']['lingua']}\n"
            f"Domanda: {it['dom']['question']}\n"
            f"Risposta proposta: «{it['ris']['answer_text'].replace(chr(10), ' ⏎ ')}»\n"
            + (
                # p2: la riga di tabella arriva con la sua intestazione di colonna, che fa parte della risposta
                f"Intestazione della tabella (fa parte della risposta): «{it['ris']['header_text']}»\n"
                if it["ris"].get("header_text")
                else ""
            )
            + f"Contesto (la risposta proposta e' tra ⟦ e ⟧; ⏎ = a capo): {contesto(it['ris'])}\n"
        )
    for k, lotto in enumerate(lotti, 1):
        (out / f"lotto_{k:02d}.md").write_text("\n".join(lotto), encoding="utf-8")
        (out / f"lotto_{k:02d}.prompt.txt").write_text(
            PROMPT_REVISORE.format(
                n=f"{k:02d}",
                file=out / f"lotto_{k:02d}.md",
                out=out / f"lotto_{k:02d}.verdetti.jsonl",
            ),
            encoding="utf-8",
        )
    (out / "chiave.json").write_text(json.dumps(chiave, ensure_ascii=False), encoding="utf-8")
    print(f"reali={len(recs)} controlli={len(items) - len(recs)} lotti={n_lotti}")


def aggrega(run: str, out: Path, filtra: bool) -> dict:
    chiave = json.loads((out / "chiave.json").read_text("utf-8"))
    ver, scarti = {}, 0
    for f in sorted(out.glob("lotto_*.verdetti.jsonl")):
        for v in _leggi(f):
            if (
                v.get("id") in chiave
                and v.get("corretta") in ("si", "parziale", "no")
                and v.get("autonoma") in ("si", "no")
            ):
                ver[v["id"]] = v
            else:
                scarti += 1
    ctrl = [i for i, k in chiave.items() if k["controllo"] and i in ver]
    reali = [i for i, k in chiave.items() if not k["controllo"] and i in ver]
    buone = {i for i in reali if ver[i]["corretta"] == "si" and ver[i]["autonoma"] == "si"}
    per_tipo = defaultdict(lambda: [0, 0])
    for i in reali:
        per_tipo[chiave[i]["type"]][1] += 1
        per_tipo[chiave[i]["type"]][0] += i in buone
    esito = {
        "run": run,
        "verdetti": len(ver),
        "malformati": scarti,
        "mancanti": len(chiave) - len(ver),
        "controlli": {
            "totali": len(ctrl),
            "riconosciuti": sum(ver[i]["corretta"] == "no" for i in ctrl),
        },
        "reali": {
            "rivedute": len(reali),
            "buone": len(buone),
            "quota_buone": round(len(buone) / max(len(reali), 1), 3),
            "corretta": dict(Counter(ver[i]["corretta"] for i in reali)),
            "autonoma": dict(Counter(ver[i]["autonoma"] for i in reali)),
            "per_tipo": {
                t: {"buone": a, "totale": b, "quota": round(a / b, 3)}
                for t, (a, b) in per_tipo.items()
            },
        },
    }
    if filtra:
        recs = {r["qid"]: r for r in _leggi(SYNTH / f"{run}.jsonl")}
        scritte = 0
        with (SYNTH / f"{run}.buone.jsonl").open("w", encoding="utf-8") as f:
            for i in sorted(buone):
                r = dict(recs[chiave[i]["qid_domanda"]])
                r["revisione"] = {
                    "revisore": "llm",
                    "corretta": ver[i]["corretta"],
                    "autonoma": ver[i]["autonoma"],
                }
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                scritte += 1
        esito["scritte_buone"] = scritte
    (out / "esito_revisione.json").write_text(
        json.dumps(esito, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(esito, ensure_ascii=False, indent=1))
    return esito


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepara")
    a.add_argument("--run", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--lotti", type=int, default=16)
    b = sub.add_parser("aggrega")
    b.add_argument("--run", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--filtra", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "prepara":
        prepara(args.run, Path(args.out), args.lotti)
    else:
        aggrega(args.run, Path(args.out), args.filtra)
    return 0


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
