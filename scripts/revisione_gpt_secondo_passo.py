"""Secondo passo di revisione (Fase 2): Sol rivede in cieco OGNI domanda tenuta con la griglia dell'audit.

Il passo di Fase 2 chiedeva a Sol correttezza e autonomia; l'audit cieco ha trovato difetti residui soprattutto di
intestazione e ambito. Qui Sol applica la griglia dell'audit (gravita nessuna/lieve/grave) a ogni item finale tenuto.

Sottocomandi:
  prepara                    scrive fase2/secondo_in.jsonl (item finali tenuti, senza stato)
  esegui --insieme audit|tutti [--limite N] [--max-parallel 16] [--dry-run]
                             Sol in cieco, un compito per item; tetti, cache, interruttore e registro come sempre
  confronta                  taratura: confronta Sol con i giudizi dell'audit cieco Claude sui 134 item tenuti auditati

NON committa e non tocca i file della Fase 2 gia' prodotti: scrive solo fase2/secondo_in.jsonl e
fase2/secondo_out.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_run as RR  # noqa: E402

OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
F2 = OUT / "fase2"
IN = F2 / "secondo_in.jsonl"
RISULTATI = F2 / "secondo_out.jsonl"
GRAVITA = {"nessuna", "lieve", "grave"}

GRIGLIA = (
    "Una domanda e' buona se: (1) corretta: il passo marcato fra ⟦ e ⟧ contiene davvero la risposta "
    "(si / parziale se risponde solo in parte o serve testo fuori dal passo / no); (2) autonoma: la domanda, da sola, "
    "SENZA il campo meta, contiene abbastanza (azienda, documento, edizione, ambito come bilancio consolidato o "
    "d'esercizio o paese, anno, tabella, unita') perche' un lettore che cerca in un corpus di molti documenti "
    "aziendali, anche di edizioni diverse dello stesso documento, arrivi a un solo passo; 'secondo la tabella "
    "tecnica' o 'nel bilancio' senza altro non basta; (3) intestazione (solo righe di tabella): le righe mostrate "
    "permettono di capire a quale colonna, grandezza, anno o unita' appartiene il valore marcato; difetti: riga di "
    "dati al posto dell'intestazione, solo titolo o didascalia senza le etichette delle colonne, intestazione "
    "parziale (mancano anni, unita', colonne); (4) non e' una domanda su indice, sommario o numero di pagina, ne' "
    "un frammento di grafico senza attribuzione dei valori."
)


def prompt(x: dict) -> str:
    return (
        R.ISTRUZIONI
        + "Revisioni in cieco una domanda sintetica di un dataset di retrieval su documenti aziendali.\n"
        + GRIGLIA
        + "\nDai: corretta (si|parziale|no), autonoma (si|no), intestazione_ok (si|parziale|no|non_applicabile per "
        "i passi di testo), gravita: \"nessuna\"; \"lieve\" se il difetto e' marginale e l'item resta utilizzabile "
        "per valutare un retriever; \"grave\" se l'item e' sbagliato o fuorviante (risposta errata, domanda ambigua "
        "fra piu' passi o edizioni, nessun modo di capire la colonna, passo non pertinente). Sii esigente ma "
        'onesto. Rispondi con UNA riga JSON: {"corretta": "...", "autonoma": "...", "intestazione_ok": "...", '
        '"gravita": "...", "difetti": ["intestazione"|"ambito"|"non_autonoma"|"frammento"|"risposta_errata"|'
        '"indice"|"altro"], "nota": "una frase"}.\n'
        f"<meta>{x['meta']}</meta>\n<tipo>{x['tipo']}</tipo>\n<domanda>{x['domanda']}</domanda>\n"
        f"<intestazione>{x['intestazione'] or '(nessuna)'}</intestazione>\n<passo>{x['risposta']}</passo>\n"
        f"<contesto>{x['contesto']}</contesto>"
    )


def valida(tid: str, output: str) -> bool:
    d = R.estrai_json(output)
    return bool(d) and d.get("gravita") in GRAVITA and d.get("corretta") in {"si", "parziale", "no"}


def leggi(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def cmd_prepara(_a: argparse.Namespace) -> int:
    chiave = json.loads((OUT / "chiave.json").read_text(encoding="utf-8"))
    items = {}
    for r in leggi(OUT / "items.jsonl"):
        items[r["gid"]] = r
    gid_per_qid = {c["qid"]: g for g, c in chiave.items() if not c["controllo"]}
    ak = json.loads((F2 / "audit_chiave.json").read_text(encoding="utf-8"))["chiave"]
    audit_qid = {v["qid"]: aid for aid, v in ak.items() if v["esito"] == "tenuta"}
    righe = []
    for r in leggi(F2 / "dev-p2r1-fase2.jsonl"):
        g = gid_per_qid.get(r["qid"])
        if g is None:
            continue
        it = items[g]
        righe.append(
            {
                "id": r["qid"],
                "gid": g,
                "tipo": it["tipo"],
                "lingua": it["lingua"],
                "meta": it["meta"],
                "domanda": r["question"],
                "intestazione": r.get("header_text"),
                "risposta": r["answer_text"],
                "contesto": it["ctx_marcato"],
                "audit": audit_qid.get(r["qid"]),
                "origine": (r.get("riparazione") or {}).get("tipi") or [],
            }
        )
    IN.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in righe) + "\n", encoding="utf-8")
    print(f"{len(righe)} item tenuti -> {IN} (di cui {sum(1 for x in righe if x['audit'])} auditati)")
    return 0


def cmd_esegui(a: argparse.Namespace) -> int:
    righe = leggi(IN)
    if a.insieme == "audit":
        righe = [x for x in righe if x["audit"]]
    if a.limite:
        righe = righe[: a.limite]
    modello, thinking = R.MODELLO_SOL, "medium"
    compiti = [
        {
            "id": f"{x['id']}_A",
            "prompt": prompt(x),
            "model": modello,
            "thinking": thinking,
            "tools": ["none"],
            "timeout": 300,
            "retries": 0,
        }
        for x in righe
    ]
    lavoro = OUT / "lavoro"
    tetti = RR.Tetti.da_file(lavoro / "budget.json")
    stima = sum(len(c["prompt"]) // 3 for c in compiti)
    print(f"secondo passo/{a.insieme}: {len(compiti)} compiti Sol, ~{stima} token stimati; tetti: {tetti}")
    if a.dry_run or not compiti:
        return 0
    ris = RR.esegui_compiti(
        compiti, lavoro, tetti, max_parallel=a.max_parallel, dimensione_pezzo=a.pezzo, valida=valida, livelli="r1"
    )
    gia = {r["id"]: r for r in leggi(RISULTATI)}
    n_ok = 0
    for x in righe:
        r = ris["risultati"].get(f"{x['id']}_A")
        if not r or r["status"] != "ok":
            continue
        d = R.estrai_json(r["output"])
        if not valida(r["id"] if "id" in r else "", r["output"]):
            continue
        gia[x["id"]] = {"id": x["id"], "gid": x["gid"], **{k: d.get(k) for k in ("corretta", "autonoma", "intestazione_ok", "gravita", "difetti", "nota")}}
        n_ok += 1
    RISULTATI.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in gia.values()) + "\n", encoding="utf-8")
    print(f"valutazioni valide {n_ok}/{len(compiti)}; totale in {RISULTATI.name}: {len(gia)}; fermato: {ris['fermato']}")
    return 0 if not ris["fermato"] else 3


def cmd_confronta(_a: argparse.Namespace) -> int:
    claude = {}
    tmp = Path(os.environ["CLAUDE_JOB_DIR"]) / "tmp" / "audit2"
    for k in (1, 2, 3):
        for r in json.loads((tmp / f"out_{k}.json").read_text(encoding="utf-8"))["risultati"]:
            claude[r["id"]] = r
    sol = {r["id"]: r for r in leggi(RISULTATI)}
    c = Counter()
    mancanti = 0
    for x in leggi(IN):
        if not x["audit"]:
            continue
        s = sol.get(x["id"])
        if not s:
            mancanti += 1
            continue
        cl = claude[x["audit"]]["gravita"]
        c[(cl, s["gravita"])] += 1
    print("(auditor Claude, Sol) -> n:")
    for k, v in sorted(c.items()):
        print("  ", k, v)
    g_cl = sum(v for (cl, _), v in c.items() if cl == "grave")
    g_ok = sum(v for (cl, so), v in c.items() if cl == "grave" and so == "grave")
    g_any = sum(v for (cl, so), v in c.items() if cl == "grave" and so != "nessuna")
    sol_g = sum(v for (_, so), v in c.items() if so == "grave")
    sol_any = sum(v for (_, so), v in c.items() if so != "nessuna")
    tot = sum(c.values())
    print(f"\nitem confrontati {tot} (mancanti {mancanti})")
    print(f"gravi per Claude: {g_cl}; Sol li marca gravi: {g_ok}, almeno lievi: {g_any}")
    print(f"Sol marca gravi {sol_g}/{tot}; almeno lievi {sol_any}/{tot} (Claude almeno lievi: {sum(v for (cl, _), v in c.items() if cl != 'nessuna')})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepara").set_defaults(f=cmd_prepara)
    e = sub.add_parser("esegui")
    e.add_argument("--insieme", choices=["audit", "tutti"], required=True)
    e.add_argument("--limite", type=int, default=0)
    e.add_argument("--max-parallel", type=int, default=16)
    e.add_argument("--pezzo", type=int, default=60)
    e.add_argument("--dry-run", action="store_true")
    e.set_defaults(f=cmd_esegui)
    sub.add_parser("confronta").set_defaults(f=cmd_confronta)
    a = ap.parse_args()
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
