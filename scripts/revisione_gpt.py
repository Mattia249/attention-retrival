"""Revisione GPT delle domande di dev p2 (piano: ``data/jobs/piano-workflow-gpt.md``).

Sottocomandi
  prepara   Fase 0, solo CPU e gratis: contesti, candidati, controlli D1-D3, 10 controlli negativi, insiemi di Fase 1.
  piano     (dry-run) numero di compiti e stima dei token di un insieme di item, senza chiamare nessun modello.
  esegui    esegue un passo (triage ...) con tetti di quota, cache e interruttore (``ar.data.riparazione_run``).
  decidi    SENZA modelli: dal triage a ``azioni.jsonl`` (segnali, scarti, intestazioni, riscritture, motivi per il giudice).
  ripara    compiti R1 (Luna) per le azioni con riscrittura; controlli in codice; ``riscritture.jsonl``.
  verifica  T1/T2/T3b sulle riscritture ammesse; ``verifica.jsonl``.
  giudica   giudice Sol sulla forma finale: azioni, campione di puliti e controlli; ``giudice.jsonl``.
  controlla ADVISOR del livello banale: Terra ripete in cieco T1, T2 e T4 sugli item toccati + una quota degli
            altri e li confronta con il triage; ``controllo_l1.jsonl`` e tassi di accordo. ``decidi`` ne assorbe i
            dissensi (segnale ``advisor_dissente_<T>``, motivo ``advisor_dissente`` per il giudice).

Livelli di modello: ``--livelli NOME`` (``riparazione.LIVELLI``: ``r1`` = comportamento storico, ``r1t`` = i compiti
meno banali passano a Terra). Con ``r1`` i file dei risultati stanno in OUT come sempre; con un altro nome vanno in
``OUT/<NOME>/`` (triage, azioni, riscritture, verifica, giudice, controllo_l1), cosi' i risultati di ``r1`` non si
sovrascrivono mai. Restano CONDIVISI gli input (items, chiave, etichette, fase1) e ``lavoro/`` (budget, cache,
registro): un solo conteggio dei tetti di quota; ogni riga del registro porta il campo ``livelli``.

Tranche e cartelle (Fase 2, ``scripts/revisione_gpt_fase2.py``): ``--tranche I:DIM`` (esegui, piano, controlla, decidi,
ripara, verifica, giudica) prende, dell'insieme ordinato per gid, la fetta ``[I*DIM, (I+1)*DIM)``; ``--cartella NOME``
manda i file dei RISULTATI in ``OUT/fase2/NOME/`` (ha la precedenza su ``--livelli``). Senza le due opzioni nulla cambia.

Le uscite stanno in ``data/synth/dev-p2r1-2026-11-24/`` (gitignorato). Gli originali non si toccano.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from ar.data import riparazione as R
from ar.data import riparazione_fasi as RF
from ar.data import riparazione_run as RR

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "synth" / "dev-p2-2026-11-24.jsonl"
MD = ROOT / "data" / "synth" / "dev-p2-2026-11-24.controllo_manuale.md"
ADVISOR = ROOT / "data" / "synth" / "dev-p2-2026-11-24.controllo_advisor.json"
MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTI = ROOT / "data" / "splits" / "documents.csv"
ESTRATTI = ROOT / "data" / "extracted"
OUT = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24"
SEME = 20261124

# Difetti degli item non puliti secondo l'advisor (cieco, 2026-11-24), con r0019 corretto (vedi sotto): 13 item;
# r0588 e' il duplicato fra documenti trovato a parte (non e' fra i 13).
DIFETTI_NOTI: dict[str, list[str]] = {
    "r1339": ["intestazione"],
    "r0699": ["intestazione"],
    "r0070": ["intestazione"],
    "r0431": ["intestazione"],
    "r0324": ["intestazione"],
    "r0236": ["intestazione", "indice"],
    "r0989": ["intestazione", "ambito"],
    "r0266": ["ambito", "non_autonoma"],
    "r0366": ["ambito", "non_autonoma"],
    "r0724": ["ambito", "non_autonoma"],
    "r1114": ["non_autonoma"],
    # r0019: NON e' un nome alterato. "Angela Visconti" compare nel testo (intestazione della biografia, offset
    # 151219), che in altri punti scrive "Angelica": la domanda segue il documento. Etichetta dell'advisor sbagliata.
    "r0019": [],
    "r0229": ["frammento"],
    "r0945": ["frammento"],
    "r0588": [
        "duplicato_semantico"
    ],  # stessa cifra in un altro documento BBVA 2023, layout diverso: D2 non la vede
}


def leggi_jsonl(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def scrivi_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def quantili(v: list[float]) -> dict:
    if not v:
        return {}
    s = sorted(v)
    q = lambda f: s[min(len(s) - 1, int(f * len(s)))]  # noqa: E731
    return {
        "min": s[0],
        "p25": q(0.25),
        "mediana": q(0.5),
        "p75": q(0.75),
        "p95": q(0.95),
        "max": s[-1],
    }


# ------------------------------------------------------------------------------------------ prepara


def scegli_controlli(records: list[dict], escluse: set[str], rng: random.Random, per_tipo: int = 5):
    """Coppie (record della domanda, record da cui si prende un passo SBAGLIATO) nello stesso documento, >= 3000
    caratteri lontani: la domanda non e' piu' coperta dal passo. Documenti diversi quando possibile."""
    per_doc_tipo: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for r in records:
        per_doc_tipo[(r["doc_id"], r["type"] == "tabella")].append(r)
    coppie, doc_usati = [], set()
    for tabella in (False, True):
        candidati = [
            r for r in records if (r["type"] == "tabella") == tabella and r["qid"] not in escluse
        ]
        rng.shuffle(candidati)
        presi = 0
        for r in candidati:
            if presi >= per_tipo:
                break
            if r["doc_id"] in doc_usati:
                continue
            s0 = r["answer_char_spans"][0][0]
            altri = [
                o
                for o in per_doc_tipo[(r["doc_id"], tabella)]
                if abs(o["answer_char_spans"][0][0] - s0) >= 3000
                and R.norm(o["answer_text"]) != R.norm(r["answer_text"])
            ]
            if altri:
                coppie.append((r, rng.choice(altri)))
                doc_usati.add(r["doc_id"])
                presi += 1
    return coppie


# intestazione x2 (r1339, r0324), indice (r0236), non autonoma (r1114), ambito x4 (r0266, r0366, r0724, r0989)
FASE1A_DIFETTI = ["r1339", "r0324", "r0236", "r1114", "r0266", "r0366", "r0724", "r0989"]


def scegli_fase1a(items: list[dict], chiave: dict, etichette: dict) -> list[str]:
    """13 item per il primo passo (formato, costi, errori): 8 con difetto noto + 5 puliti (3 puntuali, 2 tabelle)."""
    per_etichetta = {c["etichetta"]: g for g, c in chiave.items() if c["etichetta"]}
    scelti = [per_etichetta[r] for r in FASE1A_DIFETTI]
    puliti = [g for g in sorted(etichette) if not etichette[g]["difetti"]]
    tipo = {it["gid"]: it["tipo"] for it in items}
    scelti += [g for g in puliti if tipo[g] == "puntuale"][:3] + [
        g for g in puliti if tipo[g] == "tabella"
    ][:2]
    return scelti


def cmd_prepara(args: argparse.Namespace) -> int:
    from ar.gpu_guard import rifiuta_se_strata

    rifiuta_se_strata("preparazione (CPU+RAM)")
    OUT.mkdir(parents=True, exist_ok=True)
    records = leggi_jsonl(DEV)
    meta = {m["doc_id"]: m for m in leggi_jsonl(MANIFEST)}
    split = {r["doc_id"]: r["split"] for r in csv.DictReader(DOCUMENTI.open(encoding="utf-8"))}
    voci = R.parse_md_etichettati(MD.read_text(encoding="utf-8"))
    abbinati = R.abbina_etichettati(voci, records)
    if len(abbinati) != len(voci):
        print(f"ERRORE: abbinati {len(abbinati)}/{len(voci)} item etichettati", file=sys.stderr)
        return 2
    verdetti = json.loads(ADVISOR.read_text(encoding="utf-8"))["verdetti"]
    rng = random.Random(args.seme)
    controlli = scegli_controlli(records, {r["qid"] for r in abbinati.values()}, rng)

    # costruzione degli item, un documento alla volta
    docs: dict[str, R.DocContesto] = {}
    voci_item: list[dict] = []  # elementi: {"item", "etichetta", "controllo"}
    qid_a_etichetta = {r["qid"]: rid for rid, r in abbinati.items()}

    def ctx(doc_id: str) -> R.DocContesto:
        if doc_id not in docs:
            docs[doc_id] = R.DocContesto(doc_id, ESTRATTI / doc_id)
        return docs[doc_id]

    for r in records:
        it = R.costruisci_item(r, ctx(r["doc_id"]), meta[r["doc_id"]])
        voci_item.append(
            {"item": it, "etichetta": qid_a_etichetta.get(r["qid"]), "controllo": None}
        )
    for dom, ris in controlli:
        fin = {
            **dom,
            "answer_char_spans": ris["answer_char_spans"],
            "answer_text": ris["answer_text"],
            "header_text": ris.get("header_text"),
            "finestra": ris["finestra"],
            "pagine": ris["pagine"],
        }
        it = R.costruisci_item(fin, ctx(dom["doc_id"]), meta[dom["doc_id"]])
        voci_item.append(
            {
                "item": it,
                "etichetta": None,
                "controllo": {"qid_domanda": dom["qid"], "qid_risposta": ris["qid"]},
            }
        )
    print(f"item costruiti: {len(voci_item)} ({len(controlli)} controlli negativi)")

    # D2: risposte (>= 30 caratteri, >= 8 token) che compaiono identiche in un altro documento
    impronte_item: list[list[str]] = []
    for v in voci_item:
        it = v["item"]
        imp = R.impronte(R.token_duplicati(it["risposta"])) if len(it["risposta"]) >= 30 else []
        impronte_item.append(imp)
    tutte = frozenset(f for imp in impronte_item for f in imp)
    percorsi = sorted(str(p / "text.txt") for p in ESTRATTI.iterdir() if (p / "text.txt").exists())
    n_proc = max(1, min(os.cpu_count() or 1, 16))
    print(f"D2: {len(tutte)} impronte su {len(percorsi)} documenti, {n_proc} processi")
    presenti: dict[str, set[str]] = defaultdict(set)  # impronta -> documenti
    with Pool(n_proc, initializer=R._init_scansione, initargs=(tutte,)) as pool:
        for doc_id, hit in pool.imap_unordered(R.scansiona_documento, percorsi, chunksize=4):
            for f in hit:
                presenti[f].add(doc_id)
    for v, imp in zip(voci_item, impronte_item, strict=True):
        it = v["item"]
        altri = set.intersection(*[presenti[f] for f in imp]) - {it["doc_id"]} if imp else set()
        it["d2"] = [{"doc": d, "split": split.get(d)} for d in sorted(altri)[:6]]
        it["d2_n"] = len(altri)

    # gid mescolati: nessuna informazione su difetti o controlli nell'identificativo
    ordine = list(range(len(voci_item)))
    rng.shuffle(ordine)
    items, chiave, etichette = [], {}, {}
    for pos, i in enumerate(ordine, 1):
        v = voci_item[i]
        gid = f"i{pos:04d}"
        v["item"]["gid"] = gid
        items.append(v["item"])
        chiave[gid] = {
            "qid": v["item"]["qid"],
            "etichetta": v["etichetta"],
            "controllo": v["controllo"],
        }
        if v["etichetta"]:
            etichette[gid] = {
                "id": v["etichetta"],
                "verdetto": verdetti[v["etichetta"]],
                "difetti": DIFETTI_NOTI.get(v["etichetta"], []),
            }
    (OUT / "items.jsonl").write_text(
        "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8"
    )
    scrivi_json(OUT / "chiave.json", chiave)
    scrivi_json(OUT / "etichette.json", etichette)
    fase1 = {
        "seme": args.seme,
        "etichettati": sorted(g for g, c in chiave.items() if c["etichetta"]),
        "controlli": sorted(g for g, c in chiave.items() if c["controllo"]),
    }
    fase1["fase1a"] = scegli_fase1a(items, chiave, etichette)
    scrivi_json(OUT / "fase1.json", fase1)
    scrivi_json(OUT / "fase0_report.json", report_fase0(items, chiave, etichette))
    print(f"scritto {OUT}")
    return 0


def report_fase0(items: list[dict], chiave: dict, etichette: dict) -> dict:
    reali = [it for it in items if not chiave[it["gid"]]["controllo"]]
    tab = [it for it in reali if it["tipo"] == "tabella"]
    con_cand = [it for it in tab if it["cand_intestazione"]]
    accordo = [it for it in con_cand if it["header_attuale_ids"] == it["euristica_intestazione"]]
    rilevatori = {}
    for gid, e in etichette.items():
        it = next(x for x in items if x["gid"] == gid)
        rilevatori[e["id"]] = {
            "difetti": e["difetti"],
            "d1": [x["parola"] for x in it["d1"]],
            "d1_coppie": [x["coppia"] + " -> " + x["vicina"] for x in it["d1_coppie"]],
            "d2_n": it["d2_n"],
            "d3": it["d3"],
            "euristica": it["euristica_intestazione"],
            "attuale": it["header_attuale_ids"],
        }
    leak = Counter(d["split"] for it in reali for d in it["d2"][:1] if it["d2_n"])
    return {
        "n_item": len(items),
        "n_reali": len(reali),
        "tipo": dict(Counter(it["tipo"] for it in reali)),
        "span_ok": sum(it["span_ok"] for it in reali),
        "tabelle": {
            "n": len(tab),
            "riga_trovata_nei_blocchi": sum(it["tabella_trovata"] for it in tab),
            "con_candidati": len(con_cand),
            "euristica_uguale_all_attuale": len(accordo),
            "attuale_senza_header": sum(1 for it in tab if not it["span_intestazione"]),
            "euristica_vuota": sum(1 for it in con_cand if not it["euristica_intestazione"]),
            "n_candidati": quantili([len(it["cand_intestazione"]) for it in con_cand]),
        },
        "d1_item_con_nome_assente": sum(1 for it in reali if it["d1"]),
        "d1_esempi": [(it["qid"], it["d1"]) for it in reali if it["d1"]][:12],
        "d1_coppie_item": sum(1 for it in reali if it["d1_coppie"]),
        "d1_coppie_esempi": [(it["qid"], it["d1_coppie"]) for it in reali if it["d1_coppie"]][:25],
        "d2_item_duplicati_altrove": sum(1 for it in reali if it["d2_n"]),
        "d2_split_primo_duplicato": dict(leak),
        "d3_indice": sum(1 for it in reali if it["d3"]),
        "sovrapposizione_lessicale": quantili([it["sovrapposizione"] for it in reali]),
        "sovrapposizione_ge_0_5": sum(1 for it in reali if it["sovrapposizione"] >= 0.5),
        "titoli_candidati": quantili([len(it["titoli"]) for it in reali]),
        "caratteri": {
            k: quantili([len(it[k]) for it in reali])
            for k in ("ctx_cieco", "ctx_esteso", "risposta")
        },
        "rilevatori_sui_50": rilevatori,
    }


# --------------------------------------------------------------------------------- piano / esegui

TETTI_FASE1 = RR.Tetti(chiamate=700, token=1_500_000, chiamate_sol=120, chiamate_ora=1500)


def carica_items() -> dict[str, dict]:
    return {it["gid"]: it for it in leggi_jsonl(OUT / "items.jsonl")}


def insieme(nome: str, items: dict[str, dict]) -> list[dict]:
    f1 = json.loads((OUT / "fase1.json").read_text(encoding="utf-8"))
    if nome == "fase1a":
        gids = f1["fase1a"]
    elif nome == "fase1":
        gids = f1["etichettati"] + f1["controlli"]
    elif nome == "tutti":
        gids = sorted(items)
    else:
        raise SystemExit(f"insieme sconosciuto: {nome}")
    return [items[g] for g in gids]


def parse_tranche(testo: str) -> tuple[int, int]:
    """``"I:DIM"`` -> (I, DIM): I >= 0 indice della tranche, DIM >= 1 numero di item per tranche."""
    try:
        i, dim = (int(x) for x in testo.split(":"))
    except ValueError:
        raise SystemExit(
            f"--tranche vuole I:DIM (due interi, per esempio 0:150), non {testo!r}"
        ) from None
    if i < 0 or dim < 1:
        raise SystemExit(f"--tranche I:DIM con I >= 0 e DIM >= 1, non {testo!r}")
    return i, dim


def fetta_tranche(elementi: list, tranche: str | None) -> list:
    """Fetta ``[I*DIM, (I+1)*DIM)`` di ``elementi``; senza ``tranche`` la lista com'e'. Una fetta vuota e' un errore."""
    if not tranche:
        return elementi
    i, dim = parse_tranche(tranche)
    fetta = elementi[i * dim : (i + 1) * dim]
    if not fetta:
        n_tranche = -(-len(elementi) // dim)
        raise SystemExit(
            f"tranche {i}:{dim} vuota: l'insieme ha {len(elementi)} item, cioe' {n_tranche} tranche "
            f"(da 0 a {n_tranche - 1})"
        )
    return fetta


def scelti_di(a: argparse.Namespace, items: dict[str, dict]) -> list[dict]:
    """Item dell'insieme ``--insieme``; con ``--tranche I:DIM`` solo la fetta, nell'ordine dei gid (stabile)."""
    scelti = insieme(a.insieme, items)
    tranche = getattr(a, "tranche", None)
    return fetta_tranche(sorted(scelti, key=lambda it: it["gid"]), tranche) if tranche else scelti


def valida_uscita(tid: str, out: str) -> bool:
    """Il suffisso dopo ``_`` (T1..T6, R1, J) e' la chiave del ``VOCABOLARIO``; uno sconosciuto non e' valido."""
    suffisso = tid.split("_", 1)[-1]
    return suffisso in R.VOCABOLARIO and R.valida_uscita(suffisso, R.estrai_json(out))


def compiti_del_passo(passo: str, scelti: list[dict], livelli: str = "r1") -> list[dict]:
    if passo == "triage":
        return R.compiti_triage(scelti, livelli=livelli)
    raise SystemExit(f"passo sconosciuto: {passo}")


def stima(compiti: list[dict]) -> dict:
    """Compiti e token stimati: totali, per tipo di compito e per modello (Terra non conta come Sol)."""
    per_tipo: dict[str, list[int]] = defaultdict(list)
    per_modello: dict[str, list[int]] = defaultdict(list)
    for c in compiti:
        t = RR.stima_token(c["prompt"], c["model"])
        per_tipo[c["id"].split("_", 1)[1]].append(t)
        per_modello[c["model"]].append(t)
    return {
        "compiti": len(compiti),
        "token_stimati": sum(sum(v) for v in per_tipo.values()),
        "chiamate_sol": sum(1 for c in compiti if "sol" in c["model"]),
        "per_tipo": {
            k: {"n": len(v), "token_medi": sum(v) // len(v)} for k, v in sorted(per_tipo.items())
        },
        "per_modello": {
            k: {"compiti": len(v), "token_stimati": sum(v)} for k, v in sorted(per_modello.items())
        },
    }


def cmd_piano(a: argparse.Namespace) -> int:
    items = carica_items()
    compiti = compiti_del_passo(a.passo, scelti_di(a, items), livelli_di(a))
    print(json.dumps(stima(compiti), ensure_ascii=False, indent=2))
    return 0


def cmd_esegui(a: argparse.Namespace) -> int:
    items = carica_items()
    compiti = compiti_del_passo(a.passo, scelti_di(a, items), livelli_di(a))
    lavoro = OUT / "lavoro"
    budget = lavoro / "budget.json"
    if not a.dry_run:  # un dry-run non scrive nulla
        lavoro.mkdir(parents=True, exist_ok=True)
        if not budget.exists():
            TETTI_FASE1.salva(budget)
    tetti = RR.Tetti.da_file(budget) if budget.exists() else TETTI_FASE1
    print(
        f"{a.passo}/{a.insieme}: {json.dumps(stima(compiti), ensure_ascii=False)}\ntetti: {tetti}"
    )
    if a.dry_run:
        return 0
    ris = RR.esegui_compiti(
        compiti,
        lavoro,
        tetti,
        max_parallel=a.max_parallel,
        dimensione_pezzo=a.pezzo,
        valida=valida_uscita,
        livelli=livelli_di(a),
    )
    per_item: dict[str, dict] = defaultdict(dict)
    for tid, r in ris["risultati"].items():
        gid, nome = tid.split("_", 1)
        per_item[gid][nome] = {
            "status": r["status"],
            "fonte": r["fonte"],
            "uscita": R.estrai_json(r["output"]),
        }
        if per_item[gid][nome]["uscita"] is None:
            per_item[gid][nome]["testo"] = r["output"][:300]
    uscita = percorso_di(a.passo, a)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    with uscita.open("a", encoding="utf-8") as f:
        for gid, d in sorted(per_item.items()):
            f.write(json.dumps({"gid": gid, "insieme": a.insieme, **d}, ensure_ascii=False) + "\n")
    print(
        f"eseguiti {ris['eseguiti']}, dalla cache {ris['da_cache']}, fermato: {ris['fermato']}\n"
        + totali_registro(lavoro, livelli_di(a))
    )
    return 0 if not ris["fermato"] else 3


# --------------------------------------------------------------- decidi / ripara / verifica / giudica

AZIONI = OUT / "azioni.jsonl"
RISCRITTURE = OUT / "riscritture.jsonl"
VERIFICA = OUT / "verifica.jsonl"
GIUDICE = OUT / "giudice.jsonl"
CHIAVE = OUT / "chiave.json"
NOMI_TRIAGE = ("T1", "T2", "T3a", "T3b", "T4", "T6")
FILE_RISULTATI = {
    "triage": "triage.jsonl",
    "azioni": "azioni.jsonl",
    "riscritture": "riscritture.jsonl",
    "verifica": "verifica.jsonl",
    "giudice": "giudice.jsonl",
    "controllo": "controllo_l1.jsonl",
}


def livelli_di(a: argparse.Namespace) -> str:
    return getattr(a, "livelli", None) or "r1"


def nome_cartella_valido(cartella: str) -> str:
    if not cartella or cartella in (".", "..") or any(c in cartella for c in "/\\:"):
        raise SystemExit(f"--cartella non valida: {cartella!r} (un nome semplice, senza percorsi)")
    return cartella


def percorso(nome: str, livelli: str = "r1", cartella: str | None = None) -> Path:
    """File dei RISULTATI ``nome`` (chiave di ``FILE_RISULTATI``) di una variante di modelli.

    Con ``cartella`` (Fase 2) il file sta in ``OUT/fase2/<cartella>/`` qualunque siano i ``livelli`` (ma un livelli
    sconosciuto resta un errore); il percorso si calcola a ogni chiamata da ``OUT``.

    Con ``r1`` e' il file di sempre in OUT (le costanti ``AZIONI``, ``RISCRITTURE``, ... lette a ogni chiamata);
    con un altro nome sta in ``OUT/<livelli>/``. Input condivisi e ``lavoro/`` restano sempre in OUT."""
    if cartella is not None:
        if livelli not in R.LIVELLI:
            raise SystemExit(f"livelli sconosciuto: {livelli!r} (ammessi: {', '.join(R.LIVELLI)})")
        return OUT / "fase2" / nome_cartella_valido(cartella) / FILE_RISULTATI[nome]
    if livelli == "r1":
        noti = {
            "azioni": AZIONI,
            "riscritture": RISCRITTURE,
            "verifica": VERIFICA,
            "giudice": GIUDICE,
        }
        return noti.get(nome) or OUT / FILE_RISULTATI[nome]
    if livelli not in R.LIVELLI:
        raise SystemExit(f"livelli sconosciuto: {livelli!r} (ammessi: {', '.join(R.LIVELLI)})")
    return OUT / livelli / FILE_RISULTATI[nome]


def cartella_di(a: argparse.Namespace) -> str | None:
    return getattr(a, "cartella", None)


def percorso_di(nome: str, a: argparse.Namespace) -> Path:
    """``percorso`` con i ``--livelli`` e la ``--cartella`` degli argomenti."""
    return percorso(nome, livelli_di(a), cartella_di(a))


def azioni_di(a: argparse.Namespace) -> Path:
    """``--azioni`` se dato, altrimenti il file delle azioni della variante (o della cartella)."""
    return a.azioni or percorso_di("azioni", a)


def kw_livelli(livelli: str) -> dict:
    """Con ``r1`` non si passa nulla (le funzioni si chiamano con le firme di sempre), altrimenti ``livelli=``."""
    return {} if livelli == "r1" else {"livelli": livelli}


def totali_registro(lavoro: Path, livelli: str) -> str:
    """Riga dei totali del registro condiviso (tutti i livelli: i tetti sono comuni) e, per una variante, i suoi."""
    registro = RR.Registro(lavoro / "registro.jsonl")
    testo = f"totali: {registro.totali()}"
    if livelli != "r1":
        testo += f"\ntotali del livello {livelli}: {registro.totali(livelli=livelli)}"
    return testo


def leggi_se_esiste(p: Path) -> list[dict]:
    return leggi_jsonl(p) if p.exists() else []


def unisci_jsonl(path: Path, righe: list[dict]) -> None:
    """Riscrive ``path`` unendo per ``gid``: le righe nuove sostituiscono le vecchie, nessun doppione."""
    per_gid = {r["gid"]: r for r in leggi_se_esiste(path)}
    per_gid.update({r["gid"]: r for r in righe})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in sorted(per_gid.items())),
        encoding="utf-8",
    )


def carica_triage(
    livelli: str = "r1", obbligatorio: bool = True, cartella: str | None = None
) -> tuple[dict[str, dict[str, dict | None]], Counter]:
    """gid -> {T1..T6: uscita valida o None}; per ogni gid vale l'ULTIMA riga di ``triage.jsonl`` della variante.

    Un'uscita fuori dal vocabolario (per esempio ``frammento`` o ``nessun_titolo`` dei primi giri) diventa None; il
    secondo valore conta quante ne sono state scartate, per nome. Se il file manca: errore chiaro, oppure con
    ``obbligatorio`` falso ``({}, Counter())`` (per i dry-run).
    """
    p = percorso("triage", livelli, cartella)
    if not p.exists():
        if obbligatorio:
            raise SystemExit(
                f"manca {p}: esegui prima `esegui triage --insieme ... --livelli {livelli}"
                + (f" --cartella {cartella}`" if cartella else "`")
            )
        return {}, Counter()
    ultima: dict[str, dict] = {}
    for r in leggi_jsonl(p):
        ultima[r["gid"]] = r
    persi: Counter = Counter()
    esiti: dict[str, dict[str, dict | None]] = {}
    for gid, riga in ultima.items():
        esiti[gid] = {}
        for nome in NOMI_TRIAGE:
            u = (riga.get(nome) or {}).get("uscita")
            valida = R.valida_uscita(nome, u)
            if nome in riga and not valida:
                persi[nome] += 1
            esiti[gid][nome] = u if valida else None
    return esiti, persi


_TESTI: dict[str, str] = {}


def testo_documento(doc_id: str) -> str:
    if doc_id not in _TESTI:
        _TESTI[doc_id] = (ESTRATTI / doc_id / "text.txt").read_text(encoding="utf-8")
    return _TESTI[doc_id]


def carica_azioni(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"manca {path}: esegui prima `decidi`")
    return {r["gid"]: r for r in leggi_jsonl(path)}


def calcola_azioni(
    scelti: list[dict], triage: dict, controllo: dict[str, dict] | None = None
) -> tuple[list[dict], int, Counter]:
    """Azioni per gli item che hanno una riga di triage: (azioni, item senza triage, stati di T1).

    ``controllo``: gid -> riga di ``controllo_l1.jsonl`` (advisor); i dissensi diventano segnali e motivi per il giudice."""
    azioni, senza, stati = [], 0, Counter()
    for it in scelti:
        esiti = triage.get(it["gid"])
        if esiti is None:
            senza += 1
            continue
        p1 = RF.calcola_p1(testo_documento(it["doc_id"]), it, esiti.get("T1"))
        stati[p1["stato"]] += 1
        azioni.append(RF.decidi_triage(it, esiti, p1, (controllo or {}).get(it["gid"])))
    return azioni, senza, stati


def carica_controllo(
    path: Path | None, livelli: str = "r1", cartella: str | None = None
) -> tuple[dict[str, dict], Path | None]:
    """Righe di ``controllo_l1.jsonl`` per gid (vale l'ultima) e il file usato.

    ``path`` esplicito: deve esistere. Senza ``path`` si usa il file della variante se esiste, altrimenti nessun controllo."""
    if path is None:
        path = percorso("controllo", livelli, cartella)
        if not path.exists():
            return {}, None
    elif not path.exists():
        raise SystemExit(f"manca il file del controllo: {path}")
    return {r["gid"]: r for r in leggi_jsonl(path)}, path


def cmd_decidi(a: argparse.Namespace) -> int:
    items = carica_items()
    scelti = scelti_di(a, items)
    livelli = livelli_di(a)
    triage, persi = carica_triage(livelli, cartella=cartella_di(a))
    controllo, file_controllo = carica_controllo(a.controllo, livelli, cartella_di(a))
    azioni, senza, stati = calcola_azioni(scelti, triage, controllo)
    uscita = azioni_di(a)
    if not a.dry_run:
        uscita.parent.mkdir(parents=True, exist_ok=True)
        uscita.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in azioni), encoding="utf-8"
        )
    segnali = Counter(s for x in azioni for s in x["segnali"])
    motivi = Counter(m for x in azioni for m in x["giudice"])
    chiave = json.loads(CHIAVE.read_text(encoding="utf-8"))
    gids = {it["gid"] for it in scelti}
    controlli = {g for g, c in chiave.items() if c["controllo"] and g in gids}
    per_giudice = RF.scegli_per_giudice({x["gid"]: x for x in azioni}, controlli, a.campione_puliti)
    n_perche = Counter(per_giudice.values())
    print(
        f"decidi/{a.insieme}: {len(azioni)} item con triage ({senza} senza triage, saltati); "
        f"{'NON scritto' if a.dry_run else 'scritto'} {uscita}"
    )
    if file_controllo is not None:
        n_diss = sum(1 for x in azioni if RF.dissensi_advisor(controllo.get(x["gid"])))
        print(
            f"controllo dell'advisor: {file_controllo} ({len(controllo)} item); con dissenso: {n_diss}"
        )
    print(f"stati di T1: {dict(stati)}; uscite non valide scartate per nome: {dict(persi)}")
    print(f"segnali: {dict(sorted(segnali.items()))}")
    print(f"motivi per il giudice: {dict(sorted(motivi.items()))}")
    print(
        f"scartati (indice): {sum(1 for x in azioni if x['scarta'])}; con intestazione nuova: "
        f"{sum(1 for x in azioni if x['intestazione'])}; da riscrivere: {sum(1 for x in azioni if x['riscrivere'])}"
    )
    print(
        f"al giudice: {len(per_giudice)} = azione {n_perche['azione']} + campione puliti {n_perche['campione']} "
        f"(quota {a.campione_puliti}) + controlli {n_perche['controllo']}"
    )
    return 0


def lancia(nome: str, compiti: list[dict], a: argparse.Namespace) -> dict | None:
    """Stampa la stima; con ``--dry-run`` (o senza compiti) si ferma; altrimenti esegue con tetti, cache, interruttore."""
    lavoro = OUT / "lavoro"
    budget = lavoro / "budget.json"
    tetti = RR.Tetti.da_file(budget) if budget.exists() else TETTI_FASE1
    print(f"{nome}/{a.insieme}: {json.dumps(stima(compiti), ensure_ascii=False)}\ntetti: {tetti}")
    if a.dry_run or not compiti:
        return None
    lavoro.mkdir(parents=True, exist_ok=True)
    if not budget.exists():
        TETTI_FASE1.salva(budget)
    ris = RR.esegui_compiti(
        compiti,
        lavoro,
        tetti,
        max_parallel=a.max_parallel,
        dimensione_pezzo=a.pezzo,
        valida=valida_uscita,
        livelli=livelli_di(a),
    )
    print(
        f"eseguiti {ris['eseguiti']}, dalla cache {ris['da_cache']}, fermato: {ris['fermato']}\n"
        + totali_registro(lavoro, livelli_di(a))
    )
    return ris


def stato_di(ris: dict, tid: str) -> str | None:
    """Stato di un compito; None se non c'e' (non lanciato). ``skipped`` = non eseguito."""
    r = ris["risultati"].get(tid)
    return r["status"] if r else None


def uscita_valida(ris: dict, tid: str) -> dict | None:
    """Uscita JSON del compito se riuscito e dentro il vocabolario chiuso (il suffisso dell'id dice quale), o None."""
    r = ris["risultati"].get(tid)
    if not r or r["status"] != "ok":
        return None
    u = R.estrai_json(r["output"])
    return u if R.valida_uscita(tid.split("_", 1)[1], u) else None


def scelti_con_azione(a: argparse.Namespace) -> tuple[dict, dict, set[str]]:
    items = carica_items()
    gids = {it["gid"] for it in scelti_di(a, items)}
    return items, carica_azioni(azioni_di(a)), gids


def cmd_ripara(a: argparse.Namespace) -> int:
    items, azioni, gids = scelti_con_azione(a)
    kw = kw_livelli(livelli_di(a))
    sel = [(g, az) for g, az in sorted(azioni.items()) if g in gids and az.get("riscrivere")]
    ris = lancia("ripara", [RF.compito_r1(items[g], az, **kw) for g, az in sel], a)
    if ris is None:
        return 0
    righe, falliti = [], Counter()
    for g, az in sel:
        tid = f"{g}r_R1"
        stato = stato_di(ris, tid)
        if stato in (None, "skipped"):
            continue  # non eseguito (tetto, STOP, pausa): nessuna riga, si riprende
        u = uscita_valida(ris, tid)
        if u is None:
            righe.append(
                {
                    "gid": g,
                    "nuova": None,
                    "ok": False,
                    "controlli": {"uscita": "non_valida" if stato == "ok" else stato},
                }
            )
            falliti["uscita"] += 1
            continue
        nuova = " ".join(u["domanda"].split())
        ok, controlli = RF.controlla_riscrittura(items[g], nuova, az)
        righe.append({"gid": g, "nuova": nuova, "ok": ok, "controlli": controlli})
        falliti.update(list(controlli))  # i NOMI dei controlli non superati (i valori sono il dettaglio)
    unisci_jsonl(percorso_di("riscritture", a), righe)
    print(
        f"riscritture scritte {len(righe)}/{len(sel)}: ok {sum(r['ok'] for r in righe)}; "
        f"controlli falliti: {dict(sorted(falliti.items()))}"
    )
    return 0 if not ris["fermato"] else 3


def cmd_verifica(a: argparse.Namespace) -> int:
    items, azioni, gids = scelti_con_azione(a)
    livelli = livelli_di(a)
    kw = kw_livelli(livelli)
    riscritture = {r["gid"]: r for r in leggi_se_esiste(percorso_di("riscritture", a))}
    # riscritture di azioni che oggi non hanno piu' `riscrivere` (un nuovo `decidi`) sono righe vecchie: si saltano
    sel = [
        g
        for g in sorted(riscritture)
        if g in gids and riscritture[g]["ok"] and (azioni.get(g) or {}).get("riscrivere")
    ]
    triage, _ = carica_triage(livelli, cartella=cartella_di(a))
    compiti, ambito = [], {}
    for g in sel:
        ambito[g] = "ambito" in azioni[g]["riscrivere"]["motivi"]
        t3a = triage.get(g, {}).get("T3a")
        t3a_testo = json.dumps(t3a, ensure_ascii=False) if ambito[g] and t3a else None
        compiti += RF.compiti_verifica(items[g], riscritture[g]["nuova"], t3a_testo, **kw)
    ris = lancia("verifica", compiti, a)
    if ris is None:
        return 0
    righe = []
    ids_compiti = {c["id"] for c in compiti}
    for g in sel:
        attesi = [t for t in (f"{g}v_T1", f"{g}v_T2", f"{g}v_T3b") if t in ids_compiti]
        if any(stato_di(ris, t) in (None, "skipped") for t in attesi):
            continue  # pezzo non eseguito: nessuna riga
        t1v, t2v, t3bv = (uscita_valida(ris, f"{g}v_{n}") for n in ("T1", "T2", "T3b"))
        p1v = RF.calcola_p1(testo_documento(items[g]["doc_id"]), items[g], t1v)
        ok, controlli = RF.verifica_ok(azioni[g], p1v, t2v, t3bv)
        righe.append(
            {
                "gid": g,
                "nuova": riscritture[g][
                    "nuova"
                ],  # la domanda verificata: il giudice la accetta solo se coincide
                "T1v": p1v["stato"],
                "T2v": t2v["autonoma"] if t2v else None,
                "T3bv": t3bv["nomina"] if t3bv else None,
                "ok": ok,
                "controlli": controlli,
            }
        )
    unisci_jsonl(percorso_di("verifica", a), righe)
    cattivi = Counter(c for r in righe for c in r["controlli"])
    print(
        f"verifiche scritte {len(righe)}/{len(sel)}: ok {sum(r['ok'] for r in righe)}; "
        f"controlli falliti: {dict(sorted(cattivi.items()))}"
    )
    return 0 if not ris["fermato"] else 3


def cmd_giudica(a: argparse.Namespace) -> int:
    items, azioni, gids = scelti_con_azione(a)
    chiave = json.loads(CHIAVE.read_text(encoding="utf-8"))
    controlli = {g for g, c in chiave.items() if c["controllo"] and g in gids}
    perche = RF.scegli_per_giudice(
        {g: az for g, az in azioni.items() if g in gids}, controlli, a.campione_puliti
    )
    livelli = livelli_di(a)
    kw = kw_livelli(livelli)
    riscritture = {r["gid"]: r for r in leggi_se_esiste(percorso_di("riscritture", a))}
    verifiche = {r["gid"]: r for r in leggi_se_esiste(percorso_di("verifica", a))}
    compiti, proposte = [], {}
    for g in perche:
        az = azioni.get(g) or {}
        # riscrittura non verificata (o non ammessa): il giudice vede l'item SENZA la domanda proposta
        nuova = RF.domanda_proposta(az, riscritture.get(g), verifiche.get(g))
        header = (
            RF.testo_intestazione(items[g], az["intestazione"]["ids"])
            if az.get("intestazione")
            else None
        )
        proposte[g] = {"domanda": bool(nuova), "intestazione": bool(header)}
        compiti.append(RF.compito_giudice(items[g], az, nuova, header, **kw))
    n_perche = Counter(perche.values())
    print(
        f"giudica/{a.insieme}: {len(perche)} item = azione {n_perche['azione']} + campione puliti "
        f"{n_perche['campione']} (quota {a.campione_puliti}) + controlli {n_perche['controllo']}; "
        f"con domanda proposta {sum(p['domanda'] for p in proposte.values())}, con intestazione proposta "
        f"{sum(p['intestazione'] for p in proposte.values())}"
    )
    ris = lancia("giudica", compiti, a)
    if ris is None:
        return 0
    righe, non_validi = [], 0
    for g in perche:
        stato = stato_di(ris, f"{g}g_J")
        if stato in (None, "skipped"):
            continue  # non eseguito: nessuna riga, si riprende
        proposta = proposte[g]["domanda"] or proposte[g]["intestazione"]
        giud = RF.giudizio(uscita_valida(ris, f"{g}g_J"), proposta)
        if giud is None:
            non_validi += 1
            giud = {
                "corretta": None,
                "autonoma": None,
                "scelta": None,
                "motivo": None,
                "errore": "uscita_non_valida",
            }
        righe.append({"gid": g, **giud, "perche": perche[g], "proposta": proposte[g]})
    unisci_jsonl(percorso_di("giudice", a), righe)
    print(f"giudizi scritti {len(righe)}/{len(perche)} (uscite non valide: {non_validi})")
    for motivo in ("azione", "campione", "controllo"):
        r = [x for x in righe if x["perche"] == motivo and not x.get("errore")]
        print(
            f"  {motivo}: {len(r)} -> corretta {dict(Counter(x['corretta'] for x in r))}, autonoma "
            f"{dict(Counter(x['autonoma'] for x in r))}, scelta {dict(Counter(x['scelta'] for x in r))}"
        )
    c = [x for x in righe if x["perche"] == "controllo" and not x.get("errore")]
    print(
        f"controlli negativi scartati: {sum(x['scelta'] == 'scarta' for x in c)}/{len(c)} (atteso >= 9/10, 0 riparati)"
    )
    p = [x for x in righe if x["perche"] == "campione" and not x.get("errore")]
    print(
        f"puliti nel campione ok (corretta si, autonoma si, scelta originale): "
        f"{sum(x['corretta'] == 'si' and x['autonoma'] == 'si' and x['scelta'] == 'originale' for x in p)}/{len(p)}"
    )
    return 0 if not ris["fermato"] else 3


# --------------------------------------------------------------------------- controlla (advisor)


def cmd_controlla(a: argparse.Namespace) -> int:
    """Advisor del livello banale: Terra ripete in cieco T1, T2, T4 e si confronta con il triage della variante."""
    if not 0 <= a.quota <= 1:
        raise SystemExit(f"--quota deve stare fra 0 e 1, non {a.quota}")
    livelli = livelli_di(a)
    items = carica_items()
    gids = [it["gid"] for it in scelti_di(a, items)]
    p_azioni = azioni_di(a)
    azioni: dict[str, dict] = {}
    if p_azioni.exists():
        azioni = {r["gid"]: r for r in leggi_jsonl(p_azioni)}
    elif a.dry_run or a.quota >= 1.0:
        print(
            f"ATTENZIONE: manca {p_azioni}: nessun item risulta 'toccato', si applica la quota a tutti "
            f"(quota {a.quota})"
        )
    else:
        raise SystemExit(f"manca {p_azioni}: esegui prima `decidi` (oppure usa --quota 1.0)")
    triage, _ = carica_triage(livelli, obbligatorio=not a.dry_run, cartella=cartella_di(a))
    if not triage and not a.dry_run:
        raise SystemExit(f"il triage di {livelli} e' vuoto: niente da confrontare")
    perche = RF.scegli_per_advisor(azioni, gids, a.quota)
    senza_triage = []
    if triage:  # senza il triage della variante (solo in dry-run) non si puo' escludere nessuno
        senza_triage = [g for g in perche if g not in triage]
        perche = {g: v for g, v in perche.items() if g in triage}
    elif a.dry_run:
        print(f"ATTENZIONE: triage di {livelli} non ancora eseguito: stima sull'insieme intero")
    compiti: list[dict] = []
    for g in perche:
        compiti += RF.compiti_advisor(items[g], con_t4=RF.serve_t4_advisor(items[g]))
    n_perche = Counter(perche.values())
    print(
        f"controlla/{a.insieme} (livelli {livelli}, quota {a.quota}): {len(perche)} item = toccati "
        f"{n_perche['toccato']} + campione {n_perche['campione']}; senza triage (saltati): {len(senza_triage)}; "
        f"T4 saltato per d3 su {sum(1 for g in perche if not RF.serve_t4_advisor(items[g]))}; "
        f"modello advisor: {R.ADVISOR[0]} thinking {R.ADVISOR[1]}"
    )
    ris = lancia("controlla", compiti, a)
    if ris is None:
        return 0
    righe = []
    for g, motivo in perche.items():
        con_t4 = RF.serve_t4_advisor(items[g])
        attesi = [f"{g}c_{t}" for t in RF.COMPITI_ADVISOR if t != "T4" or con_t4]
        if any(stato_di(ris, t) in (None, "skipped") for t in attesi):
            continue  # non eseguito (tetto, STOP, pausa): nessuna riga, si riprende
        advisor = {t: uscita_valida(ris, f"{g}c_{t}") for t in RF.COMPITI_ADVISOR}
        testo = testo_documento(items[g]["doc_id"])
        righe.append(RF.confronta_advisor(testo, items[g], triage[g], advisor, con_t4, motivo))
    unisci_jsonl(percorso_di("controllo", a), righe)
    tassi = RF.tassi_accordo(righe)
    print(f"controllo scritto per {len(righe)}/{len(perche)} item: {percorso_di('controllo', a)}")
    for t, v in tassi["per_compito"].items():
        accordo = "n/d" if v["tasso"] is None else f"{v['tasso']:.1%}"
        print(
            f"  {t}: accordo {accordo} ({v['concordi']}/{v['n']}), dissensi {v['dissensi']}, "
            f"non confrontabili {v['non_confrontabili']}"
        )
    print(f"item con almeno un dissenso: {tassi['con_dissenso']}/{tassi['n_item']}")
    return 0 if not ris["fermato"] else 3


# --------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepara", help="Fase 0: item, candidati, controlli, insiemi di Fase 1")
    pr.add_argument("--seme", type=int, default=SEME)
    pr.set_defaults(f=cmd_prepara)
    livelli_help = (
        "variante di modelli (riparazione.LIVELLI); con un nome diverso da r1 i risultati vanno in OUT/<NOME>/, "
        "input condivisi e lavoro/ restano in OUT"
    )
    tranche_help = "solo la tranche I (da 0) di DIM item, dell'insieme ordinato per gid: la fetta [I*DIM, (I+1)*DIM)"
    cartella_help = (
        "i file dei risultati (triage, azioni, riscritture, verifica, giudice, controllo_l1) vanno in "
        "OUT/fase2/NOME/; ha la precedenza su --livelli; input condivisi e lavoro/ restano in OUT"
    )
    for nome, f, aiuto in (
        ("piano", cmd_piano, "compiti e token stimati, senza chiamare nessun modello"),
        ("esegui", cmd_esegui, "esegue un passo con tetti, cache e interruttore"),
    ):
        sp = sub.add_parser(nome, help=aiuto)
        sp.add_argument("passo", choices=["triage"])
        sp.add_argument("--insieme", choices=["fase1a", "fase1", "tutti"], required=True)
        sp.add_argument("--livelli", choices=list(R.LIVELLI), default="r1", help=livelli_help)
        sp.add_argument("--tranche", default=None, metavar="I:DIM", help=tranche_help)
        if nome == "esegui":
            sp.add_argument("--cartella", default=None, metavar="NOME", help=cartella_help)
            sp.add_argument("--max-parallel", type=int, default=8)
            sp.add_argument(
                "--pezzo", type=int, default=60, help="compiti per pezzo (senza spezzare un item)"
            )
            sp.add_argument("--dry-run", action="store_true")
        sp.set_defaults(f=f)
    for nome, f, aiuto in (
        ("decidi", cmd_decidi, "SENZA modelli: dal triage a azioni.jsonl"),
        ("ripara", cmd_ripara, "R1 (Luna): riscrittura minima, controlli in codice"),
        ("verifica", cmd_verifica, "T1/T2/T3b (Luna) sulle riscritture ammesse"),
        ("giudica", cmd_giudica, "giudice Sol: azioni, campione di puliti, controlli"),
        ("controlla", cmd_controlla, "advisor (Terra) in cieco su T1/T2/T4, confronto col triage"),
    ):
        sp = sub.add_parser(nome, help=aiuto)
        sp.add_argument("--insieme", choices=["fase1a", "fase1", "tutti"], required=True)
        sp.add_argument("--livelli", choices=list(R.LIVELLI), default="r1", help=livelli_help)
        sp.add_argument("--tranche", default=None, metavar="I:DIM", help=tranche_help)
        sp.add_argument("--cartella", default=None, metavar="NOME", help=cartella_help)
        sp.add_argument(
            "--azioni",
            type=Path,
            default=None,
            help="file delle azioni: `decidi` lo scrive, gli altri lo leggono (default: azioni.jsonl della "
            "variante, cioe' OUT/azioni.jsonl per r1)",
        )
        sp.add_argument("--dry-run", action="store_true")
        if nome == "decidi":
            sp.add_argument(
                "--controllo",
                type=Path,
                default=None,
                help="controllo_l1.jsonl dell'advisor: ogni dissenso aggiunge il segnale advisor_dissente_<T> e il "
                "motivo advisor_dissente (default: quello della variante, se esiste)",
            )
        if nome == "controlla":
            sp.add_argument(
                "--quota",
                type=float,
                default=1.0,
                help="quota degli item NON toccati controllati comunque (seme fisso); 1.0 = tutto l'insieme",
            )
        if nome in ("decidi", "giudica"):
            sp.add_argument(
                "--campione-puliti",
                type=float,
                default=0.10,
                help="quota di item NON toccati mandati comunque al giudice (falsi negativi)",
            )
        if nome != "decidi":
            sp.add_argument("--max-parallel", type=int, default=16)
            sp.add_argument(
                "--pezzo", type=int, default=60, help="compiti per pezzo (senza spezzare un item)"
            )
        sp.set_defaults(f=f)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
