#!/usr/bin/env python3
"""Costruisce le basi documentali del dataset sintetico v2 (synth-v2).

Una base e' l'insieme di documenti tra cui il sistema cerca: una domanda e' valida
solo se ha risposta unica nella sua base. Lo script legge data/splits/documents.csv,
data/splits/esclusi_estrazione.json, la cartella data/extracted/<doc_id>/ e, solo per
l'anno, data/raw/corpus/manifest.jsonl. Per ogni split (train, dev, test) produce tre
regimi di basi, riportati separatamente:

- tipica: da 3 a 6 documenti, al massimo uno per tipo, emittenti distinti, lingue miste
  (it/en). Campionate con seme fisso; il campionamento privilegia i documenti sotto la
  copertura minima, cosi' ogni documento compare in almeno --min-copertura basi tipiche.
- difficile: da 4 a 10 documenti con piu' documenti dello stesso tipo. Ogni base contiene
  una coppia quasi gemella (stesso tipo, stessa lingua, stesso emittente o gruppo) quando
  lo split ne ha; la coppia e' rinforzata da altri documenti dello stesso tipo.
- grande: una sola base per split con tutti i documenti dello split (curva di scala).

Regole:
- si usano solo documenti con ruolo "principale". I "controllo_facile" (contratti CUAD)
  sono esclusi tassativamente: contaminerebbero un benchmark esterno;
- si usano solo documenti con text.txt presente e non elencati in esclusi_estrazione.json;
- ogni base sta dentro uno solo split: le basi non mescolano mai split;
- il controllo sui gruppi verifica che nessun gruppo compaia in piu' split (solo train,
  dev, test: le righe "escluso" non contano). Un errore interrompe lo script;
- i metadati (tipo, emittente, gruppo, lingua, anno) servono SOLO a costruire le basi e
  vengono scritti nei metadati di ciascuna base. Nessun componente del sistema
  (indicizzatore, retriever, modello, prompt, valutazione) deve usarli come input o segnale.

Output: <out-dir>/basi.json e <out-dir>/basi.riepilogo.json. Solo libreria standard e
solo CPU. Il campionamento e' deterministico dato --seme: ogni (seme, split, regime) ha
un proprio generatore, quindi cambiare --n-difficile non altera le basi tipiche.

Uso:
    .venv/Scripts/python.exe -X utf8 scripts/costruisci_basi.py --seme 0
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_REALI = ("train", "dev", "test")
REGIMI = ("tipica", "difficile", "grande")
TIPICA_MIN, TIPICA_MAX = 3, 6
DIFF_MIN, DIFF_MAX = 4, 10
DEFAULT_N_TIPICA = {"train": 300, "dev": 40, "test": 40}
DEFAULT_N_DIFFICILE = {"train": 150, "dev": 25, "test": 25}
VERSIONE = 1

AVVERTENZA = (
    "I metadati tipo, emittente, gruppo, lingua e anno servono SOLO a costruire le basi. "
    "Nessun componente del sistema (indicizzatore, retriever, modello, prompt, valutazione) "
    "deve usarli come input o come segnale: una base e' un insieme di doc_id."
)

# Gruppi distinti dello stesso emittente reale (filiali, centri studi, marchi). Il gruppo
# viene mappato a una famiglia: la famiglia e' la chiave usata per "emittenti tutti diversi"
# e per la coppia quasi gemella. Mappatura esplicita, ricavata dai dati: collisioni trovate
# con il confronto dei nomi normalizzati (Aeroporto di Bologna, Confindustria, Fineco/FinecoBank,
# Intesa Sanpaolo, Siemens/Siemens Energy, Unilever/Unilever Nigeria, Conad).
FAMIGLIE = {
    "g-aeroportodibologna": "aeroporto-bologna",
    "g-aeroportogmarconidibolognaadb": "aeroporto-bologna",
    "g-aeroportoguglielmomarconidibologna": "aeroporto-bologna",
    "g-confindustria": "confindustria",
    "g-confindustriacentrostudi": "confindustria",
    "g-confindustriavenetoest": "confindustria",
    "g-fineco": "fineco",
    "g-finecobank": "fineco",
    "g-intesasanpaolo": "intesa-sanpaolo",
    "g-intesasanpaoloinnovationcenter": "intesa-sanpaolo",
    "g-intesasanpaoloresearch": "intesa-sanpaolo",
    "g-siemens": "siemens",
    "g-siemensenergy": "siemens",
    "g-unilever": "unilever",
    "g-unilevernigeria": "unilever",
    "g-conad": "conad",
    "g-conadcentronord": "conad",
}


def _errore(msg: str) -> None:
    print(f"ERRORE: {msg}", file=sys.stderr)


def _parse_mappa_split(testo: str, default: dict[str, int], nome: str) -> dict[str, int]:
    """Legge 'train=300,dev=40,test=40'; gli split non indicati restano al default."""
    mappa = dict(default)
    for parte in testo.split(","):
        parte = parte.strip()
        if not parte:
            continue
        chiave, _, valore = parte.partition("=")
        chiave = chiave.strip()
        if chiave not in SPLIT_REALI or not valore.strip().isdigit():
            raise SystemExit(f"{nome}: formato non valido '{parte}' (atteso split=intero)")
        mappa[chiave] = int(valore)
    return mappa


def stato_anno(a: dict, b: dict) -> str:
    if a["anno"] is None or b["anno"] is None:
        return "anno_ignoto"
    return "anni_diversi" if a["anno"] != b["anno"] else "stesso_anno"


def carica_documenti(root: Path) -> tuple[list[dict], list[dict], dict]:
    """Ritorna (tutte le righe, documenti usabili ordinati per doc_id, conteggi degli scarti)."""
    righe = list(csv.DictReader((root / "data/splits/documents.csv").open(encoding="utf-8", newline="")))
    esclusi = json.loads((root / "data/splits/esclusi_estrazione.json").read_text(encoding="utf-8"))["esclusi"]

    anni: dict[str, int | None] = {}
    manifest = root / "data/raw/corpus/manifest.jsonl"
    if manifest.is_file():
        for riga in manifest.read_text(encoding="utf-8").splitlines():
            if riga.strip():
                m = json.loads(riga)
                anni[m["doc_id"]] = m.get("anno")

    scarti = Counter()
    usabili = []
    for r in righe:
        if r["ruolo"] != "principale":
            scarti[f"ruolo={r['ruolo']}"] += 1
            continue
        if r["doc_id"] in esclusi:
            scarti["esclusi_estrazione"] += 1
            continue
        if not (root / "data/extracted" / r["doc_id"] / "text.txt").is_file():
            scarti["senza_text_txt"] += 1
            continue
        if r["split"] not in SPLIT_REALI:
            scarti[f"split={r['split']}"] += 1
            continue
        if r["tipo"] == "contratto":
            raise SystemExit(f"documento {r['doc_id']} di tipo contratto tra i principali: controllo fallito")
        usabili.append({
            "doc_id": r["doc_id"],
            "split": r["split"],
            "tipo": r["tipo"],
            "lingua": r["lingua"],
            "emittente": r["emittente"],
            "gruppo": r["gruppo"],
            "famiglia": FAMIGLIE.get(r["gruppo"], r["gruppo"]),
            "anno": anni.get(r["doc_id"]),
        })
    usabili.sort(key=lambda d: d["doc_id"])
    return righe, usabili, dict(scarti)


def controlla_gruppi(righe: list[dict], usabili: list[dict]) -> tuple[list[str], list[str]]:
    """Ritorna (errori, avvisi). Errore: un gruppo compare in piu' split (righe reali)."""
    errori, avvisi = [], []
    per_gruppo: dict[str, set[str]] = defaultdict(set)
    for r in righe:
        if r["split"] in SPLIT_REALI:
            per_gruppo[r["gruppo"]].add(r["split"])
    for g in sorted(per_gruppo):
        if len(per_gruppo[g]) > 1:
            errori.append(f"gruppo {g} compare in piu' split: {sorted(per_gruppo[g])}")

    per_gruppo_u: dict[str, set[str]] = defaultdict(set)
    per_famiglia: dict[str, set[str]] = defaultdict(set)
    for d in usabili:
        per_gruppo_u[d["gruppo"]].add(d["split"])
        per_famiglia[d["famiglia"]].add(d["split"])
    for g in sorted(per_gruppo_u):
        if len(per_gruppo_u[g]) > 1:
            errori.append(f"gruppo {g} usabile in piu' split: {sorted(per_gruppo_u[g])}")
    for f in sorted(per_famiglia):
        if len(per_famiglia[f]) > 1:
            avvisi.append(f"famiglia emittente {f} usabile in piu' split: {sorted(per_famiglia[f])}")
    return errori, avvisi


def coppie_quasi_gemelle(docs: list[dict]) -> list[tuple[dict, dict, str]]:
    """Coppie di documenti dello stesso split con stesso tipo, lingua e famiglia di emittente."""
    out = []
    for i, a in enumerate(docs):
        for b in docs[i + 1:]:
            if a["tipo"] == b["tipo"] and a["lingua"] == b["lingua"] and a["famiglia"] == b["famiglia"]:
                out.append((a, b, stato_anno(a, b)))
    return out


def _scegli_tipica(per_tipo: dict, tipi: list[str], cov: dict, min_cov: int, rng: random.Random) -> list[dict]:
    n = rng.randint(TIPICA_MIN, TIPICA_MAX)

    def chiave(t: str):
        docs_t = per_tipo[t]
        sotto = any(cov[d["doc_id"]] < min_cov for d in docs_t)
        minc = min(cov[d["doc_id"]] for d in docs_t)
        return (0 if sotto else 1, minc, rng.random())

    scelti: list[dict] = []
    famiglie: set[str] = set()
    for t in sorted(tipi, key=chiave):
        if len(scelti) == n:
            break
        candidati = [d for d in per_tipo[t] if d["famiglia"] not in famiglie]
        if not candidati:
            continue
        d = min(candidati, key=lambda x: (cov[x["doc_id"]], rng.random()))
        scelti.append(d)
        famiglie.add(d["famiglia"])
    return scelti


def _assicura_lingue_miste(scelti: list[dict], per_tipo: dict, cov: dict) -> list[dict]:
    """Se la base e' monolingue, sostituisce un documento con uno di altra lingua, stesso tipo."""
    if len({d["lingua"] for d in scelti}) > 1:
        return scelti
    for i, d in enumerate(scelti):
        altre_famiglie = {x["famiglia"] for j, x in enumerate(scelti) if j != i}
        alternative = [
            x for x in per_tipo[d["tipo"]]
            if x["lingua"] != d["lingua"] and x["famiglia"] not in altre_famiglie
        ]
        if alternative:
            nuovo = min(alternative, key=lambda x: (cov[x["doc_id"]], x["doc_id"]))
            return scelti[:i] + [nuovo] + scelti[i + 1:]
    return scelti


def _mista(base: list[dict]) -> bool:
    return len({x["lingua"] for x in base}) > 1


def ripara_copertura(basi: list[list[dict]], docs: list[dict], min_cov: int) -> int:
    """Porta ogni documento ad almeno min_cov basi tipiche, senza cambiare il numero di basi.

    Per un documento sotto il minimo prova, nell'ordine:
    1) l'aggiunta a una base che non ha il suo tipo, se la base ha meno di TIPICA_MAX documenti;
    2) la sostituzione, in una base, di un documento dello stesso tipo che ha copertura in eccesso.
    In entrambi i casi rispetta un documento per tipo, emittenti distinti (famiglia) e, se la
    base era mista, la mescolanza di lingue. Ritorna il numero di modifiche eseguite.
    """
    cov: Counter = Counter(d["doc_id"] for b in basi for d in b)
    modifiche = 0
    for d in sorted(docs, key=lambda x: x["doc_id"]):
        id_ = d["doc_id"]
        while cov[id_] < min_cov:
            fatto = False
            for b in basi:
                if len(b) >= TIPICA_MAX or any(x["tipo"] == d["tipo"] for x in b):
                    continue
                if any(x["famiglia"] == d["famiglia"] for x in b):
                    continue
                b.append(d)
                b.sort(key=lambda x: x["doc_id"])
                fatto = True
                break
            if not fatto:
                for b in basi:
                    for j, x in enumerate(b):
                        if x["tipo"] != d["tipo"] or cov[x["doc_id"]] <= min_cov:
                            continue
                        altri = b[:j] + b[j + 1:]
                        if any(y["famiglia"] == d["famiglia"] for y in altri):
                            continue
                        nuova = sorted(altri + [d], key=lambda y: y["doc_id"])
                        if _mista(b) and not _mista(nuova):
                            continue
                        b[:] = nuova
                        cov[x["doc_id"]] -= 1
                        fatto = True
                        break
                    if fatto:
                        break
            if not fatto:
                break
            cov[id_] += 1
            modifiche += 1
    return modifiche


def costruisci_tipiche(docs: list[dict], n_basi: int, min_cov: int, rng: random.Random) -> tuple[list[list[dict]], int]:
    per_tipo: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        per_tipo[d["tipo"]].append(d)
    tipi = sorted(per_tipo)
    cov = {d["doc_id"]: 0 for d in docs}
    basi = []
    for _ in range(n_basi):
        scelti: list[dict] = []
        for _tentativo in range(200):
            scelti = _scegli_tipica(per_tipo, tipi, cov, min_cov, rng)
            if len(scelti) >= TIPICA_MIN:
                break
        if len(scelti) < TIPICA_MIN:
            raise SystemExit("impossibile costruire una base tipica con 3 documenti: controllare i dati")
        scelti = _assicura_lingue_miste(scelti, per_tipo, cov)
        for d in scelti:
            cov[d["doc_id"]] += 1
        basi.append(sorted(scelti, key=lambda d: d["doc_id"]))
    riparazioni = ripara_copertura(basi, docs, min_cov)
    return basi, riparazioni


def costruisci_difficili(docs: list[dict], coppie: list, n_basi: int, rng: random.Random) -> list[list[dict]]:
    per_tipo: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        per_tipo[d["tipo"]].append(d)
    tipi_multipli = sorted(t for t in per_tipo if len(per_tipo[t]) >= 2)
    cov = {d["doc_id"]: 0 for d in docs}
    cov_coppia = [0] * len(coppie)
    basi = []
    for _ in range(n_basi):
        n = rng.randint(DIFF_MIN, DIFF_MAX)
        if coppie:
            i = min(
                range(len(coppie)),
                key=lambda k: (cov_coppia[k], 0 if coppie[k][2] != "stesso_anno" else 1, rng.random()),
            )
            cov_coppia[i] += 1
            a, b, _stato = coppie[i]
            scelti = [a, b]
        else:
            t = rng.choice(tipi_multipli)
            scelti = rng.sample(per_tipo[t], 2)
        tipo_base = scelti[0]["tipo"]
        presenti = {d["doc_id"] for d in scelti}

        # rinforzo: altri documenti dello stesso tipo della coppia, per rendere la base difficile
        extra = rng.randint(1, 2)
        for _ in range(extra):
            if len(scelti) >= n:
                break
            pool = [d for d in per_tipo[tipo_base] if d["doc_id"] not in presenti]
            if not pool:
                break
            d = min(pool, key=lambda x: (cov[x["doc_id"]], rng.random()))
            scelti.append(d)
            presenti.add(d["doc_id"])

        # riempimento con i documenti meno coperti
        while len(scelti) < n:
            pool = [d for d in docs if d["doc_id"] not in presenti]
            if not pool:
                break
            d = min(pool, key=lambda x: (cov[x["doc_id"]], rng.random()))
            scelti.append(d)
            presenti.add(d["doc_id"])

        for d in scelti:
            cov[d["doc_id"]] += 1
        basi.append(sorted(scelti, key=lambda d: d["doc_id"]))
    return basi


def _base(id_: str, regime: str, split: str, docs: list[dict], coppie_contenute: int) -> dict:
    tipi = Counter(d["tipo"] for d in docs)
    lingue = Counter(d["lingua"] for d in docs)
    return {
        "id": id_,
        "regime": regime,
        "split": split,
        "doc_ids": [d["doc_id"] for d in docs],
        "n_doc": len(docs),
        "tipi": dict(sorted(tipi.items())),
        "lingue": dict(sorted(lingue.items())),
        "emittenti": sorted({d["emittente"] for d in docs}),
        "max_per_tipo": max(tipi.values()),
        "lingua_mista": len(lingue) > 1,
        "coppie_quasi_gemelle": coppie_contenute,
    }


def _verifica_base(base: dict, docs_split: dict[str, dict], ha_coppie: bool, errori: list[str]) -> None:
    ids = base["doc_ids"]
    id_base = base["id"]
    if len(ids) != len(set(ids)):
        errori.append(f"{id_base}: doc_id ripetuti")
    if not set(ids) <= set(docs_split):
        errori.append(f"{id_base}: documenti fuori dallo split {base['split']}")
    if any(docs_split[i]["split"] != base["split"] for i in ids if i in docs_split):
        errori.append(f"{id_base}: documento di altro split")
    regime = base["regime"]
    if regime == "tipica":
        if not TIPICA_MIN <= base["n_doc"] <= TIPICA_MAX:
            errori.append(f"{id_base}: {base['n_doc']} documenti, attesi 3-6")
        if base["max_per_tipo"] != 1:
            errori.append(f"{id_base}: piu' di un documento per tipo")
        famiglie = [docs_split[i]["famiglia"] for i in ids]
        if len(famiglie) != len(set(famiglie)):
            errori.append(f"{id_base}: emittenti non distinti")
    elif regime == "difficile":
        if not DIFF_MIN <= base["n_doc"] <= DIFF_MAX:
            errori.append(f"{id_base}: {base['n_doc']} documenti, attesi 4-10")
        if base["max_per_tipo"] < 2:
            errori.append(f"{id_base}: nessun tipo ripetuto")
        if ha_coppie and base["coppie_quasi_gemelle"] < 1:
            errori.append(f"{id_base}: nessuna coppia quasi gemella nonostante lo split ne abbia")
    elif regime == "grande":
        if set(ids) != set(docs_split):
            errori.append(f"{id_base}: non contiene tutti i documenti dello split")


def _stat(valori: list) -> dict:
    if not valori:
        return {"min": None, "mediana": None, "max": None}
    med = statistics.median(valori)
    if float(med).is_integer():
        med = int(med)
    return {"min": min(valori), "mediana": med, "max": max(valori)}


def _copertura(doc_ids: list[str], basi: list[dict]) -> dict[str, int]:
    c: Counter = Counter()
    for b in basi:
        c.update(b["doc_ids"])
    return {d: c.get(d, 0) for d in doc_ids}


def riepilogo_split(split: str, docs: list[dict], basi: list[dict], coppie: list, min_cov: int, n_tipica: int) -> dict:
    ids = [d["doc_id"] for d in docs]
    regimi = {}
    for regime in REGIMI:
        bs = [b for b in basi if b["regime"] == regime]
        regimi[regime] = {
            "basi": len(bs),
            "n_doc_per_base": _stat([b["n_doc"] for b in bs]),
            "max_docs_stesso_tipo_per_base": _stat([b["max_per_tipo"] for b in bs]),
            "basi_con_lingue_miste": sum(1 for b in bs if b["lingua_mista"]),
            "basi_con_coppia_quasi_gemella": sum(1 for b in bs if b["coppie_quasi_gemelle"] > 0),
        }

    copertura = {}
    for regime in REGIMI:
        bs = [b for b in basi if b["regime"] == regime]
        c = _copertura(ids, bs)
        copertura[regime] = {
            "per_documento": _stat(list(c.values())),
            "mai_coperti": sorted(k for k, v in c.items() if v == 0),
        }
    c_tip = _copertura(ids, [b for b in basi if b["regime"] == "tipica"])
    copertura["tipica"]["sotto_minimo"] = sorted(k for k, v in c_tip.items() if v < min_cov)
    c_all = _copertura(ids, basi)
    copertura["tutte_le_basi"] = {"per_documento": _stat(list(c_all.values())), "mai_coperti": sorted(k for k, v in c_all.items() if v == 0)}

    per_tipo = Counter(d["tipo"] for d in docs)
    fattibilita = []
    for tipo in sorted(per_tipo):
        k = per_tipo[tipo]
        limite = k * min_cov
        fattibilita.append({
            "tipo": tipo,
            "documenti": k,
            "limite_inferiore_basi_tipiche": limite,
            "n_tipica": n_tipica,
            "fattibile": limite <= n_tipica,
        })

    stati = Counter(s for _, _, s in coppie)
    return {
        "documenti_usabili": len(docs),
        "documenti_per_tipo": dict(sorted(per_tipo.items())),
        "documenti_per_lingua": dict(sorted(Counter(d["lingua"] for d in docs).items())),
        "coppie_quasi_gemelle": {
            "totale": len(coppie),
            "anni_diversi": stati.get("anni_diversi", 0),
            "stesso_anno": stati.get("stesso_anno", 0),
            "anno_ignoto": stati.get("anno_ignoto", 0),
        },
        "basi": regimi,
        "copertura": copertura,
        "fattibilita_copertura_tipica": fattibilita,
    }


def _stampa_base(base: dict, docs_by_id: dict[str, dict]) -> None:
    print(f"  {base['id']}  ({base['n_doc']} doc, tipi={base['tipi']}, lingue={base['lingue']})")
    for i in base["doc_ids"]:
        d = docs_by_id[i]
        print(f"      {i}  {d['tipo']:<28} {d['lingua']}  {d['emittente']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Costruisce le basi documentali del dataset synth-v2.")
    p.add_argument("--seme", type=int, default=0)
    p.add_argument("--n-tipica", default="train=300,dev=40,test=40", help="basi tipiche per split")
    p.add_argument("--n-difficile", default="train=150,dev=25,test=25", help="basi difficili per split")
    p.add_argument("--min-copertura", type=int, default=3)
    p.add_argument("--out-dir", default="data/synth-v2")
    args = p.parse_args(argv)

    if args.min_copertura < 0:
        _errore("--min-copertura non puo' essere negativo")
        return 1
    n_tipica = _parse_mappa_split(args.n_tipica, DEFAULT_N_TIPICA, "--n-tipica")
    n_difficile = _parse_mappa_split(args.n_difficile, DEFAULT_N_DIFFICILE, "--n-difficile")

    righe, usabili, scarti = carica_documenti(ROOT)
    errori, avvisi = controlla_gruppi(righe, usabili)
    if errori:
        for e in errori:
            _errore(e)
        return 1
    for a in avvisi:
        print(f"AVVISO: {a}")

    print(f"Documenti usabili (principale, con text.txt, non esclusi): {len(usabili)}")
    print(f"Scarti: {scarti}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    basi_tutte: list[dict] = []
    riepilogo: dict = {}
    docs_per_split: dict[str, dict] = {}
    errori_verifica: list[str] = []
    for split in SPLIT_REALI:
        docs = [d for d in usabili if d["split"] == split]
        docs_by_id = {d["doc_id"]: d for d in docs}
        docs_per_split[split] = docs_by_id
        coppie = coppie_quasi_gemelle(docs)
        ha_coppie = bool(coppie)

        rng_t = random.Random(f"{args.seme}|{split}|tipica")
        rng_d = random.Random(f"{args.seme}|{split}|difficile")
        tip, riparazioni = costruisci_tipiche(docs, n_tipica[split], args.min_copertura, rng_t)
        dif = costruisci_difficili(docs, coppie, n_difficile[split], rng_d)
        gra = [sorted(docs, key=lambda d: d["doc_id"])]

        basi_split: list[dict] = []
        for regime, lista in (("tipica", tip), ("difficile", dif), ("grande", gra)):
            for i, gruppo_docs in enumerate(lista):
                ids_base = {d["doc_id"] for d in gruppo_docs}
                n_coppie = sum(1 for a, b, _ in coppie if a["doc_id"] in ids_base and b["doc_id"] in ids_base)
                b = _base(f"{split}-{regime}-{i:04d}", regime, split, gruppo_docs, n_coppie)
                _verifica_base(b, docs_by_id, ha_coppie, errori_verifica)
                basi_split.append(b)
        basi_tutte.extend(basi_split)

        riepilogo[split] = riepilogo_split(split, docs, basi_split, coppie, args.min_copertura, n_tipica[split])
        riepilogo[split]["parametri"] = {
            "n_tipica": n_tipica[split],
            "n_difficile": n_difficile[split],
            "n_grande": 1,
            "riparazioni_copertura_tipica": riparazioni,
        }

    if errori_verifica:
        for e in errori_verifica:
            _errore(e)
        return 1

    basi_json = {
        "versione": VERSIONE,
        "seme": args.seme,
        "avvertenza": AVVERTENZA,
        "parametri": {"min_copertura": args.min_copertura, "n_tipica": n_tipica, "n_difficile": n_difficile},
        "per_split": {split: [b for b in basi_tutte if b["split"] == split] for split in SPLIT_REALI},
    }
    riepilogo_json = {
        "versione": VERSIONE,
        "seme": args.seme,
        "avvertenza": AVVERTENZA,
        "scarti_documenti": scarti,
        "gruppi_controllo": {"errori": errori, "avvisi": avvisi},
        "per_split": riepilogo,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "basi.json").write_text(json.dumps(basi_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "basi.riepilogo.json").write_text(
        json.dumps(riepilogo_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print()
    print(f"Scritto: {out_dir / 'basi.json'}")
    print(f"Scritto: {out_dir / 'basi.riepilogo.json'}")
    print()
    for split in SPLIT_REALI:
        r = riepilogo[split]
        print(f"== {split}: {r['documenti_usabili']} documenti usabili")
        print(f"   tipi: {r['documenti_per_tipo']}")
        print(f"   lingue: {r['documenti_per_lingua']}")
        for regime in REGIMI:
            print(f"   basi {regime}: {r['basi'][regime]['basi']}")
        cop = r["copertura"]["tipica"]["per_documento"]
        print(f"   copertura tipica per documento: min {cop['min']} / mediana {cop['mediana']} / max {cop['max']}")
        print(f"   riparazioni copertura tipica: {r['parametri']['riparazioni_copertura_tipica']}")
        print(f"   sotto il minimo di copertura tipica: {len(r['copertura']['tipica']['sotto_minimo'])} {r['copertura']['tipica']['sotto_minimo']}")
        print(f"   mai coperti da tipica: {len(r['copertura']['tipica']['mai_coperti'])}; "
              f"da difficile: {len(r['copertura']['difficile']['mai_coperti'])}")
        cg = r["coppie_quasi_gemelle"]
        print(f"   coppie quasi gemelle: {cg['totale']} (anni diversi {cg['anni_diversi']}, "
              f"stesso anno {cg['stesso_anno']}, anno ignoto {cg['anno_ignoto']})")
        for f in r["fattibilita_copertura_tipica"]:
            if not f["fattibile"]:
                print(f"   INFATTIBILE copertura per tipo {f['tipo']}: {f['limite_inferiore_basi_tipiche']} > {f['n_tipica']}")
        print(f"   tipica con lingue miste: {r['basi']['tipica']['basi_con_lingue_miste']}/{r['basi']['tipica']['basi']}")
        print(f"   difficile con almeno una coppia gemella: {r['basi']['difficile']['basi_con_coppia_quasi_gemella']}/{r['basi']['difficile']['basi']}")
        print(f"   max docs stesso tipo per base difficile: {r['basi']['difficile']['max_docs_stesso_tipo_per_base']}")
        print()

    print("Esempi dev, basi tipiche (prime 5):")
    dev_docs = docs_per_split["dev"]
    for b in [b for b in basi_tutte if b["split"] == "dev" and b["regime"] == "tipica"][:5]:
        _stampa_base(b, dev_docs)
    print("Esempi dev, basi difficili (prime 3):")
    for b in [b for b in basi_tutte if b["split"] == "dev" and b["regime"] == "difficile"][:3]:
        _stampa_base(b, dev_docs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
