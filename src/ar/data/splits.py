"""Split per documento 80/10/10, stratificato e a gruppi.

Fase: M0-S2-T3.
Contratto: docs/02-formati-dati.md §Split per documento.

Il gruppo è l'unità di split: tutti i documenti di una stessa emittente (e quelli uniti
da un quasi-duplicato) finiscono nello stesso insieme. Senza questo, una relazione
annuale e la sua traduzione, o l'edizione dell'anno dopo, farebbero trapelare il dev nel
training. Il ruolo separa i documenti che entrano nello split da quelli che no:

- ``principale``: tipi difficili in lingua ``it``/``en``; si dividono in train/dev/test;
- ``controllo_facile``: contratti CUAD (testo lineare, modelli ripetuti); restano in
  ``train`` come distrattori e non entrano mai in dev, test né nella generazione sintetica;
- ``fuori_ambito``: altre lingue; ``split = escluso``.
"""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

LINGUE_IN_AMBITO = ("it", "en")
TIPO_CONTROLLO = "contratto"
RAPPORTI = {"train": 0.8, "dev": 0.1, "test": 0.1}
# un gruppo più grande di così va solo in train: dev e test devono avere molte emittenti, non due
# bilanci enormi (la varietà di emittenti è ciò che misura la generalità)
MAX_GRUPPO_EVAL = 3
COLONNE = (
    "doc_id",
    "split",
    "ruolo",
    "tipo",
    "lingua",
    "emittente",
    "gruppo",
    "pagine",
    "path",
)

_SUFFISSI = re.compile(
    r"\b(s\s*p\s*a|spa|group|gruppo|holding|holdings|plc|ag|sa|nv|inc|ltd|llc|corp|corporation|"
    r"company|the|co|se|srl|scpa|siiq|bank|banca)\b"
)
_ALIAS = {"bancobilbaovizcayaargentaria": "bbva", "bilbao": "bbva"}


def normalizza_emittente(nome: str | None) -> str:
    """Chiave stabile: ``Intesa Sanpaolo S.p.A.`` e ``intesa-sanpaolo`` coincidono."""
    t = unicodedata.normalize("NFKD", nome or "").encode("ascii", "ignore").decode().lower()
    t = t.replace(".", "").replace("&", " and ")
    t = _SUFFISSI.sub(" ", re.sub(r"[^a-z0-9 ]+", " ", t))
    chiave = re.sub(r"[^a-z0-9]+", "", t)
    return _ALIAS.get(chiave, chiave) or "sconosciuta"


def ruolo_documento(rec: dict) -> str:
    lingua = rec.get("lingua_rilevata") or rec.get("lingua")
    if lingua not in LINGUE_IN_AMBITO:
        return "fuori_ambito"
    return "controllo_facile" if rec.get("tipo") == TIPO_CONTROLLO else "principale"


def costruisci_gruppi(
    docs: list[dict], coppie: list[tuple[int, int, float]] | None = None
) -> dict[str, str]:
    """``doc_id`` → gruppo. Unisce per emittente (non per i contratti) e per quasi-duplicato."""
    padre = list(range(len(docs)))

    def trova(i: int) -> int:
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    def unisci(i: int, j: int) -> None:
        ri, rj = trova(i), trova(j)
        if ri != rj:
            padre[max(ri, rj)] = min(ri, rj)

    per_emittente: dict[str, int] = {}
    for i, d in enumerate(docs):
        if d.get("tipo") == TIPO_CONTROLLO:
            continue  # ogni contratto è la sua emittente: li lega solo il quasi-duplicato
        chiave = normalizza_emittente(d.get("emittente"))
        if chiave in per_emittente:
            unisci(i, per_emittente[chiave])
        else:
            per_emittente[chiave] = i
    for i, j, _ in coppie or []:
        unisci(i, j)

    nomi: dict[int, str] = {}
    for i in range(len(docs)):
        r = trova(i)
        if r not in nomi:
            base = docs[r]
            nomi[r] = (
                f"g-{normalizza_emittente(base.get('emittente'))}"
                if base.get("tipo") != TIPO_CONTROLLO
                else f"g-{base['doc_id']}"
            )
    return {d["doc_id"]: nomi[trova(i)] for i, d in enumerate(docs)}


def _ordine_stabile(chiave: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{chiave}".encode()).hexdigest()


def assegna_split(
    docs: list[dict],
    gruppi: dict[str, str],
    *,
    seed: int = 0,
    escludi: frozenset[str] = frozenset(),
    max_gruppo_eval: int = MAX_GRUPPO_EVAL,
    fissati: dict[str, str] | None = None,
    gruppi_fissi: dict[str, str] | None = None,
) -> dict[str, str]:
    """Assegna ``train/dev/test`` ai gruppi dei documenti principali, bilanciando per tipo e lingua.

    ``gruppi_fissi`` (gruppo → split) congela le assegnazioni già fatte quando si aggiungono
    documenti (vedi ``gruppi_congelati``): vincono su ``fissati`` e il resto si riequilibra attorno.

    ``fissati`` assegna a mano emittenti intere (chiave normalizzata → split), per tenere nel
    dev o nel test i documenti che l'utente ha indicato come esempio di difficoltà (Cerved, BBVA);
    contano prima del greedy, così il resto si riequilibra attorno a loro.

    Greedy deterministico: i gruppi più grandi per primi (quelli oltre ``max_gruppo_eval``
    documenti vanno in train); ognuno va nello split che ne ha più
    bisogno rispetto al bersaglio 80/10/10 dei suoi strati (tipo, lingua).
    """
    principali = [
        d for d in docs if ruolo_documento(d) == "principale" and d["doc_id"] not in escludi
    ]
    strato = lambda d: (d["tipo"], d.get("lingua_rilevata") or d.get("lingua"))  # noqa: E731
    totali: dict[tuple, int] = defaultdict(int)
    for d in principali:
        totali[strato(d)] += 1

    per_gruppo: dict[str, list[dict]] = defaultdict(list)
    for d in principali:
        per_gruppo[gruppi[d["doc_id"]]].append(d)

    correnti = {s: defaultdict(int) for s in RAPPORTI}
    esito: dict[str, str] = {}
    ordine = sorted(per_gruppo, key=lambda g: (-len(per_gruppo[g]), _ordine_stabile(g, seed)))
    pinned = {f"g-{normalizza_emittente(k)}": v for k, v in (fissati or {}).items()}
    pinned.update(gruppi_fissi or {})
    for g in [g for g in ordine if g in pinned]:
        for d in per_gruppo[g]:
            esito[d["doc_id"]] = pinned[g]
            correnti[pinned[g]][strato(d)] += 1
    for g in [g for g in ordine if g not in pinned]:
        conteggi: dict[tuple, int] = defaultdict(int)
        for d in per_gruppo[g]:
            conteggi[strato(d)] += 1
        miglior, punteggio = None, None
        for s, quota in RAPPORTI.items():
            if s != "train" and len(per_gruppo[g]) > max_gruppo_eval:
                continue
            p = 0.0
            for st, n in conteggi.items():
                bersaglio = quota * totali[st]
                p += n * (bersaglio - correnti[s][st]) / max(bersaglio, 1e-9)
            # a parità, il tie-break stabile evita che dev e test dipendano dall'ordine dei file
            chiave = (p, _ordine_stabile(g + s, seed))
            if punteggio is None or chiave > punteggio:
                miglior, punteggio = s, chiave
        for st, n in conteggi.items():
            correnti[miglior][st] += n
        for d in per_gruppo[g]:
            esito[d["doc_id"]] = miglior
    return esito


def write_splits(
    docs,
    out_csv,
    *,
    seed: int = 0,
    gruppi: dict[str, str] | None = None,
    duplicati: frozenset[str] = frozenset(),
    fissati: dict[str, str] | None = None,
    gruppi_fissi: dict[str, str] | None = None,
    esclusi: dict[str, str] | None = None,
) -> dict:
    """doc_id = SHA-256 dei byte del PDF (16 car.); split disgiunti, a gruppi e stabili.

    ``duplicati`` sono le copie (ruolo ``duplicato``, split ``escluso``): si tiene un solo
    esemplare per testo. Scrive ``out_csv`` (`doc_id,split,ruolo,...`) e restituisce un
    riepilogo per ruolo/split.
    """
    docs = list(docs)
    gruppi = gruppi or costruisci_gruppi(docs)
    esclusi = esclusi or {}
    split_principali = assegna_split(
        docs,
        gruppi,
        seed=seed,
        escludi=duplicati | frozenset(esclusi),
        fissati=fissati,
        gruppi_fissi=gruppi_fissi,
    )

    righe = []
    for d in docs:
        ruolo = (
            "duplicato"
            if d["doc_id"] in duplicati
            else esclusi.get(d["doc_id"]) or ruolo_documento(d)
        )
        split = {
            "principale": split_principali.get(d["doc_id"], "train"),
            "controllo_facile": "train",
        }.get(ruolo, "escluso")
        righe.append(
            {
                "doc_id": d["doc_id"],
                "split": split,
                "ruolo": ruolo,
                "tipo": d.get("tipo", ""),
                "lingua": d.get("lingua_rilevata") or d.get("lingua", ""),
                "emittente": d.get("emittente", ""),
                "gruppo": gruppi[d["doc_id"]],
                "pagine": d.get("pagine", ""),
                "path": d.get("path", ""),
            }
        )
    righe.sort(key=lambda r: r["doc_id"])

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLONNE)
        w.writeheader()
        w.writerows(righe)

    riepilogo: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in righe:
        riepilogo[r["ruolo"]][r["split"]] += 1
    return {k: dict(v) for k, v in riepilogo.items()}


def leggi_splits(csv_path) -> dict[str, dict]:
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def verifica_disgiunti(csv_path) -> list[str]:
    """Problemi di split: un gruppo in più insiemi, o un controllo/escluso in dev/test."""
    righe = leggi_splits(csv_path).values()
    problemi: list[str] = []
    per_gruppo: dict[str, set] = defaultdict(set)
    for r in righe:
        if r["ruolo"] == "principale" and r["split"] != "escluso":
            per_gruppo[r["gruppo"]].add(r["split"])
        elif r["split"] in ("dev", "test"):
            problemi.append(f"{r['doc_id']}: ruolo {r['ruolo']} in {r['split']}")
    problemi += [
        f"gruppo {g} in più split: {sorted(s)}" for g, s in per_gruppo.items() if len(s) > 1
    ]
    return problemi


def gruppi_congelati(
    docs: list[dict],
    coppie: list[tuple[int, int, float]],
    vecchi: dict[str, dict],
    duplicati: frozenset[str] = frozenset(),
    *,
    max_gruppo_eval: int = MAX_GRUPPO_EVAL,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Gruppi e vincoli per aggiungere documenti senza spostare quelli già assegnati.

    ``vecchi`` è il ``documents.csv`` precedente (``leggi_splits``). Ritorna
    ``(gruppi, gruppi_fissi, esclusi)``:

    - ``gruppi_fissi``: gruppo → split dei gruppi che contengono già documenti principali assegnati
      (si identificano per appartenenza, non per nome: il nome di un gruppo unito per
      quasi-duplicato dipende dall'ordine dei documenti e cambia quando ne arrivano altri);
    - ``esclusi``: doc_id → ruolo per i documenti NUOVI che non si possono accettare: ``ponte``
      (unirebbe gruppi già assegnati a split diversi) e ``oltre_tetto`` (gruppo dev/test già pieno:
      un'emittente non deve occupare più di ``max_gruppo_eval`` documenti di valutazione).

    I documenti vecchi non cambiano mai ruolo né split.
    """
    esclusi: dict[str, str] = {}
    while True:
        fuori = set(esclusi)
        coppie_ok = [
            (i, j, s)
            for i, j, s in coppie
            if docs[i]["doc_id"] not in fuori and docs[j]["doc_id"] not in fuori
        ]
        gruppi = costruisci_gruppi(docs, coppie_ok)
        vecchi_split: dict[str, set[str]] = defaultdict(set)
        nuovi: dict[str, list[str]] = defaultdict(list)
        for d in docs:
            i = d["doc_id"]
            if ruolo_documento(d) != "principale" or i in duplicati or i in esclusi:
                continue
            v = vecchi.get(i)
            if v is None:
                nuovi[gruppi[i]].append(i)
            elif v["ruolo"] == "principale" and v["split"] in RAPPORTI:
                vecchi_split[gruppi[i]].add(v["split"])
        conflitti = [g for g, s in vecchi_split.items() if len(s) > 1]
        da_escludere = [i for g in conflitti for i in nuovi[g]]
        if not conflitti:
            break
        if not da_escludere:
            raise ValueError(
                f"gruppi già assegnati a split diversi senza documenti nuovi: {conflitti}"
            )
        esclusi.update({i: "ponte" for i in da_escludere})

    gruppi_fissi = {g: next(iter(s)) for g, s in vecchi_split.items()}
    n_vecchi: dict[str, int] = defaultdict(int)
    for i, v in vecchi.items():
        if v["ruolo"] == "principale" and v["split"] in RAPPORTI and i in gruppi:
            n_vecchi[gruppi[i]] += 1
    for g, split in gruppi_fissi.items():
        if split == "train":
            continue
        posti = max(0, max_gruppo_eval - n_vecchi[g])
        for i in sorted(nuovi[g])[posti:]:
            esclusi[i] = "oltre_tetto"
    return gruppi, gruppi_fissi, esclusi


def verifica_congelati(vecchi: dict[str, dict], nuovi: dict[str, dict]) -> list[str]:
    """Problemi se un documento già assegnato ha cambiato split o ruolo (non deve succedere)."""
    problemi = []
    for i, v in vecchi.items():
        n = nuovi.get(i)
        if n is None:
            problemi.append(f"{i}: sparito dal nuovo split")
        elif (n["split"], n["ruolo"]) != (v["split"], v["ruolo"]):
            problemi.append(f"{i}: {v['ruolo']}/{v['split']} -> {n['ruolo']}/{n['split']}")
    return problemi


def copie_da_escludere(
    docs: list[dict],
    copie: list[tuple[int, int, float]],
    vecchi: dict[str, dict] | None = None,
) -> frozenset[str]:
    """doc_id dei documenti da scartare perché copie di altri (Jaccard alto).

    Tiene sempre il documento già assegnato: se una copia nuova somiglia a un documento che sta già
    in dev, è la nuova a uscire, altrimenti il dev perderebbe la fonte delle sue domande. Tra due
    documenti nuovi esce il secondo per ``doc_id``. Le copie già escluse restano escluse.
    """
    vecchi = vecchi or {}
    fuori = {i for i, v in vecchi.items() if v["ruolo"] == "duplicato"}
    for i, j, _ in copie:
        a, b = docs[i]["doc_id"], docs[j]["doc_id"]
        if a in vecchi and b in vecchi:
            continue  # due documenti già assegnati non si toccano
        fuori.add(b if (a in vecchi or b not in vecchi) else a)
    return frozenset(fuori)
