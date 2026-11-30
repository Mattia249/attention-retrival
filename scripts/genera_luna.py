"""Domande sintetiche di TRAINING con Luna (agentflow ``pi``) al posto del server Strata locale.

Si cambia il backend, non la logica: prompt ``p3`` (``synth.messaggi_generazione``) piu' le correzioni ``p3l2``
(``ar.data.luna_filtri``: regole 8-13 del prompt, campi ``chiave``/``ambito`` per domanda controllati, filtri
letterali sui difetti dell'audit di ``pilota1``; senza le edizioni "mese anno" prese dal brano), contesto di
sezione (``synth.contesto_finestra``), indizi di ambito (``synth.rileva_ambito``), salto delle finestre di indice
(``synth.finestra_di_indice``), citazione letterale verificata sul ``text.txt`` (``synth.trova_citazione``),
intestazione di tabella (``synth.intestazione_di_tabella_p3``), filtri per domanda
(``synth.motivi_di_scarto_p3``) e doppioni sono quelli di ``synth.genera``. Cambia solo il giro: le
finestre diventano compiti ``agentflow`` (una chiamata per finestra, ``--domande-per-finestra`` domande per
chiamata), eseguiti da ``riparazione_run.esegui_compiti`` con tetti di ``budget.json``, cache, registro e
interruttore (messaggio di quota -> ``PAUSA.json``, ripresa solo manuale); le risposte tornano dalla cache
in una passata deterministica che riscrive i file di uscita (idempotente: una ripresa non paga due volte).

Documenti: ``split == train`` (default) o, con ``--split dev`` (test diagnostico, stessi prompt e filtri),
``split == dev``; in entrambi ``ruolo == principale`` di ``data/splits/documents.csv`` meno
``esclusi_estrazione.json`` (348 train: i 389 contratti ``controllo_facile`` non sono estratti). Disgiunzione
verificata a ogni avvio (M3-S9-T1) e su ogni record scritto: il train da dev e test; il dev da train e test
(non da ``DEV_V1``, che e' il dev stesso).

Cartella di lavoro: ``data/synth/<split>-p3-luna-<run>/`` (``train-`` o ``dev-``) con ``lavoro/`` (budget.json,
cache.jsonl, registro.jsonl, PAUSA.json), ``run.json`` (parametri bloccati, split compreso: una ripresa con
altri valori e' rifiutata), ``<split>-p3-luna-<run>.jsonl`` (domande), ``.tentativi.jsonl`` (una riga per
finestra: motivi di scarto e token), ``riepilogo.json``. Nessun ``run`` di una versione si riprende con
un'altra.

Sottocomandi
  esegui              finestre -> chiamate a Luna -> domande. ``--dry-run``: solo conteggi e stime, nessun file.
                      Codici: 0 tutto fatto, 3 fermo per scelta (tetti, STOP, PAUSA, interruttore), 4 finite le
                      chiamate ma alcune finestre senza risultato (rilanciare), 1 errore, 2 uso sbagliato.
  ricostruisci        riscrive le uscite dalla cache, senza chiamate.
  stima               domande tenute per finestra, token per domanda, estrapolazione a ``--target``.
  sovrapposizione     sovrapposizione lessicale domanda/finestra d'oro (come ``ar.eval.difficolta``) contro dev.
                      Solo train.
  campione-qualita    audit in cieco di Terra (griglia di ``revisione_gpt_secondo_passo``) su ``--n`` tenute
                      (``--sorgente controllate``: sulle sopravvissute di ``controllo-terra``).
  controllo-terra     OPZIONALE, spento di default: Terra rigiudica in cieco ogni tenuta e scarta con la regola
                      A|B (``--regola ABC`` aggiunge "non autonoma"); tetti propri, costo per domanda nel report.
  rigioca             rigioca offline i filtri letterali p3l2 sulle tenute di un run gia' auditato (nessuna chiamata).
                      Solo train.

Un run e' di UNA versione del prompt e di UNO split (``run.json``): ``pilota1`` e' ``p3`` e non si tocca; ``p3l2``
vuole un ``--run`` nuovo (``esegui`` e ``ricostruisci`` rifiutano quelli di un'altra versione).

Il pilota e il giro intero sono lo stesso comando: ``--piloto N`` (con ``--max-finestre``, default 300) li
limita; i tetti ``--max-chiamate`` / ``--max-token`` sono cumulativi sul registro del run e vanno alzati
per il giro intero. Niente commit, nessuna GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import luna_filtri as LF  # noqa: E402
from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_run as RR  # noqa: E402
from ar.data import synth  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTI = ROOT / "data" / "splits" / "documents.csv"
ESCLUSI = ROOT / "data" / "splits" / "esclusi_estrazione.json"
ESTRATTI = ROOT / "data" / "extracted"
OUT_ROOT = ROOT / "data" / "synth"
DEV_V1 = OUT_ROOT / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
DEV_DIFFICOLTA = OUT_ROOT / "dev-p2r1-2026-11-24" / "fase2" / "difficolta_bm25.jsonl"
SECONDO_PASSO = Path(__file__).resolve().parent / "revisione_gpt_secondo_passo.py"

PROMPT_VERSION = LF.VERSIONE  # "p3l2": p3 + regole 8-13 e filtri di luna_filtri; pilota1 resta "p3"
PROMPT_BASE = "p3"  # il prompt di synth su cui poggia p3l2
MODELLO = R.MODELLO_LUNA
THINKING = "low"
MODELLO_AUDIT = R.MODELLO_TERRA
THINKING_AUDIT = "medium"
PREFISSO_RUN = "train-p3-luna-"  # run di split train (default): cartella e nome dei file
PREFISSO_RUN_DEV = "dev-p3-luna-"  # --split dev: stessi file, in una cartella a parte
SPLIT_AMMESSI = ("train", "dev")
MAX_PARALLEL = 16  # 24 e 50 hanno dato "Rate limit exceeded"
TIMEOUT_S = 300
TOKEN_USCITA_PER_DOMANDA = 110  # ipotesi per la stima a secco (domanda + citazione)
PILOTA_FINESTRE = 300
TETTI_DEFAULT = {"chiamate": 400, "token": 3_000_000, "chiamate_ora": 1500}
# chiavi di run.json che cambiano il prompt o la selezione: una ripresa con altri valori e' rifiutata
CHIAVI_BLOCCATE = (
    "prompt_version",
    "domande_per_finestra",
    "token_finestra",
    "modello",
    "thinking",
    "split",
)
# run.json senza una chiave: i run anteriori a --split sono tutti di train (blocco1, blocco2, pilota1...)
VALORI_VECCHI_PREDEFINITI = {"split": "train"}
RIFERIMENTO_AUDIT_DEV = (
    "Audit cieco di sottoagenti Claude sul dev (docs/02-formati-dati.md): prima del secondo passo 8/134 "
    "gravi (6,0%), dopo il filtro 1/100 (1,0%). La 'gravita' di Sol e' severa sull'autonomia: non "
    "confrontare in assoluto con Terra."
)

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")


def _ora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def scrivi_json_atomico(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def scrivi_jsonl_atomico(path: Path, righe: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def leggi_jsonl(p: Path) -> list[dict]:
    return synth._leggi_jsonl(p)  # noqa: SLF001 (stesso lettore tollerante di synth.genera)


# ------------------------------------------------------------------------------------- documenti


def verifica_disgiunzione(
    train: set[str],
    valutazione: set[str],
    gruppi_train=(),
    gruppi_valutazione=(),
    nome_a: str = "training",
    nome_b: str = "dev/test",
) -> None:
    """M3-S9-T1: i documenti di ``nome_a`` non possono comparire in ``nome_b`` (ne' il loro gruppo).

    Default: training contro dev/test (messaggio invariato); con ``--split dev``: dev contro train/test."""
    comuni = sorted(train & valutazione)
    if comuni:
        raise ValueError(
            f"documenti di {nome_a} presenti in {nome_b}: {comuni[:5]} ({len(comuni)})"
        )
    gcomuni = sorted(set(gruppi_train) & set(gruppi_valutazione))
    if gcomuni:
        raise ValueError(f"gruppi di {nome_a} presenti in {nome_b}: {gcomuni[:5]} ({len(gcomuni)})")


def insiemi_documenti(split: str = "train") -> tuple[list[dict], set[str]]:
    """Righe ``split``/``principale`` non escluse dall'estrazione, e gli id da cui devono essere disgiunte.

    ``train``: gli id di dev, test e dev congelato (``DEV_V1``). ``dev``: gli id di train e test (tutte le righe
    di quei due split, anche i contratti non estratti). ``DEV_V1`` non si confronta: e' il dev stesso.
    """
    if split not in SPLIT_AMMESSI:
        raise ValueError(f"split {split!r} non ammesso: {SPLIT_AMMESSI}")
    esclusi = (
        set(json.loads(ESCLUSI.read_text("utf-8")).get("esclusi", {}))
        if ESCLUSI.is_file()
        else set()
    )
    with DOCUMENTI.open(encoding="utf-8", newline="") as f:
        righe = list(csv.DictReader(f))
    if split == "dev":
        dev = [
            r
            for r in righe
            if r["split"] == "dev" and r["ruolo"] == "principale" and r["doc_id"] not in esclusi
        ]
        altri = {r["doc_id"] for r in righe if r["split"] in ("train", "test")}
        verifica_disgiunzione(
            {r["doc_id"] for r in dev},
            altri,
            {r["gruppo"] for r in dev},
            {r["gruppo"] for r in righe if r["split"] in ("train", "test")},
            nome_a="dev",
            nome_b="train/test",
        )
        return dev, altri
    train = [
        r
        for r in righe
        if r["split"] == "train" and r["ruolo"] == "principale" and r["doc_id"] not in esclusi
    ]
    valutazione = {r["doc_id"] for r in righe if r["split"] in ("dev", "test")}
    valutazione |= {r["doc_id"] for r in leggi_jsonl(DEV_V1)}
    gruppi_v = {r["gruppo"] for r in righe if r["split"] in ("dev", "test")}
    verifica_disgiunzione(
        {r["doc_id"] for r in train},
        valutazione,
        {r["gruppo"] for r in train},
        gruppi_v,
    )
    return train, valutazione


def carica_train(split: str = "train") -> list[synth.DocumentoSintesi]:
    """I documenti dello ``split`` (train o dev) con testo e metadati; le tabelle si caricano a parte (``completa_tabelle``)."""
    manifest: dict[str, dict] = {}
    if MANIFEST.is_file():
        for r in leggi_jsonl(MANIFEST):
            manifest.setdefault(r["doc_id"], r)
    righe, _ = insiemi_documenti(split)
    docs = []
    for r in sorted(righe, key=lambda x: x["doc_id"]):
        cart = ESTRATTI / r["doc_id"]
        if not (cart / "text.txt").is_file():
            raise FileNotFoundError(f"testo estratto mancante per {r['doc_id']}: {cart}")
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.DocumentoSintesi(
                doc_id=r["doc_id"],
                testo=(cart / "text.txt").read_text("utf-8"),
                meta={
                    "emittente": m.get("emittente") or r.get("emittente"),
                    "titolo": m.get("titolo"),
                    "anno": m.get("anno"),
                    "tipo": m.get("tipo") or r.get("tipo"),
                },
                lingua=r["lingua"],
                split=split,
                cartella=cart,
            )
        )
    return docs


def completa_tabelle(d: synth.DocumentoSintesi) -> None:
    if d.cartella is not None and not d.righe_tabella:
        d.righe_tabella = synth.righe_di_tabella(d.cartella)
        d.intestazioni = synth.intestazioni_di_tabella(d.cartella)


def libera(d: synth.DocumentoSintesi) -> None:
    d.righe_tabella, d.intestazioni, d._ctx = [], {}, None  # noqa: SLF001


def tipo_di(d: synth.DocumentoSintesi) -> str:
    return str(d.meta.get("tipo") or "?")


def stratifica(
    docs: list[synth.DocumentoSintesi], n: int, seme: int
) -> list[synth.DocumentoSintesi]:
    """``n`` documenti stratificati per (lingua, tipo): quote proporzionali (resti piu' grandi), almeno uno
    per strato se ``n`` basta, scelta casuale con seme fisso dentro lo strato."""
    if n >= len(docs):
        return list(docs)
    strati: dict[tuple[str, str], list[synth.DocumentoSintesi]] = defaultdict(list)
    for d in sorted(docs, key=lambda x: x.doc_id):
        strati[(d.lingua, tipo_di(d))].append(d)
    chiavi = sorted(strati)
    tot = len(docs)
    quote = {k: n * len(strati[k]) // tot for k in chiavi}
    resti = sorted(chiavi, key=lambda k: (-(n * len(strati[k]) % tot), k))
    for k in resti[: n - sum(quote.values())]:
        quote[k] += 1
    if n >= len(chiavi):
        for k in chiavi:
            if quote[k] == 0:
                grande = max(chiavi, key=lambda x: (quote[x], x))
                quote[grande] -= 1
                quote[k] = 1
    rng = random.Random(seme)
    scelti: list[synth.DocumentoSintesi] = []
    for k in chiavi:
        scelti += rng.sample(strati[k], min(quote[k], len(strati[k])))
    return sorted(scelti, key=lambda x: x.doc_id)


# -------------------------------------------------------------------------------- finestre e compiti


class Voce:
    """Una finestra pianificata: documento, finestra, prompt e contesto (vuoti per le finestre d'indice)."""

    __slots__ = ("contesto", "d", "fin", "indice", "prompt")

    def __init__(self, d, fin, indice, prompt, contesto):
        self.d, self.fin, self.indice, self.prompt, self.contesto = d, fin, indice, prompt, contesto

    @property
    def tid(self) -> str:
        # un solo '_' (prima di G): ``raggruppa`` tiene ogni finestra come un item a se' e l'id e'
        # ammesso da agentflow ([A-Za-z0-9_-])
        return f"{self.d.doc_id}-{self.fin.start}-{self.fin.end}_G"


def prompt_finestra(d: synth.DocumentoSintesi, fin: synth.Finestra, n: int, contesto: list[str]):
    """Il prompt p3l2 come un solo testo (sistema + utente): la cache lo chiave per intero.

    E' il prompt p3 di ``synth.genera`` con due differenze: le regole 8-13 di ``luna_filtri`` (la citazione contiene
    la risposta, chiave e ambito per domanda) al posto della sola regola 8, e gli indizi di ambito senza le
    edizioni "mese anno" prese dal brano (Luna le scriveva nella domanda come se fossero quelle del documento)."""
    brano = d.testo[fin.start : fin.end]
    msg = synth.messaggi_generazione(
        d.meta,
        brano,
        d.lingua,
        n,
        versione=PROMPT_BASE,
        contesto=contesto,
        ambito=LF.ambito_senza_edizioni(synth.rileva_ambito([*contesto, brano])),
    )
    sistema = LF.istruzioni_p3l2(d.lingua, msg[0]["content"])
    return "\n\n".join([sistema, msg[1]["content"]])


def _finestre_da_fare(docs, token_finestra, per_documento, seme, escludi):
    """Come ``synth.pianifica_finestre``; con ``escludi`` (id di finestra gia' fatte in altri run) sceglie, dentro
    ogni documento, ``per_documento`` finestre sparse fra quelle NON escluse."""
    if not escludi:
        return synth.pianifica_finestre(
            docs, token_finestra=token_finestra, per_documento=per_documento, seed=seme
        )
    tutte = synth.pianifica_finestre(docs, token_finestra=token_finestra, per_documento=10**9, seed=seme)
    per_doc: dict[str, list] = {}
    for d, f in tutte:
        if f.wid not in escludi:
            per_doc.setdefault(d.doc_id, []).append((d, f))
    out = []
    for lista in per_doc.values():
        lista.sort(key=lambda x: x[1].start)
        if len(lista) > per_documento:
            passo = len(lista) / per_documento
            lista = [lista[int(i * passo)] for i in range(per_documento)]
        out.extend(lista)
    return out


def finestre_escluse(a: argparse.Namespace) -> frozenset[str]:
    """Id delle finestre gia' provate nei run indicati con --escludi-run."""
    ids: set[str] = set()
    for nome in getattr(a, "escludi_run", None) or []:
        pre = prefisso_run(a)
        p = Path(a.out_root) / f"{pre}{nome}" / f"{pre}{nome}.tentativi.jsonl"
        ids |= {r["wid"] for r in leggi_jsonl(p) if r.get("wid")}
    return frozenset(ids)


def pianifica(
    docs: list[synth.DocumentoSintesi],
    *,
    token_finestra: int,
    per_documento: int,
    seme: int,
    domande_per_finestra: int,
    max_finestre: int | None,
    escludi: frozenset[str] = frozenset(),
) -> list[Voce]:
    """Le finestre da processare, ordinate per documento: stesse finestre di ``synth.genera`` (round-robin tra
    documenti, sparse dentro il documento), salto di quelle d'indice, tetto ``max_finestre`` sulle finestre
    che costano una chiamata."""
    piano: list[tuple[synth.DocumentoSintesi, synth.Finestra, bool]] = []
    chiamate = 0
    for d, fin in _finestre_da_fare(docs, token_finestra, per_documento, seme, escludi):
        if max_finestre is not None and chiamate >= max_finestre:
            break
        indice = synth.finestra_di_indice(d.testo[fin.start : fin.end])
        piano.append((d, fin, indice))
        chiamate += 0 if indice else 1
    ordine = {d.doc_id: i for i, d in enumerate(docs)}
    piano.sort(key=lambda x: (ordine[x[0].doc_id], x[1].start))
    voci: list[Voce] = []
    for _doc_id, gruppo in itertools.groupby(piano, key=lambda x: x[0].doc_id):
        gruppo = list(gruppo)
        for d, fin, indice in gruppo:
            if indice:
                voci.append(Voce(d, fin, True, "", []))
                continue
            contesto = synth.contesto_finestra(d, fin)
            voci.append(
                Voce(
                    d, fin, False, prompt_finestra(d, fin, domande_per_finestra, contesto), contesto
                )
            )
        libera(gruppo[0][0])  # il contesto (parquet) si rilegge solo se serve
    return voci


def compiti_di(voci: list[Voce]) -> list[dict]:
    return [
        {
            "id": v.tid,
            "prompt": v.prompt,
            "model": MODELLO,
            "thinking": THINKING,
            "tools": ["none"],
            "timeout": TIMEOUT_S,
            "retries": 0,
        }
        for v in voci
        if not v.indice
    ]


def risposta_valida(output: str) -> bool:
    obj = synth.estrai_json(output)
    return bool(obj) and bool(synth.coppie_dalla_risposta(obj))


def valida(_tid: str, output: str) -> bool:
    return risposta_valida(output)


@contextlib.contextmanager
def quota_con_json(valido: Callable[[str], bool] = risposta_valida) -> Iterator[None]:
    """``e_quota`` del driver cerca ``429`` e simili in OGNI uscita: una citazione che contiene "429" (un
    numero di bilancio) farebbe scattare l'interruttore e non finirebbe in cache. Un'uscita che e' una risposta
    JSON di domande non e' un messaggio di quota; tutto il resto resta com'era."""
    originale = RR.e_quota

    def e_quota(testo):
        if testo and valido(testo.strip()):
            return False
        return originale(testo)

    RR.e_quota = e_quota
    try:
        yield
    finally:
        RR.e_quota = originale


# ------------------------------------------------------------------------------ una finestra -> domande


def elabora_finestra(
    d: synth.DocumentoSintesi,
    fin: synth.Finestra,
    grezzo: str,
    *,
    nome_run: str,
    modello: str,
    contesto: list[str],
    visti: set[str],
) -> tuple[list[dict], dict]:
    """Il corpo di ``synth.genera`` (p3) su una risposta gia' ricevuta: stessi filtri, stessa citazione
    letterale, stesso ``qid``. Differenze volute: ``temperature`` e' ``None`` (Luna non la espone) e il
    modello e' quello vero. Ritorna (domande accettate, riga del log della finestra)."""
    brano = d.testo[fin.start : fin.end]
    obj = synth.estrai_json(grezzo)
    riga = {
        "wid": fin.wid,
        "doc_id": d.doc_id,
        "pagine": list(fin.pagine),
        "versione": PROMPT_VERSION,
        "grezzo": grezzo[:8000],
        "proposte": 0,
        "accettate": 0,
        "scarti": [],
        "motivi": {},
    }
    if obj is None:
        riga["scarti"].append("json_non_valido")
    accettate: list[dict] = []
    coppie = synth.coppie_dalla_risposta(obj or {})
    campi = LF.campi_di_autocontrollo(obj)  # stesso ordine e stesso filtro di ``coppie``
    assert len(campi) == len(coppie)
    for (domanda, citazione), auto in zip(coppie, campi, strict=True):
        riga["proposte"] += 1
        span = synth.trova_citazione(d.testo, fin, citazione)
        motivi = [] if span else ["citazione_non_trovata"]
        tipo, testa = "puntuale", None
        if span:
            tipo = synth.tipo_della_risposta(span, d.righe_tabella)
            if tipo == "tabella":
                testa = (
                    synth.intestazione_di_tabella_p3(d, span)
                    if d.contesto() is not None
                    else synth.intestazione_della_risposta(span, d.intestazioni)
                )
        motivi += synth.motivi_di_scarto_p3(
            domanda,
            citazione,
            d.lingua,
            brano=brano,
            contesto=contesto,
            meta=d.meta,
            tipo=tipo,
            header_text=d.testo[testa[0] : testa[1]] if testa else None,
        )
        if span:  # i filtri p3l2 guardano il testo letterale citato, non quello scritto da Luna
            testo_citato = d.testo[span[0] : span[1]]
            intest = d.testo[testa[0] : testa[1]] if testa else None
            motivi += LF.motivi_deterministici(
                domanda,
                testo_citato,
                tipo=tipo,
                header_text=intest,
                meta=d.meta,
                contesto=contesto,
                brano=brano,
            )
            motivi += LF.motivi_autocontrollo(domanda, testo_citato, auto, intest)
        if synth._chiave(domanda).lower() in visti:  # noqa: SLF001
            motivi.append("duplicata")
        if motivi:
            riga["scarti"].append(
                {
                    "domanda": domanda[:300],
                    "citazione": citazione[:300],
                    "chiave": (auto or {}).get("chiave"),
                    "ambito": (auto or {}).get("ambito"),
                    "motivi": motivi,
                }
            )
            continue
        qid = (
            "sy-"
            + hashlib.sha1(f"{nome_run}:{d.doc_id}:{span}:{domanda}".encode()).hexdigest()[:10]
        )
        accettate.append(
            {
                "qid": qid,
                "doc_id": d.doc_id,
                "type": tipo,
                "question": domanda,
                "answer_char_spans": [list(span)] + ([list(testa)] if testa else []),
                "answer_text": d.testo[span[0] : span[1]],
                "header_text": d.testo[testa[0] : testa[1]] if testa else None,
                "hop2": None,
                "lingua": d.lingua,
                "generator": {
                    "model": modello,
                    "prompt_version": PROMPT_VERSION,
                    "temperature": None,
                    "context_lines": contesto,
                    "autocontrollo": auto,
                },
                "finestra": [fin.start, fin.end],
                "pagine": list(fin.pagine),
                "teacher_filter": None,
                "split": d.split,
            }
        )
        visti.add(synth._chiave(domanda).lower())  # noqa: SLF001
        riga["accettate"] += 1
    conta = Counter(m for s in riga["scarti"] if isinstance(s, dict) for m in s["motivi"])
    if obj is None:
        conta["json_non_valido"] += 1
    riga["motivi"] = dict(conta)
    return accettate, riga


def riga_registro_per_id(lavoro: Path) -> dict[str, dict]:
    """Ultima riga ``ok`` del registro per id di compito (token reali della chiamata)."""
    out: dict[str, dict] = {}
    for r in RR.Registro(lavoro / "registro.jsonl").righe():
        if r.get("stato") == "ok":
            out[r["id"]] = r
    return out


def ricostruisci(
    voci: list[Voce], lavoro: Path, nome_run: str, train_ids: set[str]
) -> tuple[list[dict], list[dict], dict]:
    """Rilegge dalla cache le risposte delle finestre pianificate e rifa le domande, documento per documento."""
    cache = RR.Cache(lavoro / "cache.jsonl")
    reg = riga_registro_per_id(lavoro)
    domande: list[dict] = []
    log: list[dict] = []
    visti: set[str] = set()
    mancanti = 0
    per_doc: dict[str, list[Voce]] = defaultdict(list)
    for v in voci:
        per_doc[v.d.doc_id].append(v)
    for _doc, gruppo in per_doc.items():
        d = gruppo[0].d
        completa_tabelle(d)
        for v in gruppo:
            if v.indice:
                log.append(
                    {
                        "wid": v.fin.wid,
                        "doc_id": d.doc_id,
                        "pagine": list(v.fin.pagine),
                        "versione": PROMPT_VERSION,
                        "proposte": 0,
                        "accettate": 0,
                        "scarti": ["finestra_di_indice"],
                        "motivi": {"finestra_di_indice": 1},
                        "token": None,
                    }
                )
                continue
            grezzo = cache.get(RR.chiave_cache(MODELLO, THINKING, v.prompt))
            if grezzo is None:
                mancanti += 1
                continue
            acc, riga = elabora_finestra(
                d,
                v.fin,
                grezzo,
                nome_run=nome_run,
                modello=MODELLO,
                contesto=v.contesto,
                visti=visti,
            )
            r = reg.get(v.tid)
            riga.update(
                {
                    "token": r.get("token") if r else None,
                    "token_in": r.get("in") if r else None,
                    "token_out": r.get("out") if r else None,
                    "token_ragionamento": r.get("ragionamento") if r else None,
                    "secondi": r.get("dur") if r else None,
                    "prompt_car": len(v.prompt),
                }
            )
            for q in acc:
                if q["doc_id"] not in train_ids:
                    raise AssertionError(f"record fuori dal training: {q['qid']} {q['doc_id']}")
            domande += acc
            log.append(riga)
        libera(d)
    motivi: Counter = Counter()
    for r in log:
        motivi.update(r["motivi"])
    stat = {
        "finestre_pianificate": len(voci),
        "finestre_indice": sum(1 for v in voci if v.indice),
        "finestre_con_risultato": sum(1 for r in log if r["scarti"] != ["finestra_di_indice"]),
        "finestre_mancanti": mancanti,
        "json_non_valido": sum(1 for r in log if "json_non_valido" in r["motivi"]),
        "proposte": sum(r["proposte"] for r in log),
        "accettate": len(domande),
        "motivi_di_scarto": dict(motivi.most_common()),
        "tipi": dict(Counter(q["type"] for q in domande)),
        "lingue": dict(Counter(q["lingua"] for q in domande)),
        "documenti_con_domande": len({q["doc_id"] for q in domande}),
    }
    return domande, log, stat


# -------------------------------------------------------------------------------------- cartella e run


def split_di(a: argparse.Namespace) -> str:
    """Lo split del comando; ``train`` se il namespace non lo porta (comandi e test anteriori a ``--split``)."""
    return getattr(a, "split", "train")


def prefisso_run(a: argparse.Namespace) -> str:
    """``train-p3-luna-`` (default) o ``dev-p3-luna-`` con ``--split dev``: cartella e nome dei file del run."""
    return PREFISSO_RUN_DEV if split_di(a) == "dev" else PREFISSO_RUN


def cartella_run(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{prefisso_run(a)}{a.run}"


def nome_run(a: argparse.Namespace) -> str:
    return f"{prefisso_run(a)}{a.run}"


def parametri_bloccati(a: argparse.Namespace) -> dict:
    return {
        "prompt_version": PROMPT_VERSION,
        "domande_per_finestra": a.domande_per_finestra,
        "token_finestra": a.token_finestra,
        "modello": MODELLO,
        "thinking": THINKING,
        "split": split_di(a),
    }


def diversi_bloccati(vecchi: dict, nuovi: dict) -> dict:
    """Le chiavi bloccate che cambiano: {chiave: (valore nel run.json, valore nuovo)}."""

    def _vecchio(k: str):
        return vecchi.get(k, VALORI_VECCHI_PREDEFINITI.get(k))

    return {k: (_vecchio(k), nuovi[k]) for k in CHIAVI_BLOCCATE if _vecchio(k) != nuovi[k]}


def controlla_lock(cart: Path, a: argparse.Namespace) -> None:
    """``run.json`` fissa versione del prompt, domande per finestra, finestra, modello e split del run."""
    p = cart / "run.json"
    nuovi = parametri_bloccati(a)
    if p.is_file():
        vecchi = json.loads(p.read_text("utf-8"))
        diversi = diversi_bloccati(vecchi, nuovi)
        if diversi:
            raise ValueError(
                f"il run {a.run!r} e' bloccato su altri parametri {diversi}: usa un --run nuovo"
            )
        vecchie_sel = {
            k: vecchi.get(k) for k in ("seme", "piloto", "max_finestre", "finestre_per_documento")
        }
        nuove_sel = {k: getattr(a, k) for k in vecchie_sel}
        if vecchie_sel != nuove_sel:
            print(
                f"ATTENZIONE: selezione diversa dall'ultimo avvio {vecchie_sel} -> {nuove_sel}",
                flush=True,
            )
        for r in leggi_jsonl(cart / f"{nome_run(a)}.jsonl")[:50]:
            if r.get("generator", {}).get("prompt_version") != PROMPT_VERSION:
                raise ValueError(f"il run {a.run!r} ha gia' righe di un'altra versione del prompt")
    else:
        vecchi = {"creato": _ora()}
    info = {
        **vecchi,
        **nuovi,
        "seme": a.seme,
        "piloto": a.piloto,
        "max_finestre": a.max_finestre,
        "finestre_per_documento": a.finestre_per_documento,
        "ultimo_avvio": _ora(),
    }
    scrivi_json_atomico(p, info)


def tetti_del_run(lavoro: Path, a: argparse.Namespace) -> RR.Tetti:
    """Tetti del run: i valori espliciti della riga di comando, altrimenti quelli gia' scritti, altrimenti default."""
    p = lavoro / "budget.json"
    t = RR.Tetti.da_file(p) if p.is_file() else RR.Tetti(chiamate_sol=0, **TETTI_DEFAULT)
    if a.max_chiamate is not None:
        t.chiamate = a.max_chiamate
    if a.max_token is not None:
        t.token = a.max_token
    if a.max_chiamate_ora is not None:
        t.chiamate_ora = a.max_chiamate_ora
    t.chiamate_sol = 0  # solo Luna (e Terra nell'audit): nessuna chiamata Sol
    lavoro.mkdir(parents=True, exist_ok=True)
    t.salva(p)
    return t


def seleziona(
    a: argparse.Namespace, docs: list[synth.DocumentoSintesi]
) -> tuple[list, int | None, int]:
    """(documenti scelti, tetto finestre, finestre per documento)."""
    max_fin = a.max_finestre
    scelti = docs
    if a.piloto:
        scelti = stratifica(docs, a.piloto, a.seme)
        max_fin = max_fin or PILOTA_FINESTRE
    per_doc = a.finestre_per_documento
    if not per_doc:
        per_doc = math.ceil(1.3 * max_fin / max(len(scelti), 1)) + 1 if a.piloto else 10**9
    return scelti, max_fin, per_doc


def stima_a_secco(voci: list[Voce], a: argparse.Namespace, tetti: RR.Tetti | None) -> dict:
    chiamate = [v for v in voci if not v.indice]
    tin = sum(int(len(v.prompt) / 3.5) for v in chiamate)
    tout = len(chiamate) * a.domande_per_finestra * TOKEN_USCITA_PER_DOMANDA
    stima_driver = sum(RR.stima_token(v.prompt, MODELLO) for v in chiamate)
    return {
        "finestre": len(voci),
        "finestre_indice_saltate": len(voci) - len(chiamate),
        "chiamate": len(chiamate),
        "token_ingresso_stimati": tin,
        "token_uscita_ipotizzati": tout,
        "token_stima_driver": stima_driver,
        "proposte_massime": len(chiamate) * a.domande_per_finestra,
        "documenti": len({v.d.doc_id for v in voci}),
        "tetti": None if tetti is None else vars(tetti),
        "rientra_nei_tetti": None
        if tetti is None
        else (len(chiamate) <= tetti.chiamate and tin + tout <= tetti.token),
    }


def cmd_esegui(a: argparse.Namespace, esecutore: Callable | None = None) -> int:
    docs = carica_train(split_di(a))
    train_ids = {d.doc_id for d in docs}
    scelti, max_fin, per_doc = seleziona(a, docs)
    voci = pianifica(
        scelti,
        token_finestra=a.token_finestra,
        per_documento=per_doc,
        seme=a.seme,
        domande_per_finestra=a.domande_per_finestra,
        max_finestre=max_fin,
        escludi=finestre_escluse(a),
    )
    cart = cartella_run(a)
    lavoro = cart / "lavoro"
    tetti = None
    if a.dry_run:
        if (lavoro / "budget.json").is_file():
            tetti = RR.Tetti.da_file(lavoro / "budget.json")
        else:
            tetti = RR.Tetti(chiamate_sol=0, **TETTI_DEFAULT)
            for k, v in (
                ("chiamate", a.max_chiamate),
                ("token", a.max_token),
                ("chiamate_ora", a.max_chiamate_ora),
            ):
                if v is not None:
                    setattr(tetti, k, v)
        # tutte le finestre dei documenti di training: il soffitto del giro intero
        n_fin = {
            d.doc_id: len(
                synth.finestre_documento(d.doc_id, d.testo, token_finestra=a.token_finestra)
            )
            for d in docs
        }
        stampa_a_secco(a, docs, scelti, n_fin, voci, tetti, per_doc, max_fin)
        return 0
    controlla_lock(cart, a)
    tetti = tetti_del_run(lavoro, a)
    compiti = compiti_di(voci)
    print(
        f"run {a.run}: {len(scelti)} documenti, {len(voci)} finestre ({len(compiti)} chiamate, "
        f"{len(voci) - len(compiti)} d'indice saltate); tetti {vars(tetti)}",
        flush=True,
    )
    ris = {"fermato": None, "eseguiti": 0, "da_cache": 0}
    try:
        with quota_con_json():
            ris = RR.esegui_compiti(
                compiti,
                lavoro,
                tetti,
                max_parallel=min(a.max_parallel, MAX_PARALLEL),
                dimensione_pezzo=a.pezzo,
                esecutore=esecutore,
                valida=valida,
                controlla_strata=False,
                livelli="genera",
            )
    finally:
        stat = scrivi_uscite(a, voci, train_ids)
    stat.update(
        {
            "fermato": ris["fermato"],
            "eseguiti_ora": ris["eseguiti"],
            "da_cache_ora": ris["da_cache"],
        }
    )
    stat["registro"] = RR.Registro(lavoro / "registro.jsonl").totali()
    scrivi_json_atomico(cart / "riepilogo.json", {"aggiornato": _ora(), **stat})
    print(json.dumps(stat, ensure_ascii=False, indent=2), flush=True)
    if ris["fermato"]:
        return 3
    return 4 if stat["finestre_mancanti"] else 0


def scrivi_uscite(a: argparse.Namespace, voci: list[Voce], train_ids: set[str]) -> dict:
    cart = cartella_run(a)
    domande, log, stat = ricostruisci(voci, cart / "lavoro", nome_run(a), train_ids)
    scrivi_jsonl_atomico(cart / f"{nome_run(a)}.jsonl", domande)
    scrivi_jsonl_atomico(cart / f"{nome_run(a)}.tentativi.jsonl", log)
    return stat


def stampa_a_secco(a, docs, scelti, n_fin, voci, tetti, per_doc, max_fin) -> None:
    s = stima_a_secco(voci, a, tetti)
    tot = sorted(n_fin.values())
    if split_di(a) == "dev":
        etichetta, altri, ambito = "documenti dev", "train/test", "dev"
    else:
        etichetta, altri, ambito = "documenti di training", "dev/test", "training"
    print(f"{etichetta}: {len(docs)} (disgiunti da {altri}: verificato)")
    print(
        f"finestre di ~{a.token_finestra} token in tutto il {ambito}: {sum(tot)} "
        f"(per documento: mediana {tot[len(tot) // 2]}, massimo {tot[-1]})"
    )
    for tetto in (25, 50, 100, 200):
        print(f"  con al piu' {tetto} finestre per documento: {sum(min(n, tetto) for n in tot)}")
    print(
        f"soffitto del giro intero: finestre x {a.domande_per_finestra} proposte = "
        f"{sum(tot) * a.domande_per_finestra} (le tenute sono una frazione: misurala col pilota)"
    )
    sel = "intero" if not a.piloto else f"pilota {a.piloto} documenti, max {max_fin} finestre"
    print(f"selezione: {sel}; finestre per documento {per_doc if per_doc < 10**8 else 'tutte'}")
    for k, v in s.items():
        print(f"  {k}: {v}")
    if voci:
        primo = next((v for v in voci if not v.indice), None)
        if primo:
            print(f"  esempio di id compito: {primo.tid}; prompt di {len(primo.prompt)} caratteri")


# ---------------------------------------------------------------------------- ricostruisci / stima


def controlla_versione_del_run(cart: Path) -> None:
    """Un run di un'altra versione del prompt non si riscrive: la cache e' chiavata sul prompt, le uscite
    uscirebbero vuote (``pilota1`` e' ``p3``, il codice e' ``p3l2``)."""
    p = cart / "run.json"
    if p.is_file():
        v = json.loads(p.read_text("utf-8")).get("prompt_version")
        if v != PROMPT_VERSION:
            raise ValueError(
                f"il run in {cart.name} e' della versione {v!r}, questo codice e' {PROMPT_VERSION!r}: "
                "non si ricostruisce (userebbe un altro prompt e un'altra cache); usa un --run nuovo"
            )


def cmd_ricostruisci(a: argparse.Namespace) -> int:
    controlla_versione_del_run(cartella_run(a))
    docs = carica_train(split_di(a))
    scelti, max_fin, per_doc = seleziona(a, docs)
    voci = pianifica(
        scelti,
        token_finestra=a.token_finestra,
        per_documento=per_doc,
        seme=a.seme,
        domande_per_finestra=a.domande_per_finestra,
        max_finestre=max_fin,
        escludi=finestre_escluse(a),
    )
    stat = scrivi_uscite(a, voci, {d.doc_id for d in docs})
    print(json.dumps(stat, ensure_ascii=False, indent=2))
    return 0


def media_se(v: list[float]) -> tuple[float, float]:
    if not v:
        return 0.0, 0.0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in v) / (len(v) - 1)
    return m, math.sqrt(var / len(v))


def calcola_stima(
    log: list[dict], registro: list[dict], target: int, finestre_disponibili: int | None
) -> dict:
    """Dal log delle finestre e dal registro: tenute per finestra, token per tenuta, estrapolazione."""
    chiamate = [r for r in log if r["scarti"] != ["finestra_di_indice"]]
    n_ind = len(log) - len(chiamate)
    tenute = [r["accettate"] for r in chiamate]
    if not chiamate or not sum(tenute):
        return {"errore": "nessuna finestra con domande tenute: niente da estrapolare"}
    kpw, se = media_se([float(x) for x in tenute])
    reg = [r for r in registro if r.get("livelli", "r1") != "audit"]
    ok = [r for r in reg if r.get("stato") == "ok"]
    tok = [r.get("token") or 0 for r in ok]
    tok_chiamata = sum(tok) / len(tok) if tok else None
    per_tenuta = sum(tok) / sum(tenute) if tok and sum(tenute) else None
    sovr = (
        len(reg) / len(ok) if ok else 1.0
    )  # chiamate pagate per chiamata riuscita (fallimenti, ripetizioni)
    quota_indice = n_ind / len(log) if log else 0.0
    finestre_target = math.ceil(target / kpw)
    chiamate_target = math.ceil(finestre_target * sovr)
    out = {
        "target": target,
        "finestre_con_chiamata": len(chiamate),
        "finestre_indice": n_ind,
        "tenute": sum(tenute),
        "tenute_per_finestra": round(kpw, 3),
        "tenute_per_finestra_errore_standard": round(se, 3),
        "finestre_senza_tenute": sum(1 for x in tenute if x == 0),
        "proposte_per_finestra": round(sum(r["proposte"] for r in chiamate) / len(chiamate), 2),
        "quota_tenute_su_proposte": round(
            sum(tenute) / max(sum(r["proposte"] for r in chiamate), 1), 3
        ),
        "token_per_chiamata": None if tok_chiamata is None else round(tok_chiamata),
        "token_per_domanda_tenuta": None if per_tenuta is None else round(per_tenuta),
        "chiamate_pagate_per_riuscita": round(sovr, 3),
        "quota_finestre_indice": round(quota_indice, 3),
        "finestre_necessarie": finestre_target,
        "chiamate_necessarie": chiamate_target,
        "token_necessari": None if tok_chiamata is None else round(chiamate_target * tok_chiamata),
    }
    if finestre_disponibili is not None:
        utili = round(finestre_disponibili * (1 - quota_indice))
        out["finestre_disponibili_nel_training"] = finestre_disponibili
        out["finestre_utili_stimate"] = utili
        out["soffitto_domande"] = round(utili * kpw)
        out["target_raggiungibile_con_tutte_le_finestre"] = utili * kpw >= target
    out["avvertenza"] = (
        "il pilota e' un campione di finestre sparse: le tenute per finestra del giro intero pesano di piu' i "
        "documenti lunghi (contratti/manuali); controlla la scomposizione per tipo prima di fidarti."
    )
    return out


def cmd_stima(a: argparse.Namespace) -> int:
    cart = cartella_run(a)
    log = leggi_jsonl(cart / f"{nome_run(a)}.tentativi.jsonl")
    if not log:
        print(
            "nessun log delle finestre: lancia prima 'esegui' (o 'ricostruisci')", file=sys.stderr
        )
        return 1
    disponibili = None
    try:
        docs = carica_train(split_di(a))
        disponibili = sum(
            len(synth.finestre_documento(d.doc_id, d.testo, token_finestra=a.token_finestra))
            for d in docs
        )
    except (OSError, ValueError, KeyError) as e:
        print(f"(finestre disponibili non calcolate: {e})", file=sys.stderr)
    reg = RR.Registro(cart / "lavoro" / "registro.jsonl").righe()
    ris = calcola_stima(log, reg, a.target, disponibili)
    # scomposizione per tipo di documento (dal doc_id alla riga di documents.csv)
    domande = leggi_jsonl(cart / f"{nome_run(a)}.jsonl")
    ris["domande_per_tipo"] = dict(Counter(q["type"] for q in domande))
    ris["domande_per_lingua"] = dict(Counter(q["lingua"] for q in domande))
    scrivi_json_atomico(cart / "stima.json", ris)
    print(json.dumps(ris, ensure_ascii=False, indent=2))
    return 0 if "errore" not in ris else 1


# --------------------------------------------------------------------------------- sovrapposizione


def _difficolta():
    from ar.eval import difficolta

    return difficolta


def _riferimento_dev() -> dict | None:
    righe = leggi_jsonl(DEV_DIFFICOLTA)
    if not righe:
        return None
    out = {"n": len(righe)}
    for w in ("w512", "w2048"):
        v = [r[w] for r in righe if w in r]
        fin = [
            x["sovrapposizione_finestra"] for x in v if x["sovrapposizione_finestra"] is not None
        ]
        ris = [
            x["sovrapposizione_risposta"] for x in v if x["sovrapposizione_risposta"] is not None
        ]
        out[w] = {
            "sovrapposizione_finestra_media": round(sum(fin) / max(len(fin), 1), 3),
            "copia_banale_quota": round(sum(1 for x in v if x["copia_banale"]) / len(v), 3),
            "sovrapposizione_risposta_media": round(sum(ris) / max(len(ris), 1), 3),
            "copia_risposta_quota": round(sum(1 for x in v if x["copia_risposta"]) / len(v), 3),
        }
    return out


def sovrapposizioni(domande: list[dict], testi: Callable[[str], str]) -> list[dict]:
    """Per domanda: quota dei termini di contenuto (stemmati, senza stopwords) presenti nella finestra d'oro
    (w512 e w2048, come il dev; fra le finestre d'oro quella con piu' sovrapposizione) e nel solo testo di
    risposta. Stessa funzione di ``ar.eval.difficolta``; senza indice BM25 (qui non serve la posizione)."""
    dif = _difficolta()
    stemmer = {lg: dif.crea_stemmer(lg) for lg in ("it", "en")}
    per_doc: dict[str, list[dict]] = defaultdict(list)
    for q in domande:
        per_doc[q["doc_id"]].append(q)
    out = []
    for doc_id, qs in per_doc.items():
        testo = testi(doc_id)
        ti = dif.testo_indicizzabile(testo)
        finestre = {w: dif.finestre_testo(ti, dif.caratteri_da_token(w)) for w in (512, 2048)}
        cache_tok: dict[tuple[int, int], list[str]] = {}
        for q in qs:
            lg = q["lingua"] if q["lingua"] in stemmer else "en"
            tq = dif.tokenizza([q["question"]], lg, stemmer[lg])[0]
            spans = q["answer_char_spans"]
            riga = {"qid": q["qid"], "doc_id": doc_id, "lingua": q["lingua"], "type": q["type"]}
            for w, est in finestre.items():
                oro = dif.finestre_oro(est, spans)
                best = None
                for i in oro:
                    if (w, i) not in cache_tok:
                        a, b = est[i]
                        cache_tok[(w, i)] = dif.tokenizza([ti[a:b]], lg, stemmer[lg])[0]
                    s = dif.sovrapposizione(tq, cache_tok[(w, i)])
                    if s is not None and (best is None or s > best):
                        best = s
                riga[f"w{w}"] = best
            risp = " ".join(testo[x:y] for x, y in spans)
            riga["risposta"] = dif.sovrapposizione(tq, dif.tokenizza([risp], lg, stemmer[lg])[0])
            out.append(riga)
    return out


def riassunto_sovrapposizione(righe: list[dict]) -> dict:
    dif = _difficolta()

    def agg(chiave, soglia):
        v = [r[chiave] for r in righe if r.get(chiave) is not None]
        return {
            "n": len(v),
            "media": round(sum(v) / max(len(v), 1), 3),
            "quota_sopra_soglia": round(sum(1 for x in v if x >= soglia) / max(len(v), 1), 3),
            "soglia": soglia,
        }

    return {
        "n_domande": len(righe),
        "w512": agg("w512", dif.SOGLIA_COPIA),
        "w2048": agg("w2048", dif.SOGLIA_COPIA),
        "risposta": agg("risposta", dif.SOGLIA_COPIA_RISPOSTA),
        "per_lingua": {
            lg: {
                "n": sum(1 for r in righe if r["lingua"] == lg),
                "w512_media": round(
                    sum(r["w512"] for r in righe if r["lingua"] == lg and r["w512"] is not None)
                    / max(sum(1 for r in righe if r["lingua"] == lg and r["w512"] is not None), 1),
                    3,
                ),
            }
            for lg in sorted({r["lingua"] for r in righe})
        },
    }


def testo_del_documento(doc_id: str) -> str:
    return (ESTRATTI / doc_id / "text.txt").read_text("utf-8")


def cmd_sovrapposizione(a: argparse.Namespace) -> int:
    cart = cartella_run(a)
    domande = leggi_jsonl(cart / f"{nome_run(a)}.jsonl")
    if not domande:
        print("nessuna domanda tenuta: lancia prima 'esegui'", file=sys.stderr)
        return 1
    righe = sovrapposizioni(domande, testo_del_documento)
    scrivi_jsonl_atomico(cart / "sovrapposizione.jsonl", righe)
    ris = {
        "run": riassunto_sovrapposizione(righe),
        "dev_p2r1": _riferimento_dev(),
        "nota": (
            "Dev: finestre BM25 w512/w2048 contigue, finestra d'oro con la posizione migliore; qui la finestra "
            "d'oro con la sovrapposizione massima (puo' dare qualche punto in piu'). La sovrapposizione con la "
            "sola risposta e' indipendente dalla finestra: e' il confronto piu' pulito."
        ),
    }
    scrivi_json_atomico(cart / "sovrapposizione.json", ris)
    print(json.dumps(ris, ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------------- campione qualita


def carica_secondo_passo():
    spec = importlib.util.spec_from_file_location("revisione_gpt_secondo_passo", SECONDO_PASSO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def meta_da_domanda(doc_id: str, manifest: dict[str, dict]) -> str:
    m = manifest.get(doc_id, {})
    return " — ".join(str(m[k]) for k in ("emittente", "titolo") if m.get(k)) + (
        f" ({m['anno']})" if m.get("anno") else ""
    )


def item_di_audit(q: dict, testo: str, meta: str, aid: str) -> dict:
    """L'item nel formato di ``secondo_passo.prompt``: meta, tipo, domanda, intestazione, risposta, contesto marcato."""
    s, e = q["answer_char_spans"][0]
    return {
        "id": aid,
        "meta": meta,
        "tipo": q["type"],
        "lingua": q["lingua"],
        "domanda": q["question"],
        "intestazione": q.get("header_text"),
        "risposta": testo[s:e],
        "contesto": R.contesto_stretto(testo, (s, e), marcato=True),
    }


def campiona(domande: list[dict], n: int, seme: int) -> list[dict]:
    ordinate = sorted(domande, key=lambda q: q["qid"])
    return random.Random(seme).sample(ordinate, min(n, len(ordinate)))


def riassunto_audit(esiti: list[dict]) -> dict:
    dif = _difficolta()

    def quota(k, n):
        lo, hi = dif.wilson(k, n) if n else (0.0, 0.0)
        return {
            "k": k,
            "n": n,
            "quota": round(k / n, 3) if n else None,
            "wilson95": [round(lo, 3), round(hi, 3)],
        }

    n = len(esiti)
    tab = [
        x
        for x in esiti
        if x.get("tipo") == "tabella" and x.get("intestazione_ok") != "non_applicabile"
    ]
    return {
        "valutati": n,
        "gravita": {
            g: sum(1 for x in esiti if x["gravita"] == g) for g in ("nessuna", "lieve", "grave")
        },
        "grave": quota(sum(1 for x in esiti if x["gravita"] == "grave"), n),
        "almeno_lieve": quota(sum(1 for x in esiti if x["gravita"] != "nessuna"), n),
        "corretta": {
            c: sum(1 for x in esiti if x["corretta"] == c) for c in ("si", "parziale", "no")
        },
        "corretta_non_si": quota(sum(1 for x in esiti if x["corretta"] != "si"), n),
        "autonoma_no": quota(sum(1 for x in esiti if x.get("autonoma") == "no"), n),
        "intestazione_ok_tabelle": {
            "n_tabelle": len(tab),
            "si": sum(1 for x in tab if x.get("intestazione_ok") == "si"),
            "parziale": sum(1 for x in tab if x.get("intestazione_ok") == "parziale"),
            "no": sum(1 for x in tab if x.get("intestazione_ok") == "no"),
            "non_si": quota(sum(1 for x in tab if x.get("intestazione_ok") != "si"), len(tab)),
        },
        "difetti": dict(Counter(d for x in esiti for d in (x.get("difetti") or []))),
        "riferimento_dev": RIFERIMENTO_AUDIT_DEV,
    }


CAMPI_ESITO = ("corretta", "autonoma", "intestazione_ok", "gravita", "difetti", "nota")


def prepara_giudizi(
    campione: list[dict], prefisso: str, manifest: dict[str, dict], sp
) -> tuple[list[dict], dict, list[dict]]:
    """Item di audit, chiave (id -> qid) e compiti Terra (griglia di ``secondo_passo``) per un elenco di domande."""
    items, chiave = [], {}
    for i, q in enumerate(campione):
        aid = f"{prefisso}{i + 1:04d}"
        items.append(
            item_di_audit(
                q, testo_del_documento(q["doc_id"]), meta_da_domanda(q["doc_id"], manifest), aid
            )
        )
        chiave[aid] = {"qid": q["qid"], "doc_id": q["doc_id"]}
    compiti = [
        {
            "id": f"{x['id']}_A",
            "prompt": sp.prompt(x),
            "model": MODELLO_AUDIT,
            "thinking": THINKING_AUDIT,
            "tools": ["none"],
            "timeout": TIMEOUT_S,
            "retries": 0,
        }
        for x in items
    ]
    return items, chiave, compiti


def esegui_giudizi(
    a: argparse.Namespace,
    sp,
    items: list[dict],
    chiave: dict,
    compiti: list[dict],
    qdir: Path,
    meta_chiave: dict,
    esecutore: Callable | None,
    nome: str,
) -> tuple[list[dict], dict | None]:
    """Esegue i compiti Terra con tetti propri in ``qdir/lavoro`` (registro ``audit``, separato dalla generazione).

    Ritorna (esiti validi, risultato di ``esegui_compiti``); con ``--dry-run`` stampa la stima e ritorna ([], None).
    """
    lavoro = qdir / "lavoro"
    tetti = RR.Tetti(
        chiamate=a.max_chiamate if a.max_chiamate is not None else len(compiti) + 10,
        token=a.max_token if a.max_token is not None else len(compiti) * 8000,
        chiamate_sol=0,
        chiamate_ora=a.max_chiamate_ora if a.max_chiamate_ora is not None else 1500,
    )
    stima = sum(len(c["prompt"]) // 3 for c in compiti)
    print(
        f"{nome}: {len(compiti)} compiti {MODELLO_AUDIT} ({THINKING_AUDIT}), ~{stima} token "
        f"stimati in ingresso; tetti {vars(tetti)}",
        flush=True,
    )
    if a.dry_run:
        return [], None
    scrivi_jsonl_atomico(qdir / "audit_in.jsonl", items)
    scrivi_json_atomico(qdir / "audit_chiave.json", {**meta_chiave, "chiave": chiave})
    lavoro.mkdir(parents=True, exist_ok=True)
    tetti.salva(lavoro / "budget.json")
    with quota_con_json(lambda t: sp.valida("", t)):
        ris = RR.esegui_compiti(
            compiti,
            lavoro,
            tetti,
            max_parallel=min(a.max_parallel, MAX_PARALLEL),
            dimensione_pezzo=a.pezzo,
            esecutore=esecutore,
            valida=sp.valida,
            controlla_strata=False,
            livelli="audit",
        )
    esiti = []
    for x in items:
        r = ris["risultati"].get(f"{x['id']}_A")
        if not r or r["status"] != "ok" or not sp.valida(x["id"], r["output"]):
            continue
        d = R.estrai_json(r["output"])
        esiti.append(
            {
                "id": x["id"],
                "qid": chiave[x["id"]]["qid"],
                "tipo": x["tipo"],
                **{k: d.get(k) for k in CAMPI_ESITO},
            }
        )
    return esiti, ris


def file_delle_tenute(a: argparse.Namespace) -> Path:
    cart = cartella_run(a)
    if getattr(a, "sorgente", "tenute") == "controllate":
        return cart / f"{nome_run(a)}.controllato.jsonl"
    return cart / f"{nome_run(a)}.jsonl"


def cmd_campione_qualita(a: argparse.Namespace, esecutore: Callable | None = None) -> int:
    cart = cartella_run(a)
    controllate = getattr(a, "sorgente", "tenute") == "controllate"
    domande = leggi_jsonl(file_delle_tenute(a))
    if not domande:
        print("nessuna domanda tenuta: lancia prima 'esegui'", file=sys.stderr)
        return 1
    train_ids = {d["doc_id"] for d in insiemi_documenti(split_di(a))[0]}
    if any(q["doc_id"] not in train_ids for q in domande):
        raise AssertionError("domande fuori dal training nel file del run")
    sp = carica_secondo_passo()
    manifest = {r["doc_id"]: r for r in leggi_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    campione = campiona(domande, a.n, a.seme)
    qdir = cart / ("qualita_controllate" if controllate else "qualita")
    items, chiave, compiti = prepara_giudizi(campione, "a", manifest, sp)
    esiti, ris = esegui_giudizi(
        a,
        sp,
        items,
        chiave,
        compiti,
        qdir,
        {"seme": a.seme, "n": a.n},
        esecutore,
        "campione-qualita",
    )
    if ris is None:
        return 0
    scrivi_jsonl_atomico(qdir / "risultati.jsonl", esiti)
    rapporto = (
        {"n_richiesti": len(compiti), "fermato": ris["fermato"], **riassunto_audit(esiti)}
        if esiti
        else {"n_richiesti": len(compiti), "valutati": 0, "fermato": ris["fermato"]}
    )
    scrivi_json_atomico(qdir / "report.json", rapporto)
    print(json.dumps(rapporto, ensure_ascii=False, indent=2))
    return 3 if ris["fermato"] else 0


# ------------------------------------------------------------------ controllo di Terra (opzionale)

REGOLE_CONTROLLO = ("AB", "ABC")


def motivi_scarto_terra(e: dict, regola: str) -> list[str]:
    """Regola del secondo passo del dev, in cieco: scarta se (A) la riga di tabella ha intestazione ``no`` o
    ``parziale`` (anche se manca il giudizio) oppure (B) ``corretta`` non e' ``si``; con ``ABC`` anche (C) la
    domanda non e' autonoma. Le soglie vanno lette come ``A | B [| C]``: un solo difetto basta."""
    m = []
    if e.get("tipo") == "tabella" and e.get("intestazione_ok") not in ("si", "non_applicabile"):
        m.append("A_intestazione")
    if e.get("corretta") != "si":
        m.append("B_corretta")
    if regola == "ABC" and e.get("autonoma") != "si":
        m.append("C_non_autonoma")
    return m


def cmd_controllo_terra(a: argparse.Namespace, esecutore: Callable | None = None) -> int:
    """Terra rigiudica in cieco OGNI domanda tenuta (griglia del secondo passo) e scarta secondo ``--regola``.

    Stadio a parte e spento di default: nessuna chiamata finche' non lo si lancia. Scrive in
    ``<run>/controllo_terra/`` (lavoro, esiti, report con il costo per domanda tenuta) e
    ``<run>.controllato.jsonl`` (le sopravvissute, con ``teacher_filter`` = il giudizio). Una ripresa riusa la cache.
    """
    cart = cartella_run(a)
    domande = leggi_jsonl(cart / f"{nome_run(a)}.jsonl")
    if not domande:
        print("nessuna domanda tenuta: lancia prima 'esegui'", file=sys.stderr)
        return 1
    train_ids = {d["doc_id"] for d in insiemi_documenti(split_di(a))[0]}
    if any(q["doc_id"] not in train_ids for q in domande):
        raise AssertionError("domande fuori dal training nel file del run")
    sp = carica_secondo_passo()
    manifest = {r["doc_id"]: r for r in leggi_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    scelte = sorted(domande, key=lambda q: q["qid"])
    if a.limite:
        scelte = campiona(domande, a.limite, a.seme)
    qdir = cart / "controllo_terra"
    items, chiave, compiti = prepara_giudizi(scelte, "c", manifest, sp)
    meta_chiave = {"regola": a.regola, "n": len(scelte), "tenute": len(domande)}
    esiti, ris = esegui_giudizi(
        a, sp, items, chiave, compiti, qdir, meta_chiave, esecutore, "controllo-terra"
    )
    if ris is None:
        return 0
    per_qid = {e["qid"]: e for e in esiti}
    righe, sopravvissute = [], []
    for q in scelte:
        e = per_qid.get(q["qid"])
        if e is None:
            righe.append({"qid": q["qid"], "giudicata": False})
            continue
        ab, abc = motivi_scarto_terra(e, "AB"), motivi_scarto_terra(e, "ABC")
        righe.append({"qid": q["qid"], "giudicata": True, **e, "scarto_AB": ab, "scarto_ABC": abc})
        if not (ab if a.regola == "AB" else abc):
            sopravvissute.append(
                {
                    **q,
                    "teacher_filter": {
                        "modello": MODELLO_AUDIT,
                        "thinking": THINKING_AUDIT,
                        "regola": a.regola,
                        **{k: e.get(k) for k in CAMPI_ESITO},
                    },
                }
            )
    scrivi_jsonl_atomico(qdir / "esiti.jsonl", righe)
    scrivi_jsonl_atomico(cart / f"{nome_run(a)}.controllato.jsonl", sopravvissute)
    rapporto = riassunto_controllo(
        scelte, esiti, sopravvissute, a.regola, ris, qdir, cart, len(domande)
    )
    scrivi_json_atomico(qdir / "report.json", rapporto)
    print(json.dumps(rapporto, ensure_ascii=False, indent=2))
    return 3 if ris["fermato"] else 0


def riassunto_controllo(
    scelte: list[dict],
    esiti: list[dict],
    sopravvissute: list[dict],
    regola: str,
    ris: dict,
    qdir: Path,
    cart: Path,
    n_tenute: int,
) -> dict:
    """Quante scartate (per regola e per difetto), distribuzione del giudizio di Terra e costo per domanda tenuta."""
    n = len(esiti)
    sc = {r: [motivi_scarto_terra(e, r) for e in esiti] for r in REGOLE_CONTROLLO}
    costo = RR.Registro(qdir / "lavoro" / "registro.jsonl").totali(livelli="audit")
    gen = RR.Registro(cart / "lavoro" / "registro.jsonl").totali(livelli="genera")
    tok_gen = gen["token"] / n_tenute if n_tenute and gen["chiamate"] else None
    tok_ctl = costo["token"] / n if n else None
    out = {
        "regola": regola,
        "tenute_nel_run": n_tenute,
        "da_giudicare": len(scelte),
        "giudicate": n,
        "non_giudicate": len(scelte) - n,
        "fermato": ris["fermato"],
        "sopravvissute": len(sopravvissute),
        "quota_scartata": round(1 - len(sopravvissute) / len(scelte), 3) if scelte else None,
        "scartate_per_regola": {
            r: {
                "k": sum(1 for m in sc[r] if m),
                "quota": round(sum(1 for m in sc[r] if m) / n, 3) if n else None,
                "per_motivo": dict(Counter(x for m in sc[r] for x in m)),
            }
            for r in REGOLE_CONTROLLO
        },
        "costo": {
            "chiamate": costo["chiamate"],
            "token": costo["token"],
            "token_per_domanda_giudicata": None if tok_ctl is None else round(tok_ctl),
            "token_per_domanda_sopravvissuta": round(costo["token"] / len(sopravvissute))
            if sopravvissute
            else None,
            "token_di_generazione_per_domanda_tenuta": None if tok_gen is None else round(tok_gen),
            "extra_relativo_alla_generazione": None
            if not tok_gen or tok_ctl is None
            else round(tok_ctl / tok_gen, 2),
        },
        "giudizio_di_terra_su_tutte_le_giudicate": riassunto_audit(esiti) if esiti else None,
        "avvertenza": (
            "Terra giudica in cieco con la stessa griglia con cui poi si fa l'audit: la quota di gravi che resta "
            "dopo il controllo, misurata da Terra, NON e' indipendente. Per la qualita' vera: audit "
            "(campione-qualita) sulle tenute PRIME del controllo con un seme nuovo, oppure revisione di un altro "
            "modello/umana sulle sopravvissute."
        ),
    }
    if esiti:
        resto = [e for e, m in zip(esiti, sc[regola], strict=True) if not m]
        out["giudizio_di_terra_sulle_sopravvissute"] = riassunto_audit(resto) if resto else None
    return out


# ------------------------------------------------------------------- rigioco dei filtri sull'audit


def meta_del_documento(doc_id: str, manifest: dict[str, dict]) -> dict:
    m = manifest.get(doc_id, {})
    return {k: m.get(k) for k in ("emittente", "titolo", "anno", "tipo")}


def rigioca(
    domande: list[dict],
    esiti: dict[str, dict],
    manifest: dict[str, dict],
    testi: Callable[[str], str] | None = None,
) -> tuple[dict, list[dict]]:
    """Applica ``luna_filtri.motivi_deterministici`` alle domande tenute di un run (nessuna chiamata).

    ``esiti``: giudizio dell'audit di Terra per ``qid`` (``gravita``, ...). Ritorna (rapporto, righe per domanda).
    Il rapporto dice, sulle sole auditate, quante gravi/lievi i filtri tolgono (richiamo) e quante buone
    (``nessuna``) tolgono a torto; e, su tutte le tenute, la quota tolta.
    """
    righe = []
    for q in domande:
        brano = ""
        if testi is not None and q.get("finestra"):  # il brano serve ai codici di revisione
            brano = testi(q["doc_id"])[q["finestra"][0] : q["finestra"][1]]
        motivi = LF.motivi_deterministici(
            q["question"],
            q["answer_text"],
            tipo=q["type"],
            header_text=q.get("header_text"),
            meta=meta_del_documento(q["doc_id"], manifest),
            contesto=(q.get("generator") or {}).get("context_lines") or [],
            brano=brano,
        )
        e = esiti.get(q["qid"])
        righe.append(
            {
                "qid": q["qid"],
                "motivi": motivi,
                "gravita": e["gravita"] if e else None,
                "corretta": e["corretta"] if e else None,
                "tipo": q["type"],
            }
        )
    audit = [r for r in righe if r["gravita"] is not None]

    def conta(gr: str) -> tuple[int, int]:
        v = [r for r in audit if r["gravita"] == gr]
        return sum(1 for r in v if r["motivi"]), len(v)

    gk, gn = conta("grave")
    lk, ln = conta("lieve")
    nk, nn = conta("nessuna")
    tolte = sum(1 for r in audit if r["motivi"])
    per_filtro: dict[str, dict] = {}
    for f in sorted({m for r in righe for m in r["motivi"]}):
        a = [r for r in audit if f in r["motivi"]]
        per_filtro[f] = {
            "tutte_le_tenute": sum(1 for r in righe if f in r["motivi"]),
            "auditate": len(a),
            "gravi": sum(1 for r in a if r["gravita"] == "grave"),
            "lievi": sum(1 for r in a if r["gravita"] == "lieve"),
            "nessuna": sum(1 for r in a if r["gravita"] == "nessuna"),
        }
    rest = [r for r in audit if not r["motivi"]]
    rap = {
        "tenute": len(righe),
        "tenute_tolte": sum(1 for r in righe if r["motivi"]),
        "quota_tolta": round(sum(1 for r in righe if r["motivi"]) / max(len(righe), 1), 3),
        "auditate": len(audit),
        "gravi_tolti": {"k": gk, "n": gn},
        "lievi_tolti": {"k": lk, "n": ln},
        "nessuna_tolte_a_torto": {"k": nk, "n": nn},
        "precisione_sui_difettosi": round((gk + lk) / tolte, 3) if tolte else None,
        "richiamo_gravi": round(gk / gn, 3) if gn else None,
        "richiamo_gravi_o_lievi": round((gk + lk) / (gn + ln), 3) if gn + ln else None,
        "grave_dopo_il_filtro": {
            "k": sum(1 for r in rest if r["gravita"] == "grave"),
            "n": len(rest),
            "quota": round(sum(1 for r in rest if r["gravita"] == "grave") / max(len(rest), 1), 3),
        },
        "per_filtro": per_filtro,
        "nota": (
            "stima in-sample: i filtri sono stati scritti guardando questi 34 difetti, quindi richiamo e precisione "
            "sono ottimistici; il secondo pilota (campione-qualita con seme diverso) e' la verifica fuori campione."
        ),
    }
    return rap, righe


def cmd_rigioca(a: argparse.Namespace) -> int:
    cart = cartella_run(a)
    domande = leggi_jsonl(cart / f"{nome_run(a)}.jsonl")
    if not domande:
        print("nessuna domanda tenuta nel run", file=sys.stderr)
        return 1
    qdir = cart / "qualita"
    chiave = json.loads((qdir / "audit_chiave.json").read_text("utf-8"))["chiave"]
    esiti = {}
    for r in leggi_jsonl(qdir / "risultati.jsonl"):
        if r["id"] in chiave:
            esiti[chiave[r["id"]]["qid"]] = r
    manifest = {r["doc_id"]: r for r in leggi_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    rap, righe = rigioca(domande, esiti, manifest, testo_del_documento)
    # niente sovrascritture del run originale: l'uscita va in un file a parte, con il nome del filtro nuovo
    scrivi_json_atomico(qdir / f"rigioco_filtri_{LF.VERSIONE}.json", rap)
    scrivi_jsonl_atomico(qdir / f"rigioco_filtri_{LF.VERSIONE}.jsonl", righe)
    print(json.dumps(rap, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------------------------------- CLI


def aggiungi_comuni(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--run", required=True, help="nome del run: cartella data/synth/<split>-p3-luna-<run>"
    )
    p.add_argument(
        "--split",
        choices=SPLIT_AMMESSI,
        default="train",
        help="documenti di train (default) o dev (test diagnostico, cartella dev-p3-luna-<run>)",
    )
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--domande-per-finestra", type=int, default=5)
    p.add_argument("--token-finestra", type=int, default=3000)
    p.add_argument("--seme", type=int, default=0)
    p.add_argument(
        "--piloto", type=int, default=0, help="N documenti stratificati per lingua e tipo"
    )
    p.add_argument(
        "--max-finestre",
        type=int,
        default=None,
        help=f"tetto di chiamate (con --piloto: {PILOTA_FINESTRE})",
    )
    p.add_argument(
        "--finestre-per-documento", type=int, default=0, help="0 = tutte (pilota: ripartite)"
    )
    p.add_argument(
        "--escludi-run",
        nargs="*",
        default=[],
        help="run le cui finestre (id in .tentativi.jsonl) NON si ripetono: per un blocco successivo",
    )


def aggiungi_esecuzione(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-parallel", type=int, default=MAX_PARALLEL, help=f"al piu' {MAX_PARALLEL}")
    p.add_argument(
        "--pezzo",
        type=int,
        default=64,
        help="compiti per pezzo (il interruttore guarda a fine pezzo)",
    )
    p.add_argument(
        "--max-chiamate",
        type=int,
        default=None,
        help=f"tetto cumulativo (default {TETTI_DEFAULT['chiamate']})",
    )
    p.add_argument(
        "--max-token",
        type=int,
        default=None,
        help=f"tetto cumulativo (default {TETTI_DEFAULT['token']})",
    )
    p.add_argument("--max-chiamate-ora", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")


def costruisci_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("esegui", help="finestre -> Luna -> domande (o --dry-run)")
    aggiungi_comuni(e)
    aggiungi_esecuzione(e)
    e.set_defaults(f=cmd_esegui)
    r = sub.add_parser("ricostruisci", help="riscrive le uscite dalla cache, senza chiamate")
    aggiungi_comuni(r)
    r.set_defaults(f=cmd_ricostruisci)
    s = sub.add_parser("stima", help="estrapolazione a --target dal registro del run")
    aggiungi_comuni(s)
    s.add_argument("--target", type=int, default=50_000)
    s.set_defaults(f=cmd_stima)
    o = sub.add_parser(
        "sovrapposizione", help="sovrapposizione lessicale domanda/finestra, contro dev"
    )
    aggiungi_comuni(o)
    o.set_defaults(f=cmd_sovrapposizione)
    c = sub.add_parser("campione-qualita", help="audit in cieco di Terra su un campione di tenute")
    aggiungi_comuni(c)
    aggiungi_esecuzione(c)
    c.add_argument("--n", type=int, default=150)
    c.add_argument(
        "--sorgente",
        choices=("tenute", "controllate"),
        default="tenute",
        help="da quale file campionare: le tenute (default) o le sopravvissute a controllo-terra",
    )
    c.set_defaults(f=cmd_campione_qualita)
    t = sub.add_parser(
        "controllo-terra",
        help="OPZIONALE (spento di default): Terra rigiudica in cieco ogni tenuta e scarta con la regola A|B[|C]",
    )
    aggiungi_comuni(t)
    aggiungi_esecuzione(t)
    t.add_argument("--regola", choices=REGOLE_CONTROLLO, default="AB")
    t.add_argument("--limite", type=int, default=0, help="solo N tenute (campione con --seme)")
    t.set_defaults(f=cmd_controllo_terra)
    g = sub.add_parser(
        "rigioca", help="rigioca offline i filtri p3l2 sulle tenute di un run gia' auditato"
    )
    aggiungi_comuni(g)
    g.set_defaults(f=cmd_rigioca)
    return ap


def main(argv: list[str] | None = None, esecutore: Callable | None = None) -> int:
    ap = costruisci_parser()
    a = ap.parse_args(argv)
    if getattr(a, "max_parallel", 1) < 1 or getattr(a, "max_parallel", 1) > MAX_PARALLEL:
        print(
            f"--max-parallel deve stare fra 1 e {MAX_PARALLEL} (oltre: 'Rate limit exceeded')",
            file=sys.stderr,
        )
        return 2
    if a.domande_per_finestra < 1:
        print("--domande-per-finestra deve essere >= 1", file=sys.stderr)
        return 2
    if a.cmd in ("sovrapposizione", "rigioca") and split_di(a) != "train":
        print(
            f"'{a.cmd}' lavora solo sullo split train: --split {split_di(a)} non e' supportato",
            file=sys.stderr,
        )
        return 2
    try:
        if a.cmd in ("esegui", "campione-qualita", "controllo-terra"):
            return a.f(a, esecutore)
        return a.f(a)
    except (ValueError, AssertionError, FileNotFoundError) as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    codice = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(codice)
