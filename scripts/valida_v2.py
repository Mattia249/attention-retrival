#!/usr/bin/env python
"""Validazione delle domande p4 per base documentale, con Luna (prompt di valutazione ``valida-1``).

Input: le domande p4 (``--domande``, jsonl: il pilota e' ``data/synth-v2/dev-p4-luna-pilota1/...jsonl``), le basi
(``--basi``, ``data/synth-v2/basi.json``) e lo split. Per ogni domanda, per ogni base che contiene il suo documento:

1. ``duplicato_in`` (deterministico): la citazione oro, normalizzata (minuscolo, spazi singoli), compare nel testo di
   un ALTRO documento della base (per il multihop ciascuna citazione). Le pagine ``[[pagina N]]`` non contano.
2. concorrenti (BM25 + Luna): per ogni domanda le top-3 finestre di documenti diversi dal proprio, nella lingua della
   domanda e nella lingua alternativa (``question_alt`` sui documenti dell'altra lingua); si tengono quelle sopra la
   mediana globale dei punteggi. Luna dice se la finestra da' la stessa risposta: ``si`` / ``no`` / ``parziale``.
3. ``qualita`` (Luna, una per domanda): la citazione risponde, la domanda e' naturale (1-5) e non ambigua.
4. ``multihop`` (Luna, una per domanda multihop): serve A, serve B, coerente, risposta completa.

Valida in una base = qualita e multihop passano, nessun duplicato nei documenti della base, nessun concorrente della
base con esito ``si`` (``parziale`` conta solo nei regimi di ``REGIMI_PARZIALE_CONTA``). Un giudizio mancante rende il
valore ``null`` (non valutata), mai ``true``.

Domande p5s (fetta interna, ``docs/13``; ``genera_luna_v2 --prompt p5s``): hanno ``forma`` e, per la coppia, ``pair_id``
e ``variante``, e NON hanno ``question_alt`` (nessuna traduzione: la passata dei concorrenti nell'altra lingua si salta).
Si giudicano una per chiamata (il batch dei giudizi le rifiuta). La variante ``con_nome`` nomina di proposito il
documento: il giudice di qualita' lo sa (nota nel prompt, che non cambia per le altre domande). Concorrenti e duplicati
valgono ANCHE per ``con_nome``: un nome che identifica solo l'emittente non distingue due edizioni o due documenti
della stessa famiglia (e le basi difficili ne hanno apposta); il giudice dei concorrenti chiede "la stessa informazione
sulla stessa entita'", quindi un brano di un altro emittente risponde 'no' e nessuna domanda cade perche' nomina il
documento. Per ``richiesta`` e ``preambolo`` il giudice di qualita' riceve una nota sulla forma. Il riepilogo aggiunge
``per_forma`` solo se ci sono domande con ``forma``.

Limite: i concorrenti sono cercati fra i top-3 dell'intero split, non dentro ogni base. La validita' per base e' quindi
un limite inferiore: un concorrente fuori dai top-3 non viene visto.

Cartella: ``data/synth-v2/<split>-p4-valida-<run>/`` con ``lavoro/`` (budget.json, cache.jsonl, registro.jsonl,
PAUSA.json, stato.json, compiti.jsonl, piano.json), ``run.json`` (parametri bloccati: sha delle domande e delle basi),
``valide.jsonl`` (una riga per domanda), ``riepilogo.json``.

Sottocomandi
  prepara       costruisce il piano (duplicati, concorrenti, compiti) e lo scrive; nessuna chiamata. ``--dry-run``:
                solo conteggi e stime, nessun file.
  esegui        lancia i compiti con Luna (cache, tetti, PAUSA: come ``genera_luna_v2``) e scrive i risultati.
                Usa il piano scritto da ``prepara``: non ricalcola BM25.
  ricostruisci  riscrive ``valide.jsonl`` e ``riepilogo.json`` dalla cache, senza chiamate.
  riepilogo     riscrive ``riepilogo.json`` da ``valide.jsonl``.

``--solo-qualita`` (prepara, esegui, ricostruisci, riepilogo; per il train, decine di migliaia di domande): solo il
giudizio di qualita' (una chiamata per domanda). Non legge basi ne' testi dei documenti; niente duplicati, concorrenti
o multihop. Ogni domanda entra, anche se il suo documento non sta in una base. ``valide.jsonl``: una riga per domanda,
con ``qualita`` (``risponde``, ``naturale``, ``ambigua``, ``nota``; ``null`` se il giudizio manca o non si legge) e
``valida`` = ``risponde`` 'si' e ``ambigua`` non 'si' (``null`` se manca). ``naturale`` non entra nella regola: chi
usa il file filtra dopo. ``--domande`` accetta piu' jsonl (qid unici fra tutti): ``run.json`` registra lo sha di
ciascuno. Il piano dichiara la modalita': un run non si riprende con l'altra.

``--batch-giudizi N`` (solo con ``--solo-qualita``; default 1 = una domanda per chiamata): N domande per chiamata, in
un prompt con N coppie numerate e una lista JSON di N giudizi. Le domande gia' giudicate in cache (singolo) non si
rigiudicano. Un gruppo non letto, o con un elemento mancante o invalido, ripiega sul singolo nello stesso ``esegui``.
Il piano e il run registrano N (un run senza il campo e' a batch 1): un run non si riprende con un altro valore.

Codici: 0 tutto fatto, 3 fermo per scelta (tetti, STOP, PAUSA, interruttore), 4 finite le chiamate ma alcuni giudizi
mancanti (rilanciare), 1 errore, 2 uso sbagliato. Il test e' sigillato: ``--split test`` vuole
``--confermo-test-sigillato`` prima di leggere qualsiasi documento. Niente GPU, niente commit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import riparazione as R  # noqa: E402
from ar.data import riparazione_run as RR  # noqa: E402
from ar.data import synth  # noqa: E402
from ar.data import synth_v2 as V2  # noqa: E402
from ar.eval import difficolta as D  # noqa: E402


def _carica_modulo(nome: str, percorso: Path):
    spec = importlib.util.spec_from_file_location(nome, percorso)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# runner p3: quota_con_json, scrittura atomica, lettura jsonl, tetti di default (come genera_luna_v2)
G = _carica_modulo("genera_luna_p3_per_valida", Path(__file__).resolve().parent / "genera_luna.py")

OUT_ROOT = ROOT / "data" / "synth-v2"
BASI = OUT_ROOT / "basi.json"
DOCUMENTI = ROOT / "data" / "splits" / "documents.csv"
ESTRATTI = ROOT / "data" / "extracted"
SPLIT_AMMESSI = ("train", "dev", "test")
SPLIT_SIGILLATO = "test"
REGIMI = ("tipica", "difficile", "grande")
# 'parziale' di un concorrente conta come 'si' solo in questi regimi. Il grande non e' specificato nel brief: come
# il tipica (da confermare).
REGIMI_PARZIALE_CONTA = ("difficile",)
TIPI_COMPITO = ("qualita", "multihop", "concorrente")
VERSIONE = "valida-1"
MODALITA_SOLO = "solo-qualita"
MODELLO = R.MODELLO_LUNA
THINKING = "low"
TIMEOUT_S = 300
TOKEN_CONCORRENZA = 512  # finestra di ricerca dei concorrenti, come ``ar.eval.difficolta``
TOP = 3  # finestre per domanda e per passata
NATURALE_MINIMA = 3
MAX_PARALLEL_DEFAULT = 32
MAX_PARALLEL_LIMITE = 50
SOGLIA_RATE_LIMIT = 16
# domande per chiamata con --batch-giudizi: oltre, la qualita' del giudizio cala
BATCH_MASSIMO = 20
CHIAVI_BLOCCATE = (
    "versione",
    "split",
    "domande_sha256",
    "basi_sha256",
    "token_concorrenza",
    "top",
    "modello",
    "thinking",
    "solo_qualita",
)


def _ora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------- lettura input


class Documento:
    """Testo e lingua di un documento della base (una classe semplice: niente ``dataclass``, che vuole il modulo in
    ``sys.modules`` e in questo script si carica anche da test)."""

    __slots__ = ("doc_id", "lingua", "testo")

    def __init__(self, doc_id: str, lingua: str, testo: str):
        self.doc_id, self.lingua, self.testo = doc_id, lingua, testo


def carica_basi(path: Path, split: str) -> list[dict]:
    """Le basi dello split: ``{id, regime, doc_ids}``."""
    dati = json.loads(path.read_text("utf-8"))
    per_split = dati.get("per_split", {})
    if split not in per_split:
        raise ValueError(f"nessuna base per lo split {split!r} in {path}")
    basi = []
    for b in per_split[split]:
        if b.get("regime") not in REGIMI:
            raise ValueError(f"regime sconosciuto in {b.get('id')}: {b.get('regime')!r}")
        basi.append({"id": b["id"], "regime": b["regime"], "doc_ids": sorted(set(b["doc_ids"]))})
    return basi


def _controlla_forma(q: dict) -> None:
    """Campi di una domanda p5s: forma nota col suo tipo; ``pair_id`` e ``variante`` solo (e sempre) nella coppia."""
    forma = q["forma"]
    if forma not in V2.FORME:
        raise ValueError(f"forma sconosciuta in {q['qid']}: {forma!r}")
    if q["type"] != V2.TIPO_DI_FORMA[forma]:
        raise ValueError(f"{q['qid']}: la forma {forma!r} ha tipo {V2.TIPO_DI_FORMA[forma]!r}, non {q['type']!r}")
    if forma == "coppia":
        if not q.get("pair_id") or q.get("variante") not in V2.VARIANTI:
            raise ValueError(f"{q['qid']}: la coppia vuole pair_id e variante in {V2.VARIANTI}")
    elif "pair_id" in q or "variante" in q:
        raise ValueError(f"{q['qid']}: pair_id e variante esistono solo nella forma coppia")


def leggi_domande(percorsi: list[Path]) -> list[dict]:
    """Le domande p4 (uno o piu' jsonl, concatenati nell'ordine dato). Campi richiesti e numero di citazioni coerente
    con il tipo; qid unici fra tutti i file."""
    domande: list[dict] = []
    for path in percorsi:
        if not path.is_file():
            raise FileNotFoundError(f"domande non trovate: {path}")
        domande.extend(G.leggi_jsonl(path))
    visti: set[str] = set()
    for q in domande:
        p5s = "forma" in q  # p5s: nessuna traduzione, quindi niente question_alt
        for campo in (
            "qid",
            "doc_id",
            "type",
            "lingua",
            "question",
            "answer_texts",
            *(() if p5s else ("question_alt",)),
        ):
            if campo not in q:
                raise ValueError(f"domanda senza il campo {campo!r}: {q.get('qid')}")
        if p5s:
            _controlla_forma(q)
        if q["type"] not in V2.TIPI:
            raise ValueError(f"tipo sconosciuto in {q['qid']}: {q['type']!r}")
        atteso = 2 if q["type"] == "multihop2" else 1
        if len(q["answer_texts"]) != atteso:
            raise ValueError(f"{q['qid']}: {atteso} citazione/i attese per {q['type']}")
        if q["qid"] in visti:
            raise ValueError(f"qid duplicato: {q['qid']}")
        visti.add(q["qid"])
    return domande


def carica_documenti(split: str, ids: set[str]) -> dict[str, Documento]:
    """Testo e lingua dei documenti delle basi dello split (``documents.csv`` + ``data/extracted``)."""
    righe: dict[str, dict] = {}
    with DOCUMENTI.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["doc_id"] in ids:
                righe.setdefault(r["doc_id"], r)
    mancanti = sorted(ids - set(righe))
    if mancanti:
        raise ValueError(
            f"documenti delle basi assenti da documents.csv: {mancanti[:5]} ({len(mancanti)})"
        )
    out: dict[str, Documento] = {}
    for doc in sorted(ids):
        r = righe[doc]
        if r["split"] != split:
            raise ValueError(f"{doc} e' nello split {r['split']!r}, non in {split!r}")
        if r["lingua"] not in V2.LINGUE:
            raise ValueError(f"lingua {r['lingua']!r} non gestita: {doc}")
        p = ESTRATTI / doc / "text.txt"
        if not p.is_file():
            raise FileNotFoundError(f"testo estratto mancante per {doc}: {p}")
        out[doc] = Documento(doc, r["lingua"], p.read_text("utf-8"))
    return out


def gate_test(a: argparse.Namespace) -> str | None:
    if a.split == SPLIT_SIGILLATO and not a.confermo_test_sigillato:
        return "il test e' sigillato: serve --confermo-test-sigillato (il test non si apre prima del gate G3)"
    return None


# ------------------------------------------------------------------------------------ prompt

_SISTEMA = {
    "concorrente": {
        "it": (
            "Ricevi una DOMANDA e un BRANO tratto da un documento. Il brano contiene anche la risposta alla domanda "
            "(la stessa informazione sulla stessa entità, non solo un tema correlato)? Rispondi 'si' se il brano dà la "
            "risposta completa; 'parziale' se ne dà solo una parte o un fatto molto vicino ma non identico; 'no' "
            'altrimenti. Rispondi SOLO con JSON: {"risposta": "si"|"no"|"parziale", "motivo": <breve>}.'
        ),
        "en": (
            "You receive a QUESTION and a PASSAGE from a document. Does this passage also contain the answer to the "
            "question (the same information about the same entity, not merely a related topic)? Answer 'si' if the "
            "passage gives the complete answer; 'parziale' if it gives only part of it or a very close but not identical "
            'fact; \'no\' otherwise. Output ONLY JSON: {"risposta": "si"|"no"|"parziale", "motivo": <breve>}.'
        ),
    },
    "qualita": {
        "it": (
            "Ricevi una DOMANDA di test per un sistema di ricerca documentale e la CITAZIONE (o le citazioni) da cui "
            "dovrebbe venire la risposta. Valuta: 'risponde' = la citazione contiene davvero la risposta alla domanda "
            "('si' o 'no'); 'naturale' = quanto la domanda suona come una domanda che una persona reale farebbe, da 1 "
            "(innaturale) a 5 (naturalissima); 'ambigua' = la domanda ammette altre interpretazioni ragionevoli con "
            'risposte diverse (\'si\' o \'no\'). Rispondi SOLO con JSON: {"risponde": "si"|"no", "naturale": 1-5, '
            '"ambigua": "si"|"no", "nota": <breve>}.'
        ),
        "en": (
            "You receive a test QUESTION for a document search system and the QUOTE (or quotes) the answer should come "
            "from. Assess: 'risponde' = the quote really contains the answer to the question ('si' or 'no'); "
            "'naturale' = how much the question sounds like one a real person would ask, from 1 (unnatural) to 5 (very "
            "natural); 'ambigua' = the question admits other reasonable interpretations with different answers ('si' or "
            '\'no\'). Output ONLY JSON: {"risponde": "si"|"no", "naturale": 1-5, "ambigua": "si"|"no", '
            '"nota": <brief>}.'
        ),
    },
    "multihop": {
        "it": (
            "Ricevi una DOMANDA e due CITAZIONI, A e B, dallo stesso documento. Valuta: 'serve_a' = la domanda NON si può "
            "rispondere senza la citazione A ('si' o 'no'); 'serve_b' = la domanda NON si può rispondere senza la "
            "citazione B ('si' o 'no'); 'coerente' = è UNA sola domanda coerente che una persona reale farebbe, non due "
            "domande unite da 'e' ('si' o 'no'); 'risposta_completa' = le due citazioni insieme contengono tutta la "
            'risposta (\'si\' o \'no\'). Rispondi SOLO con JSON: {"serve_a": "si"|"no", "serve_b": "si"|"no", '
            '"coerente": "si"|"no", "risposta_completa": "si"|"no", "nota": <breve>}.'
        ),
        "en": (
            "You receive a QUESTION and two QUOTES, A and B, from the same document. Assess: 'serve_a' = the question "
            "CANNOT be answered without quote A ('si' or 'no'); 'serve_b' = the question CANNOT be answered without quote "
            "B ('si' or 'no'); 'coerente' = it is ONE coherent question that a real person would ask, not two questions "
            "joined by 'and' ('si' or 'no'); 'risposta_completa' = the two quotes together contain the whole answer "
            '(\'si\' or \'no\'). Output ONLY JSON: {"serve_a": "si"|"no", "serve_b": "si"|"no", "coerente": '
            '"si"|"no", "risposta_completa": "si"|"no", "nota": <brief>}.'
        ),
    },
}


def _prompt(tipo: str, lingua: str, utente: str) -> str:
    sistema = _SISTEMA[tipo]["it" if lingua == "it" else "en"]
    return sistema + "\n\n" + utente


def prompt_concorrente(domanda: str, passaggio: str, lingua: str) -> str:
    return _prompt(
        "concorrente",
        lingua,
        f"DOMANDA / QUESTION: {domanda}\n\nBRANO / PASSAGE:\n{passaggio}",
    )


# Note del giudizio di qualita' per le forme p5s che lo richiedono (le altre domande non hanno nota: i loro prompt, e
# quindi le loro chiavi di cache, restano quelli di prima).
_NOTA_FORMA = {
    ("con_nome", "it"): (
        "NOTA: la domanda nomina di proposito il documento o l'emittente di origine; non e' un difetto e non la rende "
        "ambigua per questo."
    ),
    ("con_nome", "en"): (
        "NOTE: the question deliberately names the source document or issuer; that is not a flaw and does not make "
        "it ambiguous by itself."
    ),
    ("richiesta", "it"): (
        "NOTA: questa e' una richiesta di ricerca (istruzione rivolta a un assistente), non una domanda: giudica "
        "'naturale' come richiesta, e 'risponde' = la citazione e' il passaggio che la richiesta chiede di trovare."
    ),
    ("richiesta", "en"): (
        "NOTE: this is a search request (an instruction to an assistant), not a question: judge 'naturale' as a "
        "request, and 'risponde' = the quote is the passage the request asks to find."
    ),
    ("preambolo", "it"): (
        "NOTA: il messaggio ha un contesto iniziale con dettagli di sfondo che possono non stare nella citazione: "
        "giudica 'risponde' solo sulla richiesta finale, e 'ambigua' solo se la richiesta finale ammette risposte "
        "diverse."
    ),
    ("preambolo", "en"): (
        "NOTE: the message opens with background context whose details may not be in the quote: judge 'risponde' on "
        "the final request only, and 'ambigua' only if the final request admits different answers."
    ),
}


def _nota_forma(q: dict) -> str:
    chiave = q.get("variante") if q.get("variante") == "con_nome" else q.get("forma")
    return _NOTA_FORMA.get((chiave, "it" if q["lingua"] == "it" else "en"), "")


def _blocco_qualita(q: dict) -> str:
    """Domanda e citazione (o citazioni, o intestazione di colonna) del giudizio di qualita'."""
    if q["type"] == "multihop2":
        a, b = q["answer_texts"]
        citazioni = f"CITAZIONE A / QUOTE A: {a}\nCITAZIONE B / QUOTE B: {b}"
    else:
        citazioni = f"CITAZIONE / QUOTE: {q['answer_texts'][0]}"
        if q["type"] == "tabella" and q.get("header_text"):
            citazioni += (
                f"\nINTESTAZIONE DI COLONNA / COLUMN HEADER (solo contesto): {q['header_text']}"
            )
    nota = _nota_forma(q)
    return f"DOMANDA / QUESTION: {q['question']}\n{citazioni}" + (f"\n{nota}" if nota else "")


def prompt_qualita(q: dict) -> str:
    return _prompt("qualita", q["lingua"], _blocco_qualita(q))


# Giudizio per gruppi (--batch-giudizi N). Le definizioni sono quelle del prompt singolo, copiate parola per parola:
# il test verifica che siano sottostringhe di _SISTEMA["qualita"].
_DEF_QUALITA = {
    "it": (
        "'risponde' = la citazione contiene davvero la risposta alla domanda ('si' o 'no'); 'naturale' = quanto la "
        "domanda suona come una domanda che una persona reale farebbe, da 1 (innaturale) a 5 (naturalissima); "
        "'ambigua' = la domanda ammette altre interpretazioni ragionevoli con risposte diverse ('si' o 'no')."
    ),
    "en": (
        "'risponde' = the quote really contains the answer to the question ('si' or 'no'); 'naturale' = how much "
        "the question sounds like one a real person would ask, from 1 (unnatural) to 5 (very natural); 'ambigua' = "
        "the question admits other reasonable interpretations with different answers ('si' or 'no')."
    ),
}
_GRUPPO_INTRO = {
    "it": (
        "Ricevi {n} coppie numerate da 1 a {n}. Ogni coppia contiene una DOMANDA di test per un sistema di ricerca "
        "documentale e la CITAZIONE (o le citazioni) da cui dovrebbe venire la risposta. Giudica OGNI coppia "
        "INDIPENDENTEMENTE dalle altre: non confrontarle tra loro e non usare il giudizio di una coppia per un'altra. "
        "Per ogni coppia valuta: {criteri}"
    ),
    "en": (
        "You receive {n} numbered pairs, from 1 to {n}. Each pair contains a test QUESTION for a document search "
        "system and the QUOTE (or quotes) the answer should come from. Judge EACH pair INDEPENDENTLY of the others: "
        "do not compare them and do not use the judgement of one pair for another. For each pair assess: {criteri}"
    ),
}
_GRUPPO_OUTPUT = {
    "it": (
        'Rispondi SOLO con una lista JSON di {n} oggetti, uno per coppia, nell\'ordine: [{{"n": 1, "risponde": '
        '"si"|"no", "naturale": 1-5, "ambigua": "si"|"no", "nota": <breve>}}, ...]. Il campo "n" e\' il '
        "numero della coppia (da 1 a {n})."
    ),
    "en": (
        'Output ONLY a JSON list of {n} objects, one per pair, in order: [{{"n": 1, "risponde": "si"|"no", '
        '"naturale": 1-5, "ambigua": "si"|"no", "nota": <brief>}}, ...]. The field "n" is the pair number '
        "(from 1 to {n})."
    ),
}


def prompt_gruppo(domande: list[dict]) -> str:
    """Un prompt per N coppie (domanda e citazione) numerate: una lista JSON di N giudizi, per indice."""
    n = len(domande)
    lingue = {"it" if q["lingua"] == "it" else "en" for q in domande}
    testi = [
        _GRUPPO_INTRO[lg].format(n=n, criteri=_DEF_QUALITA[lg])
        for lg in ("it", "en")
        if lg in lingue
    ]
    testi.append(_GRUPPO_OUTPUT["it" if "it" in lingue else "en"].format(n=n))
    coppie = [f"COPPIA {i} / PAIR {i}\n{_blocco_qualita(q)}" for i, q in enumerate(domande, 1)]
    return "\n\n".join(testi) + "\n\n" + "\n\n".join(coppie)


def prompt_multihop(q: dict) -> str:
    a, b = q["answer_texts"]
    return _prompt(
        "multihop",
        q["lingua"],
        f"DOMANDA / QUESTION: {q['question']}\nCITAZIONE A / QUOTE A: {a}\nCITAZIONE B / QUOTE B: {b}",
    )


# ----------------------------------------------------------------------------------- lettori

_RISPOSTA = {
    "si": "si",
    "yes": "si",
    "no": "no",
    "parziale": "parziale",
    "partial": "parziale",
    "in parte": "parziale",
    "parzialmente": "parziale",
}
_SINO = {"si": "si", "yes": "si", "no": "no"}
CAMPI_MULTI = ("serve_a", "serve_b", "coerente", "risposta_completa")


def _forma(s: str) -> str:
    """Minuscolo, senza accenti: "Sì" e "si" sono la stessa risposta."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).strip().lower()


def _esito(v: object, ammessi: dict[str, str]) -> str | None:
    if not isinstance(v, str):
        return None
    return ammessi.get(_forma(v))


def _intero_1_5(v: object) -> int | None:
    try:
        n = round(float(v))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 5 else None


def _breve(v: object) -> str:
    return str(v or "").strip()[:300]


def leggi_concorrente(output: str) -> dict | None:
    obj = synth.estrai_json(output)
    giudizio = _esito(obj.get("risposta"), _RISPOSTA) if obj else None
    if giudizio is None:
        return None
    return {"giudizio": giudizio, "motivo": _breve(obj.get("motivo"))}


def _qualita_da_obj(obj: dict) -> dict | None:
    risponde = _esito(obj.get("risponde"), _SINO)
    ambigua = _esito(obj.get("ambigua"), _SINO)
    naturale = _intero_1_5(obj.get("naturale"))
    if risponde is None or ambigua is None or naturale is None:
        return None
    return {
        "risponde": risponde,
        "naturale": naturale,
        "ambigua": ambigua,
        "nota": _breve(obj.get("nota")),
    }


def leggi_qualita(output: str) -> dict | None:
    obj = synth.estrai_json(output)
    if obj is None:
        return None
    return _qualita_da_obj(obj)


def leggi_multihop(output: str) -> dict | None:
    obj = synth.estrai_json(output)
    if obj is None:
        return None
    esiti = {c: _esito(obj.get(c), _SINO) for c in CAMPI_MULTI}
    if any(v is None for v in esiti.values()):
        return None
    return {**esiti, "nota": _breve(obj.get("nota"))}


LETTORI = {"concorrente": leggi_concorrente, "qualita": leggi_qualita, "multihop": leggi_multihop}


def tipo_compito(tid: str) -> str:
    """Tipo del compito dal prefisso dell'id (``qualita-<hash>_V``)."""
    return tid.split("_")[0].split("-")[0]


def valida_compito(tid: str, output: str) -> bool:
    """Uscita interpretabile per il tipo del compito (il runner la usa per il tasso di fallimento)."""
    return LETTORI[tipo_compito(tid)](output) is not None


def _valida_qualunque(testo: str) -> bool:
    """Per la guardia sul 429: un'uscita che e' un giudizio valido non e' un messaggio di quota."""
    return any(lettore(testo) is not None for lettore in LETTORI.values())


def _estrai_lista(testo: str | None) -> list | None:
    """La prima lista JSON della risposta (anche in un blocco di codice o dopo del testo); None se non c'e'."""
    if not testo:
        return None
    t = re.sub(r"<think>.*?</think>", "", testo, flags=re.DOTALL).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    inizio = t.find("[")
    if inizio == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[inizio:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, list) else None


def _indice(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def leggi_gruppo(output: str | None, n: int) -> dict[int, dict] | None:
    """Giudizi di un gruppo di ``n`` coppie: ``{indice (1..n): giudizio}`` per gli elementi letti. Un elemento con campi
    illeggibili o un indice mancante non compare (non si indovina). None se l'uscita non e' una lista JSON, o se ha un
    indice fuori da 1..n o ripetuto: il gruppo non si legge affatto (l'indice e' la sola prova della coppia giudicata)."""
    lista = _estrai_lista(output)
    if lista is None:
        return None
    indici: list[int] = []
    for el in lista:
        i = _indice(el.get("n")) if isinstance(el, dict) else None
        if i is None or not 1 <= i <= n:
            return None
        indici.append(i)
    if len(set(indici)) != len(indici):
        return None
    letti: dict[int, dict] = {}
    for el, i in zip(lista, indici, strict=True):
        giudizio = _qualita_da_obj(el)
        if giudizio is not None:
            letti[i] = giudizio
    return letti


def _valida_qualunque_gruppi(testo: str) -> bool:
    """Come ``_valida_qualunque``, e in piu' una lista con almeno un giudizio di qualita' letto (uscita di un gruppo)."""
    if _valida_qualunque(testo):
        return True
    lista = _estrai_lista(testo)
    return bool(lista) and any(
        isinstance(el, dict) and _qualita_da_obj(el) is not None for el in lista
    )


# ---------------------------------------------------------------------------------- deterministico


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def duplicati(
    attive: list[dict], basi: list[dict], docs: dict[str, Documento]
) -> dict[str, list[str]]:
    """Per domanda: i documenti (diversi dal proprio) di una base che contiene il suo documento e che contengono una
    citazione oro normalizzata."""
    testi = {d: _norm(D.testo_indicizzabile(doc.testo)) for d, doc in docs.items()}
    out: dict[str, list[str]] = {}
    for q in attive:
        vicini = sorted(
            {d for b in basi if q["doc_id"] in b["doc_ids"] for d in b["doc_ids"]} - {q["doc_id"]}
        )
        citazioni = [_norm(c) for c in q["answer_texts"]]
        out[q["qid"]] = [d for d in vicini if any(c and c in testi[d] for c in citazioni)]
    return out


# ------------------------------------------------------------------------------- concorrenti


def candidati(
    attive: list[dict], docs: dict[str, Documento], token: int, top: int
) -> tuple[list[dict], dict]:
    """Finestre concorrenti per domanda: top-``top`` BM25 per passata (lingua della domanda; lingua alternativa con
    ``question_alt``), di documenti diversi dal proprio e senza finestre d'indice. Si tengono quelle sopra la mediana
    globale. Ritorna (candidati ordinati per punteggio, statistiche)."""
    dimensione = D.caratteri_da_token(token)
    indici: dict[str, D.IndiceFinestre] = {}
    id_doc: dict[str, np.ndarray] = {}
    da_escludere: dict[str, np.ndarray] = {}
    for lg in V2.LINGUE:
        per_doc = {
            d.doc_id: (d.testo, D.finestre_testo(d.testo, dimensione))
            for d in docs.values()
            if d.lingua == lg
        }
        if not per_doc:
            continue
        ind = D.IndiceFinestre.costruisci(per_doc, lg)
        indici[lg] = ind
        id_doc[lg] = np.asarray(ind.doc_ids)
        da_escludere[lg] = np.array([synth.finestra_di_indice(t) for t in ind.testi], dtype=bool)

    tutti: list[dict] = []
    for q in attive:
        passate = [
            ("lingua", q["lingua"], q["question"]),
            ("alt", V2.ALTRA_LINGUA[q["lingua"]], q.get("question_alt") or ""),  # p5s: nessuna traduzione
        ]
        for nome, lg, testo_q in passate:
            if lg not in indici or not testo_q.strip():
                continue
            ind = indici[lg]
            punt = ind.punteggi(testo_q).astype(np.float64)
            punt[(id_doc[lg] == q["doc_id"]) | da_escludere[lg]] = -np.inf
            for i in np.argsort(-punt, kind="stable")[:top]:
                if not np.isfinite(punt[i]) or punt[i] <= 0:
                    break
                tutti.append(
                    {
                        "qid": q["qid"],
                        "passata": nome,
                        "lingua_query": lg,
                        "query": testo_q,
                        "doc_id": ind.doc_ids[i],
                        "finestra": [int(ind.estremi[i][0]), int(ind.estremi[i][1])],
                        "punteggio": round(float(punt[i]), 6),
                        "testo": ind.testi[i],
                    }
                )
    soglia = float(np.median([c["punteggio"] for c in tutti])) if tutti else 0.0
    tenuti = sorted((c for c in tutti if c["punteggio"] > soglia), key=lambda c: -c["punteggio"])
    per_passata = {}
    for nome in ("lingua", "alt"):
        punteggi = [c["punteggio"] for c in tutti if c["passata"] == nome]
        per_passata[nome] = {
            "top": len(punteggi),
            "mediana": round(float(np.median(punteggi)), 4) if punteggi else None,
            "sopra_mediana_globale": sum(1 for c in tenuti if c["passata"] == nome),
        }
    stat = {
        "finestra_token": token,
        "finestra_caratteri": dimensione,
        "top_per_passata": top,
        "finestre_per_lingua": {lg: len(ind) for lg, ind in indici.items()},
        "finestre_d_indice_escluse": {lg: int(m.sum()) for lg, m in da_escludere.items()},
        "candidati_top": len(tutti),
        "mediana_globale": round(soglia, 4),
        "coppie_tenute": len(tenuti),
        "per_passata": per_passata,
    }
    return tenuti, stat


# ----------------------------------------------------------------------------------- piano


def _compito(tipo: str, prompt: str, *parti: str) -> dict:
    """Compito agentflow (solo le chiavi che il runner usa). L'id ha un solo ``_`` e prefisso unico."""
    h = hashlib.sha256("|".join((tipo, *parti)).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"{tipo}-{h}_V",
        "prompt": prompt,
        "model": MODELLO,
        "thinking": THINKING,
        "tools": ["none"],
        "timeout": TIMEOUT_S,
        "retries": 0,
    }


def costruisci_piano(
    domande: list[dict],
    basi: list[dict],
    docs: dict[str, Documento],
    *,
    split: str,
    token: int,
    top: int,
) -> tuple[list[dict], dict]:
    """(compiti per Luna, piano). Nessuna chiamata. Le domande senza base non producono compiti."""
    dup = duplicati(
        [q for q in domande if any(q["doc_id"] in b["doc_ids"] for b in basi)], basi, docs
    )
    attive = [q for q in domande if q["qid"] in dup]
    cand, stat_c = candidati(attive, docs, token, top)

    compiti: list[dict] = []
    piano_dom: dict[str, dict] = {}
    for q in domande:
        basi_q = [b["id"] for b in basi if q["doc_id"] in b["doc_ids"]]
        p = {
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "basi": basi_q,
            "duplicato_in": dup.get(q["qid"], []),
            "qualita": None,
            "multihop": None,
        }
        if basi_q:
            t = _compito("qualita", prompt_qualita(q), q["qid"])
            compiti.append(t)
            p["qualita"] = t["id"]
            if q["type"] == "multihop2":
                t = _compito("multihop", prompt_multihop(q), q["qid"])
                compiti.append(t)
                p["multihop"] = t["id"]
        piano_dom[q["qid"]] = p

    piano_conc: dict[str, list[dict]] = {qid: [] for qid in piano_dom}
    for c in cand:  # gia' in ordine di punteggio decrescente
        a, b = c["finestra"]
        t = _compito(
            "concorrente",
            prompt_concorrente(c["query"], c["testo"], c["lingua_query"]),
            c["qid"],
            c["passata"],
            c["doc_id"],
            str(a),
            str(b),
        )
        compiti.append(t)
        piano_conc[c["qid"]].append(
            {
                "id": t["id"],
                "doc_id": c["doc_id"],
                "passata": c["passata"],
                "lingua_query": c["lingua_query"],
                "finestra": c["finestra"],
                "punteggio": c["punteggio"],
            }
        )

    per_tipo = Counter(t["id"].split("-")[0] for t in compiti)
    piano = {
        "versione": VERSIONE,
        "split": split,
        "basi": basi,
        "domande": piano_dom,
        "concorrenti": piano_conc,
        "statistiche": {
            "domande": {
                "totale": len(domande),
                "con_base": len(attive),
                "senza_base": len(domande) - len(attive),
                "per_tipo": dict(Counter(q["type"] for q in domande)),
                "con_duplicato": sum(1 for v in dup.values() if v),
                "coppie_duplicato": sum(len(v) for v in dup.values()),
            },
            "compiti": {
                "qualita": per_tipo["qualita"],
                "multihop": per_tipo["multihop"],
                "concorrente": per_tipo["concorrente"],
                "totale": len(compiti),
            },
            "concorrente": stat_c,
            "documenti": len(docs),
        },
    }
    return compiti, piano


def costruisci_piano_solo_qualita(
    domande: list[dict],
    *,
    split: str,
    batch: int = 1,
    cache: RR.Cache | None = None,
    gruppi_precedenti: list[list[str]] | None = None,
) -> tuple[list[dict], dict]:
    """(compiti, piano) in modalita' solo-qualita: un compito ``qualita`` per domanda, nessuna base, nessun testo
    di documento letto, nessun duplicato, concorrente o multihop. Nessuna chiamata.

    Con ``batch`` > 1 si aggiungono i compiti ``gruppo``: le domande senza giudizio singolo in ``cache`` si
    raggruppano in blocchi di ``batch``, per qid (l'ultimo piu' corto). I singoli restano nei compiti: il piano li
    cita e il runner li serve dalla cache, e su di essi ripiegano le domande dei gruppi non letti. ``gruppi_precedenti``
    (i gruppi di un piano gia' scritto allo stesso batch): quelli con tutte le domande ancora presenti si conservano
    tali e quali, cosi' una nuova preparazione non rigiudica.
    """
    compiti: list[dict] = []
    piano_dom: dict[str, dict] = {}
    for q in domande:
        t = _compito("qualita", prompt_qualita(q), q["qid"])
        compiti.append(t)
        piano_dom[q["qid"]] = {
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "basi": [],
            "duplicato_in": None,  # non calcolato in questa modalita'
            "qualita": t["id"],
            "multihop": None,
        }
    piano = {
        "versione": VERSIONE,
        "modalita": MODALITA_SOLO,
        "split": split,
        "basi": [],
        "domande": piano_dom,
        "concorrenti": {qid: [] for qid in piano_dom},
        "statistiche": {
            "domande": {
                "totale": len(domande),
                "per_tipo": dict(Counter(q["type"] for q in domande)),
            },
            "compiti": {
                "qualita": len(compiti),
                "multihop": 0,
                "concorrente": 0,
                "totale": len(compiti),
            },
            "concorrente": None,
            "documenti": 0,
        },
    }
    if batch > 1:
        compiti_gruppo, gruppi, stat = _piano_gruppi(
            domande, piano_dom, batch, cache, gruppi_precedenti or []
        )
        compiti.extend(compiti_gruppo)
        piano["batch_giudizi"] = batch
        piano["gruppi"] = gruppi
        piano["statistiche"]["compiti"] = {
            "qualita": 0,
            "multihop": 0,
            "concorrente": 0,
            "gruppo": len(gruppi),
            "totale": len(gruppi),
        }
        piano["statistiche"]["batch"] = stat
    return compiti, piano


def _piano_gruppi(
    domande: list[dict],
    piano_dom: dict[str, dict],
    batch: int,
    cache: RR.Cache | None,
    precedenti: list[list[str]],
) -> tuple[list[dict], list[dict], dict]:
    """Compiti ``gruppo``, gruppi del piano e statistiche. Imposta ``gruppo`` (None o id/posizione) in ``piano_dom``."""
    presenti = {q["qid"]: q for q in domande}
    conservati: list[list[str]] = []
    usati: set[str] = set()
    for g in precedenti:
        if all(qid in presenti for qid in g) and not usati & set(g):
            conservati.append(list(g))
            usati |= set(g)
    gia = {
        qid
        for qid, q in presenti.items()
        if qid not in usati
        and cache is not None
        and cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_qualita(q))) is not None
    }
    pool = sorted(qid for qid in presenti if qid not in usati and qid not in gia)
    nuovi = [pool[i : i + batch] for i in range(0, len(pool), batch)]
    ordinati = sorted(conservati + nuovi, key=lambda g: g[0])
    for p in piano_dom.values():
        p["gruppo"] = None
    compiti: list[dict] = []
    gruppi: list[dict] = []
    for g in ordinati:
        t = _compito("gruppo", prompt_gruppo([presenti[qid] for qid in g]), *g)
        compiti.append(t)
        gruppi.append({"id": t["id"], "qids": g, "n": len(g)})
        for pos, qid in enumerate(g):
            piano_dom[qid]["gruppo"] = {"id": t["id"], "pos": pos, "n": len(g)}
    stat = {
        "batch_giudizi": batch,
        "gruppi": len(gruppi),
        "domande_nei_gruppi": sum(len(g) for g in ordinati),
        "gruppi_conservati": len(conservati),
        "domande_gia_in_cache": len(gia),
        "ultimo_gruppo": len(ordinati[-1]) if ordinati else 0,
    }
    return compiti, gruppi, stat


# ------------------------------------------------------------------------------ validita'


def valuta(
    tipo: str,
    basi_q: list[dict],
    duplicato_in: list[str],
    doc_domanda: str,
    concorrenti: list[dict],
    qualita: dict | None,
    multi: dict | None,
) -> dict:
    """Validita' di una domanda in ciascuna base che contiene il suo documento.

    ``True`` = valida; ``False`` = un controllo fallisce; ``None`` = nessun fallimento noto ma un giudizio manca.
    Ritorna ``valida_in_basi``, ``motivi_domanda`` (per la domanda, valgono per tutte le basi) e ``motivi_base``.
    """
    motivi_dom: list[str] = []
    attesa_dom = False
    if qualita is None:
        attesa_dom = True
    else:
        if qualita["risponde"] != "si":
            motivi_dom.append("qualita:non_risponde")
        if qualita["ambigua"] != "no":
            motivi_dom.append("qualita:ambigua")
        if qualita["naturale"] < NATURALE_MINIMA:
            motivi_dom.append("qualita:naturale_bassa")
    if tipo == "multihop2":
        if multi is None:
            attesa_dom = True
        else:
            for campo, motivo in (
                ("serve_a", "multi:non_serve_a"),
                ("serve_b", "multi:non_serve_b"),
                ("coerente", "multi:non_coerente"),
                ("risposta_completa", "multi:risposta_incompleta"),
            ):
                if multi[campo] != "si":
                    motivi_dom.append(motivo)

    valida: dict[str, bool | None] = {}
    motivi_base: dict[str, list[str]] = {}
    for b in basi_q:
        altri = set(b["doc_ids"]) - {doc_domanda}
        motivi_b: list[str] = []
        attesa_b = attesa_dom
        if set(duplicato_in) & altri:
            motivi_b.append("duplicato_in_base")
        for c in concorrenti:
            if c["doc_id"] not in altri:
                continue
            giudizio = c["giudizio"]
            if giudizio is None:
                attesa_b = True
            elif giudizio == "si":
                motivi_b.append("concorrente:si")
            elif giudizio == "parziale" and b["regime"] in REGIMI_PARZIALE_CONTA:
                motivi_b.append("concorrente:parziale")
        if motivi_dom or motivi_b:
            valida[b["id"]] = False
        else:
            valida[b["id"]] = None if attesa_b else True
        if motivi_b:
            motivi_base[b["id"]] = motivi_b
    return {"valida_in_basi": valida, "motivi_domanda": motivi_dom, "motivi_base": motivi_base}


def _lettura(
    cache: RR.Cache, prompt_di: dict[str, str], tid: str, tipo: str, conta: Counter
) -> dict | None:
    """Il giudizio letto dalla cache per il compito ``tid`` (None se manca o non si legge); conta le letture."""
    if tid not in prompt_di:
        raise ValueError(
            f"compito {tid} nel piano ma non in compiti.jsonl: piano e compiti non coincidono"
        )
    out = cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_di[tid]))
    if out is None:
        conta[f"{tipo}:mancante"] += 1
        return None
    letto = LETTORI[tipo](out)
    conta[f"{tipo}:{'letto' if letto is not None else 'illeggibile'}"] += 1
    return letto


def _prompt_di(compiti: list[dict]) -> dict[str, str]:
    return {t["id"]: t["prompt"] for t in compiti}


def _da_gruppo(cache: RR.Cache, prompt_di: dict[str, str], piano: dict, qid: str) -> dict | None:
    """Il giudizio di ``qid`` dal suo gruppo in cache: il proprio elemento, se l'uscita del gruppo si legge."""
    g = piano["domande"][qid].get("gruppo")
    if g is None:
        return None
    if g["id"] not in prompt_di:
        raise ValueError(
            f"gruppo {g['id']} nel piano ma non in compiti.jsonl: piano e compiti non coincidono"
        )
    out = cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_di[g["id"]]))
    letti = None if out is None else leggi_gruppo(out, g["n"])
    return None if letti is None else letti.get(g["pos"] + 1)


def _giudizio_qualita(
    cache: RR.Cache, prompt_di: dict[str, str], piano: dict, qid: str, conta: Counter
) -> dict | None:
    """Il giudizio di qualita' di ``qid``: il singolo in cache (anche se non si legge, come sempre) oppure, per le
    domande dei gruppi, l'elemento del gruppo. None se manca."""
    p = piano["domande"][qid]
    if p.get("gruppo") is None or (
        cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_di[p["qualita"]])) is not None
    ):
        return _lettura(cache, prompt_di, p["qualita"], "qualita", conta)
    letto = _da_gruppo(cache, prompt_di, piano, qid)
    if letto is None:
        conta["qualita:mancante"] += 1
        return None
    conta["qualita:letto"] += 1
    conta["qualita:da_gruppo"] += 1
    return letto


def _da_ripiegare(cache: RR.Cache, compiti: list[dict], piano: dict) -> list[dict]:
    """I compiti singoli delle domande senza giudizio: ne' un singolo in cache ne' un elemento valido del gruppo."""
    prompt_di = _prompt_di(compiti)
    per_id = {t["id"]: t for t in compiti}
    out: list[dict] = []
    for qid, p in piano["domande"].items():
        if cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_di[p["qualita"]])) is not None:
            continue
        if _da_gruppo(cache, prompt_di, piano, qid) is not None:
            continue
        out.append(per_id[p["qualita"]])
    return out


def _statistiche_batch(cache: RR.Cache, compiti: list[dict], piano: dict) -> dict:
    """Esito dei gruppi (ok, invalidi, mancanti) e domande ripiegate sul singolo. Vuoto nel batch 1."""
    if piano.get("batch_giudizi", 1) <= 1:
        return {}
    prompt_di = _prompt_di(compiti)
    ok = invalidi = mancanti = ripiegate = giudicate = 0
    for g in piano["gruppi"]:
        out = cache.get(RR.chiave_cache(MODELLO, THINKING, prompt_di[g["id"]]))
        letti = None if out is None else leggi_gruppo(out, g["n"])
        if (
            out is None
        ):  # non chiamato o in errore: le sue domande vanno sul singolo, come fa 'esegui'
            mancanti += 1
        elif letti is not None and len(letti) == g["n"]:
            ok += 1
        else:
            invalidi += 1
        # ripiegate = le domande senza elemento valido nel gruppo (stesso criterio di _da_ripiegare)
        for qid in g["qids"]:
            if letti is not None and piano["domande"][qid]["gruppo"]["pos"] + 1 in letti:
                continue
            ripiegate += 1
            chiave = RR.chiave_cache(MODELLO, THINKING, prompt_di[piano["domande"][qid]["qualita"]])
            if cache.get(chiave) is not None:
                giudicate += 1
    return {
        "batch": {
            "gruppi": {
                "totali": len(piano["gruppi"]),
                "ok": ok,
                "invalidi": invalidi,
                "mancanti": mancanti,
            },
            "domande_ripiegate_sul_singolo": ripiegate,
            "di_cui_giudicate_dal_singolo": giudicate,
        }
    }


def _campi_forma(q: dict) -> dict:
    """``forma``, ``pair_id`` e ``variante`` della domanda p5s, se ci sono (per p4 e p4t: nessun campo in piu')."""
    return {k: q[k] for k in ("forma", "pair_id", "variante") if k in q}


def righe_valide(
    domande: list[dict], piano: dict, prompt_di: dict[str, str], cache: RR.Cache
) -> tuple[list[dict], dict]:
    """Una riga per domanda (``valide.jsonl``) dalla cache e dal piano. Un giudizio non letto (mancante o non
    interpretabile) resta ``None``. Ritorna (righe, conteggi delle letture)."""
    conta: Counter = Counter()

    def lettura(tid: str, tipo: str) -> dict | None:
        return _lettura(cache, prompt_di, tid, tipo, conta)

    righe = []
    for q in domande:
        p = piano["domande"][q["qid"]]
        base_riga = {
            "qid": q["qid"],
            "split": piano["split"],
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "question": q["question"],
            "question_alt": q.get("question_alt"),  # p5s: assente
            "answer_texts": q["answer_texts"],
            "duplicato_in": p["duplicato_in"],
            **_campi_forma(q),
        }
        if not p["basi"]:
            righe.append(
                {
                    **base_riga,
                    "concorrenti": [],
                    "qualita": None,
                    "multihop": None,
                    "motivi_domanda": [],
                    "valida_in_basi": {},
                    "motivi_base": {},
                }
            )
            continue
        qualita = lettura(p["qualita"], "qualita")
        multi = lettura(p["multihop"], "multihop") if p["multihop"] else None
        conc = []
        for c in piano["concorrenti"].get(q["qid"], []):
            letto = lettura(c["id"], "concorrente")
            conc.append(
                {
                    "doc_id": c["doc_id"],
                    "giudizio": letto["giudizio"] if letto else None,
                    "motivo": letto["motivo"] if letto else None,
                    "passata": c["passata"],
                    "lingua_query": c["lingua_query"],
                    "punteggio": c["punteggio"],
                    "finestra": c["finestra"],
                }
            )
        basi_q = [b for b in piano["basi"] if b["id"] in p["basi"]]
        esito = valuta(q["type"], basi_q, p["duplicato_in"], q["doc_id"], conc, qualita, multi)
        righe.append(
            {**base_riga, "concorrenti": conc, "qualita": qualita, "multihop": multi, **esito}
        )
    return righe, dict(conta)


def righe_solo_qualita(
    domande: list[dict], piano: dict, prompt_di: dict[str, str], cache: RR.Cache
) -> tuple[list[dict], dict]:
    """Una riga per domanda in modalita' solo-qualita, nell'ordine dei file. ``qualita`` letto o ``None``; ``valida``
    = risponde 'si' e ambigua non 'si', ``None`` se il giudizio manca o non si legge. Ritorna (righe, letture)."""
    conta: Counter = Counter()
    righe = []
    for q in domande:
        letto = _giudizio_qualita(cache, prompt_di, piano, q["qid"], conta)
        righe.append(
            {
                "qid": q["qid"],
                "split": piano["split"],
                "doc_id": q["doc_id"],
                "type": q["type"],
                "lingua": q["lingua"],
                "question": q["question"],
                "question_alt": q.get("question_alt"),  # p5s: assente
                "answer_texts": q["answer_texts"],
                **_campi_forma(q),
                "qualita": letto,
                "valida": (
                    None
                    if letto is None
                    else letto["risponde"] == "si" and letto["ambigua"] != "si"
                ),
            }
        )
    return righe, dict(conta)


def riepilogo_solo_qualita(righe: list[dict], letture: dict | None = None) -> dict:
    """Riepilogo di ``valide.jsonl`` in modalita' solo-qualita: validita' per tipo, motivi, distribuzione di naturale."""
    per_tipo: dict[str, dict] = {}
    motivi: Counter = Counter()
    naturale: Counter = Counter()
    letti = 0
    for r in righe:
        cella = per_tipo.setdefault(
            r["type"], {"totale": 0, "valide": 0, "non_valide": 0, "in_attesa": 0}
        )
        cella["totale"] += 1
        chiave = (
            "valide"
            if r["valida"] is True
            else "non_valide"
            if r["valida"] is False
            else "in_attesa"
        )
        cella[chiave] += 1
        q = r["qualita"]
        if q is None:
            continue
        letti += 1
        if q["risponde"] != "si":
            motivi["non_risponde"] += 1
        if q["ambigua"] != "no":
            motivi["ambigua"] += 1
        naturale[str(q["naturale"])] += 1
    out = {
        "modalita": MODALITA_SOLO,
        "domande": {"totale": len(righe), "per_tipo": dict(Counter(r["type"] for r in righe))},
        "valide": sum(1 for r in righe if r["valida"] is True),
        "non_valide": sum(1 for r in righe if r["valida"] is False),
        "in_attesa": sum(1 for r in righe if r["valida"] is None),
        "per_tipo": per_tipo,
        "motivi": dict(motivi.most_common()),
        "naturale": {k: naturale[k] for k in sorted(naturale)},
        "giudizi": {"qualita": {"letti": letti, "mancanti": len(righe) - letti}},
    }
    if any("forma" in r for r in righe):
        out["per_forma"] = _per_forma(righe, lambda r: r["valida"])
    if letture is not None:
        out["letture"] = letture
    return out


def _per_forma(righe: list[dict], valida_di) -> dict:
    """Totale, valide, non valide e in attesa per forma (e per variante della coppia): la regola di tenuta del pilota."""
    out: dict[str, dict] = {}
    for r in righe:
        if "forma" not in r:
            continue
        chiavi = [r["forma"]] + ([f"coppia:{r['variante']}"] if r.get("variante") else [])
        v = valida_di(r)
        for k in chiavi:
            cella = out.setdefault(k, {"totale": 0, "valide": 0, "non_valide": 0, "in_attesa": 0})
            cella["totale"] += 1
            cella["valide" if v is True else "non_valide" if v is False else "in_attesa"] += 1
    for cella in out.values():
        cella["quota_valide"] = round(cella["valide"] / cella["totale"], 4) if cella["totale"] else None
    return out


def riepilogo_di(righe: list[dict], piano: dict, letture: dict | None = None) -> dict:
    """Riepilogo nella modalita' del piano."""
    if piano.get("modalita") == MODALITA_SOLO:
        return riepilogo_solo_qualita(righe, letture)
    return riepilogo(righe, piano, letture)


def riepilogo(righe: list[dict], piano: dict, letture: dict | None = None) -> dict:
    """Validita' per tipo e regime di base, motivi di invalidita' piu' frequenti, giudizi mancanti."""
    regime = {b["id"]: b["regime"] for b in piano["basi"]}
    per_regime = {
        r: {
            "coppie": 0,
            "valide": 0,
            "non_valide": 0,
            "in_attesa": 0,
            "domande_valide_in_regime": 0,
            "per_tipo": {
                t: {"coppie": 0, "valide": 0, "non_valide": 0, "in_attesa": 0} for t in V2.TIPI
            },
        }
        for r in REGIMI
    }
    valide_in: dict[str, set[str]] = {r: set() for r in REGIMI}
    motivi_dom: Counter = Counter()
    motivi_base: Counter = Counter()
    valide_almeno_una = 0
    giudizi: dict[str, Counter] = {
        "qualita": Counter(),
        "multihop": Counter(),
        "concorrente": Counter(),
    }
    for riga in righe:
        motivi_dom.update(riga["motivi_domanda"])
        if not riga["valida_in_basi"]:  # senza base: nessun giudizio richiesto
            continue
        giudizi["qualita"]["letti" if riga["qualita"] is not None else "mancanti"] += 1
        if riga["type"] == "multihop2":
            giudizi["multihop"]["letti" if riga["multihop"] is not None else "mancanti"] += 1
        for c in riga["concorrenti"]:
            giudizi["concorrente"]["candidati"] += 1
            if c["giudizio"] is None:
                giudizi["concorrente"]["mancanti"] += 1
            else:
                giudizi["concorrente"][c["giudizio"]] += 1
        if any(v is True for v in riga["valida_in_basi"].values()):
            valide_almeno_una += 1
        for bid, v in riga["valida_in_basi"].items():
            r = regime[bid]
            t = riga["type"]
            cella = per_regime[r]
            cella["coppie"] += 1
            cella["per_tipo"][t]["coppie"] += 1
            chiave = "valide" if v is True else "non_valide" if v is False else "in_attesa"
            cella[chiave] += 1
            cella["per_tipo"][t][chiave] += 1
            if v is True:
                valide_in[r].add(riga["qid"])
        for ms in riga["motivi_base"].values():
            motivi_base.update(ms)
    for r in REGIMI:
        per_regime[r]["domande_valide_in_regime"] = len(valide_in[r])
    out = {
        "domande": {
            "totale": len(righe),
            "senza_base": sum(1 for x in righe if not x["valida_in_basi"]),
            "valide_in_almeno_una_base": valide_almeno_una,
            "per_tipo": dict(Counter(x["type"] for x in righe)),
        },
        "per_regime": per_regime,
        "motivi_domanda": dict(motivi_dom.most_common()),
        "motivi_base": dict(motivi_base.most_common()),
        "giudizi": {k: dict(v) for k, v in giudizi.items()},
    }
    if any("forma" in r for r in righe):
        out["per_forma"] = _per_forma(
            righe,
            lambda r: (
                None
                if not r["valida_in_basi"]
                else True
                if any(v is True for v in r["valida_in_basi"].values())
                else None
                if any(v is None for v in r["valida_in_basi"].values())
                else False
            ),
        )
    if letture is not None:
        out["letture"] = letture
    return out


# ------------------------------------------------------------------------------ cartella e run


def cartella_run(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{a.split}-p4-valida-{a.run}"


def _batch(a: argparse.Namespace) -> int:
    """Giudizi per chiamata (``--batch-giudizi``); 1 se il comando non ha il flag."""
    return int(getattr(a, "batch_giudizi", 1))


def parametri_bloccati(a: argparse.Namespace, domande: list[Path], basi: Path) -> dict:
    solo = bool(a.solo_qualita)
    out = {
        "versione": VERSIONE,
        "split": a.split,
        "solo_qualita": solo,
        "domande_sha256": [_sha256(p) for p in domande],  # uno per file, nell'ordine dato
        "domande_file": [str(p) for p in domande],  # solo per tracciare: non si confronta
        "basi_sha256": None if solo else _sha256(basi),  # in solo-qualita le basi non si leggono
        "token_concorrenza": a.token_concorrenza,
        "top": a.top,
        "modello": MODELLO,
        "thinking": THINKING,
    }
    if _batch(a) > 1:  # il batch 1 non si scrive: un run.json senza il campo e' a batch 1
        out["batch_giudizi"] = _batch(a)
    return out


def _per_lock(k: str, v: object) -> object:
    """Come si confronta una chiave di run.json. I run anteriori hanno lo sha delle domande come stringa (un file) e
    nessuna chiave ``solo_qualita`` (= full)."""
    if k == "domande_sha256":
        return [v] if isinstance(v, str) else v
    if k == "solo_qualita":
        return bool(v)
    return v


def verifica_lock(cart: Path, nuovi: dict) -> dict | None:
    """``run.json``: un run si riprende solo con le stesse domande, basi e parametri (altrimenti i compiti cambiano)."""
    p = cart / "run.json"
    if not p.is_file():
        return None
    vecchi = json.loads(p.read_text("utf-8"))
    diversi = {
        k: (vecchi.get(k), nuovi[k])
        for k in CHIAVI_BLOCCATE
        if _per_lock(k, vecchi.get(k)) != _per_lock(k, nuovi[k])
    }
    # batch: registrato, non si cambia; senza il campo (run a batch 1) il passaggio a piu' giudizi e' esplicito
    batch_nuovo = nuovi.get("batch_giudizi", 1)
    if "batch_giudizi" in vecchi and vecchi["batch_giudizi"] != batch_nuovo:
        diversi["batch_giudizi"] = (vecchi["batch_giudizi"], batch_nuovo)
    if diversi:
        raise ValueError(f"il run e' bloccato su altri parametri {diversi}: usa un --run nuovo")
    return vecchi


def scrivi_lock(cart: Path, nuovi: dict, vecchi: dict | None) -> None:
    G.scrivi_json_atomico(
        cart / "run.json",
        {**(vecchi or {"creato": _ora()}), **nuovi, "ultimo_avvio": _ora()},
    )


def leggi_piano(
    cart: Path, solo_qualita: bool, batch: int | None = None
) -> tuple[list[dict], dict]:
    p_piano = cart / "lavoro" / "piano.json"
    p_compiti = cart / "lavoro" / "compiti.jsonl"
    if not (p_piano.is_file() and p_compiti.is_file()):
        raise ValueError(f"piano non trovato in {cart / 'lavoro'}: lancia prima 'prepara'")
    piano = json.loads(p_piano.read_text("utf-8"))
    if (piano.get("modalita") == MODALITA_SOLO) != solo_qualita:
        da_piano = "solo-qualita" if piano.get("modalita") == MODALITA_SOLO else "completo"
        raise ValueError(
            f"il piano di {cart.name} e' {da_piano}: il flag --solo-qualita va dato (o tolto) come in 'prepara'"
        )
    if batch is not None and piano.get("batch_giudizi", 1) != batch:
        raise ValueError(
            f"il piano di {cart.name} e' a --batch-giudizi {piano.get('batch_giudizi', 1)}, non {batch}: "
            "rilancia 'prepara' con il valore voluto"
        )
    return G.leggi_jsonl(p_compiti), piano


def _tetti_base(lavoro: Path) -> RR.Tetti:
    p = lavoro / "budget.json"
    return RR.Tetti.da_file(p) if p.is_file() else RR.Tetti(chiamate_sol=0, **G.TETTI_DEFAULT)


def _applica_tetti(t: RR.Tetti, a: argparse.Namespace) -> RR.Tetti:
    """I valori espliciti della riga di comando sovrascrivono quelli di ``budget.json`` (o i default)."""
    for k, v in (
        ("chiamate", a.max_chiamate),
        ("token", a.max_token),
        ("chiamate_ora", a.max_chiamate_ora),
    ):
        if v is not None:
            setattr(t, k, v)
    return t


def tetti_del_run(lavoro: Path, a: argparse.Namespace) -> RR.Tetti:
    """Tetti del run: quelli di ``budget.json`` (o i default del runner p3), poi i valori espliciti; salvati."""
    t = _applica_tetti(_tetti_base(lavoro), a)
    t.chiamate_sol = 0
    lavoro.mkdir(parents=True, exist_ok=True)
    t.salva(lavoro / "budget.json")
    return t


def tetti_a_secco(lavoro: Path, a: argparse.Namespace) -> RR.Tetti:
    """Come ``tetti_del_run`` ma senza scrivere: per il piano, che stampa se rientra nei tetti dati."""
    return _applica_tetti(_tetti_base(lavoro), a)


# ---------------------------------------------------------------------------------- carico e scrivo


def contesto(a: argparse.Namespace) -> tuple[list[dict], list[dict], dict[str, Documento]]:
    """Domande, basi dello split e testi dei documenti delle basi (i documenti del split e nient'altro)."""
    domande = leggi_domande(a.domande)
    if _batch(a) > 1 and any("forma" in q for q in domande):
        raise ValueError(
            "le domande p5s si giudicano una per chiamata (giudizi singoli): niente --batch-giudizi > 1"
        )
    if a.solo_qualita:  # il giudizio di qualita' non usa basi ne' testi: non si leggono
        return domande, [], {}
    basi = carica_basi(a.basi, a.split)
    ids = {d for b in basi for d in b["doc_ids"]}
    return domande, basi, carica_documenti(a.split, ids)


def scrivi_risultati(cart: Path, domande: list[dict], piano: dict, compiti: list[dict]) -> dict:
    """``valide.jsonl`` e ``riepilogo.json`` dalla cache: nessuna chiamata."""
    lavoro = cart / "lavoro"
    cache = RR.Cache(lavoro / "cache.jsonl")
    prompt_di = {t["id"]: t["prompt"] for t in compiti}
    if piano.get("modalita") == MODALITA_SOLO:
        righe, letture = righe_solo_qualita(domande, piano, prompt_di, cache)
    else:
        righe, letture = righe_valide(domande, piano, prompt_di, cache)
    G.scrivi_jsonl_atomico(cart / "valide.jsonl", righe)
    riep = riepilogo_di(righe, piano, letture)
    riep.update(_statistiche_batch(cache, compiti, piano))
    G.scrivi_json_atomico(cart / "riepilogo.json", {"aggiornato": _ora(), **riep})
    return riep


def stampa_piano(piano: dict, compiti: list[dict], tetti: RR.Tetti) -> bool:
    """Conteggi e stime del piano. Ritorna se il giro rientra nei tetti."""
    st = piano["statistiche"]
    cc = st["compiti"]
    batch = piano.get("batch_giudizi", 1) > 1
    da_chiamare = compiti
    if batch:  # i singoli sono nel piano per la lettura: le chiamate sono i gruppi
        ids_gruppi = {g["id"] for g in piano["gruppi"]}
        da_chiamare = [t for t in compiti if t["id"] in ids_gruppi]
    # un gruppo risponde con N oggetti: ~50 token di uscita in piu' per coppia oltre la prima (stima prudente)
    n_gruppo = {g["id"]: g["n"] for g in piano["gruppi"]} if batch else {}
    token_in = sum(
        RR.stima_token(t["prompt"], t["model"]) + 50 * (n_gruppo.get(t["id"], 1) - 1)
        for t in da_chiamare
    )
    solo = piano.get("modalita") == MODALITA_SOLO
    entro = (
        cc["totale"] <= tetti.chiamate
        and token_in <= tetti.token
        and cc["totale"] <= tetti.chiamate_ora  # il piano in una sola ora di tetto
    )
    if solo:
        print(
            f"split {piano['split']}: modalita' solo-qualita (niente basi, duplicati, concorrenti, multihop)"
        )
        print(f"domande: {st['domande']['totale']} (per tipo {st['domande']['per_tipo']})")
    else:
        dom, conc = st["domande"], st["concorrente"]
        per_regime = {r: sum(1 for b in piano["basi"] if b["regime"] == r) for r in REGIMI}
        print(
            f"split {piano['split']}: {len(piano['basi'])} basi {per_regime}, {st['documenti']} documenti"
        )
        print(
            f"domande: {dom['totale']} (per tipo {dom['per_tipo']}); con base {dom['con_base']}, senza base "
            f"{dom['senza_base']}"
        )
        print(
            f"duplicati: {dom['con_duplicato']} domande con almeno un doppione ({dom['coppie_duplicato']} coppie)"
        )
        print(
            f"concorrenti: finestre {conc['finestra_caratteri']} car (token {conc['finestra_token']}) per lingua "
            f"{conc['finestre_per_lingua']}, d'indice escluse {conc['finestre_d_indice_escluse']}; top-{conc['top_per_passata']} "
            f"per passata: {conc['candidati_top']} candidati; mediana globale {conc['mediana_globale']}; sopra la mediana: "
            f"{conc['coppie_tenute']} coppie"
        )
        for nome, v in conc["per_passata"].items():
            print(
                f"  passata {nome}: top {v['top']}, mediana {v['mediana']}, sopra la mediana globale {v['sopra_mediana_globale']}"
            )
    if batch:
        b = st["batch"]
        print(
            f"giudizi per chiamata {b['batch_giudizi']}: {b['gruppi']} gruppi ({b['domande_nei_gruppi']} domande, "
            f"ultimo di {b['ultimo_gruppo']}; {b['gruppi_conservati']} gruppi conservati dal piano precedente); "
            f"{b['domande_gia_in_cache']} domande gia' giudicate in cache, escluse"
        )
        print(
            f"compiti: gruppi {cc['gruppo']}, totale {cc['totale']} chiamate; token in ingresso+uscita stimati "
            f"~{token_in} (i ripieghi sul singolo non sono stimati)"
        )
    else:
        print(
            f"compiti: qualita {cc['qualita']}, multihop {cc['multihop']}, concorrente {cc['concorrente']}, totale "
            f"{cc['totale']} chiamate; token in ingresso+uscita stimati ~{token_in}"
        )
    mancano = []
    if cc["totale"] > tetti.chiamate:
        mancano.append(f"--max-chiamate >= {cc['totale']}")
    if token_in > tetti.token:
        mancano.append(f"--max-token >= {token_in}")
    if cc["totale"] > tetti.chiamate_ora:
        mancano.append(f"--max-chiamate-ora >= {cc['totale']}")
    print(
        f"tetti: chiamate {tetti.chiamate}, token {tetti.token}, chiamate/ora {tetti.chiamate_ora}; "
        f"rientra_nei_tetti: {entro}" + ("" if entro else f" (servono {' e '.join(mancano)})")
    )
    if not solo and cc["totale"] and st["concorrente"]["coppie_tenute"] == 0:
        print("ATTENZIONE: nessuna coppia concorrente sopra la mediana: controllare il retrieval")
    return entro


# ---------------------------------------------------------------------------------- comandi


def _gruppi_precedenti(cart: Path, batch: int) -> list[list[str]]:
    """I gruppi del piano gia' scritto, se e' allo stesso batch (si conservano: vedi costruisci_piano_solo_qualita)."""
    p = cart / "lavoro" / "piano.json"
    if batch <= 1 or not p.is_file():
        return []
    piano = json.loads(p.read_text("utf-8"))
    if piano.get("batch_giudizi", 1) != batch:
        return []
    return [list(g["qids"]) for g in piano.get("gruppi", [])]


def cmd_prepara(a: argparse.Namespace, esecutore=None) -> int:
    domande, basi, docs = contesto(a)
    cart = cartella_run(a)
    if a.solo_qualita:
        batch = _batch(a)
        compiti, piano = costruisci_piano_solo_qualita(
            domande,
            split=a.split,
            batch=batch,
            cache=RR.Cache(cart / "lavoro" / "cache.jsonl") if batch > 1 else None,
            gruppi_precedenti=_gruppi_precedenti(cart, batch),
        )
    else:
        compiti, piano = costruisci_piano(
            domande, basi, docs, split=a.split, token=a.token_concorrenza, top=a.top
        )
    tetti = tetti_a_secco(cart / "lavoro", a)
    stampa_piano(piano, compiti, tetti)
    if a.dry_run:
        print("dry-run: nessuna chiamata, nessun file scritto")
        return 0
    nuovi = parametri_bloccati(a, a.domande, a.basi)
    vecchi = verifica_lock(cart, nuovi)
    if _batch(a) > 1 and vecchi is not None and "batch_giudizi" not in vecchi:
        print(
            f"ATTENZIONE: run.json senza batch_giudizi (batch 1): passaggio esplicito a {_batch(a)} giudizi per "
            "chiamata; le cache dei singoli restano valide",
            flush=True,
        )
    scrivi_lock(cart, nuovi, vecchi)
    G.scrivi_jsonl_atomico(cart / "lavoro" / "compiti.jsonl", compiti)
    G.scrivi_json_atomico(cart / "lavoro" / "piano.json", piano)
    print(f"piano scritto in {cart / 'lavoro'}: {len(compiti)} compiti, nessuna chiamata")
    return 0


def avvisa_illeggibili(riep: dict) -> None:
    """Un'uscita di Luna non interpretabile resta in cache (come ogni uscita ok): un ripristino non la rifa. Si
    avvisa, con i conteggi, e si dice come rifarla."""
    illeggibili = {
        k: v for k, v in riep.get("letture", {}).items() if k.endswith(":illeggibile") and v
    }
    if illeggibili:
        print(
            f"ATTENZIONE: giudizi non interpretabili {illeggibili}: sono in cache e una ripresa non li rifa. Per "
            "rifarli, rimuovere le righe corrispondenti da lavoro/cache.jsonl e rilanciare 'esegui'.",
            flush=True,
        )


def _validatore(piano: dict):
    """Per il tasso di fallimento dell'interruttore: un gruppo e' valido se la sua uscita si legge con tutte le N
    coppie; un singolo come sempre."""
    n_di = {g["id"]: g["n"] for g in piano["gruppi"]}

    def valida(tid: str, output: str) -> bool:
        if tid in n_di:
            letti = leggi_gruppo(output, n_di[tid])
            return letti is not None and len(letti) == n_di[tid]
        return valida_compito(tid, output)

    return valida


def _esegui_piano(
    compiti: list[dict],
    piano: dict,
    lavoro: Path,
    tetti: RR.Tetti,
    a: argparse.Namespace,
    esecutore,
) -> dict:
    """Il giro dei compiti del piano. Batch 1: come sempre. Batch > 1: prima i gruppi, poi, nello stesso giro, le
    domande senza giudizio valido (gruppo non letto o elemento mancante/invalido) come compiti singoli."""
    kw = {
        "max_parallel": a.max_parallel,
        "dimensione_pezzo": a.pezzo,
        "esecutore": esecutore,
        "controlla_strata": False,
        "livelli": "valida",
    }
    if piano.get("batch_giudizi", 1) == 1:
        return RR.esegui_compiti(compiti, lavoro, tetti, valida=valida_compito, **kw)
    ids_gruppi = {g["id"] for g in piano["gruppi"]}
    primo = RR.esegui_compiti(
        [t for t in compiti if t["id"] in ids_gruppi],
        lavoro,
        tetti,
        valida=_validatore(piano),
        **kw,
    )
    if primo["fermato"]:
        return primo
    ripiego = _da_ripiegare(RR.Cache(lavoro / "cache.jsonl"), compiti, piano)
    if not ripiego:
        return primo
    secondo = RR.esegui_compiti(ripiego, lavoro, tetti, valida=_validatore(piano), **kw)
    return {
        "fermato": secondo["fermato"],
        "eseguiti": primo["eseguiti"] + secondo["eseguiti"],
        "da_cache": primo["da_cache"] + secondo["da_cache"],
    }


def cmd_esegui(a: argparse.Namespace, esecutore=None) -> int:
    cart = cartella_run(a)
    domande = leggi_domande(a.domande)
    verifica_lock(cart, parametri_bloccati(a, a.domande, a.basi))
    compiti, piano = leggi_piano(cart, a.solo_qualita, _batch(a))
    lavoro = cart / "lavoro"
    tetti = tetti_del_run(lavoro, a)
    print(
        f"run {cart.name}: {len(compiti)} compiti (qualita/multihop/concorrente "
        f"{piano['statistiche']['compiti']}); tetti {vars(tetti)}",
        flush=True,
    )
    ris: dict = {"fermato": None, "eseguiti": 0, "da_cache": 0}
    riep: dict = {}
    guardia = _valida_qualunque_gruppi if piano.get("batch_giudizi", 1) > 1 else _valida_qualunque
    try:
        with G.quota_con_json(guardia):
            ris = _esegui_piano(compiti, piano, lavoro, tetti, a, esecutore)
    finally:
        riep = scrivi_risultati(cart, domande, piano, compiti)
    avvisa_illeggibili(riep)
    riep["registro"] = RR.Registro(lavoro / "registro.jsonl").totali()
    riep["eseguiti_ora"] = ris["eseguiti"]
    riep["da_cache_ora"] = ris["da_cache"]
    riep["fermato"] = ris["fermato"]
    print(json.dumps(riep, ensure_ascii=False, indent=2), flush=True)
    if ris["fermato"]:
        return 3
    mancanti = sum(v for k, v in riep.get("letture", {}).items() if k.endswith(":mancante"))
    return 4 if mancanti else 0


def cmd_ricostruisci(a: argparse.Namespace, esecutore=None) -> int:
    cart = cartella_run(a)
    domande = leggi_domande(a.domande)
    verifica_lock(cart, parametri_bloccati(a, a.domande, a.basi))
    compiti, piano = leggi_piano(cart, a.solo_qualita, _batch(a))
    riep = scrivi_risultati(cart, domande, piano, compiti)
    avvisa_illeggibili(riep)
    print(json.dumps(riep, ensure_ascii=False, indent=2))
    return 0


def cmd_riepilogo(a: argparse.Namespace, esecutore=None) -> int:
    cart = cartella_run(a)
    p = cart / "valide.jsonl"
    if not p.is_file():
        raise ValueError(f"{p} non trovato: lancia prima 'ricostruisci' o 'esegui'")
    compiti, piano = leggi_piano(cart, a.solo_qualita)  # batch: quello del piano
    riep = riepilogo_di(G.leggi_jsonl(p), piano)
    riep.update(_statistiche_batch(RR.Cache(cart / "lavoro" / "cache.jsonl"), compiti, piano))
    G.scrivi_json_atomico(cart / "riepilogo.json", {"aggiornato": _ora(), **riep})
    print(json.dumps(riep, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------------------- CLI


def aggiungi_comuni(p: argparse.ArgumentParser, domande_obbligatorie: bool) -> None:
    p.add_argument("--run", required=True, help="cartella data/synth-v2/<split>-p4-valida-<run>")
    p.add_argument("--split", choices=SPLIT_AMMESSI, default="dev")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--basi", type=Path, default=BASI)
    p.add_argument(
        "--domande",
        type=Path,
        nargs="+",
        required=domande_obbligatorie,
        default=None,
        help="jsonl delle domande p4, uno o piu' (concatenati, qid unici; es. "
        "data/synth-v2/dev-p4-luna-pilota1/dev-p4-luna-pilota1.jsonl)",
    )
    p.add_argument(
        "--token-concorrenza",
        type=int,
        default=TOKEN_CONCORRENZA,
        help="finestra dei concorrenti in token (3 car/token), come ar.eval.difficolta",
    )
    p.add_argument("--top", type=int, default=TOP, help="finestre per domanda e per passata")
    p.add_argument(
        "--confermo-test-sigillato",
        action="store_true",
        help="obbligatorio con --split test: il test non si apre prima del gate G3",
    )


def aggiungi_solo_qualita(p: argparse.ArgumentParser, batch: bool = True) -> None:
    p.add_argument(
        "--solo-qualita",
        action="store_true",
        help="solo il giudizio di qualita' (1 chiamata per domanda): niente basi, duplicati, concorrenti, multihop",
    )
    if batch:
        p.add_argument(
            "--batch-giudizi",
            type=int,
            default=1,
            help="(con --solo-qualita) domande per chiamata: 1 = una per chiamata (default); N>1 = gruppi di N "
            "con ripiego sul singolo; il valore si registra nel run e non cambia nella ripresa",
        )


def aggiungi_esecuzione(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-parallel", type=int, default=MAX_PARALLEL_DEFAULT)
    p.add_argument(
        "--pezzo",
        type=int,
        default=64,
        help="compiti per pezzo (l'interruttore guarda a fine pezzo)",
    )
    p.add_argument(
        "--max-chiamate", type=int, default=None, help="tetto cumulativo (default del runner p3)"
    )
    p.add_argument(
        "--max-token", type=int, default=None, help="tetto cumulativo (default del runner p3)"
    )
    p.add_argument("--max-chiamate-ora", type=int, default=None)


def costruisci_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepara", help="piano e compiti, nessuna chiamata (--dry-run: solo stime)")
    aggiungi_comuni(pr, True)
    aggiungi_solo_qualita(pr)
    aggiungi_esecuzione(pr)
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(f=cmd_prepara)
    es = sub.add_parser("esegui", help="lancia i compiti con Luna (cache, tetti, PAUSA)")
    aggiungi_comuni(es, True)
    aggiungi_solo_qualita(es)
    aggiungi_esecuzione(es)
    es.set_defaults(f=cmd_esegui)
    ri = sub.add_parser("ricostruisci", help="valide.jsonl e riepilogo dalla cache, senza chiamate")
    aggiungi_comuni(ri, True)
    aggiungi_solo_qualita(ri)
    ri.set_defaults(f=cmd_ricostruisci)
    rp = sub.add_parser("riepilogo", help="riepilogo.json da valide.jsonl")
    aggiungi_comuni(rp, False)
    aggiungi_solo_qualita(rp, batch=False)
    rp.set_defaults(f=cmd_riepilogo)
    return ap


def main(argv: list[str] | None = None, esecutore=None) -> int:
    ap = costruisci_parser()
    a = ap.parse_args(argv)
    if hasattr(a, "max_parallel"):
        if not 1 <= a.max_parallel <= MAX_PARALLEL_LIMITE:
            print(f"--max-parallel deve stare fra 1 e {MAX_PARALLEL_LIMITE}", file=sys.stderr)
            return 2
        if a.cmd == "esegui" and a.max_parallel > SOGLIA_RATE_LIMIT:
            print(
                f"ATTENZIONE: --max-parallel {a.max_parallel} sopra {SOGLIA_RATE_LIMIT} (rate limit osservati)"
            )
    if a.top < 1 or a.token_concorrenza < 1:
        print("--top e --token-concorrenza devono essere >= 1", file=sys.stderr)
        return 2
    if hasattr(a, "batch_giudizi"):
        if not 1 <= a.batch_giudizi <= BATCH_MASSIMO:
            print(f"--batch-giudizi deve stare fra 1 e {BATCH_MASSIMO}", file=sys.stderr)
            return 2
        if a.batch_giudizi > 1 and not a.solo_qualita:
            print("--batch-giudizi > 1 richiede --solo-qualita", file=sys.stderr)
            return 2
    msg = gate_test(a)
    if msg:  # prima di leggere qualsiasi documento, anche con --dry-run
        print(f"ERRORE: {msg}", file=sys.stderr)
        return 2
    try:
        return a.f(a, esecutore)
    except (ValueError, AssertionError, FileNotFoundError, KeyError) as e:
        print(f"ERRORE: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    codice = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(codice)
