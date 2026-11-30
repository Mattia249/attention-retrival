"""Generazione di domande sintetiche con il LLM locale (Strata, API OpenAI su :8080).

Fase: M0-S3-T2 (esteso in M3-S9-T1).
Contratto: docs/02-formati-dati.md §Dati sintetici.

Il generatore vede una **finestra di poche pagine** (qualche migliaio di token), non il
documento intero: con ``parallel: 1`` un prefill da 200K token blocca la coda. Per ogni
finestra chiede alcune domande autosufficienti e, per ciascuna, la risposta come **citazione
letterale**. La citazione si cerca poi nel testo estratto (``text.txt``): se non c'è alla
lettera, la domanda si scarta. Così ``answer_char_spans`` sono verificati, non dichiarati.

Niente grammatica di decodifica: il JSON è prompt + validazione (Strata non ha un
decoder vincolato). Ogni tentativo finisce in ``<run>.tentativi.jsonl``, con l'esito e i
motivi di scarto, così una ripresa non rifà le finestre già tentate.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_VERSION = (
    "p2"  # p2: righe di tabella con etichetta+colonna nella domanda, intestazione negli span
)
# p3: correzioni lato generatore dai difetti della riparazione (piano-workflow-gpt.md §4 Fase 4):
# contesto (titolo, sezione, intestazioni correnti) nel prompt, ambito/edizione nella domanda,
# intestazione = righe iniziali della tabella (regola T6), filtri letterali. ``PROMPT_VERSION``
# resta quello di default: p3 si sceglie con ``genera(prompt_version="p3")``.
PROMPT_VERSIONI = ("p2", "p3")
MAX_DOMANDA_P3 = 400  # ambito ed edizione allungano la domanda
PAGE_MARKER_RE = re.compile(r"^\[\[pagina (\d+)\]\]$", re.MULTILINE)
CARATTERI_PER_TOKEN = (
    3.0  # prudente: tabelle e numeri costano più dei 3,5-4 dell'inglese discorsivo
)
MIN_CITAZIONE, MAX_CITAZIONE = 15, 400
MIN_DOMANDA, MAX_DOMANDA = 25, 320
MAX_RUN_COMUNE = 6  # parole consecutive della citazione ammesse dentro la domanda

# frasi che rendono la domanda dipendente dal passaggio: in un corpus di molti documenti
# non individuano nulla (docs/02: la domanda deve reggersi da sola)
_DIPENDENTE = re.compile(
    r"\b(il testo|questo testo|questo documento|il passaggio|questo passaggio|la pagina|"
    r"qui sopra|di seguito|the text|this text|this document|the passage|this passage|the page|"
    r"above|below|as mentioned|il brano|the excerpt|l'estratto|the extract)\b",
    re.IGNORECASE,
)

_STOP = {
    "it": [
        "il",
        "lo",
        "la",
        "i",
        "gli",
        "le",
        "di",
        "del",
        "della",
        "dei",
        "delle",
        "che",
        "per",
        "con",
        "non",
        "una",
        "un",
        "è",
        "sono",
        "nel",
        "nella",
        "e",
        "in",
        "da",
        "al",
        "alla",
        "come",
        "più",
        "anno",
    ],
    "en": [
        "the",
        "of",
        "and",
        "to",
        "in",
        "is",
        "are",
        "for",
        "with",
        "that",
        "this",
        "was",
        "were",
        "by",
        "on",
        "as",
        "at",
        "from",
        "or",
        "be",
        "it",
        "an",
        "which",
    ],
}


def rileva_lingua(testo: str) -> str:
    parole = re.findall(r"[a-zà-öø-ÿ']+", testo.lower())
    if len(parole) < 4:
        return "?"
    punti = {lg: sum(1 for w in parole if w in set(ws)) for lg, ws in _STOP.items()}
    return max(punti, key=punti.get) if max(punti.values()) else "?"


# ----------------------------------------------------------------------------------
# finestre
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Finestra:
    doc_id: str
    start: int  # offset di carattere nel testo estratto del documento
    end: int
    pagine: tuple[int, int]  # prima e ultima pagina (0-based)

    @property
    def wid(self) -> str:
        return f"{self.doc_id}:{self.start}-{self.end}"


def pagine_del_testo(testo: str) -> list[tuple[int, int, int]]:
    """(numero pagina, inizio, fine) di ogni pagina; l'inizio salta il marcatore."""
    marcatori = list(PAGE_MARKER_RE.finditer(testo))
    out = []
    for i, m in enumerate(marcatori):
        fine = marcatori[i + 1].start() if i + 1 < len(marcatori) else len(testo)
        out.append((int(m.group(1)), m.end() + 1, fine))
    return out


def finestre_documento(
    doc_id: str,
    testo: str,
    *,
    token_finestra: int = 3000,
    min_caratteri: int = 800,
    min_alfabetici: float = 0.35,
    salta_pagine: int = 2,
) -> list[Finestra]:
    """Finestre di pagine consecutive di circa ``token_finestra`` token, senza sovrapposizione.

    Si saltano le prime ``salta_pagine`` pagine (copertina, indice) e le finestre quasi senza
    lettere (pagine di sole cifre o di sole immagini).
    """
    budget = int(token_finestra * CARATTERI_PER_TOKEN)
    pagine = [p for p in pagine_del_testo(testo) if p[0] >= salta_pagine]
    out: list[Finestra] = []
    corrente: list[tuple[int, int, int]] = []

    def chiudi() -> None:
        if not corrente:
            return
        s, e = corrente[0][1], corrente[-1][2]
        t = testo[s:e]
        lettere = sum(c.isalpha() for c in t)
        if len(t.strip()) >= min_caratteri and lettere / max(len(t), 1) >= min_alfabetici:
            out.append(Finestra(doc_id, s, e, (corrente[0][0], corrente[-1][0])))

    for p in pagine:
        lunghezza = sum(x[2] - x[1] for x in corrente) + (p[2] - p[1])
        if corrente and lunghezza > budget:
            chiudi()
            corrente = []
        corrente.append(p)
    chiudi()
    return out


# ----------------------------------------------------------------------------------
# prompt e risposte
# ----------------------------------------------------------------------------------

_ISTRUZIONI = {
    "it": (
        "Sei un annotatore che prepara domande di ricerca su documenti aziendali. Ti do un brano "
        "estratto da un documento e i suoi dati. Scrivi {n} domande DIVERSE a cui il brano risponde, "
        "in italiano.\n"
        "Regole:\n"
        "1. Ogni domanda deve reggersi da sola in un archivio con migliaia di documenti: nomina "
        "l'emittente, il prodotto, l'anno o il soggetto specifico. Vietato dire \"il testo\", "
        '"questo documento", "la pagina" o "il passaggio".\n'
        "2. La risposta è una CITAZIONE LETTERALE del brano: copia i caratteri esattamente, "
        "una frase intera o una riga di tabella, da {minc} a {maxc} caratteri. Non riassumere, non "
        "correggere, non unire pezzi lontani.\n"
        "3. Non ricopiare nella domanda più di 5 parole di fila dalla risposta.\n"
        "4. Preferisci fatti precisi: numeri, date, condizioni, nomi, valori di tabella. Se nel brano ci "
        "sono tabelle, almeno una domanda deve avere come risposta una riga di tabella.\n"
        "5. Se la risposta è una riga di tabella, la domanda deve nominare l'etichetta di quella riga "
        "e la colonna richiesta (anno, periodo o categoria), così che il numero giusto sia "
        "identificabile; la citazione deve contenere l'etichetta della riga.\n"
        "6. Rispondi SOLO con un oggetto JSON: "
        '{{"domande": [{{"domanda": "...", "citazione": "..."}}]}}'
    ),
    "en": (
        "You are an annotator preparing search questions over corporate documents. I give you a passage "
        "taken from a document and its details. Write {n} DIFFERENT questions that the passage answers, "
        "in English.\n"
        "Rules:\n"
        "1. Each question must stand on its own in an archive of thousands of documents: name the issuer, "
        'product, year or specific subject. Never say "the text", "this document", "the page" or '
        '"the passage".\n'
        "2. The answer is a VERBATIM QUOTE from the passage: copy the characters exactly, a whole "
        "sentence or one table row, {minc} to {maxc} characters long. Do not summarise, correct or "
        "join distant pieces.\n"
        "3. Do not copy more than 5 consecutive words of the answer into the question.\n"
        "4. Prefer precise facts: numbers, dates, conditions, names, table values. If the passage has "
        "tables, at least one question must have a table row as its answer.\n"
        "5. If the answer is a table row, the question must name that row's label and the column "
        "asked for (year, period or category) so that the right number is identifiable; the quote "
        "must contain the row label.\n"
        "6. Reply with ONLY a JSON object: "
        '{{"questions": [{{"question": "...", "quote": "..."}}]}}'
    ),
}


_ISTRUZIONI_P3 = {
    "it": (
        "Sei un annotatore che prepara domande di ricerca su documenti aziendali. Ti do un brano "
        "estratto da un documento, i suoi dati e, se disponibili, i titoli della sezione in cui "
        "si trova. Scrivi {n} domande DIVERSE a cui il brano risponde, in italiano.\n"
        "Regole:\n"
        "1. Ogni domanda deve reggersi da sola in un archivio con migliaia di documenti, anche di "
        "altre societa' e di altri anni. Nomina SEMPRE l'emittente o il documento (nome completo "
        "come nei dati), l'edizione o l'anno e, quando il brano o i titoli lo mostrano, l'AMBITO dei "
        "dati: bilancio consolidato o bilancio d'esercizio/separato, paese, segmento, controllata o "
        'linea di business. Vietato dire "il testo", "questo documento", "la pagina", "il '
        'passaggio", "nella tabella", "nel bilancio", "secondo la tabella tecnica" senza nominare '
        "il documento a cui ti riferisci.\n"
        "2. La risposta e' una CITAZIONE LETTERALE del brano: copia i caratteri esattamente, una "
        "frase intera o una riga di tabella, da {minc} a {maxc} caratteri. Non riassumere, non "
        "correggere, non unire pezzi lontani. Mai un frammento di grafico o di elenco di numeri di "
        "cui il brano non dice a quale grandezza appartengono.\n"
        "3. Non ricopiare nella domanda piu' di 5 parole di fila dalla risposta.\n"
        "4. Preferisci fatti precisi: numeri, date, condizioni, nomi, valori di tabella. Se nel "
        "brano ci sono tabelle, almeno una domanda deve avere come risposta una riga di tabella.\n"
        "5. Se la risposta e' una riga di tabella, la domanda deve nominare l'etichetta di quella "
        "riga, la colonna richiesta (anno, periodo o categoria) e, se si vede, l'unita' di misura; "
        "la citazione deve contenere l'etichetta della riga.\n"
        "6. Scrivi i nomi propri (societa', persone, prodotti, luoghi) ESATTAMENTE come compaiono "
        "nel brano, nei titoli o nei dati: non inventarli, non correggerli, non tradurli.\n"
        "7. Non fare domande su indice, sommario, numeri di pagina o rimandi a pagine.\n"
        "8. Rispondi SOLO con un oggetto JSON: "
        '{{"domande": [{{"domanda": "...", "citazione": "..."}}]}}'
    ),
    "en": (
        "You are an annotator preparing search questions over corporate documents. I give you a "
        "passage taken from a document, its details and, when available, the titles of the section "
        "it belongs to. Write {n} DIFFERENT questions that the passage answers, in English.\n"
        "Rules:\n"
        "1. Each question must stand on its own in an archive of thousands of documents, including "
        "other companies and other years. ALWAYS name the issuer or document (full name as in the "
        "details), the edition or year and, when the passage or the titles show it, the SCOPE of the "
        "data: consolidated or standalone/separate financial statements, country, segment, "
        'subsidiary or business line. Never say "the text", "this document", "the page", "the '
        'passage", "in the table", "in the financial statements" or "according to the technical '
        'table" without naming the document you refer to.\n'
        "2. The answer is a VERBATIM QUOTE from the passage: copy the characters exactly, a whole "
        "sentence or one table row, {minc} to {maxc} characters long. Do not summarise, correct or "
        "join distant pieces. Never a fragment of a chart or a list of numbers whose quantity the "
        "passage does not state.\n"
        "3. Do not copy more than 5 consecutive words of the answer into the question.\n"
        "4. Prefer precise facts: numbers, dates, conditions, names, table values. If the passage "
        "has tables, at least one question must have a table row as its answer.\n"
        "5. If the answer is a table row, the question must name that row's label, the column asked "
        "for (year, period or category) and, when visible, the unit; the quote must contain the row "
        "label.\n"
        "6. Write proper names (companies, people, products, places) EXACTLY as they appear in the "
        "passage, the titles or the details: do not invent, correct or translate them.\n"
        "7. Do not ask about the index, table of contents, page numbers or page references.\n"
        "8. Reply with ONLY a JSON object: "
        '{{"questions": [{{"question": "...", "quote": "..."}}]}}'
    ),
}


def messaggi_generazione(
    meta: dict,
    brano: str,
    lingua: str,
    n: int,
    *,
    versione: str = "p2",
    contesto: Iterable[str] = (),
    ambito: Iterable[str] = (),
) -> list[dict]:
    """Messaggi per il generatore. ``p2`` è il prompt originale, invariato; ``p3`` aggiunge le regole
    di autonomia e di ambito, i titoli di sezione (``contesto``) e gli indizi di perimetro (``ambito``)."""
    if versione not in PROMPT_VERSIONI:
        raise ValueError(f"versione del prompt sconosciuta: {versione!r}")
    istruzioni = _ISTRUZIONI_P3 if versione == "p3" else _ISTRUZIONI
    lingua = lingua if lingua in istruzioni else "en"
    sistema = istruzioni[lingua].format(n=n, minc=MIN_CITAZIONE, maxc=MAX_CITAZIONE)
    dati = (
        f"Emittente / issuer: {meta.get('emittente', '?')}\n"
        f"Titolo / title: {meta.get('titolo', '?')}\n"
        f"Anno / year: {meta.get('anno', '?')}\n"
        f"Tipo / type: {meta.get('tipo', '?')}\n"
    )
    if versione == "p3":
        contesto, ambito = list(contesto), list(ambito)
        if contesto:
            dati += (
                "Sezione e intestazioni di pagina / section and running headers (solo contesto, "
                "la citazione va presa dal brano): " + " | ".join(contesto) + "\n"
            )
        if ambito:
            dati += "Ambito rilevato / scope cues: " + ", ".join(ambito) + "\n"
    dati += f"\n--- BRANO / PASSAGE ---\n{brano}\n--- FINE / END ---"
    return [{"role": "system", "content": sistema}, {"role": "user", "content": dati}]


def estrai_json(testo: str) -> dict | None:
    """Il primo oggetto JSON della risposta, anche dentro un blocco di codice o dopo del testo."""
    if not testo:
        return None
    t = re.sub(r"<think>.*?</think>", "", testo, flags=re.DOTALL).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.MULTILINE).strip()
    inizio = t.find("{")
    while inizio != -1:
        profondita, in_stringa, esc = 0, False, False
        for i in range(inizio, len(t)):
            c = t[i]
            if in_stringa:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_stringa = False
            elif c == '"':
                in_stringa = True
            elif c == "{":
                profondita += 1
            elif c == "}":
                profondita -= 1
                if profondita == 0:
                    try:
                        obj = json.loads(t[inizio : i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        inizio = t.find("{", inizio + 1)
    return None


def coppie_dalla_risposta(obj: dict) -> list[tuple[str, str]]:
    """(domanda, citazione) da un JSON, accettando i nomi di campo italiani e inglesi."""
    elenco = obj.get("domande") or obj.get("questions") or obj.get("items") or []
    out = []
    if not isinstance(elenco, list):
        return out
    for x in elenco:
        if not isinstance(x, dict):
            continue
        q = x.get("domanda") or x.get("question")
        c = x.get("citazione") or x.get("quote") or x.get("risposta") or x.get("answer")
        if isinstance(q, str) and isinstance(c, str):
            out.append((q.strip(), c.strip()))
    return out


# ----------------------------------------------------------------------------------
# verifica delle citazioni e filtri
# ----------------------------------------------------------------------------------


def _chiave(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip()


_TRADUZIONE = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‘": "'",
        "’": "'",
        "`": "'",
        "–": "-",
        "—": "-",
        "‐": "-",
        "‑": "-",
        "−": "-",
        "­": "",
    }
)


def normalizza_con_indici(t: str) -> tuple[str, list[int]]:
    """Testo senza differenze tipografiche, con l'offset originale di ogni carattere.

    Si uniformano virgolette e trattini, si comprimono gli spazi e si ricuciono le parole
    sillabate a fine riga (come "Ope-" a capo, "razioni"): il modello copia a occhio, l'estrazione no.
    """
    out: list[str] = []
    idx: list[int] = []
    i, n = 0, len(t)
    while i < n:
        c = t[i]
        if c.isspace():
            j = i
            while j < n and t[j].isspace():
                j += 1
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            i = j
            continue
        if c == "-" and out and out[-1].isalpha():
            j = i + 1
            k = j
            while k < n and t[k].isspace():
                k += 1
            if k > j and "\n" in t[j:k] and k < n and t[k].islower():
                i = k  # sillabazione a capo: la parola continua
                continue
        c = c.translate(_TRADUZIONE)
        if c:
            out.append(c)
            idx.append(i)
        i += 1
    return "".join(out), idx


def trova_citazione(testo: str, finestra: Finestra, citazione: str) -> tuple[int, int] | None:
    """Offset di carattere di ``citazione`` nel testo del documento, dentro la finestra.

    Prima alla lettera; poi tollerando virgolette, trattini, spazi, a capo e sillabazione
    (``normalizza_con_indici``): l'offset restituito è sempre nel testo originale. Restituisce
    ``None`` se manca o se compare più volte nella finestra (la risposta sarebbe ambigua).
    """
    brano = testo[finestra.start : finestra.end]
    q = citazione.strip().strip("\"'«»“”")
    if not q:
        return None
    n = brano.count(q)
    if n == 1:
        i = brano.index(q)
        return finestra.start + i, finestra.start + i + len(q)
    if n > 1:
        return None
    bn, idx = normalizza_con_indici(brano)
    qn = normalizza_con_indici(q)[0].strip()
    if len(qn) < 12:
        return None
    trovati = [m.start() for m in re.finditer(re.escape(qn), bn)]
    if len(trovati) != 1:
        return None
    s = trovati[0]
    return finestra.start + idx[s], finestra.start + idx[s + len(qn) - 1] + 1


def run_comune_massimo(domanda: str, citazione: str) -> int:
    """Più lunga sequenza di parole consecutive della citazione che compare nella domanda."""
    d = re.findall(r"\w+", domanda.lower())
    c = re.findall(r"\w+", citazione.lower())
    if not d or not c:
        return 0
    migliore = 0
    for i in range(len(c)):
        for k in range(migliore + 1, len(c) - i + 1):
            seq = c[i : i + k]
            if any(d[j : j + k] == seq for j in range(len(d) - k + 1)):
                migliore = k
            else:
                break
    return migliore


def motivi_di_scarto(domanda: str, citazione: str, lingua: str) -> list[str]:
    m = []
    if not MIN_DOMANDA <= len(domanda) <= MAX_DOMANDA:
        m.append("lunghezza_domanda")
    if not MIN_CITAZIONE <= len(citazione) <= MAX_CITAZIONE:
        m.append("lunghezza_citazione")
    if _DIPENDENTE.search(domanda):
        m.append("dipende_dal_passaggio")
    if run_comune_massimo(domanda, citazione) > MAX_RUN_COMUNE:
        m.append("copia_la_risposta")
    lg = rileva_lingua(domanda)
    if lg not in ("?", lingua):
        m.append("lingua_sbagliata")
    return m


def tipo_della_risposta(span: tuple[int, int], righe_tabella: list[tuple[int, int]]) -> str:
    """``tabella`` se la risposta cade per almeno metà in righe di tabella, altrimenti ``puntuale``."""
    s, e = span
    dentro = sum(max(0, min(e, b) - max(s, a)) for a, b in righe_tabella)
    return "tabella" if e > s and dentro / (e - s) >= 0.5 else "puntuale"


def righe_di_tabella(cartella_estratta: Path) -> list[tuple[int, int]]:
    """Intervalli di carattere dei blocchi ``table_row`` di un documento estratto."""
    import pyarrow.parquet as pq

    f = cartella_estratta / "blocks.parquet"
    if not f.is_file():
        return []
    t = pq.read_table(f, columns=["type", "char_start", "char_end"]).to_pylist()
    return sorted(
        (b["char_start"], b["char_end"])
        for b in t
        if b["type"] == "table_row" and b["char_start"] >= 0
    )


def intestazioni_di_tabella(cartella_estratta: Path) -> dict[tuple[int, int], tuple[int, int]]:
    """Riga di tabella -> prima riga della sua tabella (l'intestazione di colonna, di norma).

    Le righe non portano l'id della tabella e tabelle diverse si susseguono nell'ordine dei blocchi,
    quindi l'appartenenza si decide per geometria: il centro della riga cade nella bbox di un blocco
    ``table`` della stessa pagina (la più piccola, se annidate). Le righe senza tabella restano fuori.
    """
    import pyarrow.parquet as pq

    f = cartella_estratta / "blocks.parquet"
    if not f.is_file():
        return {}
    colonne = ["block_id", "page", "x0", "y0", "x1", "y1", "type", "char_start", "char_end"]
    t = pq.read_table(f, columns=colonne).to_pylist()
    tabelle: dict[int, list[dict]] = {}
    for b in t:
        if b["type"] == "table":
            tabelle.setdefault(b["page"], []).append(b)
    gruppi: dict[tuple[int, int], list[dict]] = {}
    for b in t:
        if b["type"] != "table_row" or b["char_start"] < 0:
            continue
        cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        candidate = [
            tb
            for tb in tabelle.get(b["page"], [])
            if tb["x0"] <= cx <= tb["x1"] and tb["y0"] <= cy <= tb["y1"]
        ]
        if not candidate:
            continue
        migliore = min(candidate, key=lambda tb: (tb["x1"] - tb["x0"]) * (tb["y1"] - tb["y0"]))
        gruppi.setdefault((b["page"], migliore["block_id"]), []).append(b)
    out = {}
    for righe in gruppi.values():
        righe.sort(key=lambda b: b["char_start"])
        testa = (righe[0]["char_start"], righe[0]["char_end"])
        for b in righe:
            out[(b["char_start"], b["char_end"])] = testa
    return out


def intestazione_della_risposta(
    span: tuple[int, int], intestazioni: dict[tuple[int, int], tuple[int, int]]
) -> tuple[int, int] | None:
    """Intestazione della tabella a cui appartiene la riga che contiene la risposta.

    ``None`` se la risposta non cade in una riga di tabella nota o se è essa stessa l'intestazione.
    """
    s, e = span
    for (a, b), testa in intestazioni.items():
        if a < e and s < b:  # la riga si sovrappone alla risposta
            return None if testa == (a, b) or (s < testa[1] and testa[0] < e) else testa
    return None


# ----------------------------------------------------------------------------------
# p3: contesto della finestra, intestazione di tabella e filtri letterali
#
# Niente LLM qui: ogni controllo è un confronto di caratteri verificabile. Il codice di
# ``riparazione.py`` (candidati di intestazione, euristica di T6, D1 nomi alterati, D3 indice)
# si riusa, non si riscrive; ``riparazione`` si importa solo qui dentro (``_rip``) così p2 e il
# resto del modulo non dipendono da quel file.
# ----------------------------------------------------------------------------------


def _rip():
    from ar.data import riparazione

    return riparazione


def _spazi(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def contesto_finestra(d: DocumentoSintesi, fin: Finestra, massimo: int = 6) -> list[str]:
    """Titoli che precedono la finestra: heading e intestazioni correnti (testata di pagina) del documento.

    Sono le stesse fonti dei titoli candidati della riparazione (``candidati_titoli``), senza le righe
    iniziali di pagina, che sono rumore. Senza ``cartella`` (o senza blocchi) la lista è vuota.
    """
    ctx = d.contesto()
    if ctx is None:
        return []
    grezzi = [d.testo[h.start : h.end] for h in ctx.struttura.heading_prima(fin.start, 3)]
    grezzi += ctx.correnti_vicine(fin.start, 4)
    out: list[str] = []
    viste: set[str] = set()
    for g in grezzi:
        t = _spazi(g)[:110]
        k = t.lower()
        if len(t) >= 3 and not t.isdigit() and "[[pagina" not in t and k not in viste:
            viste.add(k)
            out.append(t)
    return out[:massimo]


_CONSOLIDATO = re.compile(r"\bconsolidat\w*|\bconsolidated\b", re.IGNORECASE)
_SEPARATO = re.compile(
    r"bilancio (?:separato|d['’]esercizio|individuale)|\bseparate financial statements\b|"
    r"\bstand-?alone\b|\bindividual financial statements\b|\bparent company financial statements\b",
    re.IGNORECASE,
)
_RADICE_CONSOLIDATO = re.compile(r"consolidat", re.IGNORECASE)
_RADICE_SEPARATO = re.compile(
    r"separat|d['’]esercizio|individual|stand-?alone|parent company|capogruppo", re.IGNORECASE
)
_MESE_ANNO = re.compile(
    r"\b(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|"
    r"dicembre|january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def rileva_ambito(testi: Iterable[str]) -> list[str]:
    """Indizi di perimetro presenti nei testi: ``consolidato``, ``separato``, e le edizioni "mese anno"."""
    t = "\n".join(testi)
    out = []
    if _CONSOLIDATO.search(t):
        out.append("consolidato / consolidated")
    if _SEPARATO.search(t):
        out.append("separato / standalone")
    out += [f"edizione / edition: {m.group(0)}" for m in _MESE_ANNO.finditer(t)][:2]
    return out


def manca_ambito(domanda: str, contesto: Iterable[str], meta: dict | None = None) -> bool:
    """Il perimetro compare nei titoli (non nel corpo del brano) ma non nella domanda.

    Solo se i titoli indicano UN perimetro (consolidato oppure separato, non entrambi): con entrambi non si
    sa quale valga e la decisione resta al generatore.
    """
    t = "\n".join([*contesto, str((meta or {}).get("titolo") or "")])
    cons, sep = bool(_CONSOLIDATO.search(t)), bool(_SEPARATO.search(t))
    if cons == sep:
        return False
    radice = _RADICE_CONSOLIDATO if cons else _RADICE_SEPARATO
    return not radice.search(domanda)


# --- indice, sommario, numeri di pagina

_PAGINA_DOMANDA = re.compile(
    r"\b(?:a|in|su|di) che pagina\b|\bquale pagina\b|\bnumero di pagina\b|\bpagina\s+\d+|"
    r"\bwhich page\b|\bwhat page\b|\bpage number\b|\bon page\s+\d+|\bpage\s+\d+\b|"
    r"\btable of contents\b|\bsommario\b|\bindice (?:generale|dei contenuti|analitico)\b",
    re.IGNORECASE,
)
_PUNTINI_PAGINA = re.compile(r"(?:\.\s?){3,}\s*\d{1,4}\s*$")
_FINE_PAGINA = re.compile(r"^\D{8,}?\s\d{1,3}\s*$")
_PAROLA_INDICE = re.compile(r"\b(?:indice|sommario|contents|table of contents)\b", re.IGNORECASE)


def domanda_di_indice(domanda: str) -> bool:
    """La domanda chiede una pagina, il sommario o l'indice dei contenuti."""
    return bool(_PAGINA_DOMANDA.search(domanda))


def finestra_di_indice(brano: str) -> bool:
    """Il brano è un indice/sommario: molte righe "titolo ... numero di pagina" con numeri crescenti.

    Righe valide: titolo numerato come "1.2 Titolo 15" (``RIGA_INDICE`` della riparazione), puntini di
    guida o testo seguito da un solo numero corto. Servono >= 8 righe così, >= 50% delle righe non vuote
    (30% con la parola "indice"/"contents" in apertura) e numeri non decrescenti nell'80% delle coppie:
    una tabella a una colonna di cifre ha righe simili ma numeri che non crescono.
    """
    riga_indice = _rip().RIGA_INDICE
    righe = [
        r.strip() for r in brano.splitlines() if r.strip() and not PAGE_MARKER_RE.match(r.strip())
    ]
    if len(righe) < 8:
        return False
    numeri = []
    for r in righe:
        if riga_indice.match(r) or _PUNTINI_PAGINA.search(r) or _FINE_PAGINA.match(r):
            m = re.search(r"(\d{1,4})\s*$", r)
            if m:
                numeri.append(int(m.group(1)))
    if len(numeri) < 8:
        return False
    soglia = 0.3 if _PAROLA_INDICE.search(brano[:500]) else 0.5
    if len(numeri) / len(righe) < soglia:
        return False
    coppie = list(zip(numeri, numeri[1:], strict=False))
    return sum(b >= a for a, b in coppie) / len(coppie) >= 0.8


# --- nomi propri che nel brano non ci sono


_MESI = frozenset(
    {
        "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
        "settembre", "ottobre", "novembre", "dicembre", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november", "december",
    }
)  # fmt: skip


def nomi_non_nel_brano(
    domanda: str, brano: str, contesto: Iterable[str] = (), meta: dict | None = None
) -> list[str]:
    """Parole con iniziale maiuscola della domanda assenti alla lettera dal brano, dai titoli e dai dati.

    Usa ``riparazione.d1_nomi_assenti`` (la stessa regola della riparazione: prima parola esclusa,
    >= 4 lettere, possessivo tolto), ma con il vocabolario della sola finestra + titoli + metadati, non
    dell'intero documento: il nome deve stare dove il generatore l'ha letto.
    """
    r = _rip()
    parole: dict[str, str] = {}
    pezzi = [brano, *contesto]
    for w in re.findall(r"[\wÀ-ÿ’'-]+", "\n".join(pezzi)):
        for forma in (
            w,
            *re.split(r"['’-]", w),
        ):  # dell'Assemblea -> Assemblea, Emilia-Romagna -> Emilia
            if forma:
                parole.setdefault(r.norm(forma), forma)
    dati = " ".join(str((meta or {}).get(k) or "") for k in ("emittente", "titolo", "anno", "tipo"))
    return [
        x["parola"]
        for x in r.d1_nomi_assenti(domanda, parole, dati)
        if r.norm(x["parola"]) not in _MESI  # "July" per "Jul 2025": non è un nome alterato
    ]


# --- frasi che non reggono da sole (italiano e inglese)

_SOSTANTIVI_IT = (
    r"(?:bilancio|tabella|testo|documento|relazione|rapporto|report|prospetto|grafico|figura|sezione|"
    r"paragrafo|capitolo|nota|allegato|scheda|manuale|presentazione|brano|passo)"
)
_DEITTICO_IT = re.compile(
    r"\b(?:nel|nella|nei|nelle|dal|dalla|dai|dalle|secondo|in base a(?:l|lla|i|lle)?|come da|"
    r"stando a(?:l|lla)?)\s+(?:(?:il|lo|la|l['’])\s*)?" + _SOSTANTIVI_IT + r"\b",
    re.IGNORECASE,
)
_SOSTANTIVI_EN = (
    r"(?:table|text|document|report|annual report|financial statements|statements?|passage|section|"
    r"chart|figure|presentation|manual|paper|note|appendix|schedule)"
)
_DEITTICO_EN = re.compile(
    r"\b(?:in|from|according to|as per|based on|as shown in|as stated in|per)\s+(?:the|this)\s+"
    + _SOSTANTIVI_EN
    + r"\b",
    re.IGNORECASE,
)
_PREP_QUALIFICA = re.compile(
    r"^(?:di|del|dello|della|dei|degli|delle|dell['’]|of|for|by|from)\b", re.I
)


def _qualificata(coda: str) -> bool:
    """Dopo la frase, fino a fine clausola, c'è un nome, un anno, una data o una specifica."""
    coda = coda.strip()
    if _PREP_QUALIFICA.match(coda):
        return True
    clausola = re.split(r"[,;:?!]", coda, maxsplit=1)[0]
    parole = re.findall(r"[^\s,;:?!.]+", clausola)
    return any(re.search(r"\d", p) or p[:1].isupper() or p[:1] in "\"'«“‘" for p in parole)


_EMITTENTE_GENERICO = frozenset(
    {"banca", "gruppo", "group", "holding", "societa", "società", "company", "bank", "corporation"}
)


def _emittente_nella_domanda(domanda: str, meta: dict | None) -> bool:
    """Una parola significativa (>= 5 lettere, non generica) dell'emittente compare nella domanda."""
    d = domanda.lower()
    for w in re.findall(r"[\wÀ-ÿ]{5,}", str((meta or {}).get("emittente") or "").lower()):
        if w not in _EMITTENTE_GENERICO and w in d:
            return True
    return False


def deittico_non_autonomo(domanda: str, meta: dict | None = None) -> str | None:
    """Frase che rimanda al passaggio senza nominare il documento ("nella tabella", "nel bilancio"...).

    ``None`` se non ce ne sono. Il documento si considera nominato se: il sostantivo ha l'iniziale
    maiuscola ("la Relazione", "the Annual Report"); subito dopo c'è una preposizione ("nel bilancio di
    Alfa") o, fino a fine clausola, una parola maiuscola, una cifra o delle virgolette ("nella tabella EU
    REM3", "in the report 2023"); oppure la domanda contiene l'emittente dei metadati (``meta``). Le
    frasi già escluse da ``_DIPENDENTE`` e dai RIMANDI della riparazione restano un motivo a parte
    (``dipende_dal_passaggio``).
    """
    for rx in (_DEITTICO_IT, _DEITTICO_EN):
        for m in rx.finditer(domanda):
            if m.group(0).split()[-1][:1].isupper() or _qualificata(domanda[m.end() :]):
                continue
            if _emittente_nella_domanda(domanda, meta):
                continue
            return m.group(0).lower()
    return None


def rimando_al_passaggio(domanda: str) -> bool:
    """``_DIPENDENTE`` più i RIMANDI della riparazione ("secondo il passo", "in the excerpt"...)."""
    from ar.data.riparazione_fasi import RIMANDI

    return bool(_DIPENDENTE.search(domanda) or RIMANDI.search(domanda.lower()))


# --- frammenti


def e_frammento(risposta: str, tipo: str) -> bool:
    """Risposta senza parole a sufficienza per dire di cosa parla: resti di grafico o solo cifre.

    Puntuale: servono >= 3 parole alfabetiche e lettere >= 35% dei caratteri non spazio. Riga di tabella:
    almeno 3 lettere (l'etichetta della riga).
    """
    parole = re.findall(r"[^\W\d_]{2,}", risposta)
    lettere = sum(c.isalpha() for c in risposta)
    if tipo == "tabella":
        return lettere < 3
    non_spazi = len(re.sub(r"\s", "", risposta)) or 1
    return len(parole) < 3 or lettere / non_spazi < 0.35


# --- intestazione di colonna: stessa regola della riparazione (T6, parte deterministica)

_PERIODO = re.compile(
    r"(?<![\d.,])(?:19|20)\d{2}(?![\d,.]\d)|\bfy\s?'?\d{2}\b|\b[1-4]?[hq][1-4]?\s?'?\d{2}\b|"
    r"\b(?:gen|feb|mar|apr|mag|giu|lug|ago|set|ott|nov|dic|jan|may|jun|jul|aug|sep|oct|dec)[a-z]*"
    r"\.?\s+'?\d{2,4}\b|\b\d{1,2}[/.]\d{1,2}[/.](?:\d{2}|\d{4})\b|"
    r"\b(?:anno|year|esercizio|periodo|period|trimestre|quarter|semestre|half|ytd)\b",
    re.IGNORECASE,
)
_UNITA = re.compile(
    r"[€$£%]|\b(?:eur|euro|usd|mln|mld|milion\w*|migliai\w*|miliard\w*|million\w*|thousand\w*|"
    r"billion\w*|bn|bps|basis points|punti|percent\w*|per cento|k€|€m|m€)\b|'000|\b000s\b",
    re.IGNORECASE,
)
_DIDASCALIA = re.compile(r"^\s*(?:tabella|table|figura|figure|prospetto|grafico|chart)\b", re.I)
_NUMERO_CELLA = re.compile(r"^[\(\-−–+]?\d[\d.,]*\)?%?\*?$")


_DATA_NUMERICA = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-](?:\d{2}|\d{4})\b")


def _riga_sopra_di_intestazione(t: str) -> bool:
    """Riga sopra il riquadro della tabella che fa da intestazione: breve, con anno/periodo o unità.

    Non una frase (niente punto, due punti o punto e virgola finali, <= 10 parole) e non una riga di dati.
    """
    t = t.strip()
    if not t or len(t) > 100 or len(t.split()) > 10 or t.endswith((".", ":", ";")):
        return False
    if _rip().riga_di_dati(_DATA_NUMERICA.sub("D", t)):
        return False
    return bool(_PERIODO.search(t) or _UNITA.search(t))


def intestazione_di_tabella_p3(
    d: DocumentoSintesi, span: tuple[int, int]
) -> tuple[int, int] | None:
    """Righe d'intestazione sopra la riga di risposta, con il codice della riparazione (parte di T6 in codice).

    ``tabella_della_riga`` -> ``candidati_intestazione`` (3 righe sopra la tabella + prime <= 4 della
    tabella) -> ``euristica_intestazione`` (righe della tabella fino alla prima riga di dati) ->
    ``span_da_candidati`` (righe consecutive e contigue, un solo intervallo). Tre precisazioni locali:

    - se la riga di risposta segue solo righe d'intestazione, ha anni o date e nessun altro numero, è essa
      stessa un'intestazione: ``None``;
    - le date numeriche ("31.12.2023") non contano come dati nell'euristica (``riga_di_dati`` le prende
      per numeri e spezzerebbe l'intestazione);
    - le righe immediatamente sopra il riquadro che sembrano intestazione (``_riga_sopra_di_intestazione``:
      anno/periodo o unità, niente frasi) si premettono: sono i candidati "sopra" di T6, scelti con una
      regola letterale invece che con un LLM.

    ``None`` se la tabella non si ricostruisce dai blocchi o non resta nessuna riga d'intestazione sopra
    la risposta: il filtro scarta la riga (intestazione assente).
    """
    ctx = d.contesto()
    if ctx is None:
        return None
    r = _rip()
    trovata = ctx.struttura.tabella_della_riga(span[0])
    if trovata is None:
        return None
    righe, idx = trovata
    cand = r.candidati_intestazione(d.testo, righe, idx)
    mascherati = [{**c, "testo": _DATA_NUMERICA.sub("D", c["testo"])} for c in cand]
    ids = r.euristica_intestazione(mascherati)
    riga_risposta = d.testo[righe[idx].start : righe[idx].end]
    if (
        idx == len(ids)
        and _PERIODO.search(riga_risposta)
        and not any(
            _NUMERO_CELLA.match(t) and not r.ANNO.match(t)
            for t in _DATA_NUMERICA.sub("D", riga_risposta).split()
        )
    ):
        return None  # la risposta è essa stessa una riga d'intestazione (parole e anni/date, niente dati)
    catena: list[int] = []
    for c in reversed([c for c in cand if c["origine"] == "sopra"]):
        if not _riga_sopra_di_intestazione(c["testo"]):
            break
        catena.insert(0, c["id"])
    if catena and not ids:  # la catena deve toccare la prima riga della tabella
        ultima = next(c for c in cand if c["id"] == catena[-1])
        if d.testo[ultima["end"] : righe[0].start].strip():
            catena = []
    tutti = [*catena, *ids]
    ris = r.span_da_candidati(cand, tutti) if tutti else None
    if ris is None and catena:  # catena e righe della tabella non contigue: solo la tabella
        ris = r.span_da_candidati(cand, ids) if ids else None
    if ris is None or ris[1] > span[0]:
        return None
    return ris[0], ris[1]


def valuta_intestazione(header_text: str | None, risposta: str) -> list[str]:
    """Motivi per cui l'intestazione non basta a leggere la riga di risposta (lista vuota se va bene).

    - ``intestazione_assente``: nessuna riga d'intestazione;
    - ``intestazione_dati``: una riga dell'intestazione è una riga di dati (regola ``riga_di_dati``);
    - ``intestazione_didascalia``: una sola riga che è una didascalia ("Tabella 3 - ...", "Figure 2");
    - ``intestazione_senza_periodo_ne_unita``: la riga ha >= 2 celle numeriche e l'intestazione non ha
      nessun anno/periodo ("2023", "Dec 23", "FY24", "1H25") né unità ("%", "€", "migliaia", "million");
    - ``intestazione_colonne_insufficienti``: le celle numeriche della riga sono più delle etichette
      (parole di >= 2 lettere e anni) dell'intestazione: non può nominare ogni colonna.
    """
    if not header_text or not header_text.strip():
        return ["intestazione_assente"]
    r = _rip()
    righe = [x for x in header_text.splitlines() if x.strip()]
    motivi = []
    if any(r.riga_di_dati(_DATA_NUMERICA.sub("D", x)) for x in righe):
        motivi.append("intestazione_dati")
    if len(righe) == 1 and _DIDASCALIA.match(righe[0]):
        motivi.append("intestazione_didascalia")
    n_num = sum(1 for t in risposta.split() if _NUMERO_CELLA.match(t))
    if n_num >= 2:
        if not _PERIODO.search(header_text) and not _UNITA.search(header_text):
            motivi.append("intestazione_senza_periodo_ne_unita")
        senza_date = _DATA_NUMERICA.sub(" ", header_text)
        etichette = len(_DATA_NUMERICA.findall(header_text)) + len(
            re.findall(r"[^\W\d_]{2,}|(?<!\d)(?:19|20)\d{2}(?!\d)|[%€$£]", senza_date)
        )
        if n_num > etichette:
            motivi.append("intestazione_colonne_insufficienti")
    return motivi


def motivi_di_scarto_p3(
    domanda: str,
    citazione: str,
    lingua: str,
    *,
    brano: str,
    contesto: Iterable[str] = (),
    meta: dict | None = None,
    tipo: str = "puntuale",
    header_text: str | None = None,
) -> list[str]:
    """I motivi di p2 (lunghezze, rimandi, copia, lingua) più i filtri letterali di p3.

    A differenza di p2 la domanda può arrivare a ``MAX_DOMANDA_P3`` caratteri (l'ambito la allunga).
    """
    contesto = list(contesto)
    m = [x for x in motivi_di_scarto(domanda, citazione, lingua) if x != "lunghezza_domanda"]
    if not MIN_DOMANDA <= len(domanda) <= MAX_DOMANDA_P3:
        m.append("lunghezza_domanda")
    if rimando_al_passaggio(domanda) and "dipende_dal_passaggio" not in m:
        m.append("dipende_dal_passaggio")
    if deittico_non_autonomo(domanda, meta):
        m.append("deittico_non_autonomo")
    if domanda_di_indice(domanda):
        m.append("domanda_di_indice")
    if _rip().d3_indice(citazione, header_text):
        m.append("risposta_di_indice")
    if e_frammento(citazione, tipo):
        m.append("frammento")
    if nomi_non_nel_brano(domanda, brano, contesto, meta):
        m.append("nome_non_nel_brano")
    if manca_ambito(domanda, contesto, meta):
        m.append("manca_ambito")
    if tipo == "tabella":
        m += valuta_intestazione(header_text, citazione)
    return m


# ----------------------------------------------------------------------------------
# client
# ----------------------------------------------------------------------------------


class ClientStrata:
    """Client minimo dell'API OpenAI di ``serve/server.py`` (``parallel: 1``: una richiesta alla volta)."""

    def __init__(
        self,
        base: str = "http://127.0.0.1:8080",
        *,
        timeout: float = 1800.0,
        modello: str | None = None,
    ):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.modello = modello

    def _chiama(
        self, percorso: str, corpo: dict | None = None, timeout: float | None = None
    ) -> dict:
        req = urllib.request.Request(
            self.base + percorso,
            data=None if corpo is None else json.dumps(corpo).encode(),
            headers={"Content-Type": "application/json"},
            method="GET" if corpo is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:  # noqa: S310 (localhost)
            return json.loads(r.read().decode("utf-8"))

    def pronto(self) -> bool:
        try:
            self._chiama("/health", timeout=5)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def nome_modello(self) -> str:
        if self.modello:
            return self.modello
        try:
            dati = self._chiama("/v1/models", timeout=10).get("data") or []
            self.modello = dati[0]["id"] if dati else "strata"
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            self.modello = "strata"
        return self.modello

    def chat(
        self,
        messaggi: list[dict],
        *,
        max_token: int,
        temperatura: float,
        ragionamento: bool = False,
    ) -> dict:
        """Una completion. Restituisce testo, token e secondi (anche dai ``timings`` del server)."""
        corpo = {
            "model": self.nome_modello(),
            "messages": messaggi,
            "max_tokens": max_token,
            "temperature": temperatura,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": bool(ragionamento)},
        }
        t0 = time.perf_counter()
        r = self._chiama("/v1/chat/completions", corpo)
        dt = time.perf_counter() - t0
        scelta = (r.get("choices") or [{}])[0]
        uso = r.get("usage") or {}
        return {
            "testo": (scelta.get("message") or {}).get("content") or "",
            "finish": scelta.get("finish_reason"),
            "prompt_token": uso.get("prompt_tokens"),
            "output_token": uso.get("completion_tokens"),
            "secondi": round(dt, 3),
            "timings": r.get("timings"),
        }


# ----------------------------------------------------------------------------------
# generazione
# ----------------------------------------------------------------------------------


@dataclass
class DocumentoSintesi:
    doc_id: str
    testo: str
    meta: dict
    lingua: str
    righe_tabella: list[tuple[int, int]] = field(default_factory=list)
    intestazioni: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    split: str = "dev"
    cartella: Path | None = None  # data/extracted/<doc_id>: serve a p3 (heading, tabelle, testate)
    _ctx: object = field(default=None, repr=False, compare=False)

    def contesto(self):
        """``riparazione.DocContesto`` del documento (testo, blocchi, testate correnti) o ``None``.

        ``None`` senza ``cartella`` o senza ``text.txt``: p3 ripiega su metadati e intestazioni p2.
        Il ``text.txt`` della cartella deve coincidere con ``testo`` (gli offset sono gli stessi).
        """
        if self._ctx is None:
            c = self.cartella
            if c is None or not (Path(c) / "text.txt").is_file():
                self._ctx = False
            else:
                r = _rip()
                ctx = r.DocContesto(self.doc_id, Path(c))
                if not (Path(c) / "blocks.parquet").is_file():
                    ctx._struttura = r.Struttura([], [], [])  # noqa: SLF001 (nessun blocco: niente heading)
                self._ctx = ctx
        return self._ctx or None


def _leggi_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for r in p.read_text("utf-8").splitlines():
        if r.strip():
            try:
                out.append(json.loads(r))
            except json.JSONDecodeError:
                continue  # riga troncata da un'interruzione: la finestra si rifà
    return out


def _accoda(p: Path, riga: dict) -> None:
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(riga, ensure_ascii=False) + "\n")
        f.flush()


def pianifica_finestre(
    docs: Iterable[DocumentoSintesi], *, token_finestra: int, per_documento: int, seed: int = 0
) -> list[tuple[DocumentoSintesi, Finestra]]:
    """Finestre sparse per tutti i documenti, in giro tra i documenti (round-robin) per spargere le domande."""
    rng = random.Random(seed)
    code: list[list[tuple[DocumentoSintesi, Finestra]]] = []
    for d in docs:
        fin = finestre_documento(d.doc_id, d.testo, token_finestra=token_finestra)
        if len(fin) > per_documento:  # sparse: una ogni tanto, non le prime
            passo = len(fin) / per_documento
            # intervalli [floor(i*passo), floor((i+1)*passo)) disgiunti e non vuoti (passo > 1):
            # niente finestre doppie
            fin = [
                fin[rng.randrange(int(i * passo), max(int(i * passo) + 1, int((i + 1) * passo)))]
                for i in range(per_documento)
            ]
        rng.shuffle(fin)
        code.append([(d, f) for f in fin])
    rng.shuffle(code)
    out = []
    while any(code):
        for c in code:
            if c:
                out.append(c.pop())
    return out


FINESTRA_CONTROLLO = 12


def _causa_interruzione(recenti: list[tuple[int, bool, bool]]) -> str | None:
    """Fermarsi presto quando nessuno guarda: 12 finestre di fila che non rendono niente.

    Cause tipiche: il ragionamento che spunta nonostante ``enable_thinking: false`` e mangia i
    token (``finish=length``), un JSON che il modello non sa produrre, citazioni mai letterali.
    """
    if len(recenti) < FINESTRA_CONTROLLO:
        return None
    if sum(a for a, _, _ in recenti) == 0:
        return f"nessuna domanda accettata nelle ultime {FINESTRA_CONTROLLO} finestre"
    if sum(1 for _, j, _ in recenti if j) >= 0.75 * FINESTRA_CONTROLLO:
        return "il modello non produce JSON valido (>= 75% delle ultime finestre)"
    if sum(1 for _, _, t in recenti if t) >= 0.75 * FINESTRA_CONTROLLO:
        return "risposte troncate da max_tokens (finish=length) nel 75% delle ultime finestre"
    return None


def genera(
    docs: list[DocumentoSintesi],
    client: ClientStrata,
    out_dir: Path,
    nome_run: str,
    *,
    obiettivo: int = 200,
    domande_per_finestra: int = 3,
    token_finestra: int = 3000,
    finestre_per_documento: int = 8,
    max_per_documento: int | None = None,
    temperatura: float = 0.7,
    max_token: int = 900,
    scadenza: float | None = None,
    seed: int = 0,
    avanzamento: Callable[[dict], None] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    """Genera domande fino a ``obiettivo`` accettate, alla scadenza (epoch) o a finestre finite.

    Riprende da dove si era fermata: le finestre già tentate (``tentativi.jsonl``) si saltano e le
    domande già accettate contano. Un documento non supera ``max_per_documento`` domande.

    ``prompt_version``: ``p2`` (default, comportamento originale) o ``p3`` (contesto di sezione nel
    prompt, intestazione di tabella a più righe, filtri letterali; vedi ``motivi_di_scarto_p3``). Un
    run si riprende solo con la stessa versione: usare un ``nome_run`` nuovo per p3.
    """
    if prompt_version not in PROMPT_VERSIONI:
        raise ValueError(
            f"prompt_version sconosciuta: {prompt_version!r} (ammesse {PROMPT_VERSIONI})"
        )
    p3 = prompt_version == "p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    f_dom = out_dir / f"{nome_run}.jsonl"
    f_try = out_dir / f"{nome_run}.tentativi.jsonl"
    accettate = _leggi_jsonl(f_dom)
    precedenti = _leggi_jsonl(f_try)
    versioni = {t.get("versione", "p2") for t in precedenti} | {
        r.get("generator", {}).get("prompt_version", "p2") for r in accettate
    }
    if versioni - {prompt_version}:
        raise ValueError(
            f"il run {nome_run!r} ha già righe {sorted(versioni)}: per {prompt_version} serve un nome nuovo"
        )
    tentate = {t["wid"] for t in precedenti}
    per_doc: dict[str, int] = {}
    for r in accettate:
        per_doc[r["doc_id"]] = per_doc.get(r["doc_id"], 0) + 1
    visti = {_chiave(r["question"]).lower() for r in accettate}
    tetto = max_per_documento or max(4, -(-3 * obiettivo // (2 * max(len(docs), 1))))
    stat = {"finestre": 0, "json_non_valido": 0, "scartate": {}, "accettate_ora": 0, "errori": 0}
    recenti: list[
        tuple[int, bool, bool]
    ] = []  # (accettate, json non valido, troncata) per finestra

    for d, fin in pianifica_finestre(
        docs, token_finestra=token_finestra, per_documento=finestre_per_documento, seed=seed
    ):
        if len(accettate) >= obiettivo or (scadenza and time.time() > scadenza):
            break
        if fin.wid in tentate or per_doc.get(d.doc_id, 0) >= tetto:
            continue
        brano = d.testo[fin.start : fin.end]
        contesto: list[str] = []
        if p3:
            if finestra_di_indice(
                brano
            ):  # sommario: niente chiamata, la finestra conta come tentata
                _accoda(
                    f_try,
                    {
                        "wid": fin.wid,
                        "doc_id": d.doc_id,
                        "pagine": list(fin.pagine),
                        "versione": prompt_version,
                        "secondi": 0.0,  # stessi campi di una finestra normale (il riepilogo li somma)
                        "prompt_token": None,
                        "output_token": None,
                        "finish": None,
                        "grezzo": "",
                        "proposte": 0,
                        "accettate": 0,
                        "scarti": ["finestra_di_indice"],
                    },
                )
                tentate.add(fin.wid)
                stat["scartate"]["finestra_di_indice"] = (
                    stat["scartate"].get("finestra_di_indice", 0) + 1
                )
                continue
            contesto = contesto_finestra(d, fin)
        try:
            ris = client.chat(
                messaggi_generazione(
                    d.meta,
                    brano,
                    d.lingua,
                    domande_per_finestra,
                    versione=prompt_version,
                    contesto=contesto,
                    ambito=rileva_ambito([*contesto, brano]) if p3 else (),
                ),
                max_token=max_token,
                temperatura=temperatura,
            )
        except (urllib.error.URLError, OSError, ValueError) as e:
            stat["errori"] += 1
            if stat["errori"] >= 5:  # il server è morto: non si brucia la finestra, si esce
                stat["interrotto"] = f"errori ripetuti: {e}"
                break
            continue
        stat["finestre"] += 1
        obj = estrai_json(ris["testo"])
        riga = {
            "wid": fin.wid,
            "doc_id": d.doc_id,
            "pagine": list(fin.pagine),
            "versione": prompt_version,
            "secondi": ris["secondi"],
            "prompt_token": ris["prompt_token"],
            "output_token": ris["output_token"],
            "finish": ris["finish"],
            "grezzo": ris["testo"][
                :8000
            ],  # per riprovare il confronto offline con un normalizzatore migliore
            "proposte": 0,
            "accettate": 0,
            "scarti": [],
        }
        if obj is None:
            stat["json_non_valido"] += 1
            riga["scarti"].append("json_non_valido")
        for domanda, citazione in coppie_dalla_risposta(obj or {}):
            riga["proposte"] += 1
            span = trova_citazione(d.testo, fin, citazione)
            motivi = [] if span else ["citazione_non_trovata"]
            tipo, testa = "puntuale", None
            if span:
                tipo = tipo_della_risposta(span, d.righe_tabella)
                if tipo == "tabella":
                    testa = (
                        intestazione_di_tabella_p3(d, span)
                        if p3 and d.contesto() is not None
                        else intestazione_della_risposta(span, d.intestazioni)
                    )
            if p3:
                motivi += motivi_di_scarto_p3(
                    domanda,
                    citazione,
                    d.lingua,
                    brano=brano,
                    contesto=contesto,
                    meta=d.meta,
                    tipo=tipo,
                    header_text=d.testo[testa[0] : testa[1]] if testa else None,
                )
            else:
                motivi += motivi_di_scarto(domanda, citazione, d.lingua)
            if _chiave(domanda).lower() in visti:
                motivi.append("duplicata")
            if motivi:
                riga["scarti"].append(
                    {"domanda": domanda[:300], "citazione": citazione[:300], "motivi": motivi}
                )
                for m in motivi:
                    stat["scartate"][m] = stat["scartate"].get(m, 0) + 1
                continue
            qid = (
                "sy-"
                + hashlib.sha1(f"{nome_run}:{d.doc_id}:{span}:{domanda}".encode()).hexdigest()[:10]
            )
            rec = {
                "qid": qid,
                "doc_id": d.doc_id,
                "type": tipo,
                "question": domanda,
                # risposta per prima; per le righe di tabella segue l'intestazione della tabella
                "answer_char_spans": [list(span)] + ([list(testa)] if testa else []),
                "answer_text": d.testo[
                    span[0] : span[1]
                ],  # il testo vero, non la copia del modello
                "header_text": d.testo[testa[0] : testa[1]] if testa else None,
                "hop2": None,
                "lingua": d.lingua,
                "generator": {
                    "model": client.modello or "strata",
                    "prompt_version": prompt_version,
                    "temperature": temperatura,
                    **({"context_lines": contesto} if p3 else {}),
                },
                "finestra": [fin.start, fin.end],
                "pagine": list(fin.pagine),
                "teacher_filter": None,
                "split": d.split,
            }
            _accoda(f_dom, rec)
            accettate.append(rec)
            visti.add(_chiave(domanda).lower())
            per_doc[d.doc_id] = per_doc.get(d.doc_id, 0) + 1
            riga["accettate"] += 1
            stat["accettate_ora"] += 1
        _accoda(f_try, riga)
        tentate.add(fin.wid)
        recenti.append((riga["accettate"], obj is None, ris["finish"] == "length"))
        del recenti[:-FINESTRA_CONTROLLO]
        causa = _causa_interruzione(recenti)
        if causa:
            stat["interrotto"] = causa
            break
        if avanzamento:
            # il totale va per ultimo: ``riga["accettate"]`` è il conto della sola finestra
            avanzamento({**riga, "accettate": len(accettate), "finestre": stat["finestre"]})
    stat["accettate_totali"] = len(accettate)
    return stat


# ----------------------------------------------------------------------------------
# controllo di risposta (campione): la domanda trova la propria risposta?
# ----------------------------------------------------------------------------------

_GIUDICE = (
    "You check a search question against a passage. Reply with ONLY a JSON object "
    '{"quote": "<the verbatim sentence or table row of the passage that answers the question, '
    'or empty if none>", "standalone": true|false}. "standalone" is true when the question names '
    "enough specific context (issuer, product, year, subject) to identify its answer in a large archive "
    "without seeing the passage, false when it is vague or refers to the passage."
)


def giudica(client: ClientStrata, d: DocumentoSintesi, rec: dict, *, max_token: int = 400) -> dict:
    """Una chiamata di controllo: la risposta indicata dal modello coincide con la citazione registrata?"""
    s, e = rec["finestra"]
    brano = d.testo[s:e]
    msg = [
        {"role": "system", "content": _GIUDICE},
        {
            "role": "user",
            "content": f"QUESTION: {rec['question']}\n\n--- PASSAGE ---\n{brano}\n--- END ---",
        },
    ]
    ris = client.chat(msg, max_token=max_token, temperatura=0.0)
    obj = estrai_json(ris["testo"]) or {}
    citazione = obj.get("quote") if isinstance(obj.get("quote"), str) else ""
    span = (
        trova_citazione(d.testo, Finestra(d.doc_id, s, e, tuple(rec["pagine"])), citazione)
        if citazione
        else None
    )
    gs, ge = rec["answer_char_spans"][0]
    iou = 0.0
    if span:
        inter = max(0, min(ge, span[1]) - max(gs, span[0]))
        iou = inter / max(ge - gs + (span[1] - span[0]) - inter, 1)
    return {
        "qid": rec["qid"],
        "ritrovata": iou >= 0.5,
        "iou": round(iou, 3),
        "autonoma": obj.get("standalone") is True,
        "secondi": ris["secondi"],
    }
