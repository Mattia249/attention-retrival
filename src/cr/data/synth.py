"""Synthetic question generation with the local LLM (Strata, OpenAI API on :8080).

Phase: M0-S3-T2 (extended in M3-S9-T1).
Contract: docs/02-data-formats.md §Synthetic Data.

The generator sees a **few-page window** (a few thousand tokens), never the full document:
with ``parallel: 1``, a 200K-token prefill stalls the queue. For each window it asks for
standalone questions whose answers are **verbatim quotes**. Each quote is matched back against
``text.txt``; non-verbatim or ambiguous quotes are discarded so ``answer_char_spans`` are
verified, never assumed.

No constrained decoding grammar: JSON relies on prompting + validation. Each window attempt
is appended to ``<run>.tentativi.jsonl`` (outcomes + rejection reasons) so restarts skip
already-attempted windows.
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

PROMPT_VERSION = "p2"  # p2: table rows require row label + column in question, header in spans
# p3: generator-side fixes for repair defects: section/running context in prompt,
# scope/edition qualifiers, multi-row table headers, deterministic literal filters.
PROMPT_VERSIONS = ("p2", "p3")
MAX_QUESTION_P3 = 400  # scope and edition lengthen questions
PAGE_MARKER_RE = re.compile(r"^\[\[(?:page|pagina) (\d+)\]\]$", re.MULTILINE)
CHARS_PER_TOKEN = 3.0  # conservative: tables/numbers cost more tokens than running English prose
MIN_QUOTE, MAX_QUOTE = 15, 400
MIN_QUESTION, MAX_QUESTION = 25, 320
MAX_COMMON_RUN = 6  # max consecutive quote words allowed inside the question

# Phrases that tie a question to the local excerpt: ambiguous across a multi-document archive.
_DEPENDENT_RE = re.compile(
    r"\b(il testo|questo testo|questo documento|il passaggio|questo passaggio|la pagina|"
    r"qui sopra|di seguito|the text|this text|this document|the passage|this passage|the page|"
    r"above|below|as mentioned|il brano|the excerpt|l'estratto|the extract)\b",
    re.IGNORECASE,
)

_STOP = {
    "it": [
        "il", "lo", "la", "i", "gli", "le", "di", "del", "della", "dei", "delle", "che", "per",
        "con", "non", "una", "un", "è", "sono", "nel", "nella", "e", "in", "da", "al", "alla",
        "come", "più", "anno",
    ],
    "en": [
        "the", "of", "and", "to", "in", "is", "are", "for", "with", "that", "this", "was", "were",
        "by", "on", "as", "at", "from", "or", "be", "it", "an", "which",
    ],
}  # fmt: skip


def detect_language(text: str) -> str:
    words = re.findall(r"[a-zà-öø-ÿ']+", text.lower())
    if len(words) < 4:
        return "?"
    scores = {lg: sum(1 for w in words if w in set(ws)) for lg, ws in _STOP.items()}
    return max(scores, key=scores.get) if max(scores.values()) else "?"


# ----------------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    doc_id: str
    start: int  # char offset in extracted text
    end: int
    pages: tuple[int, int]  # first and last page (0-based)

    @property
    def wid(self) -> str:
        return f"{self.doc_id}:{self.start}-{self.end}"


def text_pages(text: str) -> list[tuple[int, int, int]]:
    """``(page_num, body_start, end)`` for each page; ``body_start`` skips the marker."""
    markers = list(PAGE_MARKER_RE.finditer(text))
    out = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        out.append((int(m.group(1)), m.end() + 1, end))
    return out


def doc_windows(
    doc_id: str,
    text: str,
    *,
    window_tokens: int = 3000,
    min_chars: int = 800,
    min_alpha: float = 0.35,
    skip_pages: int = 2,
) -> list[Window]:
    """Non-overlapping contiguous page windows of roughly ``window_tokens`` tokens.

    Skips the first ``skip_pages`` pages (cover/ToC) and low-letter windows (tables of digits or
    images only).
    """
    budget = int(window_tokens * CHARS_PER_TOKEN)
    pages = [p for p in text_pages(text) if p[0] >= skip_pages]
    out: list[Window] = []
    current: list[tuple[int, int, int]] = []

    def close() -> None:
        if not current:
            return
        s, e = current[0][1], current[-1][2]
        t = text[s:e]
        letters = sum(c.isalpha() for c in t)
        if len(t.strip()) >= min_chars and letters / max(len(t), 1) >= min_alpha:
            out.append(Window(doc_id, s, e, (current[0][0], current[-1][0])))

    for p in pages:
        length = sum(x[2] - x[1] for x in current) + (p[2] - p[1])
        if current and length > budget:
            close()
            current = []
        current.append(p)
    close()
    return out


# ----------------------------------------------------------------------------------
# Prompts and responses (system strings byte-frozen for reproducibility)
# ----------------------------------------------------------------------------------

_INSTRUCTIONS = {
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


_INSTRUCTIONS_P3 = {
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
        "details), the edition or year and, when the passage or the titles show it, the SCOPE of "
        "the data: consolidated or standalone/separate financial statements, country, segment, "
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


def gen_messages(
    meta: dict,
    passage: str,
    lang: str,
    n: int,
    *,
    version: str = "p2",
    context: Iterable[str] = (),
    scope: Iterable[str] = (),
) -> list[dict]:
    """Generator chat messages. ``p2`` is the original prompt; ``p3`` adds autonomy/scope rules,
    section headers (``context``), and scope cues (``scope``).
    """
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version: {version!r}")
    instructions = _INSTRUCTIONS_P3 if version == "p3" else _INSTRUCTIONS
    lang = lang if lang in instructions else "en"
    system = instructions[lang].format(n=n, minc=MIN_QUOTE, maxc=MAX_QUOTE)
    body = (
        f"Emittente / issuer: {meta.get('emittente', '?')}\n"
        f"Titolo / title: {meta.get('titolo', '?')}\n"
        f"Anno / year: {meta.get('anno', '?')}\n"
        f"Tipo / type: {meta.get('tipo', '?')}\n"
    )
    if version == "p3":
        context, scope = list(context), list(scope)
        if context:
            body += (
                "Sezione e intestazioni di pagina / section and running headers (solo contesto, "
                "la citazione va presa dal brano): " + " | ".join(context) + "\n"
            )
        if scope:
            body += "Ambito rilevato / scope cues: " + ", ".join(scope) + "\n"
    body += f"\n--- BRANO / PASSAGE ---\n{passage}\n--- FINE / END ---"
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def extract_json(text: str) -> dict | None:
    """Return the first JSON object found in model output (even inside code fences or prose)."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.MULTILINE).strip()
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = t.find("{", start + 1)
    return None


def pairs_from_response(obj: dict) -> list[tuple[str, str]]:
    """Extract ``(question, quote)`` pairs from parsed JSON (accepting Italian and English keys)."""
    items = obj.get("domande") or obj.get("questions") or obj.get("items") or []
    out = []
    if not isinstance(items, list):
        return out
    for x in items:
        if not isinstance(x, dict):
            continue
        q = x.get("domanda") or x.get("question")
        c = x.get("citazione") or x.get("quote") or x.get("risposta") or x.get("answer")
        if isinstance(q, str) and isinstance(c, str):
            out.append((q.strip(), c.strip()))
    return out


# ----------------------------------------------------------------------------------
# Quote matching and filters
# ----------------------------------------------------------------------------------


def _key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip()


_TRANS = str.maketrans(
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


def normalize_with_indices(t: str) -> tuple[str, list[int]]:
    """Normalize typography/whitespace while returning each char's original string offset.

    Standardizes quotes and dashes, collapses whitespace, and joins hyphenated line breaks.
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
                i = k  # hyphenated line break: word continues
                continue
        c = c.translate(_TRANS)
        if c:
            out.append(c)
            idx.append(i)
        i += 1
    return "".join(out), idx


def find_quote(text: str, window: Window, quote: str) -> tuple[int, int] | None:
    """Character offsets of ``quote`` inside ``window`` of ``text``.

    Tries exact unique substring match first, then falls back to typography/whitespace
    normalized match via :func:`normalize_with_indices`. Returns ``None`` if absent or
    non-unique within the window.
    """
    passage = text[window.start : window.end]
    q = quote.strip().strip("\"'«»“”")
    if not q:
        return None
    n = passage.count(q)
    if n == 1:
        i = passage.index(q)
        return window.start + i, window.start + i + len(q)
    if n > 1:
        return None
    bn, idx = normalize_with_indices(passage)
    qn = normalize_with_indices(q)[0].strip()
    if len(qn) < 12:
        return None
    found = [m.start() for m in re.finditer(re.escape(qn), bn)]
    if len(found) != 1:
        return None
    s = found[0]
    return window.start + idx[s], window.start + idx[s + len(qn) - 1] + 1


def max_common_run(question: str, quote: str) -> int:
    """Longest consecutive word run shared between ``quote`` and ``question``."""
    d = re.findall(r"\w+", question.lower())
    c = re.findall(r"\w+", quote.lower())
    if not d or not c:
        return 0
    best = 0
    for i in range(len(c)):
        for k in range(best + 1, len(c) - i + 1):
            seq = c[i : i + k]
            if any(d[j : j + k] == seq for j in range(len(d) - k + 1)):
                best = k
            else:
                break
    return best


def rejection_reasons(question: str, quote: str, lang: str) -> list[str]:
    m = []
    if not MIN_QUESTION <= len(question) <= MAX_QUESTION:
        m.append("question_length")
    if not MIN_QUOTE <= len(quote) <= MAX_QUOTE:
        m.append("quote_length")
    if _DEPENDENT_RE.search(question):
        m.append("passage_dependent")
    if max_common_run(question, quote) > MAX_COMMON_RUN:
        m.append("copies_answer")
    lg = detect_language(question)
    if lg not in ("?", lang):
        m.append("wrong_language")
    return m


def answer_type(span: tuple[int, int], rows_list: list[tuple[int, int]]) -> str:
    """Return ``tabella`` if >= 50% of ``span`` overlaps table rows, else ``puntuale``."""
    s, e = span
    inside = sum(max(0, min(e, b) - max(s, a)) for a, b in rows_list)
    return "tabella" if e > s and inside / (e - s) >= 0.5 else "puntuale"


def table_rows(extracted_dir: Path) -> list[tuple[int, int]]:
    """Character intervals of ``table_row`` blocks in an extracted document."""
    import pyarrow.parquet as pq

    f = extracted_dir / "blocks.parquet"
    if not f.is_file():
        return []
    t = pq.read_table(f, columns=["type", "char_start", "char_end"]).to_pylist()
    return sorted(
        (b["char_start"], b["char_end"])
        for b in t
        if b["type"] == "table_row" and b["char_start"] >= 0
    )


def table_headers(extracted_dir: Path) -> dict[tuple[int, int], tuple[int, int]]:
    """Map each ``table_row`` interval to the first row of its enclosing ``table`` block."""
    import pyarrow.parquet as pq

    f = extracted_dir / "blocks.parquet"
    if not f.is_file():
        return {}
    cols = ["block_id", "page", "x0", "y0", "x1", "y1", "type", "char_start", "char_end"]
    t = pq.read_table(f, columns=cols).to_pylist()
    tables: dict[int, list[dict]] = {}
    for b in t:
        if b["type"] == "table":
            tables.setdefault(b["page"], []).append(b)
    groups: dict[tuple[int, int], list[dict]] = {}
    for b in t:
        if b["type"] != "table_row" or b["char_start"] < 0:
            continue
        cx, cy = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2
        candidates = [
            tb
            for tb in tables.get(b["page"], [])
            if tb["x0"] <= cx <= tb["x1"] and tb["y0"] <= cy <= tb["y1"]
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda tb: (tb["x1"] - tb["x0"]) * (tb["y1"] - tb["y0"]))
        groups.setdefault((b["page"], best["block_id"]), []).append(b)
    out = {}
    for rows in groups.values():
        rows.sort(key=lambda b: b["char_start"])
        head = (rows[0]["char_start"], rows[0]["char_end"])
        for b in rows:
            out[(b["char_start"], b["char_end"])] = head
    return out


def answer_header(
    span: tuple[int, int], headers: dict[tuple[int, int], tuple[int, int]]
) -> tuple[int, int] | None:
    """Return header span for a table-row answer, or ``None`` if non-table or already header."""
    s, e = span
    for (a, b), head in headers.items():
        if a < e and s < b:
            return None if head == (a, b) or (s < head[1] and head[0] < e) else head
    return None


# ----------------------------------------------------------------------------------
# p3: window context, multi-row headers, deterministic filters
# ----------------------------------------------------------------------------------


def _rep():
    from cr.data import repair

    return repair


def _spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def window_context(d: SynthDoc, win: Window, max_items: int = 6) -> list[str]:
    """Section headings and running page headers preceding ``win``."""
    ctx = d.context()
    if ctx is None:
        return []
    raw = [d.text[h.start : h.end] for h in ctx.structure.headings_before(win.start, 3)]
    raw += ctx.nearby_running_headers(win.start, 4)
    out: list[str] = []
    seen: set[str] = set()
    for g in raw:
        t = _spaces(g)[:110]
        k = t.lower()
        if (
            len(t) >= 3
            and not t.isdigit()
            and "[[page" not in t.lower()
            and "[[pagina" not in t.lower()
            and k not in seen
        ):
            seen.add(k)
            out.append(t)
    return out[:max_items]


_CONSOLIDATED = re.compile(r"\bconsolidat\w*|\bconsolidated\b", re.IGNORECASE)
_STANDALONE = re.compile(
    r"bilancio (?:separato|d['’]esercizio|individuale)|\bseparate financial statements\b|"
    r"\bstand-?alone\b|\bindividual financial statements\b|\bparent company financial statements\b",
    re.IGNORECASE,
)
_ROOT_CONSOLIDATED = re.compile(r"consolidat", re.IGNORECASE)
_ROOT_STANDALONE = re.compile(
    r"separat|d['’]esercizio|individual|stand-?alone|parent company|capogruppo", re.IGNORECASE
)
_MONTH_YEAR = re.compile(
    r"\b(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|"
    r"dicembre|january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def detect_scope(texts: Iterable[str]) -> list[str]:
    """Scope cues present in texts: consolidated, standalone, and ``month year`` editions."""
    t = "\n".join(texts)
    out = []
    if _CONSOLIDATED.search(t):
        out.append("consolidato / consolidated")
    if _STANDALONE.search(t):
        out.append("separato / standalone")
    out += [f"edizione / edition: {m.group(0)}" for m in _MONTH_YEAR.finditer(t)][:2]
    return out


def missing_scope(question: str, context: Iterable[str], meta: dict | None = None) -> bool:
    """True when headings indicate ONE unambiguous scope (consolidated vs standalone) omitted by question."""
    t = "\n".join([*context, str((meta or {}).get("titolo") or "")])
    cons, sep = bool(_CONSOLIDATED.search(t)), bool(_STANDALONE.search(t))
    if cons == sep:
        return False
    root = _ROOT_CONSOLIDATED if cons else _ROOT_STANDALONE
    return not root.search(question)


# --- Index / ToC / page numbers

_PAGE_QUESTION = re.compile(
    r"\b(?:a|in|su|di) che pagina\b|\bquale pagina\b|\bnumero di pagina\b|\bpagina\s+\d+|"
    r"\bwhich page\b|\bwhat page\b|\bpage number\b|\bon page\s+\d+|\bpage\s+\d+\b|"
    r"\btable of contents\b|\bsommario\b|\bindice (?:generale|dei contenuti|analitico)\b",
    re.IGNORECASE,
)
_DOTS_PAGE = re.compile(r"(?:\.\s?){3,}\s*\d{1,4}\s*$")
_END_PAGE = re.compile(r"^\D{8,}?\s\d{1,3}\s*$")
_INDEX_WORD = re.compile(r"\b(?:indice|sommario|contents|table of contents)\b", re.IGNORECASE)


def is_index_question(question: str) -> bool:
    """True when the question asks for a page number, ToC, or index."""
    return bool(_PAGE_QUESTION.search(question))


def is_index_window(passage: str) -> bool:
    """True when ``passage`` resembles a Table of Contents with ascending page numbers."""
    index_row = _rep().INDEX_ROW_RE
    lines = [
        r.strip() for r in passage.splitlines() if r.strip() and not PAGE_MARKER_RE.match(r.strip())
    ]
    if len(lines) < 8:
        return False
    nums = []
    for r in lines:
        if index_row.match(r) or _DOTS_PAGE.search(r) or _END_PAGE.match(r):
            m = re.search(r"(\d{1,4})\s*$", r)
            if m:
                nums.append(int(m.group(1)))
    if len(nums) < 8:
        return False
    thresh = 0.3 if _INDEX_WORD.search(passage[:500]) else 0.5
    if len(nums) / len(lines) < thresh:
        return False
    pairs = list(zip(nums, nums[1:], strict=False))
    return sum(b >= a for a, b in pairs) / len(pairs) >= 0.8


# --- Capitalized entities missing from the passage

_MONTHS = frozenset(
    {
        "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
        "settembre", "ottobre", "novembre", "dicembre", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november", "december",
    }
)  # fmt: skip


def names_not_in_passage(
    question: str, passage: str, context: Iterable[str] = (), meta: dict | None = None
) -> list[str]:
    """Capitalized non-initial question tokens (>= 4 chars) absent from passage/context/metadata."""
    r = _rep()
    words: dict[str, str] = {}
    parts = [passage, *context]
    for w in re.findall(r"[\wÀ-ÿ’'-]+", "\n".join(parts)):
        for form in (w, *re.split(r"['’-]", w)):
            if form:
                words.setdefault(r.norm(form), form)
    meta_txt = " ".join(str((meta or {}).get(k) or "") for k in ("emittente", "titolo", "anno", "tipo"))
    return [
        x["word"]
        for x in r.d1_missing_names(question, words, meta_txt)
        if r.norm(x["word"]) not in _MONTHS
    ]


# --- Non-standalone deictic references

_NOUNS_IT = (
    r"(?:bilancio|tabella|testo|documento|relazione|rapporto|report|prospetto|grafico|figura|sezione|"
    r"paragrafo|capitolo|nota|allegato|scheda|manuale|presentazione|brano|passo)"
)
_DEICTIC_IT = re.compile(
    r"\b(?:nel|nella|nei|nelle|dal|dalla|dai|dalle|secondo|in base a(?:l|lla|i|lle)?|come da|"
    r"stando a(?:l|lla)?)\s+(?:(?:il|lo|la|l['’])\s*)?" + _NOUNS_IT + r"\b",
    re.IGNORECASE,
)
_NOUNS_EN = (
    r"(?:table|text|document|report|annual report|financial statements|statements?|passage|section|"
    r"chart|figure|presentation|manual|paper|note|appendix|schedule)"
)
_DEICTIC_EN = re.compile(
    r"\b(?:in|from|according to|as per|based on|as shown in|as stated in|per)\s+(?:the|this)\s+"
    + _NOUNS_EN
    + r"\b",
    re.IGNORECASE,
)
_PREP_QUALIFY = re.compile(
    r"^(?:di|del|dello|della|dei|degli|delle|dell['’]|of|for|by|from)\b", re.I
)


def _is_qualified(tail: str) -> bool:
    """True if clause tail supplies a proper name, digit, quote, or prepositional qualifier."""
    tail = tail.strip()
    if _PREP_QUALIFY.match(tail):
        return True
    clause = re.split(r"[,;:?!]", tail, maxsplit=1)[0]
    words = re.findall(r"[^\s,;:?!.]+", clause)
    return any(re.search(r"\d", p) or p[:1].isupper() or p[:1] in "\"'«“‘" for p in words)


_GENERIC_ISSUERS = frozenset(
    {"banca", "gruppo", "group", "holding", "societa", "società", "company", "bank", "corporation"}
)


def _issuer_in_question(question: str, meta: dict | None) -> bool:
    q = question.lower()
    for w in re.findall(r"[\wÀ-ÿ]{5,}", str((meta or {}).get("emittente") or "").lower()):
        if w not in _GENERIC_ISSUERS and w in q:
            return True
    return False


def non_standalone_deictic(question: str, meta: dict | None = None) -> str | None:
    """Return unanchored deictic phrase (e.g. ``in the table``) or ``None`` if qualified."""
    for rx in (_DEICTIC_IT, _DEICTIC_EN):
        for m in rx.finditer(question):
            if m.group(0).split()[-1][:1].isupper() or _is_qualified(question[m.end() :]):
                continue
            if _issuer_in_question(question, meta):
                continue
            return m.group(0).lower()
    return None


def passage_ref(question: str) -> bool:
    """True when ``question`` contains explicit passage/excerpt references."""
    from cr.data.repair_phases import REFS

    return bool(_DEPENDENT_RE.search(question) or REFS.search(question.lower()))


# --- Fragments

def is_fragment(answer: str, qtype: str) -> bool:
    """True when an answer lacks enough alphabetic content (chart/number fragment)."""
    words = re.findall(r"[^\W\d_]{2,}", answer)
    letters = sum(c.isalpha() for c in answer)
    if qtype == "tabella":
        return letters < 3
    non_ws = len(re.sub(r"\s", "", answer)) or 1
    return len(words) < 3 or letters / non_ws < 0.35


# --- Multi-row table headers (p3)

_PERIOD_RE = re.compile(
    r"(?<![\d.,])(?:19|20)\d{2}(?![\d,.]\d)|\bfy\s?'?\d{2}\b|\b[1-4]?[hq][1-4]?\s?'?\d{2}\b|"
    r"\b(?:gen|feb|mar|apr|mag|giu|lug|ago|set|ott|nov|dic|jan|may|jun|jul|aug|sep|oct|dec)[a-z]*"
    r"\.?\s+'?\d{2,4}\b|\b\d{1,2}[/.]\d{1,2}[/.](?:\d{2}|\d{4})\b|"
    r"\b(?:anno|year|esercizio|periodo|period|trimestre|quarter|semestre|half|ytd)\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"[€$£%]|\b(?:eur|euro|usd|mln|mld|milion\w*|migliai\w*|miliard\w*|million\w*|thousand\w*|"
    r"billion\w*|bn|bps|basis points|punti|percent\w*|per cento|k€|€m|m€)\b|'000|\b000s\b",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^\s*(?:tabella|table|figura|figure|prospetto|grafico|chart)\b", re.I)
_CELL_NUMBER_RE = re.compile(r"^[\(\-−–+]?\d[\d.,]*\)?%?\*?$")
_NUMERIC_DATE_RE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-](?:\d{2}|\d{4})\b")


def _header_line_above(t: str) -> bool:
    """Short non-data line immediately above a table with year/period/unit metadata."""
    t = t.strip()
    if not t or len(t) > 100 or len(t.split()) > 10 or t.endswith((".", ":", ";")):
        return False
    if _rep().data_row(_NUMERIC_DATE_RE.sub("D", t)):
        return False
    return bool(_PERIOD_RE.search(t) or _UNIT_RE.search(t))


def table_header_p3(d: SynthDoc, span: tuple[int, int]) -> tuple[int, int] | None:
    """Infer multi-row column header span above ``span`` using layout structure."""
    ctx = d.context()
    if ctx is None:
        return None
    r = _rep()
    found = ctx.structure.table_of_row(span[0])
    if found is None:
        return None
    rows, idx = found
    cand = r.candidate_headers(d.text, rows, idx)
    masked = [{**c, "text": _NUMERIC_DATE_RE.sub("D", c["text"])} for c in cand]
    ids = r.header_heuristic(masked)
    ans_row = d.text[rows[idx].start : rows[idx].end]
    if (
        idx == len(ids)
        and _PERIOD_RE.search(ans_row)
        and not any(
            _CELL_NUMBER_RE.match(t) and not r.YEAR_RE.match(t)
            for t in _NUMERIC_DATE_RE.sub("D", ans_row).split()
        )
    ):
        return None
    chain: list[int] = []
    for c in reversed([c for c in cand if c["source"] == "above"]):
        if not _header_line_above(c["text"]):
            break
        chain.insert(0, c["id"])
    if chain and not ids:
        last = next(c for c in cand if c["id"] == chain[-1])
        if d.text[last["end"] : rows[0].start].strip():
            chain = []
    all_ids = [*chain, *ids]
    res = r.span_from_candidates(cand, all_ids) if all_ids else None
    if res is None and chain:
        res = r.span_from_candidates(cand, ids) if ids else None
    if res is None or res[1] > span[0]:
        return None
    return res[0], res[1]


def eval_header(header_text: str | None, answer: str) -> list[str]:
    """Validate whether ``header_text`` sufficiently identifies columns for ``answer``."""
    if not header_text or not header_text.strip():
        return ["missing_header"]
    r = _rep()
    lines = [x for x in header_text.splitlines() if x.strip()]
    reasons = []
    if any(r.data_row(_NUMERIC_DATE_RE.sub("D", x)) for x in lines):
        reasons.append("data_header")
    if len(lines) == 1 and _CAPTION_RE.match(lines[0]):
        reasons.append("caption_header")
    n_num = sum(1 for t in answer.split() if _CELL_NUMBER_RE.match(t))
    if n_num >= 2:
        if not _PERIOD_RE.search(header_text) and not _UNIT_RE.search(header_text):
            reasons.append("header_missing_period_or_unit")
        no_dates = _NUMERIC_DATE_RE.sub(" ", header_text)
        labels = len(_NUMERIC_DATE_RE.findall(header_text)) + len(
            re.findall(r"[^\W\d_]{2,}|(?<!\d)(?:19|20)\d{2}(?!\d)|[%€$£]", no_dates)
        )
        if n_num > labels:
            reasons.append("header_too_few_columns")
    return reasons


def rejection_reasons_p3(
    question: str,
    quote: str,
    lang: str,
    *,
    passage: str,
    context: Iterable[str] = (),
    meta: dict | None = None,
    qtype: str = "puntuale",
    header_text: str | None = None,
) -> list[str]:
    """Combine p2 checks with p3 deterministic filters."""
    context = list(context)
    m = [x for x in rejection_reasons(question, quote, lang) if x != "question_length"]
    if not MIN_QUESTION <= len(question) <= MAX_QUESTION_P3:
        m.append("question_length")
    if passage_ref(question) and "passage_dependent" not in m:
        m.append("passage_dependent")
    if non_standalone_deictic(question, meta):
        m.append("non_standalone_deictic")
    if is_index_question(question):
        m.append("index_question")
    if _rep().d3_index(quote, header_text):
        m.append("index_answer")
    if is_fragment(quote, qtype):
        m.append("fragment")
    if names_not_in_passage(question, passage, context, meta):
        m.append("name_not_in_passage")
    if missing_scope(question, context, meta):
        m.append("missing_scope")
    if qtype == "tabella":
        m += eval_header(header_text, quote)
    return m


# ----------------------------------------------------------------------------------
# Client
# ----------------------------------------------------------------------------------


class ClientStrata:
    """Minimal OpenAI-compatible HTTP client for ``serve/server.py`` (serial requests)."""

    def __init__(
        self,
        base: str = "http://127.0.0.1:8080",
        *,
        timeout: float = 1800.0,
        model: str | None = None,
    ):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.model = model

    def _call(
        self, path: str, body: dict | None = None, timeout: float | None = None
    ) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:  # noqa: S310
            return json.loads(r.read().decode("utf-8"))

    def ready(self) -> bool:
        try:
            self._call("/health", timeout=5)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def model_name(self) -> str:
        if self.model:
            return self.model
        try:
            data = self._call("/v1/models", timeout=10).get("data") or []
            self.model = data[0]["id"] if data else "strata"
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            self.model = "strata"
        return self.model

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        thinking: bool = False,
    ) -> dict:
        """Execute one chat completion call and return text, token counts, and timing."""
        body = {
            "model": self.model_name(),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        t0 = time.perf_counter()
        r = self._call("/v1/chat/completions", body)
        dt = time.perf_counter() - t0
        choice = (r.get("choices") or [{}])[0]
        usage = r.get("usage") or {}
        return {
            "text": (choice.get("message") or {}).get("content") or "",
            "finish": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "seconds": round(dt, 3),
            "timings": r.get("timings"),
        }


# ----------------------------------------------------------------------------------
# Generation loop
# ----------------------------------------------------------------------------------


@dataclass
class SynthDoc:
    doc_id: str
    text: str
    meta: dict
    lang: str
    table_rows: list[tuple[int, int]] = field(default_factory=list)
    headers: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    split: str = "dev"
    directory: Path | None = None
    _ctx: object = field(default=None, repr=False, compare=False)

    def context(self):
        """Lazy :class:`cr.data.repair.DocContext` or ``None`` if unavailable."""
        if self._ctx is None:
            c = self.directory
            if c is None or not (Path(c) / "text.txt").is_file():
                self._ctx = False
            else:
                r = _rep()
                ctx = r.DocContext(self.doc_id, Path(c))
                if not (Path(c) / "blocks.parquet").is_file():
                    ctx._structure = r.Structure([], [], [])  # noqa: SLF001
                self._ctx = ctx
        return self._ctx or None


def _read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for row in p.read_text("utf-8").splitlines():
        if row.strip():
            try:
                out.append(json.loads(row))
            except json.JSONDecodeError:
                continue
    return out


def _append_jsonl(p: Path, row: dict) -> None:
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def plan_windows(
    docs: Iterable[SynthDoc], *, window_tokens: int, per_doc: int, seed: int = 0
) -> list[tuple[SynthDoc, Window]]:
    """Sample sparse windows per doc and interleave round-robin across documents."""
    rng = random.Random(seed)
    queues: list[list[tuple[SynthDoc, Window]]] = []
    for d in docs:
        wins = doc_windows(d.doc_id, d.text, window_tokens=window_tokens)
        if len(wins) > per_doc:
            step = len(wins) / per_doc
            wins = [
                wins[rng.randrange(int(i * step), max(int(i * step) + 1, int((i + 1) * step)))]
                for i in range(per_doc)
            ]
        rng.shuffle(wins)
        queues.append([(d, f) for f in wins])
    rng.shuffle(queues)
    out = []
    while any(queues):
        for c in queues:
            if c:
                out.append(c.pop())
    return out


CHECK_WINDOW = 12


def _abort_reason(recent: list[tuple[int, bool, bool]]) -> str | None:
    """Stop early after ``CHECK_WINDOW`` consecutive fruitless windows."""
    if len(recent) < CHECK_WINDOW:
        return None
    if sum(a for a, _, _ in recent) == 0:
        return f"no questions accepted in the last {CHECK_WINDOW} windows"
    if sum(1 for _, j, _ in recent if j) >= 0.75 * CHECK_WINDOW:
        return "model failing to produce valid JSON (>= 75% of recent windows)"
    if sum(1 for _, _, t in recent if t) >= 0.75 * CHECK_WINDOW:
        return "responses truncated at max_tokens (>= 75% of recent windows)"
    return None


def generate(
    docs: list[SynthDoc],
    client: ClientStrata,
    out_dir: Path,
    run_name: str,
    *,
    target: int = 200,
    questions_per_window: int = 3,
    window_tokens: int = 3000,
    windows_per_doc: int = 8,
    max_per_doc: int | None = None,
    temperature: float = 0.7,
    max_tokens: int = 900,
    deadline: float | None = None,
    seed: int = 0,
    progress: Callable[[dict], None] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    """Generate synthetic questions up to ``target``, ``deadline``, or window exhaustion."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(
            f"unknown prompt_version: {prompt_version!r} (expected {PROMPT_VERSIONS})"
        )
    p3 = prompt_version == "p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    f_q = out_dir / f"{run_name}.jsonl"
    f_try = out_dir / f"{run_name}.tentativi.jsonl"
    accepted = _read_jsonl(f_q)
    previous = _read_jsonl(f_try)
    versions = {t.get("version", t.get("versione", "p2")) for t in previous} | {
        r.get("generator", {}).get("prompt_version", "p2") for r in accepted
    }
    if versions - {prompt_version}:
        raise ValueError(
            f"run {run_name!r} already contains {sorted(versions)}: use a fresh run name for {prompt_version}"
        )
    attempted = {t["wid"] for t in previous}
    per_doc: dict[str, int] = {}
    for r in accepted:
        per_doc[r["doc_id"]] = per_doc.get(r["doc_id"], 0) + 1
    seen = {_key(r["question"]).lower() for r in accepted}
    cap = max_per_doc or max(4, -(-3 * target // (2 * max(len(docs), 1))))
    stats = {"windows": 0, "invalid_json": 0, "rejected": {}, "accepted_now": 0, "errors": 0}
    recent: list[tuple[int, bool, bool]] = []

    for d, win in plan_windows(
        docs, window_tokens=window_tokens, per_doc=windows_per_doc, seed=seed
    ):
        if len(accepted) >= target or (deadline and time.time() > deadline):
            break
        if win.wid in attempted or per_doc.get(d.doc_id, 0) >= cap:
            continue
        passage = d.text[win.start : win.end]
        context: list[str] = []
        if p3:
            if is_index_window(passage):
                _append_jsonl(
                    f_try,
                    {
                        "wid": win.wid,
                        "doc_id": d.doc_id,
                        "pages": list(win.pages),
                        "version": prompt_version,
                        "seconds": 0.0,
                        "prompt_tokens": None,
                        "output_tokens": None,
                        "finish": None,
                        "raw": "",
                        "proposed": 0,
                        "accepted": 0,
                        "rejections": ["index_window"],
                    },
                )
                attempted.add(win.wid)
                stats["rejected"]["index_window"] = stats["rejected"].get("index_window", 0) + 1
                continue
            context = window_context(d, win)
        try:
            res = client.chat(
                gen_messages(
                    d.meta,
                    passage,
                    d.lang,
                    questions_per_window,
                    version=prompt_version,
                    context=context,
                    scope=detect_scope([*context, passage]) if p3 else (),
                ),
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except (urllib.error.URLError, OSError, ValueError) as e:
            stats["errors"] += 1
            if stats["errors"] >= 5:
                stats["aborted"] = f"repeated errors: {e}"
                break
            continue
        stats["windows"] += 1
        obj = extract_json(res["text"])
        row = {
            "wid": win.wid,
            "doc_id": d.doc_id,
            "pages": list(win.pages),
            "version": prompt_version,
            "seconds": res["seconds"],
            "prompt_tokens": res["prompt_tokens"],
            "output_tokens": res["output_tokens"],
            "finish": res["finish"],
            "raw": res["text"][:8000],
            "proposed": 0,
            "accepted": 0,
            "rejections": [],
        }
        if obj is None:
            stats["invalid_json"] += 1
            row["rejections"].append("invalid_json")
        for question, quote in pairs_from_response(obj or {}):
            row["proposed"] += 1
            span = find_quote(d.text, win, quote)
            reasons = [] if span else ["quote_not_found"]
            qtype, head = "puntuale", None
            if span:
                qtype = answer_type(span, d.table_rows)
                if qtype == "tabella":
                    head = (
                        table_header_p3(d, span)
                        if p3 and d.context() is not None
                        else answer_header(span, d.headers)
                    )
            if p3:
                reasons += rejection_reasons_p3(
                    question,
                    quote,
                    d.lang,
                    passage=passage,
                    context=context,
                    meta=d.meta,
                    qtype=qtype,
                    header_text=d.text[head[0] : head[1]] if head else None,
                )
            else:
                reasons += rejection_reasons(question, quote, d.lang)
            if _key(question).lower() in seen:
                reasons.append("duplicate")
            if reasons:
                row["rejections"].append(
                    {"question": question[:300], "quote": quote[:300], "reasons": reasons}
                )
                for m in reasons:
                    stats["rejected"][m] = stats["rejected"].get(m, 0) + 1
                continue
            qid = (
                "sy-"
                + hashlib.sha1(f"{run_name}:{d.doc_id}:{span}:{question}".encode()).hexdigest()[:10]
            )
            rec = {
                "qid": qid,
                "doc_id": d.doc_id,
                "type": qtype,
                "question": question,
                "answer_char_spans": [list(span)] + ([list(head)] if head else []),
                "answer_text": d.text[span[0] : span[1]],
                "header_text": d.text[head[0] : head[1]] if head else None,
                "hop2": None,
                "lingua": d.lang,
                "generator": {
                    "model": client.model or "strata",
                    "prompt_version": prompt_version,
                    "temperature": temperature,
                    **({"context_lines": context} if p3 else {}),
                },
                "finestra": [win.start, win.end],
                "pagine": list(win.pages),
                "teacher_filter": None,
                "split": d.split,
            }
            _append_jsonl(f_q, rec)
            accepted.append(rec)
            seen.add(_key(question).lower())
            per_doc[d.doc_id] = per_doc.get(d.doc_id, 0) + 1
            row["accepted"] += 1
            stats["accepted_now"] += 1
        _append_jsonl(f_try, row)
        attempted.add(win.wid)
        recent.append((row["accepted"], obj is None, res["finish"] == "length"))
        del recent[:-CHECK_WINDOW]
        cause = _abort_reason(recent)
        if cause:
            stats["aborted"] = cause
            break
        if progress:
            progress({**row, "accepted": len(accepted), "windows": stats["windows"]})
    stats["accepted_total"] = len(accepted)
    return stats


# ----------------------------------------------------------------------------------
# Spot-check judge
# ----------------------------------------------------------------------------------

_JUDGE = (
    "You check a search question against a passage. Reply with ONLY a JSON object "
    '{"quote": "<the verbatim sentence or table row of the passage that answers the question, '
    'or empty if none>", "standalone": true|false}. "standalone" is true when the question names '
    "enough specific context (issuer, product, year, subject) to identify its answer in a large archive "
    "without seeing the passage, false when it is vague or refers to the passage."
)


def judge(client: ClientStrata, d: SynthDoc, rec: dict, *, max_tokens: int = 400) -> dict:
    """Spot-check whether model answer quote aligns with the stored gold span."""
    s, e = rec["finestra"] if "finestra" in rec else rec["window"]
    passage = d.text[s:e]
    msg = [
        {"role": "system", "content": _JUDGE},
        {
            "role": "user",
            "content": f"QUESTION: {rec['question']}\n\n--- PASSAGE ---\n{passage}\n--- END ---",
        },
    ]
    res = client.chat(msg, max_tokens=max_tokens, temperature=0.0)
    obj = extract_json(res["text"]) or {}
    quote = obj.get("quote") if isinstance(obj.get("quote"), str) else ""
    pages = tuple(rec.get("pagine") or rec.get("pages") or (0, 0))
    span = find_quote(d.text, Window(d.doc_id, s, e, pages), quote) if quote else None
    gs, ge = rec["answer_char_spans"][0]
    iou = 0.0
    if span:
        inter = max(0, min(ge, span[1]) - max(gs, span[0]))
        iou = inter / max(ge - gs + (span[1] - span[0]) - inter, 1)
    return {
        "qid": rec["qid"],
        "found": iou >= 0.5,
        "iou": round(iou, 3),
        "standalone": obj.get("standalone") is True,
        "seconds": res["seconds"],
    }
