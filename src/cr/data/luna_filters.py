# ruff: noqa: E501
"""``p3l2`` filters and prompt rules for Luna training questions (``scripts/generate_luna.py``).

``p3l2`` extends ``p3`` (``synth``) with fixes targeting defects found in Terra's blind audit
on pilot1 (all deterministic, zero model calls):

- deterministic filters on ``(question, quote)`` and table headers: ``deterministic_reasons``;
- per-question self-check fields (``key``/``chiave`` and ``scope``/``ambito``): ``self_check_reasons``;
- extended system rules appended to p3: ``instructions_p3l2``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from cr.data import synth

VERSION = "p3l2"

# ------------------------------------------------------------------------------------------ utilities

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_CONTENT_STOP = frozenset(
    {
        # it
        "quale", "quali", "come", "quanto", "quanti", "quanta", "quante", "sono", "stato", "stati",
        "nella", "nello", "nelle", "negli", "della", "dello", "delle", "degli", "dall", "dalla",
        "dalle", "dagli", "alla", "alle", "agli", "allo", "anche", "ogni", "essere", "viene",
        "vengono", "ha", "hanno", "dopo", "prima", "durante", "sulla", "sulle", "sugli", "sullo",
        "indicato", "indicata", "indicati", "previsto", "previsti", "prevista", "previste", "cosa",
        "documento", "relazione", "report", "edizione", "bilancio",
        # en
        "what", "which", "when", "where", "does", "were", "was", "the", "that", "this", "with",
        "from", "into", "have", "has", "been", "their", "there", "these", "those", "than", "then",
        "are", "for", "and", "how", "many", "much", "who", "whom", "edition",
    }
)  # fmt: skip


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).replace("’", "'")


def _content(s: str) -> set[str]:
    """Content words (>= 4 chars, excluding stopwords) truncated to 5-char stem prefixes."""
    return {
        w[:5]
        for w in (x.lower() for x in _WORD_RE.findall(_norm(s)))
        if len(w) >= 4 and w not in _CONTENT_STOP
    }


def _meta_text(meta: dict | None) -> str:
    return " ".join(str((meta or {}).get(k) or "") for k in ("emittente", "titolo", "anno", "tipo"))


# --------------------------------------------------------------------------------------- editions

_BEFORE_EDITION = re.compile(r"(?:edizione|edition|ed\.)\s*(?:di|del|of|dell')?\s*$", re.I)
_AFTER_EDITION = re.compile(r"^\s*(?:edition|edizione)\b", re.I)


def editions_in_question(question: str) -> list[str]:
    """``month year`` expressions presented as an edition reference in ``question``."""
    out = []
    for m in synth._MONTH_YEAR.finditer(question):  # noqa: SLF001
        before = question[max(0, m.start() - 30) : m.start()]
        after = question[m.end() : m.end() + 20]
        if _BEFORE_EDITION.search(before) or _AFTER_EDITION.match(after):
            out.append(m.group(0))
    return out


def edition_not_in_meta(question: str, meta: dict | None) -> list[str]:
    """Question edition references not present in document metadata."""
    data = _norm(_meta_text(meta)).lower()
    return [e for e in editions_in_question(question) if _norm(e).lower() not in data]


# ---------------------------------------------------------------------- incomplete quotes


def introduces_list(quote: str) -> bool:
    return quote.strip().rstrip("\"'»” ").endswith(":")


def short_bullet(quote: str) -> bool:
    """Single bullet item of <= 6 words and zero digits (missing list intro)."""
    t = _norm(quote).strip()
    return (
        bool(re.match(r"^[•●▪◦·\-–—*]\s*\S", t))
        and len(_WORD_RE.findall(t)) <= 6
        and not re.search(r"\d", t)
    )


_NUMBER_RE = re.compile(r"[\(\-−–+]?[€$£]?\d[\d.,]*%?\)?")


def chart_fragment(quote: str, qtype: str) -> bool:
    """Point quote with >= 3 numbers and < 3 lowercase words (>= 3 chars): chart/axis labels."""
    if qtype == "tabella":
        return False
    t = re.sub(r"-\s*\n\s*", "", _norm(quote))
    lowercase = [w for w in _WORD_RE.findall(t) if len(w) >= 3 and w.islower()]
    return len(_NUMBER_RE.findall(t)) >= 3 and len(lowercase) < 3


# --------------------------------------------------------------------------------- codes & bodies

_CODE_RE = re.compile(
    r"(?<![\w.-])(?=[\w.\-/]*\d)(?=[\w.\-/]*[A-Za-z])[A-Za-z0-9][\w.\-/]{2,}[A-Za-z0-9](?![\w-])"
)
_SHORT_PERIOD_RE = re.compile(
    r"^(?:fy|h|q|1h|2h|9m|h1|h2|q1|q2|q3|q4)?'?\d{1,4}[a-z]?$", re.I
)


def _compact(s: str) -> str:
    return re.sub(r"[\s\-–./]", "", _norm(s).lower())


def codes_in_question(question: str) -> list[str]:
    """Alphanumeric item/row codes appearing in ``question``."""
    out = []
    for m in _CODE_RE.finditer(_norm(question)):
        c = m.group(0).rstrip(".")
        if len(c) >= 4 and not _SHORT_PERIOD_RE.match(c) and not re.fullmatch(r"[\d.,/\-]+", c):
            out.append(c)
    return out


_AFTER_REVISION = re.compile(
    r"(?:edizione|edition|revisione|revision|rev\.?|versione|version|release|ver\.?)\s*[:\-]?\s*$",
    re.I,
)


def revision_codes(question: str) -> set[str]:
    """Codes immediately following revision/edition/version words."""
    d = _norm(question)
    return {
        c
        for m in _CODE_RE.finditer(d)
        if _AFTER_REVISION.search(d[max(0, m.start() - 15) : m.start()])
        for c in [m.group(0).rstrip(".")]
    }


def codes_not_in_answer(
    question: str,
    quote: str,
    header_text: str | None,
    meta: dict | None,
    context: Iterable[str] = (),
    passage: str = "",
) -> list[str]:
    """Question codes absent from quote, header, metadata, and section titles."""
    haystack = _compact(" ".join([quote, header_text or "", _meta_text(meta), *context]))
    wide = _compact(passage) + haystack
    revs = revision_codes(question)
    return [
        c
        for c in codes_in_question(question)
        if _compact(c) not in (wide if c in revs else haystack)
    ]


_BODY_RE = re.compile(
    r"\b(?:il|lo|the|al|del|dal|nel|per il|per lo)\s+(comitato|committee)\b(?P<tail>[^?.,;:]{0,40})",
    re.I,
)
_QUALIFIED_COMMITTEE_RE = re.compile(
    r"controllo|rischi|nomine|remunerazione|retribuzione|audit|sostenibilit|esecutiv|strategic|"
    r"parti correlate|governance|risk|nomination|remuneration|compensation|sustainab|executive|"
    r"related|control|investment|investimenti|etic|ethic",
    re.I,
)


def generic_body(question: str) -> bool:
    """True if ``the Committee`` / ``il Comitato`` appears without naming which committee."""
    d = _norm(question)
    for m in _BODY_RE.finditer(d):
        tail = m.group("tail")
        before = d[max(0, m.start() - 40) : m.start()] + m.group(0)
        if _QUALIFIED_COMMITTEE_RE.search(tail) or _QUALIFIED_COMMITTEE_RE.search(before[-60:]):
            continue
        words = [
            w
            for w in re.findall(r"[^\s,;:?!()]+", tail)[:3]
            if w[:1].isupper() and w.lower() not in ("chair", "chairman", "chairwoman", "members")
        ]
        if words:
            continue
        return True
    return False


def tautological_question(question: str, quote: str, qtype: str = "puntuale") -> bool:
    """Short text answer (without new digits) whose content words are almost all in ``question``."""
    if qtype == "tabella":
        return False
    new_digits = set(re.findall(r"\d+", quote)) - set(re.findall(r"\d+", question))
    a = _content(quote)
    if new_digits or not a or len(a) > 8:
        return False
    return len(a & _content(question)) / len(a) >= 0.9


_SECTION_REF_RE = re.compile(
    r"\b(?:quale|in quale|a quale|su quale|which|in which|what)\s+(?:paragrafo|sezione|capitolo|section|"
    r"chapter|paragraph)\b|\b(?:dove|where)\b[^?]{0,30}\b(?:trattat\w+|si trova|is (?:it )?(?:covered|discussed|"
    r"described))\b",
    re.I,
)


def section_ref(question: str) -> bool:
    return bool(_SECTION_REF_RE.search(question))


# --------------------------------------------------------------------------------------- tables


def doubled_header(header_text: str | None) -> bool:
    """>= 4 consecutive duplicated words (e.g. 'IN IN THOUSANDS THOUSANDS OF OF') from PDF glyphs."""
    if not header_text:
        return False
    words = [w.lower() for w in re.findall(r"[^\W\d_]{2,}", _norm(header_text))]
    i = n = 0
    while i < len(words) - 1:
        k = i
        while k + 1 < len(words) and words[k + 1] == words[i]:
            k += 1
        if k - i == 1:
            n += 1
        i = k + 1
    return n >= 4


_COLUMN_RE = re.compile(r"\b(?:colonna|column)\s+[«\"“']?([A-Za-z]{0,3}\d[\w.\-/]*)", re.I)


def column_not_in_header(question: str, header_text: str | None) -> bool:
    """Question mentions a coded column absent from ``header_text``."""
    m = _COLUMN_RE.search(_norm(question))
    if not m:
        return False
    return _compact(m.group(1)) not in _compact(header_text or "")


# ---------------------------------------------------------------------------------------- combined


def deterministic_reasons(
    question: str,
    quote: str,
    *,
    qtype: str,
    header_text: str | None,
    meta: dict | None,
    context: Iterable[str] = (),
    passage: str = "",
) -> list[str]:
    """Run all deterministic p3l2 filters beyond p3. Empty list means accepted."""
    context = list(context)
    m: list[str] = []
    if edition_not_in_meta(question, meta):
        m.append("edition_not_in_meta")
    if introduces_list(quote):
        m.append("introduces_list")
    if short_bullet(quote):
        m.append("short_bullet")
    if chart_fragment(quote, qtype):
        m.append("chart_fragment")
    if codes_not_in_answer(question, quote, header_text, meta, context, passage):
        m.append("code_not_in_answer")
    if generic_body(question):
        m.append("generic_body")
    if tautological_question(question, quote, qtype):
        m.append("tautological_question")
    if section_ref(question):
        m.append("section_ref")
    if qtype == "tabella":
        if doubled_header(header_text):
            m.append("doubled_header")
        if column_not_in_header(question, header_text):
            m.append("column_not_in_header")
    return m


# ------------------------------------------------------------------------------ Luna self-check

_NO_SCOPE = frozenset(
    {"", "-", "—", "n/a", "na", "nessuno", "nessuna", "none", "document", "documento"}
)


def self_check_fields(obj: dict | None) -> list[dict]:
    """Extract ``key`` and ``scope`` self-check fields aligned with ``synth.pairs_from_response``."""
    if not obj:
        return []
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
            ch = x.get("chiave") if "chiave" in x else x.get("key")
            am = x.get("ambito") if "ambito" in x else x.get("scope")
            out.append(
                {
                    "key": ch.strip() if isinstance(ch, str) else None,
                    "scope": am.strip() if isinstance(am, str) else None,
                }
            )
    return out


def _whole_word(key: str, text: str) -> bool:
    """True when ``key`` occurs in ``text`` at word boundaries."""
    k = re.sub(r"\s+", " ", _norm(key)).strip().lower()
    t = re.sub(r"\s+", " ", _norm(text)).lower()
    return bool(k) and re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", t) is not None


def self_check_reasons(
    question: str, quote: str, fields: dict | None, header_text: str | None = None
) -> list[str]:
    """Validate Luna self-check fields ``key`` and ``scope``."""
    if fields is None or fields.get("key") is None or fields.get("scope") is None:
        return ["missing_self_check"]
    m = []
    key = _compact(fields["key"])
    haystack = _compact(quote + " " + (header_text or ""))
    if not re.search(r"[^\W_]", fields["key"]):
        m.append("empty_key")
    elif key not in haystack:
        m.append("key_not_in_quote")
    elif _whole_word(fields["key"], question):
        m.append("key_in_question")
    if _norm(fields["scope"]).lower().strip(" .") not in _NO_SCOPE:
        words = _content(fields["scope"])
        if words:
            present = len(words & _content(question)) / len(words)
            if present < 0.5:
                m.append("scope_not_in_question")
    return m


# -------------------------------------------------------------------------------------------- Prompts (byte-frozen)

_P3L2_RULES = {
    "it": (
        "8. La citazione deve CONTENERE da sola la risposta: se la domanda chiede un valore, un soggetto, una "
        "soglia, un elenco o una condizione, quel valore o quel soggetto sta DENTRO la citazione. Se per "
        "rispondere servono la frase prima o la frase dopo (il soggetto, la soglia, la voce dell'elenco), "
        "estendi la citazione a due frasi consecutive (sempre entro {maxc} caratteri, sempre copiate alla "
        "lettera). Una citazione comincia all'inizio di una frase (maiuscola o numero), non a meta', e non "
        "finisce con i due punti.\n"
        "9. Mai citare etichette di assi, legende, didascalie o cifre di un grafico, ne' una sola voce di "
        "elenco puntato senza la frase che dice di cosa e' l'elenco.\n"
        "10. Se il brano parla di un organo o di un'entita' tra piu' possibili (un comitato, un segmento, una "
        "controllata, una tabella, un prodotto), nominala con il nome completo come nel brano o nei titoli; "
        "'il Comitato' da solo non basta. Se i dati non hanno un mese di edizione, NON scrivere 'edizione "
        "<mese anno>': usa solo l'anno dei dati. Se invece i dati NON hanno l'anno (Anno: None o ?) e il "
        "brano o i titoli mostrano la revisione, la versione o la data del documento (es. 'R1119', "
        "'V1.2', '08/2023'), nominala nella domanda ('revisione R1119'), copiata come sta; mai inventarla.\n"
        "11. Se la citazione e' una riga di tabella, nella domanda scrivi il nome della colonna come sta "
        "nell'intestazione mostrata (non il codice di un'altra riga) e il codice o il nome dell'articolo "
        "della riga stessa, mai di una riga vicina.\n"
        '12. Per ogni domanda dai anche: "chiave" = le poche parole o il numero della citazione che '
        "rispondono alla domanda, copiati alla lettera dalla citazione (non devono comparire nella domanda); "
        "\"ambito\" = il nome completo dell'entita' o dell'organo di cui parla la citazione (societa', comitato, "
        'segmento, prodotto, tabella) come lo scriveresti nella domanda, oppure "-" se parla del documento '
        "intero.\n"
        "13. Rispondi SOLO con un oggetto JSON: "
        '{{"domande": [{{"domanda": "...", "citazione": "...", "chiave": "...", "ambito": "..."}}]}}'
    ),
    "en": (
        "8. The quote must CONTAIN the answer by itself: if the question asks for a value, a subject, a "
        "threshold, a list or a condition, that value or subject is INSIDE the quote. If answering needs the "
        "sentence before or after (the subject, the threshold, the list item), extend the quote to two "
        "consecutive sentences (always within {maxc} characters, always copied verbatim). A quote starts at the "
        "beginning of a sentence (capital letter or number), not in the middle, and does not end with a "
        "colon.\n"
        "9. Never quote axis labels, legends, captions or the numbers of a chart, nor a single bullet item "
        "without the sentence that says what the list is about.\n"
        "10. If the passage talks about one body or entity among several possible (a committee, a segment, a "
        "subsidiary, a table, a product), name it with its full name as in the passage or the titles; 'the "
        "Committee' alone is not enough. If the details give no edition month, do NOT write 'edition <month "
        "year>': use only the year of the details. If instead the details have NO year (Year: None or ?) and "
        "the passage or the titles show the document's revision, version or date (e.g. 'R1119', 'V1.2', "
        "'08/2023'), name it in the question ('revision R1119'), copied as it is; never invent it.\n"
        "11. If the quote is a table row, write in the question the column name as shown in the table header "
        "(not the code of another row) and the code or name of the row's own item, never of a neighbouring "
        "row.\n"
        '12. For each question also give: "key" = the few words or the number in the quote that answer '
        'the question, copied verbatim from the quote (they must not appear in the question); "scope" = the '
        "full name of the entity or body the quote is about (company, committee, segment, product, table) as "
        'you would write it in the question, or "-" if it is about the whole document.\n'
        "13. Reply with ONLY a JSON object: "
        '{{"questions": [{{"question": "...", "quote": "...", "key": "...", "scope": "..."}}]}}'
    ),
}


def instructions_p3l2(lang: str, p3_system: str) -> str:
    """Replace rule 8 (JSON-only closing) in ``p3_system`` with the ``p3l2`` rules."""
    lg = lang if lang in _P3L2_RULES else "en"
    cut = p3_system.rfind("\n8. ")
    if cut < 0:
        raise ValueError("p3 prompt no longer ends at rule 8: update luna_filters")
    return p3_system[: cut + 1] + _P3L2_RULES[lg].format(maxc=synth.MAX_QUOTE)


def scope_without_editions(scope: Iterable[str]) -> list[str]:
    """Filter out ``month year`` edition cues emitted by ``synth.detect_scope``."""
    return [a for a in scope if not a.startswith("edizione")]
