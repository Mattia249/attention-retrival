# ruff: noqa: E501
"""Luna "p4" synthetic test questions: no document name and low lexical overlap.

``synth`` (p2/p3) asks models to NAME the document and filters questions without scope; ``p4``
does the opposite: the question never names the issuer, title, or edition year, stands on its own,
and copies no more than 3 consecutive words from the quote. Three types:

- ``puntuale``: one passage, one answer;
- ``tabella``: one table row identified by its label (plus column or year);
- ``multihop2``: two passages from the SAME document (distant windows sharing rare terms): the
  question requires both.

Pure deterministic Python here: prompt building, JSON parsing, verbatim quote matching
(``synth.find_quote``), and rule filters. Windowing, section context, table headers, and shared
filters come from ``synth``, while lexical overlap reuses ``repair``.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable

from cr.data import p5s_prompt as P5
from cr.data import repair as R
from cr.data import synth

PROMPT = "p4"  # dev and test: prompt text and cache keys frozen byte-for-byte
PROMPT_TRAIN = "p4t"  # training: same constraints as p4, reworded system instructions
PROMPT_SLICE = "p5s"  # internal slice (docs/13): question forms in p5s_prompt; p4/p4t unchanged
PROMPT_SLICE2 = "p5s2"  # p5s updated after pilot 1 (docs/13 §4/§7); p5s stays unchanged
SLICE_PROMPTS = (PROMPT_SLICE, PROMPT_SLICE2)
ALLOWED_PROMPTS = (PROMPT, PROMPT_TRAIN, PROMPT_SLICE, PROMPT_SLICE2)
TYPED_PROMPTS = (PROMPT, PROMPT_TRAIN)  # type-based prompts (puntuale, tabella, multihop2)
FORMS = P5.FORMS
FORM_SPECS = P5.FORM_SPECS
TYPE_BY_FORM = P5.TYPE_BY_FORM
VARIANTS = P5.VARIANTS
TYPES = ("puntuale", "tabella", "multihop2")
HOPS = {"puntuale": 1, "tabella": 1, "multihop2": 2}
SUFFIX = {"puntuale": "pun", "tabella": "tab", "multihop2": "mh"}
TYPE_FROM_SUFFIX = {v: k for k, v in SUFFIX.items()}
OTHER_LANG = {"it": "en", "en": "it"}
LANGUAGES = ("it", "en")
QUESTION_WORDS = (8, 35)  # rule 4: one sentence of 8-35 words
MAX_COPY = 3  # rule 2: max consecutive words copied from quote into question
PASSAGE_TOKENS = 1000  # multihop window size: ~3,000 chars (CHARS_PER_TOKEN = 3)
MULTIHOP_DISTANCE = 3000  # minimum chars between end of passage A and start of passage B
MAX_RARE_FREQ = 3  # term is rare if it appears in at most 3 document windows
MIN_SHARED_TERMS = 2  # shared rare terms required for a multihop pair
MIN_ALPHA_TERMS = 2  # at least two alphabetic shared terms (numbers alone do not link tables)

# ---------------------------------------------------------------------------------------- prompts (byte-frozen)

_RULES_IT = (
    "(1) NON dire mai da quale documento, società, rapporto, edizione o linea di prodotto provengono le "
    "informazioni: non usare il nome dell'emittente, il titolo del documento, il nome del rapporto, l'anno "
    "dell'edizione o il nome del marchio o del modello di prodotto del documento. Puoi nominare i concetti, le "
    "norme, i numeri di articolo, i componenti, le cifre o le entità di cui parla il brano stesso (sono il "
    "soggetto, non la fonte). "
    "(2) Scrivi come una persona che NON ha letto il documento e non conosce la sua formulazione: descrivi con "
    "parole tue l'informazione che ti serve. Non copiare più di 3 parole consecutive dalla citazione, e preferisci "
    "una descrizione o un sinonimo ai termini distintivi del brano (es. chiedi 'la retribuzione massima consentita "
    "rispetto al dipendente medio' invece di riusare 'tetto salariale'). "
    "(3) La domanda deve reggersi da sola: niente 'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', "
    "'questo documento'. "
    "(4) Una frase naturale, di 8-35 parole, che termini con '?'. "
    "(5) La citazione va copiata esattamente, carattere per carattere, dal brano, lunga tra {minc} e {maxc} "
    "caratteri, e deve contenere la risposta intera. "
    "(6) Non chiedere numeri di pagina, indici, date di pubblicazione, firme o altre curiosità. "
    "(7) Varia i tipi di domanda (cosa/perché/come/quanto/quale/chi/quando). "
)
_RULES_EN = (
    "(1) NEVER say which document, company, report, edition or product line the information comes from: do not "
    "use the issuer name, the document title, the report name, the year of the edition, or the brand/product model "
    "name of the document. You MAY name the concepts, laws, article numbers, components, figures or entities that "
    "the passage itself talks about (they are the subject, not the source). "
    "(2) Write as a person who has NOT read the document and does not know its wording: describe the information you "
    "need in your own words. Do not copy more than 3 consecutive words from the quote, and prefer a description or a "
    "synonym to the distinctive terms of the passage (e.g. ask about 'the maximum pay allowed relative to the average "
    "employee' instead of reusing 'salary cap'). "
    "(3) The question must stand alone: no 'the passage', 'the text', 'this section', 'above', 'below', 'this "
    "document'. "
    "(4) One natural sentence, 8-35 words, ending with '?'. "
    "(5) The quote must be copied exactly, character for character, from the passage, between {minc} and {maxc} "
    "characters, and contain the whole answer. "
    "(6) Do not ask about page numbers, tables of contents, publication dates, signatures or other trivia. "
    "(7) Vary the question types (what/why/how/how much/which/who/when). "
)

_PUNTUALE_IT = (
    "Scrivi domande di test per un sistema di ricerca documentale. Ricevi un brano di UN documento che fa parte di "
    "una base documentale, più alcuni dati sul documento. Scrivi esattamente {n} domanda/e diversa/e a cui si può "
    "rispondere SOLO con questo brano, più la citazione letterale del brano che contiene la risposta completa. "
    "Regole: "
    + _RULES_IT
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_PUNTUALE_EN = (
    "You write retrieval test questions for a document search system. You receive a passage from ONE document that "
    "belongs to a document base, plus a few facts about the document. Write exactly {n} different question(s) that "
    "can be answered ONLY from this passage, plus the literal quote from the passage that contains the complete "
    "answer. Rules: "
    + _RULES_EN
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TABELLA_IT = (
    "Scrivi domande di test per un sistema di ricerca documentale. Ricevi un brano di UN documento che fa parte di "
    "una base documentale. Il brano contiene righe di una TABELLA, una riga per linea (l'etichetta della riga "
    "seguita dai valori). Scrivi esattamente {n} domanda/e diversa/e a cui si può rispondere SOLO con una di queste "
    "righe di tabella, più la citazione letterale della riga. "
    "Regole: "
    + _RULES_IT
    + "La domanda identifica la riga dalla sua ETICHETTA e dichiara la colonna, l'anno o il "
    "periodo che ti serve: sono il contenuto, non la fonte. La citazione è la riga di tabella intera e contiene la sua "
    'etichetta. Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_TABELLA_EN = (
    "You write retrieval test questions for a document search system. You receive a passage from ONE document that "
    "belongs to a document base. The passage contains rows of a TABLE, one row per line (a row label followed by its "
    "values). Write exactly {n} different question(s) that can be answered ONLY from one of these table rows, plus "
    "the literal quote of that row. Rules: "
    + _RULES_EN
    + "The question identifies the row by its LABEL and states "
    "the column, year or period you need: they are the content, not the source. The quote is the whole table row and "
    'contains its label. Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

# Link constraint between the two multihop passages: single coherent question, or empty list.
_MULTIHOP_LINK_EN = (
    "(8) The question must be ONE coherent question that a real person would ask, not two questions joined by 'and'. "
    "(9) The two facts must be LINKED: the fact in one passage gives the entity, quantity, condition or scope needed to "
    "find or interpret the fact in the other (e.g. find the entity in A, then ask for its attribute in B; compare the "
    "same quantity in two places; apply a threshold from A to a figure in B). "
    "(10) Do NOT invent arithmetic or comparisons that the passages do not support. "
    '(11) If no natural linked question exists for the two passages, return an empty list {"domande": []}. '
)
_MULTIHOP_LINK_IT = (
    "(8) La domanda deve essere UNA sola domanda coerente che una persona reale farebbe, non due domande unite da "
    "'e'. "
    "(9) I due fatti devono essere COLLEGATI: il fatto in un passaggio fornisce l'entità, la quantità, la condizione o "
    "l'ambito necessari per trovare o interpretare il fatto nell'altro (es. trova l'entità in A, poi chiedi il suo "
    "attributo in B; confronta la stessa grandezza in due punti; applica una soglia da A a una cifra in B). "
    "(10) NON inventare calcoli o confronti che i passaggi non supportano. "
    "(11) Se per i due passaggi non esiste una domanda naturale e collegata, restituisci una lista vuota "
    '{"domande": []}. '
)

_MULTIHOP_IT = (
    "Scrivi domande di test per un sistema di ricerca documentale. Ricevi DUE passaggi, A e B, presi da UN documento "
    "di una base documentale, ciascuno con la sua pagina. Scrivi fino a {n} domanda/e che RICHIEDONO ENTRAMBI i "
    "passaggi: la risposta ha bisogno di un fatto da A e di un fatto da B (confrontare, combinare, calcolare da "
    "entrambi, oppure usare l'entità trovata in A per cercarne l'attributo in B). Una domanda a cui si risponde con A "
    "da sola o con B da sola è NON VALIDA. Dai anche la citazione letterale da A e quella da B che contengono i fatti "
    "usati. "
    "Regole: "
    + _RULES_IT.replace(
        "niente 'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento'.",
        "niente 'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento', 'passaggio A', "
        "'passaggio B'.",
    ).replace(
        "(5) La citazione va copiata esattamente, carattere per carattere, dal brano, lunga tra {minc} e {maxc} "
        "caratteri, e deve contenere la risposta intera. ",
        "(5) Ogni citazione va copiata esattamente, carattere per carattere, dal proprio passaggio, lunga tra {minc} e "
        "{maxc} caratteri; insieme devono contenere tutti i fatti che servono alla risposta. ",
    )
    + _MULTIHOP_LINK_IT
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_MULTIHOP_EN = (
    "You write retrieval test questions for a document search system. You receive two passages, A and B, taken from "
    "ONE document that belongs to a document base, each with its page. Write up to {n} question(s) that REQUIRE BOTH "
    "passages: the answer needs a fact from A and a fact from B (compare, combine, compute from both, or use the "
    "entity found in A to look up its attribute in B). A question answerable from A alone or from B alone is INVALID. "
    "Also give the literal quote from A and the literal quote from B that contain the facts used. Rules: "
    + _RULES_EN.replace(
        "'this document'. ",
        "'this document', 'passage A', 'passage B'. ",
    ).replace(
        "(5) The quote must be copied exactly, character for character, from the passage, between {minc} and {maxc} "
        "characters, and contain the whole answer. ",
        "(5) Each quote must be copied exactly, character for character, from its own passage, between {minc} and "
        "{maxc} characters; together the two quotes must contain all the facts the answer needs. ",
    )
    + _MULTIHOP_LINK_EN
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TEMPLATES = {
    "puntuale": {"it": _PUNTUALE_IT, "en": _PUNTUALE_EN},
    "tabella": {"it": _TABELLA_IT, "en": _TABELLA_EN},
    "multihop2": {"it": _MULTIHOP_IT, "en": _MULTIHOP_EN},
}

# p4t (training): same constraints 1-7 + 8-11 and JSON schema as p4; only system message wording varies.

_T_IT_R12 = (
    "(1) Non nominare MAI la fonte: né il nome dell'emittente, né il titolo del documento, né la denominazione del "
    "rapporto, né l'anno dell'edizione, né il marchio o il modello di prodotto, né la gamma a cui appartiene. Puoi invece "
    "nominare ciò di cui parla il brano (idee, normative, numeri di articolo, parti di un prodotto, valori, soggetti): è "
    "l'argomento della domanda, non la sua provenienza. "
    "(2) Ragiona come chi non ha mai aperto il documento e non sa con quali parole è scritto: esprimi con parafrasi il dato "
    "che ti serve. Non riprendere più di 3 parole di fila dalla citazione; al posto dei vocaboli specifici del passo usa "
    "sinonimi o perifrasi (ad esempio, invece di 'accantonamento' chiedi 'la somma messa da parte in anticipo per coprire "
    "un impegno futuro'). "
)
_T_IT_R3 = (
    "(3) Ogni domanda va capita da sola, senza rimandi: vietati 'il brano', 'il testo', 'questa sezione', 'sopra', "
    "'sotto', 'questo documento'. "
)
_T_IT_R3_MH = (
    "(3) Ogni domanda va capita da sola, senza rimandi: vietati 'il brano', 'il testo', 'questa sezione', 'sopra', "
    "'sotto', 'questo documento', 'passaggio A', 'passaggio B'. "
)
_T_IT_R4 = (
    "(4) Una sola frase, lunga 8-35 parole, chiusa dal punto interrogativo '?'. Se usi una forma indiretta o di richiesta, resta comunque una frase unica che termina con '?'. "
    ""
)
_T_IT_R5 = (
    "(5) Riporta la citazione esattamente com'è nel brano, carattere per carattere, lunga da {minc} a {maxc} caratteri, "
    "e con dentro la risposta intera. "
)
_T_IT_R5_MH = (
    "(5) Ogni citazione va riportata esattamente com'è nel proprio passaggio, carattere per carattere, e lunga da {minc} a "
    "{maxc} caratteri; insieme devono contenere tutti i dati che servono alla risposta. "
)
_T_IT_R67 = (
    "(6) Niente domande su indici, numeri di pagina, firme, date di pubblicazione o altre curiosità simili. "
    "(7) Alterna le forme interrogative (cosa, quanto, quando, come, perché, quale, chi); scrivi quasi sempre domande "
    "dirette e naturali e usa una forma indiretta o di richiesta (come 'Sapresti dirmi ...?') in al massimo una domanda "
    "su cinque, senza mai iniziare due domande allo stesso modo. "
)
_RULES_IT_T = _T_IT_R12 + _T_IT_R3 + _T_IT_R4 + _T_IT_R5 + _T_IT_R67
_RULES_IT_T_MH = _T_IT_R12 + _T_IT_R3_MH + _T_IT_R4 + _T_IT_R5_MH + _T_IT_R67

_T_EN_R12 = (
    "(1) NEVER state the source: neither the issuer's name, nor the document title, nor the report's name, nor the edition "
    "year, nor the brand or model of the product, nor the product range it belongs to. You may instead name what the "
    "passage is about (ideas, regulations, article numbers, parts of a product, figures, subjects): it is the topic of "
    "the question, not its provenance. "
    "(2) Think like someone who has never opened the document and does not know its wording: paraphrase the fact you "
    "need. Do not reuse more than 3 words in a row from the quote; in place of the passage's specific vocabulary, use "
    "synonyms or periphrases (e.g. instead of 'accrual' ask 'the amount set aside in advance for a future obligation'). "
)
_T_EN_R3 = (
    "(3) Every question must make sense on its own, with no references: banned are 'the passage', 'the text', 'this "
    "section', 'above', 'below', 'this document'. "
)
_T_EN_R3_MH = (
    "(3) Every question must make sense on its own, with no references: banned are 'the passage', 'the text', 'this "
    "section', 'above', 'below', 'this document', 'passage A', 'passage B'. "
)
_T_EN_R4 = (
    "(4) One sentence only, 8-35 words long, closed by a question mark '?'. If you use an indirect or request form, it is still a single sentence "
    "ending with '?'. "
)
_T_EN_R5 = (
    "(5) Reproduce the quote exactly as it reads in the passage, character by character, between {minc} and {maxc} "
    "characters, with the whole answer inside it. "
)
_T_EN_R5_MH = (
    "(5) Each quote must reproduce its own passage exactly, character by character, between {minc} and {maxc} characters; "
    "together the quotes must hold every fact the answer needs. "
)
_T_EN_R67 = (
    "(6) No questions on indexes, page numbers, signatures, publication dates or similar trivia. "
    "(7) Alternate the question words (what, how much, when, how, why, which, who); write mostly direct, natural "
    "questions and use an indirect or request form (like 'Could you tell me ...?') in at most one question out of five, "
    "never starting two questions the same way. "
)
_RULES_EN_T = _T_EN_R12 + _T_EN_R3 + _T_EN_R4 + _T_EN_R5 + _T_EN_R67
_RULES_EN_T_MH = _T_EN_R12 + _T_EN_R3_MH + _T_EN_R4 + _T_EN_R5_MH + _T_EN_R67

_PUNTUALE_IT_T = (
    "Crea domande di test per un motore di ricerca su documenti. Ti arriva un brano di UN documento di una base "
    "documentale, insieme ad alcuni dati sul documento. Componi esattamente {n} domanda/e distinta/e, ciascuna con una "
    "risposta che si trova SOLO in questo brano, e per ognuna la citazione letterale del brano che contiene la risposta "
    "per intero. Regole: "
    + _RULES_IT_T
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_PUNTUALE_EN_T = (
    "You build test queries for a document search engine. You are given a passage from ONE document of a document base, "
    "together with some facts about that document. Compose exactly {n} distinct question(s), each with an answer found "
    "ONLY in this passage, and for each one the literal quote from the passage that holds the whole answer. Rules: "
    + _RULES_EN_T
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TABELLA_IT_T = (
    "Crea domande di test per un motore di ricerca su documenti. Ti arriva un brano di UN documento di una base "
    "documentale. Il brano riporta righe di una TABELLA, una per riga (l'etichetta seguita dai valori). Componi "
    "esattamente {n} domanda/e distinta/e, ciascuna con una risposta che si trova SOLO in una di queste righe, e per "
    "ognuna la citazione letterale della riga. Regole: "
    + _RULES_IT_T
    + "Ogni domanda cerca la riga per la sua ETICHETTA e dichiara la colonna, l'anno o il periodo richiesto: sono ciò che "
    "si chiede, non da dove si legge. La citazione coincide con l'intera riga, etichetta inclusa. "
    'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_TABELLA_EN_T = (
    "You build test queries for a document search engine. You are given a passage from ONE document of a document base. "
    "The passage lists rows of a TABLE, one row per line (a row label followed by its values). Compose exactly {n} "
    "distinct question(s), each with an answer found ONLY in one of these rows, and for each one the literal quote of "
    "that row. Rules: "
    + _RULES_EN_T
    + "Each question locates the row through its LABEL and states the column, year or period it wants: those are what is "
    "asked, not where it is read from. The quote coincides with the full row, label included. "
    'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_MULTIHOP_LINK_IT_T = (
    "(8) Una sola domanda, sensata e unitaria, come la farebbe una persona vera: niente due quesiti legati da 'e'. "
    "(9) I due fatti devono essere LEGATI tra loro: quel che un passaggio offre (entità, valore, condizione o perimetro) "
    "serve a localizzare o a leggere qualcosa nell'altro (ad esempio: parti da un soggetto nominato in A e chiedi un tratto "
    "che B gli attribuisce; affianca una misura a se stessa in due punti diversi; applica il limite fissato in A a un "
    "importo presente in B). "
    "(10) Vietati i conteggi e i confronti che i passaggi non sostengono. "
    '(11) Quando dai due passaggi non nasce alcuna domanda naturale che li leghi entrambi, rispondi con una lista vuota {"domande": []}. '
)
_MULTIHOP_LINK_EN_T = (
    "(8) One single, coherent question, the kind a real person would ask: never two questions joined by 'and'. "
    "(9) The two facts must be LINKED: whatever one passage offers (an entity, a value, a condition or a scope) is what "
    "lets you locate or read something in the other (for instance: take a subject named in A and ask about a trait B "
    "assigns to it; place one measure next to itself at two different points; apply the limit set in A to an amount "
    "shown in B). "
    "(10) No arithmetic or side-by-side comparisons that the passages fail to back up. "
    '(11) When no natural question tied to both passages arises, answer with an empty list {"domande": []}. '
)

_MULTIHOP_IT_T = (
    "Crea domande di test per un motore di ricerca su documenti. Ti arrivano DUE passaggi, A e B, tratti da UN solo "
    "documento di una base documentale, ciascuno con la propria pagina. Componi fino a {n} domanda/e che hanno BISOGNO "
    "di entrambi: la risposta richiede un dato da A e un dato da B (per confrontarli, combinarli, ricavare un risultato "
    "da entrambi, oppure partire dall'entità trovata in A per leggerne un attributo in B). Una domanda a cui si risponde "
    "con il solo A o con il solo B è NON VALIDA. Riporta anche la citazione letterale da A e quella da B che contengono "
    "i fatti usati. Regole: "
    + _RULES_IT_T_MH
    + _MULTIHOP_LINK_IT_T
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_MULTIHOP_EN_T = (
    "You build test queries for a document search engine. You are given two passages, A and B, taken from ONE document of "
    "a document base, each with its page. Compose up to {n} question(s) that NEED BOTH passages: the answer requires a "
    "fact from A and a fact from B (to compare them, combine them, derive a result from both, or start from the entity "
    "found in A to read one of its attributes in B). A question answered by A alone or by B alone is INVALID. Also give "
    "the literal quote from A and the literal quote from B that hold the facts used. Rules: "
    + _RULES_EN_T_MH
    + _MULTIHOP_LINK_EN_T
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TEMPLATES_T = {
    "puntuale": {"it": _PUNTUALE_IT_T, "en": _PUNTUALE_EN_T},
    "tabella": {"it": _TABELLA_IT_T, "en": _TABELLA_EN_T},
    "multihop2": {"it": _MULTIHOP_IT_T, "en": _MULTIHOP_EN_T},
}
_TEMPLATES_BY_PROMPT = {PROMPT: _TEMPLATES, PROMPT_TRAIN: _TEMPLATES_T}


def _verify_prompt(prompt: str) -> None:
    if prompt not in ALLOWED_PROMPTS:
        raise ValueError(f"Unknown prompt: {prompt!r} (allowed {ALLOWED_PROMPTS})")


def _verify_form(prompt: str, form: str | None, qtype: str | None = None) -> None:
    """``p5s`` and ``p5s2`` require a form; other prompts disallow forms."""
    if prompt in SLICE_PROMPTS:
        if form not in FORMS:
            raise ValueError(f"Prompt {prompt} requires a form in {FORMS}, got {form!r}")
        if qtype is not None and qtype != TYPE_BY_FORM[form]:
            raise ValueError(f"Form {form!r} has type {TYPE_BY_FORM[form]!r}, not {qtype!r}")
    elif form is not None:
        raise ValueError(f"Form {form!r} is only supported with {SLICE_PROMPTS}, not {prompt!r}")


def _fill(template: str, **values: object) -> str:
    """Replace ``{name}`` placeholders without ``str.format`` (prompts contain JSON braces)."""
    out = template
    for k, v in values.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def build_p4_messages(
    qtype: str,
    lang: str,
    n: int,
    *,
    doc_type: str,
    passages: list[tuple[str, str]],
    context: Iterable[str] = (),
    prompt: str = PROMPT,
    form: str | None = None,
    meta: dict | None = None,
    header: str | None = None,
) -> list[dict]:
    """Chat messages for Luna. ``passages`` is ``[(label, text), ...]`` (1 item or 2 for multihop2).

    The user message carries document type, language, section context (context-only), and the
    passage(s). Issuer, title, and year are omitted for ``p4``/``p4t`` and for all forms except
    ``coppia`` (where the ``con_nome`` variant needs issuer/title from ``meta``). ``p5s2`` table
    prompts additionally include reconstructed column ``header`` as passage content.
    """
    if qtype not in TYPES:
        raise ValueError(f"Unknown type: {qtype!r} (allowed {TYPES})")
    _verify_prompt(prompt)
    _verify_form(prompt, form, qtype)
    lg = lang if lang in LANGUAGES else "en"
    if form is not None:
        spec = FORM_SPECS[form]
        system = _fill(
            P5.system_template(form, lg, prompt),
            n=n,
            minc=spec["quote"][0],
            maxc=spec["quote"][1],
            pmin=spec["words"][0],
            pmax=spec["words"][1],
        )
    else:
        other = "inglese" if lg == "it" else "Italian"
        system = _fill(
            _TEMPLATES_BY_PROMPT[prompt][qtype][lg],
            n=n,
            minc=synth.MIN_QUOTE,
            maxc=synth.MAX_QUOTE,
            altra_lingua=other,
        )
    header_lines = [f"Tipo / type: {doc_type}", f"Lingua / language: {lg}"]
    if form == "coppia":
        m = meta or {}
        issuer = str(m.get("emittente") or m.get("issuer") or "").strip()
        title = str(m.get("titolo") or m.get("title") or "").strip()
        if not (issuer or title):
            raise ValueError("The coppia form requires document issuer or title in meta")
        if issuer:
            header_lines.append(f"Emittente / issuer: {issuer}")
        if title:
            header_lines.append(f"Documento / document: {title}")
    if prompt == PROMPT_SLICE2 and form == "tabella" and not (header or "").strip():
        raise ValueError("The p5s2 tabella form requires column header text (header)")
    ctx = [c for c in context if c]
    if ctx:
        header_lines.append(
            "Sezione e intestazioni di pagina / section and running headers (solo contesto: le citazioni vanno "
            "prese dai passaggi / context only, quotes come from the passages): " + " | ".join(ctx)
        )
    body = "\n".join(header_lines) + "\n"
    if qtype == "multihop2":
        if len(passages) != 2:
            raise ValueError("multihop2 requires exactly two passages")
        for label, text in passages:
            body += f"\n--- {label} ---\n{text}\n--- END / FINE ---\n"
    else:
        if len(passages) != 1:
            raise ValueError(f"{qtype} requires exactly one passage")
        if prompt == PROMPT_SLICE2 and form == "tabella":
            body += (
                "\n--- INTESTAZIONE DI COLONNA DELLA TABELLA / TABLE COLUMN HEADER (contenuto, non il nome del "
                f"documento) ---\n{header.strip()}\n--- FINE INTESTAZIONE / END HEADER ---\n"
            )
        body += f"\n--- BRANO / PASSAGE ---\n{passages[0][1]}\n--- FINE / END ---"
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def build_p4_prompt(
    qtype: str,
    lang: str,
    n: int,
    *,
    doc_type: str,
    passages: list[tuple[str, str]],
    context: Iterable[str] = (),
    prompt: str = PROMPT,
    form: str | None = None,
    meta: dict | None = None,
    header: str | None = None,
) -> str:
    """Flattened system + user prompt text (used as the full cache key)."""
    msg = build_p4_messages(
        qtype,
        lang,
        n,
        doc_type=doc_type,
        passages=passages,
        context=context,
        prompt=prompt,
        form=form,
        meta=meta,
        header=header,
    )
    return "\n\n".join(m["content"] for m in msg)


# -------------------------------------------------------------------------------------- responses

_FIELD_NAMES = {
    "question": ("domanda", "question"),
    "alt": ("domanda_alt", "question_alt"),
    "quote": ("citazione", "quote", "risposta", "answer"),
    "quote_a": ("citazione_a", "quote_a"),
    "quote_b": ("citazione_b", "quote_b"),
    "senza_nome": ("senza_nome", "without_name"),
    "con_nome": ("con_nome", "with_name"),
}


def _first(d: dict, keys: tuple[str, ...]) -> str | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def p4_pairs(obj: dict | None, qtype: str) -> list[dict]:
    """Parse JSON items into ``{"question", "question_alt", "quotes"}`` (1 or 2 quotes)."""
    if not obj:
        return []
    items = obj.get("domande") or obj.get("questions") or []
    if not isinstance(items, list):
        return []
    out = []
    for x in items:
        if not isinstance(x, dict):
            continue
        q = _first(x, _FIELD_NAMES["question"])
        alt = _first(x, _FIELD_NAMES["alt"])
        if qtype == "multihop2":
            a = _first(x, _FIELD_NAMES["quote_a"])
            b = _first(x, _FIELD_NAMES["quote_b"])
            if q and a and b:
                out.append({"question": q, "question_alt": alt, "quotes": [a, b]})
        else:
            c = _first(x, _FIELD_NAMES["quote"])
            if q and c:
                out.append({"question": q, "question_alt": alt, "quotes": [c]})
    return out


def p5s_pairs(obj: dict | None, form: str) -> list[dict]:
    """Parse ``p5s`` JSON items without translation (``question_alt: None``)."""
    if form not in FORMS:
        raise ValueError(f"Unknown form: {form!r}")
    if not obj:
        return []
    items = obj.get("domande") or obj.get("questions") or []
    if not isinstance(items, list):
        return []
    out = []
    for x in items:
        if not isinstance(x, dict):
            continue
        c = _first(x, _FIELD_NAMES["quote"])
        if form == "coppia":
            sn = _first(x, _FIELD_NAMES["senza_nome"])
            cn = _first(x, _FIELD_NAMES["con_nome"])
            if c and sn and cn:
                out.append({"questions": {"senza_nome": sn, "con_nome": cn}, "question_alt": None, "quotes": [c]})
        else:
            q = _first(x, _FIELD_NAMES["question"])
            if q and c:
                out.append({"question": q, "question_alt": None, "quotes": [c]})
    return out


def valid_p5s_output(output: str, form: str | None = None) -> bool:
    """Return True if ``output`` parses to a valid ``p5s`` JSON payload (including empty list)."""
    obj = synth.extract_json(output)
    if is_empty_list(obj):
        return True
    forms = FORMS if form is None else (form,)
    return any(p5s_pairs(obj, f) for f in forms)


def is_empty_list(obj: dict | None) -> bool:
    """Return True if JSON explicitly contains an empty ``domande``/``questions`` list."""
    if not isinstance(obj, dict):
        return False
    for key in ("domande", "questions"):
        if key in obj:
            return isinstance(obj[key], list) and not obj[key]
    return False


def valid_output(output: str, qtype: str | None = None) -> bool:
    """Return True if ``output`` parses to a valid ``p4``/``p4t`` payload (including empty list)."""
    obj = synth.extract_json(output)
    if is_empty_list(obj):
        return True
    if qtype is not None:
        return bool(p4_pairs(obj, qtype))
    return bool(p4_pairs(obj, "puntuale") or p4_pairs(obj, "multihop2"))


def type_from_id(tid: str) -> str:
    """Infer question type from task ID suffix (e.g. ``-pun_G``, ``-tab_G``, ``-mh_G``, ``-brv_G``)."""
    suffix = tid.split("_")[0].rsplit("-", 1)[-1]
    if suffix in TYPE_FROM_SUFFIX:
        return TYPE_FROM_SUFFIX[suffix]
    return TYPE_BY_FORM[P5.FORM_FROM_SUFFIX[suffix]]


def form_from_id(tid: str) -> str | None:
    """Infer ``p5s`` form from task ID suffix, or ``None`` for ``p4``/``p4t`` IDs."""
    return P5.FORM_FROM_SUFFIX.get(tid.split("_")[0].rsplit("-", 1)[-1])


# ------------------------------------------------------------------------------------------- text

def _fold(s: str) -> str:
    """Lowercase, strip combining accents, and normalize curly apostrophes."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", _fold(s))


def _is_subseq(text: list[str], seq: list[str]) -> bool:
    if not seq or len(seq) > len(text):
        return False
    return any(text[i : i + len(seq)] == seq for i in range(len(text) - len(seq) + 1))


def question_key(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


_NAME_STOPWORDS = frozenset(
    _fold(w)
    for w in (
        *synth._STOP["it"],  # noqa: SLF001
        *synth._STOP["en"],  # noqa: SLF001
        "della", "delle", "degli", "dello", "nella", "nelle", "negli", "nello", "questo", "questa", "questi",
        "queste", "anche", "dopo", "prima", "sono", "essere", "hanno", "tutti", "tutte", "other", "about",
        "into", "over", "under", "also", "been", "have", "were", "will", "such", "each", "more", "than", "when",
        "where", "their", "there", "these", "those", "which", "inoltre", "pertanto", "tuttavia", "quindi",
        "infine", "quando", "dove", "come", "sempre", "ogni", "alcune", "alcuni", "nostro", "nostra", "loro",
    )
)  # fmt: skip

# Corporate legal forms stripped before matching issuer names
_CORPORATE_FORMS = frozenset(
    _fold(w)
    for w in (
        "spa", "srl", "sas", "snc", "ltd", "limited", "plc", "inc", "incorporated", "llc", "corp", "corporation",
        "gmbh", "ag", "nv", "bv", "sa", "s", "p", "a", "societa", "azioni", "responsabilita", "limitata", "company",
        "co", "group", "gruppo", "holding", "banca", "bank", "sgr", "scpa",
    )
)  # fmt: skip

# Generic document-type / domain words that alone do not identify a source title
_GENERIC_TITLE_WORDS = frozenset(
    _fold(w)
    for w in (
        "report", "reports", "relazione", "annuale", "annual", "finanziaria", "financial", "statements", "statement",
        "bilancio", "consolidato", "consolidata", "consolidated", "separato", "separate", "results", "risultati",
        "presentation", "presentazione", "sustainability", "sostenibilita", "sostenibile", "esg", "remunerazione",
        "remuneration", "governance", "policy", "guide", "manual", "manuale", "user", "agreement", "contratto",
        "accordo", "evaluation", "module", "research", "ricerca", "settore", "osservatorio", "congiunturale",
        "trimestre", "quarter", "edition", "edizione", "data", "sheet", "scheda", "tecnica", "technical", "investor",
        "investitori", "dichiarazione", "conference", "press", "update", "aggiornamento", "summary", "sintesi", "plan",
        "piano", "codice", "code", "rapporto", "nonfinanziaria", "gruppo", "group",
    )
)  # fmt: skip


def _is_title_content_word(t: str) -> bool:
    return (
        len(t) >= 4
        and not t.isdigit()
        and t not in _NAME_STOPWORDS
        and t not in _GENERIC_TITLE_WORDS
        and t not in _CORPORATE_FORMS
    )


def _is_product_code(t: str) -> bool:
    """Alphanumeric product/model code such as ``TPS212x`` or ``A320neo``."""
    return len(t) >= 4 and bool(re.search(r"\d", t)) and bool(re.search(r"[^\W\d_]", t))


def doc_name_mentions(question: str, meta: dict | None, passage: str = "") -> list[str]:
    """Return issuer/title words, product codes, or edition years mentioned by ``question``."""
    meta = meta or {}
    qt = _words(question)
    found: list[str] = []
    issuer_raw = str(meta.get("emittente") or meta.get("issuer") or "")
    core = [t for t in _words(issuer_raw) if t not in _CORPORATE_FORMS and t not in _NAME_STOPWORDS]
    if core and _is_subseq(qt, core):
        found.append(" ".join(core))
    found += [t for t in core if len(t) >= 4 and not t.isdigit() and t in qt]
    title_raw = str(meta.get("titolo") or meta.get("title") or "")
    title = _words(title_raw)
    found += [t for t in title if _is_product_code(t) and t in qt]
    found += [
        f"{a} {b}"
        for a, b in zip(title, title[1:], strict=False)
        if _is_title_content_word(a) and _is_title_content_word(b) and _is_subseq(qt, [a, b])
    ]
    year_raw = str(meta.get("anno") or meta.get("year") or "")
    years = {
        t
        for t in [*_words(year_raw), *title]
        if re.fullmatch(r"(?:19|20)\d{2}", t)
    }
    present = set(_words(passage))
    found += [t for t in qt if t in years and t not in present]
    return list(dict.fromkeys(found))


_REF_P4_RE = re.compile(
    r"\b(?:this|that|these|those) (?:passage|text|excerpt|extract|section|paragraph|chapter|page|document|brano)s?\b"
    r"|\b(?:questo|questa|questi|queste|nel presente|nella presente) "
    r"(?:passaggio|brano|testo|estratto|sezione|paragrafo|capitolo|pagina|documento)\b"
    r"|\bthe (?:passage|text|excerpt|extract|document|page)\b"
    r"|\b(?:passage|passaggio|brano)\s+[ab]\b"
    r"|\b(?:both|entrambi i|entrambe le)\s+(?:passages|passaggi|brani)\b"
    r"|\b(?:sopra|sotto)\s+(?:riportat\w*|indicat\w*|menzionat\w*|citat\w*|descritt\w*)\b"
    r"|\b(?:as (?:mentioned|stated|shown|described|listed) (?:above|below|here))\b"
    r"|\bsee (?:above|below)\b",
    re.IGNORECASE,
)


def passage_ref_p4(question: str) -> bool:
    return synth.passage_ref(question) or bool(_REF_P4_RE.search(question))


_PAGE_EN_RE = re.compile(r"\b(?:in|from|at) which (?:page|pagina)\b", re.IGNORECASE)


def is_index_question(question: str) -> bool:
    """Return True if ``question`` asks about pages, ToC, or indexes."""
    return synth.is_index_question(question) or bool(_PAGE_EN_RE.search(question))


# --- quote copy check (rule 2): table row labels and digits are masked with unique sentinels


def _mask_table(quote: str) -> list[str]:
    """Replace leading row label and numeric tokens with unique sentinels so they cannot trigger copy."""
    out: list[str] = []
    in_label = True
    for i, t in enumerate(_words(quote)):
        if re.search(r"\d", t):
            in_label = False
            out.append(f"\x00{i}")
        elif in_label:
            out.append(f"\x00{i}")
        else:
            out.append(t)
    return out


def _max_run(question: list[str], quote: list[str]) -> int:
    """Longest contiguous token run from ``quote`` appearing in ``question``."""
    best = 0
    for i in range(len(quote)):
        for k in range(best + 1, len(quote) - i + 1):
            if _is_subseq(question, quote[i : i + k]):
                best = k
            else:
                break
    return best


def copy_exceeds_limit(question: str, quote: str, qtype: str) -> bool:
    qt = _words(question)
    ct = _mask_table(quote) if qtype == "tabella" else _words(quote)
    return _max_run(qt, ct) > MAX_COPY


def overlap_p4(question: str, quotes: list[str]) -> float:
    """Fraction of question content words present in ``quotes`` (for diagnostics)."""
    return round(R.lexical_overlap(question, " ".join(quotes)), 4)


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# ------------------------------------------------------------------------ p5s form-specific filters

_ALLOWED_OPENING = re.compile(
    r"(?:\bl['’]|\b(?:il|lo|la|un|uno|una|quel|quello|quella)\s+)"
    r"(?:passaggio|brano|tratto|punto|paragrafo|parte|sezione|clausola|disposizione|testo)\s+"
    r"(?:che|in cui|dove|nel quale|nella quale|relativ[oa] a|su cui)\b"
    r"|\b(?:the|a|that)\s+(?:passage|part|section|paragraph|clause|provision|excerpt|text|portion|spot|point)\s+"
    r"(?:that|which|where|in which|stating|describing|explaining|saying|about|on|covering)\b",
    re.IGNORECASE,
)
_LIST_REQUEST = re.compile(
    r"\belenc\w*|\btutt[eio]\b|\bogni\b|\bciascun\w*|\bquali sono\b|\bcategori\w*"
    r"|\bpassaggi\b|\bbrani\b|\bclausole\b|\bsezioni\b"
    r"|\blist(?:s|ing|ed)?\b|\ball\b|\bevery\b|\beach\b|\benumerat\w*|\bwhich are\b|\bwhat are\b"
    r"|\bcategor(?:y|ies)\b|\bpassages\b|\bclauses\b|\bsections\b",
    re.IGNORECASE,
)


def names_not_in_passage_by_sentence(
    question: str, passage: str, context: Iterable[str] = (), meta: dict | None = None
) -> list[str]:
    """Run ``synth.names_not_in_passage`` sentence-by-sentence so preamble openings are skipped."""
    sentences = [f for f in re.split(r"(?<=[.!?])\s+", question.strip()) if f]
    out: list[str] = []
    for s in sentences or [question]:
        out += synth.names_not_in_passage(s, passage, context, meta)
    return list(dict.fromkeys(out))


def strip_opening(question: str) -> str:
    """Strip one allowed opening phrase ("Trova il passaggio che...", "Find the passage that...")."""
    return _ALLOWED_OPENING.sub(" ", question, count=1)


def is_list_request(question: str) -> bool:
    """Return True if ``question`` requests lists, categories, or multiple passages."""
    return bool(_LIST_REQUEST.search(question))


def _name_tokens(meta: dict | None) -> set[str]:
    """Non-stopword non-numeric tokens (>= 3 chars) from issuer and document title."""
    m = meta or {}
    issuer = str(m.get("emittente") or m.get("issuer") or "")
    title = str(m.get("titolo") or m.get("title") or "")
    toks = _words(issuer) + _words(title)
    return {t for t in toks if len(t) >= 3 and not t.isdigit() and t not in _NAME_STOPWORDS}


def copy_p5s(question: str, quote: str, qtype: str, meta: dict | None, variant: str | None) -> bool:
    """Check whether consecutive word copying exceeds ``MAX_COPY``, exempting table labels and ``con_nome`` names."""
    qt = _words(question)
    ct = _mask_table(quote) if qtype == "tabella" else _words(quote)
    if variant == "con_nome":
        name_toks = _name_tokens(meta)
        ct = [f"\x00n{i}" if t in name_toks else t for i, t in enumerate(ct)]
    return _max_run(qt, ct) > MAX_COPY


# --- p5s2: unresolved deictic participle references ("the two named utilities", "le due società nominate")

_PARTICIPLES_IT = (
    r"(?:indicat|nominat|citat|menzionat|specificat|suddett|summenzionat|sopraccitat|sopramenzionat|predett|"
    r"succitat|anzidett|sopraindicat)[oaie]"
)
_PARTICIPLES_EN = (
    r"(?:named|mentioned|indicated|specified|cited|aforementioned|above-mentioned|abovementioned|"
    r"aforesaid)"
)
_ARTICLES_IT = (
    r"(?:(?:il|lo|la|i|gli|le|del|dello|della|dei|degli|delle|nel|nello|nella|nei|negli|nelle|al|allo|alla|ai|agli|"
    r"alle|dal|dallo|dalla|dai|dagli|dalle|sul|sullo|sulla|sui|sugli|sulle|quest[oaie]|quell[oaie]|quegli|quei|"
    r"detto|detta|detti|dette)\s+|l['’])"
)
_NUMERALS_IT = r"(?:(?:due|tre|quattro|cinque|sei|entrambi|entrambe|diversi|diverse|vari|varie)\s+)?"
_NUMERALS_EN = r"(?:(?:two|three|four|five|six|both|several|various)\s+)?"
_ARTICLES_EN = r"(?:the|these|those|said)\s+"
_PRENOMINAL = (
    re.compile(rf"\b{_ARTICLES_EN}{_NUMERALS_EN}{_PARTICIPLES_EN}\s+[\w'’-]+", re.IGNORECASE),
    re.compile(rf"\b{_ARTICLES_IT}{_NUMERALS_IT}{_PARTICIPLES_IT}\s+[\w'’-]+", re.IGNORECASE),
)
_POSTNOMINAL = (
    re.compile(rf"\b{_ARTICLES_EN}((?:[\w'’-]+\s+){{1,3}}?){_PARTICIPLES_EN}\b(?P<tail>[^?!.]*)", re.IGNORECASE),
    re.compile(rf"\b{_ARTICLES_IT}((?:[\w'’-]+\s+){{1,3}}?){_PARTICIPLES_IT}\b(?P<tail>[^?!.]*)", re.IGNORECASE),
)
_MID_VERBS = frozenset(
    {
        *("che", "chi", "cui", "viene", "vengono", "è", "sono", "era", "erano", "risulta", "risultano"),
        *("stata", "stato", "stati", "state", "sia", "siano", "venga", "vengano", "e", "ed", "o", "ma", "non"),
        *("that", "which", "who", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had"),
        *("does", "did", "do", "will", "would", "can", "could", "may", "must", "and", "or", "but", "not"),
    }
)
_COMPLEMENT = re.compile(
    r"^\s*(?:di|del|dello|della|dei|degli|delle|dell['’]|per|con|a|al|allo|alla|ai|agli|alle|all['’]|secondo|come|"
    r"rispetto|of|for|under|to|as|with|according)\b",
    re.IGNORECASE,
)
_AGENT = re.compile(
    r"^\s*(?:da|dal|dallo|dalla|dai|dagli|dalle|dall['’]|by|from)\s+(?:(?:il|lo|la|i|gli|le|the)\s+)?(?=(\S))",
    re.IGNORECASE,
)
_LOCATIVE = re.compile(
    r"^\s*(?:in|nel|nello|nella|nei|negli|nelle|nell['’]|su|sul|sullo|sulla|sui|sugli|sulle|at|on|within|during)\s+"
    r"(?:(?:il|lo|la|i|gli|le|the|a|an)\s+)?(?=(\S))",
    re.IGNORECASE,
)
_FIXED_TERM = re.compile(r"\bnamed\s+executive\b", re.IGNORECASE)


def _names_entity(text: str) -> bool:
    t = text.lstrip()
    return bool(t) and (t[0].isupper() or t[0].isdigit() or t[0] in "\"'«“‘")


def deictic_ref_p5s2(question: str) -> str | None:
    """Detect unresolved pre/postnominal deictic participles ("the two named utilities"). ``p5s2`` only."""
    question = _FIXED_TERM.sub("executive", question)
    for rx in _PRENOMINAL:
        m = rx.search(question)
        if m:
            return m.group(0).strip().lower()
    for rx in _POSTNOMINAL:
        for m in rx.finditer(question):
            if any(w in _MID_VERBS for w in re.findall(r"[\w'’-]+", m.group(1).lower())):
                continue
            tail = m.group("tail")
            ag = _AGENT.match(tail) or _LOCATIVE.match(tail)
            if _COMPLEMENT.match(tail) or _names_entity(tail) or (ag and _names_entity(tail[ag.end(0) :])):
                continue
            return m.group(0).strip().lower()
    return None


def max_continuous_prose(text: str, start: int, end: int, table_rows: list[tuple[int, int]]) -> int:
    """Longest contiguous non-table prose run in ``text[start:end]`` (>= 60% alphabetic non-space chars)."""
    cuts = [(max(a, start), min(b, end)) for a, b in table_rows if a < end and start < b]
    cuts += [(start + m.start(), start + m.end()) for m in synth.PAGE_MARKER_RE.finditer(text[start:end])]
    cuts.sort()
    best = 0
    cursor = start
    for a, b in [*cuts, (end, end)]:
        if a > cursor:
            piece = text[cursor:a].strip()
            non_space = re.sub(r"\s", "", piece)
            if non_space and sum(c.isalpha() for c in non_space) / len(non_space) >= 0.6:
                best = max(best, len(piece))
        cursor = max(cursor, b)
    return best


def _rejection_reasons_p5s(
    question: str,
    quotes: list[str],
    lang: str,
    *,
    qtype: str,
    form: str,
    variant: str | None,
    meta: dict | None,
    passage: str,
    context: list[str],
    spans: list[tuple[int, int] | None] | None,
    in_table: list[bool] | None,
    header_text: str | None,
    seen: set[str] | None,
    prompt: str = PROMPT_SLICE,
) -> list[str]:
    """Filter checks for ``p5s`` and ``p5s2`` parameterized by ``FORM_SPECS[form]``."""
    spec = FORM_SPECS[form]
    if qtype != spec["type"]:
        raise ValueError(f"Form {form!r} has type {spec['type']!r}, not {qtype!r}")
    if (form == "coppia") != (variant is not None) or (variant is not None and variant not in VARIANTS):
        raise ValueError(f"Invalid variant {variant!r} for form {form!r}")
    dom = question.strip()
    reasons: list[str] = []
    lo, hi = spec["words"]
    if not lo <= len(re.findall(r"\w+", dom)) <= hi:
        reasons.append("question_length")
    if spec["interrogative"] is True and not dom.endswith("?"):
        reasons.append("not_interrogative")
    if spec["interrogative"] is False and "?" in dom:
        reasons.append("question_mark_forbidden")
    cmin, cmax = spec["quote"]
    if any(not cmin <= len(c) <= cmax for c in quotes):
        reasons.append("quote_length")
    elif form == "lunga" and spans and spans[0] is not None and not cmin <= spans[0][1] - spans[0][0] <= cmax:
        reasons.append("quote_length")
    rest = strip_opening(dom) if spec["opening_allowed"] else dom
    if passage_ref_p4(rest) or synth.non_standalone_deictic(rest, meta):
        reasons.append("not_standalone")
    if prompt == PROMPT_SLICE2 and deictic_ref_p5s2(rest):
        reasons.append("deictic_ref")
    names = doc_name_mentions(dom, meta, passage)
    if variant == "con_nome":
        if not names:
            reasons.append("missing_doc_name")
    elif names:
        reasons.append("doc_name")
    if any(copy_p5s(dom, c, qtype, meta, variant) for c in quotes):
        reasons.append("quote_copy")
    if is_index_question(dom):
        reasons.append("index_question")
    if any(R.d3_index(c, header_text) for c in quotes):
        reasons.append("index_answer")
    if any(synth.is_fragment(c, "tabella" if qtype == "tabella" else "puntuale") for c in quotes):
        reasons.append("fragment")
    if names_not_in_passage_by_sentence(dom, passage, context, meta):
        reasons.append("name_not_in_passage")
    if synth.detect_language(dom) not in ("?", lang):
        reasons.append("wrong_language")
    if spec["lists_forbidden"] and is_list_request(dom):
        reasons.append("list_or_multiple_answers")
    if spans is not None:
        if any(sp is None for sp in spans):
            reasons.append("quote_not_found")
        elif in_table is not None:
            if qtype == "puntuale" and in_table[0]:
                reasons.append("table_row_in_puntuale")
            if qtype == "tabella" and not in_table[0]:
                reasons.append("not_table_row")
    if qtype == "tabella" and (spans is None or all(sp is not None for sp in spans)):
        if not header_text or not header_text.strip():
            reasons.append("missing_header")
        else:
            reasons += [x for x in synth.eval_header(header_text, quotes[0]) if x not in reasons]
    if seen is not None and question_key(dom) in seen:
        reasons.append("duplicate")
    return list(dict.fromkeys(reasons))


def rejection_reasons_p4(
    question: str,
    quotes: list[str],
    lang: str,
    *,
    qtype: str,
    meta: dict | None = None,
    passage: str = "",
    context: Iterable[str] = (),
    spans: list[tuple[int, int] | None] | None = None,
    in_table: list[bool] | None = None,
    header_text: str | None = None,
    question_alt: str | None = None,
    seen: set[str] | None = None,
    form: str | None = None,
    variant: str | None = None,
    prompt: str = PROMPT_SLICE,
) -> list[str]:
    """Return rejection reason codes for a candidate question (empty list means accepted)."""
    if qtype not in TYPES:
        raise ValueError(f"Unknown type: {qtype!r}")
    ctx_list = list(context)
    if form is not None:
        if form not in FORMS:
            raise ValueError(f"Unknown form: {form!r}")
        return _rejection_reasons_p5s(
            question,
            quotes,
            lang,
            qtype=qtype,
            form=form,
            variant=variant,
            meta=meta,
            passage=passage,
            context=ctx_list,
            spans=spans,
            in_table=in_table,
            header_text=header_text,
            seen=seen,
            prompt=prompt,
        )
    dom = question.strip()
    reasons: list[str] = []
    if not QUESTION_WORDS[0] <= len(re.findall(r"\w+", dom)) <= QUESTION_WORDS[1]:
        reasons.append("question_length")
    if not dom.endswith("?"):
        reasons.append("not_interrogative")
    if any(not synth.MIN_QUOTE <= len(c) <= synth.MAX_QUOTE for c in quotes):
        reasons.append("quote_length")
    if passage_ref_p4(dom) or synth.non_standalone_deictic(dom, meta):
        reasons.append("not_standalone")
    if doc_name_mentions(dom, meta, passage):
        reasons.append("doc_name")
    if any(copy_exceeds_limit(dom, c, qtype) for c in quotes):
        reasons.append("quote_copy")
    if is_index_question(dom):
        reasons.append("index_question")
    if any(R.d3_index(c, header_text) for c in quotes):
        reasons.append("index_answer")
    if any(synth.is_fragment(c, "tabella" if qtype == "tabella" else "puntuale") for c in quotes):
        reasons.append("fragment")
    if synth.names_not_in_passage(dom, passage, ctx_list, meta):
        reasons.append("name_not_in_passage")
    if synth.detect_language(dom) not in ("?", lang):
        reasons.append("wrong_language")
    alt = (question_alt or "").strip()
    if not alt:
        reasons.append("missing_translation")
    elif synth.detect_language(alt) == lang or _fold(alt) == _fold(dom):
        reasons.append("translation_wrong_language")
    if spans is not None:
        if any(s is None for s in spans):
            reasons.append("quote_not_found")
        elif qtype == "multihop2":
            if _overlaps(spans[0], spans[1]) or _fold(quotes[0]) == _fold(quotes[1]):
                reasons.append("hops_not_distinct")
        elif in_table is not None:
            if qtype == "puntuale" and in_table[0]:
                reasons.append("table_row_in_puntuale")
            if qtype == "tabella" and not in_table[0]:
                reasons.append("not_table_row")
    if qtype == "tabella" and (spans is None or all(s is not None for s in spans)):
        if not header_text or not header_text.strip():
            reasons.append("missing_header")
        else:
            reasons += [x for x in synth.eval_header(header_text, quotes[0]) if x not in reasons]
    if seen is not None and question_key(dom) in seen:
        reasons.append("duplicate")
    return list(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------------------- records

def p4_record(
    *,
    run: str,
    split: str,
    doc_id: str,
    lang: str,
    qtype: str,
    question: str,
    question_alt: str | None = None,
    texts: list[str],
    spans: list[tuple[int, int]],
    windows: list[synth.Window],
    header_span: tuple[int, int] | None = None,
    header_text: str | None = None,
    prompt: str = PROMPT,
    form: str | None = None,
    pair_id: str | None = None,
    variant: str | None = None,
    slice_name: str | None = None,
) -> dict:
    """Serialize an accepted question record (preserves exact on-disk dataset JSON schema)."""
    _verify_prompt(prompt)
    _verify_form(prompt, form, qtype)
    if (variant is not None or pair_id is not None) and form != "coppia":
        raise ValueError("pair_id and variant are only allowed for the coppia form")
    if form == "coppia" and (pair_id is None or variant not in VARIANTS):
        raise ValueError("The coppia form requires pair_id and a valid variant")
    multi = qtype == "multihop2"
    table = qtype == "tabella" and header_span is not None
    qid = f"v2-{split}-" + hashlib.sha1(f"{run}:{doc_id}:{spans}:{question}".encode()).hexdigest()[:10]
    rec = {
        "qid": qid,
        "doc_id": doc_id,
        "split": split,
        "type": qtype,
        "hops": HOPS[qtype],
        "lingua": lang,
        "question": question,
        "lingua_alt": OTHER_LANG[lang],
        "question_alt": question_alt,
        "answer_text": " ".join(texts) if multi else texts[0],
        "answer_texts": list(texts),
        "answer_char_spans": [list(s) for s in spans] + ([list(header_span)] if table else []),
        "hop_spans": [list(s) for s in spans],
        "header_char_spans": [list(header_span)] if table else [],
        "header_text": header_text if table else None,
        "sovrapposizione_lessicale": overlap_p4(question, texts),
        "generator": "luna",
        "prompt": prompt,
        "finestra": [windows[0].start, windows[0].end],
        "pagine": list(windows[0].pages),
    }
    if multi:
        rec["pagine"] = [min(f.pages[0] for f in windows), max(f.pages[1] for f in windows)]
        rec["finestre_hop"] = [[f.start, f.end] for f in windows]
        rec["pagine_hop"] = [list(f.pages) for f in windows]
    if form is not None:
        del rec["question_alt"], rec["lingua_alt"]
        rec["forma"] = form
        if slice_name is not None:
            rec["fetta"] = slice_name
        if form == "coppia":
            rec["pair_id"] = pair_id
            rec["variante"] = variant
    return rec


# -------------------------------------------------------------------------------------- multihop

_TERM_RE = re.compile(r"\b[A-ZÀ-Ý][\wÀ-ÿ'’-]{3,}|\b[A-Z][A-Z0-9-]{3,}|\b\d[\d.,]{2,}\d")


def _window_terms(text: str, doc_vocab: set[str]) -> set[str]:
    """Extract capitalized/numeric content terms excluding stopwords, months, years, and title/issuer."""
    out: set[str] = set()
    for m in _TERM_RE.finditer(text):
        t = max(re.split(r"['’-]", _fold(m.group(0))), key=len)
        if len(t) < 4 or t in doc_vocab or t in _NAME_STOPWORDS or t in synth._MONTHS:  # noqa: SLF001
            continue
        if re.fullmatch(r"(?:19|20)\d{2}", t):
            continue
        out.add(t)
    return out


def _nearly_equal(a: str, b: str) -> bool:
    sa = {t for t in _words(a) if len(t) >= 4}
    sb = {t for t in _words(b) if len(t) >= 4}
    return bool(sa | sb) and len(sa & sb) / len(sa | sb) >= 0.5


def multihop_pairs(
    doc: synth.SynthDoc,
    max_pairs: int,
    seed: int,
    *,
    passage_tokens: int = PASSAGE_TOKENS,
    distance: int = MULTIHOP_DISTANCE,
) -> list[tuple[synth.Window, synth.Window, tuple[str, ...]]]:
    """Deterministic disjoint same-document window pairs linked by shared rare terms."""
    if max_pairs <= 0:
        return []
    text = doc.text
    windows = [
        w
        for w in synth.doc_windows(doc.doc_id, text, window_tokens=passage_tokens)
        if not synth.is_index_window(text[w.start : w.end])
    ]
    if len(windows) < 2:
        return []
    issuer = str(doc.meta.get("emittente") or doc.meta.get("issuer") or "")
    title = str(doc.meta.get("titolo") or doc.meta.get("title") or "")
    doc_vocab = set(_words(issuer)) | set(_words(title))
    terms = [_window_terms(text[w.start : w.end], doc_vocab) for w in windows]
    freq = Counter(t for ts in terms for t in ts)
    rare = [{t for t in ts if freq[t] <= MAX_RARE_FREQ} for ts in terms]
    index: dict[str, list[int]] = defaultdict(list)
    for i, ts in enumerate(rare):
        for t in ts:
            index[t].append(i)
    shared: dict[tuple[int, int], set[str]] = defaultdict(set)
    for t, idx in index.items():
        if len(idx) >= 2:
            for a, b in itertools.combinations(idx, 2):  # idx is sorted ascending: a < b, so A precedes B
                shared[(a, b)].add(t)
    candidates = []
    for (a, b), ts in shared.items():
        alpha = [t for t in ts if re.search(r"[^\W\d_]", t)]
        if len(ts) < MIN_SHARED_TERMS or len(alpha) < MIN_ALPHA_TERMS:
            continue
        wa, wb = windows[a], windows[b]
        if wb.start - wa.end < distance:
            continue
        if not (wa.pages[1] < wb.pages[0] or wb.pages[1] < wa.pages[0]):
            continue
        if _nearly_equal(text[wa.start : wa.end], text[wb.start : wb.end]):
            continue
        candidates.append((a, b, tuple(sorted(ts)), len(alpha)))
    candidates.sort()
    random.Random(seed).shuffle(candidates)
    candidates.sort(key=lambda c: (-c[3], -len(c[2])))
    used: set[int] = set()
    out = []
    for a, b, ts, _ in candidates:
        if a in used or b in used:
            continue
        used |= {a, b}
        out.append((windows[a], windows[b], ts))
        if len(out) >= max_pairs:
            break
    return out


def merge_context(*lists: Iterable[str], max_items: int = 6) -> list[str]:
    """Deduplicate section titles across multiple passages (used by multihop pairs)."""
    return list(dict.fromkeys(x for lst in lists for x in lst))[:max_items]
