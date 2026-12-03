# ruff: noqa: E501
"""Prompt texts and specs for ``p5s`` / ``p5s2`` (internal slice, ``docs/13-internal-slice-spec.md``).

Data and prompt templates only; zero dependencies on ``synth`` / ``synth_v2`` (which import this module).
``p5s`` uses bulleted constraints and distinct wording from ``p4``/``p4t``, with the same underlying
guarantees (verbatim quote, no document name except in ``con_nome``, no pages or indexes, standalone
question, at most 3 consecutive copied words, no external benchmark hints or translations).

Forms: ``breve``, ``richiesta``, ``preambolo``, ``lunga``, ``tabella``, ``coppia``. For each form,
``FORM_SPECS`` defines record type, word range, whether ``?`` is required/forbidden, quote length range,
and document-name handling. Format placeholders are ``{n} {minc} {maxc} {pmin} {pmax}``.
"""

from __future__ import annotations

FORMS = ("breve", "richiesta", "preambolo", "lunga", "tabella", "coppia")
DEFAULT_QUOTES = {
    "breve": 25,
    "richiesta": 15,
    "preambolo": 20,
    "lunga": 15,
    "tabella": 15,
    "coppia": 10,
}
FORM_SUFFIX = {
    "breve": "brv",
    "richiesta": "ric",
    "preambolo": "pre",
    "lunga": "lun",
    "tabella": "tbl",
    "coppia": "cop",
}
FORM_FROM_SUFFIX = {v: k for k, v in FORM_SUFFIX.items()}
VARIANTS = ("senza_nome", "con_nome")

# interrogative: True = '?' required; False = '?' forbidden anywhere; None = optional (preambolo
# ending may be either a question or an instruction).
# name: "forbidden" = document name disallowed; "variant" = depends on coppia variant.
# opening_allowed: form may begin with "Trova il passaggio che..." / "Find the passage that...".
FORM_SPECS: dict[str, dict] = {
    "breve": {"type": "puntuale", "words": (8, 35), "interrogative": True, "quote": (15, 400), "name": "forbidden", "opening_allowed": False, "lists_forbidden": False},
    "richiesta": {"type": "puntuale", "words": (8, 35), "interrogative": False, "quote": (15, 400), "name": "forbidden", "opening_allowed": True, "lists_forbidden": True},
    "preambolo": {"type": "puntuale", "words": (40, 90), "interrogative": None, "quote": (100, 400), "name": "forbidden", "opening_allowed": True, "lists_forbidden": False},
    "lunga": {"type": "puntuale", "words": (8, 35), "interrogative": True, "quote": (400, 900), "name": "forbidden", "opening_allowed": False, "lists_forbidden": False},
    "tabella": {"type": "tabella", "words": (8, 35), "interrogative": True, "quote": (15, 400), "name": "forbidden", "opening_allowed": False, "lists_forbidden": False},
    "coppia": {"type": "puntuale", "words": (8, 35), "interrogative": True, "quote": (15, 400), "name": "variant", "opening_allowed": False, "lists_forbidden": False},
}  # fmt: skip
TYPE_BY_FORM = {f: s["type"] for f, s in FORM_SPECS.items()}

# ---------------------------------------------------------------------------------------- Italian prompts (byte-frozen)

_IT_APERTURA = (
    "Sei un redattore di quesiti per mettere alla prova un motore di ricerca su raccolte di documenti. Ti viene "
    "consegnato un tratto (il BRANO) di UN documento della raccolta, con qualche dato di contorno. "
)
_IT_PROVENIENZA = (
    "- Provenienza: il quesito non deve lasciar capire da quale documento, ente, rapporto, edizione o prodotto "
    "viene il tratto; vietati denominazioni dell'emittente, titoli, anni di edizione, marchi e sigle di modello. Sono "
    "invece lecite le idee, le norme, le cifre e le entità di cui parla il tratto stesso.\n"
)
_IT_LESSICO = (
    "- Lessico: immagina un lettore che il testo non l'ha mai visto e riformula con parole tue, con sinonimi o "
    "perifrasi al posto dei termini caratteristici. Non più di tre parole di fila possono coincidere con la "
    "citazione.\n"
)
_IT_LESSICO_TABELLA = (
    "- Lessico: a parte l'etichetta della riga e le sue cifre, che si possono riprendere, riformula con parole tue; "
    "non più di tre parole di fila possono coincidere con la citazione.\n"
)
_IT_AUTONOMIA = (
    "- Autonomia: il quesito deve capirsi da solo; niente rimandi a «il tratto», «il testo», «la sezione», «la "
    "pagina», «sopra» o «sotto».\n"
)
_IT_CITAZIONE = (
    "- Citazione: riportala identica, carattere per carattere, spazi e a capo compresi, lunga da {minc} a {maxc} "
    "caratteri; da sola deve contenere l'intera risposta.\n"
)
_IT_ESCLUSIONI = "- Escludi pagine, indici, sommari, firme, date di pubblicazione e curiosità simili.\n"
_IT_CHIUSURA = (
    "Scrivi nella lingua del tratto (italiano), senza tradurre e senza altri campi. Se il tratto non offre nulla di "
    'adatto rispondi con {"domande": []}. '
)
_IT_SCHEMA = 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ...}]}.'
_IT_SCHEMA_COPPIA = 'Rispondi SOLO con JSON: {"domande": [{"citazione": ..., "senza_nome": ..., "con_nome": ...}]}.'

_IT_COMPITO = (
    "Componi {n} quesito/i distinti, ciascuno con risposta reperibile SOLO in questo tratto, e per ognuno la "
    "citazione che la contiene. "
)

_IT_COMPITO_COPPIA = (
    "Scegli {n} citazione/i distinte del tratto, ciascuna con una risposta reperibile SOLO qui, e per ognuna scrivi "
    "i due quesiti descritti sotto. "
)

_IT_FORMA = {
    "breve": (
        "Forma: UNA frase interrogativa di {pmin}-{pmax} parole, chiusa dal punto interrogativo, su un solo fatto del "
        "tratto. Cambia l'avvio da un quesito all'altro (chi, che cosa, quanto, quando, perché, in che modo, quale).\n"
    ),
    "richiesta": (
        "Forma: non una domanda ma un'istruzione di ricerca rivolta a un assistente, che chiede di ritrovare UN solo "
        "passaggio, per esempio «Trova il passaggio che spiega…», «Individua dove si stabilisce…», «Cerca la parte che "
        "indica…». Da {pmin} a {pmax} parole, senza il punto interrogativo in nessun punto. Vietati elenchi, categorie, "
        "«tutti», «tutte», «ogni» e richieste di più passaggi: la risposta giusta deve essere una sola.\n"
    ),
    "preambolo": (
        "Forma: un messaggio di {pmin}-{pmax} parole in due parti. Prima un breve contesto in cui chi scrive descrive "
        "la propria situazione con entità, ruoli, cifre o circostanze plausibili che NON stanno nella citazione (sono "
        "distrattori): prendili da altri punti del BRANO, non inventarli e mai da titoli, intestazioni o dal nome del "
        "documento o dell'emittente, e fa' in modo che non contengano la risposta né ne formino un'altra. Poi, per ultima, la richiesta vera e propria (domanda o "
        "istruzione), che ha come unica risposta la citazione.\n"
    ),
    "lunga": (
        "Forma: UNA frase interrogativa di {pmin}-{pmax} parole, chiusa dal punto interrogativo, come per un quesito "
        "breve. La citazione però è un tratto coerente e continuo di almeno {minc} e al più {maxc} caratteri (più frasi "
        "o un paragrafo intero) che da solo svolge la risposta: non unire punti lontani del tratto. Se il tratto non "
        'contiene un brano coerente così lungo rispondi con {"domande": []}: non è un errore.\n'
    ),
    "tabella": (
        "Il tratto contiene righe di una TABELLA, una per linea (l'etichetta e poi i valori). Forma: UNA frase "
        "interrogativa di {pmin}-{pmax} parole, chiusa dal punto interrogativo, che individua la riga dalla sua "
        "ETICHETTA e dice quale colonna, anno o periodo interessa (sono il contenuto, non la fonte). La citazione è la "
        "riga intera, etichetta inclusa.\n"
    ),
    "coppia": (
        "Per OGNI citazione scrivi DUE quesiti sulla stessa informazione, ciascuno una frase interrogativa di "
        "{pmin}-{pmax} parole chiusa dal punto interrogativo:\n"
        "- «senza_nome»: non lascia capire da quale documento, ente, rapporto, edizione o prodotto viene il tratto "
        "(niente denominazioni dell'emittente, titoli, anni di edizione, marchi, sigle di modello);\n"
        "- «con_nome»: stessa informazione, ma chiesta nominando in modo naturale l'emittente o il documento, come "
        "farebbe chi sa da dove viene (usa i dati «Emittente» e «Documento» dell'intestazione).\n"
        "I due quesiti devono differire per parole e struttura, non solo per il nome.\n"
    ),
}

# ---------------------------------------------------------------------------------------- English prompts (byte-frozen)

_EN_APERTURA = (
    "You are an editor of probe questions that stress-test a search engine over document collections. You are handed "
    "an excerpt (the PASSAGE) of ONE document of the collection, with a few details around it. "
)
_EN_PROVENIENZA = (
    "- Origin: the question must not reveal which document, organisation, report, edition or product the excerpt "
    "comes from; no issuer names, titles, edition years, brands or model codes. Ideas, rules, figures and entities "
    "the excerpt itself talks about are fine.\n"
)
_EN_LESSICO = (
    "- Wording: picture a reader who has never seen the text and rephrase in your own words, using synonyms or "
    "periphrases for the distinctive terms. No more than three words in a row may match the quote.\n"
)
_EN_LESSICO_TABELLA = (
    "- Wording: apart from the row label and its figures, which you may reuse, rephrase in your own words; no more "
    "than three words in a row may match the quote.\n"
)
_EN_AUTONOMIA = (
    "- Stand-alone: the question must be understood by itself; no pointers to 'the excerpt', 'the text', 'the "
    "section', 'the page', 'above' or 'below'.\n"
)
_EN_CITAZIONE = (
    "- Quote: reproduce it identically, character by character, spaces and line breaks included, from {minc} to "
    "{maxc} characters long; on its own it must hold the whole answer.\n"
)
_EN_ESCLUSIONI = "- Leave out page numbers, tables of contents, signatures, publication dates and similar trivia.\n"
_EN_CHIUSURA = (
    "Write in the language of the excerpt (English), without translating and without extra fields. If the excerpt "
    'offers nothing suitable answer with {"domande": []}. '
)
_EN_SCHEMA = 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ...}]}.'
_EN_SCHEMA_COPPIA = 'Output ONLY JSON: {"domande": [{"citazione": ..., "senza_nome": ..., "con_nome": ...}]}.'

_EN_COMPITO = (
    "Compose {n} distinct question(s), each with an answer to be found ONLY in this excerpt, and for each the quote "
    "that holds it. "
)

_EN_COMPITO_COPPIA = (
    "Pick {n} distinct quote(s) from the excerpt, each holding an answer to be found ONLY here, and for each write "
    "the two questions described below. "
)

_EN_FORMA = {
    "breve": (
        "Form: ONE interrogative sentence of {pmin}-{pmax} words, closed by a question mark, on a single fact of the "
        "excerpt. Vary the opening from one question to the next (who, what, how much, when, why, how, which).\n"
    ),
    "richiesta": (
        "Form: not a question but a search instruction addressed to an assistant, asking it to locate ONE single "
        "passage, for instance 'Find the passage that states…', 'Locate where it is established…', 'Look up the part "
        "that says…'. From {pmin} to {pmax} words, with no question mark anywhere. Lists, categories, 'all', 'every' "
        "and requests for several passages are banned: there must be exactly one right answer.\n"
    ),
    "preambolo": (
        "Form: a message of {pmin}-{pmax} words in two parts. First a short context in which the writer describes "
        "their situation with plausible entities, roles, figures or circumstances that are NOT in the quote (they are "
        "distractors): take them from other places of the PASSAGE, do not invent them and never take them from titles, "
        "headings or the name of the document or issuer, and make sure they neither contain the answer nor amount to another one. Then, last, the actual request (a "
        "question or an instruction), whose only answer is the quote.\n"
    ),
    "lunga": (
        "Form: ONE interrogative sentence of {pmin}-{pmax} words, closed by a question mark, as for a short question. "
        "The quote, however, is a coherent, continuous stretch of at least {minc} and at most {maxc} characters (several "
        "sentences or a whole paragraph) that develops the answer on its own: do not join distant spots of the "
        'excerpt. If the excerpt holds no coherent stretch that long answer with {"domande": []}: it is not an error.\n'
    ),
    "tabella": (
        "The excerpt holds rows of a TABLE, one per line (the label and then the values). Form: ONE interrogative "
        "sentence of {pmin}-{pmax} words, closed by a question mark, that picks the row by its LABEL and says which "
        "column, year or period matters (they are the content, not the source). The quote is the whole row, label "
        "included.\n"
    ),
    "coppia": (
        "For EACH quote write TWO questions on the same information, each a single interrogative sentence of "
        "{pmin}-{pmax} words closed by a question mark:\n"
        "- 'senza_nome': does not reveal which document, organisation, report, edition or product the excerpt comes "
        "from (no issuer names, titles, edition years, brands, model codes);\n"
        "- 'con_nome': same information, but asked by naming the issuer or the document in a natural way, as someone "
        "who knows where it comes from would (use the 'Emittente' and 'Documento' details of the header).\n"
        "The two questions must differ in wording and structure, not just in the name.\n"
    ),
}


def _constraints(lang: str, form: str) -> str:
    it = lang == "it"
    if form == "coppia":
        parts = [(_IT_LESSICO if it else _EN_LESSICO)]
    elif form == "tabella":
        parts = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO_TABELLA if it else _EN_LESSICO_TABELLA)]
    else:
        parts = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO if it else _EN_LESSICO)]
    parts += [(_IT_AUTONOMIA if it else _EN_AUTONOMIA), (_IT_CITAZIONE if it else _EN_CITAZIONE), (_IT_ESCLUSIONI if it else _EN_ESCLUSIONI)]
    return "".join(parts)


def system_template(form: str, lang: str, version: str = "p5s") -> str:
    """System prompt template for ``form`` in ``lang`` (``it`` or ``en``) with unfilled placeholders.

    ``version``: ``p5s`` (pilot-1 text, frozen) or ``p5s2`` (post-pilot revision below).
    """
    if form not in FORMS:
        raise ValueError(f"unknown form: {form!r} (expected one of {FORMS})")
    if version == "p5s2":
        return system_template_p5s2(form, lang)
    if version != "p5s":
        raise ValueError(f"unknown prompt version: {version!r}")
    it = lang == "it"
    task = _IT_COMPITO if it else _EN_COMPITO
    if form == "coppia":
        task = _IT_COMPITO_COPPIA if it else _EN_COMPITO_COPPIA
    body = (_IT_FORMA if it else _EN_FORMA)[form]
    schema = (_IT_SCHEMA_COPPIA if it else _EN_SCHEMA_COPPIA) if form == "coppia" else (_IT_SCHEMA if it else _EN_SCHEMA)
    label = "Vincoli:\n" if it else "Constraints:\n"
    return (_IT_APERTURA if it else _EN_APERTURA) + task + "\n" + body + label + _constraints(lang, form) + (_IT_CHIUSURA if it else _EN_CHIUSURA) + schema


# ---------------------------------------------------------------------------------------- Version p5s2 (byte-frozen)

VERSIONS = ("p5s", "p5s2")

_IT_APERTURA2 = (
    _IT_APERTURA
    + "Il BRANO è un'estrazione automatica da un PDF: le righe possono risultare mescolate (colonne affiancate, celle "
    "di tabella, intestazioni e numeri di pagina in mezzo a una frase), quindi un periodo può non essere continuo nel testo. "
)
_IT_AUTONOMIA2 = (
    "- Autonomia: il quesito deve capirsi da solo; niente rimandi a «il tratto», «il testo», «la sezione», «la "
    "pagina», «sopra» o «sotto», e niente rimandi a qualcosa che il quesito non descrive, come «l'ente indicato», «le "
    "due società nominate», «la certificazione citata», «il valore menzionato»: di' con parole tue di quale ente, "
    "società, certificazione o valore si tratta.\n"
)
_IT_CITAZIONE2 = (
    "- Citazione: un tratto di righe CONSECUTIVE del brano, copiato tale e quale, carattere per carattere, a capo "
    "compresi, lungo da {minc} a {maxc} caratteri; senza riordinare, saltare né unire righe. Se per completare la "
    "frase dovresti saltare delle righe (colonne affiancate, celle sparse), scegli un'altra citazione oppure rispondi "
    '{"domande": []}. Da sola deve contenere l\'intera risposta.\n'
)
_IT_CITAZIONE2_TABELLA = (
    "- Citazione: la riga intera della tabella, etichetta compresa, copiata tale e quale, carattere per carattere, "
    "lunga da {minc} a {maxc} caratteri; se la riga occupa più righe di testo consecutive riportale tutte, senza "
    "riordinare, saltare né unire righe di testo o celle lontane. Se non riesci a copiarla così, scegli un'altra riga "
    'oppure rispondi {"domande": []}.\n'
)
_IT_PROSA = (
    " La citazione è prosa (frasi complete): mai una riga di tabella, un elenco di cifre o una serie di voci con "
    'importi; se nel tratto c\'è solo materiale tabellare scegli un altro punto o rispondi {"domande": []}.\n'
)
_IT_FORMA2: dict[str, str] = {
    "preambolo": (
        "Forma: un messaggio in due parti, di NON MENO di 45 parole e di {pmax} al più, di norma 55-75: conta le parole "
        "prima di rispondere, un messaggio più corto non vale. Prima un contesto di almeno 30 parole in cui chi scrive "
        "descrive la propria situazione con entità, ruoli, cifre o circostanze plausibili che NON stanno nella citazione "
        "(sono distrattori): prendili da altri punti del BRANO, non inventarli e mai da titoli, intestazioni o dal nome "
        "del documento o dell'emittente, e fa' in modo che non contengano la risposta né ne formino un'altra. Poi, per "
        "ultima, la richiesta vera e propria (domanda o istruzione), che ha come unica risposta la citazione."
        + _IT_PROSA
    ),
    "tabella": (
        "Il tratto contiene righe di una TABELLA, una per linea (l'etichetta e poi i valori); una riga di tabella può "
        "occupare più righe di testo consecutive. Fra i dati di contorno trovi l'INTESTAZIONE DI COLONNA di quella "
        "tabella (colonne, anni, periodi, unità): serve a capire che cosa significano i valori, non è il nome del "
        "documento e non va citata come fonte. Scegli le righe SOLO dalla tabella con quell'intestazione, non da altre "
        "parti del tratto. Forma: UNA frase interrogativa di {pmin}-{pmax} parole, chiusa dal punto interrogativo, che "
        "individua la riga dalla sua ETICHETTA e dice quale colonna, anno o periodo (come nell'intestazione) interessa "
        "(sono il contenuto, non la fonte). La citazione è la riga intera, etichetta inclusa.\n"
    ),
}
for _f in ("breve", "richiesta", "coppia"):
    _IT_FORMA2[_f] = _IT_FORMA[_f].rstrip("\n") + _IT_PROSA
_IT_FORMA2["lunga"] = _IT_FORMA["lunga"]

_EN_APERTURA2 = (
    _EN_APERTURA
    + "The PASSAGE is an automatic extraction from a PDF: lines may be shuffled (side-by-side columns, table cells, "
    "headers and page numbers in the middle of a sentence), so a sentence may not be continuous in the text. "
)
_EN_AUTONOMIA2 = (
    "- Stand-alone: the question must be understood by itself; no pointers to 'the excerpt', 'the text', 'the "
    "section', 'the page', 'above' or 'below', and no pointers to something the question does not describe, such as "
    "'the named body', 'the two mentioned companies', 'the cited certification', 'the indicated value': say in your own "
    "words which body, company, certification or value you mean.\n"
)
_EN_CITAZIONE2 = (
    "- Quote: a run of CONSECUTIVE lines of the passage, copied as they stand, character by character, line breaks "
    "included, from {minc} to {maxc} characters long; do not reorder, skip or merge lines. If completing the "
    "sentence would mean skipping lines (side-by-side columns, scattered cells), pick another quote or answer "
    '{"domande": []}. On its own it must hold the whole answer.\n'
)
_EN_CITAZIONE2_TABELLA = (
    "- Quote: the whole table row, label included, copied as it stands, character by character, from {minc} to "
    "{maxc} characters long; if the row takes several consecutive text lines copy them all, without reordering, "
    "skipping or merging text lines or distant cells. If you cannot copy it that way, pick another row or answer "
    '{"domande": []}.\n'
)
_EN_PROSA = (
    " The quote is prose (complete sentences): never a table row, a list of figures or a series of items with "
    'amounts; if the excerpt is only tabular material pick another spot or answer {"domande": []}.\n'
)
_EN_FORMA2: dict[str, str] = {
    "preambolo": (
        "Form: a message in two parts, of NO FEWER than 45 words and at most {pmax}, normally 55-75: count the words "
        "before answering, a shorter message does not count. First a context of at least 30 words in which the writer "
        "describes their situation with plausible entities, roles, figures or circumstances that are NOT in the quote "
        "(they are distractors): take them from other places of the PASSAGE, do not invent them and never take them "
        "from titles, headings or the name of the document or issuer, and make sure they neither contain the answer "
        "nor amount to another one. Then, last, the actual request (a question or an instruction), whose only answer "
        "is the quote." + _EN_PROSA
    ),
    "tabella": (
        "The excerpt holds rows of a TABLE, one per line (the label and then the values); a table row may take several "
        "consecutive text lines. Among the details around it you find the COLUMN HEADER of that table (columns, years, "
        "periods, units): it tells what the values mean, it is not the name of the document and must not be cited as a "
        "source. Pick rows ONLY from the table with that header, not from other parts of the excerpt. Form: ONE "
        "interrogative sentence of {pmin}-{pmax} words, closed by a question mark, that picks the row by its LABEL and "
        "says which column, year or period (as in the header) matters (they are the content, not the source). The "
        "quote is the whole row, label included.\n"
    ),
}
for _f in ("breve", "richiesta", "coppia"):
    _EN_FORMA2[_f] = _EN_FORMA[_f].rstrip("\n") + _EN_PROSA
_EN_FORMA2["lunga"] = _EN_FORMA["lunga"]


def _constraints2(lang: str, form: str) -> str:
    it = lang == "it"
    if form == "coppia":
        parts = [(_IT_LESSICO if it else _EN_LESSICO)]
    elif form == "tabella":
        parts = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO_TABELLA if it else _EN_LESSICO_TABELLA)]
    else:
        parts = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO if it else _EN_LESSICO)]
    cit = (_IT_CITAZIONE2_TABELLA if it else _EN_CITAZIONE2_TABELLA) if form == "tabella" else (_IT_CITAZIONE2 if it else _EN_CITAZIONE2)
    parts += [(_IT_AUTONOMIA2 if it else _EN_AUTONOMIA2), cit, (_IT_ESCLUSIONI if it else _EN_ESCLUSIONI)]
    return "".join(parts)


def system_template_p5s2(form: str, lang: str) -> str:
    """System prompt template for ``p5s2`` (``form``, ``lang``) with unfilled placeholders."""
    it = lang == "it"
    task = _IT_COMPITO if it else _EN_COMPITO
    if form == "coppia":
        task = _IT_COMPITO_COPPIA if it else _EN_COMPITO_COPPIA
    body = (_IT_FORMA2 if it else _EN_FORMA2)[form]
    schema = (_IT_SCHEMA_COPPIA if it else _EN_SCHEMA_COPPIA) if form == "coppia" else (_IT_SCHEMA if it else _EN_SCHEMA)
    label = "Vincoli:\n" if it else "Constraints:\n"
    return (
        (_IT_APERTURA2 if it else _EN_APERTURA2)
        + task
        + "\n"
        + body
        + label
        + _constraints2(lang, form)
        + (_IT_CHIUSURA if it else _EN_CHIUSURA)
        + schema
    )
