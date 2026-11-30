# ruff: noqa: E501
"""Testi e parametri del prompt ``p5s`` (fetta interna, ``docs/13-spec-fetta-interna.md``): forme di domanda.

Solo dati e testo, nessuna dipendenza da ``synth``/``synth_v2`` (che lo importa). ``p5s`` NON riusa le frasi di
``p4``/``p4t``: struttura a punti, parole diverse, stesse regole di fondo (citazione letterale, niente nome del
documento tranne in ``con_nome``, niente pagine o indici, domanda autonoma, al massimo 3 parole di fila copiate).
Nessun riferimento a benchmark esterni e nessuna traduzione (nessun ``domanda_alt``).

Forme: ``breve``, ``richiesta``, ``preambolo``, ``lunga``, ``tabella``, ``coppia``. Per ciascuna ``SPEC_FORME`` dice
tipo del record, intervallo di parole, se serve o e' vietato il '?', intervallo di lunghezza della citazione, e il
trattamento del nome del documento. I segnaposto del testo sono ``{n} {minc} {maxc} {pmin} {pmax}``.
"""

from __future__ import annotations

FORME = ("breve", "richiesta", "preambolo", "lunga", "tabella", "coppia")
QUOTE_DEFAULT = {"breve": 25, "richiesta": 15, "preambolo": 20, "lunga": 15, "tabella": 15, "coppia": 10}
SUFFISSO_FORMA = {"breve": "brv", "richiesta": "ric", "preambolo": "pre", "lunga": "lun", "tabella": "tbl", "coppia": "cop"}
FORMA_DA_SUFFISSO = {v: k for k, v in SUFFISSO_FORMA.items()}
VARIANTI = ("senza_nome", "con_nome")

# interrogativa: True = '?' richiesto; False = '?' vietato (in qualunque punto); None = indifferente (preambolo: la
# richiesta finale puo' essere una domanda o un'istruzione).
# nome: "vietato" = il nome del documento non deve comparire; "variante" = dipende dalla variante della coppia.
# apertura_ammessa: la forma puo' aprire con «Trova il passaggio che...» (il rimando "il passaggio" e' la forma stessa).
SPEC_FORME: dict[str, dict] = {
    "breve": {"tipo": "puntuale", "parole": (8, 35), "interrogativa": True, "citazione": (15, 400), "nome": "vietato", "apertura_ammessa": False, "liste_vietate": False},
    "richiesta": {"tipo": "puntuale", "parole": (8, 35), "interrogativa": False, "citazione": (15, 400), "nome": "vietato", "apertura_ammessa": True, "liste_vietate": True},
    "preambolo": {"tipo": "puntuale", "parole": (40, 90), "interrogativa": None, "citazione": (100, 400), "nome": "vietato", "apertura_ammessa": True, "liste_vietate": False},
    "lunga": {"tipo": "puntuale", "parole": (8, 35), "interrogativa": True, "citazione": (400, 900), "nome": "vietato", "apertura_ammessa": False, "liste_vietate": False},
    "tabella": {"tipo": "tabella", "parole": (8, 35), "interrogativa": True, "citazione": (15, 400), "nome": "vietato", "apertura_ammessa": False, "liste_vietate": False},
    "coppia": {"tipo": "puntuale", "parole": (8, 35), "interrogativa": True, "citazione": (15, 400), "nome": "variante", "apertura_ammessa": False, "liste_vietate": False},
}  # fmt: skip
TIPO_DI_FORMA = {f: s["tipo"] for f, s in SPEC_FORME.items()}

# ------------------------------------------------------------------------------------------------ italiano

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

# ------------------------------------------------------------------------------------------------ inglese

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


def _vincoli(lg: str, forma: str) -> str:
    it = lg == "it"
    if forma == "coppia":
        parti = [(_IT_LESSICO if it else _EN_LESSICO)]
    elif forma == "tabella":
        parti = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO_TABELLA if it else _EN_LESSICO_TABELLA)]
    else:
        parti = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO if it else _EN_LESSICO)]
    parti += [(_IT_AUTONOMIA if it else _EN_AUTONOMIA), (_IT_CITAZIONE if it else _EN_CITAZIONE), (_IT_ESCLUSIONI if it else _EN_ESCLUSIONI)]
    return "".join(parti)


def modello_sistema(forma: str, lg: str, versione: str = "p5s") -> str:
    """Il messaggio di sistema di ``forma`` in ``lg`` (``it`` o ``en``) con i segnaposto ancora da riempire.
    ``versione``: ``p5s`` (testi del pilota 1, invariati) o ``p5s2`` (corretto dopo il pilota 1, in fondo al file)."""
    if forma not in FORME:
        raise ValueError(f"forma sconosciuta: {forma!r} (ammesse {FORME})")
    if versione == "p5s2":
        return modello_sistema_p5s2(forma, lg)
    if versione != "p5s":
        raise ValueError(f"versione del prompt sconosciuta: {versione!r}")
    it = lg == "it"
    compito = _IT_COMPITO if it else _EN_COMPITO
    if forma == "coppia":
        compito = _IT_COMPITO_COPPIA if it else _EN_COMPITO_COPPIA
    corpo = (_IT_FORMA if it else _EN_FORMA)[forma]
    schema = (_IT_SCHEMA_COPPIA if it else _EN_SCHEMA_COPPIA) if forma == "coppia" else (_IT_SCHEMA if it else _EN_SCHEMA)
    etichetta = "Vincoli:\n" if it else "Constraints:\n"
    return (_IT_APERTURA if it else _EN_APERTURA) + compito + "\n" + corpo + etichetta + _vincoli(lg, forma) + (_IT_CHIUSURA if it else _EN_CHIUSURA) + schema


# ------------------------------------------------------------------------------------------------ versione p5s2
#
# ``p5s2`` = ``p5s`` corretto dopo il pilota 1 (docs/13 §4/§7, una sola correzione di prompt). I testi di ``p5s`` sopra NON
# cambiano (cache e hash riproducibili); qui sotto solo cio' che cambia, per forma:
#   * tutte: il BRANO e' un'estrazione automatica con righe possibilmente mescolate; la citazione e' un tratto di righe
#     CONSECUTIVE copiate tali e quali (mai riordinate, saltate o unite), altrimenti si sceglie altro o {"domande": []};
#     niente rimandi a «indicato / nominato / citato / menzionato / named / mentioned» senza dire di cosa si tratta;
#   * breve, richiesta, preambolo, coppia: la citazione e' prosa, non una riga di tabella o un elenco di cifre;
#   * preambolo: almeno 45 parole (di norma 55-75), contesto da solo di 30+ parole, contale (SPEC 40-90 invariata);
#   * tabella: l'intestazione di colonna arriva nel messaggio utente (non e' il nome del documento) e la riga va scelta
#     dalla tabella con quell'intestazione.

VERSIONI = ("p5s", "p5s2")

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


def _vincoli2(lg: str, forma: str) -> str:
    it = lg == "it"
    if forma == "coppia":
        parti = [(_IT_LESSICO if it else _EN_LESSICO)]
    elif forma == "tabella":
        parti = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO_TABELLA if it else _EN_LESSICO_TABELLA)]
    else:
        parti = [(_IT_PROVENIENZA if it else _EN_PROVENIENZA), (_IT_LESSICO if it else _EN_LESSICO)]
    cit = (_IT_CITAZIONE2_TABELLA if it else _EN_CITAZIONE2_TABELLA) if forma == "tabella" else (_IT_CITAZIONE2 if it else _EN_CITAZIONE2)
    parti += [(_IT_AUTONOMIA2 if it else _EN_AUTONOMIA2), cit, (_IT_ESCLUSIONI if it else _EN_ESCLUSIONI)]
    return "".join(parti)


def modello_sistema_p5s2(forma: str, lg: str) -> str:
    """Il messaggio di sistema di ``p5s2`` (``forma``, ``lg``) con i segnaposto ancora da riempire."""
    it = lg == "it"
    compito = _IT_COMPITO if it else _EN_COMPITO
    if forma == "coppia":
        compito = _IT_COMPITO_COPPIA if it else _EN_COMPITO_COPPIA
    corpo = (_IT_FORMA2 if it else _EN_FORMA2)[forma]
    schema = (_IT_SCHEMA_COPPIA if it else _EN_SCHEMA_COPPIA) if forma == "coppia" else (_IT_SCHEMA if it else _EN_SCHEMA)
    etichetta = "Vincoli:\n" if it else "Constraints:\n"
    return (
        (_IT_APERTURA2 if it else _EN_APERTURA2)
        + compito
        + "\n"
        + corpo
        + etichetta
        + _vincoli2(lg, forma)
        + (_IT_CHIUSURA if it else _EN_CHIUSURA)
        + schema
    )
