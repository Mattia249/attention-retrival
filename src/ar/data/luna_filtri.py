# ruff: noqa: E501
"""Filtri e prompt ``p3l2`` per le domande di training generate con Luna (``scripts/genera_luna.py``).

``p3l2`` = prompt ``p3`` (``synth``) piu' le correzioni ai difetti trovati dall'audit cieco di Terra sul pilota
``pilota1`` (150 tenute: 27 gravi, 7 lievi; docs/02 non toccato). Tutto qui e' letterale e senza modello:

- filtri deterministici sulla coppia (domanda, citazione) e sulla riga di tabella: ``motivi_deterministici``;
- autocontrollo per domanda (campi ``chiave`` e ``ambito`` chiesti a Luna): ``motivi_autocontrollo``;
- le regole in piu' del prompt: ``istruzioni_p3l2``.

Le cause radice (pilota1, ``a0xxx`` = id dell'audit) e il filtro che le prende:

``edizione_non_nei_dati``      la domanda dice "edizione <mese anno>" e il mese-anno non e' nei dati del documento
                              (veniva dall'indizio ``rileva_ambito`` del prompt: una data qualunque del brano).
``introduce_un_elenco``       la citazione finisce con ":": la risposta e' nell'elenco che segue.
``elenco_puntato_breve``      una sola voce di elenco puntato, senza la frase che dice di cosa e' elenco.
``frammento_di_grafico``      etichette di assi e cifre, nessuna frase (il valore chiesto sta fuori dalla citazione).
``codice_non_nella_risposta`` un codice articolo/riga citato nella domanda non compare ne' nella citazione ne' nei
                              dati ne' nell'intestazione: la riga giusta e' un'altra (riga del prezzo sopra).
``organo_generico``           "il Comitato"/"the Committee" senza dire quale.
``domanda_tautologica``       la risposta (di testo, senza cifre nuove) ripete quasi tutta la domanda.
``rinvio_a_sezione``          "in quale paragrafo/sezione..." su una tabella di rinvio (indice travestito).
``intestazione_doppia``       intestazione con parole raddoppiate dal rendering ("IN IN THOUSANDS THOUSANDS").
``colonna_non_in_intestazione``  la domanda nomina una colonna ("colonna C22.19") che l'intestazione non ha.

Solo prompt (regola 8), non filtro: la citazione che parte a meta' frase ("in sede di budget...", "approva, con
...", "Infatti, il 98%..."), col soggetto o la soglia nella frase prima. Provata come regola letterale su pilota1
prendeva 5 difettose e 15 buone (precisione ~25%): Terra accetta questi inizi quando la domanda porta il soggetto.
Il controllo vero e' ``chiave``: se il valore che risponde non e' nella citazione, la domanda cade.

Non catturabili con una regola e quindi lasciati al controllo opzionale di Terra: edizione non indicabile nei
manuali senza anno nei dati (5/27 gravi), domanda che chiede lo scopo e la citazione dice l'uso, elenchi a piu'
voci con domanda al singolare, intestazioni di tabella confuse (righe a molte colonne).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from ar.data import synth

VERSIONE = "p3l2"

# ------------------------------------------------------------------------------------------ utilita'

_PAROLA = re.compile(r"[^\W\d_]+", re.UNICODE)
_STOP_CONTENUTO = frozenset(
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


def _contenuto(s: str) -> set[str]:
    """Parole di contenuto (>= 4 lettere, senza stopword) come radici di 5 lettere (prefisso)."""
    return {
        w[:5]
        for w in (x.lower() for x in _PAROLA.findall(_norm(s)))
        if len(w) >= 4 and w not in _STOP_CONTENUTO
    }


def _testo_dati(meta: dict | None) -> str:
    return " ".join(str((meta or {}).get(k) or "") for k in ("emittente", "titolo", "anno", "tipo"))


# --------------------------------------------------------------------------------------- edizione

_PRIMA_EDIZIONE = re.compile(r"(?:edizione|edition|ed\.)\s*(?:di|del|of|dell')?\s*$", re.I)
_DOPO_EDIZIONE = re.compile(r"^\s*(?:edition|edizione)\b", re.I)


def edizioni_nella_domanda(domanda: str) -> list[str]:
    """Le espressioni "mese anno" che la domanda presenta come edizione ("edizione marzo 2023", "March 2023 edition")."""
    out = []
    for m in synth._MESE_ANNO.finditer(domanda):  # noqa: SLF001
        prima = domanda[max(0, m.start() - 30) : m.start()]
        dopo = domanda[m.end() : m.end() + 20]
        if _PRIMA_EDIZIONE.search(prima) or _DOPO_EDIZIONE.match(dopo):
            out.append(m.group(0))
    return out


def edizione_non_nei_dati(domanda: str, meta: dict | None) -> list[str]:
    """Edizioni "mese anno" della domanda che non stanno nei dati (titolo, anno, emittente) del documento."""
    dati = _norm(_testo_dati(meta)).lower()
    return [e for e in edizioni_nella_domanda(domanda) if _norm(e).lower() not in dati]


# ---------------------------------------------------------------------- citazione che non regge da sola


def introduce_un_elenco(citazione: str) -> bool:
    return citazione.strip().rstrip("\"'»” ").endswith(":")


def elenco_puntato_breve(citazione: str) -> bool:
    """Una voce di elenco puntato di <= 6 parole e senza cifre: non dice di cosa e' l'elenco."""
    t = _norm(citazione).strip()
    return (
        bool(re.match(r"^[•●▪◦·\-–—*]\s*\S", t))
        and len(_PAROLA.findall(t)) <= 6
        and not re.search(r"\d", t)
    )


_NUMERO = re.compile(r"[\(\-−–+]?[€$£]?\d[\d.,]*%?\)?")


def frammento_di_grafico(citazione: str, tipo: str) -> bool:
    """Puntuale con >= 3 numeri e meno di 3 parole minuscole (>= 3 lettere): assi, legende e cifre, nessuna frase."""
    if tipo == "tabella":
        return False
    t = re.sub(r"-\s*\n\s*", "", _norm(citazione))  # sillabazione a capo
    minuscole = [w for w in _PAROLA.findall(t) if len(w) >= 3 and w.islower()]
    return len(_NUMERO.findall(t)) >= 3 and len(minuscole) < 3


# --------------------------------------------------------------------------------- codici e organi

_CODICE = re.compile(
    r"(?<![\w.-])(?=[\w.\-/]*\d)(?=[\w.\-/]*[A-Za-z])[A-Za-z0-9][\w.\-/]{2,}[A-Za-z0-9](?![\w-])"
)
_PERIODO_BREVE = re.compile(r"^(?:fy|h|q|1h|2h|9m|h1|h2|q1|q2|q3|q4)?'?\d{1,4}[a-z]?$", re.I)


def _compatta(s: str) -> str:
    return re.sub(r"[\s\-–./]", "", _norm(s).lower())


def codici_nella_domanda(domanda: str) -> list[str]:
    """Identificatori alfanumerici (codici articolo o di riga: ``KV01-2PICOAP``, ``C22.19``) della domanda."""
    out = []
    for m in _CODICE.finditer(_norm(domanda)):
        c = m.group(0).rstrip(".")
        if len(c) >= 4 and not _PERIODO_BREVE.match(c) and not re.fullmatch(r"[\d.,/\-]+", c):
            out.append(c)
    return out


_DOPO_REVISIONE = re.compile(
    r"(?:edizione|edition|revisione|revision|rev\.?|versione|version|release|ver\.?)\s*[:\-]?\s*$",
    re.I,
)


def codici_di_revisione(domanda: str) -> set[str]:
    """I codici scritti subito dopo "revisione", "edizione", "version"... ("revision R1119")."""
    d = _norm(domanda)
    return {
        c
        for m in _CODICE.finditer(d)
        if _DOPO_REVISIONE.search(d[max(0, m.start() - 15) : m.start()])
        for c in [m.group(0).rstrip(".")]
    }


def codici_non_nella_risposta(
    domanda: str,
    citazione: str,
    header_text: str | None,
    meta: dict | None,
    contesto: Iterable[str] = (),
    brano: str = "",
) -> list[str]:
    """Codici della domanda che mancano da citazione, intestazione, dati e titoli di sezione.

    La revisione o versione del documento ("revisione R1119") la cita giustamente chi non ha l'anno nei dati:
    non sta nella riga di risposta ma nelle testate, quindi per quei codici basta che compaia nel ``brano``."""
    pagliaio = _compatta(" ".join([citazione, header_text or "", _testo_dati(meta), *contesto]))
    larga = _compatta(brano) + pagliaio
    revisioni = codici_di_revisione(domanda)
    return [
        c
        for c in codici_nella_domanda(domanda)
        if _compatta(c) not in (larga if c in revisioni else pagliaio)
    ]


_ORGANO = re.compile(
    r"\b(?:il|lo|the|al|del|dal|nel|per il|per lo)\s+(comitato|committee)\b(?P<coda>[^?.,;:]{0,40})",
    re.I,
)
_COMITATO_QUALIFICATO = re.compile(
    r"controllo|rischi|nomine|remunerazione|retribuzione|audit|sostenibilit|esecutiv|strategic|"
    r"parti correlate|governance|risk|nomination|remuneration|compensation|sustainab|executive|"
    r"related|control|investment|investimenti|etic|ethic",
    re.I,
)


def organo_generico(domanda: str) -> bool:
    """ "il Comitato" / "the Committee" senza dire quale (nome del comitato, o maiuscola subito dopo)."""
    d = _norm(domanda)
    for m in _ORGANO.finditer(d):
        coda = m.group("coda")
        prima = d[max(0, m.start() - 40) : m.start()] + m.group(0)
        if _COMITATO_QUALIFICATO.search(coda) or _COMITATO_QUALIFICATO.search(prima[-60:]):
            continue
        parole = [
            w
            for w in re.findall(r"[^\s,;:?!()]+", coda)[:3]
            if w[:1].isupper() and w.lower() not in ("chair", "chairman", "chairwoman", "members")
        ]
        if parole:
            continue
        return True
    return False


def domanda_tautologica(domanda: str, citazione: str, tipo: str = "puntuale") -> bool:
    """Risposta di testo (breve, senza cifre nuove) le cui parole di contenuto sono quasi tutte gia' nella domanda.

    Le righe di tabella nominano per forza l'etichetta della riga nella domanda: non si guardano.
    """
    if tipo == "tabella":
        return False
    cifre_nuove = set(re.findall(r"\d+", citazione)) - set(re.findall(r"\d+", domanda))
    a = _contenuto(citazione)
    if cifre_nuove or not a or len(a) > 8:
        return False
    return len(a & _contenuto(domanda)) / len(a) >= 0.9


_RINVIO = re.compile(
    r"\b(?:quale|in quale|a quale|su quale|which|in which|what)\s+(?:paragrafo|sezione|capitolo|section|"
    r"chapter|paragraph)\b|\b(?:dove|where)\b[^?]{0,30}\b(?:trattat\w+|si trova|is (?:it )?(?:covered|discussed|"
    r"described))\b",
    re.I,
)


def rinvio_a_sezione(domanda: str) -> bool:
    return bool(_RINVIO.search(domanda))


# --------------------------------------------------------------------------------------- tabelle


def intestazione_doppia(header_text: str | None) -> bool:
    """>= 4 parole raddoppiate di fila ("IN IN THOUSANDS THOUSANDS OF OF"): glifi sovrapposti dal PDF."""
    if not header_text:
        return False
    parole = [w.lower() for w in re.findall(r"[^\W\d_]{2,}", _norm(header_text))]
    i = n = 0
    while i < len(parole) - 1:
        k = i
        while k + 1 < len(parole) and parole[k + 1] == parole[i]:
            k += 1
        if k - i == 1:
            n += 1
        i = k + 1
    return n >= 4


_COLONNA = re.compile(
    r"\b(?:colonna|column)\s+[«\"“']?([A-Za-z]{0,3}\d[\w.\-/]*)", re.I
)  # solo codici ("colonna C22.19")


def colonna_non_in_intestazione(domanda: str, header_text: str | None) -> bool:
    """La domanda nomina una colonna per codice e quel codice non e' nell'intestazione mostrata."""
    m = _COLONNA.search(_norm(domanda))
    if not m:
        return False
    return _compatta(m.group(1)) not in _compatta(header_text or "")


# ---------------------------------------------------------------------------------------- insiemi


def motivi_deterministici(
    domanda: str,
    citazione: str,
    *,
    tipo: str,
    header_text: str | None,
    meta: dict | None,
    contesto: Iterable[str] = (),
    brano: str = "",
) -> list[str]:
    """I filtri letterali in piu' di ``p3`` (nessun modello). Lista vuota se la domanda passa."""
    contesto = list(contesto)
    m: list[str] = []
    if edizione_non_nei_dati(domanda, meta):
        m.append("edizione_non_nei_dati")
    if introduce_un_elenco(citazione):
        m.append("introduce_un_elenco")
    if elenco_puntato_breve(citazione):
        m.append("elenco_puntato_breve")
    if frammento_di_grafico(citazione, tipo):
        m.append("frammento_di_grafico")
    if codici_non_nella_risposta(domanda, citazione, header_text, meta, contesto, brano):
        m.append("codice_non_nella_risposta")
    if organo_generico(domanda):
        m.append("organo_generico")
    if domanda_tautologica(domanda, citazione, tipo):
        m.append("domanda_tautologica")
    if rinvio_a_sezione(domanda):
        m.append("rinvio_a_sezione")
    if tipo == "tabella":
        if intestazione_doppia(header_text):
            m.append("intestazione_doppia")
        if colonna_non_in_intestazione(domanda, header_text):
            m.append("colonna_non_in_intestazione")
    return m


# ------------------------------------------------------------------------------ autocontrollo di Luna

_NESSUN_AMBITO = frozenset(
    {"", "-", "—", "n/a", "na", "nessuno", "nessuna", "none", "document", "documento"}
)


def campi_di_autocontrollo(obj: dict | None) -> list[dict]:
    """Per ogni coppia accettata da ``synth.coppie_dalla_risposta`` (stesso ordine): ``chiave`` e ``ambito``."""
    if not obj:
        return []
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
            ch = x.get("chiave") if "chiave" in x else x.get("key")
            am = x.get("ambito") if "ambito" in x else x.get("scope")
            out.append(
                {
                    "chiave": ch.strip() if isinstance(ch, str) else None,
                    "ambito": am.strip() if isinstance(am, str) else None,
                }
            )
    return out


def _parola_intera(chiave: str, testo: str) -> bool:
    """``chiave`` compare in ``testo`` come sequenza intera (con confini di parola): "3" non e' in "2023"."""
    k = re.sub(r"\s+", " ", _norm(chiave)).strip().lower()
    t = re.sub(r"\s+", " ", _norm(testo)).lower()
    return bool(k) and re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", t) is not None


def motivi_autocontrollo(
    domanda: str, citazione: str, campi: dict | None, header_text: str | None = None
) -> list[str]:
    """Controlli sui due campi chiesti a Luna.

    - ``chiave`` (il valore o il fatto che risponde, copiato dalla citazione) deve esserci e comparire alla
      lettera nella citazione (o nell'intestazione, per le righe di tabella), e non gia' per intero nella domanda;
    - ``ambito`` (comitato, segmento, societa', tabella di cui parla il fatto, col nome completo) deve esserci e
      le sue parole di contenuto devono comparire nella domanda (almeno meta', e il nome intero se breve).
    """
    if campi is None or campi.get("chiave") is None or campi.get("ambito") is None:
        return ["autocontrollo_mancante"]
    m = []
    chiave = _compatta(campi["chiave"])
    pagliaio = _compatta(citazione + " " + (header_text or ""))
    if not re.search(r"[^\W_]", campi["chiave"]):  # nessun carattere alfanumerico ("3" va bene)
        m.append("chiave_vuota")
    elif chiave not in pagliaio:
        m.append("chiave_non_nella_citazione")
    elif _parola_intera(campi["chiave"], domanda):
        m.append("chiave_nella_domanda")
    if _norm(campi["ambito"]).lower().strip(" .") not in _NESSUN_AMBITO:
        parole = _contenuto(campi["ambito"])
        if parole:
            presenti = len(parole & _contenuto(domanda)) / len(parole)
            if presenti < 0.5:
                m.append("ambito_non_nella_domanda")
    return m


# -------------------------------------------------------------------------------------------- prompt

_REGOLE_P3L2 = {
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


def istruzioni_p3l2(lingua: str, sistema_p3: str) -> str:
    """Il sistema ``p3`` con la regola 8 (solo JSON) sostituita dalle regole di ``p3l2``."""
    lg = lingua if lingua in _REGOLE_P3L2 else "en"
    taglio = sistema_p3.rfind("\n8. ")
    if taglio < 0:
        raise ValueError("il prompt p3 non ha piu' la regola 8: aggiorna luna_filtri")
    return sistema_p3[: taglio + 1] + _REGOLE_P3L2[lg].format(maxc=synth.MAX_CITAZIONE)


def ambito_senza_edizioni(ambito: Iterable[str]) -> list[str]:
    """Gli indizi di ``synth.rileva_ambito`` senza le edizioni "mese anno" prese dal testo del brano."""
    return [a for a in ambito if not a.startswith("edizione")]
