# ruff: noqa: E501
"""Domande di test "p4" con Luna: senza il nome del documento e a bassa sovrapposizione lessicale.

``synth`` (p2/p3) chiede di NOMINARE il documento e filtra le domande senza ambito; p4 fa l'opposto: la domanda non
nomina emittente, titolo o anno dell'edizione, si regge da sola e non copia piu' di 3 parole di fila dalla citazione.
Tre tipi:

- ``puntuale``: un passaggio, una risposta;
- ``tabella``: una riga di tabella, identificata dalla sua etichetta (con la colonna o l'anno);
- ``multihop2``: due passaggi dello STESSO documento (finestre distanti, con termini rari in comune): la domanda
  richiede entrambi.

Niente LLM qui: prompt, lettura del JSON, verifica letterale delle citazioni (``synth.trova_citazione``) e filtri sono
codice. Si riusano le finestre, il contesto di sezione, l'intestazione di tabella e i filtri di ``synth`` dove valgono,
e la sovrapposizione lessicale di ``riparazione``.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable

from ar.data import p5s_prompt as P5
from ar.data import riparazione as R
from ar.data import synth

PROMPT = "p4"  # dev e test: testo dei messaggi e chiavi di cache invariati
PROMPT_TRAIN = "p4t"  # training: stessi vincoli di p4, parole, ordine e forme diversi (vedi sotto)
PROMPT_SLICE = "p5s"  # fetta interna (docs/13): forme di domanda, testi in ``p5s_prompt``; p4 e p4t non cambiano
PROMPT_SLICE2 = "p5s2"  # p5s corretto dopo il pilota 1 (una sola correzione di prompt, docs/13 §4/§7); p5s resta invariato
PROMPT_FETTA = (PROMPT_SLICE, PROMPT_SLICE2)  # i prompt della fetta interna: vogliono una forma
PROMPT_AMMESSI = (PROMPT, PROMPT_TRAIN, PROMPT_SLICE, PROMPT_SLICE2)
PROMPT_SENZA_FORME = (PROMPT, PROMPT_TRAIN)  # i prompt per tipo (puntuale, tabella, multihop2)
FORME = P5.FORME
SPEC_FORME = P5.SPEC_FORME
TIPO_DI_FORMA = P5.TIPO_DI_FORMA
VARIANTI = P5.VARIANTI
TIPI = ("puntuale", "tabella", "multihop2")
HOPS = {"puntuale": 1, "tabella": 1, "multihop2": 2}
SUFFISSO = {"puntuale": "pun", "tabella": "tab", "multihop2": "mh"}
TIPO_DA_SUFFISSO = {v: k for k, v in SUFFISSO.items()}
ALTRA_LINGUA = {"it": "en", "en": "it"}
LINGUE = ("it", "en")
PAROLE_DOMANDA = (8, 35)  # regola 4: una frase di 8-35 parole
COPIA_MASSIMA = 3  # regola 2: parole consecutive della citazione ammesse nella domanda
TOKEN_PASSAGGIO = (
    1000  # finestra di un passaggio multihop: ~3.000 caratteri (CARATTERI_PER_TOKEN = 3)
)
DISTANZA_MULTIHOP = 3000  # caratteri fra la fine del passaggio A e l'inizio del passaggio B
TERMINI_RARI_MAX = 3  # un termine e' raro se compare in al piu' 3 finestre del documento
TERMINI_CONDIVISI_MIN = 2  # termini rari in comune richiesti a una coppia multihop
TERMINI_ALFABETICI_MIN = (
    2  # di cui almeno due alfabetici: due tabelle con numeri in comune non sono un legame
)

# ----------------------------------------------------------------------------------------- prompt

_REGOLE_IT = (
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
_REGOLE_EN = (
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
    + _REGOLE_IT
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_PUNTUALE_EN = (
    "You write retrieval test questions for a document search system. You receive a passage from ONE document that "
    "belongs to a document base, plus a few facts about the document. Write exactly {n} different question(s) that "
    "can be answered ONLY from this passage, plus the literal quote from the passage that contains the complete "
    "answer. Rules: "
    + _REGOLE_EN
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TABELLA_IT = (
    "Scrivi domande di test per un sistema di ricerca documentale. Ricevi un brano di UN documento che fa parte di "
    "una base documentale. Il brano contiene righe di una TABELLA, una riga per linea (l'etichetta della riga "
    "seguita dai valori). Scrivi esattamente {n} domanda/e diversa/e a cui si può rispondere SOLO con una di queste "
    "righe di tabella, più la citazione letterale della riga. "
    "Regole: "
    + _REGOLE_IT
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
    + _REGOLE_EN
    + "The question identifies the row by its LABEL and states "
    "the column, year or period you need: they are the content, not the source. The quote is the whole table row and "
    'contains its label. Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

# legame fra i due passaggi (multihop): una domanda unica e collegata, o lista vuota. La versione inglese e' quella
# data; l'italiana la traduce. Le frasi sono numerate come le altre regole del prompt.
_LEGAME_MULTIHOP_EN = (
    "(8) The question must be ONE coherent question that a real person would ask, not two questions joined by 'and'. "
    "(9) The two facts must be LINKED: the fact in one passage gives the entity, quantity, condition or scope needed to "
    "find or interpret the fact in the other (e.g. find the entity in A, then ask for its attribute in B; compare the "
    "same quantity in two places; apply a threshold from A to a figure in B). "
    "(10) Do NOT invent arithmetic or comparisons that the passages do not support. "
    "(11) If no natural linked question exists for the two passages, return an empty list {\"domande\": []}. "
)
_LEGAME_MULTIHOP_IT = (
    "(8) La domanda deve essere UNA sola domanda coerente che una persona reale farebbe, non due domande unite da "
    "'e'. "
    "(9) I due fatti devono essere COLLEGATI: il fatto in un passaggio fornisce l'entità, la quantità, la condizione o "
    "l'ambito necessari per trovare o interpretare il fatto nell'altro (es. trova l'entità in A, poi chiedi il suo "
    "attributo in B; confronta la stessa grandezza in due punti; applica una soglia da A a una cifra in B). "
    "(10) NON inventare calcoli o confronti che i passaggi non supportano. "
    "(11) Se per i due passaggi non esiste una domanda naturale e collegata, restituisci una lista vuota "
    "{\"domande\": []}. "
)

_MULTIHOP_IT = (
    "Scrivi domande di test per un sistema di ricerca documentale. Ricevi DUE passaggi, A e B, presi da UN documento "
    "di una base documentale, ciascuno con la sua pagina. Scrivi fino a {n} domanda/e che RICHIEDONO ENTRAMBI i "
    "passaggi: la risposta ha bisogno di un fatto da A e di un fatto da B (confrontare, combinare, calcolare da "
    "entrambi, oppure usare l'entità trovata in A per cercarne l'attributo in B). Una domanda a cui si risponde con A "
    "da sola o con B da sola è NON VALIDA. Dai anche la citazione letterale da A e quella da B che contengono i fatti "
    "usati. "
    "Regole: "
    + _REGOLE_IT.replace(
        "niente 'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento'.",
        "niente 'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento', 'passaggio A', "
        "'passaggio B'.",
    ).replace(
        "(5) La citazione va copiata esattamente, carattere per carattere, dal brano, lunga tra {minc} e {maxc} "
        "caratteri, e deve contenere la risposta intera. ",
        "(5) Ogni citazione va copiata esattamente, carattere per carattere, dal proprio passaggio, lunga tra {minc} e "
        "{maxc} caratteri; insieme devono contenere tutti i fatti che servono alla risposta. ",
    )
    + _LEGAME_MULTIHOP_IT
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_MULTIHOP_EN = (
    "You write retrieval test questions for a document search system. You receive two passages, A and B, taken from "
    "ONE document that belongs to a document base, each with its page. Write up to {n} question(s) that REQUIRE BOTH "
    "passages: the answer needs a fact from A and a fact from B (compare, combine, compute from both, or use the "
    "entity found in A to look up its attribute in B). A question answerable from A alone or from B alone is INVALID. "
    "Also give the literal quote from A and the literal quote from B that contain the facts used. Rules: "
    + _REGOLE_EN.replace(
        "'this document'. ",
        "'this document', 'passage A', 'passage B'. ",
    ).replace(
        "(5) The quote must be copied exactly, character for character, from the passage, between {minc} and {maxc} "
        "characters, and contain the whole answer. ",
        "(5) Each quote must be copied exactly, character for character, from its own passage, between {minc} and "
        "{maxc} characters; together the two quotes must contain all the facts the answer needs. ",
    )
    + _LEGAME_MULTIHOP_EN
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_MODELLI = {
    "puntuale": {"it": _PUNTUALE_IT, "en": _PUNTUALE_EN},
    "tabella": {"it": _TABELLA_IT, "en": _TABELLA_EN},
    "multihop2": {"it": _MULTIHOP_IT, "en": _MULTIHOP_EN},
}

# ------------------------------------------------- p4t (training): stessi vincoli di p4, altre parole e forme
#
# Stesso contratto di p4: regole 1-7, legame 8-11, schema JSON, segnaposto {n} {minc} {maxc} {altra_lingua}. Cambia solo
# il messaggio di sistema; il messaggio utente e' identico. Le domande indirette o di richiesta restano UNA frase che
# termina con '?': il filtro ``non_interrogativa`` scarterebbe le altre. Le regole multihop ('passaggio A/B' vietati)
# sono scritte per esteso, senza sostituzioni di testo.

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
_REGOLE_IT_T = _T_IT_R12 + _T_IT_R3 + _T_IT_R4 + _T_IT_R5 + _T_IT_R67
_REGOLE_IT_T_MH = _T_IT_R12 + _T_IT_R3_MH + _T_IT_R4 + _T_IT_R5_MH + _T_IT_R67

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
_REGOLE_EN_T = _T_EN_R12 + _T_EN_R3 + _T_EN_R4 + _T_EN_R5 + _T_EN_R67
_REGOLE_EN_T_MH = _T_EN_R12 + _T_EN_R3_MH + _T_EN_R4 + _T_EN_R5_MH + _T_EN_R67

_PUNTUALE_IT_T = (
    "Crea domande di test per un motore di ricerca su documenti. Ti arriva un brano di UN documento di una base "
    "documentale, insieme ad alcuni dati sul documento. Componi esattamente {n} domanda/e distinta/e, ciascuna con una "
    "risposta che si trova SOLO in questo brano, e per ognuna la citazione letterale del brano che contiene la risposta "
    "per intero. Regole: "
    + _REGOLE_IT_T
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_PUNTUALE_EN_T = (
    "You build test queries for a document search engine. You are given a passage from ONE document of a document base, "
    "together with some facts about that document. Compose exactly {n} distinct question(s), each with an answer found "
    "ONLY in this passage, and for each one the literal quote from the passage that holds the whole answer. Rules: "
    + _REGOLE_EN_T
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_TABELLA_IT_T = (
    "Crea domande di test per un motore di ricerca su documenti. Ti arriva un brano di UN documento di una base "
    "documentale. Il brano riporta righe di una TABELLA, una per riga (l'etichetta seguita dai valori). Componi "
    "esattamente {n} domanda/e distinta/e, ciascuna con una risposta che si trova SOLO in una di queste righe, e per "
    "ognuna la citazione letterale della riga. Regole: "
    + _REGOLE_IT_T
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
    + _REGOLE_EN_T
    + "Each question locates the row through its LABEL and states the column, year or period it wants: those are what is "
    "asked, not where it is read from. The quote coincides with the full row, label included. "
    'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

# legame fra i due passaggi (p4t): stessi vincoli 8-11 di p4
_LEGAME_MULTIHOP_IT_T = (
    "(8) Una sola domanda, sensata e unitaria, come la farebbe una persona vera: niente due quesiti legati da 'e'. "
    "(9) I due fatti devono essere LEGATI tra loro: quel che un passaggio offre (entità, valore, condizione o perimetro) "
    "serve a localizzare o a leggere qualcosa nell'altro (ad esempio: parti da un soggetto nominato in A e chiedi un tratto "
    "che B gli attribuisce; affianca una misura a se stessa in due punti diversi; applica il limite fissato in A a un "
    "importo presente in B). "
    "(10) Vietati i conteggi e i confronti che i passaggi non sostengono. "
    '(11) Quando dai due passaggi non nasce alcuna domanda naturale che li leghi entrambi, rispondi con una lista vuota {"domande": []}. '
)
_LEGAME_MULTIHOP_EN_T = (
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
    + _REGOLE_IT_T_MH
    + _LEGAME_MULTIHOP_IT_T
    + 'Rispondi SOLO con JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <la stessa domanda tradotta in {altra_lingua}>}]}.'
)
_MULTIHOP_EN_T = (
    "You build test queries for a document search engine. You are given two passages, A and B, taken from ONE document of "
    "a document base, each with its page. Compose up to {n} question(s) that NEED BOTH passages: the answer requires a "
    "fact from A and a fact from B (to compare them, combine them, derive a result from both, or start from the entity "
    "found in A to read one of its attributes in B). A question answered by A alone or by B alone is INVALID. Also give "
    "the literal quote from A and the literal quote from B that hold the facts used. Rules: "
    + _REGOLE_EN_T_MH
    + _LEGAME_MULTIHOP_EN_T
    + 'Output ONLY JSON: {"domande": [{"domanda": ..., "citazione_a": ..., "citazione_b": ..., '
    '"domanda_alt": <the same question translated into {altra_lingua}>}]}.'
)

_MODELLI_T = {
    "puntuale": {"it": _PUNTUALE_IT_T, "en": _PUNTUALE_EN_T},
    "tabella": {"it": _TABELLA_IT_T, "en": _TABELLA_EN_T},
    "multihop2": {"it": _MULTIHOP_IT_T, "en": _MULTIHOP_EN_T},
}
_MODELLI_PER_PROMPT = {PROMPT: _MODELLI, PROMPT_TRAIN: _MODELLI_T}


def _verifica_prompt(prompt: str) -> None:
    if prompt not in PROMPT_AMMESSI:
        raise ValueError(f"prompt sconosciuto: {prompt!r} (ammessi {PROMPT_AMMESSI})")


def _verifica_forma(prompt: str, forma: str | None, tipo: str | None = None) -> None:
    """``p5s`` e ``p5s2`` vogliono una forma, gli altri prompt non la ammettono; il tipo e' quello della forma."""
    if prompt in PROMPT_FETTA:
        if forma not in FORME:
            raise ValueError(f"il prompt {prompt} vuole una forma di {FORME}, non {forma!r}")
        if tipo is not None and tipo != TIPO_DI_FORMA[forma]:
            raise ValueError(f"la forma {forma!r} ha tipo {TIPO_DI_FORMA[forma]!r}, non {tipo!r}")
    elif forma is not None:
        raise ValueError(f"la forma {forma!r} esiste solo con i prompt {PROMPT_FETTA}, non con {prompt!r}")


def _riempi(modello: str, **valori: object) -> str:
    """Sostituisce i segnaposto ``{nome}``; niente ``str.format`` perche' il JSON del prompt ha le sue graffe."""
    out = modello
    for k, v in valori.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def messaggi_p4(
    tipo: str,
    lingua: str,
    n: int,
    *,
    tipo_documento: str,
    passaggi: list[tuple[str, str]],
    contesto: Iterable[str] = (),
    prompt: str = PROMPT,
    forma: str | None = None,
    meta: dict | None = None,
    intestazione: str | None = None,
) -> list[dict]:
    """Messaggi per Luna. ``passaggi``: (etichetta, testo); una voce per puntuale/tabella, due per multihop2.

    Il user message porta tipo e lingua del documento, il contesto di sezione (solo contesto) e i passaggi. NON porta
    emittente, titolo o anno: il nome del documento non deve entrare nella domanda. ``prompt``: ``p4`` (default, dev e
    test) o ``p4t`` (training); cambia solo il messaggio di sistema.

    ``p5s`` (fetta interna) vuole ``forma`` (``FORME``) e solo in quel caso: il tipo e' quello della forma. Solo per
    la forma ``coppia`` il messaggio utente porta anche emittente e titolo (``meta``), perche' la variante
    ``con_nome`` li deve nominare. Con ``forma=None`` (p4, p4t) niente cambia.

    ``p5s2`` (testi corretti in ``p5s_prompt``): la forma ``tabella`` vuole ``intestazione`` (l'intestazione di colonna
    della tabella, ricostruita dal codice) e la porta nel messaggio utente come contenuto, non come nome del documento;
    ``p5s`` la ignora (messaggi identici al pilota 1).
    """
    if tipo not in TIPI:
        raise ValueError(f"tipo sconosciuto: {tipo!r} (ammessi {TIPI})")
    _verifica_prompt(prompt)
    _verifica_forma(prompt, forma, tipo)
    lg = lingua if lingua in LINGUE else "en"
    if forma is not None:
        spec = SPEC_FORME[forma]
        sistema = _riempi(
            P5.modello_sistema(forma, lg, prompt),
            n=n,
            minc=spec["citazione"][0],
            maxc=spec["citazione"][1],
            pmin=spec["parole"][0],
            pmax=spec["parole"][1],
        )
    else:
        altra = "inglese" if lg == "it" else "Italian"
        sistema = _riempi(
            _MODELLI_PER_PROMPT[prompt][tipo][lg],
            n=n,
            minc=synth.MIN_CITAZIONE,
            maxc=synth.MAX_CITAZIONE,
            altra_lingua=altra,
        )
    testata = [f"Tipo / type: {tipo_documento}", f"Lingua / language: {lg}"]
    if forma == "coppia":
        m = meta or {}
        emittente = str(m.get("emittente") or "").strip()
        titolo = str(m.get("titolo") or "").strip()
        if not (emittente or titolo):
            raise ValueError("la forma coppia vuole l'emittente o il titolo del documento (meta)")
        if emittente:
            testata.append(f"Emittente / issuer: {emittente}")
        if titolo:
            testata.append(f"Documento / document: {titolo}")
    if prompt == PROMPT_SLICE2 and forma == "tabella" and not (intestazione or "").strip():
        raise ValueError("la forma tabella di p5s2 vuole l'intestazione di colonna (intestazione)")
    ctx = [c for c in contesto if c]
    if ctx:
        testata.append(
            "Sezione e intestazioni di pagina / section and running headers (solo contesto: le citazioni vanno "
            "prese dai passaggi / context only, quotes come from the passages): " + " | ".join(ctx)
        )
    corpo = "\n".join(testata) + "\n"
    if tipo == "multihop2":
        if len(passaggi) != 2:
            raise ValueError("multihop2 vuole esattamente due passaggi")
        for etichetta, testo in passaggi:
            corpo += f"\n--- {etichetta} ---\n{testo}\n--- END / FINE ---\n"
    else:
        if len(passaggi) != 1:
            raise ValueError(f"{tipo} vuole esattamente un passaggio")
        if prompt == PROMPT_SLICE2 and forma == "tabella":
            corpo += (
                "\n--- INTESTAZIONE DI COLONNA DELLA TABELLA / TABLE COLUMN HEADER (contenuto, non il nome del "
                f"documento) ---\n{intestazione.strip()}\n--- FINE INTESTAZIONE / END HEADER ---\n"
            )
        corpo += f"\n--- BRANO / PASSAGE ---\n{passaggi[0][1]}\n--- FINE / END ---"
    return [{"role": "system", "content": sistema}, {"role": "user", "content": corpo}]


def prompt_p4(
    tipo: str,
    lingua: str,
    n: int,
    *,
    tipo_documento: str,
    passaggi: list[tuple[str, str]],
    contesto: Iterable[str] = (),
    prompt: str = PROMPT,
    forma: str | None = None,
    meta: dict | None = None,
    intestazione: str | None = None,
) -> str:
    """Il prompt come un solo testo (sistema e utente): la cache lo chiave per intero."""
    msg = messaggi_p4(
        tipo,
        lingua,
        n,
        tipo_documento=tipo_documento,
        passaggi=passaggi,
        contesto=contesto,
        prompt=prompt,
        forma=forma,
        meta=meta,
        intestazione=intestazione,
    )
    return "\n\n".join(m["content"] for m in msg)


# ------------------------------------------------------------------------------------- risposta

_NOMI_CAMPI = {
    "domanda": ("domanda", "question"),
    "alt": ("domanda_alt", "question_alt"),
    "citazione": ("citazione", "quote", "risposta", "answer"),
    "citazione_a": ("citazione_a", "quote_a"),
    "citazione_b": ("citazione_b", "quote_b"),
    "senza_nome": ("senza_nome", "without_name"),
    "con_nome": ("con_nome", "with_name"),
}


def _primo(d: dict, chiavi: tuple[str, ...]) -> str | None:
    for k in chiavi:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def coppie_p4(obj: dict | None, tipo: str) -> list[dict]:
    """Le domande del JSON: ``{"domanda", "domanda_alt", "citazioni"}`` (una citazione, o due per multihop2).

    Accetta i nomi italiani e inglesi dei campi. Una domanda senza il campo richiesto non entra nell'elenco.
    """
    if not obj:
        return []
    elenco = obj.get("domande") or obj.get("questions") or []
    if not isinstance(elenco, list):
        return []
    out = []
    for x in elenco:
        if not isinstance(x, dict):
            continue
        q = _primo(x, _NOMI_CAMPI["domanda"])
        alt = _primo(x, _NOMI_CAMPI["alt"])
        if tipo == "multihop2":
            a = _primo(x, _NOMI_CAMPI["citazione_a"])
            b = _primo(x, _NOMI_CAMPI["citazione_b"])
            if q and a and b:
                out.append({"domanda": q, "domanda_alt": alt, "citazioni": [a, b]})
        else:
            c = _primo(x, _NOMI_CAMPI["citazione"])
            if q and c:
                out.append({"domanda": q, "domanda_alt": alt, "citazioni": [c]})
    return out


def coppie_p5s(obj: dict | None, forma: str) -> list[dict]:
    """Le domande del JSON di ``p5s``, senza ``domanda_alt`` (nessuna traduzione).

    Forme a una domanda: ``{"domanda", "domanda_alt": None, "citazioni": [c]}``. ``coppia``: ``{"domande":
    {"senza_nome", "con_nome"}, "domanda_alt": None, "citazioni": [c]}``; una voce senza una delle due domande o
    senza citazione non entra. Un eventuale ``domanda_alt`` del modello si ignora.
    """
    if forma not in FORME:
        raise ValueError(f"forma sconosciuta: {forma!r}")
    if not obj:
        return []
    elenco = obj.get("domande") or obj.get("questions") or []
    if not isinstance(elenco, list):
        return []
    out = []
    for x in elenco:
        if not isinstance(x, dict):
            continue
        c = _primo(x, _NOMI_CAMPI["citazione"])
        if forma == "coppia":
            sn = _primo(x, _NOMI_CAMPI["senza_nome"])
            cn = _primo(x, _NOMI_CAMPI["con_nome"])
            if c and sn and cn:
                out.append({"domande": {"senza_nome": sn, "con_nome": cn}, "domanda_alt": None, "citazioni": [c]})
        else:
            q = _primo(x, _NOMI_CAMPI["domanda"])
            if q and c:
                out.append({"domanda": q, "domanda_alt": None, "citazioni": [c]})
    return out


def valida_uscita_p5s(output: str, forma: str | None = None) -> bool:
    """L'uscita di ``p5s`` e' un JSON interpretabile (lista vuota compresa). Senza ``forma`` accetta lo schema di una
    qualunque forma (per la guardia sul 429, che non conosce la forma del compito)."""
    obj = synth.estrai_json(output)
    if lista_vuota(obj):
        return True
    forme = FORME if forma is None else (forma,)
    return any(coppie_p5s(obj, f) for f in forme)


def lista_vuota(obj: dict | None) -> bool:
    """Il JSON dichiara la lista di domande e la lascia vuota: "nessuna domanda regge" (multihop: nessun legame
    naturale fra A e B), non e' un errore. Un JSON senza la chiave o con la chiave non-lista resta invalido."""
    if not isinstance(obj, dict):
        return False
    for chiave in ("domande", "questions"):
        if chiave in obj:
            return isinstance(obj[chiave], list) and not obj[chiave]
    return False


def valida_uscita(output: str, tipo: str | None = None) -> bool:
    """L'uscita e' un JSON di domande interpretabile (lista vuota compresa). Senza ``tipo`` accetta uno dei due
    schemi (singolo o doppio)."""
    obj = synth.estrai_json(output)
    if lista_vuota(obj):
        return True
    if tipo is not None:
        return bool(coppie_p4(obj, tipo))
    return bool(coppie_p4(obj, "puntuale") or coppie_p4(obj, "multihop2"))


def tipo_da_id(tid: str) -> str:
    """Tipo del compito dal suffisso dell'id (``<doc>-<s>-<e>-pun_G``, ``-tab_G``, ``-<...>-mh_G``; per ``p5s``
    ``-brv_G``, ``-ric_G``... il tipo della forma)."""
    suffisso = tid.split("_")[0].rsplit("-", 1)[-1]
    if suffisso in TIPO_DA_SUFFISSO:
        return TIPO_DA_SUFFISSO[suffisso]
    return TIPO_DI_FORMA[P5.FORMA_DA_SUFFISSO[suffisso]]


def forma_da_id(tid: str) -> str | None:
    """Forma ``p5s`` del compito dal suffisso dell'id; ``None`` per gli id di p4 e p4t."""
    return P5.FORMA_DA_SUFFISSO.get(tid.split("_")[0].rsplit("-", 1)[-1])


# ------------------------------------------------------------------------------------- testo


def _forma(s: str) -> str:
    """Minuscolo, senza accenti e con l'apostrofo unificato: per confrontare nomi e parole."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _parole(s: str) -> list[str]:
    return re.findall(r"\w+", _forma(s))


def _sottosequenza(testo: list[str], seq: list[str]) -> bool:
    if not seq or len(seq) > len(testo):
        return False
    return any(testo[i : i + len(seq)] == seq for i in range(len(testo) - len(seq) + 1))


def chiave_domanda(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


_STOP_NOMI = frozenset(
    _forma(w)
    for w in (
        *synth._STOP["it"],  # noqa: SLF001 (stessa famiglia di moduli)
        *synth._STOP["en"],  # noqa: SLF001
        "della", "delle", "degli", "dello", "nella", "nelle", "negli", "nello", "questo", "questa", "questi",
        "queste", "anche", "dopo", "prima", "sono", "essere", "hanno", "tutti", "tutte", "other", "about",
        "into", "over", "under", "also", "been", "have", "were", "will", "such", "each", "more", "than", "when",
        "where", "their", "there", "these", "those", "which", "inoltre", "pertanto", "tuttavia", "quindi",
        "infine", "quando", "dove", "come", "sempre", "ogni", "alcune", "alcuni", "nostro", "nostra", "loro",
    )
)  # fmt: skip

# forme societarie: si tolgono dal nome dell'emittente prima di confrontarlo
_FORME_SOCIETARIE = frozenset(
    _forma(w)
    for w in (
        "spa", "srl", "sas", "snc", "ltd", "limited", "plc", "inc", "incorporated", "llc", "corp", "corporation",
        "gmbh", "ag", "nv", "bv", "sa", "s", "p", "a", "societa", "azioni", "responsabilita", "limitata", "company",
        "co", "group", "gruppo", "holding", "banca", "bank", "sgr", "scpa",
    )
)  # fmt: skip

# parole da titolo che descrivono il tipo di documento o il settore: non identificano il documento da sole
_GENERICHE_TITOLO = frozenset(
    _forma(w)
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


def _contenuto_titolo(t: str) -> bool:
    return (
        len(t) >= 4
        and not t.isdigit()
        and t not in _STOP_NOMI
        and t not in _GENERICHE_TITOLO
        and t not in _FORME_SOCIETARIE
    )


def _codice(t: str) -> bool:
    """Codice di prodotto o modello: lettere e cifre insieme (``TPS212x``, ``A320neo``)."""
    return len(t) >= 4 and bool(re.search(r"\d", t)) and bool(re.search(r"[^\W\d_]", t))


def nome_documento(domanda: str, meta: dict | None, brano: str = "") -> list[str]:
    """Parole o sintagmi di emittente e titolo che la domanda nomina (lista vuota se nessuno).

    - emittente: il nome senza forme societarie, come sintagma e come singole parole di almeno 4 lettere;
    - titolo: i codici di prodotto (lettere e cifre) e i sintagmi di due parole di contenuto; le parole generiche
      ("report", "relazione", "sustainability") e il solo anno non bastano, perche' la domanda puo' nominare
      concetti e colonne-anno che il brano mostra;
    - anni dell'emittente o del titolo: vietati nella domanda, salvo che il brano stesso li contenga.
    """
    meta = meta or {}
    qt = _parole(domanda)
    trovati: list[str] = []
    nucleo = [
        t
        for t in _parole(str(meta.get("emittente") or ""))
        if t not in _FORME_SOCIETARIE and t not in _STOP_NOMI
    ]
    if nucleo and _sottosequenza(qt, nucleo):
        trovati.append(" ".join(nucleo))
    trovati += [t for t in nucleo if len(t) >= 4 and not t.isdigit() and t in qt]
    titolo = _parole(str(meta.get("titolo") or ""))
    trovati += [t for t in titolo if _codice(t) and t in qt]
    trovati += [
        f"{a} {b}"
        for a, b in zip(titolo, titolo[1:], strict=False)
        if _contenuto_titolo(a) and _contenuto_titolo(b) and _sottosequenza(qt, [a, b])
    ]
    anni = {
        t
        for t in [*_parole(str(meta.get("anno") or "")), *titolo]
        if re.fullmatch(r"(?:19|20)\d{2}", t)
    }
    presenti = set(_parole(brano))
    trovati += [t for t in qt if t in anni and t not in presenti]
    return list(dict.fromkeys(trovati))


# --- dipendenza dal passaggio (regola 3): oltre a ``synth.rimando_al_passaggio``

_RIMANDO_P4 = re.compile(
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


def rimando_p4(domanda: str) -> bool:
    return synth.rimando_al_passaggio(domanda) or bool(_RIMANDO_P4.search(domanda))


_PAGINA_INGLESE = re.compile(r"\b(?:in|from|at) which (?:page|pagina)\b", re.IGNORECASE)


def domanda_di_indice(domanda: str) -> bool:
    """Domanda su pagine, sommario o indice (regola 6). Riusa la regola di ``synth`` e aggiunge l'inglese."""
    return synth.domanda_di_indice(domanda) or bool(_PAGINA_INGLESE.search(domanda))


# --- copia dalla citazione (regola 2): tabelle con etichetta e numeri esclusi


def _maschera_tabella(citazione: str) -> list[str]:
    """Token della riga di tabella: etichetta (prima del primo numero) e numeri diventano sentinelle.

    Una sentinella non compare mai nella domanda, quindi una sequenza che la contiene non conta come copia. Non
    si cancellano i token: cancellarli creerebbe vicinanze false.
    """
    out: list[str] = []
    etichetta = True
    for i, t in enumerate(_parole(citazione)):
        if re.search(r"\d", t):
            etichetta = False
            out.append(f"\x00{i}")
        elif etichetta:
            out.append(f"\x00{i}")
        else:
            out.append(t)
    return out


def _run_massimo(domanda: list[str], citazione: list[str]) -> int:
    """Più lunga sequenza di token consecutivi della citazione che compare nella domanda."""
    migliore = 0
    for i in range(len(citazione)):
        for k in range(migliore + 1, len(citazione) - i + 1):
            if _sottosequenza(domanda, citazione[i : i + k]):
                migliore = k
            else:
                break
    return migliore


def copia_oltre_soglia(domanda: str, citazione: str, tipo: str) -> bool:
    qt = _parole(domanda)
    ct = _maschera_tabella(citazione) if tipo == "tabella" else _parole(citazione)
    return _run_massimo(qt, ct) > COPIA_MASSIMA


def sovrapposizione_p4(domanda: str, citazioni: list[str]) -> float:
    """Frazione delle parole di contenuto della domanda presenti nelle citazioni (per le statistiche)."""
    return round(R.sovrapposizione_lessicale(domanda, " ".join(citazioni)), 4)


def _si_sovrappongono(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# ----------------------------------------------------------------------- p5s: filtri per forma

# Apertura ammessa nelle forme ``richiesta`` e ``preambolo`` («Trova il passaggio che...», «Find the passage that...»):
# "il passaggio" e "the passage" sono la forma stessa, non un rimando a un brano dato. Se ne toglie UNA sola prima dei
# controlli di rimando; «questo passaggio», «sopra» e simili restano vietati.
_APERTURA_RICHIESTA = re.compile(
    r"(?:\bl['’]|\b(?:il|lo|la|un|uno|una|quel|quello|quella)\s+)"
    r"(?:passaggio|brano|tratto|punto|paragrafo|parte|sezione|clausola|disposizione|testo)\s+"
    r"(?:che|in cui|dove|nel quale|nella quale|relativ[oa] a|su cui)\b"
    r"|\b(?:the|a|that)\s+(?:passage|part|section|paragraph|clause|provision|excerpt|text|portion|spot|point)\s+"
    r"(?:that|which|where|in which|stating|describing|explaining|saying|about|on|covering)\b",
    re.IGNORECASE,
)
# Liste, categorie e risposte multiple (solo ``richiesta``): scelta conservativa, scarta anche usi innocui di
# «ogni»/«all»; il costo e' una resa un po' piu' bassa, il vantaggio un primo span sempre unico.
_LISTA_RICHIESTA = re.compile(
    r"\belenc\w*|\btutt[eio]\b|\bogni\b|\bciascun\w*|\bquali sono\b|\bcategori\w*"
    r"|\bpassaggi\b|\bbrani\b|\bclausole\b|\bsezioni\b"
    r"|\blist(?:s|ing|ed)?\b|\ball\b|\bevery\b|\beach\b|\benumerat\w*|\bwhich are\b|\bwhat are\b"
    r"|\bcategor(?:y|ies)\b|\bpassages\b|\bclauses\b|\bsections\b",
    re.IGNORECASE,
)


def nomi_non_nel_brano_per_frase(
    domanda: str, brano: str, contesto: Iterable[str] = (), meta: dict | None = None
) -> list[str]:
    """``synth.nomi_non_nel_brano`` frase per frase: la regola esclude la PRIMA parola della domanda (maiuscola per
    grammatica); in un preambolo di piu' frasi ogni frase ha la sua prima parola ("Vorrei", "Could"), che non e' un nome.
    Con una frase sola il risultato e' quello di ``synth.nomi_non_nel_brano``."""
    frasi = [f for f in re.split(r"(?<=[.!?])\s+", domanda.strip()) if f]
    out: list[str] = []
    for f in frasi or [domanda]:
        out += synth.nomi_non_nel_brano(f, brano, contesto, meta)
    return list(dict.fromkeys(out))


def senza_apertura(domanda: str) -> str:
    """``domanda`` senza una sola apertura ammessa («il passaggio che...», «the passage that...»)."""
    return _APERTURA_RICHIESTA.sub(" ", domanda, count=1)


def richiesta_a_lista(domanda: str) -> bool:
    """La richiesta chiede liste, categorie o piu' passaggi (risposta non unica)."""
    return bool(_LISTA_RICHIESTA.search(domanda))


def _token_nome(meta: dict | None) -> set[str]:
    """Parole (>= 3 lettere, non stopword, non cifre) di emittente e titolo."""
    m = meta or {}
    toks = _parole(str(m.get("emittente") or "")) + _parole(str(m.get("titolo") or ""))
    return {t for t in toks if len(t) >= 3 and not t.isdigit() and t not in _STOP_NOMI}


def copia_p5s(domanda: str, citazione: str, tipo: str, meta: dict | None, variante: str | None) -> bool:
    """Piu' di ``COPIA_MASSIMA`` parole di fila della citazione nella domanda.

    Nessuna forma e' esentata, salvo due casi in cui copiare e' inevitabile: ``tabella`` (etichetta e cifre della riga:
    maschera esistente) e ``con_nome`` (le parole del nome dell'emittente o del titolo, se stanno nella citazione).
    """
    qt = _parole(domanda)
    ct = _maschera_tabella(citazione) if tipo == "tabella" else _parole(citazione)
    if variante == "con_nome":
        nome = _token_nome(meta)
        ct = [f"\x00n{i}" if t in nome else t for i, t in enumerate(ct)]
    return _run_massimo(qt, ct) > COPIA_MASSIMA


# --- p5s2: rimandi a qualcosa che la domanda non descrive («le due società nominate», «the two named utilities»)

_PARTICIPI_IT = (
    r"(?:indicat|nominat|citat|menzionat|specificat|suddett|summenzionat|sopraccitat|sopramenzionat|predett|"
    r"succitat|anzidett|sopraindicat)[oaie]"
)
_PARTICIPI_EN = (
    r"(?:named|mentioned|indicated|specified|cited|aforementioned|above-mentioned|abovementioned|"
    r"aforesaid)"
)
_ARTICOLI_IT = (
    r"(?:(?:il|lo|la|i|gli|le|del|dello|della|dei|degli|delle|nel|nello|nella|nei|negli|nelle|al|allo|alla|ai|agli|"
    r"alle|dal|dallo|dalla|dai|dagli|dalle|sul|sullo|sulla|sui|sugli|sulle|quest[oaie]|quell[oaie]|quegli|quei|"
    r"detto|detta|detti|dette)\s+|l['’])"
)
_NUMERI_IT = r"(?:(?:due|tre|quattro|cinque|sei|entrambi|entrambe|diversi|diverse|vari|varie)\s+)?"
_NUMERI_EN = r"(?:(?:two|three|four|five|six|both|several|various)\s+)?"
_ARTICOLI_EN = r"(?:the|these|those|said)\s+"
# participio PRIMA del nome («the two named utilities», «i suddetti servizi»): sempre un rimando
_PRENOMINALE = (
    re.compile(rf"\b{_ARTICOLI_EN}{_NUMERI_EN}{_PARTICIPI_EN}\s+[\w'’-]+", re.IGNORECASE),
    re.compile(rf"\b{_ARTICOLI_IT}{_NUMERI_IT}{_PARTICIPI_IT}\s+[\w'’-]+", re.IGNORECASE),
)
# participio DOPO il nome («la certificazione ambientale indicata»): un rimando se non segue un complemento
_POSTNOMINALE = (
    re.compile(rf"\b{_ARTICOLI_EN}((?:[\w'’-]+\s+){{1,3}}?){_PARTICIPI_EN}\b(?P<coda>[^?!.]*)", re.IGNORECASE),
    re.compile(rf"\b{_ARTICOLI_IT}((?:[\w'’-]+\s+){{1,3}}?){_PARTICIPI_IT}\b(?P<coda>[^?!.]*)", re.IGNORECASE),
)
# parole che, fra articolo e participio, mostrano una proposizione («la tensione che viene indicata», «the value that is
# specified»): il participio non fa da aggettivo di rimando
_VERBI_INTERMEDI = frozenset(
    {
        *("che", "chi", "cui", "viene", "vengono", "è", "sono", "era", "erano", "risulta", "risultano"),
        *("stata", "stato", "stati", "state", "sia", "siano", "venga", "vengano", "e", "ed", "o", "ma", "non"),
        *("that", "which", "who", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had"),
        *("does", "did", "do", "will", "would", "can", "could", "may", "must", "and", "or", "but", "not"),
    }
)
# complemento che dice «per che cosa» (la tensione indicata per l'ingresso): basta
_COMPLEMENTO = re.compile(
    r"^\s*(?:di|del|dello|della|dei|degli|delle|dell['’]|per|con|a|al|allo|alla|ai|agli|alle|all['’]|secondo|come|"
    r"rispetto|of|for|under|to|as|with|according)\b",
    re.IGNORECASE,
)
# complemento d'agente (indicata dal Regolamento UE; specified by the Board): vale solo se nomina l'agente
_AGENTE = re.compile(
    r"^\s*(?:da|dal|dallo|dalla|dai|dagli|dalle|dall['’]|by|from)\s+(?:(?:il|lo|la|i|gli|le|the)\s+)?(?=(\S))",
    re.IGNORECASE,
)


# complemento di luogo/tempo che nomina la cosa (nominato nel 2019; mentioned in the Q4 2025 update): vale solo se nomina
_LOCATIVO = re.compile(
    r"^\s*(?:in|nel|nello|nella|nei|negli|nelle|nell['’]|su|sul|sullo|sulla|sui|sugli|sulle|at|on|within|during)\s+"
    r"(?:(?:il|lo|la|i|gli|le|the|a|an)\s+)?(?=(\S))",
    re.IGNORECASE,
)
# «the named executive officers»: termine fisso dei compensi, non un rimando
_TERMINE_FISSO = re.compile(r"\bnamed\s+executive\b", re.IGNORECASE)


def _nomina(testo: str) -> bool:
    """Il testo (subito dopo il participio) comincia con una maiuscola, una cifra o delle virgolette: nomina la cosa."""
    t = testo.lstrip()
    return bool(t) and (t[0].isupper() or t[0].isdigit() or t[0] in "\"'«“‘")


def rimando_deittico_p5s2(domanda: str) -> str | None:
    """Rimando a qualcosa che la domanda non descrive: articolo (+ numero) + participio di rimando prima o dopo il nome
    («the two named utilities», «le due società nominate», «la certificazione ambientale indicata?»). Solo ``p5s2``.

    Non scatta: dopo il participio c'e' un complemento («la tensione indicata per l'ingresso», «the current specified
    for the input»), un nome proprio o una cifra («the standard named ISO 9001», «il comitato nominato nel 2019»);
    «the named executive officers» e' un termine fisso; fra articolo e participio c'e' un
    verbo o una congiunzione («la tensione che viene indicata»); il participio non ha articolo davanti («What current
    is specified for the input?»). Ritorna la frase trovata, o ``None``.
    """
    domanda = _TERMINE_FISSO.sub("executive", domanda)
    for rx in _PRENOMINALE:
        m = rx.search(domanda)
        if m:
            return m.group(0).strip().lower()
    for rx in _POSTNOMINALE:
        for m in rx.finditer(domanda):
            if any(w in _VERBI_INTERMEDI for w in re.findall(r"[\w'’-]+", m.group(1).lower())):
                continue
            coda = m.group("coda")
            ag = _AGENTE.match(coda) or _LOCATIVO.match(coda)
            if _COMPLEMENTO.match(coda) or _nomina(coda) or (ag and _nomina(coda[ag.end(0) :])):
                continue
            return m.group(0).strip().lower()
    return None


def tratto_continuo_massimo(testo: str, start: int, end: int, righe_tabella: list[tuple[int, int]]) -> int:
    """Lunghezza del piu' lungo tratto di prosa continua in ``testo[start:end]``: il testo senza righe di tabella e
    senza marcatori di pagina, con almeno il 60% di lettere fra i caratteri non spazio (per la forma ``lunga``)."""
    tagli = [(max(a, start), min(b, end)) for a, b in righe_tabella if a < end and start < b]
    tagli += [(start + m.start(), start + m.end()) for m in synth.PAGE_MARKER_RE.finditer(testo[start:end])]
    tagli.sort()
    migliore = 0
    cursore = start
    for a, b in [*tagli, (end, end)]:
        if a > cursore:
            pezzo = testo[cursore:a].strip()
            non_spazi = re.sub(r"\s", "", pezzo)
            if non_spazi and sum(c.isalpha() for c in non_spazi) / len(non_spazi) >= 0.6:
                migliore = max(migliore, len(pezzo))
        cursore = max(cursore, b)
    return migliore


def _motivi_p5s(
    domanda: str,
    citazioni: list[str],
    lingua: str,
    *,
    tipo: str,
    forma: str,
    variante: str | None,
    meta: dict | None,
    brano: str,
    contesto: list[str],
    spans: list[tuple[int, int] | None] | None,
    in_tabella: list[bool] | None,
    header_text: str | None,
    visti: set[str] | None,
    prompt: str = PROMPT_SLICE,
) -> list[str]:
    """I motivi di scarto di una domanda ``p5s`` o ``p5s2``, parametrizzati dalla forma (``SPEC_FORME``).

    Come ``motivi_di_scarto_p4`` ma: intervallo di parole, '?' richiesto o vietato e lunghezza della citazione per
    forma; nessun controllo di traduzione (``p5s`` non traduce); il nome del documento e' vietato salvo nella variante
    ``con_nome``, dove DEVE comparire; nelle forme con apertura ammessa («Trova il passaggio che...») il rimando al
    passaggio si controlla sul resto della frase; la forma ``richiesta`` scarta liste, categorie e passaggi multipli.
    """
    spec = SPEC_FORME[forma]
    if tipo != spec["tipo"]:
        raise ValueError(f"la forma {forma!r} ha tipo {spec['tipo']!r}, non {tipo!r}")
    if (forma == "coppia") != (variante is not None) or (variante is not None and variante not in VARIANTI):
        raise ValueError(f"variante {variante!r} non valida per la forma {forma!r}")
    dom = domanda.strip()
    m: list[str] = []
    lo, hi = spec["parole"]
    if not lo <= len(re.findall(r"\w+", dom)) <= hi:
        m.append("lunghezza_domanda")
    if spec["interrogativa"] is True and not dom.endswith("?"):
        m.append("non_interrogativa")
    if spec["interrogativa"] is False and "?" in dom:
        m.append("punto_interrogativo_vietato")
    cmin, cmax = spec["citazione"]
    if any(not cmin <= len(c) <= cmax for c in citazioni):
        m.append("lunghezza_citazione")
    elif forma == "lunga" and spans and spans[0] is not None and not cmin <= spans[0][1] - spans[0][0] <= cmax:
        m.append("lunghezza_citazione")  # la citazione trovata nel testo (non solo quella scritta) e' nell'intervallo
    resto = senza_apertura(dom) if spec["apertura_ammessa"] else dom
    if rimando_p4(resto) or synth.deittico_non_autonomo(resto, meta):
        m.append("non_autonoma")
    if prompt == PROMPT_SLICE2 and rimando_deittico_p5s2(resto):  # solo p5s2: p5s e p4/p4t non cambiano
        m.append("rimando_deittico")
    nomi = nome_documento(dom, meta, brano)
    if variante == "con_nome":
        if not nomi:
            m.append("nome_documento_assente")
    elif nomi:
        m.append("nome_documento")
    if any(copia_p5s(dom, c, tipo, meta, variante) for c in citazioni):
        m.append("copia_citazione")
    if domanda_di_indice(dom):
        m.append("domanda_di_indice")
    if any(R.d3_indice(c, header_text) for c in citazioni):
        m.append("risposta_di_indice")
    if any(synth.e_frammento(c, "tabella" if tipo == "tabella" else "puntuale") for c in citazioni):
        m.append("frammento")
    if nomi_non_nel_brano_per_frase(dom, brano, contesto, meta):
        m.append("nome_non_nel_brano")
    if synth.rileva_lingua(dom) not in ("?", lingua):
        m.append("lingua_sbagliata")
    if spec["liste_vietate"] and richiesta_a_lista(dom):
        m.append("lista_o_piu_risposte")
    if spans is not None:
        if any(sp is None for sp in spans):
            m.append("citazione_non_trovata")
        elif in_tabella is not None:
            if tipo == "puntuale" and in_tabella[0]:
                m.append("riga_di_tabella_in_puntuale")
            if tipo == "tabella" and not in_tabella[0]:
                m.append("non_riga_di_tabella")
    if tipo == "tabella" and (spans is None or all(sp is not None for sp in spans)):
        if not header_text or not header_text.strip():
            m.append("intestazione_mancante")
        else:
            m += [x for x in synth.valuta_intestazione(header_text, citazioni[0]) if x not in m]
    if visti is not None and chiave_domanda(dom) in visti:
        m.append("duplicata")
    return list(dict.fromkeys(m))


def motivi_di_scarto_p4(
    domanda: str,
    citazioni: list[str],
    lingua: str,
    *,
    tipo: str,
    meta: dict | None = None,
    brano: str = "",
    contesto: Iterable[str] = (),
    spans: list[tuple[int, int] | None] | None = None,
    in_tabella: list[bool] | None = None,
    header_text: str | None = None,
    domanda_alt: str | None = None,
    visti: set[str] | None = None,
    forma: str | None = None,
    variante: str | None = None,
    prompt: str = PROMPT_SLICE,
) -> list[str]:
    """I motivi per cui la domanda NON si tiene (lista vuota = tenuta).

    ``spans``: offset di ogni citazione nel testo del documento (``None`` se non trovata letteralmente); se
    manca l'argomento, i controlli sugli offset non si fanno. ``in_tabella``: ogni citazione cade in una riga di
    tabella. ``header_text``: l'intestazione di tabella ricostruita (per ``tabella``). ``visti``: domande gia'
    tenute nel run (doppioni). ``forma`` (e ``variante`` per la coppia): filtri di ``p5s``, vedi ``_motivi_p5s``;
    ``prompt`` (``p5s`` o ``p5s2``, solo con ``forma``) abilita in piu' i filtri di ``p5s2``.
    """
    if tipo not in TIPI:
        raise ValueError(f"tipo sconosciuto: {tipo!r}")
    contesto = list(contesto)
    if forma is not None:  # p5s: filtri parametrizzati dalla forma; p4 e p4t qui sotto, invariati
        if forma not in FORME:
            raise ValueError(f"forma sconosciuta: {forma!r}")
        return _motivi_p5s(
            domanda,
            citazioni,
            lingua,
            tipo=tipo,
            forma=forma,
            variante=variante,
            meta=meta,
            brano=brano,
            contesto=contesto,
            spans=spans,
            in_tabella=in_tabella,
            header_text=header_text,
            visti=visti,
            prompt=prompt,
        )
    dom = domanda.strip()
    m: list[str] = []
    if not PAROLE_DOMANDA[0] <= len(re.findall(r"\w+", dom)) <= PAROLE_DOMANDA[1]:
        m.append("lunghezza_domanda")
    if not dom.endswith("?"):
        m.append("non_interrogativa")
    if any(not synth.MIN_CITAZIONE <= len(c) <= synth.MAX_CITAZIONE for c in citazioni):
        m.append("lunghezza_citazione")
    if rimando_p4(dom) or synth.deittico_non_autonomo(dom, meta):
        m.append("non_autonoma")
    if nome_documento(dom, meta, brano):
        m.append("nome_documento")
    if any(copia_oltre_soglia(dom, c, tipo) for c in citazioni):
        m.append("copia_citazione")
    if domanda_di_indice(dom):
        m.append("domanda_di_indice")
    if any(R.d3_indice(c, header_text) for c in citazioni):
        m.append("risposta_di_indice")
    if any(synth.e_frammento(c, "tabella" if tipo == "tabella" else "puntuale") for c in citazioni):
        m.append("frammento")
    if synth.nomi_non_nel_brano(dom, brano, contesto, meta):
        m.append("nome_non_nel_brano")
    if synth.rileva_lingua(dom) not in ("?", lingua):
        m.append("lingua_sbagliata")
    alt = (domanda_alt or "").strip()
    if not alt:
        m.append("traduzione_mancante")
    elif synth.rileva_lingua(alt) == lingua or _forma(alt) == _forma(dom):
        m.append("traduzione_non_nell_altra_lingua")
    if spans is not None:
        if any(s is None for s in spans):
            m.append("citazione_non_trovata")
        elif tipo == "multihop2":
            if _si_sovrappongono(spans[0], spans[1]) or _forma(citazioni[0]) == _forma(
                citazioni[1]
            ):
                m.append("salti_non_distinti")
        elif in_tabella is not None:
            if tipo == "puntuale" and in_tabella[0]:
                m.append("riga_di_tabella_in_puntuale")
            if tipo == "tabella" and not in_tabella[0]:
                m.append("non_riga_di_tabella")
    if tipo == "tabella" and (spans is None or all(s is not None for s in spans)):
        if not header_text or not header_text.strip():
            m.append("intestazione_mancante")
        else:
            m += [x for x in synth.valuta_intestazione(header_text, citazioni[0]) if x not in m]
    if visti is not None and chiave_domanda(dom) in visti:
        m.append("duplicata")
    return list(dict.fromkeys(m))


# ---------------------------------------------------------------------------------- record


def record_p4(
    *,
    run: str,
    split: str,
    doc_id: str,
    lingua: str,
    tipo: str,
    domanda: str,
    domanda_alt: str | None = None,
    testi: list[str],
    spans: list[tuple[int, int]],
    finestre: list[synth.Finestra],
    header_span: tuple[int, int] | None = None,
    header_text: str | None = None,
    prompt: str = PROMPT,
    forma: str | None = None,
    pair_id: str | None = None,
    variante: str | None = None,
    fetta: str | None = None,
) -> dict:
    """Il record di uscita di una domanda tenuta. ``prompt`` (``p4`` o ``p4t``) va nel campo ``prompt``.

    ``answer_char_spans`` resta compatibile col formato di ``synth``: ``[span]`` per puntuale, ``[span riga,
    span intestazione]`` per tabella, ``[span_a, span_b]`` per multihop2. ``hop_spans`` ha solo gli span di risposta.
    Per multihop ``finestra`` e' il passaggio A e ``finestre_hop``/``pagine_hop`` danno i due passaggi.

    ``p5s`` (con ``forma``): senza ``question_alt`` e ``lingua_alt`` (nessuna traduzione); in piu' ``forma``, ``fetta``
    e, per la coppia, ``pair_id`` e ``variante``. Con ``forma=None`` il record e' quello di p4 e p4t, invariato.
    """
    _verifica_prompt(prompt)
    _verifica_forma(prompt, forma, tipo)
    if (variante is not None or pair_id is not None) and forma != "coppia":
        raise ValueError("pair_id e variante esistono solo nella forma coppia")
    if forma == "coppia" and (pair_id is None or variante not in VARIANTI):
        raise ValueError("la forma coppia vuole pair_id e una variante valida")
    multi = tipo == "multihop2"
    tabella = tipo == "tabella" and header_span is not None
    qid = (
        f"v2-{split}-" + hashlib.sha1(f"{run}:{doc_id}:{spans}:{domanda}".encode()).hexdigest()[:10]
    )
    rec = {
        "qid": qid,
        "doc_id": doc_id,
        "split": split,
        "type": tipo,
        "hops": HOPS[tipo],
        "lingua": lingua,
        "question": domanda,
        "lingua_alt": ALTRA_LINGUA[lingua],
        "question_alt": domanda_alt,
        "answer_text": " ".join(testi) if multi else testi[0],
        "answer_texts": list(testi),
        "answer_char_spans": [list(s) for s in spans] + ([list(header_span)] if tabella else []),
        "hop_spans": [list(s) for s in spans],
        "header_char_spans": [list(header_span)] if tabella else [],
        "header_text": header_text if tabella else None,
        "sovrapposizione_lessicale": sovrapposizione_p4(domanda, testi),
        "generator": "luna",
        "prompt": prompt,
        "finestra": [finestre[0].start, finestre[0].end],
        "pagine": list(finestre[0].pagine),
    }
    if multi:
        rec["pagine"] = [min(f.pagine[0] for f in finestre), max(f.pagine[1] for f in finestre)]
        rec["finestre_hop"] = [[f.start, f.end] for f in finestre]
        rec["pagine_hop"] = [list(f.pagine) for f in finestre]
    if forma is not None:
        del rec["question_alt"], rec["lingua_alt"]
        rec["forma"] = forma
        if fetta is not None:
            rec["fetta"] = fetta
        if forma == "coppia":
            rec["pair_id"] = pair_id
            rec["variante"] = variante
    return rec


# ------------------------------------------------------------------------------- multihop

# parole maiuscole (>= 4 caratteri), sigle e numeri: i candidati "termini" dei passaggi multihop
_TERMINE = re.compile(r"\b[A-ZÀ-Ý][\wÀ-ÿ'’-]{3,}|\b[A-Z][A-Z0-9-]{3,}|\b\d[\d.,]{2,}\d")


def _termini_finestra(testo: str, vocabolario: set[str]) -> set[str]:
    """Termini di una finestra, fuori da stopword, mesi, anni e dal vocabolario del documento (emittente, titolo)."""
    out: set[str] = set()
    for m in _TERMINE.finditer(testo):
        t = max(re.split(r"['’-]", _forma(m.group(0))), key=len)
        if len(t) < 4 or t in vocabolario or t in _STOP_NOMI or t in synth._MESI:  # noqa: SLF001
            continue
        if re.fullmatch(r"(?:19|20)\d{2}", t):
            continue
        out.add(t)
    return out


def _quasi_uguali(a: str, b: str) -> bool:
    """Due passaggi con lo stesso lessico (intestazioni ripetute, pagine quasi identiche): coppia banale."""
    sa = {t for t in _parole(a) if len(t) >= 4}
    sb = {t for t in _parole(b) if len(t) >= 4}
    return bool(sa | sb) and len(sa & sb) / len(sa | sb) >= 0.5


def coppie_multihop(
    documento: synth.DocumentoSintesi,
    max_coppie: int,
    seme: int,
    *,
    token_passaggio: int = TOKEN_PASSAGGIO,
    distanza: int = DISTANZA_MULTIHOP,
) -> list[tuple[synth.Finestra, synth.Finestra, tuple[str, ...]]]:
    """Coppie di passaggi dello stesso documento per le domande multihop2 (deterministiche con ``seme``).

    Un passaggio e' una finestra di ``token_passaggio`` token (``synth.finestre_documento``), senza le finestre d'indice.
    Una coppia (A, B) con A prima di B: distanza ``B.start - A.end >= distanza`` caratteri, pagine diverse e non
    sovrapposte, almeno ``TERMINI_CONDIVISI_MIN`` termini rari in comune di cui almeno ``TERMINI_ALFABETICI_MIN``
    alfabetici (un termine e' raro se sta in al piu' ``TERMINI_RARI_MAX`` finestre del documento; contano parole
    maiuscole, sigle e numeri, senza anni, mesi, emittente e titolo), e passaggi non quasi uguali. Ogni finestra sta
    in una sola coppia; prima le coppie con piu' termini alfabetici in comune.
    """
    if max_coppie <= 0:
        return []
    testo = documento.testo
    finestre = [
        f
        for f in synth.finestre_documento(documento.doc_id, testo, token_finestra=token_passaggio)
        if not synth.finestra_di_indice(testo[f.start : f.end])
    ]
    if len(finestre) < 2:
        return []
    vocabolario = set(_parole(str(documento.meta.get("emittente") or ""))) | set(
        _parole(str(documento.meta.get("titolo") or ""))
    )
    termini = [_termini_finestra(testo[f.start : f.end], vocabolario) for f in finestre]
    frequenza = Counter(t for ts in termini for t in ts)
    rari = [{t for t in ts if frequenza[t] <= TERMINI_RARI_MAX} for ts in termini]
    indice: dict[str, list[int]] = defaultdict(list)
    for i, ts in enumerate(rari):
        for t in ts:
            indice[t].append(i)
    condivisi: dict[tuple[int, int], set[str]] = defaultdict(set)
    for t, idx in indice.items():
        if len(idx) >= 2:
            for a, b in itertools.combinations(idx, 2):  # idx cresce: a < b, quindi A prima di B
                condivisi[(a, b)].add(t)
    candidate = []
    for (a, b), ts in condivisi.items():
        alfabetici = [t for t in ts if re.search(r"[^\W\d_]", t)]
        if len(ts) < TERMINI_CONDIVISI_MIN or len(alfabetici) < TERMINI_ALFABETICI_MIN:
            continue
        fa, fb = finestre[a], finestre[b]
        if fb.start - fa.end < distanza:
            continue
        if not (fa.pagine[1] < fb.pagine[0] or fb.pagine[1] < fa.pagine[0]):
            continue
        if _quasi_uguali(testo[fa.start : fa.end], testo[fb.start : fb.end]):
            continue
        candidate.append((a, b, tuple(sorted(ts)), len(alfabetici)))
    candidate.sort()
    random.Random(seme).shuffle(candidate)
    # prima i legami fra parole (piu' termini alfabetici), poi quelli con piu' numeri; a parita' vale il seme
    candidate.sort(key=lambda c: (-c[3], -len(c[2])))
    usate: set[int] = set()
    out = []
    for a, b, ts, _ in candidate:
        if a in usate or b in usate:
            continue
        usate |= {a, b}
        out.append((finestre[a], finestre[b], ts))
        if len(out) >= max_coppie:
            break
    return out


def unisci_contesto(*liste: Iterable[str], massimo: int = 6) -> list[str]:
    """Titoli di sezione di piu' passaggi, senza doppioni (il multihop ne ha due insiemi)."""
    return list(dict.fromkeys(x for lista in liste for x in lista))[:massimo]
