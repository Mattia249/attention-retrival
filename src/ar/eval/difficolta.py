"""Difficolta` lessicale (BM25) delle domande del set dev.

Per ogni domanda: posizione, in una graduatoria BM25 di finestre di testo, della prima
finestra che si sovrappone allo span di risposta (nel corpus intero e nel solo documento),
recall@k a livello di finestra, etichetta di difficolta` e sovrapposizione lessicale
domanda/risposta (per segnalare le domande facili "per copia").

Convenzioni riusate dal repository:

* tokenizzazione ``bm25s`` con stemmer ``Stemmer`` e stopwords della lingua, come in
  ``scripts/verifiche_bm25.py`` (V9);
* le finestre sono in *caratteri del testo estratto* (come gli span, docs/02); i token si
  convertono con ``ar.data.synth.CARATTERI_PER_TOKEN`` (3,0 car/token);
* le righe ``[[pagina N]]`` del testo estratto non entrano nell'indicizzazione.

Parita` nei punteggi: la posizione e` quella *pessimistica* (tutte le finestre con
punteggio >= a quello della finestra d'oro precedono o pareggiano), quindi una domanda
senza nessun termine in comune ha posizione = numero di finestre, non 1.

Il modulo non usa la GPU.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ar.data.synth import CARATTERI_PER_TOKEN

KS = (1, 5, 20, 100)
SOGLIA_FACILE = 5
SOGLIA_MEDIO = 50
SOGLIA_COPIA = 0.8  # sovrapposizione con la finestra d'oro (dipende dalla dimensione)
SOGLIA_COPIA_RISPOSTA = 0.6  # sovrapposizione con il solo testo della risposta (indipendente)
STOPWORDS = {"it": "italian", "en": "english"}
STEMMER = {"it": "italian", "en": "english"}

_MARCATORE_PAGINA = re.compile(r"^\[\[pagina \d+\]\]$", re.MULTILINE)
_SPAZI = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# finestre
# ---------------------------------------------------------------------------


def caratteri_da_token(token: int) -> int:
    return int(token * CARATTERI_PER_TOKEN)


def finestre_testo(testo: str, dimensione: int) -> list[tuple[int, int]]:
    """Finestre contigue e senza sovrapposizione ``[inizio, fine)`` in caratteri.

    Il taglio cade sul primo spazio bianco a partire da ``dimensione`` (le parole non si
    spezzano); l'ultima finestra e` quella che resta. Testo vuoto: nessuna finestra.
    """
    if dimensione <= 0:
        raise ValueError("dimensione deve essere positiva")
    n = len(testo)
    out: list[tuple[int, int]] = []
    inizio = 0
    while inizio < n:
        fine = min(inizio + dimensione, n)
        while fine < n and not testo[fine].isspace():
            fine += 1
        out.append((inizio, fine))
        inizio = fine
    return out


def testo_indicizzabile(testo: str) -> str:
    """Il testo senza le righe ``[[pagina N]]`` (sostituite da spazi: gli offset restano)."""
    return _MARCATORE_PAGINA.sub(lambda m: " " * len(m.group(0)), testo)


def finestre_oro(finestre: Sequence[tuple[int, int]], spans: Sequence[Sequence[int]]) -> list[int]:
    """Indici delle finestre che si sovrappongono ad almeno uno span."""
    return [
        i
        for i, (inizio, fine) in enumerate(finestre)
        if any(inizio < b and a < fine for a, b in spans)
    ]


def _normalizza(testo: str) -> str:
    return _SPAZI.sub(" ", testo).strip().lower()


def spans_dato(testo: str, spans: Sequence[Sequence[int]], header_text: str | None):
    """Gli span senza quello dell'intestazione di tabella (se riconoscibile).

    Nelle domande di tabella uno span e` l'intestazione di colonna (``header_text``), che
    puo` stare lontano dalla cella. Se tutti gli span sarebbero scartati si restituiscono
    tutti.
    """
    spans = [list(s) for s in spans]
    if not header_text or len(spans) < 2:
        return spans
    h = _normalizza(header_text)
    dati = [s for s in spans if h and h not in _normalizza(testo[s[0] : s[1]])]
    return dati or spans


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------


def tokenizza(elenco: list[str], lingua: str, stemmer=None) -> list[list[str]]:
    """Token (stringhe) come in ``scripts/verifiche_bm25.py``: minuscolo, stopwords, stem."""
    import bm25s

    if stemmer is None:
        stemmer = crea_stemmer(lingua)
    return bm25s.tokenize(
        elenco,
        stopwords=STOPWORDS[lingua],
        stemmer=stemmer,
        lower=True,
        return_ids=False,
        show_progress=False,
    )


def crea_stemmer(lingua: str):
    import Stemmer

    return Stemmer.Stemmer(STEMMER[lingua])


@dataclass
class IndiceFinestre:
    """Indice BM25 su finestre di piu` documenti, per una lingua di stemming."""

    lingua: str
    doc_ids: list[str]  # per finestra
    estremi: list[tuple[int, int]]  # per finestra, caratteri nel testo del documento
    testi: list[str]  # testo (con marcatori di pagina azzerati) per finestra
    indice: object
    stemmer: object

    @classmethod
    def costruisci(
        cls, finestre_per_doc: dict[str, tuple[str, list[tuple[int, int]]]], lingua: str
    ):
        import bm25s

        stemmer = crea_stemmer(lingua)
        doc_ids: list[str] = []
        estremi: list[tuple[int, int]] = []
        testi: list[str] = []
        for doc_id, (testo, finestre) in finestre_per_doc.items():
            pulito = testo_indicizzabile(testo)
            for a, b in finestre:
                doc_ids.append(doc_id)
                estremi.append((a, b))
                testi.append(pulito[a:b])
        indice = bm25s.BM25()
        indice.index(tokenizza(testi, lingua, stemmer), show_progress=False)
        return cls(lingua, doc_ids, estremi, testi, indice, stemmer)

    def __len__(self) -> int:
        return len(self.testi)

    def punteggi(self, domanda: str) -> np.ndarray:
        """Punteggio BM25 di tutte le finestre (zero se nessun termine e` nel vocabolario)."""
        token = tokenizza([domanda], self.lingua, self.stemmer)[0]
        if not token:
            return np.zeros(len(self), dtype=np.float32)
        return np.asarray(self.indice.get_scores(token), dtype=np.float32)

    def finestre_del_doc(self, doc_id: str) -> np.ndarray:
        return np.fromiter((i for i, d in enumerate(self.doc_ids) if d == doc_id), dtype=np.int64)


def posizione(punteggi: np.ndarray, indice_oro: int, ambito: np.ndarray | None = None) -> int:
    """Posizione pessimistica (1 = prima) della finestra ``indice_oro``.

    ``ambito``: indici delle finestre in gara (tutte se ``None``). E` il numero di
    finestre dell'ambito con punteggio >= a quello d'oro (l'oro compreso).
    """
    s = punteggi if ambito is None else punteggi[ambito]
    return int((s >= punteggi[indice_oro]).sum())


def migliore_oro(punteggi: np.ndarray, oro: Sequence[int], ambito: np.ndarray | None = None) -> int:
    """Posizione della prima (migliore) tra le finestre d'oro; ``len(ambito)+1`` se nessuna."""
    n = len(punteggi) if ambito is None else len(ambito)
    if not len(oro):
        return n + 1
    return min(posizione(punteggi, i, ambito) for i in oro)


# ---------------------------------------------------------------------------
# etichette, sovrapposizione
# ---------------------------------------------------------------------------


def etichetta(rango: int) -> str:
    if rango <= SOGLIA_FACILE:
        return "facile"
    if rango <= SOGLIA_MEDIO:
        return "medio"
    return "difficile"


def sovrapposizione(token_domanda: Sequence[str], token_testo: Sequence[str]) -> float | None:
    """Quota dei termini *distinti* della domanda (contenuto, stemmati) presenti nel testo."""
    q = set(token_domanda)
    if not q:
        return None
    return len(q & set(token_testo)) / len(q)


def fascia_sovrapposizione(valore: float | None) -> str:
    if valore is None:
        return "n/d"
    if valore >= SOGLIA_COPIA:
        return ">=0.8 (copia)"
    if valore >= 0.5:
        return "0.5-0.8"
    return "<0.5"


def fascia_sovrapposizione_risposta(valore: float | None) -> str:
    if valore is None:
        return "n/d"
    if valore >= SOGLIA_COPIA_RISPOSTA:
        return ">=0.6 (copia)"
    if valore >= 0.4:
        return "0.4-0.6"
    if valore >= 0.2:
        return "0.2-0.4"
    return "<0.2"


# ---------------------------------------------------------------------------
# una domanda
# ---------------------------------------------------------------------------


def valuta_domanda(
    domanda: dict, testo: str, indice: IndiceFinestre, doc_range: np.ndarray
) -> dict:
    """Metriche di una domanda su un indice (una dimensione di finestra, una lingua)."""
    spans = domanda["answer_char_spans"]
    q = domanda["question"]
    punt = indice.punteggi(q)
    # le finestre del documento sono contigue: ``doc_range`` = indici delle sue finestre
    estremi_doc = [indice.estremi[i] for i in doc_range]
    oro_loc = finestre_oro(estremi_doc, spans)
    oro = [int(doc_range[i]) for i in oro_loc]
    dati_loc = finestre_oro(estremi_doc, spans_dato(testo, spans, domanda.get("header_text")))
    dati = [int(doc_range[i]) for i in dati_loc]

    r_corpus = migliore_oro(punt, oro)
    r_doc = migliore_oro(punt, oro, doc_range)
    r_dato = migliore_oro(punt, dati)
    # finestra d'oro che ha la posizione migliore (per la sovrapposizione lessicale)
    migliore = min(oro, key=lambda i: posizione(punt, i)) if oro else None

    tok_q = tokenizza([q], indice.lingua, indice.stemmer)[0]
    tok_oro = tokenizza([indice.testi[migliore]], indice.lingua, indice.stemmer)[0] if oro else []
    risposta = " ".join(testo[a:b] for a, b in spans)
    tok_risp = tokenizza([risposta], indice.lingua, indice.stemmer)[0]
    sov = sovrapposizione(tok_q, tok_oro)
    sov_risp = sovrapposizione(tok_q, tok_risp)
    return {
        "rank_corpus": r_corpus,
        "rank_doc": r_doc,
        "rank_corpus_dato": r_dato,
        "n_finestre_oro": len(oro),
        "punteggio_oro": float(punt[migliore]) if migliore is not None else None,
        "punteggio_massimo": float(punt.max()) if len(punt) else None,
        "difficolta": etichetta(r_corpus),
        "sovrapposizione_finestra": sov,
        "sovrapposizione_risposta": sov_risp,
        "copia_banale": bool(sov is not None and sov >= SOGLIA_COPIA),
        "copia_risposta": bool(sov_risp is not None and sov_risp >= SOGLIA_COPIA_RISPOSTA),
    }


# ---------------------------------------------------------------------------
# statistica
# ---------------------------------------------------------------------------


def wilson(successi: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervallo di Wilson al 95% per una proporzione."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successi / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    mezzo = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centro - mezzo), min(1.0, centro + mezzo))


def bootstrap_per_gruppo(
    valori: Sequence[float], gruppi: Sequence[str], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Intervallo percentile al 95% della media, ricampionando i *documenti* (cluster).

    Le domande dello stesso documento non sono indipendenti: il ricampionamento a gruppi
    da` un intervallo piu` onesto di quello di Wilson sulle singole domande.
    """
    v = np.asarray(valori, dtype=float)
    if not len(v):
        return (float("nan"), float("nan"))
    nomi = sorted(set(gruppi))
    idx = {g: np.flatnonzero(np.asarray(gruppi) == g) for g in nomi}
    somme = np.array([v[idx[g]].sum() for g in nomi])
    conti = np.array([len(idx[g]) for g in nomi], dtype=float)
    rng = np.random.default_rng(seed)
    scelte = rng.integers(0, len(nomi), size=(n, len(nomi)))
    medie = somme[scelte].sum(axis=1) / conti[scelte].sum(axis=1)
    lo, hi = np.percentile(medie, [2.5, 97.5])
    return (float(lo), float(hi))


def _recall(righe: list[dict], chiave: str, k: int) -> dict:
    n = len(righe)
    ok = [1.0 if r[chiave] <= k else 0.0 for r in righe]
    lo, hi = wilson(int(sum(ok)), n)
    out = {"valore": (sum(ok) / n) if n else None, "wilson95": [lo, hi]}
    if n:
        bl, bh = bootstrap_per_gruppo(ok, [r["doc_id"] for r in righe])
        out["bootstrap_doc95"] = [bl, bh]
    return out


def riepilogo_gruppo(righe: list[dict]) -> dict:
    """Recall@k, mediana delle posizioni e distribuzione delle etichette di un gruppo."""
    n = len(righe)
    if not n:
        return {"n": 0}
    ranghi = np.array([r["rank_corpus"] for r in righe])
    etichette = [r["difficolta"] for r in righe]
    return {
        "n": n,
        "recall_corpus": {f"@{k}": _recall(righe, "rank_corpus", k) for k in KS},
        "recall_doc": {f"@{k}": _recall(righe, "rank_doc", k) for k in KS},
        "recall_corpus_senza_intestazione": {
            f"@{k}": _recall(righe, "rank_corpus_dato", k) for k in KS
        },
        "rank_corpus_mediana": float(np.median(ranghi)),
        "rank_corpus_p90": float(np.percentile(ranghi, 90)),
        "difficolta": {e: etichette.count(e) for e in ("facile", "medio", "difficile")},
        "copia_banale": sum(1 for r in righe if r["copia_banale"]),
        "copia_risposta": sum(1 for r in righe if r["copia_risposta"]),
    }


def riepilogo(righe: list[dict]) -> dict:
    """Riepilogo completo: totale e scomposizioni per tipo, lingua, sovrapposizione, etichetta.

    ``righe``: dizionari piatti con ``doc_id``, ``type``, ``lingua``, le chiavi di
    ``valuta_domanda`` per una sola dimensione di finestra.
    """

    def per(chiave) -> dict:
        valori = sorted({str(chiave(r)) for r in righe})
        return {v: riepilogo_gruppo([r for r in righe if str(chiave(r)) == v]) for v in valori}

    out = {
        "totale": riepilogo_gruppo(righe),
        "per_tipo": per(lambda r: r["type"]),
        "per_lingua": per(lambda r: r["lingua"]),
        "per_tipo_lingua": per(lambda r: f"{r['type']}/{r['lingua']}"),
        "per_sovrapposizione_finestra": per(
            lambda r: fascia_sovrapposizione(r["sovrapposizione_finestra"])
        ),
        "per_sovrapposizione_risposta": per(
            lambda r: fascia_sovrapposizione_risposta(r["sovrapposizione_risposta"])
        ),
        "per_etichetta": per(lambda r: r["difficolta"]),
    }
    for chiave, soglia in (
        ("copia_banale", SOGLIA_COPIA),
        ("copia_risposta", SOGLIA_COPIA_RISPOSTA),
    ):
        copie = [r for r in righe if r[chiave]]
        out[chiave] = {
            "soglia": soglia,
            "n": len(copie),
            "quota": len(copie) / len(righe) if righe else None,
            "etichette": {
                e: sum(1 for r in copie if r["difficolta"] == e)
                for e in ("facile", "medio", "difficile")
            },
            "recall_corpus": {
                f"@{k}": _recall(copie, "rank_corpus", k)["valore"] if copie else None for k in KS
            },
            "recall_corpus_resto": {
                f"@{k}": _recall(resto, "rank_corpus", k)["valore"] if resto else None
                for resto in [[r for r in righe if not r[chiave]]]
                for k in KS
            },
        }
    return out
