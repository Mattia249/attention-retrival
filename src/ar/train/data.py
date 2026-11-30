"""Dataset di training dell'indexer: domande, contesti da 8K token, codifica della domanda.

Fase: M3-S10-T3. Contratto: ``docs/01-architettura-e-repository.md`` (``ar.train.data``) e
``data/jobs/piano-addestramento-indexer.md`` (sezioni Dati ed Esempi di training).

Convenzioni (le stesse di ``hidden_dev.py`` e ``eval_rapida.py``, che importano da qui):

* Il testo di un documento si legge SEMPRE con :func:`leggi_testo`
  (``Path.read_text("utf-8")``, newline universali: ``\\r\\n`` -> ``\\n``). Gli span in caratteri
  di ``answer_char_spans`` sono offset in quel testo; aprire il file con ``newline=''``
  sposta tutti gli offset.
* Il documento si tokenizza UNA volta intero (:func:`tokenizza_documento`, senza token
  speciali, con offset in caratteri) e i token/offset si tengono in cache (memoria e, se
  data, un ``.npz`` per documento legato all'hash del testo).
* Span in caratteri -> span in token: dal primo token con ``fine > a`` all'ultimo con
  ``inizio < b`` (semiaperto). Un esempio e' tenuto solo se il testo coperto dai token contiene
  ``answer_text`` (a meno degli spazi); gli altri si escludono e si contano.
* Token esclusi (da non usare come positivi ne' come negativi): righe ``[[pagina N]]`` (con il
  loro a-capo) e righe vuote (:func:`maschera_token_esclusi`). Scelta provvisoria, da riallineare
  con ``ar.index.exclude`` quando esistera'.
* Lo span di risposta e' ``answer_char_spans[0]`` (verificato: coincide sempre con
  ``answer_text``); per le tabelle ``answer_char_spans[1]`` e' l'intestazione (``header_text``),
  che puo' stare a centinaia di caratteri di distanza e si tiene a parte (``span_header``).

Opzioni del dataset v2 (tutte con default = comportamento precedente): intestazione esplicita
(``header_char_spans``, :func:`intestazione_char`); domande ``multihop2`` escluse salvo
``includi_multihop`` (il multi-span vero e' lavoro futuro: si usa solo ``hop_spans[0]``);
``question_alt`` come query con probabilita' ``frazione_alt`` (hash deterministico, nessun
random globale); batch costruiti per base (``basi``, :func:`_ordine_per_basi`); filtro dei
duplicati nelle basi (:func:`filtra_duplicati_in_base`); lettura del dataset v2
(:func:`leggi_domande_v2`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

TEMPLATE_DOMANDA = "Query: {q}"
MAX_TOKEN_DOMANDA = 64
TOKEN_CONTESTO = 8192
TIPI_AMMESSI = ("puntuale", "tabella")
TIPI_V2 = ("puntuale", "tabella", "multihop2")
REGIMI_ESCLUSI_DEFAULT = ("grande",)  # la base che contiene tutto lo split

_MARCATORE_PAGINA = re.compile(r"^\[\[pagina \d+\]\]\n?", re.MULTILINE)
_RIGA_VUOTA = re.compile(r"^[ \t]*\n", re.MULTILINE)
_SPAZI = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# testo e tokenizzazione del documento
# ---------------------------------------------------------------------------


def percorso_estrazioni(estrazioni: str | Path | None = None) -> Path:
    if estrazioni is not None:
        return Path(estrazioni)
    from ar.paths import cartella_estrazioni

    return cartella_estrazioni()


def leggi_testo(doc_id: str, estrazioni: str | Path | None = None) -> str:
    """``data/extracted/<doc_id>/text.txt`` con newline universali (gli offset sono su questo)."""
    return (percorso_estrazioni(estrazioni) / doc_id / "text.txt").read_text("utf-8")


def sha256_testo(testo: str) -> str:
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def tokenizza_documento(tokenizer, testo: str) -> tuple[np.ndarray, np.ndarray]:
    """``(ids int32 [N], offsets int32 [N, 2])``: tutto il testo in una chiamata, senza speciali."""
    if not testo:
        return np.zeros(0, np.int32), np.zeros((0, 2), np.int32)
    enc = tokenizer(testo, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    off = np.asarray(enc["offset_mapping"], dtype=np.int32).reshape(-1, 2)
    return ids, off


def maschera_caratteri_esclusi(testo: str) -> np.ndarray:
    """Bool [len(testo)]: righe ``[[pagina N]]`` (a-capo compreso) e righe vuote."""
    m = np.zeros(len(testo), dtype=bool)
    for r in (_MARCATORE_PAGINA, _RIGA_VUOTA):
        for x in r.finditer(testo):
            m[x.start() : x.end()] = True
    return m


def maschera_token_esclusi(testo: str, offsets: np.ndarray) -> np.ndarray:
    """Bool [N]: token esclusi.

    Escluso se tutti i suoi caratteri sono esclusi (riga ``[[pagina N]]`` o riga vuota), oppure
    se e' fatto solo di spazi e contiene almeno due a-capo (il tokenizer fonde ``\\n\\n`` in un
    token, che codifica una riga vuota ma ha un a-capo "della riga prima").
    Un token di lunghezza zero non e' escluso.
    """
    n = len(offsets)
    out = np.zeros(n, dtype=bool)
    if n == 0 or not testo:
        return out
    cm = maschera_caratteri_esclusi(testo)
    cum = np.concatenate([[0], np.cumsum(cm, dtype=np.int64)])
    a = np.clip(offsets[:, 0].astype(np.int64), 0, len(testo))
    b = np.clip(offsets[:, 1].astype(np.int64), 0, len(testo))
    lung = b - a
    out = (lung > 0) & ((cum[b] - cum[a]) == lung)
    # token di soli spazi con >= 2 a-capo: serve guardare il testo, solo dove e' plausibile
    for i in np.flatnonzero((lung >= 2) & ~out):
        s = testo[a[i] : b[i]]
        if s.count("\n") >= 2 and not s.strip():
            out[i] = True
    return out


class DocTokenizzato(NamedTuple):
    doc_id: str
    ids: np.ndarray  # int32 [N]
    offsets: np.ndarray  # int32 [N, 2]
    esclusi: np.ndarray  # bool [N]
    sha_testo: str
    n_caratteri: int


class CacheDocumenti:
    """Tokenizzazione dei documenti: una volta per documento (LRU + ``.npz`` su disco)."""

    def __init__(
        self,
        tokenizer,
        *,
        estrazioni: str | Path | None = None,
        cache_dir: str | Path | None = None,
        max_in_memoria: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.estrazioni = percorso_estrazioni(estrazioni)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_in_memoria = max_in_memoria
        self._lru: OrderedDict[str, DocTokenizzato] = OrderedDict()
        self.n_tokenizzazioni = 0
        self.n_letture_disco = 0

    @staticmethod
    def etichetta_tokenizer(tokenizer) -> str:
        nome = str(getattr(tokenizer, "name_or_path", "") or type(tokenizer).__name__)
        return re.sub(r"[^A-Za-z0-9._-]+", "_", nome)

    def testo(self, doc_id: str) -> str:
        return leggi_testo(doc_id, self.estrazioni)

    def get(self, doc_id: str) -> DocTokenizzato:
        if doc_id in self._lru:
            self._lru.move_to_end(doc_id)
            return self._lru[doc_id]
        testo = self.testo(doc_id)
        sha = sha256_testo(testo)
        doc = self._da_disco(doc_id, sha, len(testo))
        if doc is None:
            ids, off = tokenizza_documento(self.tokenizer, testo)
            doc = DocTokenizzato(
                doc_id, ids, off, maschera_token_esclusi(testo, off), sha, len(testo)
            )
            self.n_tokenizzazioni += 1
            self._a_disco(doc)
        self._lru[doc_id] = doc
        while len(self._lru) > self.max_in_memoria:
            self._lru.popitem(last=False)
        return doc

    def _file(self, doc_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self.etichetta_tokenizer(self.tokenizer) / f"{doc_id}.npz"

    def _da_disco(self, doc_id: str, sha: str, n_car: int) -> DocTokenizzato | None:
        f = self._file(doc_id)
        if f is None or not f.is_file():
            return None
        try:
            with np.load(f, allow_pickle=False) as z:
                if str(z["sha_testo"]) != sha:
                    return None
                self.n_letture_disco += 1
                return DocTokenizzato(doc_id, z["ids"], z["offsets"], z["esclusi"], sha, n_car)
        except (OSError, ValueError, KeyError):
            return None

    def _a_disco(self, doc: DocTokenizzato) -> None:
        f = self._file(doc.doc_id)
        if f is None:
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            ids=doc.ids,
            offsets=doc.offsets,
            esclusi=doc.esclusi,
            sha_testo=np.array(doc.sha_testo),
        )
        tmp.replace(f)


# ---------------------------------------------------------------------------
# mappa caratteri -> token
# ---------------------------------------------------------------------------


def span_in_token(offsets: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    """Intervallo di token ``[i, j)`` che copre i caratteri ``[a, b)``; ``None`` se vuoto."""
    if b <= a or len(offsets) == 0:
        return None
    # scalari dello stesso dtype degli offset: con un int Python numpy converte l'intero array
    t = offsets.dtype.type
    i = int(np.searchsorted(offsets[:, 1], t(a), side="right"))  # primo token con fine > a
    j = int(np.searchsorted(offsets[:, 0], t(b), side="left"))  # token con inizio < b: 0..j-1
    if i >= j or i >= len(offsets):
        return None
    return i, j


def span_in_caratteri(offsets: np.ndarray, i: int, j: int) -> tuple[int, int]:
    """Caratteri ``[inizio, fine)`` dei token ``[i, j)`` (dal primo all'ultimo)."""
    return int(offsets[i, 0]), int(offsets[j - 1, 1])


def normalizza_spazi(s: str) -> str:
    return _SPAZI.sub(" ", s).strip()


def coincide(testo: str, offsets: np.ndarray, span_tok: tuple[int, int], risposta: str) -> bool:
    """Il testo coperto dai token dello span contiene ``risposta`` (a meno degli spazi)."""
    a, b = span_in_caratteri(offsets, *span_tok)
    return normalizza_spazi(risposta) in normalizza_spazi(testo[a:b])


# ---------------------------------------------------------------------------
# domande
# ---------------------------------------------------------------------------


def split_dei_documenti(documenti_csv: str | Path | None = None) -> dict[str, str]:
    """``doc_id -> split`` da ``data/splits/documents.csv``."""
    if documenti_csv is None:
        from ar.paths import cartella_dati

        documenti_csv = cartella_dati() / "splits" / "documents.csv"
    with Path(documenti_csv).open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r["split"] for r in csv.DictReader(f)}


def leggi_jsonl(percorso: str | Path) -> list[dict]:
    with Path(percorso).open(encoding="utf-8") as f:
        return [json.loads(r) for r in f if r.strip()]


def carica_domande(
    percorsi: str | Path | Iterable[str | Path],
    split: str = "train",
    *,
    documenti_csv: str | Path | None = None,
    scarti: dict | None = None,
) -> list[dict]:
    """Domande dai jsonl indicati, solo quelle di documenti dello ``split`` richiesto.

    Si scartano: documenti non nello split (``documents.csv``), tipi non ammessi, ``qid``
    duplicati (il primo vince), record senza span. ``scarti`` (se dato) si riempie dei conteggi.
    """
    if isinstance(percorsi, str | Path):
        percorsi = [percorsi]
    di = split_dei_documenti(documenti_csv)
    visti: set[str] = set()
    out: list[dict] = []
    conta = {
        "lette": 0,
        "fuori_split": 0,
        "tipo": 0,
        "duplicate": 0,
        "senza_span": 0,
        "tenute": 0,
    }
    for p in percorsi:
        for r in leggi_jsonl(p):
            conta["lette"] += 1
            if di.get(r["doc_id"]) != split:
                conta["fuori_split"] += 1
            elif r.get("type") not in TIPI_AMMESSI:
                conta["tipo"] += 1
            elif r["qid"] in visti:
                conta["duplicate"] += 1
            elif not r.get("answer_char_spans"):
                conta["senza_span"] += 1
            else:
                visti.add(r["qid"])
                out.append(r)
    conta["tenute"] = len(out)
    if scarti is not None:
        scarti.update(conta)
    return out


def verifica_disgiunzione(
    domande_per_split: dict[str, Iterable[dict]],
    documenti_csv: str | Path | None = None,
    *,
    controlla_gruppi: bool = True,
) -> dict[str, set[str]]:
    """Controllo di disgiunzione train/dev/test (usato dai test e prima di ogni training).

    ``domande_per_split``: ``{"train": [...], "dev": [...], "test": [...]}`` (chiavi libere).
    Verifica che (1) ogni documento di ``domande_per_split[s]`` abbia ``split == s`` in
    ``documents.csv`` (e, se la domanda ha un campo ``split``, che coincida); (2) gli insiemi di
    ``doc_id`` siano a due a due disgiunti; (3) se ``controlla_gruppi``, nessun gruppo
    (emittente/quasi-duplicato) compaia in due split diversi tra i documenti coinvolti.
    Solleva ``ValueError`` con l'elenco dei problemi; restituisce ``{split: {doc_id}}``.
    """
    if documenti_csv is None:
        from ar.paths import cartella_dati

        documenti_csv = cartella_dati() / "splits" / "documents.csv"
    with Path(documenti_csv).open(encoding="utf-8", newline="") as f:
        righe = {r["doc_id"]: r for r in csv.DictReader(f)}
    problemi: list[str] = []
    insiemi: dict[str, set[str]] = {}
    for nome, domande in domande_per_split.items():
        docs: set[str] = set()
        for q in domande:
            d = q["doc_id"]
            docs.add(d)
            if "split" in q and q["split"] not in (None, nome):
                problemi.append(f"{q.get('qid')}: campo split={q['split']} in '{nome}'")
        insiemi[nome] = docs
        for d in sorted(docs):
            if d not in righe:
                problemi.append(f"{d}: non e' in documents.csv ('{nome}')")
            elif righe[d]["split"] != nome:
                problemi.append(f"{d}: split {righe[d]['split']} in '{nome}'")
    nomi = list(insiemi)
    for i, x in enumerate(nomi):
        for y in nomi[i + 1 :]:
            comuni = insiemi[x] & insiemi[y]
            if comuni:
                problemi.append(f"doc_id in comune tra '{x}' e '{y}': {sorted(comuni)[:5]}")
    if controlla_gruppi:
        gruppi: dict[str, set[str]] = {}
        for nome, docs in insiemi.items():
            for d in docs:
                if d in righe and righe[d].get("ruolo") == "principale":
                    gruppi.setdefault(righe[d]["gruppo"], set()).add(nome)
        for g, nomi_g in sorted(gruppi.items()):
            if len(nomi_g) > 1:
                problemi.append(f"gruppo {g} in piu' insiemi: {sorted(nomi_g)}")
    if problemi:
        raise ValueError("disgiunzione violata:\n" + "\n".join(problemi))
    return insiemi


# ---------------------------------------------------------------------------
# codifica della domanda
# ---------------------------------------------------------------------------


def _codifica(tokenizer, q: str, template: str, max_token: int) -> tuple[np.ndarray, int, bool]:
    testo = template.format(q=q)
    prefisso = template.index("{q}")  # i caratteri prima della domanda (template)
    enc = tokenizer(testo, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(enc["input_ids"], dtype=np.int32)
    off = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    troncata = len(ids) > max_token
    ids = ids[:max_token]
    off = off[:max_token]
    # primo token che finisce dopo il template: il BPE puo' fondere lo spazio con la prima parola
    inizio = int(np.searchsorted(off[:, 1], prefisso, side="right")) if len(off) else 0
    inizio = min(inizio, max(len(ids) - 1, 0))
    return ids, inizio, troncata


def codifica_domanda(
    tokenizer, q: str, template: str = TEMPLATE_DOMANDA, max_token: int = MAX_TOKEN_DOMANDA
) -> tuple[np.ndarray, int]:
    """``(ids int32 [n], inizio)``: la domanda col template, al massimo ``max_token`` token.

    ``inizio`` e' l'indice del primo token della domanda vera e propria: i token del template
    (``ids[:inizio]``) servono al contesto ma non entrano nel punteggio.
    """
    ids, inizio, _ = _codifica(tokenizer, q, template, max_token)
    return ids, inizio


def conta_troncate(
    tokenizer,
    domande: Iterable[dict],
    template: str = TEMPLATE_DOMANDA,
    max_token: int = MAX_TOKEN_DOMANDA,
) -> dict:
    """Quante domande superano ``max_token`` e lunghezza media in token (template compreso)."""
    n = tr = tot = 0
    for d in domande:
        enc = tokenizer(template.format(q=d["question"]), add_special_tokens=False)
        L = len(enc["input_ids"])
        n += 1
        tot += min(L, max_token)
        tr += max_token < L
    return {"n": n, "troncate": tr, "quota": (tr / n) if n else 0.0, "media_token": tot / max(n, 1)}


# ---------------------------------------------------------------------------
# contesti
# ---------------------------------------------------------------------------


class DomandaTrain(NamedTuple):
    """Una domanda in un contesto. ``span`` e ``span_header`` sono in token DEL RITAGLIO."""

    qid: str
    testo: str
    span: tuple[int, int]
    tipo: str
    lingua: str
    span_header: tuple[int, int] | None = None


@dataclass
class ContestoTrain:
    doc_id: str
    finestra: tuple[int, int]  # caratteri nel documento
    inizio_token: int  # offset del ritaglio nel documento (token)
    ids: np.ndarray  # int32 [T]
    esclusi: np.ndarray  # bool [T]
    domande: list[DomandaTrain] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)


def _seme(seed: int, epoca: int, doc_id: str, finestra: tuple[int, int]) -> int:
    h = hashlib.sha256(f"{seed}:{epoca}:{doc_id}:{finestra[0]}-{finestra[1]}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def _uniforme(seed: int, epoca: int, *chiave) -> float:
    """Numero in [0, 1) deterministico in ``(seed, epoca, chiave)`` (nessun random globale)."""
    msg = ":".join(str(x) for x in (seed, epoca, *chiave))
    return int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8], "little") / 2**64


def intestazione_char(q: dict) -> tuple[int, int] | None:
    """Span in caratteri dell'intestazione di tabella, ``None`` se assente.

    Record v2: ``header_char_spans[0]`` se non vuoto. Record vecchi: ``answer_char_spans[1]`` solo
    per ``type == "tabella"``. Gli altri salti di un multihop NON sono intestazioni.
    """
    hc = q.get("header_char_spans")
    if hc:
        return int(hc[0][0]), int(hc[0][1])
    spans = q.get("answer_char_spans") or []
    if q.get("type") == "tabella" and len(spans) > 1:
        return int(spans[1][0]), int(spans[1][1])
    return None


def _primo_base(basi: list[list[str]]) -> dict[str, int]:
    """``doc_id -> indice della prima base che lo contiene``."""
    primo: dict[str, int] = {}
    for k, base in enumerate(basi):
        for d in base:
            primo.setdefault(d, k)
    return primo


def costruisci_contesti(
    domande: list[dict],
    tokenizer,
    *,
    token_contesto: int = TOKEN_CONTESTO,
    seed: int = 0,
    epoca: int = 0,
    estrazioni: str | Path | None = None,
    cache: CacheDocumenti | None = None,
    cache_dir: str | Path | None = None,
    includi_multihop: bool = False,
    frazione_alt: float = 0.0,
) -> tuple[list[ContestoTrain], dict]:
    """Raggruppa le domande per ``(doc_id, finestra)`` e ritaglia un contesto per gruppo.

    Il ritaglio e' contiguo, di ``token_contesto`` token (tutto il documento se piu' corto),
    contiene l'intera ``finestra`` della domanda e ha un offset casuale uniforme tra quelli
    ammessi, deterministico in ``(seed, epoca, doc_id, finestra)`` (non dipende dall'ordine).
    Le domande il cui testo coperto dai token non coincide con ``answer_text`` si ESCLUDONO e si
    contano in ``statistiche``. Restituisce ``(contesti, statistiche)`` ordinati per
    ``(doc_id, finestra)``.

    Opzioni v2: ``includi_multihop=False`` esclude le ``multihop2`` (contate in
    ``esclusi_multihop``); con ``True`` la risposta e' ``hop_spans[0]`` e gli altri salti sono
    ignorati (multi-span: lavoro futuro). ``frazione_alt``: con probabilita' ``frazione_alt``
    (deterministica in ``seed, epoca, qid``) una domanda con ``question_alt`` usa il testo e la
    lingua alternativi (``n_query_alt``). Con i default il risultato e' quello di sempre.
    """
    if not 0.0 <= frazione_alt <= 1.0:
        raise ValueError(f"frazione_alt fuori da [0, 1]: {frazione_alt}")
    if cache is None:
        cache = CacheDocumenti(tokenizer, estrazioni=estrazioni, cache_dir=cache_dir)
    gruppi: dict[tuple[str, int, int], list[dict]] = {}
    for q in domande:
        fa, fb = q["finestra"]
        gruppi.setdefault((q["doc_id"], int(fa), int(fb)), []).append(q)

    st = {
        "n_domande_in": len(domande),
        "n_domande": 0,
        "n_contesti": 0,
        "esclusi_span_non_coincide": 0,  # testo[span] != answer_text (dato)
        "esclusi_token_non_coincide": 0,  # i token dello span non coprono answer_text
        "esclusi_fuori_ritaglio": 0,
        "esclusi_span_vuoto": 0,
        "header_fuori_ritaglio": 0,
        "contesti_senza_domande": 0,
        "token_contesti": 0,
        "esclusi_multihop": 0,  # multihop2 con includi_multihop=False
        "n_query_alt": 0,  # domande tenute con question_alt come query
    }
    contesti: list[ContestoTrain] = []
    lunghezze_finestra: list[int] = []
    for (doc_id, fa, fb), qs in sorted(gruppi.items()):
        doc = cache.get(doc_id)
        testo = cache.testo(doc_id)
        N = len(doc.ids)
        T = min(token_contesto, N)
        fw = span_in_token(doc.offsets, fa, fb)
        if fw is None:
            st["esclusi_span_vuoto"] += len(qs)
            continue
        lunghezze_finestra.append(fw[1] - fw[0])
        lo = max(0, fw[1] - T)
        hi = min(fw[0], N - T)
        if lo > hi:  # finestra piu' lunga del ritaglio: ancorata all'inizio della finestra
            lo = hi = min(max(fw[0], 0), N - T)
        rng = np.random.default_rng(_seme(seed, epoca, doc_id, (fa, fb)))
        inizio = int(rng.integers(lo, hi + 1))

        tenute: list[DomandaTrain] = []
        for q in qs:
            spans = q["answer_char_spans"]
            if q.get("type") == "multihop2":
                if not includi_multihop:
                    st["esclusi_multihop"] += 1
                    continue
                # primo salto: il multi-span vero e' lavoro futuro, gli altri salti si ignorano
                a, b = (q.get("hop_spans") or spans)[0]
            else:
                a, b = spans[0]
            if normalizza_spazi(q["answer_text"]) != normalizza_spazi(testo[a:b]):
                st["esclusi_span_non_coincide"] += 1
                continue
            s = span_in_token(doc.offsets, a, b)
            if s is None:
                st["esclusi_span_vuoto"] += 1
                continue
            if not coincide(testo, doc.offsets, s, q["answer_text"]):
                st["esclusi_token_non_coincide"] += 1
                continue
            if s[0] < inizio or s[1] > inizio + T:
                st["esclusi_fuori_ritaglio"] += 1
                continue
            sh = None
            hs = intestazione_char(q)
            if hs is not None:
                h = span_in_token(doc.offsets, *hs)
                if h is not None and h[0] >= inizio and h[1] <= inizio + T:
                    sh = (h[0] - inizio, h[1] - inizio)
                else:
                    st["header_fuori_ritaglio"] += 1
            testo_q, lingua_q = q["question"], q.get("lingua", "")
            alt = q.get("question_alt") or ""
            if (
                frazione_alt > 0.0
                and alt.strip()
                and _uniforme(seed, epoca, "alt", q["qid"]) < frazione_alt
            ):
                testo_q, lingua_q = alt, q.get("lingua_alt") or q.get("lingua", "")
                st["n_query_alt"] += 1
            tenute.append(
                DomandaTrain(
                    q["qid"],
                    testo_q,
                    (s[0] - inizio, s[1] - inizio),
                    q["type"],
                    lingua_q,
                    sh,
                )
            )
        if not tenute:
            st["contesti_senza_domande"] += 1
            continue
        contesti.append(
            ContestoTrain(
                doc_id,
                (fa, fb),
                inizio,
                doc.ids[inizio : inizio + T].copy(),
                doc.esclusi[inizio : inizio + T].copy(),
                tenute,
            )
        )
        st["n_domande"] += len(tenute)
    st["n_contesti"] = len(contesti)
    st["token_contesti"] = int(sum(len(c) for c in contesti))
    st["lunghezza_media_contesto"] = st["token_contesti"] / max(len(contesti), 1)
    st["domande_per_contesto"] = st["n_domande"] / max(len(contesti), 1)
    st["finestra_media_token"] = float(np.mean(lunghezze_finestra)) if lunghezze_finestra else 0.0
    st["quota_token_esclusi"] = (
        float(np.mean(np.concatenate([c.esclusi for c in contesti]))) if contesti else 0.0
    )
    st["n_esclusi_totali"] = st["n_domande_in"] - st["n_domande"]
    return contesti, st


# ---------------------------------------------------------------------------
# dataset e batch
# ---------------------------------------------------------------------------


@dataclass
class Batch:
    contesti: list[ContestoTrain]

    @property
    def n_domande(self) -> int:
        return sum(len(c.domande) for c in self.contesti)


class DatasetTrain:
    """Domande di training -> contesti per epoca -> batch di B contesti (ordine deterministico)."""

    def __init__(
        self,
        domande: list[dict],
        tokenizer,
        *,
        token_contesto: int = TOKEN_CONTESTO,
        seed: int = 0,
        template: str = TEMPLATE_DOMANDA,
        max_token_domanda: int = MAX_TOKEN_DOMANDA,
        estrazioni: str | Path | None = None,
        cache_dir: str | Path | None = None,
        includi_multihop: bool = False,
        frazione_alt: float = 0.0,
        basi: list[list[str]] | None = None,
    ) -> None:
        self.includi_multihop = includi_multihop
        self.frazione_alt = frazione_alt
        self.basi = [list(b) for b in basi] if basi is not None else None
        self.domande = domande
        self.tokenizer = tokenizer
        self.token_contesto = token_contesto
        self.seed = seed
        self.template = template
        self.max_token_domanda = max_token_domanda
        self.cache = CacheDocumenti(tokenizer, estrazioni=estrazioni, cache_dir=cache_dir)
        self._per_epoca: dict[int, tuple[list[ContestoTrain], dict]] = {}
        self._codifiche: dict[str, tuple[np.ndarray, int]] = {}
        self._troncate: dict | None = None

    def contesti(self, epoca: int = 0) -> list[ContestoTrain]:
        """I contesti dell'epoca (ritagli diversi per epoca, stessi gruppi). Si tiene l'ultima."""
        if epoca not in self._per_epoca:
            self._per_epoca = {}  # un'epoca alla volta in memoria
            self._per_epoca[epoca] = costruisci_contesti(
                self.domande,
                self.tokenizer,
                token_contesto=self.token_contesto,
                seed=self.seed,
                epoca=epoca,
                cache=self.cache,
                includi_multihop=self.includi_multihop,
                frazione_alt=self.frazione_alt,
            )
        return self._per_epoca[epoca][0]

    def statistiche(self, epoca: int = 0) -> dict:
        self.contesti(epoca)
        st = dict(self._per_epoca[epoca][1])
        if self._troncate is None:
            self._troncate = conta_troncate(
                self.tokenizer, self.domande, self.template, self.max_token_domanda
            )
        st["domanda_token_media"] = self._troncate["media_token"]
        st["domande_troncate"] = self._troncate["troncate"]
        st["quota_domande_troncate"] = self._troncate["quota"]
        return st

    def __len__(self) -> int:
        return len(self.contesti(0))

    def codifica(self, testo_domanda: str) -> tuple[np.ndarray, int]:
        """``codifica_domanda`` con il template/max del dataset (con cache per testo)."""
        if testo_domanda not in self._codifiche:
            self._codifiche[testo_domanda] = codifica_domanda(
                self.tokenizer, testo_domanda, self.template, self.max_token_domanda
            )
        return self._codifiche[testo_domanda]

    def statistiche_batch(
        self,
        epoca: int = 0,
        batch_contesti: int = 1,
        basi: list[list[str]] | None = None,
    ) -> dict:
        """Quota di contesti "per base" e doppioni di documento nei batch di ``batches``.

        ``basi``: le basi con cui valutare i batch (default: quelle del dataset). Con
        ``basi`` dato si valutano anche i batch casuali (dataset senza ``basi``) sulle stesse
        basi: e' la linea di base per confrontare la quota. ``quota_stessa_base`` e' ``None``
        se non ci sono basi.
        """
        b = basi if basi is not None else self.basi
        lotti = list(self.batches(epoca, batch_contesti))
        doppi = sum(1 for x in lotti if len({c.doc_id for c in x.contesti}) < len(x.contesti))
        return {
            "n_batch": len(lotti),
            "batch_con_doppio_documento": doppi,
            "quota_stessa_base": quota_stessa_base(lotti, b) if b is not None else None,
        }

    def batches(
        self, epoca: int = 0, batch_contesti: int = 1, *, scarta_ultimo_incompleto: bool = False
    ) -> Iterator[Batch]:
        """Batch di ``batch_contesti`` contesti, mescolati e deterministici in (seed, epoca).

        Dentro un batch non ci sono due contesti dello stesso documento (finche' ce ne sono
        altri): un altro ritaglio dello stesso documento puo' contenere la risposta e non
        e' un negativo valido per la InfoNCE tra contesti.

        Con ``basi`` (vedi :func:`_ordine_per_basi`) i batch partono da una base e stanno
        nella stessa base quando possibile; senza ``basi`` l'ordine e' quello casuale di sempre.
        """
        c = self.contesti(epoca)
        if self.basi is not None:
            for scelti in _ordine_per_basi(
                c, self.basi, batch_contesti, self.seed, epoca, scarta_ultimo_incompleto
            ):
                yield Batch([c[k] for k in scelti])
            return
        ordine = np.random.default_rng(_seme(self.seed, epoca, "ordine", (0, 0))).permutation(
            len(c)
        )
        resto = [int(k) for k in ordine]
        while resto:
            if scarta_ultimo_incompleto and len(resto) < batch_contesti:
                return
            scelti: list[int] = []
            docs: set[str] = set()
            # un documento per batch (piu' ritagli dello stesso documento sarebbero falsi
            # negativi l'uno per l'altro nella InfoNCE tra contesti); se non si puo', si ripete
            for k in resto:
                if len(scelti) == batch_contesti:
                    break
                if c[k].doc_id not in docs:
                    scelti.append(k)
                    docs.add(c[k].doc_id)
            for k in resto:
                if len(scelti) == batch_contesti:
                    break
                if k not in scelti:
                    scelti.append(k)
            presi = set(scelti)
            resto = [k for k in resto if k not in presi]
            if scarta_ultimo_incompleto and len(scelti) < batch_contesti:
                return
            yield Batch([c[k] for k in scelti])


def percorsi_train_default() -> list[Path]:
    """I due blocchi p3l2 (``data/synth/train-p3-luna-blocco{1,2}``)."""
    from ar.paths import cartella_dati

    base = cartella_dati() / "synth"
    return [base / f"train-p3-luna-blocco{k}" / f"train-p3-luna-blocco{k}.jsonl" for k in (1, 2)]


def make_dataset(
    cfg,
    *,
    tokenizer=None,
    percorsi: Iterable[str | Path] | None = None,
    split: str = "train",
    token_contesto: int | None = None,
    estrazioni: str | Path | None = None,
    cache_dir: str | Path | None = None,
    documenti_csv: str | Path | None = None,
    limite_domande: int | None = None,
    domande: list[dict] | None = None,
    includi_multihop: bool = False,
    frazione_alt: float = 0.0,
    basi: list[list[str]] | None = None,
) -> DatasetTrain:
    """Dataset di training da una config risolta (``ar.config.load``).

    ``cfg.train.seed`` e ``cfg.train.teacher.length_tokens['short']`` (8192) danno seed e
    lunghezza del contesto; ``cfg.search.query`` il template e il tetto di token della
    domanda; ``cfg.backbone.model``/``revision`` il tokenizer (solo cache locale HF, se non
    passato). ``percorsi`` di default: i due blocchi p3l2. Controlla la disgiunzione con
    dev/test prima di restituire (solleva ``ValueError``).

    Opzioni v2: ``domande`` (al posto di ``percorsi``, es. da :func:`leggi_domande_v2`: non
    passa da :func:`carica_domande`, ma la disgiunzione con ``split`` si controlla lo stesso);
    ``includi_multihop``, ``frazione_alt``, ``basi``: vedi :class:`DatasetTrain`.
    """
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.backbone.model, revision=cfg.backbone.revision or None, local_files_only=True
        )
    if cache_dir is None:
        from ar.paths import cartella_dati

        cache_dir = cartella_dati() / "cache_token"
    if domande is not None:
        if percorsi is not None:
            raise ValueError("domande e percorsi sono alternativi")
        domande = list(domande)
    else:
        percorsi = list(percorsi) if percorsi is not None else percorsi_train_default()
        domande = carica_domande(percorsi, split, documenti_csv=documenti_csv)
    verifica_disgiunzione({split: domande}, documenti_csv)
    if limite_domande:
        domande = domande[:limite_domande]
    lunghezze = cfg.train.teacher.length_tokens
    T = token_contesto or int(lunghezze["short"])
    q = cfg.search.query
    return DatasetTrain(
        domande,
        tokenizer,
        token_contesto=T,
        seed=cfg.train.seed,
        template=q.template,
        max_token_domanda=q.max_vectors,
        estrazioni=estrazioni,
        cache_dir=cache_dir,
        includi_multihop=includi_multihop,
        frazione_alt=frazione_alt,
        basi=basi,
    )


# ---------------------------------------------------------------------------
# dataset v2: basi, duplicati nelle basi, lettura
# ---------------------------------------------------------------------------


def carica_basi(
    percorso: str | Path,
    split: str = "train",
    regimi: Iterable[str] | str | None = None,
) -> list[list[str]]:
    """``doc_ids`` delle basi di ``split`` in ``basi.json``, nell'ordine del file.

    ``regimi``: i regimi da tenere, IN ORDINE DI PRIORITA' (es. ``("difficile", "tipica")``); ``None`` = tutti tranne
    ``"grande"`` (la base che contiene tutto lo split).
    """
    per_split = json.loads(Path(percorso).read_text("utf-8"))["per_split"]
    if split not in per_split:
        raise ValueError(f"split '{split}' non presente in {percorso}")
    if isinstance(regimi, str):
        regimi = (regimi,)
    ammessi = set(regimi) if regimi is not None else None
    priorita = {r: i for i, r in enumerate(regimi)} if regimi is not None else {}
    scelte: list[tuple[int, int, list[str]]] = []
    for n, b in enumerate(per_split[split]):
        regime = b.get("regime")
        if ammessi is None:
            if regime in REGIMI_ESCLUSI_DEFAULT:
                continue
        elif regime not in ammessi:
            continue
        scelte.append((priorita.get(regime, 0), n, [str(d) for d in b["doc_ids"]]))
    # con regimi espliciti l'ordine dei regimi dato e' la priorita' (ogni documento sta nel gruppo
    # della PRIMA base che lo contiene: ("difficile", "tipica") lascia le basi difficili ai documenti
    # che ne fanno parte e le tipiche solo agli altri); a parita' di regime, ordine del file
    scelte.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in scelte]


def _ordine_per_basi(
    contesti: list[ContestoTrain],
    basi: list[list[str]],
    batch_contesti: int,
    seed: int,
    epoca: int,
    scarta_ultimo_incompleto: bool,
) -> list[list[int]]:
    """Indici dei contesti, batch per batch: ogni batch parte da una base.

    Un contesto sta nel gruppo della PRIMA base che contiene il suo documento; un documento in
    nessuna base e' un gruppo da un contesto solo (non "condivide" niente con nessuno). Ogni
    batch: si sceglie un gruppo con probabilita' proporzionale ai contesti rimasti e se ne
    prendono fino a ``batch_contesti`` di documenti distinti; se non bastano si completa con
    altri gruppi (prima documenti distinti, poi, solo se non ci sono alternative, documenti gia'
    nel batch). Ogni contesto esce una volta sola. Deterministico in ``(seed, epoca)``.
    """
    n_basi = len(basi)
    primo = _primo_base(basi)
    gruppo = [primo.get(c.doc_id, n_basi + i) for i, c in enumerate(contesti)]
    perm = np.random.default_rng(_seme(seed, epoca, "basi-ordine", (0, 0))).permutation(
        len(contesti)
    )
    coda: dict[int, list[int]] = {}
    for k in perm:
        coda.setdefault(gruppo[int(k)], []).append(int(k))
    rng = np.random.default_rng(_seme(seed, epoca, "basi-scelta", (0, 0)))
    rimasti = len(contesti)
    out: list[list[int]] = []
    while rimasti > 0:
        if scarta_ultimo_incompleto and rimasti < batch_contesti:
            break
        chiavi = sorted(coda)
        pesi = np.array([len(coda[g]) for g in chiavi], dtype=float)
        g = chiavi[int(rng.choice(len(chiavi), p=pesi / pesi.sum()))]
        altri = sorted((h for h in chiavi if h != g), key=lambda h: (-len(coda[h]), h))
        scelti: list[int] = []
        presi: set[int] = set()
        docs: set[str] = set()
        # 1) gruppo scelto, documenti distinti; 2) altri gruppi, distinti; 3) senza vincolo
        passate = [(g, True), *((h, True) for h in altri), (g, False), *((h, False) for h in altri)]
        for h, distinti in passate:
            for k in coda[h]:
                if len(scelti) == batch_contesti:
                    break
                if k in presi or (distinti and contesti[k].doc_id in docs):
                    continue
                scelti.append(k)
                presi.add(k)
                docs.add(contesti[k].doc_id)
            if len(scelti) == batch_contesti:
                break
        for h in {gruppo[k] for k in presi}:
            coda[h] = [k for k in coda[h] if k not in presi]
            if not coda[h]:
                del coda[h]
        rimasti -= len(scelti)
        out.append(scelti)
    return out


def quota_stessa_base(lotti: Iterable[Batch], basi: list[list[str]]) -> float:
    """Quota media, sui batch, dei contesti nella stessa base del primo contesto del batch.

    Base di un contesto = la prima base che contiene il suo documento. Se il primo contesto
    non sta in nessuna base il batch conta 0. Media sui batch non vuoti (0.0 se nessuno).
    """
    primo = _primo_base(basi)
    quote: list[float] = []
    for b in lotti:
        if not b.contesti:
            continue
        base0 = primo.get(b.contesti[0].doc_id)
        if base0 is None:
            quote.append(0.0)
            continue
        quote.append(sum(primo.get(c.doc_id) == base0 for c in b.contesti) / len(b.contesti))
    return float(np.mean(quote)) if quote else 0.0


def filtra_duplicati_in_base(
    domande: list[dict],
    basi: list[list[str]],
    estrazioni: str | Path | None = None,
    min_car: int = 40,
) -> tuple[list[dict], dict]:
    """Scarta le domande la cui risposta compare in un ALTRO documento della stessa base.

    Risposta = ``answer_text`` normalizzato (:func:`normalizza_spazi`, minuscolo), se lunga
    almeno ``min_car`` caratteri. Si scarta se e' sottostringa del testo normalizzato di un
    documento ``e != doc`` che sta in una base che contiene anche ``doc``: nella InfoNCE tra
    documenti sarebbe un falso negativo. Il confronto e' per sottostringa, quindi scarta anche
    una risposta che contiene una frase ripetuta. Ogni documento si normalizza una volta sola.
    NOTA: passando la base ``grande`` (tutto lo split) ogni documento diventa vicino di ogni
    altro: usare le stesse basi del dataset (``carica_basi``, senza ``grande``).
    Ritorna ``(domande_tenute, statistiche)``; ``esempi`` elenca fino a 20 scarti
    ``{qid, doc_id, trovato_in}``.
    """
    vicini: dict[str, set[str]] = {}
    for base in basi:
        membri = set(base)
        for d in membri:
            vicini.setdefault(d, set()).update(membri - {d})
    st = {
        "n_domande_in": len(domande),
        "candidate": 0,  # risposta >= min_car caratteri e documento in almeno una base
        "senza_vicini": 0,  # documento in nessuna base: nessun controllo possibile
        "documenti_senza_testo": 0,
    }
    # documento in cui cercare -> [(indice della domanda, risposta normalizzata)]
    da_cercare: dict[str, list[tuple[int, str]]] = {}
    for i, q in enumerate(domande):
        risposta = normalizza_spazi(q["answer_text"])
        if len(risposta) < min_car:
            continue
        st["candidate"] += 1
        altri = vicini.get(q["doc_id"])
        if not altri:
            st["senza_vicini"] += 1
            continue
        for e in altri:
            da_cercare.setdefault(e, []).append((i, risposta.lower()))
    scartate: dict[int, str] = {}  # indice domanda -> documento in cui la risposta compare
    for e in sorted(da_cercare):
        try:
            testo = normalizza_spazi(leggi_testo(e, estrazioni)).lower()
        except FileNotFoundError:
            st["documenti_senza_testo"] += 1
            continue
        # prefiltro (condizione necessaria, nessun falso negativo): se la risposta e' sottostringa
        # del testo, i suoi token interni (tutti interi, spazi normalizzati) sono consecutivi nel
        # testo; quindi i primi K token interni devono stare fra gli K-grammi del testo. K=8: con
        # K piccolo quasi ogni risposta passa (l'italiano ripete le sequenze brevi).
        K = 8
        mot = testo.split(" ")
        kgrammi = set(zip(*(mot[j:] for j in range(K)), strict=False))
        for i, risposta in da_cercare[e]:
            if i in scartate:
                continue
            parole = risposta.split(" ")
            if len(parole) >= K + 2 and tuple(parole[1 : K + 1]) not in kgrammi:
                continue
            if risposta in testo:
                scartate[i] = e
    tenute = [q for i, q in enumerate(domande) if i not in scartate]
    st["scartate"] = len(scartate)
    st["n_domande_out"] = len(tenute)
    st["esempi"] = [
        {"qid": domande[i]["qid"], "doc_id": domande[i]["doc_id"], "trovato_in": e}
        for i, e in sorted(scartate.items())[:20]
    ]
    return tenute, st


def _chiave_campione(seed: int, qid: str) -> str:
    return hashlib.sha256(f"{seed}:p3:{qid}".encode()).hexdigest()


def leggi_domande_v2(
    percorsi_v2: list[str | Path],
    valide: str | Path | None = None,
    percorsi_p3: list[str | Path] | None = None,
    quota_p3: float = 0.15,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """Domande di training dal dataset v2, con filtro di validita' e campione di p3 vecchie.

    * ``percorsi_v2``: jsonl v2. Si scartano i ``qid`` duplicati (il primo vince), i tipi fuori
      da ``TIPI_V2``, i record senza span.
    * ``valide``: jsonl di ``scripts/valida_v2.py`` (una riga per ``qid``, con ``qualita``). Tiene
      solo ``qualita.risponde == "si"`` e ``qualita.ambigua != "si"``. Senza giudizio (riga
      assente o ``qualita`` non dict) si scarta e si conta. ``None``: nessun filtro di validita'.
    * ``percorsi_p3``: jsonl delle domande vecchie (tipi di ``TIPI_AMMESSI``). Se ne tiene un
      campione deterministico (ordine ``sha256(seed, qid)``) di ``round(n_v2 * q / (1 - q))``
      con ``q = quota_p3`` (tutte, se sono meno). Le p3 non hanno ``question_alt`` ne' giudizi.

    NON controlla la disgiunzione train/dev/test: va fatta a valle (``make_dataset(domande=...)``
    la fa con ``verifica_disgiunzione``). Ritorna ``(domande, statistiche)``: prima le v2 tenute,
    poi le p3 campionate.
    """
    if not 0.0 <= quota_p3 < 1.0:
        raise ValueError(f"quota_p3 fuori da [0, 1): {quota_p3}")
    giudizi: dict[str, dict] | None = None
    if valide is not None:
        giudizi = {}
        for r in leggi_jsonl(valide):
            giudizi.setdefault(r["qid"], r)
    st = {
        "n_v2_in": 0,
        "duplicate": 0,
        "tipo": 0,
        "senza_span": 0,
        "scartate_senza_giudizio": 0,
        "scartate_non_valide": 0,
    }
    visti: set[str] = set()
    v2: list[dict] = []
    for p in percorsi_v2:
        for r in leggi_jsonl(p):
            st["n_v2_in"] += 1
            if r["qid"] in visti:
                st["duplicate"] += 1
                continue
            if r.get("type") not in TIPI_V2:
                st["tipo"] += 1
                continue
            if not r.get("answer_char_spans"):
                st["senza_span"] += 1
                continue
            if giudizi is not None:
                qualita = (giudizi.get(r["qid"]) or {}).get("qualita")
                if not isinstance(qualita, dict):
                    st["scartate_senza_giudizio"] += 1
                    continue
                if qualita.get("risponde") != "si" or qualita.get("ambigua") == "si":
                    st["scartate_non_valide"] += 1
                    continue
            visti.add(r["qid"])
            v2.append(r)
    p3_tutte: list[dict] = []
    st["n_p3_in"] = 0
    for p in percorsi_p3 or []:
        for r in leggi_jsonl(p):
            st["n_p3_in"] += 1
            if r.get("type") not in TIPI_AMMESSI or not r.get("answer_char_spans"):
                continue
            if r["qid"] in visti:
                continue
            visti.add(r["qid"])
            p3_tutte.append(r)
    n_richieste = int(round(len(v2) * quota_p3 / (1.0 - quota_p3))) if quota_p3 > 0 else 0
    campione = sorted(p3_tutte, key=lambda r: _chiave_campione(seed, r["qid"]))[:n_richieste]
    out = v2 + campione
    st.update(
        n_v2_tenute=len(v2),
        n_p3_disponibili=len(p3_tutte),
        n_p3_richieste=n_richieste,
        n_p3=len(campione),
        n_domande=len(out),
        quota_p3_effettiva=len(campione) / len(out) if out else 0.0,
    )
    return out, st
