#!/usr/bin/env python
"""Prepara una sorgente di LegalBench-RAG per la valutazione: testo semplice, niente PDF, solo CPU.

Legge ``data/externo/legalbench-rag/`` in SOLA LETTURA: il benchmark e il corpus sono dati non
fidati, non si esegue nulla da li'. Scrive ``<out>/`` (default ``data/esterno-preparato/<sorgente>``):

* ``estratti/<doc_id>/text.txt``: testo di OGNI documento della sorgente, anche senza domande
  (sono distrattori). Il testo si legge con newline universali (``\\r\\n`` -> ``\\n``) e si scrive
  come bytes UTF-8, senza altra traduzione: ``ar.train.data.leggi_testo`` restituisce la stessa
  stringa (verificato per ogni documento, ``n_round_trip_ok`` nel riepilogo).
* ``estratti/<doc_id>/blocks.parquet``: colonne int64 ``char_start``/``char_end``. Blocchi = paragrafi
  separati da una o piu' righe vuote; un paragrafo sopra 1500 caratteri si spezza ai fine riga; un
  testo senza righe vuote si raggruppa a fine riga fino a ~400 caratteri. Ogni blocco e' rifinito
  ai suoi bordi non vuoti. Sostituisce il layout dei PDF.
* ``domande.jsonl``: una riga per domanda tenuta (campi di ``eval_rapida``: qid, doc_id, type,
  lingua, question, answer_char_spans, answer_text, header_text, split).
* ``riepilogo_preparazione.json``: conteggi, scarti per motivo, verifiche degli span.

``doc_id`` = primi 16 caratteri esadecimali di sha1 del NOME DEL BENCHMARK (es. ``privacy_qa/Fiverr.txt``),
non del nome su disco. Il file si cerca prima con il nome del benchmark; se non c'e', con il percorso
della mappa ``mappa_nomi.json`` (chiave ``corpus/<nome del benchmark>``, valore: percorso su disco).

Verifica: per ogni snippet dello stesso file del primo, ``testo[inizio:fine]`` (newline universali)
deve coincidere con ``answer`` dopo ``" ".join(s.split())``. Se il PRIMO snippet non coincide si
scarta la domanda; se coincide solo sul testo grezzo (con ``\\r\\n``) il motivo e'
``offset_su_testo_grezzo`` (non si rimappano gli offset in silenzio). Gli snippet secondari che non
coincidono restano in ``answer_char_spans``, come nel benchmark: si contano e si elencano i loro qid.

Campionamento (``--max-domande N``, ``--seme``): dopo la verifica, cosi' il campione e' fatto solo di
domande usabili. qid = ``lbr-<sorgente>-<indice 0-based nel benchmark>``; l'ordine originale resta.

Due sorgenti non legalbench, stessa uscita (``estratti/``, ``domande.jsonl``, ``riepilogo_preparazione.json``):

* ``qasper`` (AllenAI, CC BY 4.0): split di validazione (dev) di ``qasper-train-dev-v0.3.tgz`` letto in
  memoria. Testo del documento = titolo, abstract, poi i paragrafi di tutte le sezioni, senza nomi di
  sezione, uniti da una riga vuota. Span oro = paragrafi di evidenza testuale (le voci ``FLOAT SELECTED``
  sono scartate). Un'annotazione per domanda: la prima non ``unanswerable`` con evidenza testuale.
* ``financebench`` (Patronus AI, dichiarata CC BY-NC 4.0): 150 domande su 84 PDF SEC. Il testo si estrae
  con il parser del progetto (``ar.ingest.extract.extract_pdf`` con ``PyMuPdfLayout``) in un sottoprocesso
  per PDF, con la stessa logica di ripetizione dopo crash di ``scripts/extract_corpus.py``. Blocchi:
  quelli di layout del progetto. Span oro = ricerca di sottostringa con spazi ignorati (NFKC, minuscole),
  con la pagina dichiarata cercata per prima.

I dati esterni scaricati stanno in ``data/externo/qasper/`` e ``data/externo/financebench/`` con
``SHA256SUMS``, controllato a ogni preparazione. Mai ``extractall``, mai codice dei repository.

Uso (CPU; -I perche' legge dati non fidati):
    .venv/Scripts/python.exe -I -X utf8 scripts/prepara_esterno.py --sorgente privacy_qa
    .venv/Scripts/python.exe -I -X utf8 scripts/prepara_esterno.py --sorgente cuad --max-domande 300
    .venv/Scripts/python.exe -I -X utf8 scripts/prepara_esterno.py --sorgente qasper --max-domande 20
    .venv/Scripts/python.exe -I -X utf8 scripts/prepara_esterno.py --sorgente financebench --workers 8
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

ESTERNO = RADICE / "data" / "externo" / "legalbench-rag"
SORGENTI_LEGALBENCH = ("cuad", "maud", "contractnli", "privacy_qa")
SORGENTI_NUOVE = ("qasper", "financebench")
SORGENTI = SORGENTI_LEGALBENCH + SORGENTI_NUOVE
PARAGRAFO_MAX = 1500  # caratteri: un paragrafo piu' lungo si spezza ai fine riga
GRUPPO_RIGHE = 400  # caratteri: target del raggruppamento se il testo non ha righe vuote

# motivo di scarto della domanda, per l'esito del PRIMO snippet
MOTIVO_PRIMO = {
    "span_non_valido": "span_non_valido",
    "risposta_vuota": "risposta_vuota",
    "non_verificato": "primo_snippet_non_verificato",
    "offset_su_testo_grezzo": "offset_su_testo_grezzo",
}


# ---------------------------------------------------------------------------
# utilita' di testo e di percorso (funzioni pure o di sola lettura)
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    """Confronto degli span: spazi bianchi ridotti a uno, come nella specifica."""
    return " ".join(s.split())


def _norm_risposta(x) -> str:
    return _norm(x) if isinstance(x, str) else ""


def doc_id_da_nome(nome: str) -> str:
    """Primi 16 caratteri esadecimali di sha1 del nome del benchmark (es. ``cuad/xxx.txt``)."""
    return hashlib.sha1(nome.encode("utf-8")).hexdigest()[:16]


def _span_valido(span) -> tuple[int, int] | None:
    """``(inizio, fine)`` se ``span`` e' una coppia di interi con 0 <= inizio < fine, altrimenti None."""
    if not isinstance(span, list) or len(span) != 2:
        return None
    a, b = span
    if type(a) is not int or type(b) is not int:  # esclude bool e float
        return None
    if not 0 <= a < b:
        return None
    return a, b


def _e_file(p: Path) -> bool:
    try:
        return p.is_file()
    except (OSError, ValueError):  # nomi non validi su Windows, NUL nel percorso
        return False


def _risolto(p: Path) -> Path | None:
    try:
        return p.resolve()
    except (OSError, ValueError):
        return None


def _dentro(p: Path, radice: Path) -> bool:
    """``p`` (risolto) sta sotto ``radice``: il benchmark e la mappa non sono di fiducia."""
    rp, rr = _risolto(p), _risolto(radice)
    if rp is None or rr is None:
        return False
    try:
        rp.relative_to(rr)
        return True
    except ValueError:
        return False


def _leggi_normale(p: Path) -> str:
    """Newline universali: ``\\r\\n`` e ``\\r`` diventano ``\\n``. Gli offset del benchmark vanno su questo."""
    with p.open(encoding="utf-8", errors="replace", newline=None) as f:
        return f.read()


def _leggi_grezzo(p: Path) -> str:
    """Testo con ``\\r\\n`` intatti: serve solo a diagnosticare gli offset sfasati."""
    with p.open(encoding="utf-8", errors="replace", newline="") as f:
        return f.read()


def carica_mappa(root: Path) -> dict[str, str]:
    p = root / "mappa_nomi.json"
    if not _e_file(p):
        return {}
    m = json.loads(p.read_text("utf-8"))
    return {k: v for k, v in m.items() if isinstance(k, str) and isinstance(v, str)}


def carica_benchmark(root: Path, sorgente: str) -> list:
    p = root / "benchmarks" / f"{sorgente}.json"
    dati = json.loads(p.read_text("utf-8"))
    if not isinstance(dati, dict) or not isinstance(dati.get("tests"), list):
        raise ValueError(f"{p}: formato inatteso (serve {{'tests': [...]}})")
    return dati["tests"]


def universo_documenti(root: Path, sorgente: str, mappa: dict[str, str]) -> dict[str, Path]:
    """``{nome del benchmark: percorso su disco}`` per ogni ``.txt`` della sorgente.

    Il nome viene dalla mappa (chiave ``corpus/<nome>`` il cui valore e' il file su disco); un file
    senza voce nella mappa usa il proprio nome: ``<sorgente>/<nome su disco>``.
    """
    cartella = root / "corpus" / sorgente
    rev: dict[str, str] = {}
    for chiave, valore in mappa.items():
        if chiave.startswith(f"corpus/{sorgente}/"):
            rev.setdefault(valore, chiave[len("corpus/") :])
    out: dict[str, Path] = {}
    for p in sorted(cartella.iterdir()):
        if not (_e_file(p) and p.suffix == ".txt"):
            continue
        rel = p.relative_to(root).as_posix()
        nome = rev.get(rel, f"{sorgente}/{p.name}")
        if nome in out:
            raise RuntimeError(f"due file su disco con lo stesso nome del benchmark: {nome}")
        out[nome] = p
    return out


# ---------------------------------------------------------------------------
# blocchi: paragrafi, spezzati e rifiniti (solo testo non vuoto)
# ---------------------------------------------------------------------------


def _spezza_riga(testo: str, s: int, e: int) -> list[tuple[int, int]]:
    """Una riga sopra il limite si spezza preferendo uno spazio nella seconda meta' del limite."""
    out: list[tuple[int, int]] = []
    while e - s > PARAGRAFO_MAX:
        taglio = testo.rfind(" ", s + PARAGRAFO_MAX // 2, s + PARAGRAFO_MAX)
        if taglio <= s:
            taglio = s + PARAGRAFO_MAX
        out.append((s, taglio))
        s = taglio
    out.append((s, e))
    return out


def _spezza_gruppo(testo: str, righe: list[tuple[int, int, bool]], g: list[int]) -> list[tuple[int, int]]:
    """Un gruppo di righe (inizio, fine, vuota) sopra il limite si spezza ai fine riga."""
    s0, e0 = righe[g[0]][0], righe[g[-1]][1]
    if e0 - s0 <= PARAGRAFO_MAX:
        return [(s0, e0)]
    out: list[tuple[int, int]] = []
    inizio = None
    fine_prec = None
    for k in g:
        ls, le, _ = righe[k]
        if le - ls > PARAGRAFO_MAX:  # riga troppo lunga: si spezza dentro la riga
            if inizio is not None:
                out.append((inizio, fine_prec))
                inizio = None
            out.extend(_spezza_riga(testo, ls, le))
            continue
        if inizio is None:
            inizio, fine_prec = ls, le
            continue
        if le - inizio > PARAGRAFO_MAX:
            out.append((inizio, fine_prec))
            inizio = ls
        fine_prec = le
    if inizio is not None:
        out.append((inizio, fine_prec))
    return out


def _rifinisci(testo: str, s: int, e: int) -> tuple[int, int] | None:
    """Bordi non vuoti di ``testo[s:e]``; None se non c'e' testo."""
    seg = testo[s:e]
    a = s + (len(seg) - len(seg.lstrip()))
    b = e - (len(seg) - len(seg.rstrip()))
    return (a, b) if b > a else None


def spezza_blocchi(testo: str) -> list[tuple[int, int]]:
    """``[(char_start, char_end)]`` dei blocchi di ``testo`` (newline gia' universali).

    Si divide SOLO su ``\\n`` (non con ``splitlines``, che spezza anche su form feed e U+2028).
    """
    segmenti = testo.split("\n")
    if testo.endswith("\n"):  # l'ultimo elemento e' solo la fine dell'ultima riga, non una riga
        segmenti = segmenti[:-1]
    righe: list[tuple[int, int, bool]] = []
    pos = 0
    for s in segmenti:
        righe.append((pos, pos + len(s), not s.strip()))
        pos += len(s) + 1
    gruppi: list[list[int]] = []
    if any(vuota for _, _, vuota in righe):  # paragrafi: righe non vuote tra righe vuote
        corrente: list[int] = []
        for k, (_, _, vuota) in enumerate(righe):
            if vuota:
                if corrente:
                    gruppi.append(corrente)
                    corrente = []
            else:
                corrente.append(k)
        if corrente:
            gruppi.append(corrente)
    else:  # nessuna riga vuota: fine riga raggruppate a ~GRUPPO_RIGHE caratteri
        corrente = []
        for k in range(len(righe)):
            if corrente and righe[k][1] - righe[corrente[0]][0] > GRUPPO_RIGHE:
                gruppi.append(corrente)
                corrente = []
            corrente.append(k)
        if corrente:
            gruppi.append(corrente)
    out: list[tuple[int, int]] = []
    for g in gruppi:
        for s, e in _spezza_gruppo(testo, righe, g):
            r = _rifinisci(testo, s, e)
            if r is not None:
                out.append(r)
    return out


def verifica_blocchi(testo: str, blocchi: list[tuple[int, int]]) -> None:
    """Blocchi ordinati, non sovrapposti, dentro il testo, ciascuno con testo non vuoto."""
    prec = 0
    for a, b in blocchi:
        if not (prec <= a < b <= len(testo)) or not testo[a:b].strip():
            raise RuntimeError(f"blocco non valido [{a},{b}) dopo {prec} (lunghezza testo {len(testo)})")
        prec = b


def scrivi_blocchi(p: Path, blocchi: list[tuple[int, int]]) -> None:
    """Parquet con schema esplicito: un documento senza blocchi produce comunque un file valido."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("char_start", pa.int64()), ("char_end", pa.int64())])
    tab = pa.Table.from_arrays(
        [
            pa.array([a for a, _ in blocchi], type=pa.int64()),
            pa.array([b for _, b in blocchi], type=pa.int64()),
        ],
        schema=schema,
    )
    pq.write_table(tab, str(p))


# ---------------------------------------------------------------------------
# domande: risoluzione del file, verifica degli span, scarti
# ---------------------------------------------------------------------------


class Preparatore:
    """Stato della preparazione di una sorgente: file risolti, testi, conteggi."""

    def __init__(self, root: Path, sorgente: str, mappa: dict[str, str], universo: dict[str, Path]):
        self.root = root
        self.sorgente = sorgente
        self.mappa = mappa
        self.universo = universo
        self.cartella = root / "corpus" / sorgente
        self.per_percorso = {p.resolve(): nome for nome, p in universo.items()}
        self.testi = {nome: _leggi_normale(p) for nome, p in universo.items()}
        self._grezzi: dict[str, str] = {}
        self._risolti: dict[str, tuple[str, str | None]] = {}
        self.scarti: collections.Counter = collections.Counter()
        self.conta_snip: collections.Counter = collections.Counter()
        self.altro_file = 0
        self.secondari_ko: list[str] = []  # qid di domande con snippet secondari non verificati

    def risolvi(self, file_path) -> tuple[str, str | None]:
        """``(esito, nome)``: esito ``ok``, ``file_mancante`` o ``file_fuori_sorgente``."""
        if not isinstance(file_path, str) or not file_path:
            return "file_mancante", None
        if file_path in self._risolti:
            return self._risolti[file_path]
        esito: tuple[str, str | None] = ("file_mancante", None)
        candidati = [self.root / "corpus" / file_path]
        voce = self.mappa.get(f"corpus/{file_path}")
        if voce:
            candidati.append(self.root / voce)
        for c in candidati:
            if not _e_file(c):
                continue
            if not _dentro(c, self.cartella):
                esito = ("file_fuori_sorgente", None)
            else:
                rc = _risolto(c)
                nome = self.per_percorso.get(rc) if rc is not None else None
                esito = ("ok", nome) if nome is not None else ("file_mancante", None)
            break
        self._risolti[file_path] = esito
        return esito

    def _grezzo(self, nome: str) -> str:
        if nome not in self._grezzi:
            self._grezzi[nome] = _leggi_grezzo(self.universo[nome])
        return self._grezzi[nome]

    def esito_span(self, nome: str, span, risposta: str) -> str:
        """``ok``, ``offset_su_testo_grezzo``, ``non_verificato``, ``risposta_vuota``, ``span_non_valido``."""
        ab = _span_valido(span)
        if ab is None:
            return "span_non_valido"
        if not risposta:
            return "risposta_vuota"
        a, b = ab
        testo = self.testi[nome]
        if b <= len(testo) and _norm(testo[a:b]) == risposta:
            return "ok"
        grezzo = self._grezzo(nome)
        if b <= len(grezzo) and _norm(grezzo[a:b]) == risposta:
            return "offset_su_testo_grezzo"
        return "non_verificato"

    def _scarto(self, motivo: str) -> None:
        self.scarti[motivo] += 1
        return None

    def elabora(self, i: int, q) -> dict | None:
        """Riga della domanda ``i`` del benchmark, o None se scartata (il motivo va in ``scarti``)."""
        if not isinstance(q, dict):
            return self._scarto("query_non_valida")
        testo_q = q.get("query")
        snip = q.get("snippets")
        if not isinstance(snip, list) or not snip:
            return self._scarto("nessuno_snippet")
        if not isinstance(testo_q, str) or not testo_q.strip():
            return self._scarto("query_non_valida")
        primo = snip[0]
        if not isinstance(primo, dict):
            return self._scarto("snippet_non_valido")
        esito, nome = self.risolvi(primo.get("file_path"))
        if esito != "ok":
            return self._scarto(esito)
        esito_p = self.esito_span(nome, primo.get("span"), _norm_risposta(primo.get("answer")))
        self.conta_snip[esito_p] += 1
        spans: list[list[int]] = []
        if esito_p in ("ok", "offset_su_testo_grezzo", "non_verificato"):  # span valido per costruzione
            spans.append(list(_span_valido(primo.get("span"))))
        n_stesso = 1
        n_ko = 0
        for s in snip[1:]:
            if not isinstance(s, dict):
                self.conta_snip["snippet_non_valido"] += 1
                continue
            if s.get("file_path") != primo.get("file_path"):
                esito_s_file, nome_s = self.risolvi(s.get("file_path"))
                if esito_s_file != "ok" or nome_s != nome:
                    self.altro_file += 1
                    continue
            n_stesso += 1
            esito_s = self.esito_span(nome, s.get("span"), _norm_risposta(s.get("answer")))
            self.conta_snip[esito_s] += 1
            if esito_s != "span_non_valido":
                spans.append(list(_span_valido(s.get("span"))))
            if esito_s != "ok":
                n_ko += 1
        if esito_p != "ok":
            return self._scarto(MOTIVO_PRIMO.get(esito_p, esito_p))
        qid = f"lbr-{self.sorgente}-{i}"
        if n_ko:
            self.secondari_ko.append(qid)
        return {
            "qid": qid,
            "doc_id": doc_id_da_nome(nome),
            "type": f"lbr_{self.sorgente}",
            "lingua": "en",
            "question": testo_q,
            "answer_char_spans": spans,
            "answer_text": primo.get("answer"),
            "header_text": "",
            "n_snippet_totali": len(snip),
            "n_snippet_stesso_file": n_stesso,
            "n_snippet_non_verificati": n_ko,
            "file_path": nome,
            "split": "esterno",
        }


# ---------------------------------------------------------------------------
# QASPER e FinanceBench: origine diversa, stessa uscita di LegalBench
# ---------------------------------------------------------------------------

ESTERNO_QASPER = RADICE / "data" / "externo" / "qasper"
ESTERNO_FINANCEBENCH = RADICE / "data" / "externo" / "financebench"
QASPER_TGZ = "qasper-train-dev-v0.3.tgz"  # split di validazione (dev); il test non si usa (vedi README)
QASPER_MEMBRO = "qasper-dev-v0.3.json"
QASPER_ORIGINE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
FB_DOMANDE = "financebench_open_source.jsonl"
FB_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"  # commit di patronus-ai/financebench scaricato
MAX_OCCORRENZE = 200  # occorrenze esaminate per una evidenza (le evidenze corte possono ripetersi)
TIMEOUT_PDF_MIN_S = 3600  # come scripts/extract_corpus.timeout_documento
PAGINA_MARKER_RE = re.compile(r"\[\[pagina (\d+)\]\]\n")  # marcatore di pagina di ar.ingest.extract
LICENZE = {
    "qasper": {
        "licenza": "CC BY 4.0",
        "origine": QASPER_ORIGINE,
        "fonti_verificate": [
            "https://huggingface.co/datasets/allenai/qasper (YAML: license: cc-by-4.0; copia in data/externo/qasper/README-huggingface-dataset-card.md)",
            "https://allenai.org/data/qasper (risponde 302 verso https://huggingface.co/datasets/allenai/qasper: stessa licenza)",
        ],
        "verificata_il": "2026-11-27",
    },
    "financebench": {
        "licenza": (
            "CC BY-NC 4.0 dichiarata solo sul dataset card Hugging Face; il repo GitHub non ha un file "
            "LICENSE e l'API GitHub riporta license null (da confermare col titolare)"
        ),
        "origine": f"https://github.com/patronus-ai/financebench (commit {FB_COMMIT})",
        "fonti_verificate": [
            "https://huggingface.co/datasets/PatronusAI/financebench (YAML: license: cc-by-nc-4.0)",
            "https://github.com/patronus-ai/financebench (nessun LICENSE; API: license null)",
        ],
        "verificata_il": "2026-11-27",
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blocco in iter(lambda: f.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()


def verifica_sha256sums(cartella: Path) -> int:
    """Controlla ``SHA256SUMS`` (righe ``<sha256>  <percorso relativo>``): restituisce i file verificati."""
    n = 0
    for riga in (cartella / "SHA256SUMS").read_text("utf-8").splitlines():
        if not riga.strip():
            continue
        atteso, rel = riga.split("  ", 1)
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            raise RuntimeError(f"percorso non ammesso in SHA256SUMS: {rel}")
        p = cartella / rel
        if not p.is_file():
            raise RuntimeError(f"{rel}: elencato in SHA256SUMS ma assente")
        if sha256_file(p) != atteso:
            raise RuntimeError(f"{rel}: SHA256 diverso da SHA256SUMS")
        n += 1
    if n == 0:
        raise RuntimeError(f"{cartella}/SHA256SUMS vuoto")
    return n


def norm_contam(s: str) -> str:
    """Solo caratteri alfanumerici, NFKC e minuscole: per i controlli di contaminazione."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def hash_iniziali(testo: str, n: int = 2000) -> str | None:
    """SHA-256 dei primi ``n`` caratteri alfanumerici (marcatori di pagina esclusi), None se il testo e' corto."""
    s = norm_contam(PAGINA_MARKER_RE.sub(" ", testo[:12000]))
    if len(s) < n:
        return None
    return hashlib.sha256(s[:n].encode("utf-8")).hexdigest()


def mappa_ricerca(testo: str, spazi: str = "rimuovi") -> tuple[str, list[int]]:
    """Chiave di ricerca di ``testo`` e, per ogni suo carattere, l'offset nel testo originale.

    ``spazi="rimuovi"``: nessuno spazio bianco. ``spazi="uno"``: ogni sequenza di spazi diventa un solo
    spazio. In entrambi i casi NFKC e minuscole per carattere; i caratteri la cui forma normalizzata
    contiene spazi seguono la stessa regola.
    """
    out: list[str] = []
    idx: list[int] = []
    cache: dict[str, str] = {}
    ultimo_spazio = False
    for i, c in enumerate(testo):
        if c.isspace():
            if spazi == "rimuovi" or ultimo_spazio:
                continue
            out.append(" ")
            idx.append(i)
            ultimo_spazio = True
            continue
        ultimo_spazio = False
        n = cache.get(c)
        if n is None:
            n = unicodedata.normalize("NFKC", c).casefold()
            cache[c] = n
        for x in n:
            if x.isspace():
                if spazi == "rimuovi" or (out and out[-1] == " "):
                    continue
                x = " "
            out.append(x)
            idx.append(i)
    return "".join(out), idx


def localizza_in_testo(
    mappa: tuple[str, list[int]],
    evidenza: str,
    spazi: str,
    starts: list[int],
    nums: list[int],
    pagina_attesa: int | None = None,
) -> dict | None:
    """Prima occorrenza di ``evidenza`` nel testo (chiave normalizzata), con la pagina attesa se c'e'.

    ``starts``/``nums``: inizio di ogni marcatore di pagina e il suo numero (vuoti se il testo non ne ha).
    Restituisce ``{span, pagina, n_occorrenze, lunghezza_chiave}`` o None.
    """
    chiave, idx = mappa
    ke = mappa_ricerca(evidenza.strip(), spazi)[0]
    if not ke:
        return None
    occ: list[int] = []
    pos = chiave.find(ke)
    while pos >= 0 and len(occ) < MAX_OCCORRENZE:
        occ.append(pos)
        pos = chiave.find(ke, pos + 1)
    if not occ:
        return None

    def pagina_di(p: int) -> int | None:
        k = bisect.bisect_right(starts, idx[p]) - 1
        return nums[k] if k >= 0 else None

    scelta = occ[0]
    if pagina_attesa is not None:
        for p in occ:
            if pagina_di(p) == pagina_attesa:
                scelta = p
                break
    a = idx[scelta]
    b = idx[scelta + len(ke) - 1] + 1
    return {"span": [a, b], "pagina": pagina_di(scelta), "n_occorrenze": len(occ), "lunghezza_chiave": len(ke)}


def _pulisci_parte(s) -> str:
    if not isinstance(s, str):
        return ""
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def costruisci_testo_qasper(paper: dict) -> tuple[str, list[tuple[str, int, int]]]:
    """Titolo, abstract, poi i paragrafi di tutte le sezioni (senza nomi di sezione), uniti da una riga vuota.

    Restituisce il testo e ``[(paragrafo, inizio, fine)]`` con gli offset di ogni parte nel testo.
    """
    parti = [_pulisci_parte(paper.get("title")), _pulisci_parte(paper.get("abstract"))]
    for sezione in paper.get("full_text") or []:
        for par in sezione.get("paragraphs") or []:
            parti.append(_pulisci_parte(par))
    testo = ""
    posizioni: list[tuple[str, int, int]] = []
    for p in (p for p in parti if p):
        if testo:
            testo += "\n\n"
        a = len(testo)
        testo += p
        posizioni.append((p, a, len(testo)))
    return testo, posizioni


def evidenze_testuali(evidence) -> list[str]:
    """Evidenze di paragrafo: senza vuote, senza ``FLOAT SELECTED`` (figure e tabelle), senza doppioni."""
    out: list[str] = []
    visti: set[str] = set()
    for e in evidence or []:
        if not isinstance(e, str):
            continue
        t = e.strip()
        if not t or t.startswith("FLOAT SELECTED") or t in visti:
            continue
        visti.add(t)
        out.append(t)
    return out


def scegli_annotazione_qasper(answers: list) -> tuple[dict | None, str | None]:
    """Prima annotazione non ``unanswerable`` con evidenza testuale; altrimenti ``(None, motivo)``."""
    if not answers:
        return None, "senza_annotazioni"
    tutte_unanswerable = True
    ha_evidenza_grezza = False
    solo_float = True
    for an in answers:
        a = an.get("answer") or {}
        unans = bool(a.get("unanswerable"))
        if not unans:
            tutte_unanswerable = False
        grezze = [e for e in (a.get("evidence") or []) if isinstance(e, str) and e.strip()]
        if grezze:
            ha_evidenza_grezza = True
            if any(not e.strip().startswith("FLOAT SELECTED") for e in grezze):
                solo_float = False
        if not unans and evidenze_testuali(a.get("evidence")):
            return an, None
    if tutte_unanswerable:
        return None, "unanswerable"
    if ha_evidenza_grezza and solo_float:
        return None, "solo_figure_tabelle"
    return None, "senza_evidenza_testuale"


def risposta_qasper(a: dict) -> tuple[str, str]:
    """``(testo della risposta, tipo)``: tipo ``libera``, ``estrattiva``, ``si_no`` o ``vuota``."""
    libera = a.get("free_form_answer")
    if isinstance(libera, str) and libera.strip():
        return libera.strip(), "libera"
    spans = [s.strip() for s in (a.get("extractive_spans") or []) if isinstance(s, str) and s.strip()]
    if spans:
        return " ; ".join(spans), "estrattiva"
    if a.get("yes_no") is True:
        return "yes", "si_no"
    if a.get("yes_no") is False:
        return "no", "si_no"
    return "", "vuota"


def carica_qasper_dev(cartella: Path) -> dict:
    """Il file dev dal tarball, letto in memoria: nessuna estrazione su disco, nessun codice eseguito."""
    with tarfile.open(cartella / QASPER_TGZ, "r:gz") as tar:
        info = tar.getmember(QASPER_MEMBRO)
        if not info.isreg():
            raise RuntimeError(f"{QASPER_MEMBRO} non e' un file regolare nel tarball")
        dati = json.loads(tar.extractfile(info).read().decode("utf-8"))
    if not isinstance(dati, dict):
        raise ValueError(f"{QASPER_MEMBRO}: formato inatteso (serve un oggetto per articolo)")
    return dati


def prepara_qasper(
    cartella: Path, out: Path, *, max_domande: int = 0, seme: int = 0, dati_root: Path | None = None,
    budget_synth_s: float | None = None,
) -> dict:
    """Prepara QASPER (dev) in ``out``: documenti, domande, riepilogo. Restituisce il riepilogo."""
    t0 = time.perf_counter()
    verifica_sha256sums(cartella)
    dati = carica_qasper_dev(cartella)
    documenti: list[dict] = []
    scarti: collections.Counter = collections.Counter()
    evidenze = collections.Counter()
    qid_secondari: list[str] = []
    ammesse: list[dict] = []
    n_domande = 0
    for pid, paper in dati.items():
        testo, posizioni = costruisci_testo_qasper(paper)
        nome = f"qasper/{pid}"
        doc_id = doc_id_da_nome(nome)
        titolo = _pulisci_parte(paper.get("title")) or nome
        documenti.append(
            {"doc_id": doc_id, "nome": nome, "titolo": titolo, "testo": testo, "blocchi": spezza_blocchi(testo)}
        )
        mappa = mappa_ricerca(testo)
        esatto: dict[str, tuple[int, int]] = {}
        norm: dict[str, tuple[int, int]] = {}
        for p, a, b in posizioni:
            esatto.setdefault(p, (a, b))
            norm.setdefault(mappa_ricerca(p)[0], (a, b))
        for q in paper.get("qas") or []:
            n_domande += 1
            testo_q = q.get("question")
            if not isinstance(testo_q, str) or not testo_q.strip():
                scarti["domanda_non_valida"] += 1
                continue
            ann, motivo = scegli_annotazione_qasper(q.get("answers") or [])
            if ann is None:
                scarti[motivo] += 1
                continue
            a = ann["answer"]
            evs = evidenze_testuali(a.get("evidence"))
            spans: list[list[int]] = []
            n_ko = 0
            for k, ev in enumerate(evs):
                chiave_ev = mappa_ricerca(ev)[0]
                if ev in esatto:
                    span, modo = list(esatto[ev]), "paragrafo"
                elif chiave_ev and chiave_ev in norm:
                    span, modo = list(norm[chiave_ev]), "paragrafo_normalizzato"
                else:
                    r = localizza_in_testo(mappa, ev, "rimuovi", [], [])
                    span, modo = (r["span"] if r else None), "sottostringa"
                evidenze["esaminate"] += 1
                if span is None:
                    evidenze["non_trovate"] += 1
                    if k == 0:
                        break  # la prima evidenza deve esistere: come LegalBench
                    n_ko += 1
                    continue
                evidenze[f"trovate_{modo}"] += 1
                spans.append(span)
            if not spans:
                scarti["evidenza_non_trovata"] += 1
                continue
            if n_ko:
                qid_secondari.append(f"qasper-{q.get('question_id')}")
            risposta, tipo = risposta_qasper(a)
            ammesse.append(
                {
                    "qid": f"qasper-{q.get('question_id')}",
                    "doc_id": doc_id,
                    "type": "qasper",
                    "lingua": "en",
                    "question": testo_q.strip(),
                    "answer_char_spans": spans,
                    "answer_text": risposta,
                    "answer_tipo": tipo,
                    "header_text": "",
                    "n_snippet_totali": len(evs),
                    "n_snippet_stesso_file": len(spans) + n_ko,
                    "n_snippet_non_verificati": n_ko,
                    "file_path": nome,
                    "split": "esterno",
                }
            )
    return _riepiloga_e_scrivi(
        "qasper", out, documenti, ammesse, scarti, evidenze, qid_secondari,
        n_domande=n_domande, max_domande=max_domande, seme=seme, t0=t0,
        dati_root=dati_root, extra={"split": "dev (validazione) di qasper-train-dev-v0.3"},
        budget_synth_s=budget_synth_s,
    )


def pdf_fb_path(cartella: Path, nome: str) -> Path:
    return cartella / "pdfs" / f"{nome}.pdf"


def estrazione_pdf_child(pdf: Path, doc_id: str, titolo: str, out: Path) -> int:
    """Modo nascosto: estrae UN PDF con il parser del progetto e scrive ``out/<doc_id>/``.

    Lanciato con ``-I`` da ``estrai_pdf_isolato``: un crash di MuPDF cade solo qui. Il testo si scrive
    come bytes UTF-8 (nessuna traduzione di newline); i blocchi come ``blocks.parquet`` del progetto.
    """
    from ar.ingest.extract import (
        BLOCK_COLUMNS,
        PyMuPdfLayout,
        blocks_as_dicts,
        extract_pdf,
        validate_extraction,
    )

    _aggiungi_scripts_al_path()
    from extract_corpus import scrivi_parquet

    saltate = sorted(int(x) for x in os.environ.get("AR_PAGINE_SENZA_TABELLE", "").split(",") if x.strip())
    layout = PyMuPdfLayout(pagine_senza_tabelle=saltate, sentinella=os.environ.get("AR_SENTINELLA") or None)
    doc = extract_pdf(pdf, layout, lang="en", title=titolo)
    if doc.doc_id != doc_id:
        raise SystemExit(f"doc_id atteso {doc_id}, estratto {doc.doc_id}: PDF diverso")
    controllo = validate_extraction(doc)
    cartella = out / doc_id
    cartella.mkdir(parents=True, exist_ok=True)
    (cartella / "text.txt").write_bytes(doc.text.encode("utf-8"))
    scrivi_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, cartella / "blocks.parquet")
    riga = {
        "esito": "ok" if controllo["valido"] else "DA RIVEDERE",
        "pagine": doc.n_pages,
        "blocchi": controllo["blocchi"],
        "blocchi_di_testo": controllo["blocchi_di_testo"],
        "problemi": len(controllo["problemi"]),
        "caratteri": len(doc.text),
        "contiene_CR": "\r" in doc.text,
        "pagine_senza_tabelle": saltate,
    }
    print("@@" + json.dumps(riga, ensure_ascii=False), flush=True)
    return 0


def _aggiungi_scripts_al_path() -> None:
    if str(RADICE / "scripts") not in sys.path:
        sys.path.insert(0, str(RADICE / "scripts"))


def estrai_pdf_isolato(pdf: Path, doc_id: str, titolo: str, out: Path) -> dict:
    """Un sottoprocesso ``-I`` per PDF, con ripetizione dopo crash nativo come ``extract_corpus``."""
    _aggiungi_scripts_al_path()
    import pymupdf
    from extract_corpus import CRASH_NATIVI, MAX_RITENTATIVI, pagina_in_crash, timeout_documento

    with pymupdf.open(pdf) as d:
        pagine = d.page_count
    tetto = timeout_documento({"pagine": pagine}) if pagine else TIMEOUT_PDF_MIN_S
    saltate: list[int] = []
    esito: dict = {"esito": "CRASH (nessun tentativo)"}
    with tempfile.TemporaryDirectory(prefix="prep-sentinella-") as tmp:
        sentinella = Path(tmp) / "pagina.txt"
        for _ in range(MAX_RITENTATIVI):
            env = {
                **os.environ,
                "AR_SENTINELLA": str(sentinella),
                "AR_PAGINE_SENZA_TABELLE": ",".join(map(str, saltate)),
            }
            sentinella.unlink(missing_ok=True)
            cmd = [
                sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()),
                "--estrai-pdf", str(pdf), "--doc-id", doc_id, "--titolo", titolo, "--out", str(out),
            ]
            try:
                r = subprocess.run(
                    cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=tetto, check=False, env=env,
                )
            except subprocess.TimeoutExpired:
                return {"esito": f"timeout ({tetto} s)", "pagine_senza_tabelle_provate": saltate}
            for linea in reversed(r.stdout.splitlines()):
                if linea.startswith("@@"):
                    return json.loads(linea[2:])
            esito = {
                "esito": f"CRASH (uscita {r.returncode})",
                "stderr_coda": r.stderr[-400:],
                "pagine_senza_tabelle_provate": saltate,
            }
            pagina = pagina_in_crash(sentinella)
            if r.returncode not in CRASH_NATIVI or pagina is None or pagina in saltate:
                break
            saltate.append(pagina)
    return esito


def riga_da_cache(cache: Path, sha: str, doc_id: str) -> dict | None:
    """Riga di estrazione dalla cache ``cache/<doc_id>/`` se valida (stesso SHA-256, esito ok), altrimenti None."""
    c = cache / doc_id
    rf = c / "riga.json"
    if not rf.is_file():
        return None
    try:
        r = json.loads(rf.read_text("utf-8"))
    except ValueError:
        return None
    if (
        r.get("sha256") == sha
        and r.get("esito") == "ok"
        and (c / "text.txt").is_file()
        and (c / "blocks.parquet").is_file()
    ):
        return r
    return None


def estrai_con_cache(pdf: Path, sha: str, doc_id: str, titolo: str, cache: Path) -> dict:
    """Riga di estrazione di un PDF: dalla cache ``cache/<doc_id>/`` se valida per lo stesso SHA-256."""
    valida = riga_da_cache(cache, sha, doc_id)
    if valida is not None:
        return valida
    c = cache / doc_id
    rf = c / "riga.json"
    if c.exists():
        shutil.rmtree(c)
    cache.mkdir(parents=True, exist_ok=True)
    r = estrai_pdf_isolato(pdf, doc_id, titolo, cache)
    if r.get("contiene_CR") and r.get("esito") == "ok":
        r["esito"] = "testo_con_CR_non_ricostruibile"
    r = {**r, "doc_id": doc_id, "sha256": sha, "nome_pdf": pdf.name}
    c.mkdir(parents=True, exist_ok=True)
    rf.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    return r


def verifica_blocchi_parquet(testo: str, p: Path) -> int:
    """Blocchi di testo (``char_start >= 0``) di un ``blocks.parquet``: ordinati, dentro il testo, non vuoti."""
    import pyarrow.parquet as pq

    tab = pq.read_table(str(p), columns=["char_start", "char_end"]).to_pydict()
    coppie = sorted(
        (int(a), int(b)) for a, b in zip(tab["char_start"], tab["char_end"], strict=True) if int(a) >= 0
    )
    prec = 0
    for a, b in coppie:
        if not (prec <= a < b <= len(testo)) or not testo[a:b].strip():
            raise RuntimeError(f"blocco non valido [{a},{b}) dopo {prec} in {p}")
        prec = b
    return len(coppie)


def prepara_financebench(
    cartella: Path, out: Path, *, max_domande: int = 0, seme: int = 0, dati_root: Path | None = None,
    workers: int = 8, spazi: str = "rimuovi", base_pagina: int = 0, budget_synth_s: float | None = None,
    solo_cache: bool = False,
) -> dict:
    """Prepara FinanceBench (150 domande, 84 PDF) in ``out``. Restituisce il riepilogo.

    ``base_pagina``: numero della prima pagina in ``evidence_page_num`` (0: come i marcatori del progetto).
    """
    t0 = time.perf_counter()
    verifica_sha256sums(cartella)
    righe_dom = [json.loads(r) for r in (cartella / FB_DOMANDE).read_text("utf-8").splitlines() if r.strip()]
    nomi = sorted({r["doc_name"] for r in righe_dom})
    sha_di: dict[str, str] = {}
    doc_di: dict[str, str] = {}  # nome -> doc_id
    pdf_per_id: dict[str, tuple[Path, str, str]] = {}  # doc_id -> (pdf, sha, titolo)
    mancanti_pdf: list[str] = []
    for nome in nomi:
        pdf = pdf_fb_path(cartella, nome)
        if not pdf.is_file():
            mancanti_pdf.append(nome)
            continue
        sha = sha256_file(pdf)
        doc_id = sha[:16]  # come ar.ingest.extract.doc_id_per_path
        sha_di[nome] = sha
        doc_di[nome] = doc_id
        pdf_per_id.setdefault(doc_id, (pdf, sha, nome))
    cache = out / "cache_pdf"
    esiti: dict[str, dict] = {}
    da_estrarre: dict[str, tuple[Path, str, str]] = {}
    for doc_id, (pdf, sha, titolo) in pdf_per_id.items():
        valida = riga_da_cache(cache, sha, doc_id)
        if valida is not None:
            esiti[doc_id] = valida
        elif solo_cache:  # niente estrazioni: il documento conta come non estratto
            esiti[doc_id] = {"esito": "non_in_cache"}
        else:
            da_estrarre[doc_id] = (pdf, sha, titolo)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futuri = {
            ex.submit(estrai_con_cache, pdf, sha, doc_id, titolo, cache): doc_id
            for doc_id, (pdf, sha, titolo) in da_estrarre.items()
        }
        for f in concurrent.futures.as_completed(futuri):
            esiti[futuri[f]] = f.result()

    documenti: list[dict] = []
    doc_info: dict[str, dict] = {}
    non_estratti: list[dict] = []
    for doc_id, (pdf, sha, titolo) in sorted(pdf_per_id.items()):
        r = esiti[doc_id]
        if r.get("esito") != "ok":
            non_estratti.append({"doc_id": doc_id, "nome": titolo, "motivo": r.get("esito")})
            continue
        c = cache / doc_id
        testo = (c / "text.txt").read_bytes().decode("utf-8")
        starts, nums = [], []
        for m in PAGINA_MARKER_RE.finditer(testo):
            starts.append(m.start())
            nums.append(int(m.group(1)))
        doc_info[doc_id] = {
            "testo": testo,
            "mappa": mappa_ricerca(testo, spazi),
            "starts": starts,
            "nums": nums,
            "blocchi_parquet": c / "blocks.parquet",
            "titolo": titolo,
        }

    evidenze = collections.Counter()
    scarti: collections.Counter = collections.Counter()
    qid_secondari: list[str] = []
    distanza_pagina: collections.Counter = collections.Counter()
    ammesse: list[dict] = []
    for r in righe_dom:
        nome = r["doc_name"]
        doc_id = doc_di.get(nome)
        if doc_id is None or doc_id not in doc_info:
            scarti["documento_non_estratto"] += 1
            continue
        d = doc_info[doc_id]
        evs = [e for e in (r.get("evidence") or []) if isinstance(e, dict) and str(e.get("evidence_text") or "").strip()]
        if not evs:
            scarti["senza_evidenza"] += 1
            continue
        spans: list[list[int]] = []
        n_ko = 0
        for k, e in enumerate(evs):
            evidenze["esaminate"] += 1
            pag_dich = e.get("evidence_page_num")
            pag_att = pag_dich + base_pagina if isinstance(pag_dich, int) else None
            loc = localizza_in_testo(d["mappa"], e["evidence_text"], spazi, d["starts"], d["nums"], pag_att)
            if loc is None:
                evidenze["non_trovate"] += 1
                if k == 0:
                    break
                n_ko += 1
                continue
            evidenze["trovate"] += 1
            if loc["pagina"] is None or pag_att is None:
                evidenze["senza_pagina"] += 1
            else:
                distanza_pagina[loc["pagina"] - pag_dich] += 1
                if loc["pagina"] != pag_att:
                    evidenze["fuori_pagina_dichiarata"] += 1
            spans.append(loc["span"])
        if not spans:
            scarti["evidenza_primaria_non_trovata"] += 1
            continue
        if n_ko:
            qid_secondari.append(f"financebench-{r['financebench_id']}")
        ammesse.append(
            {
                "qid": f"financebench-{r['financebench_id']}",
                "doc_id": doc_id,
                "type": f"fb_{r.get('question_type')}",
                "lingua": "en",
                "question": r["question"].strip(),
                "answer_char_spans": spans,
                "answer_text": str(r.get("answer") or ""),
                "header_text": "",
                "n_snippet_totali": len(evs),
                "n_snippet_stesso_file": len(spans) + n_ko,
                "n_snippet_non_verificati": n_ko,
                "file_path": nome,
                "split": "esterno",
            }
        )

    documenti_out = [
        {
            "doc_id": doc_id,
            "nome": d["titolo"],
            "titolo": d["titolo"],
            "testo": d["testo"],
            "blocchi": d["blocchi_parquet"],
        }
        for doc_id, d in sorted(doc_info.items())
    ]
    return _riepiloga_e_scrivi(
        "financebench", out, documenti_out, ammesse, scarti, evidenze, qid_secondari,
        n_domande=len(righe_dom), max_domande=max_domande, seme=seme, t0=t0, dati_root=dati_root,
        budget_synth_s=budget_synth_s,
        extra={
            "documenti_non_estratti": non_estratti,
            "pdf_mancanti": mancanti_pdf,
            "esiti_estrazione": dict(collections.Counter(r.get("esito") for r in esiti.values())),
            "spazi": spazi,
            "base_pagina": base_pagina,
            "solo_cache": solo_cache,
            "distanza_pagina_trovata_meno_dichiarata": {str(k): v for k, v in sorted(distanza_pagina.items())},
        },
    )


def scrivi_estratti_e_domande(out: Path, documenti: list[dict], tenute: list[dict]) -> tuple[int, int, int, int]:
    """``estratti/`` ricostruito da zero, ``domande.jsonl``. Restituisce (blocchi, round trip ok, caratteri, token)."""
    from ar.train import data as D

    est = out / "estratti"
    if est.exists():
        shutil.rmtree(est)
    est.mkdir(parents=True)
    n_blocchi = n_rt = caratteri = 0
    for doc in sorted(documenti, key=lambda d: d["doc_id"]):
        cartella = est / doc["doc_id"]
        cartella.mkdir()
        testo = doc["testo"]
        (cartella / "text.txt").write_bytes(testo.encode("utf-8"))
        if D.leggi_testo(doc["doc_id"], est) != testo:
            raise RuntimeError(f"{doc['nome']}: il testo riletto non coincide con quello scritto")
        n_rt += 1
        if isinstance(doc["blocchi"], Path):  # blocchi di layout del progetto (FinanceBench)
            shutil.copyfile(doc["blocchi"], cartella / "blocks.parquet")
            n_blocchi += verifica_blocchi_parquet(testo, cartella / "blocks.parquet")
        else:
            verifica_blocchi(testo, doc["blocchi"])
            scrivi_blocchi(cartella / "blocks.parquet", doc["blocchi"])
            n_blocchi += len(doc["blocchi"])
        caratteri += len(testo)
    with (out / "domande.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in tenute:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n_blocchi, n_rt, caratteri, int(caratteri / 4)


def _riepiloga_e_scrivi(
    sorgente: str, out: Path, documenti: list[dict], ammesse: list[dict], scarti: collections.Counter,
    evidenze: collections.Counter, qid_secondari: list[str], *, n_domande: int, max_domande: int,
    seme: int, t0: float, dati_root: Path | None, extra: dict, budget_synth_s: float | None = None,
) -> dict:
    """Campione, scrittura di estratti e domande, controllo di contaminazione, riepilogo."""
    out.mkdir(parents=True, exist_ok=True)
    if max_domande and len(ammesse) > max_domande:
        idx = sorted(random.Random(seme).sample(range(len(ammesse)), max_domande))
        tenute = [ammesse[k] for k in idx]
    else:
        tenute = ammesse
    n_blocchi, n_rt, caratteri, token = scrivi_estratti_e_domande(out, documenti, tenute)
    contaminazione = controllo_contaminazione(
        dati_root or (RADICE / "data"), documenti,
        cache_synth=out.parent / "cache_synth_ids.json", budget_synth_s=budget_synth_s,
    )
    riepilogo = {
        "sorgente": sorgente,
        "licenza": LICENZE[sorgente],
        "max_domande": max_domande,
        "seme": seme,
        "campionamento": "dopo la verifica: campione tra le domande verificate, ordine originale",
        "n_documenti": len(documenti),
        "n_documenti_con_domande_tenute": len({r["doc_id"] for r in tenute}),
        "caratteri_corpus": caratteri,
        "token_stimati_corpus": token,
        "n_blocchi": n_blocchi,
        "n_round_trip_ok": n_rt,
        "n_domande_lette": n_domande,
        "n_domande_verificate": len(ammesse),
        "n_domande_tenute": len(tenute),
        "n_domande_scartate": n_domande - len(ammesse),
        "n_domande_non_campionate": len(ammesse) - len(tenute),
        "scarti_per_motivo": dict(sorted(scarti.items())),
        "evidenze": dict(sorted(evidenze.items())),
        "n_domande_piu_evidenze": sum(1 for r in tenute if len(r["answer_char_spans"]) > 1),
        "qid_con_evidenze_secondarie_non_trovate": [r["qid"] for r in tenute if r["n_snippet_non_verificati"]],
        "qid_con_evidenze_secondarie_non_trovate_totali": len(qid_secondari),
        "controllo_non_contaminazione": contaminazione,
        "tempo_s": round(time.perf_counter() - t0, 2),
        "cartella_out": str(out.resolve()),
        **extra,
    }
    (out / "riepilogo_preparazione.json").write_text(json.dumps(riepilogo, ensure_ascii=False, indent=1), "utf-8")
    return riepilogo


def scansiona_synth(dati: Path, cache_file: Path, *, budget_s: float | None, cercati: set[str]) -> dict:
    """Id a 16 esadecimali per file di ``data/synth*``, con cache per file (``cache_file``) e resumibile.

    La cache e' ``{percorso relativo: {size, mtime_ns, ids}}``: un file gia' letto (stessa dimensione e
    stessa data) non si rilegge. ``budget_s``: tempo massimo di questa chiamata (None = tutto). Restituisce
    ``ids`` (tutti gli id visti), ``file_di_id`` (per gli id in ``cercati``: primi file che li contengono),
    ``file_totali``, ``file_in_cache``, ``completo``.
    """
    pat_id = re.compile(rb"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")
    estensioni = {".json", ".jsonl", ".txt", ".md", ".csv"}
    files: list[str] = []
    for nome_dir in ("synth", "synth-v2"):
        sd = dati / nome_dir
        if sd.is_dir():
            for f in sorted(sd.rglob("*")):
                if f.is_file() and f.suffix.lower() in estensioni:
                    files.append(f.relative_to(dati).as_posix())
    cache: dict[str, dict] = {}
    if cache_file.is_file():
        try:
            cache = json.loads(cache_file.read_text("utf-8"))
        except ValueError:
            cache = {}
    t0 = time.perf_counter()
    nuovi = 0
    completo = True

    def salva() -> None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), "utf-8")
        tmp.replace(cache_file)

    for rel in files:
        st = (dati / rel).stat()
        e = cache.get(rel)
        if e and e.get("size") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns:
            continue
        if budget_s is not None and time.perf_counter() - t0 > budget_s:
            completo = False
            break
        b = (dati / rel).read_bytes().lower()
        cache[rel] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "ids": sorted({m.decode() for m in set(pat_id.findall(b))}),
        }
        nuovi += 1
        if nuovi % 500 == 0:
            salva()
            print(f"synth: {nuovi} file nuovi in cache, {len(cache)}/{len(files)}", file=sys.stderr, flush=True)
    if nuovi:
        salva()
    ids: set[str] = set()
    file_di_id: dict[str, list[str]] = collections.defaultdict(list)
    in_cache = 0
    for rel in files:
        e = cache.get(rel)
        if not e:
            completo = False
            continue
        in_cache += 1
        for i in e["ids"]:
            ids.add(i)
            if i in cercati and len(file_di_id[i]) < 3:
                file_di_id[i].append(rel)
    if in_cache < len(files):
        completo = False
    return {
        "ids": ids,
        "file_di_id": dict(file_di_id),
        "file_totali": len(files),
        "file_in_cache": in_cache,
        "completo": completo,
    }


def controllo_contaminazione(
    dati: Path, documenti: list[dict], *, cache_synth: Path | None = None, budget_synth_s: float | None = None
) -> dict:
    """Confronto dei documenti del benchmark con corpus e dati di training (sola lettura).

    ``documenti``: dict con ``doc_id``, ``nome``, ``titolo``, ``testo``. Per ogni documento: doc_id
    (SHA-256 del PDF, primi 16) presente nel corpus; SHA-256 dei primi 2000 caratteri alfanumerici uguale
    a un documento di ``extracted``; titolo (alfanumerico) uguale o contenuto nei titoli dei manifest o nei
    primi 4000 caratteri di un documento del corpus. Poi ``synth*``: doc_id e titoli cercati nei file
    (byte, minuscoli); gli id a 16 esadecimali referenziati vanno nel corpus. Gli emittenti: informativo.
    """
    ids_corpus: set[str] = set()
    hash_corpus: dict[str, str] = {}
    teste_corpus: dict[str, str] = {}
    titoli_manifest: dict[str, str] = {}
    emittenti: set[str] = set()
    fonti = collections.Counter()
    est = dati / "extracted"
    if est.is_dir():
        for cart in sorted(est.iterdir()):
            f = cart / "text.txt"
            if not f.is_file():
                continue
            ids_corpus.add(cart.name)
            fonti["extracted"] += 1
            testo = f.read_text("utf-8", errors="replace")
            h = hash_iniziali(testo)
            if h:
                hash_corpus.setdefault(h, cart.name)
            teste_corpus[cart.name] = norm_contam(testo[:4000])
    csv_doc = dati / "splits" / "documents.csv"
    if csv_doc.is_file():
        with csv_doc.open(encoding="utf-8", newline="") as f:
            for riga in csv.DictReader(f):
                ids_corpus.add(riga["doc_id"])
                if riga.get("emittente"):
                    emittenti.add(norm_contam(riga["emittente"]))
        fonti["documents_csv"] += 1
    raw = dati / "raw"
    if raw.is_dir():
        for mf in raw.rglob("manifest*.jsonl"):
            for linea in mf.read_text("utf-8", errors="replace").splitlines():
                if not linea.strip():
                    continue
                try:
                    rec = json.loads(linea)
                except ValueError:
                    continue
                if isinstance(rec.get("doc_id"), str):
                    ids_corpus.add(rec["doc_id"])
                t = rec.get("title") or rec.get("titolo")
                if isinstance(t, str) and t.strip():
                    titoli_manifest[norm_contam(t)] = t
            fonti["manifest"] += 1

    hit_id: list[dict] = []
    hit_hash: list[dict] = []
    hit_titolo: list[dict] = []
    for d in documenti:
        if d["doc_id"] in ids_corpus:
            hit_id.append({"doc_id": d["doc_id"], "nome": d["nome"]})
        h = hash_iniziali(d["testo"])
        if h and h in hash_corpus:
            hit_hash.append({"doc_id": d["doc_id"], "nome": d["nome"], "corpus": hash_corpus[h]})
        tit = norm_contam(d.get("titolo") or "")
        if len(tit) >= 12:
            in_manifest = next(
                (orig for tm, orig in titoli_manifest.items()
                 if tit == tm or (len(tm) >= 12 and (tit in tm or tm in tit))),
                None,
            )
            in_testo = next((idc for idc, tc in teste_corpus.items() if tit in tc), None)
            if in_manifest or in_testo:
                hit_titolo.append(
                    {"doc_id": d["doc_id"], "nome": d["nome"], "in_manifest": in_manifest, "in_testo_corpus": in_testo}
                )

    # data/synth*: id a 16 esadecimali referenziati, cache per file e resumibile (vedi scansiona_synth)
    synth_hit: list[dict] = []
    ids_bench = {d["doc_id"] for d in documenti}
    sintesi_synth = scansiona_synth(
        dati, cache_synth or (dati.parent / "esterno-preparato" / "cache_synth_ids.json"),
        budget_s=budget_synth_s, cercati=ids_bench,
    )
    ids_synth = sintesi_synth["ids"]
    for doc_id in sorted(ids_bench & ids_synth):
        synth_hit.append({"doc_id": doc_id, "file": sintesi_synth["file_di_id"].get(doc_id, [])[:3]})

    azienda_fb = sorted({norm_contam(d["nome"].split("_")[0]) for d in documenti} & emittenti)
    return {
        "fonti_controllate": dict(fonti),
        "n_documenti_bench": len(documenti),
        "doc_id_gia_nel_corpus": hit_id,
        "hash_primi_2000_uguale_al_corpus": hit_hash,
        "titolo_nel_manifest_o_nel_testo_corpus": hit_titolo,
        "synth_hit": synth_hit[:50],
        "n_synth_hit": len(synth_hit),
        "synth": {
            "file_totali": sintesi_synth["file_totali"],
            "file_in_cache": sintesi_synth["file_in_cache"],
            "completo": sintesi_synth["completo"],
            "ricerca": "solo id a 16 esadecimali (come da specifica); titoli non cercati nei file synth",
            "id_referenziati_non_nel_corpus": len(ids_synth - ids_corpus),
        },
        "emittenti_in_comune_informativo": azienda_fb,
        "esito": ("HIT DA ESAMINARE" if (hit_id or hit_hash or hit_titolo or synth_hit) else
                   ("nessun hit (synth completo)" if sintesi_synth["completo"] else
                    f"nessun hit nel corpus; synth NON COMPLETO ({sintesi_synth['file_in_cache']}/{sintesi_synth['file_totali']} file)")),
    }


def main_nuove(a: argparse.Namespace) -> int:
    out = Path(a.out) if a.out else RADICE / "data" / "esterno-preparato" / a.sorgente
    if a.sorgente == "qasper":
        riep = prepara_qasper(
            ESTERNO_QASPER, out, max_domande=a.max_domande, seme=a.seme, budget_synth_s=a.budget_synth_s
        )
    else:
        riep = prepara_financebench(
            ESTERNO_FINANCEBENCH, out, max_domande=a.max_domande, seme=a.seme, workers=a.workers,
            budget_synth_s=a.budget_synth_s, solo_cache=a.solo_cache,
        )
    print(json.dumps(riep, ensure_ascii=False, indent=1))
    return 0


def estrazione_pdf_modo(a: argparse.Namespace) -> int:
    """Modo nascosto ``--estrai-pdf``: chiamato da ``estrai_pdf_isolato`` con ``-I``."""
    return estrazione_pdf_child(Path(a.estrai_pdf), a.doc_id, a.titolo, Path(a.out))


# ---------------------------------------------------------------------------
# uscita (LegalBench)
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sorgente", choices=SORGENTI)
    p.add_argument("--max-domande", type=int, default=0, help="0 = tutte; altrimenti campione casuale")
    p.add_argument("--seme", type=int, default=0, help="seme del campione (riproducibile)")
    p.add_argument("--out", default=None, help="default data/esterno-preparato/<sorgente>")
    p.add_argument("--workers", type=int, default=8, help="financebench: estrazioni di PDF in parallelo")
    p.add_argument("--solo-cache", action="store_true",
                   help="financebench: usa solo le estrazioni gia' in cache (le altre contano come non estratte)")
    p.add_argument("--budget-synth-s", type=float, default=None,
                   help="secondi massimi per la scansione di data/synth* in questa chiamata (None = tutta); la cache resta")
    # modo interno (un PDF per sottoprocesso ``-I``): non per l'uso a mano
    p.add_argument("--estrai-pdf", default=None, help=argparse.SUPPRESS)
    p.add_argument("--doc-id", default=None, help=argparse.SUPPRESS)
    p.add_argument("--titolo", default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.estrai_pdf:
        if not (a.doc_id and a.titolo and a.out):
            p.error("--estrai-pdf richiede --doc-id, --titolo e --out")
        return estrazione_pdf_modo(a)
    if not a.sorgente:
        p.error("--sorgente obbligatorio")
    if a.max_domande < 0:
        p.error("--max-domande deve essere >= 0")
    if a.sorgente in SORGENTI_NUOVE:
        return main_nuove(a)

    from ar.train import data as D

    t0 = time.perf_counter()
    out = Path(a.out) if a.out else RADICE / "data" / "esterno-preparato" / a.sorgente
    mappa = carica_mappa(ESTERNO)
    universo = universo_documenti(ESTERNO, a.sorgente, mappa)
    benchmark = carica_benchmark(ESTERNO, a.sorgente)
    doc_id = {nome: doc_id_da_nome(nome) for nome in universo}
    if len(set(doc_id.values())) != len(doc_id):
        raise RuntimeError("collisione di doc_id tra documenti diversi")

    prep = Preparatore(ESTERNO, a.sorgente, mappa, universo)
    ammesse: list[dict] = []
    for i, q in enumerate(benchmark):
        riga = prep.elabora(i, q)
        if riga is not None:
            ammesse.append(riga)
    if a.max_domande and len(ammesse) > a.max_domande:
        idx = sorted(random.Random(a.seme).sample(range(len(ammesse)), a.max_domande))
        tenute = [ammesse[k] for k in idx]
    else:
        tenute = ammesse

    # estratti: ricostruiti da zero, cosi' nessun documento vecchio resta nel corpus
    out.mkdir(parents=True, exist_ok=True)
    est = out / "estratti"
    if est.exists():
        shutil.rmtree(est)
    est.mkdir(parents=True)
    n_blocchi = n_rt = caratteri = 0
    for nome in sorted(universo):
        testo = prep.testi[nome]
        cartella = est / doc_id[nome]
        cartella.mkdir()
        (cartella / "text.txt").write_bytes(testo.encode("utf-8"))
        if D.leggi_testo(doc_id[nome], est) != testo:
            raise RuntimeError(f"{nome}: il testo riletto non coincide con quello scritto")
        n_rt += 1
        blocchi = spezza_blocchi(testo)
        verifica_blocchi(testo, blocchi)
        scrivi_blocchi(cartella / "blocks.parquet", blocchi)
        n_blocchi += len(blocchi)
        caratteri += len(testo)

    with (out / "domande.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in tenute:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    snip = prep.conta_snip
    riepilogo = {
        "sorgente": a.sorgente,
        "benchmark": f"benchmarks/{a.sorgente}.json",
        "max_domande": a.max_domande,
        "seme": a.seme,
        "campionamento": "dopo la verifica: campione tra le domande verificate, ordine originale",
        "n_documenti": len(universo),
        "n_documenti_con_domande_tenute": len({r["doc_id"] for r in tenute}),
        "n_nomi_da_mappa": sum(1 for nome in universo if nome != f"{a.sorgente}/{universo[nome].name}"),
        "caratteri_corpus": caratteri,
        "token_stimati_corpus": int(caratteri / 4),
        "n_blocchi": n_blocchi,
        "n_round_trip_ok": n_rt,
        "n_domande_lette": len(benchmark),
        "n_domande_verificate": len(ammesse),
        "n_domande_tenute": len(tenute),
        "n_domande_scartate": len(benchmark) - len(ammesse),
        "n_domande_non_campionate": len(ammesse) - len(tenute),
        "scarti_per_motivo": dict(sorted(prep.scarti.items())),
        "n_domande_piu_snippet": sum(1 for r in tenute if len(r["answer_char_spans"]) > 1),
        "snippet_stesso_file": {
            "esaminati_in_tutte_le_domande_risolte": sum(
                v for k, v in snip.items() if k != "snippet_non_valido"
            ),
            "ok": snip["ok"],
            "offset_su_testo_grezzo": snip["offset_su_testo_grezzo"],
            "non_verificati": snip["non_verificato"],
            "risposta_vuota": snip["risposta_vuota"],
            "span_non_validi": snip["span_non_valido"],
            "snippet_non_validi": snip["snippet_non_valido"],
        },
        "snippet_altro_file_ignorati": prep.altro_file,
        "qid_con_snippet_secondari_non_verificati": [
            r["qid"] for r in tenute if r["n_snippet_non_verificati"]
        ],
        "tempo_s": round(time.perf_counter() - t0, 2),
        "cartella_out": str(out.resolve()),
    }
    (out / "riepilogo_preparazione.json").write_text(
        json.dumps(riepilogo, ensure_ascii=False, indent=1), "utf-8"
    )
    print(json.dumps(riepilogo, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
