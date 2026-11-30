"""Coppie di training congelate per le sonde sui meccanismi (PREREG ``runs/2026-11-27-sonde-meccanismi``, §2).

Costruisce e congela ``runs/2026-11-27-sonde-meccanismi/coppie.jsonl`` (+ ``coppie.meta.json``): ~300 domande
valide di training, AL MASSIMO UNA PER DOCUMENTO, ciascuna con un positivo e quattro negativi da 96 token.
Solo CPU (``CUDA_VISIBLE_DEVICES=-1`` prima di importare torch), priorita' del processo sotto la normale.

Dati
  * domande: ``data/synth-v2/train-v2-valide.jsonl`` (giudizi ``qualita``) unito per ``qid`` ai jsonl completi
    ``train-p4t-luna-full-{puntuale,tabella}`` (li' stanno gli span); filtro come ``D.leggi_domande_v2``
    (``risponde == si`` e ``ambigua != si``, duplicati di qid, tipi), poi: ``type`` in {puntuale, tabella},
    ``hops == 1`` (nessuna ``multihop2``), span oro = ``answer_char_spans[0]`` che coincide col testo, documento
    di training (``documents.csv``) presente negli hidden ``train-L12-w32k`` e NON nella fetta interna.
  * campionamento: quote proporzionali al pool per (tipo, lingua); i documenti si percorrono in ordine
    ``sha256(seme:documento)`` e per ciascuno si sceglie lo strato col deficit residuo maggiore; seconda passata
    senza quote se mancano domande. Ogni scelta casuale deriva da ``sha256(seme:scopo:chiave)``.

Finestre (token del documento INTERO, offset di ``data/hidden/train-L12-w32k``)
  * positivo: 96 token centrati sul centro dello span oro (span piu' lungo: ne copre la parte centrale);
  * negativi (nessuno si sovrappone allo span oro in token, nessuno contiene la risposta oro verbatim se questa
    ha almeno ``MIN_CAR_RISPOSTA`` caratteri): ``neg_bm25`` = prima finestra BM25 del documento (blocchi/pezzi
    di ``E.pezzi_dei_blocchi`` e indice ``E.IndiceBM25`` su TUTTO il corpus di train, pezzo piu' corto di 96
    esteso attorno al centro); ``neg_head`` = primo picco della head ``indexer-32k`` (smoothing 15, NMS raggio
    48, finestre 96, token esclusi mai picchi) calcolato sul solo documento (esatto: smoothing e soppressione
    non attraversano i documenti; il prior di documento e' costante nel documento); ``neg_casuale`` = finestra
    casuale dello stesso documento; ``neg_altro_doc`` = finestra casuale di un altro documento di training.
    Le finestre casuali con piu' di meta' token esclusi (``[[pagina N]]``, righe vuote) si ritirano.
  * coordinate: ``doc`` = doc_id; ``a``/``b`` = token GLOBALI sul corpus ordinato per ``doc_id`` (come
    ``CorpusDev``; ``limiti`` nel meta; token locale = ``a - limiti[indice]``), ``b`` esclusivo; ``c0``/``c1`` =
    caratteri dentro il ``text.txt`` del documento (``[offsets[a,0], offsets[b-1,1])``).

Fasi (la testa ha bisogno degli hidden della DOMANDA, da codificare col backbone: su CPU, ~5-10 s l'una)::

  .venv/Scripts/python.exe -X utf8 scripts/coppie_train_sonde.py --solo-codifica   # cache domande (riprendibile)
  .venv/Scripts/python.exe -X utf8 scripts/coppie_train_sonde.py                    # costruisce e congela
  (aggiungere --forza per sovrascrivere un file gia' congelato; --senza-head lascia neg_head a null)
"""

from __future__ import annotations

import os

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))
sys.path.insert(0, str(RADICE / "scripts"))

VERSIONE = "coppie_train_sonde-v1"
SEME = 20261127
N_DOMANDE = 300
FINESTRA = 96
RAGGIO_NMS = 48
SMOOTHING = 15
MIN_CAR_RISPOSTA = 20  # sotto questa lunghezza la "contiene la risposta" scarterebbe quasi ogni finestra
FRAZIONE_ESCLUSI_MAX = 0.5
TENTATIVI_CASUALI = 200
NEGATIVI = ("neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc")
THREADS = 6

HIDDEN_DIR = RADICE / "data" / "hidden" / "train-L12-w32k"
VALIDE = RADICE / "data" / "synth-v2" / "train-v2-valide.jsonl"
SORGENTI = (
    RADICE / "data/synth-v2/train-p4t-luna-full-puntuale/train-p4t-luna-full-puntuale.jsonl",
    RADICE / "data/synth-v2/train-p4t-luna-full-tabella/train-p4t-luna-full-tabella.jsonl",
)
FETTA = RADICE / "data" / "slice-interna" / "split.json"
CHECKPOINT = RADICE / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
CARTELLA_RUN = RADICE / "runs" / "2026-11-27-sonde-meccanismi"
USCITA = CARTELLA_RUN / "coppie.jsonl"
CACHE_DOMANDE = CARTELLA_RUN / "domande-train-cpu.pt"
CACHE_DEV_GPU = RADICE / "data" / "hidden" / "domande-p4-dev1.pt"  # solo per il controllo coseno
DEV_PER_CONTROLLO = RADICE / "data/synth-v2/dev-p4-luna-dev1/dev1-valide-singolo-salto.jsonl"


# ---------------------------------------------------------------------------
# casualita' deterministica e utilita'
# ---------------------------------------------------------------------------


def _h(seme: int, scopo: str, *chiave) -> int:
    """Intero da ``sha256(seme:scopo:chiave...)``: nessuna dipendenza da ordine, ``hash()`` o set."""
    s = ":".join([str(seme), scopo, *map(str, chiave)])
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:16], "big")


def _rng(seme: int, scopo: str, *chiave) -> random.Random:
    return random.Random(_h(seme, scopo, *chiave))


def priorita_bassa() -> str:
    """Priorita' del processo sotto la normale (Windows) e RILETTA: l'altro agente misura i tempi."""
    if os.name != "nt":
        return "non impostata (non Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        letta = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"non letta ({type(e).__name__})"
    return {0x4000: "sotto la normale", 0x20: "normale", 0x80: "alta", 0x40: "inattiva"}.get(
        letta, f"altra ({letta:#x})"
    )


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while blocco := f.read(1 << 24):
            h.update(blocco)
    return h.hexdigest()


def _norm_spazi(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# documenti di training ammessi
# ---------------------------------------------------------------------------


def ruoli_dei_documenti() -> dict[str, str]:
    """``doc_id -> ruolo`` da ``data/splits/documents.csv`` (``principale``, ``controllo_facile``, ...)."""
    import csv

    from ar.paths import cartella_dati

    with (cartella_dati() / "splits" / "documents.csv").open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: r["ruolo"] for r in csv.DictReader(f)}


def documenti_fetta(percorso: Path = FETTA) -> set[str]:
    """doc_id della fetta interna (sono documenti dev: in teoria mai di training; si controlla)."""
    if not Path(percorso).is_file():
        return set()
    return set(json.loads(Path(percorso).read_text("utf-8")).get("documenti", {}))


def verifica_documenti_train(
    doc_ids, split: dict[str, str], in_hidden: set[str], fetta: set[str], ruoli: dict[str, str] | None = None
) -> list[str]:
    """Rifiuta (``ValueError``) ogni documento non di training, senza hidden, nella fetta o (se ``ruoli``)
    che non sia ``principale`` (i ``controllo_facile`` CUAD sono distrattori, mai per le sonde)."""
    cattivi = []
    for d in doc_ids:
        if split.get(d) != "train":
            cattivi.append((d, f"split={split.get(d)!r}"))
        elif ruoli is not None and ruoli.get(d) != "principale":
            cattivi.append((d, f"ruolo={ruoli.get(d)!r}"))
        elif d in fetta:
            cattivi.append((d, "nella fetta interna"))
        elif d not in in_hidden:
            cattivi.append((d, "senza hidden train-L12-w32k"))
    if cattivi:
        raise ValueError(f"documenti non ammessi: {cattivi[:10]} (tot {len(cattivi)})")
    return sorted(doc_ids)


# ---------------------------------------------------------------------------
# pool di domande e campionamento
# ---------------------------------------------------------------------------


def leggi_pool(
    sorgenti, valide, ammessi: set[str], testo_di, offsets_di
) -> tuple[list[dict], dict]:
    """Domande valide con span oro verificato, di documenti ammessi. ``(pool, scarti)``.

    ``testo_di(doc)`` e ``offsets_di(doc)`` danno testo e offset (int32 [N,2]) del documento.
    """
    from ar.train import data as D

    righe, st = D.leggi_domande_v2([str(s) for s in sorgenti], valide=str(valide), seed=0)
    scarti: Counter = Counter()
    scarti["valide_lette"] = len(righe)
    pool = []
    for r in righe:
        if r.get("type") not in ("puntuale", "tabella"):
            scarti["tipo_non_ammesso"] += 1
            continue
        if int(r.get("hops", 1)) != 1:
            scarti["multihop"] += 1
            continue
        if r["doc_id"] not in ammessi:
            scarti["documento_non_ammesso"] += 1
            continue
        cs, ce = (int(x) for x in r["answer_char_spans"][0])
        testo = testo_di(r["doc_id"])
        off = offsets_di(r["doc_id"])
        sp = D.span_in_token(off, cs, ce)
        if sp is None or not r.get("answer_texts"):
            scarti["span_vuoto"] += 1
            continue
        if not D.coincide(testo, off, sp, r["answer_texts"][0]):
            scarti["span_non_coincide_col_testo"] += 1
            continue
        pool.append(r)
    return pool, {"leggi_domande_v2": st, "filtri": dict(scarti)}


def campiona(pool: list[dict], seme: int, n: int) -> tuple[list[dict], dict]:
    """Al massimo una domanda per documento, quote proporzionali per (tipo, lingua), deterministico."""
    strati = Counter((r["type"], r["lingua"]) for r in pool)
    n_eff = min(n, len({r["doc_id"] for r in pool}))
    tot = sum(strati.values())
    grezze = {s: n_eff * c / tot for s, c in strati.items()}
    quote = {s: int(math.floor(v)) for s, v in grezze.items()}
    resto = n_eff - sum(quote.values())
    for s in sorted(grezze, key=lambda s: (-(grezze[s] - quote[s]), s))[:resto]:
        quote[s] += 1
    per_doc: dict[str, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in pool:
        per_doc[r["doc_id"]][(r["type"], r["lingua"])].append(r)
    docs = sorted(per_doc, key=lambda d: (_h(seme, "documento", d), d))
    scelte: dict[str, dict] = {}
    testi_usati: set[str] = set()
    n_dup_testo = 0
    presi = Counter()

    def scegli(d: str, strato) -> dict | None:
        nonlocal n_dup_testo
        for r in sorted(per_doc[d][strato], key=lambda r: (_h(seme, "domanda", r["qid"]), r["qid"])):
            chiave = _norm_spazi(r["question"]).lower()
            if chiave in testi_usati:
                n_dup_testo += 1
                continue
            testi_usati.add(chiave)
            return r
        return None

    for passata in (1, 2):
        for d in docs:
            if len(scelte) >= n_eff:
                break
            if d in scelte:
                continue
            if passata == 1:
                cand = [s for s in per_doc[d] if presi[s] < quote.get(s, 0)]
                cand.sort(key=lambda s: (-(quote[s] - presi[s]), _h(seme, "strato", d, *s), s))
            else:
                cand = sorted(per_doc[d], key=lambda s: (presi[s] / max(1, quote.get(s, 1)), s))
            for s in cand:
                r = scegli(d, s)
                if r is not None:
                    scelte[d] = r
                    presi[s] += 1
                    break
    out = [scelte[d] for d in sorted(scelte)]
    info = {
        "pool_domande": len(pool),
        "pool_documenti": len(per_doc),
        "pool_per_strato": {f"{t}|{lg}": c for (t, lg), c in sorted(strati.items())},
        "obiettivo_totale": n_eff,
        "quote_obiettivo": {f"{t}|{lg}": q for (t, lg), q in sorted(quote.items())},
        "ottenuto_per_strato": {f"{t}|{lg}": c for (t, lg), c in sorted(presi.items())},
        "scartate_per_testo_duplicato": n_dup_testo,
    }
    return out, info


# ---------------------------------------------------------------------------
# finestre
# ---------------------------------------------------------------------------


def finestra_centrata(n: int, i: int, j: int, L: int = FINESTRA) -> tuple[int, int]:
    """Finestra ``[a, a+L)`` di token centrata sul centro dello span ``[i, j)``, spinta dentro ``[0, n)``."""
    if n <= L:
        return 0, n
    a = (i + j) // 2 - L // 2
    a = min(max(a, 0), n - L)
    return a, a + L


def si_sovrappongono(a: int, b: int, i: int, j: int) -> bool:
    return a < j and i < b


def car_finestra(off: np.ndarray, a: int, b: int) -> tuple[int, int]:
    return int(off[a, 0]), int(off[b - 1, 1])


def frazione_esclusi(esclusi: np.ndarray, a: int, b: int) -> float:
    return float(esclusi[a:b].mean()) if b > a else 1.0


class Documento:
    """Testo, offset, maschera degli esclusi e base globale di un documento."""

    def __init__(self, doc_id: str, testo: str, off: np.ndarray, esclusi: np.ndarray, base: int):
        self.doc_id, self.testo, self.off, self.esclusi, self.base = doc_id, testo, off, esclusi, base
        self.n = len(off)


def json_finestra(doc: Documento, a: int, b: int) -> dict:
    c0, c1 = car_finestra(doc.off, a, b)
    return {"doc": doc.doc_id, "a": doc.base + a, "b": doc.base + b, "c0": c0, "c1": c1}


class Verificatore:
    """Regole comuni dei negativi: nessuna sovrapposizione con l'oro, risposta oro non contenuta."""

    def __init__(self, doc: Documento, gold_tok: tuple[int, int], risposta: str, scarti: Counter):
        self.doc, self.i, self.j = doc, *gold_tok
        self.risposta = _norm_spazi(risposta)
        self.scarti = scarti

    def ok(self, a: int, b: int, tipo: str) -> bool:
        if b - a != min(FINESTRA, self.doc.n):
            self.scarti[f"{tipo}:lunghezza"] += 1
            return False
        if si_sovrappongono(a, b, self.i, self.j):
            self.scarti[f"{tipo}:sovrapposta_all_oro"] += 1
            return False
        if len(self.risposta) >= MIN_CAR_RISPOSTA:
            c0, c1 = car_finestra(self.doc.off, a, b)
            if self.risposta in _norm_spazi(self.doc.testo[c0:c1]):
                self.scarti[f"{tipo}:contiene_la_risposta"] += 1
                return False
        return True


def pezzo_a_finestra(a: int, b: int, n: int, L: int = FINESTRA) -> tuple[int, int]:
    """Pezzo ``[a, b)`` -> finestra da ``L`` token: i pezzi piu' corti si estendono attorno al centro."""
    return finestra_centrata(n, a, b, L)


def finestra_casuale(rng: random.Random, doc: Documento, ver: Verificatore | None, tipo: str, scarti: Counter):
    """Finestra casuale valida (``ver`` assente: solo non troppo esclusa) o ``None``."""
    L = min(FINESTRA, doc.n)
    for _ in range(TENTATIVI_CASUALI):
        a = rng.randrange(0, doc.n - L + 1)
        b = a + L
        if frazione_esclusi(doc.esclusi, a, b) > FRAZIONE_ESCLUSI_MAX:
            scarti[f"{tipo}:troppo_esclusa"] += 1
            continue
        if ver is not None and not ver.ok(a, b, tipo):
            continue
        return a, b
    return None


# ---------------------------------------------------------------------------
# BM25 (stessa logica di sistema_finale/dump_candidati: pezzi di blocco + IndiceBM25)
# ---------------------------------------------------------------------------


class BM25Documento:
    """``E.IndiceBM25`` sul corpus di train; ranking dei pezzi di UN documento (punteggio > 0)."""

    def __init__(self, corpus):
        from ar.train import eval_rapida as E

        self.corpus = corpus
        self.indice = E.IndiceBM25(corpus, E.pezzi_dei_blocchi(corpus))
        self.pos_per_doc: dict[int, np.ndarray] = {}
        di_pezzo = np.array([self.indice.pezzi[k][0] for k in self.indice.ordine])
        for di in range(len(corpus.doc_ids)):
            self.pos_per_doc[di] = np.flatnonzero(di_pezzo == di)

    def ranking(self, domanda: str, lingua: str, di: int) -> list[tuple[int, int, float]]:
        """``[(a, b, punteggio)]`` token GLOBALI dei pezzi del documento ``di``, per punteggio decrescente."""
        sc = self.indice.indici[lingua].punteggi(domanda)
        pos = self.pos_per_doc[di]
        s = sc[pos]
        ordine = np.argsort(-s, kind="stable")
        out = []
        for k in ordine:
            if s[k] <= 0:
                break
            _, a, b = self.indice.pezzi[self.indice.ordine[pos[k]]]
            out.append((int(a), int(b), float(s[k])))
        return out


# ---------------------------------------------------------------------------
# head (CPU, un documento alla volta)
# ---------------------------------------------------------------------------


class TestaCPU:
    """Carica ``indexer-32k`` su CPU; picchi NMS48 di un documento per la domanda codificata."""

    def __init__(self, checkpoint: Path, hidden_dir: Path):
        import torch

        import ar
        from ar.indexer.head import IndexerHead

        cfg = ar.config.load(RADICE / "configs", verbose=False)
        self.head = IndexerHead.from_config(cfg)
        st = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.head.load_state_dict(st.get("head", st))
        self.head.eval()
        self.hidden_dir = Path(hidden_dir)

    def picchi(self, doc: Documento, h_domanda, inizio: int, n_max: int):
        """``[(a_loc, b_loc, valore)]`` per punteggio decrescente (finestre da 96, NMS48), un documento."""
        import torch

        from ar.train import eval_rapida as E
        from ar.train import hidden as H
        from dump_candidati import scegli_finestre_raggio

        dt = E._param_dtype(self.head)
        with torch.no_grad():
            qq, ww = self.head.queries(h_domanda.to(dt))
            qq, ww = qq[inizio:].float(), ww[inizio:].float()
            hid = H.leggi_hidden(self.hidden_dir, doc.doc_id)
            pezzi = []
            for k in range(0, hid.shape[0], 16384):
                x = H.a_torch_bf16(hid[k : k + 16384]).to(dt)
                pezzi.append(self.head.keys(x).to(torch.float16))  # come calcola_keys (chiavi fp16)
            keys = torch.cat(pezzi)
            sc = E.punteggi_token(self.head, qq, ww, keys)
            validi = torch.from_numpy(~doc.esclusi)
            lim = np.array([0, doc.n], dtype=np.int64)
            lo, hi = E.indici_smoothing(lim, SMOOTHING, "cpu")
            sm = E.smussa(sc, validi, lo, hi)
            return [
                (a, b, v) for _, a, b, v in scegli_finestre_raggio(sm, lim, FINESTRA, RAGGIO_NMS, n_max)
            ]


# ---------------------------------------------------------------------------
# costruzione delle righe
# ---------------------------------------------------------------------------


def costruisci_righe(
    scelte: list[dict],
    docs: dict[str, Documento],
    doc_ids_train: list[str],
    seme: int,
    bm25_fn=None,
    head_fn=None,
) -> tuple[list[dict], dict]:
    """Una riga per domanda. ``bm25_fn(q, doc) -> [(a_loc, b_loc)]`` per punteggio; ``head_fn(q, doc) -> [(a_loc, b_loc)]``
    (``None`` = non calcolabile: ``neg_head`` null). Ritorna ``(righe, statistiche)``."""
    from ar.data import riparazione as R
    from ar.train import data as D

    scarti: Counter = Counter()
    nulli: Counter = Counter()
    sovrappone_pos: Counter = Counter()
    pos_non_centrato = 0
    righe = []
    for q in scelte:
        doc = docs[q["doc_id"]]
        cs, ce = (int(x) for x in q["answer_char_spans"][0])
        i, j = D.span_in_token(doc.off, cs, ce)
        ver = Verificatore(doc, (i, j), q["answer_texts"][0], scarti)
        pa, pb = finestra_centrata(doc.n, i, j)
        if (pa + pb) // 2 != (i + j) // 2 and (pa + pb + 1) // 2 != (i + j + 1) // 2:
            pos_non_centrato += 1
        pc0, pc1 = car_finestra(doc.off, pa, pb)
        riga = {
            "qid": q["qid"],
            "doc_id": q["doc_id"],
            "tipo": q["type"],
            "lingua": q["lingua"],
            "domanda": q["question"],
            "span_oro": [cs, ce],
            "positivo": json_finestra(doc, pa, pb),
            "sovrapposizione_lessicale": round(R.sovrapposizione_lessicale(q["question"], doc.testo[pc0:pc1]), 4),
            "sovrapposizione_risposta": q.get("sovrapposizione_lessicale"),
        }
        finestre: dict[str, tuple[int, int, Documento] | None] = {}
        # (a) BM25
        w = None
        if bm25_fn is not None:
            for a, b in bm25_fn(q, doc):
                a, b = pezzo_a_finestra(a, b, doc.n)
                if ver.ok(a, b, "neg_bm25"):
                    w = (a, b, doc)
                    break
        finestre["neg_bm25"] = w
        # (b) head
        w = None
        if head_fn is not None:
            for a, b in head_fn(q, doc):
                if ver.ok(a, b, "neg_head"):
                    w = (a, b, doc)
                    break
        finestre["neg_head"] = w
        # (c) casuale dello stesso documento
        r = finestra_casuale(_rng(seme, "casuale", q["qid"]), doc, ver, "neg_casuale", scarti)
        finestre["neg_casuale"] = (r[0], r[1], doc) if r else None
        # (d) un altro documento di training
        altri = [d for d in doc_ids_train if d != q["doc_id"]]
        rng = _rng(seme, "altro_doc", q["qid"])
        w = None
        for _ in range(20):
            d2 = docs[altri[rng.randrange(len(altri))]]
            r = finestra_casuale(rng, d2, None, "neg_altro_doc", scarti)
            if r:
                w = (r[0], r[1], d2)
                break
        finestre["neg_altro_doc"] = w
        for nome in NEGATIVI:
            f = finestre[nome]
            if f is None:
                riga[nome] = None
                nulli[nome] += 1
                continue
            a, b, d = f
            riga[nome] = json_finestra(d, a, b)
            if d is doc and si_sovrappongono(a, b, pa, pb):
                sovrappone_pos[nome] += 1
        righe.append(riga)
    righe.sort(key=lambda r: (r["doc_id"], r["qid"]))
    return righe, {
        "nulli": {n: nulli.get(n, 0) for n in NEGATIVI},
        "scartati_in_ricerca": dict(sorted(scarti.items())),
        "negativi_che_si_sovrappongono_al_positivo": {n: sovrappone_pos.get(n, 0) for n in NEGATIVI},
        "positivi_non_centrati_per_il_bordo_del_documento": pos_non_centrato,
    }


def serializza(righe: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for r in righe
    )


# ---------------------------------------------------------------------------
# caricamento corpus di train, cache delle domande
# ---------------------------------------------------------------------------


def carica_corpus(hidden_dir: Path, doc_ids: list[str]):
    from ar.train import eval_rapida as E

    return E.CorpusDev.carica(hidden_dir, doc_ids)  # verifica il manifest (sha256 del text.txt)


def documenti_da_corpus(corpus) -> dict[str, Documento]:
    out = {}
    for di, d in enumerate(corpus.doc_ids):
        off = corpus.offsets[di]
        s, e = int(corpus.limiti[di]), int(corpus.limiti[di + 1])
        out[d] = Documento(d, corpus.testi[d], off, corpus.esclusi[s:e], s)
        assert out[d].n == e - s
    return out


def sha_cache(voci: dict) -> str:
    """SHA-256 dei BIT delle hidden della cache (ordine per qid): non dipende dal formato di torch.save."""
    h = hashlib.sha256()
    for qid in sorted(voci):
        hid, ini = voci[qid]
        h.update(qid.encode())
        h.update(int(ini).to_bytes(4, "little"))
        h.update(hid.contiguous().view(__import__("torch").int16).numpy().tobytes())
    return h.hexdigest()


def codifica_domande_cpu(scelte: list[dict], cache: Path, threads: int) -> dict:
    """Hidden di layer 12 delle domande (template ``Query: {q}``) col backbone su CPU; cache riprendibile."""
    import torch
    from transformers import AutoTokenizer

    import ar
    from ar.model.backbone import Backbone
    from ar.train import data as D

    torch.set_num_threads(threads)
    assert not torch.cuda.is_available(), "la GPU non deve essere visibile"
    cfg = ar.config.load(RADICE / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.da_copia(
        str(RADICE / "resources" / "troncati" / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device="cpu", attn_impl="sdpa"
    )
    chiave = {"template": D.TEMPLATE_DOMANDA, "max_token": D.MAX_TOKEN_DOMANDA}
    voci, cos_min = {}, None
    if cache.is_file():
        dati = torch.load(cache, weights_only=False)
        if dati.get("chiave") == chiave:
            voci, cos_min = dati["voci"], dati.get("controllo_coseno_min")

    def codifica(testo: str):
        ids, ini = D.codifica_domanda(tok, testo, D.TEMPLATE_DOMANDA, D.MAX_TOKEN_DOMANDA)
        with torch.no_grad():
            h = bb.encode(torch.from_numpy(ids.astype(np.int64)).unsqueeze(0))[0].cpu()
        return h, ini

    if cos_min is None and CACHE_DEV_GPU.is_file():  # controllo: CPU contro la cache GPU di domande dev
        gpu = torch.load(CACHE_DEV_GPU, weights_only=False)["voci"]
        cs = []
        for line in DEV_PER_CONTROLLO.read_text("utf-8").splitlines()[:40]:
            q = json.loads(line)
            if q["qid"] in gpu and len(cs) < 3:
                h, ini = codifica(q["question"])
                h0, i0 = gpu[q["qid"]]
                cs.append(float(torch.nn.functional.cosine_similarity(h.float()[ini:], h0.float()[i0:], dim=-1).min()))
        cos_min = min(cs) if cs else None
        print("controllo coseno CPU vs cache GPU (min su", len(cs), "domande dev):", cos_min, flush=True)

    t0, fatte = time.time(), 0
    for q in scelte:
        if q["qid"] in voci:
            continue
        voci[q["qid"]] = codifica(q["question"])
        fatte += 1
        if fatte % 20 == 0:
            torch.save({"chiave": chiave, "voci": voci, "controllo_coseno_min": cos_min}, cache)
            print(f"  {len(voci)}/{len(scelte)} domande, {(time.time() - t0) / fatte:.1f} s l'una", flush=True)
    dati = {
        "chiave": chiave,
        "voci": voci,
        "controllo_coseno_min": cos_min,
        "dispositivo": "cpu",
        "nota": "hidden layer 12 codificate su CPU (bf16, sdpa); controllo_coseno_min contro la cache GPU di 3 domande dev",
    }
    torch.save(dati, cache)
    return dati


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def prepara(args):
    """Documenti ammessi, corpus, pool e domande scelte (deterministico)."""
    from ar.train import data as D
    from ar.train import hidden as H

    manifest = H.leggi_manifest(args.hidden_dir).get("documenti", {})
    split = D.split_dei_documenti()
    fetta = documenti_fetta()
    ruoli = ruoli_dei_documenti()
    ammessi = verifica_documenti_train(sorted(manifest), split, set(manifest), fetta, ruoli)
    corpus = carica_corpus(args.hidden_dir, ammessi)
    docs = documenti_da_corpus(corpus)
    pool, st_pool = leggi_pool(
        SORGENTI, VALIDE, set(ammessi), lambda d: docs[d].testo, lambda d: docs[d].off
    )
    scelte, st_camp = campiona(pool, args.seme, args.n)
    return ammessi, corpus, docs, scelte, {"pool": st_pool, "campionamento": st_camp, "fetta_in_train": sorted(fetta & set(ammessi)), "ruoli_documenti_ammessi": dict(Counter(ruoli[d] for d in ammessi))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seme", type=int, default=SEME)
    p.add_argument("--n", type=int, default=N_DOMANDE)
    p.add_argument("--hidden-dir", type=Path, default=HIDDEN_DIR)
    p.add_argument("--uscita", type=Path, default=USCITA)
    p.add_argument("--cache-domande", type=Path, default=CACHE_DOMANDE)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--solo-codifica", action="store_true", help="codifica le domande su CPU e si ferma")
    p.add_argument("--senza-head", action="store_true", help="neg_head null (nessuna codifica delle domande)")
    p.add_argument("--forza", action="store_true", help="sovrascrive un file gia' congelato")
    a = p.parse_args(argv)
    meta_p = a.uscita.with_name(a.uscita.stem + ".meta.json")
    if not a.solo_codifica and (a.uscita.exists() or meta_p.exists()) and not a.forza:
        print(f"{a.uscita} esiste gia' (congelato): usa --forza per sovrascriverlo", file=sys.stderr)
        return 1
    priorita = priorita_bassa()
    print("priorita' processo (letta):", priorita, "| thread:", a.threads, flush=True)
    import torch

    assert not torch.cuda.is_available(), "la GPU e' visibile: questo script e' solo CPU"
    torch.set_num_threads(a.threads)

    t0 = time.time()
    ammessi, corpus, docs, scelte, info = prepara(a)
    print(f"{len(ammessi)} documenti di train, {len(scelte)} domande scelte ({time.time() - t0:.0f} s)", flush=True)
    a.uscita.parent.mkdir(parents=True, exist_ok=True)

    if a.solo_codifica:
        codifica_domande_cpu(scelte, a.cache_domande, a.threads)
        print("cache domande:", a.cache_domande)
        return 0

    # ---- BM25 su tutto il corpus di train
    t1 = time.time()
    bm = BM25Documento(corpus)
    print(f"indice BM25: {len(bm.indice.pezzi)} pezzi ({time.time() - t1:.0f} s)", flush=True)
    indice_doc = {d: i for i, d in enumerate(corpus.doc_ids)}

    def bm25_fn(q, doc):
        base = doc.base
        return [(x - base, y - base) for x, y, _ in bm.ranking(q["question"], q["lingua"], indice_doc[q["doc_id"]])]

    # ---- head
    meta_head: dict = {"calcolata": False}
    head_fn = None
    senza_cache = 0
    if not a.senza_head and a.cache_domande.is_file():
        dati = torch.load(a.cache_domande, weights_only=False)
        voci = dati["voci"]
        testa = TestaCPU(a.checkpoint, a.hidden_dir)
        def head_fn(q, doc):
            # un solo calcolo per domanda: 400 picchi (l'oro ne occupa 1-2)
            if q["qid"] not in voci:
                return []
            h, ini = voci[q["qid"]]
            return [(x, y) for x, y, _ in testa.picchi(doc, h, ini, 400)]

        senza_cache = sum(1 for q in scelte if q["qid"] not in voci)
        meta_head = {
            "calcolata": True,
            "dispositivo": "cpu",
            "checkpoint": str(a.checkpoint.relative_to(RADICE)),
            "sha256_checkpoint": sha256_file(a.checkpoint),
            "domande_senza_hidden_in_cache": senza_cache,
            "cache_domande": str(a.cache_domande.relative_to(RADICE)),
            "sha256_bit_cache_domande": sha_cache(voci),
            "controllo_coseno_min_cpu_vs_gpu": dati.get("controllo_coseno_min"),
            "chiavi": "fp16 come calcola_keys; smoothing 15; NMS raggio 48; finestre 96; n_picchi 400; senza prior (costante nel doc)",
        }
    else:
        meta_head = {
            "calcolata": False,
            "motivo": "--senza-head" if a.senza_head else f"cache delle domande assente ({a.cache_domande})",
            "come_completarla": "lanciare con --solo-codifica (CPU, riprendibile) e poi di nuovo senza --senza-head, con --forza",
        }

    righe, st_righe = costruisci_righe(scelte, docs, ammessi, a.seme, bm25_fn=bm25_fn, head_fn=head_fn)
    dati_file = serializza(righe)
    a.uscita.write_bytes(dati_file)
    sha = sha256_file(a.uscita)
    per_tl = Counter(f"{r['tipo']}|{r['lingua']}" for r in righe)
    soprap = [r["sovrapposizione_lessicale"] for r in righe]
    meta = {
        "versione": VERSIONE,
        "creato": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seme": a.seme,
        "sha256_coppie_jsonl": sha,
        "n_righe": len(righe),
        "n_documenti_distinti": len({r["doc_id"] for r in righe}),
        "parametri": {
            "n_obiettivo": a.n,
            "finestra_token": FINESTRA,
            "raggio_nms": RAGGIO_NMS,
            "smoothing": SMOOTHING,
            "min_caratteri_risposta_per_escludere_i_negativi": MIN_CAR_RISPOSTA,
            "frazione_esclusi_max_finestre_casuali": FRAZIONE_ESCLUSI_MAX,
            "sorgenti_domande": [str(s.relative_to(RADICE)) for s in SORGENTI],
            "valide": str(VALIDE.relative_to(RADICE)),
            "hidden_dir": str(a.hidden_dir.relative_to(RADICE)),
            "bm25": "E.IndiceBM25 su E.pezzi_dei_blocchi del corpus di train (348 documenti), indice della lingua della domanda",
        },
        "conteggi_per_tipo_lingua": dict(sorted(per_tl.items())),
        "conteggi_per_tipo": dict(sorted(Counter(r["tipo"] for r in righe).items())),
        "conteggi_per_lingua": dict(sorted(Counter(r["lingua"] for r in righe).items())),
        "negativi_null": st_righe["nulli"],
        "negativi_null_per_tipo": {
            n: dict(sorted(Counter(r["tipo"] for r in righe if r[n] is None).items())) for n in NEGATIVI
        },
        "sovrapposizione_lessicale_finestra": {
            "media": round(float(np.mean(soprap)), 4),
            "quota_<=0.25": round(float(np.mean([s <= 0.25 for s in soprap])), 4),
            "quota_==0": round(float(np.mean([s == 0 for s in soprap])), 4),
        },
        "scarti_e_statistiche": {**info, **{k: v for k, v in st_righe.items() if k != "nulli"}},
        "head": meta_head,
        "coordinate": (
            "doc = doc_id; a/b = token GLOBALI sul corpus ordinato per doc_id (doc_ids/limiti qui sotto), b esclusivo: "
            "token locale = a - limiti[doc_ids.index(doc)]; c0/c1 = caratteri nel text.txt del documento "
            "[offsets[a,0], offsets[b-1,1]); span_oro = answer_char_spans[0] (caratteri)"
        ),
        "doc_ids": corpus.doc_ids,
        "limiti": [int(x) for x in corpus.limiti],
        "priorita_processo": priorita,
        "thread_torch": a.threads,
        "durata_s": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True) + "\n", "utf-8")
    print(json.dumps({k: meta[k] for k in ("sha256_coppie_jsonl", "n_righe", "conteggi_per_tipo_lingua", "negativi_null")}, indent=1))
    print("file:", a.uscita)
    return 0


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Il processo CLI prepara le coppie solo su CPU.
    raise SystemExit(main())
