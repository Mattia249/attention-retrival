"""Baseline late chunking (jina-embeddings-v3).

Fase: M0-S3-T3 (licenza e adapter: V10).
Contratto: docs/01-architettura-e-repository.md#areval-m0 e docs/04 (Baseline).

Late chunking: il documento si codifica per intero, a finestre sovrapposte di al piu' 8.192
token jina (prefisso di task incluso), e ogni pezzo prende la media dei token DOPO il contesto
del transformer. I pezzi sono i blocchi di layout di ``E.pezzi_dei_blocchi`` (stessa
granularita' di BM25 e della head). Metriche e budget: ``ar.train.eval_rapida``.

Verificato in V10 (runs/2026-11-23-embeddings/REPORT.md):
- caricamento con ``trust_remote_code`` e ``torch_dtype`` (il kwarg ``dtype`` fallisce);
- adapter con ``adapter_mask`` sul forward (``model._adaptation_map``); per i passaggi il
  prefisso di task (``model._task_instructions``) si scrive nel testo, come in V10;
- per le query ``encode(task=...)`` aggiunge il prefisso da solo (``modeling_lora.py``).

Il modello e' iniettato (protocollo :class:`Modello`): nei test si usano finti, il caricamento
vero e' :func:`carica_jina` e non gira nei test.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ar.train import data as D
from ar.train import eval_rapida as E

MODELLO = "jinaai/jina-embeddings-v3"
TASK_PASSAGE = "retrieval.passage"
TASK_QUERY = "retrieval.query"
MAX_TOKEN = 8192
SOVRAPPOSIZIONE = 1024
TOP_K = 400
BUDGET_EXTRA = (1024, 4096, 8192, 12288)
# da incrementare se cambiano finestre, containment o pooling: invalida la cache su disco
VERSIONE_CACHE = 1


class Modello(Protocol):
    """Interfaccia del modello: il caricamento vero e i finti dei test la implementano."""

    nome: str
    revisione: str
    prefisso_passage: str
    dimensione: int

    def token_embeddings(self, ids: list[int], task: str) -> np.ndarray:
        """Embedding per token ``[len(ids), dimensione]`` del forward con l'adapter ``task``."""
        ...

    def encode(self, testi: list[str], task: str) -> np.ndarray:
        """Embedding per frase ``[n, dimensione]`` (pooling e prefisso di task del modello)."""
        ...


def _lunghezza(testo_tokenizzato_jina) -> int:
    if isinstance(testo_tokenizzato_jina, (int, np.integer)):
        return int(testo_tokenizzato_jina)
    return len(testo_tokenizzato_jina)


# ---------------------------------------------------------------------------
# finestre del documento e assegnazione dei pezzi (funzioni pure, testate)
# ---------------------------------------------------------------------------


def finestre_documento(
    testo_tokenizzato_jina,
    max_token: int = MAX_TOKEN,
    sovrapposizione: int = SOVRAPPOSIZIONE,
    *,
    token_fissi: int = 0,
) -> list[tuple[int, int]]:
    """Finestre ``[s, e)`` sui token del testo (senza CLS, prefisso di task e SEP).

    ``testo_tokenizzato_jina``: gli id jina del testo, o il loro numero. ``token_fissi`` sono i
    token che ogni forward aggiunge alla finestra (CLS, prefisso di task, SEP): ogni finestra
    rispetta ``(e - s) + token_fissi <= max_token``. Due finestre consecutive si sovrappongono di
    ``sovrapposizione`` token; l'ultima puo' sovrapporsi di piu'.
    """
    n = _lunghezza(testo_tokenizzato_jina)
    w = max_token - token_fissi
    if token_fissi < 0 or not 0 <= sovrapposizione < w:
        raise ValueError(
            f"finestre: max_token={max_token}, token_fissi={token_fissi}, "
            f"sovrapposizione={sovrapposizione}"
        )
    if n == 0:
        return []
    passo = w - sovrapposizione
    out: list[tuple[int, int]] = []
    s = 0
    while True:
        e = min(s + w, n)
        out.append((s, e))
        if e >= n:
            return out
        s += passo


def assegna_finestre(
    intervalli: list[tuple[int, int] | None], finestre: list[tuple[int, int]]
) -> list[int | None]:
    """Per ogni pezzo ``[i, j)`` (token di testo) la finestra che lo contiene per intero, quella
    dove e' piu' centrale: massimo di ``min(i - s, e - j)``. A parita' vince la prima.

    ``None`` (pezzo senza token jina) resta ``None``. Un pezzo che non sta in nessuna finestra
    e' un errore: con sovrapposizione >= lunghezza del pezzo non puo' succedere.
    """
    out: list[int | None] = []
    for iv in intervalli:
        if iv is None:
            out.append(None)
            continue
        i, j = iv
        migliore: int | None = None
        distanza = -1
        for k, (s, e) in enumerate(finestre):
            if s <= i and j <= e:
                d = min(i - s, e - j)
                if d > distanza:
                    migliore, distanza = k, d
        if migliore is None:
            raise ValueError(f"pezzo di token {i}:{j} non contenuto in nessuna finestra")
        out.append(migliore)
    return out


# ---------------------------------------------------------------------------
# tokenizzazione del documento (prefisso e testo insieme, come V10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentoJina:
    cls: int
    sep: int
    prefisso: list[int]  # id del prefisso di task (senza speciali)
    testo_ids: list[int]  # id del testo (senza speciali e prefisso)
    ts: np.ndarray  # int64 [n]: inizio del token nel testo, spazi tolti
    te: np.ndarray  # int64 [n]: fine del token nel testo (== ts se il token e' vuoto)


def _span_pulito(testo: str, s: int, e: int) -> tuple[int, int]:
    """Toglie gli spazi ai bordi di uno span: il tokenizer puo' includere lo spazio iniziale."""
    while s < e and testo[s].isspace():
        s += 1
    while e > s and testo[e - 1].isspace():
        e -= 1
    return s, e


def tokenizza_documento_jina(tokenizer, prefisso: str, testo: str) -> DocumentoJina:
    """Prefisso e testo tokenizzati insieme; gli offset tornano relativi al solo testo.

    I token del prefisso sono i primi con fine <= ``len(prefisso)``; il resto sono token del
    testo. Nessun troncamento: il documento intero entra qui, le finestre si fanno dopo.
    """
    full = prefisso + testo
    lp = len(prefisso)
    enc = tokenizer(full, return_offsets_mapping=True, add_special_tokens=True)
    ids = [int(i) for i in enc["input_ids"]]
    offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    if len(ids) < 2 or len(ids) != len(offs) or offs[0] != (0, 0) or offs[-1] != (0, 0):
        raise ValueError("tokenizzatore: servono CLS e SEP con offset (0, 0)")
    k = 1
    while k < len(ids) - 1 and offs[k][1] <= lp:
        k += 1
    ts: list[int] = []
    te: list[int] = []
    testo_ids: list[int] = []
    for i in range(k, len(ids) - 1):
        s, e = _span_pulito(full, *offs[i])
        if s < lp:
            raise ValueError(f"token {i} a cavallo del prefisso: offset {offs[i]}")
        testo_ids.append(ids[i])
        ts.append(s - lp)
        te.append(e - lp)
    return DocumentoJina(
        cls=ids[0],
        sep=ids[-1],
        prefisso=ids[1:k],
        testo_ids=testo_ids,
        ts=np.asarray(ts, dtype=np.int64),
        te=np.asarray(te, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# indice per documento (late chunking) e cache su disco
# ---------------------------------------------------------------------------


def _spans_locali(corpus, doc_idx: int, pezzi_doc: list[tuple[int, int, int]]):
    """Span di caratteri ``(inizio, fine)`` di ogni pezzo, dagli offset Qwen del corpus."""
    s = int(corpus.limiti[doc_idx])
    off = corpus.offsets[doc_idx]
    return [(int(off[a - s, 0]), int(off[b - s - 1, 1])) for _, a, b in pezzi_doc]


def _matrice_documento(
    doc_idx: int,
    corpus,
    modello: Modello,
    tokenizer,
    spans: list[tuple[int, int]],
    max_token: int,
    sovrapposizione: int,
) -> np.ndarray:
    testo = corpus.testi[corpus.doc_ids[doc_idx]]
    dt = tokenizza_documento_jina(tokenizer, modello.prefisso_passage, testo)
    fissi = 2 + len(dt.prefisso)  # CLS, prefisso di task, SEP
    finestre = finestre_documento(dt.testo_ids, max_token, sovrapposizione, token_fissi=fissi)
    # token jina il cui span e' DENTRO il pezzo (containment, come da contratto)
    contenuti: list[np.ndarray] = []
    for cs, ce in spans:
        j = np.flatnonzero((dt.ts >= cs) & (dt.te <= ce) & (dt.te > dt.ts))
        contenuti.append(j)
    intervalli = [(int(j[0]), int(j[-1]) + 1) if j.size else None for j in contenuti]
    assegnate = assegna_finestre(intervalli, finestre)

    dim = int(modello.dimensione)
    mat = np.zeros((len(spans), dim), dtype=np.float32)
    per_finestra: dict[int, list[int]] = {}
    for p, k in enumerate(assegnate):
        if k is not None:
            per_finestra.setdefault(k, []).append(p)
    for k in sorted(per_finestra):
        s, e = finestre[k]
        ids = [dt.cls, *dt.prefisso, *dt.testo_ids[s:e], dt.sep]
        if len(ids) > max_token:
            raise ValueError(f"finestra di {len(ids)} token oltre il massimo {max_token}")
        h = np.asarray(modello.token_embeddings(ids, TASK_PASSAGE), dtype=np.float32)
        if h.shape != (len(ids), dim):
            raise ValueError(f"forward: forma {h.shape}, attesa {(len(ids), dim)}")
        for p in per_finestra[k]:
            # il token di testo j sta alla posizione 1 + len(prefisso) + (j - s)
            pos = 1 + len(dt.prefisso) + (contenuti[p] - s)
            v = h[pos].mean(axis=0)  # pooling medio dopo il contesto
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                mat[p] = v / nrm
    # le righe zero sono i pezzi senza token jina (o con vettore nullo): classifica le esclude
    return mat


def _chiave_cache(
    modello: Modello, tokenizer, testo: str, spans, max_token: int, sovrapposizione: int
) -> str:
    dati = {
        "versione": VERSIONE_CACHE,
        "modello": modello.nome,
        "revisione": modello.revisione,
        "tokenizzatore": str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__)),
        "prefisso": modello.prefisso_passage,
        "max_token": max_token,
        "sovrapposizione": sovrapposizione,
        "testo_sha256": D.sha256_testo(testo),
        "pezzi": [[cs, ce] for cs, ce in spans],  # span locali al documento, non indici globali
    }
    grezzo = json.dumps(dati, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(grezzo).hexdigest()


def _leggi_cache(path: Path, n: int, dim: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with np.load(path) as z:
            mat = np.asarray(z["matrice"], dtype=np.float32)
    except (OSError, KeyError, ValueError):
        return None
    return mat if mat.shape == (n, dim) else None


def _scrivi_cache(path: Path, mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")  # np.savez vuole l'estensione .npz
    np.savez(tmp, matrice=mat)
    os.replace(tmp, path)


def index_document(
    doc_idx: int,
    corpus,
    modello: Modello,
    tokenizer,
    *,
    pezzi: list[tuple[int, int, int]],
    cache_dir: str | Path | None = None,
    max_token: int = MAX_TOKEN,
    sovrapposizione: int = SOVRAPPOSIZIONE,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """``(matrice [n_pezzi, dim] float32 L2-normalizzata, [(doc, a, b)])`` del documento.

    I pezzi sono quelli di ``pezzi`` con ``doc == doc_idx``, nello stesso ordine; ``a``, ``b``
    sono token globali del corpus. Un pezzo senza token jina ha riga zero e non viene mai
    restituito da :func:`classifica`. Con ``cache_dir`` il risultato va su disco (chiave su
    modello, parametri, testo e span locali); ``None`` non scrive nulla.
    """
    dim = int(modello.dimensione)
    pezzi_doc = [(int(d), int(a), int(b)) for d, a, b in pezzi if int(d) == doc_idx]
    if not pezzi_doc:
        return np.zeros((0, dim), dtype=np.float32), []
    spans = _spans_locali(corpus, doc_idx, pezzi_doc)
    testo = corpus.testi[corpus.doc_ids[doc_idx]]
    file_cache: Path | None = None
    if cache_dir is not None:
        chiave = _chiave_cache(modello, tokenizer, testo, spans, max_token, sovrapposizione)
        file_cache = Path(cache_dir) / f"{chiave}.npz"
        mat = _leggi_cache(file_cache, len(pezzi_doc), dim)
        if mat is not None:
            return mat, pezzi_doc
    mat = _matrice_documento(doc_idx, corpus, modello, tokenizer, spans, max_token, sovrapposizione)
    if file_cache is not None:
        _scrivi_cache(file_cache, mat)
    return mat, pezzi_doc


# ---------------------------------------------------------------------------
# query e ricerca
# ---------------------------------------------------------------------------


def embedda_query(domande: list[str], modello: Modello, tokenizer) -> np.ndarray:
    """Vettori delle domande ``[n, dim]`` L2-normalizzati, adapter ``retrieval.query``.

    Il prefisso di task della query lo aggiunge ``encode`` del modello: qui non si aggiunge nulla,
    altrimenti sarebbe doppio. Il pooling e' quello di ``encode`` (medio su tutti i token). Il
    ``tokenizer`` non serve a questo percorso; resta nella firma del contratto.
    """
    if not domande:
        return np.zeros((0, int(modello.dimensione)), dtype=np.float32)
    v = np.asarray(modello.encode(list(domande), TASK_QUERY), dtype=np.float32)
    v = v.reshape(len(domande), -1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def classifica(
    domanda_vec,
    matrice_tutti: np.ndarray,
    pezzi: list[tuple[int, int, int]],
    *,
    top_k: int = TOP_K,
    valido: np.ndarray | None = None,
) -> list[tuple[int, int, int, float]]:
    """I ``top_k`` pezzi del corpus per coseno con la domanda, ``[(doc, a, b, punteggio)]``.

    Ordine decrescente; a parita' di punteggio vince l'indice minore. Le righe zero (pezzi senza
    token jina) hanno punteggio ``-inf`` e non vengono mai restituite, neppure se il coseno
    degli altri e' negativo.
    """
    m = np.asarray(matrice_tutti, dtype=np.float32)
    if m.shape[0] != len(pezzi):
        raise ValueError(f"matrice con {m.shape[0]} righe, pezzi {len(pezzi)}")
    q = np.asarray(domanda_vec, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-9)
    punteggi = m @ q
    if valido is None:  # la maschera si puo' calcolare una volta per tutte le domande
        valido = np.linalg.norm(m, axis=1) > 0
    punteggi = np.where(valido, punteggi, -np.inf)
    k = min(top_k, int(valido.sum()))
    ordine = np.argsort(-punteggi, kind="stable")[:k]
    return [
        (int(pezzi[i][0]), int(pezzi[i][1]), int(pezzi[i][2]), float(punteggi[i])) for i in ordine
    ]


def valuta_late_chunking(
    corpus,
    domande: list[dict],
    sistema: str = "late_chunking",
    *,
    modello: Modello,
    tokenizer,
    pezzi: list[tuple[int, int, int]] | None = None,
    estrazioni: str | Path | None = None,
    cache_dir: str | Path | None = None,
    max_token: int = MAX_TOKEN,
    sovrapposizione: int = SOVRAPPOSIZIONE,
    budget: int = E.BUDGET,
    budget_extra: tuple[int, ...] = BUDGET_EXTRA,
    top_k: int = TOP_K,
) -> list[dict]:
    """Una riga di metriche per domanda, come :func:`ar.train.eval_rapida.valuta_bm25`.

    Il corpus indicizzato e' tutto ``corpus`` (come BM25). La latenza di ogni domanda include
    l'embedding della domanda e la classifica; l'indicizzazione del corpus e' a parte
    (``secondi_indice_corpus`` nella prima riga).
    """
    t0 = time.perf_counter()
    if pezzi is None:
        pezzi = E.pezzi_dei_blocchi(corpus, estrazioni)
    mats: list[np.ndarray] = []
    pezzi_tutti: list[tuple[int, int, int]] = []
    for di in range(len(corpus.doc_ids)):
        m, pz = index_document(
            di,
            corpus,
            modello,
            tokenizer,
            pezzi=pezzi,
            cache_dir=cache_dir,
            max_token=max_token,
            sovrapposizione=sovrapposizione,
        )
        mats.append(m)
        pezzi_tutti.extend(pz)
    matrice = np.concatenate(mats) if mats else np.zeros((0, int(modello.dimensione)), np.float32)
    secondi_indice = time.perf_counter() - t0

    budgets = sorted({budget, *budget_extra})
    valido = np.linalg.norm(matrice, axis=1) > 0
    righe: list[dict] = []
    for q in domande:
        t1 = time.perf_counter()
        qv = embedda_query([q["question"]], modello, tokenizer)[0]
        fin = classifica(qv, matrice, pezzi_tutti, top_k=top_k, valido=valido)
        r = E._base(q, sistema)
        r.update(E._riga_metriche(fin, corpus, q, budgets, budget))
        r["latenza_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        righe.append(r)
    if righe:
        righe[0]["secondi_indice_corpus"] = round(secondi_indice, 2)
    return righe


# ---------------------------------------------------------------------------
# caricamento vero (non usato nei test: GPU e rete)
# ---------------------------------------------------------------------------


class JinaModello:
    """Adattatore di jina-embeddings-v3 con l'interfaccia :class:`Modello`."""

    nome = MODELLO

    def __init__(
        self,
        model,
        device: str,
        revisione: str,
        *,
        dtype_caricamento: str = "non registrato",
        errori_caricamento: list[str] | None = None,
    ):
        self._model = model
        self._device = device
        self.revisione = revisione
        # variante di caricamento che ha funzionato (vedi _varianti_dtype) e quelle fallite
        self.dtype_caricamento = dtype_caricamento
        self.errori_caricamento = list(errori_caricamento or [])
        self.prefisso_passage = model._task_instructions[TASK_PASSAGE]
        self.dimensione = int(model.config.hidden_size)

    def token_embeddings(self, ids: list[int], task: str) -> np.ndarray:
        import torch

        x = torch.tensor([ids], dtype=torch.long, device=self._device)
        mask = torch.ones_like(x)
        adapter = torch.full(
            (1,), self._model._adaptation_map[task], dtype=torch.int32, device=self._device
        )
        with torch.inference_mode():
            out = self._model(input_ids=x, attention_mask=mask, adapter_mask=adapter)
        return out[0][0].float().cpu().numpy()

    def encode(self, testi: list[str], task: str) -> np.ndarray:
        return np.asarray(self._model.encode(testi, task=task, convert_to_numpy=True, batch_size=1))


def _varianti_dtype(torch, cuda: bool) -> list[tuple[str, dict]]:
    """Varianti di caricamento in cascata, come V10: ``(descrizione, kwargs)``.

    Il remote code di jina non accetta sempre ``dtype``. Un oggetto ``torch.dtype`` passato
    come ``torch_dtype`` rompe il suo ``hasattr(torch, ...)`` (TypeError), quindi c'e' anche la
    variante con la stringa. ``{}`` carica in fp32 e la dtype si allinea dopo.
    """
    obj = torch.float16 if cuda else torch.float32
    nome = "float16" if cuda else "float32"
    return [
        (f"dtype={nome}", {"dtype": obj}),
        (f"torch_dtype='{nome}'", {"torch_dtype": nome}),
        (f"torch_dtype={nome} (oggetto)", {"torch_dtype": obj}),
        ("default", {}),
    ]


def _carica_in_cascata(auto_model, torch, cuda: bool):
    """``(modello, descrizione_variante, errori)``: la prima variante che non solleva."""
    errori: list[str] = []
    for descrizione, kwargs in _varianti_dtype(torch, cuda):
        try:
            model = auto_model.from_pretrained(
                MODELLO, trust_remote_code=True, local_files_only=True, **kwargs
            )
        except (TypeError, ValueError, AttributeError) as e:
            errori.append(f"{descrizione}: {type(e).__name__}: {str(e)[:120]}")
            continue
        return model, descrizione, errori
    raise RuntimeError("nessuna variante di caricamento ha funzionato: " + "; ".join(errori))


def _allinea_dtype(model, cuda: bool) -> None:
    """Su cuda fp16, su cpu fp32: si converte se il caricamento ha lasciato un'altra dtype."""
    import torch

    dtype = next(iter(model.parameters())).dtype
    if cuda and dtype != torch.float16:
        model.half()
    if not cuda and dtype != torch.float32:
        model.float()


def carica_jina(device: str = "cpu"):
    """``(JinaModello, tokenizer)`` dalla cache locale (``local_files_only``).

    Su cuda: fp16 e controllo ``rifiuta_se_strata`` (Strata occupa la GPU). Su cpu: fp32.
    La variante di caricamento che ha funzionato finisce in ``JinaModello.dtype_caricamento``.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer, PreTrainedModel

    # transformers 5.x legge ``all_tied_weights_keys`` dopo il caricamento; il codice remoto di jina
    # (flash-implementation) non lo imposta: un default vuoto a livello di classe lo risolve
    # (verificato con transformers 5.24.0: il modello carica e il forward torna [n, 1024]).
    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        PreTrainedModel.all_tied_weights_keys = {}

    cuda = device.startswith("cuda")
    if cuda:
        from ar.gpu_guard import rifiuta_se_strata

        rifiuta_se_strata("late_chunking")
    tok = AutoTokenizer.from_pretrained(MODELLO, trust_remote_code=True, local_files_only=True)
    model, descrizione, errori = _carica_in_cascata(AutoModel, torch, cuda)
    model = model.to(device)
    _allinea_dtype(model, cuda)
    model = model.eval()
    revisione = getattr(model.config, "_commit_hash", None) or "sconosciuta"
    jm = JinaModello(
        model,
        device,
        revisione=revisione,
        dtype_caricamento=descrizione,
        errori_caricamento=errori,
    )
    return jm, tok
