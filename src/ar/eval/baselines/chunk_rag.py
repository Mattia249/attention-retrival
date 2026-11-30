"""Baseline RAG a chunk con reranker (M0-S3-T3; prompt e pooling da V12).

Pipeline (docs/04, "Baseline"): chunk da ``TOKEN_CHUNK`` token con sovrapposizione di
``SOVRAPPOSIZIONE``, sui token globali di ``CorpusDev`` come nel resto del codice; embedding
denso con Qwen3-Embedding-0.6B (ultimo token + L2); top-``K_DENSO`` per coseno; ibrido
opzionale con BM25 sugli stessi chunk, fuso con RRF (k=60); rerank con Qwen3-Reranker-0.6B
dei primi ``N_RERANK`` candidati. Le righe hanno il formato di
``ar.train.eval_rapida.valuta_bm25``.

Prompt e pooling dell'embedder sono copiati da ``scripts/verifiche_embeddings.py`` (``v12``):
``scripts`` non e' un pacchetto, quindi le costanti non si importano. Il reranker usa per
default il formato UFFICIALE di Qwen3-Reranker (README della snapshot); ``formato_rerank="v12"``
e' il vecchio formato, solo per confronto. I modelli si caricano solo al primo uso e con
``local_files_only=True``; su un device ``cuda`` si chiede prima la guardia Strata.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from ar.train import eval_rapida as E

TOKEN_CHUNK = 512
SOVRAPPOSIZIONE = 64
K_DENSO = 50
K_RRF = 60
N_RERANK = 50
MAX_LEN_CHUNK = 640  # token del tokenizer dell'embedder per un chunk (chunk da 512 + margine)
MAX_LEN_QUERY = 8192  # come v12
MAX_LEN_RERANK = 1024
BATCH = 8
BUDGETS = [1024, 2048, 4096, 8192, 12288]
BUDGET = 2048

QWEN_EMB = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RERANK = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

# Formato del reranker. "ufficiale" (default): il template di README e chat_template.jinja della
# snapshot di Qwen3-Reranker-0.6B. "v12": il formato di scripts/verifiche_embeddings.py, solo per
# confronto. Il formato non ufficiale indebolirebbe la baseline, quindi non e' il default.
FORMATO_RERANK_DEFAULT = "ufficiale"
FORMATI_RERANK = ("ufficiale", "v12")
PREFIX_UFFICIALE = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX_UFFICIALE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Quanti input sono stati troncati al massimo di modello (per la relazione, non per la logica).
TRONCATI = {"chunk_embedder": 0, "passaggi_rerank": 0}


# ---------------------------------------------------------------------------
# chunk e testo (funzioni pure, testate)
# ---------------------------------------------------------------------------


def costruisci_chunk(
    corpus: E.CorpusDev, token_chunk: int = TOKEN_CHUNK, sovrapposizione: int = SOVRAPPOSIZIONE
) -> list[tuple[int, int, int]]:
    """``[(doc, a, b)]`` in token globali, per documento crescente e per inizio crescente.

    Passo ``token_chunk - sovrapposizione``: consecutivi si sovrappongono di esattamente
    ``sovrapposizione`` token. L'ultimo chunk termina alla fine del documento e puo' essere piu'
    corto, ma ha sempre piu' di ``sovrapposizione`` token: non e' mai contenuto nel precedente.
    Un documento vuoto non ha chunk. Un chunk si salta solo se tutti i suoi token sono esclusi.
    Un chunk non attraversa mai due documenti.
    """
    if token_chunk <= 0 or not 0 <= sovrapposizione < token_chunk:
        raise ValueError("serve 0 <= sovrapposizione < token_chunk")
    passo = token_chunk - sovrapposizione
    out: list[tuple[int, int, int]] = []
    for di in range(len(corpus.doc_ids)):
        s, e = int(corpus.limiti[di]), int(corpus.limiti[di + 1])
        if e == s:
            continue
        a = s
        while True:
            b = min(a + token_chunk, e)
            if not corpus.esclusi[a:b].all():
                out.append((di, a, b))
            if b == e:
                break
            a += passo
    return out


def testo_chunk(corpus: E.CorpusDev, chunk: tuple[int, int, int]) -> str:
    """Testo del chunk dai char-offset del primo e dell'ultimo token (nessuna ri-tokenizzazione).

    Stessa formula di ``E.IndiceBM25`` e ``E.copertura_oro``: i tre usano gli stessi confini.
    """
    di, a, b = chunk
    s = int(corpus.limiti[di])
    if not s <= a < b <= int(corpus.limiti[di + 1]):
        raise ValueError(f"chunk {chunk} fuori dal documento {di}")
    off = corpus.offsets[di]
    testo = corpus.testi[corpus.doc_ids[di]]
    return testo[int(off[a - s, 0]) : int(off[b - s - 1, 1])]


def _dtype_di(device: str) -> str:
    """fp16 su cuda, fp32 altrove: il dtype con cui lavora il modello (e la cache)."""
    return "float16" if str(device).startswith("cuda") else "float32"


def chiave_cache(
    nome_modello: str,
    token_chunk: int,
    sovrapposizione: int,
    chunks: list[tuple[int, int, int]],
    testi: list[str],
    dtype: str = "float32",
) -> str:
    """Hash di cio' che determina i vettori dei chunk: modello, passo, lista, testi, max, dtype.

    Il dtype conta: fp16 su GPU e fp32 su CPU danno vettori diversi di poco, e non devono
    scambiarsi la cache.
    """
    chunks_arr = np.asarray(chunks, dtype=np.int64).reshape(-1, 3)
    payload = {
        "modello": nome_modello,
        "token_chunk": token_chunk,
        "sovrapposizione": sovrapposizione,
        "max_length": MAX_LEN_CHUNK,
        "dtype": dtype,
        "chunks": hashlib.sha256(chunks_arr.tobytes()).hexdigest(),
        "testi": hashlib.sha256("\x00".join(testi).encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _normalizza(x: np.ndarray) -> np.ndarray:
    norme = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norme, 1e-12)


def _primi(punteggi: np.ndarray, k: int) -> list[int]:
    """Indici dei ``k`` punteggi piu' alti, decrescenti (a parita' vince l'indice basso)."""
    return [int(i) for i in np.argsort(-punteggi, kind="stable")[:k]]


def _rrf_chunk(liste: list[list[int]], k: int = K_RRF) -> list[tuple[int, float]]:
    """RRF tra liste di indici di chunk (rango 1..): ``[(indice, punteggio)]`` senza duplicati.

    Qui le due liste contengono gli stessi chunk, quindi la fusione e' per indice esatto. Non si
    usa la regola per sovrapposizione di ``scripts/diagnosi_indexer.rrf``: con chunk che si
    sovrappongono di 64 token, un chunk erediterebbe il rango del vicino. A parita' di
    punteggio vince il primo visto (la lista densa prima).
    """
    punteggio: dict[int, float] = {}
    primo: dict[int, int] = {}
    for lista in liste:
        for r, i in enumerate(lista):
            punteggio[i] = punteggio.get(i, 0.0) + 1.0 / (k + r + 1)
            primo.setdefault(i, len(primo))
    ordine = sorted(punteggio, key=lambda i: (-punteggio[i], primo[i]))
    return [(i, punteggio[i]) for i in ordine]


def _per_lunghezza(elementi: list, fn, batch: int) -> np.ndarray:
    """``fn`` su lotti ordinati per lunghezza (meno padding); l'uscita e' nell'ordine originale."""
    if not elementi:
        return np.zeros((0,), np.float32)
    ordine = sorted(range(len(elementi)), key=lambda i: -len(elementi[i]))
    out = None
    for s in range(0, len(ordine), batch):
        idx = ordine[s : s + batch]
        res = np.asarray(fn([elementi[i] for i in idx]), dtype=np.float32)
        if out is None:
            out = np.zeros((len(elementi), *res.shape[1:]), dtype=np.float32)
        out[idx] = res
    return out


# ---------------------------------------------------------------------------
# modelli (caricati al primo uso; mai nei test)
# ---------------------------------------------------------------------------


def _controlla_gpu(device: str) -> None:
    if str(device).startswith("cuda"):
        from ar.gpu_guard import rifiuta_se_strata

        rifiuta_se_strata("chunk_rag")


@functools.lru_cache(maxsize=4)
def _tokenizer(nome: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(nome, local_files_only=True)
    tok.padding_side = "left"  # come v12: il pooling e il logit finale leggono l'ultima posizione
    return tok


@functools.lru_cache(maxsize=4)
def _modello(nome: str, causale: bool, device: str):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM

    _controlla_gpu(device)
    classe = AutoModelForCausalLM if causale else AutoModel
    dtype = getattr(torch, _dtype_di(device))
    return classe.from_pretrained(nome, dtype=dtype, local_files_only=True).to(device).eval()


# ---------------------------------------------------------------------------
# embedder (prompt e pooling di v12)
# ---------------------------------------------------------------------------


def _testo_query(domanda: str) -> str:
    return f"Instruct: {INSTRUCT}\nQuery: {domanda}"


def _ultima_parete(occulto, maschera):
    """Vettore dell'ultimo token non di padding (funziona con padding a destra e a sinistra)."""
    import torch

    invertita = maschera.flip(1)
    scarto = torch.argmax(invertita, dim=1)
    indici = maschera.size(1) - 1 - scarto
    return occulto[torch.arange(occulto.shape[0], device=occulto.device), indici]


def _codifica_embedding(testi: list[str], *, max_length: int, nome: str, device: str) -> np.ndarray:
    import torch

    tok = _tokenizer(nome)
    mod = _modello(nome, False, device)
    dati = tok(testi, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(
        device
    )
    with torch.inference_mode():
        occulto = mod(**dati).last_hidden_state
        v = _ultima_parete(occulto, dati["attention_mask"])
        v = torch.nn.functional.normalize(v.float(), dim=-1)
    return v.cpu().numpy()


def embedda_query(
    domande: list[str], *, device: str = "cpu", nome_modello: str = QWEN_EMB, batch: int = BATCH
) -> np.ndarray:
    """Vettori L2 delle domande ``[n, d]`` float32; il prefisso di istruzione va solo qui."""
    testi = [_testo_query(q) for q in domande]
    return _per_lunghezza(
        testi,
        lambda b: _codifica_embedding(
            b, max_length=MAX_LEN_QUERY, nome=nome_modello, device=device
        ),
        batch,
    )


def embedda_chunk(
    testi: list[str], *, device: str = "cpu", nome_modello: str = QWEN_EMB, batch: int = BATCH
) -> np.ndarray:
    """Vettori L2 dei chunk ``[n, d]`` float32, senza istruzione; ``max_length`` = MAX_LEN_CHUNK."""
    if not testi:
        return np.zeros((0, 0), np.float32)
    tok = _tokenizer(nome_modello)
    TRONCATI["chunk_embedder"] += sum(
        len(x) > MAX_LEN_CHUNK for x in tok(list(testi), add_special_tokens=True)["input_ids"]
    )
    return _per_lunghezza(
        list(testi),
        lambda b: _codifica_embedding(
            b, max_length=MAX_LEN_CHUNK, nome=nome_modello, device=device
        ),
        batch,
    )


def _valida_embedding(arr: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != n:
        raise ValueError(f"embedding di forma {arr.shape}, attesi {n} vettori")
    return arr


def embedda_chunk_con_cache(
    corpus: E.CorpusDev,
    chunks: list[tuple[int, int, int]],
    *,
    token_chunk: int = TOKEN_CHUNK,
    sovrapposizione: int = SOVRAPPOSIZIONE,
    cache_dir: str | Path | None = None,
    codifica=None,
    nome_modello: str = QWEN_EMB,
    device: str = "cpu",
    dtype: str | None = None,
) -> np.ndarray:
    """Vettori dei chunk, con cache su disco in ``cache_dir`` (un file ``.npy`` per chiave).

    ``codifica(testi) -> array`` e' iniettabile (test); di default usa :func:`embedda_chunk`.
    ``dtype`` entra nella chiave: di default quello del device (fp16 su cuda, fp32 altrove).
    Un file illeggibile o di forma sbagliata e' un miss: si ricalcola e si riscrive.
    """
    if not chunks:
        raise ValueError("nessun chunk da embeddare")
    testi = [testo_chunk(corpus, c) for c in chunks]
    if codifica is None:

        def codifica(t: list[str]) -> np.ndarray:
            return embedda_chunk(t, device=device, nome_modello=nome_modello)

    if cache_dir is None:
        return _valida_embedding(codifica(testi), len(chunks))
    dtype = _dtype_di(device) if dtype is None else dtype
    chiave = chiave_cache(nome_modello, token_chunk, sovrapposizione, chunks, testi, dtype)
    f = Path(cache_dir) / f"chunk-{chiave}.npy"
    if f.is_file():
        try:
            return _valida_embedding(np.load(f), len(chunks))
        except (OSError, ValueError, EOFError):
            pass
    arr = _valida_embedding(codifica(testi), len(chunks))
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.stem}.tmp.npy")
    np.save(tmp, arr)
    tmp.replace(f)
    return arr


# ---------------------------------------------------------------------------
# reranker (prompt e logit yes/no di v12, in batch)
# ---------------------------------------------------------------------------


def _controlla_formato(formato_rerank: str) -> None:
    if formato_rerank not in FORMATI_RERANK:
        raise ValueError(f"formato_rerank {formato_rerank!r}: ammessi {FORMATI_RERANK}")


def _corpo_ufficiale(domanda: str, passaggio: str) -> str:
    """Corpo del formato ufficiale (README, ``format_instruction``): istruzione, query, doc."""
    return f"<Instruct>: {INSTRUCT}\n<Query>: {domanda}\n<Document>: {passaggio}"


def _messaggio_rerank(
    domanda: str, passaggio: str, formato_rerank: str = FORMATO_RERANK_DEFAULT
) -> str:
    """Stringa completa del messaggio nel formato scelto (per test e confronto)."""
    _controlla_formato(formato_rerank)
    if formato_rerank == "v12":
        corpo = f"Instruct: {INSTRUCT}\nQuery: {domanda}\nPassage: {passaggio}"
        return f"<|im_start|>user\n{corpo}<|im_end|>\n<|im_start|>assistant\n"
    return PREFIX_UFFICIALE + _corpo_ufficiale(domanda, passaggio) + SUFFIX_UFFICIALE


def _tronca_passaggio_v12(tok, domanda: str, testo: str) -> tuple[str, bool]:
    """Messaggio v12 entro ``MAX_LEN_RERANK`` token tagliando il passaggio, mai il suffisso.

    Il troncamento a destra del messaggio intero perderebbe ``<|im_start|>assistant``: il logit
    dell'ultima posizione non sarebbe piu' quello della risposta. Qui si tagliano i token del
    passaggio finche' il messaggio entra. Il booleano dice se si e' tagliato.
    """
    msg = _messaggio_rerank(domanda, testo, "v12")
    n = len(tok(msg)["input_ids"])
    if n <= MAX_LEN_RERANK:
        return msg, False
    pezzi = tok(testo, add_special_tokens=False)["input_ids"]
    k = len(pezzi) - (n - MAX_LEN_RERANK)
    while k > 0:
        cand = _messaggio_rerank(domanda, tok.decode(pezzi[:k]), "v12")
        if len(tok(cand)["input_ids"]) <= MAX_LEN_RERANK:
            return cand, True
        k -= 1
    raise ValueError("domanda e istruzione superano il massimo del reranker")


def _ids_rerank(
    tok, domanda: str, testo: str, formato_rerank: str = FORMATO_RERANK_DEFAULT
) -> tuple[list[int], bool]:
    """Token del messaggio (lunghezza <= ``MAX_LEN_RERANK``) e se il passaggio e' stato troncato.

    Formato ufficiale, come il README: prefisso e suffisso si tokenizzano a parte e si
    concatenano; il budget del corpo e' ``MAX_LEN_RERANK - len(prefisso) - len(suffisso)``.
    Si tronca solo il TESTO DEL DOCUMENTO: istruzione, query, prefisso e suffisso restano sempre.
    """
    _controlla_formato(formato_rerank)
    if formato_rerank == "v12":
        msg, troncato = _tronca_passaggio_v12(tok, domanda, testo)
        return tok(msg)["input_ids"], troncato
    pre = tok(PREFIX_UFFICIALE, add_special_tokens=False)["input_ids"]
    suf = tok(SUFFIX_UFFICIALE, add_special_tokens=False)["input_ids"]
    budget = MAX_LEN_RERANK - len(pre) - len(suf)
    corpo = tok(_corpo_ufficiale(domanda, testo), add_special_tokens=False)["input_ids"]
    if len(corpo) <= budget:
        return pre + corpo + suf, False
    doc = tok(testo, add_special_tokens=False)["input_ids"]
    k = len(doc) - (len(corpo) - budget)
    while k > 0:
        cand = tok(_corpo_ufficiale(domanda, tok.decode(doc[:k])), add_special_tokens=False)
        if len(cand["input_ids"]) <= budget:
            return pre + cand["input_ids"] + suf, True
        k -= 1
    raise ValueError("domanda e istruzione superano il massimo del reranker")


def _pad_sinistra(seqs: list[list[int]], pad_id: int):
    """Padding a sinistra con maschera e ``position_ids`` come in una sequenza senza padding.

    Cosi' ogni riga ha le stesse posizioni RoPE che avrebbe da sola (v12 scorreva un elemento
    alla volta): il padding non sposta nulla.
    """
    import torch

    lung = max(len(s) for s in seqs)
    ids = torch.tensor([[pad_id] * (lung - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (lung - len(s)) + [1] * len(s) for s in seqs])
    pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
    return ids, mask, pos


def rerank(
    domanda: str,
    testi: list[str],
    *,
    device: str = "cpu",
    nome_modello: str = QWEN_RERANK,
    batch: int = BATCH,
    formato_rerank: str = FORMATO_RERANK_DEFAULT,
    modello=None,
) -> np.ndarray:
    """Probabilita' ``yes`` per ogni passaggio (softmax su logit yes/no), float32 ``[n]``."""
    import torch

    _controlla_formato(formato_rerank)
    if not testi:
        return np.zeros((0,), np.float32)
    tok = _tokenizer(nome_modello)
    mod = _modello(nome_modello, True, device) if modello is None else modello
    id_yes = tok.convert_tokens_to_ids("yes")
    id_no = tok.convert_tokens_to_ids("no")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = []
    for t in testi:
        ids, troncato = _ids_rerank(tok, domanda, t, formato_rerank)
        seqs.append(ids)
        TRONCATI["passaggi_rerank"] += int(troncato)

    def punteggi(lotto: list[list[int]]) -> np.ndarray:
        ids, mask, pos = _pad_sinistra(lotto, pad)
        with torch.inference_mode():
            logit = mod(
                input_ids=ids.to(device),
                attention_mask=mask.to(device),
                position_ids=pos.to(device),
                logits_to_keep=1,
            ).logits[:, -1, :]
        valori = torch.stack([logit[:, id_yes], logit[:, id_no]], dim=1).float()
        return torch.softmax(valori, dim=1)[:, 0].cpu().numpy()

    return _per_lunghezza(seqs, punteggi, batch)


# ---------------------------------------------------------------------------
# ricerca: denso, ibrido (RRF), rerank
# ---------------------------------------------------------------------------


class ChunkRAG:
    """Sistema a chunk: ``classifica(domanda, lingua) -> [(doc, a, b, punteggio)]``.

    ``emb_chunk`` ``[n_chunk, d]`` (si normalizza a L2 qui). ``embedda_query_fn(domanda) -> [d]``
    e ``rerank_fn(domanda, testi, formato_rerank=...) -> [n]`` sono iniettabili; di default usano
    i modelli veri.
    Il punteggio dei chunk non rerankati e' ``-inf``: il loro ordine conta, il valore no.
    """

    def __init__(
        self,
        corpus: E.CorpusDev,
        chunks: list[tuple[int, int, int]],
        emb_chunk,
        *,
        embedda_query_fn=None,
        rerank_fn=None,
        device: str = "cpu",
    ) -> None:
        self.corpus = corpus
        self.chunks = [tuple(int(x) for x in c) for c in chunks]
        emb = np.asarray(emb_chunk, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(self.chunks):
            raise ValueError(f"emb_chunk di forma {emb.shape} per {len(self.chunks)} chunk")
        self.emb_chunk = _normalizza(emb)
        self._pos = {c: i for i, c in enumerate(self.chunks)}
        self._bm25 = None
        self.embedda_query_fn = embedda_query_fn or (lambda q: embedda_query([q], device=device)[0])
        self.rerank_fn = rerank_fn or (
            lambda q, t, formato_rerank=FORMATO_RERANK_DEFAULT: rerank(
                q, t, device=device, formato_rerank=formato_rerank
            )
        )

    @property
    def bm25(self) -> E.IndiceBM25:
        """Indice BM25 sugli stessi chunk, costruito alla prima richiesta ibrida."""
        if self._bm25 is None:
            self._bm25 = E.IndiceBM25(self.corpus, self.chunks)
        return self._bm25

    def riscalda(
        self,
        *,
        ibrido: bool = False,
        rerank: bool = True,
        formato_rerank: str = FORMATO_RERANK_DEFAULT,
    ) -> None:
        """Carica modelli e indice prima della misura, cosi' la latenza non li conta."""
        self.embedda_query_fn("riscaldamento")
        if ibrido:
            _ = self.bm25
        if rerank:
            self.rerank_fn("riscaldamento", ["riscaldamento"], formato_rerank=formato_rerank)

    def classifica(
        self,
        domanda: str,
        lingua: str,
        k_denso: int = K_DENSO,
        ibrido: bool = False,
        rerank: bool = True,
        formato_rerank: str = FORMATO_RERANK_DEFAULT,
    ) -> list[tuple[int, int, int, float]]:
        _controlla_formato(formato_rerank)
        q = _normalizza(
            np.asarray(self.embedda_query_fn(domanda), dtype=np.float32).reshape(1, -1)
        )[0]
        if q.shape[0] != self.emb_chunk.shape[1]:
            raise ValueError("dimensione della query diversa da quella dei chunk")
        sim = self.emb_chunk @ q
        densi = _primi(sim, k_denso)
        if ibrido:
            lessicali = [
                self._pos[(d, a, b)] for d, a, b, _ in self.bm25.finestre(domanda, lingua, k_denso)
            ]
            pool = _rrf_chunk([densi, lessicali])
        else:
            pool = [(i, float(sim[i])) for i in densi]
        if not rerank or not pool:
            return [(*self.chunks[i], p) for i, p in pool]
        n = min(N_RERANK, len(pool))
        testi = [testo_chunk(self.corpus, self.chunks[i]) for i, _ in pool[:n]]
        pun = np.asarray(
            self.rerank_fn(domanda, testi, formato_rerank=formato_rerank), dtype=np.float64
        ).reshape(-1)
        if pun.shape[0] != n:
            raise ValueError(f"rerank_fn ha restituito {pun.shape[0]} punteggi per {n} passaggi")
        ordine = sorted(range(n), key=lambda j: -pun[j])  # stabile: a parita' vince il pool
        testa = [(*self.chunks[pool[j][0]], float(pun[j])) for j in ordine]
        coda = [(*self.chunks[i], -math.inf) for i, _ in pool[n:]]
        return testa + coda


# ---------------------------------------------------------------------------
# valutazione: righe nel formato di E.valuta_bm25 (+ campi di scripts/diagnosi_indexer.py)
# ---------------------------------------------------------------------------


def valuta_chunk_rag(
    corpus: E.CorpusDev,
    domande: list[dict],
    sistema: ChunkRAG,
    *,
    nome: str | None = None,
    k_denso: int = K_DENSO,
    ibrido: bool = False,
    rerank: bool = True,
    formato_rerank: str = FORMATO_RERANK_DEFAULT,
    budgets: list[int] | None = None,
    budget: int = BUDGET,
) -> list[dict]:
    """Una riga per domanda; i modelli si caricano prima del ciclo, la latenza include la query."""
    _controlla_formato(formato_rerank)
    if nome is None:
        nome = "chunk_rag" + ("_ibrido" if ibrido else "") + ("" if rerank else "_senza_rerank")
        nome += "_v12" if rerank and formato_rerank == "v12" else ""
    budgets = sorted({budget, *(BUDGETS if budgets is None else budgets)})
    sistema.riscalda(ibrido=ibrido, rerank=rerank, formato_rerank=formato_rerank)
    righe = []
    for q in domande:
        t1 = time.perf_counter()
        fin = sistema.classifica(
            q["question"],
            q["lingua"],
            k_denso=k_denso,
            ibrido=ibrido,
            rerank=rerank,
            formato_rerank=formato_rerank,
        )
        r = E._base(q, nome)
        r.update(E._riga_metriche(fin, corpus, q, budgets, budget))
        di = corpus.doc_ids.index(q["doc_id"])
        r["lung_doc"] = int(corpus.limiti[di + 1] - corpus.limiti[di])
        r["pos_relativa"] = q["answer_char_spans"][0][0] / max(1, len(corpus.testi[q["doc_id"]]))
        r["latenza_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        righe.append(r)
    return righe
