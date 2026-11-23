# Architettura del codice e repository

Questo file fissa i contratti tra i moduli: struttura del repository, tipi di dato condivisi, firme delle funzioni e configurazione. Le fasi costruiscono questi moduli in ordine; se una firma deve cambiare, si cambia qui prima che nel codice.

## Flusso dei dati

```text
INGESTION                                              QUERY
PDF ─> ar.ingest.extract ─> blocchi di layout          domanda ─> ar.search.query.encode_query
        │                     │                                     │ (backbone fino a L + indexer)
        │                     └─> ar.search.lexical (BM25)          v
        v                                               ar.search.stage1.score_all ──> punteggio per token
ar.ingest.sequence (titolo, indice, testo, token visivi)            │
        v                                               ar.search.candidates (smoothing, picchi, finestre)
ar.model.backbone.encode (layer 1..L)                               │  + ar.search.fusion (RRF con BM25)
        v                                                           v
ar.indexer.head.keys ─> ar.index.quant ─> ar.index.store   [ar.search.stage15.maxsim]  (variante)
                                              │                     v
                                              └──── letto da ──> ar.search.stage2.rerank (QRHead + ICR)
                                                                    v
                                                    ar.search.spans ─> risultati (testo, pagina, bbox)
```

Il modello non rilegge mai il corpus a query time: l'unico oggetto condiviso tra ingestion e query è l'indice (key, mappa, indice lessicale).

## Struttura del repository

```text
attention-retrieval/
├── pyproject.toml
├── configs/
│   ├── backbone.yaml        # modello, layer L, dtype, attn_impl
│   ├── indexer.yaml         # H_I, d_I, norme, attivazione
│   ├── index.yaml           # quantizzazione, token esclusi, shard
│   ├── search.yaml          # stadi 1, 1.5, 2, fusione, multi-hop
│   ├── train.yaml           # loss, λ, ottimizzatore, mix di lunghezze
│   └── eval.yaml            # budget, set, baseline, bootstrap
├── src/ar/
│   ├── types.py             # dataclass condivise (sotto)
│   ├── config.py            # caricamento e validazione delle config
│   ├── paths.py           # percorsi di data/, resources/, runs/ (env AR_DATI/AR_RISORSE/AR_RUNS)
│   ├── model/
│   │   ├── backbone.py      # caricamento, troncamento a L, encode, cache del prefisso
│   │   └── attention.py     # ricalcolo dell'attenzione delle righe di query (teacher, stadio 2)
│   ├── ingest/
│   │   ├── extract.py       # testo, bbox, ordine di lettura, blocchi di layout
│   │   ├── pages.py         # selezione e render delle pagine con tabelle e figure
│   │   ├── sequence.py      # costruzione della sequenza di token e della mappa
│   │   ├── windows.py       # documenti oltre la finestra: ~200K con 4K di sovrapposizione
│   │   └── run.py           # orchestrazione di un documento: estrai → forward → key → scrivi
│   ├── indexer/
│   │   ├── head.py          # IndexerHead (proiezioni q, k, w)
│   │   └── provisional.py   # indice provvisorio con le key QRHead (M2)
│   ├── index/
│   │   ├── quant.py         # scale per canale, int8, int4, PQ, 1 bit
│   │   ├── store.py         # IndexWriter, IndexReader, shard, manifest
│   │   └── exclude.py       # regole dei token esclusi, flag
│   ├── search/
│   │   ├── query.py         # codifica della domanda, tetto ai vettori
│   │   ├── stage1.py        # scoring su tutte le key (riferimento PyTorch)
│   │   ├── kernels/         # kernel fuso Triton (M4), int4 (variante)
│   │   ├── candidates.py    # smoothing, picchi, finestre, deduplicazione
│   │   ├── lexical.py       # BM25 sui blocchi di layout
│   │   ├── fusion.py        # Reciprocal Rank Fusion
│   │   ├── stage15.py       # MaxSim con key fp16 (variante)
│   │   ├── stage2.py        # rerank con QRHead, ICR, ordine dei candidati
│   │   ├── spans.py         # espansione ai confini di layout, mappatura
│   │   ├── multihop.py      # hop iterativi, beam, cache dei punteggi della domanda
│   │   └── retriever.py     # API di alto livello
│   ├── teacher/
│   │   ├── qrhead.py        # punteggio e selezione delle teste (T0)
│   │   ├── icr.py           # calibrazione con query neutra
│   │   └── labels.py        # generazione delle etichette top-512 + massa residua
│   ├── train/
│   │   ├── data.py          # dataset, mix di lunghezze, batch con negativi
│   │   ├── losses.py        # KL nel documento, InfoNCE a livello di span
│   │   ├── negatives.py     # negativi difficili dallo stadio 1
│   │   └── loop.py          # ciclo di training, checkpoint
│   ├── data/
│   │   ├── synth.py         # generazione di domande con il LLM grande
│   │   ├── splits.py        # split per documento
│   │   ├── corpora.py       # corpus annidati 1M ⊂ 10M ⊂ 50M
│   │   └── public.py        # loader dei dataset pubblici
│   └── eval/
│       ├── metrics.py       # recall a budget, copertura, recall@k, nDCG
│       ├── bootstrap.py     # bootstrap appaiato, regola dei margini
│       ├── runner.py        # esegue un sistema su un set e salva il record
│       └── baselines/       # bm25.py, chunk_rag.py, late_chunking.py, colbert.py, qrretriever.py
├── scripts/                 # entry point da riga di comando (ingest, search, train, eval, bench)
│   ├── extract_corpus.py  # M0-S1-T3: estrae il corpus, scrive blocks/words parquet e i conteggi
│   ├── show_blocks.py     # M0-S1-T3: pagina renderizzata con i riquadri dei blocchi
│   ├── verify_v1_v3.py    # V1-V3: fatti del modello misurati sul modello reale
│   ├── verifiche_kernel.py# V4-V8: kernel, fallback, TOPS int8, PCIe
│   ├── verifiche_bm25.py  # V9: bm25s + stemming italiano su 1.000 blocchi
│   ├── salva_troncati.py  # M0-S1-T2: copia troncata del modello salvata in locale
│   ├── verifiche_visivo.py # V13: processor visivo, token per pagina, mappa dei patch
│   ├── verifiche_embeddings.py  # V10-V12: jina late chunking, PyLate, Qwen emb+rerank
│   ├── prepara_coda.py    # fixture (100 chunk, doc 6K, query) + prefetch dei pesi
│   ├── run_coda.py        # coda dei job GPU, con gate sulla VRAM libera
│   └── new_run.py         # crea runs/<data>-<nome>/ con config.yaml e meta.json
├── bench/                   # benchmark di latenza e throughput
│   ├── throughput_encode.py       # token/s e memoria dell'encode per L e numero di token
│   └── norme_hidden_state.py      # M0-S1-T4: norme per L e per categoria di token
├── tests/                   # unit test e test numerici
├── data/                    # NON versionata: PDF, set di valutazione, dati sintetici
├── index/                   # NON versionata: indici versionati
├── resources/               # pesi e tokenizer dell'indicizzatore, copie troncate (V12)
└── runs/                    # NON versionata: record degli esperimenti
```

## Tipi condivisi (`ar/types.py`)

```python
from dataclasses import dataclass
from typing import Literal

BlockType = Literal["text", "heading", "table_row", "table", "figure", "caption", "list_item"]

@dataclass(frozen=True)
class Block:
    block_id: int            # globale nell'indice
    doc_id: str
    page: int                # 0-based
    bbox: tuple[float, float, float, float]   # x0, y0, x1, y1 in punti PDF
    type: BlockType
    char_start: int          # nel testo estratto del documento
    char_end: int
    token_start: int = -1    # globale, riempito dopo la tokenizzazione
    token_end: int = -1

@dataclass(frozen=True)
class Window:
    doc_id: str
    token_start: int         # globale, inclusivo
    token_end: int           # globale, esclusivo
    score: float
    source: Literal["stage1", "bm25", "fused", "stage15", "stage2"]
    hop: int = 1

@dataclass(frozen=True)
class Result:
    doc_id: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    pages: tuple[int, ...]
    bboxes: tuple[tuple[float, float, float, float], ...]
    text: str
    score: float
    rank: int

@dataclass
class QueryEncoding:
    q: "torch.Tensor"        # [n_vec, H_I, d_I] fp16
    w: "torch.Tensor"        # [n_vec, H_I] fp16
    n_question_tokens: int   # i primi n vettori sono della domanda (cache nel multi-hop)
```

Gli intervalli di token sono globali nell'indice (offset dello shard più posizione locale) e semiaperti. Il set di valutazione usa invece intervalli di caratteri, indipendenti dal tokenizer; la conversione avviene in `ar.eval.metrics` (vedi [02-formati-dati.md](02-formati-dati.md#set-di-valutazione)).

## Interfacce dei moduli

Le firme sono il contratto. I corpi si scrivono nelle fasi indicate.

### `ar.model.backbone` (M0, esteso in M1)

```python
class Backbone:
    def __init__(self, cfg: BackboneConfig): ...
        # carica Qwen3.5-0.8B in bf16, attn_impl "flash_attention_2" (sm_86 ok)
        # tronca i decoder layer a L. V1 CHIUSA: attributo = model.layers (solo testo);
        # nel modello completo multimodale e` model.language_model.layers, torre visiva model.visual

    def encode(self, input_ids: Tensor, *, pixel_values: Tensor | None = None,
               image_grid: Tensor | None = None) -> Tensor:
        """Hidden state in uscita dal layer L: [T, 1024] bf16. Nessuna LM head."""

    def encode_prefix(self, input_ids: Tensor) -> PrefixCache:
        """Forward di un prefisso che restituisce KV dei layer di attenzione piena
        e stato dei layer DeltaNet, per riusarlo (domanda nel multi-hop, finestre nello stadio 2)."""

    def encode_continuation(self, cache: PrefixCache, input_ids: Tensor) -> Tensor:
        """Hidden state al layer L dei soli token nuovi, condizionati sul prefisso."""

    def full_attention_layers(self) -> list[int]:
        """Indici dei layer di attenzione piena fino a L (V2 CHIUSA: 3, 7, 11, 15, 19, 23 in 0-based)."""

    def salva_copia(self, locale) -> Path:
        """Scrive la copia troncata (pesi + cfg) usata dai job sulla GPU (M0-S1-T2)."""

    @classmethod
    def da_copia(cls, locale, *, cfg=None, device=None, attn_impl=None) -> Backbone:
        """Carica la copia troncata salvata da salva_copia, senza rete (V12)."""

    # V5: se attn_implementation "flash_attention_2" non e' disponibile (su Windows non
    # si compila) il costruttore ripiega su "sdpa" e poi su "eager", e lo stampa.
```

### `ar.model.attention` (M1)

```python
def query_rows_attention(backbone: Backbone, context_ids: Tensor, query_ids: Tensor,
                         heads: list[tuple[int, int]]) -> Tensor:
    """Probabilità di attenzione dalle righe dei token di query a tutte le posizioni
    precedenti, per le teste (layer, testa) richieste: [n_heads, n_q, n_ctx] fp32.
    Si catturano q (ultime n_q posizioni) e k (tutte) con hook sui layer di attenzione piena,
    replicando norme, RoPE (parziale?) e GQA del modulo. Mai materializzare n_ctx × n_ctx."""
```

Test obbligatorio (V3): sulle ultime n_q righe, `softmax(q kᵀ / √d) v` ricalcolato a mano deve coincidere con l'output del modulo in modalità eager (prima del gate di output, se presente), con tolleranza 1e-2 in bf16.

> **V3 CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md`. Fatti misurati: `Qwen3_5Attention` con 8 teste Q e 2 teste KV (gruppi 4, testa Q h → testa KV h // 4), head_dim 256, **RoPE parziale** (64 canali su 256), **gate di output** `attn_output * sigmoid(gate)` applicato prima di `o_proj`, norme su q e k sulla dimensione di testa con peso **(1 + w)** e prodotto in fp32. Il test e` verde in bf16 e in fp32; un'implementazione ingenua della norma da` errore relativo ~0,6, quindi la forma esatta va replicata in `ar.model.attention`.

### `ar.teacher` (M1, M3)

```python
def score_heads(backbone, examples: list[QRExample], *, icr: bool = True) -> pd.DataFrame:
    """Per ogni (layer, testa) dei layer di attenzione piena: massa di attenzione calibrata
    dai token della domanda allo span di risposta, media sugli esempi."""

def select_heads(scores: pd.DataFrame, k: int = 16) -> list[tuple[int, int]]: ...

def icr_calibrate(attn_q: Tensor, attn_null: Tensor, *, min_mass: float) -> tuple[Tensor, dict]:
    """max(0, attn_q − attn_null), rinormalizzata sui token del documento.
    Restituisce anche la diagnostica: massa calibrata, miscela applicata, esempio scartato."""

def make_labels(backbone, heads, example: TrainExample, *, topk: int = 512) -> TeacherLabel: ...
```

### `ar.indexer.head` (M3; versione provvisoria in M2)

```python
class IndexerHead(nn.Module):
    def __init__(self, hidden: int = 1024, n_heads: int = 16, dim: int = 128,
                 key_norm: str = "rmsnorm", activation: str = "relu", key_mlp: bool = False): ...
    def keys(self, h: Tensor) -> Tensor:            # [T, 1024] -> [T, d_I]
    def queries(self, h: Tensor) -> tuple[Tensor, Tensor]:   # -> q [T, H_I, d_I], w [T, H_I]
    def score(self, q: Tensor, w: Tensor, k: Tensor) -> Tensor:
        """Riferimento esatto in fp32: Σ_t Σ_j w[t,j] · act(q[t,j] · k[s]) → [S]. Usato nei test."""
```

### `ar.index` (M2)

```python
def fit_channel_scales(keys_sample: Tensor) -> Tensor:            # [d_I] = max|k_c| / 127
def quantize_int8(keys: Tensor, scales: Tensor) -> Tensor:        # int8 [T, d_I]
def fold_query(q: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
    """q'_c = q_c · s_c, poi int8 per vettore: (q_int8 [n, H_I, d_I], s_q [n, H_I])."""

class IndexWriter:
    def __init__(self, root: Path, manifest: Manifest): ...
    def add_document(self, doc: DocMeta, blocks: list[Block], token_ids: np.ndarray,
                     keys_fp16: np.ndarray, flags: np.ndarray, token_block: np.ndarray) -> None: ...
    def close(self) -> None:          # scrive manifest, tabelle, controlla gli hash

class IndexReader:
    def __init__(self, root: Path, *, device: str = "cuda", load_fp16: bool = False): ...
    keys_int8: Tensor                 # [N, d_I] in VRAM
    scales: Tensor                    # [d_I]
    flags: Tensor                     # [N] uint8 in VRAM
    doc_bounds: Tensor                # [n_docs + 1] offset globali
    def keys_fp16(self, spans: list[tuple[int, int]]) -> Tensor: ...   # letture dalla RAM (stadio 1.5)
    def blocks_for(self, token_start: int, token_end: int) -> list[Block]: ...
    def text(self, token_start: int, token_end: int) -> str: ...
```

### `ar.search` (M2, M4, M6)

```python
def encode_query(backbone, head, question: str, cfg) -> QueryEncoding: ...
def score_all(enc: QueryEncoding, index: IndexReader, *,
              cached: Tensor | None = None, only_new: bool = False) -> Tensor:
    """Punteggio per token [N] fp16. Con only_new=True valuta solo i vettori dopo
    n_question_tokens e somma `cached` (multi-hop)."""

def pick_windows(scores: Tensor, index: IndexReader, *, n: int, width: int,
                 smoothing: int) -> list[Window]:
    """Smoothing a box per documento (mai attraverso i confini), picchi con
    soppressione dei non-massimi, finestre centrate, deduplicazione."""

def bm25_search(question: str, k: int) -> list[Window]: ...       # su blocchi, tagliati a ~96 token
def rrf(*lists: list[Window], k: int = 60, cap: int = 128) -> list[Window]: ...
def maxsim(enc: QueryEncoding, windows: list[Window], index: IndexReader, *, n_out: int) -> list[Window]: ...
def rerank(question: str, windows: list[Window], backbone, heads, *, icr: bool = True,
           mask: str = "causal") -> list[Window]: ...
def to_results(windows: list[Window], index: IndexReader, *, budget_tokens: int) -> list[Result]: ...

class Retriever:
    def search(self, question: str, *, budget_tokens: int = 2048) -> list[Result]: ...
    def search_multihop(self, question: str, *, budget_tokens: int = 4096) -> list[Result]: ...
```

### `ar.eval` (M0)

```python
def recall_at_budget(results: list[Result], gold: list[GoldSpan], budget: int, tokenizer) -> float: ...
def all_hops_covered(results, gold, budget, tokenizer, min_cov: float = 0.5) -> bool: ...
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> BootstrapResult: ...
def decide(res: BootstrapResult, margin: float) -> Literal["batte", "perde", "pareggio", "inconclusivo"]: ...
```

## Configurazione

Una config per area, caricata e validata da `ar.config` (pydantic o dataclass). Ogni run salva la config risolta nel proprio record. Esempio di `configs/search.yaml`:

```yaml
query:
  template: "Query: {q}"      # identico tra hop: la domanda deve restare un prefisso stretto
  max_vectors: 64
stage1:
  smoothing_width: 15
  n_windows: 128              # 1000 se stage15.enabled
  window_tokens: 96
fusion:
  rrf_k: 60
  cap: 128
stage15:
  enabled: false
  n_out: 48
stage2:
  mask: causal                # blockrank solo dopo M6
  icr: true
  null_query: "N/A"
  order: best_near_question
multihop:
  max_hops: 3
  beam: 2
  new_vectors_per_chain: 32
  stage2_cap: 128
```

I valori di default sono quelli di [05-numeri-di-riferimento.md §1](05-numeri-di-riferimento.md#1-parametri-di-default).

## Dipendenze

| Pacchetto | Uso | Stato |
| --- | --- | --- |
| `torch` (CUDA 12.x), `transformers` | Backbone, indexer | V1 CHIUSA: `transformers >= 5.12` (`qwen3_5`); misurato con 5.24 e torch 2.11+cu128 su sm_86 |
| `flash-attn` 2.x | Attenzione piena, sm_86 | DA VERIFICARE con il modello (V5) |
| `flash-linear-attention`, `causal-conv1d` | Kernel veloci di Gated DeltaNet | Nomi e necessità DA VERIFICARE (V4) |
| `triton` | Kernel fuso dello stadio 1 | int8 `tl.dot` su Ampere DA VERIFICARE (V7) |
| `pymupdf` | Testo, bbox, render delle pagine | — |
| `bm25s` + `PyStemmer` | BM25 con stemming italiano | DA VERIFICARE (V9) |
| `sentence-transformers` | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | DA VERIFICARE (V12) |
| `pylate` | GTE-ModernColBERT | DA VERIFICARE (V11) |
| `numpy`, `pyarrow`/`pandas` | Indice, tabelle | — |
| `pytest`, `hypothesis` | Test | — |

Il modello di layout è quello che già possiedi: si integra in `ar.ingest.extract` dietro un'interfaccia `LayoutModel.predict(page) -> list[Block]`.

## Regole di qualità

- Ogni modulo numerico ha un test contro un riferimento lento e semplice: scoring int8 contro `IndexerHead.score` in fp32, smoothing contro una convoluzione in NumPy, attenzione delle righe di query contro l'eager.
- I kernel ottimizzati si scrivono solo dopo che il riferimento PyTorch è misurato (rischio "kernel Triton complesso").
- Ogni script stampa e salva: commit, config risolta, versione dell'indice, seed.
- Nessun dato del set di valutazione in `data/train/`: un test controlla che gli insiemi di `doc_id` siano disgiunti.
