# Code Architecture and Repository

This file locks the contracts between modules: repository layout, shared data types, function signatures, and configuration. The phases build these modules in order; if a signature must change, update it here before changing the code.

## Data Flow

```text
INGESTION                                              QUERY
PDF ─> cr.ingest.extract ─> layout blocks              question ─> cr.search.query.encode_query
        │                     │                                     │ (backbone up to L + indexer)
        │                     └─> cr.search.lexical (BM25)          v
        v                                               cr.search.stage1.score_all ──> per-token score
cr.ingest.sequence (title, TOC, text, visual tokens)                │
        v                                               cr.search.candidates (smoothing, peaks, windows)
cr.model.backbone.encode (layers 1..L)                              │  + cr.search.fusion (RRF with BM25)
        v                                                           v
cr.indexer.head.keys ─> cr.index.quant ─> cr.index.store   [cr.search.stage15.maxsim]  (variant)
                                              │                     v
                                              └──── read by ──> cr.search.stage2.rerank (QRHead + ICR)
                                                                    v
                                                    cr.search.spans ─> results (text, page, bbox)
```

The model never re-reads the corpus at query time: the only object shared between ingestion and query is the index (keys, map, lexical index).

## Repository Structure

```text
chunkless-retrieval/
├── pyproject.toml
├── configs/
│   ├── backbone.yaml        # model, layer L, dtype, attn_impl
│   ├── indexer.yaml         # H_I, d_I, norms, activation
│   ├── index.yaml           # quantization, excluded tokens, shards
│   ├── search.yaml          # stages 1, 1.5, 2, fusion, multi-hop
│   ├── train.yaml           # loss, λ, optimizer, length mix
│   └── eval.yaml            # budgets, sets, baselines, bootstrap
├── src/cr/
│   ├── types.py             # shared dataclasses (below)
│   ├── config.py            # config loading and validation
│   ├── paths.py             # paths for data/, resources/, runs/ (env CR_DATA/CR_RESOURCES/CR_RUNS)
│   ├── engine.py            # high-level retrieval engine (DocumentRetrievalEngine)
│   ├── gpu_guard.py         # GPU availability guard against concurrent Strata processes
│   ├── logical_units.py     # LiteParse / markdown logical-unit parsing and packing
│   ├── server.py            # FastAPI server wrapping DocumentRetrievalEngine
│   ├── model/
│   │   ├── backbone.py      # loading, truncation to L, encode, prefix cache
│   │   ├── attention.py     # query-row attention recomputation (teacher, stage 2)
│   │   ├── deltanet_state.py# DeltaNet recurrent state capture and reading
│   │   └── prefill.py       # block-wise prefill plans and streaming encode
│   ├── ingest/
│   │   ├── extract.py       # text, bbox, reading order, layout blocks
│   │   ├── pages.py         # selection and rendering of pages with tables and figures
│   │   ├── sequence.py      # token sequence and map construction
│   │   ├── windows.py       # documents beyond window: ~200K with 4K overlap
│   │   └── run.py           # single-document orchestration: extract → forward → keys → write
│   ├── indexer/
│   │   ├── head.py          # IndexerHead (q, k, w projections)
│   │   └── provisional.py   # provisional index with QRHead keys (M2)
│   ├── index/
│   │   ├── quant.py         # per-channel scales, int8, int4, PQ, 1-bit
│   │   ├── store.py         # IndexWriter, IndexReader, shards, manifest
│   │   └── exclude.py       # excluded token rules, flags
│   ├── search/
│   │   ├── query.py         # question encoding, vector cap
│   │   ├── stage1.py        # scoring over all keys (PyTorch reference)
│   │   ├── kernels/         # fused Triton kernel (M4), int4 (variant)
│   │   ├── _adc_kernel.cpp  # native C++ ADC kernel
│   │   ├── _adc_native.py   # ctypes wrapper for native ADC kernel
│   │   ├── _triton_maxsim.py# Triton MaxSim kernel
│   │   ├── _triton_ops.py   # Triton RMSNorm / SwiGLU / cascade / RoPE ops
│   │   ├── candidates.py    # smoothing, peaks, windows, deduplication
│   │   ├── colbert_long.py  # long-context ColBERT / PlaidChunkFreeIndex & rerankers
│   │   ├── doc_router.py    # DocRouterBM25F and ContextualPassageBM25
│   │   ├── lexical.py       # BM25 over layout blocks
│   │   ├── fusion.py        # Reciprocal Rank Fusion
│   │   ├── peaks.py         # peak window selection (peak_windows)
│   │   ├── reorder.py       # MaxSim window reranking (rerank_windows, rerank_windows_s2)
│   │   ├── reranker_cpu.py  # CPU/ONNX cross-encoder reranker & fusion
│   │   ├── semantic.py      # SemanticIndex (dense encoder)
│   │   ├── stage15.py       # MaxSim with fp16 keys (variant)
│   │   ├── stage2.py        # rerank with QRHead, ICR, candidate ordering
│   │   ├── spans.py         # expansion to layout boundaries, mapping
│   │   ├── submodular_decoder.py # Phase-A submodular span selection
│   │   ├── multihop.py      # iterative hops, beam, question score cache
│   │   └── retriever.py     # high-level API (Retriever)
│   ├── teacher/
│   │   ├── qrhead.py        # head scoring and selection (T0)
│   │   ├── icr.py           # calibration with neutral query
│   │   └── labels.py        # top-512 label generation + residual mass
│   ├── train/
│   │   ├── colbert_distill.py # ColBERT LoRA + Wise-FT distillation
│   │   ├── data.py          # dataset, length mix, batches with negatives
│   │   ├── fast_eval.py     # fast dev evaluation during training
│   │   ├── hidden.py        # hidden state shard I/O and manifest
│   │   ├── losses.py        # in-document KL, span-level InfoNCE
│   │   ├── negatives.py     # hard negatives from stage 1
│   │   ├── reranker_distill.py # cross-encoder LoRA + Wise-FT distillation
│   │   └── loop.py          # training loop, checkpoints
│   ├── data/
│   │   ├── synth.py         # question generation with large LLM (v1)
│   │   ├── synth_v2.py      # v2 generation & validation (p4 / p5s)
│   │   ├── p5s_prompt.py    # p5s / p5s2 prompt templates
│   │   ├── luna_filters.py  # deterministic filters for Luna outputs
│   │   ├── dedup.py         # MinHash deduplication
│   │   ├── repair.py        # GPT repair helpers and triage prompts
│   │   ├── repair_phases.py # repair phase logic (R1, verify, judge, advisor)
│   │   ├── repair_run.py    # agentflow task runner with budget & cache
│   │   ├── repair_assemble.py # repair outcome assembly and reporting
│   │   ├── splits.py        # document-level splits
│   │   ├── corpora.py       # nested corpora 1M ⊂ 10M ⊂ 50M
│   │   └── public.py        # public dataset loaders
│   └── eval/
│       ├── metrics.py       # recall at budget, coverage, recall@k, nDCG
│       ├── bootstrap.py     # paired bootstrap, margin decision rule
│       ├── difficulty.py    # difficulty labels, overlap buckets, cluster bootstrap
│       ├── oracle.py        # returnable pool oracle and miss classification
│       ├── runner.py        # runs a system on a set and saves the record
│       └── baselines/       # bm25.py, chunk_rag.py, late_chunking.py, colbert.py, qrretriever.py
├── scripts/                 # CLI entry points (ingest, search, train, eval, bench)
│   ├── extract_corpus.py    # M0-S1-T3: extracts corpus, writes blocks/words parquet and counts
│   ├── show_blocks.py       # M0-S1-T3: rendered page with block bounding boxes
│   ├── verify_v1_v3.py      # V1-V3: model facts measured on the real model
│   ├── check_kernels.py     # V4-V8: kernels, fallback, INT8 TOPS, PCIe
│   ├── check_bm25.py        # V9: bm25s + Italian stemming on 1,000 blocks
│   ├── save_truncated.py    # M0-S1-T2: truncated model copy saved locally
│   ├── check_vision.py      # V13: vision processor, tokens per page, patch map
│   ├── check_embeddings.py  # V10-V12: jina late chunking, PyLate, Qwen emb+rerank
│   ├── prepare_queue.py     # fixtures (100 chunks, 6K doc, query) + weight prefetch
│   ├── run_queue.py         # GPU job queue with free-VRAM gate
│   └── new_run.py           # creates runs/<date>-<name>/ with config.yaml and meta.json
├── bench/                   # latency and throughput benchmarks
│   ├── throughput_encode.py # tokens/s and encode memory by L and token count
│   └── hidden_state_norms.py# M0-S1-T4: norms by L and token category
├── tests/                   # unit and numeric tests
├── data/                    # NOT tracked: PDFs, eval sets, synthetic data
├── index/                   # NOT tracked: versioned indexes
├── resources/               # indexer weights and tokenizer, truncated copies (V12)
└── runs/                    # NOT tracked: experiment records
```

## Shared Types (`cr/types.py`)

```python
from dataclasses import dataclass
from typing import Literal

BlockType = Literal["text", "heading", "table_row", "table", "figure", "caption", "list_item"]

@dataclass(frozen=True)
class Block:
    block_id: int            # global in the index
    doc_id: str
    page: int                # 0-based
    bbox: tuple[float, float, float, float]   # x0, y0, x1, y1 in PDF points
    type: BlockType
    char_start: int          # in the extracted document text
    char_end: int
    token_start: int = -1    # global, filled after tokenization
    token_end: int = -1

@dataclass(frozen=True)
class Window:
    doc_id: str
    token_start: int         # global, inclusive
    token_end: int           # global, exclusive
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
    n_question_tokens: int   # first n vectors belong to the question (cached in multi-hop)
```

Token intervals are global within the index (shard offset plus local position) and half-open. The evaluation set instead uses character intervals, independent of the tokenizer; conversion happens in `cr.eval.metrics` (see [02-data-formats.md](02-data-formats.md#evaluation-set)).

## Module Interfaces

Signatures are the contract. Implementations are written in the indicated phases.

### `cr.model.backbone` (M0, extended in M1)

```python
class Backbone:
    def __init__(self, cfg: BackboneCfg, *, device: str | None = None,
                 attn_impl: str | None = None, revision: str | None = None): ...
        # loads Qwen3.5-0.8B in bf16, attn_impl "flash_attention_2" (sm_86 ok)
        # truncates decoder layers to L. V1 CLOSED: attribute = model.layers (text-only);
        # in the full multimodal model it is model.language_model.layers, vision tower model.visual

    def encode(self, input_ids: Tensor, *, pixel_values: Tensor | None = None,
               image_grid: Tensor | None = None, attention_mask: Tensor | None = None) -> Tensor:
        """Hidden state output from layer L: [T, 1024] bf16. No LM head."""

    def encode_prefix(self, input_ids: Tensor) -> PrefixCache:
        """Prefix forward pass returning full-attention KV and DeltaNet state
        for reuse (question in multi-hop, windows in stage 2)."""

    def encode_continuation(self, cache: PrefixCache, input_ids: Tensor) -> Tensor:
        """Hidden state at layer L for new tokens only, conditioned on prefix."""

    def full_attention_layers(self) -> list[int]:
        """0-based indices of full-attention layers below L (V2 CLOSED: 3, 7, 11, 15, 19, 23)."""

    def save_copy(self, local_path) -> Path:
        """Writes the truncated copy (weights + cfg + metadata) used by GPU jobs (M0-S1-T2)."""

    @classmethod
    def from_copy(cls, local_path, *, cfg=None, device=None, attn_impl=None) -> Backbone:
        """Loads the truncated copy saved by save_copy, offline (V12)."""

    # V5: if attn_implementation "flash_attention_2" is unavailable (does not compile on Windows),
    # the constructor falls back to "sdpa" and then "eager", and logs it.
```

### `cr.model.attention` (M1)

```python
def query_rows_attention(backbone: Backbone, context_ids: Tensor, query_ids: Tensor,
                         heads: list[tuple[int, int]]) -> Tensor:
    """Attention probabilities from query token rows to all preceding positions
    for the requested (layer, head) pairs: [n_heads, n_q, n_ctx] fp32.
    Captures q (last n_q positions) and k (all) via hooks on full-attention layers,
    replicating the module's norms, partial RoPE, and GQA. Never materialize n_ctx × n_ctx."""
```

Mandatory test (V3): on the last `n_q` rows, manually recomputed `softmax(q kᵀ / √d) v` must match the module output in eager mode (before the output gate, if present) within tolerance `1e-2` in bf16.

> **V3 CLOSED** in `runs/2026-11-23-verifiche/REPORT.md`. Measured facts: `Qwen3_5Attention` with 8 Q heads and 2 KV heads (groups of 4, Q head `h` → KV head `h // 4`), `head_dim` 256, **partial RoPE** (64 channels out of 256), **output gate** `attn_output * sigmoid(gate)` applied before `o_proj`, RMSNorm on `q` and `k` over the head dimension with weight **(1 + w)** and product in fp32. The test passes in bf16 and fp32; a naive norm implementation gives ~0.6 relative error, so the exact form must be replicated in `cr.model.attention`.

### `cr.teacher` (M1, M3)

```python
def score_heads(backbone, examples: list[QRExample], *, icr: bool = True) -> pd.DataFrame:
    """For each (layer, head) in full-attention layers: calibrated attention mass
    from question tokens to the answer span, averaged over examples."""

def select_heads(scores: pd.DataFrame, k: int = 16) -> list[tuple[int, int]]: ...

def icr_calibrate(attn_q: Tensor, attn_null: Tensor, *, min_mass: float) -> tuple[Tensor, dict]:
    """max(0, attn_q − attn_null), renormalized over document tokens.
    Also returns diagnostics: calibrated mass, whether mixture was applied, whether example was discarded."""

def make_labels(backbone, heads, example: TrainExample, *, topk: int = 512) -> TeacherLabel: ...
```

### `cr.indexer.head` (M3; provisional version in M2)

```python
class IndexerHead(nn.Module):
    def __init__(self, hidden: int = 1024, n_heads: int = 16, dim: int = 128,
                 key_norm: str = "rmsnorm", activation: str = "relu", key_mlp: bool = False): ...
    def keys(self, h: Tensor) -> Tensor:            # [T, 1024] -> [T, d_I]
    def queries(self, h: Tensor) -> tuple[Tensor, Tensor]:   # -> q [T, H_I, d_I], w [T, H_I]
    def score(self, q: Tensor, w: Tensor, k: Tensor) -> Tensor:
        """Exact fp32 reference: Σ_t Σ_j w[t,j] · act(q[t,j] · k[s]) → [S]. Used in tests."""
```

### `cr.index` (M2)

```python
def fit_channel_scales(keys_sample: Tensor) -> Tensor:            # [d_I] = max|k_c| / 127
def quantize_int8(keys: Tensor, scales: Tensor) -> Tensor:        # int8 [T, d_I]
def fold_query(q: Tensor, scales: Tensor) -> tuple[Tensor, Tensor]:
    """q'_c = q_c · s_c, then per-vector int8: (q_int8 [n, H_I, d_I], s_q [n, H_I])."""

class IndexWriter:
    def __init__(self, root: Path, manifest: Manifest): ...
    def add_document(self, doc: DocMeta, blocks: list[Block], token_ids: np.ndarray,
                     keys_fp16: np.ndarray, flags: np.ndarray, token_block: np.ndarray) -> None: ...
    def close(self) -> None:          # writes manifest, tables, checks hashes

class IndexReader:
    def __init__(self, root: Path, *, device: str = "cuda", load_fp16: bool = False): ...
    keys_int8: Tensor                 # [N, d_I] in VRAM
    scales: Tensor                    # [d_I]
    flags: Tensor                     # [N] uint8 in VRAM
    doc_bounds: Tensor                # [n_docs + 1] global offsets
    def keys_fp16(self, spans: list[tuple[int, int]]) -> Tensor: ...   # reads from RAM (stage 1.5)
    def blocks_for(self, token_start: int, token_end: int) -> list[Block]: ...
    def text(self, token_start: int, token_end: int) -> str: ...
```

### `cr.search` (M2, M4, M6)

```python
def encode_query(backbone, head, question: str, cfg) -> QueryEncoding: ...
def score_all(enc: QueryEncoding, index: IndexReader, *,
              cached: Tensor | None = None, only_new: bool = False) -> Tensor:
    """Per-token score [N] fp16. With only_new=True, evaluates only vectors after
    n_question_tokens and adds `cached` (multi-hop)."""

def pick_windows(scores: Tensor, index: IndexReader, *, n: int, width: int,
                 smoothing: int) -> list[Window]:
    """Per-document box smoothing (never across boundaries), peaks with
    non-maximum suppression, centered windows, deduplication."""

def bm25_search(question: str, k: int) -> list[Window]: ...       # over blocks, trimmed to ~96 tokens
def rrf(*lists: list[Window], k: int = 60, cap: int = 128) -> list[Window]: ...
def maxsim(enc: QueryEncoding, windows: list[Window], index: IndexReader, *, n_out: int) -> list[Window]: ...
def rerank(question: str, windows: list[Window], backbone, heads, *, icr: bool = True,
           mask: str = "causal") -> list[Window]: ...
def to_results(windows: list[Window], index: IndexReader, *, budget_tokens: int) -> list[Result]: ...

class Retriever:
    def search(self, question: str, *, budget_tokens: int = 2048) -> list[Result]: ...
    def search_multihop(self, question: str, *, budget_tokens: int = 4096) -> list[Result]: ...
```

### `cr.eval` (M0)

```python
def recall_at_budget(results: list[Result], gold: list[GoldSpan], budget: int, tokenizer) -> float: ...
def all_hops_covered(results, gold, budget, tokenizer, min_cov: float = 0.5) -> bool: ...
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> BootstrapResult: ...
def decide(res: BootstrapResult, margin: float) -> Literal["beats", "loses", "tie", "inconclusive"]: ...
```

## Configuration

One config per area, loaded and validated by `cr.config` (dataclasses). Each run saves the resolved config in its record. Example `configs/search.yaml`:

```yaml
query:
  template: "Query: {q}"      # identical across hops: question must remain a strict prefix
  max_vectors: 64
stage1:
  smoothing_width: 15
  n_windows: 128              # 1000 if stage15.enabled
  window_tokens: 96
fusion:
  rrf_k: 60
  cap: 128
stage15:
  enabled: false
  n_out: 48
stage2:
  mask: causal                # blockrank only after M6
  icr: true
  null_query: "N/A"
  order: best_near_question
multihop:
  max_hops: 3
  beam: 2
  new_vectors_per_chain: 32
  stage2_cap: 128
```

Default values are listed in [05-reference-numbers.md §1](05-reference-numbers.md#1-default-parameters).

## Dependencies

| Package | Use | Status |
| --- | --- | --- |
| `torch` (CUDA 12.x), `transformers` | Backbone, indexer | V1 CLOSED: `transformers >= 5.12` (`qwen3_5`); measured with 5.24 and torch 2.11+cu128 on sm_86 |
| `flash-attn` 2.x | Full attention, sm_86 | TO VERIFY with model (V5) |
| `flash-linear-attention`, `causal-conv1d` | Fast Gated DeltaNet kernels | Names and necessity TO VERIFY (V4) |
| `triton` | Fused stage 1 kernel | int8 `tl.dot` on Ampere TO VERIFY (V7) |
| `pymupdf` | Text, bbox, page rendering | — |
| `bm25s` + `PyStemmer` | BM25 with Italian stemming | TO VERIFY (V9) |
| `sentence-transformers` | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | TO VERIFY (V12) |
| `pylate` | GTE-ModernColBERT | TO VERIFY (V11) |
| `numpy`, `pyarrow`/`pandas` | Index, tables | — |
| `pytest`, `hypothesis` | Tests | — |

The layout model is integrated into `cr.ingest.extract` behind a `LayoutModel.predict(page) -> list[Block]` interface (`PyMuPdfLayout` is the baseline implementation).

## Quality Rules

- Every numeric module has a test against a slow, simple reference: int8 scoring against `IndexerHead.score` in fp32, smoothing against a NumPy convolution, query-row attention against eager mode.
- Optimized kernels are written only after the PyTorch reference is measured ("complex Triton kernel" risk).
- Every script prints and saves: commit, resolved config, index version, seed.
- No evaluation-set data in `data/train/`: an automated test checks that `doc_id` sets are disjoint.
