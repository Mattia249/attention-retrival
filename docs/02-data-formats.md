# Data Formats

All formats here are contracts between phases: the evaluation set is created in M0 and used through M6; the index is created in M2 and only changes version. Each format has a validator in `tests/test_formats.py`.

## On-Disk Index

```text
index/<index_version>/
├── manifest.json
├── scales.npy                 # [d_I] float32, per-channel int8 scales (shared across shards)
├── docs.parquet               # document table
├── blocks.parquet             # layout block table
├── lexical/                   # BM25 index over blocks
└── shards/
    ├── 000000/
    │   ├── keys_int8.bin      # [n, d_I] int8, row-major
    │   ├── keys_fp16.bin      # [n, d_I] float16 (stage 1.5; optional)
    │   ├── token_ids.bin      # [n] uint32
    │   ├── token_block.bin    # [n] uint32, global block_id (0xFFFFFFFF = no block)
    │   ├── flags.bin          # [n] uint8
    │   └── shard.json         # global offset, n, SHA-256 hash of each file
    └── 000001/ ...
```

- **Shards**: at most $2^{26}$ tokens (~67M) per shard, in practice one shard per ~10M tokens. A document never spans two shards.
- **Global offsets**: global token = `shard.offset + local_position`. `docs.parquet` gives the global intervals of each document; `doc_bounds` for smoothing are derived from it.
- **Hidden states (dev only)**: `hidden/<backbone>-L<L>/shards/<k>/hidden_bf16.bin` `[n, 1024]`, same offsets as the index. Allows re-projecting with a new indexer without re-running the forward pass.

### `flags.bin`

| Bit | Meaning |
| --- | --- |
| 0 | Excluded from index (key zeroed, score forced to 0) |
| 1 | Page marker (`[[page N]]`, with `[[pagina N]]` legacy fallback) |
| 2 | Visual token |
| 3 | Title or leading TOC token |
| 4 | Outlier norm (above configured percentile; excluded only if enabled in config) |
| 5 | Overlap token between long windows (duplicate: keep only one copy in results) |

### `docs.parquet`

| Column | Type | Notes |
| --- | --- | --- |
| `doc_id` | string | Stable: SHA-256 of PDF bytes, first 16 hex chars |
| `path` | string | Original path |
| `title` | string | — |
| `lang` | string | `it`, `en`, ... |
| `n_pages` | int32 | — |
| `token_start`, `token_end` | int64 | Global, half-open |
| `shard` | int32 | — |
| `split` | string | `train`, `dev`, `test` (see document splits) |
| `ingested_at` | timestamp | — |
| `deleted` | bool | Soft delete (tombstone) |

### `blocks.parquet`

Columns follow the `Block` dataclass in [01-architecture-and-repository.md](01-architecture-and-repository.md#shared-types-crtypespy): `block_id`, `doc_id`, `page`, `x0`, `y0`, `x1`, `y1`, `type`, `char_start`, `char_end`, `token_start`, `token_end`. Visual tokens of a page have a block of type `figure` or `table` with the region's bbox.

### `manifest.json`

```json
{
  "index_version": "2027-03-14-a",
  "created_at": "2027-03-14T10:22:00Z",
  "backbone": {"repo": "Qwen/Qwen3.5-0.8B", "revision": "<HF commit hash>", "layer": 12, "dtype": "bfloat16"},
  "indexer": {"kind": "trained", "checkpoint": "ckpt/indexer-0042.pt", "sha256": "...",
              "n_heads": 16, "dim": 128, "key_norm": "rmsnorm", "activation": "relu"},
  "quant": {"scheme": "int8_per_channel", "scales": "scales.npy", "calibration_tokens": 2000000},
  "exclude": ["bos", "template", "page_marker", "empty_line"],
  "sequence": {"title_and_toc_first": true, "max_tokens_per_pass": 262144,
               "long_doc_window": 200000, "long_doc_overlap": 4096},
  "vision": {"enabled": false},
  "stats": {"n_docs": 512, "n_tokens": 10234112, "n_blocks": 381200},
  "shards": ["shards/000000"]
}
```

Rule: **any change to backbone, L, indexer, quantization, or exclusion rules creates a new `index_version`.** `IndexReader` refuses to combine an index and an indexer with mismatched hashes.

## Evaluation Set

Files: `data/eval/real.jsonl` (real set, 280 questions) and `data/eval/dev_synth.jsonl` (synthetic dev set). One question per line.

```json
{
  "qid": "pt-0042",
  "type": "puntuale",
  "question": "Qual è la soglia di rimborso prevista per le trasferte all'estero?",
  "lang": "it",
  "gold": [
    {"doc_id": "a3f9c2e1b4d5e6f7", "char_start": 18234, "char_end": 18391,
     "page": 41, "bbox": [72.0, 410.5, 523.0, 462.0], "hop": 1}
  ],
  "split": "test",
  "source": "manuale",
  "annotator": "matti",
  "created_at": "2026-12-02",
  "notes": ""
}
```

- `type`: `puntuale` (factual/point), `multihop`, `tabella` (table), `figura` (figure).
- `gold`: one or more spans. In multi-hop, `hop` gives the order; each span must be at least 50% covered. For figures, `char_start`/`char_end` may be absent: `page` and `bbox` count.
- Spans are in **characters of the extracted text**, not tokens: this keeps the set valid across tokenizer and extraction changes. If extraction changes, `scripts/eval_remap.py` realigns spans by matching text and flags any it cannot find.
- Note on extraction markers: extracted text inserts `[[page N]]` markers (with `[[pagina N]]` supported as a legacy fallback).
- For tables, the span is the cell or row and the bbox is the row's bbox.

## Teacher Labels

Files: `data/teacher/<run>/part-*.parquet`, one row per example.

| Column | Type | Notes |
| --- | --- | --- |
| `example_id` | string | — |
| `doc_id` | string | — |
| `question` | string | — |
| `context_tokens` | int32 | Context length used (8K, 32K, ≥ 128K) |
| `doc_token_start` | int64 | Offset of context in document |
| `heads` | list<struct<layer, head>> | QRHeads used |
| `topk_idx` | list<int32>[512] | Positions in context |
| `topk_p` | list<float16>[512] | Calibrated and renormalized probabilities |
| `residual_mass` | float32 | 1 − Σ topk_p, distributed uniformly over the rest in KL |
| `calibrated_mass` | float32 | Mass after ICR relative to raw mass |
| `mixed` | bool | `true` if 90/10 mixture with raw was applied |
| `kept` | bool | `false` if example was discarded (empty target or filter) |
| `answer_spans` | list<struct<start, end>> | In context tokens, for InfoNCE |

## Synthetic Data

File: `data/synth/<run>.jsonl`.

```json
{
  "qid": "sy-000123",
  "doc_id": "a3f9c2e1b4d5e6f7",
  "type": "puntuale",
  "question": "...",
  "answer_char_spans": [[18234, 18391]],
  "hop2": null,
  "generator": {"model": "Qwen 27B local", "prompt_version": "p3", "temperature": 0.7},
  "teacher_filter": {"passed": true, "mass_on_span": 0.41},
  "split": "train"
}
```

For two-hop questions, `hop2` contains `{"question_part": "...", "answer_char_spans": [[...]], "doc_id": "..."}`.

### Fields Added by the Strata Generator (prompt `p2`)

The local generator also writes: `answer_text` (verbatim quote, searched literally in extracted text), `header_text` (for `tabella`: header rows, `null` for `puntuale`; their characters precede the span), `lingua` (`it`/`en`), `finestra` (character offset of the ~3K-token source window), and `pagine` (first and last page of the window, 0-based).

### Frozen Dev Set `dev-p2r1.v1` (2026-11-25)

File: `data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl` with `dev-p2r1.v1.manifest.json` (SHA-256, counts). **1,115 questions** (848 `puntuale`, 267 `tabella`; 488 Italian, 627 English) across 51 `dev` documents. Frozen: any fix produces `v2`.

Provenance: the 1,501 `dev-p2` questions went through a GPT-agent repair workflow (triage, rewrite, verification, blind judgment; modules `cr.data.repair*`, scripts `scripts/gpt_review*.py`) and a second blind pass by Sol with a rubric (header, scope, standalone). A question is discarded if Sol judges the header `no`/`parziale` or the answer not `si` (181 discards in pass 2, 203 in Phase 2; all 10 negative controls rejected). Extracted text and original files are untouched. Extra fields over `p2`:

- `riparazione`: `{versione, tipi, domanda_originale, header_originale, span_header_originale, giudice}`. `tipi` is empty if the question is unchanged (919 of 1,115); otherwise it lists the repairs made (question rewrite, new header) and preserves the original. `giudice` has `corretta`, `autonoma`, `scelta` (original or repaired), and reason.
- `secondo_passo`: `{gravita, difetti, nota}` from Sol's second judgment. Sol's `gravita` is **strict on standalone quality** (flags `grave` when the question alone does not name the full title or scope): not used for filtering, kept as a difficulty signal for analysis (~600 kept questions carry `grave`).

Measured quality (limitations): blind audit by Claude subagents (not independent of prompt authors, small samples). Before pass 2: 8 severe questions out of 134 (6.0%, 95% CI 3.1–11.3%). After filtering, out of 100 kept questions: 1 severe (1.0%, CI 0.2–5.4%), i.e., **~11 out of 1,115** (wide interval). No human ground truth exists: manual inspection remains open.

## Document Splits

- `data/splits/documents.csv`: `doc_id,split`, 80/10/10 across `train`, `dev`, and `test`, stratified by document type and language.
- The real set uses only `test` documents (and `dev` for threshold tuning). Synthetic training questions are generated only from `train` documents.
- Automated test: the intersection of `doc_id` sets between training and evaluation must be empty.

## Nested Corpora

`data/corpora/{1M,10M,50M}.txt`: lists of `doc_id`s. Each list contains the previous one; answer documents for the evaluation set are in all lists; only distractors of the same document type are added (same type and language distribution). Script: `cr.data.corpora.build_nested()`.

## Experiment Registry

Each run writes `runs/<YYYY-MM-DD>-<name>/`:

```text
config.yaml          # resolved config
meta.json            # git commit, index_version, indexer hash, seed, GPU, duration
per_question.jsonl   # qid, system, recall@1K/2K/4K, coverage, per-stage latencies
summary.json         # means, p50/p95, bootstrap intervals vs baselines
```

`per_question.jsonl` is required: paired bootstrap operates question by question.
