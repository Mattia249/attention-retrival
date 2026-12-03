# M0 · Foundations (S1–S3)

**Goal**: everything needed to measure before building. Includes the verified environment, the backbone running truncated at L, PDF extraction, the evaluation set, baselines, and closed open decisions.

**Outputs**: a real set of 280 questions, baseline numbers, tie margins, G5 thresholds, the V1–V13 verification report, and hidden-state norms at layers 8–16.

**Depends on**: nothing. **Unlocks**: M1 (S4 can start after S1).

---

## S1 · Environment, Technical Verifications, Extraction

### M0-S1-T1 · Repository skeleton

- Create the structure of [01-architecture-and-repository.md](../01-architecture-and-repository.md#repository-structure), with `pyproject.toml`, `pytest`, `ruff`, and `.gitignore` for `data/`, `index/`, and `runs/`.
- Create `cr/types.py` with shared dataclasses and `cr/config.py` with default YAML loading.
- **Acceptance**: `pytest -q` passes; `python -c "import cr; cr.config.load('configs')"` prints the resolved config.

### Technical verifications V1–V13

Each verification produces a section in `runs/<date>-verifiche/REPORT.md`, with the command executed, outcome, and numbers. Until a verification is closed, the corresponding details in the guide remain "to be verified".

| ID | What is verified | Test that closes it |
| --- | --- | --- |
| V1 | Hugging Face class of Qwen3.5-0.8B, minimum `transformers` version, decoder layer attribute path, separation between language model and vision tower | Load, `print(model)`, text-only forward; layer path written to `configs/backbone.yaml` | → **CLOSED** in `runs/2026-11-23-verifiche/REPORT.md`: `Qwen3_5ForCausalLM` (`AutoModelForCausalLM`), `model.layers`, transformers >= 5.12, separate towers |
| V2 | Which layers are full attention: the plan lists 4, 8, 12, 16, 20, 24 (1-indexed) | Read the config field describing layer types; a test compares the list against the plan | → **CLOSED** in `runs/2026-11-23-verifiche/REPORT.md`: `text_config.layer_types` = 4, 8, 12, 16, 20, 24 (1-indexed, matches) |
| V3 | Attention structure: norms on q and k, RoPE (partial or not), output gate, GQA map from 8 Q heads to 2 KV heads, head_dim 256 | Manual recomputation of attention for the last n_q rows; must match module eager output (1e-2 tolerance in bf16) | → **CLOSED** in `runs/2026-11-23-verifiche/REPORT.md`: GQA 8Q/2KV, head_dim 256, 25% partial RoPE, output gate present, RMSNorm (1 + w); numerical test green |
| V4 | Fast Gated DeltaNet kernels (packages and whether needed) | 32K-token forward with and without kernels; record timing and fallback messages | → **OPEN, fallback recorded** in `runs/2026-11-23-verifiche/REPORT.md` + `kernel.json`: `flash-linear-attention` and `causal_conv1d` do not compile on Windows (CUDA 13.0 vs torch cu128 binaries); transformers uses the **PyTorch reference implementation** (12,800 tokens/s at L = 12 with sdpa on a 50K-token forward) |
| V5 | FlashAttention 2 on sm_86 with the model; memory at 262K tokens up to L | 262,144-token forward up to L = 16 without OOM; record peak VRAM | → **FAILED at 262K, action recorded** in `runs/2026-11-23-verifiche/REPORT.md` and `runs/2026-11-23-throughput-encode/`: `flash-attn` fails to install (CUDA 13.0 vs torch cu128) and **the FLASH sdpa backend does not exist with head_dim 256 on sm_86** (EFFICIENT and MATH remain). Discovery: HF calls sdpa with `enable_gqa=True` and torch falls back to MATH, O(n²) (16K at L = 16 already OOMs); `cr.model.backbone.sdpa_without_native_gqa` expands KVs and switches to the efficient backend, linear memory (~0.115 MiB/token, peak 16.6 GiB at 128K). **Single forward: max 131,072 tokens; 262,144 → OutOfMemoryError** under the 90% VRAM cap. Action: 262K is handled in cached blocks (M1-S4-T2) or with `fla` + `flash-attn` on Linux/WSL2 |
| V6 | `torch._int_mm`: shape constraints and throughput on the 3090 | Benchmark reporting measured TOPS, compared against the ~284 theoretical cited from memory | → **CLOSED** in `runs/2026-11-23-verifiche/REPORT.md`: `torch._int_mm` 8192³ = **61.6 TOPS**, fp16 = **64.0 TFLOPS** (0.96x ratio, ~22% of ~284 theoretical) → **int8 indexer is not worthwhile**, use fp16/bf16 (docs/05) |
| V7 | `tl.dot` int8 with int32 accumulation in Triton on sm_86 | Minimal kernel matching `torch._int_mm` on random matrices | → **OPEN, go-ahead recorded**: `triton-windows 3.9.0` compiles and runs on Windows (integer kernel verified equal to torch); int8 `tl.dot` matmul measured in M4-S10-T1 |
| V8 | PCIe link width and generation after motherboard swap | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` under load, plus a 1 GB host → device copy from pinned memory (GB/s) | → **OPEN, baseline recorded**: gen 4 x16 link (max 4 x16); 1 GiB pinned copy at **10.2 GiB/s** with idle GPU and 4.1 GiB/s with busy GPU. To be rerun after motherboard swap |
| V9 | `bm25s` with Italian stemming | Index of 1,000 blocks; "rimborsi" finds "rimborso" | → **CLOSED** in `runs/2026-11-23-verifiche/REPORT.md` + `bm25.json`: 1,000 real blocks indexed with bm25s 0.3.16 + Stemmer(italian); "rimborsi" finds the block with "rimborso" at **rank 0** with stemmer, rank 1 without (context words only) |
| V10 | jina-embeddings-v3: license, per-token embeddings before pooling, `retrieval.passage` adapter, 8,192-token context | Late chunking on a 6K-token document: one vector per block; license noted in report | → **CLOSED** in `runs/2026-11-23-embeddings/REPORT.md`: with transformers 4.46.3 in `envs/tf4` (`PYTHONPATH=envs/tf4 HF_HUB_OFFLINE=1`; with transformers 5.24 remote code fails, `all_tied_weights_keys`). Full-document forward with **`retrieval.passage` adapter applied** (adapter_mask + task prefix; cosine 0.69 with/without adapter), 7,360 XLM-R tokens within 8,192, **64 vectors for 64 blocks** (character spans, before pooling), 7 of 8 queries with expected block in top 3. `encode(output_value='token_embeddings')` is not implemented in remote code. **License cc-by-nc-4.0**: must be noted in product |
| V11 | PyLate with GTE-ModernColBERT | Indexing and search on 100 chunks | → **CLOSED** in `runs/2026-11-23-embeddings/REPORT.md`: 100 real chunks indexed with `pylate.models.ColBERT` + GTE-ModernColBERT in 35.6 s (CPU), token embeddings `[85, 128]`, MaxSim search (pylate 1.6 does not expose `.score`: manual MaxSim), **known example at top for 5/5 queries**. **Rerun on GPU**: 100 chunks indexed in 4.0 s, 5/5 queries ok |
| V12 | Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B: correct prompts and instructions | Search and rerank on 100 chunks, with a known example at top | → **CLOSED** in `runs/2026-11-23-embeddings/REPORT.md`: Qwen3-Embedding-0.6B (last token, L2) → **known example at rank 0** on 100 chunks; Qwen3-Reranker-0.6B with `yes`/`no` logits (tokens 9693/2152) → **at top after rerank**; prompt in record (`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: …`, passages without instruction); 355 s on CPU; **rerun on GPU: 6.1 s**, same outcome |
| V13 | Qwen3.5 visual input: processor, visual tokens per page at chosen resolution, correspondence between visual tokens and page regions | One page: token count compared with expected 1,280–1,792; patch map saved | → **CLOSED** in `runs/2026-11-23-visivo/REPORT.md`: `Qwen3VLProcessor`, patch 16, merge 2; **120 dpi → 1,364 tokens/page** (expected 1,280–1,792; 96 dpi 875, 150 dpi 2,145), patch map saved (`patch_map.json` + grid PNG). Requires `torchvision` (installed 0.26.0+cu128) |

- **Acceptance**: the report covers V1–V13. Every failed verification has an action: an alternative or a guide update.

### M0-S1-T2 · Truncated backbone

- Implement `Backbone.__init__`, `encode`, and `full_attention_layers`. Truncation discards layers after L and the LM head.
- **Acceptance**:
  - On a 2K-token input, `encode` output matches `hidden_states[L]` of the full model (`output_hidden_states=True`), within bf16 tolerance.
  - Record throughput in tokens/s at 8K, 32K, 128K, and 262K tokens for L ∈ {8, 12, 16}.

- **Status: PARTIALLY DONE.** `encode` matches `hidden_states[12]` on the real model (`pytest -m slow` test, `runs/2026-11-23-verifiche/`); **truncated copy saved locally**: `resources/troncati/qwen-qwen3-5-0-8b-L{8,12,16}-bfloat16.pt` (802/960/1,119 MiB, `scripts/save_truncated.py`, offline loading with `Backbone.from_copy`). **Measured throughput** at 8K/32K/128K/262K for L ∈ {8,12,16} with sdpa and eager (`runs/2026-11-23-throughput-encode/`, 2026-11-23): sdpa **38,654 / 24,974 / 18,741 tokens/s at 8K** (L = 8/12/16), 26,792 / 17,442 / 13,041 at 32K, 13,959 / 9,428 / 7,127 at 128K (peak 15.7–16.6 GiB); eager 32,540 / 20,999 / 15,731 at 8K but **OutOfMemory at 32K** (and unfeasible at ≥ 128K); **262K: OutOfMemory for sdpa at every L** (see V5). Peak memory is now per-measurement (`Backbone.throughput` resets the counter) and the benchmark has a 90% VRAM cap (fail-fast). Part of the criterion ("at 262K") therefore remains **unmet in a single forward**, with action in V5.

### M0-S1-T3 · Text and layout extraction

- `cr.ingest.extract`: reading-order text and per-word bboxes with PyMuPDF; blocks from your layout model via the `LayoutModel.predict(page)` interface.
- Page markers (`[[page N]]`, with `[[pagina N]]` legacy fallback) in text; character offsets for each block.
- Script `scripts/show_blocks.py`, which renders a page with block bounding boxes, for visual inspection.
- **Acceptance**:
  - On 5 diverse PDFs (one with tables and one with figures), `blocks.parquet` is valid.
  - Each block's text, read with `char_start:char_end`, matches the box content (visual check on 3 pages per PDF).

- **Status: DONE** (`cr/ingest/extract.py`, `scripts/extract_corpus.py`, `scripts/show_blocks.py`). Dev corpus = 31 Wikipedia PDFs (`data/raw/wikipedia/`, 1,032 pages): **10,850 blocks, 31/31 valid documents**, 1,330,415 tokens, tables (`table` + `table_row`) and figures detected, non-overlapping character offsets, `text[char_start:char_end]` = box text (`runs/2026-11-23-estrazione/REPORT.md`). The user's layout model hooks into `LayoutModel.predict(page)`; `PyMuPdfLayout` is the baseline implementation. Tests: `tests/test_extract.py` (synthetic two-column, table, figure PDFs + corpus).

### M0-S1-T4 · Hidden-state norms

- On 1M corpus tokens measure ‖h‖ at layers 8, 12, and 16 by token category: BOS, first token of document, `.`, `\n`, punctuation, stopwords, other.
- **Acceptance**: `runs/.../norms.md` contains:
  - 50th/99th/99.9th percentiles by category and layer;
  - share of tokens above the 99.9th percentile and their categories.

  The report decides the default for `index.exclude` in M2.

- **Status: DONE** (`bench/hidden_state_norms.py`, 1,000,000 tokens × L ∈ {8, 12, 16}). Median norm **1.979 / 2.102 / 3.80**; tokens below 0.5·median **0.0%** at all three layers; 0.1% of tokens above the 99.9th percentile (categories: `other`, `first token`, `stopword`, `punctuation`; the `newline` category is empty because the Qwen tokenizer emits no newline-only tokens). Encoding: 1M tokens in 33–58 s (19,200 tokens/s at L = 8, chunk 2,048, peak 1.4 GiB). **Decision: `index.exclude` applies only to queries**, because on the corpus the norm filter excludes nothing (`runs/2026-11-23-norme-hidden-state/REPORT.md` and `norms.md`).

---

### GPU Queue (how the 3090 window is used)

Preparation **already done without GPU** (`scripts/prepare_queue.py`, record `runs/<date>-prepara-coda/`): fixtures `data/fixtures/` (100 real chunks, 7,421-token document with block spans, 8 queries with expected block), HF cache prefetch of V10/V11/V12 weights with annotated licenses.

**Queue executed on 2026-11-23** (free GPU): `visivo`, `bm25`, `kernel`, `norme` (8K chunks: 1M tokens in 39–81 s depending on L, peak ≤ 6.3 GiB) ok; `embeddings` closed V11 and V12 on GPU, V10 closes only with transformers 4.x (`envs/tf4`, unversioned). The `throughput` job found that the free-VRAM gate was hiding the 262K attempt (the desktop uses ~3 GiB): now the gate is only `--min-free-gib` and the 90% cap enforces the limit.

In the free window, a single command:

```
python scripts/run_queue.py            # full queue, with free-VRAM gate
python scripts/run_queue.py --solo throughput,kernel
```

| job | what it closes | VRAM threshold |
| --- | --- | --- |
| `throughput` | 8K/32K/128K/262K table for L ∈ {8,12,16} (sdpa **and** eager) + **V5** (262,144 tokens at L = 16, peak memory) | 20 GiB free |
| `kernel` | V4, V5, V6, V7, V8 (sdpa/eager comparisons, int8 TOPS, PCIe under load) | 8 GiB |
| `embeddings` | V10, V11, V12 | 6 GiB |
| `norme` | T4 with 8,192 chunks (time and memory for 1M tokens) | 12 GiB |
| `visivo` | V13 (already closed; reruns on CPU) | 0 |
| `bm25` | V9 (already closed; reruns on CPU) | 0 |

Exits **0** if everything runs, **3** if some rows were deferred due to VRAM (re-read `runs/<date>-coda-gpu/REPORT.md`), **1** if a job failed. Each job keeps its own record in `runs/` with `config.yaml` and `meta.json`.

---

## Decisions Closed Early (previews M0-S5-T3)

Each decision has its number in the cited record; the guide is updated here, not in scattered defaults (docs/05).

| Decision | Outcome | Number / record |
| --- | --- | --- |
| Int8 or fp16 indexer (M4-S10-T1) | **fp16/bf16**: int8 gives no gain | `torch._int_mm` 61.6 TOPS vs fp16 64.0 TFLOPS (0.96x), `runs/2026-11-23-verifiche/` |
| `index.exclude` for corpus (M2-S7-T4) | **queries only**: excludes nothing on corpus | 0.0% of tokens below 0.5·median at L = 8/12/16, `runs/2026-11-23-norme-hidden-state/` |
| `attn_implementation` | **sdpa** with expanded KVs (`sdpa_without_native_gqa`); eager only up to 8K | sdpa 25,419 vs eager 21,355 tokens/s at 8,192 tokens (L = 12), peak 1.9 vs 6.4 GiB; eager OOM at 32K, `runs/2026-11-23-verifiche/` and `throughput-encode/` |
| Layout model (M0-S1-T3) | **`PyMuPdfLayout`** (PyMuPDF geometry) as baseline, user model behind `LayoutModel.predict(page)` | 10,850 blocks across 1,032 pages, 31/31 valid, `runs/2026-11-23-estrazione/` |
| Document `doc_id` | SHA-256 of PDF bytes, first 16 characters (docs/02) | `cr.ingest.extract.doc_id_for_path`, 31/31 matching manifest |
| Starting layer L | **12** (3 full-attention layers: 3, 7, 11) | V2 and `configs/backbone.yaml`; encode = `hidden_states[12]` |

## S2 · Evaluation Set and Metrics

### M0-S2-T1 · Annotation guidelines

- `data/eval/LINEE_GUIDA.md`: what a minimal span is, how to annotate a table (cell or row), a figure (page and bbox), a multi-hop (all spans, in order); questions in natural Italian; no questions copied from the text.
- **Acceptance**: 20 pilot questions annotated; guidelines revised after the pilot.

### M0-S2-T2 · Annotation tool

- A minimal app (Streamlit or Gradio) showing the page and extracted text. Selecting text records `char_start`/`char_end`; for figures, draw the bbox. The app writes `real.jsonl` in the format of [02-data-formats.md](../02-data-formats.md#evaluation-set).
- **Acceptance**: the format validator passes on all rows written by the app.

### M0-S2-T3 · Inventory and document split

- `data/splits/documents.csv` with 80/10/10 split, stratified by document type and language; `doc_id` = SHA-256 of the PDF.
- **Acceptance**: a test verifies that splits are disjoint and stable, i.e., rerunning the script yields the same result.
- **Status (2026-11-24)**: done. `scripts/prepare_dataset.py` → `data/splits/documents.csv` and `dataset.json`. The split unit is the **group** (normalized issuer + MinHash near-duplicates, `cr.data.dedup`), not the individual document: an issuer belongs to a single set. Roles: `principale` (80/10/10 stratified by type and detected language), `controllo_facile` (CUAD contracts: stay in `train` as distractors, never in dev/test or synthesis), `fuori_ambito` (language other than it/en), and `duplicato` (copies with Jaccard ≥ 0.9) with split `escluso`. Tests: `tests/test_splits.py` (groups never split, result independent of file order, roles excluded from dev/test).
- **Reversible defaults** (chosen without user reply, recorded in `dataset.json`): CUAD as easy control, Spanish out of scope, long documents segmented at 120,000 tokens (max forward measured in V5 without kernels is 131,072 at L = 16; 262,144 OOMs), `presentazione_investitori` type "thin" (24 documents, 12 issuers, below the minimum of 25).
- **Adding documents without breaking splits (2026-11-24)**: `prepare_dataset.py` **freezes** existing `documents.csv` (`cr.data.splits.frozen_groups`): every already-assigned document stays where it is (`verify_frozen` check before replacing the file; `.bak` copy), new groups rebalance 80/10/10, a new document that would bridge groups from different splits is excluded (`ponte`), a dev/test group already at 3 documents accepts no more (`oltre_tetto`), and between two copies the newer one is excluded (`copies_to_exclude`). `--ricalcola` ignores the freeze and should be avoided. Tests in `tests/test_splits.py`.

### M0-S2-T4 · First half of the real set

- Roughly 140 questions on `test` documents, distributed across types in proportion to the total (120/80/40/40).
- **Acceptance**: 140 valid rows and per-type counts in the report.

### M0-S2-T5 · Evaluation library

- `cr.eval.metrics` (recall at budget with truncation and overlaps, coverage, all hops, recall@k, nDCG), `cr.eval.bootstrap` (`paired_bootstrap`, `decide`), and `cr.eval.runner`.
- Property-based tests (`hypothesis`):
  - recall increases with budget;
  - a duplicate result does not change recall;
  - an oracle system scores 1.0.
- **Acceptance**: tests pass; runner writes a valid `per_question.jsonl` for a dummy system.

---

## S3 · Baselines, Full Set, Decisions

### M0-S3-T1 · Full real set

- Reaches 280 questions: 120 point, 80 multi-hop, 40 tables, 40 figures.
- **Acceptance**: 280 valid rows; no `doc_id` outside the `test` split (or `dev`, if used for calibration).
- **User decision (2026-11-24): the real set is synthetic.** Manual annotation is unavailable: the 280 questions (120 point, 80 multi-hop, 40 tables, 40 figures) are generated with Strata on `test` documents only and reviewed by Haiku and, on a sample, by the advisor. Limitations to report with every result: no human ground truth; the same generator will produce the training data, so evaluation is not independent of training; synthetic questions often repeat words from the passage, favoring BM25 and lexical baselines. `cr.data.synth` still lacks `figura` and `multihop` types.

### M0-S3-T2 · Synthetic dev set v0

- Minimal `cr.data.synth`: the 27B local LLM generates questions with answer spans on `dev` documents. Target: 1–2K questions.
- Manual check of 50 questions, recording the share of good ones.
- **Acceptance**: valid `dev_synth.jsonl` and share of good questions in the report. If below 70% (provisional), revise the prompt before M3.
- **Status (2026-11-24)**: the generator is **Strata** (Swift-Qwen3.8-Flash-Next IQ3_S, local, `parallel: 1`), not the 27B; it uses all GPU and RAM, so generator and teacher/training are **sequential** phases (WSL shut down, no GPU jobs: `cr.gpu_guard`). `cr.data.synth` generates from **~3K-token windows** (not full documents), requests the answer as a **verbatim quote**, and searches for it in `text.txt`: if not present verbatim the question is dropped, otherwise `answer_char_spans` is verified. Filters: length, passage dependence ("the text…"), answer copying (> 6 consecutive words), language, duplicates; `tabella` type is assigned if the answer falls in `table_row` rows. `figura` and `multihop` types are still missing. `scripts/strata_dataset.py` (launched by `scripts/launch_strata_dataset.ps1`, detached) runs benchmark, dev_synth (≈200 questions on `dev` documents), and an answer check on ~60 questions; it does **not** run large-scale generation (50–200K), which awaits ≥ 70% judgment and G1. Offline test with a mock server: `tests/test_synth.py`.
- **First run and review (2026-11-24)**: `dev-2026-11-24` (prompt `p1`) produced 842 questions on 32 `dev` documents in 0.53 hours (386 windows: plan finished, no errors). Review with 16 Haiku subagents on all 842 questions plus 84 negative controls (answer from another window; 84/84 caught): **632 good (75.1%)**, but `puntuale` 86% vs `tabella` 42%. The cause on `tabella` is structural: the answer was a bare row without column header, so the number was unidentifiable; the sample also shows some reviewer leniency on tables, so 75% is an upper bound. This is an LLM review, **not** the manual check in the plan: a manual check of ~50 questions and G1 go-ahead are still needed before large-scale generation. Files: `data/synth/dev-2026-11-24.{jsonl,buone.jsonl,revisione/}`; tools: `scripts/review_questions.py`. Prompt `p2`: for table rows the question must name row label and column, and `answer_char_spans` also includes the table header (`header_text`).
- **Second run, prompt `p2` (2026-11-24)**: `dev-p2-2026-11-24`, on all **51** `dev` documents (32 old + 19 from the 200 PDFs acquired later), 716 windows in 0.97 h: **1,501 questions** (1,059 point, 442 table), 0 invalid JSONs. Haiku review of all 1,501 + 150 negative controls (150/150 caught): **1,159 good = 77.2%**, `puntuale` 83.6% and `tabella` **62%** (with `p1`: 42%). Automatic judgment by Strata itself on 60 questions gave 66.7% (below threshold, but it is the same model judging itself): the independent review counts. The table defect remains: 136 of the 168 non-good `tabella` questions are judged `parziale` (standalone yes) and reviewer notes mainly cite the year or column missing from the marked passage (read on 10 sampled notes, not counted across all); index rows barely appear (1 question out of 442 asks for a page). For the dev set, `data/synth/dev-p2-2026-11-24.buone.jsonl` is used (1,159 questions; the full `.jsonl` file remains intact). **Still open**: the manual check in the plan, with 50 questions ready in `data/synth/dev-p2-2026-11-24.controllo_manuale.md` (Haiku verdicts hidden in `.chiave.json`), and G1 go-ahead before large-scale generation. LLM review, not human: 77.2% is an upper bound.
- **Advisor check instead of manual check (2026-11-24)**: at the user's request, the 50 questions were judged by the advisor (a stronger model, not a person) before seeing Haiku's key (`data/synth/dev-p2-2026-11-24.controllo_advisor.json`). Out of 50 (30 table and 20 point: the sample has 60% tables vs 29% overall) good ones are **40/50 = 80%** under the lenient rule (an incomplete but true header is accepted) and **36/50 = 72%** under the strict rule; point 16/20, table 24/30 and 20/30. Above the provisional 70% under both, but the sample is small (~±11 points). On the same 50, Haiku gave 28 good (56%): it was stricter in 16 cases (12 tables: its notes say the year or column was only in the context next to the marked passage) and less strict in 3 (wrong scope, slide label, index row); agreement 31/50. Defects found: (1) **wrong scope** (3 of 50: group-level question answered from a segment or parent-company statement), because the window lacks page header and section title; (2) **bad table header** (slide label, index row, data row) or missing sub-columns; (3) **altered proper name** (one question asks 'Angela Visconti', document has 'Angelica': verified in extracted text); (4) non-unique answer across documents or within the same document (2 cases). This is a model check: no human ground truth exists. Before the real set, a `p3` prompt is needed with section title and page header, mandatory scope in the question, header = nearest numberless row above the table, no index pages, and a check that proper names appear verbatim in the window.
- **Extraction and MuPDF crashes (2026-11-24)**: on some PDFs `page.find_tables()` causes a native MuPDF crash (0xC0000005) on specific pages. `scripts/extract_corpus.py` reruns the document skipping tables on that page (`CR_SENTINELLA` + `CR_PAGINE_SENZA_TABELLE` sentinel) and writes `pagine_senza_tabelle.json` in the document folder; timeout scaled with pages (`timeout_documento`). Tables on those pages are lost, not the document: dev Cementir p. 397 and Baxi pp. 79, 83–85; train SAP pp. 119, 177, 198, 200, 209, 224, 227, Caleffi pp. 19, 28, 339–342, Intesa p. 22, Buzzi p. 236, and Consolidated Non-Financial Statement `bb31847fdc104d0c` p. 39 (0-indexed pages, like `page.number`).
- **Per-page probe and recovery (2026-11-24)**: rerunning the document on every crash costs a full extraction from page 0 per bad page, and SAP had exhausted the 6 retries on 7 bad pages. `scripts/probe_tables.py` does the work once, resumes from page + 1 after a crash or hang (over 180 s on a page), and verifies that each bad page also fails alone in a fresh process and passes with tables skipped (7/7 on SAP and 6/6 on Caleffi did). `extract_corpus.py --pagine-senza-tabelle <json>` starts from that list. Fanuc (755 pages, test): no bad pages and 21 minutes alone, so exceeding 161 minutes was consistent with PC load rather than the document. `counts.csv` had shifted columns (titles with commas, CRASH rows): now written with `csv`.
- **Extraction outcome**: all 457 `principale` documents of train, dev, and test have text, blocks, and words in `data/extracted/`; tokens (same Qwen tokenizer, 204 of 204 identical to reports) are in `data/extracted/token_per_documento.json`. Five train presentations are images without selectable text (~15–20 bytes per page; the next document has 108): the validator does not check this, so they are in `data/splits/esclusi_estrazione.json` (`785d6ace435bd321`, `147e882299f1341e` Unilever; `dc584a758030ee1c` Kantar; `736b688d9d8731fe` IEG; `26b52bd464eb70cd` FS Italiane; 146 pages, 1,049 tokens total) and `documents.csv` (frozen) is untouched. After exclusion, 452 documents and 53.6M tokens remain: train 348 documents and 42.2M, test 53 and 6.0M, dev 51 and 5.4M. Exclusion must be applied when building nested corpora and synthesis.
- **Repair with GPT agents and frozen dev set (2026-11-25)**: the 1,501 `p2` questions were reviewed by an agent workflow (Luna for trivial tasks, Terra for less trivial ones, Sol as blind judge; code verifies verbatim what models propose) in three passes: triage and rewriting, Sol judgment on each question, second Sol pass with the audit grid. Outcome: **1,115 questions kept** (`dev-p2r1.v1`, 848 point and 267 tables, 51 documents), 10 of 10 negative controls rejected. Blind audit (Claude, non-human): before pass 2, 6.0% severe questions (95% CI 3.1–11.3%), after filter 1/100 (CI 0.2–5.4%), i.e., ~11 out of 1,115: **the target of 10–20 errors is plausible, not proven**. The dominant defect was incomplete table header (column, year, or unit underivable), followed by missing scope and chart fragments. The pass does not exhaust ground truth: human checking is still needed. Format and provenance in [02-data-formats.md](../02-data-formats.md#frozen-dev-set-dev-p2r1v1-2026-11-25). Impact on generator: `p3` rules derived from defects (mandatory scope, title and page header in window, header = rows above table, no TOCs, verbatim proper names) are in `cr.data.synth`; large-scale generation remains paused until G1 gives the go-ahead. **BM25 difficulty** (`cr.eval.difficulty`, `scripts/bm25_difficulty.py`, outcome in `fase2/difficolta_bm25.{jsonl,json}`): on 512-token-equivalent windows across the entire `dev` corpus, recall@1/5/20/100 = 0.52/0.80/0.92/0.98 (Italian harder: 0.45 at @1; point 0.52 and table 0.52); only 4% (43) are "hard" (rank > 50). The set is therefore **easy for BM25** because questions inherit the passage's vocabulary: the low-lexical-overlap subset is needed to discriminate retrievers. `p3` rules would filter ~15% of the 1,115 repaired questions (missing scope 77, headers ~60); actual yield will be seen only on the first run.

### M0-S3-T3 · Baselines

- **Depends on M0-S3-T4**: nested corpora must be built first.
- BM25 (full documents and chunks), chunk RAG with reranker, late chunking with jina-embeddings-v3 and GTE-ModernColBERT, as in [04-evaluation-protocol.md](../04-evaluation-protocol.md#baselines).
- All on a corpus containing `test` and `dev` documents plus distractors (the 1M-token nested corpus).
- **Acceptance**:
  - `per_question.jsonl` for each baseline on the real set and synthetic dev;
  - a table with recall at 1K, 2K, and 4K tokens, by question type, with bootstrap intervals;
  - p50 and p95 latencies.

### M0-S3-T4 · Nested corpora

- `cr.data.corpora.build_nested()`: 1M and 10M token corpora (50M if own corpus suffices; otherwise add public distractors of the same type, chosen now).
- **Acceptance**: lists are nested (test); documents with answers are present at each scale; type and language distribution reported per scale.

### M0-S3-T5 · Margins and thresholds

- Fix the final tie margin, currently provisional at ±3 points. Use observed variability across baselines (bootstrap interval width) and the minimum difference that matters for the product.
- Fix the G5 threshold for tables and figures.
- **Acceptance**: values are written in [05-reference-numbers.md](../05-reference-numbers.md) and in the doc.

### M0-S3-T6 · Open decisions

The six open decisions of the plan are closed here, with a provisional default used until decided.

| Decision | Provisional default | What changes |
| --- | --- | --- |
| Corpus languages | Italian and English | Synthetic data prompts, BM25 stemmer, baseline choice |
| Downstream generator: where it runs, and models > 2B to rewrite questions | On another machine; rewriting not allowed | VRAM available for index; mitigations for "0.8B too weak" risk |
| Answer granularity | Layout block | Span expansion, evaluation unit |
| Corpus updates | Append-only, with logical deletions | Shard format; S18 |
| Cloud budget | 3090 only | Where M3, M5, and M6 trainings run |
| Gate thresholds and tie margins | Those in [05](../05-reference-numbers.md#4-gate-requirements-and-thresholds) | All gates |

- **Acceptance**: each decision is written in the doc ("Open decisions" section, with checkboxes ticked) and in [05-reference-numbers.md](../05-reference-numbers.md), if it touches a number.

---

## Exit from M0

M0 has no formal gate, but M1 does not start without:

- [ ] V1–V13 report closed, or with alternatives written.
- [ ] Truncated backbone matches full model (M0-S1-T2).
- [ ] 280 valid questions; document split verified.
- [ ] Baseline table with bootstrap intervals.
- [ ] Hidden-state norms report.
- [ ] Margins, G5 thresholds, and six decisions closed.
