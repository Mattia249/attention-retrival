# Implementation Guide: Chunkless Retrieval over Attention

This guide turns the plan into executable work: what to build, in what order, with which interfaces, and how to verify that a piece is complete. It is divided into 7 phases (M0–M6) and 18 sprints.

- **Source of truth for decisions**: the shared doc, [Plan: chunk-free retrieval over a small model's attention](https://claude.ai/artifact/GVt3TTsxDrxHCD8CfftahR). The folder contains its export at revision 47: `../Piano retrieval chunk-free sull'attenzione di un modello piccolo.md`.
- **Source of truth for numbers** (budgets, gate thresholds, default parameters): the plan and [05-reference-numbers.md](05-reference-numbers.md). The phase files link there and do not repeat those values; when the plan changes, only that file is updated. Exceptions are per-task acceptance tolerances, which live in the task and are marked "provisional".

## How to Read This Guide

| File | Contents | When needed |
| --- | --- | --- |
| [01-architecture-and-repository.md](01-architecture-and-repository.md) | Repository structure, modules, function signatures, configuration | Before writing code; whenever creating a module |
| [02-data-formats.md](02-data-formats.md) | On-disk index, manifest, evaluation sets, teacher labels, synthetic data | Before M0 (evaluation sets) and M2 (index) |
| [03-roadmap-and-sprints.md](03-roadmap-and-sprints.md) | Sprint sequence, dependencies, critical path, gates | Planning and end-of-sprint review |
| [04-evaluation-protocol.md](04-evaluation-protocol.md) | Metrics, budget rules, paired bootstrap, margins, nested corpora | Every system comparison and every gate |
| [05-reference-numbers.md](05-reference-numbers.md) | Default parameters, latency budgets, storage, gate thresholds | Whenever a number is needed |
| [06-experiments-and-results.md](06-experiments-and-results.md) | Experiment log (data, training, diagnosis, prior, baselines, timings) with rationale and measured numbers | Before deciding the next experiment; when citing a result |
| [07-glossary.md](07-glossary.md) | Glossary of acronyms and terms (RRF, NMS48, E1–E4, recall@2K, gates G1–G6…) | Whenever an acronym is unclear |
| [08-dataset-v2.md](08-dataset-v2.md) | Dataset v2 specification: document bases, nameless questions, multi-hop, benchmark rules | Before generating or using questions |
| [15-externals-80-percent-analysis.md](15-externals-80-percent-analysis.md) | Phase A chunk-free CPU retrieval (`S_Bayes`, BM25F, submodular 2K) on legal/scientific externals | Reference for Phase A design |
| [16-nonlegal-vs-rag-benchmark.md](16-nonlegal-vs-rag-benchmark.md) | Head-to-head Phase A CPU vs SOTA Hybrid Chunk RAG across 5 non-legal benchmarks | Cross-domain comparison |
| [17-phase-b-opt-in-reranker.md](17-phase-b-opt-in-reranker.md) | Opt-in distilled multilingual reranker (Phase B, LoRA + WiSE-FT + ONNX INT8) | Optional Stage-2 reranking |
| [18-hyper-cpu-and-benchmarks.md](18-hyper-cpu-and-benchmarks.md) | `cr.hyper` sub-second CPU engine, `HyperDecisionModel`, and full `@2K/@4K/@8K` benchmark reproduction guide | Reproducing latest CPU & enterprise benchmarks |
| [phases/M0-foundations.md](phases/M0-foundations.md) | S1–S3: environment, technical checks, evaluation set, baselines | — |
| [phases/M1-zero-shot-feasibility.md](phases/M1-zero-shot-feasibility.md) | S4–S5: teacher, QRHead, in-context ceiling, gate G1 | — |
| [phases/M2-index-prototype.md](phases/M2-index-prototype.md) | S6–S8: ingestion, index, stages 1, 1.5, and 2, gate G2 | — |
| [phases/M3-indexer-training.md](phases/M3-indexer-training.md) | S9–S11: data, training, ablations, gate G3 | — |
| [phases/M4-scale-and-compression.md](phases/M4-scale-and-compression.md) | S12–S13: fused kernel, 10M and 50M tokens, compression, gate G4 | — |
| [phases/M5-tables-and-images.md](phases/M5-tables-and-images.md) | S14–S15: visual tokens, T3 training, gate G5 | — |
| [phases/M6-multihop-and-stage2.md](phases/M6-multihop-and-stage2.md) | S16–S18: multi-hop, trained stage 2, API, gate G6 | — |

Recommended reading order for newcomers: this file, 03, 01, 02, then the current phase.

## Resources

- One RTX 3090 as the primary machine. The current inference target is GPU: CPU inference is a subsequent step ([03 §Current Scope](03-roadmap-and-sprints.md#current-scope-gpu-first-cpu-later)).
- RunPod (RTX 5090) only for the long training runs of M3, M5, and M6, if cloud budget is approved (open decision).

Sprints are ordered units of work, not time intervals. With multiple contributors, M5 can proceed in parallel with M4 after G3 (see [03-roadmap-and-sprints.md](03-roadmap-and-sprints.md)).

## Conventions

- **Language**: documentation, code identifiers, files, and configuration in English.
- **Acceptance criteria**: every task has a verifiable criterion—a passing command, a measured number, or a produced file. A task without a criterion is not ready for the sprint.
- **"To verify"**: marks library and model details not yet checked against real code (Hugging Face class names, internal attributes, kernel limits). Each has a verification task in S1 ([M0](phases/M0-foundations.md#technical-checks-v1v13)). Until the check is closed, treat the value as a hypothesis.
- **Provisional**: marks a default value chosen so work can proceed before an open decision is resolved. Open decisions close by the end of M0 (task M0-S3-T6).
- **Experiments**: each run writes a record under `runs/<date>-<name>/` with config, commit hash, index version, metrics, and latencies (format in [02-data-formats.md](02-data-formats.md#experiment-registry)). A result without a record does not count toward a gate.
- **Gates**: passed only with the protocol in [04-evaluation-protocol.md](04-evaluation-protocol.md). G1 and G3 are go/no-go checkpoints: if they fail, subsequent phases are replanned.

## Glossary

| Term | Meaning |
| --- | --- |
| Backbone | Frozen Qwen3.5-0.8B, used up to layer L |
| Layer L | Full-attention layer from which hidden states are taken (8, 12, or 16) |
| Indexer | The trainable retrieval head: query, key, and weight projections |
| Key | 128-dimensional vector stored for every token in the corpus |
| Query vector | One of the H_I vectors produced by each question token |
| Stage 1 | Scoring over all corpus tokens, producing candidate windows |
| Stage 1.5 | Variant: MaxSim with fp16 keys on 1,000 windows, keeping 48 |
| Stage 2 | Final ranking using QRHead attention over candidates |
| Window | ~96 tokens around a stage 1 peak |
| Layout block | Paragraph, table row, caption, or figure, with page and bbox |
| QRHead | Attention heads that point to the answer span; used as teacher |
| ICR | Calibration: question attention minus neutral-query attention |
| Recall at budget | Fraction of reference tokens covered within B returned tokens |
| Nested corpora | 1M ⊂ 10M ⊂ 50M tokens, containing the same answer documents at every scale |
