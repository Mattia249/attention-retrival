# Roadmap: Phases, Sprints, and Gates

There are 7 phases and 18 sprints, treated as ordered units of work rather than calendar intervals. **G1 and G3 are go/no-go checkpoints**: if either fails, subsequent phases are replanned. For this reason M4–M6 are described in less detail than M0–M3.

## Current Scope: GPU First, CPU Later

*Decision of 2026-11-26.*

- **Now**: optimize for the best possible result **on GPU** (RTX 3090): recall, training quality, BM25 fusion, document routing. The latency budgets in [05 §2](05-reference-numbers.md#2-latency-single-hop-p95-budgets) and protocol in [04](04-evaluation-protocol.md#latency) apply to GPU.
- **Later**: **CPU** inference is a follow-up step and does not block any gate. It resumes after the best GPU result or after G4 (user decides).
- **What CPU will entail** (exploratory measurements in `runs/2026-11-26-latenza-query/REPORT.md`, not gate numbers): fp32 backbone (bf16 is ~7× slower on CPU), vectorized peak selection (current loop is ~40% of head time), int8 keys, and document routing, which matters much more on CPU than on GPU. Measured order of magnitude: ~0.35 s per query with average top-5 documents and ~4.7 s without routing on the 5.4M-token dev corpus.
- The source of truth for decisions remains the shared plan: this choice must also be recorded there.

## Sprint Sequence

| Sprint | Phase | Sprint Goal | Deliverable |
| --- | --- | --- | --- |
| S1 | M0 | Environment, technical checks V1–V13, PDF and layout extraction | Truncated backbone at L running; verification report |
| S2 | M0 | Evaluation set: schema, annotation, document splits, metrics | `real.jsonl` (first half), `cr.eval.metrics` tested |
| S3 | M0 | Baselines, full set, margins, and open decisions | Baseline table; open decisions closed |
| S4 | M1 | Teacher tools: query-row attention, ICR, QRHead selection | QRHead list; numeric test passing |
| S5 | M1 | In-context ceiling vs late chunking; query-only gap; preliminary choice of L | **G1** |
| S6 | M2 | End-to-end ingestion and index format | 1M-token provisional index |
| S7 | M2 | Reference stage 1, candidates, BM25, fusion | Candidate recall at 1M tokens |
| S8 | M2 | Zero-shot stage 2, spans, stage 1.5 variant | **G2** |
| S9 | M3 | Data: synthetic, filtering, public, teacher labels | Labels for ~100K examples |
| S10 | M3 | IndexerHead, losses, training loop, first model | First trained and evaluated indexer |
| S11 | M3 | Ablations, hard negatives, scaling curve | **G3** |
| S12 | M4 | Fused kernel, quantization, 10M- and 50M-token indexes | Measured latencies at 10M and 50M |
| S13 | M4 | Compression ablations, end-to-end p95 | **G4** |
| S14 | M5 | Page selection and rendering, visual tokens in index | Index with visual tokens |
| S15 | M5 | T3 training, evaluation on figures and tables | **G5** |
| S16 | M6 | Multi-hop: re-encoding, cache, beam, T4 training | End-to-end multi-hop |
| S17 | M6 | BlockRank-style trained stage 2 | Zero-shot vs trained comparison |
| S18 | M6 | Incremental ingestion, API, consolidation | **G6**; internal release |

## Dependencies

```text
S1 ──> S2 ──> S3 ──────────────┐
 │             (baselines)      v
 └──> S4 ──> S5 ─────────────> G1 ──> S6 ──> S7 ──> S8 ──> G2 ──> S9 ──> S10 ──> S11 ──> G3
      (teacher)                                                                           │
                                         ┌────────────────────────────────────────────────┤
                                         v                                                v
                                S12 ──> S13 ──> G4 ──> S16 ──> S17 ──> S18 ──> G6     S14 ──> S15 ──> G5
                                (scale)                (multi-hop)                    (multimodal)
```

- **Critical path**: S1 → S2 → S3 → S5 (G1) → S6 → S7 → S8 (G2) → S9 → S10 → S11 (G3) → S12 → S13 (G4) → S16 → S17 → S18 (G6).
- S4 depends only on S1 and can start in parallel at the end of S2 if the evaluation set is progressing well.
- M5 (S14–S15) depends on G3 and the index format, not M4. With one person it runs after M6 or between S13 and S16; with two people, in parallel with M4.
- The evaluation set (S2–S3) is the human bottleneck: 280 manually annotated questions. If it slows down, S3 is extended rather than starting M1 without a set.

## Gates

Wording follows the plan doc; numeric thresholds are in [05-reference-numbers.md §4](05-reference-numbers.md#4-requirements-and-gate-thresholds). Evaluated under [04-evaluation-protocol.md](04-evaluation-protocol.md).

| Gate | End of | Metric and Threshold | If It Fails |
| --- | --- | --- | --- |
| G1 | M1 | In-context QRRetriever ≥ chunk RAG and late chunking at 2K tokens, on localization inside the right document. Hidden-state norms at layers 8–16 are already measured in M0 | In-context below baselines: Qwen3.5-2B or rethink approach. Late chunking within margin of in-context ceiling: downsize project |
| G2 | M2 | Ingestion ≤ 120 s per 150 pages; query ≤ 50 ms at 1M tokens; zero-shot stage 2 measured. Stage 1.5: at most 1 point lost vs direct 128 windows | More selective rendering, fewer query heads. Stage 1.5 below threshold: stay on 128 windows |
| G3 | M3 | Recall at 2K tokens ≥ chunk RAG and late chunking, and ≥ 80% of in-context; flat recall curve from 1M to 10M tokens | LoRA on layers 1..L (T5). Late chunking tied: adopt it |
| G4 | M4 | Stage 1 ≤ 200 ms at 10M and ≤ 400 ms at 50M; end-to-end ≤ 600 ms at 10M and ≤ 800 ms at 50M; compression ≤ 2 points lost | Stage 1.5, fewer heads, int4 index, centroid filter |
| G5 | M5 | Recall at fixed budget on figures and tables ≥ M0 threshold, on real set and synthetic dev set | More T3 data, higher-resolution rendering |
| G6 | M6 | All-hops recall ≥ iterative baseline; ≤ 1 s at 10M and ≤ 1.5 s at 50M | Beam 1, max 2 hops, centroid filter |

### What Happens If a Gate Fails

- **G1 fails because in-context is below baselines**: an extra sprint (S5b) to test Qwen3.5-2B with the same tools. If 2B is also below, the project stops or changes approach.
- **G1 shows late chunking within margin of the ceiling**: the project is downsized. Late chunking is kept as the main system and per-token granularity is evaluated only for tables and multi-hop.
- **G3 fails on quality**: S11b with LoRA on layers 1..L (T5), then re-evaluate G3. If it still fails, explicit decision before M4.
- **G3 fails on the scaling curve**: more weight on T2, hard negatives, per-document bias; do not move to M4 until the curve is flat.
- **G2, G4, G5, G6**: usually fail on latency or coverage; the mitigations in the table are applied in the next sprint without stopping the path.

## Sprint Rituals

- **Planning (sprint start)**: pick tasks from the phase file; every task has an acceptance criterion.
- **Review (sprint end)**: for each task, mark criterion met or not, with a link to the record in `runs/`. New numbers are compared against [05-reference-numbers.md](05-reference-numbers.md); a large difference is noted in the doc.
- **Risk review**: re-read the plan's risk table and update observed signals.
- **Gate**: a short document in `runs/gates/G<n>.md` with metrics, bootstrap intervals, decision, and decision maker.

## Definition of Done (Applies to Every Task)

1. Code is in the repository, with passing tests (`pytest -q`).
2. The task acceptance criterion is met and documented in a `runs/` record (for measurable tasks).
3. Interfaces match [01-architecture-and-repository.md](01-architecture-and-repository.md); if changed, that file is updated in the same commit.
4. Budgets, gate thresholds, and default parameters live only in [05-reference-numbers.md](05-reference-numbers.md). Per-task acceptance tolerances (e.g., allowed relative error) live in the task, marked "provisional".
