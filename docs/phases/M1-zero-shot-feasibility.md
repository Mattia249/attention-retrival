# M1 · Zero-Shot Feasibility (S4–S5)

**Goal**: answer two questions before building the index.

1. **Does Qwen3.5-0.8B's in-context attention beat the baselines?** It is the project ceiling.
2. **How much is lost if the question is encoded alone?** It is the main risk of the plan.

**Outputs**:
- selected QRHeads;
- tested teacher tools;
- measured in-context ceiling and query-alone gap;
- a preliminary choice of L and key before or after RoPE;
- **Gate G1**.

**Depends on**: S1 (backbone, V2, V3), S3 (real set, baselines). **Unlocks**: M2.

---

## S4 · Teacher Tools

### M1-S4-T1 · Query-row attention

- Implement `cr.model.attention.query_rows_attention` as in [01-architecture-and-repository.md](../01-architecture-and-repository.md#crmodelattention-m1).
- **How it works**:
  - Hooks on the 6 full-attention layers (only those ≤ requested layer).
  - For the last n_q positions capture q after norms and RoPE; for all positions capture k.
  - GQA map: Q head h uses KV head h // 4 (8 Q and 2 KV, to be confirmed in V3).
  - Compute softmax(q kᵀ / √d) with causal mask only for those rows, in 32K-position blocks, in fp32.
- The main forward stays in FlashAttention: hooks read, they do not alter attention.
- **Acceptance**:
  - V3 test passes: recomputed probabilities, multiplied by v, match the module's eager output.
  - A 128K-token context with 30 query tokens runs on the 3090; time and peak memory are recorded.

### M1-S4-T2 · ICR calibration with prefix cache

- `Backbone.encode_prefix` / `encode_continuation`: the document is encoded once, then two continuations are run, the real question and the neutral query `"N/A"`, with the same template.
- `cr.teacher.icr.icr_calibrate`: max(0, question attention − neutral attention), renormalized over document tokens. Also returns diagnostics (calibrated mass, applied mix).
- **Acceptance**:
  - Cached continuation matches the full-sequence forward, within bf16 tolerance.
  - The cost of the second query is under 10% of the document cost.

### M1-S4-T3 · QRHead selection (T0)

- Examples: 100–200 annotated domain questions (real dev or manually verified synthetic dev) plus LongMemEval for robustness.
- `score_heads`: for each (layer, head) of the 48 across the 6 full-attention layers, calibrated mass from question tokens to the answer span, averaged over examples.
- `select_heads(k=16)`, k provisional.
- **Acceptance**:
  - Ranking of the 48 heads saved in `runs/.../qrheads.parquet`.
  - Stability: split examples into two halves and measure top-16 overlap (Jaccard), which must be reported. If below 0.5 (provisional), more examples are needed.
  - Record which layers QRHeads fall into: this decides how far stage 2 must reach (cost in [05 §2](../05-reference-numbers.md#2-single-hop-latency-p95-budget)).

### M1-S4-T4 · In-context QRRetriever

- `cr.eval.baselines.qrretriever`: full document and question in the same context. Per-token score = calibrated mass summed over QRHeads and question tokens.
- Smoothing, peaks, and windows as in stage 1 (reuses `pick_windows` in single-document mode).
- **Acceptance**: runs on all real-set documents within 262K tokens; for longer documents uses overlapping windows like ingestion.

---

## S5 · Ceiling, Gap, and G1

### M1-S5-T1 · Experiment G1: localization in the right document

- **Task**: for each question, given the document containing the answer, the system must localize the span within a 2K-token budget.
- **Systems**:
  - QRRetriever in-context;
  - late chunking restricted to that document;
  - chunk RAG restricted to that document, with reranker;
  - BM25 on the document's blocks.
- **Acceptance**: table with recall at 1K, 2K, and 4K tokens by question type and paired bootstrap of QRRetriever against each baseline. Verdict given via `decide()` and M0's margin.

### M1-S5-T2 · Query-alone gap

- Encode the question alone (`"Query: {q}"` template) in layers 1..L and take the QRHeads' q.
- Document token k comes from the document-alone forward, as will happen in the index.
- Score = Σ over QRHeads and question tokens of softmax or ReLU(q·k). Compare both variants, without training.
- **Ablation**:
  - keys taken before RoPE vs after RoPE (with the question encoded alone, relative positions lose meaning);
  - L ∈ {8, 12, 16}, using the QRHeads present in each layer (or the best heads of that layer, if none).
- **Acceptance**:
  - Gap = 1 − recall(query alone) / recall(in-context) at 2K tokens, per variant. Must be reported by question type.
  - A gap over 40% is the plan's risk signal: it does not stop the project, but makes T1 and T2 in M3 top priority and raises the probability of T5.

### M1-S5-T3 · Preliminary choice of L and position

- Choose L and the pre- or post-RoPE variant with the lowest gap, at equal cost. On a tie, the lower layer wins because it costs less at query time and ingestion.
- **Acceptance**: values written in `configs/backbone.yaml` and `configs/indexer.yaml` with comment "preliminary M1"; L remains an ablation in M3.

### M1-S5-T4 · Decision G1

- Document `runs/gates/G1.md` with T1 and T2 results, M0 norms, decision, and actions.

| Gate | End of | Metric and threshold | If it fails |
| --- | --- | --- | --- |
| G1 | M1 | QRRetriever in-context ≥ chunk RAG and late chunking at 2K tokens, on localization within the right document. Hidden-state norms at layers 8–16 are already measured in M0 | In-context below baselines: Qwen3.5-2B or rethink approach. Late chunking within margin of in-context ceiling: downscope project |

Possible outcomes:

- **Pass**: proceed to M2 with L and the chosen QRHeads.
- **In-context below baselines**: sprint S5b, repeating T3, T1, and T2 with Qwen3.5-2B. If still below, stop and rethink the approach.
- **Late chunking within margin of ceiling**: even a perfect system would not beat it significantly. Downscope: late chunking becomes the main system, and per-token granularity is evaluated only for tables and multi-hop.
