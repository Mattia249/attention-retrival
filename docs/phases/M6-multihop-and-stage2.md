# M6 · Multi-Hop and Trained Stage 2 (S16–S18)

**Goal**: questions requiring multiple spans, a linear-cost trained stage 2, and consolidation into a usable service (incremental ingestion and API).

**Outputs**: end-to-end multi-hop within budgets of [05 §3](../05-reference-numbers.md#3-multi-hop-latency-beam-2-3-hops-p95-budget), BlockRank-style stage 2 compared against zero-shot, API, incremental ingestion, and **Gate G6**.

**Depends on**: G4 (kernel with `only_new` and `cached`), M3 (indexer). Planned in less detail: reviewed at the start of S16.

---

## S16 · Multi-Hop

### M6-S16-T1 · Re-encoding with prefix cache

- The question is encoded once with `encode_prefix` using `query.template`. For each beam chain, the best spans from the previous hop are encoded as a continuation (`encode_continuation`), so they remain contextualized on the question.
- Between the question and the spans there must be no token that changes from hop to hop: the question must remain a **strict prefix**.
- **Acceptance (key test)**: question vectors computed at hop 2 match those at hop 1 (`allclose` in bf16). If the test fails, score caching is invalid.

### M6-S16-T2 · Vector selection and score caching

- Keep the `multihop.new_vectors_per_chain` span tokens with highest Σ_j w.
- The question's contribution to scores is read from hop 1's cache, one fp16 vector per token ([05 §5](../05-reference-numbers.md#5-storage-per-token)). Stage 1 evaluates only the new vectors (`score_all(..., cached=..., only_new=True)`).
- A weight α learned in T4 balances the cached part and the new part.
- Chains of the same hop are evaluated in a single pass over keys.
- **Acceptance**: cached scores identical to recomputed-from-scratch scores (up to α); per-hop latency compared against [05 §3](../05-reference-numbers.md#3-multi-hop-latency-beam-2-3-hops-p95-budget).

### M6-S16-T3 · Hop loop

- `cr.search.multihop`:
  - **Beam and hops**: `multihop.beam` chains, at most `multihop.max_hops`.
  - **Stopping**: when the best new span falls below a threshold (tuned on dev) or repeats already-found spans.
  - **Span selection for next hop**: after stage 1, or after stage 1.5 if active. This is where first-hop error enters; the beam contains it.
  - **End**: merge candidates across all hops and chains capped at `multihop.stage2_cap`, then final stage 2.
- **Acceptance**: `Retriever.search_multihop` runs end-to-end; hop tracing in the record (chosen spans, scores, stop reason).

### M6-S16-T4 · T4 training

- Questions composed from HotpotQA, 2WikiMultihopQA, and MuSiQue train sets and two-hop synthetic questions.
- The scheme is identical to query time: cached question score plus new span vectors under the cap, with learned α; the positive is the second-hop span.
- **Acceptance**:
  - All-hop recall at 4K tokens on HotpotQA, 2WikiMQA, MuSiQue, and the 80 multi-hop questions of the real set.
  - Comparison against the iterative baseline (same loop with chunk RAG).

---

## S17 · Trained Stage 2

### M6-S17-T1 · BlockRank-style mask

- Each window sees only itself; the question sees all windows. Cost scales linearly with the number of windows, and candidate order no longer matters.
- To decide: positions reset from zero per window, or shared positions (test both).
- **Acceptance**: mask test shows that a window's output does not change if other windows change.

### M6-S17-T2 · Training

- Trainable parameters: a lightweight LoRA on layers up to the deepest QRHead, or just a re-weighting of QRHeads (from cheapest to costliest variant).
- Targets: reference span (InfoNCE over windows) and causal in-context teacher distribution (KL).
- **Acceptance**: comparison with zero-shot stage 2 on the same candidate set (paired bootstrap) and latency with 128 and 48 windows.

### M6-S17-T3 · Choice

- Adopt trained stage 2 if it beats zero-shot or ties at lower cost. Update `stage2.mask` in config.
- **Acceptance**: decision written in the doc with numbers.

---

## S18 · Consolidation and G6

### M6-S18-T1 · Incremental ingestion

- **Additions**: new shards with existing per-channel scales of `index_version`. Monitor the share of values saturated at ±127; above a threshold, schedule a new version.
- **Deletions**: logical (`docs.parquet.deleted`), with keys zeroed in the query-time mask. When deleted share exceeds a threshold, compact.
- **Updates**: deletion plus addition, if M0's decision allows them.
- **Acceptance**: adding and deleting 10 documents without re-indexing the rest; results identical to an index rebuilt from scratch, up to the touched documents.

### M6-S18-T2 · API

- A service (e.g., FastAPI) with endpoints:
  - `POST /ingest` (PDF → doc_id);
  - `DELETE /docs/{doc_id}`;
  - `POST /search` (`question`, `budget_tokens`);
  - `POST /search_multihop`;
  - `GET /health` (index version, VRAM, PCIe link).
- Results follow the `Result` dataclass (text, pages, bbox, score).
- **Acceptance**: integration tests on endpoints; API latency within 5% of that measured with the benchmark script.

### M6-S18-T3 · Documentation and delivery

- Update the files of this guide with final interfaces, write a usage README (installation, ingestion, search), and export the updated plan doc into the folder.
- **Acceptance**: a new person installs, indexes 10 PDFs, and runs a search following only the README.

### M6-S18-T4 · Decision G6

| Gate | End of | Metric and threshold | If it fails |
| --- | --- | --- | --- |
| G6 | M6 | All-hop recall ≥ iterative baseline; ≤ 1 s at 10M and ≤ 1.5 s at 50M | Beam 1, max 2 hops, centroid filter |

- `runs/gates/G6.md` also contains the final summary: all requirements of [05 §4](../05-reference-numbers.md#4-gate-requirements-and-thresholds), with measured values alongside thresholds.
