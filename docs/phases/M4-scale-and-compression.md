# M4 · Scale and Compression (S12–S13)

**Goal**: scale the system from 1M to 10M and 50M tokens within latency budgets, with a fused kernel and the right compression for available VRAM.

**Outputs**: the fused stage 1 kernel, 10M and 50M token indices, compression ablations, end-to-end p95 latencies, and **Gate G4**.

**Depends on**: G3. This phase is planned in less detail: if G3 changes the architecture (LoRA, linear scoring, late chunking), tasks are rewritten at the start of S12.

---

## S12 · Fused Kernel and Large Indices

### M4-S12-T1 · Fused Triton kernel

- `cr.search.kernels.stage1_int8`. Each program takes a block of int8 keys [BLOCK_N, d_I] and all int8 query vectors [n_vec · H_I, d_I]:
  - dot product with int32 accumulation (`tl.dot`, verified in V7);
  - dequantization with `s_q`, ReLU, weights w, sum over heads and vectors;
  - write a single fp16 score per token.
- The intermediate matrix (vectors × N) never exists in global memory.
- Supports `only_new` and `cached` for multi-hop: adds a cached score and evaluates only new vectors.
- Tokens with bit 0 of `flags` receive 0.
- **Acceptance**:
  - Against M2's PyTorch reference, scores identical within 1e-3 relative.
  - Throughput in TOPS compared with V6.
  - Latency at 10M and 50M tokens with 30 and 64 query vectors.

### M4-S12-T2 · Int4 variant (optional)

- Only if G4 or VRAM require it, e.g., with the generator on the same GPU. Uses Ampere INT4 tensor cores via CUTLASS (to be verified with a microbenchmark before investing).
- **Acceptance**: scores vs int8 and lost recall measured. If the int4 kernel is not faster, int4 serves only as a storage format.

### M4-S12-T3 · Ingestion at 10M and 50M tokens

- Index the 10M and 50M token nested corpora, in ~10M-token shards.
- Measure total and per-page time, verify that ingestion resumes from an interrupted shard, and check hashes.
- **Acceptance**: valid indices, with time compared to the re-indexing estimate in [05 §6](../05-reference-numbers.md#6-ingestion-150-pages-100k-text-tokens-l--12). Int8 keys at 50M tokens fit in VRAM alongside the backbone.

### M4-S12-T4 · Top-k and candidates at large scale

- Pick peaks directly on GPU: `torch.topk` on a multiple of `n_windows`, then non-maximum suppression on a small set; smoothing is vectorized respecting `doc_bounds`.
- **Acceptance**: the "Candidates and BM25 fusion" row of [05 §2](../05-reference-numbers.md#2-single-hop-latency-p95-budget) is met at 10M and 50M tokens.

---

## S13 · Compression, End-to-End p95, G4

### M4-S13-T1 · Compression ablations

- Compare int8, int4, PQ 32 × 8-bit, and centroid with 1-bit residual, measuring recall at 2K tokens and of candidates, bytes per token, and latency.
- PQ and 1-bit are awkward to evaluate on GPU with multi-head ReLU: lookup tables for hundreds of query vectors do not fit in cache. Evaluate them as storage formats, with higher-precision rescoring on candidates, or for indices beyond ~100M tokens.
- **Acceptance**: table with the "≤ 2 points lost vs fp16" criterion for each scheme.

### M4-S13-T2 · End-to-end latency

- `bench/latency.py` at 10M and 50M tokens, in both variants (128 windows directly to stage 2, and stage 1.5 with 48), with per-stage p50 and p95.
- Repeat with the downstream generator loaded on the same GPU, if M0's decision requires it.
- **Acceptance**: table compared against [05 §2](../05-reference-numbers.md#2-single-hop-latency-p95-budget). Differences over 30% are explained in the record.

### M4-S13-T3 · Centroid filter (only if needed)

- Enabled only if budgets are missed or the index exceeds VRAM. Keys are grouped into clusters; centroids are evaluated first, then only tokens of top clusters (PLAID or MoBA style).
- **Acceptance**: lost recall and gained latency.

### M4-S13-T4 · Decision G4

| Gate | End of | Metric and threshold | If it fails |
| --- | --- | --- | --- |
| G4 | M4 | Stage 1 ≤ 200 ms at 10M and ≤ 400 ms at 50M; end-to-end ≤ 600 ms at 10M and ≤ 800 ms at 50M; compression ≤ 2 points lost | Stage 1.5, fewer heads, int4 index, centroid filter |

- `runs/gates/G4.md` also reports the scaling curve extended to 50M tokens: if it drops between 10M and 50M, it is a calibration issue to flag (return to G3 mitigations), even if G4 passes on latency.
