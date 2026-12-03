# M2 · Index Prototype (S6–S8)

**Goal**: the complete pipeline, from ingestion to answer, on a 1M-token corpus, with a provisional index made from QRHead keys. Everything M3 will change — namely the indexer — must be replaceable without touching the rest.

**Outputs**:
- end-to-end ingestion;
- stable index format;
- reference stage 1, candidates, BM25, and fusion;
- zero-shot stage 2 and spans;
- measured stage 1.5 variant;
- **Gate G2**.

**Depends on**: G1 (QRHeads, L, key position). **Unlocks**: M3.

---

## S6 · Ingestion and Index Format

### M2-S6-T1 · Sequence construction

- `cr.ingest.sequence`: document title and table of contents at the front, then reading-order text with page markers (`[[page N]]`, with `[[pagina N]]` legacy fallback).
- Tokenization with `return_offsets_mapping`: each token receives the block containing its start character (`token_block`).
- Flags: bit 1 on page markers, bit 3 on front title and TOC, bit 0 on tokens excluded per `index.exclude` (default decided by M0 norms report).
- `cr.ingest.windows`: documents beyond `max_tokens_per_pass` split into ~200K-token windows, with 4K overlap and repeated title. Overlap tokens carry bit 5 and only one copy is kept in results.
- **Acceptance**:
  - Correspondence test: for every block, the tokens in its span reconstruct its text (up to whitespace).
  - Window test: no document token is missing, and duplicates have bit 5.

### M2-S6-T2 · Provisional indexer

- `cr.indexer.provisional`: key = k of the KV head of the best QRHead in layer L, before or after RoPE per M1 (256 dims); query = q of the QRHeads in that layer sharing that KV head.
- Same interface as `IndexerHead` (`keys`, `queries`, `score`), so M3 replaces it without touching anything else. The index format accepts variable d_I.
- **Acceptance**: provisional indexer `score` on the index matches the zero-shot "query alone" score of M1-S5-T2 on the same documents.

### M2-S6-T3 · Index writing and reading

- `cr.index.quant` (per-channel scales, int8, `fold_query`), `IndexWriter`, `IndexReader`, and manifest, as in [02-data-formats.md](../02-data-formats.md#on-disk-index).
- Per-channel scales are estimated on a 2M-token sample before writing shards, then remain fixed for that `index_version`.
- **Acceptance**:
  - Round-trip: written and reread int8 keys, dequantized, have mean relative error below 1% (provisional) vs fp16.
  - Score with folded queries (`fold_query`) matches fp16 score up to quantization error.
  - Hashes in the manifest are verified on read.
  - An index with a different indexer hash is rejected.

### M2-S6-T4 · 1M-token corpus ingestion

- `scripts/ingest.py --corpus data/corpora/1M.txt --index index/<version>`.
- For the dev corpus, hidden states at layers 8, 12, and 16 are also saved (format in [02](../02-data-formats.md#on-disk-index); ~6 GB at 1M tokens, from [05 §5](../05-reference-numbers.md#5-storage-per-token)). In M3 they allow reprojecting every checkpoint without rerunning the forward, and turn the L ablation into a reprojection instead of re-ingestion.
- **Acceptance**: valid index; per-document time recorded; a 150-page text-only PDF indexed within the "text-only" budget of [05 §6](../05-reference-numbers.md#6-ingestion-150-pages-100k-text-tokens-l--12).

---

## S7 · Stage 1, Candidates, BM25, Fusion

### M2-S7-T1 · Reference stage 1

- `cr.search.query.encode_query`: `"Query: {q}"` template, capped at `query.max_vectors`.
- `cr.search.stage1.score_all` in PyTorch:
  - int8 keys read in chunks (e.g., 1M tokens per chunk);
  - `torch._int_mm` for dot products, within limits measured in V6;
  - dequantization with `s_q`, ReLU, weights w, sum over query vectors;
  - tokens with bit 0 receive score 0.
- This is the reference version: the fused kernel arrives in M4.
- **Acceptance**:
  - Against `IndexerHead.score` in fp32 on 100K random tokens, score relative error stays under 2% (provisional) and top-1,000 token order matches by at least 95%.
  - Latency at 1M tokens measured.

### M2-S7-T2 · Candidates

- `pick_windows`:
  - box smoothing of width `stage1.smoothing_width`, computed with per-document cumulative sums, never crossing `doc_bounds`;
  - peaks with non-maximum suppression at half-window distance;
  - windows of `stage1.window_tokens` centered on peak, clipped at document boundaries;
  - deduplication.
- **Acceptance**:
  - Test: smoothing matches NumPy convolution document by document.
  - No window crosses two documents.
  - Returned windows are exactly `n_windows`, or all available.

### M2-S7-T3 · BM25 on blocks

- `cr.search.lexical`: `bm25s` index on layout blocks, with document title as an extra field and language stemmer.
- Blocks longer than a window become windows cut at ~96 tokens.
- **Acceptance**: index built during ingestion; for every synthetic dev question, search stays within the "Candidates and fusion" row budget of [05 §2](../05-reference-numbers.md#2-single-hop-latency-p95-budget).

### M2-S7-T4 · Fusion

- `rrf(stage1, bm25, k=60, cap=128)`: sum 1/(60 + rank) at block level, since windows map to the blocks they contain. Blocks found only by BM25 enter as windows and the 128 cap applies after fusion.
- **Acceptance**: test on synthetic lists with known ranks; result has at most 128 windows, no duplicates.

### M2-S7-T5 · Candidate measurement

- Recall of the 128 windows (~12K tokens) on the real set and synthetic dev, compared with chunk RAG at the same token budget.
- **Acceptance**: record in `runs/` with recall by question type, with and without BM25, and stage 1 latency at 1M tokens (G2 threshold).

---

## S8 · Stage 2, Spans, Stage 1.5, G2

### M2-S8-T1 · Zero-shot stage 2

- `cr.search.stage2.rerank`:
  - **Context**: windows in a single context, each preceded by its document title, in `best_near_question` order (best near the question).
  - **Prefix**: windows pass once through the model, up to the deepest QRHead layer. Then two continuations, the question and the neutral `"N/A"` query (ICR).
  - **Window score**: calibrated QRHead attention mass from question tokens to window tokens.
  - **Mask**: causal (`stage2.mask = causal`). BlockRank-style mask arrives only in M6.
- **Acceptance**:
  - Recall at 2K tokens after stage 2, vs candidates alone.
  - Latency with 128 windows compared with [05 §2](../05-reference-numbers.md#2-single-hop-latency-p95-budget).
  - Ordering effect measured: best near question vs random order.

### M2-S8-T2 · Spans and results

- `cr.search.spans.to_results`:
  - winning windows expand to layout block boundaries (granularity decided in M0);
  - overlaps are merged;
  - text, pages, and bbox come from `IndexReader`;
  - output respects `budget_tokens`, per rules in [04](../04-evaluation-protocol.md#primary-metric-recall-at-token-budget).
- **Acceptance**: on the real set, no result crosses two documents; sum of returned tokens does not exceed budget.

### M2-S8-T3 · Stage 1.5 variant

- `cr.search.stage15.maxsim`:
  - stage 1 returns 1,000 windows;
  - their fp16 keys are read from RAM in pinned memory (`IndexReader.keys_fp16`);
  - for each query vector take max of w · ReLU(q·k) in the window, then sum;
  - keep the top 48.
- **Acceptance**:
  - Recall of the 48 windows vs direct 128 (gate: at most 1 point lost).
  - Transfer and compute latency, noting PCIe link (V8).
  - End-to-end latency of both variants.

### M2-S8-T4 · Retriever v0 and CLI

- `cr.search.retriever.Retriever.search` wires the steps; `scripts/search.py "question" --index ... --budget 2048` prints results with page and bbox.
- **Acceptance**: CLI responds on the 1M-token corpus; `cr.eval.runner` evaluates Retriever like any baseline.

### M2-S8-T5 · Decision G2

- Document `runs/gates/G2.md`.

| Gate | End of | Metric and threshold | If it fails |
| --- | --- | --- | --- |
| G2 | M2 | Ingestion ≤ 120 s for 150 pages; query ≤ 50 ms at 1M tokens; zero-shot stage 2 measured. Stage 1.5: at most 1 point lost vs direct 128 windows | More selective rendering, fewer query heads. Stage 1.5 below threshold: stay on 128 windows |

Notes:

- The 120 s limit for 150 pages with images is truly verified in M5. Here text-only is measured, with a 60 s budget, and visual token cost is estimated from V13.
- If stage 1.5 passes its gate, `stage15.enabled` becomes `true` for M3 onward. The variant without stage 1.5 is still evaluated at gates as a reference.
