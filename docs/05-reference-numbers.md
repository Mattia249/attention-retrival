# Reference Numbers

This is the only guide file that holds budgets, thresholds, and default parameters. It reflects the plan at revision 47. If the plan changes, update this file and nowhere else; phase files cite sections of this file.

Timings are back-of-the-envelope estimates. Stage 1 scoring with 30 query vectors is ~12 ms realistic at 10M tokens. The theoretical minimum is ~4 ms at ~284 dense INT8 TOPS (quoted from memory, to be verified in V6). p95 budgets double the realistic scoring time.

## 1. Default Parameters

These values are the defaults in `configs/` (see [01-architecture-and-repository.md](01-architecture-and-repository.md#configuration)). Those marked *ablation* are explored in M3.

| Config key | Default | Alternatives or notes |
| --- | --- | --- |
| `backbone.model` | Qwen3.5-0.8B | Fallback: Qwen3.5-2B |
| `backbone.layer` (L) | 12 | *ablation*: 8, 16; preliminary choice in M1 |
| `backbone.max_tokens_per_pass` | 262,144 | Beyond: ~200K windows with 4K overlap |
| `indexer.query_heads` (H_I) | 16 | *ablation*: 4, 8 |
| `indexer.dim` (d_I) | 128 | *ablation*: 64 |
| `indexer.key_norm` | `rmsnorm` | *ablation*: `rmsnorm+l2` |
| `indexer.activation` | `relu` | *ablation*: `linear` |
| `indexer.key_mlp` | `false` | *ablation*: ~1M-parameter MLP |
| `indexer.position` | `nope` | *ablation*: post-RoPE keys (M1 only) |
| `index.quant` | `int8_per_channel` | `int4`, `pq32x8`, `centroid_1bit` |
| `index.exclude` | `bos, template, page_marker, empty_line` | *ablation*: + `norm_outlier` (above 99.9th percentile) |
| `query.max_vectors` | 64 query tokens | — |
| `query.template` | `"Query: {q}"` | Must stay identical between hop 1 and hop 2 (strict prefix) |
| `stage1.smoothing_width` | 15 tokens | *ablation* |
| `stage1.n_windows` | 128 | 1,000 if stage 1.5 is enabled |
| `stage1.window_tokens` | 96 | — |
| `fusion.rrf_k` | 60 | — |
| `stage15.enabled` | `false` | Enabled only if it passes its gate (G2) |
| `stage15.n_out` | 48 windows | — |
| `stage2.order` | best near question | — |
| `stage2.icr` | `true` | Neutral query `"N/A"` |
| `stage2.mask` | `causal` | `blockrank` only after training (M6) |
| `multihop.max_hops` | 3 | — |
| `multihop.beam` | 2 | 1 if budgets fail to hold at 50M |
| `multihop.new_vectors_per_chain` | 32 | — |
| `multihop.stage2_cap` | 128 windows after fusion | — |
| `teacher.topk` | 512 scores + residual mass | — |
| `teacher.length_mix` | 60% 8K, 25% 32K, 15% ≥ 128K | — |
| `teacher.calibrated_mass_min` | provisional: 0.2 of raw mass | Below threshold: 90/10 mixture with raw |
| `train.loss` | InfoNCE + λ · KL | λ to be tuned |

## 2. Latency, Single-Hop (p95 Budgets)

Budgets apply to **GPU** (RTX 3090); CPU inference is deferred ([03 §Current Scope](03-roadmap-and-sprints.md#current-scope-gpu-first-cpu-later)).

| Step | 10M | 50M | 10M w/ stage 1.5 | 50M w/ stage 1.5 |
| --- | --- | --- | --- | --- |
| Query encoding (layers 1..L) | 10 ms | 10 ms | 10 ms | 10 ms |
| Stage 1: int8 scoring over all keys | 25 ms | 120 ms | 25 ms | 120 ms |
| Candidates and BM25 fusion | 15 ms | 30 ms | 15 ms | 30 ms |
| Stage 1.5: MaxSim over 1,000 windows | — | — | 10 ms | 10 ms |
| Stage 2 | 300–400 ms (128 windows, ~12K tokens) | 300–400 ms | 120–160 ms (48 windows, ~4.6K tokens) | 120–160 ms |
| Spans and mapping | 5 ms | 5 ms | 5 ms | 5 ms |
| **Total** | **~360–460 ms** | **~470–570 ms** | **~190–230 ms** | **~300–340 ms** |

Stage 2 cost assumes the deepest QRHead is around layer 16; within layer 8 the cost roughly halves. Transferring fp16 keys for stage 1.5 (~25 MB) takes 1–15 ms depending on PCIe link: at x2 it exceeds 10 ms.

## 3. Latency, Multi-Hop (beam 2, 3 hops, p95 Budgets)

| Step | 10M | 50M |
| --- | --- | --- |
| Hop 1 (30 query vectors) | ~50 ms | ~160 ms |
| Hop 2: re-encode 2 chains (~1.4K tokens, cached prefix) | ~50 ms | ~50 ms |
| Hop 2: score 64 new vectors + candidates | ~75 ms | ~295 ms |
| Hop 3 (same as hop 2) | ~125 ms | ~345 ms |
| Final stage 2 (128 windows) | 300–400 ms | 300–400 ms |
| **Total** | **~0.6–0.7 s** | **~1.15–1.25 s** |

With stage 1.5, totals drop to ~0.5 s and 1 s.

## 4. Requirements and Gate Thresholds

| Requirement | Threshold | Gate |
| --- | --- | --- |
| Final quality | Recall at 2K tokens ≥ chunk RAG + reranker and ≥ late chunking | G3 |
| Stage 1 candidates | Recall of 128 windows (~12K tokens) ≥ 90% and ≥ chunk RAG at 12K tokens | — (monitored from M2, not a gate) |
| Stage 1.5 | At most 1 point below direct 128 windows | G2 |
| In-context ceiling | QRRetriever ≥ chunk RAG and late chunking at 2K tokens, localization in right doc | G1 |
| Student vs ceiling | ≥ 80% of in-context recall | G3 |
| Scaling curve | Flat recall from 1M to 10M tokens (nested corpora) | G3 |
| Query-only gap (risk signal) | Over 40% in M1 → activate mitigations | — (risk, measured in M1) |
| Single-hop latency | p95 ≤ 600 ms at 10M, ≤ 800 ms at 50M | G4 |
| Stage 1 latency | p95 ≤ 200 ms at 10M, ≤ 400 ms at 50M | G4 |
| Multi-hop latency | p95 ≤ 1 s at 10M, ≤ 1.5 s at 50M | G6 |
| Query in M2 | ≤ 50 ms at 1M tokens (stage 1) | G2 |
| Ingestion | ≤ 120 s per 150 pages with images, ≤ 60 s text-only | G2 |
| Compression | ≤ 2 recall points lost vs fp16 | G4 |
| Tables and figures | Recall at fixed budget ≥ threshold set in M0 (real set and synthetic dev) | G5 |
| Multi-hop | All-hops recall at 4K tokens ≥ iterative baseline | G6 |
| Query-time model size | ≤ 1B parameters | — |
| Tie margin | Provisional: ±3 points at 2K tokens; finalized at end of M0 | All |

## 5. Storage per Token

| Representation | Bytes per token | 10M tokens | 50M tokens |
| --- | --- | --- | --- |
| Full KV, 6 layers, fp16 | 12,288 | 123 GB | 614 GB |
| Hidden state at layer L, bf16 (dev, NVMe) | 2,048 | 20 GB | 100 GB |
| Key fp16 (RAM, stage 1.5) | 256 | 2.6 GB | 12.8 GB |
| Key int8 (VRAM, stage 1) | 128 | 1.3 GB | 6.4 GB |
| Key int4 (variant) | 64 | 640 MB | 3.2 GB |
| Key PQ 32 × 8 bit | 32 | 320 MB | 1.6 GB |
| Key centroid + 1-bit residual | 20 | 200 MB | 1.0 GB |
| Token ID + token → page, block, flag map | 12–20 | 120–200 MB | 0.6–1.0 GB |
| Question score cache (multi-hop, fp16) | 2 | 20 MB | 100 MB |

VRAM: backbone ~1.7 GB in bf16. A 4-bit 27B generator on the same card takes ~16 GB (estimate): at 50M tokens, int4 index or an off-card generator is needed.

## 6. Ingestion (150 pages, ~100K text tokens, L = 12)

| Phase | Estimated time |
| --- | --- |
| Text and layout extraction | 5–10 s |
| Rendering ~30 selected pages | 3–5 s |
| Forward pass up to L, text-only | 8–15 s |
| Visual tokens for ~30 pages (1,280–1,792 tokens/page) | +10–20 s |
| Indexer, compression, write | 2–5 s |
| **Total** | **30–55 s** |

Full re-indexing at 50M tokens, text-only: ~1–2 hours. With saved hidden states, re-projecting with a new indexer takes a few minutes.

## 7. Training and Evaluation

| Item | Value |
| --- | --- |
| Indexer parameters | ~2.3M (query 2.1M, key 0.13M, weights 0.02M) |
| Examples for QRHead search | 100–200 domain-annotated |
| Synthetic pairs | 50–200K |
| Teacher labels, 100K examples | ~20–35 h on 3090 (length mix) |
| Student | ~8 h per epoch on 3090; ~half on RTX 5090 |
| Real set | 280 questions: 120 factual, 80 multi-hop, 40 tables, 40 figures |
| 95% CI on a recall | ±15 points with 40 questions; ±9 with 120 |
| Document split | 80/10/10 train/dev/test |
| Recall budgets | 1K, 2K, 4K tokens; multi-hop at 4K; figures at 3 pages |

## 8. Dev Measurements (2026-11-26, Not Gate Numbers)

Recall with Head + document prior + block BM25 (RRF) over the full 5.44M-token dev corpus: **90.6% @2K, 96.5% @12K** (dev `p2r1`, 1,115 questions); hybrid RAG + reranker, strongest competitor: 80.4% and 95.7%. End-to-end GPU latency of our system at high process priority: **131 ms p50 / 180 ms p95** without routing, ~35 ms with top-5 routing. All experiments, rationale, and caveats (synthetic questions, dev-tuned parameters, untouched `test`) are in [06-experiments-and-results.md](06-experiments-and-results.md).
