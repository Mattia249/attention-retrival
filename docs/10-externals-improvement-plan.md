# 10 — Plan to Bring Quality on Externals Toward 80% (Advisor + Sol 6.2 Consultation, 2026-11-27)

User request: evaluate with the advisor and an external advisor (Sol 6.2 = `gpt-6.2-sol`, via agentflow) the best ways
to reach ~80% on external benchmarks, **generically** (no training on validation data, no benchmark-specific
fixes). Idea already suggested by user: increase index dimensions (here only **estimated**, not validated).

Process: independent round 1 (Sol on brief, advisor on transcript) → per-stage table (CPU, 15 summaries) → round 2 with
cross-critique (Sol receives corrected brief, my ideas, and advisor's position) → final reconciliation with advisor.
Sol cost: ~$0.20 (0.143 + 0.056). No generation, no training, no system changes.
Working files: `C:\Users\Matti\.claude\jobs\a87d43c5\tmp\{brief_miglioramento.md, sol_r1.txt, sol_r2.txt, r2_prompt.md}`.

## 1. Diagnosis: Fusion Weighs as Much as the Head (Already Known Result, Reconfirmed)

recall@2K (%) by stage, production config (`*_g1` = NMS48, 300 peaks): head+prior vs BM25+RRF+prior.

| benchmark (n) | ckpt | head+prior | RRF+prior | RRF − head |
|---|---|---:|---:|---:|
| CUAD (4,034) | old / warm / cold | 80.6 / 79.1 / 67.0 | 59.2 / 55.6 / 48.5 | −21.4 / −23.5 / −18.5 |
| ContractNLI (977) | old / warm / cold | 68.9 / 69.5 / 70.3 | 56.0 / 52.9 / 55.9 | −12.9 / −16.6 / −14.4 |
| MAUD (1,676) | old / warm / cold | 29.7 / 24.8 / 16.6 | 24.3 / 20.3 / 13.1 | −5.4 / −4.5 / −3.5 |
| PrivacyQA (194, 7 docs) | old / warm / cold | 41.2 / 44.3 / 46.9 | 36.1 / 40.2 / 41.2 | −5.1 / −4.1 / −5.7 |
| QASPER (870) | old / warm / cold | 27.7 / 30.0 / 28.4 | 33.9 / 34.3 / 34.0 | **+6.2 / +4.3 / +5.6** (BM25 only 21.0; hybrid RAG 29.5) |

- The CUAD gap (head 80.5 vs RRF 58.8) **was already in `docs/06`** as a historical paired comparison; the proposal to use it was withdrawn because
  picking fusion on externals is selection on externals. Here it is **reconfirmed**, not a discovery.
- v2 degraded the head on legal benchmarks: warm −1.5 (CUAD), +0.6 (CNLI), −4.9 (MAUD) at head+prior. The regression is smaller than
  it looks when viewing only the fused pipeline; fusion amplifies the loss.
- **Internal dev dev1 (warm, 499 valid, @2K, list from dump; `head` = head + prior λ=0.5 + NMS48, same parameters as fed to RRF: paired comparison):**
  RRF 84.8 · head 82.4 · BM25 60.5. Internally fusion **helps** (+2.4); on legal externals it **costs** 13–23. Dev1 does not discriminate:
  any choice made looking only at dev1 would reproduce the blind spot.
- Literature: Bruch et al. 2022 ([2210.11934](https://arxiv.org/abs/2210.11934)): RRF is sensitive to out-of-domain retriever quality; convex combination
  (normalized scores) is more robust. BM25 with long queries and high-document-frequency terms can spend budget on wrong blocks (hypothesis, unproven here).
- Other causes noted by Sol: (a) finding the peak is not enough to cover the span (119/209 historical misses had returned text within 400 chars of gold but insufficient coverage; expanding all windows cost 1.1–1.3 points: NMS48 is already in baseline); (b) `tok_cross` loss rewards total mass in span, not coverage under budget; (c) cross-lingual 15–18% vs RAG's 52–56% is a separate problem, not solved by more BM25.

## 2. Feasibility (Agreed Between Sol, Advisor, and Me)

**80% across all externals is not credible with the current scorer.** Planning ranges @2K after a successful cycle (not selection criteria, not statistical intervals):

| benchmark | today (old / warm, pipeline) | head + prior | pipeline | assessment |
|---|---:|---:|---:|---|
| CUAD | 59.2 / 55.6 | 80–86 | 78–86 | **80% reachable** (head is already at 80.6), but only if an internal slice justifies reducing BM25 weight |
| ContractNLI | 56.0 / 52.9 | 71–78 | 70–80 | 80% is a stretch |
| MAUD | 24.3 / 20.3 | 34–43 | 35–45 | **80% out of reach** (@12K head gets 48.7; needs a different scorer/representation) |
| PrivacyQA | 36.1 / 40.2 | 50–60 | 49–62 | very uncertain: 7 documents = 7 clusters |
| QASPER | 33.9 / 34.3 | 34–44 | 40–50 | realistic 40–50 |

Reminder: 80% of questions with ≥50% of the first span is not «≥90% of gold tokens»; multi-hop and tables need per-span and row+header metrics.
The oracle to measure is **pool oracle @2K** (can ≥50% of the span be covered with ≤2K unique tokens chosen from candidates?): if <80%, reranking is not enough.

## 3. Gating Element: The Internal Slice (To Freeze BEFORE Measuring)

Because dev1 and the old dev prefer RRF and warm, while externals say the opposite, **no CPU experiment (fusion, interpolation, geometry)
can be decided on dev1**. We need a new internal slice of the **same generic shape** (not copied from externals): long queries with preamble
rich in entities and distractors; request form (non-interrogative) and category search; evidence ≥400 chars; nameless queries;
pairs on the same evidence (short/long, named/nameless, IT↔EN). ~800–1,200 queries on disjoint document families, dev + confirm sets,
a generator different from training, blind audit of 100–150 examples, excluding the 389 `controllo_facile` CUAD docs.

**Pre-registration (to respect):**
1. Generation spec and per-family split fixed before seeing a single result.
2. Promotion rule: family-clustered paired CI of primary gain (recall@2K on slice) > 0; no regression > 1 point on dev1 and old dev; p95 within product limit.
3. If head-vs-RRF does not show the gap on the slice, **do not modify the slice until it does** (that would be external selection in disguise): accept the result.
4. Externals measured **once** on the locked system; already-inspected LegalBench must be declared a historical comparison.

## 4. Single Ranked List (Gain × Probability / Cost)

Gains = hypothesized points @2K on relevant internal slices; **not additive**. All [GENERIC] unless noted.

| # | Intervention | Cost | Notes |
|---|---|---|---|
| 0 | **Frozen internal slice** (§3) | Luna/GPT quota for ~1K queries + audit; **requires user go-ahead** (same as previous plan) | prerequisite for everything else |
| 1 | Fixed-pool audit: head/BM25/RRF × prior × NMS; doc oracle and @2K coverage oracle on pools | 0–1 h, CPU | diagnosis: missing from pool, misranked, or truncated on output? |
| 2 | Convex fusion with normalized scores; then adaptive weight (BM25 score gap/entropy, IDF coverage); regularized logistic only if it beats simple | 0 h GPU, CPU | criterion: +3 vs RRF on slice, within 1 point of head, no regression on dev1 |
| 3 | Span geometry: sentence/clause boundaries, adaptive budget, unique tokens | 0 h GPU | +2 on long-evidence slice; 119/209 historical "near" misses |
| 4 | Weight interpolation old↔v2 warm (25/50/75%), ensemble as offline control only | 0.5–2 h, no training | +2 vs best endpoint; Sol puts it after geometry, order interchangeable |
| 5 | Form augmentation in training (preambles, requests, categories, long evidence, IT↔EN), same example/step/init count as control | ~10–20 h GPU | +3 on slice, no >1 drop on cross-lingual |
| 6 | Training document diversity: independent permissive sources (not CUAD/MAUD/ContractNLI/PrivacyQA/QASPER) | ~10 h + curation | +2–6; at equal query count |
| 7 | Confusable negatives (intra- and inter-document), false-negative audit | 12–15 h | +2–7 |
| 8 | Graded coverage loss on returnable spans (not uniform BCE) | ~10 h | +1–5 |
| 9 | Offline teacher/cross-encoder (training only), only if it beats head by ≥5 points on the same pool | 13–18 h | distill sufficiency, not relevance |
| 10 | MaxSim/multi-vector on 400 candidates with existing projections | 1–3 h probe | does not recover out-of-pool evidence |
| 11 | Enriched index (titles/headers, late pooling, doc2query on non-benchmark documents) | 0–4 h | +1–5 |
| 12 | Layer / multilingual encoder probes; LoRA on backbone only if representation deficit emerges | 20–50+ h, new cache | potentially largest lever, but costliest |
| 13 | **Index capacity (d_I 256/512, key MLP, more heads)** | estimate only, do not validate now | 0–3 hypothetical points at fixed data/loss. Head 2.25 → 4.47 → 8.93 M params; fp16 keys on 11M tokens 2.82 → 5.63 → 11.26 GB (two 128-d keys double the file; more heads with shared keys do not). Dot-product compute 2×/4×. Does not address cross-lingual or MAUD |

Resolved disagreements: (a) Sol: fusion yes, interpolation after geometry; I had interpolation second — interchangeable once the slice exists. (b) LoRA and "more documents": Sol, advisor, and I agree LoRA is tried only after probes; more documents yes, at equal query count. (c) Sol and advisor: `d_I` is not the first lever (0–3 points).

## 5. Ideas Depending on External Query Shape → Require User Decision (DO NOT Execute)

- Any rule on the «Consider the … between …» prefix, delimiters, or observed templates.
- Imitating templates observed in externals to generate training data.
- Indexing adaptation with synthetic queries **on benchmark documents** (valid as a product feature on customer documents, but on benchmark documents it would be training on the validation set without labels).
- Profiling external queries.

## 6. What Is Missing (Added by Sol)

Increasing-corpus test with the same query and same gold, adding confusable documents (separates scale fragility from query shape);
unanswerable requests (recall does not tell when to abstain); multi-span metrics for multi-hop; measuring ≥90% coverage in addition to recall@50%.

## 7. Sources

- Bruch et al., An Analysis of Fusion Functions for Hybrid Retrieval — https://arxiv.org/abs/2210.11934
- Zhang et al., Query-Focused Retrieval Heads (QRHead/QRRetriever) — https://arxiv.org/abs/2506.09944
- LegalBench-RAG — https://arxiv.org/abs/2408.10343
- DeepSeek-V3.2 (DSA, lightning indexer) — https://arxiv.org/abs/2512.02556
- ColBERTv2 — https://arxiv.org/abs/2112.01488 ; Jina-ColBERT-v2 (long window, cross-encoder distillation)
- Other references cited by Sol: InPars, INSTRUCTOR, multilingual E5, ANCE, RocketQA, Margin-MSE, SPLADE, COIL, Query2doc, Late Chunking, NSA.
