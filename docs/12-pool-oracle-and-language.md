# 12 — Pool Oracle and Language Diagnosis (2026-11-27)

Step 2 of the plan in [11](11-astra-80-percent-consultation.md): where questions are lost at 2K, and the language diagnosis. CPU-only, on existing dumps; **no externals** (hard rule), no system changes, `test` untouched. Definitions, sets, and decision rule are in `runs/2026-11-27-oracolo-pool/PREREG.md`, written before computing any numbers. Scripts: `scripts/oracle_pool.py`, `scripts/oracle_details.py`, `scripts/diagnose_language.py`; pure functions and tests in `src/cr/eval/oracle.py`, `tests/test_oracle.py` (8 passing tests). Per-question and per-set results in `runs/2026-11-27-oracolo-pool/<set>/` and `runs/2026-11-27-diagnosi-lingua/<set>/`.

## 1. Method (in brief)

For each question, on the first gold span: **P(B)** production coverage (saved RRF list), **U** pool union coverage (head[:300] ∪ BM25[:400] in the gold document, no budget), **R(B)** returnable oracle (whole windows, unique tokens ≤ B, exact solution), **D** distance of gold from the nearest window. Miss classes at 2K: **(a)** gold absent from pool (U<0.5 and D>400 chars), **(b)** boundaries (U<0.5, D≤400), **(c)** ordering (U≥0.5 and R(2K)≥0.5 but production does not return it), **(d)** budget (U≥0.5 but R(2K)<0.5).

**Reproduction checks (gate), passed in all 9 runs:** recall recomputed from the `rrf` list matches `meta.controllo_recall_rrf_prior` (max discrepancy 4.6e-6; old dev1 75.0% @2K on all 767, 75.4% on 499 valid); every window in the RRF list is in the pool (0 outside); dump gold spans match question gold spans; 0 greedy solutions (exact search suffices). One single case with R<P (`sy-f7a8d81d4c`, old p2r1, @8K and @12K): not an oracle bug but a **pre-existing** quirk of `copertura_oro` (P = 1.0125: two adjacent intervals share a character and the count does not merge them). Does not affect recall@50% (0 questions with P>1 at 2K); historical metric is not modified.

## 2. Results: Misses Are Ordering Misses

Recall @2K (%) of production (P), oracle at depth K of the RRF list (R(2K) ≥ 50% choosing among the top K RRF windows), pool union (U), and share of misses at 2K by class. dev1 = 499 valid questions (primary set); p2r1-dev and Luna-dev = all questions. Warm and cold are `migliore.pt` (step 5,496, chosen on dev1 block A/B: the old-vs-warm comparison on dev1 orders experiments, but **does not** support an improvement claim).

| Set | Ckpt | P@2K | K=50 | K=128 | K=400 | U (pool) | (a) absent | (b) boundaries | (c) ordering |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 (499) | old | 75.4 | 77.6 | 86.0 | 92.2 | 94.0 | 8.9% | 15.4% | **75.6%** |
| | warm | 84.8 | 86.8 | 94.0 | 97.6 | 98.6 | 2.6% | 6.6% | **90.8%** |
| | cold | 83.8 | 85.2 | 92.0 | 96.6 | 97.8 | 2.5% | 11.1% | **86.4%** |
| p2r1-dev (1,115) | old | 91.7 | 92.5 | 96.2 | 99.2 | 99.4 | 1.1% | 6.5% | **92.5%** |
| | warm | 91.3 | 92.1 | 96.1 | 99.3 | 99.4 | 1.0% | 6.2% | **92.8%** |
| | cold | 89.1 | 90.5 | 95.2 | 98.7 | 99.1 | 1.7% | 6.6% | **91.7%** |
| Luna-dev (926) | old | 90.4 | 92.9 | 97.1 | 99.2 | 99.7 | 1.1% | 2.2% | **96.6%** |
| | warm | 91.6 | 93.1 | 98.1 | 99.1 | 99.6 | 0.0% | 5.1% | **94.9%** |
| | cold | 86.8 | 88.9 | 95.6 | 98.4 | 99.2 | 0.8% | 4.9% | **94.3%** |

At 90% threshold (q90): old dev1 P 73.9 → K=128 84.4 → pool 91.8; warm 83.4 → 92.8 → 97.4. Class (d) (budget) is **always empty**: at 2K the budget is not the constraint; the constraint is what gets returned.

**Interpretation (to be kept with the caveats below):**

- **Reranking is the dominant lever:** class (c) accounts for 75–97% of misses at 2K across all nine sets; (a) and (b) account for a few points. This also holds for the old checkpoint on dev1 (75.6%), which was not selected on dev1: the conclusion does not depend on warm/cold selection. Roughly consistent with the earlier analysis (docs/06 §8: 96.7% with perfect reranking of top 128 windows, counting any overlap, on a dump with suppression radius 96; here 96.2% with ≥50% coverage on old p2r1 with NMS48: different configurations).
- **Depth matters more than precision in the top positions.** Production consumes a median of **40–43** RRF windows to fill 2K tokens (quartiles 38–46): K=50 is almost the depth already used, and perfect reranking there gives only +2 points (old dev1 77.6 vs 75.4; warm 86.8 vs 84.8). The gain lies between positions 51 and 128 (old dev1 +8.4, warm +7.2 points). **A reranker must inspect at least 128 candidates.** K=10 and K=20 values (below P) are normal: production consumes ~40.
- **The "returned next to gold" in docs/06 §13 is mostly ordering, not boundaries.** Among misses at 2K with a returned window within 400 chars of gold: 24 of 28 are (c) on old dev1, 47 of 51 on old p2r1, 42 of 42 on Luna-dev. That is, a better-positioned window covering the gold already existed in the pool: choosing among existing windows is reranking. Thus the 62 "near" misses in docs/06 do not contradict this result: class (b) (no pool window covers 50%) is small (2–15%).
- **Minimum depth of (c) misses** on old dev1 (93 misses): ≤ rrf[:50] 11; 51–128 42; 129–400 31; full pool only 9. Thus 57% of (c) are recoverable within the top 128, 90% within the top 400.

**BM25 adds evidence the head misses** (preregistered comparison `prod` vs `head300`, U ≥ 50%): old dev1 88.2 → 94.0 (+5.8); warm 96.6 → 98.6 (+2.0); cold 95.4 → 97.8 (+2.4); old p2r1 98.8 → 99.4 (+0.6); old Luna-dev 99.5 → 99.7 (+0.2). The contribution is largest on the nameless-document set and with the old head; BM25 alone covers 77.8% (dev1). **Design constraint for reranking:** it must rerank the head + BM25 **union**, not a head-only pool.

**Wrong document vs within-document ordering** (post hoc, not preregistered; (c) misses at 2K, windows returned within 2K): on old dev1, 21 of 93 return no window from the gold document (wrong document, 23%), 24 return them nearby (≤400 chars), 48 far; warm 18 of 69 wrong document (26%), 18 nearby, 33 far; cold 15 of 70 (21%). On p2r1-dev and Luna-dev (questions naming the document), wrong-document cases are 0–1. **Thus (c) misses are roughly three-quarters ordering within the right document and roughly one-quarter (only without document name) document selection:** reranking must primarily discriminate within the document but cannot lose the document prior.

## 3. What This Does NOT Mean

- **It is not an estimated gain.** U and R are ceilings with oracle knowledge of gold. In a small document, the union of ~700 windows can cover much of the document, so U≥0.5 is almost automatic: the number to watch is column **K=128** (or K=50), not the 94–99% pool union. A real reranker will recover only a fraction of the +8–10 dev1 points between production and K=128.
- **Warm and cold were selected on dev1**; on dev1, comparing checkpoints is not proof of improvement.
- **The oracle is on internal dev sets with synthetic questions.** No extrapolation to externals: the head-vs-RRF gap on externals (docs/10 §1) is a different measurement. With a ceiling of 98% at K=400 on p2r1/Luna-dev and 92–97% on dev1, "98% @2K matches the candidate generator ceiling" (docs/06 §8) holds only if reranking were perfect.

## 4. Decision for Step 3 (preregistered rule, PREREG §5)

The category with the highest share is **(c) ordering** (≥ 75% everywhere; the second, (b), is over 60 points away: the 5-point rule does not trigger). Thus step 3 is **reranking**: multi-vector with existing keys (proposal 2 of docs/11) at depth K=128 (primary) and K=400 (secondary), then cached QRHead (proposal 5) only if headroom remains. The boundary decoder (proposal 3) is not the priority. We do not start with training on confusables (6): gold is almost always already in the pool. The step requires its own PREREG and the frozen internal slice for promotion (slice task, awaiting go-ahead for Luna generation).

## 5. Language Diagnosis (same dumps, post-hoc approximation)

Product assumption: the question is in the language of the document it searches (memory `project-assunzione-lingua-query-documento`). Document language = majority language of its questions (25 Italian and 26 English documents on dev1, 0 mixed-language documents, no detector); filter = saved RRF list restricted to documents matching the question language. **Stated approximation:** head, BM25, and prior are not recomputed on a single language.

- **Language filtering gains nothing under this approximation:** @2K filtered − full = 0.0 [0.0; 0.0] on valid dev1 (old, warm, cold); +0.1…+0.2 points only at 1K, interval [0.0; 0.6]. On average, production has 0.31 windows (it 0.47, en 0.18) from other-language documents in the top 40 candidates: the BM25 branch is already language-bound and the pool is almost entirely in the right language.
- **Document selection is part of the problem, not language:** the top-1 prior picks the right document in 41.3% of valid dev1 questions (it 37.8%, en 44.2%). The value is identical across the three checkpoints **by construction** (the prior is BM25 over documents, independent of the head): it is not a result. From §2, only about a quarter of dev1 ordering misses are actually a wrong document.
- **Italian vs English @2K (valid dev1, full list):** raw difference −10.1 points (it 69.8%, en 79.9%); stratified by type and lexical overlap tertile −8.4 (old) and −5.8 (warm and cold), **but with an interval including zero** (see below). The difference is concentrated in low-overlap point questions (old: it 44.4% vs en 70.6%; warm 57.4% vs 77.9%; cold 59.3% vs 75.0%); in table cells the sign flips and counts are small (16–68 per cell). On the full 767, stratified is −3.6.
- **The Italian–English gap is not proven:** document-clustered bootstrap (Italian and English resampled separately, 2,000 replicates), stratified difference at 2K on valid dev1: old −8.4 [−19.8; +1.3], warm −5.8 [−15.5; +3.6], cold −5.8 [−15.3; +3.3]; on full 767 −3.6 [−12.6; +3.9], −3.0 [−10.9; +4.5], −5.3 [−13.3; +2.4]. All intervals include zero.
- **Main limitation:** the two languages have different documents (25 and 26), so language is confounded with content: the comparison does not separate "Italian is harder" from "Italian documents are harder". The same document in two languages or the same passage with parallel questions would be needed.
- **Informative, not a target (translated cross-lingual, `question_alt`):** @2K old 7.0% → warm 14.6% and cold 11.5% (dump `p4dev1alt*`; v2 training uses the translated question as query with probability 1/3). Under the "same language" product assumption this is not the requirement.

## 6. Multi-Vector Reranking Outcome (Step 3, executed on 2026-11-27)

Code: `src/cr/search/reorder.py` (9 tests, 17 passing with oracle tests), `scripts/multivector_rerank.py`; preregistration `runs/2026-11-27-riordino-multivettore/PREREG.md`; results and tables in `runs/2026-11-27-riordino-multivettore/` (`riepilogo.txt`). No training, no externals, hidden states already cached (backbone not used), high priority read. **Reproduction gate passed on all 9 runs:** recomputed per-token score matches dump windows (max relative error ≤ 2.2e-3), K=0 reproduces dump recall (discrepancy ≤ 4.8e-6), T=1 matches per-token max.

**Primary: DOES NOT PASS.** MaxSim reranking at K=128, valid dev1, old checkpoint: Δ@2K = **−2.81 points [−5.92; +0.41]** (75.35 → 72.55). The criterion required Δ ≥ +1 with lower bound > 0 and no loss > 1 point on p2r1-dev and Luna-dev (old p2r1 scores −2.69 [−4.22; −1.29]). By the stopping rule the branch closes: K is not increased, λ or σ are not retuned. K=400 is worse (old dev1 −6.21). Reranking cost: 0.64 ms p50 / 0.81 ms p95 at K=128 (30 ms limit met).

Δ recall@2K (points, 95% document-paired CI), MaxSim reranking, K=128 (K=400 in parentheses):

| Set | old | warm | cold |
|---|---|---|---|
| dev1 valid (499) | −2.81 [−5.92; +0.41] (−6.21) | +4.41 [+1.55; +7.77] (+1.60) | −0.20 [−3.21; +2.98] (−4.01) |
| p2r1-dev (1,115) | −2.69 [−4.22; −1.29] (−5.74) | +0.90 [−0.79; +2.61] (+1.08) | 0.00 [−1.53; +1.41] (−2.78) |
| Luna-dev (926) | +1.40 [−0.53; +3.36] (−0.76) | +2.70 [+1.00; +4.50] (+0.11) | +2.70 [+0.35; +4.95] (−1.19) |

The sign depends on the checkpoint (negative with old, positive with warm): this is descriptive and is **not** used to select variants. At 8K and 12K, Δ is exactly 0 by construction: the top 128 windows cover ~6.2K unique tokens, so the same set is always within that budget.

**Secondary variant S2** (declared in PREREG before results, not primary): 1:1 RRF between production rank and MaxSim rank, K=128: valid dev1 old **+1.80 [+0.23; +3.42]**, warm **+5.81 [+3.56; +8.48]**, cold **+3.41 [+1.75; +5.42]**; Luna-dev +3.46 / +3.89 / +4.64 (CI > 0); p2r1-dev +0.72 [−0.20; +1.60] / +1.88 [+0.65; +3.27] / +1.79 [+0.86; +2.71]. Full table in `riepilogo.txt`. **Not promoted:** it is not the primary criterion, the sets are development sets (dev1 is also the selection set for warm and cold), and the gain is a small fraction of the ceiling (+10.6 at K=128 on old, +9.2 on warm: MaxSim alone loses ground, S2 recovers +1.8 and +5.8). S2 is a **hypothesis** to be confirmed on the internal slice: combining two different rankings (sum over vectors and max per vector) helps where neither alone suffices.

**Known deviation from production:** MaxSim includes tokens that production masks (page markers `[[page N]]` — with `[[pagina N]]` legacy fallback — and isolated newlines), because the PREREG specified using all tokens in the window; these are "hub" tokens that a max rewards more than a sum. This may partly explain the negative result on old. The primary is not rerun with the mask: that would be rescuing a closed branch.

**Interpretation:** MaxSim with existing keys is not a better reranker than production (summing over vectors and then taking the peak is already a strong score); ensembling the two rankings recovers a small part of the ceiling. The rest of the ordering headroom requires a more distinct signal, such as cached QRHead attention (proposal 5 of docs/11) or training.

## 7. Next Steps

1. **Frozen internal slice** ([13](13-internal-slice-spec.md)): spec, document split, and generation go-ahead are decided (docs/09 #28); `p5s` prompt code in progress, then pilot with Luna and blind audit.
2. **S2 as slice hypothesis** (1:1 RRF between production rank and MaxSim rank, K=128): to be preregistered as a hypothesis for the dev slice, with confirmation on the confirmation slice.
3. **Rest of the ordering ceiling** (+9–11 points at K=128 on the ceiling, S2 recovers a fraction): the most distinct signal to try is cached QRHead (proposal 5 of docs/11), but it is **not a quick lever**: QRHead selection was never produced (`src/cr/teacher/qrhead.py` is still a placeholder raising `NotImplementedError`, `qrheads.parquet` does not exist; it is M1-S4-T3 work), and the current cache only holds hidden states exiting layer 12: scoring from cache requires K keys at the layer of each selected head (head_dim 256, 2 KV heads per layer: ~1 KB/token in fp16 per layer vs 0.25 KB/token today, ~16 GB for three layers over 5.4M tokens), RoPE handling (absolute positions inside 32K windows; option: only the 192 non-rotated channels), and, if heads fall above layer 12, a deeper backbone. To be preregistered only after this feasibility check. Training on confusables (proposal 6) comes later, because gold is almost always already in the pool.
4. **Language:** there is no gain from a language filter with current lists; Italian vs English is not proven (CI includes zero) and remains confounded with content: parallel documents are needed. The scope is IT+EN (Chinese is out of scope).
