# 11 — Astra 6.2 Consultation on 80% Chunk-Free and the Current Path (2026-11-27)

User request: understand how to achieve a chunk-free pipeline (attention, no chunks) with at least 80% on externals and other generic benchmarks; proposals with why they work / why they might not work; assess whether the current path is the most promising.

Process: advisor opinion on the brief → brief written by me (tables from `docs/10` §1, hard rules, metric, what failed, untried levers) → **a single round** with `gpt-6.2-astra` (thinking high, read-only, 190 s, ~$0.30) → summary. No generation, no training, no system changes. No advisor opinion pasted into the brief (independent round). Files: brief in `.agentflow/runs/2026-11-27-astra-80pct/brief_astra.md`; full output in `.agentflow/runs/2026-11-27-astra-80pct/result.json`.

**Caveat:** Astra's claims are model hypotheses, not measurements. Gains are given only as signs (+ / ? / 0) because no measurement identifies them. No new numbers were measured.

**User decision (2026-11-27):** "borderline" proposals are allowed: the BM25 branch on layout blocks and sentence/clause/line boundaries are acceptable as long as they remain output metadata and not indexed units (the primary representation remains one key per token).

## 1. Verdict by Source (Astra; confirms `docs/10` §2 with two nuances)

| Source | Verdict on 80% @2K | Reason |
|---|---|---|
| CUAD | feasible, observed only with head-only + prior (80.6, warm 79.1), not with the production pipeline (59.2) | needs a single output policy chosen on the internal slice; the margin is small and might not hold |
| ContractNLI | credible stretch | document oracle 61.8 → 89.2: the headroom exists, but candidates from the right document must be retained without an oracle |
| MAUD | out of reach for the current configuration; not proven to be a limit of chunk-free | right document 99.5% of the time but 29.7% @2K: the issue is within the document; needs a scorer requiring matches on multiple parts of the question, or different representations |
| PrivacyQA | **more skeptical** than the previous verdict | 7 documents; even with a document oracle it scores 73.2 → must improve both cross-document discrimination and local selection |
| QASPER | 40–50 reasonable; 80 unsupported | not even @12K (50.1) is close |
| IT↔EN | separate experiment | 7% vs 52–56%; missing the comparison without prior at equal index |

## 2. Proposals, Chunk-Free Tag, Why Yes / Why No

All except 6 and 7 are tagged "borderline" (lexical branch, reranking, output boundaries) and hold if boundaries remain output metadata, not indexed units. **GPU figures are proposed pilot caps (stop or replan at the cap), not estimated durations.** Verified in `src/cr/indexer/head.py`: the head weights `w` are linear and unconstrained (no softmax or ReLU), hence signed: the hypothesis of proposal 2 is consistent with the code.

1. **Pool and budget oracle** (diagnostic, 1 h GPU). **EXECUTED on 2026-11-27 on CPU, results in [12](12-pool-oracle-and-language.md): 75–97% of misses at 2K are ordering misses (class c); reranking must inspect ≥128 candidates.** Two oracles: free (individual tokens) and *returnable* (only spans allowed by the decoder, actual cost in 2,048 tokens). *Yes:* the 74% of "gold in top 128" counts any overlap, not hits @2K. *No:* a loose-token oracle alone would make a boundary error look like an ordering error. Determines the order of the other levers.
2. **Multi-vector reranking with existing keys** (4 h GPU). **EXECUTED on 2026-11-27 (docs/12 §6): primary criterion NOT met (dev1 valid old −2.81 pts, CI [−5.92; +0.41]); variant S2 (RRF with production order) is positive but secondary, hypothesis for the slice.** Max over candidate tokens for each query vector, after weighted sum over heads (signed weights). *Yes:* distinguishes clauses with the same term and different qualifiers; low cost. *No:* a long preamble can dominate; a max rewards isolated coincidences.
3. **Budgeted boundary decoder** (2 h GPU). Output alternatives at sentence/clause/line level competing on cost/benefit; table headers from layout offsets. *Yes:* 57–62% of misses are "close but <50%"; this differs from ±48/96/192 failures because boundaries compete instead of extending everything. *No:* "close" can be the wrong clause.
4. **BM25 as proposer, not as voter** (4 h GPU). The candidate union is reranked by the same attention scorer, no final RRF. *Yes:* separates "inclusion" from "ordering". *No:* dev1 and QASPER reward RRF; the head could discard lexical evidence again. If it does not beat production, keep RRF.
5. **Contrastive QRHead from cache** (16 h GPU, 40 h work). K keys of only selected heads saved at indexing; question attention minus a neutral query over the same tokens; no query-time prefill. *Yes:* different signal from the head projection, attenuates hubs. *No:* if effective Qs require document-conditioned states the approximation fails; cache may cost more than reranking. Only do if headroom remains after 2.
6. **Training on confusables with graded coverage target** [clean] (20 h GPU). *Yes:* targets "plausible but wrong document" and "adjacent but insufficient clause". *No:* warm already showed +9.4 on dev1 and −4.9 on MAUD; false negatives or geometry-tied targets hurt generalization.
7. **Bilingual probe before LoRA or 2B** (24 h GPU). Translated query with/without prior, layer 12 vs another layer. *Yes:* separates head effect from prior effect. *No:* if the issue is the prior, changing layers does not help.

Control [purple, reference only]: chunk 512/64 + embedding + BM25 + reranker.

## 3. Generic Benchmarks (to verify, not yet chosen)

Astra's candidates, all **[unverified]** (license and release to be checked before use): SQuAD v1.1 (EN), HotpotQA (EN multi-hop, supporting facts), SQuAD-it (IT), MLQA (multilingual), FEVEROUS (EN with tables). My caveats: they are mostly Wikipedia paragraphs (unlike our long documents); **MLQA does not include Italian** (7 languages: en, ar, de, es, hi, vi, zh; verified via search, [paper](https://arxiv.org/abs/1910.07475v3)), so for IT↔EN only the parallel internal test remains; for evidence we need span-level gold, not just document-level. The list must be rebuilt with an actual release check before deciding.

## 4. Is the Current Path the Most Promising?

Astra's judgment: **yes to the frozen internal slice; no to another warm/cold cycle, interpolation, or convex fusion as the critical path**. Reasons:
- Warm showed that the criterion favoring it internally (+9.4 on dev1) **does not guarantee transfer** (CUAD −1.5, MAUD −4.9).
- The "96.7%" ceiling of misses counts any overlap, not hits @2K: a better measurement is needed before a new model.
- First we must separate *where* losses occur (free/returnable oracle): if missing from the pool already, training/representation is needed, not reranking; if in the pool but not returnable, the decoder is needed; if returnable but below budget, reranking is needed.

## 5. Proposed Order (8 steps, with stops)

1. Freeze slice, controls, metrics, costs, gates, and sequence; seal `test`.
2. Audits and dual oracles, including IT↔EN with/without prior.
3. At fixed pool: multi-vector **or** decoder first, depending on headroom.
4. BM25 as proposer vs RRF, only if preregistered.
5. Cached QRHead, only if headroom remains and pilot fits budget.
6. Training on confusables where evidence is missing from the pool; bilingual probe for IT↔EN.
7. Lock a single configuration; internal test only at G3.
8. Measure externals once; no fixes based on the outcome.

Common gate: Δ ≥ 1 point @2K with CI lower bound > 0 (bootstrap by document family, translated pairs together), no global drop > 1 point, guardrails on old dev and dev1, production p95.

## 6. Where the Proposals Are Weak (My Assessment)

- **No numerical estimates:** gains are only signs. After the oracle (step 2) they must be replaced with measurements.
- **Almost everything is "borderline":** the most promising levers (reranking, decoder, BM25 proposer) are chunk-free only if the definition in §2 of the brief is maintained.
- **80% across all sources is not promised:** Astra states this explicitly for MAUD, QASPER, PrivacyQA.
