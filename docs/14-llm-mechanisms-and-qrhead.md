# 14 — Unused LLM Mechanisms and QRHead Program (2026-11-27)

Origin: user request to build QRHead "even if it takes time" (processing and query speed must remain sensible) and to explore with the advisor and an Astra 6.2 agent mathematical LLM mechanisms not yet used. Preregistrations: `runs/2026-11-27-qrhead/PREREG.md` (gated QRHead program, speed budgets fixed upfront) and `runs/2026-11-27-sonde-meccanismi/PREREG.md` (probes). Astra brief and response: `.agentflow/runs/2026-11-27-astra-meccanismi/brief.md`, `.agentflow/runs/2026-11-27-astra-meccanismi-run/result.json` (~$0.51). No externals, no commits.

## 1. Astra Response (summary)

* **Core question (the abstraction):** the head remains a good *candidate generator*; reranking is not entrusted to it alone. The "independent tokens" assumption is more accurate: indexed tokens are already contextual (layers 0–12 including DeltaNet); separate access to attention reads/writes is lost, and the raw score is separable (the reading of "which year?" does not change based on the header found in the candidate). Layers 13–24 do not participate. The 93% on train vs 72% on new documents *(correction 2026-11-29: the 93% on `train40` was on the same 691 training questions, see `docs/06 §3`)* is an argument against another identical training cycle, not proof that layer 12 is wrong.
* **Question that "buys" the first GPU hours:** does a *factorizable* native read (question and document encoded separately) retain the advantage of *joint* reading? If not, saving more K per token pays the cost without buying the property.
* **Six probes**, each with argument, counter-evidence, cost, falsification, and stop condition (details in probes PREREG §3): (1) isolated vs joint native QK read; (2) gated OV; (3) DeltaNet state as document prior; (4) causal likelihood of the question given the text; (5) sinks and outlier directions; (6) tied embeddings (logit lens) on the question side. **Excluded:** MTP (presence in checkpoint is not a relevance score), gradients (must first choose which score to explain), MLP as key-value memory (already inside h¹²).
* The advisor's five hypotheses (DeltaNet state, softmax competition, massive activations/hubs, logit lens, OV) are covered by the list; likelihood is new relative to the advisor. No second round.

## 2. QRHead Program: Outcome (coding agent with PREREG as contract; `runs/2026-11-27-qrhead/`)

**Gate A — declared deviation.** `query_rows_attention` (24-layer model, bf16, 48 heads) vs module eager: relative error 0.94–1.21e-2; **exceeds the preregistered 1e-2 tolerance** on layers 7, 11, 15, 19 (1.03/1.10/1.09/1.21e-2). Replicating eager arithmetic gives 1e-8..2e-5 difference, and in fp32 the test passes at 1e-4: the error is eager bf16 rounding, not the formula. Automated tests use 2e-2 (raw comparison) and 3e-2 (cache vs monolithic), set after measuring the noise floor: **declared deviation, not "passed"**. After Gate C's outcome it decides nothing.

**Gate B — passes.** 200 training examples (one per document, 8,192-token crop, no dev1 or slice documents), top-16 Jaccard between the two halves 0.778 (mean over 200 splits 0.852). Top-16 fall in layers 15 (×6), 11 (×4), 19 (×4), 7 (×1), 23 (×1), **none in 3**: the 24-layer backbone would be needed. First head ICR mass 0.207 vs 0.0045 at random. Required K ~5 KB/token (5 layers × 1 KB fp16): **above the ~4 KB/token cap of §0** (~28 GB for 5.4M tokens): storage was over budget even if C had passed.

**Gate C — DOES NOT PASS.** On dev1 (499 valid, 50 documents), restricted to gold document, 2K budget, document-clustered CI:

| system | recall@2K | q90@2K | mean rank |
|---|---|---|---|
| QRRetriever in-context (raw ICR, primary) | 83.4 [78.3; 88.1] | 79.0 | 13.75 |
| QRRetriever (window-norm., secondary) | 82.0 | 76.8 | 15.27 |
| Production RRF, warm head | 95.0 [92.5; 97.0] | 93.4 | 5.93 |
| Production RRF, old head | 88.2 | 86.2 | 8.74 |
| Warm head, head list only | 94.0 | 90.4 | 4.21 |
| Old head, head list only | 79.0 | 74.1 | 10.07 |

**QR − warm (RRF): −11.6 [−16.0; −7.2]**, q90 −14.4; preregistered criterion (≥ +3 with lower bound > 0): **fails**. Descriptive: tables 72.8 vs 94.1; point questions 88.8 vs 95.5.

*Limitations to report:* (i) the RRF comparator includes BM25 and the head was trained on questions from the same generator (Luna): its 95% within-document score may be inflated by style; this is a limitation, not a reason to rerun the test; (ii) restricted lists have on average ~107 windows for the head vs 284 for QR, so ranks are not on equal lists; (iii) QR − old head (list only) = +4.4 [−0.7; +9.5] **is not the preregistered comparator and the CI includes zero: it is not a result**; (iv) primary score chosen by the agent and frozen before execution (`costanti_congelate.json`): raw ICR; NMS with radius 48 and 300 peaks like the dumps.

**Speed (within budget, but moot after C):** 24-layer prefill 8,907 tokens/s (isolated benchmark, 3 reps; 9.1–9.6K in full run); prefix attention per question 142–145 ms with 32K prefix (nearly independent of head count), 53–56 ms with 8K. A *passage-conditioned* second stage with native attention would cost a 24-layer forward per candidate: ~128 windows × ~130 tokens ≈ 16K tokens at ~9K tokens/s ≈ 1.8 s per query, vs the 600 ms limit: **unservable**.

**Decision (pre-written rule):** the cold native read signal does not justify indexing; **stopped**, Gate D not run, **no H3** in docs/13 §6. We do not patch it with an RRF of QR and production on saved lists (`cancello_c/qr_finestre.jsonl`): that would be repairing a failed gate by looking at the results.

## 3. Consequences for the Probes

Gate C measured native joint reading *below* the trained head: there is no joint advantage that an isolated read could preserve, and the "conditioned second stage" branch is unservable due to latency. Therefore: **probes 1 and 2 closed**; probe 5's native K-channel ablation remains only as an optional diagnostic at the end of the queue; **3 (DeltaNet state as document prior) and 6 (question-side logit lens) remain at the top**, because they target document selection, which C did not touch and which is the measured weakness (top-1 prior ~38–41%; roughly a quarter of ordering misses are a wrong document); **4 (likelihood)** remains as teacher/diagnostic beneath them. Details in the dated addendum of the probes PREREG (§7).

## 4. Production Baseline Latency (MEASURED, free GPU, 2026-11-27; replaces previous estimate)

Unmodified `final_system.py` code (`scripts/latency_baseline.py`), `indexer-32k` checkpoint, λ=0.5, 240 questions (20 warmup, 220 measured), fixed-seed dev subsets. Data: `runs/2026-11-27-latenza-base/tempi.json`.

| corpus | p50 ms | p95 ms | p99 ms |
|---|---|---|---|
| 0.24M | 34.9 | 43.5 | 56.0 |
| 1.0M (run 1 / repeat) | 45.6 / 44.3 | 83.5 / 64.2 | 94.5 / 79.5 |
| 2.0M | 62.8 | 96.5 | 124.9 |
| 5.44M (run 1 / repeat) | 107.4 / 103.3 | 142.7 / 141.4 | 164.6 / 157.0 |

At 1M, p50 (44–46 ms) is below the 50 ms target of docs/05; p95 is not (64–84 ms, unstable across runs; the limit does not specify which percentile). Breakdown at 1M (p50): tokenization 0.2 + 12-layer question forward 20.2 + head/document BM25/prior 1.2 + scores+smoothing+peaks 21.0 + block BM25 and RRF 3.0. Only scoring scales (13.4 ms/M, of which 11.4 from head scores; R² = 1.00); the forward has a heavy tail (p95 25–46 ms). **Linear extrapolation to 10M, unmeasured:** p50 ≈ 171 ms, p95 ≈ 210–230 ms (around the 200 ms stage-1 limit, likely just above); the "single-hop p95 ≤ 600 ms" cap cannot be verified without a second stage. The previous estimate (~66 ms p50 at 1M) was an overestimate: the forward costs 20 ms, not 41. Consequence: query budgets of upcoming probes are measured against this baseline.

## 5. Probe 3 — DeltaNet State as Document Prior: CLOSED (PREREG §3.3 stop)

Continuous states of 9 DeltaNet layers per document (`src/cr/model/deltanet_state.py`, `scripts/probe3_states.py`; readout `o = Sᵀq`, orientation verified on small fp32 model and real bf16 model, error 0.2–0.9%); 399 states (348 train + 51 dev), ~3.6 GB, 83 min across 3 processes. Layer chosen **on train only** before touching dev1: **L1** (top-1 routing 2.3%). Dev1 inspected once, locked configuration, 499 questions.

| | top-1 | top-3 |
|---|---|---|
| train (344 documents): BM25 | 16.3 [12.3; 20.7] | 28.7 |
| train: L1 state | 2.3 [0.7; 4.3] | 5.7 |
| train: 1:1 RRF fusion | 6.2 [3.7; 9.0] | 16.3 |
| dev1 (51 documents): BM25 | 41.3 [34.0; 48.8] | 62.1 |
| dev1: L1 state | 9.4 [4.6; 15.2] | 24.8 |
| dev1: 1:1 RRF fusion | 21.9 [14.1; 29.9] | 44.6 |

Paired Δ (document-clustered CI): dev1 fusion − BM25 **−19.3 [−27.3; −11.2]** top-1, state − BM25 −31.9 [−40.6; −22.5]; train fusion − BM25 −10.2 [−14.8; −5.8]. Δ < 0 with CIs far from zero on train and dev1: **closed, no variants or repairs**; gate G (recall@2K) is not evaluated because there is no reason to. Decay does not favor the tail (gold tertiles flat). A pairwise signal exists (L1 79.7% [75.0; 84.0] vs 50% chance) but does not hold up for routing across 51 or 344 documents.

*Agent-declared deviations and limitations:* (1) **documents over 262,144 positions** (50 train, 8 dev): the state is that of the last 262,144 tokens, not the full document (BM25 sees everything); 100 dev1 questions affected (27 with gold outside the state); the "covered gold" version gives the same verdict (state 9.5%, fusion 22.6%); (2) `reject_if_strata_active` blocked on port 8080 (a file transfer server, no VRAM); the agent used its own GPU guard without modifying `gpu_guard.py`; Strata was not used; (3) throughput printed in shard logs is wrong (~2.6K tokens/s actual per process); (4) actual time (83 min) exceeded estimate (45–60 min) due to quadratic full attention on long streams. Removable leftover: `runs/2026-11-27-sonda3/prova_throughput.py`.

## 6. Probe 6 (question-side logit lens): CLOSED; Probe 4 (causal likelihood): passes G on old, TEACHER ONLY (2026-11-28)

Coding agent with PREREG as contract; frozen pairs (SHA 450c6eab…f7db968b verified before any numbers); constants, layer, suffix, and separator chosen on train only and written before dev1 (`runs/2026-11-28-sonda6/`, `runs/2026-11-28-sonda4/`); dev1 inspected once per probe; reproduction gate: production and S2 identical per question to existing `per_question.jsonl` (0 mismatches).

**Probe 6.** 32 new terms (not present in question) from tied logit lens (suffix "risposta", final output; layer 12 is useless: 87–99% ties), window score = sum of idf of present terms. Train, confusables (n=580): 56.6 [53.5; 60.1] vs control (language- and frequency-matched terms) 49.8: Δ +6.9 [+3.8; +10.1], stop does not trigger. Diagnostic: 18% of terms are morphological variants of the question, 26% non-Latin; removing variants drops Δ to +4.0 [+1.5; +6.5]. **Dev1 (K=128, old), recall@2K:** production 75.35, S2 77.15; new alone 49.5 (random reranking would give 37.9); primary RRF(S2, new) 73.95 = **−3.2 [−5.7; −0.8] vs S2**; warm −5.2 [−7.7; −2.9]. **G fails; probe 6 closed.** The 24-layer forward alone costs 40.3 ms p50: it would exceed the 30 ms reranking budget anyway.

**Probe 4.** L(W,q) mean of log p(q_t | 96-token window, "A question answered by the text above:", q_<t), teacher forcing, 24-layer model. Train, confusables (n=580): **87.1 [84.1; 90.1]** (neg_bm25 81.3, neg_head 92.6, low lexical overlap 80.6 [74.4; 86.5], tables 78.1, IT 87.1 / EN 87.0); stop does not trigger. **Dev1 (K=128), recall@2K, old:** primary RRF(S2, new) 83.8 = **+6.6 [+3.4; +10.1] vs S2**, +8.4 [+5.6; +11.5] vs production: **passes G**; also new alone and RRF(production, new). **Warm:** RRF(S2, new) 92.0 = +1.4 [−0.2; +3.0] vs S2, **fails G**; new alone −1.2 [−3.3; +0.7] vs S2. **Cost: 923.5 ms p50 / 1,187.5 ms p95 per question at 128 candidates of 96 tokens (~16,000 tokens, ~17.3K tokens/s)**, torch fallback for DeltaNet; exceeds the 30 ms reranking budget and 600 ms end-to-end. **Interpretation: teacher only.** The possible next step is distilling it into a cheap scorer, not serving it.

**Declared limitations.** (a) Dev1 is a development set (old primary, warm sensitivity): no promotion without the slice, with its own PREREG; (b) probe 4's outcome depends on the checkpoint (old yes, warm no): with the better head the advantage over reranking disappears (+1.4, CI on zero); (c) 50% of dev1 windows are under 96 tokens and were evaluated on the centered 96-token view; (d) two S2 readings examined (primary RRF(S2, new), descriptive RRF(production, new)); (e) "passes stop" read as point estimate; (f) train confusables are lexical by construction; (g) the 24-layer forward uses the DeltaNet torch fallback (fla and causal_conv1d not installed), so latency is a reasonable unoptimized upper bound.

## 7. Probe Program Balance Sheet

QRHead (Gate C −11.6), probes 1 and 2 (closed by consequence), **3 (−19.3 on dev1)**, **6 (−3.2 vs S2)**: no *servable* native signal improves production. The only one passing G, and only on the old checkpoint, is **causal likelihood** (+6.6 vs S2), which costs ~0.9 s per question. The measured bottleneck (ordering, document selection) thus responds to a *joint question+text reading* signal (likelihood, and previously in-context native reading), not to signals indexable per token or per document: this must be kept in mind in the new architecture. Probe 5: not run (optional diagnostic only).
