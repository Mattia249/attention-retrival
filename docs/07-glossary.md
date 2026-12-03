# Glossary of Project Acronyms and Terms

Updated 2026-11-26. Acronyms introduced during experiments (sections 6 onward of [06](06-experiments-and-results.md)) are at the bottom.

## Methods and Components
- **RAG:** classic chunked retrieval (512-token chunks with 64-token overlap).
- **RRF (Reciprocal Rank Fusion):** merges ranked lists; each candidate receives the sum of 1/(60 + rank) across lists in which it appears. In our system, it merges head windows and BM25 blocks.
- **BM25:** lexical scoring based on shared words with the question.
- **Backbone:** frozen Qwen3.5-0.8B, truncated at layer 12 (**L=12**). **Head (IndexerHead):** trained module (2.25M parameters) scoring every token.
- **Document prior:** BM25 of the question against whole documents, normalized to probabilities; weight **λ = 0.5**; **k = 60** is the RRF constant.
- **NMS (non-maximum suppression):** excludes neighboring tokens after a peak. **Window:** 96 tokens around a peak. **Budget (1K…12K):** total returned tokens.
- **Baselines:** dense RAG (Qwen3-Embedding-0.6B), reranker (Qwen3-Reranker-0.6B over top 50 candidates), hybrid RAG (dense + BM25 via RRF, then reranker), late chunking (jina-v3).
- **32K / 131K windows:** block length used by the backbone to process a document (32K with 4K overlap is production).

## Metrics
- **Recall@2K:** fraction of questions with at least 50% of gold-span tokens covered within 2,048 returned tokens. **Mean coverage:** average fraction of gold tokens covered. **100% of tokens:** fraction of questions with the entire span covered.
- **Gold span / gold_rank / near-miss / hub / lift:** reference answer; first candidate touching it; returned within 400 chars with <50% coverage; token appearing in top-50 for many questions from other documents; share in top-k divided by corpus share.
- **Routing:** picking the right document. **Oracle:** diagnostic test forcing the right document (uses gold: not a reportable result).
- **95% CI, cluster bootstrap, A/B blocks:** confidence interval recomputed by resampling documents; validation by splitting documents into two halves.

## Data
- **Dev p2r1** (1,115 questions), **Luna-dev** (926), **train40** (691): the first two are on the 51 dev documents; `train40` is an exact subset (691/691 identical questions) of `p3` training on 40 train documents (correction 2026-11-29). **Strata:** local tool (uses GPU) that generated p1 and p2 questions. **Luna:** GPT model that generated the 19,656 training questions (p3) and Luna-dev.
- **LegalBench-RAG** and its sources **CUAD, MAUD, ContractNLI, PrivacyQA:** external benchmark (SEC contracts, mergers, NDAs, privacy policies).

## Project Acronyms (Roadmap)
- **M0–M6** phases, **S1–S18** sprints, **G1–G6** gates (go/no-go checkpoints), **T1–T5** training recipes (T3 figures and tables, T4 multi-hop, T5 LoRA on layers 1..L).
- **G3** (phase M3): recall at 2K ≥ chunk RAG and late chunking, and ≥ 80% of in-context; flat curve from 1M to 10M tokens.

## Acronyms Introduced in Experiments
- **NMS48** (in code `--g1`): suppression radius 48 instead of 96, 300 head windows instead of 150.
- **R1, R2, R2b:** routing fixes tested (prior on BM25; routing from head) and discarded on dev.
- **E1–E4:** proposed retraining experiments (routing; semantics via distillation; less lexical Luna questions; deeper layers).
- **V0–V7, X1–X5, S1–S3:** variants from offline dump analysis (fusion, window expansion, window shift).
- **Dump:** one-time saving of 400 candidates per question for GPU-free analysis.
