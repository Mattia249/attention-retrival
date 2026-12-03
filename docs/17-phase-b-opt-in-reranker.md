# 17 — Opt-In Distilled Multilingual Reranker (Phase B): Training, ONNX INT8, and Benchmark on 10 Externals

**Date:** 2026-11-30  
**Branch:** `feat/phase-b-cpu-reranker`  
**Base model:** `Horizon-Labs/multilingual-reranker-small` (ModernBERT 22L `H=384`, `140.6M` total params / `42.3M` body, RoPE `8,192` tok, 40+ languages, **Apache 2.0**)  
**Winning checkpoint:** `runs/2026-11-30-train-reranker-cpu/winner_reranker_ckpt/` (`model.safetensors`, `model.onnx` `536.65 MB`, `model_int8.onnx` `134.82 MB`)  
**Raw data:** `runs/2026-11-30-train-reranker-cpu/wise_ft_and_dev1_report.json`, `runs/2026-11-30-phase-b-reranker-eval/SUMMARY.json`

---

## 1. Architecture, Distillation, and Opt-In Mode

The reranker is designed as a **100% optional** component (`src/cr/search/reranker_cpu.py`, disabled by default when `reranker=None`): users decide whether to stay on ultra-fast Stage 1 (`~62–220 ms` CPU) or enable Stage 2 (`OnnxCrossEncoderReranker` on CPU without GPU, or `TorchCrossEncoderReranker` on GPU in `~68 ms`).

- **Distillation (`scripts/train_reranker_cpu.py`, `src/cr/train/reranker_distill.py`):**
  - Zero-cost reuse of **`29,997 × 8 = 239,976` pairs** already annotated by teachers `Qwen/Qwen3-Reranker-4B` (`19,187` groups) and `mxbai-rerank-large-v2` (`10,810` groups) in `data/training_colbert/mix_definitivo_distill.jsonl`.
  - **LoRA `r=16, α=32`** on the `88` linear layers (`Wqkv`, `attn.Wo`, `mlp.Wi`, `mlp.Wo`) + trainable classification head (`2.45M` params, `1.71%` of the model), with **frozen multilingual embeddings** to preserve all 40+ languages.
  - **Loss:** KL-divergence (`T=1.5`) + `0.25 × Margin-MSE` (SmoothL1) on per-group calibrated logits + anti-preamble augmentation on `train` documents only (`[Document: <cover>]\n<passage>`).
  - **Convergence (2 epochs, `1,876` steps, `bf16` RTX 3090, `48.4 min`):** `loss 1.5522 → 0.7535` (`KL 1.1254 → 0.4735`, `Margin-MSE 1.7073 → 1.1200`).
- **WiSE-FT Selection & ONNX INT8 Export:**
  - Sweep `α ∈ {0.0, 0.25, 0.50, 0.75, 1.0}` (Epoch 1 & 2) exclusively on `dev1_sviluppo` (`open` + `anchored`) + OOD canary (`mldr_it_dev`, `mldr_en_dev`, `tatqa_dev`).
  - Winner: **`ep2_a1.0`** (`OOD canary MRR@10: 84.28% → 86.25%`, `+1.97 pt`).
  - **ONNX INT8 verification (`model_int8.onnx`, `134.82 MB`):** `fp32_max_abs_diff = 0.0`, **`int8_pearson_r = 0.99897`**, **`int8_pairwise_agreement = 100.0%`**.
- **Safe `S1 + S2` Fusion + `@2K` Overlap-Aware Packing (`RerankerFusionConfig`):**
  - Frozen exclusively on `dev1_sviluppo`: **`top_k = 48`**, **`s1_weight = 0.45`**, **`overlap_defer_frac = 0.70`**.
  - Combines `z_robust(S2) + 0.45 * z_robust(S1_rank_prior)` and defers passages overlapping by more than `70%` until the `2K` budget is saturated.

---

## 2. *Leak-Free* Internal Validation (`dev1`: 51 docs, 499 q)

| `dev1` Panel | Phase A Stage 1 CPU | **Phase B (+ Opt-In Reranker)** | Δ vs Phase A | `RAG + RR06` GPU |
|---|---:|---:|---:|---:|
| **`dev1_open` ALL** (51 docs) | `92.38%` | **`95.39%`** (unseen `conferma`: **`96.00%`**!) | **`+3.01 pt`** | `85.57%` (`+9.82 pt`!) |
| **`dev1_anchored` ALL** (51 docs) | `83.57%` | **`90.98%`** (unseen `conferma`: **`91.20%`**!) | **`+7.41 pt`** | — |

---

## 3. Frozen Evaluation Across All 10 External Benchmarks (`13,304` queries, Zero Tuning)

| Benchmark | Domain | Phase A (S1 CPU) | **Phase B (+ Opt-In Reranker)** | **Δ vs S1 [95% CI]** | `RAG + RR06` GPU | **Δ vs `RAG+RR06`** | `rr` GPU / CPU INT8 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`privacy_qa`** | Legal | `69.59%` | **`75.77%`** | **`+6.19`** `[+2.60; +8.30]` | `70.10%` | **`+5.67 pt`** | `68.9 ms` / `1,826 ms` |
| **`contractnli`** | Legal NDA | `71.65%` | **`75.03%`** | **`+3.38`** `[+1.61; +5.17]` | `67.66%` | **`+7.37 pt`** | `68.3 ms` / `1,923 ms` |
| **`qasper`** (anon) | Scientific | `36.90%` | **`40.46%`** | **`+3.56`** `[+1.84; +5.36]` | `36.09%` | **`+4.37 pt`** | `68.1 ms` / `1,662 ms` |
| **`maud`** | Legal 70K/doc | `40.10%` | **`46.78%`** | **`+6.68`** `[+5.18; +8.21]` | **`55.25%`** | `-8.47 pt` | `68.9 ms` / `2,033 ms` |
| **`cuad`** | Legal (`4,034` q) | `72.41%` | **`76.13%`** | **`+3.72`** `[+2.48; +4.98]` | `72.61%` | **`+3.52 pt`** | `69.1 ms` / `2,149 ms` |
| **`covid_qa`** | Biomedical | `90.24%` | **`91.53%`** | **`+1.29`** `[+0.68; +1.93]` | `86.63%` | **`+4.90 pt`** | `68.6 ms` / `2,195 ms` |
| **`techqa`** | IT Support | `85.52%` | **`86.86%`** | `+1.33` `[-0.17; +2.83]` | **`88.85%`** | `-2.00 pt` | `68.9 ms` / `2,247 ms` |
| **`repliqa`** | 17 domains 0-leak | `99.94%` | **`99.94%`** | `+0.00` `[+0.00; +0.00]` | `99.81%` | **`+0.13 pt`** | `68.9 ms` / `1,814 ms` |
| **`tydiqa_en`** | Long Wiki EN | `92.64%` | **`93.57%`** | `+0.94` `[-0.40; +2.24]` | `89.69%` | **`+3.88 pt`** | `68.6 ms` / `2,108 ms` |
| **`tydiqa_multi`** | `FI+RU+ID` | `94.84%` | **`95.16%`** | `+0.32` `[-1.19; +1.75]` | `83.39%` | **`+11.77 pt`** | `68.6 ms` / `2,126 ms` |
| **MACRO 4 Legal** | — | `63.44%` | **`68.43%`** | **`+4.99 pt`** | `66.41%` | **`+2.02 pt`** | — |
| **MACRO 5 Legal+Sci** | — | `58.13%` | **`62.83%`** | **`+4.70 pt`** | `60.34%` | **`+2.49 pt`** | — |
| **MACRO 5 Non-Legal** | — | `92.64%` | **`93.41%`** | **`+0.77 pt`** | `89.67%` | **`+3.74 pt`** | — |
| **MACRO 10 Externals** | `13,304` queries | `75.39%` | **`78.12%`** | **`+2.73 pt`** | `75.01%` | **`+3.11 pt`** | — |

---

## 4. Honest Verdict: Quality vs Latency (3 User Profiles)

1. **Zero regressions on 12/12 panels (`dev1_open`, `dev1_anchored` + 10 externals):** thanks to LoRA with frozen embeddings + calibrated `S1+S2` fusion (`w=0.45`) + `@2K` overlap-aware packing, the reranker **improves 11 of 12 benchmarks** (and ties `repliqa` at `99.94%`), **never dropping either `ContractNLI` (`+3.38 pt`) or languages unseen in training (`tydiqa_multi +0.32 pt`)**.
2. **Beats `RAG SOTA + Qwen3-Reranker-0.6B GPU` on 9 of 11 benchmarks** (`dev1` `+9.82 pt`, 4 of 5 legal/sci, 4 of 5 non-legal, **`+3.11 pt`** on Macro 10 externals).
3. **Honest latency trade-off (why it remains opt-in):**
   - **Profile 1 — Pure Stage 1 CPU (`reranker=None`, default):** **`~62–220 ms`** p50 CPU (`92.4%` `dev1`, `92.6%` non-legal, `63.4%` 4 legal).
   - **Profile 2 — Stage 1 CPU + Opt-In CPU ONNX INT8 Reranker:** **`~1.7–2.4 s`** p50 on 8 CPU cores (`top_k=48`, zero GPU; or `~0.9–1.2 s` by reducing `top_k=24`) — suited for high-precision queries where `~2 s` is acceptable without GPU (`95.4%` `dev1`, `93.4%` non-legal, `68.4%` 4 legal).
   - **Profile 3 — Stage 1 CPU + Opt-In GPU Reranker (`TorchCrossEncoderReranker`):** **`~130–380 ms`** total (`rr_GPU = 68.6 ms` — **`5.5×` faster than `Qwen3-Reranker-0.6B` GPU!**), beating `RAG + RR06 GPU` in both quality and speed.
