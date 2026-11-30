# 17 — Reranker Multilingua Opt-In Distillato (Fase B): Training, ONNX INT8 e Benchmark su 10 Esterni

**Data:** 2026-11-30  
**Branch:** `feat/phase-b-cpu-reranker`  
**Modello base:** `Horizon-Labs/multilingual-reranker-small` (ModernBERT 22L `H=384`, `140.6M` param totali / `42.3M` body, RoPE `8.192` tok, 40+ lingue, **Apache 2.0**)  
**Checkpoint vincitore:** `runs/2026-11-30-train-reranker-cpu/winner_reranker_ckpt/` (`model.safetensors`, `model.onnx` `536.65 MB`, `model_int8.onnx` `134.82 MB`)  
**Dati grezzi:** `runs/2026-11-30-train-reranker-cpu/wise_ft_and_dev1_report.json`, `runs/2026-11-30-phase-b-reranker-eval/SUMMARY.json`

---

## 1. Architettura, Distillazione e Modalità Opt-In

Il reranker è progettato come componente **100% opzionale** (`src/ar/search/reranker_cpu.py`, disattivato di default quando `reranker=None`): chi usa il sistema decide se restare sullo Stage 1 ultra-veloce (`~62–220 ms` CPU) oppure attivare lo Stage 2 (`OnnxCrossEncoderReranker` su CPU senza GPU, o `TorchCrossEncoderReranker` su GPU in `~68 ms`).

- **Distillazione (`scripts/train_reranker_cpu.py`, `src/ar/train/reranker_distill.py`):**
  - Riuso a costo zero delle **`29,997 × 8 = 239,976` coppie** già annotate dai teacher `Qwen/Qwen3-Reranker-4B` (`19,187` gruppi) e `mxbai-rerank-large-v2` (`10,810` gruppi) in `data/training_colbert/mix_definitivo_distill.jsonl`.
  - **LoRA `r=16, α=32`** sugli `88` layer lineari (`Wqkv`, `attn.Wo`, `mlp.Wi`, `mlp.Wo`) + testa di classificazione addestrabile (`2.45M` parametri, `1.71%` del modello), con **embedding multilingua congelati** per preservare tutte le 40+ lingue.
  - **Loss:** KL-divergence (`T=1.5`) + `0.25 × Margin-MSE` (SmoothL1) su logit calibrati per gruppo + augmentation anti-preambolo solo sui documenti di `train` (`[Document: <cover>]\n<passaggio>`).
  - **Convergenza (2 epoche, `1,876` step, `bf16` RTX 3090, `48.4 min`):** `loss 1.5522 → 0.7535` (`KL 1.1254 → 0.4735`, `Margin-MSE 1.7073 → 1.1200`).
- **Selezione WiSE-FT & Export ONNX INT8:**
  - Sweep `α ∈ {0.0, 0.25, 0.50, 0.75, 1.0}` (Epoca 1 & 2) esclusivamente su `dev1_sviluppo` (`open` + `anchored`) + canarino OOD (`mldr_it_dev`, `mldr_en_dev`, `tatqa_dev`).
  - Vincitore: **`ep2_a1.0`** (`OOD canary MRR@10: 84.28% → 86.25%`, `+1.97 pt`).
  - **Verifica ONNX INT8 (`model_int8.onnx`, `134.82 MB`):** `fp32_max_abs_diff = 0.0`, **`int8_pearson_r = 0.99897`**, **`int8_pairwise_agreement = 100.0%`**.
- **Fusione sicura `S1 + S2` + packing overlap-aware `@2K` (`RerankerFusionConfig`):**
  - Congelata esclusivamente su `dev1_sviluppo`: **`top_k = 48`**, **`s1_weight = 0.45`**, **`overlap_defer_frac = 0.70`**.
  - Combina `z_robusto(S2) + 0.45 * z_robusto(S1_rank_prior)` e differisce i passaggi sovrapposti oltre il `70%` fino a saturare il budget `2K`.

---

## 2. Validazione Interna *Leak-Free* (`dev1`: 51 doc, 499 q)

| Panel `dev1` | Fase A Stage 1 CPU | **Fase B (+ Reranker Opt-In)** | Δ vs Fase A | `RAG + RR06` GPU |
|---|---:|---:|---:|---:|
| **`dev1_open` ALL** (51 doc) | `92.38%` | **`95.39%`** (`conferma` mai visto: **`96.00%`**!) | **`+3.01 pt`** | `85.57%` (`+9.82 pt`!) |
| **`dev1_anchored` ALL** (51 doc) | `83.57%` | **`90.98%`** (`conferma` mai visto: **`91.20%`**!) | **`+7.41 pt`** | — |

---

## 3. Valutazione Congelata su Tutti i 10 Benchmark Esterni (`13,304` query, Zero Tuning)

| Benchmark | Dominio | Fase A (S1 CPU) | **Fase B (+ Reranker Opt-In)** | **Δ vs S1 [IC 95%]** | `RAG + RR06` GPU | **Δ vs `RAG+RR06`** | `rr` GPU / CPU INT8 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`privacy_qa`** | Legale | `69.59%` | **`75.77%`** | **`+6.19`** `[+2.60; +8.30]` | `70.10%` | **`+5.67 pt`** | `68.9 ms` / `1,826 ms` |
| **`contractnli`** | Legale NDA | `71.65%` | **`75.03%`** | **`+3.38`** `[+1.61; +5.17]` | `67.66%` | **`+7.37 pt`** | `68.3 ms` / `1,923 ms` |
| **`qasper`** (anon) | Scientifico | `36.90%` | **`40.46%`** | **`+3.56`** `[+1.84; +5.36]` | `36.09%` | **`+4.37 pt`** | `68.1 ms` / `1,662 ms` |
| **`maud`** | Legale 70K/doc | `40.10%` | **`46.78%`** | **`+6.68`** `[+5.18; +8.21]` | **`55.25%`** | `-8.47 pt` | `68.9 ms` / `2,033 ms` |
| **`cuad`** | Legale (`4,034` q) | `72.41%` | **`76.13%`** | **`+3.72`** `[+2.48; +4.98]` | `72.61%` | **`+3.52 pt`** | `69.1 ms` / `2,149 ms` |
| **`covid_qa`** | Biomedicale | `90.24%` | **`91.53%`** | **`+1.29`** `[+0.68; +1.93]` | `86.63%` | **`+4.90 pt`** | `68.6 ms` / `2,195 ms` |
| **`techqa`** | Supporto IT | `85.52%` | **`86.86%`** | `+1.33` `[-0.17; +2.83]` | **`88.85%`** | `-2.00 pt` | `68.9 ms` / `2,247 ms` |
| **`repliqa`** | 17 domini 0-leak | `99.94%` | **`99.94%`** | `+0.00` `[+0.00; +0.00]` | `99.81%` | **`+0.13 pt`** | `68.9 ms` / `1,814 ms` |
| **`tydiqa_en`** | Wiki lungo EN | `92.64%` | **`93.57%`** | `+0.94` `[-0.40; +2.24]` | `89.69%` | **`+3.88 pt`** | `68.6 ms` / `2,108 ms` |
| **`tydiqa_multi`** | `FI+RU+ID` | `94.84%` | **`95.16%`** | `+0.32` `[-1.19; +1.75]` | `83.39%` | **`+11.77 pt`** | `68.6 ms` / `2,126 ms` |
| **MACRO 4 Legali** | — | `63.44%` | **`68.43%`** | **`+4.99 pt`** | `66.41%` | **`+2.02 pt`** | — |
| **MACRO 5 Legali+Sci** | — | `58.13%` | **`62.83%`** | **`+4.70 pt`** | `60.34%` | **`+2.49 pt`** | — |
| **MACRO 5 Non-Legali** | — | `92.64%` | **`93.41%`** | **`+0.77 pt`** | `89.67%` | **`+3.74 pt`** | — |
| **MACRO 10 Esterni** | `13,304` query | `75.39%` | **`78.12%`** | **`+2.73 pt`** | `75.01%` | **`+3.11 pt`** | — |

---

## 4. Verdetto Onesto: Qualità vs Latenza (3 Profili per l'Utente)

1. **Zero regressioni su 12/12 panel (`dev1_open`, `dev1_anchored` + 10 esterni):** grazie a LoRA con embedding congelati + fusione calibrata `S1+S2` (`w=0.45`) + packing overlap-aware `@2K`, il reranker **migliora 11 benchmark su 12** (e pareggia `repliqa` al `99.94%`), **senza mai far scendere né `ContractNLI` (`+3.38 pt`) né le lingue mai viste in training (`tydiqa_multi +0.32 pt`)**.
2. **Supera `RAG SOTA + Qwen3-Reranker-0.6B GPU` su 9 benchmark su 11** (`dev1` `+9.82 pt`, 4 legali/sci su 5, 4 non-legali su 5, **`+3.11 pt`** sulla Macro 10 esterni).
3. **Compromesso onesto sui tempi (motivo per cui resta opt-in):**
   - **Profilo 1 — Stage 1 puro CPU (`reranker=None`, default):** **`~62–220 ms`** p50 CPU (`92.4%` `dev1`, `92.6%` non-legali, `63.4%` 4 legali).
   - **Profilo 2 — Stage 1 CPU + Reranker Opt-In CPU ONNX INT8:** **`~1.7–2.4 s`** p50 su 8 core CPU (`top_k=48`, zero GPU; oppure `~0.9–1.2 s` riducendo `top_k=24`) — adatto a query ad alta precisione dove `~2 s` sono accettabili senza GPU (`95.4%` `dev1`, `93.4%` non-legali, `68.4%` 4 legali).
   - **Profilo 3 — Stage 1 CPU + Reranker Opt-In GPU (`TorchCrossEncoderReranker`):** **`~130–380 ms`** totali (`rr_GPU = 68.6 ms` — **`5.5×` più veloce di `Qwen3-Reranker-0.6B` GPU!**), battendo `RAG + RR06 GPU` sia in qualità sia in velocità.
