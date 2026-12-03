# 18 — HyperRetrievalEngine (Sub-Second CPU + Decision Model) and Multi-Benchmark Reproduction Guide (`@2K / @4K / @8K`)

**Date:** 2026-12-03  
**Scope:** Reproducible build, training, and benchmarking protocol for `cr.hyper` (`HyperIndex` + `HyperRetrievalEngine` + `HyperDecisionModel` GBDT) vs `Ours_PhaseA_CPU` (`Phase A` chunk-free `mLateOn`), `RAG_SOTA_CPU` (`Qwen3-Embedding-0.6B + bm25s`), and `Hyper v2 GPU` (`Qwen3-Reranker-0.6B + 4B + Heron`).

---

## 1. Overview & Architecture

`cr.hyper` (`src/cr/hyper/`) implements a multi-view, closed-loop retrieval engine designed for large enterprise PDF corpora (20M+ tokens with multi-column tables, exact alphanumeric codes, figures, cross-references, and unanswerable queries) while achieving **sub-second pure-CPU query latency** (`553–781 ms` on 20.26M tokens).

### Five Synchronized Index Views (`HyperIndex`)

| Artifact | Purpose | Build HW | 20.26M-tok Build Time | Disk Size |
|---|---|---|---:|---:|
| `hyper.sqlite` | Lossless text + byte-exact char offsets, `PageIndex` document tree & cross-refs (`31,328`), canonical units (`116,001`), exact code postings & acronym aliases (`4,254`), structured multi-page tables (`16,038`), visual metadata (`7,872`) | CPU | `361.3 s` | `650.4 MB` |
| `graph_*.npz`, `graph_meta.json` | Hub-damped unit ↔ concept bipartite CSR graph (`196,311` concepts) for vectorized `HippoRAG 2` PPR | CPU | *(included above)* | `23.7 MB` |
| `bm25s_units/`, `bm25s_tables/` | Memory-mapped `bm25s` (`method="lucene"`) unit & year/scope-aware table indexes (replaces slow SQLite FTS5, ~300× speedup) | CPU | `26.5 s` | `~120 MB` |
| `colbert/` | `mLateOn` multi-vector embeddings + 2-bit `FastPlaid` index + `offsets_i32.npy` + `corpus_meta.npz` | GPU *(or slow CPU)* | `443.3 s` (RTX 3090) | `1,984.1 MB` |
| `DocRouterBM25F` *(RAM)* | Document-level BM25F router built in memory on engine startup | CPU | `< 1 s` | RAM |

### Sub-Second CPU Query Optimizations (`fast_cpu_mode=True`)
1. **Lock-free parallel Stage 1 (`ThreadPoolExecutor`):** executes `FastPlaid` ColBERT + `bm25s` (global & per-doc units/tables) + vectorized `HippoRAG 2` PPR concurrently while the main thread runs lightweight SQLite lookups (`PageIndex` tree, exact codes, visual captions).
2. **Zero-SQLite ColBERT mapping:** in-memory sorted `(char_start, char_end, unit_id)` arrays mapped via `np.searchsorted`, plus `DocRouterBM25F` log-prior passed into `PlaidChunkFreeIndex.search` with entropy-adaptive `n_ivf_probe` (`2` when peaked, `3` when flat) and ~2 ms AVX2 centroid prior-rescue on top-8 prior docs.
3. **Sub-2 ms GBDT Decision Model (`HyperDecisionModel`):** 41 orthogonal multi-view features scored by `HistGradientBoostingClassifier` (`src/cr/hyper/decision_model.py`) with adaptive Hop-2 gating and a calibrated query-level abstention head (`18` features).
4. **Wide CPU pool for `@4K / @8K` budgets:** `rerank_top_k=96` (zero GPU cost) prevents truncating `Dartboard` submodular selection at 8,192 tokens.

---

## 2. Prerequisites & Determinism Rules

### Environment
- Python 3.12 virtual environment (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on Linux/macOS).
- Local model artifacts materialized via `scripts/setup_models.py` (see `models/adapters/manifest.json`):
  - `models/built/colbert/` (`lightonai/mLateOn` WiSE-FT `α=0.75` + `model_int8.onnx`)
  - `models/built/reranker/` (`Horizon-Labs/multilingual-reranker-small` distilled + `model_int8.onnx`, needed only for the `decision_onnx` ablation)
  - `models/adapters/hyper_decision_model.joblib` (`96.8 KB`, SHA-256 `9d80bd8846818f191d1a3b035a877557d29df87ab8b2db4ea1a35cd26e3ce4a7`) — pre-trained strictly on `dev` and auto-discovered by evaluation scripts if `models/built/hyper_decision_model.joblib` is absent.
- All scripts set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` by default (100% offline execution).

### Reproducibility & Hygiene Invariants
1. **Strict Zero Leakage:** `HyperDecisionModel` is trained **exclusively** on the 51 `distractor_dev` documents in `data/eval/golden_v1/corpus_20m.json` (0% document and 0% issuer overlap with the 53 `gold_pool_test` documents in `golden_v1`). Every training run asserts `overlap == 0`.
2. **Zero External Tuning:** All external benchmark evaluations (`PrivacyQA`, `ContractNLI`, `QASPER`, `TechQA`, `TyDiQA-Multi`) use the exact frozen engine configuration and checkpoint from `golden_v1`/`dev`.
3. **Sequential CPU Timing:** Never run two CPU benchmarks concurrently when recording latencies (`mean / p50 / p95 ms`); CPU contention distorts `FastPlaid` and `ONNXRuntime` thread pools.
4. **Query-Time Hardware:** All CPU modes (`lexical`, `decision`, `decision_onnx`, `no_colbert`, `Ours_PhaseA_CPU`) execute **100% on CPU at query time** (zero GPU memory allocated). Offline `mLateOn` ColBERT index encoding uses GPU by default (`--device cuda`, identical to `RAG_SOTA_Stage1_CPU` and `Ours_PhaseA_CPU`) and can optionally run on CPU (`--device cpu`) on smaller corpora.

---

## 3. Step-by-Step Reproduction Commands

### Step 0 — Verify Unit Tests & Lint
```powershell
.venv\Scripts\ruff.exe check src/cr/hyper scripts/hyper_index.py scripts/eval_golden_v1.py scripts/train_decision_model.py scripts/eval_hyper_externals.py scripts/eval_phase_a_golden_v1.py scripts/eval_baselines_4k_8k.py tests/test_hyper_system.py
.venv\Scripts\python.exe -m pytest tests/test_hyper_system.py tests/test_types.py tests/test_config.py tests/test_phase_a.py tests/test_reranker_cpu.py -q
```
Expected: `All checks passed!` and `54 passed`.

### Step 1 — Validate `golden_v1` Benchmark & Compile the 20.26M-Token `HyperIndex`
```powershell
# 1. Validate frozen 120-question benchmark (0 failures, 0 warnings)
.venv\Scripts\python.exe scripts\validate_golden.py

# 2. Compile hyper.sqlite + HippoRAG 2 CSR graph + 2-bit FastPlaid ColBERT (~13.4 min total)
.venv\Scripts\python.exe scripts\hyper_index.py `
    --manifest data\eval\golden_v1\corpus_20m.json `
    --extracted-dir data\extracted `
    --out index\hyper_golden_20m `
    --build-colbert `
    --device cuda

# 3. Build memory-mapped bm25s_units/ and bm25s_tables/ (~26.5 s, pure CPU)
.venv\Scripts\python.exe scripts\hyper_index.py `
    --out index\hyper_golden_20m `
    --bm25s-only
```
*(Note: If `hyper.sqlite` is already built without ColBERT, add `--colbert-only --device cuda` instead of recompiling from scratch.)*

### Step 2 — Train `HyperDecisionModel` Cleanly on `dev` Only (Optional — Checkpoint Versioned)
A pre-trained checkpoint is versioned at `models/adapters/hyper_decision_model.joblib`. To retrain it deterministically from scratch (~5 min on CPU against the full 20.26M-token distractor corpus):
```powershell
.venv\Scripts\python.exe scripts\train_decision_model.py `
    --index-dir index\hyper_golden_20m `
    --corpus-json data\eval\golden_v1\corpus_20m.json `
    --out-model models\built\hyper_decision_model.joblib `
    --max-answerable 420 `
    --max-unanswerable 120 `
    --seed 42
```
Expected 5-fold issuer-grouped (`GroupKFold`) OOF CV on `dev` (`411` trainable queries, `120` synthetic hard unanswerables):
- Ranker: `Stage-1 R@1 37.71% → Decision GBDT 51.09%` (`+13.38 pp`), `R@5 78.59% → 83.45%`, `MRR 0.5573 → 0.6561`, `ROC-AUC = 0.9679`.
- Abstention head (`hgb_shallow`): `ROC-AUC = 0.8425`, `Unans-F1@0.45 = 64.65%`, `False-Abstain = 3.33%`.

### Step 3 — Reproduce `golden_v1` (20.26M Tokens, `@2K / @4K / @8K`, Pure CPU)
Run each mode **sequentially**:
```powershell
# A. Hyper CPU Decision (best CPU enterprise pipeline @4K/@8K, rerank_top_k=96 auto-enabled at 8K)
.venv\Scripts\python.exe scripts\eval_golden_v1.py `
    --system hyper `
    --index-dir index\hyper_golden_20m `
    --out-dir runs\golden_v1_hyper_cpu_decision_8k `
    --verifier decision `
    --fast-cpu `
    --no-heron `
    --budgets 2048 4096 8192

# B. Hyper CPU Lexical (ablation @2K/@4K/@8K)
.venv\Scripts\python.exe scripts\eval_golden_v1.py `
    --system hyper `
    --index-dir index\hyper_golden_20m `
    --out-dir runs\golden_v1_hyper_cpu_lexical_8k `
    --verifier lexical `
    --fast-cpu `
    --no-heron `
    --budgets 2048 4096 8192

# C. Hyper CPU Decision + INT8 ONNX Cross-Encoder top-16 (ablation @2K/@4K)
.venv\Scripts\python.exe scripts\eval_golden_v1.py `
    --system hyper `
    --index-dir index\hyper_golden_20m `
    --out-dir runs\golden_v1_hyper_cpu_decision_onnx16 `
    --verifier decision_onnx `
    --fast-cpu `
    --no-heron `
    --rerank-top-k 16 `
    --budgets 2048 4096

# D. Ours_PhaseA_CPU on golden_v1 20.26M tokens (reuses index/hyper_golden_20m/colbert/)
.venv\Scripts\python.exe scripts\eval_phase_a_golden_v1.py `
    --index-dir index\hyper_golden_20m `
    --out-dir runs\golden_v1_phase_a_cpu `
    --budgets 2048 4096 8192
```

*(GPU reference run, RTX 3090: `--verifier qwen4b --budgets 2048 4096` without `--fast-cpu`/`--no-heron`.)*

### Step 4 — Reproduce Standard External Benchmarks (`@4K / @8K`, Pure CPU)
Requires extracted external corpora under `data/esterno-preparato/` (prepared via `scripts/prepare_external.py` and `scripts/prepare_nonlegal_externals.py`).

```powershell
# 1. Exact @4K/@8K across all 10 standard benchmarks (13,254 queries) from saved Stage-1 pools
.venv\Scripts\python.exe scripts\eval_baselines_4k_8k.py `
    --out runs\hyper_cpu_externals\baselines_4k_8k.json

# 2. Hyper CPU Decision @4K/@8K (rerank_top_k=96) across 5 multi-domain standard benchmarks (3,262 queries)
.venv\Scripts\python.exe scripts\eval_hyper_externals.py `
    --sources privacy_qa techqa contractnli qasper tydiqa_multi `
    --modes hyper_cpu_decision `
    --budget-tokens 8192 `
    --rerank-top-k 96

# 3. Optional OOD ablations (lexical verifier & 0-GPU-indexing no_colbert)
.venv\Scripts\python.exe scripts\eval_hyper_externals.py `
    --sources privacy_qa techqa tydiqa_multi `
    --modes hyper_cpu_lexical hyper_cpu_no_colbert `
    --budget-tokens 4096
```

---

## 4. Reference Results

### 4.1 `golden_v1` — 20.26M Tokens, 190 Real Enterprise PDFs, 120 Questions

| System (Query HW) | Mean / p50 / p95 ms | `@2K` | **`@4K`** | **`@8K`** | `puntuale` @8K | `tabella` @8K (Top-1) | `codice` @8K | `figura` @8K (Page) | `multihop` @8K (Cross) | Abstention F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hyper CPU Decision` (`rk=96`, CPU)** | `781 / 769 / 1113` | `82.73%` | **`88.18%`** | **`92.73%`** | **`100%`** | **`100%` (`76%`)** | **`100%`** | `95%` (`100%`) | **`65%` (`70%`)** | `42.86%` |
| `Hyper CPU Decision` (`rk=38`, CPU) | `638 / 625 / 875` | `81.82%` | `88.18%` | — | — | `96%@4K` (`76%`) | `95%@4K` | `95%@4K` (`100%`) | `50%@4K` (`50%`) | `42.86%` |
| `Hyper CPU Lexical` (`rk=38`, CPU) | `553 / 539 / 764` | `81.82%` | `89.09%` | — | — | `96%@4K` (`56%`) | `95%@4K` | `100%@4K` (`100%`) | `50%@4K` (`50%`) | `42.86%` |
| `Hyper CPU Lexical` (`rk=96`, CPU) | `675 / 668 / 998` | `80.00%` | `83.64%` | `89.09%` | `100%` | `100%` (`56%`) | `95%` | `90%` (`95%`) | `55%` (`50%`) | `42.86%` |
| `Hyper CPU Decision+ONNX16` (CPU) | `1328 / 1336 / 1571` | `82.73%` | `85.45%` | — | — | `92%@4K` (`52%`) | `95%@4K` | `100%@4K` (`100%`) | `35%@4K` (`20%`) | `40.00%` |
| `Ours_PhaseA_CPU` (`Phase A`, CPU) | `727 / 738 / 1081` | `80.91%` | `81.82%` | `85.45%` | `100%` | `80%` (`40%`) | `95%` | `100%` (`85%`) | `50%` (`60%`) | `0.00%` |
| `Hyper v2 GPU` (`0.6B+4B+Heron`, 3090) | `12472 / — / —` | `83.64%` | `90.00%` | — | `100%@4K` | `96%@4K` (`80%`) | `95%@4K` | `95%@4K` (`100%`, BBox `50%`) | `60%@4K` (`70%`) | **`77.78%`** |

### 4.2 Standard Public Retrieval Benchmarks (`@4K / @8K`, 100% CPU at Query Time)

#### Five Multi-Domain Benchmarks (Head-to-Head, 3,262 Queries)

| Benchmark (Qs) | Domain | `RAG_SOTA_CPU` (`Qwen3-Emb-0.6B + bm25s`) | **`Ours_PhaseA_CPU`** (`p50 ms`) | **`Hyper CPU Decision` (`rk=96`, `p50 ms`)** | `Hyper CPU Lexical` (`@4K`) | `Hyper 0-GPU no_colbert` (`@4K`) |
|---|---|---:|---:|---:|---:|---:|
| **PrivacyQA** (194) | Legal Policies | **`89.69% / 95.88%`** | `86.08% / 94.33%` (`62 ms`) | `80.41% / 90.72%` (`304 ms`) | `65.46%` | `62.37%` (`66 ms`) |
| **ContractNLI** (977) | Legal NDAs | **`81.58% / 85.57%`** | `80.45% / 84.24%` (`94 ms`) | `74.31% / 78.51%` (`350 ms`) | — | — |
| **QASPER** (870) | Scientific Papers | `39.08% / 46.09%` | **`48.97% / 56.78%`** (`82 ms`) | `45.75% / 50.92%` (`236 ms`) | — | — |
| **TechQA** (601) | IT Tech Support | **`92.68% / 94.84%`** | `91.18% / 93.51%` (`197 ms`) | `90.35% / 92.01%` (`338 ms`) | `86.86%` | `83.03%` (`47 ms`) |
| **TyDiQA-Multi** (620) | FI / RU / ID | `94.68% / 97.58%` | **`97.42% / 98.55%`** (`84 ms`) | `95.81% / 98.23%` (`246 ms`) | `85.32%` | `80.00%` (`52 ms`) |
| **5-Bench Macro** | `3,262` Qs | `79.54% / 83.99%` | **`80.82% / 85.48%`** | `77.33% / 82.08%` | — | — |

#### Full 10-Benchmark Standard Suite (`13,254` Queries, `@4K / @8K`)

| Benchmark (Qs) | Domain | `RAG_SOTA_CPU` (`@4K / @8K`) | **`Ours_PhaseA_CPU` (`@4K / @8K`)** | Δ `@4K` / Δ `@8K` |
|---|---|---:|---:|---:|
| **CUAD** (4,034) | Contracts (6.5M tok) | `77.02% / 89.19%` | **`86.84% / 95.56%`** | `+9.82 / +6.37 pp` |
| **COVID-QA** (2,019) | Biomedical PMC | `84.10% / 88.41%` | **`92.08% / 93.71%`** | `+7.98 / +5.30 pp` |
| **MAUD** (1,676) | M&A Legal (13.3M tok) | `55.91% / 69.81%` | **`56.50% / 73.39%`** | `+0.59 / +3.58 pp` |
| **RepLiQA** (1,566) | 17-Topic Zero-Contam. | `99.81% / 99.81%` | **`100.00% / 100.00%`** | `+0.19 / +0.19 pp` |
| **TyDiQA-EN** (747) | Long Wiki EN | `93.98% / 98.80%` | **`96.92%`** `/ 98.53%` | `+2.94 / -0.27 pp` |
| **10-Bench Macro** | `13,254` Qs | `80.85% / 86.60%` | **`83.64% / 88.86%`** | **`+2.79 / +2.26 pp`** |

---

## 5. Honest Architectural Summary & Next Step

- **Best CPU pipeline for structured enterprise PDFs (`@4K / @8K`):** **`Hyper CPU Decision` (`rk=96`)** — **`92.73% @8K`** in `781 ms` on 20.26M tokens (`100%` punctual, `100%` tables [Top-1 `76%`], `100%` exact codes, `70%` cross-doc multi-hop). Delegate semantic-neighbor abstention (`senza_risposta`) to the downstream generator LLM rather than paying 12 s of GPU reranking.
- **Best CPU pipeline for general prose / standard benchmarks (`@4K / @8K`):** **`Ours_PhaseA_CPU`** — **`88.86% @8K`** across 10 benchmarks (`62–309 ms` CPU), beating `Qwen3-Embedding-0.6B + bm25s` by `+2.26 pp` macro (`+10.7 pp` QASPER, `+6.4 pp` CUAD, `+5.3 pp` COVID-QA).
- **Why the gap exists & how to unify both:** `HyperRetrievalEngine` currently invokes `PlaidChunkFreeIndex` without `prefix_tokens=128` and without `PhaseAConfig` (`S_Bayes` full-doc AVX2 scan), and segments prose into ~450-token units. Integrating `PhaseAConfig` as `HyperRetrievalEngine`'s ColBERT channel is the highest-ROI next step to achieve **both `~93% @8K` on enterprise PDFs and `~89% @8K` on standard prose benchmarks** inside a single sub-second CPU engine.
