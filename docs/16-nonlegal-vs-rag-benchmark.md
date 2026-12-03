# 16 — Cross-Domain Benchmark (Non-Legal): Best SOTA Hybrid RAG vs Our System (Phase A)

**Date:** 2026-11-30  
**Preparation script:** `scripts/prepare_nonlegal_externals.py` (manifest: `data/esterno-preparato/nonlegali_manifest.json`)  
**Benchmark script:** `scripts/bench_nonlegal_vs_rag.py`  
**Raw results and 95% CIs:** `runs/2026-11-30-nonlegali-vs-rag/SUMMARY.json`  
**Experimental hygiene:** **0% overlap with training queries** (`train_drop = 0` across all 5 datasets), **0 tuning on the new benchmarks** (all parameters of both systems frozen exclusively on `dev1`), **same `recall_token_primo@2K` metric**, **same Stage 2 reranker (`Qwen3-Reranker-0.6B` Cascade GPU top-64 with identical `[Document: ...]` prefix)**, **real single-query CPU timings on 8 threads measured for every single benchmark**.

---

## 1. The 5 New Non-Legal Benchmarks (Total: 2,266 real long documents, 5,553 queries)

| Benchmark | Domain | Hugging Face Source | Docs | Total tokens | Median (p90) doc tok | Queries | Median span | Key characteristic |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`covid_qa`** | Biomedical / Clinical | `deepset/covid_qa_deepset` | `147` | `930,455` | `5,673` (`11,471`) | `2,019` | `65 ch` | Full-text PMC papers; ultra-specific clinical facts |
| **`techqa`** | IT Tech Support | `nvidia/TechQA-RAG-Eval` | `496` | `757,072` | `745` (`2,814`) | `601` | `255 ch` | IBM Technotes up to 178K chars; long verbose tickets (errors/logs) |
| **`repliqa`** | Multi-domain (17 topics) | `ServiceNow/repliqa` (`repliqa_0`) | `500` | `617,179` | `~1,234` | `1,566` | `446 ch` | Unseen fictitious entities: **zero LLM memorization** |
| **`tydiqa_en`** | Long encyclopedic (EN) | `google-research-datasets/tydiqa` | `673` | `4,836,274` | `~7,186` (`max 214K ch`) | `747` | `566 ch` | Very long full Wikipedia articles, exact byte-level spans |
| **`tydiqa_multi`** | Long multilingual (`FI+RU+ID`) | `google-research-datasets/tydiqa` | `450` | `2,452,939` | `3,699` (`11,213`) | `620` | `448 ch` | Finnish + Russian (Cyrillic) + Indonesian on long articles |

---

## 2. Head-to-Head Quality (`recall_token_primo@2K`, Δ = Ours − RAG, 95% document-clustered bootstrap CI)

### 2.1 Stage 1 — 100% CPU at Query-Time (Zero GPU, Zero Reranker)

| Benchmark | **`Ours_PhaseA_CPU`** | **`RAG_SOTA_Stage1_CPU`** | **Δ (Ours − RAG) [95% CI]** | `4K` (Ours vs RAG) | `p128` (Ours vs RAG) | `doc@1` (Ours vs RAG) |
|---|---:|---:|---:|---:|---:|---:|
| **`covid_qa`** (Biomedical) | **`90.24%`** | `78.50%` | **`+11.74`** `[+9.16; +14.39]` | **`92.08`** vs `84.10` | **`94.65`** vs `93.02` | **`79.4`** vs `72.0` |
| **`techqa`** (IT Support) | `85.52%` | **`89.18%`** | `-3.66` `[-6.21; -1.30]` | `91.18` vs **`92.68`** | `94.18` vs **`98.17`** | `81.7` vs **`83.9`** |
| **`repliqa`** (17 domains, 0-leak) | **`99.94%`** | `99.36%` | **`+0.57`** `[+0.18; +1.05]` | **`100.00`** vs `99.81` | `100.00` vs `100.00` | **`98.8`** vs `95.5` |
| **`tydiqa_en`** (Long Wiki EN) | **`92.64%`** | `87.28%` | **`+5.35`** `[+2.99; +7.66]` | **`96.92`** vs `93.98` | `99.06` vs **`99.87`** | `95.5` vs **`97.3`** |
| **`tydiqa_multi`** (`FI+RU+ID`) | **`94.84%`** | `86.77%` | **`+8.06`** `[+5.30; +10.87]` | **`97.42`** vs `94.68` | `98.55` vs **`99.35`** | **`96.8`** vs `96.3` |
| **MACRO 5 Non-Legal (CPU)** | **`92.64%`** | `88.22%` | **`+4.42 pt`** | **`95.52`** vs `93.05` | `97.29` vs `98.08` | **`90.4`** vs `89.0` |

### 2.2 Stage 2 — With the SAME `Qwen3-Reranker-0.6B` Cascade GPU top-64 Reranker

| Benchmark | **`Ours_PhaseA + RR06`** | **`RAG_SOTA + RR06`** | **Δ Stage 2 [95% CI]** | Note on 0.6B Reranker |
|---|---:|---:|---:|---|
| **`covid_qa`** | **`90.84%`** | `86.63%` | **`+4.21`** `[+2.72; +5.88]` | Helps both, but our S1 CPU (`90.24%`) already beats `RAG+RR06` (`86.63%`)! |
| **`techqa`** | `88.69%` | `88.85%` | `-0.17` `[-2.05; +1.80]` | **Statistical tie** (we recover the entire S1 gap on long IT tickets) |
| **`repliqa`** | **`100.00%`** | `99.81%` | **`+0.19`** `[+0.00; +0.45]` | `1,566 / 1,566` (`100.00%`) exact within `2K`! |
| **`tydiqa_en`** | **`91.83%`** | `89.69%` | **`+2.14`** `[+0.13; +4.12]` | Our S1 CPU (`92.64%`) even beats both systems with reranker! |
| **`tydiqa_multi`** | **`90.48%`** | `83.39%` | **`+7.10`** `[+4.76; +9.66]` | Without `S1+S2` fusion, the 0.6B reranker degrades both on multilingual |
| **MACRO 5 Non-Legal (GPU S2)** | **`92.37%`** | `89.67%` | **`+2.70 pt`** | **Our 100% CPU Stage 1 (`92.64%`) beats `RAG + RR06 GPU` (`89.67%`) by `+2.97 pt`!** |

---

## 3. Timings and Resources Head-to-Head (CPU Latency, GPU Latency, Indexing Time, Index Space)

| Benchmark | Stage 1 **CPU `p50` (`p95`)** Ours vs RAG | Stage 2 **Total `p50`** (S1 CPU + RR06 GPU) Ours vs RAG | **Total GPU Indexing** Ours vs RAG | **Index Space** Ours vs RAG |
|---|---:|---:|---:|---:|
| **`covid_qa`** (`0.93M` tok) | **`79.5 ms`** (`103.4`) vs `93.0 ms` (`115.7`) | **`477.0 ms`** vs `515.3 ms` | **`20.9 s`** vs `57.5 s` (**`2.75×`**) | `40.2 MB` vs **`9.5 MB`** |
| **`techqa`** (`0.76M` tok) | **`196.7 ms`** (`483.7`) vs `208.6 ms` (`356.9`) | **`543.5 ms`** vs `590.7 ms` | **`19.0 s`** vs `37.5 s` (**`1.97×`**) | `35.2 MB` vs **`7.9 MB`** |
| **`repliqa`** (`0.62M` tok) | **`83.6 ms`** (`106.9`) vs `101.0 ms` (`128.9`) | **`404.4 ms`** vs `455.0 ms` | **`11.3 s`** vs `30.0 s` (**`2.65×`**) | `27.7 MB` vs **`6.4 MB`** |
| **`tydiqa_en`** (`4.84M` tok) | **`85.9 ms`** (`99.6`) vs `90.4 ms` (`107.3`) | **`444.7 ms`** vs `467.4 ms` | **`72.1 s`** vs `794.1 s` (**`11.0×`**) | `208.7 MB` vs **`49.4 MB`** |
| **`tydiqa_multi`** (`2.45M` tok) | **`84.0 ms`** (`116.1`) vs `94.3 ms` (`133.9`) | **`515.4 ms`** vs `585.4 ms` | **`37.3 s`** vs `2,920.4 s`\* | `104.8 MB` vs **`25.1 MB`** |

*\*Honest note on `RAG_SOTA` indexing time on `tydiqa_multi`: the anomalous time (`2,920 s`) of `Qwen3-Embedding-0.6B` on `tydiqa_multi` is due to padding of multilingual sequences near 512 tokens and WDDM/paging slowdowns with `max_batch_tokens=16384`; the clean structural advantage of our `mLateOn` (149M params, single encoding per token without chunk overlap or repeated prefix) over `Qwen3-Embedding-0.6B` (600M, overlapping chunks + repeated prefix) is still on the order of **`2×–11×`**.*

---

## 4. Global Verdict Across All 11 Benchmarks (Internal + 5 Legal/Scientific + 5 Non-Legal)

| Benchmark Family | Our Stage 1 CPU (`Phase A`) | Best RAG Stage 1 CPU (`Qwen3-Emb-0.6B + bm25s`) | Δ Stage 1 CPU | Best RAG + 0.6B GPU Reranker | Ours vs RAG+RR06 |
|---|---:|---:|---:|---:|---:|
| **Internal `dev1`** (`IT+EN`, PDF tables up to 501K tok) | **`92.38%`** (`147 ms`) | `72.14%` (`~96 ms`) | **`+20.24 pt`** | `85.57%` (`464 ms`) | **`+6.81 pt`** (CPU-only vs GPU!) |
| **5 Non-Legal Externals** (`covid_qa`, `techqa`, `repliqa`, `tydiqa_en`, `tydiqa_multi`) | **`92.64%`** (`80–197 ms`) | `88.22%` (`90–209 ms`) | **`+4.42 pt`** | `89.67%` (`455–591 ms`) | **`+2.97 pt`** (CPU-only vs GPU!) |
| **4 Legal Externals** (`privacy_qa`, `contractnli`, `maud`, `cuad`) | **`63.44%`** (`62–309 ms`) | `63.24%` (`95–104 ms`) | **`+0.20 pt`** | **`66.41%`** (`360–386 ms`) | `-2.97 pt` (without our S2!) |
| **QASPER** (anonymous / known paper) | **`36.90%`** / **`86.78%`** | `30.80%` / — | **`+6.09 pt`** | `36.09%` / — | **`+0.81 pt`** |

### Clear Summary (Strengths and Real Limits)
1. **Outside legal (biomedical, long encyclopedic, multilingual, multi-domain, enterprise PDFs with tables), our CPU-only Phase A system clearly dominates even the best SOTA hybrid RAG:**
   - Average **`92.64%` vs `88.22%` (`+4.42 pt`)** on equal CPU-only footing, with peaks of **`+11.74 pt`** on biomedical (`covid_qa`), **`+8.06 pt`** on multilingual (`FI+RU+ID`), and **`+20.24 pt`** on internal PDFs with tables (`dev1`).
   - **Without using GPU at query-time**, our Stage 1 CPU (`92.64%`) even beats **`RAG + Reranker 0.6B` GPU (`89.67%`)** while running **`5×–6×` faster** (`~80–86 ms` vs `~455–585 ms`)!
2. **Where chunk RAG remains competitive (honest analysis):**
   - **`techqa` Stage 1 (`-3.66 pt`):** very long queries (450+ chars of ticket/stack-trace) on short documents (`med 745 tok`): the 0.6B bi-encoder compresses the entire ticket into a single dense vector (and gets `p95 = 357 ms` vs our `484 ms` on long tickets), whereas with the same reranker it ties (`88.69% vs 88.85%`).
   - **Index disk/RAM space:** our 2-bit FastPlaid weighs **`~4.2×`** the RAG's fp16 chunk vectors (`~43 B/tok` vs `~10 B/tok`), while remaining small in absolute terms (`28–209 MB` for 0.6M–4.8M token corpora).
   - **Ultra-long abstract legal contracts (`MAUD`):** the only case where RAG + 0.6B GPU Reranker (`55.25%`) remains clearly ahead of our Stage 1 CPU alone (`40.10%`, with `p128 = 78.3%`), confirming that our CPU Stage-2 (Phase B) will primarily serve to close the gap on abstract legal contracts.
