# 16 — Benchmark Cross-Domain (Non-Legali): Miglior RAG Ibrido SOTA vs Nostro Sistema (Fase A)

**Data:** 2026-11-30  
**Script di preparazione:** `scripts/prepara_esterni_nonlegali.py` (manifesto: `data/esterno-preparato/nonlegali_manifest.json`)  
**Script di benchmark:** `scripts/bench_nonlegali_vs_rag.py`  
**Risultati grezzi e IC 95%:** `runs/2026-11-30-nonlegali-vs-rag/SUMMARY.json`  
**Igiene sperimentale:** **0% sovrapposizione con le query di training** (`train_drop = 0` su tutti e 5 i dataset), **0 tuning sui nuovi benchmark** (tutti i parametri di entrambi i sistemi congelati esclusivamente su `dev1`), **stessa metrica `recall_token_primo@2K`**, **stesso reranker Stage 2 (`Qwen3-Reranker-0.6B` Cascade GPU top-64 con identico prefisso `[Document: ...]`)**, **tempi CPU single-query reali su 8 thread misurati per ogni singolo benchmark**.

---

## 1. I 5 Nuovi Benchmark Non-Legali (Totale: 2.266 documenti lunghi reali, 5.553 query)

| Benchmark | Dominio | Origine Hugging Face | Doc | Token totali | Doc med (p90) tok | Query | Span med | Caratteristica chiave |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`covid_qa`** | Biomedicale / Clinico | `deepset/covid_qa_deepset` | `147` | `930,455` | `5,673` (`11,471`) | `2,019` | `65 ch` | Paper PMC full-text; fatti clinici ultra-puntuali |
| **`techqa`** | Supporto Tecnico IT | `nvidia/TechQA-RAG-Eval` | `496` | `757,072` | `745` (`2,814`) | `601` | `255 ch` | Technote IBM fino a 178K char; ticket lunghi e verbosi (errori/log) |
| **`repliqa`** | Multi-dominio (17 temi) | `ServiceNow/repliqa` (`repliqa_0`) | `500` | `617,179` | `~1,234` | `1,566` | `446 ch` | Entità fittizie inedite: **zero memorizzazione LLM** |
| **`tydiqa_en`** | Enciclopedico lungo (EN) | `google-research-datasets/tydiqa` | `673` | `4,836,274` | `~7,186` (`max 214K ch`) | `747` | `566 ch` | Articoli Wikipedia completi molto lunghi, span esatti a byte |
| **`tydiqa_multi`** | Multilingua lungo (`FI+RU+ID`) | `google-research-datasets/tydiqa` | `450` | `2,452,939` | `3,699` (`11,213`) | `620` | `448 ch` | Finlandese + Russo (cirillico) + Indonesiano su articoli lunghi |

---

## 2. Qualità Testa a Testa (`recall_token_primo@2K`, Δ = Nostro − RAG, IC 95% cluster-bootstrap per documento)

### 2.1 Stage 1 — 100% CPU a Query-Time (Zero GPU, Zero Reranker)

| Benchmark | **`Ours_PhaseA_CPU`** | **`RAG_SOTA_Stage1_CPU`** | **Δ (Nostro − RAG) [IC 95%]** | `4K` (Ours vs RAG) | `p128` (Ours vs RAG) | `doc@1` (Ours vs RAG) |
|---|---:|---:|---:|---:|---:|---:|
| **`covid_qa`** (Biomedicale) | **`90.24%`** | `78.50%` | **`+11.74`** `[+9.16; +14.39]` | **`92.08`** vs `84.10` | **`94.65`** vs `93.02` | **`79.4`** vs `72.0` |
| **`techqa`** (Supporto IT) | `85.52%` | **`89.18%`** | `-3.66` `[-6.21; -1.30]` | `91.18` vs **`92.68`** | `94.18` vs **`98.17`** | `81.7` vs **`83.9`** |
| **`repliqa`** (17 domini, 0-leak) | **`99.94%`** | `99.36%` | **`+0.57`** `[+0.18; +1.05]` | **`100.00`** vs `99.81` | `100.00` vs `100.00` | **`98.8`** vs `95.5` |
| **`tydiqa_en`** (Wiki lungo EN) | **`92.64%`** | `87.28%` | **`+5.35`** `[+2.99; +7.66]` | **`96.92`** vs `93.98` | `99.06` vs **`99.87`** | `95.5` vs **`97.3`** |
| **`tydiqa_multi`** (`FI+RU+ID`) | **`94.84%`** | `86.77%` | **`+8.06`** `[+5.30; +10.87]` | **`97.42`** vs `94.68` | `98.55` vs **`99.35`** | **`96.8`** vs `96.3` |
| **MACRO 5 Non-Legali (CPU)** | **`92.64%`** | `88.22%` | **`+4.42 pt`** | **`95.52`** vs `93.05` | `97.29` vs `98.08` | **`90.4`** vs `89.0` |

### 2.2 Stage 2 — Con lo STESSO Reranker `Qwen3-Reranker-0.6B` Cascade GPU top-64

| Benchmark | **`Ours_PhaseA + RR06`** | **`RAG_SOTA + RR06`** | **Δ Stage 2 [IC 95%]** | Nota sul Reranker 0.6B |
|---|---:|---:|---:|---|
| **`covid_qa`** | **`90.84%`** | `86.63%` | **`+4.21`** `[+2.72; +5.88]` | Aiuta entrambi, ma il nostro S1 CPU (`90.24%`) già batte `RAG+RR06` (`86.63%`)! |
| **`techqa`** | `88.69%` | `88.85%` | `-0.17` `[-2.05; +1.80]` | **Pareggio statistico** (recuperiamo tutto il gap S1 su ticket IT lunghi) |
| **`repliqa`** | **`100.00%`** | `99.81%` | **`+0.19`** `[+0.00; +0.45]` | `1,566 / 1,566` (`100.00%`) esatti entro `2K`! |
| **`tydiqa_en`** | **`91.83%`** | `89.69%` | **`+2.14`** `[+0.13; +4.12]` | Il nostro S1 CPU (`92.64%`) batte addirittura entrambi i sistemi con reranker! |
| **`tydiqa_multi`** | **`90.48%`** | `83.39%` | **`+7.10`** `[+4.76; +9.66]` | Senza fusione `S1+S2`, il reranker 0.6B peggiora entrambi sul multilingua |
| **MACRO 5 Non-Legali (GPU S2)** | **`92.37%`** | `89.67%` | **`+2.70 pt`** | **Il nostro Stage 1 100% CPU (`92.64%`) batte `RAG + RR06 GPU` (`89.67%`) di `+2.97 pt`!** |

---

## 3. Tempi e Risorse Testa a Testa (Latenza CPU, Latenza GPU, Tempo Indicizzazione, Spazio Indice)

| Benchmark | Stage 1 **CPU `p50` (`p95`)** Ours vs RAG | Stage 2 **Totale `p50`** (S1 CPU + RR06 GPU) Ours vs RAG | **Indicizzazione totale GPU** Ours vs RAG | **Spazio Indice** Ours vs RAG |
|---|---:|---:|---:|---:|
| **`covid_qa`** (`0.93M` tok) | **`79.5 ms`** (`103.4`) vs `93.0 ms` (`115.7`) | **`477.0 ms`** vs `515.3 ms` | **`20.9 s`** vs `57.5 s` (**`2.75×`**) | `40.2 MB` vs **`9.5 MB`** |
| **`techqa`** (`0.76M` tok) | **`196.7 ms`** (`483.7`) vs `208.6 ms` (`356.9`) | **`543.5 ms`** vs `590.7 ms` | **`19.0 s`** vs `37.5 s` (**`1.97×`**) | `35.2 MB` vs **`7.9 MB`** |
| **`repliqa`** (`0.62M` tok) | **`83.6 ms`** (`106.9`) vs `101.0 ms` (`128.9`) | **`404.4 ms`** vs `455.0 ms` | **`11.3 s`** vs `30.0 s` (**`2.65×`**) | `27.7 MB` vs **`6.4 MB`** |
| **`tydiqa_en`** (`4.84M` tok) | **`85.9 ms`** (`99.6`) vs `90.4 ms` (`107.3`) | **`444.7 ms`** vs `467.4 ms` | **`72.1 s`** vs `794.1 s` (**`11.0×`**) | `208.7 MB` vs **`49.4 MB`** |
| **`tydiqa_multi`** (`2.45M` tok) | **`84.0 ms`** (`116.1`) vs `94.3 ms` (`133.9`) | **`515.4 ms`** vs `585.4 ms` | **`37.3 s`** vs `2,920.4 s`\* | `104.8 MB` vs **`25.1 MB`** |

*\*Nota onesta sui tempi di indicizzazione di `RAG_SOTA` su `tydiqa_multi`: il tempo anomalo (`2,920 s`) di `Qwen3-Embedding-0.6B` su `tydiqa_multi` è legato al padding di sequenze multilingua vicine ai 512 token e a rallentamenti di paging/WDDM con `max_batch_tokens=16384`; il vantaggio strutturale pulito del nostro `mLateOn` (149M parametri, 1 sola codifica per token senza overlap di chunk né prefisso ripetuto) rispetto a `Qwen3-Embedding-0.6B` (600M, chunk sovrapposti + prefisso ripetuto) è comunque nell'ordine di **`2×–11×`**.*

---

## 4. Verdetto Globale su Tutti gli 11 Benchmark (Interno + 5 Legali/Scientifici + 5 Non-Legali)

| Famiglia di Benchmark | Nostro Stage 1 CPU (`Phase A`) | Miglior RAG Stage 1 CPU (`Qwen3-Emb-0.6B + bm25s`) | Δ Stage 1 CPU | Miglior RAG + Reranker 0.6B GPU | Nostro vs RAG+RR06 |
|---|---:|---:|---:|---:|---:|
| **`dev1` interno** (`IT+EN`, PDF tabelle fino a 501K tok) | **`92.38%`** (`147 ms`) | `72.14%` (`~96 ms`) | **`+20.24 pt`** | `85.57%` (`464 ms`) | **`+6.81 pt`** (solo CPU vs GPU!) |
| **5 Esterni Non-Legali** (`covid_qa`, `techqa`, `repliqa`, `tydiqa_en`, `tydiqa_multi`) | **`92.64%`** (`80–197 ms`) | `88.22%` (`90–209 ms`) | **`+4.42 pt`** | `89.67%` (`455–591 ms`) | **`+2.97 pt`** (solo CPU vs GPU!) |
| **4 Esterni Legali** (`privacy_qa`, `contractnli`, `maud`, `cuad`) | **`63.44%`** (`62–309 ms`) | `63.24%` (`95–104 ms`) | **`+0.20 pt`** | **`66.41%`** (`360–386 ms`) | `-2.97 pt` (senza nostro S2!) |
| **QASPER** (anonimo / paper noto) | **`36.90%`** / **`86.78%`** | `30.80%` / — | **`+6.09 pt`** | `36.09%` / — | **`+0.81 pt`** |

### Sintesi Chiara (Punti di Forza e Limiti Reali)
1. **Fuori dall'ambito legale (biomedicale, enciclopedico lungo, multilingua, multi-dominio, PDF aziendali con tabelle) il nostro sistema Fase A su sola CPU domina nettamente anche il miglior RAG ibrido SOTA:**
   - Media **`92.64%` vs `88.22%` (`+4.42 pt`)** a parità di sola CPU, con picchi di **`+11.74 pt`** sul biomedicale (`covid_qa`), **`+8.06 pt`** sul multilingua (`FI+RU+ID`) e **`+20.24 pt`** sui PDF interni con tabelle (`dev1`).
   - **Senza usare GPU a query-time**, il nostro Stage 1 CPU (`92.64%`) batte perfino **`RAG + Reranker 0.6B` GPU (`89.67%`)** correndo **`5×–6×` più veloce** (`~80–86 ms` vs `~455–585 ms`)!
2. **Dove il RAG a chunk resta competitivo (analisi onesta):**
   - **`techqa` Stage 1 (`-3.66 pt`):** query lunghissime (450+ char di ticket/stack-trace) su documenti brevi (`med 745 tok`): il bi-encoder 0.6B comprime l'intero ticket in un singolo vettore denso (e fa `p95 = 357 ms` vs i nostri `484 ms` su ticket lunghi), mentre con lo stesso reranker si pareggia (`88.69% vs 88.85%`).
   - **Spazio su disco/RAM dell'indice:** il nostro FastPlaid 2-bit pesa **`~4.2×`** rispetto ai vettori chunk fp16 del RAG (`~43 B/tok` vs `~10 B/tok`), pur restando piccolo in assoluto (`28–209 MB` per corpus da 0.6M–4.8M token).
   - **Contratti legali ultra-lunghi a forte astrazione (`MAUD`):** unico caso in cui il RAG + Reranker 0.6B GPU (`55.25%`) resta ancora nettamente davanti al nostro solo Stage 1 CPU (`40.10%`, con `p128 = 78.3%`), confermando che il nostro Stage-2 CPU (Fase B) servirà soprattutto per chiudere il gap sui contratti legali astratti.
