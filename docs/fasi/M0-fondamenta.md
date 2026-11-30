# M0 · Fondamenta (S1–S3)

**Obiettivo**: tutto ciò che serve per misurare prima di costruire. Comprende l'ambiente verificato, il backbone che gira troncato a L, l'estrazione dei PDF, il set di valutazione, le baseline e le decisioni aperte chiuse.

**Esce con**: un set reale di 280 domande, i numeri delle baseline, i margini di pareggio, le soglie di G5, il report delle verifiche V1–V13 e le norme degli hidden state ai layer 8–16.

**Dipende da**: niente. **Sblocca**: M1 (S4 può iniziare dopo S1).

---

## S1 · Ambiente, verifiche tecniche, estrazione

### M0-S1-T1 · Scheletro del repository

- Crea la struttura di [01-architettura-e-repository.md](../01-architettura-e-repository.md#struttura-del-repository), con `pyproject.toml`, `pytest`, `ruff` e `.gitignore` per `data/`, `index/` e `runs/`.
- Crea `ar/types.py` con i dataclass condivisi e `ar/config.py` con il caricamento delle YAML di default.
- **Accettazione**: `pytest -q` passa; `python -c "import ar; ar.config.load('configs')"` stampa la config risolta.

### Verifiche tecniche V1–V13

Ogni verifica produce una sezione in `runs/<data>-verifiche/REPORT.md`, con il comando eseguito, l'esito e i numeri. Finché una verifica non è chiusa, i dettagli corrispondenti nella guida restano "da verificare".

| ID | Cosa si verifica | Test che la chiude |
| --- | --- | --- |
| V1 | Classe Hugging Face di Qwen3.5-0.8B, versione minima di `transformers`, percorso dell'attributo dei decoder layer, separazione tra modello linguistico e torre visiva | Caricamento, `print(model)`, forward solo testo; il percorso dei layer va scritto in `configs/backbone.yaml` | → **CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md`: `Qwen3_5ForCausalLM` (`AutoModelForCausalLM`), `model.layers`, transformers >= 5.12, torri separate
| V2 | Quali layer sono di attenzione piena: il piano li indica come 4, 8, 12, 16, 20, 24 contati da 1 | Lettura del campo della config che descrive il tipo di layer; un test confronta la lista con il piano | → **CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md`: `text_config.layer_types` = 4, 8, 12, 16, 20, 24 contati da 1 (coincide)
| V3 | Struttura dell'attenzione: norme su q e k, RoPE (parziale o no), gate di output, mappa GQA da 8 teste Q a 2 teste KV, head_dim 256 | Ricalcolo a mano dell'attenzione delle ultime n_q righe; deve coincidere con l'output eager del modulo (tolleranza 1e-2 in bf16) | → **CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md`: GQA 8Q/2KV, head_dim 256, RoPE parziale 25%, gate di output presente, RMSNorm (1 + w); test numerico verde
| V4 | Kernel veloci di Gated DeltaNet (pacchetti e se sono necessari) | Forward di 32K token con e senza i kernel; si registrano tempo e messaggi di fallback | → **APERTA, fallback registrato** in `runs/2026-11-23-verifiche/REPORT.md` + `kernel.json`: `flash-linear-attention` e `causal_conv1d` non si compilano su Windows (CUDA 13.0 contro i binari torch cu128); transformers usa l'**implementazione PyTorch di riferimento** (12.800 token/s a L = 12 con sdpa su un forward da 50K token)
| V5 | FlashAttention 2 su sm_86 con il modello; memoria a 262K token fino a L | Forward di 262.144 token fino a L = 16 senza OOM; si registra il picco di memoria video | → **FALLITA a 262K, azione registrata** in `runs/2026-11-23-verifiche/REPORT.md` e `runs/2026-11-23-throughput-encode/`: `flash-attn` non si installa (CUDA 13.0 contro torch cu128) e **il backend FLASH di sdpa non esiste con head_dim 256 su sm_86** (restano EFFICIENT e MATH). Scoperta: HF chiama sdpa con `enable_gqa=True` e torch ripiega su MATH, O(n²) (16K a L = 16 già in OOM); `ar.model.backbone.sdpa_senza_gqa_nativo` espande le KV e passa al backend efficient, memoria lineare (~0,115 MiB/token, picco 16,6 GiB a 128K). **Forward unico: massimo 131.072 token; 262.144 → OutOfMemoryError** sotto il tetto del 90% della VRAM. Azione: i 262K si fanno a blocchi con cache (M1-S4-T2) o con `fla` + `flash-attn` su Linux/WSL2 |
| V6 | `torch._int_mm`: vincoli di forma e throughput sulla 3090 | Benchmark che riporta i TOPS misurati, da confrontare con i ~284 teorici citati a memoria | → **CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md`: `torch._int_mm` 8192³ = **61,6 TOPS**, fp16 = **64,0 TFLOPS** (rapporto 0,96x, ~22% dei ~284 teorici) → **l'indicizzatore int8 non conviene**, si usa fp16/bf16 (docs/05)
| V7 | `tl.dot` int8 con accumulo int32 in Triton su sm_86 | Kernel minimo uguale a `torch._int_mm` su matrici casuali | → **APERTA, via libera registrato**: `triton-windows 3.9.0` compila e gira su Windows (kernel con interi verificato uguale a torch); il matmul `tl.dot` int8 si misura in M4-S10-T1
| V8 | Larghezza e generazione del link PCIe dopo il cambio di scheda madre | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` sotto carico, più una copia host → device di 1 GB da memoria pinned (GB/s) | → **APERTA, baseline registrato**: link gen 4 x16 (max 4 x16); copia pinned da 1 GiB a **10,2 GiB/s** a GPU libera e 4,1 GiB/s con la GPU occupata. Si rifa` dopo il cambio di scheda madre
| V9 | `bm25s` con stemming italiano | Indice di 1.000 blocchi; "rimborsi" trova "rimborso" | → **CHIUSA** in `runs/2026-11-23-verifiche/REPORT.md` + `bm25.json`: 1.000 blocchi reali indicizzati con bm25s 0.3.16 + Stemmer(italian); "rimborsi" trova il blocco con "rimborso" in **posizione 0** con lo stemmer, in posizione 1 senza (solo parole di contesto)
| V10 | jina-embeddings-v3: licenza, embedding per token prima del pooling, adapter `retrieval.passage`, contesto di 8.192 token | Late chunking su un documento da 6K token: un vettore per blocco; la licenza va annotata nel report | → **CHIUSA** in `runs/2026-11-23-embeddings/REPORT.md`: con transformers 4.46.3 in `envs/tf4` (`PYTHONPATH=envs/tf4 HF_HUB_OFFLINE=1`; con transformers 5.24 la remote code non gira, `all_tied_weights_keys`). Forward del documento intero con **adapter `retrieval.passage` applicato** (adapter_mask + prefisso di task; cosine 0,69 con/senza adapter), 7.360 token XLM-R entro 8.192, **64 vettori per 64 blocchi** (span per caratteri, prima del pooling), 7 query su 8 con il blocco atteso nei primi 3. `encode(output_value='token_embeddings')` non è implementato nel remote code. **Licenza cc-by-nc-4.0**: da annotare nel prodotto |
| V11 | PyLate con GTE-ModernColBERT | Indicizzazione e ricerca su 100 chunk | → **CHIUSA** in `runs/2026-11-23-embeddings/REPORT.md`: 100 chunk reali indicizzati con `pylate.models.ColBERT` + GTE-ModernColBERT in 35,6 s (CPU), token embedding `[85, 128]`, ricerca MaxSim (pylate 1.6 non espone `.score`: MaxSim a mano), **esempio noto in cima a 5/5 query**. **Rifatta su GPU**: 100 chunk indicizzati in 4,0 s, 5/5 query ok
| V12 | Qwen3-Embedding-0.6B e Qwen3-Reranker-0.6B: prompt e istruzioni corretti | Ricerca e rerank su 100 chunk, con un esempio noto in cima | → **CHIUSA** in `runs/2026-11-23-embeddings/REPORT.md`: Qwen3-Embedding-0.6B (ultimo token, L2) → **esempio noto in posizione 0** su 100 chunk; Qwen3-Reranker-0.6B con logit di `yes`/`no` (token 9693/2152) → **in cima dopo il rerank**; prompt nel record (`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: …`, passaggi senza istruzione); 355 s su CPU; **rifatta su GPU: 6,1 s**, stesso esito
| V13 | Input visivo di Qwen3.5: processor, token visivi per pagina alla risoluzione scelta, corrispondenza tra token visivi e regioni della pagina | Una pagina: il conteggio dei token va confrontato con i 1.280–1.792 attesi; si salva la mappa dei patch | → **CHIUSA** in `runs/2026-11-23-visivo/REPORT.md`: processor `Qwen3VLProcessor`, patch 16, merge 2; **120 dpi → 1.364 token/pagina** (attesi 1.280–1.792; 96 dpi 875, 150 dpi 2.145), mappa dei patch salvata (`patch_map.json` + PNG con la griglia). Richiede `torchvision` (installato 0.26.0+cu128)

- **Accettazione**: il report copre V1–V13. Ogni verifica fallita ha un'azione: un'alternativa o un aggiornamento della guida.

### M0-S1-T2 · Backbone troncato

- Implementa `Backbone.__init__`, `encode` e `full_attention_layers`. Il troncamento scarta i layer dopo L e la LM head.
- **Accettazione**:
  - Su un input di 2K token, l'output di `encode` coincide con `hidden_states[L]` del modello intero (`output_hidden_states=True`), con tolleranza bf16.
  - Si registra il throughput in token/s a 8K, 32K, 128K e 262K token per L ∈ {8, 12, 16}.

- **Stato: FATTO in parte.** `encode` coincide con `hidden_states[12]` sul modello reale
  (test `pytest -m slow`, `runs/2026-11-23-verifiche/`); **copia troncata salvata in locale**:
  `resources/troncati/qwen-qwen3-5-0-8b-L{8,12,16}-bfloat16.pt` (802/960/1.119 MiB,
  `scripts/salva_troncati.py`, caricamento offline con `Backbone.da_copia`).
  **Throughput misurato** a 8K/32K/128K/262K per L ∈ {8,12,16} con sdpa ed eager
  (`runs/2026-11-23-throughput-encode/`, 2026-11-23): sdpa **38.654 / 24.974 / 18.741 token/s a 8K**
  (L = 8/12/16), 26.792 / 17.442 / 13.041 a 32K, 13.959 / 9.428 / 7.127 a 128K (picco 15,7-16,6 GiB);
  eager 32.540 / 20.999 / 15.731 a 8K ma **OutOfMemory a 32K** (e non fattibile a ≥ 128K);
  **262K: OutOfMemory per sdpa a ogni L** (vedi V5). Il picco di memoria ora è per misura
  (`Backbone.throughput` azzera il contatore) e il bench ha un tetto al 90% della VRAM (fail-fast).
  Parte del criterio ("a 262K") resta quindi **non soddisfatta in un forward unico**, con azione in V5.

### M0-S1-T3 · Estrazione di testo e layout

- `ar.ingest.extract`: testo in ordine di lettura e bbox per parola con PyMuPDF; blocchi dal tuo modello di layout tramite l'interfaccia `LayoutModel.predict(page)`.
- Marcatori di pagina nel testo; offset di carattere per ogni blocco.
- Script `scripts/show_blocks.py`, che renderizza una pagina con i riquadri dei blocchi, per il controllo visivo.
- **Accettazione**:
  - Su 5 PDF diversi (uno con tabelle e uno con figure), `blocks.parquet` è valido.
  - Il testo di ogni blocco, letto con `char_start:char_end`, corrisponde al contenuto del riquadro (controllo visivo su 3 pagine per PDF).

- **Stato: FATTO** (`ar/ingest/extract.py`, `scripts/extract_corpus.py`, `scripts/show_blocks.py`).
  Corpus di sviluppo = 31 PDF Wikipedia (`data/raw/wikipedia/`, 1.032 pagine): **10.850 blocchi,
  31/31 documenti validi**, 1.330.415 token, tabelle (`table` + `table_row`) e figure rilevate,
  offset di carattere non sovrapposti, `text[char_start:char_end]` = testo del riquadro
  (`runs/2026-11-23-estrazione/REPORT.md`). Il modello di layout dell'utente si aggancia
  a `LayoutModel.predict(page)`; `PyMuPdfLayout` e` l'implementazione di partenza.
  Test: `tests/test_extract.py` (PDF sintetici a due colonne, tabella, figura + corpus).

### M0-S1-T4 · Norme degli hidden state

- Su 1M token del corpus misura ‖h‖ ai layer 8, 12 e 16 per categoria di token: BOS, primo token del documento, `.`, `\n`, punteggiatura, stopword, altri.
- **Accettazione**: in `runs/.../norms.md` ci sono:
  - i percentili 50/99/99,9 per categoria e layer;
  - la quota di token sopra il 99,9° percentile e le loro categorie.

  Il report decide il default di `index.exclude` per M2.

- **Stato: FATTO** (`bench/norme_hidden_state.py`, 1.000.000 token × L ∈ {8, 12, 16}).
  Mediana della norma **1,979 / 2,102 / 3,80**; token sotto 0,5·mediana **0,0%** a tutti e tre
  i layer; 0,1% dei token sopra il 99,9° percentile (categoria: `altro`, `primo token`,
  `stopword`, `punteggiatura`; la categoria `newline` e` vuota perche` il tokenizer Qwen non
  emette token di solo newline). Codifica: 1M token in 33-58 s (19.200 token/s a L = 8,
  chunk 2.048, picco 1,4 GiB). **Decisione: `index.exclude` si applica solo alle query**,
  perche` sul corpus l'arbitrato sulla norma non esclude nulla
  (`runs/2026-11-23-norme-hidden-state/REPORT.md` e `norms.md`).

---

### Coda GPU (la finestra sulla 3090 si usa cosi`)

Preparazione **gia` fatta senza GPU** (`scripts/prepara_coda.py`, record
`runs/<data>-prepara-coda/`): fixture `data/fixtures/` (100 chunk reali, documento da
7.421 token con gli intervalli dei blocchi, 8 query con blocco atteso), prefetch in cache
HF dei pesi di V10/V11/V12 con licenze annotate.

**Coda eseguita il 2026-11-23** (GPU libera): `visivo`, `bm25`, `kernel`, `norme` (chunk 8K: 1M token in
39-81 s a seconda di L, picco ≤ 6,3 GiB) ok; `embeddings` ha chiuso V11 e V12 su GPU, V10 si chiude solo con
transformers 4.x (`envs/tf4`, non versionata). Il job `throughput` ha trovato che il gate sulla VRAM libera
nascondeva il tentativo a 262K (il desktop occupa ~3 GiB): ora il gate è solo `--min-free-gib` e il
limite lo impone il tetto al 90%.

Nella finestra libera, un solo comando:

```
python scripts/run_coda.py            # coda completa, con gate sulla VRAM libera
python scripts/run_coda.py --solo throughput,kernel
```

| job | cosa chiude | soglia VRAM |
| --- | --- | --- |
| `throughput` | tabella 8K/32K/128K/262K per L ∈ {8,12,16} (sdpa **e** eager) + **V5** (262.144 token a L = 16, picco di memoria) | 20 GiB liberi |
| `kernel` | V4, V5, V6, V7, V8 (confronti sdpa/eager, TOPS int8, PCIe sotto carico) | 8 GiB |
| `embeddings` | V10, V11, V12 | 6 GiB |
| `norme` | T4 con chunk 8.192 (tempo e memoria per 1M di token) | 12 GiB |
| `visivo` | V13 (gia` chiusa; rigira su CPU) | 0 |
| `bm25` | V9 (gia` chiusa; rigira su CPU) | 0 |

Esce **0** se tutto gira, **3** se alcune righe sono state rinviate per VRAM (si rilegge il
`runs/<data>-coda-gpu/REPORT.md`), **1** se un job e` fallito. Ogni job continua ad avere il
suo record in `runs/` con `config.yaml` e `meta.json`.

---

## Decisioni chiuse in anticipo (anticipa M0-S5-T3)

Ogni decisione ha il numero nel record citato; la guida viene aggiornata qui, non nei default sparsi (docs/05).

| Decisione | Esito | Numero / record |
| --- | --- | --- |
| Indicizzatore int8 o fp16 (M4-S10-T1) | **fp16/bf16**: int8 non da` guadagno | `torch._int_mm` 61,6 TOPS vs fp16 64,0 TFLOPS (0,96x), `runs/2026-11-23-verifiche/` |
| `index.exclude` per il corpus (M2-S7-T4) | **solo le query**: sull'astratto non esclude nulla | 0,0% dei token sotto 0,5·mediana a L = 8/12/16, `runs/2026-11-23-norme-hidden-state/` |
| `attn_implementation` | **sdpa** con KV espanse (`sdpa_senza_gqa_nativo`); eager solo fino a 8K | sdpa 25.419 vs eager 21.355 token/s a 8.192 token (L = 12), picco 1,9 contro 6,4 GiB; eager OOM a 32K, `runs/2026-11-23-verifiche/` e `throughput-encode/` |
| Modello di layout (M0-S1-T3) | **`PyMuPdfLayout`** (geometria PyMuPDF) come base, modello dell'utente dietro `LayoutModel.predict(page)` | 10.850 blocchi su 1.032 pagine, 31/31 validi, `runs/2026-11-23-estrazione/` |
| `doc_id` dei documenti | SHA-256 dei byte del PDF, primi 16 caratteri (docs/02) | `ar.ingest.extract.doc_id_per_path`, 31/31 pari al manifest |
| Layer L di partenza | **12** (3 layer di attenzione piena: 3, 7, 11) | V2 e `configs/backbone.yaml`; encode = `hidden_states[12]` |

## S2 · Set di valutazione e metriche

### M0-S2-T1 · Linee guida di annotazione

- `data/eval/LINEE_GUIDA.md`: cos'è uno span minimo, come si annota una tabella (cella o riga), una figura (pagina e bbox), un multi-hop (tutti gli span, in ordine); domande in italiano naturale; niente domande copiate dal testo.
- **Accettazione**: 20 domande pilota annotate; le linee guida sono riviste dopo il pilota.

### M0-S2-T2 · Strumento di annotazione

- Un'app minima (Streamlit o Gradio) che mostra la pagina e il testo estratto. Selezionando il testo registra `char_start`/`char_end`; per le figure si traccia la bbox. L'app scrive `real.jsonl` nel formato di [02-formati-dati.md](../02-formati-dati.md#set-di-valutazione).
- **Accettazione**: il validatore del formato passa su tutte le righe scritte dall'app.

### M0-S2-T3 · Inventario e split per documento

- `data/splits/documents.csv` con split 80/10/10, stratificato per tipo di documento e lingua; `doc_id` = SHA-256 del PDF.
- **Accettazione**: un test verifica che gli split siano disgiunti e stabili, cioè che rieseguendo lo script si ottenga lo stesso risultato.
- **Stato (2026-11-24)**: fatto. `scripts/prepara_dataset.py` → `data/splits/documents.csv` e `dataset.json`. L'unità di split è il **gruppo** (emittente normalizzata + quasi-duplicati MinHash, `ar.data.dedup`), non il singolo documento: un'emittente sta in un solo insieme. Ruoli: `principale` (80/10/10 stratificato per tipo e lingua rilevata), `controllo_facile` (contratti CUAD: restano in `train` come distrattori, mai in dev/test né nella sintesi), `fuori_ambito` (lingua diversa da it/en) e `duplicato` (copie con Jaccard ≥ 0,9) con split `escluso`. Test: `tests/test_splits.py` (gruppi mai divisi, risultato indipendente dall'ordine dei file, ruoli fuori da dev/test).
- **Default reversibili** (scelti senza risposta dell'utente, registrati in `dataset.json`): CUAD come controllo facile, spagnolo fuori ambito, documenti lunghi da segmentare a 120.000 token (il massimo forward misurato in V5 senza kernel è 131.072 a L = 16; 262.144 va in OOM), tipo `presentazione_investitori` "sottile" (24 documenti, 12 emittenti, sotto il minimo di 25).
- **Aggiungere documenti senza rompere gli split (2026-11-24)**: `prepara_dataset.py` **congela** `documents.csv` esistente (`ar.data.splits.gruppi_congelati`): ogni documento già assegnato resta dov'è (controllo `verifica_congelati` prima di sostituire il file; copia `.bak`), i gruppi nuovi riequilibrano il 80/10/10, un documento nuovo che unirebbe gruppi di split diversi è escluso (`ponte`), un gruppo dev/test già a 3 documenti non ne accoglie altri (`oltre_tetto`) e tra due copie esce la nuova (`copie_da_escludere`). `--ricalcola` ignora il congelamento ed è da evitare. Test in `tests/test_splits.py`.

### M0-S2-T4 · Prima metà del set reale

- Circa 140 domande sui documenti `test`, distribuite tra i tipi in proporzione al totale (120/80/40/40).
- **Accettazione**: 140 righe valide e conteggi per tipo nel report.

### M0-S2-T5 · Libreria di valutazione

- `ar.eval.metrics` (recall a budget con troncamento e sovrapposizioni, copertura, tutti gli hop, recall@k, nDCG), `ar.eval.bootstrap` (`paired_bootstrap`, `decide`) e `ar.eval.runner`.
- Test basati su proprietà (`hypothesis`):
  - la recall cresce con il budget;
  - un risultato duplicato non cambia la recall;
  - un sistema oracolo ottiene 1,0.
- **Accettazione**: i test passano; il runner scrive un `per_question.jsonl` valido per un sistema finto.

---

## S3 · Baseline, set completo, decisioni

### M0-S3-T1 · Set reale completo

- Arriva a 280 domande: 120 puntuali, 80 multi-hop, 40 tabelle, 40 figure.
- **Accettazione**: 280 righe valide; nessun `doc_id` fuori dallo split `test` (o `dev`, se usato per la taratura).
- **Decisione dell'utente (2026-11-24): il set reale è sintetico.** L'annotazione a mano non è disponibile: le 280 domande (120 puntuali, 80 multi-hop, 40 tabelle, 40 figure) si generano con Strata sui soli documenti `test` e le rivedono Haiku e, a campione, l'advisor. Limiti da riportare con ogni risultato: nessuna verità di terreno umana; lo stesso generatore produrrà i dati di addestramento, quindi la valutazione non è indipendente dal training; le domande sintetiche ripetono spesso le parole del passo, il che favorisce BM25 e le baseline lessicali. In `ar.data.synth` mancano ancora i tipi `figura` e `multihop`.

### M0-S3-T2 · Dev set sintetico v0

- `ar.data.synth` in versione minima: il LLM da 27B genera domande con lo span di risposta sui documenti `dev`. Obiettivo: 1–2K domande.
- Controllo manuale di 50 domande, annotando la quota di quelle buone.
- **Accettazione**: `dev_synth.jsonl` valido e la quota di domande buone nel report. Se è sotto il 70% (provvisorio), si rivede il prompt prima di M3.
- **Stato (2026-11-24)**: il generatore è **Strata** (Swift-Qwen3.8-Flash-Next IQ3_S, locale, `parallel: 1`), non il 27B; occupa tutta la GPU e la RAM, quindi generatore e teacher/training sono fasi **sequenziali** (WSL spenta, nessun job GPU: `ar.gpu_guard`). `ar.data.synth` genera da **finestre di ~3K token** (non da documenti interi), chiede la risposta come **citazione letterale** e la cerca nel `text.txt`: se non c'è alla lettera la domanda cade, altrimenti `answer_char_spans` è verificato. Filtri: lunghezza, dipendenza dal passaggio ("il testo…"), copia della risposta (> 6 parole di fila), lingua, duplicati; il tipo `tabella` si assegna se la risposta cade in righe `table_row`. Mancano per ora i tipi `figura` e `multihop`. `scripts/strata_dataset.py` (lanciato da `scripts/avvia_strata_dataset.ps1`, staccato) fa benchmark, dev_synth (≈200 domande sui documenti `dev`) e un controllo di risposta su ~60 domande; **non** fa la generazione grande (50–200K), che aspetta il giudizio ≥ 70% e G1. Test offline con un server finto: `tests/test_synth.py`.
- **Primo run e revisione (2026-11-24)**: `dev-2026-11-24` (prompt `p1`) ha prodotto 842 domande su 32 documenti `dev` in 0,53 ore (386 finestre: il piano è finito, non c'è stato alcun errore). Revisione con 16 sottoagenti Haiku su tutte le 842 domande più 84 controlli negativi (risposta di un'altra finestra; 84/84 riconosciuti): **632 buone (75,1%)**, ma `puntuale` 86% contro `tabella` 42%. La causa su `tabella` è strutturale: la risposta era una riga nuda, senza l'intestazione di colonna, quindi il numero non era identificabile; il campione mostra anche qualche indulgenza dei revisori sulle tabelle, quindi 75% è un limite superiore. È una revisione LLM, **non** il controllo manuale del piano: serve ancora il controllo di ~50 domande a mano e il via libera di G1 prima della generazione grande. File: `data/synth/dev-2026-11-24.{jsonl,buone.jsonl,revisione/}`; strumenti: `scripts/revisione_domande.py`. Prompt `p2`: per le righe di tabella la domanda deve nominare etichetta di riga e colonna e `answer_char_spans` contiene anche l'intestazione della tabella (`header_text`).
- **Secondo run, prompt `p2` (2026-11-24)**: `dev-p2-2026-11-24`, su tutti i **51** documenti `dev` (32 vecchi + 19 dai 200 PDF acquisiti dopo), 716 finestre in 0,97 h: **1.501 domande** (1.059 puntuali, 442 tabella), 0 JSON non validi. Revisione Haiku di tutte le 1.501 + 150 controlli negativi (150/150 riconosciuti): **1.159 buone = 77,2%**, `puntuale` 83,6% e `tabella` **62%** (con `p1`: 42%). Il giudizio automatico dello stesso Strata su 60 domande dava 66,7% (sotto soglia, ma è lo stesso modello che giudica sé stesso): conta la revisione indipendente. Resta il difetto delle tabelle: 136 delle 168 `tabella` non buone sono giudicate `parziale` (autonoma sì) e le note dei revisori citano soprattutto l'anno o la colonna non indicati nel passo marcato (letto su 10 note a campione, non contato su tutte); le righe di indice quasi non compaiono (1 domanda su 442 chiede una pagina). Per il dev set si usa `data/synth/dev-p2-2026-11-24.buone.jsonl` (1.159 domande; il file `.jsonl` completo resta intatto). **Ancora aperti**: il controllo manuale previsto dal piano, con 50 domande già pronte in `data/synth/dev-p2-2026-11-24.controllo_manuale.md` (verdetti di Haiku nascosti in `.chiave.json`), e il via libera di G1 prima della generazione grande. Revisione LLM, non umana: il 77,2% è un limite superiore.
- **Controllo dell'advisor al posto di quello manuale (2026-11-24)**: su richiesta dell'utente le 50 domande le ha giudicate l'advisor (un modello più forte, non una persona), prima di vedere la chiave di Haiku (`data/synth/dev-p2-2026-11-24.controllo_advisor.json`). Su 50 (30 tabella e 20 puntuali: il campione ha il 60% di tabelle contro il 29% del totale) le buone sono **40/50 = 80%** con la regola indulgente (un'intestazione incompleta ma vera si accetta) e **36/50 = 72%** con la regola severa; puntuali 16/20, tabella 24/30 e 20/30. Sopra il 70% provvisorio con entrambe, ma il campione è piccolo (circa ±11 punti). Sulle stesse 50 Haiku ne dava 28 buone (56%): era più severo in 16 casi (12 tabelle: le sue note dicono che l'anno o la colonna stavano solo nel contesto accanto al passo marcato) e meno severo in 3 (ambito sbagliato, etichetta di slide, riga d'indice); accordo 31/50. Difetti trovati: (1) **ambito sbagliato** (3 su 50: domanda a livello di gruppo con risposta da un segmento o dal bilancio della capogruppo), perché la finestra non ha l'intestazione di pagina né il titolo di sezione; (2) **intestazione di tabella** presa male (etichetta di slide, riga d'indice, riga di dati) o senza le sotto-colonne; (3) **nome proprio alterato** (una domanda chiede 'Angela Visconti', il documento ha 'Angelica': verificato sul testo estratto); (4) risposta non unica tra documenti o nello stesso documento (2 casi). È un controllo di un modello: non c'è verità di terreno umana. Prima del set reale serve un prompt `p3` con titolo di sezione e intestazione di pagina, ambito obbligatorio nella domanda, intestazione = riga più vicina sopra la tabella senza numeri, niente pagine d'indice e un controllo che i nomi propri compaiano alla lettera nella finestra.
- **Estrazione e crash di MuPDF (2026-11-24)**: su alcuni PDF `page.find_tables()` manda in crash nativo MuPDF (0xC0000005) su pagine precise. `scripts/extract_corpus.py` rifà il documento saltando le tabelle di quella pagina (sentinella `AR_SENTINELLA` + `AR_PAGINE_SENZA_TABELLE`) e scrive `pagine_senza_tabelle.json` nella cartella del documento; tempo scalato con le pagine (`timeout_documento`). Si perdono le tabelle di quelle pagine, non il documento: dev Cementir p. 397 e Baxi pp. 79, 83–85; train SAP pp. 119, 177, 198, 200, 209, 224, 227, Caleffi pp. 19, 28, 339–342, Intesa p. 22, Buzzi p. 236 e il Consolidated Non-Financial Statement `bb31847fdc104d0c` p. 39 (pagine da 0, come `page.number`).
- **Sonda per pagina e recupero (2026-11-24)**: rifare il documento a ogni crash costa un'estrazione intera da pagina 0 per pagina cattiva, e SAP aveva esaurito i 6 ritentativi su 7 pagine cattive. `scripts/sonda_tabelle.py` fa il lavoro una volta sola, riprende da pagina + 1 dopo un crash o un blocco (più di 180 s su una pagina) e verifica che ogni pagina cattiva lo sia anche da sola in un processo nuovo e che con le tabelle saltate passi (7/7 su SAP e 6/6 su Caleffi lo erano). `extract_corpus.py --pagine-senza-tabelle <json>` parte da quell'elenco. Fanuc (755 pagine, test): nessuna pagina cattiva e 21 minuti da solo, quindi il superamento dei 161 minuti era compatibile con il carico del PC e non col documento. `counts.csv` aveva le colonne spostate (titoli con virgole, righe di CRASH): ora è scritto con `csv`.
- **Esito dell'estrazione**: tutti i 457 documenti `principale` di train, dev e test hanno testo, blocchi e parole in `data/extracted/`; i token (stesso tokenizer di Qwen, 204 su 204 identici ai report) sono in `data/extracted/token_per_documento.json`. Cinque presentazioni in train sono immagini senza testo selezionabile (circa 15–20 byte a pagina; il successivo documento ne ha 108): il validatore non lo controlla, quindi stanno in `data/splits/esclusi_estrazione.json` (`785d6ace435bd321`, `147e882299f1341e` Unilever; `dc584a758030ee1c` Kantar; `736b688d9d8731fe` IEG; `26b52bd464eb70cd` FS Italiane; 146 pagine, 1.049 token in tutto) e `documents.csv` (congelato) non è toccato. Dopo l'esclusione restano 452 documenti e 53,6 M token: train 348 documenti e 42,2 M, test 53 e 6,0 M, dev 51 e 5,4 M. Da applicare l'esclusione quando si costruiscono i corpora annidati e la sintesi.
- **Riparazione con agenti GPT e dev set congelato (2026-11-25)**: le 1.501 domande `p2` sono state riviste da un workflow di agenti (Luna per i compiti banali, Terra per i meno banali, Sol come giudice in cieco; il codice verifica alla lettera ciò che i modelli propongono) in tre passaggi: triage e riscrittura, giudizio di Sol su ogni domanda, secondo passo di Sol con la griglia dell'audit. Esito: **1.115 domande tenute** (`dev-p2r1.v1`, 848 puntuali e 267 tabelle, 51 documenti), 10 controlli negativi su 10 respinti. Audit cieco (Claude, non umano): prima del secondo passo 6,0% di domande gravi (IC 95% 3,1–11,3%), dopo il filtro 1/100 (IC 0,2–5,4%), cioè circa 11 su 1.115: **l'obiettivo di 10–20 errori è plausibile, non dimostrato**. Il difetto dominante era l'intestazione di tabella incompleta (colonna, anno o unità non ricavabili), poi l'ambito mancante e i frammenti di grafico. Il passo non esaurisce la verità di terreno: serve ancora il controllo umano. Formato e provenienza in [02-formati-dati.md](../02-formati-dati.md#dev-set-congelato-dev-p2r1v1-2026-11-25). Ricadute sul generatore: le regole `p3` derivate dai difetti (ambito obbligatorio, titolo e intestazione di pagina nella finestra, intestazione = righe sopra la tabella, niente indici, nomi propri alla lettera) sono in `ar.data.synth`; la generazione grande resta ferma finché G1 non dà il via. **Difficoltà BM25** (`ar.eval.difficolta`, `scripts/difficolta_bm25.py`, esito in `fase2/difficolta_bm25.{jsonl,json}`): su finestre da 512 token-equivalenti nell'intero corpus `dev`, recall@1/5/20/100 = 0,52/0,80/0,92/0,98 (italiano più difficile: 0,45 a @1; puntuale 0,52 e tabella 0,52); solo il 4% (43) è "difficile" (rango > 50). Il set è quindi **facile per BM25** perché le domande ereditano il lessico del passo: serve il sottoinsieme a bassa sovrapposizione lessicale per discriminare i retriever. Le regole `p3` filtrerebbero circa il 15% delle 1.115 domande riparate (ambito mancante 77, intestazioni ~60); il rendimento reale si vede solo al primo run.

### M0-S3-T3 · Baseline

- **Dipende da M0-S3-T4**: i corpus annidati vanno costruiti prima.
- BM25 (documenti interi e chunk), RAG a chunk con reranker, late chunking con jina-embeddings-v3 e GTE-ModernColBERT, come in [04-protocollo-di-valutazione.md](../04-protocollo-di-valutazione.md#baseline).
- Tutte su un corpus che contiene i documenti `test` e `dev` più distrattori (il corpus annidato da 1M token).
- **Accettazione**:
  - `per_question.jsonl` per ogni baseline sul set reale e sul dev sintetico;
  - una tabella con la recall a 1K, 2K e 4K token, per tipo di domanda, con intervalli bootstrap;
  - le latenze p50 e p95.

### M0-S3-T4 · Corpus annidati

- `ar.data.corpora.build_nested()`: corpus da 1M e 10M token (50M se il corpus proprio basta; altrimenti si aggiungono distrattori pubblici dello stesso tipo, scelti ora).
- **Accettazione**: le liste sono annidate (test); i documenti con risposta sono presenti a ogni scala; la distribuzione di tipo e lingua è riportata per scala.

### M0-S3-T5 · Margini e soglie

- Fissa il margine di pareggio definitivo, oggi provvisorio a ±3 punti. Si usa la variabilità osservata tra le baseline (ampiezza degli intervalli bootstrap) e la differenza minima che conta per il prodotto.
- Fissa la soglia di G5 per tabelle e figure.
- **Accettazione**: i valori sono scritti in [05-numeri-di-riferimento.md](../05-numeri-di-riferimento.md) e nel doc.

### M0-S3-T6 · Decisioni aperte

Si chiudono qui le sei decisioni aperte del piano, con un default provvisorio usato finché non sono prese.

| Decisione | Default provvisorio | Cosa cambia |
| --- | --- | --- |
| Lingue del corpus | Italiano e inglese | Prompt dei dati sintetici, stemmer BM25, scelta delle baseline |
| Generatore a valle: dove gira, e modelli oltre i 2B per riscrivere le domande | Su un'altra macchina; riscrittura non ammessa | Memoria video disponibile per l'indice; mitigazioni del rischio "0,8B troppo debole" |
| Granularità della risposta | Blocco di layout | Espansione degli span, unità di valutazione |
| Aggiornamenti del corpus | Solo aggiunte, con cancellazioni logiche | Formato degli shard; S18 |
| Budget cloud | Solo 3090 | Dove girano i training di M3, M5 e M6 |
| Soglie dei gate e margini di pareggio | Quelle di [05](../05-numeri-di-riferimento.md#4-requisiti-e-soglie-dei-gate) | Tutti i gate |

- **Accettazione**: ogni decisione è scritta nel doc (sezione "Decisioni aperte", con le caselle spuntate) e in [05-numeri-di-riferimento.md](../05-numeri-di-riferimento.md), se tocca un numero.

---

## Uscita da M0

M0 non ha un gate formale, ma M1 non parte senza:

- [ ] Report V1–V13 chiuso, oppure con le alternative scritte.
- [ ] Il backbone troncato coincide con il modello intero (M0-S1-T2).
- [ ] 280 domande valide; split per documento verificato.
- [ ] Tabella delle baseline con intervalli bootstrap.
- [ ] Report delle norme degli hidden state.
- [ ] Margini, soglie di G5 e sei decisioni chiusi.
