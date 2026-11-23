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
| V4 | Kernel veloci di Gated DeltaNet (pacchetti e se sono necessari) | Forward di 32K token con e senza i kernel; si registrano tempo e messaggi di fallback |
| V5 | FlashAttention 2 su sm_86 con il modello; memoria a 262K token fino a L | Forward di 262.144 token fino a L = 16 senza OOM; si registra il picco di memoria video |
| V6 | `torch._int_mm`: vincoli di forma e throughput sulla 3090 | Benchmark che riporta i TOPS misurati, da confrontare con i ~284 teorici citati a memoria |
| V7 | `tl.dot` int8 con accumulo int32 in Triton su sm_86 | Kernel minimo uguale a `torch._int_mm` su matrici casuali |
| V8 | Larghezza e generazione del link PCIe dopo il cambio di scheda madre | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` sotto carico, più una copia host → device di 1 GB da memoria pinned (GB/s) |
| V9 | `bm25s` con stemming italiano | Indice di 1.000 blocchi; "rimborsi" trova "rimborso" |
| V10 | jina-embeddings-v3: licenza, embedding per token prima del pooling, adapter `retrieval.passage`, contesto di 8.192 token | Late chunking su un documento da 6K token: un vettore per blocco; la licenza va annotata nel report |
| V11 | PyLate con GTE-ModernColBERT | Indicizzazione e ricerca su 100 chunk |
| V12 | Qwen3-Embedding-0.6B e Qwen3-Reranker-0.6B: prompt e istruzioni corretti | Ricerca e rerank su 100 chunk, con un esempio noto in cima |
| V13 | Input visivo di Qwen3.5: processor, token visivi per pagina alla risoluzione scelta, corrispondenza tra token visivi e regioni della pagina | Una pagina: il conteggio dei token va confrontato con i 1.280–1.792 attesi; si salva la mappa dei patch |

- **Accettazione**: il report copre V1–V13. Ogni verifica fallita ha un'azione: un'alternativa o un aggiornamento della guida.

### M0-S1-T2 · Backbone troncato

- Implementa `Backbone.__init__`, `encode` e `full_attention_layers`. Il troncamento scarta i layer dopo L e la LM head.
- **Accettazione**:
  - Su un input di 2K token, l'output di `encode` coincide con `hidden_states[L]` del modello intero (`output_hidden_states=True`), con tolleranza bf16.
  - Si registra il throughput in token/s a 8K, 32K, 128K e 262K token per L ∈ {8, 12, 16}.

### M0-S1-T3 · Estrazione di testo e layout

- `ar.ingest.extract`: testo in ordine di lettura e bbox per parola con PyMuPDF; blocchi dal tuo modello di layout tramite l'interfaccia `LayoutModel.predict(page)`.
- Marcatori di pagina nel testo; offset di carattere per ogni blocco.
- Script `scripts/show_blocks.py`, che renderizza una pagina con i riquadri dei blocchi, per il controllo visivo.
- **Accettazione**:
  - Su 5 PDF diversi (uno con tabelle e uno con figure), `blocks.parquet` è valido.
  - Il testo di ogni blocco, letto con `char_start:char_end`, corrisponde al contenuto del riquadro (controllo visivo su 3 pagine per PDF).

### M0-S1-T4 · Norme degli hidden state

- Su 1M token del corpus misura ‖h‖ ai layer 8, 12 e 16 per categoria di token: BOS, primo token del documento, `.`, `\n`, punteggiatura, stopword, altri.
- **Accettazione**: in `runs/.../norms.md` ci sono:
  - i percentili 50/99/99,9 per categoria e layer;
  - la quota di token sopra il 99,9° percentile e le loro categorie.

  Il report decide il default di `index.exclude` per M2.

---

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

### M0-S3-T2 · Dev set sintetico v0

- `ar.data.synth` in versione minima: il LLM da 27B genera domande con lo span di risposta sui documenti `dev`. Obiettivo: 1–2K domande.
- Controllo manuale di 50 domande, annotando la quota di quelle buone.
- **Accettazione**: `dev_synth.jsonl` valido e la quota di domande buone nel report. Se è sotto il 70% (provvisorio), si rivede il prompt prima di M3.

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
