# M3 · Training dell'indexer (S9–S11)

**Obiettivo**: sostituire l'indexer provvisorio con quello addestrato. Il backbone resta congelato: si addestrano solo circa 2,3M parametri. Il cuore è la loss contrastiva tra documenti (T2), che rende i punteggi confrontabili; la distillazione dalle QRHead (T1) insegna dove guardare dentro un documento.

**Esce con**: dati di training, etichette del teacher, l'indexer addestrato, le ablation prioritarie, la curva di scaling e **il gate G3**, che è il punto di stop o prosecuzione del progetto.

**Dipende da**: G2 (pipeline e formato dell'indice), M1 (QRHead, ICR). **Sblocca**: M4, M5, M6.

---

## Stato al 2026-11-26

Primi training dell'indexer eseguiti su 19.656 domande `p3` generate da Luna: la head da 2,25M parametri dà 67,6% di recall @2K sul dev `p2r1`, 72,5% su documenti dev mai visti con lo stesso generatore (`Luna-dev`) e 93,1% su `train40` (**rettifica 2026-11-29:** 691/691 domande identiche a quelle di training `p3`, quindi accuracy di training, non prova di memorizzazione dei documenti). Con il prior BM25 di documento e l'RRF con BM25 a blocchi il sistema arriva a 90,6% @2K e 96,5% @12K. Run, perché e numeri in [06-prove-e-risultati.md](../06-prove-e-risultati.md#2-training-dellindexer).

## S9 · Dati ed etichette del teacher

### M3-S9-T1 · Generazione sintetica

- `ar.data.synth`: il LLM da 27B in locale genera, **solo sui documenti `train`**, domande con lo span di risposta. Tipi: puntuali, su tabelle (cella o riga), su figure (dalla didascalia e dal testo vicino, se il modello non è multimodale) e a due hop (span del primo hop che porta al secondo).
- Prompt versionati (`prompt_version`) e una temperatura diversa per tipo; si scartano le domande che copiano il testo (sovrapposizione di n-gram sopra soglia).
- **Accettazione**: almeno 50K coppie valide, con obiettivo 200K, nel formato di [02](../02-formati-dati.md#dati-sintetici); distribuzione per tipo riportata; test di disgiunzione con i documenti di valutazione verde.

### M3-S9-T2 · Filtro con il teacher

- Per ogni domanda sintetica, QRRetriever in-context calcola la massa calibrata sullo span indicato; sotto soglia la domanda si scarta.
- Controllo manuale di 100 domande tenute e 50 scartate.
- **Accettazione**: quota di domande scartate riportata; nel controllo manuale almeno l'80% delle tenute è buona e almeno il 50% delle scartate è davvero cattiva (soglie provvisorie). Se no, si ritara la soglia.

### M3-S9-T3 · Dati pubblici

- `ar.data.public`: NQ, MS MARCO, HotpotQA, 2WikiMultihopQA e MuSiQue (split di train), più il train set di ColPali per M5.
- I passaggi brevi diventano contesti lunghi: il passaggio con la risposta va in una posizione casuale dentro altri passaggi dello stesso dataset, fino alla lunghezza del mix.
- **Accettazione**: un loader per dataset che produce `TrainExample` validi; conteggi riportati.

### M3-S9-T4 · Etichette del teacher

- `ar.teacher.labels.make_labels`:
  - **Contesti**: mix di lunghezze secondo `teacher.length_mix` ([05 §1](../05-numeri-di-riferimento.md#1-parametri-di-default)).
  - **Forward**: con FlashAttention fino alla QRHead più profonda, poi l'attenzione delle sole righe di query (M1-S4-T1).
  - **Calibrazione**: ICR con la query neutra; se la massa calibrata è sotto `teacher.calibrated_mass_min`, miscela 90/10 con la distribuzione grezza; se il target resta vuoto, l'esempio si scarta (`kept = false`).
  - **Salvataggio**: top-512 più la massa residua, nel formato di [02](../02-formati-dati.md#etichette-del-teacher).
- Il job deve poter ripartire da dove si è fermato (si saltano gli `example_id` già scritti) e girare di notte sulla 3090 o su RunPod.
- **Accettazione**: etichette per circa 100K esempi; tempo per esempio per lunghezza; quote di esempi con miscela e scartati.

---

## S10 · Indexer, loss e primo training

### M3-S10-T1 · `IndexerHead`

- **Proiezioni**: RMSNorm sull'hidden state, poi W_q (1024 → H_I × d_I), W_k (1024 → d_I) e W_w (1024 → H_I). Opzioni da config: normalizzazione L2 sulla key, attivazione lineare, MLP sulla key.
- `score` di riferimento in fp32, usato da tutti i test.
- **Accettazione**: conteggio dei parametri uguale a quello di [05 §7](../05-numeri-di-riferimento.md#7-training-e-valutazione) con i default; test di forma; `score` coincide con lo stadio 1 di riferimento a meno della quantizzazione.

### M3-S10-T2 · Loss

- **KL dentro il documento (T1)**: softmax dei punteggi dello studente sui token del contesto, contro il target del teacher (top-512 più la massa residua, distribuita in modo uniforme sugli altri token). Non vincola il livello assoluto dei punteggi.
- **InfoNCE a livello di span (T2)**:
  - Punteggio di uno span: il massimo dei punteggi smussati dei suoi token, cioè il punteggio dello stadio 1.
  - Positivo: lo span di risposta.
  - Negativi: span di altri documenti nello stesso batch e span difficili dello stesso documento, presi lontano dalla risposta.
  - Temperatura fissa o appresa: da tarare.
  - È l'unica loss che fissa un livello comune tra documenti.
- **Loss totale**: InfoNCE + λ · KL. Con lo stadio 1.5 attivo si aggiunge un termine InfoNCE sul punteggio MaxSim.
- **Accettazione**: test su casi minimi, cioè una KL nulla quando studente e teacher coincidono e InfoNCE che preferisce il positivo; gradienti diversi da zero solo sui parametri dell'indexer.

### M3-S10-T3 · Dataloader e batch

- Ogni batch contiene B contesti con le loro domande, rispettando il mix di lunghezze; i contesti lunghi hanno batch più piccoli e accumulo dei gradienti.
- Il backbone gira senza gradienti in bf16 per ottenere gli hidden state del documento e della domanda codificata da sola.
- Gli hidden state del training non si salvano: per 100K esempi occuperebbero terabyte.
- **Accettazione**: un'epoca su 1.000 esempi senza OOM sulla 3090; throughput in esempi/s per lunghezza.

### M3-S10-T4 · Ciclo di training e valutazione rapida

- `ar.train.loop`: AdamW, warmup, checkpoint ogni N passi, record in `runs/`.
- **Valutazione rapida**: gli hidden state al layer L del corpus di sviluppo sono già salvati (M2-S6-T4). Ogni checkpoint si riproietta in pochi minuti in un indice temporaneo e si valuta sul dev sintetico.
- **Accettazione**: curva di recall a 2K token sul dev sintetico per checkpoint.

### M3-S10-T5 · Primo modello

- Training completo con i default (λ da una piccola ricerca su 3 valori).
- **Accettazione**: sul dev sintetico, il primo indexer addestrato supera l'indexer provvisorio di M2 a 2K token (bootstrap appaiato: "batte"). Altrimenti si analizza prima di S11, controllando le etichette, il bilanciamento delle loss e i negativi.

---

## S11 · Ablation, negativi difficili, scaling, G3

### M3-S11-T1 · Negativi difficili dallo stadio 1

- `ar.train.negatives`: a ogni epoca si esegue lo stadio 1 con il checkpoint corrente sul corpus di training. Le finestre in cima che non contengono la risposta diventano negativi.
- **Accettazione**: recall sul dev sintetico prima e dopo; curva di scaling prima e dopo.

### M3-S11-T2 · Ablation

Ogni ablation è un training breve (un sottoinsieme fisso di esempi) valutato sul dev sintetico, in ordine di priorità:

| Priorità | Ablation | Perché |
| --- | --- | --- |
| 1 | Key per token contro key mediate per blocco | Isola il valore della granularità per token a parità di modello |
| 2 | Punteggio ReLU contro lineare | Il lineare rende lo stadio 1 una ricerca a un solo vettore e il multi-hop più economico |
| 3 | Layer L ∈ {8, 12, 16} | Costo contro qualità; serve salvare gli hidden state dei tre layer per il corpus di sviluppo |
| 4 | RMSNorm contro RMSNorm + L2 sulla key | Limita i punteggi, ma toglie la norma come segnale |
| 5 | Esclusione dei token a norma anomala | Va contro SepLLM: i delimitatori possono servire |
| 6 | H_I ∈ {4, 8, 16}, d_I ∈ {64, 128} | Costo dello stadio 1 e dello storage |
| 7 | MLP sulla key, pruning di punteggiatura e stopword, larghezza dello smoothing | Secondarie |
| 8 | Solo InfoNCE contro InfoNCE + KL | Isola il valore del teacher di attenzione |

- **Accettazione**: tabella delle ablation con gli intervalli bootstrap; la config migliore è scritta in `configs/` e la scelta motivata nel doc.

### M3-S11-T3 · Curva di scaling

- Si indicizzano i corpus annidati da 1M e 10M token con l'indexer migliore (50M in M4) e si misura la recall a 2K token e dei candidati.
- **Accettazione**: curva salvata; differenza tra 1M e 10M valutata con il bootstrap appaiato sulle stesse domande. "Piatta" significa pareggio secondo il margine.

### M3-S11-T4 · Decisione G3

- Documento `runs/gates/G3.md`, sul set reale.

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G3 | M3 | Recall a 2K token ≥ RAG a chunk e late chunking, e ≥ 80% dell'in-context; curva del recall piatta da 1M a 10M token | LoRA sui layer 1..L (T5). Late chunking alla pari: adottarlo |

Esiti possibili:

- **Passa**: si va a M4. Con due persone, M5 parte in parallelo.
- **Qualità sotto soglia**: sprint S11b con LoRA sui layer 1..L (T5), anche nella versione bidirezionale lato documento sui 6 layer di attenzione piena. Il LoRA cambia gli hidden state, quindi serve una nuova `index_version` e una nuova ingestion. Poi si rivaluta G3; se fallisce ancora, si decide esplicitamente se continuare.
- **Late chunking alla pari**: si adotta il late chunking come sistema principale. La granularità per token si tiene solo se vince sui sottoinsiemi di tabelle o multi-hop.
- **Curva di scaling che scende**: non si va a M4. Si dà più peso a T2 e ai negativi difficili, e come riserva si usa un bias per documento calcolato con la query neutra.
