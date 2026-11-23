# M6 · Multi-hop e stadio 2 addestrato (S16–S18)

**Obiettivo**: le domande che richiedono più span, uno stadio 2 addestrato a costo lineare e il consolidamento in un servizio utilizzabile (ingestion incrementale e API).

**Esce con**: multi-hop end-to-end entro i budget di [05 §3](../05-numeri-di-riferimento.md#3-latenza-multi-hop-beam-2-3-hop-budget-p95), lo stadio 2 stile BlockRank confrontato con lo zero-shot, l'API, l'ingestion incrementale e **il gate G6**.

**Dipende da**: G4 (kernel con `only_new` e `cached`), M3 (indexer). Pianificata con meno dettaglio: si rivede all'inizio di S16.

---

## S16 · Multi-hop

### M6-S16-T1 · Ricodifica con cache del prefisso

- La domanda si codifica una volta con `encode_prefix` usando il template `query.template`. Per ogni catena del beam, gli span migliori dell'hop precedente si codificano come continuazione (`encode_continuation`), quindi restano contestualizzati sulla domanda.
- Tra la domanda e gli span non deve esserci nessun token che cambi tra un hop e l'altro: la domanda deve restare un **prefisso stretto**.
- **Accettazione (test chiave)**: i vettori della domanda calcolati all'hop 2 coincidono con quelli dell'hop 1 (`allclose` in bf16). Se il test fallisce, la cache dei punteggi non è valida.

### M6-S16-T2 · Selezione dei vettori e cache dei punteggi

- Si tengono i `multihop.new_vectors_per_chain` token di span con Σ_j w più alto.
- Il contributo della domanda ai punteggi si legge dalla cache dell'hop 1, un vettore fp16 per token ([05 §5](../05-numeri-di-riferimento.md#5-storage-per-token)). Lo stadio 1 valuta solo i vettori nuovi (`score_all(..., cached=..., only_new=True)`).
- Un peso α appreso in T4 bilancia la parte in cache e quella nuova.
- Le catene dello stesso hop si valutano in un'unica passata sulle key.
- **Accettazione**: punteggi con la cache identici a quelli ricalcolati da zero (a meno di α); latenza per hop confrontata con [05 §3](../05-numeri-di-riferimento.md#3-latenza-multi-hop-beam-2-3-hop-budget-p95).

### M6-S16-T3 · Ciclo degli hop

- `ar.search.multihop`:
  - **Beam e hop**: `multihop.beam` catene, al massimo `multihop.max_hops`.
  - **Arresto**: quando il miglior span nuovo scende sotto una soglia (tarata sul dev) o ripete span già trovati.
  - **Scelta degli span per l'hop successivo**: dopo lo stadio 1, oppure dopo lo stadio 1.5 se attivo. È da qui che entra l'errore del primo hop; il beam lo contiene.
  - **Fine**: fusione dei candidati di tutti gli hop e catene con il tetto `multihop.stage2_cap`, poi lo stadio 2 finale.
- **Accettazione**: `Retriever.search_multihop` gira end-to-end; tracciamento degli hop nel record (span scelti, punteggi, motivo dell'arresto).

### M6-S16-T4 · Training T4

- Domande composte dai train set di HotpotQA, 2WikiMultihopQA e MuSiQue e dalle sintetiche a due hop.
- Lo schema è identico a quello della query: punteggio della domanda dalla cache più i vettori nuovi degli span sotto il tetto, con α appreso; il positivo è lo span del secondo hop.
- **Accettazione**:
  - Recall di tutti gli hop a 4K token su HotpotQA, 2WikiMQA, MuSiQue e sulle 80 domande multi-hop del set reale.
  - Confronto con la baseline iterativa (stesso ciclo con il RAG a chunk).

---

## S17 · Stadio 2 addestrato

### M6-S17-T1 · Maschera stile BlockRank

- Ogni finestra vede solo sé stessa, la domanda vede tutte le finestre. Il costo cresce in modo lineare con il numero di finestre, e l'ordine dei candidati non conta più.
- Da decidere: posizioni ripartite da zero per ogni finestra, oppure posizioni comuni (da provare entrambe).
- **Accettazione**: il test della maschera dimostra che l'output di una finestra non cambia se si cambiano le altre.

### M6-S17-T2 · Training

- Parametri addestrabili: un LoRA leggero sui layer fino alla QRHead più profonda, oppure solo un ri-pesaggio delle QRHead (dalla variante più economica alla più costosa).
- Target: lo span di riferimento (InfoNCE sulle finestre) e la distribuzione del teacher in contesto causale (KL).
- **Accettazione**: confronto con lo stadio 2 zero-shot sullo stesso set di candidati (bootstrap appaiato) e latenza con 128 e 48 finestre.

### M6-S17-T3 · Scelta

- Si adotta lo stadio 2 addestrato se batte lo zero-shot o se pareggia a costo minore. Si aggiorna `stage2.mask` in config.
- **Accettazione**: decisione scritta nel doc con i numeri.

---

## S18 · Consolidamento e G6

### M6-S18-T1 · Ingestion incrementale

- **Aggiunte**: nuovi shard con le scale per canale esistenti della `index_version`. Si monitora la quota di valori saturati a ±127; sopra una soglia si pianifica una nuova versione.
- **Cancellazioni**: logiche (`docs.parquet.deleted`), con le key azzerate nella maschera a query time. Quando la quota di cancellati supera una soglia, si compatta.
- **Modifiche**: cancellazione più aggiunta, se la decisione di M0 le ammette.
- **Accettazione**: aggiunta e cancellazione di 10 documenti senza reindicizzare il resto; risultati identici a un indice ricostruito da zero, a meno dei documenti toccati.

### M6-S18-T2 · API

- Un servizio (per esempio FastAPI) con gli endpoint:
  - `POST /ingest` (PDF → doc_id);
  - `DELETE /docs/{doc_id}`;
  - `POST /search` (`question`, `budget_tokens`);
  - `POST /search_multihop`;
  - `GET /health` (versione dell'indice, memoria video, link PCIe).
- I risultati seguono il dataclass `Result` (testo, pagine, bbox, punteggio).
- **Accettazione**: test d'integrazione sugli endpoint; latenza dell'API entro il 5% di quella misurata con lo script di benchmark.

### M6-S18-T3 · Documentazione e consegna

- Si aggiornano i file di questa guida con le interfacce finali, si scrive un README d'uso (installazione, ingestion, ricerca) e si esporta il doc del piano aggiornato nella cartella.
- **Accettazione**: una persona nuova installa, indicizza 10 PDF e fa una ricerca seguendo solo il README.

### M6-S18-T4 · Decisione G6

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G6 | M6 | Recall di tutti gli hop ≥ baseline iterativa; ≤ 1 s a 10M e ≤ 1,5 s a 50M | Beam 1, al massimo 2 hop, filtro a centroidi |

- `runs/gates/G6.md` contiene anche il riepilogo finale: tutti i requisiti di [05 §4](../05-numeri-di-riferimento.md#4-requisiti-e-soglie-dei-gate), con il valore misurato accanto alla soglia.
