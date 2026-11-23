# M2 · Prototipo dell'indice (S6–S8)

**Obiettivo**: la pipeline completa, dall'ingestion alla risposta, su un corpus da 1M token, con un indice provvisorio fatto dalle key delle QRHead. Tutto ciò che M3 cambierà, cioè l'indexer, deve potersi sostituire senza toccare il resto.

**Esce con**:
- ingestion end-to-end;
- il formato dell'indice stabile;
- stadio 1 di riferimento, candidati, BM25 e fusione;
- stadio 2 zero-shot e span;
- la variante stadio 1.5 misurata;
- **il gate G2**.

**Dipende da**: G1 (QRHead, L, posizione della key). **Sblocca**: M3.

---

## S6 · Ingestion e formato dell'indice

### M2-S6-T1 · Costruzione della sequenza

- `ar.ingest.sequence`: titolo e indice del documento in testa, poi il testo in ordine di lettura con i marcatori di pagina.
- Tokenizzazione con `return_offsets_mapping`: ogni token riceve il blocco che contiene il suo carattere iniziale (`token_block`).
- Flag: bit 1 sui marcatori di pagina, bit 3 su titolo e indice in testa, bit 0 sui token esclusi secondo `index.exclude` (default deciso dal report delle norme di M0).
- `ar.ingest.windows`: documenti oltre `max_tokens_per_pass` in finestre da circa 200K token, con 4K di sovrapposizione e il titolo ripetuto. I token della sovrapposizione hanno il bit 5 e se ne tiene una sola copia nei risultati.
- **Accettazione**:
  - Test sulla corrispondenza: per ogni blocco, i token del suo intervallo ricostruiscono il suo testo (a meno degli spazi).
  - Test sulle finestre: nessun token del documento manca, e i duplicati hanno il bit 5.

### M2-S6-T2 · Indexer provvisorio

- `ar.indexer.provisional`: key = k della testa KV della migliore QRHead nel layer L, prima o dopo la RoPE secondo M1 (256 dimensioni); query = q delle QRHead di quel layer che condividono quella testa KV.
- Stessa interfaccia di `IndexerHead` (`keys`, `queries`, `score`), così M3 lo sostituisce senza toccare il resto. Il formato dell'indice accetta d_I variabile.
- **Accettazione**: `score` dell'indexer provvisorio sull'indice coincide con il punteggio zero-shot "query da sola" di M1-S5-T2 sugli stessi documenti.

### M2-S6-T3 · Scrittura e lettura dell'indice

- `ar.index.quant` (scale per canale, int8, `fold_query`), `IndexWriter`, `IndexReader` e il manifest, come in [02-formati-dati.md](../02-formati-dati.md#indice-su-disco).
- Le scale per canale si stimano su un campione di 2M token prima di scrivere gli shard, poi restano fisse per quella `index_version`.
- **Accettazione**:
  - Andata e ritorno: le key int8 scritte e rilette, dequantizzate, hanno errore relativo medio sotto l'1% (provvisorio) rispetto a fp16.
  - Il punteggio con le query ripiegate (`fold_query`) coincide con quello calcolato in fp16 a meno dell'errore di quantizzazione.
  - Gli hash nel manifest si verificano alla lettura.
  - Un indice con un indexer di hash diverso viene rifiutato.

### M2-S6-T4 · Ingestion del corpus da 1M token

- `scripts/ingest.py --corpus data/corpora/1M.txt --index index/<versione>`.
- Per il corpus di sviluppo si salvano anche gli hidden state ai layer 8, 12 e 16 (formato in [02](../02-formati-dati.md#indice-su-disco); circa 6 GB a 1M token, da [05 §5](../05-numeri-di-riferimento.md#5-storage-per-token)). In M3 servono per riproiettare ogni checkpoint senza rifare il forward, e rendono l'ablation su L una riproiezione invece di una nuova ingestion.
- **Accettazione**: indice valido; tempo per documento registrato; un PDF da 150 pagine di solo testo indicizzato entro il budget "solo testo" di [05 §6](../05-numeri-di-riferimento.md#6-ingestion-150-pagine-100k-token-di-testo-l--12).

---

## S7 · Stadio 1, candidati, BM25, fusione

### M2-S7-T1 · Stadio 1 di riferimento

- `ar.search.query.encode_query`: template `"Query: {q}"`, tetto di `query.max_vectors`.
- `ar.search.stage1.score_all` in PyTorch:
  - le key int8 si leggono a blocchi (per esempio 1M token per blocco);
  - `torch._int_mm` per i prodotti, nei limiti misurati in V6;
  - dequantizzazione con `s_q`, ReLU, pesi w, somma sui vettori di query;
  - i token con il bit 0 ricevono punteggio 0.
- Questa è la versione di riferimento: il kernel fuso arriva in M4.
- **Accettazione**:
  - Contro `IndexerHead.score` in fp32 su 100K token casuali, l'errore relativo dei punteggi resta sotto il 2% (provvisorio) e l'ordine dei primi 1.000 token coincide per almeno il 95%.
  - Latenza a 1M token misurata.

### M2-S7-T2 · Candidati

- `pick_windows`:
  - smoothing a box di larghezza `stage1.smoothing_width`, calcolato con somme cumulative per documento, senza mai attraversare i confini di `doc_bounds`;
  - picchi con soppressione dei non-massimi a distanza di mezza finestra;
  - finestre di `stage1.window_tokens` centrate sul picco, tagliate ai confini del documento;
  - deduplicazione.
- **Accettazione**:
  - Test: lo smoothing coincide con una convoluzione in NumPy documento per documento.
  - Nessuna finestra attraversa due documenti.
  - Le finestre restituite sono esattamente `n_windows`, oppure tutte quelle disponibili.

### M2-S7-T3 · BM25 sui blocchi

- `ar.search.lexical`: indice `bm25s` sui blocchi di layout, con il titolo del documento come campo aggiuntivo e lo stemmer della lingua.
- I blocchi più lunghi di una finestra diventano finestre tagliate a circa 96 token.
- **Accettazione**: indice costruito durante l'ingestion; per ogni domanda del dev sintetico, la ricerca sta entro il budget della riga "Candidati e fusione" di [05 §2](../05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95).

### M2-S7-T4 · Fusione

- `rrf(stage1, bm25, k=60, cap=128)`: si sommano 1/(60 + rango) a livello di blocco, perché le finestre si associano ai blocchi che contengono. I blocchi trovati solo da BM25 entrano come finestre e il tetto di 128 vale dopo la fusione.
- **Accettazione**: test su liste sintetiche con rango noto; il risultato ha al massimo 128 finestre, senza duplicati.

### M2-S7-T5 · Misura dei candidati

- Recall delle 128 finestre (circa 12K token) sul set reale e sul dev sintetico, confrontata con il RAG a chunk allo stesso budget di token.
- **Accettazione**: record in `runs/` con la recall per tipo di domanda, con e senza BM25, e la latenza dello stadio 1 a 1M token (soglia di G2).

---

## S8 · Stadio 2, span, stadio 1.5, G2

### M2-S8-T1 · Stadio 2 zero-shot

- `ar.search.stage2.rerank`:
  - **Contesto**: le finestre in un unico contesto, ognuna preceduta dal titolo del suo documento, in ordine `best_near_question` (le migliori vicino alla domanda).
  - **Prefisso**: le finestre passano una volta sola nel modello, fino al layer della QRHead più profonda. Poi due continuazioni, la domanda e la query neutra `"N/A"` (ICR).
  - **Punteggio di una finestra**: massa di attenzione calibrata delle QRHead dai token della domanda ai token della finestra.
  - **Maschera**: causale (`stage2.mask = causal`). La maschera stile BlockRank arriva solo in M6.
- **Accettazione**:
  - Recall a 2K token dopo lo stadio 2, contro i soli candidati.
  - Latenza con 128 finestre confrontata con [05 §2](../05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95).
  - Effetto dell'ordine misurato: migliori vicino alla domanda contro ordine casuale.

### M2-S8-T2 · Span e risultati

- `ar.search.spans.to_results`:
  - le finestre vincenti si espandono ai confini dei blocchi di layout (granularità decisa in M0);
  - le sovrapposizioni si fondono;
  - testo, pagine e bbox vengono da `IndexReader`;
  - l'output rispetta `budget_tokens`, secondo le regole di [04](../04-protocollo-di-valutazione.md#metrica-principale-recall-a-budget-di-token).
- **Accettazione**: sul set reale, nessun risultato attraversa due documenti; la somma dei token restituiti non supera il budget.

### M2-S8-T3 · Variante stadio 1.5

- `ar.search.stage15.maxsim`:
  - lo stadio 1 restituisce 1.000 finestre;
  - le loro key fp16 si leggono dalla RAM in memoria pinned (`IndexReader.keys_fp16`);
  - per ogni vettore di query si prende il massimo di w · ReLU(q·k) nella finestra, poi la somma;
  - si tengono le 48 migliori.
- **Accettazione**:
  - Recall delle 48 finestre contro le 128 dirette (gate: al massimo 1 punto perso).
  - Latenza del trasferimento e del calcolo, annotando il link PCIe (V8).
  - Latenza end-to-end delle due varianti.

### M2-S8-T4 · Retriever v0 e CLI

- `ar.search.retriever.Retriever.search` collega i passi; `scripts/search.py "domanda" --index ... --budget 2048` stampa i risultati con pagina e bbox.
- **Accettazione**: la CLI risponde sul corpus da 1M token; `ar.eval.runner` valuta il Retriever come qualunque baseline.

### M2-S8-T5 · Decisione G2

- Documento `runs/gates/G2.md`.

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G2 | M2 | Ingestion ≤ 120 s per 150 pagine; query ≤ 50 ms a 1M token; stadio 2 zero-shot misurato. Stadio 1.5: al massimo 1 punto perso rispetto alle 128 finestre dirette | Render più selettivo, meno teste query. Stadio 1.5 sotto soglia: si resta sulle 128 finestre |

Note:

- Il limite di 120 s per 150 pagine con immagini si verifica davvero in M5. Qui si misura il solo testo, con budget di 60 s, e si stima il costo dei token visivi da V13.
- Se lo stadio 1.5 passa il suo gate, `stage15.enabled` diventa `true` per M3 e successive. La variante senza stadio 1.5 resta comunque valutata ai gate, come riferimento.
