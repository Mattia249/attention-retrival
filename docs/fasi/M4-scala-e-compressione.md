# M4 · Scala e compressione (S12–S13)

**Obiettivo**: portare il sistema da 1M a 10M e 50M token entro i budget di latenza, con un kernel fuso e la compressione giusta per la memoria video disponibile.

**Esce con**: il kernel fuso dello stadio 1, gli indici da 10M e 50M token, le ablation di compressione, le latenze p95 end-to-end e **il gate G4**.

**Dipende da**: G3. Questa fase è pianificata con meno dettaglio: se G3 cambia l'architettura (LoRA, punteggio lineare, late chunking), i task si riscrivono all'inizio di S12.

---

## S12 · Kernel fuso e indici grandi

### M4-S12-T1 · Kernel fuso Triton

- `ar.search.kernels.stage1_int8`. Ogni programma prende un blocco di key int8 [BLOCK_N, d_I] e tutti i vettori di query int8 [n_vec · H_I, d_I]:
  - prodotto con accumulo int32 (`tl.dot`, verificato in V7);
  - dequantizzazione con `s_q`, ReLU, pesi w, somma su teste e vettori;
  - scrittura di un solo punteggio fp16 per token.
- La matrice intermedia (vettori × N) non esiste mai in memoria globale.
- Supporta `only_new` e `cached` per il multi-hop: somma un punteggio in cache e valuta solo i vettori nuovi.
- I token con il bit 0 di `flags` ricevono 0.
- **Accettazione**:
  - Contro il riferimento PyTorch di M2, punteggi identici a meno di 1e-3 relativo.
  - Throughput in TOPS confrontato con V6.
  - Latenza a 10M e 50M token con 30 e 64 vettori di query.

### M4-S12-T2 · Variante int4 (opzionale)

- Solo se G4 o la memoria video lo richiedono, per esempio con il generatore sulla stessa scheda. Si usano i tensor core INT4 di Ampere tramite CUTLASS (da verificare con un microbenchmark prima di investire).
- **Accettazione**: punteggi contro int8 e recall persa misurata. Se il kernel int4 non è più veloce, l'int4 serve solo come formato di storage.

### M4-S12-T3 · Ingestion a 10M e 50M token

- Si indicizzano i corpus annidati da 10M e 50M token, in shard da circa 10M token.
- Si misurano il tempo totale e quello per pagina, si verifica che l'ingestion riprenda da uno shard interrotto e si controllano gli hash.
- **Accettazione**: indici validi, con il tempo confrontato con la stima di reindicizzazione di [05 §6](../05-numeri-di-riferimento.md#6-ingestion-150-pagine-100k-token-di-testo-l--12). Le key int8 a 50M token stanno nella memoria video insieme al backbone.

### M4-S12-T4 · Top-k e candidati su grande scala

- Si scelgono i picchi direttamente sulla GPU: `torch.topk` su un multiplo di `n_windows`, poi la soppressione dei non-massimi su un insieme piccolo; lo smoothing è vettorizzato rispettando `doc_bounds`.
- **Accettazione**: la riga "Candidati e fusione con BM25" di [05 §2](../05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95) è rispettata a 10M e 50M token.

---

## S13 · Compressione, p95 end-to-end, G4

### M4-S13-T1 · Ablation di compressione

- Si confrontano int8, int4, PQ 32 × 8 bit e centroide con residuo a 1 bit, misurando recall a 2K token e dei candidati, byte per token e latenza.
- PQ e 1 bit sono scomodi da valutare sulla GPU con la ReLU a più teste: le tabelle di lookup per centinaia di vettori di query non stanno in cache. Si valutano come formati di storage, con rescoring a precisione più alta sui candidati, oppure per indici oltre i ~100M token.
- **Accettazione**: tabella con il criterio "≤ 2 punti persi rispetto a fp16" per ogni schema.

### M4-S13-T2 · Latenza end-to-end

- `bench/latency.py` a 10M e 50M token, nelle due varianti (128 finestre direttamente allo stadio 2, e stadio 1.5 con 48), con p50 e p95 per stadio.
- Va ripetuto anche con il generatore a valle caricato sulla stessa GPU, se la decisione di M0 lo prevede.
- **Accettazione**: tabella confrontata con [05 §2](../05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95). Le differenze oltre il 30% si spiegano nel record.

### M4-S13-T3 · Filtro a centroidi (solo se serve)

- Si attiva solo se i budget non sono rispettati o se l'indice supera la memoria video. Le key si raggruppano in cluster; si valutano prima i centroidi, poi solo i token dei cluster migliori (stile PLAID o MoBA).
- **Accettazione**: recall persa e latenza guadagnata.

### M4-S13-T4 · Decisione G4

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G4 | M4 | Stadio 1 ≤ 200 ms a 10M e ≤ 400 ms a 50M; end-to-end ≤ 600 ms a 10M e ≤ 800 ms a 50M; compressione ≤ 2 punti persi | Stadio 1.5, meno teste, indice int4, filtro a centroidi |

- In `runs/gates/G4.md` si riporta anche la curva di scaling estesa a 50M token: se scende tra 10M e 50M, è un problema di calibrazione da segnalare (si torna alle mitigazioni di G3), anche se G4 passa sulla latenza.
