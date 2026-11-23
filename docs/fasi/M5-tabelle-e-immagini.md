# M5 · Tabelle e immagini (S14–S15)

**Obiettivo**: portare nell'indice le tabelle complesse e le figure tramite i token visivi dello stesso modello, e insegnare all'indexer a trovarle con domande testuali.

**Esce con**: l'ingestion multimodale entro il budget, il training T3, la valutazione su figure e tabelle e **il gate G5**.

**Dipende da**: G3 e il formato dell'indice (M2). Non dipende da M4: con due persone corre in parallelo. Pianificata con meno dettaglio: si rivede all'inizio di S14.

---

## S14 · Token visivi nell'indice

### M5-S14-T1 · Selezione delle pagine

- `ar.ingest.pages`: il modello di layout indica le pagine con tabelle complesse (celle unite, senza bordi) o con figure. Si renderizzano solo quelle, a risoluzione ridotta, con un tetto di pagine per documento.
- Renderizzare tutte le pagine non è possibile: sforerebbe sia la finestra sia il budget di ingestion ([05 §6](../05-numeri-di-riferimento.md#6-ingestion-150-pagine-100k-token-di-testo-l--12)).
- **Accettazione**: su 10 PDF, la selezione si confronta con un'annotazione manuale delle pagine utili, riportando precisione e richiamo.

### M5-S14-T2 · Sequenza multimodale

- I token visivi di una pagina vanno nella sequenza dove compare la sua tabella o figura, cioè dopo il blocco testuale che la precede nell'ordine di lettura.
- Si usa il processor verificato in V13. Ogni token visivo riceve il bit 2 di `flags` e il `block_id` della regione (tabella o figura), con la bbox calcolata dalla mappa dei patch di V13.
- **Accettazione**: un test controlla che ogni token visivo abbia una pagina e una bbox dentro la pagina; il numero di token visivi per pagina corrisponde a V13.

### M5-S14-T3 · Tempo di ingestion con immagini

- Si cronometra end-to-end un PDF da 150 pagine con circa 30 pagine selezionate.
- **Accettazione**: tempo entro il budget "con immagini" di G2 e [05 §6](../05-numeri-di-riferimento.md#6-ingestion-150-pagine-100k-token-di-testo-l--12). Se sfora: risoluzione più bassa, meno pagine, unione dei token visivi simili.

---

## S15 · Training T3 e G5

### M5-S15-T1 · Dati T3

- **Fonti**: il train set di ColPali per le pagine visive e domande sintetiche su tabelle e figure dei documenti `train`. Se il LLM da 27B locale non è multimodale, le domande sulle figure si generano dalla didascalia e dal testo vicino, e lo span di riferimento è la regione della figura.
- Il teacher filtra come in M3, usando la massa calibrata sui token visivi della regione.
- **Accettazione**: dataset T3 con conteggi per tipo; disgiunzione dai documenti di valutazione verificata.

### M5-S15-T2 · Fine-tuning dell'indexer

- Si riprende l'indexer di M3 e si continua il training su un mix di dati M3 e T3, per non perdere qualità sul testo.
- **Accettazione**:
  - Recall a 2K token sul testo non peggiora oltre il margine (bootstrap appaiato contro l'indexer di M3).
  - Recall su figure e tabelle migliora.

### M5-S15-T3 · Valutazione

- **Set**: i 40 + 40 del set reale (indicativi), il dev sintetico di tabelle e figure e ViDoRe.
- **Metriche**: recall di pagina e figura a budget fisso di 3 pagine; recall a 2K token per le tabelle.
- **Accettazione**: record completo in `runs/`.

### M5-S15-T4 · Decisione G5

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G5 | M5 | Recall a budget fisso su figure e tabelle ≥ soglia di M0, sul set reale e sul dev set sintetico | Più dati T3, render a risoluzione più alta |
