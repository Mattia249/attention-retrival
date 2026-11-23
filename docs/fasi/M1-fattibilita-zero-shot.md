# M1 · Fattibilità zero-shot (S4–S5)

**Obiettivo**: rispondere prima di costruire l'indice a due domande.

1. **L'attenzione in-context di Qwen3.5-0.8B batte le baseline?** È il tetto del progetto.
2. **Quanto si perde se la domanda è codificata da sola?** È il rischio principale del piano.

**Esce con**:
- le QRHead selezionate;
- gli strumenti del teacher testati;
- il tetto in-context e il gap della query da sola misurati;
- una scelta preliminare di L e di key prima o dopo la RoPE;
- **il gate G1**.

**Dipende da**: S1 (backbone, V2, V3), S3 (set reale, baseline). **Sblocca**: M2.

---

## S4 · Strumenti del teacher

### M1-S4-T1 · Attenzione delle righe di query

- Implementa `ar.model.attention.query_rows_attention` come in [01-architettura-e-repository.md](../01-architettura-e-repository.md#armodelattention-m1).
- **Come funziona**:
  - Hook sui 6 layer di attenzione piena (solo quelli ≤ al layer richiesto).
  - Per le ultime n_q posizioni si catturano q dopo norme e RoPE; per tutte le posizioni si cattura k.
  - Mappa GQA: la testa Q h usa la testa KV h // 4 (8 Q e 2 KV, da confermare in V3).
  - Si calcola softmax(q kᵀ / √d) con maschera causale solo per quelle righe, a blocchi di 32K posizioni, in fp32.
- Il forward principale resta in FlashAttention: gli hook leggono, non cambiano l'attenzione.
- **Accettazione**:
  - Il test di V3 passa: le probabilità ricalcolate, moltiplicate per v, coincidono con l'output eager del modulo.
  - Un contesto da 128K token con 30 token di query gira sulla 3090; si registrano tempo e memoria di picco.

### M1-S4-T2 · Calibrazione ICR con cache del prefisso

- `Backbone.encode_prefix` / `encode_continuation`: il documento si codifica una volta, poi si eseguono due continuazioni, la domanda vera e la query neutra `"N/A"`, con lo stesso template.
- `ar.teacher.icr.icr_calibrate`: max(0, attenzione della domanda − attenzione neutra), rinormalizzata sui token del documento. Restituisce anche la diagnostica (massa calibrata, miscela applicata).
- **Accettazione**:
  - La continuazione con cache coincide con il forward dell'intera sequenza, con tolleranza bf16.
  - Il costo della seconda query è sotto il 10% del costo del documento.

### M1-S4-T3 · Selezione delle QRHead (T0)

- Esempi: 100–200 domande annotate del dominio (dev reale o dev sintetico verificato a mano) più LongMemEval per la robustezza.
- `score_heads`: per ogni (layer, testa) delle 48 dei 6 layer di attenzione piena, la massa calibrata dai token della domanda allo span di risposta, mediata sugli esempi.
- `select_heads(k=16)`, k provvisorio.
- **Accettazione**:
  - Classifica delle 48 teste salvata in `runs/.../qrheads.parquet`.
  - Stabilità: si dividono gli esempi in due metà e si misura la sovrapposizione delle top-16 (Jaccard), che va riportata. Se è sotto 0,5 (provvisorio), servono più esempi.
  - Si annota in quali layer cadono le QRHead: decide fino a dove deve arrivare lo stadio 2 (costo in [05 §2](../05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95)).

### M1-S4-T4 · QRRetriever in-context

- `ar.eval.baselines.qrretriever`: documento intero e domanda nello stesso contesto. Punteggio per token = massa calibrata sommata sulle QRHead e sui token della domanda.
- Smoothing, picchi e finestre come nello stadio 1 (si riusa `pick_windows` in versione per documento singolo).
- **Accettazione**: gira su tutti i documenti del set reale entro i 262K token; per i documenti più lunghi usa finestre sovrapposte come l'ingestion.

---

## S5 · Tetto, gap e G1

### M1-S5-T1 · Esperimento G1: localizzazione nel documento giusto

- **Compito**: per ogni domanda si dà il documento con la risposta e il sistema deve localizzare lo span, con budget di 2K token.
- **Sistemi**:
  - QRRetriever in-context;
  - late chunking ristretto a quel documento;
  - RAG a chunk ristretto a quel documento, con reranker;
  - BM25 sui blocchi del documento.
- **Accettazione**: tabella con la recall a 1K, 2K e 4K token per tipo di domanda e il bootstrap appaiato di QRRetriever contro ciascuna baseline. Il verdetto si dà con `decide()` e il margine di M0.

### M1-S5-T2 · Gap della query da sola

- Si codifica la domanda da sola (template `"Query: {q}"`) nei layer 1..L e si prendono le q delle QRHead.
- Le k dei token del documento vengono dal forward del documento da solo, come avverrà nell'indice.
- Punteggio = Σ sulle QRHead e sui token della domanda di softmax o ReLU(q·k). Si confrontano entrambe le varianti, senza training.
- **Ablation**:
  - key prese prima della RoPE contro dopo la RoPE (con la domanda codificata da sola, le posizioni relative perdono significato);
  - L ∈ {8, 12, 16}, usando le QRHead presenti in ciascun layer (o le teste migliori di quel layer, se non ce ne sono).
- **Accettazione**:
  - Gap = 1 − recall(query da sola) / recall(in-context) a 2K token, per variante. Va riportato per tipo di domanda.
  - Un gap oltre il 40% è il segnale di rischio del piano: non ferma il progetto, ma impone T1 e T2 in M3 come priorità e alza la probabilità di T5.

### M1-S5-T3 · Scelta preliminare di L e della posizione

- Si sceglie L e la variante pre o post RoPE con il gap più basso, a parità di costo. In caso di pareggio vince il layer più basso, perché costa meno a query time e in ingestion.
- **Accettazione**: i valori sono scritti in `configs/backbone.yaml` e `configs/indexer.yaml` con il commento "preliminare M1"; L resta un'ablation in M3.

### M1-S5-T4 · Decisione G1

- Documento `runs/gates/G1.md` con i risultati di T1 e T2, le norme di M0, la decisione e le azioni.

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G1 | M1 | QRRetriever in-context ≥ RAG a chunk e late chunking a 2K token, sulla localizzazione dentro il documento giusto. In M0 si misurano già le norme degli hidden state ai layer 8–16 | In-context sotto le baseline: Qwen3.5-2B o rivedere l'approccio. Late chunking entro il margine dal tetto in-context: ridimensionare il progetto |

Esiti possibili:

- **Passa**: si va a M2 con L e le QRHead scelte.
- **In-context sotto le baseline**: sprint S5b, che ripete T3, T1 e T2 con Qwen3.5-2B. Se resta sotto, ci si ferma e si rivede l'approccio.
- **Late chunking entro il margine dal tetto**: anche il sistema perfetto non lo batterebbe in modo significativo. Si ridimensiona: il late chunking diventa il sistema principale, e la granularità per token si valuta solo per tabelle e multi-hop.
