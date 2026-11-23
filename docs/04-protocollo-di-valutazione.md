# Protocollo di valutazione

Questo protocollo decide ogni gate e ogni confronto tra sistemi. Le soglie sono in [05-numeri-di-riferimento.md §4](05-numeri-di-riferimento.md#4-requisiti-e-soglie-dei-gate); qui c'è come si misura.

## Metrica principale: recall a budget di token

Per ogni domanda, il sistema restituisce una lista ordinata di risultati. Si scorre la lista accumulando token finché si arriva al budget B (1K, 2K o 4K):

1. **Troncamento**: l'ultima unità che supera B si taglia a B token, così chi restituisce chunk lunghi non sfora.
2. **Sovrapposizioni**: i token già restituiti da un risultato precedente non si contano di nuovo e non consumano budget due volte. Un sistema che restituisce finestre sovrapposte non viene premiato.
3. **Copertura**: si misura la frazione dei token di riferimento coperti dall'unione dei token restituiti.
4. **Multi-hop**: ogni span necessario deve essere coperto almeno al 50%; la metrica binaria "tutti gli hop coperti" si affianca alla copertura media.

```python
def recall_at_budget(results, gold, budget, tok):
    covered, used = set(), 0
    for r in results:                                  # già ordinati per rank
        toks = [t for t in tok.span(r) if t not in covered]
        take = toks[: max(0, budget - used)]           # troncamento all'ultima unità
        covered.update(take); used += len(take)
        if used >= budget:
            break
    gold_toks = set().union(*(tok.span(g) for g in gold))
    return len(gold_toks & covered) / len(gold_toks)
```

Il conteggio dei token usa sempre lo stesso tokenizer (quello di Qwen3.5) per tutti i sistemi, baseline comprese. Gli span di riferimento sono in caratteri e si convertono in token solo qui (vedi [02-formati-dati.md](02-formati-dati.md#set-di-valutazione)).

## Metriche secondarie e controlli

| Metrica | Dove serve |
| --- | --- |
| Recall dei candidati dello stadio 1 (128 finestre, ~12K token), confrontata con il RAG a chunk a 12K token | Da M2 in poi |
| Recall dello stadio 1.5 (48 finestre) rispetto alle 128 dirette | G2 |
| Span recall@k con soglia di copertura al 50% | Confronto con la letteratura |
| Recall di pagina@k, nDCG@10 | Figure, ViDoRe |
| Recall di tutti gli hop a 4K token | Multi-hop, G6 |
| Curva del recall su corpus annidati (1M, 10M, 50M) | Calibrazione, G3 |
| Norme degli hidden state ai layer 8–16 | M0, decisione sui token esclusi |
| Latenza p50 e p95 per stadio | G2, G4, G6 |
| Byte per token, secondi per pagina in ingestion | G2, G4 |

## Confronto tra due sistemi

Due sistemi si confrontano **sempre sulle stesse domande**, con un bootstrap appaiato sulla differenza della metrica domanda per domanda.

```python
def paired_bootstrap(a, b, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    d = a - b                                   # una differenza per domanda
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return BootstrapResult(mean=d.mean(), lo=lo, hi=hi)

def decide(res, margin):
    if res.lo > 0:                       return "batte"
    if res.hi < 0:                       return "perde"
    if -margin <= res.lo and res.hi <= margin:  return "pareggio"
    return "inconclusivo"
```

- **Batte**: l'intervallo al 95% della differenza esclude lo zero, a favore.
- **Pareggio**: l'intervallo sta tutto dentro ± il margine (provvisorio ±3 punti a 2K token; definitivo a fine M0).
- **Inconclusivo**: nessuna delle due condizioni. Si decide sul dev set sintetico, più grande; il set reale resta per la conferma.
- Per le metriche binarie (recall@k, "tutti gli hop coperti") si può usare anche il test di McNemar; il bootstrap resta la regola dei gate.
- Per categoria si riportano sempre i numeri, ma tabelle e figure (40 domande ciascuna, intervallo di circa ±15 punti) danno indicazioni: G5 usa anche il dev set sintetico.

## Set e loro uso

| Set | Contenuto | Uso | Chi lo tocca |
| --- | --- | --- | --- |
| Reale (`real.jsonl`) | 280 domande annotate a mano su documenti `test` | Solo ai gate | Valutazione finale |
| Dev reale | Le domande su documenti `dev`, se presenti | Taratura di soglie e margini | Fine M0, M3 |
| Dev sintetico (`dev_synth.jsonl`) | Domande sintetiche su documenti `dev`, alcune migliaia | Iterazioni quotidiane, casi inconclusivi | Ogni sprint |
| Pubblici | LongBench QA, LongMemEval, CLIPPER, BEIR, BRIGHT, LIMIT, ViDoRe; HotpotQA, 2WikiMQA, MuSiQue | Confronto con la letteratura, punti deboli | M1, M3, M5, M6 |

Regole:

- Il set reale non si usa per scegliere iperparametri. Si guardano i suoi numeri solo ai gate, per non adattarsi a lui.
- Un test automatico verifica che nessun `doc_id` del set reale compaia nei dati di training.
- Ogni gate usa la stessa `index_version` per tutti i sistemi confrontati, quando hanno un indice in comune.

## Corpus annidati e curva di scaling

1. Si costruiscono 1M ⊂ 10M ⊂ 50M token con `ar.data.corpora.build_nested()`.
2. Le domande sono le stesse a ogni scala; i documenti con la risposta sono presenti a ogni scala.
3. Si aggiungono solo distrattori dello stesso tipo di documento e lingua.
4. La curva è la recall a 2K token (e dei candidati) in funzione della scala. Se scende, i punteggi non sono confrontabili tra documenti: è un problema di calibrazione, non di difficoltà, perché il resto non cambia.

## Baseline

| Baseline | Implementazione | Note |
| --- | --- | --- |
| BM25 su documenti interi e su chunk | `ar.eval.baselines.bm25` con `bm25s` | Stemming italiano (V9) |
| RAG a chunk + reranker | Qwen3-Embedding-0.6B su chunk da 512 token, Qwen3-Reranker-0.6B sui primi 50 | Chunk con sovrapposizione di 64 token (provvisorio) |
| Late chunking | jina-embeddings-v3 (mean pooling, 8.192 token di contesto), pooling per blocco di layout, variante "lunga" con finestre sovrapposte | Non con Qwen3-Embedding (pooling sull'ultimo token). Licenza DA VERIFICARE (V10): uso di ricerca |
| Multi-vector | GTE-ModernColBERT su chunk, con PyLate | V11 |
| QRRetriever in-context | Qwen3.5-0.8B, QRHead di M1, documento + domanda nello stesso contesto | Tetto per singolo documento: si confronta solo sulla localizzazione nel documento giusto |
| Variante "key mediate per blocco" | Lo stesso indexer, key medie per blocco | Ablation di M3: isola la granularità a parità di modello |

Le baseline si valutano con lo stesso `ar.eval.runner` e scrivono lo stesso `per_question.jsonl`.

## Latenza

- Si misura con `bench/latency.py`: 200 domande del dev sintetico, 20 di riscaldamento scartate, GPU senza altri processi, `torch.cuda.synchronize()` prima di ogni timestamp.
- Si riportano p50 e p95 per stadio e in totale, più la memoria video di picco.
- Ogni misura annota la larghezza e la generazione del link PCIe (V8) e se il generatore a valle era caricato sulla stessa GPU.
