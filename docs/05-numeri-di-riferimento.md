# Numeri di riferimento

Questo è l'unico file della guida che contiene budget, soglie e parametri di default. Rispecchia il piano alla revisione 47. Se il piano cambia, si aggiorna qui e da nessun'altra parte; i file delle fasi citano le sezioni di questo file.

I tempi sono stime a tavolino. Lo scoring dello stadio 1 con 30 vettori di query vale 12 ms realistici a 10M token. Il minimo teorico è di circa 4 ms, con circa 284 TOPS INT8 dense: è un dato citato a memoria, da verificare in V6. I budget p95 raddoppiano lo scoring realistico.

## 1. Parametri di default

Questi valori sono i default di `configs/` (vedi [01-architettura-e-repository.md](01-architettura-e-repository.md#configurazione)). Quelli marcati *ablation* si esplorano in M3.

| Chiave di config | Default | Alternative o note |
| --- | --- | --- |
| `backbone.model` | Qwen3.5-0.8B | Riserva: Qwen3.5-2B |
| `backbone.layer` (L) | 12 | *ablation*: 8, 16; scelta preliminare in M1 |
| `backbone.max_tokens_per_pass` | 262.144 | Oltre: finestre da ~200K con 4K di sovrapposizione |
| `indexer.query_heads` (H_I) | 16 | *ablation*: 4, 8 |
| `indexer.dim` (d_I) | 128 | *ablation*: 64 |
| `indexer.key_norm` | `rmsnorm` | *ablation*: `rmsnorm+l2` |
| `indexer.activation` | `relu` | *ablation*: `linear` |
| `indexer.key_mlp` | `false` | *ablation*: MLP da ~1M parametri |
| `indexer.position` | `nope` | *ablation*: key dopo la RoPE (solo in M1) |
| `index.quant` | `int8_per_channel` | `int4`, `pq32x8`, `centroid_1bit` |
| `index.exclude` | `bos, template, page_marker, empty_line` | *ablation*: + `norm_outlier` (sopra il 99,9° percentile) |
| `query.max_vectors` | 64 token di query | — |
| `query.template` | `"Query: {q}"` | Deve restare identico tra hop 1 e hop 2 (prefisso stretto) |
| `stage1.smoothing_width` | 15 token | *ablation* |
| `stage1.n_windows` | 128 | 1.000 se lo stadio 1.5 è attivo |
| `stage1.window_tokens` | 96 | — |
| `fusion.rrf_k` | 60 | — |
| `stage15.enabled` | `false` | Si attiva solo se supera il suo gate (G2) |
| `stage15.n_out` | 48 finestre | — |
| `stage2.order` | migliori vicino alla domanda | — |
| `stage2.icr` | `true` | Query neutra `"N/A"` |
| `stage2.mask` | `causal` | `blockrank` solo dopo il training (M6) |
| `multihop.max_hops` | 3 | — |
| `multihop.beam` | 2 | 1 se a 50M i budget non tengono |
| `multihop.new_vectors_per_chain` | 32 | — |
| `multihop.stage2_cap` | 128 finestre dopo la fusione | — |
| `teacher.topk` | 512 punteggi + massa residua | — |
| `teacher.length_mix` | 60% 8K, 25% 32K, 15% ≥ 128K | — |
| `teacher.calibrated_mass_min` | provvisorio: 0,2 della massa grezza | Sotto soglia: miscela 90/10 con il grezzo |
| `train.loss` | InfoNCE + λ · KL | λ da tarare |

## 2. Latenza, singolo hop (budget p95)

I budget valgono per la **GPU** (RTX 3090); l'inferenza su CPU è rinviata ([03 §Ambito attuale](03-roadmap-e-sprint.md#ambito-attuale-gpu-prima-cpu-dopo)).

| Passo | 10M | 50M | 10M con stadio 1.5 | 50M con stadio 1.5 |
| --- | --- | --- | --- | --- |
| Codifica della query (layer 1..L) | 10 ms | 10 ms | 10 ms | 10 ms |
| Stadio 1: scoring int8 su tutte le key | 25 ms | 120 ms | 25 ms | 120 ms |
| Candidati e fusione con BM25 | 15 ms | 30 ms | 15 ms | 30 ms |
| Stadio 1.5: MaxSim su 1.000 finestre | — | — | 10 ms | 10 ms |
| Stadio 2 | 300–400 ms (128 finestre, ~12K token) | 300–400 ms | 120–160 ms (48 finestre, ~4,6K token) | 120–160 ms |
| Span e mappatura | 5 ms | 5 ms | 5 ms | 5 ms |
| **Totale** | **~360–460 ms** | **~470–570 ms** | **~190–230 ms** | **~300–340 ms** |

Il costo dello stadio 2 assume che la QRHead più profonda stia verso il layer 16; entro il layer 8 il costo circa si dimezza. Il trasferimento delle key fp16 per lo stadio 1.5 (circa 25 MB) costa 1–15 ms a seconda del link PCIe: a x2 sfora i 10 ms.

## 3. Latenza, multi-hop (beam 2, 3 hop, budget p95)

| Passo | 10M | 50M |
| --- | --- | --- |
| Hop 1 (30 vettori di query) | ~50 ms | ~160 ms |
| Hop 2: ricodifica delle 2 catene (~1,4K token, prefisso in cache) | ~50 ms | ~50 ms |
| Hop 2: scoring di 64 vettori nuovi e candidati | ~75 ms | ~295 ms |
| Hop 3 (come l'hop 2) | ~125 ms | ~345 ms |
| Stadio 2 finale (128 finestre) | 300–400 ms | 300–400 ms |
| **Totale** | **~0,6–0,7 s** | **~1,15–1,25 s** |

Con lo stadio 1.5 i totali scendono a circa 0,5 s e 1 s.

## 4. Requisiti e soglie dei gate

| Requisito | Soglia | Gate |
| --- | --- | --- |
| Qualità finale | Recall a 2K token ≥ RAG a chunk + reranker e ≥ late chunking | G3 |
| Candidati dello stadio 1 | Recall delle 128 finestre (~12K token) ≥ 90% e ≥ RAG a chunk a 12K token | — (requisito monitorato da M2, non è un gate) |
| Stadio 1.5 | Al massimo 1 punto sotto le 128 finestre dirette | G2 |
| Tetto in-context | QRRetriever ≥ RAG a chunk e late chunking a 2K token, localizzazione nel documento giusto | G1 |
| Studente contro tetto | ≥ 80% della recall in-context | G3 |
| Curva di scaling | Recall piatta da 1M a 10M token (corpus annidati) | G3 |
| Gap query da sola (segnale di rischio) | Oltre il 40% in M1 → attivare mitigazioni | — (rischio, misurato in M1) |
| Latenza singolo hop | p95 ≤ 600 ms a 10M, ≤ 800 ms a 50M | G4 |
| Latenza dello stadio 1 | p95 ≤ 200 ms a 10M, ≤ 400 ms a 50M | G4 |
| Latenza multi-hop | p95 ≤ 1 s a 10M, ≤ 1,5 s a 50M | G6 |
| Query in M2 | ≤ 50 ms a 1M token (stadio 1) | G2 |
| Ingestion | ≤ 120 s per 150 pagine con immagini, ≤ 60 s solo testo | G2 |
| Compressione | ≤ 2 punti di recall persi rispetto a fp16 | G4 |
| Tabelle e figure | Recall a budget fisso ≥ soglia fissata in M0 (set reale e dev sintetico) | G5 |
| Multi-hop | Recall di tutti gli hop a 4K token ≥ baseline iterativa | G6 |
| Dimensione del modello a query time | ≤ 1B parametri | — |
| Margine di pareggio | Provvisorio: ±3 punti a 2K token; definitivo a fine M0 | Tutti |

## 5. Storage per token

| Rappresentazione | Byte per token | 10M token | 50M token |
| --- | --- | --- | --- |
| KV completa, 6 layer, fp16 | 12.288 | 123 GB | 614 GB |
| Hidden state al layer L, bf16 (sviluppo, NVMe) | 2.048 | 20 GB | 100 GB |
| Key fp16 (RAM, stadio 1.5) | 256 | 2,6 GB | 12,8 GB |
| Key int8 (VRAM, stadio 1) | 128 | 1,3 GB | 6,4 GB |
| Key int4 (variante) | 64 | 640 MB | 3,2 GB |
| Key PQ 32 × 8 bit | 32 | 320 MB | 1,6 GB |
| Key centroide + residuo a 1 bit | 20 | 200 MB | 1,0 GB |
| Token ID + mappa token → pagina, blocco, flag | 12–20 | 120–200 MB | 0,6–1,0 GB |
| Cache dei punteggi della domanda (multi-hop, fp16) | 2 | 20 MB | 100 MB |

Memoria video (VRAM): backbone circa 1,7 GB in bf16. Un generatore da 27B in 4 bit sulla stessa scheda occupa circa 16 GB (stima): a 50M token serve l'indice int4 o un generatore altrove.

## 6. Ingestion (150 pagine, ~100K token di testo, L = 12)

| Fase | Tempo stimato |
| --- | --- |
| Estrazione testo e layout | 5–10 s |
| Render di ~30 pagine selezionate | 3–5 s |
| Forward fino a L, solo testo | 8–15 s |
| Token visivi di ~30 pagine (1.280–1.792 token per pagina) | +10–20 s |
| Indexer, compressione, scrittura | 2–5 s |
| **Totale** | **30–55 s** |

Reindicizzazione completa a 50M token, solo testo: circa 1–2 ore. Con gli hidden state salvati, riproiettare con un nuovo indexer richiede pochi minuti.

## 7. Training e valutazione

| Voce | Valore |
| --- | --- |
| Parametri dell'indexer | ~2,3M (query 2,1M, key 0,13M, pesi 0,02M) |
| Esempi per la ricerca delle QRHead | 100–200 annotati del dominio |
| Coppie sintetiche | 50–200K |
| Etichette del teacher, 100K esempi | ~20–35 h sulla 3090 (mix di lunghezze) |
| Studente | ~8 h per epoca sulla 3090; ~metà su RTX 5090 |
| Set reale | 280 domande: 120 puntuali, 80 multi-hop, 40 tabelle, 40 figure |
| Intervallo al 95% su una recall | ±15 punti con 40 domande; ±9 con 120 |
| Split per documento | 80/10/10 train/dev/test |
| Budget di recall | 1K, 2K, 4K token; multi-hop a 4K; figure a 3 pagine |

## 8. Misure sul dev (2026-11-26, non numeri dei gate)

Recall con il sistema Head + prior di documento + BM25 a blocchi (RRF), tutto il corpus dev da 5,44M token: **90,6% @2K, 96,5% @12K** (dev `p2r1`, 1.115 domande); RAG ibrido + reranker, il concorrente più forte: 80,4% e 95,7%. Latenza end-to-end del nostro sistema su GPU a priorità alta: **131 ms p50 / 180 ms p95** senza routing, circa 35 ms con routing top-5. Tutte le prove, i perché e le avvertenze (domande sintetiche, taratura sul dev, `test` intatto) sono in [06-prove-e-risultati.md](06-prove-e-risultati.md).
