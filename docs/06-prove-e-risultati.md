# Prove fatte e risultati misurati

Registro delle prove fino al 2026-11-26: **cosa si è provato, perché, con quali dati e che numero è uscito**. I numeri di riferimento (budget, soglie) restano in [05](05-numeri-di-riferimento.md) e il protocollo in [04](04-protocollo-di-valutazione.md); qui ci sono le misure. Ogni riga rimanda al record in `runs/`.

## Limiti da leggere prima dei numeri

- **Le domande sono sintetiche** (nessuna verità di terreno umana, decisione dell'utente del 2026-11-24): generate da Strata (dev p1/p2), riparate e filtrate da agenti GPT (`dev-p2r1.v1`), oppure generate da Luna (`p3l2`, training e Luna-dev). Citano spesso il nome del documento e ripetono il lessico del passo: **favoriscono BM25 e il prior di documento**.
- **Il set `test` non è stato toccato** (riservato a G3). Tutte le cifre di questa pagina sono sul **dev** (51 documenti, 5,44M token Qwen3.5), e la taratura (λ del prior, k del routing) è stata fatta guardando il dev: i guadagni sono leggermente ottimistici.
- **Nessuna cifra qui è un risultato dei gate.** Il bootstrap appaiato di G3 (margine ±3 punti a 2K, [04](04-protocollo-di-valutazione.md)) va ancora eseguito.
- Metrica: recall con ≥50% dei caratteri dello span oro coperti entro il budget (1K/2K/4K/8K/12K **token totali restituiti**, tokenizer Qwen3.5, token sovrapposti contati una volta). Stessa metrica per tutti i sistemi.
- Le baseline cercano su **tutto** il corpus dev (nessun routing per documento).

## 1. Dati: cosa si è generato e perché

| Passo | Perché | Esito |
|---|---|---|
| Estrazione di 457 documenti `principale` (train/dev/test), esclusi 5 PDF immagine | Serve un corpus aziendale con testo, tabelle e layout (blocchi) | 452 documenti, 53,6M token (train 348 / 42,2M, test 53 / 6,0M, dev 51 / 5,4M) |
| Dev `p1` con Strata (2026-11-24) | Primo set di domande locale, per misurare il generatore | 842 domande; buone 75% (puntuale 86%, tabella 42%): la riga di tabella senza intestazione non identifica il numero |
| Dev `p2` con Strata | Le domande di tabella devono nominare riga, colonna e intestazione | 1.501 domande sui 51 documenti dev; buone 77,2% (tabella 62%) |
| Controllo dell'advisor su 50 domande | L'utente non può annotare a mano | 40/50 (80%) indulgente, 36/50 (72%) severo; difetti: ambito sbagliato, intestazioni, nomi alterati |
| Riparazione con agenti GPT → **`dev-p2r1.v1`** (2026-11-25) | Portare gli errori da ~6% a ~1% senza verità umana | **1.115 domande** (848 puntuali, 267 tabelle), audit cieco 1/100 gravi dopo il filtro (~11 su 1.115, non dimostrato). Formato in [02](02-formati-dati.md#dev-set-congelato-dev-p2r1v1-2026-11-25) |
| Difficoltà BM25 del dev | Capire se il set discrimina i retriever | Recall@1/5/20/100 di BM25 su finestre da 512 token: 0,52/0,80/0,92/0,98: il set è facile per BM25 (il 4% è "difficile") |
| Training `p3` con Luna (`gpt-6-luna`, 2026-11-25), blocchi 1 e 2 | Le regole `p3` (ambito obbligatorio, intestazione di tabella, niente indici) vanno applicate ai 348 documenti train | **19.656 domande** (9.915 + 9.741; ~50% delle proposte scartate dai filtri: citazione non trovata, copia della risposta, ambito mancante, lunghezza) → 6.943 contesti |
| **Luna-dev** (`dev-p3-luna-luna-dev8`, 2026-11-26) | Test di memorizzazione: stesso generatore del training su documenti **mai visti** | 926 domande (773 puntuali, 153 tabelle; 411 it / 515 en) sui 51 documenti dev; documenti disgiunti da train/test per `doc_id` e per gruppo |
| `train40` (`data/synth/eval-train51/train40.jsonl`) | Controllo sul lato train (**rettifica 2026-11-29:** 691/691 domande sono identiche per `qid` e testo a quelle dei blocchi di training `p3`, non domande nuove sui documenti di train) | 691 domande (sottoinsieme esatto del training `p3`) su 40 documenti train |

Il test Luna-dev richiede un'avvertenza: per costruzione condivide il generatore con il training, quindi è una misura di generalizzazione sui documenti, non di indipendenza del generatore.

## 2. Training dell'indexer

Backbone Qwen3.5-0.8B congelato, troncato al layer 12; `IndexerHead` (RMSNorm → W_q 16×128, W_k 128, W_w 16; ReLU; NoPE): **2.245.632 parametri**. Loss: InfoNCE sul passaggio oro + loss sui token (`lambda_tok=1`, `tau_tok=0.2`); lr 1e-4, 3 epoche, warmup 5%.

| Run | Cosa cambia | Perché | Recall head @2K (dev p2r1) |
|---|---|---|---|
| `smoke-1000` | 1.000 domande, 90 passi, lr 3e-4 | Verifica che il ciclo giri | solo prova tecnica |
| `indexer-b8` | Batch 8 contesti da ~8K token, top-4 picchi dagli altri 7 contesti come negativi, loss token anche tra contesti (`tok_cross`), tetto di 900 passi | Più negativi per batch | 50,3% (tetto di 900 passi, non converso: non confrontabile) |
| `indexer-tokcross` | Batch 4, 1 picco cross per contesto, `tok_cross`, tetto di 1.800 passi | Negativi cross-documento a livello token | fermato a ~670 passi (non verificato il motivo), non confrontabile |
| `indexer-p3l2` | Batch 4, contesti ~8K, senza `tok_cross`, 5.208 passi, 3 epoche | Run completo di riferimento | 67,2% |
| **`indexer-32k`** (checkpoint usato ovunque) | Contesti da 32K token (crop di un documento), batch 8, 2.604 passi | Allungare il contesto verso corpus reali | **67,6%** (plateau dal passo ~1.800) |

Lettura: lo scarto tra i due run completi è dentro il rumore; l'allenamento satura. Ogni contesto è un crop di un solo documento e i negativi cross-documento vengono da documenti casuali (negativi facili): la head impara a distinguere i passaggi **dentro un documento** meglio che a scegliere **il documento giusto**.

## 3. Diagnosi: dove perde

Head `indexer-32k`, recall @1K/@2K/@4K/@8K/@12K (`runs/2026-11-26-diagnosi-*`):

| Set | Sistema | 1K | 2K | 4K | 8K | 12K |
|---|---|---|---|---|---|---|
| p2r1-dev (1.115) | Head | 58,1% | 67,6% | 77,1% | 83,0% | 86,0% |
| | BM25 a blocchi | 55,5% | 62,4% | 69,8% | 74,0% | 77,3% |
| | RRF(head, BM25) | 81,3% | 86,0% | 89,9% | 91,7% | 92,8% |
| | Head, solo dentro il documento giusto | 78,7% | 86,5% | 90,9% | 93,0% | 93,8% |
| Luna-dev (926) | Head | 64,3% | 72,5% | 79,8% | 85,9% | 88,2% |
| | BM25 a blocchi | 45,7% | 55,1% | 61,9% | 69,9% | 75,5% |
| | RRF | 79,7% | 84,4% | 88,3% | 91,8% | 93,1% |
| | Head, dentro il documento | 83,9% | 88,2% | 92,1% | 93,6% | 94,4% |
| train40 (691) | Head | 89,1% | 93,1% | 95,7% | 97,0% | 97,5% |
| | BM25 a blocchi | 55,1% | 62,8% | 76,0% | 85,1% | 86,5% |
| | RRF | 94,2% | 97,3% | 98,6% | 99,0% | 99,4% |

Conclusioni, con i limiti:

1. **Rettifica 2026-11-29 — `train40` è accuracy sul training set, non prova di memorizzazione dei documenti.** Tutte e 691 le domande di `train40.jsonl` coincidono (stesso `qid` e stesso testo) con quelle usate per addestrare (`train-p3-luna-blocco{1,2}`). Il 93,1% @2K misura quindi solo il fit sulle domande viste in training, mentre su documenti nuovi con lo stesso generatore (`Luna-dev`) la head fa 72,5% (vicino al 67,6% di `p2r1-dev`). La prova mancante per separare davvero memorizzazione dei documenti da memorizzazione delle domande sarebbe valutare domande *nuove* sugli stessi documenti di train.
2. **Il difetto è la scelta del documento, non del passaggio:** dentro il documento giusto la head fa 86,5% @2K (e 88,2% su `Luna-dev`).
3. **Le tabelle** sono la perdita residua più grande (circa il 45% dei miss del sistema instradato a 2K; in-doc 21,0% di errore contro 11,1% sul puntuale).
4. Il divario in-doc riflette anche differenze nel set di domande: BM25 dentro il documento giusto @2K fa 71,9% sul `train40`, 63,9% su `Luna-dev` (−8,0 punti) e 69,3% su `p2r1-dev` (−2,6 punti).

## 4. Prior di documento e routing (2026-11-26)

Idea: aggiungere ai punteggi della head un prior sul documento, `sm' = sm + λ·σ_q·logp(doc)`, con `logp` log-softmax dei punteggi BM25 a livello di documento standardizzati (488 documenti per IDF e lunghezze), e poi fondere con BM25 a blocchi (RRF k=60). Perché: la diagnosi dice che l'errore è nella scelta del documento, che BM25 sa già fare. λ=0,5 migliore sul dev (λ=0,1/0,25/1/2 provati).

| Configurazione (p2r1-dev) | 1K | 2K | 4K | 8K | 12K |
|---|---|---|---|---|---|
| Head + prior (λ=0,5) | 75,1% | 82,8% | 87,7% | 91,4% | 92,7% |
| **Head + prior + BM25 a blocchi (RRF), tutto il corpus** | 84,6% | **90,6%** | 94,1% | 96,1% | **96,5%** |
| Routing top-5 documenti + head + prior + RRF | 83,9% | 90,2% | 93,5% | 95,6% | 96,1% |
| Routing top-5 (BM25 sul documento) + RRF, senza prior | — | 89,8% | — | — | 95,7% |

Il prior alla sola head vale +15,2 punti @2K (67,6 → 82,8). Rispetto all'RRF base (86,0%) il guadagno è +4,6 punti @2K. Il routing top-5 costa 0,4 punti e quasi azzera il tempo della head.

## 5. Baseline di retrieval (G3)

Perché: G3 chiede di battere il RAG classico. Tutte con i modelli locali di embedding, sullo stesso corpus e con la stessa metrica.

- **RAG denso**: chunk da 512 token, sovrapposizione 64, passo 448 (taglio a finestra scorrevole sui token Qwen3.5, per documento, senza guardare paragrafi o tabelle); Qwen3-Embedding-0.6B (pooling sull'ultimo token, prefisso di istruzione solo sulla query). 12.162 chunk sul dev. Una sola dimensione di chunk provata (limite dichiarato: a 2K entrano ~4 chunk, chunk da 256 o 128 potrebbero fare meglio).
- **RAG denso + reranker**: top-50 reranked con Qwen3-Reranker-0.6B (logit sì/no, prompt ufficiale).
- **RAG ibrido + reranker**: pool = top-50 denso ∪ top-50 BM25 sugli stessi chunk, fusi con RRF per indice di chunk e poi reranker sui primi 50.
- **Late chunking**: jina-embeddings-v3, finestre da 8.192 token con sovrapposizione ≥1.024, mean pooling dei token jina dentro ogni blocco di layout.

Recall @1K/@2K/@4K/@8K/@12K:

| Sistema | Set | 1K | 2K | 4K | 8K | 12K |
|---|---|---|---|---|---|---|
| RAG denso | p2r1-dev | 42,5% | 54,3% | 62,7% | 72,5% | 76,5% |
| | Luna-dev | 34,6% | 46,3% | 56,9% | 69,3% | 74,8% |
| Late chunking | p2r1-dev | 46,5% | 56,3% | 64,8% | 74,2% | 77,9% |
| | Luna-dev | 49,8% | 59,1% | 67,1% | 74,6% | 77,3% |
| RAG denso + reranker | p2r1-dev | 63,3% | 73,1% | 79,1% | 81,4% | 82,6% |
| | Luna-dev | 59,2% | 70,3% | 76,7% | 80,9% | 82,2% |
| **RAG ibrido + reranker** | p2r1-dev | 67,4% | 80,4% | 88,7% | 93,8% | 95,7% |
| | Luna-dev | 64,1% | 77,1% | 85,3% | 91,0% | 93,2% |

Per tipo @2K (p2r1-dev): RAG ibrido+rerank puntuale 82,4% / tabella 73,8%; late chunking 59,7% / 45,7%.

## 6. Tabella finale: qualità, elaborazione e query (2026-11-26)

Recall con ≥50% dello span oro entro il budget; corpus dev da 5,44M token; GPU RTX 3090; tempi a **priorità alta letta**; query p50 / p95 in millisecondi (200 domande misurate, 20 di riscaldamento). Le baseline cercano su tutto il corpus, senza routing. **Elaborazione** = tempo una tantum per costruire l'indice da zero (modelli già caricati, cache vuote). Fonti: `runs/2026-11-26-tempi-baseline-p2r1/tempi.json`, `runs/2026-11-26-sistema-finale-{p2r1,lunadev}/`.

| Sistema | Recall @2K p2r1 | @12K p2r1 | @2K Luna | @12K Luna | Elaborazione | Query p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| BM25 a blocchi | 62,4% | 77,3% | 55,1% | 75,5% | 7,6 s | 3,2 / 3,8 |
| RAG denso | 54,3% | 76,5% | 46,3% | 74,8% | 238,5 s | 43 / 71 |
| Late chunking (jina-v3) | 56,3% | 77,9% | 59,1% | 77,3% | 645 s | 87 / 111 |
| RAG denso + reranker | 73,1% | 82,6% | 70,3% | 82,2% | 238,5 s | 1.143 / 1.283 |
| RAG ibrido + reranker | 80,4% | 95,7% | 77,1% | 93,2% | 242,7 s | 1.122 / 1.304 |
| Head sola | 67,6% | 86,0% | 72,5% | 88,2% | (come nostro) | (v. sotto) |
| Head + BM25 (RRF) | 86,0% | 92,8% | 84,4% | 93,1% | (come nostro) | (v. sotto) |
| **Nostro: head + prior + BM25, tutto il corpus** | **90,6%** | **96,5%** | **89,1%** | **96,5%** | **~1.256 s** (1.233 backbone¹ + 6 chiavi + 7,6 BM25 blocchi + 9,8 BM25 documenti) | **131 / 180** (p2r1); 140 / 205 (Luna) |
| Nostro con routing top-5 documenti | 90,2% | 96,1% | non misurato | non misurato | come sopra | ~35 / 67² |

¹ Il tempo del backbone viene dal manifest di costruzione (priorità non verificata, protocollo diverso dalle altre misure): è un'indicazione, da rimisurare. Il backbone processa circa 4.400 token/s contro i 22.800 dell'embedder dei chunk e gli 8.400 del late chunking.
² Misura di `runs/2026-11-26-latenza-query/REPORT.md` (priorità alta, 200 domande), precedente alla correzione della priorità nei run; non rimisurata con `sistema_finale.py`.

Memoria video di picco (PyTorch, GB): RAG denso 2,3; RAG con reranker 3,5; late chunking 4,4 in query e 7,7 in indicizzazione. Per il nostro sistema non è stata misurata.

**Confronto appaiato, nostro meno concorrente** (bootstrap con cluster per documento, 5.000 ripetizioni, differenza in punti con IC 95%; margine del protocollo ±3 punti):

| Concorrente | p2r1-dev @2K | p2r1-dev @12K | Luna-dev @2K | Luna-dev @12K |
|---|---|---|---|---|
| RAG ibrido + reranker | +10,2 [+6,0; +14,4] | +0,8 [−1,1; +3,0] | +12,0 [+7,0; +16,9] | +3,3 [+0,9; +6,0] |
| RAG denso + reranker | +17,5 [+12,0; +23,1] | +13,9 [+9,3; +18,8] | +18,8 [+12,6; +25,1] | +14,4 [+9,8; +19,2] |
| Late chunking | +34,3 [+27,4; +41,3] | +18,6 [+13,5; +23,9] | +30,0 [+22,9; +37,1] | +19,2 [+13,2; +25,7] |
| RAG denso | +36,2 [+30,2; +42,2] | +20,0 [+14,7; +25,3] | +42,8 [+36,6; +49,0] | +21,7 [+16,1; +27,6] |

Lettura (con i limiti di «Limiti da leggere prima dei numeri»: domande sintetiche che nominano il documento, λ e k tarati sul dev, `test` intatto):

- **A 2K** il nostro sistema supera tutti i concorrenti oltre il margine di 3 punti, anche contro il RAG ibrido con reranker (+10,2 e +12,0, IC inferiore sopra +3). Sulle domande semantiche (§9) il vantaggio sparisce.
- **A 12K** contro il RAG ibrido con reranker: **pareggio sul p2r1-dev** (+0,8, IC [−1,1; +3,0]) e vantaggio piccolo ma dentro il margine sulle Luna-dev (+3,3, IC [+0,9; +6,0]).
- **Costo:** a 2K siamo oltre 8 volte più veloci in query del RAG con reranker (131 ms contro 1.122 ms) e circa 5 volte più lenti da elaborare (circa 21 minuti contro 4 per il RAG, ma il valore del backbone è da rimisurare).
- **Obiettivo dichiarato dall'utente: 98% o più.** Oggi 89–91% a 2K e 96,5% a 12K (metrica e soglia da fissare).

## 7. Tempi (GPU RTX 3090, processo a priorità alta *letta*, corpus dev 5,44M token)

**Errore corretto il 2026-11-26.** I processi lanciati da PowerShell non ereditano la priorità alta e giravano a priorità normale; i tempi misurati così erano gonfiati di 2–8× (forward della domanda 150 ms invece di ~20 ms). Gli script ora alzano la priorità del proprio processo, la rileggono con `GetPriorityClass` e la scrivono in `tempi.json` (`priorita_processo`). Le latenze di query dei run di qualità (`per_question.jsonl`) sono a priorità normale e **non vanno citate**.

**Nostro sistema** (`scripts/sistema_finale.py`, `runs/2026-11-26-sistema-finale-p2r1/tempi.json`, 220 domande, 20 di riscaldamento, backbone reale, nessun routing):

| Fase | p50 | p95 |
|---|---|---|
| Tokenizzazione della domanda | 0,2 ms | 0,2 ms |
| Forward della domanda nei 12 layer | 20,4 ms | 41,6 ms |
| head.queries + BM25 sui documenti + prior | 1,5 ms | 1,9 ms |
| Punteggi su tutto il corpus + smoothing + picchi | 103,9 ms | 149,7 ms |
| BM25 a blocchi + RRF | 3,2 ms | 3,4 ms |
| **Totale end-to-end** | **130,8 ms** | **179,7 ms** |

Con routing top-5 il totale misurato era ~35 ms (`runs/2026-11-26-latenza-query/REPORT.md`, priorità alta).

**Elaborazione (una tantum, dev 5,44M token):** hidden state del backbone 1.233 s (dal manifest di costruzione: **priorità non verificata e protocollo diverso** dalle misure sotto, da rimisurare a priorità alta su pochi documenti e scalare per token); chiavi della head 5,9 s; indice BM25 a blocchi 7,6 s; indice BM25 dei documenti 9,8 s.

**Baseline:** vedi la tabella al §6. Reranker: circa 1,1 s a domanda a priorità alta (la parte lenta del RAG con reranker è il reranker: 1.081–1.103 ms su 1.122–1.143 ms totali); gli embedding della domanda costano 30–41 ms.

## 8. Analisi dei miss del sistema finale (p2r1-dev, solo CPU)

Da `runs/2026-11-26-sistema-finale-p2r1/per_question.jsonl` (sistema `rrf_prior`, 1.115 domande, 400 finestre candidate per domanda). `rango_oro` = posizione della prima finestra che ha **una sovrapposizione qualsiasi** (> 0 caratteri, non il 50% della metrica) con lo span oro nella lista fusa; `None` = nessuna delle 400 lo tocca. I tetti sotto sono quindi **limiti superiori ottimistici**.

| | @2K | @12K |
|---|---|---|
| Domande mancate | 105 (9,4%) | 39 (3,5%) |
| …di cui tabelle (tasso di miss del tipo) | 48 (18,0%) | 13 (4,9%) |
| …di cui puntuali (tasso di miss del tipo) | 57 (6,7%) | 26 (3,1%) |
| Oro mai tra le 400 candidate (`None`) | 21 | 21 |
| Oro al rango ≤ 20 | 6 | 4 |
| Oro al rango 21–50 / 51–128 | 15 / 47 | — |
| Oro al rango 21–128 | 62 | 6 |
| Oro al rango > 128 | 16 | 8 |

Letture, con i limiti:

- A 2K il **74%** dei miss (78 su 105) ha l'oro tra le prime 128 finestre ma oltre il budget: è un problema di **ordinamento**, recuperabile da un secondo stadio. Con un riordino perfetto delle prime 128 il recall @2K salirebbe al più a circa 96,7% (1.078/1.115); il tetto con tutte le 400 candidate è al più 98,1% (1.094/1.115), perché 21 domande (1,9%) non hanno l'oro in lista. Sono limiti superiori: contano la sola sovrapposizione, e la finestra che tocca l'oro può non coprirne il 50%. **98% @2K coincide quindi con il tetto del generatore di candidati** e con il rumore delle domande (circa 11 note gravi su 1.115, ~1 punto).
- A 12K, 21 dei 39 miss (54%) sono le stesse 21 domande senza oro tra le candidate (un campione guardato a occhio: domande in apparenza legittime, con il nome del documento nel testo; serve un audit di un modello sui 39 miss per separare difetti della domanda da difetti del retrieval).
- **Tabelle:** recall@2K 82,0% contro 93,3% delle puntuali, ma il recall conta la copertura **senza** le righe di intestazione; la copertura media **con** intestazione è 73,3% contro 81,0%. Il numero di recall sulle tabelle sovrastima l'utilità per chi legge (una riga senza la sua intestazione). Un'espansione che aggiunga le intestazioni della tabella dai blocchi di layout, contata nel budget e misurata con la metrica con intestazione, è la leva più economica.
- **Avvertenza sul prior:** le domande sintetiche nominano il documento (azienda, prodotto): il +15 punti del prior alla head dipende da questo. Serve una prova di robustezza con nome del documento o dell'emittente rimosso dalla domanda prima di citare il guadagno come valido su query reali.

## 9. Composizione delle domande: lessicali o semantiche (2026-11-26, euristica)

Classificazione automatica, **non** un'etichetta umana: per ogni domanda si calcola la quota delle sue parole di contenuto (≥4 lettere, senza stopword, senza il nome dell'emittente, confronto sui primi 5 caratteri) che compare nel passo oro più l'intestazione. ≤25% = *semantica* (parafrasi: poche parole in comune), 25–50% = *mista*, >50% = *lessicale*. Il 73–75% delle domande contiene inoltre codici, sigle o numeri alfanumerici, e quasi tutte nominano l'emittente (92,5% su p2r1-dev, 67,1% su Luna-dev, con falsi negativi sui nomi abbreviati).

| Set | Lessicali | Miste | Semantiche |
|---|---|---|---|
| p2r1-dev (1.115) | 425 (38,1%) | 441 (39,6%) | 249 (22,3%) |
| Luna-dev (926) | 348 (37,6%) | 413 (44,6%) | 165 (17,8%) |

Recall sul p2r1-dev per classe, semantiche / miste / lessicali:

| Sistema | @2K | @12K |
|---|---|---|
| Head | 55,8 / 67,1 / 75,1% | 75,9 / 85,7 / 92,2% |
| BM25 a blocchi | 35,7 / 60,3 / 80,2% | 54,2 / 77,3 / 90,8% |
| RAG denso | 58,6 / 52,2 / 54,1% | 81,1 / 76,4 / 73,9% |
| RAG ibrido + reranker | **83,5** / 78,9 / 80,0% | **94,8** / 95,2 / 96,7% |
| Head + prior + BM25 (nostro) | 79,1 / 91,4 / **96,5%** | 88,8 / 97,7 / **99,8%** |

Differenza nostro − RAG ibrido + reranker, bootstrap appaiato con cluster per documento (5.000 ripetizioni, IC 95%, `p2r1-dev`):

| Sottoinsieme | @2K | @12K |
|---|---|---|
| Tutte (1.115) | +10,2 [+6,0; +14,4] | +0,8 [−1,1; +3,0] |
| Lessicali (425) | +16,5 [+11,0; +21,5] | +3,1 [+1,0; +5,4] |
| Miste (441) | +12,5 [+6,1; +18,9] | +2,5 [0,0; +5,3] |
| Semantiche (249) | −4,4 [−10,8; +2,2] | −6,0 [−10,8; −1,6] |

Il vantaggio del nostro sistema viene dalle domande lessicali e miste. **Sulle semantiche il RAG ibrido con reranker è migliore a 12K in modo significativo; a 2K la differenza (−4,4) è dentro l'intervallo di confidenza**, quindi non è dimostrata. Le domande sintetiche ripetono il lessico del passo e favoriscono il prior e BM25: il risultato su query reali, più parafrasate, potrebbe essere meno favorevole.

## 10. Velocità dell'elaborazione: finestre da 32K (2026-11-26)

La build originale degli hidden state (1.233 s, circa 4.400 token/s) non era una misura affidabile: girava a priorità normale, senza riscaldamento, con finestre da 131K. Test su 3 documenti (priorità alta letta, `--riscalda`):

| Documento | Build originale | Misura attuale |
|---|---|---|
| 10K token | 6.400 token/s | 22.900 |
| 77K token, una finestra da 131K | 5.300 | 12.300 |
| 77K token, finestre da 32K | n/d | 16.300 |
| 396K token, finestre da 32K | 3.600 | 15.900 |

Scrittura dei file e sha256 pesano centesimi di secondo per documento: non erano la causa. Con finestre da 131K il documento da 396K è andato fuori memoria in questo test (la build originale ce l'aveva fatta con lo stesso ripiego: causa non indagata); non conta per la scelta, la configurazione candidata è 32K.

**Dev completo a finestre da 32K** (`data/hidden/qwen3.5-0.8b-L12-w32k`, 51 documenti, 0 falliti): backbone **343 s a 15.858 token/s** (contro 1.233 s). Qualità e query con `sistema_finale.py` su questi hidden state (`runs/2026-11-26-sistema-finale-w32k`):

| Configurazione (p2r1-dev) | @1K | @2K | @4K | @8K | @12K | Query p50 / p95 |
|---|---|---|---|---|---|---|
| Finestre 131K (baseline) | 84,6% | 90,6% | 94,1% | 96,1% | 96,5% | 131 / 180 ms |
| Finestre 32K | 83,9% | 90,3% | 93,5% | 95,7% | 96,1% | 128 / 171 ms |
| Differenza 32K − 131K (IC 95%, cluster per documento) | −0,7 [−1,5; 0,0] | −0,3 [−1,1; +0,5] | −0,6 [−1,2; −0,1] | −0,5 [−1,1; +0,1] | −0,5 [−0,9; 0,0] | |

Costo in qualità: da −0,3 a −0,7 punti, ai limiti della significatività (solo a 4K l'intervallo esclude lo zero), in cambio di 3,6 volte meno tempo di backbone. Non provate finestre da 64K e 16K.

**Profilo del backbone** (`runs/2026-11-26-profilo-backbone/profilo.json`): backend SDPA **mem-efficient** (kernel `fmha_cutlassF`, non flash); a 131K l'attenzione è il 56% del tempo CUDA (tre layer ad attenzione piena), mm/bmm il 18%, il resto è la implementazione PyTorch di riferimento di Gated DeltaNet (`flash-linear-attention` e `causal_conv1d` non installati: installarli è una modifica all'ambiente, non fatta). Velocità del forward profilato: 14.606 token/s a 32K, 8.792 a 131K: l'attenzione quadratica spiega il vantaggio delle finestre corte.

### Numeri di produzione (2026-11-26, priorità alta letta, GPU libera, finestre da 32K)

Elaborazione completa da testo estratto a chiavi su disco e indici (`scripts/elaborazione_produzione.py`, `runs/2026-11-26-elaborazione-produzione-32k/tempi.json`, 5.440.038 token, 51 documenti, 0 falliti, 0 OOM):

| Fase | Tempo | Token/s |
|---|---|---|
| Tokenizzazione (testo estratto, offset, maschera) | 9,7 s | 560.000 |
| Backbone (12 layer, bf16, finestre 32K con sovrapposizione 4K, riscaldato) | 336,2 s | 16.183 |
| Chiavi della head (fp16, GPU) | 0,2 s | |
| Scrittura delle chiavi (1,30 GiB, `.npy` fp16 [N,128]) | 1,1 s | |
| Indice BM25 sui blocchi (180.423 pezzi) | 7,2 s | |
| Indice BM25 sui documenti (tutti i 488 estratti: limite superiore) | 7,4 s | |
| **Totale** | **361,8 s** (muro 361,9 s) | **15.037** |

Memoria video: picco 4,8 GiB allocati (6,1 GiB riservati, 1,0 GiB di pesi). Le chiavi prodotte coincidono con quelle derivate dal dump degli hidden state: errore massimo assoluto 0,002, relativo 6e-4 su 51 documenti (differenza di arrotondamento bf16; molti documenti bit-identici). Esclusi: estrazione PDF (comune a tutti), caricamento modelli, riscaldamento.

Baseline, stessa macchina e priorità (`runs/2026-11-26-tempi-baseline-p2r1-bis`, 200 domande misurate, cache vuote): embedding dei chunk 247,9 s (12.162 chunk) + BM25 chunk 4,4 s; late chunking 702,9 s; BM25 blocchi 7,6 s. Query p50/p95: denso 33,7/34,6 ms; RAG denso + reranker 1.163/1.297; ibrido + reranker 1.128/1.300; BM25 3,7/4,5; late chunking 86,1/109,9. Il rerank di 50 candidati vale 1.087–1.120 ms.

Nostro sistema, query end-to-end (`sistema-finale-p2r1-w32k-bis`, 220 domande): **p50 149,8 ms, p95 188,4 ms** = tokenizzazione 0,2 + forward della domanda 41,2 + head/prior 1,5 + punteggi su tutto il corpus, smoothing, picchi 106,4 + BM25 a blocchi e RRF 3,2. Luna-dev: 148,9 / 201,5 ms. Qualità ricalcolata (identica al run precedente a 32K): p2r1-dev 83,9/90,3/93,5/95,7/96,1 (@1K/2K/4K/8K/12K); Luna-dev 81,7/89,1/93,3/95,8/96,9.

Nota sulla variabilità: lo stesso sistema, stessa priorità, ha dato p50 128,2 ms (run `w32k`) e 149,8 ms (run `bis`); a 131K 130,8. La differenza tra run (circa 15%) è più grande di quella tra configurazioni: citare ~130–150 ms, non un valore al decimo.

## 11. Benchmark esterno: LegalBench-RAG (2026-11-26)

Scaricato il mirror Hugging Face `awinml/legalbench-rag` ([paper](https://arxiv.org/abs/2408.10343); l'originale è su Dropbox, non scaricato) in `data/externo/legalbench-rag/` (input non fidato, cartella ignorata da git): **721 file, 89 MB**, circa **20M token**: 6.889 domande su 714 documenti.

| Fonte | Documenti | Domande | Testo | Span oro (mediana) |
|---|---|---|---|---|
| CUAD (contratti SEC) | 462 | 4.042 | 25,8 MB (~6,5M token) | 305 caratteri |
| MAUD (fusioni) | 150 | 1.676 | 53,4 MB (~13,3M token) | 399 |
| ContractNLI (NDA) | 95 | 977 | 1,0 MB | 261 |
| PrivacyQA | 7 | 194 | 0,2 MB | 332 |

- **Integrità:** i 718 file con riga in `SHA256SUMS` hanno lo hash corretto (verifica di coerenza col manifest del mirror, non con l'originale degli autori). Diciassette nomi con `|` o altri caratteri non validi su Windows sono stati sanitizzati (mappa in `mappa_nomi.json`).
- **Formato:** domanda + snippet `(file, [inizio, fine) in caratteri)`: coincide con la nostra metrica di copertura dei caratteri. Le domande iniziano con «Consider the <contratto> between <parti>; …»: **nominano il contratto**, quindi il vantaggio del prior di documento si ripresenterebbe.
- **Sovrapposizione con il nostro dataset** (non per hash dei file, impossibile: i nostri sono PDF e i loro testo; per contenuto: 6 frammenti da 50 caratteri normalizzati, almeno 3 identici): **376 dei nostri 389 PDF `controllo_facile` (CUAD) compaiono nel corpus CUAD di LegalBench-RAG**, che copre **371 dei suoi 462 file (80%)** e **3.568 delle 4.042 domande CUAD (88%)**. Controllo sulle altre fonti con i frammenti dei nostri 457 documenti estratti: **0 corrispondenze** con MAUD, ContractNLI e PrivacyQA.
- **Contaminazione del training:** nessuna. Tutte le domande di training e di eval (`train-p3-luna-*`, `eval-train51`) sono su documenti `principale` di train; i `controllo_facile` non sono mai stati estratti né usati per generare domande né come contesti di training.
- **Uso possibile:** la parte non CUAD (MAUD, ContractNLI, PrivacyQA: 2.847 domande, ~13,6M token) è completamente nuova per il sistema; la parte CUAD è "nostra" come documenti ma mai vista dalla head. Dominio: contratti legali in inglese (cambio di dominio rispetto al corpus aziendale). Costo di un'esecuzione completa: backbone sui ~20M token a ~16K token/s ≈ 21 minuti, più chiavi e indici.

### Risultati su LegalBench-RAG (2026-11-26, finestre da 32K, priorità alta letta)

Script: `scripts/prepara_esterno.py`, `scripts/valuta_esterno.py`; record in `runs/2026-11-26-esterno-{privacy-qa,contractnli-400,cuad-400,maud-400}/`. Corpus **intero** di ogni sorgente (tutti i documenti sono distrattori, nessun routing) con campione riproducibile di 400 domande (seme 0) per CUAD, MAUD e ContractNLI e tutte le 194 di PrivacyQA (il reranker costa ~1,1 s a domanda). Testi a newline universali, span verificati carattere per carattere contro `answer` (0 scartate tranne 8 su CUAD). Stessa metrica del dev (copertura ≥50% del PRIMO snippet entro il budget di token); le domande multi-snippet (117–174 per sorgente) hanno anche `recall_tutti_span`. Sistemi: nostro (`rrf_prior`, produzione; `head_prior` = solo head con prior) e chunk RAG ibrido + reranker 512/64, più BM25 a blocchi. BM25 a blocchi su testo semplice: blocchi = paragrafi (non c'è layout PDF). Nessuna domanda è troncata (media 22–35 token, limite 64).

| Sorgente (documenti; token) | Sistema | @1K | @2K | @4K | @8K | @12K |
|---|---|---|---|---|---|---|
| PrivacyQA (7; 35K) | nostro RRF | 28,9 | 36,1 | 55,2 | 68,0 | 79,9 |
| | head + prior | 29,4 | 39,2 | 46,4 | 60,3 | 66,0 |
| | **chunk ibrido + rerank** | 36,1 | **62,9** | 79,9 | 95,9 | 99,5 |
| | BM25 blocchi | 14,9 | 31,4 | 43,8 | 58,8 | 68,0 |
| ContractNLI (95; 198K) | **nostro RRF** | 37,8 | **53,2** | 68,2 | 74,3 | 78,0 |
| | head + prior | 53,2 | 61,8 | 68,0 | 71,5 | 74,0 |
| | chunk ibrido + rerank | 34,5 | 41,2 | 49,2 | 58,8 | 62,5 |
| | BM25 blocchi | 10,7 | 17,5 | 26,5 | 36,5 | 45,8 |
| CUAD (462; 5,48M) | **nostro RRF** | 39,3 | **62,5** | 82,3 | 90,5 | 93,8 |
| | head + prior | 66,7 | 77,0 | 85,3 | 90,7 | 93,5 |
| | chunk ibrido + rerank | 39,3 | 55,2 | 67,0 | 78,2 | 79,7 |
| | BM25 blocchi | 12,8 | 17,2 | 23,0 | 30,5 | 32,8 |
| MAUD (150; 11,0M) | **nostro RRF** | 16,0 | **23,5** | 32,0 | 44,0 | 48,7 |
| | head + prior | 19,5 | 28,0 | 38,8 | 48,7 | 55,2 |
| | chunk ibrido + rerank | 3,0 | 5,2 | 6,8 | 10,2 | 12,0 |
| | BM25 blocchi | 0,3 | 0,5 | 1,3 | 2,5 | 3,3 |

**Differenza appaiata nostro RRF − chunk ibrido + rerank** (punti, IC 95%, bootstrap a cluster per documento): ContractNLI @2K +12,0 [+5,9; +18,1], @12K +15,5 [+8,3; +23,1]; CUAD @2K +7,2 [+1,0; +13,6], @12K +14,0 [+9,6; +18,7]; MAUD @2K +18,2 [+13,9; +22,7], @12K +36,8 [+30,0; +42,8]; **PrivacyQA @2K −26,8 [−58,3; −1,4], @12K −19,6 [−32,1; −7,1]** (solo 7 documenti = 7 cluster: IC molto larghi).

**Processing** (backbone + chiavi, stessa macchina): CUAD 271,6 s per 5,48M token (20,2K token/s) contro 222,3 s di embedding dei chunk; MAUD 664,7 s per 11,0M token (16,6K token/s) contro 445,9 s; ContractNLI 8,3 s contro 9,8 s. Query (p50): nostro 31 / 34 / 136 / 234 ms (PrivacyQA / ContractNLI / CUAD / MAUD), chunk ibrido + reranker 978 / 1.012 / 1.051 / 1.065 ms; il nostro cresce con il corpus perché il punteggio è lineare su tutti i token (nessun routing).

**Letture e limiti**
- Qualità assoluta molto più bassa che sul dev (CUAD 62,5% @2K, MAUD 23,5%): corpus 100× più grande e diverso (inglese, contratti), domande generiche con prefisso fisso («Consider the <contratto> between …; …»), span oro lunghi. Il 98% non è nemmeno vicino su dati esterni.
- Sul dev la fusione RRF vale +8 punti sulla head sola; qui è l'opposto: su CUAD la head con prior fa 77,0% @2K contro 62,5% dell'RRF (−14,5 [−19,5; −9,3]), su ContractNLI −8,5, su MAUD −4,5 (e −6,5 @12K), mentre a 12K su CUAD sono pari. **Il ramo BM25 a blocchi è molto debole su questi dati** (CUAD 17% @2K) e trascina giù la fusione a budget bassi. Ipotesi non verificata: il prefisso fisso con nomi di contratto e parti domina il BM25; il prior di documento invece lo sfrutta bene. Va verificata con un BM25 sulla sola parte dopo il «;» (diagnosi, non correzione da adottare: è specifica di questo benchmark).
- Dichiarazione: la «migliore nostra» è quella di produzione (RRF) decisa prima; `head_prior` batte l'RRF a 2K qui ma sarebbe una scelta a posteriori su dati di test.
- PrivacyQA: domande sul contenuto di politiche sulla privacy, corpus di 7 documenti; vince il chunking (divario semantico già visto nel dev).
- Il confronto chunking usa una sola configurazione (512/64); chunk più piccoli non provati. BM25 su paragrafi e non sul layout PDF: scelta dell'adattatore, non del sistema.
- CUAD: 80% dei documenti LegalBench sono anche nel nostro corpus (mai usati per l'addestramento).

## 12. Audit dei 39 miss a 12K (p2r1-dev, sistema finale con prior, 2026-11-26)

Dati in `runs/2026-11-26-audit-miss-12k/` (`miss39_contesto.md`: domanda e testo attorno allo span oro; `miss39_feature.txt`: conteggi). Metodo: lettura da parte di un modello di domanda, span oro e 250 caratteri prima / 150 dopo dal testo estratto, più controlli deterministici (occorrenze dello span nel documento). **Limite:** il run non salva i passaggi restituiti, quindi non si è potuto controllare cosa abbiamo restituito al posto dello span oro; la diagnosi riguarda la domanda e il posto dell'oro, non il contenuto restituito.

- **39 miss su 1.115** (3,5%): 26 puntuali, 13 di tabella; 20 in italiano, 19 in inglese.
- **Domande difettose: nessuna chiaramente.** In tutti i 39 casi lo span oro compare una sola volta nel documento e risponde alla domanda. Casi dubbi (da escludere solo con revisione umana): `sy-5ade64e17d` (testo a due colonne interleaved dall'estrazione), `sy-4cac97e0d2` e `sy-119448dda4` (testo da grafico, valori in ordine confuso). Il rumore di fondo a 12K di domande difettose è quindi 0–3 su 1.115 (0–0,3%): non spiega il divario da 98%.
- **Posizione dell'oro tra le 400 candidate** (`rango_oro` = primo overlap qualsiasi): 21 miss fuori da tutte le 400 candidate (10 di tabella, 11 puntuali), 18 dentro ma non coperti al 50% entro 12K. Di questi, 8 hanno rango ≤ 50 (1, 1, 3, 7, 21, 28, 36, 45): la finestra giusta c'è, ma lo span oro la sfiora (es. `sy-78e51004a4`: copertura 10% con la finestra al primo posto).
- **Il termine che identifica la domanda non è nello span oro:** in 13 casi su 39 nessuna parola di 4+ lettere della domanda compare nello span, e in 25 meno del 10%; compaiono invece nei 250 caratteri precedenti (titolo di sezione, etichetta di riga, intestazione di tabella: «Antigelo», «Tubi di misura», «Manuale a tempo», «Table 41-2 … File Description»). Lo span oro è la frase o riga che segue l'etichetta, non l'etichetta.
- **Tabelle (13):** la riga oro contiene etichetta + numeri; l'intestazione (anni, unità) è sopra, spesso a decine di caratteri. Documenti grandi (Kering 1,5M caratteri, Hera 1,55M, Mediobanca 1,49M) con righe quasi uguali in più tabelle.
- **Conclusione operativa:** i miss sono quasi tutti errori genuini di recupero con una causa strutturale (etichetta/intestazione adiacente allo span oro, tabelle), non domande da scartare. Due rimedi misurabili e indipendenti: (1) espansione in uscita di ±1 finestra / dell'intestazione di sezione; (2) arricchimento dell'indice BM25 con titoli e intestazioni di tabella. Vanno testati separatamente con la metrica che include l'intestazione, su Luna-dev, e riportati su p2r1-dev (stessi 51 documenti: attenzione a non tarare su ciò che si riporta).

## 13. Dump delle candidate e analisi offline (2026-11-26, finestre da 32K)

`scripts/dump_candidati.py` salva per ogni domanda 400 picchi head, 400 pezzi BM25, la lista RRF di produzione, offset in token e caratteri e diagnostiche sull'oro (`runs/2026-11-26-dump-{p2r1,lunadev}-w32k/`). Controllo: il recall ricalcolato dalla lista salvata coincide con `sistema_finale` (p2r1 90,3% @2K / 96,1% @12K; Luna-dev 89,1 / 96,9). `scripts/analisi_dump.py` (solo CPU, ~5 s) lavora su quei file: `runs/2026-11-26-analisi-dump/risultati.json`. Il test e le varianti sono stati fissati prima di guardare i risultati; validazione a 2 blocchi per documento (documenti ordinati e alternati: blocco A 26, B 25), IC bootstrap a cluster per documento.

**Tassonomia dei miss a 2K** (p2r1: 108 miss; Luna-dev: 101): in 62 (57) casi la finestra restituita sta entro 400 caratteri dall'oro ma ne copre meno del 50%; in 36 (38) c'è una candidata sull'oro che il budget/l'ordine non restituisce; in 7 (3) l'oro è fuori dalle candidate di produzione ma la head lo aveva oltre il 150° picco; in 1–2 sono entrambi i segnali deboli. A 12K (44 e 29 miss) quasi tutti sono "restituito accanto all'oro". Distanza dell'oro dal restituito più vicino a 2K: 14 sovrapposti, 36 entro 200 caratteri, 12 entro 400, 16 entro 1.000, 29 oltre. Il rango della head per i miss a 2K ha mediana 47, quello BM25 mediana 513.

**Varianti (guadagno medio vs produzione, punti a 2K, p2r1 / Luna-dev):** pesi head:BM25 1:0,5 −0,7 / +0,9; 1:2 −5,2 / −9,4; k=30 +0,3 / +0,4; k=120 −1,3 / −1,2; head 400 invece di 150 −0,5 / −0,9; BM25 100 invece di 400 −2,9 / −3,5; pesi per tipo con validazione incrociata −0,2 / +0,9; espansione in avanti +48/+96/+192 token −1,1 / −2,2 / −4,8 (Luna −1,3 / −2,9 / −7,1) e con indietro 24–48 −1,9 / −2,4 (Luna −2,4 / −2,9); spostamento della finestra head di +16/+32/−16 token (costo zero di budget) +0,5 / −0,8 / −1,9 (Luna −0,3 / −1,1 / −0,2). Nessun IC a 2K esclude lo zero a favore della variante.

**A 12K** l'espansione in avanti di 48 token guadagna +2,0 su p2r1 (IC [+1,0; +2,9], entrambi i blocchi) ma +0,7 su Luna-dev (IC include lo zero): non replicato in modo robusto.

**Regola di stop applicata:** il guadagno massimo a 2K è +0,5 (p2r1) e +0,9 (Luna-dev), sotto 1 punto, con differenze tra blocchi dello stesso ordine (recall @2K della produzione: blocco A 92,3%, B 88,8%). Non si tarano i pesi di fusione né si adotta l'espansione a 2K. L'espansione costa più budget di quanto recupera: ogni finestra espansa toglie spazio ad altre.

**Conseguenza:** il margine a 2K non è nella fusione né nella forma delle finestre, ma nei candidati e nei segnali: i miss "restituito accanto all'oro" dicono che il passaggio giusto è quasi trovato ma la finestra fissa da 96 token lo taglia. Restano da misurare: arricchimento dell'indice BM25 con titoli e intestazioni di tabella (reindex, CPU); dimensione/forma delle finestre; l'unità restituita (frase/blocco invece di finestra fissa). Il 98% a 2K non è raggiungibile con queste leve (90,3% / 89,1% di partenza).

### Diagnosi del routing e correzioni pre-registrate (2026-11-26, sera)

**Routing (esterni).** Il prior di documento (BM25 sull'intera domanda) sceglie il documento giusto al primo posto: dev p2r1 82,7%, Luna-dev 86,0% (99,9% entro i primi 3); CUAD 98,8%; MAUD 99,5%; **ContractNLI 67,5%**; **PrivacyQA 59,8%** (documento `c37722`, 37 domande, 5%: nome comune «Keep»). Prova con prior ORACOLO (documento giusto forzato, solo diagnostica: usa l'oro): PrivacyQA head+prior 39,2 → 73,2% @2K, RRF 79,9 → 99,0% @12K; ContractNLI head+prior 61,8 → 89,2% @2K (90,8% @12K). Quindi il divario su PrivacyQA e ContractNLI è soprattutto di routing; MAUD è un problema dentro il documento. Con l'oracolo l'RRF resta peggiore della head sola a 2K (ContractNLI 62,7 contro 89,2): il ramo BM25 a blocchi pesca da tutti i documenti.

**Buchi della soppressione dei picchi.** `scegli_finestre` sopprime i token a distanza <96 da un picco ma restituisce ±48: i token a distanza 48–95 non possono mai diventare picchi né sono coperti. Misura sul dump: a 12K, 25/44 miss (p2r1) e 18/29 (Luna-dev) hanno ≥50% dei token oro in tali buchi; a 2K 33/108 e 22/101; su tutte le domande 57/1115 e 47/926 (circa 5%) hanno ≥50% dell'oro nei buchi.

**Correzioni pre-registrate** (nessun'altra; validazione a 2 blocchi per documento, IC bootstrap a cluster, stop sotto 1 punto a 2K; dump su finestre da 32K):

| Variante | p2r1 @2K | Luna-dev @2K | @12K p2r1 / Luna | Verdetto |
|---|---|---|---|---|
| **NMS48**: raggio di soppressione 48, 300 finestre head | **+1,35 [+0,47; +2,25]** (A +1,66, B +1,10) | **+1,30 [+0,33; +2,35]** (A +0,64, B +1,97) | **+2,60 [+1,56; +3,64]** / **+1,84 [+1,00; +2,82]** | supera la soglia |
| R1: prior sul punteggio del ramo BM25 | +0,09 [−0,19; +0,38] | +0,32 [−0,34; +1,16] | 0,0 / 0,0 | stop |
| R2: routing dalla head sommato al prior | −0,54 [−1,07; −0,09] | −0,43 [−1,06; +0,11] | 0,0 / −0,1 | stop |
| R2b: routing solo dalla head | −2,87 | −2,70 | −0,1 / −0,65 | peggiora |

Recall con NMS48 (p2r1 | Luna-dev) @1K/2K/4K/8K/12K: 85,0 / 91,7 / 94,7 / 97,7 / 98,7 | 83,6 / 90,4 / 95,6 / 98,1 / 98,7 (prima: 83,9 / 90,3 / 93,5 / 95,7 / 96,1 | 81,7 / 89,1 / 93,3 / 95,8 / 96,9). Attribuzione (informativa, non registrata): raggio 48 con le sole 150 finestre dà già @2K 91,75 (p2r1) e 91,04 (Luna-dev): il guadagno a 2K viene dal raggio, non dalle finestre oltre la 150ª. Costo della ricerca dei picchi su GPU: 12 ms (raggio 96, 150), 14 ms (48, 150), 24 ms (48, 300). Con G1 entrano nel budget 12K 139–141 finestre con ~87–88 token nuovi ciascuna (prima 128 e 96). **Da confermare** su domande esterne non ancora viste (577 ContractNLI, 3.634 CUAD) prima di adottarla.

**Conferma di NMS48 sugli esterni** (`runs/2026-11-26-esterno-g1-*/`, nel codice flag `--g1`; la variante è chiamata NMS48 per non confonderla con il gate G1 del progetto, solo sistema nostro, corpus intero di ogni sorgente, domande NON usate per sviluppare NMS48: tutte le non campionate; differenze in punti, IC 95% bootstrap a cluster per documento):

| Sorgente (domande nuove; documenti) | RRF @2K | RRF @12K | Head + prior @2K | Head + prior @12K |
|---|---|---|---|---|
| ContractNLI (577; 93) | 55,5 → 57,7: **+2,3 [+0,7; +4,1]** | 80,8 → 85,1: **+4,3 [+2,5; +6,2]** | 61,4 → 70,4: **+9,0 [+6,4; +11,7]** | 73,5 → 84,1: **+10,6 [+7,6; +13,6]** |
| CUAD (3.634; 459) | 57,8 → 58,8: +0,9 [−0,0; +1,9] | 94,3 → 96,6: **+2,3 [+1,7; +2,9]** | 76,2 → 80,5: **+4,3 [+3,6; +5,2]** | 93,2 → 97,7: **+4,5 [+3,8; +5,3]** |
| MAUD (1.276; 150) | 21,7 → 23,6: **+1,9 [+0,9; +2,9]** | 50,1 → 55,9: **+5,8 [+4,1; +7,5]** | 27,2 → 29,3: **+2,1 [+1,0; +3,3]** | 56,7 → 63,0: **+6,3 [+4,7; +8,1]** |
| PrivacyQA (194, già viste: osservato, non confermato) | 36,1 → 36,1 | 79,9 → 86,6 | 39,2 → 41,2 | 66,0 → 75,3 |

NMS48 non peggiora in nessuna cella; a 12K l'intervallo esclude lo zero su tre sorgenti su tre confermabili; a 2K l'RRF guadagna da +0,9 (CUAD, al limite) a +2,3. Nota: le domande LegalBench non campionate (577 ContractNLI, 3.634 CUAD, 1.276 MAUD) sono ora usate per la conferma di G1: non sono più «mai viste» per lo sviluppo del riaddestramento. Sugli esterni la head sola con G1 batte l'RRF di produzione a 2K (CUAD 80,5% contro 58,8%; ContractNLI 70,4% contro 57,7%): il ramo BM25 a blocchi resta il punto debole su questi dati (ipotesi del prefisso fisso delle domande, non verificata).

## 14. Quali token punta la head (2026-11-26, solo analisi, nessun intervento)

`scripts/analisi_token.py`, `runs/2026-11-26-analisi-token/risultati.json`. Punteggio grezzo per token (prima dello smoothing, senza prior) su tutto il corpus di 5,44M token, 2.041 domande (p2r1 + Luna-dev), top-50 per domanda; 57.173 token esclusi dalla maschera (marcatori di pagina e a capo isolati) non contati. Controllo di coerenza: i primi 5 picchi ricalcolati coincidono con il dump su 20/20 domande per insieme. Lift = quota tra i top-50 / quota nel corpus; precisione = quota dei token di quella classe, tra i top, che cadono nell'oro ±48 token.

| Classe | Corpus | Lift globale (p2r1 / Luna) | Lift dentro il documento oro | Precisione dentro il documento oro |
|---|---|---|---|---|
| `.` | 3,3% | **3,8 / 3,7** | 2,5 | 9,6% (parole 9,5%) |
| `
` | 6,5% | 1,5 / 1,2 | 1,3 | 10,9% |
| `:` | 0,3% | 1,6 / 1,1 | 1,4 | 17,0% |
| `;` | 0,2% | 2,4 / 2,0 | 2,2 | 12,6% |
| `,` | 3,0% | 0,7 / 0,6 | 0,7 | 19,1% |
| numeri | 16,0% | **0,4 / 0,35** | 0,4 | 11,8% |
| parole | 61,7% | 0,9 / 1,0 | 1,05 | 9,5% |

- **Il punto `.` è l'unica classe nettamente sovra-rappresentata** (12,5% dei top-50 contro il 3,3% del corpus), ma dentro il documento oro la sua precisione è uguale a quella delle parole: segna le frasi, non è rumore. `
` e `:` sono poco sovra-rappresentati (lift 1,2–1,6) e precisi quanto o più delle parole: nessuna evidenza che siano un difetto.
- **Numeri sotto-rappresentati** (lift 0,4: il 16% dei token, il 6% dei top), e le tabelle sono 13 dei 39 miss a 12K: da tenere presente per le risposte numeriche.
- **Hub indipendenti dalla domanda:** pochi token precisi (per lo più `.`, `
`, `0`) entrano nel top-50 globale di 13–25 domande il cui oro è in un altro documento (es. posizioni nel manuale Epson RC800-A e in manuali LG/Endress+Hauser). Solo il 60% delle domande (673/1115) ha almeno un token del top-50 globale entro ±48 dall'oro. Non misurato quanto questi hub pesino sul risultato finale: il prior di documento (+15 punti alla head sola) potrebbe in parte compensarli.
- **Near-miss** (62 domande, restituito entro 400 caratteri ma copertura <50% a 2K): il token col punteggio massimo dentro il documento oro cade a più di 96 token dall'oro nell'85% dei casi (66% per le domande riuscite) e solo il 3% dentro l'oro (22% per le riuscite). **L'ipotesi «il picco sta sull'etichetta/sui due punti subito prima della risposta» non è supportata** (0% a 1–32 token prima). Cautela: è il massimo grezzo nel documento, non il picco della finestra restituita.
- **Nessun intervento sulle classi** (mascherare `
`, `:` o la punteggiatura): i dati non mostrano classi sovra-rappresentate E imprecise. Un'idea più mirata, non provata: correzione degli hub (sottrarre a ogni token il suo punteggio medio su un insieme di domande di sfondo), da pre-registrare e validare a 2 blocchi con la regola di stop sotto 1 punto a 2K.

## Requisiti dichiarati dall'utente e regole sui benchmark (2026-11-26)

- **Qualità:** «≥90% dei token corretti ottenuti a 2K» (in discussione). Non è ancora fissato se significhi la copertura media dei token oro oppure la quota di domande con ≥90% dei token; si riportano entrambe. Valori attuali del sistema di produzione con NMS48 sul dev (che nomina il documento): copertura media @2K 91,1% (p2r1) e 89,7% (Luna-dev); domande con il 100% dei token 87,9% e 86,4%. Sugli esterni (RRF, @2K, copertura media): ContractNLI 55,2%, CUAD 58,4%, MAUD 26,7%.
- **Domande reali:** tipicamente non nominano il documento, possono essere multi-hop, usare dati tabellari e grafici; lingue principali italiano e inglese, il sistema deve poter essere multilingua. Il dev attuale nomina il documento per costruzione e condivide il generatore con il training: l'utente lo considera troppo facile e per ora lo ignora; i numeri principali sono quelli esterni.
- **Regola:** nessun benchmark esterno deve entrare nel training né in alcun algoritmo (nemmeno per scegliere pesi, fusione, routing o regole). Gli esterni servono solo a misurare. NMS48 è stata decisa sul dev e solo confermata su LegalBench-RAG con una regola fissata prima; nessun parametro è stato impostato sugli esterni, ma LegalBench è stato letto per diagnosi (routing, ramo BM25 debole) e non è più un test puro.
- **Proposte ritirate perché usavano dati esterni per scegliere algoritmi:** R1 valutato sugli esterni, selettore di fusione validato su metà LegalBench, router denso testato su PrivacyQA, diagnosi del prefisso BM25 e controllo dei nomi delle parti su ContractNLI. Si rifanno, se serve, su dati nostri più difficili.
- **Ordine di lavoro concordato con l'advisor:** (0) documentazione; (1) NMS48 come configurazione di riferimento; (2) dev difficile nostro: versione senza nome dell'emittente (nuovi qid per evitare la cache delle domande, controllo di fuga: accuratezza top-1 del prior sul set senza nome, rimozione delle domande ambigue tra documenti) e sottoinsieme dove il BM25 sbaglia; (3) richiesta quota Luna in parallelo per domande senza nome, a bassa sovrapposizione lessicale, tabelle, poi multi-hop e grafici; (4) misura del sistema e delle baseline (anche chunk 256/128) sul dev difficile; (5) leve a basso costo solo sul dev difficile (selettore di fusione, R1, correzione degli hub, router denso come informazione); (6) tetto del reranker sulla fetta semantica del dev difficile; (7) riaddestramento a gate (cache hidden 86 GB, E1, E2 solo se il tetto lo giustifica, E3, E4); (8) misura esterna pulita su QASPER e FinanceBench, una volta «prima» e una alla fine.

## 15. Cosa resta aperto

- Bootstrap appaiato G3 con `decide()` di [04](04-protocollo-di-valutazione.md) (qui le differenze con IC sono già in §6, ma non la decisione formale del protocollo).
- Baseline "ibrido senza reranker" (veloce, per il confronto di latenza: oggi le baseline hanno il reranker o il solo denso); rimisurare il tempo del backbone a priorità alta.
- Chunk RAG con chunk più piccoli (256/128).
- Verifica su GPU del prefill a blocchi e dei documenti oltre 262K token; `test` intatto.
- Controllo umano delle domande; 11 documenti train da ricostruire.
- Documenti `controllo_facile`: sono i 389 contratti CUAD, tenuti **in train per scelta esplicita e reversibile** (`data/splits/dataset.json`), mai in dev/test e mai usati per la sintesi. Aggiungerli come "più documenti" significherebbe un cambio di dominio (contratti legali in inglese) e il ribaltamento di quella decisione.

## 16. Dev v2 (dev1, domande p4 senza nome del documento), 2026-11-27

Dataset: `data/synth-v2/dev-p4-luna-dev1/` (811 domande Luna: 499 puntuali, 268 tabelle, 44 multihop2; 51 documenti dev); specifica in [08](08-dataset-v2.md). Validazione completa con Luna (giudice di qualità + concorrenti in base): in regime `grande` risultano valide 516/811 (scartate: 126 «non risponde», 88 ambigue, 93 duplicate in base, multihop2 valide 17/44). Sistema: NMS48 + prior di documento, finestre 32K, 300 finestre head + 400 BM25 (script `scripts/valuta_dev_v2.py`, dump `runs/2026-11-26-dump-p4dev1-w32k`, risultati `runs/2026-11-27-valuta-dev1/`). Domande a singolo salto, bootstrap per documento.

| Insieme | n | recall@2K | recall@12K | ≥90% token @2K |
|---|---|---|---|---|
| grande, tutte (non validate) | 767 | 75,0 [70,6; 79,8] | 88,5 | 73,0 |
| grande, valide | 499 | 75,4 [69,6; 80,9] | 89,0 | 73,9 |
| tipica, valide (*) | 2307 coppie | 88,6 [85,0; 91,6] | 92,6 | 86,6 |
| difficile, valide (*) | 1917 coppie | 87,0 [83,2; 90,5] | 92,6 | 85,2 |

(*) Lista RRF del dump filtrata ai documenti della base: head, BM25 e prior non sono ricalcolati sulla sola base. È una stima, non la misura vera; il ricalcolo per base resta da fare.

Fette (grande, valide, @2K): puntuali 78,5, tabelle 69,2; italiano 69,8, inglese 79,9; sovrapposizione lessicale bassa 57,3, media 77,3, alta 95,2.

Lettura: togliere le domande non valide NON alza il recall (75,0 → 75,4): il crollo rispetto al dev vecchio (~90% @2K) è reale e dovuto alla difficoltà (niente nome del documento, bassa sovrapposizione lessicale, 51 documenti simili), non al rumore del generatore. I punti deboli sono sovrapposizione bassa, tabelle, italiano e il routing di documento (prior top-1 38%). Il 98% richiesto a 2K è molto lontano su questo dev. Il multihop2 non è misurato (serve la metrica a più span).

## 17. Baseline RAG, cross-lingua ed esterno QASPER «prima» del retraining v2 (2026-11-27)

- **Dev1, 767 domande a singolo salto, recall@2K / @12K:** nostro (NMS48+prior) 75,0 / 88,5; RAG ibrido + reranker (512/64) 76,1 / 90,7; chunk + reranker 71,7 / 83,1; chunk denso 48,9 / 75,0; late chunking (jina-v3) 44,1 / 62,3.
- **Confronto appaiato sulle 499 valide (nostro → ibrido, differenza in punti, IC 95% per documento):** @2K +2,6 [-2,7; +7,8] (n.s.); sovrapposizione lessicale bassa +13,5 [+3,8; +23,2]; media +0,6; alta -8,3 [-15,2; -2,3] (il nostro è migliore); italiano +5,3 [-1,2; +12,3]; inglese +0,4; tabelle +4,1.
- **Cross-lingua (domanda tradotta nell'altra lingua, 767):** nostro 7,0% @2K (prior di documento top-1 2%; BM25 vincolato alla lingua), ibrido 52,2, chunk + reranker 56,2, denso 34,9, late chunking 35,1. Il sistema attuale non è multilingua in questo senso.
- **QASPER (dev, 870 domande su 281 articoli; CC BY 4.0):** nostro NMS48 33,9 / 50,1; ibrido 29,5 / 46; BM25 a blocchi 21,0 / 34,7.
- Strumenti: `scripts/valuta_dev_v2.py`, `scripts/confronta_dev_v2.py`; dati in `runs/2026-11-27-valuta-dev1*`, `runs/2026-11-27-confronto-nostro-vs-ibrido`.
