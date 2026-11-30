# 14 — Meccanismi dell'LLM non usati e programma QRHead (2026-11-27)

Origine: richiesta dell'utente di costruire la QRHead «anche se richiede tempo» (la velocità di elaborazione e di query deve restare sensata) e di esplorare con l'advisor e un agente Astra 6.2 meccanismi matematici dell'LLM non ancora usati. Pre-registrazioni: `runs/2026-11-27-qrhead/PREREG.md` (programma QRHead a cancelli, budget di velocità fissati prima) e `runs/2026-11-27-sonde-meccanismi/PREREG.md` (sonde). Brief e risposta di Astra: `.agentflow/runs/2026-11-27-astra-meccanismi/brief.md`, `.agentflow/runs/2026-11-27-astra-meccanismi-run/result.json` (~0,51 $). Nessun esterno, nessun commit.

## 1. Risposta di Astra (sintesi)

* **Domanda di fondo (l'astrazione):** la head resta un buon *generatore di candidati*; non le si affida da sola il riordino. L'ipotesi «token indipendenti» è più precisa: i token indicizzati sono già contestuali (layer 0–12 inclusi i DeltaNet); si perde l'accesso separato alle letture/scritture delle attenzioni, e il punteggio grezzo è separabile (la lettura di «quale anno?» non cambia in funzione dell'intestazione trovata nel candidato). I layer 13–24 non partecipano. Il 93% su train contro 72% su documenti nuovi *(rettifica 2026-11-29: il 93% su `train40` era sulle stesse 691 domande di training, v. `docs/06 §3`)* è un argomento contro un altro ciclo di training identico, non prova che il layer 12 sia sbagliato.
* **Domanda che «compra» le prime ore GPU:** una lettura nativa *fattorizzabile* (domanda e documento codificati separatamente) conserva il vantaggio della lettura *congiunta*? Se no, salvare più K per token paga il costo senza comprarne la proprietà.
* **Sei sonde**, ciascuna con argomento, controevidenza, costo, falsificazione e arresto (dettagli in PREREG sonde §3): (1) lettura QK nativa isolata contro congiunta; (2) OV con gate; (3) stato DeltaNet come prior di documento; (4) likelihood causale della domanda dato il testo; (5) sink e direzioni outlier; (6) embedding tied (logit lens) lato domanda. **Escluse:** MTP (la presenza nel checkpoint non è un punteggio di rilevanza), gradienti (serve prima scegliere quale score spiegare), MLP come memoria chiave-valore (già dentro h¹²).
* Le cinque ipotesi dell'advisor (stato DeltaNet, competizione softmax, attivazioni massive/hub, logit lens, OV) sono coperte dalla lista; la likelihood è nuova rispetto all'advisor. Nessun secondo giro.

## 2. Programma QRHead: esito (agente di codice con la PREREG come contratto; `runs/2026-11-27-qrhead/`)

**Cancello A — deviazione dichiarata.** `query_rows_attention` (modello a 24 layer, bf16, 48 teste) contro l'eager del modulo: errore relativo 0,94–1,21e-2; **supera la tolleranza preregistrata di 1e-2** sui layer 7, 11, 15, 19 (1,03/1,10/1,09/1,21e-2). Replicando l'aritmetica dell'eager la differenza è 1e-8..2e-5 e in fp32 il test passa a 1e-4: l'errore è arrotondamento bf16 dell'eager, non la formula. I test automatici usano 2e-2 (confronto grezzo) e 3e-2 (cache contro monolitico), fissati dopo aver misurato il pavimento del rumore: **deviazione dichiarata, non «passato»**. Dopo l'esito del C non decide nulla.

**Cancello B — passa.** 200 esempi di training (uno per documento, ritaglio di 8.192 token, nessun documento di dev1 o della fetta), Jaccard top-16 tra le due metà 0,778 (media su 200 divisioni 0,852). Le top-16 cadono ai layer 15 (×6), 11 (×4), 19 (×4), 7 (×1), 23 (×1), **nessuna al 3**: servirebbe il backbone a 24 layer. Massa ICR della prima testa 0,207 contro 0,0045 a caso. K necessarie ~5 KB/token (5 layer × 1 KB fp16): **oltre il tetto di ~4 KB/token del §0** (~28 GB per 5,4M token): lo storage era fuori budget anche se il C fosse passato.

**Cancello C — NON passa.** Su dev1 (499 valide, 50 documenti), ristretto al documento oro, budget 2K, IC per cluster di documento:

| sistema | recall@2K | q90@2K | rango medio |
|---|---|---|---|
| QRRetriever in-context (ICR grezza, primario) | 83,4 [78,3; 88,1] | 79,0 | 13,75 |
| QRRetriever (norm. per finestra, secondario) | 82,0 | 76,8 | 15,27 |
| RRF produzione, head calda | 95,0 [92,5; 97,0] | 93,4 | 5,93 |
| RRF produzione, head vecchia | 88,2 | 86,2 | 8,74 |
| head calda, solo lista head | 94,0 | 90,4 | 4,21 |
| head vecchia, solo lista head | 79,0 | 74,1 | 10,07 |

**QR − caldo (RRF): −11,6 [−16,0; −7,2]**, q90 −14,4; criterio preregistrato (≥ +3 con limite inferiore > 0): **non passa**. Descrittivo: tabelle 72,8 contro 94,1; puntuali 88,8 contro 95,5.

*Limiti da riportare:* (i) il comparatore RRF include BM25 e la head è stata addestrata su domande dello stesso generatore (Luna): il suo 95% dentro il documento può essere gonfiato dallo stile; è un limite, non motivo di rifare il test; (ii) le liste ristrette hanno in media ~107 finestre per la head contro 284 per QR, quindi i ranghi non sono su liste uguali; (iii) QR − head vecchia (solo lista) = +4,4 [−0,7; +9,5] **non è il comparatore preregistrato e l'IC include lo zero: non è un risultato**; (iv) punteggio primario scelto dall'agente e congelato prima di eseguire (`costanti_congelate.json`): ICR grezza; NMS con raggio 48 e 300 picchi come i dump.

**Velocità (nel budget, ma irrilevante dopo il C):** prefill a 24 layer 8.907 token/s (benchmark isolato, 3 ripetizioni; 9,1–9,6K nel run intero); attenzione sul prefisso per domanda 142–145 ms con prefisso 32K (quasi indipendente dal numero di teste), 53–56 ms con 8K. Un secondo stadio *condizionato sul passaggio* con attenzione nativa costerebbe un forward a 24 layer per candidato: ~128 finestre × ~130 token ≈ 16K token a ~9K token/s ≈ 1,8 s per query, contro il limite di 600 ms: **non servibile**.

**Decisione (regola scritta prima):** il segnale della lettura nativa a freddo non giustifica un'indicizzazione; **si ferma**, cancello D non eseguito, **nessuna H3** in docs/13 §6. Non si ripara con un RRF di QR con la produzione sulle liste salvate (`cancello_c/qr_finestre.jsonl`): sarebbe riparare un cancello fallito guardando i risultati.

## 3. Conseguenze per le sonde

Il cancello C ha misurato la lettura congiunta nativa *sotto* la head addestrata: non c'è un vantaggio congiunto che una lettura isolata possa conservare, e il ramo «secondo stadio condizionato» è inservibile per latenza. Quindi: **sonde 1 e 2 chiuse**; l'ablazione dei canali K nativi della sonda 5 resta solo come diagnostica opzionale in fondo alla coda; **restano in cima la 3 (stato DeltaNet come prior di documento) e la 6 (logit lens lato domanda)**, perché mirano alla scelta del documento, che il C non ha toccato ed è la debolezza misurata (prior top-1 ~38–41%; circa un quarto dei miss di ordinamento è un documento sbagliato); la **4 (likelihood)** resta come docente/diagnostica sotto di esse. Dettagli nell'addendum datato della PREREG sonde (§7).

## 4. Latenza di base della produzione (MISURATA, GPU libera, 2026-11-27; sostituisce la stima precedente)

Codice di `sistema_finale.py` non modificato (`scripts/latenza_base.py`), checkpoint `indexer-32k`, λ=0,5, 240 domande (20 di riscaldamento, 220 misurate), sottoinsiemi di dev a seme fisso. Dati: `runs/2026-11-27-latenza-base/tempi.json`.

| corpus | p50 ms | p95 ms | p99 ms |
|---|---|---|---|
| 0,24M | 34,9 | 43,5 | 56,0 |
| 1,0M (giro 1 / ripetizione) | 45,6 / 44,3 | 83,5 / 64,2 | 94,5 / 79,5 |
| 2,0M | 62,8 | 96,5 | 124,9 |
| 5,44M (giro 1 / ripetizione) | 107,4 / 103,3 | 142,7 / 141,4 | 164,6 / 157,0 |

A 1M il p50 (44–46 ms) sta sotto i 50 ms di docs/05; il p95 no (64–84 ms, instabile tra i giri; il limite non specifica quale percentile). Scomposizione a 1M (p50): tokenizzazione 0,2 + forward della domanda a 12 layer 20,2 + head/BM25 documenti/prior 1,2 + punteggi+smoothing+picchi 21,0 + BM25 a blocchi e RRF 3,0. Solo i punteggi scalano (13,4 ms/M, di cui 11,4 dai punteggi della head; R² = 1,00); il forward ha coda larga (p95 25–46 ms). **Estrapolazione lineare a 10M, non misurata:** p50 ≈ 171 ms, p95 ≈ 210–230 ms (intorno al limite di 200 ms per lo stadio 1, probabilmente appena sopra); il tetto «singolo hop p95 ≤ 600 ms» non è verificabile senza secondo stadio. La stima precedente (~66 ms p50 a 1M) era sbagliata per eccesso: il forward vale 20 ms, non 41. Conseguenza: i budget di query delle prossime sonde si misurano contro questa base.

## 5. Sonda 3 — stato DeltaNet come prior di documento: CHIUSA (arresto del PREREG §3.3)

Stati continui di 9 layer DeltaNet per documento (`src/ar/model/stato_deltanet.py`, `scripts/sonda3_stati.py`; lettura `o = Sᵀq`, orientamento verificato su modello piccolo fp32 e sul reale in bf16, errore 0,2–0,9%); 399 stati (348 train + 51 dev), ~3,6 GB, 83 min su 3 processi. Layer scelto **solo sul train** prima di toccare dev1: **L1** (top-1 di routing 2,3%). Dev1 guardato una volta, configurazione bloccata, 499 domande.

| | top-1 | top-3 |
|---|---|---|
| train (344 documenti): BM25 | 16,3 [12,3; 20,7] | 28,7 |
| train: stato L1 | 2,3 [0,7; 4,3] | 5,7 |
| train: fusione RRF 1:1 | 6,2 [3,7; 9,0] | 16,3 |
| dev1 (51 documenti): BM25 | 41,3 [34,0; 48,8] | 62,1 |
| dev1: stato L1 | 9,4 [4,6; 15,2] | 24,8 |
| dev1: fusione RRF 1:1 | 21,9 [14,1; 29,9] | 44,6 |

Δ appaiato (IC per documento): dev1 fusione − BM25 **−19,3 [−27,3; −11,2]** top-1, stato − BM25 −31,9 [−40,6; −22,5]; train fusione − BM25 −10,2 [−14,8; −5,8]. Δ < 0 con IC lontani da zero su train e dev1: **si chiude, senza varianti né riparazioni**; il gate G (recall@2K) non è valutato perché non c'è motivo. Il decadimento non favorisce la coda (terzili dell'oro piatti). Esiste un segnale a coppie (L1 79,7% [75,0; 84,0] contro 50% del caso) ma non regge il routing tra 51 o 344 documenti.

*Deviazioni e limiti dichiarati dall'agente:* (1) **documenti oltre 262.144 posizioni** (50 di train, 8 di dev): lo stato è quello degli ultimi 262.144 token, non del documento intero (BM25 vede tutto); toccate 100 domande dev1 (27 con l'oro fuori dallo stato); la versione «oro coperto» dà lo stesso verdetto (stato 9,5%, fusione 22,6%); (2) `rifiuta_se_strata` bloccava per la porta 8080 (un server di trasferimento file, senza VRAM); l'agente ha usato una propria `guardia_gpu` senza modificare `gpu_guard.py`; Strata non è stato usato; (3) il throughput stampato nei log degli shard è sbagliato (~2,6K token/s reali per processo); (4) il tempo reale (83 min) ha superato la stima (45–60 min) per l'attenzione piena quadratica sui flussi lunghi. Residuo eliminabile: `runs/2026-11-27-sonda3/prova_throughput.py`.

## 6. Sonda 6 (logit lens lato domanda): CHIUSA; sonda 4 (likelihood causale): passa G sul vecchio, SOLO DOCENTE (2026-11-28)

Agente di codice con la PREREG come contratto; coppie congelate (SHA 450c6eab…f7db968b verificato prima di ogni numero); costanti, layer, suffisso e separatore scelti sul solo train e scritti prima di dev1 (`runs/2026-11-28-sonda6/`, `runs/2026-11-28-sonda4/`); dev1 guardato una volta per sonda; gate di riproduzione: produzione e S2 identiche per domanda al `per_question.jsonl` esistente (0 discordanze).

**Sonda 6.** 32 termini nuovi (non presenti nella domanda) dalla logit lens tied (suffisso «risposta», uscita finale; il layer 12 è inutile: 87–99% di pareggi), punteggio di finestra = somma idf dei termini presenti. Train, confondibili (n=580): 56,6 [53,5; 60,1] contro il controllo (termini appaiati per lingua e frequenza) 49,8: Δ +6,9 [+3,8; +10,1], l'arresto non scatta. Diagnostica: il 18% dei termini sono varianti morfologiche della domanda, il 26% non latini; tolte le varianti Δ scende a +4,0 [+1,5; +6,5]. **Dev1 (K=128, vecchio), recall@2K:** produzione 75,35, S2 77,15; nuovo da solo 49,5 (un riordino casuale darebbe 37,9); primario RRF(S2, nuovo) 73,95 = **−3,2 [−5,7; −0,8] vs S2**; caldo −5,2 [−7,7; −2,9]. **G non passa; sonda 6 chiusa.** Solo il forward a 24 layer costa 40,3 ms p50: sforerebbe comunque i 30 ms del riordino.

**Sonda 4.** L(W,q) media di log p(q_t | finestra di 96 token, «A question answered by the text above:», q_<t), teacher forcing, modello a 24 layer. Train, confondibili (n=580): **87,1 [84,1; 90,1]** (neg_bm25 81,3, neg_head 92,6, bassa sovrapposizione lessicale 80,6 [74,4; 86,5], tabelle 78,1, IT 87,1 / EN 87,0); l'arresto non scatta. **Dev1 (K=128), recall@2K, vecchio:** primario RRF(S2, nuovo) 83,8 = **+6,6 [+3,4; +10,1] vs S2**, +8,4 [+5,6; +11,5] vs produzione: **passa G**; anche nuovo da solo e RRF(produzione, nuovo). **Caldo:** RRF(S2, nuovo) 92,0 = +1,4 [−0,2; +3,0] vs S2, **non passa G**; nuovo da solo −1,2 [−3,3; +0,7] vs S2. **Costo: 923,5 ms p50 / 1.187,5 ms p95 per domanda a 128 candidati da 96 token (~16.000 token, ~17,3K token/s)**, fallback torch per DeltaNet; sfora i 30 ms del riordino e i 600 ms end-to-end. **Lettura: solo docente.** Il passo successivo possibile è distillarlo in uno scorer economico, non servirlo.

**Limiti dichiarati.** (a) Dev1 è set di sviluppo (vecchio primario, caldo di sensibilità): nessuna promozione senza la fetta, con propria PREREG; (b) l'esito della sonda 4 dipende dal checkpoint (vecchio sì, caldo no): con la head migliore il vantaggio sul riordino scompare (+1,4, IC sullo zero); (c) le finestre di dev1 hanno il 50% sotto i 96 token e sono state valutate sulla vista centrata di 96 token; (d) due letture di S2 esaminate (primario RRF(S2, nuovo), descrittiva RRF(produzione, nuovo)); (e) «passa l'arresto» letto come stima puntuale; (f) i confondibili del train sono lessicali per costruzione; (g) il forward di 24 layer usa il fallback torch dei DeltaNet (fla e causal_conv1d non installati), quindi la latenza è un'upper bound ragionevole non ottimizzata.

## 7. Bilancio del programma di sonde

QRHead (cancello C −11,6), sonde 1 e 2 (chiuse per conseguenza), **3 (−19,3 su dev1)**, **6 (−3,2 vs S2)**: nessun segnale nativo *servibile* migliora la produzione. L'unico che passa G, e solo sul checkpoint vecchio, è la **likelihood causale** (+6,6 vs S2), che costa ~0,9 s a domanda. Il collo di bottiglia misurato (ordinamento, scelta del documento) risponde dunque a un segnale di *lettura congiunta domanda+testo* (likelihood, e in precedenza la lettura nativa in-context), non a segnali indicizzabili per token o per documento: va tenuto presente nella nuova architettura. Sonda 5: non eseguita (solo diagnostica opzionale).

