# 11 — Consulto Astra 6.2 sul 80% chunk-free e sulla strada attuale (2026-11-27)

Richiesta dell'utente: capire come ottenere una pipeline chunk-free (attenzione, niente chunk) con almeno 80% sugli esterni e su altri benchmark generici; proposte con perché funzionano / perché potrebbero non funzionare; valutare se la strada attuale è la più promettente.

Processo: parere dell'advisor sul brief → brief scritto da me (tabelle di `docs/10` §1, regole ferme, metrica, cosa è fallito, leve mai provate) → **un solo round** con `gpt-6.2-astra` (thinking high, sola lettura, 190 s, ~0,30 $) → riassunto. Nessuna generazione, nessun training, nessun cambio di sistema. Nessun parere dell'advisor incollato nel brief (round indipendente). File: brief in `.agentflow/runs/2026-11-27-astra-80pct/brief_astra.md`; output completo in `.agentflow/runs/2026-11-27-astra-80pct/result.json`.

**Avvertenza:** le affermazioni di Astra sono ipotesi di un modello, non misure. I guadagni sono dati solo come segno (+ / ? / 0) perché non esiste una misura che li identifichi. Nessun numero nuovo è stato misurato.

**Decisione dell'utente (2026-11-27):** le proposte «al limite» sono ammesse: il ramo BM25 su blocchi di layout e i confini di frase/clausola/riga sono accettabili finché restano metadati di output e non unità indicizzate (la rappresentazione primaria resta una chiave per token).

## 1. Verdetto per sorgente (Astra; conferma `docs/10` §2 con due sfumature)

| Sorgente | Verdetto sull'80% @2K | Motivo |
|---|---|---|
| CUAD | fattibile, osservato solo con la sola head + prior (80,6, caldo 79,1), non con la pipeline di produzione (59,2) | serve una politica di output unica scelta sulla fetta interna; il margine è piccolo e potrebbe non confermare |
| ContractNLI | stretch credibile | oracolo di documento 61,8 → 89,2: il margine c'è, ma bisogna conservare i candidati del documento giusto senza oracolo |
| MAUD | fuori portata per la configurazione attuale; non dimostrato come limite del chunk-free | documento giusto al 99,5% ma 29,7% @2K: il problema è dentro il documento; serve uno scorer che richieda corrispondenze di più parti della domanda, o rappresentazioni diverse |
| PrivacyQA | **più scettico** del verdetto precedente | 7 documenti; anche con oracolo di documento fa 73,2 → migliorare sia discriminazione tra documenti sia selezione locale |
| QASPER | 40–50 ragionevole; 80 non supportato | neppure @12K (50,1) è vicino |
| IT↔EN | esperimento separato | 7% contro 52–56%; manca il confronto senza prior a parità di indice |

## 2. Proposte, tag chunk-free, perché sì / perché no

Tutte tranne la 6 e la 7 sono taggate «al limite» (ramo lessicale, riordino, confini d'uscita) e valgono se i confini restano metadati di output, non unità indicizzate. **Le cifre di GPU sono tetti proposti per un pilota (stop o ripianificazione al tetto), non durate stimate.** Verificato in `src/ar/indexer/head.py`: i pesi `w` della head sono lineari e non vincolati (nessuna softmax né ReLU), quindi con segno: l'ipotesi della proposta 2 è coerente col codice.

1. **Oracolo del pool e del budget** (diagnostica, 1 h GPU). **ESEGUITO il 2026-11-27 su CPU, risultati in [12](12-oracolo-del-pool-e-lingua.md): il 75–97% dei miss a 2K è di ordinamento (classe c); il riordino deve guardare ≥128 candidati.** Due oracoli: libero (token singoli) e *restituibile* (solo intervalli ammessi dal decoder, costo reale in 2.048 token). *Sì:* il 74% di «oro tra le prime 128» conta sovrapposizioni qualsiasi, non successi @2K. *No:* un oracolo a token sciolti da solo farebbe sembrare ordinabile un errore di confini. Decide l'ordine delle altre leve.
2. **Riordino multi-vettore con le chiavi esistenti** (4 h GPU). **ESEGUITO il 2026-11-27 (docs/12 §6): il criterio primario NON è superato (dev1 valide vecchio −2,81 punti, IC [−5,92; +0,41]); la variante S2 (RRF con l'ordine di produzione) è positiva ma secondaria, ipotesi per la fetta.** Max sui token del candidato per ogni vettore di query, dopo somma pesata sulle teste (pesi con segno). *Sì:* distingue clausole con lo stesso termine e qualificatori diversi; costo basso. *No:* un preambolo lungo può dominare; un massimo premia coincidenze isolate.
3. **Decoder di confini sotto budget** (2 h GPU). Alternative di output a frase/clausola/riga che competono per costo/beneficio; intestazioni di tabella da offset di layout. *Sì:* 57–62% dei miss è «vicino ma <50%»; è diverso dai fallimenti di ±48/96/192 perché i confini competono invece di allungare tutto. *No:* «vicino» può essere la clausola sbagliata.
4. **BM25 come proponente, non come voto** (4 h GPU). L'unione dei candidati viene riordinata dallo stesso scorer di attenzione, niente RRF finale. *Sì:* separa «inclusione» da «ordine». *No:* dev1 e QASPER premiano l'RRF; la testa potrebbe scartare di nuovo l'evidenza lessicale. Se non batte la produzione si tiene l'RRF.
5. **QRHead contrastiva da cache** (16 h GPU, 40 h lavoro). Chiavi K delle sole teste selezionate salvate in indicizzazione; attenzione della domanda meno una query neutra sugli stessi token; niente prefill a query time. *Sì:* segnale diverso dalla proiezione della head, attenua gli hub. *No:* se le Q efficaci richiedono stati condizionati sul documento l'approssimazione fallisce; la cache può costare più del riordino. Si fa solo se resta margine dopo la 2.
6. **Training su confondibili con target graduato sulla copertura** [pulita] (20 h GPU). *Sì:* mira a «documento plausibile ma errato» e «clausola adiacente ma insufficiente». *No:* il caldo ha già mostrato +9,4 su dev1 e −4,9 su MAUD; negativi falsi o target legato alla geometria peggiorano la generalizzazione.
7. **Probe bilingue prima di LoRA o 2B** (24 h GPU). Query tradotta con/senza prior, layer 12 contro altro layer. *Sì:* separa effetto della head da effetto del prior. *No:* se il problema è il prior, cambiare layer non serve.

Controllo [viola, solo riferimento]: chunk 512/64 + embedding + BM25 + reranker.

## 3. Benchmark generici (da verificare, non ancora scelti)

Candidati di Astra, tutti **[non verificato]** (licenza e release da controllare prima dell'uso): SQuAD v1.1 (EN), HotpotQA (EN multi-hop, fatti di supporto), SQuAD-it (IT), MLQA (multilingua), FEVEROUS (EN con tabelle). Limiti miei: sono per lo più paragrafi di Wikipedia (poco simili ai nostri documenti lunghi); **MLQA non include l'italiano** (7 lingue: en, ar, de, es, hi, vi, zh; verificato con una ricerca, [paper](https://arxiv.org/abs/1910.07475v3)), quindi per IT↔EN resta solo il test interno parallelo; per l'evidenza serve un oro a span, non solo a documento. La lista va rifatta con una verifica reale delle release prima di decidere.

## 4. È la strada attuale la più promettente?

Giudizio di Astra: **sì alla fetta interna congelata; no a un altro giro caldo/freddo, a interpolazione o fusione convessa come percorso critico**. Ragioni:
- Il caldo ha mostrato che il criterio che lo preferisce internamente (+9,4 su dev1) **non garantisce il trasferimento** (CUAD −1,5, MAUD −4,9).
- Il tetto «96,7%» dei miss conta sovrapposizioni qualsiasi, non successi @2K: serve una misura migliore prima di un nuovo modello.
- Prima va separato *dove* si perde (oracolo libero/restituibile): se manca già nel pool serve training/rappresentazione, non riordino; se è nel pool ma non restituibile serve il decoder; se è restituibile ma sotto budget serve il riordino.

## 5. Ordine proposto (8 passi, con stop)

1. Congelare fetta, controlli, metriche, costi, gate e sequenza; sigillare `test`.
2. Audit e doppi oracoli, incluso IT↔EN con/senza prior.
3. A pool fisso: multi-vettore **oppure** decoder per primo, in base al margine.
4. BM25 come proponente contro RRF, solo se preregistrato.
5. QRHead da cache, solo se resta margine e il pilota rientra nel budget.
6. Training su confondibili dove manca evidenza nel pool; probe bilingue per IT↔EN.
7. Bloccare una sola configurazione; test interno solo al G3.
8. Misurare gli esterni una volta; nessuna correzione in base all'esito.

Gate comune: Δ ≥ 1 punto @2K con limite inferiore dell'IC > 0 (bootstrap per famiglia documentale, coppie tradotte insieme), nessun calo globale > 1 punto, guardrail su dev vecchio e dev1, p95 di prodotto.

## 6. Dove le proposte sono deboli (valutazione mia)

- **Nessuna stima numerica**: i guadagni sono solo segni. Dopo l'oracolo (passo 2) vanno sostituiti con misure.
- **Quasi tutto «al limite»**: le leve più promettenti (riordino, decoder, BM25 proponente) sono chunk-free solo se si mantiene la definizione del §2 del brief.
- **L'80% su tutti non è promesso**: Astra lo dice esplicitamente per MAUD, QASPER, PrivacyQA.
