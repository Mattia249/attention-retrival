# 10 — Piano per portare la qualità sugli esterni verso l'80% (consultazione advisor + Sol 6.2, 2026-11-27)

Richiesta dell'utente: valutare con l'advisor e con un advisor esterno (Sol 6.2 = `gpt-6.2-sol`, via agentflow) i modi migliori
per arrivare a ~80% sui benchmark esterni, **in modo generico** (niente training sui dati di validazione, niente fix specifici
per quei benchmark). Idea già suggerita dall'utente: alzare le dimensioni dell'indice (qui solo **stimata**, non validata).

Processo: round 1 indipendente (Sol sul brief, advisor sul transcript) → tabella per stadio (CPU, 15 summary) → round 2 con
critica incrociata (Sol riceve brief corretto, le mie idee e la posizione dell'advisor) → riconciliazione finale con l'advisor.
Costo Sol: ~0,20 $ (0,143 + 0,056). Nessuna generazione, nessun training, nessun cambio di sistema.
File di lavoro: `C:\Users\Matti\.claude\jobs\a87d43c5\tmp\{brief_miglioramento.md, sol_r1.txt, sol_r2.txt, r2_prompt.md}`.

## 1. Diagnosi: la fusione pesa quanto la testa (risultato già noto, riconfermato)

recall@2K (%) per stadio, configurazione di produzione (`*_g1` = NMS48, 300 picchi): testa+prior vs BM25+RRF+prior.

| benchmark (n) | ckpt | testa+prior | RRF+prior | RRF − testa |
|---|---|---:|---:|---:|
| CUAD (4034) | prima / caldo / freddo | 80,6 / 79,1 / 67,0 | 59,2 / 55,6 / 48,5 | −21,4 / −23,5 / −18,5 |
| ContractNLI (977) | prima / caldo / freddo | 68,9 / 69,5 / 70,3 | 56,0 / 52,9 / 55,9 | −12,9 / −16,6 / −14,4 |
| MAUD (1676) | prima / caldo / freddo | 29,7 / 24,8 / 16,6 | 24,3 / 20,3 / 13,1 | −5,4 / −4,5 / −3,5 |
| PrivacyQA (194, 7 doc) | prima / caldo / freddo | 41,2 / 44,3 / 46,9 | 36,1 / 40,2 / 41,2 | −5,1 / −4,1 / −5,7 |
| QASPER (870) | prima / caldo / freddo | 27,7 / 30,0 / 28,4 | 33,9 / 34,3 / 34,0 | **+6,2 / +4,3 / +5,6** (BM25 solo 21,0; RAG ibrido 29,5) |

- Il divario CUAD (testa 80,5 vs RRF 58,8) **era già in `docs/06`** come confronto storico appaiato; la proposta di usarlo fu ritirata perché
  scegliere la fusione sugli esterni è selezione sugli esterni. Qui è **riconfermato**, non una scoperta.
- Il v2 ha peggiorato la testa sui legali: caldo −1,5 (CUAD), +0,6 (CNLI), −4,9 (MAUD) a testa+prior. Il regresso è più piccolo di quanto
  sembri guardando solo la pipeline fusa; la fusione amplifica la perdita.
- **Dev interno dev1 (caldo, 499 valide, @2K, lista dal dump; `head` = testa + prior λ=0,5 + NMS48, stessi parametri di quella data a RRF: confronto appaiato):**
  RRF 84,8 · testa 82,4 · BM25 60,5. Internamente la fusione **aiuta** (+2,4); sugli esterni legali **costa** 13–23. Il dev1 non discrimina:
  qualunque scelta fatta guardando solo dev1 riprodurrebbe il punto cieco.
- Letteratura: Bruch et al. 2022 ([2210.11934](https://arxiv.org/abs/2210.11934)): RRF è sensibile alla qualità dei retriever fuori dominio, la combinazione convessa
  (punteggi normalizzati) è più robusta. BM25 con query lunghe e termini molto frequenti nel documento può spendere budget sui blocchi sbagliati (ipotesi, non provata qui).
- Altre cause indicate da Sol: (a) trovare il picco non basta a coprire lo span (119/209 miss storici avevano testo restituito entro 400 car dall'oro ma copertura insufficiente; espandere tutte le finestre costò 1,1–1,3 punti: NMS48 è già in baseline); (b) la loss `tok_cross` premia la massa totale nello span, non la copertura sotto budget; (c) cross-lingua 15–18% contro 52–56% del RAG è un problema separato, non lo risolve più BM25.

## 2. Fattibilità (concordata fra Sol, advisor e me)

L'**80% su tutti gli esterni non è credibile con lo scorer attuale**. Fasce di pianificazione @2K dopo un ciclo riuscito (non criteri di selezione, non intervalli statistici):

| benchmark | oggi (prima / caldo, pipeline) | testa + prior | pipeline | giudizio |
|---|---:|---:|---:|---|
| CUAD | 59,2 / 55,6 | 80–86 | 78–86 | **80% raggiungibile** (la testa è già a 80,6), ma solo se una fetta interna giustifica togliere peso a BM25 |
| ContractNLI | 56,0 / 52,9 | 71–78 | 70–80 | 80% è uno stretch |
| MAUD | 24,3 / 20,3 | 34–43 | 35–45 | **80% fuori portata** (@12K la testa fa 48,7; serve uno scorer/rappresentazione diversa) |
| PrivacyQA | 36,1 / 40,2 | 50–60 | 49–62 | molto incerto: 7 documenti = 7 cluster |
| QASPER | 33,9 / 34,3 | 34–44 | 40–50 | realistico 40–50 |

Ricorda: 80% di domande con ≥50% del primo span non è «≥90% dei token oro»; per multi-hop e tabelle servono metriche per span e riga+intestazione.
L'oracolo da misurare è **l'oracolo @2K sul pool** (si possono coprire ≥50% dello span con ≤2K token unici scelti fra i candidati?): se <80%, riordinare non basta.

## 3. Elemento di gating: la fetta interna (da congelare PRIMA di misurare)

Poiché dev1 e il vecchio dev preferiscono RRF e il caldo, mentre gli esterni dicono l'opposto, **nessun esperimento CPU (fusione, interpolazione, geometria)
può essere deciso su dev1**. Serve una fetta interna nuova della **stessa forma generica** (non copiata dagli esterni): query lunghe con preambolo
ricco di entità e distrattori; forma di richiesta (non interrogativa) e ricerca per categoria; evidenza ≥400 caratteri; query senza nome del documento;
coppie sulla stessa evidenza (breve/lunga, con/senza nome, IT↔EN). ~800–1.200 query su famiglie documentali disgiunte, set di sviluppo + conferma,
un generatore diverso da quello del training, audit cieco di 100–150 esempi, esclusi i 389 `controllo_facile` CUAD.

**Pre-registrazione (da rispettare):**
1. Spec di generazione e split per famiglia fissati prima di vedere un solo risultato.
2. Regola di promozione: IC appaiato per famiglia documentale del guadagno primario (recall@2K sulla fetta) > 0; nessuna regressione > 1 punto su dev1 e sul vecchio dev; p95 entro il limite di prodotto.
3. Se sulla fetta testa-vs-RRF non mostra il divario, **non si modifica la fetta finché non lo mostra** (sarebbe selezione sugli esterni per altra via): si accetta il risultato.
4. Esterni misurati **una sola volta** a sistema bloccato; LegalBench già ispezionato va dichiarato confronto storico.

## 4. Elenco unico ordinato (guadagno × probabilità / costo)

Guadagni = ipotesi in punti @2K sulle fette interne pertinenti; **non si sommano**. Tutte [GENERICA] salvo indicazione.

| # | Intervento | Costo | Note |
|---|---|---|---|
| 0 | **Fetta interna congelata** (§3) | quota Luna/GPT per ~1K query + audit; **richiede il via dell'utente** (stessa cosa del piano precedente) | prerequisito di tutto il resto |
| 1 | Audit a pool fisso: testa/BM25/RRF × prior × NMS; oracolo documento e oracolo copertura @2K sui pool | 0–1 h, CPU | diagnosi: manca dal pool, è mal ordinato o tagliato in uscita? |
| 2 | Fusione convessa con punteggi normalizzati; poi peso adattivo (gap/entropia dei punteggi BM25, copertura IDF); logistica regolarizzata solo se batte la semplice | 0 h GPU, CPU | criterio: +3 vs RRF sulla fetta, entro 1 punto dalla testa, nessuna regressione su dev1 |
| 3 | Geometria degli intervalli: confini a frase/clausola, budget adattivo, token unici | 0 h GPU | +2 sulla fetta a evidenza lunga; 119/209 miss storici "vicini" |
| 4 | Interpolazione pesi vecchio↔v2 caldo (25/50/75%), ensemble solo come controllo offline | 0,5–2 h, senza training | +2 vs il miglior estremo; Sol la mette dopo la geometria, ordine intercambiabile |
| 5 | Augmentation di forma nel training (preamboli, richieste, categorie, evidenza lunga, IT↔EN), stesso numero di esempi/passi/init del controllo | ~10–20 h GPU | +3 sulla fetta, nessun calo >1 sul cross-lingua |
| 6 | Diversità dei documenti di training: fonti permissive indipendenti (non CUAD/MAUD/ContractNLI/PrivacyQA/QASPER) | ~10 h + curatela | +2–6; a parità di numero di query |
| 7 | Negativi confondibili (intra e inter-documento), audit dei falsi negativi | 12–15 h | +2–7 |
| 8 | Loss di copertura graduata sugli intervalli restituibili (non BCE uniforme) | ~10 h | +1–5 |
| 9 | Teacher/cross-encoder offline (solo training), solo se batte la testa di ≥5 punti sullo stesso pool | 13–18 h | distillare sufficienza, non pertinenza |
| 10 | MaxSim/multi-vettore sui 400 candidati con le proiezioni esistenti | 1–3 h probe | non recupera evidenza fuori pool |
| 11 | Indice arricchito (titoli/intestazioni, late pooling, doc2query su documenti non-benchmark) | 0–4 h | +1–5 |
| 12 | Probe di layer/encoder multilingue; LoRA sul backbone solo se emerge un deficit di rappresentazione | 20–50+ h, nuova cache | leva potenzialmente la più grande ma la più costosa |
| 13 | **Capacità dell'indice (d_I 256/512, key MLP, più teste)** | solo stima, da non validare ora | 0–3 punti ipotetici a parità di dati/loss. Head 2,25 → 4,47 → 8,93 M parametri; key fp16 su 11M token 2,82 → 5,63 → 11,26 GB (due key da 128 raddoppiano il file; più teste con key condivise no). Calcolo dei prodotti 2×/4×. Non indirizza cross-lingua né MAUD |

Disaccordi risolti: (a) Sol: fusione sì, interpolazione dopo la geometria; io avevo interpolazione seconda — intercambiabili una volta che la fetta esiste. (b) LoRA e «più documenti»: Sol, advisor e io concordiamo che LoRA si prova solo dopo i probe; più documenti sì ma a parità di query. (c) Sol e advisor: `d_I` non è la prima leva (0–3 punti).

## 5. Idee che dipendono dalla forma delle query esterne → serve decisione dell'utente (NON eseguire)

- Qualsiasi regola sul prefisso «Consider the … between …», sui delimitatori o sui template osservati.
- Imitare i template osservati negli esterni per generare dati di training.
- Adattamento a indicizzazione con query sintetiche **sui documenti dei benchmark** (è lecito come feature di prodotto sui documenti del cliente, ma sui documenti dei benchmark sarebbe training sul set di validazione senza etichette).
- Profilazione delle query esterne.

## 6. Cosa manca (aggiunto da Sol)

Test a corpus crescente con la stessa query e lo stesso oro, aggiungendo documenti confondibili (separa fragilità alla scala da forma della query);
richieste senza risposta (il recall non dice quando astenersi); metriche multi-span per multi-hop; misura della copertura ≥90% oltre al recall@50%.

## 7. Fonti

- Bruch et al., An Analysis of Fusion Functions for Hybrid Retrieval — https://arxiv.org/abs/2210.11934
- Zhang et al., Query-Focused Retrieval Heads (QRHead/QRRetriever) — https://arxiv.org/abs/2506.09944
- LegalBench-RAG — https://arxiv.org/abs/2408.10343
- DeepSeek-V3.2 (DSA, lightning indexer) — https://arxiv.org/abs/2512.02556
- ColBERTv2 — https://arxiv.org/abs/2112.01488 ; Jina-ColBERT-v2 (lunga finestra, distillazione cross-encoder)
- Altri riferimenti citati da Sol: InPars, INSTRUCTOR, multilingual E5, ANCE, RocketQA, Margin-MSE, SPLADE, COIL, Query2doc, Late Chunking, NSA.
