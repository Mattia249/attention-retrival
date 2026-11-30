# 12 — Oracolo del pool e diagnosi della lingua (2026-11-27)

Passo 2 del piano di [11](11-consulto-astra-80-percento.md): dove si perdono le domande a 2K, e la diagnosi sulla lingua. Solo CPU, sui dump esistenti; **nessun esterno** (regola ferma), nessuna modifica del sistema, `test` intatto. Definizioni, insiemi e regola di decisione sono in `runs/2026-11-27-oracolo-pool/PREREG.md`, scritto prima di calcolare qualsiasi numero. Script: `scripts/oracolo_pool.py`, `scripts/oracolo_dettagli.py`, `scripts/diagnosi_lingua.py`; funzioni pure e test in `src/ar/eval/oracolo.py`, `tests/test_oracolo.py` (8 test verdi). Risultati per domanda e per set in `runs/2026-11-27-oracolo-pool/<set>/` e `runs/2026-11-27-diagnosi-lingua/<set>/`.

## 1. Metodo (in breve)

Per ogni domanda, sul primo span oro: **P(B)** copertura della produzione (lista RRF salvata), **U** copertura dell'unione del pool (head[:300] ∪ BM25[:400] nel documento oro, senza budget), **R(B)** oracolo restituibile (finestre intere, token unici ≤ B, soluzione esatta), **D** distanza dell'oro dalla finestra più vicina. Classi dei miss a 2K: **(a)** oro assente dal pool (U<0,5 e D>400 car.), **(b)** confini (U<0,5, D≤400), **(c)** ordinamento (U≥0,5 e R(2K)≥0,5 ma la produzione non lo restituisce), **(d)** budget (U≥0,5 ma R(2K)<0,5).

**Controlli di riproduzione (gate), superati in tutti i 9 run:** il recall ricalcolato dalla lista `rrf` coincide con `meta.controllo_recall_rrf_prior` (scarto massimo 4,6e-6; dev1 vecchio 75,0% @2K sulle 767, 75,4% sulle 499 valide); ogni finestra della lista RRF è nel pool (0 fuori); gli span oro dei dump coincidono con quelli delle domande; 0 soluzioni avide (la ricerca esatta basta). Un solo caso con R<P (`sy-f7a8d81d4c`, p2r1 vecchio, @8K e @12K): non è un errore dell'oracolo ma un quirk **preesistente** di `copertura_oro` (P = 1,0125: due intervalli adiacenti condividono un carattere e il conteggio non li fonde). Non cambia il recall@50% (0 domande con P>1 a 2K); non si modifica la metrica storica.

## 2. Risultati: i miss sono di ordinamento

recall @2K (%) della produzione (P), oracolo a profondità K della lista RRF (R(2K) ≥ 50% scegliendo tra le prime K finestre RRF), unione del pool (U), e quota dei miss a 2K per classe. dev1 = 499 domande valide (insieme primario); p2r1-dev e Luna-dev = tutte le domande. Caldo e freddo sono `migliore.pt` (passo 5.496, scelti sul blocco A/B di dev1: il confronto vecchio-caldo su dev1 ordina gli esperimenti, ma **non** sostiene un'affermazione di miglioramento).

| Set | Ckpt | P@2K | K=50 | K=128 | K=400 | U (pool) | (a) assente | (b) confini | (c) ordinamento |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 (499) | vecchio | 75,4 | 77,6 | 86,0 | 92,2 | 94,0 | 8,9% | 15,4% | **75,6%** |
| | caldo | 84,8 | 86,8 | 94,0 | 97,6 | 98,6 | 2,6% | 6,6% | **90,8%** |
| | freddo | 83,8 | 85,2 | 92,0 | 96,6 | 97,8 | 2,5% | 11,1% | **86,4%** |
| p2r1-dev (1.115) | vecchio | 91,7 | 92,5 | 96,2 | 99,2 | 99,4 | 1,1% | 6,5% | **92,5%** |
| | caldo | 91,3 | 92,1 | 96,1 | 99,3 | 99,4 | 1,0% | 6,2% | **92,8%** |
| | freddo | 89,1 | 90,5 | 95,2 | 98,7 | 99,1 | 1,7% | 6,6% | **91,7%** |
| Luna-dev (926) | vecchio | 90,4 | 92,9 | 97,1 | 99,2 | 99,7 | 1,1% | 2,2% | **96,6%** |
| | caldo | 91,6 | 93,1 | 98,1 | 99,1 | 99,6 | 0,0% | 5,1% | **94,9%** |
| | freddo | 86,8 | 88,9 | 95,6 | 98,4 | 99,2 | 0,8% | 4,9% | **94,3%** |

Con soglia 90% (q90): dev1 vecchio P 73,9 → K=128 84,4 → pool 91,8; caldo 83,4 → 92,8 → 97,4. La classe (d) (budget) è **sempre vuota**: a 2K il budget non è il vincolo; il vincolo è chi viene restituito.

**Lettura (da tenere con i limiti sotto):**

- **Il riordino è la leva dominante:** la classe (c) vale il 75–97% dei miss a 2K su tutti e nove i set; (a) e (b) valgono pochi punti. Vale anche per il checkpoint vecchio su dev1 (75,6%), che non è stato scelto su dev1: la conclusione non dipende dalla selezione del caldo/freddo. Concorda approssimativamente con l'analisi precedente (docs/06 §8: 96,7% con riordino perfetto delle prime 128 finestre, contando una sovrapposizione qualsiasi, su un dump con raggio di soppressione 96; qui 96,2% con ≥50% di copertura su p2r1 vecchio con NMS48: configurazioni diverse).
- **La profondità conta più della bravura sulle prime posizioni.** La produzione consuma in mediana **40–43** finestre RRF per riempire 2K token (quartili 38–46): K=50 è quasi la profondità già usata e un riordino perfetto lì dà solo +2 punti (dev1 vecchio 77,6 contro 75,4; caldo 86,8 contro 84,8). Il guadagno sta tra le posizioni 51 e 128 (dev1 vecchio +8,4, caldo +7,2 punti). **Un riordino deve guardare almeno 128 candidati.** I valori di K=10 e K=20 (sotto P) sono normali: la produzione ne consuma ~40.
- **Il «restituito accanto all'oro» di docs/06 §13 è per lo più ordinamento, non confini.** Tra i miss a 2K con finestra restituita entro 400 caratteri dall'oro: 24 su 28 sono (c) su dev1 vecchio, 47 su 51 su p2r1 vecchio, 42 su 42 su Luna-dev. Cioè nel pool esisteva già una finestra meglio posizionata che copriva l'oro: scegliere tra finestre esistenti è riordino. Quindi i 62 «vicini» di docs/06 non contraddicono questo risultato: la classe (b) (nessuna finestra del pool copre il 50%) è piccola (2–15%).
- **Profondità minima dei miss (c)** su dev1 vecchio (93 miss): ≤ rrf[:50] 11; 51–128 42; 129–400 31; solo dall'intero pool 9. Quindi il 57% dei (c) è recuperabile entro le prime 128, il 90% entro le prime 400.

**BM25 aggiunge evidenza che la head non trova** (confronto pre-registrato `prod` contro `head300`, U ≥ 50%): dev1 vecchio 88,2 → 94,0 (+5,8); caldo 96,6 → 98,6 (+2,0); freddo 95,4 → 97,8 (+2,4); p2r1 vecchio 98,8 → 99,4 (+0,6); Luna-dev vecchio 99,5 → 99,7 (+0,2). Il contributo è maggiore sul set senza nome del documento e con la head vecchia; il BM25 da solo copre il 77,8% (dev1). **Vincolo di progetto per il riordino:** deve riordinare l'**unione** head + BM25, non un pool della sola head.

**Documento sbagliato oppure ordinamento dentro il documento** (post hoc, non pre-registrato; miss (c) a 2K, finestre restituite entro 2K): su dev1 vecchio 21 su 93 non restituiscono nessuna finestra del documento oro (documento sbagliato, 23%), 24 le restituiscono vicine (≤400 car.), 48 lontane; caldo 18 su 69 documento sbagliato (26%), 18 vicine, 33 lontane; freddo 15 su 70 (21%). Su p2r1-dev e Luna-dev (domande che nominano il documento) i casi di documento sbagliato sono 0–1. **Quindi i miss (c) sono per circa tre quarti ordinamento dentro il documento giusto e per circa un quarto (solo senza nome del documento) scelta del documento**: il riordino deve discriminare soprattutto dentro il documento ma non può perdere il prior di documento.

## 3. Cosa NON significa

- **Non è un guadagno stimato.** U e R sono tetti con conoscenza dell'oro (oracolo). In un documento piccolo l'unione di ~700 finestre può coprire molto del documento, quindi U≥0,5 è quasi automatico: il numero da guardare è la colonna **K=128** (o K=50), non il 94–99% del pool. Un riordino reale recupererà solo una frazione dei +8–10 punti di dev1 tra produzione e K=128.
- **Il caldo e il freddo sono scelti su dev1**; su dev1 il confronto tra checkpoint non è una prova di miglioramento.
- **L'oracolo è su dev interni con domande sintetiche.** Nessuna estrapolazione agli esterni: il divario testa-vs-RRF sugli esterni (docs/10 §1) è un'altra misura. Con un tetto di 98% a K=400 su p2r1/Luna-dev e di 92–97% su dev1, «98% @2K coincide con il tetto del generatore di candidati» (docs/06 §8) vale solo se il riordino fosse perfetto.

## 4. Decisione per il passo 3 (regola pre-registrata, PREREG §5)

La categoria con la quota più alta è **(c) ordinamento** (≥ 75% ovunque; la seconda, (b), dista oltre 60 punti: non scatta la regola dei 5 punti). Quindi il passo 3 è il **riordino**: multi-vettore con le chiavi esistenti (proposta 2 di docs/11) a profondità K=128 (primaria) e K=400 (secondaria), poi QRHead da cache (proposta 5) solo se resta margine. Il decoder di confini (proposta 3) non è la priorità. Non si parte dal training su confondibili (6): l'oro è quasi sempre già nel pool. Il passo richiede un PREREG proprio e la fetta interna congelata per la promozione (task della fetta, in attesa del via per la generazione con Luna).

## 5. Diagnosi della lingua (stessi dump, approssimata a posteriori)

Ipotesi di prodotto: la domanda è nella lingua del documento che cerca (memoria `project-assunzione-lingua-query-documento`). Lingua del documento = maggioranza delle lingue delle sue domande (25 documenti italiani e 26 inglesi su dev1, 0 documenti con lingue miste, nessun rilevatore); filtro = lista RRF salvata ristretta ai documenti della lingua della domanda. **Approssimazione dichiarata:** head, BM25 e prior non sono ricalcolati sulla sola lingua.

- **Il filtro di lingua non guadagna nulla in questa approssimazione:** @2K filtrata − intera = 0,0 [0,0; 0,0] su dev1 valide (vecchio, caldo, freddo); +0,1…+0,2 punti solo a 1K, intervallo [0,0; 0,6]. In media la produzione ha 0,31 finestre (it 0,47, en 0,18) di documenti dell'altra lingua nei primi 40 candidati: il ramo BM25 è già legato alla lingua e il pool è quasi tutto nella lingua giusta.
- **La scelta del documento è una parte del problema, non la lingua:** il prior top-1 sceglie il documento giusto nel 41,3% delle domande valide di dev1 (it 37,8%, en 44,2%). Il valore è identico per i tre checkpoint **per costruzione** (il prior è un BM25 sui documenti, non dipende dalla head): non è un risultato. Dal §2 solo circa un quarto dei miss di ordinamento di dev1 è davvero un documento sbagliato.
- **Italiano contro inglese @2K (dev1 valide, lista intera):** differenza grezza −10,1 punti (it 69,8%, en 79,9%); stratificata per tipo e terzile di sovrapposizione lessicale −8,4 (vecchio) e −5,8 (caldo e freddo), **ma con intervallo che include lo zero** (vedi sotto). La differenza è concentrata nelle puntuali a bassa sovrapposizione (vecchio: it 44,4% contro en 70,6%; caldo 57,4% contro 77,9%; freddo 59,3% contro 75,0%); nelle celle di tabella il segno cambia e i conteggi sono piccoli (16–68 per cella). Sulle 767 intere la stratificata è −3,6.
- **Il divario italiano-inglese non è dimostrato:** bootstrap per documento (italiani e inglesi ricampionati separatamente, 2.000 ripetizioni), differenza stratificata a 2K su dev1 valide: vecchio −8,4 [−19,8; +1,3], caldo −5,8 [−15,5; +3,6], freddo −5,8 [−15,3; +3,3]; sulle 767 intere −3,6 [−12,6; +3,9], −3,0 [−10,9; +4,5], −5,3 [−13,3; +2,4]. Tutti gli intervalli includono lo zero.
- **Limite principale:** le due lingue hanno documenti diversi (25 e 26), quindi la lingua è confusa con il contenuto: il confronto non separa «italiano più difficile» da «documenti italiani più difficili». Servirebbe lo stesso documento in due lingue o lo stesso passo con domande parallele.
- **Informativo, non un obiettivo (cross-lingua tradotto, `question_alt`):** @2K vecchio 7,0% → caldo 14,6% e freddo 11,5% (dump `p4dev1alt*`; il training v2 usa la domanda tradotta come query con probabilità 1/3). Con l'ipotesi di prodotto «stessa lingua» non è il requisito.

## 6. Esito del riordino multi-vettore (passo 3, eseguito il 2026-11-27)

Codice: `src/ar/search/riordino.py` (9 test, con quelli dell'oracolo 17 verdi), `scripts/riordino_multivettore.py`; pre-registrazione `runs/2026-11-27-riordino-multivettore/PREREG.md`; risultati e tabelle in `runs/2026-11-27-riordino-multivettore/` (`riepilogo.txt`). Nessun training, nessun esterno, hidden state già in cache (backbone non usato), priorità alta letta. **Gate di riproduzione superato su tutti i 9 run:** punteggio per token ricalcolato coincide con le finestre del dump (errore relativo massimo ≤ 2,2e-3), K=0 riproduce il recall del dump (scarto ≤ 4,8e-6), T=1 coincide con il massimo per token.

**Primario: NON supera.** Riordino MaxSim a K=128, dev1 valide, checkpoint vecchio: Δ@2K = **−2,81 punti [−5,92; +0,41]** (75,35 → 72,55). Il criterio richiedeva Δ ≥ +1 con limite inferiore > 0 e nessuna perdita > 1 punto su p2r1-dev e Luna-dev (p2r1 vecchio fa −2,69 [−4,22; −1,29]). Per la regola di arresto il ramo si chiude: non si aumenta K, non si ritara λ o σ. K=400 è peggiore (dev1 vecchio −6,21). Costo del riordino: 0,64 ms p50 / 0,81 ms p95 a K=128 (limite 30 ms rispettato).

Δ recall@2K (punti, IC 95% appaiato per documento), riordino MaxSim, K=128 (K=400 in parentesi):

| Set | vecchio | caldo | freddo |
|---|---|---|---|
| dev1 valide (499) | −2,81 [−5,92; +0,41] (−6,21) | +4,41 [+1,55; +7,77] (+1,60) | −0,20 [−3,21; +2,98] (−4,01) |
| p2r1-dev (1.115) | −2,69 [−4,22; −1,29] (−5,74) | +0,90 [−0,79; +2,61] (+1,08) | 0,00 [−1,53; +1,41] (−2,78) |
| Luna-dev (926) | +1,40 [−0,53; +3,36] (−0,76) | +2,70 [+1,00; +4,50] (+0,11) | +2,70 [+0,35; +4,95] (−1,19) |

Il segno dipende dal checkpoint (negativo col vecchio, positivo col caldo): è descrittivo e **non** si usa per scegliere varianti. A 8K e 12K il Δ è esattamente 0 per costruzione: le prime 128 finestre coprono ~6,2K token unici, quindi dentro quel budget c'è sempre lo stesso insieme.

**Variante secondaria S2** (dichiarata nella PREREG prima dei risultati, non primaria): RRF 1:1 tra il rango di produzione e il rango MaxSim, K=128: dev1 valide vecchio **+1,80 [+0,23; +3,42]**, caldo **+5,81 [+3,56; +8,48]**, freddo **+3,41 [+1,75; +5,42]**; Luna-dev +3,46 / +3,89 / +4,64 (IC > 0); p2r1-dev +0,72 [−0,20; +1,60] / +1,88 [+0,65; +3,27] / +1,79 [+0,86; +2,71]. Tabella completa in `riepilogo.txt`. **Non si promuove:** non è il criterio primario, i set sono di sviluppo (dev1 è anche set di selezione di caldo e freddo) e il guadagno è una frazione piccola del tetto (+10,6 a K=128 sul vecchio, +9,2 sul caldo: il MaxSim da solo ne perde, S2 ne recupera +1,8 e +5,8). S2 è un'**ipotesi** da confermare sulla fetta interna: combinare due ordinamenti diversi (somma sui vettori e massimo per vettore) aiuta dove nessuno dei due basta da solo.

**Deviazione nota dalla produzione:** il MaxSim include i token che la produzione maschera (marcatori di pagina `[[pagina N]]` e a capo isolati), perché la PREREG diceva di usare tutti i token della finestra; sono token «hub» che un massimo premia più di una somma. Può spiegare in parte il risultato negativo del vecchio. Non si rilancia il primario con la maschera: sarebbe salvare un ramo chiuso.

**Lettura:** il MaxSim con le chiavi esistenti non è un riordinatore migliore della produzione (sommare sui vettori e poi prendere il picco è già un buon punteggio); l'ensemble dei due ordini recupera una piccola parte del tetto. Il resto del margine di ordinamento richiede un segnale più diverso, per esempio l'attenzione delle QRHead da cache (proposta 5 di docs/11) o training.

## 7. Prossimi passi

1. **Fetta interna congelata** ([13](13-spec-fetta-interna.md)): specifica, split dei documenti e via alla generazione sono decisi (docs/09 #28); codice del prompt `p5s` in corso, poi pilota con Luna e audit cieco.
2. **S2 come ipotesi della fetta** (RRF 1:1 tra rango di produzione e rango MaxSim, K=128): da pre-registrare come ipotesi per la fetta di sviluppo, con conferma sulla fetta di conferma.
3. **Resto del tetto di ordinamento** (+9–11 punti a K=128 sul tetto, S2 ne recupera una frazione): il segnale più diverso da provare è la QRHead da cache (proposta 5 di docs/11), ma **non è una leva rapida**: la selezione delle QRHead non è mai stata prodotta (`src/ar/teacher/qrhead.py` è ancora un segnaposto che alza `NotImplementedError`, non esiste `qrheads.parquet`; è lavoro M1-S4-T3), e la cache attuale contiene solo gli hidden state in uscita dal layer 12: lo scoring da cache richiede le chiavi K al layer di ciascuna testa selezionata (head_dim 256, 2 teste KV per layer: circa 1 KB/token in fp16 per layer contro 0,25 KB/token oggi, ~16 GB per tre layer su 5,4M token), il trattamento del RoPE (posizioni assolute dentro finestre da 32K; opzione: solo i 192 canali non ruotati) e, se le teste cadono sopra il layer 12, un backbone più profondo. Da pre-registrare solo dopo questa verifica di fattibilità. Il training su confondibili (proposta 6) viene dopo, perché l'oro è quasi sempre già nel pool.
4. **Lingua:** non c'è un guadagno da un filtro per lingua con le liste attuali; italiano contro inglese non è dimostrato (IC include lo zero) e resta confuso col contenuto: servono documenti paralleli. L'ambito è IT+EN (il cinese non è in ambito).
