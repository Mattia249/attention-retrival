# 13 — Specifica della fetta interna congelata (versione del 2026-11-27, scritta PRIMA di qualsiasi risultato sul riordino)

Scopo (`docs/10` §3, `docs/11` passo 1): domande **interne** di forma generica, **non copiata** dagli esterni, per decidere i cambiamenti (riordino, fusione, geometria, training) senza usare gli esterni per scegliere. Approvata dall'utente il 2026-11-27: lingue **italiano e inglese**; documenti a scelta dell'assistente; via alla generazione.

## 1. Regole ferme

* Nessun benchmark esterno (LegalBench-RAG, QASPER, FinanceBench) nella specifica, nei prompt, nei template, nei documenti o nella taratura; nessun template copiato dagli esterni (per esempio il prefisso «Consider the … between …»).
* `test` sigillato (G3). Generazione di domande con **Luna** (come `docs/08`: Luna per le domande, Claude/Haiku solo per codice e giudizi/audit a campione); mai Strata. Niente commit.
* I 389 PDF `controllo_facile` (contratti CUAD) sono esclusi (376 sono anche in LegalBench-RAG).
* **Rischio dichiarato di generatore condiviso:** Luna ha scritto anche le domande di training (`p4t`) e dev1 (`p4`). Per ridurre la condivisione di stile la fetta usa un **prompt nuovo (`p5s`)**, forme diverse e un audit cieco con un modello di un'altra famiglia (Claude); il rischio resta e va riportato con i numeri.

## 2. Documenti (decisione, congelata)

I documenti non usati per l'addestramento sono solo i 51 del dev (i 53 del test sono sigillati). Controllo del 2026-11-27: `data/extracted` contiene 31 estrazioni (`037d3f55e60823d3`, …) che non compaiono né in `documents.csv`, né nei manifest, né nei `.bak`, e il cui testo non coincide con nessun documento corrente: **provenienza ignota** (nessun metadato di famiglia, lingua, tipo o licenza). Non si usano; si lasciano come sono. Non si scaricano nuovi candidati ora (estrazione, controllo di famiglia e hidden state sono un progetto a parte).

**Assegnazione:** i 51 documenti dev sono divisi per **gruppo (famiglia emittente)** in **sviluppo** (25 documenti, 12 gruppi) e **conferma** (26 documenti, 12 gruppi), bilanciati per tipo × lingua, in `data/slice-interna/split.json` (script `scripts/fetta_split.py`; congelato, SHA-256 dell'elenco `c960132f…4551`). Il gruppo `g-conadcentronord` (famiglia presente anche nel training, docs/09 #13) è in **sviluppo**: la conferma non contiene famiglie del training. **Limite:** per vincolo dei gruppi la conferma non contiene bilanci italiani (4 bilanci inglesi; i 3 bilanci italiani sono tutti in sviluppo): le tabelle italiane si valutano solo in sviluppo.

**Limiti di questa scelta (da riportare sempre):** i documenti sono gli stessi di dev1 e dei dev vecchi, usati per tutte le selezioni di checkpoint; la fetta è quindi «nuova» solo nelle **domande** (forme, generatore, prompt) e **nelle finestre**: le finestre il cui oro si sovrappone a un qualsiasi span oro di dev1, p2r1-dev o Luna-dev sono **escluse dalla generazione** e il numero di finestre escluse si riporta. Il confronto di un riordino ottimizzato su dev1 contro la fetta non può essere letto come conferma su documenti nuovi.

## 3. Forme delle domande (generiche, definite senza guardare gli esterni)

Quote indicative di domande valide. **Nessuna** forma ammette più risposte valide o spans multipli per il primo span (i recall sul primo span non avrebbero senso): niente «Elenca…», «Trova tutte le clausole su…»; la richiesta è ammessa solo se mira a **un** passaggio.

| Forma (`forma`) | Quota | Definizione |
|---|---|---|
| `breve` | 25% | interrogativa di 8–35 parole, senza nome del documento (stile diverso da `p4`/`p4t`) |
| `richiesta` | 15% | imperativo o richiesta che mira a UN passaggio («Trova il passaggio che spiega…», «Find the passage stating…»), 8–35 parole, senza «?» e senza liste/categorie |
| `preambolo` | 20% | contesto lungo (40–90 parole) con entità e dettagli distraenti NON contenuti nella citazione, poi una richiesta finale; senza nome del documento |
| `lunga` | 15% | citazione oro letterale di 400–900 caratteri; domanda come `breve` |
| `tabella` | 15% | riga di tabella identificata da etichetta + colonna/anno (intestazione in `answer_char_spans[1]`) |
| `coppia` | 10% | stessa citazione, due domande collegate da `pair_id`: `senza_nome` e `con_nome` (che nomina emittente o documento) |

Lingua: la domanda è nella lingua del documento (assunzione di prodotto). **Nessuna traduzione**, nessun `question_alt`. **Italiano e inglese soltanto** (il cinese non è in ambito). Citazioni oro letterali nel `text.txt` del documento e fuori dall'indice (filtri esistenti di `synth_v2`).

## 4. Dimensione e validazione

* **Pilota prima di scalare** (`docs/08` ordine di lavoro 3): ~150 finestre in tutte le forme sui documenti di **sviluppo**. **Regola di tenuta per forma, fissata prima di guardare il pilota:** una forma passa allo scalamento solo se ≥ 60% delle sue domande sono valide dopo il giudizio e l'audit cieco trova ≤ 2% di errori gravi; altrimenti si corregge il prompt di quella forma (una sola volta) e si ripete il pilota, oppure si toglie la forma e si dichiara.
* **Dimensione dopo lo scalamento:** ~800–1.200 domande valide; dev1 ha tenuto ~64%, quindi ~1.800 proposte con tetti in `budget.json`. Due insiemi per famiglia documentale: **sviluppo** (documenti di sviluppo) e **conferma** (documenti di conferma, guardata una sola volta per promuovere).
* **Validazione** come dev1 (`scripts/valida_v2.py`): giudice di qualità (risponde/ambigua), duplicati nella base, concorrenti, **giudizi singoli** (non a gruppi di 5, accettati solo per il train). **Audit cieco di 100–150 domande** da Claude (altra famiglia rispetto al generatore).
* **Controllo di fuga del prior** (`docs/08` §5): accuratezza top-1 del prior di documento sulle domande senza nome; se è circa 80% la fetta è troppo facile (il dev1 è a ~41%). Non si rigenera la fetta in base a un divario testa-vs-RRF (`docs/10` regola 3).

## 5. Misura e regole di promozione

* Metrica primaria: recall @2K (≥ 50% del primo span) e q90 @2K; secondarie @12K, per forma e per lingua; IC bootstrap a cluster per famiglia documentale; confronti **appaiati**.
* **Promozione di un cambiamento:** Δ primario ≥ +1 punto con limite inferiore dell'IC > 0 sulla fetta di **sviluppo**, **confermato sulla fetta di conferma**; nessuna regressione > 1 punto su dev1 e sul vecchio dev; p95 entro il limite di prodotto.
* Se sulla fetta la testa e l'RRF non mostrano il divario osservato sugli esterni, **la fetta non si modifica** finché non lo mostra (sarebbe selezione sugli esterni): si accetta il risultato.
* Gli esterni si misurano **una sola volta** a sistema bloccato; LegalBench resta un confronto storico (già ispezionato).

## 6. Sequenza di ipotesi congelata (scritta PRIMA del pilota e di qualsiasi risultato sulla fetta; 2026-11-27)

Ordine chiuso, non modificabile dopo aver visto i numeri della fetta; ogni ipotesi usa la regola di promozione del §5 (Δ primario ≥ +1 punto con limite inferiore dell'IC > 0 sulla fetta di sviluppo, poi conferma una sola volta).

1. **H1, riaddestramento v2:** pipeline di produzione completa col checkpoint **caldo** (`v2-caldo/migliore.pt`) contro il **vecchio** (`indexer-32k/ultimo.pt`), NMS48, `n_produzione=300`. Il caldo è stato scelto su dev1 (blocchi A/B): finora non è mai stato misurato senza selezione. Il freddo si riporta come descrittivo. Lettura se H1 passa: il caldo entra in produzione; altrimenti resta il vecchio.
2. **H2, variante S2 a K=128:** sul checkpoint che H1 lascia in produzione, RRF 1:1 (k=60, per identità di finestra) tra il rango di produzione e il rango MaxSim, con le definizioni **esattamente come misurate** in `runs/2026-11-27-riordino-multivettore/` (MaxSim senza maschera sui token di pagina e a capo isolati, λ=0,5, σ = deviazione standard, ddof=0, dei punteggi MaxSim delle K candidate; K=128: K=400 non aggiunge nulla a S2). Il MaxSim da solo (primario del riordino) è chiuso e non si riprova.
3. Eventuali altre ipotesi (QRHead da cache, training su confondibili) vanno aggiunte **in coda** con una propria pre-registrazione e solo dopo la verifica di fattibilità di docs/12 §7.

**Avvertenza di indipendenza:** S2 (come il caldo) è stata trovata sugli stessi 51 documenti della fetta; sono indipendenti solo le domande, le forme e il generatore (finestre sovrapposte a oro noto escluse). Un successo sulla fetta di sviluppo non è una conferma su documenti nuovi.

## 7. Stato

**2026-11-27, pilota 1 (`data/synth-v2/fetta-sviluppo-p5s-luna-pilota1/`, 150 finestre su 25 documenti di sviluppo, 14 hanno dato domande).** 408 proposte; 171 tenute dai filtri deterministici; 160 valide dopo il giudizio di Luna (concorrenti e duplicati inclusi, regime tipica). Audit cieco di Claude (due revisori, 110 domande valide a campione, senza vedere forma né giudizi di Luna): 6 gravi (5,5%), 32 lievi.

**Lettura della regola di tenuta del §4.** «≥ 60% delle domande valide» ha come denominatore le **proposte**: è la stessa grandezza del 64% di dev1 su cui il §4 dimensiona lo scalamento (~1.800 proposte per ~1.000 valide). Letta sulle domande che passano i filtri darebbe 75–100% per ogni forma, cioè una soglia quasi vuota, e sarebbe una scelta fatta dopo aver visto i numeri: scartata.

| forma | proposte | valide | valide/proposte | gravi all'audit |
|---|---|---|---|---|
| lunga | 13 | 8 | 62% | 1/8 |
| coppia | 84 | 47 | ~56% | 0/24 |
| richiesta | 68 | 35 | 51% | 0/24 |
| breve | 114 | 46 | 40% | 1/30 |
| tabella | 52 | 12 | 23% | 4/12 |
| preambolo | 77 | 12 | 16% | 0/12 |

**Nessuna forma passa** (lunga ha il 62% ma un grave su 8). Per la regola scritta prima, tutte e sei vanno a **una sola correzione di prompt e a un secondo pilota su finestre nuove**; `tabella` non si toglie (requisito di prodotto). Gravi non riclassificati: A042 («le due utility nominate», lunga) e A050 («la certificazione indicata», breve) sono riferimenti deittici sfuggiti al filtro `non_autonoma`. Limite statistico: con 8–30 domande per forma un solo grave supera il 2%; si riporta il limite superiore di Clopper-Pearson accanto a ogni tasso e la soglia non si cambia. Il campione della tabella mostrava la sola riga, senza intestazione (`answer_char_spans[1]`): i due revisori l'hanno giudicata in modo diverso (lieve contro grave); il secondo audit mostra riga e intestazione con una rubrica esplicita.

Passi prima del secondo pilota: analisi dei motivi di scarto (campioni di `citazione_non_trovata`, `lunghezza_domanda` del preambolo, `riga_di_tabella_in_puntuale` di breve, `intestazione_mancante` della tabella), controllo di fuga del prior sul pilota 1, **una** correzione che li raccoglie tutti (le correzioni del filtro/matcher di codice si dichiarano a parte da quelle del prompt), finestre nuove e copertura dei documenti. Costo atteso: ~150 chiamate di generazione e ~430 di validazione con Luna.

**2026-11-27, pilota 2 (`data/synth-v2/fetta-sviluppo-p5s2-luna-pilota2/`, prompt `p5s2` = l'unica correzione del §4, 200 chiamate su 9 documenti di sviluppo).** 554 proposte; 327 tenute dai filtri; 308 valide dopo il giudizio di Luna (stessa misura del pilota 1: «valide in almeno una base», regime tipica; la validazione ha richiesto 817 chiamate con `--max-chiamate 900`: il tetto 600 del piano iniziale non bastava, nessun risultato è stato guardato prima di rialzarlo). Audit cieco 2 di Claude (due revisori, 145 domande valide a campione stratificato, forma e giudizi di Luna nascosti; per la tabella riga e intestazione di colonna insieme, rubrica esplicita): 1 grave (0,7%), 31 lievi, 113 nessuna.

| forma | proposte | valide | valide/proposte | gravi all'audit (limite sup. Clopper-Pearson 97,5%) | lievi | esito della regola |
|---|---|---|---|---|---|---|
| breve | 147 | 95 | 65% | 0/30 (11,6%) | 4 | **passa** |
| coppia | 108 | 72 | 67% | 0/30 (11,6%) | 0 | **passa** |
| tabella | 71 | 44 | 62% | 0/30 (11,6%) | 18 | **passa** |
| richiesta | 84 | 55 | 66% | 1/30 = 3,3% (17,2%) | 7 | **non passa** (grave > 2%) |
| preambolo | 105 | 32 | 31% | 0/15 (21,8%) | 1 | **non passa** (valide < 60%) |
| lunga | 39 | 10 | 26% | 0/10 (30,8%) | 1 | **non passa** (valide < 60%) |

**Decisione, applicando la regola scritta prima (§4) senza ritoccarla.** (1) Passano `breve`, `coppia`, `tabella`. (2) La correzione di prompt consentita è stata usata: `richiesta`, `preambolo`, `lunga` **si tolgono dalla fetta e si dichiara**. Il grave di `richiesta` (B090, «the committee», sintagma definito deittico sfuggito al filtro) non si riclassifica come lieve, non si usa il tasso aggregato 1/145 e non si aggiunge ora un filtro per salvarla: sarebbe la lettura favorevole scelta dopo aver visto i numeri (stessa regola applicata ad A042/A050). Lacuna nota dei filtri: **sintagmi definiti deittici** («le due utility nominate», «la certificazione indicata», «the committee»; A042, A050, B090). (3) La soglia del 2% con 10–30 domande è praticamente non dimostrabile (con 0 gravi su 30 il limite superiore è 11,6%): si riporta il limite accanto al tasso, la soglia non cambia.

**Da riportare, senza agire.** (a) `lunga` è **peggiorata** dopo la correzione (62% su 8 proposte nel pilota 1, 26% su 39 nel 2) e `preambolo` è passato da 16% a 31%: i campioni piccoli del pilota 1 non sostenevano la stima. (b) `tabella` ha 18 lievi su 30, non criterio della regola: 10 sono copia di 4–8 parole dell'etichetta di riga nella domanda; 8 hanno un periodo/anno non ricavabile dalla riga (l'intestazione dice «31 Dec 22» ma la domanda chiede il 2023) o una riga identica in un'altra tabella. È un problema di *specificità*, non di errore di risposta. (c) `richiesta`: 5 dei 7 lievi sono «unica = dubbia» (frasi vicine che rispondono quasi ugualmente).

**Conseguenze aperte (bloccano lo scalamento, non la scrittura).** (1) **Mix:** le tre forme rimaste sono il 50% del mix pianificato (breve 25 + tabella 15 + coppia 10); i 50 punti persi si ripartiscono **in proporzione** (breve 50%, tabella 30%, coppia 20%), fissato qui prima di qualsiasi numero della fetta. `richiesta`, `preambolo` e `lunga` non sono misurate dalla fetta: la fetta non dice nulla su di esse. (2) **Copertura:** il pilota 2 ha attinto a 9 documenti; 8 dei 25 documenti di sviluppo sono interamente coperti da finestre oro di dev1/p2r1/Luna-dev e altri 7 hanno solo le finestre libere usate dal pilota 1; lo scalamento (~1.800 proposte, §4) poggia quindi su ~10–17 documenti. **Da contare**, per le tre forme tenute e per entrambe le metà (sviluppo e conferma), le finestre libere residue prima di scalare; se la conferma ha la stessa sovrapposizione con i dev1 oro, la metà di conferma è più debole e va dichiarato.

**Copertura contata (dry-run `genera_luna_v2.py esegui --prompt p5s2 --forme breve,coppia,tabella`, quote 50/30/20, escluse le finestre dei due piloti e quelle sovrapposte all'oro; nessuna chiamata, nessun file scritto).** *Sviluppo:* finestre assegnabili ≈ 510 su **9 documenti su 25** (16 senza finestre: 8 interamente coperti dall'oro di dev1/p2r1/Luna-dev, 8 con le sole finestre non-oro già usate dai due piloti); la `tabella` ha ≈ 90 finestre. *Conferma:* ≈ 487 su **17 documenti su 26** (9 senza finestre, tutti per sovrapposizione con l'oro); la `tabella` ne ha 67. Quindi la conferma ha *più* documenti liberi dello sviluppo, ma in entrambe le metà 3–4 documenti portano da soli ~87 finestre ciascuno: le domande sono molte ma il numero effettivo di documenti per l'IC a cluster è ~9 (sviluppo) e ~17 (conferma). Da dichiarare insieme a ogni risultato della fetta. Col rapporto del pilota 2 (2,8 proposte per finestra; per le sole tre forme 211 valide su 326 proposte = 65%) ~500 finestre danno ~900 valide per metà: il dimensionamento di §4 (~1.000 valide) è raggiungibile quasi solo sommando le due metà, e allora la conferma non è più un set separato dal tuning. Decisione da prendere prima dello scalamento (non presa qui): scalare sulla sola conferma + sviluppo come un'unica fetta dichiarata «a 26 documenti effettivi», oppure fermarsi a ~900 valide.

**2026-11-27, scalamento (PREREG `runs/2026-11-27-fetta-scala/PREREG.md`, esito in `runs/2026-11-27-fetta-scala/ESITO.md`).** Generazione `p5s2` su 510 (sviluppo) + 487 (conferma) finestre, forme breve/coppia/tabella 50/20/30; 1.659 e 1.681 proposte; 1.110 e 1.076 tenute; 985 e 995 valide dopo il giudizio. **Regola di resa (≥ 60% valide per proposta) applicata alla lettera: sviluppo breve 59,5%, coppia 59,8%, tabella 57,3% (nessuna forma passa); conferma breve 63,2% (passa), coppia 55,2%, tabella 54,9% (non passano).** Il calo rispetto al pilota 2 (62–67%) è reale: stesso validatore, stesse basi, stessi parametri; coppia e tabella di conferma cadono ai filtri, breve e tabella di sviluppo al giudice. Nessuna fuga del prior (top-1 43,3% / 34,5%), nessuna domanda identica a dev1/piloti. Il 75% delle domande di sviluppo viene da 5 documenti, il 50% di quelle di conferma da 3; la breve di conferma è ~95% inglese. **L'audit cieco non è stato lanciato**; la scelta tra applicare la regola stretta e un emendamento datato (autorizzato dall'utente, con etichetta «regola cambiata dopo i numeri») va fatta prima di ogni tasso di gravi. Tabella completa in `ESITO.md`.
