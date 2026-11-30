# Dataset v2: domande difficili su basi documentali (specifica)

Stato: specifica del 2026-11-26, approvata dall'utente. Sostituisce, per lo sviluppo, il dev attuale (p2r1 e Luna-dev), che resta come set facile di regressione. Motivo: il dev attuale nomina il documento nella domanda, è lessicale, ha un solo salto e condivide il generatore con il training; le domande vere non nominano il documento, possono essere multi-hop, usare tabelle (grafici: dopo) e sono in più lingue (italiano e inglese principali, il sistema deve poter essere multilingua).

## Regole ferme
- **Nessun benchmark esterno entra nel training o in alcun algoritmo.** Gli esterni (LegalBench-RAG, QASPER, FinanceBench…) misurano e basta.
- **I 389 contratti `controllo_facile` (CUAD) sono esclusi** da basi, generazione, contesti di training e pool del prior: 376 sono anche in LegalBench-RAG. Verificato il 2026-11-26: nessuno è in `data/extracted`.
- **Generatori:** solo Luna per le domande e Haiku per il codice; mai Strata (decisione dell'utente). Quota Luna usabile fino a esaurimento. Poiché dev e test non hanno un secondo generatore, si riduce la condivisione di stile con prompt e regole diversi da quelli del train dove possibile, giudici di un'altra famiglia (Claude/Haiku) a campione, e si dichiara il rischio.
- **Il test sigillato (53 documenti) non si apre prima del gate G3.** Il runner rifiuta di generarlo senza un flag esplicito.
- **I metadati dei documenti (tipo, emittente, gruppo) servono solo a costruire il dataset.** Nessun componente del sistema li usa: la base documentale deve poter essere qualunque.
- **Grafici: dopo** (fase M5). Il generatore non vede le immagini.

## Basi documentali
Una base è un insieme di documenti tra cui si cerca. Una domanda appartiene a un documento e vale in una base solo se ha risposta unica in quella base. Tre regimi, riportati separatamente:
- **tipica:** al massimo un documento per tipo (6 tipi), 3–6 documenti, emittenti diversi, lingue miste. È il caso più frequente nelle basi vere («un Cerved per base»).
- **difficile:** 4–10 documenti con più documenti dello stesso tipo, comprese coppie quasi gemelle (stesso gruppo in anni diversi, manuali simili).
- **grande:** tutti i documenti dello split, per la curva di scala del gate G3 (1M–10M token).
Le basi si costruiscono dentro ogni split (train/dev/test), rispettando i gruppi per emittente. Script: `scripts/costruisci_basi.py` → `data/synth-v2/basi.json`.

## Domande
Ogni documento riceve domande senza il nome del documento e a bassa sovrapposizione lessicale; la validità per base si calcola dopo.
- **Tipi:** `puntuale`; `tabella` (la riga si identifica dalla sua etichetta e dalla colonna/anno, non dal documento); `multihop2` (due salti nello stesso documento, entrambi necessari); poi multi-hop tra documenti della stessa base tramite un'entità ponte.
- **Mix indicativo (train):** circa 40% senza nome e a bassa sovrapposizione, 25% tabelle, 20% multi-hop, 15% con nome e lessicali (riuso delle esistenti, per risparmiare quota). Il filtro per difficoltà (BM25 sbaglia) si usa solo sui sottoinsiemi di valutazione, non sul train.
- **Lingue:** domanda nella lingua del documento più la traduzione nell'altra lingua (`question_alt`), per misurare il cross-lingua (italiano su documento inglese e viceversa). Altre lingue: solo valutazione.
- **Campi del record:** compatibili con il vecchio formato (`answer_char_spans`: puntuale [risposta], tabella [riga, intestazione], multihop [salto A, salto B]) più campi espliciti `hop_spans` (solo gli span di risposta) e `header_char_spans`. Il codice di training attuale usa `answer_char_spans[0]` come risposta e `[1]` come intestazione: va adattato prima dell'addestramento multi-hop.

## Controlli di validità (dopo la generazione)
1. **Citazione letterale** trovata nel `text.txt` del documento e fuori dall'indice.
2. **Nome del documento assente** e sovrapposizione lessicale bassa (≤ 3 parole consecutive in comune con la citazione).
3. **Unicità nella base** (per ogni base che contiene il documento): deterministico (il testo oro normalizzato non compare in altri documenti della base) più un giudice LLM (altri documenti della base rispondono comunque?). Le domande non uniche sono escluse da quella base o riportate a parte.
4. **Multi-hop:** entrambi i salti necessari (un giudice verifica che A da solo o B da solo non bastino).
5. **Fuga del prior** sul set: accuratezza top-1/top-3 del prior di documento sulle domande senza nome; se resta intorno all'80% il set non è realistico (sugli esterni era 60–68%).
6. **Audit a campione** (io e l'advisor) prima di scalare: tasso di accettazione e costo per domanda accettata nel pilota.

## Metriche
- **Singolo salto:** recall@2K (≥ 50% dello span oro) **e** copertura media dei token oro **e** quota con il 100% dei token; l'obiettivo dell'utente («≥ 90% dei token corretti @2K») si riporta nelle due letture finché non scelta.
- **Multi-hop:** copertura di tutti gli span entro 2K, riportata a parte; l'obiettivo del 90% vale prima per il singolo salto. Retrieval iterativo = fase M6, non ora.
- Tutte le misure per regime di base (tipica, difficile, grande) e per lingua; con NMS48 come configurazione di riferimento.

## Ordine di lavoro
1. Prova rapida: dev attuale senza nome (nuovi qid per evitare la cache delle domande, controllo di fuga, ambiguità). `scripts/dev_senza_nome.py`.
2. Basi documentali (`scripts/costruisci_basi.py`) e generatore p4 (`src/ar/data/synth_v2.py`, `scripts/genera_luna_v2.py`).
3. Pilota di poche centinaia di domande sui documenti di dev con audit a campione → stima del costo.
4. Dev difficile (e test sigillato, non aperto) e misura di NMS48, head sola e RAG ibrido con reranker (chunk 512/64 e 256/128).
5. Train con Luna dopo il pilota; poi riaddestramento (contesti multi-documento dalle basi, negativi difficili dalla stessa base, loss con più span positivi, warm-start contro controllo), con criterio di successo fissato prima: ≥ +1 punto a 2K sul dev difficile con validazione a 2 blocchi per documento, nessun calo sulla fetta lessicale.
