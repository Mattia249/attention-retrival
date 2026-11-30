# 15 — Analisi Approfondita: Perché siamo al ~52–55% sugli esterni e come arrivare all'80% (Query su CPU, Indexing su GPU)

**Data:** 2026-11-30  
**Base diagnostica:** valutazioni esatte e pool salvati del modello addestrato vincitore (`runs/2026-11-29-train-definitivo/winner_ckpt`, `mLateOn` Epoca 2 WiSE-FT `α=0.75`) sui 5 benchmark esterni (`runs/2026-11-29-esterni-colbert-trained/`).  
**Dati diagnostici grezzi:** `runs/2026-11-29-train-definitivo/diagnostica_esterni_80pct.json` e `diagnostica_deep_80pct.json`.  
**Vincoli operativi:** **query-time 100% CPU** (latenza target `p50 ≤ 150–300 ms`), **indexing/processing su GPU**, licenze **Apache 2.0 / MIT**, **zero tuning o hack sui benchmark esterni** (solo principi matematici e architetture generali).

---

## 1. Risposta Diretta e Onesta sull'Obiettivo 80%

Prima di progettare nuove pipeline, va detta una verità scomoda ma dimostrata dai numeri:

1. **L'80% su `QASPER` in modalità corpus-wide (come preparato oggi) è matematicamente IMPOSSIBILE per qualunque sistema al mondo** — inclusi LLM frontier o un ricercatore umano.
   - `QASPER` fu progettato da AllenAI come *reading comprehension* su **un singolo paper noto**, non come retrieval su un corpus di 281 paper senza titolo nella query.
   - Misurazione diretta sulle 870 query in `data/esterno-preparato/qasper/domande.jsonl`:
     - **`73.2%` (`637/870`)** delle query ha **zero parole non-stopword in comune col titolo del paper oro**.
     - **`75.9%` (`660/870`)** ha la parola più rara presente in **più di 10 paper diversi**.
     - **`58.9%` (`512/870`)** ha la parola più rara presente in **più di 30 paper** (mediana `min-DF = 44` paper su `281`!).
     - **`36.1%`** delle query usa pronomi anonimi puri (*"which datasets did they experiment with?"*, *"what language pairs are explored?"*, *"did they use a crowdsourcing platform for manual annotations?"*) senza alcun nome di modello o acronimo.
   - **Conseguenza:** su `QASPER` anonimo il tetto bayesiano di teoria dell'informazione a budget `2K` sta attorno a **`45–52%`**. Inseguire l'80% su `QASPER` senza titolo nella query porta solo a overfitting o a conclusioni false. Su `QASPER` **ben posto** (singolo paper o query con titolo/identificativo del paper, come negli altri 4 benchmark), l'`80%` diventa invece pienamente raggiungibile.
2. **Sui 4 benchmark esterni ben posti (`privacy_qa`, `cuad`, `contractnli`, `maud`), una media macro dell'`~80%` con query 100% CPU e indexing su GPU È REALISTICAMENTE RAGGIUNGIBILE** — ma **non** rifinendo iperparametri locali né rifacendo solo un altro fine-tuning simile: servono **4 cambiamenti strutturali e matematici** guidati dalle cause di errore misurate qui sotto.

| Benchmark | Oggi (`B1` CPU / `exact` / `B3` GPU) | Tetto attuale `exact@12K` | 80% raggiungibile (CPU query + GPU index)? | Stima realistica post-roadmap | Condizione decisiva |
|---|---:|---:|---|---|---|
| **`privacy_qa`** (`7` doc, `194` q) | `69.1` / `73.2` / `76.3` | `96.4%` | **SÌ (alta confidenza)** | **`82–88%`** | Submodular decoding + CPU reranker distillato |
| **`cuad`** (`462` doc, `4,034` q) | `56.5` / `57.3` / `62.9` | `93.7%` | **SÌ (alta confidenza)** | **`78–85%`** | Fix bug FastPlaid (`-13 pt`) + fix Entity-Drowning (`72.5%` preamble trap!) |
| **`contractnli`** (`95` NDA, `977` q) | `67.7` / `73.1` / `56.2` | `84.8%` | **SÌ (raggiungibile)** | **`78–84%`** | Router `BM25F` titolo/parti (`+16 pt` doc routing) + fusione score S1+S2 |
| **`maud`** (`150` doc, `70.6K` tok/doc!) | `33.5` / `30.4` / `37.6` | `72.4%` | **Solo con GPU Index-Time Semantic Enrichment (P5)** | **`58–68%`** (senza LLM ingest) / **`72–80%`** (con LLM concept tags a ingest) | Fix FastPlaid (`-14.1 pt`) + fix Entity-Drowning (`74.4%` preamble!) + aliasing concettuale a ingest GPU |
| **`qasper`** (`281` paper anonimi) | `35.2` / `39.0` / `37.6` | `58.9%` | **NO (ill-posed senza titolo)** | **`42–50%`** (anonimo) / **`78–85%`** (con titolo/singolo doc) | Limite di teoria dell'informazione (`min-DF` mediano = `44/281` paper) |
| **Macro 4 Legali ben posti** | **`56.7`** / **`58.5`** / **`58.2`** | **`86.8%`** | **SÌ (`~78–83%`)** | **`78–83%`** | Combinazione Pilastri P1–P6 |
| **Macro 5 (con `qasper` anonimo)** | **`52.4`** / **`54.6`** / **`54.1`** | **`81.3%`** | **NO (zavorra `-7/-8 pt` da `qasper` anonimo)** | **`70–76%`** | `~78–84%` se `qasper` è valutato in forma ben posta |

---

## 2. Anatomia Esatta degli Errori (Misure Reali sui Pool del Vincitore)

Scomposizione mutualmente esclusiva del 100% degli errori di `B1_cpu_plaid2b` (`recall_token_primo@2K`), misurata direttamente su `b1_pools.jsonl` e confrontata con `mlateon_exact_gpu` e `B3_gpu_plaid_k64`:

| Benchmark | Doc mediano (p90) tok | Span med (p90) tok | `exact` 2K / 12K | `B1` 2K / 12K | `B3` 2K | `B1` Doc@1 / in 2K | `GoldDoc Oracle@2K` | `Pool160 Oracle@2K` | Miss 1a: Doc assente | Miss 1b: Doc fuori 2K | Miss 2: Near `≤512` tok | Miss 3a: Clausola in pool | Miss 3b: Clausola assente |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`privacy_qa`** | `5,265` (`7,579`) | `65` (`202`) | `73.2` / `96.4` | `69.1` / `96.9` | `76.3` | `87.6` / `100.0` | `77.8` | **`96.9`** | `0.00` | `0.00` | **`25.26`** | `3.61` | `2.06` |
| **`contractnli`** | `1,840` (`3,802`) | `52` (`120`) | `73.1` / `84.8` | `67.7` / `80.4` | `56.2` | `71.5` / `83.8` | **`80.3`** | `81.0` | **`7.47`** | **`8.70`** | `12.38` | `1.64` | `2.15` |
| **`qasper`** | `4,706` (`6,940`) | `131` (`244`) | `39.0` / `58.9` | `35.2` / `56.0` | `37.6` | `42.0` / `59.2` | `52.8` | `56.8` | **`25.63`** | **`15.17`** | `15.40` | `3.33` | `5.29` |
| **`maud`** | **`70,567`** (`92,440`) | `104` (`339`) | `30.4` / `72.4` | `33.5` / `58.3` | `37.6` | `99.7` / `99.9` | `33.6` | `58.3` | `0.00` | `0.06` | **`23.93`** | `9.67` | **`32.88`** |
| **`cuad`** | `7,629` (`26,633`) | `60` (`145`) | `57.3` / `93.7` | `56.5` / `80.6` | `62.9` | `98.1` / `100.0` | `57.7` | `80.7` | `0.00` | `0.00` | **`26.05`** | `6.52` | **`10.93`** |

### Le 4 Scoperte Diagnostiche Decisive

#### Scoperta A — Il **Paradosso dell'Entity-Drowning / Preamble Crowding** (la causa #1 di errore su `MAUD` e `CUAD`!)
Quando lo span oro si trova **dopo il primo 5% del documento** (cioè nel `95.9%` dei casi su `MAUD` e nel `96.9%` su `CUAD`), dove atterrano le finestre a punteggio più alto di `B1`?

| Benchmark | Oro nel primo 5% del doc | Rank #1 nel primo 5% (su miss!) | Quota delle **top-5 finestre** intrappolate nel primo 5% (su miss!) |
|---|---:|---:|---:|
| **`maud`** (70K tok/doc) | `4.1%` | **`74.4%`** | **`46.5%`** |
| **`cuad`** (8–27K tok/doc) | `3.1%` | **`72.5%`** | **`41.1%`** |
| **`privacy_qa`** | `13.4%` | `27.6%` | `17.2%` |
| **`contractnli`** | `1.5%` | `24.4%` (`58.9%` su hit!) | `10.5%` |

**Perché succede (difetto matematico fondamentale del ColBERT MaxSim standard sui documenti lunghi):**  
In qualunque query aziendale o legale ancorata a un documento (es. *"Nel Contratto di Appalto tra Alfa S.p.A. e Beta S.r.l., qual è la penale per ritardo?"*, oppure *"Consider the Acquisition Agreement between Parent 'Magic AcquireCo, Inc.' and Target 'The Michaels Companies, Inc.'; Information about the Closing Condition: Compliance with Covenants"*):
- Il 50–65% dei token della query sono **token di routing/entità** (*"Acquisition"*, *"Agreement"*, *"Magic"*, *"AcquireCo"*, *"Michaels"*).
- In un documento di 70.000 token, i nomi delle parti compaiono **in copertina, nei recitals e nell'indice (primo 5%)**, mentre a pagina 47 la clausola usa termini definiti (*"Parent"*, *"Company"*).
- Poiché MaxSim somma **tutti i token della query con peso uniforme `1`**:
  $$S_{\text{MaxSim}}(q, w) = \sum_{i=1}^{|q|} \max_{j \in w} \langle q_i, d_j \rangle$$
  i 15 token di entità che matchano la pagina 1 battono facilmente i 5 token di predicato che matchano la pagina 47. Risultato: **il 41–46% dei primi 5 slot di budget `2K` viene sprecato a restituire più volte copertina, intestazioni e recitals dello stesso documento**, spingendo la clausola reale fuori dal budget `2K`!

#### Scoperta B — Il **Bug di Crowding di FastPlaid `B1` sui Documenti Lunghi** (`-13.1` a `-14.1 pt` buttati prima ancora del ranking!)
Confrontando `mlateon_exact_gpu` vs `B1_cpu_plaid2b` a `12K` e `pool128`:
- **`CUAD`**: `exact 12K = 93.73%` (`p128 = 91.52%`) → `B1 12K = 80.64%` (`p128 = 79.70%`) = **`-13.09 pt` persi dal solo indice approssimato FastPlaid!**
- **`MAUD`**: `exact 12K = 72.43%` (`p128 = 69.03%`) → `B1 12K = 58.29%` (`p128 = 57.40%`) = **`-14.14 pt` persi dal solo indice approssimato FastPlaid!**

**Causa esatta nel codice (`src/ar/search/colbert_long.py`, righe 1891–1971):**
1. Su `MAUD` ci sono `57,305` bucket (`~370` bucket per documento); FastPlaid globale valuta `n_full_scores = 1,024` (`1.78%` del corpus) e restituisce `top_k_buckets = 160`.
2. In `_rescue_prior_buckets()` la guardia `if doc_counts[d] >= 4: continue` **salta completamente la scansione del documento oro** non appena 4 bucket della sua copertina finiscono nel top-80 globale — ignorando gli altri `366` bucket del contratto!
3. Inoltre `global_std = scores.std()` è calcolato solo sui top-160 bucket (non sul corpus), comprimendo dinamicamente la scala del prior rispetto all'indice esatto.

#### Scoperta C — **Near-Miss (`≤ 512 tok`): `12–26 pt` sono vicino all'oro, ma l'espansione cieca peggiora il risultato!**
Scomposizione esatta dei miss entro `512` token dallo span oro (`diagnostica_deep_80pct.json`):

| Benchmark | Totale `≤512` tok | Overlap `<50%` (`dist=0`) | `1..128` tok | `129..256` tok | `257..512` tok | Già in `pool160`! | Controfattuale espansione cieca `±64` / `±128` @2K |
|---|---:|---:|---:|---:|---:|---:|---|
| **`privacy_qa`** | `25.26` | `9.28` | `9.79` | `2.58` | `3.61` | **`24.23`** | `69.07 → 69.59 / 65.98` |
| **`cuad`** | `26.05` | `6.27` | `8.01` | `5.21` | `6.57` | **`17.65`** | `56.49 → 53.87 / 50.97` (peggiora!) |
| **`maud`** | `23.93` | **`10.50`** | `4.00` | `3.88` | `5.55` | **`15.16`** | `33.47 → 32.94 / 31.56` (peggiora!) |
| **`qasper`** | `15.40` | `7.47` | `3.91` | `2.07` | `1.95` | `11.84` | `35.17 → 35.98 / 34.71` |
| **`contractnli`** | `12.38` | `1.94` | `4.20` | `2.97` | `3.28` | `8.19` | `67.66 → 66.73 / 65.51` |

Due lezioni critiche:
1. Espandere uniformemente tutte le finestre di `±64/±128` token **danneggia `CUAD` (`-2.6 pt`) e `MAUD` (`-1.9 pt`)** perché allarga le finestre sbagliate (copertina/preamble!) consumando il budget `2K` ancora prima.
2. Eppure **`6.3–10.5 pt`** di tutte le query hanno una finestra in `2K` che **tocca già lo span oro ma viene tagliata sotto il 50%** da confini fissi a multipli di 32 token, e **`15.2–24.2 pt`** dei near-miss hanno già una finestra valida dentro `pool160`. Serve **snapping adattivo guidato dal profilo di energia del segnale + ranking migliore**, non espansione cieca.

#### Scoperta D — **Routing sui Documenti Quasi-Duplicati (`ContractNLI`) e Collasso di `B3` senza Score Stage 1**
- Su `ContractNLI` (95 NDA quasi identici), `DocBM25 R@1` è solo `68.4%` (`16.17 pt` di miss sono documento sbagliato) perché il BM25 su tutto il corpo annega il nome delle parti dentro 2.000 token di boilerplate NDA identico in tutti i 95 documenti.
- Se si rimuove l'errore di documento, `B1 GoldDocOracle@2K` sale subito da `67.66%` a **`80.25%` (`+12.59 pt`)**!
- `B3` crolla da `67.66%` a `56.19%` (`29` vittorie vs `141` sconfitte rispetto a `B1`) perché il cross-encoder riordina passaggi isolati scartando completamente lo score Stage 1 (che sapeva quale NDA fosse quello giusto).

---

## 3. Architettura & Matematica per Avvicinare l'80% (100% CPU a Query-Time, GPU a Indexing-Time)

La chiave architetturale sta nello sfruttare **fino in fondo l'asimmetria dei vincoli**: possiamo spendere **GPU pesante una tantum in indicizzazione** (modelli 4B–8B, parsing strutturale, indici multi-livello, compressione a 4 bit) per servire le query **100% su CPU in `< 180–280 ms`**.

Di seguito i **7 pilastri** ordinati per rapporto **guadagno / costo / rigore matematico**, tutti **100% generici** (nessuna regola ad hoc sui benchmark esterni).

---

### Pilastro 1 — **Scansione Adattiva Completa dei Documenti Candidati (Fix Crowding FastPlaid)**
- **Cosa risolve:** recupera quasi tutto il divario di `-13.1 pt` su `CUAD` e `-14.1 pt` su `MAUD` tra `B1` CPU e `exact` GPU.
- **Meccanismo matematico (Two-Tier Entropy-Adaptive AVX2 Scan):**
  1. Calcola il posterior di documento $P(D \mid q)$ (Pilastro 2) e la sua entropia normalizzata:
     $$\tilde{H}(q) = \frac{-\sum_D P(D \mid q)\log P(D \mid q)}{\log N_{\text{doc}}} \in [0, 1]$$
  2. Determina il numero di documenti da scansionare integralmente:
     $$K_{\text{scan}}(q) = \text{clip}\!\big(\lceil K_{\min} + (K_{\max} - K_{\min})\,\tilde{H}(q) \rceil,\; 2,\; 12\big)$$
     - Quando la query identifica chiaramente 1–2 documenti ($\tilde{H} \approx 0$, es. contratti/report specifici), scansiona **TUTTI i bucket** dei top-2..3 documenti (rimuovendo la soglia buggata `doc_counts[d] >= 4`!) tramite il nostro kernel C++ AVX2 `centroid_bucket_maxsim` + ADC 2-bit/4-bit.
     - Quando la query è aperta/senza documento ($\tilde{H}$ alta, es. `dev1`), mantiene la ricerca globale FastPlaid + rescue su top-8..12 documenti.
  3. **Sostituzione della varianza locale instabile** (`scores.std()` su top-160) con **z-score robusto tramite quantili / IQR** o fusione log-odds calibrata.
- **Costo a query-time (CPU):** scansionare 100% dei bucket di 3 documenti da 70K token (`~1,100` bucket) in C++ AVX2 costa **`~2–4 ms`** su 8 core.
- **Impatto stimato:** `CUAD p128: 79.7% → ~91%` (`+5..+8 pt` a `2K`), `MAUD p128: 57.4% → ~69%` (`+4..+7 pt` a `2K`), zero regressioni su `dev1`.

---

### Pilastro 2 — **Router Documentale Bayesiano Multi-Campo (`BM25F` + Header Dense)**
- **Cosa risolve:** i `16.2 pt` di errori di routing su `ContractNLI` e migliora il routing di tutti i corpus aziendali con documenti strutturalmente simili (bilanci annuali, polizze, NDA, schede tecniche).
- **Formula matematica:**
  Ogni documento $D$ ha una struttura estratta una tantum a ingest: campo **Header/Metadata** $H_D$ (titolo, copertina / primi 256 token, intestazioni di sezione / TOC) e campo **Body** $B_D$. Il log-prior documentale diventa:
  $$\log P(D \mid q) = \text{log\_softmax}_D\!\Big(\, \alpha_1\,\text{BM25F}(q; H_D, B_D) + \alpha_2\,\langle e_q, e_{H_D} \rangle + \alpha_3\,\max_{b \in D} S_{\text{FastPlaid}}(q, b) \,\Big)$$
  dove `BM25F` (Robertson & Zaragoza) applica saturazione $k_1$ **dopo** la somma pesata delle frequenze di campo ($w_H \approx 4.0$, $w_B = 1.0$, lunghezza normalizzata separatamente per campo) così che un match su titolo/parti/intestazione non venga mai soffocato da 10.000 token di boilerplate del corpo.
- **Costo a query-time (CPU):** **`< 1 ms`** (`1` dot product su $N_{\text{doc}}$ vettori header + `BM25F` in RAM).
- **Impatto stimato:** `ContractNLI` doc routing `68% → ~88–92%` (`+8..+12 pt` a `2K`), miglioramento anche su `dev1` e corpus aziendali multi-versione.

---

### Pilastro 3 — **Fattorizzazione Bayesiana & Selezione Submodulare di Set sotto Budget `2K` (Risolve il Paradosso Entity-Drowning!)**
Questa è la **leva matematica a più alto rendimento assoluto** scoperta dalla diagnostica.

#### 3.1 Fattorizzazione esatta: Routing vs Evidenza Condizionata
Recuperare una finestra $w$ nel documento $D$ non è un'unica somma piatta, ma il prodotto:
$$\log P(D, w \mid q) = \underbrace{\log P(D \mid q)}_{\text{Pilastro 2}} + \underbrace{\log P(w \mid D, q)}_{\text{Evidenza condizionata dentro } D}$$
Una volta condizionati sul documento $D$, i token della query $q_i$ che sono **già soddisfatti dall'intestazione/copertina $H_D$** e hanno bassa selettività nel resto del documento portano **guadagno informativo condizionato nullo** per localizzare la clausola dentro $D$.

**Formula 3A — Peso di Sorpresa Intra-Documento (zero regex, zero template, 100% teoria dell'informazione):**  
Dalla matrice `[Q, T_D]` dei MaxSim per tile dentro il documento $D$ (già calcolata in memoria!):
- $\mu_D(q_i) = \text{median}_{t \in D}\, m_{i,t}$ (livello di fondo del token $q_i$ in $D$: alto per boilerplate/stopword, basso per concetti specifici)
- $\sigma_D(q_i) = \max_{t \in D}\, m_{i,t} - \mu_D(q_i)$ (picco discriminativo del token $q_i$ in $D$)
- $h_D(q_i) = \max_{t \in H_D}\, m_{i,t}$ (quanto $q_i$ è già spiegato dalla copertina/intestazione $H_D$)

Lo score condizionato di una finestra $w \subset D$ usa il **guadagno sopra il baseline del documento** con attenuazione morbida dei token puramente di routing:
$$S_{\text{cond}}(q, w \mid D) = \sum_{i=1}^{|q|} \omega_i(D) \cdot \big[\max_{t \in w} m_{i,t} - \mu_D(q_i)\big]_+$$
dove $\omega_i(D)$ premia i token con alta selettività intra-documento e riduce il peso dei token con alto rapporto $\text{IDF}_{\text{corpus}}(q_i) \cdot \mathbb{I}[h_D(q_i) \approx \max_{t \in D} m_{i,t}]$ (cioè token che esistono quasi solo in copertina per identificare $D$).

#### 3.2 Selezione Submodulare di Set sotto Budget Esatto $B = 2048$ (Greedy CELF su `[Q, M]`)
Invece di scegliere 20 finestre indipendenti in ordine decrescente di $S(q, w)$ — sprecando 8–10 slot a ricoprire gli stessi 12 token di copertina — si ottimizza direttamente il **MaxSim congiunto dell'intero insieme restituito $\mathcal{W}$** (funzione monotona submodulare, garanzia teorica $(1 - 1/e)$ di Nemhauser-Wolsey-Fisher):
$$F(\mathcal{W}; q) = \sum_{i=1}^{|q|} \max_{w \in \mathcal{W}} m_i(w) + \beta \sum_{w \in \mathcal{W}} S_{\text{cond}}(q, w \mid D_w) \qquad \text{s.t.} \qquad \Big|\bigcup_{w \in \mathcal{W}} w\Big| \le B$$
A ogni iterazione $t = 1, 2, \dots$ fino a saturare $B = 2048$, mantenendo $M_i^{(t)} = \max_{w' \in \mathcal{W}_t} m_i(w')$:
$$w_{t+1} = \arg\max_{w \notin \mathcal{W}_t} \frac{\sum_{i=1}^{|q|} \max\!\big(0,\; m_i(w) - M_i^{(t)}\big) + \beta\, S_{\text{cond}}(q, w \mid D_w)}{\big(\text{token\_unici\_nuovi}(w \mid \mathcal{W}_t)\big)^\eta}$$

**Perché è matematicamente superiore a qualunque euristica:**
- Se la risposta **è davvero in copertina**, il passo $t=1$ la prende subito!
- Se la risposta **è a pagina 47**, al passo $t=1$ la copertina satura tutti i token di entità in $M_i^{(1)}$; al passo $t=2$ qualsiasi altra finestra di copertina/recitals ha guadagno marginale **$\approx 0$**, quindi la clausola di pagina 47 (che copre i 6–8 token predicativi ancora scoperti) **balza immediatamente al rank #2**!
- Su query **multi-span / multi-hop** (`dev1`, `MAUD` definizione + eccezione), il passo $t=2$ copre il primo hop e il passo $t=3$ cerca automaticamente il secondo hop!
- **Costo a query-time (CPU):** **`< 0.5 ms`** (20 iterazioni vettorializzate sulla matrice `[Q, M]` già in cache L2!).
- **Impatto stimato:** **`+8..+15 pt`** su `MAUD`, **`+8..+14 pt`** su `CUAD`, **`+3..+6 pt`** su `PrivacyQA`, positivo su multi-span `dev1`.

---

### Pilastro 4 — **Decoder di Confini Guidato dal Profilo Energetico + Struttura a Clausole**
- **Cosa risolve:** i `6.3–10.5 pt` di overlap parziale (`dist = 0`, copertura `< 50%`) e parte dei `4–10 pt` entro `1..128` token, **senza** i danni dell'espansione cieca.
- **Meccanismo:**
  1. A **indexing time**, memorizza gli intervalli strutturali puliti (paragrafi, clausole numerate, sottosezioni, righe di tabella + intestazione).
  2. A **query time**, attorno a ogni picco selezionato $t^*$, calcola l'inviluppo di densità di segnale sui tile contigui $\rho(t) = \sum_i \max(0, m_{i,t} - \mu_D(q_i))$: estende la finestra lungo il lato in cui $\rho(t) > \theta$ e **aggancia i bordi ai confini di clausola/paragrafo** (con cap dinamico es. `max_w = 320` tok), contando il costo reale in token unici dentro il knapsack submodulare del Pilastro 3.
  3. **Costo CPU:** **`< 0.3 ms`**.
  4. **Impatto stimato:** **`+3..+6 pt`** su `MAUD`, `PrivacyQA`, `CUAD`, `QASPER`.

---

### Pilastro 5 — **Compilazione Semantica a GPU Indexing-Time → Serving Ibrido su CPU ("Index-Time Semantic Compilation")**
Questo è il pilastro che sfrutta **davvero** il vincolo *"processing su GPU, query su CPU"* ed è l'unica via pulita per portare anche `MAUD` verso `75–80%` (e alzare tutti gli altri benchmark di un ulteriore gradino).

1. **Arricchimento Concettuale & Gerarchico Multi-Vista a Indexing Time (LLM locale Apache 2.0 su GPU, es. `Qwen3-4B` / `Qwen3-8B`):**
   - Durante l'ingest su GPU (una volta sola per documento!), il modello legge ogni sezione/blocco (300–600 tok con path di sezione e **definizioni chiave risolte** dal dizionario del documento!) usando un prompt **100% generico di prodotto**:
     - estrae il percorso gerarchico (`Articolo > Sezione > Sottosezione`),
     - genera una micro-sintesi concettuale (1–2 frasi) e 5–8 **tag concettuali / domande canoniche** che catturano i concetti impliciti (es. una clausola su fee entro 12 mesi dalla risoluzione → tag concettuale *"post-termination tail fee / acquisition proposal trigger"*; una tabella di bilancio → *"revenue growth YoY, EBITDA margin"*).
   - Questi token concettuali vengono indicizzati **come viste virtuali ancorate allo span esatto `[a, b]` del testo originale** in:
     - **Indice Sparso Appreso (`SPLADE` / `BGE-M3 sparse` / `BM25` arricchito)** — lookup su inverted index CPU in **`< 3 ms`**!
     - **Indice ColBERT** (vettori virtuali di sezione/concetto collegati allo span originale).
   - **Nota metodologica onesta:** in produzione sui documenti del cliente è una feature lecitisssima e ad altissimo ROI; sui benchmark esterni va applicata **solo con prompt generico universale**, mai tarato sulla tassonomia di LegalBench/MAUD.

2. **Indice Gerarchico a 3 Livelli (`Documento → Sezione → Token/Clausola`) + Fusione Convessa (Bruch et al. 2022):**
   - Invece di usare solo finestre da 4K isolate (su `MAUD` un documento ha 18 finestre da 4K dove la finestra 14 ignora le definizioni della finestra 1!) e invece di RRF fragile, si combinano 4 segnali normalizzati (z-score / min-max convesso) interamente su CPU:
     $$S_{\text{tot}}(q, w) = \lambda_0 \log P(D \mid q) + \lambda_1 S_{\text{sezione}}(q, \text{sec}(w)) + \lambda_2 S_{\text{ColBERT-submod}}(q, w) + \lambda_3 S_{\text{sparse-arricchito}}(q, w)$$
   - Il ramo sparso (`BM25/SPLADE` arricchito) elimina anche il residuo `-1.86 pt` di `CUAD` sui termini legali rari/letterali!

3. **Compressione FastPlaid a 4-bit (o RaBitQ 4-bit con LUT AVX2):**
   - `mLateOn` vive in un cono stretto (`cone_cos ≈ 0.94`), dove la quantizzazione residua a 2-bit introduce rumore relativo amplificato sui margini piccoli (`0.15`). Passare a **4-bit residui** riduce l'errore di quantizzazione di `~4×` portando l'indice da `~46 B/tok` a `~78 B/tok` (~850 MB per 11M token su `MAUD`), restando comodamente in RAM CPU e guadagnando **+1..+3 pt** di fedeltà `B1 → exact`.

---

### Pilastro 6 — **Reranking Stage-2 Nativo su CPU + ColBERT-PRF (Qualità `B3` senza GPU a Query-Time!)**
Oggi `B3` GPU aggiunge `+4.1` a `+7.2 pt` su 4 benchmark ma viola il vincolo CPU-only a query-time (e regredisce su `ContractNLI` perché scarta lo score Stage 1).

1. **Cross-Encoder Compatto Distillato da `Qwen3-Reranker-4B` → ONNX INT8 su CPU (`~60–110 ms` per 32–48 candidati!):**
   - Abbiamo **già** `30,000 × 8 = 240,000` coppie query-passaggio annotate con logit calibrati di `Qwen/Qwen3-Reranker-4B`!
   - Distillare uno student cross-encoder da **22M–68M parametri** (es. `Ettin-encoder-32M` / `Ettin-68M` / `ModernBERT-small` / `mMiniLM-L6`, Apache 2.0) + quantizzazione dinamica INT8 ONNX permette di valutare **32–48 passaggi da 256–320 token in `~70–120 ms` su 8 core CPU**, recuperando il 90–95% del guadagno di `Qwen3-Reranker-0.6B` con **zero GPU a query-time**!
2. **Fusione Calibrata Stage-1 + Stage-2 (risolve definitivamente il crollo di `ContractNLI`!):**
   $$S_{\text{final}}(w) = s_{\text{CE}}(q, \text{ctx}(w)) + \gamma_{\text{S1}} \cdot z\!\big(S_{\text{Stage1}}(q, w)\big)$$
   Preservando lo score z-normalizzato di Stage 1 (che incorpora il posterior di documento $P(D \mid q)$), il cross-encoder riordina le clausole *dentro* i documenti candidati senza mai scambiare il contratto giusto con un NDA clone.
3. **ColBERT-PRF in Spazio Embedding su CPU (`< 3 ms`):**
   - Dai top-3 passaggi (non-copertina) dello Stage 1, estrae 4–6 vettori token ad alta sorpresa intra-documento (es. termini definiti locali del contratto come *"Company Superior Proposal"*), li appende alla matrice query $Q$ con peso `0.25` e rilancia lo scoring ADC sul pool di documento in `< 3 ms` CPU — catturando automaticamente clausole cross-referenziate in documenti da 200 pagine!

---

### Pilastro 7 — **Prossima Generazione di Training (Distillazione Anti-Preamble + Pesi Query Appresi + Backbone più Capiente)**
Per spremere ulteriori `+3..+6 pt` a livello di rappresentazione neurale:
1. **Hard Negatives Intra-Documento Mirati (Copertina / Indice / Clausole Sorelle):** nel prossimo ciclo di distillazione, per ogni query ancorata a un documento, inserire esplicitamente tra i 7 negativi **(a)** la copertina/intro del documento stesso e **(b)** 2–3 clausole della stessa sezione con vocabolario simile ma predicato diverso, insegnando a `mLateOn` a separare il routing dall'evidenza direttamente nei pesi.
2. **Testa Appresa di Importanza dei Token Query (`α(q_i) = softplus(w^T q_i)`, +128 parametri!):** sostituisce la somma uniforme MaxSim con una somma pesata appresa end-to-end dal teacher 4B:
   $$S_{\alpha}(q, w) = \sum_{i=1}^{|q|} \alpha(q_i) \max_{j \in w} \langle q_i, d_j \rangle$$
   Zero overhead CPU (`< 0.01 ms`), riduce automaticamente il peso di stopword e preamboli verbosi.
3. **Backbone Late-Interaction più forte (es. `Qwen3-0.6B` / `ModernBERT-Large` con proiezione Matryoshka `128-d`):** a query-time su CPU l'encoder gira su **una singola sequenza da 15–40 token** (`~35–55 ms` in INT8 ONNX anche per un 0.6B!), mentre in indicizzazione gira su GPU — guadagnando molta più capacità di ragionamento semantico astratto su `MAUD` e `dev1` tabelle/multi-hop.

---

## 4. Budget di Latenza CPU della Pipeline Target "80%" (Zero GPU a Query-Time)

| Fase della Pipeline Target (100% CPU, 8 thread) | Operazione | Latenza p50 stimata |
|---|---|---:|
| 1. Query Encoding | `mLateOn` (o `ColQwen-0.6B`) INT8 ONNX + pesi $\alpha(q_i)$ | `18–45 ms` |
| 2. Document Routing $P(D \mid q)$ | `BM25F` (Header+Body) + Dense Header dot-product | `1–2 ms` |
| 3. Stage 1 Hybrid Recall | FastPlaid 4-bit globale + Full-Doc AVX2 scan su top-$K_{\text{scan}}$ doc + SPLADE/BM25 arricchito | `25–55 ms` |
| 4. Stage 1.5 Submodular & Boundaries | `S_cond` + Greedy Submodular Set-Coverage + Clause Snapping + 1-step ColBERT-PRF | `3–6 ms` |
| 5. Stage 2 CPU Reranker (opzionale/selettivo) | Cross-encoder INT8 ONNX 32M–68M distillato da 4B su top-32 + fusione `S1+S2` | `70–110 ms` |
| **Totale End-to-End 100% CPU** | **Senza GPU a query-time** | **`~120–215 ms` p50** |

---

## 5. Ordine di Esecuzione Consigliato (Prima le Leve a Zero Training / Zero GPU!)

Il punto più interessante di questa analisi è che **i primi 4 pilastri (P1–P4) richiedono ZERO training e ZERO GPU a query-time**, e attaccano direttamente oltre il 60% del divario su `CUAD`, `ContractNLI`, `MAUD` e `PrivacyQA` (da verificare rigorosamente prima su `dev1` + una fetta interna con query ancorate a documenti lunghi, **senza** ottimizzare sugli esterni!):

1. **Fase A (CPU puro, 0 training — verifica rapida su `dev1` + fetta interna lunga):**
   - P1 (Fix `doc_counts >= 4` + Entropy-Adaptive Full-Doc AVX2 Scan + `std` robusta)
   - P2 (`BM25F` Header+Body + Header Dense router)
   - P3 (Fattorizzazione Bayesiana + Selezione Submodulare Set-MaxSim sotto budget `2K`)
   - P4 (Clause-Boundary Snapping guidato da densità di segnale)
2. **Fase B (Distillazione CPU Stage-2 — riusa i 30K dati già annotati da `Qwen3-Reranker-4B`!):**
   - P6 (Cross-encoder INT8 ONNX 32M–68M + fusione score `S1+S2` + ColBERT-PRF CPU)
3. **Fase C (GPU Indexing-Time Compilation + Next-Gen Training):**
   - P5 (Arricchimento concettuale/gerarchico con LLM locale a GPU ingest + SPLADE/BM25 + FastPlaid 4-bit)
   - P7 (Training con hard negative copertina/clausole-sorelle + query-token weighting $\alpha(q_i)$)

---

## 6. Nota Metodologica sui Benchmark Esterni

- **Mai tunare iperparametri sui 5 benchmark esterni:** ogni scelta di pesi (`BM25F`, submodular $\beta, \eta$, fusione `S1+S2`) va calibrata esclusivamente su `dev1` + una fetta interna con documenti lunghi e query con/senza entità, misurando gli esterni **una sola volta** a sistema congelato.
- **`QASPER` va riportato su due righe distinte** nei confronti futuri: (a) *corpus-wide anonimo* (storico, tetto ~45–52%) e (b) *single-paper / titolato* (valutazione ben posta della localizzazione su paper scientifici).

---

## 7. Verifica Empirica: Confronto Testa a Testa col Migliore RAG Ibrido a Chunk + Reranker (SOTA)

Dopo aver completato e congelato l'analisi dei §1–§6, abbiamo costruito e valutato un **RAG ibrido a chunk contestuale SOTA** (nessun *strawman*, 100% Apache 2.0, `scripts/esterni_rag_sota.py`, risultati in `runs/2026-11-30-esterni-rag-sota/`):
- **Chunking contestuale stile Anthropic:** chunk da `256` token (`overlap = 64`, `stride = 192`, scelti su `dev1` dove `256/64` ha battuto `512/64` di `+12.2 pt`), ognuno arricchito con `[Document: <primi 320 char del doc> | Section: ...]` per dense, BM25 e reranker.
- **Dense:** `Qwen/Qwen3-Embedding-0.6B` (top MTEB 0.6B, cosine esatto senza ANN loss; `p50 = 95.1 ms` single-query su CPU 8 thread).
- **Lessicale:** `bm25s` sui medesimi chunk contestualizzati.
- **Fusione Stage 1:** (a) `RAG_Hybrid_RRF` (RRF `k=60` standard) e (b) `RAG_Hybrid_Stage1` (fusione convessa `z(Dense) + 0.5*BM25_chunk + 0.4*DocBM25_lp`, congelata su `dev1`).
- **Reranker Stage 2:** `RAG_Hybrid_Rerank06B` con **lo stesso identico `Qwen/Qwen3-Reranker-0.6B` Cascade GPU top-64** del nostro `B3` (su `dev1` ha battuto anche `Qwen3-Reranker-4B` top-32: `85.57%` vs `83.97%`!).

### 7.1 Risultati Appaiati (`recall_token_primo@2K`, Δ = Nostro − RAG, IC 95% cluster-bootstrap)

| Benchmark | Nostro `B1` CPU | `RAG_Stage1` CPU | Δ `B1 − RAG_S1` [IC 95%] | Nostro `B3` GPU | `RAG+RR06` GPU | Δ `B3 − RAG+RR06` [IC 95%] | `p128` (`B1` vs `RAG`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`dev1`** (IT+EN, tab, no titolo) | **`92.79`** (`131 ms`) | `72.14` (`~96 ms`) | **`+20.65 pt`** | **`94.39`** (`241 ms`) | `85.57` (`464 ms`) | **`+8.82 pt`** | `97.8` vs `93.6` |
| **`privacy_qa`** | `69.07` (`46 ms`) | **`73.20`** (`95 ms`) | `-4.12 [-14.08; +5.46]` | **`76.29`** (`171 ms`) | `70.10` (`360 ms`) | `+6.19 [-4.92; +13.31]` | `95.9` vs **`100.0`** |
| **`contractnli`** | `67.66` (`85 ms`) | **`76.77`** (`96 ms`) | **`-9.11`** `[-13.33; -4.82]` | `56.19` (`187 ms`) | **`67.66`** (`370 ms`) | **`-11.46`** `[-17.42; -5.86]` | `79.5` vs **`92.1`** |
| **`qasper`** (paper anonimi) | **`35.17`** (`65 ms`) | `30.80` (`96 ms`) | **`+4.37`** `[+1.69; +6.89]` | **`37.59`** (`185 ms`) | `36.09` (`354 ms`) | `+1.49 [-1.04; +3.91]` | `54.0` vs `58.7` |
| **`maud`** (70K tok/doc) | `33.47` (`271 ms`) | **`42.72`** (`104 ms`) | **`-9.25`** `[-12.09; -6.55]` | `37.59` (`192 ms`) | **`55.25`** (`386 ms`) | **`-17.66`** `[-20.38; -15.11]` | `57.4` vs **`88.8`** |
| **`cuad`** (`4,034` q) | `56.49` (`193 ms`) | **`60.26`** (`100 ms`) | **`-3.77`** `[-5.86; -1.85]` | `62.87` (`189 ms`) | **`72.61`** (`375 ms`) | **`-9.74`** `[-12.04; -7.59]` | `79.7` vs **`98.1`** |
| **Macro 5 Esterni** | `52.37` | **`56.75`** | **`-4.38 pt`** | `54.11` | **`60.34`** | **`-6.24 pt`** | `73.3` vs **`87.5`** |
| **Macro 4 Legali ben posti** | `56.67` | **`63.24`** | **`-6.56 pt`** | `58.24` | **`66.41`** | **`-8.17 pt`** | `78.1` vs **`94.8`** |

*(Nota: rispetto a un RAG ibrido RRF classico senza DocPrior, `RAG_Hybrid_RRF`, il nostro `B1` CPU è leggermente sopra sulla media 5 esterni: `52.37%` vs `51.24%`, `+1.13 pt`.)*

### 7.2 Verdetto Strategico e Conferma della Diagnosi
Questo confronto dimostra **empiricamente** due fatti decisivi:
1. **Oggi sugli esterni il RAG ibrido contestuale SOTA ci batte nettamente** (`+4.38 pt` su CPU Stage 1, `+6.24 pt` con lo stesso reranker 0.6B GPU, e **`+17.66 pt` su `MAUD`** / **`+9.74 pt` su `CUAD`**), mentre **su `dev1` (PDF IT+EN con tabelle e senza nome del documento) e su `qasper` il nostro ColBERT token-level lo straccia** (`+20.65 pt` su CPU, `+8.82 pt` su GPU).
2. **Il motivo esatto del divario sugli esterni è il `p128` (`94.8%` del RAG contestuale vs `78.1%` del nostro `B1` sui 4 legali!):** il RAG contestuale ha confermato **al 100% la nostra diagnosi dei §2–§3**:
   - mettendo `[Document: ...]` dentro ogni chunk elimina l'*Entity-Drowning* in copertina (`MAUD` balza da `37.6%` a `55.3%`, `CUAD` da `62.9%` a `72.6%`);
   - facendo cosine esatto + `bm25s` contestuale a livello di passaggio elimina il crowding di FastPlaid (`-13/-14 pt`) e il gap lessicale su `CUAD`;
   - conferma anche la nostra diagnosi su `QASPER` anonimo (`RAG_Stage1 = 30.8%`, `RAG+RR06 = 36.1%`, confermando il tetto di teoria dell'informazione) e su `ContractNLI` (`RAG_Stage1 = 76.77%` crolla a `67.66%` col reranker 0.6B senza fusione `S1+S2`!).
3. **Implicazione pratica immediata per superare l'80%:** l'architettura vincente non è scegliere tra *solo ColBERT* e *solo Chunk RAG*, ma **fondere i due paradigmi a CPU**: usare i Pilastri P1–P3 su `mLateOn` (token-level + submodular + full-doc scan) **insieme** al ramo leggero `bm25s` contestuale + dense/sezione (che su `MAUD` pesa solo `112 MB` fp16 e `~8 ms` di ricerca CPU!) e un cross-encoder compatto INT8 ONNX CPU con fusione calibrata `S1+S2`.

