# Roadmap: fasi, sprint e gate

Sono 7 fasi e 18 sprint, intesi come unità di lavoro ordinate e non come intervalli di tempo. **G1 e G3 sono punti di stop o prosecuzione**: se uno dei due fallisce, le fasi successive si ripianificano. Per questo M4–M6 sono descritte con meno dettaglio di M0–M3.

## Ambito attuale: GPU prima, CPU dopo

*Decisione del 2026-11-26.*

- **Adesso**: si cerca il miglior risultato possibile **su GPU** (RTX 3090): recall, qualità del training, fusione con BM25, routing per documento. I budget di latenza di [05 §2](05-numeri-di-riferimento.md#2-latenza-singolo-hop-budget-p95) e il protocollo di [04](04-protocollo-di-valutazione.md#latenza) valgono per la GPU.
- **Dopo**: l'inferenza su **CPU** è uno step ulteriore e non blocca nessun gate. Si riprende dopo il miglior risultato su GPU o dopo G4 (decide l'utente).
- **Cosa comporterà la CPU** (misure esplorative in `runs/2026-11-26-latenza-query/REPORT.md`, non numeri dei gate): backbone in fp32 (il bf16 è ~7× più lento su CPU), selezione dei picchi vettorizzata (il loop attuale pesa ~40% della head), chiavi int8 e routing per documento, che su CPU conta molto più che su GPU. Ordine di grandezza misurato: una query costa ~0,35 s con i top-5 documenti medi e ~4,7 s senza routing sul corpus dev da 5,4M token.
- La fonte di verità per le decisioni resta il piano condiviso: questa scelta va riportata anche lì.

## Sequenza degli sprint

| Sprint | Fase | Obiettivo dello sprint | Esce con |
| --- | --- | --- | --- |
| S1 | M0 | Ambiente, verifiche tecniche V1–V13, estrazione PDF e layout | Backbone troncato a L che gira; report delle verifiche |
| S2 | M0 | Set di valutazione: schema, annotazione, split per documento, metriche | `real.jsonl` (prima metà), `ar.eval.metrics` testato |
| S3 | M0 | Baseline, set completo, margini e decisioni aperte | Tabella delle baseline; decisioni chiuse |
| S4 | M1 | Strumenti del teacher: attenzione delle righe di query, ICR, selezione delle QRHead | Elenco delle QRHead; test numerico verde |
| S5 | M1 | Tetto in-context contro late chunking; gap della query da sola; scelta preliminare di L | **G1** |
| S6 | M2 | Ingestion end-to-end e formato dell'indice | Indice provvisorio da 1M token |
| S7 | M2 | Stadio 1 di riferimento, candidati, BM25, fusione | Recall dei candidati a 1M token |
| S8 | M2 | Stadio 2 zero-shot, span, variante stadio 1.5 | **G2** |
| S9 | M3 | Dati: sintetici, filtro, pubblici, etichette del teacher | Etichette per ~100K esempi |
| S10 | M3 | IndexerHead, loss, ciclo di training, primo modello | Primo indexer addestrato e valutato |
| S11 | M3 | Ablation, negativi difficili, curva di scaling | **G3** |
| S12 | M4 | Kernel fuso, quantizzazione, indice da 10M e 50M token | Latenze misurate a 10M e 50M |
| S13 | M4 | Ablation di compressione, p95 end-to-end | **G4** |
| S14 | M5 | Selezione e render delle pagine, token visivi nell'indice | Indice con token visivi |
| S15 | M5 | Training T3, valutazione su figure e tabelle | **G5** |
| S16 | M6 | Multi-hop: ricodifica, cache, beam, training T4 | Multi-hop end-to-end |
| S17 | M6 | Stadio 2 addestrato stile BlockRank | Confronto zero-shot contro addestrato |
| S18 | M6 | Ingestion incrementale, API, consolidamento | **G6**; release interna |

## Dipendenze

```text
S1 ──> S2 ──> S3 ──────────────┐
 │             (baseline)       v
 └──> S4 ──> S5 ─────────────> G1 ──> S6 ──> S7 ──> S8 ──> G2 ──> S9 ──> S10 ──> S11 ──> G3
      (teacher)                                                                           │
                                         ┌────────────────────────────────────────────────┤
                                         v                                                v
                                S12 ──> S13 ──> G4 ──> S16 ──> S17 ──> S18 ──> G6     S14 ──> S15 ──> G5
                                (scala)                (multi-hop)                    (multimodale)
```

- **Percorso critico**: S1 → S2 → S3 → S5 (G1) → S6 → S7 → S8 (G2) → S9 → S10 → S11 (G3) → S12 → S13 (G4) → S16 → S17 → S18 (G6).
- S4 dipende solo da S1 e può iniziare in parallelo alla fine di S2 se il set di valutazione procede bene.
- M5 (S14–S15) dipende da G3 e dal formato dell'indice, non da M4. Con una sola persona la si esegue dopo M6 o tra S13 e S16; con due persone, in parallelo a M4.
- Il set di valutazione (S2–S3) è il collo di bottiglia umano: 280 domande annotate a mano. Se rallenta, lo sprint S3 si allunga invece di partire con M1 senza set.

## Gate

La formulazione è quella del doc; le soglie numeriche sono in [05-numeri-di-riferimento.md §4](05-numeri-di-riferimento.md#4-requisiti-e-soglie-dei-gate). Si valutano con il protocollo di [04-protocollo-di-valutazione.md](04-protocollo-di-valutazione.md).

| Gate | Fine di | Metrica e soglia | Se fallisce |
| --- | --- | --- | --- |
| G1 | M1 | QRRetriever in-context ≥ RAG a chunk e late chunking a 2K token, sulla localizzazione dentro il documento giusto. In M0 si misurano già le norme degli hidden state ai layer 8–16 | In-context sotto le baseline: Qwen3.5-2B o rivedere l'approccio. Late chunking entro il margine dal tetto in-context: ridimensionare il progetto |
| G2 | M2 | Ingestion ≤ 120 s per 150 pagine; query ≤ 50 ms a 1M token; stadio 2 zero-shot misurato. Stadio 1.5: al massimo 1 punto perso rispetto alle 128 finestre dirette | Render più selettivo, meno teste query. Stadio 1.5 sotto soglia: si resta sulle 128 finestre |
| G3 | M3 | Recall a 2K token ≥ RAG a chunk e late chunking, e ≥ 80% dell'in-context; curva del recall piatta da 1M a 10M token | LoRA sui layer 1..L (T5). Late chunking alla pari: adottarlo |
| G4 | M4 | Stadio 1 ≤ 200 ms a 10M e ≤ 400 ms a 50M; end-to-end ≤ 600 ms a 10M e ≤ 800 ms a 50M; compressione ≤ 2 punti persi | Stadio 1.5, meno teste, indice int4, filtro a centroidi |
| G5 | M5 | Recall a budget fisso su figure e tabelle ≥ soglia di M0, sul set reale e sul dev set sintetico | Più dati T3, render a risoluzione più alta |
| G6 | M6 | Recall di tutti gli hop ≥ baseline iterativa; ≤ 1 s a 10M e ≤ 1,5 s a 50M | Beam 1, al massimo 2 hop, filtro a centroidi |

### Cosa succede se un gate fallisce

- **G1 fallisce perché l'in-context è sotto le baseline**: uno sprint extra (S5b) per provare Qwen3.5-2B con gli stessi strumenti. Se anche il 2B è sotto, il progetto si ferma o cambia approccio.
- **G1 mostra il late chunking entro il margine dal tetto**: il progetto si ridimensiona. Si tiene il late chunking come sistema principale e si valuta la granularità per token solo per tabelle e multi-hop.
- **G3 fallisce per la qualità**: S11b con LoRA sui layer 1..L (T5), poi si rivaluta G3. Se fallisce ancora, decisione esplicita prima di M4.
- **G3 fallisce sulla curva di scaling**: più peso a T2, negativi difficili, bias per documento; non si passa a M4 finché la curva non è piatta.
- **G2, G4, G5, G6**: falliscono di solito per latenza o copertura; le mitigazioni della tabella si applicano nello sprint successivo senza fermare il percorso.

## Rituali dello sprint

- **Pianificazione (inizio sprint)**: si scelgono i task dal file della fase; ogni task ha un criterio di accettazione.
- **Revisione (fine sprint)**: per ogni task, il criterio è soddisfatto o no, con il link al record in `runs/`. I numeri nuovi si confrontano con [05-numeri-di-riferimento.md](05-numeri-di-riferimento.md); una differenza grande si annota nel doc.
- **Riesame del rischio**: si rilegge la tabella dei rischi del piano e si aggiornano i segnali osservati.
- **Gate**: un documento breve in `runs/gates/G<n>.md` con le metriche, gli intervalli bootstrap, la decisione e chi l'ha presa.

## Definizione di fatto (vale per ogni task)

1. Il codice è nel repository, con test che passano (`pytest -q`).
2. Il criterio di accettazione del task è soddisfatto e documentato in un record di `runs/` (per i task misurabili).
3. Le interfacce rispettano [01-architettura-e-repository.md](01-architettura-e-repository.md); se sono cambiate, quel file è aggiornato nello stesso commit.
4. Budget, soglie dei gate e parametri di default stanno solo in [05-numeri-di-riferimento.md](05-numeri-di-riferimento.md). Le tolleranze di accettazione di un singolo task (per esempio un errore relativo ammesso) stanno nel task, marcate "provvisorio".
