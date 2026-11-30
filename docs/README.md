# Guida di implementazione: retrieval chunk-free sull'attenzione

Questa guida trasforma il piano in lavoro eseguibile: cosa costruire, in che ordine, con quali interfacce e come capire che un pezzo è finito. È divisa in 7 fasi (M0–M6) e 18 sprint.

- **Fonte di verità per le decisioni**: il doc condiviso, [Piano: retrieval chunk-free sull'attenzione di un modello piccolo](https://claude.ai/artifact/GVt3TTsxDrxHCD8CfftahR). Nella cartella c'è la sua esportazione alla revisione 47: `../Piano retrieval chunk-free sull'attenzione di un modello piccolo.md`.
- **Fonte di verità per i numeri** (budget, soglie dei gate, parametri di default): il piano e [05-numeri-di-riferimento.md](05-numeri-di-riferimento.md). I file delle fasi rimandano lì e non ripetono quei valori; quando il piano cambia, si aggiorna solo quel file. Fanno eccezione le tolleranze di accettazione dei singoli task, che stanno nel task e sono marcate "provvisorio".

## Come leggerla

| File | Contenuto | Quando serve |
| --- | --- | --- |
| [01-architettura-e-repository.md](01-architettura-e-repository.md) | Struttura del repository, moduli, firme delle funzioni, configurazione | Prima di scrivere codice; ogni volta che si crea un modulo |
| [02-formati-dati.md](02-formati-dati.md) | Indice su disco, manifest, set di valutazione, etichette del teacher, dati sintetici | Prima di M0 (set di valutazione) e di M2 (indice) |
| [03-roadmap-e-sprint.md](03-roadmap-e-sprint.md) | Sequenza degli sprint, dipendenze, percorso critico, gate | Pianificazione e revisione a fine sprint |
| [04-protocollo-di-valutazione.md](04-protocollo-di-valutazione.md) | Metriche, regole di budget, bootstrap appaiato, margini, corpus annidati | Ogni confronto tra sistemi e ogni gate |
| [05-numeri-di-riferimento.md](05-numeri-di-riferimento.md) | Parametri di default, budget di latenza, storage, soglie dei gate | Ogni volta che serve un numero |
| [06-prove-e-risultati.md](06-prove-e-risultati.md) | Registro delle prove (dati, training, diagnosi, prior, baseline, tempi) con perché e numeri misurati | Prima di decidere il prossimo esperimento; per citare un risultato |
| [07-glossario.md](07-glossario.md) | Glossario delle sigle e dei termini (RRF, NMS48, E1–E4, recall@2K, gate G1–G6…) | Quando una sigla non è chiara |
| [08-dataset-v2.md](08-dataset-v2.md) | Specifica del dataset v2: basi documentali, domande senza nome, multi-hop, regole sui benchmark | Prima di generare o usare domande |
| [fasi/M0-fondamenta.md](fasi/M0-fondamenta.md) | S1–S3: ambiente, verifiche tecniche, set di valutazione, baseline | — |
| [fasi/M1-fattibilita-zero-shot.md](fasi/M1-fattibilita-zero-shot.md) | S4–S5: teacher, QRHead, tetto in-context, gate G1 | — |
| [fasi/M2-prototipo-indice.md](fasi/M2-prototipo-indice.md) | S6–S8: ingestion, indice, stadi 1, 1.5 e 2, gate G2 | — |
| [fasi/M3-training-indexer.md](fasi/M3-training-indexer.md) | S9–S11: dati, training, ablation, gate G3 | — |
| [fasi/M4-scala-e-compressione.md](fasi/M4-scala-e-compressione.md) | S12–S13: kernel fuso, 10M e 50M token, compressione, gate G4 | — |
| [fasi/M5-tabelle-e-immagini.md](fasi/M5-tabelle-e-immagini.md) | S14–S15: token visivi, training T3, gate G5 | — |
| [fasi/M6-multihop-e-stadio2.md](fasi/M6-multihop-e-stadio2.md) | S16–S18: multi-hop, stadio 2 addestrato, API, gate G6 | — |

Ordine di lettura consigliato per chi inizia: questo file, 03, 01, 02, poi la fase corrente.

## Risorse

- Una RTX 3090 come macchina principale. Il target di inferenza attuale è la GPU: l'inferenza su CPU è uno step successivo ([03 §Ambito attuale](03-roadmap-e-sprint.md#ambito-attuale-gpu-prima-cpu-dopo)).
- RunPod (RTX 5090) solo per i training lunghi di M3, M5 e M6, se il budget cloud viene approvato (decisione aperta).

Gli sprint sono unità di lavoro ordinate, non intervalli di tempo. Con più persone, M5 può procedere in parallelo a M4 dopo G3 (vedi [03-roadmap-e-sprint.md](03-roadmap-e-sprint.md)).

## Convenzioni

- **Lingua**: documentazione e commenti in italiano; nomi di codice, file e configurazione in inglese.
- **Criteri di accettazione**: ogni task ha un criterio verificabile, cioè un comando che passa, un numero misurato o un file prodotto. Un task senza criterio non è pronto per lo sprint.
- **"Da verificare"**: segna i dettagli di librerie e modelli che non sono stati controllati sul codice reale (nomi di classi Hugging Face, attributi interni, limiti dei kernel). Ognuno ha un task di verifica in S1 ([M0](fasi/M0-fondamenta.md#verifiche-tecniche-v1v13)). Finché la verifica non è chiusa, il valore va trattato come ipotesi.
- **Provvisorio**: segna un valore di default scelto per poter procedere prima che una decisione aperta sia presa. Le decisioni aperte si chiudono entro la fine di M0 (task M0-S3-T6).
- **Esperimenti**: ogni run scrive un record in `runs/<data>-<nome>/` con config, hash del commit, versione dell'indice, metriche e latenze (formato in [02-formati-dati.md](02-formati-dati.md#registro-degli-esperimenti)). Un risultato senza record non conta per un gate.
- **Gate**: si superano solo con il protocollo di [04-protocollo-di-valutazione.md](04-protocollo-di-valutazione.md). G1 e G3 sono punti di stop o prosecuzione: se falliscono, le fasi successive si ripianificano.

## Glossario

| Termine | Significato |
| --- | --- |
| Backbone | Qwen3.5-0.8B congelato, usato fino al layer L |
| Layer L | Layer di attenzione piena da cui si prendono gli hidden state (8, 12 o 16) |
| Indexer | La retrieval head addestrabile: proiezioni di query, key e pesi |
| Key | Vettore da 128 dimensioni salvato per ogni token del corpus |
| Vettore di query | Uno dei H_I vettori prodotti da ogni token della domanda |
| Stadio 1 | Punteggio su tutti i token del corpus, produce le finestre candidate |
| Stadio 1.5 | Variante: MaxSim con key fp16 su 1.000 finestre, ne tiene 48 |
| Stadio 2 | Classifica finale con l'attenzione delle QRHead sui candidati |
| Finestra | ~96 token attorno a un picco dello stadio 1 |
| Blocco di layout | Paragrafo, riga di tabella, didascalia o figura, con pagina e bbox |
| QRHead | Teste di attenzione che puntano allo span di risposta; fanno da teacher |
| ICR | Calibrazione: attenzione della domanda meno quella di una query neutra |
| Recall a budget | Frazione dei token di riferimento coperti entro B token restituiti |
| Corpus annidati | 1M ⊂ 10M ⊂ 50M token, con gli stessi documenti di risposta a ogni scala |
