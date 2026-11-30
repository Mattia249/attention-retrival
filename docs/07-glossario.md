# Glossario delle sigle e dei termini del progetto

Aggiornato il 2026-11-26. Le sigle introdotte nelle prove (sezioni 6 e successive di [06](06-prove-e-risultati.md)) sono in fondo.

## Metodi e componenti
- **RAG:** metodo classico a chunk (pezzi da 512 token con 64 di sovrapposizione).
- **RRF (Reciprocal Rank Fusion):** fonde classifiche; ogni candidato riceve la somma di 1/(60 + posizione) delle liste in cui compare. Nel nostro sistema fonde finestre della head e blocchi BM25.
- **BM25:** punteggio lessicale basato sulle parole in comune con la domanda.
- **Backbone:** Qwen3.5-0.8B congelato, troncato al layer 12 (**L=12**). **Head (IndexerHead):** modulo addestrato (2,25M parametri) che dà un punteggio a ogni token.
- **Prior di documento:** BM25 della domanda contro i documenti interi, normalizzato in probabilità; peso **λ = 0,5**; **k = 60** è la costante dell'RRF.
- **NMS (non-maximum suppression):** dopo un picco si escludono i token vicini. **Finestra:** 96 token attorno a un picco. **Budget (1K…12K):** token totali restituiti.
- **Baseline:** RAG denso (Qwen3-Embedding-0.6B), reranker (Qwen3-Reranker-0.6B sui primi 50 candidati), RAG ibrido (denso + BM25 con RRF, poi reranker), late chunking (jina-v3).
- **Finestre 32K / 131K:** lunghezza dei blocchi con cui il backbone elabora il documento (32K con 4K di sovrapposizione è la produzione).

## Misure
- **Recall@2K:** quota di domande con almeno il 50% dei token dello span oro coperto entro 2.048 token restituiti. **Copertura media:** media della frazione di token oro coperti. **100% dei token:** quota di domande con tutto lo span coperto.
- **Span oro / rango_oro / near-miss / hub / lift:** risposta di riferimento; primo candidato che la sfiora; restituito entro 400 caratteri ma con copertura <50%; token che entra nei primi 50 per molte domande di altri documenti; quota nei top diviso quota nel corpus.
- **Routing:** scegliere il documento giusto. **Oracolo:** prova diagnostica con il documento giusto forzato (usa l'oro: non è un risultato).
- **IC 95%, bootstrap a cluster, blocchi A/B:** intervallo di confidenza ricalcolato ricampionando i documenti; validazione dividendo i documenti in due metà.

## Dati
- **Dev p2r1** (1.115 domande), **Luna-dev** (926), **train40** (691): i primi due sono sui 51 documenti di sviluppo; `train40` è un sottoinsieme esatto (691/691 domande identiche) del training `p3` su 40 documenti train (rettifica 2026-11-29). **Strata:** strumento locale (usa la GPU) con cui si sono generate le domande p1 e p2. **Luna:** modello GPT con cui si sono generate le 19.656 domande di training (p3) e Luna-dev.
- **LegalBench-RAG** e le sue sorgenti **CUAD, MAUD, ContractNLI, PrivacyQA:** benchmark esterno (contratti SEC, fusioni, NDA, politiche sulla privacy).

## Sigle del progetto (roadmap)
- **M0–M6** fasi, **S1–S18** sprint, **G1–G6** gate (punti di stop o prosecuzione), **T1–T5** ricette di training (T3 figure e tabelle, T4 multi-hop, T5 LoRA sui layer 1..L).
- **G3** (fase M3): recall a 2K ≥ RAG a chunk e late chunking, e ≥ 80% dell'in-context; curva piatta da 1M a 10M token.

## Sigle introdotte nelle prove
- **NMS48** (nel codice `--g1`): raggio di soppressione 48 al posto di 96, 300 finestre head invece di 150.
- **R1, R2, R2b:** correzioni di routing provate (prior sul BM25; routing dalla head) e scartate sul dev.
- **E1–E4:** esperimenti di riaddestramento proposti (routing; semantica con distillazione; domande Luna meno lessicali; layer più profondi).
- **V0–V7, X1–X5, S1–S3:** varianti dell'analisi offline sul dump (fusione, espansione delle finestre, spostamento della finestra).
- **Dump:** salvataggio una tantum delle 400 candidate per domanda per analizzare senza GPU.
