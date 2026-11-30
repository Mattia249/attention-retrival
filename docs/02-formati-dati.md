# Formati dei dati

Tutti i formati qui sono contratti tra fasi: il set di valutazione nasce in M0 e si usa fino a M6; l'indice nasce in M2 e cambia solo versione. Ogni formato ha un validatore in `tests/test_formats.py`.

## Indice su disco

```text
index/<index_version>/
├── manifest.json
├── scales.npy                 # [d_I] float32, scale int8 per canale (comuni a tutti gli shard)
├── docs.parquet               # tabella dei documenti
├── blocks.parquet             # tabella dei blocchi di layout
├── lexical/                   # indice BM25 sui blocchi
└── shards/
    ├── 000000/
    │   ├── keys_int8.bin      # [n, d_I] int8, row-major
    │   ├── keys_fp16.bin      # [n, d_I] float16 (stadio 1.5; opzionale)
    │   ├── token_ids.bin      # [n] uint32
    │   ├── token_block.bin    # [n] uint32, block_id globale (0xFFFFFFFF = nessun blocco)
    │   ├── flags.bin          # [n] uint8
    │   └── shard.json         # offset globale, n, hash SHA-256 di ogni file
    └── 000001/ ...
```

- **Shard**: al massimo 2^26 token (~67M) per shard, in pratica uno shard ogni ~10M token. Un documento non attraversa mai due shard.
- **Offset globali**: token globale = `shard.offset + posizione locale`. `docs.parquet` dà gli intervalli globali di ogni documento; da lì si ricavano `doc_bounds` per lo smoothing.
- **Hidden state (solo sviluppo)**: `hidden/<backbone>-L<L>/shards/<k>/hidden_bf16.bin` [n, 1024], stessi offset dell'indice. Permettono di riproiettare con un nuovo indexer senza rifare il forward.

### `flags.bin`

| Bit | Significato |
| --- | --- |
| 0 | Escluso dall'indice (key azzerata, punteggio forzato a 0) |
| 1 | Marcatore di pagina |
| 2 | Token visivo |
| 3 | Token del titolo o dell'indice in testa |
| 4 | Norma anomala (sopra il percentile configurato; esclusione solo se attiva in config) |
| 5 | Token di sovrapposizione tra finestre lunghe (duplicato: si tiene una sola copia nei risultati) |

### `docs.parquet`

| Colonna | Tipo | Note |
| --- | --- | --- |
| `doc_id` | string | Stabile: SHA-256 dei byte del PDF, primi 16 caratteri |
| `path` | string | Percorso originale |
| `title` | string | — |
| `lang` | string | `it`, `en`, ... |
| `n_pages` | int32 | — |
| `token_start`, `token_end` | int64 | Globali, semiaperti |
| `shard` | int32 | — |
| `split` | string | `train`, `dev`, `test` (vedi split per documento) |
| `ingested_at` | timestamp | — |
| `deleted` | bool | Cancellazione logica (tombstone) |

### `blocks.parquet`

Le colonne seguono il dataclass `Block` di [01-architettura-e-repository.md](01-architettura-e-repository.md#tipi-condivisi-artypespy): `block_id`, `doc_id`, `page`, `x0`, `y0`, `x1`, `y1`, `type`, `char_start`, `char_end`, `token_start`, `token_end`. I token visivi di una pagina hanno un blocco di tipo `figure` o `table` con la bbox della regione.

### `manifest.json`

```json
{
  "index_version": "2027-03-14-a",
  "created_at": "2027-03-14T10:22:00Z",
  "backbone": {"repo": "Qwen/Qwen3.5-0.8B", "revision": "<commit hash HF>", "layer": 12, "dtype": "bfloat16"},
  "indexer": {"kind": "trained", "checkpoint": "ckpt/indexer-0042.pt", "sha256": "...",
              "n_heads": 16, "dim": 128, "key_norm": "rmsnorm", "activation": "relu"},
  "quant": {"scheme": "int8_per_channel", "scales": "scales.npy", "calibration_tokens": 2000000},
  "exclude": ["bos", "template", "page_marker", "empty_line"],
  "sequence": {"title_and_toc_first": true, "max_tokens_per_pass": 262144,
               "long_doc_window": 200000, "long_doc_overlap": 4096},
  "vision": {"enabled": false},
  "stats": {"n_docs": 512, "n_tokens": 10234112, "n_blocks": 381200},
  "shards": ["shards/000000"]
}
```

Regola: **qualunque cambio di backbone, L, indexer, quantizzazione o regole di esclusione crea una nuova `index_version`.** `IndexReader` rifiuta di combinare un indice e un indexer con hash diversi.

## Set di valutazione

File: `data/eval/real.jsonl` (set reale, 280 domande) e `data/eval/dev_synth.jsonl` (dev set sintetico). Una domanda per riga.

```json
{
  "qid": "pt-0042",
  "type": "puntuale",
  "question": "Qual è la soglia di rimborso prevista per le trasferte all'estero?",
  "lang": "it",
  "gold": [
    {"doc_id": "a3f9c2e1b4d5e6f7", "char_start": 18234, "char_end": 18391,
     "page": 41, "bbox": [72.0, 410.5, 523.0, 462.0], "hop": 1}
  ],
  "split": "test",
  "source": "manuale",
  "annotator": "matti",
  "created_at": "2026-12-02",
  "notes": ""
}
```

- `type`: `puntuale`, `multihop`, `tabella`, `figura`.
- `gold`: uno o più span. Nel multi-hop, `hop` dà l'ordine; ogni span deve essere coperto almeno al 50%. Per le figure, `char_start`/`char_end` possono mancare: contano `page` e `bbox`.
- Gli span sono in **caratteri del testo estratto**, non in token: così il set sopravvive ai cambi di tokenizer e di estrazione. Se l'estrazione cambia, `scripts/eval_remap.py` riallinea gli span confrontando il testo e segnala quelli che non trova.
- Per le tabelle, lo span è la cella o la riga e la bbox è quella della riga.

## Etichette del teacher

File: `data/teacher/<run>/part-*.parquet`, una riga per esempio.

| Colonna | Tipo | Note |
| --- | --- | --- |
| `example_id` | string | — |
| `doc_id` | string | — |
| `question` | string | — |
| `context_tokens` | int32 | Lunghezza del contesto usato (8K, 32K, ≥ 128K) |
| `doc_token_start` | int64 | Offset del contesto nel documento |
| `heads` | list<struct<layer, head>> | QRHead usate |
| `topk_idx` | list<int32>[512] | Posizioni nel contesto |
| `topk_p` | list<float16>[512] | Probabilità calibrate e rinormalizzate |
| `residual_mass` | float32 | 1 − Σ topk_p, distribuita in modo uniforme sul resto nella KL |
| `calibrated_mass` | float32 | Massa dopo ICR rispetto a quella grezza |
| `mixed` | bool | `true` se si è applicata la miscela 90/10 con il grezzo |
| `kept` | bool | `false` se l'esempio è stato scartato (target vuoto o filtro) |
| `answer_spans` | list<struct<start, end>> | In token del contesto, per InfoNCE |

## Dati sintetici

File: `data/synth/<run>.jsonl`.

```json
{
  "qid": "sy-000123",
  "doc_id": "a3f9c2e1b4d5e6f7",
  "type": "puntuale",
  "question": "...",
  "answer_char_spans": [[18234, 18391]],
  "hop2": null,
  "generator": {"model": "Qwen 27B locale", "prompt_version": "p3", "temperature": 0.7},
  "teacher_filter": {"passed": true, "mass_on_span": 0.41},
  "split": "train"
}
```

Per le domande a due hop, `hop2` contiene `{"question_part": "...", "answer_char_spans": [[...]], "doc_id": "..."}`.

### Campi aggiunti dal generatore con Strata (prompt `p2`)

Il generatore locale scrive anche: `answer_text` (la citazione letterale, cercata alla lettera nel testo estratto), `header_text` (per `tabella`: le righe di intestazione, `null` per `puntuale`; i loro caratteri precedono lo span), `lingua` (`it`/`en`), `finestra` (offset in caratteri della finestra di ~3K token da cui è nata) e `pagine` (prima e ultima pagina della finestra, da 0).

### Dev set congelato `dev-p2r1.v1` (2026-11-25)

File: `data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl` con `dev-p2r1.v1.manifest.json` (SHA-256, conteggi). **1.115 domande** (848 `puntuale`, 267 `tabella`; 488 italiano, 627 inglese) su 51 documenti `dev`. Non si modifica: una correzione produce `v2`.

Provenienza: le 1.501 domande di `dev-p2` sono passate da un workflow di riparazione con agenti GPT (triage, riscrittura, verifica, giudizio in cieco; moduli `ar.data.riparazione*`, script `scripts/revisione_gpt*.py`) e da un secondo passo di Sol in cieco con una griglia (intestazione, ambito, autonomia). Si scarta una domanda se Sol giudica l'intestazione `no`/`parziale` o la risposta non `si` (181 scarti nel secondo passo, 203 in Fase 2; i 10 controlli negativi sono tutti respinti). Il testo estratto e il file originale non sono toccati. Campi in più rispetto a `p2`:

- `riparazione`: `{versione, tipi, domanda_originale, header_originale, span_header_originale, giudice}`. `tipi` è vuoto se la domanda è invariata (919 su 1.115); altrimenti elenca le riparazioni fatte (riscrittura della domanda, nuova intestazione) e conserva l'originale. `giudice` ha `corretta`, `autonoma`, `scelta` (originale o riparata) e il motivo.
- `secondo_passo`: `{gravita, difetti, nota}` dal secondo giudizio di Sol. `gravita` di Sol è **severa sull'autonomia** (marca `grave` quando la domanda da sola non nomina il titolo completo o l'ambito): non si usa per filtrare, si tiene come segnale di difficoltà per le analisi (circa 600 domande tenute portano `grave`).

Qualità misurata (limiti): audit cieco di sottoagenti Claude (non indipendenti da chi ha scritto i prompt, campioni piccoli). Prima del secondo passo: 8 domande gravi su 134 (6,0%, IC 95% 3,1–11,3%). Dopo il filtro, su 100 domande tenute: 1 grave (1,0%, IC 0,2–5,4%), cioè **circa 11 su 1.115** (intervallo largo). Non c'è verità di terreno umana: il controllo manuale resta aperto.

## Split per documento

- `data/splits/documents.csv`: `doc_id,split`, con 80/10/10 tra `train`, `dev` e `test`, stratificato per tipo di documento e lingua.
- Il set reale usa solo documenti `test` (e `dev` per la taratura delle soglie). Le domande sintetiche di training nascono solo da documenti `train`.
- Test automatico: l'intersezione degli insiemi di `doc_id` tra training e valutazione deve essere vuota.

## Corpus annidati

`data/corpora/{1M,10M,50M}.txt`: liste di `doc_id`. Ogni lista contiene la precedente; i documenti con risposta del set di valutazione sono in tutte; si aggiungono solo distrattori dello stesso tipo di documento (stessa distribuzione di tipo e lingua). Script: `ar.data.corpora.build_nested()`.

## Registro degli esperimenti

Ogni run scrive `runs/<YYYY-MM-DD>-<nome>/`:

```text
config.yaml          # config risolta
meta.json            # commit git, index_version, hash dell'indexer, seed, GPU, durata
per_question.jsonl   # qid, sistema, recall@1K/2K/4K, copertura, latenze per stadio
summary.json         # medie, p50/p95, intervalli bootstrap rispetto alle baseline
```

`per_question.jsonl` è necessario: il bootstrap appaiato lavora domanda per domanda.
