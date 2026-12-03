# Chunkless-Retrieval

**Chunk-free long-document retrieval** built on distilled multilingual ColBERT (`lightonai/mLateOn` + WiSE-FT LoRA), compact 2-bit FastPlaid + AVX2 Asymmetric Distance Computation (Stage 1, **100% CPU**), and an **opt-in** distilled multilingual cross-encoder reranker (`Horizon-Labs/multilingual-reranker-small` + LoRA, CPU ONNX INT8 or GPU fp16/bf16).

All runtime models and dependencies are **Apache 2.0 / MIT**.

---

## Benchmarks Summary (Zero-Shot External Suites)

Evaluated on 10 external benchmarks (0% overlap with training documents/queries) under a strict 2,048 unique-token budget (`Recall@2K`):

| Profile | Hardware at Query Time | Legal (4 suites) | Non-Legal (5 suites) | Macro-10 All | Typical p50 Latency |
|---|---|---:|---:|---:|---:|
| **Stage 1 — Phase A** (default) | **100% CPU** (8 threads) | 65.58% | 92.64% | 76.25% | ~62–220 ms |
| **Stage 1 + Stage 2 Reranker** (opt-in) | **100% CPU** (ONNX INT8) | **68.43%** | **93.41%** | **78.12%** | ~1.7–2.3 s (`top_k=48`) / ~0.9 s (`top_k=24`) |
| **Stage 1 + Stage 2 Reranker** (opt-in) | CPU Stage 1 + **GPU** Stage 2 | **68.43%** | **93.41%** | **78.12%** | **~130–290 ms** (~68 ms rerank) |
| Reference: SOTA Chunk RAG + Qwen3-0.6B Reranker | GPU | 63.30% | 89.67% | 75.01% | ~450–650 ms (GPU) |

Detailed technical reports live in [`docs/15-externals-80-percent-analysis.md`](docs/15-externals-80-percent-analysis.md), [`docs/16-nonlegal-vs-rag-benchmark.md`](docs/16-nonlegal-vs-rag-benchmark.md), and [`docs/17-phase-b-opt-in-reranker.md`](docs/17-phase-b-opt-in-reranker.md).

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# Install PyTorch (CUDA or CPU build from https://pytorch.org)
pip install -r requirements/torch-cu128.txt   # or CPU wheel: pip install torch

# Install package + ONNX export tools
pip install -e ".[export]"
```

### 2. Build the ready-to-use checkpoints from Git-tracked LoRA adapters

GitHub enforces a 100 MB per-file limit, while full merged `.safetensors` / ONNX INT8 checkpoints weigh 135 MB–1.2 GB. This repository therefore tracks the exact SHA-256-verified LoRA adapters in [`models/adapters/`](models/adapters/) (**53.6 MB total**: `colbert_mlateon_ep2.pt` 44.2 MB + `reranker_modernbert_ep2.pt` 9.4 MB).

Run **once** after cloning to merge the exact WiSE-FT checkpoints and export CPU ONNX INT8 models into `models/built/`:

```bash
# Build both Stage-1 ColBERT and optional Stage-2 Reranker (~2-4 min one-time)
python scripts/setup_models.py

# Or build Stage-1 ColBERT only (skip the optional reranker):
python scripts/setup_models.py --only colbert
```

### 3. Index your documents (CLI)

Supports `.pdf` (parsed via **LiteParse** — Apache 2.0 Rust+PDFium layout parser with tables, headings, lists, and per-page citations, with automatic PyMuPDF fallback), `.md`, `.txt`, `.html`, `.csv`, `.tsv`, `.json`, `.rst`:

```bash
python scripts/index_docs.py --input ./my_documents --kb ./kb
# Optional: force CPU indexing if no GPU is available, or choose PDF parser (auto|liteparse|pymupdf)
python scripts/index_docs.py --input contract.pdf bilancio.pdf --kb ./kb --device cpu --pdf-parser liteparse
```

Embeddings and structural logical units (tables, lists, code blocks, headings, paragraphs) are cached per document inside `kb/docs/<doc_id>/`, so re-running skips unchanged files and adding/deleting documents only encodes what changed.

### 4. Query your documents (CLI)

By default (`complete_units=True`), returned passages expand automatically to **complete logical units** (e.g., hitting any cell/row of a table returns the entire table with header and all rows, never sliced mid-table or mid-paragraph; pass `--raw-spans` or `complete_units=False` to disable):

```bash
# Fast 100% CPU Stage-1 search (default)
python scripts/query_docs.py --kb ./kb --query "What is the termination fee?"

# Enable the opt-in Stage-2 reranker on CPU (ONNX INT8)
python scripts/query_docs.py --kb ./kb --query "Qual è l'EBITDA consolidato 2024?" --rerank

# Enable the opt-in Stage-2 reranker on GPU (~68 ms)
python scripts/query_docs.py --kb ./kb --query "Penalty clause" --rerank --rerank-device cuda

# Interactive REPL
python scripts/query_docs.py --kb ./kb --interactive
```

### 5. Launch the FastAPI Server

```bash
python scripts/serve.py --kb ./kb --host 127.0.0.1 --port 8000
# Or directly with Uvicorn:
# CR_KB_DIR=./kb uvicorn cr.server:app --host 0.0.0.0 --port 8000
```

Interactive Swagger UI is available at **`http://127.0.0.1:8000/docs`**.

#### Main API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Knowledge base & model readiness status |
| `GET` | `/documents` | List all indexed documents |
| `GET` | `/documents/{doc_id}` | Metadata (and optional `?include_text=true`) |
| `POST` | `/documents/upload` | Multipart upload of one or more `.pdf`/`.md`/`.txt`/`.html` files |
| `POST` | `/documents/text` | Ingest raw text JSON (`{title, text, rebuild}`) |
| `POST` | `/documents/ingest-dir` | Batch-ingest a server-side folder |
| `DELETE` | `/documents/{doc_id}` | Remove a document and rebuild the serving index |
| `POST` | `/index/rebuild` | Manually rebuild the compact serving index |
| `POST` | `/models/unload-encoder` | Free PyTorch encoder VRAM/RAM while keeping CPU queries live |
| `POST` | `/query` | Query the KB (`use_reranker: false` by default; set `true` per request) |
| `POST` | `/query/batch` | Run up to 128 queries in one request |

#### Example `curl` calls

```bash
# Upload one or more PDFs / text files
curl -X POST "http://127.0.0.1:8000/documents/upload" \
  -F "files=@contract.pdf" \
  -F "files=@notes.md"

# Query (Stage-1 100% CPU, complete logical units enabled by default)
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the termination fee?", "budget_tokens": 2048, "use_reranker": false, "complete_units": true}'

# Query with opt-in Stage-2 reranker (CPU ONNX INT8 or GPU)
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the termination fee?", "use_reranker": true, "reranker_device": "cpu", "reranker_top_k": 48}'
```

### 6. Use Directly from Python

```python
from cr.engine import DocumentRetrievalEngine

with DocumentRetrievalEngine(kb_dir="kb") as engine:
    engine.ingest_file("contract.pdf")
    engine.ingest_text("Board approved a $12M dividend on March 14, 2025.", title="minutes.txt")

    # Fast 100% CPU Stage-1 search
    res = engine.query("What dividend did the board approve?", budget_tokens=2048)
    for hit in res.passages:
        print(hit.rank, hit.filename, f"p.{hit.page_start}", hit.text[:160])

    # Opt-in Stage-2 reranker on CPU (or reranker_device="cuda")
    res_rr = engine.query(
        "What is the termination fee?",
        use_reranker=True,
        reranker_device="cpu",
        reranker_top_k=48,
    )
```

---

## Development & Tests

```bash
pytest -q
ruff check src tests scripts
```
