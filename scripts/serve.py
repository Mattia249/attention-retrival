"""Launch the FastAPI document-processing & retrieval server.

Examples:
    python scripts/serve.py --kb ./kb --port 8000
    python scripts/serve.py --kb ./kb --host 0.0.0.0 --port 8000 --preload-reranker
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kb", type=Path, default=Path("kb"), help="Knowledge-base directory (default: ./kb)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--colbert-dir", type=Path, default=None, help="Built ColBERT checkpoint dir")
    p.add_argument("--reranker-dir", type=Path, default=None, help="Built Reranker checkpoint dir")
    p.add_argument(
        "--encode-device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for document encoding & index builds (default: auto)",
    )
    p.add_argument("--n-threads", type=int, default=8, help="CPU threads for ONNX/AVX2 (default: 8)")
    p.add_argument(
        "--preload-reranker",
        action="store_true",
        help="Preload optional Stage-2 reranker at startup instead of lazy-loading on first request",
    )
    p.add_argument(
        "--preload-reranker-device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Device when --preload-reranker is set (default: cpu)",
    )
    p.add_argument(
        "--pdf-parser",
        default="auto",
        choices=["auto", "liteparse", "pymupdf"],
        help="PDF parser backend (default: auto -> LiteParse with PyMuPDF fallback)",
    )
    p.add_argument(
        "--pdf-ocr",
        action="store_true",
        help="Enable LiteParse OCR for scanned PDFs",
    )
    args = p.parse_args(argv)

    os.environ["AR_KB_DIR"] = str(args.kb.resolve())
    os.environ["AR_ENCODE_DEVICE"] = str(args.encode_device)
    os.environ["AR_N_THREADS"] = str(args.n_threads)
    os.environ["AR_PRELOAD_RERANKER"] = "1" if args.preload_reranker else "0"
    os.environ["AR_PRELOAD_RERANKER_DEVICE"] = str(args.preload_reranker_device)
    os.environ["AR_PDF_PARSER"] = str(args.pdf_parser)
    os.environ["AR_PDF_OCR"] = "1" if args.pdf_ocr else "0"
    if args.colbert_dir is not None:
        os.environ["AR_COLBERT_DIR"] = str(args.colbert_dir.resolve())
    if args.reranker_dir is not None:
        os.environ["AR_RERANKER_DIR"] = str(args.reranker_dir.resolve())

    import uvicorn

    from ar.engine import DocumentRetrievalEngine
    from ar.server import create_app

    engine = DocumentRetrievalEngine(
        kb_dir=args.kb,
        colbert_dir=args.colbert_dir,
        reranker_dir=args.reranker_dir,
        encode_device=args.encode_device,
        n_threads=args.n_threads,
        preload_reranker=args.preload_reranker,
        preload_reranker_device=args.preload_reranker_device,
        pdf_parser=args.pdf_parser,
        pdf_ocr=args.pdf_ocr,
    )
    app = create_app(engine, manage_lifecycle=True)
    print(f"\nAttention-Retrieval API starting at http://{args.host}:{args.port}")
    print(f"Swagger UI : http://{args.host}:{args.port}/docs")
    print(f"Health     : http://{args.host}:{args.port}/health\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
