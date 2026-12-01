"""Index PDF, Markdown, HTML, and plain-text documents into a persistent Attention-Retrieval KB.

Examples:
    python scripts/index_docs.py --input ./my_pdfs --kb ./kb
    python scripts/index_docs.py --input contract.pdf report.md --kb ./kb --device cuda
    python scripts/index_docs.py --input ./docs --kb ./kb --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.engine import DocumentRetrievalEngine  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--input",
        "-i",
        type=Path,
        nargs="+",
        required=True,
        help="One or more files or directories to index (.pdf, .txt, .md, .html, .csv, .json, ...)",
    )
    p.add_argument("--kb", type=Path, default=Path("kb"), help="Knowledge-base directory (default: ./kb)")
    p.add_argument(
        "--colbert-dir",
        type=Path,
        default=None,
        help="Path to built ColBERT checkpoint (default: models/built/colbert)",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for document encoding & FastPlaid index build (default: auto)",
    )
    p.add_argument("--n-threads", type=int, default=8, help="CPU threads (default: 8)")
    p.add_argument(
        "--pdf-parser",
        default="auto",
        choices=["auto", "liteparse", "pymupdf"],
        help="PDF parser backend (default: auto -> LiteParse with PyMuPDF fallback)",
    )
    p.add_argument(
        "--pdf-ocr",
        action="store_true",
        help="Enable LiteParse OCR for scanned PDFs (requires local OCR backend)",
    )
    p.add_argument("--no-recursive", action="store_true", help="Do not recurse into subdirectories")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    args = p.parse_args(argv)

    with DocumentRetrievalEngine(
        kb_dir=args.kb,
        colbert_dir=args.colbert_dir,
        encode_device=args.device,
        n_threads=args.n_threads,
        pdf_parser=args.pdf_parser,
        pdf_ocr=args.pdf_ocr,
    ) as eng:
        indexed_docs = []
        errors = []
        skipped = 0

        for path in args.input:
            if path.is_dir():
                res = eng.ingest_directory(path, recursive=not args.no_recursive, rebuild=False)
                indexed_docs.extend(res["indexed"])
                errors.extend(res["errors"])
                skipped += int(res["skipped_unchanged"])
            elif path.is_file():
                try:
                    rec = eng.ingest_file(path, rebuild=False)
                    indexed_docs.append(rec.to_dict())
                except Exception as exc:
                    errors.append({"file": str(path), "error": str(exc)})
            else:
                errors.append({"file": str(path), "error": "Path does not exist"})

        idx_stats = eng.rebuild_index()
        summary = {
            "kb_dir": str(eng.kb_dir),
            "newly_indexed": len(indexed_docs),
            "skipped_unchanged": skipped,
            "errors": errors,
            "index": idx_stats,
            "stats": eng.stats(),
        }

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Knowledge base : {summary['kb_dir']}")
        print(
            f"Documents      : {summary['stats']['n_docs']} total "
            f"({summary['newly_indexed']} indexed now, {summary['skipped_unchanged']} unchanged)"
        )
        print(
            f"Index          : {idx_stats.get('mode')} | "
            f"{summary['stats']['n_tokens']:,} tokens | "
            f"{summary['stats']['index_disk_mb']} MB | "
            f"rebuild {idx_stats.get('elapsed_seconds', 0.0)} s"
        )
        if errors:
            print(f"Warnings/Errors ({len(errors)}):")
            for err in errors:
                print(f"  - {err['file']}: {err['error']}")

    return 0 if not errors or indexed_docs else 1


if __name__ == "__main__":
    raise SystemExit(main())
