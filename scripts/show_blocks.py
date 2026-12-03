#!/usr/bin/env python
"""Render PDF pages with block bounding boxes overlaid (visual check for M0-S1-T3).

docs/01 §``cr.ingest``: ``scripts/show_blocks.py`` renders a page with block bounding
boxes for visual inspection.

Usage::

    python scripts/show_blocks.py data/raw/wikipedia/it/Sole.pdf --page 0
    python scripts/show_blocks.py data/raw/wikipedia/en/Solar_System.pdf --all
    python scripts/show_blocks.py <pdf> --page 3 --text   # also draw block text snippet

Writes ``runs/<date>-show-blocks/<slug>-p<n>.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import new_run  # noqa: E402
from cr.ingest.extract import PyMuPdfLayout, extract_pdf  # noqa: E402

# Color per block type (RGB 0-1)
COLORS = {
    "text": (0.1, 0.4, 0.9),
    "heading": (0.9, 0.1, 0.1),
    "caption": (0.9, 0.6, 0.0),
    "list_item": (0.1, 0.7, 0.3),
    "table": (0.6, 0.0, 0.6),
    "table_row": (0.85, 0.45, 0.0),
    "figure": (0.0, 0.6, 0.6),
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("pdf")
    p.add_argument("--page", type=int, default=0, help="page index (0-based)")
    p.add_argument("--all", action="store_true", help="render all pages")
    p.add_argument("--text", action="store_true", help="draw text snippet inside each box")
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--out", default=None, help="output directory (default: run record)")
    a = p.parse_args(argv)

    import pymupdf

    pdf = Path(a.pdf)
    if not pdf.is_file():
        print(f"PDF not found: {pdf}", file=sys.stderr)
        return 2

    out_dir = Path(a.out) if a.out else new_run.create_run("show-blocks", runs_dir=a.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = PyMuPdfLayout()
    doc = extract_pdf(pdf, layout)
    by_page: dict[int, list] = {}
    for b in doc.blocks:
        by_page.setdefault(b.page, []).append(b)

    pdf_doc = pymupdf.open(pdf)
    pages = range(pdf_doc.page_count) if a.all else [a.page]
    written: list[Path] = []
    for n in pages:
        if n < 0 or n >= pdf_doc.page_count:
            continue
        page = pdf_doc[n]
        for b in by_page.get(n, []):
            color = pymupdf.sRGB(*(int(c * 255) for c in COLORS.get(b.type, (0.5, 0.5, 0.5))))
            page.draw_rect(pymupdf.Rect(b.bbox), color=color, width=1.2)
            label = f"#{b.block_id} {b.type}"
            if a.text and b.type not in ("figure", "table"):
                label += " | " + doc.text[b.char_start : b.char_end][:60].replace("\n", " ")
            page.insert_text((b.bbox[0], max(8, b.bbox[1] - 2)), label, fontsize=7, color=color)
        png = out_dir / f"{pdf.stem}-p{n:03d}.png"
        page.get_pixmap(dpi=a.dpi).save(str(png))
        written.append(png)
        print(f"{png} ({len(by_page.get(n, []))} blocks)")
    pdf_doc.close()
    print(f"output dir: {out_dir}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
