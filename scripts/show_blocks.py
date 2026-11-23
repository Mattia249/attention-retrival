#!/usr/bin/env python
"""Render di una pagina con i riquadri dei blocchi (controllo visivo di M0-S1-T3).

docs/01 §``ar.ingest``: ``scripts/show_blocks.py`` renderizza una pagina con i
riquadri dei blocchi, per il controllo visivo.

Uso::

    python scripts/show_blocks.py data/raw/wikipedia/it/Sole.pdf --page 0
    python scripts/show_blocks.py data/raw/wikipedia/en/Solar_System.pdf --all
    python scripts/show_blocks.py <pdf> --page 3 --testo   # incolla anche il testo del blocco

Scrive ``runs/<data>-show-blocks/<slug>-p<n>.png``.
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
from ar.ingest.extract import PyMuPdfLayout, extract_pdf  # noqa: E402

# colore per tipo di blocco (RGB 0-1)
COLORI = {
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
    p.add_argument("--page", type=int, default=0, help="pagina (0-based)")
    p.add_argument("--all", action="store_true", help="tutte le pagine")
    p.add_argument("--testo", action="store_true", help="scrive il testo di ogni riquadro")
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--out", default=None, help="cartella di output (default: record del run)")
    a = p.parse_args(argv)

    import pymupdf

    pdf = Path(a.pdf)
    if not pdf.is_file():
        print(f"PDF non trovato: {pdf}", file=sys.stderr)
        return 2

    out_dir = Path(a.out) if a.out else new_run.create_run("show-blocks", runs_dir=a.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    layout = PyMuPdfLayout()
    doc = extract_pdf(pdf, layout)
    by_page: dict[int, list] = {}
    for b in doc.blocks:
        by_page.setdefault(b.page, []).append(b)

    f = pymupdf.open(pdf)
    pagine = range(f.page_count) if a.all else [a.page]
    scritti: list[Path] = []
    for n in pagine:
        if n < 0 or n >= f.page_count:
            continue
        page = f[n]
        for b in by_page.get(n, []):
            colore = pymupdf.sRGB(*(int(c * 255) for c in COLORI.get(b.type, (0.5, 0.5, 0.5))))
            page.draw_rect(pymupdf.Rect(b.bbox), color=colore, width=1.2)
            etichetta = f"#{b.block_id} {b.type}"
            if a.testo and b.type not in ("figure", "table"):
                etichetta += " | " + doc.text[b.char_start : b.char_end][:60].replace("\n", " ")
            page.insert_text((b.bbox[0], max(8, b.bbox[1] - 2)), etichetta, fontsize=7, color=colore)
        png = out_dir / f"{pdf.stem}-p{n:03d}.png"
        page.get_pixmap(dpi=a.dpi).save(str(png))
        scritti.append(png)
        print(f"{png} ({len(by_page.get(n, []))} blocchi)")
    f.close()
    print(f"cartella: {out_dir}")
    return 0 if scritti else 1


if __name__ == "__main__":
    raise SystemExit(main())
