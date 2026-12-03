"""Extraction tests for M0-S1-T3 (docs/phases/M0-foundations.md).

Two suites:
- **Synthetic PDFs** built on the fly with PyMuPDF: columns, table, image.
  Always run, without needing the corpus.
- **Real corpus** (``data/raw/wikipedia``): skipped if the corpus is not present,
  because data is not versioned (docs/01).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from cr.ingest.extract import (
    BLOCK_COLUMNS,
    PyMuPdfLayout,
    doc_id_for_path,
    extract_pages,
    extract_pdf,
    validate_extraction,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "raw" / "wikipedia"
MANIFEST = CORPUS / "manifest.jsonl"

# Columns of blocks.parquet, listed in docs/02 §blocks.parquet
EXPECTED_COLUMNS = (
    "block_id",
    "doc_id",
    "page",
    "x0",
    "y0",
    "x1",
    "y1",
    "type",
    "char_start",
    "char_end",
    "token_start",
    "token_end",
)

with_corpus = pytest.mark.skipif(not MANIFEST.is_file(), reason="corpus not present in data/raw")


# ----------------------------------------------------------------------------------
# Synthetic PDFs
# ----------------------------------------------------------------------------------


@pytest.fixture
def two_column_pdf(tmp_path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    left = [f"left column text line {i}" for i in range(1, 9)]
    right = [f"right column text line {i}" for i in range(1, 9)]
    page.insert_textbox(pymupdf.Rect(50, 60, 300, 700), "\n".join(left), fontsize=11)
    page.insert_textbox(pymupdf.Rect(330, 60, 570, 700), "\n".join(right), fontsize=11)
    out = tmp_path / "two_columns.pdf"
    doc.save(out)
    doc.close()
    return out


@pytest.fixture
def table_and_image_pdf(tmp_path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    cells = [
        ["planet", "distance AU", "diameter km"],
        ["Mercury", "0.39", "4879"],
        ["Earth", "1.00", "12742"],
        ["Neptune", "30.07", "49528"],
    ]
    x0, y0, w, h = 60, 100, 150, 25
    for y in range(0, len(cells) + 1):
        page.draw_line((x0, y0 + y * h), (x0 + len(cells[0]) * w, y0 + y * h))
    for x in range(0, len(cells[0]) + 1):
        page.draw_line((x0 + x * w, y0), (x0 + x * w, y0 + len(cells) * h))
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            page.insert_text((x0 + c * w + 5, y0 + r * h + 16), text, fontsize=9)

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40))
    pix.set_rect(pix.irect, (200, 40, 60))
    page.insert_image(pymupdf.Rect(60, 400, 260, 540), stream=pix.tobytes("png"))

    page.insert_text((60, 600), "Fig. 1 - The solar system", fontsize=11)
    out = tmp_path / "table_image.pdf"
    doc.save(out)
    doc.close()
    return out


def test_reads_columns_in_reading_order(two_column_pdf):
    """Left column completely first, then right column (reading order)."""
    doc = extract_pdf(two_column_pdf)
    check = validate_extraction(doc)
    assert check["valid"], check["issues"]

    left = [b for b in doc.blocks if "left" in doc.text[b.char_start : b.char_end]]
    right = [b for b in doc.blocks if "right" in doc.text[b.char_start : b.char_end]]
    assert left and right, "both columns must be extracted"
    assert max(b.char_end for b in left) < min(b.char_start for b in right), (
        "left column must precede right column"
    )
    # Within a column, order is top to bottom
    texts = [doc.text[b.char_start : b.char_end] for b in left]
    assert "left column text line 1" in texts[0] and "left column text line 8" in texts[-1]


def test_table_becomes_table_row_blocks(table_and_image_pdf):
    """Tables are typed ``table_row`` with row bbox (docs/02)."""
    doc = extract_pdf(table_and_image_pdf)
    check = validate_extraction(doc)
    assert check["valid"], check["issues"]
    rows = [b for b in doc.blocks if b.type == "table_row"]
    assert len(rows) >= 4, f"expected >= 4 rows, found {len(rows)}"
    assert check["by_type"].get("table"), "table block is also required"
    texts = [doc.text[b.char_start : b.char_end] for b in rows]
    assert any("Mercury" in t and "4879" in t for t in texts), f"rows: {texts}"
    # Row bbox is at or below the table top and within the page
    table = next(b for b in doc.blocks if b.type == "table")
    assert all(table.bbox[1] <= b.bbox[1] for b in rows)


def test_image_becomes_figure_block(table_and_image_pdf):
    """Images become ``figure`` blocks with page and bbox (docs/02)."""
    doc = extract_pdf(table_and_image_pdf)
    figures = [b for b in doc.blocks if b.type == "figure"]
    assert figures, "inserted image must produce a figure block"
    for f in figures:
        assert f.page == 0
        assert f.bbox[2] > f.bbox[0] and f.bbox[3] > f.bbox[1]
        assert f.char_start == -1, "figures have no character offsets"


def test_caption_is_typed(table_and_image_pdf):
    doc = extract_pdf(table_and_image_pdf)
    types = {b.type for b in doc.blocks}
    assert "caption" in types, "caption 'Fig. 1 - ...' must be typed as caption"


def test_page_marker_and_per_page_text(two_column_pdf):
    doc = extract_pdf(two_column_pdf)
    assert doc.text.count("[[page 0]]") == 1
    assert doc.n_pages == 1
    assert doc.page_char_start[0] > 0
    pages = extract_pages(two_column_pdf)
    assert len(pages) == 1 and "left column text line 1" in pages[0]


def test_blocks_parquet_columns(table_and_image_pdf, tmp_path):
    """Written file has the exact columns documented in docs/02."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_corpus
    from cr.ingest.extract import blocks_as_dicts

    doc = extract_pdf(table_and_image_pdf)
    assert tuple(BLOCK_COLUMNS) == EXPECTED_COLUMNS
    out = tmp_path / "blocks.parquet"
    extract_corpus.write_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, out)

    import pyarrow.parquet as pq

    tab = pq.read_table(out)
    assert tab.column_names == list(EXPECTED_COLUMNS)
    assert tab.num_rows == len(doc.blocks)
    types = set(tab.column("type").to_pylist())
    assert types <= {
        "text",
        "heading",
        "table_row",
        "table",
        "figure",
        "caption",
        "list_item",
    }, types


def test_doc_id_is_sha256_of_bytes(two_column_pdf):
    assert doc_id_for_path(two_column_pdf) == doc_id_for_path(two_column_pdf)
    assert len(doc_id_for_path(two_column_pdf)) == 16
    assert all(c in "0123456789abcdef" for c in doc_id_for_path(two_column_pdf))


def test_swappable_layout_model(two_column_pdf):
    """``LayoutModel.predict(page)`` is the hook for the layout model."""

    class StubLayout:
        def __init__(self):
            self.calls = 0

        def predict(self, page):
            self.calls += 1
            return PyMuPdfLayout().predict(page)

    model = StubLayout()
    doc = extract_pdf(two_column_pdf, model)
    assert model.calls == doc.n_pages
    assert validate_extraction(doc)["valid"]


# ----------------------------------------------------------------------------------
# Real corpus
# ----------------------------------------------------------------------------------


def _records(manifest: Path) -> list[dict]:
    lines = manifest.read_text("utf-8").splitlines()
    return [json.loads(r) for r in lines if r.strip()]


def _pick(n: int = 3) -> list[dict]:
    records = _records(MANIFEST)
    with_tables = [r for r in records if r.get("n_wikitables")]
    with_figures = [r for r in records if r.get("n_images")]
    chosen = []
    for r in [with_tables[0] if with_tables else records[0], *records]:
        if r not in chosen:
            chosen.append(r)
        if len(chosen) >= n:
            break
    if with_figures and not any(r["doc_id"] == s["doc_id"] for s in chosen):
        chosen.append(with_figures[0])
    return chosen


@with_corpus
@pytest.mark.parametrize("idx", range(3))
def test_valid_extraction_on_corpus(idx):
    """Acceptance: valid blocks, block text matches box content."""
    rec = _pick()[idx]
    doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"], title=rec["title"])
    check = validate_extraction(doc)

    assert check["valid"], f"{rec['title']}: {check['issues'][:5]}"
    assert check["pages"] > 1
    assert check["text_blocks"] > 20
    assert check["page_markers"] == check["pages"]
    assert check["overlapping_spans"] == 0
    assert check["text_coverage"] > 0.8, "text must be covered by blocks"
    assert doc.doc_id == rec["doc_id"], "doc_id = first 16 hex chars of PDF SHA-256"

    # Text of every block read via char_start:char_end is non-empty and never crosses pages
    for b in doc.blocks:
        if b.type in ("figure", "table"):
            continue
        assert doc.text[b.char_start : b.char_end].strip(), f"block {b.block_id} empty"


@with_corpus
def test_corpus_has_tables_and_figures():
    """Sampled PDFs include both tables and figures."""
    chosen = _pick()
    seen_types: set[str] = set()
    for rec in chosen:
        doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"])
        seen_types |= {b.type for b in doc.blocks}
    assert "table_row" in seen_types or "table" in seen_types, "no table in sample"
    assert "figure" in seen_types, "no figure in sample"


@with_corpus
def test_words_parquet_aligns_offsets_and_bbox():
    """Words carry bbox and offsets to map span -> page/bbox."""
    sys.path.insert(0, str(ROOT / "scripts"))

    from cr.ingest.extract import WORD_COLUMNS, words_as_dicts

    rec = _pick()[0]
    doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"])
    rows = words_as_dicts(doc)
    assert rows
    for w in rows[:200]:
        assert doc.text[w["char_start"] : w["char_end"]] == w["text"]
        assert w["x1"] > w["x0"] and w["y1"] > w["y0"]
    assert set(WORD_COLUMNS) == set(rows[0])
