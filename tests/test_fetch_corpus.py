"""Offline corpus PDF validation: text layer, scans, language detection, difficulty signals."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

fitz = pytest.importorskip("fitz")

import fetch_corpus  # noqa: E402

TEXT_IT = (
    "Il bilancio consolidato del gruppo evidenzia che i ricavi sono aumentati rispetto "
    "all'esercizio precedente, grazie alla crescita dei volumi e alla redditivita` delle "
    "attivita` nel settore dei servizi. Non sono state rilevate perdite durevoli di valore "
    "e il patrimonio netto della societa` e` stato incrementato nel corso dell'anno. "
) * 4
TEXT_EN = (
    "The consolidated income statement shows that revenues have increased compared with the "
    "previous year, driven by higher volumes and by the profitability of the services business. "
    "No impairment was recognised and the equity of the group has grown over the period. "
) * 4


def _make_pdf(path: Path, pages: int, text: str | None, graphics: bool = False) -> Path:
    doc = fitz.open()
    for _i in range(pages):
        p = doc.new_page()
        if text:
            p.insert_textbox(fitz.Rect(40, 40, 550, 780), text, fontsize=9)
        if graphics:
            for k in range(60):  # many vector strokes: a "chart"
                p.draw_line((60 + k * 6, 700), (60 + k * 6, 700 - (k % 9) * 12))
        if not text:  # "scan": no text, image only
            pm = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 80, 80), False)
            pm.set_rect(pm.irect, (200,))
            p.insert_image(fitz.Rect(40, 40, 500, 700), pixmap=pm)
    doc.save(path)
    doc.close()
    return path


def test_pdf_with_text_and_graphics_passes_and_is_measured(tmp_path):
    m = fetch_corpus.inspect_pdf(_make_pdf(tmp_path / "a.pdf", 12, TEXT_IT, graphics=True))
    assert m["pagine"] == 12 and m["caratteri_pagina"] >= 150
    assert m["lingua_rilevata"] == "it"
    assert m["f_grafica"] is True  # many drawings per page
    assert m["f_senza_indice"] is True  # no bookmarks
    assert m["n_segnali"] >= 2


def test_english_language_detection(tmp_path):
    assert (
        fetch_corpus.inspect_pdf(_make_pdf(tmp_path / "b.pdf", 8, TEXT_EN))["lingua_rilevata"]
        == "en"
    )


def test_scan_without_text_layer_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no text layer"):
        fetch_corpus.inspect_pdf(_make_pdf(tmp_path / "c.pdf", 10, None))


def test_too_short_document_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="too short"):
        fetch_corpus.inspect_pdf(_make_pdf(tmp_path / "d.pdf", 2, TEXT_IT))


def test_corrupt_file_is_rejected(tmp_path):
    p = tmp_path / "e.pdf"
    p.write_bytes(b"%PDF-1.4\nnot really a pdf")
    with pytest.raises(ValueError):
        fetch_corpus.inspect_pdf(p)


def test_detect_language_short_and_unknown_text():
    assert fetch_corpus.detect_language("ciao") == "?"
