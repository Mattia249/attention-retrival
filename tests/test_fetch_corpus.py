"""Validazione dei PDF del corpus (senza rete): testo, scansioni, lingua, segnali di difficolta`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

fitz = pytest.importorskip("fitz")

import fetch_corpus  # noqa: E402

TESTO_IT = (
    "Il bilancio consolidato del gruppo evidenzia che i ricavi sono aumentati rispetto "
    "all'esercizio precedente, grazie alla crescita dei volumi e alla redditivita` delle "
    "attivita` nel settore dei servizi. Non sono state rilevate perdite durevoli di valore "
    "e il patrimonio netto della societa` e` stato incrementato nel corso dell'anno. "
) * 4
TESTO_EN = (
    "The consolidated income statement shows that revenues have increased compared with the "
    "previous year, driven by higher volumes and by the profitability of the services business. "
    "No impairment was recognised and the equity of the group has grown over the period. "
) * 4


def _pdf(percorso: Path, pagine: int, testo: str | None, grafica: bool = False) -> Path:
    doc = fitz.open()
    for _i in range(pagine):
        p = doc.new_page()
        if testo:
            p.insert_textbox(fitz.Rect(40, 40, 550, 780), testo, fontsize=9)
        if grafica:
            for k in range(60):  # molti tratti vettoriali: un "grafico"
                p.draw_line((60 + k * 6, 700), (60 + k * 6, 700 - (k % 9) * 12))
        if not testo:  # "scansione": nessun testo, solo un'immagine
            pm = fitz.Pixmap(fitz.csGRAY, fitz.IRect(0, 0, 80, 80), False)
            pm.set_rect(pm.irect, (200,))
            p.insert_image(fitz.Rect(40, 40, 500, 700), pixmap=pm)
    doc.save(percorso)
    doc.close()
    return percorso


def test_pdf_con_testo_e_grafica_passa_e_viene_misurato(tmp_path):
    m = fetch_corpus.valuta_pdf(_pdf(tmp_path / "a.pdf", 12, TESTO_IT, grafica=True))
    assert m["pagine"] == 12 and m["caratteri_pagina"] >= 150
    assert m["lingua_rilevata"] == "it"
    assert m["f_grafica"] is True  # molti disegni per pagina
    assert m["f_senza_indice"] is True  # nessun segnalibro
    assert m["n_segnali"] >= 2


def test_lingua_inglese(tmp_path):
    assert fetch_corpus.valuta_pdf(_pdf(tmp_path / "b.pdf", 8, TESTO_EN))["lingua_rilevata"] == "en"


def test_scansione_senza_strato_di_testo_si_scarta(tmp_path):
    with pytest.raises(ValueError, match="senza strato di testo"):
        fetch_corpus.valuta_pdf(_pdf(tmp_path / "c.pdf", 10, None))


def test_documento_troppo_corto_si_scarta(tmp_path):
    with pytest.raises(ValueError, match="troppo corto"):
        fetch_corpus.valuta_pdf(_pdf(tmp_path / "d.pdf", 2, TESTO_IT))


def test_file_corrotto_si_scarta(tmp_path):
    p = tmp_path / "e.pdf"
    p.write_bytes(b"%PDF-1.4\nnon un pdf davvero")
    with pytest.raises(ValueError):
        fetch_corpus.valuta_pdf(p)


def test_rileva_lingua_testo_breve_e_ignoto():
    assert fetch_corpus.rileva_lingua("ciao") == "?"
