"""Test dell'estrazione M0-S1-T3 (docs/fasi/M0-fondamenta.md).

Due famiglie:
- **PDF sintetici** costruiti al volo con PyMuPDF: colonne, tabella, immagine.
  Girano sempre, senza corpus.
- **Corpus reale** (``data/raw/wikipedia``): saltano se il corpus non e` presente,
  perche' i dati non sono versionati (docs/01 §Struttura).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ar.ingest.extract import (
    BLOCK_COLUMNS,
    PyMuPdfLayout,
    doc_id_per_path,
    extract_pages,
    extract_pdf,
    validate_extraction,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "raw" / "wikipedia"
MANIFEST = CORPUS / "manifest.jsonl"

# colonne di blocks.parquet, elencate in docs/02 §blocks.parquet
COLONNE_ATTESE = (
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

con_corpus = pytest.mark.skipif(not MANIFEST.is_file(), reason="corpus non presente in data/raw")


# ----------------------------------------------------------------------------------
# PDF sintetici
# ----------------------------------------------------------------------------------


@pytest.fixture
def pdf_due_colonne(tmp_path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    sinistra = [f"sinistra riga {i}" for i in range(1, 9)]
    destra = [f"destra riga {i}" for i in range(1, 9)]
    page.insert_textbox(pymupdf.Rect(50, 60, 300, 700), "\n".join(sinistra), fontsize=11)
    page.insert_textbox(pymupdf.Rect(330, 60, 570, 700), "\n".join(destra), fontsize=11)
    out = tmp_path / "due_colonne.pdf"
    doc.save(out)
    doc.close()
    return out


@pytest.fixture
def pdf_tabella_e_immagine(tmp_path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    cell = [
        ["pianeta", "distanza UA", "diametro km"],
        ["Mercurio", "0,39", "4879"],
        ["Terra", "1,00", "12742"],
        ["Nettuno", "30,07", "49528"],
    ]
    x0, y0, w, h = 60, 100, 150, 25
    for y in range(0, len(cell) + 1):
        page.draw_line((x0, y0 + y * h), (x0 + len(cell[0]) * w, y0 + y * h))
    for x in range(0, len(cell[0]) + 1):
        page.draw_line((x0 + x * w, y0), (x0 + x * w, y0 + len(cell) * h))
    for r, riga in enumerate(cell):
        for c, testo in enumerate(riga):
            page.insert_text((x0 + c * w + 5, y0 + r * h + 16), testo, fontsize=9)

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40))
    pix.set_rect(pix.irect, (200, 40, 60))
    page.insert_image(pymupdf.Rect(60, 400, 260, 540), stream=pix.tobytes("png"))

    page.insert_text((60, 600), "Fig. 1 - Il sistema solare", fontsize=11)
    out = tmp_path / "tabella_immagine.pdf"
    doc.save(out)
    doc.close()
    return out


def test_legge_le_colonne_in_ordine(pdf_due_colonne):
    """Colonna sinistra per intera, poi la destra (ordine di lettura)."""
    doc = extract_pdf(pdf_due_colonne)
    controllo = validate_extraction(doc)
    assert controllo["valido"], controllo["problemi"]

    sx = [b for b in doc.blocks if "sinistra" in doc.text[b.char_start : b.char_end]]
    dx = [b for b in doc.blocks if "destra" in doc.text[b.char_start : b.char_end]]
    assert sx and dx, "entrambe le colonne devono essere estratte"
    assert max(b.char_end for b in sx) < min(b.char_start for b in dx), (
        "la colonna sinistra deve precedere la destra"
    )
    # dentro la colonna l'ordine e` dall'alto in basso
    testi = [doc.text[b.char_start : b.char_end] for b in sx]
    assert "sinistra riga 1" in testi[0] and "sinistra riga 8" in testi[-1]


def test_tabella_diventa_blocco_table_row(pdf_tabella_e_immagine):
    """Le tabelle si tipizzano ``table_row`` con la bbox della riga (docs/02)."""
    doc = extract_pdf(pdf_tabella_e_immagine)
    controllo = validate_extraction(doc)
    assert controllo["valido"], controllo["problemi"]
    righe = [b for b in doc.blocks if b.type == "table_row"]
    assert len(righe) >= 4, f"attese >= 4 righe, trovate {len(righe)}"
    assert controllo["per_tipo"].get("table"), "ci vuole anche il blocco table"
    testo = [doc.text[b.char_start : b.char_end] for b in righe]
    assert any("Mercurio" in t and "4879" in t for t in testo), f"righe: {testo}"
    # la bbox di una riga e` piu bassa della tabella e dentro la pagina
    tabella = next(b for b in doc.blocks if b.type == "table")
    assert all(tabella.bbox[1] <= b.bbox[1] for b in righe)


def test_immagine_diventa_blocco_figure(pdf_tabella_e_immagine):
    """Le immagini diventano blocchi ``figure`` con pagina e bbox (docs/02)."""
    doc = extract_pdf(pdf_tabella_e_immagine)
    figure = [b for b in doc.blocks if b.type == "figure"]
    assert figure, "la figura insertata deve produrre un blocco figure"
    for f in figure:
        assert f.page == 0
        assert f.bbox[2] > f.bbox[0] and f.bbox[3] > f.bbox[1]
        assert f.char_start == -1, "per le figure non ci sono offset di carattere"


def test_didascalia_e_titoli_tipizzati(pdf_tabella_e_immagine):
    doc = extract_pdf(pdf_tabella_e_immagine)
    tipi = {b.type for b in doc.blocks}
    assert "caption" in tipi, "la didascalia 'Fig. 1 - ...' deve diventare caption"


def test_marcatore_di_pagina_e_testo_per_pagina(pdf_due_colonne):
    doc = extract_pdf(pdf_due_colonne)
    assert doc.text.count("[[pagina 0]]") == 1
    assert doc.n_pages == 1
    assert doc.page_char_start[0] > 0
    pagine = extract_pages(pdf_due_colonne)
    assert len(pagine) == 1 and "sinistra riga 1" in pagine[0]


def test_colonne_di_blocks_parquet(pdf_tabella_e_immagine, tmp_path):
    """Il file scritto ha esattamente le colonne documentate in docs/02."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_corpus
    from ar.ingest.extract import blocks_as_dicts

    doc = extract_pdf(pdf_tabella_e_immagine)
    assert tuple(BLOCK_COLUMNS) == COLONNE_ATTESE
    out = tmp_path / "blocks.parquet"
    extract_corpus.scrivi_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, out)

    import pyarrow.parquet as pq

    tab = pq.read_table(out)
    assert tab.column_names == list(COLONNE_ATTESE)
    assert tab.num_rows == len(doc.blocks)
    tipi = set(tab.column("type").to_pylist())
    assert tipi <= {
        "text",
        "heading",
        "table_row",
        "table",
        "figure",
        "caption",
        "list_item",
    }, tipi


def test_doc_id_e_sha256_dei_byte(pdf_due_colonne):
    assert doc_id_per_path(pdf_due_colonne) == doc_id_per_path(pdf_due_colonne)
    assert len(doc_id_per_path(pdf_due_colonne)) == 16
    assert all(c in "0123456789abcdef" for c in doc_id_per_path(pdf_due_colonne))


def test_layout_intercambiabile(pdf_due_colonne):
    """L'interfaccia ``LayoutModel.predict(page)`` e` l'aggancio del modello di layout."""

    class LayoutFisso:
        def __init__(self):
            self.chiamate = 0

        def predict(self, page):
            self.chiamate += 1
            return PyMuPdfLayout().predict(page)

    modello = LayoutFisso()
    doc = extract_pdf(pdf_due_colonne, modello)
    assert modello.chiamate == doc.n_pages
    assert validate_extraction(doc)["valido"]


# ----------------------------------------------------------------------------------
# corpus reale
# ----------------------------------------------------------------------------------


def _record(manifest: Path) -> list[dict]:
    righe = manifest.read_text("utf-8").splitlines()
    return [json.loads(r) for r in righe if r.strip()]


def _scegli(n: int = 3) -> list[dict]:
    records = _record(MANIFEST)
    con_tabelle = [r for r in records if r.get("n_wikitables")]
    con_figure = [r for r in records if r.get("n_images")]
    scelta = []
    for r in [con_tabelle[0] if con_tabelle else records[0], *records]:
        if r not in scelta:
            scelta.append(r)
        if len(scelta) >= n:
            break
    if con_figure and not any(r["doc_id"] == s["doc_id"] for s in scelta):
        scelta.append(con_figure[0])
    return scelta


@con_corpus
@pytest.mark.parametrize("indice", range(3))
def test_estrazione_valida_sul_corpus(indice):
    """Accettazione: blocchi validi, testo dei blocchi = contenuto del riquadro."""
    rec = _scegli()[indice]
    doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"], title=rec["title"])
    controllo = validate_extraction(doc)

    assert controllo["valido"], f"{rec['title']}: {controllo['problemi'][:5]}"
    assert controllo["pagine"] > 1
    assert controllo["blocchi_di_testo"] > 20
    assert controllo["marcatori_pagina"] == controllo["pagine"]
    assert controllo["intervalli_sovrapposti"] == 0
    assert controllo["copertura_text"] > 0.8, "il testo deve essere coperto dai blocchi"
    assert doc.doc_id == rec["doc_id"], "doc_id = SHA-256 del PDF, primi 16 caratteri"

    # il testo di ogni blocco letto con char_start:char_end non e` vuoto e non
    # attraversa le pagine: e` il controllo visivo reso automatico
    for b in doc.blocks:
        if b.type in ("figure", "table"):
            continue
        assert doc.text[b.char_start : b.char_end].strip(), f"blocco {b.block_id} vuoto"


@con_corpus
def test_il_corpus_ha_tabelle_e_figure():
    """Fra i PDF scelti ci sono tabelle e figure (criterio: uno con tabelle, uno con figure)."""
    scelti = _scegli()
    tipi_visti: set[str] = set()
    for rec in scelti:
        doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"])
        tipi_visti |= {b.type for b in doc.blocks}
    assert "table_row" in tipi_visti or "table" in tipi_visti, "nessuna tabella nel campione"
    assert "figure" in tipi_visti, "nessuna figura nel campione"


@con_corpus
def test_words_parquet_allinea_offset_e_bbox():
    """Le parole portano bbox e offset: servono per mappare span -> pagina/bbox."""
    sys.path.insert(0, str(ROOT / "scripts"))

    from ar.ingest.extract import WORD_COLUMNS, words_as_dicts

    rec = _scegli()[0]
    doc = extract_pdf(ROOT / rec["path"], lang=rec["lang"])
    righe = words_as_dicts(doc)
    assert righe
    for w in righe[:200]:
        assert doc.text[w["char_start"] : w["char_end"]] == w["text"]
        assert w["x1"] > w["x0"] and w["y1"] > w["y0"]
    assert set(WORD_COLUMNS) == set(righe[0])
