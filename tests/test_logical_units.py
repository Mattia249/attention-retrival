"""Unit and end-to-end tests for LiteParse PDF parsing and complete logical-unit retrieval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ar.engine import (
    DEFAULT_COLBERT_DIR,
    DocumentRetrievalEngine,
    extract_document_from_bytes,
)
from ar.logical_units import (
    is_liteparse_available,
    pack_complete_logical_units,
    parse_logical_units_from_text,
    strip_page_markers_clean,
)
from ar.server import create_app
from ar.train import eval_rapida as E

HAS_BUILT_COLBERT = (DEFAULT_COLBERT_DIR / "model_int8.onnx").is_file() and (
    DEFAULT_COLBERT_DIR / "model.safetensors"
).is_file()


def _make_word_offsets(text: str) -> np.ndarray:
    """Create simple whitespace-word token offsets for fast unit testing without loading a model."""
    import re

    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    return np.asarray(spans, dtype=np.int32).reshape(-1, 2)


def _make_corpus_for_texts(docs: dict[str, str]) -> E.CorpusDev:
    doc_ids = list(docs.keys())
    offsets = [_make_word_offsets(docs[did]) for did in doc_ids]
    limiti = [0]
    for off in offsets:
        limiti.append(limiti[-1] + len(off))
    return E.CorpusDev(
        hidden_dir=Path("."),
        doc_ids=doc_ids,
        limiti=np.asarray(limiti, dtype=np.int64),
        offsets=offsets,
        esclusi=np.zeros(limiti[-1], dtype=bool),
        testi=docs,
    )


def _draw_table_on_page(page, rows: list[list[str]], *, top_y: float = 200.0) -> float:
    """Draw a clean bordered grid table on a PyMuPDF page and return bottom y coordinate."""
    n_cols = len(rows[0])
    left_x = 60.0
    col_w = 480.0 / n_cols
    row_h = 22.0
    xs = [left_x + i * col_w for i in range(n_cols + 1)]
    ys = [top_y + i * row_h for i in range(len(rows) + 1)]
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            page.insert_text((xs[c_i] + 5, ys[r_i] + 15), val, fontsize=9.5)
    return ys[-1]


def _make_pdf_with_table_bytes() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((60, 55), "Rapporto Industriale 2024", fontsize=18)
    p1.insert_textbox(
        pymupdf.Rect(60, 80, 540, 145),
        "Questo documento presenta l'andamento operativo delle divisioni industriali del Gruppo "
        "Meridiana nell'esercizio 2024, includendo investimenti e margini operativi.",
        fontsize=11,
    )
    p1.insert_text((60, 160), "Sintesi Operativa:", fontsize=13)
    p1.insert_textbox(
        pymupdf.Rect(60, 172, 540, 235),
        "- Espansione della capacita produttiva del 14%\n"
        "- Riduzione dei consumi energetici del 9%\n"
        "- Completamento dell'impianto solare di Brindisi",
        fontsize=10.5,
    )
    p1.insert_text((60, 255), "Dettaglio Risultati per Progetto", fontsize=14)
    table_rows = [
        ["Progetto", "Ricavi (M)", "EBITDA (M)", "Margine"],
        ["Progetto Alfa", "210.0", "38.0", "18.1%"],
        ["Progetto Beta", "175.5", "31.2", "17.8%"],
        ["Progetto Gamma", "190.0", "34.5", "18.2%"],
        ["Progetto Delta", "132.0", "22.1", "16.7%"],
        ["Progetto Epsilon", "164.0", "28.9", "17.6%"],
        ["Progetto Zeta", "118.5", "20.4", "17.2%"],
        ["Progetto Helios", "148.7", "29.4", "19.8%"],
        ["Totale Consolidato", "1138.7", "204.5", "18.0%"],
    ]
    bottom_y = _draw_table_on_page(p1, table_rows, top_y=270.0)
    p1.insert_textbox(
        pymupdf.Rect(60, bottom_y + 18, 540, bottom_y + 90),
        "La generazione di cassa netta ha permesso di ridurre il debito finanziario lordo "
        "di 95 milioni di euro entro il 31 dicembre 2024.",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


def _make_cross_page_table_pdf_bytes(*, repeat_header: bool = False) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((60, 60), "Tabella Multipagina", fontsize=16)
    rows_p1 = [
        ["Codice", "Regione", "Valore"],
        ["A1", "Lombardia", "120"],
        ["A2", "Veneto", "95"],
        ["A3", "Emilia", "88"],
    ]
    _draw_table_on_page(p1, rows_p1, top_y=90.0)

    p2 = doc.new_page()
    rows_p2 = [
        ["B1", "Lazio", "110"],
        ["B2", "Campania", "74"],
        ["Totale", "Italia", "487"],
    ]
    if repeat_header:
        rows_p2 = [["Codice", "Regione", "Valore"]] + rows_p2
    _draw_table_on_page(p2, rows_p2, top_y=60.0)
    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------------------
# Fast unit tests: LiteParse, HTML/CSV/MD parsing, logical-unit expansion
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_liteparse_available(), reason="liteparse not installed")
def test_liteparse_pdf_extracts_complete_table_list_and_headings() -> None:
    pdf_bytes = _make_pdf_with_table_bytes()
    ext = extract_document_from_bytes(pdf_bytes, "rapporto_2024.pdf", pdf_parser="liteparse")

    assert ext.parser_used == "liteparse"
    assert ext.n_pages == 1
    assert any(u.kind == "table" for u in ext.units), f"No table unit found: {ext.units}"
    assert any(u.kind == "list" for u in ext.units), f"No list unit found: {ext.units}"
    assert any(u.kind == "heading" for u in ext.units)

    tbl = next(u for u in ext.units if u.kind == "table")
    tbl_text = ext.text[tbl.char_start : tbl.char_end]
    assert "Progetto" in tbl_text
    assert "Progetto Alfa" in tbl_text
    assert "Progetto Helios" in tbl_text
    assert "Totale Consolidato" in tbl_text
    assert tbl.header_end is not None and tbl.header_end > tbl.char_start
    assert len(tbl.sub_spans) >= 7


@pytest.mark.skipif(not is_liteparse_available(), reason="liteparse not installed")
@pytest.mark.parametrize("repeat_header", [False, True])
def test_liteparse_merges_cross_page_continuation_table(repeat_header: bool) -> None:
    pdf_bytes = _make_cross_page_table_pdf_bytes(repeat_header=repeat_header)
    ext = extract_document_from_bytes(pdf_bytes, "multipagina.pdf", pdf_parser="liteparse")

    tables = [u for u in ext.units if u.kind == "table"]
    assert len(tables) == 1, f"Expected 1 merged cross-page table, got {len(tables)}"
    tbl = tables[0]
    assert tbl.page_start == 1
    assert tbl.page_end == 2
    stitched = strip_page_markers_clean(ext.text[tbl.char_start : tbl.char_end])
    assert "Lombardia" in stitched
    assert "Campania" in stitched
    assert "Totale" in stitched
    # Ensure separator line appears only once (no broken mid-table header duplication)
    sep_lines = [ln for ln in stitched.splitlines() if "---" in ln and "|" in ln]
    assert len(sep_lines) == 1, f"Unexpected mid-table separator lines:\n{stitched}"


def test_html_and_csv_preserve_table_logical_units() -> None:
    html_bytes = (
        b"<html><head><style>.x{display:none}</style></head><body>"
        b"<h1>Pricing</h1><p>Current plan tiers:</p>"
        b"<table><thead><tr><th>Tier</th><th>Price</th></tr></thead>"
        b"<tbody><tr><td>Starter</td><td>10 EUR</td></tr>"
        b"<tr><td>Enterprise</td><td>99 EUR</td></tr></tbody></table>"
        b"<ul><li>24/7 support</li><li>SLA 99.9%</li></ul>"
        b"<pre>curl https://api.example.com/v1</pre>"
        b"</body></html>"
    )
    ext_html = extract_document_from_bytes(html_bytes, "pricing.html")
    kinds = {u.kind for u in ext_html.units}
    assert {"heading", "paragraph", "table", "list", "code"} <= kinds
    tbl = next(u for u in ext_html.units if u.kind == "table")
    tbl_txt = ext_html.text[tbl.char_start : tbl.char_end]
    assert "Starter" in tbl_txt and "Enterprise" in tbl_txt and "Tier" in tbl_txt

    csv_bytes = b"Region,Sales,Growth\nNorth,120,5%\nSouth,95,8%\nEast,140,12%\n"
    ext_csv = extract_document_from_bytes(csv_bytes, "sales.csv")
    assert len(ext_csv.units) == 1
    assert ext_csv.units[0].kind == "table"
    assert "Region" in ext_csv.text and "East" in ext_csv.text


def test_pack_partial_table_hit_returns_entire_table_and_deduplicates() -> None:
    doc_text = (
        "# Financial Report\n\n"
        "Introductory paragraph explaining the scope of this fiscal analysis.\n\n"
        "| Quarter | Revenue | EBITDA | Notes |\n"
        "| --- | --- | --- | --- |\n"
        "| Q1 | 100 | 20 | Baseline |\n"
        "| Q2 | 115 | 24 | Expansion |\n"
        "| Q3 | 130 | 29 | Peak seasonal demand |\n"
        "| Q4 | 125 | 27 | Year end adjustment |\n"
        "| Total | 470 | 100 | Audited consolidated |\n\n"
        "Closing paragraph discussing liquidity and capital allocation for next year."
    )
    units = parse_logical_units_from_text(doc_text)
    corpus = _make_corpus_for_texts({"doc1": doc_text})
    off = corpus.offsets[0]

    # Locate ONLY row Q3 ("Peak seasonal demand") and row Q4 ("Year end adjustment")
    c_q3_s = doc_text.index("| Q3 |")
    c_q3_e = doc_text.index("Peak seasonal demand |") + len("Peak seasonal demand |")
    t_q3_a = int(np.searchsorted(off[:, 1], c_q3_s, side="right"))
    t_q3_b = int(np.searchsorted(off[:, 0], c_q3_e, side="left"))

    c_q4_s = doc_text.index("| Q4 |")
    c_q4_e = doc_text.index("Year end adjustment |") + len("Year end adjustment |")
    t_q4_a = int(np.searchsorted(off[:, 1], c_q4_s, side="right"))
    t_q4_b = int(np.searchsorted(off[:, 0], c_q4_e, side="left"))

    # Two overlapping Stage-1 hits inside the same table -> ENTIRE table returned ONCE!
    packed = pack_complete_logical_units(
        [(0, t_q3_a, t_q3_b), (0, t_q4_a, t_q4_b)],
        corpus,
        {"doc1": units},
        budget_tokens=512,
    )
    assert len(packed) == 1
    p0 = packed[0]
    assert p0.unit_types == ("table",)
    span_txt = doc_text[p0.char_start : p0.char_end]
    assert "| Quarter | Revenue | EBITDA | Notes |" in span_txt
    assert "| Q1 | 100 | 20 | Baseline |" in span_txt
    assert "| Q3 | 130 | 29 | Peak seasonal demand |" in span_txt
    assert "| Total | 470 | 100 | Audited consolidated |" in span_txt
    assert "Introductory paragraph" not in span_txt
    assert "Closing paragraph" not in span_txt


def test_pack_list_code_and_orphan_heading_rules() -> None:
    doc_text = (
        "## Security Controls\n\n"
        "- Control A: rotate keys every 90 days.\n"
        "- Control B: enforce hardware MFA on all admin roles.\n"
        "- Control C: encrypt backups with AES-256-GCM.\n"
        "- Control D: archive audit logs for 365 days.\n\n"
        "## Deployment Script\n\n"
        "```python\n"
        "def deploy(env: str) -> None:\n"
        "    validate_config(env)\n"
        "    apply_migrations(env)\n"
        "    restart_workers(env)\n"
        "```\n\n"
        "## Next Unrelated Section"
    )
    units = parse_logical_units_from_text(doc_text)
    corpus = _make_corpus_for_texts({"doc1": doc_text})
    off = corpus.offsets[0]

    # 1. Hit on ONLY list item C -> ENTIRE 4-item list returned
    c0 = doc_text.index("AES-256-GCM")
    c1 = c0 + len("AES-256-GCM")
    ta = int(np.searchsorted(off[:, 1], c0, side="right"))
    tb = int(np.searchsorted(off[:, 0], c1, side="left"))
    res_list = pack_complete_logical_units(
        [(0, ta, tb)], corpus, {"doc1": units}, budget_tokens=512
    )
    assert len(res_list) == 1
    assert res_list[0].unit_types == ("list",)
    txt_list = doc_text[res_list[0].char_start : res_list[0].char_end]
    assert "Control A:" in txt_list and "Control D:" in txt_list

    # 2. Hit on ONE line inside code block -> ENTIRE fenced code block returned
    cc0 = doc_text.index("apply_migrations")
    cc1 = cc0 + len("apply_migrations")
    cta = int(np.searchsorted(off[:, 1], cc0, side="right"))
    ctb = int(np.searchsorted(off[:, 0], cc1, side="left"))
    res_code = pack_complete_logical_units(
        [(0, cta, ctb)], corpus, {"doc1": units}, budget_tokens=512
    )
    assert len(res_code) == 1
    assert res_code[0].unit_types == ("code",)
    txt_code = doc_text[res_code[0].char_start : res_code[0].char_end]
    assert txt_code.startswith("```python") and txt_code.endswith("```")
    assert "def deploy" in txt_code and "restart_workers" in txt_code

    # 3. Bare heading hit -> expands forward to include its body unit (never bare heading)
    ch0 = doc_text.index("## Security Controls")
    ch1 = ch0 + len("## Security Controls")
    hta = int(np.searchsorted(off[:, 1], ch0, side="right"))
    htb = int(np.searchsorted(off[:, 0], ch1, side="left"))
    res_hdr = pack_complete_logical_units(
        [(0, hta, htb)], corpus, {"doc1": units}, budget_tokens=512
    )
    assert len(res_hdr) == 1
    txt_hdr = doc_text[res_hdr[0].char_start : res_hdr[0].char_end]
    assert "Security Controls" in txt_hdr and "Control D:" in txt_hdr


def test_pack_giant_table_exceeding_max_unit_tokens_keeps_header_and_complete_rows() -> None:
    rows = ["| ID | Metric | Value | Status |", "| --- | --- | --- | --- |"]
    for i in range(1, 51):
        rows.append(f"| ROW-{i:03d} | MetricName{i:03d} | {i * 10} | OK |")
    doc_text = "\n".join(rows)
    units = parse_logical_units_from_text(doc_text)
    corpus = _make_corpus_for_texts({"big": doc_text})
    off = corpus.offsets[0]

    # Hit row 30 with tight max_unit_tokens=90
    c0 = doc_text.index("ROW-030")
    c1 = c0 + len("ROW-030")
    ta = int(np.searchsorted(off[:, 1], c0, side="right"))
    tb = int(np.searchsorted(off[:, 0], c1, side="left"))

    packed = pack_complete_logical_units(
        [(0, ta, tb)],
        corpus,
        {"big": units},
        budget_tokens=90,
        max_unit_tokens=90,
    )
    assert len(packed) == 1
    p = packed[0]
    txt = p.override_text if p.override_text is not None else doc_text[p.char_start : p.char_end]
    lines = txt.splitlines()
    assert lines[0] == "| ID | Metric | Value | Status |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert "ROW-030" in txt
    # Every line must be a complete Markdown table row starting & ending with '|'
    assert all(ln.startswith("|") and ln.endswith("|") for ln in lines)


# ---------------------------------------------------------------------------
# End-to-end Engine + FastAPI test with real ColBERT + LiteParse PDF
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (HAS_BUILT_COLBERT and is_liteparse_available()),
    reason="Requires built ColBERT checkpoint and liteparse",
)
def test_e2e_pdf_table_returns_complete_table_via_engine_and_api(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb_tables"
    engine = DocumentRetrievalEngine(
        kb_dir=kb_dir,
        encode_device="cpu",
        n_threads=4,
        pdf_parser="liteparse",
    )
    app = create_app(engine, manage_lifecycle=True)
    pdf_bytes = _make_pdf_with_table_bytes()

    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["liteparse_available"] is True
        assert r_h.json()["pdf_parser"] == "liteparse"

        r_up = client.post(
            "/documents/upload",
            files=[("files", ("rapporto_2024.pdf", pdf_bytes, "application/pdf"))],
        )
        assert r_up.status_code == 200, r_up.text

        # Query targeting a single deep row ("Progetto Helios") -> must return ENTIRE table!
        r_q = client.post(
            "/query",
            json={
                "query": "Qual e' l'EBITDA e il margine del Progetto Helios?",
                "budget_tokens": 1024,
                "complete_units": True,
            },
        )
        assert r_q.status_code == 200, r_q.text
        body = r_q.json()
        assert body["passages"]

        tbl_hits = [p for p in body["passages"] if "table" in p["unit_types"]]
        assert tbl_hits, f"Expected a complete table passage, got: {body['passages']}"
        tbl_txt = tbl_hits[0]["text"]
        # Complete table invariant: header + first row + matched row + total row ALL present!
        assert "Progetto" in tbl_txt
        assert "Progetto Alfa" in tbl_txt
        assert "Progetto Helios" in tbl_txt
        assert "29.4" in tbl_txt
        assert "Totale Consolidato" in tbl_txt

        # Verify raw_spans opt-out mode still works cleanly
        r_raw = client.post(
            "/query",
            json={
                "query": "EBITDA Progetto Helios",
                "budget_tokens": 512,
                "complete_units": False,
            },
        )
        assert r_raw.status_code == 200
        assert r_raw.json()["passages"]
        assert r_raw.json()["passages"][0]["unit_types"] == []
