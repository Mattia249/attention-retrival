"""End-to-end tests for DocumentRetrievalEngine, adapter integrity, and FastAPI server."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cr.engine import (
    DEFAULT_COLBERT_DIR,
    DEFAULT_RERANKER_DIR,
    DocumentExtractionError,
    DocumentRetrievalEngine,
    extract_document_from_bytes,
    extract_document_from_text,
)
from cr.server import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_BUILT_COLBERT = (DEFAULT_COLBERT_DIR / "model_int8.onnx").is_file() and (
    DEFAULT_COLBERT_DIR / "model.safetensors"
).is_file()
HAS_BUILT_RERANKER = (DEFAULT_RERANKER_DIR / "model_int8.onnx").is_file()


def _make_sample_pdf_bytes(pages: list[tuple[str, str]]) -> bytes:
    """Create a real multi-page PDF in memory with distinct heading and body font sizes."""
    import pymupdf

    doc = pymupdf.open()
    for title, body in pages:
        page = doc.new_page()
        page.insert_text((72, 72), title, fontsize=18)
        rect = pymupdf.Rect(72, 108, 520, 760)
        page.insert_textbox(rect, body, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


# ---------------------------------------------------------------------------
# Fast unit tests (no ML model weights required)
# ---------------------------------------------------------------------------


def test_adapters_manifest_and_checksums() -> None:
    manifest_p = REPO_ROOT / "models" / "adapters" / "manifest.json"
    assert manifest_p.is_file(), "models/adapters/manifest.json must be present"
    manifest = json.loads(manifest_p.read_text("utf-8"))
    for key in ("colbert", "reranker"):
        spec = manifest[key]
        ad_p = manifest_p.parent / spec["adapter_file"]
        assert ad_p.is_file(), f"Missing adapter {ad_p}"
        # Keep every tracked file strictly below GitHub's 50 MB soft / 100 MB hard limit
        assert ad_p.stat().st_size < 50 * 1024 * 1024
        got = hashlib.sha256(ad_p.read_bytes()).hexdigest()
        assert got == spec["sha256"]


def test_pdf_extraction_pages_and_headings() -> None:
    pdf_bytes = _make_sample_pdf_bytes(
        [
            (
                "Bilancio Consolidato 2024",
                "Introduzione generale del gruppo industriale Alfa SpA per l'esercizio "
                "chiuso al 31 dicembre 2024.",
            ),
            (
                "Risultati Economici Principali",
                "Nel 2024 l'EBITDA consolidato ha raggiunto 412,5 milioni di euro, "
                "con un margine del 18,4%.",
            ),
        ]
    )
    ext = extract_document_from_bytes(pdf_bytes, "bilancio_2024.pdf")
    assert ext.n_pages == 2
    assert len(ext.page_bounds) == 2
    assert "[[pagina 1]]" in ext.text or "[[page 1]]" in ext.text
    assert "[[pagina 2]]" in ext.text or "[[page 2]]" in ext.text
    assert "412,5 milioni" in ext.text
    assert any("Bilancio" in h[2] for h in ext.headings)


def test_empty_pdf_and_unsupported_extension_raise() -> None:
    import pymupdf

    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()

    with pytest.raises(DocumentExtractionError, match="no selectable text"):
        extract_document_from_bytes(blank_bytes, "scan.pdf")

    with pytest.raises(DocumentExtractionError, match="Unsupported file extension"):
        extract_document_from_bytes(b"abc", "archive.zip")

    with pytest.raises(DocumentExtractionError, match="empty"):
        extract_document_from_text("   \n\n  ", filename="empty.txt")


def test_markdown_and_html_extraction() -> None:
    md = extract_document_from_text(
        "# Master Services Agreement\n\n## Section 4. Termination Fee\nFee is USD 30 million.",
        filename="msa.md",
    )
    assert len(md.headings) == 2
    assert md.headings[1][2] == "Section 4. Termination Fee"

    html_doc = extract_document_from_bytes(
        (
            b"<html><head><style>body{color:red}</style></head>"
            b"<body><h1>Notice</h1><p>Warranty lasts 24 months.</p></body></html>"
        ),
        filename="warranty.html",
    )
    assert "color:red" not in html_doc.text
    assert "Warranty lasts 24 months." in html_doc.text


# ---------------------------------------------------------------------------
# Full end-to-end engine + FastAPI tests (real checkpoints)
# ---------------------------------------------------------------------------


_SKIP_NO_COLBERT = pytest.mark.skipif(
    not HAS_BUILT_COLBERT, reason="Built ColBERT checkpoint missing in models/built/colbert"
)


@_SKIP_NO_COLBERT
def test_engine_tiny_and_full_lifecycle(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"

    # 1. Tiny KB (< 64 tokens) uses exact fallback cleanly without FastPlaid codec errors
    with DocumentRetrievalEngine(kb_dir=kb_dir, encode_device="cpu", n_threads=4) as eng:
        rec_tiny = eng.ingest_text("The emergency override code is FALCON-941.", title="code.txt")
        assert eng.stats()["index_mode"] == "tiny_exact"
        res_tiny = eng.query("What is the emergency override code?")
        assert res_tiny.passages
        assert "FALCON-941" in res_tiny.passages[0].text
        assert eng.delete_document(rec_tiny.doc_id) is True
        assert eng.stats()["index_mode"] == "empty"

        # 2. Realistic multi-doc corpus (> 64 tokens -> compact 2-bit FastPlaid + Phase A CPU)
        p1_filler = " ".join(
            [
                "Questa relazione descrive le attivita operative del Gruppo Aurora nel settore "
                "dell'energia rinnovabile, distribuzione idrica e servizi ambientali in Italia "
                "e in Europa, includendo la governance societaria, gli organi di controllo, "
                "il comitato rischi e la politica di sostenibilita ambientale per gli impianti "
                "fotovoltaici ed eolici gestiti dalle controllate regionali."
            ]
            * 5
        )
        pdf_bytes = _make_sample_pdf_bytes(
            [
                ("Relazione Finanziaria Annuale 2024", p1_filler),
                (
                    "Indicatori Economici e Margine Operativo",
                    "Nel corso dell'esercizio 2024 i ricavi consolidati sono aumentati del 9,2% "
                    "raggiungendo 1.840 milioni di euro. L'EBITDA consolidato si attesta a 412,5 "
                    "milioni di euro, superando la guidance iniziale di 395 milioni. La posizione "
                    "finanziaria netta e' migliorata scendendo a 620 milioni di euro grazie alla "
                    "forte generazione di cassa operativa nel secondo semestre.",
                ),
            ]
        )
        rec_pdf = eng.ingest_bytes(pdf_bytes, filename="bilancio_aurora_2024.pdf", rebuild=False)

        contract_md = (
            "# Acquisition Agreement — Orion Technologies Inc.\n\n"
            "## Article 1. Definitions\n"
            "This Agreement is entered into by and between Orion Technologies Inc. "
            "and Vega Holdings LLC regarding the acquisition of all issued and "
            "outstanding equity shares of the Company, subject to customary regulatory "
            "approvals and closing conditions in Delaware.\n\n"
            "## Article 8. Termination and Remedies\n"
            "Section 8.3 Termination Fee. In the event this Agreement is terminated by "
            "the Company in order to enter into a definitive agreement with respect to "
            "a Superior Proposal, the Company shall pay to Buyer a termination fee "
            "equal to USD 37.5 million by wire transfer of immediately available funds "
            "within two business days following termination.\n\n"
            "## Article 9. Governing Law\n"
            "This Agreement shall be governed by and construed in accordance with the laws of the "
            "State of Delaware, without regard to conflict-of-law principles."
        )
        rec_md = eng.ingest_text(contract_md, title="orion_merger.md", rebuild=False)
        idx_stats = eng.rebuild_index()
        assert idx_stats["mode"] == "plaid_compact_2bit"
        assert idx_stats["n_docs"] == 2

        # Stage-1 CPU query targeting page 2 of Italian PDF
        q_it = eng.query(
            "A quanto ammonta l'EBITDA consolidato 2024 del Gruppo Aurora?",
            budget_tokens=512,
        )
        assert q_it.used_reranker is False
        assert q_it.passages
        assert any(
            "412,5" in p.text
            and p.page_start is not None
            and p.page_start <= 2 <= (p.page_end or 0)
            for p in q_it.passages[:3]
        ), f"Unexpected passages: {q_it.passages[:3]}"

        # Stage-1 CPU query targeting English contract
        q_en = eng.query("What is the termination fee for a Superior Proposal?", budget_tokens=512)
        assert q_en.passages
        assert any("37.5 million" in p.text for p in q_en.passages[:3])

        # doc_ids filter strictly restricts output to requested document
        q_filt = eng.query("EBITDA consolidato", doc_ids=[rec_md.doc_id], budget_tokens=512)
        assert all(p.doc_id == rec_md.doc_id for p in q_filt.passages)

        # Opt-in Stage-2 CPU ONNX INT8 reranker
        if HAS_BUILT_RERANKER:
            q_rr = eng.query(
                "What is the termination fee for a Superior Proposal?",
                budget_tokens=512,
                use_reranker=True,
                reranker_device="cpu",
                reranker_top_k=16,
            )
            assert q_rr.used_reranker is True
            assert q_rr.reranker_device == "cpu"
            assert q_rr.latency_ms["rerank"] > 0.0
            assert any("37.5 million" in p.text for p in q_rr.passages[:2])

    # 3. Persistence across full restart (no re-encoding!) + safe Windows delete/rebuild
    with DocumentRetrievalEngine(kb_dir=kb_dir, encode_device="cpu", n_threads=4) as eng2:
        assert len(eng2.list_documents()) == 2
        q_reopen = eng2.query("termination fee USD 37.5 million", budget_tokens=512)
        assert any("37.5 million" in p.text for p in q_reopen.passages[:3])
        assert eng2.delete_document(rec_pdf.doc_id, rebuild=True) is True
        assert len(eng2.list_documents()) == 1


@_SKIP_NO_COLBERT
def test_fastapi_server_endpoints(tmp_path: Path) -> None:
    kb_dir = tmp_path / "api_kb"
    engine = DocumentRetrievalEngine(kb_dir=kb_dir, encode_device="cpu", n_threads=4)
    app = create_app(engine, manage_lifecycle=True)

    pdf_bytes = _make_sample_pdf_bytes(
        [
            (
                "Service Level Agreement",
                "CloudNova guarantees 99.95% monthly uptime for all production clusters. "
                "If monthly availability drops below 99.95%, customers receive a 15% "
                "service credit on their next monthly invoice upon submitting a ticket "
                "within 30 calendar days.",
            ),
            (
                "Data Retention Policy",
                "Customer audit logs are retained for 365 days in encrypted European Union "
                "data centers located in Frankfurt and Milan, and purged automatically "
                "after expiration.",
            ),
        ]
    )

    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Chunkless-Retrieval API" in r_root.text

        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["n_docs"] == 0

        # Upload PDF via multipart form
        r_up = client.post(
            "/documents/upload",
            files=[("files", ("sla_cloudnova.pdf", pdf_bytes, "application/pdf"))],
        )
        assert r_up.status_code == 200, r_up.text
        up_data = r_up.json()
        assert up_data["uploaded_count"] == 1
        pdf_doc_id = up_data["uploaded"][0]["doc_id"]

        # Ingest plain text via JSON
        r_txt = client.post(
            "/documents/text",
            json={
                "title": "security_handbook.md",
                "text": (
                    "# Security Handbook\n\n## Key Rotation\n"
                    "All API signing keys must be rotated every 90 days using automated "
                    "KMS workflows. Hardware security modules enforce FIPS 140-3 Level 3 "
                    "compliance across all regions."
                ),
            },
        )
        assert r_txt.status_code == 200, r_txt.text
        txt_doc_id = r_txt.json()["document"]["doc_id"]

        # List & Get document
        r_list = client.get("/documents")
        assert r_list.status_code == 200
        assert r_list.json()["count"] == 2

        r_get = client.get(f"/documents/{pdf_doc_id}?include_text=true")
        assert r_get.status_code == 200
        assert "365 days" in r_get.json()["text"]

        # Query Stage-1 CPU (default use_reranker=False)
        r_q = client.post(
            "/query",
            json={"query": "How long are customer audit logs retained?", "budget_tokens": 512},
        )
        assert r_q.status_code == 200, r_q.text
        q_body = r_q.json()
        assert q_body["used_reranker"] is False
        assert any("365 days" in p["text"] for p in q_body["passages"])

        # Batch query (with optional CPU reranker if materialized)
        r_batch = client.post(
            "/query/batch",
            json={
                "queries": [
                    "What is the monthly uptime guarantee?",
                    "How often must API signing keys be rotated?",
                ],
                "budget_tokens": 512,
                "use_reranker": HAS_BUILT_RERANKER,
                "reranker_device": "cpu",
                "reranker_top_k": 12,
            },
        )
        assert r_batch.status_code == 200, r_batch.text
        b_res = r_batch.json()["results"]
        assert len(b_res) == 2
        assert any("99.95%" in p["text"] for p in b_res[0]["passages"])
        assert any("90 days" in p["text"] for p in b_res[1]["passages"])

        # Unload encoder + delete doc + 404 check
        assert client.post("/models/unload-encoder").status_code == 200
        assert client.delete(f"/documents/{txt_doc_id}").status_code == 200
        assert client.delete(f"/documents/{txt_doc_id}").status_code == 404


@_SKIP_NO_COLBERT
def test_fastapi_missing_reranker_returns_503(tmp_path: Path) -> None:
    engine = DocumentRetrievalEngine(
        kb_dir=tmp_path / "kb_no_rr",
        reranker_dir=tmp_path / "does_not_exist",
        encode_device="cpu",
        n_threads=4,
    )
    app = create_app(engine, manage_lifecycle=True)
    with TestClient(app) as client:
        client.post(
            "/documents/text",
            json={
                "title": "doc.txt",
                "text": "Quantum error correction requires low physical error rates.",
            },
        )
        r = client.post("/query", json={"query": "quantum error", "use_reranker": True})
        assert r.status_code == 503
        assert "setup_models.py" in r.json()["detail"]
