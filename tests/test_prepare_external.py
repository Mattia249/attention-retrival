"""QASPER and FinanceBench preparation (``scripts/prepare_external.py``): synthetic fixtures, no downloads.

Real downloaded files are never touched: test directories live in ``tmp_path``. The test PDF
is built with PyMuPDF; extraction runs in the project's ``-I`` subprocess just like production.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location(
        "prepare_external_test", ROOT / "scripts" / "prepare_external.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_sha256sums(folder: Path, rel_files: list[str]) -> None:
    lines = []
    for rel in rel_files:
        h = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
        lines.append(f"{h}  {rel}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Text and spans (pure functions)
# ---------------------------------------------------------------------------


def test_search_map_strips_spaces_and_preserves_offsets(P):
    text = "Cash Flow\n \nfrom ops:  5,363"
    key, idx = P.search_map(text)
    assert key == "cashflowfromops:5,363"
    assert len(key) == len(idx)
    assert text[idx[0]] == "C" and text[idx[-1]] == "3"


def test_search_map_one_collapses_to_single_space(P):
    key, _ = P.search_map("a \n\n  b", spaces="one")
    assert key == "a b"


def test_locate_in_text_prefers_expected_page(P):
    text = "[[page 0]]\nRevenue bbb ccc.\n[[page 1]]\nAnother bbb ccc here.\n"
    starts = [m.start() for m in P.PAGE_MARKER_RE.finditer(text)]
    nums = [int(m.group(1)) for m in P.PAGE_MARKER_RE.finditer(text)]
    smap = P.search_map(text)
    loc = P.locate_in_text(smap, "bbb ccc", "remove", starts, nums, expected_page=1)
    assert loc["page"] == 1
    a, b = loc["span"]
    assert text[a:b] == "bbb ccc" and a > text.index("[[page 1]]")
    assert loc["n_occurrences"] == 2


def test_locate_in_text_returns_none_when_missing(P):
    smap = P.search_map("one two three")
    assert P.locate_in_text(smap, "four", "remove", [], []) is None


def test_build_qasper_text_paragraph_offsets(P):
    paper = {
        "title": "Sample Title",
        "abstract": "An abstract.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": ["First paragraph.", "  "]},
            {"section_name": "Methods", "paragraphs": ["Second paragraph\r\non two lines."]},
        ],
    }
    text, pos = P.build_qasper_text(paper)
    assert text == (
        "Sample Title\n\nAn abstract.\n\nFirst paragraph.\n\nSecond paragraph\non two lines."
    )
    assert "\r" not in text
    for par, a, b in pos:
        assert text[a:b] == par


def test_text_evidence_drops_floats_and_duplicates(P):
    ev = ["  Sentence one. ", "FLOAT SELECTED: Table 1", "", "Sentence one.", None, "Sentence two."]
    assert P.text_evidence(ev) == ["Sentence one.", "Sentence two."]


def test_choose_qasper_annotation_rules(P):
    def ann(unans, evidence):
        return {"answer": {"unanswerable": unans, "evidence": evidence}}

    text_ann = ann(False, ["Useful paragraph."])
    unans_with_ev = ann(True, ["Ignored paragraph."])
    float_only = ann(False, ["FLOAT SELECTED: Figure 2"])
    empty = ann(False, [])

    assert P.choose_qasper_annotation([unans_with_ev, text_ann]) == (text_ann, None)
    assert P.choose_qasper_annotation([unans_with_ev]) == (None, "unanswerable")
    assert P.choose_qasper_annotation([float_only]) == (None, "figures_tables_only")
    assert P.choose_qasper_annotation([empty]) == (None, "no_text_evidence")
    assert P.choose_qasper_annotation([]) == (None, "no_annotations")


def test_qasper_answer_kinds(P):
    assert P.qasper_answer({"free_form_answer": " Yes. "}) == ("Yes.", "free_form")
    assert P.qasper_answer({"extractive_spans": ["a", " b "]}) == ("a ; b", "extractive")
    assert P.qasper_answer({"yes_no": False}) == ("no", "yes_no")
    assert P.qasper_answer({}) == ("", "empty")


# ---------------------------------------------------------------------------
# Download integrity
# ---------------------------------------------------------------------------


def test_verify_sha256sums_detects_tampering(P, tmp_path):
    (tmp_path / "a.txt").write_text("one", encoding="utf-8")
    _write_sha256sums(tmp_path, ["a.txt"])
    assert P.verify_sha256sums(tmp_path) == 1
    (tmp_path / "a.txt").write_text("two", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        P.verify_sha256sums(tmp_path)


def test_verify_sha256sums_rejects_traversal_paths(P, tmp_path):
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  ../outside.txt\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="disallowed path"):
        P.verify_sha256sums(tmp_path)


# ---------------------------------------------------------------------------
# QASPER end-to-end (synthetic tarball in tmp_path)
# ---------------------------------------------------------------------------


def _make_qasper_tgz(folder: Path, data: dict) -> None:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    with tarfile.open(folder / "qasper-train-dev-v0.3.tgz", "w:gz") as tar:
        info = tarfile.TarInfo("qasper-dev-v0.3.json")
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
        info2 = tarfile.TarInfo("qasper-train-v0.3.json")  # train split is never read
        info2.size = 2
        tar.addfile(info2, io.BytesIO(b"{}"))


def _make_paper(pid: str, qas: list[dict]) -> dict:
    return {
        "title": f"Title {pid}",
        "abstract": f"Abstract of {pid}.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": [f"First paragraph of {pid}.", "Second useful paragraph."]},
            {"section_name": "Data", "paragraphs": ["Third paragraph with number 42."]},
        ],
        "figures_and_tables": [],
        "qas": qas,
    }


def _make_question(qid: str, text: str, answers: list[dict]) -> dict:
    return {"question_id": qid, "question": text, "answers": answers}


def test_prepare_qasper_end_to_end(P, tmp_path):
    folder = tmp_path / "qasper"
    folder.mkdir()
    data = {
        "P1": _make_paper(
            "P1",
            [
                _make_question(
                    "q1",
                    "How many paragraphs?",
                    [{"answer": {"unanswerable": False, "free_form_answer": "Three.",
                                 "extractive_spans": [], "yes_no": None,
                                 "evidence": ["First paragraph of P1.", "FLOAT SELECTED: Table 1"]}}],
                ),
                _make_question(
                    "q2",
                    "Which number?",
                    [{"answer": {"unanswerable": False, "free_form_answer": "",
                                 "extractive_spans": ["42"], "yes_no": None,
                                 "evidence": ["Third paragraph with number 42."]}}],
                ),
                _make_question(
                    "q3",
                    "Unanswerable?",
                    [{"answer": {"unanswerable": True, "evidence": []}}],
                ),
                _make_question(
                    "q4",
                    "Figure only?",
                    [{"answer": {"unanswerable": False, "evidence": ["FLOAT SELECTED: Figure 3"]}}],
                ),
            ],
        ),
        "P2": _make_paper(
            "P2",
            [
                _make_question(
                    "q5",
                    "Missing evidence?",
                    [{"answer": {"unanswerable": False, "evidence": ["This text does not exist."]}}],
                ),
            ],
        ),
    }
    _make_qasper_tgz(folder, data)
    _write_sha256sums(folder, ["qasper-train-dev-v0.3.tgz"])
    out = tmp_path / "out"

    summary = P.prepare_qasper(folder, out, max_questions=0, seed=0, data_root=tmp_path / "empty")

    rows = [json.loads(r) for r in (out / "domande.jsonl").read_text("utf-8").splitlines()]
    assert [r["qid"] for r in rows] == ["qasper-q1", "qasper-q2"]
    doc_id = P.doc_id_from_name("qasper/P1")
    ext = out / "estratti" / doc_id / "text.txt"
    text = ext.read_bytes().decode("utf-8")
    assert all(r["doc_id"] == doc_id for r in rows)
    span_q1 = rows[0]["answer_char_spans"]
    assert [text[a:b] for a, b in span_q1] == ["First paragraph of P1."]
    assert [text[a:b] for a, b in rows[1]["answer_char_spans"]] == ["Third paragraph with number 42."]
    assert rows[0]["answer_text"] == "Three." and rows[1]["answer_text"] == "42"
    assert summary["dropped_by_reason"] == {
        "evidence_not_found": 1,  # q5 in P2: non-existent evidence
        "figures_tables_only": 1,  # q4
        "unanswerable": 1,  # q3
    }
    assert summary["n_docs"] == 2 and summary["n_questions_read"] == 5
    assert summary["license"]["license"] == "CC BY 4.0"
    assert summary["contamination_check"]["outcome"].startswith("no hits")
    assert (out / "riepilogo_preparazione.json").is_file()
    # Train split is not read: no train papers in extracted docs
    assert len(list((out / "estratti").iterdir())) == 2


def test_prepare_qasper_reproducible_sampling(P, tmp_path):
    folder = tmp_path / "qasper"
    folder.mkdir()
    qas = [
        _make_question(f"q{i}", f"Question {i}?", [{"answer": {"unanswerable": False, "evidence": ["First paragraph of P1."]}}])
        for i in range(6)
    ]
    _make_qasper_tgz(folder, {"P1": _make_paper("P1", qas)})
    _write_sha256sums(folder, ["qasper-train-dev-v0.3.tgz"])
    r1 = P.prepare_qasper(folder, tmp_path / "a", max_questions=3, seed=7, data_root=tmp_path / "v")
    r2 = P.prepare_qasper(folder, tmp_path / "b", max_questions=3, seed=7, data_root=tmp_path / "v")
    q1 = [json.loads(x)["qid"] for x in (tmp_path / "a" / "domande.jsonl").read_text("utf-8").splitlines()]
    q2 = [json.loads(x)["qid"] for x in (tmp_path / "b" / "domande.jsonl").read_text("utf-8").splitlines()]
    assert len(q1) == 3 and q1 == q2
    assert r1["n_questions_verified"] == 6 and r1["n_questions_unsampled"] == 3


# ---------------------------------------------------------------------------
# FinanceBench: test PDF, real extraction in -I subprocess
# ---------------------------------------------------------------------------


def _make_test_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 90), "Company overview of the fiscal year.")
    p2 = doc.new_page()
    p2.insert_text((72, 90), "Net revenue was 1234 million dollars in the year.")
    p2.insert_text((72, 120), "Operating margin improved to twelve percent.")
    doc.save(str(path))
    doc.close()


def test_prepare_financebench_end_to_end(P, tmp_path):
    folder = tmp_path / "fb"
    (folder / "pdfs").mkdir(parents=True)
    _make_test_pdf(folder / "pdfs" / "DOC_TEST.pdf")
    row = {
        "financebench_id": "financebench_id_1",
        "doc_name": "DOC_TEST",
        "question": "What was the net revenue?",
        "answer": "1234 million",
        "question_type": "metrics-generated",
        "evidence": [
            {"evidence_text": "Net revenue was 1234 million dollars in the year.", "evidence_page_num": 1},
            {"evidence_text": "Operating margin improved to twelve percent.", "evidence_page_num": 1},
        ],
    }
    missing_row = {
        "financebench_id": "financebench_id_2",
        "doc_name": "DOES_NOT_EXIST",
        "question": "Question without PDF?",
        "answer": "",
        "question_type": "novel-generated",
        "evidence": [{"evidence_text": "Any text.", "evidence_page_num": 0}],
    }
    (folder / "financebench_open_source.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(missing_row) + "\n", encoding="utf-8"
    )
    h = hashlib.sha256((folder / "pdfs" / "DOC_TEST.pdf").read_bytes()).hexdigest()
    _write_sha256sums(folder, ["pdfs/DOC_TEST.pdf", "financebench_open_source.jsonl"])
    out = tmp_path / "out"

    summary = P.prepare_financebench(folder, out, max_questions=0, seed=0, data_root=tmp_path / "v", workers=1)

    rows = [json.loads(x) for x in (out / "domande.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["qid"] == "financebench-financebench_id_1"
    doc_id = h[:16]
    text = (out / "estratti" / doc_id / "text.txt").read_bytes().decode("utf-8")
    assert "[[page 1]]" in text
    spans = [text[a:b] for a, b in rows[0]["answer_char_spans"]]
    assert spans[0] == "Net revenue was 1234 million dollars in the year."
    assert spans[1] == "Operating margin improved to twelve percent."
    assert summary["dropped_by_reason"]["doc_not_extracted"] == 1
    assert summary["missing_pdfs"] == ["DOES_NOT_EXIST"]
    assert summary["license"]["license"].startswith("CC BY-NC 4.0")
    blocks = out / "estratti" / doc_id / "blocks.parquet"
    assert blocks.is_file()


def test_extraction_cache_reused_without_subprocess(P, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    doc = cache / "abcd1234abcd1234"
    doc.mkdir(parents=True)
    (doc / "text.txt").write_bytes("text".encode("utf-8"))
    (doc / "blocks.parquet").write_bytes(b"x")
    (doc / "riga.json").write_text(
        json.dumps({"outcome": "ok", "sha256": "f" * 64}), encoding="utf-8"
    )

    def never(*a, **k):
        raise AssertionError("subprocess should not have been launched")

    monkeypatch.setattr(P, "extract_pdf_isolated", never)
    r = P.extract_with_cache(tmp_path / "x.pdf", "f" * 64, "abcd1234abcd1234", "x", cache)
    assert r["outcome"] == "ok"


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------


def test_check_contamination_finds_doc_id_hash_and_title(P, tmp_path):
    data_dir = tmp_path / "data"
    body = ("Annual report " * 200).strip()
    (data_dir / "extracted" / "1111222233334444").mkdir(parents=True)
    (data_dir / "extracted" / "1111222233334444" / "text.txt").write_text(
        "[[page 0]]\n" + body, encoding="utf-8"
    )
    (data_dir / "splits").mkdir(parents=True)
    (data_dir / "splits" / "documents.csv").write_text(
        "doc_id,split,ruolo,tipo,lingua,emittente,gruppo,pagine,path\n"
        "aaaabbbbccccdddd,train,principale,x,en,AcmeCorp,g,1,p\n",
        encoding="utf-8",
    )
    (data_dir / "raw" / "wikipedia").mkdir(parents=True)
    (data_dir / "raw" / "wikipedia" / "manifest.jsonl").write_text(
        json.dumps({"doc_id": "9999888877776666", "title": "History of the Industrial Revolution"}) + "\n",
        encoding="utf-8",
    )
    docs = [
        {"doc_id": "aaaabbbbccccdddd", "name": "AcmeCorp_2020", "title": "AcmeCorp 2020", "text": "other"},
        {"doc_id": "2222333344445555", "name": "copy", "title": "copy",
         "text": "[[page 0]]\n" + body + " trailing"},
        {"doc_id": "5555666677778888", "name": "History of the Industrial Revolution",
         "title": "History of the Industrial Revolution", "text": "nothing in common"},
    ]
    c = P.check_contamination(data_dir, docs)
    assert c["outcome"] == "HIT TO INSPECT"
    assert [h["doc_id"] for h in c["doc_id_in_corpus"]] == ["aaaabbbbccccdddd"]
    assert [h["doc_id"] for h in c["prefix_2000_hash_in_corpus"]] == ["2222333344445555"]
    assert [h["doc_id"] for h in c["title_in_manifest_or_corpus"]] == ["5555666677778888"]
    assert c["shared_issuers_info"] == ["acmecorp"]


def test_check_contamination_clean(P, tmp_path):
    docs = [{"doc_id": "0123456789abcdef", "name": "Paper X", "title": "A very specific title",
             "text": "something different"}]
    c = P.check_contamination(tmp_path, docs)
    assert c["outcome"].startswith("no hits")
