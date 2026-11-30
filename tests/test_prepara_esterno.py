"""Preparazione di QASPER e FinanceBench (``scripts/prepara_esterno.py``): fixture finte, nessun download.

I file scaricati veri non si toccano: le cartelle di test sono in ``tmp_path``. Il PDF di prova si crea
con PyMuPDF; l'estrazione gira nel sottoprocesso ``-I`` del progetto, come in produzione.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

RADICE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location(
        "prepara_esterno_test", RADICE / "scripts" / "prepara_esterno.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_cartella(cartella: Path, file_rel: list[str]) -> None:
    righe = []
    for rel in file_rel:
        h = hashlib.sha256((cartella / rel).read_bytes()).hexdigest()
        righe.append(f"{h}  {rel}")
    (cartella / "SHA256SUMS").write_text("\n".join(righe) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# testo e span (funzioni pure)
# ---------------------------------------------------------------------------


def test_mappa_ricerca_rimuove_spazi_e_mantiene_offset(P):
    testo = "Cash Flow\n \nfrom ops:  5,363"
    chiave, idx = P.mappa_ricerca(testo)
    assert chiave == "cashflowfromops:5,363"
    assert len(chiave) == len(idx)
    assert testo[idx[0]] == "C" and testo[idx[-1]] == "3"


def test_mappa_ricerca_uno_mantiene_un_solo_spazio(P):
    chiave, _ = P.mappa_ricerca("a \n\n  b", spazi="uno")
    assert chiave == "a b"


def test_localizza_preferisce_la_pagina_dichiarata(P):
    testo = "[[pagina 0]]\nRicavi bbb ccc.\n[[pagina 1]]\nAltro bbb ccc qui.\n"
    starts = [m.start() for m in P.PAGINA_MARKER_RE.finditer(testo)]
    nums = [int(m.group(1)) for m in P.PAGINA_MARKER_RE.finditer(testo)]
    mappa = P.mappa_ricerca(testo)
    loc = P.localizza_in_testo(mappa, "bbb ccc", "rimuovi", starts, nums, pagina_attesa=1)
    assert loc["pagina"] == 1
    a, b = loc["span"]
    assert testo[a:b] == "bbb ccc" and a > testo.index("[[pagina 1]]")
    assert loc["n_occorrenze"] == 2


def test_localizza_senza_occorrenze_restituisce_none(P):
    mappa = P.mappa_ricerca("uno due tre")
    assert P.localizza_in_testo(mappa, "quattro", "rimuovi", [], []) is None


def test_costruisci_testo_qasper_offset_dei_paragrafi(P):
    paper = {
        "title": "Titolo di prova",
        "abstract": "Un abstract.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": ["Primo paragrafo.", "  "]},
            {"section_name": "Metodi", "paragraphs": ["Secondo paragrafo\r\nsu due righe."]},
        ],
    }
    testo, pos = P.costruisci_testo_qasper(paper)
    assert testo == (
        "Titolo di prova\n\nUn abstract.\n\nPrimo paragrafo.\n\nSecondo paragrafo\nsu due righe."
    )
    assert "\r" not in testo
    for par, a, b in pos:
        assert testo[a:b] == par


def test_evidenze_testuali_scarta_float_e_doppioni(P):
    ev = ["  Frase uno. ", "FLOAT SELECTED: Table 1", "", "Frase uno.", None, "Frase due."]
    assert P.evidenze_testuali(ev) == ["Frase uno.", "Frase due."]


def test_scegli_annotazione_qasper_regole(P):
    def ann(unans, evidence):
        return {"answer": {"unanswerable": unans, "evidence": evidence}}

    testo = ann(False, ["Paragrafo utile."])
    unans_con_ev = ann(True, ["Paragrafo che non conta."])
    solo_float = ann(False, ["FLOAT SELECTED: Figure 2"])
    vuota = ann(False, [])

    assert P.scegli_annotazione_qasper([unans_con_ev, testo]) == (testo, None)
    assert P.scegli_annotazione_qasper([unans_con_ev]) == (None, "unanswerable")
    assert P.scegli_annotazione_qasper([solo_float]) == (None, "solo_figure_tabelle")
    assert P.scegli_annotazione_qasper([vuota]) == (None, "senza_evidenza_testuale")
    assert P.scegli_annotazione_qasper([]) == (None, "senza_annotazioni")


def test_risposta_qasper_tipi(P):
    assert P.risposta_qasper({"free_form_answer": " Sì. "}) == ("Sì.", "libera")
    assert P.risposta_qasper({"extractive_spans": ["a", " b "]}) == ("a ; b", "estrattiva")
    assert P.risposta_qasper({"yes_no": False}) == ("no", "si_no")
    assert P.risposta_qasper({}) == ("", "vuota")


# ---------------------------------------------------------------------------
# integrita' dei download
# ---------------------------------------------------------------------------


def test_verifica_sha256sums_rileva_modifica(P, tmp_path):
    (tmp_path / "a.txt").write_text("uno", encoding="utf-8")
    _sha256_cartella(tmp_path, ["a.txt"])
    assert P.verifica_sha256sums(tmp_path) == 1
    (tmp_path / "a.txt").write_text("due", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA256 diverso"):
        P.verifica_sha256sums(tmp_path)


def test_verifica_sha256sums_rifiuta_percorsi_fuori(P, tmp_path):
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  ../fuori.txt\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non ammesso"):
        P.verifica_sha256sums(tmp_path)


# ---------------------------------------------------------------------------
# QASPER end to end (tarball finto in tmp_path)
# ---------------------------------------------------------------------------


def _tgz_qasper(cartella: Path, dati: dict) -> None:
    corpo = json.dumps(dati, ensure_ascii=False).encode("utf-8")
    with tarfile.open(cartella / "qasper-train-dev-v0.3.tgz", "w:gz") as tar:
        info = tarfile.TarInfo("qasper-dev-v0.3.json")
        info.size = len(corpo)
        tar.addfile(info, io.BytesIO(corpo))
        info2 = tarfile.TarInfo("qasper-train-v0.3.json")  # il train non si legge mai
        info2.size = 2
        tar.addfile(info2, io.BytesIO(b"{}"))


def _articolo(pid: str, qas: list[dict]) -> dict:
    return {
        "title": f"Titolo {pid}",
        "abstract": f"Abstract di {pid}.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": [f"Primo paragrafo di {pid}.", "Secondo paragrafo utile."]},
            {"section_name": "Dati", "paragraphs": ["Terzo paragrafo con il numero 42."]},
        ],
        "figures_and_tables": [],
        "qas": qas,
    }


def _domanda(qid: str, testo: str, answers: list[dict]) -> dict:
    return {"question_id": qid, "question": testo, "answers": answers}


def test_prepara_qasper_end_to_end(P, tmp_path):
    cart = tmp_path / "qasper"
    cart.mkdir()
    dati = {
        "P1": _articolo(
            "P1",
            [
                _domanda(
                    "q1",
                    "Quanti paragrafi?",
                    [{"answer": {"unanswerable": False, "free_form_answer": "Tre.",
                                 "extractive_spans": [], "yes_no": None,
                                 "evidence": ["Primo paragrafo di P1.", "FLOAT SELECTED: Table 1"]}}],
                ),
                _domanda(
                    "q2",
                    "Quale numero?",
                    [{"answer": {"unanswerable": False, "free_form_answer": "",
                                 "extractive_spans": ["42"], "yes_no": None,
                                 "evidence": ["Terzo paragrafo con il numero 42."]}}],
                ),
                _domanda(
                    "q3",
                    "Non risponde?",
                    [{"answer": {"unanswerable": True, "evidence": []}}],
                ),
                _domanda(
                    "q4",
                    "Solo figura?",
                    [{"answer": {"unanswerable": False, "evidence": ["FLOAT SELECTED: Figure 3"]}}],
                ),
            ],
        ),
        "P2": _articolo(
            "P2",
            [
                _domanda(
                    "q5",
                    "Evidenza inventata?",
                    [{"answer": {"unanswerable": False, "evidence": ["Questo testo non esiste."]}}],
                ),
            ],
        ),
    }
    _tgz_qasper(cart, dati)
    _sha256_cartella(cart, ["qasper-train-dev-v0.3.tgz"])
    out = tmp_path / "out"

    riep = P.prepara_qasper(cart, out, max_domande=0, seme=0, dati_root=tmp_path / "vuoto")

    righe = [json.loads(r) for r in (out / "domande.jsonl").read_text("utf-8").splitlines()]
    assert [r["qid"] for r in righe] == ["qasper-q1", "qasper-q2"]
    doc_id = P.doc_id_da_nome("qasper/P1")
    est = out / "estratti" / doc_id / "text.txt"
    testo = est.read_bytes().decode("utf-8")
    assert all(r["doc_id"] == doc_id for r in righe)
    span_q1 = righe[0]["answer_char_spans"]
    assert [testo[a:b] for a, b in span_q1] == ["Primo paragrafo di P1."]
    assert [testo[a:b] for a, b in righe[1]["answer_char_spans"]] == ["Terzo paragrafo con il numero 42."]
    assert righe[0]["answer_text"] == "Tre." and righe[1]["answer_text"] == "42"
    assert riep["scarti_per_motivo"] == {
        "evidenza_non_trovata": 1,  # q5 in P2: evidenza che non esiste nel testo
        "solo_figure_tabelle": 1,  # q4
        "unanswerable": 1,  # q3
    }
    assert riep["n_documenti"] == 2 and riep["n_domande_lette"] == 5
    assert riep["licenza"]["licenza"] == "CC BY 4.0"
    assert riep["controllo_non_contaminazione"]["esito"].startswith("nessun hit")
    assert (out / "riepilogo_preparazione.json").is_file()
    # il train non e' letto: nessun articolo del train nei documenti
    assert len(list((out / "estratti").iterdir())) == 2


def test_prepara_qasper_campione_riproducibile(P, tmp_path):
    cart = tmp_path / "qasper"
    cart.mkdir()
    qas = [
        _domanda(f"q{i}", f"Domanda {i}?", [{"answer": {"unanswerable": False, "evidence": ["Primo paragrafo di P1."]}}])
        for i in range(6)
    ]
    _tgz_qasper(cart, {"P1": _articolo("P1", qas)})
    _sha256_cartella(cart, ["qasper-train-dev-v0.3.tgz"])
    r1 = P.prepara_qasper(cart, tmp_path / "a", max_domande=3, seme=7, dati_root=tmp_path / "v")
    r2 = P.prepara_qasper(cart, tmp_path / "b", max_domande=3, seme=7, dati_root=tmp_path / "v")
    q1 = [json.loads(x)["qid"] for x in (tmp_path / "a" / "domande.jsonl").read_text("utf-8").splitlines()]
    q2 = [json.loads(x)["qid"] for x in (tmp_path / "b" / "domande.jsonl").read_text("utf-8").splitlines()]
    assert len(q1) == 3 and q1 == q2
    assert r1["n_domande_verificate"] == 6 and r1["n_domande_non_campionate"] == 3


# ---------------------------------------------------------------------------
# FinanceBench: PDF di prova, estrazione reale nel sottoprocesso -I
# ---------------------------------------------------------------------------


def _pdf_prova(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 90), "Company overview of the fiscal year.")
    p2 = doc.new_page()
    p2.insert_text((72, 90), "Net revenue was 1234 million dollars in the year.")
    p2.insert_text((72, 120), "Operating margin improved to twelve percent.")
    doc.save(str(path))
    doc.close()


def test_prepara_financebench_end_to_end(P, tmp_path):
    cart = tmp_path / "fb"
    (cart / "pdfs").mkdir(parents=True)
    _pdf_prova(cart / "pdfs" / "DOC_TEST.pdf")
    riga = {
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
    riga_mancante = {
        "financebench_id": "financebench_id_2",
        "doc_name": "NON_ESISTE",
        "question": "Domanda senza PDF?",
        "answer": "",
        "question_type": "novel-generated",
        "evidence": [{"evidence_text": "Qualsiasi testo.", "evidence_page_num": 0}],
    }
    (cart / "financebench_open_source.jsonl").write_text(
        json.dumps(riga) + "\n" + json.dumps(riga_mancante) + "\n", encoding="utf-8"
    )
    h = hashlib.sha256((cart / "pdfs" / "DOC_TEST.pdf").read_bytes()).hexdigest()
    _sha256_cartella(cart, ["pdfs/DOC_TEST.pdf", "financebench_open_source.jsonl"])
    out = tmp_path / "out"

    riep = P.prepara_financebench(cart, out, max_domande=0, seme=0, dati_root=tmp_path / "v", workers=1)

    righe = [json.loads(x) for x in (out / "domande.jsonl").read_text("utf-8").splitlines()]
    assert len(righe) == 1 and righe[0]["qid"] == "financebench-financebench_id_1"
    doc_id = h[:16]
    testo = (out / "estratti" / doc_id / "text.txt").read_bytes().decode("utf-8")
    assert "[[pagina 1]]" in testo
    spans = [testo[a:b] for a, b in righe[0]["answer_char_spans"]]
    assert spans[0] == "Net revenue was 1234 million dollars in the year."
    assert spans[1] == "Operating margin improved to twelve percent."
    assert riep["scarti_per_motivo"]["documento_non_estratto"] == 1
    assert riep["pdf_mancanti"] == ["NON_ESISTE"]
    assert riep["licenza"]["licenza"].startswith("CC BY-NC 4.0")
    blocchi = out / "estratti" / doc_id / "blocks.parquet"
    assert blocchi.is_file()


def test_cache_estrazione_riusata_senza_sottoprocesso(P, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    doc = cache / "abcd1234abcd1234"
    doc.mkdir(parents=True)
    (doc / "text.txt").write_bytes("testo".encode("utf-8"))
    (doc / "blocks.parquet").write_bytes(b"x")
    (doc / "riga.json").write_text(
        json.dumps({"esito": "ok", "sha256": "f" * 64}), encoding="utf-8"
    )

    def mai(*a, **k):
        raise AssertionError("il sottoprocesso non doveva partire")

    monkeypatch.setattr(P, "estrai_pdf_isolato", mai)
    r = P.estrai_con_cache(tmp_path / "x.pdf", "f" * 64, "abcd1234abcd1234", "x", cache)
    assert r["esito"] == "ok"


# ---------------------------------------------------------------------------
# contaminazione
# ---------------------------------------------------------------------------


def test_controllo_contaminazione_trova_doc_id_hash_e_titolo(P, tmp_path):
    dati = tmp_path / "dati"
    corpo = ("Relazione annuale " * 200).strip()
    (dati / "extracted" / "1111222233334444").mkdir(parents=True)
    (dati / "extracted" / "1111222233334444" / "text.txt").write_text(
        "[[pagina 0]]\n" + corpo, encoding="utf-8"
    )
    (dati / "splits").mkdir(parents=True)
    (dati / "splits" / "documents.csv").write_text(
        "doc_id,split,ruolo,tipo,lingua,emittente,gruppo,pagine,path\n"
        "aaaabbbbccccdddd,train,principale,x,en,AcmeCorp,g,1,p\n",
        encoding="utf-8",
    )
    (dati / "raw" / "wikipedia").mkdir(parents=True)
    (dati / "raw" / "wikipedia" / "manifest.jsonl").write_text(
        json.dumps({"doc_id": "9999888877776666", "title": "Storia della Rivoluzione Industriale"}) + "\n",
        encoding="utf-8",
    )
    docs = [
        {"doc_id": "aaaabbbbccccdddd", "nome": "AcmeCorp_2020", "titolo": "AcmeCorp 2020", "testo": "altro"},
        {"doc_id": "2222333344445555", "nome": "copia", "titolo": "copia",
         "testo": "[[pagina 0]]\n" + corpo + " in coda"},
        {"doc_id": "5555666677778888", "nome": "Storia della Rivoluzione Industriale",
         "titolo": "Storia della Rivoluzione Industriale", "testo": "niente di comune"},
    ]
    c = P.controllo_contaminazione(dati, docs)
    assert c["esito"] == "HIT DA ESAMINARE"
    assert [h["doc_id"] for h in c["doc_id_gia_nel_corpus"]] == ["aaaabbbbccccdddd"]
    assert [h["doc_id"] for h in c["hash_primi_2000_uguale_al_corpus"]] == ["2222333344445555"]
    assert [h["doc_id"] for h in c["titolo_nel_manifest_o_nel_testo_corpus"]] == ["5555666677778888"]
    assert c["emittenti_in_comune_informativo"] == ["acmecorp"]


def test_controllo_contaminazione_pulito(P, tmp_path):
    docs = [{"doc_id": "0123456789abcdef", "nome": "Paper X", "titolo": "Un titolo molto specifico",
             "testo": "qualcosa di diverso"}]
    c = P.controllo_contaminazione(tmp_path, docs)
    assert c["esito"].startswith("nessun hit")
