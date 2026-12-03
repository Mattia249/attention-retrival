# ruff: noqa: E501
"""p4 test questions (``cr.data.synth_v2``) and ``scripts/generate_luna_v2.py`` runner: all offline, mock responses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from cr.data import repair as R
from cr.data import repair_run as RR
from cr.data import synth
from cr.data import synth_v2 as V2

ROOT = Path(__file__).resolve().parents[1]

META = {
    "emittente": "Acmeitalia S.p.A.",
    "titolo": "Scheda Zeta9000 tecnica",
    "anno": 2031,
    "tipo": "scheda_tecnica_manuale",
}
Q_OK = "Quale tensione nominale deve avere il modulo di alimentazione a regime?"
ALT_OK = "Which nominal voltage must the power supply module have at steady state?"
QUOTE_OK = "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo."
PASSAGE_OK = QUOTE_OK + " Il resto della pagina riguarda altri temi."
ROW = "Ricavi netti 1.234 1.100"
HEADER = "Ricavi netti 2023 2022 (migliaia di euro)"


def _reasons(question=Q_OK, quotes=(QUOTE_OK,), qtype="puntuale", **kw):
    base = {"meta": META, "passage": PASSAGE_OK, "spans": None, "question_alt": ALT_OK}
    base.update(kw)
    return V2.rejection_reasons_p4(question, list(quotes), "it", qtype=qtype, **base)


# ------------------------------------------------------------------------------- prompt


@pytest.mark.parametrize("qtype", V2.TYPES)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_prompt_excludes_issuer_title_year(qtype, lang):
    passages = [("Passage A (page 3)", "Testo A."), ("Passage B (page 9)", "Testo B.")]
    if qtype != "multihop2":
        passages = [("", "Testo del brano.")]
    msg = V2.build_p4_messages(
        qtype, lang, 3, doc_type=META["tipo"], passages=passages, context=["Capitolo 2"]
    )
    text = "\n".join(m["content"] for m in msg)
    for val in ("Acmeitalia", "Zeta9000", "2031", "Scheda Zeta"):
        assert val not in text
    user = msg[1]["content"]
    assert "Tipo / type: scheda_tecnica_manuale" in user
    assert f"Lingua / language: {lang}" in user
    assert "Emittente" not in user and "Anno / year" not in user and "Titolo / title" not in user


@pytest.mark.parametrize("qtype", V2.TYPES)
def test_prompt_has_no_unfilled_placeholders(qtype):
    passages = [("Passage A (page 3)", "a"), ("Passage B (page 9)", "b")]
    if qtype != "multihop2":
        passages = [("", "a")]
    for lg in ("it", "en"):
        sys_msg = V2.build_p4_messages(qtype, lg, 2, doc_type="x", passages=passages)[0]["content"]
        for placeholder in ("{n}", "{minc}", "{maxc}", "{altra_lingua}"):
            assert placeholder not in sys_msg
        assert '{"domande"' in sys_msg  # JSON template in prompt stays intact


def test_p4_rules_in_prompt():
    en = V2.build_p4_messages("puntuale", "en", 3, doc_type="x", passages=[("", "a")])[0]["content"]
    it = V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "a")])[0]["content"]
    assert "NEVER say which document" in en
    assert "Do not copy more than 3 consecutive words" in en
    assert "8-35 words" in en and "into Italian" in en
    assert "NON dire mai da quale documento" in it
    assert "Non copiare più di 3 parole consecutive" in it
    assert "8-35 parole" in it and "in inglese" in it


def test_multihop_labels_and_table_label():
    msg = V2.build_p4_messages(
        "multihop2",
        "it",
        2,
        doc_type="x",
        passages=[("Passage A (page 3)", "aaa"), ("Passage B (page 9)", "bbb")],
    )
    user = msg[1]["content"]
    assert "--- Passage A (page 3) ---" in user and "--- Passage B (page 9) ---" in user
    assert "citazione_a" in msg[0]["content"] and "citazione_b" in msg[0]["content"]
    tab = V2.build_p4_messages("tabella", "en", 1, doc_type="x", passages=[("", "riga")])[0]["content"]
    assert "LABEL" in tab and "TABLE" in tab


# ------------------------------------------------------------------------------- response


def test_p4_pairs_accepts_expected_schema():
    point = {"domande": [{"domanda": "Q?", "citazione": "c", "domanda_alt": "A?"}]}
    assert V2.p4_pairs(point, "puntuale") == [{"question": "Q?", "question_alt": "A?", "quotes": ["c"]}]
    double = {"domande": [{"domanda": "Q?", "citazione_a": "a", "citazione_b": "b", "domanda_alt": "A?"}]}
    assert V2.p4_pairs(double, "multihop2") == [{"question": "Q?", "question_alt": "A?", "quotes": ["a", "b"]}]
    assert V2.p4_pairs(double, "puntuale") == []  # double schema is invalid for single-hop
    assert V2.p4_pairs({"domande": [{"domanda": "Q?"}]}, "puntuale") == []


def test_valid_output_and_429_is_not_quota():
    # A 429 inside a quote or note must not turn valid JSON into a quota error
    out = '```json\n{"domande":[{"domanda":"Q?","citazione_a":"valore 429 kPa","citazione_b":"b","domanda_alt":"A?"}],"nota":"429"}\n```'
    assert V2.valid_output(out)
    assert V2.valid_output(out, "multihop2")
    assert not V2.valid_output(out, "puntuale")
    assert not V2.valid_output("You have hit your ChatGPT usage limit. Try again in ~87 min.")


def test_multihop_linking_rules_in_both_languages():
    passages = [("Passage A (page 3)", "aaa"), ("Passage B (page 9)", "bbb")]
    en = V2.build_p4_messages("multihop2", "en", 3, doc_type="x", passages=passages)[0]["content"]
    it = V2.build_p4_messages("multihop2", "it", 3, doc_type="x", passages=passages)[0]["content"]
    for phrase in (
        "ONE coherent question that a real person would ask, not two questions joined by 'and'",
        "The two facts must be LINKED",
        "Do NOT invent arithmetic or comparisons that the passages do not support",
        'return an empty list {"domande": []}',
        "Write up to 3 question(s)",
    ):
        assert phrase in en, phrase
    for phrase in (
        "UNA sola domanda coerente che una persona reale farebbe, non due domande unite da 'e'",
        "I due fatti devono essere COLLEGATI",
        "NON inventare calcoli o confronti che i passaggi non supportano",
        'restituisci una lista vuota {"domande": []}',
        "Scrivi fino a 3 domanda/e",
    ):
        assert phrase in it, phrase
    # Linking rules apply only to multihop: puntuale and tabella remain unchanged
    for qtype in ("puntuale", "tabella"):
        m = V2.build_p4_messages(qtype, "en", 3, doc_type="x", passages=[("", "a")])[0]["content"]
        assert "LINKED" not in m and "empty list" not in m


def test_empty_list_is_valid_outcome_not_error():
    empty = '{"domande": []}'
    assert V2.valid_output(empty, "multihop2")
    assert V2.valid_output(empty)
    assert V2.valid_output("```json\n" + empty + "\n```", "puntuale")
    assert V2.p4_pairs(V2.synth.extract_json(empty), "multihop2") == []
    # Invalid forms remain invalid: missing key, non-list value, free text
    assert not V2.valid_output('{"risposta": []}', "multihop2")
    assert not V2.valid_output('{"domande": "nessuna"}', "multihop2")
    assert not V2.valid_output("{}", "multihop2")
    assert not V2.valid_output("Nessuna domanda valida.", "multihop2")


def test_type_from_id():
    assert V2.type_from_id("abc-1-2-pun_G") == "puntuale"
    assert V2.type_from_id("abc-1-2-tab_G") == "tabella"
    assert V2.type_from_id("abc-1-2-3-4-mh_G") == "multihop2"


# ------------------------------------------------------------------------------- filters


def test_kept_question_passes_all_filters():
    assert _reasons(spans=[(0, len(QUOTE_OK))], in_table=[False]) == []


def test_doc_name_issuer_title_year():
    assert "doc_name" in _reasons(question="Quale tensione dichiara Acmeitalia per il modulo?")
    assert "doc_name" in _reasons(question="Quale tensione richiede il modulo zeta9000 a regime?")
    year_q = "Quale tensione nominale è prevista per il modulo nel 2031?"
    assert "doc_name" in _reasons(question=year_q)
    assert "doc_name" not in _reasons(question=year_q, passage=PASSAGE_OK + " Nel 2031 il modulo cambia.")
    # Generic title words ("scheda", "tecnica") alone do not identify the document
    assert "doc_name" not in _reasons(question="Quale tensione nominale richiede la scheda tecnica del modulo?")


def test_doc_name_short_acronym_and_corporate_form():
    meta = {**META, "emittente": "Eni S.p.A.", "titolo": "Bilancio 2031"}
    assert V2.doc_name_mentions("Quanto capitale ha dichiarato Eni nel periodo?", meta) == ["eni"]
    assert V2.doc_name_mentions("Quanto capitale ha dichiarato la società nel periodo?", meta) == []


def test_quote_copy_over_three_words():
    four = "Quale tensione nominale di 12 V in corrente continua serve al modulo?"
    three = "Quale tensione nominale richiede il modulo per funzionare a regime?"
    assert "quote_copy" in _reasons(question=four)
    assert "quote_copy" not in _reasons(question=three)


def test_table_copy_ignores_label_and_numbers():
    # Question names the row label and numbers: not considered a copy
    q = "Quali ricavi netti risultano nel 2023 con 1.234 e 1.100 per la colonna consolidata?"
    reasons = V2.rejection_reasons_p4(
        q,
        [ROW],
        "it",
        qtype="tabella",
        meta=META,
        passage=ROW + " " + HEADER,
        spans=[(0, len(ROW))],
        in_table=[True],
        header_text=HEADER,
        question_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert "quote_copy" not in reasons
    assert reasons == []


def test_not_standalone_passage_references():
    assert "not_standalone" in _reasons(question="Secondo il passo, quale tensione è richiesta per il modulo?")
    assert "not_standalone" in _reasons(question="Quale tensione è descritta in questa sezione del manuale?")
    assert "not_standalone" in _reasons(question="What voltage does this section require for the module?")
    assert "not_standalone" in _reasons(question="Quale valore è indicato nel passaggio A del documento?")
    assert "not_standalone" in _reasons(question="Quale tensione è richiesta in questo documento per il modulo?")


def test_quote_not_found_and_non_distinct_hops():
    assert "quote_not_found" in _reasons(spans=[None])
    q = "Quale unità di comando richiede la pressione più alta tra i due impianti?"
    alt = "Which control unit requires the highest pressure between the two plants?"
    same = "Il parametro P3 dell'impianto Alfa0-3 è fissato a 103 kPa dal costruttore."
    dup_quote = V2.rejection_reasons_p4(
        q, [same, same], "it", qtype="multihop2", meta=META, passage="x",
        spans=[(10, 80), (200, 270)], question_alt=alt,
    )
    assert "hops_not_distinct" in dup_quote
    overlapping = V2.rejection_reasons_p4(
        q, [same, same.replace("P3", "P4")], "it", qtype="multihop2", meta=META, passage="x",
        spans=[(10, 80), (60, 130)], question_alt=alt,
    )
    assert "hops_not_distinct" in overlapping


def test_puntuale_on_table_row_and_tabella_outside_table():
    assert "table_row_in_puntuale" in _reasons(spans=[(0, len(QUOTE_OK))], in_table=[True])
    reasons = V2.rejection_reasons_p4(
        "Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        [ROW],
        "it",
        qtype="tabella",
        meta=META,
        passage=ROW + " " + HEADER,
        spans=[(0, len(ROW))],
        in_table=[False],
        header_text=HEADER,
        question_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert "not_table_row" in reasons


def test_missing_header():
    reasons = V2.rejection_reasons_p4(
        "Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        [ROW],
        "it",
        qtype="tabella",
        meta=META,
        passage=ROW,
        spans=[(0, len(ROW))],
        in_table=[True],
        header_text=None,
        question_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert reasons == ["missing_header"]


def test_lengths_form_and_translation():
    assert "question_length" in _reasons(question="Quale tensione serve?")  # 3 words
    assert "not_interrogative" in _reasons(question="Quale tensione nominale deve avere il modulo di alimentazione a regime.")
    assert "quote_length" in _reasons(quotes=("breve",))
    assert "missing_translation" in _reasons(question_alt=None)
    assert "translation_wrong_language" in _reasons(question_alt="Quale tensione nominale deve avere il modulo?")
    assert "wrong_language" in _reasons(question="Which nominal voltage must the power supply module have at steady state?")


def test_duplicate_and_fragment():
    assert "duplicate" in _reasons(seen={V2.question_key(Q_OK)})
    assert "fragment" in _reasons(quotes=("12 34 56 78 90 11 22 33 44 55 66 77 88 99 00",))


def test_lexical_overlap_in_range():
    s = V2.overlap_p4(Q_OK, [QUOTE_OK])
    assert 0.0 < s <= 1.0


# -------------------------------------------------------------------------------- multihop


def _multihop_text(extra: dict[int, str], pages=range(2, 10), index_pages=()) -> str:
    """Pages of ~1,800 chars (one window each at 1,000 tokens); ``extra`` injects rare terms."""
    parts = []
    for n in pages:
        if n in index_pages:
            body = "\n".join(f"{i}.1 Capitolo numero {i} ........ {10 + i}" for i in range(1, 31))
        else:
            body = " ".join(f"voce{n}k{k}" for k in range(180))
        parts.append(f"[[pagina {n}]]\n{extra.get(n, '')} {body}.\n")
    return "".join(parts)


def _doc(text: str) -> synth.SynthDoc:
    return synth.SynthDoc(doc_id="c" * 16, text=text, meta=dict(META), lang="it", split="dev")


def test_multihop_pairs_rare_terms_and_distance():
    text = _multihop_text({2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 4: "Quorvex Tenax"})
    pairs = V2.multihop_pairs(_doc(text), 6, 0)
    assert len(pairs) == 1
    wa, wb, terms = pairs[0]
    assert wa.pages == (2, 2) and wb.pages == (6, 6)
    assert wb.start - wa.end >= V2.MULTIHOP_DISTANCE
    assert {"zanetti", "ferromag"} <= set(terms)
    assert V2.multihop_pairs(_doc(text), 6, 0) == pairs  # deterministic for seed


def test_multihop_pairs_skips_index_distance_and_adjacent_pages():
    text = _multihop_text(
        {2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 8: "Zanetti Ferromag 4400"}, index_pages=(8,)
    )
    pairs = V2.multihop_pairs(_doc(text), 6, 0)
    assert all(8 not in (wa.pages[0], wb.pages[0]) for wa, wb, _ in pairs)
    # Two adjacent pages sharing terms: < 3,000 chars between passages
    near = _multihop_text({2: "Zanetti Ferromag 4400", 3: "Zanetti Ferromag 4400"}, pages=range(2, 4))
    assert V2.multihop_pairs(_doc(near), 6, 0) == []


def test_multihop_pairs_max_and_one_pair_per_window():
    text = _multihop_text({2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 3: "Quorvex Tenax", 7: "Quorvex Tenax"})
    assert len(V2.multihop_pairs(_doc(text), 1, 0)) == 1
    all_pairs = V2.multihop_pairs(_doc(text), 10, 0)
    assert len(all_pairs) == 2
    used = [x for c in all_pairs for x in (c[0].start, c[1].start)]
    assert len(used) == len(set(used))


# --------------------------------------------------------------------------------- record


def test_puntuale_record_has_required_fields():
    win = synth.Window("abc", 10, 200, (3, 4))
    args = {
        "run": "r", "split": "dev", "doc_id": "abc", "lang": "it", "qtype": "puntuale",
        "question": Q_OK, "question_alt": ALT_OK, "texts": [QUOTE_OK], "spans": [(10, 100)], "windows": [win],
    }  # fmt: skip
    rec = V2.p4_record(**args)
    assert rec["qid"].startswith("v2-dev-") and len(rec["qid"]) == len("v2-dev-") + 10
    assert rec["type"] == "puntuale" and rec["hops"] == 1 and rec["prompt"] == "p4"
    assert rec["generator"] == "luna" and rec["split"] == "dev" and rec["doc_id"] == "abc"
    assert rec["lingua"] == "it" and rec["lingua_alt"] == "en" and rec["question_alt"] == ALT_OK
    assert rec["answer_char_spans"] == [[10, 100]] and rec["hop_spans"] == [[10, 100]]
    assert rec["header_char_spans"] == [] and rec["header_text"] is None
    assert rec["answer_text"] == QUOTE_OK and rec["answer_texts"] == [QUOTE_OK]
    assert rec["finestra"] == [10, 200] and rec["pagine"] == [3, 4]
    assert "pagine_hop" not in rec
    assert 0.0 <= rec["sovrapposizione_lessicale"] <= 1.0
    assert V2.p4_record(**args)["qid"] == rec["qid"]  # stable for identical inputs


def test_tabella_record_includes_header_in_spans():
    win = synth.Window("abc", 0, 300, (5, 5))
    rec = V2.p4_record(
        run="r", split="dev", doc_id="abc", lang="it", qtype="tabella",
        question="Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        question_alt="Which net revenues appear in 2023 for the consolidated column?",
        texts=[ROW], spans=[(130, 160)], windows=[win], header_span=(100, 130), header_text="Ricavi netti 2023 2022",
    )  # fmt: skip
    assert rec["answer_char_spans"] == [[130, 160], [100, 130]]
    assert rec["hop_spans"] == [[130, 160]]
    assert rec["header_char_spans"] == [[100, 130]]
    assert rec["header_text"] == "Ricavi netti 2023 2022"
    assert rec["type"] == "tabella"


def test_multihop_record_has_two_passages():
    wa = synth.Window("abc", 0, 3000, (3, 3))
    wb = synth.Window("abc", 6000, 9000, (7, 8))
    rec = V2.p4_record(
        run="r", split="dev", doc_id="abc", lang="it", qtype="multihop2",
        question="Quale unità di comando richiede la pressione più alta tra i due impianti?",
        question_alt="Which control unit requires the highest pressure between the two plants?",
        texts=["primo fatto del passaggio A", "secondo fatto del passaggio B"],
        spans=[(10, 40), (6100, 6140)], windows=[wa, wb],
    )  # fmt: skip
    assert rec["type"] == "multihop2" and rec["hops"] == 2
    assert rec["answer_char_spans"] == [[10, 40], [6100, 6140]]
    assert rec["hop_spans"] == [[10, 40], [6100, 6140]]
    assert rec["header_char_spans"] == []
    assert rec["answer_texts"] == ["primo fatto del passaggio A", "secondo fatto del passaggio B"]
    assert rec["answer_text"] == "primo fatto del passaggio A secondo fatto del passaggio B"
    assert rec["pagine_hop"] == [[3, 3], [7, 8]] and rec["pagine"] == [3, 8]
    assert rec["finestra"] == [0, 3000] and rec["finestre_hop"] == [[0, 3000], [6000, 9000]]


# ----------------------------------------------------------------------------------- runner


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("generate_luna_v2_test", ROOT / "scripts" / "generate_luna_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IT_TRAIN = "a" * 16
IT_DEV = "d" * 16
EN_DEV = "e" * 16
SEALED_TEST = "f" * 16
EASY_CONTROL = "1" * 16
EXCLUDED = "9" * 16
FILLER_LINES = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
Q_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime?"
Q_EN = "Which pressure must the control unit of the plant have at steady state?"
Q_MH_IT = "Quale unità di comando richiede la pressione più alta tra i due impianti?"
Q_MH_EN = "Which control unit requires the highest pressure between the two plants?"


def _param_text(k: int) -> str:
    parts = []
    for n in range(8):
        line = (
            f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        body = "\n".join((*FILLER_LINES, line, *FILLER_LINES, *FILLER_LINES))
        parts.append(f"[[pagina {n}]]\n{body}\n")
    return "".join(parts)


def _param_line(text: str) -> str:
    return re.search(r"Il parametro P\d+ .*?nel 2023\.", text).group(0)


class MockExecutor:
    """Mock executor: verbatim quotes taken from the passage, zero model calls."""

    def __init__(self, with_429: bool = False, fail: bool = False, empty_mh: bool = False):
        self.calls: list[str] = []
        self.with_429, self.fail, self.empty_mh = with_429, fail, empty_mh

    def _response(self, c: dict) -> str:
        p = c["prompt"]
        lang = re.search(r"Lingua / language: (\w+)", p).group(1)
        if "--- Passage A" in p:
            a = _param_line(p.split("--- Passage A")[1])
            b = _param_line(p.split("--- Passage B")[1])
            dom = Q_MH_IT if lang == "it" else Q_MH_EN
            alt = Q_MH_EN if lang == "it" else Q_MH_IT
            obj = {"domande": [{"domanda": dom, "citazione_a": a, "citazione_b": b, "domanda_alt": alt}]}
            if self.empty_mh:  # no natural link between A and B: empty list, not an error
                obj = {"domande": []}
            if self.with_429:  # 429 inside output: not a quota error
                obj["nota"] = "valore 429"
        else:
            passage = p.split("--- BRANO / PASSAGE ---\n")[1]
            dom = Q_IT if lang == "it" else Q_EN
            alt = Q_EN if lang == "it" else Q_IT
            obj = {"domande": [{"domanda": dom, "citazione": _param_line(passage), "domanda_alt": alt}]}
        return "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"

    def __call__(self, tasks, outdir, max_parallel):
        res = {}
        for t in tasks:
            self.calls.append(t["id"])
            if self.fail:
                raise AssertionError(f"unexpected call: {t['id']}")
            res[t["id"]] = {
                "status": "ok",
                "output": self._response(t),
                "error": None,
                "usage": {"totalTokens": 1000, "input": 800, "output": 200, "cacheRead": 0, "reasoning": 0},
                "duration_s": 0.1,
            }
        return res


@pytest.fixture
def corpus(tmp_path, monkeypatch, runner):
    """Small corpus: train (with excluded and easy-control), dev it + en, sealed test (never read)."""
    extracted = tmp_path / "extracted"
    rows = [
        (IT_TRAIN, "train", "principale", "it", "Beta Industriale"),
        (EASY_CONTROL, "train", "controllo_facile", "en", "Beta Industriale"),
        (EXCLUDED, "train", "principale", "it", "Beta Industriale"),
        (IT_DEV, "dev", "principale", "it", "Beta Industriale"),
        (EN_DEV, "dev", "principale", "en", "Beta Industriale"),
        (SEALED_TEST, "test", "principale", "it", "Beta Industriale"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"])
        for i, (doc, split, role, lang, issuer) in enumerate(rows):
            dtype = "contratto" if role == "controllo_facile" else "scheda_tecnica_manuale"
            w.writerow([doc, split, role, dtype, lang, issuer, f"g-{i}", 8, "x.pdf"])
    for doc in (IT_TRAIN, EXCLUDED, IT_DEV, EN_DEV, SEALED_TEST, EASY_CONTROL):
        (extracted / doc).mkdir(parents=True)
        (extracted / doc / "text.txt").write_text(_param_text(k=len(doc)), encoding="utf-8")
    manifest = [
        {"doc_id": d, "emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023, "tipo": "scheda_tecnica_manuale"}
        for d in (IT_TRAIN, EXCLUDED, IT_DEV, EN_DEV, SEALED_TEST)
    ]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(
        json.dumps({"esclusi": {EXCLUDED: "senza testo"}}), encoding="utf-8"
    )
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(runner, "DOCUMENTS", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(runner, "EXCLUDED", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(runner, "EXTRACTED", extracted)
    monkeypatch.setattr(runner, "DEV_V1", tmp_path / "dev_v1_missing.jsonl")
    monkeypatch.setattr(runner, "OUT_ROOT", tmp_path / "synth-v2")

    def mock_pairs(doc, max_pairs, seed, *, passage_tokens=V2.PASSAGE_TOKENS, distance=V2.MULTIHOP_DISTANCE):
        # True selection is tested above; here return any two passages of the same document
        wins = synth.doc_windows(doc.doc_id, doc.text, window_tokens=passage_tokens)
        return [(wins[0], wins[-1], ("x", "y"))][:max_pairs] if len(wins) >= 2 else []

    monkeypatch.setattr(V2, "multihop_pairs", mock_pairs)
    return tmp_path


def _args(corpus, run, *extra, qtype="all", split="dev"):
    return [
        "run", "--split", split, "--type", qtype, "--run", run,
        "--out-root", str(corpus / "synth-v2"),
        "--window-tokens", "400", "--questions-per-window", "2",
        *extra,
    ]  # fmt: skip


def _run_dir(corpus, run):
    return corpus / "synth-v2" / f"dev-p4-luna-{run}"


def _questions(corpus, run):
    return synth._read_jsonl(_run_dir(corpus, run) / f"dev-p4-luna-{run}.jsonl")  # noqa: SLF001


def test_sealed_test_rejected_before_reading(corpus, runner, monkeypatch):
    def do_not_read(*a, **k):
        raise AssertionError("read a document before the test gate")

    monkeypatch.setattr(runner, "load_documents", do_not_read)
    out = str(corpus / "synth-v2")
    assert runner.main(["run", "--split", "test", "--type", "all", "--run", "t", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["rebuild", "--split", "test", "--type", "all", "--run", "t", "--out-root", out]) == 2
    assert runner.main(["estimate", "--split", "test", "--type", "all", "--run", "t", "--out-root", out]) == 2
    assert not (corpus / "synth-v2").exists()


def test_dev_disjoint_from_train(corpus, runner):
    rows = (corpus / "splits" / "documents.csv").read_text("utf-8")
    rows += f"{IT_DEV},train,principale,scheda_tecnica_manuale,it,Beta Industriale,g-x,8,x.pdf\n"
    (corpus / "splits" / "documents.csv").write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match="present in other splits"):
        runner.document_sets("dev")


def test_dev_and_train_documents_as_expected(corpus, runner):
    primary, others = runner.document_sets("dev")
    assert {r["doc_id"] for r in primary} == {IT_DEV, EN_DEV}
    assert {IT_TRAIN, EASY_CONTROL, SEALED_TEST} <= others
    primary_tr, others_tr = runner.document_sets("train")
    assert {r["doc_id"] for r in primary_tr} == {IT_TRAIN}  # no easy_control, no excluded
    assert {IT_DEV, EN_DEV} <= others_tr


def test_dry_run_does_not_call_or_write(corpus, runner, capsys):
    f = MockExecutor(fail=True)
    assert runner.main(_args(corpus, "dry", "--dry-run"), executor=f) == 0
    out = capsys.readouterr().out
    assert not f.calls
    assert "puntuale" in out and "tabella" in out and "multihop2" in out
    assert "no calls made" in out
    assert not (corpus / "synth-v2" / "dev-p4-luna-dry").exists()


def test_run_produces_questions_and_resumes_from_cache(corpus, runner):
    f = MockExecutor()
    assert runner.main(_args(corpus, "go", "--max-windows", "9", "--max-parallel", "4"), executor=f) == 0
    rdir = _run_dir(corpus, "go")
    questions = _questions(corpus, "go")
    assert questions, "no questions kept"
    assert all(q["qid"].startswith("v2-dev-") and q["prompt"] == "p4" and q["generator"] == "luna" for q in questions)
    assert {q["doc_id"] for q in questions} <= {IT_DEV, EN_DEV}
    assert {q["type"] for q in questions} <= set(V2.TYPES)
    assert (rdir / "run.json").is_file() and (rdir / "summary.json").is_file()
    summary = json.loads((rdir / "summary.json").read_text("utf-8"))
    assert set(summary["by_type"]) <= set(V2.TYPES)
    assert {"keep_rate", "rejection_reasons", "mean_lexical_overlap"} <= set(summary)
    before = [q["qid"] for q in questions]
    calls_before = len(f.calls)
    f2 = MockExecutor(fail=True)  # resume: everything from cache, zero calls
    assert runner.main(_args(corpus, "go", "--max-windows", "9", "--max-parallel", "4"), executor=f2) == 0
    assert not f2.calls and calls_before > 0
    assert [q["qid"] for q in _questions(corpus, "go")] == before


def test_quota_with_429_in_multihop_does_not_pause_run(corpus, runner):
    f = MockExecutor(with_429=True)
    assert runner.main(_args(corpus, "quota", "--max-windows", "9"), executor=f) == 0
    rdir = _run_dir(corpus, "quota")
    assert not (rdir / "lavoro" / "PAUSE.json").exists()
    cache_rows = (rdir / "lavoro" / "cache.jsonl").read_text("utf-8").splitlines()
    assert len(cache_rows) == len(f.calls)  # every response, multihop included, is cached


def test_changed_type_in_run_is_rejected(corpus, runner):
    assert runner.main(_args(corpus, "swap", "--max-windows", "3", qtype="puntuale"), executor=MockExecutor()) == 0
    assert runner.main(_args(corpus, "swap", "--max-windows", "3", qtype="all"), executor=MockExecutor(fail=True)) == 1


def test_rebuild_and_estimate_without_calls(corpus, runner):
    assert runner.main(_args(corpus, "reb", "--max-windows", "9"), executor=MockExecutor()) == 0
    before = _questions(corpus, "reb")
    base = ["--split", "dev", "--type", "all", "--run", "reb", "--out-root", str(corpus / "synth-v2")]
    reb_args = ["rebuild", *base, "--window-tokens", "400", "--questions-per-window", "2", "--max-windows", "9"]
    assert runner.main(reb_args) == 0
    assert _questions(corpus, "reb") == before
    assert runner.main(["estimate", *base, "--target", "100"]) == 0
    assert (_run_dir(corpus, "reb") / "estimate.json").is_file()


def test_max_parallel_out_of_bounds(corpus, runner):
    assert runner.main(_args(corpus, "par", "--dry-run", "--max-parallel", "60"), executor=MockExecutor(fail=True)) == 2
    assert runner.main(_args(corpus, "par", "--dry-run", "--max-parallel", "0"), executor=MockExecutor(fail=True)) == 2


def test_empty_list_in_runner_does_not_trip_breaker(runner, corpus):
    assert runner.validate_task("abc-1-2-3-4-mh_G", '{"domande": []}')
    assert runner.validate_task("abc-1-2-pun_G", '{"domande": []}')
    assert not runner.validate_task("abc-1-2-3-4-mh_G", "free text")


def test_multihop_with_empty_list_runs_without_pause(corpus, runner):
    f = MockExecutor(empty_mh=True)
    assert runner.main(_args(corpus, "empty", "--max-windows", "9", qtype="multihop2"), executor=f) == 0
    rdir = _run_dir(corpus, "empty")
    assert f.calls and not (rdir / "lavoro" / "PAUSE.json").exists()
    reg = [json.loads(r) for r in RR.Registry(RR._registry_path(rdir / "lavoro")).rows()] if False else RR.Registry(RR._registry_path(rdir / "lavoro")).rows()
    assert reg and all(r["valid"] for r in reg)  # empty list is a parseable output
    assert _questions(corpus, "empty") == []


# ----------------------------------------------------------------------------- p4t (training)

# Regression passages and context: hashes below were computed BEFORE introducing p4t. The p4 prompt must
# stay character-for-character identical (messages JSON with sort_keys, and full prompt as cache-keyed).
REG_PASSAGES = {
    "puntuale": [("", "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo. Altro testo.")],
    "tabella": [("", "Ricavi netti 1.234 1.100\nCosti operativi 500 480")],
    "multihop2": [
        ("Passage A (page 3)", "Il parametro P1 dell'impianto e' fissato a 101 kPa."),
        ("Passage B (page 9)", "Il limite P1 per il collaudo e' 120 kPa nel 2023."),
    ],
}
REG_CONTEXT = ["Capitolo 2", "Sezione 3.1"]
HASH_P4 = {  # key: qtype-lang-n_context -> (sha256 messages, sha256 prompt)
    "puntuale-it-0": ("f860cee528f7fccb2259d936ddbb1e5f552cd717c3fc455ae8a025e4ebd7a2f9", "5c08aaae63c1fe86ba9ee6b5bbff1c755c1f50de23fcfc0db28f8f8654603cd9"),
    "puntuale-it-2": ("dff1772cb3088deb45830b999cfd9c6238a21237a869cd734ae25dce85ae4d9e", "8169435d104d30a651a19b0c1c803dc78689b7d14ae53810f61b68eb8f3b3402"),
    "puntuale-en-0": ("108660870ef042d51109ce887504e297631e788f97928b3a7028ea384452abe4", "9085613c8ffd0341eeca7e4909118a5f7622f1820750032c2132f896b9c720cc"),
    "puntuale-en-2": ("be85405d6010f7a5e8c439e59efc32cc663dd98a228bf8056ff94a7e1de89534", "089f9f8449e4e96c8ca61e27efce106caebd8d337f61260a5796fdac5f2d2b2c"),
    "tabella-it-0": ("4c6e7ae31d2d7dc974561852f1c0999f63ea3f5d9d35e9e6b3f9673d69926487", "63665f216b0e0a777ae4cebd15d41a0c649bb4e30b905f889da0e3a0375aaf91"),
    "tabella-it-2": ("120e8a8ccd71c887921f68da49e6e3524ed2cb911b7c7570de7de0568368a28c", "09caec29f1e21b32375bebc15d4ff7091ec5a05a3bc3c3affafbe7b4e7b445a3"),
    "tabella-en-0": ("df36d1a082a396933de437cc4ec8be0610553bcb63fd7beaa704caf4079501c6", "a5d4d710dce194d075cf2474369915a14c185e68284edcf936558c8fec033ea0"),
    "tabella-en-2": ("584fdc490bc7cce9dd36d1414bee0bcc9e95a51d00d80deb2641b95ba2a443dd", "8a02f081ac1f232074c27f5ddd5adbc7f2fa58aa3f2f767420ed99819b8815ef"),
    "multihop2-it-0": ("49dded687cd8fa2d1df84f157261d2c3e00f83859b273d480c2e4fe297919808", "d927736f13178791ae62f3ec565d1b4e114913d088d220bfc2ba681bbd0ed96a"),
    "multihop2-it-2": ("f065f18257cfb4ce41ef38b595296868c499bc4d72e5d373b0086f8317735179", "3d3b9cb67b5148e07445c77f759d8b72d09ca9cfc1b3ef031b802f59722c7dad"),
    "multihop2-en-0": ("7489531c2107f4e1b8c2a4bb341ceada8487907fb20c41dbb5ae8dfbf4e8599b", "93fabbcee6ab1af0e6719f010b44803331cef8dcb8a28bfabf7b9be60e810192"),
    "multihop2-en-2": ("69fe9210e0ecef2e100d4389eadf94c7a19848b42a6fddfefe31829f464059f5", "6756efddbc934abea9ff07fcc1a7d0097c54a5f14d74a73bba64ee01bb351536"),
}  # fmt: skip


def _kw(qtype: str, lang: str, nctx: int) -> dict:
    return {
        "qtype": qtype,
        "lang": lang,
        "n": 3,
        "doc_type": "scheda_tecnica_manuale",
        "passages": REG_PASSAGES[qtype],
        "context": REG_CONTEXT[:nctx],
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _system(qtype: str, lang: str, prompt: str) -> str:
    return V2.build_p4_messages(**_kw(qtype, lang, 0), prompt=prompt)[0]["content"]


@pytest.mark.parametrize("key", sorted(HASH_P4))
def test_p4_unchanged_relative_to_pre_p4t(key):
    qtype, lang, nctx = key.split("-")
    kw = _kw(qtype, lang, int(nctx))
    msg = V2.build_p4_messages(**kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_P4[key][0]
    assert V2.build_p4_messages(**kw, prompt="p4") == msg  # default is p4
    assert _sha(V2.build_p4_prompt(**kw)) == HASH_P4[key][1]


def test_p4_record_carries_prompt():
    wa = synth.Window("abc", 0, 3000, (3, 3))
    base = {
        "run": "r", "split": "dev", "doc_id": "abc", "lang": "it", "qtype": "puntuale",
        "question": Q_OK, "question_alt": ALT_OK, "texts": [QUOTE_OK], "spans": [(10, 40)], "windows": [wa],
    }  # fmt: skip
    assert V2.p4_record(**base)["prompt"] == "p4"
    assert V2.p4_record(**base, prompt="p4t")["prompt"] == "p4t"


def test_unknown_prompt_rejected():
    with pytest.raises(ValueError, match="Unknown prompt"):
        V2.build_p4_messages(**_kw("puntuale", "it", 0), prompt="p5")
    with pytest.raises(ValueError, match="Unknown prompt"):
        V2.build_p4_prompt(**_kw("puntuale", "it", 0), prompt="p5")


@pytest.mark.parametrize("qtype", V2.TYPES)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_p4t_changes_only_system_message(qtype, lang):
    a = V2.build_p4_messages(**_kw(qtype, lang, 2), prompt="p4")
    b = V2.build_p4_messages(**_kw(qtype, lang, 2), prompt="p4t")
    assert a[1] == b[1]  # identical user message: type, language, context, and passages
    assert a[0]["content"] != b[0]["content"]
    assert [m["role"] for m in b] == ["system", "user"]


# Constraints from p4 that p4t must restate in different words: shared key phrases
COMMON_PHRASES = {
    "it": (
        "'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento'",
        "nome dell'emittente",
        "titolo del documento",
        "anno dell'edizione",
        "8-35 parole",
        "'?'",
        "carattere per carattere",
    ),
    "en": (
        "'the passage', 'the text', 'this section', 'above', 'below', 'this document'",
        "document title",
        "8-35 words",
        "'?'",
    ),
}
COPY_LIMIT_3 = {
    "it": {"p4": "3 parole consecutive", "p4t": "3 parole di fila"},
    "en": {"p4": "3 consecutive words", "p4t": "3 words in a row"},
}


@pytest.mark.parametrize("prompt", ["p4", "p4t"])
@pytest.mark.parametrize("qtype", V2.TYPES)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_p4_constraints_preserved_in_p4t(qtype, lang, prompt):
    s = _system(qtype, lang, prompt)
    for phrase in COMMON_PHRASES[lang]:
        assert phrase in s, phrase
    assert COPY_LIMIT_3[lang][prompt] in s  # copy limit: 3 words
    if qtype == "multihop2":
        assert ("'passaggio A', 'passaggio B'" if lang == "it" else "'passage A', 'passage B'") in s
    else:
        assert "passaggio A" not in s and "passage A" not in s
    for placeholder in ("{n}", "{minc}", "{maxc}", "{altra_lingua}"):
        assert placeholder not in s
    assert str(synth.MIN_QUOTE) in s and str(synth.MAX_QUOTE) in s
    keys = set(re.findall(r'"(\w+)":', s))  # JSON schema: identical output keys in p4 and p4t
    expected = {"domande", "domanda", "domanda_alt", "citazione_a", "citazione_b"} if qtype == "multihop2" else {"domande", "domanda", "domanda_alt", "citazione"}
    assert keys == expected


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + 4]) for i in range(len(w) - 3)}


def _rule_prose(system: str) -> str:
    """Numbered rules from (1) up to the JSON schema: the part rewritten in p4t."""
    return re.search(r"\(1\) .*?(?=Rispondi SOLO|Output ONLY)", system, re.S).group(0)


@pytest.mark.parametrize("qtype", V2.TYPES)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_p4t_wording_and_order_differ_from_p4(qtype, lang):
    p4 = _fourgrams(_rule_prose(_system(qtype, lang, "p4")))
    t = _fourgrams(_rule_prose(_system(qtype, lang, "p4t")))
    # 4-grams shared with p4 are only forbidden phrases, thresholds, and fixed constraint values.
    # Measured after rewrite: max 0.105 (en, multihop2); threshold 0.12.
    assert len(p4 & t) / len(t) < 0.12


def test_p4t_cache_key_differs_from_p4():
    p4 = V2.build_p4_prompt(**_kw("puntuale", "it", 2), prompt="p4")
    t = V2.build_p4_prompt(**_kw("puntuale", "it", 2), prompt="p4t")
    assert RR.cache_key(R.MODEL_LUNA, "low", p4) != RR.cache_key(R.MODEL_LUNA, "low", t)


# ------------------------------------------------------------------------ runner with --prompt p4t


def test_run_name_follows_prompt(runner):
    assert runner.run_name(argparse.Namespace(split="train", run="x", prompt="p4t")) == "train-p4t-luna-x"
    assert runner.run_name(argparse.Namespace(split="train", run="x", prompt="p4")) == "train-p4-luna-x"
    assert runner.run_name(argparse.Namespace(split="train", run="x", prompt=None)) == "train-p4-luna-x"


def test_disallowed_prompt_rejected_by_parser(corpus, runner):
    with pytest.raises(SystemExit):
        runner.main(_args(corpus, "x", "--prompt", "p5", "--dry-run"))


def test_dry_run_p4t_does_not_call_or_write(corpus, runner, capsys):
    f = MockExecutor(fail=True)
    assert runner.main(_args(corpus, "dry", "--dry-run", "--prompt", "p4t"), executor=f) == 0
    out = capsys.readouterr().out
    assert not f.calls and "prompt: p4t" in out and "no calls made" in out
    assert not (corpus / "synth-v2").exists()


def test_sealed_test_rejected_also_with_p4t(corpus, runner, monkeypatch):
    def do_not_read(*a, **k):
        raise AssertionError("read a document before the test gate")

    monkeypatch.setattr(runner, "load_documents", do_not_read)
    out = str(corpus / "synth-v2")
    base = ["--split", "test", "--type", "all", "--run", "t", "--out-root", out]
    assert runner.main(["run", *base, "--prompt", "p4t", "--dry-run"]) == 2
    assert runner.main(["rebuild", *base]) == 2
    assert runner.main(["estimate", *base, "--prompt", "p4t"]) == 2
    assert not (corpus / "synth-v2").exists()


def test_run_p4t_writes_to_p4t_dir(corpus, runner):
    f = MockExecutor()
    assert runner.main(_args(corpus, "go", "--max-windows", "9", "--max-parallel", "4", "--prompt", "p4t"), executor=f) == 0
    rdir = corpus / "synth-v2" / "dev-p4t-luna-go"
    assert not (corpus / "synth-v2" / "dev-p4-luna-go").exists()
    assert f.calls  # no response reused from p4 cache
    questions = synth._read_jsonl(rdir / "dev-p4t-luna-go.jsonl")  # noqa: SLF001
    assert questions and all(q["prompt"] == "p4t" and q["qid"].startswith("v2-dev-") for q in questions)
    assert json.loads((rdir / "run.json").read_text("utf-8"))["prompt"] == "p4t"
    attempts = synth._read_jsonl(rdir / "dev-p4t-luna-go.tentativi.jsonl")  # noqa: SLF001
    assert attempts and all(r["version"] == "p4t" for r in attempts)
    assert json.loads((rdir / "summary.json").read_text("utf-8"))["prompt"] == "p4t"


def test_rebuild_and_estimate_without_prompt_read_run(corpus, runner):
    assert runner.main(_args(corpus, "reb", "--max-windows", "9", "--prompt", "p4t"), executor=MockExecutor()) == 0
    rdir = corpus / "synth-v2" / "dev-p4t-luna-reb"
    before = synth._read_jsonl(rdir / "dev-p4t-luna-reb.jsonl")  # noqa: SLF001
    base = ["--split", "dev", "--type", "all", "--run", "reb", "--out-root", str(corpus / "synth-v2")]
    reb_args = ["--window-tokens", "400", "--questions-per-window", "2", "--max-windows", "9"]
    assert runner.main(["rebuild", *base, *reb_args]) == 0  # prompt comes from run.json, not p4 default
    assert synth._read_jsonl(rdir / "dev-p4t-luna-reb.jsonl") == before  # noqa: SLF001
    assert runner.main(["estimate", *base, "--target", "100"]) == 0
    assert (rdir / "estimate.json").is_file()
    assert not (corpus / "synth-v2" / "dev-p4-luna-reb").exists()


def test_run_in_both_p4_and_p4t_ambiguous_without_prompt(corpus, runner):
    for p in ("p4", "p4t"):
        assert runner.main(_args(corpus, "amb", "--max-windows", "9", "--prompt", p), executor=MockExecutor()) == 0
    base = ["--split", "dev", "--type", "all", "--run", "amb", "--out-root", str(corpus / "synth-v2")]
    assert runner.main(["estimate", *base]) == 1  # exists in both: requires --prompt
    assert runner.main(["estimate", *base, "--prompt", "p4t"]) == 0


def test_estimate_with_wrong_prompt_does_not_find_run(corpus, runner):
    assert runner.main(_args(corpus, "only", "--max-windows", "9", "--prompt", "p4t"), executor=MockExecutor()) == 0
    base = ["--split", "dev", "--type", "all", "--run", "only", "--out-root", str(corpus / "synth-v2")]
    assert runner.main(["estimate", *base, "--prompt", "p4"]) == 1


def test_run_json_without_prompt_defaults_to_p4(corpus, runner):
    assert runner.main(_args(corpus, "old", "--max-windows", "9"), executor=MockExecutor()) == 0
    info = corpus / "synth-v2" / "dev-p4-luna-old" / "run.json"
    data = json.loads(info.read_text("utf-8"))
    del data["prompt"]  # pre-p4t run: no prompt field
    info.write_text(json.dumps(data), encoding="utf-8")
    base = ["--split", "dev", "--type", "all", "--run", "old", "--out-root", str(corpus / "synth-v2")]
    reb_args = ["--window-tokens", "400", "--questions-per-window", "2", "--max-windows", "9"]
    assert runner.main(["rebuild", *base, *reb_args]) == 0
    assert runner.main(_args(corpus, "old", "--max-windows", "9"), executor=MockExecutor(fail=True)) == 0
