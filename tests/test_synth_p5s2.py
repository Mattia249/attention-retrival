# ruff: noqa: E501, F811
"""Prompt ``p5s2`` (internal slice, fix after pilot 1; docs/13 §4/§7): prompt text, deictic filter, table with header,
excluding windows from another run, minimum per form, and document coverage. All offline, mock responses.

``p5s`` remains reproducible: hashes of the 12 messages computed before p5s2 and byte-for-byte rebuild of pilot 1.
Fixtures and helpers are imported from ``test_synth_p5s.py``.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from cr.data import p5s_prompt as P5
from cr.data import synth
from cr.data import synth_v2 as V2
from test_synth_p5s import (  # noqa: F401  (fixtures reused via import)
    EN_DEV,
    IT_DEV,
    META,
    PASSAGE_EN,
    PASSAGE_IT,
    QUOTE_EN,
    QUOTE_IT,
    Mock5,
    _args5,
    _fourgrams,
    _reasons,
    _sha,
    _write_jsonl,
    corpus,
    runner,
    vv,
)

ROOT = Path(__file__).resolve().parents[1]
FORMS_TRIAL = ("--forms", "breve,richiesta,preambolo,lunga,coppia", "--max-windows", "6", "--quotas", "breve=2,richiesta=1,preambolo=1,lunga=1,coppia=1")

HASH_P5S = {  # p5s messages (json with sort_keys, full prompt): computed BEFORE introducing p5s2 (runs/.../_base_hash_p5s.py)
    "breve/it": ("3e6fe76187bb900d44c22e7bcb2e95cfc8cd15281b8f3637f2146c1d1358455e", "8784689cf88d6ba2d465db06bc163482b416f50a039d144fcb343456f9a937e5"),
    "breve/en": ("99e0e9da5d0cbb6d76d81b16a1dc73349bdf63b249207c2c542bfd5c0d255a57", "12ff6ac8205b19356222c80c1fda74597c7325cbb61e27689b85e834818c3c4e"),
    "richiesta/it": ("d14822f406b20c86dcb38f77d90f6e3aeaad9042bb8f0c34fc6554e050425896", "daade9b157f3c2279ffa9c5e7efd7dc7bcec057a7da7dc738de78dc89fdde213"),
    "richiesta/en": ("792434c17f12ec5cd741802760d4bae6a1d7d0879aa12d5627c8f8a1b301c374", "8604cb974e00552d8be4691220f19cb775f27ec38d6b7486128a83a032d4a89c"),
    "preambolo/it": ("3bffc2c9b6185c87a43ffbaa6de1269c84118ba95ea73bb7b8662bc6b1ed1b92", "c1eb07fd3a73e0a44421616da2d9213028cd6b947308ba9ba80a36db42594cb3"),
    "preambolo/en": ("42840e6f2ed08732b92517d7e36005d91423e88452dff192b9dc5460bb46dba7", "a24652788a203494dc15d318fd9beb36d79ec7fdd82f2df16cd0441233ca214e"),
    "lunga/it": ("56519d95d99e0f2ab900ee12e77616ac38e94c02a5224c81a59642b9c3c9dbdb", "0b388049f41cf95a4c5d33f4e1ecb4cd672de2d73ff370e4e2d52e9ccceaf10e"),
    "lunga/en": ("9f0581841c39546b135dcaf5f283f4eca6b73c324fabf4e553cb406ec06f87dc", "2eb741cd7ed40e73b5d7fdff6eb8cc59cb845d5fae6dcf4c540b842bdfdb9f41"),
    "tabella/it": ("0e375fda2eff2408358de6c623d716cb662ced149b19fcfd477bbba8ec86c9d2", "822a8b560501d9f4aacd70b994146ede54da195420d205a4029d02bfb06c7e40"),
    "tabella/en": ("b550a6f3174ab37499e1f9f3b72ee7b0bb1a30c27e31b561f635f21a0838c22f", "15a83f34471993752b9de1b8860d85268aed595cb5bec4ecb3d4d796489c788b"),
    "coppia/it": ("593088af3a1fbaee7fd369f926bd107de32140c2f135cf3763953bda867af1ae", "090b84a65647d9b1ab6df452f4486468ecdb8da871bd8fb8e52c9b3ec071c564"),
    "coppia/en": ("3accb8e64b73d06eed765d7e1bd5e24e2886ab827e2ccac0a34b21a2553dd9b5", "e68b38775bb971a1d62b4ca80a856ecc0e723cab90ccb32687acae919b04722a"),
}  # fmt: skip
SAMPLE_HEADER = "Voce 2023 2022"


@pytest.mark.parametrize("key", sorted(HASH_P5S))
def test_p5s_byte_for_byte_identical_before_p5s2(key):
    form, lg = key.split("/")
    kw = {"doc_type": "scheda_tecnica_manuale", "passages": [("", "Testo del brano.")], "context": ["Capitolo 2", "Sezione 4"]}
    qtype = V2.TYPE_BY_FORM[form]
    msg = V2.build_p4_messages(qtype, lg, 3, prompt="p5s", form=form, meta=META, **kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_P5S[key][0]
    assert _sha(V2.build_p4_prompt(qtype, lg, 3, prompt="p5s", form=form, meta=META, **kw)) == HASH_P5S[key][1]
    # Passing a header to p5s changes nothing (p5s does not include it)
    assert V2.build_p4_messages(qtype, lg, 3, prompt="p5s", form=form, meta=META, header=SAMPLE_HEADER, **kw) == msg


def _msg2(form: str, lang: str, passage: str = "Testo.", header: str | None = SAMPLE_HEADER) -> list[dict]:
    return V2.build_p4_messages(
        V2.TYPE_BY_FORM[form], lang, 3, doc_type="x", passages=[("", passage)], prompt="p5s2", form=form, meta=META, header=header
    )


def _system2(form: str, lang: str) -> str:
    return _msg2(form, lang)[0]["content"]


def test_p5s2_is_separate_version_unknown_to_p5s_p4_p4t():
    assert V2.PROMPT_SLICE2 == "p5s2" and V2.SLICE_PROMPTS == ("p5s", "p5s2") and "p5s2" in V2.ALLOWED_PROMPTS
    assert "p5s2" not in V2.TYPED_PROMPTS
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "t")], prompt="p5s2")  # p5s2 requires form
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "t")], prompt="p4", form="breve")
    with pytest.raises(ValueError):
        P5.system_template("breve", "it", "p5s3")
    assert P5.system_template("breve", "it") == P5.system_template("breve", "it", "p5s")  # default unchanged
    for form in V2.FORMS:
        for lg in ("it", "en"):
            assert P5.system_template(form, lg, "p5s2") != P5.system_template(form, lg, "p5s")


@pytest.mark.parametrize("form", V2.FORMS)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_prompt_p5s2_no_placeholders_translation_or_external_benchmarks(form, lang):
    s = _system2(form, lang)
    assert not re.findall(r"\{(?:n|minc|maxc|pmin|pmax|altra_lingua)\}", s)
    assert "domanda_alt" not in s and "tradott" not in s.lower() and "translated" not in s
    for forbidden in ("LegalBench", "CUAD", "QASPER", "FinanceBench"):
        assert forbidden not in s
    assert ("italiano" in s) == (lang == "it") and ("(English)" in s) == (lang == "en")


@pytest.mark.parametrize("form", V2.FORMS)
def test_prompt_p5s2_common_fixes_in_italian(form):
    """Consecutive-line quotes, extraction-shuffle warning, no unanchored 'indicato/nominato/citato/menzionato'."""
    s = _system2(form, "it")
    assert "estrazione automatica" in s and "saltare" in s and '{"domande": []}' in s
    assert "CONSECUTIVE" in s or form == "tabella" and "consecutive" in s
    for word in ("indicat", "nominat", "citat", "menzionat"):
        assert word in s


@pytest.mark.parametrize("form", V2.FORMS)
def test_prompt_p5s2_common_fixes_in_english(form):
    s = _system2(form, "en")
    assert "automatic extraction" in s and "shuffled" in s and "skip" in s and '{"domande": []}' in s
    assert "CONSECUTIVE" in s or form == "tabella" and "consecutive" in s
    for word in ("named", "mentioned", "indicated", "cited"):
        assert word in s


@pytest.mark.parametrize("lang", ["it", "en"])
def test_prompt_p5s2_preambolo_min_45_words_and_prose_for_non_table_forms(lang):
    pre = _system2("preambolo", lang)
    assert "45" in pre and "55-75" in pre and "30" in pre and ("conta le parole" in pre or "count the words" in pre)
    assert "90" in pre
    assert V2.FORM_SPECS["preambolo"]["words"] == (40, 90)  # filter and spec unchanged
    for form in ("breve", "richiesta", "preambolo", "coppia"):
        s = _system2(form, lang)
        assert ("prosa" in s and "riga di tabella" in s) if lang == "it" else ("prose" in s and "table row" in s)
    assert "prosa" not in _system2("tabella", "it") and "prosa" not in _system2("lunga", "it")


@pytest.mark.parametrize("lang", ["it", "en"])
def test_prompt_p5s2_tabella_mentions_header_and_includes_it_in_user_message(lang):
    s = _system2("tabella", lang)
    assert ("INTESTAZIONE DI COLONNA" in s) if lang == "it" else ("COLUMN HEADER" in s)
    assert ("non è il nome del documento" in s) if lang == "it" else ("not the name of the document" in s)
    user = _msg2("tabella", lang, passage="Riga 1 100 200")[1]["content"]
    assert f"\n{SAMPLE_HEADER}\n" in user and "INTESTAZIONE DI COLONNA DELLA TABELLA" in user
    assert user.index(SAMPLE_HEADER) < user.index("--- BRANO / PASSAGE ---") and "Riga 1 100 200" in user
    # Other forms omit the header; p5s2 tabella without header is an error
    assert SAMPLE_HEADER not in _msg2("breve", lang)[1]["content"]
    with pytest.raises(ValueError, match="header"):
        _msg2("tabella", lang, header=None)
    with pytest.raises(ValueError, match="header"):
        _msg2("tabella", lang, header="   ")
    assert "Acmeitalia" not in user  # issuer and title stay only in coppia


@pytest.mark.parametrize("form", V2.FORMS)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_p5s2_wording_differs_from_p4_and_p4t(form, lang):
    p5 = _fourgrams(_system2(form, lang))
    qtype = V2.TYPE_BY_FORM[form]
    for prompt in ("p4", "p4t"):
        other = _fourgrams(V2.build_p4_messages(qtype, lang, 3, doc_type="x", passages=[("", "t")], prompt=prompt)[0]["content"])
        assert len(p5 & other) / len(p5) < 0.12, (form, lang, prompt)


@pytest.mark.parametrize("form", V2.FORMS)
def test_prompt_p5s2_carries_form_parameters(form):
    spec = V2.FORM_SPECS[form]
    s = _system2(form, "it")
    lo, hi = spec["words"]
    assert f"{lo}-{hi} parole" in s or f"{lo} a {hi} parole" in s or (form == "preambolo" and f"{hi} al più" in s)
    assert f"da {spec['quote'][0]} a {spec['quote'][1]} caratteri" in s or form == "lunga"


# ------------------------------------------------------------------------------- deictics (p5s2 only)

DEICTICS = [
    "How many plant-based treatment facilities are operated by the two named utilities, and what roles do they serve?",
    "Quale quota degli stabilimenti di produzione del cemento aveva ottenuto la certificazione ambientale indicata?",
    "Quali sono le due società nominate nel contratto?",
    "What is the maximum current specified?",
    "Che ruolo hanno i suddetti servizi?",
    "Which of the two mentioned companies reduced emissions?",
    "Quale dei due enti citati ha sede a Milano?",
]
ALLOWED = [
    "What current is specified for the safety input?",
    "Quale tensione è indicata per l'ingresso di sicurezza?",
    "Which two utilities supply the plant?",
    "Quante sono le due società controllate dal gruppo?",
    "What is the voltage specified for the latch release input?",
    "Quale limite prevede la certificazione indicata dal Regolamento UE 2019/2088?",
    "Which body issues the standard named ISO 9001?",
    "Quale è la tensione che viene indicata per il modulo?",
    "Which value is stated in the datasheet for the current?",
    "What does the manufacturer mention about the cooling system?",
    "Quale ente è stato nominato presidente del comitato?",
    "Which pay elements apply to the named executive officers?",
    "Quali cariche compongono il comitato etico nominato nel 2019?",
    "What share of members holds digital skills according to the skills matrix mentioned in the Q4 2025 update?",
]


@pytest.mark.parametrize("q", DEICTICS)
def test_deictic_p5s2_catches_references(q):
    assert V2.deictic_ref_p5s2(q)


@pytest.mark.parametrize("q", ALLOWED)
def test_deictic_p5s2_allows_legitimate_questions(q):
    assert V2.deictic_ref_p5s2(q) is None


def test_deictic_triggers_only_with_p5s2_as_separate_reason():
    q = "How many treatment facilities are operated by the two named utilities in the plant network overall?"
    p5 = _reasons("breve", q, QUOTE_EN, lang="en", passage=PASSAGE_EN)
    p52 = V2.rejection_reasons_p4(q, [QUOTE_EN], "en", qtype="puntuale", form="breve", meta=META, passage=PASSAGE_EN, spans=None, prompt="p5s2")
    assert "deictic_ref" not in p5 and "deictic_ref" in p52
    assert [x for x in p52 if x != "deictic_ref"] == p5  # nothing else changes
    # Allowed opening does not exempt: "le due società nominate" remains a deictic after "Trova il passaggio che"
    req = "Trova il passaggio che indica le due società nominate dal contratto di fornitura"
    assert "deictic_ref" in V2.rejection_reasons_p4(req, [QUOTE_IT], "it", qtype="puntuale", form="richiesta", meta=META, passage=PASSAGE_IT, spans=None, prompt="p5s2")
    # p4 and p4t (without form) do not run the filter regardless of prompt
    kw = {"qtype": "puntuale", "meta": META, "passage": PASSAGE_IT, "spans": None, "question_alt": "x"}
    assert V2.rejection_reasons_p4(DEICTICS[1], [QUOTE_IT], "it", **kw) == V2.rejection_reasons_p4(DEICTICS[1], [QUOTE_IT], "it", prompt="p5s2", **kw)


# ------------------------------------------------------------------------ table with header (p5s2)

HEADER = "Voce 2023 2022"


def _table_doc(rows_in: int = 4, rows_without_header: int = 0):
    """Mock document: one window with ``rows_in`` table rows (header ``Voce 2023 2022``) and surrounding prose."""
    prose = "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto di fornitura.\n" * 2
    text = prose + HEADER + "\n"
    h = (len(prose), len(prose) + len(HEADER))
    rows, headers = [], {}
    for i in range(rows_in):
        row = f"Ricavi voce {i} {100 + i} {90 + i}"
        a = len(text)
        text += row + "\n"
        rows.append((a, a + len(row)))
        headers[(a, a + len(row))] = h
    for i in range(rows_without_header):
        row = f"Altro dato {i} 5 6"
        a = len(text)
        text += row + "\n"
        rows.append((a, a + len(row)))
    text += prose
    d = synth.SynthDoc(doc_id="dtab", text=text, meta=dict(META), lang="it", table_rows=rows, headers=headers)
    return d, synth.Window("dtab", 0, len(text), (3, 3)), h


def test_main_table_requires_rows_with_known_valid_header(runner):
    d, f, h = _table_doc(4)
    span, text, n, frac = runner.main_table(d, f)
    assert span == h and text == HEADER and n == 4 and 0.05 < frac < 0.5
    d2, f2, _ = _table_doc(0, rows_without_header=5)  # rows without header (unrecognized table): no table
    assert runner.main_table(d2, f2) is None
    d3, f3, _ = _table_doc(4, rows_without_header=3)  # headerless rows ignored: 4 valid rows remain
    assert runner.main_table(d3, f3)[2] == 4
    d4, f4, _ = _table_doc(4)  # header insufficient to interpret two-digit rows (no years or units)
    d4.text = d4.text.replace(HEADER, "Voce      ", 1)
    assert runner.main_table(d4, f4) is None


def test_main_table_rejects_long_headers_and_prose_tables(runner):
    d, f, _ = _table_doc(5)
    assert runner.main_table(d, f) is not None
    # Header longer than HEADER_MAX_CHARS (usually prose: first row of a text "table")
    d2, f2, h2 = _table_doc(5)
    d2.headers = {r: (h2[0], h2[0] + runner.HEADER_MAX_CHARS + 1) for r in d2.table_rows}
    d2.text = d2.text[: h2[0]] + "Voce 2023 2022 " + "y" * runner.HEADER_MAX_CHARS + d2.text[h2[0] + runner.HEADER_MAX_CHARS + 1 :]
    assert runner.main_table(d2, f2) is None
    # > 40% of valid rows without digits: prose table, rejected (3 of 5 with digits = 60% passes)
    d3, f3, _ = _table_doc(5)
    no_digits = [d3.table_rows[i] for i in (3, 4)]
    for a, b in no_digits:
        d3.text = d3.text[:a] + re.sub(r"\d", "x", d3.text[a:b]) + d3.text[b:]
    assert runner.main_table(d3, f3)[2] == 5
    a, b = d3.table_rows[2]
    d3.text = d3.text[:a] + re.sub(r"\d", "x", d3.text[a:b]) + d3.text[b:]
    assert runner.main_table(d3, f3) is None


def test_pool_p5s2_assigns_tabella_only_to_windows_with_three_valid_rows(corpus, runner, monkeypatch):
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    p3 = d.text.index("[[pagina 3]]")
    row3 = d.text.index("Il parametro P3")
    rows = [(row3 + 100 * i, row3 + 100 * i + 90) for i in range(4)]  # 360 chars out of ~1100 in window
    headers = {r: (p3 + 1, p3 + 15) for r in rows}
    monkeypatch.setattr(runner, "complete_tables", lambda x: (setattr(x, "table_rows", list(rows)), setattr(x, "headers", dict(headers))))
    monkeypatch.setattr(runner, "_header", lambda dd, span: headers.get(tuple(span)))
    monkeypatch.setattr(runner.synth, "eval_header", lambda ht, r: [])
    monkeypatch.setattr(runner, "TABLE_DIGITS_MIN", 0.0)  # mock rows have no digits: digit rule tested above
    _, cand_v1, _ = runner.doc_pool(d, 400, [])
    c2, cand_v2, _ = runner.doc_pool(d, 400, [], p5s2=True)
    assert len(cand_v1["tabella"]) == 1  # p5s: one touching row suffices (unchanged)
    assert len(cand_v2["tabella"]) == 1 and c2["details"][cand_v2["tabella"][0].start]["table"][2] == 4
    assert set(c2["details"]) == {f.start for f in cand_v2["breve"]}
    headers2 = {rows[0]: (p3 + 1, p3 + 15)}  # only one row with header: no longer a table window
    monkeypatch.setattr(runner, "_header", lambda dd, span: headers2.get(tuple(span)))
    assert runner.doc_pool(d, 400, [], p5s2=True)[1]["tabella"] == []


def test_evaluate_p5s_tabella_p5s2_requires_row_under_given_header(runner):
    d, f, h = _table_doc(4)
    row = d.text[d.table_rows[1][0] : d.table_rows[1][1]]
    v = runner.Entry("tabella", d, [f], False, "tabella")
    v.header_span, v.header_text = h, HEADER
    c = {"question": "Quanto valevano i ricavi della voce 1 nel 2023 secondo la colonna dei valori correnti?", "question_alt": None, "quotes": [row]}
    recs, rejs = runner._evaluate_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert len(recs) == 1 and not rejs and recs[0]["prompt"] == "p5s2" and recs[0]["header_text"] == HEADER
    assert recs[0]["answer_char_spans"][1] == list(h)
    v.header_span = (0, 5)  # given header differs from row's header: dedicated rejection (p5s2 only)
    recs, rejs = runner._evaluate_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert not recs and "table_differs_from_hint" in rejs[0]["reasons"]
    recs, _ = runner._evaluate_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s")  # noqa: SLF001
    assert len(recs) == 1 and recs[0]["prompt"] == "p5s"  # p5s does not check
    d0, f0, _ = _table_doc(0, rows_without_header=3)  # headerless row: "missing_header", as before
    v0 = runner.Entry("tabella", d0, [f0], False, "tabella")
    row0 = d0.text[d0.table_rows[0][0] : d0.table_rows[0][1]]
    _, sc0 = runner._evaluate_p5s(v0, {**c, "quotes": [row0]}, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert "missing_header" in sc0[0]["reasons"]


def test_prepare_prompt_p5s2_tabella_includes_header_and_p5s_omits_it(corpus, runner):
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    f = synth.doc_windows(d.doc_id, d.text, window_tokens=400)[0]
    v = runner.Entry("tabella", d, [f], False, "tabella")
    v.header_span, v.header_text = (0, 10), "Voce 2023 2022"
    runner.prepare_prompt(v, 1, "p5s2")
    assert "TABLE COLUMN HEADER" in v.prompt and "\nVoce 2023 2022\n" in v.prompt
    runner.prepare_prompt(v, 1, "p5s")
    assert "TABLE COLUMN HEADER" not in v.prompt and "Voce 2023 2022" not in v.prompt
    v.header_text = None
    with pytest.raises(ValueError, match="header"):
        runner.prepare_prompt(v, 1, "p5s2")


# --------------------------------------------------------------------- windows from another run (p5s2)


def _attempts(root: Path, name: str, wids: list[str]) -> Path:
    rdir = root / f"fetta-sviluppo-p5s-luna-{name}"
    rdir.mkdir(parents=True)
    _write_jsonl(rdir / f"fetta-sviluppo-p5s-luna-{name}.tentativi.jsonl", [{"wid": w, "form": "breve"} for w in wids])
    return rdir


def test_windows_from_run_reads_wids_by_name_dir_or_file(runner, tmp_path):
    rdir = _attempts(tmp_path, "pilota1", [f"{IT_DEV}-100-200-brv_G", f"{IT_DEV}-300-400-tbl_G", f"{EN_DEV}-0-50-cop_G"])
    esc, sources = runner.windows_from_run(["pilota1"], "sviluppo", tmp_path)
    assert esc == {IT_DEV: [(100, 200), (300, 400)], EN_DEV: [(0, 50)]} and sources[0]["windows"] == 3
    assert runner.windows_from_run([str(rdir)], "sviluppo", tmp_path)[0] == esc
    assert runner.windows_from_run([str(next(rdir.glob("*.tentativi.jsonl")))], "sviluppo", tmp_path)[0] == esc
    with pytest.raises(FileNotFoundError):
        runner.windows_from_run(["nonexistent"], "sviluppo", tmp_path)
    _write_jsonl(tmp_path / "x.tentativi.jsonl", [{"wid": "bad-format"}])
    with pytest.raises(ValueError):
        runner.windows_from_run([str(tmp_path / "x.tentativi.jsonl")], "sviluppo", tmp_path)
    assert runner.excluded_windows_fingerprint(esc) == runner.excluded_windows_fingerprint({EN_DEV: [(0, 50)], IT_DEV: [(300, 400), (100, 200)]})
    assert runner.excluded_windows_fingerprint(esc) != runner.excluded_windows_fingerprint({IT_DEV: [(100, 200)]})


def test_pool_excludes_run_windows_even_on_single_char_and_counts_separately(corpus, runner):
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    wins = synth.doc_windows(d.doc_id, d.text, window_tokens=400)
    c0, _, free0 = runner.doc_pool(d, 400, [], p5s2=True)
    f1, f2 = wins[1], wins[2]
    # f1 touched by run on 1 char; f2 touched by both gold and run (counted as gold, not twice)
    c, cand, free = runner.doc_pool(d, 400, [(f2.start, f2.start + 1)], p5s2=True, run_windows=[(f1.end - 1, f1.end + 5), (f2.start, f2.end)])
    assert c["excluded_gold"] == 1 and c["excluded_run"] == 1
    assert len(cand["breve"]) == len(wins) and len(free["breve"]) == len(wins) - 2
    assert f1.start not in {x.start for x in free["breve"]} and f2.start not in {x.start for x in free["lunga"]}
    assert "excluded_run" not in runner.doc_pool(d, 400, [])[0]  # p5s: no new count
    assert c0["excluded_run"] == 0 and len(free0["breve"]) == len(wins)


# ---------------------------------------------------------------------------- minimum and coverage (p5s2)


def test_allocate_with_min_keeps_total_and_surplus_pays(runner):
    weights = {"breve": 25, "richiesta": 15, "preambolo": 20, "lunga": 15, "tabella": 15, "coppia": 10}
    ok = runner.allocate_with_min(200, weights, 20, dict.fromkeys(weights, 500))
    assert ok == runner.allocate(200, weights) and min(ok.values()) == 20 and sum(ok.values()) == 200
    r = runner.allocate_with_min(150, weights, 20, dict.fromkeys(weights, 500))
    assert sum(r.values()) == 150 and min(r.values()) >= 20 and r["coppia"] == 20 and r["breve"] <= 38
    r2 = runner.allocate_with_min(120, weights, 20, {**dict.fromkeys(weights, 500), "tabella": 5})  # fewer free than min: floor is available
    assert sum(r2.values()) == 120 and r2["coppia"] >= 20 and r2["tabella"] >= 5
    assert runner.allocate_with_min(150, weights, 0, dict.fromkeys(weights, 1)) == runner.allocate(150, weights)
    with pytest.raises(ValueError):
        runner.allocate_with_min(50, weights, 20, dict.fromkeys(weights, 500))


def _free(spec: dict[str, dict[str, int]]) -> dict[str, dict[str, list]]:
    """``spec``: doc -> form -> n free windows (synthetic 100-char windows)."""
    return {
        doc: {f: [synth.Window(doc, i * 100, i * 100 + 100, (1, 1)) for i in range(per_form.get(f, 0))] for f in V2.FORMS}
        for doc, per_form in spec.items()
    }


def test_coverage_every_doc_with_windows_appears_and_totals_match(runner):
    spec = {f"d{i}": dict.fromkeys(V2.FORMS, 12 if i < 3 else 2) for i in range(10)}  # 3 rich docs, 7 poor docs
    requests = {"breve": 10, "richiesta": 5, "preambolo": 6, "lunga": 5, "tabella": 5, "coppia": 4}
    chosen = runner.assign_by_coverage(list(V2.FORMS), requests, _free(spec), 0, {})
    assert {f: len(x) for f, x in chosen.items()} == requests
    all_assigned = [(d, f.start) for x in chosen.values() for d, f in x]
    assert len(all_assigned) == len(set(all_assigned)) == 35  # one window serves ONE form
    assert {d for d, _ in all_assigned} == set(spec)  # all 10 appear, even though 3 rich docs would suffice
    assert len({d for d, _ in chosen["tabella"]}) == 5 and len({d for d, _ in chosen["coppia"]}) == 4  # each pick goes to a different doc
    assert runner.assign_by_coverage(list(V2.FORMS), requests, _free(spec), 0, {}) == chosen  # deterministic
    other = runner.assign_by_coverage(list(V2.FORMS), requests, _free(spec), 1, {})
    assert other != chosen and {f: len(x) for f, x in other.items()} == requests  # seed changes order, not counts


def test_coverage_exhausted_forms_and_docs_without_windows(runner):
    spec = {"a": {"tabella": 4, "breve": 8}, "b": {"breve": 4}, "c": {}}
    chosen = runner.assign_by_coverage(["breve", "tabella"], {"breve": 5, "tabella": 6}, _free(spec), 0, {})
    assert len(chosen["tabella"]) == 4 and {d for d, _ in chosen["tabella"]} == {"a"}  # exhausted: returns fewer without error
    assert len(chosen["breve"]) == 5 and sum(1 for d, _ in chosen["breve"] if d == "b") == 4  # 'b' (0 windows) first, then 'a' (4 taken by tabella)
    assert "c" not in {d for x in chosen.values() for d, _ in x}


def test_coverage_prefers_windows_with_less_table_for_non_table_forms(runner):
    spec = {"a": dict.fromkeys(V2.FORMS, 10)}
    fractions = {("a", i * 100): (0.9 if i < 5 else 0.05) for i in range(10)}  # first 5 windows are mostly table
    chosen = runner.assign_by_coverage(["breve"], {"breve": 5}, _free(spec), 0, fractions)
    assert all(fractions[(d, f.start)] <= 0.1 for d, f in chosen["breve"])  # prose first
    chosen2 = runner.assign_by_coverage(["breve"], {"breve": 8}, _free(spec), 0, fractions)  # preference, not exclusion
    assert len(chosen2["breve"]) == 8 and sum(1 for d, f in chosen2["breve"] if fractions[(d, f.start)] > 0.5) == 3


# ----------------------------------------------------------------------------- full p5s2 run


def _args52(corpus, run, *extra, slice_name="sviluppo", cmd="run"):
    return [
        cmd, "--prompt", "p5s2", "--slice", slice_name, "--run", run, "--out-root", str(corpus / "synth-v2"),
        "--window-tokens", "400", "--questions-per-window", "1", *extra,
    ]  # fmt: skip


def _dir52(corpus, run, slice_name="sviluppo"):
    return corpus / "synth-v2" / f"fetta-{slice_name}-p5s2-luna-{run}"


def _mock_pilota1(corpus, runner, k=2):
    """A mock ``pilota1`` slice run with the first k windows of IT_DEV (attempt IDs only)."""
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    wins = synth.doc_windows(d.doc_id, d.text, window_tokens=400)[:k]
    _attempts(corpus / "synth-v2", "pilota1", [f"{IT_DEV}-{f.start}-{f.end}-brv_G" for f in wins])
    return wins


def test_run_p5s2_writes_to_p5s2_dir_with_p5s2_records_and_skips_pilota1(corpus, runner, vv):
    wins = _mock_pilota1(corpus, runner, k=2)
    f = Mock5()
    args = _args52(corpus, "pilota2", "--exclude-windows-run", "pilota1", "--forms", "breve,richiesta", "--max-windows", "4", "--min-per-form", "1")
    assert runner.main(args, executor=f) == 0
    rdir = _dir52(corpus, "pilota2")
    assert rdir.is_dir() and not (corpus / "synth-v2" / "fetta-sviluppo-p5s-luna-pilota2").exists()
    qs = synth._read_jsonl(rdir / "fetta-sviluppo-p5s2-luna-pilota2.jsonl")  # noqa: SLF001
    assert qs and {q["prompt"] for q in qs} == {"p5s2"} and {q["fetta"] for q in qs} == {"sviluppo"}
    assert all("question_alt" not in q for q in qs)
    assert {tuple(q["finestra"]) for q in qs}.isdisjoint({(x.start, x.end) for x in wins})  # different windows from pilot 1
    assert len(f.calls) == 4
    summary = json.loads((rdir / "summary.json").read_text("utf-8"))
    assert summary["prompt"] == "p5s2" and summary["selection"]["windows"]["excluded_run"] == 2
    assert summary["selection"]["excluded_run_windows"]["windows"] == 2 and "by_doc" in summary["selection"]
    lock = json.loads((rdir / "run.json").read_text("utf-8"))
    assert lock["prompt"] == "p5s2" and lock["min_per_form"] == 1 and len(lock["exclude_windows"]) == 64
    assert len(vv.read_questions([rdir / "fetta-sviluppo-p5s2-luna-pilota2.jsonl"])) == len(qs)  # validation reads p5s2 like p5s


def test_p5s2_lock_blocks_min_and_excluded_windows_and_p5s_omits_them(corpus, runner):
    _mock_pilota1(corpus, runner, k=2)
    base = ("--forms", "breve,richiesta", "--max-windows", "2")
    assert runner.main(_args52(corpus, "l", *base, "--exclude-windows-run", "pilota1"), executor=Mock5()) == 0
    assert runner.main(_args52(corpus, "l", *base, "--exclude-windows-run", "pilota1"), executor=Mock5(fail=True)) == 0  # all cached
    assert runner.main(_args52(corpus, "l", *base, "--exclude-windows-run", "pilota1", "--min-per-form", "1"), executor=Mock5(fail=True)) == 1
    assert runner.main(_args52(corpus, "l", *base), executor=Mock5(fail=True)) == 1  # without excluded windows: different selection
    a = runner.build_parser().parse_args(["run", "--run", "z", "--prompt", "p5s", "--slice", "sviluppo"])
    assert not set(runner.P5S2_KEYS) & set(runner.locked_params(a, ["puntuale"]))  # p5s lock matches pilot 1


def test_p5s2_options_rejected_with_other_prompts(corpus, runner, capsys):
    out = str(corpus / "synth-v2")
    for prompt in ("p5s", "p4", "p4t"):
        extra = ["--slice", "sviluppo"] if prompt == "p5s" else []
        assert runner.main(["run", "--prompt", prompt, *extra, "--run", "x", "--out-root", out, "--min-per-form", "5", "--dry-run"]) == 2
        assert runner.main(["run", "--prompt", prompt, *extra, "--run", "x", "--out-root", out, "--exclude-windows-run", "pilota1", "--dry-run"]) == 2
    assert runner.main(_args52(corpus, "x", "--min-per-form", "-1", "--dry-run")) == 2
    assert runner.main(["run", "--prompt", "p5s2", "--run", "x", "--out-root", out, "--dry-run"]) == 2  # p5s2 without slice
    capsys.readouterr()


def test_prompt_resolution_and_run_name_p5s2(runner):
    for prompt in ("p5s2", "p5s"):
        a = runner.build_parser().parse_args(["rebuild", "--run", "z", "--prompt", prompt, "--slice", "sviluppo"])
        a.split = "dev"
        runner.resolve_prompt(a)
        assert a.prompt == prompt and runner.run_name(a) == f"fetta-sviluppo-{prompt}-luna-z"


def test_dry_run_p5s2_reports_forms_docs_excluded_and_coverage(corpus, runner, capsys):
    _mock_pilota1(corpus, runner, k=2)
    f = Mock5(fail=True)
    args = _args52(corpus, "d", "--exclude-windows-run", "pilota1", "--min-per-form", "1", "--dry-run", "--forms", "breve,richiesta,coppia", "--max-windows", "5")
    assert runner.main(args, executor=f) == 0
    out = capsys.readouterr().out
    assert f.calls == [] and not _dir52(corpus, "d").exists()
    assert "prompt p5s2" in out and "EXCLUDED (prior run overlap): 2" in out
    assert "coverage per doc" in out and IT_DEV[:10] in out and "documents with at least one window: 1/1" in out
    assert "brv" in out and "ric" in out and "cop" in out


def test_p5s_dry_run_omits_p5s2_sections(corpus, runner, capsys):
    assert runner.main(_args5(corpus, "d", "--dry-run", *FORMS_TRIAL)) == 0
    out = capsys.readouterr().out
    assert "coverage per doc" not in out and "prior run overlap" not in out and "prompt p5s" in out


# --------------------------------------------------------- regression: p5s rebuilds pilot 1 identically

PILOTA1 = ROOT / "data" / "synth-v2" / "fetta-sviluppo-p5s-luna-pilota1"


@pytest.mark.skipif(not (PILOTA1 / "lavoro" / "cache.jsonl").is_file(), reason="pilot 1 data not present")
def test_p5s_rebuilds_pilot1_byte_for_byte(runner, tmp_path):
    """Entire p5s pipeline (windows, prompts, filters) is unchanged: pilot 1 cache rebuilds with zero missing."""
    root = tmp_path / "synth-v2"
    shutil.copytree(PILOTA1, root / PILOTA1.name)
    code = runner.main(["rebuild", "--prompt", "p5s", "--slice", "sviluppo", "--run", "pilota1", "--out-root", str(root)])
    assert code == 0
    assert (root / PILOTA1.name / "fetta-sviluppo-p5s-luna-pilota1.jsonl").read_bytes() == (
        PILOTA1 / "fetta-sviluppo-p5s-luna-pilota1.jsonl"
    ).read_bytes()
    rebuilt_log = [json.loads(line) for line in (root / PILOTA1.name / "fetta-sviluppo-p5s-luna-pilota1.tentativi.jsonl").read_text("utf-8").splitlines() if line.strip()]
    orig_log = [json.loads(line) for line in (PILOTA1 / "fetta-sviluppo-p5s-luna-pilota1.tentativi.jsonl").read_text("utf-8").splitlines() if line.strip()]
    assert len(rebuilt_log) == len(orig_log)
    assert [r["accepted"] for r in rebuilt_log] == [r["accettate"] for r in orig_log]
    assert [r["proposed"] for r in rebuilt_log] == [r["proposte"] for r in orig_log]
    summary = json.loads((root / PILOTA1.name / "summary.json").read_text("utf-8"))
    assert summary["missing_windows"] == 0 and summary["accepted"] == 171
