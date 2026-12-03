# ruff: noqa: E501
"""Prompt ``p5s`` (internal slice, docs/13): forms, filters, runner with ``--slice``, and validation. All offline, mock responses.

Includes ``p4`` and ``p4t`` regression: SHA-256 hashes below were computed BEFORE introducing ``p5s``
(``runs/2026-11-27-fetta-pilota/_base_hash.py``) and messages must remain byte-for-byte identical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from cr.data import p5s_prompt as P5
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
QUOTE_IT = "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo."
QUOTE_EN = "The module requires a nominal voltage of 12 V direct current for the acceptance test."
PASSAGE_IT = QUOTE_IT + " Il resto della pagina riguarda altri temi."
PASSAGE_EN = QUOTE_EN + " The rest of the page covers other topics."
SHORT_IT = "Quale tensione nominale deve avere il modulo di alimentazione a regime?"
SHORT_EN = "Which nominal voltage must the power supply module have at steady state?"
REQUEST_IT = "Trova il passaggio che indica la tensione nominale richiesta al modulo di alimentazione durante il collaudo"
REQUEST_EN = "Find the passage that states the nominal voltage required by the power supply module during testing"
PREAMBLE_IT = (
    "Sto preparando una verifica interna per il reparto manutenzione, dove lavoro con un collega esperto di caldaie e di "
    "circuiti idraulici, e ieri ci siamo confrontati con un fornitore esterno sui tempi e sui costi di consegna dei ricambi "
    "per la sala macchine, quindi vorrei capire quale tensione nominale deve avere il modulo di alimentazione a regime?"
)
PREAMBLE_EN = (
    "I am preparing an internal review for the maintenance department, where I work with a colleague who is an expert in "
    "boilers and hydraulic circuits, and yesterday we met an outside supplier to discuss delivery times and costs of spare "
    "parts for the machine room, so I would like to understand which nominal voltage the power supply module must have?"
)

QUOTE_IT_100 = QUOTE_IT + " Il costruttore indica anche la corrente massima ammessa per ciascun canale di uscita."
QUOTE_EN_100 = QUOTE_EN + " The manufacturer also states the maximum current allowed for each output channel."


def _reasons(form, question, quote=QUOTE_IT, *, lang="it", variant=None, passage=None, qtype=None, **kw):
    """Rejection reasons for a p5s question (default quote and passage in Italian)."""
    if passage is None:
        passage = PASSAGE_IT if lang == "it" else PASSAGE_EN
    base = {"meta": META, "passage": passage, "spans": None}
    base.update(kw)
    return V2.rejection_reasons_p4(
        question,
        [quote] if isinstance(quote, str) else list(quote),
        lang,
        qtype=qtype or V2.TYPE_BY_FORM[form],
        form=form,
        variant=variant,
        **base,
    )


def _words(n: int) -> str:
    """An ``n``-word question (trailing '?') whose vocabulary touches neither names nor quotes."""
    base = ["serve", "un", "tempo", "medio", "lungo", "per", "completare", "ogni", "singola", "fase", "operativa"]
    return " ".join((base * 10)[:n]) + "?"


# ------------------------------------------------------------------------------- p4 and p4t unchanged

# Hashes taken BEFORE touching synth_v2: messages (json with sort_keys), full prompt (cache key), records, and reasons.
HASH_PRIMA = {
    "p4/puntuale/it": ("99d96967ffa33fc3ac7c744cee9a2725ba6926a0e20d0c69e747c8ac7f9d0dc9", "a515b1e530d5f37b71716de3104874f8ead1348c46ebdf1ec539f7b3b78be38e"),
    "p4/puntuale/en": ("42c9b078076f8b5699c459bfa5e0fac56522b2d1cd72c42941bc32a07607bb44", "10e5449a177da754a5616ff4760ffc43717d387f30fada57f0485843b5ae6b42"),
    "p4/tabella/it": ("87960d1ca03c91a3f0ff6dd67ff934cd12b4041b7fb46f4c5e16c4384436fa80", "7c2c745fa9d6b7fdff807d543f730c1f8ab9662ba5c7973f0c0d36454ec80c48"),
    "p4/tabella/en": ("cd39ac45f61a56b7a24c2e4a2aa05a7571ffae918e319ddf2cd1d2a5750a3176", "77d2df441983d99537055c2b5051fba9fa0f08023b966159af12ee4aa5f3c646"),
    "p4/multihop2/it": ("77ae929b2e4e86a02bc88e2a86e350036fe5d0470b821a9d88eb90afa3515fac", "09ae704254b00c7d040044db76e6fed2bb10b2c39e8a77eb1321718ffd58be21"),
    "p4/multihop2/en": ("80fc3ebf0d8c175deeacc720c2b511fcaa7ee83fdcbcfcff715b05128e87f0ac", "63b1278ccbf6d52334fb071dbccc25c24d8c936340463ef767151bd2a6632207"),
    "p4t/puntuale/it": ("161b0fff12a9ff330f9ea0e04a1b865feaa8dcc4161c183e739b6d0e1e372ce2", "104a181cb007c966cb481e0b2346af42b1e19eb7ba2883cda5c5b91a3e626311"),
    "p4t/puntuale/en": ("45451fda152ca35dd0302c5ca44617334b334df0a13d80203494c7722e8d74da", "140cfd694eb3df594d1a426b514259b1985b89f2a025182c0012d5c220ec1e2c"),
    "p4t/tabella/it": ("036139cd4c715caf4c139ab25b6faf0d2c963a0076049d001601d5b09f6e44fe", "8aaf7f11ff4cdb8deff78a3867514d0b65e209132cb89c8f9170f0542aefbe0a"),
    "p4t/tabella/en": ("db7fa0856b6674e1d4912454c79c8b6bef03d5fdfa81972d0a1f483fe8f6a94f", "2626f50c45d6b6b11a165428324ebc56df8c3bf071d45d825db5523727de2d80"),
    "p4t/multihop2/it": ("5d5b85fb06159ed014d3367b71b0c259b5e4efc19b5ea76de175807649a5072c", "f98bd6bf3cc7717be3c46c108c7a827b62f8cea468aa74972908ec99e8d55249"),
    "p4t/multihop2/en": ("74173b0e4b9393e2625ac064dac84cfb031ba6b5961c5974d5ad16db87655b20", "ad5682e58fd28556a09cb316868ca621e1b87c9f3577bcb26eb32f60a019dd37"),
}  # fmt: skip
HASH_RECORD = {
    "puntuale": "70770f4f8e229fac86731057af7fb870521a12f27192a0bc6a43c0b2023d984c",
    "tabella": "c0ad4fda8cac34c80d95a7bced42cdf503aa8e0948e752376fd19c150b05e35e",
}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("key", sorted(HASH_PRIMA))
def test_p4_and_p4t_byte_for_byte_identical_before_p5s(key):
    prompt, qtype, lg = key.split("/")
    passages = (
        [("Passage A (page 3)", "Testo A."), ("Passage B (page 9)", "Testo B.")]
        if qtype == "multihop2"
        else [("", "Testo del brano.")]
    )
    kw = {"doc_type": "scheda_tecnica_manuale", "passages": passages, "context": ["Capitolo 2", "Sezione 4"]}
    msg = V2.build_p4_messages(qtype, lg, 3, prompt=prompt, **kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_PRIMA[key][0]
    assert _sha(V2.build_p4_prompt(qtype, lg, 3, prompt=prompt, **kw)) == HASH_PRIMA[key][1]
    # Explicitly passing form=None and meta (new parameters) changes nothing
    assert V2.build_p4_messages(qtype, lg, 3, prompt=prompt, form=None, meta=META, **kw) == msg


def test_p4_record_and_reasons_unchanged():
    win = synth.Window("d1", 0, 1000, (3, 3))
    rec = V2.p4_record(run="r", split="dev", doc_id="d1", lang="it", qtype="puntuale", question="Quale tensione?", question_alt="Which voltage?", texts=["abc"], spans=[(10, 13)], windows=[win])
    assert _sha(json.dumps(rec, ensure_ascii=False, sort_keys=True)) == HASH_RECORD["puntuale"]
    assert "forma" not in rec and "fetta" not in rec and "question_alt" in rec
    rec = V2.p4_record(run="r", split="dev", doc_id="d1", lang="it", qtype="tabella", question="Quale tensione?", question_alt="Which voltage?", texts=["abc 1"], spans=[(10, 15)], windows=[win], header_span=(0, 5), header_text="Voce 2023")
    assert _sha(json.dumps(rec, ensure_ascii=False, sort_keys=True)) == HASH_RECORD["tabella"]
    ok = V2.rejection_reasons_p4(SHORT_IT, [QUOTE_IT], "it", qtype="puntuale", meta=META, passage=PASSAGE_IT, spans=None, question_alt=SHORT_EN)
    assert ok == []
    ko = V2.rejection_reasons_p4("Acmeitalia dice qualcosa sul modulo?", [QUOTE_IT], "it", qtype="puntuale", meta=META, passage=QUOTE_IT, spans=None, question_alt=None)
    assert ko == ["question_length", "doc_name", "missing_translation"]


def test_p4_rejects_form_only_allowed_in_p5s():
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "t")], prompt="p4", form="breve")
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "t")], prompt="p4t", form="breve")


# ------------------------------------------------------------------------------------------ prompt


def _system(form: str, lang: str, **kw) -> str:
    return V2.build_p4_messages(
        V2.TYPE_BY_FORM[form], lang, 3, doc_type="x", passages=[("", "Testo.")], prompt="p5s", form=form, meta=META, **kw
    )[0]["content"]


@pytest.mark.parametrize("form", V2.FORMS)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_prompt_p5s_no_placeholders_translation_or_external_benchmarks(form, lang):
    s = _system(form, lang)
    assert not re.findall(r"\{(?:n|minc|maxc|pmin|pmax|altra_lingua)\}", s)
    assert "domanda_alt" not in s and "tradott" not in s.lower() and "translated" not in s
    for forbidden in ("LegalBench", "CUAD", "QASPER", "FinanceBench", "Consider the", "Considera il"):
        assert forbidden not in s
    assert ("italiano" in s) == (lang == "it") and ("(English)" in s) == (lang == "en")


@pytest.mark.parametrize("form", V2.FORMS)
def test_prompt_p5s_carries_form_parameters(form):
    spec = V2.FORM_SPECS[form]
    s = _system(form, "it")
    lo, hi = spec["words"]
    assert f"{lo}-{hi} parole" in s or f"{lo} a {hi} parole" in s
    assert f"da {spec['quote'][0]} a {spec['quote'][1]} caratteri" in s or form == "lunga"  # lunga uses "almeno... al piu'"
    assert '{"domande"' in s and "citazione" in s


def test_prompt_lunga_and_preambolo_quote_lengths():
    assert "da 400 a 900 caratteri" in _system("lunga", "it") and "at least 400 and at most 900" in _system("lunga", "en")
    assert "da 100 a 400 caratteri" in _system("preambolo", "it") and "from 100 to 400 characters" in _system("preambolo", "en")
    assert "da 15 a 400 caratteri" in _system("breve", "it")


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i : i + 4]) for i in range(len(w) - 3)}


@pytest.mark.parametrize("form", V2.FORMS)
@pytest.mark.parametrize("lang", ["it", "en"])
def test_p5s_wording_differs_from_p4_and_p4t(form, lang):
    """Distinct style: few 4-grams shared between p5s and p4 or p4t."""
    p5 = _fourgrams(_system(form, lang))
    qtype = V2.TYPE_BY_FORM[form]
    for prompt in ("p4", "p4t"):
        other = _fourgrams(V2.build_p4_messages(qtype, lang, 3, doc_type="x", passages=[("", "t")], prompt=prompt)[0]["content"])
        assert len(p5 & other) / len(p5) < 0.12, (form, lang, prompt)


def test_coppia_includes_issuer_and_title_only_for_coppia_user_message():
    for form in V2.FORMS:
        user = V2.build_p4_messages(V2.TYPE_BY_FORM[form], "it", 3, doc_type="x", passages=[("", "t")], prompt="p5s", form=form, meta=META)[1]["content"]
        assert ("Acmeitalia" in user) == (form == "coppia")
        assert ("Zeta9000" in user) == (form == "coppia")
    with pytest.raises(ValueError):  # coppia without doc name: con_nome variant would have nothing to name
        V2.build_p4_messages("puntuale", "it", 3, doc_type="x", passages=[("", "t")], prompt="p5s", form="coppia", meta={})


def test_p5s_requires_form_matching_type():
    kw = {"doc_type": "x", "passages": [("", "t")], "prompt": "p5s"}
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, **kw)
    with pytest.raises(ValueError):
        V2.build_p4_messages("puntuale", "it", 3, form="tabella", **kw)  # tabella has type tabella
    with pytest.raises(ValueError):
        V2.build_p4_messages("multihop2", "it", 3, form="breve", **kw)


# ------------------------------------------------------------------------------------------ filters


def test_breve_kept_and_word_count():
    assert _reasons("breve", SHORT_IT) == []
    assert _reasons("breve", SHORT_EN, QUOTE_EN, lang="en") == []
    assert "question_length" in _reasons("breve", "Quale tensione serve a regime?")  # 5 words
    assert "question_length" in _reasons("breve", _words(36))
    assert "question_length" not in _reasons("breve", _words(8)) and "question_length" not in _reasons("breve", _words(35))


def test_breve_requires_question_mark():
    assert "not_interrogative" in _reasons("breve", SHORT_IT.rstrip("?"))
    assert "not_interrogative" in _reasons("lunga", SHORT_IT.rstrip("?"), _long_quote())
    assert "not_interrogative" in _reasons("coppia", SHORT_IT.rstrip("?"), variant="senza_nome")


def test_richiesta_no_question_mark_and_allowed_opening():
    assert _reasons("richiesta", REQUEST_IT) == []
    assert _reasons("richiesta", REQUEST_EN, QUOTE_EN, lang="en") == []


def test_richiesta_forbids_question_mark_anywhere():
    assert "question_mark_forbidden" in _reasons("richiesta", REQUEST_IT + "?")
    assert "question_mark_forbidden" in _reasons("richiesta", "Trova ? il passaggio che indica la tensione nominale richiesta al modulo durante il collaudo")


@pytest.mark.parametrize(
    "q,lang",
    [
        ("Elenca i passaggi che indicano la tensione nominale richiesta al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio con tutte le tensioni nominali richieste al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio che indica ogni tensione nominale richiesta al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio che spiega quali sono le tensioni nominali richieste al modulo durante il collaudo", "it"),
        ("List the passages that state the nominal voltage required by the power supply module during testing", "en"),
        ("Find the passage that states all the nominal voltages required by the power supply module during testing", "en"),
        ("Find the passage that states every nominal voltage required by the power supply module during testing", "en"),
        ("Enumerate the passage that states the nominal voltage required by the power supply module during testing", "en"),
    ],
)
def test_richiesta_rejects_lists_and_multiple_answers(q, lang):
    quote = QUOTE_IT if lang == "it" else QUOTE_EN
    assert "list_or_multiple_answers" in _reasons("richiesta", q, quote, lang=lang)


def test_lists_forbidden_only_in_richiesta():
    # "tutte" in a breve question is not a rejection: rule belongs to richiesta
    assert "list_or_multiple_answers" not in _reasons("breve", "Quale tensione nominale deve avere il modulo di alimentazione in tutte le fasi del collaudo?")
    assert V2.is_list_request("Cerca ogni clausola") and not V2.is_list_request("Trova il passaggio sulla tensione")


def test_passage_reference_still_forbidden_and_opening_only_where_allowed():
    assert "not_standalone" in _reasons("richiesta", "Trova questo passaggio che indica la tensione nominale richiesta al modulo durante il collaudo")
    assert "not_standalone" in _reasons("breve", "Il passaggio che indica la tensione nominale richiesta al modulo durante il collaudo qual e'?")
    assert "not_standalone" in _reasons("breve", "Find the passage that states the nominal voltage required by the power supply module?", QUOTE_EN, lang="en")
    assert "passage" not in V2.strip_opening("Find the passage that states X") and "Find" in V2.strip_opening("Find the passage that states X")
    # Only one opening is stripped: a second reference still rejects the question
    assert "not_standalone" in _reasons("richiesta", "Trova il passaggio che indica la tensione e il passaggio che spiega il collaudo del modulo di alimentazione")


def test_preambolo_words_40_to_90():
    assert len(re.findall(r"\w+", PREAMBLE_IT)) >= 40
    assert _reasons("preambolo", PREAMBLE_IT, QUOTE_IT_100) == []
    assert _reasons("preambolo", PREAMBLE_EN, QUOTE_EN_100, lang="en") == []
    assert "question_length" in _reasons("preambolo", _words(39), QUOTE_IT_100)
    assert "question_length" not in _reasons("preambolo", _words(40), QUOTE_IT_100) and "question_length" not in _reasons("preambolo", _words(90), QUOTE_IT_100)
    assert "question_length" in _reasons("preambolo", _words(91), QUOTE_IT_100)
    assert "question_length" in _reasons("preambolo", SHORT_IT, QUOTE_IT_100)  # 12 words: breve is not a preambolo


def test_preambolo_quote_100_to_400_and_optional_question_mark():
    quote = QUOTE_IT_100
    quote99 = quote[:99]
    assert 100 <= len(quote) <= 400 and len(quote99) == 99
    assert "quote_length" in _reasons("preambolo", PREAMBLE_IT, quote99)
    assert _reasons("preambolo", PREAMBLE_IT, quote, passage=quote + " Altro.") == []
    assert _reasons("preambolo", PREAMBLE_IT.rstrip("?") + ".", quote, passage=quote + " Altro.") == []  # '?' indifferent
    assert "quote_length" in _reasons("preambolo", PREAMBLE_IT, "x" * 401)


def test_multi_sentence_preambolo_does_not_treat_sentence_start_as_proper_name():
    it = (
        "Sto preparando una verifica interna per il reparto manutenzione insieme a un collega esperto di circuiti idraulici "
        "e a un fornitore esterno dei ricambi per la sala macchine. Vorrei sapere quale tensione nominale deve avere il "
        "modulo di alimentazione a regime?"
    )
    en = (
        "I am preparing an internal review for the maintenance department together with a colleague who is an expert in "
        "hydraulic circuits and an outside supplier of spare parts for the machine room. Could you tell me which nominal "
        "voltage the power supply module must have at steady state?"
    )
    assert _reasons("preambolo", it, QUOTE_IT_100) == []
    assert _reasons("preambolo", en, QUOTE_EN_100, lang="en") == []
    # An invented proper name in a later sentence is still caught
    assert "name_not_in_passage" in _reasons("preambolo", it.replace("Vorrei sapere", "Vorrei sapere cosa pensa Zorgblatt e"), QUOTE_IT_100)
    assert V2.names_not_in_passage_by_sentence(SHORT_IT, PASSAGE_IT, [], META) == synth.names_not_in_passage(SHORT_IT, PASSAGE_IT, [], META)


def _long_quote(n: int = 500) -> str:
    sent = "Il costruttore garantisce la conformita' alle norme tecniche vigenti per tutta la durata della fornitura e prevede verifiche periodiche. "
    return (sent * 20)[:n].strip()


def test_lunga_quote_400_to_900():
    for n, expected in ((399, True), (400, False), (900, False), (901, True)):
        c = (_long_quote(1000))[:n]
        m = _reasons("lunga", SHORT_IT, c, passage=c + " Altro.")
        assert ("quote_length" in m) is expected, (n, m)


def test_lunga_checks_matched_span_length_too():
    c = _long_quote(420)
    assert "quote_length" not in _reasons("lunga", SHORT_IT, c, passage=c, spans=[(0, 420)], in_table=[False])
    assert "quote_length" in _reasons("lunga", SHORT_IT, c, passage=c, spans=[(0, 380)], in_table=[False])
    assert "quote_length" not in _reasons("breve", SHORT_IT, QUOTE_IT, spans=[(0, 380)], in_table=[False])  # only lunga


def test_max_continuous_prose_excludes_tables_and_page_markers():
    prose = _long_quote(1000)
    text = f"[[pagina 5]]\n{prose}\nRicavi 1 2 3\n{prose[:300]}\n"
    row_idx = text.index("Ricavi")
    assert V2.max_continuous_prose(text, 0, len(text), []) >= 1000  # marker does not split
    # Table row splits text: longest continuous prose is before it
    assert 900 < V2.max_continuous_prose(text, 0, len(text), [(row_idx, row_idx + 12)]) <= 1000
    assert V2.max_continuous_prose("[[pagina 5]]\n" + "1 2 3 4 " * 200, 0, 1613, []) == 0  # no prose


def test_coppia_senza_nome_forbids_name_and_con_nome_requires_it():
    without = SHORT_IT
    with_name = "Quale tensione nominale deve avere il modulo di alimentazione di Acmeitalia a regime?"
    assert _reasons("coppia", without, variant="senza_nome") == []
    assert "doc_name" in _reasons("coppia", with_name, variant="senza_nome")
    assert _reasons("coppia", with_name, variant="con_nome") == []
    assert "missing_doc_name" in _reasons("coppia", without, variant="con_nome")
    # Title (product code) counts as a document name just like issuer
    assert _reasons("coppia", "Quale tensione nominale richiede il modulo di alimentazione Zeta9000 a regime?", variant="con_nome") == []


def test_con_nome_does_not_count_doc_name_in_quote_as_copy():
    quote = "Acmeitalia S.p.A. garantisce una tensione nominale di 12 V per il modulo durante il collaudo finale."
    q = "Quale valore di tensione dichiara Acmeitalia S.p.A. durante le prove del modulo?"
    assert "quote_copy" in _reasons("coppia", q, quote, variant="senza_nome", passage=quote)  # name is copy unless masked
    assert "quote_copy" not in _reasons("coppia", q, quote, variant="con_nome", passage=quote)
    # Other words remain copy even for con_nome
    q2 = "Quale tensione nominale di 12 V per il modulo garantisce Acmeitalia durante il collaudo?"
    assert "quote_copy" in _reasons("coppia", q2, quote, variant="con_nome", passage=quote)


def test_copy_over_three_words_in_every_form():
    q = "Quale tensione nominale di 12 V in corrente continua richiede il modulo?"
    for form in ("breve", "lunga", "preambolo"):
        assert "quote_copy" in _reasons(form, q, passage=PASSAGE_IT), form
    assert "quote_copy" in _reasons("richiesta", "Trova il passaggio che dice una tensione nominale di 12 V in corrente continua")


def test_tabella_form_row_label_and_header():
    row, head = "Ricavi netti 1.234 1.100", "Ricavi netti 2023 2022 (migliaia di euro)"
    q = "Quanto sono stati i ricavi netti nel 2023 in migliaia di euro?"
    ok = _reasons("tabella", q, row, passage=row + "\nCosti operativi 500 480", spans=[(0, 24)], in_table=[True], header_text=head)
    assert ok == []
    assert "not_table_row" in _reasons("tabella", q, row, passage=row, spans=[(0, 24)], in_table=[False], header_text=head)
    assert "missing_header" in _reasons("tabella", q, row, passage=row, spans=[(0, 24)], in_table=[True], header_text=None)
    assert "table_row_in_puntuale" in _reasons("breve", SHORT_IT, spans=[(0, 80)], in_table=[True])


def test_p5s_does_not_check_translation_and_ignores_question_alt():
    assert "missing_translation" not in _reasons("breve", SHORT_IT)
    assert "missing_translation" not in _reasons("breve", SHORT_IT, question_alt=None)
    assert _reasons("breve", SHORT_IT, question_alt=SHORT_IT) == []  # same language: p4 rejects, p5s skips


def test_variant_only_in_coppia_and_unknown_form():
    with pytest.raises(ValueError):
        _reasons("coppia", SHORT_IT)  # missing variant
    with pytest.raises(ValueError):
        _reasons("breve", SHORT_IT, variant="con_nome")
    with pytest.raises(ValueError):
        V2.rejection_reasons_p4(SHORT_IT, [QUOTE_IT], "it", qtype="puntuale", form="lunatica")
    with pytest.raises(ValueError):
        _reasons("breve", SHORT_IT, qtype="tabella")


def test_duplicate_in_run():
    assert "duplicate" in _reasons("breve", SHORT_IT, seen={V2.question_key(SHORT_IT)})


# -------------------------------------------------------------------------- response and record


def test_p5s_pairs_schema_per_form_and_ignores_question_alt():
    obj = {"domande": [{"domanda": SHORT_IT, "citazione": QUOTE_IT, "domanda_alt": SHORT_EN}, {"domanda": SHORT_IT}]}
    assert V2.p5s_pairs(obj, "breve") == [{"question": SHORT_IT, "question_alt": None, "quotes": [QUOTE_IT]}]
    cop = {"domande": [{"citazione": QUOTE_IT, "senza_nome": "A?", "con_nome": "B?"}, {"citazione": QUOTE_IT, "senza_nome": "A?"}]}
    assert V2.p5s_pairs(cop, "coppia") == [{"questions": {"senza_nome": "A?", "con_nome": "B?"}, "question_alt": None, "quotes": [QUOTE_IT]}]
    assert V2.p5s_pairs(cop, "breve") == []  # coppia schema does not match breve
    with pytest.raises(ValueError):
        V2.p5s_pairs(obj, "multihop2")


def test_valid_p5s_output_empty_list_ok_and_429_in_coppia_not_quota():
    assert V2.valid_p5s_output('{"domande": []}')
    cop = json.dumps({"domande": [{"citazione": "valore 429 euro", "senza_nome": "A?", "con_nome": "B?"}]})
    assert V2.valid_p5s_output(cop) and V2.valid_p5s_output(cop, "coppia")
    assert not V2.valid_p5s_output(cop, "breve") and not V2.valid_p5s_output("free text")
    assert not V2.valid_output(cop)  # p4 guard does not know coppia schema: p5s has its own


def test_ids_and_suffixes_per_form():
    assert V2.type_from_id("d-1-2-tbl_G") == "tabella" and V2.type_from_id("d-1-2-brv_G") == "puntuale"
    assert V2.form_from_id("d-1-2-cop_G") == "coppia" and V2.form_from_id("d-1-2-pun_G") is None
    assert V2.type_from_id("d-1-2-pun_G") == "puntuale" and V2.type_from_id("d-1-2-3-4-mh_G") == "multihop2"
    assert len(set(P5.FORM_SUFFIX.values())) == len(V2.FORMS)
    assert not set(P5.FORM_SUFFIX.values()) & set(V2.SUFFIX.values())  # no collision with p4


def test_p5s_record_fields():
    win = synth.Window("d1", 0, 1000, (3, 3))
    base = {"run": "r", "split": "dev", "doc_id": "d1", "lang": "it", "qtype": "puntuale", "question": "Quale tensione?", "texts": ["abc"], "spans": [(10, 13)], "windows": [win], "prompt": "p5s"}
    rec = V2.p4_record(form="breve", slice_name="sviluppo", **base)
    assert rec["forma"] == "breve" and rec["fetta"] == "sviluppo" and rec["prompt"] == "p5s"
    assert "question_alt" not in rec and "lingua_alt" not in rec and "pair_id" not in rec and "variante" not in rec
    assert rec["answer_char_spans"] == [[10, 13]] and "sovrapposizione_lessicale" in rec
    cop = V2.p4_record(form="coppia", pair_id="pair-1", variant="con_nome", **base)
    assert cop["pair_id"] == "pair-1" and cop["variante"] == "con_nome"
    with pytest.raises(ValueError):
        V2.p4_record(form="coppia", **base)  # coppia without pair_id and variant
    with pytest.raises(ValueError):
        V2.p4_record(form="breve", pair_id="x", variant="senza_nome", **base)
    with pytest.raises(ValueError):
        V2.p4_record(**base)  # p5s without form
    rec_t = V2.p4_record(form="tabella", header_span=(0, 5), header_text="Voce 2023", **{**base, "qtype": "tabella"})
    assert rec_t["answer_char_spans"] == [[10, 13], [0, 5]]


# ------------------------------------------------------------------------------------------ runner


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("generate_luna_v2_p5s", ROOT / "scripts" / "generate_luna_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IT_TRAIN, IT_DEV, EN_DEV, IT_DEV_OTHER, SEALED_TEST, EASY_CONTROL = "a" * 16, "d" * 16, "e" * 16, "c" * 16, "f" * 16, "1" * 16
FILLER = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
Q_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime?"
Q_EN = "Which pressure must the control unit of the plant have at steady state?"
WITH_NAME_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime secondo Beta Industriale?"
WITH_NAME_EN = "Which pressure must the control unit of the plant from Beta Industriale have at steady state?"
RICH_IT = "Trova il passaggio che indica la pressione richiesta per l'unità di comando dell'impianto a regime"
RICH_EN = "Find the passage that states the pressure required for the control unit of the plant at steady state"
PRE_IT = (
    "Sto preparando una verifica interna per il reparto manutenzione, dove lavoro con un collega esperto di caldaie e di circuiti "
    "idraulici, e ieri ci siamo confrontati con un fornitore esterno sui tempi e sui costi di consegna dei ricambi per la sala "
    "macchine, quindi vorrei sapere quale pressione deve avere l'unità di comando dell'impianto a regime?"
)
PRE_EN = (
    "I am preparing an internal review for the maintenance department, where I work with a colleague who is an expert in boilers "
    "and hydraulic circuits, and yesterday we met an outside supplier to discuss delivery times and costs of spare parts for the "
    "machine room, so I would like to know which pressure the control unit of the plant must have at steady state?"
)


def _pages_text(k: int) -> str:
    parts = []
    for n in range(8):
        line = f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore Beta Industriale S.p.A. nel 2023."
        parts.append(f"[[pagina {n}]]\n" + "\n".join((*FILLER, line, *FILLER, *FILLER)) + "\n")
    return "".join(parts)


def _param_line(passage: str) -> str:
    return re.search(r"Il parametro P\d+ .*?nel 2023\.", passage).group(0)


class Mock5:
    """Mock executor for p5s: form inferred from task ID suffix; verbatim quotes from passage."""

    def __init__(self, fail: bool = False, broken_pair: bool = False):
        self.calls: list[str] = []
        self.fail, self.broken_pair = fail, broken_pair

    def _response(self, t: dict) -> str:
        p = t["prompt"]
        form = V2.form_from_id(t["id"])
        lg = re.search(r"Lingua / language: (\w+)", p).group(1)
        passage = p.split("--- BRANO / PASSAGE ---\n")[1].split("\n--- FINE / END ---")[0]
        line = _param_line(passage)
        it = lg == "it"
        lab = re.search(r"Il parametro (P\d+)", line).group(1)  # unique per window: avoids duplicates
        dom_it = f"Quale pressione deve avere l'unità di comando dell'impianto per il parametro {lab} a regime?"
        dom_en = f"Which pressure must the control unit of the plant have for the parameter {lab} at steady state?"
        if form == "lunga":
            cit = passage[max(0, passage.index(line) - 330) : passage.index(line) + len(line)]
            item = {"domanda": dom_it if it else dom_en, "citazione": cit}
        elif form == "coppia":
            con = (dom_it if it else dom_en).replace("?", " secondo Beta Industriale?")
            if self.broken_pair:
                con = ("Che pressione richiede l'unità di comando dell'impianto?" if it else "What pressure does the control unit need?")  # missing name: whole pair drops
            item = {"citazione": line, "senza_nome": dom_it if it else dom_en, "con_nome": con}
        else:
            dom = {
                "breve": (dom_it, dom_en),
                "richiesta": (RICH_IT + f" nel parametro {lab}", RICH_EN + f" in the parameter {lab}"),
                "preambolo": (PRE_IT.replace("a regime?", f"a regime per il parametro {lab}?"), PRE_EN.replace("at steady state?", f"at steady state for the parameter {lab}?")),
            }[form][0 if it else 1]
            item = {"domanda": dom, "citazione": line, "domanda_alt": "ignored"}
        return "```json\n" + json.dumps({"domande": [item]}, ensure_ascii=False) + "\n```"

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
    """Dev with three docs (one in 'conferma', one outside split.json), train, sealed test, easy-control."""
    extracted = tmp_path / "extracted"
    rows = [
        (IT_TRAIN, "train", "principale", "it"),
        (EASY_CONTROL, "train", "controllo_facile", "en"),
        (IT_DEV, "dev", "principale", "it"),
        (EN_DEV, "dev", "principale", "en"),
        (IT_DEV_OTHER, "dev", "principale", "it"),
        (SEALED_TEST, "test", "principale", "it"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"])
        for i, (doc, split, role, lang) in enumerate(rows):
            dtype = "contratto" if role == "controllo_facile" else "scheda_tecnica_manuale"
            w.writerow([doc, split, role, dtype, lang, "Beta Industriale", f"g-{i}", 8, "x.pdf"])
    for doc, *_ in rows:
        (extracted / doc).mkdir(parents=True)
        (extracted / doc / "text.txt").write_text(_pages_text(len(doc)), encoding="utf-8")
    manifest = [{"doc_id": d, "emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023, "tipo": "scheda_tecnica_manuale"} for d, *_ in rows]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(json.dumps({"esclusi": {}}), encoding="utf-8")
    # Slice: IT_DEV in sviluppo, EN_DEV in conferma; IT_DEV_OTHER (dev) outside split.json; train & test mistakenly in split.json
    # (must never enter: outside primary dev)
    (tmp_path / "split.json").write_text(
        json.dumps({"documenti": {IT_DEV: "sviluppo", EN_DEV: "conferma", IT_TRAIN: "sviluppo", SEALED_TEST: "sviluppo", "9" * 16: "sviluppo"}}),
        encoding="utf-8",
    )
    (tmp_path / "gold.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(runner, "DOCUMENTS", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(runner, "EXCLUDED", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(runner, "EXTRACTED", extracted)
    monkeypatch.setattr(runner, "DEV_V1", tmp_path / "dev_v1_missing.jsonl")
    monkeypatch.setattr(runner, "OUT_ROOT", tmp_path / "synth-v2")
    monkeypatch.setattr(runner, "SLICE_SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(runner, "DEFAULT_GOLD_SLICE", (tmp_path / "gold.jsonl",))
    return tmp_path


def _args5(corpus, run, *extra, slice_name="sviluppo", cmd="run"):
    return [
        cmd, "--prompt", "p5s", "--slice", slice_name, "--run", run, "--out-root", str(corpus / "synth-v2"),
        "--window-tokens", "400", "--questions-per-window", "1", *extra,
    ]  # fmt: skip


FORMS_TRIAL = ("--forms", "breve,richiesta,preambolo,lunga,coppia", "--max-windows", "6", "--quotas", "breve=2,richiesta=1,preambolo=1,lunga=1,coppia=1")


def _dir5(corpus, run, slice_name="sviluppo"):
    return corpus / "synth-v2" / f"fetta-{slice_name}-p5s-luna-{run}"


def _qs5(corpus, run, slice_name="sviluppo"):
    return synth._read_jsonl(_dir5(corpus, run, slice_name) / f"fetta-{slice_name}-p5s-luna-{run}.jsonl")  # noqa: SLF001


def test_allocate_largest_remainders_and_default_quotas(runner):
    a = type("A", (), {"forms": None, "quotas": None})()
    forms = runner.selected_forms(a)
    assert forms == list(V2.FORMS) and runner.form_quotas(a, forms) == {"breve": 25, "richiesta": 15, "preambolo": 20, "lunga": 15, "tabella": 15, "coppia": 10}
    r = runner.allocate(150, runner.form_quotas(a, forms))
    assert r == {"breve": 38, "richiesta": 23, "preambolo": 30, "lunga": 22, "tabella": 22, "coppia": 15}  # 150, tie-break in canonical order
    assert sum(runner.allocate(7, {"breve": 1, "lunga": 1}).values()) == 7


def test_malformed_forms_and_quotas_rejected(runner):
    def a(forms=None, quotas=None):
        return type("A", (), {"forms": forms, "quotas": quotas})()

    assert runner.selected_forms(a("coppia,breve")) == ["breve", "coppia"]
    for forms in ("breve,inventata", "breve,breve", ","):
        with pytest.raises(ValueError):
            runner.selected_forms(a(forms))
    for quotas in ("breve", "breve=x", "breve=0", "inventata=3", "lunga=3"):  # lunga not in selected forms
        with pytest.raises(ValueError):
            runner.form_quotas(a("breve,coppia", quotas), ["breve", "coppia"])
    assert runner.form_quotas(a("breve,coppia", "breve=50"), ["breve", "coppia"]) == {"breve": 50, "coppia": 10}


def test_window_hits_gold_even_on_single_char(runner):
    win = synth.Window("d", 100, 200, (1, 1))
    assert runner.window_hits_gold(win, [(199, 250)]) and runner.window_hits_gold(win, [(50, 101)])
    assert runner.window_hits_gold(win, [(120, 130)])  # span inside window
    assert not runner.window_hits_gold(win, [(200, 250)]) and not runner.window_hits_gold(win, [(50, 100)])
    assert not runner.window_hits_gold(win, [])


def test_load_gold_reads_all_spans_and_rejects_missing_files(runner, tmp_path):
    f = tmp_path / "gold.jsonl"
    f.write_text(json.dumps({"doc_id": "d1", "answer_char_spans": [[1, 5], [7, 9]]}) + "\n" + json.dumps({"doc_id": "d2", "answer_char_spans": [[0, 3]]}) + "\n" + json.dumps({"doc_id": "d1"}) + "\n", encoding="utf-8")
    assert runner.load_gold([f]) == {"d1": [(1, 5), (7, 9)], "d2": [(0, 3)]}
    with pytest.raises(FileNotFoundError):
        runner.load_gold([tmp_path / "missing.jsonl"])


def test_default_slice_gold_files_are_the_three_known_ones():
    spec = importlib.util.spec_from_file_location("g2_real", ROOT / "scripts" / "generate_luna_v2.py")
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    assert [p.name for p in real.DEFAULT_GOLD_SLICE] == ["dev-p4-luna-dev1.jsonl", "dev-p2r1.v1.jsonl", "dev-p3-luna-luna-dev8.jsonl"]


def test_slice_docs_from_split_json_intersected_with_primary_dev(corpus, runner):
    docs, _ = runner.load_documents("dev")
    chosen, info = runner.filter_slice(docs, "sviluppo")
    assert [d.doc_id for d in chosen] == [IT_DEV]  # IT_TRAIN, SEALED_TEST, and nonexistent doc are not primary dev
    assert info["docs_in_split_json"] == 4 and info["used_docs"] == 1 and len(info["missing_from_primary_dev"]) == 3
    conferma, _ = runner.filter_slice(docs, "conferma")
    assert [d.doc_id for d in conferma] == [EN_DEV]
    assert IT_DEV_OTHER not in {d.doc_id for d in chosen + conferma}  # dev but outside split.json
    with pytest.raises(ValueError):
        runner.filter_slice(docs, "sviluppo2")


@pytest.mark.parametrize(
    "extra",
    [("--split", "test"), ("--split", "test", "--confirm-sealed-test"), ("--split", "train"), ("--confirm-sealed-test",)],
)
def test_slice_incompatible_with_train_and_test_splits(corpus, runner, monkeypatch, extra):
    def do_not_read(*a, **k):
        raise AssertionError("read a document before option validation")

    monkeypatch.setattr(runner, "load_documents", do_not_read)
    assert runner.main(_args5(corpus, "x", *extra, "--dry-run")) == 2
    assert runner.main(_args5(corpus, "x", *extra, cmd="rebuild")) == 2
    assert not (corpus / "synth-v2").exists()


def test_slice_allows_explicit_dev_split_and_defaults_to_dev(corpus, runner, capsys):
    assert runner.main(_args5(corpus, "x", "--split", "dev", "--dry-run", *FORMS_TRIAL)) == 0
    assert runner.main(_args5(corpus, "x", "--dry-run", *FORMS_TRIAL)) == 0
    assert "slice sviluppo" in capsys.readouterr().out


def test_p5s_and_slice_require_each_other(corpus, runner, capsys):
    out = str(corpus / "synth-v2")
    assert runner.main(["run", "--prompt", "p5s", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["run", "--slice", "sviluppo", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["run", "--prompt", "p4", "--slice", "sviluppo", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["run", "--forms", "breve", "--run", "x", "--out-root", out, "--dry-run"]) == 2  # forms without slice
    assert runner.main(["run", "--exclude-gold", "x.jsonl", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(_args5(corpus, "x", "--type", "puntuale", "--dry-run")) == 2
    assert runner.main(_args5(corpus, "x", "--pilot", "3", "--dry-run")) == 2
    assert runner.main(_args5(corpus, "x", "--forms", "breve,inventata", "--dry-run")) == 1  # usage error detected parsing forms
    capsys.readouterr()


def test_dry_run_p5s_counts_excluded_forms_and_calls_without_writing(corpus, runner, capsys):
    f = Mock5(fail=True)
    assert runner.main(_args5(corpus, "dry", "--dry-run", *FORMS_TRIAL), executor=f) == 0
    out = capsys.readouterr().out
    assert f.calls == [] and not _dir5(corpus, "dry").exists()
    assert "EXCLUDED (gold overlap): 0" in out and "ESTIMATED CALLS 6" in out
    for form in ("breve", "richiesta", "preambolo", "lunga", "coppia"):
        assert f"  {form}: weight" in out
    assert "tabella: weight" not in out and "fits_budget: True" in out
    assert "budgets {'calls': 6" in out  # run budget cap equals total windows: 6 here, 150 without --max-windows


def test_dry_run_without_max_windows_uses_150_pilot_cap(corpus, runner, capsys):
    assert runner.main(_args5(corpus, "p", "--dry-run", "--forms", "breve")) == 0
    assert "budgets {'calls': 150" in capsys.readouterr().out


def test_dry_run_excludes_windows_touching_gold(corpus, runner, capsys):
    text = (corpus / "extracted" / IT_DEV / "text.txt").read_text("utf-8")
    p2 = text.index("[[pagina 2]]")
    p3 = text.index("[[pagina 3]]")
    gold = corpus / "gold_new.jsonl"
    # One char inside page 2 window and a span inside page 3
    gold.write_text(
        json.dumps({"doc_id": IT_DEV, "answer_char_spans": [[p2 + 14, p2 + 15]]}) + "\n" + json.dumps({"doc_id": IT_DEV, "answer_char_spans": [[p3 + 100, p3 + 200], [0, 1]]}) + "\n" + json.dumps({"doc_id": EN_DEV, "answer_char_spans": [[p2 + 14, p2 + 15]]}) + "\n",
        encoding="utf-8",
    )
    assert runner.main(_args5(corpus, "e", "--dry-run", "--exclude-gold", str(gold), "--forms", "breve,lunga", "--max-windows", "4")) == 0
    out = capsys.readouterr().out
    assert "EXCLUDED (gold overlap): 2, free 4" in out
    assert "breve: weight 25, requested 3, candidates 6 (excluded by gold 2, free 4)" in out


def test_missing_exclude_gold_is_error(corpus, runner, capsys):
    assert runner.main(_args5(corpus, "e", "--dry-run", "--exclude-gold", str(corpus / "does_not_exist.jsonl"))) == 1
    assert "not found" in capsys.readouterr().err


def test_print_prompts_prints_n_prompts_without_calls_or_files(corpus, runner, capsys):
    f = Mock5(fail=True)
    assert runner.main(_args5(corpus, "sp", "--print-prompts", "3", *FORMS_TRIAL), executor=f) == 0
    out = capsys.readouterr().out
    assert f.calls == [] and not _dir5(corpus, "sp").exists()
    assert out.count("===== PROMPT ") == 3  # N=3: breve, richiesta, preambolo in Italian (sviluppo slice has no en docs)
    assert "PROMPT breve / it" in out and "breve / en: no window assigned for this language" in out
    assert runner.main(_args5(corpus, "sp", "--print-prompts", "1", "--forms", "coppia", "--max-windows", "1"), executor=f) == 0
    assert "Emittente / issuer: Beta Industriale" in capsys.readouterr().out


def test_run_p5s_writes_forms_summary_and_slice_dir(corpus, runner):
    f = Mock5()
    assert runner.main(_args5(corpus, "r1", *FORMS_TRIAL), executor=f) == 0
    rdir = _dir5(corpus, "r1")
    assert rdir.is_dir() and (rdir / "lavoro" / "budget.json").is_file()
    assert json.loads((rdir / "lavoro" / "budget.json").read_text())["calls"] == 6
    qs = _qs5(corpus, "r1")
    assert {q["forma"] for q in qs} == {"breve", "richiesta", "preambolo", "lunga", "coppia"}
    assert all(q["doc_id"] == IT_DEV and q["prompt"] == "p5s" and q["fetta"] == "sviluppo" and q["split"] == "dev" for q in qs)
    assert all("question_alt" not in q and "lingua_alt" not in q for q in qs)
    cop = [q for q in qs if q["forma"] == "coppia"]
    assert len(cop) == 2 and len({q["pair_id"] for q in cop}) == 1 and {q["variante"] for q in cop} == {"senza_nome", "con_nome"}
    assert cop[0]["answer_char_spans"] == cop[1]["answer_char_spans"]
    lunga = next(q for q in qs if q["forma"] == "lunga")
    assert 400 <= len(lunga["answer_text"]) <= 900
    assert not any(q["forma"] == "richiesta" and "?" in q["question"] for q in qs)
    summary = json.loads((rdir / "summary.json").read_text("utf-8"))
    assert summary["prompt"] == "p5s" and summary["selection"]["windows"]["excluded_gold"] == 0 and summary["selection"]["documents"]["used_docs"] == 1
    assert summary["by_form"]["coppia"]["complete_pairs"] == 1 and summary["by_form"]["breve"]["kept"] == 2
    assert all(c in V2.FORMS for c in summary["by_form"]) and summary["missing_windows"] == 0
    assert len({tuple(q["finestra"]) for q in qs}) == 6  # 7 questions (coppia has 2) across 6 windows: 1 form/window
    # Resume from cache with zero new calls
    f2 = Mock5(fail=True)
    assert runner.main(_args5(corpus, "r1", *FORMS_TRIAL), executor=f2) == 0 and f2.calls == []
    assert runner.main(_args5(corpus, "r1", *FORMS_TRIAL, cmd="rebuild")) == 0
    assert runner.main(_args5(corpus, "r1", *FORMS_TRIAL, cmd="estimate")) == 0


def test_p5s_pair_drops_together_if_one_variant_fails(corpus, runner):
    assert runner.main(_args5(corpus, "r2", "--forms", "coppia", "--max-windows", "2"), executor=Mock5(broken_pair=True)) == 0
    assert _qs5(corpus, "r2") == []
    log = synth._read_jsonl(_dir5(corpus, "r2") / "fetta-sviluppo-p5s-luna-r2.tentativi.jsonl")  # noqa: SLF001
    reasons = {m for r in log for m in r["reasons"]}
    assert "con_nome:missing_doc_name" in reasons and "pair_rejected_by_sibling" in reasons
    assert all(r["proposed"] == 2 for r in log)


def test_p5s_never_opens_test_or_train_even_if_in_split_json(corpus, runner):
    assert runner.main(_args5(corpus, "r3", *FORMS_TRIAL), executor=Mock5()) == 0
    assert {q["doc_id"] for q in _qs5(corpus, "r3")} == {IT_DEV}  # IT_TRAIN and SEALED_TEST were in split.json


def test_p5s_run_locked_on_forms_quotas_and_gold(corpus, runner):
    assert runner.main(_args5(corpus, "r4", *FORMS_TRIAL), executor=Mock5()) == 0
    locked = json.loads((_dir5(corpus, "r4") / "run.json").read_text("utf-8"))
    assert locked["prompt"] == "p5s" and locked["slice"] == "sviluppo" and locked["forms"] == sorted(["breve", "richiesta", "preambolo", "lunga", "coppia"])
    assert len(locked["exclude_gold"]) == 1
    other = ("--forms", "breve,richiesta,preambolo,lunga,coppia", "--max-windows", "6", "--quotas", "breve=3,richiesta=1,preambolo=1,lunga=1,coppia=1")
    assert runner.main(_args5(corpus, "r4", *other), executor=Mock5(fail=True)) == 1  # different quotas: new run
    (corpus / "gold.jsonl").write_text(json.dumps({"doc_id": "x", "answer_char_spans": [[0, 1]]}) + "\n", encoding="utf-8")
    assert runner.main(_args5(corpus, "r4", *FORMS_TRIAL), executor=Mock5(fail=True)) == 1  # different gold


def test_p4_runs_omit_p5s_keys_from_lock(runner):
    a = runner.build_parser().parse_args(["run", "--run", "z", "--split", "dev"])
    a.prompt = "p4"
    assert set(runner.locked_params(a, ["puntuale"])) == set(runner.LOCKED_KEYS)


def test_run_name_and_prompt_resolution_for_slice(runner):
    a = runner.build_parser().parse_args(["rebuild", "--run", "z", "--prompt", "p5s", "--slice", "conferma"])
    a.split = "dev"
    runner.resolve_prompt(a)
    assert runner.run_name(a) == "fetta-conferma-p5s-luna-z"
    b = runner.build_parser().parse_args(["rebuild", "--run", "z", "--split", "dev"])
    runner.resolve_prompt(b)
    assert runner.run_name(b) == "dev-p4-luna-z"  # p5s is not inferred


# ---------------------------------------------------------------------------------------- validation


@pytest.fixture(scope="module")
def vv():
    spec = importlib.util.spec_from_file_location("validate_v2_p5s", ROOT / "scripts" / "validate_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _qp(qid, doc="d1", form="breve", lang="it", **extra):
    q = {
        "qid": qid, "doc_id": doc, "type": "tabella" if form == "tabella" else "puntuale", "lingua": lang,
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "answer_texts": ["Il modulo richiede 12 V in corrente continua."], "forma": form, "prompt": "p5s",
        **extra,
    }  # fmt: skip
    if form == "tabella":
        q["header_text"] = "Voce 2023 2022"
    return q


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_validate_reads_p5s_questions_without_question_alt(vv, tmp_path):
    qs = [_qp("a"), _qp("b", form="coppia", pair_id="p1", variante="senza_nome"), _qp("c", form="coppia", pair_id="p1", variante="con_nome")]
    assert [q["qid"] for q in vv.read_questions([_write_jsonl(tmp_path / "q.jsonl", qs)])] == ["a", "b", "c"]
    for broken in (_qp("x", form="coppia"), _qp("x", pair_id="p", variante="con_nome"), _qp("x", form="inventata")):
        with pytest.raises(ValueError):
            vv.read_questions([_write_jsonl(tmp_path / "r.jsonl", [broken])])
    p4 = {k: v for k, v in _qp("y").items() if k not in ("forma", "prompt")}
    with pytest.raises(ValueError, match="question_alt"):  # translation remains required for p4
        vv.read_questions([_write_jsonl(tmp_path / "p4.jsonl", [p4])])


def test_validate_competitors_without_alt_pass_and_with_con_nome(vv):
    filler = "Il costruttore descrive la manutenzione ordinaria del quadro e le verifiche periodiche. " * 12
    docs = {
        "A": vv.Document("A", "it", filler + "Il modulo di alimentazione richiede una tensione nominale di 12 V per il collaudo. " + filler),
        "B": vv.Document("B", "it", filler + "Il modulo di alimentazione ha una tensione nominale di 24 V per la linea di potenza. " + filler),
        "E": vv.Document("E", "en", "The power supply module requires a nominal voltage of 12 V for testing. " * 20),
    }
    q = _qp("q1", doc="A")
    kept, stat = vv.find_candidates([q], docs, tokens=512, top=3)  # no KeyError: p5s has no question_alt
    assert stat["per_passata"]["alt"]["top"] == 0 and stat["per_passata"]["lingua"]["top"] > 0
    assert all(c["doc_id"] != "E" for c in kept)  # no alt-language pass
    with_alt = vv.find_candidates([{**q, "question_alt": "Which nominal voltage does the power supply module require?"}], docs, tokens=512, top=3)[1]
    assert with_alt["per_passata"]["alt"]["top"] > 0  # p4: alt pass remains
    bases = [{"id": "b1", "regime": "tipica", "doc_ids": ["A", "B"]}]
    without = _qp("s", doc="A", form="coppia", pair_id="p", variante="senza_nome")
    with_name = _qp("c", doc="A", form="coppia", pair_id="p", variante="con_nome")
    tasks, _ = vv.build_plan([without, with_name], bases, docs, split="dev", tokens=512, top=3)
    # con_nome: competitors searched as for other questions (issuer name does not distinguish editions)
    _, only_con = vv.build_plan([with_name], bases, docs, split="dev", tokens=512, top=3)
    assert only_con["statistiche"]["concorrente"]["candidati_top"] > 0
    assert sum(1 for t in tasks if t["id"].startswith("qualita-")) == 2  # quality judgment for both


def _comp(doc, verdict):
    return {"doc_id": doc, "giudizio": verdict, "motivo": None, "passata": "lingua", "lingua_query": "it", "punteggio": 1.0, "finestra": [0, 10]}


def test_validate_con_nome_does_not_fail_for_name_but_for_duplicates_and_competitor_yes(vv):
    bases = [{"id": "b1", "regime": "tipica", "doc_ids": ["A", "B"]}]
    ok = {"risponde": "si", "naturale": 4, "ambigua": "no", "nota": ""}
    # No name-related rejection: with good quality, no duplicates, and competitor 'no', question is valid
    assert vv.evaluate_question("puntuale", bases, [], "A", [_comp("B", "no")], ok, None)["valida_in_basi"] == {"b1": True}
    # A sibling with the same answer (duplicate or competitor 'si') invalidates it even if it names the issuer
    assert vv.evaluate_question("puntuale", bases, ["B"], "A", [], ok, None)["valida_in_basi"] == {"b1": False}
    assert vv.evaluate_question("puntuale", bases, [], "A", [_comp("B", "si")], ok, None)["motivi_base"] == {"b1": ["concorrente:si"]}


def test_validate_quality_judge_knows_con_nome_names_doc_and_other_prompts_unchanged(vv):
    p4 = {"qid": "q", "doc_id": "d", "type": "puntuale", "lingua": "it", "question": "Quale tensione?", "question_alt": "Which voltage?", "answer_texts": ["12 V"], "header_text": None}
    base = vv.prompt_quality(p4)
    assert base.endswith("DOMANDA / QUESTION: Quale tensione?\nCITAZIONE / QUOTE: 12 V")  # p4: no extra note
    assert vv.prompt_quality({**p4, "forma": "breve"}) == base  # forms without note do not change prompt
    con = vv.prompt_quality({**p4, "forma": "coppia", "variante": "con_nome", "pair_id": "p"})
    assert con.startswith(base.split("\n\n")[0]) and "nomina di proposito il documento" in con and "non e' un difetto" in con
    assert "deliberately names the source document" in vv.prompt_quality({**p4, "lingua": "en", "forma": "coppia", "variante": "con_nome", "pair_id": "p"})
    assert "richiesta di ricerca" in vv.prompt_quality({**p4, "forma": "richiesta"})
    assert "contesto iniziale" in vv.prompt_quality({**p4, "forma": "preambolo"})
    assert vv.prompt_quality({**p4, "forma": "senza_nome_ma_non_coppia"}) == base


def test_validate_summary_by_form_and_single_judgments(vv, tmp_path):
    qs = [_qp("a"), _qp("b", form="richiesta"), _qp("c", form="coppia", pair_id="p1", variante="con_nome"), _qp("d", form="coppia", pair_id="p1", variante="senza_nome")]
    tasks, plan = vv.build_quality_only_plan(qs, split="dev")
    assert len(tasks) == 4 and all(t["id"].startswith("qualita-") for t in tasks)  # one call per question
    rows = [
        {"qid": q["qid"], "type": q["type"], "forma": q["forma"], "valida": v, "qualita": None, **({"variante": q["variante"]} if "variante" in q else {})}
        for q, v in zip(qs, (True, False, True, None), strict=True)
    ]
    summary = vv.summarize_quality_only(rows)
    assert summary["per_forma"]["breve"]["valide"] == 1 and summary["per_forma"]["richiesta"]["non_valide"] == 1
    assert summary["per_forma"]["coppia:con_nome"]["quota_valide"] == 1.0 and summary["per_forma"]["coppia"]["in_attesa"] == 1
    assert "per_forma" not in vv.summarize_quality_only([{"qid": "x", "type": "puntuale", "valida": True, "qualita": None}])
    # p5s rows carry forma, pair_id, variante and omit question_alt
    cache = RR.Cache(tmp_path / "cache.jsonl")
    prompt_by_id = {t["id"]: t["prompt"] for t in tasks}
    rr, _ = vv.build_quality_only_rows(qs, plan, prompt_by_id, cache)
    assert rr[2]["forma"] == "coppia" and rr[2]["pair_id"] == "p1" and rr[2]["variante"] == "con_nome" and rr[2]["question_alt"] is None
    assert "pair_id" not in rr[0] and rr[0]["forma"] == "breve"


def test_validate_rejects_groups_for_p5s_questions(vv, tmp_path):
    q = _write_jsonl(tmp_path / "q.jsonl", [_qp("a")])
    a = argparse.Namespace(questions=[q], quality_only=True, batch_judgments=5, bases=tmp_path / "b.json", split="dev")
    with pytest.raises(ValueError, match="single judgments"):
        vv.load_context(a)
    a.batch_judgments = 1
    assert vv.load_context(a)[0][0]["qid"] == "a"


def test_pool_by_form_tables_and_continuous_prose(corpus, runner, monkeypatch):
    """``tabella`` = windows with table rows; ``lunga`` = windows with >= 900 chars of continuous prose."""
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    p3 = d.text.index("[[pagina 3]]")
    row3 = d.text.index("Il parametro P3")  # mid-page 3: splits prose into two stretches < 900
    monkeypatch.setattr(runner, "complete_tables", lambda x: setattr(x, "table_rows", [(row3, row3 + 30)]))
    counts, cand, free = runner.doc_pool(d, 400, [])
    assert counts["useful"] == 6 and counts["excluded_gold"] == 0 and counts["index"] == 0
    assert len(cand["tabella"]) == 1 and cand["tabella"][0].start >= p3
    assert len(cand["lunga"]) == 5 and all(f.start != cand["tabella"][0].start for f in cand["lunga"])  # split window is not lunga
    assert len(cand["breve"]) == len(cand["richiesta"]) == len(cand["preambolo"]) == len(cand["coppia"]) == 6
    # Gold on two windows reduces free windows, not candidate counts
    counts, cand2, free2 = runner.doc_pool(d, 400, [(p3 + 20, p3 + 21)])
    assert counts["excluded_gold"] == 1 and len(free2["breve"]) == 5 and len(cand2["breve"]) == 6 and len(free2["tabella"]) == 0


def test_coppia_only_with_issuer_or_title(corpus, runner):
    docs, _ = runner.load_documents("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    d.meta = {"emittente": None, "titolo": "", "tipo": "x"}
    _, cand, _ = runner.doc_pool(d, 400, [])
    assert cand["coppia"] == [] and len(cand["breve"]) == 6


def test_slice_conferma_writes_to_its_dir_and_en_docs(corpus, runner):
    assert runner.main(_args5(corpus, "c1", "--forms", "breve,richiesta", "--max-windows", "2", slice_name="conferma"), executor=Mock5()) == 0
    qs = _qs5(corpus, "c1", "conferma")
    assert {q["doc_id"] for q in qs} == {EN_DEV} and {q["lingua"] for q in qs} == {"en"} and {q["fetta"] for q in qs} == {"conferma"}
    assert {q["forma"] for q in qs} == {"breve", "richiesta"} and all("question_alt" not in q for q in qs)
    assert not _dir5(corpus, "c1", "sviluppo").exists()


def test_tabella_without_windows_dry_run_reports_shortage(corpus, runner, capsys):
    assert runner.main(_args5(corpus, "m", "--dry-run", "--forms", "breve,tabella", "--max-windows", "4")) == 0
    out = capsys.readouterr().out
    assert "tabella: weight 15, requested 1, candidates 0" in out and "SHORT 1" in out
