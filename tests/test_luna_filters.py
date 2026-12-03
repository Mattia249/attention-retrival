# ruff: noqa: E501
"""Filters and p3l2 prompts (``cr.data.luna_filters``): each defect from ``pilota1`` is a counterexample."""

from __future__ import annotations

import pytest

from cr.data import luna_filters as LF
from cr.data import synth

META_TERNA = {
    "emittente": "Terna",
    "titolo": "Relazione sul Governo Societario e gli Assetti Proprietari 2024",
    "anno": 2024,
    "tipo": "relazione",
}
META_INTESA = {
    "emittente": "Intesa Sanpaolo",
    "titolo": "Economia e finanza dei distretti industriali (marzo 2021)",
    "anno": 2021,
    "tipo": "studio",
}


def _reasons(question, quote, *, qtype="puntuale", header=None, meta=None, context=()):
    return LF.deterministic_reasons(
        question,
        quote,
        qtype=qtype,
        header_text=header,
        meta=meta or META_TERNA,
        context=context,
    )


# ------------------------------------------------------------------------------------- edition


def test_invented_edition_from_text_is_rejected():
    q = "Nella Relazione sul Governo Societario di Terna, edizione maggio 2023, quale soglia vale per le operazioni?"
    assert LF.editions_in_question(q) == ["maggio 2023"]
    assert LF.edition_not_in_meta(q, META_TERNA) == ["maggio 2023"]
    assert "edition_not_in_meta" in _reasons(
        q, "Il Consiglio approva le operazioni sopra 50 milioni di euro."
    )
    # English, with edition placed after the month-year
    assert LF.editions_in_question(
        "In the March 2023 edition of the FS Group Annual Report, what is X?"
    ) == ["March 2023"]


def test_edition_in_meta_and_plain_date_pass():
    q = "Secondo Economia e finanza dei distretti industriali di Intesa Sanpaolo, edizione marzo 2021, quale quota?"
    assert LF.edition_not_in_meta(q, META_INTESA) == []  # month-year is in the title
    # A month-year not presented as an edition is not treated as an edition
    assert (
        LF.editions_in_question(
            "Cosa e' successo a Terna il 23 ottobre 2024 nella Relazione 2024?"
        )
        == []
    )
    assert (
        LF.editions_in_question("Cosa accade a ottobre 2024 secondo la Relazione 2024 di Terna?")
        == []
    )
    # Numeric edition (08/2023): not a "month year" expression to verify
    assert LF.editions_in_question("Nel manuale Siemens, edizione 08/2023, quale porta?") == []


def test_scope_without_editions():
    scope = synth.detect_scope(["bilancio consolidato", "Aggiornato a ottobre 2022"])
    assert any(a.startswith("edizione") for a in scope)
    assert LF.scope_without_editions(scope) == ["consolidato / consolidated"]


# ------------------------------------------------------------------ quote that does not answer


def test_quote_introducing_a_list():
    assert LF.introduces_list(
        "The BIOS searches three places for the diagnostic tools, in the following order:"
    )
    assert LF.introduces_list("Le condizioni sono le seguenti: ")
    assert not LF.introduces_list("Il Consiglio ha tenuto 12 riunioni.")
    assert "introduces_list" in _reasons(
        "In HP's guide, what is the first place BIOS searches for diagnostic tools?",
        "The BIOS searches three places for the diagnostic tools, in the following order:",
    )


def test_short_bullet_item():
    assert LF.short_bullet("• controlli di riconciliazione dei dati;")
    assert not LF.short_bullet("• Strong backlog €18.2bn")  # contains digits: states a magnitude
    assert not LF.short_bullet(
        "• controlli di riconciliazione dei dati effettuati dalla funzione amministrativa ogni mese"
    )
    assert not LF.short_bullet("Il Consiglio ha confermato lo stanziamento.")


def test_chart_fragment_but_not_sentence_with_number():
    assert LF.chart_fragment("India\n600\nASEAN¹\n1.2\nAfrica\n1.0\n500", "puntuale")
    assert LF.chart_fragment(
        "Return on Equity\n(after tax) 16.3% 17.6% 11.2% 12.1% 41.7% 42.8%", "puntuale"
    )
    assert LF.chart_fragment(
        "FY 23 Q1 FY 24 Q2 FY 24 Q3 FY 24 Q4 FY 24 FY 24\nFCF “all in", "puntuale"
    )
    assert not LF.chart_fragment("Per il Modbus TCP è riservata porta TCP 502.", "puntuale")
    assert not LF.chart_fragment(
        "Since July 2023, Francesca Bellettini is Kering Dep-\nuty Chief Executive Officer",
        "puntuale",
    )
    assert not LF.chart_fragment(
        "India 600 ASEAN 1.2 Africa 1.0 500", "tabella"
    )  # table rows are excluded


def test_tautological_question_only_on_text_without_new_digits():
    q = "Quali controlli sono previsti per la riconciliazione dei dati tra le tipologie indicate nella Relazione di Acea?"
    assert LF.tautological_question(q, "• controlli di riconciliazione dei dati;")
    # The answer brings a digit not in the question: not tautological
    assert not LF.tautological_question(
        "Quanti negozi ha il Gruppo?", "Il Gruppo chiude l'anno con 606 negozi."
    )
    # A table row necessarily names the row label
    assert not LF.tautological_question("Qual e' il valore di EBITDA?", "EBITDA", "tabella")


# ----------------------------------------------------------------------------- scope and codes


def test_code_in_question_absent_from_quote():
    q = "Nel Catalogo AVE 2026/27, qual e' il prezzo in euro del kit KV01-2PICOAP del sistema V44 EASY?"
    quote = "KIT audio bifamiliare non espandibile, Sistema 2 Fili V44 EASY. Il kit contiene: n.1 postazione"
    assert LF.codes_in_question(q) == ["KV01-2PICOAP"]
    assert LF.codes_not_in_answer(q, quote, "Descrizione Description Info €", None) == [
        "KV01-2PICOAP"
    ]
    assert "code_not_in_answer" in _reasons(
        q, quote, qtype="tabella", header="Descrizione Description Info €"
    )
    # Code is in the row or in document metadata (title): ok; hyphens and spaces ignored
    assert not LF.codes_not_in_answer(q, "KV01-2PICOAP NEW 386,50 1 1", None, None)
    meta = {"emittente": "Infineon", "titolo": "EVAL-IMM101T smart IPM user manual"}
    assert not LF.codes_not_in_answer(
        "In the EVAL-IMM101T manual, what is the gain?", "The default gain is 3.", None, meta
    )
    assert not LF.codes_not_in_answer(
        "Nel FY24 e nel 1H25 quanto?", "X 1", None, None
    )  # periods, not product codes


def test_generic_body():
    assert LF.generic_body("quale budget annuo e' stato confermato per il Comitato per il 2026?")
    assert LF.generic_body("what gross amount does the Committee Chair receive annually?")
    assert not LF.generic_body(
        "quale budget e' stato confermato per il Comitato Controllo e Rischi?"
    )
    assert not LF.generic_body("what does the Audit Committee do?")
    assert not LF.generic_body("what did the Remuneration Committee approve?")
    assert not LF.generic_body("Quali compiti ha il Consiglio di Amministrazione?")


def test_section_ref():
    assert LF.section_ref(
        "quale paragrafo e' indicato per G1-3 sulla prevenzione della corruzione?"
    )
    assert LF.section_ref("Quale sezione tratta le politiche di gestione del personale?")
    assert LF.section_ref("In which section is the remuneration policy described?")
    assert not LF.section_ref("Quanti dipendenti ha il Gruppo?")


# ----------------------------------------------------------------------------------- tables


def test_header_with_doubled_words():
    assert LF.doubled_header(
        "IN IN THOUSANDS THOUSANDS OF OF EUROS EUROS FAIR VALUE\nPIAGGIO & C. S.P.A."
    )
    assert not LF.doubled_header(
        "Change Change Change Change\nFiscal 2020 2021 in %"
    )  # repeated column headers
    assert not LF.doubled_header("Annual Fee € Annual Fee £")
    assert not LF.doubled_header(None)


def test_coded_column_not_in_header():
    q = "nella riga C20.11, qual e' il valore per «Produzione di gas industriali» nella colonna C22.19?"
    assert LF.column_not_in_header(q, "Mitigazione dei cambiamenti climatici Acque")
    assert not LF.column_not_in_header(q, "C22.19 Fabbricazione di altri prodotti")
    assert not LF.column_not_in_header(
        "quale importo nella colonna «Passività correnti»?", "Crediti Debiti"
    )
    assert "column_not_in_header" in _reasons(
        q, "1 C20.11 Produzione di gas industriali 5 - 17 5", qtype="tabella", header="Mitigazione"
    )


def test_good_question_has_no_rejection_reasons():
    assert not _reasons(
        "Nella Relazione sul Governo Societario 2024 di Terna, quante riunioni ha tenuto il Consiglio di Amministrazione?",
        "Nel corso dell'esercizio 2024 il Consiglio di Amministrazione ha tenuto 12 riunioni.",
    )
    assert not _reasons(
        "In Siemens' Compensation Report 2024, what was the 2024 EBITDA?",
        "EBITDA 492.337 379.757",
        qtype="tabella",
        header="(€/000) 2022 2021",
        meta={"emittente": "Siemens", "titolo": "Compensation Report 2024", "anno": 2024},
    )


# ----------------------------------------------------------------------------- self-check


def test_self_check_fields_aligned_with_pairs():
    obj = {
        "domande": [
            {
                "domanda": "Q1 che e' lunga abbastanza",
                "citazione": "C1",
                "chiave": " 12 ",
                "ambito": "-",
            },
            {"domanda": "senza citazione"},  # skipped by pairs_from_response
            {"domanda": "Q3 che e' lunga abbastanza", "citazione": "C3"},
        ]
    }
    fields = LF.self_check_fields(obj)
    assert len(fields) == len(synth.pairs_from_response(obj)) == 2
    assert fields[0] == {"key": "12", "scope": "-"}
    assert fields[1] == {"key": None, "scope": None}
    en = {"questions": [{"question": "Q", "quote": "C", "key": "k", "scope": "s"}]}
    assert LF.self_check_fields(en) == [{"key": "k", "scope": "s"}]
    assert LF.self_check_fields(None) == []


def test_self_check_key_and_scope():
    quote = (
        "Il Consiglio di Amministrazione ha tenuto 12 riunioni durate in media 279 minuti ciascuna."
    )
    q = "Quante riunioni ha tenuto nel 2024 il Consiglio di Amministrazione di Terna?"
    ok = {"key": "12 riunioni", "scope": "Consiglio di Amministrazione di Terna"}
    assert LF.self_check_reasons(q, quote, ok) == []
    assert LF.self_check_reasons(q, quote, None) == ["missing_self_check"]
    assert LF.self_check_reasons(q, quote, {"key": None, "scope": "x"}) == ["missing_self_check"]
    # Key not in quote: answer lies in another sentence
    assert LF.self_check_reasons(q, quote, {**ok, "key": "50 milioni di euro"}) == [
        "key_not_in_quote"
    ]
    # Key already in question: answer adds nothing new
    assert LF.self_check_reasons(q, quote, {**ok, "key": "Consiglio di Amministrazione"}) == [
        "key_in_question"
    ]
    assert LF.self_check_reasons(q, quote, {**ok, "key": " "}) == ["empty_key"]
    # Declared scope is absent from the question
    assert LF.self_check_reasons(q, quote, {**ok, "scope": "Comitato Controllo e Rischi"}) == [
        "scope_not_in_question"
    ]
    assert LF.self_check_reasons(q, quote, {**ok, "scope": "-"}) == []
    # Key can appear in the table header (number in row, label above)
    assert (
        LF.self_check_reasons(
            "Quale ricavo ha il Gruppo nell'ultimo esercizio?",
            "Ricavi 100 120",
            {"key": "2022", "scope": "-"},
            "2023 2022",
        )
        == []
    )


def test_single_digit_key_is_not_empty_nor_inside_year():
    quote = "The default value for the EVAL-IMM101T is equal to 3."
    q = "In the EVAL-IMM101T manual of 2023, what default Internal Gain is specified?"
    assert LF.self_check_reasons(q, quote, {"key": "3", "scope": "-"}) == []
    assert (
        LF.self_check_reasons(
            "Quante riunioni nel 2023?",
            "Ha tenuto 12 riunioni nel 2023.",
            {"key": "12", "scope": "-"},
        )
        == []
    )
    # Key genuinely present in the question on word boundaries is rejected
    assert LF.self_check_reasons(
        "Cosa dice l'art. 3 del regolamento?", "L'art. 3 vieta X.", {"key": "3", "scope": "-"}
    ) == ["key_in_question"]
    assert LF.self_check_reasons(q, quote, {"key": "?!", "scope": "-"}) == ["empty_key"]


def test_document_revision_code_allowed_if_in_passage():
    q = "In Honeywell's HAWK 8000 installation instructions, revision R1119, what is the FCC listing?"
    assert LF.revision_codes(q) == {"R1119"}
    quote = "FCC Part 15, Subpart B, Class B"
    # Metadata without year, code only in passage headers: passes
    assert (
        LF.codes_not_in_answer(
            q, quote, None, {"emittente": "Honeywell"}, passage="HAWK 8000 R1119 page 4"
        )
        == []
    )
    # Invented (neither in passage nor in metadata): rejected
    assert LF.codes_not_in_answer(
        q, quote, None, {"emittente": "Honeywell"}, passage="HAWK 8000 page 4"
    ) == ["R1119"]
    # An article code only in the passage (above row, not quoted row) stays rejected
    q2 = "Qual e' il prezzo del kit KV01-2PICOAP?"
    assert LF.codes_not_in_answer(
        q2, "KIT audio bifamiliare", None, None, passage="KV01-2PICOAP NEW 386,50"
    ) == ["KV01-2PICOAP"]


# ---------------------------------------------------------------------------------- prompt


def test_instructions_p3l2_replace_rule_8_and_change_schema():
    for lang, json_key in (("it", '"chiave"'), ("en", '"key"')):
        base = synth.gen_messages({"emittente": "X"}, "brano", lang, 5, version="p3")[0]["content"]
        updated = LF.instructions_p3l2(lang, base)
        assert updated.startswith(base[: base.rfind("\n8. ")])
        assert json_key in updated and updated.count("\n8. ") == 1 and "\n13. " in updated
        assert updated.count("\n7. ") == 1  # rules 1-7 remain those of p3
        assert str(synth.MAX_QUOTE) in updated and "{maxc}" not in updated
    with pytest.raises(ValueError, match="rule 8"):
        LF.instructions_p3l2("it", "nessuna regola numerata")
