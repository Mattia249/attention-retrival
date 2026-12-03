"""Post-triage phases: decide, R1 rewrite and checks, verify, judge, sampling. No network."""

from __future__ import annotations

import importlib.util
import inspect
import json
import shutil
from pathlib import Path

import pytest

from cr.data import repair as R
from cr.data import repair_phases as F

# -------------------------------------------------------------------------------------- fake data

CAND = [
    {
        "id": 1,
        "text": "euro 2021 2022",
        "start": 0,
        "end": 14,
        "source": "above",
        "contiguous_next": True,
    },
    {
        "id": 2,
        "text": "Dec 23 Dec 22",
        "start": 15,
        "end": 28,
        "source": "table",
        "contiguous_next": True,
    },
    {
        "id": 3,
        "text": "mn Published",
        "start": 29,
        "end": 41,
        "source": "table",
        "contiguous_next": False,
    },
    {
        "id": 4,
        "text": "Other row",
        "start": 60,
        "end": 70,
        "source": "table",
        "contiguous_next": False,
    },
]
TITLES = [
    {"id": 1, "text": "Spain", "source": "running_header"},
    {"id": 2, "text": "Segmento Europa", "source": "heading"},
]
ROW_TEXT = "Net revenues 1,234 1,100 1,050"


def _item(qtype: str = "tabella", **kw) -> dict:
    base = {
        "gid": "g001",
        "type": qtype,
        "language": "it",
        "question": "Quanto valgono i ricavi netti nel 2023?",
        "answer": ROW_TEXT,
        "span": [100, 100 + len(ROW_TEXT)],
        "d3": False,
        "current_header": "Dec 23 Dec 22",
        "current_header_ids": [2],
        "cand_headers": CAND if qtype == "tabella" else [],
        "titles": TITLES,
        "meta": "Acme S.p.A. — Bilancio consolidato (2023)",
        "ctx_blind": "before " + ROW_TEXT + " after",
        "ctx_marked": "before ⟦" + ROW_TEXT + "⟧ after",
        "ctx_extended": "Annual report signiﬁcant Segmento Europa ⟦" + ROW_TEXT + "⟧ after",
    }
    return {**base, **kw}


def _outcomes(**kw) -> dict:
    """Triage outcomes for a clean item, with optional overrides."""
    base = {
        "T1": {"risposta": ROW_TEXT},
        "T2": {"autonoma": "si", "manca": "nulla"},
        "T3a": {"titolo": 2, "ambito": "gruppo"},
        "T3b": {"nomina": "non_applicabile"},
        "T4": {"tipo": "riga_tabella"},
        "T6": {"righe": [2]},
    }
    return {**base, **kw}


IN_SPAN = {"status": "in_span"}


# ----------------------------------------------------------------------------------- decide_triage


def test_clean_produces_no_action():
    d = F.decide_triage(_item(), _outcomes(), IN_SPAN)
    assert d == {
        "gid": "g001",
        "signals": [],
        "discard": None,
        "header": None,
        "rewrite": None,
        "judge": [],
    }
    assert not F.needs_judge(d)


@pytest.mark.parametrize("which", ["d3", "T4_index", "T4_page"])
def test_index_discards_and_returns_immediately(which):
    item = _item(d3=(which == "d3"))
    outcomes = _outcomes(
        T4={
            "tipo": {"T4_index": "indice", "T4_page": "numero_di_pagina"}.get(
                which, "riga_tabella"
            )
        },
        T2={"autonoma": "no", "manca": "emittente"},  # must not count: rule (a) stops everything
        T6={"righe": [3]},
    )
    d = F.decide_triage(item, outcomes, {"status": "outside"})
    assert d["discard"] == "index" and d["signals"] == ["index"]
    assert d["judge"] == [] and d["header"] is None and d["rewrite"] is None
    assert not F.needs_judge(d)


@pytest.mark.parametrize("status", ["outside", "non_literal", "beyond_span", "straddling"])
def test_t1_defect_is_signal_and_reason(status):
    d = F.decide_triage(_item("puntuale"), _outcomes(), {"status": status})
    assert d["signals"] == [f"t1_{status}"] and d["judge"] == [f"t1_{status}"]
    assert F.needs_judge(d)


def test_t1_not_found_only_counts_for_puntuale():
    p = F.decide_triage(_item("puntuale"), _outcomes(), {"status": "not_found"})
    assert p["signals"] == ["t1_not_found"] and p["judge"] == ["t1_not_found"]
    t = F.decide_triage(_item("tabella"), _outcomes(), {"status": "not_found"})
    assert (
        t["signals"] == [] and t["judge"] == []
    )  # tables need headers, not a defect


def test_t1_missing_is_not_treated_as_clean():
    d = F.decide_triage(_item(), _outcomes(T1=None), F.compute_p1("x" * 300, _item(), None))
    assert d["signals"] == ["t1_missing"] and d["judge"] == ["t1_missing"]
    assert F.decide_triage(_item(), _outcomes(), None)["signals"] == ["t1_missing"]


def test_compute_p1_uses_position_t1():
    text = "p" * 100 + ROW_TEXT + "s" * 100
    assert F.compute_p1(text, _item(), {"risposta": ROW_TEXT})["status"] == "in_span"
    assert F.compute_p1(text, _item(), {"risposta": "NON_TROVATO"})["status"] == "not_found"
    assert F.compute_p1(text, _item(), None) == {"status": "missing"}


def test_header_changed():
    d = F.decide_triage(_item(), _outcomes(T6={"righe": [3, 2, 2]}), IN_SPAN)
    assert d["header"] == {"ids": [2, 3], "span": [15, 41], "before": [2]}
    assert d["signals"] == ["header_changed"] and d["judge"] == ["header"]
    assert F.needs_judge(d)


def test_header_same_as_current_does_nothing():
    d = F.decide_triage(_item(), _outcomes(T6={"righe": [2]}), IN_SPAN)
    assert d["header"] is None and d["signals"] == []
    # nonexistent IDs are dropped: [2, 9] -> [2] = current
    assert F.decide_triage(_item(), _outcomes(T6={"righe": [9, 2]}), IN_SPAN)["signals"] == []
    # no header before or now
    empty = _item(current_header_ids=[], current_header=None)
    assert F.decide_triage(empty, _outcomes(T6={"righe": []}), IN_SPAN)["signals"] == []


def test_non_contiguous_header():
    d = F.decide_triage(_item(), _outcomes(T6={"righe": [1, 3]}), IN_SPAN)  # 1 and 3 non-consecutive
    assert d["header"] is None
    assert d["signals"] == ["non_contiguous_header"] and d["judge"] == [
        "non_contiguous_header"
    ]
    # consecutive but not contiguous in text (contiguous_next False): 3 and 4
    assert F.decide_triage(_item(), _outcomes(T6={"righe": [3, 4]}), IN_SPAN)["signals"] == [
        "non_contiguous_header"
    ]


def test_missing_header():
    d = F.decide_triage(_item(), _outcomes(T6={"righe": []}), IN_SPAN)
    assert d["signals"] == ["missing_header"] and d["judge"] == ["missing_header"]
    assert d["header"] is None
    # all IDs nonexistent: after filtering it is empty
    assert F.decide_triage(_item(), _outcomes(T6={"righe": [9]}), IN_SPAN)["signals"] == [
        "missing_header"
    ]


def test_header_ignored_without_valid_t6_or_for_puntuale():
    assert F.decide_triage(_item(), _outcomes(T6=None), IN_SPAN)["signals"] == []
    assert (
        F.decide_triage(_item(), _outcomes(T6={"righe": ["2"]}), IN_SPAN)["signals"] == []
    )  # invalid
    assert F.decide_triage(_item("puntuale"), _outcomes(T6={"righe": [3]}), IN_SPAN)["signals"] == []
    assert (
        F.decide_triage(_item(cand_headers=[]), _outcomes(T6={"righe": [3]}), IN_SPAN)["signals"]
        == []
    )


def test_autonomy_rewrite_with_missing():
    d = F.decide_triage(_item(), _outcomes(T2={"autonoma": "no", "manca": "emittente"}), IN_SPAN)
    assert d["rewrite"] == {
        "reasons": ["autonomy"],
        "missing": "emittente",
        "scope": None,
        "title": None,
    }
    assert d["discard"] is None and d["signals"] == [] and d["judge"] == []
    assert F.needs_judge(d)  # rewrite alone sends item to judge


@pytest.mark.parametrize("missing", ["altro", "nulla"])
def test_unclear_autonomy_does_not_rewrite(missing):
    d = F.decide_triage(_item(), _outcomes(T2={"autonoma": "no", "manca": missing}), IN_SPAN)
    assert d["rewrite"] is None
    assert d["signals"] == ["unclear_autonomy"] and d["judge"] == ["unclear_autonomy"]


def test_autonomy_yes_does_nothing():
    d = F.decide_triage(_item(), _outcomes(T2={"autonoma": "si", "manca": "anno"}), IN_SPAN)
    assert d["rewrite"] is None and d["signals"] == []


@pytest.mark.parametrize(
    ("names", "expected"),
    [("no", True), ("si", False), ("non_applicabile", False), ("incerto", False)],
)
def test_scope_only_with_t3b_no(names, expected):
    outcomes = _outcomes(T3a={"titolo": 2, "ambito": "segmento"}, T3b={"nomina": names})
    d = F.decide_triage(_item(), outcomes, IN_SPAN)
    if expected:
        assert d["rewrite"] == {
            "reasons": ["scope"],
            "missing": None,  # T2 is autonomous: missing is only set with autonomy reason
            "scope": "segmento",
            "title": "Segmento Europa",
        }
    else:
        assert d["rewrite"] is None


def test_scope_group_or_unclear_ignored_and_title_zero_is_none():
    for scope in ("gruppo", "non_chiaro"):
        outcomes = _outcomes(T3a={"titolo": 2, "ambito": scope}, T3b={"nomina": "no"})
        assert F.decide_triage(_item(), outcomes, IN_SPAN)["rewrite"] is None
    outcomes = _outcomes(T3a={"titolo": 0, "ambito": "controllata_paese"}, T3b={"nomina": "no"})
    r = F.decide_triage(_item(), outcomes, IN_SPAN)["rewrite"]
    assert r["title"] is None and r["scope"] == "controllata_paese"


def test_autonomy_and_scope_combined():
    outcomes = _outcomes(
        T2={"autonoma": "no", "manca": "segmento"},
        T3a={"titolo": 1, "ambito": "societa_singola"},
        T3b={"nomina": "no"},
    )
    r = F.decide_triage(_item(), outcomes, IN_SPAN)["rewrite"]
    assert r == {
        "reasons": ["autonomy", "scope"],
        "missing": "segmento",
        "scope": "societa_singola",
        "title": "Spain",
    }


@pytest.mark.parametrize("status", ["outside", "straddling", "not_found", "missing"])
def test_rewrite_inadmissible_when_t1_not_in_span(status):
    outcomes = _outcomes(T2={"autonoma": "no", "manca": "oggetto"})
    d = F.decide_triage(_item("tabella"), outcomes, {"status": status})
    assert d["rewrite"] is None and d["discard"] is None  # rewrite never discards by itself
    assert (
        "rewrite_inadmissible" in d["signals"] and "unrepairable_defect" in d["judge"]
    )
    assert F.needs_judge(d)


def test_judge_reasons_unique_and_ordered():
    outcomes = _outcomes(T6={"righe": []}, T2={"autonoma": "no", "manca": "nulla"})
    d = F.decide_triage(_item("tabella"), outcomes, {"status": "outside"})
    assert d["judge"] == ["t1_outside", "missing_header", "unclear_autonomy"]
    assert len(d["judge"]) == len(set(d["judge"]))


def test_needs_judge_and_sampling():
    assert not F.needs_judge(
        {"discard": None, "judge": [], "header": None, "rewrite": None}
    )
    assert F.needs_judge(
        {"discard": None, "judge": ["t1_outside"], "header": None, "rewrite": None}
    )
    assert F.needs_judge(
        {"discard": None, "judge": [], "header": {"ids": [2]}, "rewrite": None}
    )
    assert F.needs_judge(
        {"discard": None, "judge": [], "header": None, "rewrite": {"reasons": ["scope"]}}
    )
    assert not F.needs_judge(
        {"discard": "index", "judge": ["t1_outside"], "header": None, "rewrite": None}
    )


def test_sample_clean_reproducible_and_order_independent():
    gids = [f"i{n:04d}" for n in range(1, 101)]
    a = F.sample_clean(gids)
    assert len(a) == 10 and a == sorted(a) and set(a) <= set(gids)
    assert F.sample_clean(list(reversed(gids))) == a
    assert F.sample_clean(set(gids)) == a  # sets have non-deterministic iteration order across runs
    assert F.sample_clean(gids, seed=1) != a
    assert F.sample_clean(gids, rate=0.25) != a and len(F.sample_clean(gids, rate=0.25)) == 25


def test_sample_clean_rounding_and_edge_cases():
    assert len(F.sample_clean([f"g{n}" for n in range(3)])) == 1  # at least one when non-empty
    assert len(F.sample_clean([f"g{n}" for n in range(25)])) == 2  # round(2.5) = 2
    assert F.sample_clean([]) == [] and F.sample_clean(["g1"], rate=0) == []
    assert F.sample_clean(["g1", "g1"]) == ["g1"]
    assert len(F.sample_clean(["g1", "g2"], rate=5.0)) == 2  # never more than items


def test_select_for_judge_combines_action_sample_and_controls():
    clean = {"discard": None, "judge": [], "header": None, "rewrite": None}
    actions = {
        "i0001": {**clean, "judge": ["t1_outside"]},
        "i0002": {**clean, "discard": "index", "judge": []},
        "i0003": clean,
        "i0004": clean,
        "i0005": {**clean, "rewrite": {"reasons": ["scope"]}},
        "i0009": {**clean, "judge": ["t1_outside"]},  # control: labeled "control"
    }
    s = F.select_for_judge(actions, {"i0009", "i0010"}, rate=0.5)
    assert s["i0001"] == "action" and s["i0005"] == "action"
    assert s["i0009"] == "control" and s["i0010"] == "control"  # i0010 even without action
    assert "i0002" not in s  # discarded by code: not sent to judge
    assert [g for g, p in s.items() if p == "sample"] in (["i0003"], ["i0004"])  # 1 of 2 clean
    assert list(s) == sorted(s)
    assert s == F.select_for_judge(
        dict(reversed(list(actions.items()))), {"i0010", "i0009"}, rate=0.5
    )


def test_gid_from_id_and_header_text_from_ids():
    assert [F.gid_from_id(t) for t in ("i0001r_R1", "i0001v_T3b", "i0001g_J", "i0001_T1")] == [
        "i0001"
    ] * 4
    assert F.header_text_from_ids(_item(), [3, 2]) == "Dec 23 Dec 22 ⏎ mn Published"


# ----------------------------------------------------------------------------------- check_rewrite

ACT_SCOPE = {
    "rewrite": {
        "reasons": ["autonomy", "scope"],
        "missing": "emittente",
        "scope": "segmento",
        "title": "Segmento Europa",
    }
}


def test_check_rewrite_valid():
    new_q = "Quanto valgono i ricavi netti del segmento Europa di Acme nel 2023?"
    assert F.check_rewrite(_item("puntuale"), new_q, ACT_SCOPE) == (True, {})


def test_check_rewrite_empty_or_unchanged():
    for new_q in ("", "   ", None, "quanto  VALGONO i ricavi netti nel 2023?", _item()["question"]):
        ok, failed = F.check_rewrite(_item(), new_q, ACT_SCOPE)
        assert not ok and failed == {"empty_or_unchanged": True}


def test_check_rewrite_too_long():
    new_q = _item()["question"] + " segmento Europa" * 15
    ok, failed = F.check_rewrite(_item(), new_q, ACT_SCOPE)
    assert (
        not ok and failed["too_long"]["max"] == len(_item()["question"]) + F.EXTRA_LENGTH
    )
    # exact boundary passes check (i)
    limit = _item()["question"] + "x" * F.EXTRA_LENGTH
    assert "too_long" not in F.check_rewrite(_item(), limit, ACT_SCOPE)[1]


def test_check_rewrite_loses_original_words():
    ok, failed = F.check_rewrite(
        _item(), "Quanto vale Acme nel segmento Europa?", ACT_SCOPE
    )
    assert not ok and failed["words_lost"]["retained"] < F.RETAINED_WORDS_THRESHOLD
    # 3 of 4 content words: 75% = at threshold, passes
    item = _item(question="Quanto valgono i ricavi netti consolidati?", ctx_extended="Acme Europa")
    assert (
        "words_lost"
        not in F.check_rewrite(item, "Quanto valgono i ricavi netti di Acme?", ACT_SCOPE)[1]
    )


def test_check_rewrite_invented_and_allowed_numbers():
    ok, failed = F.check_rewrite(
        _item(), "Quanto valgono i ricavi netti del segmento Europa nel 2023 e nel 2019?", ACT_SCOPE
    )
    assert not ok and failed["invented_numbers"] == ["2019"]
    # a new number is allowed if it is in metadata (2023 absent from original) ...
    item = _item(question="Quanto valgono i ricavi netti?")
    assert F.check_rewrite(
        item, "Quanto valgono i ricavi netti di Acme nel 2023?", ACT_SCOPE
    ) == (True, {})
    # ... in the selected title ...
    az = {"rewrite": {"reasons": ["scope"], "title": "Segmento Europa 2019"}}
    assert F.check_rewrite(
        item, "Quanto valgono i ricavi netti del segmento Europa 2019?", az
    )[0]
    # ... or in extended context (1,234 -> 1 and 234)
    item2 = _item(question="Quanto valgono i ricavi netti?", meta="Acme")
    assert F.check_rewrite(item2, "Quanto valgono i ricavi netti 234 Europa?", ACT_SCOPE)[0]
    assert (
        "invented_numbers"
        in F.check_rewrite(item2, "Quanto valgono i ricavi netti 999 Europa?", ACT_SCOPE)[1]
    )


def test_check_rewrite_new_words_must_be_in_document():
    new_q = "Quanto valgono i ricavi netti del segmento Marte Giove Saturno nel 2023?"
    ok, failed = F.check_rewrite(_item(), new_q, ACT_SCOPE)
    assert not ok and failed["words_not_in_doc"] == ["giove", "marte", "saturno"]
    # 60% of new words in doc is enough: europa, acme, segmento present; "pianeta" not (3/4 = 75%)
    new_q2 = "Quanto valgono i ricavi netti del segmento Europa di Acme pianeta nel 2023?"
    assert F.check_rewrite(_item(), new_q2, ACT_SCOPE) == (True, {})


def test_check_rewrite_matches_tokens_not_substrings():
    # "anno" is a substring of "annual" (in context) but not a word in the document
    ok, failed = F.check_rewrite(
        _item(), "Quanto valgono i ricavi netti anno nel 2023?", ACT_SCOPE
    )
    assert not ok and failed["words_not_in_doc"] == ["anno"]


def test_check_rewrite_normalizes_ligatures_and_markers():
    # context has "signiﬁcant" (ligature ﬁ): plain spelling must match
    item = _item(question="Quanto sono i ricavi netti?", meta="Acme")
    assert F.check_rewrite(
        item, "Quanto sono i ricavi netti significant Europa?", ACT_SCOPE
    ) == (True, {})
    # ⟦ ⟧ ⏎ adjacent to context words do not break tokenization
    item2 = _item(question="Quanto sono i ricavi netti?", meta="Acme", ctx_extended="⟦Europa⟧⏎Spagna")
    assert F.check_rewrite(item2, "Quanto sono i ricavi netti Europa Spagna?", ACT_SCOPE)[0]


@pytest.mark.parametrize(
    "phrase",
    [
        "secondo il testo",
        "nel testo",
        "secondo il passo",
        "in the passage",
        "according to the text",
    ],
)
def test_check_rewrite_text_references(phrase):
    new_q = f"Quanto valgono i ricavi netti di Acme nel 2023 {phrase}?"
    ok, failed = F.check_rewrite(_item(), new_q, ACT_SCOPE)
    assert not ok and failed["text_reference"] == phrase


def test_check_rewrite_reference_removed_and_replaced_passes():
    item = _item(question="Secondo il testo, quanto valgono i ricavi netti nel 2023?")
    assert F.check_rewrite(
        item, "Quanto valgono i ricavi netti di Acme nel 2023?", ACT_SCOPE
    ) == (True, {})


# -------------------------------------------------------------------------------------- prompt R1


def test_prompt_r1_content():
    az = {
        "rewrite": {
            "reasons": ["autonomy", "scope"],
            "missing": "emittente",
            "scope": "segmento",
            "title": "Segmento Europa",
        }
    }
    p = F.prompt_r1(_item(), az)
    assert p.startswith(R.INSTRUCTIONS)
    assert _item()["question"] in p and _item()["ctx_marked"] in p and _item()["meta"] in p
    assert "<titolo_ambito>Segmento Europa</titolo_ambito>" in p
    assert "emittente" in p and "segmento" in p
    assert (
        '"domanda"' in p and "stessa lingua" in p and "secondo il passo" in p
    )  # prohibition is in the prompt
    # no title, only autonomy with text reference: no title tag and replacement instruction
    az2 = {
        "rewrite": {
            "reasons": ["autonomy"],
            "missing": "rimando_al_testo",
            "scope": None,
            "title": None,
        }
    }
    p2 = F.prompt_r1(_item(), az2)
    assert "<titolo_ambito>" not in p2 and "rimanda al testo" in p2


def test_task_r1():
    c = F.task_r1(_item(), ACT_SCOPE)
    assert c["id"] == "g001r_R1" and c["model"] == R.MODEL_LUNA and c["thinking"] == "low"
    assert c["tools"] == ["none"] and c["timeout"] == 120 and c["retries"] == 0
    assert F.gid_from_id(c["id"]) == "g001"


# ----------------------------------------------------------------------------------------- verify


def test_verify_tasks_ids_prefixes_and_prompts():
    new_q = "Quanto valgono i ricavi netti del segmento Europa di Acme nel 2023?"
    c = F.verify_tasks(_item(), new_q, '{"titolo": 2, "ambito": "segmento"}')
    assert [x["id"] for x in c] == ["g001v_T1", "g001v_T2", "g001v_T3b"]
    assert all(
        x["model"] == R.MODEL_LUNA
        and x["thinking"] == "low"
        and x["retries"] == 0
        and x["tools"] == ["none"]
        and x["timeout"] == 120
        for x in c
    )
    assert all(new_q in x["prompt"] and _item()["question"] not in x["prompt"] for x in c)
    assert '{"titolo": 2, "ambito": "segmento"}' in c[2]["prompt"]
    assert all(x["prompt"].startswith(R.INSTRUCTIONS) for x in c)
    # prefix differs from gid, and suffix is a key in VOCABULARY
    assert {x["id"].split("_")[0] for x in c} == {"g001v"} and all(
        x["id"].split("_", 1)[1] in R.VOCABULARY for x in c
    )
    # without scope reason (t3a_text None), no T3b
    assert [x["id"] for x in F.verify_tasks(_item(), new_q, None)] == ["g001v_T1", "g001v_T2"]


def test_rewritten_item_does_not_mutate_original():
    it = _item()
    nxt = F.rewritten_item(it, "Other question?")
    assert nxt["question"] == "Other question?" and it["question"] != nxt["question"]
    assert nxt["ctx_blind"] == it["ctx_blind"]


def test_verify_ok():
    az_a = {"rewrite": {"reasons": ["autonomy"]}}
    az_b = {"rewrite": {"reasons": ["autonomy", "scope"]}}
    t1, t2 = {"status": "in_span"}, {"autonoma": "si", "manca": "nulla"}
    assert F.verify_ok(az_a, t1, t2, None) == (True, {})
    assert F.verify_ok(az_a, t1, t2, {"nomina": "no"}) == (
        True,
        {},
    )  # T3b only counts with scope reason
    assert F.verify_ok(az_b, t1, t2, {"nomina": "si"}) == (True, {})
    assert F.verify_ok(az_b, t1, t2, {"nomina": "no"}) == (False, {"T3bv": "no"})
    assert F.verify_ok(az_b, t1, t2, None) == (False, {"T3bv": "missing"})
    assert F.verify_ok(az_a, {"status": "outside"}, t2, None) == (False, {"T1v": "outside"})
    assert F.verify_ok(az_a, None, t2, None) == (False, {"T1v": "missing"})
    assert F.verify_ok(az_a, t1, {"autonoma": "no", "manca": "anno"}, None) == (
        False,
        {"T2v": "no"},
    )
    ok, failed = F.verify_ok(az_b, {"status": "not_found"}, None, {"nomina": "incerto"})
    assert not ok and failed == {"T1v": "not_found", "T2v": "missing", "T3bv": "incerto"}


# ------------------------------------------------------------------------------------------ judge

FORBIDDEN_SIGNALS = (
    "t1_",
    "unclear_autonomy",
    "header_changed",
    "non_contiguous_header",
    "missing_header",
    "unrepairable_defect",
    "rewrite_inadmissible",
)


def test_prompt_judge_without_proposal():
    p = F.prompt_judge(_item(), {"judge": ["t1_outside"]}, None, None)
    assert p.startswith(R.INSTRUCTIONS)
    assert '"scelta":"originale"|"scarta"' in p and "NON c'e' nessuna proposta" in p
    assert "<domanda_proposta>" not in p and "<intestazione_proposta>" not in p
    assert (
        "<intestazione_attuale>Dec 23 Dec 22</intestazione_attuale>" in p
    )  # table: header is part of the answer
    assert (
        "<domanda>Quanto valgono i ricavi netti nel 2023?</domanda>" in p
        and _item()["ctx_extended"] in p
    )
    assert '"corretta"' in p and "Sii severo" in p and "parziale" in p and "25 parole" in p


def test_prompt_judge_with_proposed_question_and_header():
    p = F.prompt_judge(_item(), None, "Domanda nuova di Acme?", "Dec 23 ⏎ mn Published")
    assert "<domanda_proposta>Domanda nuova di Acme?</domanda_proposta>" in p
    assert "<intestazione_proposta>Dec 23 ⏎ mn Published</intestazione_proposta>" in p
    assert (
        '"scelta":"nuova"|"originale"|"scarta"' in p
        and "la domanda proposta e l'intestazione di colonna proposta" in p
    )
    assert "NON c'e' nessuna proposta" not in p


def test_prompt_judge_only_one_of_two_proposals():
    only_q = F.prompt_judge(_item(), None, "New?", None)
    assert "<domanda_proposta>" in only_q and "<intestazione_proposta>" not in only_q
    assert "la domanda proposta al posto" in only_q
    only_hdr = F.prompt_judge(_item(), None, None, "Dec 23 ⏎ mn Published")
    assert "<domanda_proposta>" not in only_hdr and "<intestazione_proposta>" in only_hdr
    assert '"scelta":"nuova"|"originale"|"scarta"' in only_hdr


def test_prompt_judge_puntuale_has_no_current_header_and_item_without_header():
    assert "<intestazione_attuale>" not in F.prompt_judge(_item("puntuale"), None, None, None)
    assert "(nessuna)" in F.prompt_judge(_item(current_header=None), None, None, None)


def test_prompt_judge_is_blind_to_verdicts():
    action = {
        "signals": [
            "t1_outside",
            "header_changed",
            "unclear_autonomy",
            "rewrite_inadmissible",
        ],
        "judge": ["t1_outside", "header", "unrepairable_defect", "unclear_autonomy"],
        "rewrite": {
            "reasons": ["autonomy"],
            "missing": "emittente",
            "scope": None,
            "title": None,
        },
        "header": {"ids": [2, 3], "span": [15, 41], "before": [2]},
    }
    for new_q, hdr in ((None, None), ("New?", "Dec 23"), ("New?", None)):
        p = F.prompt_judge(_item(), action, new_q, hdr)
        assert not [s for s in FORBIDDEN_SIGNALS if s in p], p
        assert "emittente" not in p.replace("emittente,", "")  # R1 reason is not shown
    # action does not change the prompt: same input -> same prompt (stable cache)
    assert F.prompt_judge(_item(), action, None, None) == F.prompt_judge(
        _item(), {}, None, None
    )


def test_task_judge():
    c = F.task_judge(_item(), {}, "New?", None)
    assert c["id"] == "g001g_J" and c["model"] == R.MODEL_SOL and c["thinking"] == "medium"
    assert c["tools"] == ["none"] and c["timeout"] == 300 and c["retries"] == 0
    assert c["prompt"] == F.prompt_judge(_item(), {}, "New?", None)


def test_parse_judgment_valid_and_nuova_without_proposal():
    out = {"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}
    assert F.parse_judgment(out, True) == out
    assert F.parse_judgment(out, False) is None  # never remapped
    assert F.parse_judgment({**out, "scelta": "originale"}, False)["scelta"] == "originale"
    assert F.parse_judgment({**out, "corretta": "maybe"}, True) is None
    assert F.parse_judgment({"corretta": "si"}, True) is None and F.parse_judgment(None, True) is None
    assert F.parse_judgment({**out, "extra": 1}, True) == out  # extra keys ignored


def test_vocabulary_r1_and_j():
    assert R.valid_output("R1", {"domanda": "x?"}) and not R.valid_output("R1", {"domanda": 3})
    assert not R.valid_output("R1", {}) and not R.valid_output("R1", None)
    j = {"corretta": "parziale", "autonoma": "no", "scelta": "scarta", "motivo": "m"}
    assert R.valid_output("J", j)
    for key, val in (
        ("corretta", "idk"),
        ("autonoma", "maybe"),
        ("scelta", "other"),
        ("motivo", 1),
    ):
        assert not R.valid_output("J", {**j, key: val})
    assert not R.valid_output("J", {k: v for k, v in j.items() if k != "motivo"})


# --------------------------------------------------------------------------- script (no models)


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "gpt_review.py"
    spec = importlib.util.spec_from_file_location("gpt_review_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_valid_output_by_suffix():
    s = _script()
    assert s.valid_output("i0001r_R1", '{"domanda": "x?"}')
    assert s.valid_output("i0001v_T3b", '{"nomina": "si"}')
    assert s.valid_output(
        "i0001g_J", '{"corretta":"si","autonoma":"si","scelta":"originale","motivo":"m"}'
    )
    assert not s.valid_output("i0001g_J", '{"corretta":"si"}')
    assert not s.valid_output("i0001_ZZ", "{}") and not s.valid_output("no_dash_x", "{}")
    assert not s.valid_output("nothing", "{}")


TEXT = (
    "Generic intro. " * 40
    + "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
    + " Generic tail." * 40
)
SENTENCE = "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _fake_item(gid: str, question: str) -> dict:
    s = TEXT.index(SENTENCE)
    e = s + len(SENTENCE)
    return {
        "gid": gid, "qid": f"sy-{gid}", "doc_id": "d1", "type": "puntuale", "language": "it", "question": question,
        "answer": SENTENCE, "span": [s, e], "header_span": None, "current_header": None, "window": [s - 100, e + 100],
        "ctx_blind": R.narrow_context(TEXT, (s, e), marked=False),
        "ctx_marked": R.narrow_context(TEXT, (s, e)),
        "ctx_extended": R.extended_context(TEXT, (s - 100, e + 100), (s, e)),
        "titles": [{"id": 1, "text": "Segmento Europa", "source": "heading"}],
        "meta": "Acme S.p.A. — Bilancio (2023)", "cand_headers": [], "current_header_ids": [], "d3": False,
    }  # fmt: skip


@pytest.fixture
def work(tmp_path, monkeypatch):
    """Fake OUT with 3 items (to repair, clean, control), triage and doc; ``run_tasks`` mocked."""
    s = _script()
    out = tmp_path / "out"
    (tmp_path / "extracted" / "d1").mkdir(parents=True)
    out.mkdir()
    (tmp_path / "extracted" / "d1" / "text.txt").write_text(TEXT, encoding="utf-8")
    items = [
        _fake_item("i0001", "Quanto sono i ricavi netti nel 2023?"),
        _fake_item("i0002", "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"),
        _fake_item("i0003", "Quanto sono i ricavi netti di Acme nel 2023?"),
    ]
    _write_jsonl(out / "items.jsonl", items)
    (out / "phase1.json").write_text(
        json.dumps(
            {"labeled": ["i0001", "i0002"], "controls": ["i0003"], "phase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    key = {
        g: {"qid": f"sy-{g}", "label": None, "control": None} for g in ("i0001", "i0002")
    }
    key["i0003"] = {
        "qid": "sy-i0003",
        "label": None,
        "control": {"question_qid": "a", "answer_qid": "b"},
    }
    (out / "key.json").write_text(json.dumps(key), encoding="utf-8")

    def ok(output):
        return {"status": "ok", "source": "run", "output": output}

    clean = {
        "T1": ok({"risposta": SENTENCE}), "T2": ok({"autonoma": "si", "manca": "nulla"}),
        "T3a": ok({"titolo": 1, "ambito": "gruppo"}), "T3b": ok({"nomina": "non_applicabile"}), "T4": ok({"tipo": "frase"}),
    }  # fmt: skip
    to_repair = {
        **clean,
        "T2": ok({"autonoma": "no", "manca": "emittente"}),
        "T3a": ok({"titolo": 1, "ambito": "segmento"}),
        "T3b": ok({"nomina": "no"}),
    }
    # i0003: an earlier row with out-of-vocabulary outputs, then the latest row (which wins)
    old = {**clean, "T4": ok({"tipo": "frammento"}), "T3b": ok({"nomina": "nessun_titolo"})}
    _write_jsonl(
        out / "triage.jsonl",
        [{"gid": "i0003", "set": "phase1a", **old}]
        + [
            {"gid": "i0001", "set": "phase1", **to_repair},
            {"gid": "i0002", "set": "phase1", **clean},
        ]
        + [{"gid": "i0003", "set": "phase1", **clean}],
    )
    for name, value in (
        ("OUT", out), ("EXTRACTED", tmp_path / "extracted"), ("KEY", out / "key.json"), ("ACTIONS", out / "actions.jsonl"),
        ("REWRITES", out / "rewrites.jsonl"), ("VERIFY", out / "verify.jsonl"), ("JUDGE", out / "judge.jsonl"),
    ):  # fmt: skip
        monkeypatch.setattr(s, name, value)
    calls: list[str] = []
    new_q = "Quanto sono i ricavi netti del segmento Europa di Acme nel 2023?"

    def fake(tasks, work_dir, budget, **kw):
        results = {}
        for c in tasks:
            calls.append(c["id"])
            suffix = c["id"].split("_", 1)[1]
            outputs = {
                "R1": json.dumps({"domanda": new_q}),
                "T1": json.dumps({"risposta": SENTENCE}),
                "T2": json.dumps({"autonoma": "si", "manca": "nulla"}),
                "T3b": json.dumps({"nomina": "si"}),
                "J": json.dumps(
                    {"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}
                ),
            }
            results[c["id"]] = {"status": "ok", "output": outputs[suffix], "source": "run"}
        return {"results": results, "stopped": None, "executed": len(tasks), "cached": 0}

    monkeypatch.setattr(s.RR, "run_tasks", fake)
    return s, out, calls, new_q


def test_script_triage_latest_row_wins_and_drops_out_of_vocab(work):
    s, out, _, _ = work
    triage, dropped = s.load_triage()
    assert triage["i0003"]["T4"] == {"tipo": "frase"} and triage["i0003"]["T3b"] == {
        "nomina": "non_applicabile"
    }
    assert dropped == {}
    # if the LATEST row has an out-of-vocabulary output, it becomes None and is counted
    _write_jsonl(
        out / "triage.jsonl",
        [
            {
                "gid": "i0009",
                "set": "x",
                "T4": {"status": "ok", "source": "run", "output": {"tipo": "frammento"}},
            }
        ],
    )
    triage, dropped = s.load_triage()
    assert triage["i0009"]["T4"] is None and dropped == {"T4": 1}


def test_script_decide_writes_actions_where_requested_and_dry_run_writes_nothing(
    work, tmp_path, capsys
):
    s, out, calls, _ = work
    path = tmp_path / "elsewhere" / "actions.jsonl"
    assert s.main(["decide", "--set", "phase1", "--actions", str(path), "--dry-run"]) == 0
    assert not path.exists() and not (out / "actions.jsonl").exists()
    assert s.main(["decide", "--set", "phase1", "--actions", str(path)]) == 0
    actions = {
        r["gid"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }
    assert set(actions) == {"i0001", "i0002", "i0003"}
    assert actions["i0001"]["rewrite"] == {
        "reasons": ["autonomy", "scope"],
        "missing": "emittente",
        "scope": "segmento",
        "title": "Segmento Europa",
    }
    assert actions["i0002"]["rewrite"] is None and actions["i0002"]["judge"] == []
    assert (
        not (out / "actions.jsonl").exists() and calls == []
    )  # no model, no file in OUT
    text = capsys.readouterr().out
    assert "to judge: 3 = action 1 + clean sample 1" in text and "controls 1" in text


def test_script_repair_verify_judge_without_models(work, capsys):
    s, out, calls, new_q = work
    assert s.main(["decide", "--set", "phase1", "--actions", str(out / "actions.jsonl")]) == 0
    # dry-run: estimate and no calls, no files written
    assert s.main(["repair", "--set", "phase1", "--dry-run"]) == 0
    assert (
        calls == []
        and not (out / "rewrites.jsonl").exists()
        and not (out / "lavoro").exists()
    )
    # repair
    assert s.main(["repair", "--set", "phase1"]) == 0
    assert calls == ["i0001r_R1"]
    row = json.loads((out / "rewrites.jsonl").read_text(encoding="utf-8"))
    assert row == {"gid": "i0001", "new": new_q, "ok": True, "checks": {}}
    # verify
    assert s.main(["verify", "--set", "phase1"]) == 0
    assert calls[1:] == ["i0001v_T1", "i0001v_T2", "i0001v_T3b"]
    v = json.loads((out / "verify.jsonl").read_text(encoding="utf-8"))
    assert v == {
        "gid": "i0001",
        "new": new_q,  # verified question (judge accepts only if it matches)
        "T1v": "in_span",
        "T2v": "si",
        "T3bv": "si",
        "ok": True,
        "checks": {},
    }
    # judge: i0001 (action), i0003 (control), i0002 (sample: 1 of 1 clean, at least one)
    assert s.main(["judge", "--set", "phase1"]) == 0
    rows = {
        r["gid"]: r
        for r in map(json.loads, (out / "judge.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert {g: r["why"] for g, r in rows.items()} == {
        "i0001": "action",
        "i0002": "sample",
        "i0003": "control",
    }
    assert rows["i0001"]["proposal"] == {"question": True, "header": False}
    assert rows["i0002"]["proposal"] == {"question": False, "header": False}
    assert rows["i0001"]["scelta"] == "nuova" and rows["i0001"]["corretta"] == "si"
    # fake returns "nuova" even without proposal: must be recorded as invalid, never remapped
    for g in ("i0002", "i0003"):
        assert rows[g]["scelta"] is None and rows[g]["error"] == "invalid_output"
    j = [c for c in calls if c.endswith("g_J")]
    assert sorted(j) == ["i0001g_J", "i0002g_J", "i0003g_J"]
    assert "invalid outputs: 2" in capsys.readouterr().out
    # re-running merges by gid without duplicates
    assert s.main(["judge", "--set", "phase1"]) == 0
    assert len((out / "judge.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_script_repair_records_failed_check_names(work, monkeypatch, capsys):
    """Regression: ``failed.update(checks)`` added list values to int Counter counts and raised TypeError."""
    s, out, _, _ = work
    # two items to repair: TypeError only happened on the second update (Counter was non-empty)
    triage_rows = [json.loads(r) for r in (out / "triage.jsonl").read_text(encoding="utf-8").splitlines()]
    row1 = next(r for r in triage_rows if r["gid"] == "i0001")
    _write_jsonl(out / "triage.jsonl", triage_rows + [{**row1, "gid": "i0002"}])
    assert s.main(["decide", "--set", "phase1", "--actions", str(out / "actions.jsonl")]) == 0
    # rewrite with invented number (9876 not in metadata, title, or context)
    bad = "Quanto sono i ricavi netti del segmento Europa nel 2023, pari a 9876 milioni?"

    def fake(tasks, work_dir, budget, **kw):
        results = {
            c["id"]: {"status": "ok", "output": json.dumps({"domanda": bad}), "source": "run"}
            for c in tasks
        }
        return {"results": results, "stopped": None, "executed": len(tasks), "cached": 0}

    monkeypatch.setattr(s.RR, "run_tasks", fake)
    assert s.main(["repair", "--set", "phase1"]) == 0  # previously: TypeError
    rows = {
        r["gid"]: r
        for r in map(json.loads, (out / "rewrites.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert set(rows) == {"i0001", "i0002"}
    for r in rows.values():
        assert r["ok"] is False and r["new"] == bad
        assert r["checks"]["invented_numbers"] == ["9876"]
    text = capsys.readouterr().out
    assert "ok 0" in text and "'invented_numbers': 2" in text  # check NAMES counted


def test_script_judge_without_verified_rewrite_omits_proposed_question(work):
    s, out, calls, new_q = work
    s.main(["decide", "--set", "phase1", "--actions", str(out / "actions.jsonl")])
    _write_jsonl(
        out / "rewrites.jsonl", [{"gid": "i0001", "new": new_q, "ok": True, "checks": {}}]
    )
    _write_jsonl(
        out / "verify.jsonl",
        [
            {
                "gid": "i0001",
                "new": new_q,
                "T1v": "outside",
                "T2v": "si",
                "T3bv": "si",
                "ok": False,
                "checks": {"T1v": "outside"},
            }
        ],
    )
    assert _proposals_to_judge(s)["i0001"] is None  # unverified rewrite: no proposal


def _proposals_to_judge(s) -> dict[str, str | None]:
    """Run ``judge`` and return, per gid, which proposed question was shown to the judge."""
    captured: dict[str, str | None] = {}
    orig = s.RF.task_judge

    def spy(item, az, new_q_, hdr):
        captured[item["gid"]] = new_q_
        return orig(item, az, new_q_, hdr)

    s.RF.task_judge = spy
    try:
        assert s.main(["judge", "--set", "phase1"]) == 0
    finally:
        s.RF.task_judge = orig
    return captured


def _prepare_through_verify(s, out):
    assert s.main(["decide", "--set", "phase1", "--actions", str(out / "actions.jsonl")]) == 0
    assert s.main(["repair", "--set", "phase1"]) == 0
    assert s.main(["verify", "--set", "phase1"]) == 0


def test_script_new_decide_after_rewrite_does_not_break_verify_and_removes_proposal(work):
    s, out, calls, new_q = work
    _prepare_through_verify(s, out)
    assert _proposals_to_judge(s)["i0001"] == new_q  # baseline: rewritten, verified, proposed
    # a new `decide` removes `rewrite` from the item, while rewrites/verify still have the old ok row
    actions = [
        json.loads(r) for r in (out / "actions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for a in actions:
        if a["gid"] == "i0001":
            a["rewrite"] = None
    _write_jsonl(out / "actions.jsonl", actions)
    n_before = len(calls)
    assert s.main(["verify", "--set", "phase1"]) == 0  # no TypeError on old rows
    assert len(calls) == n_before  # and no task for item that no longer needs a rewrite
    assert _proposals_to_judge(s)["i0001"] is None


def test_script_new_rewrite_not_yet_verified_does_not_reach_judge(work):
    s, out, calls, new_q = work
    _prepare_through_verify(s, out)
    # `repair` re-run with another R1 prompt: new question ok, but verify ok is for the previous one
    other = "Quanto sono i ricavi netti del segmento Europa nel 2023 per Acme?"
    _write_jsonl(
        out / "rewrites.jsonl", [{"gid": "i0001", "new": other, "ok": True, "checks": {}}]
    )
    assert _proposals_to_judge(s)["i0001"] is None
    # after re-running `verify` on the new question, the proposal returns
    assert s.main(["verify", "--set", "phase1"]) == 0
    assert json.loads((out / "verify.jsonl").read_text(encoding="utf-8"))["new"] == other
    assert _proposals_to_judge(s)["i0001"] == other


def test_proposed_question_requires_action_rewrite_and_verify_on_same_question():
    az = {"rewrite": {"reasons": ["autonomy"]}}
    rw = {"gid": "g", "new": "Q?", "ok": True, "checks": {}}
    vf = {"gid": "g", "new": "Q?", "ok": True, "checks": {}}
    assert F.proposed_question(az, rw, vf) == "Q?"
    assert F.proposed_question({"rewrite": None}, rw, vf) is None  # action no longer rewrites
    assert F.proposed_question(None, rw, vf) is None
    assert F.proposed_question(az, {**rw, "ok": False}, vf) is None
    assert F.proposed_question(az, rw, {**vf, "ok": False}) is None
    assert (
        F.proposed_question(az, rw, {**vf, "new": "Other?"}) is None
    )  # verification of another question
    assert F.proposed_question(az, rw, {k: v for k, v in vf.items() if k != "new"}) is None
    assert F.proposed_question(az, None, vf) is None and F.proposed_question(az, rw, None) is None
    assert F.proposed_question(az, {**rw, "new": None}, {**vf, "new": None}) is None


# ============================================================================== tiers and advisor

LUNA, TERRA, SOL = R.MODEL_LUNA, R.MODEL_TERRA, R.MODEL_SOL


def _agrees(value) -> dict:
    return {"base": value, "advisor": value, "agrees": True}


def _check(**kw) -> dict:
    """Row of ``check_l1.jsonl`` where advisor agrees on everything, with overrides."""
    return {
        "gid": "g001",
        "why": "touched",
        "T1": _agrees("in_span"),
        "T2": _agrees("si"),
        "T4": _agrees("riga_tabella"),
        **kw,
    }


def _disagrees(base, advisor) -> dict:
    return {"base": base, "advisor": advisor, "agrees": False}


def _spy(s, monkeypatch, new_q: str, override: dict[str, str] | None = None):
    """Replace ``run_tasks``: record tasks and kwargs, return valid (or overridden) outputs."""
    seen: list[dict] = []
    options: list[dict] = []
    outputs = {
        "R1": json.dumps({"domanda": new_q}),
        "T1": json.dumps({"risposta": SENTENCE}),
        "T2": json.dumps({"autonoma": "si", "manca": "nulla"}),
        "T3a": json.dumps({"titolo": 1, "ambito": "gruppo"}),
        "T3b": json.dumps({"nomina": "si"}),
        "T4": json.dumps({"tipo": "frase"}),
        "J": json.dumps({"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}),
    }

    def fake(tasks, work_dir, budget, **kw):
        options.append(kw)
        results = {}
        for c in tasks:
            seen.append(c)
            out = (override or {}).get(c["id"]) or outputs[c["id"].split("_", 1)[1]]
            results[c["id"]] = {"status": "ok", "output": out, "source": "run"}
        return {"results": results, "stopped": None, "executed": len(tasks), "cached": 0}

    monkeypatch.setattr(s.RR, "run_tasks", fake)
    return seen, options


def _with_triage_r1t(out: Path) -> None:
    """Triage for tier r1t (copy of r1 triage, just to place the file in the right folder)."""
    (out / "r1t").mkdir()
    shutil.copy(out / "triage.jsonl", out / "r1t" / "triage.jsonl")


def _rows(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


# ---------------------------------------------------------------------- tiers in phase tasks


def test_task_r1_verify_and_judge_take_tier():
    r1t = F.task_r1(_item(), ACT_SCOPE, tier="r1t")
    assert (r1t["model"], r1t["thinking"], r1t["timeout"]) == (TERRA, "low", 120)
    assert r1t["id"] == "g001r_R1" and r1t["prompt"] == F.task_r1(_item(), ACT_SCOPE)["prompt"]
    new_q = "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"
    v = {c["id"]: c for c in F.verify_tasks(_item(), new_q, '{"titolo": 2}', tier="r1t")}
    assert list(v) == ["g001v_T1", "g001v_T2", "g001v_T3b"]
    assert [(v[t]["model"], v[t]["thinking"]) for t in v] == [
        (LUNA, "low"),
        (LUNA, "low"),
        (TERRA, "low"),
    ]
    j = F.task_judge(_item(), {}, "New?", None, tier="r1t")
    assert (j["model"], j["thinking"], j["timeout"]) == (SOL, "medium", 300)


def test_legacy_signatures_without_tier_equal_r1():
    new_q = "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"
    assert F.task_r1(_item(), ACT_SCOPE) == F.task_r1(_item(), ACT_SCOPE, tier="r1")
    assert F.verify_tasks(_item(), new_q, "{}") == F.verify_tasks(
        _item(), new_q, "{}", tier="r1"
    )
    assert F.task_judge(_item(), {}, "N?", None) == F.task_judge(
        _item(), {}, "N?", None, tier="r1"
    )
    assert {c["model"] for c in F.verify_tasks(_item(), new_q, "{}")} == {LUNA}
    assert F.decide_triage(_item(), _outcomes(), IN_SPAN) == F.decide_triage(
        _item(), _outcomes(), IN_SPAN, None
    )
    for f in (F.task_r1, F.verify_tasks, F.task_judge, R.triage_tasks):
        assert inspect.signature(f).parameters["tier"].default == "r1"


# --------------------------------------------------------------------------- decide with advisor


def test_advisor_disagreements_only_count_when_agrees_is_false():
    assert F.advisor_disagreements(None) == [] and F.advisor_disagreements({}) == []
    assert F.advisor_disagreements(_check()) == []
    c = _check(T4=_disagrees("frase", "indice"), T1=_disagrees("in_span", "outside"))
    assert F.advisor_disagreements(c) == ["T1", "T4"]  # fixed order T1, T2, T4
    # incomparable (None) or task not requested: not a disagreement
    nd = _check(T1={"base": "missing", "advisor": "in_span", "agrees": None}, T4=None)
    assert F.advisor_disagreements(nd) == []


def test_decide_with_disagreement_adds_signal_and_reason_and_sends_to_judge():
    d = F.decide_triage(_item(), _outcomes(), IN_SPAN, _check(T2=_disagrees("si", "no")))
    assert d["signals"] == ["advisor_disagrees_T2"] and d["judge"] == ["advisor_disagrees"]
    # no automatic edit: no discard, no header, no rewrite
    assert d["discard"] is None and d["header"] is None and d["rewrite"] is None
    assert F.needs_judge(d)
    assert F.select_for_judge({"g001": d}, set(), 0.0) == {"g001": "action"}


def test_multiple_disagreements_single_judge_reason_and_one_signal_per_task():
    c = _check(T1=_disagrees("in_span", "outside"), T4=_disagrees("riga_tabella", "frase"))
    d = F.decide_triage(_item(), _outcomes(), IN_SPAN, c)
    assert d["signals"] == ["advisor_disagrees_T1", "advisor_disagrees_T4"]
    assert d["judge"] == ["advisor_disagrees"]


def test_disagreement_does_not_alter_other_rules():
    c = _check(T1=_disagrees("in_span", "not_found"))
    outcomes = _outcomes(T2={"autonoma": "no", "manca": "emittente"})
    base = F.decide_triage(_item(), outcomes, IN_SPAN)
    with_c = F.decide_triage(_item(), outcomes, IN_SPAN, c)
    assert with_c["rewrite"] == base["rewrite"] and with_c["rewrite"] is not None
    assert with_c["header"] == base["header"] and with_c["discard"] == base["discard"]
    assert with_c["judge"] == base["judge"] + ["advisor_disagrees"]
    assert with_c["signals"] == base["signals"] + ["advisor_disagrees_T1"]
    # an item with t1_outside already has its reason: disagreement is appended without duplicates
    d = F.decide_triage(_item(), _outcomes(), {"status": "outside"}, c)
    assert d["judge"] == ["t1_outside", "advisor_disagrees"]


def test_incomparable_is_not_a_disagreement_in_decide():
    nd = _check(T2={"base": "si", "advisor": None, "agrees": None})
    d = F.decide_triage(_item(), _outcomes(), IN_SPAN, nd)
    assert d["signals"] == [] and d["judge"] == [] and not F.needs_judge(d)


def test_item_discarded_as_index_stays_discarded_with_disagreement_as_trace():
    c = _check(T4=_disagrees("indice", "frase"))
    d = F.decide_triage(_item(), _outcomes(T4={"tipo": "indice"}), IN_SPAN, c)
    assert d["discard"] == "index" and d["signals"] == ["index", "advisor_disagrees_T4"]
    assert d["judge"] == [] and not F.needs_judge(d)


def _clean_action() -> dict:
    return {"discard": None, "signals": [], "judge": [], "header": None, "rewrite": None}


def test_is_touched_ignores_advisor_signals_and_reasons():
    clean = _clean_action()
    assert not F.is_touched(None) and not F.is_touched({}) and not F.is_touched(clean)
    advisor_only = {**clean, "signals": ["advisor_disagrees_T1"], "judge": ["advisor_disagrees"]}
    assert not F.is_touched(advisor_only)
    for field, val in (
        ("discard", "index"),
        ("signals", ["t1_outside"]),
        ("judge", ["t1_outside"]),
        ("header", {"ids": [2]}),
        ("rewrite", {"reasons": ["scope"]}),
    ):
        assert F.is_touched({**clean, field: val}), field
    assert F.is_touched({**advisor_only, "signals": ["advisor_disagrees_T1", "t1_outside"]})


# --------------------------------------------------------------------------------- advisor: tasks


def test_advisor_tasks_ids_model_and_prompts_identical_to_triage():
    cs = F.advisor_tasks(_item("puntuale"))
    assert [c["id"] for c in cs] == ["g001c_T1", "g001c_T2", "g001c_T4"]
    for c in cs:
        assert (c["model"], c["thinking"]) == (TERRA, "low") == R.ADVISOR
        assert c["tools"] == ["none"] and c["retries"] == 0 and c["timeout"] == 120
        assert F.gid_from_id(c["id"]) == "g001"
    triage = {c["id"]: c for c in R.triage_tasks([_item("puntuale")])}
    for name in ("T1", "T2", "T4"):  # blind: same prompt, no triage output inside
        prompt = next(c["prompt"] for c in cs if c["id"].endswith(name))
        assert prompt == triage[f"g001_{name}"]["prompt"] and "{{" not in prompt


def test_advisor_t4_only_when_needed():
    assert F.needs_advisor_t4(_item()) and not F.needs_advisor_t4(_item(d3=True))
    assert [c["id"] for c in F.advisor_tasks(_item(), with_t4=False)] == ["g001c_T1", "g001c_T2"]


def test_advisor_is_always_terra_even_in_r1_tier():
    assert R.ADVISOR == (R.MODEL_TERRA, "low")
    triage_r1 = R.tier_model("r1", "T1")  # in r1 triage is Luna: advisor is stronger
    assert triage_r1 == (R.MODEL_LUNA, "low") and triage_r1 != R.ADVISOR


# -------------------------------------------------------------------------------- advisor: sample


def test_select_for_advisor_touched_plus_reproducible_sample():
    gids = [f"i{n:04d}" for n in range(1, 101)]
    actions = {g: _clean_action() for g in gids}
    for g in gids[:10]:
        actions[g] = {**_clean_action(), "signals": ["t1_outside"], "judge": ["t1_outside"]}
    s = F.select_for_advisor(actions, gids, 0.2)
    touched = {g for g, p in s.items() if p == "touched"}
    sample = {g for g, p in s.items() if p == "sample"}
    assert touched == set(gids[:10]) and len(sample) == round(0.2 * 90) and not touched & sample
    assert list(s) == sorted(s)
    # reproducible, order-independent, and identical to sample_clean over the same items
    assert s == F.select_for_advisor(actions, gids, 0.2)
    assert s == F.select_for_advisor(actions, list(reversed(gids)), 0.2)
    assert sample == set(F.sample_clean(gids[10:], 0.2))
    other = F.select_for_advisor(actions, gids, 0.2, seed=1)
    assert {g for g, p in other.items() if p == "sample"} != sample


def test_select_for_advisor_rate_one_takes_all_and_zero_only_touched():
    gids = [f"i{n:04d}" for n in range(1, 21)]
    actions = {g: _clean_action() for g in gids}
    actions["i0003"] = {**_clean_action(), "rewrite": {"reasons": ["scope"]}}
    all_sel = F.select_for_advisor(actions, gids, 1.0)
    assert set(all_sel) == set(gids) and all_sel["i0003"] == "touched"
    assert sum(p == "sample" for p in all_sel.values()) == 19
    assert F.select_for_advisor(actions, gids, 0.0) == {"i0003": "touched"}
    # items without action count among the rest (with rate 1.0 all are included)
    assert set(F.select_for_advisor({}, gids, 1.0)) == set(gids)
    assert F.select_for_advisor({}, gids, 0.0) == {}


def test_select_for_advisor_unchanged_after_decide_absorbs_check():
    gids = ["i0001", "i0002", "i0003", "i0004"]
    before = {g: _clean_action() for g in gids}
    absorbed = {
        **_clean_action(),
        "signals": ["advisor_disagrees_T1"],
        "judge": ["advisor_disagrees"],
    }
    after = {**before, "i0002": absorbed}
    for rate in (0.0, 0.5, 1.0):
        assert F.select_for_advisor(after, gids, rate) == F.select_for_advisor(before, gids, rate)


# --------------------------------------------------------------------- advisor: compare and rates

TEXT_C = "p" * 100 + ROW_TEXT + "s" * 100


def test_compare_advisor_agreement_disagreement_and_incomparable():
    base = {
        "T1": {"risposta": ROW_TEXT},
        "T2": {"autonoma": "si", "manca": "nulla"},
        "T4": {"tipo": "riga_tabella"},
    }
    ok = F.compare_advisor(TEXT_C, _item(), base, base, why="touched")
    assert ok == _check()  # matches check_l1.jsonl format
    # T1 agrees if STATUS is the same (even with a different text slice in span)
    part = F.compare_advisor(
        TEXT_C, _item(), base, {**base, "T1": {"risposta": "Net revenues 1,234"}}
    )
    assert part["T1"] == _agrees("in_span")
    dis = {
        "T1": {"risposta": "NON_TROVATO"},
        "T2": {"autonoma": "no", "manca": "anno"},
        "T4": {"tipo": "frase"},
    }
    d = F.compare_advisor(TEXT_C, _item(), base, dis)
    assert d["T1"] == _disagrees("in_span", "not_found")
    assert d["T2"] == _disagrees("si", "no") and d["T4"] == _disagrees("riga_tabella", "frase")
    assert F.advisor_disagreements(d) == ["T1", "T2", "T4"]
    # missing outputs from advisor or triage: agrees is None, never False
    missing = F.compare_advisor(TEXT_C, _item(), base, {"T1": None, "T2": None, "T4": None})
    assert missing["T1"] == {"base": "in_span", "advisor": "missing", "agrees": None}
    assert missing["T2"] == {"base": "si", "advisor": None, "agrees": None}
    assert F.advisor_disagreements(missing) == []
    no_base = F.compare_advisor(TEXT_C, _item(), {"T1": None, "T2": None, "T4": None}, base)
    assert all(no_base[t]["agrees"] is None for t in ("T1", "T2", "T4"))
    # T4 not requested
    assert F.compare_advisor(TEXT_C, _item(), base, base, with_t4=False)["T4"] is None


def test_agreement_rates_by_task_and_gid_filter():
    rows = [
        _check(gid="a", why="touched"),
        _check(gid="b", why="sample", T1=_disagrees("in_span", "outside"), T4=None),
        _check(
            gid="c",
            why="sample",
            T1={"base": "missing", "advisor": "outside", "agrees": None},
            T2=_disagrees("si", "no"),
        ),
        _check(gid="outside", why="touched", T1=_disagrees("a", "b")),
    ]
    t = F.agreement_rates(rows, ["a", "b", "c"])
    assert (t["n_items"], t["with_disagreement"], t["touched"], t["sample"]) == (3, 2, 1, 2)
    assert t["by_task"]["T1"] == {
        "n": 2,
        "agrees": 1,
        "disagrees": 1,
        "incomparable": 1,
        "rate": 0.5,
    }
    assert t["by_task"]["T2"] == {
        "n": 3,
        "agrees": 2,
        "disagrees": 1,
        "incomparable": 0,
        "rate": 0.6667,
    }
    assert t["by_task"]["T4"] == {
        "n": 2,
        "agrees": 2,
        "disagrees": 0,
        "incomparable": 1,
        "rate": 1.0,
    }
    assert F.agreement_rates(rows)["n_items"] == 4  # unfiltered: all
    empty = F.agreement_rates([])
    assert empty["n_items"] == 0 and empty["by_task"]["T1"]["rate"] is None


# --------------------------------------------------------------- script: per-tier files & commands


def test_script_file_paths_by_tier(work):
    s, out, *_ = work
    assert s.path_for("actions") == out / "actions.jsonl" == s.ACTIONS  # r1: in OUT as always
    for name, f in s.RESULT_FILES.items():
        assert s.path_for(name, "r1") == out / f
        assert s.path_for(name, "r1t") == out / "r1t" / f
    assert s.path_for("check", "r1t") == out / "r1t" / "check_l1.jsonl"
    assert s.tier_kw("r1") == {} and s.tier_kw("r1t") == {"tier": "r1t"}
    with pytest.raises(SystemExit, match="unknown tier"):
        s.path_for("actions", "zzz")
    assert not (out / "r1t").exists()  # computing a path creates nothing


def test_script_plan_by_tier_counts_tasks_and_tokens_by_model(work, capsys):
    s, out, calls, _ = work
    assert s.main(["plan", "triage", "--set", "phase1"]) == 0
    r1 = json.loads(capsys.readouterr().out)
    assert s.main(["plan", "triage", "--set", "phase1", "--tier", "r1t"]) == 0
    r1t = json.loads(capsys.readouterr().out)
    assert r1["tasks"] == r1t["tasks"] == 15 and set(r1["by_model"]) == {LUNA}
    assert r1["by_model"][LUNA]["tasks"] == 15
    # 3 puntuale items: T1 T2 T4 Luna (9), T3a T3b Terra (6)
    assert r1t["by_model"][LUNA]["tasks"] == 9 and r1t["by_model"][TERRA]["tasks"] == 6
    assert sum(m["estimated_tokens"] for m in r1t["by_model"].values()) == r1t["estimated_tokens"]
    assert r1t["estimated_tokens"] == r1["estimated_tokens"] and r1t["sol_calls"] == 0
    assert calls == [] and not (out / "r1t").exists()


def test_script_run_triage_with_tier_writes_to_subfolder(work, monkeypatch):
    s, out, _, new_q = work
    seen, options = _spy(s, monkeypatch, new_q)
    before = (out / "triage.jsonl").read_bytes()
    assert s.main(["run", "triage", "--set", "phase1", "--tier", "r1t"]) == 0
    assert (out / "triage.jsonl").read_bytes() == before  # r1 results are not overwritten
    rows = _rows(out / "r1t" / "triage.jsonl")
    assert [r["gid"] for r in rows] == ["i0001", "i0002", "i0003"]
    assert set(rows[0]) >= {"T1", "T3a", "T4"}
    assert [o["tier"] for o in options] == ["r1t"]
    model = {c["id"]: c["model"] for c in seen}
    assert model["i0001_T1"] == model["i0001_T4"] == LUNA
    assert model["i0001_T3a"] == model["i0001_T3b"] == TERRA
    assert (out / "lavoro").exists() and not (out / "r1t" / "lavoro").exists()  # shared lavoro/


def test_script_r1_files_stay_in_out_and_passed_tier_is_r1(work, monkeypatch):
    s, out, _, new_q = work
    seen, options = _spy(s, monkeypatch, new_q)
    assert s.main(["run", "triage", "--set", "phase1"]) == 0
    assert all(o["tier"] == "r1" for o in options)
    assert {c["model"] for c in seen} == {LUNA} and not (out / "r1t").exists()
    assert len(_rows(out / "triage.jsonl")) == 4 + 3  # 4 earlier rows + 3 new, appended


def test_script_full_chain_on_tier_does_not_touch_r1_files(work, monkeypatch):
    s, out, _, new_q = work
    _with_triage_r1t(out)
    seen, options = _spy(s, monkeypatch, new_q)
    for cmd in ("decide", "repair", "verify", "judge"):
        assert s.main([cmd, "--set", "phase1", "--tier", "r1t"]) == 0, cmd
    for name in ("actions", "rewrites", "verify", "judge"):
        assert (out / "r1t" / f"{name}.jsonl").exists(), name
        assert not (out / f"{name}.jsonl").exists(), name
    assert [c["id"] for c in seen if c["id"].endswith("R1")] == ["i0001r_R1"]
    model = {c["id"]: (c["model"], c["thinking"]) for c in seen}
    assert model["i0001r_R1"] == (TERRA, "low")
    assert model["i0001v_T1"] == model["i0001v_T2"] == (LUNA, "low")
    assert model["i0001v_T3b"] == (TERRA, "low")
    assert model["i0001g_J"] == (SOL, "medium")
    assert options and all(o["tier"] == "r1t" for o in options)
    # r1 chain (default) still works in OUT and writes root files
    assert s.main(["decide", "--set", "phase1"]) == 0 and (out / "actions.jsonl").exists()


def test_script_missing_tier_triage_gives_clear_error(work):
    s, out, *_ = work
    with pytest.raises(SystemExit, match="missing .*r1t.*triage.jsonl"):
        s.main(["decide", "--set", "phase1", "--tier", "r1t"])
    assert not (out / "r1t" / "actions.jsonl").exists()


# ---------------------------------------------------------------------------------- script: check


def test_script_check_agreement_disagreement_and_tier_files(work, monkeypatch, capsys):
    s, out, _, new_q = work
    _with_triage_r1t(out)
    seen, options = _spy(
        s,
        monkeypatch,
        new_q,
        {
            "i0001c_T2": json.dumps(
                {"autonoma": "si", "manca": "nulla"}
            ),  # triage: no -> T2 disagreement
            "i0002c_T4": json.dumps({"tipo": "indice"}),  # triage: frase -> T4 disagreement
            "i0003c_T1": json.dumps(
                {"risposta": "NON_TROVATO"}
            ),  # triage: in_span -> T1 disagreement
        },
    )
    assert (
        s.main(["check", "--set", "phase1", "--tier", "r1t"]) == 0
    )  # rate 1.0 by default
    expected = [f"i000{n}c_{t}" for n in (1, 2, 3) for t in ("T1", "T2", "T4")]
    assert [c["id"] for c in seen] == expected
    assert all((c["model"], c["thinking"]) == (TERRA, "low") for c in seen)
    assert options[-1]["tier"] == "r1t"
    rows = {r["gid"]: r for r in _rows(out / "r1t" / "check_l1.jsonl")}
    assert set(rows) == {"i0001", "i0002", "i0003"}
    assert not (out / "check_l1.jsonl").exists() and not (out / "actions.jsonl").exists()
    assert (
        rows["i0001"]["T2"] == _disagrees("no", "si") and rows["i0001"]["T1"]["agrees"] is True
    )
    assert rows["i0002"]["T4"] == _disagrees("frase", "indice")
    assert rows["i0002"]["T2"]["agrees"] is True
    assert rows["i0003"]["T1"] == _disagrees("in_span", "not_found")
    assert {r["why"] for r in rows.values()} == {
        "sample"
    }  # without actions nobody is "touched"
    text = capsys.readouterr().out
    for exp in (
        "T1: agreement 66.7% (2/3)",
        "T2: agreement 66.7% (2/3)",
        "T4: agreement 66.7% (2/3)",
        "items with at least one disagreement: 3/3",
    ):
        assert exp in text, exp

    # decide on the tier absorbs that tier's check: signal + reason, no other changes
    assert s.main(["decide", "--set", "phase1", "--tier", "r1t"]) == 0
    actions = {r["gid"]: r for r in _rows(out / "r1t" / "actions.jsonl")}
    assert actions["i0002"]["signals"] == ["advisor_disagrees_T4"]
    assert actions["i0002"]["judge"] == ["advisor_disagrees"]
    assert actions["i0003"]["signals"] == ["advisor_disagrees_T1"]
    assert actions["i0001"]["signals"][-1] == "advisor_disagrees_T2" and actions["i0001"]["rewrite"]
    assert all(a["discard"] is None and a["header"] is None for a in actions.values())
    assert F.needs_judge(actions["i0002"]) and "advisor check:" in capsys.readouterr().out
    # same decide on r1 does not see r1t's check
    assert s.main(["decide", "--set", "phase1"]) == 0
    assert not any(
        x.startswith("advisor_") for r in _rows(out / "actions.jsonl") for x in r["signals"]
    )


def test_script_decide_explicit_check_must_exist(work, tmp_path):
    s, out, *_ = work
    with pytest.raises(SystemExit, match="missing check file"):
        s.main(["decide", "--set", "phase1", "--check", str(tmp_path / "missing.jsonl")])
    _write_jsonl(tmp_path / "c.jsonl", [_check(gid="i0002", T4=_disagrees("frase", "indice"))])
    assert s.main(["decide", "--set", "phase1", "--check", str(tmp_path / "c.jsonl")]) == 0
    actions = {r["gid"]: r for r in _rows(out / "actions.jsonl")}
    assert actions["i0002"]["judge"] == ["advisor_disagrees"] and actions["i0003"]["judge"] == []


def test_script_check_reproducible_rate_and_touched_stable_after_decide(work, monkeypatch):
    s, out, _, new_q = work
    _with_triage_r1t(out)
    seen, _ = _spy(s, monkeypatch, new_q)
    assert (
        s.main(["decide", "--set", "phase1", "--tier", "r1t"]) == 0
    )  # i0001 is the only touched item
    assert s.main(["check", "--set", "phase1", "--tier", "r1t", "--rate", "0"]) == 0
    assert [c["id"] for c in seen] == ["i0001c_T1", "i0001c_T2", "i0001c_T4"]
    rows = _rows(out / "r1t" / "check_l1.jsonl")
    assert [(r["gid"], r["why"]) for r in rows] == [("i0001", "touched")]
    # rate 0.5 over the 2 untouched items: 1 item, always the same on every run
    choices = []
    for _ in range(2):
        seen.clear()
        assert (
            s.main(["check", "--set", "phase1", "--tier", "r1t", "--rate", "0.5"]) == 0
        )
        choices.append(sorted({c["id"][:5] for c in seen}))
    assert choices[0] == choices[1] and len(choices[0]) == 2 and "i0001" in choices[0]
    # rate 1.0: all items in the set
    seen.clear()
    assert s.main(["check", "--set", "phase1", "--tier", "r1t", "--rate", "1.0"]) == 0
    assert sorted({c["id"][:5] for c in seen}) == ["i0001", "i0002", "i0003"]
    # rows are merged by gid without duplicates
    assert len(_rows(out / "r1t" / "check_l1.jsonl")) == 3


def test_script_check_invalid_advisor_output_is_not_a_disagreement(work, monkeypatch):
    s, out, _, new_q = work
    _with_triage_r1t(out)
    broken = {"i0001c_T1": "idk", "i0002c_T2": '{"autonoma": "maybe"}'}
    _spy(s, monkeypatch, new_q, broken)
    assert s.main(["check", "--set", "phase1", "--tier", "r1t"]) == 0
    rows = {r["gid"]: r for r in _rows(out / "r1t" / "check_l1.jsonl")}
    assert rows["i0001"]["T1"] == {"base": "in_span", "advisor": "missing", "agrees": None}
    assert rows["i0002"]["T2"] == {"base": "si", "advisor": None, "agrees": None}
    # only real disagreement is T2 of i0001 (triage: no, advisor: si); invalid outputs don't count
    assert [g for g, r in rows.items() if F.advisor_disagreements(r)] == ["i0001"]
    assert F.advisor_disagreements(rows["i0001"]) == ["T2"]
    assert s.main(["decide", "--set", "phase1", "--tier", "r1t"]) == 0
    signals = [x for r in _rows(out / "r1t" / "actions.jsonl") for x in r["signals"]]
    assert [x for x in signals if x.startswith("advisor_")] == ["advisor_disagrees_T2"]


def test_script_check_dry_run_writes_nothing_and_calls_no_models(work, monkeypatch, capsys):
    s, out, calls, new_q = work
    seen, _ = _spy(s, monkeypatch, new_q)
    # d3 true on i0002: code already discards as index, advisor T4 is skipped
    items = _rows(out / "items.jsonl")
    items[1]["d3"] = True
    _write_jsonl(out / "items.jsonl", items)
    assert s.main(["check", "--set", "phase1", "--tier", "r1t", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "WARNING" in text and "T4 skipped via d3 on 1" in text
    est = json.loads(text.split("check/phase1: ")[1].splitlines()[0])
    assert est["tasks"] == 8 and set(est["by_model"]) == {
        TERRA
    }  # 3 items x (T1, T2) + 2 T4
    assert seen == [] and calls == []
    assert not (out / "r1t").exists() and not (out / "lavoro").exists()


def test_script_check_without_triage_or_actions_in_real_run_stops(work, monkeypatch):
    s, out, _, new_q = work
    seen, _ = _spy(s, monkeypatch, new_q)
    with pytest.raises(SystemExit, match="missing .*triage.jsonl"):
        s.main(["check", "--set", "phase1", "--tier", "r1t"])
    _with_triage_r1t(out)
    with pytest.raises(SystemExit, match="missing .*actions.jsonl.*--rate 1.0"):
        s.main(["check", "--set", "phase1", "--tier", "r1t", "--rate", "0.3"])
    with pytest.raises(SystemExit, match="--rate must be between 0 and 1"):
        s.main(["check", "--set", "phase1", "--tier", "r1t", "--rate", "1.5"])
    assert seen == []
