"""Phase 1 assembly and evaluation: per-item state, final record, output files, report. No models."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from cr.data import repair_assemble as A

ROOT = Path(__file__).resolve().parents[1]

ROW = "Balance 229.9 173.2 12.0 414.1"
TEXT = f"Annual Report 2023\nCurrent Prepaid\nDeferred Total\n{ROW}\nSecond paragraph without numbers.\n"
S = TEXT.index(ROW)
E = S + len(ROW)
HO_S = TEXT.index("Deferred Total")  # current header: last line only
HO_E = HO_S + len("Deferred Total")
HN_S = TEXT.index("Current Prepaid")  # new header: both lines
HN_E = HO_E
OLD_HEADER = "Deferred Total"
NEW_HEADER = TEXT[HN_S:HN_E]
QUESTION = "Quanto vale il saldo?"
NEW_QUESTION = "Quanto vale il saldo prepagato di Alfa nel 2023?"

NEW_J = {"scelta": "nuova", "corretta": "si", "autonoma": "si", "motivo": "ok"}
ORIGINAL_J = {
    "scelta": "originale",
    "corretta": "si",
    "autonoma": "si",
    "motivo": "original is better",
}
R_OK = {"new": NEW_QUESTION, "ok": True}
V_OK = {"ok": True}
HDR_ACT = {"ids": [2, 3], "span": [HN_S, HN_E], "before": [3]}
RW_ACT = {"reasons": ["autonomy"], "missing": "emittente", "scope": None, "title": None}


def action(**kw) -> dict:
    return {
        "signals": [],
        "discard": None,
        "header": None,
        "rewrite": None,
        "judge": [],
        **kw,
    }


def judg(**kw) -> dict:
    return {**NEW_J, **kw}


# ----------------------------------------------------------------------------------- final_state


def _state(az, rw=None, vf=None, jg=None) -> tuple[str, str, list[str]]:
    s = A.final_state(az, rw, vf, jg)
    return s["status"], s["reason"], s["types"]


def test_state_pending_without_action_and_triage_discard():
    assert _state(None) == ("pending", "missing_action", [])
    # triage discard takes precedence even if a judgment says otherwise
    assert _state(action(discard="index"), jg=NEW_J) == ("discarded", "index", [])


def test_state_unchanged_without_proposal_or_judge():
    assert _state(action()) == ("unchanged", "no_edit", [])
    assert _state(action(signals=["t2_non_standalone"])) == ("unchanged", "no_edit", [])


def test_state_pending_when_judge_needed_and_missing():
    assert _state(action(judge=["sample"])) == ("pending", "missing: judge", [])
    assert _state(action(header=HDR_ACT)) == ("pending", "missing: judge", [])
    # rewrite not run yet / verify not run yet / rewrite rejected by code
    az = action(rewrite=RW_ACT)
    assert _state(az)[:2] == ("pending", "missing: rewrite, judge")
    assert _state(az, R_OK)[:2] == ("pending", "missing: verify, judge")
    assert _state(az, {"new": None, "ok": False})[:2] == ("pending", "missing: judge")


def test_state_judge_discards_and_keeps_original():
    az = action(header=HDR_ACT)
    assert _state(az, jg=judg(scelta="scarta", motivo="fragment")) == ("discarded", "fragment", [])
    assert _state(az, jg={"scelta": "scarta"})[:2] == ("discarded", "judge_discard")
    assert _state(az, jg=ORIGINAL_J) == ("unchanged", "edit_rejected", [])
    # judge is strict: keeping original when not clean discards it (triage false negatives)
    assert _state(az, jg={**ORIGINAL_J, "corretta": "parziale"})[:2] == (
        "discarded",
        "judge_not_clean",
    )
    assert _state(az, jg={**ORIGINAL_J, "autonoma": "no"})[:2] == ("discarded", "judge_not_clean")
    # clean item from 10% sample: no proposal, judgment only
    sample = action(judge=["sample"])
    assert _state(sample, jg=ORIGINAL_J) == ("unchanged", "judge_confirmed", [])
    assert _state(sample, jg={**ORIGINAL_J, "corretta": "no"})[:2] == (
        "discarded",
        "judge_not_clean",
    )
    assert _state(sample, jg=judg(scelta="scarta", motivo="vague"))[:2] == ("discarded", "vague")


def test_state_new_edited_with_right_types():
    assert _state(action(rewrite=RW_ACT), R_OK, V_OK, NEW_J) == (
        "edited",
        "judge_new",
        ["rewrite"],
    )
    assert _state(action(header=HDR_ACT), jg=NEW_J) == (
        "edited",
        "judge_new",
        ["header"],
    )
    az = action(rewrite=RW_ACT, header=HDR_ACT)
    assert _state(az, R_OK, V_OK, NEW_J)[2] == ["rewrite", "header"]
    # a rewrite present on disk but not requested by action is ignored
    assert _state(action(header=HDR_ACT), R_OK, V_OK, NEW_J)[2] == ["header"]


@pytest.mark.parametrize(
    ("rw", "vf"),
    [
        (R_OK, {"ok": False}),  # failed verification
        ({"new": NEW_QUESTION, "ok": False}, V_OK),  # code rejected rewrite
        ({"new": None, "ok": True}, V_OK),  # no question proposed
        ({"new": "   ", "ok": True}, V_OK),
    ],
)
def test_state_new_with_unverified_rewrite(rw, vf):
    assert _state(action(rewrite=RW_ACT), rw, vf, NEW_J) == (
        "discarded",
        "rewrite_unverified",
        [],
    )
    # with a header change too, only the header is applied
    st = _state(action(rewrite=RW_ACT, header=HDR_ACT), rw, vf, NEW_J)
    assert st == ("edited", "judge_new_rewrite_unverified", ["header"])


def test_state_new_but_upstream_phases_not_run():
    az = action(rewrite=RW_ACT)
    assert _state(az, None, None, NEW_J) == ("pending", "missing: rewrite", [])
    assert _state(az, R_OK, None, NEW_J) == ("pending", "missing: verify", [])
    # but if judge discards or keeps original, verify is not needed
    assert _state(az, R_OK, None, ORIGINAL_J)[0] == "unchanged"
    assert _state(az, R_OK, None, judg(scelta="scarta"))[0] == "discarded"


def test_state_new_without_any_proposal_and_unknown_choice():
    sample = action(judge=["sample"])
    assert _state(sample, jg=NEW_J) == ("unchanged", "no_proposal", [])
    assert _state(sample, jg={**NEW_J, "corretta": "no"})[:2] == (
        "discarded",
        "judge_not_clean",
    )
    assert _state(sample, jg=judg(scelta="idk"))[:2] == ("pending", "invalid_judge")


def test_state_edited_does_not_gate_on_new_judgment():
    # by contract: only unchanged items are discarded if judgment is not clean
    assert _state(action(header=HDR_ACT), jg=judg(corretta="parziale"))[0] == "edited"


# ---------------------------------------------------------------------------------- final_record


def _record(qid="q1", header=True) -> dict:
    spans = [[S, E]] + ([[HO_S, HO_E]] if header else [])
    return {
        "qid": qid, "doc_id": "d1", "type": "tabella", "question": QUESTION, "answer_char_spans": spans,
        "answer_text": ROW, "header_text": OLD_HEADER if header else None, "hop2": None, "language": "it",
        "generator": {"model": "m", "prompt_version": "p2"}, "window": [0, len(TEXT)], "pages": [1, 1],
        "teacher_filter": None, "split": "dev",
    }  # fmt: skip


def _item(gid="i0001", qid="q1") -> dict:
    return {
        "gid": gid, "qid": qid, "doc_id": "d1", "type": "tabella", "question": QUESTION, "answer": ROW,
        "span": [S, E], "header_span": [HO_S, HO_E], "current_header": OLD_HEADER,
    }  # fmt: skip


def _state_dict(types, status="edited") -> dict:
    return {"status": status, "reason": "judge_new", "types": types}


def test_final_record_new_header_literal_span_and_text():
    orig = _record()
    copy_orig = copy.deepcopy(orig)
    fin = A.final_record(
        orig,
        _item(),
        _state_dict(["header"]),
        None,
        action(header=HDR_ACT),
        NEW_J,
        TEXT,
    )
    assert orig == copy_orig  # original is not mutated
    assert fin["answer_char_spans"] == [[S, E], [HN_S, HN_E]]
    assert fin["header_text"] == NEW_HEADER == TEXT[HN_S:HN_E] and "\n" in fin["header_text"]
    assert fin["question"] == QUESTION  # question unchanged
    assert (
        fin["answer_text"] == ROW and fin["answer_char_spans"][0] == orig["answer_char_spans"][0]
    )
    assert fin["repair"] == {
        "version": "r1",
        "types": ["header"],
        "original_question": None,
        "original_header": OLD_HEADER,
        "original_header_span": [HO_S, HO_E],
        "judge": NEW_J,
    }


def test_final_record_rewrite_and_header_on_record_without_header():
    orig = _record(header=False)
    st = _state_dict(["rewrite", "header"])
    fin = A.final_record(
        orig, None, st, R_OK, action(rewrite=RW_ACT, header=HDR_ACT), NEW_J, TEXT
    )
    assert fin["question"] == NEW_QUESTION
    assert fin["answer_char_spans"] == [[S, E], [HN_S, HN_E]] and fin["header_text"] == NEW_HEADER
    assert fin["repair"]["original_question"] == QUESTION
    assert (
        fin["repair"]["original_header"] is None
        and fin["repair"]["original_header_span"] is None
    )
    assert fin["answer_text"] == ROW


def test_final_record_rewrite_only_preserves_header_and_span():
    orig = _record()
    fin = A.final_record(
        orig, _item(), _state_dict(["rewrite"]), R_OK, action(rewrite=RW_ACT), NEW_J
    )
    assert fin["question"] == NEW_QUESTION
    assert (
        fin["answer_char_spans"] == orig["answer_char_spans"]
        and fin["header_text"] == OLD_HEADER
    )
    assert fin["repair"]["original_header"] is None and fin["repair"]["types"] == ["rewrite"]
    assert {k: v for k, v in fin.items() if k not in ("question", "repair")} == {
        k: v for k, v in orig.items() if k != "question"
    }


def test_final_record_unchanged_is_copy_with_empty_repair():
    orig = _record()
    fin = A.final_record(
        orig, _item(), {"status": "unchanged", "reason": "x", "types": []}, None, action(), ORIGINAL_J
    )
    assert {k: v for k, v in fin.items() if k != "repair"} == orig and fin is not orig
    assert fin["repair"]["types"] == [] and fin["repair"]["judge"] == ORIGINAL_J
    assert fin["repair"]["original_question"] is None
    none_j = A.final_record(
        orig, None, {"status": "unchanged", "reason": "x", "types": []}, None, action(), None
    )
    assert none_j["repair"]["judge"] is None


def test_final_record_rejects_inconsistent_inputs():
    orig = _record()
    st = _state_dict(["header"])
    az = action(header=HDR_ACT)
    with pytest.raises(ValueError, match="requires document text"):
        A.final_record(orig, None, st, None, az, NEW_J, None)
    for span in ([5, 5], [HN_S, len(TEXT) + 1], [-1, 4], None):
        with pytest.raises(ValueError, match="invalid header span"):
            A.final_record(
                orig, None, st, None, action(header={"ids": [1], "span": span}), NEW_J, TEXT
            )
    with pytest.raises(ValueError, match="without new question"):
        A.final_record(
            orig, None, _state_dict(["rewrite"]), {"new": None, "ok": True}, action(), NEW_J
        )
    with pytest.raises(ValueError, match="mismatches"):
        A.final_record(orig, {**_item(), "span": [1, 2]}, st, None, az, NEW_J, TEXT)
    for status in ("discarded", "pending"):
        with pytest.raises(ValueError, match="invalid state"):
            A.final_record(orig, None, _state_dict([], status), None, az, NEW_J, TEXT)


# -------------------------------------------------------------------------------------- test set

# gid -> (label, defects, action, rewrite, verify, judge)
CASES = {
    "i0001": ("r0001", ["intestazione"], action(signals=["incomplete_header"], header=HDR_ACT), None, None, NEW_J),
    "i0002": ("r0002", ["ambito", "non_autonoma"], action(signals=["scope", "t2_non_standalone"], rewrite=RW_ACT), R_OK, V_OK, NEW_J),
    "i0003": ("r0003", ["indice"], action(signals=["index"], discard="index"), None, None, None),
    "i0004": ("r0004", ["frammento"], action(), None, None, None),
    "i0005": ("r0005", ["intestazione", "ambito"], action(signals=["incomplete_header"], header=HDR_ACT), None, None, NEW_J),
    "i0006": ("r0006", [], action(), None, None, None),
    "i0007": ("r0007", [], action(signals=["t2_non_standalone"], rewrite=RW_ACT), R_OK, V_OK, NEW_J),
    "i0008": ("r0008", ["duplicato_semantico"], action(judge=["sample"]), None, None, {**ORIGINAL_J, "corretta": "no"}),
    "i0009": ("r0009", ["non_autonoma"], action(signals=["t2_non_standalone"], rewrite=RW_ACT), R_OK, V_OK, ORIGINAL_J),
    "i0010": ("r0010", ["intestazione"], action(signals=["incomplete_header"], header=HDR_ACT), None, None, None),
}  # fmt: skip
# negative controls: qid belongs to a real record's question (chimera item)
CONTROLS = {
    "i0011": ("q1", action(signals=["t1_not_found"]), None, None, judg(scelta="scarta", motivo="answer_not_found")),
    "i0012": ("q2", action(rewrite=RW_ACT), R_OK, V_OK, NEW_J),
    "i0013": ("q3", action(signals=["t1_not_found"], discard="index"), None, None, None),
}  # fmt: skip


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _write_fixture(tmp_path: Path, *, phases: bool = True) -> dict:
    """Fake OUT dir (with or without phase files), dev, and text.txt; returns paths."""
    out, dev, extracted = tmp_path / "out", tmp_path / "dev.jsonl", tmp_path / "extracted"
    (extracted / "d1").mkdir(parents=True)
    (extracted / "d1" / "text.txt").write_text(TEXT, encoding="utf-8")
    originals = [_record(f"q{i}") for i in range(1, 11)]
    _jsonl(dev, originals)
    items, key, labels = [], {}, {}
    for g, (lbl, defects, *_rest) in CASES.items():
        qid = f"q{int(g[1:])}"
        items.append(_item(g, qid))
        key[g] = {"qid": qid, "label": lbl, "control": None}
        labels[g] = {"id": lbl, "verdict": {}, "defects": defects}
    for g, (qid, *_rest) in CONTROLS.items():
        items.append({**_item(g, qid), "answer": "answer from another record"})
        key[g] = {
            "qid": qid,
            "label": None,
            "control": {"question_qid": qid, "answer_qid": "q9"},
        }
    out.mkdir()
    _jsonl(out / "items.jsonl", items)
    (out / "key.json").write_text(json.dumps(key), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (out / "phase1.json").write_text(
        json.dumps(
            {"labeled": sorted(CASES), "controls": sorted(CONTROLS), "phase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    if phases:
        all_rows = [(g, c[2], c[3], c[4], c[5]) for g, c in CASES.items()] + [
            (g, c[1], c[2], c[3], c[4]) for g, c in CONTROLS.items()
        ]
        _jsonl(out / "actions.jsonl", [{"gid": g, **az} for g, az, *_ in all_rows])
        _jsonl(
            out / "rewrites.jsonl",
            [{"gid": g, "checks": {}, **rw} for g, _, rw, _, _ in all_rows if rw],
        )
        _jsonl(
            out / "verify.jsonl",
            [{"gid": g, "checks": {}, **vf} for g, _, _, vf, _ in all_rows if vf],
        )
        _jsonl(out / "judge.jsonl", [{"gid": g, **jg} for g, *_, jg in all_rows if jg])
        luna, sol = "openai-codex/gpt-6-luna", "openai-codex/gpt-6.2-sol"
        base = {
            "t": 1.0,
            "ts": "x",
            "status": "ok",
            "valid": True,
            "cache": 0,
            "reasoning": 0,
            "error": "",
        }
        _jsonl(
            out / "lavoro" / "registry.jsonl",
            [
                {**base, "id": "i0001_T1", "model": luna, "tokens": 100, "in": 90, "out": 10, "dur": 10.0},
                {**base, "id": "i0001_T2", "model": luna, "tokens": 50, "in": 40, "out": 10, "dur": 20.0},
                {**base, "id": "i0002r_R1", "model": luna, "tokens": 200, "in": 150, "out": 50, "dur": 30.0},
                {**base, "id": "i0002v_T1", "model": luna, "tokens": 80, "in": 70, "out": 10, "dur": 40.0},
                {**base, "id": "i0002g_J", "model": sol, "tokens": 1000, "in": 400, "out": 100, "reasoning": 500, "dur": 60.0},
                {**base, "id": "i0003_T4", "model": luna, "tokens": 0, "in": 0, "out": 0, "status": "failed", "valid": False, "dur": None},
                {**base, "id": "i0004_T2", "model": luna, "tokens": 10, "in": 5, "out": 5, "valid": False, "dur": 5.0},
                {**base, "id": "i0999_T1", "model": luna, "tokens": 7, "in": 7, "out": 0, "dur": 1.0},
            ],
        )  # fmt: skip
    return {"out": out, "dev": dev, "extracted": extracted}


def _load_and_assemble(p: dict, gids=None):
    es = A.load_outcomes(p["out"])
    originals = {r["qid"]: r for r in A.read_jsonl(p["dev"])}
    gids = gids or A.set_gids("phase1", es)
    res = A.assemble(
        gids, originals, es.items, es.key, es.actions, es.rewrites, es.verifications, es.judgments,
        A.doc_text_loader(p["extracted"]),
    )  # fmt: skip
    return es, originals, res


# -------------------------------------------------------------------------------------- assemble


def test_assemble_excludes_controls_and_splits_outcomes(tmp_path):
    p = _write_fixture(tmp_path)
    _, originals, (final, discarded, edits, pending) = _load_and_assemble(p)
    final_qids = [r["qid"] for r in final]
    # unchanged i0004 i0006 i0009; edited i0001 i0002 i0005 i0007; discarded i0003 i0008; pending i0010
    assert sorted(final_qids) == sorted(["q1", "q2", "q4", "q5", "q6", "q7", "q9"])
    assert [r["qid"] for r in discarded] == ["q3", "q8"]
    assert {r["discard_reason"] for r in discarded} == {"index", "judge_not_clean"}
    assert pending == ["i0010"]
    assert [m["gid"] for m in edits] == ["i0001", "i0002", "i0005", "i0007"]
    # no controls in any output (their qids collide with real records q1 q2 q3)
    assert len(final) + len(discarded) + len(pending) == 10
    assert all("discard_reason" not in r for r in final)
    # discarded = originals + discard_reason, nothing else
    assert {k: v for k, v in discarded[0].items() if k != "discard_reason"} == originals["q3"]


def test_assemble_edits_before_after_and_originals_untouched(tmp_path):
    p = _write_fixture(tmp_path)
    _, originals, (final, _, edits, _) = _load_and_assemble(p)
    by_gid = {m["gid"]: m for m in edits}
    m1, m2 = by_gid["i0001"], by_gid["i0002"]
    assert m1["types"] == ["header"] and m1["before"]["header_text"] == OLD_HEADER
    assert m1["after"]["header_text"] == NEW_HEADER and m1["after"]["answer_char_spans"][0] == [
        S,
        E,
    ]
    assert m2["types"] == ["rewrite"] and m2["before"]["question"] == QUESTION
    assert m2["after"]["question"] == NEW_QUESTION and m2["judge"]["scelta"] == "nuova"
    assert by_gid["i0005"]["types"] == ["header"]
    by_qid = {r["qid"]: r for r in final}
    for r in final:  # answer_text and row span never touched
        assert r["answer_text"] == ROW and r["answer_char_spans"][0] == [S, E]
    assert by_qid["q4"]["repair"]["types"] == [] and by_qid["q9"]["question"] == QUESTION
    assert originals["q1"]["header_text"] == OLD_HEADER  # dev file not mutated


def test_assemble_without_phase_files_leaves_all_pending(tmp_path):
    p = _write_fixture(tmp_path, phases=False)
    es, _, (final, discarded, edits, pending) = _load_and_assemble(p)
    assert es.actions is None and es.registry is None and es.judgments is None
    assert final == [] and discarded == [] and edits == []
    assert pending == sorted(CASES)  # controls don't appear here either


def test_load_outcomes_latest_row_per_gid_and_unreadable_lines(tmp_path):
    p = _write_fixture(tmp_path)
    with (p["out"] / "judge.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"gid": "i0001", **ORIGINAL_J}) + "\n")  # latest wins
        f.write('{"gid": "i0002", "scelta"\n')  # truncated line: skipped without crashing
    es = A.load_outcomes(p["out"])
    assert es.judgments["i0001"]["scelta"] == "originale" and es.judgments["i0002"]["scelta"] == "nuova"
    assert any("unreadable" in w for w in es.warnings)


def test_load_outcomes_without_base_files_tells_what_to_do(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="prepare"):
        A.load_outcomes(tmp_path / "empty")


def test_set_gids(tmp_path):
    es = A.load_outcomes(_write_fixture(tmp_path)["out"])
    assert A.set_gids("phase1a", es) == ["i0001"]
    assert len(A.set_gids("phase1", es)) == 13 and len(A.set_gids("all", es)) == 13
    with pytest.raises(ValueError):
        A.set_gids("idk", es)


# --------------------------------------------------------------------------------- registry/costs


def test_classify_call_distinguishes_triage_and_verify():
    assert A.classify_call("i0039_T1") == ("i0039", "triage", "T1")
    assert A.classify_call("i0039v_T1") == ("i0039", "verify", "T1")
    assert A.classify_call("i0039v_T3b") == ("i0039", "verify", "T3b")
    assert A.classify_call("i0039r_R1") == ("i0039", "rewrite", "R1")
    assert A.classify_call("i0039g_J") == ("i0039", "judge", "J")
    assert A.classify_call("i0039_T3a") == ("i0039", "triage", "T3a")
    assert A.classify_call("idk")[1] == "other"


def test_costs_by_model_phase_and_outside_set_rows(tmp_path):
    es = A.load_outcomes(_write_fixture(tmp_path)["out"])
    c = A.costs_from_registry(es.registry, set(A.set_gids("phase1", es)))
    assert c["registry_rows"] == 8 and c["outside_set_rows"] == 1  # i0999 not in set
    assert c["total"]["calls"] == 7 and c["total"]["tokens"] == 1440
    assert c["total"]["invalid"] == 2 and c["total"]["failed"] == 1
    assert c["total"]["median_duration"] == 25.0  # median of 10, 20, 30, 40, 60, 5 (None skipped)
    assert set(c["by_phase"]) == {"triage", "rewrite", "verify", "judge"}
    assert c["by_phase"]["triage"]["calls"] == 4 and c["by_phase"]["verify"]["tokens"] == 80
    sol = c["by_model"]["openai-codex/gpt-6.2-sol"]
    assert (
        sol["calls"] == 1
        and sol["reasoning"] == 500
        and sol["in"] == 400
        and sol["out"] == 100
    )
    assert set(c["by_task"]) >= {"triage/T1", "verify/T1", "judge/J", "rewrite/R1"}
    assert A.costs_from_registry(None, None) is None


# --------------------------------------------------------------------------------- defect_outcome


@pytest.mark.parametrize(
    ("defects", "state", "expected"),
    [
        (["intestazione"], ("edited", ["header"]), "repaired"),
        (["ambito"], ("edited", ["rewrite"]), "repaired"),
        (["non_autonoma"], ("edited", ["rewrite", "header"]), "repaired"),
        (["intestazione", "ambito"], ("edited", ["header"]), "partially_repaired"),
        (["intestazione", "ambito"], ("edited", ["rewrite", "header"]), "repaired"),
        (["ambito"], ("edited", ["header"]), "edited_mismatch"),
        (["indice"], ("edited", ["header"]), "edited_mismatch"),
        (["intestazione", "indice"], ("edited", ["header"]), "partially_repaired"),
        (["frammento"], ("discarded", []), "discarded"),
        (["frammento"], ("unchanged", []), "untouched"),
        (["intestazione"], ("pending", []), "pending"),
    ],
)
def test_defect_outcome(defects, state, expected):
    st = {"status": state[0], "reason": "x", "types": state[1]}
    assert A.defect_outcome(defects, st) == expected


def test_outcome_rejected_by_judge_only_for_edit_rejected():
    st = {"status": "unchanged", "reason": "edit_rejected", "types": []}
    assert A.defect_outcome(["ambito"], st) == "rejected_by_judge"
    assert A.defect_outcome(["ambito"], {**st, "reason": "judge_confirmed"}) == "untouched"


def test_goal_verdict_does_not_declare_success_with_pending_items():
    assert A.goal_verdict(True, True, 0) == "met"
    assert A.goal_verdict(False, True, 3) == "inconclusive (3 pending)"
    assert A.goal_verdict(False, False, 3) == "not met"
    assert A.goal_verdict(False, True, 0) == "not met"


# --------------------------------------------------------------------------------------- evaluate


def _eval(p: dict, set_name="phase1") -> dict:
    es = A.load_outcomes(p["out"])
    originals = {r["qid"]: r for r in A.read_jsonl(p["dev"])}
    return A.evaluate(
        es, A.set_gids(set_name, es), originals, A.doc_text_loader(p["extracted"]), set_name, "now"
    )


def test_evaluate_mixed_outcomes(tmp_path):
    rep = _eval(_write_fixture(tmp_path))
    assert rep["n_labeled"] == 10 and rep["n_controls"] == 3
    d = rep["known_defects"]
    outcomes = {x["id"]: x["outcome"] for x in d["details"]}
    assert outcomes == {
        "r0001": "repaired", "r0002": "repaired", "r0003": "discarded", "r0004": "untouched",
        "r0005": "partially_repaired", "r0009": "rejected_by_judge", "r0010": "pending",
    }  # fmt: skip
    assert d["n"] == 7 and d["managed"] == 3 and d["outcomes"]["partially_repaired"] == 1
    assert d["required"] == 6 and d["verdict"] == "not met"  # 3 + 1 pending < 6

    p = rep["clean"]  # i0006 untouched, i0007 edited, i0008 discarded (untrackable duplicate)
    assert p["n"] == 3 and p["n_untrackable"] == 1 and p["untrackable"] == ["r0008"]
    assert (
        p["touched"] == 2
        and p["touched_excl_untrackable"] == 1
        and p["verdict"] == "not met"
    )
    touched = {v["gid"]: v for v in p["touched_list"]}
    assert (
        touched["i0007"]["question_before"] == QUESTION
        and touched["i0007"]["question_after"] == NEW_QUESTION
    )
    assert (
        touched["i0007"]["judge"]["scelta"] == "nuova" and not touched["i0007"]["untrackable"]
    )
    assert touched["i0008"]["reason"] == "judge_not_clean" and touched["i0008"]["untrackable"]

    c = rep["controls"]  # i0011 discarded by judge, i0012 edited (bad), i0013 discarded by triage
    assert (c["n"], c["discarded"], c["edited"], c["unchanged"], c["pending"]) == (
        3,
        2,
        1,
        0,
        0,
    )
    assert c["required_discarded"] == 3 and c["verdict"] == "not met"
    assert {x["gid"]: x["status"] for x in c["entries"]} == {
        "i0011": "discarded", "i0012": "edited", "i0013": "discarded",
    }  # fmt: skip

    r = rep["retention"]  # 3 unchanged (i0004 i0006 i0009) + 4 edited out of 10
    assert (r["unchanged"], r["edited"], r["discarded"], r["pending"], r["total"]) == (
        3,
        4,
        2,
        1,
        10,
    )
    assert r["value"] == 0.7 and r["value_decided"] == round(7 / 9, 4)
    assert rep["states"]["controls"]["discarded"] == 2

    assert rep["costs"]["total"]["calls"] == 7 and rep["costs"]["outside_set_rows"] == 1
    assert {v["gid"] for v in rep["diff"]} == {"i0001", "i0002", "i0003", "i0005", "i0007", "i0008"}
    assert rep["warnings"] == []
    assert rep["phases"]["actions"]["present"] and rep["phases"]["triage"]["present"] is False


def test_evaluate_signal_matrix(tmp_path):
    m = _eval(_write_fixture(tmp_path))["signals"]
    assert m["signals"] == sorted(
        {"incomplete_header", "scope", "t2_non_standalone", "index", "t1_not_found"}
    )
    r = m["rows"]  # an item with multiple defects counts in each row (i0005: intestazione + ambito)
    assert r["intestazione"] == {
        "n": 3,
        "no_signal": 0,
        "by_signal": {"incomplete_header": 3},
    }
    assert r["ambito"]["n"] == 2
    assert r["ambito"]["by_signal"] == {
        "incomplete_header": 1,
        "scope": 1,
        "t2_non_standalone": 1,
    }
    assert r["non_autonoma"]["by_signal"] == {"scope": 1, "t2_non_standalone": 2}
    assert r["indice"]["by_signal"] == {"index": 1}
    assert r["frammento"] == {"n": 1, "no_signal": 1, "by_signal": {}}
    assert (
        r["clean"]["n"] == 2 and r["clean"]["no_signal"] == 1
    )  # i0006 no signals, i0007 false alarm
    assert r["clean"]["by_signal"] == {"t2_non_standalone": 1}
    assert "duplicato_semantico (untrackable)" in r
    assert r["negative_control"]["by_signal"] == {"t1_not_found": 2}
    assert r["negative_control"]["n"] == 3


def test_evaluate_without_phases_declares_nothing(tmp_path):
    rep = _eval(_write_fixture(tmp_path, phases=False))
    assert rep["states"]["labeled"]["pending"] == 10 and rep["retention"]["value"] == 0.0
    assert rep["retention"]["value_decided"] is None
    assert rep["known_defects"]["verdict"].startswith("inconclusive")
    assert rep["clean"]["verdict"].startswith("inconclusive")  # 0 touched but 3 pending: not met
    assert rep["controls"]["verdict"].startswith("inconclusive")
    assert rep["costs"] is None and rep["signals"] is None
    assert not any(f["present"] for f in rep["phases"].values())
    md = A.report_md(rep)
    assert "pending" in md and "actions.jsonl" in md and "Limitations" in md
    assert "advisor" in md and "n=50" in md
    assert "pending" in A.terminal_summary(rep)


def test_report_md_readable_with_diff_and_limitations(tmp_path):
    md = A.report_md(_eval(_write_fixture(tmp_path)))
    for expected in (
        "## Known Defects", "## Clean Items", "## Negative Controls", "## Costs", "## Triage Signals", "## Limitations",
        "| item | label |", "partially_repaired", "judge_not_clean", "Question before:", "Question after:",
        "Header before:", "Header after:", NEW_QUESTION, "Deferred Total", "Current Prepaid",
        "untrackable", "advisor", "10 negative controls", "By model", "gpt-6.2-sol",
    ):  # fmt: skip
        assert expected in md, expected
    # newlines inside table cells do not break markdown tables
    assert "Current Prepaid ⏎ Deferred Total" in md


def test_evaluate_on_controls_only_set_met(tmp_path):
    """Goal met only when all items are decided: 3 discarded, 0 edited."""
    p = _write_fixture(tmp_path)
    es = A.load_outcomes(p["out"])
    actions = {g: {"gid": g, **action(discard="index")} for g in CONTROLS}
    es.actions = actions
    es.rewrites, es.verifications, es.judgments = {}, {}, {}
    rep = A.evaluate(es, sorted(CONTROLS), {}, lambda d: TEXT)
    assert rep["controls"]["verdict"] == "met" and rep["controls"]["discarded"] == 3
    assert rep["known_defects"]["verdict"].startswith("n/a")


# ------------------------------------------------------------------------------------------- CLI


def _cli():
    spec = importlib.util.spec_from_file_location(
        "gpt_review_eval", ROOT / "scripts" / "gpt_review_eval.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(p: dict, *extra: str) -> list[str]:
    return [
        "--out",
        str(p["out"]),
        "--dev",
        str(p["dev"]),
        "--extracted",
        str(p["extracted"]),
        *extra,
    ]


def test_cli_assemble_writes_three_files_and_prints_counts(tmp_path, capsys):
    p = _write_fixture(tmp_path)
    assert _cli().main(["assemble", "--set", "phase1", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert (
        "unchanged 3, edited 4, discarded 2, pending 1" in out
        and "negative controls excluded: 3" in out
    )
    assert "WARNING" in out
    base = p["out"] / "dev-p2r1-2026-11-24.phase1"
    final = A.read_jsonl(Path(f"{base}.jsonl"))
    discarded = A.read_jsonl(Path(f"{base}.discarded.jsonl"))
    edits = A.read_jsonl(Path(f"{base}.edits.jsonl"))
    assert (len(final), len(discarded), len(edits)) == (7, 2, 4)
    # dev file order: q1 q2 q4 ...
    assert [r["qid"] for r in final] == ["q1", "q2", "q4", "q5", "q6", "q7", "q9"]
    assert final[0]["header_text"] == NEW_HEADER and final[0]["answer_char_spans"] == [
        [S, E],
        [HN_S, HN_E],
    ]
    assert _cli().main(["assemble", "--prefix", "mine", *_args(p)]) == 0
    assert (p["out"] / "mine.jsonl").exists() and (p["out"] / "mine.discarded.jsonl").exists()


def test_cli_assemble_with_missing_files(tmp_path, capsys):
    p = _write_fixture(tmp_path, phases=False)
    assert _cli().main(["assemble", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert "pending 10" in out and "actions (actions.jsonl/azioni.jsonl): pending (missing file)" in out
    assert (p["out"] / "dev-p2r1-2026-11-24.phase1.jsonl").read_text(encoding="utf-8") == ""


def test_cli_evaluate_writes_report_json_and_md(tmp_path, capsys):
    p = _write_fixture(tmp_path)
    assert _cli().main(["evaluate", "--set", "phase1", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert "known defects managed: 3/7" in out and "controls discarded: 2/3" in out
    rep = json.loads((p["out"] / "phase1_report.json").read_text(encoding="utf-8"))
    assert rep["known_defects"]["managed"] == 3 and rep["version"] == "r1" and rep["generated"]
    assert (p["out"] / "phase1_report.md").read_text(encoding="utf-8").startswith("# Repair evaluation")
    assert not (p["out"] / "dev-p2r1-2026-11-24.phase1.jsonl").exists()  # evaluate does not assemble


def test_cli_evaluate_without_phases_prints_pending(tmp_path, capsys):
    p = _write_fixture(tmp_path, phases=False)
    assert _cli().main(["evaluate", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert (
        "actions: pending" in out and "judge: pending" in out and "registry: pending" in out
    )
    assert "inconclusive" in out


def test_cli_without_base_files_exits_with_error(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert _cli().main(["evaluate", "--out", str(tmp_path / "empty")]) == 2
    assert "prepare" in capsys.readouterr().err


def test_undiscarded_controls_show_before_and_after(tmp_path):
    p = _write_fixture(tmp_path)
    es = A.load_outcomes(p["out"])
    # control i0011 (discarded by judge) becomes a header-edited control
    es.actions["i0011"] = {"gid": "i0011", **action(header=HDR_ACT)}
    es.judgments["i0011"] = {"gid": "i0011", **NEW_J}
    originals = {r["qid"]: r for r in A.read_jsonl(p["dev"])}
    rep = A.evaluate(es, A.set_gids("phase1", es), originals, A.doc_text_loader(p["extracted"]))
    entries = {x["gid"]: x for x in rep["controls"]["entries"]}
    v12, v11, v13 = entries["i0012"], entries["i0011"], entries["i0013"]
    assert v12["status"] == "edited" and v12["types"] == ["rewrite"]
    assert v12["question_before"] == QUESTION and v12["question_after"] == NEW_QUESTION
    assert v12["answer"] == "answer from another record" and v12["judge"]["scelta"] == "nuova"
    assert v11["status"] == "edited" and v11["types"] == ["header"] and "error" not in v11
    assert v11["header_before"] == OLD_HEADER and v11["header_after"] == NEW_HEADER
    assert v11["question_after"] == QUESTION
    assert v13["status"] == "discarded" and "question_after" not in v13
    md = A.report_md(rep)
    section = md.split("## Negative Controls")[1].split("## Edited / Discarded Items")[0]
    assert (
        "i0011" in section
        and "i0012" in section
        and "i0013" in section
        and "edited" in section
    )
    assert rep["controls"]["verdict"] == "not met"


def test_triage_counts_items_not_rows(tmp_path):
    p = _write_fixture(tmp_path)
    _jsonl(
        p["out"] / "triage.jsonl",
        [{"gid": "i0001", "T1": {}}, {"gid": "i0001", "T2": {}}, {"gid": "i0002"}],
    )
    rep = _eval(p)
    assert rep["phases"]["triage"] == {
        "file": "triage.jsonl",
        "present": True,
        "rows": 2,
        "unit": "items",
    }
    assert "complete, 2 items" in A.report_md(
        rep
    ) and "triage: done (2 items)" in A.terminal_summary(rep)
    assert rep["phases"]["actions"]["unit"] == "rows"


# ============================================================================== tiers and advisor

LUNA, TERRA, SOL = (
    "openai-codex/gpt-6-luna",
    "openai-codex/gpt-6.1-terra",
    "openai-codex/gpt-6.2-sol",
)
RESULT_FILES = ("actions", "rewrites", "verify", "judge")


def _registry_row(id_, model, tokens, tier=None) -> dict:
    row = {
        "t": 1.0, "ts": "x", "id": id_, "model": model, "status": "ok", "valid": True, "tokens": tokens,
        "in": tokens - 10, "out": 10, "cache": 0, "reasoning": 0, "dur": 10.0, "error": "",
    }  # fmt: skip
    return {**row, "tier": tier} if tier else row


def _with_tier_r1t(p: dict, check=None) -> Path:
    """Copy r1 results into ``out/r1t`` and append its calls to the shared registry."""
    out = p["out"]
    (out / "r1t").mkdir()
    for name in RESULT_FILES:
        shutil.copy(out / f"{name}.jsonl", out / "r1t" / f"{name}.jsonl")
    added = [
        _registry_row("i0001c_T1", TERRA, 300, "r1t"),
        _registry_row("i0001c_T2", TERRA, 200, "r1t"),
        _registry_row("i0002_T3a", TERRA, 500, "r1t"),
        _registry_row("i0002_T1", LUNA, 50, "r1t"),
        _registry_row("i0002g_J", SOL, 900, "r1t"),
    ]
    with (out / "lavoro" / "registry.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in added))
    if check is not None:
        _jsonl(out / "r1t" / "check_l1.jsonl", check)
    return out / "r1t"


def _agr(base, advisor) -> dict:
    return {"base": base, "advisor": advisor, "agrees": base == advisor}


SAMPLE_CHECK = [
    {"gid": "i0001", "why": "touched", "T1": _agr("in_span", "in_span"), "T2": _agr("si", "no"), "T4": _agr("frase", "frase")},
    {"gid": "i0002", "why": "sample", "T1": _agr("in_span", "outside"), "T2": _agr("si", "si"), "T4": None},
    {"gid": "i0999", "why": "sample", "T1": _agr("a", "b"), "T2": _agr("si", "no"), "T4": _agr("a", "b")},  # outside set
]  # fmt: skip


def test_classify_call_recognizes_advisor():
    assert A.classify_call("i0039c_T1") == ("i0039", "advisor", "T1")
    assert A.classify_call("i0039c_T4") == ("i0039", "advisor", "T4")
    assert A.classify_call("i0039_T4") == ("i0039", "triage", "T4")  # no letter: triage


def test_model_family():
    assert [A.model_family(m) for m in (LUNA, TERRA, SOL)] == ["Luna", "Terra", "Sol"]
    assert (
        A.model_family("other/model") == "other/model" and A.model_family(None) == "?"
    )


def test_tier_dir_r1_in_out_others_in_subfolder(tmp_path):
    assert A.tier_dir(tmp_path, "r1") == tmp_path
    assert A.tier_dir(tmp_path, "r1t") == tmp_path / "r1t"
    for name in ("", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError, match="invalid tier"):
            A.tier_dir(tmp_path, name)


def test_load_outcomes_by_tier_reads_results_from_subfolder(tmp_path):
    p = _write_fixture(tmp_path)
    out = p["out"]
    es_r1 = A.load_outcomes(out)
    assert es_r1.tier == "r1" and es_r1.actions and es_r1.check is None
    (out / "r1t").mkdir()
    for name in RESULT_FILES:
        shutil.move(out / f"{name}.jsonl", out / "r1t" / f"{name}.jsonl")
    assert (
        A.load_outcomes(out).actions is None
    )  # r1: files no longer in OUT, everything pending
    es = A.load_outcomes(out, "r1t")
    assert es.tier == "r1t" and es.actions == es_r1.actions and es.judgments == es_r1.judgments
    assert es.items == es_r1.items and es.key == es_r1.key  # shared inputs read from OUT
    assert es.registry == es_r1.registry  # shared registry (lavoro/ in OUT)
    assert es.check is None and es.triage is None  # no triage.jsonl in tier dir


def test_costs_filtered_by_tier_and_comparison_across_tiers(tmp_path):
    p = _write_fixture(tmp_path)
    _with_tier_r1t(p)
    es = A.load_outcomes(p["out"], "r1t")
    gids = set(A.set_gids("phase1", es))
    c = A.costs_from_registry(es.registry, gids, "r1t")
    assert c["tier"] == "r1t" and c["total"]["calls"] == 5 and c["total"]["tokens"] == 1950
    assert c["other_tier_rows"] == 7 and c["outside_set_rows"] == 1
    assert {k: v["calls"] for k, v in c["by_family"].items()} == {
        "Luna": 1,
        "Sol": 1,
        "Terra": 3,
    }
    assert c["by_family"]["Terra"]["tokens"] == 1000
    assert (
        c["by_phase"]["advisor"]["calls"] == 2 and c["by_task"]["advisor/T1"]["tokens"] == 300
    )
    # tier comparison covers all rows in the set regardless of filter
    assert {k: v["calls"] for k, v in c["by_tier"].items()} == {"r1": 7, "r1t": 5}
    # r1: rows without tier field are r1, and r1t rows are excluded
    c1 = A.costs_from_registry(es.registry, gids, "r1")
    assert (
        c1["total"]["calls"] == 7
        and c1["total"]["tokens"] == 1440
        and c1["other_tier_rows"] == 5
    )
    assert "advisor" not in c1["by_phase"]
    # unfiltered: all rows in set
    assert A.costs_from_registry(es.registry, gids)["total"]["calls"] == 12


def test_evaluate_with_advisor_agreement_rates_and_tier_costs(tmp_path):
    p = _write_fixture(tmp_path)
    _with_tier_r1t(p, SAMPLE_CHECK)
    es = A.load_outcomes(p["out"], "r1t")
    originals = {r["qid"]: r for r in A.read_jsonl(p["dev"])}
    gids = A.set_gids("phase1", es)
    rep = A.evaluate(es, gids, originals, A.doc_text_loader(p["extracted"]), "phase1", "now")
    assert rep["tier"] == "r1t" and rep["costs"]["total"]["calls"] == 5
    adv = rep["advisor"]
    assert (adv["n_items"], adv["with_disagreement"], adv["touched"], adv["sample"]) == (
        2,
        2,
        1,
        1,
    )  # i0999 is outside set
    assert adv["by_task"]["T1"] == {
        "n": 2,
        "agrees": 1,
        "disagrees": 1,
        "incomparable": 0,
        "rate": 0.5,
    }
    assert adv["by_task"]["T2"]["rate"] == 0.5
    assert adv["by_task"]["T4"] == {
        "n": 1,
        "agrees": 1,
        "disagrees": 0,
        "incomparable": 1,
        "rate": 1.0,
    }
    assert [x["gid"] for x in adv["disagreement_list"]] == ["i0001", "i0002"]
    assert (
        adv["disagreement_list"][0]["disagreements"] == {"T2": "si -> no"}
        and adv["disagreement_list"][0]["id"] == "r0001"
    )
    md = A.report_md(rep)
    for expected in (
        "## Advisor", "Model tier: `r1t`", "2 checked (1 touched, 1 sampled); 2 disagreements.",
        "| T1 | 2 | 1 | 1 | 0 | 50% |", "| T4 | 1 | 1 | 0 | 1 | 100% |",
    ):  # fmt: skip
        assert expected in md, expected


def test_evaluate_r1_without_check_ignores_other_tier_calls(tmp_path):
    p = _write_fixture(tmp_path)
    _with_tier_r1t(p)  # registry also has r1t rows; no check_l1.jsonl
    rep = _eval(p)
    assert rep["tier"] == "r1" and rep["advisor"] is None
    assert rep["costs"]["total"]["calls"] == 7 and rep["costs"]["total"]["tokens"] == 1440
    md = A.report_md(rep)
    assert "## Advisor" not in md and "Model tier:" not in md


def test_report_md_with_empty_check_reports_nothing_to_compare(tmp_path):
    p = _write_fixture(tmp_path)
    _with_tier_r1t(p, [])
    es = A.load_outcomes(p["out"], "r1t")
    rep = A.evaluate(es, A.set_gids("phase1", es), {}, lambda d: TEXT)
    assert rep["advisor"]["n_items"] == 0 and rep["advisor"]["by_task"]["T1"]["rate"] is None
    md = A.report_md(rep)
    assert "## Advisor" in md and "| T1 | 0 | 0 | 0 | 0 | n/a |" in md


def test_cli_tiers_write_to_subfolder_not_out(tmp_path, capsys):
    p = _write_fixture(tmp_path)
    r1t = _with_tier_r1t(p, SAMPLE_CHECK)
    assert _cli().main(["evaluate", "--set", "phase1", "--tier", "r1t", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert str(r1t) in out
    assert (r1t / "phase1_report.json").exists() and (r1t / "phase1_report.md").exists()
    assert not (p["out"] / "phase1_report.json").exists()
    rep = json.loads((r1t / "phase1_report.json").read_text(encoding="utf-8"))
    assert rep["tier"] == "r1t" and rep["advisor"]["with_disagreement"] == 2
    assert "## Advisor" in (r1t / "phase1_report.md").read_text(encoding="utf-8")
    assert _cli().main(["assemble", "--set", "phase1", "--tier", "r1t", *_args(p)]) == 0
    base = "dev-p2r1-2026-11-24.phase1"
    for suffix in (".jsonl", ".discarded.jsonl", ".edits.jsonl"):
        assert (r1t / f"{base}{suffix}").exists() and not (
            p["out"] / f"{base}{suffix}"
        ).exists()
    assert len(A.read_jsonl(r1t / f"{base}.jsonl")) == 7  # same as r1 on same files
    # r1 (default) still writes in OUT without touching tier dir
    assert _cli().main(["evaluate", "--set", "phase1", *_args(p)]) == 0
    assert (p["out"] / "phase1_report.json").exists()
    assert (
        json.loads((p["out"] / "phase1_report.json").read_text(encoding="utf-8"))["advisor"] is None
    )


def test_cli_unknown_tier_is_rejected(tmp_path, capsys):
    p = _write_fixture(tmp_path)
    with pytest.raises(SystemExit):
        _cli().main(["evaluate", "--tier", "zzz", *_args(p)])
    assert "invalid choice" in capsys.readouterr().err
