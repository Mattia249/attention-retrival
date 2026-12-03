"""Tests for the Phase 2 orchestrator and --tranche / --dir options (no models: fake data).

``run_tasks`` is replaced by a fake that writes registry rows like the real one; the Strata
guard is mocked (never queries nvidia-smi). Everything runs in ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from argparse import Namespace
from pathlib import Path

import pytest

from cr.data import repair as R
from cr.data import repair_run as RR

ROOT = Path(__file__).resolve().parents[1]

TEXT = (
    "Generic intro. " * 40
    + "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
    + " Generic tail." * 40
)
SENTENCE = "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
NEW_Q = "Quanto sono i ricavi netti del segmento Europa di Acme nel 2023?"
QUESTION = "Quanto sono i ricavi netti nel 2023?"
QUESTION_OK = "Quanto sono i ricavi netti di Acme nel 2023?"
GIDS = [f"i{n:04d}" for n in range(1, 8)]  # i0007 is the negative control
TYPES = {"i0001": "puntuale", "i0002": "puntuale", "i0003": "puntuale", "i0004": "tabella"}
TO_REPAIR = {"i0002", "i0005"}
DISCARD = {"i0004"}  # fake judge discards it
WITH_RESERVATION = {"i0005"}  # fake judge: autonoma=no (yet picks nuova)


def _load_phase2():
    path = ROOT / "scripts" / "gpt_review_phase2.py"
    spec = importlib.util.spec_from_file_location("gpt_review_phase2_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load_phase2()
GR = F.GR


def gid_of(tid: str) -> str:
    return re.sub(r"[rvgc]$", "", tid.split("_", 1)[0])


def _item(gid: str, qtype: str) -> dict:
    s = TEXT.index(SENTENCE)
    e = s + len(SENTENCE)
    return {
        "gid": gid, "qid": f"sy-{gid}", "doc_id": "d1", "type": qtype, "language": "it",
        "question": QUESTION if gid in TO_REPAIR else QUESTION_OK, "answer": SENTENCE, "span": [s, e],
        "header_span": None, "current_header": None, "window": [s - 100, e + 100],
        "ctx_blind": R.narrow_context(TEXT, (s, e), marked=False),
        "ctx_marked": R.narrow_context(TEXT, (s, e)),
        "ctx_extended": R.extended_context(TEXT, (s - 100, e + 100), (s, e)),
        "titles": [{"id": 1, "text": "Segmento Europa", "source": "heading"}],
        "meta": "Acme S.p.A. - Bilancio (2023)", "cand_headers": [], "current_header_ids": [], "d3": False,
    }  # fmt: skip


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _rows(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def tree_snapshot(root: Path) -> dict:
    """Snapshot of a directory: relative path -> (size, mtime_ns)."""
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class FakeRunner:
    """Fake ``run_tasks``: per-task-type outputs, registry rows (``t`` = real time), test breakers."""

    def __init__(self):
        self.calls: list[str] = []
        self.stop_on: str | None = (
            None  # ID suffix: chunk with that ID trips (stopped) and executes nothing
        )
        self.raise_on: str | None = None  # exact ID: raises an exception
        self.create_after: tuple[str, str] | None = (
            None  # (id, filename in work_dir): created after execution
        )
        self.invalid_id: str | None = None  # ID: registry row with valid=False
        self.tokens = 1000

    def output(self, tid: str) -> str:
        g, suffix = gid_of(tid), tid.split("_", 1)[1]
        to_repair = g in TO_REPAIR
        if suffix == "R1":
            return json.dumps({"domanda": NEW_Q})
        if suffix == "J":
            if g == "i0007" or g in DISCARD:
                choice = "scarta"
            elif g in TO_REPAIR:
                choice = "nuova"
            else:
                choice = "originale"
            return json.dumps(
                {
                    "corretta": "si",
                    "autonoma": "no" if g in WITH_RESERVATION else "si",
                    "scelta": choice,
                    "motivo": "m",
                }
            )
        if tid[len(g)] in "v":  # verify: T1v, T2v, T3bv
            return json.dumps(
                {
                    "T1": {"risposta": SENTENCE},
                    "T2": {"autonoma": "si", "manca": "nulla"},
                    "T3b": {"nomina": "si"},
                }[suffix]
            )
        return json.dumps(  # triage
            {
                "T1": {"risposta": SENTENCE},
                "T2": {"autonoma": "no", "manca": "emittente"}
                if to_repair
                else {"autonoma": "si", "manca": "nulla"},
                "T3a": {"titolo": 1, "ambito": "segmento" if to_repair else "gruppo"},
                "T3b": {"nomina": "no" if to_repair else "non_applicabile"},
                "T4": {"tipo": "frase"},
                "T6": {"righe": []},
            }[suffix]
        )

    def __call__(self, tasks, work_dir, budget, **kw):
        work_dir = Path(work_dir)
        if (work_dir / "STOP").exists():
            return {
                "results": {},
                "stopped": "STOP (STOP file present)",
                "executed": 0,
                "cached": 0,
            }
        ids = [c["id"] for c in tasks]
        if self.stop_on and any(i.endswith(self.stop_on) for i in ids):
            print("CIRCUIT BREAKER at chunk 0: fake (manual resume only)")
            return {"results": {}, "stopped": "fake", "executed": 0, "cached": 0}
        if self.raise_on and self.raise_on in ids:
            self.calls.append(self.raise_on)
            raise RuntimeError("boom")
        registry = RR.Registry(work_dir / "registry.jsonl")
        results = {}
        for c in tasks:
            self.calls.append(c["id"])
            results[c["id"]] = {"status": "ok", "output": self.output(c["id"]), "source": "run"}
            registry.append(
                {
                    "t": time.time(), "id": c["id"], "model": c["model"], "status": "ok",
                    "valid": c["id"] != self.invalid_id, "tokens": self.tokens,
                    "tier": kw.get("tier", "r1"),
                }
            )  # fmt: skip
        if self.create_after and self.create_after[0] in ids:
            (work_dir / self.create_after[1]).write_text("{}", encoding="utf-8")
        return {"results": results, "stopped": None, "executed": len(tasks), "cached": 0}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Fake OUT: 7 items (6 real + 1 control), 1 doc, dev, phase1, large budget, FakeRunner."""
    out = tmp_path / "out"
    extracted = tmp_path / "extracted"
    (extracted / "d1").mkdir(parents=True)
    (extracted / "d1" / "text.txt").write_text(TEXT, encoding="utf-8")
    items = [
        _item(g, TYPES.get(g, "tabella" if g in ("i0005", "i0006") else "puntuale")) for g in GIDS
    ]
    key = {g: {"qid": f"sy-{g}", "label": None, "control": None} for g in GIDS}
    key["i0007"] = {
        "qid": "sy-i0003", "label": None, "control": {"question_qid": "a", "answer_qid": "b"},
    }  # fmt: skip
    items[6]["qid"] = (
        "sy-i0003"  # control has the question qid of a real item (as in prepare)
    )
    _write_jsonl(out / "items.jsonl", items)
    (out / "key.json").write_text(json.dumps(key), encoding="utf-8")
    (out / "phase1.json").write_text(
        json.dumps(
            {"labeled": ["i0001", "i0002"], "controls": ["i0007"], "phase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    dev = tmp_path / "dev.jsonl"
    s = TEXT.index(SENTENCE)
    _write_jsonl(
        dev,
        [
            {
                "qid": f"sy-{g}", "doc_id": "d1", "type": it["type"], "question": it["question"],
                "answer_char_spans": [[s, s + len(SENTENCE)]], "answer_text": SENTENCE, "header_text": None, "language": "it",
            }
            for g, it in zip(GIDS[:6], items[:6], strict=True)
        ],
    )  # fmt: skip
    (out / "lavoro").mkdir()
    (out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {
                "calls": 100000,
                "tokens": 100_000_000,
                "sol_calls": 10000,
                "calls_per_hour": 100000,
            }
        ),
        encoding="utf-8",
    )
    for obj in (F, GR):
        for name in (
            "OUT",
            "DEV",
            "EXTRACTED",
            "KEY",
            "ACTIONS",
            "REWRITES",
            "VERIFY",
            "JUDGE",
        ):
            if hasattr(obj, name):
                monkeypatch.setattr(obj, name, getattr(obj, name))
    F.set_out(out, dev, extracted)
    fake = FakeRunner()
    monkeypatch.setattr(RR, "run_tasks", fake)
    monkeypatch.setattr("cr.gpu_guard.reject_if_strata_active", lambda caller="": None)
    return Namespace(out=out, fake=fake, dev=dev, items=items, tmp=tmp_path)


def run(args_extra: list[str] | None = None, dim: int = 3, token_run: int = 100_000_000) -> int:
    return F.main(
        ["run", "--tranche-dim", str(dim), "--max-tokens-run", str(token_run), "--max-parallel", "4",
         "--max-parallel-sol", "2", *(args_extra or [])]
    )  # fmt: skip


def state(m) -> dict:
    return json.loads((m.out / "phase2" / "state.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------- tranche and folder


def test_slice_tranche_and_errors():
    elems = list(range(7))
    assert GR.slice_tranche(elems, None) is elems
    assert GR.slice_tranche(elems, "0:3") == [0, 1, 2]
    assert GR.slice_tranche(elems, "1:3") == [3, 4, 5]
    assert GR.slice_tranche(elems, "2:3") == [6]
    with pytest.raises(SystemExit, match="empty"):
        GR.slice_tranche(elems, "3:3")
    for bad in ("3", "a:b", "-1:3", "0:0", "1:2:3"):
        with pytest.raises(SystemExit):
            GR.slice_tranche(elems, bad)


def test_selected_of_sorts_by_gid_only_with_tranche(world):
    items = GR.load_items()
    a = Namespace(set="phase1", tranche=None)
    assert [it["gid"] for it in GR.selected_of(a, items)] == [
        "i0001",
        "i0002",
        "i0007",
    ]  # phase1.json order
    assert [
        it["gid"] for it in GR.selected_of(Namespace(set="all", tranche="1:3"), items)
    ] == GIDS[3:6]
    assert [it["gid"] for it in GR.selected_of(Namespace(set="phase1", tranche="0:2"), items)] == [
        "i0001",
        "i0002",
    ]
    # tranches cover the set without gaps or duplicates
    joined = [
        it["gid"]
        for i in range(3)
        for it in GR.selected_of(Namespace(set="all", tranche=f"{i}:3"), items)
    ]
    assert joined == GIDS


def test_plan_with_tranche_counts_only_slice(world, capsys):
    assert GR.main(["plan", "triage", "--set", "all", "--tranche", "0:3"]) == 0
    three = json.loads(capsys.readouterr().out)
    assert GR.main(["plan", "triage", "--set", "all"]) == 0
    all_est = json.loads(capsys.readouterr().out)
    assert three["by_type"]["T1"]["n"] == 3 and all_est["by_type"]["T1"]["n"] == 7


def test_run_with_dir_writes_to_phase2_not_out(world):
    assert (
        GR.main(["run", "triage", "--set", "all", "--tranche", "0:3", "--dir", "tx"])
        == 0
    )
    rows = _rows(world.out / "phase2" / "tx" / "triage.jsonl")
    assert [r["gid"] for r in rows] == GIDS[:3]
    assert not (world.out / "triage.jsonl").exists()
    assert {gid_of(i) for i in world.fake.calls} == set(GIDS[:3])
    # --dir takes precedence over --tier: no OUT/r1t
    assert (
        GR.main(
            [
                "run",
                "triage",
                "--set",
                "all",
                "--tranche",
                "1:3",
                "--dir",
                "ty",
                "--tier",
                "r1t",
            ]
        )
        == 0
    )
    assert (world.out / "phase2" / "ty" / "triage.jsonl").exists() and not (
        world.out / "r1t"
    ).exists()
    for bad in ("../x", "a/b", ".", ""):
        with pytest.raises(SystemExit, match="--dir"):
            GR.path_for("triage", "r1", bad)


def test_legacy_commands_without_new_flags_unchanged(world):
    assert GR.main(["run", "triage", "--set", "all"]) == 0
    assert len(_rows(world.out / "triage.jsonl")) == 7
    assert GR.main(["decide", "--set", "all"]) == 0
    assert len(_rows(world.out / "actions.jsonl")) == 7
    assert not (world.out / "phase2").exists()
    assert GR.path_for("actions") == world.out / "actions.jsonl"
    assert GR.path_for("triage", "r1t") == world.out / "r1t" / "triage.jsonl"
    assert GR.path_for("triage", "r1", "t000") == world.out / "phase2" / "t000" / "triage.jsonl"


def test_dry_run_writes_nothing(world, capsys):
    before = tree_snapshot(world.out)
    assert (
        GR.main(
            [
                "run",
                "triage",
                "--set",
                "all",
                "--tranche",
                "0:3",
                "--dir",
                "tx",
                "--dry-run",
            ]
        )
        == 0
    )
    assert run(["--dry-run"]) == 0
    text = capsys.readouterr().out
    assert (
        "PLAN (dry-run" in text
        and "t000" in text
        and "t002" in text
        and "FIRST TRANCHE" in text
    )
    assert tree_snapshot(world.out) == before and world.fake.calls == []


# ---------------------------------------------------------------------------------- judge on all


def test_clean_sample_1_sends_all_non_discarded_to_judge():
    from cr.data import repair_phases as RF

    actions = {
        f"i{n}": {
            "gid": f"i{n}",
            "discard": None,
            "signals": [],
            "judge": [],
            "header": None,
            "rewrite": None,
        }
        for n in range(1, 31)
    }
    actions["i1"]["judge"] = ["autonomy"]  # touched: to judge for action
    actions["i2"]["discard"] = "index"  # discarded by code: excluded
    actions["i3"]["signals"] = ["x"]  # signal without reason: clean
    controls = {"c1"}
    actions["c1"] = {
        "gid": "c1",
        "discard": "index",
        "signals": [],
        "judge": [],
        "header": None,
        "rewrite": None,
    }
    why = RF.select_for_judge(actions, controls, 1.0)
    assert set(why) == (set(actions) - {"i2"}) | {"c1"}
    assert why["i1"] == "action" and why["i3"] == "sample" and why["c1"] == "control"
    assert len(RF.select_for_judge(actions, controls, 0.1)) < len(why)


# ------------------------------------------------------------------------------------------- run


def test_full_run_three_tranches_and_state(world, capsys):
    assert run() == 0
    st = state(world)
    assert st["n_tranches"] == 3 and st["tranche_dim"] == 3 and st["tier"] == "r1"
    assert all(st["tranches"][k]["status"] == "completed" for k in ("0", "1", "2"))
    assert st["tranches"]["0"]["steps_done"] == list(F.STEPS)
    # each tranche's files live in phase2/tNNN, never in OUT
    for t in ("t000", "t001", "t002"):
        for name in ("triage", "actions", "judge"):
            assert (world.out / "phase2" / t / f"{name}.jsonl").exists()
    for name in ("triage", "actions", "rewrites", "verify", "judge"):
        assert not (world.out / f"{name}.jsonl").exists()
    e0, e1, e2 = (st["tranches"][k]["outcomes"] for k in ("0", "1", "2"))
    assert (e0["unchanged"], e0["edited"], e0["discarded"]) == (2, 1, 0)  # i0001, i0003 / i0002
    assert (e1["unchanged"], e1["edited"], e1["discarded"]) == (1, 1, 1)  # i0006 / i0005 / i0004
    assert e1["with_reservation"] == 1 and e1["edit_types"] == {"rewrite": 1}
    assert e2["controls"] == {"n": 1, "discarded": 1, "edited": 0, "pending": 0}
    assert e0["pending"] == e1["pending"] == 0
    # judge sees EVERY non-discarded item (clean-sample 1.0): 3 + 3 + 1 judgments
    assert [st["tranches"][k]["outcomes"]["to_judge"] for k in ("0", "1", "2")] == [3, 3, 1]
    # tranche costs = registry rows for its items
    calls_t0 = [c for c in world.fake.calls if gid_of(c) in GIDS[:3]]
    assert st["tranches"]["0"]["calls"] == len(calls_t0)
    assert st["tranches"]["0"]["tokens"] == 1000 * len(calls_t0)
    assert (
        st["tranches"]["0"]["sol_calls"] == 3
        and st["tranches"]["0"]["by_family"]["Sol"]["calls"] == 3
    )
    assert st["last_stop"] is None
    # first tranche uses ramp 16 on triage (max was 4: min(16, 4) = 4), others use max
    assert (
        F.argv_step("triage", 0, Namespace(tranche_dim=3, tier="r1", max_parallel=50), True)[-1]
        == "16"
    )
    assert (
        F.argv_step("triage", 1, Namespace(tranche_dim=3, tier="r1", max_parallel=50), False)[-1]
        == "50"
    )
    # status
    assert F.main(["status"]) == 0
    text = capsys.readouterr().out
    assert "completed tranches 3/3" in text and "items 7/7" in text


def test_invalid_outputs_counted_per_tranche(world):
    world.fake.invalid_id = "i0003_T4"
    assert run(["--to-tranche", "0"]) == 0
    assert state(world)["tranches"]["0"]["invalid"] == 1


def test_resumes_after_interruption_without_restarting_from_zero(world):
    world.fake.stop_on = "i0004g_J"  # breaker trips on judge of tranche 1
    assert run() == 3
    st = state(world)
    assert st["tranches"]["0"]["status"] == "completed"
    t1 = st["tranches"]["1"]
    assert t1["status"] == "stopped" and t1["steps_done"] == [
        "triage",
        "decide",
        "repair",
        "verify",
    ]
    assert t1["stop_reason"].startswith("judge: CIRCUIT BREAKER") and "2" not in st["tranches"]
    assert st["last_stop"]["code"] == 3 and st["last_stop"]["tranche"] == 1
    # resume: only judge of tranche 1 and tranche 2; no step redone
    world.fake.stop_on = None
    world.fake.calls.clear()
    assert run() == 0
    new_calls = world.fake.calls
    assert not any(gid_of(c) in GIDS[:3] for c in new_calls)  # tranche 0 not redone
    assert not any(
        gid_of(c) in GIDS[3:6] and not c.endswith("g_J") for c in new_calls
    )  # tranche 1: judge only
    assert any(c.endswith("g_J") and gid_of(c) in GIDS[3:6] for c in new_calls) and any(
        gid_of(c) == "i0007" for c in new_calls
    )
    st = state(world)
    assert all(st["tranches"][k]["status"] == "completed" for k in ("0", "1", "2"))
    assert st["tranches"]["1"]["steps_done"] == list(F.STEPS) and st["last_stop"] is None
    # a third run does nothing
    world.fake.calls.clear()
    assert run() == 0 and world.fake.calls == []


def test_stops_on_stop_file_before_next_tranche(world):
    world.fake.create_after = (
        "i0003g_J",
        "STOP",
    )  # STOP appears mid-run: finishes tranche 0, does not start tranche 1
    assert run() == 3
    st = state(world)
    assert st["tranches"]["0"]["status"] == "completed" and "1" not in st["tranches"]
    assert "STOP" in st["last_stop"]["reason"] and st["last_stop"]["tranche"] == 1
    n = len(world.fake.calls)
    assert run() == 3 and len(world.fake.calls) == n  # while STOP exists, nothing starts
    (world.out / "lavoro" / "STOP").unlink()
    assert run() == 0


def test_stops_on_pause_file(world):
    world.fake.create_after = ("i0003g_J", "PAUSE.json")
    assert run() == 3
    assert (
        "PAUSE" in state(world)["last_stop"]["reason"] and "1" not in state(world)["tranches"]
    )


def test_stops_on_run_token_cap(world, monkeypatch):
    # fixed estimate: tranche projected at 10,000 tokens; consumes more (fake: 1,000 per task)
    fixed = {
        "items": 3,
        "in_cache": 0,
        "by_step": {"triage": {"Luna": {"tasks": 10, "tokens": 10000}}},
    }
    monkeypatch.setattr(F, "estimate_tranche", lambda *a, **k: fixed)
    assert run(token_run=15000) == 3
    st = state(world)
    assert st["tranches"]["0"]["status"] == "completed" and st["tranches"]["0"]["tokens"] > 15000
    assert "run token cap" in st["last_stop"]["reason"] and "1" not in st["tranches"]


def test_run_token_cap_too_low_never_starts(world, monkeypatch):
    fixed = {
        "items": 3,
        "in_cache": 0,
        "by_step": {"triage": {"Luna": {"tasks": 10, "tokens": 10000}}},
    }
    monkeypatch.setattr(F, "estimate_tranche", lambda *a, **k: fixed)
    assert run(token_run=5000) == 3
    assert (
        world.fake.calls == []
        and "run token cap" in state(world)["last_stop"]["reason"]
    )


def test_run_tokens_count_only_rows_after_start():
    rows = [
        {"t": 100.0, "tokens": 50},
        {"t": 200.0, "tokens": 7},
        {"t": 300.0, "tokens": 3},
        {"tokens": 99},
    ]
    assert F.run_tokens(rows, 150.0) == 10


def test_stops_on_budget_cap(world):
    (world.out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {"calls": 5, "tokens": 100_000_000, "sol_calls": 10000, "calls_per_hour": 100000}
        ),
        encoding="utf-8",
    )
    assert run() == 3
    assert (
        world.fake.calls == [] and "calls budget" in state(world)["last_stop"]["reason"]
    )


def test_stops_when_sol_cap_already_reached(world):
    (world.out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {"calls": 100000, "tokens": 100_000_000, "sol_calls": 2, "calls_per_hour": 100000}
        ),
        encoding="utf-8",
    )
    assert run() == 3 and "Sol" in state(world)["last_stop"]["reason"]


def test_stops_when_strata_rejects(world, monkeypatch):
    from cr.gpu_guard import GpuBusyError

    def reject(caller=""):
        raise GpuBusyError("Strata is active")

    monkeypatch.setattr("cr.gpu_guard.reject_if_strata_active", reject)
    assert run() == 3
    assert world.fake.calls == [] and "Strata" in state(world)["last_stop"]["reason"]


def test_failing_subcommand_stops_immediately_without_retry(world, capsys):
    world.fake.raise_on = "i0005r_R1"  # tranche 1 repair explodes
    assert run() == 1
    st = state(world)
    t1 = st["tranches"]["1"]
    assert (
        t1["status"] == "failed"
        and t1["steps_done"] == ["triage", "decide"]
        and "repair" in t1["stop_reason"]
    )
    assert "2" not in st["tranches"] and st["last_stop"]["code"] == 1
    assert world.fake.calls.count("i0005r_R1") == 1  # no retry
    assert "boom" in capsys.readouterr().err


def test_subcommand_systemexit_is_recorded_as_error(world):
    """``decide`` without triage (SystemExit with message) must not crash the orchestrator."""
    st = F.new_state("r1", 3, 7)
    st["tranches"]["0"] = F.empty_tranche(0, 3)
    st["tranches"]["0"]["steps_done"] = ["triage"]  # fake: claims triage is done, but file missing
    F.write_json_atomic(F.state_path(), st)
    assert run() == 1
    t0 = state(world)["tranches"]["0"]
    assert t0["status"] == "failed" and "missing" in t0["stop_reason"]


def test_stops_if_judge_does_not_see_all_items(world, monkeypatch):
    orig = F.RF.select_for_judge
    monkeypatch.setattr(
        F.RF,
        "select_for_judge",
        lambda az, c, q, *r: dict(list(orig(az, c, q, *r).items())[:-1]),
    )
    assert run() == 1
    assert "does not see all" in state(world)["tranches"]["0"]["stop_reason"]


def test_incompatible_state_is_rejected(world):
    assert run(["--to-tranche", "0"]) == 0
    assert run(dim=4) == 2  # different partition: tranche names would map to different items


def test_from_and_to_tranche_range(world):
    assert run(["--from-tranche", "1", "--to-tranche", "1"]) == 0
    st = state(world)
    assert list(st["tranches"]) == ["1"]
    assert {gid_of(c) for c in world.fake.calls} == set(GIDS[3:6])


# -------------------------------------------------------------------------------- status (estimates)


def test_remaining_estimate_extrapolates_from_completed_tranches(world):
    assert run(["--to-tranche", "0"]) == 0
    st = state(world)
    r = F.state_summary(st)
    t0 = st["tranches"]["0"]
    assert r["completed_tranches"] == 1 and r["items_done"] == 3
    assert r["remaining_estimate"]["items"] == 4
    assert r["remaining_estimate"]["tokens"] == int(t0["tokens"] * 4 / 3)
    assert r["remaining_estimate"]["sol_calls"] == int(t0["sol_calls"] * 4 / 3)
    assert F.state_summary(None) == {"started": False}


# ----------------------------------------------------------------------------------------- merge


def test_merge_counts_like_assemble_and_leaves_phase1_untouched(world):
    sentinel = world.out / "dev-p2r1-2026-11-24.phase1.jsonl"
    sentinel.write_text('{"x": 1}\n', encoding="utf-8")
    before = sentinel.read_bytes()
    assert run() == 0
    assert F.main(["merge"]) == 0
    p2 = world.out / "phase2"
    final = _rows(p2 / "dev-p2r1-phase2.jsonl")
    discarded = _rows(p2 / "dev-p2r1-phase2.discarded.jsonl")
    edits = _rows(p2 / "dev-p2r1-phase2.edits.jsonl")
    assert [r["qid"] for r in final] == [
        "sy-i0001",
        "sy-i0002",
        "sy-i0003",
        "sy-i0005",
        "sy-i0006",
    ]  # dev order
    assert [r["qid"] for r in discarded] == ["sy-i0004"] and discarded[0]["discard_reason"]
    assert [r["qid"] for r in edits] == ["sy-i0002", "sy-i0005"]
    assert final[1]["question"] == NEW_Q and final[1]["repair"]["types"] == ["rewrite"]
    assert final[0]["question"] == QUESTION_OK and final[0]["repair"]["types"] == []
    assert all(
        r["qid"] != "sy-i0003" or r["question"] == QUESTION_OK for r in final
    )  # control excluded
    rep = json.loads((p2 / "report.json").read_text(encoding="utf-8"))
    assert rep["counts"] == {"unchanged": 3, "edited": 2, "discarded": 1, "pending": 0}
    assert rep["tranches"]["missing"] == [] and rep["edit_types"] == {"rewrite": 2}
    assert (
        rep["negative_controls"]["summary"] == "1/1"
        and rep["negative_controls"]["edited"] == 0
    )
    assert rep["with_reservation"]["n"] == 1 and rep["with_reservation"]["items"][0]["gid"] == "i0005"
    assert rep["yield"] == round(5 / 6, 4) and set(rep["yield_by_type"]) == {"puntuale", "tabella"}
    assert (
        rep["costs"]["by_family"]["Sol"]["calls"] == 7
        and rep["costs"]["total"]["calls"] > 7
    )
    assert (p2 / "report.md").read_text(encoding="utf-8").startswith("# Phase 2")
    assert sentinel.read_bytes() == before  # Phase 1 files untouched
    assert not (world.out / "dev-p2r1-phase2.jsonl").exists()


def test_merge_with_missing_tranches(world):
    assert run(["--to-tranche", "1"]) == 0
    assert F.main(["merge"]) == 0
    rep = json.loads((world.out / "phase2" / "report.json").read_text(encoding="utf-8"))
    assert rep["tranches"]["completed"] == [0, 1] and rep["tranches"]["missing"] == [2]
    assert rep["negative_controls"]["summary"] == "0/0" and rep["items"] == {
        "real_total": 6,
        "decided": 6,
    }
    assert F.main(["merge"]) == 0  # idempotent


def test_merge_without_state_errors(world):
    assert F.main(["merge"]) == 2


# ---------------------------------------------------------------------------------------- sample


def _audit(m) -> dict:
    return json.loads((m.out / "phase2" / "audit_in.json").read_text(encoding="utf-8"))


def test_sample_reproducible_blind_and_excludes_phase1(world):
    assert run() == 0 and F.main(["merge"]) == 0
    assert F.main(["sample", "--n", "2", "--seed", "7", "--table-share", "0.5"]) == 0
    first = (world.out / "phase2" / "audit_in.json").read_bytes()
    assert F.main(["sample", "--n", "2", "--seed", "7", "--table-share", "0.5"]) == 0
    assert (
        world.out / "phase2" / "audit_in.json"
    ).read_bytes() == first  # same seed, same sample
    audit = _audit(world)
    assert audit["n"] == 2 and sorted(x["tipo"] for x in audit["items"]) == ["puntuale", "tabella"]
    for x in audit["items"]:  # no status, no label, no internal ID
        assert set(x) == {
            "id",
            "tipo",
            "lingua",
            "meta",
            "domanda",
            "intestazione",
            "risposta",
            "contesto",
        }
        assert "⟦" in x["contesto"]  # context with marked answer
    text = json.dumps(audit)
    assert not any(
        k in text for k in ("discard_reason", "repair", "sy-", "i000", "kept", "discarded")
    )
    key = json.loads((world.out / "phase2" / "audit_key.json").read_text(encoding="utf-8"))[
        "key"
    ]
    assert {v["gid"] for v in key.values()}.isdisjoint({"i0001", "i0002"})  # Phase 1 excluded
    # different seeds yield different samples (2 candidates per type)
    seen = set()
    for seed in range(1, 12):
        F.main(["sample", "--n", "2", "--seed", str(seed), "--table-share", "0.5"])
        seen.add((world.out / "phase2" / "audit_in.json").read_bytes())
    assert len(seen) > 1


def test_sample_includes_discarded_and_phase1_when_requested(world):
    assert run() == 0 and F.main(["merge"]) == 0
    assert F.main(["sample", "--n", "100", "--seed", "1"]) == 0
    key = json.loads((world.out / "phase2" / "audit_key.json").read_text(encoding="utf-8"))[
        "key"
    ]
    outcomes = sorted(v["outcome"] for v in key.values())
    assert outcomes == [
        "discarded",
        "kept",
        "kept",
        "kept",
    ]  # i0003, i0005, i0006 kept; i0004 discarded
    assert next(v for v in key.values() if v["outcome"] == "discarded")["gid"] == "i0004"
    assert F.main(["sample", "--n", "100", "--seed", "1", "--include-phase1"]) == 0
    key = json.loads((world.out / "phase2" / "audit_key.json").read_text(encoding="utf-8"))[
        "key"
    ]
    assert {v["gid"] for v in key.values()} == {
        "i0001",
        "i0002",
        "i0003",
        "i0004",
        "i0005",
        "i0006",
    }


def test_sample_without_merge_errors(world):
    assert F.main(["sample"]) == 2
