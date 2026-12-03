"""Task driver: budgets, cache, DAG chains, and quota circuit breaker. No network calls."""

from __future__ import annotations

import json

import pytest

from cr.data import repair_run as RR

MSG_QUOTA = "You have hit your ChatGPT usage limit (plus plan). Try again in ~87 min."


def _task(tid, prompt="p", model="openai-codex/gpt-6-luna"):
    return {
        "id": tid,
        "prompt": prompt,
        "model": model,
        "thinking": "low",
        "tools": ["none"],
        "timeout": 60,
        "retries": 0,
    }


class FakeExecutor:
    """Fake executor: returns fixed or programmed outputs for each task in a chunk."""

    def __init__(self, outputs=None, statuses=None):
        self.calls: list[list[str]] = []
        self.outputs, self.statuses = outputs or {}, statuses or {}

    def __call__(self, tasks, outdir, max_parallel):
        self.calls.append([t["id"] for t in tasks])
        res = {}
        for t in tasks:
            status = self.statuses.get(t["id"], "ok")
            out = self.outputs.get(t["id"], f"out-{t['id']}") if status == "ok" else ""
            res[t["id"]] = {
                "status": status, "output": out, "error": None if status == "ok" else "boom",
                "usage": {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}, "duration_s": 0.1,
            }  # fmt: skip
        return res


def _json_ok(tid, out):
    return out.startswith("out-") or out.startswith("{")


def _run(tasks, work_dir, budget=None, executor=None, **kw):
    return RR.run_tasks(
        tasks,
        work_dir,
        budget or RR.Budget(),
        executor=executor or FakeExecutor(),
        check_strata=False,
        log=lambda m: None,
        **kw,
    )


# ----------------------------------------------------------------------------------------- quota


def test_recognizes_quota_message_and_minutes_to_reset():
    assert (
        RR.is_quota_error(MSG_QUOTA)
        and RR.is_quota_error("HTTP 429 Too Many Requests")
        and RR.is_quota_error("insufficient_quota")
    )
    assert RR.minutes_to_reset(MSG_QUOTA) == 87 and RR.minutes_to_reset("nothing") is None
    assert not RR.is_quota_error('{"autonoma": "si", "manca": "nulla"}') and not RR.is_quota_error(None)


# -------------------------------------------------------------------------------- cache and chains


def test_persistent_cache_and_stable_key(tmp_path):
    k = RR.cache_key("m", "low", "prompt")
    assert k == RR.cache_key("m", "low", "prompt") and k != RR.cache_key("m", "medium", "prompt")
    c = RR.Cache(tmp_path / "c.jsonl")
    c.put(k, "output", "m", None)
    c.put(k, "OTHER", "m", None)  # first write wins, no duplicate on disk
    assert (
        RR.Cache(tmp_path / "c.jsonl").get(k) == "output"
        and len((tmp_path / "c.jsonl").read_text().splitlines()) == 1
    )


def test_resolve_cache_t3a_t3b_chain(tmp_path):
    cache = RR.Cache(tmp_path / "c.jsonl")
    a, b = _task("g1_T3a", "choose"), _task("g1_T3b", "given {{g1_T3a.output}} end")
    to_run, from_cache = RR.resolve_cache([a, b], cache)
    assert [t["id"] for t in to_run] == ["g1_T3a", "g1_T3b"] and from_cache == {}
    assert to_run[1]["depends_on"] == ["g1_T3a"]
    cache.put(RR.cache_key(a["model"], "low", "choose"), '{"titolo": 2}', a["model"], None)
    to_run, from_cache = RR.resolve_cache([a, b], cache)
    assert from_cache == {"g1_T3a": '{"titolo": 2}'} and [t["id"] for t in to_run] == ["g1_T3b"]
    assert (
        to_run[0]["prompt"] == 'given {"titolo": 2} end' and to_run[0]["depends_on"] == []
    )
    cache.put(
        RR.cache_key(b["model"], "low", 'given {"titolo": 2} end'),
        '{"nomina": "si"}',
        b["model"],
        None,
    )
    assert RR.resolve_cache([a, b], cache)[0] == []


def test_chunk_tasks_does_not_split_an_item():
    tasks = [
        _task(f"g{i}_T{k}") for i in range(1, 6) for k in range(1, 8)
    ]  # 5 items x 7 tasks
    chunks = RR.chunk_tasks(tasks, 16)
    assert [len(c) for c in chunks] == [14, 14, 7]
    assert all(len({t["id"].split("_")[0] for t in c}) * 7 == len(c) for c in chunks)


# ------------------------------------------------------------------------------------- execution


def test_runs_logs_and_second_run_uses_cache(tmp_path):
    tasks = [
        _task("g1_T3a", "choose"),
        _task("g1_T3b", "with {{g1_T3a.output}}"),
        _task("g2_T1", "other"),
    ]
    f = FakeExecutor()
    r = _run(tasks, tmp_path, executor=f)
    assert r["stopped"] is None and r["executed"] == 3 and r["cached"] == 0
    assert all(v["status"] == "ok" for v in r["results"].values())
    rows = [json.loads(x) for x in (tmp_path / "registry.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(x["tokens"] == 100 and "output" not in x for x in rows)
    f2 = FakeExecutor()
    r2 = _run(tasks, tmp_path, executor=f2)
    assert (
        f2.calls == [] and r2["executed"] == 0 and r2["cached"] == 3
    )  # no call paid twice
    assert r2["results"]["g1_T3b"]["output"] == "out-g1_T3b"


def test_calls_budget_stops_before_dispatch(tmp_path):
    tasks = [_task(f"g{i}_T1", f"p{i}") for i in range(1, 7)]
    f = FakeExecutor()
    r = _run(tasks, tmp_path, budget=RR.Budget(calls=4), executor=f, chunk_size=3)
    assert f.calls == [["g1_T1", "g2_T1", "g3_T1"]] and r["executed"] == 3
    assert "calls budget exceeded" in r["stopped"]
    assert not (tmp_path / "PAUSE.json").exists()  # budget cap is not a quota error


def test_sol_calls_and_token_budgets(tmp_path):
    sol = [
        _task("g1_J", "judge", "openai-codex/gpt-6.2-sol"),
        _task("g2_J", "judge2", "openai-codex/gpt-6.2-sol"),
    ]
    r = _run(
        sol, tmp_path, budget=RR.Budget(sol_calls=1), executor=FakeExecutor(), chunk_size=100
    )
    assert "Sol calls budget exceeded" in r["stopped"] and r["executed"] == 0
    r = _run(
        [_task("g1_T1", "x" * 7000)],
        tmp_path / "b",
        budget=RR.Budget(tokens=1000),
        executor=FakeExecutor(),
    )
    assert "token budget exceeded" in r["stopped"]


def test_quota_message_stops_writes_pause_and_skips_cache(tmp_path):
    tasks = [_task("g1_T1", "a"), _task("g2_T1", "b"), _task("g3_T1", "c")]
    f = FakeExecutor(outputs={"g2_T1": MSG_QUOTA})  # quota message returned with status 'ok'
    r = _run(tasks, tmp_path, executor=f, chunk_size=1)
    assert (
        f.calls == [["g1_T1"], ["g2_T1"]]
        and "quota" in r["stopped"]
        and "g3_T1" not in r["results"]
    )
    pause = json.loads((tmp_path / "PAUSE.json").read_text())
    assert pause["minutes_to_reset"] == 87 and pause["chunk"] == 1
    assert (
        RR.Cache(tmp_path / "cache.jsonl").get(RR.cache_key(tasks[1]["model"], "low", "b"))
        is None
    )
    # manual resume only: while PAUSE.json exists, nothing runs
    f2 = FakeExecutor()
    r2 = _run([_task("g9_T1", "new")], tmp_path, executor=f2)
    assert f2.calls == [] and "manual resume required" in r2["stopped"]
    (tmp_path / "PAUSE.json").unlink()
    assert _run([_task("g9_T1", "new")], tmp_path, executor=f2)["executed"] == 1


def test_circuit_breaker_on_failure_rate(tmp_path):
    tasks = [_task(f"g{i}_T1", f"p{i}") for i in range(1, 13)]
    statuses = {f"g{i}_T1": "failed" for i in range(1, 5)}  # 4 of 12 = 33% > 20%
    r = _run(
        tasks, tmp_path, executor=FakeExecutor(statuses=statuses), chunk_size=100, validator=_json_ok
    )
    assert "rate" in r["stopped"] and (tmp_path / "PAUSE.json").exists()
    # failures do not enter the cache
    c = RR.Cache(tmp_path / "cache.jsonl")
    assert c.get(RR.cache_key(tasks[0]["model"], "low", "p1")) is None and len(c) == 8


def _row(ts, status="ok", valid=True):
    return {"ts": ts, "id": "x", "model": "m", "status": status, "valid": valid}


def _registry_with(tmp_path, rows):
    reg = RR.Registry(tmp_path / "registry.jsonl")
    for r in rows:
        reg.append(r)
    return reg


def test_circuit_breaker_after_ignores_pre_resume_failures(tmp_path):
    old = [_row(f"2026-11-24T10:00:{i:02d}+00:00", status="failed") for i in range(12)]
    new_ok = [_row(f"2026-11-25T10:00:{i:02d}+00:00") for i in range(12)]
    reg = _registry_with(tmp_path, old + new_ok)
    # without `after` (old behavior): 12 bad out of 24 = 50% > 20%, trips
    assert "rate" in RR.circuit_breaker({}, reg, None)[0]
    assert "rate" in RR.circuit_breaker({}, reg, None, after=None)[0]
    # with `after` = run start: earlier failures are ignored
    assert RR.circuit_breaker({}, reg, None, after="2026-11-25T00:00:00+00:00") is None

    # new failures (>20% of last 50) still trip even with `after`
    recent = [_row(f"2026-11-25T11:00:{i:02d}+00:00", status="failed" if i < 4 else "ok") for i in range(12)]
    reg2 = RR.Registry(tmp_path / "registry2.jsonl")
    for r in old + recent:
        reg2.append(r)
    tripped = RR.circuit_breaker({}, reg2, None, after="2026-11-25T00:00:00+00:00")
    assert tripped and "4/12" in tripped[0]
    # invalid outputs after `after` also count
    reg3 = RR.Registry(tmp_path / "registry3.jsonl")
    for r in old + [_row(f"2026-11-25T11:00:{i:02d}+00:00", valid=i >= 3) for i in range(10)]:
        reg3.append(r)
    assert "invalid" in RR.circuit_breaker({}, reg3, None, after="2026-11-25T00:00:00+00:00")[0]
    # fewer than 10 new rows: rate is not evaluated
    reg4 = RR.Registry(tmp_path / "registry4.jsonl")
    for r in old + [_row(f"2026-11-25T11:00:{i:02d}+00:00", status="failed") for i in range(9)]:
        reg4.append(r)
    assert RR.circuit_breaker({}, reg4, None, after="2026-11-25T00:00:00+00:00") is None


def test_circuit_breaker_quota_still_trips_with_after(tmp_path):
    reg = _registry_with(tmp_path, [])
    results = {"g1_T1": {"status": "ok", "output": MSG_QUOTA, "error": None}}
    tripped = RR.circuit_breaker(results, reg, None, after="2099-01-01T00:00:00+00:00")
    assert tripped and "quota" in tripped[0] and tripped[1] == 87


def test_run_tasks_does_not_re_trip_on_pre_pause_failures(tmp_path):
    # registry from an earlier run: 12 failures, then PAUSE.json manually removed
    reg = RR.Registry(tmp_path / "registry.jsonl")
    for i in range(12):
        reg.append(_row(f"2000-01-01T00:00:{i:02d}+00:00", status="failed"))
    tasks = [_task(f"g{i}_T1", f"p{i}") for i in range(1, 11)]
    r = _run(tasks, tmp_path, executor=FakeExecutor(), chunk_size=100, validator=_json_ok)
    assert r["stopped"] is None and r["executed"] == 10 and not (tmp_path / "PAUSE.json").exists()


def test_unparseable_outputs_count_as_bad(tmp_path):
    tasks = [_task(f"g{i}_T1", f"p{i}") for i in range(1, 11)]
    outputs = {f"g{i}_T1": "free text, not json" for i in range(1, 4)}  # 3/10 = 30%
    r = _run(
        tasks, tmp_path, executor=FakeExecutor(outputs=outputs), chunk_size=100, validator=_json_ok
    )
    assert "invalid" in r["stopped"]


def test_stop_file_and_strata_active(tmp_path, monkeypatch):
    (tmp_path / "STOP").write_text("")
    f = FakeExecutor()
    r = _run([_task("g1_T1")], tmp_path, executor=f)
    assert "STOP" in r["stopped"] and f.calls == []
    (tmp_path / "STOP").unlink()

    from cr import gpu_guard

    def busy(caller="GPU job"):
        raise gpu_guard.GpuBusyError("Strata is active")

    monkeypatch.setattr(gpu_guard, "reject_if_strata_active", busy)
    r = RR.run_tasks(
        [_task("g1_T1")], tmp_path, RR.Budget(), executor=f, log=lambda m: None
    )
    assert "Strata active" in r["stopped"] and f.calls == []


def test_budget_roundtrips_to_disk(tmp_path):
    b = RR.Budget(calls=10, tokens=5, sol_calls=2, calls_per_hour=7)
    b.save(tmp_path / "budget.json")
    assert RR.Budget.from_file(tmp_path / "budget.json") == b


@pytest.mark.parametrize("count", [1, 5])
def test_run_chunks_write_status(tmp_path, count):
    _run([_task(f"g{i}_T1", f"p{i}") for i in range(1, count + 1)], tmp_path)
    status = json.loads((tmp_path / "status.json").read_text())
    assert (
        status["calls"] == count
        and status["tokens"] == 100 * count
        and status["breaker"] is None
    )


# ------------------------------------------------------------------------------- tiers in registry


def _registry_rows(work_dir):
    return [json.loads(x) for x in (work_dir / "registry.jsonl").read_text().splitlines()]


def test_registry_records_tier_default_r1(tmp_path):
    _run([_task("g1_T1", "a")], tmp_path)
    _run([_task("g2_T1", "b")], tmp_path, tier="r1t")
    rows = _registry_rows(tmp_path)
    assert [(r["id"], r["tier"]) for r in rows] == [("g1_T1", "r1"), ("g2_T1", "r1t")]


def test_totals_filtered_by_tier_and_legacy_rows_default_to_r1(tmp_path):
    reg = RR.Registry(tmp_path / "registry.jsonl")
    base = {"t": 9e12, "status": "ok", "tokens": 10, "model": "openai-codex/gpt-6-luna"}
    reg.append({**base, "id": "g1_T1"})  # legacy row: no tier field
    reg.append({**base, "id": "g2_T1", "tier": "r1"})
    reg.append({**base, "id": "g3_T3a", "tier": "r1t", "tokens": 40})
    reg.append({**base, "id": "g4_J", "tier": "r1t", "model": "openai-codex/gpt-6.2-sol"})
    assert reg.totals() == {"calls": 4, "tokens": 70, "sol_calls": 1}  # shared: all
    assert reg.totals(tier="r1") == {"calls": 2, "tokens": 20, "sol_calls": 0}
    assert reg.totals(tier="r1t") == {"calls": 2, "tokens": 50, "sol_calls": 1}
    assert reg.totals(last_hour=True, tier="r1t")["calls"] == 2


def test_budgets_remain_shared_across_tiers(tmp_path):
    # two calls already made by r1: the 3-call budget also applies to r1t (single shared counter)
    _run([_task("g1_T1", "a"), _task("g2_T1", "b")], tmp_path)
    r = _run(
        [_task("g3_T1", "c"), _task("g4_T1", "d")],
        tmp_path,
        budget=RR.Budget(calls=3),
        tier="r1t",
    )
    assert r["executed"] == 0 and "calls budget exceeded" in r["stopped"]
