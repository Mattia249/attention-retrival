"""Phase-2 question repair orchestrator: full dataset, resumable tranche by tranche.

Plan: ``data/jobs/piano-workflow-gpt.md`` (§4 Phase 2, §5 quota safeguards, §5bis tiers). Each
tranche is a slice of ``--tranche-dim`` items ordered by ``gid`` with its files in
``OUT/phase2/tNNN/`` (or ``OUT/fase2/tNNN/`` when ``OUT/fase2`` already exists); ``lavoro/``
(budget, cache, call registry) is shared with Phase 1, so ``budget.json`` caps govern the whole
pipeline.

Subcommands:
  run       for each unfinished tranche: triage -> decide (``--clean-sample 1.0``: judge sees EVERY
            non-discarded item) -> repair -> verify -> judge, invoking ``gpt_review.py`` in-process.
            Progress is saved after every step in ``OUT/phase2/state.json`` (or existing
            ``OUT/fase2/stato.json``): an interrupted tranche resumes from its first unfinished step
            and completed tranches are skipped. Stops BEFORE starting/resuming a tranche if:
            ``lavoro/STOP``, ``lavoro/PAUSE.json``, or ``lavoro/PAUSA.json`` exists; a
            ``budget.json`` cap is reached or the estimated tranche exceeds it; run consumption plus
            estimate exceeds ``--max-tokens-run``; or the Strata GPU guard rejects execution. Any
            non-zero subcommand stops the run immediately (no retry loop). Exit codes: 0 all done,
            3 stopped intentionally (budget, STOP, PAUSE, Strata, circuit breaker), 1 subcommand
            error, 2 invalid arguments. ``--dry-run`` prints the per-tranche estimate only.
  status    progress, usage, and remaining-work estimate extrapolated from completed tranches.
  merge     concatenate completed tranches into ``OUT/phase2/dev-p2r1-phase2.jsonl`` (plus
            ``.discarded.jsonl`` and ``.edits.jsonl``) using ``assemble`` rules and write
            ``report.json`` / ``report.md``. Never modifies Phase 1 files.
  sample    build a reproducible stratified blind-audit sample (``audit_in.json`` + separate
            ``audit_key.json``).

No function here calls a model except via ``gpt_review.py`` / ``repair_run.run_tasks``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import repair as R  # noqa: E402
from cr.data import repair_assemble as A  # noqa: E402
from cr.data import repair_phases as RF  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402


def _load_gr():
    path = Path(__file__).resolve().parent / "gpt_review.py"
    spec = importlib.util.spec_from_file_location("gpt_review", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gpt_review", mod)
    spec.loader.exec_module(mod)
    return mod


GR = sys.modules.get("gpt_review") or _load_gr()

OUT = GR.OUT
DEV = GR.DEV
EXTRACTED = GR.EXTRACTED
STEPS = ("triage", "decide", "repair", "verify", "judge")
_STEP_ALIASES = {
    "decidi": "decide",
    "ripara": "repair",
    "verifica": "verify",
    "giudica": "judge",
}
_OUTCOME_ALIASES = {
    "invariata": "unchanged",
    "modificata": "edited",
    "scartata": "discarded",
    "in_attesa": "pending",
}
FIRST_TRANCHE_RAMP = 16
CLEAN_SAMPLE = 1.0
PREFIX = "dev-p2r1-phase2"
STATE_VERSION = 1
STATUS_COMPLETED = "completed"
# Fallback estimates (calls per item, tokens per call) before rewrite/verify rows appear in registry.
REGISTRY_FALLBACK = {"rewrite": (0.2, 1500), "verify": (0.27, 1800)}


def set_out(out: Path, dev: Path | None = None, extracted: Path | None = None) -> None:
    """Point both this module and ``gpt_review`` to another ``OUT`` directory (tests/dry runs)."""
    global OUT, DEV, EXTRACTED
    out = Path(out)
    OUT = out
    GR.OUT = out
    GR.KEY = out / "key.json"
    GR.ACTIONS = out / "actions.jsonl"
    GR.REWRITES = out / "rewrites.jsonl"
    GR.VERIFY = out / "verify.jsonl"
    GR.JUDGE = out / "judge.jsonl"
    if dev is not None:
        DEV = GR.DEV = Path(dev)
    if extracted is not None:
        EXTRACTED = GR.EXTRACTED = Path(extracted)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def phase2_dir(out: Path | None = None) -> Path:
    base = out or OUT
    if (base / "fase2").exists() and not (base / "phase2").exists():
        return base / "fase2"
    return base / "phase2"


def tranche_name(i: int) -> str:
    return f"t{i:03d}"


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _existing_or(primary: Path, legacy: Path) -> Path:
    if primary.exists():
        return primary
    if legacy.exists():
        return legacy
    return primary


# ------------------------------------------------------------------------------------------ tranches


def sorted_gids(items: dict[str, dict]) -> list[str]:
    return sorted(items)


def n_tranches(n_items: int, dim: int) -> int:
    return -(-n_items // dim)


def tranche_items(items: dict[str, dict], i: int, dim: int) -> list[dict]:
    """Items of tranche ``i`` (same slice as ``gpt_review.py --tranche i:dim``)."""
    return [items[g] for g in GR.slice_tranche(sorted_gids(items), f"{i}:{dim}")]


# --------------------------------------------------------------------------------------------- state


def state_path(out: Path | None = None) -> Path:
    d = phase2_dir(out)
    return _existing_or(d / "state.json", d / "stato.json")


def _normalize_tranche(tr: dict) -> dict:
    if "stato" in tr or "passi_fatti" in tr or "esiti" in tr:
        raw_status = tr.get("status", tr.get("stato", "running"))
        status = STATUS_COMPLETED if raw_status == "completata" else raw_status
        steps = [_STEP_ALIASES.get(s, s) for s in tr.get("steps_done", tr.get("passi_fatti", []))]
        outcomes_raw = tr.get("outcomes", tr.get("esiti"))
        outcomes = None
        if isinstance(outcomes_raw, dict):
            ctrl_raw = outcomes_raw.get("controls", outcomes_raw.get("controlli", {}))
            outcomes = {
                "unchanged": outcomes_raw.get("unchanged", outcomes_raw.get("invariata", 0)),
                "edited": outcomes_raw.get("edited", outcomes_raw.get("modificata", 0)),
                "discarded": outcomes_raw.get("discarded", outcomes_raw.get("scartata", 0)),
                "pending": outcomes_raw.get("pending", outcomes_raw.get("in_attesa", 0)),
                "edit_types": outcomes_raw.get("edit_types", outcomes_raw.get("tipi_modifica", {})),
                "with_reservation": outcomes_raw.get("with_reservation", outcomes_raw.get("con_riserva", 0)),
                "to_judge": outcomes_raw.get("to_judge", outcomes_raw.get("al_giudice", 0)),
                "invalid_judgments": outcomes_raw.get(
                    "invalid_judgments", outcomes_raw.get("giudizi_non_validi", 0)
                ),
                "controls": {
                    "n": ctrl_raw.get("n", 0),
                    "discarded": ctrl_raw.get("discarded", ctrl_raw.get("scartati", 0)),
                    "edited": ctrl_raw.get("edited", ctrl_raw.get("modificati", 0)),
                    "pending": ctrl_raw.get("pending", ctrl_raw.get("in_attesa", 0)),
                },
            }
        raw_fam = tr.get("by_family", tr.get("per_famiglia", {}))
        by_fam = {
            f: {"calls": v.get("calls", v.get("chiamate", 0)), "tokens": v.get("tokens", v.get("token", 0))}
            for f, v in raw_fam.items()
        }
        return {
            "name": tr.get("name", tr.get("nome")),
            "items": tr.get("items", tr.get("item", 0)),
            "status": status,
            "steps_done": steps,
            "calls": tr.get("calls", tr.get("chiamate", 0)),
            "tokens": tr.get("tokens", tr.get("token", 0)),
            "sol_calls": tr.get("sol_calls", tr.get("chiamate_sol", 0)),
            "token_sol": tr.get("token_sol", 0),
            "invalid": tr.get("invalid", tr.get("non_valide", 0)),
            "by_family": by_fam,
            "duration_s": tr.get("duration_s", tr.get("durata_s", 0.0)),
            "outcomes": outcomes,
            "stop_reason": tr.get("stop_reason", tr.get("motivo_arresto")),
            "started": tr.get("started", tr.get("avvio")),
            "finished": tr.get("finished", tr.get("fine")),
        }
    return tr


def _normalize_state(st: dict) -> dict:
    if "tranche" in st and "tranches" not in st:
        raw_tr = st.get("tranche", {})
        return {
            "version": st.get("version", st.get("versione", STATE_VERSION)),
            "tier": st.get("tier", st.get("livelli")),
            "tranche_dim": st.get("tranche_dim"),
            "n_items": st.get("n_items", st.get("n_item")),
            "n_tranches": st.get("n_tranches", st.get("n_tranche")),
            "first_start_t": st.get("first_start_t", st.get("primo_avvio_t")),
            "first_start": st.get("first_start", st.get("primo_avvio")),
            "starts": st.get("starts", st.get("avvii", [])),
            "tranches": {k: _normalize_tranche(v) for k, v in raw_tr.items()},
            "last_stop": st.get("last_stop", st.get("ultimo_arresto")),
        }
    return st


def read_state(out: Path | None = None) -> dict | None:
    p = state_path(out)
    if not p.exists():
        return None
    return _normalize_state(json.loads(p.read_text(encoding="utf-8")))


def new_state(tier: str, dim: int, n_items: int) -> dict:
    return {
        "version": STATE_VERSION,
        "tier": tier,
        "tranche_dim": dim,
        "n_items": n_items,
        "n_tranches": n_tranches(n_items, dim),
        "first_start_t": None,
        "first_start": None,
        "starts": [],
        "tranches": {},
        "last_stop": None,
    }


def empty_tranche(i: int, n_items: int) -> dict:
    return {
        "name": tranche_name(i),
        "items": n_items,
        "status": "running",
        "steps_done": [],
        "calls": 0,
        "tokens": 0,
        "sol_calls": 0,
        "token_sol": 0,
        "invalid": 0,
        "by_family": {},
        "duration_s": 0.0,
        "outcomes": None,
        "stop_reason": None,
        "started": _now(),
        "finished": None,
    }


def check_compat(state: dict, tier: str, dim: int, n_items: int) -> str | None:
    """An existing state file only applies to matching partition parameters."""
    for key, val in (("tier", tier), ("tranche_dim", dim), ("n_items", n_items)):
        if state.get(key) != val:
            return (
                f"existing state file has {key}={state.get(key)!r}, requested {val!r}: "
                "use matching parameters (or move the phase2 directory)"
            )
    return None


# ------------------------------------------------------------------------------------------ registry


def registry_rows(work_dir: Path) -> list[dict]:
    return RR.Registry(RR._registry_path(work_dir)).rows()


def sum_rows(rows: list[dict]) -> dict:
    """Calls, tokens, Sol counts, invalid outputs, and per-family totals for a list of registry rows."""
    by_family: dict[str, dict] = defaultdict(lambda: {"calls": 0, "tokens": 0})
    for r in rows:
        fam = A.model_family(r.get("model", r.get("modello")))
        tok = r.get("tokens", r.get("token")) or 0
        by_family[fam]["calls"] += 1
        by_family[fam]["tokens"] += tok
    sol = [r for r in rows if "sol" in str(r.get("model", r.get("modello")) or "")]
    return {
        "calls": len(rows),
        "tokens": sum(r.get("tokens", r.get("token")) or 0 for r in rows),
        "sol_calls": len(sol),
        "token_sol": sum(r.get("tokens", r.get("token")) or 0 for r in sol),
        "invalid": sum(
            1
            for r in rows
            if r.get("status", r.get("stato")) != "ok" or not r.get("valid", r.get("valida", True))
        ),
        "by_family": dict(by_family),
    }


def add_costs(tr: dict, new_rows: list[dict]) -> None:
    """Accumulate registry rows written since the previous checkpoint into ``tr``."""
    d = sum_rows(new_rows)
    for k in ("calls", "tokens", "sol_calls", "token_sol", "invalid"):
        tr[k] += d[k]
    for fam, v in d["by_family"].items():
        slot = tr["by_family"].setdefault(fam, {"calls": 0, "tokens": 0})
        slot["calls"] += v["calls"]
        slot["tokens"] += v["tokens"]


def run_tokens(rows: list[dict], start_t: float) -> int:
    """Tokens from registry rows recorded AFTER ``start_t``."""
    return sum(r.get("tokens", r.get("token")) or 0 for r in rows if (r.get("t") or 0) > start_t)


# ----------------------------------------------------------------------------------------- estimates


def sum_by_family(tasks: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = defaultdict(lambda: {"tasks": 0, "tokens": 0})
    for c in tasks:
        fam = A.model_family(c["model"])
        out[fam]["tasks"] += 1
        out[fam]["tokens"] += RR.estimate_tokens(c["prompt"], c["model"])
    return dict(out)


def registry_averages(rows: list[dict], tier: str) -> dict:
    """Calls per item and tokens per call for rewrite/verify measured from Phase-1 registry rows."""
    rows_t = [r for r in rows if A.row_tier(r) == tier] or rows
    gids, by_phase = set(), defaultdict(list)
    for r in rows_t:
        gid, phase, _ = A.classify_call(r.get("id", ""))
        if phase == "triage" and gid:
            gids.add(gid)
        by_phase[phase].append(r.get("tokens", r.get("token")) or 0)
    out = {}
    for phase in ("rewrite", "verify"):
        vals = by_phase.get(phase)
        if gids and vals:
            out[phase] = (len(vals) / len(gids), sum(vals) / len(vals))
        else:
            out[phase] = REGISTRY_FALLBACK[phase]
    return out


def estimate_tranche(
    selected: list[dict],
    tier: str,
    averages: dict,
    key: dict[str, dict] | None = None,
    cache: RR.Cache | None = None,
) -> dict:
    """Estimate tasks and tokens per step and model family for one tranche."""
    key = key or {}
    triage = GR.step_tasks("triage", selected, tier)
    n_cache = 0
    if cache is not None:
        triage, from_cache = RR.resolve_cache(triage, cache)
        n_cache = len(from_cache)
    judge = [
        RF.task_judge(it, None, None, None, **GR.tier_kw(tier))
        for it in selected
        if not it.get("d3")
        or (key.get(it["gid"]) or {}).get("control")
        or (key.get(it["gid"]) or {}).get("controllo")
    ]
    if cache is not None:
        judge, _ = RR.resolve_cache(judge, cache)
    by_step = {"triage": sum_by_family(triage), "judge": sum_by_family(judge)}
    for step, phase, ttype in (
        ("repair", "rewrite", "R1"),
        ("verify", "verify", "T1v"),
    ):
        per_item, tok = averages[phase]
        n = round(per_item * len(selected))
        model, _ = R.tier_model(tier, ttype)
        by_step[step] = (
            {A.model_family(model): {"tasks": n, "tokens": int(n * tok)}} if n else {}
        )
    return {"items": len(selected), "in_cache": n_cache, "by_step": by_step}


def estimate_totals(est: dict, steps: tuple[str, ...] = STEPS) -> dict:
    """Aggregate tasks, tokens, Sol counts, and family breakdown across ``steps``."""
    by_family: dict[str, dict] = defaultdict(lambda: {"tasks": 0, "tokens": 0})
    for step in steps:
        for fam, v in est["by_step"].get(step, {}).items():
            by_family[fam]["tasks"] += v["tasks"]
            by_family[fam]["tokens"] += v["tokens"]
    sol = by_family.get("Sol", {"tasks": 0, "tokens": 0})
    return {
        "tasks": sum(v["tasks"] for v in by_family.values()),
        "tokens": sum(v["tokens"] for v in by_family.values()),
        "sol_calls": sol["tasks"],
        "token_sol": sol["tokens"],
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
    }


def budget_reason(tot: dict, est: dict, budget: RR.Budget) -> str | None:
    """Return block message if ``budget.json`` cap is reached or tranche estimate exceeds it."""
    for key, label, planned in (
        ("calls", "calls", est["tasks"]),
        ("tokens", "tokens", est["tokens"]),
        ("sol_calls", "Sol calls", est["sol_calls"]),
    ):
        cap = getattr(budget, key)
        if tot[key] >= cap:
            return f"{label} budget reached ({tot[key]} >= {cap})"
        if tot[key] + planned > cap:
            return f"{label} budget (used {tot[key]} + ~{planned} estimated > {cap})"
    return None


# ---------------------------------------------------------------------------------------------- plan


class Context:
    """Everything needed to decide whether a tranche may launch."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = OUT
        self.work_dir = OUT / "lavoro"
        self.tier = a.tier
        self.dim = a.tranche_dim
        self.items = GR.load_items()
        key_p = _existing_or(OUT / "key.json", OUT / "chiave.json")
        self.key = json.loads(key_p.read_text(encoding="utf-8"))
        budget_file = self.work_dir / "budget.json"
        self.budgets = RR.Budget.from_file(budget_file) if budget_file.exists() else GR.BUDGET_PHASE1
        self.registry = RR.Registry(RR._registry_path(self.work_dir))
        cache_p = self.work_dir / "cache.jsonl"
        self.cache = RR.Cache(cache_p) if cache_p.exists() else None
        self.averages = registry_averages(self.registry.rows(), self.tier)
        self.n_tranches = n_tranches(len(self.items), self.dim)

    def estimate(self, i: int) -> dict:
        return estimate_tranche(
            tranche_items(self.items, i, self.dim),
            self.tier,
            self.averages,
            self.key,
            self.cache,
        )


def reason_before_tranche(
    ctx: Context,
    i: int,
    steps_done: list[str],
    start_t: float,
    run_usage: list[int],
    check_strata: bool = True,
) -> tuple[str | None, dict]:
    """Return ``(stop_reason_or_None, remaining_estimate)`` before starting/resuming tranche ``i``."""
    est = ctx.estimate(i)
    remaining = estimate_totals(est, tuple(s for s in STEPS if s not in steps_done))
    registry = RR.Registry(RR._registry_path(ctx.work_dir))
    reason = RR.stop_reason(ctx.work_dir, ctx.budgets, registry, [], check_strata)
    if reason:
        return reason, remaining
    reason = budget_reason(registry.totals(), remaining, ctx.budgets)
    if reason:
        return reason, remaining
    max_tokens = ctx.a.max_tokens_run
    if max_tokens is not None:
        used = run_tokens(registry.rows(), start_t)
        forecast = int(statistics.mean(run_usage)) if run_usage else remaining["tokens"]
        if used > max_tokens:
            return f"run token cap ({used} > {max_tokens})", remaining
        if used + forecast > max_tokens:
            return (
                f"run token cap ({used} used + ~{forecast} forecast for tranche {i} > {max_tokens})",
                remaining,
            )
    return None, remaining


def plan_run(a: argparse.Namespace, check_strata: bool = True) -> int:
    """``run --dry-run``: print per-tranche estimate and where caps would halt the run."""
    ctx = Context(a)
    state = read_state()
    start_i, end_i = tranche_range(a, ctx.n_tranches)
    tot = ctx.registry.totals()
    print(
        f"PLAN (dry-run, no model calls, no writes): {len(ctx.items)} items in {ctx.n_tranches} tranches "
        f"of {ctx.dim}; tier {ctx.tier}; judge on EVERY item (clean-sample {a.clean_sample})"
    )
    print(f"budget.json caps: {ctx.budgets}")
    print(
        f"shared registry: {tot['calls']} calls, {tot['tokens']} tokens, {tot['sol_calls']} Sol; "
        f"--max-tokens-run {a.max_tokens_run}; parallelism {a.max_parallel} "
        f"(judge {a.max_parallel_sol}, first triage tranche {min(FIRST_TRANCHE_RAMP, a.max_parallel)})"
    )
    print(
        "estimates: triage exact (real prompts minus cache); judge = upper bound on calls; "
        "repair/verify extrapolated from registry"
    )
    cum = {"tasks": 0, "tokens": 0, "sol_calls": 0}
    by_family: dict[str, dict] = defaultdict(lambda: {"tasks": 0, "tokens": 0})
    first_est = {}
    stop_budget = stop_run = None
    for i in range(start_i, end_i + 1):
        done = bool(state and state["tranches"].get(str(i), {}).get("status") == STATUS_COMPLETED)
        st = ctx.estimate(i)
        t = estimate_totals(st)
        if not first_est:
            first_est = {"tranche": i, **t, "by_step": st["by_step"], "in_cache": st["in_cache"]}
        fam_line = " ".join(
            f"{f} {v['tasks']}/{v['tokens'] / 1e6:.2f}M" for f, v in t["by_family"].items()
        )
        tag = "ALREADY DONE" if done else ""
        if not done:
            reason = budget_reason(
                {
                    "calls": tot["calls"] + cum["tasks"],
                    "tokens": tot["tokens"] + cum["tokens"],
                    "sol_calls": tot["sol_calls"] + cum["sol_calls"],
                },
                t,
                ctx.budgets,
            )
            if reason and stop_budget is None:
                stop_budget = (i, reason)
            if (
                a.max_tokens_run is not None
                and stop_run is None
                and cum["tokens"] + t["tokens"] > a.max_tokens_run
            ):
                stop_run = (i, f"{cum['tokens']} + ~{t['tokens']} > {a.max_tokens_run}")
            cum["tasks"] += t["tasks"]
            cum["tokens"] += t["tokens"]
            cum["sol_calls"] += t["sol_calls"]
            for fam, v in t["by_family"].items():
                by_family[fam]["tasks"] += v["tasks"]
                by_family[fam]["tokens"] += v["tokens"]
        print(
            f"  {tranche_name(i)}: {st['items']:>3} items, {t['tasks']:>5} tasks ~{t['tokens'] / 1e6:.2f}M tokens "
            f"(Sol {t['sol_calls']}); {fam_line}; cached {st['in_cache']} {tag}".rstrip()
        )
    print(
        f"TOTAL remaining: {cum['tasks']} tasks ~{cum['tokens'] / 1e6:.2f}M tokens, Sol {cum['sol_calls']}; "
        f"by model: "
        + ", ".join(
            f"{f} {v['tasks']} tasks ~{v['tokens'] / 1e6:.2f}M" for f, v in sorted(by_family.items())
        )
    )
    if first_est:
        print(
            f"FIRST TRANCHE ({tranche_name(first_est['tranche'])}): {first_est['tasks']} tasks "
            f"~{first_est['tokens'] / 1e6:.2f}M tokens; by step: "
            + "; ".join(
                f"{p} "
                + (
                    ", ".join(f"{f} {v['tasks']}/{v['tokens'] / 1e6:.2f}M" for f, v in d.items())
                    or "-"
                )
                for p, d in first_est["by_step"].items()
            )
        )
    for label, stop in (("budget.json caps", stop_budget), ("--max-tokens-run", stop_run)):
        if stop:
            print(f"PROJECTED STOP from {label}: before tranche {stop[0]} ({stop[1]})")
    if not (stop_budget or stop_run):
        print("no cap would stop the run")
    if check_strata:
        try:
            RR.stop_reason(ctx.work_dir, ctx.budgets, ctx.registry, [], True)
        except Exception as e:  # noqa: BLE001 - informational only
            print(f"Strata guard unreachable: {e}")
    file_reason = RR.stop_reason(ctx.work_dir, ctx.budgets, ctx.registry, [], False)
    if file_reason:
        print(f"WARNING right now: {file_reason}")
    return 0


# ----------------------------------------------------------------------------------------- execution


class _Tee(io.TextIOBase):
    """Mirror stdout writes into a buffer so subcommand stop reasons can be inspected."""

    def __init__(self, dest):
        self.dest = dest
        self.buf = io.StringIO()

    def write(self, s):
        self.buf.write(s)
        return self.dest.write(s)

    def flush(self):
        self.dest.flush()


STOP_REASON_RE = re.compile(
    r"^(STOP before chunk.*|CIRCUIT BREAKER.*|STOP prima del pezzo.*|INTERRUTTORE.*)$",
    re.MULTILINE,
)


def call_step(execute: Callable[[list[str]], int], argv: list[str]) -> tuple[int, str, str | None]:
    """Run a subcommand capturing stdout and errors as ``(rc, stdout, error)``."""
    tee = _Tee(sys.stdout)
    error = None
    try:
        with contextlib.redirect_stdout(tee):
            rc = execute(argv)
        rc = 0 if rc is None else int(rc)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int | type(None)):
            error = str(e.code)
        if e.code is None:
            rc = 0
    except Exception as e:  # noqa: BLE001
        rc, error = 1, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"
    return rc, tee.buf.getvalue(), error


def argv_step(step: str, i: int, a: argparse.Namespace, first_tranche: bool) -> list[str]:
    base = [
        "--set",
        "all",
        "--tranche",
        f"{i}:{a.tranche_dim}",
        "--dir",
        tranche_name(i),
        "--tier",
        a.tier,
    ]
    if step == "triage":
        par = min(FIRST_TRANCHE_RAMP, a.max_parallel) if first_tranche else a.max_parallel
        return ["run", "triage", *base, "--max-parallel", str(par)]
    if step == "decide":
        return ["decide", *base, "--clean-sample", str(a.clean_sample)]
    if step in ("repair", "verify"):
        return [step, *base, "--max-parallel", str(a.max_parallel)]
    if step == "judge":
        return [
            "judge",
            *base,
            "--clean-sample",
            str(a.clean_sample),
            "--max-parallel",
            str(a.max_parallel_sol),
        ]
    raise ValueError(f"unknown step: {step}")


def check_judge_sees_all(
    i: int, a: argparse.Namespace, items: dict[str, dict]
) -> str | None:
    """After ``decide``, verify ``--clean-sample 1.0`` queues EVERY non-discarded item plus controls."""
    if a.clean_sample < 1.0:
        return None
    folder = tranche_name(i)
    actions = GR.load_actions(GR.read_path_for("actions", a.tier, folder))
    key_p = _existing_or(OUT / "key.json", OUT / "chiave.json")
    key = json.loads(key_p.read_text(encoding="utf-8"))
    gids = {it["gid"] for it in tranche_items(items, i, a.tranche_dim)}
    controls = {
        g for g in gids if key.get(g, {}).get("control") or key.get(g, {}).get("controllo")
    }
    why = RF.select_for_judge(actions, controls, a.clean_sample)
    expected = {
        g for g, az in actions.items() if az.get("discard", az.get("scarta")) is None
    } | controls
    if set(why) != expected:
        missing = sorted(expected - set(why))[:5]
        return (
            f"judge does not see all items of tranche {i}: missing {missing} "
            f"({len(why)}/{len(expected)})"
        )
    return None


def tranche_outcomes(i: int, a: argparse.Namespace, items: dict[str, dict], key: dict) -> dict:
    """Final per-state counts (real items and controls) from tranche output files."""
    folder = tranche_name(i)
    az, ri, ve, gi = (
        A.latest_by_gid(GR.read_if_exists(p)) if (p := GR.read_path_for(name, a.tier, folder)).exists() else {}
        for name in ("actions", "rewrites", "verify", "judge")
    )
    gids = [it["gid"] for it in tranche_items(items, i, a.tranche_dim)]
    states = A.states_by_gid(gids, az, ri, ve, gi)
    real = [g for g in gids if not A.is_control(key, g)]
    controls = [g for g in gids if A.is_control(key, g)]
    counts = Counter(states[g]["status"] for g in real)
    edited = [g for g in real if states[g]["status"] == "edited"]
    reserved = [g for g in edited if with_reservation(gi.get(g))]
    return {
        "unchanged": counts["unchanged"],
        "edited": counts["edited"],
        "discarded": counts["discarded"],
        "pending": counts["pending"],
        "edit_types": dict(Counter("+".join(states[g]["types"]) for g in edited)),
        "with_reservation": len(reserved),
        "to_judge": len(gi),
        "invalid_judgments": sum(1 for g in gi.values() if g.get("error") or g.get("errore")),
        "controls": {
            "n": len(controls),
            "discarded": sum(1 for g in controls if states[g]["status"] == "discarded"),
            "edited": sum(1 for g in controls if states[g]["status"] == "edited"),
            "pending": sum(1 for g in controls if states[g]["status"] == "pending"),
        },
    }


def with_reservation(judge: dict | None) -> bool:
    """True when an accepted edit has ``autonoma=no`` or ``corretta != si``."""
    g = judge or {}
    return g.get("autonoma") == "no" or g.get("corretta") != "si"


def tranche_range(a: argparse.Namespace, n: int) -> tuple[int, int]:
    start_i = a.from_tranche or 0
    end_i = n - 1 if a.to_tranche is None else min(a.to_tranche, n - 1)
    return start_i, end_i


def record_stop(state: dict, i: int | None, reason: str, code: int) -> None:
    state["last_stop"] = {"ts": _now(), "tranche": i, "code": code, "reason": reason}


def run(
    a: argparse.Namespace,
    execute: Callable[[list[str]], int] | None = None,
    check_strata: bool = True,
) -> int:
    """Tranche execution loop. ``execute(argv)`` runs a ``gpt_review`` subcommand."""
    execute = execute or GR.main
    if a.dry_run:
        return plan_run(a, check_strata)
    ctx = Context(a)
    start_i, end_i = tranche_range(a, ctx.n_tranches)
    if start_i > end_i or start_i < 0:
        print(
            f"empty tranche range: {start_i} to {end_i} (tranches 0-{ctx.n_tranches - 1})",
            file=sys.stderr,
        )
        return 2
    state = read_state() or new_state(a.tier, a.tranche_dim, len(ctx.items))
    issue = check_compat(state, a.tier, a.tranche_dim, len(ctx.items))
    if issue:
        print(f"ERROR: {issue}", file=sys.stderr)
        return 2
    start_t = time.time()
    if state["first_start_t"] is None:
        state["first_start_t"], state["first_start"] = start_t, _now()
    state["starts"].append(
        {
            "t": start_t,
            "ts": _now(),
            "from_tranche": start_i,
            "to_tranche": end_i,
            "max_tokens_run": a.max_tokens_run,
            "max_parallel": a.max_parallel,
            "max_parallel_sol": a.max_parallel_sol,
            "clean_sample": a.clean_sample,
        }
    )
    state["last_stop"] = None
    st_path = state_path()
    write_json_atomic(st_path, state)
    run_usage: list[int] = []
    for i in range(start_i, end_i + 1):
        tr = state["tranches"].get(str(i))
        if tr and tr["status"] == STATUS_COMPLETED:
            print(f"tranche {i}: already completed, skipping")
            continue
        steps_done = tr["steps_done"] if tr else []
        reason, remaining = reason_before_tranche(
            ctx, i, steps_done, start_t, run_usage, check_strata
        )
        if reason:
            record_stop(state, i, reason, 3)
            write_json_atomic(st_path, state)
            print(
                f"STOP before tranche {i}: {reason} "
                f"(remaining estimate: {remaining['tasks']} tasks, ~{remaining['tokens']} tokens)"
            )
            return 3
        n_items = len(tranche_items(ctx.items, i, a.tranche_dim))
        if tr is None:
            tr = state["tranches"][str(i)] = empty_tranche(i, n_items)
        tr["status"] = "running"
        tr["stop_reason"] = None
        first_tranche = not any(t["status"] == STATUS_COMPLETED for t in state["tranches"].values())
        rc = run_tranche(i, tr, state, a, ctx, execute, first_tranche)
        write_json_atomic(st_path, state)
        if rc != 0:
            return rc
        run_usage.append(tr["tokens"])
        out = tr["outcomes"]
        print(
            f"tranche {i} completed: {out['unchanged']} unchanged, {out['edited']} edited, "
            f"{out['discarded']} discarded, {out['pending']} pending; {tr['calls']} calls, "
            f"{tr['tokens']} tokens, {tr['sol_calls']} Sol, {tr['duration_s']:.0f} s"
        )
    print("run finished: all requested tranches completed")
    return 0


def run_tranche(
    i: int,
    tr: dict,
    state: dict,
    a: argparse.Namespace,
    ctx: Context,
    execute: Callable[[list[str]], int],
    first_tranche: bool,
) -> int:
    """Run pending steps of tranche ``i`` sequentially, checkpointing ``state`` after each."""
    st_path = state_path()
    for step in STEPS:
        if step in tr["steps_done"]:
            continue
        n_before = len(registry_rows(ctx.work_dir))
        t0 = time.time()
        print(f"--- tranche {i}, step {step}")
        rc, stdout, error = call_step(execute, argv_step(step, i, a, first_tranche))
        tr["duration_s"] = round(tr["duration_s"] + time.time() - t0, 2)
        add_costs(tr, registry_rows(ctx.work_dir)[n_before:])
        if rc == 0 and step == "decide":
            error = check_judge_sees_all(i, a, ctx.items)
            rc = 1 if error else 0
        if rc != 0:
            m = STOP_REASON_RE.search(stdout)
            reason = m.group(1) if m else (error or f"exit code {rc}")
            tr["status"] = "stopped" if rc == 3 else "failed"
            tr["stop_reason"] = f"{step}: {reason}"
            record_stop(state, i, tr["stop_reason"], 3 if rc == 3 else 1)
            write_json_atomic(st_path, state)
            print(f"STOP in tranche {i}, step {step}: {reason}", file=sys.stderr)
            return 3 if rc == 3 else 1
        tr["steps_done"].append(step)
        write_json_atomic(st_path, state)
    tr["outcomes"] = tranche_outcomes(i, a, ctx.items, ctx.key)
    tr["status"] = STATUS_COMPLETED
    tr["finished"] = _now()
    return 0


# -------------------------------------------------------------------------------------------- status


def state_summary(state: dict | None, registry: list[dict] | None = None) -> dict:
    """Progress metrics and remaining-work estimate extrapolated from completed tranches."""
    if not state:
        return {"started": False}
    done = {k: t for k, t in state["tranches"].items() if t["status"] == STATUS_COMPLETED}
    items_done = sum(t["items"] for t in done.values())
    n_tot = state["n_tranches"]
    items_rem = state["n_items"] - items_done
    totals = {
        k: sum(t[k] for t in done.values())
        for k in ("calls", "tokens", "sol_calls", "token_sol", "invalid")
    }
    durations = [t["duration_s"] for t in done.values()]
    out = {
        "started": True,
        "tier": state["tier"],
        "total_tranches": n_tot,
        "completed_tranches": len(done),
        "in_progress_tranches": sorted(
            int(k) for k, t in state["tranches"].items() if t["status"] != STATUS_COMPLETED
        ),
        "items_done": items_done,
        "total_items": state["n_items"],
        **totals,
        "mean_tranche_time_s": round(statistics.mean(durations), 1) if durations else None,
        "last_stop": state.get("last_stop"),
    }
    if items_done:
        k = items_rem / items_done
        out["remaining_estimate"] = {
            "items": items_rem,
            "calls": int(totals["calls"] * k),
            "tokens": int(totals["tokens"] * k),
            "sol_calls": int(totals["sol_calls"] * k),
            "token_sol": int(totals["token_sol"] * k),
            "time_s": int(sum(durations) * k),
        }
    else:
        out["remaining_estimate"] = None
    outcomes = Counter()
    for t in done.values():
        for k2 in ("unchanged", "edited", "discarded", "pending"):
            outcomes[k2] += (t.get("outcomes") or {}).get(k2, 0)
    out["outcomes"] = dict(outcomes)
    if registry is not None and state.get("first_start_t"):
        out["registry_since_first_start"] = sum_rows(
            [r for r in registry if (r.get("t") or 0) >= state["first_start_t"]]
        )
    return out


def cmd_status(_a: argparse.Namespace) -> int:
    state = read_state()
    work_dir = OUT / "lavoro"
    r = state_summary(state, registry_rows(work_dir))
    if not r["started"]:
        print(f"Phase 2 not started (missing {state_path()})")
        return 0
    print(
        f"Phase 2 (tier {r['tier']}): completed tranches {r['completed_tranches']}/{r['total_tranches']}, "
        f"items {r['items_done']}/{r['total_items']}"
    )
    if r["in_progress_tranches"]:
        for k in r["in_progress_tranches"]:
            t = state["tranches"][str(k)]
            print(
                f"  tranche {k}: {t['status']}, steps done {t['steps_done']}, reason: {t['stop_reason']}"
            )
    print(
        f"completed tranche usage: {r['calls']} calls, {r['tokens']} tokens, {r['sol_calls']} Sol "
        f"({r['token_sol']} Sol tokens), invalid outputs {r['invalid']}; outcomes {r['outcomes']}"
    )
    print(f"mean time per tranche: {r['mean_tranche_time_s']} s")
    s = r["remaining_estimate"]
    if s:
        print(
            f"remaining estimate ({s['items']} items): ~{s['tokens']} tokens, ~{s['calls']} calls, "
            f"~{s['sol_calls']} Sol, ~{s['time_s'] / 3600:.1f} h (extrapolated from completed tranches)"
        )
    else:
        print("remaining estimate: no completed tranche yet to extrapolate from")
    reg = r.get("registry_since_first_start")
    if reg:
        print(
            f"registry since first start: {reg['calls']} calls, {reg['tokens']} tokens, "
            f"{reg['sol_calls']} Sol"
        )
    for name in ("STOP", "PAUSE.json", "PAUSA.json"):
        if (work_dir / name).exists():
            print(f"WARNING: {work_dir / name} present")
    if r["last_stop"]:
        print(f"last stop: {r['last_stop']}")
    return 0


# --------------------------------------------------------------------------------------------- merge

PHASE2_LIMITATIONS = (
    "Judge, triage, and rewrites come from the same model family (Luna/Terra/Sol), so correlated errors "
    "are possible; independent verification comes from the blind audit (`sample`).",
    "Items marked 'with reservation' are code-accepted edits where Sol rated `autonoma=no` or `corretta != si`.",
    "The 10 negative controls calibrate the full pipeline: expected >= 9/10 discarded and 0 edited.",
    "Unfinished tranches (or pending items) are NOT included in final outputs: the set is partial while `missing` is non-empty.",
)


def load_tranche(i: int, a: argparse.Namespace) -> dict:
    folder = tranche_name(i)

    def by_gid(name: str) -> dict[str, dict]:
        p = GR.read_path_for(name, a.tier, folder)
        return A.latest_by_gid(A.read_jsonl(p)) if p.exists() else {}

    return {
        "actions": by_gid("actions"),
        "rewrites": by_gid("rewrites"),
        "verifications": by_gid("verify"),
        "judgments": by_gid("judge"),
    }


def assemble_all(
    a: argparse.Namespace, state: dict, items, key, originals, extracted: Path
) -> dict:
    """Assemble completed tranches: final, discarded, edits, pending, per-gid states, judgments."""
    text_fn = A.doc_text_loader(extracted)
    pos = {q: n for n, q in enumerate(originals)}
    final, discarded, edits, pending, gid_states, judgments = [], [], [], {}, {}, {}
    completed = sorted(
        int(k) for k, t in state["tranches"].items() if t["status"] == STATUS_COMPLETED
    )
    for i in completed:
        d = load_tranche(i, a)
        gids = sorted(
            (it["gid"] for it in tranche_items(items, i, a.tranche_dim)),
            key=lambda g: (pos.get(key[g]["qid"], len(pos)), g),
        )
        res = A.assemble(
            gids,
            originals,
            items,
            key,
            d["actions"],
            d["rewrites"],
            d["verifications"],
            d["judgments"],
            text_fn,
        )
        final += res.final
        discarded += res.discarded
        edits += res.edits
        if res.pending:
            pending[i] = res.pending
        gid_states.update(
            A.states_by_gid(gids, d["actions"], d["rewrites"], d["verifications"], d["judgments"])
        )
        judgments.update(d["judgments"])
    pos_key = lambda r: pos.get(r["qid"], len(pos))  # noqa: E731
    return {
        "completed": completed,
        "final": sorted(final, key=pos_key),
        "discarded": sorted(discarded, key=pos_key),
        "edits": sorted(edits, key=pos_key),
        "pending": pending,
        "states": gid_states,
        "judgments": judgments,
    }


def costs_phase2(state: dict, rows: list[dict]) -> dict | None:
    """Costs from registry rows written since Phase-2 first start (not by gid, since Phase-1 gids recur)."""
    t0 = state.get("first_start_t")
    if t0 is None:
        return None
    after = [r for r in rows if (r.get("t") or 0) >= t0]
    c = A.costs_from_registry(after, tier=state["tier"])
    return {
        "total": c["total"],
        "by_family": c["by_family"],
        "by_model": c["by_model"],
        "by_phase": c["by_phase"],
    }


def report_phase2(
    a: argparse.Namespace, state: dict, res: dict, items, key, originals, rows: list[dict]
) -> dict:
    real_gids = [g for g in sorted(items) if not A.is_control(key, g)]
    gid_tranche = {}
    for k in res["completed"]:
        for it in tranche_items(items, k, a.tranche_dim):
            gid_tranche[it["gid"]] = k
    decided_real = [g for g in real_gids if g in gid_tranche]
    states = {g: res["states"][g] for g in decided_real}
    counts = Counter(s["status"] for s in states.values())
    edited = [g for g in decided_real if states[g]["status"] == "edited"]
    reserved = [g for g in edited if with_reservation(res["judgments"].get(g))]
    qtype = {g: items[g].get("type", items[g].get("tipo")) for g in decided_real}
    yld = lambda gs: (  # noqa: E731
        round(sum(1 for g in gs if states[g]["status"] in ("unchanged", "edited")) / len(gs), 4)
        if gs
        else None
    )
    by_doc: dict[str, list[str]] = defaultdict(list)
    for g in decided_real:
        by_doc[items[g]["doc_id"]].append(g)
    below50 = sorted(
        (
            {"doc_id": d, "n": len(gs), "yield": yld(gs)}
            for d, gs in by_doc.items()
            if gs and yld(gs) < 0.5
        ),
        key=lambda x: x["yield"],
    )
    controls = [g for g in res["states"] if A.is_control(key, g)]
    c_status = Counter(res["states"][g]["status"] for g in controls)
    missing = [i for i in range(state["n_tranches"]) if i not in res["completed"]]
    return {
        "when": _now(),
        "tier": state["tier"],
        "tranches": {
            "total": state["n_tranches"],
            "completed": res["completed"],
            "missing": missing,
            "pending_items": {str(k): v for k, v in res["pending"].items()},
        },
        "items": {"real_total": len(real_gids), "decided": len(decided_real)},
        "counts": {
            "unchanged": counts["unchanged"],
            "edited": counts["edited"],
            "discarded": counts["discarded"],
            "pending": counts["pending"],
        },
        "yield": yld(decided_real),
        "yield_by_type": {
            t: yld([g for g in decided_real if qtype[g] == t]) for t in sorted(set(qtype.values()))
        },
        "docs_below_50": below50,
        "edit_types": dict(Counter("+".join(states[g]["types"]) for g in edited)),
        "discard_reasons": dict(
            Counter(states[g]["reason"] for g in decided_real if states[g]["status"] == "discarded")
        ),
        "with_reservation": {
            "n": len(reserved),
            "share_of_edited": round(len(reserved) / len(edited), 4) if edited else None,
            "items": [
                {
                    "gid": g,
                    "qid": key[g]["qid"],
                    "types": states[g]["types"],
                    "judge": A.clean_judgment(res["judgments"].get(g)),
                }
                for g in reserved
            ],
        },
        "negative_controls": {
            "n": len(controls),
            "rejected": c_status["discarded"],
            "edited": c_status["edited"],
            "kept_unchanged": c_status["unchanged"],
            "pending": c_status["pending"],
            "summary": f"{c_status['discarded']}/{len(controls)}",
        },
        "costs": costs_phase2(state, rows),
        "limitations": list(PHASE2_LIMITATIONS),
    }


def report_md_phase2(rep: dict) -> str:
    c, t, cn = rep["counts"], rep["tranches"], rep["negative_controls"]
    lines = [
        f"# Phase 2: dev question repair ({rep['when']})",
        "",
        f"Tier: `{rep['tier']}`. Completed tranches {len(t['completed'])}/{t['total']}; "
        f"missing: {t['missing'] or 'none'}.",
        "",
        "## Counts",
        "",
        "| outcome | items |",
        "|---|---|",
        f"| unchanged | {c['unchanged']} |",
        f"| edited | {c['edited']} |",
        f"| discarded | {c['discarded']} |",
        f"| pending | {c['pending']} |",
        "",
        f"Yield (unchanged + edited over decided): {rep['yield']}; by type: {rep['yield_by_type']}.",
        f"Edit types: {rep['edit_types']}.",
        f"Discard reasons: {rep['discard_reasons']}.",
        "",
        "## With reservation",
        "",
        f"{rep['with_reservation']['n']} edits accepted where judge gave `autonoma=no` or "
        f"`corretta != si` (share of edited: {rep['with_reservation']['share_of_edited']}).",
        "",
    ]
    for v in rep["with_reservation"]["items"]:
        lines.append(f"- {v['gid']} ({v['qid']}), types {v['types']}: judge {v['judge']}")
    lines += [
        "",
        "## Negative controls",
        "",
        f"Rejected {cn['summary']} (expected >= 9/10); edited {cn['edited']} (expected 0); "
        f"kept {cn['kept_unchanged']}; pending {cn['pending']}.",
        "",
        "## Documents below 50% yield",
        "",
    ]
    lines += [f"- {d['doc_id']}: {d['yield']} over {d['n']}" for d in rep["docs_below_50"]] or [
        "none"
    ]
    lines += ["", "## Costs by model family (from registry since first start)", ""]
    costs = rep["costs"]
    if costs:
        lines += ["| family | calls | invalid | tokens |", "|---|---|---|---|"]
        for fam, v in costs["by_family"].items():
            lines.append(f"| {fam} | {v['calls']} | {v['invalid']} | {v['tokens']} |")
        lines.append(
            f"| total | {costs['total']['calls']} | {costs['total']['invalid']} | {costs['total']['tokens']} |"
        )
    else:
        lines.append("no recorded costs")
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in rep["limitations"]]
    return "\n".join(lines) + "\n"


def cmd_merge(a: argparse.Namespace) -> int:
    state = read_state()
    if not state:
        print(f"ERROR: missing {state_path()}: run `run` first", file=sys.stderr)
        return 2
    if not DEV.exists():
        print(f"ERROR: dev file not found: {DEV}", file=sys.stderr)
        return 2
    items = GR.load_items()
    key_p = _existing_or(OUT / "key.json", OUT / "chiave.json")
    key = json.loads(key_p.read_text(encoding="utf-8"))
    originals = {r["qid"]: r for r in A.read_jsonl(DEV)}
    a.tier, a.tranche_dim = state["tier"], state["tranche_dim"]
    res = assemble_all(a, state, items, key, originals, EXTRACTED)
    out_dir = phase2_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    A.write_jsonl(out_dir / f"{PREFIX}.jsonl", res["final"])
    A.write_jsonl(out_dir / f"{PREFIX}.discarded.jsonl", res["discarded"])
    A.write_jsonl(out_dir / f"{PREFIX}.edits.jsonl", res["edits"])
    rep = report_phase2(a, state, res, items, key, originals, registry_rows(OUT / "lavoro"))
    write_json_atomic(out_dir / "report.json", rep)
    (out_dir / "report.md").write_text(report_md_phase2(rep), encoding="utf-8", newline="\n")
    c = rep["counts"]
    print(
        f"merged {len(res['completed'])}/{state['n_tranches']} tranches -> {out_dir / PREFIX}.*: "
        f"unchanged {c['unchanged']}, edited {c['edited']}, discarded {c['discarded']}, "
        f"pending {c['pending']}; with reservation {rep['with_reservation']['n']}; "
        f"controls rejected {rep['negative_controls']['summary']}; "
        f"missing tranches {rep['tranches']['missing']}"
    )
    return 0


# -------------------------------------------------------------------------------------------- sample


def cmd_sample(a: argparse.Namespace) -> int:
    """Reproducible stratified blind-audit sample: kept + discarded final items without outcome labels."""
    out_dir = phase2_dir()
    fin_p = _existing_or(out_dir / f"{PREFIX}.jsonl", out_dir / "dev-p2r1-fase2.jsonl")
    disc_p = _existing_or(
        out_dir / f"{PREFIX}.discarded.jsonl", out_dir / "dev-p2r1-fase2.scartate.jsonl"
    )
    if not fin_p.exists() or not disc_p.exists():
        print(
            f"ERROR: missing {fin_p.name} / {disc_p.name}: run `merge` first",
            file=sys.stderr,
        )
        return 2
    key_p = _existing_or(OUT / "key.json", OUT / "chiave.json")
    key = json.loads(key_p.read_text(encoding="utf-8"))
    items = GR.load_items()
    gid_by_qid = {
        c["qid"]: g for g, c in key.items() if not (c.get("control") or c.get("controllo"))
    }
    p1_p = _existing_or(OUT / "phase1.json", OUT / "fase1.json")
    phase1 = json.loads(p1_p.read_text(encoding="utf-8"))
    excluded = set()
    if not a.include_phase1:
        labeled = phase1.get("labeled") if "labeled" in phase1 else phase1.get("etichettati", [])
        excluded = {key[g]["qid"] for g in labeled}
    population = []
    for r in A.read_jsonl(fin_p):
        population.append((r, "kept"))
    for r in A.read_jsonl(disc_p):
        population.append((r, "discarded"))
    population = sorted(
        (x for x in population if x[0]["qid"] not in excluded), key=lambda x: x[0]["qid"]
    )
    by_type: dict[str, list] = defaultdict(list)
    for r, outcome in population:
        by_type[r["type"]].append((r, outcome))
    rng = random.Random(a.seed)
    n_tab = round(a.n * a.table_share)
    targets = {"tabella": n_tab, "puntuale": a.n - n_tab}
    chosen = []
    for t in sorted(by_type):
        k = min(targets.get(t, 0), len(by_type[t]))
        chosen += rng.sample(by_type[t], k)
    rng.shuffle(chosen)
    audit, audit_key = [], {}
    for n, (r, outcome) in enumerate(chosen, 1):
        g = gid_by_qid[r["qid"]]
        it = items[g]
        aid = f"a{n:03d}"
        # Audit item keys stay aligned with gpt_review_pass2/blind auditor inputs.
        audit.append(
            {
                "id": aid,
                "tipo": it.get("type", it.get("tipo")),
                "lingua": it.get("language", it.get("lingua")),
                "meta": it["meta"],
                "domanda": r["question"],
                "intestazione": r.get("header_text"),
                "risposta": r["answer_text"],
                "contesto": it.get("ctx_marked", it.get("ctx_marcato")),
            }
        )
        rep_meta = r.get("repair") or r.get("riparazione") or {}
        audit_key[aid] = {
            "gid": g,
            "qid": r["qid"],
            "outcome": outcome,
            "discard_reason": r.get("discard_reason", r.get("scarto")),
            "repair": rep_meta.get("types") or rep_meta.get("tipi"),
        }
    write_json_atomic(
        out_dir / "audit_in.json",
        {"seed": a.seed, "n": len(audit), "instructions": "evaluate every item blindly", "items": audit},
    )
    write_json_atomic(out_dir / "audit_key.json", {"seed": a.seed, "key": audit_key})
    n_kept = sum(1 for v in audit_key.values() if v["outcome"] == "kept")
    n_disc = sum(1 for v in audit_key.values() if v["outcome"] == "discarded")
    print(
        f"sample of {len(audit)} items (seed {a.seed}, phase 1 "
        f"{'included' if a.include_phase1 else 'excluded'}): "
        f"{Counter(x['tipo'] for x in audit)}; kept {n_kept}, discarded {n_disc} -> "
        f"{out_dir / 'audit_in.json'} (key separated in audit_key.json, do NOT expose to reviewer)"
    )
    return 0


# ---------------------------------------------------------------------------------------------- main


def _common_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--out", type=Path, default=None, help="OUT directory (default: gpt_review.OUT)"
    )
    sp.add_argument("--dev", type=Path, default=None, help="original dev records jsonl")
    sp.add_argument("--extracted", type=Path, default=None, help="directory with <doc_id>/text.txt")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sr = sub.add_parser("run", help="run tranches (or print plan with --dry-run)")
    _common_args(sr)
    sr.add_argument("--tier", choices=list(R.TIERS), default="r1")
    sr.add_argument("--tranche-dim", type=int, default=150)
    sr.add_argument("--max-parallel", type=int, default=50)
    sr.add_argument("--max-parallel-sol", type=int, default=24)
    sr.add_argument(
        "--max-tokens-run", type=int, required=True, help="token cap for this run"
    )
    sr.add_argument("--clean-sample", type=float, default=CLEAN_SAMPLE)
    sr.add_argument("--from-tranche", type=int, default=None, help="first tranche index (0-based)")
    sr.add_argument("--to-tranche", type=int, default=None, help="last tranche index (inclusive)")
    sr.add_argument("--dry-run", action="store_true")
    sr.set_defaults(f=run)
    ss = sub.add_parser("status", help="progress and remaining-work estimate")
    _common_args(ss)
    ss.set_defaults(f=cmd_status)
    sm = sub.add_parser("merge", help="concatenate completed tranches and write report")
    _common_args(sm)
    sm.set_defaults(f=cmd_merge)
    sc = sub.add_parser("sample", help="reproducible sample for blind audit")
    _common_args(sc)
    sc.add_argument("--n", type=int, default=100)
    sc.add_argument("--seed", type=int, default=GR.SEED)
    sc.add_argument(
        "--table-share", type=float, default=0.6, help="share of table items (plan: 60/40)"
    )
    sc.add_argument(
        "--include-phase1", action="store_true", help="include the 50 labeled Phase-1 items"
    )
    sc.set_defaults(f=cmd_sample)
    a = p.parse_args(argv)
    if a.out is not None or a.dev is not None or a.extracted is not None:
        set_out(a.out or OUT, a.dev, a.extracted)
    if a.cmd == "run" and (a.tranche_dim < 1 or a.max_parallel < 1 or a.max_parallel_sol < 1):
        print(
            "--tranche-dim, --max-parallel and --max-parallel-sol must be >= 1",
            file=sys.stderr,
        )
        return 2
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
