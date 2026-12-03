"""Execute ``agentflow`` tasks with hard quota budgets, failure circuit breaker, and disk caching.

Because the openai-codex backend does not expose quota headers, budgets are enforced
upfront per chunk before dispatch, backed by a failure-rate / 429 circuit breaker.

Compatible with existing ``budget.json``, ``cache.jsonl``, ``registro.jsonl``, and
``PAUSA.json`` / ``stato.json`` artifacts on disk.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

AGENTFLOW = Path.home() / ".claude" / "tools" / "agentflow" / "agentflow.py"

QUOTA_RE = re.compile(
    r"usage.?limit|usage_limit_reached|usage_not_included|rate_limit_exceeded|insufficient_quota|"
    r"quota exceeded|hit your chatgpt|try again in ~?\d+ ?min|too many requests|\b429\b",
    re.IGNORECASE,
)
RESET_RE = re.compile(r"try again in ~?(\d+) ?min", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"\{\{([A-Za-z0-9_-]+)\.output\}\}")
RATE_WINDOW = 50
RATE_THRESHOLD = 0.20


def is_quota_error(text: str | None) -> bool:
    return bool(text and QUOTA_RE.search(text))


def minutes_to_reset(text: str | None) -> int | None:
    m = RESET_RE.search(text or "")
    return int(m.group(1)) if m else None


def estimate_tokens(prompt: str, model: str = "") -> int:
    """Estimate input + output tokens (~3.5 chars/tok + conservative reasoning allowance)."""
    return int(len(prompt) / 3.5) + (1500 if "sol" in model else 150)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Budget:
    """Hard per-window quota caps (``budget.json``)."""

    calls: int = 600
    tokens: int = 1_500_000
    sol_calls: int = 100
    calls_per_hour: int = 1500

    @classmethod
    def from_file(cls, path: Path) -> Budget:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            calls=int(raw.get("calls", raw.get("chiamate", 600))),
            tokens=int(raw.get("tokens", raw.get("token", 1_500_000))),
            sol_calls=int(raw.get("sol_calls", raw.get("chiamate_sol", 100))),
            calls_per_hour=int(raw.get("calls_per_hour", raw.get("chiamate_ora", 1500))),
        )

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def cache_key(model: str, thinking: str, prompt: str) -> str:
    return hashlib.sha256(
        json.dumps([model, thinking, prompt], ensure_ascii=False).encode()
    ).hexdigest()


class Cache:
    """Append-only result cache: ``cache.jsonl`` (one line per successful completion)."""

    def __init__(self, path: Path):
        self.path = path
        self._d: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self._d[r["k"]] = r["o"]

    def get(self, k: str) -> str | None:
        return self._d.get(k)

    def put(self, k: str, output: str, model: str, usage: dict | None) -> None:
        if k in self._d:
            return
        self._d[k] = output
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({"k": k, "o": output, "m": model, "u": usage}, ensure_ascii=False)
                + "\n"
            )

    def __len__(self) -> int:
        return len(self._d)


class Registry:
    """Append-only call ledger (``registro.jsonl`` / ``registry.jsonl``)."""

    def __init__(self, path: Path):
        self.path = path

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [
            json.loads(r) for r in self.path.read_text(encoding="utf-8").splitlines() if r.strip()
        ]

    def append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def totals(self, last_hour: bool = False, tier: str | None = None) -> dict:
        """Compute ledger totals (shared across tiers unless ``tier`` is filtered)."""
        rows = self.rows()
        if tier is not None:
            rows = [r for r in rows if r.get("tier", r.get("livelli", "r1")) == tier]
        if last_hour:
            cutoff = time.time() - 3600
            rows = [r for r in rows if r.get("t", 0) >= cutoff]
        return {
            "calls": len(rows),
            "tokens": sum(r.get("tokens", r.get("token", 0)) for r in rows),
            "sol_calls": sum(
                1 for r in rows if "sol" in str(r.get("model", r.get("modello", "")))
            ),
        }


# ------------------------------------------------------------------------------------ Cache & DAGs


def substitute(prompt: str, outputs: dict[str, str]) -> str:
    """Replace resolved ``{{id.output}}`` placeholders, leaving unknown ones intact."""
    return PLACEHOLDER_RE.sub(lambda m: outputs.get(m.group(1), m.group(0)), prompt)


def dependencies(task: dict) -> list[str]:
    return sorted(set(PLACEHOLDER_RE.findall(task["prompt"])) | set(task.get("depends_on") or []))


def resolve_cache(tasks: list[dict], cache: Cache) -> tuple[list[dict], dict[str, str]]:
    """Split tasks into uncached work and cache hits (topologically resolved)."""
    by_id = {c["id"]: c for c in tasks}
    from_cache: dict[str, str] = {}
    to_run: list[dict] = []
    visited: set[str] = set()

    def visit(c: dict) -> None:
        if c["id"] in visited:
            return
        visited.add(c["id"])
        deps = [d for d in dependencies(c) if d in by_id]
        for d in deps:
            visit(by_id[d])
        if all(d in from_cache for d in deps):
            prompt = substitute(c["prompt"], from_cache)
            out = cache.get(cache_key(c["model"], c.get("thinking", "low"), prompt))
            if out is not None:
                from_cache[c["id"]] = out
                return
        remaining = [d for d in deps if d not in from_cache]
        t = {**c, "prompt": substitute(c["prompt"], from_cache)}
        t["depends_on"] = remaining
        to_run.append(t)

    for c in tasks:
        visit(c)
    return to_run, from_cache


def chunk_tasks(tasks: list[dict], size: int) -> list[list[dict]]:
    """Group tasks into chunks of ~``size`` without splitting item DAGs (prefix before ``_``)."""
    by_item: dict[str, list[dict]] = {}
    for c in tasks:
        by_item.setdefault(c["id"].split("_")[0], []).append(c)
    chunks: list[list[dict]] = [[]]
    for grp in by_item.values():
        if chunks[-1] and len(chunks[-1]) + len(grp) > size:
            chunks.append([])
        chunks[-1].extend(grp)
    return [p for p in chunks if p]


# ------------------------------------------------------------------------------------ Execution


def load_agentflow():
    spec = importlib.util.spec_from_file_location("agentflow", AGENTFLOW)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def agentflow_executor(tasks: list[dict], outdir: Path, max_parallel: int) -> dict[str, dict]:
    """Run one chunk via ``agentflow`` and return ``{task_id: result}``."""
    af = load_agentflow()
    outdir.mkdir(parents=True, exist_ok=True)
    normalized = af.normalize({"tasks": tasks}, base_dir=outdir)
    return af.run_workflow(normalized, outdir, max_parallel, allow_strata=False)["tasks"]


def stop_reason(
    work_dir: Path,
    budget: Budget,
    registry: Registry,
    chunk: list[dict],
    check_strata: bool = True,
) -> str | None:
    """Return block reason before dispatching ``chunk``, or ``None`` if cleared."""
    if (work_dir / "STOP").exists():
        return "STOP (STOP file present)"
    if (work_dir / "PAUSE.json").exists() or (work_dir / "PAUSA.json").exists():
        return "PAUSE file present: manual resume required"
    if check_strata:
        from cr.gpu_guard import GpuBusyError, reject_if_strata_active

        try:
            reject_if_strata_active("gpt review")
        except GpuBusyError as e:
            return f"Strata active: {e}"
    tot, hour = registry.totals(), registry.totals(last_hour=True)
    n_sol = sum(1 for c in chunk if "sol" in c["model"])
    tokens = sum(estimate_tokens(c["prompt"], c["model"]) for c in chunk)
    if tot["calls"] + len(chunk) > budget.calls:
        return f"calls budget exceeded ({tot['calls']}+{len(chunk)} > {budget.calls})"
    if tot["tokens"] + tokens > budget.tokens:
        return f"token budget exceeded ({tot['tokens']}+~{tokens} > {budget.tokens})"
    if tot["sol_calls"] + n_sol > budget.sol_calls:
        return f"Sol calls budget exceeded ({tot['sol_calls']}+{n_sol} > {budget.sol_calls})"
    if hour["calls"] + len(chunk) > budget.calls_per_hour:
        return f"hourly calls cap exceeded ({hour['calls']}+{len(chunk)} > {budget.calls_per_hour})"
    return None


def circuit_breaker(
    results: dict[str, dict],
    registry: Registry,
    validator: Callable[[str, str], bool] | None,
    after: str | None = None,
):
    """Trip on any quota message or when > 20% of the last 50 calls fail / parse invalidly."""
    for tid, r in results.items():
        text = f"{r.get('error') or ''} {r.get('output') or ''}"
        if r.get("status") != "skipped" and is_quota_error(text):
            return f"quota message in {tid}: {text.strip()[:160]}", minutes_to_reset(text)
    rows = [r for r in registry.rows() if after is None or r.get("ts", "") >= after]
    recent = rows[-RATE_WINDOW:]
    if len(recent) >= 10:
        bad = sum(
            1
            for r in recent
            if r.get("status", r.get("stato")) != "ok"
            or not r.get("valid", r.get("valida", True))
        )
        if bad / len(recent) > RATE_THRESHOLD:
            return (
                f"failure/invalid rate {bad}/{len(recent)} > {RATE_THRESHOLD:.0%}",
                None,
            )
    return None


def _registry_path(work_dir: Path) -> Path:
    legacy = work_dir / "registro.jsonl"
    if legacy.exists():
        return legacy
    return work_dir / "registry.jsonl"


def run_tasks(
    tasks: list[dict],
    work_dir: Path,
    budget: Budget,
    max_parallel: int = 8,
    chunk_size: int = 60,
    executor: Callable[[list[dict], Path, int], dict[str, dict]] | None = None,
    validator: Callable[[str, str], bool] | None = None,
    check_strata: bool = True,
    log: Callable[[str], None] = print,
    tier: str = "r1",
) -> dict:
    """Execute ``tasks`` in chunks under budget, disk cache, and circuit breaker."""
    work_dir.mkdir(parents=True, exist_ok=True)
    executor = executor or agentflow_executor
    cache, registry = Cache(work_dir / "cache.jsonl"), Registry(_registry_path(work_dir))
    results: dict[str, dict] = {}
    stopped: str | None = None
    n_run = n_cache = 0
    started = _now()
    chunks = chunk_tasks(tasks, chunk_size)
    for n, chunk in enumerate(chunks):
        to_run, from_cache = resolve_cache(chunk, cache)
        for tid, out in from_cache.items():
            results[tid] = {"status": "ok", "output": out, "source": "cache"}
        n_cache += len(from_cache)
        if not to_run:
            continue
        stopped = stop_reason(work_dir, budget, registry, to_run, check_strata)
        if stopped:
            log(f"STOP before chunk {n}: {stopped}")
            break
        pre = len(registry.rows())
        res = executor(to_run, work_dir / "runs" / f"{int(time.time())}-{n:03d}", max_parallel)
        outputs = {tid: r["output"] for tid, r in res.items() if r.get("status") == "ok"}
        for t in to_run:
            r = res[t["id"]]
            if r.get("status") == "skipped":
                results[t["id"]] = {"status": "skipped", "output": "", "source": "run"}
                continue
            u = r.get("usage") or {}
            ok = r.get("status") == "ok"
            valid = bool(ok and (validator is None or validator(t["id"], r["output"])))
            registry.append(
                {
                    "t": time.time(), "ts": _now(), "id": t["id"], "model": t["model"], "status": r.get("status"),
                    "valid": valid, "tokens": u.get("totalTokens", 0), "in": u.get("input", 0),
                    "out": u.get("output", 0), "cache": u.get("cacheRead", 0), "reasoning": u.get("reasoning", 0),
                    "dur": r.get("duration_s"), "error": (r.get("error") or "")[:160], "tier": tier,
                }
            )  # fmt: skip
            results[t["id"]] = {
                "status": r.get("status"), "output": r.get("output", ""), "source": "run", "error": r.get("error"),
            }  # fmt: skip
            if ok and not is_quota_error(r["output"]):
                prompt = substitute(t["prompt"], {**from_cache, **outputs})
                cache.put(
                    cache_key(t["model"], t.get("thinking", "low"), prompt),
                    r["output"],
                    t["model"],
                    u,
                )
        n_run += len(to_run)
        tripped = circuit_breaker(res, registry, validator, started)
        _write_status(work_dir, registry, n, len(chunks), tripped)
        if tripped:
            stopped = tripped[0]
            (work_dir / "PAUSE.json").write_text(
                json.dumps(
                    {"when": _now(), "reason": tripped[0], "minutes_to_reset": tripped[1], "chunk": n,
                     "new_tasks_in_chunk": len(registry.rows()) - pre},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )  # fmt: skip
            log(f"CIRCUIT BREAKER at chunk {n}: {tripped[0]} (manual resume only, see PAUSE.json)")
            break
        log(f"chunk {n}: {len(to_run)} executed, {len(from_cache)} cached")
    return {"results": results, "stopped": stopped, "executed": n_run, "cached": n_cache}


def _write_status(work_dir: Path, registry: Registry, chunk: int, total: int, tripped) -> None:
    (work_dir / "status.json").write_text(
        json.dumps(
            {"updated": _now(), "chunk": chunk, "total_chunks": total, **registry.totals(),
             "last_hour": registry.totals(last_hour=True), "breaker": tripped[0] if tripped else None},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )  # fmt: skip
