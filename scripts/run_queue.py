#!/usr/bin/env python
"""GPU job queue requiring a free GPU (M0-S1-T2, V5, V10-V12).

Usage::

    python scripts/run_queue.py                    # full queue
    python scripts/run_queue.py --only throughput,kernels
    python scripts/run_queue.py --min-free-gib 20

Each job runs as a subprocess with its own record under ``runs/``. The queue continues
if a job fails and **defers** (never half-runs) jobs without enough VRAM, since a
measurement taken on a busy GPU is not a valid reference.

Writes ``runs/<date>-gpu-queue/REPORT.md`` and ``queue.json``, and if ``throughput``
measures 262,144 tokens at L = 16, updates the **V5** section in the checks report.
Exit codes: 0 all ok, 3 some jobs deferred, 1 one or more jobs failed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

PYTHON = Path(sys.executable).name
V5_L = 16
V5_TOKENS = 262144


def jobs(_names: str = "") -> dict:
    """Job definitions: command, required GPU memory, what check it closes."""
    return {
        "throughput": {
            "cmd": [
                sys.executable,
                "bench/throughput_encode.py",
                "--device",
                "cuda",
                "--attn",
                "sdpa,eager",
                "--L",
                "8,12,16",
                "--sizes",
                "8192,32768,131072,262144",
                "--min-free-gib",
                "20",
                "--reps",
                "2",
            ],
            "gpu": 20.0,
            "closes": "M0-S1-T2 throughput table + V5 (262K tokens, L = 16)",
            "why": "measures 8K/32K/128K/262K table for L in {8, 12, 16}",
        },
        "kernels": {
            "cmd": [sys.executable, "scripts/check_kernels.py"],
            "gpu": 8.0,
            "closes": "V4, V5, V6, V7, V8 (with free GPU)",
            "why": "sdpa/eager comparison, int8 TOPS, PCIe under load",
        },
        "embeddings": {
            "cmd": [sys.executable, "scripts/check_embeddings.py", "--device", "cuda"],
            "gpu": 6.0,
            "closes": "V10, V11, V12",
            "why": "jina late chunking, PyLate/MaxSim, Qwen embedding+rerank",
        },
        "norms": {
            "cmd": [
                sys.executable,
                "bench/hidden_state_norms.py",
                "--tokens",
                "1000000",
                "--layers",
                "8,12,16",
                "--chunk",
                "8192",
            ],
            "gpu": 12.0,
            "closes": "T4 at chunk 8,192 (time and memory at large chunk)",
            "why": "throughput row per 1M tokens at chunk 8,192",
        },
        "vision": {
            "cmd": [sys.executable, "scripts/check_vision.py"],
            "gpu": 0.0,
            "closes": "V13",
            "why": "processor and visual tokens per page (CPU)",
        },
        "bm25": {
            "cmd": [sys.executable, "scripts/check_bm25.py"],
            "gpu": 0.0,
            "closes": "V9",
            "why": "bm25s + Italian stemming (CPU)",
        },
    }


def free_vram_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.mem_get_info()[0] / 2**30, 1)
    except Exception:
        pass
    return 999.0


def update_v5(run_root: Path) -> dict | None:
    """If the throughput job measured 262,144 tokens at L = 16, close the V5 section."""
    import new_run

    folders = sorted(run_root.glob("*-throughput-encode"), reverse=True)
    if not folders:
        return None
    data = json.loads((folders[0] / "throughput.json").read_text("utf-8"))
    raw_rows = data.get("rows") if "rows" in data else data.get("righe", [])
    row = next(
        (
            r
            for r in raw_rows
            if r.get("L") == V5_L
            and (r.get("tokens") if "tokens" in r else r.get("token")) == V5_TOKENS
            and (r.get("status") if "status" in r else r.get("esito")) == "ok"
        ),
        None,
    )
    if row is None:
        return None
    tps = row.get("tokens_per_s") if "tokens_per_s" in row else row["token_s"]
    secs = row.get("seconds") if "seconds" in row else row["secondi"]
    peak = row.get("peak_MiB") if "peak_MiB" in row else row.get("picco_MiB")
    outcome = (
        f"forward of {V5_TOKENS:,} tokens at L = {V5_L} with sdpa: **ok**, "
        f"{tps:,} tokens/s in {secs} s, peak {peak} MiB"
    )
    v_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=run_root)
    report = v_dir / "REPORT.md"
    text = report.read_text("utf-8") if report.is_file() else "# M0 Checks\n"
    marker = "<!-- checks-v5-262k -->"
    section = "\n".join(
        [
            marker,
            "",
            "## V5: forward pass at 262,144 tokens (closed)",
            "",
            "- command: `python bench/throughput_encode.py --device cuda --attn sdpa,eager "
            "--L 8,12,16 --sizes 8192,32768,131072,262144 --min-free-gib 20`",
            f"- outcome: {outcome}",
            "- FlashAttention 2 cannot be installed on this machine (CUDA 13.0 vs torch "
            "cu128): **using sdpa**, which handles 262,144 tokens; eager at 262K requires "
            "~1,025 GiB for the attention matrix alone and does not fit in 24 GiB (see "
            "`--plan`)",
            "- status: **CLOSED** (memory and runtime recorded)",
            "",
        ]
    )
    text = new_run.replace_section(text, marker, section.splitlines())
    report.write_text(text, encoding="utf-8")
    return {"outcome": outcome, "report": str(report)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", default="", help="run only these jobs, e.g. throughput,kernels")
    p.add_argument("--skip", default="", help="skip these jobs")
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=0.0,
        help="additional global threshold: queue defers jobs when GPU free memory is below it",
    )
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--timeout", type=int, default=7200, help="per-job timeout in seconds")
    a = p.parse_args(argv)
    from cr.gpu_guard import reject_if_strata_active

    reject_if_strata_active("run_queue.py")  # Strata occupies the GPU: no parallel jobs

    defs = jobs("")
    selected = [x.strip() for x in a.only.split(",") if x.strip()] or list(defs)
    skipped = {x.strip() for x in a.skip.split(",") if x.strip()}

    import new_run

    run_dir = new_run.create_run("gpu-queue", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    outcomes: list[dict] = []
    for name in selected:
        if name not in defs:
            print(f"unknown job: {name}", file=sys.stderr)
            continue
        if name in skipped:
            outcomes.append({"job": name, "status": "skipped by request"})
            continue
        defn = defs[name]
        free = free_vram_gib()
        threshold = max(defn["gpu"], a.min_free_gib)
        if free < threshold:
            outcomes.append(
                {
                    "job": name,
                    "status": f"deferred: {free} GiB free, need {threshold} GiB",
                    "command": " ".join(defn["cmd"]),
                }
            )
            print(f"[{name}] DEFERRED ({free} GiB free / {threshold} required)")
            continue
        t0 = time.perf_counter()
        print(f"[{name}] start: {' '.join(defn['cmd'])}")
        try:
            proc = subprocess.run(
                defn["cmd"], cwd=str(ROOT), timeout=a.timeout, capture_output=True, text=True
            )
            code = proc.returncode
            stdout_lines = (proc.stdout or "").strip().splitlines()
            stderr_lines = (proc.stderr or "").strip().splitlines()
        except Exception as e:
            code, stdout_lines, stderr_lines = -1, [], [f"{type(e).__name__}: {e}"]
        outcome = {
            "job": name,
            "command": " ".join(defn["cmd"]),
            "why": defn["why"],
            "closes": defn["closes"],
            "code": code,
            "seconds": round(time.perf_counter() - t0, 1),
            "last_stdout": stdout_lines[-1] if stdout_lines else "",
            "last_stderr": stderr_lines[-1] if stderr_lines else "",
            "status": (
                "ok"
                if code == 0
                else ("deferred (below threshold inside job)" if code == 3 else "failed")
            ),
        }
        outcomes.append(outcome)
        print(f"[{name}] {outcome['status']} in {outcome['seconds']} s | {outcome['last_stdout'][:120]}")

    v5 = update_v5(Path(a.runs_dir))
    (run_dir / "queue.json").write_text(
        json.dumps(
            {"outcomes": outcomes, "v5": v5, "free_gpu_at_start": free_vram_gib()},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# GPU Queue",
                "",
                f"- command: `python scripts/run_queue.py{f' --only {a.only}' if a.only else ''}`",
                f"- commit `{new_run.git_commit(ROOT)}` | free GPU at start: "
                f"{free_vram_gib()} GiB | python: `{PYTHON}`",
                "",
                "| job | status | seconds | closes | last line |",
                "| --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {e['job']} | **{e['status']}** | {e.get('seconds', '')} | {e.get('closes', '')} | "
                f"{str(e.get('last_stdout', ''))[:70]} |"
                for e in outcomes
            ]
            + [
                "",
                "Each job writes its own record under `runs/` (config.yaml, meta.json, metrics).",
                "",
                "## V5 (262,144 tokens at L = 16)",
                "",
                f"- {(v5 or {}).get('outcome', 'not measured in this queue')}",
                "",
                "## Reports to review after the queue",
                "",
                "- `runs/<date>-throughput-encode/REPORT.md` (M0-S1-T2 table)",
                "- `runs/<date>-checks/REPORT.md` (V4-V13)",
                "- `runs/<date>-embeddings/REPORT.md` (V10-V12)",
                "- `docs/fasi/M0-fondamenta.md`: update rows V4, V5, V10, V11, V12",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    deferred = any(str(e["status"]).startswith("deferred") for e in outcomes)
    failed = any(str(e["status"]).startswith("failed") for e in outcomes)
    if failed:
        return 1
    return 3 if deferred else 0


if __name__ == "__main__":
    raise SystemExit(main())
