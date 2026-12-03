#!/usr/bin/env python
"""Strata detached runner: benchmark, dev_synth, and spot-check judge (M0-S3-T2).

Runs unattended without consuming interactive session tokens:

1. Preflight checks: data ready (splits, extracted text), WSL shut down (``wsl --shutdown``),
   GPU free, port 8080 free. Aborts cleanly if any check fails (``outcome: aborted``);
2. Keeps PC awake (``SetThreadExecutionState``) and starts the Strata server (matching
   ``run-swift-iq3_s.bat``, without ``--open`` or ``pause`` which would block a hidden window);
3. Polls ``/health`` for ``loaded`` up to ``--startup-wait-min``;
4. Benchmark: decode speed (tok/s) and prefill at ~4K/16K/32K tokens;
5. ``dev_synth``: generate questions over ``dev`` documents up to ``--target`` or ``--budget-hours``;
6. Spot-check judge on a sample (does the question find its quote? is it standalone?);
7. Stops the server it started, verifies the GPU clears, and writes ``<run>.DONE.json``.

Does not run bulk training generation (50-200K questions): that waits for the manual/LLM
review on ~50 dev questions (>= 70% good) and Gate G1. Status lives in
``data/synth/<run>.stato.json``, log in ``<run>.log``.

Usage (typically invoked via ``scripts/launch_strata_dataset.ps1``)::

    python scripts/strata_dataset.py --checks-only       # no server, preflight checks only
    python scripts/strata_dataset.py --run dev-2026-11-24
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import logging
import os
import random
import subprocess
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cr import gpu_guard  # noqa: E402
from cr.data import synth  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTS_CSV = ROOT / "data" / "splits" / "documents.csv"
EXTRACTED_DIR = ROOT / "data" / "extracted"
OUT_DIR = ROOT / "data" / "synth"
STRATA_DIR = Path(r"C:\Users\Matti\Desktop\Strata")
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
log = logging.getLogger("strata_dataset")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class StatusTracker:
    """Externally readable status file updated atomically at each phase."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"started": now_iso(), "phase": "starting", "outcome": "running"}

    def set(self, **kw) -> None:
        self.data.update(kw, updated=now_iso())
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", "utf-8")
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------


def load_documents(split: str, limit: int | None = None) -> tuple[list[synth.SynthDoc], list[str]]:
    manifest = {}
    for r in MANIFEST.read_text("utf-8").splitlines():
        if r.strip():
            d = json.loads(r)
            manifest.setdefault(d["doc_id"], d)
    rows = [
        r
        for r in csv.DictReader(DOCUMENTS_CSV.open(encoding="utf-8", newline=""))
        if r["split"] == split and r["ruolo"] == "principale"
    ]
    docs, missing = [], []
    for r in rows:
        doc_dir = EXTRACTED_DIR / r["doc_id"]
        f = doc_dir / "text.txt"
        if not f.is_file():
            missing.append(r["doc_id"])
            continue
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.SynthDoc(
                doc_id=r["doc_id"],
                text=f.read_text("utf-8"),
                # Preserve Italian keys inside meta for cr.data.synth prompt/filter compatibility
                meta={
                    "emittente": m.get("emittente") or m.get("issuer"),
                    "titolo": m.get("titolo") or m.get("title"),
                    "anno": m.get("anno") if "anno" in m else m.get("year"),
                    "tipo": m.get("tipo") or m.get("type"),
                },
                lang=r["lingua"],
                table_rows=synth.table_rows(doc_dir),
                headers=synth.table_headers(doc_dir),
                split=split,
                directory=doc_dir,
            )
        )
    if limit:
        docs = docs[:limit]
    return docs, missing


# ----------------------------------------------------------------------------------
# System / process helpers
# ----------------------------------------------------------------------------------


def in_job_object() -> bool | None:
    """``True`` if this process belongs to a Windows job object.

    A job with ``KILL_ON_JOB_CLOSE`` kills child processes when the launcher exits.
    ``uv``'s venv ``python.exe`` wraps the base interpreter in such a job, which is why
    ``launch_strata_dataset.ps1`` launches the base interpreter directly.
    """
    if not sys.platform.startswith("win"):
        return None
    try:
        from ctypes import wintypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        k.IsProcessInJob.restype = wintypes.BOOL
        inside = wintypes.BOOL(0)
        ok = k.IsProcessInJob(k.GetCurrentProcess(), None, ctypes.byref(inside))
        return bool(inside.value) if ok else None
    except (OSError, AttributeError):
        return None


def shutdown_wsl() -> None:
    try:
        subprocess.run(["wsl", "--shutdown"], capture_output=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("wsl --shutdown: %s", e)
    time.sleep(5)


def keep_awake(active: bool) -> None:
    """Prevent Windows sleep while this main thread remains alive."""
    if not sys.platform.startswith("win"):
        return
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    fn(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if active else ES_CONTINUOUS)


def start_server(
    strata: Path, config: Path, port: int, log_path: Path, command: list[str] | None = None
) -> subprocess.Popen:
    """Launch Strata server (like ``run-swift-iq3_s.bat`` without ``--open``); ``command`` is for tests."""
    py = strata / ".venv" / "Scripts" / "python.exe"
    cmd = command or [
        str(py),
        str(strata / "serve" / "server.py"),
        "--engine",
        "strata",
        "--config",
        str(config),
        "--port",
        str(port),
    ]
    env = {**os.environ, "PYTHONUTF8": "1"}
    out = log_path.open("ab")
    flags = (
        (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
        if sys.platform.startswith("win")
        else 0
    )
    log.info("starting server: %s", " ".join(cmd))
    return subprocess.Popen(
        cmd, cwd=str(strata), env=env, stdout=out, stderr=subprocess.STDOUT, creationflags=flags
    )


def wait_until_ready(cli: synth.ClientStrata, proc: subprocess.Popen, minutes: float) -> bool:
    """Wait for ``/health`` with the model loaded.

    If the server is listening but ``loaded`` stays false for 3 minutes (lazy-load on first
    request), proceed anyway so the first ``chat`` call triggers loading within its timeout.
    """
    deadline = time.time() + minutes * 60
    listening_since = None
    while time.time() < deadline:
        if proc.poll() is not None:
            log.error("server exited with code %s during startup", proc.returncode)
            return False
        try:
            h = cli._call("/health", timeout=10)  # noqa: SLF001
            if h.get("status") == "ok":
                listening_since = listening_since or time.time()
                if h.get("loaded", True) or time.time() - listening_since > 180:
                    return True
        except Exception:  # noqa: BLE001  (connection errors are expected until server binds)
            pass
        time.sleep(10)
    return False


def stop_server(proc: subprocess.Popen | None) -> dict:
    """Terminate the started server and any child engines; wait for GPU memory to clear."""
    info: dict = {}
    if proc is not None and proc.poll() is None:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False
        )
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            info["warning"] = "server did not exit within 60s"
    # Clean up orphan engines: startup checks ensured none were running beforehand
    for name in ("strata.exe", "strata-vision.exe"):
        subprocess.run(["taskkill", "/IM", name, "/F"], capture_output=True, check=False)
    for _ in range(30):
        if (
            not gpu_guard.is_port_open()
            and (gpu_guard.gpu_memory_used_mib() or 0) < gpu_guard.FREE_MIB_THRESHOLD
        ):
            break
        time.sleep(2)
    info["gpu_used_mib_after"] = gpu_guard.gpu_memory_used_mib()
    info["port_open_after"] = gpu_guard.is_port_open()
    return info


# ----------------------------------------------------------------------------------
# Benchmark and spot-check judge
# ----------------------------------------------------------------------------------


def sample_passage(docs: list[synth.SynthDoc], tokens: int, offset: int) -> str:
    """Real text of roughly ``tokens`` tokens drawn from rotating documents (avoids KV prefix hits)."""
    n = int(tokens * synth.CHARS_PER_TOKEN)
    parts, total = [], 0
    for d in docs[offset:] + docs[:offset]:
        parts.append(d.text[: n - total])
        total += len(parts[-1])
        if total >= n:
            break
    return "\n\n".join(parts)


def run_benchmark(
    cli: synth.ClientStrata,
    docs: list[synth.SynthDoc],
    status: StatusTracker,
    sizes: tuple[int, ...] = (4096, 16384, 32768),
) -> dict:
    res: dict = {"prefill": {}}
    cli.chat([{"role": "user", "content": "Reply only: ok"}], max_tokens=4, temperature=0.0)
    r = cli.chat(
        [
            {
                "role": "user",
                "content": "Write a continuous text of about 400 words about industrial plant maintenance.",
            }
        ],
        max_tokens=500,
        temperature=0.7,
    )
    res["decode"] = {
        "output_tokens": r["output_tokens"],
        "seconds": r["seconds"],
        "tokens_per_s": round((r["output_tokens"] or 0) / max(r["seconds"], 1e-6), 1),
        "timings": r["timings"],
    }
    status.set(benchmark=res)
    for i, n in enumerate(sizes):
        nonce = uuid.uuid4().hex
        text = f"[{nonce}]\n" + sample_passage(docs, n, offset=(i * 7) % max(len(docs), 1))
        try:
            r = cli.chat(
                [{"role": "user", "content": text + "\n\nReply only with the word OK."}],
                max_tokens=2,
                temperature=0.0,
            )
            res["prefill"][str(n)] = {
                "prompt_tokens": r["prompt_tokens"],
                "seconds": r["seconds"],
                "tokens_per_s": round((r["prompt_tokens"] or 0) / max(r["seconds"], 1e-6), 1),
                "timings": r["timings"],
            }
        except Exception as e:  # noqa: BLE001
            res["prefill"][str(n)] = {"error": f"{type(e).__name__}: {e}"}
            log.warning("prefill %d: %s", n, e)
            break
        status.set(benchmark=res)
    return res


def sample_for_judge(accepted: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Sample ``n`` questions balanced round-robin across documents."""
    by_doc: dict[str, list[dict]] = {}
    for r in accepted:
        by_doc.setdefault(r["doc_id"], []).append(r)
    rng = random.Random(seed)
    queues = [rng.sample(v, len(v)) for v in by_doc.values()]
    rng.shuffle(queues)
    out: list[dict] = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return out


def run_judge(
    cli: synth.ClientStrata,
    docs: list[synth.SynthDoc],
    accepted: list[dict],
    n: int,
    deadline: float,
    out_path: Path,
    status: StatusTracker,
) -> dict:
    by_id = {d.doc_id: d for d in docs}
    rows = []
    for rec in sample_for_judge(accepted, n):
        if time.time() > deadline:
            break
        try:
            g = synth.judge(cli, by_id[rec["doc_id"]], rec)
        except Exception as e:  # noqa: BLE001
            log.warning("judge %s: %s", rec["qid"], e)
            continue
        rows.append(g)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
        status.set(judge_partial=len(rows))
    k = len(rows)
    good = sum(1 for g in rows if g["found"] and g["standalone"])
    return {
        "sample": k,
        "found": sum(1 for g in rows if g["found"]),
        "standalone": sum(1 for g in rows if g["standalone"]),
        "good": good,
        "good_share": round(good / k, 3) if k else None,
    }


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", default=f"dev-{datetime.now().strftime('%Y-%m-%d')}")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--windows-per-doc", type=int, default=16)
    ap.add_argument(
        "--budget-hours",
        type=float,
        default=6.0,
        help="Total time budget for benchmark + synthesis + judge",
    )
    ap.add_argument(
        "--judge", type=int, default=60, help="Questions to spot-check after synthesis"
    )
    ap.add_argument("--window-tokens", type=int, default=3000)
    ap.add_argument("--questions-per-window", type=int, default=3)
    ap.add_argument(
        "--prompt-version",
        choices=synth.PROMPT_VERSIONS,
        default=synth.PROMPT_VERSION,
        help="p2 (default) or p3 (section context, table headers, literal filters); "
        "use a fresh --run name with p3",
    )
    ap.add_argument("--startup-wait-min", type=float, default=60.0)
    ap.add_argument("--strata-dir", default=str(STRATA_DIR))
    ap.add_argument("--config", default="strata-swift-iq3_s.json")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--min-docs", type=int, default=10)
    ap.add_argument(
        "--server-cmd-json", default="", help="Tests only: JSON command list replacing Strata"
    )
    ap.add_argument("--checks-only", action="store_true", help="Verify prerequisites only and exit")
    a = ap.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Keep .stato.json and .DONE.json filenames aligned with launch_strata_dataset.ps1 and cr.gpu_guard
    status = StatusTracker(OUT_DIR / f"{a.run}.stato.json")
    logging.basicConfig(
        filename=OUT_DIR / f"{a.run}.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    proc: subprocess.Popen | None = None
    t_start = time.time()
    outcome, error = "error", None
    try:
        status.set(phase="checks", run=a.run, args=vars(a), in_job_object=in_job_object())
        if not DOCUMENTS_CSV.is_file():
            raise RuntimeError(f"missing {DOCUMENTS_CSV}: run scripts/prepare_dataset.py")
        docs, missing = load_documents(a.split, a.max_docs or None)
        status.set(documents=len(docs), missing_extracted_text=len(missing))
        if len(docs) < a.min_docs:
            raise RuntimeError(
                f"only {len(docs)} {a.split} documents with extracted text ({len(missing)} missing)"
            )
        log.info("%s documents: %d (missing text: %d)", a.split, len(docs), len(missing))

        if not a.checks_only:
            shutdown_wsl()
        blockers = gpu_guard.strata_blockers()
        if a.checks_only:
            status.set(
                phase="checks done",
                outcome="ok" if not blockers else "checks failed",
                gpu_blockers=blockers,
            )
            log.info("checks only: GPU blockers = %s", blockers)
            return 0
        if blockers:
            outcome = "aborted"
            raise RuntimeError("; ".join(blockers))

        keep_awake(True)
        status.set(phase="starting server")
        cli = synth.ClientStrata(f"http://127.0.0.1:{a.port}")
        proc = start_server(
            Path(a.strata_dir),
            Path(a.strata_dir) / a.config,
            a.port,
            OUT_DIR / f"{a.run}.server.log",
            json.loads(a.server_cmd_json) if a.server_cmd_json else None,
        )
        status.set(server_pid=proc.pid)
        t0 = time.time()
        if not wait_until_ready(cli, proc, a.startup_wait_min):
            raise RuntimeError("server did not become ready (see server log)")
        status.set(phase="benchmark", startup_seconds=round(time.time() - t0))
        deadline = t_start + a.budget_hours * 3600
        bench = run_benchmark(cli, docs, status)

        status.set(phase="dev_synth")
        synth_deadline = deadline - 0.2 * a.budget_hours * 3600  # reserve 20% for spot-check judge
        synth_res = synth.generate(
            docs,
            cli,
            OUT_DIR,
            a.run,
            target=a.target,
            questions_per_window=a.questions_per_window,
            prompt_version=a.prompt_version,
            window_tokens=a.window_tokens,
            windows_per_doc=a.windows_per_doc,
            deadline=synth_deadline,
            progress=lambda x: status.set(accepted=x["accepted"], windows_attempted=x["windows"]),
        )
        status.set(synthesis=synth_res, phase="judge")
        accepted = synth._read_jsonl(OUT_DIR / f"{a.run}.jsonl")  # noqa: SLF001
        if synth_res.get("aborted") and len(accepted) < 10:
            raise RuntimeError(f"generation aborted: {synth_res['aborted']}")
        judge_res = run_judge(
            cli, docs, accepted, a.judge, deadline, OUT_DIR / f"{a.run}.giudizio.jsonl", status
        )
        attempts = synth._read_jsonl(OUT_DIR / f"{a.run}.tentativi.jsonl")  # noqa: SLF001
        n_t = len(attempts) or 1
        summary = {
            "run": a.run,
            "split": a.split,
            "documents": len(docs),
            "accepted_questions": len(accepted),
            "windows_attempted": len(attempts),
            "questions_per_call": round(len(accepted) / n_t, 2),
            "seconds_per_call": round(
                sum(t.get("seconds", t.get("secondi", 0)) for t in attempts) / n_t, 1
            ),
            "types": {
                t: sum(1 for r in accepted if r["type"] == t)
                for t in {r["type"] for r in accepted}
            },
            "rejected": synth_res.get("rejected"),
            "invalid_json": synth_res.get("invalid_json"),
            "benchmark": bench,
            "judge": judge_res,
            "criterion_70": ("passed" if (judge_res["good_share"] or 0) >= 0.7 else "FAILED")
            if judge_res["sample"] >= 30
            else "sample too small",
            "duration_hours": round((time.time() - t_start) / 3600, 2),
        }
        status.set(summary=summary)
        (OUT_DIR / f"{a.run}.riepilogo.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), "utf-8"
        )
        outcome = "ok"
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        log.error("%s\n%s", error, traceback.format_exc())
        if outcome != "aborted":
            outcome = "error"
    finally:
        if not a.checks_only:
            try:
                status.set(phase="stopping server")
                # Only stop if we spawned it: an abort for occupied port must not touch the user's server
                shutdown_info = (
                    stop_server(proc) if proc is not None else {"server_started": False}
                )
            except Exception as e:  # noqa: BLE001
                shutdown_info = {"shutdown_error": str(e)}
            keep_awake(False)
            (OUT_DIR / f"{a.run}.DONE.json").write_text(
                json.dumps(
                    {
                        "outcome": outcome,
                        "error": error,
                        "finished": now_iso(),
                        "shutdown": shutdown_info,
                        "duration_hours": round((time.time() - t_start) / 3600, 2),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                "utf-8",
            )
            status.set(phase="finished", outcome=outcome, error=error, shutdown=shutdown_info)
    return 0 if outcome == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
