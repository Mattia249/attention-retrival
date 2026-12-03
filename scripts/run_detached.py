#!/usr/bin/env python
"""Run a repository script detached from the session: log, status, DONE.json, keep PC awake.

Typically launched from ``scripts/launch_detached.ps1`` (base interpreter, hidden window)::

    python scripts/run_detached.py --name extract-2026-11-24 -- scripts/extract_corpus.py --workers 10

Writes under ``data/jobs/``: ``<name>.log`` (stdout+stderr), ``<name>.status.json``
(start time, PIDs), and ``<name>.DONE.json`` (exit code, duration). No polling.
Command runs via ``sys.executable`` + remaining args.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _write_json(p: Path, data: dict) -> None:
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--dir", default=str(ROOT / "data" / "jobs"))
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- script.py args...")
    a = p.parse_args(argv)
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not cmd:
        p.error("missing command after --")

    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    f_log, f_status, f_done = (out / f"{a.name}{s}" for s in (".log", ".status.json", ".DONE.json"))
    f_done.unlink(missing_ok=True)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    t0 = time.time()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    outcome, code, error = "error", None, None
    try:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        with f_log.open("a", encoding="utf-8") as log:
            log.write(f"--- {started} start: {sys.executable} {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(
                [sys.executable, *cmd], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            _write_json(
                f_status,
                {
                    "name": a.name,
                    "start": started,
                    "command_pid": proc.pid,
                    "wrapper_pid": os.getpid(),
                    "command": cmd,
                },
            )
            code = proc.wait()
        outcome = "ok" if code == 0 else "error"
    except BaseException as e:  # noqa: BLE001 - ensure DONE.json is always written
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        _write_json(
            f_done,
            {
                "outcome": outcome,
                "exit_code": code,
                "error": error,
                "start": started,
                "end": datetime.now(UTC).isoformat(timespec="seconds"),
                "duration_hours": round((time.time() - t0) / 3600, 2),
            },
        )
    return 0 if outcome == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
