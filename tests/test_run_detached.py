"""The detached job wrapper writes log, status, and DONE.json with the right exit code."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "run_detached", ROOT / "scripts" / "run_detached.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ok_job_writes_log_and_done(tmp_path):
    assert (
        _wrapper().main(
            ["--name", "t", "--dir", str(tmp_path), "--", "-c", "print('hello from job')"]
        )
        == 0
    )
    assert "hello from job" in (tmp_path / "t.log").read_text("utf-8")
    done = json.loads((tmp_path / "t.DONE.json").read_text("utf-8"))
    assert done["outcome"] == "ok" and done["exit_code"] == 0
    assert json.loads((tmp_path / "t.status.json").read_text("utf-8"))["command_pid"] > 0


def test_failed_job_leaves_done_with_exit_code(tmp_path):
    assert (
        _wrapper().main(
            ["--name", "f", "--dir", str(tmp_path), "--", "-c", "import sys; sys.exit(3)"]
        )
        == 1
    )
    done = json.loads((tmp_path / "f.DONE.json").read_text("utf-8"))
    assert done["outcome"] == "error" and done["exit_code"] == 3
