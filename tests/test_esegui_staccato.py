"""Il wrapper dei job staccati scrive log, stato e DONE.json con il codice di uscita giusto."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

RADICE = Path(__file__).resolve().parents[1]


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "esegui_staccato", RADICE / "scripts" / "esegui_staccato.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_job_ok_scrive_log_e_done(tmp_path):
    assert (
        _wrapper().main(
            ["--nome", "t", "--dir", str(tmp_path), "--", "-c", "print('ciao dal job')"]
        )
        == 0
    )
    assert "ciao dal job" in (tmp_path / "t.log").read_text("utf-8")
    done = json.loads((tmp_path / "t.DONE.json").read_text("utf-8"))
    assert done["esito"] == "ok" and done["codice_uscita"] == 0
    assert json.loads((tmp_path / "t.stato.json").read_text("utf-8"))["pid_comando"] > 0


def test_job_fallito_lascia_done_con_codice_di_uscita(tmp_path):
    assert (
        _wrapper().main(
            ["--nome", "f", "--dir", str(tmp_path), "--", "-c", "import sys; sys.exit(3)"]
        )
        == 1
    )
    done = json.loads((tmp_path / "f.DONE.json").read_text("utf-8"))
    assert done["esito"] == "errore" and done["codice_uscita"] == 3
