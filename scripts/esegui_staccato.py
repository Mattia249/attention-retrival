#!/usr/bin/env python
"""Esegue uno script del repo in modo staccato dalla sessione: log, stato, DONE.json, PC sveglio.

Si lancia di solito da ``scripts/avvia_staccato.ps1`` (interprete base, finestra nascosta)::

    python scripts/esegui_staccato.py --nome estrazione-2026-11-24 -- scripts/extract_corpus.py --workers 10

Scrive in ``data/jobs/``: ``<nome>.log`` (stdout+stderr del comando), ``<nome>.stato.json``
(avvio, pid del comando) e, alla fine, ``<nome>.DONE.json`` (codice di uscita, durata).
Non fa altro: nessun polling, nessun consumo di token. Il comando e` ``sys.executable`` + argomenti.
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


def _scrivi(p: Path, dati: dict) -> None:
    p.write_text(json.dumps(dati, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--nome", required=True)
    p.add_argument("--dir", default=str(ROOT / "data" / "jobs"))
    p.add_argument("comando", nargs=argparse.REMAINDER, help="-- script.py argomenti...")
    a = p.parse_args(argv)
    cmd = a.comando[1:] if a.comando and a.comando[0] == "--" else a.comando
    if not cmd:
        p.error("manca il comando dopo --")

    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    f_log, f_stato, f_done = (out / f"{a.nome}{s}" for s in (".log", ".stato.json", ".DONE.json"))
    f_done.unlink(missing_ok=True)
    # il PC non va in sospensione finche' il job e' vivo (vale per questo thread)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    t0 = time.time()
    inizio = datetime.now(UTC).isoformat(timespec="seconds")
    esito, codice, errore = "errore", None, None
    try:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        with f_log.open("a", encoding="utf-8") as log:
            log.write(f"--- {inizio} avvio: {sys.executable} {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(
                [sys.executable, *cmd], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            _scrivi(
                f_stato,
                {
                    "nome": a.nome,
                    "inizio": inizio,
                    "pid_comando": proc.pid,
                    "pid_wrapper": os.getpid(),
                    "comando": cmd,
                },
            )
            codice = proc.wait()
        esito = "ok" if codice == 0 else "errore"
    except BaseException as e:  # noqa: BLE001 - il DONE.json va scritto comunque
        errore = f"{type(e).__name__}: {e}"
        raise
    finally:
        _scrivi(
            f_done,
            {
                "esito": esito,
                "codice_uscita": codice,
                "errore": errore,
                "inizio": inizio,
                "fine": datetime.now(UTC).isoformat(timespec="seconds"),
                "durata_ore": round((time.time() - t0) / 3600, 2),
            },
        )
    return 0 if esito == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
