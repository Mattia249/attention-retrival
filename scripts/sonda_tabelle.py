#!/usr/bin/env python
"""Sonda per pagina un PDF che manda in crash o blocca MuPDF in ``find_tables``.

``extract_corpus.py`` riparte dalla pagina 0 a ogni crash: con molte pagine cattive costa
``pagine cattive`` x ``documento intero``. Questa sonda fa lo stesso lavoro una volta sola e
riprende da *pagina + 1* dopo ogni crash o blocco::

    python scripts/sonda_tabelle.py --doc-id 8d8a860a17d9dfcd

Scrive ``data/jobs/sonda-<doc_id>.json`` (pagine in crash, pagine lente, secondi per pagina, e se
ogni pagina cattiva lo e` ancora da sola in un processo nuovo) e ``sonda-<doc_id>.pagine.jsonl``
(una riga per pagina finita). Le pagine sono numerate da 0, come ``page.number``.

Una pagina e` *bloccata* se il figlio non ne finisce una entro ``--limite-pagina`` secondi.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CRASH_NATIVI = {0xC0000005, -1073741819, -11, 139}


def _figlio(pdf: str, da: int, a: int, saltate: list[int], sentinella: str, log: str) -> int:
    """Processo figlio: ``predict`` delle pagine [da, a); una riga di log per pagina finita."""
    import pymupdf

    from ar.ingest.extract import PyMuPdfLayout

    doc = pymupdf.open(pdf)
    layout = PyMuPdfLayout(pagine_senza_tabelle=saltate, sentinella=sentinella)
    with open(log, "a", encoding="utf-8") as f:
        for i in range(da, min(a, doc.page_count)):
            t0 = time.perf_counter()
            Path(sentinella).write_text(str(i), encoding="utf-8")
            blocchi = layout.predict(doc[i])
            f.write(
                json.dumps(
                    {"pagina": i, "s": round(time.perf_counter() - t0, 3), "blocchi": len(blocchi)}
                )
                + "\n"
            )
            f.flush()
    return 0


def _giro(pdf: str, da: int, a: int, saltate: list[int], tmp: Path, limite: float) -> dict:
    """Un figlio da ``da`` fino a ``a`` (o alla fine): esito 'fine' | 'crash' | 'bloccata' | 'errore'."""
    sentinella, log = tmp / "pagina.txt", tmp / "pagine.jsonl"
    sentinella.unlink(missing_ok=True)
    log.write_text("", encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--figlio",
        pdf,
        str(da),
        str(a),
        ",".join(map(str, saltate)),
        str(sentinella),
        str(log),
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ultimo, esito = time.monotonic(), None
    visti = 0
    while esito is None:
        time.sleep(1)
        n = len(log.read_text("utf-8").splitlines())
        if n != visti:
            visti, ultimo = n, time.monotonic()
        if p.poll() is not None:
            esito = (
                "fine"
                if p.returncode == 0
                else ("crash" if p.returncode in CRASH_NATIVI else "errore")
            )
        elif time.monotonic() - ultimo > limite:
            p.kill()
            p.wait()
            esito = "bloccata"
    righe = [json.loads(x) for x in log.read_text("utf-8").splitlines() if x.strip()]
    try:
        pagina = int(sentinella.read_text("utf-8").strip())
    except (OSError, ValueError):
        pagina = None
    return {"esito": esito, "righe": righe, "pagina": pagina, "uscita": p.returncode}


def sonda(pdf: str, n_pagine: int, limite: float, saltate_iniziali: list[int] = ()) -> dict:
    import tempfile

    cattive: dict[int, str] = {}
    righe: list[dict] = []
    t0 = time.monotonic()
    da = 0
    with tempfile.TemporaryDirectory(prefix="ar-sonda-") as tmp:
        tmp = Path(tmp)
        while da < n_pagine:
            r = _giro(pdf, da, n_pagine, sorted(set(saltate_iniziali) | set(cattive)), tmp, limite)
            righe += r["righe"]
            if r["esito"] == "fine":
                break
            ultima_ok = r["righe"][-1]["pagina"] if r["righe"] else da - 1
            if r["esito"] == "errore" or r["pagina"] is None or r["pagina"] <= ultima_ok:
                cattive[ultima_ok + 1] = f"{r['esito']} (uscita {r['uscita']})"
            else:
                cattive[r["pagina"]] = r["esito"]
            da = max(cattive) + 1
            print(f"{time.monotonic() - t0:7.0f}s  cattive: {sorted(cattive)}", flush=True)
    return {"cattive": cattive, "righe": righe, "secondi": round(time.monotonic() - t0, 1)}


def riproduce(pdf: str, pagina: int, limite: float) -> dict:
    """La pagina cattiva lo e` anche da sola? E sicuramente non lo e` con le tabelle saltate."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ar-sonda-") as tmp:
        tmp = Path(tmp)
        da_sola = _giro(pdf, pagina, pagina + 1, [], tmp, limite)["esito"]
        saltata = _giro(pdf, pagina, pagina + 1, [pagina], tmp, limite)["esito"]
    return {"da_sola": da_sola, "con_tabelle_saltate": saltata}


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--figlio":
        _, _, pdf, da, a, saltate, sentinella, log = sys.argv[:8]
        return _figlio(
            pdf, int(da), int(a), [int(x) for x in saltate.split(",") if x], sentinella, log
        )
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--doc-id", required=True)
    p.add_argument("--csv", default=str(ROOT / "data" / "splits" / "documents.csv"))
    p.add_argument(
        "--limite-pagina", type=float, default=180.0, help="secondi senza finire una pagina"
    )
    p.add_argument("--out", default=str(ROOT / "data" / "jobs"))
    a = p.parse_args(argv)
    import csv

    import pymupdf

    with open(a.csv, encoding="utf-8", newline="") as f_csv:
        riga = next(r for r in csv.DictReader(f_csv) if r["doc_id"] == a.doc_id)
    pdf = str(ROOT / riga["path"])
    n = pymupdf.open(pdf).page_count
    print(f"{a.doc_id} {riga['emittente']} {n} pagine", flush=True)
    esito = sonda(pdf, n, a.limite_pagina)
    cattive = esito["cattive"]
    esito["riprodotte"] = {pg: riproduce(pdf, pg, a.limite_pagina) for pg in sorted(cattive)}
    tempi = sorted(esito["righe"], key=lambda r: -r["s"])
    s = [r["s"] for r in esito["righe"]]
    out = Path(a.out)
    (out / f"sonda-{a.doc_id}.pagine.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in esito["righe"]), encoding="utf-8"
    )
    riepilogo = {
        "doc_id": a.doc_id,
        "pagine": n,
        "limite_pagina_s": a.limite_pagina,
        "pagine_cattive": {str(k): v for k, v in sorted(cattive.items())},
        "riprodotte": {str(k): v for k, v in esito["riprodotte"].items()},
        "pagine_finite": len(s),
        "secondi_totali": esito["secondi"],
        "secondi_pagina": {
            "mediana": sorted(s)[len(s) // 2] if s else None,
            "max": max(s) if s else None,
            "somma": round(sum(s), 1),
        },
        "piu_lente": tempi[:15],
    }
    (out / f"sonda-{a.doc_id}.json").write_text(
        json.dumps(riepilogo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(riepilogo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
