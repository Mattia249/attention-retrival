#!/usr/bin/env python
"""Importa i contratti PDF di CUAD (Zenodo 4595826, CC BY 4.0) nel corpus.

Scarica ``CUAD_v1.zip`` (~106 MB), estrae i PDF, li valuta con ``fetch_corpus.valuta_pdf``
(le scansioni si scartano) e li registra in ``data/raw/corpus/manifest.cuad.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_corpus as fc  # noqa: E402

URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
TIPO = "contratto"


def main() -> int:
    fc.OUT.mkdir(parents=True, exist_ok=True)
    zip_path = fc.OUT / "_tmp" / "CUAD_v1.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.is_file():
        with requests.get(URL, headers={"User-Agent": fc.UA}, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for blocco in r.iter_content(1 << 20):
                    f.write(blocco)
    cartella = fc.OUT / TIPO
    cartella.mkdir(parents=True, exist_ok=True)
    manifest = fc.OUT / "manifest.cuad.jsonl"
    visti = {r["doc_id"] for r in fc.leggi_jsonl(manifest)}
    ok = no = 0
    righe = []
    with zipfile.ZipFile(zip_path) as z:
        nomi = [n for n in z.namelist() if n.lower().endswith(".pdf")]
        print(f"{len(nomi)} PDF nello zip")
        for nome in sorted(nomi):
            dati = z.read(nome)
            doc_id = hashlib.sha256(dati).hexdigest()[:16]
            if doc_id in visti:
                continue
            dest = cartella / f"{doc_id}.pdf"
            dest.write_bytes(dati)
            try:
                m = fc.valuta_pdf(dest)
            except ValueError as e:
                dest.unlink(missing_ok=True)
                no += 1
                print(f"  -- {Path(nome).name[:60]}: {e}")
                continue
            ok += 1
            emittente = re.split(r"_\d{4}-|_\d{8}", Path(nome).stem)[0].replace("_", " ")[:60]
            righe.append(
                {
                    "url": f"{URL}#{Path(nome).name}",
                    "tipo": TIPO,
                    "lingua": "en",
                    "emittente": emittente,
                    "anno": None,
                    "titolo": Path(nome).stem,
                    "fonte": "CUAD v1 (Atticus Project, CC BY 4.0)",
                    "esito": "ok",
                    "doc_id": doc_id,
                    "path": str(dest.relative_to(fc.ROOT)).replace("\\", "/"),
                    "pdf_bytes": len(dati),
                    "scaricato": datetime.now(UTC).isoformat(timespec="seconds"),
                    **m,
                }
            )
    with open(manifest, "a", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"CUAD: importati {ok}, scartati {no}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
