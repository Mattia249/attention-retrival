#!/usr/bin/env python
"""Import CUAD contract PDFs (Zenodo 4595826, CC BY 4.0) into the corpus.

Downloads ``CUAD_v1.zip`` (~106 MB), extracts PDFs, validates them via ``fetch_corpus.inspect_pdf``
(scans are rejected), and appends entries to ``data/raw/corpus/manifest.cuad.jsonl``.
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
DOC_TYPE = "contratto"


def main() -> int:
    fc.OUT.mkdir(parents=True, exist_ok=True)
    zip_path = fc.OUT / "_tmp" / "CUAD_v1.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.is_file():
        with requests.get(URL, headers={"User-Agent": fc.UA}, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    folder = fc.OUT / DOC_TYPE
    folder.mkdir(parents=True, exist_ok=True)
    manifest = fc.OUT / "manifest.cuad.jsonl"
    seen = {r["doc_id"] for r in fc.read_jsonl(manifest)}
    ok = no = 0
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".pdf")]
        print(f"{len(names)} PDFs in archive")
        for name in sorted(names):
            data = z.read(name)
            doc_id = hashlib.sha256(data).hexdigest()[:16]
            if doc_id in seen:
                continue
            dest = folder / f"{doc_id}.pdf"
            dest.write_bytes(data)
            try:
                m = fc.inspect_pdf(dest)
            except ValueError as e:
                dest.unlink(missing_ok=True)
                no += 1
                print(f"  -- {Path(name).name[:60]}: {e}")
                continue
            ok += 1
            issuer = re.split(r"_\d{4}-|_\d{8}", Path(name).stem)[0].replace("_", " ")[:60]
            rows.append(
                {
                    "url": f"{URL}#{Path(name).name}",
                    "tipo": DOC_TYPE,
                    "lingua": "en",
                    "emittente": issuer,
                    "anno": None,
                    "titolo": Path(name).stem,
                    "fonte": "CUAD v1 (Atticus Project, CC BY 4.0)",
                    "esito": "ok",
                    "doc_id": doc_id,
                    "path": str(dest.relative_to(fc.ROOT)).replace("\\", "/"),
                    "pdf_bytes": len(data),
                    "scaricato": datetime.now(UTC).isoformat(timespec="seconds"),
                    **m,
                }
            )
    with open(manifest, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"CUAD: imported {ok}, rejected {no}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
