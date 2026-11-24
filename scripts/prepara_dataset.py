#!/usr/bin/env python
"""Quasi-duplicati, gruppi e split del corpus scaricato (M0-S2-T3).

Legge ``data/raw/corpus/manifest.jsonl``, campiona il testo di ogni PDF (PyMuPDF, poche
pagine, solo CPU), cerca i quasi-duplicati con MinHash, unisce i documenti in gruppi
(emittente + quasi-duplicato) e scrive ``data/splits/documents.csv`` con lo split a gruppi.

Decisioni di default, tutte reversibili con un'opzione e registrate in
``data/splits/dataset.json``:

- i contratti CUAD sono un controllo facile: restano in ``train`` come distrattori, mai in dev/test né nella sintesi;
- i documenti in lingua diversa da it/en sono fuori ambito;
- i documenti più lunghi di ``--segmento-token`` si dividono in segmenti con lo stesso doc_id
  (valore di partenza 120.000: il massimo forward misurato in V5 senza kernel è 131.072 a L = 16);
- i quasi-duplicati (Jaccard stimato >= ``--soglia``) condividono il gruppo; quelli quasi
  identici (>= ``--soglia-scarto``) sono copie: si tiene un solo esemplare, le altre hanno ruolo ``duplicato``.

Uso::

    python scripts/prepara_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ar.data import dedup, splits  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
OUT = ROOT / "data" / "splits"


def campione(percorso: str, n_pagine: int = 8, max_char: int = 60_000) -> str:
    """Testo di ``n_pagine`` pagine equidistanti (prima, ultima e quelle in mezzo)."""
    import pymupdf

    try:
        doc = pymupdf.open(percorso)
        n = doc.page_count
        idx = sorted({round(i * (n - 1) / max(n_pagine - 1, 1)) for i in range(min(n_pagine, n))})
        testo = " ".join(doc[i].get_text() for i in idx)
        doc.close()
        return testo[:max_char]
    except Exception:  # noqa: BLE001  (un PDF illeggibile non deve fermare il lotto)
        return ""


def _firma_di(percorso: str):
    return dedup.firma(campione(percorso))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--out", default=str(OUT))
    p.add_argument(
        "--soglia",
        type=float,
        default=0.6,
        help="Jaccard minimo per unire due documenti in un gruppo",
    )
    p.add_argument(
        "--soglia-scarto", type=float, default=0.9, help="Jaccard da cui un documento è una copia"
    )
    p.add_argument("--segmento-token", type=int, default=120_000)
    p.add_argument(
        "--fissa",
        action="append",
        default=None,
        metavar="EMITTENTE=SPLIT",
        help="emittente intera in dev o test (default: cerved=dev, bbva=dev: gli esempi di difficoltà dell'utente)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)

    docs = [json.loads(r) for r in Path(a.manifest).read_text("utf-8").splitlines() if r.strip()]
    # un solo documento per doc_id (i byte uguali hanno lo stesso SHA-256)
    visti: dict[str, dict] = {}
    for d in docs:
        visti.setdefault(d["doc_id"], d)
    docs = sorted(visti.values(), key=lambda d: d["doc_id"])

    percorsi = [str(ROOT / d["path"]) for d in docs]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        firme = list(ex.map(_firma_di, percorsi, chunksize=8))
    senza_firma = [d["doc_id"] for d, f in zip(docs, firme, strict=True) if f is None]

    coppie = dedup.coppie_simili(firme, a.soglia)
    copie = [(i, j, s) for i, j, s in coppie if s >= a.soglia_scarto]
    gruppi = splits.costruisci_gruppi(docs, coppie)
    fissati = dict(x.split("=", 1) for x in (a.fissa or ["cerved=dev", "bbva=dev"]))
    duplicati = frozenset(docs[j]["doc_id"] for _, j, _ in copie)
    riepilogo = splits.write_splits(
        docs,
        Path(a.out) / "documents.csv",
        seed=a.seed,
        gruppi=gruppi,
        duplicati=duplicati,
        fissati=fissati,
    )
    problemi = splits.verifica_disgiunti(Path(a.out) / "documents.csv")

    n_gruppi = len(set(gruppi.values()))
    info = {
        "creato": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest": str(Path(a.manifest).relative_to(ROOT))
        if Path(a.manifest).is_relative_to(ROOT)
        else a.manifest,
        "documenti": len(docs),
        "gruppi": n_gruppi,
        "riepilogo": riepilogo,
        "senza_firma": senza_firma,
        "quasi_duplicati": [
            {
                "a": docs[i]["doc_id"],
                "b": docs[j]["doc_id"],
                "jaccard": round(s, 3),
                "titolo_a": docs[i].get("titolo"),
                "titolo_b": docs[j].get("titolo"),
                "emittente_a": docs[i].get("emittente"),
                "emittente_b": docs[j].get("emittente"),
            }
            for i, j, s in coppie
        ],
        "copie_escluse": sorted(duplicati),
        "default": {
            "contratti": "controllo_facile: train come distrattori, mai in dev/test né nella sintesi",
            "lingue_fuori_ambito": "escluso",
            "segmento_token": a.segmento_token,
            "soglie": {"gruppo": a.soglia, "copia": a.soglia_scarto},
            "seed": a.seed,
            "fissati": fissati,
            "max_gruppo_eval": splits.MAX_GRUPPO_EVAL,
        },
        "problemi": problemi,
    }
    (Path(a.out) / "dataset.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    print(
        f"{len(docs)} documenti, {n_gruppi} gruppi, {len(coppie)} coppie simili (copie: {len(copie)})"
    )
    for ruolo, per_split in riepilogo.items():
        print(f"  {ruolo}: {per_split}")
    if problemi:
        print("PROBLEMI:", *problemi, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
