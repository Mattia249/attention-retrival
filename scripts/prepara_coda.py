#!/usr/bin/env python
"""Prepara la coda GPU: fixture, pesi da scaricare, piano dei job.

Gira **senza GPU** (CPU + rete). Serve perche' la finestra sulla GPU sia usata solo
per calcolare, non per scaricare.

Uso::

    python scripts/prepara_coda.py                      # fixture + prefetch dei pesi
    python scripts/prepara_coda.py --solo-fixture
    python scripts/prepara_coda.py --scarica jinaai/jina-embeddings-v3

Cosa produce
------------
- ``data/fixtures/chunk100.jsonl``: 100 blocchi reali (doc_id, pagina, testo) per le
  verifiche V11 e V12 ("indicizzazione e ricerca su 100 chunk").
- ``data/fixtures/doc6k.json``: un documento di ~6K token con gli intervalli dei suoi
  blocchi, per il late chunking di V10 ("un vettore per blocco").
- ``data/fixtures/query.jsonl``: query con il blocco atteso in cima (esempio noto).
- prefetch in cache HF dei pesi di V10/V11/V12 + licenze (docs/04, V10: "la licenza
  va annotata nel report").

Scrive ``runs/<data>-prepara-coda/REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURE = ROOT / "data" / "fixtures"

# modelli delle verifiche che restano: V10 (jina), V11 (PyLate), V12 (Qwen emb+rerank)
PESI = {
    "V10": ["jinaai/jina-embeddings-v3"],
    "V11": ["lightonai/GTE-ModernColBERT-v1"],
    "V12": ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B"],
}
LUNGHEZZA_MIN_BLOCCO = 160
N_CHUNK = 100
TARGET_DOC_TOKEN = 6000


def blocca(estrazioni: Path) -> list[dict]:
    """Blocchi di testo reali dal corpus estratto (doc_id, pagina, testo)."""
    import pyarrow.parquet as pq

    out: list[dict] = []
    for cartella in sorted(estrazioni.iterdir()):
        file_testo, file_blocchi = cartella / "text.txt", cartella / "blocks.parquet"
        if not (file_testo.is_file() and file_blocchi.is_file()):
            continue
        testo = file_testo.read_text("utf-8")
        tabella = pq.read_table(
            file_blocchi, columns=["block_id", "page", "type", "char_start", "char_end"]
        )
        doc_id = cartella.name
        for riga in tabella.to_pylist():
            if riga["type"] in ("figure", "table") or riga["char_start"] < 0:
                continue
            frammento = testo[riga["char_start"] : riga["char_end"]].strip()
            if len(frammento) >= LUNGHEZZA_MIN_BLOCCO:
                out.append(
                    {
                        "doc_id": doc_id,
                        "block_id": riga["block_id"],
                        "page": riga["page"],
                        "text": frammento,
                    }
                )
    return out


def fixture(estrazioni: Path, modello: str) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modello)
    blocchi = blocca(estrazioni)
    if not blocchi:
        raise SystemExit(f"nessun blocco in {estrazioni}: esegui scripts/extract_corpus.py")

    FIXTURE.mkdir(parents=True, exist_ok=True)
    chunk = blocchi[:N_CHUNK]
    (FIXTURE / "chunk100.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunk) + "\n", encoding="utf-8"
    )

    # documento di ~6K token: blocchi consecutivi dello stesso documento
    per_documento: dict[str, list[dict]] = {}
    for b in blocchi:
        per_documento.setdefault(b["doc_id"], []).append(b)
    doc6k = None
    for doc_id, suoi in per_documento.items():
        testo = "\n".join(b["text"] for b in suoi)
        n = len(tok(testo, add_special_tokens=False).input_ids)
        if n >= TARGET_DOC_TOKEN:
            pezzi, accumulo, cursor = [], 0, 0
            for b in suoi:
                lunghezza = len(tok(b["text"], add_special_tokens=False).input_ids)
                if accumulo + lunghezza > TARGET_DOC_TOKEN * 1.25 and accumulo >= TARGET_DOC_TOKEN:
                    break
                pezzi.append({**b, "token_start": cursor, "token_end": cursor + lunghezza})
                accumulo += lunghezza
                cursor += lunghezza
            corpo = "\n".join(b["text"] for b in pezzi)
            doc6k = {
                "doc_id": doc_id,
                "token": accumulo,
                "caratteri": len(corpo),
                "testo": corpo,
                "blocchi": pezzi,
            }
            break
    if doc6k is None:
        raise SystemExit("nessun documento da ~6K token nel corpus estratto")
    (FIXTURE / "doc6k.json").write_text(json.dumps(doc6k, ensure_ascii=False) + "\n", "utf-8")

    # query con il blocco atteso: parole forti del blocco, prese a meta` del corpus
    query: list[dict] = []
    candidati = chunk[len(chunk) // 2 :]
    for b in candidati[:8]:
        parole = [w for w in b["text"].split() if len(w) > 6][:6]
        if len(parole) < 4:
            continue
        query.append(
            {
                "query": " ".join(parole),
                "doc_id": b["doc_id"],
                "block_id": b["block_id"],
                "page": b["page"],
                "testo_atteso": b["text"][:160],
            }
        )
    (FIXTURE / "query.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in query) + "\n", encoding="utf-8"
    )
    return {
        "chunk100": len(chunk),
        "doc6k_token": doc6k["token"],
        "doc6k_blocchi": len(doc6k["blocchi"]),
        "query": len(query),
    }


def scarica(motore: str) -> dict:
    """Prefetch dei pesi in cache HF + licenza dichiarata nella scheda del modello."""
    from huggingface_hub import model_info, snapshot_download

    info = model_info(motore)
    licenza = getattr(getattr(info, "card_data", None), "license", None)
    tag = getattr(info, "tags", []) or []
    licenze_tag = [t for t in tag if t.startswith("license:")]
    locale = snapshot_download(motore)
    percorsi = Path(locale)
    gib = sum(f.stat().st_size for f in percorsi.rglob("*") if f.is_file()) / 2**30
    return {
        "modello": motore,
        "cache": str(locale).replace("\\", "/"),
        "gib": round(gib, 2),
        "licenza": licenza,
        "licenze_tag": licenze_tag,
        "gated": bool(getattr(info, "gated", None)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--estrazioni", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--solo-fixture", action="store_true")
    p.add_argument("--scarica", action="append", default=[], help="modello da prefetchare")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    import ar

    cfg = ar.config.load(ROOT / "configs", verbose=False)
    conteggi = fixture(Path(a.estrazioni), cfg.backbone.model)
    print("fixture:", json.dumps(conteggi, ensure_ascii=False))

    pesi: list[dict] = []
    if not a.solo_fixture:
        modelli = a.scarica or [m for v in PESI.values() for m in v]
        for motore in modelli:
            try:
                record = scarica(motore)
            except Exception as e:
                record = {"modello": motore, "esito": f"{type(e).__name__}: {str(e)[:140]}"}
            pesi.append(record)
            print(f"pesi: {record}")

    import new_run

    run_dir = new_run.create_run("prepara-coda", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "piano.json").write_text(
        json.dumps({"fixture": conteggi, "pesi": pesi, "modelli_previsti": PESI}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Preparazione della coda GPU",
                "",
                f"- comando: `python scripts/prepara_coda.py{'' if not a.solo_fixture else ' --solo-fixture'}`",
                f"- commit `{new_run.git_commit(ROOT)}` | fixture in `data/fixtures/` (non versionata)",
                "",
                "## Fixture",
                "",
                f"- `chunk100.jsonl`: **{conteggi['chunk100']} blocchi reali** (V11, V12: ricerca su 100 chunk)",
                f"- `doc6k.json`: documento da **{conteggi['doc6k_token']:,} token** con "
                f"{conteggi['doc6k_blocchi']} blocchi e i loro intervalli (V10: late chunking, "
                f"un vettore per blocco)",
                f"- `query.jsonl`: **{conteggi['query']} query** con il blocco atteso in cima (esempio noto)",
                "",
                "## Pesi prefetchati (la finestra GPU li trova gia` in cache)",
                "",
                "| modello | GiB | licenza | gated | esito |",
                "| --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('modello')} | {r.get('gib', '')} | {r.get('licenza') or r.get('licenze_tag')} | "
                f"{r.get('gated', '')} | {r.get('esito', 'ok')} |"
                for r in pesi
            ]
            + [
                "",
                "## Cosa resta da fare nella finestra GPU",
                "",
                "```",
                "python scripts/run_coda.py            # tutta la coda, con gate sulla VRAM",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
