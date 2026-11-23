#!/usr/bin/env python
"""Estrae il corpus e scrive blocchi, parole e conteggi (M0-S1-T3).

Criterio di accettazione (docs/fasi/M0-fondamenta.md): blocchi validi su PDF con
tabelle e figure, e il testo di ogni blocco letto con ``char_start:char_end``
corrisponde al contenuto del riquadro.

Uso::

    python scripts/extract_corpus.py                       # tutto il corpus del manifest
    python scripts/extract_corpus.py --limit 5 --no-tokens
    python scripts/extract_corpus.py --langs it --out data/extracted

Scrive ``data/extracted/<doc_id>/{blocks.parquet,words.parquet,text.txt}`` (dati non
versionati) e il record ``runs/<data>-estrazione/`` con ``REPORT.md``, ``counts.csv``
e i conteggi di pagine, blocchi, parole, caratteri e token.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ar  # noqa: E402  (usato per la config)
import new_run  # noqa: E402
from ar.ingest.extract import (  # noqa: E402
    BLOCK_COLUMNS,
    WORD_COLUMNS,
    blocks_as_dicts,
    extract_pdf,
    validate_extraction,
    words_as_dicts,
)

MANIFEST = ROOT / "data" / "raw" / "wikipedia" / "manifest.jsonl"


def scrivi_parquet(righe: list[dict], colonne: tuple[str, ...], out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [(c, pa.string() if c in ("doc_id", "type", "text") else pa.int64()) for c in colonne]
    )
    tab = pa.Table.from_pylist(righe, schema=schema)
    pq.write_table(tab, out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--out", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--limit", type=int, default=0, help="primi N documenti (0 = tutti)")
    p.add_argument("--langs", default="", help="filtra per lingua, es. it o it,en")
    p.add_argument("--no-tokens", action="store_true", help="non contare i token col tokenizer")
    a = p.parse_args(argv)

    manifest = Path(a.manifest)
    if not manifest.is_file():
        print(f"manifest non trovato: {manifest}", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]
    lingue = {x.strip() for x in a.langs.split(",") if x.strip()}
    if lingue:
        records = [r for r in records if r.get("lang") in lingue]
    if a.limit:
        records = records[: a.limit]

    tok = None
    if not a.no_tokens:
        from transformers import AutoTokenizer

        cfg = ar.config.load(ROOT / "configs", verbose=False)
        tok = AutoTokenizer.from_pretrained(cfg.backbone.model)

    run_dir = new_run.create_run("estrazione", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    righe: list[dict] = []
    t0 = time.perf_counter()
    for rec in records:
        pdf = ROOT / rec["path"]
        if not pdf.is_file():
            righe.append({"doc_id": rec["doc_id"], "titolo": rec.get("title"), "esito": "PDF mancante"})
            continue
        doc = extract_pdf(pdf, lang=rec.get("lang", "it"), title=rec.get("title"))
        controllo = validate_extraction(doc)
        n_token = len(tok(doc.text).input_ids) if tok is not None else None

        cartella = Path(a.out) / doc.doc_id
        scrivi_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, cartella / "blocks.parquet")
        scrivi_parquet(words_as_dicts(doc), WORD_COLUMNS, cartella / "words.parquet")
        cartella.mkdir(parents=True, exist_ok=True)
        (cartella / "text.txt").write_text(doc.text, encoding="utf-8")

        righe.append(
            {
                "doc_id": doc.doc_id,
                "titolo": doc.title,
                "lang": doc.lang,
                "pagine": doc.n_pages,
                "blocchi": controllo["blocchi"],
                "blocchi_testo": controllo["blocchi_di_testo"],
                "righe_tabella": controllo["per_tipo"].get("table_row", 0),
                "figure": controllo["per_tipo"].get("figure", 0),
                "titoli": controllo["per_tipo"].get("heading", 0),
                "parole": controllo["parole"],
                "caratteri": controllo["caratteri"],
                "token": n_token,
                "copertura": controllo["copertura_text"],
                "valido": controllo["valido"],
                "problemi": len(controllo["problemi"]),
                "esito": "ok" if controllo["valido"] else "DA RIVEDERE",
            }
        )
        print(
            f"{doc.doc_id} {doc.title[:32]:<32} p{doc.n_pages:>4} b{controllo['blocchi']:>5} "
            f"w{controllo['parole']:>6} tok{n_token if n_token is not None else '-'} "
            f"{'ok' if controllo['valido'] else 'PROBLEMI'}"
        )

    tot = {
        "documenti": len(righe),
        "pagine": sum(r.get("pagine", 0) for r in righe),
        "blocchi": sum(r.get("blocchi", 0) for r in righe),
        "parole": sum(r.get("parole", 0) for r in righe),
        "caratteri": sum(r.get("caratteri", 0) for r in righe),
        "token": sum(r.get("token") or 0 for r in righe),
        "documenti_validi": sum(1 for r in righe if r.get("valido")),
        "secondi": round(time.perf_counter() - t0, 1),
    }
    (run_dir / "counts.csv").write_text(
        "\n".join(
            [",".join(righe[0].keys())]
            + [",".join(str(v.get(k, "")) for k in righe[0]) for v in righe]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "counts.json").write_text(
        json.dumps({"totale": tot, "documenti": righe}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Estrazione del corpus (M0-S1-T3)",
                "",
                f"- comando: `python scripts/extract_corpus.py{'' if not a.limit else ' --limit ' + str(a.limit)}`",
                f"- commit `{new_run.git_commit(ROOT)}` | manifest: `{a.manifest}`",
                "- layout: `PyMuPdfLayout` (geometria PyMuPDF: colonne, find_tables, immagini)",
                f"- out: `{a.out}` (NON versionato)",
                "",
                f"**Totali**: {tot['documenti']} documenti, {tot['pagine']} pagine, "
                f"{tot['blocchi']} blocchi, {tot['parole']} parole, {tot['caratteri']:,} caratteri, "
                f"{tot['token']:,} token, {tot['secondi']} s",
                "",
                "Documenti validi (intervalli non sovrapposti, testo dentro i riquadri, "
                f"nessun blocco a cavallo di pagina): **{tot['documenti_validi']}/{tot['documenti']}**",
                "",
                "| doc_id | titolo | pagine | blocchi | righe tab. | figure | titoli | parole | token | copertura | esito |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('doc_id')} | {str(r.get('titolo'))[:28]} | {r.get('pagine', '')} | "
                f"{r.get('blocchi', '')} | {r.get('righe_tabella', '')} | {r.get('figure', '')} | "
                f"{r.get('titoli', '')} | {r.get('parole', '')} | {r.get('token', '')} | "
                f"{r.get('copertura', '')} | {r.get('esito')} |"
                for r in righe
            ]
            + [
                "",
                "Controllo visivo: `python scripts/show_blocks.py <pdf> --page N` scrive i PNG con",
                "i riquadri dei blocchi (convenzione di docs/01 §``ar.ingest``).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    print(
        f"totali: {tot['documenti']} doc, {tot['pagine']} pagine, {tot['blocchi']} blocchi, "
        f"{tot['token']:,} token, validi {tot['documenti_validi']}"
    )
    return 0 if tot["documenti_validi"] == tot["documenti"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
