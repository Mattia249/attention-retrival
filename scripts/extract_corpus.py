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
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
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
    PyMuPdfLayout,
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


_TOK = None


def _tokenizer():
    """Un tokenizer per processo (non si può passare tra processi)."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer

        cfg = ar.config.load(ROOT / "configs", verbose=False)
        _TOK = AutoTokenizer.from_pretrained(cfg.backbone.model)
    return _TOK


def elabora(lavoro: tuple[dict, str, bool]) -> tuple[dict, str]:
    """Estrae un documento e scrive i suoi file; restituisce (riga del report, riga di log)."""
    rec, out, no_tokens = lavoro
    doc_id = rec["doc_id"]
    pdf = ROOT / rec["path"]
    if not pdf.is_file():
        return {"doc_id": doc_id, "titolo": rec.get("title") or rec.get("titolo"), "esito": "PDF mancante"}, (
            f"{doc_id} PDF mancante"
        )
    lang = rec.get("lang") or rec.get("lingua_rilevata") or rec.get("lingua") or "it"
    titolo = rec.get("title") or rec.get("titolo")
    # usate dal sottoprocesso di ``in_sottoprocesso`` per superare le pagine che fanno cadere MuPDF
    saltate = sorted(
        int(x) for x in os.environ.get("AR_PAGINE_SENZA_TABELLE", "").split(",") if x.strip()
    )
    layout = PyMuPdfLayout(
        pagine_senza_tabelle=saltate, sentinella=os.environ.get("AR_SENTINELLA") or None
    )
    doc = extract_pdf(pdf, layout, lang=lang, title=titolo)
    controllo = validate_extraction(doc)
    n_token = len(_tokenizer()(doc.text).input_ids) if not no_tokens else None

    cartella = Path(out) / doc.doc_id
    scrivi_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, cartella / "blocks.parquet")
    scrivi_parquet(words_as_dicts(doc), WORD_COLUMNS, cartella / "words.parquet")
    cartella.mkdir(parents=True, exist_ok=True)
    if saltate:
        (cartella / "pagine_senza_tabelle.json").write_text(json.dumps(saltate), encoding="utf-8")
    (cartella / "text.txt").write_text(doc.text, encoding="utf-8")

    riga = {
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
        "pagine_senza_tabelle": saltate,
    }
    testo = (
        f"{doc.doc_id} {doc.title[:32]:<32} p{doc.n_pages:>4} b{controllo['blocchi']:>5} "
        f"w{controllo['parole']:>6} tok{n_token if n_token is not None else '-'} "
        f"{'ok' if controllo['valido'] else 'PROBLEMI'}"
    )
    return riga, testo


def timeout_documento(rec: dict) -> int:
    """Secondi concessi a un documento: 60 minuti, o 12 s a pagina (misurati ~3,7 s/pagina per processo).

    Un tetto fisso uccideva i documenti più lunghi (oltre ~900 pagine) dopo un'ora di lavoro sprecato.
    """
    return max(3600, 12 * int(rec.get("pagine") or 0) + 600)


# uscite di un processo morto per violazione di accesso nativa (Windows, in unsigned e signed; SIGSEGV)
CRASH_NATIVI = {0xC0000005, -1073741819, -11, 139}
MAX_RITENTATIVI = 6


def pagina_in_crash(sentinella: Path) -> int | None:
    """Pagina scritta in ``sentinella`` prima del crash (None se manca o è illeggibile)."""
    try:
        return int(sentinella.read_text("utf-8").strip())
    except (OSError, ValueError):
        return None


def in_sottoprocesso(
    rec: dict, manifest: str, out: str, no_tokens: bool, saltate_iniziali: Iterable[int] = ()
) -> tuple[dict, str]:
    """Estrae un documento in un processo a parte e ne legge la riga (``@@`` + JSON).

    Se MuPDF cade con una violazione di accesso dentro ``find_tables`` (succede su pagine precise di
    alcuni PDF) il documento si rifà saltando le tabelle di quella pagina: si perde una pagina di
    tabelle, non il documento. Le pagine saltate sono scritte in ``pagine_senza_tabelle.json``.
    ``saltate_iniziali`` (di solito da ``scripts/sonda_tabelle.py``) evita di scoprirle una a una:
    ogni crash costerebbe un'estrazione intera da pagina 0.
    """
    cmd = [sys.executable, str(Path(__file__).resolve()), "--manifest", manifest,
           "--um-documento", rec["doc_id"], "--out", out]
    if no_tokens:
        cmd.append("--no-tokens")
    saltate: list[int] = sorted(set(saltate_iniziali))
    causa = "?"
    with tempfile.TemporaryDirectory(prefix="ar-sentinella-") as tmp:
        sentinella = Path(tmp) / "pagina.txt"
        for _ in range(MAX_RITENTATIVI):
            env = {**os.environ, "AR_SENTINELLA": str(sentinella),
                   "AR_PAGINE_SENZA_TABELLE": ",".join(map(str, saltate))}
            sentinella.unlink(missing_ok=True)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=timeout_documento(rec), check=False,
                                   env=env)
            except subprocess.TimeoutExpired:
                causa = f"oltre {timeout_documento(rec) // 60} minuti"
                break
            for linea in reversed(r.stdout.splitlines()):
                if linea.startswith("@@"):
                    d = json.loads(linea[2:])
                    return d["riga"], d["testo"]
            causa = f"uscita {r.returncode}"
            pagina = pagina_in_crash(sentinella)
            if r.returncode not in CRASH_NATIVI or pagina is None or pagina in saltate:
                break
            saltate.append(pagina)
    if saltate:
        causa += f"; pagine senza tabelle provate: {sorted(saltate)}"
    return (
        {"doc_id": rec["doc_id"], "titolo": rec.get("titolo"), "esito": f"CRASH ({causa})"},
        f"{rec['doc_id']} CRASH ({causa})",
    )


def scrivi_counts_csv(righe: list[dict], path: Path) -> None:
    """``counts.csv`` con le virgole dei titoli tra virgolette e le colonne di *tutte* le righe.

    Le righe di un documento in CRASH hanno poche chiavi (e un testo con virgole): usare le chiavi
    della prima riga spostava le colonne di tutte le altre.
    """
    import csv

    colonne: list[str] = []
    for r in righe:
        colonne += [k for k in r if k not in colonne]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colonne, restval="")
        w.writeheader()
        for r in righe:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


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
    p.add_argument("--um-documento", default="", help="(interno) estrae solo questo doc_id e stampa @@JSON")
    p.add_argument("--workers", type=int, default=1, help="processi in parallelo (solo CPU)")
    p.add_argument("--split-csv", default="", help="data/splits/documents.csv: filtra con --split/--ruoli")
    p.add_argument("--split", default="", help="es. dev o dev,test (richiede --split-csv)")
    p.add_argument("--ruoli", default="principale", help="ruoli ammessi con --split-csv")
    p.add_argument("--saltare-esistenti", action="store_true", help="salta i doc_id già in --out/<id>/text.txt")
    p.add_argument(
        "--pagine-senza-tabelle",
        default="",
        help="JSON {doc_id: [pagine da 0]}: pagine su cui saltare find_tables fin dall'inizio",
    )
    a = p.parse_args(argv)
    da_saltare: dict[str, list[int]] = {}
    if a.pagine_senza_tabelle:
        da_saltare = json.loads(Path(a.pagine_senza_tabelle).read_text("utf-8"))

    manifest = Path(a.manifest)
    if not manifest.is_file():
        print(f"manifest non trovato: {manifest}", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]
    lingue = {x.strip() for x in a.langs.split(",") if x.strip()}
    if lingue:
        records = [r for r in records if r.get("lang") in lingue]
    if a.um_documento:
        rec = next(r for r in records if r["doc_id"] == a.um_documento)
        riga, testo = elabora((rec, a.out, a.no_tokens))
        print("@@" + json.dumps({"riga": riga, "testo": testo}, ensure_ascii=False))
        return 0
    if a.split_csv:
        import csv

        with open(a.split_csv, encoding="utf-8", newline="") as f_csv:
            con_split = {r["doc_id"]: r for r in csv.DictReader(f_csv)}
        ammessi = {x.strip() for x in a.split.split(",") if x.strip()}
        ruoli = {x.strip() for x in a.ruoli.split(",") if x.strip()}
        records = [
            r for r in records
            if r["doc_id"] in con_split
            and (not ammessi or con_split[r["doc_id"]]["split"] in ammessi)
            and con_split[r["doc_id"]]["ruolo"] in ruoli
        ]
    if a.saltare_esistenti:
        records = [r for r in records if not (Path(a.out) / r["doc_id"] / "text.txt").is_file()]
    # i più lunghi per primi: con più processi evita la coda lunga in fondo
    if a.workers > 1:
        records.sort(key=lambda r: -(r.get("pagine") or 0))
    if a.limit:
        records = records[: a.limit]

    run_dir = new_run.create_run("estrazione", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    righe: list[dict] = []
    t0 = time.perf_counter()
    lavori = [(rec, a.out, a.no_tokens) for rec in records]
    if a.workers > 1:
        # un sottoprocesso per documento: un crash di MuPDF o di memoria perde un solo documento
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            risultati = ex.map(
                lambda lv: in_sottoprocesso(
                    lv[0], a.manifest, lv[1], lv[2], da_saltare.get(lv[0]["doc_id"], ())
                ),
                lavori,
            )
            for riga, riga_testo in risultati:
                righe.append(riga)
                print(riga_testo, flush=True)
    else:
        for lavoro in lavori:
            riga, riga_testo = elabora(lavoro)
            righe.append(riga)
            print(riga_testo, flush=True)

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
