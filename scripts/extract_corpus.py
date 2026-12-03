#!/usr/bin/env python
"""Extract corpus PDFs into layout blocks, words, and token counts (M0-S1-T3).

Acceptance criterion (``docs/phases/M0-foundations.md``): valid blocks on PDFs with tables
and figures, and ``text[char_start:char_end]`` matches each block's box text.

Usage::

    python scripts/extract_corpus.py                       # full manifest
    python scripts/extract_corpus.py --limit 5 --no-tokens
    python scripts/extract_corpus.py --langs it --out data/extracted

Writes ``data/extracted/<doc_id>/{blocks.parquet,words.parquet,text.txt}`` and creates an
experiment record under ``runs/<date>-extraction/`` with ``REPORT.md`` and ``counts.csv``.
"""

from __future__ import annotations

import argparse
import csv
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

import cr  # noqa: E402
import new_run  # noqa: E402
from cr.ingest.extract import (  # noqa: E402
    BLOCK_COLUMNS,
    WORD_COLUMNS,
    PyMuPdfLayout,
    blocks_as_dicts,
    extract_pdf,
    validate_extraction,
    words_as_dicts,
)

MANIFEST = ROOT / "data" / "raw" / "wikipedia" / "manifest.jsonl"


def write_parquet(rows: list[dict], columns: tuple[str, ...], out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [(c, pa.string() if c in ("doc_id", "type", "text") else pa.int64()) for c in columns]
    )
    tab = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(tab, out)


_TOK = None


def _tokenizer():
    """One tokenizer per worker process (not picklable across processes)."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer

        cfg = cr.config.load(ROOT / "configs", verbose=False)
        _TOK = AutoTokenizer.from_pretrained(cfg.backbone.model)
    return _TOK


def process_one(work: tuple[dict, str, bool]) -> tuple[dict, str]:
    """Extract one document and write its artifacts; return ``(report_row, log_line)``."""
    rec, out, no_tokens = work
    doc_id = rec["doc_id"]
    pdf = ROOT / rec["path"]
    if not pdf.is_file():
        title = rec.get("title") or rec.get("titolo")
        return {"doc_id": doc_id, "title": title, "outcome": "missing PDF"}, f"{doc_id} missing PDF"
    lang = rec.get("lang") or rec.get("lingua_rilevata") or rec.get("lingua") or "it"
    title = rec.get("title") or rec.get("titolo")
    skip_raw = os.environ.get("CR_SKIP_TABLE_PAGES") or os.environ.get("AR_PAGINE_SENZA_TABELLE", "")
    skipped = sorted(int(x) for x in skip_raw.split(",") if x.strip())
    sentinel = os.environ.get("CR_SENTINEL") or os.environ.get("AR_SENTINELLA") or None
    layout = PyMuPdfLayout(pages_without_tables=skipped, sentinel=sentinel)
    doc = extract_pdf(pdf, layout, lang=lang, title=title)
    check = validate_extraction(doc)
    n_tokens = len(_tokenizer()(doc.text).input_ids) if not no_tokens else None

    folder = Path(out) / doc.doc_id
    write_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, folder / "blocks.parquet")
    write_parquet(words_as_dicts(doc), WORD_COLUMNS, folder / "words.parquet")
    folder.mkdir(parents=True, exist_ok=True)
    if skipped:
        (folder / "pages_without_tables.json").write_text(json.dumps(skipped), encoding="utf-8")
    (folder / "text.txt").write_text(doc.text, encoding="utf-8")

    row = {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "lang": doc.lang,
        "pages": doc.n_pages,
        "blocks": check["blocks"],
        "text_blocks": check["text_blocks"],
        "table_rows": check["by_type"].get("table_row", 0),
        "figures": check["by_type"].get("figure", 0),
        "headings": check["by_type"].get("heading", 0),
        "words": check["words"],
        "chars": check["chars"],
        "tokens": n_tokens,
        "coverage": check["text_coverage"],
        "valid": check["valid"],
        "issues": len(check["issues"]),
        "outcome": "ok" if check["valid"] else "REVIEW",
        "pages_without_tables": skipped,
    }
    log_line = (
        f"{doc.doc_id} {doc.title[:32]:<32} p{doc.n_pages:>4} b{check['blocks']:>5} "
        f"w{check['words']:>6} tok{n_tokens if n_tokens is not None else '-'} "
        f"{'ok' if check['valid'] else 'ISSUES'}"
    )
    return row, log_line


def doc_timeout(rec: dict) -> int:
    """Per-document subprocess timeout: at least 60 min, or 12 s/page + 10 min margin."""
    pages = rec.get("pages") if "pages" in rec else rec.get("pagine")
    return max(3600, 12 * int(pages or 0) + 600)


# Native access-violation / SIGSEGV exit codes across Windows and POSIX
NATIVE_CRASHES = {0xC0000005, -1073741819, -11, 139}
MAX_RETRIES = 6


def crashing_page(sentinel: Path) -> int | None:
    """Page recorded in ``sentinel`` prior to a crash (or ``None`` if unavailable)."""
    try:
        return int(sentinel.read_text("utf-8").strip())
    except (OSError, ValueError):
        return None


def run_in_subprocess(
    rec: dict, manifest: str, out: str, no_tokens: bool, initial_skipped: Iterable[int] = ()
) -> tuple[dict, str]:
    """Extract one doc in an isolated subprocess, retrying MuPDF table-finder crashes per page."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--manifest",
        manifest,
        "--single-doc",
        rec["doc_id"],
        "--out",
        out,
    ]
    if no_tokens:
        cmd.append("--no-tokens")
    skipped: list[int] = sorted(set(initial_skipped))
    cause = "?"
    with tempfile.TemporaryDirectory(prefix="cr-sentinel-") as tmp:
        sentinel = Path(tmp) / "page.txt"
        for _ in range(MAX_RETRIES):
            env = {
                **os.environ,
                "CR_SENTINEL": str(sentinel),
                "CR_SKIP_TABLE_PAGES": ",".join(map(str, skipped)),
            }
            sentinel.unlink(missing_ok=True)
            try:
                r = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=doc_timeout(rec),
                    check=False,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                cause = f"over {doc_timeout(rec) // 60} min"
                break
            for line in reversed(r.stdout.splitlines()):
                if line.startswith("@@"):
                    d = json.loads(line[2:])
                    return d["row"], d["text"]
            cause = f"exit {r.returncode}"
            page = crashing_page(sentinel)
            if r.returncode not in NATIVE_CRASHES or page is None or page in skipped:
                break
            skipped.append(page)
    if skipped:
        cause += f"; skipped table pages tried: {sorted(skipped)}"
    title = rec.get("title") or rec.get("titolo")
    return {"doc_id": rec["doc_id"], "title": title, "outcome": f"CRASH ({cause})"}, f"{rec['doc_id']} CRASH ({cause})"


def write_counts_csv(rows: list[dict], path: Path) -> None:
    """Write ``counts.csv`` properly quoting titles and taking the union of keys across all rows."""
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--out", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--limit", type=int, default=0, help="first N documents (0 = all)")
    p.add_argument("--langs", default="", help="comma-separated language filter, e.g. it,en")
    p.add_argument("--no-tokens", action="store_true", help="skip tokenizer token count")
    p.add_argument("--single-doc", default="", help="(internal) extract one doc_id and print @@JSON")
    p.add_argument("--split-csv", default="", help="data/splits/documents.csv filter")
    p.add_argument("--split", default="", help="e.g. dev or dev,test (requires --split-csv)")
    p.add_argument("--roles", default="principale", help="allowed roles with --split-csv")
    p.add_argument("--skip-existing", action="store_true", help="skip docs already in --out/<id>/text.txt")
    p.add_argument(
        "--skip-table-pages",
        default="",
        help="JSON {doc_id: [0-based pages]} to skip find_tables on upfront",
    )
    p.add_argument("--workers", type=int, default=1, help="parallel worker subprocesses (CPU only)")
    a = p.parse_args(argv)
    to_skip: dict[str, list[int]] = {}
    if a.skip_table_pages:
        to_skip = json.loads(Path(a.skip_table_pages).read_text("utf-8"))

    manifest = Path(a.manifest)
    if not manifest.is_file():
        print(f"manifest not found: {manifest}", file=sys.stderr)
        return 2
    records = [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]
    langs = {x.strip() for x in a.langs.split(",") if x.strip()}
    if langs:
        records = [r for r in records if r.get("lang") in langs]
    if a.single_doc:
        rec = next(r for r in records if r["doc_id"] == a.single_doc)
        row, text = process_one((rec, a.out, a.no_tokens))
        print("@@" + json.dumps({"row": row, "text": text}, ensure_ascii=False))
        return 0
    if a.split_csv:
        with open(a.split_csv, encoding="utf-8", newline="") as f_csv:
            with_split = {r["doc_id"]: r for r in csv.DictReader(f_csv)}
        allowed = {x.strip() for x in a.split.split(",") if x.strip()}
        roles = {x.strip() for x in a.roles.split(",") if x.strip()}
        records = [
            r
            for r in records
            if r["doc_id"] in with_split
            and (not allowed or with_split[r["doc_id"]]["split"] in allowed)
            and (with_split[r["doc_id"]].get("role") or with_split[r["doc_id"]].get("ruolo")) in roles
        ]
    if a.skip_existing:
        records = [r for r in records if not (Path(a.out) / r["doc_id"] / "text.txt").is_file()]
    if a.workers > 1:
        records.sort(key=lambda r: -(r.get("pages") or r.get("pagine") or 0))
    if a.limit:
        records = records[: a.limit]

    run_dir = new_run.create_run("extraction", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    rows: list[dict] = []
    t0 = time.perf_counter()
    jobs = [(rec, a.out, a.no_tokens) for rec in records]
    if a.workers > 1:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            results = ex.map(
                lambda job: run_in_subprocess(
                    job[0], a.manifest, job[1], job[2], to_skip.get(job[0]["doc_id"], ())
                ),
                jobs,
            )
            for row, line_txt in results:
                rows.append(row)
                print(line_txt, flush=True)
    else:
        for job in jobs:
            row, line_txt = process_one(job)
            rows.append(row)
            print(line_txt, flush=True)

    tot = {
        "documents": len(rows),
        "pages": sum(r.get("pages", 0) for r in rows),
        "blocks": sum(r.get("blocks", 0) for r in rows),
        "words": sum(r.get("words", 0) for r in rows),
        "chars": sum(r.get("chars", 0) for r in rows),
        "tokens": sum(r.get("tokens") or 0 for r in rows),
        "valid_documents": sum(1 for r in rows if r.get("valid")),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_counts_csv(rows, run_dir / "counts.csv")
    (run_dir / "counts.json").write_text(
        json.dumps({"total": tot, "documents": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# Corpus Extraction (M0-S1-T3)",
                "",
                f"- command: `python scripts/extract_corpus.py{'' if not a.limit else ' --limit ' + str(a.limit)}`",
                f"- commit `{new_run.git_commit(ROOT)}` | manifest: `{a.manifest}`",
                "- layout: `PyMuPdfLayout` (PyMuPDF geometry: reading-order columns, find_tables, images)",
                f"- out: `{a.out}` (not versioned)",
                "",
                f"**Totals**: {tot['documents']} docs, {tot['pages']} pages, "
                f"{tot['blocks']} blocks, {tot['words']} words, {tot['chars']:,} chars, "
                f"{tot['tokens']:,} tokens, {tot['seconds']} s",
                "",
                "Valid documents (non-overlapping spans, text matches bboxes, "
                f"no block crossing pages): **{tot['valid_documents']}/{tot['documents']}**",
                "",
                "| doc_id | title | pages | blocks | table rows | figures | headings | words | tokens | coverage | outcome |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('doc_id')} | {str(r.get('title'))[:28]} | {r.get('pages', '')} | "
                f"{r.get('blocks', '')} | {r.get('table_rows', '')} | {r.get('figures', '')} | "
                f"{r.get('headings', '')} | {r.get('words', '')} | {r.get('tokens', '')} | "
                f"{r.get('coverage', '')} | {r.get('outcome')} |"
                for r in rows
            ]
            + [
                "",
                "Visual check: `python scripts/show_blocks.py <pdf> --page N` renders block PNG overlays "
                "(per docs/01 §``cr.ingest``).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    print(
        f"totals: {tot['documents']} docs, {tot['pages']} pages, {tot['blocks']} blocks, "
        f"{tot['tokens']:,} tokens, valid {tot['valid_documents']}"
    )
    return 0 if tot["valid_documents"] == tot["documents"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
