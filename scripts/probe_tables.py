#!/usr/bin/env python
"""Per-page probe for PDFs that crash or hang MuPDF in ``find_tables``.

``extract_corpus.py`` restarts from page 0 on each crash: with many bad pages that costs
``bad_pages x full_document``. This probe scans once and resumes from *page + 1* after each
crash or hang::

    python scripts/probe_tables.py --doc-id 8d8a860a17d9dfcd

Writes ``data/jobs/probe-<doc_id>.json`` (crashing pages, slow pages, seconds per page, and
whether each bad page still fails in isolation) and ``probe-<doc_id>.pages.jsonl`` (one row
per completed page). Pages are 0-indexed, matching ``page.number`` and ``PyMuPdfLayout``
(``pages_without_tables`` / ``sentinel``, corresponding to ``CR_SKIP_TABLE_PAGES`` / ``CR_SENTINEL``).

A page is considered *hung* if the child process does not finish a page within ``--page-limit`` seconds.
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

NATIVE_CRASHES = {0xC0000005, -1073741819, -11, 139}


def _child(pdf: str, start: int, end: int, skipped: list[int], sentinel: str, log: str) -> int:
    """Child process: run ``predict`` for pages [start, end); append one log line per finished page."""
    import pymupdf

    from cr.ingest.extract import PyMuPdfLayout

    doc = pymupdf.open(pdf)
    layout = PyMuPdfLayout(pages_without_tables=skipped, sentinel=sentinel)
    with open(log, "a", encoding="utf-8") as f:
        for i in range(start, min(end, doc.page_count)):
            t0 = time.perf_counter()
            Path(sentinel).write_text(str(i), encoding="utf-8")
            blocks = layout.predict(doc[i])
            f.write(
                json.dumps(
                    {"page": i, "s": round(time.perf_counter() - t0, 3), "blocks": len(blocks)}
                )
                + "\n"
            )
            f.flush()
    return 0


def _run_child(pdf: str, start: int, end: int, skipped: list[int], tmp: Path, limit: float) -> dict:
    """Run one child from ``start`` to ``end``: outcome 'done' | 'crash' | 'hung' | 'error'."""
    sentinel, log = tmp / "page.txt", tmp / "pages.jsonl"
    sentinel.unlink(missing_ok=True)
    log.write_text("", encoding="utf-8")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--child",
        pdf,
        str(start),
        str(end),
        ",".join(map(str, skipped)),
        str(sentinel),
        str(log),
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last, outcome = time.monotonic(), None
    seen = 0
    while outcome is None:
        time.sleep(1)
        n = len(log.read_text("utf-8").splitlines())
        if n != seen:
            seen, last = n, time.monotonic()
        if p.poll() is not None:
            outcome = (
                "done"
                if p.returncode == 0
                else ("crash" if p.returncode in NATIVE_CRASHES else "error")
            )
        elif time.monotonic() - last > limit:
            p.kill()
            p.wait()
            outcome = "hung"
    rows = [json.loads(x) for x in log.read_text("utf-8").splitlines() if x.strip()]
    try:
        page = int(sentinel.read_text("utf-8").strip())
    except (OSError, ValueError):
        page = None
    return {"outcome": outcome, "rows": rows, "page": page, "returncode": p.returncode}


def probe_pdf(pdf: str, n_pages: int, limit: float, initial_skipped: list[int] = ()) -> dict:
    import tempfile

    bad: dict[int, str] = {}
    rows: list[dict] = []
    t0 = time.monotonic()
    start = 0
    with tempfile.TemporaryDirectory(prefix="cr-probe-") as tmp:
        tmp = Path(tmp)
        while start < n_pages:
            r = _run_child(pdf, start, n_pages, sorted(set(initial_skipped) | set(bad)), tmp, limit)
            rows += r["rows"]
            if r["outcome"] == "done":
                break
            last_ok = r["rows"][-1]["page"] if r["rows"] else start - 1
            if r["outcome"] == "error" or r["page"] is None or r["page"] <= last_ok:
                bad[last_ok + 1] = f"{r['outcome']} (exit {r['returncode']})"
            else:
                bad[r["page"]] = r["outcome"]
            start = max(bad) + 1
            print(f"{time.monotonic() - t0:7.0f}s  bad: {sorted(bad)}", flush=True)
    return {"bad": bad, "rows": rows, "seconds": round(time.monotonic() - t0, 1)}


def reproduce(pdf: str, page: int, limit: float) -> dict:
    """Check whether the bad page still fails alone, and confirm it passes with tables skipped."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="cr-probe-") as tmp:
        tmp = Path(tmp)
        alone = _run_child(pdf, page, page + 1, [], tmp, limit)["outcome"]
        skipped = _run_child(pdf, page, page + 1, [page], tmp, limit)["outcome"]
    return {"alone": alone, "with_tables_skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--child":
        _, _, pdf, start, end, skipped, sentinel, log = sys.argv[:8]
        return _child(
            pdf, int(start), int(end), [int(x) for x in skipped.split(",") if x], sentinel, log
        )
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--doc-id", required=True)
    p.add_argument("--csv", default=str(ROOT / "data" / "splits" / "documents.csv"))
    p.add_argument(
        "--page-limit", type=float, default=180.0, help="seconds allowed without completing a page"
    )
    p.add_argument("--out", default=str(ROOT / "data" / "jobs"))
    a = p.parse_args(argv)
    import csv

    import pymupdf

    with open(a.csv, encoding="utf-8", newline="") as f_csv:
        row = next(r for r in csv.DictReader(f_csv) if r["doc_id"] == a.doc_id)
    pdf = str(ROOT / row["path"])
    n = pymupdf.open(pdf).page_count
    issuer = row.get("issuer") or row.get("emittente", "")
    print(f"{a.doc_id} {issuer} {n} pages", flush=True)
    res = probe_pdf(pdf, n, a.page_limit)
    bad = res["bad"]
    res["reproduced"] = {pg: reproduce(pdf, pg, a.page_limit) for pg in sorted(bad)}
    timings = sorted(res["rows"], key=lambda r: -r["s"])
    s = [r["s"] for r in res["rows"]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"probe-{a.doc_id}.pages.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in res["rows"]), encoding="utf-8"
    )
    summary = {
        "doc_id": a.doc_id,
        "pages": n,
        "page_limit_s": a.page_limit,
        "bad_pages": {str(k): v for k, v in sorted(bad.items())},
        "reproduced": {str(k): v for k, v in res["reproduced"].items()},
        "finished_pages": len(s),
        "total_seconds": res["seconds"],
        "seconds_per_page": {
            "median": sorted(s)[len(s) // 2] if s else None,
            "max": max(s) if s else None,
            "sum": round(sum(s), 1),
        },
        "slowest": timings[:15],
    }
    (out / f"probe-{a.doc_id}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
