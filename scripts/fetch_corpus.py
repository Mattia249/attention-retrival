#!/usr/bin/env python
"""Download and assess corporate PDFs for the corpus (hard-to-parse documents).

Each line in a candidates file (``data/raw/corpus/candidati/<category>.jsonl``) holds a URL plus
metadata; the downloader:

1. respects ``robots.txt`` and enforces per-host crawl delays without bypassing HTTP 401/403/429;
2. accepts only valid unencrypted PDFs (``%PDF`` magic) with a text layer (scans are rejected);
3. measures **parsing difficulty** across sampled pages: tables, vector drawings, images, ToC
   presence, detected language;
4. stores ``data/raw/corpus/<type>/<doc_id>.pdf`` where ``doc_id`` is the first 16 hex chars of the
   byte SHA-256 and records ``manifest.<category>.jsonl`` and ``rifiutati.jsonl``.

Usage::

    python scripts/fetch_corpus.py --candidates data/raw/corpus/candidati/bilanci.jsonl
    python scripts/fetch_corpus.py --merge       # unified manifest.jsonl without duplicates
    python scripts/fetch_corpus.py --report      # counts by type/language and difficulty
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.robotparser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "corpus"
UA = "ChunklessRetrievalCorpus/0.1 (research dataset builder)"

MAX_MB = 250
MIN_PAGES = 6
MIN_CHARS_PER_PAGE = 150  # below: likely scanned PDF without text layer
TEXT_SAMPLE = 14
TABLE_SAMPLE = 6

STOPWORDS = {
    "it": ["il", "lo", "la", "i", "gli", "le", "di", "del", "della", "dei", "delle", "che", "per", "con", "non", "una", "un", "sono", "nel", "nella", "alla", "anche", "come", "piu`", "più", "dal", "dalla", "al", "ai", "sul", "sulla", "tra", "fra", "e", "è"],
    "en": ["the", "of", "and", "to", "in", "is", "that", "for", "with", "as", "on", "by", "are", "this", "be", "from", "or", "an", "at", "which", "has", "have", "its", "was", "were", "not"],
    "es": ["el", "la", "los", "las", "de", "del", "que", "en", "y", "un", "una", "por", "con", "para", "es", "se", "su", "al", "lo", "como", "más"],
    "fr": ["le", "la", "les", "des", "du", "de", "et", "en", "un", "une", "pour", "que", "qui", "dans", "est", "sur", "au", "aux", "par", "avec", "pas"],
    "de": ["der", "die", "das", "und", "von", "den", "zu", "mit", "ist", "im", "dem", "für", "auf", "nicht", "ein", "eine", "sich", "als", "auch"],
}  # fmt: skip


def detect_language(text: str) -> str:
    words = re.findall(r"[a-zà-öø-ÿ`']+", text.lower())
    if len(words) < 40:
        return "?"
    counts = Counter(words)
    scores = {lg: sum(counts[w] for w in set(ws)) for lg, ws in STOPWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.04 * len(words) else "?"


def inspect_pdf(path: Path) -> dict:
    """Open PDF and measure text layer & parsing difficulty; raise ``ValueError`` if rejected."""
    import fitz  # PyMuPDF

    try:
        doc = fitz.open(path)
    except Exception as e:
        raise ValueError(f"cannot open: {type(e).__name__}") from e
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise ValueError("encrypted")
        n = doc.page_count
        if n < MIN_PAGES:
            raise ValueError(f"too short ({n} pages)")
        step = max(1, n // TEXT_SAMPLE)
        sample = list(range(0, n, step))[:TEXT_SAMPLE]
        chars, images, drawings, sample_text = [], [], [], []
        for i in sample:
            page = doc[i]
            t = page.get_text("text") or ""
            chars.append(len(t))
            sample_text.append(t)
            images.append(len(page.get_images(full=False)))
            try:
                drawings.append(len(page.get_cdrawings()))
            except Exception:
                drawings.append(0)
        median_chars = statistics.median(chars)
        if median_chars < MIN_CHARS_PER_PAGE:
            raise ValueError(f"no text layer ({median_chars:.0f} chars/page)")
        tables = []
        for i in sample[:: max(1, len(sample) // TABLE_SAMPLE)][:TABLE_SAMPLE]:
            try:
                tables.append(len(doc[i].find_tables().tables))
            except Exception:
                continue
        try:
            toc = len(doc.get_toc())
        except Exception:
            toc = 0
        meta = doc.metadata or {}
    k = len(sample)
    # Preserve manifest field names used on disk in data/raw/corpus/manifest*.jsonl
    m = {
        "pagine": n,
        "caratteri_pagina": round(median_chars),
        "immagini_pagina": round(sum(images) / k, 2),
        "disegni_pagina": round(sum(drawings) / k, 1),
        "tabelle_pagina": round(sum(tables) / len(tables), 2) if tables else None,
        "voci_indice": toc,
        "lingua_rilevata": detect_language(" ".join(sample_text)),
        "titolo_pdf": (meta.get("title") or "")[:160],
    }
    m["f_tabelle"] = bool((m["tabelle_pagina"] or 0) >= 0.3)
    m["f_grafica"] = bool(m["immagini_pagina"] >= 0.5 or m["disegni_pagina"] >= 40)
    m["f_senza_indice"] = bool(toc < max(3, n // 40))
    m["n_segnali"] = int(m["f_tabelle"]) + int(m["f_grafica"]) + int(m["f_senza_indice"])
    return m


class Downloader:
    def __init__(self, delay: float, tag: str) -> None:
        self.delay = delay
        self.tag = tag
        self.fitz_lock = threading.Lock()  # PyMuPDF is not thread-safe
        self.host_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.last_req: dict[str, float] = {}
        self.robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.log_lock = threading.Lock()

    def _robots_ok(self, url: str) -> bool:
        p = urllib.parse.urlparse(url)
        host = f"{p.scheme}://{p.netloc}"
        if host not in self.robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                import requests

                r = requests.get(host + "/robots.txt", headers={"User-Agent": UA}, timeout=15)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
                self.robots[host] = rp
            except Exception:
                self.robots[host] = None
        rp = self.robots[host]
        return True if rp is None else rp.can_fetch(UA, url)

    def _wait_host(self, host: str) -> None:
        with self.host_locks[host]:
            pause = self.delay - (time.monotonic() - self.last_req.get(host, 0.0))
            if pause > 0:
                time.sleep(pause)
            self.last_req[host] = time.monotonic()

    def fetch(self, row: dict) -> dict:
        import requests

        url = row["url"]
        host = urllib.parse.urlparse(url).netloc
        if not self._robots_ok(url):
            return {**row, "esito": "rifiutato", "motivo": "robots.txt"}
        tmp = OUT / "_tmp" / f"{self.tag}-{threading.get_ident()}.pdf"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        self._wait_host(host)
        try:
            with requests.get(
                url, headers={"User-Agent": UA}, stream=True, timeout=(15, 60), allow_redirects=True
            ) as r:
                if r.status_code in (403, 429, 401):
                    return {**row, "esito": "rifiutato", "motivo": f"HTTP {r.status_code} (not bypassed)"}
                if r.status_code != 200:
                    return {**row, "esito": "rifiutato", "motivo": f"HTTP {r.status_code}"}
                declared = int(r.headers.get("content-length") or 0)
                if declared > MAX_MB * 2**20:
                    return {**row, "esito": "rifiutato", "motivo": f"too large ({declared >> 20} MB)"}
                h, total, first = hashlib.sha256(), 0, True
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if first:
                            if not chunk.lstrip()[:5].startswith(b"%PDF"):
                                return {**row, "esito": "rifiutato", "motivo": "not a PDF"}
                            first = False
                        total += len(chunk)
                        if total > MAX_MB * 2**20:
                            return {**row, "esito": "rifiutato", "motivo": f"over {MAX_MB} MB"}
                        h.update(chunk)
                        f.write(chunk)
                final_url = r.url
        except Exception as e:
            return {**row, "esito": "rifiutato", "motivo": f"network: {type(e).__name__}"}
        doc_id = h.hexdigest()[:16]
        try:
            with self.fitz_lock:
                metrics = inspect_pdf(tmp)
        except ValueError as e:
            tmp.unlink(missing_ok=True)
            return {**row, "esito": "rifiutato", "motivo": str(e)}
        folder = OUT / re.sub(r"[^a-z0-9_-]", "", str(row.get("tipo", "altro")).lower())
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{doc_id}.pdf"
        if dest.exists():
            tmp.unlink(missing_ok=True)
            return {**row, "esito": "rifiutato", "motivo": f"duplicate of {doc_id}"}
        tmp.replace(dest)
        return {
            **row,
            "esito": "ok",
            "doc_id": doc_id,
            "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "url_finale": final_url,
            "pdf_bytes": total,
            "scaricato": datetime.now(UTC).isoformat(timespec="seconds"),
            **metrics,
        }


def read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def seen_urls() -> set[str]:
    seen: set[str] = set()
    for p in OUT.glob("manifest*.jsonl"):
        seen |= {r.get("url") for r in read_jsonl(p)}
    seen |= {r.get("url") for r in read_jsonl(OUT / "rifiutati.jsonl")}
    return seen


def cmd_download(a: argparse.Namespace) -> int:
    cand_file = Path(a.candidates)
    category = cand_file.stem
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_jsonl(cand_file) if r.get("url")]
    seen = seen_urls()
    unique = {r["url"]: r for r in rows if r["url"] not in seen}
    todo = list(unique.values())
    print(f"[{category}] {len(rows)} candidates, {len(todo)} new", flush=True)
    dl = Downloader(a.delay, category)
    manifest = OUT / f"manifest.{category}.jsonl"
    ok = no = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(dl.fetch, todo):
            with dl.log_lock:
                if res["esito"] == "ok":
                    ok += 1
                    with open(manifest, "a", encoding="utf-8") as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    print(
                        f"  ok  {res['emittente'][:22]:22} {res['pagine']:4}p "
                        f"sig={res['n_segnali']} {res['lingua_rilevata']} {res['url'][:70]}",
                        flush=True,
                    )
                else:
                    no += 1
                    with open(OUT / "rifiutati.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    print(f"  --  {res.get('motivo')}: {res['url'][:80]}", flush=True)
    print(f"[{category}] downloaded {ok}, rejected {no}")
    return 0


def cmd_merge(_: argparse.Namespace) -> int:
    seen: dict[str, dict] = {}
    for p in sorted(OUT.glob("manifest.*.jsonl")):
        for r in read_jsonl(p):
            seen.setdefault(r["doc_id"], r)
    rows = sorted(seen.values(), key=lambda r: (r["tipo"], r["emittente"], r["doc_id"]))
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"manifest.jsonl: {len(rows)} unique documents")
    return 0


def cmd_report(_: argparse.Namespace) -> int:
    rows = read_jsonl(OUT / "manifest.jsonl") or [
        r for p in sorted(OUT.glob("manifest.*.jsonl")) for r in read_jsonl(p)
    ]
    if not rows:
        print("no documents")
        return 1
    print(
        f"{len(rows)} documents, {sum(r['pagine'] for r in rows):,} pages "
        f"(~{sum(r['pagine'] for r in rows) * 1290 / 1e6:.1f}M tokens), "
        f"{sum(r['pdf_bytes'] for r in rows) / 2**30:.2f} GiB"
    )
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["tipo"], r.get("lingua_rilevata", "?"))].append(r)
    print("\ntype / lang                doc    pages  tbl/pg  gfx   no-toc    signals>=2")
    for (t, lg), rs in sorted(grouped.items()):
        tab = [r["tabelle_pagina"] for r in rs if r.get("tabelle_pagina") is not None]
        print(
            f"{t[:18]:18} {lg:3}  {len(rs):6} {sum(r['pagine'] for r in rs):8} "
            f"{(sum(tab) / len(tab) if tab else 0):7.2f} "
            f"{sum(r['f_grafica'] for r in rs) / len(rs):6.0%} "
            f"{sum(r['f_senza_indice'] for r in rs) / len(rs):10.0%} "
            f"{sum(r['n_segnali'] >= 2 for r in rs) / len(rs):10.0%}"
        )
    issuers = Counter(r["emittente"] for r in rows)
    print(f"\ndistinct issuers: {len(issuers)}; top: {issuers.most_common(6)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", help="candidates jsonl file to download")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--delay", type=float, default=2.0, help="seconds between requests to same host")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args(argv)
    if a.merge:
        return cmd_merge(a)
    if a.report:
        return cmd_report(a)
    if a.candidates:
        return cmd_download(a)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
