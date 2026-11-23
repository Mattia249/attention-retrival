"""Scarica un set di test da Wikipedia sul Sistema solare.

Per ogni articolo salva:
  data/raw/wikipedia/<lang>/<slug>.pdf   PDF renderizzato da Wikipedia (input dell'ingestion)
  data/raw/wikipedia/<lang>/<slug>.html  HTML Parsoid (tabelle e infobox in forma strutturata)
  data/raw/wikipedia/<lang>/<slug>.tables.json  tabelle estratte (wikitable + infobox)
e scrive data/raw/wikipedia/manifest.jsonl con doc_id = SHA-256 del PDF (primi 16 caratteri).

Uso: python scripts/fetch_wikipedia_testset.py
"""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

UA = "AttentionRetrievalTestset/0.1 (research dataset builder)"
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "wikipedia"

ARTICLES = {
    "it": [
        "Sistema_solare",
        "Sole",
        "Mercurio_(astronomia)",
        "Venere_(astronomia)",
        "Terra",
        "Luna",
        "Marte_(astronomia)",
        "Giove_(astronomia)",
        "Saturno_(astronomia)",
        "Urano_(astronomia)",
        "Nettuno_(astronomia)",
        "Plutone_(astronomia)",
        "Satelliti_naturali_di_Giove",
        "Fascia_principale",
    ],
    "en": [
        "Solar_System",
        "Sun",
        "Mercury_(planet)",
        "Venus",
        "Earth",
        "Moon",
        "Mars",
        "Jupiter",
        "Saturn",
        "Uranus",
        "Neptune",
        "Pluto",
        "Moons_of_Jupiter",
        "Moons_of_Saturn",
        "List_of_Solar_System_objects_by_size",
        "Exploration_of_Mars",
        "Voyager_program",
    ],
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt * 10)


class TableParser(HTMLParser):
    """Estrae le tabelle (wikitable/infobox) come liste di righe di celle."""

    def __init__(self):
        super().__init__()
        self.tables, self.stack = [], []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            cls = a.get("class", "") or ""
            kind = (
                "infobox"
                if ("infobox" in cls or "sinottico" in cls)
                else ("wikitable" if "wikitable" in cls else None)
            )
            self.stack.append({"kind": kind, "class": cls, "caption": "", "rows": []})
        elif not self.stack:
            return
        elif tag == "tr":
            self.stack[-1]["rows"].append([])
        elif tag in ("td", "th") or tag == "caption":
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if not self.stack:
            return
        t = self.stack[-1]
        if tag in ("td", "th") and self.cell is not None:
            if not t["rows"]:
                t["rows"].append([])
            t["rows"][-1].append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "caption" and self.cell is not None:
            t["caption"] = " ".join("".join(self.cell).split())
            self.cell = None
        elif tag == "table":
            t = self.stack.pop()
            t["rows"] = [r for r in t["rows"] if any(r)]
            if t["kind"] and t["rows"]:
                self.tables.append({k: t[k] for k in ("kind", "caption", "rows")})

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for lang, titles in ARTICLES.items():
        d = OUT / lang
        d.mkdir(exist_ok=True)
        for title in titles:
            slug = title.replace("(", "").replace(")", "").replace(",", "")
            q = urllib.parse.quote(title, safe="")
            base = f"https://{lang}.wikipedia.org/api/rest_v1/page"
            pdf_p, html_p = d / f"{slug}.pdf", d / f"{slug}.html"
            try:
                if not pdf_p.exists():
                    pdf_p.write_bytes(get(f"{base}/pdf/{q}"))
                if not html_p.exists():
                    html_p.write_bytes(get(f"{base}/html/{q}"))
                summ = json.loads(get(f"{base}/summary/{q}"))
            except Exception as e:
                print(f"[ERRORE] {lang}/{title}: {e}")
                continue
            pdf = pdf_p.read_bytes()
            html = html_p.read_text(encoding="utf-8")
            tp = TableParser()
            tp.feed(html)
            (d / f"{slug}.tables.json").write_text(
                json.dumps(tp.tables, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            n_img = html.count("<img ")
            rec = {
                "doc_id": hashlib.sha256(pdf).hexdigest()[:16],
                "path": str(pdf_p.relative_to(OUT.parent.parent.parent)).replace("\\", "/"),
                "title": summ.get("title", title),
                "lang": lang,
                "source_url": summ.get("content_urls", {}).get("desktop", {}).get("page"),
                "revision": summ.get("revision"),
                "pdf_bytes": len(pdf),
                "n_wikitables": sum(t["kind"] == "wikitable" for t in tp.tables),
                "n_infobox": sum(t["kind"] == "infobox" for t in tp.tables),
                "n_images": n_img,
                "license": "CC BY-SA 4.0",
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            manifest.append(rec)
            print(
                f"{lang}/{title}: {len(pdf) // 1024} KB, "
                f"{rec['n_wikitables']} tabelle, {rec['n_infobox']} infobox, {n_img} img"
            )
            time.sleep(1.5)
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(manifest)} documenti -> {OUT / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
