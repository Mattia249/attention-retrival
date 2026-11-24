#!/usr/bin/env python
"""Scarica e valuta i PDF aziendali del corpus (documenti "difficili da parsare").

Ogni riga di un file di candidati (``data/raw/corpus/candidati/<categoria>.jsonl``) e` un URL
con i suoi metadati; il downloader:

1. rispetta ``robots.txt`` e aspetta tra due richieste allo stesso host; su 403/429 non
   insiste e non aggira il blocco (l'URL va nei rifiutati con il motivo);
2. accetta solo PDF veri (magic ``%PDF``), non cifrati, con strato di testo (le scansioni
   si scartano: l'estrazione usa il testo del PDF, docs/fasi/M0 T3);
3. misura la **difficolta` di parsing** su un campione di pagine: tabelle, grafici vettoriali,
   immagini, indice/segnalibri presenti o no, lingua;
4. salva ``data/raw/corpus/<tipo>/<doc_id>.pdf`` con ``doc_id`` = SHA-256 dei byte (primi 16
   caratteri, docs/02) e scrive ``manifest.<categoria>.jsonl`` e ``rifiutati.jsonl``.

Uso::

    python scripts/fetch_corpus.py --candidati data/raw/corpus/candidati/bilanci.jsonl
    python scripts/fetch_corpus.py --unisci      # manifest.jsonl unico, senza duplicati
    python scripts/fetch_corpus.py --rapporto    # conteggi per tipo/lingua e difficolta`

Campi di una riga di candidati: ``url``, ``tipo``, ``lingua`` (it/en), ``emittente``,
``anno`` (opz.), ``titolo`` (opz.), ``fonte`` (opz.). Il file e` riprendibile: gli URL
gia` visti (scaricati o rifiutati) non si riscaricano.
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
UA = "AttentionRetrievalCorpus/0.1 (research dataset builder)"

MAX_MB = 250
MIN_PAGINE = 6
MIN_CARATTERI_PAGINA = 150  # sotto: probabile scansione senza strato di testo
CAMPIONE_TESTO = 14
CAMPIONE_TABELLE = 6

# parole funzione per riconoscere la lingua senza dipendenze
STOPWORD = {
    "it": ["il", "lo", "la", "i", "gli", "le", "di", "del", "della", "dei", "delle", "che", "per", "con", "non", "una", "un", "sono", "nel", "nella", "alla", "anche", "come", "piu`", "più", "dal", "dalla", "al", "ai", "sul", "sulla", "tra", "fra", "e", "è"],
    "en": ["the", "of", "and", "to", "in", "is", "that", "for", "with", "as", "on", "by", "are", "this", "be", "from", "or", "an", "at", "which", "has", "have", "its", "was", "were", "not"],
    "es": ["el", "la", "los", "las", "de", "del", "que", "en", "y", "un", "una", "por", "con", "para", "es", "se", "su", "al", "lo", "como", "más"],
    "fr": ["le", "la", "les", "des", "du", "de", "et", "en", "un", "une", "pour", "que", "qui", "dans", "est", "sur", "au", "aux", "par", "avec", "pas"],
    "de": ["der", "die", "das", "und", "von", "den", "zu", "mit", "ist", "im", "dem", "für", "auf", "nicht", "ein", "eine", "sich", "als", "auch"],
}


def rileva_lingua(testo: str) -> str:
    parole = re.findall(r"[a-zà-öø-ÿ`']+", testo.lower())
    if len(parole) < 40:
        return "?"
    conta = Counter(parole)
    punti = {lg: sum(conta[w] for w in set(ws)) for lg, ws in STOPWORD.items()}
    migliore = max(punti, key=punti.get)
    return migliore if punti[migliore] >= 0.04 * len(parole) else "?"


def valuta_pdf(percorso: Path) -> dict:
    """Apre il PDF e misura strato di testo e difficolta`. Alza ValueError se da scartare."""
    import fitz  # PyMuPDF

    try:
        doc = fitz.open(percorso)
    except Exception as e:  # file corrotto
        raise ValueError(f"non apribile: {type(e).__name__}") from e
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            raise ValueError("cifrato")
        n = doc.page_count
        if n < MIN_PAGINE:
            raise ValueError(f"troppo corto ({n} pagine)")
        passo = max(1, n // CAMPIONE_TESTO)
        campione = list(range(0, n, passo))[:CAMPIONE_TESTO]
        caratteri, immagini, disegni, testo_campione = [], [], [], []
        for i in campione:
            pagina = doc[i]
            t = pagina.get_text("text") or ""
            caratteri.append(len(t))
            testo_campione.append(t)
            immagini.append(len(pagina.get_images(full=False)))
            try:
                disegni.append(len(pagina.get_cdrawings()))
            except Exception:
                disegni.append(0)
        mediana_car = statistics.median(caratteri)
        if mediana_car < MIN_CARATTERI_PAGINA:
            raise ValueError(f"senza strato di testo ({mediana_car:.0f} caratteri/pagina)")
        tabelle = []
        for i in campione[:: max(1, len(campione) // CAMPIONE_TABELLE)][:CAMPIONE_TABELLE]:
            try:
                tabelle.append(len(doc[i].find_tables().tables))
            except Exception:
                continue
        try:
            toc = len(doc.get_toc())
        except Exception:
            toc = 0
        meta = doc.metadata or {}
    k = len(campione)
    m = {
        "pagine": n,
        "caratteri_pagina": round(mediana_car),
        "immagini_pagina": round(sum(immagini) / k, 2),
        "disegni_pagina": round(sum(disegni) / k, 1),
        "tabelle_pagina": round(sum(tabelle) / len(tabelle), 2) if tabelle else None,
        "voci_indice": toc,
        "lingua_rilevata": rileva_lingua(" ".join(testo_campione)),
        "titolo_pdf": (meta.get("title") or "")[:160],
    }
    # segnali (euristica di difficolta`, non verita`): tabelle, grafica, gerarchia non dichiarata
    m["f_tabelle"] = bool((m["tabelle_pagina"] or 0) >= 0.3)
    m["f_grafica"] = bool(m["immagini_pagina"] >= 0.5 or m["disegni_pagina"] >= 40)
    m["f_senza_indice"] = bool(toc < max(3, n // 40))
    m["n_segnali"] = int(m["f_tabelle"]) + int(m["f_grafica"]) + int(m["f_senza_indice"])
    return m


class Scaricatore:
    def __init__(self, ritardo: float, tag: str) -> None:
        self.ritardo = ritardo
        self.tag = tag
        self.blocco_fitz = threading.Lock()  # PyMuPDF non e` thread-safe
        self.blocco_host: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.ultimo: dict[str, float] = {}
        self.robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self.blocco_log = threading.Lock()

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
                self.robots[host] = None  # robots non raggiungibile: si procede
        rp = self.robots[host]
        return True if rp is None else rp.can_fetch(UA, url)

    def _attendi(self, host: str) -> None:
        with self.blocco_host[host]:
            pausa = self.ritardo - (time.monotonic() - self.ultimo.get(host, 0.0))
            if pausa > 0:
                time.sleep(pausa)
            self.ultimo[host] = time.monotonic()

    def scarica(self, riga: dict) -> dict:
        import requests

        url = riga["url"]
        host = urllib.parse.urlparse(url).netloc
        if not self._robots_ok(url):
            return {**riga, "esito": "rifiutato", "motivo": "robots.txt"}
        tmp = OUT / "_tmp" / f"{self.tag}-{threading.get_ident()}.pdf"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        self._attendi(host)
        try:
            with requests.get(
                url, headers={"User-Agent": UA}, stream=True, timeout=(15, 60), allow_redirects=True
            ) as r:
                if r.status_code in (403, 429, 401):
                    return {**riga, "esito": "rifiutato", "motivo": f"HTTP {r.status_code} (non aggiro)"}
                if r.status_code != 200:
                    return {**riga, "esito": "rifiutato", "motivo": f"HTTP {r.status_code}"}
                dichiarata = int(r.headers.get("content-length") or 0)
                if dichiarata > MAX_MB * 2**20:
                    return {**riga, "esito": "rifiutato", "motivo": f"troppo grande ({dichiarata >> 20} MB)"}
                h, tot, prima = hashlib.sha256(), 0, True
                with open(tmp, "wb") as f:
                    for blocco in r.iter_content(1 << 20):
                        if prima:
                            if not blocco.lstrip()[:5].startswith(b"%PDF"):
                                return {**riga, "esito": "rifiutato", "motivo": "non e` un PDF"}
                            prima = False
                        tot += len(blocco)
                        if tot > MAX_MB * 2**20:
                            return {**riga, "esito": "rifiutato", "motivo": f"oltre {MAX_MB} MB"}
                        h.update(blocco)
                        f.write(blocco)
                url_finale = r.url
        except Exception as e:
            return {**riga, "esito": "rifiutato", "motivo": f"rete: {type(e).__name__}"}
        doc_id = h.hexdigest()[:16]
        try:
            with self.blocco_fitz:
                metriche = valuta_pdf(tmp)
        except ValueError as e:
            tmp.unlink(missing_ok=True)
            return {**riga, "esito": "rifiutato", "motivo": str(e)}
        cartella = OUT / re.sub(r"[^a-z0-9_-]", "", str(riga.get("tipo", "altro")).lower())
        cartella.mkdir(parents=True, exist_ok=True)
        dest = cartella / f"{doc_id}.pdf"
        if dest.exists():
            tmp.unlink(missing_ok=True)
            return {**riga, "esito": "rifiutato", "motivo": f"duplicato di {doc_id}"}
        tmp.replace(dest)
        return {
            **riga,
            "esito": "ok",
            "doc_id": doc_id,
            "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "url_finale": url_finale,
            "pdf_bytes": tot,
            "scaricato": datetime.now(UTC).isoformat(timespec="seconds"),
            **metriche,
        }


def leggi_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def url_visti() -> set[str]:
    visti: set[str] = set()
    for p in OUT.glob("manifest*.jsonl"):
        visti |= {r.get("url") for r in leggi_jsonl(p)}
    visti |= {r.get("url") for r in leggi_jsonl(OUT / "rifiutati.jsonl")}
    return visti


def cmd_scarica(a: argparse.Namespace) -> int:
    candidati_file = Path(a.candidati)
    categoria = candidati_file.stem
    OUT.mkdir(parents=True, exist_ok=True)
    righe = [r for r in leggi_jsonl(candidati_file) if r.get("url")]
    visti = url_visti()
    # dedup interno per URL, poi si salta quanto e` gia` stato visto
    unici = {r["url"]: r for r in righe if r["url"] not in visti}
    da_fare = list(unici.values())
    print(f"[{categoria}] {len(righe)} candidati, {len(da_fare)} nuovi", flush=True)
    s = Scaricatore(a.ritardo, categoria)
    manifest = OUT / f"manifest.{categoria}.jsonl"
    ok = no = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for esito in ex.map(s.scarica, da_fare):
            with s.blocco_log:
                if esito["esito"] == "ok":
                    ok += 1
                    with open(manifest, "a", encoding="utf-8") as f:
                        f.write(json.dumps(esito, ensure_ascii=False) + "\n")
                    print(
                        f"  ok  {esito['emittente'][:22]:22} {esito['pagine']:4}p "
                        f"seg={esito['n_segnali']} {esito['lingua_rilevata']} {esito['url'][:70]}",
                        flush=True,
                    )
                else:
                    no += 1
                    with open(OUT / "rifiutati.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(esito, ensure_ascii=False) + "\n")
                    print(f"  --  {esito.get('motivo')}: {esito['url'][:80]}", flush=True)
    print(f"[{categoria}] scaricati {ok}, rifiutati {no}")
    return 0


def cmd_unisci(_: argparse.Namespace) -> int:
    viste: dict[str, dict] = {}
    for p in sorted(OUT.glob("manifest.*.jsonl")):
        for r in leggi_jsonl(p):
            viste.setdefault(r["doc_id"], r)
    righe = sorted(viste.values(), key=lambda r: (r["tipo"], r["emittente"], r["doc_id"]))
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), encoding="utf-8"
    )
    print(f"manifest.jsonl: {len(righe)} documenti unici")
    return 0


def cmd_rapporto(_: argparse.Namespace) -> int:
    righe = leggi_jsonl(OUT / "manifest.jsonl") or [
        r for p in sorted(OUT.glob("manifest.*.jsonl")) for r in leggi_jsonl(p)
    ]
    if not righe:
        print("nessun documento")
        return 1
    print(f"{len(righe)} documenti, {sum(r['pagine'] for r in righe):,} pagine "
          f"(~{sum(r['pagine'] for r in righe) * 1290 / 1e6:.1f}M token), "
          f"{sum(r['pdf_bytes'] for r in righe) / 2**30:.2f} GiB")
    per = defaultdict(list)
    for r in righe:
        per[(r["tipo"], r.get("lingua_rilevata", "?"))].append(r)
    print("\ntipo / lingua              doc   pagine  tab/pag  graf   senza-indice  segnali>=2")
    for (t, lg), rs in sorted(per.items()):
        tab = [r["tabelle_pagina"] for r in rs if r.get("tabelle_pagina") is not None]
        print(
            f"{t[:18]:18} {lg:3}  {len(rs):6} {sum(r['pagine'] for r in rs):8} "
            f"{(sum(tab) / len(tab) if tab else 0):7.2f} "
            f"{sum(r['f_grafica'] for r in rs) / len(rs):6.0%} "
            f"{sum(r['f_senza_indice'] for r in rs) / len(rs):10.0%} "
            f"{sum(r['n_segnali'] >= 2 for r in rs) / len(rs):10.0%}"
        )
    emittenti = Counter(r["emittente"] for r in righe)
    print(f"\nemittenti distinti: {len(emittenti)}; i piu` frequenti: {emittenti.most_common(6)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--candidati", help="file jsonl di candidati da scaricare")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ritardo", type=float, default=2.0, help="secondi tra due richieste allo stesso host")
    p.add_argument("--unisci", action="store_true")
    p.add_argument("--rapporto", action="store_true")
    a = p.parse_args(argv)
    if a.unisci:
        return cmd_unisci(a)
    if a.rapporto:
        return cmd_rapporto(a)
    if a.candidati:
        return cmd_scarica(a)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
