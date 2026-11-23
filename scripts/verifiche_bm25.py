#!/usr/bin/env python
"""V9: ``bm25s`` con stemming italiano (docs/fasi/M0-fondamenta.md).

Accettazione: *"indice di 1.000 blocchi; 'rimborsi' trova 'rimborso'"*.

Due prove, entrambe su 1.000 blocchi reali presi da ``data/extracted``
(M0-S1-T3), con e senza stemmer italiano (PyStemmer):

* **V9a** (quella documentata): ai 1.000 blocchi si aggiunge un blocco con
  ``rimborso`` al singolare; la query ``rimborsi`` lo deve trovare con lo stemmer.
* **V9b** (prova sui dati del corpus): una coppia flesso/lemma che esiste davvero
  nel corpus (per es. ``pianeti`` → ``pianeta``); si registra il gain in posizione.

Uso::

    python scripts/verifiche_bm25.py
    python scripts/verifiche_bm25.py --blocchi 2000 --stemmer italian
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MARCATORE = "<!-- verifiche-bm25 -->"
BLOCCO_INIETTATO = "Rimborso delle spese di trasferta non ancora riscosso dall'ente"
COPPIA_DOCUMENTATA = ("rimborsi", "rimborso")
CANDIDATE = [
    ("pianeti", "pianeta"),
    ("satelliti", "satellite"),
    ("orbite", "orbita"),
    ("temperature", "temperatura"),
    ("atmosfere", "atmosfera"),
    ("lune", "luna"),
]
_PAROLA = re.compile(r"(?u)\b\w\w+\b")


def blocchi_dal_corpus(estrazioni: Path, limite: int) -> list[str]:
    """Testi dei blocchi (dai ``blocks.parquet`` + ``text.txt`` di ogni documento)."""
    import pyarrow.parquet as pq

    out: list[str] = []
    for cartella in sorted(estrazioni.iterdir()):
        file_testo, file_blocchi = cartella / "text.txt", cartella / "blocks.parquet"
        if not (file_testo.is_file() and file_blocchi.is_file()):
            continue
        testo = file_testo.read_text("utf-8")
        tabella = pq.read_table(file_blocchi, columns=["type", "char_start", "char_end"])
        tipi = tabella.column("type").to_pylist()
        inizi = tabella.column("char_start").to_pylist()
        fini = tabella.column("char_end").to_pylist()
        for tipo, i, j in zip(tipi, inizi, fini, strict=True):
            if tipo in ("figure", "table") or i < 0:
                continue
            frammento = testo[i:j].strip()
            if len(frammento) >= 40:
                out.append(frammento)
                if len(out) >= limite:
                    return out
    return out


def indice_bm25(bm25s, blocchi: list[str], stemmer, stopwords: str):
    def codifica(elenco, stemmer=stemmer):
        return bm25s.tokenize(
            elenco,
            stopwords=stopwords,
            stemmer=stemmer,
            lower=True,
            return_ids=False,
            show_progress=False,
        )

    indice = bm25s.BM25()
    indice.index(codifica(blocchi), show_progress=False)
    return indice, codifica


def cerca(bm25s, indice, codifica, query: str, blocchi: list[str], k: int = 10):
    documenti, punteggi = indice.retrieve(
        codifica([query]), corpus=blocchi, k=k, show_progress=False, return_as="tuple"
    )
    return [str(d) for d in documenti[0]], [float(p) for p in punteggi[0]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--estrazioni", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--blocchi", type=int, default=1000)
    p.add_argument("--stemmer", default="italian", help="'none' per disattivare lo stemmer")
    p.add_argument("--stopwords", default="italian")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    import bm25s

    blocchi = blocchi_dal_corpus(Path(a.estrazioni), a.blocchi - 1)
    if not blocchi:
        print(f"nessun blocco in {a.estrazioni}: esegui prima scripts/extract_corpus.py", file=sys.stderr)
        return 2
    blocchi.append(BLOCCO_INIETTATO)

    stemmer = None
    if a.stemmer and a.stemmer.lower() not in ("none", "off"):
        import Stemmer

        stemmer = Stemmer.Stemmer(a.stemmer)

    prova: dict[str, dict] = {}
    per_con_stemmer = {"con stemmer": stemmer, "senza stemmer": None}
    for nome, usa in per_con_stemmer.items():
        indice, codifica = indice_bm25(bm25s, blocchi, usa, a.stopwords)

        colpi, punteggi = cerca(bm25s, indice, codifica, COPPIA_DOCUMENTATA[0], blocchi)
        posizione = next(
            (
                i
                for i, testo in enumerate(colpi)
                if re.search(rf"\b{COPPIA_DOCUMENTATA[1]}\w*", testo, re.IGNORECASE)
            ),
            None,
        )
        v9a = {
            "query": COPPIA_DOCUMENTATA[0],
            "cerca": COPPIA_DOCUMENTATA[1],
            "blocchi_indicizzati": len(blocchi),
            "colpisce": posizione is not None,
            "posizione": posizione,
            "punteggio_massimo": round(max(punteggi), 3) if punteggi else 0.0,
        }

        v9b = {"candidati:": []}
        for query, target in CANDIDATE:
            presenti = [testo for testo in blocchi if re.search(rf"\b{target}\b", testo)]
            assenti = not any(re.search(rf"\b{query}\b", testo) for testo in blocchi)
            if not presenti or not assenti:
                continue
            colpi, _punteggi = cerca(bm25s, indice, codifica, query, blocchi)
            pos = next((i for i, testo in enumerate(colpi) if re.search(rf"\b{target}\b", testo)), None)
            v9b = {"query": query, "target": target, "posizionamento": pos, "blocchi_con_target": len(presenti)}
            break
        v9b.setdefault("posizionamento", None)
        prova[nome] = {"V9a": v9a, "V9b": v9b}

    con = prova["con stemmer"]["V9a"]
    senza = prova["senza stemmer"]["V9a"]
    esito_stemmer_attivo = con["colpisce"] and stemmer is not None
    esito = (
        f"'{COPPIA_DOCUMENTATA[0]}' trova il blocco con '{COPPIA_DOCUMENTATA[1]}': "
        f"con stemmer pos. {con['posizione']}, senza stemmer pos. {senza['posizione']} "
        f"({con['blocchi_indicizzati']} blocchi indicizzati)"
    )
    record = {
        "verifica": "V9",
        "titolo": "bm25s con stemming italiano",
        "bm25s": bm25s.__version__,
        "stemmer": a.stemmer,
        "stopwords": a.stopwords,
        "coppia_documentata": list(COPPIA_DOCUMENTATA),
        "blocco_iniettato": BLOCCO_INIETTATO,
        "per_stemmer": prova,
        "esito": esito,
        "stato": "CHIUSA" if esito_stemmer_attivo else "APERTA",
        "cosa_si_usa_al_posto": "bm25s senza stemmer: le flessioni italiane non collidono",
        "nota": (
            "i 1.000 blocchi sono blocchi reali del corpus (blocks.parquet); uno solo e` "
            "iniettato per la coppia documentata rimborsi/rimborso, che il corpus di "
            "astronomia non contiene"
        ),
    }

    import new_run

    run_dir = new_run.create_run("verifiche", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "bm25.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", "utf-8")

    righe = [
        MARCATORE,
        "",
        "## V9 (bm25s + stemming italiano)",
        "",
        f"- comando: `python scripts/verifiche_bm25.py --blocchi {a.blocchi}`",
        f"- bm25s `{bm25s.__version__}` + Stemmer(`{a.stemmer}`), stopwords `{a.stopwords}`",
        f"- blocchi indicizzati: **{con['blocchi_indicizzati']}** (reali da `{a.estrazioni}`, "
        f"1 iniettato: `{BLOCCO_INIETTATO}`)",
        f"- **V9a** query `{COPPIA_DOCUMENTATA[0]}` → blocco con `{COPPIA_DOCUMENTATA[1]}`: "
        f"con stemmer **posizione {con['posizione']}**, senza stemmer posizione {senza['posizione']}",
        f"- **V9b** (coppia reale del corpus): query `{prova['con stemmer']['V9b'].get('query')}` → "
        f"`{prova['con stemmer']['V9b'].get('target')}` posizionamento "
        f"{prova['con stemmer']['V9b'].get('posizionamento')} con stemmer, "
        f"{prova['senza stemmer']['V9b'].get('posizionamento')} senza",
        f"- esito: {esito}",
        f"- stato: **{record['stato']}** | cosa si usa al posto: {record['cosa_si_usa_al_posto']}",
        "",
    ]
    report = run_dir / "REPORT.md"
    testo = report.read_text("utf-8") if report.is_file() else "# Verifiche M0\n"
    if MARCATORE in testo:
        inizio = testo.index(MARCATORE)
        resto = testo[inizio:]
        tag = resto.find("## ", len(MARCATORE))
        fine = inizio + len(MARCATORE) + tag if tag > 0 else len(testo)
        testo = testo[:inizio] + "\n".join(righe) + "\n" + testo[fine:]
    else:
        testo = testo.rstrip() + "\n\n" + "\n".join(righe) + "\n"
    report.write_text(testo, encoding="utf-8")

    print(esito)
    print(f"stato: {record['stato']} | report: {report}")
    return 0 if record["stato"] == "CHIUSA" else 1


if __name__ == "__main__":
    raise SystemExit(main())
