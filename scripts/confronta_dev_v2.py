"""Confronto APPAIATO fra due sistemi sul dev v2 (stesse domande, bootstrap per documento; solo CPU).

Ogni sistema e' una sorgente ``tipo:percorso[:extra]``:

  dump:<nome-dump>[:lista]       ``runs/2026-11-26-<nome-dump>/candidati.jsonl`` (lista RRF di produzione,
                                 oppure ``head`` / ``bm25``); copertura con ``applica_budget`` come in
                                 ``valuta_dev_v2.py``
  rag:<cartella>:<sistema>       ``<cartella>/per_question.jsonl`` di ``baseline_rag.py`` (es.
                                 ``runs/2026-11-26-baseline-p4dev1:chunk_rag_ibrido``)

Insieme di domande: valide in regime ``grande`` (``valide.jsonl`` con ``valida_in_basi``), a singolo salto,
presenti in entrambi i sistemi. Metriche a 2K (e 12K): recall (copertura >= 50%), copertura media, quota con
copertura >= 90%. Differenza B - A con IC 95% (ricampionamento dei documenti, 2000 volte, seed 0), totale e per
fetta (tipo, lingua, terzile di sovrapposizione).

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/confronta_dev_v2.py \\
      --a dump:dump-p4dev1-w32k --b rag:runs/2026-11-26-baseline-p4dev1:chunk_rag_ibrido \\
      --domande data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valide data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-confronto-nostro-vs-ibrido
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "src"))

from ar.train import eval_rapida as E  # noqa: E402
from ar.train import hidden as H  # noqa: E402

BUDGETS = {"2K": 2048, "12K": 12288}


def _leggi(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _da_dump(spec: str, hidden_dir: Path, domande: dict[str, dict]) -> dict[str, dict[str, float]]:
    parti = spec.split(":")
    nome = parti[1]
    lista = parti[2] if len(parti) > 2 else "rrf"
    cart = RADICE / "runs" / (nome if nome.startswith("20") else f"2026-11-26-{nome}")
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    corpus = SimpleNamespace(
        limiti=np.array(meta["limiti"], dtype=np.int64),
        offsets=[H.leggi_offsets(hidden_dir, d) for d in meta["doc_ids"]],
    )
    idx = {d: i for i, d in enumerate(meta["doc_ids"])}
    out: dict[str, dict[str, float]] = {}
    for r in _leggi(cart / "candidati.jsonl"):
        q = domande.get(r["qid"])
        if q is None:
            continue
        fin = [tuple(x[:4]) for x in r[lista]]
        span = [tuple(q["answer_char_spans"][0])]
        out[r["qid"]] = {
            n: E.copertura_oro(E.applica_budget(fin, b), corpus, idx[q["doc_id"]], span)
            for n, b in BUDGETS.items()
        }
    return out


def _da_rag(spec: str) -> dict[str, dict[str, float]]:
    _, cart, sistema = spec.split(":", 2)
    out = {}
    for r in _leggi(Path(cart) / "per_question.jsonl"):
        if r["sistema"] == sistema:
            out[r["qid"]] = {n: float(r[f"copertura@{n}"]) for n in BUDGETS}
    return out


def _carica(spec: str, hidden_dir: Path, domande: dict) -> dict[str, dict[str, float]]:
    if spec.startswith("dump:"):
        return _da_dump(spec, hidden_dir, domande)
    if spec.startswith("rag:"):
        return _da_rag(spec)
    raise SystemExit(f"sorgente sconosciuta: {spec}")


def _ic_diff(d: np.ndarray, doc: np.ndarray, n_boot: int = 2000, seed: int = 0):
    ud, inv = np.unique(doc, return_inverse=True)
    somma = np.bincount(inv, weights=d, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(ud), size=(n_boot, len(ud)))
    m = somma[idx].sum(1) / n[idx].sum(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--domande", required=True)
    p.add_argument("--valide", required=True)
    p.add_argument("--base", default="dev-grande-0000", help="base in cui la domanda deve essere valida")
    p.add_argument("--hidden-dir", default=str(RADICE / "data" / "hidden" / "qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    domande = {r["qid"]: r for r in _leggi(Path(a.domande))}
    valide = {
        r["qid"]
        for r in _leggi(Path(a.valide))
        if (r.get("valida_in_basi") or {}).get(a.base) is True and r["qid"] in domande
    }
    ca = _carica(a.a, Path(a.hidden_dir), domande)
    cb = _carica(a.b, Path(a.hidden_dir), domande)
    qids = sorted(valide & set(ca) & set(cb))
    sov = np.array([domande[q]["sovrapposizione_lessicale"] for q in domande])
    t1, t2 = np.quantile(sov, [1 / 3, 2 / 3])
    fette = {
        "tutte": lambda q: True,
        "puntuale": lambda q: q["type"] == "puntuale",
        "tabella": lambda q: q["type"] == "tabella",
        "it": lambda q: q["lingua"] == "it",
        "en": lambda q: q["lingua"] == "en",
        "sov_bassa": lambda q: q["sovrapposizione_lessicale"] <= t1,
        "sov_media": lambda q: t1 < q["sovrapposizione_lessicale"] <= t2,
        "sov_alta": lambda q: q["sovrapposizione_lessicale"] > t2,
    }
    metriche = {
        "recall": lambda c: float(c >= E.SOGLIA_COPERTURA),
        "copertura": lambda c: float(c),
        "q90": lambda c: float(c >= 0.9),
    }
    print(f"A = {a.a}\nB = {a.b}\ndomande in comune valide: {len(qids)}  (B - A, punti; IC 95% per documento)\n")
    ris: dict = {"a": a.a, "b": a.b, "n": len(qids), "fette": {}}
    for nome_f, filtro in fette.items():
        sel = [q for q in qids if filtro(domande[q])]
        if not sel:
            continue
        doc = np.array([hash(domande[q]["doc_id"]) for q in sel])
        riga = {"n": len(sel)}
        testo = f"{nome_f:10s} n={len(sel):4d} "
        for b in BUDGETS:
            for m, f in metriche.items():
                if b == "12K" and m != "recall":
                    continue
                va = np.array([f(ca[q][b]) for q in sel])
                vb = np.array([f(cb[q][b]) for q in sel])
                d, lo, hi = _ic_diff(vb - va, doc)
                riga[f"{m}@{b}"] = {"A": float(va.mean()), "B": float(vb.mean()), "diff": d, "lo": lo, "hi": hi}
                testo += f"| {m}@{b} A {100 * va.mean():5.1f} B {100 * vb.mean():5.1f} d {100 * d:+5.1f} [{100 * lo:+5.1f};{100 * hi:+5.1f}] "
        ris["fette"][nome_f] = riga
        print(testo)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "risultati.json").write_text(json.dumps(ris, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
