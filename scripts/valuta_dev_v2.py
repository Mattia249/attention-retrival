"""Recall del sistema sul dev v2 per regime di base, solo sulle domande valide (solo CPU, nessun torch).

Legge il dump ``runs/<data>-<dump>/candidati.jsonl`` (lista RRF di produzione per domanda) e
``valide.jsonl`` di ``valida_v2.py``. Per ogni coppia (domanda, base) valida:

  * regime ``grande``: la lista RRF intera (base = tutto lo split, come il dump);
  * regimi ``tipica`` / ``difficile``: la stessa lista RRF *filtrata* ai documenti della base
    (approssimazione: il dump e' calcolato su tutto lo split; head, BM25 e prior non sono ricalcolati
    sulla sola base, quindi il numero e' una stima prudente per la lista ma ottimistica per il prior,
    che con meno documenti sceglie meglio il documento).

Metriche per budget 1K..12K: recall (copertura del primo span oro >= 50%), copertura media,
quota di domande con copertura >= 90%. Intervalli di bootstrap a cluster per documento (seed 0).
Fette: tipo, lingua, terzile di sovrapposizione lessicale.

Uso:
  .venv/Scripts/python.exe -X utf8 scripts/valuta_dev_v2.py --dump dump-p4dev1-w32k \\
      --domande data/synth-v2/dev-p4-luna-dev1/dev1-singolo-salto.jsonl \\
      --valide data/synth-v2/dev-p4-valida-dev1/valide.jsonl --out runs/2026-11-27-valuta-dev1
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

BUDGETS = (1024, 2048, 4096, 8192, 12288)
NOMI = [E._nome_budget(b) for b in BUDGETS]


def _corpus_minimo(meta: dict, hidden_dir: Path):
    """Solo ``limiti`` e ``offsets`` (basta a ``copertura_oro``): niente hidden, niente testi."""
    return SimpleNamespace(
        limiti=np.array(meta["limiti"], dtype=np.int64),
        offsets=[H.leggi_offsets(hidden_dir, d) for d in meta["doc_ids"]],
        doc_ids=meta["doc_ids"],
    )


def _ic(v: np.ndarray, doc: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Media e IC 95% con ricampionamento dei documenti (cluster)."""
    if len(v) == 0:
        return None
    ud, inv = np.unique(doc, return_inverse=True)
    somma = np.bincount(inv, weights=v, minlength=len(ud))
    n = np.bincount(inv, minlength=len(ud)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ud), size=(n_boot, len(ud)))
    m = somma[idx].sum(1) / n[idx].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _fmt(x) -> str:
    return "      -        " if x is None else f"{100 * x[0]:5.1f} [{100 * x[1]:4.1f};{100 * x[2]:4.1f}]"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dump", required=True)
    p.add_argument("--data-run", default="2026-11-26")
    p.add_argument("--domande", required=True)
    p.add_argument("--valide", required=True)
    p.add_argument("--basi", default=str(RADICE / "data" / "synth-v2" / "basi.json"))
    p.add_argument("--split", default="dev")
    p.add_argument("--hidden-dir", default=str(RADICE / "data" / "hidden" / "qwen3.5-0.8b-L12-w32k"))
    p.add_argument("--lista", default="rrf", choices=("rrf", "head", "bm25"), help="lista del dump da valutare")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    cart = RADICE / "runs" / f"{args.data_run}-{args.dump}"
    meta = json.loads((cart / "meta.json").read_text(encoding="utf-8"))
    corpus = _corpus_minimo(meta, Path(args.hidden_dir))
    doc_idx = {d: i for i, d in enumerate(meta["doc_ids"])}

    domande = {}
    for r in map(json.loads, Path(args.domande).read_text(encoding="utf-8").splitlines()):
        domande[r["qid"]] = r
    valide = {}
    for r in map(json.loads, Path(args.valide).read_text(encoding="utf-8").splitlines()):
        valide[r["qid"]] = r
    basi = {b["id"]: b for b in json.loads(Path(args.basi).read_text(encoding="utf-8"))["per_split"][args.split]}

    # sovrapposizione: terzili su tutte le domande del dump
    sov = np.array([domande[q]["sovrapposizione_lessicale"] for q in domande])
    t1, t2 = np.quantile(sov, [1 / 3, 2 / 3])

    # --- metriche per (domanda, filtro) -------------------------------------------------------
    def metriche(riga: dict, q: dict, ammessi: set[int] | None) -> dict:
        lista = [tuple(x[:4]) for x in riga[args.lista]]
        if ammessi is not None:
            lista = [x for x in lista if x[0] in ammessi]
        di = doc_idx[q["doc_id"]]
        span = [tuple(q["answer_char_spans"][0])]
        out = {}
        for b, nome in zip(BUDGETS, NOMI):
            iv = E.applica_budget(lista, b)
            out[nome] = E.copertura_oro(iv, corpus, di, span)
        return out

    righe = {}
    for r in map(json.loads, (cart / "candidati.jsonl").read_text(encoding="utf-8").splitlines()):
        righe[r["qid"]] = r

    prima = {}  # (qid, base) -> metriche, e flag
    registro = []
    for qid, r in righe.items():
        q = domande[qid]
        v = valide.get(qid)
        vb = (v or {}).get("valida_in_basi") or {}
        # grande: sempre disponibile, anche per le non valide (riga "tutte")
        m_all = metriche(r, q, None)
        registro.append(dict(qid=qid, regime="grande_tutte", base="grande", doc=q["doc_id"], q=q, cov=m_all))
        if v is None:
            continue
        for bid, val in vb.items():
            b = basi[bid]
            ammessi = None if b["regime"] == "grande" else {doc_idx[d] for d in b["doc_ids"] if d in doc_idx}
            m = m_all if ammessi is None else metriche(r, q, ammessi)
            reg = b["regime"]
            registro.append(dict(
                qid=qid, regime=reg, base=bid, doc=q["doc_id"], q=q, cov=m,
                valida=(True if val is True else False if val is False else None),
            ))

    def fetta(q: dict, tipo: str):
        return {
            "puntuale": q["type"] == "puntuale", "tabella": q["type"] == "tabella",
            "it": q["lingua"] == "it", "en": q["lingua"] == "en",
            "sov_bassa": q["sovrapposizione_lessicale"] <= t1,
            "sov_media": t1 < q["sovrapposizione_lessicale"] <= t2,
            "sov_alta": q["sovrapposizione_lessicale"] > t2,
        }[tipo]

    fette = ["tutte", "puntuale", "tabella", "it", "en", "sov_bassa", "sov_media", "sov_alta"]

    def riga_tab(sel: list[dict]):
        if not sel:
            return None
        doc = np.array([hash(s["doc"]) for s in sel])
        out = {"n": len(sel), "n_domande": len({s["qid"] for s in sel})}
        for nome in NOMI:
            c = np.array([s["cov"][nome] for s in sel])
            out[f"recall@{nome}"] = _ic((c >= E.SOGLIA_COPERTURA).astype(float), doc)
            out[f"cop@{nome}"] = _ic(c, doc)
            out[f"q90@{nome}"] = _ic((c >= 0.9).astype(float), doc)
        return out

    risultati = {}
    insiemi = {
        "grande, tutte le domande (non validate)": [r for r in registro if r["regime"] == "grande_tutte"],
        "grande, valide": [r for r in registro if r["regime"] == "grande" and r["valida"] is True],
        "tipica, valide": [r for r in registro if r["regime"] == "tipica" and r["valida"] is True],
        "difficile, valide": [r for r in registro if r["regime"] == "difficile" and r["valida"] is True],
        "tipica, tutte (non validate)": [r for r in registro if r["regime"] == "tipica"],
        "difficile, tutte (non validate)": [r for r in registro if r["regime"] == "difficile"],
    }
    for nome, sel in insiemi.items():
        risultati[nome] = {}
        print(f"\n== {nome}: {len(sel)} coppie ==")
        print(f"{'fetta':10s} {'n':>5s}  " + "  ".join(f"{'rec@' + k:>16s}" for k in ("1K", "2K", "12K")) + f"  {'cop@2K':>16s}  {'>=90%@2K':>16s}")
        for f in fette:
            s = sel if f == "tutte" else [x for x in sel if fetta(x["q"], f)]
            t = riga_tab(s)
            risultati[nome][f] = t
            if t is None:
                continue
            print(f"{f:10s} {t['n']:5d}  " + "  ".join(_fmt(t[f'recall@{k}']) for k in ("1K", "2K", "12K")) + f"  {_fmt(t['cop@2K'])}  {_fmt(t['q90@2K'])}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "risultati.json").write_text(json.dumps(risultati, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nscritto", out / "risultati.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
