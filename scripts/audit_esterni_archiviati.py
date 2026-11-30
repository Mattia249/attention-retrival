"""Ricalcolo appaiato degli esiti esterni archiviati, senza interrogare un nuovo sistema."""

import json

import numpy as np

from sonda6_comune import RADICE, bootstrap_cluster

RUNS = RADICE / "runs"
OUT = RUNS / "2026-11-28-audit-studente"
STORICI = {
    "cuad": "g1-cuad-full",
    "contractnli": "g1-contractnli-full",
    "maud": "g1-maud-full",
    "privacy_qa": "g1-privacy-qa",
    "qasper": "qasper-prima",
}


def leggi(nome):
    cartella = RUNS / ("2026-11-26-esterno-" + nome)
    meta = json.loads((cartella / "summary.json").read_text("utf8"))
    assert not meta["errori"] and meta["g1"] and not meta["prior_oracolo"]
    with (cartella / "per_question.jsonl").open(encoding="utf8") as f:
        rows = [r for r in map(json.loads, f) if r["sistema"] == "rrf_prior_g1"]
    per_qid = {r["qid"]: r for r in rows}
    assert len(per_qid) == len(rows) == meta["n_domande"]
    media = np.mean([r["recall@2K"] for r in rows])
    assert np.isclose(media, meta["sistemi"]["rrf_prior_g1"]["recall@2K"])
    return per_qid


def main():
    riepilogo = {}
    for fonte, nome in STORICI.items():
        runs = {
            ck: leggi(run)
            for ck, run in (
                ("vecchio", nome),
                ("caldo", "dopo-caldo-" + fonte),
                ("freddo", "dopo-freddo-" + fonte),
            )
        }
        qids = sorted(runs["vecchio"])
        assert all(set(r) == set(qids) for r in runs.values())
        docs = [runs["vecchio"][q]["doc_id"] for q in qids]
        risultati = {}
        for ck, run in runs.items():
            rows = [run[q] for q in qids]
            assert [r["doc_id"] for r in rows] == docs
            attuale = np.array([r["recall@2K"] for r in rows])
            base = np.array([runs["vecchio"][q]["recall@2K"] for q in qids])
            risultati[ck] = {
                "n": len(rows),
                "documenti": len(set(docs)),
                "recall_2k": float(attuale.mean()),
                "delta": bootstrap_cluster(attuale - base, docs),
                "guadagni": int(sum(attuale > base)),
                "perdite": int(sum(attuale < base)),
                "recall_12k": float(np.mean([r["recall@12K"] for r in rows])),
                "zero_caratteri_12k": sum(r["copertura@12K"] == 0 for r in rows),
            }
        riepilogo[fonte] = risultati
    (OUT / "esterni_appaiati.json").write_text(json.dumps(riepilogo, indent=2), encoding="utf8")
    for fonte, ris in riepilogo.items():
        print(fonte, json.dumps(ris["caldo"]), "zero vecchio", ris["vecchio"]["zero_caratteri_12k"])


if __name__ == "__main__":
    main()
