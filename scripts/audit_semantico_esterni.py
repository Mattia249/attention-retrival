"""Confronto appaiato della configurazione congelata con G1, per sorgente."""

from __future__ import annotations

import argparse
import json

import numpy as np

from audit_esterni_archiviati import OUT, STORICI, leggi
from sonda6_comune import bootstrap_cluster

SISTEMI = ("rrf_prior_g1", "semantico", "mix_semantico_g1")
METRICHE = (
    "recall_token_primo@2K",
    "recall_token_ogni_span@2K",
    "pool128_token_primo",
    "recall_token_primo@12K",
    "recall@2K",
)


def confronta(sorgente, cartella):
    metas = json.loads((cartella / "summary.json").read_text("utf8"))
    assert metas["sorgente"] == sorgente and metas["semantico"] and metas["g1"]
    assert not metas["errori"] and not metas["prior_oracolo"]
    archivio = leggi(STORICI[sorgente])
    gruppi = {s: {} for s in SISTEMI}
    with (cartella / "per_question.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads, f):
            righe = gruppi.get(r["sistema"])
            if righe is not None:
                assert r["qid"] not in righe
                righe[r["qid"]] = r
    assert metas["n_domande"] == len(archivio)
    assert all(set(r) == set(archivio) for r in gruppi.values())
    qids = sorted(archivio)
    doc = [archivio[q]["doc_id"] for q in qids]
    base = SISTEMI[0]
    out = {
        "n": len(qids),
        "documenti": len(set(doc)),
        "corpus_token": metas["n_token_corpus"],
        "tempi": metas["tempi_s"],
    }
    for metrica in METRICHE:
        score = {}
        for sistema, righe in gruppi.items():
            assert [righe[q]["doc_id"] for q in qids] == doc
            score[sistema] = np.array([righe[q][metrica] for q in qids], float)
        delta = score[SISTEMI[-1]] - score[base]
        out[metrica] = {
            "base": float(score[base].mean()),
            "semantico": float(score[SISTEMI[1]].mean()),
            "mix": float(score[SISTEMI[2]].mean()),
            "delta_ic95": bootstrap_cluster(delta, doc),
            "guadagni": int(np.count_nonzero(delta > 0)),
            "perdite": int(np.count_nonzero(delta < 0)),
        }
    copertura = [gruppi[base][q]["copertura@2K"] for q in qids]
    differenze = [
        abs(x - archivio[q]["copertura@2K"]) for x, q in zip(copertura, qids, strict=True)
    ]
    out["riproduzione_archivio"] = {
        "n_coperture_diverse": int(np.count_nonzero(np.array(differenze) > 1e-9)),
        "scarto_massimo_copertura": max(differenze),
        "n_classificazioni_diverse": sum(
            gruppi[base][q]["recall@2K"] != archivio[q]["recall@2K"] for q in qids
        ),
    }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parziale", action="store_true")
    a = p.parse_args()
    risultati = {}
    for sorgente in STORICI:
        cartella = OUT / f"esterno-{sorgente}"
        if a.parziale and not (cartella / "summary.json").is_file():
            continue
        r = confronta(sorgente, cartella)
        risultati[sorgente] = r
        print(
            sorgente,
            r["recall_token_primo@2K"],
            r["pool128_token_primo"],
            r["riproduzione_archivio"],
        )
    if not a.parziale:
        (OUT / "semantico_esterni_appaiati.json").write_text(
            json.dumps(risultati, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    main()
