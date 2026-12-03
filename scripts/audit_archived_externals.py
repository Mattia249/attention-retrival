"""Paired recomputation of archived external evaluation runs (no new model runs)."""

from __future__ import annotations

import json

import numpy as np

from probe6_common import ROOT, cluster_bootstrap

RUNS = ROOT / "runs"
OUT = RUNS / "2026-11-28-audit-studente"
ARCHIVED = {
    "cuad": "g1-cuad-full",
    "contractnli": "g1-contractnli-full",
    "maud": "g1-maud-full",
    "privacy_qa": "g1-privacy-qa",
    "qasper": "qasper-prima",
}


def read_archived(name: str) -> dict:
    run_dir = RUNS / ("2026-11-26-esterno-" + name)
    meta = json.loads((run_dir / "summary.json").read_text("utf8"))
    errors = meta.get("errors") if "errors" in meta else meta["errori"]
    prior_oracle = meta.get("prior_oracle") if "prior_oracle" in meta else meta["prior_oracolo"]
    assert not errors and meta["g1"] and not prior_oracle
    with (run_dir / "per_question.jsonl").open(encoding="utf8") as f:
        rows = [
            r for r in map(json.loads, f) if (r.get("system") or r.get("sistema")) == "rrf_prior_g1"
        ]
    per_qid = {r["qid"]: r for r in rows}
    n_q = meta["n_questions"] if "n_questions" in meta else meta["n_domande"]
    assert len(per_qid) == len(rows) == n_q
    mean = np.mean([r["recall@2K"] for r in rows])
    systems = meta.get("systems") or meta["sistemi"]
    assert np.isclose(mean, systems["rrf_prior_g1"]["recall@2K"])
    return per_qid


def main() -> None:
    summary = {}
    for source, name in ARCHIVED.items():
        runs = {
            ck: read_archived(run)
            for ck, run in (
                ("vecchio", name),
                ("caldo", "dopo-caldo-" + source),
                ("freddo", "dopo-freddo-" + source),
            )
        }
        qids = sorted(runs["vecchio"])
        assert all(set(r) == set(qids) for r in runs.values())
        docs = [runs["vecchio"][q]["doc_id"] for q in qids]
        results = {}
        for ck, run in runs.items():
            rows = [run[q] for q in qids]
            assert [r["doc_id"] for r in rows] == docs
            current = np.array([r["recall@2K"] for r in rows])
            base = np.array([runs["vecchio"][q]["recall@2K"] for q in qids])
            cov_key = "coverage@12K" if "coverage@12K" in rows[0] else "copertura@12K"
            results[ck] = {
                "n": len(rows),
                "docs": len(set(docs)),
                "recall_2k": float(current.mean()),
                "delta": cluster_bootstrap(current - base, docs),
                "gains": int(sum(current > base)),
                "losses": int(sum(current < base)),
                "recall_12k": float(np.mean([r["recall@12K"] for r in rows])),
                "zero_chars_12k": sum(r[cov_key] == 0 for r in rows),
            }
        summary[source] = results
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paired_externals.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    for source, res in summary.items():
        print(source, json.dumps(res["caldo"]), "zero vecchio", res["vecchio"]["zero_chars_12k"])


if __name__ == "__main__":
    main()
