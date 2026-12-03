"""Paired comparison of the frozen configuration with G1, per source."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_archived_externals import ARCHIVED, OUT, read_archived  # noqa: E402
from probe6_common import cluster_bootstrap  # noqa: E402

SYSTEMS = ("rrf_prior_g1", "semantic", "mix_semantic_g1")
_SYSTEM_ALIASES = {
    "rrf_prior_g1": "rrf_prior_g1",
    "semantic": "semantic",
    "semantico": "semantic",
    "mix_semantic_g1": "mix_semantic_g1",
    "mix_semantico_g1": "mix_semantic_g1",
}
METRICS = (
    "recall_token_primo@2K",
    "recall_token_ogni_span@2K",
    "pool128_token_primo",
    "recall_token_primo@12K",
    "recall@2K",
)


def compare(source: str, folder: Path) -> dict:
    metas = json.loads((folder / "summary.json").read_text("utf-8"))
    src_val = metas.get("source") or metas.get("sorgente")
    sem_val = metas.get("semantic") if "semantic" in metas else metas.get("semantico")
    errors = metas.get("errors") if "errors" in metas else metas.get("errori")
    prior_oracle = metas.get("prior_oracle") if "prior_oracle" in metas else metas.get("prior_oracolo")
    assert src_val == source and sem_val and metas["g1"]
    assert not errors and not prior_oracle

    archive = read_archived(ARCHIVED[source])
    groups: dict[str, dict[str, dict]] = {s: {} for s in SYSTEMS}
    with (folder / "per_question.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            sys_name = _SYSTEM_ALIASES.get(r.get("system") or r.get("sistema"))
            rows_map = groups.get(sys_name) if sys_name else None
            if rows_map is not None:
                assert r["qid"] not in rows_map
                rows_map[r["qid"]] = r
    n_q = metas.get("n_questions") if "n_questions" in metas else metas["n_domande"]
    assert n_q == len(archive)
    assert all(set(r) == set(archive) for r in groups.values())
    qids = sorted(archive)
    docs = [archive[q]["doc_id"] for q in qids]
    base = SYSTEMS[0]
    n_corpus_tokens = (
        metas.get("n_corpus_tokens")
        if "n_corpus_tokens" in metas
        else metas["n_token_corpus"]
    )
    timings = metas.get("timings_s") if "timings_s" in metas else metas["tempi_s"]
    out = {
        "n": len(qids),
        "documents": len(set(docs)),
        "corpus_tokens": n_corpus_tokens,
        "timings": timings,
    }
    for metric in METRICS:
        scores = {}
        for system_name, rows_map in groups.items():
            assert [rows_map[q]["doc_id"] for q in qids] == docs
            scores[system_name] = np.array([rows_map[q][metric] for q in qids], float)
        delta = scores[SYSTEMS[-1]] - scores[base]
        out[metric] = {
            "base": float(scores[base].mean()),
            "semantic": float(scores[SYSTEMS[1]].mean()),
            "mix": float(scores[SYSTEMS[2]].mean()),
            "delta_ci95": cluster_bootstrap(delta, docs),
            "gains": int(np.count_nonzero(delta > 0)),
            "losses": int(np.count_nonzero(delta < 0)),
        }
    coverages = [
        groups[base][q].get("coverage@2K")
        if "coverage@2K" in groups[base][q]
        else groups[base][q]["copertura@2K"]
        for q in qids
    ]
    diffs = [
        abs(
            x
            - (
                archive[q].get("coverage@2K")
                if "coverage@2K" in archive[q]
                else archive[q]["copertura@2K"]
            )
        )
        for x, q in zip(coverages, qids, strict=True)
    ]
    out["archive_reproduction"] = {
        "n_diff_coverages": int(np.count_nonzero(np.array(diffs) > 1e-9)),
        "max_coverage_diff": max(diffs),
        "n_diff_classifications": sum(
            groups[base][q]["recall@2K"] != archive[q]["recall@2K"] for q in qids
        ),
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    results = {}
    for source in ARCHIVED:
        folder = OUT / f"esterno-{source}"
        if a.partial and not (folder / "summary.json").is_file():
            continue
        r = compare(source, folder)
        results[source] = r
        print(
            source,
            r["recall_token_primo@2K"],
            r["pool128_token_primo"],
            r["archive_reproduction"],
        )
    if not a.partial:
        (OUT / "semantic_externals_paired.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
