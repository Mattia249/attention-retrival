"""Frozen split of the 51 dev documents into ``sviluppo`` and ``conferma`` for the internal slice.

Assignment unit is the issuer/near-duplicate group (``gruppo`` in ``data/splits/documents.csv``)
so no issuer family appears on both sides. Balances ``type x lang`` across the two halves,
breaking ties deterministically with a fixed seed. The Conad group (issuer family also present
in training) is pinned to ``sviluppo`` so ``conferma`` contains zero families appearing in train.

Writes ``data/slice-interna/split.json`` (assignment, counts, and SHA-256 of the sorted mapping)
and refuses to overwrite an existing frozen file: delete it manually if regeneration is intended.

Usage:
    .venv/Scripts/python.exe -X utf8 scripts/slice_split.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_CSV = ROOT / "data" / "splits" / "documents.csv"
OUT_PATH = ROOT / "data" / "slice-interna" / "split.json"
SEED = 20261127
PIN_DEV_ISSUERS = ("conad",)  # issuer family also present in training


def main() -> int:
    if OUT_PATH.exists():
        print(f"{OUT_PATH} already exists (frozen): refusing to overwrite", file=sys.stderr)
        return 1
    rows = [
        r
        for r in csv.DictReader(DOCUMENTS_CSV.open(encoding="utf-8"))
        if r["split"] == "dev" and r["ruolo"] == "principale"
    ]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["gruppo"]].append(r)
    forced = {
        g
        for g, ds in groups.items()
        if any(
            f in (d["emittente"] or "").lower() or f in g.lower()
            for d in ds
            for f in PIN_DEV_ISSUERS
        )
    }

    def strata(ds):
        return Counter((d["tipo"], d["lingua"]) for d in ds)

    side: dict[str, str] = {g: "sviluppo" for g in forced}
    counts = {"sviluppo": Counter(), "conferma": Counter()}
    for g in forced:
        counts["sviluppo"].update(strata(groups[g]))
    remaining = [g for g in groups if g not in forced]
    rng = random.Random(SEED)
    rng.shuffle(remaining)
    remaining.sort(key=lambda g: -len(groups[g]))  # stable: largest groups first, random among ties
    n_docs = {"sviluppo": sum(len(groups[g]) for g in forced), "conferma": 0}
    for g in remaining:
        s = strata(groups[g])

        def cost(half: str) -> float:
            other = "conferma" if half == "sviluppo" else "sviluppo"
            c = Counter(counts[half]) + s
            sq = sum((c[k] - counts[other][k]) ** 2 for k in set(c) | set(counts[other]))
            return sq + 0.5 * abs(n_docs[half] + len(groups[g]) - n_docs[other])

        chosen = min(("sviluppo", "conferma"), key=lambda x: (cost(x), x))
        side[g] = chosen
        counts[chosen].update(s)
        n_docs[chosen] += len(groups[g])

    assignment = {d["doc_id"]: side[g] for g, ds in groups.items() for d in ds}
    # Preserve on-disk split.json schema expected by eval_phase_a_internal and generate_luna_v2
    out = {
        "creato": datetime.now(UTC).isoformat(timespec="seconds"),
        "seme": SEED,
        "regola": "unit = group; balanced by type x language; families in training (Conad) pinned to sviluppo",
        "gruppi_forzati_in_sviluppo": sorted(forced),
        "n_documenti": {"sviluppo": n_docs["sviluppo"], "conferma": n_docs["conferma"]},
        "n_gruppi": dict(Counter(side.values())),
        "per_tipo_lingua": {
            half: {f"{k[0]}|{k[1]}": v for k, v in sorted(counts[half].items())}
            for half in counts
        },
        "documenti": dict(sorted(assignment.items())),
        "sha256_elenco": hashlib.sha256(json.dumps(sorted(assignment.items())).encode()).hexdigest(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: out[k]
                for k in ("n_documenti", "n_gruppi", "gruppi_forzati_in_sviluppo", "sha256_elenco")
            },
            ensure_ascii=False,
        )
    )
    for half in ("sviluppo", "conferma"):
        print(half, dict(sorted(counts[half].items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
