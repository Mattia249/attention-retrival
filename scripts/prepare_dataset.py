#!/usr/bin/env python
"""Near-duplicates, groups, and splits for the downloaded corpus (M0-S2-T3).

Reads ``data/raw/corpus/manifest.jsonl``, samples text from each PDF (PyMuPDF, a few
pages, CPU only), detects near-duplicates with MinHash, groups documents by issuer and
near-duplicate links, and writes ``data/splits/documents.csv`` with group-level splits.

Default settings (all configurable via CLI flags and recorded in ``data/splits/dataset.json``):

- CUAD contracts are an easy-control set: kept in ``train`` as distractors, never placed in
  dev/test or synthetic generation;
- documents in languages other than ``it``/``en`` are out of scope;
- documents longer than ``--segment-tokens`` are split into segments sharing the same ``doc_id``
  (initial default 120,000: max measured V5 forward without custom kernel is 131,072 at L = 16);
- near-duplicates (estimated Jaccard >= ``--threshold``) share a group; near-identical copies
  (>= ``--copy-threshold``) retain one specimen while copies receive role ``duplicato``.

Usage::

    python scripts/prepare_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import dedup, splits  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
OUT = ROOT / "data" / "splits"


def sample_pdf_text(path: str, n_pages: int = 8, max_chars: int = 60_000) -> str:
    """Text from ``n_pages`` evenly spaced pages (first, last, and middle)."""
    import pymupdf

    try:
        doc = pymupdf.open(path)
        n = doc.page_count
        idx = sorted({round(i * (n - 1) / max(n_pages - 1, 1)) for i in range(min(n_pages, n))})
        text = " ".join(doc[i].get_text() for i in idx)
        doc.close()
        return text[:max_chars]
    except Exception:  # noqa: BLE001  (an unreadable PDF must not abort the batch)
        return ""


def _signature_for(path: str):
    return dedup.signature(sample_pdf_text(path))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--out", default=str(OUT))
    p.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Minimum Jaccard similarity to merge two documents into one group",
    )
    p.add_argument(
        "--copy-threshold",
        type=float,
        default=0.9,
        help="Jaccard similarity above which a document is treated as a duplicate copy",
    )
    p.add_argument("--segment-tokens", type=int, default=120_000)
    p.add_argument(
        "--pin",
        action="append",
        default=None,
        metavar="ISSUER=SPLIT",
        help="Pin an entire issuer to dev or test (default: cerved=dev, bbva=dev)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore existing documents.csv and reassign already-split docs (avoid unless resetting; "
        "by default existing assignments are frozen and only new documents are added)",
    )
    a = p.parse_args(argv)

    docs = [json.loads(r) for r in Path(a.manifest).read_text("utf-8").splitlines() if r.strip()]
    # One document per doc_id (identical bytes share the same SHA-256 prefix)
    seen: dict[str, dict] = {}
    for d in docs:
        seen.setdefault(d["doc_id"], d)
    docs = sorted(seen.values(), key=lambda d: d["doc_id"])

    paths = [str(ROOT / d["path"]) for d in docs]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        signatures = list(ex.map(_signature_for, paths, chunksize=8))
    missing_signatures = [d["doc_id"] for d, sig in zip(docs, signatures, strict=True) if sig is None]

    pairs = dedup.similar_pairs(signatures, a.threshold)
    copies = [(i, j, s) for i, j, s in pairs if s >= a.copy_threshold]
    pinned = dict(x.split("=", 1) for x in (a.pin or ["cerved=dev", "bbva=dev"]))

    final_csv = Path(a.out) / "documents.csv"
    old_splits = splits.read_splits(final_csv) if final_csv.is_file() and not a.recompute else {}
    duplicates = splits.copies_to_exclude(docs, copies, old_splits)
    fixed_groups: dict[str, str] = {}
    excluded: dict[str, str] = {}
    if old_splits:
        groups, fixed_groups, excluded = splits.frozen_groups(docs, pairs, old_splits, duplicates)
    else:
        groups = splits.build_groups(docs, pairs)
    new_csv = Path(a.out) / "documents.csv.new"
    summary = splits.write_splits(
        docs,
        new_csv,
        seed=a.seed,
        groups=groups,
        duplicates=duplicates,
        pinned_issuers=pinned,
        fixed_groups=fixed_groups,
        excluded=excluded,
    )
    issues = splits.verify_disjoint(new_csv)
    if old_splits:  # previously assigned documents must never change split or role
        issues += splits.verify_frozen(old_splits, splits.read_splits(new_csv))
    if issues:
        print("ISSUES (documents.csv not replaced; candidate written to documents.csv.new):")
        for line in issues:
            print("  ", line)
        return 1
    if final_csv.is_file():  # keep timestamped backup of replaced splits
        final_csv.replace(
            final_csv.with_name(f"documents.{datetime.now(UTC):%Y%m%dT%H%M%S}.csv.bak")
        )
    new_csv.replace(final_csv)

    n_groups = len(set(groups.values()))
    info = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest": str(Path(a.manifest).relative_to(ROOT))
        if Path(a.manifest).is_relative_to(ROOT)
        else a.manifest,
        "documents": len(docs),
        "groups": n_groups,
        "summary": summary,
        "missing_signatures": missing_signatures,
        "near_duplicates": [
            {
                "a": docs[i]["doc_id"],
                "b": docs[j]["doc_id"],
                "jaccard": round(s, 3),
                "title_a": docs[i].get("title") or docs[i].get("titolo"),
                "title_b": docs[j].get("title") or docs[j].get("titolo"),
                "issuer_a": docs[i].get("issuer") or docs[i].get("emittente"),
                "issuer_b": docs[j].get("issuer") or docs[j].get("emittente"),
            }
            for i, j, s in pairs
        ],
        "excluded_copies": sorted(duplicates),
        "frozen": {
            "previously_assigned": len(old_splits),
            "new": len(docs) - len(old_splits) if old_splits else None,
            "fixed_groups": len(fixed_groups),
            "excluded_new": excluded,
        },
        "defaults": {
            "contracts": "controllo_facile: kept in train as distractors, never in dev/test or synth",
            "out_of_scope_langs": "escluso",
            "segment_tokens": a.segment_tokens,
            "thresholds": {"group": a.threshold, "copy": a.copy_threshold},
            "seed": a.seed,
            "pinned": pinned,
            "max_eval_group": splits.MAX_EVAL_GROUP,
        },
        "issues": [],
    }
    (Path(a.out) / "dataset.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    print(
        f"{len(docs)} documents, {n_groups} groups, {len(pairs)} similar pairs (copies: {len(copies)})"
    )
    for role, per_split in summary.items():
        print(f"  {role}: {per_split}")
    if old_splits:
        print(
            f"  frozen {len(old_splits)} documents; newly excluded: {dict(Counter(excluded.values()))}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
