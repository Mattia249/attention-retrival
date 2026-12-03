#!/usr/bin/env python
"""V9: ``bm25s`` with Italian stemming (docs/fasi/M0-fondamenta.md).

Acceptance criterion: *"index of 1,000 blocks; 'rimborsi' finds 'rimborso'"*.

Two checks, both on 1,000 real blocks from ``data/extracted`` (M0-S1-T3),
with and without the Italian stemmer (PyStemmer):

* **V9a** (documented check): a block containing singular ``rimborso`` is appended to
  the 1,000 blocks; the query ``rimborsi`` must retrieve it when stemming is enabled.
* **V9b** (corpus data check): an inflected/lemma pair that actually occurs in the
  corpus (e.g. ``pianeti`` -> ``pianeta``); records its rank improvement.

Usage::

    python scripts/check_bm25.py
    python scripts/check_bm25.py --blocks 2000 --stemmer italian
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

MARKER = "<!-- checks-bm25 -->"
# Intentional Italian test sentence and word pairs: V9 specifically tests Italian stemming.
INJECTED_BLOCK = "Rimborso delle spese di trasferta non ancora riscosso dall'ente"
DOCUMENTED_PAIR = ("rimborsi", "rimborso")
CANDIDATES = [
    ("pianeti", "pianeta"),
    ("satelliti", "satellite"),
    ("orbite", "orbita"),
    ("temperature", "temperatura"),
    ("atmosfere", "atmosfera"),
    ("lune", "luna"),
]


def corpus_blocks(extracted_dir: Path, limit: int) -> list[str]:
    """Read block texts from ``blocks.parquet`` + ``text.txt`` of each document."""
    import pyarrow.parquet as pq

    out: list[str] = []
    for doc_dir in sorted(extracted_dir.iterdir()):
        text_file, blocks_file = doc_dir / "text.txt", doc_dir / "blocks.parquet"
        if not (text_file.is_file() and blocks_file.is_file()):
            continue
        text = text_file.read_text("utf-8")
        table = pq.read_table(blocks_file, columns=["type", "char_start", "char_end"])
        types = table.column("type").to_pylist()
        starts = table.column("char_start").to_pylist()
        ends = table.column("char_end").to_pylist()
        for btype, i, j in zip(types, starts, ends, strict=True):
            if btype in ("figure", "table") or i < 0:
                continue
            snippet = text[i:j].strip()
            if len(snippet) >= 40:
                out.append(snippet)
                if len(out) >= limit:
                    return out
    return out


def build_bm25_index(bm25s, blocks: list[str], stemmer, stopwords: str):
    def encode(items, stemmer=stemmer):
        return bm25s.tokenize(
            items,
            stopwords=stopwords,
            stemmer=stemmer,
            lower=True,
            return_ids=False,
            show_progress=False,
        )

    index = bm25s.BM25()
    index.index(encode(blocks), show_progress=False)
    return index, encode


def search_bm25(bm25s, index, encode, query: str, blocks: list[str], k: int = 10):
    docs, scores = index.retrieve(
        encode([query]), corpus=blocks, k=k, show_progress=False, return_as="tuple"
    )
    return [str(d) for d in docs[0]], [float(s) for s in scores[0]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extracted", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--blocks", type=int, default=1000)
    p.add_argument("--stemmer", default="italian", help="use 'none' to disable the stemmer")
    p.add_argument("--stopwords", default="italian")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    import bm25s

    blocks = corpus_blocks(Path(a.extracted), a.blocks - 1)
    if not blocks:
        print(f"no blocks in {a.extracted}: run scripts/extract_corpus.py first", file=sys.stderr)
        return 2
    blocks.append(INJECTED_BLOCK)

    stemmer = None
    if a.stemmer and a.stemmer.lower() not in ("none", "off"):
        import Stemmer

        stemmer = Stemmer.Stemmer(a.stemmer)

    results: dict[str, dict] = {}
    modes = {"with stemmer": stemmer, "without stemmer": None}
    for name, use_stemmer in modes.items():
        index, encode = build_bm25_index(bm25s, blocks, use_stemmer, a.stopwords)

        hits, scores = search_bm25(bm25s, index, encode, DOCUMENTED_PAIR[0], blocks)
        rank = next(
            (
                i
                for i, text in enumerate(hits)
                if re.search(rf"\b{DOCUMENTED_PAIR[1]}\w*", text, re.IGNORECASE)
            ),
            None,
        )
        v9a = {
            "query": DOCUMENTED_PAIR[0],
            "target": DOCUMENTED_PAIR[1],
            "blocks_indexed": len(blocks),
            "hit": rank is not None,
            "rank": rank,
            "max_score": round(max(scores), 3) if scores else 0.0,
        }

        v9b: dict = {"candidates": []}
        for query, target in CANDIDATES:
            present = [text for text in blocks if re.search(rf"\b{target}\b", text)]
            absent = not any(re.search(rf"\b{query}\b", text) for text in blocks)
            if not present or not absent:
                continue
            hits, _scores = search_bm25(bm25s, index, encode, query, blocks)
            pos = next((i for i, text in enumerate(hits) if re.search(rf"\b{target}\b", text)), None)
            v9b = {"query": query, "target": target, "rank": pos, "blocks_with_target": len(present)}
            break
        v9b.setdefault("rank", None)
        results[name] = {"V9a": v9a, "V9b": v9b}

    with_st = results["with stemmer"]["V9a"]
    without_st = results["without stemmer"]["V9a"]
    passed = with_st["hit"] and stemmer is not None
    outcome = (
        f"'{DOCUMENTED_PAIR[0]}' retrieves the block containing '{DOCUMENTED_PAIR[1]}': "
        f"with stemmer rank {with_st['rank']}, without stemmer rank {without_st['rank']} "
        f"({with_st['blocks_indexed']} blocks indexed)"
    )
    record = {
        "check": "V9",
        "title": "bm25s with Italian stemming",
        "bm25s": bm25s.__version__,
        "stemmer": a.stemmer,
        "stopwords": a.stopwords,
        "documented_pair": list(DOCUMENTED_PAIR),
        "injected_block": INJECTED_BLOCK,
        "by_stemmer": results,
        "outcome": outcome,
        "status": "CLOSED" if passed else "OPEN",
        "fallback_used": "bm25s without stemmer: Italian inflections do not match",
        "note": (
            "1,000 blocks are real blocks from the corpus (blocks.parquet); only one is "
            "injected for the documented rimborsi/rimborso pair absent from the astronomy corpus"
        ),
    }

    import new_run

    run_dir = new_run.create_run("checks", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "bm25.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", "utf-8")

    lines = [
        MARKER,
        "",
        "## V9 (bm25s + Italian stemming)",
        "",
        f"- command: `python scripts/check_bm25.py --blocks {a.blocks}`",
        f"- bm25s `{bm25s.__version__}` + Stemmer(`{a.stemmer}`), stopwords `{a.stopwords}`",
        f"- blocks indexed: **{with_st['blocks_indexed']}** (real from `{a.extracted}`, "
        f"1 injected: `{INJECTED_BLOCK}`)",
        f"- **V9a** query `{DOCUMENTED_PAIR[0]}` -> block with `{DOCUMENTED_PAIR[1]}`: "
        f"with stemmer **rank {with_st['rank']}**, without stemmer rank {without_st['rank']}",
        f"- **V9b** (real corpus pair): query `{results['with stemmer']['V9b'].get('query')}` -> "
        f"`{results['with stemmer']['V9b'].get('target')}` rank "
        f"{results['with stemmer']['V9b'].get('rank')} with stemmer, "
        f"{results['without stemmer']['V9b'].get('rank')} without",
        f"- outcome: {outcome}",
        f"- status: **{record['status']}** | fallback: {record['fallback_used']}",
        "",
    ]
    report = run_dir / "REPORT.md"
    text = report.read_text("utf-8") if report.is_file() else "# M0 Checks\n"
    text = new_run.replace_section(text, MARKER, lines)
    report.write_text(text, encoding="utf-8")

    print(outcome)
    print(f"status: {record['status']} | report: {report}")
    return 0 if record["status"] == "CLOSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
