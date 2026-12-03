#!/usr/bin/env python
"""Prepare the GPU queue: fixtures, weight prefetching, and job plan.

Runs **without GPU** (CPU + network) so the free GPU window is spent purely on
computation rather than downloading weights.

Usage::

    python scripts/prepare_queue.py                      # fixtures + weight prefetch
    python scripts/prepare_queue.py --fixtures-only
    python scripts/prepare_queue.py --download jinaai/jina-embeddings-v3

Outputs
-------
- ``data/fixtures/chunk100.jsonl``: 100 real blocks (doc_id, page, text) for checks
  V11 and V12 ("indexing and search over 100 chunks").
- ``data/fixtures/doc6k.json``: one ~6K-token document with block spans for V10
  late chunking ("one vector per block").
- ``data/fixtures/query.jsonl``: queries with their expected top block (known examples).
- Hugging Face cache prefetch for V10/V11/V12 weights + licenses (docs/04, V10:
  "license must be recorded in the report").

Writes ``runs/<date>-prepare-queue/REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FIXTURES = ROOT / "data" / "fixtures"

# Models for the remaining checks: V10 (jina), V11 (PyLate), V12 (Qwen emb+rerank)
WEIGHTS = {
    "V10": ["jinaai/jina-embeddings-v3"],
    "V11": ["lightonai/GTE-ModernColBERT-v1"],
    "V12": ["Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B"],
}
MIN_BLOCK_LEN = 160
N_CHUNKS = 100
TARGET_DOC_TOKENS = 6000


def extract_blocks(extracted_dir: Path) -> list[dict]:
    """Read real text blocks from the extracted corpus (doc_id, page, text)."""
    import pyarrow.parquet as pq

    out: list[dict] = []
    for doc_dir in sorted(extracted_dir.iterdir()):
        text_file, blocks_file = doc_dir / "text.txt", doc_dir / "blocks.parquet"
        if not (text_file.is_file() and blocks_file.is_file()):
            continue
        text = text_file.read_text("utf-8")
        table = pq.read_table(
            blocks_file, columns=["block_id", "page", "type", "char_start", "char_end"]
        )
        doc_id = doc_dir.name
        for row in table.to_pylist():
            if row["type"] in ("figure", "table") or row["char_start"] < 0:
                continue
            snippet = text[row["char_start"] : row["char_end"]].strip()
            if len(snippet) >= MIN_BLOCK_LEN:
                out.append(
                    {
                        "doc_id": doc_id,
                        "block_id": row["block_id"],
                        "page": row["page"],
                        "text": snippet,
                    }
                )
    return out


def build_fixtures(extracted_dir: Path, model_name: str) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    blocks = extract_blocks(extracted_dir)
    if not blocks:
        raise SystemExit(f"no blocks in {extracted_dir}: run scripts/extract_corpus.py first")

    FIXTURES.mkdir(parents=True, exist_ok=True)
    chunks = blocks[:N_CHUNKS]
    (FIXTURES / "chunk100.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n", encoding="utf-8"
    )

    # ~6K-token document: consecutive blocks from the same document
    by_doc: dict[str, list[dict]] = {}
    for b in blocks:
        by_doc.setdefault(b["doc_id"], []).append(b)
    doc6k = None
    for doc_id, doc_blocks in by_doc.items():
        text = "\n".join(b["text"] for b in doc_blocks)
        n = len(tok(text, add_special_tokens=False).input_ids)
        if n >= TARGET_DOC_TOKENS:
            pieces, total_tok, cursor = [], 0, 0
            for b in doc_blocks:
                length = len(tok(b["text"], add_special_tokens=False).input_ids)
                if total_tok + length > TARGET_DOC_TOKENS * 1.25 and total_tok >= TARGET_DOC_TOKENS:
                    break
                pieces.append({**b, "token_start": cursor, "token_end": cursor + length})
                total_tok += length
                cursor += length
            body = "\n".join(b["text"] for b in pieces)
            doc6k = {
                "doc_id": doc_id,
                "tokens": total_tok,
                "chars": len(body),
                "text": body,
                "blocks": pieces,
            }
            break
    if doc6k is None:
        raise SystemExit("no ~6K-token document found in extracted corpus")
    (FIXTURES / "doc6k.json").write_text(json.dumps(doc6k, ensure_ascii=False) + "\n", "utf-8")

    # Queries with expected block: strong content words taken from mid-corpus blocks
    queries: list[dict] = []
    candidates = chunks[len(chunks) // 2 :]
    for b in candidates[:8]:
        words = [w for w in b["text"].split() if len(w) > 6][:6]
        if len(words) < 4:
            continue
        queries.append(
            {
                "query": " ".join(words),
                "doc_id": b["doc_id"],
                "block_id": b["block_id"],
                "page": b["page"],
                "expected_text": b["text"][:160],
            }
        )
    (FIXTURES / "query.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in queries) + "\n", encoding="utf-8"
    )
    return {
        "chunk100": len(chunks),
        "doc6k_tokens": doc6k["tokens"],
        "doc6k_blocks": len(doc6k["blocks"]),
        "queries": len(queries),
    }


def prefetch_weights(model_id: str) -> dict:
    """Prefetch weights into the HF cache and read the model card license."""
    from huggingface_hub import model_info, snapshot_download

    info = model_info(model_id)
    license_name = getattr(getattr(info, "card_data", None), "license", None)
    tags = getattr(info, "tags", []) or []
    license_tags = [t for t in tags if t.startswith("license:")]
    local_dir = snapshot_download(model_id)
    local_path = Path(local_dir)
    gib = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file()) / 2**30
    return {
        "model": model_id,
        "cache": str(local_dir).replace("\\", "/"),
        "gib": round(gib, 2),
        "license": license_name,
        "license_tags": license_tags,
        "gated": bool(getattr(info, "gated", None)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extracted", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--fixtures-only", action="store_true")
    p.add_argument("--download", action="append", default=[], help="model ID to prefetch")
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    a = p.parse_args(argv)

    import cr

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    counts = build_fixtures(Path(a.extracted), cfg.backbone.model)
    print("fixtures:", json.dumps(counts, ensure_ascii=False))

    weights: list[dict] = []
    if not a.fixtures_only:
        models = a.download or [m for v in WEIGHTS.values() for m in v]
        for model_id in models:
            try:
                record = prefetch_weights(model_id)
            except Exception as e:
                record = {"model": model_id, "status": f"{type(e).__name__}: {str(e)[:140]}"}
            weights.append(record)
            print(f"weights: {record}")

    import new_run

    run_dir = new_run.create_run("prepare-queue", config_dir=ROOT / "configs", runs_dir=a.runs_dir)
    (run_dir / "plan.json").write_text(
        json.dumps(
            {"fixtures": counts, "weights": weights, "planned_models": WEIGHTS},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "\n".join(
            [
                "# GPU queue preparation",
                "",
                f"- command: `python scripts/prepare_queue.py{'' if not a.fixtures_only else ' --fixtures-only'}`",
                f"- commit `{new_run.git_commit(ROOT)}` | fixtures in `data/fixtures/` (untracked)",
                "",
                "## Fixtures",
                "",
                f"- `chunk100.jsonl`: **{counts['chunk100']} real blocks** (V11, V12: search over 100 chunks)",
                f"- `doc6k.json`: **{counts['doc6k_tokens']:,}-token** document with "
                f"{counts['doc6k_blocks']} blocks and spans (V10: late chunking, one vector per block)",
                f"- `query.jsonl`: **{counts['queries']} queries** with expected top block (known examples)",
                "",
                "## Prefetched weights (already cached for GPU window)",
                "",
                "| model | GiB | license | gated | status |",
                "| --- | --- | --- | --- | --- |",
            ]
            + [
                f"| {r.get('model')} | {r.get('gib', '')} | {r.get('license') or r.get('license_tags')} | "
                f"{r.get('gated', '')} | {r.get('status', 'ok')} |"
                for r in weights
            ]
            + [
                "",
                "## Remaining work in the GPU window",
                "",
                "```",
                "python scripts/run_queue.py            # run full queue with VRAM gate",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"report: {run_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
