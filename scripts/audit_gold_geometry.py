"""Budget ceiling with oracle access to the first gold span, prior to search."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cr  # noqa: E402
from audit_archived_externals import ARCHIVED, OUT  # noqa: E402
from cr.train import data  # noqa: E402


def main() -> None:
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    report = {}
    for source in ARCHIVED:
        folder = ROOT / "data/esterno-preparato" / source
        questions = data.read_jsonl(folder / "domande.jsonl")
        by_doc = defaultdict(list)
        for q in questions:
            by_doc[q["doc_id"]].append(q["answer_char_spans"])
        lengths = []
        n_multi = 0
        for doc_id, span_lists in by_doc.items():
            _, off = data.tokenize_document(tok, data.read_text(doc_id, folder / "estratti"))
            for spans in span_lists:
                n_multi += len(spans) > 1
                span = data.span_to_tokens(off, *spans[0])
                lengths.append(span[1] - span[0] if span else 0)
        report[source] = {
            "n_questions": len(questions),
            "n_multi_span": n_multi,
            "gold_token_percentiles_p50_p90_p99": np.percentile(lengths, [50, 90, 99]).tolist(),
            "over_192_gold_tokens": sum(n > 192 for n in lengths),
            "impossible_even_with_2k_oracle": sum(n == 0 or n > 4096 for n in lengths),
        }
        print(source, report[source], flush=True)
    (OUT / "gold_geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
