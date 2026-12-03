#!/usr/bin/env python
"""BM25 difficulty estimation on the frozen dev set (CPU only).

For each question, computes across ~512 and ~2048 token-equivalent windows (3.0 chars/token,
``cr.data.synth.CHARS_PER_TOKEN``) of the 51 dev documents: the BM25 rank of the first window
overlapping the answer span (full corpus and same document), difficulty label, and lexical
overlap between question and answer. Writes:

* ``bm25_difficulty.jsonl``: one row per question;
* ``bm25_difficulty.json``: summary with 95% confidence intervals (Wilson and doc-cluster bootstrap).

Usage::

    python scripts/bm25_difficulty.py
    python scripts/bm25_difficulty.py --tokens 512 2048 --limit 50   # quick test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

PHASE2 = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "fase2"
QUESTIONS = PHASE2 / "dev-p2r1-fase2.finale.jsonl"


def dev_documents(documents_file: Path) -> list[str]:
    with documents_file.open(encoding="utf-8", newline="") as f:
        return [r["doc_id"] for r in csv.DictReader(f) if r["split"] == "dev"]


def worker(args: tuple) -> tuple[int, str, list[dict], int]:
    """One (size, language) index and its matching questions; runs in a worker process."""
    from cr.eval import difficulty as d

    size, language, extracted, doc_ids, questions = args
    per_doc = {}
    for doc in doc_ids:
        text = (Path(extracted) / doc / "text.txt").read_text("utf-8")
        per_doc[doc] = (text, d.text_windows(text, size))
    index = d.WindowIndex.build(per_doc, language)
    ranges: dict[str, list[int]] = {}
    for i, doc in enumerate(index.doc_ids):
        ranges.setdefault(doc, []).append(i)
    results = []
    for q in questions:
        doc_range = ranges.get(q["doc_id"])
        if doc_range is None:
            raise KeyError(f"document {q['doc_id']} (question {q['qid']}) is not in dev")
        r = d.eval_question(q, per_doc[q["doc_id"]][0], index, _np(doc_range))
        r["qid"] = q["qid"]
        results.append(r)
    return size, language, results, len(index)


def _np(values):
    import numpy as np

    return np.asarray(values, dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", default=str(QUESTIONS))
    p.add_argument("--documents", default=str(ROOT / "data" / "splits" / "documents.csv"))
    p.add_argument("--extracted", default=str(ROOT / "data" / "extracted"))
    p.add_argument("--out-dir", default=str(PHASE2))
    p.add_argument("--tokens", type=int, nargs="+", default=[512, 2048])
    p.add_argument("--limit", type=int, default=0, help="only first N questions (smoke test)")
    p.add_argument("--workers", type=int, default=0, help="0 = one worker per job")
    a = p.parse_args(argv)

    from cr.data.synth import CHARS_PER_TOKEN
    from cr.eval import difficulty as d

    questions = [
        json.loads(r) for r in Path(a.questions).read_text("utf-8").splitlines() if r.strip()
    ]
    if a.limit:
        questions = questions[: a.limit]
    doc_ids = dev_documents(Path(a.documents))
    missing = {x["doc_id"] for x in questions} - set(doc_ids)
    if missing:
        print(f"non-dev documents: {sorted(missing)}", file=sys.stderr)
        return 2

    jobs = []
    for tok_size in a.tokens:
        for language in ("it", "en"):
            sel = [x for x in questions if (x.get("language") or x.get("lingua")) == language]
            if sel:
                jobs.append(
                    (d.chars_from_tokens(tok_size), language, a.extracted, doc_ids, sel, tok_size)
                )
    # The token size (output key) is dropped from the worker tuple and looked up via token_by_job
    worker_args = [(c, lang, ext, ids, sel) for c, lang, ext, ids, sel, _ in jobs]
    token_by_job = {(c, lang): tok for c, lang, _e, _i, _s, tok in jobs}
    n_proc = a.workers or len(worker_args)
    per_qid: dict[str, dict] = {x["qid"]: {} for x in questions}
    n_windows: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=n_proc) as pool:
        for chars, language, results, n_win in pool.map(worker, worker_args):
            tok = token_by_job[(chars, language)]
            n_windows[f"w{tok}/{language}"] = n_win
            for r in results:
                per_qid[r.pop("qid")][f"w{tok}"] = r
            print(f"windows {tok} tokens ({chars} chars), {language}: {n_win} windows", flush=True)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if not a.limit else f".limit{a.limit}"
    rows = []
    for x in questions:
        row = {
            "qid": x["qid"],
            "doc_id": x["doc_id"],
            "type": x["type"],
            "language": x.get("language") or x.get("lingua"),
            "n_spans": len(x["answer_char_spans"]),
        }
        row.update(per_qid[x["qid"]])
        rows.append(row)
    (out_dir / f"bm25_difficulty{suffix}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )

    import bm25s

    summaries = {}
    for tok_size in a.tokens:
        flat = [
            {**{k: r[k] for k in ("doc_id", "type", "language")}, **r[f"w{tok_size}"]} for r in rows
        ]
        summaries[f"w{tok_size}"] = {
            "token_equivalents": tok_size,
            "chars": d.chars_from_tokens(tok_size),
            "n_windows": {k: v for k, v in n_windows.items() if k.startswith(f"w{tok_size}/")},
            **d.summarize(flat),
        }
    summary = {
        "questions": str(
            Path(a.questions).relative_to(ROOT)
            if Path(a.questions).is_relative_to(ROOT)
            else a.questions
        ),
        "n_questions": len(rows),
        "n_dev_documents": len(doc_ids),
        "method": {
            "bm25s": bm25s.__version__,
            "stemmer": d.STEMMER,
            "stopwords": d.STOPWORDS,
            "chars_per_token": CHARS_PER_TOKEN,
            "windows": "contiguous, non-overlapping, split on first whitespace after size; "
            "[[page N]] / [[pagina N]] lines excluded from index",
            "index": "one per stemming language (it/en) across all windows of the 51 dev docs; "
            "each question queries its own language index",
            "gold": "windows overlapping any answer_char_span; rank is that of the best window. "
            "'without_header' excludes the table header span",
            "ties": "pessimistic: rank = count of windows with score >= gold window score",
            "labels": f"easy <= {d.EASY_THRESHOLD}, medium <= {d.MEDIUM_THRESHOLD}, hard > "
            f"{d.MEDIUM_THRESHOLD} (corpus rank)",
            "trivial_copy": f"overlap >= {d.COPY_THRESHOLD}: share of distinct stemmed non-stopword "
            "question terms present in the best gold window (grows with window size)",
            "answer_copy": f"same share over answer span text alone, threshold "
            f"{d.ANSWER_COPY_THRESHOLD} (independent of window size)",
            "intervals": "Wilson on questions; percentile bootstrap (2000) resampling documents",
        },
        "sizes": summaries,
    }
    (out_dir / f"bm25_difficulty{suffix}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )

    for key, r in summaries.items():
        t = r["total"]
        rec = " ".join(f"R{k}={v['value']:.3f}" for k, v in t["recall_corpus"].items())
        print(
            f"{key}: n={t['n']} {rec} median={t['rank_corpus_median']:.0f} {t['difficulty']}"
        )
    print(f"wrote: {out_dir / f'bm25_difficulty{suffix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
