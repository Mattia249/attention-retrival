#!/usr/bin/env python
"""Review synthetic questions with LLM reviewers (batches + negative controls) and aggregate.

This does not replace the manual review prescribed in the plan: it is an automated review with
an empirical reliability check (unlabeled negative controls) used to filter and diagnose
generation failure modes; ~20 questions should still be inspected manually.

Usage::

    python scripts/review_questions.py prepare --run dev-2026-11-24 --out <dir> [--batches 16]
    # ... one subagent per batch reads batch_NN.md and writes batch_NN.verdicts.jsonl ...
    python scripts/review_questions.py aggregate --run dev-2026-11-24 --out <dir> [--filter]

``aggregate --filter`` writes ``data/synth/<run>.buone.jsonl`` (the real questions judged good,
annotated with the ``review`` field) alongside the untouched original file.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH_DIR = ROOT / "data" / "synth"
CONTEXT_MARGIN = 500

REVIEWER_PROMPT = """\
You are a question reviewer for a corporate document retrieval system. Review batch {n}.

FILE TO READ (only this file): {file}
It contains items formatted as: "=== ITEM rNNNN ===", Document, Question, Proposed answer, Context (the proposed answer is wrapped between ⟦ and ⟧; "⏎" = newline). If reading is truncated or rejected due to size, read in chunks of 100 lines with offset and limit and record verdicts as you go.

FOR EACH ITEM decide three fields based ONLY on the provided context (not world knowledge):
1. "correct": "yes" if the marked passage completely contains the information asked by the question; "partial" if it contains only part of it (missing value, truncated, answers a slightly different nuance) or the full answer is nearby in the context outside the marked span; "no" if the passage does not answer (different topic, subject, year, metric, or another document).
2. "standalone": "yes" if, read WITHOUT the document, the question names enough context (issuer, product, year, specific subject) to pinpoint one fact across a large corporate archive; "no" if it refers to the text ("according to the text", "in the table") or is too generic/ambiguous.
3. "issue": at most 12 words describing the main defect, or "".

Be strict: a plausible question whose answer is NOT inside the marked span is "no". Some items are intentionally paired with an unrelated passage: mark them "no". For table rows: if the requested number cannot be identified (missing column or year in the passage), mark "partial".

OUTPUT: write {out} with ONE JSON line per item, in file order, and no other text:
{{"id":"r0001","correct":"yes","standalone":"no","issue":"..."}}
Count the items before writing: line count must match item count. Do not read or modify other files. Final report: one line, "batch {n}: wrote N lines".
"""


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def _window_of(rec: dict) -> list[int] | None:
    return rec.get("finestra") or rec.get("window")


def prepare(
    run: str, out: Path, n_batches: int, control_share: float = 0.10, seed: int = 20261124
) -> None:
    recs = _read_jsonl(SYNTH_DIR / f"{run}.jsonl")
    manifest = {}
    for r in (ROOT / "data/raw/corpus/manifest.jsonl").read_text("utf-8").splitlines():
        if r.strip():
            m = json.loads(r)
            manifest[m["doc_id"]] = m
    texts = {
        d: (ROOT / "data/extracted" / d / "text.txt").read_text("utf-8")
        for d in {r["doc_id"] for r in recs}
    }
    rng = random.Random(seed)

    def context(rec: dict) -> str:
        t = texts[rec["doc_id"]]
        s, e = rec["answer_char_spans"][0]
        return (
            t[max(0, s - CONTEXT_MARGIN) : s] + "⟦" + t[s:e] + "⟧" + t[e : e + CONTEXT_MARGIN]
        ).replace("\n", " ⏎ ")

    def meta(doc_id: str) -> str:
        m = manifest.get(doc_id, {})
        issuer = m.get("emittente") or m.get("issuer") or "?"
        title = m.get("titolo") or m.get("title") or "?"
        year = m.get("anno") if "anno" in m else m.get("year")
        doc_type = m.get("tipo") or m.get("type") or "?"
        return f"{issuer} — {title} ({year or '?'}), type: {doc_type}"

    items = [{"origin": r["qid"], "q": r, "ans": r, "control": None} for r in recs]
    for i, r in enumerate(rng.sample(recs, round(control_share * len(recs)))):
        r_win = _window_of(r)
        if i % 2 == 0:
            cand = [x for x in recs if x["doc_id"] == r["doc_id"] and _window_of(x) != r_win]
        else:
            cand = [x for x in recs if x["doc_id"] != r["doc_id"]]
        cand = cand or [x for x in recs if x["qid"] != r["qid"] and _window_of(x) != r_win]
        other = rng.choice(cand)
        kind = "same_doc" if other["doc_id"] == r["doc_id"] else "other_doc"
        items.append({"origin": r["qid"], "q": r, "ans": other, "control": kind})

    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    key_map, batches = {}, [[] for _ in range(n_batches)]
    for n, it in enumerate(items):
        iid = f"r{n + 1:04d}"
        key_map[iid] = {
            "qid_question": it["origin"],
            "qid_answer": it["ans"]["qid"],
            "control": it["control"],
            "doc_id": it["q"]["doc_id"],
            "type": it["q"]["type"],
        }
        ans_text = it["ans"]["answer_text"].replace("\n", " ⏎ ")
        batches[n % n_batches].append(
            f"=== ITEM {iid} ===\n"
            f"Document: {meta(it['ans']['doc_id'])}; language: {it['q']['lingua']}\n"
            f"Question: {it['q']['question']}\n"
            f"Proposed answer: «{ans_text}»\n"
            + (
                # p2: table rows come with their column header, which is part of the answer
                f"Table header (part of answer): «{it['ans']['header_text']}»\n"
                if it["ans"].get("header_text")
                else ""
            )
            + f"Context (proposed answer is between ⟦ and ⟧; ⏎ = newline): {context(it['ans'])}\n"
        )
    for k, batch in enumerate(batches, 1):
        (out / f"batch_{k:02d}.md").write_text("\n".join(batch), encoding="utf-8")
        (out / f"batch_{k:02d}.prompt.txt").write_text(
            REVIEWER_PROMPT.format(
                n=f"{k:02d}",
                file=out / f"batch_{k:02d}.md",
                out=out / f"batch_{k:02d}.verdicts.jsonl",
            ),
            encoding="utf-8",
        )
    (out / "key.json").write_text(json.dumps(key_map, ensure_ascii=False), encoding="utf-8")
    print(f"real={len(recs)} controls={len(items) - len(recs)} batches={n_batches}")


def _norm_correct(v: dict) -> str | None:
    raw = v.get("correct") if "correct" in v else v.get("corretta")
    return {"yes": "yes", "si": "yes", "partial": "partial", "parziale": "partial", "no": "no"}.get(
        raw
    )


def _norm_standalone(v: dict) -> str | None:
    raw = v.get("standalone") if "standalone" in v else v.get("autonoma")
    return {"yes": "yes", "si": "yes", "no": "no"}.get(raw)


def aggregate(run: str, out: Path, filter_good: bool) -> dict:
    key_path = out / "key.json"
    if not key_path.is_file():
        key_path = out / "chiave.json"
    key_map = json.loads(key_path.read_text("utf-8"))

    verdict_files = sorted(out.glob("batch_*.verdicts.jsonl"))
    if not verdict_files:
        verdict_files = sorted(out.glob("lotto_*.verdetti.jsonl"))

    verdicts, malformed = {}, 0
    for f in verdict_files:
        for v in _read_jsonl(f):
            corr = _norm_correct(v)
            stand = _norm_standalone(v)
            if v.get("id") in key_map and corr is not None and stand is not None:
                verdicts[v["id"]] = {"id": v["id"], "correct": corr, "standalone": stand}
            else:
                malformed += 1

    def _is_ctrl(k: dict) -> bool:
        return bool(k.get("control") if "control" in k else k.get("controllo"))

    ctrl = [i for i, k in key_map.items() if _is_ctrl(k) and i in verdicts]
    real = [i for i, k in key_map.items() if not _is_ctrl(k) and i in verdicts]
    good = {i for i in real if verdicts[i]["correct"] == "yes" and verdicts[i]["standalone"] == "yes"}
    by_type = defaultdict(lambda: [0, 0])
    for i in real:
        by_type[key_map[i]["type"]][1] += 1
        by_type[key_map[i]["type"]][0] += i in good
    summary = {
        "run": run,
        "verdicts": len(verdicts),
        "malformed": malformed,
        "missing": len(key_map) - len(verdicts),
        "controls": {
            "total": len(ctrl),
            "detected": sum(verdicts[i]["correct"] == "no" for i in ctrl),
        },
        "real": {
            "reviewed": len(real),
            "good": len(good),
            "good_share": round(len(good) / max(len(real), 1), 3),
            "correct": dict(Counter(verdicts[i]["correct"] for i in real)),
            "standalone": dict(Counter(verdicts[i]["standalone"] for i in real)),
            "by_type": {
                t: {"good": a, "total": b, "share": round(a / b, 3)}
                for t, (a, b) in by_type.items()
            },
        },
    }
    if filter_good:
        recs = {r["qid"]: r for r in _read_jsonl(SYNTH_DIR / f"{run}.jsonl")}
        written = 0
        with (SYNTH_DIR / f"{run}.buone.jsonl").open("w", encoding="utf-8") as f:
            for i in sorted(good):
                qid = key_map[i].get("qid_question") or key_map[i]["qid_domanda"]
                r = dict(recs[qid])
                r["review"] = {
                    "reviewer": "llm",
                    "correct": verdicts[i]["correct"],
                    "standalone": verdicts[i]["standalone"],
                }
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                written += 1
        summary["written_good"] = written
    (out / "review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--run", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--batches", type=int, default=16)
    b = sub.add_parser("aggregate")
    b.add_argument("--run", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--filter", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.run, Path(args.out), args.batches)
    else:
        aggregate(args.run, Path(args.out), args.filter)
    return 0


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
