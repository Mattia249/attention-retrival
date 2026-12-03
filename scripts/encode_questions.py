"""Backbone hidden states for questions from one or more JSONL files into a SEPARATE torch cache.

Encodes questions with the truncated backbone (default template and ``max_tokens``, matching
``fast_eval``) and saves them to ``--cache`` in the same format as ``E.encode_dev_questions``:
``{"key": {"template", "max_tokens"}, "entries": {qid: (hidden bf16 cpu [n, H], start)}}``.

``--cache`` cannot be named ``questions.pt`` or ``domande.pt``: those names are reserved for the
hidden-dir caches used by ``fast_eval``, ``final_system``, and ``dump_candidates``, which this
script never modifies.

Questions already present in ``--cache`` are not re-encoded. If an existing file has a different
cache key, the script aborts without overwriting (to avoid dropping existing entries). The same
``qid`` with different question text across input files is an error because the cache is keyed by
``qid``.

Usage (GPU free, high priority):
  .venv/Scripts/python.exe -X utf8 scripts/encode_questions.py --questions <a.jsonl> \
      [--questions <b.jsonl> ...] --cache <dir>/questions-<name>.pt [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from final_system import _process_priority  # noqa: E402

FORBIDDEN_NAMES = ("domande.pt", "questions.pt")


def merge_questions(groups: list[list[dict]]) -> list[dict]:
    """One question per qid (first occurrence, preserving order); mismatched text raises."""
    by_qid: dict[str, dict] = {}
    for questions in groups:
        for q in questions:
            prev = by_qid.get(q["qid"])
            if prev is None:
                by_qid[q["qid"]] = q
            elif prev["question"] != q["question"]:
                raise SystemExit(f"qid {q['qid']!r} has conflicting question text across files")
    return list(by_qid.values())


def qids_in_cache(cache: Path, key: dict) -> set[str]:
    """Qids already cached: ``set()`` if file does not exist; error if cache key mismatches."""
    import torch

    if not cache.is_file():
        return set()
    data = torch.load(cache, weights_only=False)
    if "key" in data:
        if data["key"] != key:
            raise SystemExit(f"{cache}: key {data['key']} differs from {key}; refusing to overwrite")
        return set(data["entries"])
    legacy_key = {"template": key["template"], "max_token": key["max_tokens"]}
    if data.get("chiave") != legacy_key:
        raise SystemExit(
            f"{cache}: key {data.get('chiave')} differs from {legacy_key}; refusing to overwrite"
        )
    return set(data["voci"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--questions",
        action="append",
        required=True,
        metavar="JSONL",
        help="question JSONL file (repeatable)",
    )
    p.add_argument("--cache", required=True, metavar="FILE.pt", help="destination cache path")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    cache = Path(a.cache)
    if cache.suffix != ".pt":
        p.error("--cache must be a .pt file")
    if cache.name.lower() in FORBIDDEN_NAMES:
        p.error(
            f"--cache cannot be named {cache.name}: reserved for hidden-dir caches "
            "(fast_eval, final_system, dump_candidates)"
        )

    t_start = time.perf_counter()
    priority = _process_priority()  # before loading any model
    print("process priority (observed):", priority, flush=True)
    if priority != "high":
        print("WARNING: non-high priority. OBSERVED PRIORITY: " + priority.upper(), flush=True)

    from transformers import AutoTokenizer

    import cr
    from cr.gpu_guard import reject_if_strata_active
    from cr.model.backbone import Backbone
    from cr.paths import truncated_dir
    from cr.train import data as D
    from cr.train import fast_eval as E

    reject_if_strata_active("encode_questions")
    cfg = cr.config.load(ROOT / "configs", verbose=False)

    questions = merge_questions([D.read_jsonl(path) for path in a.questions])
    if not questions:
        raise SystemExit("no questions found in input files")
    key = {"template": D.QUERY_TEMPLATE, "max_tokens": D.MAX_QUERY_TOKENS}
    cached = qids_in_cache(cache, key)
    missing = [q for q in questions if q["qid"] not in cached]
    print(
        f"questions: {len(questions)} (from {len(a.questions)} file(s)); already cached: "
        f"{len(questions) - len(missing)}; new to encode: {len(missing)}",
        flush=True,
    )

    if missing:
        tok = AutoTokenizer.from_pretrained(
            cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
        )
        truncated_backbone = truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"
        bb = Backbone.from_copy(str(truncated_backbone), device=a.device, attn_impl="sdpa")
        # encode_dev_questions encodes only missing entries and rewrites the full cache
        E.encode_dev_questions(bb, tok, questions, cache=cache, device=a.device)
        print(f"encoded {len(missing)} new questions", flush=True)
    print(
        f"cache: {cache} ({'updated' if missing else 'unchanged'}); "
        f"seconds {time.perf_counter() - t_start:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
