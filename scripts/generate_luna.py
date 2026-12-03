"""Synthetic TRAINING question generation with Luna (agentflow ``pi``) instead of local Strata.

Changes only the execution backend, not the logic: ``p3`` prompt (``synth.gen_messages``) plus
``p3l2`` additions (``cr.data.luna_filters``: prompt rules 8-13, per-question ``key``/``scope``
self-check fields, literal defect filters from the ``pilota1`` audit, without ``month year``
edition cues extracted from passages), section context (``synth.window_context``), scope cues
(``synth.detect_scope``), ToC window skipping (``synth.is_index_window``), verbatim quote
verification on ``text.txt`` (``synth.find_quote``), multi-row table headers
(``synth.table_header_p3``), per-question filters (``synth.rejection_reasons_p3``), and
deduplication mirror ``synth.generate``. Only the execution loop differs: windows become
``agentflow`` tasks (one call per window, ``--questions-per-window`` questions per call) run
by ``cr.data.repair_run.run_tasks`` with ``budget.json`` caps, disk cache, registry ledger, and
circuit breaker (quota error -> ``PAUSE.json``, manual resume only); cached outputs are
reconstructed deterministically and idempotently (resuming never pays twice).

Documents: ``split == train`` (default) or, with ``--split dev`` (diagnostic test with identical
prompts and filters), ``split == dev``; both select ``ruolo == principale`` from
``data/splits/documents.csv`` minus ``esclusi_estrazione.json``. Disjointness is checked at every
startup (M3-S9-T1) and on every written record: train vs dev/test, and dev vs train/test (never
vs ``DEV_V1``, which is dev itself).

Working directory: ``data/synth/<split>-p3-luna-<run>/`` containing ``lavoro/`` (``budget.json``,
``cache.jsonl``, ``registro.jsonl`` / ``registry.jsonl``, ``PAUSE.json``), ``run.json`` (locked
parameters including split; resuming with mismatched parameters is rejected),
``<split>-p3-luna-<run>.jsonl`` (questions), ``.tentativi.jsonl`` (per-window log), and
``riepilogo.json``. Runs from one prompt version cannot be resumed under another.

Subcommands:
  run             windows -> Luna calls -> questions. ``--dry-run`` prints counts/estimates only.
                  Exit codes: 0 all done, 3 stopped by policy (caps, STOP, PAUSE, breaker),
                  4 calls finished with missing windows (re-run), 1 error, 2 bad usage.
  rebuild         rewrite outputs from cache with zero model calls.
  estimate        kept questions/window, tokens/kept question, extrapolation to ``--target``.
  overlap         lexical question/gold-window overlap (like ``cr.eval.difficulty``) vs dev.
                  Train split only.
  quality-sample  blind audit by Terra (``gpt_review_pass2`` rubric) on ``--n`` kept questions
                  (``--source checked`` samples survivors of ``terra-check``).
  terra-check     OPTIONAL, off by default: Terra blindly re-judges every kept question and
                  drops on rule A|B (``--rule ABC`` also drops non-standalone); separate budget.
  replay          replay offline p3l2 literal filters on kept questions of an audited run
                  (zero model calls). Train split only.

Pilot and full runs share the same command: ``--pilot N`` (with ``--max-windows``, default 300)
caps scope; ``--max-calls`` / ``--max-tokens`` are cumulative on the run ledger. No GPU, no commits.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import luna_filters as LF  # noqa: E402
from cr.data import repair as R  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402
from cr.data import synth  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTS_CSV = ROOT / "data" / "splits" / "documents.csv"
EXCLUDED_JSON = ROOT / "data" / "splits" / "esclusi_estrazione.json"
EXTRACTED_DIR = ROOT / "data" / "extracted"
OUT_ROOT = ROOT / "data" / "synth"
DEV_V1 = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
DEV_DIFFICULTY = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "fase2" / "difficolta_bm25.jsonl"
PASS2_SCRIPT = Path(__file__).resolve().parent / "gpt_review_pass2.py"

PROMPT_VERSION = LF.VERSION  # "p3l2": p3 + rules 8-13 & luna_filters; pilota1 remains "p3"
PROMPT_BASE = "p3"
MODEL = R.MODEL_LUNA
THINKING = "low"
AUDIT_MODEL = R.MODEL_TERRA
AUDIT_THINKING = "medium"
RUN_PREFIX = "train-p3-luna-"
RUN_PREFIX_DEV = "dev-p3-luna-"
ALLOWED_SPLITS = ("train", "dev")
MAX_PARALLEL = 16  # 24 and 50 triggered "Rate limit exceeded"
TIMEOUT_S = 300
OUTPUT_TOKENS_PER_QUESTION = 110  # dry-run output estimate (question + quote)
PILOT_WINDOWS = 300
DEFAULT_BUDGET = {"calls": 400, "tokens": 3_000_000, "calls_per_hour": 1500}
LOCKED_KEYS = (
    "prompt_version",
    "questions_per_window",
    "window_tokens",
    "model",
    "thinking",
    "split",
)
# Legacy run.json field aliases for resuming pre-English runs (blocco1, blocco2, pilota2)
LEGACY_LOCKED_ALIASES = {
    "questions_per_window": "domande_per_finestra",
    "window_tokens": "token_finestra",
    "model": "modello",
}
LEGACY_DEFAULTS = {"split": "train"}
DEV_AUDIT_BASELINE = (
    "Blind Claude subagent audit on dev (docs/02-data-formats.md): before pass-2 8/134 severe "
    "(6.0%), after filter 1/100 (1.0%). Sol severity is strict on standalone quality: do not "
    "compare raw rates directly with Terra."
)

if sys.stdout and sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(p: Path) -> list[dict]:
    return synth._read_jsonl(p)  # noqa: SLF001 (shares tolerant reader with synth.generate)


# ------------------------------------------------------------------------------------- documents


def verify_disjointness(
    train: set[str],
    eval_ids: set[str],
    train_groups=(),
    eval_groups=(),
    name_a: str = "training",
    name_b: str = "dev/test",
) -> None:
    """M3-S9-T1: ensure documents and groups in ``name_a`` never appear in ``name_b``."""
    common = sorted(train & eval_ids)
    if common:
        raise ValueError(
            f"documents from {name_a} present in {name_b}: {common[:5]} ({len(common)})"
        )
    g_common = sorted(set(train_groups) & set(eval_groups))
    if g_common:
        raise ValueError(
            f"groups from {name_a} present in {name_b}: {g_common[:5]} ({len(g_common)})"
        )


def document_sets(split: str = "train") -> tuple[list[dict], set[str]]:
    """Return ``(usable_rows, disjoint_other_doc_ids)`` for ``split`` (``train`` or ``dev``).

    ``train`` checks against ``dev``, ``test``, and frozen dev (``DEV_V1``).
    ``dev`` checks against ``train`` and ``test`` (all rows, including easy-control contracts),
    excluding ``DEV_V1`` since it is dev itself.
    """
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split {split!r} not allowed: {ALLOWED_SPLITS}")
    excluded = (
        set(json.loads(EXCLUDED_JSON.read_text("utf-8")).get("esclusi", {}))
        if EXCLUDED_JSON.is_file()
        else set()
    )
    with DOCUMENTS_CSV.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if split == "dev":
        dev = [
            r
            for r in rows
            if r["split"] == "dev" and r["ruolo"] == "principale" and r["doc_id"] not in excluded
        ]
        others = {r["doc_id"] for r in rows if r["split"] in ("train", "test")}
        verify_disjointness(
            {r["doc_id"] for r in dev},
            others,
            {r["gruppo"] for r in dev},
            {r["gruppo"] for r in rows if r["split"] in ("train", "test")},
            name_a="dev",
            name_b="train/test",
        )
        return dev, others
    train = [
        r
        for r in rows
        if r["split"] == "train" and r["ruolo"] == "principale" and r["doc_id"] not in excluded
    ]
    eval_ids = {r["doc_id"] for r in rows if r["split"] in ("dev", "test")}
    eval_ids |= {r["doc_id"] for r in read_jsonl(DEV_V1)}
    eval_groups = {r["gruppo"] for r in rows if r["split"] in ("dev", "test")}
    verify_disjointness(
        {r["doc_id"] for r in train},
        eval_ids,
        {r["gruppo"] for r in train},
        eval_groups,
    )
    return train, eval_ids


def load_train(split: str = "train") -> list[synth.SynthDoc]:
    """Load documents for ``split`` (``train`` or ``dev``) with text and metadata; tables load lazily."""
    manifest: dict[str, dict] = {}
    if MANIFEST.is_file():
        for r in read_jsonl(MANIFEST):
            manifest.setdefault(r["doc_id"], r)
    rows, _ = document_sets(split)
    docs = []
    for r in sorted(rows, key=lambda x: x["doc_id"]):
        doc_dir = EXTRACTED_DIR / r["doc_id"]
        if not (doc_dir / "text.txt").is_file():
            raise FileNotFoundError(f"missing extracted text for {r['doc_id']}: {doc_dir}")
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.SynthDoc(
                doc_id=r["doc_id"],
                text=(doc_dir / "text.txt").read_text("utf-8"),
                # Preserve Italian keys inside meta expected by cr.data.synth and luna_filters
                meta={
                    "emittente": m.get("emittente") or m.get("issuer") or r.get("emittente"),
                    "titolo": m.get("titolo") or m.get("title"),
                    "anno": m.get("anno") if "anno" in m else m.get("year"),
                    "tipo": m.get("tipo") or m.get("type") or r.get("tipo"),
                },
                lang=r["lingua"],
                split=split,
                directory=doc_dir,
            )
        )
    return docs


def complete_tables(d: synth.SynthDoc) -> None:
    if d.directory is not None and not d.table_rows:
        d.table_rows = synth.table_rows(d.directory)
        d.headers = synth.table_headers(d.directory)


def free_doc(d: synth.SynthDoc) -> None:
    d.table_rows, d.headers, d._ctx = [], {}, None  # noqa: SLF001


def doc_type(d: synth.SynthDoc) -> str:
    return str(d.meta.get("tipo") or d.meta.get("type") or "?")


def stratify(docs: list[synth.SynthDoc], n: int, seed: int) -> list[synth.SynthDoc]:
    """Sample ``n`` documents stratified by ``(lang, type)`` with largest-remainder quotas."""
    if n >= len(docs):
        return list(docs)
    strata: dict[tuple[str, str], list[synth.SynthDoc]] = defaultdict(list)
    for d in sorted(docs, key=lambda x: x.doc_id):
        strata[(d.lang, doc_type(d))].append(d)
    keys = sorted(strata)
    total = len(docs)
    quotas = {k: n * len(strata[k]) // total for k in keys}
    remainders = sorted(keys, key=lambda k: (-(n * len(strata[k]) % total), k))
    for k in remainders[: n - sum(quotas.values())]:
        quotas[k] += 1
    if n >= len(keys):
        for k in keys:
            if quotas[k] == 0:
                largest = max(keys, key=lambda x: (quotas[x], x))
                quotas[largest] -= 1
                quotas[k] = 1
    rng = random.Random(seed)
    picked: list[synth.SynthDoc] = []
    for k in keys:
        picked += rng.sample(strata[k], min(quotas[k], len(strata[k])))
    return sorted(picked, key=lambda x: x.doc_id)


# -------------------------------------------------------------------------------- windows & tasks


class WindowItem:
    """One planned window: document, window span, prompt text, and context lines."""

    __slots__ = ("context", "d", "index", "prompt", "win")

    def __init__(self, d, win, index, prompt, context):
        self.d, self.win, self.index, self.prompt, self.context = d, win, index, prompt, context

    @property
    def tid(self) -> str:
        # Single '_' before G ensures chunk_tasks treats each window as its own DAG item
        return f"{self.d.doc_id}-{self.win.start}-{self.win.end}_G"


def window_prompt(d: synth.SynthDoc, win: synth.Window, n: int, context: list[str]) -> str:
    """Render full ``p3l2`` prompt (system + user) as a single string for cache keying."""
    passage = d.text[win.start : win.end]
    msg = synth.gen_messages(
        d.meta,
        passage,
        d.lang,
        n,
        version=PROMPT_BASE,
        context=context,
        scope=LF.scope_without_editions(synth.detect_scope([*context, passage])),
    )
    system = LF.instructions_p3l2(d.lang, msg[0]["content"])
    return "\n\n".join([system, msg[1]["content"]])


def _windows_to_run(docs, window_tokens, per_doc, seed, exclude):
    """Like ``synth.plan_windows``; with ``exclude``, picks ``per_doc`` sparse unexcluded windows."""
    if not exclude:
        return synth.plan_windows(
            docs, window_tokens=window_tokens, per_doc=per_doc, seed=seed
        )
    all_wins = synth.plan_windows(docs, window_tokens=window_tokens, per_doc=10**9, seed=seed)
    by_doc: dict[str, list] = {}
    for d, w in all_wins:
        if w.wid not in exclude:
            by_doc.setdefault(d.doc_id, []).append((d, w))
    out = []
    for lst in by_doc.values():
        lst.sort(key=lambda x: x[1].start)
        if len(lst) > per_doc:
            step = len(lst) / per_doc
            lst = [lst[int(i * step)] for i in range(per_doc)]
        out.extend(lst)
    return out


def excluded_windows(a: argparse.Namespace) -> frozenset[str]:
    """Window IDs already attempted in runs specified via ``--exclude-runs``."""
    ids: set[str] = set()
    for name in getattr(a, "exclude_runs", None) or []:
        pre = run_prefix(a)
        p = Path(a.out_root) / f"{pre}{name}" / f"{pre}{name}.tentativi.jsonl"
        ids |= {r["wid"] for r in read_jsonl(p) if r.get("wid")}
    return frozenset(ids)


def plan(
    docs: list[synth.SynthDoc],
    *,
    window_tokens: int,
    per_doc: int,
    seed: int,
    questions_per_window: int,
    max_windows: int | None,
    exclude: frozenset[str] = frozenset(),
) -> list[WindowItem]:
    """Plan windows in document order matching ``synth.generate``, skipping ToC windows."""
    planned: list[tuple[synth.SynthDoc, synth.Window, bool]] = []
    calls = 0
    for d, win in _windows_to_run(docs, window_tokens, per_doc, seed, exclude):
        if max_windows is not None and calls >= max_windows:
            break
        is_idx = synth.is_index_window(d.text[win.start : win.end])
        planned.append((d, win, is_idx))
        calls += 0 if is_idx else 1
    order = {d.doc_id: i for i, d in enumerate(docs)}
    planned.sort(key=lambda x: (order[x[0].doc_id], x[1].start))
    items: list[WindowItem] = []
    for _doc_id, grp in itertools.groupby(planned, key=lambda x: x[0].doc_id):
        grp_list = list(grp)
        for d, win, is_idx in grp_list:
            if is_idx:
                items.append(WindowItem(d, win, True, "", []))
                continue
            context = synth.window_context(d, win)
            items.append(
                WindowItem(
                    d,
                    win,
                    False,
                    window_prompt(d, win, questions_per_window, context),
                    context,
                )
            )
        free_doc(grp_list[0][0])  # layout parquet reloads lazily only if needed
    return items


def tasks_for(items: list[WindowItem]) -> list[dict]:
    return [
        {
            "id": v.tid,
            "prompt": v.prompt,
            "model": MODEL,
            "thinking": THINKING,
            "tools": ["none"],
            "timeout": TIMEOUT_S,
            "retries": 0,
        }
        for v in items
        if not v.index
    ]


def valid_response(output: str) -> bool:
    obj = synth.extract_json(output)
    return bool(obj) and bool(synth.pairs_from_response(obj))


def validate(_tid: str, output: str) -> bool:
    return valid_response(output)


@contextlib.contextmanager
def quota_with_json(valid_fn: Callable[[str], bool] = valid_response) -> Iterator[None]:
    """Prevent ``is_quota_error`` from tripping on numeric quotes containing '429'."""
    original = RR.is_quota_error

    def is_quota_error(text):
        if text and valid_fn(text.strip()):
            return False
        return original(text)

    RR.is_quota_error = is_quota_error
    try:
        yield
    finally:
        RR.is_quota_error = original


# ------------------------------------------------------------------------------ window -> questions


def process_window(
    d: synth.SynthDoc,
    win: synth.Window,
    raw: str,
    *,
    run_name: str,
    model: str,
    context: list[str],
    seen: set[str],
) -> tuple[list[dict], dict]:
    """Apply ``synth.generate`` (p3) + ``luna_filters`` (p3l2) to one received window response."""
    passage = d.text[win.start : win.end]
    obj = synth.extract_json(raw)
    row = {
        "wid": win.wid,
        "doc_id": d.doc_id,
        "pages": list(win.pages),
        "version": PROMPT_VERSION,
        "raw": raw[:8000],
        "proposed": 0,
        "accepted": 0,
        "rejections": [],
        "reasons": {},
    }
    if obj is None:
        row["rejections"].append("invalid_json")
    accepted: list[dict] = []
    pairs = synth.pairs_from_response(obj or {})
    fields = LF.self_check_fields(obj)  # same order and filtering as pairs_from_response
    assert len(fields) == len(pairs)
    for (question, quote), auto in zip(pairs, fields, strict=True):
        row["proposed"] += 1
        span = synth.find_quote(d.text, win, quote)
        reasons = [] if span else ["quote_not_found"]
        qtype, head = "puntuale", None
        if span:
            qtype = synth.answer_type(span, d.table_rows)
            if qtype == "tabella":
                head = (
                    synth.table_header_p3(d, span)
                    if d.context() is not None
                    else synth.answer_header(span, d.headers)
                )
        reasons += synth.rejection_reasons_p3(
            question,
            quote,
            d.lang,
            passage=passage,
            context=context,
            meta=d.meta,
            qtype=qtype,
            header_text=d.text[head[0] : head[1]] if head else None,
        )
        if span:  # p3l2 filters inspect the verbatim matched quote in text.txt
            cited_text = d.text[span[0] : span[1]]
            header_txt = d.text[head[0] : head[1]] if head else None
            reasons += LF.deterministic_reasons(
                question,
                cited_text,
                qtype=qtype,
                header_text=header_txt,
                meta=d.meta,
                context=context,
                passage=passage,
            )
            reasons += LF.self_check_reasons(question, cited_text, auto, header_txt)
        if synth._key(question).lower() in seen:  # noqa: SLF001
            reasons.append("duplicate")
        if reasons:
            row["rejections"].append(
                {
                    "question": question[:300],
                    "quote": quote[:300],
                    "key": (auto or {}).get("key"),
                    "scope": (auto or {}).get("scope"),
                    "reasons": reasons,
                }
            )
            continue
        qid = (
            "sy-"
            + hashlib.sha1(f"{run_name}:{d.doc_id}:{span}:{question}".encode()).hexdigest()[:10]
        )
        # Preserve on-disk JSONL question schema expected by downstream loaders/trainers
        accepted.append(
            {
                "qid": qid,
                "doc_id": d.doc_id,
                "type": qtype,
                "question": question,
                "answer_char_spans": [list(span)] + ([list(head)] if head else []),
                "answer_text": d.text[span[0] : span[1]],
                "header_text": d.text[head[0] : head[1]] if head else None,
                "hop2": None,
                "lingua": d.lang,
                "generator": {
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "temperature": None,
                    "context_lines": context,
                    "self_check": auto,
                },
                "finestra": [win.start, win.end],
                "pagine": list(win.pages),
                "teacher_filter": None,
                "split": d.split,
            }
        )
        seen.add(synth._key(question).lower())  # noqa: SLF001
        row["accepted"] += 1
    counts = Counter(m for s in row["rejections"] if isinstance(s, dict) for m in s["reasons"])
    if obj is None:
        counts["invalid_json"] += 1
    row["reasons"] = dict(counts)
    return accepted, row


def registry_rows_by_id(work_dir: Path) -> dict[str, dict]:
    """Latest ``ok`` registry row per task ID (supporting both English and legacy Italian keys)."""
    out: dict[str, dict] = {}
    for r in RR.Registry(RR._registry_path(work_dir)).rows():  # noqa: SLF001
        if r.get("status", r.get("stato")) == "ok":
            out[r["id"]] = r
    return out


def rebuild(
    items: list[WindowItem], work_dir: Path, rname: str, allowed_doc_ids: set[str]
) -> tuple[list[dict], list[dict], dict]:
    """Re-read cached window responses and deterministically rebuild questions per document."""
    cache = RR.Cache(work_dir / "cache.jsonl")
    reg = registry_rows_by_id(work_dir)
    questions: list[dict] = []
    log: list[dict] = []
    seen: set[str] = set()
    missing = 0
    by_doc: dict[str, list[WindowItem]] = defaultdict(list)
    for v in items:
        by_doc[v.d.doc_id].append(v)
    for _doc, grp in by_doc.items():
        d = grp[0].d
        complete_tables(d)
        for v in grp:
            if v.index:
                log.append(
                    {
                        "wid": v.win.wid,
                        "doc_id": d.doc_id,
                        "pages": list(v.win.pages),
                        "version": PROMPT_VERSION,
                        "proposed": 0,
                        "accepted": 0,
                        "rejections": ["index_window"],
                        "reasons": {"index_window": 1},
                        "tokens": None,
                    }
                )
                continue
            raw = cache.get(RR.cache_key(MODEL, THINKING, v.prompt))
            if raw is None:
                missing += 1
                continue
            acc, row = process_window(
                d,
                v.win,
                raw,
                run_name=rname,
                model=MODEL,
                context=v.context,
                seen=seen,
            )
            r = reg.get(v.tid)
            row.update(
                {
                    "tokens": r.get("tokens", r.get("token")) if r else None,
                    "tokens_in": r.get("in") if r else None,
                    "tokens_out": r.get("out") if r else None,
                    "tokens_reasoning": r.get("reasoning", r.get("ragionamento")) if r else None,
                    "seconds": r.get("dur") if r else None,
                    "prompt_chars": len(v.prompt),
                }
            )
            for q in acc:
                if q["doc_id"] not in allowed_doc_ids:
                    raise AssertionError(f"record outside target split: {q['qid']} {q['doc_id']}")
            questions += acc
            log.append(row)
        free_doc(d)
    reasons: Counter = Counter()
    for r in log:
        reasons.update(r["reasons"])
    stat = {
        "windows_planned": len(items),
        "index_windows": sum(1 for v in items if v.index),
        "windows_with_result": sum(1 for r in log if r["rejections"] != ["index_window"]),
        "windows_missing": missing,
        "invalid_json": sum(1 for r in log if "invalid_json" in r["reasons"]),
        "proposed": sum(r["proposed"] for r in log),
        "accepted": len(questions),
        "rejection_reasons": dict(reasons.most_common()),
        "types": dict(Counter(q["type"] for q in questions)),
        "languages": dict(Counter(q["lingua"] for q in questions)),
        "docs_with_questions": len({q["doc_id"] for q in questions}),
    }
    return questions, log, stat


# -------------------------------------------------------------------------------------- run & dir


def split_of(a: argparse.Namespace) -> str:
    """Command split, defaulting to ``train`` when absent from older test namespaces."""
    return getattr(a, "split", "train")


def run_prefix(a: argparse.Namespace) -> str:
    """``train-p3-luna-`` (default) or ``dev-p3-luna-`` with ``--split dev``."""
    return RUN_PREFIX_DEV if split_of(a) == "dev" else RUN_PREFIX


def run_dir(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{run_prefix(a)}{a.run}"


def run_name(a: argparse.Namespace) -> str:
    return f"{run_prefix(a)}{a.run}"


def locked_params(a: argparse.Namespace) -> dict:
    return {
        "prompt_version": PROMPT_VERSION,
        "questions_per_window": a.questions_per_window,
        "window_tokens": a.window_tokens,
        "model": MODEL,
        "thinking": THINKING,
        "split": split_of(a),
    }


def _get_locked_value(old: dict, key: str):
    if key in old:
        return old[key]
    alias = LEGACY_LOCKED_ALIASES.get(key)
    if alias and alias in old:
        return old[alias]
    return LEGACY_DEFAULTS.get(key)


def locked_diff(old: dict, new: dict) -> dict:
    """Return changed locked parameters: ``{key: (value_in_run_json, new_value)}``."""
    return {k: (_get_locked_value(old, k), new[k]) for k in LOCKED_KEYS if _get_locked_value(old, k) != new[k]}


def check_lock(folder: Path, a: argparse.Namespace) -> None:
    """Enforce ``run.json`` lock on prompt version, window size, questions/window, model, and split."""
    p = folder / "run.json"
    new = locked_params(a)
    if p.is_file():
        old = json.loads(p.read_text("utf-8"))
        diff = locked_diff(old, new)
        if diff:
            raise ValueError(
                f"run {a.run!r} is locked to different parameters {diff}: use a new --run name"
            )
        sel_aliases = {
            "seed": "seme",
            "pilot": "piloto",
            "max_windows": "max_finestre",
            "windows_per_doc": "finestre_per_documento",
        }
        old_sel = {k: old.get(k, old.get(alias)) for k, alias in sel_aliases.items()}
        new_sel = {k: getattr(a, k) for k in sel_aliases}
        if old_sel != new_sel:
            print(f"WARNING: selection differs from previous run {old_sel} -> {new_sel}", flush=True)
        for r in read_jsonl(folder / f"{run_name(a)}.jsonl")[:50]:
            if r.get("generator", {}).get("prompt_version") != PROMPT_VERSION:
                raise ValueError(f"run {a.run!r} already has rows from another prompt version")
    else:
        old = {"created": _now()}
    info = {
        **old,
        **new,
        "seed": a.seed,
        "pilot": a.pilot,
        "max_windows": a.max_windows,
        "windows_per_doc": a.windows_per_doc,
        "last_started": _now(),
    }
    write_json_atomic(p, info)


def run_budget(work_dir: Path, a: argparse.Namespace) -> RR.Budget:
    """Resolve run budget: explicit CLI overrides > existing ``budget.json`` > defaults."""
    p = work_dir / "budget.json"
    b = RR.Budget.from_file(p) if p.is_file() else RR.Budget(sol_calls=0, **DEFAULT_BUDGET)
    if a.max_calls is not None:
        b.calls = a.max_calls
    if a.max_tokens is not None:
        b.tokens = a.max_tokens
    if a.max_calls_per_hour is not None:
        b.calls_per_hour = a.max_calls_per_hour
    b.sol_calls = 0  # Luna/Terra only; never dispatch Sol during generation
    work_dir.mkdir(parents=True, exist_ok=True)
    b.save(p)
    return b


def select(
    a: argparse.Namespace, docs: list[synth.SynthDoc]
) -> tuple[list, int | None, int]:
    """Return ``(selected_docs, max_windows, windows_per_doc)``."""
    max_win = a.max_windows
    picked = docs
    if a.pilot:
        picked = stratify(docs, a.pilot, a.seed)
        max_win = max_win or PILOT_WINDOWS
    per_doc = a.windows_per_doc
    if not per_doc:
        per_doc = math.ceil(1.3 * max_win / max(len(picked), 1)) + 1 if a.pilot else 10**9
    return picked, max_win, per_doc


def dry_estimate(items: list[WindowItem], a: argparse.Namespace, budget: RR.Budget | None) -> dict:
    calls = [v for v in items if not v.index]
    tin = sum(int(len(v.prompt) / 3.5) for v in calls)
    tout = len(calls) * a.questions_per_window * OUTPUT_TOKENS_PER_QUESTION
    driver_est = sum(RR.estimate_tokens(v.prompt, MODEL) for v in calls)
    return {
        "windows": len(items),
        "index_windows_skipped": len(items) - len(calls),
        "calls": len(calls),
        "estimated_input_tokens": tin,
        "estimated_output_tokens": tout,
        "driver_estimated_tokens": driver_est,
        "max_proposed": len(calls) * a.questions_per_window,
        "documents": len({v.d.doc_id for v in items}),
        "budget": None if budget is None else vars(budget),
        "within_budget": None
        if budget is None
        else (len(calls) <= budget.calls and tin + tout <= budget.tokens),
    }


def cmd_run(a: argparse.Namespace, executor: Callable | None = None) -> int:
    docs = load_train(split_of(a))
    allowed_ids = {d.doc_id for d in docs}
    picked, max_win, per_doc = select(a, docs)
    items = plan(
        picked,
        window_tokens=a.window_tokens,
        per_doc=per_doc,
        seed=a.seed,
        questions_per_window=a.questions_per_window,
        max_windows=max_win,
        exclude=excluded_windows(a),
    )
    folder = run_dir(a)
    work_dir = folder / "lavoro"
    budget = None
    if a.dry_run:
        if (work_dir / "budget.json").is_file():
            budget = RR.Budget.from_file(work_dir / "budget.json")
        else:
            budget = RR.Budget(sol_calls=0, **DEFAULT_BUDGET)
            for k, v in (
                ("calls", a.max_calls),
                ("tokens", a.max_tokens),
                ("calls_per_hour", a.max_calls_per_hour),
            ):
                if v is not None:
                    setattr(budget, k, v)
        n_win = {
            d.doc_id: len(synth.doc_windows(d.doc_id, d.text, window_tokens=a.window_tokens))
            for d in docs
        }
        print_dry_run(a, docs, picked, n_win, items, budget, per_doc, max_win)
        return 0
    check_lock(folder, a)
    budget = run_budget(work_dir, a)
    tasks = tasks_for(items)
    print(
        f"run {a.run}: {len(picked)} docs, {len(items)} windows ({len(tasks)} calls, "
        f"{len(items) - len(tasks)} index skipped); budget {vars(budget)}",
        flush=True,
    )
    res = {"stopped": None, "executed": 0, "cached": 0}
    try:
        with quota_with_json():
            res = RR.run_tasks(
                tasks,
                work_dir,
                budget,
                max_parallel=min(a.max_parallel, MAX_PARALLEL),
                chunk_size=a.chunk_size,
                executor=executor,
                validator=validate,
                check_strata=False,
                tier="genera",
            )
    finally:
        stat = write_outputs(a, items, allowed_ids)
    stat.update(
        {
            "stopped": res["stopped"],
            "executed_now": res["executed"],
            "cached_now": res["cached"],
        }
    )
    stat["registry"] = RR.Registry(RR._registry_path(work_dir)).totals()  # noqa: SLF001
    write_json_atomic(folder / "riepilogo.json", {"updated": _now(), **stat})
    print(json.dumps(stat, ensure_ascii=False, indent=2), flush=True)
    if res["stopped"]:
        return 3
    return 4 if stat["windows_missing"] else 0


def write_outputs(a: argparse.Namespace, items: list[WindowItem], allowed_ids: set[str]) -> dict:
    folder = run_dir(a)
    questions, log, stat = rebuild(items, folder / "lavoro", run_name(a), allowed_ids)
    write_jsonl_atomic(folder / f"{run_name(a)}.jsonl", questions)
    write_jsonl_atomic(folder / f"{run_name(a)}.tentativi.jsonl", log)
    return stat


def print_dry_run(a, docs, picked, n_win, items, budget, per_doc, max_win) -> None:
    s = dry_estimate(items, a, budget)
    totals = sorted(n_win.values())
    if split_of(a) == "dev":
        label, others, scope_name = "dev documents", "train/test", "dev"
    else:
        label, others, scope_name = "training documents", "dev/test", "training"
    print(f"{label}: {len(docs)} (disjoint from {others}: verified)")
    print(
        f"~{a.window_tokens}-token windows across {scope_name}: {sum(totals)} "
        f"(per doc: median {totals[len(totals) // 2]}, max {totals[-1]})"
    )
    for cap in (25, 50, 100, 200):
        print(f"  capped at {cap} windows/doc: {sum(min(n, cap) for n in totals)}")
    print(
        f"full-run ceiling: windows x {a.questions_per_window} proposed = "
        f"{sum(totals) * a.questions_per_window} (kept yield is a fraction: measure with --pilot)"
    )
    sel = "full" if not a.pilot else f"pilot {a.pilot} docs, max {max_win} windows"
    print(f"selection: {sel}; windows/doc {per_doc if per_doc < 10**8 else 'all'}")
    for k, v in s.items():
        print(f"  {k}: {v}")
    if items:
        first = next((v for v in items if not v.index), None)
        if first:
            print(f"  sample task id: {first.tid}; prompt {len(first.prompt)} chars")


# ---------------------------------------------------------------------------- rebuild / estimate


def check_run_version(folder: Path) -> None:
    """Refuse to rebuild a run produced by a different prompt version (cache is prompt-keyed)."""
    p = folder / "run.json"
    if p.is_file():
        v = json.loads(p.read_text("utf-8")).get("prompt_version")
        if v != PROMPT_VERSION:
            raise ValueError(
                f"run in {folder.name} uses prompt version {v!r}, code expects {PROMPT_VERSION!r}: "
                "refusing rebuild (would mismatch prompt/cache); use a new --run name"
            )


def cmd_rebuild(a: argparse.Namespace) -> int:
    check_run_version(run_dir(a))
    docs = load_train(split_of(a))
    picked, max_win, per_doc = select(a, docs)
    items = plan(
        picked,
        window_tokens=a.window_tokens,
        per_doc=per_doc,
        seed=a.seed,
        questions_per_window=a.questions_per_window,
        max_windows=max_win,
        exclude=excluded_windows(a),
    )
    stat = write_outputs(a, items, {d.doc_id for d in docs})
    print(json.dumps(stat, ensure_ascii=False, indent=2))
    return 0


def mean_se(v: list[float]) -> tuple[float, float]:
    if not v:
        return 0.0, 0.0
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in v) / (len(v) - 1)
    return m, math.sqrt(var / len(v))


def compute_estimate(
    log: list[dict], registry: list[dict], target: int, available_windows: int | None
) -> dict:
    """Estimate yield, tokens/kept question, and resource requirements for ``target``."""
    calls = [
        r
        for r in log
        if r.get("rejections", r.get("scarti")) not in (["index_window"], ["finestra_di_indice"])
    ]
    n_idx = len(log) - len(calls)
    kept = [r["accepted"] if "accepted" in r else r["accettate"] for r in calls]
    if not calls or not sum(kept):
        return {"error": "no windows with kept questions: nothing to extrapolate"}
    kpw, se = mean_se([float(x) for x in kept])
    reg = [r for r in registry if r.get("tier", r.get("livelli", "r1")) != "audit"]
    ok = [r for r in reg if r.get("status", r.get("stato")) == "ok"]
    tok = [(r.get("tokens") if "tokens" in r else r.get("token")) or 0 for r in ok]
    tok_per_call = sum(tok) / len(tok) if tok else None
    per_kept = sum(tok) / sum(kept) if tok and sum(kept) else None
    overhead = len(reg) / len(ok) if ok else 1.0  # paid calls per succeeded call
    idx_share = n_idx / len(log) if log else 0.0
    windows_needed = math.ceil(target / kpw)
    calls_needed = math.ceil(windows_needed * overhead)
    proposed_total = sum(r["proposed"] if "proposed" in r else r["proposte"] for r in calls)
    out = {
        "target": target,
        "windows_with_calls": len(calls),
        "index_windows": n_idx,
        "kept": sum(kept),
        "kept_per_window": round(kpw, 3),
        "kept_per_window_se": round(se, 3),
        "windows_with_zero_kept": sum(1 for x in kept if x == 0),
        "proposed_per_window": round(proposed_total / len(calls), 2),
        "kept_over_proposed": round(sum(kept) / max(proposed_total, 1), 3),
        "tokens_per_call": None if tok_per_call is None else round(tok_per_call),
        "tokens_per_kept_question": None if per_kept is None else round(per_kept),
        "paid_calls_per_success": round(overhead, 3),
        "index_window_share": round(idx_share, 3),
        "windows_needed": windows_needed,
        "calls_needed": calls_needed,
        "tokens_needed": None if tok_per_call is None else round(calls_needed * tok_per_call),
    }
    if available_windows is not None:
        usable = round(available_windows * (1 - idx_share))
        out["available_training_windows"] = available_windows
        out["estimated_usable_windows"] = usable
        out["question_ceiling"] = round(usable * kpw)
        out["target_reachable_with_all_windows"] = usable * kpw >= target
    out["warning"] = (
        "pilot samples sparse windows evenly: full-run yield weighs longer docs (contracts/manuals) "
        "more heavily; inspect breakdown by type before trusting extrapolation."
    )
    return out


def cmd_estimate(a: argparse.Namespace) -> int:
    folder = run_dir(a)
    log = read_jsonl(folder / f"{run_name(a)}.tentativi.jsonl")
    if not log:
        print("no window log found: run 'run' (or 'rebuild') first", file=sys.stderr)
        return 1
    available = None
    try:
        docs = load_train(split_of(a))
        available = sum(
            len(synth.doc_windows(d.doc_id, d.text, window_tokens=a.window_tokens))
            for d in docs
        )
    except (OSError, ValueError, KeyError) as e:
        print(f"(available windows skipped: {e})", file=sys.stderr)
    reg = RR.Registry(RR._registry_path(folder / "lavoro")).rows()  # noqa: SLF001
    res = compute_estimate(log, reg, a.target, available)
    questions = read_jsonl(folder / f"{run_name(a)}.jsonl")
    res["questions_by_type"] = dict(Counter(q["type"] for q in questions))
    res["questions_by_lang"] = dict(Counter(q["lingua"] for q in questions))
    write_json_atomic(folder / "stima.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if "error" not in res else 1


# --------------------------------------------------------------------------------- overlap


def _difficulty():
    from cr.eval import difficulty

    return difficulty


def _dev_reference() -> dict | None:
    rows = read_jsonl(DEV_DIFFICULTY)
    if not rows:
        return None
    out: dict = {"n": len(rows)}
    for w in ("w512", "w2048"):
        v = [r[w] for r in rows if w in r]
        win_ov = [
            x.get("window_overlap", x.get("sovrapposizione_finestra"))
            for x in v
            if x.get("window_overlap", x.get("sovrapposizione_finestra")) is not None
        ]
        ans_ov = [
            x.get("answer_overlap", x.get("sovrapposizione_risposta"))
            for x in v
            if x.get("answer_overlap", x.get("sovrapposizione_risposta")) is not None
        ]
        out[w] = {
            "mean_window_overlap": round(sum(win_ov) / max(len(win_ov), 1), 3),
            "trivial_copy_share": round(
                sum(1 for x in v if x.get("trivial_copy", x.get("copia_banale"))) / len(v), 3
            ),
            "mean_answer_overlap": round(sum(ans_ov) / max(len(ans_ov), 1), 3),
            "answer_copy_share": round(
                sum(1 for x in v if x.get("answer_copy", x.get("copia_risposta"))) / len(v), 3
            ),
        }
    return out


def overlaps(questions: list[dict], texts: Callable[[str], str]) -> list[dict]:
    """Per-question share of stemmed content terms inside gold windows (w512/w2048) and answer."""
    dif = _difficulty()
    stemmers = {lg: dif.create_stemmer(lg) for lg in ("it", "en")}
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        by_doc[q["doc_id"]].append(q)
    out = []
    for doc_id, qs in by_doc.items():
        text = texts(doc_id)
        ti = dif.indexable_text(text)
        windows = {w: dif.text_windows(ti, dif.chars_from_tokens(w)) for w in (512, 2048)}
        tok_cache: dict[tuple[int, int], list[str]] = {}
        for q in qs:
            lg = q["lingua"] if q["lingua"] in stemmers else "en"
            tq = dif.tokenize([q["question"]], lg, stemmers[lg])[0]
            spans = q["answer_char_spans"]
            row = {"qid": q["qid"], "doc_id": doc_id, "lingua": q["lingua"], "type": q["type"]}
            for w, est in windows.items():
                gold = dif.gold_windows(est, spans)
                best = None
                for i in gold:
                    if (w, i) not in tok_cache:
                        a, b = est[i]
                        tok_cache[(w, i)] = dif.tokenize([ti[a:b]], lg, stemmers[lg])[0]
                    s = dif.overlap(tq, tok_cache[(w, i)])
                    if s is not None and (best is None or s > best):
                        best = s
                row[f"w{w}"] = best
            ans = " ".join(text[x:y] for x, y in spans)
            row["answer"] = dif.overlap(tq, dif.tokenize([ans], lg, stemmers[lg])[0])
            out.append(row)
    return out


def overlap_summary(rows: list[dict]) -> dict:
    dif = _difficulty()

    def agg(key: str, threshold: float) -> dict:
        v = [r[key] for r in rows if r.get(key) is not None]
        return {
            "n": len(v),
            "mean": round(sum(v) / max(len(v), 1), 3),
            "above_threshold_share": round(sum(1 for x in v if x >= threshold) / max(len(v), 1), 3),
            "threshold": threshold,
        }

    ans_key = "answer" if rows and "answer" in rows[0] else "risposta"
    return {
        "n_questions": len(rows),
        "w512": agg("w512", dif.COPY_THRESHOLD),
        "w2048": agg("w2048", dif.COPY_THRESHOLD),
        "answer": agg(ans_key, dif.ANSWER_COPY_THRESHOLD),
        "by_lang": {
            lg: {
                "n": sum(1 for r in rows if r["lingua"] == lg),
                "w512_mean": round(
                    sum(r["w512"] for r in rows if r["lingua"] == lg and r["w512"] is not None)
                    / max(sum(1 for r in rows if r["lingua"] == lg and r["w512"] is not None), 1),
                    3,
                ),
            }
            for lg in sorted({r["lingua"] for r in rows})
        },
    }


def doc_text(doc_id: str) -> str:
    return (EXTRACTED_DIR / doc_id / "text.txt").read_text("utf-8")


def cmd_overlap(a: argparse.Namespace) -> int:
    folder = run_dir(a)
    questions = read_jsonl(folder / f"{run_name(a)}.jsonl")
    if not questions:
        print("no kept questions found: run 'run' first", file=sys.stderr)
        return 1
    rows = overlaps(questions, doc_text)
    write_jsonl_atomic(folder / "sovrapposizione.jsonl", rows)
    res = {
        "run": overlap_summary(rows),
        "dev_p2r1": _dev_reference(),
        "note": (
            "Dev uses BM25 contiguous w512/w2048 windows and best-ranked gold window; here max "
            "overlap across gold windows may read slightly higher. Answer-only overlap is window-"
            "independent and gives the cleanest comparison."
        ),
    }
    write_json_atomic(folder / "sovrapposizione.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------------- quality sample


def load_pass2():
    spec = importlib.util.spec_from_file_location("gpt_review_pass2", PASS2_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def format_doc_meta(doc_id: str, manifest: dict[str, dict]) -> str:
    m = manifest.get(doc_id, {})
    issuer = m.get("emittente") or m.get("issuer")
    title = m.get("titolo") or m.get("title")
    year = m.get("anno") if "anno" in m else m.get("year")
    parts = [str(x) for x in (issuer, title) if x]
    return " — ".join(parts) + (f" ({year})" if year else "")


def audit_item(q: dict, text: str, meta: str, aid: str) -> dict:
    """Build item in ``gpt_review_pass2.prompt`` format: meta, type, question, header, answer, context."""
    s, e = q["answer_char_spans"][0]
    return {
        "id": aid,
        "meta": meta,
        "tipo": q["type"],
        "lingua": q["lingua"],
        "domanda": q["question"],
        "intestazione": q.get("header_text"),
        "risposta": text[s:e],
        "contesto": R.narrow_context(text, (s, e), marked=True),
    }


def sample_questions(questions: list[dict], n: int, seed: int) -> list[dict]:
    ordered = sorted(questions, key=lambda q: q["qid"])
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


def _norm_judgment(v: dict) -> dict:
    """Normalize judgment verdicts from either Italian (gpt_review_pass2) or English keys."""
    yes_no_partial = {"si": "yes", "yes": "yes", "parziale": "partial", "partial": "partial", "no": "no"}
    yes_no = {"si": "yes", "yes": "yes", "no": "no"}
    hdr_map = {**yes_no_partial, "non_applicabile": "not_applicable", "not_applicable": "not_applicable"}
    sev_map = {
        "nessuna": "none",
        "none": "none",
        "lieve": "minor",
        "minor": "minor",
        "grave": "severe",
        "severe": "severe",
    }
    raw_corr = v.get("correct", v.get("corretta"))
    raw_stand = v.get("standalone", v.get("autonoma"))
    raw_hdr = v.get("header_ok", v.get("intestazione_ok"))
    raw_sev = v.get("severity", v.get("gravita"))
    return {
        "type": v.get("type", v.get("tipo")),
        "correct": yes_no_partial.get(raw_corr, raw_corr),
        "standalone": yes_no.get(raw_stand, raw_stand),
        "header_ok": hdr_map.get(raw_hdr, raw_hdr),
        "severity": sev_map.get(raw_sev, raw_sev),
        "defects": v.get("defects", v.get("difetti")) or [],
        "note": v.get("note", v.get("nota")),
    }


def audit_summary(outcomes: list[dict]) -> dict:
    dif = _difficulty()

    def rate(k: int, n: int) -> dict:
        lo, hi = dif.wilson(k, n) if n else (0.0, 0.0)
        return {
            "k": k,
            "n": n,
            "share": round(k / n, 3) if n else None,
            "wilson95": [round(lo, 3), round(hi, 3)],
        }

    normed = [_norm_judgment(x) for x in outcomes]
    n = len(normed)
    tab = [
        x for x in normed if x["type"] == "tabella" and x["header_ok"] != "not_applicable"
    ]
    return {
        "evaluated": n,
        "severity": {g: sum(1 for x in normed if x["severity"] == g) for g in ("none", "minor", "severe")},
        "severe": rate(sum(1 for x in normed if x["severity"] == "severe"), n),
        "at_least_minor": rate(sum(1 for x in normed if x["severity"] != "none"), n),
        "correct": {c: sum(1 for x in normed if x["correct"] == c) for c in ("yes", "partial", "no")},
        "correct_not_yes": rate(sum(1 for x in normed if x["correct"] != "yes"), n),
        "standalone_no": rate(sum(1 for x in normed if x["standalone"] == "no"), n),
        "table_header_ok": {
            "n_tables": len(tab),
            "yes": sum(1 for x in tab if x["header_ok"] == "yes"),
            "partial": sum(1 for x in tab if x["header_ok"] == "partial"),
            "no": sum(1 for x in tab if x["header_ok"] == "no"),
            "not_yes": rate(sum(1 for x in tab if x["header_ok"] != "yes"), len(tab)),
        },
        "defects": dict(Counter(d for x in normed for d in x["defects"])),
        "dev_reference": DEV_AUDIT_BASELINE,
    }


OUTCOME_FIELDS = ("correct", "standalone", "header_ok", "severity", "defects", "note")


def prepare_judgments(
    sample: list[dict], prefix: str, manifest: dict[str, dict], sp
) -> tuple[list[dict], dict, list[dict]]:
    """Build audit items, key map (id -> qid), and Terra tasks via ``gpt_review_pass2``."""
    items, key_map = [], {}
    for i, q in enumerate(sample):
        aid = f"{prefix}{i + 1:04d}"
        items.append(
            audit_item(q, doc_text(q["doc_id"]), format_doc_meta(q["doc_id"], manifest), aid)
        )
        key_map[aid] = {"qid": q["qid"], "doc_id": q["doc_id"]}
    tasks = [
        {
            "id": f"{x['id']}_A",
            "prompt": sp.prompt(x),
            "model": AUDIT_MODEL,
            "thinking": AUDIT_THINKING,
            "tools": ["none"],
            "timeout": TIMEOUT_S,
            "retries": 0,
        }
        for x in items
    ]
    return items, key_map, tasks


def run_judgments(
    a: argparse.Namespace,
    sp,
    items: list[dict],
    key_map: dict,
    tasks: list[dict],
    qdir: Path,
    meta_key: dict,
    executor: Callable | None,
    label: str,
) -> tuple[list[dict], dict | None]:
    """Run Terra tasks with isolated budget/ledger in ``qdir/lavoro`` (tier ``audit``)."""
    work_dir = qdir / "lavoro"
    budget = RR.Budget(
        calls=a.max_calls if a.max_calls is not None else len(tasks) + 10,
        tokens=a.max_tokens if a.max_tokens is not None else len(tasks) * 8000,
        sol_calls=0,
        calls_per_hour=a.max_calls_per_hour if a.max_calls_per_hour is not None else 1500,
    )
    est = sum(len(c["prompt"]) // 3 for c in tasks)
    print(
        f"{label}: {len(tasks)} {AUDIT_MODEL} ({AUDIT_THINKING}) tasks, ~{est} est. input tokens; "
        f"budget {vars(budget)}",
        flush=True,
    )
    if a.dry_run:
        return [], None
    write_jsonl_atomic(qdir / "audit_in.jsonl", items)
    write_json_atomic(qdir / "audit_chiave.json", {**meta_key, "chiave": key_map})
    work_dir.mkdir(parents=True, exist_ok=True)
    budget.save(work_dir / "budget.json")
    validator = getattr(sp, "is_valid", None) or getattr(sp, "validate", None) or getattr(sp, "valida")
    with quota_with_json(lambda t: validator("", t)):
        res = RR.run_tasks(
            tasks,
            work_dir,
            budget,
            max_parallel=min(a.max_parallel, MAX_PARALLEL),
            chunk_size=a.chunk_size,
            executor=executor,
            validator=validator,
            check_strata=False,
            tier="audit",
        )
    outcomes = []
    for x in items:
        r = res["results"].get(f"{x['id']}_A")
        if not r or r["status"] != "ok" or not validator(x["id"], r["output"]):
            continue
        d = R.extract_json(r["output"])
        nj = _norm_judgment({"tipo": x["tipo"], **(d or {})})
        outcomes.append(
            {
                "id": x["id"],
                "qid": key_map[x["id"]]["qid"],
                "type": x["tipo"],
                **{k: nj.get(k) for k in OUTCOME_FIELDS},
            }
        )
    return outcomes, res


def kept_file(a: argparse.Namespace) -> Path:
    folder = run_dir(a)
    if getattr(a, "source", "kept") == "checked":
        return folder / f"{run_name(a)}.controllato.jsonl"
    return folder / f"{run_name(a)}.jsonl"


def cmd_quality_sample(a: argparse.Namespace, executor: Callable | None = None) -> int:
    folder = run_dir(a)
    checked = getattr(a, "source", "kept") == "checked"
    questions = read_jsonl(kept_file(a))
    if not questions:
        print("no kept questions found: run 'run' first", file=sys.stderr)
        return 1
    allowed_ids = {d["doc_id"] for d in document_sets(split_of(a))[0]}
    if any(q["doc_id"] not in allowed_ids for q in questions):
        raise AssertionError("run file contains questions outside target split")
    sp = load_pass2()
    manifest = {r["doc_id"]: r for r in read_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    sample = sample_questions(questions, a.n, a.seed)
    qdir = folder / ("qualita_controllate" if checked else "qualita")
    items, key_map, tasks = prepare_judgments(sample, "a", manifest, sp)
    outcomes, res = run_judgments(
        a,
        sp,
        items,
        key_map,
        tasks,
        qdir,
        {"seed": a.seed, "n": a.n},
        executor,
        "quality-sample",
    )
    if res is None:
        return 0
    write_jsonl_atomic(qdir / "risultati.jsonl", outcomes)
    report = (
        {"n_requested": len(tasks), "stopped": res["stopped"], **audit_summary(outcomes)}
        if outcomes
        else {"n_requested": len(tasks), "evaluated": 0, "stopped": res["stopped"]}
    )
    write_json_atomic(qdir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 3 if res["stopped"] else 0


# ------------------------------------------------------------------ Terra filter check (optional)

CHECK_RULES = ("AB", "ABC")


def terra_rejection_reasons(e: dict, rule: str) -> list[str]:
    """Dev pass-2 rule applied blindly: drop if (A) table header is not yes/not_applicable,
    (B) ``correct`` is not yes, or with ``ABC`` (C) ``standalone`` is not yes.
    """
    ne = _norm_judgment(e)
    reasons = []
    if ne["type"] == "tabella" and ne["header_ok"] not in ("yes", "not_applicable"):
        reasons.append("A_header")
    if ne["correct"] != "yes":
        reasons.append("B_correct")
    if rule == "ABC" and ne["standalone"] != "yes":
        reasons.append("C_not_standalone")
    return reasons


def cmd_terra_check(a: argparse.Namespace, executor: Callable | None = None) -> int:
    """Blindly re-judge EVERY kept question with Terra and filter according to ``--rule``.

    Optional stage, disabled by default. Writes under ``<run>/controllo_terra/`` and produces
    ``<run>.controllato.jsonl`` (survivors annotated with ``teacher_filter``). Resuming reuses cache.
    """
    folder = run_dir(a)
    questions = read_jsonl(folder / f"{run_name(a)}.jsonl")
    if not questions:
        print("no kept questions found: run 'run' first", file=sys.stderr)
        return 1
    allowed_ids = {d["doc_id"] for d in document_sets(split_of(a))[0]}
    if any(q["doc_id"] not in allowed_ids for q in questions):
        raise AssertionError("run file contains questions outside target split")
    sp = load_pass2()
    manifest = {r["doc_id"]: r for r in read_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    chosen = sorted(questions, key=lambda q: q["qid"])
    if a.limit:
        chosen = sample_questions(questions, a.limit, a.seed)
    qdir = folder / "controllo_terra"
    items, key_map, tasks = prepare_judgments(chosen, "c", manifest, sp)
    meta_key = {"rule": a.rule, "n": len(chosen), "kept": len(questions)}
    outcomes, res = run_judgments(
        a, sp, items, key_map, tasks, qdir, meta_key, executor, "terra-check"
    )
    if res is None:
        return 0
    by_qid = {e["qid"]: e for e in outcomes}
    rows, survivors = [], []
    for q in chosen:
        e = by_qid.get(q["qid"])
        if e is None:
            rows.append({"qid": q["qid"], "judged": False})
            continue
        ab, abc = terra_rejection_reasons(e, "AB"), terra_rejection_reasons(e, "ABC")
        rows.append({"qid": q["qid"], "judged": True, **e, "drop_AB": ab, "drop_ABC": abc})
        if not (ab if a.rule == "AB" else abc):
            survivors.append(
                {
                    **q,
                    "teacher_filter": {
                        "model": AUDIT_MODEL,
                        "thinking": AUDIT_THINKING,
                        "rule": a.rule,
                        **{k: e.get(k) for k in OUTCOME_FIELDS},
                    },
                }
            )
    write_jsonl_atomic(qdir / "esiti.jsonl", rows)
    write_jsonl_atomic(folder / f"{run_name(a)}.controllato.jsonl", survivors)
    report = check_summary(chosen, outcomes, survivors, a.rule, res, qdir, folder, len(questions))
    write_json_atomic(qdir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 3 if res["stopped"] else 0


def check_summary(
    chosen: list[dict],
    outcomes: list[dict],
    survivors: list[dict],
    rule: str,
    res: dict,
    qdir: Path,
    folder: Path,
    n_kept: int,
) -> dict:
    """Summarize rejection rates by rule/reason, Terra distributions, and cost per kept question."""
    n = len(outcomes)
    drops = {r: [terra_rejection_reasons(e, r) for e in outcomes] for r in CHECK_RULES}
    cost = RR.Registry(RR._registry_path(qdir / "lavoro")).totals(tier="audit")  # noqa: SLF001
    gen = RR.Registry(RR._registry_path(folder / "lavoro")).totals(tier="genera")  # noqa: SLF001
    tok_gen = gen["tokens"] / n_kept if n_kept and gen["calls"] else None
    tok_ctl = cost["tokens"] / n if n else None
    out = {
        "rule": rule,
        "kept_in_run": n_kept,
        "to_judge": len(chosen),
        "judged": n,
        "unjudged": len(chosen) - n,
        "stopped": res["stopped"],
        "survivors": len(survivors),
        "dropped_share": round(1 - len(survivors) / len(chosen), 3) if chosen else None,
        "dropped_by_rule": {
            r: {
                "k": sum(1 for m in drops[r] if m),
                "share": round(sum(1 for m in drops[r] if m) / n, 3) if n else None,
                "by_reason": dict(Counter(x for m in drops[r] for x in m)),
            }
            for r in CHECK_RULES
        },
        "cost": {
            "calls": cost["calls"],
            "tokens": cost["tokens"],
            "tokens_per_judged": None if tok_ctl is None else round(tok_ctl),
            "tokens_per_survivor": round(cost["tokens"] / len(survivors)) if survivors else None,
            "generation_tokens_per_kept": None if tok_gen is None else round(tok_gen),
            "relative_overhead_vs_generation": None
            if not tok_gen or tok_ctl is None
            else round(tok_ctl / tok_gen, 2),
        },
        "terra_judgment_on_all_judged": audit_summary(outcomes) if outcomes else None,
        "warning": (
            "Terra judges blindly with the same rubric used for quality auditing, so post-check "
            "severe rates measured by Terra are NOT independent. Measure true quality via "
            "quality-sample BEFORE filtering (new seed) or independent human/other-model review."
        ),
    }
    if outcomes:
        rest = [e for e, m in zip(outcomes, drops[rule], strict=True) if not m]
        out["terra_judgment_on_survivors"] = audit_summary(rest) if rest else None
    return out


# ------------------------------------------------------------------- replay filters on audit


def doc_meta(doc_id: str, manifest: dict[str, dict]) -> dict:
    m = manifest.get(doc_id, {})
    return {
        "emittente": m.get("emittente") or m.get("issuer"),
        "titolo": m.get("titolo") or m.get("title"),
        "anno": m.get("anno") if "anno" in m else m.get("year"),
        "tipo": m.get("tipo") or m.get("type"),
    }


def replay(
    questions: list[dict],
    outcomes: dict[str, dict],
    manifest: dict[str, dict],
    texts: Callable[[str], str] | None = None,
) -> tuple[dict, list[dict]]:
    """Apply ``cr.data.luna_filters.deterministic_reasons`` offline to kept questions of a run."""
    rows = []
    for q in questions:
        passage = ""
        win = q.get("finestra") or q.get("window")
        if texts is not None and win:  # passage needed for revision-code checks
            passage = texts(q["doc_id"])[win[0] : win[1]]
        reasons = LF.deterministic_reasons(
            q["question"],
            q["answer_text"],
            qtype=q["type"],
            header_text=q.get("header_text"),
            meta=doc_meta(q["doc_id"], manifest),
            context=(q.get("generator") or {}).get("context_lines") or [],
            passage=passage,
        )
        e = outcomes.get(q["qid"])
        ne = _norm_judgment(e) if e else None
        rows.append(
            {
                "qid": q["qid"],
                "reasons": reasons,
                "severity": ne["severity"] if ne else None,
                "correct": ne["correct"] if ne else None,
                "type": q["type"],
            }
        )
    audited = [r for r in rows if r["severity"] is not None]

    def count_sev(sev: str) -> tuple[int, int]:
        v = [r for r in audited if r["severity"] == sev]
        return sum(1 for r in v if r["reasons"]), len(v)

    gk, gn = count_sev("severe")
    lk, ln = count_sev("minor")
    nk, nn = count_sev("none")
    removed = sum(1 for r in audited if r["reasons"])
    by_filter: dict[str, dict] = {}
    for f in sorted({m for r in rows for m in r["reasons"]}):
        a = [r for r in audited if f in r["reasons"]]
        by_filter[f] = {
            "all_kept": sum(1 for r in rows if f in r["reasons"]),
            "audited": len(a),
            "severe": sum(1 for r in a if r["severity"] == "severe"),
            "minor": sum(1 for r in a if r["severity"] == "minor"),
            "none": sum(1 for r in a if r["severity"] == "none"),
        }
    remaining = [r for r in audited if not r["reasons"]]
    report = {
        "kept": len(rows),
        "kept_removed": sum(1 for r in rows if r["reasons"]),
        "removed_share": round(sum(1 for r in rows if r["reasons"]) / max(len(rows), 1), 3),
        "audited": len(audited),
        "severe_removed": {"k": gk, "n": gn},
        "minor_removed": {"k": lk, "n": ln},
        "none_false_positives": {"k": nk, "n": nn},
        "precision_on_defects": round((gk + lk) / removed, 3) if removed else None,
        "recall_severe": round(gk / gn, 3) if gn else None,
        "recall_severe_or_minor": round((gk + lk) / (gn + ln), 3) if gn + ln else None,
        "severe_after_filter": {
            "k": sum(1 for r in remaining if r["severity"] == "severe"),
            "n": len(remaining),
            "share": round(
                sum(1 for r in remaining if r["severity"] == "severe") / max(len(remaining), 1), 3
            ),
        },
        "by_filter": by_filter,
        "note": (
            "in-sample estimate: filters were designed against these 34 pilot1 defects, so recall "
            "and precision are optimistic; a second pilot with a fresh seed measures out-of-sample."
        ),
    }
    return report, rows


def cmd_replay(a: argparse.Namespace) -> int:
    folder = run_dir(a)
    questions = read_jsonl(folder / f"{run_name(a)}.jsonl")
    if not questions:
        print("no kept questions found in run", file=sys.stderr)
        return 1
    qdir = folder / "qualita"
    key_raw = json.loads((qdir / "audit_chiave.json").read_text("utf-8"))
    key_map = key_raw.get("chiave") or key_raw.get("key") or {}
    outcomes = {}
    for r in read_jsonl(qdir / "risultati.jsonl"):
        if r["id"] in key_map:
            outcomes[key_map[r["id"]]["qid"]] = r
    manifest = {r["doc_id"]: r for r in read_jsonl(MANIFEST)} if MANIFEST.is_file() else {}
    report, rows = replay(questions, outcomes, manifest, doc_text)
    write_json_atomic(qdir / f"rigioco_filtri_{LF.VERSION}.json", report)
    write_jsonl_atomic(qdir / f"rigioco_filtri_{LF.VERSION}.jsonl", rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


# ------------------------------------------------------------------------------------------- CLI


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--run", required=True, help="Run name: dir data/synth/<split>-p3-luna-<run>"
    )
    p.add_argument(
        "--split",
        choices=ALLOWED_SPLITS,
        default="train",
        help="train documents (default) or dev (diagnostic test under dev-p3-luna-<run>)",
    )
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--questions-per-window", type=int, default=5)
    p.add_argument("--window-tokens", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--pilot", type=int, default=0, help="Sample N docs stratified by language and type"
    )
    p.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help=f"Call cap (with --pilot: {PILOT_WINDOWS})",
    )
    p.add_argument(
        "--windows-per-doc", type=int, default=0, help="0 = all (pilot: spread evenly)"
    )
    p.add_argument(
        "--exclude-runs",
        nargs="*",
        default=[],
        help="Runs whose attempted windows (in .tentativi.jsonl) are excluded",
    )


def add_exec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-parallel", type=int, default=MAX_PARALLEL, help=f"At most {MAX_PARALLEL}")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Tasks per chunk (circuit breaker checks after each chunk)",
    )
    p.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help=f"Cumulative call cap (default {DEFAULT_BUDGET['calls']})",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"Cumulative token cap (default {DEFAULT_BUDGET['tokens']})",
    )
    p.add_argument("--max-calls-per-hour", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("run", help="windows -> Luna -> questions (or --dry-run)")
    add_common_args(e)
    add_exec_args(e)
    e.set_defaults(f=cmd_run)
    r = sub.add_parser("rebuild", help="rewrite outputs from cache without API calls")
    add_common_args(r)
    r.set_defaults(f=cmd_rebuild)
    s = sub.add_parser("estimate", help="extrapolate to --target from the run ledger")
    add_common_args(s)
    s.add_argument("--target", type=int, default=50_000)
    s.set_defaults(f=cmd_estimate)
    o = sub.add_parser("overlap", help="lexical question/window overlap against dev")
    add_common_args(o)
    o.set_defaults(f=cmd_overlap)
    c = sub.add_parser("quality-sample", help="blind Terra audit on a sample of kept questions")
    add_common_args(c)
    add_exec_args(c)
    c.add_argument("--n", type=int, default=150)
    c.add_argument(
        "--source",
        choices=("kept", "checked"),
        default="kept",
        help="Source pool: kept questions (default) or survivors of terra-check",
    )
    c.set_defaults(f=cmd_quality_sample)
    t = sub.add_parser(
        "terra-check",
        help="OPTIONAL (off by default): Terra blindly judges every kept question under A|B[|C]",
    )
    add_common_args(t)
    add_exec_args(t)
    t.add_argument("--rule", choices=CHECK_RULES, default="AB")
    t.add_argument("--limit", type=int, default=0, help="Only judge N kept questions (with --seed)")
    t.set_defaults(f=cmd_terra_check)
    g = sub.add_parser(
        "replay", help="replay p3l2 filters offline on kept questions of an audited run"
    )
    add_common_args(g)
    g.set_defaults(f=cmd_replay)
    return ap


def main(argv: list[str] | None = None, executor: Callable | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if getattr(a, "max_parallel", 1) < 1 or getattr(a, "max_parallel", 1) > MAX_PARALLEL:
        print(
            f"--max-parallel must be between 1 and {MAX_PARALLEL} (higher triggers rate limits)",
            file=sys.stderr,
        )
        return 2
    if a.questions_per_window < 1:
        print("--questions-per-window must be >= 1", file=sys.stderr)
        return 2
    if a.cmd in ("overlap", "replay") and split_of(a) != "train":
        print(
            f"'{a.cmd}' only supports the train split: --split {split_of(a)} is not supported",
            file=sys.stderr,
        )
        return 2
    try:
        if a.cmd in ("run", "quality-sample", "terra-check"):
            return a.f(a, executor)
        return a.f(a)
    except (ValueError, AssertionError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(code)
