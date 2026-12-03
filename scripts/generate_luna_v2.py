"""Synthetic v2 training questions (``p4`` or ``p4t`` via ``--prompt p4t``) with Luna:
no document name and low lexical overlap.

Internal slice (``docs/13-spec-fetta-interna.md``): ``--prompt p5s --slice sviluppo|conferma``.
Form-targeted questions (``--forms breve,richiesta,preambolo,lunga,tabella,coppia``, quotas
``--quotas form=weight,...``) on ``data/slice-interna/split.json`` intersected with primary dev
documents, excluding any window overlapping a known gold span (``--exclude-gold``; default:
dev1, p2r1-dev, Luna-dev). Pilot: 150 windows (``budget.json``). Directory
``data/synth-v2/fetta-<slice>-p5s-luna-<run>/``. ``--print-prompts N`` prints N prompts without
network calls. ``--slice`` cannot be combined with ``--split train`` or ``--split test``.

``--prompt p5s2`` = updated ``p5s`` after pilot 1 (directory ``fetta-<slice>-p5s2-luna-<run>``;
``p5s`` stays reproducible): updated prompt wording in ``p5s_prompt``, deictic filter in
``synth_v2``, plus selection updates here: ``--exclude-windows-run RUN`` (avoid reusing windows
from another run), ``--min-per-form N``, document-coverage window assignment
(``assign_by_coverage``), ``tabella`` limited to windows with >= 3 rows of the same table with
a valid known header passed to the model (``main_table``), prose preference for other forms.
``--dry-run`` prints the document x form matrix and reasons for any document without windows.

Prompts, filters, and records live in ``cr.data.synth_v2``. Task execution runs through
``cr.data.repair_run.run_tasks`` (cache, ``budget.json`` caps, call registry, circuit breaker,
and ``PAUSE.json``).

Types (``--type``): ``puntuale`` (windows of ``--window-tokens`` tokens), ``tabella`` (windows
containing table rows), ``multihop2`` (distant passage pairs of ``--passage-tokens`` tokens
sharing rare terms), ``all``. ``--max-windows`` (or pilot 300) caps total calls split evenly
across selected types.

Documents: ``ruolo == principale`` in ``data/splits/documents.csv`` for the split minus
``esclusi_estrazione.json``. ``controllo_facile`` (CUAD) contracts are never admitted. Split
disjointness is checked on startup and on every kept record.

The TEST split is sealed: ``--split test`` is rejected, even under ``--dry-run``, without
``--confirm-sealed-test``. No GPU, no git commits.

Directory layout: ``data/synth-v2/<split>-<prompt>-luna-<run>/`` with ``lavoro/``
(``budget.json``, ``cache.jsonl``, ``registry.jsonl``/``registro.jsonl``, ``PAUSE.json``,
``status.json``), ``run.json`` (locked parameters), ``<run-dir>.jsonl`` (kept questions),
``<run-dir>.tentativi.jsonl`` (per-window/pair attempt log), and ``summary.json``.

Subcommands:
  run       windows -> Luna calls -> kept questions (``--dry-run`` prints counts/estimates).
            Exit codes: 0 all done, 3 intentional stop (budget/STOP/PAUSE/breaker), 4 calls
            finished with missing windows (rerun), 1 error, 2 invalid arguments.
  rebuild   re-derive outputs from disk cache without model calls.
  estimate  kept questions per type, tokens per kept question, extrapolation to ``--target``.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import csv
import hashlib
import itertools
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import p5s_prompt as P5  # noqa: E402
from cr.data import repair as R  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402
from cr.data import synth  # noqa: E402
from cr.data import synth_v2 as V2  # noqa: E402

MANIFEST = ROOT / "data" / "raw" / "corpus" / "manifest.jsonl"
DOCUMENTS = ROOT / "data" / "splits" / "documents.csv"
EXCLUDED = ROOT / "data" / "splits" / "esclusi_estrazione.json"
EXTRACTED = ROOT / "data" / "extracted"
OUT_ROOT = ROOT / "data" / "synth-v2"
DEV_V1 = ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl"
ALLOWED_SPLITS = ("train", "dev", "test")
SEALED_SPLIT = "test"
SLICE_SPLIT = ROOT / "data" / "slice-interna" / "split.json"
SLICES = ("sviluppo", "conferma")
DEFAULT_GOLD_SLICE = (
    ROOT / "data" / "synth-v2" / "dev-p4-luna-dev1" / "dev-p4-luna-dev1.jsonl",
    ROOT / "data" / "synth" / "dev-p2r1-2026-11-24" / "dev-p2r1.v1.jsonl",
    ROOT / "data" / "synth" / "dev-p3-luna-luna-dev8" / "dev-p3-luna-luna-dev8.jsonl",
)
PILOT_P5S = 150
LONG_SPAN_MIN = 900
ASSIGNMENT_ORDER = ("tabella", "lunga", "coppia", "preambolo", "richiesta", "breve")
TABLE_ROWS_MIN = 3
TABLE_FRACTION_MIN = 0.10
PROSE_FIRST_FORMS = ("breve", "richiesta", "preambolo", "coppia")
HEADER_MAX_CHARS = 250
TABLE_DIGITS_MIN = 0.6
MIN_PER_FORM_PILOT = 20
FORM_OUT_TOKENS = {
    "breve": 110,
    "richiesta": 110,
    "preambolo": 200,
    "lunga": 330,
    "tabella": 110,
    "coppia": 240,
}
MODEL = R.MODEL_LUNA
THINKING = "low"
TIMEOUT_S = 300
MAX_PARALLEL_DEFAULT = 32
MAX_PARALLEL_LIMIT = 50
RATE_LIMIT_THRESHOLD = 16
WINDOW_TOKENS = 3000
PASSAGE_TOKENS = 1000
PAIRS_PER_DOC = 6
PILOT_WINDOWS = 300
OUT_TOKENS = {"puntuale": 170, "tabella": 170, "multihop2": 280}
DEFAULT_BUDGETS = {"calls": 400, "tokens": 3_000_000, "calls_per_hour": 1500}
LOCKED_KEYS = (
    "prompt",
    "questions_per_window",
    "window_tokens",
    "passage_tokens",
    "model",
    "thinking",
    "split",
    "types",
)
P5S_KEYS = ("slice", "forms", "quotas", "exclude_gold")
P5S2_KEYS = ("min_per_form", "exclude_windows")
_LEGACY_LOCK_KEYS = {
    "questions_per_window": "domande_per_finestra",
    "window_tokens": "token_finestra",
    "passage_tokens": "token_passaggio",
    "model": "modello",
    "types": "tipi",
    "slice": "fetta",
    "forms": "forme",
    "quotas": "quote",
    "exclude_gold": "escludi_oro",
    "exclude_windows": "escludi_finestre",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_jsonl(p: Path) -> list[dict]:
    return synth._read_jsonl(p)  # noqa: SLF001


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    import os

    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import os

    os.replace(tmp, path)


def complete_tables(d: synth.SynthDoc) -> None:
    if d.directory is not None and not d.table_rows:
        d.table_rows = synth.table_rows(d.directory)
        d.headers = synth.table_headers(d.directory)


def free_doc(d: synth.SynthDoc) -> None:
    d.table_rows, d.headers, d._ctx = [], {}, None  # noqa: SLF001


def stratify(docs: list[synth.SynthDoc], n: int, seed: int) -> list[synth.SynthDoc]:
    """Select ``n`` documents stratified by ``(lang, doc_type)`` proportionally."""
    if n >= len(docs):
        return list(docs)
    strata: dict[tuple[str, str], list[synth.SynthDoc]] = defaultdict(list)
    for d in sorted(docs, key=lambda x: x.doc_id):
        strata[(d.lang, str(d.meta.get("tipo") or d.meta.get("type") or "?"))].append(d)
    keys = sorted(strata)
    tot = len(docs)
    quotas = {k: n * len(strata[k]) // tot for k in keys}
    remainders = sorted(keys, key=lambda k: (-(n * len(strata[k]) % tot), k))
    for k in remainders[: n - sum(quotas.values())]:
        quotas[k] += 1
    if n >= len(keys):
        for k in keys:
            if quotas[k] == 0:
                largest = max(keys, key=lambda x: (quotas[x], x))
                quotas[largest] -= 1
                quotas[k] = 1
    rng = random.Random(seed)
    chosen: list[synth.SynthDoc] = []
    for k in keys:
        chosen += rng.sample(strata[k], min(quotas[k], len(strata[k])))
    return sorted(chosen, key=lambda x: x.doc_id)


@contextlib.contextmanager
def quota_with_json(valid_fn: Callable[[str], bool]) -> Iterator[None]:
    """Exempt valid question-generation JSON outputs from quota-error false positives (e.g. '429')."""
    orig = RR.is_quota_error

    def is_quota(text: str) -> bool:
        if text and valid_fn(text.strip()):
            return False
        return orig(text)

    RR.is_quota_error = is_quota
    try:
        yield
    finally:
        RR.is_quota_error = orig


def registry_rows_by_id(work_dir: Path) -> dict[str, dict]:
    """Latest ``ok`` registry row per task ID (actual token usage)."""
    out: dict[str, dict] = {}
    for r in RR.Registry(RR._registry_path(work_dir)).rows():
        if r.get("status", r.get("stato")) == "ok":
            out[r["id"]] = r
    return out


def _mean_se(v: list[float]) -> tuple[float, float]:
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
    """Estimate kept questions per window, tokens per kept question, and total run cost."""
    called = [
        r
        for r in log
        if (r.get("rejections") if "rejections" in r else r.get("scarti"))
        not in (["index_window"], ["finestra_di_indice"])
    ]
    n_idx = len(log) - len(called)
    kept = [r.get("accepted", r.get("accettate", 0)) for r in called]
    if not called or not sum(kept):
        return {"error": "no window with kept questions: nothing to extrapolate from"}
    kpw, se = _mean_se([float(x) for x in kept])
    reg = [r for r in registry if r.get("tier", r.get("livelli", "r1")) != "audit"]
    ok = [r for r in reg if r.get("status", r.get("stato")) == "ok"]
    tok = [r.get("tokens", r.get("token")) or 0 for r in ok]
    tok_per_call = sum(tok) / len(tok) if tok else None
    tok_per_kept = sum(tok) / sum(kept) if tok and sum(kept) else None
    overhead = len(reg) / len(ok) if ok else 1.0
    index_rate = n_idx / len(log) if log else 0.0
    win_target = math.ceil(target / kpw)
    call_target = math.ceil(win_target * overhead)
    proposed = sum(r.get("proposed", r.get("proposte", 0)) for r in called)
    out: dict = {
        "target": target,
        "called_windows": len(called),
        "index_windows": n_idx,
        "kept": sum(kept),
        "kept_per_window": round(kpw, 3),
        "kept_per_window_se": round(se, 3),
        "zero_kept_windows": sum(1 for x in kept if x == 0),
        "proposed_per_window": round(proposed / len(called), 2),
        "keep_rate": round(sum(kept) / max(proposed, 1), 3),
        "tokens_per_call": None if tok_per_call is None else round(tok_per_call),
        "tokens_per_kept": None if tok_per_kept is None else round(tok_per_kept),
        "paid_calls_per_success": round(overhead, 3),
        "index_window_rate": round(index_rate, 3),
        "windows_needed": win_target,
        "calls_needed": call_target,
        "tokens_needed": None if tok_per_call is None else round(call_target * tok_per_call),
    }
    if available_windows is not None:
        useful = round(available_windows * (1 - index_rate))
        out["available_windows"] = available_windows
        out["estimated_useful_windows"] = useful
        out["question_ceiling"] = round(useful * kpw)
        out["target_reachable"] = useful * kpw >= target
    return out


# ---------------------------------------------------------------------------------------- documents


def verify_disjointness(
    primary: set[str],
    others: set[str],
    primary_groups: set[str],
    other_groups: set[str],
    name_a: str,
    name_b: str,
) -> None:
    """Abort if any document or document group in ``name_a`` appears in ``name_b``."""
    shared_docs = sorted(primary & others)
    if shared_docs:
        raise ValueError(
            f"{name_a} documents present in {name_b}: {shared_docs[:5]} ({len(shared_docs)})"
        )
    shared_groups = sorted(primary_groups & other_groups)
    if shared_groups:
        raise ValueError(
            f"{name_a} groups present in {name_b}: {shared_groups[:5]} ({len(shared_groups)})"
        )


def document_sets(split: str) -> tuple[list[dict], set[str]]:
    """Primary rows for ``split`` (minus excluded) and IDs they must stay disjoint from."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"disallowed split {split!r}: {ALLOWED_SPLITS}")
    excluded = (
        set(json.loads(EXCLUDED.read_text("utf-8")).get("esclusi", {}))
        if EXCLUDED.is_file()
        else set()
    )
    with DOCUMENTS.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    primary = [
        r
        for r in rows
        if r["split"] == split and r["ruolo"] == "principale" and r["doc_id"] not in excluded
    ]
    if any(r["tipo"] == "contratto" for r in primary):
        raise ValueError("contracts among primary documents: CUAD controls are forbidden")
    others = [r for r in rows if r["split"] in ALLOWED_SPLITS and r["split"] != split]
    other_ids = {r["doc_id"] for r in others}
    if split != "dev":
        other_ids |= {r["doc_id"] for r in read_jsonl(DEV_V1)}
    verify_disjointness(
        {r["doc_id"] for r in primary},
        other_ids,
        {r["gruppo"] for r in primary},
        {r["gruppo"] for r in others},
        split,
        "other splits",
    )
    return primary, other_ids


def load_documents(split: str) -> tuple[list[synth.SynthDoc], set[str]]:
    primary, other_ids = document_sets(split)
    manifest: dict[str, dict] = {}
    if MANIFEST.is_file():
        for r in read_jsonl(MANIFEST):
            manifest.setdefault(r["doc_id"], r)
    docs = []
    for r in sorted(primary, key=lambda x: x["doc_id"]):
        doc_dir = EXTRACTED / r["doc_id"]
        if not (doc_dir / "text.txt").is_file():
            raise FileNotFoundError(f"missing extracted text for {r['doc_id']}: {doc_dir}")
        if r["lingua"] not in V2.LANGUAGES:
            raise ValueError(f"unsupported language {r['lingua']!r} for p4: {r['doc_id']}")
        m = manifest.get(r["doc_id"], {})
        docs.append(
            synth.SynthDoc(
                doc_id=r["doc_id"],
                text=(doc_dir / "text.txt").read_text("utf-8"),
                meta={
                    "emittente": m.get("emittente") or r.get("emittente"),
                    "titolo": m.get("titolo"),
                    "anno": m.get("anno"),
                    "tipo": m.get("tipo") or r.get("tipo"),
                },
                lang=r["lingua"],
                split=split,
                directory=doc_dir,
            )
        )
    return docs, other_ids


def test_gate(a: argparse.Namespace) -> str | None:
    """Refuse sealed test split unless ``--confirm-sealed-test`` is passed explicitly."""
    if getattr(a, "split", "train") == SEALED_SPLIT and not getattr(
        a, "confirm_sealed_test", False
    ):
        return "test split is sealed: pass --confirm-sealed-test (do not open before gate G3)"
    return None


# ---------------------------------------------------------------------------------- windows & pairs


class Entry:
    """Planned generation window (or passage pair): type, document, windows, prompt, context."""

    __slots__ = (
        "context",
        "d",
        "form",
        "header_span",
        "header_text",
        "is_index",
        "prompt",
        "qtype",
        "tid",
        "wins",
    )

    def __init__(
        self,
        qtype: str,
        d: synth.SynthDoc,
        wins: list,
        is_index: bool,
        form: str | None = None,
    ):
        self.qtype, self.d, self.wins, self.is_index, self.form = (
            qtype,
            d,
            wins,
            is_index,
            form,
        )
        self.prompt, self.context = "", []
        self.header_span: tuple[int, int] | None = None
        self.header_text: str | None = None
        self.tid = tid_of(qtype, d, wins, form)


def tid_of(qtype: str, d: synth.SynthDoc, wins: list, form: str | None = None) -> str:
    """Task ID with a single ``_`` before ``G`` so ``chunk_tasks`` treats each task as one unit."""
    suffix = P5.FORM_SUFFIX[form] if form else V2.SUFFIX[qtype]
    if qtype == "multihop2":
        fa, fb = wins
        return f"{d.doc_id}-{fa.start}-{fa.end}-{fb.start}-{fb.end}-{suffix}_G"
    return f"{d.doc_id}-{wins[0].start}-{wins[0].end}-{suffix}_G"


def _sample(windows: list, per_doc: int, rng: random.Random) -> list:
    if not per_doc or len(windows) <= per_doc:
        return list(windows)
    step = len(windows) / per_doc
    return [
        windows[rng.randrange(int(i * step), max(int(i * step) + 1, int((i + 1) * step)))]
        for i in range(per_doc)
    ]


def _round_robin(lists: list[list]) -> list:
    out = []
    for grp in itertools.zip_longest(*lists):
        out.extend(x for x in grp if x is not None)
    return out


def _has_rows(win: synth.Window, rows: list[tuple[int, int]]) -> bool:
    return any(a < win.end and win.start < b for a, b in rows)


def plan_windows(
    docs: list[synth.SynthDoc], qtype: str, *, tokens: int, per_doc: int, seed: int
) -> list[tuple[synth.SynthDoc, list]]:
    """Plan windows for ``puntuale`` (all) or ``tabella`` (containing table rows), round-robin across docs."""
    rng = random.Random(seed)
    lists = []
    for d in docs:
        if qtype == "tabella":
            complete_tables(d)
        win = synth.doc_windows(d.doc_id, d.text, window_tokens=tokens)
        if qtype == "tabella":
            win = [f for f in win if _has_rows(f, d.table_rows)]
            free_doc(d)
        lists.append([(d, [f]) for f in _sample(win, per_doc, rng)])
    return _round_robin(lists)


def plan_multihop(
    docs: list[synth.SynthDoc], *, tokens: int, pairs_per_doc: int, seed: int
) -> list[tuple[synth.SynthDoc, list]]:
    lists = []
    for d in docs:
        pairs = V2.multihop_pairs(d, pairs_per_doc, seed, passage_tokens=tokens)
        lists.append([(d, [fa, fb]) for fa, fb, _ in pairs])
    return _round_robin(lists)


def cap_per_type(a: argparse.Namespace, n_types: int) -> int | None:
    """Split ``--max-windows`` (or pilot 300) evenly across selected types."""
    total = a.max_windows
    if total is None and a.pilot:
        total = PILOT_WINDOWS
    if total is None:
        return None
    return max(1, total // max(n_types, 1))


def windows_per_doc(a: argparse.Namespace, cap: int | None, n_docs: int) -> int:
    if a.windows_per_doc:
        return a.windows_per_doc
    if a.pilot and cap:
        return math.ceil(1.3 * cap / max(n_docs, 1)) + 1
    return 10**9


def selected_types(a: argparse.Namespace) -> list[str]:
    if prompt_of(a) in V2.SLICE_PROMPTS:
        return sorted({P5.TYPE_BY_FORM[f] for f in selected_forms(a)})
    return list(V2.TYPES) if a.type == "all" else [a.type]


def _passage_label(letter: str, win: synth.Window) -> str:
    p0, p1 = win.pages
    return f"Passage {letter} (page {p0})" if p0 == p1 else f"Passage {letter} (pages {p0}-{p1})"


def prepare_prompt(v: Entry, questions_per_window: int, prompt: str = V2.PROMPT) -> None:
    d = v.d
    if v.qtype == "multihop2":
        fa, fb = v.wins
        ctx = V2.merge_context(synth.window_context(d, fa), synth.window_context(d, fb))
        passages = [
            (_passage_label("A", fa), d.text[fa.start : fa.end]),
            (_passage_label("B", fb), d.text[fb.start : fb.end]),
        ]
    else:
        win = v.wins[0]
        ctx = synth.window_context(d, win)
        passages = [("", d.text[win.start : win.end])]
    v.context = ctx
    extra: dict = {"form": v.form, "meta": d.meta} if v.form else {}
    if prompt == V2.PROMPT_SLICE2 and v.form == "tabella":
        extra["header"] = v.header_text
    v.prompt = V2.build_p4_prompt(
        v.qtype,
        d.lang,
        questions_per_window,
        doc_type=d.meta.get("tipo") or "?",
        passages=passages,
        context=ctx,
        prompt=prompt,
        **extra,
    )


def _by_doc(entries: list[Entry]) -> list[list[Entry]]:
    groups: dict[str, list[Entry]] = {}
    for v in entries:
        groups.setdefault(v.d.doc_id, []).append(v)
    return list(groups.values())


def build_entries(docs: list[synth.SynthDoc], types: list[str], a: argparse.Namespace) -> list[Entry]:
    """Build entries across ``types`` with prompts; index windows stay listed without LLM calls."""
    cap = cap_per_type(a, len(types))
    per_doc = windows_per_doc(a, cap, len(docs))
    entries: list[Entry] = []
    for qtype in types:
        if qtype == "multihop2":
            items = plan_multihop(
                docs,
                tokens=a.passage_tokens,
                pairs_per_doc=a.pairs_per_doc,
                seed=a.seed,
            )
        else:
            items = plan_windows(
                docs, qtype, tokens=a.window_tokens, per_doc=per_doc, seed=a.seed
            )
        calls = 0
        for d, wins in items:
            if cap is not None and calls >= cap:
                break
            is_idx = qtype != "multihop2" and synth.is_index_window(
                d.text[wins[0].start : wins[0].end]
            )
            if not is_idx:
                calls += 1
            entries.append(Entry(qtype, d, wins, is_idx))
    for group in _by_doc(entries):
        for v in group:
            if not v.is_index:
                prepare_prompt(v, a.questions_per_window, prompt_of(a))
        free_doc(group[0].d)
    return entries


def tasks_for(entries: list[Entry]) -> list[dict]:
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
        for v in entries
        if not v.is_index
    ]


def validate_task(tid: str, output: str) -> bool:
    form = V2.form_from_id(tid)
    if form is not None:
        return V2.valid_p5s_output(output, form)
    return V2.valid_output(output, V2.type_from_id(tid))


# ------------------------------------------------------------------------------- answer evaluation


def _header(d: synth.SynthDoc, span: tuple[int, int]) -> tuple[int, int] | None:
    if d.context() is not None:
        return synth.table_header_p3(d, span)
    return synth.answer_header(span, d.headers)


def _find_two(
    text: str, fa: synth.Window, fb: synth.Window, quotes: list[str]
) -> tuple[list[tuple[int, int] | None], list[synth.Window]]:
    """Match quote A in passage A and quote B in passage B (trying swapped order as fallback)."""
    a, b = quotes
    for fx, fy in ((fa, fb), (fb, fa)):
        sa = synth.find_quote(text, fx, a)
        sb = synth.find_quote(text, fy, b)
        if sa and sb:
            return [sa, sb], [fx, fy]
    return [None, None], [fa, fb]


def _evaluate_pair(
    v: Entry,
    c: dict,
    run: str,
    split: str,
    seen: set[str],
    prompt: str = V2.PROMPT,
) -> tuple[dict | None, list[str]]:
    """Return ``(record_or_None, rejection_reasons)`` without mutating ``seen``."""
    d = v.d
    text = d.text
    dom, alt = c["question"], c["question_alt"]
    if v.qtype == "multihop2":
        fa, fb = v.wins
        spans, wins = _find_two(text, fa, fb, c["quotes"])
        passage = f"{text[fa.start : fa.end]}\n{text[fb.start : fb.end]}"
        reasons = V2.rejection_reasons_p4(
            dom,
            c["quotes"],
            d.lang,
            qtype=v.qtype,
            meta=d.meta,
            passage=passage,
            context=v.context,
            spans=spans,
            question_alt=alt,
            seen=seen,
        )
        if reasons:
            return None, reasons
        texts = [text[s:e] for s, e in spans]
        rec = V2.p4_record(
            run=run,
            split=split,
            doc_id=d.doc_id,
            lang=d.lang,
            qtype=v.qtype,
            question=dom,
            question_alt=alt,
            texts=texts,
            spans=spans,
            windows=wins,
            prompt=prompt,
        )
        return rec, []
    win = v.wins[0]
    passage = text[win.start : win.end]
    span = synth.find_quote(text, win, c["quotes"][0])
    in_tab = [bool(span and synth.answer_type(span, d.table_rows) == "tabella")]
    header = _header(d, span) if (v.qtype == "tabella" and span and in_tab[0]) else None
    ht = text[header[0] : header[1]] if header else None
    reasons = V2.rejection_reasons_p4(
        dom,
        c["quotes"],
        d.lang,
        qtype=v.qtype,
        meta=d.meta,
        passage=passage,
        context=v.context,
        spans=[span],
        in_table=in_tab,
        header_text=ht,
        question_alt=alt,
        seen=seen,
    )
    if reasons:
        return None, reasons
    rec = V2.p4_record(
        run=run,
        split=split,
        doc_id=d.doc_id,
        lang=d.lang,
        qtype=v.qtype,
        question=dom,
        question_alt=alt,
        texts=[text[span[0] : span[1]]],
        spans=[span],
        windows=[win],
        header_span=header,
        header_text=ht,
        prompt=prompt,
    )
    return rec, []


def _evaluate_p5s(
    v: Entry,
    c: dict,
    run: str,
    split: str,
    seen: set[str],
    slice_name: str | None,
    prompt: str = V2.PROMPT_SLICE,
) -> tuple[list[dict], list[dict]]:
    """Return ``(records, rejections)`` for one ``p5s``/``p5s2`` candidate (atomic for ``coppia``)."""
    d = v.d
    text = d.text
    win = v.wins[0]
    passage = text[win.start : win.end]
    span = synth.find_quote(text, win, c["quotes"][0])
    in_tab = [bool(span and synth.answer_type(span, d.table_rows) == "tabella")]
    header = _header(d, span) if (v.qtype == "tabella" and span and in_tab[0]) else None
    ht = text[header[0] : header[1]] if header else None
    is_pair = v.form == "coppia"
    questions = (
        [("senza_nome", c["questions"]["senza_nome"]), ("con_nome", c["questions"]["con_nome"])]
        if is_pair
        else [(None, c["question"])]
    )
    outcomes = []
    for var, dom in questions:
        reasons = V2.rejection_reasons_p4(
            dom,
            c["quotes"],
            d.lang,
            qtype=v.qtype,
            meta=d.meta,
            passage=passage,
            context=v.context,
            spans=[span],
            in_table=in_tab,
            header_text=ht,
            seen=seen,
            form=v.form,
            variant=var,
            prompt=prompt,
        )
        if (
            prompt == V2.PROMPT_SLICE2
            and v.form == "tabella"
            and header is not None
            and v.header_span is not None
            and tuple(header) != tuple(v.header_span)
        ):
            reasons = [*reasons, "table_differs_from_hint"]
        outcomes.append((var, dom, reasons))
    if is_pair and V2.question_key(questions[0][1]) == V2.question_key(questions[1][1]):
        outcomes = [(var, dom, [*reasons, "pair_identical"]) for var, dom, reasons in outcomes]
    if any(reasons for _, _, reasons in outcomes):
        rejections = []
        for var, dom, reasons in outcomes:
            if is_pair:
                reasons = [f"{var}:{m}" for m in reasons] or ["pair_rejected_by_sibling"]
            rejections.append(
                {
                    "question": dom[:300],
                    "quotes": [x[:300] for x in c["quotes"]],
                    "reasons": reasons,
                    **({"variant": var} if var else {}),
                }
            )
        return [], rejections
    pair_id = (
        "pair-" + hashlib.sha1(f"{run}:{d.doc_id}:{span}:{questions[0][1]}".encode()).hexdigest()[:10]
        if is_pair
        else None
    )
    records = [
        V2.p4_record(
            run=run,
            split=split,
            doc_id=d.doc_id,
            lang=d.lang,
            qtype=v.qtype,
            question=dom,
            texts=[text[span[0] : span[1]]],
            spans=[span],
            windows=[win],
            header_span=header,
            header_text=ht,
            prompt=prompt,
            form=v.form,
            pair_id=pair_id,
            variant=var,
            slice_name=slice_name,
        )
        for var, dom, _ in outcomes
    ]
    return records, []


def process_response(
    v: Entry,
    raw: str,
    *,
    run: str,
    split: str,
    seen: set[str],
    prompt: str = V2.PROMPT,
    slice_name: str | None = None,
) -> tuple[list[dict], dict]:
    """Parse and filter one model response into ``(accepted_records, attempt_log_row)``."""
    obj = synth.extract_json(raw)
    row = {
        "wid": v.tid,
        "type": v.qtype,
        "doc_id": v.d.doc_id,
        "pages": [list(f.pages) for f in v.wins],
        "version": prompt,
        "raw": raw[:8000],
        "proposed": 0,
        "accepted": 0,
        "rejections": [],
        "reasons": {},
    }
    if v.form:
        row["form"] = v.form
    if obj is None:
        row["rejections"].append("invalid_json")
    accepted: list[dict] = []
    pairs = V2.p5s_pairs(obj, v.form) if v.form else V2.p4_pairs(obj, v.qtype)
    for c in pairs:
        if v.form:
            row["proposed"] += 2 if v.form == "coppia" else 1
            recs, rejs = _evaluate_p5s(v, c, run, split, seen, slice_name, prompt)
            row["rejections"].extend(rejs)
            for rec in recs:
                accepted.append(rec)
                seen.add(V2.question_key(rec["question"]))
                row["accepted"] += 1
            continue
        row["proposed"] += 1
        rec, reasons = _evaluate_pair(v, c, run, split, seen, prompt)
        if rec is None:
            row["rejections"].append(
                {
                    "question": c["question"][:300],
                    "quotes": [x[:300] for x in c["quotes"]],
                    "reasons": reasons,
                }
            )
            continue
        accepted.append(rec)
        seen.add(V2.question_key(rec["question"]))
        row["accepted"] += 1
    counts = Counter(m for s in row["rejections"] if isinstance(s, dict) for m in s["reasons"])
    if obj is None:
        counts["invalid_json"] += 1
    row["reasons"] = dict(counts)
    return accepted, row


def rebuild(
    entries: list[Entry],
    work_dir: Path,
    run: str,
    split: str,
    other_ids: set[str],
    prompt: str = V2.PROMPT,
    slice_name: str | None = None,
) -> tuple[list[dict], list[dict], int]:
    """Re-derive kept records and attempt log deterministically from ``work_dir/cache.jsonl``."""
    cache = RR.Cache(work_dir / "cache.jsonl")
    reg = registry_rows_by_id(work_dir)
    questions: list[dict] = []
    log: list[dict] = []
    seen: set[str] = set()
    missing = 0
    allowed = {v.d.doc_id for v in entries}
    for group in _by_doc(entries):
        d = group[0].d
        complete_tables(d)
        for v in group:
            if v.is_index:
                log.append(
                    {
                        "wid": v.tid,
                        "type": v.qtype,
                        "doc_id": d.doc_id,
                        "pages": [list(f.pages) for f in v.wins],
                        "version": prompt,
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
            acc, row = process_response(
                v, raw, run=run, split=split, seen=seen, prompt=prompt, slice_name=slice_name
            )
            r = reg.get(v.tid)
            row.update(
                {
                    "tokens": (r.get("tokens", r.get("token")) if r else None),
                    "tokens_in": r.get("in") if r else None,
                    "tokens_out": r.get("out") if r else None,
                    "tokens_reasoning": (
                        r.get("reasoning", r.get("ragionamento")) if r else None
                    ),
                    "seconds": r.get("dur") if r else None,
                    "prompt_chars": len(v.prompt),
                }
            )
            for q in acc:
                if q["doc_id"] in other_ids or q["doc_id"] not in allowed:
                    raise AssertionError(
                        f"record outside split {split}: {q['qid']} {q['doc_id']}"
                    )
            questions += acc
            log.append(row)
        free_doc(d)
    return questions, log, missing


# ---------------------------------------------------------------------------------- internal slice (p5s)


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def total_windows_p5s(a: argparse.Namespace) -> int:
    return a.max_windows if a.max_windows is not None else PILOT_P5S


def gold_paths(a: argparse.Namespace) -> list[Path]:
    return [Path(x) for x in (getattr(a, "exclude_gold", None) or DEFAULT_GOLD_SLICE)]


def load_gold(paths: list[Path]) -> dict[str, list[tuple[int, int]]]:
    """``doc_id -> [(start, end)]`` across all ``answer_char_spans`` (including headers)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for p in paths:
        if not Path(p).is_file():
            raise FileNotFoundError(f"gold spans jsonl not found: {p}")
        for r in read_jsonl(Path(p)):
            for sp in r.get("answer_char_spans") or []:
                out.setdefault(r["doc_id"], []).append((int(sp[0]), int(sp[1])))
    return out


def window_hits_gold(win: synth.Window, spans: list[tuple[int, int]]) -> bool:
    return any(a < win.end and win.start < b for a, b in spans)


def selected_forms(a: argparse.Namespace) -> list[str]:
    text = getattr(a, "forms", None)
    if not text:
        return list(P5.FORMS)
    items = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in items if x not in P5.FORMS]
    if unknown or not items:
        raise ValueError(f"--forms: unknown forms {unknown} (allowed: {', '.join(P5.FORMS)})")
    if len(set(items)) != len(items):
        raise ValueError("--forms: duplicate form listed")
    return [f for f in P5.FORMS if f in items]


def form_quotas(a: argparse.Namespace, forms: list[str]) -> dict[str, float]:
    weights: dict[str, float] = {f: float(P5.DEFAULT_QUOTES[f]) for f in forms}
    text = getattr(a, "quotas", None)
    for item in [x.strip() for x in (text or "").split(",") if x.strip()]:
        form, sep, val = item.partition("=")
        form = form.strip()
        if not sep or form not in P5.FORMS:
            raise ValueError(
                f"--quotas: {item!r} must be form=weight with form in {', '.join(P5.FORMS)}"
            )
        if form not in weights:
            raise ValueError(f"--quotas: form {form!r} is not in --forms")
        try:
            w = float(val)
        except ValueError:
            raise ValueError(f"--quotas: non-numeric weight in {item!r}") from None
        if not w > 0:
            raise ValueError(f"--quotas: weight for {form!r} must be positive")
        weights[form] = w
    return {f: (int(v) if v == int(v) else v) for f, v in weights.items()}


def allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Allocate ``total`` proportionally via largest-remainder rounding."""
    s = sum(weights.values())
    exact = {f: total * p / s for f, p in weights.items()}
    base = {f: int(v) for f, v in exact.items()}
    rem = total - sum(base.values())
    for f in sorted(weights, key=lambda f: (-(exact[f] - base[f]), P5.FORMS.index(f)))[:rem]:
        base[f] += 1
    return base


def filter_slice(docs: list[synth.SynthDoc], slice_name: str) -> tuple[list[synth.SynthDoc], dict]:
    """Dev primary docs belonging to ``slice_name`` per ``data/slice-interna/split.json``."""
    if slice_name not in SLICES:
        raise ValueError(f"unknown slice {slice_name!r}: {SLICES}")
    if not SLICE_SPLIT.is_file():
        raise FileNotFoundError(f"slice assignment file not found: {SLICE_SPLIT}")
    raw_split = json.loads(SLICE_SPLIT.read_text("utf-8"))
    labels = raw_split.get("documenti", raw_split.get("documents", {}))
    wanted = {doc for doc, lab in labels.items() if lab == slice_name}
    chosen = [d for d in docs if d.doc_id in wanted]
    if any(d.split != "dev" for d in chosen):
        raise AssertionError("slice document outside dev")
    missing = sorted(wanted - {d.doc_id for d in chosen})
    info = {
        "slice": slice_name,
        "docs_in_split_json": len(wanted),
        "primary_dev_docs": len(docs),
        "used_docs": len(chosen),
        "missing_from_primary_dev": missing,
        "languages": dict(Counter(d.lang for d in chosen)),
    }
    return chosen, info


def main_table(
    d: synth.SynthDoc, f: synth.Window
) -> tuple[tuple[int, int], str, int, float] | None:
    """``(header_span, header_text, valid_row_count, table_fraction)`` for best valid table in ``f``."""
    by_h: dict[tuple[int, int], list[int]] = {}
    for a, b in d.table_rows[bisect.bisect_left(d.table_rows, (f.start, -1)) :]:
        if a >= f.end:
            break
        if b > f.end:
            continue
        h = _header(d, (a, b))
        if h is None or h[1] > a:
            continue
        ht = d.text[h[0] : h[1]]
        if len(ht) > HEADER_MAX_CHARS or synth.eval_header(ht, d.text[a:b]):
            continue
        acc = by_h.setdefault(tuple(h), [0, 0, 0])
        acc[0] += 1
        acc[1] += b - a
        acc[2] += bool(re.search(r"\d", d.text[a:b]))
    by_h = {h: v for h, v in by_h.items() if v[2] >= TABLE_DIGITS_MIN * v[0]}
    if not by_h:
        return None
    h, (n, chars, _digits) = max(by_h.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    return h, d.text[h[0] : h[1]], n, chars / max(f.end - f.start, 1)


def table_row_fraction(d: synth.SynthDoc, f: synth.Window) -> float:
    """Fraction of window chars covered by any table row."""
    chars = 0
    for a, b in d.table_rows[bisect.bisect_left(d.table_rows, (f.start, -1)) :]:
        if a >= f.end:
            break
        chars += min(b, f.end) - max(a, f.start)
    return chars / max(f.end - f.start, 1)


def doc_pool(
    d: synth.SynthDoc,
    tokens: int,
    gold_spans: list[tuple[int, int]],
    *,
    p5s2: bool = False,
    run_windows: list[tuple[int, int]] = (),
) -> tuple[dict, dict[str, list[synth.Window]], dict[str, list[synth.Window]]]:
    """Return ``(counts, candidates_by_form, free_by_form)`` for one document."""
    complete_tables(d)
    all_wins = synth.doc_windows(d.doc_id, d.text, window_tokens=tokens)
    useful = [f for f in all_wins if not synth.is_index_window(d.text[f.start : f.end])]
    has_name = bool(
        str(d.meta.get("emittente") or "").strip() or str(d.meta.get("titolo") or "").strip()
    )
    details: dict[int, dict] = {}
    if p5s2:
        for f in useful:
            mt = main_table(d, f) if _has_rows(f, d.table_rows) else None
            if mt is not None and not (mt[2] >= TABLE_ROWS_MIN and mt[3] >= TABLE_FRACTION_MIN):
                mt = None
            details[f.start] = {"fraction": table_row_fraction(d, f), "table": mt and mt[:3]}
        tables = [f for f in useful if details[f.start]["table"] is not None]
    else:
        tables = [f for f in useful if _has_rows(f, d.table_rows)]
    cand = {
        "breve": useful,
        "richiesta": useful,
        "preambolo": useful,
        "coppia": useful if has_name else [],
        "tabella": tables,
        "lunga": [
            f
            for f in useful
            if V2.max_continuous_prose(d.text, f.start, f.end, d.table_rows) >= LONG_SPAN_MIN
        ],
    }
    hit_gold = {f.start: window_hits_gold(f, gold_spans) for f in useful}
    hit_run = {
        f.start: window_hits_gold(f, list(run_windows)) and not hit_gold[f.start] for f in useful
    }
    free = {
        form: [f for f in fs if not hit_gold[f.start] and not hit_run[f.start]]
        for form, fs in cand.items()
    }
    counts: dict = {
        "windows": len(all_wins),
        "index": len(all_wins) - len(useful),
        "useful": len(useful),
        "excluded_gold": sum(hit_gold.values()),
    }
    if p5s2:
        counts["excluded_run"] = sum(hit_run.values())
        counts["details"] = details
    free_doc(d)
    return counts, cand, free


def allocate_with_min(
    total: int, weights: dict[str, float], minimum: int, available: dict[str, int]
) -> dict[str, int]:
    """``allocate`` ensuring at least ``min(minimum, available[form])`` windows per form."""
    base = allocate(total, weights)
    if not minimum:
        return base
    floor = {f: min(minimum, available.get(f, 0)) for f in weights}
    if sum(floor.values()) > total:
        raise ValueError(
            f"--min-per-form {minimum}: minima sum ({sum(floor.values())}) exceeds windows ({total})"
        )
    for f in sorted(weights, key=P5.FORMS.index):
        while base[f] < floor[f]:
            donors = [g for g in weights if g != f and base[g] > floor[g]]
            g = max(donors, key=lambda g: (base[g] - floor[g], -P5.FORMS.index(g)))
            base[g] -= 1
            base[f] += 1
    return base


def assign_by_coverage(
    forms: list[str],
    requests: dict[str, int],
    free: dict[str, dict[str, list[synth.Window]]],
    seed: int,
    fractions: dict[tuple[str, int], float],
) -> dict[str, list[tuple[str, synth.Window]]]:
    """``p5s2``: greedily balance assigned windows across documents (most constrained forms first)."""
    docs = sorted(free)
    order = sorted(docs, key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest())
    rank = {x: i for i, x in enumerate(order)}
    doc_total: Counter = Counter()
    used: set[tuple[str, int]] = set()
    out: dict[str, list[tuple[str, synth.Window]]] = {}
    for form in [f for f in ASSIGNMENT_ORDER if f in forms]:
        queues: dict[str, list[synth.Window]] = {}
        for doc in docs:
            fs = list(free[doc][form])
            random.Random(f"{seed}:{form}:{doc}").shuffle(fs)
            if form in PROSE_FIRST_FORMS:
                fs.sort(key=lambda f, doc=doc: round(fractions.get((doc, f.start), 0.0), 1))
            queues[doc] = fs[::-1]
        per_form_doc: Counter = Counter()
        chosen: list[tuple[str, synth.Window]] = []
        while len(chosen) < requests[form]:
            for doc in docs:
                while queues[doc] and (doc, queues[doc][-1].start) in used:
                    queues[doc].pop()
            avail = [doc for doc in docs if queues[doc]]
            if not avail:
                break
            doc = min(avail, key=lambda x: (doc_total[x], per_form_doc[x], rank[x]))
            f = queues[doc].pop()
            used.add((doc, f.start))
            doc_total[doc] += 1
            per_form_doc[doc] += 1
            chosen.append((doc, f))
        out[form] = chosen
    return out


def windows_from_run(
    args_list: list[str], slice_name: str, out_root: Path
) -> tuple[dict[str, list[tuple[int, int]]], list[dict]]:
    """Collect window spans from prior slice runs (supports ``.tentativi.jsonl`` and ``.attempts.jsonl``)."""
    out: dict[str, list[tuple[int, int]]] = {}
    sources: list[dict] = []
    for arg in args_list:
        p = Path(arg)
        if p.is_dir():
            files = sorted(p.glob("*.tentativi.jsonl")) or sorted(p.glob("*.attempts.jsonl"))
        elif p.is_file():
            files = [p]
        else:
            files = sorted(
                Path(out_root).glob(f"fetta-{slice_name}-*-luna-{arg}/*.tentativi.jsonl")
            ) or sorted(
                Path(out_root).glob(f"fetta-{slice_name}-*-luna-{arg}/*.attempts.jsonl")
            )
        if len(files) != 1:
            raise FileNotFoundError(
                f"--exclude-windows-run {arg!r}: expected 1 attempts file, found {len(files)}"
            )
        n = 0
        for r in read_jsonl(files[0]):
            m = re.match(r"^(?P<doc>.+)-(?P<s>\d+)-(?P<e>\d+)-[a-z]+_G$", r["wid"])
            if not m:
                raise ValueError(f"unrecognized window id in {files[0]}: {r['wid']!r}")
            out.setdefault(m["doc"], []).append((int(m["s"]), int(m["e"])))
            n += 1
        sources.append({"arg": arg, "file": str(files[0]), "windows": n})
    return out, sources


def excluded_windows_fingerprint(excluded: dict[str, list[tuple[int, int]]]) -> str:
    items = sorted(f"{doc}:{s}:{e}" for doc, spans in excluded.items() for s, e in spans)
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def no_windows_reason(c: dict) -> str:
    if c["windows"] == 0:
        return "no windows (document too short or empty)"
    if c["useful"] == 0:
        return "no useful windows (all index)"
    if c["free_before_run"] == 0:
        return f"all {c['useful']} useful windows overlap known gold spans"
    if c["free"] == 0:
        return (
            f"only {c['free_before_run']} of {c['useful']} useful windows avoid gold, "
            "all used by excluded runs"
        )
    return "remaining free windows only fit already-filled or unselected forms"


def build_entries_p5s(
    docs: list[synth.SynthDoc], a: argparse.Namespace
) -> tuple[list[Entry], dict]:
    """Build entries and selection metadata for ``p5s`` and ``p5s2``."""
    p5s2 = prompt_of(a) == V2.PROMPT_SLICE2
    forms = selected_forms(a)
    weights = form_quotas(a, forms)
    total = total_windows_p5s(a)
    g_paths = gold_paths(a)
    gold = load_gold(g_paths)
    excluded, run_sources = (
        windows_from_run(getattr(a, "exclude_windows_run", None) or [], a.slice, a.out_root)
        if p5s2
        else ({}, [])
    )
    free_by_doc: dict[str, dict[str, list[synth.Window]]] = {}
    win_tot: Counter = Counter()
    cand_n: Counter = Counter()
    free_n: Counter = Counter()
    details: dict[tuple[str, int], dict] = {}
    by_doc: dict[str, dict] = {}
    for d in sorted(docs, key=lambda x: x.doc_id):
        counts, cand, free = doc_pool(
            d,
            a.window_tokens,
            gold.get(d.doc_id, []),
            p5s2=p5s2,
            run_windows=excluded.get(d.doc_id, []),
        )
        for k, v in counts.pop("details", {}).items():
            details[(d.doc_id, k)] = v
        win_tot.update(counts)
        free_by_doc[d.doc_id] = free
        for form in forms:
            cand_n[form] += len(cand[form])
            free_n[form] += len(free[form])
        by_doc[d.doc_id] = {
            "language": d.lang,
            **counts,
            "free_before_run": counts["useful"] - counts["excluded_gold"],
            "free": counts["useful"] - counts["excluded_gold"] - counts.get("excluded_run", 0),
            "free_by_form": {form: len(free[form]) for form in forms},
        }
    if p5s2:
        requests = allocate_with_min(
            total, weights, a.min_per_form, {f: free_n[f] for f in forms}
        )
        fractions = {k: v["fraction"] for k, v in details.items()}
        chosen = assign_by_coverage(forms, requests, free_by_doc, a.seed, fractions)
    else:
        requests = allocate(total, weights)
        chosen = {}
        used: set[tuple[str, int]] = set()
        for form in [f for f in ASSIGNMENT_ORDER if f in forms]:
            lists = []
            for d in sorted(docs, key=lambda x: x.doc_id):
                fs = [f for f in free_by_doc[d.doc_id][form] if (d.doc_id, f.start) not in used]
                random.Random(f"{a.seed}:{form}:{d.doc_id}").shuffle(fs)
                lists.append([(d, f) for f in fs])
            chosen[form] = []
            for d, f in _round_robin(lists)[: requests[form]]:
                used.add((d.doc_id, f.start))
                chosen[form].append((d.doc_id, f))
    by_id = {d.doc_id: d for d in docs}
    entries: list[Entry] = []
    for form in [f for f in ASSIGNMENT_ORDER if f in forms]:
        for doc, f in chosen[form]:
            v = Entry(P5.TYPE_BY_FORM[form], by_id[doc], [f], False, form)
            if p5s2 and form == "tabella":
                span, text, _n = details[(doc, f.start)]["table"]
                v.header_span, v.header_text = tuple(span), text
            entries.append(v)
    for group in _by_doc(entries):
        for v in group:
            prepare_prompt(v, a.questions_per_window, prompt_of(a))
        free_doc(group[0].d)
    assigned = Counter(v.form for v in entries)
    info: dict = {
        "window_tokens": a.window_tokens,
        "excluded_gold": {
            "files": [str(p) for p in g_paths],
            "docs_with_gold": len(gold),
            "spans": sum(len(x) for x in gold.values()),
        },
        "windows": {
            "total": win_tot["windows"],
            "index": win_tot["index"],
            "useful": win_tot["useful"],
            "excluded_gold": win_tot["excluded_gold"],
            "free": win_tot["useful"] - win_tot["excluded_gold"],
        },
        "total_calls_requested": total,
        "by_form": {
            form: {
                "weight": weights[form],
                "requested": requests[form],
                "candidates": cand_n[form],
                "excluded_gold": cand_n[form] - free_n[form],
                "free": free_n[form],
                "assigned": assigned[form],
                "missing": requests[form] - assigned[form],
            }
            for form in forms
        },
    }
    if p5s2:
        info["windows"]["excluded_run"] = win_tot["excluded_run"]
        info["windows"]["free"] = (
            win_tot["useful"] - win_tot["excluded_gold"] - win_tot["excluded_run"]
        )
        for form in forms:
            info["by_form"][form]["excluded_gold_or_run"] = info["by_form"][form].pop(
                "excluded_gold"
            )
        info["min_per_form"] = a.min_per_form
        info["excluded_run_windows"] = {
            "sources": run_sources,
            "windows": sum(len(x) for x in excluded.values()),
            "fingerprint": excluded_windows_fingerprint(excluded),
        }
        for doc, x in by_doc.items():
            x["assigned_by_form"] = {
                form: sum(1 for dd, _ in chosen[form] if dd == doc) for form in forms
            }
            x["assigned"] = sum(x["assigned_by_form"].values())
            x["no_windows_reason"] = None if x["assigned"] else no_windows_reason(x)
        info["by_doc"] = by_doc
        tab = [details[(v.d.doc_id, v.wins[0].start)]["table"] for v in entries if v.form == "tabella"]
        info["table_headers"] = {
            "assigned_table_windows": len(tab),
            "valid_rows_min_max": [
                min((t[2] for t in tab), default=0),
                max((t[2] for t in tab), default=0),
            ],
            "max_header_chars": max((len(t[1]) for t in tab), default=0),
        }
    return entries, info


def print_dry_run_p5s(
    a: argparse.Namespace,
    chosen: list[synth.SynthDoc],
    entries: list[Entry],
    info: dict,
    doc_info: dict,
    other_ids: set[str],
) -> None:
    f = info["windows"]
    print(
        f"slice {a.slice} (prompt {prompt_of(a)}): {doc_info['used_docs']} docs used "
        f"({doc_info['docs_in_split_json']} in split.json, {doc_info['primary_dev_docs']} primary dev; "
        f"missing from primary dev: {len(doc_info['missing_from_primary_dev'])}); languages "
        f"{doc_info['languages']}; disjoint from {len(other_ids)} other-split IDs: verified"
    )
    o = info["excluded_gold"]
    print(
        f"known gold spans: {o['spans']} across {o['docs_with_gold']} docs ({len(o['files'])} files); "
        f"windows of {info['window_tokens']} tokens: {f['total']} total, {f['index']} index, "
        f"{f['useful']} useful, EXCLUDED (gold overlap): {f['excluded_gold']}"
        + (
            f", EXCLUDED (prior run overlap): {f['excluded_run']}"
            if "excluded_run" in f
            else ""
        )
        + f", free {f['free']}"
    )
    if "excluded_run_windows" in info:
        r = info["excluded_run_windows"]
        print(
            f"excluded run windows: {r['windows']} from {[x['file'] for x in r['sources']]}; "
            f"fingerprint {r['fingerprint'][:16]}"
        )
    print(
        f"run: {info['total_calls_requested']} windows requested (pilot cap {PILOT_P5S} if no "
        f"--max-windows); prompt {prompt_of(a)}"
    )
    tot_calls = tot_in = tot_out = 0
    for form, x in info["by_form"].items():
        vv = [v for v in entries if v.form == form]
        tin = sum(int(len(v.prompt) / 3.5) for v in vv)
        tout = len(vv) * a.questions_per_window * FORM_OUT_TOKENS[form]
        mean_len = round(sum(len(v.prompt) for v in vv) / len(vv)) if vv else 0
        langs = dict(Counter(v.d.lang for v in vv))
        excl_n = x.get("excluded_gold", x.get("excluded_gold_or_run"))
        excl_lbl = "gold or run" if "excluded_gold_or_run" in x else "gold"
        print(
            f"  {form}: weight {x['weight']}, requested {x['requested']}, candidates {x['candidates']} "
            f"(excluded by {excl_lbl} {excl_n}, free {x['free']}), assigned {x['assigned']}"
            + (f" (SHORT {x['missing']})" if x["missing"] else "")
            + f", calls {len(vv)}, languages {langs}, mean prompt {mean_len} chars, "
            f"in tokens ~{tin}, out tokens ~{tout}"
        )
        tot_calls += len(vv)
        tot_in += tin
        tot_out += tout
    budgets = dry_run_budgets(run_dir(a) / "lavoro", a)
    fits = tot_calls <= budgets.calls and tot_in + tot_out <= budgets.tokens
    print(
        f"total: ESTIMATED CALLS {tot_calls} (one per window), in tokens ~{tot_in}, out tokens ~{tot_out}; "
        f"budgets {vars(budgets)}; fits_budget: {fits}"
    )
    if a.max_parallel > RATE_LIMIT_THRESHOLD:
        print(
            f"WARNING: --max-parallel {a.max_parallel} exceeds {RATE_LIMIT_THRESHOLD} (rate limits observed)"
        )
    if "by_doc" in info:
        print_coverage(info, [f for f in P5.FORMS if f in info["by_form"]])
    first = next((v for v in entries if not v.is_index), None)
    if first:
        print(f"example task ID: {first.tid}; prompt {len(first.prompt)} chars")
    print("dry-run: no calls made, no files written")


def print_coverage(info: dict, forms: list[str]) -> None:
    """Print document x form assignment matrix for ``p5s2``."""
    per_form = ", ".join(f"{f}: {info['by_form'][f]['assigned']}" for f in forms)
    print(f"min per form: {info['min_per_form']}; assigned by form {{{per_form}}}")
    t = info.get("table_headers")
    if t:
        print(
            f"tabella: {t['assigned_table_windows']} windows with known header, valid table rows "
            f"min-max {t['valid_rows_min_max']}, longest header {t['max_header_chars']} chars"
        )
    tags = {f: P5.FORM_SUFFIX[f] for f in forms}
    print("coverage per doc (assigned by form; free = useful non-excluded windows; lg):")
    print("  " + "doc".ljust(10) + " lg " + " ".join(tags[f].rjust(3) for f in forms) + "  TOT free/useful")
    missing = []
    for doc, x in info["by_doc"].items():
        row = " ".join(str(x["assigned_by_form"][f]).rjust(3) for f in forms)
        print(f"  {doc[:10].ljust(10)} {x['language']}  {row}  {str(x['assigned']).rjust(3)} {x['free']}/{x['useful']}")
        if not x["assigned"]:
            missing.append((doc, x["no_windows_reason"]))
    n = len(info["by_doc"])
    print(f"documents with at least one window: {n - len(missing)}/{n}")
    for doc, reason in missing:
        print(f"  NO windows: {doc}: {reason}")


def print_prompts(entries: list[Entry], n: int, forms: list[str]) -> None:
    """Print up to ``n`` complete prompts (one per form and language) without model calls."""
    printed = 0
    for form in forms:
        for lang in V2.LANGUAGES:
            if printed >= n:
                return
            v = next((x for x in entries if x.form == form and x.d.lang == lang and not x.is_index), None)
            if v is None:
                print(f"===== {form} / {lang}: no window assigned for this language =====")
                continue
            print(f"===== PROMPT {form} / {lang} (id {v.tid}, {len(v.prompt)} chars) =====")
            print(v.prompt)
            print(f"===== END {form} / {lang} =====")
            printed += 1


# -------------------------------------------------------------------------------------- dirs & run


def run_dir(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{run_name(a)}"


def run_name(a: argparse.Namespace) -> str:
    if prompt_of(a) in V2.SLICE_PROMPTS:
        return f"fetta-{a.slice}-{prompt_of(a)}-luna-{a.run}"
    return f"{a.split}-{prompt_of(a)}-luna-{a.run}"


def prompt_of(a: argparse.Namespace) -> str:
    return getattr(a, "prompt", None) or V2.PROMPT


def resolve_prompt(a: argparse.Namespace) -> None:
    """Resolve ``a.prompt`` before opening any run directory."""
    if a.prompt in V2.SLICE_PROMPTS or getattr(a, "slice", None) is not None:
        a.prompt = a.prompt or V2.PROMPT_SLICE
        return
    if a.prompt is not None or a.cmd == "run":
        a.prompt = a.prompt or V2.PROMPT
        return
    existing = [
        p
        for p in V2.TYPED_PROMPTS
        if (Path(a.out_root) / f"{a.split}-{p}-luna-{a.run}").is_dir()
    ]
    if len(existing) > 1:
        raise ValueError(f"run {a.run!r} exists under both p4 and p4t: pass --prompt explicitly")
    if not existing:
        a.prompt = V2.PROMPT
        return
    dir_prompt = existing[0]
    p = dir_prompt
    info = Path(a.out_root) / f"{a.split}-{dir_prompt}-luna-{a.run}" / "run.json"
    if info.is_file():
        p = json.loads(info.read_text("utf-8")).get("prompt", V2.PROMPT)
    if p != dir_prompt:
        raise ValueError(
            f"run {a.run!r} is in {dir_prompt} dir but run.json says prompt {p!r}: pass --prompt"
        )
    a.prompt = p


def locked_params(a: argparse.Namespace, types: list[str]) -> dict:
    out: dict = {
        "prompt": prompt_of(a),
        "questions_per_window": a.questions_per_window,
        "window_tokens": a.window_tokens,
        "passage_tokens": a.passage_tokens,
        "model": MODEL,
        "thinking": THINKING,
        "split": a.split,
        "types": sorted(types),
    }
    if prompt_of(a) in V2.SLICE_PROMPTS:
        forms = selected_forms(a)
        out.update(
            {
                "slice": a.slice,
                "forms": sorted(forms),
                "quotas": form_quotas(a, forms),
                "exclude_gold": sorted(_sha256(p) for p in gold_paths(a)),
            }
        )
    if prompt_of(a) == V2.PROMPT_SLICE2:
        excl, _sources = windows_from_run(
            getattr(a, "exclude_windows_run", None) or [], a.slice, a.out_root
        )
        out.update({"min_per_form": a.min_per_form, "exclude_windows": excluded_windows_fingerprint(excl)})
    return out


def _locked_value(old: dict, key: str):
    """Read a locked value from ``run.json`` (supports legacy Italian field names and implicit p4)."""
    legacy = _LEGACY_LOCK_KEYS.get(key)
    val = old.get(key, old.get(legacy) if legacy else None)
    if key == "prompt" and val is None:
        return V2.PROMPT
    return val


def verify_lock(run_path: Path, a: argparse.Namespace, types: list[str]) -> dict | None:
    """Reject resuming a run if any prompt/window/split-affecting parameter changed."""
    p = run_path / "run.json"
    if not p.is_file():
        return None
    old = json.loads(p.read_text("utf-8"))
    new = locked_params(a, types)
    keys = (
        LOCKED_KEYS
        + (P5S_KEYS if prompt_of(a) in V2.SLICE_PROMPTS else ())
        + (P5S2_KEYS if prompt_of(a) == V2.PROMPT_SLICE2 else ())
    )
    diffs = {k: (_locked_value(old, k), new[k]) for k in keys if _locked_value(old, k) != new[k]}
    if diffs:
        raise ValueError(f"run {a.run!r} is locked to other parameters {diffs}: use a new --run")
    sel_keys = (
        ("seed", "seme"),
        ("pilot", "piloto"),
        ("max_windows", "max_finestre"),
        ("windows_per_doc", "finestre_per_documento"),
    )
    prev_sel = {en: old.get(en, old.get(it)) for en, it in sel_keys}
    cur_sel = {en: getattr(a, en) for en, _ in sel_keys}
    if prev_sel != cur_sel:
        print(f"WARNING: selection differs from previous launch {prev_sel} -> {cur_sel}", flush=True)
    return old


def write_lock(run_path: Path, a: argparse.Namespace, types: list[str], old: dict | None) -> None:
    info = {
        **(old or {"created": _now()}),
        **locked_params(a, types),
        "seed": a.seed,
        "pilot": a.pilot,
        "max_windows": a.max_windows,
        "windows_per_doc": a.windows_per_doc,
        "pairs_per_doc": a.pairs_per_doc,
        "last_start": _now(),
    }
    write_json_atomic(run_path / "run.json", info)


def _new_budgets(a: argparse.Namespace) -> RR.Budget:
    b = RR.Budget(sol_calls=0, **DEFAULT_BUDGETS)
    if prompt_of(a) in V2.SLICE_PROMPTS:
        b.calls = total_windows_p5s(a)
    return b


def run_budgets(work_dir: Path, a: argparse.Namespace) -> RR.Budget:
    p = work_dir / "budget.json"
    b = RR.Budget.from_file(p) if p.is_file() else _new_budgets(a)
    if a.max_calls is not None:
        b.calls = a.max_calls
    if a.max_tokens is not None:
        b.tokens = a.max_tokens
    if a.max_calls_per_hour is not None:
        b.calls_per_hour = a.max_calls_per_hour
    b.sol_calls = 0
    work_dir.mkdir(parents=True, exist_ok=True)
    b.save(p)
    return b


def dry_run_budgets(work_dir: Path, a: argparse.Namespace) -> RR.Budget:
    p = work_dir / "budget.json"
    b = RR.Budget.from_file(p) if p.is_file() else _new_budgets(a)
    for k, v in (
        ("calls", a.max_calls),
        ("tokens", a.max_tokens),
        ("calls_per_hour", a.max_calls_per_hour),
    ):
        if v is not None:
            setattr(b, k, v)
    return b


# ---------------------------------------------------------------------------------- outputs & summary


def stats(
    entries: list[Entry], questions: list[dict], log: list[dict], missing: int, prompt: str = V2.PROMPT
) -> dict:
    reasons: Counter = Counter()
    for r in log:
        reasons.update(r["reasons"])
    by_type: dict[str, dict] = {}
    for qtype in V2.TYPES:
        vv = [v for v in entries if v.qtype == qtype]
        if not vv:
            continue
        rows = [r for r in log if r["type"] == qtype and r["rejections"] != ["index_window"]]
        proposed = sum(r["proposed"] for r in rows)
        kept = [q for q in questions if q["type"] == qtype]
        tok = sum(r.get("tokens") or 0 for r in rows)
        ov = [q["sovrapposizione_lessicale"] for q in kept]
        by_type[qtype] = {
            "planned_windows": len(vv),
            "planned_calls": sum(1 for v in vv if not v.is_index),
            "index_windows": sum(1 for v in vv if v.is_index),
            "proposed": proposed,
            "kept": len(kept),
            "keep_rate": round(len(kept) / proposed, 4) if proposed else None,
            "mean_lexical_overlap": round(sum(ov) / len(ov), 4) if ov else None,
            "tokens_per_kept_question": round(tok / len(kept)) if kept and tok else None,
        }
    ov_all = [q["sovrapposizione_lessicale"] for q in questions]
    tok_all = sum(r.get("tokens") or 0 for r in log)
    out: dict = {
        "prompt": prompt,
        "planned_windows": len(entries),
        "planned_calls": sum(1 for v in entries if not v.is_index),
        "index_windows": sum(1 for v in entries if v.is_index),
        "missing_windows": missing,
        "invalid_json": sum(1 for r in log if "invalid_json" in r["reasons"]),
        "proposed": sum(r["proposed"] for r in log),
        "accepted": len(questions),
        "keep_rate": round(len(questions) / max(sum(r["proposed"] for r in log), 1), 4),
        "by_type": by_type,
        "rejection_reasons": dict(reasons.most_common()),
        "mean_lexical_overlap": round(sum(ov_all) / len(ov_all), 4) if ov_all else None,
        "tokens_per_kept_question": round(tok_all / len(questions)) if questions and tok_all else None,
        "types": dict(Counter(q["type"] for q in questions)),
        "languages": dict(Counter(q["lingua"] for q in questions)),
        "docs_with_questions": len({q["doc_id"] for q in questions}),
    }
    if prompt in V2.SLICE_PROMPTS:
        out["by_form"] = stats_by_form(entries, questions, log)
    return out


def stats_by_form(entries: list[Entry], questions: list[dict], log: list[dict]) -> dict:
    by_form: dict[str, dict] = {}
    for form in P5.FORMS:
        vv = [v for v in entries if v.form == form]
        if not vv:
            continue
        rows = [r for r in log if r.get("form") == form]
        proposed = sum(r["proposed"] for r in rows)
        kept = [q for q in questions if q.get("forma") == form]
        reasons: Counter = Counter()
        for r in rows:
            reasons.update(r["reasons"])
        ov = [q["sovrapposizione_lessicale"] for q in kept]
        words = [len(q["question"].split()) for q in kept]
        tok = sum(r.get("tokens") or 0 for r in rows)
        cell: dict = {
            "planned_calls": len(vv),
            "proposed": proposed,
            "kept": len(kept),
            "keep_rate": round(len(kept) / proposed, 4) if proposed else None,
            "mean_question_words": round(sum(words) / len(words), 1) if words else None,
            "mean_lexical_overlap": round(sum(ov) / len(ov), 4) if ov else None,
            "tokens_per_kept_question": round(tok / len(kept)) if kept and tok else None,
            "languages": dict(Counter(q["lingua"] for q in kept)),
            "rejection_reasons": dict(reasons.most_common()),
        }
        if form == "coppia":
            cell["complete_pairs"] = len({q["pair_id"] for q in kept})
        by_form[form] = cell
    return by_form


def write_outputs(
    a: argparse.Namespace, entries: list[Entry], other_ids: set[str], extra: dict | None = None
) -> dict:
    run_path = run_dir(a)
    prompt = prompt_of(a)
    questions, log, missing = rebuild(
        entries,
        run_path / "lavoro",
        run_name(a),
        a.split,
        other_ids,
        prompt,
        getattr(a, "slice", None),
    )
    write_jsonl_atomic(run_path / f"{run_name(a)}.jsonl", questions)
    write_jsonl_atomic(run_path / f"{run_name(a)}.tentativi.jsonl", log)
    st = stats(entries, questions, log, missing, prompt)
    st.update(extra or {})
    return st


def print_dry_run(
    a: argparse.Namespace,
    docs: list[synth.SynthDoc],
    chosen: list[synth.SynthDoc],
    entries: list[Entry],
    types: list[str],
    other_ids: set[str],
) -> None:
    label = {"train": "training", "dev": "dev", "test": "test (sealed)"}[a.split]
    print(f"{label} documents: {len(docs)} (disjoint from {len(other_ids)} other-split IDs: verified)")
    if a.pilot:
        print(f"pilot: {len(chosen)} documents stratified by language and type (seed {a.seed})")
    cap = cap_per_type(a, len(types))
    print(
        f"types: {', '.join(types)}; prompt: {prompt_of(a)}; calls cap per type: "
        f"{cap if cap is not None else 'none'}"
    )
    tot_calls = tot_in = tot_out = 0
    for qtype in types:
        vv = [v for v in entries if v.qtype == qtype]
        calls = [v for v in vv if not v.is_index]
        tin = sum(int(len(v.prompt) / 3.5) for v in calls)
        tout = len(calls) * a.questions_per_window * OUT_TOKENS[qtype]
        mean_len = round(sum(len(v.prompt) for v in calls) / len(calls)) if calls else 0
        kind_lbl = "pairs" if qtype == "multihop2" else "windows"
        print(
            f"  {qtype}: {kind_lbl} {len(vv)}, calls {len(calls)}, "
            f"index skipped {len(vv) - len(calls)}, mean prompt {mean_len} chars, "
            f"in tokens ~{tin}, out tokens ~{tout}"
        )
        tot_calls += len(calls)
        tot_in += tin
        tot_out += tout
    budgets = dry_run_budgets(run_dir(a) / "lavoro", a)
    fits = tot_calls <= budgets.calls and tot_in + tot_out <= budgets.tokens
    print(
        f"total: calls {tot_calls}, in tokens ~{tot_in}, out tokens ~{tot_out}; "
        f"budgets {vars(budgets)}; fits_budget: {fits}"
    )
    if a.max_parallel > RATE_LIMIT_THRESHOLD:
        print(
            f"WARNING: --max-parallel {a.max_parallel} exceeds {RATE_LIMIT_THRESHOLD} (rate limits observed)"
        )
    first = next((v for v in entries if not v.is_index), None)
    if first:
        print(f"example task ID: {first.tid}; prompt {len(first.prompt)} chars")
    print("dry-run: no calls made, no files written")


def prepare_run(a: argparse.Namespace):
    """Load split documents, plan windows/pairs, and return selection metadata."""
    docs, other_ids = load_documents(a.split)
    types = selected_types(a)
    if prompt_of(a) in V2.SLICE_PROMPTS:
        chosen, doc_info = filter_slice(docs, a.slice)
        entries, info = build_entries_p5s(chosen, a)
        return docs, other_ids, chosen, types, entries, {**info, "documents": doc_info}
    chosen = stratify(docs, a.pilot, a.seed) if a.pilot else docs
    return docs, other_ids, chosen, types, build_entries(chosen, types, a), {}


def cmd_run(a: argparse.Namespace, executor: Callable | None = None) -> int:
    docs, other_ids, chosen, types, entries, selection = prepare_run(a)
    run_path = run_dir(a)
    work_dir = run_path / "lavoro"
    if getattr(a, "print_prompts", 0):
        print_prompts(entries, a.print_prompts, selected_forms(a))
        return 0
    if a.dry_run:
        if selection:
            print_dry_run_p5s(a, chosen, entries, selection, selection["documents"], other_ids)
        else:
            print_dry_run(a, docs, chosen, entries, types, other_ids)
        return 0
    old = verify_lock(run_path, a, types)
    write_lock(run_path, a, types, old)
    budgets = run_budgets(work_dir, a)
    tasks = tasks_for(entries)
    print(
        f"run {run_name(a)}: {len(chosen)} docs, {len(entries)} entries ({len(tasks)} calls, "
        f"{len(entries) - len(tasks)} index skipped); types {types}; budgets {vars(budgets)}",
        flush=True,
    )
    if selection:
        print(
            f"windows excluded for gold overlap: {selection['windows']['excluded_gold']} "
            f"(free {selection['windows']['free']})",
            flush=True,
        )
    res: dict = {"stopped": None, "executed": 0, "cached": 0}
    st: dict = {}
    try:
        with quota_with_json(V2.valid_p5s_output if selection else V2.valid_output):
            res = RR.run_tasks(
                tasks,
                work_dir,
                budgets,
                max_parallel=a.max_parallel,
                chunk_size=a.chunk_size,
                executor=executor,
                validator=validate_task,
                check_strata=False,
                tier="generate",
            )
    finally:
        st = write_outputs(
            a,
            entries,
            other_ids,
            extra={
                "stopped": res["stopped"],
                "executed_now": res["executed"],
                "cached_now": res["cached"],
                **({"selection": selection} if selection else {}),
            },
        )
    st["registry"] = RR.Registry(RR._registry_path(work_dir)).totals()
    write_json_atomic(run_path / "summary.json", {"updated": _now(), **st})
    print(json.dumps(st, ensure_ascii=False, indent=2), flush=True)
    if res["stopped"]:
        return 3
    return 4 if st["missing_windows"] else 0


def cmd_rebuild(a: argparse.Namespace) -> int:
    run_path = run_dir(a)
    types = selected_types(a)
    verify_lock(run_path, a, types)
    docs, other_ids, chosen, types, entries, selection = prepare_run(a)
    st = write_outputs(
        a, entries, other_ids, extra={"selection": selection} if selection else None
    )
    write_json_atomic(run_path / "summary.json", {"updated": _now(), **st})
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


def types_for_estimate(
    log: list[dict], registry: list[dict], qtype: str
) -> tuple[list[dict], list[dict]]:
    return [r for r in log if r.get("type", r.get("tipo")) == qtype], [
        r for r in registry if r.get("id") and V2.type_from_id(r["id"]) == qtype
    ]


def cmd_estimate(a: argparse.Namespace) -> int:
    run_path = run_dir(a)
    log_path = run_path / f"{run_name(a)}.tentativi.jsonl"
    if not log_path.is_file():
        alt_log = run_path / f"{run_name(a)}.attempts.jsonl"
        if alt_log.is_file():
            log_path = alt_log
    log = read_jsonl(log_path)
    if not log:
        print("no attempts log found: run 'run' or 'rebuild' first", file=sys.stderr)
        return 1
    reg = RR.Registry(RR._registry_path(run_path / "lavoro")).rows()
    res: dict = {"overall": compute_estimate(log, reg, a.target, None), "by_type": {}}
    for qtype in V2.TYPES:
        lt, rt = types_for_estimate(log, reg, qtype)
        if lt:
            res["by_type"][qtype] = compute_estimate(lt, rt, a.target, None)
    if prompt_of(a) in V2.SLICE_PROMPTS:
        res["by_form"] = {}
        for form in P5.FORMS:
            lt = [r for r in log if r.get("form", r.get("forma")) == form]
            rt = [r for r in reg if r.get("id") and V2.form_from_id(r["id"]) == form]
            if lt:
                res["by_form"][form] = compute_estimate(lt, rt, a.target, None)
    questions = read_jsonl(run_path / f"{run_name(a)}.jsonl")
    res["questions_by_type"] = dict(Counter(q["type"] for q in questions))
    if prompt_of(a) in V2.SLICE_PROMPTS:
        res["questions_by_form"] = dict(Counter(q.get("forma") for q in questions))
    res["questions_by_language"] = dict(Counter(q["lingua"] for q in questions))
    write_json_atomic(run_path / "estimate.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if "error" not in res["overall"] else 1


# ---------------------------------------------------------------------------------------------- CLI


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--run",
        required=True,
        help="run name: folder data/synth-v2/<split>-<prompt>-luna-<run>",
    )
    p.add_argument(
        "--split",
        choices=ALLOWED_SPLITS,
        default=None,
        help="train (default), dev, test (sealed: requires --confirm-sealed-test); dev with --slice",
    )
    p.add_argument("--type", choices=("all", *V2.TYPES), default="all")
    p.add_argument(
        "--prompt",
        choices=V2.ALLOWED_PROMPTS,
        default=None,
        help="p4 (dev/test; default for run), p4t (training), p5s or p5s2 (internal slice: require --slice)",
    )
    p.add_argument(
        "--slice",
        choices=SLICES,
        default=None,
        help="internal slice (docs/13): documents from data/slice-interna/split.json in dev",
    )
    p.add_argument(
        "--forms",
        default=None,
        help=f"(p5s) comma-separated forms (default all): {','.join(P5.FORMS)}",
    )
    p.add_argument(
        "--quotas",
        default=None,
        help="(p5s) relative weights 'form=weight,...' (default: "
        + ",".join(f"{k}={v}" for k, v in P5.DEFAULT_QUOTES.items())
        + ")",
    )
    p.add_argument(
        "--exclude-gold",
        type=Path,
        nargs="+",
        default=None,
        help="(p5s) jsonl with answer_char_spans and doc_id to exclude overlapping windows",
    )
    p.add_argument(
        "--exclude-windows-run",
        nargs="+",
        default=None,
        metavar="RUN",
        help="(p5s2) prior slice run(s) whose used windows should not be reused",
    )
    p.add_argument(
        "--min-per-form",
        type=int,
        default=0,
        help=f"(p5s2) minimum windows per form (pilot 2 uses {MIN_PER_FORM_PILOT})",
    )
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--questions-per-window", type=int, default=3)
    p.add_argument("--window-tokens", type=int, default=WINDOW_TOKENS)
    p.add_argument("--passage-tokens", type=int, default=PASSAGE_TOKENS)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for window/pair/pilot selection",
    )
    p.add_argument(
        "--pilot", type=int, default=0, help="N documents stratified by language and type"
    )
    p.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help=f"total calls across types (with --pilot: {PILOT_WINDOWS})",
    )
    p.add_argument(
        "--windows-per-doc", type=int, default=0, help="0 = all (pilot: allocated evenly)"
    )
    p.add_argument(
        "--pairs-per-doc",
        type=int,
        default=PAIRS_PER_DOC,
        help="multihop pairs per document",
    )
    p.add_argument(
        "--confirm-sealed-test",
        action="store_true",
        help="required with --split test: test remains sealed until gate G3",
    )


def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--max-parallel",
        type=int,
        default=MAX_PARALLEL_DEFAULT,
        help=f"parallel tasks, 1..{MAX_PARALLEL_LIMIT} (warns above {RATE_LIMIT_THRESHOLD})",
    )
    p.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="tasks per chunk (circuit breaker checks end of each chunk)",
    )
    p.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help=f"cumulative call cap (default {DEFAULT_BUDGETS['calls']})",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"cumulative token cap (default {DEFAULT_BUDGETS['tokens']})",
    )
    p.add_argument("--max-calls-per-hour", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--print-prompts",
        type=int,
        default=0,
        metavar="N",
        help="print up to N prompts (one per form/language) and exit without model calls",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="windows and pairs -> Luna -> questions (or --dry-run)")
    add_common_args(r)
    add_run_args(r)
    r.set_defaults(f=cmd_run)
    rb = sub.add_parser("rebuild", help="re-write outputs from cache without model calls")
    add_common_args(rb)
    rb.set_defaults(f=cmd_rebuild)
    es = sub.add_parser("estimate", help="kept questions by type and extrapolation to --target")
    add_common_args(es)
    es.add_argument("--target", type=int, default=50_000)
    es.set_defaults(f=cmd_estimate)
    return ap


def validate_slice_args(a: argparse.Namespace) -> str | None:
    """Validate slice flag consistency before opening any document."""
    has_slice, is_p5s = a.slice is not None, a.prompt in V2.SLICE_PROMPTS
    if has_slice != is_p5s:
        return "--prompt p5s or p5s2 and --slice must be passed together"
    if not has_slice:
        if a.forms or a.quotas or a.exclude_gold:
            return "--forms, --quotas, and --exclude-gold require --prompt p5s|p5s2 and --slice"
        if a.min_per_form or a.exclude_windows_run:
            return "--min-per-form and --exclude-windows-run require --prompt p5s2 --slice"
        return None
    if a.prompt != V2.PROMPT_SLICE2 and (a.min_per_form or a.exclude_windows_run):
        return "--min-per-form and --exclude-windows-run apply only to --prompt p5s2"
    if a.min_per_form < 0:
        return "--min-per-form cannot be negative"
    if a.explicit_split not in (None, "dev"):
        return f"--slice is incompatible with --split {a.explicit_split}: slices only use dev docs"
    if a.confirm_sealed_test:
        return "--confirm-sealed-test cannot be combined with --slice"
    if a.type != "all":
        return "--type does not apply to p5s: select forms with --forms"
    if a.pilot:
        return "--pilot does not apply to --slice: use --max-windows to cap calls"
    return None


def main(argv: list[str] | None = None, executor: Callable | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.explicit_split = a.split
    if a.split is None:
        a.split = "dev" if a.slice is not None else "train"
    if a.cmd == "run" and not 1 <= a.max_parallel <= MAX_PARALLEL_LIMIT:
        print(f"--max-parallel must be in [1, {MAX_PARALLEL_LIMIT}]", file=sys.stderr)
        return 2
    if a.questions_per_window < 1:
        print("--questions-per-window must be >= 1", file=sys.stderr)
        return 2
    msg = validate_slice_args(a) or test_gate(a)
    if msg:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2
    try:
        resolve_prompt(a)
        if a.cmd == "run":
            return a.f(a, executor)
        return a.f(a)
    except (ValueError, AssertionError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    rc = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(rc)
