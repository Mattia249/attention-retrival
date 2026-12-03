#!/usr/bin/env python
"""Validation of p4 questions per document base, using Luna (evaluation prompt ``valida-1``).

Inputs: p4 questions (``--questions``, JSONL; pilot is ``data/synth-v2/dev-p4-luna-pilota1/...jsonl``),
document bases (``--bases``, ``data/synth-v2/basi.json``), and the split. For each question, for each
base containing its document:

1. ``duplicato_in`` (deterministic): the gold quote, normalized (lowercase, collapsed whitespace),
   appears in the text of ANOTHER document in the base (for multihop, each quote). ``[[pagina N]]`` /
   ``[[page N]]`` markers are excluded.
2. Competitors (BM25 + Luna): for each question, the top-3 windows from other documents in the
   question's language and in the alternative language (``question_alt`` on documents of the other
   language); windows above the global score median are kept. Luna judges whether the window gives
   the same answer: ``si`` / ``no`` / ``parziale``.
3. ``qualita`` (Luna, one per question): whether the quote answers the question, naturalness (1-5),
   and ambiguity.
4. ``multihop`` (Luna, one per multihop question): requires A, requires B, coherent, complete answer.

Valid in a base = quality and multihop pass, no duplicate in the base's documents, no competitor in
the base with verdict ``si`` (``parziale`` counts only in regimes listed in ``PARTIAL_COUNTS_REGIMES``).
A missing judgment yields ``null`` (pending), never ``true``.

p5s questions (internal slice, ``docs/13``; ``generate_luna_v2 --prompt p5s``): have ``forma`` and,
for pairs, ``pair_id`` and ``variante``, and do NOT have ``question_alt`` (no translation: the
alternative-language competitor pass is skipped). They are judged one per call (batch judgments
reject them). The ``con_nome`` variant intentionally names the document: the quality judge is told
(prompt note, unchanged for other questions). Competitors and duplicates still apply to ``con_nome``:
a name identifying only the issuer does not distinguish two editions or two documents in the same
family (and hard bases include them on purpose); the competitor judge asks for "the same information
about the same entity", so a passage from another issuer answers ``no`` and no question is dropped
just for naming the document. For ``richiesta`` and ``preambolo``, the quality judge receives a
note about the form. The summary adds ``per_forma`` only when questions with ``forma`` are present.

Limitation: competitors are searched among the top-3 across the entire split, not within each base.
Per-base validity is therefore a lower bound: a competitor outside the top-3 is not seen.

Directory: ``data/synth-v2/<split>-p4-valida-<run>/`` with ``lavoro/`` (``budget.json``, ``cache.jsonl``,
``registro.jsonl``/``registry.jsonl``, ``PAUSA.json``/``PAUSE.json``, ``status.json``, ``compiti.jsonl``,
``piano.json``), ``run.json`` (locked parameters: SHA-256 of questions and bases), ``valide.jsonl``
(one row per question), ``riepilogo.json``.

Subcommands:
  prepare   Build the plan (duplicates, competitors, tasks) and write it; zero model calls.
            ``--dry-run`` prints counts and estimates only, writing no files.
  run       Execute tasks with Luna (cache, budget caps, PAUSE: same as ``generate_luna_v2``) and
            write results. Uses the plan written by ``prepare`` without recomputing BM25.
  rebuild   Rewrite ``valide.jsonl`` and ``riepilogo.json`` from cache with zero model calls.
  summary   Rewrite ``riepilogo.json`` from ``valide.jsonl``.

``--quality-only`` (prepare, run, rebuild, summary; for training, tens of thousands of questions):
quality judgment only (one call per question). Reads neither bases nor document texts; no
duplicates, competitors, or multihop. Every question is included even if its document is not in a
base. ``valide.jsonl``: one row per question with ``qualita`` (``risponde``, ``naturale``, ``ambigua``,
``nota``; ``null`` if missing or unreadable) and ``valida`` = ``risponde == 'si'`` and
``ambigua != 'si'`` (``null`` if missing). ``naturale`` is not part of the rule: downstream
consumers filter on it. ``--questions`` accepts multiple JSONL files (unique qids across all):
``run.json`` records the SHA-256 of each. The plan records the mode: a run cannot be resumed under
the other mode.

``--batch-judgments N`` (only with ``--quality-only``; default 1 = one question per call): N
questions per call, in a prompt with N numbered pairs and a JSON list of N judgments. Questions
already judged in cache (single) are not re-judged. An unreadable group, or one with a missing or
invalid element, falls back to single calls in the same ``run``. Both plan and run record N (a run
without the field is batch 1): a run cannot be resumed with another value.

Exit codes: 0 all done, 3 stopped by policy (caps, STOP, PAUSE, circuit breaker), 4 calls finished
with some judgments missing (re-run), 1 error, 2 bad usage. The test split is sealed: ``--split test``
requires ``--confirm-sealed-test`` before reading any document. No GPU, no commits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cr.data import repair as R  # noqa: E402
from cr.data import repair_run as RR  # noqa: E402
from cr.data import synth  # noqa: E402
from cr.data import synth_v2 as V2  # noqa: E402
from cr.eval import difficulty as D  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# p3 runner: quota_with_json, atomic writes, jsonl reader, default budget (same as generate_luna_v2)
G = _load_module("generate_luna_for_validate", Path(__file__).resolve().parent / "generate_luna.py")

OUT_ROOT = ROOT / "data" / "synth-v2"
BASES_PATH = OUT_ROOT / "basi.json"
DOCUMENTS_CSV = ROOT / "data" / "splits" / "documents.csv"
EXTRACTED_DIR = ROOT / "data" / "extracted"
ALLOWED_SPLITS = ("train", "dev", "test")
SEALED_SPLIT = "test"
REGIMES = ("tipica", "difficile", "grande")
# Competitor 'parziale' counts as 'si' only in these regimes. 'grande' is not specified in the brief:
# treated like 'tipica' (to be confirmed).
PARTIAL_COUNTS_REGIMES = ("difficile",)
TASK_TYPES = ("qualita", "multihop", "concorrente")
VERSION = "valida-1"
SOLO_MODE = "solo-qualita"
MODEL = R.MODEL_LUNA
THINKING = "low"
TIMEOUT_S = 300
COMPETITOR_TOKENS = 512  # competitor search window, matching cr.eval.difficulty
TOP = 3  # windows per question and per pass
MIN_NATURALNESS = 3
MAX_PARALLEL_DEFAULT = 32
MAX_PARALLEL_LIMIT = 50
RATE_LIMIT_THRESHOLD = 16
# max questions per call with --batch-judgments: beyond this, judgment quality degrades
MAX_BATCH_JUDGMENTS = 20
LOCKED_KEYS = (
    "versione",
    "split",
    "domande_sha256",
    "basi_sha256",
    "token_concorrenza",
    "top",
    "modello",
    "thinking",
    "solo_qualita",
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------- input loading


class Document:
    """Text and language of a base document (plain class: avoids ``dataclass`` needing the module
    in ``sys.modules``, since this script is also loaded dynamically in tests)."""

    __slots__ = ("doc_id", "language", "text")

    def __init__(self, doc_id: str, language: str, text: str):
        self.doc_id, self.language, self.text = doc_id, language, text


def load_bases(path: Path, split: str) -> list[dict]:
    """Load bases for ``split``: ``{id, regime, doc_ids}``."""
    data = json.loads(path.read_text("utf-8"))
    by_split = data.get("per_split", {})
    if split not in by_split:
        raise ValueError(f"no bases for split {split!r} in {path}")
    bases = []
    for b in by_split[split]:
        if b.get("regime") not in REGIMES:
            raise ValueError(f"unknown regime in {b.get('id')}: {b.get('regime')!r}")
        bases.append({"id": b["id"], "regime": b["regime"], "doc_ids": sorted(set(b["doc_ids"]))})
    return bases


def _check_form(q: dict) -> None:
    """Validate p5s question fields: known form with matching type; ``pair_id`` and ``variante``
    only (and always) for ``coppia``."""
    form = q["forma"]
    if form not in V2.FORMS:
        raise ValueError(f"unknown form in {q['qid']}: {form!r}")
    if q["type"] != V2.TYPE_BY_FORM[form]:
        raise ValueError(f"{q['qid']}: form {form!r} has type {V2.TYPE_BY_FORM[form]!r}, not {q['type']!r}")
    if form == "coppia":
        if not q.get("pair_id") or q.get("variante") not in V2.VARIANTS:
            raise ValueError(f"{q['qid']}: 'coppia' requires pair_id and variante in {V2.VARIANTS}")
    elif "pair_id" in q or "variante" in q:
        raise ValueError(f"{q['qid']}: pair_id and variante are only valid for form 'coppia'")


def read_questions(paths: list[Path]) -> list[dict]:
    """Load p4 questions (one or more JSONL files, concatenated in order). Validates required
    fields, quote count per type, and unique qids across all files."""
    questions: list[dict] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"questions file not found: {path}")
        questions.extend(G.read_jsonl(path))
    seen: set[str] = set()
    for q in questions:
        p5s = "forma" in q  # p5s: no translation, so no question_alt
        for field in (
            "qid",
            "doc_id",
            "type",
            "lingua",
            "question",
            "answer_texts",
            *(() if p5s else ("question_alt",)),
        ):
            if field not in q:
                raise ValueError(f"question missing field {field!r}: {q.get('qid')}")
        if p5s:
            _check_form(q)
        if q["type"] not in V2.TYPES:
            raise ValueError(f"unknown type in {q['qid']}: {q['type']!r}")
        expected = 2 if q["type"] == "multihop2" else 1
        if len(q["answer_texts"]) != expected:
            raise ValueError(f"{q['qid']}: expected {expected} quote(s) for {q['type']}")
        if q["qid"] in seen:
            raise ValueError(f"duplicate qid: {q['qid']}")
        seen.add(q["qid"])
    return questions


def load_documents(split: str, ids: set[str]) -> dict[str, Document]:
    """Text and language of base documents for ``split`` (``documents.csv`` + ``data/extracted``)."""
    rows: dict[str, dict] = {}
    with DOCUMENTS_CSV.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["doc_id"] in ids:
                rows.setdefault(r["doc_id"], r)
    missing = sorted(ids - set(rows))
    if missing:
        raise ValueError(
            f"base documents missing from documents.csv: {missing[:5]} ({len(missing)})"
        )
    out: dict[str, Document] = {}
    for doc in sorted(ids):
        r = rows[doc]
        if r["split"] != split:
            raise ValueError(f"{doc} is in split {r['split']!r}, not {split!r}")
        if r["lingua"] not in V2.LANGUAGES:
            raise ValueError(f"unsupported language {r['lingua']!r}: {doc}")
        p = EXTRACTED_DIR / doc / "text.txt"
        if not p.is_file():
            raise FileNotFoundError(f"extracted text missing for {doc}: {p}")
        out[doc] = Document(doc, r["lingua"], p.read_text("utf-8"))
    return out


def test_gate(a: argparse.Namespace) -> str | None:
    if a.split == SEALED_SPLIT and not a.confirm_sealed_test:
        return "test split is sealed: --confirm-sealed-test is required (test must not open before gate G3)"
    return None


# ------------------------------------------------------------------------------------ prompts

_SYSTEM = {
    "concorrente": {
        "it": (
            "Ricevi una DOMANDA e un BRANO tratto da un documento. Il brano contiene anche la risposta alla domanda "
            "(la stessa informazione sulla stessa entità, non solo un tema correlato)? Rispondi 'si' se il brano dà la "
            "risposta completa; 'parziale' se ne dà solo una parte o un fatto molto vicino ma non identico; 'no' "
            'altrimenti. Rispondi SOLO con JSON: {"risposta": "si"|"no"|"parziale", "motivo": <breve>}.'
        ),
        "en": (
            "You receive a QUESTION and a PASSAGE from a document. Does this passage also contain the answer to the "
            "question (the same information about the same entity, not merely a related topic)? Answer 'si' if the "
            "passage gives the complete answer; 'parziale' if it gives only part of it or a very close but not identical "
            'fact; \'no\' otherwise. Output ONLY JSON: {"risposta": "si"|"no"|"parziale", "motivo": <breve>}.'
        ),
    },
    "qualita": {
        "it": (
            "Ricevi una DOMANDA di test per un sistema di ricerca documentale e la CITAZIONE (o le citazioni) da cui "
            "dovrebbe venire la risposta. Valuta: 'risponde' = la citazione contiene davvero la risposta alla domanda "
            "('si' o 'no'); 'naturale' = quanto la domanda suona come una domanda che una persona reale farebbe, da 1 "
            "(innaturale) a 5 (naturalissima); 'ambigua' = la domanda ammette altre interpretazioni ragionevoli con "
            'risposte diverse (\'si\' o \'no\'). Rispondi SOLO con JSON: {"risponde": "si"|"no", "naturale": 1-5, '
            '"ambigua": "si"|"no", "nota": <breve>}.'
        ),
        "en": (
            "You receive a test QUESTION for a document search system and the QUOTE (or quotes) the answer should come "
            "from. Assess: 'risponde' = the quote really contains the answer to the question ('si' or 'no'); "
            "'naturale' = how much the question sounds like one a real person would ask, from 1 (unnatural) to 5 (very "
            "natural); 'ambigua' = the question admits other reasonable interpretations with different answers ('si' or "
            '\'no\'). Output ONLY JSON: {"risponde": "si"|"no", "naturale": 1-5, "ambigua": "si"|"no", '
            '"nota": <brief>}.'
        ),
    },
    "multihop": {
        "it": (
            "Ricevi una DOMANDA e due CITAZIONI, A e B, dallo stesso documento. Valuta: 'serve_a' = la domanda NON si può "
            "rispondere senza la citazione A ('si' o 'no'); 'serve_b' = la domanda NON si può rispondere senza la "
            "citazione B ('si' o 'no'); 'coerente' = è UNA sola domanda coerente che una persona reale farebbe, non due "
            "domande unite da 'e' ('si' o 'no'); 'risposta_completa' = le due citazioni insieme contengono tutta la "
            'risposta (\'si\' o \'no\'). Rispondi SOLO con JSON: {"serve_a": "si"|"no", "serve_b": "si"|"no", '
            '"coerente": "si"|"no", "risposta_completa": "si"|"no", "nota": <breve>}.'
        ),
        "en": (
            "You receive a QUESTION and two QUOTES, A and B, from the same document. Assess: 'serve_a' = the question "
            "CANNOT be answered without quote A ('si' or 'no'); 'serve_b' = the question CANNOT be answered without quote "
            "B ('si' or 'no'); 'coerente' = it is ONE coherent question that a real person would ask, not two questions "
            "joined by 'and' ('si' or 'no'); 'risposta_completa' = the two quotes together contain the whole answer "
            '(\'si\' or \'no\'). Output ONLY JSON: {"serve_a": "si"|"no", "serve_b": "si"|"no", "coerente": '
            '"si"|"no", "risposta_completa": "si"|"no", "nota": <brief>}.'
        ),
    },
}


def _prompt(task_kind: str, language: str, user_text: str) -> str:
    system = _SYSTEM[task_kind]["it" if language == "it" else "en"]
    return system + "\n\n" + user_text


def prompt_competitor(question: str, passage: str, language: str) -> str:
    return _prompt(
        "concorrente",
        language,
        f"DOMANDA / QUESTION: {question}\n\nBRANO / PASSAGE:\n{passage}",
    )


# Quality-judge notes for p5s forms that require them (other questions get no note so their
# prompts and cache keys remain unchanged).
_FORM_NOTE = {
    ("con_nome", "it"): (
        "NOTA: la domanda nomina di proposito il documento o l'emittente di origine; non e' un difetto e non la rende "
        "ambigua per questo."
    ),
    ("con_nome", "en"): (
        "NOTE: the question deliberately names the source document or issuer; that is not a flaw and does not make "
        "it ambiguous by itself."
    ),
    ("richiesta", "it"): (
        "NOTA: questa e' una richiesta di ricerca (istruzione rivolta a un assistente), non una domanda: giudica "
        "'naturale' come richiesta, e 'risponde' = la citazione e' il passaggio che la richiesta chiede di trovare."
    ),
    ("richiesta", "en"): (
        "NOTE: this is a search request (an instruction to an assistant), not a question: judge 'naturale' as a "
        "request, and 'risponde' = the quote is the passage the request asks to find."
    ),
    ("preambolo", "it"): (
        "NOTA: il messaggio ha un contesto iniziale con dettagli di sfondo che possono non stare nella citazione: "
        "giudica 'risponde' solo sulla richiesta finale, e 'ambigua' solo se la richiesta finale ammette risposte "
        "diverse."
    ),
    ("preambolo", "en"): (
        "NOTE: the message opens with background context whose details may not be in the quote: judge 'risponde' on "
        "the final request only, and 'ambigua' only if the final request admits different answers."
    ),
}


def _form_note(q: dict) -> str:
    key = q.get("variante") if q.get("variante") == "con_nome" else q.get("forma")
    return _FORM_NOTE.get((key, "it" if q["lingua"] == "it" else "en"), "")


def _quality_block(q: dict) -> str:
    """Question and quote(s) (plus column header if applicable) for the quality judgment."""
    if q["type"] == "multihop2":
        a, b = q["answer_texts"]
        quotes = f"CITAZIONE A / QUOTE A: {a}\nCITAZIONE B / QUOTE B: {b}"
    else:
        quotes = f"CITAZIONE / QUOTE: {q['answer_texts'][0]}"
        if q["type"] == "tabella" and q.get("header_text"):
            quotes += (
                f"\nINTESTAZIONE DI COLONNA / COLUMN HEADER (solo contesto): {q['header_text']}"
            )
    note = _form_note(q)
    return f"DOMANDA / QUESTION: {q['question']}\n{quotes}" + (f"\n{note}" if note else "")


def prompt_quality(q: dict) -> str:
    return _prompt("qualita", q["lingua"], _quality_block(q))


# Batch judgments (--batch-judgments N). Criteria definitions match the single prompt verbatim:
# tests verify they are substrings of _SYSTEM["qualita"].
_QUALITY_DEF = {
    "it": (
        "'risponde' = la citazione contiene davvero la risposta alla domanda ('si' o 'no'); 'naturale' = quanto la "
        "domanda suona come una domanda che una persona reale farebbe, da 1 (innaturale) a 5 (naturalissima); "
        "'ambigua' = la domanda ammette altre interpretazioni ragionevoli con risposte diverse ('si' o 'no')."
    ),
    "en": (
        "'risponde' = the quote really contains the answer to the question ('si' or 'no'); 'naturale' = how much "
        "the question sounds like one a real person would ask, from 1 (unnatural) to 5 (very natural); 'ambigua' = "
        "the question admits other reasonable interpretations with different answers ('si' or 'no')."
    ),
}
_GROUP_INTRO = {
    "it": (
        "Ricevi {n} coppie numerate da 1 a {n}. Ogni coppia contiene una DOMANDA di test per un sistema di ricerca "
        "documentale e la CITAZIONE (o le citazioni) da cui dovrebbe venire la risposta. Giudica OGNI coppia "
        "INDIPENDENTEMENTE dalle altre: non confrontarle tra loro e non usare il giudizio di una coppia per un'altra. "
        "Per ogni coppia valuta: {criteri}"
    ),
    "en": (
        "You receive {n} numbered pairs, from 1 to {n}. Each pair contains a test QUESTION for a document search "
        "system and the QUOTE (or quotes) the answer should come from. Judge EACH pair INDEPENDENTLY of the others: "
        "do not compare them and do not use the judgement of one pair for another. For each pair assess: {criteri}"
    ),
}
_GROUP_OUTPUT = {
    "it": (
        'Rispondi SOLO con una lista JSON di {n} oggetti, uno per coppia, nell\'ordine: [{{"n": 1, "risponde": '
        '"si"|"no", "naturale": 1-5, "ambigua": "si"|"no", "nota": <breve>}}, ...]. Il campo "n" e\' il '
        "numero della coppia (da 1 a {n})."
    ),
    "en": (
        'Output ONLY a JSON list of {n} objects, one per pair, in order: [{{"n": 1, "risponde": "si"|"no", '
        '"naturale": 1-5, "ambigua": "si"|"no", "nota": <brief>}}, ...]. The field "n" is the pair number '
        "(from 1 to {n})."
    ),
}


def prompt_group(questions: list[dict]) -> str:
    """Single prompt for N numbered (question, quote) pairs: expects a JSON list of N judgments."""
    n = len(questions)
    langs = {"it" if q["lingua"] == "it" else "en" for q in questions}
    parts = [
        _GROUP_INTRO[lg].format(n=n, criteri=_QUALITY_DEF[lg])
        for lg in ("it", "en")
        if lg in langs
    ]
    parts.append(_GROUP_OUTPUT["it" if "it" in langs else "en"].format(n=n))
    pairs = [f"COPPIA {i} / PAIR {i}\n{_quality_block(q)}" for i, q in enumerate(questions, 1)]
    return "\n\n".join(parts) + "\n\n" + "\n\n".join(pairs)


def prompt_multihop(q: dict) -> str:
    a, b = q["answer_texts"]
    return _prompt(
        "multihop",
        q["lingua"],
        f"DOMANDA / QUESTION: {q['question']}\nCITAZIONE A / QUOTE A: {a}\nCITAZIONE B / QUOTE B: {b}",
    )


# ----------------------------------------------------------------------------------- parsers

_COMPETITOR_ANSWER = {
    "si": "si",
    "yes": "si",
    "no": "no",
    "parziale": "parziale",
    "partial": "parziale",
    "in parte": "parziale",
    "parzialmente": "parziale",
}
_YES_NO = {"si": "si", "yes": "si", "no": "no"}
MULTIHOP_FIELDS = ("serve_a", "serve_b", "coerente", "risposta_completa")


def _normalize_token(s: str) -> str:
    """Lowercase, strip accents: 'Sì' and 'si' normalize to the same token."""
    s = unicodedata.normalize("NFKD", s.replace("’", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).strip().lower()


def _parse_choice(v: object, allowed: dict[str, str]) -> str | None:
    if not isinstance(v, str):
        return None
    return allowed.get(_normalize_token(v))


def _int_1_5(v: object) -> int | None:
    try:
        n = round(float(v))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 5 else None


def _short_text(v: object) -> str:
    return str(v or "").strip()[:300]


def parse_competitor(output: str) -> dict | None:
    obj = synth.extract_json(output)
    verdict = _parse_choice(obj.get("risposta"), _COMPETITOR_ANSWER) if obj else None
    if verdict is None:
        return None
    return {"giudizio": verdict, "motivo": _short_text(obj.get("motivo"))}


def _quality_from_obj(obj: dict) -> dict | None:
    answers = _parse_choice(obj.get("risponde"), _YES_NO)
    ambiguous = _parse_choice(obj.get("ambigua"), _YES_NO)
    natural = _int_1_5(obj.get("naturale"))
    if answers is None or ambiguous is None or natural is None:
        return None
    return {
        "risponde": answers,
        "naturale": natural,
        "ambigua": ambiguous,
        "nota": _short_text(obj.get("nota")),
    }


def parse_quality(output: str) -> dict | None:
    obj = synth.extract_json(output)
    if obj is None:
        return None
    return _quality_from_obj(obj)


def parse_multihop(output: str) -> dict | None:
    obj = synth.extract_json(output)
    if obj is None:
        return None
    outcomes = {c: _parse_choice(obj.get(c), _YES_NO) for c in MULTIHOP_FIELDS}
    if any(v is None for v in outcomes.values()):
        return None
    return {**outcomes, "nota": _short_text(obj.get("nota"))}


PARSERS = {"concorrente": parse_competitor, "qualita": parse_quality, "multihop": parse_multihop}


def task_type(tid: str) -> str:
    """Task type from the task ID prefix (``qualita-<hash>_V``)."""
    return tid.split("_")[0].split("-")[0]


def validate_task(tid: str, output: str) -> bool:
    """Whether ``output`` parses cleanly for ``tid`` (used by the runner for failure rate)."""
    return PARSERS[task_type(tid)](output) is not None


def _valid_any_response(text: str) -> bool:
    """For the 429 guard: an output that parses as a valid judgment is not a quota message."""
    return any(parser(text) is not None for parser in PARSERS.values())


def _extract_json_list(text: str | None) -> list | None:
    """Return the first JSON list in the response (even inside a code block or after prose), or None."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
    start = t.find("[")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, list) else None


def _parse_index(v: object) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def parse_group(output: str | None, n: int) -> dict[int, dict] | None:
    """Parse judgments for a group of ``n`` pairs: ``{index (1..n): judgment}`` for valid items.
    An item with unreadable fields or a missing index is omitted (never guessed). Returns None if
    the output is not a JSON list, or has an out-of-range or duplicate index (the index is the only
    proof of which pair was judged)."""
    items = _extract_json_list(output)
    if items is None:
        return None
    indices: list[int] = []
    for el in items:
        i = _parse_index(el.get("n")) if isinstance(el, dict) else None
        if i is None or not 1 <= i <= n:
            return None
        indices.append(i)
    if len(set(indices)) != len(indices):
        return None
    parsed: dict[int, dict] = {}
    for el, i in zip(items, indices, strict=True):
        judgment = _quality_from_obj(el)
        if judgment is not None:
            parsed[i] = judgment
    return parsed


def _valid_any_or_group_response(text: str) -> bool:
    """Like ``_valid_any_response``, plus a JSON list containing at least one valid quality judgment."""
    if _valid_any_response(text):
        return True
    items = _extract_json_list(text)
    return bool(items) and any(
        isinstance(el, dict) and _quality_from_obj(el) is not None for el in items
    )


# ---------------------------------------------------------------------------------- deterministic


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def find_duplicates(
    active: list[dict], bases: list[dict], docs: dict[str, Document]
) -> dict[str, list[str]]:
    """Per question: other documents in any base containing the question's document that contain
    a normalized gold quote."""
    texts = {d: _norm(D.indexable_text(doc.text)) for d, doc in docs.items()}
    out: dict[str, list[str]] = {}
    for q in active:
        neighbors = sorted(
            {d for b in bases if q["doc_id"] in b["doc_ids"] for d in b["doc_ids"]} - {q["doc_id"]}
        )
        quotes = [_norm(c) for c in q["answer_texts"]]
        out[q["qid"]] = [d for d in neighbors if any(c and c in texts[d] for c in quotes)]
    return out


# ------------------------------------------------------------------------------- competitors


def find_candidates(
    active: list[dict], docs: dict[str, Document], tokens: int, top: int
) -> tuple[list[dict], dict]:
    """Competitor windows per question: top-``top`` BM25 per pass (question language; alternative
    language with ``question_alt``), from other documents, excluding index/ToC windows. Keeps those
    above the global score median. Returns (candidates sorted by descending score, stats)."""
    char_size = D.chars_from_tokens(tokens)
    indices: dict[str, D.WindowIndex] = {}
    doc_ids_by_lang: dict[str, np.ndarray] = {}
    excluded_by_lang: dict[str, np.ndarray] = {}
    for lg in V2.LANGUAGES:
        by_doc = {
            d.doc_id: (d.text, D.text_windows(d.text, char_size))
            for d in docs.values()
            if d.language == lg
        }
        if not by_doc:
            continue
        ind = D.WindowIndex.build(by_doc, lg)
        indices[lg] = ind
        doc_ids_by_lang[lg] = np.asarray(ind.doc_ids)
        excluded_by_lang[lg] = np.array([synth.is_index_window(t) for t in ind.texts], dtype=bool)

    all_cands: list[dict] = []
    for q in active:
        passes = [
            ("lingua", q["lingua"], q["question"]),
            ("alt", V2.OTHER_LANG[q["lingua"]], q.get("question_alt") or ""),  # p5s: no translation
        ]
        for pass_name, lg, q_text in passes:
            if lg not in indices or not q_text.strip():
                continue
            ind = indices[lg]
            scores = ind.scores(q_text).astype(np.float64)
            scores[(doc_ids_by_lang[lg] == q["doc_id"]) | excluded_by_lang[lg]] = -np.inf
            for i in np.argsort(-scores, kind="stable")[:top]:
                if not np.isfinite(scores[i]) or scores[i] <= 0:
                    break
                all_cands.append(
                    {
                        "qid": q["qid"],
                        "passata": pass_name,
                        "lingua_query": lg,
                        "query": q_text,
                        "doc_id": ind.doc_ids[i],
                        "finestra": [int(ind.bounds[i][0]), int(ind.bounds[i][1])],
                        "punteggio": round(float(scores[i]), 6),
                        "testo": ind.texts[i],
                    }
                )
    threshold = float(np.median([c["punteggio"] for c in all_cands])) if all_cands else 0.0
    kept = sorted((c for c in all_cands if c["punteggio"] > threshold), key=lambda c: -c["punteggio"])
    by_pass = {}
    for pass_name in ("lingua", "alt"):
        pass_scores = [c["punteggio"] for c in all_cands if c["passata"] == pass_name]
        by_pass[pass_name] = {
            "top": len(pass_scores),
            "mediana": round(float(np.median(pass_scores)), 4) if pass_scores else None,
            "sopra_mediana_globale": sum(1 for c in kept if c["passata"] == pass_name),
        }
    stats = {
        "finestra_token": tokens,
        "finestra_caratteri": char_size,
        "top_per_passata": top,
        "finestre_per_lingua": {lg: len(ind) for lg, ind in indices.items()},
        "finestre_d_indice_escluse": {lg: int(m.sum()) for lg, m in excluded_by_lang.items()},
        "candidati_top": len(all_cands),
        "mediana_globale": round(threshold, 4),
        "coppie_tenute": len(kept),
        "per_passata": by_pass,
    }
    return kept, stats


# ----------------------------------------------------------------------------------- plan


def _make_task(kind: str, prompt: str, *parts: str) -> dict:
    """Build an agentflow task (only the keys used by the runner). ID has a single ``_`` and unique prefix."""
    h = hashlib.sha256("|".join((kind, *parts)).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"{kind}-{h}_V",
        "prompt": prompt,
        "model": MODEL,
        "thinking": THINKING,
        "tools": ["none"],
        "timeout": TIMEOUT_S,
        "retries": 0,
    }


def build_plan(
    questions: list[dict],
    bases: list[dict],
    docs: dict[str, Document],
    *,
    split: str,
    tokens: int,
    top: int,
) -> tuple[list[dict], dict]:
    """Return ``(luna_tasks, plan)`` with zero model calls. Questions without a base produce no tasks."""
    dups = find_duplicates(
        [q for q in questions if any(q["doc_id"] in b["doc_ids"] for b in bases)], bases, docs
    )
    active = [q for q in questions if q["qid"] in dups]
    cands, comp_stats = find_candidates(active, docs, tokens, top)

    tasks: list[dict] = []
    plan_questions: dict[str, dict] = {}
    for q in questions:
        bases_q = [b["id"] for b in bases if q["doc_id"] in b["doc_ids"]]
        p = {
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "basi": bases_q,
            "duplicato_in": dups.get(q["qid"], []),
            "qualita": None,
            "multihop": None,
        }
        if bases_q:
            t = _make_task("qualita", prompt_quality(q), q["qid"])
            tasks.append(t)
            p["qualita"] = t["id"]
            if q["type"] == "multihop2":
                t = _make_task("multihop", prompt_multihop(q), q["qid"])
                tasks.append(t)
                p["multihop"] = t["id"]
        plan_questions[q["qid"]] = p

    plan_competitors: dict[str, list[dict]] = {qid: [] for qid in plan_questions}
    for c in cands:  # already sorted by descending score
        a, b = c["finestra"]
        t = _make_task(
            "concorrente",
            prompt_competitor(c["query"], c["testo"], c["lingua_query"]),
            c["qid"],
            c["passata"],
            c["doc_id"],
            str(a),
            str(b),
        )
        tasks.append(t)
        plan_competitors[c["qid"]].append(
            {
                "id": t["id"],
                "doc_id": c["doc_id"],
                "passata": c["passata"],
                "lingua_query": c["lingua_query"],
                "finestra": c["finestra"],
                "punteggio": c["punteggio"],
            }
        )

    by_type = Counter(t["id"].split("-")[0] for t in tasks)
    plan = {
        "versione": VERSION,
        "split": split,
        "basi": bases,
        "domande": plan_questions,
        "concorrenti": plan_competitors,
        "statistiche": {
            "domande": {
                "totale": len(questions),
                "con_base": len(active),
                "senza_base": len(questions) - len(active),
                "per_tipo": dict(Counter(q["type"] for q in questions)),
                "con_duplicato": sum(1 for v in dups.values() if v),
                "coppie_duplicato": sum(len(v) for v in dups.values()),
            },
            "compiti": {
                "qualita": by_type["qualita"],
                "multihop": by_type["multihop"],
                "concorrente": by_type["concorrente"],
                "totale": len(tasks),
            },
            "concorrente": comp_stats,
            "documenti": len(docs),
        },
    }
    return tasks, plan


def build_quality_only_plan(
    questions: list[dict],
    *,
    split: str,
    batch: int = 1,
    cache: RR.Cache | None = None,
    previous_groups: list[list[str]] | None = None,
) -> tuple[list[dict], dict]:
    """Return ``(tasks, plan)`` in quality-only mode: one ``qualita`` task per question, no bases,
    no document texts read, no duplicates, competitors, or multihop. Zero model calls.

    When ``batch`` > 1, ``gruppo`` tasks are added: questions without a single judgment in ``cache``
    are grouped into chunks of ``batch`` by qid (last chunk may be shorter). Single tasks remain in
    ``tasks``: the plan references them, the runner serves them from cache, and unreadable group
    items fall back to them. ``previous_groups`` (groups from an existing plan at the same batch)
    whose questions are all still present are preserved verbatim so re-preparing does not re-judge.
    """
    tasks: list[dict] = []
    plan_questions: dict[str, dict] = {}
    for q in questions:
        t = _make_task("qualita", prompt_quality(q), q["qid"])
        tasks.append(t)
        plan_questions[q["qid"]] = {
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "basi": [],
            "duplicato_in": None,  # not computed in this mode
            "qualita": t["id"],
            "multihop": None,
        }
    plan = {
        "versione": VERSION,
        "modalita": SOLO_MODE,
        "split": split,
        "basi": [],
        "domande": plan_questions,
        "concorrenti": {qid: [] for qid in plan_questions},
        "statistiche": {
            "domande": {
                "totale": len(questions),
                "per_tipo": dict(Counter(q["type"] for q in questions)),
            },
            "compiti": {
                "qualita": len(tasks),
                "multihop": 0,
                "concorrente": 0,
                "totale": len(tasks),
            },
            "concorrente": None,
            "documenti": 0,
        },
    }
    if batch > 1:
        group_tasks, groups, stats = _build_group_tasks(
            questions, plan_questions, batch, cache, previous_groups or []
        )
        tasks.extend(group_tasks)
        plan["batch_giudizi"] = batch
        plan["gruppi"] = groups
        plan["statistiche"]["compiti"] = {
            "qualita": 0,
            "multihop": 0,
            "concorrente": 0,
            "gruppo": len(groups),
            "totale": len(groups),
        }
        plan["statistiche"]["batch"] = stats
    return tasks, plan


def _build_group_tasks(
    questions: list[dict],
    plan_questions: dict[str, dict],
    batch: int,
    cache: RR.Cache | None,
    previous: list[list[str]],
) -> tuple[list[dict], list[dict], dict]:
    """Build ``gruppo`` tasks, plan groups, and stats. Sets ``gruppo`` (None or id/pos/n) in ``plan_questions``."""
    present = {q["qid"]: q for q in questions}
    preserved: list[list[str]] = []
    used: set[str] = set()
    for g in previous:
        if all(qid in present for qid in g) and not used & set(g):
            preserved.append(list(g))
            used |= set(g)
    already_cached = {
        qid
        for qid, q in present.items()
        if qid not in used
        and cache is not None
        and cache.get(RR.cache_key(MODEL, THINKING, prompt_quality(q))) is not None
    }
    pool = sorted(qid for qid in present if qid not in used and qid not in already_cached)
    new_groups = [pool[i : i + batch] for i in range(0, len(pool), batch)]
    ordered = sorted(preserved + new_groups, key=lambda g: g[0])
    for p in plan_questions.values():
        p["gruppo"] = None
    tasks: list[dict] = []
    groups: list[dict] = []
    for g in ordered:
        t = _make_task("gruppo", prompt_group([present[qid] for qid in g]), *g)
        tasks.append(t)
        groups.append({"id": t["id"], "qids": g, "n": len(g)})
        for pos, qid in enumerate(g):
            plan_questions[qid]["gruppo"] = {"id": t["id"], "pos": pos, "n": len(g)}
    stats = {
        "batch_giudizi": batch,
        "gruppi": len(groups),
        "domande_nei_gruppi": sum(len(g) for g in ordered),
        "gruppi_conservati": len(preserved),
        "domande_gia_in_cache": len(already_cached),
        "ultimo_gruppo": len(ordered[-1]) if ordered else 0,
    }
    return tasks, groups, stats


# ------------------------------------------------------------------------------ validity


def evaluate_question(
    qtype: str,
    bases_q: list[dict],
    duplicate_in: list[str],
    question_doc: str,
    competitors: list[dict],
    quality: dict | None,
    multi: dict | None,
) -> dict:
    """Evaluate a question's validity in each base containing its document.

    ``True`` = valid; ``False`` = a check fails; ``None`` = no known failure but a judgment is missing.
    Returns ``valida_in_basi``, ``motivi_domanda`` (question-level, apply to all bases), and ``motivi_base``.
    """
    q_reasons: list[str] = []
    q_pending = False
    if quality is None:
        q_pending = True
    else:
        if quality["risponde"] != "si":
            q_reasons.append("qualita:non_risponde")
        if quality["ambigua"] != "no":
            q_reasons.append("qualita:ambigua")
        if quality["naturale"] < MIN_NATURALNESS:
            q_reasons.append("qualita:naturale_bassa")
    if qtype == "multihop2":
        if multi is None:
            q_pending = True
        else:
            for field, reason in (
                ("serve_a", "multi:non_serve_a"),
                ("serve_b", "multi:non_serve_b"),
                ("coerente", "multi:non_coerente"),
                ("risposta_completa", "multi:risposta_incompleta"),
            ):
                if multi[field] != "si":
                    q_reasons.append(reason)

    valid_map: dict[str, bool | None] = {}
    base_reasons: dict[str, list[str]] = {}
    for b in bases_q:
        others = set(b["doc_ids"]) - {question_doc}
        b_reasons: list[str] = []
        b_pending = q_pending
        if set(duplicate_in) & others:
            b_reasons.append("duplicato_in_base")
        for c in competitors:
            if c["doc_id"] not in others:
                continue
            verdict = c["giudizio"]
            if verdict is None:
                b_pending = True
            elif verdict == "si":
                b_reasons.append("concorrente:si")
            elif verdict == "parziale" and b["regime"] in PARTIAL_COUNTS_REGIMES:
                b_reasons.append("concorrente:parziale")
        if q_reasons or b_reasons:
            valid_map[b["id"]] = False
        else:
            valid_map[b["id"]] = None if b_pending else True
        if b_reasons:
            base_reasons[b["id"]] = b_reasons
    return {"valida_in_basi": valid_map, "motivi_domanda": q_reasons, "motivi_base": base_reasons}


def _read_cached_judgment(
    cache: RR.Cache, prompt_by_id: dict[str, str], tid: str, kind: str, counts: Counter
) -> dict | None:
    """Read and parse the cached judgment for ``tid`` (None if missing or unreadable); updates ``counts``."""
    if tid not in prompt_by_id:
        raise ValueError(
            f"task {tid} in plan but not in compiti.jsonl: plan and tasks do not match"
        )
    out = cache.get(RR.cache_key(MODEL, THINKING, prompt_by_id[tid]))
    if out is None:
        counts[f"{kind}:mancante"] += 1
        return None
    parsed = PARSERS[kind](out)
    counts[f"{kind}:{'letto' if parsed is not None else 'illeggibile'}"] += 1
    return parsed


def _prompts_by_id(tasks: list[dict]) -> dict[str, str]:
    return {t["id"]: t["prompt"] for t in tasks}


def _from_group(cache: RR.Cache, prompt_by_id: dict[str, str], plan: dict, qid: str) -> dict | None:
    """Judgment for ``qid`` from its cached group output: its own element if the group parses cleanly."""
    g = plan["domande"][qid].get("gruppo")
    if g is None:
        return None
    if g["id"] not in prompt_by_id:
        raise ValueError(
            f"group {g['id']} in plan but not in compiti.jsonl: plan and tasks do not match"
        )
    out = cache.get(RR.cache_key(MODEL, THINKING, prompt_by_id[g["id"]]))
    parsed = None if out is None else parse_group(out, g["n"])
    return None if parsed is None else parsed.get(g["pos"] + 1)


def _read_quality_judgment(
    cache: RR.Cache, prompt_by_id: dict[str, str], plan: dict, qid: str, counts: Counter
) -> dict | None:
    """Quality judgment for ``qid``: single cached entry (even if unreadable, as usual) or, for
    grouped questions, the group element. Returns None if missing."""
    p = plan["domande"][qid]
    if p.get("gruppo") is None or (
        cache.get(RR.cache_key(MODEL, THINKING, prompt_by_id[p["qualita"]])) is not None
    ):
        return _read_cached_judgment(cache, prompt_by_id, p["qualita"], "qualita", counts)
    parsed = _from_group(cache, prompt_by_id, plan, qid)
    if parsed is None:
        counts["qualita:mancante"] += 1
        return None
    counts["qualita:letto"] += 1
    counts["qualita:da_gruppo"] += 1
    return parsed


def _fallback_single_tasks(cache: RR.Cache, tasks: list[dict], plan: dict) -> list[dict]:
    """Single tasks for questions lacking a judgment: neither a single cache hit nor a valid group item."""
    prompt_by_id = _prompts_by_id(tasks)
    by_id = {t["id"]: t for t in tasks}
    out: list[dict] = []
    for qid, p in plan["domande"].items():
        if cache.get(RR.cache_key(MODEL, THINKING, prompt_by_id[p["qualita"]])) is not None:
            continue
        if _from_group(cache, prompt_by_id, plan, qid) is not None:
            continue
        out.append(by_id[p["qualita"]])
    return out


def _batch_stats(cache: RR.Cache, tasks: list[dict], plan: dict) -> dict:
    """Group outcomes (ok, invalid, missing) and questions fallen back to single calls. Empty for batch 1."""
    if plan.get("batch_giudizi", 1) <= 1:
        return {}
    prompt_by_id = _prompts_by_id(tasks)
    ok = invalid = missing = fallbacks = judged_single = 0
    for g in plan["gruppi"]:
        out = cache.get(RR.cache_key(MODEL, THINKING, prompt_by_id[g["id"]]))
        parsed = None if out is None else parse_group(out, g["n"])
        if out is None:  # not called or failed: its questions fall back to single, as 'run' does
            missing += 1
        elif parsed is not None and len(parsed) == g["n"]:
            ok += 1
        else:
            invalid += 1
        # fallbacks = questions without a valid element in the group (same criterion as _fallback_single_tasks)
        for qid in g["qids"]:
            if parsed is not None and plan["domande"][qid]["gruppo"]["pos"] + 1 in parsed:
                continue
            fallbacks += 1
            key = RR.cache_key(MODEL, THINKING, prompt_by_id[plan["domande"][qid]["qualita"]])
            if cache.get(key) is not None:
                judged_single += 1
    return {
        "batch": {
            "gruppi": {
                "totali": len(plan["gruppi"]),
                "ok": ok,
                "invalidi": invalid,
                "mancanti": missing,
            },
            "domande_ripiegate_sul_singolo": fallbacks,
            "di_cui_giudicate_dal_singolo": judged_single,
        }
    }


def _form_fields(q: dict) -> dict:
    """``forma``, ``pair_id``, and ``variante`` of a p5s question if present (empty for p4 and p4t)."""
    return {k: q[k] for k in ("forma", "pair_id", "variante") if k in q}


def build_valid_rows(
    questions: list[dict], plan: dict, prompt_by_id: dict[str, str], cache: RR.Cache
) -> tuple[list[dict], dict]:
    """Build one row per question (``valide.jsonl``) from cache and plan. Missing or unparseable
    judgments remain ``None``. Returns ``(rows, read_counts)``."""
    counts: Counter = Counter()

    def read(tid: str, kind: str) -> dict | None:
        return _read_cached_judgment(cache, prompt_by_id, tid, kind, counts)

    rows = []
    for q in questions:
        p = plan["domande"][q["qid"]]
        base_row = {
            "qid": q["qid"],
            "split": plan["split"],
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lingua": q["lingua"],
            "question": q["question"],
            "question_alt": q.get("question_alt"),  # p5s: absent
            "answer_texts": q["answer_texts"],
            "duplicato_in": p["duplicato_in"],
            **_form_fields(q),
        }
        if not p["basi"]:
            rows.append(
                {
                    **base_row,
                    "concorrenti": [],
                    "qualita": None,
                    "multihop": None,
                    "motivi_domanda": [],
                    "valida_in_basi": {},
                    "motivi_base": {},
                }
            )
            continue
        quality = read(p["qualita"], "qualita")
        multi = read(p["multihop"], "multihop") if p["multihop"] else None
        competitors = []
        for c in plan["concorrenti"].get(q["qid"], []):
            parsed = read(c["id"], "concorrente")
            competitors.append(
                {
                    "doc_id": c["doc_id"],
                    "giudizio": parsed["giudizio"] if parsed else None,
                    "motivo": parsed["motivo"] if parsed else None,
                    "passata": c["passata"],
                    "lingua_query": c["lingua_query"],
                    "punteggio": c["punteggio"],
                    "finestra": c["finestra"],
                }
            )
        bases_q = [b for b in plan["basi"] if b["id"] in p["basi"]]
        outcome = evaluate_question(
            q["type"], bases_q, p["duplicato_in"], q["doc_id"], competitors, quality, multi
        )
        rows.append(
            {**base_row, "concorrenti": competitors, "qualita": quality, "multihop": multi, **outcome}
        )
    return rows, dict(counts)


def build_quality_only_rows(
    questions: list[dict], plan: dict, prompt_by_id: dict[str, str], cache: RR.Cache
) -> tuple[list[dict], dict]:
    """One row per question in quality-only mode, in input order. ``qualita`` parsed or ``None``;
    ``valida`` = ``risponde == 'si'`` and ``ambigua != 'si'``, or ``None`` if missing/unreadable.
    Returns ``(rows, read_counts)``."""
    counts: Counter = Counter()
    rows = []
    for q in questions:
        parsed = _read_quality_judgment(cache, prompt_by_id, plan, q["qid"], counts)
        rows.append(
            {
                "qid": q["qid"],
                "split": plan["split"],
                "doc_id": q["doc_id"],
                "type": q["type"],
                "lingua": q["lingua"],
                "question": q["question"],
                "question_alt": q.get("question_alt"),  # p5s: absent
                "answer_texts": q["answer_texts"],
                **_form_fields(q),
                "qualita": parsed,
                "valida": (
                    None
                    if parsed is None
                    else parsed["risponde"] == "si" and parsed["ambigua"] != "si"
                ),
            }
        )
    return rows, dict(counts)


def summarize_quality_only(rows: list[dict], reads: dict | None = None) -> dict:
    """Summarize ``valide.jsonl`` in quality-only mode: validity by type, reasons, naturalness distribution."""
    by_type: dict[str, dict] = {}
    reasons: Counter = Counter()
    naturalness: Counter = Counter()
    parsed_count = 0
    for r in rows:
        cell = by_type.setdefault(
            r["type"], {"totale": 0, "valide": 0, "non_valide": 0, "in_attesa": 0}
        )
        cell["totale"] += 1
        key = (
            "valide"
            if r["valida"] is True
            else "non_valide"
            if r["valida"] is False
            else "in_attesa"
        )
        cell[key] += 1
        q = r["qualita"]
        if q is None:
            continue
        parsed_count += 1
        if q["risponde"] != "si":
            reasons["non_risponde"] += 1
        if q["ambigua"] != "no":
            reasons["ambigua"] += 1
        naturalness[str(q["naturale"])] += 1
    out = {
        "modalita": SOLO_MODE,
        "domande": {"totale": len(rows), "per_tipo": dict(Counter(r["type"] for r in rows))},
        "valide": sum(1 for r in rows if r["valida"] is True),
        "non_valide": sum(1 for r in rows if r["valida"] is False),
        "in_attesa": sum(1 for r in rows if r["valida"] is None),
        "per_tipo": by_type,
        "motivi": dict(reasons.most_common()),
        "naturale": {k: naturalness[k] for k in sorted(naturalness)},
        "giudizi": {"qualita": {"letti": parsed_count, "mancanti": len(rows) - parsed_count}},
    }
    if any("forma" in r for r in rows):
        out["per_forma"] = _summarize_by_form(rows, lambda r: r["valida"])
    if reads is not None:
        out["letture"] = reads
    return out


def _summarize_by_form(rows: list[dict], valid_fn) -> dict:
    """Total, valid, invalid, and pending per form (and per pair variant): pilot pass-rate breakdown."""
    out: dict[str, dict] = {}
    for r in rows:
        if "forma" not in r:
            continue
        keys = [r["forma"]] + ([f"coppia:{r['variante']}"] if r.get("variante") else [])
        v = valid_fn(r)
        for k in keys:
            cell = out.setdefault(k, {"totale": 0, "valide": 0, "non_valide": 0, "in_attesa": 0})
            cell["totale"] += 1
            cell["valide" if v is True else "non_valide" if v is False else "in_attesa"] += 1
    for cell in out.values():
        cell["quota_valide"] = round(cell["valide"] / cell["totale"], 4) if cell["totale"] else None
    return out


def summarize_for_plan(rows: list[dict], plan: dict, reads: dict | None = None) -> dict:
    """Summarize in the mode recorded by ``plan``."""
    if plan.get("modalita") == SOLO_MODE:
        return summarize_quality_only(rows, reads)
    return summarize(rows, plan, reads)


def summarize(rows: list[dict], plan: dict, reads: dict | None = None) -> dict:
    """Validity by type and base regime, most frequent invalidation reasons, and missing judgments."""
    regime_of = {b["id"]: b["regime"] for b in plan["basi"]}
    by_regime = {
        r: {
            "coppie": 0,
            "valide": 0,
            "non_valide": 0,
            "in_attesa": 0,
            "domande_valide_in_regime": 0,
            "per_tipo": {
                t: {"coppie": 0, "valide": 0, "non_valide": 0, "in_attesa": 0} for t in V2.TYPES
            },
        }
        for r in REGIMES
    }
    valid_in: dict[str, set[str]] = {r: set() for r in REGIMES}
    q_reasons: Counter = Counter()
    b_reasons: Counter = Counter()
    valid_in_any = 0
    judgments: dict[str, Counter] = {
        "qualita": Counter(),
        "multihop": Counter(),
        "concorrente": Counter(),
    }
    for row in rows:
        q_reasons.update(row["motivi_domanda"])
        if not row["valida_in_basi"]:  # no base: no judgments required
            continue
        judgments["qualita"]["letti" if row["qualita"] is not None else "mancanti"] += 1
        if row["type"] == "multihop2":
            judgments["multihop"]["letti" if row["multihop"] is not None else "mancanti"] += 1
        for c in row["concorrenti"]:
            judgments["concorrente"]["candidati"] += 1
            if c["giudizio"] is None:
                judgments["concorrente"]["mancanti"] += 1
            else:
                judgments["concorrente"][c["giudizio"]] += 1
        if any(v is True for v in row["valida_in_basi"].values()):
            valid_in_any += 1
        for bid, v in row["valida_in_basi"].items():
            r = regime_of[bid]
            t = row["type"]
            cell = by_regime[r]
            cell["coppie"] += 1
            cell["per_tipo"][t]["coppie"] += 1
            key = "valide" if v is True else "non_valide" if v is False else "in_attesa"
            cell[key] += 1
            cell["per_tipo"][t][key] += 1
            if v is True:
                valid_in[r].add(row["qid"])
        for ms in row["motivi_base"].values():
            b_reasons.update(ms)
    for r in REGIMES:
        by_regime[r]["domande_valide_in_regime"] = len(valid_in[r])
    out = {
        "domande": {
            "totale": len(rows),
            "senza_base": sum(1 for x in rows if not x["valida_in_basi"]),
            "valide_in_almeno_una_base": valid_in_any,
            "per_tipo": dict(Counter(x["type"] for x in rows)),
        },
        "per_regime": by_regime,
        "motivi_domanda": dict(q_reasons.most_common()),
        "motivi_base": dict(b_reasons.most_common()),
        "giudizi": {k: dict(v) for k, v in judgments.items()},
    }
    if any("forma" in r for r in rows):
        out["per_forma"] = _summarize_by_form(
            rows,
            lambda r: (
                None
                if not r["valida_in_basi"]
                else True
                if any(v is True for v in r["valida_in_basi"].values())
                else None
                if any(v is None for v in r["valida_in_basi"].values())
                else False
            ),
        )
    if reads is not None:
        out["letture"] = reads
    return out


# ------------------------------------------------------------------------------ run directory & lock


def run_dir(a: argparse.Namespace) -> Path:
    return Path(a.out_root) / f"{a.split}-p4-valida-{a.run}"


def _batch_size(a: argparse.Namespace) -> int:
    """Judgments per call (``--batch-judgments``); 1 if the subcommand has no such flag."""
    return int(getattr(a, "batch_judgments", 1))


def locked_params(a: argparse.Namespace, questions: list[Path], bases: Path) -> dict:
    solo = bool(a.quality_only)
    out = {
        "versione": VERSION,
        "split": a.split,
        "solo_qualita": solo,
        "domande_sha256": [_sha256(p) for p in questions],  # one per file, in given order
        "domande_file": [str(p) for p in questions],  # provenance only: not compared
        "basi_sha256": None if solo else _sha256(bases),  # bases are not read in quality-only mode
        "token_concorrenza": a.competitor_tokens,
        "top": a.top,
        "modello": MODEL,
        "thinking": THINKING,
    }
    if _batch_size(a) > 1:  # batch 1 is omitted: a run.json without the field is batch 1
        out["batch_giudizi"] = _batch_size(a)
    return out


def _normalize_lock_value(k: str, v: object) -> object:
    """Normalize a ``run.json`` value for comparison. Legacy runs store ``domande_sha256`` as a
    single string and omit ``solo_qualita`` (= full)."""
    if k == "domande_sha256":
        return [v] if isinstance(v, str) else v
    if k == "solo_qualita":
        return bool(v)
    return v


def verify_lock(rdir: Path, new_params: dict) -> dict | None:
    """``run.json``: a run may only be resumed with the exact same questions, bases, and parameters."""
    p = rdir / "run.json"
    if not p.is_file():
        return None
    old_params = json.loads(p.read_text("utf-8"))
    diffs = {
        k: (old_params.get(k), new_params[k])
        for k in LOCKED_KEYS
        if _normalize_lock_value(k, old_params.get(k)) != _normalize_lock_value(k, new_params[k])
    }
    # batch: recorded, cannot change; without the field (batch 1 run) switching to >1 is explicit
    new_batch = new_params.get("batch_giudizi", 1)
    if "batch_giudizi" in old_params and old_params["batch_giudizi"] != new_batch:
        diffs["batch_giudizi"] = (old_params["batch_giudizi"], new_batch)
    if diffs:
        raise ValueError(f"run is locked to different parameters {diffs}: use a new --run")
    return old_params


def write_lock(rdir: Path, new_params: dict, old_params: dict | None) -> None:
    G.write_json_atomic(
        rdir / "run.json",
        {**(old_params or {"creato": _now()}), **new_params, "ultimo_avvio": _now()},
    )


def read_plan(
    rdir: Path, quality_only: bool, batch: int | None = None
) -> tuple[list[dict], dict]:
    p_plan = rdir / "lavoro" / "piano.json"
    p_tasks = rdir / "lavoro" / "compiti.jsonl"
    if not (p_plan.is_file() and p_tasks.is_file()):
        raise ValueError(f"plan not found in {rdir / 'lavoro'}: run 'prepare' first")
    plan = json.loads(p_plan.read_text("utf-8"))
    if (plan.get("modalita") == SOLO_MODE) != quality_only:
        plan_mode = "quality-only" if plan.get("modalita") == SOLO_MODE else "full"
        raise ValueError(
            f"plan for {rdir.name} is {plan_mode}: pass (or omit) --quality-only to match 'prepare'"
        )
    if batch is not None and plan.get("batch_giudizi", 1) != batch:
        raise ValueError(
            f"plan for {rdir.name} uses --batch-judgments {plan.get('batch_giudizi', 1)}, not {batch}: "
            "re-run 'prepare' with the desired value"
        )
    return G.read_jsonl(p_tasks), plan


def _base_budget(work_dir: Path) -> RR.Budget:
    p = work_dir / "budget.json"
    return RR.Budget.from_file(p) if p.is_file() else RR.Budget(sol_calls=0, **G.DEFAULT_BUDGET)


def _apply_budget(b: RR.Budget, a: argparse.Namespace) -> RR.Budget:
    """Explicit CLI flags override ``budget.json`` (or defaults)."""
    for k, v in (
        ("calls", a.max_calls),
        ("tokens", a.max_tokens),
        ("calls_per_hour", a.max_calls_per_hour),
    ):
        if v is not None:
            setattr(b, k, v)
    return b


def run_budget(work_dir: Path, a: argparse.Namespace) -> RR.Budget:
    """Resolve and persist run budget: ``budget.json`` (or p3 runner defaults) overridden by CLI flags."""
    b = _apply_budget(_base_budget(work_dir), a)
    b.sol_calls = 0
    work_dir.mkdir(parents=True, exist_ok=True)
    b.save(work_dir / "budget.json")
    return b


def dry_run_budget(work_dir: Path, a: argparse.Namespace) -> RR.Budget:
    """Like ``run_budget`` without writing to disk: used by ``prepare`` to check budget fit."""
    return _apply_budget(_base_budget(work_dir), a)


# ---------------------------------------------------------------------------------- load & write


def load_context(a: argparse.Namespace) -> tuple[list[dict], list[dict], dict[str, Document]]:
    """Load questions, split bases, and base document texts (only documents in the split)."""
    questions = read_questions(a.questions)
    if _batch_size(a) > 1 and any("forma" in q for q in questions):
        raise ValueError(
            "p5s questions must be judged one per call (single judgments): --batch-judgments > 1 is not allowed"
        )
    if a.quality_only:  # quality-only does not use bases or document texts
        return questions, [], {}
    bases = load_bases(a.bases, a.split)
    ids = {d for b in bases for d in b["doc_ids"]}
    return questions, bases, load_documents(a.split, ids)


def write_results(rdir: Path, questions: list[dict], plan: dict, tasks: list[dict]) -> dict:
    """Write ``valide.jsonl`` and ``riepilogo.json`` from cache with zero model calls."""
    work_dir = rdir / "lavoro"
    cache = RR.Cache(work_dir / "cache.jsonl")
    prompt_by_id = {t["id"]: t["prompt"] for t in tasks}
    if plan.get("modalita") == SOLO_MODE:
        rows, reads = build_quality_only_rows(questions, plan, prompt_by_id, cache)
    else:
        rows, reads = build_valid_rows(questions, plan, prompt_by_id, cache)
    G.write_jsonl_atomic(rdir / "valide.jsonl", rows)
    summary = summarize_for_plan(rows, plan, reads)
    summary.update(_batch_stats(cache, tasks, plan))
    G.write_json_atomic(rdir / "riepilogo.json", {"aggiornato": _now(), **summary})
    return summary


def print_plan(plan: dict, tasks: list[dict], budget: RR.Budget) -> bool:
    """Print plan counts and estimates. Returns whether the run fits within ``budget``."""
    st = plan["statistiche"]
    cc = st["compiti"]
    batch = plan.get("batch_giudizi", 1) > 1
    to_call = tasks
    if batch:  # single tasks remain in the plan for reading: actual calls are the groups
        group_ids = {g["id"] for g in plan["gruppi"]}
        to_call = [t for t in tasks if t["id"] in group_ids]
    # a group outputs N objects: ~50 extra output tokens per pair beyond the first (conservative estimate)
    group_n = {g["id"]: g["n"] for g in plan["gruppi"]} if batch else {}
    est_tokens = sum(
        RR.estimate_tokens(t["prompt"], t["model"]) + 50 * (group_n.get(t["id"], 1) - 1)
        for t in to_call
    )
    solo = plan.get("modalita") == SOLO_MODE
    within = (
        cc["totale"] <= budget.calls
        and est_tokens <= budget.tokens
        and cc["totale"] <= budget.calls_per_hour  # plan fits within a single hourly cap
    )
    if solo:
        print(
            f"split {plan['split']}: quality-only mode (no bases, duplicates, competitors, multihop)"
        )
        print(f"questions: {st['domande']['totale']} (by type {st['domande']['per_tipo']})")
    else:
        dom, conc = st["domande"], st["concorrente"]
        by_regime = {r: sum(1 for b in plan["basi"] if b["regime"] == r) for r in REGIMES}
        print(
            f"split {plan['split']}: {len(plan['basi'])} bases {by_regime}, {st['documenti']} documents"
        )
        print(
            f"questions: {dom['totale']} (by type {dom['per_tipo']}); with base {dom['con_base']}, without base "
            f"{dom['senza_base']}"
        )
        print(
            f"duplicates: {dom['con_duplicato']} questions with >=1 duplicate ({dom['coppie_duplicato']} pairs)"
        )
        print(
            f"competitors: windows {conc['finestra_caratteri']} chars ({conc['finestra_token']} tokens) by lang "
            f"{conc['finestre_per_lingua']}, ToC excluded {conc['finestre_d_indice_escluse']}; top-{conc['top_per_passata']} "
            f"per pass: {conc['candidati_top']} candidates; global median {conc['mediana_globale']}; above median: "
            f"{conc['coppie_tenute']} pairs"
        )
        for pass_name, v in conc["per_passata"].items():
            print(
                f"  pass {pass_name}: top {v['top']}, median {v['mediana']}, above global median {v['sopra_mediana_globale']}"
            )
    if batch:
        b = st["batch"]
        print(
            f"judgments per call {b['batch_giudizi']}: {b['gruppi']} groups ({b['domande_nei_gruppi']} questions, "
            f"last of {b['ultimo_gruppo']}; {b['gruppi_conservati']} groups preserved from previous plan); "
            f"{b['domande_gia_in_cache']} questions already cached, excluded"
        )
        print(
            f"tasks: groups {cc['gruppo']}, total {cc['totale']} calls; estimated input+output tokens "
            f"~{est_tokens} (single-call fallbacks not estimated)"
        )
    else:
        print(
            f"tasks: qualita {cc['qualita']}, multihop {cc['multihop']}, concorrente {cc['concorrente']}, total "
            f"{cc['totale']} calls; estimated input+output tokens ~{est_tokens}"
        )
    needed = []
    if cc["totale"] > budget.calls:
        needed.append(f"--max-calls >= {cc['totale']}")
    if est_tokens > budget.tokens:
        needed.append(f"--max-tokens >= {est_tokens}")
    if cc["totale"] > budget.calls_per_hour:
        needed.append(f"--max-calls-per-hour >= {cc['totale']}")
    print(
        f"budget: calls {budget.calls}, tokens {budget.tokens}, calls/hour {budget.calls_per_hour}; "
        f"within_budget: {within}" + ("" if within else f" (need {' and '.join(needed)})")
    )
    if not solo and cc["totale"] and st["concorrente"]["coppie_tenute"] == 0:
        print("WARNING: no competitor pairs above median: check retrieval")
    return within


# ---------------------------------------------------------------------------------- commands


def _previous_groups(rdir: Path, batch: int) -> list[list[str]]:
    """Groups from an existing plan if it uses the same batch size (preserved: see build_quality_only_plan)."""
    p = rdir / "lavoro" / "piano.json"
    if batch <= 1 or not p.is_file():
        return []
    plan = json.loads(p.read_text("utf-8"))
    if plan.get("batch_giudizi", 1) != batch:
        return []
    return [list(g["qids"]) for g in plan.get("gruppi", [])]


def cmd_prepare(a: argparse.Namespace, executor=None) -> int:
    questions, bases, docs = load_context(a)
    rdir = run_dir(a)
    if a.quality_only:
        batch = _batch_size(a)
        tasks, plan = build_quality_only_plan(
            questions,
            split=a.split,
            batch=batch,
            cache=RR.Cache(rdir / "lavoro" / "cache.jsonl") if batch > 1 else None,
            previous_groups=_previous_groups(rdir, batch),
        )
    else:
        tasks, plan = build_plan(
            questions, bases, docs, split=a.split, tokens=a.competitor_tokens, top=a.top
        )
    budget = dry_run_budget(rdir / "lavoro", a)
    print_plan(plan, tasks, budget)
    if a.dry_run:
        print("dry-run: zero model calls, no files written")
        return 0
    new_params = locked_params(a, a.questions, a.bases)
    old_params = verify_lock(rdir, new_params)
    if _batch_size(a) > 1 and old_params is not None and "batch_giudizi" not in old_params:
        print(
            f"WARNING: run.json has no batch_giudizi (batch 1): explicitly switching to {_batch_size(a)} "
            "judgments per call; single-call cache entries remain valid",
            flush=True,
        )
    write_lock(rdir, new_params, old_params)
    G.write_jsonl_atomic(rdir / "lavoro" / "compiti.jsonl", tasks)
    G.write_json_atomic(rdir / "lavoro" / "piano.json", plan)
    print(f"plan written to {rdir / 'lavoro'}: {len(tasks)} tasks, zero model calls")
    return 0


def warn_unreadable(summary: dict) -> None:
    """Unparseable Luna outputs remain in cache (like any completed output): resuming does not redo
    them. Warn with counts and explain how to retry them."""
    unreadable = {
        k: v for k, v in summary.get("letture", {}).items() if k.endswith(":illeggibile") and v
    }
    if unreadable:
        print(
            f"WARNING: unparseable judgments {unreadable}: they are cached and resuming will not redo them. "
            "To retry, remove the corresponding lines from lavoro/cache.jsonl and re-run 'run'.",
            flush=True,
        )


def _group_validator(plan: dict):
    """For the circuit-breaker failure rate: a group is valid if all N pairs parse cleanly; single
    tasks use ``validate_task``."""
    n_by_id = {g["id"]: g["n"] for g in plan["gruppi"]}

    def validate(tid: str, output: str) -> bool:
        if tid in n_by_id:
            parsed = parse_group(output, n_by_id[tid])
            return parsed is not None and len(parsed) == n_by_id[tid]
        return validate_task(tid, output)

    return validate


def _execute_plan(
    tasks: list[dict],
    plan: dict,
    work_dir: Path,
    budget: RR.Budget,
    a: argparse.Namespace,
    executor,
) -> dict:
    """Execute plan tasks. Batch 1: standard run. Batch > 1: groups first, then in the same run
    any questions without a valid judgment (unreadable group or missing/invalid item) as single tasks."""
    kw = {
        "max_parallel": a.max_parallel,
        "chunk_size": a.chunk_size,
        "executor": executor,
        "check_strata": False,
        "tier": "valida",
    }
    if plan.get("batch_giudizi", 1) == 1:
        return RR.run_tasks(tasks, work_dir, budget, validator=validate_task, **kw)
    group_ids = {g["id"] for g in plan["gruppi"]}
    first = RR.run_tasks(
        [t for t in tasks if t["id"] in group_ids],
        work_dir,
        budget,
        validator=_group_validator(plan),
        **kw,
    )
    if first["stopped"]:
        return first
    fallback = _fallback_single_tasks(RR.Cache(work_dir / "cache.jsonl"), tasks, plan)
    if not fallback:
        return first
    second = RR.run_tasks(fallback, work_dir, budget, validator=_group_validator(plan), **kw)
    return {
        "stopped": second["stopped"],
        "executed": first["executed"] + second["executed"],
        "cached": first["cached"] + second["cached"],
    }


def cmd_run(a: argparse.Namespace, executor=None) -> int:
    rdir = run_dir(a)
    questions = read_questions(a.questions)
    verify_lock(rdir, locked_params(a, a.questions, a.bases))
    tasks, plan = read_plan(rdir, a.quality_only, _batch_size(a))
    work_dir = rdir / "lavoro"
    budget = run_budget(work_dir, a)
    print(
        f"run {rdir.name}: {len(tasks)} tasks (qualita/multihop/concorrente "
        f"{plan['statistiche']['compiti']}); budget {vars(budget)}",
        flush=True,
    )
    res: dict = {"stopped": None, "executed": 0, "cached": 0}
    summary: dict = {}
    guard = _valid_any_or_group_response if plan.get("batch_giudizi", 1) > 1 else _valid_any_response
    try:
        with G.quota_with_json(guard):
            res = _execute_plan(tasks, plan, work_dir, budget, a, executor)
    finally:
        summary = write_results(rdir, questions, plan, tasks)
    warn_unreadable(summary)
    summary["registro"] = RR.Registry(work_dir / "registro.jsonl").totals()
    summary["eseguiti_ora"] = res["executed"]
    summary["da_cache_ora"] = res["cached"]
    summary["fermato"] = res["stopped"]
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if res["stopped"]:
        return 3
    missing = sum(v for k, v in summary.get("letture", {}).items() if k.endswith(":mancante"))
    return 4 if missing else 0


def cmd_rebuild(a: argparse.Namespace, executor=None) -> int:
    rdir = run_dir(a)
    questions = read_questions(a.questions)
    verify_lock(rdir, locked_params(a, a.questions, a.bases))
    tasks, plan = read_plan(rdir, a.quality_only, _batch_size(a))
    summary = write_results(rdir, questions, plan, tasks)
    warn_unreadable(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_summary(a: argparse.Namespace, executor=None) -> int:
    rdir = run_dir(a)
    p = rdir / "valide.jsonl"
    if not p.is_file():
        raise ValueError(f"{p} not found: run 'rebuild' or 'run' first")
    tasks, plan = read_plan(rdir, a.quality_only)  # batch: use the plan's value
    summary = summarize_for_plan(G.read_jsonl(p), plan)
    summary.update(_batch_stats(RR.Cache(rdir / "lavoro" / "cache.jsonl"), tasks, plan))
    G.write_json_atomic(rdir / "riepilogo.json", {"aggiornato": _now(), **summary})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------------------- CLI


def add_common_args(p: argparse.ArgumentParser, questions_required: bool) -> None:
    p.add_argument("--run", required=True, help="run directory data/synth-v2/<split>-p4-valida-<run>")
    p.add_argument("--split", choices=ALLOWED_SPLITS, default="dev")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--bases", type=Path, default=BASES_PATH)
    p.add_argument(
        "--questions",
        type=Path,
        nargs="+",
        required=questions_required,
        default=None,
        help="p4 questions JSONL, one or more (concatenated, unique qids; e.g. "
        "data/synth-v2/dev-p4-luna-pilota1/dev-p4-luna-pilota1.jsonl)",
    )
    p.add_argument(
        "--competitor-tokens",
        type=int,
        default=COMPETITOR_TOKENS,
        help="competitor window size in tokens (3 chars/token), matching cr.eval.difficulty",
    )
    p.add_argument("--top", type=int, default=TOP, help="windows per question and per pass")
    p.add_argument(
        "--confirm-sealed-test",
        action="store_true",
        help="required with --split test: the test split must not be opened before gate G3",
    )


def add_quality_only_args(p: argparse.ArgumentParser, batch: bool = True) -> None:
    p.add_argument(
        "--quality-only",
        action="store_true",
        help="quality judgment only (1 call per question): no bases, duplicates, competitors, or multihop",
    )
    if batch:
        p.add_argument(
            "--batch-judgments",
            type=int,
            default=1,
            help="(with --quality-only) questions per call: 1 = one per call (default); N>1 = groups of N "
            "with single-call fallback; recorded in the run and cannot change on resume",
        )


def add_execution_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-parallel", type=int, default=MAX_PARALLEL_DEFAULT)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="tasks per chunk (the circuit breaker checks at the end of each chunk)",
    )
    p.add_argument(
        "--max-calls", type=int, default=None, help="cumulative call cap (default from p3 runner)"
    )
    p.add_argument(
        "--max-tokens", type=int, default=None, help="cumulative token cap (default from p3 runner)"
    )
    p.add_argument("--max-calls-per-hour", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare", help="plan and tasks, zero model calls (--dry-run: estimates only)")
    add_common_args(pr, True)
    add_quality_only_args(pr)
    add_execution_args(pr)
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(f=cmd_prepare)
    es = sub.add_parser("run", help="run tasks with Luna (cache, budget caps, PAUSE)")
    add_common_args(es, True)
    add_quality_only_args(es)
    add_execution_args(es)
    es.set_defaults(f=cmd_run)
    ri = sub.add_parser("rebuild", help="rewrite valide.jsonl and summary from cache, zero calls")
    add_common_args(ri, True)
    add_quality_only_args(ri)
    ri.set_defaults(f=cmd_rebuild)
    rp = sub.add_parser("summary", help="rewrite riepilogo.json from valide.jsonl")
    add_common_args(rp, False)
    add_quality_only_args(rp, batch=False)
    rp.set_defaults(f=cmd_summary)
    return ap


def main(argv: list[str] | None = None, executor=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if hasattr(a, "max_parallel"):
        if not 1 <= a.max_parallel <= MAX_PARALLEL_LIMIT:
            print(f"--max-parallel must be between 1 and {MAX_PARALLEL_LIMIT}", file=sys.stderr)
            return 2
        if a.cmd == "run" and a.max_parallel > RATE_LIMIT_THRESHOLD:
            print(
                f"WARNING: --max-parallel {a.max_parallel} exceeds {RATE_LIMIT_THRESHOLD} (rate limits observed)"
            )
    if a.top < 1 or a.competitor_tokens < 1:
        print("--top and --competitor-tokens must be >= 1", file=sys.stderr)
        return 2
    if hasattr(a, "batch_judgments"):
        if not 1 <= a.batch_judgments <= MAX_BATCH_JUDGMENTS:
            print(f"--batch-judgments must be between 1 and {MAX_BATCH_JUDGMENTS}", file=sys.stderr)
            return 2
        if a.batch_judgments > 1 and not a.quality_only:
            print("--batch-judgments > 1 requires --quality-only", file=sys.stderr)
            return 2
    msg = test_gate(a)
    if msg:  # before reading any document, even with --dry-run
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2
    try:
        return a.f(a, executor)
    except (ValueError, AssertionError, FileNotFoundError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"({time.time() - t0:.0f} s)", file=sys.stderr)
    sys.exit(code)
