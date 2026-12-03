#!/usr/bin/env python
"""Prepare an external benchmark source (LegalBench-RAG, QASPER, FinanceBench): plain text, CPU only.

Reads ``data/externo/legalbench-rag/`` READ-ONLY: the benchmark and corpus are untrusted data,
nothing is executed from there. Writes ``<out>/`` (default ``data/esterno-preparato/<source>``):

* ``estratti/<doc_id>/text.txt``: text of EVERY document in the source, including distractors
  without questions. Read with universal newlines (``\\r\\n`` -> ``\\n``) and written as UTF-8
  bytes with no further translation: ``cr.train.data.read_text`` returns the exact same string
  (verified per document via ``n_round_trip_ok`` in the summary).
* ``estratti/<doc_id>/blocks.parquet``: int64 ``char_start``/``char_end`` columns. Blocks are
  paragraphs separated by one or more blank lines; paragraphs > 1500 chars are split at line
  breaks; texts with no blank lines are grouped at line breaks up to ~400 chars. Every block is
  trimmed to non-whitespace bounds, replacing PDF layout blocks.
* ``domande.jsonl``: one row per kept question (preserving ``fast_eval`` / ``eval_external``
  schema: ``qid``, ``doc_id``, ``type``, ``lingua``, ``question``, ``answer_char_spans``,
  ``answer_text``, ``header_text``, ``split``).
* ``riepilogo_preparazione.json``: counts, rejection reasons, span checks, contamination check.

``doc_id`` = first 16 hex chars of SHA-1 of the BENCHMARK NAME (e.g. ``privacy_qa/Fiverr.txt``),
not the on-disk filename. Files are resolved first by benchmark name, then via ``mappa_nomi.json``
(key ``corpus/<benchmark name>``, value: on-disk relative path).

Verification: for every snippet in the same file as the first snippet, ``text[start:end]``
(universal newlines) must match ``answer`` after ``" ".join(s.split())``. If the FIRST snippet
fails, the question is dropped; if it only matches raw text (with ``\\r\\n``), the rejection
reason is ``raw_text_offsets`` (offsets are never silently remapped). Secondary unverified snippets
remain in ``answer_char_spans`` as in the benchmark and are counted and listed.

Sampling (``--max-questions N``, ``--seed``): performed AFTER verification so the sample only
contains usable questions. ``qid = "lbr-<source>-<0-based index>"``; original order preserved.

Two non-LegalBench sources sharing the same output layout:

* ``qasper`` (AllenAI, CC BY 4.0): dev split of ``qasper-train-dev-v0.3.tgz`` read in memory.
  Document text = title, abstract, then all section paragraphs (without section headings) joined
  by blank lines. Gold spans = text evidence paragraphs (``FLOAT SELECTED`` entries dropped). One
  annotation per question: the first non-``unanswerable`` annotation with text evidence.
* ``financebench`` (Patronus AI, CC BY-NC 4.0): 150 questions on 84 SEC PDFs. Text is extracted
  using ``cr.ingest.extract.extract_pdf`` with ``PyMuPdfLayout`` in an isolated subprocess per PDF,
  retrying native MuPDF crashes just like ``scripts/extract_corpus.py``. Gold spans = whitespace-
  normalized substring match (NFKC, casefolded), preferring the declared page first.

Downloaded external archives live under ``data/externo/qasper/`` and ``data/externo/financebench/``
with ``SHA256SUMS`` verified on every run. Never ``extractall``, never run code from those repos.

Usage (CPU; ``-I`` because it reads untrusted data)::

    .venv/Scripts/python.exe -I -X utf8 scripts/prepare_external.py --source privacy_qa
    .venv/Scripts/python.exe -I -X utf8 scripts/prepare_external.py --source cuad --max-questions 300
    .venv/Scripts/python.exe -I -X utf8 scripts/prepare_external.py --source qasper --max-questions 20
    .venv/Scripts/python.exe -I -X utf8 scripts/prepare_external.py --source financebench --workers 8
"""

from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXTERNAL_LBR = ROOT / "data" / "externo" / "legalbench-rag"
LEGALBENCH_SOURCES = ("cuad", "maud", "contractnli", "privacy_qa")
NEW_SOURCES = ("qasper", "financebench")
SOURCES = LEGALBENCH_SOURCES + NEW_SOURCES
MAX_PARAGRAPH_CHARS = 1500  # chars: paragraphs above this split at line breaks
LINE_GROUP_CHARS = 400  # chars: target chunk size when text has no blank lines

FIRST_SNIPPET_REASONS = {
    "invalid_span": "invalid_span",
    "empty_answer": "empty_answer",
    "unverified": "first_snippet_unverified",
    "raw_text_offsets": "raw_text_offsets",
}


# ---------------------------------------------------------------------------
# Pure text and path helpers (read-only)
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    """Whitespace-collapsed normalization for span comparison."""
    return " ".join(s.split())


def _norm_answer(x) -> str:
    return _norm(x) if isinstance(x, str) else ""


def doc_id_from_name(name: str) -> str:
    """First 16 hex chars of SHA-1 of the benchmark name (e.g. ``cuad/xxx.txt``)."""
    return hashlib.sha1(name.encode("utf-8")).hexdigest()[:16]


def _valid_span(span) -> tuple[int, int] | None:
    """``(start, end)`` if ``span`` is a two-int list with ``0 <= start < end``, else ``None``."""
    if not isinstance(span, list) or len(span) != 2:
        return None
    a, b = span
    if type(a) is not int or type(b) is not int:  # exclude bool and float
        return None
    if not 0 <= a < b:
        return None
    return a, b


def _is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except (OSError, ValueError):  # invalid Windows filenames or NUL bytes
        return False


def _resolved(p: Path) -> Path | None:
    try:
        return p.resolve()
    except (OSError, ValueError):
        return None


def _within(p: Path, root: Path) -> bool:
    """``True`` when resolved ``p`` stays under ``root`` (guards untrusted paths)."""
    rp, rr = _resolved(p), _resolved(root)
    if rp is None or rr is None:
        return False
    try:
        rp.relative_to(rr)
        return True
    except ValueError:
        return False


def _read_universal(p: Path) -> str:
    """Read with universal newlines (``\\r\\n`` and ``\\r`` -> ``\\n``) matching benchmark offsets."""
    with p.open(encoding="utf-8", errors="replace", newline=None) as f:
        return f.read()


def _read_raw(p: Path) -> str:
    """Read raw text preserving ``\\r\\n`` solely to diagnose shifted offsets."""
    with p.open(encoding="utf-8", errors="replace", newline="") as f:
        return f.read()


def load_name_map(root: Path) -> dict[str, str]:
    p = root / "mappa_nomi.json"
    if not _is_file(p):
        return {}
    m = json.loads(p.read_text("utf-8"))
    return {k: v for k, v in m.items() if isinstance(k, str) and isinstance(v, str)}


def load_benchmark(root: Path, source: str) -> list:
    p = root / "benchmarks" / f"{source}.json"
    data = json.loads(p.read_text("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tests"), list):
        raise ValueError(f"{p}: unexpected format (expected {{'tests': [...]}})")
    return data["tests"]


def document_universe(root: Path, source: str, name_map: dict[str, str]) -> dict[str, Path]:
    """``{benchmark_name: disk_path}`` for every ``.txt`` file in ``source``."""
    folder = root / "corpus" / source
    rev: dict[str, str] = {}
    for key, val in name_map.items():
        if key.startswith(f"corpus/{source}/"):
            rev.setdefault(val, key[len("corpus/") :])
    out: dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if not (_is_file(p) and p.suffix == ".txt"):
            continue
        rel = p.relative_to(root).as_posix()
        name = rev.get(rel, f"{source}/{p.name}")
        if name in out:
            raise RuntimeError(f"two disk files map to the same benchmark name: {name}")
        out[name] = p
    return out


# ---------------------------------------------------------------------------
# Blocks: paragraphs, splitting, and non-whitespace trimming
# ---------------------------------------------------------------------------


def _split_line(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """Split an oversized line, preferring whitespace in the second half of the limit."""
    out: list[tuple[int, int]] = []
    while e - s > MAX_PARAGRAPH_CHARS:
        cut = text.rfind(" ", s + MAX_PARAGRAPH_CHARS // 2, s + MAX_PARAGRAPH_CHARS)
        if cut <= s:
            cut = s + MAX_PARAGRAPH_CHARS
        out.append((s, cut))
        s = cut
    out.append((s, e))
    return out


def _split_group(
    text: str, lines: list[tuple[int, int, bool]], group: list[int]
) -> list[tuple[int, int]]:
    """Split a line group ``(start, end, is_blank)`` above ``MAX_PARAGRAPH_CHARS`` at line breaks."""
    s0, e0 = lines[group[0]][0], lines[group[-1]][1]
    if e0 - s0 <= MAX_PARAGRAPH_CHARS:
        return [(s0, e0)]
    out: list[tuple[int, int]] = []
    start = None
    prev_end = None
    for k in group:
        ls, le, _ = lines[k]
        if le - ls > MAX_PARAGRAPH_CHARS:
            if start is not None:
                out.append((start, prev_end))
                start = None
            out.extend(_split_line(text, ls, le))
            continue
        if start is None:
            start, prev_end = ls, le
            continue
        if le - start > MAX_PARAGRAPH_CHARS:
            out.append((start, prev_end))
            start = ls
        prev_end = le
    if start is not None:
        out.append((start, prev_end))
    return out


def _trim_span(text: str, s: int, e: int) -> tuple[int, int] | None:
    """Non-whitespace bounds of ``text[s:e]``, or ``None`` if empty."""
    seg = text[s:e]
    a = s + (len(seg) - len(seg.lstrip()))
    b = e - (len(seg) - len(seg.rstrip()))
    return (a, b) if b > a else None


def split_blocks(text: str) -> list[tuple[int, int]]:
    """``[(char_start, char_end)]`` blocks of ``text`` (already using universal newlines).

    Splits ONLY on ``\\n`` (not ``splitlines``, which also splits on form feed and U+2028).
    """
    segments = text.split("\n")
    if text.endswith("\n"):  # trailing empty element is just the final newline, not a line
        segments = segments[:-1]
    lines: list[tuple[int, int, bool]] = []
    pos = 0
    for s in segments:
        lines.append((pos, pos + len(s), not s.strip()))
        pos += len(s) + 1
    groups: list[list[int]] = []
    if any(blank for _, _, blank in lines):
        cur: list[int] = []
        for k, (_, _, blank) in enumerate(lines):
            if blank:
                if cur:
                    groups.append(cur)
                    cur = []
            else:
                cur.append(k)
        if cur:
            groups.append(cur)
    else:
        cur = []
        for k in range(len(lines)):
            if cur and lines[k][1] - lines[cur[0]][0] > LINE_GROUP_CHARS:
                groups.append(cur)
                cur = []
            cur.append(k)
        if cur:
            groups.append(cur)
    out: list[tuple[int, int]] = []
    for g in groups:
        for s, e in _split_group(text, lines, g):
            trimmed = _trim_span(text, s, e)
            if trimmed is not None:
                out.append(trimmed)
    return out


def verify_blocks(text: str, blocks: list[tuple[int, int]]) -> None:
    """Assert blocks are ordered, non-overlapping, in-bounds, and non-empty."""
    prev = 0
    for a, b in blocks:
        if not (prev <= a < b <= len(text)) or not text[a:b].strip():
            raise RuntimeError(f"invalid block [{a},{b}) after {prev} (text length {len(text)})")
        prev = b


def write_blocks(p: Path, blocks: list[tuple[int, int]]) -> None:
    """Write ``blocks.parquet`` with explicit int64 schema (handles zero-block docs)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("char_start", pa.int64()), ("char_end", pa.int64())])
    tab = pa.Table.from_arrays(
        [
            pa.array([a for a, _ in blocks], type=pa.int64()),
            pa.array([b for _, b in blocks], type=pa.int64()),
        ],
        schema=schema,
    )
    pq.write_table(tab, str(p))


# ---------------------------------------------------------------------------
# Questions: file resolution, span verification, rejections
# ---------------------------------------------------------------------------


class Preparer:
    """Preparation state for one LegalBench-RAG source: resolved files, texts, counts."""

    def __init__(self, root: Path, source: str, name_map: dict[str, str], universe: dict[str, Path]):
        self.root = root
        self.source = source
        self.name_map = name_map
        self.universe = universe
        self.folder = root / "corpus" / source
        self.by_path = {p.resolve(): name for name, p in universe.items()}
        self.texts = {name: _read_universal(p) for name, p in universe.items()}
        self._raw_cache: dict[str, str] = {}
        self._resolved_cache: dict[str, tuple[str, str | None]] = {}
        self.dropped: collections.Counter = collections.Counter()
        self.snippet_counts: collections.Counter = collections.Counter()
        self.other_file = 0
        self.secondary_failed: list[str] = []

    def resolve(self, file_path) -> tuple[str, str | None]:
        """``(status, name)`` where status is ``ok``, ``missing_file``, or ``file_outside_source``."""
        if not isinstance(file_path, str) or not file_path:
            return "missing_file", None
        if file_path in self._resolved_cache:
            return self._resolved_cache[file_path]
        outcome: tuple[str, str | None] = ("missing_file", None)
        candidates = [self.root / "corpus" / file_path]
        mapped = self.name_map.get(f"corpus/{file_path}")
        if mapped:
            candidates.append(self.root / mapped)
        for c in candidates:
            if not _is_file(c):
                continue
            if not _within(c, self.folder):
                outcome = ("file_outside_source", None)
            else:
                rc = _resolved(c)
                name = self.by_path.get(rc) if rc is not None else None
                outcome = ("ok", name) if name is not None else ("missing_file", None)
            break
        self._resolved_cache[file_path] = outcome
        return outcome

    def _raw(self, name: str) -> str:
        if name not in self._raw_cache:
            self._raw_cache[name] = _read_raw(self.universe[name])
        return self._raw_cache[name]

    def span_status(self, name: str, span, answer: str) -> str:
        """``ok``, ``raw_text_offsets``, ``unverified``, ``empty_answer``, or ``invalid_span``."""
        ab = _valid_span(span)
        if ab is None:
            return "invalid_span"
        if not answer:
            return "empty_answer"
        a, b = ab
        text = self.texts[name]
        if b <= len(text) and _norm(text[a:b]) == answer:
            return "ok"
        raw = self._raw(name)
        if b <= len(raw) and _norm(raw[a:b]) == answer:
            return "raw_text_offsets"
        return "unverified"

    def _drop(self, reason: str) -> None:
        self.dropped[reason] += 1
        return None

    def process(self, i: int, q) -> dict | None:
        """Return normalized record for benchmark item ``i``, or ``None`` if dropped."""
        if not isinstance(q, dict):
            return self._drop("invalid_query")
        q_text = q.get("query")
        snippets = q.get("snippets")
        if not isinstance(snippets, list) or not snippets:
            return self._drop("no_snippets")
        if not isinstance(q_text, str) or not q_text.strip():
            return self._drop("invalid_query")
        first = snippets[0]
        if not isinstance(first, dict):
            return self._drop("invalid_snippet")
        res, name = self.resolve(first.get("file_path"))
        if res != "ok":
            return self._drop(res)
        first_status = self.span_status(name, first.get("span"), _norm_answer(first.get("answer")))
        self.snippet_counts[first_status] += 1
        spans: list[list[int]] = []
        if first_status in ("ok", "raw_text_offsets", "unverified"):
            spans.append(list(_valid_span(first.get("span"))))
        n_same = 1
        n_ko = 0
        for s in snippets[1:]:
            if not isinstance(s, dict):
                self.snippet_counts["invalid_snippet"] += 1
                continue
            if s.get("file_path") != first.get("file_path"):
                res_s, name_s = self.resolve(s.get("file_path"))
                if res_s != "ok" or name_s != name:
                    self.other_file += 1
                    continue
            n_same += 1
            st_s = self.span_status(name, s.get("span"), _norm_answer(s.get("answer")))
            self.snippet_counts[st_s] += 1
            if st_s != "invalid_span":
                spans.append(list(_valid_span(s.get("span"))))
            if st_s != "ok":
                n_ko += 1
        if first_status != "ok":
            return self._drop(FIRST_SNIPPET_REASONS.get(first_status, first_status))
        qid = f"lbr-{self.source}-{i}"
        if n_ko:
            self.secondary_failed.append(qid)
        # Preserve on-disk domande.jsonl record schema for external eval scripts
        return {
            "qid": qid,
            "doc_id": doc_id_from_name(name),
            "type": f"lbr_{self.source}",
            "lingua": "en",
            "question": q_text,
            "answer_char_spans": spans,
            "answer_text": first.get("answer"),
            "header_text": "",
            "n_snippet_totali": len(snippets),
            "n_snippet_stesso_file": n_same,
            "n_snippet_non_verificati": n_ko,
            "file_path": name,
            "split": "esterno",
        }


# ---------------------------------------------------------------------------
# QASPER and FinanceBench: distinct origins, identical output contract
# ---------------------------------------------------------------------------

EXTERNAL_QASPER = ROOT / "data" / "externo" / "qasper"
EXTERNAL_FINANCEBENCH = ROOT / "data" / "externo" / "financebench"
QASPER_TGZ = "qasper-train-dev-v0.3.tgz"  # dev split only; test split is never read
QASPER_MEMBER = "qasper-dev-v0.3.json"
QASPER_ORIGIN = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
FB_QUESTIONS = "financebench_open_source.jsonl"
FB_COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
MAX_OCCURRENCES = 200
MIN_PDF_TIMEOUT_S = 3600  # matches scripts/extract_corpus.doc_timeout minimum
# Match both new [[page N]] and legacy on-disk [[pagina N]] markers
PAGE_MARKER_RE = re.compile(r"\[\[(?:page|pagina) (\d+)\]\]\n")
LICENSES = {
    "qasper": {
        "license": "CC BY 4.0",
        "origin": QASPER_ORIGIN,
        "verified_sources": [
            "https://huggingface.co/datasets/allenai/qasper (YAML: license: cc-by-4.0; copy in data/externo/qasper/README-huggingface-dataset-card.md)",
            "https://allenai.org/data/qasper (302 redirect to https://huggingface.co/datasets/allenai/qasper)",
        ],
        "verified_on": "2026-11-27",
    },
    "financebench": {
        "license": (
            "CC BY-NC 4.0 declared only on Hugging Face dataset card; GitHub repo has no LICENSE "
            "file and GitHub API reports license=null (confirm with rights holder)"
        ),
        "origin": f"https://github.com/patronus-ai/financebench (commit {FB_COMMIT})",
        "verified_sources": [
            "https://huggingface.co/datasets/PatronusAI/financebench (YAML: license: cc-by-nc-4.0)",
            "https://github.com/patronus-ai/financebench (no LICENSE file; API: license null)",
        ],
        "verified_on": "2026-11-27",
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(folder: Path) -> int:
    """Verify ``SHA256SUMS`` (``<sha256>  <relpath>`` lines); return verified file count."""
    n = 0
    for line in (folder / "SHA256SUMS").read_text("utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            raise RuntimeError(f"disallowed path in SHA256SUMS: {rel}")
        p = folder / rel
        if not p.is_file():
            raise RuntimeError(f"{rel}: listed in SHA256SUMS but missing")
        if sha256_file(p) != expected:
            raise RuntimeError(f"{rel}: SHA256 mismatch against SHA256SUMS")
        n += 1
    if n == 0:
        raise RuntimeError(f"{folder}/SHA256SUMS is empty")
    return n


def norm_contam(s: str) -> str:
    """Alphanumeric-only NFKC casefolded string for contamination checks."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def prefix_hash(text: str, n: int = 2000) -> str | None:
    """SHA-256 of the first ``n`` alphanumeric chars (excluding page markers), or ``None`` if short."""
    s = norm_contam(PAGE_MARKER_RE.sub(" ", text[:12000]))
    if len(s) < n:
        return None
    return hashlib.sha256(s[:n].encode("utf-8")).hexdigest()


def search_map(text: str, spaces: str = "remove") -> tuple[str, list[int]]:
    """Normalized search key of ``text`` paired with original char offsets for each key char.

    ``spaces="remove"`` strips all whitespace; ``spaces="one"`` collapses whitespace runs to a
    single space. Both apply NFKC + casefold per character.
    """
    strip_ws = spaces in ("remove", "rimuovi")
    out: list[str] = []
    idx: list[int] = []
    cache: dict[str, str] = {}
    last_space = False
    for i, c in enumerate(text):
        if c.isspace():
            if strip_ws or last_space:
                continue
            out.append(" ")
            idx.append(i)
            last_space = True
            continue
        last_space = False
        n = cache.get(c)
        if n is None:
            n = unicodedata.normalize("NFKC", c).casefold()
            cache[c] = n
        for x in n:
            if x.isspace():
                if strip_ws or (out and out[-1] == " "):
                    continue
                x = " "
            out.append(x)
            idx.append(i)
    return "".join(out), idx


def locate_in_text(
    smap: tuple[str, list[int]],
    evidence: str,
    spaces: str,
    starts: list[int],
    nums: list[int],
    expected_page: int | None = None,
) -> dict | None:
    """Locate ``evidence`` in normalized ``smap``, preferring ``expected_page`` when provided.

    ``starts``/``nums`` hold page marker start offsets and page numbers (empty if unmarked).
    Returns ``{span, page, n_occurrences, key_length}`` or ``None``.
    """
    key, idx = smap
    ke = search_map(evidence.strip(), spaces)[0]
    if not ke:
        return None
    occ: list[int] = []
    pos = key.find(ke)
    while pos >= 0 and len(occ) < MAX_OCCURRENCES:
        occ.append(pos)
        pos = key.find(ke, pos + 1)
    if not occ:
        return None

    def page_of(p: int) -> int | None:
        k = bisect.bisect_right(starts, idx[p]) - 1
        return nums[k] if k >= 0 else None

    choice = occ[0]
    if expected_page is not None:
        for p in occ:
            if page_of(p) == expected_page:
                choice = p
                break
    a = idx[choice]
    b = idx[choice + len(ke) - 1] + 1
    return {
        "span": [a, b],
        "page": page_of(choice),
        "n_occurrences": len(occ),
        "key_length": len(ke),
    }


def _clean_part(s) -> str:
    if not isinstance(s, str):
        return ""
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def build_qasper_text(paper: dict) -> tuple[str, list[tuple[str, int, int]]]:
    """Title, abstract, and all section paragraphs (without headings) joined by blank lines.

    Returns ``(text, [(paragraph, start, end), ...])``.
    """
    parts = [_clean_part(paper.get("title")), _clean_part(paper.get("abstract"))]
    for section in paper.get("full_text") or []:
        for par in section.get("paragraphs") or []:
            parts.append(_clean_part(par))
    text = ""
    positions: list[tuple[str, int, int]] = []
    for p in (p for p in parts if p):
        if text:
            text += "\n\n"
        a = len(text)
        text += p
        positions.append((p, a, len(text)))
    return text, positions


def text_evidence(evidence) -> list[str]:
    """Deduplicated text evidence paragraphs, dropping empty items and ``FLOAT SELECTED``."""
    out: list[str] = []
    seen: set[str] = set()
    for e in evidence or []:
        if not isinstance(e, str):
            continue
        t = e.strip()
        if not t or t.startswith("FLOAT SELECTED") or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def choose_qasper_annotation(answers: list) -> tuple[dict | None, str | None]:
    """First non-``unanswerable`` annotation with text evidence, or ``(None, reason)``."""
    if not answers:
        return None, "no_annotations"
    all_unanswerable = True
    has_raw_evidence = False
    float_only = True
    for an in answers:
        a = an.get("answer") or {}
        unans = bool(a.get("unanswerable"))
        if not unans:
            all_unanswerable = False
        raw = [e for e in (a.get("evidence") or []) if isinstance(e, str) and e.strip()]
        if raw:
            has_raw_evidence = True
            if any(not e.strip().startswith("FLOAT SELECTED") for e in raw):
                float_only = False
        if not unans and text_evidence(a.get("evidence")):
            return an, None
    if all_unanswerable:
        return None, "unanswerable"
    if has_raw_evidence and float_only:
        return None, "figures_tables_only"
    return None, "no_text_evidence"


def qasper_answer(a: dict) -> tuple[str, str]:
    """``(answer_text, kind)`` where kind is ``free_form``, ``extractive``, ``yes_no``, or ``empty``."""
    free = a.get("free_form_answer")
    if isinstance(free, str) and free.strip():
        return free.strip(), "free_form"
    spans = [s.strip() for s in (a.get("extractive_spans") or []) if isinstance(s, str) and s.strip()]
    if spans:
        return " ; ".join(spans), "extractive"
    if a.get("yes_no") is True:
        return "yes", "yes_no"
    if a.get("yes_no") is False:
        return "no", "yes_no"
    return "", "empty"


def load_qasper_dev(folder: Path) -> dict:
    """Read dev split directly from the tarball in memory without touching disk."""
    with tarfile.open(folder / QASPER_TGZ, "r:gz") as tar:
        info = tar.getmember(QASPER_MEMBER)
        if not info.isreg():
            raise RuntimeError(f"{QASPER_MEMBER} is not a regular file in tarball")
        data = json.loads(tar.extractfile(info).read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{QASPER_MEMBER}: unexpected format (expected dict keyed by paper_id)")
    return data


def prepare_qasper(
    folder: Path,
    out: Path,
    *,
    max_questions: int = 0,
    seed: int = 0,
    data_root: Path | None = None,
    synth_budget_s: float | None = None,
) -> dict:
    """Prepare QASPER (dev) into ``out`` and return the preparation summary."""
    t0 = time.perf_counter()
    verify_sha256sums(folder)
    data = load_qasper_dev(folder)
    docs: list[dict] = []
    dropped: collections.Counter = collections.Counter()
    ev_counts = collections.Counter()
    secondary_qids: list[str] = []
    accepted: list[dict] = []
    n_questions = 0
    for pid, paper in data.items():
        text, positions = build_qasper_text(paper)
        name = f"qasper/{pid}"
        doc_id = doc_id_from_name(name)
        title = _clean_part(paper.get("title")) or name
        docs.append(
            {
                "doc_id": doc_id,
                "name": name,
                "title": title,
                "text": text,
                "blocks": split_blocks(text),
            }
        )
        smap = search_map(text)
        exact: dict[str, tuple[int, int]] = {}
        norm: dict[str, tuple[int, int]] = {}
        for p, a, b in positions:
            exact.setdefault(p, (a, b))
            norm.setdefault(search_map(p)[0], (a, b))
        for q in paper.get("qas") or []:
            n_questions += 1
            q_text = q.get("question")
            if not isinstance(q_text, str) or not q_text.strip():
                dropped["invalid_question"] += 1
                continue
            ann, reason = choose_qasper_annotation(q.get("answers") or [])
            if ann is None:
                dropped[reason] += 1
                continue
            a = ann["answer"]
            evs = text_evidence(a.get("evidence"))
            spans: list[list[int]] = []
            n_ko = 0
            for k, ev in enumerate(evs):
                ev_key = search_map(ev)[0]
                if ev in exact:
                    span, mode = list(exact[ev]), "paragraph"
                elif ev_key and ev_key in norm:
                    span, mode = list(norm[ev_key]), "paragraph_normalized"
                else:
                    r = locate_in_text(smap, ev, "remove", [], [])
                    span, mode = (r["span"] if r else None), "substring"
                ev_counts["checked"] += 1
                if span is None:
                    ev_counts["not_found"] += 1
                    if k == 0:
                        break  # first evidence must match, just like LegalBench
                    n_ko += 1
                    continue
                ev_counts[f"found_{mode}"] += 1
                spans.append(span)
            if not spans:
                dropped["evidence_not_found"] += 1
                continue
            if n_ko:
                secondary_qids.append(f"qasper-{q.get('question_id')}")
            answer, kind = qasper_answer(a)
            accepted.append(
                {
                    "qid": f"qasper-{q.get('question_id')}",
                    "doc_id": doc_id,
                    "type": "qasper",
                    "lingua": "en",
                    "question": q_text.strip(),
                    "answer_char_spans": spans,
                    "answer_text": answer,
                    "answer_tipo": kind,
                    "header_text": "",
                    "n_snippet_totali": len(evs),
                    "n_snippet_stesso_file": len(spans) + n_ko,
                    "n_snippet_non_verificati": n_ko,
                    "file_path": name,
                    "split": "esterno",
                }
            )
    return _summarize_and_write(
        "qasper",
        out,
        docs,
        accepted,
        dropped,
        ev_counts,
        secondary_qids,
        n_questions=n_questions,
        max_questions=max_questions,
        seed=seed,
        t0=t0,
        data_root=data_root,
        extra={"split": "dev (validation) of qasper-train-dev-v0.3"},
        synth_budget_s=synth_budget_s,
    )


def fb_pdf_path(folder: Path, name: str) -> Path:
    return folder / "pdfs" / f"{name}.pdf"


def extract_pdf_child(pdf: Path, doc_id: str, title: str, out: Path) -> int:
    """Hidden child mode: extract ONE PDF using ``cr.ingest.extract`` into ``out/<doc_id>/``.

    Spawned with ``-I`` by ``extract_pdf_isolated`` so native MuPDF crashes stay contained.
    Text is written as raw UTF-8 bytes (no newline translation); blocks follow ``blocks.parquet``.
    """
    from cr.ingest.extract import (
        BLOCK_COLUMNS,
        PyMuPdfLayout,
        blocks_as_dicts,
        extract_pdf,
        validate_extraction,
    )

    _add_scripts_to_path()
    from extract_corpus import write_parquet

    skipped = sorted(
        int(x) for x in os.environ.get("CR_SKIP_TABLE_PAGES", "").split(",") if x.strip()
    )
    layout = PyMuPdfLayout(
        pages_without_tables=skipped, sentinel=os.environ.get("CR_SENTINEL") or None
    )
    doc = extract_pdf(pdf, layout, lang="en", title=title)
    if doc.doc_id != doc_id:
        raise SystemExit(f"expected doc_id {doc_id}, extracted {doc.doc_id}: PDF mismatch")
    check = validate_extraction(doc)
    folder = out / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "text.txt").write_bytes(doc.text.encode("utf-8"))
    write_parquet(blocks_as_dicts(doc), BLOCK_COLUMNS, folder / "blocks.parquet")
    row = {
        "outcome": "ok" if check["valid"] else "REVIEW",
        "pages": doc.n_pages,
        "blocks": check["blocks"],
        "text_blocks": check["text_blocks"],
        "issues": len(check["issues"]),
        "chars": len(doc.text),
        "contains_CR": "\r" in doc.text,
        "pages_without_tables": skipped,
    }
    print("@@" + json.dumps(row, ensure_ascii=False), flush=True)
    return 0


def _add_scripts_to_path() -> None:
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))


def extract_pdf_isolated(pdf: Path, doc_id: str, title: str, out: Path) -> dict:
    """Run one ``-I`` subprocess per PDF with per-page crash retries like ``extract_corpus``."""
    _add_scripts_to_path()
    import pymupdf
    from extract_corpus import MAX_RETRIES, NATIVE_CRASHES, crashing_page, doc_timeout

    with pymupdf.open(pdf) as d:
        pages = d.page_count
    budget = doc_timeout({"pages": pages}) if pages else MIN_PDF_TIMEOUT_S
    skipped: list[int] = []
    outcome: dict = {"outcome": "CRASH (no attempts)"}
    with tempfile.TemporaryDirectory(prefix="prep-sentinel-") as tmp:
        sentinel = Path(tmp) / "page.txt"
        for _ in range(MAX_RETRIES):
            env = {
                **os.environ,
                "CR_SENTINEL": str(sentinel),
                "CR_SKIP_TABLE_PAGES": ",".join(map(str, skipped)),
            }
            sentinel.unlink(missing_ok=True)
            cmd = [
                sys.executable,
                "-I",
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--extract-pdf",
                str(pdf),
                "--doc-id",
                doc_id,
                "--title",
                title,
                "--out",
                str(out),
            ]
            try:
                r = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=budget,
                    check=False,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return {"outcome": f"timeout ({budget} s)", "skipped_table_pages_tried": skipped}
            for line in reversed(r.stdout.splitlines()):
                if line.startswith("@@"):
                    return json.loads(line[2:])
            outcome = {
                "outcome": f"CRASH (exit {r.returncode})",
                "stderr_tail": r.stderr[-400:],
                "skipped_table_pages_tried": skipped,
            }
            page = crashing_page(sentinel)
            if r.returncode not in NATIVE_CRASHES or page is None or page in skipped:
                break
            skipped.append(page)
    return outcome


def row_from_cache(cache: Path, sha: str, doc_id: str) -> dict | None:
    """Return cached extraction metadata from ``cache/<doc_id>/`` if valid, else ``None``."""
    c = cache / doc_id
    rf = c / "riga.json"
    if not rf.is_file():
        return None
    try:
        r = json.loads(rf.read_text("utf-8"))
    except ValueError:
        return None
    if (
        r.get("sha256") == sha
        and r.get("outcome", r.get("esito")) == "ok"
        and (c / "text.txt").is_file()
        and (c / "blocks.parquet").is_file()
    ):
        return r
    return None


def extract_with_cache(pdf: Path, sha: str, doc_id: str, title: str, cache: Path) -> dict:
    """Extract PDF into ``cache/<doc_id>/`` or reuse valid cached output for matching SHA-256."""
    cached = row_from_cache(cache, sha, doc_id)
    if cached is not None:
        return cached
    c = cache / doc_id
    rf = c / "riga.json"
    if c.exists():
        shutil.rmtree(c)
    cache.mkdir(parents=True, exist_ok=True)
    r = extract_pdf_isolated(pdf, doc_id, title, cache)
    if r.get("contains_CR", r.get("contiene_CR")) and r.get("outcome", r.get("esito")) == "ok":
        r["outcome"] = "text_with_CR_non_roundtrip"
    r = {**r, "doc_id": doc_id, "sha256": sha, "pdf_name": pdf.name}
    c.mkdir(parents=True, exist_ok=True)
    rf.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    return r


def verify_blocks_parquet(text: str, p: Path) -> int:
    """Verify text blocks (``char_start >= 0``) in ``blocks.parquet`` are ordered and valid."""
    import pyarrow.parquet as pq

    tab = pq.read_table(str(p), columns=["char_start", "char_end"]).to_pydict()
    pairs = sorted(
        (int(a), int(b))
        for a, b in zip(tab["char_start"], tab["char_end"], strict=True)
        if int(a) >= 0
    )
    prev = 0
    for a, b in pairs:
        if not (prev <= a < b <= len(text)) or not text[a:b].strip():
            raise RuntimeError(f"invalid block [{a},{b}) after {prev} in {p}")
        prev = b
    return len(pairs)


def prepare_financebench(
    folder: Path,
    out: Path,
    *,
    max_questions: int = 0,
    seed: int = 0,
    data_root: Path | None = None,
    workers: int = 8,
    spaces: str = "remove",
    page_base: int = 0,
    synth_budget_s: float | None = None,
    cache_only: bool = False,
) -> dict:
    """Prepare FinanceBench (150 questions, 84 PDFs) into ``out`` and return summary.

    ``page_base``: 0-based page offset matching ``evidence_page_num`` (0 matches project markers).
    """
    t0 = time.perf_counter()
    verify_sha256sums(folder)
    q_rows = [
        json.loads(r) for r in (folder / FB_QUESTIONS).read_text("utf-8").splitlines() if r.strip()
    ]
    names = sorted({r["doc_name"] for r in q_rows})
    sha_by_name: dict[str, str] = {}
    doc_by_name: dict[str, str] = {}
    pdf_by_id: dict[str, tuple[Path, str, str]] = {}
    missing_pdfs: list[str] = []
    for name in names:
        pdf = fb_pdf_path(folder, name)
        if not pdf.is_file():
            missing_pdfs.append(name)
            continue
        sha = sha256_file(pdf)
        doc_id = sha[:16]  # matches cr.ingest.extract.doc_id_for_path
        sha_by_name[name] = sha
        doc_by_name[name] = doc_id
        pdf_by_id.setdefault(doc_id, (pdf, sha, name))
    cache = out / "cache_pdf"
    outcomes: dict[str, dict] = {}
    to_extract: dict[str, tuple[Path, str, str]] = {}
    for doc_id, (pdf, sha, title) in pdf_by_id.items():
        cached = row_from_cache(cache, sha, doc_id)
        if cached is not None:
            outcomes[doc_id] = cached
        elif cache_only:
            outcomes[doc_id] = {"outcome": "not_in_cache"}
        else:
            to_extract[doc_id] = (pdf, sha, title)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {
            ex.submit(extract_with_cache, pdf, sha, doc_id, title, cache): doc_id
            for doc_id, (pdf, sha, title) in to_extract.items()
        }
        for f in concurrent.futures.as_completed(futures):
            outcomes[futures[f]] = f.result()

    doc_info: dict[str, dict] = {}
    unextracted: list[dict] = []
    for doc_id, (pdf, sha, title) in sorted(pdf_by_id.items()):
        r = outcomes[doc_id]
        status_val = r.get("outcome", r.get("esito"))
        if status_val != "ok":
            unextracted.append({"doc_id": doc_id, "name": title, "reason": status_val})
            continue
        c = cache / doc_id
        text = (c / "text.txt").read_bytes().decode("utf-8")
        starts, nums = [], []
        for m in PAGE_MARKER_RE.finditer(text):
            starts.append(m.start())
            nums.append(int(m.group(1)))
        doc_info[doc_id] = {
            "text": text,
            "smap": search_map(text, spaces),
            "starts": starts,
            "nums": nums,
            "blocks_parquet": c / "blocks.parquet",
            "title": title,
        }

    ev_counts = collections.Counter()
    dropped: collections.Counter = collections.Counter()
    secondary_qids: list[str] = []
    page_delta: collections.Counter = collections.Counter()
    accepted: list[dict] = []
    for r in q_rows:
        name = r["doc_name"]
        doc_id = doc_by_name.get(name)
        if doc_id is None or doc_id not in doc_info:
            dropped["doc_not_extracted"] += 1
            continue
        d = doc_info[doc_id]
        evs = [
            e
            for e in (r.get("evidence") or [])
            if isinstance(e, dict) and str(e.get("evidence_text") or "").strip()
        ]
        if not evs:
            dropped["no_evidence"] += 1
            continue
        spans: list[list[int]] = []
        n_ko = 0
        for k, e in enumerate(evs):
            ev_counts["checked"] += 1
            declared_page = e.get("evidence_page_num")
            expected_page = declared_page + page_base if isinstance(declared_page, int) else None
            loc = locate_in_text(
                d["smap"], e["evidence_text"], spaces, d["starts"], d["nums"], expected_page
            )
            if loc is None:
                ev_counts["not_found"] += 1
                if k == 0:
                    break
                n_ko += 1
                continue
            ev_counts["found"] += 1
            if loc["page"] is None or expected_page is None:
                ev_counts["no_page"] += 1
            else:
                page_delta[loc["page"] - declared_page] += 1
                if loc["page"] != expected_page:
                    ev_counts["outside_declared_page"] += 1
            spans.append(loc["span"])
        if not spans:
            dropped["primary_evidence_not_found"] += 1
            continue
        if n_ko:
            secondary_qids.append(f"financebench-{r['financebench_id']}")
        accepted.append(
            {
                "qid": f"financebench-{r['financebench_id']}",
                "doc_id": doc_id,
                "type": f"fb_{r.get('question_type')}",
                "lingua": "en",
                "question": r["question"].strip(),
                "answer_char_spans": spans,
                "answer_text": str(r.get("answer") or ""),
                "header_text": "",
                "n_snippet_totali": len(evs),
                "n_snippet_stesso_file": len(spans) + n_ko,
                "n_snippet_non_verificati": n_ko,
                "file_path": name,
                "split": "esterno",
            }
        )

    docs_out = [
        {
            "doc_id": doc_id,
            "name": d["title"],
            "title": d["title"],
            "text": d["text"],
            "blocks": d["blocks_parquet"],
        }
        for doc_id, d in sorted(doc_info.items())
    ]
    return _summarize_and_write(
        "financebench",
        out,
        docs_out,
        accepted,
        dropped,
        ev_counts,
        secondary_qids,
        n_questions=len(q_rows),
        max_questions=max_questions,
        seed=seed,
        t0=t0,
        data_root=data_root,
        synth_budget_s=synth_budget_s,
        extra={
            "unextracted_docs": unextracted,
            "missing_pdfs": missing_pdfs,
            "extraction_outcomes": dict(
                collections.Counter(r.get("outcome", r.get("esito")) for r in outcomes.values())
            ),
            "spaces": spaces,
            "page_base": page_base,
            "cache_only": cache_only,
            "page_delta_found_minus_declared": {str(k): v for k, v in sorted(page_delta.items())},
        },
    )


def write_extracted_and_questions(
    out: Path, docs: list[dict], kept: list[dict]
) -> tuple[int, int, int, int]:
    """Rebuild ``estratti/`` from scratch and write ``domande.jsonl``.

    Returns ``(n_blocks, n_round_trip_ok, n_chars, est_tokens)``.
    """
    from cr.train import data as D

    est = out / "estratti"
    if est.exists():
        shutil.rmtree(est)
    est.mkdir(parents=True)
    n_blocks = n_rt = chars = 0
    for doc in sorted(docs, key=lambda d: d["doc_id"]):
        folder = est / doc["doc_id"]
        folder.mkdir()
        text = doc["text"]
        (folder / "text.txt").write_bytes(text.encode("utf-8"))
        if D.read_text(doc["doc_id"], est) != text:
            raise RuntimeError(f"{doc['name']}: round-trip text mismatch after write")
        n_rt += 1
        if isinstance(doc["blocks"], Path):  # FinanceBench project layout blocks
            shutil.copyfile(doc["blocks"], folder / "blocks.parquet")
            n_blocks += verify_blocks_parquet(text, folder / "blocks.parquet")
        else:
            verify_blocks(text, doc["blocks"])
            write_blocks(folder / "blocks.parquet", doc["blocks"])
            n_blocks += len(doc["blocks"])
        chars += len(text)
    with (out / "domande.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return n_blocks, n_rt, chars, int(chars / 4)


def _summarize_and_write(
    source: str,
    out: Path,
    docs: list[dict],
    accepted: list[dict],
    dropped: collections.Counter,
    ev_counts: collections.Counter,
    secondary_qids: list[str],
    *,
    n_questions: int,
    max_questions: int,
    seed: int,
    t0: float,
    data_root: Path | None,
    extra: dict,
    synth_budget_s: float | None = None,
) -> dict:
    """Sample, write extracted docs + questions, run contamination check, write summary."""
    out.mkdir(parents=True, exist_ok=True)
    if max_questions and len(accepted) > max_questions:
        idx = sorted(random.Random(seed).sample(range(len(accepted)), max_questions))
        kept = [accepted[k] for k in idx]
    else:
        kept = accepted
    n_blocks, n_rt, chars, tokens = write_extracted_and_questions(out, docs, kept)
    contamination = check_contamination(
        data_root or (ROOT / "data"),
        docs,
        cache_synth=out.parent / "cache_synth_ids.json",
        budget_synth_s=synth_budget_s,
    )
    summary = {
        "source": source,
        "sorgente": source,  # kept for eval_external.py compatibility
        "license": LICENSES[source],
        "max_questions": max_questions,
        "seed": seed,
        "sampling": "post-verification: sample among verified questions, preserving original order",
        "n_docs": len(docs),
        "n_docs_with_kept_questions": len({r["doc_id"] for r in kept}),
        "corpus_chars": chars,
        "estimated_corpus_tokens": tokens,
        "n_blocks": n_blocks,
        "n_round_trip_ok": n_rt,
        "n_questions_read": n_questions,
        "n_questions_verified": len(accepted),
        "n_questions_kept": len(kept),
        "n_questions_dropped": n_questions - len(accepted),
        "n_questions_unsampled": len(accepted) - len(kept),
        "dropped_by_reason": dict(sorted(dropped.items())),
        "evidence": dict(sorted(ev_counts.items())),
        "n_multi_evidence_questions": sum(1 for r in kept if len(r["answer_char_spans"]) > 1),
        "qids_with_unverified_secondary_evidence": [
            r["qid"] for r in kept if r["n_snippet_non_verificati"]
        ],
        "total_qids_with_unverified_secondary_evidence": len(secondary_qids),
        "contamination_check": contamination,
        "seconds": round(time.perf_counter() - t0, 2),
        "out_dir": str(out.resolve()),
        **extra,
    }
    (out / "riepilogo_preparazione.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), "utf-8"
    )
    return summary


def scan_synth(data_dir: Path, cache_file: Path, *, budget_s: float | None, targets: set[str]) -> dict:
    """Scan 16-hex-char IDs across ``data/synth*`` with a resumable per-file cache.

    Cache schema: ``{rel_path: {size, mtime_ns, ids}}``. Files with matching size and mtime
    are not re-read. ``budget_s`` bounds wall-clock seconds for this call (``None`` = full scan).
    """
    pat_id = re.compile(rb"(?<![0-9a-f])[0-9a-f]{16}(?![0-9a-f])")
    exts = {".json", ".jsonl", ".txt", ".md", ".csv"}
    files: list[str] = []
    for dir_name in ("synth", "synth-v2"):
        sd = data_dir / dir_name
        if sd.is_dir():
            for f in sorted(sd.rglob("*")):
                if f.is_file() and f.suffix.lower() in exts:
                    files.append(f.relative_to(data_dir).as_posix())
    cache: dict[str, dict] = {}
    if cache_file.is_file():
        try:
            cache = json.loads(cache_file.read_text("utf-8"))
        except ValueError:
            cache = {}
    t0 = time.perf_counter()
    added = 0
    complete = True

    def save() -> None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), "utf-8")
        tmp.replace(cache_file)

    for rel in files:
        st = (data_dir / rel).stat()
        e = cache.get(rel)
        if e and e.get("size") == st.st_size and e.get("mtime_ns") == st.st_mtime_ns:
            continue
        if budget_s is not None and time.perf_counter() - t0 > budget_s:
            complete = False
            break
        b = (data_dir / rel).read_bytes().lower()
        cache[rel] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "ids": sorted({m.decode() for m in set(pat_id.findall(b))}),
        }
        added += 1
        if added % 500 == 0:
            save()
            print(
                f"synth: {added} new files cached, {len(cache)}/{len(files)}",
                file=sys.stderr,
                flush=True,
            )
    if added:
        save()
    ids: set[str] = set()
    files_by_id: dict[str, list[str]] = collections.defaultdict(list)
    in_cache = 0
    for rel in files:
        e = cache.get(rel)
        if not e:
            complete = False
            continue
        in_cache += 1
        for i in e["ids"]:
            ids.add(i)
            if i in targets and len(files_by_id[i]) < 3:
                files_by_id[i].append(rel)
    if in_cache < len(files):
        complete = False
    return {
        "ids": ids,
        "files_by_id": dict(files_by_id),
        "total_files": len(files),
        "cached_files": in_cache,
        "complete": complete,
    }


def check_contamination(
    data_dir: Path,
    docs: list[dict],
    *,
    cache_synth: Path | None = None,
    budget_synth_s: float | None = None,
) -> dict:
    """Compare external benchmark docs against the internal corpus and training data (read-only).

    Checks: ``doc_id`` collisions, SHA-256 of first 2000 alphanumeric chars against ``extracted/``,
    normalized title overlap with manifests or leading 4000 corpus chars, and 16-hex-char IDs
    referenced in ``data/synth*``. Issuer overlap is reported as informational.
    """
    corpus_ids: set[str] = set()
    corpus_hashes: dict[str, str] = {}
    corpus_heads: dict[str, str] = {}
    manifest_titles: dict[str, str] = {}
    issuers: set[str] = set()
    sources_checked = collections.Counter()
    est = data_dir / "extracted"
    if est.is_dir():
        for folder in sorted(est.iterdir()):
            f = folder / "text.txt"
            if not f.is_file():
                continue
            corpus_ids.add(folder.name)
            sources_checked["extracted"] += 1
            text = f.read_text("utf-8", errors="replace")
            h = prefix_hash(text)
            if h:
                corpus_hashes.setdefault(h, folder.name)
            corpus_heads[folder.name] = norm_contam(text[:4000])
    csv_doc = data_dir / "splits" / "documents.csv"
    if csv_doc.is_file():
        with csv_doc.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                corpus_ids.add(row["doc_id"])
                issuer = row.get("emittente") or row.get("issuer")
                if issuer:
                    issuers.add(norm_contam(issuer))
        sources_checked["documents_csv"] += 1
    raw = data_dir / "raw"
    if raw.is_dir():
        for mf in raw.rglob("manifest*.jsonl"):
            for line in mf.read_text("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec.get("doc_id"), str):
                    corpus_ids.add(rec["doc_id"])
                t = rec.get("title") or rec.get("titolo")
                if isinstance(t, str) and t.strip():
                    manifest_titles[norm_contam(t)] = t
            sources_checked["manifest"] += 1

    hit_id: list[dict] = []
    hit_hash: list[dict] = []
    hit_title: list[dict] = []
    for d in docs:
        name = d.get("name") or d.get("nome") or ""
        title_val = d.get("title") or d.get("titolo") or ""
        text_val = d.get("text") or d.get("testo") or ""
        if d["doc_id"] in corpus_ids:
            hit_id.append({"doc_id": d["doc_id"], "name": name})
        h = prefix_hash(text_val)
        if h and h in corpus_hashes:
            hit_hash.append({"doc_id": d["doc_id"], "name": name, "corpus": corpus_hashes[h]})
        tit = norm_contam(title_val)
        if len(tit) >= 12:
            in_manifest = next(
                (
                    orig
                    for tm, orig in manifest_titles.items()
                    if tit == tm or (len(tm) >= 12 and (tit in tm or tm in tit))
                ),
                None,
            )
            in_text = next((idc for idc, tc in corpus_heads.items() if tit in tc), None)
            if in_manifest or in_text:
                hit_title.append(
                    {
                        "doc_id": d["doc_id"],
                        "name": name,
                        "in_manifest": in_manifest,
                        "in_corpus_text": in_text,
                    }
                )

    synth_hits: list[dict] = []
    bench_ids = {d["doc_id"] for d in docs}
    synth_summary = scan_synth(
        data_dir,
        cache_synth or (data_dir.parent / "esterno-preparato" / "cache_synth_ids.json"),
        budget_s=budget_synth_s,
        targets=bench_ids,
    )
    synth_ids = synth_summary["ids"]
    for doc_id in sorted(bench_ids & synth_ids):
        synth_hits.append({"doc_id": doc_id, "files": synth_summary["files_by_id"].get(doc_id, [])[:3]})

    fb_companies = sorted(
        {norm_contam((d.get("name") or d.get("nome") or "").split("_")[0]) for d in docs} & issuers
    )
    return {
        "sources_checked": dict(sources_checked),
        "n_bench_docs": len(docs),
        "doc_id_in_corpus": hit_id,
        "prefix_2000_hash_in_corpus": hit_hash,
        "title_in_manifest_or_corpus": hit_title,
        "synth_hits": synth_hits[:50],
        "n_synth_hits": len(synth_hits),
        "synth": {
            "total_files": synth_summary["total_files"],
            "cached_files": synth_summary["cached_files"],
            "complete": synth_summary["complete"],
            "scope": "16-hex-char IDs only (per spec); titles are not grepped in synth files",
            "referenced_ids_outside_corpus": len(synth_ids - corpus_ids),
        },
        "shared_issuers_info": fb_companies,
        "outcome": (
            "HIT TO INSPECT"
            if (hit_id or hit_hash or hit_title or synth_hits)
            else (
                "no hits (synth complete)"
                if synth_summary["complete"]
                else f"no corpus hits; synth INCOMPLETE ({synth_summary['cached_files']}/{synth_summary['total_files']} files)"
            )
        ),
    }


def main_new_sources(a: argparse.Namespace) -> int:
    out = Path(a.out) if a.out else ROOT / "data" / "esterno-preparato" / a.source
    if a.source == "qasper":
        summary = prepare_qasper(
            EXTERNAL_QASPER,
            out,
            max_questions=a.max_questions,
            seed=a.seed,
            synth_budget_s=a.synth_budget_s,
        )
    else:
        summary = prepare_financebench(
            EXTERNAL_FINANCEBENCH,
            out,
            max_questions=a.max_questions,
            seed=a.seed,
            workers=a.workers,
            synth_budget_s=a.synth_budget_s,
            cache_only=a.cache_only,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def extract_pdf_mode(a: argparse.Namespace) -> int:
    """Hidden ``--extract-pdf`` mode invoked by ``extract_pdf_isolated`` with ``-I``."""
    return extract_pdf_child(Path(a.extract_pdf), a.doc_id, a.title, Path(a.out))


# ---------------------------------------------------------------------------
# Entry point (LegalBench + non-LegalBench dispatch)
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", choices=SOURCES)
    p.add_argument("--max-questions", type=int, default=0, help="0 = all; else random sample")
    p.add_argument("--seed", type=int, default=0, help="Reproducible sampling seed")
    p.add_argument("--out", default=None, help="Default: data/esterno-preparato/<source>")
    p.add_argument("--workers", type=int, default=8, help="financebench: parallel PDF extractions")
    p.add_argument(
        "--cache-only",
        action="store_true",
        help="financebench: use only cached extractions (others count as unextracted)",
    )
    p.add_argument(
        "--synth-budget-s",
        type=float,
        default=None,
        help="Max seconds for scanning data/synth* in this call (None = full); cache persists",
    )
    # Internal subprocess mode (-I per PDF): not for manual invocation
    p.add_argument("--extract-pdf", default=None, help=argparse.SUPPRESS)
    p.add_argument("--doc-id", default=None, help=argparse.SUPPRESS)
    p.add_argument("--title", default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.extract_pdf:
        if not (a.doc_id and a.title and a.out):
            p.error("--extract-pdf requires --doc-id, --title, and --out")
        return extract_pdf_mode(a)
    if not a.source:
        p.error("--source is required")
    if a.max_questions < 0:
        p.error("--max-questions must be >= 0")
    if a.source in NEW_SOURCES:
        return main_new_sources(a)

    from cr.train import data as D

    t0 = time.perf_counter()
    out = Path(a.out) if a.out else ROOT / "data" / "esterno-preparato" / a.source
    name_map = load_name_map(EXTERNAL_LBR)
    universe = document_universe(EXTERNAL_LBR, a.source, name_map)
    benchmark = load_benchmark(EXTERNAL_LBR, a.source)
    doc_id = {name: doc_id_from_name(name) for name in universe}
    if len(set(doc_id.values())) != len(doc_id):
        raise RuntimeError("doc_id hash collision between distinct documents")

    prep = Preparer(EXTERNAL_LBR, a.source, name_map, universe)
    accepted: list[dict] = []
    for i, q in enumerate(benchmark):
        row = prep.process(i, q)
        if row is not None:
            accepted.append(row)
    if a.max_questions and len(accepted) > a.max_questions:
        idx = sorted(random.Random(a.seed).sample(range(len(accepted)), a.max_questions))
        kept = [accepted[k] for k in idx]
    else:
        kept = accepted

    # Rebuild estratti/ from scratch so stale documents never persist in the corpus
    out.mkdir(parents=True, exist_ok=True)
    est = out / "estratti"
    if est.exists():
        shutil.rmtree(est)
    est.mkdir(parents=True)
    n_blocks = n_rt = chars = 0
    for name in sorted(universe):
        text = prep.texts[name]
        folder = est / doc_id[name]
        folder.mkdir()
        (folder / "text.txt").write_bytes(text.encode("utf-8"))
        if D.read_text(doc_id[name], est) != text:
            raise RuntimeError(f"{name}: round-trip text mismatch after write")
        n_rt += 1
        blocks = split_blocks(text)
        verify_blocks(text, blocks)
        write_blocks(folder / "blocks.parquet", blocks)
        n_blocks += len(blocks)
        chars += len(text)

    with (out / "domande.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    snip = prep.snippet_counts
    summary = {
        "source": a.source,
        "sorgente": a.source,  # kept for eval_external.py compatibility
        "benchmark": f"benchmarks/{a.source}.json",
        "max_questions": a.max_questions,
        "seed": a.seed,
        "sampling": "post-verification: sample among verified questions, preserving original order",
        "n_docs": len(universe),
        "n_docs_with_kept_questions": len({r["doc_id"] for r in kept}),
        "n_mapped_names": sum(
            1 for name in universe if name != f"{a.source}/{universe[name].name}"
        ),
        "corpus_chars": chars,
        "estimated_corpus_tokens": int(chars / 4),
        "n_blocks": n_blocks,
        "n_round_trip_ok": n_rt,
        "n_questions_read": len(benchmark),
        "n_questions_verified": len(accepted),
        "n_questions_kept": len(kept),
        "n_questions_dropped": len(benchmark) - len(accepted),
        "n_questions_unsampled": len(accepted) - len(kept),
        "dropped_by_reason": dict(sorted(prep.dropped.items())),
        "n_multi_snippet_questions": sum(1 for r in kept if len(r["answer_char_spans"]) > 1),
        "same_file_snippets": {
            "checked_in_resolved_questions": sum(
                v for k, v in snip.items() if k != "invalid_snippet"
            ),
            "ok": snip["ok"],
            "raw_text_offsets": snip["raw_text_offsets"],
            "unverified": snip["unverified"],
            "empty_answer": snip["empty_answer"],
            "invalid_spans": snip["invalid_span"],
            "invalid_snippets": snip["invalid_snippet"],
        },
        "other_file_snippets_ignored": prep.other_file,
        "qids_with_unverified_secondary_snippets": [
            r["qid"] for r in kept if r["n_snippet_non_verificati"]
        ],
        "seconds": round(time.perf_counter() - t0, 2),
        "out_dir": str(out.resolve()),
    }
    (out / "riepilogo_preparazione.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), "utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
