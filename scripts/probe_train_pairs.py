"""Frozen training pairs for mechanism probes (PREREG ``runs/2026-11-27-sonde-meccanismi``, §2).

Builds and freezes ``runs/2026-11-27-sonde-meccanismi/coppie.jsonl`` (+ ``coppie.meta.json``): ~300
valid training questions, AT MOST ONE PER DOCUMENT, each with one positive and four 96-token negatives.
CPU only (``CUDA_VISIBLE_DEVICES=-1`` before importing torch), below-normal process priority.

Data
  * questions: ``data/synth-v2/train-v2-valide.jsonl`` (``qualita`` judgments) joined on ``qid`` with
    full jsonl files ``train-p4t-luna-full-{puntuale,tabella}`` (containing spans); filtered like
    ``D.read_v2_questions`` (``risponde == si`` and ``ambigua != si``, qid dedup, types), then:
    ``type`` in {puntuale, tabella}, ``hops == 1`` (no ``multihop2``), gold span = ``answer_char_spans[0]``
    matching text, training document (``documents.csv``) present in ``train-L12-w32k`` hidden states
    and NOT in the internal slice.
  * sampling: proportional quotas per (type, lang); documents traversed in ``sha256(seed:doc)`` order,
    picking the stratum with largest remaining deficit; second pass without quotas if needed. Every
    random choice derives from ``sha256(seed:purpose:key)``.

Windows (FULL-document tokens, offsets from ``data/hidden/train-L12-w32k``)
  * positive: 96 tokens centered on the gold span midpoint (longer span: covers its central section);
  * negatives (none overlapping the gold span in tokens, none containing the verbatim gold answer if
    at least ``MIN_ANSWER_CHARS`` chars): ``neg_bm25`` = top BM25 window from the document (pieces from
    ``E.block_pieces`` and ``E.BM25Index`` over the FULL train corpus, shorter piece extended around its
    center to 96); ``neg_head`` = top ``indexer-32k`` head peak (smoothing 15, NMS radius 48, 96-token
    windows, excluded tokens never peaks) computed on the single document (exact: smoothing and NMS do
    not cross docs; doc prior is constant within a doc); ``neg_casuale`` = random window in the same doc;
    ``neg_altro_doc`` = random window from another training doc. Random windows with >50% excluded tokens
    (``[[page N]]`` / ``[[pagina N]]``, blank lines) are redrawn.
  * coordinates: ``doc`` = doc_id; ``a``/``b`` = GLOBAL tokens over the ``doc_id``-sorted corpus (matching
    ``DevCorpus``; ``bounds`` in meta; local token = ``a - bounds[idx]``), ``b`` exclusive; ``c0``/``c1`` =
    character offsets inside document ``text.txt`` (``[offsets[a,0], offsets[b-1,1])``).

Phases (the head requires question hidden states encoded by the backbone: on CPU, ~5-10 s each)::

  .venv/Scripts/python.exe -X utf8 scripts/probe_train_pairs.py --encode-only   # cache questions (resumable)
  .venv/Scripts/python.exe -X utf8 scripts/probe_train_pairs.py                 # build and freeze
  (add --force to overwrite an already frozen file; --no-head leaves neg_head as null)
"""

from __future__ import annotations

import os

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

VERSION = "probe_train_pairs-v1"
SEED = 20261127
N_QUESTIONS = 300
WINDOW = 96
NMS_RADIUS = 48
SMOOTHING = 15
MIN_ANSWER_CHARS = 20  # below this length "contains answer" would reject nearly every window
MAX_EXCLUDED_SHARE = 0.5
RANDOM_ATTEMPTS = 200
NEGATIVES = ("neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc")
THREADS = 6

HIDDEN_DIR = ROOT / "data" / "hidden" / "train-L12-w32k"
VALID_PATH = ROOT / "data" / "synth-v2" / "train-v2-valide.jsonl"
SOURCES = (
    ROOT / "data/synth-v2/train-p4t-luna-full-puntuale/train-p4t-luna-full-puntuale.jsonl",
    ROOT / "data/synth-v2/train-p4t-luna-full-tabella/train-p4t-luna-full-tabella.jsonl",
)
SLICE_PATH = ROOT / "data" / "slice-interna" / "split.json"
CHECKPOINT = ROOT / "runs" / "2026-11-25-indexer-32k" / "ultimo.pt"
RUN_DIR = ROOT / "runs" / "2026-11-27-sonde-meccanismi"
OUTPUT_PATH = RUN_DIR / "coppie.jsonl"
QUESTION_CACHE = RUN_DIR / "domande-train-cpu.pt"
DEV_GPU_CACHE = ROOT / "data" / "hidden" / "domande-p4-dev1.pt"  # cosine sanity check only
DEV_CHECK_PATH = ROOT / "data/synth-v2/dev-p4-luna-dev1/dev1-valide-singolo-salto.jsonl"


# ---------------------------------------------------------------------------
# deterministic randomness and helpers
# ---------------------------------------------------------------------------


def _h(seed: int, purpose: str, *key) -> int:
    """Integer from ``sha256(seed:purpose:key...)``: independent of iteration order, ``hash()``, or sets."""
    s = ":".join([str(seed), purpose, *map(str, key)])
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:16], "big")


def _rng(seed: int, purpose: str, *key) -> random.Random:
    return random.Random(_h(seed, purpose, *key))


def low_priority() -> str:
    """Set process priority below normal (Windows) and read it back for timing provenance."""
    if os.name != "nt":
        return "not set (non-Windows)"
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        proc = k32.GetCurrentProcess()
        k32.SetPriorityClass(proc, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        observed = k32.GetPriorityClass(proc)
    except (OSError, AttributeError) as e:
        return f"unread ({type(e).__name__})"
    return {0x4000: "below normal", 0x20: "normal", 0x80: "high", 0x40: "idle"}.get(
        observed, f"other ({observed:#x})"
    )


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _norm_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# eligible training documents
# ---------------------------------------------------------------------------


def document_roles() -> dict[str, str]:
    """``doc_id -> role`` from ``data/splits/documents.csv`` (``principale``, ``controllo_facile``, ...)."""
    import csv

    from cr.paths import data_dir

    with (data_dir() / "splits" / "documents.csv").open(encoding="utf-8", newline="") as f:
        return {r["doc_id"]: (r.get("role") or r["ruolo"]) for r in csv.DictReader(f)}


def slice_documents(path: Path = SLICE_PATH) -> set[str]:
    """``doc_id``s of the internal slice (dev docs: excluded from training probes)."""
    if not Path(path).is_file():
        return set()
    obj = json.loads(Path(path).read_text("utf-8"))
    return set(obj.get("documents") or obj.get("documenti", {}))


def verify_train_documents(
    doc_ids, split: dict[str, str], in_hidden: set[str], slice_docs: set[str], roles: dict[str, str] | None = None
) -> list[str]:
    """Reject (``ValueError``) any doc not in train, missing hidden states, in the slice, or (if
    ``roles`` is given) not ``principale`` (CUAD ``controllo_facile`` docs are distractors, never for probes)."""
    bad = []
    for d in doc_ids:
        if split.get(d) != "train":
            bad.append((d, f"split={split.get(d)!r}"))
        elif roles is not None and roles.get(d) != "principale":
            bad.append((d, f"role={roles.get(d)!r}"))
        elif d in slice_docs:
            bad.append((d, "in internal slice"))
        elif d not in in_hidden:
            bad.append((d, "missing train-L12-w32k hidden states"))
    if bad:
        raise ValueError(f"disallowed documents: {bad[:10]} (total {len(bad)})")
    return sorted(doc_ids)


# ---------------------------------------------------------------------------
# question pool and sampling
# ---------------------------------------------------------------------------


def read_pool(
    sources, valid_path, allowed: set[str], text_of, offsets_of
) -> tuple[list[dict], dict]:
    """Valid questions with verified gold span from allowed docs: ``(pool, dropped)``.

    ``text_of(doc)`` and ``offsets_of(doc)`` return text and offsets (int32 [N,2]) for a document.
    """
    from cr.train import data as D

    rows, st = D.read_v2_questions([str(s) for s in sources], valid_path=str(valid_path), seed=0)
    dropped: Counter = Counter()
    dropped["valid_read"] = len(rows)
    pool = []
    for r in rows:
        if r.get("type") not in ("puntuale", "tabella"):
            dropped["disallowed_type"] += 1
            continue
        if int(r.get("hops", 1)) != 1:
            dropped["multihop"] += 1
            continue
        if r["doc_id"] not in allowed:
            dropped["disallowed_doc"] += 1
            continue
        cs, ce = (int(x) for x in r["answer_char_spans"][0])
        text = text_of(r["doc_id"])
        off = offsets_of(r["doc_id"])
        sp = D.span_to_tokens(off, cs, ce)
        if sp is None or not r.get("answer_texts"):
            dropped["empty_span"] += 1
            continue
        if not D.matches(text, off, sp, r["answer_texts"][0]):
            dropped["span_text_mismatch"] += 1
            continue
        pool.append(r)
    return pool, {"read_v2_questions": st, "filters": dict(dropped)}


def sample_pairs(pool: list[dict], seed: int, n: int) -> tuple[list[dict], dict]:
    """At most one question per document, proportional quotas by (type, lang), deterministic."""
    lang_of = lambda r: r.get("lang") or r["lingua"]
    strata = Counter((r["type"], lang_of(r)) for r in pool)
    n_eff = min(n, len({r["doc_id"] for r in pool}))
    tot = sum(strata.values())
    raw = {s: n_eff * c / tot for s, c in strata.items()}
    quotas = {s: int(math.floor(v)) for s, v in raw.items()}
    rem = n_eff - sum(quotas.values())
    for s in sorted(raw, key=lambda s: (-(raw[s] - quotas[s]), s))[:rem]:
        quotas[s] += 1
    by_doc: dict[str, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in pool:
        by_doc[r["doc_id"]][(r["type"], lang_of(r))].append(r)
    docs = sorted(by_doc, key=lambda d: (_h(seed, "doc", d), d))
    selected: dict[str, dict] = {}
    used_texts: set[str] = set()
    n_dup_text = 0
    taken = Counter()

    def pick(d: str, stratum) -> dict | None:
        nonlocal n_dup_text
        for r in sorted(by_doc[d][stratum], key=lambda r: (_h(seed, "question", r["qid"]), r["qid"])):
            key = _norm_spaces(r["question"]).lower()
            if key in used_texts:
                n_dup_text += 1
                continue
            used_texts.add(key)
            return r
        return None

    for pass_num in (1, 2):
        for d in docs:
            if len(selected) >= n_eff:
                break
            if d in selected:
                continue
            if pass_num == 1:
                cand = [s for s in by_doc[d] if taken[s] < quotas.get(s, 0)]
                cand.sort(key=lambda s: (-(quotas[s] - taken[s]), _h(seed, "stratum", d, *s), s))
            else:
                cand = sorted(by_doc[d], key=lambda s: (taken[s] / max(1, quotas.get(s, 1)), s))
            for s in cand:
                r = pick(d, s)
                if r is not None:
                    selected[d] = r
                    taken[s] += 1
                    break
    out = [selected[d] for d in sorted(selected)]
    info = {
        "pool_questions": len(pool),
        "pool_documents": len(by_doc),
        "pool_by_stratum": {f"{t}|{lg}": c for (t, lg), c in sorted(strata.items())},
        "target_total": n_eff,
        "target_quotas": {f"{t}|{lg}": q for (t, lg), q in sorted(quotas.items())},
        "obtained_by_stratum": {f"{t}|{lg}": c for (t, lg), c in sorted(taken.items())},
        "dropped_duplicate_text": n_dup_text,
    }
    return out, info


# ---------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------


def centered_window(n: int, i: int, j: int, length: int = WINDOW) -> tuple[int, int]:
    """``[a, a+length)`` token window centered on span ``[i, j)``, clamped to ``[0, n)``."""
    if n <= length:
        return 0, n
    a = (i + j) // 2 - length // 2
    a = min(max(a, 0), n - length)
    return a, a + length


def windows_overlap(a: int, b: int, i: int, j: int) -> bool:
    return a < j and i < b


def window_chars(off: np.ndarray, a: int, b: int) -> tuple[int, int]:
    return int(off[a, 0]), int(off[b - 1, 1])


def excluded_share(excluded: np.ndarray, a: int, b: int) -> float:
    return float(excluded[a:b].mean()) if b > a else 1.0


class Document:
    """Text, character offsets, excluded-token mask, and global corpus offset for one document."""

    def __init__(self, doc_id: str, text: str, off: np.ndarray, excluded: np.ndarray, base: int):
        self.doc_id, self.text, self.off, self.excluded, self.base = doc_id, text, off, excluded, base
        self.n = len(off)


def window_json(doc: Document, a: int, b: int) -> dict:
    c0, c1 = window_chars(doc.off, a, b)
    return {"doc": doc.doc_id, "a": doc.base + a, "b": doc.base + b, "c0": c0, "c1": c1}


class Verifier:
    """Shared negative rules: no overlap with gold span, verbatim gold answer absent."""

    def __init__(self, doc: Document, gold_tok: tuple[int, int], answer: str, dropped: Counter):
        self.doc, self.i, self.j = doc, *gold_tok
        self.answer = _norm_spaces(answer)
        self.dropped = dropped

    def ok(self, a: int, b: int, kind: str) -> bool:
        if b - a != min(WINDOW, self.doc.n):
            self.dropped[f"{kind}:length"] += 1
            return False
        if windows_overlap(a, b, self.i, self.j):
            self.dropped[f"{kind}:overlaps_gold"] += 1
            return False
        if len(self.answer) >= MIN_ANSWER_CHARS:
            c0, c1 = window_chars(self.doc.off, a, b)
            if self.answer in _norm_spaces(self.doc.text[c0:c1]):
                self.dropped[f"{kind}:contains_answer"] += 1
                return False
        return True


def piece_to_window(a: int, b: int, n: int, length: int = WINDOW) -> tuple[int, int]:
    """Piece ``[a, b)`` -> ``length``-token window: shorter pieces expand around their midpoint."""
    return centered_window(n, a, b, length)


def random_window(rng: random.Random, doc: Document, ver: Verifier | None, kind: str, dropped: Counter):
    """Valid random window (without ``ver``: only non-excluded check), or ``None``."""
    length = min(WINDOW, doc.n)
    for _ in range(RANDOM_ATTEMPTS):
        a = rng.randrange(0, doc.n - length + 1)
        b = a + length
        if excluded_share(doc.excluded, a, b) > MAX_EXCLUDED_SHARE:
            dropped[f"{kind}:too_excluded"] += 1
            continue
        if ver is not None and not ver.ok(a, b, kind):
            continue
        return a, b
    return None


# ---------------------------------------------------------------------------
# BM25 (matches final_system/dump_candidates: block pieces + BM25Index)
# ---------------------------------------------------------------------------


class DocumentBM25:
    """``E.BM25Index`` over the training corpus; ranks positive-scoring pieces for a single doc."""

    def __init__(self, corpus):
        from cr.train import fast_eval as E

        self.corpus = corpus
        self.index = E.BM25Index(corpus, E.block_pieces(corpus))
        self.pos_per_doc: dict[int, np.ndarray] = {}
        piece_doc = np.array([self.index.pieces[k][0] for k in self.index.order])
        for di in range(len(corpus.doc_ids)):
            self.pos_per_doc[di] = np.flatnonzero(piece_doc == di)

    def rank(self, question: str, lang: str, di: int) -> list[tuple[int, int, float]]:
        """``[(a, b, score)]`` GLOBAL token coords of pieces in document ``di``, descending score."""
        sc = self.index.indices[lang].scores(question)
        pos = self.pos_per_doc[di]
        s = sc[pos]
        order = np.argsort(-s, kind="stable")
        out = []
        for k in order:
            if s[k] <= 0:
                break
            _, a, b = self.index.pieces[self.index.order[pos[k]]]
            out.append((int(a), int(b), float(s[k])))
        return out


# ---------------------------------------------------------------------------
# head (CPU, one document at a time)
# ---------------------------------------------------------------------------


class CPUHead:
    """Load ``indexer-32k`` on CPU; compute NMS48 peaks on one document for an encoded question."""

    def __init__(self, checkpoint: Path, hidden_dir: Path):
        import torch

        import cr
        from cr.indexer.head import IndexerHead

        cfg = cr.config.load(ROOT / "configs", verbose=False)
        self.head = IndexerHead.from_config(cfg)
        st = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.head.load_state_dict(st.get("head", st))
        self.head.eval()
        self.hidden_dir = Path(hidden_dir)

    def peaks(self, doc: Document, q_hidden, start: int, n_max: int):
        """``[(a_loc, b_loc, value)]`` descending score (96-token windows, NMS48), single document."""
        import torch

        from cr.train import fast_eval as E
        from cr.train import hidden as H
        from dump_candidates import select_radius_windows

        dt = E._param_dtype(self.head)
        with torch.no_grad():
            qq, ww = self.head.queries(q_hidden.to(dt))
            qq, ww = qq[start:].float(), ww[start:].float()
            hid = H.read_hidden(self.hidden_dir, doc.doc_id)
            parts = []
            for k in range(0, hid.shape[0], 16384):
                x = H.to_torch_bf16(hid[k : k + 16384]).to(dt)
                parts.append(self.head.keys(x).to(torch.float16))  # matches compute_keys (fp16)
            keys = torch.cat(parts)
            sc = E.token_scores(self.head, qq, ww, keys)
            valid = torch.from_numpy(~doc.excluded)
            bounds = np.array([0, doc.n], dtype=np.int64)
            lo, hi = E.smoothing_indices(bounds, SMOOTHING, "cpu")
            sm = E.smooth_scores(sc, valid, lo, hi)
            return [
                (a, b, v) for _, a, b, v in select_radius_windows(sm, bounds, WINDOW, NMS_RADIUS, n_max)
            ]


# ---------------------------------------------------------------------------
# row construction
# ---------------------------------------------------------------------------


def build_rows(
    selected: list[dict],
    docs: dict[str, Document],
    train_doc_ids: list[str],
    seed: int,
    bm25_fn=None,
    head_fn=None,
) -> tuple[list[dict], dict]:
    """One row per question. ``bm25_fn(q, doc) -> [(a_loc, b_loc)]`` by score; ``head_fn(q, doc) -> [(a_loc, b_loc)]``
    (``None`` = omitted: ``neg_head`` null). Returns ``(rows, stats)``."""
    from cr.data import repair as R
    from cr.train import data as D

    dropped: Counter = Counter()
    nulls: Counter = Counter()
    overlaps_pos: Counter = Counter()
    uncentered_pos = 0
    rows = []
    for q in selected:
        doc = docs[q["doc_id"]]
        cs, ce = (int(x) for x in q["answer_char_spans"][0])
        i, j = D.span_to_tokens(doc.off, cs, ce)
        ver = Verifier(doc, (i, j), q["answer_texts"][0], dropped)
        pa, pb = centered_window(doc.n, i, j)
        if (pa + pb) // 2 != (i + j) // 2 and (pa + pb + 1) // 2 != (i + j + 1) // 2:
            uncentered_pos += 1
        pc0, pc1 = window_chars(doc.off, pa, pb)
        row = {
            "qid": q["qid"],
            "doc_id": q["doc_id"],
            "type": q["type"],
            "lang": q.get("lang") or q["lingua"],
            "question": q["question"],
            "gold_span": [cs, ce],
            "positive": window_json(doc, pa, pb),
            "lexical_overlap": round(R.lexical_overlap(q["question"], doc.text[pc0:pc1]), 4),
            "answer_overlap": q.get("lexical_overlap", q.get("sovrapposizione_lessicale")),
        }
        windows: dict[str, tuple[int, int, Document] | None] = {}
        # (a) BM25
        w = None
        if bm25_fn is not None:
            for a, b in bm25_fn(q, doc):
                a, b = piece_to_window(a, b, doc.n)
                if ver.ok(a, b, "neg_bm25"):
                    w = (a, b, doc)
                    break
        windows["neg_bm25"] = w
        # (b) head
        w = None
        if head_fn is not None:
            for a, b in head_fn(q, doc):
                if ver.ok(a, b, "neg_head"):
                    w = (a, b, doc)
                    break
        windows["neg_head"] = w
        # (c) random from same doc
        r = random_window(_rng(seed, "random", q["qid"]), doc, ver, "neg_casuale", dropped)
        windows["neg_casuale"] = (r[0], r[1], doc) if r else None
        # (d) random from another training doc
        others = [d for d in train_doc_ids if d != q["doc_id"]]
        rng = _rng(seed, "other_doc", q["qid"])
        w = None
        for _ in range(20):
            d2 = docs[others[rng.randrange(len(others))]]
            r = random_window(rng, d2, None, "neg_altro_doc", dropped)
            if r:
                w = (r[0], r[1], d2)
                break
        windows["neg_altro_doc"] = w
        for name in NEGATIVES:
            f = windows[name]
            if f is None:
                row[name] = None
                nulls[name] += 1
                continue
            a, b, d = f
            row[name] = window_json(d, a, b)
            if d is doc and windows_overlap(a, b, pa, pb):
                overlaps_pos[name] += 1
        rows.append(row)
    rows.sort(key=lambda r: (r["doc_id"], r["qid"]))
    return rows, {
        "nulls": {n: nulls.get(n, 0) for n in NEGATIVES},
        "dropped_in_search": dict(sorted(dropped.items())),
        "negatives_overlapping_positive": {n: overlaps_pos.get(n, 0) for n in NEGATIVES},
        "uncentered_positives_at_doc_edge": uncentered_pos,
    }


def serialize(rows: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for r in rows
    )


# ---------------------------------------------------------------------------
# train corpus loading and question cache
# ---------------------------------------------------------------------------


def load_corpus(hidden_dir: Path, doc_ids: list[str]):
    from cr.train import fast_eval as E

    return E.DevCorpus.load(hidden_dir, doc_ids)  # verifies manifest (sha256 of text.txt)


def documents_from_corpus(corpus) -> dict[str, Document]:
    out = {}
    for di, d in enumerate(corpus.doc_ids):
        off = corpus.offsets[di]
        s, e = int(corpus.bounds[di]), int(corpus.bounds[di + 1])
        out[d] = Document(d, corpus.texts[d], off, corpus.excluded[s:e], s)
        assert out[d].n == e - s
    return out


def cache_sha(entries: dict) -> str:
    """SHA-256 of the raw hidden-state BITS in the cache (sorted by qid): independent of torch.save format."""
    h = hashlib.sha256()
    for qid in sorted(entries):
        hid, ini = entries[qid]
        h.update(qid.encode())
        h.update(int(ini).to_bytes(4, "little"))
        h.update(hid.contiguous().view(__import__("torch").int16).numpy().tobytes())
    return h.hexdigest()


def encode_questions_cpu(selected: list[dict], cache: Path, threads: int) -> dict:
    """Layer-12 hidden states for questions (``Query: {q}`` template) using CPU backbone; resumable cache."""
    import torch
    from transformers import AutoTokenizer

    import cr
    from cr.model.backbone import Backbone
    from cr.train import data as D

    torch.set_num_threads(threads)
    assert not torch.cuda.is_available(), "GPU must not be visible"
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    tok = AutoTokenizer.from_pretrained(cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True)
    bb = Backbone.from_copy(
        str(cr.paths.truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt"), device="cpu", attn_impl="sdpa"
    )
    key = {"template": D.QUERY_TEMPLATE, "max_tokens": D.MAX_QUERY_TOKENS}
    legacy_key = {"template": D.QUERY_TEMPLATE, "max_token": D.MAX_QUERY_TOKENS}
    entries, cos_min = {}, None
    if cache.is_file():
        data = torch.load(cache, weights_only=False)
        if data.get("key") == key or data.get("chiave") == legacy_key:
            entries = data.get("entries") if "entries" in data else data["voci"]
            cos_min = data.get("min_cosine_check", data.get("controllo_coseno_min"))

    def encode_one(text: str):
        ids, ini = D.encode_question(tok, text, D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
        with torch.no_grad():
            h = bb.encode(torch.from_numpy(ids.astype(np.int64)).unsqueeze(0))[0].cpu()
        return h, ini

    if cos_min is None and DEV_GPU_CACHE.is_file():  # sanity check: CPU vs dev GPU cache
        gpu_data = torch.load(DEV_GPU_CACHE, weights_only=False)
        gpu = gpu_data.get("entries") if "entries" in gpu_data else gpu_data["voci"]
        cs = []
        for line in DEV_CHECK_PATH.read_text("utf-8").splitlines()[:40]:
            q = json.loads(line)
            if q["qid"] in gpu and len(cs) < 3:
                h, ini = encode_one(q["question"])
                h0, i0 = gpu[q["qid"]]
                cs.append(float(torch.nn.functional.cosine_similarity(h.float()[ini:], h0.float()[i0:], dim=-1).min()))
        cos_min = min(cs) if cs else None
        print("CPU vs GPU cache cosine check (min over", len(cs), "dev questions):", cos_min, flush=True)

    t0, done = time.time(), 0
    for q in selected:
        if q["qid"] in entries:
            continue
        entries[q["qid"]] = encode_one(q["question"])
        done += 1
        if done % 20 == 0:
            torch.save({"key": key, "entries": entries, "min_cosine_check": cos_min}, cache)
            print(f"  {len(entries)}/{len(selected)} questions, {(time.time() - t0) / done:.1f} s each", flush=True)
    data = {
        "key": key,
        "entries": entries,
        "min_cosine_check": cos_min,
        "device": "cpu",
        "note": "layer-12 hidden states encoded on CPU (bf16, sdpa); min_cosine_check vs GPU cache on 3 dev questions",
    }
    torch.save(data, cache)
    return data


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def prepare(args):
    """Eligible docs, corpus, pool, and sampled questions (deterministic)."""
    from cr.train import data as D
    from cr.train import hidden as H

    man = H.read_manifest(args.hidden_dir)
    manifest = man.get("documents") or man.get("documenti", {})
    split = D.document_splits()
    slice_docs = slice_documents()
    roles = document_roles()
    allowed = verify_train_documents(sorted(manifest), split, set(manifest), slice_docs, roles)
    corpus = load_corpus(args.hidden_dir, allowed)
    docs = documents_from_corpus(corpus)
    pool, st_pool = read_pool(
        SOURCES, VALID_PATH, set(allowed), lambda d: docs[d].text, lambda d: docs[d].off
    )
    selected, st_sample = sample_pairs(pool, args.seed, args.n)
    return (
        allowed,
        corpus,
        docs,
        selected,
        {
            "pool": st_pool,
            "sampling": st_sample,
            "slice_in_train": sorted(slice_docs & set(allowed)),
            "allowed_doc_roles": dict(Counter(roles[d] for d in allowed)),
        },
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n", type=int, default=N_QUESTIONS)
    p.add_argument("--hidden-dir", type=Path, default=HIDDEN_DIR)
    p.add_argument("--out", type=Path, default=OUTPUT_PATH)
    p.add_argument("--question-cache", type=Path, default=QUESTION_CACHE)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--encode-only", action="store_true", help="encode questions on CPU and exit")
    p.add_argument("--no-head", action="store_true", help="leave neg_head null (skip question encoding)")
    p.add_argument("--force", action="store_true", help="overwrite an already frozen output file")
    a = p.parse_args(argv)
    meta_p = a.out.with_name(a.out.stem + ".meta.json")
    if not a.encode_only and (a.out.exists() or meta_p.exists()) and not a.force:
        print(f"{a.out} already exists (frozen): pass --force to overwrite", file=sys.stderr)
        return 1
    priority = low_priority()
    print("process priority (observed):", priority, "| threads:", a.threads, flush=True)
    import torch

    assert not torch.cuda.is_available(), "GPU is visible: this script is CPU-only"
    torch.set_num_threads(a.threads)

    t0 = time.time()
    allowed, corpus, docs, selected, info = prepare(a)
    print(f"{len(allowed)} training docs, {len(selected)} sampled questions ({time.time() - t0:.0f} s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    if a.encode_only:
        encode_questions_cpu(selected, a.question_cache, a.threads)
        print("question cache:", a.question_cache)
        return 0

    # ---- BM25 over the full training corpus
    t1 = time.time()
    bm = DocumentBM25(corpus)
    print(f"BM25 index: {len(bm.index.pieces)} pieces ({time.time() - t1:.0f} s)", flush=True)
    doc_index = {d: i for i, d in enumerate(corpus.doc_ids)}

    def bm25_fn(q, doc):
        base = doc.base
        lang = q.get("lang") or q["lingua"]
        return [(x - base, y - base) for x, y, _ in bm.rank(q["question"], lang, doc_index[q["doc_id"]])]

    # ---- head
    meta_head: dict = {"computed": False}
    head_fn = None
    missing_cache = 0
    if not a.no_head and a.question_cache.is_file():
        data = torch.load(a.question_cache, weights_only=False)
        entries = data.get("entries") if "entries" in data else data["voci"]
        head_cpu = CPUHead(a.checkpoint, a.hidden_dir)

        def head_fn(q, doc):
            # Single pass per question: 400 peaks (gold covers at most 1-2)
            if q["qid"] not in entries:
                return []
            h, ini = entries[q["qid"]]
            return [(x, y) for x, y, _ in head_cpu.peaks(doc, h, ini, 400)]

        missing_cache = sum(1 for q in selected if q["qid"] not in entries)
        meta_head = {
            "computed": True,
            "device": "cpu",
            "checkpoint": str(a.checkpoint.relative_to(ROOT)),
            "sha256_checkpoint": sha256_file(a.checkpoint),
            "questions_missing_from_cache": missing_cache,
            "question_cache": str(a.question_cache.relative_to(ROOT)),
            "sha256_question_cache_bits": cache_sha(entries),
            "min_cosine_check_cpu_vs_gpu": data.get("min_cosine_check", data.get("controllo_coseno_min")),
            "keys": "fp16 matching compute_keys; smoothing 15; NMS radius 48; 96-token windows; 400 peaks; no prior (constant within doc)",
        }
    else:
        meta_head = {
            "computed": False,
            "reason": "--no-head" if a.no_head else f"question cache missing ({a.question_cache})",
            "how_to_complete": "run with --encode-only (CPU, resumable) and rerun without --no-head and with --force",
        }

    rows, st_rows = build_rows(selected, docs, allowed, a.seed, bm25_fn=bm25_fn, head_fn=head_fn)
    file_bytes = serialize(rows)
    a.out.write_bytes(file_bytes)
    sha = sha256_file(a.out)
    by_tl = Counter(f"{r['type']}|{r['lang']}" for r in rows)
    ov_list = [r["lexical_overlap"] for r in rows]
    meta = {
        "version": VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": a.seed,
        "sha256_pairs_jsonl": sha,
        "n_rows": len(rows),
        "n_distinct_docs": len({r["doc_id"] for r in rows}),
        "params": {
            "target_n": a.n,
            "window_tokens": WINDOW,
            "nms_radius": NMS_RADIUS,
            "smoothing": SMOOTHING,
            "min_answer_chars_for_negative_filter": MIN_ANSWER_CHARS,
            "max_excluded_share_random_windows": MAX_EXCLUDED_SHARE,
            "question_sources": [str(s.relative_to(ROOT)) for s in SOURCES],
            "valid_path": str(VALID_PATH.relative_to(ROOT)),
            "hidden_dir": str(a.hidden_dir.relative_to(ROOT)),
            "bm25": "E.BM25Index over E.block_pieces of the training corpus (348 docs), per-question language index",
        },
        "counts_by_type_lang": dict(sorted(by_tl.items())),
        "counts_by_type": dict(sorted(Counter(r["type"] for r in rows).items())),
        "counts_by_lang": dict(sorted(Counter(r["lang"] for r in rows).items())),
        "null_negatives": st_rows["nulls"],
        "null_negatives_by_type": {
            n: dict(sorted(Counter(r["type"] for r in rows if r[n] is None).items())) for n in NEGATIVES
        },
        "window_lexical_overlap": {
            "mean": round(float(np.mean(ov_list)), 4),
            "share_le_0.25": round(float(np.mean([s <= 0.25 for s in ov_list])), 4),
            "share_eq_0": round(float(np.mean([s == 0 for s in ov_list])), 4),
        },
        "drops_and_stats": {**info, **{k: v for k, v in st_rows.items() if k != "nulls"}},
        "head": meta_head,
        "coordinates": (
            "doc = doc_id; a/b = GLOBAL tokens over doc_id-sorted corpus (doc_ids/bounds below), b exclusive: "
            "local token = a - bounds[doc_ids.index(doc)]; c0/c1 = chars in doc text.txt "
            "[offsets[a,0], offsets[b-1,1]); gold_span = answer_char_spans[0] (chars)"
        ),
        "doc_ids": corpus.doc_ids,
        "bounds": [int(x) for x in corpus.bounds],
        "process_priority": priority,
        "torch_threads": a.threads,
        "duration_s": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True) + "\n", "utf-8")
    print(json.dumps({k: meta[k] for k in ("sha256_pairs_jsonl", "n_rows", "counts_by_type_lang", "null_negatives")}, indent=1))
    print("file:", a.out)
    return 0


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CLI process builds pairs on CPU only.
    raise SystemExit(main())
