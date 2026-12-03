"""Fast indexer evaluation on the synthetic dev set (M3-S10-T4).

Corpus = the 51 ``dev-p2r1`` dev documents with L = 12 hidden states already on disk
(``scripts/hidden_dev.py``, format in ``cr.train.hidden``). For each checkpoint:

1. keys are recomputed from the head (``head.keys``) across all tokens in chunks and
   kept in VRAM (fp16);
2. for each question, the question-only hidden states (``"Query: {q}"``, encoded ONCE by
   the backbone and cached: head-independent) produce ``q, w`` via ``head.queries``;
   template tokens are excluded from scoring; every corpus token is scored in chunks
   with ``head.score(q, w, k)``;
3. box smoothing (15) PER DOCUMENT, never crossing boundaries; excluded tokens
   (``[[page N]]`` / ``[[pagina N]]`` lines and blank lines) do not contribute to the
   average and cannot be selected as peaks;
4. non-maximum suppression peaks (greedy, radius ``window - 1``), yielding one 96-token
   window per peak (clamped inside the document), ordered by score;
5. budget (default 2048): windows are walked in order, already-returned tokens are not
   counted twice, the final unit is truncated (docs/04); ~21 windows;
6. coverage = fraction of gold span characters (``answer_char_spans[0]``; table header
   ``[1]`` is tracked separately) covered by returned tokens; binary recall = coverage >= 50%.

Baselines: BM25 over layout blocks (~96-token chunks, same ``bm25s`` tokenization as
``cr.eval.difficulty``, same budget and metric) and a random-weight head (fixed seed,
floor). Paired bootstrap (``cr.eval.bootstrap``) with margin 0.03 (+/-3 pts, provisional).

The head is accessed solely through ``keys(h)``, ``queries(h)``, and ``score(q, w, k)`` (docs/01).
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import time
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from cr.train import data as D
from cr.train import hidden as H

BUDGET = 2048
SMOOTHING = 15
WINDOW = 96
EXTRA_BUDGETS = (1024, 4096)
COVERAGE_THRESHOLD = 0.5
MARGIN = 0.03  # +/-3 points (configs/eval.yaml bootstrap.margin_points = 3.0), provisional
RANDOM_SEED = 0


def _budget_name(b: int) -> str:
    return f"{b // 1024}K" if b % 1024 == 0 else str(b)


# ---------------------------------------------------------------------------
# Dev corpus (metadata; hidden states stay on disk)
# ---------------------------------------------------------------------------


@dataclass
class DevCorpus:
    hidden_dir: Path
    doc_ids: list[str]
    bounds: np.ndarray  # int64 [n_docs + 1]: global document boundaries
    offsets: list[np.ndarray]  # per document, int32 [N, 2] (char spans)
    excluded: np.ndarray  # bool [N_tot]
    texts: dict[str, str]

    @property
    def n_tokens(self) -> int:
        return int(self.bounds[-1])

    def doc_index(self, global_token: int) -> int:
        return int(bisect_right(self.bounds.tolist(), global_token) - 1)

    @classmethod
    def load(
        cls,
        hidden_dir: str | Path,
        doc_ids: list[str],
        extracted: str | Path | None = None,
        *,
        verify_manifest: bool = True,
    ) -> DevCorpus:
        hidden_dir = Path(hidden_dir)
        manifest_raw = H.read_manifest(hidden_dir)
        manifest = manifest_raw.get("documents") or manifest_raw.get("documenti", {})
        offsets, excluded, texts, n = [], [], {}, [0]
        for d in doc_ids:
            text = D.read_text(d, extracted)
            off = H.read_offsets(hidden_dir, d)
            entry = manifest.get(d)
            if verify_manifest and entry:
                expected_sha = entry.get("sha256_text") or entry.get("sha256_testo")
                if expected_sha != D.sha256_text(text):
                    raise ValueError(f"{d}: text.txt changed after hidden states were computed")
                expected_tokens = (
                    entry["n_tokens"] if "n_tokens" in entry else entry.get("n_token")
                )
                if expected_tokens != len(off):
                    raise ValueError(f"{d}: manifest n_tokens != offsets length")
            h = H.read_hidden(hidden_dir, d)
            if h.shape[0] != len(off):
                raise ValueError(f"{d}: hidden {h.shape[0]} tokens, offsets {len(off)}")
            offsets.append(off)
            excluded.append(D.excluded_token_mask(text, off))
            texts[d] = text
            n.append(n[-1] + len(off))
        return cls(
            hidden_dir,
            list(doc_ids),
            np.asarray(n, dtype=np.int64),
            offsets,
            np.concatenate(excluded) if excluded else np.zeros(0, bool),
            texts,
        )


# ---------------------------------------------------------------------------
# Questions: question-only hidden states (computed once, cached)
# ---------------------------------------------------------------------------


def _read_question_cache(cache, template: str, max_tokens: int) -> dict[str, tuple]:
    import torch

    if cache is None or not Path(cache).is_file():
        return {}
    data = torch.load(cache, weights_only=False)
    if data.get("key") == {"template": template, "max_tokens": max_tokens}:
        return data.get("entries", {})
    if data.get("chiave") == {"template": template, "max_token": max_tokens}:
        return data.get("voci", {})
    return {}


def cached_questions(
    cache, questions: list[dict], template: str = D.QUERY_TEMPLATE, max_tokens: int = 64
) -> dict[str, tuple] | None:
    """Cached question hidden states, or ``None`` if any question is missing."""
    entries = _read_question_cache(cache, template, max_tokens)
    if all(q["qid"] in entries for q in questions):
        return {q["qid"]: entries[q["qid"]] for q in questions}
    return None


def encode_dev_questions(
    backbone,
    tokenizer,
    questions: list[dict],
    *,
    template: str = D.QUERY_TEMPLATE,
    max_tokens: int = D.MAX_QUERY_TOKENS,
    cache: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, tuple]:
    """``{qid: (hidden bf16 [n, H] CPU, start)}`` cached to ``cache`` (a torch file).

    Questions are encoded standalone (no document) with the template: the backbone is
    independent of the head, so this runs once across all checkpoints.
    """
    import torch

    entries = _read_question_cache(cache, template, max_tokens)
    missing = [q for q in questions if q["qid"] not in entries]
    for q in missing:
        ids, start = D.encode_question(tokenizer, q["question"], template, max_tokens)
        x = torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(device)
        h = backbone.encode(x)[0].cpu()
        entries[q["qid"]] = (h, start)
    if cache is not None and missing:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"key": {"template": template, "max_tokens": max_tokens}, "entries": entries},
            cache,
        )
    return {q["qid"]: entries[q["qid"]] for q in questions}


# ---------------------------------------------------------------------------
# Keys, scores, smoothing, peaks, budget (pure, unit-tested functions)
# ---------------------------------------------------------------------------


def _param_dtype(head):
    import torch

    try:
        return next(iter(head.parameters())).dtype
    except (AttributeError, StopIteration):
        return torch.float32


def compute_keys(head, corpus: DevCorpus, device, *, block: int = 16384):
    """Keys for all corpus tokens ``[N_tot, d_I]`` fp16 on device (hidden states read from disk)."""
    import torch

    dt = _param_dtype(head)
    parts = []
    with torch.no_grad():
        for d in corpus.doc_ids:
            h = H.read_hidden(corpus.hidden_dir, d)
            for i in range(0, h.shape[0], block):
                x = H.to_torch_bf16(h[i : i + block], device).to(dt)
                parts.append(head.keys(x).to(torch.float16))
    return torch.cat(parts) if parts else torch.zeros(0, 0, dtype=torch.float16, device=device)


def token_scores(head, q, w, keys, *, block: int = 131072):
    """``head.score(q, w, k)`` across all tokens in chunks: ``[N_tot]`` fp32."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, keys.shape[0], block):
            out.append(head.score(q, w, keys[i : i + block].float()).float())
    return torch.cat(out)


def smoothing_indices(bounds: np.ndarray, width: int, device):
    """Inclusive ``(lo, hi)`` per token: window of ``width`` clipped to the document."""
    import torch

    n = int(bounds[-1])
    idx = np.arange(n, dtype=np.int64)
    doc = np.searchsorted(bounds[1:], idx, side="right")
    s, e = bounds[doc], bounds[doc + 1]
    r = width // 2
    lo = np.maximum(idx - r, s)
    hi = np.minimum(idx + (width - 1 - r), e - 1)
    return torch.from_numpy(lo).to(device), torch.from_numpy(hi).to(device)


def smooth_scores(scores, valid, lo, hi):
    """Per-document moving average over valid tokens only; excluded -> ``-inf`` (never peaks).

    ``valid`` bool [N]; ``lo``/``hi`` from :func:`smoothing_indices` (clamped at edges,
    never crossing documents). A valid token with no valid neighbors keeps its own score.
    """
    import torch

    x = torch.where(valid, scores, torch.zeros_like(scores)).double()
    z = torch.zeros(1, dtype=torch.float64, device=x.device)
    csum = torch.cat([z, torch.cumsum(x, 0)])
    vcum = torch.cat([z, torch.cumsum(valid.double(), 0)])
    num = csum[hi + 1] - csum[lo]
    den = (vcum[hi + 1] - vcum[lo]).clamp(min=1.0)
    sm = (num / den).float()
    return torch.where(valid, sm, torch.full_like(sm, -math.inf))


def pick_windows(sm, bounds: np.ndarray, window: int, n_max: int):
    """Non-maximum suppression peaks: ``[(doc, a, b, score)]`` by descending score.

    After each peak ``p``, tokens with ``|t - p| < window`` inside the same document are
    suppressed. Each window is centered on ``p`` and pushed inside the document
    (documents shorter than ``window`` return the whole document). Operates on a copy of ``sm``.
    """
    import torch

    sm = sm.clone()
    lim = bounds.tolist()
    out = []
    for _ in range(n_max):
        p = int(torch.argmax(sm))
        v = float(sm[p])
        if v == -math.inf:
            break
        d = bisect_right(lim, p) - 1
        s, e = lim[d], lim[d + 1]
        a = min(max(p - window // 2, s), max(s, e - window))
        out.append((d, a, min(a + window, e), v))
        sm[max(p - window + 1, s) : min(p + window, e)] = -math.inf
    return out


def _subtract(a: int, b: int, taken: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Portions of ``[a, b)`` not covered by already-returned intervals."""
    parts = [(a, b)]
    for x, y in taken:
        updated = []
        for p, q in parts:
            if y <= p or x >= q:
                updated.append((p, q))
                continue
            if p < x:
                updated.append((p, x))
            if y < q:
                updated.append((y, q))
        parts = updated
    return parts


def apply_budget(windows, budget: int) -> list[tuple[int, int, int]]:
    """Intervals ``(doc, a, b)`` returned within ``budget`` tokens (docs/04 rules).

    Already-returned tokens are not counted twice; the final unit is truncated to ``budget``
    (a whole non-overlapping window is trimmed symmetrically around its center).
    """
    used = 0
    per_doc: dict[int, list[tuple[int, int]]] = {}
    out: list[tuple[int, int, int]] = []
    for d, a, b, *_ in windows:
        taken = per_doc.setdefault(d, [])
        new_parts = _subtract(a, b, taken)
        for x, y in new_parts:
            rem = budget - used
            if rem <= 0:
                return out
            if y - x > rem:
                if len(new_parts) == 1 and (x, y) == (a, b):
                    x = min(max(a, (a + b) // 2 - rem // 2), b - rem)
                y = x + rem
            taken.append((x, y))
            out.append((d, x, y))
            used += y - x
        if used >= budget:
            break
    return out


def gold_coverage(
    intervals: list[tuple[int, int, int]],
    corpus: DevCorpus,
    gold_doc: int,
    char_spans: list[tuple[int, int]],
) -> float:
    """Fraction of ``char_spans`` characters covered by returned tokens (same doc)."""
    s = int(corpus.bounds[gold_doc])
    off = corpus.offsets[gold_doc]
    chars = _merge_intervals(
        (int(off[a - s, 0]), int(off[b - s - 1, 1])) for d, a, b in intervals if d == gold_doc
    )
    char_spans = _merge_intervals(char_spans)
    total = sum(max(0, y - x) for x, y in char_spans)
    if total == 0:
        return 0.0
    covered = 0
    for x, y in char_spans:
        for p, q in chars:
            covered += max(0, min(y, q) - max(x, p))
    return covered / total


def _merge_intervals(intervals):
    merged = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def token_span_coverages(intervals, corpus, gold_doc, char_spans):
    """Per-span coverage over Qwen document tokens (docs/04)."""
    base = int(corpus.bounds[gold_doc])
    returned = _merge_intervals((a - base, b - base) for d, a, b in intervals if d == gold_doc)
    coverages = []
    for a, b in char_spans:
        span = D.span_to_tokens(corpus.offsets[gold_doc], a, b)
        if span is None:
            coverages.append(0.0)
            continue
        x, y = span
        covered = sum(max(0, min(y, q) - max(x, p)) for p, q in returned)
        coverages.append(covered / (y - x))
    return coverages


def _metrics_row(windows, corpus: DevCorpus, q: dict, budgets: list[int], budget: int) -> dict:
    gold_doc = corpus.doc_ids.index(q["doc_id"])
    spans = [tuple(s) for s in q["answer_char_spans"]]
    data = [spans[0]]
    r: dict = {}
    for b in budgets:
        iv = apply_budget(windows, b)
        cov = gold_coverage(iv, corpus, gold_doc, data)
        name = _budget_name(b)
        r[f"coverage@{name}"] = cov
        r[f"recall@{name}"] = float(cov >= COVERAGE_THRESHOLD)
        per_span = token_span_coverages(iv, corpus, gold_doc, spans)
        r[f"recall_token_first@{name}"] = float(per_span[0] >= COVERAGE_THRESHOLD)
        r[f"recall_token_every_span@{name}"] = float(min(per_span) >= COVERAGE_THRESHOLD)
        if b == budget:
            r["coverage"] = cov
            r["recall"] = r[f"recall@{name}"]
            r["coverage_with_header"] = gold_coverage(iv, corpus, gold_doc, spans)
            r["n_returned_tokens"] = int(sum(y - x for _, x, y in iv))
    rank = None
    for i, (d, a, b, *_) in enumerate(windows, 1):
        if gold_coverage([(d, a, b)], corpus, gold_doc, data) > 0:
            rank = i
            break
    r["gold_rank"] = rank
    r["n_windows"] = len(windows)
    return r


def _base(q: dict, system: str) -> dict:
    return {
        "qid": q["qid"],
        "system": system,
        "doc_id": q["doc_id"],
        "type": q["type"],
        "language": q.get("language") or q.get("lingua"),
    }


# ---------------------------------------------------------------------------
# Head evaluation
# ---------------------------------------------------------------------------


def evaluate(
    head,
    hidden_dir: str | Path,
    dev_questions: list[dict],
    *,
    question_hidden: dict | None = None,
    backbone=None,
    tokenizer=None,
    budget: int = BUDGET,
    smoothing: int = SMOOTHING,
    window: int = WINDOW,
    extra_budgets: tuple[int, ...] = EXTRA_BUDGETS,
    system: str = "head",
    device: str | None = None,
    token_block: int = 131072,
    corpus: DevCorpus | None = None,
    extracted: str | Path | None = None,
    template: str = D.QUERY_TEMPLATE,
    max_question_tokens: int = D.MAX_QUERY_TOKENS,
) -> list[dict]:
    """One metrics row per question (``per_question.jsonl``) for ``head`` on the dev corpus.

    ``question_hidden`` = ``{qid: (hidden [n, H], start)}`` (from :func:`encode_dev_questions`);
    if absent, encoded via ``backbone``/``tokenizer`` (cached at ``hidden_dir/questions.pt``).
    Template tokens (``< start``) are excluded from scoring.
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    doc_ids = sorted({q["doc_id"] for q in dev_questions})
    if corpus is None:
        corpus = DevCorpus.load(hidden_dir, doc_ids, extracted)
    missing = set(doc_ids) - set(corpus.doc_ids)
    if missing:
        raise KeyError(f"documents not in corpus: {sorted(missing)[:3]}")
    if question_hidden is None:
        if backbone is None or tokenizer is None:
            raise ValueError("need question_hidden or both backbone and tokenizer")
        cache_path = Path(hidden_dir) / "questions.pt"
        if not cache_path.is_file() and (Path(hidden_dir) / "domande.pt").is_file():
            cache_path = Path(hidden_dir) / "domande.pt"
        question_hidden = encode_dev_questions(
            backbone,
            tokenizer,
            dev_questions,
            template=template,
            max_tokens=max_question_tokens,
            cache=cache_path,
            device=device,
        )
    if hasattr(head, "eval"):
        head.eval()
    dt = _param_dtype(head)
    t0 = time.perf_counter()
    keys = compute_keys(head, corpus, device)
    t_keys = time.perf_counter() - t0
    valid = torch.from_numpy(~corpus.excluded).to(device)
    lo, hi = smoothing_indices(corpus.bounds, smoothing, device)
    budgets = sorted({budget, *extra_budgets})
    n_max = math.ceil(max(budgets) / window) + 2

    rows = []
    with torch.no_grad():
        for q in dev_questions:
            t1 = time.perf_counter()
            hq, start = question_hidden[q["qid"]]
            qq, ww = head.queries(hq.to(device).to(dt))
            qq, ww = qq[start:].float(), ww[start:].float()
            sc = token_scores(head, qq, ww, keys, block=token_block)
            sm = smooth_scores(sc, valid, lo, hi)
            win = pick_windows(sm, corpus.bounds, window, n_max)
            r = _base(q, system)
            r.update(_metrics_row(win, corpus, q, budgets, budget))
            r["latency_ms"] = round((time.perf_counter() - t1) * 1000, 1)
            r["n_query_vectors"] = int(qq.shape[0])
            rows.append(r)
    if rows:
        rows[0]["corpus_key_seconds"] = round(t_keys, 2)
    return rows


def random_head(head, seed: int = RANDOM_SEED):
    """Copy of ``head`` with projection parameters (>= 2D) randomly re-initialized.

    Evaluation floor. Uses ``nn.Linear`` initialization (Kaiming uniform) with fixed seed;
    norm weights and biases are untouched.
    """
    import torch

    h = copy.deepcopy(head)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for p in h.parameters():
            if p.ndim >= 2:
                torch.nn.init.kaiming_uniform_(p, a=math.sqrt(5))
    if hasattr(h, "eval"):
        h.eval()
    return h


# ---------------------------------------------------------------------------
# BM25 over blocks
# ---------------------------------------------------------------------------


def block_pieces(
    corpus: DevCorpus, extracted: str | Path | None = None, piece_tokens: int = WINDOW
) -> list[tuple[int, int, int]]:
    """``[(doc, a, b)]`` global tokens: text layout blocks split into ~``piece_tokens`` chunks.

    A longer block is split into ``ceil(n / piece_tokens)`` roughly equal parts; a shorter one
    stays whole (costing its actual tokens against the budget). Blocks without text
    (``char_start == -1``: figures and table containers) are skipped.
    """
    import pyarrow.parquet as pq

    out: list[tuple[int, int, int]] = []
    for di, d in enumerate(corpus.doc_ids):
        tab = pq.read_table(
            D.extracted_dir(extracted) / d / "blocks.parquet",
            columns=["char_start", "char_end"],
        ).to_pydict()
        off = corpus.offsets[di]
        base = int(corpus.bounds[di])
        for cs, ce in sorted(zip(tab["char_start"], tab["char_end"], strict=True)):
            if cs < 0 or ce <= cs:
                continue
            sp = D.span_to_tokens(off, cs, ce)
            if sp is None:
                continue
            i, j = sp
            k = max(1, math.ceil((j - i) / piece_tokens))
            for m in range(k):
                a = i + round(m * (j - i) / k)
                b = i + round((m + 1) * (j - i) / k)
                if b > a:
                    out.append((di, base + a, base + b))
    return out


class BM25Index:
    """BM25 over block pieces, one index per language (stemmer and stopwords matching ``difficulty``)."""

    def __init__(
        self, corpus: DevCorpus, pieces: list[tuple[int, int, int]], languages=("it", "en")
    ):
        from cr.eval import difficulty as Dif

        self.corpus = corpus
        self.pieces = pieces
        per_doc: dict[str, tuple[str, list[tuple[int, int]]]] = {
            d: (corpus.texts[d], []) for d in corpus.doc_ids
        }
        for di, a, b in pieces:
            s = int(corpus.bounds[di])
            off = corpus.offsets[di]
            per_doc[corpus.doc_ids[di]][1].append((int(off[a - s, 0]), int(off[b - s - 1, 1])))
        # WindowIndex packs windows doc-by-doc in dict order:
        # piece order must match (pieces are already ordered by increasing doc index)
        self.order = sorted(range(len(pieces)), key=lambda i: (pieces[i][0], i))
        self.indices = {lg: Dif.WindowIndex.build(per_doc, lg) for lg in languages}

    def windows(self, question: str, language: str, n_max: int):
        """``[(doc, a, b, score)]`` of pieces with score > 0, sorted, at most ``n_max``."""
        sc = self.indices[language].scores(question)
        pos = np.flatnonzero(sc > 0)
        if len(pos) > n_max:
            pos = pos[np.argpartition(-sc[pos], n_max)[:n_max]]
        pos = pos[np.argsort(-sc[pos], kind="stable")]
        out = []
        for i in pos:
            di, a, b = self.pieces[self.order[i]]
            out.append((di, a, b, float(sc[i])))
        return out


def evaluate_bm25(
    corpus: DevCorpus,
    dev_questions: list[dict],
    *,
    extracted: str | Path | None = None,
    budget: int = BUDGET,
    extra_budgets: tuple[int, ...] = EXTRA_BUDGETS,
    piece_tokens: int = WINDOW,
    system: str = "bm25_blocks",
    index: BM25Index | None = None,
) -> list[dict]:
    """BM25 over layout blocks (~96-token pieces), same budget and metric as the head."""
    if index is None:
        index = BM25Index(corpus, block_pieces(corpus, extracted, piece_tokens))
    budgets = sorted({budget, *extra_budgets})
    n_max = max(budgets) + 5  # pieces have >= 1 token: wide cap is sufficient
    rows = []
    for q in dev_questions:
        t1 = time.perf_counter()
        lang = q.get("language") or q.get("lingua")
        win = index.windows(q["question"], lang, n_max)
        r = _base(q, system)
        r.update(_metrics_row(win, corpus, q, budgets, budget))
        r["latency_ms"] = round((time.perf_counter() - t1) * 1000, 1)
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Summary, comparisons, run record
# ---------------------------------------------------------------------------


def _mean(rows: list[dict], key: str) -> float | None:
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def summarize_system(rows: list[dict], budget: int = BUDGET, n_boot: int = 2000) -> dict:
    """Averages by type and language; document-cluster bootstrap CI for recall."""
    from cr.eval.difficulty import cluster_bootstrap

    keys = ["recall", "coverage", "coverage_with_header"] + [
        c
        for c in (rows[0] if rows else {})
        if c.startswith(("recall@", "coverage@", "recall_token_first@", "recall_token_every_span@"))
    ]

    def block(sel: list[dict]) -> dict:
        out = {"n": len(sel)}
        for c in keys:
            out[c] = _mean(sel, c)
        return out

    out = {"budget": budget, **block(rows)}
    if rows:
        lo, hi = cluster_bootstrap(
            [r["recall"] for r in rows], [r["doc_id"] for r in rows], n=n_boot
        )
        out["recall_ci95_docs"] = [lo, hi]
    out["by_type"] = {
        t: block([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})
    }
    out["by_language"] = {
        lg: block([r for r in rows if (r.get("language") or r.get("lingua")) == lg])
        for lg in sorted({str(r.get("language") or r.get("lingua")) for r in rows})
    }
    lat = [r["latency_ms"] for r in rows if "latency_ms" in r]
    if lat:
        out["latency_ms_p50"] = float(np.percentile(lat, 50))
        out["latency_ms_p95"] = float(np.percentile(lat, 95))
    return out


def compare(
    rows_a: list[dict],
    rows_b: list[dict],
    *,
    margin: float = MARGIN,
    n: int = 10_000,
    seed: int = 0,
    keys: tuple[str, ...] = ("recall", "coverage"),
) -> dict:
    """Paired bootstrap ``a - b`` on identical questions (docs/04); ``decide`` with ``margin``."""
    from cr.eval.bootstrap import decide, paired_bootstrap

    pa = {r["qid"]: r for r in rows_a}
    pb = {r["qid"]: r for r in rows_b}
    qids = sorted(set(pa) & set(pb))
    if set(pa) != set(pb):
        raise ValueError("the two systems do not share the same questions")
    out = {"n": len(qids), "margin": margin}
    for c in keys:
        res = paired_bootstrap(
            np.array([pa[q][c] for q in qids]), np.array([pb[q][c] for q in qids]), n, seed
        )
        out[c] = {
            "difference": res.mean,
            "ci95": [res.lo, res.hi],
            "verdict": decide(res, margin),
        }
    return out


def _git_commit() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
            ).stdout.strip()
            or "no-git"
        )
    except OSError:
        return "no-git"


def write_run(
    name: str,
    rows_by_system: dict[str, list[dict]],
    summary: dict,
    config: dict,
    *,
    runs_dir: str | Path | None = None,
    day: str | None = None,
    meta: dict | None = None,
) -> Path:
    """``runs/<YYYY-MM-DD>-<name>/``: config.yaml, meta.json, per_question.jsonl, summary.json."""
    import yaml

    if runs_dir is None:
        from cr.paths import runs_dir as default_runs_dir

        runs_dir = default_runs_dir()
    folder = Path(runs_dir) / f"{day or date.today().isoformat()}-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), "utf-8"
    )
    info = {"name": name, "commit": _git_commit(), **(meta or {})}
    (folder / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    with (folder / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for rows in rows_by_system.values():
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), "utf-8"
    )
    return folder


def eval_checkpoint(
    head,
    hidden_dir: str | Path,
    dev_questions: list[dict],
    name: str,
    *,
    question_hidden: dict | None = None,
    backbone=None,
    tokenizer=None,
    extracted: str | Path | None = None,
    with_bm25: bool = True,
    with_random: bool = True,
    rand_head=None,
    random_seed: int = RANDOM_SEED,
    budget: int = BUDGET,
    smoothing: int = SMOOTHING,
    window: int = WINDOW,
    margin: float = MARGIN,
    runs_dir: str | Path | None = None,
    device: str | None = None,
    reuse_rows: dict[str, list[dict]] | None = None,
    write: bool = True,
    day: str | None = None,
) -> dict:
    """Head (+ BM25 + random head) -> ``per_question.jsonl`` and ``summary.json`` for the run.

    ``reuse_rows``: precomputed rows for systems that do not vary across checkpoints
    (``bm25_blocks``, ``random``), to avoid recomputing BM25 on every checkpoint.
    Returns ``{"rows": {...}, "summary": {...}, "run_dir": Path | None}``.
    """
    t0 = time.perf_counter()
    doc_ids = sorted({q["doc_id"] for q in dev_questions})
    corpus = DevCorpus.load(hidden_dir, doc_ids, extracted)
    common = dict(
        question_hidden=question_hidden,
        backbone=backbone,
        tokenizer=tokenizer,
        budget=budget,
        smoothing=smoothing,
        window=window,
        device=device,
        corpus=corpus,
        extracted=extracted,
    )
    rows: dict[str, list[dict]] = {
        "head": evaluate(head, hidden_dir, dev_questions, system="head", **common)
    }
    reuse = reuse_rows or {}
    if with_random:
        rows["random"] = reuse.get("random") or evaluate(
            rand_head if rand_head is not None else random_head(head, random_seed),
            hidden_dir,
            dev_questions,
            system="random",
            **common,
        )
    if with_bm25:
        rows["bm25_blocks"] = reuse.get("bm25_blocks") or evaluate_bm25(
            corpus, dev_questions, extracted=extracted, budget=budget
        )
    summary = {
        "budget": budget,
        "smoothing": smoothing,
        "window": window,
        "n_questions": len(dev_questions),
        "n_documents": len(doc_ids),
        "n_corpus_tokens": corpus.n_tokens,
        "systems": {k: summarize_system(v, budget) for k, v in rows.items()},
        "comparisons": {
            f"head_vs_{k}": compare(rows["head"], v, margin=margin)
            for k, v in rows.items()
            if k != "head"
        },
        "margin": margin,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    run_dir = None
    if write:
        run_dir = write_run(
            name,
            rows,
            summary,
            {
                "fast_eval": {
                    "budget": budget,
                    "smoothing": smoothing,
                    "window": window,
                    "coverage_threshold": COVERAGE_THRESHOLD,
                    "margin": margin,
                    "hidden_dir": str(hidden_dir),
                }
            },
            runs_dir=runs_dir,
            day=day,
            meta={"random_seed": random_seed, "device": str(device)},
        )
    return {"rows": rows, "summary": summary, "run_dir": run_dir}


# ---------------------------------------------------------------------------
# CLI: ``python -m cr.train.fast_eval --name ... [--checkpoint ...]``
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Evaluate a checkpoint (or freshly initialized head) on the synthetic dev set.

    Without ``--checkpoint``, uses the initial head weights (seed ``--seed``). The
    checkpoint is a torch file holding the head ``state_dict``, bare or under key ``head``.
    """
    import argparse

    import torch

    import cr
    from cr.paths import ROOT, truncated_dir

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--name", required=True, help="runs/<date>-<name>/")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--hidden-dir", default=str(ROOT / "data" / "hidden" / "qwen3.5-0.8b-L12"))
    p.add_argument(
        "--questions",
        default=str(ROOT / "data/synth/dev-p2r1-2026-11-24/dev-p2r1.v1.jsonl"),
    )
    p.add_argument("--budget", type=int, default=BUDGET)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--no-bm25", action="store_true")
    p.add_argument("--no-random", action="store_true")
    p.add_argument("--copy", default=None, help="truncated backbone copy (for questions)")
    a = p.parse_args(argv)

    from transformers import AutoTokenizer

    from cr.gpu_guard import reject_if_strata_active
    from cr.indexer.head import IndexerHead
    from cr.model.backbone import Backbone

    reject_if_strata_active("fast_eval")
    cfg = cr.config.load(ROOT / "configs", verbose=False)
    questions = D.read_jsonl(a.questions)
    tok = AutoTokenizer.from_pretrained(
        cfg.backbone.model, revision=cfg.backbone.revision, local_files_only=True
    )
    cache_q = Path(a.hidden_dir) / "questions.pt"
    if not cache_q.is_file() and (Path(a.hidden_dir) / "domande.pt").is_file():
        cache_q = Path(a.hidden_dir) / "domande.pt"
    hq = cached_questions(cache_q, questions)
    if hq is None:
        copy_path = a.copy or str(truncated_dir() / "qwen-qwen3-5-0-8b-L12-bfloat16.pt")
        bb = Backbone.from_copy(copy_path, device="cuda", attn_impl="sdpa")
        hq = encode_dev_questions(bb, tok, questions, cache=cache_q)
        del bb
        torch.cuda.empty_cache()
    torch.manual_seed(a.seed)
    head = IndexerHead.from_config(cfg).to("cuda")
    if a.checkpoint:
        st = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
        head.load_state_dict(st.get("head", st) if isinstance(st, dict) else st)
    out = eval_checkpoint(
        head,
        a.hidden_dir,
        questions,
        a.name,
        question_hidden=hq,
        backbone=None,
        tokenizer=tok,
        with_bm25=not a.no_bm25,
        with_random=not a.no_random,
        random_seed=a.seed,
        budget=a.budget,
        device="cuda",
    )
    print(json.dumps(out["summary"]["systems"], ensure_ascii=False, indent=1))
    print(json.dumps(out["summary"]["comparisons"], ensure_ascii=False, indent=1))
    print("record:", out["run_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
