"""In-context QRRetriever baseline: project ceiling (M1-S4-T4, M1-S5-T1, QRHead PREREG gate C).

The document (in 32K windows with 4K overlap, matching production ``window_plan``)
is processed ONCE per window with a prefix cache (:func:`cr.model.attention.build_prefix`);
then, for each question on the document, query rows (``Query: {q}`` template) are
evaluated against the cache to extract attention from selected heads over window tokens.
The null query ``N/A`` is computed once per window and shared across questions.
Per-token score:

* PRIMARY: sum across heads of RAW ICR mass ``max(0, mean_q - mean_null)`` (unnormalized:
  windows are independent streams, and per-window renormalization would erase evidence
  differences across windows);
* SECONDARY: sum across heads of per-head, per-window renormalized ICR distribution.

Each token keeps the score from the window that owns it (``[keep_from, end)``, matching
production w32k hidden states). Followed by smoothing (per-document moving average over
valid tokens), non-max-suppressed peaks, and 96-token windows (same functions as production).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

__all__ = ["ConfigQR", "QRRetriever", "QRTimings", "pick_windows_radius", "localize"]


@dataclass
class ConfigQR:
    window: int = 32768
    overlap: int = 4096
    block: int = 8192
    smoothing: int = 15
    nms_radius: int = 48
    width: int = 96
    n_peaks: int = 300
    min_mass: float = 1e-3


def pick_windows_radius(sm, bounds: np.ndarray, window: int, radius: int, n_max: int):
    """Matches ``scripts/dump_candidates.py::pick_windows_radius`` (local copy: library does not import scripts).

    After each peak ``p``, tokens with ``|t - p| < radius`` in the same document are
    suppressed; the returned window has width ``window`` centered on ``p`` and clamped
    inside the document.
    """
    import math
    from bisect import bisect_right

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
        sm[max(p - radius + 1, s) : min(p + radius, e)] = -math.inf
    return out


@dataclass
class QRTimings:
    n_prefill_tokens: int = 0
    prefill_s: float = 0.0
    n_nulls: int = 0
    null_s: float = 0.0
    n_window_questions: int = 0  # (question, window) pairs
    continuations_s: float = 0.0
    n_questions: int = 0
    peaks_s: float = 0.0
    log: list = field(default_factory=list)

    def add(self, other: QRTimings) -> None:
        for k in (
            "n_prefill_tokens",
            "prefill_s",
            "n_nulls",
            "null_s",
            "n_window_questions",
            "continuations_s",
            "n_questions",
            "peaks_s",
        ):
            setattr(self, k, getattr(self, k) + getattr(other, k))


class QRRetriever:
    def __init__(self, bb, tokenizer, heads, cfg: ConfigQR | None = None, *, pick_windows=None):
        self.bb = bb
        self.tok = tokenizer
        self.heads = [tuple(h) for h in heads]
        self.cfg = cfg or ConfigQR()
        self.pick_windows = pick_windows or pick_windows_radius

    # ------------------------------------------------------------------ per-token scores

    def document_scores(self, ids, questions: list[str]):
        """``(primary [nq, n], secondary [nq, n], timings)`` on GPU for ``questions`` on ``ids``.

        ``ids``: document tokens (backbone tokenization, without special tokens).
        """
        import torch

        from cr.model.attention import build_prefix
        from cr.teacher.icr import NULL_QUERY, icr_calibrate
        from cr.train import data as D
        from cr.train.hidden import window_plan

        c = self.cfg
        dev = next(self.bb.model.parameters()).device
        ids = torch.as_tensor(np.asarray(ids)).to(torch.long)
        n = int(ids.shape[0])
        enc = [D.encode_question(self.tok, q, D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS) for q in questions]
        nul_ids, nul_start = D.encode_question(self.tok, NULL_QUERY, D.QUERY_TEMPLATE, D.MAX_QUERY_TOKENS)
        prim = torch.zeros((len(questions), n), dtype=torch.float32, device=dev)
        sec = torch.zeros_like(prim)
        t = QRTimings(n_questions=len(questions))
        for start, end, keep_from in window_plan(n, c.window, c.overlap):
            pf = build_prefix(self.bb, ids[start:end], block=c.block)
            t.n_prefill_tokens += end - start
            t.prefill_s += pf.seconds
            s0 = pf.continuation_seconds
            an = pf.continue_with(nul_ids, self.heads)[:, nul_start:, :].mean(1)
            t.n_nulls += 1
            t.null_s += pf.continuation_seconds - s0
            s1 = pf.continuation_seconds
            k0 = keep_from - start
            for i, (q_ids, q_start) in enumerate(enc):
                aq = pf.continue_with(q_ids, self.heads)[:, q_start:, :].mean(1)
                cal, diag = icr_calibrate(aq, an, min_mass=c.min_mass)
                prim[i, keep_from:end] = diag["raw"][:, k0:].sum(0)
                sec[i, keep_from:end] = cal[:, k0:].sum(0)
                t.n_window_questions += 1
                del aq, cal, diag
            t.continuations_s += pf.continuation_seconds - s1
            del pf, an
        return prim, sec, t

    # ------------------------------------------------------------------ scores to windows

    def windows(self, score, excluded=None):
        """Smoothing + peaks: ``[(0, a, b, value)]`` in document tokens, descending score."""
        import torch

        from cr.train import fast_eval as E

        c = self.cfg
        n = int(score.shape[0])
        dev = score.device
        bounds = np.array([0, n], dtype=np.int64)
        valid = torch.ones(n, dtype=torch.bool, device=dev)
        if excluded is not None:
            valid = torch.from_numpy(~np.asarray(excluded)).to(dev)
        lo, hi = E.smoothing_indices(bounds, c.smoothing, dev)
        sm = E.smooth_scores(score, valid, lo, hi)
        return self.pick_windows(sm, bounds, c.width, c.nms_radius, c.n_peaks)

    def localize(self, ids, question: str, budget_tokens: int = 2048, *, excluded=None):
        """Intervals ``(0, a, b)`` (document tokens) returned within ``budget_tokens``."""
        from cr.train import fast_eval as E

        prim, _, _ = self.document_scores(ids, [question])
        t0 = time.perf_counter()
        f = self.windows(prim[0], excluded)
        self._last_peaks_s = time.perf_counter() - t0
        return E.apply_budget(f, budget_tokens)


def localize(ids, question: str, budget_tokens: int = 2048, *, retriever: QRRetriever, excluded=None):
    """Document + question in the same context; per-token QRHead score (docs/01 contract)."""
    return retriever.localize(ids, question, budget_tokens, excluded=excluded)
