"""Multi-vector reranking at depth K (MaxSim style), pure functions.

Definitions fixed in ``runs/2026-11-27-riordino-multivettore/PREREG.md`` §1 before coding.

Production sums across query vectors ``t`` for EACH corpus token, then takes the max
over the window: ``max_s sum_t g_t(s)``. Here the order is reversed: for each query
vector ``t`` we take the max over window tokens, then sum: ``sum_t max_s g_t(s)``, with
``g_t(s) = sum_j w[t, j] * act(q[t, j] . k[s])`` (weighted sum over heads BEFORE max;
``w`` is linear and signed). With a single query vector (T = 1), both coincide.

Document prior matches production: ``score' = score + lam * sigma * logp(doc)``,
where ``sigma`` is the standard deviation (``ddof = 0``) of ``score`` over the K
candidates for that question. Final order: top K candidates sorted by descending
``score'`` (ties broken by input order, stable sort), followed by windows past K in
their original order.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

K_RRF = 60  # production RRF constant (scripts/diagnose_indexer.py)


def _act(x: Tensor, activation: str) -> Tensor:
    return torch.relu(x) if activation == "relu" else x


def g_per_token(q: Tensor, w: Tensor, k: Tensor, activation: str = "relu") -> Tensor:
    """``g[t, s] = sum_j w[t, j] * act(q[t, j] . k[s])``: ``q`` [T, H, d], ``w`` [T, H], ``k`` [S, d] -> [T, S].

    Summing ``g`` over ``t`` gives the production per-token score (``IndexerHead.score``).
    Query vectors with ``w = 0`` (padding) yield ``g = 0`` for every ``s``.
    """
    q = q.float()
    w = w.float()
    k = k.float()
    t, h, d = q.shape
    a = _act(q.reshape(t * h, d) @ k.T, activation)  # [T*H, S]
    return (a.view(t, h, -1) * w.unsqueeze(-1)).sum(dim=1)


def maxsim_window_scores(
    q: Tensor,
    w: Tensor,
    k_windows: Tensor,
    mask: Tensor | None = None,
    activation: str = "relu",
    block: int = 128,
) -> Tensor:
    """MaxSim score for ``K`` windows: ``k_windows`` [K, S, d] (S = max length, padded).

    ``mask`` [K, S] bool: True for real tokens (padding tokens do not enter the max).
    Returns ``[K]``: ``sum_t max_{s in window} g_t(s)``. Processed in blocks of ``block`` windows.
    """
    n, s, d = k_windows.shape
    out = []
    for i in range(0, n, block):
        kb = k_windows[i : i + block]
        nb = kb.shape[0]
        g = g_per_token(q, w, kb.reshape(nb * s, d), activation).view(q.shape[0], nb, s)
        if mask is not None:
            g = g.masked_fill(~mask[i : i + block].unsqueeze(0), float("-inf"))
        out.append(g.max(dim=2).values.sum(dim=0))
    return torch.cat(out) if out else torch.zeros(0, device=q.device)


def maxsim_single_window_score(
    q: Tensor, w: Tensor, k_window: Tensor, activation: str = "relu"
) -> Tensor:
    """MaxSim score of ONE window ``k_window`` [S, d] (scalar)."""
    return maxsim_window_scores(q, w, k_window.unsqueeze(0), None, activation)[0]


def prior_score(scores: Sequence[float], lp_doc: Sequence[float], lam: float = 0.5) -> np.ndarray:
    """``score + lam * sigma * logp(doc)``, ``sigma`` = std (ddof=0) of ``scores`` (top-K candidates)."""
    p = np.asarray(scores, dtype=np.float64)
    if p.size == 0:
        return p
    sigma = float(p.std())
    return p + lam * sigma * np.asarray(lp_doc, dtype=np.float64)


def rerank_windows(
    candidates: Sequence[tuple],
    scores: Sequence[float],
    lp: Sequence[float],
    k: int,
    lam: float = 0.5,
) -> tuple[list[tuple], np.ndarray]:
    """Rerank the top ``k`` windows of ``candidates`` (each ``(doc, a, b, ...)``).

    ``scores``: MaxSim for top ``k`` (or more: first ``k`` used); ``lp``: log-prior per
    document index. Returns ``(reordered_list, scores_with_prior)``: the list preserves
    ``len(candidates)``; ``scores_with_prior`` has one entry per top-K candidate in input
    order (unsorted). ``k <= 0`` returns candidates unchanged.
    """
    cand = list(candidates)
    k = max(0, min(int(k), len(cand)))
    if k == 0:
        return cand, np.zeros(0)
    p = np.asarray(scores[:k], dtype=np.float64)
    lpd = np.array([lp[c[0]] for c in cand[:k]], dtype=np.float64)
    pp = prior_score(p, lpd, lam)
    order = np.argsort(-pp, kind="stable")  # tie-break: original order
    return [cand[i] for i in order] + cand[k:], pp


def rerank_windows_s2(
    candidates: Sequence[tuple], score_with_prior: Sequence[float], k: int, k_rrf: int = K_RRF
) -> list[tuple]:
    """Variant S2: RRF (``k_rrf``, 1:1 weights) between production rank and ``score'`` rank.

    Both lists contain the exact same top-K windows, so rank is matched by identity (index)
    rather than overlap; windows beyond K stay in original order. Tie-break: production rank.
    """
    cand = list(candidates)
    k = max(0, min(int(k), len(cand)))
    if k == 0:
        return cand
    pp = np.asarray(score_with_prior[:k], dtype=np.float64)
    order = np.argsort(-pp, kind="stable")
    new_rank = np.empty(k, dtype=np.int64)
    new_rank[order] = np.arange(1, k + 1)
    rrf = 1.0 / (k_rrf + np.arange(1, k + 1)) + 1.0 / (k_rrf + new_rank)
    fin = np.argsort(-rrf, kind="stable")
    return [cand[i] for i in fin] + cand[k:]
