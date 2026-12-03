"""Phase A mathematical decoding primitives for chunk-free ColBERT retrieval (100% CPU).

Implements:
  - Pillar 1/3A: Whole-document token background ``mu_d`` & header-exclusivity weights ``omega_d``
    from ``[B_d, Q]`` bucket MaxSim profiles, plus cross-doc-safe conditional surprise ``S_cond``.
  - Pillar 3B: Per-document Submodular Set-MaxSim greedy selection under exact token budget
    ``B = 2048`` with fixed-scale diminishing returns and redundant-overlap suppression.
  - Pillar 4: Signal-energy-guided adjacent-tile extension + natural clause/sentence boundary
    snapping via ``corpus.offsets``.
  - Pillar 4B: Overlap-weighted contextual lexical score alignment for convex fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class PhaseAConfig:
    """Configuration for Phase A CPU query-time improvements (Pillars P1, P3, P4, P4B)."""

    # Pillar 1: Entropy-adaptive full-doc AVX2 scan + adaptive global FastPlaid budget
    k_scan_min: int = 3
    k_scan_max: int = 10
    max_scan_buckets: int = 4500
    prior_lp_margin: float = 4.0
    extra_semantic_docs: int = 2
    global_buckets_keep: int = 48
    cond_buckets_keep: int = 64
    raw_scan_buckets_keep: int = 16
    low_entropy_thr: float = 0.0
    fast_plaid_zgap_thr: float = 999.0
    low_entropy_ivf_probe: int = 2
    low_entropy_full_scores: int = 256

    # Pillar 3A: Exact Bayesian factorization (E_doc + Delta_intra) & cover-saturation weights
    alpha_cond: float = 0.80
    gamma_hdr: float = 0.90
    hdr_weight_floor: float = 0.05
    hdr_power: float = 2.0
    hdr_frac: float = 0.05
    hdr_min_buckets: int = 2
    hdr_max_buckets: int = 6

    # Pillar 3B: Per-doc submodular redundancy penalty under 2K budget (t=0 pure S_Bayes)
    use_submodular: bool = True
    budget_tokens: int = 2048
    gamma_sub: float = 1.0
    len_penalty: float = 0.10
    overlap_defer_frac: float = 0.70

    # Pillar 4: Energy-guided tile extension + O(log 25) natural sentence/clause snapping
    use_boundary_snap: bool = True
    energy_ext_ratio: float = 0.65
    max_snap_chars: int = 120
    max_snap_tokens: int = 24

    # Pillar 4B: Contextual passage bm25s hybrid candidate injection + convex fusion
    w_lex: float = 0.25
    lex_inject_k: int = 32


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Outlier-resistant z-score using median and max(IQR/1.349, 0.5*std, 1e-6)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.copy()
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    iqr_sig = float(q75 - q25) / 1.3489795
    std_sig = float(arr.std())
    scale = max(iqr_sig, 0.5 * std_sig, 1e-6)
    return (arr - med) / scale


def compute_doc_token_stats(
    mat_b_q: np.ndarray,
    *,
    gamma_hdr: float = 0.90,
    hdr_weight_floor: float = 0.05,
    hdr_power: float = 2.0,
    hdr_frac: float = 0.05,
    hdr_min_buckets: int = 2,
    hdr_max_buckets: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute whole-document background ``mu_d`` and cover-saturation weights ``omega_d``.

    Uses the cover-saturation ratio ``r_cov(i, d) = (h_d(i) - mu_d(i)) / (peak_d(i) - mu_d(i) + 0.02)``
    which detects cover/title/entity tokens even when they repeat in running page headers/footers,
    gated softly by non-header body signal so genuine page-1 questions remain protected.
    Weights ``omega_d`` are normalized to unit mean (``sum == Q``) so cross-document scale is invariant.
    """
    m = np.asarray(mat_b_q, dtype=np.float32)
    b_cnt, q_cnt = m.shape
    if b_cnt == 0 or q_cnt == 0:
        return (
            np.zeros(q_cnt, dtype=np.float32),
            np.ones(q_cnt, dtype=np.float32),
            np.zeros(q_cnt, dtype=np.float32),
        )
    mu_d = np.median(m, axis=0).astype(np.float32)
    if b_cnt < 6 or gamma_hdr <= 0.0:
        return mu_d, np.ones(q_cnt, dtype=np.float32), np.zeros(q_cnt, dtype=np.float32)

    n_hdr = int(np.ceil(hdr_frac * b_cnt))
    n_hdr = max(int(hdr_min_buckets), min(int(hdr_max_buckets), n_hdr, b_cnt // 4))
    if n_hdr <= 0 or n_hdr >= b_cnt:
        return mu_d, np.ones(q_cnt, dtype=np.float32), np.zeros(q_cnt, dtype=np.float32)

    peak_all = m.max(axis=0)
    peak_hdr = m[:n_hdr].max(axis=0)

    delta_all = np.maximum(0.0, peak_all - mu_d)
    delta_hdr = np.maximum(0.0, peak_hdr - mu_d)

    # True cover-saturation ratio: ~1.0 if token already hits near-peak on cover (even if repeated in footers!),
    # ~0.0 for deep-body predicate tokens that spike only inside the body.
    r_cov = np.clip(delta_hdr / (delta_all + 0.02), 0.0, 1.0).astype(np.float32)

    # Body-evidence soft gate: if nearly ALL query signal lives on page 1 (genuine cover question),
    # damp attenuation smoothly so page 1 stays intact.
    tot_sig = float(delta_all.sum())
    body_sig = float(((1.0 - r_cov) * delta_all).sum())
    body_gate = float(np.clip(body_sig / max(0.15 * tot_sig, 1e-6), 0.0, 1.0))

    raw_w = np.clip(
        1.0 - (float(gamma_hdr) * body_gate) * r_cov,
        0.0,
        1.0,
    )
    if hdr_power != 1.0:
        raw_w = np.power(raw_w, float(hdr_power))
    omega_d = np.maximum(float(hdr_weight_floor), raw_w).astype(np.float32)
    # Normalize to unit mean (sum == Q) for cross-document score comparability
    mean_w = float(omega_d.mean())
    if mean_w > 1e-6:
        omega_d = (omega_d / mean_w).astype(np.float32)
    return mu_d, omega_d, r_cov


def align_lexical_scores(
    spans: np.ndarray,
    lexical_hits: Sequence[tuple[int, int, int, float]] | None,
) -> np.ndarray:
    """Map contextual passage ``bm25s`` hits onto candidate windows ``[M, 3]`` via overlap fraction.

    Returns normalized lexical scores in ``[0, 1]`` (``0.0`` when no lexical hit overlaps).
    """
    m = len(spans)
    out = np.zeros(m, dtype=np.float64)
    if m == 0 or not lexical_hits:
        return out
    max_sc = max((float(h[3]) for h in lexical_hits), default=0.0)
    if max_sc <= 1e-12:
        return out

    by_doc: dict[int, list[tuple[int, int, float]]] = {}
    for d, a, b, sc in lexical_hits:
        sc_norm = float(sc) / max_sc
        if sc_norm > 0.0:
            by_doc.setdefault(int(d), []).append((int(a), int(b), sc_norm))

    for i in range(m):
        d = int(spans[i, 0])
        hits = by_doc.get(d)
        if not hits:
            continue
        wa, wb = int(spans[i, 1]), int(spans[i, 2])
        wlen = max(1, wb - wa)
        best = 0.0
        for ha, hb, sc_n in hits:
            inter = min(wb, hb) - max(wa, ha)
            if inter > 0:
                ov = inter / float(min(wlen, max(1, hb - ha)))
                val = ov * sc_n
                if val > best:
                    best = val
        out[i] = best
    return out


def snap_span_to_boundaries(
    text: str,
    offsets: np.ndarray,
    doc_s: int,
    doc_e: int,
    a_global: int,
    b_global: int,
    *,
    max_snap_chars: int = 120,
    max_snap_tokens: int = 24,
) -> tuple[int, int]:
    """Snap a global Qwen-token span ``(a_global, b_global)`` outward to natural sentence/newline edges."""
    n_doc = doc_e - doc_s
    if n_doc <= 0 or offsets is None or len(offsets) == 0 or max_snap_chars <= 0 or max_snap_tokens <= 0:
        return a_global, b_global
    loc_a = max(0, min(n_doc - 1, a_global - doc_s))
    loc_b = max(loc_a + 1, min(n_doc, b_global - doc_s))

    c_start = int(offsets[loc_a, 0])
    c_end = int(offsets[loc_b - 1, 1])
    t_len = len(text)

    # Left boundary: snap backward to newline or sentence punctuation if we landed mid-sentence
    new_c_start = c_start
    if c_start > 0:
        # Check if already right at start of line or after sentence end
        prev_ctx = text[max(0, c_start - 3) : c_start]
        if not (prev_ctx.endswith("\n") or prev_ctx.endswith((". ", "? ", "! ", "; "))):
            lo = max(0, c_start - max_snap_chars)
            window_l = text[lo:c_start]
            # Prefer paragraph/newline break first, then sentence end
            nl = window_l.rfind("\n")
            if nl >= 0:
                cand = lo + nl + 1
                while cand < c_start and text[cand].isspace():
                    cand += 1
                if cand < c_start:
                    new_c_start = cand
            else:
                best_p = -1
                for sep in (". ", "? ", "! ", "; "):
                    p = window_l.rfind(sep)
                    if p > best_p:
                        best_p = p
                if best_p >= 0:
                    new_c_start = lo + best_p + 2

    # Right boundary: snap forward to newline or sentence end if we landed mid-sentence
    new_c_end = c_end
    if c_end < t_len:
        cur_tail = text[max(0, c_end - 2) : c_end]
        if not cur_tail.endswith(("\n", ".", "?", "!", ";")):
            hi = min(t_len, c_end + max_snap_chars)
            window_r = text[c_end:hi]
            best_r = -1
            # Prefer nearest natural stop (newline or sentence punctuation)
            nl = window_r.find("\n")
            if nl >= 0:
                best_r = nl
            for sep in (". ", ".\n", "? ", "! ", "; "):
                p = window_r.find(sep)
                if p >= 0 and (best_r < 0 or (p + 1) < best_r):
                    best_r = p + 1
            if best_r >= 0:
                new_c_end = c_end + best_r

    # Convert back to local Qwen token indices via O(log(max_snap_tokens)) local slice search!
    new_loc_a = loc_a
    if new_c_start < c_start:
        lo_t = max(0, loc_a - max_snap_tokens)
        sub_ends = offsets[lo_t : loc_a + 1, 1]
        cand_a = lo_t + int(np.searchsorted(sub_ends, new_c_start, side="right"))
        if lo_t <= cand_a <= loc_a and int(offsets[cand_a, 0]) <= c_start:
            new_loc_a = cand_a

    new_loc_b = loc_b
    if new_c_end > c_end:
        hi_t = min(n_doc, loc_b + max_snap_tokens)
        sub_starts = offsets[loc_b:hi_t, 0]
        cand_b = loc_b + int(np.searchsorted(sub_starts, new_c_end, side="left"))
        if loc_b <= cand_b <= hi_t:
            new_loc_b = cand_b

    return doc_s + new_loc_a, doc_s + new_loc_b


def bayesian_factorized_scores(
    doc_ids: np.ndarray,
    raw_scores: np.ndarray,
    cond_scores: np.ndarray,
    *,
    lp: np.ndarray | None,
    lam: float,
    alpha_cond: float,
    lex_scores: np.ndarray | None = None,
    w_lex: float = 0.0,
) -> np.ndarray:
    """Exact Bayesian Factorization: ``S_Bayes(D, w) = E_doc(D) + Delta_intra(w | D) + w_lex * S_lex(w)``.

    Separates inter-document routing ``E_doc(D) = max_{w' in D} z_raw(w') + lam * lp[D]`` (zero
    cross-document bias from ``mu_D`` / ``omega_D``!) from intra-document conditional localization
    ``Delta_intra(w | D) <= 0`` (ranks clauses *within* document ``D`` using ``S_cond``, achieving
    ``0.0`` at the top conditional clause of ``D`` while demoting cover/preamble duplicates).
    """
    m = len(doc_ids)
    if m == 0:
        return np.zeros(0, dtype=np.float64)
    z_raw = robust_zscore(raw_scores)

    if alpha_cond == 0.0:
        out = z_raw.copy()
        if lp is not None and lam != 0.0:
            out = out + float(lam) * lp[doc_ids]
        if lex_scores is not None and w_lex != 0.0:
            out = out + float(w_lex) * lex_scores
        return out

    # Scale of cond_scores (global robust spread prevents tiny 1-window docs from dividing by ~0)
    q75, q25 = np.percentile(cond_scores, [75.0, 25.0]) if m > 1 else (1.0, 0.0)
    cond_scale = max(float(q75 - q25) / 1.3489795, 0.5 * float(cond_scores.std()), 1e-6)
    s_intra = (1.0 - float(alpha_cond)) * z_raw + float(alpha_cond) * (cond_scores / cond_scale)

    # Group per-document maxima for exact Bayesian anchoring
    out = np.empty(m, dtype=np.float64)
    uniq_docs = np.unique(doc_ids)
    for d in uniq_docs.tolist():
        mask = doc_ids == d
        e_doc = float(z_raw[mask].max())
        if lp is not None and lam != 0.0:
            e_doc += float(lam) * float(lp[d])
        best_intra = float(s_intra[mask].max())
        out[mask] = e_doc + (s_intra[mask] - best_intra)

    if lex_scores is not None and w_lex != 0.0:
        out = out + float(w_lex) * lex_scores
    return out


def _new_unique_tokens(
    a: int,
    b: int,
    covered_intervals: list[tuple[int, int]],
) -> int:
    """Exact count of tokens in ``[a, b)`` not already covered by merged ``covered_intervals``."""
    length = b - a
    if length <= 0 or not covered_intervals:
        return max(0, length)
    overlap = 0
    for ca, cb in covered_intervals:
        if cb <= a:
            continue
        if ca >= b:
            break
        overlap += min(b, cb) - max(a, ca)
    return max(0, length - overlap)


def _insert_interval(intervals: list[tuple[int, int]], a: int, b: int) -> list[tuple[int, int]]:
    """Insert ``[a, b)`` into a sorted disjoint interval list and merge overlaps."""
    if b <= a:
        return intervals
    out: list[tuple[int, int]] = []
    inserted = False
    for ca, cb in intervals:
        if cb < a:
            out.append((ca, cb))
        elif b < ca:
            if not inserted:
                out.append((a, b))
                inserted = True
            out.append((ca, cb))
        else:
            a = min(a, ca)
            b = max(b, cb)
    if not inserted:
        out.append((a, b))
    return out


def submodular_select_windows(
    spans: np.ndarray,
    base_scores: np.ndarray,
    tok_vecs: np.ndarray,
    mu_ref_per_cand: np.ndarray,
    omega_per_cand: np.ndarray,
    *,
    n_out: int = 160,
    budget_tokens: int = 2048,
    gamma_sub: float = 1.2,
    len_penalty: float = 0.15,
    overlap_defer_frac: float = 0.70,
) -> list[tuple[int, int, int]]:
    """Per-document Submodular Set-MaxSim greedy decoder under exact token budget ``B = 2048``.

    Within the ``budget_tokens`` prefix:
      - Maintains per-document running query-token coverage ``M_cov[d]`` initialized to
        ``mu_ref(d) >= mu_global`` (so irrelevant documents never fabricate coverage gain,
        while duplicate cover/preamble windows within the SAME document immediately drop to ~0
        marginal gain and let uncovered body predicate clauses jump to ranks #2..#8!).
      - Normalizes marginal coverage gain by fixed ``g_0_max`` (true diminishing returns).
      - Applies soft unique-token length efficiency ``-len_penalty * log2(max(new_toks, 64)/128)``
        and defers highly redundant (>70% overlapping) spans until after the 2K budget.
    After ``budget_tokens`` is saturated, emits remaining candidates sorted by ``base_scores``
    so 4K/12K recall and Stage-2 reranking preserve clean relevance ordering.
    """
    m = len(spans)
    if m == 0:
        return []
    limit = min(int(n_out), m)

    # Initial marginal coverage gain at t = 0 (used to measure exact uncovered fraction in [0, 1])
    init_excess = np.maximum(0.0, tok_vecs - mu_ref_per_cand) * omega_per_cand
    init_gain = np.maximum(init_excess.sum(axis=1, dtype=np.float64), 1e-6)

    # Per-document coverage state: lazily initialized to the doc's mu_ref vector
    cov_by_doc: dict[int, np.ndarray] = {}
    doc_intervals: dict[int, list[tuple[int, int]]] = {}
    selected_mask = np.zeros(m, dtype=bool)
    selected: list[tuple[int, int, int]] = []
    budget_used = 0

    # Group candidate indices by doc for O(M_d * Q) fast incremental marginal-gain updates
    cand_by_doc: dict[int, list[int]] = {}
    for idx in range(m):
        cand_by_doc.setdefault(int(spans[idx, 0]), []).append(idx)

    cur_gain = init_gain.copy()
    lengths = np.maximum(1, spans[:, 2] - spans[:, 1]).astype(np.int64)

    while len(selected) < limit and budget_used < budget_tokens:
        best_i = -1
        best_u = -1e18
        fallback_i = -1
        fallback_u = -1e18

        for i in range(m):
            if selected_mask[i]:
                continue
            d = int(spans[i, 0])
            a, b = int(spans[i, 1]), int(spans[i, 2])
            ivs = doc_intervals.get(d)
            new_tok = int(lengths[i]) if not ivs else _new_unique_tokens(a, b, ivs)
            ov_frac = 1.0 - (new_tok / float(lengths[i]))

            # At t=0, uncovered_frac == 1.0 for ALL candidates (0 distortion to Rank #1 doc@1!).
            # For t>=1, redundant same-doc windows lose up to gamma_sub while uncovered facets stay unpenalized.
            uncovered_frac = float(cur_gain[i] / init_gain[i])
            red_pen = float(gamma_sub) * (1.0 - uncovered_frac)
            len_cost = float(len_penalty) * float(np.log2(max(new_tok, 64) / 128.0))
            u = float(base_scores[i]) - red_pen - len_cost

            if ov_frac >= overlap_defer_frac:
                if u > fallback_u:
                    fallback_u = u
                    fallback_i = i
            else:
                if u > best_u:
                    best_u = u
                    best_i = i

        pick = best_i if best_i >= 0 else fallback_i
        if pick < 0:
            break

        selected_mask[pick] = True
        d = int(spans[pick, 0])
        a, b = int(spans[pick, 1]), int(spans[pick, 2])
        ivs = doc_intervals.get(d, [])
        added = _new_unique_tokens(a, b, ivs)
        doc_intervals[d] = _insert_interval(ivs, a, b)
        budget_used += added
        selected.append((d, a, b))

        # Update per-doc coverage M_cov[d] and recompute marginal gain ONLY for same-doc candidates
        prev_cov = cov_by_doc.get(d)
        if prev_cov is None:
            new_cov = np.maximum(mu_ref_per_cand[pick], tok_vecs[pick])
        else:
            new_cov = np.maximum(prev_cov, tok_vecs[pick])
        cov_by_doc[d] = new_cov

        same_doc = [j for j in cand_by_doc[d] if not selected_mask[j]]
        if same_doc:
            idx_arr = np.asarray(same_doc, dtype=np.int64)
            rem = np.maximum(0.0, tok_vecs[idx_arr] - new_cov[None, :]) * omega_per_cand[idx_arr]
            cur_gain[idx_arr] = rem.sum(axis=1, dtype=np.float64)

    # Append remaining candidates up to n_out in clean base_score descending order
    if len(selected) < limit:
        rem_idx = np.flatnonzero(~selected_mask)
        if rem_idx.size > 0:
            order = rem_idx[np.argsort(-base_scores[rem_idx], kind="stable")]
            need = limit - len(selected)
            for idx in order[:need].tolist():
                selected.append((int(spans[idx, 0]), int(spans[idx, 1]), int(spans[idx, 2])))

    return selected
