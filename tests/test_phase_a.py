"""Unit tests for Phase A components: BM25F router, contextual bm25s, AVX2 matrix kernel,
Bayesian S_cond anti-drowning, submodular 2K decoding, and energy-guided boundary snapping.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ar.search.doc_router import (
    ContextualPassageBM25,
    DocRouterBM25F,
    clean_cover_excerpt,
    log_softmax_prior,
    prior_entropy_norm,
)


def _make_mock_corpus(doc_texts: dict[str, str]):
    """Build a minimal CorpusDev-compatible object with word-level offsets."""
    doc_ids = sorted(doc_texts.keys())
    limiti = [0]
    offsets = []
    for did in doc_ids:
        txt = doc_texts[did]
        tok_spans = []
        pos = 0
        for part in txt.split(" "):
            end = pos + len(part)
            tok_spans.append((pos, max(pos + 1, end)))
            pos = end + 1
        offsets.append(np.asarray(tok_spans, dtype=np.int64))
        limiti.append(limiti[-1] + len(tok_spans))
    return SimpleNamespace(
        doc_ids=doc_ids,
        testi=doc_texts,
        limiti=np.asarray(limiti, dtype=np.int64),
        offsets=offsets,
        esclusi=np.zeros(limiti[-1], dtype=bool),
    )


def test_bm25f_router_resolves_near_duplicate_docs_by_cover():
    """Near-duplicate NDA boilerplate (2000 identical words) must be disambiguated by Cover field."""
    boilerplate = " ".join(["confidential information receiving party disclosing party obligation"] * 180)
    texts = {
        "nda_alpha": f"NON-DISCLOSURE AGREEMENT between Alpha Robotics Inc and Zeta Labs. {boilerplate}",
        "nda_beta": f"NON-DISCLOSURE AGREEMENT between Beta Pharma Corp and Zeta Labs. {boilerplate}",
        "nda_gamma": f"NON-DISCLOSURE AGREEMENT between Gamma Energy Ltd and Zeta Labs. {boilerplate}",
    }
    router = DocRouterBM25F(["nda_alpha", "nda_beta", "nda_gamma"], texts)
    sc = router.score("In the NDA between Beta Pharma Corp and Zeta Labs, what is the confidentiality obligation?")
    assert int(np.argmax(sc)) == 1
    lp = router.log_prior("In the NDA between Beta Pharma Corp and Zeta Labs, what is the confidentiality obligation?")
    assert lp[1] > lp[0] + 0.5
    assert lp[1] > lp[2] + 0.5
    # Verify normalized entropy is low for clear match and 1.0 for uniform prior
    h_clear = prior_entropy_norm(lp)
    h_unif = prior_entropy_norm(np.full(3, -math.log(3)))
    assert 0.0 <= h_clear < 0.85
    assert abs(h_unif - 1.0) < 1e-6


def test_bm25f_strips_page_markers_and_handles_empty_query():
    texts = {
        "d0": "[[pagina 0]] Annual Report 2024 Mediobanca Group financial statements",
        "d1": "[[pagina 0]] Annual Report 2024 Kering Group luxury retail",
    }
    assert "pagina" not in clean_cover_excerpt(texts["d0"]).lower()
    router = DocRouterBM25F(["d0", "d1"], texts)
    lp_empty = router.log_prior("")
    assert np.allclose(lp_empty, np.full(2, -math.log(2)))
    assert abs(prior_entropy_norm(lp_empty) - 1.0) < 1e-6


def test_contextual_passage_bm25_surfaces_body_clause_on_anchored_query():
    """Entity-anchored query should surface deep body clause (not just cover) via contextual prefix."""
    filler = " ".join(["general corporate governance standard provisions boilerplate"] * 60)
    clause = "The termination fee payable upon superior proposal shall equal thirty million dollars."
    d0 = f"MERGER AGREEMENT Magic AcquireCo and Michaels Corp. {filler} {clause} {filler}"
    d1 = f"MERGER AGREEMENT OtherCo and TargetTwo Corp. {filler} {clause} {filler}"
    corpus = _make_mock_corpus({"d0": d0, "d1": d1})
    lex = ContextualPassageBM25(corpus, chunk_tokens=64, overlap=16, doc_ctx_chars=80, include_doc_prefix=True)
    hits = lex.search("Merger Agreement Magic AcquireCo Michaels termination fee thirty million superior proposal", top_k=5)
    assert len(hits) > 0
    # Top hit must be in doc 0 (Magic AcquireCo) and cover the termination fee clause (not start at 0)
    top_d, top_a, top_b, top_sc = hits[0]
    assert top_d == 0
    assert top_a > 100
    assert top_sc > 0.0


@pytest.mark.parametrize("Q", [19, 32, 55, 73])
def test_avx2_centroid_bucket_maxsim_matrix_matches_numpy(Q: int):
    """Verify native C++ AVX2 centroid_bucket_maxsim_matrix matches exact NumPy across Q sizes."""
    from ar.search import _adc_native as ADC

    rng = np.random.default_rng(42 + Q)
    n_centroids, D = 512, 128
    n_tok = 4096
    centroids = rng.standard_normal((n_centroids, D)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    codes = rng.integers(0, n_centroids, size=n_tok, dtype=np.uint16)
    bounds = np.asarray([[i * 192, min(n_tok, (i + 1) * 192)] for i in range(22)], dtype=np.int64)
    q_np = rng.standard_normal((Q, D)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=1, keepdims=True)
    b_ids = [0, 3, 7, 15, 21]

    assert ADC.is_native_adc_available()
    mat = ADC.centroid_bucket_maxsim_matrix(q_np, centroids, codes, bounds, b_ids)
    assert mat.shape == (len(b_ids), Q)

    # Exact reference
    ref = np.empty_like(mat)
    for bi, bid in enumerate(b_ids):
        s, e = int(bounds[bid, 0]), int(bounds[bid, 1])
        sims = centroids[codes[s:e].astype(np.int64)] @ q_np.T
        ref[bi] = sims.max(axis=0)
    assert float(np.max(np.abs(mat - ref))) < 1e-5

    # Sum over Q must equal centroid_bucket_maxsim
    sc = ADC.centroid_bucket_maxsim(q_np, centroids, codes, bounds, b_ids)
    assert float(np.max(np.abs(mat.sum(axis=1) - sc))) < 1e-4


def test_doc_token_stats_identifies_cover_entity_tokens_even_with_running_headers():
    """Cover-saturated tokens get sharply downweighted even if they repeat in running footers."""
    from ar.search.submodular_decoder import compute_doc_token_stats

    # 40 buckets (long doc), 10 query tokens: 0..4 = cover entity tokens (also in running header!), 5..9 = body predicate
    B, Q = 40, 10
    mat = np.full((B, Q), 0.40, dtype=np.float32)  # baseline background
    # Entity tokens 0..4 spike in cover AND in running header at bucket 15!
    mat[0:2, 0:5] = 0.95
    mat[15, 0:5] = 0.94
    # Predicate tokens 5..9 spike ONLY in bucket 25 (deep body clause)
    mat[25, 5:10] = 0.92
    mu_d, omega_d, r_cov = compute_doc_token_stats(mat, gamma_hdr=0.90, hdr_weight_floor=0.05, hdr_power=2.0)
    assert np.allclose(mu_d, 0.40, atol=1e-4)
    # Entity tokens must have high cover-saturation and heavily attenuated weight (mean-normalized)
    assert float(r_cov[0:5].min()) > 0.90
    assert float(r_cov[5:10].max()) == 0.0
    assert float(omega_d[5:10].mean()) > 10.0 * float(omega_d[0:5].mean())
    assert abs(float(omega_d.mean()) - 1.0) < 1e-5


def test_bayesian_factorized_scores_preserve_doc_routing_while_demoting_cover():
    """Right doc's body clause must inherit doc's full E_doc(D) and beat BOTH cover and wrong doc."""
    from ar.search.submodular_decoder import bayesian_factorized_scores

    # Doc 0 (right doc, lp=0): win 0 = cover (raw=20, cond=2), win 1 = body clause (raw=12, cond=18)
    # Doc 1 (wrong doc, lp=-2): win 2 = random (raw=14, cond=10)
    doc_ids = np.asarray([0, 0, 1], dtype=np.int64)
    raw = np.asarray([20.0, 12.0, 14.0], dtype=np.float64)
    cond = np.asarray([2.0, 18.0, 10.0], dtype=np.float64)
    lp = np.asarray([0.0, -2.0], dtype=np.float64)
    sc = bayesian_factorized_scores(doc_ids, raw, cond, lp=lp, lam=0.5, alpha_cond=0.80)
    # Rank #1 MUST be Doc 0 body clause (win 1), beating Doc 0 cover (win 0) AND Doc 1 (win 2)!
    assert int(np.argmax(sc)) == 1
    assert sc[1] > sc[0] + 0.5
    assert sc[1] > sc[2] + 0.5


def test_submodular_decoder_breaks_cover_crowding_and_covers_multihop():
    """Submodular 2K decoder must NOT let 5 duplicate cover windows crowd out the deep body clause."""
    from ar.search.submodular_decoder import submodular_select_windows

    Q = 16
    mu = np.full(Q, 0.40, dtype=np.float32)
    omega = np.ones(Q, dtype=np.float32)
    # 5 non-overlapping cover/recital windows (0..600) that score slightly higher on raw base_score
    # because they match 10 entity tokens (0..9), plus 1 body clause at 5000..5120 matching predicates (10..15)
    spans = np.asarray(
        [
            [0, 0, 120],
            [0, 130, 250],
            [0, 260, 380],
            [0, 390, 510],
            [0, 520, 640],
            [0, 5000, 5120],  # gold body clause!
        ],
        dtype=np.int64,
    )
    base_scores = np.asarray([2.00, 1.95, 1.90, 1.85, 1.80, 1.50], dtype=np.float64)
    tok_vecs = np.full((6, Q), 0.40, dtype=np.float32)
    tok_vecs[0:5, 0:10] = 0.95  # cover windows all cover entity tokens 0..9
    tok_vecs[5, 10:16] = 0.94   # body clause covers predicate tokens 10..15

    mu_arr = np.broadcast_to(mu, (6, Q)).copy()
    om_arr = np.broadcast_to(omega, (6, Q)).copy()
    wins = submodular_select_windows(
        spans,
        base_scores,
        tok_vecs,
        mu_arr,
        om_arr,
        n_out=6,
        budget_tokens=2048,
        gamma_sub=1.2,
        len_penalty=0.1,
    )
    # Rank #1 may take the best cover window (protects genuine cover queries!),
    # Rank #2 MUST immediately jump to the body clause at 5000..5120!
    assert wins[0] == (0, 0, 120)
    assert wins[1] == (0, 5000, 5120)


def test_boundary_snapping_recovers_full_sentence():
    """Mid-sentence span edges should snap outward to clean sentence/newline boundaries."""
    from ar.search.submodular_decoder import snap_span_to_boundaries

    text = "Intro line.\nThe termination fee payable by the Company shall be $30 million upon breach.\nNext section."
    words = text.split(" ")
    offs = []
    pos = 0
    for w in words:
        offs.append((pos, pos + len(w)))
        pos += len(w) + 1
    offs_arr = np.asarray(offs, dtype=np.int64)
    # Start mid-sentence at 'fee' (idx 3) and end mid-sentence at 'million' (idx 11)
    a_s, b_s = snap_span_to_boundaries(text, offs_arr, 0, len(words), 3, 12, max_snap_chars=60, max_snap_tokens=8)
    snapped_text = text[int(offs_arr[a_s, 0]) : int(offs_arr[b_s - 1, 1])]
    assert "The termination fee" in snapped_text
    assert "upon breach." in snapped_text


