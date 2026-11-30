"""Unit tests for chunk-free long-context ColBERT, FastPlaid, Stage 1.5, and Stage 2 rerankers."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ar.search import colbert_long as CL
from ar.train import eval_rapida as E


def _fake_corpus(n_docs: int = 3, tokens_per_doc: int = 200) -> E.CorpusDev:
    doc_ids = [f"doc_{i}" for i in range(n_docs)]
    limiti = [0]
    offsets = []
    esclusi = []
    testi = {}
    for i, d in enumerate(doc_ids):
        # 5 chars per token: "w000 "
        words = [f"d{i}w{j:03d}" for j in range(tokens_per_doc)]
        text = " ".join(words)
        off = []
        pos = 0
        for w in words:
            off.append((pos, pos + len(w)))
            pos += len(w) + 1
        offsets.append(np.asarray(off, dtype=np.int32))
        esclusi.append(np.zeros(tokens_per_doc, dtype=bool))
        testi[d] = text
        limiti.append(limiti[-1] + tokens_per_doc)
    return E.CorpusDev(
        hidden_dir=Path("."),
        doc_ids=doc_ids,
        limiti=np.asarray(limiti, dtype=np.int64),
        offsets=offsets,
        esclusi=np.concatenate(esclusi),
        testi=testi,
    )


def _fake_store(corpus: E.CorpusDev, dim: int = 32, seed: int = 0) -> CL.TokenDocStore:
    g = torch.Generator().manual_seed(seed)
    doc_vecs, doc_offs, doc_qw, doc_ok = [], [], [], []
    for d in range(len(corpus.doc_ids)):
        n = int(corpus.limiti[d + 1] - corpus.limiti[d])
        v = F.normalize(torch.randn((n, dim), generator=g), dim=-1).half()
        doc_vecs.append(v)
        doc_offs.append(corpus.offsets[d].astype(np.int64))
        doc_qw.append(np.arange(n, dtype=np.int64))
        doc_ok.append(np.ones(n, dtype=bool))
    return CL.TokenDocStore(
        corpus=corpus,
        dim=dim,
        doc_vecs=doc_vecs,
        doc_offs=doc_offs,
        doc_qw=doc_qw,
        doc_ok=doc_ok,
    )


# ---------------------------------------------------------------------------
# Sliding windows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_tok", "win", "margin", "reserved"),
    [
        (0, 4096, 256, 4),
        (1, 4096, 256, 4),
        (500, 4096, 256, 132),
        (4096, 4096, 256, 132),
        (10000, 4096, 256, 132),
        (1000, 288, 32, 3),
        (77, 16, 4, 4),
    ],
)
def test_compute_windows_exact_partition(n_tok: int, win: int, margin: int, reserved: int) -> None:
    wins = CL.compute_windows(n_tok, win, margin_tokens=margin, reserved_tokens=reserved)
    if n_tok == 0:
        assert wins == []
        return
    # Exact contiguous non-overlapping partition of [0, n_tok)
    cur = 0
    for a, b, s, e in wins:
        assert a == cur
        assert a < b <= n_tok
        assert 0 <= s <= a
        assert b <= e <= n_tok
        assert (e - s) + reserved <= win
        cur = b
    assert cur == n_tok


# ---------------------------------------------------------------------------
# Layout & hierarchical prefix + table header attachment
# ---------------------------------------------------------------------------


def test_doc_layout_prefix_and_table_header() -> None:
    text = (
        "Annual Report 2025\n"
        "Section 1 Revenue\n"
        "ColA | ColB | ColC\n"
        "Row1 | 100 | 200\n"
        "Row2 | 300 | 400\n"
    )
    h1_s = text.index("Section 1 Revenue")
    h1_e = h1_s + len("Section 1 Revenue")
    t0_s = text.index("ColA")
    t0_e = t0_s + len("ColA | ColB | ColC")
    r1_s = text.index("Row1")
    r1_e = r1_s + len("Row1 | 100 | 200")
    r2_s = text.index("Row2")
    r2_e = r2_s + len("Row2 | 300 | 400")

    rows = [
        {"type": "table", "page": 1, "char_start": -1, "char_end": -1},
        {"type": "table_row", "page": 1, "char_start": t0_s, "char_end": t0_e},
        {"type": "table_row", "page": 1, "char_start": r1_s, "char_end": r1_e},
        {"type": "table_row", "page": 1, "char_start": r2_s, "char_end": r2_e},
    ]
    tables = CL._build_tables_from_blocks(rows, text)
    assert len(tables) == 1
    assert tables[0].header_start == t0_s
    assert tables[0].header_end == t0_e  # Row1 has high digit ratio so not absorbed into header

    layout = CL.DocLayout(
        doc_id="d0",
        title="Annual Report 2025",
        headings=[(h1_s, h1_e, "Section 1 Revenue")],
        tables=tables,
    )
    pref = layout.hierarchical_prefix(r2_s)
    assert "Annual Report 2025" in pref
    assert "Section 1 Revenue" in pref
    assert "ColA | ColB | ColC" in pref

    # Window covering only Row2 should request table header
    assert layout.table_header_for_char_span(r2_s, r2_e) == (t0_s, t0_e)
    # Window already covering header + Row2 should return None
    assert layout.table_header_for_char_span(t0_s, r2_e) is None


# ---------------------------------------------------------------------------
# Multiscale exact index & token-vs-block ablation
# ---------------------------------------------------------------------------


def test_multiscale_index_exact_maxsim_and_mean_pool() -> None:
    corpus = _fake_corpus(n_docs=2, tokens_per_doc=256)
    store = _fake_store(corpus, dim=16, seed=7)
    # Plant a strong 3-token signal at doc 1 tokens [100, 101, 102]
    q = F.normalize(torch.randn((3, 16)), dim=-1)
    store.doc_vecs[1][100:103] = q.half()

    idx = CL.MultiscaleTokenIndex(store, scales=(3, 6), device="cpu")
    res_single = idx.search(q, scales=(3,), n_out=10)
    assert res_single[0][0] == 1
    # Top hit must cover token 100..102 (global 256+100..256+102)
    d0, a0, b0 = res_single[0]
    assert d0 == 1 and a0 <= 256 + 100 and b0 >= 256 + 103

    res_multi = idx.search(q, scales=(3, 6), n_out=20, mode="stratified")
    assert len(res_multi) > 0
    assert any(b - a >= 192 for _, a, b in res_multi)

    # Mean-pooled block ablation should also run cleanly
    res_blk = idx.search_mean_pooled_blocks(q, n_out=10)
    assert len(res_blk) > 0


# ---------------------------------------------------------------------------
# FastPlaid chunk-free index round-trip (build & query on CPU, clean close)
# ---------------------------------------------------------------------------


def test_plaid_chunk_free_index_cpu_roundtrip() -> None:
    corpus = _fake_corpus(n_docs=3, tokens_per_doc=384)
    store = _fake_store(corpus, dim=32, seed=42)
    # Plant distinctive query signal right across a 64-token bucket boundary (tokens 124..132)
    g = torch.Generator().manual_seed(99)
    q = F.normalize(torch.randn((8, 32), generator=g), dim=-1)
    store.doc_vecs[2][124:132] = q.half()

    tmp = tempfile.mkdtemp(prefix="ar_plaid_test_")
    idx = None
    try:
        idx = CL.PlaidChunkFreeIndex.build(
            store,
            tmp,
            bucket_tokens=64,
            nbits=2,
            kmeans_niters=2,
            build_device="cpu",
            query_device="cpu",
        )
        assert idx.disk_bytes() > 0
        assert idx.serving_disk_bytes() > 0
        # Zero duplication: sum of valid tokens partitioned cleanly into 3 * (384/64) = 18 buckets
        assert len(idx.bucket_spans) == 18
        # Verify decompression cosine similarity is high
        rec = idx.decompress_slice(2 * 384 + 124, 2 * 384 + 132)
        cos = float((rec * q.numpy()).sum(axis=-1).mean())
        assert cos > 0.80, f"Low 2-bit decompression cosine: {cos}"
        # Both raw and sliding-refined search must recover the boundary-straddling answer
        hits = idx.search(q, top_k_buckets=18, n_out=10, multiscale=True, refine_sliding=True)
        assert len(hits) > 0
        d0, a0, b0 = hits[0]
        assert d0 == 2
        assert a0 <= 2 * 384 + 124 and b0 >= 2 * 384 + 132
    finally:
        if idx is not None:
            idx.close()
        shutil.rmtree(tmp, ignore_errors=False)


# ---------------------------------------------------------------------------
# Stage 2 rerank wrapper
# ---------------------------------------------------------------------------


def test_rerank_candidates_order_and_tail() -> None:
    corpus = _fake_corpus(n_docs=1, tokens_per_doc=120)
    cands = [(0, 0, 30), (0, 30, 60), (0, 60, 90), (0, 90, 120)]

    def fake_scorer(q: str, passages: list[str]) -> np.ndarray:
        assert len(passages) == 3
        return np.asarray([0.1, 0.9, 0.5], dtype=np.float32)

    out = CL.rerank_candidates("test", cands, corpus, fake_scorer, top_k=3, enrich_context=False)
    assert out == [(0, 30, 60), (0, 60, 90), (0, 0, 30), (0, 90, 120)]


# ---------------------------------------------------------------------------
# Optional GPU numerical equivalence test for Qwen3 prefix KV-cached reranker
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_qwen_prefix_cached_reranker_matches_uncached() -> None:
    from ar.eval.baselines import chunk_rag

    try:
        reranker = CL.QwenPrefixCachedRerankerGPU(
            device="cuda", batch_size=2, max_doc_tokens=256, local_files_only=True
        )
    except Exception as exc:
        pytest.skip(f"Qwen3-Reranker-0.6B not locally cached: {exc}")

    q = "What was the total revenue in 2024?"
    passages = [
        "Total revenue for fiscal year 2024 reached 4.2 billion euros.",
        "The board of directors meets quarterly in Milan.",
        "In 2024, consolidated revenue increased by 12% to EUR 4,200 million.",
    ]
    cached_scores = reranker.score(q, passages)
    ref_scores = chunk_rag.rerank(
        q, passages, device="cuda", batch=2, formato_rerank="ufficiale", modello=reranker.mod
    )
    max_diff = float(np.max(np.abs(cached_scores - ref_scores)))
    assert max_diff < 1e-2, f"Prefix-cached scores diverged: {cached_scores} vs {ref_scores}"
    assert cached_scores[0] > cached_scores[1]
    assert cached_scores[2] > cached_scores[1]


def test_adc_native_matches_reference():
    from ar.search import _adc_native as ADC

    rng = np.random.default_rng(7)
    C, D, N, Q = 256, 128, 2000, 19  # non-multiple-of-8 Q tests SIMD padding
    centroids = rng.standard_normal((C, D), dtype=np.float32)
    centroids /= np.linalg.norm(centroids, axis=-1, keepdims=True)
    bw = np.array([-0.08, -0.025, 0.025, 0.08], dtype=np.float32)
    lut = CL._build_residual_lut(bw, nbits=2)
    codes = rng.integers(0, C, size=N, dtype=np.uint16)
    residuals = rng.integers(0, 256, size=(N, 32), dtype=np.uint8)
    q = rng.standard_normal((Q, D), dtype=np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    regions = [(0, 10, 117), (1, 500, 628), (2, 1200, 1215)]  # includes partial last tiles

    got, bounds = ADC.adc_tile_max_regions(q, centroids, codes, residuals, lut, regions, tile_size=32)
    assert len(bounds) == len(regions)

    ref_parts = []
    for _, a, b in regions:
        n = b - a
        vecs = centroids[codes[a:b]] + lut[residuals[a:b]].reshape(n, D)
        sim = q @ vecs.T
        pad = (-n) % 32
        if pad:
            sim = np.pad(sim, ((0, 0), (0, pad)), constant_values=-np.inf)
        ref_parts.append(sim.reshape(Q, -1, 32).max(axis=2))
    ref = np.concatenate(ref_parts, axis=1)
    assert got.shape == ref.shape
    assert float(np.max(np.abs(got - ref))) < 1e-5


def test_plaid_compact_serving_and_dual_probe(tmp_path):
    """Verify compact uint16 export/load parity AND dual-probe recovery under boilerplate crowding."""
    pytest.importorskip("fast_plaid")
    rng = np.random.default_rng(123)
    dim = 128
    n_docs = 20
    n_tok = 96

    # Common boilerplate direction vs target direction
    base_dir = rng.standard_normal(dim).astype(np.float32)
    base_dir /= np.linalg.norm(base_dir)
    q_dir = base_dir.copy()

    # Build 19 boilerplate docs very close to q_dir (cos ~ 0.99) + 1 target doc (doc 19, cos ~ 0.80)
    orth = rng.standard_normal(dim).astype(np.float32)
    orth -= orth.dot(base_dir) * base_dir
    orth /= np.linalg.norm(orth)
    target_dir = 0.80 * base_dir + 0.60 * orth
    target_dir /= np.linalg.norm(target_dir)

    corpus = _fake_corpus(n_docs=n_docs, tokens_per_doc=n_tok)

    doc_vecs = []
    doc_offs = []
    doc_qw = []
    doc_ok = []
    for d in range(n_docs):
        center = target_dir if d == n_docs - 1 else base_dir
        noise = rng.standard_normal((n_tok, dim)).astype(np.float32) * 0.03
        v = center[None, :] + noise
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        doc_vecs.append(torch.from_numpy(v.astype(np.float16)))
        doc_offs.append(corpus.offsets[d])
        doc_qw.append(np.arange(n_tok, dtype=np.int64))
        doc_ok.append(np.ones(n_tok, dtype=bool))

    store = CL.TokenDocStore(
        corpus=corpus,
        dim=dim,
        doc_vecs=doc_vecs,
        doc_offs=doc_offs,
        doc_qw=doc_qw,
        doc_ok=doc_ok,
    )
    raw_dir = tmp_path / "plaid_raw"
    cmp_dir = tmp_path / "plaid_compact"
    idx = CL.PlaidChunkFreeIndex.build(
        store,
        raw_dir,
        bucket_tokens=96,
        nbits=2,
        kmeans_niters=2,
        build_device="cpu",
        query_device="cpu",
    )
    try:
        idx.export_compact_serving(cmp_dir)
        idx_c = CL.PlaidChunkFreeIndex.load(cmp_dir, corpus, device="cpu")
        try:
            assert idx_c._codes is not None and idx_c._codes.dtype == np.uint16
            assert idx_c.disk_bytes() < idx.disk_bytes()

            q = torch.from_numpy(np.repeat(q_dir[None, :], 4, axis=0))
            # Prior strongly points to target doc (doc 19)
            lp = np.full(n_docs, -8.0, dtype=np.float32)
            lp[n_docs - 1] = -0.05

            # Without dual-probe and tight top_k_buckets=5, boilerplate docs crowd out doc 19
            wins_no_dp = idx_c.search(
                q,
                lp=lp,
                lam=0.5,
                top_k_buckets=5,
                refine_buckets=5,
                prior_probe_docs=0,
                multiscale=False,
                n_out=5,
            )
            assert all(w[0] != n_docs - 1 for w in wins_no_dp)

            # With dual-probe enabled, doc 19 enters Phase 2 and ranks #1!
            wins_dp = idx_c.search(
                q,
                lp=lp,
                lam=0.5,
                top_k_buckets=5,
                refine_buckets=5,
                prior_probe_docs=3,
                prior_probe_k=5,
                multiscale=False,
                n_out=5,
            )
            assert wins_dp and wins_dp[0][0] == n_docs - 1

            # Compact index matches original index identically
            wins_orig = idx.search(
                q,
                lp=lp,
                lam=0.5,
                top_k_buckets=5,
                refine_buckets=5,
                prior_probe_docs=3,
                prior_probe_k=5,
                multiscale=False,
                n_out=5,
            )
            assert wins_dp == wins_orig
        finally:
            idx_c.close()
    finally:
        idx.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_maxsim_and_cascade_ops_match_eager():
    from ar.search._triton_maxsim import tile_max_triton
    from ar.search._triton_ops import (
        has_triton_ops,
        triton_cascade_merge,
        triton_qkv_norm_rope_pack,
        triton_rmsnorm,
        triton_swiglu,
    )

    if not has_triton_ops():
        pytest.skip("Triton not available")

    torch.manual_seed(0)
    # 1. tile_max_triton vs PyTorch
    vec = torch.nn.functional.normalize(torch.randn(1024, 128, device="cuda"), dim=-1).half()
    ok = torch.rand(1024, device="cuda") > 0.1
    ok[64:96] = False
    q = torch.nn.functional.normalize(torch.randn(19, 128, device="cuda"), dim=-1).half()
    tri = tile_max_triton(q, vec, ok.to(torch.uint8), tile=32)
    assert tri is not None
    sim = (q @ vec.T).float()
    sim.masked_fill_(~ok[None, :], float("-inf"))
    ref = sim.reshape(19, 32, 32).amax(dim=2)
    assert torch.equal(torch.isneginf(tri), torch.isneginf(ref))
    fin = ~torch.isneginf(ref)
    assert float((tri[fin] - ref[fin]).abs().max().item()) < 1e-3

    # 2. triton_rmsnorm & triton_swiglu
    x = torch.randn(4, 37, 1024, device="cuda", dtype=torch.float16)
    w = torch.randn(1024, device="cuda", dtype=torch.float16)
    y_tri = triton_rmsnorm(x, w, 1e-6)
    xf = x.float()
    y_ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)
    assert float((y_tri - y_ref).abs().max().item()) < 2e-3

    gu = torch.randn(4, 37, 6144, device="cuda", dtype=torch.float16)
    s_tri = triton_swiglu(gu)
    g, u = gu.chunk(2, dim=-1)
    s_ref = (torch.nn.functional.silu(g.float()) * u.float()).to(gu.dtype)
    assert float((s_tri - s_ref).abs().max().item()) < 5e-3

    # 3. triton_qkv_norm_rope_pack & triton_cascade_merge
    B, L, Hq, Hkv, D = 3, 25, 16, 8, 128
    G = Hq // Hkv
    qkv = torch.randn(B, L, (Hq + 2 * Hkv) * D, device="cuda", dtype=torch.float16)
    qw = torch.randn(D, device="cuda", dtype=torch.float16)
    kw = torch.randn(D, device="cuda", dtype=torch.float16)
    ang = torch.randn(L, D // 2, device="cuda", dtype=torch.float32)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).half()
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).half()
    q_o, qf_o, kr_o, vr_o = triton_qkv_norm_rope_pack(
        qkv, qw, kw, cos, sin, Hq=Hq, Hkv=Hkv, D=D, eps=1e-6
    )
    assert q_o.shape == (B, Hq, L, D)
    assert qf_o.shape == (1, Hkv, B * G * L, D)
    assert kr_o.shape == (B, Hq, L, D) and vr_o.shape == (B, Hq, L, D)
    # Check cascade merge equivalence
    P = 17
    kp = torch.randn(1, Hkv, P, D, device="cuda", dtype=torch.float16)
    vp = torch.randn(1, Hkv, P, D, device="cuda", dtype=torch.float16)
    op_f, lp_f = torch.ops.aten._scaled_dot_product_efficient_attention(
        qf_o, kp, vp, None, True, 0.0, False
    )[:2]
    ol, ll = torch.ops.aten._scaled_dot_product_efficient_attention(
        q_o, kr_o, vr_o, None, True, 0.0, True
    )[:2]
    m_tri = triton_cascade_merge(op_f, lp_f, ol, ll, B=B, Hkv=Hkv, G=G, L=L)
    op_r = op_f.view(Hkv, B, G, L, D).permute(1, 0, 2, 3, 4).reshape(B, Hq, L, D)
    lp_r = lp_f[..., : B * G * L].view(Hkv, B, G, L, 1).permute(1, 0, 2, 3, 4).reshape(B, Hq, L, 1)
    ll_r = ll[..., :L].unsqueeze(-1)
    lm = torch.maximum(lp_r, ll_r)
    wp = torch.exp(lp_r - lm)
    wl = torch.exp(ll_r - lm)
    m_ref = ((op_r.float() * wp + ol.float() * wl) / (wp + wl)).to(torch.float16)
    m_ref = m_ref.transpose(1, 2).reshape(B, L, Hq * D)
    assert float((m_tri - m_ref).abs().max().item()) < 2e-3
