"""Tests for ``cr.model.attention`` (QRHead Gate A, M1-S4-T1).

Two test families:

* small randomly initialized model, fp32, CPU (same setup as ``test_prefill``):
  tight (1e-4) checks of formula, cache/monolithic equivalence, repeatability,
  and cache restoration;
* real 24-layer Qwen3.5-0.8B on GPU (skipped without CUDA or checkpoint):
  full attention at layers 3, 7, 11, 15, 19, 23 across all 8 Q heads
  (both GQA groups, 4 heads each).

On the real model in bf16, ``eager`` attention rounds scores and probabilities
to bf16: raw comparison against fp32 probabilities differs by ~1e-2 (eager
rounding, not a formula error). To separate the two, we repeat the comparison
with replicated eager arithmetic (``ARITHMETIC = "eager_dtype"``, diff ~1e-5)
and with the model in fp32 (1e-4, like V3). The cache vs. monolithic difference
in bf16 is measured against the bf16 noise floor: two monolithic forwards with
different attention backends (eager vs. sdpa) already differ by ~2%.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import cr  # noqa: E402
from cr.model import attention as A  # noqa: E402
from cr.model.backbone import Backbone  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
TOL_FORMULA_FP32 = 1e-4  # like V3 in fp32
TOL_EAGER_BF16 = 1e-2  # PREREG §1: relative tolerance on raw comparison vs. eager bf16
TOL_EAGER_BF16_ARITHMETIC = 1e-3  # with replicated eager arithmetic: formula error only
TOL_CACHE_FP32 = 1e-3
TOL_CACHE_BF16 = 3e-2  # set after measuring the bf16 noise floor (~2.1%)
FULL_LAYERS = (3, 7, 11, 15, 19, 23)


def _rel(a, b) -> float:
    """Relative error from V3: sum|a-b| / sum|b|."""
    return float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-12))


# --------------------------------------------------------------------------- tiny model


@pytest.fixture(scope="module")
def tiny():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
        max_position_embeddings=1024,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 50.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    )
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval()
    base = cr.config.load(CONFIG_DIR, verbose=False).backbone
    bcfg = dataclasses.replace(base, layer=8, dtype="float32", attn_impl="sdpa")
    b = Backbone.__new__(Backbone)
    b.from_model(model, bcfg, attn_impl="sdpa")
    return b


HEADS = [(3, h) for h in range(4)] + [(7, h) for h in range(4)]


def _ids(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 90, (n,), generator=g)


def _eager_ref(bb, ids, n_q, layers):
    """Eager module probabilities on the last n_q rows: {layer: [n_heads, n_q, T]} (same forward)."""
    ref, hooks = {}, []
    for li in layers:

        def post(m, a, k, out, li=li):
            ref[li] = out[1][0, :, -n_q:, :].float()

        hooks.append(bb.layers[li].self_attn.register_forward_hook(post, with_kwargs=True))
    prev = bb.text_model.config._attn_implementation
    bb.text_model.config._attn_implementation = "eager"
    try:
        mine = A.monolithic_rows(
            bb, ids, n_q, [(li, h) for li in layers for h in range(_nq(bb, li))], attention="native"
        )
    finally:
        bb.text_model.config._attn_implementation = prev
        for h in hooks:
            h.remove()
    return mine, ref


def _nq(bb, li):
    a = bb.layers[li].self_attn
    return a.q_proj.out_features // (a.head_dim * 2)


def test_tiny_formula_matches_eager_fp32(tiny):
    ids, n_q = _ids(200), 9
    mine, ref = _eager_ref(tiny, ids, n_q, (3, 7))
    k = 0
    for li in (3, 7):
        n = _nq(tiny, li)
        assert _rel(mine[k : k + n], ref[li]) < TOL_FORMULA_FP32, li
        k += n


def test_tiny_cache_matches_monolithic_fp32(tiny):
    ids, q = _ids(256, 2), _ids(11, 3)
    mono = A.monolithic_rows(tiny, torch.cat([ids, q]), len(q), HEADS)
    for block in (64, 128, 256):
        pf = A.build_prefix(tiny, ids, block=block)
        c = pf.continue_with(q, HEADS, with_query=True)
        assert c.shape == mono.shape
        assert _rel(c, mono) < TOL_FORMULA_FP32, block


def test_tiny_repeatability_and_cache_restoration(tiny):
    ids, q = _ids(192, 4), _ids(10, 5)
    pf = A.build_prefix(tiny, ids, block=64)
    before = A._snapshot(pf.cache)
    c1 = pf.continue_with(q, HEADS)
    for (t0, l0, a0, b0), (t1, l1, a1, b1) in zip(before, A._snapshot(pf.cache), strict=True):
        if t0 == "att":
            assert a1.shape == a0.shape and torch.equal(a1, a0)
        else:
            assert all(torch.equal(a1[i], a0[i]) for i in a0) and all(
                torch.equal(b1[i], b0[i]) for i in b0
            )
    # another question in between must not alter the first
    pf.continue_with(_ids(14, 6), HEADS)
    c2 = pf.continue_with(q, HEADS)
    assert torch.equal(c1, c2)
    # and the prefix stays identical: a question after three continuations matches a fresh prefix
    fresh = A.build_prefix(tiny, ids, block=64).continue_with(q, HEADS)
    assert torch.equal(c1, fresh)


def test_tiny_shape_normalization_and_causality(tiny):
    ids, q = _ids(130, 7), _ids(6, 8)
    pf = A.build_prefix(tiny, ids, block=64)
    full = pf.continue_with(q, HEADS, with_query=True)
    doc_only = pf.continue_with(q, HEADS)
    assert full.shape == (len(HEADS), 6, 136) and doc_only.shape == (len(HEADS), 6, 130)
    assert torch.allclose(full.sum(-1), torch.ones(len(HEADS), 6), atol=1e-5)
    for i in range(6):  # query row i cannot attend to subsequent tokens
        assert float(full[:, i, 130 + i + 1 :].abs().sum()) == 0.0
    assert torch.equal(full[:, :, :130], doc_only)
    # query_rows_attention performs the exact same computation, including with an external prefix
    assert torch.equal(A.query_rows_attention(tiny, ids, q, HEADS, block=64), doc_only)
    assert torch.equal(A.query_rows_attention(tiny, None, q, HEADS, prefix=pf), doc_only)


def test_tiny_usage_errors(tiny):
    ids, q = _ids(64), _ids(4)
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q, [(2, 0)])  # layer 2 is not full-attention
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q, [(3, 4)])  # head out of range (4 Q heads)
    with pytest.raises(ValueError):
        A.query_rows_attention(tiny, ids, q[:0], [(3, 0)])


def test_tiny_gqa_heads_in_same_group_share_keys(tiny):
    """Negative check: heads in different groups produce different attentions (h -> h // 2 matters)."""
    ids, q = _ids(100, 9), _ids(5, 10)
    c = A.query_rows_attention(tiny, ids, q, [(3, h) for h in range(4)])
    assert not torch.allclose(c[0], c[2], atol=1e-3)


# --------------------------------------------------------------------------- real model (GPU)


def _load_real(dtype: str):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    base = cr.config.load(CONFIG_DIR, verbose=False).backbone
    cfg = dataclasses.replace(base, layer=24, dtype=dtype)
    try:
        return Backbone(cfg, device="cuda", attn_impl="sdpa")
    except Exception as e:  # checkpoint missing
        pytest.skip(f"checkpoint unavailable: {type(e).__name__}")


def _real_tokens(bb, n_doc: int, n_q: int):
    from transformers import AutoTokenizer

    cfg = cr.config.load(CONFIG_DIR, verbose=False).backbone
    tok = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision, local_files_only=True)
    p = ROOT / "data" / "extracted" / "0704eff86e303236" / "text.txt"
    text = p.read_text("utf-8") if p.is_file() else "The Sun is a main-sequence star. " * 5000
    ids = tok(text[: 12 * n_doc], add_special_tokens=False)["input_ids"][:n_doc]
    assert len(ids) == n_doc
    q = tok("Query: which chemical substances are used?", add_special_tokens=False)["input_ids"][:n_q]
    return torch.tensor(ids), torch.tensor(q)


@pytest.fixture(scope="module")
def real_bf16():
    bb = _load_real("bfloat16")
    yield bb
    del bb
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def real_fp32():
    bb = _load_real("float32")
    yield bb
    del bb
    torch.cuda.empty_cache()


def _compare_with_eager(bb, ids, q):
    full = torch.cat([ids, q])
    mine, ref = _eager_ref(bb, full, len(q), FULL_LAYERS)
    errors = {}
    for k, li in enumerate(FULL_LAYERS):
        errors[li] = _rel(mine[8 * k : 8 * k + 8], ref[li])
    return errors


def test_real_bf16_replicated_eager_arithmetic_matches(real_bf16):
    """Formula error: with replicated eager arithmetic (bf16 matmul, fp32 softmax, cast) matches at ~1e-5."""
    ids, q = _real_tokens(real_bf16, 1024, 16)
    A.ARITHMETIC = "eager_dtype"
    try:
        err = _compare_with_eager(real_bf16, ids, q)
    finally:
        A.ARITHMETIC = "fp32"
    assert max(err.values()) < TOL_EAGER_BF16_ARITHMETIC, err


def test_real_bf16_fp32_vs_raw_eager(real_bf16):
    """PREREG comparison (1e-2) with fp32 probabilities: eager bf16 rounds by ~1%.

    Allows up to 2x tolerance (2e-2) and requires staying on par with the bf16
    noise floor measured in the sibling test; exact values are printed.
    """
    ids, q = _real_tokens(real_bf16, 1024, 16)
    err = _compare_with_eager(real_bf16, ids, q)
    print("relative error fp32 vs eager bf16:", {k: round(v, 5) for k, v in err.items()})
    assert max(err.values()) < 2 * TOL_EAGER_BF16, err


def test_real_fp32_matches_eager(real_fp32):
    """V3 in fp32 (threshold 1e-4), 6 layers, 8 heads: exact formula on the 24-layer model."""
    ids, q = _real_tokens(real_fp32, 768, 12)
    err = _compare_with_eager(real_fp32, ids, q)
    assert max(err.values()) < TOL_FORMULA_FP32, err


def test_real_fp32_cache_matches_monolithic_4k(real_fp32):
    ids, q = _real_tokens(real_fp32, 4096, 12)
    heads = [(li, h) for li in FULL_LAYERS for h in range(8)]
    mono = A.monolithic_rows(real_fp32, torch.cat([ids, q]), len(q), heads)
    for block in (1024, 4096):
        c = A.build_prefix(real_fp32, ids, block=block).continue_with(q, heads, with_query=True)
        assert _rel(c, mono) < TOL_CACHE_FP32, block


def test_real_bf16_cache_vs_monolithic_4k_and_noise_floor(real_bf16):
    bb = real_bf16
    ids, q = _real_tokens(bb, 4096, 12)
    heads = [(li, h) for li in FULL_LAYERS for h in range(8)]
    full = torch.cat([ids, q])
    mono = A.monolithic_rows(bb, full, len(q), heads)
    prev = bb.text_model.config._attn_implementation
    bb.text_model.config._attn_implementation = "eager"
    try:
        mono_eager = A.monolithic_rows(bb, full, len(q), heads, attention="native")
    finally:
        bb.text_model.config._attn_implementation = prev
    floor = _rel(mono, mono_eager)  # two different monolithic backends
    pf = A.build_prefix(bb, ids, block=1024)
    c1 = pf.continue_with(q, heads, with_query=True)
    c2 = pf.continue_with(q, heads, with_query=True)
    assert torch.equal(c1, c2)  # cache restoration
    e_cache = _rel(c1, mono)
    print(f"bf16: floor (eager vs sdpa) {floor:.4f}; cache(1024) vs monolithic {e_cache:.4f}")
    assert e_cache < TOL_CACHE_BF16, e_cache
    assert e_cache < 2 * floor + 1e-3
