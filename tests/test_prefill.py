"""Tests for ``cr.model.prefill``: blockwise cached prefill, exact vs. single forward.

All tests run on CPU with a tiny randomly initialized Qwen3.5 model, fp32,
using the same layer pattern (GDN, GDN, GDN, full attention) as the real
backbone and more layers than the truncation depth L (mirroring reality: 24 in
config, 12 kept). Negative checks: resetting positions per block or creating a
fresh cache per block MUST differ, otherwise the test would miss the bug.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import cr  # noqa: E402
from cr.model import prefill as P  # noqa: E402
from cr.model.backbone import Backbone  # noqa: E402
from cr.train.hidden import window_plan  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
N_CONFIG = 12  # layers in the model config
L_TINY = 8  # kept layers: full attention at 3 and 7
N_TOKENS = 300
ATOL = 2e-5


@pytest.fixture(scope="module")
def bb():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * (N_CONFIG // 4)
    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=N_CONFIG,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=layer_types,
        max_position_embeddings=512,
        # partial rotation (8 channels) with high frequencies: positions genuinely matter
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
    bcfg = dataclasses.replace(base, layer=L_TINY, dtype="float32", attn_impl="sdpa")
    b = Backbone.__new__(Backbone)
    b.from_model(model, bcfg, attn_impl="sdpa")
    assert len(b.layers) == L_TINY < N_CONFIG
    return b


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 90, (N_TOKENS,), generator=g)


@pytest.fixture(scope="module")
def reference(bb, ids):
    with torch.no_grad():
        return bb.encode(ids.unsqueeze(0))[0].clone()


def _quiet(**kw):
    """Call ``encode_blocks_with_stats`` without the non-multiple-of-64 warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return P.encode_blocks_with_stats(**kw)


# --------------------------------------------------------------------------- equivalence


@pytest.mark.parametrize("attention", ["manual", "sdpa", "native"])
def test_block_37_matches_single_forward(bb, ids, reference, attention):
    """37 is not a multiple of 64: exercises gated-delta kernel padding; remainder is 4 tokens."""
    h, st = _quiet(bb=bb, ids=ids, block=37, attention=attention)
    assert h.shape == reference.shape
    assert st.n_blocks == 9 and st.n_streams == 1
    assert torch.allclose(h, reference, atol=ATOL, rtol=1e-4), (h - reference).abs().max()


@pytest.mark.parametrize("block", [64, 128, 299, 300, 1000])
def test_multiples_of_64_and_boundaries(bb, ids, reference, block):
    h, _ = _quiet(bb=bb, ids=ids, block=block, attention="manual")
    assert torch.allclose(h, reference, atol=ATOL, rtol=1e-4), (h - reference).abs().max()


def test_merged_1_token_tail_and_decode_branch(bb, reference, ids):
    n = 129  # 2 blocks of 64 + 1 token
    ref = reference[:n]
    x = ids[:n]
    assert P.block_plan(n, 64) == [(0, 64), (64, 129)]
    assert P.block_plan(n, 64, merge_tail=False) == [(0, 64), (64, 128), (128, 129)]
    h_merged, _ = _quiet(bb=bb, ids=x, block=64, attention="manual")
    assert torch.allclose(h_merged, ref, atol=ATOL, rtol=1e-4)
    # without merging, the final block takes the DeltaNet "decode" branch: must still match
    h_raw, st = _quiet(bb=bb, ids=x, block=64, attention="manual", merge_tail=False)
    assert st.n_blocks == 3
    assert torch.allclose(h_raw, ref, atol=ATOL, rtol=1e-4), (h_raw - ref).abs().max()


def test_sdpa_and_manual_attentions_match_with_prefix():
    from cr.model.prefill import _attention_manual, _attention_sdpa

    g = torch.Generator().manual_seed(3)
    q_len, p0, d = 21, 40, 16
    q = torch.randn(1, 8, q_len, d, generator=g)
    k = torch.randn(1, 2, p0 + q_len, d, generator=g)
    v = torch.randn(1, 2, p0 + q_len, d, generator=g)
    a = _attention_sdpa(q, k, v, 0.25)
    b = _attention_manual(
        q, k, v, 0.25, budget_bytes=2 * 4 * 4 * q_len * 30
    )  # 256-key blocks
    assert torch.allclose(a, b.reshape(a.shape), atol=1e-5), (a - b).abs().max()
    # smaller key block (256 min) makes no difference for kv < 256, but does for large kv
    q2 = torch.randn(1, 8, 30, d, generator=g)
    k2 = torch.randn(1, 2, 700 + 30, d, generator=g)
    v2 = torch.randn(1, 2, 700 + 30, d, generator=g)
    a2 = _attention_sdpa(q2, k2, v2, 0.25)
    b2 = _attention_manual(q2, k2, v2, 0.25, budget_bytes=1)  # minimum blocks (256)
    assert torch.allclose(a2, b2, atol=1e-5), (a2 - b2).abs().max()


# --------------------------------------------------------------------------- negative checks


def _run_broken(bb, ids, block, *, positions: str, cache: str):
    """Repeat the block loop with ONE defect, to verify the test catches it."""
    n = len(ids)
    out = torch.empty((n, 64))
    c = P._new_cache(bb)
    with P._installed_attention(bb, "manual", P.BUDGET_SCORE_BYTES):
        for a, b in P.block_plan(n, block):
            if cache == "fresh":
                c = P._new_cache(bb)
            pos = torch.arange(a, b) if positions == "absolute" else torch.arange(b - a)
            with torch.no_grad():
                bb.text_model(
                    input_ids=ids[a:b].unsqueeze(0),
                    position_ids=pos.unsqueeze(0),
                    attention_mask={"full_attention": None, "linear_attention": None},
                    cache=c,
                    use_cache=True,
                )
            out[a:b] = bb._captured.pop("h")[0]
    return out


def test_control_valid_loop_passes(bb, ids, reference):
    h = _run_broken(bb, ids, 64, positions="absolute", cache="single")
    assert torch.allclose(h, reference, atol=ATOL, rtol=1e-4)


def test_negative_reset_positions_per_block_differ(bb, ids, reference):
    h = _run_broken(bb, ids, 64, positions="reset", cache="single")
    assert (h - reference).abs().max() > 1e-2


def test_negative_fresh_cache_per_block_differs(bb, ids, reference):
    h = _run_broken(bb, ids, 64, positions="absolute", cache="fresh")
    assert (h[64:] - reference[64:]).abs().max() > 1e-2
    assert torch.allclose(h[:64], reference[:64], atol=ATOL, rtol=1e-4)  # first block is ok


def test_negative_zeroing_gdn_state_only_breaks_output(bb, ids, reference):
    """Attention alone does not carry the prefix: resetting DeltaNet state (fresh GDN cache) breaks."""
    from transformers import DynamicCache

    n = len(ids)
    c = P._new_cache(bb)
    out = torch.empty((n, 64))
    with P._installed_attention(bb, "manual", P.BUDGET_SCORE_BYTES):
        for a, b in P.block_plan(n, 64):
            fresh = P._new_cache(bb)
            for i, layer in enumerate(c.layers):  # keep only K/V (attention), reset GDN
                if hasattr(layer, "keys"):
                    fresh.layers[i] = layer
            c = fresh
            with torch.no_grad():
                bb.text_model(
                    input_ids=ids[a:b].unsqueeze(0),
                    position_ids=torch.arange(a, b).unsqueeze(0),
                    attention_mask={"full_attention": None, "linear_attention": None},
                    cache=c,
                    use_cache=True,
                )
            out[a:b] = bb._captured.pop("h")[0]
    assert isinstance(c, DynamicCache)
    assert (out[64:] - reference[64:]).abs().max() > 1e-3


# --------------------------------------------------------------------------- cache and attention


def test_cache_has_only_truncated_backbone_layers(bb):
    from transformers.cache_utils import LinearAttentionLayer

    c = P._new_cache(bb)
    assert len(c.layers) == L_TINY
    layer_types = bb.text_model.config.layer_types[:L_TINY]
    for layer, ltype in zip(c.layers, layer_types, strict=True):
        assert isinstance(layer, LinearAttentionLayer) == (ltype == "linear_attention")
    assert len(bb.text_model.config.layer_types) == N_CONFIG  # shared config is untouched


def test_installed_attention_restores_on_exit(bb, ids):
    cfg = bb.text_model.config
    prev = cfg._attn_implementation
    with P._installed_attention(bb, "manual", P.BUDGET_SCORE_BYTES):
        assert cfg._attn_implementation == P.ATTENTION_NAME
    assert cfg._attn_implementation == prev == "sdpa"
    # also when the block raises
    with (
        pytest.raises(RuntimeError, match="boom"),
        P._installed_attention(bb, "manual", P.BUDGET_SCORE_BYTES),
    ):
        raise RuntimeError("boom")
    assert cfg._attn_implementation == "sdpa"


def test_invalid_attention_raises(bb, ids):
    with pytest.raises(ValueError, match="attention"):
        P.encode_blocks(bb, ids[:10], attention="flash9")


# --------------------------------------------------------------------------- over limit


def test_over_limit_errors_by_default(bb, ids):
    with pytest.raises(ValueError, match="exceeds model position limit"):
        P.encode_blocks(bb, ids[:100], block=64, limit=99)
    h = P.encode_blocks(bb, ids[:100], block=64, limit=100, attention="manual")
    assert h.shape == (100, 64)  # n == limit: allowed


def test_unknown_policy_and_window_over_limit(bb, ids):
    with pytest.raises(ValueError, match="over_limit"):
        P.stream_plan(10, limit=5, over_limit="bogus")
    with pytest.raises(ValueError, match="max_window"):
        P.stream_plan(100, limit=50, over_limit="windows", max_window=60, overlap=5)


def test_extrapolate_is_single_stream_matching_single_forward(bb, ids, reference):
    h, st = _quiet(
        bb=bb, ids=ids, block=64, limit=100, over_limit="extrapolate", attention="manual"
    )
    assert st.n_streams == 1
    assert torch.allclose(h, reference, atol=ATOL, rtol=1e-4)


def test_windows_keep_copy_from_previous_window(bb, ids):
    n, win, ov = 100, 40, 10
    plan = window_plan(n, win, ov)
    assert plan == P.stream_plan(
        n, limit=win, over_limit="windows", max_window=win, overlap=ov
    )
    assert len(plan) == 3
    x = ids[:n]
    h, st = _quiet(
        bb=bb,
        ids=x,
        block=16,
        limit=win,
        over_limit="windows",
        max_window=win,
        overlap=ov,
        attention="manual",
    )
    assert st.n_streams == 3
    expected = torch.empty_like(h)
    independent = []
    with torch.no_grad():
        for start, end, keep_from in plan:
            w = bb.encode(x[start:end].unsqueeze(0))[0]
            independent.append(w)
            expected[keep_from:end] = w[keep_from - start :]
    assert torch.allclose(h, expected, atol=ATOL, rtol=1e-4), (h - expected).abs().max()
    # overlap property: the shared region holds the copy from the PREVIOUS window,
    # which differs from the one recomputed by the next window (less left context)
    (i0, _, _), (i1, _, t1) = plan[0], plan[1]
    next_win = independent[1][: t1 - i1]  # tokens [i1, t1) seen by the second window
    assert torch.allclose(h[i1:t1], independent[0][i1 - i0 : t1 - i0], atol=ATOL, rtol=1e-4)
    assert (h[i1:t1] - next_win).abs().max() > 1e-3


# --------------------------------------------------------------------------- plans and manifest


def test_typical_block_plan():
    assert P.block_plan(0, 8) == []
    assert P.block_plan(5, 8) == [(0, 5)]
    assert P.block_plan(1, 8) == [(0, 1)]
    assert P.block_plan(16, 8) == [(0, 8), (8, 16)]
    assert P.block_plan(17, 8) == [(0, 8), (8, 17)]  # 1-token tail merged
    with pytest.raises(ValueError):
        P.block_plan(5, 0)


def test_non_multiple_of_64_block_warns(bb, ids):
    with pytest.warns(UserWarning, match="multiple"):
        P.encode_blocks(bb, ids[:100], block=37, attention="manual")


def test_describe_method_in_manifest():
    d = P.describe_method(block=8192, over_limit="error", n_tokens=1000, limit=262144)
    assert d["method"] == "block_prefill" == P.METHOD
    assert d["block"] == 8192 and d["n_windows"] == 1
    assert d["window"] is None and d["overlap"] is None and not d["extrapolated"]

    f = P.describe_method(block=4096, over_limit="windows", n_tokens=600_000, limit=262144)
    assert f["n_windows"] > 1 and f["window"] == 262144 and f["overlap"] == 32768
    assert f["over_limit"] == "windows" and not f["extrapolated"]

    e = P.describe_method(block=8192, over_limit="extrapolate", n_tokens=600_000, limit=262144)
    assert e["n_windows"] == 1 and e["extrapolated"] and e["window"] is None

    short = P.describe_method(block=8192, over_limit="windows", n_tokens=1000, limit=262144)
    assert short["n_windows"] == 1 and short["window"] is None  # no windowing used


def test_stats(bb, ids):
    h, st = _quiet(bb=bb, ids=ids[:129], block=64, attention="manual")
    assert st.n_tokens == 129 and st.n_blocks == 2 and st.block == 64
    assert len(st.block_seconds) == 2 and st.block_tokens == [0, 64]
    assert st.peak_MiB is None  # CPU
    assert "block_seconds" not in st.to_dict() and "block_seconds" in st.to_dict(detail=True)
    assert isinstance(np.asarray(h[:2]), np.ndarray)
