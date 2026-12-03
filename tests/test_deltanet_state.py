"""Tests for ``cr.model.deltanet_state`` (probe 3): state orientation and ``q^T S`` readout.

Small randomly initialized Qwen3.5 model, fp32, CPU, with key heads != value
heads (Hk=2, Hv=4: repeating q heads matters). Reference is the output of the
module's recurrent branch (input to the gated norm, captured via a hook) for
the LAST token: ``o_T = S_T^T q_T``.
Negative checks: transposed readout (``S q``) and unnormalized/unscaled q MUST
differ.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import cr  # noqa: E402
from cr.model import deltanet_state as DS  # noqa: E402
from cr.model.backbone import Backbone  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
N_TOKENS = 150
LAYERS = (0, 1, 2, 4, 5, 6)


@pytest.fixture(scope="module")
def bb():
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
        max_position_embeddings=512,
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


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(3)
    return torch.randint(0, 90, (N_TOKENS,), generator=g)


def _reference(bb, ids, layers):
    """Recurrent branch output (input to gated norm) of the last token, per layer."""
    captured = {}
    hooks = []
    for li in layers:
        mod = bb.layers[li].linear_attn

        def pre(m, args, kwargs, li=li, mod=mod):
            captured[li] = args[0].reshape(1, -1, mod.num_v_heads, mod.head_v_dim)[0, -1].clone()

        hooks.append(mod.norm.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with DS.capture_q(bb, layers) as qs, torch.no_grad():
            bb.encode(ids.unsqueeze(0))
        qs = {li: v.clone() for li, v in qs.items()}
    finally:
        for h in hooks:
            h.remove()
    return captured, qs


def test_readout_q_S_reproduces_recurrent_branch(bb, ids):
    states, info = DS.final_states(bb, ids, block=64, attention="manual", layers=LAYERS)
    assert info["start"] == 0 and states.shape == (len(LAYERS), 4, 16, 16)
    ref, qs = _reference(bb, ids, LAYERS)
    for i, li in enumerate(LAYERS):
        o = DS.read_state(qs[li][-1], states[i])  # [H, d_v]
        rel = lambda x: float((x - ref[li]).norm() / ref[li].norm())
        assert rel(o) < 1e-4, (li, rel(o))
        # negatives (values are small: compare relative norm): transposed and unscaled q
        o_t = torch.einsum("hk,hkv->hv", qs[li][-1], states[i].transpose(-1, -2))
        assert rel(o_t) > 0.1, "transposed readout must not reproduce the module"
        assert rel(DS.read_state(qs[li][-1] * 3.0, states[i])) > 0.5


def test_blockwise_state_matches_single_forward(bb, ids):
    a, _ = DS.final_states(bb, ids, block=64, attention="manual", layers=LAYERS)
    b, _ = DS.final_states(bb, ids, block=N_TOKENS, attention="manual", layers=LAYERS)
    assert torch.allclose(a, b, atol=2e-5, rtol=1e-4), (a - b).abs().max()


def test_beyond_limit_stream_starts_later(bb, ids):
    states, info = DS.final_states(bb, ids, block=64, attention="manual", limit=100, layers=LAYERS)
    assert info["start"] == N_TOKENS - 100
    tail, _ = DS.final_states(bb, ids[N_TOKENS - 100 :], block=64, attention="manual", layers=LAYERS)
    assert torch.allclose(states, tail)
