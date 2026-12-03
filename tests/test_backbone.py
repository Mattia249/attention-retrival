"""Tests for ``cr.model.backbone`` (M0-S1-T2).

The key numeric test runs on a **tiny randomly initialized model**: it verifies
the truncation logic without downloading anything and without a GPU. The test on
the real model is marked ``slow`` and skips if the checkpoint is not cached.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

import cr
from cr.config import BackboneCfg
from cr.model.backbone import Backbone

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
L_TINY = 3
N_LAYER_TINY = 6
LAYER_TYPES_TINY = [
    "linear_attention",
    "linear_attention",
    "full_attention",
    "linear_attention",
    "linear_attention",
    "full_attention",
]
CACHE_QWEN = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B"


def cfg_tiny(layer: int = L_TINY) -> BackboneCfg:
    """Real backbone config with reduced L: attention facts remain valid."""
    base = cr.config.load(CONFIG_DIR, verbose=False).backbone
    return dataclasses.replace(base, layer=layer, dtype="float32", attn_impl="eager")


@pytest.fixture
def tiny_full_model():
    """Small Qwen3_5 model, random weights, 6 layers (full attention at 2 and 5)."""
    pytest.importorskip("torch")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = Qwen3_5TextConfig(
        vocab_size=97,
        hidden_size=32,
        num_hidden_layers=N_LAYER_TINY,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=64,
        layer_types=list(LAYER_TYPES_TINY),
        max_position_embeddings=256,
    )
    import torch

    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval()
    ids = torch.randint(0, 90, (1, 24))
    with torch.no_grad():
        out = model(ids, output_hidden_states=True, use_cache=False)
    return model, ids, out


def test_encode_matches_hidden_states_L(tiny_full_model):
    """M0-S1-T2 acceptance criterion: encode == ``hidden_states[L]`` of the full model."""
    import torch

    model, ids, out = tiny_full_model  # intact model, identical weights by seed
    reference = out.hidden_states[L_TINY]
    n_layers_before = len(model.model.layers)

    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())

    assert len(bb.layers) == L_TINY, f"truncation must leave {L_TINY} layers"
    assert n_layers_before == N_LAYER_TINY
    assert torch.allclose(bb.encode(ids), reference, atol=1e-5), "encode != hidden_states[L]"
    assert bb.encode(ids).shape == reference.shape


def test_truncation_drops_lm_head(tiny_full_model):
    model, ids, _ = tiny_full_model
    assert hasattr(model, "lm_head"), "full model has an LM head"
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())
    assert not hasattr(bb.model, "lm_head"), "truncation must drop the LM head (docs/01)"


def test_backbone_is_frozen(tiny_full_model):
    import torch

    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())
    assert all(not p.requires_grad for p in bb.model.parameters()), "backbone remains frozen"
    h = bb.encode(torch.randint(0, 90, (1, 8)))
    assert not h.requires_grad


def test_full_attention_layers_below_L(tiny_full_model):
    """``full_attention_layers`` reads the config (V2): reports full layers below L."""
    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny(layer=4))
    assert bb.full_attention_layers() == [3], "below L=4 (0-based) only layer 3 is full"
    # model is now truncated to 4 layers: L=3 is still valid and leaves no heads
    bb.from_model(model, cfg_tiny(layer=3))
    assert bb.full_attention_layers() == []
    assert bb.n_question_head_kv() == (8, 2), "8 Q heads / 2 KV heads, from V1"


def test_unknown_layers_path_is_error(tiny_full_model):
    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    with pytest.raises(AttributeError, match="not found"):
        bb.from_model(model, dataclasses.replace(cfg_tiny(), layers_attr="model.layers.missing"))


def test_L_out_of_range_is_error(tiny_full_model):
    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    with pytest.raises(ValueError, match="out of range"):
        bb.from_model(model, cfg_tiny(layer=99))


def test_visual_tokens_not_yet_supported(tiny_full_model):
    import torch

    model, ids, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())
    with pytest.raises(NotImplementedError, match="M5-S14-T2"):
        bb.encode(ids, pixel_values=torch.zeros(1, 3, 8, 8))
    with pytest.raises(NotImplementedError, match="M1-S4-T2"):
        bb.encode_prefix(ids)


# --- on the real model (V1 already measured head_dim, GQA heads, and RoPE) ----------


@pytest.mark.slow
def test_real_model_encode_matches_hidden_states_L():
    if not CACHE_QWEN.exists():
        pytest.skip("Qwen/Qwen3.5-0.8B checkpoint not cached: run verification tests first")
    import torch
    from transformers import AutoModelForCausalLM

    cfg = cr.config.load(CONFIG_DIR, verbose=False)
    L = cfg.backbone.layer
    full_model = AutoModelForCausalLM.from_pretrained(
        cfg.backbone.model, dtype=torch.bfloat16, attn_implementation="eager"
    )
    ids = torch.arange(L * 64, dtype=torch.long).unsqueeze(0) % 90000
    with torch.no_grad():
        out = full_model(ids, output_hidden_states=True, use_cache=False)
    reference = out.hidden_states[L]

    bb = Backbone(cfg.backbone, attn_impl="eager")
    h = bb.encode(ids)
    assert h.shape == reference.shape
    # bf16: same tolerance as V3
    err = float((h - reference).abs().sum() / reference.abs().sum().clamp_min(1e-12))
    assert err <= 2e-2, f"encode != hidden_states[{L}]: relative error {err:.2e}"
    assert bb.full_attention_layers() == [3, 7, 11]
    assert bb.n_question_head_kv() == (8, 2)
    assert "lm_head" not in dict(bb.model.named_children())


def test_backbone_repr_reports_L_and_params(tiny_full_model):
    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())
    text = repr(bb)
    assert f"L={L_TINY}" in text and "params" in text
    assert os.linesep not in text


def test_truncated_copy_saved_and_reloaded_offline(tiny_full_model, tmp_path):
    """M0-S1-T2: truncated copy saved locally and reloaded offline (V12)."""
    import torch

    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny())
    ids = torch.randint(0, 97, (1, 40))
    h_orig = bb.encode(ids).clone()

    local = bb.save_copy(tmp_path / "truncated-L3.pt")
    assert local.is_file() and local.stat().st_size > 0

    loaded = Backbone.from_copy(local)
    assert loaded.L == L_TINY
    assert loaded.cfg.model == cfg_tiny().model
    assert len(loaded.layers) == L_TINY
    assert loaded.params == bb.params
    h_loaded = loaded.encode(ids)
    assert torch.allclose(h_orig, h_loaded, atol=1e-6)
    # no network access: loaded from local file
    assert "lm_head" not in dict(loaded.model.named_children())


def test_truncated_copy_records_L_in_bundle(tiny_full_model, tmp_path):
    import torch

    model, _, _ = tiny_full_model
    bb = Backbone.__new__(Backbone)
    bb.from_model(model, cfg_tiny(layer=4))
    local = bb.save_copy(tmp_path / "L4.pt")
    bundle = torch.load(local, weights_only=False)
    assert bundle["L"] == 4
    assert bundle["cfg"]["layer"] == 4
    assert bundle["attn_impl"] == "eager"
    assert bundle["layers_attr"] == cfg_tiny().layers_attr
