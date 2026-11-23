"""Test di ``ar.model.backbone`` (M0-S1-T2).

Il test numerico chiave gira su un **modello piccolo a inizializzazione casuale**:
verifica la logica di troncamento senza scaricare nulla e senza GPU. Il test sul
modello reale e` marcato ``gpu`` e salta se il checkpoint non e` in cache.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

import ar
from ar.config import BackboneCfg
from ar.model.backbone import Backbone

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
    """Config del backbone reale, con L ridotto: i fatti di ``attention`` restano validi."""
    base = ar.config.load(CONFIG_DIR, verbose=False).backbone
    return dataclasses.replace(base, layer=layer, dtype="float32", attn_impl="eager")


@pytest.fixture
def modello_tiny_intero():
    """Modello Qwen3_5 piccolo, pesi casuali, 6 layer (3 di attenzione piena in 2 e 5)."""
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


def test_encode_coincide_con_hidden_states_L(modello_tiny_intero):
    """Criterio di accettazione di M0-S1-T2: encode == ``hidden_states[L]`` del modello intero."""
    import torch

    model, ids, out = modello_tiny_intero  # modello integro, pesi identici per seed
    riferimento = out.hidden_states[L_TINY]
    n_layer_prima = len(model.model.layers)

    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())

    assert len(bb.layers) == L_TINY, f"il troncamento deve lasciare {L_TINY} layer"
    assert n_layer_prima == N_LAYER_TINY
    assert torch.allclose(bb.encode(ids), riferimento, atol=1e-5), "encode != hidden_states[L]"
    assert bb.encode(ids).shape == riferimento.shape


def test_il_troncamento_scarta_la_lm_head(modello_tiny_intero):
    model, ids, _ = modello_tiny_intero
    assert hasattr(model, "lm_head"), "il modello intero ha la LM head"
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())
    assert not hasattr(bb.model, "lm_head"), "il troncamento deve scartare la LM head (docs/01)"


def test_il_backbone_e_congelato(modello_tiny_intero):
    import torch

    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())
    assert all(not p.requires_grad for p in bb.model.parameters()), "il backbone resta congelato"
    h = bb.encode(torch.randint(0, 90, (1, 8)))
    assert not h.requires_grad


def test_layer_di_attenzione_piena_sotto_L(modello_tiny_intero):
    """``full_attention_layers`` legge la config (V2): indica i layer pieni sotto L."""
    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny(layer=4))
    assert bb.full_attention_layers() == [3], "sotto L=4 (0-based) solo il layer 3 e` pieno"
    # il modello e` ora troncato a 4 layer: L=3 e` ancora ammissibile e non lascia teste
    bb.da_modello(model, cfg_tiny(layer=3))
    assert bb.full_attention_layers() == []
    assert bb.n_question_head_kv() == (8, 2), "8 teste Q / 2 KV, da V1"


def test_percorso_dei_layer_sconosciuto_e_errore(modello_tiny_intero):
    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    with pytest.raises(AttributeError, match="non trovato"):
        bb.da_modello(model, dataclasses.replace(cfg_tiny(), layers_attr="model.layers.assenti"))


def test_L_fuori_range_e_errore(modello_tiny_intero):
    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    with pytest.raises(ValueError, match="fuori range"):
        bb.da_modello(model, cfg_tiny(layer=99))


def test_token_visivi_non_sono_ancora_supportati(modello_tiny_intero):
    import torch

    model, ids, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())
    with pytest.raises(NotImplementedError, match="M5-S14-T2"):
        bb.encode(ids, pixel_values=torch.zeros(1, 3, 8, 8))
    with pytest.raises(NotImplementedError, match="M1-S4-T2"):
        bb.encode_prefix(ids)


# --- sul modello reale (V1 ha gia` misurato head_dim, teste GQA e RoPE) --------------


@pytest.mark.slow
def test_encode_del_modello_reale_coincide_con_hidden_states_L():
    if not CACHE_QWEN.exists():
        pytest.skip("checkpoint Qwen/Qwen3.5-0.8B non in cache: eseguire prima i test di verifica")
    import torch
    from transformers import AutoModelForCausalLM

    cfg = ar.config.load(CONFIG_DIR, verbose=False)
    L = cfg.backbone.layer
    interi = AutoModelForCausalLM.from_pretrained(
        cfg.backbone.model, dtype=torch.bfloat16, attn_implementation="eager"
    )
    ids = torch.arange(L * 64, dtype=torch.long).unsqueeze(0) % 90000
    with torch.no_grad():
        out = interi(ids, output_hidden_states=True, use_cache=False)
    riferimento = out.hidden_states[L]

    bb = Backbone(cfg.backbone, attn_impl="eager")
    h = bb.encode(ids)
    assert h.shape == riferimento.shape
    # bf16: stessa tolleranza della V3
    err = float((h - riferimento).abs().sum() / riferimento.abs().sum().clamp_min(1e-12))
    assert err <= 2e-2, f"encode != hidden_states[{L}]: errore relativo {err:.2e}"
    assert bb.full_attention_layers() == [3, 7, 11]
    assert bb.n_question_head_kv() == (8, 2)
    assert "lm_head" not in dict(bb.model.named_children())


def test_rappresentazione_del_backbone_riporta_L_e_parametri(modello_tiny_intero):
    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())
    testo = repr(bb)
    assert f"L={L_TINY}" in testo and "parametri" in testo
    assert os.linesep not in testo


def test_copia_troncata_salvata_e_ricaricata_offline(modello_tiny_intero, tmp_path):
    """M0-S1-T2: copia troncata salvata in locale e ricaricata senza rete (V12)."""
    import torch

    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny())
    ids = torch.randint(0, 97, (1, 40))
    h_originale = bb.encode(ids).clone()

    locale = bb.salva_copia(tmp_path / "troncato-L3.pt")
    assert locale.is_file() and locale.stat().st_size > 0

    carico = Backbone.da_copia(locale)
    assert carico.L == L_TINY
    assert carico.cfg.model == cfg_tiny().model
    assert len(carico.layers) == L_TINY
    assert carico.parametri == bb.parametri
    h_carico = carico.encode(ids)
    assert torch.allclose(h_originale, h_carico, atol=1e-6)
    # nessun accesso alla rete: il caricamento avviene dal file locale
    assert "lm_head" not in dict(carico.model.named_children())


def test_copia_troncata_porta_con_se_L_e_scritta_nel_fardello(modello_tiny_intero, tmp_path):
    import torch

    model, _, _ = modello_tiny_intero
    bb = Backbone.__new__(Backbone)
    bb.da_modello(model, cfg_tiny(layer=4))
    locale = bb.salva_copia(tmp_path / "L4.pt")
    fardello = torch.load(locale, weights_only=False)
    assert fardello["L"] == 4
    assert fardello["cfg"]["layer"] == 4
    assert fardello["attn_impl"] == "eager"
    assert fardello["layers_attr"] == cfg_tiny().layers_attr
