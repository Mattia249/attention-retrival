"""Test di ``ar.model.stato_deltanet`` (sonda 3): orientamento dello stato e lettura ``q^T S``.

Modello Qwen3.5 piccolo a pesi casuali, fp32, CPU, con teste chiave != teste valore (Hk=2, Hv=4: la
ripetizione delle teste di q conta). Il riferimento e' l'uscita del ramo ricorrente del modulo
(ingresso della norma gated, catturato con un hook), per l'ULTIMO token: ``o_T = S_T^T q_T``.
Controlli negativi: la lettura trasposta (``S q``) e il q senza l2norm/scala DEVONO differire.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import ar  # noqa: E402
from ar.model import stato_deltanet as SD  # noqa: E402
from ar.model.backbone import Backbone  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
N_TOKEN = 150
LAYER = (0, 1, 2, 4, 5, 6)


@pytest.fixture(scope="module")
def bb():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tipi = (["linear_attention"] * 3 + ["full_attention"]) * 2
    cfg = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, layer_types=tipi,
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 50.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    )
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval()
    base = ar.config.load(CONFIG_DIR, verbose=False).backbone
    bcfg = dataclasses.replace(base, layer=8, dtype="float32", attn_impl="sdpa")
    b = Backbone.__new__(Backbone)
    b.da_modello(model, bcfg, attn_impl="sdpa")
    return b


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(3)
    return torch.randint(0, 90, (N_TOKEN,), generator=g)


def _riferimento(bb, ids, layers):
    """Uscita del ramo ricorrente (ingresso della norma gated) dell'ultimo token, per layer."""
    cat = {}
    hooks = []
    for l in layers:
        mod = bb.layers[l].linear_attn

        def pre(m, args, kwargs, l=l, mod=mod):
            cat[l] = args[0].reshape(1, -1, mod.num_v_heads, mod.head_v_dim)[0, -1].clone()

        hooks.append(mod.norm.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with SD.cattura_q(bb, layers) as qs, torch.no_grad():
            bb.encode(ids.unsqueeze(0))
        qs = {l: v.clone() for l, v in qs.items()}
    finally:
        for h in hooks:
            h.remove()
    return cat, qs


def test_lettura_q_S_riproduce_il_ramo_ricorrente(bb, ids):
    stati, info = SD.stati_finali(bb, ids, blocco=64, attenzione="manuale", layers=LAYER)
    assert info["inizio"] == 0 and stati.shape == (len(LAYER), 4, 16, 16)
    rif, qs = _riferimento(bb, ids, LAYER)
    for i, l in enumerate(LAYER):
        o = SD.lettura(qs[l][-1], stati[i])  # [H, d_v]
        rel = lambda x: float((x - rif[l]).norm() / rif[l].norm())
        assert rel(o) < 1e-4, (l, rel(o))
        # negativi (i valori sono piccoli: confronto in norma relativa): trasposta e q non normalizzato
        o_t = torch.einsum("hk,hkv->hv", qs[l][-1], stati[i].transpose(-1, -2))
        assert rel(o_t) > 0.1, "la lettura trasposta non deve riprodurre il modulo"
        assert rel(SD.lettura(qs[l][-1] * 3.0, stati[i])) > 0.5


def test_stato_a_blocchi_uguale_al_forward_unico(bb, ids):
    a, _ = SD.stati_finali(bb, ids, blocco=64, attenzione="manuale", layers=LAYER)
    b, _ = SD.stati_finali(bb, ids, blocco=N_TOKEN, attenzione="manuale", layers=LAYER)
    assert torch.allclose(a, b, atol=2e-5, rtol=1e-4), (a - b).abs().max()


def test_oltre_il_limite_il_flusso_parte_dopo(bb, ids):
    stati, info = SD.stati_finali(bb, ids, blocco=64, attenzione="manuale", limite=100, layers=LAYER)
    assert info["inizio"] == N_TOKEN - 100
    coda, _ = SD.stati_finali(bb, ids[N_TOKEN - 100 :], blocco=64, attenzione="manuale", layers=LAYER)
    assert torch.allclose(stati, coda)
