"""Test di ``ar.model.prefill``: prefill a blocchi con cache, esatto rispetto al forward unico.

Tutto su CPU con un modello Qwen3.5 piccolo a pesi casuali, fp32, con lo stesso schema di layer
(GDN, GDN, GDN, attenzione piena) del backbone reale e piu' layer della L del troncamento (come
il vero: 24 nella config, 12 tenuti). Controlli negativi: con posizioni azzerate a ogni blocco o con
una cache nuova a ogni blocco il risultato DEVE differire, altrimenti il test non vedrebbe il bug.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ar  # noqa: E402
from ar.model import prefill as P  # noqa: E402
from ar.model.backbone import Backbone  # noqa: E402
from ar.train.hidden import piano_finestre  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
N_CONFIG = 12  # layer nella config del modello
L_TINY = 8  # layer tenuti: pieni a 3 e 7
N_TOKEN = 300
ATOL = 2e-5


@pytest.fixture(scope="module")
def bb():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tipi = (["linear_attention"] * 3 + ["full_attention"]) * (N_CONFIG // 4)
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
        layer_types=tipi,
        max_position_embeddings=512,
        # rotazione parziale (8 canali) con frequenze alte: le posizioni contano davvero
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
    base = ar.config.load(CONFIG_DIR, verbose=False).backbone
    bcfg = dataclasses.replace(base, layer=L_TINY, dtype="float32", attn_impl="sdpa")
    b = Backbone.__new__(Backbone)
    b.da_modello(model, bcfg, attn_impl="sdpa")
    assert len(b.layers) == L_TINY < N_CONFIG
    return b


@pytest.fixture(scope="module")
def ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 90, (N_TOKEN,), generator=g)


@pytest.fixture(scope="module")
def riferimento(bb, ids):
    with torch.no_grad():
        return bb.encode(ids.unsqueeze(0))[0].clone()


def _quiet(**kw):
    """Chiama ``codifica_a_blocchi`` senza il warning sul blocco non multiplo di 64."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return P.codifica_a_blocchi_con_stats(**kw)


# --------------------------------------------------------------------------- equivalenza


@pytest.mark.parametrize("attenzione", ["manuale", "sdpa", "nativa"])
def test_blocco_37_uguale_al_forward_unico(bb, ids, riferimento, attenzione):
    """37 non e' multiplo di 64: esercita il padding del kernel gated-delta; il resto e' 4 token."""
    h, st = _quiet(bb=bb, ids=ids, blocco=37, attenzione=attenzione)
    assert h.shape == riferimento.shape
    assert st.n_blocchi == 9 and st.n_flussi == 1
    assert torch.allclose(h, riferimento, atol=ATOL, rtol=1e-4), (h - riferimento).abs().max()


@pytest.mark.parametrize("blocco", [64, 128, 299, 300, 1000])
def test_blocchi_multipli_di_64_e_limiti(bb, ids, riferimento, blocco):
    h, _ = _quiet(bb=bb, ids=ids, blocco=blocco, attenzione="manuale")
    assert torch.allclose(h, riferimento, atol=ATOL, rtol=1e-4), (h - riferimento).abs().max()


def test_coda_di_un_token_fusa_e_ramo_decode(bb, riferimento, ids):
    n = 129  # 2 blocchi da 64 + 1 token
    ref = riferimento[:n]
    x = ids[:n]
    assert P.piano_blocchi(n, 64) == [(0, 64), (64, 129)]
    assert P.piano_blocchi(n, 64, unisci_coda=False) == [(0, 64), (64, 128), (128, 129)]
    h_fusa, _ = _quiet(bb=bb, ids=x, blocco=64, attenzione="manuale")
    assert torch.allclose(h_fusa, ref, atol=ATOL, rtol=1e-4)
    # senza fusione l'ultimo blocco prende il ramo "decode" del layer DeltaNet: deve restare uguale
    h_raw, st = _quiet(bb=bb, ids=x, blocco=64, attenzione="manuale", unisci_coda=False)
    assert st.n_blocchi == 3
    assert torch.allclose(h_raw, ref, atol=ATOL, rtol=1e-4), (h_raw - ref).abs().max()


def test_attenzioni_sdpa_e_manuale_coincidono_con_prefisso():
    from ar.model.prefill import _attenzione_manuale, _attenzione_sdpa

    g = torch.Generator().manual_seed(3)
    q_len, p0, d = 21, 40, 16
    q = torch.randn(1, 8, q_len, d, generator=g)
    k = torch.randn(1, 2, p0 + q_len, d, generator=g)
    v = torch.randn(1, 2, p0 + q_len, d, generator=g)
    a = _attenzione_sdpa(q, k, v, 0.25)
    b = _attenzione_manuale(
        q, k, v, 0.25, budget_bytes=2 * 4 * 4 * q_len * 30
    )  # blocchi di 256 chiavi
    assert torch.allclose(a, b.reshape(a.shape), atol=1e-5), (a - b).abs().max()
    # il blocco di chiavi piu' piccolo (256 minimo) non cambia nulla con kv < 256, ma kv grande si'
    q2 = torch.randn(1, 8, 30, d, generator=g)
    k2 = torch.randn(1, 2, 700 + 30, d, generator=g)
    v2 = torch.randn(1, 2, 700 + 30, d, generator=g)
    a2 = _attenzione_sdpa(q2, k2, v2, 0.25)
    b2 = _attenzione_manuale(q2, k2, v2, 0.25, budget_bytes=1)  # blocchi minimi (256)
    assert torch.allclose(a2, b2, atol=1e-5), (a2 - b2).abs().max()


# --------------------------------------------------------------------------- controlli negativi


def _esegui_rotto(bb, ids, blocco, *, posizioni: str, cache: str):
    """Ripete il ciclo a blocchi con UN difetto, per verificare che il test lo veda."""
    n = len(ids)
    out = torch.empty((n, 64))
    c = P._nuova_cache(bb)
    with P._attenzione_installata(bb, "manuale", P.BUDGET_SCORE_BYTES):
        for a, b in P.piano_blocchi(n, blocco):
            if cache == "nuova":
                c = P._nuova_cache(bb)
            pos = torch.arange(a, b) if posizioni == "assolute" else torch.arange(b - a)
            with torch.no_grad():
                bb.text_model(
                    input_ids=ids[a:b].unsqueeze(0),
                    position_ids=pos.unsqueeze(0),
                    attention_mask={"full_attention": None, "linear_attention": None},
                    cache=c,
                    use_cache=True,
                )
            out[a:b] = bb._catturato.pop("h")[0]
    return out


def test_controllo_il_ciclo_di_prova_corretto_passa(bb, ids, riferimento):
    h = _esegui_rotto(bb, ids, 64, posizioni="assolute", cache="unica")
    assert torch.allclose(h, riferimento, atol=ATOL, rtol=1e-4)


def test_negativo_posizioni_azzerate_a_ogni_blocco_differiscono(bb, ids, riferimento):
    h = _esegui_rotto(bb, ids, 64, posizioni="azzerate", cache="unica")
    assert (h - riferimento).abs().max() > 1e-2


def test_negativo_cache_nuova_a_ogni_blocco_differisce(bb, ids, riferimento):
    h = _esegui_rotto(bb, ids, 64, posizioni="assolute", cache="nuova")
    assert (h[64:] - riferimento[64:]).abs().max() > 1e-2
    assert torch.allclose(h[:64], riferimento[:64], atol=ATOL, rtol=1e-4)  # il primo blocco e' ok


def test_negativo_il_primo_blocco_senza_stato_ma_con_gdn_azzerata(bb, ids, riferimento):
    """Solo l'attenzione porta il prefisso: azzerare lo stato DeltaNet (cache GDN nuova) rompe."""
    from transformers import DynamicCache

    n = len(ids)
    c = P._nuova_cache(bb)
    out = torch.empty((n, 64))
    with P._attenzione_installata(bb, "manuale", P.BUDGET_SCORE_BYTES):
        for a, b in P.piano_blocchi(n, 64):
            fresca = P._nuova_cache(bb)
            for i, strato in enumerate(c.layers):  # tiene solo le K/V (attenzione), azzera i GDN
                if hasattr(strato, "keys"):
                    fresca.layers[i] = strato
            c = fresca
            with torch.no_grad():
                bb.text_model(
                    input_ids=ids[a:b].unsqueeze(0),
                    position_ids=torch.arange(a, b).unsqueeze(0),
                    attention_mask={"full_attention": None, "linear_attention": None},
                    cache=c,
                    use_cache=True,
                )
            out[a:b] = bb._catturato.pop("h")[0]
    assert isinstance(c, DynamicCache)
    assert (out[64:] - riferimento[64:]).abs().max() > 1e-3


# --------------------------------------------------------------------------- cache e attenzione


def test_la_cache_ha_solo_i_layer_del_backbone_troncato(bb):
    from transformers.cache_utils import LinearAttentionLayer

    c = P._nuova_cache(bb)
    assert len(c.layers) == L_TINY
    tipi = bb.text_model.config.layer_types[:L_TINY]
    for strato, tipo in zip(c.layers, tipi, strict=True):
        assert isinstance(strato, LinearAttentionLayer) == (tipo == "linear_attention")
    assert len(bb.text_model.config.layer_types) == N_CONFIG  # la config condivisa non e' toccata


def test_l_attenzione_installata_si_ripristina(bb, ids):
    cfg = bb.text_model.config
    prima = cfg._attn_implementation
    with P._attenzione_installata(bb, "manuale", P.BUDGET_SCORE_BYTES):
        assert cfg._attn_implementation == P.NOME_ATTENZIONE
    assert cfg._attn_implementation == prima == "sdpa"
    # anche se il blocco solleva
    with (
        pytest.raises(RuntimeError, match="boom"),
        P._attenzione_installata(bb, "manuale", P.BUDGET_SCORE_BYTES),
    ):
        raise RuntimeError("boom")
    assert cfg._attn_implementation == "sdpa"


def test_attenzione_non_valida(bb, ids):
    with pytest.raises(ValueError, match="attenzione"):
        P.codifica_a_blocchi(bb, ids[:10], attenzione="flash9")


# --------------------------------------------------------------------------- oltre il limite


def test_oltre_limite_errore_per_default(bb, ids):
    with pytest.raises(ValueError, match="oltre il limite"):
        P.codifica_a_blocchi(bb, ids[:100], blocco=64, limite=99)
    h = P.codifica_a_blocchi(bb, ids[:100], blocco=64, limite=100, attenzione="manuale")
    assert h.shape == (100, 64)  # n == limite: ammesso


def test_politica_sconosciuta_e_finestra_oltre_limite(bb, ids):
    with pytest.raises(ValueError, match="oltre_limite"):
        P.piano_flussi(10, limite=5, oltre_limite="boh")
    with pytest.raises(ValueError, match="finestra_max"):
        P.piano_flussi(100, limite=50, oltre_limite="finestre", finestra_max=60, sovrapposizione=5)


def test_estrapola_e_un_solo_flusso_e_uguale_al_forward_unico(bb, ids, riferimento):
    h, st = _quiet(
        bb=bb, ids=ids, blocco=64, limite=100, oltre_limite="estrapola", attenzione="manuale"
    )
    assert st.n_flussi == 1
    assert torch.allclose(h, riferimento, atol=ATOL, rtol=1e-4)


def test_finestre_tengono_la_copia_della_finestra_precedente(bb, ids):
    n, fin, sov = 100, 40, 10
    piano = piano_finestre(n, fin, sov)
    assert piano == P.piano_flussi(
        n, limite=fin, oltre_limite="finestre", finestra_max=fin, sovrapposizione=sov
    )
    assert len(piano) == 3
    x = ids[:n]
    h, st = _quiet(
        bb=bb,
        ids=x,
        blocco=16,
        limite=fin,
        oltre_limite="finestre",
        finestra_max=fin,
        sovrapposizione=sov,
        attenzione="manuale",
    )
    assert st.n_flussi == 3
    atteso = torch.empty_like(h)
    indipendenti = []
    with torch.no_grad():
        for inizio, fine, tieni in piano:
            w = bb.encode(x[inizio:fine].unsqueeze(0))[0]
            indipendenti.append(w)
            atteso[tieni:fine] = w[tieni - inizio :]
    assert torch.allclose(h, atteso, atol=ATOL, rtol=1e-4), (h - atteso).abs().max()
    # proprieta' della sovrapposizione: nella zona comune c'e' la copia della finestra PRECEDENTE,
    # che e' diversa da quella ricalcolata dalla finestra successiva (meno contesto a sinistra)
    (i0, _, _), (i1, _, t1) = piano[0], piano[1]
    successiva = indipendenti[1][: t1 - i1]  # token [i1, t1) visti dalla seconda finestra
    assert torch.allclose(h[i1:t1], indipendenti[0][i1 - i0 : t1 - i0], atol=ATOL, rtol=1e-4)
    assert (h[i1:t1] - successiva).abs().max() > 1e-3


# --------------------------------------------------------------------------- piani e manifest


def test_piano_blocchi_tipico():
    assert P.piano_blocchi(0, 8) == []
    assert P.piano_blocchi(5, 8) == [(0, 5)]
    assert P.piano_blocchi(1, 8) == [(0, 1)]
    assert P.piano_blocchi(16, 8) == [(0, 8), (8, 16)]
    assert P.piano_blocchi(17, 8) == [(0, 8), (8, 17)]  # coda di 1 fusa
    with pytest.raises(ValueError):
        P.piano_blocchi(5, 0)


def test_blocco_non_multiplo_di_64_avvisa(bb, ids):
    with pytest.warns(UserWarning, match="multiplo"):
        P.codifica_a_blocchi(bb, ids[:100], blocco=37, attenzione="manuale")


def test_descrizione_metodo_nel_manifest():
    d = P.descrizione_metodo(blocco=8192, oltre_limite="errore", n_token=1000, limite=262144)
    assert d["metodo"] == "prefill_a_blocchi" == P.METODO
    assert d["blocco"] == 8192 and d["n_finestre"] == 1
    assert d["finestra"] is None and d["sovrapposizione"] is None and not d["estrapolato"]

    f = P.descrizione_metodo(blocco=4096, oltre_limite="finestre", n_token=600_000, limite=262144)
    assert f["n_finestre"] > 1 and f["finestra"] == 262144 and f["sovrapposizione"] == 32768
    assert f["oltre_limite"] == "finestre" and not f["estrapolato"]

    e = P.descrizione_metodo(blocco=8192, oltre_limite="estrapola", n_token=600_000, limite=262144)
    assert e["n_finestre"] == 1 and e["estrapolato"] and e["finestra"] is None

    corto = P.descrizione_metodo(blocco=8192, oltre_limite="finestre", n_token=1000, limite=262144)
    assert corto["n_finestre"] == 1 and corto["finestra"] is None  # nessuna finestra usata


def test_statistiche(bb, ids):
    h, st = _quiet(bb=bb, ids=ids[:129], blocco=64, attenzione="manuale")
    assert st.n_token == 129 and st.n_blocchi == 2 and st.blocco == 64
    assert len(st.secondi_blocchi) == 2 and st.token_blocchi == [0, 64]
    assert st.picco_MiB is None  # CPU
    assert "secondi_blocchi" not in st.a_dict() and "secondi_blocchi" in st.a_dict(dettaglio=True)
    assert isinstance(np.asarray(h[:2]), np.ndarray)
