"""Test di ar.indexer.head (M3-S10-T1): solo CPU, tensori piccoli."""

from __future__ import annotations

import pytest
import torch

from ar.indexer.head import IndexerHead


def _n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_parametri_default_come_docs_05():
    h = IndexerHead()
    # docs/05 §7: ~2,3M (query 2,1M, key 0,13M, pesi 0,02M). Conteggio esatto senza bias:
    # 1024*2048 + 1024*128 + 1024*16 + 1024 (RMSNorm) = 2.245.632. L'"~2,3M" del doc e'
    # un arrotondamento: tolleranza 2,2-2,4M, e le tre componenti vicine alle cifre del doc.
    assert 2_200_000 <= _n_params(h) <= 2_400_000
    assert _n_params(h.w_q) == 1024 * 16 * 128 == 2_097_152  # ~2,1M
    assert _n_params(h.w_k) == 1024 * 128 == 131_072  # ~0,13M
    assert _n_params(h.w_w) == 1024 * 16 == 16_384  # ~0,02M


def test_key_mlp_circa_un_milione():
    h = IndexerHead(key_mlp=True)
    assert 0.9e6 <= _n_params(h.w_k) <= 1.2e6


def test_forme():
    h = IndexerHead(hidden=32, n_heads=4, dim=8)
    x = torch.randn(10, 32)
    assert h.keys(x).shape == (10, 8)
    q, w = h.queries(x)
    assert q.shape == (10, 4, 8) and w.shape == (10, 4)
    k = h.keys(torch.randn(25, 32))
    assert h.score(q, w, k).shape == (25,)


def test_hidden_bf16_ok_e_output_fp32():
    h = IndexerHead(hidden=32, n_heads=4, dim=8)
    x = torch.randn(6, 32).to(torch.bfloat16)
    assert h.keys(x).dtype == torch.float32
    q, w = h.queries(x)
    assert q.dtype == torch.float32 and w.dtype == torch.float32


@pytest.mark.parametrize("activation", ["relu", "linear"])
@pytest.mark.parametrize("chunk", [None, 1, 7, 100])
def test_score_coincide_con_doppio_ciclo(activation, chunk):
    torch.manual_seed(0)
    h = IndexerHead(hidden=16, n_heads=3, dim=5, activation=activation)
    q = torch.randn(4, 3, 5)
    w = torch.randn(4, 3)
    k = torch.randn(23, 5)
    atteso = torch.zeros(23)
    for s in range(23):
        for t in range(4):
            for j in range(3):
                d = float(q[t, j] @ k[s])
                atteso[s] += float(w[t, j]) * (max(d, 0.0) if activation == "relu" else d)
    got = h.score(q, w, k, chunk=chunk)
    torch.testing.assert_close(got, atteso, rtol=1e-5, atol=1e-5)


def test_score_usa_fp32_con_input_bf16():
    h = IndexerHead(hidden=16, n_heads=3, dim=5)
    q = torch.randn(4, 3, 5).bfloat16()
    w = torch.randn(4, 3).bfloat16()
    k = torch.randn(9, 5).bfloat16()
    assert h.score(q, w, k).dtype == torch.float32


@pytest.mark.parametrize("activation", ["relu", "linear"])
@pytest.mark.parametrize("per_question", [True, False])
def test_score_batch_uguale_a_score(activation, per_question):
    torch.manual_seed(1)
    h = IndexerHead(hidden=16, n_heads=3, dim=5, activation=activation)
    q = torch.randn(3, 6, 3, 5)
    w = torch.randn(3, 6, 3)
    w[1, 4:] = 0.0  # padding della seconda domanda (due token in meno)
    k = torch.randn(50, 5)
    got = h.score_batch(q, w, k, chunk=8, per_question=per_question)
    assert got.shape == (3, 50)
    for i in range(3):
        torch.testing.assert_close(got[i], h.score(q[i], w[i], k), rtol=1e-5, atol=1e-5)
    # il padding non cambia il punteggio: stessa domanda troncata a 4 token
    torch.testing.assert_close(got[1], h.score(q[1, :4], w[1, :4], k), rtol=1e-5, atol=1e-5)


def test_key_norm_l2_ha_norma_unitaria():
    h = IndexerHead(hidden=16, n_heads=2, dim=8, key_norm="rmsnorm+l2")
    k = h.keys(torch.randn(7, 16))
    torch.testing.assert_close(k.norm(dim=-1), torch.ones(7), rtol=1e-5, atol=1e-5)
    k0 = IndexerHead(hidden=16, n_heads=2, dim=8).keys(torch.randn(7, 16))
    assert not torch.allclose(k0.norm(dim=-1), torch.ones(7))


def test_argomenti_non_validi():
    with pytest.raises(ValueError):
        IndexerHead(key_norm="boh")
    with pytest.raises(ValueError):
        IndexerHead(activation="gelu")


def test_gradienti_solo_sui_parametri_dell_indexer():
    torch.manual_seed(2)
    h = IndexerHead(hidden=16, n_heads=2, dim=4, key_mlp=True)
    x = torch.randn(12, 16)  # hidden del backbone congelato: senza grad
    assert not x.requires_grad
    q, w = h.queries(x[:3])
    k = h.keys(x)
    h.score(q, w, k, chunk=5).pow(2).sum().backward()
    assert x.grad is None
    for nome, p in h.named_parameters():
        assert p.grad is not None and bool(p.grad.abs().sum() > 0), nome


def test_from_config_legge_configs():
    from ar.config import load

    cfg = load(verbose=False)
    h = IndexerHead.from_config(cfg)
    assert (h.n_heads, h.dim) == (cfg.indexer.query_heads, cfg.indexer.dim)
    assert h.hidden == cfg.backbone.hidden_size
    assert (h.key_norm, h.activation, h.key_mlp) == (
        cfg.indexer.key_norm,
        cfg.indexer.activation,
        cfg.indexer.key_mlp,
    )
    h2 = IndexerHead.from_config(cfg.indexer)  # anche la sola sezione indexer
    assert _n_params(h2) == _n_params(h)
