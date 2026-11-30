"""Test del riordino multi-vettore (funzioni pure, nessun dato su disco)."""

from __future__ import annotations

import numpy as np
import torch

from ar.indexer.head import IndexerHead
from ar.search import riordino as R


def _dati(t=5, h=4, d=8, s=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, d, generator=g)
    w = torch.randn(t, h, generator=g)  # con segno
    k = torch.randn(s, d, generator=g)
    return q, w, k


def test_t1_coincide_col_massimo_del_punteggio_per_token():
    """(a) con un solo vettore di query somma-poi-massimo e massimo-poi-somma coincidono."""
    for seed in range(5):
        q, w, k = _dati(t=1, seed=seed)
        head = IndexerHead(hidden=16, n_heads=4, dim=8)
        per_token = head.score(q, w, k)  # punteggio di produzione, [S]
        assert torch.allclose(R.punteggio_finestra_maxsim(q, w, k), per_token.max(), atol=1e-5)
        assert torch.allclose(R.g_per_token(q, w, k).sum(0), per_token, atol=1e-5)


def test_invarianza_per_padding_con_w_zero():
    """(b) vettori di query aggiunti con w = 0 (anche con q enormi) non cambiano il punteggio."""
    q, w, k = _dati(t=4)
    base = R.punteggio_finestra_maxsim(q, w, k)
    qp = torch.cat([q, 1e3 * torch.randn(3, q.shape[1], q.shape[2])])
    wp = torch.cat([w, torch.zeros(3, w.shape[1])])
    assert torch.allclose(R.punteggio_finestra_maxsim(qp, wp, k), base, atol=1e-5)
    # anche il padding dei token della finestra (maschera) e' invariante
    kf = torch.stack([k, k])
    kpad = torch.cat([kf, 1e3 * torch.randn(2, 5, k.shape[1])], dim=1)
    mask = torch.cat([torch.ones(2, k.shape[0], dtype=torch.bool), torch.zeros(2, 5, dtype=torch.bool)], dim=1)
    out = R.punteggi_finestre_maxsim(q, w, kpad, mask)
    assert torch.allclose(out, base.expand(2), atol=1e-5)


def test_prior_sposta_l_ordine_nel_verso_atteso():
    """(c) a MaxSim uguale vince il documento con prior maggiore; i punteggi diversi restano contano."""
    cand = [(0, 0, 96, 0.0), (1, 0, 96, 0.0), (2, 0, 96, 0.0)]
    punt = [1.0, 1.0, 0.0]
    lp = [-5.0, -1.0, -5.0]  # il documento 1 ha il prior migliore tra i due a pari punteggio
    lista, pp = R.riordina(cand, punt, lp, 3, lam=0.5)
    assert [c[0] for c in lista][:2] == [1, 0]
    assert pp[1] > pp[0]
    # lam = 0: nessuno spostamento, resta l'ordine di partenza a parita'
    lista0, _ = R.riordina(cand, punt, lp, 3, lam=0.0)
    assert [c[0] for c in lista0] == [0, 1, 2]
    # un prior grande puo' invertire anche un vantaggio piccolo: sigma e' la scala
    lista2, _ = R.riordina(cand[:2], [1.0, 1.01], [-0.0, -50.0], 2, lam=0.5)
    assert [c[0] for c in lista2] == [0, 1]


def test_k_zero_lascia_la_lista_invariata():
    """(d) K = 0 (e K negativo): stessa lista; K oltre la lunghezza: si usano tutte."""
    cand = [(i, i, i + 3, 0.0) for i in range(6)]
    punt = [3.0, 1.0, 2.0, 0.5, 9.0, 4.0]
    assert R.riordina(cand, punt, [0.0] * 6, 0)[0] == cand
    assert R.riordina(cand, [], [0.0] * 6, -3)[0] == cand
    assert R.riordina_s2(cand, [], 0) == cand
    ris, _ = R.riordina(cand, punt, [0.0] * 6, 100)
    assert [c[0] for c in ris] == [4, 5, 0, 2, 1, 3]


def test_oltre_k_resta_nell_ordine_rrf():
    cand = [(i, 0, 96, 0.0) for i in range(6)]
    punt = [0.0, 5.0, 1.0, 9.0, 9.0, 9.0]  # le voci oltre K=3 non devono contare
    ris, _ = R.riordina(cand, punt, [0.0] * 6, 3)
    assert [c[0] for c in ris] == [1, 2, 0, 3, 4, 5]


def test_parita_ordine_rrf():
    """(e) tutti i punteggi uguali (e prior uguale): l'ordine finale e' quello RRF, anche con S2."""
    cand = [(i % 3, i, i + 96, 0.1 * i) for i in range(10)]
    ris, pp = R.riordina(cand, [2.5] * 10, [-1.0, -1.0, -1.0], 10)
    assert ris == cand
    assert R.riordina_s2(cand, pp, 10) == cand
    ris4, pp4 = R.riordina(cand, [2.5] * 10, [-1.0, -1.0, -1.0], 4)
    assert ris4 == cand


def test_s2_rrf_fra_i_due_ranghi():
    cand = [(i, 0, 96, 0.0) for i in range(4)]
    # rango nuovo: [4, 3, 2, 1] -> con pesi 1:1 la somma dei reciproci e' simmetrica sui due estremi
    pp = [0.0, 1.0, 2.0, 3.0]
    s2 = R.riordina_s2(cand, pp, 4)
    # i punteggi 1/(60+r1)+1/(60+r2): (1,4)=(4,1) e (2,3)=(3,2) sono a pari; si vince per rango di produzione
    # 1/61+1/64 = 0,032018 contro 1/62+1/63 = 0,032002: gli estremi precedono i centrali
    assert [c[0] for c in s2] == [0, 3, 1, 2]


def _ingenuo(q, w, k):
    """Quattro cicli: sum_t max_s sum_j w[t,j] * relu(sum_d q[t,j,d] * k[s,d])."""
    t_, h_, d_ = q.shape
    tot = 0.0
    for t in range(t_):
        best = -np.inf
        for s in range(k.shape[0]):
            g = 0.0
            for j in range(h_):
                dot = 0.0
                for d in range(d_):
                    dot += float(q[t, j, d]) * float(k[s, d])
                g += float(w[t, j]) * max(dot, 0.0)
            best = max(best, g)
        tot += best
    return tot


def test_somma_prima_del_massimo_contro_implementazione_ingenua():
    """(f) la somma sulle teste e' PRIMA del massimo, sui token e' dopo; si distingue dal massimo per testa."""
    q, w, k = _dati(t=3, h=3, d=4, s=6, seed=3)
    atteso = _ingenuo(q.double(), w.double(), k.double())
    assert abs(float(R.punteggio_finestra_maxsim(q, w, k)) - atteso) < 1e-4
    # non e' (somma sui t di) somma_j max_s: sarebbe un altro numero
    per_testa = (torch.relu(q.reshape(-1, 4) @ k.T).view(3, 3, -1).max(dim=2).values * w).sum()
    assert abs(float(per_testa) - atteso) > 1e-3
    # e nemmeno il massimo della somma sui t (produzione), che per T > 1 e' piu' basso o uguale
    prod = float(IndexerHead(hidden=16, n_heads=3, dim=4).score(q, w, k).max())
    assert prod <= atteso + 1e-5


def test_batch_uguale_alle_singole_e_blocchi():
    q, w, k = _dati(t=4, s=10)
    kf = torch.stack([k + 0.1 * i for i in range(7)])
    batch = R.punteggi_finestre_maxsim(q, w, kf, blocco=3)
    singoli = torch.stack([R.punteggio_finestra_maxsim(q, w, kf[i]) for i in range(7)])
    assert torch.allclose(batch, singoli, atol=1e-5)
