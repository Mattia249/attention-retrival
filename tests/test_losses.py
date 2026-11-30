"""Test di ar.train.losses (M3-S10-T2): solo CPU, casi minimi."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from ar.indexer.head import IndexerHead
from ar.train.losses import (
    infonce_span,
    kl_document,
    smooth_scores,
    span_score,
    top_peaks,
)

# ------------------------------------------------------------------ smoothing e span


def _box_ingenuo(x: list[float], width: int) -> list[float]:
    r = width // 2
    return [
        sum(x[max(0, i - r) : i + r + 1]) / len(x[max(0, i - r) : i + r + 1]) for i in range(len(x))
    ]


def test_smooth_uguale_a_box_ingenuo_con_bordi_corti():
    torch.manual_seed(0)
    x = torch.randn(40)
    got = smooth_scores(x, width=15)
    torch.testing.assert_close(
        got, torch.tensor(_box_ingenuo(x.tolist(), 15)), atol=1e-5, rtol=1e-5
    )


def test_smooth_non_attraversa_i_confini_dei_documenti():
    x = torch.cat([torch.zeros(20), torch.full((20,), 100.0)])
    got = smooth_scores(x, doc_bounds=[0, 20, 40], width=15)
    assert torch.all(got[:20] == 0) and torch.allclose(got[20:], torch.tensor(100.0))
    # senza confini il valore sporca i due lati
    sporco = smooth_scores(x, width=15)
    assert sporco[19] > 0 and sporco[20] < 100
    # per documento = smoothing di ogni documento da solo
    y = torch.randn(40)
    per_doc = torch.cat([smooth_scores(y[:13], width=5), smooth_scores(y[13:], width=5)])
    torch.testing.assert_close(smooth_scores(y, doc_bounds=[0, 13, 40], width=5), per_doc)


def test_smooth_doc_bounds_non_valido():
    with pytest.raises(ValueError):
        smooth_scores(torch.zeros(10), doc_bounds=[0, 5, 9])


def test_smooth_maschera_token_esclusi():
    x = torch.tensor([1.0, 1.0, 1000.0, 1.0, 1.0])
    esc = torch.tensor([False, False, True, False, False])
    got = smooth_scores(x, exclude=esc, width=5)
    assert got[2] == -math.inf
    torch.testing.assert_close(got[[0, 1, 3, 4]], torch.ones(4))  # il 1000 non contribuisce


def test_smooth_e_differenziabile():
    x = torch.randn(30, requires_grad=True)
    smooth_scores(x, width=5).pow(2).sum().backward()
    assert x.grad is not None and bool(x.grad.abs().sum() > 0)


def test_span_score_massimo_semiaperto():
    s = torch.tensor([0.0, 5.0, 1.0, 9.0, 2.0])
    assert float(span_score(s, (0, 3))) == 5.0
    assert float(span_score(s, (2, 3))) == 1.0  # fine esclusa: il 9.0 a indice 3 non entra
    assert float(span_score(s, (2, 4))) == 9.0
    s[3] = -math.inf
    assert float(span_score(s, (3, 4))) == -math.inf
    with pytest.raises(ValueError):
        span_score(s, (3, 3))


def test_top_peaks_nms_e_zone_vietate():
    s = torch.zeros(300)
    s[50], s[60], s[200], s[120] = 5.0, 9.0, 7.0, 1.0
    pk = top_peaks(s, 3, separation=96)
    assert pk.tolist()[:2] == [60, 200]  # 50 e' soppresso da 60 (distanza < 96)
    assert 50 not in pk.tolist()
    pk2 = top_peaks(s, 2, separation=96, forbidden=[(0, 100)])
    assert pk2.tolist()[0] == 200
    s[:] = -math.inf
    assert top_peaks(s, 3).numel() == 0


# ------------------------------------------------------------------------- KL


def _label(idx, p, resid):
    return SimpleNamespace(topk_idx=tuple(idx), topk_p=tuple(p), residual_mass=resid)


def _target(n, idx, p, resid):
    t = torch.full((n,), resid / (n - len(idx)))
    t[list(idx)] = torch.tensor(p)
    return t


def test_kl_nulla_quando_studente_e_teacher_coincidono():
    idx, p, resid, n = [1, 4, 7], [0.5, 0.2, 0.2], 0.1, 10
    t = _target(n, idx, p, resid)
    assert abs(float(t.sum()) - 1.0) < 1e-6
    kl = kl_document(t.log(), _label(idx, p, resid))
    assert abs(float(kl)) < 1e-6
    # invariante alle traslazioni dei punteggi (non vincola il livello assoluto)
    assert abs(float(kl_document(t.log() + 123.0, _label(idx, p, resid)))) < 1e-4


def test_kl_positiva_se_diversi_e_scende_con_l_ottimizzazione():
    idx, p, resid, n = [1, 4, 7], [0.5, 0.2, 0.2], 0.1, 10
    lab = _label(idx, p, resid)
    s = torch.zeros(n, requires_grad=True)
    assert float(kl_document(s, lab).detach()) > 0.1
    opt = torch.optim.Adam([s], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        kl_document(s, lab).backward()
        opt.step()
    assert float(kl_document(s, lab).detach()) < 1e-3


def test_kl_con_maschera_e_rinormalizzazione():
    # il token 3 e' escluso: il target cade solo sui token validi e somma 1
    idx, p, resid = [1, 3], [0.4, 0.4], 0.2
    esc = torch.zeros(8, dtype=torch.bool)
    esc[3] = True
    # target = {1: 0.4, altri 6 validi: 0.2/6}, rinormalizzato su 0.4 + 0.2 = 0.6
    t = torch.full((8,), 0.2 / 6)
    t[1] = 0.4
    t[3] = 0.0
    t = t / t.sum()
    s = t.clamp_min(1e-30).log()
    assert abs(float(kl_document(s, _label(idx, p, resid), exclude=esc))) < 1e-6


def test_kl_target_vuoto():
    with pytest.raises(ValueError):
        kl_document(torch.zeros(5), _label([0], [0.0], 0.0))


# --------------------------------------------------------------------- InfoNCE


def _mk(punti, n=300, fondo=0.0):
    """Punteggi smussati sintetici: fondo piatto, picchi {indice: valore}."""
    s = torch.full((n,), fondo)
    for i, v in punti.items():
        s[i] = v
    return s


def test_infonce_preferisce_il_positivo():
    # un contesto: risposta a 100..110 con picco 5, un negativo difficile a 250 con 1
    buono = _mk({105: 5.0, 250: 1.0})
    cattivo = _mk({105: 1.0, 250: 5.0})
    l_buono, d_buono = infonce_span([[buono]], [0], [[(100, 110)]], tau=1.0)
    l_cattivo, d_cattivo = infonce_span([[cattivo]], [0], [[(100, 110)]], tau=1.0)
    assert float(l_buono) < float(l_cattivo)
    assert d_buono["acc_top1"] == 1.0 and d_cattivo["acc_top1"] == 0.0
    assert d_buono["pos_mean"] == 5.0 and d_buono["neg_mean"] < 5.0


def test_infonce_valore_atteso_a_mano():
    # positivo 2, negativo (a) 0 (unico: gli altri picchi sono -inf o nello span), tau 1
    s = torch.full((200,), -math.inf)
    s[10:20] = 2.0
    s[150] = 0.0
    loss, d = infonce_span([[s]], [0], [[(10, 20)]], tau=1.0, n_hard_same=3, n_cross_topk=0)
    assert float(loss) == pytest.approx(math.log(1 + math.exp(-2.0)), rel=1e-6)
    assert d["n_neg_mean"] == 1.0


def test_infonce_negativi_difficili_lontani_dalla_risposta():
    # il picco appena fuori dallo span (entro il margine) NON e' un negativo valido
    s = _mk({105: 3.0, 115: 100.0, 250: 1.0})
    loss, d = infonce_span([[s]], [0], [[(100, 110)]], tau=1.0, margin=96, n_cross_topk=0)
    assert d["acc_top1"] == 1.0  # 115 e' dentro span + margine: ignorato
    assert d["neg_mean"] < 3.0


def test_infonce_negativi_cross_contesto_per_la_stessa_domanda():
    # la domanda 0 (contesto 0) vede nel contesto 1 un picco alto: negativo (b)
    s00 = _mk({105: 2.0})
    s01 = _mk({77: 8.0})
    loss_c, d_c = infonce_span(
        [[s00, s01]], [0], [[(100, 110)]], tau=1.0, n_hard_same=0, n_cross_topk=1
    )
    assert d_c["acc_top1"] == 0.0 and d_c["margin_mean"] == pytest.approx(-6.0)
    loss_n, _ = infonce_span([[s00, None]], [0], [[(100, 110)]], tau=1.0, n_hard_same=1)
    assert float(loss_c) > float(loss_n)


def test_infonce_maschera_token_esclusi_mai_candidati():
    x = _mk({105: 2.0, 250: 1.0})
    x[200] = 999.0  # punteggio enorme su un token escluso
    esc = torch.zeros(300, dtype=torch.bool)
    esc[200] = True
    sm = smooth_scores(x, exclude=esc, width=15)
    assert sm[200] == -math.inf
    _, d = infonce_span([[sm]], [0], [[(100, 110)]], tau=1.0, n_cross_topk=0)
    assert d["acc_top1"] == 1.0 and d["neg_mean"] < 100.0
    # positivo interamente escluso: domanda scartata, loss 0 con grad
    pos_esc = torch.zeros(300, dtype=torch.bool)
    pos_esc[100:110] = True
    sm2 = smooth_scores(x, exclude=pos_esc, width=1).requires_grad_()
    loss, d2 = infonce_span([[sm2]], [0], [[(100, 110)]], tau=1.0)
    assert d2["n_skipped"] == 1.0 and d2["n_queries"] == 0.0
    assert float(loss) == 0.0
    loss.backward()  # non deve sollevare


def test_infonce_piu_span_e_piu_domande():
    a = _mk({105: 4.0, 160: 3.0, 280: 1.0})  # contesto 0, risposta in due span
    b = _mk({40: 6.0, 200: 0.5})  # contesto 1
    # domanda 0 -> contesto 0 (span (100,110) e (155,165)), domanda 1 -> contesto 1
    sm = [[a, b - 8.0], [a - 8.0, b]]
    loss, d = infonce_span(sm, [0, 1], [[(100, 110), (155, 165)], [(35, 45)]], tau=0.5)
    assert d["n_queries"] == 2.0 and d["acc_top1"] == 1.0
    assert math.isfinite(float(loss))


def test_infonce_loss_scende_con_l_ottimizzazione_di_punteggi_sintetici():
    torch.manual_seed(0)
    n = 400
    # punteggi grezzi indipendenti per ogni coppia (domanda, contesto): raw[i][c]
    raw = [[torch.randn(n, requires_grad=True) for _ in range(2)] for _ in range(2)]
    spans = [(100, 110), (250, 260)]
    opt = torch.optim.Adam([t for row in raw for t in row], lr=0.1)

    def passo():
        sm = [[smooth_scores(t, width=15) for t in row] for row in raw]
        return infonce_span(sm, [0, 1], [[spans[0]], [spans[1]]], tau=0.5)

    l0, d0 = passo()
    for _ in range(60):
        opt.zero_grad()
        loss, _ = passo()
        loss.backward()
        opt.step()
    l1, d1 = passo()
    assert float(l1) < float(l0) * 0.5
    assert d1["acc_top1"] == 1.0 and d1["margin_mean"] > d0["margin_mean"]


def test_gradienti_solo_su_parametri_dell_indexer_end_to_end():
    torch.manual_seed(3)
    head = IndexerHead(hidden=16, n_heads=2, dim=4)
    ctx = [torch.randn(120, 16), torch.randn(90, 16)]  # hidden congelati
    dom = torch.randn(5, 16)
    q, w = head.queries(dom)
    sm = []
    for c in ctx:
        sc = head.score(q, w, head.keys(c), chunk=32)
        sm.append(smooth_scores(sc, width=7))
    loss, _ = infonce_span([[sm[0], sm[1]]], [0], [[(40, 48)]], tau=0.3, window=16, margin=16)
    loss.backward()
    assert all(not c.requires_grad and c.grad is None for c in ctx)
    for nome, p in head.named_parameters():
        assert p.grad is not None and bool(p.grad.abs().sum() > 0), nome
