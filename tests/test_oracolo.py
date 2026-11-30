"""Test dell'oracolo del pool (funzioni pure, nessun dato su disco)."""

from __future__ import annotations

import itertools

from ar.eval import oracolo as O


def test_copertura_unione_e_sovrapposizioni():
    # oro [100, 200): due finestre che si sovrappongono tra loro coprono 100..180 = 80%
    f = [(10, 20, 90, 150), (18, 30, 140, 180)]
    assert O.copertura_unione(f, 100, 200) == 0.8
    assert O.copertura_unione([], 100, 200) == 0.0
    # una finestra fuori dall'oro non conta
    assert O.copertura_unione([(0, 5, 0, 50)], 100, 200) == 0.0


def test_distanza_oro():
    assert O.distanza_oro([], 100, 200) is None
    assert O.distanza_oro([(0, 5, 0, 60), (9, 12, 260, 300)], 100, 200) == 40
    assert O.distanza_oro([(0, 5, 0, 60), (9, 12, 150, 300)], 100, 200) == 0
    # bordi: finestra che finisce dove inizia l'oro -> distanza 0 (adiacente, non sovrapposta)
    assert O.distanza_oro([(0, 5, 0, 100)], 100, 200) == 0


def test_costo_token_conta_le_sovrapposizioni_una_volta():
    assert O.costo_token([(0, 10, 0, 1), (5, 15, 0, 1)]) == 15
    assert O.costo_token([]) == 0


def test_oracolo_senza_vincolo_di_budget_coincide_con_l_unione():
    f = [(0, 96, 0, 120), (90, 186, 110, 230)]
    cov, avido = O.oracolo_restituibile(f, 100, 200, budget=2048)
    assert cov == O.copertura_unione(f, 100, 200) == 1.0
    assert avido is False


def test_oracolo_esatto_sceglie_il_sottoinsieme_migliore_sotto_budget():
    # due finestre da 100 token coprono 60 e 30 caratteri dell'oro; il budget ne ammette una sola
    f = [(0, 100, 0, 160), (200, 300, 170, 200)]
    cov, avido = O.oracolo_restituibile(f, 100, 200, budget=100)
    assert avido is False
    assert abs(cov - 0.6) < 1e-9
    # con budget 200 si prendono entrambe
    cov2, _ = O.oracolo_restituibile(f, 100, 200, budget=200)
    assert abs(cov2 - 0.9) < 1e-9


def test_oracolo_esatto_contro_forza_bruta_su_casi_casuali():
    import random

    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 7)
        f = []
        for _ in range(n):
            a = rng.randint(0, 300)
            b = a + rng.randint(5, 60)
            c0 = a * 2 + rng.randint(-5, 5)
            f.append((a, b, c0, c0 + (b - a) * 2))
        cs, ce = 200, 500
        budget = rng.randint(10, 150)
        cov, avido = O.oracolo_restituibile(f, cs, ce, budget)
        assert not avido
        miglior = 0
        for k in range(len(f) + 1):
            for sott in itertools.combinations(f, k):
                if O.costo_token(sott) <= budget:
                    miglior = max(miglior, O._car_coperti(sott, cs, ce))
        assert abs(cov - miglior / (ce - cs)) < 1e-12


def test_oracolo_avido_oltre_il_limite_esatto_e_segnalato():
    f = [(i * 10, i * 10 + 10, i * 5, i * 5 + 5) for i in range(40)]
    cov, avido = O.oracolo_restituibile(f, 0, 200, budget=100, max_esatto=8)
    assert avido is True
    assert 0.0 < cov <= 1.0


def test_classi_dei_miss():
    # produzione ok
    assert O.classe_miss(0.6, 1.0, 1.0, 0) == "ok"
    # unione sotto soglia: vicina -> b, lontana -> a, nessuna finestra -> a
    assert O.classe_miss(0.0, 0.3, 0.3, 100) == "b"
    assert O.classe_miss(0.0, 0.0, 0.0, 900) == "a"
    assert O.classe_miss(0.0, 0.0, 0.0, None) == "a"
    # unione ok, restituibile ok ma produzione no -> ordinamento
    assert O.classe_miss(0.1, 0.9, 0.9, 0) == "c"
    # unione ok, ma non restituibile nel budget -> d
    assert O.classe_miss(0.1, 0.9, 0.3, 0) == "d"
    # soglia 0.9
    assert O.classe_miss(0.7, 0.95, 0.95, 0, soglia=0.9) == "c"
