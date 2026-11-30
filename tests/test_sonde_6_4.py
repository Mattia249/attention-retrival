"""Sonde 6 e 4 (scripts/sonda6_*.py, sonda4_verosimiglianza.py): funzioni pure su dati sintetici. Solo CPU, nessun modello.

Copre: normalizzazione dei termini, vista di 96 token, accuratezza a coppie con pareggi, punteggio di finestra con idf,
estrazione dei controlli (stesso bin, mai nella domanda), ordine S2 e RRF di ordini (coerenza con ``ar.search.riordino``),
criterio G, SHA delle coppie e individuazione dei token della domanda.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts"))

import sonda4_verosimiglianza as S4  # noqa: E402
import sonda6_comune as C  # noqa: E402
import sonda6_dev1 as DV  # noqa: E402
import sonda6_logit_lens as S6  # noqa: E402

from ar.search import riordino as R  # noqa: E402


def test_norm_term():
    assert S6.norm_term(" Motore") == "motore"
    assert S6.norm_term("Ġx") is None and S6.norm_term("ab") is None and S6.norm_term("a1b2") is None
    assert S6.norm_term("\n") is None and S6.norm_term("àèì") == "àèì"


def test_vista_96():
    assert C.vista(10, 106, 1000) == (10, 106)  # 96 token: invariata
    a, b = C.vista(500, 520, 1000)  # 20 token: estesa e centrata
    assert b - a == 96 and a <= 500 and b >= 520
    assert C.vista(0, 5, 1000) == (0, 96)  # clip a sinistra
    assert C.vista(995, 1000, 1000) == (904, 1000)  # clip a destra
    assert C.vista(0, 10, 50) == (0, 50)  # documento piu' corto


def test_acc_coppia_pareggi():
    assert list(C.acc_coppia([1, 1, 0], [0, 1, 1])) == [1.0, 0.5, 0.0]


def test_bootstrap_cluster_costante():
    m, lo, hi = C.bootstrap_cluster([1, 1, 1, 1], ["a", "a", "b", "c"], n_boot=50)
    assert m == lo == hi == 1.0


def test_punteggio_finestra_idf_e_presenza_come_insieme():
    idf = np.array([0.0, 1.0, 2.0, 4.0])
    termini = np.array([1, 3, 2], dtype=np.int32)
    w = np.array([1, 2], dtype=np.int32)
    assert S6.punteggio_finestra(termini, w, idf) == 3.0  # termini 1 e 2 presenti
    assert S6.punteggio_finestra(termini, w, None) == 2.0
    # controlli [R, k]
    assert S6.punteggio_finestra(np.array([[1, 3], [0, 3]], np.int32), w, idf).tolist() == [1.0, 0.0]


def test_idf_e_bin():
    df = np.array([0, 1, 2, 3, 4, 8], np.int32)
    assert S6.bin_df(df, np.arange(6)).tolist() == [0, 0, 1, 1, 2, 3]
    assert S6.idf_lingua(df, 9)[0] > S6.idf_lingua(df, 9)[5]


def test_controlli_stesso_bin_e_mai_nella_domanda():
    rng = np.random.default_rng(0)
    df = np.zeros(200, np.int32)
    df[10:60] = 1
    df[60:100] = 5
    pop = S6.popolazioni_controllo({"it": df})["it"]
    termini = np.array([12, 70, 80], np.int32)  # bin 0, 2, 2
    escl = np.array([13, 14, 71], np.int32)
    c = S6.estrai_controlli(rng, termini, df, pop, escl, n=20)
    assert c.shape == (20, 3)
    assert (df[c[:, 0]] == 1).all() and (df[c[:, 1:]] == 5).all()
    assert not set(c.ravel().tolist()) & (set(escl.tolist()) | set(termini.tolist()))


def test_top_termini_esclude_e_dedupe():
    torch = pytest.importorskip("torch")
    nid = torch.tensor([0, 1, 1, -1, 2, 3])  # i token 1 e 2 sono varianti dello stesso termine 1; token 3 non e' un termine
    delta = torch.tensor([5.0, 9.0, 8.0, 100.0, 7.0, 6.0])
    out = S6.top_termini(delta, nid, torch.tensor([2]), k=3)  # il termine 2 (token 4) e' nella domanda
    assert out.tolist() == [1, 3, 0]


def test_ordini_s2_coerenti_con_riordino():
    rng = np.random.default_rng(1)
    k = 20
    cand = [(0, i * 10, i * 10 + 5, 1.0) for i in range(k)]
    pp = rng.random(k)
    attesa = [tuple(x[:3]) for x in R.riordina_s2(cand, pp, k)]
    ind = DV.ordine_s2_indici(pp, k)
    assert [tuple(x[:3]) for x in DV.lista_da_indici(cand, ind, k)] == attesa
    # RRF(prod, nuovo) via ordine_rrf_di_ordini con ordine A = produzione coincide con S2 sul nuovo punteggio
    assert DV.ordine_rrf_di_ordini(np.arange(k), pp, k).tolist() == ind.tolist()
    # con A = S2 e B = lo stesso ordine (punteggio = -posizione), l'ordine non cambia
    pos = np.empty(k)
    pos[ind] = np.arange(k)
    assert DV.ordine_rrf_di_ordini(ind, -pos, k).tolist() == ind.tolist()


def test_criterio_G():
    def blocco(d_s2, d_p):
        return {"diff_vs_S2": d_s2, "diff_vs_prod": d_p}

    st = {"recall@2K": {"RRF(S2,nuovo)": blocco([1.5, 0.2, 2.8], [2.0, 0.0, 4.0]), "RRF(prod,nuovo)": blocco([0.5, -1, 2], [1, 0, 2]), "nuovo": blocco([-3, -4, -2], [-5, -6, -4])}}
    g = DV.criterio_G(st)
    assert g["RRF(S2,nuovo)"]["passa_G"] is True and g["RRF(prod,nuovo)"]["passa_G"] is False and g["nuovo"]["passa_G"] is False
    st["recall@2K"]["RRF(S2,nuovo)"] = blocco([1.5, -0.2, 2.8], [2.0, 0.0, 4.0])
    assert DV.criterio_G(st)["RRF(S2,nuovo)"]["passa_G"] is False
    st["recall@2K"]["RRF(S2,nuovo)"] = blocco([1.5, 0.2, 2.8], [-0.1, -2, 4.0])
    assert DV.criterio_G(st)["RRF(S2,nuovo)"]["passa_G"] is False  # calo vs produzione


def test_sha_coppie():
    if not C.COPPIE.is_file():
        pytest.skip("coppie assenti")
    assert C.verifica_sha() == C.SHA_COPPIE


def test_sovrapposta():
    p = {"doc": "d", "a": 100, "b": 196}
    assert C.sovrapposta({"doc": "d", "a": 150, "b": 246}, p)
    assert not C.sovrapposta({"doc": "d", "a": 196, "b": 292}, p)
    assert not C.sovrapposta({"doc": "e", "a": 100, "b": 196}, p)
    assert not C.sovrapposta(None, p)


def test_token_domanda_dopo_il_separatore():
    class Tok:  # tokenizzatore finto: una parola per token, lo spazio e' fuso con la parola successiva
        def __call__(self, testo, add_special_tokens=False, return_offsets_mapping=True):
            import re

            parti = [(m.start(), m.end()) for m in re.finditer(r"\s*\S+", testo)]
            return {"input_ids": list(range(len(parti))), "offset_mapping": parti}

    ids, n_sep = S4.ids_sep_domanda(Tok(), "\n\nQuery:", "Come stai oggi?")
    assert n_sep == 1 and len(ids) == 4  # "Query:" e' il separatore (1 token), poi 3 parole
    # lo spazio fuso con la prima parola non sposta il confine
    ids2, n2 = S4.ids_sep_domanda(Tok(), "\n\nUna domanda a cui il testo precedente risponde:", "Quale?")
    assert len(ids2) - n2 == 1
