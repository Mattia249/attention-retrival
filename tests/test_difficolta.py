"""Difficolta` BM25: finestre, posizioni, etichette, intervalli (corpus sintetico, offline)."""

from __future__ import annotations

import numpy as np
import pytest

from ar.eval import difficolta as d

FRASI_A = "Il consiglio approva il bilancio consolidato e la relazione sulla gestione. " * 12
GOLD = "La cometa Zorgonia compie un'orbita ellittica attorno alla stella Tarvos ogni sette anni. "
FRASI_B = "La societa distribuisce dividendi agli azionisti secondo lo statuto vigente. " * 12
TESTO_1 = FRASI_A + GOLD + FRASI_B
TESTO_2 = (
    "[[pagina 1]]\n" + "Gli investimenti in energia rinnovabile crescono ogni trimestre. " * 30
)


def _domanda(testo: str, frase: str, **extra) -> dict:
    a = testo.index(frase)
    return {
        "qid": "q1",
        "doc_id": "d1",
        "type": "puntuale",
        "lingua": "it",
        "question": "Ogni quanti anni la cometa Zorgonia compie l'orbita attorno a Tarvos?",
        "answer_char_spans": [[a, a + len(frase)]],
        "header_text": None,
        **extra,
    }


@pytest.fixture(scope="module")
def indice():
    dim = 300
    per_doc = {
        "d1": (TESTO_1, d.finestre_testo(TESTO_1, dim)),
        "d2": (TESTO_2, d.finestre_testo(TESTO_2, dim)),
    }
    return per_doc, d.IndiceFinestre.costruisci(per_doc, "it")


def test_finestre_contigue_e_senza_parole_spezzate():
    testo = "alfa beta gamma delta epsilon " * 20
    f = d.finestre_testo(testo, 50)
    assert f[0][0] == 0 and f[-1][1] == len(testo)
    assert all(f[i][1] == f[i + 1][0] for i in range(len(f) - 1))
    # il taglio cade su uno spazio (o a fine testo): nessuna parola spezzata
    assert all(testo[b - 1].isspace() or b == len(testo) or testo[b].isspace() for _, b in f)
    assert d.finestre_testo("", 10) == []
    with pytest.raises(ValueError):
        d.finestre_testo("x", 0)


def test_caratteri_da_token_usa_la_convenzione_del_repo():
    from ar.data.synth import CARATTERI_PER_TOKEN

    assert d.caratteri_da_token(512) == int(512 * CARATTERI_PER_TOKEN)


def test_marcatori_di_pagina_azzerati_con_offset_invariati():
    out = d.testo_indicizzabile(TESTO_2)
    assert len(out) == len(TESTO_2) and "pagina" not in out
    assert out[13:] == TESTO_2[13:]


def test_finestre_oro_e_span_che_a_cavallo():
    f = [(0, 10), (10, 20), (20, 30)]
    assert d.finestre_oro(f, [[3, 5]]) == [0]
    assert d.finestre_oro(f, [[8, 12]]) == [0, 1]  # a cavallo: entrambe
    assert d.finestre_oro(f, [[10, 20]]) == [1]  # semiaperto
    assert d.finestre_oro(f, [[2, 4], [25, 28]]) == [0, 2]


def test_spans_dato_toglie_lintestazione():
    testo = "Totale (m3) " + "x" * 200 + " 4.512 consumi"
    spans = [[0, 11], [212, 217]]
    assert d.spans_dato(testo, spans, "Totale (m3)") == [[212, 217]]
    assert d.spans_dato(testo, spans, None) == spans
    assert d.spans_dato(testo, [[0, 11]], "Totale (m3)") == [[0, 11]]  # uno solo: resta


def test_posizione_pessimistica_sui_pareggi():
    p = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert d.posizione(p, 2) == 4  # tutti a zero: non e` "prima"
    p = np.array([3.0, 1.0, 2.0, 1.0], dtype=np.float32)
    assert d.posizione(p, 0) == 1
    assert d.posizione(p, 2) == 2
    assert d.posizione(p, 1) == 4  # pareggio con la finestra 3
    assert d.posizione(p, 1, np.array([1, 2])) == 2  # nel sotto-insieme
    assert d.migliore_oro(p, [1, 2]) == 2
    assert d.migliore_oro(p, []) == 5  # nessuna finestra d'oro: oltre l'ultima


def test_etichette_alle_soglie():
    assert [d.etichetta(r) for r in (1, 5, 6, 50, 51)] == [
        "facile",
        "facile",
        "medio",
        "medio",
        "difficile",
    ]


def test_sovrapposizione():
    assert d.sovrapposizione(["a", "b", "a", "c"], ["a", "c", "z"]) == pytest.approx(2 / 3)
    assert d.sovrapposizione([], ["a"]) is None
    assert d.fascia_sovrapposizione(0.9).startswith(">=0.8")
    assert d.fascia_sovrapposizione(0.3) == "<0.5"
    assert d.fascia_sovrapposizione(None) == "n/d"


def test_wilson_e_bootstrap():
    lo, hi = d.wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60
    assert d.wilson(0, 10)[0] == 0.0 and d.wilson(10, 10)[1] == 1.0
    assert np.isnan(d.wilson(0, 0)[0])
    lo, hi = d.bootstrap_per_gruppo([1, 1, 0, 0, 1, 0], ["a", "a", "b", "b", "c", "c"], n=500)
    assert 0 <= lo <= 0.5 <= hi <= 1
    # tutti uguali: intervallo degenere
    assert d.bootstrap_per_gruppo([1.0] * 4, ["a", "a", "b", "b"], n=50) == (1.0, 1.0)


def test_domanda_trovata_e_in_cima(indice):
    per_doc, ind = indice
    testo = per_doc["d1"][0]
    dom = _domanda(testo, GOLD.strip())
    doc_range = ind.finestre_del_doc("d1")
    r = d.valuta_domanda(dom, testo, ind, doc_range)
    assert r["rank_corpus"] == 1 and r["rank_doc"] == 1
    assert r["difficolta"] == "facile"
    assert r["n_finestre_oro"] >= 1
    assert r["punteggio_oro"] == r["punteggio_massimo"] > 0
    assert 0.5 < r["sovrapposizione_finestra"] <= 1.0


def test_domanda_con_oro_sbagliato_e_difficile(indice):
    per_doc, ind = indice
    testo = per_doc["d1"][0]
    # span d'oro in un blocco di testo che non c'entra con la domanda
    dom = _domanda(testo, GOLD.strip())
    dom["answer_char_spans"] = [[len(testo) - 70, len(testo)]]  # in fondo al documento
    r = d.valuta_domanda(dom, testo, ind, ind.finestre_del_doc("d1"))
    assert r["rank_corpus"] > 1
    assert r["rank_doc"] <= r["rank_corpus"]
    assert r["difficolta"] in ("medio", "difficile")


def test_domanda_senza_termini_in_comune_e_all_ultimo_posto(indice):
    per_doc, ind = indice
    testo = per_doc["d1"][0]
    dom = _domanda(testo, GOLD.strip(), question="Xyzzy qwerty plugh?")
    r = d.valuta_domanda(dom, testo, ind, ind.finestre_del_doc("d1"))
    assert r["rank_corpus"] == len(ind)  # tutti a zero: posizione pessimistica
    assert r["difficolta"] == d.etichetta(len(ind))


def test_riepilogo_su_righe_sintetiche():
    righe = []
    for i in range(20):
        rank = 1 if i < 12 else (30 if i < 17 else 400)
        righe.append(
            {
                "doc_id": f"d{i % 4}",
                "type": "puntuale" if i % 2 else "tabella",
                "lingua": "it",
                "rank_corpus": rank,
                "rank_doc": max(1, rank // 2),
                "rank_corpus_dato": rank,
                "difficolta": d.etichetta(rank),
                "sovrapposizione_finestra": 0.9 if i < 12 else 0.4,
                "sovrapposizione_risposta": 0.7 if i < 12 else 0.1,
                "copia_banale": i < 12,
                "copia_risposta": i < 12,
            }
        )
    s = d.riepilogo(righe)
    t = s["totale"]
    assert t["n"] == 20
    assert t["recall_corpus"]["@1"]["valore"] == pytest.approx(0.6)
    assert t["recall_corpus"]["@100"]["valore"] == pytest.approx(0.85)
    assert t["recall_doc"]["@5"]["valore"] == pytest.approx(0.6)
    assert t["difficolta"] == {"facile": 12, "medio": 5, "difficile": 3}
    assert set(s["per_tipo"]) == {"puntuale", "tabella"}
    assert s["per_tipo"]["puntuale"]["n"] + s["per_tipo"]["tabella"]["n"] == 20
    assert s["copia_banale"]["n"] == 12
    assert s["copia_banale"]["etichette"]["facile"] == 12
    assert s["copia_banale"]["recall_corpus"]["@1"] == pytest.approx(1.0)
    assert s["copia_banale"]["recall_corpus_resto"]["@1"] == pytest.approx(0.0)
    lo, hi = t["recall_corpus"]["@1"]["wilson95"]
    assert lo < 0.6 < hi
