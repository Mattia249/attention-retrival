"""Fasi dopo il triage: decisione, riscrittura R1 e suoi controlli, verifica, giudice, campione. Nessuna rete."""

from __future__ import annotations

import importlib.util
import inspect
import json
import shutil
from pathlib import Path

import pytest

from ar.data import riparazione as R
from ar.data import riparazione_fasi as F

# ------------------------------------------------------------------------------------------- dati finti

CAND = [
    {
        "id": 1,
        "testo": "euro 2021 2022",
        "start": 0,
        "end": 14,
        "origine": "sopra",
        "contigua_succ": True,
    },
    {
        "id": 2,
        "testo": "Dec 23 Dec 22",
        "start": 15,
        "end": 28,
        "origine": "tabella",
        "contigua_succ": True,
    },
    {
        "id": 3,
        "testo": "mn Published",
        "start": 29,
        "end": 41,
        "origine": "tabella",
        "contigua_succ": False,
    },
    {
        "id": 4,
        "testo": "Altra riga",
        "start": 60,
        "end": 70,
        "origine": "tabella",
        "contigua_succ": False,
    },
]
TITOLI = [
    {"id": 1, "testo": "Spain", "origine": "intestazione_corrente"},
    {"id": 2, "testo": "Segmento Europa", "origine": "heading"},
]
ELLE = "Net revenues 1,234 1,100 1,050"


def _item(tipo: str = "tabella", **kw) -> dict:
    base = {
        "gid": "g001",
        "tipo": tipo,
        "lingua": "it",
        "domanda": "Quanto valgono i ricavi netti nel 2023?",
        "risposta": ELLE,
        "span": [100, 100 + len(ELLE)],
        "d3": False,
        "header_attuale": "Dec 23 Dec 22",
        "header_attuale_ids": [2],
        "cand_intestazione": CAND if tipo == "tabella" else [],
        "titoli": TITOLI,
        "meta": "Acme S.p.A. — Bilancio consolidato (2023)",
        "ctx_cieco": "prima " + ELLE + " dopo",
        "ctx_marcato": "prima ⟦" + ELLE + "⟧ dopo",
        "ctx_esteso": "Annual report signiﬁcant Segmento Europa ⟦" + ELLE + "⟧ dopo",
    }
    return {**base, **kw}


def _esiti(**kw) -> dict:
    """Esiti del triage di un item pulito, con eventuali sostituzioni."""
    base = {
        "T1": {"risposta": ELLE},
        "T2": {"autonoma": "si", "manca": "nulla"},
        "T3a": {"titolo": 2, "ambito": "gruppo"},
        "T3b": {"nomina": "non_applicabile"},
        "T4": {"tipo": "riga_tabella"},
        "T6": {"righe": [2]},
    }
    return {**base, **kw}


NELLO = {"stato": "nello_span"}


# ------------------------------------------------------------------------------------ decidi_triage


def test_pulito_non_produce_nulla():
    d = F.decidi_triage(_item(), _esiti(), NELLO)
    assert d == {
        "gid": "g001",
        "segnali": [],
        "scarta": None,
        "intestazione": None,
        "riscrivere": None,
        "giudice": [],
    }
    assert not F.da_giudicare(d)


@pytest.mark.parametrize("quale", ["d3", "T4_indice", "T4_pagina"])
def test_indice_scarta_e_ritorna_subito(quale):
    item = _item(d3=(quale == "d3"))
    esiti = _esiti(
        T4={
            "tipo": {"T4_indice": "indice", "T4_pagina": "numero_di_pagina"}.get(
                quale, "riga_tabella"
            )
        },
        T2={"autonoma": "no", "manca": "emittente"},  # non deve contare: regola a) ferma tutto
        T6={"righe": [3]},
    )
    d = F.decidi_triage(item, esiti, {"stato": "fuori"})
    assert d["scarta"] == "indice" and d["segnali"] == ["indice"]
    assert d["giudice"] == [] and d["intestazione"] is None and d["riscrivere"] is None
    assert not F.da_giudicare(d)


@pytest.mark.parametrize("stato", ["fuori", "non_letterale", "oltre_lo_span", "a_cavallo"])
def test_t1_con_difetto_e_segnale_e_motivo(stato):
    d = F.decidi_triage(_item("puntuale"), _esiti(), {"stato": stato})
    assert d["segnali"] == [f"t1_{stato}"] and d["giudice"] == [f"t1_{stato}"]
    assert F.da_giudicare(d)


def test_t1_non_trovato_conta_solo_sui_puntuali():
    p = F.decidi_triage(_item("puntuale"), _esiti(), {"stato": "non_trovato"})
    assert p["segnali"] == ["t1_non_trovato"] and p["giudice"] == ["t1_non_trovato"]
    t = F.decidi_triage(_item("tabella"), _esiti(), {"stato": "non_trovato"})
    assert (
        t["segnali"] == [] and t["giudice"] == []
    )  # sulle tabelle serve l'intestazione, non e' un difetto


def test_t1_mancante_non_passa_per_pulito():
    d = F.decidi_triage(_item(), _esiti(T1=None), F.calcola_p1("x" * 300, _item(), None))
    assert d["segnali"] == ["t1_mancante"] and d["giudice"] == ["t1_mancante"]
    assert F.decidi_triage(_item(), _esiti(), None)["segnali"] == ["t1_mancante"]


def test_calcola_p1_usa_posizione_t1():
    testo = "p" * 100 + ELLE + "s" * 100
    assert F.calcola_p1(testo, _item(), {"risposta": ELLE})["stato"] == "nello_span"
    assert F.calcola_p1(testo, _item(), {"risposta": "NON_TROVATO"})["stato"] == "non_trovato"
    assert F.calcola_p1(testo, _item(), None) == {"stato": "mancante"}


def test_intestazione_cambiata():
    d = F.decidi_triage(_item(), _esiti(T6={"righe": [3, 2, 2]}), NELLO)
    assert d["intestazione"] == {"ids": [2, 3], "span": [15, 41], "prima": [2]}
    assert d["segnali"] == ["intestazione_cambiata"] and d["giudice"] == ["intestazione"]
    assert F.da_giudicare(d)


def test_intestazione_uguale_all_attuale_non_fa_nulla():
    d = F.decidi_triage(_item(), _esiti(T6={"righe": [2]}), NELLO)
    assert d["intestazione"] is None and d["segnali"] == []
    # ids inesistenti vengono scartati: [2, 9] -> [2] = attuale
    assert F.decidi_triage(_item(), _esiti(T6={"righe": [9, 2]}), NELLO)["segnali"] == []
    # nessuna intestazione ne' prima ne' ora
    vuoto = _item(header_attuale_ids=[], header_attuale=None)
    assert F.decidi_triage(vuoto, _esiti(T6={"righe": []}), NELLO)["segnali"] == []


def test_intestazione_non_contigua():
    d = F.decidi_triage(_item(), _esiti(T6={"righe": [1, 3]}), NELLO)  # 1 e 3 non sono consecutive
    assert d["intestazione"] is None
    assert d["segnali"] == ["intestazione_non_contigua"] and d["giudice"] == [
        "intestazione_non_contigua"
    ]
    # consecutive ma non contigue nel testo (contigua_succ False): 3 e 4
    assert F.decidi_triage(_item(), _esiti(T6={"righe": [3, 4]}), NELLO)["segnali"] == [
        "intestazione_non_contigua"
    ]


def test_intestazione_assente():
    d = F.decidi_triage(_item(), _esiti(T6={"righe": []}), NELLO)
    assert d["segnali"] == ["intestazione_assente"] and d["giudice"] == ["intestazione_assente"]
    assert d["intestazione"] is None
    # tutti gli id sono inesistenti: dopo il filtro e' come "nessuna"
    assert F.decidi_triage(_item(), _esiti(T6={"righe": [9]}), NELLO)["segnali"] == [
        "intestazione_assente"
    ]


def test_intestazione_ignorata_senza_t6_valido_o_per_i_puntuali():
    assert F.decidi_triage(_item(), _esiti(T6=None), NELLO)["segnali"] == []
    assert (
        F.decidi_triage(_item(), _esiti(T6={"righe": ["2"]}), NELLO)["segnali"] == []
    )  # non valido
    assert F.decidi_triage(_item("puntuale"), _esiti(T6={"righe": [3]}), NELLO)["segnali"] == []
    assert (
        F.decidi_triage(_item(cand_intestazione=[]), _esiti(T6={"righe": [3]}), NELLO)["segnali"]
        == []
    )


def test_autonomia_riscrittura_con_manca():
    d = F.decidi_triage(_item(), _esiti(T2={"autonoma": "no", "manca": "emittente"}), NELLO)
    assert d["riscrivere"] == {
        "motivi": ["autonomia"],
        "manca": "emittente",
        "ambito": None,
        "titolo": None,
    }
    assert d["scarta"] is None and d["segnali"] == [] and d["giudice"] == []
    assert F.da_giudicare(d)  # la riscrittura da sola manda al giudice


@pytest.mark.parametrize("manca", ["altro", "nulla"])
def test_autonomia_dubbia_non_riscrive(manca):
    d = F.decidi_triage(_item(), _esiti(T2={"autonoma": "no", "manca": manca}), NELLO)
    assert d["riscrivere"] is None
    assert d["segnali"] == ["autonomia_dubbia"] and d["giudice"] == ["autonomia_dubbia"]


def test_autonomia_si_non_fa_nulla():
    d = F.decidi_triage(_item(), _esiti(T2={"autonoma": "si", "manca": "anno"}), NELLO)
    assert d["riscrivere"] is None and d["segnali"] == []


@pytest.mark.parametrize(
    ("nomina", "attesa"),
    [("no", True), ("si", False), ("non_applicabile", False), ("incerto", False)],
)
def test_ambito_solo_con_t3b_no(nomina, attesa):
    esiti = _esiti(T3a={"titolo": 2, "ambito": "segmento"}, T3b={"nomina": nomina})
    d = F.decidi_triage(_item(), esiti, NELLO)
    if attesa:
        assert d["riscrivere"] == {
            "motivi": ["ambito"],
            "manca": None,  # T2 e' autonoma: manca si imposta solo con il motivo autonomia
            "ambito": "segmento",
            "titolo": "Segmento Europa",
        }
    else:
        assert d["riscrivere"] is None


def test_ambito_gruppo_o_non_chiaro_non_conta_e_titolo_zero_e_none():
    for ambito in ("gruppo", "non_chiaro"):
        esiti = _esiti(T3a={"titolo": 2, "ambito": ambito}, T3b={"nomina": "no"})
        assert F.decidi_triage(_item(), esiti, NELLO)["riscrivere"] is None
    esiti = _esiti(T3a={"titolo": 0, "ambito": "controllata_paese"}, T3b={"nomina": "no"})
    r = F.decidi_triage(_item(), esiti, NELLO)["riscrivere"]
    assert r["titolo"] is None and r["ambito"] == "controllata_paese"


def test_autonomia_e_ambito_insieme():
    esiti = _esiti(
        T2={"autonoma": "no", "manca": "segmento"},
        T3a={"titolo": 1, "ambito": "societa_singola"},
        T3b={"nomina": "no"},
    )
    r = F.decidi_triage(_item(), esiti, NELLO)["riscrivere"]
    assert r == {
        "motivi": ["autonomia", "ambito"],
        "manca": "segmento",
        "ambito": "societa_singola",
        "titolo": "Spain",
    }


@pytest.mark.parametrize("stato", ["fuori", "a_cavallo", "non_trovato", "mancante"])
def test_riscrittura_non_ammissibile_se_t1_non_e_nello_span(stato):
    esiti = _esiti(T2={"autonoma": "no", "manca": "oggetto"})
    d = F.decidi_triage(_item("tabella"), esiti, {"stato": stato})
    assert d["riscrivere"] is None and d["scarta"] is None  # la riscrittura non scarta mai da sola
    assert (
        "riscrittura_non_ammissibile" in d["segnali"] and "difetto_non_riparabile" in d["giudice"]
    )
    assert F.da_giudicare(d)


def test_motivi_per_il_giudice_unici_e_in_ordine():
    esiti = _esiti(T6={"righe": []}, T2={"autonoma": "no", "manca": "nulla"})
    d = F.decidi_triage(_item("tabella"), esiti, {"stato": "fuori"})
    assert d["giudice"] == ["t1_fuori", "intestazione_assente", "autonomia_dubbia"]
    assert len(d["giudice"]) == len(set(d["giudice"]))


def test_da_giudicare_e_campione():
    assert not F.da_giudicare(
        {"scarta": None, "giudice": [], "intestazione": None, "riscrivere": None}
    )
    assert F.da_giudicare(
        {"scarta": None, "giudice": ["t1_fuori"], "intestazione": None, "riscrivere": None}
    )
    assert F.da_giudicare(
        {"scarta": None, "giudice": [], "intestazione": {"ids": [2]}, "riscrivere": None}
    )
    assert F.da_giudicare(
        {"scarta": None, "giudice": [], "intestazione": None, "riscrivere": {"motivi": ["ambito"]}}
    )
    assert not F.da_giudicare(
        {"scarta": "indice", "giudice": ["t1_fuori"], "intestazione": None, "riscrivere": None}
    )


def test_campione_puliti_riproducibile_e_indipendente_dall_ordine():
    gids = [f"i{n:04d}" for n in range(1, 101)]
    a = F.campione_puliti(gids)
    assert len(a) == 10 and a == sorted(a) and set(a) <= set(gids)
    assert F.campione_puliti(list(reversed(gids))) == a
    assert (
        F.campione_puliti(set(gids)) == a
    )  # un set non ha un ordine stabile da un processo all'altro
    assert F.campione_puliti(gids, seme=1) != a
    assert (
        F.campione_puliti(gids, quota=0.25) != a and len(F.campione_puliti(gids, quota=0.25)) == 25
    )


def test_campione_puliti_arrotondamento_e_casi_limite():
    assert len(F.campione_puliti([f"g{n}" for n in range(3)])) == 1  # almeno uno se c'e' qualcuno
    assert len(F.campione_puliti([f"g{n}" for n in range(25)])) == 2  # round(2.5) = 2
    assert F.campione_puliti([]) == [] and F.campione_puliti(["g1"], quota=0) == []
    assert F.campione_puliti(["g1", "g1"]) == ["g1"]
    assert len(F.campione_puliti(["g1", "g2"], quota=5.0)) == 2  # mai piu' degli item


def test_scegli_per_giudice_unisce_azione_campione_e_controlli():
    pulito = {"scarta": None, "giudice": [], "intestazione": None, "riscrivere": None}
    azioni = {
        "i0001": {**pulito, "giudice": ["t1_fuori"]},
        "i0002": {**pulito, "scarta": "indice", "giudice": []},
        "i0003": pulito,
        "i0004": pulito,
        "i0005": {**pulito, "riscrivere": {"motivi": ["ambito"]}},
        "i0009": {**pulito, "giudice": ["t1_fuori"]},  # e' un controllo: etichetta "controllo"
    }
    s = F.scegli_per_giudice(azioni, {"i0009", "i0010"}, quota=0.5)
    assert s["i0001"] == "azione" and s["i0005"] == "azione"
    assert s["i0009"] == "controllo" and s["i0010"] == "controllo"  # i0010 anche senza azione
    assert "i0002" not in s  # scartato dal codice: non va al giudice
    assert [g for g, p in s.items() if p == "campione"] in (["i0003"], ["i0004"])  # 1 su 2 puliti
    assert list(s) == sorted(s)
    assert s == F.scegli_per_giudice(
        dict(reversed(list(azioni.items()))), {"i0010", "i0009"}, quota=0.5
    )


def test_gid_da_id_e_testo_intestazione():
    assert [F.gid_da_id(t) for t in ("i0001r_R1", "i0001v_T3b", "i0001g_J", "i0001_T1")] == [
        "i0001"
    ] * 4
    assert F.testo_intestazione(_item(), [3, 2]) == "Dec 23 Dec 22 ⏎ mn Published"


# ------------------------------------------------------------------------- controlla_riscrittura

AZ_AMBITO = {
    "riscrivere": {
        "motivi": ["autonomia", "ambito"],
        "manca": "emittente",
        "ambito": "segmento",
        "titolo": "Segmento Europa",
    }
}


def test_riscrittura_valida():
    nuova = "Quanto valgono i ricavi netti del segmento Europa di Acme nel 2023?"
    assert F.controlla_riscrittura(_item("puntuale"), nuova, AZ_AMBITO) == (True, {})


def test_riscrittura_vuota_o_uguale():
    for nuova in ("", "   ", None, "quanto  VALGONO i ricavi netti nel 2023?", _item()["domanda"]):
        ok, falliti = F.controlla_riscrittura(_item(), nuova, AZ_AMBITO)
        assert not ok and falliti == {"vuota_o_uguale": True}


def test_riscrittura_troppo_lunga():
    nuova = _item()["domanda"] + " segmento Europa" * 15
    ok, falliti = F.controlla_riscrittura(_item(), nuova, AZ_AMBITO)
    assert (
        not ok and falliti["troppo_lunga"]["massimo"] == len(_item()["domanda"]) + F.LUNGHEZZA_EXTRA
    )
    # al limite esatto passa il controllo (i)
    limite = _item()["domanda"] + "x" * F.LUNGHEZZA_EXTRA
    assert "troppo_lunga" not in F.controlla_riscrittura(_item(), limite, AZ_AMBITO)[1]


def test_riscrittura_perde_parole_dell_originale():
    ok, falliti = F.controlla_riscrittura(
        _item(), "Quanto vale Acme nel segmento Europa?", AZ_AMBITO
    )
    assert not ok and falliti["parole_perse"]["conservate"] < F.SOGLIA_PAROLE_CONSERVATE
    # 3 parole di contenuto su 4: 75% = al limite, passa
    item = _item(domanda="Quanto valgono i ricavi netti consolidati?", ctx_esteso="Acme Europa")
    assert (
        "parole_perse"
        not in F.controlla_riscrittura(item, "Quanto valgono i ricavi netti di Acme?", AZ_AMBITO)[1]
    )


def test_riscrittura_numeri_inventati_e_ammessi():
    ok, falliti = F.controlla_riscrittura(
        _item(), "Quanto valgono i ricavi netti del segmento Europa nel 2023 e nel 2019?", AZ_AMBITO
    )
    assert not ok and falliti["numeri_inventati"] == ["2019"]
    # un numero nuovo e' ammesso se sta nei metadati (2023 manca all'originale) ...
    item = _item(domanda="Quanto valgono i ricavi netti?")
    assert F.controlla_riscrittura(
        item, "Quanto valgono i ricavi netti di Acme nel 2023?", AZ_AMBITO
    ) == (True, {})
    # ... nel titolo scelto ...
    az = {"riscrivere": {"motivi": ["ambito"], "titolo": "Segmento Europa 2019"}}
    assert F.controlla_riscrittura(
        item, "Quanto valgono i ricavi netti del segmento Europa 2019?", az
    )[0]
    # ... o nel contesto esteso (1,234 -> 1 e 234)
    item2 = _item(domanda="Quanto valgono i ricavi netti?", meta="Acme")
    assert F.controlla_riscrittura(item2, "Quanto valgono i ricavi netti 234 Europa?", AZ_AMBITO)[0]
    assert (
        "numeri_inventati"
        in F.controlla_riscrittura(item2, "Quanto valgono i ricavi netti 999 Europa?", AZ_AMBITO)[1]
    )


def test_riscrittura_parole_nuove_devono_stare_nel_documento():
    nuova = "Quanto valgono i ricavi netti del segmento Marte Giove Saturno nel 2023?"
    ok, falliti = F.controlla_riscrittura(_item(), nuova, AZ_AMBITO)
    assert not ok and falliti["parole_non_nel_documento"] == ["giove", "marte", "saturno"]
    # 60% di parole nuove nel documento basta: europa, acme, segmento ci sono; "pianeta" no (3 su 4 = 75%)
    nuova2 = "Quanto valgono i ricavi netti del segmento Europa di Acme pianeta nel 2023?"
    assert F.controlla_riscrittura(_item(), nuova2, AZ_AMBITO) == (True, {})


def test_riscrittura_confronto_a_token_e_non_a_sottostringa():
    # "anno" e' sottostringa di "annual" (nel contesto) ma non e' una parola del documento
    ok, falliti = F.controlla_riscrittura(
        _item(), "Quanto valgono i ricavi netti anno nel 2023?", AZ_AMBITO
    )
    assert not ok and falliti["parole_non_nel_documento"] == ["anno"]


def test_riscrittura_ligature_e_marcatori_normalizzati():
    # il contesto ha "signiﬁcant" (ligatura ﬁ): la parola scritta normale deve ritrovarsi
    item = _item(domanda="Quanto sono i ricavi netti?", meta="Acme")
    assert F.controlla_riscrittura(
        item, "Quanto sono i ricavi netti significant Europa?", AZ_AMBITO
    ) == (True, {})
    # ⟦ ⟧ ⏎ attaccati alle parole del contesto non le rompono
    item2 = _item(domanda="Quanto sono i ricavi netti?", meta="Acme", ctx_esteso="⟦Europa⟧⏎Spagna")
    assert F.controlla_riscrittura(item2, "Quanto sono i ricavi netti Europa Spagna?", AZ_AMBITO)[0]


@pytest.mark.parametrize(
    "frase",
    [
        "secondo il testo",
        "nel testo",
        "secondo il passo",
        "in the passage",
        "according to the text",
    ],
)
def test_riscrittura_rimandi_al_testo(frase):
    nuova = f"Quanto valgono i ricavi netti di Acme nel 2023 {frase}?"
    ok, falliti = F.controlla_riscrittura(_item(), nuova, AZ_AMBITO)
    assert not ok and falliti["rimando_al_testo"] == frase


def test_riscrittura_rimando_tolto_e_sostituito_passa():
    item = _item(domanda="Secondo il testo, quanto valgono i ricavi netti nel 2023?")
    assert F.controlla_riscrittura(
        item, "Quanto valgono i ricavi netti di Acme nel 2023?", AZ_AMBITO
    ) == (True, {})


# ---------------------------------------------------------------------------------- prompt R1


def test_prompt_r1_contenuto():
    az = {
        "riscrivere": {
            "motivi": ["autonomia", "ambito"],
            "manca": "emittente",
            "ambito": "segmento",
            "titolo": "Segmento Europa",
        }
    }
    p = F.prompt_r1(_item(), az)
    assert p.startswith(R.ISTRUZIONI)
    assert _item()["domanda"] in p and _item()["ctx_marcato"] in p and _item()["meta"] in p
    assert "<titolo_ambito>Segmento Europa</titolo_ambito>" in p
    assert "emittente" in p and "segmento" in p
    assert (
        '"domanda"' in p and "stessa lingua" in p and "secondo il passo" in p
    )  # il divieto e' nel prompt
    # niente titolo, solo autonomia con rimando: nessun tag del titolo e istruzione di sostituzione
    az2 = {
        "riscrivere": {
            "motivi": ["autonomia"],
            "manca": "rimando_al_testo",
            "ambito": None,
            "titolo": None,
        }
    }
    p2 = F.prompt_r1(_item(), az2)
    assert "<titolo_ambito>" not in p2 and "rimanda al testo" in p2


def test_compito_r1():
    c = F.compito_r1(_item(), AZ_AMBITO)
    assert c["id"] == "g001r_R1" and c["model"] == R.MODELLO_LUNA and c["thinking"] == "low"
    assert c["tools"] == ["none"] and c["timeout"] == 120 and c["retries"] == 0
    assert F.gid_da_id(c["id"]) == "g001"


# -------------------------------------------------------------------------------------- verifica


def test_compiti_verifica_id_prefissi_e_prompt():
    nuova = "Quanto valgono i ricavi netti del segmento Europa di Acme nel 2023?"
    c = F.compiti_verifica(_item(), nuova, '{"titolo": 2, "ambito": "segmento"}')
    assert [x["id"] for x in c] == ["g001v_T1", "g001v_T2", "g001v_T3b"]
    assert all(
        x["model"] == R.MODELLO_LUNA
        and x["thinking"] == "low"
        and x["retries"] == 0
        and x["tools"] == ["none"]
        and x["timeout"] == 120
        for x in c
    )
    assert all(nuova in x["prompt"] and _item()["domanda"] not in x["prompt"] for x in c)
    assert '{"titolo": 2, "ambito": "segmento"}' in c[2]["prompt"]
    assert all(x["prompt"].startswith(R.ISTRUZIONI) for x in c)
    # il prefisso e' diverso dal gid, e il suffisso e' una chiave del vocabolario
    assert {x["id"].split("_")[0] for x in c} == {"g001v"} and all(
        x["id"].split("_", 1)[1] in R.VOCABOLARIO for x in c
    )
    # senza il motivo ambito (t3a_testo None) niente T3b
    assert [x["id"] for x in F.compiti_verifica(_item(), nuova, None)] == ["g001v_T1", "g001v_T2"]


def test_item_riscritto_non_modifica_l_originale():
    it = _item()
    nuovo = F.item_riscritto(it, "Altra domanda?")
    assert nuovo["domanda"] == "Altra domanda?" and it["domanda"] != nuovo["domanda"]
    assert nuovo["ctx_cieco"] == it["ctx_cieco"]


def test_verifica_ok():
    az_a = {"riscrivere": {"motivi": ["autonomia"]}}
    az_b = {"riscrivere": {"motivi": ["autonomia", "ambito"]}}
    t1, t2 = {"stato": "nello_span"}, {"autonoma": "si", "manca": "nulla"}
    assert F.verifica_ok(az_a, t1, t2, None) == (True, {})
    assert F.verifica_ok(az_a, t1, t2, {"nomina": "no"}) == (
        True,
        {},
    )  # T3b conta solo con il motivo ambito
    assert F.verifica_ok(az_b, t1, t2, {"nomina": "si"}) == (True, {})
    assert F.verifica_ok(az_b, t1, t2, {"nomina": "no"}) == (False, {"T3bv": "no"})
    assert F.verifica_ok(az_b, t1, t2, None) == (False, {"T3bv": "mancante"})
    assert F.verifica_ok(az_a, {"stato": "fuori"}, t2, None) == (False, {"T1v": "fuori"})
    assert F.verifica_ok(az_a, None, t2, None) == (False, {"T1v": "mancante"})
    assert F.verifica_ok(az_a, t1, {"autonoma": "no", "manca": "anno"}, None) == (
        False,
        {"T2v": "no"},
    )
    ok, falliti = F.verifica_ok(az_b, {"stato": "non_trovato"}, None, {"nomina": "incerto"})
    assert not ok and falliti == {"T1v": "non_trovato", "T2v": "mancante", "T3bv": "incerto"}


# ---------------------------------------------------------------------------------------- giudice

SEGNALI_VIETATI = (
    "t1_",
    "autonomia_dubbia",
    "intestazione_cambiata",
    "intestazione_non_contigua",
    "intestazione_assente",
    "difetto_non_riparabile",
    "riscrittura_non_ammissibile",
)


def test_prompt_giudice_senza_proposta():
    p = F.prompt_giudice(_item(), {"giudice": ["t1_fuori"]}, None, None)
    assert p.startswith(R.ISTRUZIONI)
    assert '"scelta":"originale"|"scarta"' in p and "NON c'e' nessuna proposta" in p
    assert "<domanda_proposta>" not in p and "<intestazione_proposta>" not in p
    assert (
        "<intestazione_attuale>Dec 23 Dec 22</intestazione_attuale>" in p
    )  # tabella: l'intestazione e' parte della risposta
    assert (
        "<domanda>Quanto valgono i ricavi netti nel 2023?</domanda>" in p
        and _item()["ctx_esteso"] in p
    )
    assert '"corretta"' in p and "Sii severo" in p and "parziale" in p and "25 parole" in p


def test_prompt_giudice_con_domanda_e_intestazione_proposte():
    p = F.prompt_giudice(_item(), None, "Domanda nuova di Acme?", "Dec 23 ⏎ mn Published")
    assert "<domanda_proposta>Domanda nuova di Acme?</domanda_proposta>" in p
    assert "<intestazione_proposta>Dec 23 ⏎ mn Published</intestazione_proposta>" in p
    assert (
        '"scelta":"nuova"|"originale"|"scarta"' in p
        and "la domanda proposta e l'intestazione di colonna proposta" in p
    )
    assert "NON c'e' nessuna proposta" not in p


def test_prompt_giudice_solo_una_delle_due_proposte():
    solo_dom = F.prompt_giudice(_item(), None, "Nuova?", None)
    assert "<domanda_proposta>" in solo_dom and "<intestazione_proposta>" not in solo_dom
    assert "la domanda proposta al posto" in solo_dom
    solo_hdr = F.prompt_giudice(_item(), None, None, "Dec 23 ⏎ mn Published")
    assert "<domanda_proposta>" not in solo_hdr and "<intestazione_proposta>" in solo_hdr
    assert '"scelta":"nuova"|"originale"|"scarta"' in solo_hdr


def test_prompt_giudice_puntuale_non_ha_intestazione_attuale_e_item_senza_header():
    assert "<intestazione_attuale>" not in F.prompt_giudice(_item("puntuale"), None, None, None)
    assert "(nessuna)" in F.prompt_giudice(_item(header_attuale=None), None, None, None)


def test_prompt_giudice_e_cieco_ai_verdetti():
    azione = {
        "segnali": [
            "t1_fuori",
            "intestazione_cambiata",
            "autonomia_dubbia",
            "riscrittura_non_ammissibile",
        ],
        "giudice": ["t1_fuori", "intestazione", "difetto_non_riparabile", "autonomia_dubbia"],
        "riscrivere": {
            "motivi": ["autonomia"],
            "manca": "emittente",
            "ambito": None,
            "titolo": None,
        },
        "intestazione": {"ids": [2, 3], "span": [15, 41], "prima": [2]},
    }
    for nuova, hdr in ((None, None), ("Nuova?", "Dec 23"), ("Nuova?", None)):
        p = F.prompt_giudice(_item(), azione, nuova, hdr)
        assert not [s for s in SEGNALI_VIETATI if s in p], p
        assert "emittente" not in p.replace("emittente,", "")  # il motivo di R1 non e' mostrato
    # l'azione non cambia il prompt: stesso input -> stesso prompt (cache stabile)
    assert F.prompt_giudice(_item(), azione, None, None) == F.prompt_giudice(
        _item(), {}, None, None
    )


def test_compito_giudice():
    c = F.compito_giudice(_item(), {}, "Nuova?", None)
    assert c["id"] == "g001g_J" and c["model"] == R.MODELLO_SOL and c["thinking"] == "medium"
    assert c["tools"] == ["none"] and c["timeout"] == 300 and c["retries"] == 0
    assert c["prompt"] == F.prompt_giudice(_item(), {}, "Nuova?", None)


def test_giudizio_valido_e_scelta_nuova_senza_proposta():
    out = {"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}
    assert F.giudizio(out, True) == out
    assert F.giudizio(out, False) is None  # mai rimappata
    assert F.giudizio({**out, "scelta": "originale"}, False)["scelta"] == "originale"
    assert F.giudizio({**out, "corretta": "forse"}, True) is None
    assert F.giudizio({"corretta": "si"}, True) is None and F.giudizio(None, True) is None
    assert F.giudizio({**out, "extra": 1}, True) == out  # le chiavi in piu' si ignorano


def test_vocabolario_r1_e_j():
    assert R.valida_uscita("R1", {"domanda": "x?"}) and not R.valida_uscita("R1", {"domanda": 3})
    assert not R.valida_uscita("R1", {}) and not R.valida_uscita("R1", None)
    j = {"corretta": "parziale", "autonoma": "no", "scelta": "scarta", "motivo": "m"}
    assert R.valida_uscita("J", j)
    for chiave, valore in (
        ("corretta", "boh"),
        ("autonoma", "forse"),
        ("scelta", "altro"),
        ("motivo", 1),
    ):
        assert not R.valida_uscita("J", {**j, chiave: valore})
    assert not R.valida_uscita("J", {k: v for k, v in j.items() if k != "motivo"})


# ------------------------------------------------------------------------- script (senza modelli)


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "revisione_gpt.py"
    spec = importlib.util.spec_from_file_location("revisione_gpt_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_valida_uscita_per_suffisso():
    s = _script()
    assert s.valida_uscita("i0001r_R1", '{"domanda": "x?"}')
    assert s.valida_uscita("i0001v_T3b", '{"nomina": "si"}')
    assert s.valida_uscita(
        "i0001g_J", '{"corretta":"si","autonoma":"si","scelta":"originale","motivo":"m"}'
    )
    assert not s.valida_uscita("i0001g_J", '{"corretta":"si"}')
    assert not s.valida_uscita("i0001_ZZ", "{}") and not s.valida_uscita("senza_trattino_x", "{}")
    assert not s.valida_uscita("niente", "{}")


TESTO = (
    "Intro generica. " * 40
    + "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
    + " Coda generica." * 40
)
FRASE = "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."


def _scrivi_jsonl(p: Path, righe: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), encoding="utf-8")


def _item_finto(gid: str, domanda: str) -> dict:
    s = TESTO.index(FRASE)
    e = s + len(FRASE)
    return {
        "gid": gid, "qid": f"sy-{gid}", "doc_id": "d1", "tipo": "puntuale", "lingua": "it", "domanda": domanda,
        "risposta": FRASE, "span": [s, e], "span_intestazione": None, "header_attuale": None, "finestra": [s - 100, e + 100],
        "ctx_cieco": R.contesto_stretto(TESTO, (s, e), marcato=False),
        "ctx_marcato": R.contesto_stretto(TESTO, (s, e)),
        "ctx_esteso": R.contesto_esteso(TESTO, (s - 100, e + 100), (s, e)),
        "titoli": [{"id": 1, "testo": "Segmento Europa", "origine": "heading"}],
        "meta": "Acme S.p.A. — Bilancio (2023)", "cand_intestazione": [], "header_attuale_ids": [], "d3": False,
    }  # fmt: skip


@pytest.fixture
def lavoro(tmp_path, monkeypatch):
    """OUT finto con 3 item (da riparare, pulito, controllo), triage e documento; ``esegui_compiti`` e' sostituito."""
    s = _script()
    out = tmp_path / "out"
    (tmp_path / "estratti" / "d1").mkdir(parents=True)
    out.mkdir()
    (tmp_path / "estratti" / "d1" / "text.txt").write_text(TESTO, encoding="utf-8")
    items = [
        _item_finto("i0001", "Quanto sono i ricavi netti nel 2023?"),
        _item_finto("i0002", "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"),
        _item_finto("i0003", "Quanto sono i ricavi netti di Acme nel 2023?"),
    ]
    _scrivi_jsonl(out / "items.jsonl", items)
    (out / "fase1.json").write_text(
        json.dumps(
            {"etichettati": ["i0001", "i0002"], "controlli": ["i0003"], "fase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    chiave = {
        g: {"qid": f"sy-{g}", "etichetta": None, "controllo": None} for g in ("i0001", "i0002")
    }
    chiave["i0003"] = {
        "qid": "sy-i0003",
        "etichetta": None,
        "controllo": {"qid_domanda": "a", "qid_risposta": "b"},
    }
    (out / "chiave.json").write_text(json.dumps(chiave), encoding="utf-8")

    def ok(uscita):
        return {"status": "ok", "fonte": "run", "uscita": uscita}

    pulito = {
        "T1": ok({"risposta": FRASE}), "T2": ok({"autonoma": "si", "manca": "nulla"}),
        "T3a": ok({"titolo": 1, "ambito": "gruppo"}), "T3b": ok({"nomina": "non_applicabile"}), "T4": ok({"tipo": "frase"}),
    }  # fmt: skip
    da_riparare = {
        **pulito,
        "T2": ok({"autonoma": "no", "manca": "emittente"}),
        "T3a": ok({"titolo": 1, "ambito": "segmento"}),
        "T3b": ok({"nomina": "no"}),
    }
    # i0003: un primo giro vecchio con uscite fuori vocabolario, poi l'ultima riga (quella che vale)
    vecchio = {**pulito, "T4": ok({"tipo": "frammento"}), "T3b": ok({"nomina": "nessun_titolo"})}
    _scrivi_jsonl(
        out / "triage.jsonl",
        [{"gid": "i0003", "insieme": "fase1a", **vecchio}]
        + [
            {"gid": "i0001", "insieme": "fase1", **da_riparare},
            {"gid": "i0002", "insieme": "fase1", **pulito},
        ]
        + [{"gid": "i0003", "insieme": "fase1", **pulito}],
    )
    for nome, valore in (
        ("OUT", out), ("ESTRATTI", tmp_path / "estratti"), ("CHIAVE", out / "chiave.json"), ("AZIONI", out / "azioni.jsonl"),
        ("RISCRITTURE", out / "riscritture.jsonl"), ("VERIFICA", out / "verifica.jsonl"), ("GIUDICE", out / "giudice.jsonl"),
    ):  # fmt: skip
        monkeypatch.setattr(s, nome, valore)
    chiamate: list[str] = []
    nuova = "Quanto sono i ricavi netti del segmento Europa di Acme nel 2023?"

    def finto(compiti, lavoro_dir, tetti, **kw):
        risultati = {}
        for c in compiti:
            chiamate.append(c["id"])
            suffisso = c["id"].split("_", 1)[1]
            uscite = {
                "R1": json.dumps({"domanda": nuova}),
                "T1": json.dumps({"risposta": FRASE}),
                "T2": json.dumps({"autonoma": "si", "manca": "nulla"}),
                "T3b": json.dumps({"nomina": "si"}),
                "J": json.dumps(
                    {"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}
                ),
            }
            risultati[c["id"]] = {"status": "ok", "output": uscite[suffisso], "fonte": "run"}
        return {"risultati": risultati, "fermato": None, "eseguiti": len(compiti), "da_cache": 0}

    monkeypatch.setattr(s.RR, "esegui_compiti", finto)
    return s, out, chiamate, nuova


def test_script_triage_vale_l_ultima_riga_e_scarta_le_uscite_fuori_vocabolario(lavoro):
    s, out, _, _ = lavoro
    triage, persi = s.carica_triage()
    assert triage["i0003"]["T4"] == {"tipo": "frase"} and triage["i0003"]["T3b"] == {
        "nomina": "non_applicabile"
    }
    assert persi == {}
    # se l'ULTIMA riga ha un'uscita fuori vocabolario, diventa None e viene contata
    _scrivi_jsonl(
        out / "triage.jsonl",
        [
            {
                "gid": "i0009",
                "insieme": "x",
                "T4": {"status": "ok", "fonte": "run", "uscita": {"tipo": "frammento"}},
            }
        ],
    )
    triage, persi = s.carica_triage()
    assert triage["i0009"]["T4"] is None and persi == {"T4": 1}


def test_script_decidi_scrive_azioni_dove_dice_l_utente_e_dry_run_non_scrive(
    lavoro, tmp_path, capsys
):
    s, out, chiamate, _ = lavoro
    percorso = tmp_path / "altrove" / "azioni.jsonl"
    assert s.main(["decidi", "--insieme", "fase1", "--azioni", str(percorso), "--dry-run"]) == 0
    assert not percorso.exists() and not (out / "azioni.jsonl").exists()
    assert s.main(["decidi", "--insieme", "fase1", "--azioni", str(percorso)]) == 0
    azioni = {
        r["gid"]: r for r in map(json.loads, percorso.read_text(encoding="utf-8").splitlines())
    }
    assert set(azioni) == {"i0001", "i0002", "i0003"}
    assert azioni["i0001"]["riscrivere"] == {
        "motivi": ["autonomia", "ambito"],
        "manca": "emittente",
        "ambito": "segmento",
        "titolo": "Segmento Europa",
    }
    assert azioni["i0002"]["riscrivere"] is None and azioni["i0002"]["giudice"] == []
    assert (
        not (out / "azioni.jsonl").exists() and chiamate == []
    )  # nessun modello, nessun file in OUT
    testo = capsys.readouterr().out
    assert "al giudice: 3 = azione 1 + campione puliti 1" in testo and "controlli 1" in testo


def test_script_ripara_verifica_giudica_senza_modelli(lavoro, capsys):
    s, out, chiamate, nuova = lavoro
    assert s.main(["decidi", "--insieme", "fase1", "--azioni", str(out / "azioni.jsonl")]) == 0
    # dry-run: stima e nessuna chiamata, nessun file scritto
    assert s.main(["ripara", "--insieme", "fase1", "--dry-run"]) == 0
    assert (
        chiamate == []
        and not (out / "riscritture.jsonl").exists()
        and not (out / "lavoro").exists()
    )
    # ripara
    assert s.main(["ripara", "--insieme", "fase1"]) == 0
    assert chiamate == ["i0001r_R1"]
    riga = json.loads((out / "riscritture.jsonl").read_text(encoding="utf-8"))
    assert riga == {"gid": "i0001", "nuova": nuova, "ok": True, "controlli": {}}
    # verifica
    assert s.main(["verifica", "--insieme", "fase1"]) == 0
    assert chiamate[1:] == ["i0001v_T1", "i0001v_T2", "i0001v_T3b"]
    v = json.loads((out / "verifica.jsonl").read_text(encoding="utf-8"))
    assert v == {
        "gid": "i0001",
        "nuova": nuova,  # la domanda verificata (il giudice la accetta solo se coincide)
        "T1v": "nello_span",
        "T2v": "si",
        "T3bv": "si",
        "ok": True,
        "controlli": {},
    }
    # giudica: i0001 (azione), i0003 (controllo), i0002 (campione: 1 pulito su 1, almeno uno)
    assert s.main(["giudica", "--insieme", "fase1"]) == 0
    righe = {
        r["gid"]: r
        for r in map(json.loads, (out / "giudice.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert {g: r["perche"] for g, r in righe.items()} == {
        "i0001": "azione",
        "i0002": "campione",
        "i0003": "controllo",
    }
    assert righe["i0001"]["proposta"] == {"domanda": True, "intestazione": False}
    assert righe["i0002"]["proposta"] == {"domanda": False, "intestazione": False}
    assert righe["i0001"]["scelta"] == "nuova" and righe["i0001"]["corretta"] == "si"
    # il finto risponde "nuova" anche a chi non ha proposta: va registrato come non valido, mai rimappato
    for g in ("i0002", "i0003"):
        assert righe[g]["scelta"] is None and righe[g]["errore"] == "uscita_non_valida"
    j = [c for c in chiamate if c.endswith("g_J")]
    assert sorted(j) == ["i0001g_J", "i0002g_J", "i0003g_J"]
    assert "uscite non valide: 2" in capsys.readouterr().out
    # rilanciare unisce per gid, senza doppioni
    assert s.main(["giudica", "--insieme", "fase1"]) == 0
    assert len((out / "giudice.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_script_ripara_registra_i_nomi_dei_controlli_falliti(lavoro, monkeypatch, capsys):
    """Regressione: ``falliti.update(controlli)`` sommava i dettagli (liste) a interi e dava TypeError."""
    s, out, _, _ = lavoro
    # due item da riparare: il TypeError veniva solo dal secondo update (il Counter non era piu' vuoto)
    righe_triage = [json.loads(r) for r in (out / "triage.jsonl").read_text(encoding="utf-8").splitlines()]
    riga1 = next(r for r in righe_triage if r["gid"] == "i0001")
    _scrivi_jsonl(out / "triage.jsonl", righe_triage + [{**riga1, "gid": "i0002"}])
    assert s.main(["decidi", "--insieme", "fase1", "--azioni", str(out / "azioni.jsonl")]) == 0
    # riscrittura con un numero inventato (9876 non sta in metadati, titolo o contesto)
    cattiva = "Quanto sono i ricavi netti del segmento Europa nel 2023, pari a 9876 milioni?"

    def finto(compiti, lavoro_dir, tetti, **kw):
        risultati = {
            c["id"]: {"status": "ok", "output": json.dumps({"domanda": cattiva}), "fonte": "run"}
            for c in compiti
        }
        return {"risultati": risultati, "fermato": None, "eseguiti": len(compiti), "da_cache": 0}

    monkeypatch.setattr(s.RR, "esegui_compiti", finto)
    assert s.main(["ripara", "--insieme", "fase1"]) == 0  # prima: TypeError
    righe = {
        r["gid"]: r
        for r in map(json.loads, (out / "riscritture.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert set(righe) == {"i0001", "i0002"}
    for r in righe.values():
        assert r["ok"] is False and r["nuova"] == cattiva
        assert r["controlli"]["numeri_inventati"] == ["9876"]
    testo = capsys.readouterr().out
    assert "ok 0" in testo and "'numeri_inventati': 2" in testo  # i NOMI dei controlli, contati


def test_script_giudica_senza_riscrittura_verificata_toglie_la_domanda_proposta(lavoro):
    s, out, chiamate, nuova = lavoro
    s.main(["decidi", "--insieme", "fase1", "--azioni", str(out / "azioni.jsonl")])
    _scrivi_jsonl(
        out / "riscritture.jsonl", [{"gid": "i0001", "nuova": nuova, "ok": True, "controlli": {}}]
    )
    _scrivi_jsonl(
        out / "verifica.jsonl",
        [
            {
                "gid": "i0001",
                "nuova": nuova,
                "T1v": "fuori",
                "T2v": "si",
                "T3bv": "si",
                "ok": False,
                "controlli": {"T1v": "fuori"},
            }
        ],
    )
    assert _proposte_al_giudice(s)["i0001"] is None  # riscrittura non verificata: senza proposta


def _proposte_al_giudice(s) -> dict[str, str | None]:
    """Lancia `giudica` e dice, per gid, quale domanda proposta e' stata mostrata al giudice."""
    catturati: dict[str, str | None] = {}
    originale = s.RF.compito_giudice

    def spia(item, az, nuova_, hdr):
        catturati[item["gid"]] = nuova_
        return originale(item, az, nuova_, hdr)

    s.RF.compito_giudice = spia
    try:
        assert s.main(["giudica", "--insieme", "fase1"]) == 0
    finally:
        s.RF.compito_giudice = originale
    return catturati


def _prepara_fino_alla_verifica(s, out):
    assert s.main(["decidi", "--insieme", "fase1", "--azioni", str(out / "azioni.jsonl")]) == 0
    assert s.main(["ripara", "--insieme", "fase1"]) == 0
    assert s.main(["verifica", "--insieme", "fase1"]) == 0


def test_script_nuovo_decidi_dopo_la_riscrittura_non_rompe_la_verifica_e_toglie_la_proposta(lavoro):
    s, out, chiamate, nuova = lavoro
    _prepara_fino_alla_verifica(s, out)
    assert _proposte_al_giudice(s)["i0001"] == nuova  # base: riscritta, verificata, proposta
    # un nuovo `decidi` toglie `riscrivere` all'item, ma riscritture/verifica hanno ancora la riga vecchia ok
    azioni = [
        json.loads(r) for r in (out / "azioni.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for a in azioni:
        if a["gid"] == "i0001":
            a["riscrivere"] = None
    _scrivi_jsonl(out / "azioni.jsonl", azioni)
    n_prima = len(chiamate)
    assert s.main(["verifica", "--insieme", "fase1"]) == 0  # niente TypeError sulle righe vecchie
    assert len(chiamate) == n_prima  # e nessun compito per l'item che non ha piu' una riscrittura
    assert _proposte_al_giudice(s)["i0001"] is None


def test_script_nuova_riscrittura_non_ancora_verificata_non_arriva_al_giudice(lavoro):
    s, out, chiamate, nuova = lavoro
    _prepara_fino_alla_verifica(s, out)
    # `ripara` rieseguito con un altro prompt R1: nuova domanda ok, ma la verifica ok e' della domanda precedente
    altra = "Quanto sono i ricavi netti del segmento Europa nel 2023 per Acme?"
    _scrivi_jsonl(
        out / "riscritture.jsonl", [{"gid": "i0001", "nuova": altra, "ok": True, "controlli": {}}]
    )
    assert _proposte_al_giudice(s)["i0001"] is None
    # dopo aver rieseguito `verifica` sulla nuova domanda la proposta torna
    assert s.main(["verifica", "--insieme", "fase1"]) == 0
    assert json.loads((out / "verifica.jsonl").read_text(encoding="utf-8"))["nuova"] == altra
    assert _proposte_al_giudice(s)["i0001"] == altra


def test_domanda_proposta_richiede_azione_riscrittura_e_verifica_sulla_stessa_domanda():
    az = {"riscrivere": {"motivi": ["autonomia"]}}
    ris = {"gid": "g", "nuova": "Q?", "ok": True, "controlli": {}}
    ver = {"gid": "g", "nuova": "Q?", "ok": True, "controlli": {}}
    assert F.domanda_proposta(az, ris, ver) == "Q?"
    assert F.domanda_proposta({"riscrivere": None}, ris, ver) is None  # l'azione non riscrive piu'
    assert F.domanda_proposta(None, ris, ver) is None
    assert F.domanda_proposta(az, {**ris, "ok": False}, ver) is None
    assert F.domanda_proposta(az, ris, {**ver, "ok": False}) is None
    assert (
        F.domanda_proposta(az, ris, {**ver, "nuova": "Altra?"}) is None
    )  # verifica di un'altra domanda
    assert F.domanda_proposta(az, ris, {k: v for k, v in ver.items() if k != "nuova"}) is None
    assert F.domanda_proposta(az, None, ver) is None and F.domanda_proposta(az, ris, None) is None
    assert F.domanda_proposta(az, {**ris, "nuova": None}, {**ver, "nuova": None}) is None


# ================================================================================ livelli e advisor

LUNA, TERRA, SOL = R.MODELLO_LUNA, R.MODELLO_TERRA, R.MODELLO_SOL


def _concorda(valore) -> dict:
    return {"base": valore, "advisor": valore, "concorda": True}


def _controllo(**kw) -> dict:
    """Riga di ``controllo_l1.jsonl`` dove l'advisor concorda su tutto, con sostituzioni."""
    return {
        "gid": "g001",
        "perche": "toccato",
        "T1": _concorda("nello_span"),
        "T2": _concorda("si"),
        "T4": _concorda("riga_tabella"),
        **kw,
    }


def _dissente(base, advisor) -> dict:
    return {"base": base, "advisor": advisor, "concorda": False}


def _spia(s, monkeypatch, nuova: str, override: dict[str, str] | None = None):
    """Sostituisce ``esegui_compiti``: registra compiti e opzioni, risponde con uscite valide (o programmate per id)."""
    visti: list[dict] = []
    opzioni: list[dict] = []
    uscite = {
        "R1": json.dumps({"domanda": nuova}),
        "T1": json.dumps({"risposta": FRASE}),
        "T2": json.dumps({"autonoma": "si", "manca": "nulla"}),
        "T3a": json.dumps({"titolo": 1, "ambito": "gruppo"}),
        "T3b": json.dumps({"nomina": "si"}),
        "T4": json.dumps({"tipo": "frase"}),
        "J": json.dumps({"corretta": "si", "autonoma": "si", "scelta": "nuova", "motivo": "ok"}),
    }

    def finto(compiti, lavoro_dir, tetti, **kw):
        opzioni.append(kw)
        risultati = {}
        for c in compiti:
            visti.append(c)
            out = (override or {}).get(c["id"]) or uscite[c["id"].split("_", 1)[1]]
            risultati[c["id"]] = {"status": "ok", "output": out, "fonte": "run"}
        return {"risultati": risultati, "fermato": None, "eseguiti": len(compiti), "da_cache": 0}

    monkeypatch.setattr(s.RR, "esegui_compiti", finto)
    return visti, opzioni


def _con_triage_r1t(out: Path) -> None:
    """Il triage della variante r1t (qui una copia di quello di r1, solo per avere i file nel posto giusto)."""
    (out / "r1t").mkdir()
    shutil.copy(out / "triage.jsonl", out / "r1t" / "triage.jsonl")


def _righe(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


# --------------------------------------------------------------------- livelli nei compiti delle fasi


def test_compito_r1_verifica_e_giudice_prendono_il_livello():
    r1t = F.compito_r1(_item(), AZ_AMBITO, livelli="r1t")
    assert (r1t["model"], r1t["thinking"], r1t["timeout"]) == (TERRA, "low", 120)
    assert r1t["id"] == "g001r_R1" and r1t["prompt"] == F.compito_r1(_item(), AZ_AMBITO)["prompt"]
    nuova = "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"
    v = {c["id"]: c for c in F.compiti_verifica(_item(), nuova, '{"titolo": 2}', livelli="r1t")}
    assert list(v) == ["g001v_T1", "g001v_T2", "g001v_T3b"]
    assert [(v[t]["model"], v[t]["thinking"]) for t in v] == [
        (LUNA, "low"),
        (LUNA, "low"),
        (TERRA, "low"),
    ]
    j = F.compito_giudice(_item(), {}, "Nuova?", None, livelli="r1t")
    assert (j["model"], j["thinking"], j["timeout"]) == (SOL, "medium", 300)


def test_firme_storiche_senza_livelli_equivalgono_a_r1():
    nuova = "Quanto sono i ricavi netti di Acme nel segmento Europa nel 2023?"
    assert F.compito_r1(_item(), AZ_AMBITO) == F.compito_r1(_item(), AZ_AMBITO, livelli="r1")
    assert F.compiti_verifica(_item(), nuova, "{}") == F.compiti_verifica(
        _item(), nuova, "{}", livelli="r1"
    )
    assert F.compito_giudice(_item(), {}, "N?", None) == F.compito_giudice(
        _item(), {}, "N?", None, livelli="r1"
    )
    assert {c["model"] for c in F.compiti_verifica(_item(), nuova, "{}")} == {LUNA}
    assert F.decidi_triage(_item(), _esiti(), NELLO) == F.decidi_triage(
        _item(), _esiti(), NELLO, None
    )
    for f in (F.compito_r1, F.compiti_verifica, F.compito_giudice, R.compiti_triage):
        assert inspect.signature(f).parameters["livelli"].default == "r1"


# ------------------------------------------------------------------------- decidi con l'advisor


def test_dissensi_advisor_contano_solo_se_concorda_e_false():
    assert F.dissensi_advisor(None) == [] and F.dissensi_advisor({}) == []
    assert F.dissensi_advisor(_controllo()) == []
    c = _controllo(T4=_dissente("frase", "indice"), T1=_dissente("nello_span", "fuori"))
    assert F.dissensi_advisor(c) == ["T1", "T4"]  # ordine fisso T1, T2, T4
    # confronto impossibile (None) o compito non richiesto: non e' un dissenso
    nd = _controllo(T1={"base": "mancante", "advisor": "nello_span", "concorda": None}, T4=None)
    assert F.dissensi_advisor(nd) == []


def test_decidi_con_dissenso_aggiunge_segnale_e_motivo_e_manda_al_giudice():
    d = F.decidi_triage(_item(), _esiti(), NELLO, _controllo(T2=_dissente("si", "no")))
    assert d["segnali"] == ["advisor_dissente_T2"] and d["giudice"] == ["advisor_dissente"]
    # nessuna modifica automatica: ne' scarto, ne' intestazione, ne' riscrittura
    assert d["scarta"] is None and d["intestazione"] is None and d["riscrivere"] is None
    assert F.da_giudicare(d)
    assert F.scegli_per_giudice({"g001": d}, set(), 0.0) == {"g001": "azione"}


def test_piu_dissensi_un_solo_motivo_e_un_segnale_per_compito():
    c = _controllo(T1=_dissente("nello_span", "fuori"), T4=_dissente("riga_tabella", "frase"))
    d = F.decidi_triage(_item(), _esiti(), NELLO, c)
    assert d["segnali"] == ["advisor_dissente_T1", "advisor_dissente_T4"]
    assert d["giudice"] == ["advisor_dissente"]


def test_il_dissenso_non_cambia_le_altre_regole():
    c = _controllo(T1=_dissente("nello_span", "non_trovato"))
    esiti = _esiti(T2={"autonoma": "no", "manca": "emittente"})
    base = F.decidi_triage(_item(), esiti, NELLO)
    con = F.decidi_triage(_item(), esiti, NELLO, c)
    assert con["riscrivere"] == base["riscrivere"] and con["riscrivere"] is not None
    assert con["intestazione"] == base["intestazione"] and con["scarta"] == base["scarta"]
    assert con["giudice"] == base["giudice"] + ["advisor_dissente"]
    assert con["segnali"] == base["segnali"] + ["advisor_dissente_T1"]
    # un item con t1_fuori ha gia' il suo motivo: il dissenso si aggiunge senza duplicare
    d = F.decidi_triage(_item(), _esiti(), {"stato": "fuori"}, c)
    assert d["giudice"] == ["t1_fuori", "advisor_dissente"]


def test_confronto_impossibile_non_e_un_dissenso_in_decidi():
    nd = _controllo(T2={"base": "si", "advisor": None, "concorda": None})
    d = F.decidi_triage(_item(), _esiti(), NELLO, nd)
    assert d["segnali"] == [] and d["giudice"] == [] and not F.da_giudicare(d)


def test_item_scartato_per_indice_resta_scartato_con_il_dissenso_solo_come_traccia():
    c = _controllo(T4=_dissente("indice", "frase"))
    d = F.decidi_triage(_item(), _esiti(T4={"tipo": "indice"}), NELLO, c)
    assert d["scarta"] == "indice" and d["segnali"] == ["indice", "advisor_dissente_T4"]
    assert d["giudice"] == [] and not F.da_giudicare(d)


def _azione_pulita() -> dict:
    return {"scarta": None, "segnali": [], "giudice": [], "intestazione": None, "riscrivere": None}


def test_e_toccato_ignora_segnali_e_motivi_advisor():
    pulito = _azione_pulita()
    assert not F.e_toccato(None) and not F.e_toccato({}) and not F.e_toccato(pulito)
    solo_advisor = {**pulito, "segnali": ["advisor_dissente_T1"], "giudice": ["advisor_dissente"]}
    assert not F.e_toccato(solo_advisor)
    for campo, valore in (
        ("scarta", "indice"),
        ("segnali", ["t1_fuori"]),
        ("giudice", ["t1_fuori"]),
        ("intestazione", {"ids": [2]}),
        ("riscrivere", {"motivi": ["ambito"]}),
    ):
        assert F.e_toccato({**pulito, campo: valore}), campo
    assert F.e_toccato({**solo_advisor, "segnali": ["advisor_dissente_T1", "t1_fuori"]})


# ------------------------------------------------------------------------------ advisor: compiti


def test_compiti_advisor_id_modello_e_prompt_identici_al_triage():
    cs = F.compiti_advisor(_item("puntuale"))
    assert [c["id"] for c in cs] == ["g001c_T1", "g001c_T2", "g001c_T4"]
    for c in cs:
        assert (c["model"], c["thinking"]) == (TERRA, "low") == R.ADVISOR
        assert c["tools"] == ["none"] and c["retries"] == 0 and c["timeout"] == 120
        assert F.gid_da_id(c["id"]) == "g001"
    triage = {c["id"]: c for c in R.compiti_triage([_item("puntuale")])}
    for nome in ("T1", "T2", "T4"):  # in cieco: stesso prompt, nessuna uscita del triage dentro
        prompt = next(c["prompt"] for c in cs if c["id"].endswith(nome))
        assert prompt == triage[f"g001_{nome}"]["prompt"] and "{{" not in prompt


def test_t4_dell_advisor_solo_se_serve():
    assert F.serve_t4_advisor(_item()) and not F.serve_t4_advisor(_item(d3=True))
    assert [c["id"] for c in F.compiti_advisor(_item(), con_t4=False)] == ["g001c_T1", "g001c_T2"]


def test_advisor_e_sempre_terra_anche_nel_livello_r1():
    assert R.ADVISOR == (R.MODELLO_TERRA, "low")
    triage_r1 = R.modello_livello("r1", "T1")  # in r1 il triage e' Luna: l'advisor e' piu' forte
    assert triage_r1 == (R.MODELLO_LUNA, "low") and triage_r1 != R.ADVISOR


# ------------------------------------------------------------------------ advisor: campione


def test_scegli_per_advisor_toccati_piu_quota_riproducibile():
    gids = [f"i{n:04d}" for n in range(1, 101)]
    azioni = {g: _azione_pulita() for g in gids}
    for g in gids[:10]:
        azioni[g] = {**_azione_pulita(), "segnali": ["t1_fuori"], "giudice": ["t1_fuori"]}
    s = F.scegli_per_advisor(azioni, gids, 0.2)
    toccati = {g for g, p in s.items() if p == "toccato"}
    campione = {g for g, p in s.items() if p == "campione"}
    assert toccati == set(gids[:10]) and len(campione) == round(0.2 * 90) and not toccati & campione
    assert list(s) == sorted(s)
    # riproducibile, indipendente dall'ordine e uguale al campione dei "puliti" sugli stessi item
    assert s == F.scegli_per_advisor(azioni, gids, 0.2)
    assert s == F.scegli_per_advisor(azioni, list(reversed(gids)), 0.2)
    assert campione == set(F.campione_puliti(gids[10:], 0.2))
    altro = F.scegli_per_advisor(azioni, gids, 0.2, seme=1)
    assert {g for g, p in altro.items() if p == "campione"} != campione


def test_scegli_per_advisor_quota_uno_prende_tutto_e_zero_solo_i_toccati():
    gids = [f"i{n:04d}" for n in range(1, 21)]
    azioni = {g: _azione_pulita() for g in gids}
    azioni["i0003"] = {**_azione_pulita(), "riscrivere": {"motivi": ["ambito"]}}
    tutti = F.scegli_per_advisor(azioni, gids, 1.0)
    assert set(tutti) == set(gids) and tutti["i0003"] == "toccato"
    assert sum(p == "campione" for p in tutti.values()) == 19
    assert F.scegli_per_advisor(azioni, gids, 0.0) == {"i0003": "toccato"}
    # item senza azione: contano fra gli altri (con quota 1.0 ci sono tutti)
    assert set(F.scegli_per_advisor({}, gids, 1.0)) == set(gids)
    assert F.scegli_per_advisor({}, gids, 0.0) == {}


def test_scegli_per_advisor_non_cambia_dopo_che_decidi_ha_assorbito_il_controllo():
    gids = ["i0001", "i0002", "i0003", "i0004"]
    prima = {g: _azione_pulita() for g in gids}
    assorbita = {
        **_azione_pulita(),
        "segnali": ["advisor_dissente_T1"],
        "giudice": ["advisor_dissente"],
    }
    dopo = {**prima, "i0002": assorbita}
    for quota in (0.0, 0.5, 1.0):
        assert F.scegli_per_advisor(dopo, gids, quota) == F.scegli_per_advisor(prima, gids, quota)


# ------------------------------------------------------------------- advisor: confronto e tassi

TESTO_C = "p" * 100 + ELLE + "s" * 100


def test_confronta_advisor_accordo_dissenso_e_non_confrontabile():
    base = {
        "T1": {"risposta": ELLE},
        "T2": {"autonoma": "si", "manca": "nulla"},
        "T4": {"tipo": "riga_tabella"},
    }
    ok = F.confronta_advisor(TESTO_C, _item(), base, base, perche="toccato")
    assert ok == _controllo()  # stesso formato di controllo_l1.jsonl
    # T1 concorda se lo STATO e' lo stesso (anche con un'altra porzione di testo dello span)
    parte = F.confronta_advisor(
        TESTO_C, _item(), base, {**base, "T1": {"risposta": "Net revenues 1,234"}}
    )
    assert parte["T1"] == _concorda("nello_span")
    dis = {
        "T1": {"risposta": "NON_TROVATO"},
        "T2": {"autonoma": "no", "manca": "anno"},
        "T4": {"tipo": "frase"},
    }
    d = F.confronta_advisor(TESTO_C, _item(), base, dis)
    assert d["T1"] == _dissente("nello_span", "non_trovato")
    assert d["T2"] == _dissente("si", "no") and d["T4"] == _dissente("riga_tabella", "frase")
    assert F.dissensi_advisor(d) == ["T1", "T2", "T4"]
    # uscite mancanti dall'advisor o dal triage: concorda None, mai False
    mancano = F.confronta_advisor(TESTO_C, _item(), base, {"T1": None, "T2": None, "T4": None})
    assert mancano["T1"] == {"base": "nello_span", "advisor": "mancante", "concorda": None}
    assert mancano["T2"] == {"base": "si", "advisor": None, "concorda": None}
    assert F.dissensi_advisor(mancano) == []
    senza_base = F.confronta_advisor(TESTO_C, _item(), {"T1": None, "T2": None, "T4": None}, base)
    assert all(senza_base[t]["concorda"] is None for t in ("T1", "T2", "T4"))
    # T4 non richiesto
    assert F.confronta_advisor(TESTO_C, _item(), base, base, con_t4=False)["T4"] is None


def test_tassi_accordo_per_compito_e_filtro_sui_gid():
    righe = [
        _controllo(gid="a", perche="toccato"),
        _controllo(gid="b", perche="campione", T1=_dissente("nello_span", "fuori"), T4=None),
        _controllo(
            gid="c",
            perche="campione",
            T1={"base": "mancante", "advisor": "fuori", "concorda": None},
            T2=_dissente("si", "no"),
        ),
        _controllo(gid="fuori", perche="toccato", T1=_dissente("a", "b")),
    ]
    t = F.tassi_accordo(righe, ["a", "b", "c"])
    assert (t["n_item"], t["con_dissenso"], t["toccati"], t["campione"]) == (3, 2, 1, 2)
    assert t["per_compito"]["T1"] == {
        "n": 2,
        "concordi": 1,
        "dissensi": 1,
        "non_confrontabili": 1,
        "tasso": 0.5,
    }
    assert t["per_compito"]["T2"] == {
        "n": 3,
        "concordi": 2,
        "dissensi": 1,
        "non_confrontabili": 0,
        "tasso": 0.6667,
    }
    assert t["per_compito"]["T4"] == {
        "n": 2,
        "concordi": 2,
        "dissensi": 0,
        "non_confrontabili": 1,
        "tasso": 1.0,
    }
    assert F.tassi_accordo(righe)["n_item"] == 4  # senza filtro: tutte
    vuoto = F.tassi_accordo([])
    assert vuoto["n_item"] == 0 and vuoto["per_compito"]["T1"]["tasso"] is None


# ------------------------------------------------------------ script: file per variante e comandi


def test_script_percorso_dei_file_per_variante(lavoro):
    s, out, *_ = lavoro
    assert s.percorso("azioni") == out / "azioni.jsonl" == s.AZIONI  # r1: in OUT come sempre
    for nome, f in s.FILE_RISULTATI.items():
        assert s.percorso(nome, "r1") == out / f
        assert s.percorso(nome, "r1t") == out / "r1t" / f
    assert s.percorso("controllo", "r1t") == out / "r1t" / "controllo_l1.jsonl"
    assert s.kw_livelli("r1") == {} and s.kw_livelli("r1t") == {"livelli": "r1t"}
    with pytest.raises(SystemExit, match="livelli sconosciuto"):
        s.percorso("azioni", "zzz")
    assert not (out / "r1t").exists()  # calcolare un percorso non crea nulla


def test_script_piano_per_livello_conta_compiti_e_token_per_modello(lavoro, capsys):
    s, out, chiamate, _ = lavoro
    assert s.main(["piano", "triage", "--insieme", "fase1"]) == 0
    r1 = json.loads(capsys.readouterr().out)
    assert s.main(["piano", "triage", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    r1t = json.loads(capsys.readouterr().out)
    assert r1["compiti"] == r1t["compiti"] == 15 and set(r1["per_modello"]) == {LUNA}
    assert r1["per_modello"][LUNA]["compiti"] == 15
    # 3 item puntuali: T1 T2 T4 Luna (9), T3a T3b Terra (6)
    assert r1t["per_modello"][LUNA]["compiti"] == 9 and r1t["per_modello"][TERRA]["compiti"] == 6
    assert sum(m["token_stimati"] for m in r1t["per_modello"].values()) == r1t["token_stimati"]
    assert r1t["token_stimati"] == r1["token_stimati"] and r1t["chiamate_sol"] == 0
    assert chiamate == [] and not (out / "r1t").exists()


def test_script_esegui_triage_con_livelli_scrive_in_sottocartella(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    visti, opzioni = _spia(s, monkeypatch, nuova)
    prima = (out / "triage.jsonl").read_bytes()
    assert s.main(["esegui", "triage", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    assert (out / "triage.jsonl").read_bytes() == prima  # i risultati di r1 non si sovrascrivono
    righe = _righe(out / "r1t" / "triage.jsonl")
    assert [r["gid"] for r in righe] == ["i0001", "i0002", "i0003"]
    assert set(righe[0]) >= {"T1", "T3a", "T4"}
    assert [o["livelli"] for o in opzioni] == ["r1t"]
    modello = {c["id"]: c["model"] for c in visti}
    assert modello["i0001_T1"] == modello["i0001_T4"] == LUNA
    assert modello["i0001_T3a"] == modello["i0001_T3b"] == TERRA
    assert (out / "lavoro").exists() and not (out / "r1t" / "lavoro").exists()  # lavoro/ condiviso


def test_script_con_r1_i_file_restano_in_out_e_i_livelli_passati_sono_r1(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    visti, opzioni = _spia(s, monkeypatch, nuova)
    assert s.main(["esegui", "triage", "--insieme", "fase1"]) == 0
    assert all(o["livelli"] == "r1" for o in opzioni)
    assert {c["model"] for c in visti} == {LUNA} and not (out / "r1t").exists()
    assert len(_righe(out / "triage.jsonl")) == 4 + 3  # le 4 righe di prima + le 3 nuove, in append


def test_script_catena_completa_su_variante_non_tocca_i_file_di_r1(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    _con_triage_r1t(out)
    visti, opzioni = _spia(s, monkeypatch, nuova)
    for comando in ("decidi", "ripara", "verifica", "giudica"):
        assert s.main([comando, "--insieme", "fase1", "--livelli", "r1t"]) == 0, comando
    for nome in ("azioni", "riscritture", "verifica", "giudice"):
        assert (out / "r1t" / f"{nome}.jsonl").exists(), nome
        assert not (out / f"{nome}.jsonl").exists(), nome
    assert [c["id"] for c in visti if c["id"].endswith("R1")] == ["i0001r_R1"]
    modello = {c["id"]: (c["model"], c["thinking"]) for c in visti}
    assert modello["i0001r_R1"] == (TERRA, "low")
    assert modello["i0001v_T1"] == modello["i0001v_T2"] == (LUNA, "low")
    assert modello["i0001v_T3b"] == (TERRA, "low")
    assert modello["i0001g_J"] == (SOL, "medium")
    assert opzioni and all(o["livelli"] == "r1t" for o in opzioni)
    # la catena su r1 (default) funziona ancora nello stesso OUT e scrive i file di sempre
    assert s.main(["decidi", "--insieme", "fase1"]) == 0 and (out / "azioni.jsonl").exists()


def test_script_senza_triage_della_variante_errore_chiaro(lavoro):
    s, out, *_ = lavoro
    with pytest.raises(SystemExit, match="manca .*r1t.*triage.jsonl"):
        s.main(["decidi", "--insieme", "fase1", "--livelli", "r1t"])
    assert not (out / "r1t" / "azioni.jsonl").exists()


# ---------------------------------------------------------------------------- script: controlla


def test_script_controlla_accordo_dissenso_e_file_della_variante(lavoro, monkeypatch, capsys):
    s, out, _, nuova = lavoro
    _con_triage_r1t(out)
    visti, opzioni = _spia(
        s,
        monkeypatch,
        nuova,
        {
            "i0001c_T2": json.dumps(
                {"autonoma": "si", "manca": "nulla"}
            ),  # triage: no -> dissenso T2
            "i0002c_T4": json.dumps({"tipo": "indice"}),  # triage: frase -> dissenso T4
            "i0003c_T1": json.dumps(
                {"risposta": "NON_TROVATO"}
            ),  # triage: nello_span -> dissenso T1
        },
    )
    assert (
        s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    )  # quota 1.0 di default
    attesi = [f"i000{n}c_{t}" for n in (1, 2, 3) for t in ("T1", "T2", "T4")]
    assert [c["id"] for c in visti] == attesi
    assert all((c["model"], c["thinking"]) == (TERRA, "low") for c in visti)
    assert opzioni[-1]["livelli"] == "r1t"
    righe = {r["gid"]: r for r in _righe(out / "r1t" / "controllo_l1.jsonl")}
    assert set(righe) == {"i0001", "i0002", "i0003"}
    assert not (out / "controllo_l1.jsonl").exists() and not (out / "azioni.jsonl").exists()
    assert (
        righe["i0001"]["T2"] == _dissente("no", "si") and righe["i0001"]["T1"]["concorda"] is True
    )
    assert righe["i0002"]["T4"] == _dissente("frase", "indice")
    assert righe["i0002"]["T2"]["concorda"] is True
    assert righe["i0003"]["T1"] == _dissente("nello_span", "non_trovato")
    assert {r["perche"] for r in righe.values()} == {
        "campione"
    }  # senza azioni nessuno e' "toccato"
    testo = capsys.readouterr().out
    for atteso in (
        "T1: accordo 66.7% (2/3)",
        "T2: accordo 66.7% (2/3)",
        "T4: accordo 66.7% (2/3)",
        "con almeno un dissenso: 3/3",
    ):
        assert atteso in testo, atteso

    # decidi sulla variante assorbe da solo il controllo della variante: segnale + motivo, nessun'altra modifica
    assert s.main(["decidi", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    azioni = {r["gid"]: r for r in _righe(out / "r1t" / "azioni.jsonl")}
    assert azioni["i0002"]["segnali"] == ["advisor_dissente_T4"]
    assert azioni["i0002"]["giudice"] == ["advisor_dissente"]
    assert azioni["i0003"]["segnali"] == ["advisor_dissente_T1"]
    assert azioni["i0001"]["segnali"][-1] == "advisor_dissente_T2" and azioni["i0001"]["riscrivere"]
    assert all(a["scarta"] is None and a["intestazione"] is None for a in azioni.values())
    assert F.da_giudicare(azioni["i0002"]) and "controllo dell'advisor" in capsys.readouterr().out
    # lo stesso decidi su r1 non vede il controllo di r1t
    assert s.main(["decidi", "--insieme", "fase1"]) == 0
    assert not any(
        x.startswith("advisor_") for r in _righe(out / "azioni.jsonl") for x in r["segnali"]
    )


def test_script_decidi_controllo_esplicito_deve_esistere(lavoro, tmp_path):
    s, out, *_ = lavoro
    with pytest.raises(SystemExit, match="manca il file del controllo"):
        s.main(["decidi", "--insieme", "fase1", "--controllo", str(tmp_path / "non_c_e.jsonl")])
    _scrivi_jsonl(tmp_path / "c.jsonl", [_controllo(gid="i0002", T4=_dissente("frase", "indice"))])
    assert s.main(["decidi", "--insieme", "fase1", "--controllo", str(tmp_path / "c.jsonl")]) == 0
    azioni = {r["gid"]: r for r in _righe(out / "azioni.jsonl")}
    assert azioni["i0002"]["giudice"] == ["advisor_dissente"] and azioni["i0003"]["giudice"] == []


def test_script_controlla_quota_riproducibile_e_toccati_stabili_dopo_decidi(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    _con_triage_r1t(out)
    visti, _ = _spia(s, monkeypatch, nuova)
    assert (
        s.main(["decidi", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    )  # i0001 e' l'unico toccato
    assert s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--quota", "0"]) == 0
    assert [c["id"] for c in visti] == ["i0001c_T1", "i0001c_T2", "i0001c_T4"]
    righe = _righe(out / "r1t" / "controllo_l1.jsonl")
    assert [(r["gid"], r["perche"]) for r in righe] == [("i0001", "toccato")]
    # quota 0.5 sui 2 non toccati: 1 item, sempre lo stesso a ogni lancio
    scelte = []
    for _ in range(2):
        visti.clear()
        assert (
            s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--quota", "0.5"]) == 0
        )
        scelte.append(sorted({c["id"][:5] for c in visti}))
    assert scelte[0] == scelte[1] and len(scelte[0]) == 2 and "i0001" in scelte[0]
    # quota 1.0: tutti gli item dell'insieme
    visti.clear()
    assert s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--quota", "1.0"]) == 0
    assert sorted({c["id"][:5] for c in visti}) == ["i0001", "i0002", "i0003"]
    # le righe si uniscono per gid, nessun doppione
    assert len(_righe(out / "r1t" / "controllo_l1.jsonl")) == 3


def test_script_controlla_uscita_non_valida_dell_advisor_non_e_un_dissenso(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    _con_triage_r1t(out)
    guasti = {"i0001c_T1": "boh, non lo so", "i0002c_T2": '{"autonoma": "forse"}'}
    _spia(s, monkeypatch, nuova, guasti)
    assert s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    righe = {r["gid"]: r for r in _righe(out / "r1t" / "controllo_l1.jsonl")}
    assert righe["i0001"]["T1"] == {"base": "nello_span", "advisor": "mancante", "concorda": None}
    assert righe["i0002"]["T2"] == {"base": "si", "advisor": None, "concorda": None}
    # l'unico dissenso vero e' T2 di i0001 (triage: no, advisor: si); le uscite non valide non contano
    assert [g for g, r in righe.items() if F.dissensi_advisor(r)] == ["i0001"]
    assert F.dissensi_advisor(righe["i0001"]) == ["T2"]
    assert s.main(["decidi", "--insieme", "fase1", "--livelli", "r1t"]) == 0
    segnali = [x for r in _righe(out / "r1t" / "azioni.jsonl") for x in r["segnali"]]
    assert [x for x in segnali if x.startswith("advisor_")] == ["advisor_dissente_T2"]


def test_script_controlla_dry_run_senza_file_non_scrive_e_non_chiama_modelli(
    lavoro, monkeypatch, capsys
):
    s, out, chiamate, nuova = lavoro
    visti, _ = _spia(s, monkeypatch, nuova)
    # d3 vero su i0002: il codice scarta gia' per indice, T4 dell'advisor non serve
    items = _righe(out / "items.jsonl")
    items[1]["d3"] = True
    _scrivi_jsonl(out / "items.jsonl", items)
    assert s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--dry-run"]) == 0
    testo = capsys.readouterr().out
    assert "ATTENZIONE" in testo and "T4 saltato per d3 su 1" in testo
    stima = json.loads(testo.split("controlla/fase1: ")[1].splitlines()[0])
    assert stima["compiti"] == 8 and set(stima["per_modello"]) == {
        TERRA
    }  # 3 item x (T1, T2) + 2 T4
    assert visti == [] and chiamate == []
    assert not (out / "r1t").exists() and not (out / "lavoro").exists()


def test_script_controlla_senza_triage_o_azioni_in_esecuzione_vera_si_ferma(lavoro, monkeypatch):
    s, out, _, nuova = lavoro
    visti, _ = _spia(s, monkeypatch, nuova)
    with pytest.raises(SystemExit, match="manca .*triage.jsonl"):
        s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t"])
    _con_triage_r1t(out)
    with pytest.raises(SystemExit, match="manca .*azioni.jsonl.*--quota 1.0"):
        s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--quota", "0.3"])
    with pytest.raises(SystemExit, match="--quota deve stare fra 0 e 1"):
        s.main(["controlla", "--insieme", "fase1", "--livelli", "r1t", "--quota", "1.5"])
    assert visti == []
