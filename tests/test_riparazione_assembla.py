"""Assemblaggio e valutazione della Fase 1: stato per item, record finale, file di uscita, report. Nessun modello."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from ar.data import riparazione_assembla as A

RADICE = Path(__file__).resolve().parents[1]

RIGA = "Balance 229.9 173.2 12.0 414.1"
TESTO = f"Annual Report 2023\nCurrent Prepaid\nDeferred Total\n{RIGA}\nSecondo paragrafo senza numeri.\n"
S = TESTO.index(RIGA)
E = S + len(RIGA)
HO_S = TESTO.index("Deferred Total")  # intestazione attuale: solo l'ultima riga
HO_E = HO_S + len("Deferred Total")
HN_S = TESTO.index("Current Prepaid")  # intestazione nuova: le due righe
HN_E = HO_E
HEADER_VECCHIO = "Deferred Total"
HEADER_NUOVO = TESTO[HN_S:HN_E]
DOMANDA = "Quanto vale il saldo?"
DOMANDA_NUOVA = "Quanto vale il saldo prepagato di Alfa nel 2023?"

NUOVA = {"scelta": "nuova", "corretta": "si", "autonoma": "si", "motivo": "ok"}
ORIGINALE = {
    "scelta": "originale",
    "corretta": "si",
    "autonoma": "si",
    "motivo": "meglio l'originale",
}
R_OK = {"nuova": DOMANDA_NUOVA, "ok": True}
V_OK = {"ok": True}
INTEST = {"ids": [2, 3], "span": [HN_S, HN_E], "prima": [3]}
RISCRIVERE = {"motivi": ["autonomia"], "manca": "emittente", "ambito": None, "titolo": None}


def azione(**kw) -> dict:
    return {
        "segnali": [],
        "scarta": None,
        "intestazione": None,
        "riscrivere": None,
        "giudice": [],
        **kw,
    }


def giud(**kw) -> dict:
    return {**NUOVA, **kw}


# ------------------------------------------------------------------------------------- stato_finale


def _stato(az, ri=None, ve=None, gi=None) -> tuple[str, str, list[str]]:
    s = A.stato_finale(az, ri, ve, gi)
    return s["stato"], s["motivo"], s["tipi"]


def test_stato_in_attesa_senza_azione_e_scarto_del_triage():
    assert _stato(None) == ("in_attesa", "manca_azione", [])
    # lo scarto del triage vale anche se un giudizio dice altro
    assert _stato(azione(scarta="indice"), gi=NUOVA) == ("scartata", "indice", [])


def test_stato_invariata_senza_proposta_ne_giudice():
    assert _stato(azione()) == ("invariata", "nessuna_modifica", [])
    assert _stato(azione(segnali=["t2_non_autonoma"])) == ("invariata", "nessuna_modifica", [])


def test_stato_in_attesa_se_serve_il_giudice_e_manca():
    assert _stato(azione(giudice=["campione"])) == ("in_attesa", "manca: giudice", [])
    assert _stato(azione(intestazione=INTEST)) == ("in_attesa", "manca: giudice", [])
    # riscrittura non ancora eseguita / verifica non ancora eseguita / riscrittura rifiutata dal codice
    az = azione(riscrivere=RISCRIVERE)
    assert _stato(az)[:2] == ("in_attesa", "manca: riscrittura, giudice")
    assert _stato(az, R_OK)[:2] == ("in_attesa", "manca: verifica, giudice")
    assert _stato(az, {"nuova": None, "ok": False})[:2] == ("in_attesa", "manca: giudice")


def test_stato_giudice_scarta_e_originale():
    az = azione(intestazione=INTEST)
    assert _stato(az, gi=giud(scelta="scarta", motivo="frammento")) == ("scartata", "frammento", [])
    assert _stato(az, gi={"scelta": "scarta"})[:2] == ("scartata", "giudice_scarta")
    assert _stato(az, gi=ORIGINALE) == ("invariata", "modifica_rifiutata", [])
    # il giudice e' severo: l'originale tenuto ma non pulito si scarta (falsi negativi del triage)
    assert _stato(az, gi={**ORIGINALE, "corretta": "parziale"})[:2] == (
        "scartata",
        "giudice_non_pulita",
    )
    assert _stato(az, gi={**ORIGINALE, "autonoma": "no"})[:2] == ("scartata", "giudice_non_pulita")
    # item pulito del campione del 10%: nessuna proposta, solo il giudizio
    campione = azione(giudice=["campione"])
    assert _stato(campione, gi=ORIGINALE) == ("invariata", "giudice_conferma", [])
    assert _stato(campione, gi={**ORIGINALE, "corretta": "no"})[:2] == (
        "scartata",
        "giudice_non_pulita",
    )
    assert _stato(campione, gi=giud(scelta="scarta", motivo="vaga"))[:2] == ("scartata", "vaga")


def test_stato_nuova_modificata_con_i_tipi_giusti():
    assert _stato(azione(riscrivere=RISCRIVERE), R_OK, V_OK, NUOVA) == (
        "modificata",
        "giudice_nuova",
        ["riscrittura"],
    )
    assert _stato(azione(intestazione=INTEST), gi=NUOVA) == (
        "modificata",
        "giudice_nuova",
        ["intestazione"],
    )
    az = azione(riscrivere=RISCRIVERE, intestazione=INTEST)
    assert _stato(az, R_OK, V_OK, NUOVA)[2] == ["riscrittura", "intestazione"]
    # una riscrittura presente ma non richiesta dall'azione non conta
    assert _stato(azione(intestazione=INTEST), R_OK, V_OK, NUOVA)[2] == ["intestazione"]


@pytest.mark.parametrize(
    ("ri", "ve"),
    [
        (R_OK, {"ok": False}),  # verifica negativa
        ({"nuova": DOMANDA_NUOVA, "ok": False}, V_OK),  # il codice ha rifiutato la riscrittura
        ({"nuova": None, "ok": True}, V_OK),  # nessuna domanda proposta
        ({"nuova": "   ", "ok": True}, V_OK),
    ],
)
def test_stato_nuova_con_riscrittura_non_verificata(ri, ve):
    assert _stato(azione(riscrivere=RISCRIVERE), ri, ve, NUOVA) == (
        "scartata",
        "riscrittura_non_verificata",
        [],
    )
    # con un'intestazione da cambiare si modifica solo quella
    st = _stato(azione(riscrivere=RISCRIVERE, intestazione=INTEST), ri, ve, NUOVA)
    assert st == ("modificata", "giudice_nuova_riscrittura_non_verificata", ["intestazione"])


def test_stato_nuova_ma_fasi_a_monte_non_eseguite():
    az = azione(riscrivere=RISCRIVERE)
    assert _stato(az, None, None, NUOVA) == ("in_attesa", "manca: riscrittura", [])
    assert _stato(az, R_OK, None, NUOVA) == ("in_attesa", "manca: verifica", [])
    # ma se il giudice scarta o tiene l'originale la verifica non serve
    assert _stato(az, R_OK, None, ORIGINALE)[0] == "invariata"
    assert _stato(az, R_OK, None, giud(scelta="scarta"))[0] == "scartata"


def test_stato_nuova_senza_alcuna_proposta_e_scelta_sconosciuta():
    campione = azione(giudice=["campione"])
    assert _stato(campione, gi=NUOVA) == ("invariata", "nessuna_proposta", [])
    assert _stato(campione, gi={**NUOVA, "corretta": "no"})[:2] == (
        "scartata",
        "giudice_non_pulita",
    )
    assert _stato(campione, gi=giud(scelta="boh"))[:2] == ("in_attesa", "giudice_non_valido")


def test_stato_modificata_non_controlla_il_giudizio_sul_nuovo():
    # come da contratto: solo l'invariata si scarta se il giudizio non e' pieno (la matrice avvisa a parte)
    assert _stato(azione(intestazione=INTEST), gi=giud(corretta="parziale"))[0] == "modificata"


# ------------------------------------------------------------------------------------ record_finale


def _record(qid="q1", header=True) -> dict:
    spans = [[S, E]] + ([[HO_S, HO_E]] if header else [])
    return {
        "qid": qid, "doc_id": "d1", "type": "tabella", "question": DOMANDA, "answer_char_spans": spans,
        "answer_text": RIGA, "header_text": HEADER_VECCHIO if header else None, "hop2": None, "lingua": "it",
        "generator": {"model": "m", "prompt_version": "p2"}, "finestra": [0, len(TESTO)], "pagine": [1, 1],
        "teacher_filter": None, "split": "dev",
    }  # fmt: skip


def _item(gid="i0001", qid="q1") -> dict:
    return {
        "gid": gid, "qid": qid, "doc_id": "d1", "tipo": "tabella", "domanda": DOMANDA, "risposta": RIGA,
        "span": [S, E], "span_intestazione": [HO_S, HO_E], "header_attuale": HEADER_VECCHIO,
    }  # fmt: skip


def _stato_dict(tipi, stato="modificata") -> dict:
    return {"stato": stato, "motivo": "giudice_nuova", "tipi": tipi}


def test_record_finale_intestazione_nuova_span_e_header_letterali():
    orig = _record()
    copia = copy.deepcopy(orig)
    fin = A.record_finale(
        orig,
        _item(),
        _stato_dict(["intestazione"]),
        None,
        azione(intestazione=INTEST),
        NUOVA,
        TESTO,
    )
    assert orig == copia  # l'originale non si muta
    assert fin["answer_char_spans"] == [[S, E], [HN_S, HN_E]]
    assert fin["header_text"] == HEADER_NUOVO == TESTO[HN_S:HN_E] and "\n" in fin["header_text"]
    assert fin["question"] == DOMANDA  # la domanda non cambia
    assert (
        fin["answer_text"] == RIGA and fin["answer_char_spans"][0] == orig["answer_char_spans"][0]
    )
    assert fin["riparazione"] == {
        "versione": "r1",
        "tipi": ["intestazione"],
        "domanda_originale": None,
        "header_originale": HEADER_VECCHIO,
        "span_header_originale": [HO_S, HO_E],
        "giudice": NUOVA,
    }


def test_record_finale_riscrittura_e_intestazione_su_record_senza_header():
    orig = _record(header=False)
    st = _stato_dict(["riscrittura", "intestazione"])
    fin = A.record_finale(
        orig, None, st, R_OK, azione(riscrivere=RISCRIVERE, intestazione=INTEST), NUOVA, TESTO
    )
    assert fin["question"] == DOMANDA_NUOVA
    assert fin["answer_char_spans"] == [[S, E], [HN_S, HN_E]] and fin["header_text"] == HEADER_NUOVO
    assert fin["riparazione"]["domanda_originale"] == DOMANDA
    assert (
        fin["riparazione"]["header_originale"] is None
        and fin["riparazione"]["span_header_originale"] is None
    )
    assert fin["answer_text"] == RIGA


def test_record_finale_solo_riscrittura_lascia_intestazione_e_span():
    orig = _record()
    fin = A.record_finale(
        orig, _item(), _stato_dict(["riscrittura"]), R_OK, azione(riscrivere=RISCRIVERE), NUOVA
    )
    assert fin["question"] == DOMANDA_NUOVA
    assert (
        fin["answer_char_spans"] == orig["answer_char_spans"]
        and fin["header_text"] == HEADER_VECCHIO
    )
    assert fin["riparazione"]["header_originale"] is None and fin["riparazione"]["tipi"] == [
        "riscrittura"
    ]
    assert {k: v for k, v in fin.items() if k not in ("question", "riparazione")} == {
        k: v for k, v in orig.items() if k != "question"
    }


def test_record_finale_invariata_e_copia_con_riparazione_vuota():
    orig = _record()
    fin = A.record_finale(
        orig, _item(), {"stato": "invariata", "motivo": "x", "tipi": []}, None, azione(), ORIGINALE
    )
    assert {k: v for k, v in fin.items() if k != "riparazione"} == orig and fin is not orig
    assert fin["riparazione"]["tipi"] == [] and fin["riparazione"]["giudice"] == ORIGINALE
    assert fin["riparazione"]["domanda_originale"] is None
    nessuno = A.record_finale(
        orig, None, {"stato": "invariata", "motivo": "x", "tipi": []}, None, azione(), None
    )
    assert nessuno["riparazione"]["giudice"] is None


def test_record_finale_rifiuta_i_casi_incoerenti():
    orig = _record()
    st = _stato_dict(["intestazione"])
    az = azione(intestazione=INTEST)
    with pytest.raises(ValueError, match="serve il testo"):
        A.record_finale(orig, None, st, None, az, NUOVA, None)
    for span in ([5, 5], [HN_S, len(TESTO) + 1], [-1, 4], None):
        with pytest.raises(ValueError, match="non valido"):
            A.record_finale(
                orig, None, st, None, azione(intestazione={"ids": [1], "span": span}), NUOVA, TESTO
            )
    with pytest.raises(ValueError, match="senza domanda nuova"):
        A.record_finale(
            orig, None, _stato_dict(["riscrittura"]), {"nuova": None, "ok": True}, azione(), NUOVA
        )
    with pytest.raises(ValueError, match="non coincide"):
        A.record_finale(orig, {**_item(), "span": [1, 2]}, st, None, az, NUOVA, TESTO)
    for stato in ("scartata", "in_attesa"):
        with pytest.raises(ValueError, match="solo invariata o modificata"):
            A.record_finale(orig, None, _stato_dict([], stato), None, az, NUOVA, TESTO)


# --------------------------------------------------------------------------------- insieme di prova

# gid -> (etichetta, difetti, azione, riscrittura, verifica, giudice)
CASI = {
    "i0001": ("r0001", ["intestazione"], azione(segnali=["intestazione_incompleta"], intestazione=INTEST), None, None, NUOVA),
    "i0002": ("r0002", ["ambito", "non_autonoma"], azione(segnali=["ambito", "t2_non_autonoma"], riscrivere=RISCRIVERE), R_OK, V_OK, NUOVA),
    "i0003": ("r0003", ["indice"], azione(segnali=["indice"], scarta="indice"), None, None, None),
    "i0004": ("r0004", ["frammento"], azione(), None, None, None),
    "i0005": ("r0005", ["intestazione", "ambito"], azione(segnali=["intestazione_incompleta"], intestazione=INTEST), None, None, NUOVA),
    "i0006": ("r0006", [], azione(), None, None, None),
    "i0007": ("r0007", [], azione(segnali=["t2_non_autonoma"], riscrivere=RISCRIVERE), R_OK, V_OK, NUOVA),
    "i0008": ("r0008", ["duplicato_semantico"], azione(giudice=["campione"]), None, None, {**ORIGINALE, "corretta": "no"}),
    "i0009": ("r0009", ["non_autonoma"], azione(segnali=["t2_non_autonoma"], riscrivere=RISCRIVERE), R_OK, V_OK, ORIGINALE),
    "i0010": ("r0010", ["intestazione"], azione(segnali=["intestazione_incompleta"], intestazione=INTEST), None, None, None),
}  # fmt: skip
# controlli negativi: il qid e' quello della domanda di un record reale (item chimera)
CONTROLLI = {
    "i0011": ("q1", azione(segnali=["t1_non_trovato"]), None, None, giud(scelta="scarta", motivo="risposta_non_trovata")),
    "i0012": ("q2", azione(riscrivere=RISCRIVERE), R_OK, V_OK, NUOVA),
    "i0013": ("q3", azione(segnali=["t1_non_trovato"], scarta="indice"), None, None, None),
}  # fmt: skip


def _jsonl(path: Path, righe) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), encoding="utf-8"
    )


def _scrivi(tmp_path: Path, *, fasi: bool = True) -> dict:
    """Cartella OUT finta (con o senza i file delle fasi), dev e text.txt; restituisce i percorsi."""
    out, dev, estratti = tmp_path / "out", tmp_path / "dev.jsonl", tmp_path / "estratti"
    (estratti / "d1").mkdir(parents=True)
    (estratti / "d1" / "text.txt").write_text(TESTO, encoding="utf-8")
    originali = [_record(f"q{i}") for i in range(1, 11)]
    _jsonl(dev, originali)
    items, chiave, etichette = [], {}, {}
    for g, (et, difetti, *_resto) in CASI.items():
        qid = f"q{int(g[1:])}"
        items.append(_item(g, qid))
        chiave[g] = {"qid": qid, "etichetta": et, "controllo": None}
        etichette[g] = {"id": et, "verdetto": {}, "difetti": difetti}
    for g, (qid, *_resto) in CONTROLLI.items():
        items.append({**_item(g, qid), "risposta": "risposta di un altro"})
        chiave[g] = {
            "qid": qid,
            "etichetta": None,
            "controllo": {"qid_domanda": qid, "qid_risposta": "q9"},
        }
    out.mkdir()
    _jsonl(out / "items.jsonl", items)
    (out / "chiave.json").write_text(json.dumps(chiave), encoding="utf-8")
    (out / "etichette.json").write_text(json.dumps(etichette), encoding="utf-8")
    (out / "fase1.json").write_text(
        json.dumps(
            {"etichettati": sorted(CASI), "controlli": sorted(CONTROLLI), "fase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    if fasi:
        tutti = [(g, c[2], c[3], c[4], c[5]) for g, c in CASI.items()] + [
            (g, c[1], c[2], c[3], c[4]) for g, c in CONTROLLI.items()
        ]
        _jsonl(out / "azioni.jsonl", [{"gid": g, **az} for g, az, *_ in tutti])
        _jsonl(
            out / "riscritture.jsonl",
            [{"gid": g, "controlli": {}, **ri} for g, _, ri, _, _ in tutti if ri],
        )
        _jsonl(
            out / "verifica.jsonl",
            [{"gid": g, "controlli": {}, **ve} for g, _, _, ve, _ in tutti if ve],
        )
        _jsonl(out / "giudice.jsonl", [{"gid": g, **gi} for g, *_, gi in tutti if gi])
        luna, sol = "openai-codex/gpt-6-luna", "openai-codex/gpt-6.2-sol"
        base = {
            "t": 1.0,
            "ts": "x",
            "stato": "ok",
            "valida": True,
            "cache": 0,
            "ragionamento": 0,
            "errore": "",
        }
        _jsonl(
            out / "lavoro" / "registro.jsonl",
            [
                {**base, "id": "i0001_T1", "modello": luna, "token": 100, "in": 90, "out": 10, "dur": 10.0},
                {**base, "id": "i0001_T2", "modello": luna, "token": 50, "in": 40, "out": 10, "dur": 20.0},
                {**base, "id": "i0002r_R1", "modello": luna, "token": 200, "in": 150, "out": 50, "dur": 30.0},
                {**base, "id": "i0002v_T1", "modello": luna, "token": 80, "in": 70, "out": 10, "dur": 40.0},
                {**base, "id": "i0002g_J", "modello": sol, "token": 1000, "in": 400, "out": 100, "ragionamento": 500, "dur": 60.0},
                {**base, "id": "i0003_T4", "modello": luna, "token": 0, "in": 0, "out": 0, "stato": "failed", "valida": False, "dur": None},
                {**base, "id": "i0004_T2", "modello": luna, "token": 10, "in": 5, "out": 5, "valida": False, "dur": 5.0},
                {**base, "id": "i0999_T1", "modello": luna, "token": 7, "in": 7, "out": 0, "dur": 1.0},
            ],
        )  # fmt: skip
    return {"out": out, "dev": dev, "estratti": estratti}


def _carica_e_assembla(p: dict, gids=None):
    es = A.carica_esiti(p["out"])
    originali = {r["qid"]: r for r in A.leggi_jsonl(p["dev"])}
    gids = gids or A.gid_insieme("fase1", es)
    res = A.assembla(
        gids, originali, es.items, es.chiave, es.azioni, es.riscritture, es.verifiche, es.giudizi,
        A.testo_documento(p["estratti"]),
    )  # fmt: skip
    return es, originali, res


# --------------------------------------------------------------------------------------- assembla


def test_assembla_esclude_i_controlli_e_separa_gli_esiti(tmp_path):
    p = _scrivi(tmp_path)
    _, originali, (finali, scartate, modifiche, in_attesa) = _carica_e_assembla(p)
    qid_finali = [r["qid"] for r in finali]
    # invariate i0004 i0006 i0009; modificate i0001 i0002 i0005 i0007; scartate i0003 i0008; in attesa i0010
    assert sorted(qid_finali) == sorted(["q1", "q2", "q4", "q5", "q6", "q7", "q9"])
    assert [r["qid"] for r in scartate] == ["q3", "q8"]
    assert {r["scarto"] for r in scartate} == {"indice", "giudice_non_pulita"}
    assert in_attesa == ["i0010"]
    assert [m["gid"] for m in modifiche] == ["i0001", "i0002", "i0005", "i0007"]
    # nessun controllo in nessuna uscita (i loro qid coincidono con quelli di record veri: q1 q2 q3)
    assert len(finali) + len(scartate) + len(in_attesa) == 10
    assert all("scarto" not in r for r in finali)
    # scartate = originali + scarto, null'altro
    assert {k: v for k, v in scartate[0].items() if k != "scarto"} == originali["q3"]


def test_assembla_modifiche_prima_dopo_e_originali_intatti(tmp_path):
    p = _scrivi(tmp_path)
    _, originali, (finali, _, modifiche, _) = _carica_e_assembla(p)
    per_gid = {m["gid"]: m for m in modifiche}
    m1, m2 = per_gid["i0001"], per_gid["i0002"]
    assert m1["tipi"] == ["intestazione"] and m1["prima"]["header_text"] == HEADER_VECCHIO
    assert m1["dopo"]["header_text"] == HEADER_NUOVO and m1["dopo"]["answer_char_spans"][0] == [
        S,
        E,
    ]
    assert m2["tipi"] == ["riscrittura"] and m2["prima"]["question"] == DOMANDA
    assert m2["dopo"]["question"] == DOMANDA_NUOVA and m2["giudice"]["scelta"] == "nuova"
    assert per_gid["i0005"]["tipi"] == ["intestazione"]
    by_qid = {r["qid"]: r for r in finali}
    for r in finali:  # answer_text e span della riga mai toccati
        assert r["answer_text"] == RIGA and r["answer_char_spans"][0] == [S, E]
    assert by_qid["q4"]["riparazione"]["tipi"] == [] and by_qid["q9"]["question"] == DOMANDA
    assert originali["q1"]["header_text"] == HEADER_VECCHIO  # il file di dev non e' stato mutato


def test_assembla_senza_file_delle_fasi_e_tutto_in_attesa(tmp_path):
    p = _scrivi(tmp_path, fasi=False)
    es, _, (finali, scartate, modifiche, in_attesa) = _carica_e_assembla(p)
    assert es.azioni is None and es.registro is None and es.giudizi is None
    assert finali == [] and scartate == [] and modifiche == []
    assert in_attesa == sorted(CASI)  # i controlli non compaiono nemmeno qui


def test_carica_esiti_ultima_riga_per_gid_e_righe_illeggibili(tmp_path):
    p = _scrivi(tmp_path)
    with (p["out"] / "giudice.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"gid": "i0001", **ORIGINALE}) + "\n")  # vale l'ultima
        f.write(
            '{"gid": "i0002", "scelta"\n'
        )  # riga scritta a meta': saltata, non fa crollare nulla
    es = A.carica_esiti(p["out"])
    assert es.giudizi["i0001"]["scelta"] == "originale" and es.giudizi["i0002"]["scelta"] == "nuova"
    assert any("illeggibile" in a for a in es.avvisi)


def test_carica_esiti_senza_i_file_di_base_dice_cosa_fare(tmp_path):
    (tmp_path / "vuota").mkdir()
    with pytest.raises(FileNotFoundError, match="prepara"):
        A.carica_esiti(tmp_path / "vuota")


def test_gid_insieme(tmp_path):
    es = A.carica_esiti(_scrivi(tmp_path)["out"])
    assert A.gid_insieme("fase1a", es) == ["i0001"]
    assert len(A.gid_insieme("fase1", es)) == 13 and len(A.gid_insieme("tutti", es)) == 13
    with pytest.raises(ValueError):
        A.gid_insieme("boh", es)


# ----------------------------------------------------------------------------------- registro/costi


def test_classifica_chiamata_distingue_triage_e_verifica():
    assert A.classifica_chiamata("i0039_T1") == ("i0039", "triage", "T1")
    assert A.classifica_chiamata("i0039v_T1") == ("i0039", "verifica", "T1")
    assert A.classifica_chiamata("i0039v_T3b") == ("i0039", "verifica", "T3b")
    assert A.classifica_chiamata("i0039r_R1") == ("i0039", "riscrittura", "R1")
    assert A.classifica_chiamata("i0039g_J") == ("i0039", "giudice", "J")
    assert A.classifica_chiamata("i0039_T3a") == ("i0039", "triage", "T3a")
    assert A.classifica_chiamata("boh")[1] == "altro"


def test_costi_per_modello_fase_e_righe_fuori_insieme(tmp_path):
    es = A.carica_esiti(_scrivi(tmp_path)["out"])
    c = A.costi_da_registro(es.registro, set(A.gid_insieme("fase1", es)))
    assert c["righe_registro"] == 8 and c["righe_fuori_insieme"] == 1  # i0999 non e' dell'insieme
    assert c["totale"]["chiamate"] == 7 and c["totale"]["token"] == 1440
    assert c["totale"]["non_valide"] == 2 and c["totale"]["fallite"] == 1
    assert (
        c["totale"]["durata_mediana"] == 25.0
    )  # 10 20 30 40 60 5 (None scartato)... mediana di 6 valori
    assert set(c["per_fase"]) == {"triage", "riscrittura", "verifica", "giudice"}
    assert c["per_fase"]["triage"]["chiamate"] == 4 and c["per_fase"]["verifica"]["token"] == 80
    sol = c["per_modello"]["openai-codex/gpt-6.2-sol"]
    assert (
        sol["chiamate"] == 1
        and sol["ragionamento"] == 500
        and sol["in"] == 400
        and sol["out"] == 100
    )
    assert set(c["per_compito"]) >= {"triage/T1", "verifica/T1", "giudice/J", "riscrittura/R1"}
    assert A.costi_da_registro(None, None) is None


# ------------------------------------------------------------------------------------- esito_difetto


@pytest.mark.parametrize(
    ("difetti", "stato", "atteso"),
    [
        (["intestazione"], ("modificata", ["intestazione"]), "riparata"),
        (["ambito"], ("modificata", ["riscrittura"]), "riparata"),
        (["non_autonoma"], ("modificata", ["riscrittura", "intestazione"]), "riparata"),
        (["intestazione", "ambito"], ("modificata", ["intestazione"]), "riparata_in_parte"),
        (["intestazione", "ambito"], ("modificata", ["riscrittura", "intestazione"]), "riparata"),
        (["ambito"], ("modificata", ["intestazione"]), "modificata_incoerente"),
        (["indice"], ("modificata", ["intestazione"]), "modificata_incoerente"),
        (["intestazione", "indice"], ("modificata", ["intestazione"]), "riparata_in_parte"),
        (["frammento"], ("scartata", []), "scartata"),
        (["frammento"], ("invariata", []), "non_toccata"),
        (["intestazione"], ("in_attesa", []), "in_attesa"),
    ],
)
def test_esito_difetto(difetti, stato, atteso):
    st = {"stato": stato[0], "motivo": "x", "tipi": stato[1]}
    assert A.esito_difetto(difetti, st) == atteso


def test_esito_rifiutata_dal_giudice_solo_per_modifica_rifiutata():
    st = {"stato": "invariata", "motivo": "modifica_rifiutata", "tipi": []}
    assert A.esito_difetto(["ambito"], st) == "rifiutata_dal_giudice"
    assert A.esito_difetto(["ambito"], {**st, "motivo": "giudice_conferma"}) == "non_toccata"


def test_verdetto_obiettivo_non_dichiara_successi_con_item_in_attesa():
    assert A.verdetto_obiettivo(True, True, 0) == "raggiunto"
    assert A.verdetto_obiettivo(False, True, 3) == "non valutabile (3 in attesa)"
    assert A.verdetto_obiettivo(False, False, 3) == "non raggiunto"
    assert A.verdetto_obiettivo(False, True, 0) == "non raggiunto"


# ----------------------------------------------------------------------------------------- valuta


def _valuta(p: dict, insieme="fase1") -> dict:
    es = A.carica_esiti(p["out"])
    originali = {r["qid"]: r for r in A.leggi_jsonl(p["dev"])}
    return A.valuta(
        es, A.gid_insieme(insieme, es), originali, A.testo_documento(p["estratti"]), insieme, "ora"
    )


def test_valuta_esiti_misti(tmp_path):
    rep = _valuta(_scrivi(tmp_path))
    assert rep["n_etichettati"] == 10 and rep["n_controlli"] == 3
    d = rep["difetti_noti"]
    esiti = {x["id"]: x["esito"] for x in d["dettaglio"]}
    assert esiti == {
        "r0001": "riparata", "r0002": "riparata", "r0003": "scartata", "r0004": "non_toccata",
        "r0005": "riparata_in_parte", "r0009": "rifiutata_dal_giudice", "r0010": "in_attesa",
    }  # fmt: skip
    assert d["n"] == 7 and d["gestiti"] == 3 and d["esiti"]["riparata_in_parte"] == 1
    assert d["necessari"] == 6 and d["verdetto"] == "non raggiunto"  # 3 + 1 in attesa < 6

    p = rep[
        "puliti"
    ]  # i0006 intatta, i0007 modificata (degradata), i0008 scartata ma con duplicato non rilevabile
    assert p["n"] == 3 and p["n_non_rilevabili"] == 1 and p["non_rilevabili"] == ["r0008"]
    assert (
        p["toccati"] == 2
        and p["toccati_senza_non_rilevabili"] == 1
        and p["verdetto"] == "non raggiunto"
    )
    toccati = {v["gid"]: v for v in p["elenco_toccati"]}
    assert (
        toccati["i0007"]["domanda_prima"] == DOMANDA
        and toccati["i0007"]["domanda_dopo"] == DOMANDA_NUOVA
    )
    assert (
        toccati["i0007"]["giudice"]["scelta"] == "nuova" and not toccati["i0007"]["non_rilevabile"]
    )
    assert toccati["i0008"]["motivo"] == "giudice_non_pulita" and toccati["i0008"]["non_rilevabile"]

    c = rep[
        "controlli"
    ]  # i0011 scartato dal giudice, i0012 modificato (male), i0013 scartato dal triage
    assert (c["n"], c["scartati"], c["modificati"], c["invariati"], c["in_attesa"]) == (
        3,
        2,
        1,
        0,
        0,
    )
    assert c["necessari_scartati"] == 3 and c["verdetto"] == "non raggiunto"
    assert {x["gid"]: x["stato"] for x in c["elenco"]} == {
        "i0011": "scartata", "i0012": "modificata", "i0013": "scartata",
    }  # fmt: skip

    r = rep["resa"]  # 3 invariate (i0004 i0006 i0009) + 4 modificate su 10
    assert (r["invariata"], r["modificata"], r["scartata"], r["in_attesa"], r["su"]) == (
        3,
        4,
        2,
        1,
        10,
    )
    assert r["valore"] == 0.7 and r["valore_sui_decisi"] == round(7 / 9, 4)
    assert rep["stati"]["controlli"]["scartata"] == 2

    assert rep["costi"]["totale"]["chiamate"] == 7 and rep["costi"]["righe_fuori_insieme"] == 1
    assert {v["gid"] for v in rep["diff"]} == {"i0001", "i0002", "i0003", "i0005", "i0007", "i0008"}
    assert rep["avvisi"] == []
    assert rep["fasi"]["azioni"]["presente"] and rep["fasi"]["triage"]["presente"] is False


def test_valuta_matrice_dei_segnali(tmp_path):
    m = _valuta(_scrivi(tmp_path))["segnali"]
    assert m["segnali"] == sorted(
        {"intestazione_incompleta", "ambito", "t2_non_autonoma", "indice", "t1_non_trovato"}
    )
    r = m[
        "righe"
    ]  # un item con piu' difetti conta in ognuna delle sue righe (i0005: intestazione + ambito)
    assert r["intestazione"] == {
        "n": 3,
        "nessun_segnale": 0,
        "per_segnale": {"intestazione_incompleta": 3},
    }
    assert r["ambito"]["n"] == 2
    assert r["ambito"]["per_segnale"] == {
        "ambito": 1,
        "intestazione_incompleta": 1,
        "t2_non_autonoma": 1,
    }
    assert r["non_autonoma"]["per_segnale"] == {"ambito": 1, "t2_non_autonoma": 2}
    assert r["indice"]["per_segnale"] == {"indice": 1}
    assert r["frammento"] == {"n": 1, "nessun_segnale": 1, "per_segnale": {}}
    assert (
        r["pulito"]["n"] == 2 and r["pulito"]["nessun_segnale"] == 1
    )  # i0006 senza segnali, i0007 falso allarme
    assert r["pulito"]["per_segnale"] == {"t2_non_autonoma": 1}
    assert "duplicato_semantico (non rilevabile)" in r
    assert r["controllo negativo"]["per_segnale"] == {"t1_non_trovato": 2}
    assert r["controllo negativo"]["n"] == 3


def test_valuta_senza_fasi_non_dichiara_nulla(tmp_path):
    rep = _valuta(_scrivi(tmp_path, fasi=False))
    assert rep["stati"]["etichettati"]["in_attesa"] == 10 and rep["resa"]["valore"] == 0.0
    assert rep["resa"]["valore_sui_decisi"] is None
    assert rep["difetti_noti"]["verdetto"].startswith("non valutabile")
    assert rep["puliti"]["verdetto"].startswith(
        "non valutabile"
    )  # 0 toccati ma 3 in attesa: non e' un successo
    assert rep["controlli"]["verdetto"].startswith("non valutabile")
    assert rep["costi"] is None and rep["segnali"] is None
    assert not any(f["presente"] for f in rep["fasi"].values())
    md = A.report_md(rep)
    assert "in attesa" in md and "azioni.jsonl" in md and "Limiti" in md
    assert "advisor" in md and "n = 50" in md
    assert "in attesa" in A.riepilogo_terminale(rep)


def test_report_md_leggibile_con_diff_e_limiti(tmp_path):
    md = A.report_md(_valuta(_scrivi(tmp_path)))
    for atteso in (
        "## Difetti noti", "## Puliti", "## Controlli negativi", "## Costi", "## Segnali del triage", "## Limiti",
        "| item | etichetta |", "riparata_in_parte", "giudice_non_pulita", "Domanda prima:", "Domanda dopo:",
        "Intestazione prima:", "Intestazione dopo:", DOMANDA_NUOVA, "Deferred Total", "Current Prepaid",
        "non rilevabile", "advisor", "10 controlli", "Per modello", "gpt-6.2-sol",
    ):  # fmt: skip
        assert atteso in md, atteso
    # i ritorni a capo dentro i valori delle tabelle non rompono la tabella
    assert "Current Prepaid ⏎ Deferred Total" in md


def test_valuta_su_insieme_con_controlli_ok(tmp_path):
    """Obiettivo raggiunto solo con tutti gli item decisi: 9 scartati, 0 modificati."""
    p = _scrivi(tmp_path)
    es = A.carica_esiti(p["out"])
    # trasformo il set di prova: solo i 3 controlli, tutti scartati
    azioni = {g: {"gid": g, **azione(scarta="indice")} for g in CONTROLLI}
    es.azioni = azioni
    es.riscritture, es.verifiche, es.giudizi = {}, {}, {}
    rep = A.valuta(es, sorted(CONTROLLI), {}, lambda d: TESTO)
    assert rep["controlli"]["verdetto"] == "raggiunto" and rep["controlli"]["scartati"] == 3
    assert rep["difetti_noti"]["verdetto"].startswith("non applicabile")


# ----------------------------------------------------------------------------------------- CLI


def _cli():
    spec = importlib.util.spec_from_file_location(
        "revisione_gpt_valuta", RADICE / "scripts" / "revisione_gpt_valuta.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(p: dict, *extra: str) -> list[str]:
    return [
        "--out",
        str(p["out"]),
        "--dev",
        str(p["dev"]),
        "--estratti",
        str(p["estratti"]),
        *extra,
    ]


def test_cli_assembla_scrive_i_tre_file_e_stampa_i_conteggi(tmp_path, capsys):
    p = _scrivi(tmp_path)
    assert _cli().main(["assembla", "--insieme", "fase1", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert (
        "invariate 3, modificate 4, scartate 2, in attesa 1" in out
        and "controlli negativi esclusi: 3" in out
    )
    assert "ATTENZIONE" in out
    base = p["out"] / "dev-p2r1-2026-11-24.fase1"
    finali = A.leggi_jsonl(Path(f"{base}.jsonl"))
    scartate = A.leggi_jsonl(Path(f"{base}.scartate.jsonl"))
    modifiche = A.leggi_jsonl(Path(f"{base}.modifiche.jsonl"))
    assert (len(finali), len(scartate), len(modifiche)) == (7, 2, 4)
    # ordine del file di dev: q1 q2 q4 ...
    assert [r["qid"] for r in finali] == ["q1", "q2", "q4", "q5", "q6", "q7", "q9"]
    assert finali[0]["header_text"] == HEADER_NUOVO and finali[0]["answer_char_spans"] == [
        [S, E],
        [HN_S, HN_E],
    ]
    assert _cli().main(["assembla", "--prefisso", "mio", *_args(p)]) == 0
    assert (p["out"] / "mio.jsonl").exists() and (p["out"] / "mio.scartate.jsonl").exists()


def test_cli_assembla_con_file_mancanti(tmp_path, capsys):
    p = _scrivi(tmp_path, fasi=False)
    assert _cli().main(["assembla", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert "in attesa 10" in out and "azioni (azioni.jsonl): in attesa (file mancante)" in out
    assert (p["out"] / "dev-p2r1-2026-11-24.fase1.jsonl").read_text(encoding="utf-8") == ""


def test_cli_valuta_scrive_report_json_e_md(tmp_path, capsys):
    p = _scrivi(tmp_path)
    assert _cli().main(["valuta", "--insieme", "fase1", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert "difetti noti gestiti: 3/7" in out and "controlli scartati: 2/3" in out
    rep = json.loads((p["out"] / "fase1_report.json").read_text(encoding="utf-8"))
    assert rep["difetti_noti"]["gestiti"] == 3 and rep["versione"] == "r1" and rep["generato"]
    assert (p["out"] / "fase1_report.md").read_text(encoding="utf-8").startswith("# Valutazione")
    assert not (p["out"] / "dev-p2r1-2026-11-24.fase1.jsonl").exists()  # valuta non assembla


def test_cli_valuta_senza_fasi_stampa_in_attesa(tmp_path, capsys):
    p = _scrivi(tmp_path, fasi=False)
    assert _cli().main(["valuta", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert (
        "azioni: in attesa" in out and "giudice: in attesa" in out and "registro: in attesa" in out
    )
    assert "non valutabile" in out


def test_cli_senza_i_file_di_base_esce_con_errore(tmp_path, capsys):
    (tmp_path / "vuota").mkdir()
    assert _cli().main(["valuta", "--out", str(tmp_path / "vuota")]) == 2
    assert "prepara" in capsys.readouterr().err


def test_controlli_non_scartati_mostrano_prima_e_dopo(tmp_path):
    p = _scrivi(tmp_path)
    es = A.carica_esiti(p["out"])
    # il controllo i0011 (scartato dal giudice) diventa un controllo modificato nell'intestazione
    es.azioni["i0011"] = {"gid": "i0011", **azione(intestazione=INTEST)}
    es.giudizi["i0011"] = {"gid": "i0011", **NUOVA}
    originali = {r["qid"]: r for r in A.leggi_jsonl(p["dev"])}
    rep = A.valuta(es, A.gid_insieme("fase1", es), originali, A.testo_documento(p["estratti"]))
    voci = {x["gid"]: x for x in rep["controlli"]["elenco"]}
    v12, v11, v13 = voci["i0012"], voci["i0011"], voci["i0013"]
    assert v12["stato"] == "modificata" and v12["tipi"] == ["riscrittura"]
    assert v12["domanda_prima"] == DOMANDA and v12["domanda_dopo"] == DOMANDA_NUOVA
    assert v12["risposta"] == "risposta di un altro" and v12["giudice"]["scelta"] == "nuova"
    assert v11["stato"] == "modificata" and v11["tipi"] == ["intestazione"] and "errore" not in v11
    assert v11["header_prima"] == HEADER_VECCHIO and v11["header_dopo"] == HEADER_NUOVO
    assert v11["domanda_dopo"] == DOMANDA
    assert v13["stato"] == "scartata" and "domanda_dopo" not in v13
    md = A.report_md(rep)
    sezione = md.split("## Controlli negativi")[1].split("## Item modificati")[0]
    assert (
        "Controlli NON scartati" in sezione
        and DOMANDA_NUOVA in sezione
        and "Current Prepaid" in sezione
    )
    assert "risposta di un altro" in sezione and "i0013" in sezione  # i0013 sta solo nella tabella
    assert rep["controlli"]["verdetto"] == "non raggiunto"


def test_il_triage_si_conta_in_item_e_non_in_righe(tmp_path):
    p = _scrivi(tmp_path)
    _jsonl(
        p["out"] / "triage.jsonl",
        [{"gid": "i0001", "T1": {}}, {"gid": "i0001", "T2": {}}, {"gid": "i0002"}],
    )
    rep = _valuta(p)
    assert rep["fasi"]["triage"] == {
        "file": "triage.jsonl",
        "presente": True,
        "righe": 2,
        "unita": "item",
    }
    assert "eseguita, 2 item" in A.report_md(
        rep
    ) and "triage: eseguita (2 item)" in A.riepilogo_terminale(rep)
    assert rep["fasi"]["azioni"]["unita"] == "righe"


# ================================================================================ livelli e advisor

LUNA, TERRA, SOL = (
    "openai-codex/gpt-6-luna",
    "openai-codex/gpt-6.1-terra",
    "openai-codex/gpt-6.2-sol",
)
FILE_RISULTATI = ("azioni", "riscritture", "verifica", "giudice")


def _riga_registro(id_, modello, token, livelli=None) -> dict:
    riga = {
        "t": 1.0, "ts": "x", "id": id_, "modello": modello, "stato": "ok", "valida": True, "token": token,
        "in": token - 10, "out": 10, "cache": 0, "ragionamento": 0, "dur": 10.0, "errore": "",
    }  # fmt: skip
    return {**riga, "livelli": livelli} if livelli else riga


def _con_variante_r1t(p: dict, controllo=None) -> Path:
    """Copia i risultati di r1 in ``out/r1t`` (la variante) e aggiunge al registro condiviso le sue chiamate."""
    out = p["out"]
    (out / "r1t").mkdir()
    for nome in FILE_RISULTATI:
        shutil.copy(out / f"{nome}.jsonl", out / "r1t" / f"{nome}.jsonl")
    nuove = [
        _riga_registro("i0001c_T1", TERRA, 300, "r1t"),
        _riga_registro("i0001c_T2", TERRA, 200, "r1t"),
        _riga_registro("i0002_T3a", TERRA, 500, "r1t"),
        _riga_registro("i0002_T1", LUNA, 50, "r1t"),
        _riga_registro("i0002g_J", SOL, 900, "r1t"),
    ]
    with (out / "lavoro" / "registro.jsonl").open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in nuove))
    if controllo is not None:
        _jsonl(out / "r1t" / "controllo_l1.jsonl", controllo)
    return out / "r1t"


def _conf(base, advisor) -> dict:
    return {"base": base, "advisor": advisor, "concorda": base == advisor}


CONTROLLO_PROVA = [
    {"gid": "i0001", "perche": "toccato", "T1": _conf("nello_span", "nello_span"), "T2": _conf("si", "no"), "T4": _conf("frase", "frase")},
    {"gid": "i0002", "perche": "campione", "T1": _conf("nello_span", "fuori"), "T2": _conf("si", "si"), "T4": None},
    {"gid": "i0999", "perche": "campione", "T1": _conf("a", "b"), "T2": _conf("si", "no"), "T4": _conf("a", "b")},  # fuori insieme
]  # fmt: skip


def test_classifica_chiamata_riconosce_l_advisor():
    assert A.classifica_chiamata("i0039c_T1") == ("i0039", "advisor", "T1")
    assert A.classifica_chiamata("i0039c_T4") == ("i0039", "advisor", "T4")
    assert A.classifica_chiamata("i0039_T4") == ("i0039", "triage", "T4")  # senza lettera: triage


def test_famiglia_modello():
    assert [A.famiglia_modello(m) for m in (LUNA, TERRA, SOL)] == ["Luna", "Terra", "Sol"]
    assert (
        A.famiglia_modello("altro/modello") == "altro/modello" and A.famiglia_modello(None) == "?"
    )


def test_cartella_livelli_r1_e_in_out_gli_altri_in_sottocartella(tmp_path):
    assert A.cartella_livelli(tmp_path, "r1") == tmp_path
    assert A.cartella_livelli(tmp_path, "r1t") == tmp_path / "r1t"
    for nome in ("", "..", "a/b", "a\\b"):
        with pytest.raises(ValueError, match="non valido"):
            A.cartella_livelli(tmp_path, nome)


def test_carica_esiti_per_livello_legge_i_risultati_dalla_sottocartella(tmp_path):
    p = _scrivi(tmp_path)
    out = p["out"]
    es_r1 = A.carica_esiti(out)
    assert es_r1.livelli == "r1" and es_r1.azioni and es_r1.controllo is None
    (out / "r1t").mkdir()
    for nome in FILE_RISULTATI:
        shutil.move(out / f"{nome}.jsonl", out / "r1t" / f"{nome}.jsonl")
    assert (
        A.carica_esiti(out).azioni is None
    )  # r1: i file in OUT non ci sono piu', e' tutto in attesa
    es = A.carica_esiti(out, "r1t")
    assert es.livelli == "r1t" and es.azioni == es_r1.azioni and es.giudizi == es_r1.giudizi
    assert es.items == es_r1.items and es.chiave == es_r1.chiave  # input condivisi, letti da OUT
    assert es.registro == es_r1.registro  # il registro e' lo stesso, condiviso (lavoro/ in OUT)
    assert es.controllo is None and es.triage is None  # niente triage.jsonl nella variante


def test_costi_filtrati_per_livello_e_confronto_fra_livelli(tmp_path):
    p = _scrivi(tmp_path)
    _con_variante_r1t(p)
    es = A.carica_esiti(p["out"], "r1t")
    gids = set(A.gid_insieme("fase1", es))
    c = A.costi_da_registro(es.registro, gids, "r1t")
    assert c["livelli"] == "r1t" and c["totale"]["chiamate"] == 5 and c["totale"]["token"] == 1950
    assert c["righe_altri_livelli"] == 7 and c["righe_fuori_insieme"] == 1
    assert {k: v["chiamate"] for k, v in c["per_famiglia"].items()} == {
        "Luna": 1,
        "Sol": 1,
        "Terra": 3,
    }
    assert c["per_famiglia"]["Terra"]["token"] == 1000
    assert (
        c["per_fase"]["advisor"]["chiamate"] == 2 and c["per_compito"]["advisor/T1"]["token"] == 300
    )
    # il confronto fra livelli copre tutte le righe dell'insieme, qualunque sia il filtro
    assert {k: v["chiamate"] for k, v in c["per_livello"].items()} == {"r1": 7, "r1t": 5}
    # r1: le righe senza il campo livelli sono r1 e le righe di r1t non si mescolano
    c1 = A.costi_da_registro(es.registro, gids, "r1")
    assert (
        c1["totale"]["chiamate"] == 7
        and c1["totale"]["token"] == 1440
        and c1["righe_altri_livelli"] == 5
    )
    assert "advisor" not in c1["per_fase"]
    # senza filtro: invariato (tutte le righe dell'insieme)
    assert A.costi_da_registro(es.registro, gids)["totale"]["chiamate"] == 12


def test_valuta_con_advisor_tassi_di_accordo_e_costi_del_livello(tmp_path):
    p = _scrivi(tmp_path)
    _con_variante_r1t(p, CONTROLLO_PROVA)
    es = A.carica_esiti(p["out"], "r1t")
    originali = {r["qid"]: r for r in A.leggi_jsonl(p["dev"])}
    gids = A.gid_insieme("fase1", es)
    rep = A.valuta(es, gids, originali, A.testo_documento(p["estratti"]), "fase1", "ora")
    assert rep["livelli"] == "r1t" and rep["costi"]["totale"]["chiamate"] == 5
    adv = rep["advisor"]
    assert (adv["n_item"], adv["con_dissenso"], adv["toccati"], adv["campione"]) == (
        2,
        2,
        1,
        1,
    )  # i0999 e' fuori insieme
    assert adv["per_compito"]["T1"] == {
        "n": 2,
        "concordi": 1,
        "dissensi": 1,
        "non_confrontabili": 0,
        "tasso": 0.5,
    }
    assert adv["per_compito"]["T2"]["tasso"] == 0.5
    assert adv["per_compito"]["T4"] == {
        "n": 1,
        "concordi": 1,
        "dissensi": 0,
        "non_confrontabili": 1,
        "tasso": 1.0,
    }
    assert [x["gid"] for x in adv["elenco_dissensi"]] == ["i0001", "i0002"]
    assert (
        adv["elenco_dissensi"][0]["dissensi"] == {"T2": "si -> no"}
        and adv["elenco_dissensi"][0]["id"] == "r0001"
    )
    md = A.report_md(rep)
    for atteso in (
        "## Advisor del livello banale", "Livello di modelli: `r1t`", "2 item controllati (1 toccati, 1 campione); 2 con almeno un dissenso",
        "| T1 | 2 | 1 | 1 | 0 | 50% |", "| T4 | 1 | 1 | 0 | 1 | 100% |", "- i0001 (r0001): T2: si -> no", "- i0002 (r0002): T1: nello_span -> fuori",
        "Per modello (livello `r1t`): Luna 1 chiamate, 50 token; Sol 1 chiamate, 900 token; Terra 3 chiamate, 1000 token.",
        "Per livello (tutte le varianti): r1 7 chiamate, 1440 token; r1t 5 chiamate, 1950 token.",
        "**Per livello (tutte le varianti, stessi item)**", "costo marginale",
    ):  # fmt: skip
        assert atteso in md, atteso
    riepilogo = A.riepilogo_terminale(rep)
    assert (
        "advisor: accordo T1 50% (1/2), T2 50% (1/2), T4 100% (1/1); 2/2 item con dissenso"
        in riepilogo
    )
    assert (
        "per modello: Luna 1 chiamate/50 token, Sol 1 chiamate/900 token, Terra 3 chiamate/1000 token"
        in riepilogo
    )


def test_valuta_r1_senza_controllo_non_cambia_e_ignora_le_chiamate_di_altri_livelli(tmp_path):
    p = _scrivi(tmp_path)
    _con_variante_r1t(p)  # il registro ha anche righe r1t; nessun controllo_l1.jsonl
    rep = _valuta(p)
    assert rep["livelli"] == "r1" and rep["advisor"] is None
    assert rep["costi"]["totale"]["chiamate"] == 7 and rep["costi"]["totale"]["token"] == 1440
    md = A.report_md(rep)
    assert "Advisor del livello banale" not in md and "Livello di modelli" not in md
    assert "Per modello (livello `r1`): Luna" in md
    assert "advisor:" not in A.riepilogo_terminale(rep)


def test_report_md_con_controllo_vuoto_dice_che_non_c_e_nulla_da_confrontare(tmp_path):
    p = _scrivi(tmp_path)
    _con_variante_r1t(p, [])
    es = A.carica_esiti(p["out"], "r1t")
    rep = A.valuta(es, A.gid_insieme("fase1", es), {}, lambda d: TESTO)
    assert rep["advisor"]["n_item"] == 0 and rep["advisor"]["per_compito"]["T1"]["tasso"] is None
    md = A.report_md(rep)
    assert "## Advisor del livello banale" in md and "| T1 | 0 | 0 | 0 | 0 | n/d |" in md


def test_cli_livelli_scrive_in_sottocartella_e_non_in_out(tmp_path, capsys):
    p = _scrivi(tmp_path)
    r1t = _con_variante_r1t(p, CONTROLLO_PROVA)
    assert _cli().main(["valuta", "--insieme", "fase1", "--livelli", "r1t", *_args(p)]) == 0
    out = capsys.readouterr().out
    assert "advisor: accordo" in out and str(r1t) in out
    assert (r1t / "fase1_report.json").exists() and (r1t / "fase1_report.md").exists()
    assert not (p["out"] / "fase1_report.json").exists()
    rep = json.loads((r1t / "fase1_report.json").read_text(encoding="utf-8"))
    assert rep["livelli"] == "r1t" and rep["advisor"]["con_dissenso"] == 2
    assert "## Advisor del livello banale" in (r1t / "fase1_report.md").read_text(encoding="utf-8")
    assert _cli().main(["assembla", "--insieme", "fase1", "--livelli", "r1t", *_args(p)]) == 0
    base = "dev-p2r1-2026-11-24.fase1"
    for suffisso in (".jsonl", ".scartate.jsonl", ".modifiche.jsonl"):
        assert (r1t / f"{base}{suffisso}").exists() and not (
            p["out"] / f"{base}{suffisso}"
        ).exists()
    assert len(A.leggi_jsonl(r1t / f"{base}.jsonl")) == 7  # come r1 sugli stessi file
    # e r1 (default) scrive ancora in OUT, senza toccare la variante
    assert _cli().main(["valuta", "--insieme", "fase1", *_args(p)]) == 0
    assert (p["out"] / "fase1_report.json").exists()
    assert (
        json.loads((p["out"] / "fase1_report.json").read_text(encoding="utf-8"))["advisor"] is None
    )


def test_cli_livelli_sconosciuto_e_rifiutato(tmp_path, capsys):
    p = _scrivi(tmp_path)
    with pytest.raises(SystemExit):
        _cli().main(["valuta", "--livelli", "zzz", *_args(p)])
    assert "invalid choice" in capsys.readouterr().err
