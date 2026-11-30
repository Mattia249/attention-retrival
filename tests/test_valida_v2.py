# ruff: noqa: E501
"""Validazione delle domande p4 per base (``scripts/valida_v2.py``): deterministico e giudizi finti, nessuna chiamata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

RADICE = Path(__file__).resolve().parents[1]
QUALITA_OK = {"risponde": "si", "naturale": 4, "ambigua": "no", "nota": ""}
MULTI_OK = {
    "serve_a": "si",
    "serve_b": "si",
    "coerente": "si",
    "risposta_completa": "si",
    "nota": "",
}


@pytest.fixture(scope="module")
def vv():
    spec = importlib.util.spec_from_file_location(
        "valida_v2_test", RADICE / "scripts" / "valida_v2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _q(
    qid, doc, tipo="puntuale", cit=("Il modulo richiede 12 V in corrente continua.",), lingua="it"
):
    return {
        "qid": qid,
        "doc_id": doc,
        "type": tipo,
        "lingua": lingua,
        "question": "Quale tensione richiede il modulo?",
        "question_alt": "Which voltage does the module require?",
        "answer_texts": list(cit),
        "header_text": None,
    }


def _base(id_, regime, docs):
    return {"id": id_, "regime": regime, "doc_ids": sorted(docs)}


def _conc(doc, giudizio, passata="lingua"):
    return {
        "doc_id": doc,
        "giudizio": giudizio,
        "motivo": None,
        "passata": passata,
        "lingua_query": "it",
        "punteggio": 1.0,
        "finestra": [0, 10],
    }


# ------------------------------------------------------------------------------------ lettori


def test_lettori_accettano_le_forme_italiane_e_scartano_il_resto(vv):
    assert vv.leggi_concorrente('```json\n{"risposta": "sì", "motivo": "stessa cifra"}\n```') == {
        "giudizio": "si",
        "motivo": "stessa cifra",
    }
    assert vv.leggi_concorrente('{"risposta": "parziale"}')["giudizio"] == "parziale"
    assert vv.leggi_concorrente('{"risposta": "forse"}') is None
    assert vv.leggi_concorrente("testo libero") is None
    q = vv.leggi_qualita('{"risponde": "si", "naturale": "4", "ambigua": "no", "nota": ""}')
    assert q["naturale"] == 4 and q["risponde"] == "si"
    assert vv.leggi_qualita('{"risponde": "si", "naturale": 7, "ambigua": "no"}') is None
    assert (
        vv.leggi_multihop('{"serve_a": "si", "serve_b": "si", "coerente": "si"}') is None
    )  # manca un campo
    assert vv.valida_compito("concorrente-abc_V", '{"risposta": "no"}')
    assert not vv.valida_compito(
        "qualita-abc_V", '{"risposta": "no"}'
    )  # lo schema e' quello del tipo
    assert vv._valida_qualunque(
        '{"serve_a": "no", "serve_b": "si", "coerente": "si", "risposta_completa": "si"}'
    )


def test_tipo_del_compito_dal_prefisso_dell_id(vv):
    assert vv.tipo_compito("concorrente-0123_V") == "concorrente"
    assert vv.tipo_compito("multihop-0123_V") == "multihop"
    assert vv.tipo_compito("qualita-0123_V") == "qualita"


# ------------------------------------------------------------------------------- deterministico


def test_duplicato_contato_solo_nelle_basi_che_contengono_entrambi(vv):
    cit = "Il modulo richiede 12 V in corrente continua."
    docs = {
        "A": vv.Documento("A", "it", "Introduzione generale. " + cit + " Fine del paragrafo."),
        "B": vv.Documento(
            "B", "it", "Altro testo.\n IL MODULO richiede 12 V  in corrente continua. "
        ),
        "C": vv.Documento("C", "it", "Un documento diverso senza la citazione."),
        "D": vv.Documento("D", "it", "Ancora un documento diverso, nessuna citazione."),
    }
    dom = [_q("q1", "A", cit=(cit,))]
    # B condivide una base con A e contiene la citazione (maiuscole e spazi diversi): duplicato
    assert vv.duplicati(dom, [_base("b1", "tipica", ["A", "B"])], docs) == {"q1": ["B"]}
    # C contiene la citazione ma non condivide nessuna base con A: non entra nel controllo
    docs["C"] = vv.Documento("C", "it", "Un documento con " + cit)
    assert vv.duplicati(dom, [_base("b2", "tipica", ["A", "D"])], docs) == {"q1": []}


def test_duplicato_di_una_delle_due_citazioni_del_multihop(vv):
    docs = {
        "A": vv.Documento(
            "A", "it", "Primo fatto: 56 raccomandazioni in tutto. Secondo fatto: il consiglio."
        ),
        "B": vv.Documento(
            "B", "it", "Altro. I consiglieri sono 10 su 56 raccomandazioni complessive."
        ),
    }
    dom = [
        _q(
            "m1",
            "A",
            tipo="multihop2",
            cit=("56 raccomandazioni in tutto", "il consiglio sono indipendenti"),
        )
    ]
    assert vv.duplicati(dom, [_base("b", "tipica", ["A", "B"])], docs) == {"m1": []}
    docs["B"] = vv.Documento("B", "it", "Primo fatto: 56 raccomandazioni in tutto.")
    dom = [
        _q("m2", "A", tipo="multihop2", cit=("Primo fatto: 56 raccomandazioni in tutto.", "altro"))
    ]
    assert vv.duplicati(dom, [_base("b", "tipica", ["A", "B"])], docs) == {"m2": ["B"]}


# ------------------------------------------------------------------------- validita' per base


def test_concorrente_si_invalida_solo_la_base_che_lo_contiene(vv):
    basi = [_base("b1", "tipica", ["A", "C"]), _base("b2", "tipica", ["A", "D"])]
    esito = vv.valuta("puntuale", basi, [], "A", [_conc("C", "si")], QUALITA_OK, None)
    assert esito["valida_in_basi"] == {"b1": False, "b2": True}
    assert esito["motivi_base"] == {"b1": ["concorrente:si"]}
    assert esito["motivi_domanda"] == []


def test_parziale_conta_solo_nel_regime_difficile(vv):
    basi = [_base("t", "tipica", ["A", "C"]), _base("d", "difficile", ["A", "C"])]
    esito = vv.valuta("puntuale", basi, [], "A", [_conc("C", "parziale")], QUALITA_OK, None)
    assert esito["valida_in_basi"] == {"t": True, "d": False}
    assert esito["motivi_base"] == {"d": ["concorrente:parziale"]}


def test_duplicato_invalida_la_base_con_il_documento_copia(vv):
    basi = [_base("b1", "tipica", ["A", "B"]), _base("b2", "tipica", ["A", "D"])]
    esito = vv.valuta("puntuale", basi, ["B"], "A", [], QUALITA_OK, None)
    assert esito["valida_in_basi"] == {"b1": False, "b2": True}
    assert esito["motivi_base"] == {"b1": ["duplicato_in_base"]}


def test_giudizio_mancante_da_null_e_un_fallimento_noto_batte_il_mancante(vv):
    basi = [_base("b", "tipica", ["A", "C"])]
    assert vv.valuta("puntuale", basi, [], "A", [_conc("C", None)], QUALITA_OK, None)[
        "valida_in_basi"
    ] == {"b": None}
    assert vv.valuta("puntuale", basi, [], "A", [_conc("C", None)], None, None)[
        "valida_in_basi"
    ] == {"b": None}
    # un concorrente 'si' in base non si annulla perche' un altro concorrente manca
    basi2 = [_base("b", "tipica", ["A", "C", "E"])]
    misto = [_conc("C", "si"), _conc("E", None)]
    assert vv.valuta("puntuale", basi2, [], "A", misto, QUALITA_OK, None)["valida_in_basi"] == {
        "b": False
    }


def test_concorrente_fuori_dalla_base_non_conta_anche_se_mancante(vv):
    basi = [_base("b", "tipica", ["A", "D"])]
    esito = vv.valuta(
        "puntuale", basi, [], "A", [_conc("C", "si"), _conc("E", None)], QUALITA_OK, None
    )
    assert esito["valida_in_basi"] == {"b": True}


def test_qualita_falliti_valgono_per_tutte_le_basi(vv):
    basi = [_base("b1", "tipica", ["A", "C"]), _base("b2", "difficile", ["A", "D"])]
    no_risp = {**QUALITA_OK, "risponde": "no"}
    esito = vv.valuta("puntuale", basi, [], "A", [], no_risp, None)
    assert esito["valida_in_basi"] == {"b1": False, "b2": False}
    assert esito["motivi_domanda"] == ["qualita:non_risponde"]
    ambigua = {**QUALITA_OK, "ambigua": "si"}
    assert vv.valuta("puntuale", basi, [], "A", [], ambigua, None)["motivi_domanda"] == [
        "qualita:ambigua"
    ]
    poco_naturale = {**QUALITA_OK, "naturale": 2}
    assert vv.valuta("puntuale", basi, [], "A", [], poco_naturale, None)["motivi_domanda"] == [
        "qualita:naturale_bassa"
    ]


def test_multihop_non_valido_se_una_parte_non_serve(vv):
    basi = [_base("b1", "tipica", ["A", "C"]), _base("b2", "difficile", ["A", "D"])]
    for campo in ("serve_a", "serve_b", "coerente", "risposta_completa"):
        multi = {**MULTI_OK, campo: "no"}
        esito = vv.valuta("multihop2", basi, [], "A", [], QUALITA_OK, multi)
        assert esito["valida_in_basi"] == {"b1": False, "b2": False}, campo
        assert len(esito["motivi_domanda"]) == 1
    ok = vv.valuta("multihop2", basi, [], "A", [], QUALITA_OK, MULTI_OK)
    assert ok["valida_in_basi"] == {"b1": True, "b2": True}
    # il multihop senza giudizio e' in attesa, non valido
    attesa = vv.valuta("multihop2", basi, [], "A", [], QUALITA_OK, None)
    assert attesa["valida_in_basi"] == {"b1": None, "b2": None}


# ----------------------------------------------------------------------------- retrieval


def test_candidati_escludono_il_documento_proprio_e_stanno_sopra_la_mediana(vv):
    filler = (
        "Il costruttore descrive la manutenzione ordinaria del quadro e le verifiche periodiche. "
        * 12
    )
    docs = {
        "A": vv.Documento(
            "A",
            "it",
            filler
            + "Il modulo di alimentazione richiede una tensione nominale di 12 V in corrente continua "
            + "per il collaudo. "
            + filler,
        ),
        "B": vv.Documento(
            "B",
            "it",
            filler
            + "Il modulo di alimentazione ha una tensione nominale di 24 V per la linea di potenza del quadro. "
            + filler,
        ),
        "E": vv.Documento(
            "E",
            "en",
            "The control cabinet is inspected each year by qualified staff. " * 20
            + "The power supply module requires a nominal voltage of 12 V for testing. "
            + "Inspections are logged in the register. " * 20,
        ),
    }
    q = {
        **_q("q1", "A"),
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "question_alt": "Which nominal voltage does the power supply module require?",
    }
    tenuti, stat = vv.candidati([q], docs, token=512, top=3)
    assert tenuti, "nessun concorrente"
    assert all(c["doc_id"] != "A" for c in tenuti)
    assert all(c["punteggio"] > stat["mediana_globale"] for c in tenuti)
    assert stat["candidati_top"] >= 2 and stat["top_per_passata"] == 3
    assert {c["doc_id"] for c in tenuti} <= {"B", "E"}


# ---------------------------------------------------------------- end to end, senza modelli

FRASI_TEMA = (
    "La manutenzione ordinaria del quadro elettrico e' affidata a personale qualificato.",
    "Le verifiche periodiche documentano lo stato dei contattori e dei fusibili di protezione.",
    "Il registro degli interventi riporta data, operatore e componenti sostituiti.",
    "Le condizioni di fornitura sono indicate nelle pagine successive della scheda tecnica.",
    "Il costruttore garantisce la conformita' alle norme tecniche vigenti per tutta la durata.",
    "In caso di anomalia l'impianto va messo in sicurezza prima di ogni intervento.",
)
FRASE_A1 = "Il modulo di alimentazione richiede una tensione nominale di 12 V in corrente continua per il collaudo."
FRASE_A2 = "Il ventilatore gira a 1.800 giri al minuto nel regime di prova del costruttore."
FRASE_B = "La pompa di scarico consuma 350 W alla massima portata prevista dal costruttore."
FRASE_C = "Il sensore di pressione ha una tensione nominale di 24 V nel campo industriale."


def _testo(frase_inserita: str, ripetizioni: int = 4) -> str:
    """Un documento di qualche migliaio di caratteri: temi ripetuti e una frase specifica in mezzo."""
    corpo = [FRASI_TEMA[i % len(FRASI_TEMA)] for i in range(ripetizioni * len(FRASI_TEMA))]
    corpo.insert(len(corpo) // 2, frase_inserita)
    return "\n".join(corpo) + "\n"


@pytest.fixture
def corpo(tmp_path, vv, monkeypatch):
    """Tre documenti di dev (A, B, C) in due basi (tipica A+B, difficile B+C) e un quarto (D) fuori da ogni base.
    A contiene la frase di B: un duplicato nella base tipica, non nella difficile."""
    testi = {
        "A": _testo(FRASE_A1 + " " + FRASE_A2 + "\n" + FRASE_B),
        "B": _testo(FRASE_B),
        "C": _testo(FRASE_C),
        "D": _testo("Documento fuori da ogni base, con una pompa di scarico da 90 W."),
    }
    estratti = tmp_path / "extracted"
    for doc, testo in testi.items():
        (estratti / doc).mkdir(parents=True)
        (estratti / doc / "text.txt").write_text(testo, encoding="utf-8")
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"]
        )
        for i, doc in enumerate(testi):
            w.writerow(
                [
                    doc,
                    "dev",
                    "principale",
                    "scheda_tecnica_manuale",
                    "it",
                    "Acme",
                    f"g{i}",
                    8,
                    "x.pdf",
                ]
            )
    basi = {
        "per_split": {
            "dev": [
                {"id": "dev-tipica-0000", "regime": "tipica", "doc_ids": ["A", "B"]},
                {"id": "dev-difficile-0000", "regime": "difficile", "doc_ids": ["B", "C"]},
            ]
        }
    }
    (tmp_path / "basi.json").write_text(json.dumps(basi), encoding="utf-8")
    domande = [
        {
            **_q("q1", "A", cit=(FRASE_A1,)),
            "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        },
        {
            **_q("q2", "B", cit=(FRASE_B,)),
            "question": "Quanti watt consuma la pompa di scarico alla massima portata?",
        },
        {
            **_q("m1", "A", tipo="multihop2", cit=(FRASE_A1, FRASE_A2)),
            "question": "Quale tensione serve al modulo e quanti giri fa il ventilatore in prova?",
        },
        {
            **_q(
                "q4", "D", cit=("Documento fuori da ogni base, con una pompa di scarico da 90 W.",)
            ),
            "question": "Quanti watt consuma una pompa di scarico?",
        },
    ]
    (tmp_path / "domande.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in domande) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(vv, "DOCUMENTI", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(vv, "ESTRATTI", estratti)
    return tmp_path


class Finto:
    """Esecutore finto: giudizi fissi per tipo di compito, nessuna chiamata a un modello."""

    def __init__(self, fallisce: bool = False):
        self.chiamate: list[str] = []
        self.fallisce = fallisce

    def __call__(self, compiti, outdir, max_parallel):
        res = {}
        for c in compiti:
            if self.fallisce:
                raise AssertionError(f"chiamata inattesa: {c['id']}")
            self.chiamate.append(c["id"])
            tipo = c["id"].split("_")[0].split("-")[0]
            obj = {
                "concorrente": {"risposta": "no", "motivo": "altra cosa"},
                "qualita": QUALITA_OK,
                "multihop": MULTI_OK,
            }[tipo]
            res[c["id"]] = {
                "status": "ok",
                "output": "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```",
                "error": None,
                "usage": {
                    "totalTokens": 100,
                    "input": 80,
                    "output": 20,
                    "cacheRead": 0,
                    "reasoning": 0,
                },
                "duration_s": 0.1,
            }
        return res


def _args(corpo, run, comando, *extra):
    return [
        comando,
        "--run",
        run,
        "--split",
        "dev",
        "--domande",
        str(corpo / "domande.jsonl"),
        "--basi",
        str(corpo / "basi.json"),
        "--out-root",
        str(corpo / "synth-v2"),
        *extra,
    ]


def _cartella(corpo, run):
    return corpo / "synth-v2" / f"dev-p4-valida-{run}"


def _righe(corpo, run):
    return [
        json.loads(r)
        for r in (_cartella(corpo, run) / "valide.jsonl").read_text("utf-8").splitlines()
    ]


def test_dry_run_e_prepara_scrivono_il_piano_senza_chiamate(corpo, vv):
    assert vv.main(_args(corpo, "prova", "prepara", "--dry-run")) == 0
    assert not (corpo / "synth-v2").exists()  # il dry-run non scrive nulla
    assert vv.main(_args(corpo, "prova", "prepara")) == 0
    cart = _cartella(corpo, "prova")
    compiti = [
        json.loads(r) for r in (cart / "lavoro" / "compiti.jsonl").read_text("utf-8").splitlines()
    ]
    tipi = {t["id"].split("_")[0].split("-")[0] for t in compiti}
    assert {"qualita", "multihop"} <= tipi
    assert all(t["id"].count("_") == 1 for t in compiti)
    assert len({t["id"] for t in compiti}) == len(compiti)
    # il documento D non sta in nessuna base: nessun compito ne riporta la citazione
    assert not any("Documento fuori da ogni base" in t["prompt"] for t in compiti)
    assert (cart / "run.json").is_file()


def test_esegui_scrive_valide_e_riprende_dalla_cache(corpo, vv):
    assert vv.main(_args(corpo, "giro", "prepara")) == 0
    f = Finto()
    assert vv.main(_args(corpo, "giro", "esegui"), esecutore=f) == 0
    cart = _cartella(corpo, "giro")
    piano = json.loads((cart / "lavoro" / "piano.json").read_text("utf-8"))
    assert len(f.chiamate) == piano["statistiche"]["compiti"]["totale"] and f.chiamate
    assert (
        piano["statistiche"]["concorrente"]["coppie_tenute"] > 0
    )  # il percorso dei concorrenti e' esercitato
    righe = _righe(corpo, "giro")
    assert [r["qid"] for r in righe] == ["q1", "q2", "m1", "q4"]
    per_qid = {r["qid"]: r for r in righe}
    # q2 e' la frase che A contiene: duplicato nella base con A (tipica), non in quella con C (difficile)
    assert per_qid["q2"]["duplicato_in"] == ["A"]
    assert per_qid["q2"]["valida_in_basi"] == {"dev-tipica-0000": False, "dev-difficile-0000": True}
    assert per_qid["q1"]["valida_in_basi"] == {"dev-tipica-0000": True}
    assert per_qid["m1"]["valida_in_basi"] == {"dev-tipica-0000": True}
    assert (
        per_qid["q4"]["valida_in_basi"] == {}
    )  # D non e' in nessuna base: nessun compito, nessun giudizio
    riepilogo = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert riepilogo["per_regime"]["tipica"]["coppie"] == 3
    assert riepilogo["per_regime"]["tipica"]["valide"] == 2
    assert riepilogo["per_regime"]["difficile"]["valide"] == 1
    assert riepilogo["motivi_base"] == {"duplicato_in_base": 1}
    # ripresa: tutto dalla cache, nessuna chiamata, stesso esito
    prima = [json.dumps(r, sort_keys=True) for r in righe]
    f2 = Finto(fallisce=True)
    assert vv.main(_args(corpo, "giro", "esegui"), esecutore=f2) == 0
    assert not f2.chiamate
    assert [json.dumps(r, sort_keys=True) for r in _righe(corpo, "giro")] == prima
    assert vv.main(_args(corpo, "giro", "ricostruisci")) == 0
    assert vv.main(_args(corpo, "giro", "riepilogo")) == 0


def test_lock_piano_mancante_e_gate_del_test_sigillato(corpo, vv):
    assert vv.main(_args(corpo, "lock", "prepara")) == 0
    # parametri diversi nello stesso run: rifiutato
    assert vv.main(_args(corpo, "lock", "prepara", "--token-concorrenza", "256")) == 1
    # esegui senza piano: errore, nessuna chiamata
    assert vv.main(_args(corpo, "senza_piano", "esegui"), esecutore=Finto(fallisce=True)) == 1
    # il test non si apre senza il flag, prima di leggere i documenti
    uscita = vv.main(
        [
            "prepara",
            "--run",
            "t",
            "--split",
            "test",
            "--domande",
            str(corpo / "domande.jsonl"),
            "--out-root",
            str(corpo / "synth-v2"),
        ]
    )
    assert uscita == 2
    assert not (corpo / "synth-v2" / "test-p4-valida-t").exists()


def test_giudizi_illeggibili_si_avvisano_e_non_si_contano_come_mancanti(vv, capsys):
    vv.avvisa_illeggibili({"letture": {"qualita:letto": 3, "qualita:illeggibile": 0}})
    assert capsys.readouterr().out == ""
    vv.avvisa_illeggibili({"letture": {"concorrente:illeggibile": 2, "concorrente:mancante": 5}})
    out = capsys.readouterr().out
    assert "concorrente:illeggibile" in out and "cache.jsonl" in out
    assert "concorrente:mancante" not in out


# ------------------------------------------------------------------------------- solo-qualita


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text("utf-8").splitlines() if r.strip()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _argv(corpo, run, comando, domande, *extra, split="train", basi=None):
    return [
        comando,
        "--run",
        run,
        "--split",
        split,
        "--domande",
        *[str(d) for d in domande],
        "--basi",
        str(basi or corpo / "basi.json"),
        "--out-root",
        str(corpo / "synth-v2"),
        *extra,
    ]


def _cart_di(corpo, split, run):
    return corpo / "synth-v2" / f"{split}-p4-valida-{run}"


def _dividi_domande(corpo):
    """Le quattro domande del fixture in due file: (q1, m1) e (q2, q4)."""
    per_qid = {q["qid"]: q for q in _jsonl(corpo / "domande.jsonl")}
    f1, f2 = corpo / "domande_1.jsonl", corpo / "domande_2.jsonl"
    for f, qids in ((f1, ("q1", "m1")), (f2, ("q2", "q4"))):
        f.write_text(
            "".join(json.dumps(per_qid[q], ensure_ascii=False) + "\n" for q in qids),
            encoding="utf-8",
        )
    return f1, f2


def _ids_qualita(cart):
    piano = json.loads((cart / "lavoro" / "piano.json").read_text("utf-8"))
    return {qid: p["qualita"] for qid, p in piano["domande"].items()}


class EsecutoreQualita:
    """Esecutore finto per solo-qualita: per compito, il giudizio (dict) oppure None per una chiamata fallita."""

    def __init__(self, uscite: dict):
        self.uscite = uscite
        self.chiamate: list[str] = []

    def __call__(self, compiti, outdir, max_parallel):
        usage = {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}
        res = {}
        for c in compiti:
            self.chiamate.append(c["id"])
            obj = self.uscite[c["id"]]
            if obj is None:
                res[c["id"]] = {
                    "status": "error",
                    "output": "",
                    "error": "errore simulato",
                    "usage": usage,
                    "duration_s": 0.1,
                }
            else:
                res[c["id"]] = {
                    "status": "ok",
                    "output": "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```",
                    "error": None,
                    "usage": usage,
                    "duration_s": 0.1,
                }
        return res


def test_solo_qualita_non_legge_basi_ne_documenti(corpo, vv, monkeypatch):
    """Split 'train' (i documenti del fixture sono 'dev' e la base indicata non esiste): nessuna base, nessun
    concorrente, nessun multihop; un solo compito qualita per domanda, anche per quella fuori da ogni base."""

    def vietato(*_a, **_k):
        raise AssertionError("in solo-qualita non si leggono basi ne' documenti")

    monkeypatch.setattr(vv, "carica_basi", vietato)
    monkeypatch.setattr(vv, "carica_documenti", vietato)
    monkeypatch.setattr(vv, "candidati", vietato)
    argv = _argv(
        corpo,
        "nobasi",
        "prepara",
        [corpo / "domande.jsonl"],
        "--solo-qualita",
        basi=corpo / "non_esiste.json",
    )
    assert vv.main(argv) == 0
    cart = _cart_di(corpo, "train", "nobasi")
    compiti = _jsonl(cart / "lavoro" / "compiti.jsonl")
    assert len(compiti) == 4 and all(c["id"].startswith("qualita-") for c in compiti)
    piano = json.loads((cart / "lavoro" / "piano.json").read_text("utf-8"))
    assert piano["modalita"] == "solo-qualita" and piano["basi"] == []
    assert piano["statistiche"]["compiti"] == {
        "qualita": 4,
        "multihop": 0,
        "concorrente": 0,
        "totale": 4,
    }
    assert all(p["qualita"] and p["multihop"] is None for p in piano["domande"].values())
    assert all(v == [] for v in piano["concorrenti"].values())
    lock = json.loads((cart / "run.json").read_text("utf-8"))
    assert lock["solo_qualita"] is True and lock["basi_sha256"] is None


def test_solo_qualita_piu_file_valida_e_null(corpo, vv):
    f1, f2 = _dividi_domande(corpo)
    assert vv.main(_argv(corpo, "multi", "prepara", [f1, f2], "--solo-qualita")) == 0
    cart = _cart_di(corpo, "train", "multi")
    lock = json.loads((cart / "run.json").read_text("utf-8"))
    assert lock["domande_sha256"] == [_sha(f1), _sha(f2)]
    assert lock["domande_file"] == [str(f1), str(f2)]
    ids = _ids_qualita(cart)
    f = EsecutoreQualita(
        {
            ids["q1"]: QUALITA_OK,  # risponde, non ambigua: valida
            ids["m1"]: {"risponde": "si", "naturale": 5, "ambigua": "si", "nota": "due letture"},
            ids["q2"]: {
                "risponde": "si",
                "naturale": 1,
                "ambigua": "no",
                "nota": "",
            },  # naturale non conta
            ids["q4"]: None,  # chiamata fallita: resta null
        }
    )
    assert vv.main(_argv(corpo, "multi", "esegui", [f1, f2], "--solo-qualita"), esecutore=f) == 4
    assert sorted(f.chiamate) == sorted(
        ids.values()
    )  # un compito qualita per domanda, nessun altro
    righe = _jsonl(cart / "valide.jsonl")
    assert [r["qid"] for r in righe] == ["q1", "m1", "q2", "q4"]  # ordine dei file
    per_qid = {r["qid"]: r for r in righe}
    assert {q: r["valida"] for q, r in per_qid.items()} == {
        "q1": True,
        "m1": False,
        "q2": True,
        "q4": None,
    }
    assert per_qid["q4"]["qualita"] is None
    assert per_qid["q2"]["qualita"] == {
        "risponde": "si",
        "naturale": 1,
        "ambigua": "no",
        "nota": "",
    }
    assert all("valida_in_basi" not in r and "concorrenti" not in r for r in righe)
    riep = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert (riep["valide"], riep["non_valide"], riep["in_attesa"]) == (2, 1, 1)
    assert riep["letture"] == {"qualita:letto": 3, "qualita:mancante": 1}
    # ripresa: le tre letture vengono dalla cache, la quarta riesce ora
    f_ripresa = EsecutoreQualita({ids["q4"]: QUALITA_OK})
    assert (
        vv.main(_argv(corpo, "multi", "esegui", [f1, f2], "--solo-qualita"), esecutore=f_ripresa)
        == 0
    )
    assert f_ripresa.chiamate == [ids["q4"]]
    assert {r["qid"]: r["valida"] for r in _jsonl(cart / "valide.jsonl")}["q4"] is True
    assert vv.main(_argv(corpo, "multi", "ricostruisci", [f1, f2], "--solo-qualita")) == 0
    assert vv.main(_argv(corpo, "multi", "riepilogo", [f1, f2], "--solo-qualita")) == 0


def test_solo_qualita_lock_di_modalita_e_qid_duplicati(corpo, vv):
    assert vv.main(_argv(corpo, "modo", "prepara", [corpo / "domande.jsonl"], split="dev")) == 0
    # un run completo non si riprende in solo-qualita (e il lock non chiama nulla)
    uscita = vv.main(
        _argv(corpo, "modo", "esegui", [corpo / "domande.jsonl"], "--solo-qualita", split="dev"),
        esecutore=Finto(fallisce=True),
    )
    assert uscita == 1
    assert (
        vv.main(_argv(corpo, "solo", "prepara", [corpo / "domande.jsonl"], "--solo-qualita")) == 0
    )
    assert (
        vv.main(
            _argv(corpo, "solo", "esegui", [corpo / "domande.jsonl"]),
            esecutore=Finto(fallisce=True),
        )
        == 1
    )
    # lo stesso file due volte: qid duplicati tra i file, rifiutato
    f1, _ = _dividi_domande(corpo)
    assert vv.main(_argv(corpo, "dup", "prepara", [f1, f1], "--solo-qualita")) == 1


def test_run_anteriore_con_sha_stringa_si_riprende(corpo, vv):
    """run.json come quello di dev1: sha delle domande come stringa, nessuna chiave solo_qualita."""
    assert vv.main(_argv(corpo, "vecchio", "prepara", [corpo / "domande.jsonl"], split="dev")) == 0
    cart = corpo / "synth-v2" / "dev-p4-valida-vecchio"
    lock = json.loads((cart / "run.json").read_text("utf-8"))
    vecchio = {k: v for k, v in lock.items() if k not in ("solo_qualita", "domande_file")}
    vecchio["domande_sha256"] = lock["domande_sha256"][0]
    (cart / "run.json").write_text(json.dumps(vecchio), encoding="utf-8")
    assert (
        vv.main(_argv(corpo, "vecchio", "ricostruisci", [corpo / "domande.jsonl"], split="dev"))
        == 0
    )
    vecchio["domande_sha256"] = "0" * 64  # altre domande: il run non si riprende
    (cart / "run.json").write_text(json.dumps(vecchio), encoding="utf-8")
    assert (
        vv.main(_argv(corpo, "vecchio", "ricostruisci", [corpo / "domande.jsonl"], split="dev"))
        == 1
    )


def test_solo_qualita_dry_run_stime_e_tetti(corpo, vv, capsys):
    tetti = ["--max-chiamate", "30000", "--max-token", "100000000", "--max-chiamate-ora", "30000"]
    argv = _argv(
        corpo, "stime", "prepara", [corpo / "domande.jsonl"], "--solo-qualita", "--dry-run", *tetti
    )
    assert vv.main(argv) == 0
    out = capsys.readouterr().out
    assert "compiti: qualita 4" in out and "token in ingresso+uscita stimati" in out
    assert "rientra_nei_tetti: True" in out
    assert not (corpo / "synth-v2").exists()  # il dry-run non scrive nulla
    # con il tetto orario sotto il piano il suggerimento lo dice
    basso = _argv(
        corpo,
        "stime",
        "prepara",
        [corpo / "domande.jsonl"],
        "--solo-qualita",
        "--dry-run",
        "--max-chiamate-ora",
        "2",
    )
    assert vv.main(basso) == 0
    out = capsys.readouterr().out
    assert "rientra_nei_tetti: False" in out and "--max-chiamate-ora >= 4" in out


def test_tetti_a_secco_applica_i_flag_anche_con_budget_esistente(tmp_path, vv):
    lavoro = tmp_path / "lavoro"
    lavoro.mkdir()
    (lavoro / "budget.json").write_text(
        json.dumps({"chiamate": 10, "token": 5, "chiamate_sol": 0, "chiamate_ora": 3}),
        encoding="utf-8",
    )
    a = argparse.Namespace(max_chiamate=30000, max_token=None, max_chiamate_ora=None)
    t = vv.tetti_a_secco(lavoro, a)
    assert (t.chiamate, t.token, t.chiamate_ora) == (30000, 5, 3)
    assert json.loads((lavoro / "budget.json").read_text("utf-8"))["chiamate"] == 10  # non scritto


# ------------------------------------------------------------------------- batch (--batch-giudizi)

# Snapshot del comportamento di default (batch 1), preso dal codice prima dell'aggiunta dei gruppi: prompt, chiave di
# cache, piano e compiti devono restare identici.
QS_SNAPSHOT = [
    {
        "qid": "q1",
        "doc_id": "A",
        "type": "puntuale",
        "lingua": "it",
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "question_alt": "x",
        "answer_texts": ["Il modulo richiede 12 V in corrente continua."],
        "header_text": None,
    },
    {
        "qid": "q2",
        "doc_id": "B",
        "type": "puntuale",
        "lingua": "en",
        "question": "Which voltage does the module require?",
        "question_alt": "x",
        "answer_texts": ["The module requires 12 V DC."],
        "header_text": None,
    },
    {
        "qid": "m1",
        "doc_id": "A",
        "type": "multihop2",
        "lingua": "it",
        "question": "Quale tensione serve e quanti giri fa il ventilatore?",
        "question_alt": "x",
        "answer_texts": ["Richiede 12 V.", "Gira a 1.800 giri."],
        "header_text": None,
    },
    {
        "qid": "t1",
        "doc_id": "C",
        "type": "tabella",
        "lingua": "it",
        "question": "Quanti kW ha il modello X?",
        "question_alt": "x",
        "answer_texts": ["Modello X | 4,5"],
        "header_text": "Modello | Potenza (kW)",
    },
]
SNAPSHOT_PROMPT_CHIAVE = {
    "q1": (
        "92762d8a4dcd60d885730a816de11b9febfc3f3f4a5689f40fea61ff1ef19f1b",
        "e06b35be1c65e44f2abf9e5b937258706bb04af9752aac8aa763621e4e61a03c",
    ),
    "q2": (
        "9f163cd06b0f1ff53fc1900ce1cdb8927a04096621d70697648728e56cb4aead",
        "fdd9f439a76161990297cbf5dcddac1cbb21d6381870219484871a36c2212fda",
    ),
    "m1": (
        "c66b8266616665c4036453cc7c4f727c4041aea80f19d88e5642c1b109363d37",
        "f5fd3d4ec4f4edaf34e625b195490115ea3ee6c41491e0667e6ddcc2f870ecc7",
    ),
    "t1": (
        "0836b47c5333f5a28ee1d5bcdf8a35dae9865409cfbad393b38d21d74b600647",
        "3dd95a6faf6fbb41593860a10c9f7bfc161745944803deaeb62dfd9dd48b3596",
    ),
}
SNAPSHOT_PIANO = "c6378d0e4f077345c9077f2b4124479b1131b4aff4328f8f3c84681755d2841b"
SNAPSHOT_COMPITI = "b5790f9b976fdbb4b7a3d17edac518b25ebe8d4fb2aca4b5279cf2affdaa0072"


def test_default_batch_1_identico_allo_snapshot(vv):
    for q in QS_SNAPSHOT:
        p = vv.prompt_qualita(q)
        chiave = vv.RR.chiave_cache(vv.MODELLO, vv.THINKING, p)
        attesi = SNAPSHOT_PROMPT_CHIAVE[q["qid"]]
        assert (hashlib.sha256(p.encode()).hexdigest(), chiave) == attesi, q["qid"]
    compiti, piano = vv.costruisci_piano_solo_qualita(QS_SNAPSHOT, split="train")
    assert "batch_giudizi" not in piano and "gruppi" not in piano
    assert all("gruppo" not in p for p in piano["domande"].values())

    def dump(x) -> str:
        return json.dumps(x, sort_keys=True, ensure_ascii=False)

    assert hashlib.sha256(dump(piano).encode()).hexdigest() == SNAPSHOT_PIANO
    assert hashlib.sha256(dump(compiti).encode()).hexdigest() == SNAPSHOT_COMPITI
    # il run.json del batch 1 non ha il campo (un run anteriore resta compatibile)
    a = argparse.Namespace(solo_qualita=True, split="train", token_concorrenza=512, top=3)
    assert "batch_giudizi" not in vv.parametri_bloccati(a, [], None)
    a.batch_giudizi = 1
    assert "batch_giudizi" not in vv.parametri_bloccati(a, [], None)


def test_gruppo_riusa_le_definizioni_del_prompt_singolo(vv):
    for lg in ("it", "en"):
        assert vv._DEF_QUALITA[lg] in vv._SISTEMA["qualita"][lg], lg


def test_prompt_gruppo_struttura_e_istruzione_di_indipendenza(vv):
    coppie = [QS_SNAPSHOT[0], QS_SNAPSHOT[1]]  # it ed en: entrambe le istruzioni
    p = vv.prompt_gruppo(coppie)
    assert "COPPIA 1 / PAIR 1\nDOMANDA / QUESTION: Quale tensione" in p
    assert "COPPIA 2 / PAIR 2\nDOMANDA / QUESTION: Which voltage" in p
    assert "INDIPENDENTEMENTE" in p and "INDEPENDENTLY" in p
    assert "lista JSON di 2 oggetti" in p and '"n": 1' in p
    assert "CITAZIONE / QUOTE: The module requires 12 V DC." in p
    # una sola lingua: una sola istruzione in quella lingua
    solo_it = vv.prompt_gruppo([QS_SNAPSHOT[0]])
    assert "Ricevi 1 coppie" in solo_it and "You receive" not in solo_it
    # una tabella conserva l'intestazione di colonna, come nel singolo
    tab = vv.prompt_gruppo([QS_SNAPSHOT[3]])
    assert "INTESTAZIONE DI COLONNA / COLUMN HEADER (solo contesto): Modello | Potenza (kW)" in tab


def _domande_batch(tmp_path: Path) -> Path:
    """Sette puntuali (it e en), scritte in ordine diverso dai qid: il raggruppamento deve ordinare per qid."""
    righe = []
    for i in (5, 1, 7, 3, 2, 6, 4):
        it = i % 2 == 1
        righe.append(
            {
                "qid": f"q{i}",
                "doc_id": "A",
                "type": "puntuale",
                "lingua": "it" if it else "en",
                "question": f"Domanda numero {i} sul modulo {i}?"
                if it
                else f"Question number {i} about module {i}?",
                "question_alt": "alt",
                "answer_texts": [f"Citazione della domanda {i}."],
                "header_text": None,
            }
        )
    p = tmp_path / "domande_batch.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), encoding="utf-8")
    return p


def _giudizio_di(domanda: str) -> dict:
    n = len(domanda)
    return {
        "risponde": "si" if n % 3 else "no",
        "naturale": 1 + n % 5,
        "ambigua": "no",
        "nota": "",
    }


class EsecutoreBatch:
    """Esecutore finto per solo-qualita, a singoli e a gruppi: il giudizio dipende dal testo della domanda. Il gruppo
    che contiene una domanda in ``rotte`` esce senza l'elemento di quella domanda (lista incompleta); quello che
    contiene una domanda in ``errori`` fallisce la chiamata (status error, nessun output)."""

    def __init__(self, rotte=(), errori=()):
        self.rotte = set(rotte)
        self.errori = set(errori)
        self.chiamate: list[str] = []

    def __call__(self, compiti, outdir, max_parallel):
        usage = {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}
        res = {}
        for c in compiti:
            self.chiamate.append(c["id"])
            if c["id"].startswith("gruppo-"):
                coppie = re.findall(
                    r"COPPIA (\d+) / PAIR \1\nDOMANDA / QUESTION: (.*)", c["prompt"]
                )
                if any(d in self.errori for _, d in coppie):
                    res[c["id"]] = {
                        "status": "error",
                        "output": "",
                        "error": "errore simulato",
                        "usage": usage,
                        "duration_s": 0.1,
                    }
                    continue
                lista = [{"n": int(i), **_giudizio_di(d)} for i, d in coppie if d not in self.rotte]
                testo = "```json\n" + json.dumps(lista, ensure_ascii=False) + "\n```"
            else:
                domanda = re.search(r"DOMANDA / QUESTION: (.*)", c["prompt"]).group(1)
                testo = (
                    "```json\n" + json.dumps(_giudizio_di(domanda), ensure_ascii=False) + "\n```"
                )
            res[c["id"]] = {
                "status": "ok",
                "output": testo,
                "error": None,
                "usage": usage,
                "duration_s": 0.1,
            }
        return res


def _piano_di(corpo, run):
    return json.loads((_cart_di(corpo, "train", run) / "lavoro" / "piano.json").read_text("utf-8"))


def _gruppi_qids(corpo, run):
    return [g["qids"] for g in _piano_di(corpo, run)["gruppi"]]


def test_raggruppamento_deterministico_per_qid(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "g3", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    gruppi = _gruppi_qids(tmp_path, "g3")
    assert gruppi == [
        ["q1", "q2", "q3"],
        ["q4", "q5", "q6"],
        ["q7"],
    ]  # ordine per qid, ultimo piu' corto
    assert (
        vv.main(_argv(tmp_path, "g3b", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    assert _gruppi_qids(tmp_path, "g3b") == gruppi
    ids = [g["id"] for g in _piano_di(tmp_path, "g3")["gruppi"]]
    assert ids == [g["id"] for g in _piano_di(tmp_path, "g3b")["gruppi"]]


def test_cache_singola_prima_dei_gruppi(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "cac", "prepara", [dom], "--solo-qualita")) == 0
    )  # crea la cartella
    cache = vv.RR.Cache(_cart_di(tmp_path, "train", "cac") / "lavoro" / "cache.jsonl")
    per_qid = {q["qid"]: q for q in _jsonl(dom)}
    for qid in ("q2", "q5"):  # gia' giudicate da un singolo
        k = vv.RR.chiave_cache(vv.MODELLO, vv.THINKING, vv.prompt_qualita(per_qid[qid]))
        cache.put(k, "```json\n{}\n```", vv.MODELLO, None)
    assert (
        vv.main(_argv(tmp_path, "cac", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    piano = _piano_di(tmp_path, "cac")
    assert piano["domande"]["q2"]["gruppo"] is None and piano["domande"]["q5"]["gruppo"] is None
    assert _gruppi_qids(tmp_path, "cac") == [["q1", "q3", "q4"], ["q6", "q7"]]
    # l'esecuzione non chiama mai le domande gia' giudicate: solo i due gruppi
    ex = EsecutoreBatch()
    assert (
        vv.main(
            _argv(tmp_path, "cac", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=ex,
        )
        == 0
    )
    assert len(ex.chiamate) == 2 and all(c.startswith("gruppo-") for c in ex.chiamate)


def test_parsing_gruppo_robusto(vv):
    def el(i, risponde="si"):
        return {"n": i, "risponde": risponde, "naturale": 4, "ambigua": "no", "nota": "ok"}

    completa = json.dumps([el(1), el(2), el(3)])
    letti = vv.leggi_gruppo(f"```json\n{completa}\n```", 3)
    assert sorted(letti) == [1, 2, 3] and letti[2]["risponde"] == "si"
    assert vv.leggi_gruppo("Ecco i giudizi: " + completa + " grazie", 3) is not None
    # elemento mancante: gli altri si leggono, il mancante non si indovina
    assert sorted(vv.leggi_gruppo(json.dumps([el(1), el(3)]), 3)) == [1, 3]
    # un elemento con campi illeggibili non compare
    rotto_campo = [el(1), {"n": 2, "risponde": "forse"}, el(3)]
    assert sorted(vv.leggi_gruppo(json.dumps(rotto_campo), 3)) == [1, 3]
    # JSON rotto, oggetto al posto della lista, lista vuota: il gruppo non si legge
    assert vv.leggi_gruppo(completa[:-3], 3) is None
    assert vv.leggi_gruppo(json.dumps(el(1)), 3) is None
    assert vv.leggi_gruppo(json.dumps([]), 3) == {}
    # indici duplicati o fuori da 1..n: il gruppo non si legge (non si sa quale coppia sia)
    assert vv.leggi_gruppo(json.dumps([el(1), el(1), el(3)]), 3) is None
    assert vv.leggi_gruppo(json.dumps([el(0), el(1), el(2)]), 3) is None
    assert vv.leggi_gruppo(json.dumps([el(1), el(2), el(4)]), 3) is None
    assert vv.leggi_gruppo("", 3) is None and vv.leggi_gruppo(None, 3) is None


def test_validatore_del_gruppo_e_guardia_quota(vv):
    piano = {"gruppi": [{"id": "gruppo-x_V", "qids": ["a", "b"], "n": 2}]}
    valida = vv._validatore(piano)
    uno = {"n": 1, "risponde": "si", "naturale": 3, "ambigua": "no"}
    due = {"n": 2, "risponde": "no", "naturale": 2, "ambigua": "no"}
    completa = json.dumps([uno, due])
    assert valida("gruppo-x_V", completa) is True
    # una coppia mancante: il gruppo non e' valido (conta come fallimento per l'interruttore)
    assert valida("gruppo-x_V", json.dumps([uno])) is False
    # un singolo si valuta come sempre
    assert valida("qualita-abc_V", '{"risponde": "si", "naturale": 4, "ambigua": "no"}') is True
    # la guardia sul 429 non scambia una lista di giudizi per un messaggio di quota
    assert vv._valida_qualunque_gruppi(completa) is True
    assert (
        vv._valida_qualunque_gruppi("You have hit your ChatGPT usage limit. Try again in ~5 min.")
        is False
    )


def test_batch_stessi_valide_jsonl_del_batch_1(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert vv.main(_argv(tmp_path, "uno", "prepara", [dom], "--solo-qualita")) == 0
    assert (
        vv.main(
            _argv(tmp_path, "uno", "esegui", [dom], "--solo-qualita"), esecutore=EsecutoreBatch()
        )
        == 0
    )
    assert (
        vv.main(_argv(tmp_path, "tre", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    ex = EsecutoreBatch()
    assert (
        vv.main(
            _argv(tmp_path, "tre", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=ex,
        )
        == 0
    )
    assert len(ex.chiamate) == 3 and all(c.startswith("gruppo-") for c in ex.chiamate)
    uno = [json.dumps(r, sort_keys=True) for r in _valide_train(tmp_path, "uno")]
    tre = [json.dumps(r, sort_keys=True) for r in _valide_train(tmp_path, "tre")]
    assert tre == uno and len(uno) == 7
    riep = json.loads((_cart_di(tmp_path, "train", "tre") / "riepilogo.json").read_text("utf-8"))
    assert riep["batch"]["gruppi"] == {"totali": 3, "ok": 3, "invalidi": 0, "mancanti": 0}
    assert riep["batch"]["domande_ripiegate_sul_singolo"] == 0


def _valide_train(corpo, run):
    return _jsonl(_cart_di(corpo, "train", run) / "valide.jsonl")


def test_batch_ripiego_sul_singolo_nello_stesso_esegui(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "rip", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    # il gruppo [q1,q2,q3] esce senza q2: q1 e q3 restano, q2 va sul singolo
    ex = EsecutoreBatch(rotte={"Question number 2 about module 2?"})
    assert (
        vv.main(
            _argv(tmp_path, "rip", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=ex,
        )
        == 0
    )
    assert len(ex.chiamate) == 4 and sum(c.startswith("qualita-") for c in ex.chiamate) == 1
    per_qid = {r["qid"]: r for r in _valide_train(tmp_path, "rip")}
    assert all(r["qualita"] is not None and r["valida"] is not None for r in per_qid.values())
    riep = json.loads((_cart_di(tmp_path, "train", "rip") / "riepilogo.json").read_text("utf-8"))
    assert riep["batch"]["gruppi"] == {"totali": 3, "ok": 2, "invalidi": 1, "mancanti": 0}
    assert riep["batch"]["domande_ripiegate_sul_singolo"] == 1
    assert riep["batch"]["di_cui_giudicate_dal_singolo"] == 1
    assert riep["letture"]["qualita:letto"] == 7 and riep["letture"]["qualita:da_gruppo"] == 6


def test_batch_gruppo_in_errore_ripiega_e_si_conta(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert vv.main(_argv(tmp_path, "uno", "prepara", [dom], "--solo-qualita")) == 0
    assert (
        vv.main(
            _argv(tmp_path, "uno", "esegui", [dom], "--solo-qualita"), esecutore=EsecutoreBatch()
        )
        == 0
    )
    assert (
        vv.main(_argv(tmp_path, "err", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    # il gruppo [q4,q5,q6] fallisce: nessun output in cache, le tre domande vanno sul singolo nello stesso esegui
    ex = EsecutoreBatch(errori={"Question number 4 about module 4?"})
    assert (
        vv.main(
            _argv(tmp_path, "err", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=ex,
        )
        == 0
    )
    assert len(ex.chiamate) == 6 and sum(c.startswith("qualita-") for c in ex.chiamate) == 3
    assert [json.dumps(r, sort_keys=True) for r in _valide_train(tmp_path, "err")] == [
        json.dumps(r, sort_keys=True) for r in _valide_train(tmp_path, "uno")
    ]
    riep = json.loads((_cart_di(tmp_path, "train", "err") / "riepilogo.json").read_text("utf-8"))
    assert riep["batch"]["gruppi"] == {"totali": 3, "ok": 2, "invalidi": 0, "mancanti": 1}
    assert riep["batch"]["domande_ripiegate_sul_singolo"] == 3
    assert riep["batch"]["di_cui_giudicate_dal_singolo"] == 3


def test_batch_max_chiamate_conta_le_chiamate_reali(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "tet", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    ex = EsecutoreBatch()
    uscita = vv.main(
        _argv(
            tmp_path,
            "tet",
            "esegui",
            [dom],
            "--solo-qualita",
            "--batch-giudizi",
            "3",
            "--pezzo",
            "1",
            "--max-chiamate",
            "2",
        ),
        esecutore=ex,
    )
    assert uscita == 3 and len(ex.chiamate) == 2  # tre gruppi, due chiamate: il terzo non parte


def test_batch_lock_legacy_registrato_e_ripresa(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "lk", "prepara", [dom], "--solo-qualita")) == 0
    )  # run anteriore: nessun campo
    cart = _cart_di(tmp_path, "train", "lk")
    assert "batch_giudizi" not in json.loads((cart / "run.json").read_text("utf-8"))
    # un piano a batch 1 non si riprende a 3 senza ri-preparare
    assert (
        vv.main(
            _argv(tmp_path, "lk", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=Finto(fallisce=True),
        )
        == 1
    )
    # il passaggio esplicito a 3 su un run senza il campo e' accettato, e si registra
    assert (
        vv.main(_argv(tmp_path, "lk", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    assert json.loads((cart / "run.json").read_text("utf-8"))["batch_giudizi"] == 3
    # registrato a 3: ne' il batch 1 ne' un altro valore
    assert (
        vv.main(
            _argv(tmp_path, "lk", "esegui", [dom], "--solo-qualita"), esecutore=Finto(fallisce=True)
        )
        == 1
    )
    assert vv.main(_argv(tmp_path, "lk", "prepara", [dom], "--solo-qualita")) == 1
    assert (
        vv.main(
            _argv(tmp_path, "lk", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "5"),
            esecutore=Finto(fallisce=True),
        )
        == 1
    )
    ex = EsecutoreBatch()
    assert (
        vv.main(
            _argv(tmp_path, "lk", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=ex,
        )
        == 0
    )


def test_batch_riprepara_non_rigiudica(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    assert (
        vv.main(_argv(tmp_path, "rp", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    assert (
        vv.main(
            _argv(tmp_path, "rp", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=EsecutoreBatch(),
        )
        == 0
    )
    prima = _gruppi_qids(tmp_path, "rp")
    # una nuova preparazione allo stesso batch conserva i gruppi: nessuna chiamata al giro successivo
    assert (
        vv.main(_argv(tmp_path, "rp", "prepara", [dom], "--solo-qualita", "--batch-giudizi", "3"))
        == 0
    )
    assert _gruppi_qids(tmp_path, "rp") == prima
    f = Finto(fallisce=True)
    assert (
        vv.main(
            _argv(tmp_path, "rp", "esegui", [dom], "--solo-qualita", "--batch-giudizi", "3"),
            esecutore=f,
        )
        == 0
    )
    assert not f.chiamate


def test_batch_stima_del_prepara_e_nessuna_scrittura_in_dry_run(tmp_path, vv, capsys):
    dom = _domande_batch(tmp_path)
    argv = _argv(
        tmp_path, "st", "prepara", [dom], "--solo-qualita", "--dry-run", "--batch-giudizi", "3"
    )
    assert vv.main(argv) == 0
    out = capsys.readouterr().out
    assert "giudizi per chiamata 3: 3 gruppi" in out
    assert "compiti: gruppi 3, totale 3 chiamate" in out
    assert not (tmp_path / "synth-v2").exists()


def test_batch_flag_non_validi_sono_rifiutati(tmp_path, vv):
    dom = _domande_batch(tmp_path)
    base = [
        "prepara",
        "--run",
        "f",
        "--split",
        "train",
        "--domande",
        str(dom),
        "--out-root",
        str(tmp_path / "synth-v2"),
    ]
    assert vv.main([*base, "--batch-giudizi", "3"]) == 2  # senza --solo-qualita
    assert vv.main([*base, "--solo-qualita", "--batch-giudizi", "0"]) == 2
    assert vv.main([*base, "--solo-qualita", "--batch-giudizi", "21"]) == 2
    assert not (tmp_path / "synth-v2").exists()
