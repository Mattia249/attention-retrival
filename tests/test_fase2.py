"""Test dell'orchestratore della Fase 2 e delle opzioni --tranche / --cartella (nessun modello: dati finti).

``esegui_compiti`` e' sostituito da un finto che scrive le righe del registro come quello vero; la guardia Strata e'
sostituita (non si deve interrogare nvidia-smi). Tutto in ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import re
import time
from argparse import Namespace
from pathlib import Path

import pytest

from ar.data import riparazione as R
from ar.data import riparazione_run as RR

RADICE = Path(__file__).resolve().parents[1]

TESTO = (
    "Intro generica. " * 40
    + "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
    + " Coda generica." * 40
)
FRASE = "I ricavi netti del segmento Europa nel 2023 sono pari a 1.234 milioni."
NUOVA = "Quanto sono i ricavi netti del segmento Europa di Acme nel 2023?"
DOMANDA = "Quanto sono i ricavi netti nel 2023?"
DOMANDA_OK = "Quanto sono i ricavi netti di Acme nel 2023?"
GIDS = [f"i{n:04d}" for n in range(1, 8)]  # i0007 e' il controllo negativo
TIPI = {"i0001": "puntuale", "i0002": "puntuale", "i0003": "puntuale", "i0004": "tabella"}
DA_RIPARARE = {"i0002", "i0005"}
SCARTA = {"i0004"}  # il giudice finto lo scarta
CON_RISERVA = {"i0005"}  # il giudice finto: autonoma=no (ma sceglie la nuova)


def _carica_fase2():
    path = RADICE / "scripts" / "revisione_gpt_fase2.py"
    spec = importlib.util.spec_from_file_location("revisione_gpt_fase2_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _carica_fase2()
RG = F.RG


def gid_di(tid: str) -> str:
    return re.sub(r"[rvgc]$", "", tid.split("_", 1)[0])


def _item(gid: str, tipo: str) -> dict:
    s = TESTO.index(FRASE)
    e = s + len(FRASE)
    return {
        "gid": gid, "qid": f"sy-{gid}", "doc_id": "d1", "tipo": tipo, "lingua": "it",
        "domanda": DOMANDA if gid in DA_RIPARARE else DOMANDA_OK, "risposta": FRASE, "span": [s, e],
        "span_intestazione": None, "header_attuale": None, "finestra": [s - 100, e + 100],
        "ctx_cieco": R.contesto_stretto(TESTO, (s, e), marcato=False),
        "ctx_marcato": R.contesto_stretto(TESTO, (s, e)),
        "ctx_esteso": R.contesto_esteso(TESTO, (s - 100, e + 100), (s, e)),
        "titoli": [{"id": 1, "testo": "Segmento Europa", "origine": "heading"}],
        "meta": "Acme S.p.A. - Bilancio (2023)", "cand_intestazione": [], "header_attuale_ids": [], "d3": False,
    }  # fmt: skip


def _scrivi_jsonl(p: Path, righe: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in righe), encoding="utf-8")


def _righe(p: Path) -> list[dict]:
    return [json.loads(r) for r in p.read_text(encoding="utf-8").splitlines() if r.strip()]


def albero(radice: Path) -> dict:
    """Istantanea di una cartella: percorso -> (dimensione, mtime in ns)."""
    return {
        str(p.relative_to(radice)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(radice.rglob("*"))
        if p.is_file()
    }


class Finto:
    """``esegui_compiti`` finto: uscite per tipo di compito, righe di registro (``t`` = ora vera), interruttori di prova."""

    def __init__(self):
        self.chiamate: list[str] = []
        self.ferma_su: str | None = (
            None  # suffisso d'id: il pezzo con quell'id "scatta" (fermato) e non esegue nulla
        )
        self.solleva_su: str | None = None  # id esatto: solleva un'eccezione
        self.crea_dopo: tuple[str, str] | None = (
            None  # (id, nome file in lavoro/): lo crea dopo aver eseguito
        )
        self.non_valida: str | None = None  # id: riga di registro con valida False
        self.token = 1000

    def uscita(self, tid: str) -> str:
        g, suffisso = gid_di(tid), tid.split("_", 1)[1]
        da_riparare = g in DA_RIPARARE
        if suffisso == "R1":
            return json.dumps({"domanda": NUOVA})
        if suffisso == "J":
            if g == "i0007" or g in SCARTA:
                scelta = "scarta"
            elif g in DA_RIPARARE:
                scelta = "nuova"
            else:
                scelta = "originale"
            return json.dumps(
                {
                    "corretta": "si",
                    "autonoma": "no" if g in CON_RISERVA else "si",
                    "scelta": scelta,
                    "motivo": "m",
                }
            )
        if tid[len(g)] in "v":  # verifica: T1v, T2v, T3bv
            return json.dumps(
                {
                    "T1": {"risposta": FRASE},
                    "T2": {"autonoma": "si", "manca": "nulla"},
                    "T3b": {"nomina": "si"},
                }[suffisso]
            )
        return json.dumps(  # triage
            {
                "T1": {"risposta": FRASE},
                "T2": {"autonoma": "no", "manca": "emittente"}
                if da_riparare
                else {"autonoma": "si", "manca": "nulla"},
                "T3a": {"titolo": 1, "ambito": "segmento" if da_riparare else "gruppo"},
                "T3b": {"nomina": "no" if da_riparare else "non_applicabile"},
                "T4": {"tipo": "frase"},
                "T6": {"righe": []},
            }[suffisso]
        )

    def __call__(self, compiti, lavoro, tetti, **kw):
        lavoro = Path(lavoro)
        if (lavoro / "STOP").exists():
            return {
                "risultati": {},
                "fermato": "STOP (file STOP presente)",
                "eseguiti": 0,
                "da_cache": 0,
            }
        ids = [c["id"] for c in compiti]
        if self.ferma_su and any(i.endswith(self.ferma_su) for i in ids):
            print("INTERRUTTORE al pezzo 0: finto (ripresa solo manuale)")
            return {"risultati": {}, "fermato": "finto", "eseguiti": 0, "da_cache": 0}
        if self.solleva_su and self.solleva_su in ids:
            self.chiamate.append(self.solleva_su)
            raise RuntimeError("boom")
        registro = RR.Registro(lavoro / "registro.jsonl")
        risultati = {}
        for c in compiti:
            self.chiamate.append(c["id"])
            risultati[c["id"]] = {"status": "ok", "output": self.uscita(c["id"]), "fonte": "run"}
            registro.aggiungi(
                {
                    "t": time.time(), "id": c["id"], "modello": c["model"], "stato": "ok",
                    "valida": c["id"] != self.non_valida, "token": self.token,
                    "livelli": kw.get("livelli", "r1"),
                }
            )  # fmt: skip
        if self.crea_dopo and self.crea_dopo[0] in ids:
            (lavoro / self.crea_dopo[1]).write_text("{}", encoding="utf-8")
        return {"risultati": risultati, "fermato": None, "eseguiti": len(compiti), "da_cache": 0}


@pytest.fixture
def mondo(tmp_path, monkeypatch):
    """OUT finto: 7 item (6 reali + 1 controllo), un documento, dev, fase1, budget ampio, finto al posto dei modelli."""
    out = tmp_path / "out"
    estratti = tmp_path / "estratti"
    (estratti / "d1").mkdir(parents=True)
    (estratti / "d1" / "text.txt").write_text(TESTO, encoding="utf-8")
    items = [
        _item(g, TIPI.get(g, "tabella" if g in ("i0005", "i0006") else "puntuale")) for g in GIDS
    ]
    _scrivi_jsonl(out / "items.jsonl", items)
    chiave = {g: {"qid": f"sy-{g}", "etichetta": None, "controllo": None} for g in GIDS}
    chiave["i0007"] = {
        "qid": "sy-i0003", "etichetta": None, "controllo": {"qid_domanda": "a", "qid_risposta": "b"},
    }  # fmt: skip
    items[6]["qid"] = (
        "sy-i0003"  # il controllo ha il qid della domanda di un item reale (come in prepara)
    )
    _scrivi_jsonl(out / "items.jsonl", items)
    (out / "chiave.json").write_text(json.dumps(chiave), encoding="utf-8")
    (out / "fase1.json").write_text(
        json.dumps(
            {"etichettati": ["i0001", "i0002"], "controlli": ["i0007"], "fase1a": ["i0001"]}
        ),
        encoding="utf-8",
    )
    dev = tmp_path / "dev.jsonl"
    s = TESTO.index(FRASE)
    _scrivi_jsonl(
        dev,
        [
            {
                "qid": f"sy-{g}", "doc_id": "d1", "type": it["tipo"], "question": it["domanda"],
                "answer_char_spans": [[s, s + len(FRASE)]], "answer_text": FRASE, "header_text": None, "lingua": "it",
            }
            for g, it in zip(GIDS[:6], items[:6], strict=True)
        ],
    )  # fmt: skip
    (out / "lavoro").mkdir()
    (out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {
                "chiamate": 100000,
                "token": 100_000_000,
                "chiamate_sol": 10000,
                "chiamate_ora": 100000,
            }
        ),
        encoding="utf-8",
    )
    for obj in (F, RG):
        for nome in (
            "OUT",
            "DEV",
            "ESTRATTI",
            "CHIAVE",
            "AZIONI",
            "RISCRITTURE",
            "VERIFICA",
            "GIUDICE",
        ):
            if hasattr(obj, nome):
                monkeypatch.setattr(obj, nome, getattr(obj, nome))
    F.imposta_out(out, dev, estratti)
    finto = Finto()
    monkeypatch.setattr(RR, "esegui_compiti", finto)
    monkeypatch.setattr("ar.gpu_guard.rifiuta_se_strata", lambda chi="": None)
    return Namespace(out=out, finto=finto, dev=dev, items=items, tmp=tmp_path)


def run(args_extra: list[str] | None = None, dim: int = 3, token_run: int = 100_000_000) -> int:
    return F.main(
        ["run", "--tranche-dim", str(dim), "--max-token-run", str(token_run), "--max-parallel", "4",
         "--max-parallel-sol", "2", *(args_extra or [])]
    )  # fmt: skip


def stato(m) -> dict:
    return json.loads((m.out / "fase2" / "stato.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------ tranche e cartella


def test_fetta_tranche_e_errori():
    elementi = list(range(7))
    assert RG.fetta_tranche(elementi, None) is elementi
    assert RG.fetta_tranche(elementi, "0:3") == [0, 1, 2]
    assert RG.fetta_tranche(elementi, "1:3") == [3, 4, 5]
    assert RG.fetta_tranche(elementi, "2:3") == [6]
    with pytest.raises(SystemExit, match="vuota"):
        RG.fetta_tranche(elementi, "3:3")
    for cattivo in ("3", "a:b", "-1:3", "0:0", "1:2:3"):
        with pytest.raises(SystemExit):
            RG.fetta_tranche(elementi, cattivo)


def test_scelti_di_ordina_per_gid_solo_con_tranche(mondo):
    items = RG.carica_items()
    a = Namespace(insieme="fase1", tranche=None)
    assert [it["gid"] for it in RG.scelti_di(a, items)] == [
        "i0001",
        "i0002",
        "i0007",
    ]  # ordine di fase1.json
    assert [
        it["gid"] for it in RG.scelti_di(Namespace(insieme="tutti", tranche="1:3"), items)
    ] == GIDS[3:6]
    assert [it["gid"] for it in RG.scelti_di(Namespace(insieme="fase1", tranche="0:2"), items)] == [
        "i0001",
        "i0002",
    ]
    # le tranche coprono l'insieme senza buchi ne' doppioni
    unite = [
        it["gid"]
        for i in range(3)
        for it in RG.scelti_di(Namespace(insieme="tutti", tranche=f"{i}:3"), items)
    ]
    assert unite == GIDS


def test_piano_con_tranche_conta_solo_la_fetta(mondo, capsys):
    assert RG.main(["piano", "triage", "--insieme", "tutti", "--tranche", "0:3"]) == 0
    tre = json.loads(capsys.readouterr().out)
    assert RG.main(["piano", "triage", "--insieme", "tutti"]) == 0
    tutti = json.loads(capsys.readouterr().out)
    assert tre["per_tipo"]["T1"]["n"] == 3 and tutti["per_tipo"]["T1"]["n"] == 7


def test_esegui_con_cartella_scrive_in_fase2_e_non_in_out(mondo):
    assert (
        RG.main(["esegui", "triage", "--insieme", "tutti", "--tranche", "0:3", "--cartella", "tx"])
        == 0
    )
    righe = _righe(mondo.out / "fase2" / "tx" / "triage.jsonl")
    assert [r["gid"] for r in righe] == GIDS[:3]
    assert not (mondo.out / "triage.jsonl").exists()
    assert {gid_di(i) for i in mondo.finto.chiamate} == set(GIDS[:3])
    # la cartella ha la precedenza sui livelli: niente OUT/r1t
    assert (
        RG.main(
            [
                "esegui",
                "triage",
                "--insieme",
                "tutti",
                "--tranche",
                "1:3",
                "--cartella",
                "ty",
                "--livelli",
                "r1t",
            ]
        )
        == 0
    )
    assert (mondo.out / "fase2" / "ty" / "triage.jsonl").exists() and not (
        mondo.out / "r1t"
    ).exists()
    for cattiva in ("../x", "a/b", ".", ""):
        with pytest.raises(SystemExit, match="cartella"):
            RG.percorso("triage", "r1", cattiva)


def test_vecchi_comandi_senza_nuove_opzioni_restano_uguali(mondo):
    assert RG.main(["esegui", "triage", "--insieme", "tutti"]) == 0
    assert len(_righe(mondo.out / "triage.jsonl")) == 7
    assert RG.main(["decidi", "--insieme", "tutti"]) == 0
    assert len(_righe(mondo.out / "azioni.jsonl")) == 7
    assert not (mondo.out / "fase2").exists()
    assert RG.percorso("azioni") == mondo.out / "azioni.jsonl"
    assert RG.percorso("triage", "r1t") == mondo.out / "r1t" / "triage.jsonl"
    assert RG.percorso("triage", "r1", "t000") == mondo.out / "fase2" / "t000" / "triage.jsonl"


def test_dry_run_non_scrive_nulla(mondo, capsys):
    prima = albero(mondo.out)
    assert (
        RG.main(
            [
                "esegui",
                "triage",
                "--insieme",
                "tutti",
                "--tranche",
                "0:3",
                "--cartella",
                "tx",
                "--dry-run",
            ]
        )
        == 0
    )
    assert run(["--dry-run"]) == 0
    testo = capsys.readouterr().out
    assert (
        "PIANO (dry-run" in testo
        and "t000" in testo
        and "t002" in testo
        and "PRIMA TRANCHE" in testo
    )
    assert albero(mondo.out) == prima and mondo.finto.chiamate == []


# ------------------------------------------------------------------------------------ giudice su tutti


def test_campione_puliti_1_manda_al_giudice_tutti_i_non_scartati():
    from ar.data import riparazione_fasi as RF

    azioni = {
        f"i{n}": {
            "gid": f"i{n}",
            "scarta": None,
            "segnali": [],
            "giudice": [],
            "intestazione": None,
            "riscrivere": None,
        }
        for n in range(1, 31)
    }
    azioni["i1"]["giudice"] = ["autonomia"]  # toccato: al giudice per azione
    azioni["i2"]["scarta"] = "indice"  # scartato dal codice: fuori
    azioni["i3"]["segnali"] = ["x"]  # segnale senza motivo: e' un pulito
    controlli = {"c1"}
    azioni["c1"] = {
        "gid": "c1",
        "scarta": "indice",
        "segnali": [],
        "giudice": [],
        "intestazione": None,
        "riscrivere": None,
    }
    perche = RF.scegli_per_giudice(azioni, controlli, 1.0)
    assert set(perche) == (set(azioni) - {"i2"}) | {"c1"}
    assert perche["i1"] == "azione" and perche["i3"] == "campione" and perche["c1"] == "controllo"
    assert len(RF.scegli_per_giudice(azioni, controlli, 0.1)) < len(perche)


# ------------------------------------------------------------------------------------ run


def test_run_completo_tre_tranche_e_stato(mondo, capsys):
    assert run() == 0
    st = stato(mondo)
    assert st["n_tranche"] == 3 and st["tranche_dim"] == 3 and st["livelli"] == "r1"
    assert all(st["tranche"][k]["stato"] == "completata" for k in ("0", "1", "2"))
    assert st["tranche"]["0"]["passi_fatti"] == list(F.PASSI)
    # i file di ogni tranche stanno in fase2/tNNN, mai in OUT
    for t in ("t000", "t001", "t002"):
        for nome in ("triage", "azioni", "giudice"):
            assert (mondo.out / "fase2" / t / f"{nome}.jsonl").exists()
    for nome in ("triage", "azioni", "riscritture", "verifica", "giudice"):
        assert not (mondo.out / f"{nome}.jsonl").exists()
    e0, e1, e2 = (st["tranche"][k]["esiti"] for k in ("0", "1", "2"))
    assert (e0["invariata"], e0["modificata"], e0["scartata"]) == (2, 1, 0)  # i0001, i0003 / i0002
    assert (e1["invariata"], e1["modificata"], e1["scartata"]) == (1, 1, 1)  # i0006 / i0005 / i0004
    assert e1["con_riserva"] == 1 and e1["tipi_modifica"] == {"riscrittura": 1}
    assert e2["controlli"] == {"n": 1, "scartati": 1, "modificati": 0, "in_attesa": 0}
    assert e0["in_attesa"] == e1["in_attesa"] == 0
    # il giudice vede OGNI item non scartato dal codice (campione-puliti 1.0): 3 + 3 + 1 giudizi
    assert [st["tranche"][k]["esiti"]["al_giudice"] for k in ("0", "1", "2")] == [3, 3, 1]
    # costi di tranche = righe di registro dei suoi item
    chiamate_t0 = [c for c in mondo.finto.chiamate if gid_di(c) in GIDS[:3]]
    assert st["tranche"]["0"]["chiamate"] == len(chiamate_t0)
    assert st["tranche"]["0"]["token"] == 1000 * len(chiamate_t0)
    assert (
        st["tranche"]["0"]["chiamate_sol"] == 3
        and st["tranche"]["0"]["per_famiglia"]["Sol"]["chiamate"] == 3
    )
    assert st["ultimo_arresto"] is None
    # la prima tranche usa la rampa 16 sul triage (il massimo era 4: min(16, 4) = 4), le altre il massimo
    assert (
        F.argv_passo("triage", 0, Namespace(tranche_dim=3, livelli="r1", max_parallel=50), True)[-1]
        == "16"
    )
    assert (
        F.argv_passo("triage", 1, Namespace(tranche_dim=3, livelli="r1", max_parallel=50), False)[
            -1
        ]
        == "50"
    )
    # stato
    assert F.main(["stato"]) == 0
    testo = capsys.readouterr().out
    assert "tranche fatte 3/3" in testo and "item 7/7" in testo


def test_uscite_non_valide_contate_per_tranche(mondo):
    mondo.finto.non_valida = "i0003_T4"
    assert run(["--fino-a", "0"]) == 0
    assert stato(mondo)["tranche"]["0"]["non_valide"] == 1


def test_riprende_dopo_interruzione_senza_ripartire_da_zero(mondo):
    mondo.finto.ferma_su = "i0004g_J"  # l'interruttore scatta al giudice della tranche 1
    assert run() == 3
    st = stato(mondo)
    assert st["tranche"]["0"]["stato"] == "completata"
    t1 = st["tranche"]["1"]
    assert t1["stato"] == "fermata" and t1["passi_fatti"] == [
        "triage",
        "decidi",
        "ripara",
        "verifica",
    ]
    assert t1["motivo_arresto"].startswith("giudica: INTERRUTTORE") and "2" not in st["tranche"]
    assert st["ultimo_arresto"]["codice"] == 3 and st["ultimo_arresto"]["tranche"] == 1
    # ripresa: solo il giudice della tranche 1 e la tranche 2; nessun passo rifatto
    mondo.finto.ferma_su = None
    mondo.finto.chiamate.clear()
    assert run() == 0
    nuove = mondo.finto.chiamate
    assert not any(gid_di(c) in GIDS[:3] for c in nuove)  # tranche 0 non rifatta
    assert not any(
        gid_di(c) in GIDS[3:6] and not c.endswith("g_J") for c in nuove
    )  # della 1 solo il giudice
    assert any(c.endswith("g_J") and gid_di(c) in GIDS[3:6] for c in nuove) and any(
        gid_di(c) == "i0007" for c in nuove
    )
    st = stato(mondo)
    assert all(st["tranche"][k]["stato"] == "completata" for k in ("0", "1", "2"))
    assert st["tranche"]["1"]["passi_fatti"] == list(F.PASSI) and st["ultimo_arresto"] is None
    # un terzo run non fa nulla
    mondo.finto.chiamate.clear()
    assert run() == 0 and mondo.finto.chiamate == []


def test_arresto_per_stop_prima_della_nuova_tranche(mondo):
    mondo.finto.crea_dopo = (
        "i0003g_J",
        "STOP",
    )  # lo STOP compare a meta' lavoro: finisce la tranche 0, non parte la 1
    assert run() == 3
    st = stato(mondo)
    assert st["tranche"]["0"]["stato"] == "completata" and "1" not in st["tranche"]
    assert "STOP" in st["ultimo_arresto"]["motivo"] and st["ultimo_arresto"]["tranche"] == 1
    n = len(mondo.finto.chiamate)
    assert run() == 3 and len(mondo.finto.chiamate) == n  # finche' STOP c'e', non parte nulla
    (mondo.out / "lavoro" / "STOP").unlink()
    assert run() == 0


def test_arresto_per_pausa(mondo):
    mondo.finto.crea_dopo = ("i0003g_J", "PAUSA.json")
    assert run() == 3
    assert (
        "PAUSA" in stato(mondo)["ultimo_arresto"]["motivo"] and "1" not in stato(mondo)["tranche"]
    )


def test_arresto_per_tetto_token_del_run(mondo, monkeypatch):
    # stima fissa: la tranche e' prevista a 10.000 token; ne consuma di piu' (finto: 1.000 a compito)
    fissa = {
        "item": 3,
        "in_cache": 0,
        "per_passo": {"triage": {"Luna": {"compiti": 10, "token": 10000}}},
    }
    monkeypatch.setattr(F, "stima_tranche", lambda *a, **k: fissa)
    assert run(token_run=15000) == 3
    st = stato(mondo)
    assert st["tranche"]["0"]["stato"] == "completata" and st["tranche"]["0"]["token"] > 15000
    assert "tetto token del run" in st["ultimo_arresto"]["motivo"] and "1" not in st["tranche"]


def test_tetto_token_run_troppo_basso_non_parte_nemmeno(mondo, monkeypatch):
    fissa = {
        "item": 3,
        "in_cache": 0,
        "per_passo": {"triage": {"Luna": {"compiti": 10, "token": 10000}}},
    }
    monkeypatch.setattr(F, "stima_tranche", lambda *a, **k: fissa)
    assert run(token_run=5000) == 3
    assert (
        mondo.finto.chiamate == []
        and "tetto token del run" in stato(mondo)["ultimo_arresto"]["motivo"]
    )


def test_i_token_del_run_contano_solo_le_righe_dopo_l_avvio():
    righe = [
        {"t": 100.0, "token": 50},
        {"t": 200.0, "token": 7},
        {"t": 300.0, "token": 3},
        {"token": 99},
    ]
    assert F.token_del_run(righe, 150.0) == 10


def test_arresto_per_tetto_di_budget(mondo):
    (mondo.out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {"chiamate": 5, "token": 100_000_000, "chiamate_sol": 10000, "chiamate_ora": 100000}
        ),
        encoding="utf-8",
    )
    assert run() == 3
    assert (
        mondo.finto.chiamate == [] and "tetto chiamate" in stato(mondo)["ultimo_arresto"]["motivo"]
    )


def test_arresto_per_tetto_sol_gia_raggiunto(mondo):
    (mondo.out / "lavoro" / "budget.json").write_text(
        json.dumps(
            {"chiamate": 100000, "token": 100_000_000, "chiamate_sol": 2, "chiamate_ora": 100000}
        ),
        encoding="utf-8",
    )
    assert run() == 3 and "Sol" in stato(mondo)["ultimo_arresto"]["motivo"]


def test_arresto_se_strata_rifiuta(mondo, monkeypatch):
    from ar.gpu_guard import GpuOccupata

    def rifiuta(chi=""):
        raise GpuOccupata("Strata e' attivo")

    monkeypatch.setattr("ar.gpu_guard.rifiuta_se_strata", rifiuta)
    assert run() == 3
    assert mondo.finto.chiamate == [] and "Strata" in stato(mondo)["ultimo_arresto"]["motivo"]


def test_sottocomando_che_fallisce_ferma_tutto_senza_ripetere(mondo, capsys):
    mondo.finto.solleva_su = "i0005r_R1"  # la riscrittura della tranche 1 esplode
    assert run() == 1
    st = stato(mondo)
    t1 = st["tranche"]["1"]
    assert (
        t1["stato"] == "fallita"
        and t1["passi_fatti"] == ["triage", "decidi"]
        and "ripara" in t1["motivo_arresto"]
    )
    assert "2" not in st["tranche"] and st["ultimo_arresto"]["codice"] == 1
    assert mondo.finto.chiamate.count("i0005r_R1") == 1  # nessun nuovo tentativo
    assert "boom" in capsys.readouterr().err


def test_sottocomando_con_systemexit_e_un_errore(mondo):
    """``decidi`` senza triage (SystemExit con messaggio) non deve far saltare l'orchestratore."""
    st = F.nuovo_stato("r1", 3, 7)
    st["tranche"]["0"] = F.tranche_vuota(0, 3)
    st["tranche"]["0"]["passi_fatti"] = [
        "triage"
    ]  # finto: dice che il triage e' fatto, ma il file manca
    F.scrivi_json_atomico(F.percorso_stato(), st)
    assert run() == 1
    t0 = stato(mondo)["tranche"]["0"]
    assert t0["stato"] == "fallita" and "manca" in t0["motivo_arresto"]


def test_se_il_giudice_non_vede_tutti_si_ferma(mondo, monkeypatch):
    originale = F.RF.scegli_per_giudice
    monkeypatch.setattr(
        F.RF,
        "scegli_per_giudice",
        lambda az, c, q, *r: dict(list(originale(az, c, q, *r).items())[:-1]),
    )
    assert run() == 1
    assert "non vede tutti" in stato(mondo)["tranche"]["0"]["motivo_arresto"]


def test_stato_incompatibile_rifiutato(mondo):
    assert run(["--fino-a", "0"]) == 0
    assert run(dim=4) == 2  # un'altra partizione: i nomi delle tranche indicherebbero item diversi


def test_intervallo_da_e_fino_a(mondo):
    assert run(["--da", "1", "--fino-a", "1"]) == 0
    st = stato(mondo)
    assert list(st["tranche"]) == ["1"]
    assert {gid_di(c) for c in mondo.finto.chiamate} == set(GIDS[3:6])


# ------------------------------------------------------------------------------------ stato (stime)


def test_stima_residua_estrapola_dalle_tranche_fatte(mondo):
    assert run(["--fino-a", "0"]) == 0
    st = stato(mondo)
    r = F.riepilogo_stato(st)
    t0 = st["tranche"]["0"]
    assert r["tranche_fatte"] == 1 and r["item_fatti"] == 3
    assert r["stima_residua"]["item"] == 4
    assert r["stima_residua"]["token"] == int(t0["token"] * 4 / 3)
    assert r["stima_residua"]["chiamate_sol"] == int(t0["chiamate_sol"] * 4 / 3)
    assert F.riepilogo_stato(None) == {"avviato": False}


# ------------------------------------------------------------------------------------ unisci


def test_unisci_conta_come_assembla_e_non_tocca_la_fase1(mondo):
    sentinella = mondo.out / "dev-p2r1-2026-11-24.fase1.jsonl"
    sentinella.write_text('{"x": 1}\n', encoding="utf-8")
    prima = sentinella.read_bytes()
    assert run() == 0
    assert F.main(["unisci"]) == 0
    f2 = mondo.out / "fase2"
    finali = _righe(f2 / "dev-p2r1-fase2.jsonl")
    scartate = _righe(f2 / "dev-p2r1-fase2.scartate.jsonl")
    modifiche = _righe(f2 / "dev-p2r1-fase2.modifiche.jsonl")
    assert [r["qid"] for r in finali] == [
        "sy-i0001",
        "sy-i0002",
        "sy-i0003",
        "sy-i0005",
        "sy-i0006",
    ]  # ordine di dev
    assert [r["qid"] for r in scartate] == ["sy-i0004"] and scartate[0]["scarto"]
    assert [r["qid"] for r in modifiche] == ["sy-i0002", "sy-i0005"]
    assert finali[1]["question"] == NUOVA and finali[1]["riparazione"]["tipi"] == ["riscrittura"]
    assert finali[0]["question"] == DOMANDA_OK and finali[0]["riparazione"]["tipi"] == []
    assert all(
        r["qid"] != "sy-i0003" or r["question"] == DOMANDA_OK for r in finali
    )  # il controllo non c'e'
    rep = json.loads((f2 / "report.json").read_text(encoding="utf-8"))
    assert rep["conteggi"] == {"invariate": 3, "modificate": 2, "scartate": 1, "in_attesa": 0}
    assert rep["tranche"]["mancanti"] == [] and rep["tipi_modifica"] == {"riscrittura": 2}
    assert (
        rep["controlli_negativi"]["scritta"] == "1/1"
        and rep["controlli_negativi"]["modificati"] == 0
    )
    assert rep["con_riserva"]["n"] == 1 and rep["con_riserva"]["item"][0]["gid"] == "i0005"
    assert rep["resa"] == round(5 / 6, 4) and set(rep["resa_per_tipo"]) == {"puntuale", "tabella"}
    assert (
        rep["costi"]["per_famiglia"]["Sol"]["chiamate"] == 7
        and rep["costi"]["totale"]["chiamate"] > 7
    )
    assert (f2 / "report.md").read_text(encoding="utf-8").startswith("# Fase 2")
    assert sentinella.read_bytes() == prima  # i file della Fase 1 non si toccano
    assert not (mondo.out / "dev-p2r1-fase2.jsonl").exists()


def test_unisci_con_tranche_mancanti(mondo):
    assert run(["--fino-a", "1"]) == 0
    assert F.main(["unisci"]) == 0
    rep = json.loads((mondo.out / "fase2" / "report.json").read_text(encoding="utf-8"))
    assert rep["tranche"]["completate"] == [0, 1] and rep["tranche"]["mancanti"] == [2]
    assert rep["controlli_negativi"]["scritta"] == "0/0" and rep["item"] == {
        "reali_totali": 6,
        "decisi": 6,
    }
    assert F.main(["unisci"]) == 0  # idempotente


def test_unisci_senza_stato_errore(mondo):
    assert F.main(["unisci"]) == 2


# ------------------------------------------------------------------------------------ campione


def _audit(m) -> dict:
    return json.loads((m.out / "fase2" / "audit_in.json").read_text(encoding="utf-8"))


def test_campione_riproducibile_cieco_e_senza_fase1(mondo):
    assert run() == 0 and F.main(["unisci"]) == 0
    assert F.main(["campione", "--n", "2", "--seme", "7", "--quota-tabella", "0.5"]) == 0
    primo = (mondo.out / "fase2" / "audit_in.json").read_bytes()
    assert F.main(["campione", "--n", "2", "--seme", "7", "--quota-tabella", "0.5"]) == 0
    assert (
        mondo.out / "fase2" / "audit_in.json"
    ).read_bytes() == primo  # stesso seme, stesso campione
    audit = _audit(mondo)
    assert audit["n"] == 2 and sorted(x["tipo"] for x in audit["item"]) == ["puntuale", "tabella"]
    for x in audit["item"]:  # nessuno stato, nessuna etichetta, nessun identificativo interno
        assert set(x) == {
            "id",
            "tipo",
            "lingua",
            "meta",
            "domanda",
            "intestazione",
            "risposta",
            "contesto",
        }
        assert "⟦" in x["contesto"]  # contesto con la risposta marcata
    testo = json.dumps(audit)
    assert not any(
        k in testo for k in ("scarto", "riparazione", "sy-", "i000", "tenuta", "scartata")
    )
    chiave = json.loads((mondo.out / "fase2" / "audit_chiave.json").read_text(encoding="utf-8"))[
        "chiave"
    ]
    assert {v["gid"] for v in chiave.values()}.isdisjoint({"i0001", "i0002"})  # Fase 1 esclusa
    # semi diversi danno campioni diversi (2 candidati per tipo)
    visti = set()
    for seme in range(1, 12):
        F.main(["campione", "--n", "2", "--seme", str(seme), "--quota-tabella", "0.5"])
        visti.add((mondo.out / "fase2" / "audit_in.json").read_bytes())
    assert len(visti) > 1


def test_campione_include_i_scartati_e_con_fase1_su_richiesta(mondo):
    assert run() == 0 and F.main(["unisci"]) == 0
    assert F.main(["campione", "--n", "100", "--seme", "1"]) == 0
    chiave = json.loads((mondo.out / "fase2" / "audit_chiave.json").read_text(encoding="utf-8"))[
        "chiave"
    ]
    esiti = sorted(v["esito"] for v in chiave.values())
    assert esiti == [
        "scartata",
        "tenuta",
        "tenuta",
        "tenuta",
    ]  # i0003, i0005, i0006 tenuti, i0004 scartato
    assert next(v for v in chiave.values() if v["esito"] == "scartata")["gid"] == "i0004"
    assert F.main(["campione", "--n", "100", "--seme", "1", "--includi-fase1"]) == 0
    chiave = json.loads((mondo.out / "fase2" / "audit_chiave.json").read_text(encoding="utf-8"))[
        "chiave"
    ]
    assert {v["gid"] for v in chiave.values()} == {
        "i0001",
        "i0002",
        "i0003",
        "i0004",
        "i0005",
        "i0006",
    }


def test_campione_senza_unisci_errore(mondo):
    assert F.main(["campione"]) == 2
