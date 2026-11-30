"""Driver dei compiti: tetti, cache, catene, interruttore sugli errori di quota. Nessuna chiamata di rete."""

from __future__ import annotations

import json

import pytest

from ar.data import riparazione_run as RR

MSG_QUOTA = "You have hit your ChatGPT usage limit (plus plan). Try again in ~87 min."


def _compito(tid, prompt="p", modello="openai-codex/gpt-6-luna"):
    return {
        "id": tid,
        "prompt": prompt,
        "model": modello,
        "thinking": "low",
        "tools": ["none"],
        "timeout": 60,
        "retries": 0,
    }


class Finto:
    """Esecutore finto: risolve i segnaposto nel pezzo e restituisce uscite fisse o programmate."""

    def __init__(self, uscite=None, stati=None):
        self.chiamate: list[list[str]] = []
        self.uscite, self.stati = uscite or {}, stati or {}

    def __call__(self, compiti, outdir, max_parallel):
        self.chiamate.append([c["id"] for c in compiti])
        res = {}
        for c in compiti:
            stato = self.stati.get(c["id"], "ok")
            out = self.uscite.get(c["id"], f"out-{c['id']}") if stato == "ok" else ""
            res[c["id"]] = {
                "status": stato, "output": out, "error": None if stato == "ok" else "boom",
                "usage": {"totalTokens": 100, "input": 80, "output": 20, "cacheRead": 0, "reasoning": 0}, "duration_s": 0.1,
            }  # fmt: skip
        return res


def _json_ok(tid, out):
    return out.startswith("out-") or out.startswith("{")


def _esegui(compiti, lavoro, tetti=None, esecutore=None, **kw):
    return RR.esegui_compiti(
        compiti,
        lavoro,
        tetti or RR.Tetti(),
        esecutore=esecutore or Finto(),
        controlla_strata=False,
        log=lambda m: None,
        **kw,
    )


# ------------------------------------------------------------------------------------- quota


def test_riconosce_il_messaggio_di_quota_e_i_minuti_al_reset():
    assert (
        RR.e_quota(MSG_QUOTA)
        and RR.e_quota("HTTP 429 Too Many Requests")
        and RR.e_quota("insufficient_quota")
    )
    assert RR.minuti_al_reset(MSG_QUOTA) == 87 and RR.minuti_al_reset("niente") is None
    assert not RR.e_quota('{"autonoma": "si", "manca": "nulla"}') and not RR.e_quota(None)


# -------------------------------------------------------------------------------- cache e catene


def test_cache_persistente_e_chiave_stabile(tmp_path):
    k = RR.chiave_cache("m", "low", "prompt")
    assert k == RR.chiave_cache("m", "low", "prompt") and k != RR.chiave_cache(
        "m", "medium", "prompt"
    )
    c = RR.Cache(tmp_path / "c.jsonl")
    c.put(k, "uscita", "m", None)
    c.put(k, "ALTRA", "m", None)  # la prima vince, nessun doppione su disco
    assert (
        RR.Cache(tmp_path / "c.jsonl").get(k) == "uscita"
        and len((tmp_path / "c.jsonl").read_text().splitlines()) == 1
    )


def test_risolvi_cache_catena_t3a_t3b(tmp_path):
    cache = RR.Cache(tmp_path / "c.jsonl")
    a, b = _compito("g1_T3a", "scegli"), _compito("g1_T3b", "dato {{g1_T3a.output}} fine")
    da_eseguire, dalla = RR.risolvi_cache([a, b], cache)
    assert [t["id"] for t in da_eseguire] == ["g1_T3a", "g1_T3b"] and dalla == {}
    assert da_eseguire[1]["depends_on"] == ["g1_T3a"]
    cache.put(RR.chiave_cache(a["model"], "low", "scegli"), '{"titolo": 2}', a["model"], None)
    da_eseguire, dalla = RR.risolvi_cache([a, b], cache)
    assert dalla == {"g1_T3a": '{"titolo": 2}'} and [t["id"] for t in da_eseguire] == ["g1_T3b"]
    assert (
        da_eseguire[0]["prompt"] == 'dato {"titolo": 2} fine' and da_eseguire[0]["depends_on"] == []
    )
    cache.put(
        RR.chiave_cache(b["model"], "low", 'dato {"titolo": 2} fine'),
        '{"nomina": "si"}',
        b["model"],
        None,
    )
    assert RR.risolvi_cache([a, b], cache)[0] == []


def test_raggruppa_non_spezza_un_item():
    compiti = [
        _compito(f"g{i}_T{k}") for i in range(1, 6) for k in range(1, 8)
    ]  # 5 item x 7 compiti
    pezzi = RR.raggruppa(compiti, 16)
    assert [len(p) for p in pezzi] == [14, 14, 7]
    assert all(len({c["id"].split("_")[0] for c in p}) * 7 == len(p) for p in pezzi)


# ---------------------------------------------------------------------------------- esecuzione


def test_esegue_registra_e_la_seconda_volta_usa_la_cache(tmp_path):
    compiti = [
        _compito("g1_T3a", "scegli"),
        _compito("g1_T3b", "con {{g1_T3a.output}}"),
        _compito("g2_T1", "altro"),
    ]
    f = Finto()
    r = _esegui(compiti, tmp_path, esecutore=f)
    assert r["fermato"] is None and r["eseguiti"] == 3 and r["da_cache"] == 0
    assert all(v["status"] == "ok" for v in r["risultati"].values())
    righe = [json.loads(x) for x in (tmp_path / "registro.jsonl").read_text().splitlines()]
    assert len(righe) == 3 and all(x["token"] == 100 and "output" not in x for x in righe)
    f2 = Finto()
    r2 = _esegui(compiti, tmp_path, esecutore=f2)
    assert (
        f2.chiamate == [] and r2["eseguiti"] == 0 and r2["da_cache"] == 3
    )  # nessuna chiamata pagata due volte
    assert r2["risultati"]["g1_T3b"]["output"] == "out-g1_T3b"


def test_tetto_chiamate_ferma_prima_di_lanciare(tmp_path):
    compiti = [_compito(f"g{i}_T1", f"p{i}") for i in range(1, 7)]
    f = Finto()
    r = _esegui(compiti, tmp_path, tetti=RR.Tetti(chiamate=4), esecutore=f, dimensione_pezzo=3)
    assert f.chiamate == [["g1_T1", "g2_T1", "g3_T1"]] and r["eseguiti"] == 3
    assert "tetto chiamate" in r["fermato"]
    assert not (tmp_path / "PAUSA.json").exists()  # il tetto non e' un errore di quota


def test_tetto_sol_e_tetto_token(tmp_path):
    sol = [
        _compito("g1_J", "giudica", "openai-codex/gpt-6.2-sol"),
        _compito("g2_J", "giudica2", "openai-codex/gpt-6.2-sol"),
    ]
    r = _esegui(
        sol, tmp_path, tetti=RR.Tetti(chiamate_sol=1), esecutore=Finto(), dimensione_pezzo=100
    )
    assert "Sol" in r["fermato"] and r["eseguiti"] == 0
    r = _esegui(
        [_compito("g1_T1", "x" * 7000)],
        tmp_path / "b",
        tetti=RR.Tetti(token=1000),
        esecutore=Finto(),
    )
    assert "tetto token" in r["fermato"]


def test_messaggio_di_quota_ferma_scrive_la_pausa_e_non_va_in_cache(tmp_path):
    compiti = [_compito("g1_T1", "a"), _compito("g2_T1", "b"), _compito("g3_T1", "c")]
    f = Finto(uscite={"g2_T1": MSG_QUOTA})  # un messaggio di quota che torna con stato 'ok'
    r = _esegui(compiti, tmp_path, esecutore=f, dimensione_pezzo=1)
    assert (
        f.chiamate == [["g1_T1"], ["g2_T1"]]
        and "quota" in r["fermato"]
        and "g3_T1" not in r["risultati"]
    )
    pausa = json.loads((tmp_path / "PAUSA.json").read_text())
    assert pausa["minuti_al_reset"] == 87 and pausa["pezzo"] == 1
    assert (
        RR.Cache(tmp_path / "cache.jsonl").get(RR.chiave_cache(compiti[1]["model"], "low", "b"))
        is None
    )
    # ripresa solo manuale: finche' PAUSA.json c'e', non parte nulla
    f2 = Finto()
    r2 = _esegui([_compito("g9_T1", "nuovo")], tmp_path, esecutore=f2)
    assert f2.chiamate == [] and "ripresa solo manuale" in r2["fermato"]
    (tmp_path / "PAUSA.json").unlink()
    assert _esegui([_compito("g9_T1", "nuovo")], tmp_path, esecutore=f2)["eseguiti"] == 1


def test_interruttore_sul_tasso_di_fallimento(tmp_path):
    compiti = [_compito(f"g{i}_T1", f"p{i}") for i in range(1, 13)]
    stati = {f"g{i}_T1": "failed" for i in range(1, 5)}  # 4 su 12 = 33% > 20%
    r = _esegui(
        compiti, tmp_path, esecutore=Finto(stati=stati), dimensione_pezzo=100, valida=_json_ok
    )
    assert "tasso" in r["fermato"] and (tmp_path / "PAUSA.json").exists()
    # i fallimenti non finiscono in cache
    c = RR.Cache(tmp_path / "cache.jsonl")
    assert c.get(RR.chiave_cache(compiti[0]["model"], "low", "p1")) is None and len(c) == 8


def _riga(ts, stato="ok", valida=True):
    return {"ts": ts, "id": "x", "modello": "m", "stato": stato, "valida": valida}


def _registro_con(tmp_path, righe):
    reg = RR.Registro(tmp_path / "registro.jsonl")
    for r in righe:
        reg.aggiungi(r)
    return reg


def test_interruttore_dopo_ignora_i_fallimenti_precedenti_alla_ripresa(tmp_path):
    vecchi = [_riga(f"2026-11-24T10:00:{i:02d}+00:00", stato="failed") for i in range(12)]
    nuovi_ok = [_riga(f"2026-11-25T10:00:{i:02d}+00:00") for i in range(12)]
    reg = _registro_con(tmp_path, vecchi + nuovi_ok)
    # senza `dopo` (vecchio comportamento): 12 cattivi su 24 = 50% > 20%, scatta
    assert "tasso" in RR.interruttore({}, reg, None)[0]
    assert "tasso" in RR.interruttore({}, reg, None, dopo=None)[0]
    # con `dopo` = avvio del run: i fallimenti di prima non contano
    assert RR.interruttore({}, reg, None, dopo="2026-11-25T00:00:00+00:00") is None

    # i fallimenti nuovi (>20% degli ultimi 50) scattano anche con `dopo`
    nuovi = [_riga(f"2026-11-25T11:00:{i:02d}+00:00", stato="failed" if i < 4 else "ok") for i in range(12)]
    reg2 = RR.Registro(tmp_path / "registro2.jsonl")
    for r in vecchi + nuovi:
        reg2.aggiungi(r)
    scatto = RR.interruttore({}, reg2, None, dopo="2026-11-25T00:00:00+00:00")
    assert scatto and "4/12" in scatto[0]
    # anche le uscite non valide dopo `dopo` contano
    reg3 = RR.Registro(tmp_path / "registro3.jsonl")
    for r in vecchi + [_riga(f"2026-11-25T11:00:{i:02d}+00:00", valida=i >= 3) for i in range(10)]:
        reg3.aggiungi(r)
    assert "non validi" in RR.interruttore({}, reg3, None, dopo="2026-11-25T00:00:00+00:00")[0]
    # meno di 10 righe nuove: il tasso non si valuta
    reg4 = RR.Registro(tmp_path / "registro4.jsonl")
    for r in vecchi + [_riga(f"2026-11-25T11:00:{i:02d}+00:00", stato="failed") for i in range(9)]:
        reg4.aggiungi(r)
    assert RR.interruttore({}, reg4, None, dopo="2026-11-25T00:00:00+00:00") is None


def test_interruttore_quota_scatta_comunque_anche_con_dopo(tmp_path):
    reg = _registro_con(tmp_path, [])
    risultati = {"g1_T1": {"status": "ok", "output": MSG_QUOTA, "error": None}}
    scatto = RR.interruttore(risultati, reg, None, dopo="2099-01-01T00:00:00+00:00")
    assert scatto and "quota" in scatto[0] and scatto[1] == 87


def test_esegui_compiti_non_riscatta_per_i_fallimenti_di_prima_della_pausa(tmp_path):
    # registro di un run precedente: 12 fallimenti, poi PAUSA.json rimosso a mano
    reg = RR.Registro(tmp_path / "registro.jsonl")
    for i in range(12):
        reg.aggiungi(_riga(f"2000-01-01T00:00:{i:02d}+00:00", stato="failed"))
    compiti = [_compito(f"g{i}_T1", f"p{i}") for i in range(1, 11)]
    r = _esegui(compiti, tmp_path, esecutore=Finto(), dimensione_pezzo=100, valida=_json_ok)
    assert r["fermato"] is None and r["eseguiti"] == 10 and not (tmp_path / "PAUSA.json").exists()


def test_uscite_non_interpretabili_contano_come_cattive(tmp_path):
    compiti = [_compito(f"g{i}_T1", f"p{i}") for i in range(1, 11)]
    uscite = {f"g{i}_T1": "testo libero, non json" for i in range(1, 4)}  # 3/10 = 30%
    r = _esegui(
        compiti, tmp_path, esecutore=Finto(uscite=uscite), dimensione_pezzo=100, valida=_json_ok
    )
    assert "non validi" in r["fermato"]


def test_file_stop_e_strata_attivo(tmp_path, monkeypatch):
    (tmp_path / "STOP").write_text("")
    f = Finto()
    r = _esegui([_compito("g1_T1")], tmp_path, esecutore=f)
    assert "STOP" in r["fermato"] and f.chiamate == []
    (tmp_path / "STOP").unlink()

    from ar import gpu_guard

    def occupata(chi="job GPU"):
        raise gpu_guard.GpuOccupata("Strata e' attivo")

    monkeypatch.setattr(gpu_guard, "rifiuta_se_strata", occupata)
    r = RR.esegui_compiti(
        [_compito("g1_T1")], tmp_path, RR.Tetti(), esecutore=f, log=lambda m: None
    )
    assert "Strata attivo" in r["fermato"] and f.chiamate == []


def test_tetti_si_salvano_e_si_rileggono(tmp_path):
    t = RR.Tetti(chiamate=10, token=5, chiamate_sol=2, chiamate_ora=7)
    t.salva(tmp_path / "budget.json")
    assert RR.Tetti.da_file(tmp_path / "budget.json") == t


@pytest.mark.parametrize("quanti", [1, 5])
def test_pezzi_di_un_run_scrivono_lo_stato(tmp_path, quanti):
    _esegui([_compito(f"g{i}_T1", f"p{i}") for i in range(1, quanti + 1)], tmp_path)
    stato = json.loads((tmp_path / "stato.json").read_text())
    assert (
        stato["chiamate"] == quanti
        and stato["token"] == 100 * quanti
        and stato["interruttore"] is None
    )


# ------------------------------------------------------------------------------ livelli nel registro


def _righe_registro(lavoro):
    return [json.loads(x) for x in (lavoro / "registro.jsonl").read_text().splitlines()]


def test_il_registro_porta_il_campo_livelli_default_r1(tmp_path):
    _esegui([_compito("g1_T1", "a")], tmp_path)
    _esegui([_compito("g2_T1", "b")], tmp_path, livelli="r1t")
    righe = _righe_registro(tmp_path)
    assert [(r["id"], r["livelli"]) for r in righe] == [("g1_T1", "r1"), ("g2_T1", "r1t")]


def test_totali_filtrati_per_livello_e_righe_vecchie_senza_campo_sono_r1(tmp_path):
    reg = RR.Registro(tmp_path / "registro.jsonl")
    base = {"t": 9e12, "stato": "ok", "token": 10, "modello": "openai-codex/gpt-6-luna"}
    reg.aggiungi({**base, "id": "g1_T1"})  # riga vecchia: nessun campo livelli
    reg.aggiungi({**base, "id": "g2_T1", "livelli": "r1"})
    reg.aggiungi({**base, "id": "g3_T3a", "livelli": "r1t", "token": 40})
    reg.aggiungi({**base, "id": "g4_J", "livelli": "r1t", "modello": "openai-codex/gpt-6.2-sol"})
    assert reg.totali() == {"chiamate": 4, "token": 70, "chiamate_sol": 1}  # condiviso: tutti
    assert reg.totali(livelli="r1") == {"chiamate": 2, "token": 20, "chiamate_sol": 0}
    assert reg.totali(livelli="r1t") == {"chiamate": 2, "token": 50, "chiamate_sol": 1}
    assert reg.totali(ultima_ora=True, livelli="r1t")["chiamate"] == 2


def test_i_tetti_restano_condivisi_fra_le_varianti(tmp_path):
    # due chiamate gia' fatte da r1: il tetto di 3 chiamate vale anche per r1t (un solo conteggio)
    _esegui([_compito("g1_T1", "a"), _compito("g2_T1", "b")], tmp_path)
    r = _esegui(
        [_compito("g3_T1", "c"), _compito("g4_T1", "d")],
        tmp_path,
        tetti=RR.Tetti(chiamate=3),
        livelli="r1t",
    )
    assert r["eseguiti"] == 0 and "tetto chiamate" in r["fermato"]
