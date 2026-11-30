# ruff: noqa: E501, F811
"""Prompt ``p5s2`` (fetta interna, correzione dopo il pilota 1; docs/13 §4/§7): testi, filtro deittico, tabella con intestazione,
esclusione di finestre di un altro run, minimo per forma e copertura dei documenti. Tutto offline, risposte finte.

``p5s`` resta riproducibile: hash dei 12 messaggi calcolati prima di p5s2 e ricostruzione byte per byte del pilota 1.
Fixture e aiuti sono quelli di ``test_synth_p5s.py``.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from ar.data import p5s_prompt as P5
from ar.data import synth
from ar.data import synth_v2 as V2
from test_synth_p5s import (  # noqa: F401  (le fixture si riusano importandole)
    BRANO_EN,
    BRANO_IT,
    CIT_EN,
    CIT_IT,
    EN_DEV,
    IT_DEV,
    META,
    Finto5,
    _args5,
    _m,
    _quadrigrammi,
    _scrivi,
    _sha,
    corpo,
    runner,
    vv,
)

RADICE = Path(__file__).resolve().parents[1]
FORME_PROVA = ("--forme", "breve,richiesta,preambolo,lunga,coppia", "--max-finestre", "6", "--quote", "breve=2,richiesta=1,preambolo=1,lunga=1,coppia=1")

HASH_P5S = {  # messaggi p5s (json con sort_keys, prompt intero): calcolati PRIMA di introdurre p5s2 (runs/.../_base_hash_p5s.py)
    "breve/it": ("3e6fe76187bb900d44c22e7bcb2e95cfc8cd15281b8f3637f2146c1d1358455e", "8784689cf88d6ba2d465db06bc163482b416f50a039d144fcb343456f9a937e5"),
    "breve/en": ("99e0e9da5d0cbb6d76d81b16a1dc73349bdf63b249207c2c542bfd5c0d255a57", "12ff6ac8205b19356222c80c1fda74597c7325cbb61e27689b85e834818c3c4e"),
    "richiesta/it": ("d14822f406b20c86dcb38f77d90f6e3aeaad9042bb8f0c34fc6554e050425896", "daade9b157f3c2279ffa9c5e7efd7dc7bcec057a7da7dc738de78dc89fdde213"),
    "richiesta/en": ("792434c17f12ec5cd741802760d4bae6a1d7d0879aa12d5627c8f8a1b301c374", "8604cb974e00552d8be4691220f19cb775f27ec38d6b7486128a83a032d4a89c"),
    "preambolo/it": ("3bffc2c9b6185c87a43ffbaa6de1269c84118ba95ea73bb7b8662bc6b1ed1b92", "c1eb07fd3a73e0a44421616da2d9213028cd6b947308ba9ba80a36db42594cb3"),
    "preambolo/en": ("42840e6f2ed08732b92517d7e36005d91423e88452dff192b9dc5460bb46dba7", "a24652788a203494dc15d318fd9beb36d79ec7fdd82f2df16cd0441233ca214e"),
    "lunga/it": ("56519d95d99e0f2ab900ee12e77616ac38e94c02a5224c81a59642b9c3c9dbdb", "0b388049f41cf95a4c5d33f4e1ecb4cd672de2d73ff370e4e2d52e9ccceaf10e"),
    "lunga/en": ("9f0581841c39546b135dcaf5f283f4eca6b73c324fabf4e553cb406ec06f87dc", "2eb741cd7ed40e73b5d7fdff6eb8cc59cb845d5fae6dcf4c540b842bdfdb9f41"),
    "tabella/it": ("0e375fda2eff2408358de6c623d716cb662ced149b19fcfd477bbba8ec86c9d2", "822a8b560501d9f4aacd70b994146ede54da195420d205a4029d02bfb06c7e40"),
    "tabella/en": ("b550a6f3174ab37499e1f9f3b72ee7b0bb1a30c27e31b561f635f21a0838c22f", "15a83f34471993752b9de1b8860d85268aed595cb5bec4ecb3d4d796489c788b"),
    "coppia/it": ("593088af3a1fbaee7fd369f926bd107de32140c2f135cf3763953bda867af1ae", "090b84a65647d9b1ab6df452f4486468ecdb8da871bd8fb8e52c9b3ec071c564"),
    "coppia/en": ("3accb8e64b73d06eed765d7e1bd5e24e2886ab827e2ccac0a34b21a2553dd9b5", "e68b38775bb971a1d62b4ca80a856ecc0e723cab90ccb32687acae919b04722a"),
}  # fmt: skip
INTESTAZIONE_PROVA = "Voce 2023 2022"


@pytest.mark.parametrize("chiave", sorted(HASH_P5S))
def test_p5s_byte_per_byte_come_prima_di_p5s2(chiave):
    forma, lg = chiave.split("/")
    kw = {"tipo_documento": "scheda_tecnica_manuale", "passaggi": [("", "Testo del brano.")], "contesto": ["Capitolo 2", "Sezione 4"]}
    tipo = V2.TIPO_DI_FORMA[forma]
    msg = V2.messaggi_p4(tipo, lg, 3, prompt="p5s", forma=forma, meta=META, **kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_P5S[chiave][0]
    assert _sha(V2.prompt_p4(tipo, lg, 3, prompt="p5s", forma=forma, meta=META, **kw)) == HASH_P5S[chiave][1]
    # un'intestazione data a p5s non cambia nulla (p5s non la porta)
    assert V2.messaggi_p4(tipo, lg, 3, prompt="p5s", forma=forma, meta=META, intestazione=INTESTAZIONE_PROVA, **kw) == msg


def _msg2(forma: str, lingua: str, brano: str = "Testo.", intestazione: str | None = INTESTAZIONE_PROVA) -> list[dict]:
    return V2.messaggi_p4(
        V2.TIPO_DI_FORMA[forma], lingua, 3, tipo_documento="x", passaggi=[("", brano)], prompt="p5s2", forma=forma, meta=META, intestazione=intestazione
    )


def _sistema2(forma: str, lingua: str) -> str:
    return _msg2(forma, lingua)[0]["content"]


def test_p5s2_e_una_versione_a_parte_e_p5s_p4_p4t_non_la_conoscono():
    assert V2.PROMPT_SLICE2 == "p5s2" and V2.PROMPT_FETTA == ("p5s", "p5s2") and "p5s2" in V2.PROMPT_AMMESSI
    assert "p5s2" not in V2.PROMPT_SENZA_FORME
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p5s2")  # p5s2 vuole una forma
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p4", forma="breve")
    with pytest.raises(ValueError):
        P5.modello_sistema("breve", "it", "p5s3")
    assert P5.modello_sistema("breve", "it") == P5.modello_sistema("breve", "it", "p5s")  # default invariato
    for forma in V2.FORME:
        for lg in ("it", "en"):
            assert P5.modello_sistema(forma, lg, "p5s2") != P5.modello_sistema(forma, lg, "p5s")


@pytest.mark.parametrize("forma", V2.FORME)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_prompt_p5s2_senza_segnaposto_ne_traduzione_ne_esterni(forma, lingua):
    s = _sistema2(forma, lingua)
    assert not re.findall(r"\{(?:n|minc|maxc|pmin|pmax|altra_lingua)\}", s)
    assert "domanda_alt" not in s and "tradott" not in s.lower() and "translated" not in s
    for vietato in ("LegalBench", "CUAD", "QASPER", "FinanceBench"):
        assert vietato not in s
    assert ("italiano" in s) == (lingua == "it") and ("(English)" in s) == (lingua == "en")


@pytest.mark.parametrize("forma", V2.FORME)
def test_prompt_p5s2_correzioni_comuni_in_italiano(forma):
    """Citazione a righe consecutive, avviso sull'estrazione, niente «indicato/nominato/citato/menzionato» senza descrizione."""
    s = _sistema2(forma, "it")
    assert "estrazione automatica" in s and "saltare" in s and '{"domande": []}' in s
    assert "CONSECUTIVE" in s or forma == "tabella" and "consecutive" in s
    for parola in ("indicat", "nominat", "citat", "menzionat"):
        assert parola in s


@pytest.mark.parametrize("forma", V2.FORME)
def test_prompt_p5s2_correzioni_comuni_in_inglese(forma):
    s = _sistema2(forma, "en")
    assert "automatic extraction" in s and "shuffled" in s and "skip" in s and '{"domande": []}' in s
    assert "CONSECUTIVE" in s or forma == "tabella" and "consecutive" in s
    for parola in ("named", "mentioned", "indicated", "cited"):
        assert parola in s


@pytest.mark.parametrize("lingua", ["it", "en"])
def test_prompt_p5s2_preambolo_almeno_45_parole_e_prosa_per_le_forme_non_tabella(lingua):
    pre = _sistema2("preambolo", lingua)
    assert "45" in pre and "55-75" in pre and "30" in pre and ("conta le parole" in pre or "count the words" in pre)
    assert "90" in pre
    assert V2.SPEC_FORME["preambolo"]["parole"] == (40, 90)  # il filtro e la specifica non cambiano
    for forma in ("breve", "richiesta", "preambolo", "coppia"):
        s = _sistema2(forma, lingua)
        assert ("prosa" in s and "riga di tabella" in s) if lingua == "it" else ("prose" in s and "table row" in s)
    assert "prosa" not in _sistema2("tabella", "it") and "prosa" not in _sistema2("lunga", "it")


@pytest.mark.parametrize("lingua", ["it", "en"])
def test_prompt_p5s2_tabella_dice_dell_intestazione_e_la_porta_nel_messaggio_utente(lingua):
    s = _sistema2("tabella", lingua)
    assert ("INTESTAZIONE DI COLONNA" in s) if lingua == "it" else ("COLUMN HEADER" in s)
    assert ("non è il nome del documento" in s) if lingua == "it" else ("not the name of the document" in s)
    user = _msg2("tabella", lingua, brano="Riga 1 100 200")[1]["content"]
    assert f"\n{INTESTAZIONE_PROVA}\n" in user and "INTESTAZIONE DI COLONNA DELLA TABELLA" in user
    assert user.index(INTESTAZIONE_PROVA) < user.index("--- BRANO / PASSAGE ---") and "Riga 1 100 200" in user
    # le altre forme non portano l'intestazione; p5s2 tabella senza intestazione e' un errore
    assert INTESTAZIONE_PROVA not in _msg2("breve", lingua)[1]["content"]
    with pytest.raises(ValueError, match="intestazione"):
        _msg2("tabella", lingua, intestazione=None)
    with pytest.raises(ValueError, match="intestazione"):
        _msg2("tabella", lingua, intestazione="   ")
    assert "Acmeitalia" not in user  # emittente e titolo restano solo nella coppia


@pytest.mark.parametrize("forma", V2.FORME)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_p5s2_parole_diverse_da_p4_e_p4t(forma, lingua):
    p5 = _quadrigrammi(_sistema2(forma, lingua))
    tipo = V2.TIPO_DI_FORMA[forma]
    for prompt in ("p4", "p4t"):
        altro = _quadrigrammi(V2.messaggi_p4(tipo, lingua, 3, tipo_documento="x", passaggi=[("", "t")], prompt=prompt)[0]["content"])
        assert len(p5 & altro) / len(p5) < 0.12, (forma, lingua, prompt)


@pytest.mark.parametrize("forma", V2.FORME)
def test_prompt_p5s2_porta_i_parametri_della_forma(forma):
    spec = V2.SPEC_FORME[forma]
    s = _sistema2(forma, "it")
    lo, hi = spec["parole"]
    assert f"{lo}-{hi} parole" in s or f"{lo} a {hi} parole" in s or (forma == "preambolo" and f"{hi} al più" in s)
    assert f"da {spec['citazione'][0]} a {spec['citazione'][1]} caratteri" in s or forma == "lunga"


# ------------------------------------------------------------------------------- deittici (solo p5s2)

DEITTICI = [
    "How many plant-based treatment facilities are operated by the two named utilities, and what roles do they serve?",
    "Quale quota degli stabilimenti di produzione del cemento aveva ottenuto la certificazione ambientale indicata?",
    "Quali sono le due società nominate nel contratto?",
    "What is the maximum current specified?",
    "Che ruolo hanno i suddetti servizi?",
    "Which of the two mentioned companies reduced emissions?",
    "Quale dei due enti citati ha sede a Milano?",
]
LECITE = [
    "What current is specified for the safety input?",
    "Quale tensione è indicata per l'ingresso di sicurezza?",
    "Which two utilities supply the plant?",
    "Quante sono le due società controllate dal gruppo?",
    "What is the voltage specified for the latch release input?",
    "Quale limite prevede la certificazione indicata dal Regolamento UE 2019/2088?",
    "Which body issues the standard named ISO 9001?",
    "Quale è la tensione che viene indicata per il modulo?",
    "Which value is stated in the datasheet for the current?",
    "What does the manufacturer mention about the cooling system?",
    "Quale ente è stato nominato presidente del comitato?",
    "Which pay elements apply to the named executive officers?",
    "Quali cariche compongono il comitato etico nominato nel 2019?",
    "What share of members holds digital skills according to the skills matrix mentioned in the Q4 2025 update?",
]


@pytest.mark.parametrize("dom", DEITTICI)
def test_deittico_p5s2_trova_i_rimandi(dom):
    assert V2.rimando_deittico_p5s2(dom)


@pytest.mark.parametrize("dom", LECITE)
def test_deittico_p5s2_lascia_passare_le_domande_lecite(dom):
    assert V2.rimando_deittico_p5s2(dom) is None


def test_deittico_scatta_solo_con_p5s2_e_come_motivo_a_parte():
    dom = "How many treatment facilities are operated by the two named utilities in the plant network overall?"
    p5 = _m("breve", dom, CIT_EN, lingua="en", brano=BRANO_EN)
    p52 = V2.motivi_di_scarto_p4(dom, [CIT_EN], "en", tipo="puntuale", forma="breve", meta=META, brano=BRANO_EN, spans=None, prompt="p5s2")
    assert "rimando_deittico" not in p5 and "rimando_deittico" in p52
    assert [x for x in p52 if x != "rimando_deittico"] == p5  # nient'altro cambia
    # l'apertura ammessa non esenta: «le due società nominate» resta un rimando anche dopo «Trova il passaggio che»
    ric = "Trova il passaggio che indica le due società nominate dal contratto di fornitura"
    assert "rimando_deittico" in V2.motivi_di_scarto_p4(ric, [CIT_IT], "it", tipo="puntuale", forma="richiesta", meta=META, brano=BRANO_IT, spans=None, prompt="p5s2")
    # p4 e p4t (senza forma) non hanno il filtro, qualunque cosa sia passata come prompt
    kw = {"tipo": "puntuale", "meta": META, "brano": BRANO_IT, "spans": None, "domanda_alt": "x"}
    assert V2.motivi_di_scarto_p4(DEITTICI[1], [CIT_IT], "it", **kw) == V2.motivi_di_scarto_p4(DEITTICI[1], [CIT_IT], "it", prompt="p5s2", **kw)


# ------------------------------------------------------------------------ tabella con intestazione (p5s2)

HEADER = "Voce 2023 2022"


def _doc_tabella(righe_nel: int = 4, righe_senza_header: int = 0):
    """Documento finto: una finestra con `righe_nel` righe di una tabella (intestazione «Voce 2023 2022»), prosa attorno."""
    prosa = "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto di fornitura.\n" * 2
    testo = prosa + HEADER + "\n"
    h = (len(prosa), len(prosa) + len(HEADER))
    righe, ints = [], {}
    for i in range(righe_nel):
        riga = f"Ricavi voce {i} {100 + i} {90 + i}"
        a = len(testo)
        testo += riga + "\n"
        righe.append((a, a + len(riga)))
        ints[(a, a + len(riga))] = h
    for i in range(righe_senza_header):
        riga = f"Altro dato {i} 5 6"
        a = len(testo)
        testo += riga + "\n"
        righe.append((a, a + len(riga)))
    testo += prosa
    d = synth.DocumentoSintesi(doc_id="dtab", testo=testo, meta=dict(META), lingua="it", righe_tabella=righe, intestazioni=ints)
    return d, synth.Finestra("dtab", 0, len(testo), (3, 3)), h


def test_tabella_principale_vuole_righe_con_intestazione_nota_e_valida(runner):
    d, f, h = _doc_tabella(4)
    span, testo, n, frazione = runner.tabella_principale(d, f)
    assert span == h and testo == HEADER and n == 4 and 0.05 < frazione < 0.5
    d2, f2, _ = _doc_tabella(0, righe_senza_header=5)  # righe senza intestazione (tabella non riconosciuta): nessuna tabella
    assert runner.tabella_principale(d2, f2) is None
    d3, f3, _ = _doc_tabella(4, righe_senza_header=3)  # le righe senza intestazione non contano: restano le 4 della tabella
    assert runner.tabella_principale(d3, f3)[2] == 4
    d4, f4, _ = _doc_tabella(4)  # intestazione che non basta a leggere righe con due cifre (niente anni ne' unita')
    d4.testo = d4.testo.replace(HEADER, "Voce      ", 1)
    assert runner.tabella_principale(d4, f4) is None


def test_tabella_principale_scarta_intestazioni_lunghe_e_tabelle_di_prosa(runner):
    d, f, _ = _doc_tabella(5)
    assert runner.tabella_principale(d, f) is not None
    # intestazione piu' lunga di INTESTAZIONE_MAX_CARATTERI (di solito e' prosa: la prima riga di una «tabella» di testo)
    d2, f2, h2 = _doc_tabella(5)
    d2.intestazioni = {r: (h2[0], h2[0] + runner.INTESTAZIONE_MAX_CARATTERI + 1) for r in d2.righe_tabella}
    d2.testo = d2.testo[: h2[0]] + "Voce 2023 2022 " + "y" * runner.INTESTAZIONE_MAX_CARATTERI + d2.testo[h2[0] + runner.INTESTAZIONE_MAX_CARATTERI + 1 :]
    assert runner.tabella_principale(d2, f2) is None
    # piu' del 40% delle righe valide senza una cifra: tabella di prosa, non vale (con 3 righe su 5 con cifre vale: 60%)
    d3, f3, _ = _doc_tabella(5)
    senza = [d3.righe_tabella[i] for i in (3, 4)]
    for a, b in senza:
        d3.testo = d3.testo[:a] + re.sub(r"\d", "x", d3.testo[a:b]) + d3.testo[b:]
    assert runner.tabella_principale(d3, f3)[2] == 5
    a, b = d3.righe_tabella[2]
    d3.testo = d3.testo[:a] + re.sub(r"\d", "x", d3.testo[a:b]) + d3.testo[b:]
    assert runner.tabella_principale(d3, f3) is None


def test_pool_p5s2_assegna_tabella_solo_alle_finestre_con_tre_righe_valide(corpo, runner, monkeypatch):
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    p3 = d.testo.index("[[pagina 3]]")
    riga3 = d.testo.index("Il parametro P3")
    righe = [(riga3 + 100 * i, riga3 + 100 * i + 90) for i in range(4)]  # 360 caratteri su ~1100 della finestra
    ints = {r: (p3 + 1, p3 + 15) for r in righe}
    monkeypatch.setattr(runner.G, "completa_tabelle", lambda x: (setattr(x, "righe_tabella", list(righe)), setattr(x, "intestazioni", dict(ints))))
    monkeypatch.setattr(runner, "_intestazione", lambda dd, span: ints.get(tuple(span)))
    monkeypatch.setattr(runner.synth, "valuta_intestazione", lambda ht, r: [])
    monkeypatch.setattr(runner, "TABELLA_CIFRE_MIN", 0.0)  # le righe finte sono testo senza cifre: la regola delle cifre ha il suo test
    _, cand_v1, _ = runner.pool_documento(d, 400, [])
    c2, cand_v2, _ = runner.pool_documento(d, 400, [], p5s2=True)
    assert len(cand_v1["tabella"]) == 1  # p5s: basta una riga che tocca la finestra (invariato)
    assert len(cand_v2["tabella"]) == 1 and c2["dettagli"][cand_v2["tabella"][0].start]["tabella"][2] == 4
    assert set(c2["dettagli"]) == {f.start for f in cand_v2["breve"]}
    ints2 = {righe[0]: (p3 + 1, p3 + 15)}  # una sola riga con intestazione: non e' piu' una finestra tabella
    monkeypatch.setattr(runner, "_intestazione", lambda dd, span: ints2.get(tuple(span)))
    assert runner.pool_documento(d, 400, [], p5s2=True)[1]["tabella"] == []


def test_valuta_p5s_tabella_p5s2_vuole_la_riga_sotto_l_intestazione_data(runner):
    d, f, h = _doc_tabella(4)
    riga = d.testo[d.righe_tabella[1][0] : d.righe_tabella[1][1]]
    v = runner.Voce("tabella", d, [f], False, "tabella")
    v.header_span, v.header_testo = h, HEADER
    c = {"domanda": "Quanto valevano i ricavi della voce 1 nel 2023 secondo la colonna dei valori correnti?", "domanda_alt": None, "citazioni": [riga]}
    recs, scarti = runner._valuta_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert len(recs) == 1 and not scarti and recs[0]["prompt"] == "p5s2" and recs[0]["header_text"] == HEADER
    assert recs[0]["answer_char_spans"][1] == list(h)
    v.header_span = (0, 5)  # intestazione data diversa da quella della riga: scarto con motivo dedicato (solo p5s2)
    recs, scarti = runner._valuta_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert not recs and "tabella_diversa_da_quella_indicata" in scarti[0]["motivi"]
    recs, _ = runner._valuta_p5s(v, c, "r", "dev", set(), "sviluppo", "p5s")  # noqa: SLF001
    assert len(recs) == 1 and recs[0]["prompt"] == "p5s"  # p5s non controlla
    d0, f0, _ = _doc_tabella(0, righe_senza_header=3)  # riga senza intestazione: «intestazione_mancante», come prima
    v0 = runner.Voce("tabella", d0, [f0], False, "tabella")
    riga0 = d0.testo[d0.righe_tabella[0][0] : d0.righe_tabella[0][1]]
    _, sc0 = runner._valuta_p5s(v0, {**c, "citazioni": [riga0]}, "r", "dev", set(), "sviluppo", "p5s2")  # noqa: SLF001
    assert "intestazione_mancante" in sc0[0]["motivi"]


def test_prepara_prompt_p5s2_tabella_porta_l_intestazione_e_p5s_no(corpo, runner):
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    f = synth.finestre_documento(d.doc_id, d.testo, token_finestra=400)[0]
    v = runner.Voce("tabella", d, [f], False, "tabella")
    v.header_span, v.header_testo = (0, 10), "Voce 2023 2022"
    runner.prepara_prompt(v, 1, "p5s2")
    assert "TABLE COLUMN HEADER" in v.prompt and "\nVoce 2023 2022\n" in v.prompt
    runner.prepara_prompt(v, 1, "p5s")
    assert "TABLE COLUMN HEADER" not in v.prompt and "Voce 2023 2022" not in v.prompt
    v.header_testo = None
    with pytest.raises(ValueError, match="intestazione"):
        runner.prepara_prompt(v, 1, "p5s2")


# --------------------------------------------------------------------- finestre di un altro run (p5s2)


def _tentativi(radice: Path, nome: str, wid: list[str]) -> Path:
    cart = radice / f"fetta-sviluppo-p5s-luna-{nome}"
    cart.mkdir(parents=True)
    _scrivi(cart / f"fetta-sviluppo-p5s-luna-{nome}.tentativi.jsonl", [{"wid": w, "forma": "breve"} for w in wid])
    return cart


def test_finestre_di_run_legge_i_wid_per_nome_cartella_o_file(runner, tmp_path):
    cart = _tentativi(tmp_path, "pilota1", [f"{IT_DEV}-100-200-brv_G", f"{IT_DEV}-300-400-tbl_G", f"{EN_DEV}-0-50-cop_G"])
    esc, fonti = runner.finestre_di_run(["pilota1"], "sviluppo", tmp_path)
    assert esc == {IT_DEV: [(100, 200), (300, 400)], EN_DEV: [(0, 50)]} and fonti[0]["finestre"] == 3
    assert runner.finestre_di_run([str(cart)], "sviluppo", tmp_path)[0] == esc
    assert runner.finestre_di_run([str(next(cart.glob("*.tentativi.jsonl")))], "sviluppo", tmp_path)[0] == esc
    with pytest.raises(FileNotFoundError):
        runner.finestre_di_run(["inesistente"], "sviluppo", tmp_path)
    _scrivi(tmp_path / "x.tentativi.jsonl", [{"wid": "senza-formato"}])
    with pytest.raises(ValueError):
        runner.finestre_di_run([str(tmp_path / "x.tentativi.jsonl")], "sviluppo", tmp_path)
    assert runner.impronta_finestre_escluse(esc) == runner.impronta_finestre_escluse({EN_DEV: [(0, 50)], IT_DEV: [(300, 400), (100, 200)]})
    assert runner.impronta_finestre_escluse(esc) != runner.impronta_finestre_escluse({IT_DEV: [(100, 200)]})


def test_pool_esclude_le_finestre_del_run_anche_di_un_carattere_e_le_conta_a_parte(corpo, runner):
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    fins = synth.finestre_documento(d.doc_id, d.testo, token_finestra=400)
    c0, _, lib0 = runner.pool_documento(d, 400, [], p5s2=True)
    f1, f2 = fins[1], fins[2]
    # f1 toccata dal run per un solo carattere; f2 toccata sia dall'oro sia dal run (conta come oro, non due volte)
    c, cand, lib = runner.pool_documento(d, 400, [(f2.start, f2.start + 1)], p5s2=True, finestre_run=[(f1.end - 1, f1.end + 5), (f2.start, f2.end)])
    assert c["escluse_oro"] == 1 and c["escluse_run"] == 1
    assert len(cand["breve"]) == len(fins) and len(lib["breve"]) == len(fins) - 2
    assert f1.start not in {x.start for x in lib["breve"]} and f2.start not in {x.start for x in lib["lunga"]}
    assert "escluse_run" not in runner.pool_documento(d, 400, [])[0]  # p5s: nessun conteggio nuovo
    assert c0["escluse_run"] == 0 and len(lib0["breve"]) == len(fins)


# ---------------------------------------------------------------------------- minimo e copertura (p5s2)


def test_ripartisci_con_minimo_tiene_il_totale_e_il_surplus_paga(runner):
    pesi = {"breve": 25, "richiesta": 15, "preambolo": 20, "lunga": 15, "tabella": 15, "coppia": 10}
    ok = runner.ripartisci_con_minimo(200, pesi, 20, dict.fromkeys(pesi, 500))
    assert ok == runner.ripartisci(200, pesi) and min(ok.values()) == 20 and sum(ok.values()) == 200
    r = runner.ripartisci_con_minimo(150, pesi, 20, dict.fromkeys(pesi, 500))
    assert sum(r.values()) == 150 and min(r.values()) >= 20 and r["coppia"] == 20 and r["breve"] <= 38
    r2 = runner.ripartisci_con_minimo(120, pesi, 20, {**dict.fromkeys(pesi, 500), "tabella": 5})  # con meno libere del minimo: il pavimento e' quel che c'e'
    assert sum(r2.values()) == 120 and r2["coppia"] >= 20 and r2["tabella"] >= 5
    assert runner.ripartisci_con_minimo(150, pesi, 0, dict.fromkeys(pesi, 1)) == runner.ripartisci(150, pesi)
    with pytest.raises(ValueError):
        runner.ripartisci_con_minimo(50, pesi, 20, dict.fromkeys(pesi, 500))


def _liberi(spec: dict[str, dict[str, int]]) -> dict[str, dict[str, list]]:
    """`spec`: doc -> forma -> n finestre libere (finestre sintetiche da 100 caratteri)."""
    return {
        doc: {f: [synth.Finestra(doc, i * 100, i * 100 + 100, (1, 1)) for i in range(per_forma.get(f, 0))] for f in V2.FORME}
        for doc, per_forma in spec.items()
    }


def test_copertura_ogni_documento_con_finestre_compare_e_i_totali_tornano(runner):
    spec = {f"d{i}": dict.fromkeys(V2.FORME, 12 if i < 3 else 2) for i in range(10)}  # tre documenti ricchi, sette poveri
    richieste = {"breve": 10, "richiesta": 5, "preambolo": 6, "lunga": 5, "tabella": 5, "coppia": 4}
    sc = runner.assegna_a_copertura(list(V2.FORME), richieste, _liberi(spec), 0, {})
    assert {f: len(x) for f, x in sc.items()} == richieste
    tutte = [(d, f.start) for x in sc.values() for d, f in x]
    assert len(tutte) == len(set(tutte)) == 35  # una finestra serve UNA sola forma
    assert {d for d, _ in tutte} == set(spec)  # tutti e 10 compaiono, anche se i 3 ricchi avrebbero bastato
    assert len({d for d, _ in sc["tabella"]}) == 5 and len({d for d, _ in sc["coppia"]}) == 4  # ogni scelta va a un documento diverso
    assert runner.assegna_a_copertura(list(V2.FORME), richieste, _liberi(spec), 0, {}) == sc  # deterministico
    altro = runner.assegna_a_copertura(list(V2.FORME), richieste, _liberi(spec), 1, {})
    assert altro != sc and {f: len(x) for f, x in altro.items()} == richieste  # il seme cambia l'ordine, non i conteggi


def test_copertura_forme_che_finiscono_e_documenti_senza_finestre(runner):
    spec = {"a": {"tabella": 4, "breve": 8}, "b": {"breve": 4}, "c": {}}
    sc = runner.assegna_a_copertura(["breve", "tabella"], {"breve": 5, "tabella": 6}, _liberi(spec), 0, {})
    assert len(sc["tabella"]) == 4 and {d for d, _ in sc["tabella"]} == {"a"}  # finite le libere: ne da' meno, senza errori
    assert len(sc["breve"]) == 5 and sum(1 for d, _ in sc["breve"] if d == "b") == 4  # 'b' (0 finestre) per primo, poi 'a' (4 gia' prese dalla tabella)
    assert "c" not in {d for x in sc.values() for d, _ in x}


def test_copertura_preferisce_le_finestre_con_meno_tabella_nelle_forme_non_tabellari(runner):
    spec = {"a": dict.fromkeys(V2.FORME, 10)}
    frazioni = {("a", i * 100): (0.9 if i < 5 else 0.05) for i in range(10)}  # le prime 5 finestre sono quasi tutte tabella
    sc = runner.assegna_a_copertura(["breve"], {"breve": 5}, _liberi(spec), 0, frazioni)
    assert all(frazioni[(d, f.start)] <= 0.1 for d, f in sc["breve"])  # prosa per prime
    sc2 = runner.assegna_a_copertura(["breve"], {"breve": 8}, _liberi(spec), 0, frazioni)  # preferenza, non esclusione
    assert len(sc2["breve"]) == 8 and sum(1 for d, f in sc2["breve"] if frazioni[(d, f.start)] > 0.5) == 3


# ----------------------------------------------------------------------------- giro completo p5s2


def _args52(corpo, run, *extra, fetta="sviluppo", comando="esegui"):
    return [
        comando, "--prompt", "p5s2", "--fetta", fetta, "--run", run, "--out-root", str(corpo / "synth-v2"),
        "--token-finestra", "400", "--domande-per-finestra", "1", *extra,
    ]  # fmt: skip


def _cartella52(corpo, run, fetta="sviluppo"):
    return corpo / "synth-v2" / f"fetta-{fetta}-p5s2-luna-{run}"


def _pilota1_finto(corpo, runner, k=2):
    """Un run `pilota1` della fetta con le prime k finestre di IT_DEV (solo gli id dei tentativi)."""
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    fins = synth.finestre_documento(d.doc_id, d.testo, token_finestra=400)[:k]
    _tentativi(corpo / "synth-v2", "pilota1", [f"{IT_DEV}-{f.start}-{f.end}-brv_G" for f in fins])
    return fins


def test_esegui_p5s2_scrive_nella_cartella_p5s2_con_record_p5s2_e_non_riusa_il_pilota1(corpo, runner, vv):
    fins = _pilota1_finto(corpo, runner, k=2)
    f = Finto5()
    args = _args52(corpo, "pilota2", "--escludi-finestre-run", "pilota1", "--forme", "breve,richiesta", "--max-finestre", "4", "--min-per-forma", "1")
    assert runner.main(args, esecutore=f) == 0
    cart = _cartella52(corpo, "pilota2")
    assert cart.is_dir() and not (corpo / "synth-v2" / "fetta-sviluppo-p5s-luna-pilota2").exists()
    dom = synth._leggi_jsonl(cart / "fetta-sviluppo-p5s2-luna-pilota2.jsonl")  # noqa: SLF001
    assert dom and {q["prompt"] for q in dom} == {"p5s2"} and {q["fetta"] for q in dom} == {"sviluppo"}
    assert all("question_alt" not in q for q in dom)
    assert {tuple(q["finestra"]) for q in dom}.isdisjoint({(x.start, x.end) for x in fins})  # finestre diverse da quelle del pilota 1
    assert len(f.chiamate) == 4
    riep = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert riep["prompt"] == "p5s2" and riep["selezione"]["finestre"]["escluse_run"] == 2
    assert riep["selezione"]["finestre_run_escluse"]["finestre"] == 2 and "per_documento" in riep["selezione"]
    lock = json.loads((cart / "run.json").read_text("utf-8"))
    assert lock["prompt"] == "p5s2" and lock["min_per_forma"] == 1 and len(lock["escludi_finestre"]) == 64
    assert len(vv.leggi_domande([cart / "fetta-sviluppo-p5s2-luna-pilota2.jsonl"])) == len(dom)  # la validazione legge p5s2 come p5s


def test_p5s2_il_lock_blocca_minimo_e_finestre_escluse_e_p5s_non_li_ha(corpo, runner):
    _pilota1_finto(corpo, runner, k=2)
    base = ("--forme", "breve,richiesta", "--max-finestre", "2")
    assert runner.main(_args52(corpo, "l", *base, "--escludi-finestre-run", "pilota1"), esecutore=Finto5()) == 0
    assert runner.main(_args52(corpo, "l", *base, "--escludi-finestre-run", "pilota1"), esecutore=Finto5(fallisce=True)) == 0  # tutto in cache
    assert runner.main(_args52(corpo, "l", *base, "--escludi-finestre-run", "pilota1", "--min-per-forma", "1"), esecutore=Finto5(fallisce=True)) == 1
    assert runner.main(_args52(corpo, "l", *base), esecutore=Finto5(fallisce=True)) == 1  # senza finestre escluse: altra selezione
    a = runner.costruisci_parser().parse_args(["esegui", "--run", "z", "--prompt", "p5s", "--fetta", "sviluppo"])
    assert not set(runner.CHIAVI_P5S2) & set(runner.parametri_bloccati(a, ["puntuale"]))  # il lock di p5s e' quello del pilota 1


def test_opzioni_di_p5s2_rifiutate_con_gli_altri_prompt(corpo, runner, capsys):
    out = str(corpo / "synth-v2")
    for prompt in ("p5s", "p4", "p4t"):
        extra = ["--fetta", "sviluppo"] if prompt == "p5s" else []
        assert runner.main(["esegui", "--prompt", prompt, *extra, "--run", "x", "--out-root", out, "--min-per-forma", "5", "--dry-run"]) == 2
        assert runner.main(["esegui", "--prompt", prompt, *extra, "--run", "x", "--out-root", out, "--escludi-finestre-run", "pilota1", "--dry-run"]) == 2
    assert runner.main(_args52(corpo, "x", "--min-per-forma", "-1", "--dry-run")) == 2
    assert runner.main(["esegui", "--prompt", "p5s2", "--run", "x", "--out-root", out, "--dry-run"]) == 2  # p5s2 senza fetta
    capsys.readouterr()


def test_risoluzione_prompt_e_nome_run_p5s2(runner):
    for prompt in ("p5s2", "p5s"):
        a = runner.costruisci_parser().parse_args(["ricostruisci", "--run", "z", "--prompt", prompt, "--fetta", "sviluppo"])
        a.split = "dev"
        runner.risolvi_prompt(a)
        assert a.prompt == prompt and runner.nome_run(a) == f"fetta-sviluppo-{prompt}-luna-z"


def test_dry_run_p5s2_riporta_forme_documenti_escluse_e_senza_finestre(corpo, runner, capsys):
    _pilota1_finto(corpo, runner, k=2)
    f = Finto5(fallisce=True)
    args = _args52(corpo, "d", "--escludi-finestre-run", "pilota1", "--min-per-forma", "1", "--dry-run", "--forme", "breve,richiesta,coppia", "--max-finestre", "5")
    assert runner.main(args, esecutore=f) == 0
    out = capsys.readouterr().out
    assert f.chiamate == [] and not _cartella52(corpo, "d").exists()
    assert "prompt p5s2" in out and "ESCLUSE perche' del run da evitare (e non gia' dell'oro): 2" in out
    assert "copertura per documento" in out and IT_DEV[:10] in out and "documenti con almeno una finestra: 1 su 1" in out
    assert "brv" in out and "ric" in out and "cop" in out


def test_p5s_dry_run_non_stampa_le_cose_di_p5s2(corpo, runner, capsys):
    assert runner.main(_args5(corpo, "d", "--dry-run", *FORME_PROVA)) == 0
    out = capsys.readouterr().out
    assert "copertura per documento" not in out and "run da evitare" not in out and "prompt p5s" in out


# --------------------------------------------------------- regressione: p5s ricostruisce il pilota 1 identico

PILOTA1 = RADICE / "data" / "synth-v2" / "fetta-sviluppo-p5s-luna-pilota1"


@pytest.mark.skipif(not (PILOTA1 / "lavoro" / "cache.jsonl").is_file(), reason="dati del pilota 1 non presenti")
def test_p5s_ricostruisce_il_pilota1_byte_per_byte(runner, tmp_path):
    """Tutta la catena p5s (finestre, prompt, filtri) e' invariata: la cache del pilota 1 si rilegge senza mancanti."""
    radice = tmp_path / "synth-v2"
    shutil.copytree(PILOTA1, radice / PILOTA1.name)
    cod = runner.main(["ricostruisci", "--prompt", "p5s", "--fetta", "sviluppo", "--run", "pilota1", "--out-root", str(radice)])
    assert cod == 0
    for nome in ("fetta-sviluppo-p5s-luna-pilota1.jsonl", "fetta-sviluppo-p5s-luna-pilota1.tentativi.jsonl"):
        assert (radice / PILOTA1.name / nome).read_bytes() == (PILOTA1 / nome).read_bytes(), nome
    riep = json.loads((radice / PILOTA1.name / "riepilogo.json").read_text("utf-8"))
    assert riep["finestre_mancanti"] == 0 and riep["accettate"] == 171
