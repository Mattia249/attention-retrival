# ruff: noqa: E501
"""Prompt ``p5s`` (fetta interna, docs/13): forme, filtri, runner con ``--fetta`` e validazione. Tutto offline, risposte finte.

Include la regressione di ``p4`` e ``p4t``: gli hash SHA-256 sotto sono stati calcolati PRIMA di introdurre ``p5s``
(``runs/2026-11-27-fetta-pilota/_base_hash.py``) e i messaggi devono restare identici byte per byte.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from ar.data import p5s_prompt as P5
from ar.data import riparazione_run as RR
from ar.data import synth
from ar.data import synth_v2 as V2

RADICE = Path(__file__).resolve().parents[1]

META = {
    "emittente": "Acmeitalia S.p.A.",
    "titolo": "Scheda Zeta9000 tecnica",
    "anno": 2031,
    "tipo": "scheda_tecnica_manuale",
}
CIT_IT = "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo."
CIT_EN = "The module requires a nominal voltage of 12 V direct current for the acceptance test."
BRANO_IT = CIT_IT + " Il resto della pagina riguarda altri temi."
BRANO_EN = CIT_EN + " The rest of the page covers other topics."
BREVE_IT = "Quale tensione nominale deve avere il modulo di alimentazione a regime?"
BREVE_EN = "Which nominal voltage must the power supply module have at steady state?"
RICHIESTA_IT = "Trova il passaggio che indica la tensione nominale richiesta al modulo di alimentazione durante il collaudo"
RICHIESTA_EN = "Find the passage that states the nominal voltage required by the power supply module during testing"
PREAMBOLO_IT = (
    "Sto preparando una verifica interna per il reparto manutenzione, dove lavoro con un collega esperto di caldaie e di "
    "circuiti idraulici, e ieri ci siamo confrontati con un fornitore esterno sui tempi e sui costi di consegna dei ricambi "
    "per la sala macchine, quindi vorrei capire quale tensione nominale deve avere il modulo di alimentazione a regime?"
)
PREAMBOLO_EN = (
    "I am preparing an internal review for the maintenance department, where I work with a colleague who is an expert in "
    "boilers and hydraulic circuits, and yesterday we met an outside supplier to discuss delivery times and costs of spare "
    "parts for the machine room, so I would like to understand which nominal voltage the power supply module must have?"
)


CIT_IT_100 = CIT_IT + " Il costruttore indica anche la corrente massima ammessa per ciascun canale di uscita."
CIT_EN_100 = CIT_EN + " The manufacturer also states the maximum current allowed for each output channel."


def _m(forma, dom, cit=CIT_IT, *, lingua="it", variante=None, brano=None, tipo=None, **kw):
    """Motivi di scarto di una domanda p5s (citazione e brano di default in italiano)."""
    if brano is None:
        brano = BRANO_IT if lingua == "it" else BRANO_EN
    base = {"meta": META, "brano": brano, "spans": None}
    base.update(kw)
    return V2.motivi_di_scarto_p4(
        dom,
        [cit] if isinstance(cit, str) else list(cit),
        lingua,
        tipo=tipo or V2.TIPO_DI_FORMA[forma],
        forma=forma,
        variante=variante,
        **base,
    )


def _parole(n: int) -> str:
    """Una frase di ``n`` parole (finale interrogativo), lessico che non tocca nomi ne' citazioni."""
    base = ["serve", "un", "tempo", "medio", "lungo", "per", "completare", "ogni", "singola", "fase", "operativa"]
    return " ".join((base * 10)[:n]) + "?"


# ------------------------------------------------------------------------------- p4 e p4t invariati

# Hash presi PRIMA di toccare synth_v2: messaggi (json con sort_keys), prompt intero (chiave di cache), record e motivi.
HASH_PRIMA = {
    "p4/puntuale/it": ("99d96967ffa33fc3ac7c744cee9a2725ba6926a0e20d0c69e747c8ac7f9d0dc9", "a515b1e530d5f37b71716de3104874f8ead1348c46ebdf1ec539f7b3b78be38e"),
    "p4/puntuale/en": ("42c9b078076f8b5699c459bfa5e0fac56522b2d1cd72c42941bc32a07607bb44", "10e5449a177da754a5616ff4760ffc43717d387f30fada57f0485843b5ae6b42"),
    "p4/tabella/it": ("87960d1ca03c91a3f0ff6dd67ff934cd12b4041b7fb46f4c5e16c4384436fa80", "7c2c745fa9d6b7fdff807d543f730c1f8ab9662ba5c7973f0c0d36454ec80c48"),
    "p4/tabella/en": ("cd39ac45f61a56b7a24c2e4a2aa05a7571ffae918e319ddf2cd1d2a5750a3176", "77d2df441983d99537055c2b5051fba9fa0f08023b966159af12ee4aa5f3c646"),
    "p4/multihop2/it": ("77ae929b2e4e86a02bc88e2a86e350036fe5d0470b821a9d88eb90afa3515fac", "09ae704254b00c7d040044db76e6fed2bb10b2c39e8a77eb1321718ffd58be21"),
    "p4/multihop2/en": ("80fc3ebf0d8c175deeacc720c2b511fcaa7ee83fdcbcfcff715b05128e87f0ac", "63b1278ccbf6d52334fb071dbccc25c24d8c936340463ef767151bd2a6632207"),
    "p4t/puntuale/it": ("161b0fff12a9ff330f9ea0e04a1b865feaa8dcc4161c183e739b6d0e1e372ce2", "104a181cb007c966cb481e0b2346af42b1e19eb7ba2883cda5c5b91a3e626311"),
    "p4t/puntuale/en": ("45451fda152ca35dd0302c5ca44617334b334df0a13d80203494c7722e8d74da", "140cfd694eb3df594d1a426b514259b1985b89f2a025182c0012d5c220ec1e2c"),
    "p4t/tabella/it": ("036139cd4c715caf4c139ab25b6faf0d2c963a0076049d001601d5b09f6e44fe", "8aaf7f11ff4cdb8deff78a3867514d0b65e209132cb89c8f9170f0542aefbe0a"),
    "p4t/tabella/en": ("db7fa0856b6674e1d4912454c79c8b6bef03d5fdfa81972d0a1f483fe8f6a94f", "2626f50c45d6b6b11a165428324ebc56df8c3bf071d45d825db5523727de2d80"),
    "p4t/multihop2/it": ("5d5b85fb06159ed014d3367b71b0c259b5e4efc19b5ea76de175807649a5072c", "f98bd6bf3cc7717be3c46c108c7a827b62f8cea468aa74972908ec99e8d55249"),
    "p4t/multihop2/en": ("74173b0e4b9393e2625ac064dac84cfb031ba6b5961c5974d5ad16db87655b20", "ad5682e58fd28556a09cb316868ca621e1b87c9f3577bcb26eb32f60a019dd37"),
}  # fmt: skip
HASH_RECORD = {
    "puntuale": "70770f4f8e229fac86731057af7fb870521a12f27192a0bc6a43c0b2023d984c",
    "tabella": "c0ad4fda8cac34c80d95a7bced42cdf503aa8e0948e752376fd19c150b05e35e",
}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("chiave", sorted(HASH_PRIMA))
def test_p4_e_p4t_byte_per_byte_come_prima_di_p5s(chiave):
    prompt, tipo, lg = chiave.split("/")
    passaggi = (
        [("Passage A (page 3)", "Testo A."), ("Passage B (page 9)", "Testo B.")]
        if tipo == "multihop2"
        else [("", "Testo del brano.")]
    )
    kw = {"tipo_documento": "scheda_tecnica_manuale", "passaggi": passaggi, "contesto": ["Capitolo 2", "Sezione 4"]}
    msg = V2.messaggi_p4(tipo, lg, 3, prompt=prompt, **kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_PRIMA[chiave][0]
    assert _sha(V2.prompt_p4(tipo, lg, 3, prompt=prompt, **kw)) == HASH_PRIMA[chiave][1]
    # passare esplicitamente forma=None e meta (i nuovi parametri) non cambia nulla
    assert V2.messaggi_p4(tipo, lg, 3, prompt=prompt, forma=None, meta=META, **kw) == msg


def test_record_e_motivi_di_p4_invariati():
    fin = synth.Finestra("d1", 0, 1000, (3, 3))
    rec = V2.record_p4(run="r", split="dev", doc_id="d1", lingua="it", tipo="puntuale", domanda="Quale tensione?", domanda_alt="Which voltage?", testi=["abc"], spans=[(10, 13)], finestre=[fin])
    assert _sha(json.dumps(rec, ensure_ascii=False, sort_keys=True)) == HASH_RECORD["puntuale"]
    assert "forma" not in rec and "fetta" not in rec and "question_alt" in rec
    rec = V2.record_p4(run="r", split="dev", doc_id="d1", lingua="it", tipo="tabella", domanda="Quale tensione?", domanda_alt="Which voltage?", testi=["abc 1"], spans=[(10, 15)], finestre=[fin], header_span=(0, 5), header_text="Voce 2023")
    assert _sha(json.dumps(rec, ensure_ascii=False, sort_keys=True)) == HASH_RECORD["tabella"]
    ok = V2.motivi_di_scarto_p4(BREVE_IT, [CIT_IT], "it", tipo="puntuale", meta=META, brano=BRANO_IT, spans=None, domanda_alt=BREVE_EN)
    assert ok == []
    ko = V2.motivi_di_scarto_p4("Acmeitalia dice qualcosa sul modulo?", [CIT_IT], "it", tipo="puntuale", meta=META, brano=CIT_IT, spans=None, domanda_alt=None)
    assert ko == ["lunghezza_domanda", "nome_documento", "traduzione_mancante"]


def test_p4_ignora_la_forma_solo_con_p5s():
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p4", forma="breve")
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p4t", forma="breve")


# ------------------------------------------------------------------------------------------ prompt


def _sistema(forma: str, lingua: str, **kw) -> str:
    return V2.messaggi_p4(
        V2.TIPO_DI_FORMA[forma], lingua, 3, tipo_documento="x", passaggi=[("", "Testo.")], prompt="p5s", forma=forma, meta=META, **kw
    )[0]["content"]


@pytest.mark.parametrize("forma", V2.FORME)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_prompt_p5s_senza_segnaposto_ne_traduzione_ne_esterni(forma, lingua):
    s = _sistema(forma, lingua)
    assert not re.findall(r"\{(?:n|minc|maxc|pmin|pmax|altra_lingua)\}", s)
    assert "domanda_alt" not in s and "tradott" not in s.lower() and "translated" not in s
    for vietato in ("LegalBench", "CUAD", "QASPER", "FinanceBench", "Consider the", "Considera il"):
        assert vietato not in s
    assert ("italiano" in s) == (lingua == "it") and ("(English)" in s) == (lingua == "en")


@pytest.mark.parametrize("forma", V2.FORME)
def test_prompt_p5s_porta_i_parametri_della_forma(forma):
    spec = V2.SPEC_FORME[forma]
    s = _sistema(forma, "it")
    lo, hi = spec["parole"]
    assert f"{lo}-{hi} parole" in s or f"{lo} a {hi} parole" in s
    assert f"da {spec['citazione'][0]} a {spec['citazione'][1]} caratteri" in s or forma == "lunga"  # la lunga lo dice con «almeno... al piu'»
    assert '{"domande"' in s and "citazione" in s


def test_prompt_lunga_e_preambolo_hanno_le_loro_lunghezze_di_citazione():
    assert "da 400 a 900 caratteri" in _sistema("lunga", "it") and "at least 400 and at most 900" in _sistema("lunga", "en")
    assert "da 100 a 400 caratteri" in _sistema("preambolo", "it") and "from 100 to 400 characters" in _sistema("preambolo", "en")
    assert "da 15 a 400 caratteri" in _sistema("breve", "it")


def _quadrigrammi(testo: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", testo.lower())
    return {tuple(w[i : i + 4]) for i in range(len(w) - 3)}


@pytest.mark.parametrize("forma", V2.FORME)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_p5s_parole_diverse_da_p4_e_p4t(forma, lingua):
    """Stile non condiviso: i quadrigrammi di p5s presenti in p4 o p4t sono pochi (misurato dopo la scrittura)."""
    p5 = _quadrigrammi(_sistema(forma, lingua))
    tipo = V2.TIPO_DI_FORMA[forma]
    for prompt in ("p4", "p4t"):
        altro = _quadrigrammi(V2.messaggi_p4(tipo, lingua, 3, tipo_documento="x", passaggi=[("", "t")], prompt=prompt)[0]["content"])
        assert len(p5 & altro) / len(p5) < 0.12, (forma, lingua, prompt)


def test_coppia_porta_emittente_e_titolo_solo_nel_messaggio_della_coppia():
    for forma in V2.FORME:
        user = V2.messaggi_p4(V2.TIPO_DI_FORMA[forma], "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p5s", forma=forma, meta=META)[1]["content"]
        assert ("Acmeitalia" in user) == (forma == "coppia")
        assert ("Zeta9000" in user) == (forma == "coppia")
    with pytest.raises(ValueError):  # coppia senza nome: la variante con_nome non avrebbe nulla da nominare
        V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "t")], prompt="p5s", forma="coppia", meta={})


def test_p5s_vuole_una_forma_col_suo_tipo():
    kw = {"tipo_documento": "x", "passaggi": [("", "t")], "prompt": "p5s"}
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, **kw)
    with pytest.raises(ValueError):
        V2.messaggi_p4("puntuale", "it", 3, forma="tabella", **kw)  # tabella ha tipo tabella
    with pytest.raises(ValueError):
        V2.messaggi_p4("multihop2", "it", 3, forma="breve", **kw)


# ------------------------------------------------------------------------------------------ filtri


def test_breve_tenuta_e_parole():
    assert _m("breve", BREVE_IT) == []
    assert _m("breve", BREVE_EN, CIT_EN, lingua="en") == []
    assert "lunghezza_domanda" in _m("breve", "Quale tensione serve a regime?")  # 6 parole
    assert "lunghezza_domanda" in _m("breve", _parole(36))
    assert "lunghezza_domanda" not in _m("breve", _parole(8)) and "lunghezza_domanda" not in _m("breve", _parole(35))


def test_breve_richiede_il_punto_interrogativo():
    assert "non_interrogativa" in _m("breve", BREVE_IT.rstrip("?"))
    assert "non_interrogativa" in _m("lunga", BREVE_IT.rstrip("?"), _citazione_lunga())
    assert "non_interrogativa" in _m("coppia", BREVE_IT.rstrip("?"), variante="senza_nome")


def test_richiesta_senza_punto_interrogativo_e_apertura_ammessa():
    assert _m("richiesta", RICHIESTA_IT) == []
    assert _m("richiesta", RICHIESTA_EN, CIT_EN, lingua="en") == []  # «Find the passage that states...» regge


def test_richiesta_vieta_il_punto_interrogativo_ovunque():
    assert "punto_interrogativo_vietato" in _m("richiesta", RICHIESTA_IT + "?")
    assert "punto_interrogativo_vietato" in _m("richiesta", "Trova ? il passaggio che indica la tensione nominale richiesta al modulo durante il collaudo")


@pytest.mark.parametrize(
    "dom,lingua",
    [
        ("Elenca i passaggi che indicano la tensione nominale richiesta al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio con tutte le tensioni nominali richieste al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio che indica ogni tensione nominale richiesta al modulo di alimentazione durante il collaudo", "it"),
        ("Trova il passaggio che spiega quali sono le tensioni nominali richieste al modulo durante il collaudo", "it"),
        ("List the passages that state the nominal voltage required by the power supply module during testing", "en"),
        ("Find the passage that states all the nominal voltages required by the power supply module during testing", "en"),
        ("Find the passage that states every nominal voltage required by the power supply module during testing", "en"),
        ("Enumerate the passage that states the nominal voltage required by the power supply module during testing", "en"),
    ],
)
def test_richiesta_scarta_liste_e_risposte_multiple(dom, lingua):
    cit = CIT_IT if lingua == "it" else CIT_EN
    assert "lista_o_piu_risposte" in _m("richiesta", dom, cit, lingua=lingua)


def test_liste_vietate_solo_nella_richiesta():
    # «tutte» in una domanda breve non e' un motivo di scarto: la regola e' della forma richiesta
    assert "lista_o_piu_risposte" not in _m("breve", "Quale tensione nominale deve avere il modulo di alimentazione in tutte le fasi del collaudo?")
    assert V2.richiesta_a_lista("Cerca ogni clausola") and not V2.richiesta_a_lista("Trova il passaggio sulla tensione")


def test_il_rimando_a_questo_passaggio_resta_vietato_e_l_apertura_vale_solo_dove_ammessa():
    assert "non_autonoma" in _m("richiesta", "Trova questo passaggio che indica la tensione nominale richiesta al modulo durante il collaudo")
    assert "non_autonoma" in _m("breve", "Il passaggio che indica la tensione nominale richiesta al modulo durante il collaudo qual e'?")
    assert "non_autonoma" in _m("breve", "Find the passage that states the nominal voltage required by the power supply module?", CIT_EN, lingua="en")
    assert "passage" not in V2.senza_apertura("Find the passage that states X") and "Find" in V2.senza_apertura("Find the passage that states X")
    # una sola apertura si toglie: la seconda resta e scarta la domanda
    assert "non_autonoma" in _m("richiesta", "Trova il passaggio che indica la tensione e il passaggio che spiega il collaudo del modulo di alimentazione")


def test_preambolo_parole_da_40_a_90():
    assert len(re.findall(r"\w+", PREAMBOLO_IT)) >= 40
    assert _m("preambolo", PREAMBOLO_IT, CIT_IT_100) == []
    assert _m("preambolo", PREAMBOLO_EN, CIT_EN_100, lingua="en") == []
    assert "lunghezza_domanda" in _m("preambolo", _parole(39), CIT_IT_100)
    assert "lunghezza_domanda" not in _m("preambolo", _parole(40), CIT_IT_100) and "lunghezza_domanda" not in _m("preambolo", _parole(90), CIT_IT_100)
    assert "lunghezza_domanda" in _m("preambolo", _parole(91), CIT_IT_100)
    assert "lunghezza_domanda" in _m("preambolo", BREVE_IT, CIT_IT_100)  # 12 parole: una breve non e' un preambolo


def test_preambolo_citazione_da_100_a_400_e_richiesta_finale_con_o_senza_punto_interrogativo():
    cit = CIT_IT_100
    cit99 = cit[:99]
    assert 100 <= len(cit) <= 400 and len(cit99) == 99
    assert "lunghezza_citazione" in _m("preambolo", PREAMBOLO_IT, cit99)
    assert _m("preambolo", PREAMBOLO_IT, cit, brano=cit + " Altro.") == []
    assert _m("preambolo", PREAMBOLO_IT.rstrip("?") + ".", cit, brano=cit + " Altro.") == []  # '?' indifferente
    assert "lunghezza_citazione" in _m("preambolo", PREAMBOLO_IT, "x" * 401)


def test_preambolo_di_piu_frasi_non_scambia_l_inizio_di_frase_per_un_nome():
    it = (
        "Sto preparando una verifica interna per il reparto manutenzione insieme a un collega esperto di circuiti idraulici "
        "e a un fornitore esterno dei ricambi per la sala macchine. Vorrei sapere quale tensione nominale deve avere il "
        "modulo di alimentazione a regime?"
    )
    en = (
        "I am preparing an internal review for the maintenance department together with a colleague who is an expert in "
        "hydraulic circuits and an outside supplier of spare parts for the machine room. Could you tell me which nominal "
        "voltage the power supply module must have at steady state?"
    )
    assert _m("preambolo", it, CIT_IT_100) == []
    assert _m("preambolo", en, CIT_EN_100, lingua="en") == []
    # un nome inventato in una frase successiva resta un nome non nel brano
    assert "nome_non_nel_brano" in _m("preambolo", it.replace("Vorrei sapere", "Vorrei sapere cosa pensa Zorgblatt e"), CIT_IT_100)
    assert V2.nomi_non_nel_brano_per_frase(BREVE_IT, BRANO_IT, [], META) == synth.nomi_non_nel_brano(BREVE_IT, BRANO_IT, [], META)  # una frase: come prima


def _citazione_lunga(n: int = 500) -> str:
    frase = "Il costruttore garantisce la conformita' alle norme tecniche vigenti per tutta la durata della fornitura e prevede verifiche periodiche. "
    return (frase * 20)[:n].strip()


def test_lunga_citazione_da_400_a_900():
    for n, atteso in ((399, True), (400, False), (900, False), (901, True)):
        c = (_citazione_lunga(1000))[:n]
        m = _m("lunga", BREVE_IT, c, brano=c + " Altro.")
        assert ("lunghezza_citazione" in m) is atteso, (n, m)


def test_lunga_controlla_anche_lo_span_trovato_nel_testo():
    c = _citazione_lunga(420)
    assert "lunghezza_citazione" not in _m("lunga", BREVE_IT, c, brano=c, spans=[(0, 420)], in_tabella=[False])
    assert "lunghezza_citazione" in _m("lunga", BREVE_IT, c, brano=c, spans=[(0, 380)], in_tabella=[False])
    assert "lunghezza_citazione" not in _m("breve", BREVE_IT, CIT_IT, spans=[(0, 380)], in_tabella=[False])  # solo la lunga


def test_tratto_continuo_massimo_esclude_tabelle_e_marcatori():
    prosa = _citazione_lunga(1000)
    testo = f"[[pagina 5]]\n{prosa}\nRicavi 1 2 3\n{prosa[:300]}\n"
    riga = testo.index("Ricavi")
    assert V2.tratto_continuo_massimo(testo, 0, len(testo), []) >= 1000  # il marcatore non conta
    # la riga di tabella spezza il testo: resta il tratto piu' lungo prima di essa
    assert 900 < V2.tratto_continuo_massimo(testo, 0, len(testo), [(riga, riga + 12)]) <= 1000
    assert V2.tratto_continuo_massimo("[[pagina 5]]\n" + "1 2 3 4 " * 200, 0, 1613, []) == 0  # niente prosa


def test_coppia_senza_nome_vieta_il_nome_e_con_nome_lo_pretende():
    senza = BREVE_IT
    con = "Quale tensione nominale deve avere il modulo di alimentazione di Acmeitalia a regime?"
    assert _m("coppia", senza, variante="senza_nome") == []
    assert "nome_documento" in _m("coppia", con, variante="senza_nome")
    assert _m("coppia", con, variante="con_nome") == []
    assert "nome_documento_assente" in _m("coppia", senza, variante="con_nome")
    # il titolo (codice di prodotto) e' un nome del documento come l'emittente
    assert _m("coppia", "Quale tensione nominale richiede il modulo di alimentazione Zeta9000 a regime?", variante="con_nome") == []


def test_con_nome_non_conta_come_copia_il_nome_che_sta_nella_citazione():
    cit = "Acmeitalia S.p.A. garantisce una tensione nominale di 12 V per il modulo durante il collaudo finale."
    dom = "Quale valore di tensione dichiara Acmeitalia S.p.A. durante le prove del modulo?"
    assert "copia_citazione" in _m("coppia", dom, cit, variante="senza_nome", brano=cit)  # il nome e' copia se non lo si maschera
    assert "copia_citazione" not in _m("coppia", dom, cit, variante="con_nome", brano=cit)
    # ma le altre parole restano copia anche per con_nome
    dom2 = "Quale tensione nominale di 12 V per il modulo garantisce Acmeitalia durante il collaudo?"
    assert "copia_citazione" in _m("coppia", dom2, cit, variante="con_nome", brano=cit)


def test_copia_oltre_tre_parole_in_ogni_forma():
    dom = "Quale tensione nominale di 12 V in corrente continua richiede il modulo?"
    for forma in ("breve", "lunga", "preambolo"):
        assert "copia_citazione" in _m(forma, dom, brano=BRANO_IT), forma
    assert "copia_citazione" in _m("richiesta", "Trova il passaggio che dice una tensione nominale di 12 V in corrente continua")


def test_forma_tabella_riga_etichetta_e_intestazione():
    riga, testa = "Ricavi netti 1.234 1.100", "Ricavi netti 2023 2022 (migliaia di euro)"
    dom = "Quanto sono stati i ricavi netti nel 2023 in migliaia di euro?"
    ok = _m("tabella", dom, riga, brano=riga + "\nCosti operativi 500 480", spans=[(0, 24)], in_tabella=[True], header_text=testa)
    assert ok == []
    assert "non_riga_di_tabella" in _m("tabella", dom, riga, brano=riga, spans=[(0, 24)], in_tabella=[False], header_text=testa)
    assert "intestazione_mancante" in _m("tabella", dom, riga, brano=riga, spans=[(0, 24)], in_tabella=[True], header_text=None)
    assert "riga_di_tabella_in_puntuale" in _m("breve", BREVE_IT, spans=[(0, 80)], in_tabella=[True])


def test_p5s_non_controlla_la_traduzione_e_ignora_domanda_alt():
    assert "traduzione_mancante" not in _m("breve", BREVE_IT)
    assert "traduzione_mancante" not in _m("breve", BREVE_IT, domanda_alt=None)
    assert _m("breve", BREVE_IT, domanda_alt=BREVE_IT) == []  # stessa lingua: p4 lo scarterebbe, p5s non traduce


def test_variante_solo_nella_coppia_e_forma_sconosciuta():
    with pytest.raises(ValueError):
        _m("coppia", BREVE_IT)  # senza variante
    with pytest.raises(ValueError):
        _m("breve", BREVE_IT, variante="con_nome")
    with pytest.raises(ValueError):
        V2.motivi_di_scarto_p4(BREVE_IT, [CIT_IT], "it", tipo="puntuale", forma="lunatica")
    with pytest.raises(ValueError):
        _m("breve", BREVE_IT, tipo="tabella")


def test_doppione_nel_run():
    assert "duplicata" in _m("breve", BREVE_IT, visti={V2.chiave_domanda(BREVE_IT)})


# -------------------------------------------------------------------------- risposta e record


def test_coppie_p5s_schema_per_forma_e_domanda_alt_ignorata():
    obj = {"domande": [{"domanda": BREVE_IT, "citazione": CIT_IT, "domanda_alt": BREVE_EN}, {"domanda": BREVE_IT}]}
    assert V2.coppie_p5s(obj, "breve") == [{"domanda": BREVE_IT, "domanda_alt": None, "citazioni": [CIT_IT]}]
    cop = {"domande": [{"citazione": CIT_IT, "senza_nome": "A?", "con_nome": "B?"}, {"citazione": CIT_IT, "senza_nome": "A?"}]}
    assert V2.coppie_p5s(cop, "coppia") == [{"domande": {"senza_nome": "A?", "con_nome": "B?"}, "domanda_alt": None, "citazioni": [CIT_IT]}]
    assert V2.coppie_p5s(cop, "breve") == []  # lo schema della coppia non e' quello della breve
    with pytest.raises(ValueError):
        V2.coppie_p5s(obj, "multihop2")


def test_valida_uscita_p5s_lista_vuota_ok_e_429_nella_coppia_non_e_quota():
    assert V2.valida_uscita_p5s('{"domande": []}')
    cop = json.dumps({"domande": [{"citazione": "valore 429 euro", "senza_nome": "A?", "con_nome": "B?"}]})
    assert V2.valida_uscita_p5s(cop) and V2.valida_uscita_p5s(cop, "coppia")
    assert not V2.valida_uscita_p5s(cop, "breve") and not V2.valida_uscita_p5s("testo libero")
    assert not V2.valida_uscita(cop)  # la guardia di p4 non conosce lo schema della coppia: per questo p5s ha la sua


def test_id_e_suffissi_per_forma():
    assert V2.tipo_da_id("d-1-2-tbl_G") == "tabella" and V2.tipo_da_id("d-1-2-brv_G") == "puntuale"
    assert V2.forma_da_id("d-1-2-cop_G") == "coppia" and V2.forma_da_id("d-1-2-pun_G") is None
    assert V2.tipo_da_id("d-1-2-pun_G") == "puntuale" and V2.tipo_da_id("d-1-2-3-4-mh_G") == "multihop2"
    assert len(set(P5.SUFFISSO_FORMA.values())) == len(V2.FORME)
    assert not set(P5.SUFFISSO_FORMA.values()) & set(V2.SUFFISSO.values())  # nessuna collisione con p4


def test_record_p5s_campi():
    fin = synth.Finestra("d1", 0, 1000, (3, 3))
    base = {"run": "r", "split": "dev", "doc_id": "d1", "lingua": "it", "tipo": "puntuale", "domanda": "Quale tensione?", "testi": ["abc"], "spans": [(10, 13)], "finestre": [fin], "prompt": "p5s"}
    rec = V2.record_p4(forma="breve", fetta="sviluppo", **base)
    assert rec["forma"] == "breve" and rec["fetta"] == "sviluppo" and rec["prompt"] == "p5s"
    assert "question_alt" not in rec and "lingua_alt" not in rec and "pair_id" not in rec and "variante" not in rec
    assert rec["answer_char_spans"] == [[10, 13]] and "sovrapposizione_lessicale" in rec
    cop = V2.record_p4(forma="coppia", pair_id="pair-1", variante="con_nome", **base)
    assert cop["pair_id"] == "pair-1" and cop["variante"] == "con_nome"
    with pytest.raises(ValueError):
        V2.record_p4(forma="coppia", **base)  # coppia senza pair_id e variante
    with pytest.raises(ValueError):
        V2.record_p4(forma="breve", pair_id="x", variante="senza_nome", **base)
    with pytest.raises(ValueError):
        V2.record_p4(**base)  # p5s senza forma
    rec_t = V2.record_p4(forma="tabella", header_span=(0, 5), header_text="Voce 2023", **{**base, "tipo": "tabella"})
    assert rec_t["answer_char_spans"] == [[10, 13], [0, 5]]


# ------------------------------------------------------------------------------------------ runner


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("genera_luna_v2_p5s", RADICE / "scripts" / "genera_luna_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IT_TRAIN, IT_DEV, EN_DEV, IT_DEV_ALTRO, TEST_SIGILLATO, CONTROLLO_FACILE = "a" * 16, "d" * 16, "e" * 16, "c" * 16, "f" * 16, "1" * 16
FILLER = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
DOM_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime?"
DOM_EN = "Which pressure must the control unit of the plant have at steady state?"
CON_NOME_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime secondo Beta Industriale?"
CON_NOME_EN = "Which pressure must the control unit of the plant from Beta Industriale have at steady state?"
RICH_IT = "Trova il passaggio che indica la pressione richiesta per l'unità di comando dell'impianto a regime"
RICH_EN = "Find the passage that states the pressure required for the control unit of the plant at steady state"
PRE_IT = (
    "Sto preparando una verifica interna per il reparto manutenzione, dove lavoro con un collega esperto di caldaie e di circuiti "
    "idraulici, e ieri ci siamo confrontati con un fornitore esterno sui tempi e sui costi di consegna dei ricambi per la sala "
    "macchine, quindi vorrei sapere quale pressione deve avere l'unità di comando dell'impianto a regime?"
)
PRE_EN = (
    "I am preparing an internal review for the maintenance department, where I work with a colleague who is an expert in boilers "
    "and hydraulic circuits, and yesterday we met an outside supplier to discuss delivery times and costs of spare parts for the "
    "machine room, so I would like to know which pressure the control unit of the plant must have at steady state?"
)


def _testo_pagine(k: int) -> str:
    pezzi = []
    for n in range(8):
        riga = f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore Beta Industriale S.p.A. nel 2023."
        pezzi.append(f"[[pagina {n}]]\n" + "\n".join((*FILLER, riga, *FILLER, *FILLER)) + "\n")
    return "".join(pezzi)


def _riga(brano: str) -> str:
    return re.search(r"Il parametro P\d+ .*?nel 2023\.", brano).group(0)


class Finto5:
    """Esecutore finto di p5s: la forma si legge dal suffisso dell'id; citazioni letterali prese dal brano."""

    def __init__(self, fallisce: bool = False, coppia_rotta: bool = False):
        self.chiamate: list[str] = []
        self.fallisce, self.coppia_rotta = fallisce, coppia_rotta

    def _risposta(self, c: dict) -> str:
        p = c["prompt"]
        forma = V2.forma_da_id(c["id"])
        lg = re.search(r"Lingua / language: (\w+)", p).group(1)
        brano = p.split("--- BRANO / PASSAGE ---\n")[1].split("\n--- FINE / END ---")[0]
        riga = _riga(brano)
        it = lg == "it"
        lab = re.search(r"Il parametro (P\d+)", riga).group(1)  # unico per finestra: niente doppioni fra le domande del run
        dom_it = f"Quale pressione deve avere l'unità di comando dell'impianto per il parametro {lab} a regime?"
        dom_en = f"Which pressure must the control unit of the plant have for the parameter {lab} at steady state?"
        if forma == "lunga":
            cit = brano[max(0, brano.index(riga) - 330) : brano.index(riga) + len(riga)]
            item = {"domanda": dom_it if it else dom_en, "citazione": cit}
        elif forma == "coppia":
            con = (dom_it if it else dom_en).replace("?", " secondo Beta Industriale?")
            if self.coppia_rotta:
                con = ("Che pressione richiede l'unità di comando dell'impianto?" if it else "What pressure does the control unit need?")  # senza il nome: la coppia cade intera
            item = {"citazione": riga, "senza_nome": dom_it if it else dom_en, "con_nome": con}
        else:
            dom = {
                "breve": (dom_it, dom_en),
                "richiesta": (RICH_IT + f" nel parametro {lab}", RICH_EN + f" in the parameter {lab}"),
                "preambolo": (PRE_IT.replace("a regime?", f"a regime per il parametro {lab}?"), PRE_EN.replace("at steady state?", f"at steady state for the parameter {lab}?")),
            }[forma][0 if it else 1]
            item = {"domanda": dom, "citazione": riga, "domanda_alt": "ignorata"}
        return "```json\n" + json.dumps({"domande": [item]}, ensure_ascii=False) + "\n```"

    def __call__(self, compiti, outdir, max_parallel):
        res = {}
        for c in compiti:
            self.chiamate.append(c["id"])
            if self.fallisce:
                raise AssertionError(f"chiamata inattesa: {c['id']}")
            res[c["id"]] = {
                "status": "ok",
                "output": self._risposta(c),
                "error": None,
                "usage": {"totalTokens": 1000, "input": 800, "output": 200, "cacheRead": 0, "reasoning": 0},
                "duration_s": 0.1,
            }
        return res


@pytest.fixture
def corpo(tmp_path, monkeypatch, runner):
    """Dev con tre documenti (uno e' in 'conferma', uno fuori da split.json), train, test sigillato, controllo_facile."""
    estratti = tmp_path / "extracted"
    righe = [
        (IT_TRAIN, "train", "principale", "it"),
        (CONTROLLO_FACILE, "train", "controllo_facile", "en"),
        (IT_DEV, "dev", "principale", "it"),
        (EN_DEV, "dev", "principale", "en"),
        (IT_DEV_ALTRO, "dev", "principale", "it"),
        (TEST_SIGILLATO, "test", "principale", "it"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"])
        for i, (doc, split, ruolo, lingua) in enumerate(righe):
            tipo = "contratto" if ruolo == "controllo_facile" else "scheda_tecnica_manuale"
            w.writerow([doc, split, ruolo, tipo, lingua, "Beta Industriale", f"g-{i}", 8, "x.pdf"])
    for doc, *_ in righe:
        (estratti / doc).mkdir(parents=True)
        (estratti / doc / "text.txt").write_text(_testo_pagine(len(doc)), encoding="utf-8")
    manifest = [{"doc_id": d, "emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023, "tipo": "scheda_tecnica_manuale"} for d, *_ in righe]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(json.dumps({"esclusi": {}}), encoding="utf-8")
    # fetta: IT_DEV in sviluppo, EN_DEV in conferma; IT_DEV_ALTRO (dev) e' fuori da split.json; train e test sono in split.json per errore
    # (non devono mai entrare: sono fuori dai principali del dev)
    (tmp_path / "split.json").write_text(
        json.dumps({"documenti": {IT_DEV: "sviluppo", EN_DEV: "conferma", IT_TRAIN: "sviluppo", TEST_SIGILLATO: "sviluppo", "9" * 16: "sviluppo"}}),
        encoding="utf-8",
    )
    (tmp_path / "oro.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(runner, "DOCUMENTI", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(runner, "ESCLUSI", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(runner, "ESTRATTI", estratti)
    monkeypatch.setattr(runner, "DEV_V1", tmp_path / "dev_v1_assente.jsonl")
    monkeypatch.setattr(runner, "OUT_ROOT", tmp_path / "synth-v2")
    monkeypatch.setattr(runner, "SLICE_SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(runner, "ORO_DEFAULT_FETTA", (tmp_path / "oro.jsonl",))
    return tmp_path


def _args5(corpo, run, *extra, fetta="sviluppo", comando="esegui"):
    return [
        comando, "--prompt", "p5s", "--fetta", fetta, "--run", run, "--out-root", str(corpo / "synth-v2"),
        "--token-finestra", "400", "--domande-per-finestra", "1", *extra,
    ]  # fmt: skip


FORME_PROVA = ("--forme", "breve,richiesta,preambolo,lunga,coppia", "--max-finestre", "6", "--quote", "breve=2,richiesta=1,preambolo=1,lunga=1,coppia=1")


def _cartella5(corpo, run, fetta="sviluppo"):
    return corpo / "synth-v2" / f"fetta-{fetta}-p5s-luna-{run}"


def _domande5(corpo, run, fetta="sviluppo"):
    return synth._leggi_jsonl(_cartella5(corpo, run, fetta) / f"fetta-{fetta}-p5s-luna-{run}.jsonl")  # noqa: SLF001


def test_ripartisci_resti_piu_grandi_e_quote_di_default(runner):
    a = type("A", (), {"forme": None, "quote": None})()
    forme = runner.forme_scelte(a)
    assert forme == list(V2.FORME) and runner.quote_forme(a, forme) == {"breve": 25, "richiesta": 15, "preambolo": 20, "lunga": 15, "tabella": 15, "coppia": 10}
    r = runner.ripartisci(150, runner.quote_forme(a, forme))
    assert r == {"breve": 38, "richiesta": 23, "preambolo": 30, "lunga": 22, "tabella": 22, "coppia": 15}  # 150, resti a pari merito in ordine canonico
    assert sum(runner.ripartisci(7, {"breve": 1, "lunga": 1}).values()) == 7


def test_forme_e_quote_malformate_sono_rifiutate(runner):
    def a(forme=None, quote=None):
        return type("A", (), {"forme": forme, "quote": quote})()

    assert runner.forme_scelte(a("coppia,breve")) == ["breve", "coppia"]
    for forme in ("breve,inventata", "breve,breve", ","):
        with pytest.raises(ValueError):
            runner.forme_scelte(a(forme))
    for quote in ("breve", "breve=x", "breve=0", "inventata=3", "lunga=3"):  # lunga non e' fra le forme scelte
        with pytest.raises(ValueError):
            runner.quote_forme(a("breve,coppia", quote), ["breve", "coppia"])
    assert runner.quote_forme(a("breve,coppia", "breve=50"), ["breve", "coppia"]) == {"breve": 50, "coppia": 10}


def test_finestra_su_oro_anche_di_un_solo_carattere(runner):
    fin = synth.Finestra("d", 100, 200, (1, 1))
    assert runner.finestra_su_oro(fin, [(199, 250)]) and runner.finestra_su_oro(fin, [(50, 101)])
    assert runner.finestra_su_oro(fin, [(120, 130)])  # span dentro la finestra
    assert not runner.finestra_su_oro(fin, [(200, 250)]) and not runner.finestra_su_oro(fin, [(50, 100)])
    assert not runner.finestra_su_oro(fin, [])


def test_carica_oro_legge_tutti_gli_span_e_rifiuta_file_mancanti(runner, tmp_path):
    f = tmp_path / "oro.jsonl"
    f.write_text(json.dumps({"doc_id": "d1", "answer_char_spans": [[1, 5], [7, 9]]}) + "\n" + json.dumps({"doc_id": "d2", "answer_char_spans": [[0, 3]]}) + "\n" + json.dumps({"doc_id": "d1"}) + "\n", encoding="utf-8")
    assert runner.carica_oro([f]) == {"d1": [(1, 5), (7, 9)], "d2": [(0, 3)]}
    with pytest.raises(FileNotFoundError):
        runner.carica_oro([tmp_path / "manca.jsonl"])


def test_i_file_oro_di_default_della_fetta_sono_i_tre_noti():
    spec = importlib.util.spec_from_file_location("g2_veri", RADICE / "scripts" / "genera_luna_v2.py")
    veri = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(veri)
    assert [p.name for p in veri.ORO_DEFAULT_FETTA] == ["dev-p4-luna-dev1.jsonl", "dev-p2r1.v1.jsonl", "dev-p3-luna-luna-dev8.jsonl"]


def test_documenti_della_fetta_da_split_json_intersecati_con_i_principali_dev(corpo, runner):
    docs, _ = runner.carica_documenti("dev")
    scelti, info = runner.filtra_fetta(docs, "sviluppo")
    assert [d.doc_id for d in scelti] == [IT_DEV]  # IT_TRAIN, TEST_SIGILLATO e il doc inesistente non sono principali del dev
    assert info["documenti_in_split_json"] == 4 and info["documenti_usati"] == 1 and len(info["documenti_non_nei_principali_dev"]) == 3
    conferma, _ = runner.filtra_fetta(docs, "conferma")
    assert [d.doc_id for d in conferma] == [EN_DEV]
    assert IT_DEV_ALTRO not in {d.doc_id for d in scelti + conferma}  # dev ma fuori da split.json
    with pytest.raises(ValueError):
        runner.filtra_fetta(docs, "sviluppo2")


@pytest.mark.parametrize(
    "extra",
    [("--split", "test"), ("--split", "test", "--confermo-test-sigillato"), ("--split", "train"), ("--confermo-test-sigillato",)],
)
def test_fetta_incompatibile_con_split_train_e_test(corpo, runner, monkeypatch, extra):
    def non_leggere(*a, **k):
        raise AssertionError("letto un documento prima del controllo delle opzioni")

    monkeypatch.setattr(runner, "carica_documenti", non_leggere)
    assert runner.main(_args5(corpo, "x", *extra, "--dry-run")) == 2
    assert runner.main(_args5(corpo, "x", *extra, comando="ricostruisci")) == 2
    assert not (corpo / "synth-v2").exists()


def test_fetta_con_split_dev_esplicito_e_ammessa_e_senza_split_vale_dev(corpo, runner, capsys):
    assert runner.main(_args5(corpo, "x", "--split", "dev", "--dry-run", *FORME_PROVA)) == 0
    assert runner.main(_args5(corpo, "x", "--dry-run", *FORME_PROVA)) == 0
    assert "fetta sviluppo" in capsys.readouterr().out


def test_p5s_e_fetta_si_richiedono_a_vicenda(corpo, runner, capsys):
    out = str(corpo / "synth-v2")
    assert runner.main(["esegui", "--prompt", "p5s", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["esegui", "--fetta", "sviluppo", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["esegui", "--prompt", "p4", "--fetta", "sviluppo", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["esegui", "--forme", "breve", "--run", "x", "--out-root", out, "--dry-run"]) == 2  # forme senza fetta
    assert runner.main(["esegui", "--escludi-oro", "x.jsonl", "--run", "x", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(_args5(corpo, "x", "--tipo", "puntuale", "--dry-run")) == 2
    assert runner.main(_args5(corpo, "x", "--piloto", "3", "--dry-run")) == 2
    assert runner.main(_args5(corpo, "x", "--forme", "breve,inventata", "--dry-run")) == 1  # errore d'uso rilevato leggendo le forme
    capsys.readouterr()


def test_dry_run_p5s_conta_forme_escluse_e_chiamate_senza_scrivere(corpo, runner, capsys):
    f = Finto5(fallisce=True)
    assert runner.main(_args5(corpo, "prova", "--dry-run", *FORME_PROVA), esecutore=f) == 0
    out = capsys.readouterr().out
    assert f.chiamate == [] and not _cartella5(corpo, "prova").exists()
    assert "FINESTRE ESCLUSE per sovrapposizione con l'oro: 0" in out and "STIMA CHIAMATE 6" in out
    for forma in ("breve", "richiesta", "preambolo", "lunga", "coppia"):
        assert f"  {forma}: peso" in out
    assert "tabella: peso" not in out and "rientra_nei_tetti: True" in out
    assert "tetti {'chiamate': 6" in out  # il tetto del run e' il totale di finestre: 6 qui, 150 senza --max-finestre


def test_dry_run_senza_max_finestre_usa_il_pilota_da_150(corpo, runner, capsys):
    assert runner.main(_args5(corpo, "p", "--dry-run", "--forme", "breve")) == 0
    assert "tetti {'chiamate': 150" in capsys.readouterr().out


def test_dry_run_esclude_le_finestre_che_toccano_l_oro(corpo, runner, capsys):
    testo = (corpo / "extracted" / IT_DEV / "text.txt").read_text("utf-8")
    p2 = testo.index("[[pagina 2]]")
    p3 = testo.index("[[pagina 3]]")
    oro = corpo / "oro_nuovo.jsonl"
    # un carattere dentro la finestra della pagina 2 e uno span interno alla pagina 3
    oro.write_text(
        json.dumps({"doc_id": IT_DEV, "answer_char_spans": [[p2 + 14, p2 + 15]]}) + "\n" + json.dumps({"doc_id": IT_DEV, "answer_char_spans": [[p3 + 100, p3 + 200], [0, 1]]}) + "\n" + json.dumps({"doc_id": EN_DEV, "answer_char_spans": [[p2 + 14, p2 + 15]]}) + "\n",
        encoding="utf-8",
    )
    assert runner.main(_args5(corpo, "e", "--dry-run", "--escludi-oro", str(oro), "--forme", "breve,lunga", "--max-finestre", "4")) == 0
    out = capsys.readouterr().out
    assert "ESCLUSE per sovrapposizione con l'oro: 2, libere 4" in out
    assert "breve: peso 25, richieste 3, candidate 6 (escluse per oro 2, libere 4)" in out


def test_escludi_oro_mancante_e_un_errore(corpo, runner, capsys):
    assert runner.main(_args5(corpo, "e", "--dry-run", "--escludi-oro", str(corpo / "non_esiste.jsonl"))) == 1
    assert "non trovato" in capsys.readouterr().err


def test_stampa_prompt_stampa_n_prompt_senza_chiamate_ne_file(corpo, runner, capsys):
    f = Finto5(fallisce=True)
    assert runner.main(_args5(corpo, "sp", "--stampa-prompt", "3", *FORME_PROVA), esecutore=f) == 0
    out = capsys.readouterr().out
    assert f.chiamate == [] and not _cartella5(corpo, "sp").exists()
    assert out.count("===== PROMPT ") == 3  # N=3: breve, richiesta e preambolo in italiano (la fetta sviluppo non ha documenti en)
    assert "PROMPT breve / it" in out and "breve / en: nessuna finestra assegnata in questa lingua" in out
    assert runner.main(_args5(corpo, "sp", "--stampa-prompt", "1", "--forme", "coppia", "--max-finestre", "1"), esecutore=f) == 0
    assert "Emittente / issuer: Beta Industriale" in capsys.readouterr().out


def test_esegui_p5s_scrive_forme_riepilogo_e_cartella_della_fetta(corpo, runner):
    f = Finto5()
    assert runner.main(_args5(corpo, "r1", *FORME_PROVA), esecutore=f) == 0
    cart = _cartella5(corpo, "r1")
    assert cart.is_dir() and (cart / "lavoro" / "budget.json").is_file()
    assert json.loads((cart / "lavoro" / "budget.json").read_text())["chiamate"] == 6
    dom = _domande5(corpo, "r1")
    assert {q["forma"] for q in dom} == {"breve", "richiesta", "preambolo", "lunga", "coppia"}
    assert all(q["doc_id"] == IT_DEV and q["prompt"] == "p5s" and q["fetta"] == "sviluppo" and q["split"] == "dev" for q in dom)
    assert all("question_alt" not in q and "lingua_alt" not in q for q in dom)
    cop = [q for q in dom if q["forma"] == "coppia"]
    assert len(cop) == 2 and len({q["pair_id"] for q in cop}) == 1 and {q["variante"] for q in cop} == {"senza_nome", "con_nome"}
    assert cop[0]["answer_char_spans"] == cop[1]["answer_char_spans"]
    lunga = next(q for q in dom if q["forma"] == "lunga")
    assert 400 <= len(lunga["answer_text"]) <= 900
    assert not any(q["forma"] == "richiesta" and "?" in q["question"] for q in dom)
    riep = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert riep["prompt"] == "p5s" and riep["selezione"]["finestre"]["escluse_oro"] == 0 and riep["selezione"]["documenti"]["documenti_usati"] == 1
    assert riep["per_forma"]["coppia"]["coppie_complete"] == 1 and riep["per_forma"]["breve"]["tenute"] == 2
    assert all(c in V2.FORME for c in riep["per_forma"]) and riep["finestre_mancanti"] == 0
    assert len({tuple(q["finestra"]) for q in dom}) == 6  # 7 domande (la coppia ne ha 2) su 6 finestre: ogni finestra a una sola forma
    # senza chiamate nuove: riprende dalla cache
    f2 = Finto5(fallisce=True)
    assert runner.main(_args5(corpo, "r1", *FORME_PROVA), esecutore=f2) == 0 and f2.chiamate == []
    assert runner.main(_args5(corpo, "r1", *FORME_PROVA, comando="ricostruisci")) == 0
    assert runner.main(_args5(corpo, "r1", *FORME_PROVA, comando="stima")) == 0


def test_p5s_la_coppia_cade_intera_se_una_variante_non_regge(corpo, runner):
    assert runner.main(_args5(corpo, "r2", "--forme", "coppia", "--max-finestre", "2"), esecutore=Finto5(coppia_rotta=True)) == 0
    assert _domande5(corpo, "r2") == []
    log = synth._leggi_jsonl(_cartella5(corpo, "r2") / "fetta-sviluppo-p5s-luna-r2.tentativi.jsonl")  # noqa: SLF001
    motivi = {m for r in log for m in r["motivi"]}
    assert "con_nome:nome_documento_assente" in motivi and "coppia_scartata_per_l_altra_variante" in motivi
    assert all(r["proposte"] == 2 for r in log)


def test_p5s_non_apre_il_test_ne_il_train_nemmeno_se_in_split_json(corpo, runner):
    assert runner.main(_args5(corpo, "r3", *FORME_PROVA), esecutore=Finto5()) == 0
    assert {q["doc_id"] for q in _domande5(corpo, "r3")} == {IT_DEV}  # IT_TRAIN e TEST_SIGILLATO erano in split.json


def test_p5s_run_bloccato_su_forme_quote_e_oro(corpo, runner):
    assert runner.main(_args5(corpo, "r4", *FORME_PROVA), esecutore=Finto5()) == 0
    bloccati = json.loads((_cartella5(corpo, "r4") / "run.json").read_text("utf-8"))
    assert bloccati["prompt"] == "p5s" and bloccati["fetta"] == "sviluppo" and bloccati["forme"] == sorted(["breve", "richiesta", "preambolo", "lunga", "coppia"])
    assert len(bloccati["escludi_oro"]) == 1
    altro = ("--forme", "breve,richiesta,preambolo,lunga,coppia", "--max-finestre", "6", "--quote", "breve=3,richiesta=1,preambolo=1,lunga=1,coppia=1")
    assert runner.main(_args5(corpo, "r4", *altro), esecutore=Finto5(fallisce=True)) == 1  # quote diverse: run nuovo
    (corpo / "oro.jsonl").write_text(json.dumps({"doc_id": "x", "answer_char_spans": [[0, 1]]}) + "\n", encoding="utf-8")
    assert runner.main(_args5(corpo, "r4", *FORME_PROVA), esecutore=Finto5(fallisce=True)) == 1  # oro diverso


def test_i_run_p4_non_hanno_le_chiavi_p5s_nel_lock(corpo, runner):
    a = runner.costruisci_parser().parse_args(["esegui", "--run", "z", "--split", "dev"])
    a.prompt = "p4"
    assert set(runner.parametri_bloccati(a, ["puntuale"])) == set(runner.CHIAVI_BLOCCATE)


def test_nome_run_e_risoluzione_del_prompt_per_la_fetta(runner):
    a = runner.costruisci_parser().parse_args(["ricostruisci", "--run", "z", "--prompt", "p5s", "--fetta", "conferma"])
    a.split = "dev"
    runner.risolvi_prompt(a)
    assert runner.nome_run(a) == "fetta-conferma-p5s-luna-z"
    b = runner.costruisci_parser().parse_args(["ricostruisci", "--run", "z", "--split", "dev"])
    runner.risolvi_prompt(b)
    assert runner.nome_run(b) == "dev-p4-luna-z"  # p5s non si deduce


# ---------------------------------------------------------------------------------------- validazione


@pytest.fixture(scope="module")
def vv():
    spec = importlib.util.spec_from_file_location("valida_v2_p5s", RADICE / "scripts" / "valida_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _qp(qid, doc="d1", forma="breve", lingua="it", **extra):
    q = {
        "qid": qid, "doc_id": doc, "type": "tabella" if forma == "tabella" else "puntuale", "lingua": lingua,
        "question": "Quale tensione nominale richiede il modulo di alimentazione?",
        "answer_texts": ["Il modulo richiede 12 V in corrente continua."], "forma": forma, "prompt": "p5s",
        **extra,
    }  # fmt: skip
    if forma == "tabella":
        q["header_text"] = "Voce 2023 2022"
    return q


def _scrivi(path: Path, righe: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in righe) + "\n", encoding="utf-8")
    return path


def test_valida_legge_domande_p5s_senza_question_alt(vv, tmp_path):
    qs = [_qp("a"), _qp("b", forma="coppia", pair_id="p1", variante="senza_nome"), _qp("c", forma="coppia", pair_id="p1", variante="con_nome")]
    assert [q["qid"] for q in vv.leggi_domande([_scrivi(tmp_path / "q.jsonl", qs)])] == ["a", "b", "c"]
    for rotta in (_qp("x", forma="coppia"), _qp("x", pair_id="p", variante="con_nome"), _qp("x", forma="inventata")):
        with pytest.raises(ValueError):
            vv.leggi_domande([_scrivi(tmp_path / "r.jsonl", [rotta])])
    p4 = {k: v for k, v in _qp("y").items() if k not in ("forma", "prompt")}
    with pytest.raises(ValueError, match="question_alt"):  # per p4 la traduzione resta obbligatoria
        vv.leggi_domande([_scrivi(tmp_path / "p4.jsonl", [p4])])


def test_valida_concorrenti_senza_passata_alt_e_senza_con_nome(vv):
    filler = "Il costruttore descrive la manutenzione ordinaria del quadro e le verifiche periodiche. " * 12
    docs = {
        "A": vv.Documento("A", "it", filler + "Il modulo di alimentazione richiede una tensione nominale di 12 V per il collaudo. " + filler),
        "B": vv.Documento("B", "it", filler + "Il modulo di alimentazione ha una tensione nominale di 24 V per la linea di potenza. " + filler),
        "E": vv.Documento("E", "en", "The power supply module requires a nominal voltage of 12 V for testing. " * 20),
    }
    q = _qp("q1", doc="A")
    tenuti, stat = vv.candidati([q], docs, token=512, top=3)  # nessun KeyError: p5s non ha question_alt
    assert stat["per_passata"]["alt"]["top"] == 0 and stat["per_passata"]["lingua"]["top"] > 0
    assert all(c["doc_id"] != "E" for c in tenuti)  # nessuna passata nell'altra lingua
    con_alt = vv.candidati([{**q, "question_alt": "Which nominal voltage does the power supply module require?"}], docs, token=512, top=3)[1]
    assert con_alt["per_passata"]["alt"]["top"] > 0  # p4: la passata alt resta
    basi = [{"id": "b1", "regime": "tipica", "doc_ids": ["A", "B"]}]
    senza = _qp("s", doc="A", forma="coppia", pair_id="p", variante="senza_nome")
    con = _qp("c", doc="A", forma="coppia", pair_id="p", variante="con_nome")
    compiti, piano = vv.costruisci_piano([senza, con], basi, docs, split="dev", token=512, top=3)
    # con_nome: i concorrenti si cercano come per le altre domande (un nome d'emittente non distingue due edizioni)
    _, solo_con = vv.costruisci_piano([con], basi, docs, split="dev", token=512, top=3)
    assert solo_con["statistiche"]["concorrente"]["candidati_top"] > 0
    assert sum(1 for t in compiti if t["id"].startswith("qualita-")) == 2  # il giudizio di qualita' c'e' per entrambe


def _conc(doc, giudizio):
    return {"doc_id": doc, "giudizio": giudizio, "motivo": None, "passata": "lingua", "lingua_query": "it", "punteggio": 1.0, "finestra": [0, 10]}


def test_valida_con_nome_non_cade_per_il_nome_ma_per_duplicati_e_concorrenti_si(vv):
    basi = [{"id": "b1", "regime": "tipica", "doc_ids": ["A", "B"]}]
    ok = {"risponde": "si", "naturale": 4, "ambigua": "no", "nota": ""}
    # nessun motivo legato al nome: con qualita' buona, nessun duplicato e un concorrente che dice 'no', la domanda e' valida
    assert vv.valuta("puntuale", basi, [], "A", [_conc("B", "no")], ok, None)["valida_in_basi"] == {"b1": True}
    # un fratello con la stessa risposta (duplicato o concorrente 'si') la invalida anche se la domanda nomina l'emittente
    assert vv.valuta("puntuale", basi, ["B"], "A", [], ok, None)["valida_in_basi"] == {"b1": False}
    assert vv.valuta("puntuale", basi, [], "A", [_conc("B", "si")], ok, None)["motivi_base"] == {"b1": ["concorrente:si"]}


def test_valida_giudice_di_qualita_sa_che_con_nome_nomina_il_documento_e_gli_altri_prompt_non_cambiano(vv):
    p4 = {"qid": "q", "doc_id": "d", "type": "puntuale", "lingua": "it", "question": "Quale tensione?", "question_alt": "Which voltage?", "answer_texts": ["12 V"], "header_text": None}
    base = vv.prompt_qualita(p4)
    assert base.endswith("DOMANDA / QUESTION: Quale tensione?\nCITAZIONE / QUOTE: 12 V")  # p4: nessuna nota in piu'
    assert vv.prompt_qualita({**p4, "forma": "breve"}) == base  # le forme senza nota non cambiano il prompt
    con = vv.prompt_qualita({**p4, "forma": "coppia", "variante": "con_nome", "pair_id": "p"})
    assert con.startswith(base.split("\n\n")[0]) and "nomina di proposito il documento" in con and "non e' un difetto" in con
    assert "deliberately names the source document" in vv.prompt_qualita({**p4, "lingua": "en", "forma": "coppia", "variante": "con_nome", "pair_id": "p"})
    assert "richiesta di ricerca" in vv.prompt_qualita({**p4, "forma": "richiesta"})
    assert "contesto iniziale" in vv.prompt_qualita({**p4, "forma": "preambolo"})
    assert vv.prompt_qualita({**p4, "forma": "senza_nome_ma_non_coppia"}) == base


def test_valida_riepilogo_per_forma_e_giudizi_singoli(vv, tmp_path):
    domande = [_qp("a"), _qp("b", forma="richiesta"), _qp("c", forma="coppia", pair_id="p1", variante="con_nome"), _qp("d", forma="coppia", pair_id="p1", variante="senza_nome")]
    compiti, piano = vv.costruisci_piano_solo_qualita(domande, split="dev")
    assert len(compiti) == 4 and all(t["id"].startswith("qualita-") for t in compiti)  # una chiamata per domanda
    righe = [
        {"qid": q["qid"], "type": q["type"], "forma": q["forma"], "valida": v, "qualita": None, **({"variante": q["variante"]} if "variante" in q else {})}
        for q, v in zip(domande, (True, False, True, None), strict=True)
    ]
    rie = vv.riepilogo_solo_qualita(righe)
    assert rie["per_forma"]["breve"]["valide"] == 1 and rie["per_forma"]["richiesta"]["non_valide"] == 1
    assert rie["per_forma"]["coppia:con_nome"]["quota_valide"] == 1.0 and rie["per_forma"]["coppia"]["in_attesa"] == 1
    assert "per_forma" not in vv.riepilogo_solo_qualita([{"qid": "x", "type": "puntuale", "valida": True, "qualita": None}])
    # le righe di p5s portano forma, pair_id e variante e non hanno question_alt
    cache = RR.Cache(tmp_path / "cache.jsonl")
    prompt_di = {t["id"]: t["prompt"] for t in compiti}
    rr, _ = vv.righe_solo_qualita(domande, piano, prompt_di, cache)
    assert rr[2]["forma"] == "coppia" and rr[2]["pair_id"] == "p1" and rr[2]["variante"] == "con_nome" and rr[2]["question_alt"] is None
    assert "pair_id" not in rr[0] and rr[0]["forma"] == "breve"


def test_valida_rifiuta_i_gruppi_per_domande_p5s(vv, tmp_path):
    import argparse

    q = _scrivi(tmp_path / "q.jsonl", [_qp("a")])
    a = argparse.Namespace(domande=[q], solo_qualita=True, batch_giudizi=5, basi=tmp_path / "b.json", split="dev")
    with pytest.raises(ValueError, match="una per chiamata"):
        vv.contesto(a)
    a.batch_giudizi = 1
    assert vv.contesto(a)[0][0]["qid"] == "a"



def test_pool_per_forma_tabelle_e_tratto_continuo(corpo, runner, monkeypatch):
    """``tabella`` = finestre con righe di tabella; ``lunga`` = finestre con >= 900 caratteri di prosa continua."""
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    p3 = d.testo.index("[[pagina 3]]")
    riga3 = d.testo.index("Il parametro P3")  # a meta' della pagina 3: spezza la prosa in due tratti < 900
    monkeypatch.setattr(runner.G, "completa_tabelle", lambda x: setattr(x, "righe_tabella", [(riga3, riga3 + 30)]))
    conteggi, cand, libere = runner.pool_documento(d, 400, [])
    assert conteggi["utili"] == 6 and conteggi["escluse_oro"] == 0 and conteggi["d_indice"] == 0
    assert len(cand["tabella"]) == 1 and cand["tabella"][0].start >= p3
    assert len(cand["lunga"]) == 5 and all(f.start != cand["tabella"][0].start for f in cand["lunga"])  # la finestra spezzata non e' lunga
    assert len(cand["breve"]) == len(cand["richiesta"]) == len(cand["preambolo"]) == len(cand["coppia"]) == 6
    # con l'oro su due finestre le libere scendono, le candidate no
    conteggi, cand2, libere2 = runner.pool_documento(d, 400, [(p3 + 20, p3 + 21)])
    assert conteggi["escluse_oro"] == 1 and len(libere2["breve"]) == 5 and len(cand2["breve"]) == 6 and len(libere2["tabella"]) == 0


def test_coppia_solo_con_emittente_o_titolo(corpo, runner):
    docs, _ = runner.carica_documenti("dev")
    d = next(x for x in docs if x.doc_id == IT_DEV)
    d.meta = {"emittente": None, "titolo": "", "tipo": "x"}
    _, cand, _ = runner.pool_documento(d, 400, [])
    assert cand["coppia"] == [] and len(cand["breve"]) == 6


def test_fetta_conferma_scrive_nella_sua_cartella_e_i_documenti_en(corpo, runner):
    assert runner.main(_args5(corpo, "c1", "--forme", "breve,richiesta", "--max-finestre", "2", fetta="conferma"), esecutore=Finto5()) == 0
    dom = _domande5(corpo, "c1", "conferma")
    assert {q["doc_id"] for q in dom} == {EN_DEV} and {q["lingua"] for q in dom} == {"en"} and {q["fetta"] for q in dom} == {"conferma"}
    assert {q["forma"] for q in dom} == {"breve", "richiesta"} and all("question_alt" not in q for q in dom)
    assert not _cartella5(corpo, "c1", "sviluppo").exists()


def test_con_la_tabella_senza_finestre_il_dry_run_dice_quante_ne_mancano(corpo, runner, capsys):
    assert runner.main(_args5(corpo, "m", "--dry-run", "--forme", "breve,tabella", "--max-finestre", "4")) == 0
    out = capsys.readouterr().out
    assert "tabella: peso 15, richieste 1, candidate 0" in out and "MANCANO 1" in out
