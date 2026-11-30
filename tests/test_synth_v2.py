# ruff: noqa: E501
"""Domande di test p4 (``ar.data.synth_v2``) e il runner ``scripts/genera_luna_v2.py``: tutto offline, risposte finte."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from ar.data import riparazione as R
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
DOM_OK = "Quale tensione nominale deve avere il modulo di alimentazione a regime?"
ALT_OK = "Which nominal voltage must the power supply module have at steady state?"
CIT_OK = "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo."
BRANO_OK = CIT_OK + " Il resto della pagina riguarda altri temi."
ROW = "Ricavi netti 1.234 1.100"
HEADER = "Ricavi netti 2023 2022 (migliaia di euro)"


def _motivi(domanda=DOM_OK, citazioni=(CIT_OK,), tipo="puntuale", **kw):
    base = {"meta": META, "brano": BRANO_OK, "spans": None, "domanda_alt": ALT_OK}
    base.update(kw)
    return V2.motivi_di_scarto_p4(domanda, list(citazioni), "it", tipo=tipo, **base)


# ------------------------------------------------------------------------------- prompt


@pytest.mark.parametrize("tipo", V2.TIPI)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_prompt_senza_emittente_titolo_anno(tipo, lingua):
    passaggi = [("Passage A (page 3)", "Testo A."), ("Passage B (page 9)", "Testo B.")]
    if tipo != "multihop2":
        passaggi = [("", "Testo del brano.")]
    msg = V2.messaggi_p4(
        tipo, lingua, 3, tipo_documento=META["tipo"], passaggi=passaggi, contesto=["Capitolo 2"]
    )
    testo = "\n".join(m["content"] for m in msg)
    for valore in ("Acmeitalia", "Zeta9000", "2031", "Scheda Zeta"):
        assert valore not in testo
    user = msg[1]["content"]
    assert "Tipo / type: scheda_tecnica_manuale" in user
    assert f"Lingua / language: {lingua}" in user
    assert "Emittente" not in user and "Anno / year" not in user and "Titolo / title" not in user


@pytest.mark.parametrize("tipo", V2.TIPI)
def test_prompt_senza_segnaposto_residui(tipo):
    passaggi = [("Passage A (page 3)", "a"), ("Passage B (page 9)", "b")]
    if tipo != "multihop2":
        passaggi = [("", "a")]
    for lg in ("it", "en"):
        sis = V2.messaggi_p4(tipo, lg, 2, tipo_documento="x", passaggi=passaggi)[0]["content"]
        for segnaposto in ("{n}", "{minc}", "{maxc}", "{altra_lingua}"):
            assert segnaposto not in sis
        assert '{"domande"' in sis  # il JSON del prompt resta intatto


def test_regole_p4_nel_prompt():
    en = V2.messaggi_p4("puntuale", "en", 3, tipo_documento="x", passaggi=[("", "a")])[0]["content"]
    it = V2.messaggi_p4("puntuale", "it", 3, tipo_documento="x", passaggi=[("", "a")])[0]["content"]
    assert "NEVER say which document" in en
    assert "Do not copy more than 3 consecutive words" in en
    assert "8-35 words" in en and "into Italian" in en
    assert "NON dire mai da quale documento" in it
    assert "Non copiare più di 3 parole consecutive" in it
    assert "8-35 parole" in it and "in inglese" in it


def test_multihop_etichette_e_tabella_etichetta():
    msg = V2.messaggi_p4(
        "multihop2",
        "it",
        2,
        tipo_documento="x",
        passaggi=[("Passage A (page 3)", "aaa"), ("Passage B (page 9)", "bbb")],
    )
    user = msg[1]["content"]
    assert "--- Passage A (page 3) ---" in user and "--- Passage B (page 9) ---" in user
    assert "citazione_a" in msg[0]["content"] and "citazione_b" in msg[0]["content"]
    tab = V2.messaggi_p4("tabella", "en", 1, tipo_documento="x", passaggi=[("", "riga")])[0]["content"]
    assert "LABEL" in tab and "TABLE" in tab


# ------------------------------------------------------------------------------- risposta


def test_coppie_p4_accetta_lo_schema_giusto():
    puntuale = {"domande": [{"domanda": "Q?", "citazione": "c", "domanda_alt": "A?"}]}
    assert V2.coppie_p4(puntuale, "puntuale") == [{"domanda": "Q?", "domanda_alt": "A?", "citazioni": ["c"]}]
    doppia = {"domande": [{"domanda": "Q?", "citazione_a": "a", "citazione_b": "b", "domanda_alt": "A?"}]}
    assert V2.coppie_p4(doppia, "multihop2") == [{"domanda": "Q?", "domanda_alt": "A?", "citazioni": ["a", "b"]}]
    assert V2.coppie_p4(doppia, "puntuale") == []  # lo schema doppio non vale come singolo
    assert V2.coppie_p4({"domande": [{"domanda": "Q?"}]}, "puntuale") == []


def test_valida_uscita_e_il_429_non_e_quota():
    # un 429 dentro una citazione o una nota non fa di un JSON valido un messaggio di quota
    out = '```json\n{"domande":[{"domanda":"Q?","citazione_a":"valore 429 kPa","citazione_b":"b","domanda_alt":"A?"}],"nota":"429"}\n```'
    assert V2.valida_uscita(out)
    assert V2.valida_uscita(out, "multihop2")
    assert not V2.valida_uscita(out, "puntuale")
    assert not V2.valida_uscita("You have hit your ChatGPT usage limit. Try again in ~87 min.")


def test_multihop_regole_di_legame_in_entrambe_le_lingue():
    passaggi = [("Passage A (page 3)", "aaa"), ("Passage B (page 9)", "bbb")]
    en = V2.messaggi_p4("multihop2", "en", 3, tipo_documento="x", passaggi=passaggi)[0]["content"]
    it = V2.messaggi_p4("multihop2", "it", 3, tipo_documento="x", passaggi=passaggi)[0]["content"]
    for frase in (
        "ONE coherent question that a real person would ask, not two questions joined by 'and'",
        "The two facts must be LINKED",
        "Do NOT invent arithmetic or comparisons that the passages do not support",
        'return an empty list {"domande": []}',
        "Write up to 3 question(s)",
    ):
        assert frase in en, frase
    for frase in (
        "UNA sola domanda coerente che una persona reale farebbe, non due domande unite da 'e'",
        "I due fatti devono essere COLLEGATI",
        "NON inventare calcoli o confronti che i passaggi non supportano",
        'restituisci una lista vuota {"domande": []}',
        "Scrivi fino a 3 domanda/e",
    ):
        assert frase in it, frase
    # le regole di legame stanno solo nel multihop: puntuale e tabella restano com'erano
    for tipo in ("puntuale", "tabella"):
        m = V2.messaggi_p4(tipo, "en", 3, tipo_documento="x", passaggi=[("", "a")])[0]["content"]
        assert "LINKED" not in m and "empty list" not in m


def test_lista_vuota_e_un_esito_valido_non_un_errore():
    vuota = '{"domande": []}'
    assert V2.valida_uscita(vuota, "multihop2")
    assert V2.valida_uscita(vuota)
    assert V2.valida_uscita("```json\n" + vuota + "\n```", "puntuale")
    assert V2.coppie_p4(V2.synth.estrai_json(vuota), "multihop2") == []
    # forme non valide restano invalide: niente chiave, chiave non-lista, testo libero
    assert not V2.valida_uscita('{"risposta": []}', "multihop2")
    assert not V2.valida_uscita('{"domande": "nessuna"}', "multihop2")
    assert not V2.valida_uscita("{}", "multihop2")
    assert not V2.valida_uscita("Nessuna domanda valida.", "multihop2")


def test_tipo_da_id():
    assert V2.tipo_da_id("abc-1-2-pun_G") == "puntuale"
    assert V2.tipo_da_id("abc-1-2-tab_G") == "tabella"
    assert V2.tipo_da_id("abc-1-2-3-4-mh_G") == "multihop2"


# ------------------------------------------------------------------------------- filtri


def test_domanda_tenuta_passa_tutti_i_filtri():
    assert _motivi(spans=[(0, len(CIT_OK))], in_tabella=[False]) == []


def test_nome_documento_emittente_titolo_anno():
    assert "nome_documento" in _motivi(domanda="Quale tensione dichiara Acmeitalia per il modulo?")
    assert "nome_documento" in _motivi(domanda="Quale tensione richiede il modulo zeta9000 a regime?")
    anno = "Quale tensione nominale è prevista per il modulo nel 2031?"
    assert "nome_documento" in _motivi(domanda=anno)
    assert "nome_documento" not in _motivi(domanda=anno, brano=BRANO_OK + " Nel 2031 il modulo cambia.")
    # parole generiche del titolo ("scheda", "tecnica") non identificano il documento da sole
    assert "nome_documento" not in _motivi(domanda="Quale tensione nominale richiede la scheda tecnica del modulo?")


def test_nome_documento_sigla_corta_e_forma_societaria():
    meta = {**META, "emittente": "Eni S.p.A.", "titolo": "Bilancio 2031"}
    assert V2.nome_documento("Quanto capitale ha dichiarato Eni nel periodo?", meta) == ["eni"]
    assert V2.nome_documento("Quanto capitale ha dichiarato la società nel periodo?", meta) == []


def test_copia_citazione_oltre_tre_parole():
    quattro = "Quale tensione nominale di 12 V in corrente continua serve al modulo?"
    tre = "Quale tensione nominale richiede il modulo per funzionare a regime?"
    assert "copia_citazione" in _motivi(domanda=quattro)
    assert "copia_citazione" not in _motivi(domanda=tre)


def test_copia_tabella_etichetta_e_numeri_non_contano():
    # la domanda nomina l'etichetta e i numeri della riga: non e' una copia
    dom = "Quali ricavi netti risultano nel 2023 con 1.234 e 1.100 per la colonna consolidata?"
    motivi = V2.motivi_di_scarto_p4(
        dom,
        [ROW],
        "it",
        tipo="tabella",
        meta=META,
        brano=ROW + " " + HEADER,
        spans=[(0, len(ROW))],
        in_tabella=[True],
        header_text=HEADER,
        domanda_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert "copia_citazione" not in motivi
    assert motivi == []


def test_non_autonoma_rimandi_al_passaggio():
    assert "non_autonoma" in _motivi(domanda="Secondo il passo, quale tensione è richiesta per il modulo?")
    assert "non_autonoma" in _motivi(domanda="Quale tensione è descritta in questa sezione del manuale?")
    assert "non_autonoma" in _motivi(domanda="What voltage does this section require for the module?")
    assert "non_autonoma" in _motivi(domanda="Quale valore è indicato nel passaggio A del documento?")
    assert "non_autonoma" in _motivi(domanda="Quale tensione è richiesta in questo documento per il modulo?")


def test_citazione_non_trovata_e_salti_non_distinti():
    assert "citazione_non_trovata" in _motivi(spans=[None])
    domanda = "Quale unità di comando richiede la pressione più alta tra i due impianti?"
    alt = "Which control unit requires the highest pressure between the two plants?"
    uguali = "Il parametro P3 dell'impianto Alfa0-3 è fissato a 103 kPa dal costruttore."
    stessa = V2.motivi_di_scarto_p4(
        domanda, [uguali, uguali], "it", tipo="multihop2", meta=META, brano="x",
        spans=[(10, 80), (200, 270)], domanda_alt=alt,
    )
    assert "salti_non_distinti" in stessa
    sovrapposte = V2.motivi_di_scarto_p4(
        domanda, [uguali, uguali.replace("P3", "P4")], "it", tipo="multihop2", meta=META, brano="x",
        spans=[(10, 80), (60, 130)], domanda_alt=alt,
    )
    assert "salti_non_distinti" in sovrapposte


def test_puntuale_su_riga_di_tabella_e_tabella_fuori_tabella():
    assert "riga_di_tabella_in_puntuale" in _motivi(spans=[(0, len(CIT_OK))], in_tabella=[True])
    motivi = V2.motivi_di_scarto_p4(
        "Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        [ROW],
        "it",
        tipo="tabella",
        meta=META,
        brano=ROW + " " + HEADER,
        spans=[(0, len(ROW))],
        in_tabella=[False],
        header_text=HEADER,
        domanda_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert "non_riga_di_tabella" in motivi


def test_intestazione_mancante():
    motivi = V2.motivi_di_scarto_p4(
        "Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        [ROW],
        "it",
        tipo="tabella",
        meta=META,
        brano=ROW,
        spans=[(0, len(ROW))],
        in_tabella=[True],
        header_text=None,
        domanda_alt="Which net revenues appear in 2023 for the consolidated column?",
    )
    assert motivi == ["intestazione_mancante"]


def test_lunghezze_forma_e_traduzione():
    assert "lunghezza_domanda" in _motivi(domanda="Quale tensione serve?")  # 3 parole
    assert "non_interrogativa" in _motivi(domanda="Quale tensione nominale deve avere il modulo di alimentazione a regime.")
    assert "lunghezza_citazione" in _motivi(citazioni=("breve",))
    assert "traduzione_mancante" in _motivi(domanda_alt=None)
    assert "traduzione_non_nell_altra_lingua" in _motivi(domanda_alt="Quale tensione nominale deve avere il modulo?")
    assert "lingua_sbagliata" in _motivi(domanda="Which nominal voltage must the power supply module have at steady state?")


def test_doppione_e_frammento():
    assert "duplicata" in _motivi(visti={V2.chiave_domanda(DOM_OK)})
    assert "frammento" in _motivi(citazioni=("12 34 56 78 90 11 22 33 44 55 66 77 88 99 00",))


def test_sovrapposizione_lessicale_in_intervallo():
    s = V2.sovrapposizione_p4(DOM_OK, [CIT_OK])
    assert 0.0 < s <= 1.0


# -------------------------------------------------------------------------------- multihop


def _testo_multihop(extra: dict[int, str], pagine=range(2, 10), indice=()) -> str:
    """Pagine di circa 1.800 caratteri (una finestra ciascuna con 1.000 token); ``extra`` aggiunge termini rari."""
    pezzi = []
    for n in pagine:
        if n in indice:
            corpo = "\n".join(f"{i}.1 Capitolo numero {i} ........ {10 + i}" for i in range(1, 31))
        else:
            corpo = " ".join(f"voce{n}k{k}" for k in range(180))
        pezzi.append(f"[[pagina {n}]]\n{extra.get(n, '')} {corpo}.\n")
    return "".join(pezzi)


def _doc(testo: str) -> synth.DocumentoSintesi:
    return synth.DocumentoSintesi(doc_id="c" * 16, testo=testo, meta=dict(META), lingua="it", split="dev")


def test_coppie_multihop_termini_rari_e_distanza():
    testo = _testo_multihop({2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 4: "Quorvex Tenax"})
    coppie = V2.coppie_multihop(_doc(testo), 6, 0)
    assert len(coppie) == 1
    fa, fb, termini = coppie[0]
    assert fa.pagine == (2, 2) and fb.pagine == (6, 6)
    assert fb.start - fa.end >= V2.DISTANZA_MULTIHOP
    assert {"zanetti", "ferromag"} <= set(termini)
    assert V2.coppie_multihop(_doc(testo), 6, 0) == coppie  # deterministica con il seme


def test_coppie_multihop_scarta_indici_distanza_e_pagine_vicine():
    testo = _testo_multihop(
        {2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 8: "Zanetti Ferromag 4400"}, indice=(8,)
    )
    coppie = V2.coppie_multihop(_doc(testo), 6, 0)
    assert all(8 not in (fa.pagine[0], fb.pagine[0]) for fa, fb, _ in coppie)
    # due pagine vicine con gli stessi termini: meno di 3.000 caratteri fra i passaggi
    vicine = _testo_multihop({2: "Zanetti Ferromag 4400", 3: "Zanetti Ferromag 4400"}, pagine=range(2, 4))
    assert V2.coppie_multihop(_doc(vicine), 6, 0) == []


def test_coppie_multihop_massimo_e_una_sola_coppia_per_finestra():
    testo = _testo_multihop({2: "Zanetti Ferromag 4400", 6: "Zanetti Ferromag 4400", 3: "Quorvex Tenax", 7: "Quorvex Tenax"})
    assert len(V2.coppie_multihop(_doc(testo), 1, 0)) == 1
    tutte = V2.coppie_multihop(_doc(testo), 10, 0)
    assert len(tutte) == 2
    usate = [x for c in tutte for x in (c[0].start, c[1].start)]
    assert len(usate) == len(set(usate))


# --------------------------------------------------------------------------------- record


def test_record_puntuale_ha_i_campi_richiesti():
    fin = synth.Finestra("abc", 10, 200, (3, 4))
    args = {
        "run": "r", "split": "dev", "doc_id": "abc", "lingua": "it", "tipo": "puntuale",
        "domanda": DOM_OK, "domanda_alt": ALT_OK, "testi": [CIT_OK], "spans": [(10, 100)], "finestre": [fin],
    }  # fmt: skip
    rec = V2.record_p4(**args)
    assert rec["qid"].startswith("v2-dev-") and len(rec["qid"]) == len("v2-dev-") + 10
    assert rec["type"] == "puntuale" and rec["hops"] == 1 and rec["prompt"] == "p4"
    assert rec["generator"] == "luna" and rec["split"] == "dev" and rec["doc_id"] == "abc"
    assert rec["lingua"] == "it" and rec["lingua_alt"] == "en" and rec["question_alt"] == ALT_OK
    assert rec["answer_char_spans"] == [[10, 100]] and rec["hop_spans"] == [[10, 100]]
    assert rec["header_char_spans"] == [] and rec["header_text"] is None
    assert rec["answer_text"] == CIT_OK and rec["answer_texts"] == [CIT_OK]
    assert rec["finestra"] == [10, 200] and rec["pagine"] == [3, 4]
    assert "pagine_hop" not in rec
    assert 0.0 <= rec["sovrapposizione_lessicale"] <= 1.0
    assert V2.record_p4(**args)["qid"] == rec["qid"]  # stabile a parita' di input


def test_record_tabella_ha_intestazione_negli_span():
    fin = synth.Finestra("abc", 0, 300, (5, 5))
    rec = V2.record_p4(
        run="r", split="dev", doc_id="abc", lingua="it", tipo="tabella",
        domanda="Quali ricavi netti risultano nel 2023 per la colonna consolidata?",
        domanda_alt="Which net revenues appear in 2023 for the consolidated column?",
        testi=[ROW], spans=[(130, 160)], finestre=[fin], header_span=(100, 130), header_text="Ricavi netti 2023 2022",
    )  # fmt: skip
    assert rec["answer_char_spans"] == [[130, 160], [100, 130]]
    assert rec["hop_spans"] == [[130, 160]]
    assert rec["header_char_spans"] == [[100, 130]]
    assert rec["header_text"] == "Ricavi netti 2023 2022"
    assert rec["type"] == "tabella"


def test_record_multihop_ha_due_passaggi():
    fa = synth.Finestra("abc", 0, 3000, (3, 3))
    fb = synth.Finestra("abc", 6000, 9000, (7, 8))
    rec = V2.record_p4(
        run="r", split="dev", doc_id="abc", lingua="it", tipo="multihop2",
        domanda="Quale unità di comando richiede la pressione più alta tra i due impianti?",
        domanda_alt="Which control unit requires the highest pressure between the two plants?",
        testi=["primo fatto del passaggio A", "secondo fatto del passaggio B"],
        spans=[(10, 40), (6100, 6140)], finestre=[fa, fb],
    )  # fmt: skip
    assert rec["type"] == "multihop2" and rec["hops"] == 2
    assert rec["answer_char_spans"] == [[10, 40], [6100, 6140]]
    assert rec["hop_spans"] == [[10, 40], [6100, 6140]]
    assert rec["header_char_spans"] == []
    assert rec["answer_texts"] == ["primo fatto del passaggio A", "secondo fatto del passaggio B"]
    assert rec["answer_text"] == "primo fatto del passaggio A secondo fatto del passaggio B"
    assert rec["pagine_hop"] == [[3, 3], [7, 8]] and rec["pagine"] == [3, 8]
    assert rec["finestra"] == [0, 3000] and rec["finestre_hop"] == [[0, 3000], [6000, 9000]]


# ----------------------------------------------------------------------------------- runner


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("genera_luna_v2_test", RADICE / "scripts" / "genera_luna_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IT_TRAIN = "a" * 16
IT_DEV = "d" * 16
EN_DEV = "e" * 16
TEST_SIGILLATO = "f" * 16
CONTROLLO_FACILE = "1" * 16
ESCLUSO = "9" * 16
RIGHE_FILLER = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)
DOM_IT = "Quale pressione deve avere l'unità di comando dell'impianto a regime?"
DOM_EN = "Which pressure must the control unit of the plant have at steady state?"
DOM_MH_IT = "Quale unità di comando richiede la pressione più alta tra i due impianti?"
DOM_MH_EN = "Which control unit requires the highest pressure between the two plants?"


def _testo_parametri(k: int) -> str:
    pezzi = []
    for n in range(8):
        riga = (
            f"Il parametro P{n} dell'impianto Alfa{k}-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        corpo = "\n".join((*RIGHE_FILLER, riga, *RIGHE_FILLER, *RIGHE_FILLER))
        pezzi.append(f"[[pagina {n}]]\n{corpo}\n")
    return "".join(pezzi)


def _riga_parametro(testo: str) -> str:
    return re.search(r"Il parametro P\d+ .*?nel 2023\.", testo).group(0)


class Finto:
    """Esecutore finto: citazioni letterali prese dal passaggio, nessuna chiamata a un modello."""

    def __init__(self, con_429: bool = False, fallisce: bool = False, vuota_mh: bool = False):
        self.chiamate: list[str] = []
        self.con_429, self.fallisce, self.vuota_mh = con_429, fallisce, vuota_mh

    def _risposta(self, c: dict) -> str:
        p = c["prompt"]
        lingua = re.search(r"Lingua / language: (\w+)", p).group(1)
        if "--- Passage A" in p:
            a = _riga_parametro(p.split("--- Passage A")[1])
            b = _riga_parametro(p.split("--- Passage B")[1])
            dom = DOM_MH_IT if lingua == "it" else DOM_MH_EN
            alt = DOM_MH_EN if lingua == "it" else DOM_MH_IT
            obj = {"domande": [{"domanda": dom, "citazione_a": a, "citazione_b": b, "domanda_alt": alt}]}
            if self.vuota_mh:  # nessun legame naturale fra A e B: lista vuota, non un errore
                obj = {"domande": []}
            if self.con_429:  # un 429 dentro l'uscita: non e' un messaggio di quota
                obj["nota"] = "valore 429"
        else:
            brano = p.split("--- BRANO / PASSAGE ---\n")[1]
            dom = DOM_IT if lingua == "it" else DOM_EN
            alt = DOM_EN if lingua == "it" else DOM_IT
            obj = {"domande": [{"domanda": dom, "citazione": _riga_parametro(brano), "domanda_alt": alt}]}
        return "```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"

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
    """Corpo piccolo: train (con un doc escluso e un controllo_facile), dev it + en, test sigillato (mai letto)."""
    estratti = tmp_path / "extracted"
    righe = [
        (IT_TRAIN, "train", "principale", "it", "Beta Industriale"),
        (CONTROLLO_FACILE, "train", "controllo_facile", "en", "Beta Industriale"),
        (ESCLUSO, "train", "principale", "it", "Beta Industriale"),
        (IT_DEV, "dev", "principale", "it", "Beta Industriale"),
        (EN_DEV, "dev", "principale", "en", "Beta Industriale"),
        (TEST_SIGILLATO, "test", "principale", "it", "Beta Industriale"),
    ]
    (tmp_path / "splits").mkdir()
    with (tmp_path / "splits" / "documents.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "split", "ruolo", "tipo", "lingua", "emittente", "gruppo", "pagine", "path"])
        for i, (doc, split, ruolo, lingua, emittente) in enumerate(righe):
            tipo = "contratto" if ruolo == "controllo_facile" else "scheda_tecnica_manuale"
            w.writerow([doc, split, ruolo, tipo, lingua, emittente, f"g-{i}", 8, "x.pdf"])
    for doc in (IT_TRAIN, ESCLUSO, IT_DEV, EN_DEV, TEST_SIGILLATO, CONTROLLO_FACILE):
        (estratti / doc).mkdir(parents=True)
        (estratti / doc / "text.txt").write_text(_testo_parametri(k=len(doc)), encoding="utf-8")
    manifest = [
        {"doc_id": d, "emittente": "Beta Industriale", "titolo": "Scheda tecnica", "anno": 2023, "tipo": "scheda_tecnica_manuale"}
        for d in (IT_TRAIN, ESCLUSO, IT_DEV, EN_DEV, TEST_SIGILLATO)
    ]
    (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    (tmp_path / "splits" / "esclusi_estrazione.json").write_text(
        json.dumps({"esclusi": {ESCLUSO: "senza testo"}}), encoding="utf-8"
    )
    monkeypatch.setattr(runner, "MANIFEST", tmp_path / "manifest.jsonl")
    monkeypatch.setattr(runner, "DOCUMENTI", tmp_path / "splits" / "documents.csv")
    monkeypatch.setattr(runner, "ESCLUSI", tmp_path / "splits" / "esclusi_estrazione.json")
    monkeypatch.setattr(runner, "ESTRATTI", estratti)
    monkeypatch.setattr(runner, "DEV_V1", tmp_path / "dev_v1_assente.jsonl")
    monkeypatch.setattr(runner, "OUT_ROOT", tmp_path / "synth-v2")

    def coppie_finte(documento, max_coppie, seme, *, token_passaggio=V2.TOKEN_PASSAGGIO, distanza=V2.DISTANZA_MULTIHOP):
        # la selezione vera e' testata sopra: qui due passaggi qualunque dello stesso documento
        fin = synth.finestre_documento(documento.doc_id, documento.testo, token_finestra=token_passaggio)
        return [(fin[0], fin[-1], ("x", "y"))][:max_coppie] if len(fin) >= 2 else []

    monkeypatch.setattr(V2, "coppie_multihop", coppie_finte)
    return tmp_path


def _args(corpo, run, *extra, tipo="tutti", split="dev"):
    return [
        "esegui", "--split", split, "--tipo", tipo, "--run", run,
        "--out-root", str(corpo / "synth-v2"),
        "--token-finestra", "400", "--domande-per-finestra", "2",
        *extra,
    ]  # fmt: skip


def _cartella(corpo, run):
    return corpo / "synth-v2" / f"dev-p4-luna-{run}"


def _domande(corpo, run):
    return synth._leggi_jsonl(_cartella(corpo, run) / f"dev-p4-luna-{run}.jsonl")  # noqa: SLF001


def test_test_sigillato_rifiutato_prima_di_leggere(corpo, runner, monkeypatch):
    def non_leggere(*a, **k):
        raise AssertionError("letto un documento prima del gate")

    monkeypatch.setattr(runner, "carica_documenti", non_leggere)
    out = str(corpo / "synth-v2")
    assert runner.main(["esegui", "--split", "test", "--tipo", "tutti", "--run", "t", "--out-root", out, "--dry-run"]) == 2
    assert runner.main(["ricostruisci", "--split", "test", "--tipo", "tutti", "--run", "t", "--out-root", out]) == 2
    assert runner.main(["stima", "--split", "test", "--tipo", "tutti", "--run", "t", "--out-root", out]) == 2
    assert not (corpo / "synth-v2").exists()


def test_disgiunzione_dev_da_train(corpo, runner):
    righe = (corpo / "splits" / "documents.csv").read_text("utf-8")
    righe += f"{IT_DEV},train,principale,scheda_tecnica_manuale,it,Beta Industriale,g-x,8,x.pdf\n"
    (corpo / "splits" / "documents.csv").write_text(righe, encoding="utf-8")
    with pytest.raises(ValueError, match="presenti in altri split"):
        runner.insiemi_documenti("dev")


def test_documenti_di_dev_e_train_come_atteso(corpo, runner):
    principali, altri = runner.insiemi_documenti("dev")
    assert {r["doc_id"] for r in principali} == {IT_DEV, EN_DEV}
    assert {IT_TRAIN, CONTROLLO_FACILE, TEST_SIGILLATO} <= altri
    principali_tr, altri_tr = runner.insiemi_documenti("train")
    assert {r["doc_id"] for r in principali_tr} == {IT_TRAIN}  # niente controllo_facile, niente escluso
    assert {IT_DEV, EN_DEV} <= altri_tr


def test_dry_run_non_chiama_ne_scrive(corpo, runner, capsys):
    f = Finto(fallisce=True)
    assert runner.main(_args(corpo, "prova", "--dry-run"), esecutore=f) == 0
    out = capsys.readouterr().out
    assert not f.chiamate
    assert "puntuale" in out and "tabella" in out and "multihop2" in out
    assert "nessuna chiamata" in out
    assert not (corpo / "synth-v2" / "dev-p4-luna-prova").exists()


def test_esegui_produce_domande_e_riprende_dalla_cache(corpo, runner):
    f = Finto()
    assert runner.main(_args(corpo, "giro", "--max-finestre", "9", "--max-parallel", "4"), esecutore=f) == 0
    cart = _cartella(corpo, "giro")
    domande = _domande(corpo, "giro")
    assert domande, "nessuna domanda tenuta"
    assert all(q["qid"].startswith("v2-dev-") and q["prompt"] == "p4" and q["generator"] == "luna" for q in domande)
    assert {q["doc_id"] for q in domande} <= {IT_DEV, EN_DEV}
    assert {q["type"] for q in domande} <= set(V2.TIPI)
    assert (cart / "run.json").is_file() and (cart / "riepilogo.json").is_file()
    riepilogo = json.loads((cart / "riepilogo.json").read_text("utf-8"))
    assert set(riepilogo["per_tipo"]) <= set(V2.TIPI)
    assert {"tasso_di_tenuta", "motivi_di_scarto", "sovrapposizione_lessicale_media"} <= set(riepilogo)
    prima = [q["qid"] for q in domande]
    chiamate_prima = len(f.chiamate)
    f2 = Finto(fallisce=True)  # ripresa: tutto dalla cache, nessuna chiamata
    assert runner.main(_args(corpo, "giro", "--max-finestre", "9", "--max-parallel", "4"), esecutore=f2) == 0
    assert not f2.chiamate and chiamate_prima > 0
    assert [q["qid"] for q in _domande(corpo, "giro")] == prima


def test_quota_con_429_nel_multihop_non_ferma_il_run(corpo, runner):
    f = Finto(con_429=True)
    assert runner.main(_args(corpo, "quota", "--max-finestre", "9"), esecutore=f) == 0
    cart = _cartella(corpo, "quota")
    assert not (cart / "lavoro" / "PAUSA.json").exists()
    righe_cache = (cart / "lavoro" / "cache.jsonl").read_text("utf-8").splitlines()
    assert len(righe_cache) == len(f.chiamate)  # ogni risposta, multihop compreso, e' in cache


def test_tipo_cambiato_nel_run_e_rifiutato(corpo, runner):
    assert runner.main(_args(corpo, "cambio", "--max-finestre", "3", tipo="puntuale"), esecutore=Finto()) == 0
    assert runner.main(_args(corpo, "cambio", "--max-finestre", "3", tipo="tutti"), esecutore=Finto(fallisce=True)) == 1


def test_ricostruisci_e_stima_senza_chiamate(corpo, runner):
    assert runner.main(_args(corpo, "rico", "--max-finestre", "9"), esecutore=Finto()) == 0
    prima = _domande(corpo, "rico")
    base = ["--split", "dev", "--tipo", "tutti", "--run", "rico", "--out-root", str(corpo / "synth-v2")]
    ricostr = ["ricostruisci", *base, "--token-finestra", "400", "--domande-per-finestra", "2", "--max-finestre", "9"]
    assert runner.main(ricostr) == 0
    assert _domande(corpo, "rico") == prima
    assert runner.main(["stima", *base, "--target", "100"]) == 0
    assert (_cartella(corpo, "rico") / "stima.json").is_file()


def test_max_parallel_fuori_limite(corpo, runner):
    assert runner.main(_args(corpo, "par", "--dry-run", "--max-parallel", "60"), esecutore=Finto(fallisce=True)) == 2
    assert runner.main(_args(corpo, "par", "--dry-run", "--max-parallel", "0"), esecutore=Finto(fallisce=True)) == 2


def test_lista_vuota_nel_runner_non_pesa_sull_interruttore(runner, corpo):
    assert runner.valida_compito("abc-1-2-3-4-mh_G", '{"domande": []}')
    assert runner.valida_compito("abc-1-2-pun_G", '{"domande": []}')
    assert not runner.valida_compito("abc-1-2-3-4-mh_G", "testo libero")


def test_multihop_con_lista_vuota_esegue_senza_pausa(corpo, runner, monkeypatch):
    f = Finto(vuota_mh=True)
    assert runner.main(_args(corpo, "vuota", "--max-finestre", "9", tipo="multihop2"), esecutore=f) == 0
    cart = _cartella(corpo, "vuota")
    assert f.chiamate and not (cart / "lavoro" / "PAUSA.json").exists()
    registro = [json.loads(r) for r in (cart / "lavoro" / "registro.jsonl").read_text("utf-8").splitlines()]
    assert registro and all(r["valida"] for r in registro)  # la lista vuota e' un'uscita interpretabile
    assert _domande(corpo, "vuota") == []


# ----------------------------------------------------------------------------- p4t (training)

# Passaggi e contesto della regressione: gli hash sotto sono stati presi PRIMA di introdurre p4t. Il prompt p4 deve
# restare identico carattere per carattere (messaggi json con sort_keys, e prompt intero come viene chiavato in cache).
PASSAGGI_REG = {
    "puntuale": [("", "Il modulo richiede una tensione nominale di 12 V in corrente continua per il collaudo. Altro testo.")],
    "tabella": [("", "Ricavi netti 1.234 1.100\nCosti operativi 500 480")],
    "multihop2": [
        ("Passage A (page 3)", "Il parametro P1 dell'impianto e' fissato a 101 kPa."),
        ("Passage B (page 9)", "Il limite P1 per il collaudo e' 120 kPa nel 2023."),
    ],
}
CONTESTO_REG = ["Capitolo 2", "Sezione 3.1"]
HASH_P4 = {  # chiave: tipo-lingua-numero_contesto -> (sha256 messaggi, sha256 prompt)
    "puntuale-it-0": ("f860cee528f7fccb2259d936ddbb1e5f552cd717c3fc455ae8a025e4ebd7a2f9", "5c08aaae63c1fe86ba9ee6b5bbff1c755c1f50de23fcfc0db28f8f8654603cd9"),
    "puntuale-it-2": ("dff1772cb3088deb45830b999cfd9c6238a21237a869cd734ae25dce85ae4d9e", "8169435d104d30a651a19b0c1c803dc78689b7d14ae53810f61b68eb8f3b3402"),
    "puntuale-en-0": ("108660870ef042d51109ce887504e297631e788f97928b3a7028ea384452abe4", "9085613c8ffd0341eeca7e4909118a5f7622f1820750032c2132f896b9c720cc"),
    "puntuale-en-2": ("be85405d6010f7a5e8c439e59efc32cc663dd98a228bf8056ff94a7e1de89534", "089f9f8449e4e96c8ca61e27efce106caebd8d337f61260a5796fdac5f2d2b2c"),
    "tabella-it-0": ("4c6e7ae31d2d7dc974561852f1c0999f63ea3f5d9d35e9e6b3f9673d69926487", "63665f216b0e0a777ae4cebd15d41a0c649bb4e30b905f889da0e3a0375aaf91"),
    "tabella-it-2": ("120e8a8ccd71c887921f68da49e6e3524ed2cb911b7c7570de7de0568368a28c", "09caec29f1e21b32375bebc15d4ff7091ec5a05a3bc3c3affafbe7b4e7b445a3"),
    "tabella-en-0": ("df36d1a082a396933de437cc4ec8be0610553bcb63fd7beaa704caf4079501c6", "a5d4d710dce194d075cf2474369915a14c185e68284edcf936558c8fec033ea0"),
    "tabella-en-2": ("584fdc490bc7cce9dd36d1414bee0bcc9e95a51d00d80deb2641b95ba2a443dd", "8a02f081ac1f232074c27f5ddd5adbc7f2fa58aa3f2f767420ed99819b8815ef"),
    "multihop2-it-0": ("49dded687cd8fa2d1df84f157261d2c3e00f83859b273d480c2e4fe297919808", "d927736f13178791ae62f3ec565d1b4e114913d088d220bfc2ba681bbd0ed96a"),
    "multihop2-it-2": ("f065f18257cfb4ce41ef38b595296868c499bc4d72e5d373b0086f8317735179", "3d3b9cb67b5148e07445c77f759d8b72d09ca9cfc1b3ef031b802f59722c7dad"),
    "multihop2-en-0": ("7489531c2107f4e1b8c2a4bb341ceada8487907fb20c41dbb5ae8dfbf4e8599b", "93fabbcee6ab1af0e6719f010b44803331cef8dcb8a28bfabf7b9be60e810192"),
    "multihop2-en-2": ("69fe9210e0ecef2e100d4389eadf94c7a19848b42a6fddfefe31829f464059f5", "6756efddbc934abea9ff07fcc1a7d0097c54a5f14d74a73bba64ee01bb351536"),
}  # fmt: skip


def _kw(tipo: str, lingua: str, nctx: int) -> dict:
    return {
        "tipo": tipo,
        "lingua": lingua,
        "n": 3,
        "tipo_documento": "scheda_tecnica_manuale",
        "passaggi": PASSAGGI_REG[tipo],
        "contesto": CONTESTO_REG[:nctx],
    }


def _sha(testo: str) -> str:
    return hashlib.sha256(testo.encode()).hexdigest()


def _sistema(tipo: str, lingua: str, prompt: str) -> str:
    return V2.messaggi_p4(**_kw(tipo, lingua, 0), prompt=prompt)[0]["content"]


@pytest.mark.parametrize("chiave", sorted(HASH_P4))
def test_p4_invariato_rispetto_a_prima_di_p4t(chiave):
    tipo, lingua, nctx = chiave.split("-")
    kw = _kw(tipo, lingua, int(nctx))
    msg = V2.messaggi_p4(**kw)
    assert _sha(json.dumps(msg, ensure_ascii=False, sort_keys=True)) == HASH_P4[chiave][0]
    assert V2.messaggi_p4(**kw, prompt="p4") == msg  # il default e' p4
    assert _sha(V2.prompt_p4(**kw)) == HASH_P4[chiave][1]


def test_record_p4_porta_il_prompt():
    fa = synth.Finestra("abc", 0, 3000, (3, 3))
    base = {
        "run": "r", "split": "dev", "doc_id": "abc", "lingua": "it", "tipo": "puntuale",
        "domanda": DOM_OK, "domanda_alt": ALT_OK, "testi": [CIT_OK], "spans": [(10, 40)], "finestre": [fa],
    }  # fmt: skip
    assert V2.record_p4(**base)["prompt"] == "p4"
    assert V2.record_p4(**base, prompt="p4t")["prompt"] == "p4t"


def test_prompt_sconosciuto_rifiutato():
    with pytest.raises(ValueError, match="prompt sconosciuto"):
        V2.messaggi_p4(**_kw("puntuale", "it", 0), prompt="p5")
    with pytest.raises(ValueError, match="prompt sconosciuto"):
        V2.prompt_p4(**_kw("puntuale", "it", 0), prompt="p5")


@pytest.mark.parametrize("tipo", V2.TIPI)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_p4t_cambia_solo_il_messaggio_di_sistema(tipo, lingua):
    a = V2.messaggi_p4(**_kw(tipo, lingua, 2), prompt="p4")
    b = V2.messaggi_p4(**_kw(tipo, lingua, 2), prompt="p4t")
    assert a[1] == b[1]  # messaggio utente identico: tipo, lingua, contesto e passaggi
    assert a[0]["content"] != b[0]["content"]
    assert [m["role"] for m in b] == ["system", "user"]


# vincoli di p4 che p4t deve ripetere con altre parole: stessa frase chiave in entrambi
COMUNI = {
    "it": (
        "'il brano', 'il testo', 'questa sezione', 'sopra', 'sotto', 'questo documento'",
        "nome dell'emittente",
        "titolo del documento",
        "anno dell'edizione",
        "8-35 parole",
        "'?'",
        "carattere per carattere",
    ),
    "en": (
        "'the passage', 'the text', 'this section', 'above', 'below', 'this document'",
        "document title",
        "8-35 words",
        "'?'",
    ),
}
SOGLIA_3 = {
    "it": {"p4": "3 parole consecutive", "p4t": "3 parole di fila"},
    "en": {"p4": "3 consecutive words", "p4t": "3 words in a row"},
}


@pytest.mark.parametrize("prompt", ["p4", "p4t"])
@pytest.mark.parametrize("tipo", V2.TIPI)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_vincoli_di_p4_presenti_anche_in_p4t(tipo, lingua, prompt):
    s = _sistema(tipo, lingua, prompt)
    for frase in COMUNI[lingua]:
        assert frase in s, frase
    assert SOGLIA_3[lingua][prompt] in s  # soglia di copia: 3 parole
    if tipo == "multihop2":
        assert ("'passaggio A', 'passaggio B'" if lingua == "it" else "'passage A', 'passage B'") in s
    else:
        assert "passaggio A" not in s and "passage A" not in s
    for segnaposto in ("{n}", "{minc}", "{maxc}", "{altra_lingua}"):
        assert segnaposto not in s
    assert str(synth.MIN_CITAZIONE) in s and str(synth.MAX_CITAZIONE) in s
    chiavi = set(re.findall(r'"(\w+)":', s))  # schema JSON: stesse chiavi di output in p4 e p4t
    attese = {"domande", "domanda", "domanda_alt", "citazione_a", "citazione_b"} if tipo == "multihop2" else {"domande", "domanda", "domanda_alt", "citazione"}
    assert chiavi == attese


def _quadrigrammi(testo: str) -> set[tuple[str, ...]]:
    w = re.findall(r"\w+", testo.lower())
    return {tuple(w[i : i + 4]) for i in range(len(w) - 3)}


def _prosa_regole(sistema: str) -> str:
    """Le regole numerate, dalla (1) fino allo schema JSON: la parte riscritta in p4t (il resto e' fisso)."""
    return re.search(r"\(1\) .*?(?=Rispondi SOLO|Output ONLY)", sistema, re.S).group(0)


@pytest.mark.parametrize("tipo", V2.TIPI)
@pytest.mark.parametrize("lingua", ["it", "en"])
def test_p4t_parole_e_ordine_diversi_da_p4(tipo, lingua):
    p4 = _quadrigrammi(_prosa_regole(_sistema(tipo, lingua, "p4")))
    t = _quadrigrammi(_prosa_regole(_sistema(tipo, lingua, "p4t")))
    # quadrigrammi di p4t gia' presenti in p4: restano le forme vietate, le soglie e i valori fissi dei vincoli.
    # Misurato dopo la riscrittura: massimo 0,105 (en, multihop2); soglia 0,12.
    assert len(p4 & t) / len(t) < 0.12


def test_p4t_chiave_di_cache_diversa_da_p4():
    p4 = V2.prompt_p4(**_kw("puntuale", "it", 2), prompt="p4")
    t = V2.prompt_p4(**_kw("puntuale", "it", 2), prompt="p4t")
    assert RR.chiave_cache(R.MODELLO_LUNA, "low", p4) != RR.chiave_cache(R.MODELLO_LUNA, "low", t)


# ------------------------------------------------------------------------ runner con --prompt p4t


def test_nome_run_segue_il_prompt(runner):
    assert runner.nome_run(argparse.Namespace(split="train", run="x", prompt="p4t")) == "train-p4t-luna-x"
    assert runner.nome_run(argparse.Namespace(split="train", run="x", prompt="p4")) == "train-p4-luna-x"
    assert runner.nome_run(argparse.Namespace(split="train", run="x", prompt=None)) == "train-p4-luna-x"


def test_prompt_non_ammesso_dal_parser(corpo, runner):
    with pytest.raises(SystemExit):
        runner.main(_args(corpo, "x", "--prompt", "p5", "--dry-run"))


def test_dry_run_p4t_non_chiama_ne_scrive(corpo, runner, capsys):
    f = Finto(fallisce=True)
    assert runner.main(_args(corpo, "prova", "--dry-run", "--prompt", "p4t"), esecutore=f) == 0
    out = capsys.readouterr().out
    assert not f.chiamate and "prompt: p4t" in out and "nessuna chiamata" in out
    assert not (corpo / "synth-v2").exists()


def test_test_sigillato_rifiutato_anche_con_p4t(corpo, runner, monkeypatch):
    def non_leggere(*a, **k):
        raise AssertionError("letto un documento prima del gate")

    monkeypatch.setattr(runner, "carica_documenti", non_leggere)
    out = str(corpo / "synth-v2")
    base = ["--split", "test", "--tipo", "tutti", "--run", "t", "--out-root", out]
    assert runner.main(["esegui", *base, "--prompt", "p4t", "--dry-run"]) == 2
    assert runner.main(["ricostruisci", *base]) == 2
    assert runner.main(["stima", *base, "--prompt", "p4t"]) == 2
    assert not (corpo / "synth-v2").exists()


def test_esegui_p4t_scrive_nella_cartella_p4t(corpo, runner):
    f = Finto()
    assert runner.main(_args(corpo, "giro", "--max-finestre", "9", "--max-parallel", "4", "--prompt", "p4t"), esecutore=f) == 0
    cart = corpo / "synth-v2" / "dev-p4t-luna-giro"
    assert not (corpo / "synth-v2" / "dev-p4-luna-giro").exists()
    assert f.chiamate  # nessuna risposta riusata dalla cache di p4
    domande = synth._leggi_jsonl(cart / "dev-p4t-luna-giro.jsonl")  # noqa: SLF001
    assert domande and all(q["prompt"] == "p4t" and q["qid"].startswith("v2-dev-") for q in domande)
    assert json.loads((cart / "run.json").read_text("utf-8"))["prompt"] == "p4t"
    tentativi = synth._leggi_jsonl(cart / "dev-p4t-luna-giro.tentativi.jsonl")  # noqa: SLF001
    assert tentativi and all(r["versione"] == "p4t" for r in tentativi)
    assert json.loads((cart / "riepilogo.json").read_text("utf-8"))["prompt"] == "p4t"


def test_ricostruisci_e_stima_senza_prompt_leggono_il_run(corpo, runner):
    assert runner.main(_args(corpo, "ric", "--max-finestre", "9", "--prompt", "p4t"), esecutore=Finto()) == 0
    cart = corpo / "synth-v2" / "dev-p4t-luna-ric"
    prima = synth._leggi_jsonl(cart / "dev-p4t-luna-ric.jsonl")  # noqa: SLF001
    base = ["--split", "dev", "--tipo", "tutti", "--run", "ric", "--out-root", str(corpo / "synth-v2")]
    rico = ["--token-finestra", "400", "--domande-per-finestra", "2", "--max-finestre", "9"]
    assert runner.main(["ricostruisci", *base, *rico]) == 0  # il prompt viene da run.json, non dal default p4
    assert synth._leggi_jsonl(cart / "dev-p4t-luna-ric.jsonl") == prima  # noqa: SLF001
    assert runner.main(["stima", *base, "--target", "100"]) == 0
    assert (cart / "stima.json").is_file()
    assert not (corpo / "synth-v2" / "dev-p4-luna-ric").exists()


def test_run_in_p4_e_p4t_ambiguo_senza_prompt(corpo, runner):
    for p in ("p4", "p4t"):
        assert runner.main(_args(corpo, "amb", "--max-finestre", "9", "--prompt", p), esecutore=Finto()) == 0
    base = ["--split", "dev", "--tipo", "tutti", "--run", "amb", "--out-root", str(corpo / "synth-v2")]
    assert runner.main(["stima", *base]) == 1  # esiste in entrambe: serve --prompt
    assert runner.main(["stima", *base, "--prompt", "p4t"]) == 0


def test_stima_con_prompt_sbagliato_non_trova_il_run(corpo, runner):
    assert runner.main(_args(corpo, "solo", "--max-finestre", "9", "--prompt", "p4t"), esecutore=Finto()) == 0
    base = ["--split", "dev", "--tipo", "tutti", "--run", "solo", "--out-root", str(corpo / "synth-v2")]
    assert runner.main(["stima", *base, "--prompt", "p4"]) == 1


def test_run_json_senza_prompt_vale_come_p4(corpo, runner):
    assert runner.main(_args(corpo, "vecchio", "--max-finestre", "9"), esecutore=Finto()) == 0
    info = corpo / "synth-v2" / "dev-p4-luna-vecchio" / "run.json"
    dati = json.loads(info.read_text("utf-8"))
    del dati["prompt"]  # run precedente a p4t: nessun campo prompt
    info.write_text(json.dumps(dati), encoding="utf-8")
    base = ["--split", "dev", "--tipo", "tutti", "--run", "vecchio", "--out-root", str(corpo / "synth-v2")]
    rico = ["--token-finestra", "400", "--domande-per-finestra", "2", "--max-finestre", "9"]
    assert runner.main(["ricostruisci", *base, *rico]) == 0
    assert runner.main(_args(corpo, "vecchio", "--max-finestre", "9"), esecutore=Finto(fallisce=True)) == 0
