# ruff: noqa: E501
"""Filtri e prompt p3l2 (``ar.data.luna_filtri``): ogni difetto di ``pilota1`` e un controesempio buono."""

from __future__ import annotations

import pytest

from ar.data import luna_filtri as LF
from ar.data import synth

META_TERNA = {
    "emittente": "Terna",
    "titolo": "Relazione sul Governo Societario e gli Assetti Proprietari 2024",
    "anno": 2024,
    "tipo": "relazione",
}
META_INTESA = {
    "emittente": "Intesa Sanpaolo",
    "titolo": "Economia e finanza dei distretti industriali (marzo 2021)",
    "anno": 2021,
    "tipo": "studio",
}


def _m(domanda, citazione, *, tipo="puntuale", header=None, meta=None, contesto=()):
    return LF.motivi_deterministici(
        domanda,
        citazione,
        tipo=tipo,
        header_text=header,
        meta=meta or META_TERNA,
        contesto=contesto,
    )


# ------------------------------------------------------------------------------------- edizione


def test_edizione_inventata_dal_testo_e_scartata():
    q = "Nella Relazione sul Governo Societario di Terna, edizione maggio 2023, quale soglia vale per le operazioni?"
    assert LF.edizioni_nella_domanda(q) == ["maggio 2023"]
    assert LF.edizione_non_nei_dati(q, META_TERNA) == ["maggio 2023"]
    assert "edizione_non_nei_dati" in _m(
        q, "Il Consiglio approva le operazioni sopra 50 milioni di euro."
    )
    # inglese, con l'edizione dopo
    assert LF.edizioni_nella_domanda(
        "In the March 2023 edition of the FS Group Annual Report, what is X?"
    ) == ["March 2023"]


def test_edizione_nei_dati_e_data_semplice_passano():
    q = "Secondo Economia e finanza dei distretti industriali di Intesa Sanpaolo, edizione marzo 2021, quale quota?"
    assert LF.edizione_non_nei_dati(q, META_INTESA) == []  # il mese-anno e' nel titolo
    # un mese-anno che non e' presentato come edizione non e' un'edizione
    assert (
        LF.edizioni_nella_domanda(
            "Cosa e' successo a Terna il 23 ottobre 2024 nella Relazione 2024?"
        )
        == []
    )
    assert (
        LF.edizioni_nella_domanda("Cosa accade a ottobre 2024 secondo la Relazione 2024 di Terna?")
        == []
    )
    # edizione numerica (08/2023): non e' un "mese anno" da verificare
    assert LF.edizioni_nella_domanda("Nel manuale Siemens, edizione 08/2023, quale porta?") == []


def test_ambito_senza_edizioni():
    amb = synth.rileva_ambito(["bilancio consolidato", "Aggiornato a ottobre 2022"])
    assert any(a.startswith("edizione") for a in amb)
    assert LF.ambito_senza_edizioni(amb) == ["consolidato / consolidated"]


# ------------------------------------------------------------------ citazione che non risponde


def test_citazione_che_introduce_un_elenco():
    assert LF.introduce_un_elenco(
        "The BIOS searches three places for the diagnostic tools, in the following order:"
    )
    assert LF.introduce_un_elenco("Le condizioni sono le seguenti: ")
    assert not LF.introduce_un_elenco("Il Consiglio ha tenuto 12 riunioni.")
    assert "introduce_un_elenco" in _m(
        "In HP's guide, what is the first place BIOS searches for diagnostic tools?",
        "The BIOS searches three places for the diagnostic tools, in the following order:",
    )


def test_voce_di_elenco_puntato_breve():
    assert LF.elenco_puntato_breve("• controlli di riconciliazione dei dati;")
    assert not LF.elenco_puntato_breve("• Strong backlog €18.2bn")  # ha cifre: dice una grandezza
    assert not LF.elenco_puntato_breve(
        "• controlli di riconciliazione dei dati effettuati dalla funzione amministrativa ogni mese"
    )
    assert not LF.elenco_puntato_breve("Il Consiglio ha confermato lo stanziamento.")


def test_frammento_di_grafico_ma_non_la_frase_con_un_numero():
    assert LF.frammento_di_grafico("India\n600\nASEAN¹\n1.2\nAfrica\n1.0\n500", "puntuale")
    assert LF.frammento_di_grafico(
        "Return on Equity\n(after tax) 16.3% 17.6% 11.2% 12.1% 41.7% 42.8%", "puntuale"
    )
    assert LF.frammento_di_grafico(
        "FY 23 Q1 FY 24 Q2 FY 24 Q3 FY 24 Q4 FY 24 FY 24\nFCF “all in", "puntuale"
    )
    assert not LF.frammento_di_grafico("Per il Modbus TCP è riservata porta TCP 502.", "puntuale")
    assert not LF.frammento_di_grafico(
        "Since July 2023, Francesca Bellettini is Kering Dep-\nuty Chief Executive Officer",
        "puntuale",
    )
    assert not LF.frammento_di_grafico(
        "India 600 ASEAN 1.2 Africa 1.0 500", "tabella"
    )  # le righe di tabella no


def test_domanda_tautologica_solo_su_testo_senza_cifre_nuove():
    q = "Quali controlli sono previsti per la riconciliazione dei dati tra le tipologie indicate nella Relazione di Acea?"
    assert LF.domanda_tautologica(q, "• controlli di riconciliazione dei dati;")
    # la risposta porta una cifra che la domanda non ha: non e' tautologica
    assert not LF.domanda_tautologica(
        "Quanti negozi ha il Gruppo?", "Il Gruppo chiude l'anno con 606 negozi."
    )
    # una riga di tabella nomina per forza l'etichetta
    assert not LF.domanda_tautologica("Qual e' il valore di EBITDA?", "EBITDA", "tabella")


# ----------------------------------------------------------------------------- scope e codici


def test_codice_della_domanda_che_non_e_nella_citazione():
    d = "Nel Catalogo AVE 2026/27, qual e' il prezzo in euro del kit KV01-2PICOAP del sistema V44 EASY?"
    cit = "KIT audio bifamiliare non espandibile, Sistema 2 Fili V44 EASY. Il kit contiene: n.1 postazione"
    assert LF.codici_nella_domanda(d) == ["KV01-2PICOAP"]
    assert LF.codici_non_nella_risposta(d, cit, "Descrizione Description Info €", None) == [
        "KV01-2PICOAP"
    ]
    assert "codice_non_nella_risposta" in _m(
        d, cit, tipo="tabella", header="Descrizione Description Info €"
    )
    # il codice sta nella riga: ok; sta nei dati del documento (titolo): ok; trattini e spazi non contano
    assert not LF.codici_non_nella_risposta(d, "KV01-2PICOAP NEW 386,50 1 1", None, None)
    meta = {"emittente": "Infineon", "titolo": "EVAL-IMM101T smart IPM user manual"}
    assert not LF.codici_non_nella_risposta(
        "In the EVAL-IMM101T manual, what is the gain?", "The default gain is 3.", None, meta
    )
    assert not LF.codici_non_nella_risposta(
        "Nel FY24 e nel 1H25 quanto?", "X 1", None, None
    )  # periodi, non codici


def test_organo_generico():
    assert LF.organo_generico("quale budget annuo e' stato confermato per il Comitato per il 2026?")
    assert LF.organo_generico("what gross amount does the Committee Chair receive annually?")
    assert not LF.organo_generico(
        "quale budget e' stato confermato per il Comitato Controllo e Rischi?"
    )
    assert not LF.organo_generico("what does the Audit Committee do?")
    assert not LF.organo_generico("what did the Remuneration Committee approve?")
    assert not LF.organo_generico("Quali compiti ha il Consiglio di Amministrazione?")


def test_rinvio_a_sezione():
    assert LF.rinvio_a_sezione(
        "quale paragrafo e' indicato per G1-3 sulla prevenzione della corruzione?"
    )
    assert LF.rinvio_a_sezione("Quale sezione tratta le politiche di gestione del personale?")
    assert LF.rinvio_a_sezione("In which section is the remuneration policy described?")
    assert not LF.rinvio_a_sezione("Quanti dipendenti ha il Gruppo?")


# ----------------------------------------------------------------------------------- tabelle


def test_intestazione_con_parole_raddoppiate():
    assert LF.intestazione_doppia(
        "IN IN THOUSANDS THOUSANDS OF OF EUROS EUROS FAIR VALUE\nPIAGGIO & C. S.P.A."
    )
    assert not LF.intestazione_doppia(
        "Change Change Change Change\nFiscal 2020 2021 in %"
    )  # colonne ripetute
    assert not LF.intestazione_doppia("Annual Fee € Annual Fee £")
    assert not LF.intestazione_doppia(None)


def test_colonna_per_codice_non_nell_intestazione():
    q = "nella riga C20.11, qual e' il valore per «Produzione di gas industriali» nella colonna C22.19?"
    assert LF.colonna_non_in_intestazione(q, "Mitigazione dei cambiamenti climatici Acque")
    assert not LF.colonna_non_in_intestazione(q, "C22.19 Fabbricazione di altri prodotti")
    assert not LF.colonna_non_in_intestazione(
        "quale importo nella colonna «Passività correnti»?", "Crediti Debiti"
    )
    assert "colonna_non_in_intestazione" in _m(
        q, "1 C20.11 Produzione di gas industriali 5 - 17 5", tipo="tabella", header="Mitigazione"
    )


def test_una_buona_domanda_non_ha_motivi():
    assert not _m(
        "Nella Relazione sul Governo Societario 2024 di Terna, quante riunioni ha tenuto il Consiglio di Amministrazione?",
        "Nel corso dell'esercizio 2024 il Consiglio di Amministrazione ha tenuto 12 riunioni.",
    )
    assert not _m(
        "In Siemens' Compensation Report 2024, what was the 2024 EBITDA?",
        "EBITDA 492.337 379.757",
        tipo="tabella",
        header="(€/000) 2022 2021",
        meta={"emittente": "Siemens", "titolo": "Compensation Report 2024", "anno": 2024},
    )


# ----------------------------------------------------------------------------- autocontrollo


def test_campi_di_autocontrollo_allineati_alle_coppie():
    obj = {
        "domande": [
            {
                "domanda": "Q1 che e' lunga abbastanza",
                "citazione": "C1",
                "chiave": " 12 ",
                "ambito": "-",
            },
            {"domanda": "senza citazione"},  # saltata da coppie_dalla_risposta
            {"domanda": "Q3 che e' lunga abbastanza", "citazione": "C3"},
        ]
    }
    campi = LF.campi_di_autocontrollo(obj)
    assert len(campi) == len(synth.coppie_dalla_risposta(obj)) == 2
    assert campi[0] == {"chiave": "12", "ambito": "-"}
    assert campi[1] == {"chiave": None, "ambito": None}
    en = {"questions": [{"question": "Q", "quote": "C", "key": "k", "scope": "s"}]}
    assert LF.campi_di_autocontrollo(en) == [{"chiave": "k", "ambito": "s"}]
    assert LF.campi_di_autocontrollo(None) == []


def test_autocontrollo_chiave_e_ambito():
    cit = (
        "Il Consiglio di Amministrazione ha tenuto 12 riunioni durate in media 279 minuti ciascuna."
    )
    dom = "Quante riunioni ha tenuto nel 2024 il Consiglio di Amministrazione di Terna?"
    ok = {"chiave": "12 riunioni", "ambito": "Consiglio di Amministrazione di Terna"}
    assert LF.motivi_autocontrollo(dom, cit, ok) == []
    assert LF.motivi_autocontrollo(dom, cit, None) == ["autocontrollo_mancante"]
    assert LF.motivi_autocontrollo(dom, cit, {"chiave": None, "ambito": "x"}) == [
        "autocontrollo_mancante"
    ]
    # la chiave non e' nella citazione: la risposta sta in un'altra frase
    assert LF.motivi_autocontrollo(dom, cit, {**ok, "chiave": "50 milioni di euro"}) == [
        "chiave_non_nella_citazione"
    ]
    # la chiave e' gia' nella domanda: la risposta non aggiunge nulla
    assert LF.motivi_autocontrollo(dom, cit, {**ok, "chiave": "Consiglio di Amministrazione"}) == [
        "chiave_nella_domanda"
    ]
    assert LF.motivi_autocontrollo(dom, cit, {**ok, "chiave": " "}) == ["chiave_vuota"]
    # l'ambito dichiarato non e' nella domanda
    assert LF.motivi_autocontrollo(dom, cit, {**ok, "ambito": "Comitato Controllo e Rischi"}) == [
        "ambito_non_nella_domanda"
    ]
    assert LF.motivi_autocontrollo(dom, cit, {**ok, "ambito": "-"}) == []
    # la chiave puo' stare nell'intestazione (riga di tabella: il numero e' nella riga, l'etichetta sopra)
    assert (
        LF.motivi_autocontrollo(
            "Quale ricavo ha il Gruppo nell'ultimo esercizio?",
            "Ricavi 100 120",
            {"chiave": "2022", "ambito": "-"},
            "2023 2022",
        )
        == []
    )


def test_chiave_di_una_cifra_non_e_vuota_ne_dentro_un_anno():
    cit = "The default value for the EVAL-IMM101T is equal to 3."
    dom = "In the EVAL-IMM101T manual of 2023, what default Internal Gain is specified?"
    assert LF.motivi_autocontrollo(dom, cit, {"chiave": "3", "ambito": "-"}) == []
    assert (
        LF.motivi_autocontrollo(
            "Quante riunioni nel 2023?",
            "Ha tenuto 12 riunioni nel 2023.",
            {"chiave": "12", "ambito": "-"},
        )
        == []
    )
    # una chiave davvero presente nella domanda, con confini di parola, si scarta
    assert LF.motivi_autocontrollo(
        "Cosa dice l'art. 3 del regolamento?", "L'art. 3 vieta X.", {"chiave": "3", "ambito": "-"}
    ) == ["chiave_nella_domanda"]
    assert LF.motivi_autocontrollo(dom, cit, {"chiave": "?!", "ambito": "-"}) == ["chiave_vuota"]


def test_codice_di_revisione_del_documento_basta_che_sia_nel_brano():
    d = "In Honeywell's HAWK 8000 installation instructions, revision R1119, what is the FCC listing?"
    assert LF.codici_di_revisione(d) == {"R1119"}
    cit = "FCC Part 15, Subpart B, Class B"
    # dati senza anno e codice solo nelle testate del brano: passa
    assert (
        LF.codici_non_nella_risposta(
            d, cit, None, {"emittente": "Honeywell"}, brano="HAWK 8000 R1119 page 4"
        )
        == []
    )
    # inventato (ne' nel brano ne' nei dati): scartato
    assert LF.codici_non_nella_risposta(
        d, cit, None, {"emittente": "Honeywell"}, brano="HAWK 8000 page 4"
    ) == ["R1119"]
    # un codice articolo che sta solo nel brano resta scartato (e' la riga sopra, non quella citata)
    q = "Qual e' il prezzo del kit KV01-2PICOAP?"
    assert LF.codici_non_nella_risposta(
        q, "KIT audio bifamiliare", None, None, brano="KV01-2PICOAP NEW 386,50"
    ) == ["KV01-2PICOAP"]


# ---------------------------------------------------------------------------------- prompt


def test_istruzioni_p3l2_sostituiscono_la_regola_8_e_cambiano_lo_schema():
    for lingua, chiave_json in (("it", '"chiave"'), ("en", '"key"')):
        base = synth.messaggi_generazione({"emittente": "X"}, "brano", lingua, 5, versione="p3")[0][
            "content"
        ]
        nuovo = LF.istruzioni_p3l2(lingua, base)
        assert nuovo.startswith(base[: base.rfind("\n8. ")])
        assert chiave_json in nuovo and nuovo.count("\n8. ") == 1 and "\n13. " in nuovo
        assert nuovo.count("\n7. ") == 1  # le regole 1-7 restano quelle di p3
        assert str(synth.MAX_CITAZIONE) in nuovo and "{maxc}" not in nuovo
    with pytest.raises(ValueError, match="regola 8"):
        LF.istruzioni_p3l2("it", "nessuna regola numerata")
