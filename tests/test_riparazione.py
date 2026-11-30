"""Riparazione delle domande: contesti, candidati letterali, controlli deterministici, prompt e parsing."""

from __future__ import annotations

from ar.data import riparazione as R

# ---------------------------------------------------------------------------------- contesti


def test_contesto_stretto_marca_la_risposta_e_sostituisce_gli_a_capo():
    testo = "a" * 600 + "RISP\nOSTA" + "b" * 600
    s = 600
    e = s + len("RISP\nOSTA")
    c = R.contesto_stretto(testo, (s, e))
    assert "⟦RISP ⏎ OSTA⟧" in c
    assert c.startswith("a" * R.MARGINE) and c.endswith("b" * R.MARGINE)
    cieco = R.contesto_stretto(testo, (s, e), marcato=False)
    assert "⟦" not in cieco and "RISP ⏎ OSTA" in cieco


def test_contesto_esteso_parte_2000_caratteri_prima_della_finestra():
    testo = "x" * 10_000
    c = R.contesto_esteso(testo, (5000, 6000), (5200, 5300))
    assert c.count("⟦") == 1 and c.count("⟧") == 1
    assert len(c.replace("⟦", "").replace("⟧", "")) == 6000 - (5000 - R.EXTRA_PRIMA)


# --------------------------------------------------------------------------- tabelle e intestazioni


def _tabella_finta():
    """Testo con una riga sopra la tabella + 4 righe di tabella; la quarta e' la riga di risposta."""
    righe = [
        "euro 2021 2022 2023",
        "Dec 23 Dec 22",
        "mn Published Managerial adjustments",
        "Revenues 14,897.3 14,897.3 20,082.0",
        "Net result 483.2 (66.2) 417.0",
    ]
    testo, pos = "", []
    for r in righe:
        pos.append((len(testo), len(testo) + len(r)))
        testo += r + "\n"
    blocchi = [
        {
            "block_id": 0,
            "page": 1,
            "x0": 10,
            "y0": 100,
            "x1": 500,
            "y1": 200,
            "type": "table",
            "char_start": -1,
            "char_end": -1,
        },
    ]
    for i, (a, b) in enumerate(pos[1:], 1):
        blocchi.append({"block_id": i, "page": 1, "x0": 12, "y0": 100 + 20 * i, "x1": 480, "y1": 110 + 20 * i,
                        "type": "table_row", "char_start": a, "char_end": b})  # fmt: skip
    return testo, pos, blocchi


def test_struttura_ricostruisce_la_tabella_per_contenimento_geometrico():
    testo, pos, blocchi = _tabella_finta()
    st = R.Struttura.da_righe(blocchi)
    righe, idx = st.tabella_della_riga(pos[4][0] + 3)  # dentro 'Net result ...'
    assert [testo[r.start : r.end].split()[0] for r in righe] == ["Dec", "mn", "Revenues", "Net"]
    assert idx == 3
    assert st.tabella_della_riga(0) is None  # la riga sopra la tabella non e' un table_row


def test_candidati_euristica_e_span_contiguo():
    testo, pos, blocchi = _tabella_finta()
    righe, idx = R.Struttura.da_righe(blocchi).tabella_della_riga(pos[4][0] + 3)
    cand = R.candidati_intestazione(testo, righe, idx)
    assert [c["origine"] for c in cand] == ["sopra", "tabella", "tabella", "tabella"]
    assert cand[0]["testo"] == "euro 2021 2022 2023" and [c["id"] for c in cand] == [1, 2, 3, 4]
    # l'euristica si ferma alla prima riga di dati ('Revenues 14,897.3 ...')
    assert R.euristica_intestazione(cand) == [2, 3]
    # righe adiacenti -> un solo intervallo; con un buco -> None (il layout a due span non lo regge)
    a, b = R.span_da_righe(testo, cand, [2, 3])
    assert testo[a:b] == "Dec 23 Dec 22\nmn Published Managerial adjustments"
    assert R.span_da_righe(testo, cand, [1, 3]) is None
    assert R.span_da_righe(testo, cand, [9]) is None and R.span_da_righe(testo, cand, []) is None


def test_riga_di_dati():
    assert R.riga_di_dati("Revenues 14,897.3 14,897.3 20,082.0")
    assert R.riga_di_dati("Net result 483.2 (66.2) 417.0*")
    assert not R.riga_di_dati("Dec 23 Dec 22")
    assert not R.riga_di_dati("Income statement 2023 ∆ % ∆ % 2022")


# ------------------------------------------------------------------------ controlli deterministici


def test_d1_trova_il_nome_alterato_e_propone_la_forma_letterale():
    parole = {
        "angelica": "Angelica",
        "visconti": "Visconti",
        "diasorin": "Diasorin",
        "annual": "Annual",
        "report": "Report",
    }
    trovati = R.d1_nomi_assenti(
        "Quanto guadagna Angela Visconti in Diasorin's Annual Report?", parole
    )
    assert trovati == [{"parola": "Angela", "vicina": "Angelica"}]
    # la prima parola non conta, e un nome presente nei metadati non e' alterato
    assert R.d1_nomi_assenti("Qual e' il ricavo?", parole) == []
    assert (
        R.d1_nomi_assenti("Il bilancio Cerved 2023", parole, meta_testo="Cerved Group — Bilancio")
        == []
    )


def test_d3_indice():
    assert R.d3_indice("4.14.5.1 Analog I/O Board 151")
    assert R.d3_indice("136")
    assert not R.d3_indice("Net result 483.2 (66.2) 417.0")
    assert R.d3_indice("riga normale", header="4.14.2 Expansion I/O Boards 136\n4.14.3 Altro 140")


def test_sovrapposizione_e_impronte():
    assert (
        R.sovrapposizione_lessicale(
            "quanto vale il margine di interesse?", "Il margine di interesse vale 10"
        )
        > 0.5
    )
    assert R.sovrapposizione_lessicale("???", "x") == 0.0
    corta = R.token_duplicati("solo poche parole qui")
    assert R.impronte(corta) == []
    lunga = R.token_duplicati(" ".join(f"w{i}" for i in range(40)))
    imp = R.impronte(lunga)
    assert 1 <= len(imp) <= 2 and all(len(i.split()) == 8 for i in imp)


# --------------------------------------------------------------------------------- documento e titoli


def _doc(tmp_path, pagine: dict[int, str]):
    d = tmp_path / "doc"
    d.mkdir()
    (d / "text.txt").write_text(
        "".join(f"[[pagina {n}]]\n{t}\n" for n, t in pagine.items()), encoding="utf-8"
    )
    return R.DocContesto("d1", d)


def test_documento_pagine_e_intestazioni_correnti(tmp_path):
    corrente = "03. Statutory Financial Statements of Diasorin S.p.A."
    pagine = {
        n: f"{corrente} {n}\n"
        + "".join(f"{'abcdef'[n - 1] * 5}{k} riempitivo della pagina\n" for k in "xyz")
        + f"Corpo della pagina {n} con altro testo\n"
        + "".join(f"{'ghijkl'[n - 1] * 5}{k} altro riempitivo qui\n" for k in "xyz")
        + f"Ultima riga {n}"
        for n in range(1, 6)
    }
    doc = _doc(tmp_path, pagine)
    pos = doc.testo.index("Corpo della pagina 4")
    assert doc.pagina_di(pos) == 4 and doc.pagina_di(0) == 1
    assert corrente in doc.correnti_vicine(pos)[0]
    # una riga che compare in meno di 3 pagine non e' un'intestazione corrente
    assert all("Corpo della pagina" not in r for r in doc.correnti_vicine(pos))
    assert doc.parole["diasorin"] == "Diasorin"


def test_candidati_titoli_includono_correnti_heading_e_metadati(tmp_path):
    corrente = "Other information: Corporate & Investment Banking"
    pagine = {n: f"{corrente}\nCorpo {n}\nPie' di pagina fisso generico" for n in range(1, 5)}
    doc = _doc(tmp_path, pagine)
    pos = doc.testo.index("Corpo 3")
    h0 = doc.testo.index("Corpo 2")
    doc._struttura = R.Struttura.da_righe(
        [
            {
                "block_id": 1,
                "page": 2,
                "x0": 0,
                "y0": 0,
                "x1": 1,
                "y1": 1,
                "type": "heading",
                "char_start": h0,
                "char_end": h0 + 7,
            }
        ]
    )
    tit = R.candidati_titoli(doc, pos, {"emittente": "BBVA", "titolo": "Resultados", "anno": 2023})
    testi = [t["testo"] for t in tit]
    assert (
        corrente in testi
        and "Corpo 2" in testi
        and testi[-1].startswith("BBVA — Resultados (2023)")
    )
    assert [t["id"] for t in tit] == list(range(1, len(tit) + 1))
    assert len(testi) == len({x.lower() for x in testi})  # senza doppioni


# ------------------------------------------------------------------------------- prompt e parsing


def _item(tipo="tabella"):
    return {
        "gid": "g001", "tipo": tipo, "domanda": "Quanto?", "risposta": "Net 1", "ctx_cieco": "passo", "ctx_esteso": "ext",
        "titoli": [{"id": 1, "testo": "Spain"}], "cand_intestazione": [{"id": 1, "testo": "2023 2022"}],
    }  # fmt: skip


def test_compiti_triage_ids_catena_e_prefisso_fisso():
    compiti = R.compiti_triage(
        [_item("tabella"), {**_item("puntuale"), "gid": "g002", "cand_intestazione": []}]
    )
    ids = [c["id"] for c in compiti]
    assert (
        ids.count("g001_T6") == 1 and "g002_T6" not in ids
    )  # T6 solo per le tabelle con candidati
    assert {"g001_T1", "g001_T2", "g001_T3a", "g001_T3b", "g001_T4"} <= set(ids)
    assert not any(i.endswith("_T5") for i in ids)  # T5 non e' nel triage di base
    t3b = next(c for c in compiti if c["id"] == "g001_T3b")
    assert "{{g001_T3a.output}}" in t3b["prompt"]
    assert all(c["prompt"].startswith(R.ISTRUZIONI) for c in compiti)  # prefisso uguale -> cache
    assert all(
        c["tools"] == ["none"] and c["retries"] == 0 and c["thinking"] == "low" for c in compiti
    )


def test_estrai_json_e_validazione():
    assert R.estrai_json('```json\n{"autonoma": "si", "manca": "nulla"}\n```') == {
        "autonoma": "si",
        "manca": "nulla",
    }
    assert R.estrai_json('Ecco: {"titolo": 3} fine') == {"titolo": 3}
    assert R.estrai_json("nessun json") is None and R.estrai_json("") is None
    assert R.valida_uscita("T2", {"autonoma": "si", "manca": "nulla"})
    assert not R.valida_uscita("T2", {"autonoma": "forse", "manca": "nulla"})
    assert not R.valida_uscita("T2", {"autonoma": "si"})
    assert R.valida_uscita("T3a", {"titolo": 0, "ambito": "segmento"})
    assert not R.valida_uscita("T3a", {"titolo": "0", "ambito": "segmento"})
    assert not R.valida_uscita("T3a", {"titolo": 1}) and not R.valida_uscita(
        "T3a", {"titolo": 1, "ambito": "x"}
    )
    assert R.valida_uscita("T3b", {"nomina": "non_applicabile"}) and not R.valida_uscita(
        "T3b", {"nomina": "boh"}
    )
    assert R.valida_uscita("T6", {"righe": [1, 2]}) and R.valida_uscita("T6", {"righe": []})
    assert not R.valida_uscita("T6", {"righe": ["1"]}) and not R.valida_uscita("T6", None)
    assert R.valida_uscita("T1", {"risposta": "NON_TROVATO"})


def test_d1_coppie_trova_nome_e_cognome_alterati(tmp_path):
    # "Angela" compare nel documento (altra persona): d1 sulle parole singole non scatta, la coppia si'
    doc = _doc(
        tmp_path,
        {
            1: "Angelica Visconti e' consigliere.\nAngela Rossi presiede il comitato.\nNet Revenues 10"
        },
    )
    parole, coppie = doc.parole, doc.coppie
    assert "angela" in parole
    trovati = R.d1_coppie("Quali cariche ricopre Angela Visconti in azienda?", coppie, parole)
    assert trovati == [{"coppia": "Angela Visconti", "vicina": "Angelica Visconti"}]
    # coppia presente alla lettera -> niente; differenza solo di numero -> niente
    assert R.d1_coppie("Quali cariche ricopre Angelica Visconti?", coppie, parole) == []
    assert R.d1_coppie("Quanto vale Net Revenue oggi?", coppie, parole) == []
    # coppia sconosciuta senza vicine -> niente (non e' un nome alterato, e' una frase)
    assert R.d1_coppie("Parla Mario Bianchi", coppie, parole) == []


def test_impronte_di_una_riga_corta_di_tabella_e_la_riga_intera():
    token = R.token_duplicati("Total assets 775,558 8.9 712,092 662,885")
    assert len(token) == 8 or len(token) >= 8
    assert R.impronte(token) == [" ".join(token)]
    assert R.impronte(R.token_duplicati("troppo corta qui")) == []


# ------------------------------------------------------------------------------------ T1 e span


def _testo_t1():
    testo = (
        "Prefisso lungo. " * 30
        + "Il margine di interesse e' pari a 1.200 milioni\nnel 2023. "
        + "Coda lunga. " * 30
    )
    s = testo.index("Il margine")
    e = testo.index("nel 2023.") + len("nel 2023.")
    return testo, (s, e)


def test_posizione_t1_nello_span_anche_con_a_capo_e_marcatori():
    testo, span = _testo_t1()
    p = R.posizione_t1(testo, span, "Il margine di interesse e' pari a 1.200 milioni ⏎ nel 2023.")
    assert p["stato"] == "nello_span" and p["copertura_span"] > 0.95
    assert testo[p["inizio"] : p["fine"]].startswith("Il margine")


def test_posizione_t1_non_trovato_non_letterale_fuori_e_oltre():
    testo, span = _testo_t1()
    assert R.posizione_t1(testo, span, "NON_TROVATO")["stato"] == "non_trovato"
    assert R.posizione_t1(testo, span, "")["stato"] == "non_trovato"
    assert R.posizione_t1(testo, span, "frase inventata che non c'e'")["stato"] == "non_letterale"
    assert R.posizione_t1(testo, span, "Prefisso lungo. Prefisso lungo.")["stato"] == "fuori"
    # T1 copre lo span e molto di piu': lo span e' troncato
    lungo = "Prefisso lungo. Il margine di interesse e' pari a 1.200 milioni nel 2023. Coda lunga. Coda lunga."
    assert R.posizione_t1(testo, span, lungo)["stato"] == "oltre_lo_span"
    # T1 copre solo una parte iniziale dello span e prosegue fuori: a cavallo
    a_cavallo = "Prefisso lungo. Il margine di interesse"
    assert R.posizione_t1(testo, span, a_cavallo)["stato"] == "a_cavallo"


def test_span_da_candidati_richiede_righe_consecutive_e_contigue():
    testo, pos, blocchi = _tabella_finta()
    righe, idx = R.Struttura.da_righe(blocchi).tabella_della_riga(pos[4][0] + 3)
    cand = R.candidati_intestazione(testo, righe, idx)
    assert [c["contigua_succ"] for c in cand] == [True, True, True, False]
    a, b = R.span_da_candidati(cand, [2, 3])
    assert testo[a:b] == "Dec 23 Dec 22\nmn Published Managerial adjustments"
    assert R.span_da_candidati(cand, [1, 3]) is None  # non consecutive
    assert R.span_da_candidati(cand, [9]) is None and R.span_da_candidati(cand, []) is None
    assert R.span_da_candidati(cand, [3, 2]) == R.span_da_candidati(cand, [2, 3])
    # una riga di pagina in mezzo spezza la contiguita'
    cand[0]["contigua_succ"] = False
    assert R.span_da_candidati(cand, [1, 2]) is None


# ------------------------------------------------------------------------- livelli di modello

BANALI = ("T1", "T2", "T4", "T1v", "T2v")
MENO_BANALI = ("T3a", "T3b", "T6", "R1", "T3bv")


def test_preset_r1_e_il_comportamento_attuale_tutto_luna_low_e_giudice_sol_medium():
    assert set(R.LIVELLI["r1"]) == set(R.TIPI_COMPITO) == set(BANALI + MENO_BANALI + ("J",))
    for tipo in BANALI + MENO_BANALI:
        assert R.modello_livello("r1", tipo) == (R.MODELLO_LUNA, "low")
    assert R.modello_livello("r1", "J") == (R.MODELLO_SOL, "medium")
    assert R.MODELLO_TERRA == "openai-codex/gpt-6.1-terra"


def test_preset_r1t_banali_luna_meno_banali_terra_giudice_sol():
    for tipo in BANALI:
        assert R.modello_livello("r1t", tipo) == (R.MODELLO_LUNA, "low")
    for tipo in MENO_BANALI:
        assert R.modello_livello("r1t", tipo) == (R.MODELLO_TERRA, "low")
    assert R.modello_livello("r1t", "J") == (R.MODELLO_SOL, "medium")
    assert R.ADVISOR == (
        R.MODELLO_TERRA,
        "low",
    )  # l'advisor e' sempre Terra, a prescindere dal livello


def test_livelli_o_tipo_sconosciuti_danno_un_errore_chiaro():
    import pytest

    with pytest.raises(ValueError, match="livelli sconosciuto.*r1, r1t"):
        R.modello_livello("zzz", "T1")
    with pytest.raises(ValueError, match="tipo di compito sconosciuto"):
        R.modello_livello("r1", "T9")


def test_compiti_triage_prendono_modello_e_thinking_dal_livello():
    items = [_item("tabella")]
    r1 = {c["id"]: c for c in R.compiti_triage(items)}  # default: r1, come prima
    r1t = {c["id"]: c for c in R.compiti_triage(items, livelli="r1t")}
    assert (
        set(r1) == set(r1t) == {"g001_T1", "g001_T2", "g001_T3a", "g001_T3b", "g001_T4", "g001_T6"}
    )
    assert {c["model"] for c in r1.values()} == {R.MODELLO_LUNA}
    for nome in ("T1", "T2", "T4"):
        assert r1t[f"g001_{nome}"]["model"] == R.MODELLO_LUNA
    for nome in ("T3a", "T3b", "T6"):
        assert r1t[f"g001_{nome}"]["model"] == R.MODELLO_TERRA
    # tutto il resto del compito non cambia: stessi prompt, tools none, retries 0, thinking low, timeout 120
    for tid, c in r1t.items():
        assert c["prompt"] == r1[tid]["prompt"] and c["thinking"] == "low"
        assert c["tools"] == ["none"] and c["retries"] == 0 and c["timeout"] == 120
    # la catena T3a -> T3b resta: il prompt di T3b dipende ancora dall'uscita di T3a
    assert "{{g001_T3a.output}}" in r1t["g001_T3b"]["prompt"]


def test_compiti_triage_firma_storica_modello_esplicito_vale_per_tutti():
    compiti = R.compiti_triage([_item("tabella")], "altro/modello")
    assert {c["model"] for c in compiti} == {"altro/modello"}
    assert {c["thinking"] for c in compiti} == {"low"}
    assert [c["id"] for c in compiti] == [c["id"] for c in R.compiti_triage([_item("tabella")])]
    # anche con livelli r1t, un modello esplicito vince (compatibilita' con chi lo passava gia')
    compiti = R.compiti_triage([_item("tabella")], modello="altro/modello", livelli="r1t")
    assert {c["model"] for c in compiti} == {"altro/modello"}
