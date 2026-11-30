"""Sintesi di domande contro un server Strata finto: citazioni verificate, scarti, ripresa."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ar.data import synth

RIGHE_FILLER = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)


def _testo(n_pagine: int = 6) -> str:
    pezzi = []
    for n in range(n_pagine):
        riga = (
            f"Il parametro P{n} dell'impianto Alfa-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        corpo = "\n".join((*RIGHE_FILLER, riga, *RIGHE_FILLER, *RIGHE_FILLER))
        pezzi.append(f"[[pagina {n}]]\n{corpo}\n")
    return "".join(pezzi)


class _Stub(BaseHTTPRequestHandler):
    chiamate: list[dict] = []
    rotto = False
    risposta_vuota = False

    def log_message(self, *a):  # silenzio
        pass

    def _json(self, obj, code=200):
        dati = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(dati)))
        self.end_headers()
        self.wfile.write(dati)

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            return self._json({"data": [{"id": "stub-1"}]})
        return self._json({"status": "ok"})

    def do_POST(self):  # noqa: N802
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).chiamate.append(corpo)
        if type(self).rotto:
            return self._json(
                {
                    "choices": [
                        {"message": {"content": "Non so che dire."}, "finish_reason": "length"}
                    ],
                    "usage": {},
                }
            )
        utente = corpo["messages"][-1]["content"]
        righe = utente.splitlines()
        linea = next(r for r in righe if "parametro P" in r)
        n = int(linea.split("parametro P")[1].split(" ")[0])
        if "You check a search question" in corpo["messages"][0]["content"]:
            return self._json(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"quote": linea, "standalone": True})
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )
        q = f"Qual è il valore in kPa di P{n} per l'impianto Alfa-{n} secondo Beta Industriale nel 2023?"
        domande = [
            {"domanda": q, "citazione": linea},
            {
                "domanda": "Quale tolleranza dichiara il costruttore Beta Industriale per Alfa nel 2023?",
                "citazione": "Questa frase non compare in nessun punto del brano che hai ricevuto.",
            },
            {
                "domanda": f"Cosa dice il testo sul parametro P{n} per l'impianto Alfa-{n} del costruttore?",
                "citazione": linea,
            },
            {"domanda": q, "citazione": linea},
        ]
        contenuto = "```json\n" + json.dumps({"domande": domande}) + "\n```"
        return self._json(
            {
                "choices": [{"message": {"content": contenuto}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 300},
            }
        )


@pytest.fixture
def server():
    _Stub.chiamate = []
    _Stub.rotto = False
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _doc() -> synth.DocumentoSintesi:
    return synth.DocumentoSintesi(
        doc_id="d" * 16,
        testo=_testo(),
        meta={
            "emittente": "Beta Industriale",
            "titolo": "Scheda tecnica",
            "anno": 2023,
            "tipo": "scheda",
        },
        lingua="it",
    )


def test_finestre_saltano_le_prime_pagine_e_non_si_sovrappongono():
    d = _doc()
    fin = synth.finestre_documento(d.doc_id, d.testo, token_finestra=400)
    assert fin and all(f.pagine[0] >= 2 for f in fin)
    assert all(a.end <= b.start for a, b in zip(fin, fin[1:], strict=False))
    assert all("[[pagina" not in d.testo[f.start : f.end].split("\n")[0] for f in fin)


def test_estrai_json_tollera_codice_pensiero_e_testo_attorno():
    assert synth.estrai_json('<think>ok {"a":1}</think>\n```json\n{"domande": []}\n```') == {
        "domande": []
    }
    assert (
        synth.estrai_json('Ecco: {"questions": [{"question": "q", "quote": "x }"}]} fine')
        is not None
    )
    assert synth.estrai_json("niente") is None


def test_trova_citazione_tollera_a_capo_ma_non_l_ambiguita():
    testo = "[[pagina 0]]\nIl valore\nnominale è 12 V\n[[pagina 1]]\nIl valore\nnominale è 12 V\n"
    f0 = synth.Finestra("x", 13, 43, (0, 0))
    s, e = synth.trova_citazione(testo, f0, "Il valore nominale è 12 V")
    assert testo[s:e].replace("\n", " ") == "Il valore nominale è 12 V"
    assert (
        synth.trova_citazione(
            testo, synth.Finestra("x", 0, len(testo), (0, 1)), "Il valore nominale è 12 V"
        )
        is None
    )
    assert synth.trova_citazione(testo, f0, "frase inventata dal modello qui") is None


def test_filtri_di_domanda():
    q, c = (
        "Quale pressione prevede Beta Industriale per Alfa nel 2023?",
        "Alfa è fissato a 100 kPa dal costruttore.",
    )
    assert synth.motivi_di_scarto(q, c, "it") == []
    assert "dipende_dal_passaggio" in synth.motivi_di_scarto(
        "Cosa dice il testo sulla pressione di Alfa?", c, "it"
    )
    assert "copia_la_risposta" in synth.motivi_di_scarto(
        "Alfa è fissato a 100 kPa dal costruttore, quanto vale esattamente?", c, "it"
    )
    assert "lingua_sbagliata" in synth.motivi_di_scarto(
        "What is the pressure that the manufacturer sets for the Alfa plant in 2023?", c, "it"
    )


def test_genera_verifica_le_citazioni_scarta_il_resto_e_riprende(tmp_path, server):
    d = _doc()
    client = synth.ClientStrata(server)
    st = synth.genera(
        [d],
        client,
        tmp_path,
        "t",
        obiettivo=100,
        token_finestra=400,
        finestre_per_documento=10,
        max_per_documento=50,
        seed=1,
    )
    righe = synth._leggi_jsonl(tmp_path / "t.jsonl")
    assert len(righe) == st["accettate_totali"] and righe
    for r in righe:  # ogni span rimanda davvero alla citazione, nel testo del documento
        s, e = r["answer_char_spans"][0]
        assert d.testo[s:e] == r["answer_text"]
        assert (
            r["generator"]["model"] == "stub-1"
            and r["generator"]["prompt_version"] == synth.PROMPT_VERSION
        )
        assert r["split"] == "dev" and r["type"] == "puntuale"
    assert st["scartate"].get("citazione_non_trovata") and st["scartate"].get(
        "dipende_dal_passaggio"
    )
    assert st["scartate"].get("duplicata")
    assert all(c["chat_template_kwargs"] == {"enable_thinking": False} for c in _Stub.chiamate)

    n_chiamate = len(_Stub.chiamate)
    st2 = synth.genera(
        [d],
        client,
        tmp_path,
        "t",
        obiettivo=100,
        token_finestra=400,
        finestre_per_documento=10,
        max_per_documento=50,
        seed=1,
    )
    assert len(_Stub.chiamate) == n_chiamate and st2["accettate_ora"] == 0  # tutto già tentato


def test_tetto_per_documento_e_obiettivo(tmp_path, server):
    st = synth.genera(
        [_doc()],
        synth.ClientStrata(server),
        tmp_path,
        "t2",
        obiettivo=2,
        token_finestra=400,
        finestre_per_documento=10,
        seed=1,
    )
    assert st["accettate_totali"] == 2


def test_giudice_riconosce_la_risposta(tmp_path, server):
    d = _doc()
    client = synth.ClientStrata(server)
    synth.genera(
        [d],
        client,
        tmp_path,
        "t3",
        obiettivo=1,
        token_finestra=400,
        finestre_per_documento=10,
        seed=1,
    )
    rec = synth._leggi_jsonl(tmp_path / "t3.jsonl")[0]
    g = synth.giudica(client, d, rec)
    assert g["ritrovata"] and g["autonoma"] and g["iou"] == 1.0


def test_tipo_tabella_se_la_risposta_cade_in_righe_di_tabella():
    assert synth.tipo_della_risposta((100, 140), [(90, 150)]) == "tabella"
    assert synth.tipo_della_risposta((100, 140), [(0, 50)]) == "puntuale"


def test_citazione_con_virgolette_trattini_e_sillabazione_torna_al_testo_originale():
    testo = "[[pagina 0]]\nIl costo delle Ope-\nrazioni “speciali” è 12 – 14 milioni di euro.\n"
    f = synth.Finestra("x", 13, len(testo), (0, 0))
    citazione = 'Il costo delle Operazioni "speciali" è 12 - 14 milioni di euro.'
    s, e = synth.trova_citazione(testo, f, citazione)
    assert testo[s:e] == testo[13:-1]  # lo span copre il testo vero, a capo compreso
    assert synth.trova_citazione(testo, f, "Il costo delle Operazioni sparite del tutto") is None


def test_la_generazione_si_ferma_se_il_modello_non_rende_nulla(tmp_path, server):
    _Stub.rotto = True
    d = synth.DocumentoSintesi(
        doc_id="e" * 16, testo=_testo(40), meta={"emittente": "X"}, lingua="it"
    )
    st = synth.genera(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "rotto",
        obiettivo=50,
        token_finestra=400,
        finestre_per_documento=30,
        seed=1,
    )
    assert st["finestre"] == synth.FINESTRA_CONTROLLO and "interrotto" in st
    riga = synth._leggi_jsonl(tmp_path / "rotto.tentativi.jsonl")[0]
    assert riga["grezzo"] == "Non so che dire." and riga["finish"] == "length"


def test_pianificazione_senza_finestre_doppie():
    # documenti con poche finestre rispetto alla richiesta: il campionamento sparso non deve ripetersi
    for n_pagine in (35, 29, 21, 36):
        d = synth.DocumentoSintesi(doc_id="p" * 16, testo=_testo(n_pagine), meta={}, lingua="it")
        for seed in range(30):
            piano = synth.pianifica_finestre([d], token_finestra=400, per_documento=16, seed=seed)
            assert len({f.wid for _, f in piano}) == len(piano)


def test_intestazione_della_tabella_per_geometria(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def blk(i, page, bbox, tipo, cs=-1, ce=-1):
        x0, y0, x1, y1 = bbox
        return {
            "block_id": i,
            "page": page,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "type": tipo,
            "char_start": cs,
            "char_end": ce,
        }

    righe = [
        blk(0, 0, (0, 0, 100, 40), "table"),
        blk(1, 0, (0, 0, 100, 10), "table_row", 10, 30),  # intestazione tabella A
        blk(2, 0, (0, 10, 100, 20), "table_row", 31, 50),
        blk(3, 0, (0, 20, 100, 30), "table_row", 51, 70),
        blk(4, 0, (0, 50, 100, 80), "table"),
        blk(
            5, 0, (0, 50, 100, 60), "table_row", 71, 90
        ),  # intestazione tabella B (senza blocco in mezzo)
        blk(6, 0, (0, 60, 100, 70), "table_row", 91, 110),
        blk(7, 1, (0, 0, 100, 10), "table_row", 120, 130),  # riga senza tabella: resta fuori
    ]
    (tmp_path / "blocks.parquet").parent.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(righe), tmp_path / "blocks.parquet")
    inte = synth.intestazioni_di_tabella(tmp_path)
    assert inte[(51, 70)] == (10, 30) and inte[(31, 50)] == (10, 30)
    assert inte[(91, 110)] == (71, 90) and (120, 130) not in inte
    assert synth.intestazione_della_risposta((55, 65), inte) == (10, 30)
    assert synth.intestazione_della_risposta((12, 20), inte) is None  # è l'intestazione stessa
    assert synth.intestazione_della_risposta((200, 210), inte) is None


def test_la_riga_di_tabella_porta_l_intestazione_tra_gli_span(tmp_path, server):
    d = _doc()
    # ogni riga "parametro P<n>" diventa una riga di tabella; l'intestazione è la prima riga del brano
    s0 = d.testo.index("Il costruttore garantisce")
    e0 = s0 + len(RIGHE_FILLER[0])
    righe = []
    for riga in d.testo.splitlines(keepends=True):
        if "parametro P" in riga:
            a = d.testo.index(riga)
            righe.append((a, a + len(riga.rstrip("\n"))))
    d.righe_tabella = righe
    d.intestazioni = {r: (s0, e0) for r in righe}
    synth.genera(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "tab",
        obiettivo=3,
        token_finestra=400,
        finestre_per_documento=10,
        seed=1,
    )
    recs = synth._leggi_jsonl(tmp_path / "tab.jsonl")
    assert recs and all(r["type"] == "tabella" for r in recs)
    for r in recs:
        assert r["answer_char_spans"][1] == [s0, e0] and r["header_text"] == RIGHE_FILLER[0]
        assert r["answer_char_spans"][0] != r["answer_char_spans"][1]


# ----------------------------------------------------------------------------------
# p3: contesto, intestazione di tabella e filtri letterali (tutto offline)
# ----------------------------------------------------------------------------------


def _estratto(tmp_path, testo, blocchi):
    """Cartella estratta finta: text.txt e blocks.parquet con i blocchi (tipo, pagina, bbox, inizio, fine)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    righe = []
    for i, (tipo, page, bbox, cs, ce) in enumerate(blocchi):
        x0, y0, x1, y1 = bbox
        righe.append(
            {
                "block_id": i,
                "page": page,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "type": tipo,
                "char_start": cs,
                "char_end": ce,
            }
        )
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "text.txt").write_text(testo, encoding="utf-8")
    pq.write_table(pa.Table.from_pylist(righe), tmp_path / "blocks.parquet")
    return tmp_path


def _riga(testo, frammento):
    a = testo.index(frammento)
    return a, a + len(frammento)


def test_p2_e_p3_hanno_prompt_diversi_e_p2_non_cambia():
    meta = {"emittente": "Beta", "titolo": "T", "anno": 2023, "tipo": "x"}
    p2 = synth.messaggi_generazione(meta, "BRANO", "it", 3)
    assert p2 == synth.messaggi_generazione(meta, "BRANO", "it", 3, versione="p2")
    assert "Sezione" not in p2[1]["content"] and "nella tabella" not in p2[0]["content"]
    p3 = synth.messaggi_generazione(
        meta,
        "BRANO",
        "it",
        3,
        versione="p3",
        contesto=["Bilancio consolidato"],
        ambito=["consolidato"],
    )
    assert "Bilancio consolidato" in p3[1]["content"] and "Ambito rilevato" in p3[1]["content"]
    assert "nel bilancio" in p3[0]["content"] and "AMBITO" in p3[0]["content"]
    en = synth.messaggi_generazione(meta, "BRANO", "en", 3, versione="p3")
    assert "SCOPE" in en[0]["content"] and "Sezione" not in en[1]["content"]
    with pytest.raises(ValueError):
        synth.messaggi_generazione(meta, "BRANO", "it", 3, versione="p9")


def test_contesto_finestra_porta_heading_e_testate_correnti(tmp_path):
    righe = ["[[pagina 0]]", "Copertina"]
    for n in range(1, 6):
        righe += [f"[[pagina {n}]]", "BILANCIO CONSOLIDATO 2023", "contenuto " + chr(97 + n) * 30]
    righe[3] = "Capitolo 4 - Bilancio consolidato"  # heading di pagina 1
    testo = "\n".join(righe) + "\n"
    a, b = _riga(testo, "Capitolo 4 - Bilancio consolidato")
    cart = _estratto(tmp_path, testo, [("heading", 1, (0, 0, 10, 10), a, b)])
    d = synth.DocumentoSintesi("c" * 16, testo, {}, "it", cartella=cart)
    fin = synth.Finestra(d.doc_id, testo.index("[[pagina 5]]"), len(testo), (5, 5))
    ctx = synth.contesto_finestra(d, fin)
    assert "Capitolo 4 - Bilancio consolidato" in ctx and "BILANCIO CONSOLIDATO 2023" in ctx
    assert len(ctx) == len({c.lower() for c in ctx})
    # senza cartella: lista vuota, nessun errore
    assert synth.contesto_finestra(synth.DocumentoSintesi("d" * 16, testo, {}, "it"), fin) == []
    # cartella senza blocks.parquet: solo le testate correnti
    (cart / "blocks.parquet").unlink()
    d2 = synth.DocumentoSintesi("e" * 16, testo, {}, "it", cartella=cart)
    assert synth.contesto_finestra(d2, fin) == ["BILANCIO CONSOLIDATO 2023"]


def test_ambito_rilevato_e_domanda_che_non_lo_nomina():
    assert synth.rileva_ambito(["Bilancio consolidato 2023", "Edizione aprile 2025"]) == [
        "consolidato / consolidated",
        "edizione / edition: aprile 2025",
    ]
    assert synth.rileva_ambito(["Nota integrativa"]) == []
    ctx = ["Prospetti del bilancio consolidato"]
    assert synth.manca_ambito("Qual è l'utile di Alfa nel 2023?", ctx)
    assert not synth.manca_ambito("Qual è l'utile consolidato di Alfa nel 2023?", ctx)
    assert not synth.manca_ambito("Qual è l'utile di Alfa nel 2023?", ["Nota integrativa"])
    # perimetro ambiguo (entrambi nei titoli): non si decide in codice
    assert not synth.manca_ambito(
        "Qual è l'utile di Alfa?", ["bilancio consolidato", "bilancio separato"]
    )
    assert synth.manca_ambito("What is Alfa net income?", ["Separate financial statements"])
    assert not synth.manca_ambito(
        "What is Alfa standalone net income?", ["Separate financial statements"]
    )


def test_domanda_di_indice_e_finestra_di_indice():
    for q in (
        "A che pagina inizia il capitolo sui rischi di Alfa?",
        "What is listed on page 12 of the Alfa 2023 report?",
        "Quali voci contiene il sommario del rapporto Alfa 2023?",
        "What does the table of contents of the Alfa manual list?",
    ):
        assert synth.domanda_di_indice(q), q
    assert not synth.domanda_di_indice("Qual è l'indice di liquidità di Alfa nel 2023?")
    assert not synth.domanda_di_indice("What was the FTSE MIB index close for Alfa in 2023?")

    voci = [
        f"{1 + i // 3}.{i % 3 + 1} Argomento numero {i} del manuale {10 + 4 * i}" for i in range(12)
    ]
    assert synth.finestra_di_indice("Indice\n" + "\n".join(voci))
    punti = "\n".join(
        f"Capitolo {i} della relazione sulla gestione {'.' * 20} {5 + 3 * i}" for i in range(10)
    )
    assert synth.finestra_di_indice(punti)
    # una tabella a una colonna di cifre ha righe simili, ma i numeri non crescono
    tabella = "\n".join(f"Voce di bilancio numero {i} {(i * 37) % 11 * 9 + 3}" for i in range(12))
    assert not synth.finestra_di_indice(tabella)
    assert not synth.finestra_di_indice("Una frase.\nUn'altra frase di testo corrente.\n" * 3)


def test_nomi_propri_che_non_stanno_nel_brano():
    brano = "L'Assemblea di Beta Industriale S.p.A. ha approvato a luglio il bilancio. Sede: Emilia-Romagna."
    meta = {"emittente": "Beta Industriale", "titolo": "Relazione", "anno": 2023}
    ctx = ["Gruppo Gamma"]

    def nomi(q, testo=brano):
        return synth.nomi_non_nel_brano(q, testo, ctx, meta)

    assert nomi("Cosa ha approvato l'Assemblea di Beta Industriale?") == []
    assert nomi("Dove ha sede Beta Industriale in Emilia-Romagna?") == []
    assert nomi("Quale quota detiene il Gruppo Gamma in Beta Industriale?") == []  # nome nel titolo
    assert nomi("Cosa ha approvato Beta Industriale con Marco Rossi?") == ["Marco", "Rossi"]
    assert nomi("Cosa ha approvato la Betta Industriale nel 2023?") == ["Betta"]  # nome alterato
    # il nome non sta nel brano (anche se magari sta altrove nel documento): si scarta
    assert nomi("Quale quota detiene Delta Holding?") == ["Delta", "Holding"]
    # il mese in forma estesa non è un nome alterato
    assert nomi("Cosa ha approvato Beta Industriale a July 2023?", brano + " Jul 2023") == []


def test_deittici_non_autonomi_in_italiano_e_inglese():
    for q in (
        "Qual è il valore previsto secondo la tabella tecnica?",
        "Quanto vale l'utile nel bilancio?",
        "Quali compensi sono indicati nella tabella?",
        "What is the net income in the financial statements?",
        "What value is given in the table, for Alfa?",
        "According to the report, what is the total?",
    ):
        assert synth.deittico_non_autonomo(q), q
    for q in (
        "Qual è l'utile nel bilancio consolidato 2023 di Alfa?",
        "Quanto vale l'utile nel bilancio di Alfa S.p.A.?",
        "Quali compensi sono indicati nella tabella EU REM3 di Monte dei Paschi?",
        "What is the net income in the financial statements of Alfa Group?",
        "According to the Annual Report 2023, what is the total?",
        "Qual è l'utile netto di Alfa nel 2023?",
        # il documento è nominato: sostantivo maiuscolo o qualifica oltre le prime sei parole
        "Quante ore di formazione eroga Widiba ogni anno secondo la Relazione sulla politica in materia di remunerazione 2023?",
        "According to the table summarizing main employee benefit plans in the Diasorin Annual Report 2024, what was the balance?",
    ):
        assert synth.deittico_non_autonomo(q) is None, q
    # l'emittente dei metadati nella domanda basta a nominare il documento
    q = "Quanto ammontano i costi del personale di Mediobanca secondo il bilancio consolidato?"
    assert synth.deittico_non_autonomo(q)
    assert synth.deittico_non_autonomo(q, {"emittente": "Mediobanca S.p.A."}) is None
    assert synth.deittico_non_autonomo(q, {"emittente": "Banca Generali"})  # "banca" è generico
    # i rimandi espliciti restano un motivo a parte (p2 e riparazione)
    assert synth.rimando_al_passaggio("Cosa dice il testo sull'utile di Alfa?")
    assert synth.rimando_al_passaggio("Secondo il passo, quanto vale l'utile di Alfa?")
    assert synth.rimando_al_passaggio("What is stated in the excerpt about Alfa?")
    assert not synth.rimando_al_passaggio("Qual è l'utile netto di Alfa nel 2023?")


def test_frammenti():
    assert synth.e_frammento("131", "puntuale")
    assert synth.e_frammento("3,5 4,2 5,0 +12% 2024 2025", "puntuale")
    assert synth.e_frammento("Compliant [ X ]", "puntuale")
    assert not synth.e_frammento(
        "Il costruttore garantisce la conformità alle norme vigenti.", "puntuale"
    )
    assert synth.e_frammento("1.200 1.100 +9%", "tabella")
    assert not synth.e_frammento("Ricavi 1.200 1.100", "tabella")
    assert not synth.e_frammento("S&P Global 54/100 56/100", "tabella")


def test_valuta_intestazione():
    riga = "Ricavi 1.200 1.100"
    assert synth.valuta_intestazione("(Euro '000)\nVoce 2023 2022", riga) == []
    assert synth.valuta_intestazione("Voce 31.12.2023 31.12.2022", riga) == []
    assert synth.valuta_intestazione(None, riga) == ["intestazione_assente"]
    assert synth.valuta_intestazione("  ", riga) == ["intestazione_assente"]
    assert "intestazione_dati" in synth.valuta_intestazione("Totale 1.500 1.400 1.300", riga)
    assert "intestazione_didascalia" in synth.valuta_intestazione(
        "Tabella 3 - Conto economico", riga
    )
    # riga con due numeri e nessun anno, periodo o unità nell'intestazione
    assert "intestazione_senza_periodo_ne_unita" in synth.valuta_intestazione(
        "Voce Colonna A Colonna B", riga
    )
    # più celle numeriche che etichette
    assert "intestazione_colonne_insufficienti" in synth.valuta_intestazione(
        "2023", "Ricavi 1.200 1.100 900"
    )
    # una riga con un solo numero non chiede periodo né colonne
    assert synth.valuta_intestazione("Voce Importo", "Ricavi 1.200") == []


def test_intestazione_di_tabella_p3_riusa_la_regola_della_riparazione(tmp_path):
    testo = (
        "[[pagina 0]]\nRapporto annuale 2023\n"
        "Nel corso dell'esercizio sono state sostenute spese rilevanti.\n"
        "(Euro '000)\n"
        "Voce 31.12.2023 31.12.2022\n"
        "Ricavi 1.200 1.100\n"
        "Costi 900 800\n"
        "Utile 300 300\n"
    )
    righe = ["Voce 31.12.2023 31.12.2022", "Ricavi 1.200 1.100", "Costi 900 800", "Utile 300 300"]
    blocchi = [("table", 0, (0, 0, 100, 45), -1, -1)]
    blocchi += [
        ("table_row", 0, (0, 10 * i, 100, 10 * i + 9), *_riga(testo, r))
        for i, r in enumerate(righe)
    ]
    d = synth.DocumentoSintesi(
        "t" * 16, testo, {}, "it", cartella=_estratto(tmp_path, testo, blocchi)
    )

    s, e = _riga(testo, "Costi 900 800")
    a, b = synth.intestazione_di_tabella_p3(d, (s, e))
    # la riga delle unità sopra il riquadro si premette; le date numeriche non spezzano l'intestazione;
    # la frase prima della tabella (con punto finale) no
    assert testo[a:b] == "(Euro '000)\nVoce 31.12.2023 31.12.2022"
    assert synth.valuta_intestazione(testo[a:b], "Costi 900 800") == []
    # la riga d'intestazione stessa non ha un'intestazione sopra di sé
    assert synth.intestazione_di_tabella_p3(d, _riga(testo, righe[0])) is None
    # riga fuori da ogni tabella o documento senza blocchi
    assert synth.intestazione_di_tabella_p3(d, (5, 20)) is None
    assert (
        synth.intestazione_di_tabella_p3(synth.DocumentoSintesi("u" * 16, testo, {}, "it"), (s, e))
        is None
    )


def test_intestazione_di_tabella_p3_senza_righe_sopra_resta_assente(tmp_path):
    testo = "[[pagina 0]]\nIntroduzione generale al documento.\nRicavi 1.200 1.100\nCosti 900 800\n"
    righe = ["Ricavi 1.200 1.100", "Costi 900 800"]
    blocchi = [("table", 0, (0, 0, 100, 25), -1, -1)]
    blocchi += [
        ("table_row", 0, (0, 10 * i, 100, 10 * i + 9), *_riga(testo, r))
        for i, r in enumerate(righe)
    ]
    d = synth.DocumentoSintesi(
        "n" * 16, testo, {}, "it", cartella=_estratto(tmp_path, testo, blocchi)
    )
    # la prima riga è un dato: nessuna intestazione nella tabella e nessuna riga sopra
    assert synth.intestazione_di_tabella_p3(d, _riga(testo, "Costi 900 800")) is None


def test_motivi_di_scarto_p3_somma_i_filtri():
    brano = "Beta Industriale S.p.A. ha chiuso l'esercizio 2023 con ricavi consolidati pari a 1.200 milioni di euro."
    citazione = "ricavi consolidati pari a 1.200 milioni di euro"
    meta = {"emittente": "Beta Industriale", "anno": 2023}
    ok = "Quali ricavi consolidati ha registrato Beta Industriale S.p.A. nell'esercizio 2023?"
    assert synth.motivi_di_scarto_p3(ok, citazione, "it", brano=brano, meta=meta) == []
    m = synth.motivi_di_scarto_p3(
        "Quali ricavi ha registrato Gamma Holding nel bilancio?",
        citazione,
        "it",
        brano=brano,
        meta=meta,
    )
    assert "nome_non_nel_brano" in m and "deittico_non_autonomo" in m
    assert (
        synth.motivi_di_scarto_p3(
            ok, citazione, "it", brano=brano, meta=meta, contesto=["Bilancio consolidato"]
        )
        == []
    )  # la domanda nomina "consolidati"
    m = synth.motivi_di_scarto_p3(
        "Quali ricavi ha registrato Beta Industriale S.p.A. nell'esercizio 2023?",
        citazione,
        "it",
        brano=brano,
        meta=meta,
        contesto=["Bilancio separato"],
    )
    assert m == ["manca_ambito"]
    # la lunghezza massima di p3 è maggiore di quella di p2
    lunga = ok.rstrip("?") + " " + "ancora " * 40 + "?"
    assert 320 < len(lunga) <= synth.MAX_DOMANDA_P3
    assert "lunghezza_domanda" not in synth.motivi_di_scarto_p3(
        lunga, citazione, "it", brano=brano, meta=meta
    )
    assert "lunghezza_domanda" in synth.motivi_di_scarto(lunga, citazione, "it")
    # tabella: l'intestazione conta
    m = synth.motivi_di_scarto_p3(
        ok, "Ricavi 1.200 1.100", "it", brano=brano, meta=meta, tipo="tabella"
    )
    assert "intestazione_assente" in m
    # indice e frammenti
    m = synth.motivi_di_scarto_p3(
        "A che pagina trovo i ricavi consolidati di Beta Industriale S.p.A. 2023?",
        "ricavi 12",
        "it",
        brano=brano,
        meta=meta,
    )
    assert "domanda_di_indice" in m and "frammento" in m


def test_genera_p3_usa_il_contesto_scrive_la_versione_e_non_mescola_i_run(tmp_path, server):
    d = _doc()
    heading = "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto."
    a, b = _riga(d.testo, heading)
    d.cartella = _estratto(tmp_path / "estratto", d.testo, [("heading", 0, (0, 0, 10, 10), a, b)])
    client = synth.ClientStrata(server)
    st = synth.genera(
        [d],
        client,
        tmp_path / "out",
        "p3run",
        obiettivo=2,
        token_finestra=400,
        finestre_per_documento=10,
        max_per_documento=50,
        seed=1,
        prompt_version="p3",
    )
    recs = synth._leggi_jsonl(tmp_path / "out" / "p3run.jsonl")
    assert recs and st["accettate_totali"] == len(recs)
    assert all(r["generator"]["prompt_version"] == "p3" for r in recs)
    assert all(heading in r["generator"]["context_lines"] for r in recs)
    chiamata = _Stub.chiamate[0]["messages"]
    assert "Sezione e intestazioni" in chiamata[1]["content"] and "AMBITO" in chiamata[0]["content"]
    tentativi = synth._leggi_jsonl(tmp_path / "out" / "p3run.tentativi.jsonl")
    assert all(t["versione"] == "p3" for t in tentativi)
    # lo stesso run non si riprende con un'altra versione del prompt
    with pytest.raises(ValueError, match="nome nuovo"):
        synth.genera(
            [d],
            client,
            tmp_path / "out",
            "p3run",
            obiettivo=2,
            token_finestra=400,
            prompt_version="p2",
        )
    with pytest.raises(ValueError, match="sconosciuta"):
        synth.genera([d], client, tmp_path / "out", "x", obiettivo=2, prompt_version="p9")


def test_genera_p3_salta_le_finestre_di_indice_senza_chiamare_il_modello(tmp_path, server):
    voci = "\n".join(
        f"{1 + i // 3}.{i % 3 + 1} Argomento del capitolo numero {i} della scheda {10 + 4 * i}"
        for i in range(30)
    )
    testo = (
        "[[pagina 0]]\ncopertina\n[[pagina 1]]\nprefazione\n[[pagina 2]]\nIndice\n" + voci + "\n"
    )
    d = synth.DocumentoSintesi("i" * 16, testo, {"emittente": "X"}, "it")
    st = synth.genera(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "ind",
        obiettivo=5,
        token_finestra=3000,
        finestre_per_documento=3,
        prompt_version="p3",
    )
    assert _Stub.chiamate == [] and st["scartate"] == {"finestra_di_indice": 1}
    righe = synth._leggi_jsonl(tmp_path / "ind.tentativi.jsonl")
    assert righe[0]["scarti"] == ["finestra_di_indice"] and righe[0]["versione"] == "p3"
    assert (
        righe[0]["secondi"] == 0.0 and "grezzo" in righe[0]
    )  # il riepilogo di strata_dataset somma i secondi
