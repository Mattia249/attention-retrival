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
