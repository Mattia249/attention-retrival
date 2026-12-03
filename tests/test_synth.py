"""Question synthesis against a mock Strata server: verified quotes, rejections, resume."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cr.data import synth

FILLER_LINES = (
    "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto.",
    "La manutenzione ordinaria deve essere eseguita da personale qualificato secondo le istruzioni del fabbricante.",
    "Le condizioni di fornitura e di pagamento sono indicate nelle pagine successive della presente scheda.",
)


def _text(n_pages: int = 6) -> str:
    parts = []
    for n in range(n_pages):
        line = (
            f"Il parametro P{n} dell'impianto Alfa-{n} è fissato a {100 + n} kPa dal costruttore "
            "Beta Industriale S.p.A. nel 2023."
        )
        body = "\n".join((*FILLER_LINES, line, *FILLER_LINES, *FILLER_LINES))
        parts.append(f"[[pagina {n}]]\n{body}\n")
    return "".join(parts)


class _Stub(BaseHTTPRequestHandler):
    calls: list[dict] = []
    broken = False
    empty_response = False

    def log_message(self, *a):  # silence HTTP server logs
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path == "/v1/models":
            return self._json({"data": [{"id": "stub-1"}]})
        return self._json({"status": "ok"})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append(body)
        if type(self).broken:
            return self._json(
                {
                    "choices": [
                        {"message": {"content": "Non so che dire."}, "finish_reason": "length"}
                    ],
                    "usage": {},
                }
            )
        user_msg = body["messages"][-1]["content"]
        lines = user_msg.splitlines()
        line = next(r for r in lines if "parametro P" in r)
        n = int(line.split("parametro P")[1].split(" ")[0])
        if "You check a search question" in body["messages"][0]["content"]:
            return self._json(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"quote": line, "standalone": True})
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )
        q = f"Qual è il valore in kPa di P{n} per l'impianto Alfa-{n} secondo Beta Industriale nel 2023?"
        questions = [
            {"domanda": q, "citazione": line},
            {
                "domanda": "Quale tolleranza dichiara il costruttore Beta Industriale per Alfa nel 2023?",
                "citazione": "Questa frase non compare in nessun punto del brano che hai ricevuto.",
            },
            {
                "domanda": f"Cosa dice il testo sul parametro P{n} per l'impianto Alfa-{n} del costruttore?",
                "citazione": line,
            },
            {"domanda": q, "citazione": line},
        ]
        content = "```json\n" + json.dumps({"domande": questions}) + "\n```"
        return self._json(
            {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 300},
            }
        )


@pytest.fixture
def server():
    _Stub.calls = []
    _Stub.broken = False
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _doc() -> synth.SynthDoc:
    return synth.SynthDoc(
        doc_id="d" * 16,
        text=_text(),
        meta={
            "emittente": "Beta Industriale",
            "titolo": "Scheda tecnica",
            "anno": 2023,
            "tipo": "scheda",
        },
        lang="it",
    )


def test_windows_skip_first_pages_and_do_not_overlap():
    d = _doc()
    wins = synth.doc_windows(d.doc_id, d.text, window_tokens=400)
    assert wins and all(w.pages[0] >= 2 for w in wins)
    assert all(a.end <= b.start for a, b in zip(wins, wins[1:], strict=False))
    assert all("[[pagina" not in d.text[w.start : w.end].split("\n")[0] for w in wins)


def test_extract_json_tolerates_thinking_tags_and_surrounding_text():
    assert synth.extract_json('<think>ok {"a":1}</think>\n```json\n{"domande": []}\n```') == {
        "domande": []
    }
    assert (
        synth.extract_json('Ecco: {"questions": [{"question": "q", "quote": "x }"}]} fine')
        is not None
    )
    assert synth.extract_json("niente") is None


def test_find_quote_tolerates_linebreaks_but_not_ambiguity():
    text = "[[pagina 0]]\nIl valore\nnominale è 12 V\n[[pagina 1]]\nIl valore\nnominale è 12 V\n"
    w0 = synth.Window("x", 13, 43, (0, 0))
    s, e = synth.find_quote(text, w0, "Il valore nominale è 12 V")
    assert text[s:e].replace("\n", " ") == "Il valore nominale è 12 V"
    assert (
        synth.find_quote(
            text, synth.Window("x", 0, len(text), (0, 1)), "Il valore nominale è 12 V"
        )
        is None
    )
    assert synth.find_quote(text, w0, "frase inventata dal modello qui") is None


def test_question_filters():
    q, c = (
        "Quale pressione prevede Beta Industriale per Alfa nel 2023?",
        "Alfa è fissato a 100 kPa dal costruttore.",
    )
    assert synth.rejection_reasons(q, c, "it") == []
    assert "passage_dependent" in synth.rejection_reasons(
        "Cosa dice il testo sulla pressione di Alfa?", c, "it"
    )
    assert "copies_answer" in synth.rejection_reasons(
        "Alfa è fissato a 100 kPa dal costruttore, quanto vale esattamente?", c, "it"
    )
    assert "wrong_language" in synth.rejection_reasons(
        "What is the pressure that the manufacturer sets for the Alfa plant in 2023?", c, "it"
    )


def test_generate_verifies_quotes_rejects_rest_and_resumes(tmp_path, server):
    d = _doc()
    client = synth.ClientStrata(server)
    st = synth.generate(
        [d],
        client,
        tmp_path,
        "t",
        target=100,
        window_tokens=400,
        windows_per_doc=10,
        max_per_doc=50,
        seed=1,
    )
    rows = synth._read_jsonl(tmp_path / "t.jsonl")
    assert len(rows) == st["accepted_total"] and rows
    for r in rows:  # every span maps verbatim to the quote inside the document text
        s, e = r["answer_char_spans"][0]
        assert d.text[s:e] == r["answer_text"]
        assert (
            r["generator"]["model"] == "stub-1"
            and r["generator"]["prompt_version"] == synth.PROMPT_VERSION
        )
        assert r["split"] == "dev" and r["type"] == "puntuale"
    assert st["rejected"].get("quote_not_found") and st["rejected"].get("passage_dependent")
    assert st["rejected"].get("duplicate")
    assert all(c["chat_template_kwargs"] == {"enable_thinking": False} for c in _Stub.calls)

    n_calls = len(_Stub.calls)
    st2 = synth.generate(
        [d],
        client,
        tmp_path,
        "t",
        target=100,
        window_tokens=400,
        windows_per_doc=10,
        max_per_doc=50,
        seed=1,
    )
    assert len(_Stub.calls) == n_calls and st2["accepted_now"] == 0  # everything already attempted


def test_per_doc_cap_and_target(tmp_path, server):
    st = synth.generate(
        [_doc()],
        synth.ClientStrata(server),
        tmp_path,
        "t2",
        target=2,
        window_tokens=400,
        windows_per_doc=10,
        seed=1,
    )
    assert st["accepted_total"] == 2


def test_judge_recognizes_answer(tmp_path, server):
    d = _doc()
    client = synth.ClientStrata(server)
    synth.generate(
        [d],
        client,
        tmp_path,
        "t3",
        target=1,
        window_tokens=400,
        windows_per_doc=10,
        seed=1,
    )
    rec = synth._read_jsonl(tmp_path / "t3.jsonl")[0]
    g = synth.judge(client, d, rec)
    assert g["found"] and g["standalone"] and g["iou"] == 1.0


def test_answer_type_is_tabella_when_inside_table_rows():
    assert synth.answer_type((100, 140), [(90, 150)]) == "tabella"
    assert synth.answer_type((100, 140), [(0, 50)]) == "puntuale"


def test_quote_with_smart_quotes_dashes_and_hyphenation_maps_back():
    text = "[[pagina 0]]\nIl costo delle Ope-\nrazioni “speciali” è 12 – 14 milioni di euro.\n"
    w = synth.Window("x", 13, len(text), (0, 0))
    quote = 'Il costo delle Operazioni "speciali" è 12 - 14 milioni di euro.'
    s, e = synth.find_quote(text, w, quote)
    assert text[s:e] == text[13:-1]  # span covers the real text including the line break
    assert synth.find_quote(text, w, "Il costo delle Operazioni sparite del tutto") is None


def test_generation_aborts_when_model_yields_nothing(tmp_path, server):
    _Stub.broken = True
    d = synth.SynthDoc(doc_id="e" * 16, text=_text(40), meta={"emittente": "X"}, lang="it")
    st = synth.generate(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "broken",
        target=50,
        window_tokens=400,
        windows_per_doc=30,
        seed=1,
    )
    assert st["windows"] == synth.CHECK_WINDOW and "aborted" in st
    row = synth._read_jsonl(tmp_path / "broken.tentativi.jsonl")[0]
    assert row["raw"] == "Non so che dire." and row["finish"] == "length"


def test_plan_windows_without_duplicates():
    # Documents with few windows compared to requested count: sparse sampling must not repeat
    for n_pages in (35, 29, 21, 36):
        d = synth.SynthDoc(doc_id="p" * 16, text=_text(n_pages), meta={}, lang="it")
        for seed in range(30):
            plan = synth.plan_windows([d], window_tokens=400, per_doc=16, seed=seed)
            assert len({w.wid for _, w in plan}) == len(plan)


def test_table_headers_by_geometry(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def blk(i, page, bbox, btype, cs=-1, ce=-1):
        x0, y0, x1, y1 = bbox
        return {
            "block_id": i,
            "page": page,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "type": btype,
            "char_start": cs,
            "char_end": ce,
        }

    rows = [
        blk(0, 0, (0, 0, 100, 40), "table"),
        blk(1, 0, (0, 0, 100, 10), "table_row", 10, 30),  # table A header
        blk(2, 0, (0, 10, 100, 20), "table_row", 31, 50),
        blk(3, 0, (0, 20, 100, 30), "table_row", 51, 70),
        blk(4, 0, (0, 50, 100, 80), "table"),
        blk(
            5, 0, (0, 50, 100, 60), "table_row", 71, 90
        ),  # table B header (no block in between)
        blk(6, 0, (0, 60, 100, 70), "table_row", 91, 110),
        blk(7, 1, (0, 0, 100, 10), "table_row", 120, 130),  # row outside any table: excluded
    ]
    (tmp_path / "blocks.parquet").parent.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "blocks.parquet")
    headers = synth.table_headers(tmp_path)
    assert headers[(51, 70)] == (10, 30) and headers[(31, 50)] == (10, 30)
    assert headers[(91, 110)] == (71, 90) and (120, 130) not in headers
    assert synth.answer_header((55, 65), headers) == (10, 30)
    assert synth.answer_header((12, 20), headers) is None  # is the header itself
    assert synth.answer_header((200, 210), headers) is None


def test_table_row_includes_header_in_spans(tmp_path, server):
    d = _doc()
    # Every "parametro P<n>" line becomes a table row; the header is the first line of the passage
    s0 = d.text.index("Il costruttore garantisce")
    e0 = s0 + len(FILLER_LINES[0])
    rows = []
    for line in d.text.splitlines(keepends=True):
        if "parametro P" in line:
            a = d.text.index(line)
            rows.append((a, a + len(line.rstrip("\n"))))
    d.table_rows = rows
    d.headers = {r: (s0, e0) for r in rows}
    synth.generate(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "tab",
        target=3,
        window_tokens=400,
        windows_per_doc=10,
        seed=1,
    )
    recs = synth._read_jsonl(tmp_path / "tab.jsonl")
    assert recs and all(r["type"] == "tabella" for r in recs)
    for r in recs:
        assert r["answer_char_spans"][1] == [s0, e0] and r["header_text"] == FILLER_LINES[0]
        assert r["answer_char_spans"][0] != r["answer_char_spans"][1]


# ----------------------------------------------------------------------------------
# p3: context, table header, and literal filters (all offline)
# ----------------------------------------------------------------------------------


def _extracted(tmp_path, text, blocks):
    """Mock extracted directory: text.txt and blocks.parquet with (type, page, bbox, start, end)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for i, (btype, page, bbox, cs, ce) in enumerate(blocks):
        x0, y0, x1, y1 = bbox
        rows.append(
            {
                "block_id": i,
                "page": page,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "type": btype,
                "char_start": cs,
                "char_end": ce,
            }
        )
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "text.txt").write_text(text, encoding="utf-8")
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "blocks.parquet")
    return tmp_path


def _line_span(text, fragment):
    a = text.index(fragment)
    return a, a + len(fragment)


def test_p2_and_p3_have_different_prompts_and_p2_is_unchanged():
    meta = {"emittente": "Beta", "titolo": "T", "anno": 2023, "tipo": "x"}
    p2 = synth.gen_messages(meta, "BRANO", "it", 3)
    assert p2 == synth.gen_messages(meta, "BRANO", "it", 3, version="p2")
    assert "Sezione" not in p2[1]["content"] and "nella tabella" not in p2[0]["content"]
    p3 = synth.gen_messages(
        meta,
        "BRANO",
        "it",
        3,
        version="p3",
        context=["Bilancio consolidato"],
        scope=["consolidato"],
    )
    assert "Bilancio consolidato" in p3[1]["content"] and "Ambito rilevato" in p3[1]["content"]
    assert "nel bilancio" in p3[0]["content"] and "AMBITO" in p3[0]["content"]
    en = synth.gen_messages(meta, "BRANO", "en", 3, version="p3")
    assert "SCOPE" in en[0]["content"] and "Sezione" not in en[1]["content"]
    with pytest.raises(ValueError):
        synth.gen_messages(meta, "BRANO", "it", 3, version="p9")


def test_window_context_carries_heading_and_running_headers(tmp_path):
    lines = ["[[pagina 0]]", "Copertina"]
    for n in range(1, 6):
        lines += [f"[[pagina {n}]]", "BILANCIO CONSOLIDATO 2023", "contenuto " + chr(97 + n) * 30]
    lines[3] = "Capitolo 4 - Bilancio consolidato"  # page 1 heading
    text = "\n".join(lines) + "\n"
    a, b = _line_span(text, "Capitolo 4 - Bilancio consolidato")
    ext_dir = _extracted(tmp_path, text, [("heading", 1, (0, 0, 10, 10), a, b)])
    d = synth.SynthDoc("c" * 16, text, {}, "it", directory=ext_dir)
    win = synth.Window(d.doc_id, text.index("[[pagina 5]]"), len(text), (5, 5))
    ctx = synth.window_context(d, win)
    assert "Capitolo 4 - Bilancio consolidato" in ctx and "BILANCIO CONSOLIDATO 2023" in ctx
    assert len(ctx) == len({c.lower() for c in ctx})
    # Without directory: empty list, no error
    assert synth.window_context(synth.SynthDoc("d" * 16, text, {}, "it"), win) == []
    # Directory without blocks.parquet: running headers only
    (ext_dir / "blocks.parquet").unlink()
    d2 = synth.SynthDoc("e" * 16, text, {}, "it", directory=ext_dir)
    assert synth.window_context(d2, win) == ["BILANCIO CONSOLIDATO 2023"]


def test_detected_scope_and_question_missing_it():
    assert synth.detect_scope(["Bilancio consolidato 2023", "Edizione aprile 2025"]) == [
        "consolidato / consolidated",
        "edizione / edition: aprile 2025",
    ]
    assert synth.detect_scope(["Nota integrativa"]) == []
    ctx = ["Prospetti del bilancio consolidato"]
    assert synth.missing_scope("Qual è l'utile di Alfa nel 2023?", ctx)
    assert not synth.missing_scope("Qual è l'utile consolidato di Alfa nel 2023?", ctx)
    assert not synth.missing_scope("Qual è l'utile di Alfa nel 2023?", ["Nota integrativa"])
    # Ambiguous perimeter (both in titles): do not decide programmatically
    assert not synth.missing_scope(
        "Qual è l'utile di Alfa?", ["bilancio consolidato", "bilancio separato"]
    )
    assert synth.missing_scope("What is Alfa net income?", ["Separate financial statements"])
    assert not synth.missing_scope(
        "What is Alfa standalone net income?", ["Separate financial statements"]
    )


def test_index_question_and_index_window():
    for q in (
        "A che pagina inizia il capitolo sui rischi di Alfa?",
        "What is listed on page 12 of the Alfa 2023 report?",
        "Quali voci contiene il sommario del rapporto Alfa 2023?",
        "What does the table of contents of the Alfa manual list?",
    ):
        assert synth.is_index_question(q), q
    assert not synth.is_index_question("Qual è l'indice di liquidità di Alfa nel 2023?")
    assert not synth.is_index_question("What was the FTSE MIB index close for Alfa in 2023?")

    entries = [
        f"{1 + i // 3}.{i % 3 + 1} Argomento numero {i} del manuale {10 + 4 * i}" for i in range(12)
    ]
    assert synth.is_index_window("Indice\n" + "\n".join(entries))
    dotted = "\n".join(
        f"Capitolo {i} della relazione sulla gestione {'.' * 20} {5 + 3 * i}" for i in range(10)
    )
    assert synth.is_index_window(dotted)
    # Single-column numeric table has similar lines, but numbers do not grow monotonically
    table = "\n".join(f"Voce di bilancio numero {i} {(i * 37) % 11 * 9 + 3}" for i in range(12))
    assert not synth.is_index_window(table)
    assert not synth.is_index_window("Una frase.\nUn'altra frase di testo corrente.\n" * 3)


def test_proper_names_absent_from_passage():
    passage = "L'Assemblea di Beta Industriale S.p.A. ha approvato a luglio il bilancio. Sede: Emilia-Romagna."
    meta = {"emittente": "Beta Industriale", "titolo": "Relazione", "anno": 2023}
    ctx = ["Gruppo Gamma"]

    def names(q, text=passage):
        return synth.names_not_in_passage(q, text, ctx, meta)

    assert names("Cosa ha approvato l'Assemblea di Beta Industriale?") == []
    assert names("Dove ha sede Beta Industriale in Emilia-Romagna?") == []
    assert names("Quale quota detiene il Gruppo Gamma in Beta Industriale?") == []  # name in title
    assert names("Cosa ha approvato Beta Industriale con Marco Rossi?") == ["Marco", "Rossi"]
    assert names("Cosa ha approvato la Betta Industriale nel 2023?") == ["Betta"]  # altered name
    # Name not in passage (even if elsewhere in document): rejected
    assert names("Quale quota detiene Delta Holding?") == ["Delta", "Holding"]
    # Full month name is not an altered name
    assert names("Cosa ha approvato Beta Industriale a July 2023?", passage + " Jul 2023") == []


def test_non_standalone_deictics_in_italian_and_english():
    for q in (
        "Qual è il valore previsto secondo la tabella tecnica?",
        "Quanto vale l'utile nel bilancio?",
        "Quali compensi sono indicati nella tabella?",
        "What is the net income in the financial statements?",
        "What value is given in the table, for Alfa?",
        "According to the report, what is the total?",
    ):
        assert synth.non_standalone_deictic(q), q
    for q in (
        "Qual è l'utile nel bilancio consolidato 2023 di Alfa?",
        "Quanto vale l'utile nel bilancio di Alfa S.p.A.?",
        "Quali compensi sono indicati nella tabella EU REM3 di Monte dei Paschi?",
        "What is the net income in the financial statements of Alfa Group?",
        "According to the Annual Report 2023, what is the total?",
        "Qual è l'utile netto di Alfa nel 2023?",
        # Document is named: capitalized noun or qualifier beyond the first six words
        "Quante ore di formazione eroga Widiba ogni anno secondo la Relazione sulla politica in materia di remunerazione 2023?",
        "According to the table summarizing main employee benefit plans in the Diasorin Annual Report 2024, what was the balance?",
    ):
        assert synth.non_standalone_deictic(q) is None, q
    # Metadata issuer in the question is enough to name the document
    q = "Quanto ammontano i costi del personale di Mediobanca secondo il bilancio consolidato?"
    assert synth.non_standalone_deictic(q)
    assert synth.non_standalone_deictic(q, {"emittente": "Mediobanca S.p.A."}) is None
    assert synth.non_standalone_deictic(q, {"emittente": "Banca Generali"})  # "banca" is generic
    # Explicit passage references remain a separate reason (p2 and repair)
    assert synth.passage_ref("Cosa dice il testo sull'utile di Alfa?")
    assert synth.passage_ref("Secondo il passo, quanto vale l'utile di Alfa?")
    assert synth.passage_ref("What is stated in the excerpt about Alfa?")
    assert not synth.passage_ref("Qual è l'utile netto di Alfa nel 2023?")


def test_fragments():
    assert synth.is_fragment("131", "puntuale")
    assert synth.is_fragment("3,5 4,2 5,0 +12% 2024 2025", "puntuale")
    assert synth.is_fragment("Compliant [ X ]", "puntuale")
    assert not synth.is_fragment(
        "Il costruttore garantisce la conformità alle norme vigenti.", "puntuale"
    )
    assert synth.is_fragment("1.200 1.100 +9%", "tabella")
    assert not synth.is_fragment("Ricavi 1.200 1.100", "tabella")
    assert not synth.is_fragment("S&P Global 54/100 56/100", "tabella")


def test_eval_header():
    row = "Ricavi 1.200 1.100"
    assert synth.eval_header("(Euro '000)\nVoce 2023 2022", row) == []
    assert synth.eval_header("Voce 31.12.2023 31.12.2022", row) == []
    assert synth.eval_header(None, row) == ["missing_header"]
    assert synth.eval_header("  ", row) == ["missing_header"]
    assert "data_header" in synth.eval_header("Totale 1.500 1.400 1.300", row)
    assert "caption_header" in synth.eval_header("Tabella 3 - Conto economico", row)
    # Row with two numbers and no year, period, or unit in header
    assert "header_missing_period_or_unit" in synth.eval_header("Voce Colonna A Colonna B", row)
    # More numeric cells than column labels
    assert "header_too_few_columns" in synth.eval_header("2023", "Ricavi 1.200 1.100 900")
    # Row with a single number does not require period or multiple columns
    assert synth.eval_header("Voce Importo", "Ricavi 1.200") == []


def test_table_header_p3_reuses_repair_rule(tmp_path):
    text = (
        "[[pagina 0]]\nRapporto annuale 2023\n"
        "Nel corso dell'esercizio sono state sostenute spese rilevanti.\n"
        "(Euro '000)\n"
        "Voce 31.12.2023 31.12.2022\n"
        "Ricavi 1.200 1.100\n"
        "Costi 900 800\n"
        "Utile 300 300\n"
    )
    rows = ["Voce 31.12.2023 31.12.2022", "Ricavi 1.200 1.100", "Costi 900 800", "Utile 300 300"]
    blocks = [("table", 0, (0, 0, 100, 45), -1, -1)]
    blocks += [
        ("table_row", 0, (0, 10 * i, 100, 10 * i + 9), *_line_span(text, r))
        for i, r in enumerate(rows)
    ]
    d = synth.SynthDoc(
        "t" * 16, text, {}, "it", directory=_extracted(tmp_path, text, blocks)
    )

    s, e = _line_span(text, "Costi 900 800")
    a, b = synth.table_header_p3(d, (s, e))
    # Units line above box is prepended; numeric dates do not split header;
    # sentence before table (ending with period) is excluded
    assert text[a:b] == "(Euro '000)\nVoce 31.12.2023 31.12.2022"
    assert synth.eval_header(text[a:b], "Costi 900 800") == []
    # Header row itself has no header above it
    assert synth.table_header_p3(d, _line_span(text, rows[0])) is None
    # Row outside any table or doc without blocks
    assert synth.table_header_p3(d, (5, 20)) is None
    assert (
        synth.table_header_p3(synth.SynthDoc("u" * 16, text, {}, "it"), (s, e))
        is None
    )


def test_table_header_p3_absent_when_no_rows_above(tmp_path):
    text = "[[pagina 0]]\nIntroduzione generale al documento.\nRicavi 1.200 1.100\nCosti 900 800\n"
    rows = ["Ricavi 1.200 1.100", "Costi 900 800"]
    blocks = [("table", 0, (0, 0, 100, 25), -1, -1)]
    blocks += [
        ("table_row", 0, (0, 10 * i, 100, 10 * i + 9), *_line_span(text, r))
        for i, r in enumerate(rows)
    ]
    d = synth.SynthDoc(
        "n" * 16, text, {}, "it", directory=_extracted(tmp_path, text, blocks)
    )
    # First row is a data row: no header in table and no header line above
    assert synth.table_header_p3(d, _line_span(text, "Costi 900 800")) is None


def test_rejection_reasons_p3_combines_filters():
    passage = "Beta Industriale S.p.A. ha chiuso l'esercizio 2023 con ricavi consolidati pari a 1.200 milioni di euro."
    quote = "ricavi consolidati pari a 1.200 milioni di euro"
    meta = {"emittente": "Beta Industriale", "anno": 2023}
    ok = "Quali ricavi consolidati ha registrato Beta Industriale S.p.A. nell'esercizio 2023?"
    assert synth.rejection_reasons_p3(ok, quote, "it", passage=passage, meta=meta) == []
    m = synth.rejection_reasons_p3(
        "Quali ricavi ha registrato Gamma Holding nel bilancio?",
        quote,
        "it",
        passage=passage,
        meta=meta,
    )
    assert "name_not_in_passage" in m and "non_standalone_deictic" in m
    assert (
        synth.rejection_reasons_p3(
            ok, quote, "it", passage=passage, meta=meta, context=["Bilancio consolidato"]
        )
        == []
    )  # question mentions "consolidati"
    m = synth.rejection_reasons_p3(
        "Quali ricavi ha registrato Beta Industriale S.p.A. nell'esercizio 2023?",
        quote,
        "it",
        passage=passage,
        meta=meta,
        context=["Bilancio separato"],
    )
    assert m == ["missing_scope"]
    # p3 max question length is larger than p2
    long_q = ok.rstrip("?") + " " + "ancora " * 40 + "?"
    assert 320 < len(long_q) <= synth.MAX_QUESTION_P3
    assert "question_length" not in synth.rejection_reasons_p3(
        long_q, quote, "it", passage=passage, meta=meta
    )
    assert "question_length" in synth.rejection_reasons(long_q, quote, "it")
    # Table: header matters
    m = synth.rejection_reasons_p3(
        ok, "Ricavi 1.200 1.100", "it", passage=passage, meta=meta, qtype="tabella"
    )
    assert "missing_header" in m
    # Index and fragment
    m = synth.rejection_reasons_p3(
        "A che pagina trovo i ricavi consolidati di Beta Industriale S.p.A. 2023?",
        "ricavi 12",
        "it",
        passage=passage,
        meta=meta,
    )
    assert "index_question" in m and "fragment" in m


def test_generate_p3_uses_context_writes_version_and_isolates_runs(tmp_path, server):
    d = _doc()
    heading = "Il costruttore garantisce la conformità alle norme tecniche vigenti per tutta la durata del contratto."
    a, b = _line_span(d.text, heading)
    d.directory = _extracted(
        tmp_path / "extracted", d.text, [("heading", 0, (0, 0, 10, 10), a, b)]
    )
    client = synth.ClientStrata(server)
    st = synth.generate(
        [d],
        client,
        tmp_path / "out",
        "p3run",
        target=2,
        window_tokens=400,
        windows_per_doc=10,
        max_per_doc=50,
        seed=1,
        prompt_version="p3",
    )
    recs = synth._read_jsonl(tmp_path / "out" / "p3run.jsonl")
    assert recs and st["accepted_total"] == len(recs)
    assert all(r["generator"]["prompt_version"] == "p3" for r in recs)
    assert all(heading in r["generator"]["context_lines"] for r in recs)
    call_msgs = _Stub.calls[0]["messages"]
    assert "Sezione e intestazioni" in call_msgs[1]["content"] and "AMBITO" in call_msgs[0]["content"]
    attempts = synth._read_jsonl(tmp_path / "out" / "p3run.tentativi.jsonl")
    assert all(t["version"] == "p3" for t in attempts)
    # Same run cannot be resumed with a different prompt version
    with pytest.raises(ValueError, match="fresh run name"):
        synth.generate(
            [d],
            client,
            tmp_path / "out",
            "p3run",
            target=2,
            window_tokens=400,
            prompt_version="p2",
        )
    with pytest.raises(ValueError, match="unknown prompt_version"):
        synth.generate([d], client, tmp_path / "out", "x", target=2, prompt_version="p9")


def test_generate_p3_skips_index_windows_without_calling_model(tmp_path, server):
    entries = "\n".join(
        f"{1 + i // 3}.{i % 3 + 1} Argomento del capitolo numero {i} della scheda {10 + 4 * i}"
        for i in range(30)
    )
    text = (
        "[[pagina 0]]\ncopertina\n[[pagina 1]]\nprefazione\n[[pagina 2]]\nIndice\n" + entries + "\n"
    )
    d = synth.SynthDoc("i" * 16, text, {"emittente": "X"}, "it")
    st = synth.generate(
        [d],
        synth.ClientStrata(server),
        tmp_path,
        "ind",
        target=5,
        window_tokens=3000,
        windows_per_doc=3,
        prompt_version="p3",
    )
    assert _Stub.calls == [] and st["rejected"] == {"index_window": 1}
    rows = synth._read_jsonl(tmp_path / "ind.tentativi.jsonl")
    assert rows[0]["rejections"] == ["index_window"] and rows[0]["version"] == "p3"
    assert (
        rows[0]["seconds"] == 0.0 and "raw" in rows[0]
    )  # strata_dataset summary sums seconds
