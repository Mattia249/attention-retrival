"""Question repair: contexts, literal candidates, deterministic checks, prompts, and parsing."""

from __future__ import annotations

import pytest

from cr.data import repair as R

# -------------------------------------------------------------------------------------- contexts


def test_narrow_context_marks_answer_and_replaces_newlines():
    text = "a" * 600 + "ANS\nWER" + "b" * 600
    s = 600
    e = s + len("ANS\nWER")
    c = R.narrow_context(text, (s, e))
    assert "⟦ANS ⏎ WER⟧" in c
    assert c.startswith("a" * R.MARGIN) and c.endswith("b" * R.MARGIN)
    blind = R.narrow_context(text, (s, e), marked=False)
    assert "⟦" not in blind and "ANS ⏎ WER" in blind


def test_extended_context_starts_2000_chars_before_window():
    text = "x" * 10_000
    c = R.extended_context(text, (5000, 6000), (5200, 5300))
    assert c.count("⟦") == 1 and c.count("⟧") == 1
    assert len(c.replace("⟦", "").replace("⟧", "")) == 6000 - (5000 - R.EXTRA_BEFORE)


# ----------------------------------------------------------------------------- tables and headers


def _fake_table():
    """Text with one line above the table + 4 table rows; the 4th is the answer row."""
    rows = [
        "euro 2021 2022 2023",
        "Dec 23 Dec 22",
        "mn Published Managerial adjustments",
        "Revenues 14,897.3 14,897.3 20,082.0",
        "Net result 483.2 (66.2) 417.0",
    ]
    text, pos = "", []
    for r in rows:
        pos.append((len(text), len(text) + len(r)))
        text += r + "\n"
    blocks = [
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
        blocks.append({"block_id": i, "page": 1, "x0": 12, "y0": 100 + 20 * i, "x1": 480, "y1": 110 + 20 * i,
                        "type": "table_row", "char_start": a, "char_end": b})  # fmt: skip
    return text, pos, blocks


def test_structure_reconstructs_table_by_geometric_containment():
    text, pos, blocks = _fake_table()
    st = R.Structure.from_rows(blocks)
    rows, idx = st.table_of_row(pos[4][0] + 3)  # inside 'Net result ...'
    assert [text[r.start : r.end].split()[0] for r in rows] == ["Dec", "mn", "Revenues", "Net"]
    assert idx == 3
    assert st.table_of_row(0) is None  # line above the table is not a table_row


def test_candidates_heuristic_and_contiguous_span():
    text, pos, blocks = _fake_table()
    rows, idx = R.Structure.from_rows(blocks).table_of_row(pos[4][0] + 3)
    cand = R.candidate_headers(text, rows, idx)
    assert [c["source"] for c in cand] == ["above", "table", "table", "table"]
    assert cand[0]["text"] == "euro 2021 2022 2023" and [c["id"] for c in cand] == [1, 2, 3, 4]
    # heuristic stops at the first data row ('Revenues 14,897.3 ...')
    assert R.header_heuristic(cand) == [2, 3]
    # adjacent rows -> single span; gap -> None (layout cannot represent two spans)
    a, b = R.span_from_rows(text, cand, [2, 3])
    assert text[a:b] == "Dec 23 Dec 22\nmn Published Managerial adjustments"
    assert R.span_from_rows(text, cand, [1, 3]) is None
    assert R.span_from_rows(text, cand, [9]) is None and R.span_from_rows(text, cand, []) is None


def test_data_row():
    assert R.data_row("Revenues 14,897.3 14,897.3 20,082.0")
    assert R.data_row("Net result 483.2 (66.2) 417.0*")
    assert not R.data_row("Dec 23 Dec 22")
    assert not R.data_row("Income statement 2023 ∆ % ∆ % 2022")


# --------------------------------------------------------------------------- deterministic checks


def test_d1_finds_altered_name_and_suggests_literal_form():
    words = {
        "angelica": "Angelica",
        "visconti": "Visconti",
        "diasorin": "Diasorin",
        "annual": "Annual",
        "report": "Report",
    }
    found = R.d1_missing_names(
        "Quanto guadagna Angela Visconti in Diasorin's Annual Report?", words
    )
    assert found == [{"word": "Angela", "nearest": "Angelica"}]
    # first word is ignored, and a name present in metadata is not flagged
    assert R.d1_missing_names("Qual e' il ricavo?", words) == []
    assert (
        R.d1_missing_names("Il bilancio Cerved 2023", words, meta_text="Cerved Group — Bilancio")
        == []
    )


def test_d3_index():
    assert R.d3_index("4.14.5.1 Analog I/O Board 151")
    assert R.d3_index("136")
    assert not R.d3_index("Net result 483.2 (66.2) 417.0")
    assert R.d3_index("normal row", header="4.14.2 Expansion I/O Boards 136\n4.14.3 Other 140")


def test_overlap_and_fingerprints():
    assert (
        R.lexical_overlap(
            "quanto vale il margine di interesse?", "Il margine di interesse vale 10"
        )
        > 0.5
    )
    assert R.lexical_overlap("???", "x") == 0.0
    short = R.dup_tokens("only a few words here")
    assert R.fingerprints(short) == []
    long = R.dup_tokens(" ".join(f"w{i}" for i in range(40)))
    fps = R.fingerprints(long)
    assert 1 <= len(fps) <= 2 and all(len(i.split()) == 8 for i in fps)


# ---------------------------------------------------------------------------- document and titles


def _doc(tmp_path, pages: dict[int, str]):
    d = tmp_path / "doc"
    d.mkdir()
    (d / "text.txt").write_text(
        "".join(f"[[pagina {n}]]\n{t}\n" for n, t in pages.items()), encoding="utf-8"
    )
    return R.DocContext("d1", d)


def test_document_pages_and_running_headers(tmp_path):
    running = "03. Statutory Financial Statements of Diasorin S.p.A."
    pages = {
        n: f"{running} {n}\n"
        + "".join(f"{'abcdef'[n - 1] * 5}{k} page filler text\n" for k in "xyz")
        + f"Page body {n} with more text\n"
        + "".join(f"{'ghijkl'[n - 1] * 5}{k} more filler here\n" for k in "xyz")
        + f"Last line {n}"
        for n in range(1, 6)
    }
    doc = _doc(tmp_path, pages)
    pos = doc.text.index("Page body 4")
    assert doc.page_of(pos) == 4 and doc.page_of(0) == 1
    assert running in doc.nearby_running_headers(pos)[0]
    # a line appearing on fewer than 3 pages is not a running header
    assert all("Page body" not in r for r in doc.nearby_running_headers(pos))
    assert doc.words["diasorin"] == "Diasorin"


def test_candidate_titles_include_running_headings_and_metadata(tmp_path):
    running = "Other information: Corporate & Investment Banking"
    pages = {n: f"{running}\nBody {n}\nGeneric fixed footer line" for n in range(1, 5)}
    doc = _doc(tmp_path, pages)
    pos = doc.text.index("Body 3")
    h0 = doc.text.index("Body 2")
    doc._structure = R.Structure.from_rows(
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
                "char_end": h0 + 6,
            }
        ]
    )
    titles = R.candidate_titles(doc, pos, {"emittente": "BBVA", "titolo": "Resultados", "anno": 2023})
    texts = [t["text"] for t in titles]
    assert (
        running in texts
        and "Body 2" in texts
        and texts[-1].startswith("BBVA — Resultados (2023)")
    )
    assert [t["id"] for t in titles] == list(range(1, len(titles) + 1))
    assert len(texts) == len({x.lower() for x in texts})  # no duplicates


# ---------------------------------------------------------------------------- prompts and parsing


def _item(qtype="tabella"):
    return {
        "gid": "g001", "type": qtype, "question": "How much?", "answer": "Net 1", "ctx_blind": "passage", "ctx_extended": "ext",
        "titles": [{"id": 1, "text": "Spain"}], "cand_headers": [{"id": 1, "text": "2023 2022"}],
    }  # fmt: skip


def test_triage_tasks_ids_chain_and_fixed_prefix():
    tasks = R.triage_tasks(
        [_item("tabella"), {**_item("puntuale"), "gid": "g002", "cand_headers": []}]
    )
    ids = [t["id"] for t in tasks]
    assert (
        ids.count("g001_T6") == 1 and "g002_T6" not in ids
    )  # T6 only for tables with candidates
    assert {"g001_T1", "g001_T2", "g001_T3a", "g001_T3b", "g001_T4"} <= set(ids)
    assert not any(i.endswith("_T5") for i in ids)  # T5 is not in base triage
    t3b = next(t for t in tasks if t["id"] == "g001_T3b")
    assert "{{g001_T3a.output}}" in t3b["prompt"]
    assert all(t["prompt"].startswith(R.INSTRUCTIONS) for t in tasks)  # shared prefix -> cache
    assert all(
        t["tools"] == ["none"] and t["retries"] == 0 and t["thinking"] == "low" for t in tasks
    )


def test_extract_json_and_validation():
    assert R.extract_json('```json\n{"autonoma": "si", "manca": "nulla"}\n```') == {
        "autonoma": "si",
        "manca": "nulla",
    }
    assert R.extract_json('Here: {"titolo": 3} end') == {"titolo": 3}
    assert R.extract_json("no json") is None and R.extract_json("") is None
    assert R.valid_output("T2", {"autonoma": "si", "manca": "nulla"})
    assert not R.valid_output("T2", {"autonoma": "maybe", "manca": "nulla"})
    assert not R.valid_output("T2", {"autonoma": "si"})
    assert R.valid_output("T3a", {"titolo": 0, "ambito": "segmento"})
    assert not R.valid_output("T3a", {"titolo": "0", "ambito": "segmento"})
    assert not R.valid_output("T3a", {"titolo": 1}) and not R.valid_output(
        "T3a", {"titolo": 1, "ambito": "x"}
    )
    assert R.valid_output("T3b", {"nomina": "non_applicabile"}) and not R.valid_output(
        "T3b", {"nomina": "idk"}
    )
    assert R.valid_output("T6", {"righe": [1, 2]}) and R.valid_output("T6", {"righe": []})
    assert not R.valid_output("T6", {"righe": ["1"]}) and not R.valid_output("T6", None)
    assert R.valid_output("T1", {"risposta": "NON_TROVATO"})


def test_d1_pairs_finds_altered_first_and_last_name(tmp_path):
    # "Angela" appears in the document (another person): single-word d1 misses it, pair check catches it
    doc = _doc(
        tmp_path,
        {
            1: "Angelica Visconti e' consigliere.\nAngela Rossi presiede il comitato.\nNet Revenues 10"
        },
    )
    words, pairs = doc.words, doc.pairs
    assert "angela" in words
    found = R.d1_pairs("Quali cariche ricopre Angela Visconti in azienda?", pairs, words)
    assert found == [{"pair": "Angela Visconti", "nearest": "Angelica Visconti"}]
    # exact pair present -> nothing; singular/plural difference -> nothing
    assert R.d1_pairs("Quali cariche ricopre Angelica Visconti?", pairs, words) == []
    assert R.d1_pairs("Quanto vale Net Revenue oggi?", pairs, words) == []
    # unknown pair with no close match -> nothing (regular phrase, not an altered name)
    assert R.d1_pairs("Parla Mario Bianchi", pairs, words) == []


def test_fingerprints_of_short_table_row_is_full_row():
    tokens = R.dup_tokens("Total assets 775,558 8.9 712,092 662,885")
    assert len(tokens) >= 8
    assert R.fingerprints(tokens) == [" ".join(tokens)]
    assert R.fingerprints(R.dup_tokens("too short here")) == []


# ------------------------------------------------------------------------------------ T1 and span


def _t1_text():
    text = (
        "Long prefix. " * 30
        + "Il margine di interesse e' pari a 1.200 milioni\nnel 2023. "
        + "Long tail. " * 30
    )
    s = text.index("Il margine")
    e = text.index("nel 2023.") + len("nel 2023.")
    return text, (s, e)


def test_position_t1_in_span_even_with_newlines_and_markers():
    text, span = _t1_text()
    p = R.position_t1(text, span, "Il margine di interesse e' pari a 1.200 milioni ⏎ nel 2023.")
    assert p["status"] == "in_span" and p["span_coverage"] > 0.95
    assert text[p["start"] : p["end"]].startswith("Il margine")


def test_position_t1_not_found_non_literal_outside_and_beyond():
    text, span = _t1_text()
    assert R.position_t1(text, span, "NON_TROVATO")["status"] == "not_found"
    assert R.position_t1(text, span, "")["status"] == "not_found"
    assert R.position_t1(text, span, "invented sentence not in text")["status"] == "non_literal"
    assert R.position_t1(text, span, "Long prefix. Long prefix.")["status"] == "outside"
    # T1 covers the span and much more: span is truncated
    long = "Long prefix. Il margine di interesse e' pari a 1.200 milioni nel 2023. Long tail. Long tail."
    assert R.position_t1(text, span, long)["status"] == "beyond_span"
    # T1 covers only the start of the span and extends outside: straddling
    straddling = "Long prefix. Il margine di interesse"
    assert R.position_t1(text, span, straddling)["status"] == "straddling"


def test_span_from_candidates_requires_consecutive_and_contiguous_rows():
    text, pos, blocks = _fake_table()
    rows, idx = R.Structure.from_rows(blocks).table_of_row(pos[4][0] + 3)
    cand = R.candidate_headers(text, rows, idx)
    assert [c["contiguous_next"] for c in cand] == [True, True, True, False]
    a, b = R.span_from_candidates(cand, [2, 3])
    assert text[a:b] == "Dec 23 Dec 22\nmn Published Managerial adjustments"
    assert R.span_from_candidates(cand, [1, 3]) is None  # non-consecutive
    assert R.span_from_candidates(cand, [9]) is None and R.span_from_candidates(cand, []) is None
    assert R.span_from_candidates(cand, [3, 2]) == R.span_from_candidates(cand, [2, 3])
    # a page marker in between breaks contiguity
    cand[0]["contiguous_next"] = False
    assert R.span_from_candidates(cand, [1, 2]) is None


# ----------------------------------------------------------------------------------- model tiers

TRIVIAL = ("T1", "T2", "T4", "T1v", "T2v")
NON_TRIVIAL = ("T3a", "T3b", "T6", "R1", "T3bv")


def test_preset_r1_is_all_luna_low_and_judge_sol_medium():
    assert set(R.TIERS["r1"]) == set(R.TASK_TYPES) == set(TRIVIAL + NON_TRIVIAL + ("J",))
    for kind in TRIVIAL + NON_TRIVIAL:
        assert R.tier_model("r1", kind) == (R.MODEL_LUNA, "low")
    assert R.tier_model("r1", "J") == (R.MODEL_SOL, "medium")
    assert R.MODEL_TERRA == "openai-codex/gpt-6.1-terra"


def test_preset_r1t_trivial_luna_non_trivial_terra_judge_sol():
    for kind in TRIVIAL:
        assert R.tier_model("r1t", kind) == (R.MODEL_LUNA, "low")
    for kind in NON_TRIVIAL:
        assert R.tier_model("r1t", kind) == (R.MODEL_TERRA, "low")
    assert R.tier_model("r1t", "J") == (R.MODEL_SOL, "medium")
    assert R.ADVISOR == (
        R.MODEL_TERRA,
        "low",
    )  # advisor is always Terra regardless of tier


def test_unknown_tier_or_task_type_raises_clear_error():
    with pytest.raises(ValueError, match="unknown tier.*r1, r1t"):
        R.tier_model("zzz", "T1")
    with pytest.raises(ValueError, match="unknown task_type"):
        R.tier_model("r1", "T9")


def test_triage_tasks_take_model_and_thinking_from_tier():
    items = [_item("tabella")]
    r1 = {t["id"]: t for t in R.triage_tasks(items)}  # default: r1
    r1t = {t["id"]: t for t in R.triage_tasks(items, tier="r1t")}
    assert (
        set(r1) == set(r1t) == {"g001_T1", "g001_T2", "g001_T3a", "g001_T3b", "g001_T4", "g001_T6"}
    )
    assert {t["model"] for t in r1.values()} == {R.MODEL_LUNA}
    for name in ("T1", "T2", "T4"):
        assert r1t[f"g001_{name}"]["model"] == R.MODEL_LUNA
    for name in ("T3a", "T3b", "T6"):
        assert r1t[f"g001_{name}"]["model"] == R.MODEL_TERRA
    # everything else stays unchanged: prompts, tools=none, retries=0, thinking=low, timeout=120
    for tid, t in r1t.items():
        assert t["prompt"] == r1[tid]["prompt"] and t["thinking"] == "low"
        assert t["tools"] == ["none"] and t["retries"] == 0 and t["timeout"] == 120
    # T3a -> T3b chain preserved
    assert "{{g001_T3a.output}}" in r1t["g001_T3b"]["prompt"]


def test_triage_tasks_explicit_model_overrides_tier():
    tasks = R.triage_tasks([_item("tabella")], "other/model")
    assert {t["model"] for t in tasks} == {"other/model"}
    assert {t["thinking"] for t in tasks} == {"low"}
    assert [t["id"] for t in tasks] == [t["id"] for t in R.triage_tasks([_item("tabella")])]
    # even with tier r1t, explicit model wins
    tasks = R.triage_tasks([_item("tabella")], model="other/model", tier="r1t")
    assert {t["model"] for t in tasks} == {"other/model"}
