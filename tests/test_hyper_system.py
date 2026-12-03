"""Comprehensive unit and end-to-end integration tests for ``cr.hyper``.

Uses strictly synthetic fixtures (zero access to ``data/eval/golden_v1``) to verify
every algorithmic mechanism:
  - Lossless de-hyphenation + byte-exact char offset mapping
  - Exact alphanumeric code canonicalization & corpus acronym alias mining
  - PageIndex Document Tree & explicit cross-reference jumps
  - Multi-column & 2-page spread table stitching + Statutory/Consolidated disambiguation
  - Reale-Mutua-style vector-primitive explosion filtering in visual region detection
  - HippoRAG 2 hub-damped CSR Personalized PageRank (hub bias suppression + cross-doc bridge)
  - Dartboard Relevant Information Gain diversity + atomic bridge-pair preservation
  - QUITO-X Information-Bottleneck pruning preserving table headers, codes, and footnotes
  - End-to-end HyperCorpusCompiler + HyperRetrievalEngine closed-loop multi-hop & abstention
  - Standardized 5-metric golden evaluator math.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

from cr.hyper.compiler import CompilerConfig, HyperCorpusCompiler, RawDocInput
from cr.hyper.doc_tree import DocumentTreeStore, build_document_tree
from cr.hyper.engine import EngineConfig, HyperRetrievalEngine
from cr.hyper.graph_ppr import AssociativeGraphIndex
from cr.hyper.reranker_verifier import (
    DartboardCandidate,
    LexicalHeuristicVerifier,
    QRHeadSaliencePruner,
    dartboard_select,
)
from cr.hyper.table_store import StructuredTableStore, extract_tables_from_blocks
from cr.hyper.text_clean import (
    canonicalize_code,
    clean_text_with_offset_map,
    extract_acronym_aliases,
    extract_codes,
    extract_cross_refs,
)
from cr.hyper.types import QueryProfile
from cr.hyper.visual_index import filter_and_cluster_figure_blocks


def test_lossless_dehyphenation_and_offset_map() -> None:
    raw = "Il codice A02B-0323-J802#35 si applica sola-\nmente ai resi-\ndui l\u2019anno 2024."
    cleaned = clean_text_with_offset_map(raw)
    assert "A02B-0323-J802#35" in cleaned.clean
    assert "solamente" in cleaned.clean
    assert "residui" in cleaned.clean
    assert "l'anno" in cleaned.clean
    assert len(cleaned.clean) == len(cleaned.clean_to_raw)

    # Verify byte-exact offset restoration back to original raw_text
    idx = cleaned.clean.index("solamente")
    r0, r1 = cleaned.to_raw_span(idx, idx + len("solamente"))
    assert raw[r0:r1] == "sola-\nmente"

    idx2 = cleaned.clean.index("A02B-0323-J802#35")
    c0, c1 = cleaned.to_raw_span(idx2, idx2 + len("A02B-0323-J802#35"))
    assert raw[c0:c1] == "A02B-0323-J802#35"


def test_code_extraction_and_acronym_alias_mining() -> None:
    text = (
        "The Water Recycling System (WRS) complies with IEC 61508 and EN 50470-3. "
        "Part number A02B-0323-J802#35 raises alarm 7H-04 on register WDTE. "
        "ISIN IT0005632606.\n"
        "PFN: Posizione Finanziaria Netta\n"
        "CAGR (Compound Annual Growth Rate) reached 8.5%."
    )
    codes = extract_codes(text)
    canons = {canonicalize_code(c) for c in codes}
    assert "a02b0323j80235" in canons
    assert "7h04" in canons
    assert "iec61508" in canons
    assert "en504703" in canons
    assert "it0005632606" in canons

    aliases = extract_acronym_aliases(text)
    assert "WRS" in aliases and any("Water Recycling System" in e for e in aliases["WRS"])
    assert "PFN" in aliases and any("Posizione Finanziaria Netta" in e for e in aliases["PFN"])
    assert "CAGR" in aliases and any("Compound Annual Growth Rate" in e for e in aliases["CAGR"])


def test_document_tree_and_cross_ref_resolution() -> None:
    raw = (
        "[[page 1]]\n"
        "1. Relazione sulla Gestione\n"
        "I risultati consolidati del 2024 sono descritti in dettaglio (vedi Nota 14 e pag. 3).\n"
        "[[page 2]]\n"
        "2. Rischi Operativi\n"
        "Dettagli generali sui rischi di mercato.\n"
        "[[page 3]]\n"
        "Nota 14 - Accantonamenti e Deroghe\n"
        "Il fondo rischi consolidato ammonta a 18,4 milioni di euro.\n"
    )
    headings = [
        (
            raw.index("1. Relazione"),
            raw.index("1. Relazione") + 27,
            "1. Relazione sulla Gestione",
            1,
        ),
        (raw.index("2. Rischi"), raw.index("2. Rischi") + 19, "2. Rischi Operativi", 1),
        (raw.index("Nota 14"), raw.index("Nota 14") + 34, "Nota 14 - Accantonamenti e Deroghe", 2),
    ]
    nodes = build_document_tree("doc_a", raw, title="Bilancio 2024", headings=headings)
    assert len(nodes) == 4  # root + 3 sections
    assert any("Nota 14" in n.section_path for n in nodes)

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    tstore = DocumentTreeStore(conn)
    tstore.add_nodes(nodes)

    xrefs = extract_cross_refs(raw)
    assert any(x.ref_kind == "note" and x.target == "14" for x in xrefs)
    assert any(x.ref_kind == "page" and x.target == "3" for x in xrefs)

    resolved = tstore.register_unit_cross_refs("doc_a", 101, raw[:180], nodes, n_pages=3)
    assert len(resolved) >= 1
    assert any(tgt_pg == 2 for _, _, tgt_pg in resolved)  # 0-based page 2 == human page 3
    conn.close()


def test_structured_table_stitching_and_scope_disambiguation() -> None:
    # Build two consecutive-page table blocks (spread continuation) + a separate statutory table
    r0 = "Metric 2023 2024"
    r1 = "Revenue 100.0 125.0"
    r2 = "EBITDA 22.0 31.5"
    r3 = "NetIncome 11.0 16.2"
    r4 = "Metric 2023 2024"
    r5 = "EBITDA 5.1 6.4"

    raw = (
        "[[page 1]]\nConsolidated Financial Highlights (EUR million)\n"
        f"{r0}\n{r1}\n"
        "[[page 2]]\n"
        f"{r2}\n{r3}\n"
        "[[page 3]]\nStatutory Separate Financial Highlights (EUR million)\n"
        f"{r4}\n{r5}\n"
    )

    def _blk(bid: int, pg: int, txt: str) -> dict:
        cs = raw.index(txt) if bid != 5 else raw.rindex(txt)
        return {
            "block_id": bid,
            "page": pg,
            "type": "table_row",
            "char_start": cs,
            "char_end": cs + len(txt),
        }

    blocks = [
        _blk(1, 0, r0),
        _blk(2, 0, r1),
        _blk(3, 1, r2),
        _blk(4, 1, r3),
        {
            "block_id": 99,
            "page": 2,
            "type": "heading",
            "char_start": raw.index("Statutory"),
            "char_end": raw.index("Statutory") + 40,
        },
        _blk(5, 2, r4),
        _blk(6, 2, r5),
    ]
    # Supply word x-coordinates so 3 columns are cleanly inferred
    words = []
    for bid, txt in [(1, r0), (2, r1), (3, r2), (4, r3), (5, r4), (6, r5)]:
        parts = txt.split()
        xs = [40.0, 220.0, 340.0]
        for p, x in zip(parts, xs, strict=False):
            words.append({"block_id": bid, "x0": x, "x1": x + 40.0, "text": p})

    tables = extract_tables_from_blocks("doc_fin", raw, blocks, words)
    # Pages 0 + 1 MUST stitch into 1 unified consolidated table; page 2 remains statutory table!
    assert len(tables) == 2
    assert tables[0].page_start == 0 and tables[0].page_end == 1
    assert tables[0].n_cols == 3
    assert len(tables[0].rows) == 3  # Revenue, EBITDA, NetIncome
    assert "consolidated" in tables[0].scopes
    assert "statutory" in tables[1].scopes

    # Verify scope disambiguation in SQLite table search
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    tstore = StructuredTableStore(conn)
    tables[0].unit_id = 10
    tables[1].unit_id = 20
    tstore.add_tables(tables)

    hits_stat = tstore.search_table_rows(
        "Statutory EBITDA 2024", years=["2024"], scopes=["statutory"]
    )
    assert hits_stat and hits_stat[0]["unit_id"] == 20
    hits_cons = tstore.search_table_rows(
        "Consolidated EBITDA 2024", years=["2024"], scopes=["consolidated"]
    )
    assert hits_cons and hits_cons[0]["unit_id"] == 10
    conn.close()


def test_visual_vector_primitive_bug_filter() -> None:
    # Simulate Reale Mutua pathological page: 1,500 microscopic 2x2 decorative dots/lines +
    # full-page background rect + running header logo + 1 genuine 220x160 chart cluster!
    fig_blocks: list[dict] = [
        {"type": "figure", "page": 4, "x0": 0, "y0": 0, "x1": 595, "y1": 842},  # full-page bg
        {"type": "figure", "page": 4, "x0": 20, "y0": 10, "x1": 90, "y1": 35},  # header logo
    ]
    # 1,200 tiny decorative micro-primitives scattered across page
    for i in range(1200):
        x = 50.0 + (i % 50) * 10.0
        y = 100.0 + (i // 50) * 20.0
        fig_blocks.append(
            {"type": "figure", "page": 4, "x0": x, "y0": y, "x1": x + 2.0, "y1": y + 2.0}
        )
    # Genuine stacked bar chart region composed of 12 bars at x=80..360, y=220..420
    for b in range(12):
        bx = 90.0 + b * 20.0
        fig_blocks.append(
            {"type": "figure", "page": 4, "x0": bx, "y0": 240.0, "x1": bx + 16.0, "y1": 410.0}
        )

    filtered = filter_and_cluster_figure_blocks(fig_blocks, page_width=595.0, page_height=842.0)
    assert 4 in filtered
    assert len(filtered[4]) == 1
    x0, y0, x1, y1 = filtered[4][0]
    assert x0 <= 95.0 and x1 >= 320.0 and y0 <= 245.0 and y1 >= 405.0


def test_hipporag2_hub_damped_ppr_beats_hub_bias_and_bridges_cross_doc() -> None:
    # Unit 1 (Doc A): target "AlphaGroup" + bridge "Helios Storage" + noisy hub "Company"
    # Unit 2 (Doc B): bridge "Helios Storage" + answer (NO direct mention of "AlphaGroup"!)
    # Units 3..32: 30 distractors sharing generic hub "Company"
    records: list[tuple[int, str, list[tuple[str, float]]]] = [
        (1, "doc_a", [("ent:alphagroup", 2.0), ("ent:helios storage", 2.0), ("ent:company", 1.5)]),
        (2, "doc_b", [("ent:helios storage", 2.0), ("code:hs900", 2.5)]),
    ]
    for uid in range(3, 33):
        records.append((uid, f"doc_noise_{uid}", [("ent:company", 2.0), ("ent:market", 1.5)]))

    graph = AssociativeGraphIndex.build(records, hub_alpha=0.50)
    hits = graph.personalized_pagerank(
        seed_units={1: 1.0},
        exclude_seed_units=True,
        cross_doc_boost=1.4,
        top_k=5,
    )
    assert hits, "Expected PPR activations"
    # Rare cross-doc bridge unit 2 MUST outrank all 30 noisy hub distractors!
    assert hits[0].unit_id == 2
    assert any("helios storage" in b for b in hits[0].bridges)


def test_dartboard_eliminates_redundancy_and_preserves_bridge_pairs() -> None:
    # Candidate 0 and 1 are near-duplicates covering facet {0}.
    # Candidate 2 covers facet {1} and is bridge-paired with candidate 0!
    cands = [
        DartboardCandidate(
            unit_id=1,
            doc_id="d1",
            char_start=0,
            char_end=300,
            n_tokens=180,
            relevance_score=2.5,
            rerank_prob=0.92,
            dig_gain=1.5,
            text="AlphaGroup acquired Solaris Grid Srl in 2024 as its renewable subsidiary.",
            covered_facets=frozenset({0}),
            bridge_group=1,
        ),
        DartboardCandidate(
            unit_id=2,
            doc_id="d1",
            char_start=10,
            char_end=305,
            n_tokens=180,
            relevance_score=2.45,
            rerank_prob=0.90,
            dig_gain=0.05,
            text="AlphaGroup acquired Solaris Grid Srl in 2024 as its renewable subsidiary.",
            covered_facets=frozenset({0}),
            bridge_group=None,
        ),
        DartboardCandidate(
            unit_id=3,
            doc_id="d2",
            char_start=0,
            char_end=260,
            n_tokens=180,
            relevance_score=1.7,
            rerank_prob=0.80,
            dig_gain=1.8,
            text="Solaris Grid Srl installed 420 MW of photovoltaic capacity in 2024.",
            covered_facets=frozenset({1}),
            bridge_group=1,
        ),
    ]
    # Tight 400-token budget fits 2 units: MUST pick {0, 2} (both hops), NOT {0, 1} duplicate!
    picked = dartboard_select(cands, budget_tokens=400)
    assert picked == [0, 2]


def test_quito_ib_pruning_preserves_headers_codes_and_footnotes() -> None:
    filler = " ".join(
        f"Background corporate narrative sentence number {i} without numeric codes."
        for i in range(45)
    )
    tbl_text = (
        "| Model Code | Max Temp | Protection |\n"
        "| --- | --- | --- |\n"
        + "\n".join(f"| MOD-{i:03d} | 60C | IP54 |" for i in range(40))
        + "\n| EXCGSM01 | 85C | IP67 |\n"
        "Nota: In deroga, IP67 richiede guarnizione certificata.\n"
    )
    pruner = QRHeadSaliencePruner(use_gpu_qrhead=False)
    prof = QueryProfile(
        raw_query="Qual e la protezione del codice EXCGSM01?",
        clean_query="Qual e la protezione del codice EXCGSM01?",
        exact_codes=["EXCGSM01"],
        canonical_codes=["excgsm01"],
    )
    pruned_tbl, _ = pruner.prune_text(prof.raw_query, prof, tbl_text, kind="table", max_tokens=120)
    assert "| Model Code | Max Temp | Protection |" in pruned_tbl
    assert "EXCGSM01" in pruned_tbl
    assert "Nota: In deroga" in pruned_tbl

    prose = f"{filler}\n\nIl modulo EXCGSM01 opera fino a 85 gradi Celsius.\n\n{filler}"
    pruned_prose, _ = pruner.prune_text(prof.raw_query, prof, prose, kind="text", max_tokens=90)
    assert "EXCGSM01" in pruned_prose
    assert len(pruned_prose) < len(prose)


def test_end_to_end_hyper_compile_and_closed_loop_query(tmp_path: Path) -> None:
    # Multi-doc synthetic benchmark testing ALL 6 challenge regimes!
    doc1_text = (
        "[[page 1]]\n"
        "1. Manuale Tecnico Sistema WRS\n"
        "Il Water Recycling System (WRS) controlla la pressione idraulica industriale.\n"
        "Per la scheda elettronica A02B-0323-J802#35 il codice allarme ERR-402B "
        "indica sovratemperatura sopra 85 gradi Celsius (vedi Nota 14).\n\n"
        "[[page 2]]\n"
        "2. Procedura Standard\n"
        "La manutenzione ordinaria del Water Recycling System prevede sostituzione "
        "filtro ogni 6 mesi.\n"
        "Salvo deroga espressa per impianti sotto 50 kW, il controllo e trimestrale.\n\n"
        "[[page 3]]\n"
        "Nota 14 - Azione Correttiva Sovratemperatura\n"
        "Quando scatta l'allarme ERR-402B bisogna azzerare il registro WDTE entro 30 secondi.\n"
    )
    doc2_text = (
        "[[page 1]]\n"
        "1. Relazione Annuale Gruppo Alfa 2024\n"
        "Nel 2024 il Gruppo Alfa detiene il 100% della controllata Solaris Grid Srl.\n\n"
        "Consolidated Financial Table (EUR million)\n"
        "| Metric | 2023 | 2024 |\n"
        "| --- | --- | --- |\n"
        "| EBITDA | 180.0 | 215.4 |\n\n"
        "Statutory Financial Table (EUR million)\n"
        "| Metric | 2023 | 2024 |\n"
        "| --- | --- | --- |\n"
        "| EBITDA | 40.0 | 48.2 |\n"
    )
    doc3_text = (
        "[[page 1]]\n"
        "1. Rapporto Sostenibilita Solaris Grid Srl 2024\n"
        "Solaris Grid Srl gestisce 420 MW di capacita fotovoltaica installata in Italia.\n"
    )

    docs = [
        RawDocInput(
            doc_id="manual_wrs",
            raw_text=doc1_text,
            title="Manuale WRS",
            issuer="Alfa Tech",
            lang="it",
            n_pages=3,
        ),
        RawDocInput(
            doc_id="annual_alfa",
            raw_text=doc2_text,
            title="Relazione Alfa 2024",
            issuer="Gruppo Alfa",
            lang="it",
            n_pages=1,
        ),
        RawDocInput(
            doc_id="esg_solaris",
            raw_text=doc3_text,
            title="ESG Solaris Grid 2024",
            issuer="Solaris Grid",
            lang="it",
            n_pages=1,
        ),
    ]

    idx_dir = tmp_path / "hyper_idx"
    compiler = HyperCorpusCompiler(CompilerConfig(use_heron_layout=False, build_colbert=False))
    manifest = compiler.compile(docs, idx_dir)
    assert manifest["n_docs"] == 3
    assert manifest["n_tables"] == 2
    assert manifest["n_aliases"] >= 1
    assert manifest["n_xrefs"] >= 1

    eng = HyperRetrievalEngine(
        idx_dir,
        config=EngineConfig(max_hops=2),
        verifier=LexicalHeuristicVerifier(),
    )
    try:
        # 1. Exact code + intra-doc cross-reference multi-hop (ERR-402B -> Nota 14 -> WDTE!)
        res_mh = eng.query(
            "Per l'allarme ERR-402B della scheda A02B-0323-J802#35, "
            "quale registro va azzerato secondo Nota 14?",
            budget_tokens=1024,
        )
        all_txt = "\n".join(ev.text for ev in res_mh.evidence)
        assert "ERR-402B" in all_txt
        assert "WDTE" in all_txt
        assert res_mh.sufficiency.sufficient is True

        # 2. Acronym expansion (asks "WRS", target sentence uses "Water Recycling System"!)
        res_acr = eng.query(
            "Ogni quanti mesi si sostituisce il filtro del WRS?", budget_tokens=1024
        )
        assert "WRS" in res_acr.profile.expanded_aliases
        assert any("6 mesi" in ev.text for ev in res_acr.evidence)

        # 3. Cross-doc multi-hop (Gruppo Alfa -> controllata Solaris Grid Srl -> 420 MW!)
        res_cross = eng.query(
            "Quanti MW di capacita fotovoltaica gestisce la controllata del Gruppo Alfa nel 2024?",
            budget_tokens=1024,
        )
        retrieved_docs = {ev.doc_id for ev in res_cross.evidence}
        assert "annual_alfa" in retrieved_docs
        assert "esg_solaris" in retrieved_docs
        assert any("420 MW" in ev.text for ev in res_cross.evidence)

        # 4. Table scope disambiguation (Statutory vs Consolidated EBITDA 2024)
        res_stat = eng.query(
            "What is the Statutory EBITDA 2024 of Gruppo Alfa?", budget_tokens=1024
        )
        assert res_stat.evidence and "48.2" in res_stat.evidence[0].text

        # 5. Unanswerable code trap (senza_risposta): nonexistent code ERR-999Z -> MUST abstain!
        res_abs = eng.query(
            "Cosa indica il codice allarme ERR-999Z nel manuale del sistema WRS?",
            budget_tokens=1024,
        )
        assert res_abs.sufficiency.abstain is True
        assert any("ERR-999Z" in mc for mc in res_abs.sufficiency.missing_constraints)
    finally:
        eng.close()


def test_eval_golden_v1_metrics_math() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_golden_v1.py"
    spec = importlib.util.spec_from_file_location("eval_golden_v1", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_golden_v1"] = mod
    spec.loader.exec_module(mod)

    questions = [
        {
            "qid": "q1",
            "category": "codice_acronimo",
            "answerable": True,
            "gold": [{"doc_id": "d1", "char_start": 10, "char_end": 50, "page": 0, "hop": 1}],
        },
        {
            "qid": "q2",
            "category": "multihop",
            "requires_cross_doc": True,
            "answerable": True,
            "gold": [
                {"doc_id": "d1", "char_start": 0, "char_end": 40, "page": 0, "hop": 1},
                {"doc_id": "d2", "char_start": 100, "char_end": 160, "page": 2, "hop": 2},
            ],
        },
        {
            "qid": "q3",
            "category": "grafico_figura",
            "answerable": True,
            "gold": [
                {
                    "doc_id": "d3",
                    "char_start": None,
                    "char_end": None,
                    "page": 5,
                    "bbox": [50, 100, 300, 300],
                    "hop": 1,
                }
            ],
        },
        {
            "qid": "q4",
            "category": "senza_risposta",
            "answerable": False,
            "gold": [],
        },
    ]
    preds = {
        "q1": {
            "abstain": False,
            "spans": [
                {
                    "doc_id": "d1",
                    "char_start": 0,
                    "char_end": 80,
                    "page_start": 0,
                    "page_end": 0,
                    "n_tokens": 50,
                }
            ],
        },
        "q2": {
            "abstain": False,
            "spans": [
                {
                    "doc_id": "d1",
                    "char_start": 0,
                    "char_end": 50,
                    "page_start": 0,
                    "page_end": 0,
                    "n_tokens": 40,
                },
                {
                    "doc_id": "d2",
                    "char_start": 90,
                    "char_end": 180,
                    "page_start": 2,
                    "page_end": 2,
                    "n_tokens": 40,
                },
            ],
        },
        "q3": {
            "abstain": False,
            "spans": [
                {
                    "doc_id": "d3",
                    "char_start": -1,
                    "char_end": -1,
                    "page_start": 5,
                    "page_end": 5,
                    "bbox": [60, 110, 290, 290],
                    "n_tokens": 60,
                }
            ],
        },
        "q4": {"abstain": True, "spans": []},
    }
    res = mod.evaluate_predictions(questions, preds, budgets=(2048,))
    b2k = res["by_budget"]["@2048"]
    assert b2k["overall_answerable_recall"] == 100.0
    assert b2k["multihop_all_hops"]["cross_doc"] == 100.0
    assert b2k["visual_recall"]["page_recall"] == 100.0
    assert b2k["visual_recall"]["bbox_recall"] == 100.0
    assert b2k["top1_precision"]["codice_acronimo"] == 100.0
    assert b2k["abstention"]["f1"] == 100.0


def test_code_ranges_periods_and_sufficiency_gate_invariants() -> None:
    from cr.hyper.reranker_verifier import SufficiencyGate, check_facet_grounding
    from cr.hyper.text_clean import (
        extract_acronyms,
        extract_numbered_categories,
        extract_periods,
    )
    from cr.hyper.types import QueryFacet

    # 1. Typographic ranges & slash pairs split cleanly without breaking true part numbers
    q_range = (
        "Compare DMG7000–DMG9000 in DC3–DC5, BF09/BF12, monitor 10M/12M, and A02B-0323-J802#35."
    )
    codes = extract_codes(q_range)
    assert "DMG7000" in codes and "DMG9000" in codes
    assert "BF09" in codes and "BF12" in codes
    assert "A02B-0323-J802#35" in codes
    assert "DMG7000-DMG9000" not in codes
    assert "DC3-DC5" not in codes
    assert "10M/12M" not in codes
    acrs = extract_acronyms(q_range)
    assert "DC3" in acrs and "DC5" in acrs

    # 2. Fiscal periods & numbered categories extracted & grounded cleanly
    assert "1Q26" in extract_periods("What was net profit in 1Q26 vs FY25?")
    assert "FY25" in extract_periods("What was net profit in 1Q26 vs FY25?")
    assert "Category 15" in extract_numbered_categories("Report Scope 3 Category 15 emissions.")
    assert "Scope 3" in extract_numbered_categories("Report Scope 3 Category 15 emissions.")

    # 3. Year inside range (2025-2028) or doc header MUST NOT trigger false abstain
    f_yr_2026 = QueryFacet(kind="year", value="2026", canonical="2026", weight=1.15, required=True)
    assert check_facet_grounding(f_yr_2026, "Strategic plan covers 2025-2028 growth targets.")
    assert check_facet_grounding(f_yr_2026, "Table shows EBITDA.", doc_headers_text="Report 2026")
    assert not check_facet_grounding(
        f_yr_2026, "Annual results for 2023 and 2024.", doc_headers_text="Annual Report 2024"
    )

    # 4. SufficiencyGate catches missing technical IDs, periods & categories cleanly
    gate = SufficiencyGate(strict_code_grounding=True)
    ver = LexicalHeuristicVerifier()
    prof_unans = QueryProfile(
        raw_query="What are CAN1 channel registers and 1Q26 profit?",
        clean_query="What are CAN1 channel registers and 1Q26 profit?",
        acronyms=["CAN1"],
        periods=["1Q26"],
        facets=[
            QueryFacet(kind="acronym", value="CAN1", canonical="can1", weight=1.5, required=True),
            QueryFacet(kind="period", value="1Q26", canonical="1q26", weight=1.7, required=True),
        ],
    )
    v_abs = gate.evaluate(
        prof_unans,
        ["Chapter 18 documents CAN0 channel registers and 4Q25 profit results."],
        top1_prob=0.92,
        verifier=ver,
    )
    assert v_abs.abstain is True
    assert "acronym:CAN1" in v_abs.missing_constraints
    assert "period:1Q26" in v_abs.missing_constraints


def test_cascade_fast_verifier_and_reserved_hop2_slots(tmp_path: Path) -> None:
    # Build a synthetic doc where Hop 1 points to page 3 via explicit cross-reference
    doc_text = (
        "[[page 1]]\n"
        "1. Overview\n"
        "For controller XR-500 overheat threshold see page 3.\n\n"
        "[[page 2]]\n"
        "2. General Notes\n"
        "Controller XR-500 housing dimensions are 120x80 mm with standard DIN mounting.\n\n"
        "[[page 3]]\n"
        "3. Thermal Limits\n"
        "Maximum ambient shutdown limit is 92 degrees Celsius with manual reset.\n"
    )
    idx_dir = tmp_path / "cascade_idx"
    comp = HyperCorpusCompiler(CompilerConfig(use_heron_layout=False, build_colbert=False))
    comp.compile([RawDocInput(doc_id="ctrl", raw_text=doc_text, title="XR-500 Manual")], idx_dir)

    eng = HyperRetrievalEngine(
        idx_dir,
        config=EngineConfig(max_hops=2, enable_on_demand_heron=False),
        verifier=LexicalHeuristicVerifier(),
        fast_verifier=LexicalHeuristicVerifier(),
    )
    try:
        res = eng.query(
            "What is the overheat shutdown limit for controller XR-500?", budget_tokens=1024
        )
        joined = "\n".join(ev.text for ev in res.evidence)
        assert "92 degrees Celsius" in joined
        assert not res.sufficiency.abstain
    finally:
        eng.close()


def test_fast_bm25s_views_and_decision_model_end_to_end(tmp_path: Path) -> None:
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    from cr.hyper.decision_model import (
        CANDIDATE_FEATURE_NAMES,
        QUERY_ABSTENTION_FEATURE_NAMES,
        HyperDecisionModel,
        audit_facets_for_abstention,
        extract_query_abstention_features,
    )
    from cr.hyper.fast_bm25 import FastBM25TableIndex, FastBM25UnitIndex

    doc1 = (
        "[[page 1]]\n"
        "1. Specifica Modulo ZT-880\n"
        "Il modulo ZT-880 supporta tensione nominale 24V DC e corrente massima 12A.\n\n"
        "Consolidated Financial Table (EUR million)\n"
        "| Metric | 2023 | 2024 |\n"
        "| --- | --- | --- |\n"
        "| EBITDA | 50.0 | 64.5 |\n"
    )
    doc2 = (
        "[[page 1]]\n"
        "1. Manuale Pompa KP-210\n"
        "La pompa KP-210 eroga portata nominale 180 litri/min a 4 bar.\n\n"
        "Statutory Financial Table (EUR million)\n"
        "| Metric | 2023 | 2024 |\n"
        "| --- | --- | --- |\n"
        "| EBITDA | 12.0 | 14.2 |\n"
    )

    idx_dir = tmp_path / "fast_cpu_idx"
    comp = HyperCorpusCompiler(CompilerConfig(use_heron_layout=False, build_colbert=False))
    comp.compile(
        [
            RawDocInput(doc_id="doc_zt", raw_text=doc1, title="Spec ZT-880", issuer="Alfa"),
            RawDocInput(doc_id="doc_kp", raw_text=doc2, title="Manual KP-210", issuer="Beta"),
        ],
        idx_dir,
    )

    # Build bm25s views on existing index and verify search + scope/year boost
    bm_meta = comp.build_bm25s_for_existing_index(idx_dir)
    assert bm_meta["bm25s_units"] >= 2
    assert bm_meta["bm25s_tables"] == 2

    bm_u = FastBM25UnitIndex.load(idx_dir / "bm25s_units", mmap=False)
    bm_t = FastBM25TableIndex.load(idx_dir / "bm25s_tables", mmap=False)
    assert bm_u is not None and bm_t is not None
    glob_u, per_u = bm_u.search_global_and_per_doc(
        "modulo ZT-880 corrente massima", per_doc_ids=["doc_zt", "doc_kp"], global_k=5
    )
    assert glob_u and "doc_zt" in per_u
    glob_t, _ = bm_t.search_global_and_per_doc(
        "EBITDA 2024", years=["2024"], scopes=["statutory"], global_k=4
    )
    assert glob_t and glob_t[0]["doc_id"] == "doc_kp"

    # Train tiny synthetic Decision Model & test save/load + fast_cpu_mode query + diagnostics
    rng = np.random.default_rng(7)
    X_syn = rng.normal(0.0, 1.0, size=(60, len(CANDIDATE_FEATURE_NAMES))).astype(np.float32)
    y_syn = (X_syn[:, 0] + X_syn[:, 25] > 0.2).astype(np.int32)
    ranker = HistGradientBoostingClassifier(max_iter=15, max_depth=3, random_state=7).fit(
        X_syn, y_syn
    )
    X_abs = rng.normal(0.0, 1.0, size=(40, len(QUERY_ABSTENTION_FEATURE_NAMES))).astype(np.float32)
    y_abs = (X_abs[:, 0] + X_abs[:, 13] > 0.0).astype(np.int32)
    abs_clf = LogisticRegression(max_iter=200).fit(X_abs, y_abs)

    dm = HyperDecisionModel(
        ranker_clf=ranker,
        abstention_clf=abs_clf,
        hop2_prob_threshold=0.75,
        hop2_margin_threshold=0.15,
    )
    dm_path = tmp_path / "dm.joblib"
    dm.save(dm_path)
    dm_loaded = HyperDecisionModel.load(dm_path)
    assert dm_loaded.hop2_prob_threshold == 0.75

    eng = HyperRetrievalEngine(
        idx_dir,
        config=EngineConfig(fast_cpu_mode=True, enable_on_demand_heron=False),
        verifier=LexicalHeuristicVerifier(),
        decision_model=dm_loaded,
    )
    try:
        assert eng.bm25_units is not None and eng.bm25_tables is not None
        diag: dict = {}
        res = eng.query(
            "Qual e la corrente massima del modulo ZT-880?",
            budget_tokens=1024,
            collect_diagnostics=diag,
        )
        assert res.evidence
        assert any("12A" in ev.text for ev in res.evidence)
        assert "wide_X" in diag and diag["wide_X"].shape[1] == len(CANDIDATE_FEATURE_NAMES)
        cov, n_m, n_h, n_r = audit_facets_for_abstention(
            res.profile, [ev.text for ev in res.evidence]
        )
        assert n_r >= 1 and cov >= 0.5 and n_h == 0
        q_vec = extract_query_abstention_features(
            np.asarray([0.85, 0.3], dtype=np.float32),
            diag["pool_X"][:2],
            constraint_coverage=cov,
            n_missing_total=n_m,
            n_missing_hard=n_h,
            n_req_facets=n_r,
        )
        assert q_vec.shape == (1, len(QUERY_ABSTENTION_FEATURE_NAMES))

        # Unanswerable code MUST still trigger hard abstention even under Decision Model
        res_unans = eng.query("Qual e la corrente massima del modulo ZT-999?", budget_tokens=1024)
        assert res_unans.sufficiency.abstain is True
    finally:
        eng.close()
