"""Test dei tipi condivisi di ``ar/types.py`` (docs/01 §Tipi condivisi).

Le proprieta` verificate qui sono quelle che valgono per tutto il progetto:
intervalli semiaperti, intervalli di token globali, set di valutazione in caratteri.
"""

from __future__ import annotations

import dataclasses

import pytest

from ar.types import (
    NO_BLOCK,
    Block,
    BootstrapResult,
    DocMeta,
    EvalQuestion,
    GoldSpan,
    QueryEncoding,
    Result,
    Window,
)


def make_block(**over):
    base = dict(
        block_id=7,
        doc_id="a3f9c2e1b4d5e6f7",
        page=41,
        bbox=(72.0, 410.5, 523.0, 462.0),
        type="text",
        char_start=18234,
        char_end=18391,
    )
    base.update(over)
    return Block(**base)


def test_block_e_congelato():
    b = make_block()
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.page = 3


def test_block_rifiuta_span_inverso():
    with pytest.raises(ValueError, match="span di caratteri inverso"):
        make_block(char_start=100, char_end=99)


def test_block_rifiuta_bbox_degenere():
    with pytest.raises(ValueError, match="bbox degenere"):
        make_block(bbox=(500.0, 10.0, 10.0, 10.0))


def test_token_start_non_obbligatorio_perche_arriva_dopo_la_tokenizzazione():
    assert make_block().token_start == -1
    assert make_block(token_start=10, token_end=20).token_end == 20


def test_window_usa_intervalli_semaperti():
    w = Window(doc_id="d", token_start=100, token_end=196, score=1.5, source="stage1")
    assert w.n_tokens == 96, "finestra di 96 token: [start, end) (docs/05 §1)"
    vuota = Window(doc_id="d", token_start=100, token_end=100, score=0.0, source="bm25")
    assert vuota.n_tokens == 0
    with pytest.raises(ValueError, match="intervallo di token inverso"):
        Window(doc_id="d", token_start=10, token_end=9, score=0.0, source="fused")


def test_window_ammette_le_sorgenti_previste():
    for source in ("stage1", "bm25", "fused", "stage15", "stage2"):
        w = Window(doc_id="d", token_start=0, token_end=1, score=0.0, source=source)
        assert w.source == source


def test_result_trasporta_pagina_e_bbox():
    r = Result(
        doc_id="d",
        token_start=0,
        token_end=10,
        char_start=0,
        char_end=60,
        pages=(41, 42),
        bboxes=((0.0, 0.0, 1.0, 1.0),),
        text="testo",
        score=0.9,
        rank=0,
    )
    assert r.pages == (41, 42)
    assert len(r.bboxes) == 1


def test_gold_span_per_le_figure_puo_essere_senza_caratteri():
    """docs/02: per le figure contano pagina e bbox, i caratteri possono mancare."""
    g = GoldSpan(doc_id="d", page=3, bbox=(0.0, 0.0, 100.0, 40.0), hop=1)
    assert g.char_start is None and g.char_end is None


def test_gold_span_del_multi_hop_ordina_gli_hop():
    q = EvalQuestion(
        qid="mh-0001",
        type="multihop",
        question="Quale soglia si applica alle trasferte all'estero?",
        gold=(
            GoldSpan(doc_id="a", char_start=0, char_end=10, page=1, hop=1),
            GoldSpan(doc_id="b", char_start=5, char_end=40, page=2, hop=2),
        ),
        split="test",
    )
    assert [g.hop for g in q.gold] == [1, 2]
    assert q.split == "test"


def test_query_encoding_dichiara_i_vettori_della_domanda():
    """n_question_tokens separa domanda e span negli hop (M6-S16-T2)."""
    fields = {f.name for f in dataclasses.fields(QueryEncoding)}
    assert fields == {"q", "w", "n_question_tokens"}
    assert not QueryEncoding.__dataclass_params__.frozen, "i tensor si costruiscono a piu passi"


def test_doc_meta_e_tombstone():
    d = DocMeta(
        doc_id="a3f9c2e1b4d5e6f7",
        path="/x/y.pdf",
        title="Respingimenti",
        lang="it",
        n_pages=12,
        token_start=0,
        token_end=1000,
        shard=0,
        split="test",
        ingested_at="2026-12-02T00:00:00Z",
    )
    assert d.deleted is False, "cancellazione logica: solo aggiunte (decisione aperta M0-S3-T6)"


def test_bootstrap_result_espone_l_intervallo():
    res = BootstrapResult(mean=0.02, lo=-0.01, hi=0.05)
    assert res.width == pytest.approx(0.06)


def test_costante_nessun_blocco():
    assert NO_BLOCK == 0xFFFFFFFF, "docs/02 §token_block.bin"
