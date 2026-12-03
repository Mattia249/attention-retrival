"""Tests for shared types in ``cr/types.py`` (docs/01 §Shared Types).

The properties verified here hold project-wide: half-open intervals,
global token intervals, and character-based evaluation sets.
"""

from __future__ import annotations

import dataclasses

import pytest

from cr.types import (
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


def test_block_is_frozen():
    b = make_block()
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.page = 3


def test_block_rejects_inverted_span():
    with pytest.raises(ValueError, match="inverted character span"):
        make_block(char_start=100, char_end=99)


def test_block_rejects_degenerate_bbox():
    with pytest.raises(ValueError, match="degenerate bbox"):
        make_block(bbox=(500.0, 10.0, 10.0, 10.0))


def test_token_start_is_optional_until_tokenization():
    assert make_block().token_start == -1
    assert make_block(token_start=10, token_end=20).token_end == 20


def test_window_uses_half_open_intervals():
    w = Window(doc_id="d", token_start=100, token_end=196, score=1.5, source="stage1")
    assert w.n_tokens == 96, "96-token window: [start, end) (docs/05 §1)"
    empty = Window(doc_id="d", token_start=100, token_end=100, score=0.0, source="bm25")
    assert empty.n_tokens == 0
    with pytest.raises(ValueError, match="inverted token interval"):
        Window(doc_id="d", token_start=10, token_end=9, score=0.0, source="fused")


def test_window_allows_expected_sources():
    for source in ("stage1", "bm25", "fused", "stage15", "stage2"):
        w = Window(doc_id="d", token_start=0, token_end=1, score=0.0, source=source)
        assert w.source == source


def test_result_carries_pages_and_bboxes():
    r = Result(
        doc_id="d",
        token_start=0,
        token_end=10,
        char_start=0,
        char_end=60,
        pages=(41, 42),
        bboxes=((0.0, 0.0, 1.0, 1.0),),
        text="sample text",
        score=0.9,
        rank=0,
    )
    assert r.pages == (41, 42)
    assert len(r.bboxes) == 1


def test_gold_span_for_figures_may_omit_char_offsets():
    """docs/02: for figures, page and bbox matter; character offsets may be absent."""
    g = GoldSpan(doc_id="d", page=3, bbox=(0.0, 0.0, 100.0, 40.0), hop=1)
    assert g.char_start is None and g.char_end is None


def test_multihop_gold_spans_preserve_hop_order():
    q = EvalQuestion(
        qid="mh-0001",
        type="multihop",
        question="Which threshold applies to international travel?",
        gold=(
            GoldSpan(doc_id="a", char_start=0, char_end=10, page=1, hop=1),
            GoldSpan(doc_id="b", char_start=5, char_end=40, page=2, hop=2),
        ),
        split="test",
    )
    assert [g.hop for g in q.gold] == [1, 2]
    assert q.split == "test"


def test_query_encoding_declares_question_vectors():
    """n_question_tokens separates question and span across hops (M6-S16-T2)."""
    fields = {f.name for f in dataclasses.fields(QueryEncoding)}
    assert fields == {"q", "w", "n_question_tokens"}
    assert not QueryEncoding.__dataclass_params__.frozen, "tensors are built in multiple steps"


def test_doc_meta_and_tombstone():
    d = DocMeta(
        doc_id="a3f9c2e1b4d5e6f7",
        path="/x/y.pdf",
        title="Rejections",
        lang="it",
        n_pages=12,
        token_start=0,
        token_end=1000,
        shard=0,
        split="test",
        ingested_at="2026-12-02T00:00:00Z",
    )
    assert d.deleted is False, "logical deletion: append-only (open decision M0-S3-T6)"


def test_bootstrap_result_exposes_width():
    res = BootstrapResult(mean=0.02, lo=-0.01, hi=0.05)
    assert res.width == pytest.approx(0.06)


def test_no_block_constant():
    assert NO_BLOCK == 0xFFFFFFFF, "docs/02 §token_block.bin"
