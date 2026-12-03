"""BM25 difficulty: windows, ranks, labels, intervals (synthetic corpus, offline)."""

from __future__ import annotations

import numpy as np
import pytest

from cr.eval import difficulty as d

SENTENCES_A = "The board approves the consolidated financial statements and the management report. " * 12
GOLD = "The comet Zorgonia completes an elliptical orbit around the star Tarvos every seven years. "
SENTENCES_B = "The company distributes dividends to shareholders according to the current bylaws. " * 12
TEXT_1 = SENTENCES_A + GOLD + SENTENCES_B
TEXT_2 = (
    "[[page 1]]\n" + "Investments in renewable energy grow every quarter. " * 30
)


def _question(text: str, sentence: str, **extra) -> dict:
    a = text.index(sentence)
    return {
        "qid": "q1",
        "doc_id": "d1",
        "type": "pointwise",
        "language": "en",
        "question": "Every how many years does the comet Zorgonia orbit around Tarvos?",
        "answer_char_spans": [[a, a + len(sentence)]],
        "header_text": None,
        **extra,
    }


@pytest.fixture(scope="module")
def index():
    size = 300
    by_doc = {
        "d1": (TEXT_1, d.text_windows(TEXT_1, size)),
        "d2": (TEXT_2, d.text_windows(TEXT_2, size)),
    }
    return by_doc, d.WindowIndex.build(by_doc, "en")


def test_contiguous_windows_without_broken_words():
    text = "alpha beta gamma delta epsilon " * 20
    w = d.text_windows(text, 50)
    assert w[0][0] == 0 and w[-1][1] == len(text)
    assert all(w[i][1] == w[i + 1][0] for i in range(len(w) - 1))
    # split falls on whitespace (or end of text): no broken words
    assert all(text[b - 1].isspace() or b == len(text) or text[b].isspace() for _, b in w)
    assert d.text_windows("", 10) == []
    with pytest.raises(ValueError):
        d.text_windows("x", 0)


def test_chars_from_tokens_uses_repo_convention():
    from cr.data.synth import CHARS_PER_TOKEN

    assert d.chars_from_tokens(512) == int(512 * CHARS_PER_TOKEN)


def test_page_markers_zeroed_with_preserved_offsets():
    out = d.indexable_text(TEXT_2)
    assert len(out) == len(TEXT_2) and "page" not in out
    assert out[11:] == TEXT_2[11:]


def test_gold_windows_and_straddling_spans():
    w = [(0, 10), (10, 20), (20, 30)]
    assert d.gold_windows(w, [[3, 5]]) == [0]
    assert d.gold_windows(w, [[8, 12]]) == [0, 1]  # straddling: both
    assert d.gold_windows(w, [[10, 20]]) == [1]  # half-open
    assert d.gold_windows(w, [[2, 4], [25, 28]]) == [0, 2]


def test_data_spans_strips_header():
    text = "Total (m3) " + "x" * 200 + " 4,512 consumption"
    spans = [[0, 10], [211, 216]]
    assert d.data_spans(text, spans, "Total (m3)") == [[211, 216]]
    assert d.data_spans(text, spans, None) == spans
    assert d.data_spans(text, [[0, 10]], "Total (m3)") == [[0, 10]]  # single span: kept


def test_pessimistic_rank_on_ties():
    p = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert d.rank_position(p, 2) == 4  # all zero: not "first"
    p = np.array([3.0, 1.0, 2.0, 1.0], dtype=np.float32)
    assert d.rank_position(p, 0) == 1
    assert d.rank_position(p, 2) == 2
    assert d.rank_position(p, 1) == 4  # tie with window 3
    assert d.rank_position(p, 1, np.array([1, 2])) == 2  # within subset
    assert d.best_gold(p, [1, 2]) == 2
    assert d.best_gold(p, []) == 5  # no gold window: beyond the last


def test_difficulty_labels_at_thresholds():
    assert [d.difficulty_label(r) for r in (1, 5, 6, 50, 51)] == [
        "easy",
        "easy",
        "medium",
        "medium",
        "hard",
    ]


def test_overlap_and_buckets():
    assert d.overlap(["a", "b", "a", "c"], ["a", "c", "z"]) == pytest.approx(2 / 3)
    assert d.overlap([], ["a"]) is None
    assert d.overlap_bucket(0.9).startswith(">=0.8")
    assert d.overlap_bucket(0.3) == "<0.5"
    assert d.overlap_bucket(None) == "n/a"


def test_wilson_and_cluster_bootstrap():
    lo, hi = d.wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60
    assert d.wilson(0, 10)[0] == 0.0 and d.wilson(10, 10)[1] == 1.0
    assert np.isnan(d.wilson(0, 0)[0])
    lo, hi = d.cluster_bootstrap([1, 1, 0, 0, 1, 0], ["a", "a", "b", "b", "c", "c"], n=500)
    assert 0 <= lo <= 0.5 <= hi <= 1
    # all equal: degenerate interval
    assert d.cluster_bootstrap([1.0] * 4, ["a", "a", "b", "b"], n=50) == (1.0, 1.0)


def test_matched_question_ranks_first(index):
    by_doc, ind = index
    text = by_doc["d1"][0]
    q = _question(text, GOLD.strip())
    doc_range = ind.doc_windows("d1")
    r = d.eval_question(q, text, ind, doc_range)
    assert r["rank_corpus"] == 1 and r["rank_doc"] == 1
    assert r["difficulty"] == "easy"
    assert r["n_gold_windows"] >= 1
    assert r["gold_score"] == r["max_score"] > 0
    assert 0.5 < r["window_overlap"] <= 1.0


def test_question_with_mismatched_gold_is_harder(index):
    by_doc, ind = index
    text = by_doc["d1"][0]
    # gold span in a text block unrelated to the question
    q = _question(text, GOLD.strip())
    q["answer_char_spans"] = [[len(text) - 70, len(text)]]  # at the end of the document
    r = d.eval_question(q, text, ind, ind.doc_windows("d1"))
    assert r["rank_corpus"] > 1
    assert r["rank_doc"] <= r["rank_corpus"]
    assert r["difficulty"] in ("medium", "hard")


def test_question_with_no_shared_terms_ranks_last(index):
    by_doc, ind = index
    text = by_doc["d1"][0]
    q = _question(text, GOLD.strip(), question="Xyzzy qwerty plugh?")
    r = d.eval_question(q, text, ind, ind.doc_windows("d1"))
    assert r["rank_corpus"] == len(ind)  # all zero: pessimistic rank
    assert r["difficulty"] == d.difficulty_label(len(ind))


def test_summarize_on_synthetic_rows():
    rows = []
    for i in range(20):
        rank = 1 if i < 12 else (30 if i < 17 else 400)
        rows.append(
            {
                "doc_id": f"d{i % 4}",
                "type": "pointwise" if i % 2 else "table",
                "language": "en",
                "rank_corpus": rank,
                "rank_doc": max(1, rank // 2),
                "rank_corpus_data": rank,
                "difficulty": d.difficulty_label(rank),
                "window_overlap": 0.9 if i < 12 else 0.4,
                "answer_overlap": 0.7 if i < 12 else 0.1,
                "trivial_copy": i < 12,
                "answer_copy": i < 12,
            }
        )
    s = d.summarize(rows)
    t = s["total"]
    assert t["n"] == 20
    assert t["recall_corpus"]["@1"]["value"] == pytest.approx(0.6)
    assert t["recall_corpus"]["@100"]["value"] == pytest.approx(0.85)
    assert t["recall_doc"]["@5"]["value"] == pytest.approx(0.6)
    assert t["difficulty"] == {"easy": 12, "medium": 5, "hard": 3}
    assert set(s["by_type"]) == {"pointwise", "table"}
    assert s["by_type"]["pointwise"]["n"] + s["by_type"]["table"]["n"] == 20
    assert s["trivial_copy"]["n"] == 12
    assert s["trivial_copy"]["labels"]["easy"] == 12
    assert s["trivial_copy"]["recall_corpus"]["@1"] == pytest.approx(1.0)
    assert s["trivial_copy"]["recall_corpus_rest"]["@1"] == pytest.approx(0.0)
    lo, hi = t["recall_corpus"]["@1"]["wilson95"]
    assert lo < 0.6 < hi
