"""Unit tests for opt-in CPU/GPU cross-encoder reranker and calibrated S1+S2 fusion."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ar.search.reranker_cpu import (
    RerankerFusionConfig,
    _overlap_aware_order_2k,
    rerank_candidates_fused,
)


class _DummyScorer:
    def __init__(self, scores: list[float]) -> None:
        self._scores = np.asarray(scores, dtype=np.float32)

    def score(self, question: str, passages, *, max_length: int = 320) -> np.ndarray:
        return self._scores[: len(passages)]


def _mock_corpus():
    txt = " ".join([f"word{i}" for i in range(600)])
    offs = []
    pos = 0
    for w in txt.split(" "):
        offs.append((pos, pos + len(w)))
        pos += len(w) + 1
    offs_arr = np.asarray(offs, dtype=np.int64)
    return SimpleNamespace(
        doc_ids=["d0", "d1"],
        testi={"d0": txt, "d1": txt},
        limiti=np.asarray([0, 600, 1200], dtype=np.int64),
        offsets=[offs_arr, offs_arr],
    )


def test_opt_in_passthrough_when_reranker_is_none():
    corpus = _mock_corpus()
    cands = [(0, 10, 110), (1, 610, 710)]
    out = rerank_candidates_fused("q", cands, corpus, None, attach_table_headers=False)
    assert out == cands


def test_overlap_aware_2k_defers_redundant_windows():
    # Two almost identical overlapping spans at [10, 130) and [15, 135) plus distinct span [300, 420)
    wins = [(0, 10, 130), (0, 15, 135), (0, 300, 420)]
    scores = np.asarray([3.0, 2.9, 1.5], dtype=np.float64)
    ordered = _overlap_aware_order_2k(wins, scores, budget_tokens=2048, overlap_defer_frac=0.70, len_penalty=0.0)
    assert ordered[0] == (0, 10, 130)
    # Distinct window MUST be chosen before the >90%-overlapping duplicate!
    assert ordered[1] == (0, 300, 420)
    assert ordered[2] == (0, 15, 135)


def test_s1_s2_fusion_preserves_stage1_when_s2_is_flat_and_promotes_strong_s2_hit():
    corpus = _mock_corpus()
    cands = [(0, 10, 110), (0, 200, 300), (1, 610, 710), (1, 800, 900)]
    # Case 1: S2 gives huge margin to cand[2] -> cand[2] jumps to rank #1 even with s1_weight=0.5
    cfg = RerankerFusionConfig(top_k=4, s1_weight=0.5, overlap_defer_frac=0.70)
    out = rerank_candidates_fused(
        "q", cands, corpus, _DummyScorer([-2.0, -1.5, 6.0, -2.5]), cfg=cfg, attach_table_headers=False
    )
    assert out[0] == (1, 610, 710)

    # Case 2: S2 is nearly tied between cand[0] (rank 0) and cand[3] (rank 3) -> S1 breaks tie cleanly!
    out2 = rerank_candidates_fused(
        "q", cands, corpus, _DummyScorer([1.0, 0.0, 0.0, 1.05]), cfg=cfg, attach_table_headers=False
    )
    assert out2[0] == (0, 10, 110)
