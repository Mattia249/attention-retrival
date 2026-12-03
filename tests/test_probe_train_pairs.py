"""Probe training pairs (scripts/probe_train_pairs.py): windows, overlaps, determinism, rejections.

Pure functions on synthetic pools + one REAL construction over a few small training documents
(BM25 on the subset only, fake or random-weight head, no backbone). Data tests skip when
data is absent. CPU only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location(
    "probe_train_pairs", ROOT / "scripts" / "probe_train_pairs.py"
)
C = importlib.util.module_from_spec(_spec)
sys.modules["probe_train_pairs"] = C
_spec.loader.exec_module(C)

from cr.train import data as D  # noqa: E402
from cr.train import hidden as H  # noqa: E402

HIDDEN = C.HIDDEN_DIR
HAS_DATA = (
    (HIDDEN / "manifest.json").is_file()
    and C.VALID_PATH.is_file()
    and all(s.is_file() for s in C.SOURCES)
)


# ------------------------------------------------------------------------------ pure functions


def _fake_pool(n_doc: int = 40):
    pool = []
    for d in range(n_doc):
        for k in range(5):
            qtype = "puntuale" if (d + k) % 3 else "tabella"
            lang = "it" if (d * 7 + k) % 2 else "en"
            pool.append(
                {
                    "qid": f"q{d}-{k}",
                    "doc_id": f"d{d:03d}",
                    "type": qtype,
                    "lang": lang,
                    "question": f"question {d} {k}",
                }
            )
    return pool


def test_centered_window_edges_and_long_span():
    assert C.centered_window(1000, 500, 504) == (454, 550)  # short span: centered
    a, b = C.centered_window(1000, 400, 700)
    assert b - a == 96 and a <= 550 < b  # 300-token span: window over midpoint
    assert C.centered_window(1000, 0, 3) == (0, 96)  # left edge: clamped inward
    assert C.centered_window(1000, 990, 999) == (904, 1000)  # right edge
    assert C.centered_window(50, 10, 12) == (0, 50)  # doc shorter than 96


def test_sample_one_per_document_quotas_and_order_independent():
    pool = _fake_pool()
    s1, info = C.sample_pairs(pool, 20261127, 30)
    s2, _ = C.sample_pairs(list(reversed(pool)), 20261127, 30)
    assert [r["qid"] for r in s1] == [r["qid"] for r in s2]  # independent of input order
    assert len(s1) == 30 and len({r["doc_id"] for r in s1}) == 30
    assert sum(info["target_quotas"].values()) == 30
    assert sum(info["obtained_by_stratum"].values()) == 30
    s3, _ = C.sample_pairs(pool, 20261128, 30)
    assert [r["qid"] for r in s1] != [r["qid"] for r in s3]  # seed matters
    large, _ = C.sample_pairs(pool, 20261127, 1000)  # more questions than docs: one per doc
    assert len(large) == 40


def test_reject_non_training_documents():
    split = {"t1": "train", "t2": "train", "dev1": "dev", "te1": "test"}
    assert C.verify_train_documents(["t2", "t1"], split, {"t1", "t2"}, set()) == ["t1", "t2"]
    for bad in ("dev1", "te1", "unknown"):
        with pytest.raises(ValueError, match="disallowed documents"):
            C.verify_train_documents(["t1", bad], split, {"t1", "t2", bad}, set())
    with pytest.raises(ValueError):  # train but missing hidden states
        C.verify_train_documents(["t1", "t2"], split, {"t1"}, set())
    roles = {"t1": "principale", "t2": "controllo_facile"}
    with pytest.raises(ValueError, match="controllo_facile"):  # CUAD distractors: never for probes
        C.verify_train_documents(["t1", "t2"], split, {"t1", "t2"}, set(), roles)
    assert C.verify_train_documents(["t1"], split, {"t1", "t2"}, set(), roles) == ["t1"]
    with pytest.raises(ValueError):  # in internal slice
        C.verify_train_documents(["t1", "t2"], split, {"t1", "t2"}, {"t2"})


@pytest.mark.skipif(
    not (ROOT / "data/splits/documents.csv").is_file(), reason="missing documents.csv"
)
def test_reject_real_dev_document():
    split = D.document_splits()
    dev = next(d for d, s in split.items() if s == "dev")
    with pytest.raises(ValueError, match="disallowed documents"):
        C.verify_train_documents([dev], split, {dev}, set())
    slice_docs = C.slice_documents()
    assert slice_docs and not (slice_docs & {d for d, s in split.items() if s == "train"})
    roles = C.document_roles()
    easy = next(d for d, r in roles.items() if r == "controllo_facile")
    with pytest.raises(ValueError, match="controllo_facile"):
        C.verify_train_documents([easy], split, {easy}, set(), roles)


# ------------------------------------------------------------------ real build on a few small docs


@pytest.fixture(scope="module")
def world():
    if not HAS_DATA:
        pytest.skip("training data not available")
    import torch

    raw_manifest = H.read_manifest(HIDDEN)
    manifest = raw_manifest.get("documents") or raw_manifest["documenti"]
    split = D.document_splits()
    all_allowed = [
        d for d in manifest if split.get(d) == "train" and d not in C.slice_documents()
    ]
    small = sorted(
        all_allowed, key=lambda d: (manifest[d].get("n_tokens", manifest[d].get("n_token", 0)), d)
    )[:14]
    ids = sorted(small)
    corpus = C.load_corpus(HIDDEN, ids)
    docs = C.documents_from_corpus(corpus)
    pool, _ = C.read_pool(
        C.SOURCES, C.VALID_PATH, set(ids), lambda d: docs[d].text, lambda d: docs[d].off
    )
    if len({r["doc_id"] for r in pool}) < 3:
        pytest.skip("too few small documents with valid questions")
    selected, _ = C.sample_pairs(pool, C.SEED, 8)
    bm = C.DocumentBM25(corpus)
    idx_map = {d: i for i, d in enumerate(corpus.doc_ids)}

    def bm25_fn(q, doc):
        lang = q.get("lang") or q["lingua"]
        return [(x - doc.base, y - doc.base) for x, y, _ in bm.rank(q["question"], lang, idx_map[q["doc_id"]])]

    # random-weight head (no checkpoint) + random query: exercises the full peak pipeline on CPU
    from cr.indexer.head import IndexerHead

    torch.manual_seed(0)
    head = C.CPUHead.__new__(C.CPUHead)
    head.head = IndexerHead().eval()
    head.hidden_dir = HIDDEN
    hq = torch.randn(24, 1024).to(torch.bfloat16)

    def head_fn(q, doc):
        return [(x, y) for x, y, _ in head.peaks(doc, hq, 3, 400)]

    return {
        "ids": ids,
        "corpus": corpus,
        "docs": docs,
        "selected": selected,
        "bm25_fn": bm25_fn,
        "head_fn": head_fn,
    }


def _build(w, seed=C.SEED):
    return C.build_rows(
        w["selected"], w["docs"], w["ids"], seed, bm25_fn=w["bm25_fn"], head_fn=w["head_fn"]
    )


def test_96_token_windows_and_no_gold_overlap(world):
    rows, st = _build(world)
    corpus = world["corpus"]
    assert len(rows) == len(world["selected"]) >= 3
    seen_kinds = set()
    for r in rows:
        doc = world["docs"][r["doc_id"]]
        cs, ce = r["gold_span"]
        i, j = D.span_to_tokens(doc.off, cs, ce)
        pos = r["positive"]
        assert pos["doc"] == r["doc_id"] and pos["b"] - pos["a"] == 96
        center = (pos["a"] + pos["b"]) / 2 - doc.base
        assert abs(center - (i + j) / 2) <= 1 or pos["a"] == doc.base or pos["b"] == doc.base + doc.n
        for name in C.NEGATIVES:
            w = r[name]
            if w is None:
                continue
            seen_kinds.add(name)
            d2 = world["docs"][w["doc"]]
            assert w["b"] - w["a"] == min(96, d2.n), (name, w)
            la, lb = w["a"] - d2.base, w["b"] - d2.base
            assert 0 <= la < lb <= d2.n
            assert (w["c0"], w["c1"]) == (int(d2.off[la, 0]), int(d2.off[lb - 1, 1]))  # consistent coords
            if w["doc"] == r["doc_id"]:
                assert not (la < j and i < lb), f"{name} overlaps gold"
            else:
                assert name == "neg_altro_doc"
        assert r["neg_altro_doc"] is None or r["neg_altro_doc"]["doc"] != r["doc_id"]
        assert 0.0 <= r["lexical_overlap"] <= 1.0
    assert {"neg_bm25", "neg_head", "neg_casuale", "neg_altro_doc"} <= seen_kinds
    assert set(st["nulls"]) == set(C.NEGATIVES)
    del corpus


def test_at_most_one_question_per_document_and_train_only(world):
    rows, _ = _build(world)
    docs = [r["doc_id"] for r in rows]
    assert len(docs) == len(set(docs))
    split = D.document_splits()
    assert all(split[d] == "train" for d in docs)
    assert all(r["type"] in ("puntuale", "tabella") for r in rows)


def test_determinism_same_seed_same_sha256(world):
    b1 = C.serialize(_build(world)[0])
    b2 = C.serialize(_build(world)[0])
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
    b3 = C.serialize(_build(world, seed=C.SEED + 1)[0])  # different seed: random windows change
    assert b1 != b3


def test_without_head_neg_head_is_null_and_counted(world):
    rows, st = C.build_rows(
        world["selected"], world["docs"], world["ids"], C.SEED, bm25_fn=world["bm25_fn"], head_fn=None
    )
    assert all(r["neg_head"] is None for r in rows)
    assert st["nulls"]["neg_head"] == len(rows)


# ------------------------------------------------------------------ frozen file (when present)


def test_frozen_file_matches_meta():
    if not C.OUTPUT_PATH.is_file():
        pytest.skip("coppie.jsonl not yet frozen")
    meta = json.loads(C.OUTPUT_PATH.with_name("coppie.meta.json").read_text("utf-8"))
    assert C.sha256_file(C.OUTPUT_PATH) == meta["sha256_coppie_jsonl"]
    rows = [json.loads(x) for x in C.OUTPUT_PATH.read_text("utf-8").splitlines()]
    assert len(rows) == meta.get("n_rows", meta.get("n_righe"))
    assert len({r["doc_id"] for r in rows}) == len(rows)
    train = {d for d, s in D.document_splits().items() if s == "train"}
    slice_docs = C.slice_documents()
    raw_bounds = meta.get("bounds") if "bounds" in meta else meta["limiti"]
    bounds = dict(zip(meta["doc_ids"], raw_bounds[:-1], strict=True))
    for r in rows:
        assert r["doc_id"] in train and r["doc_id"] not in slice_docs
        qtype = r.get("type") or r["tipo"]
        lang = r.get("lang") or r["lingua"]
        assert qtype in ("puntuale", "tabella") and lang in ("it", "en")
        off = H.read_offsets(HIDDEN, r["doc_id"])
        i, j = D.span_to_tokens(off, *(r.get("gold_span") or r["span_oro"]))
        for name in ("positive", *C.NEGATIVES):
            if name == "positive":
                w = r.get("positive") or r["positivo"]
            else:
                w = r[name]
            if w is None:
                assert name != "positive"
                continue
            assert w["b"] - w["a"] == 96
            la, lb = w["a"] - bounds[w["doc"]], w["b"] - bounds[w["doc"]]
            off_w = off if w["doc"] == r["doc_id"] else H.read_offsets(HIDDEN, w["doc"])
            assert (w["c0"], w["c1"]) == (int(off_w[la, 0]), int(off_w[lb - 1, 1]))
            if name != "positive" and w["doc"] == r["doc_id"]:
                assert not (la < j and i < lb)
        ov = r.get("lexical_overlap", r.get("sovrapposizione_lessicale"))
        assert np.isfinite(ov)
