"""Tests for the GPU job queue and fixtures (no GPU and no network).

Scope: queue jobs must be defined, the memory gate must be realistic, and CPU-side
pieces (fixtures, MaxSim, counts) must stay accurate when running
``python scripts/run_queue.py`` in the free GPU window.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "bench"))

from throughput_encode import estimate_gib  # noqa: E402

import check_embeddings  # noqa: E402
import prepare_queue  # noqa: E402
import run_queue  # noqa: E402

EXTRACTED = ROOT / "data" / "extracted"
with_corpus = pytest.mark.skipif(not EXTRACTED.is_dir(), reason="corpus not extracted")


def test_queue_has_all_documented_jobs():
    defs = run_queue.jobs("")
    assert set(defs) == {
        "throughput",
        "kernels",
        "embeddings",
        "norms",
        "vision",
        "bm25",
    }
    for name, d in defs.items():
        assert d["cmd"][0] == sys.executable, name
        assert Path(d["cmd"][1]).is_file(), f"{name}: missing script {d['cmd'][1]}"
        assert d["closes"], name
        assert d["gpu"] >= 0.0, name


def test_throughput_and_embeddings_resolve_to_repo_scripts():
    """All jobs point to scripts that actually exist in the repository."""
    for d in run_queue.jobs("").values():
        assert "bench" in d["cmd"][1] or "scripts" in d["cmd"][1], d["cmd"]


def test_memory_estimate_eager_explodes_sdpa_is_linear():
    """V5: eager is quadratic; sdpa (without enable_gqa) is linear but 262K exceeds 24 GiB."""
    eager = estimate_gib(262144, 16, 1024, 8, 256, "eager")
    assert eager > 500, eager
    # sdpa: empirical coefficient, probe 2026-11-23 (L=16: 8K 2.0 / 32K 4.7 / 128K 15.6 GiB)
    assert estimate_gib(8192, 16, 1024, 8, 256, "sdpa") == pytest.approx(2.0, abs=0.3)
    assert estimate_gib(131072, 16, 1024, 8, 256, "sdpa") == pytest.approx(15.6, abs=1.0)
    s128, s262 = (estimate_gib(n, 16, 1024, 8, 256, "sdpa") for n in (131072, 262144))
    assert s128 < 24 < s262
    assert estimate_gib(8192, 8, 1024, 8, 256, "sdpa") < estimate_gib(262144, 16, 1024, 8, 256, "sdpa")


def test_maxsim_is_higher_for_identical_text():
    q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    same = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    far = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert check_embeddings._maxsim(q, same) == pytest.approx(2.0)
    assert check_embeddings._maxsim(q, far) == pytest.approx(0.0)
    assert check_embeddings._maxsim(q, same) > check_embeddings._maxsim(q, far)


def test_checks_report_markers_are_unique():
    assert set(check_embeddings.MARKERS) == {"V10", "V11", "V12"}
    assert len(set(check_embeddings.MARKERS.values())) == 3


@with_corpus
def test_fixtures_build_from_corpus(tmp_path):
    """``prepare_queue`` must produce 100 chunks, one ~6K-token doc, and known queries."""
    from unittest import mock

    import cr

    cfg = cr.config.load(ROOT / "configs", verbose=False)
    with mock.patch.object(prepare_queue, "FIXTURES", tmp_path):
        counts = prepare_queue.build_fixtures(EXTRACTED, cfg.backbone.model)
    assert counts["chunk100"] == 100
    assert 4000 <= counts["doc6k_tokens"] <= 9000, counts
    assert counts["queries"] >= 5
    for name in ("chunk100.jsonl", "doc6k.json", "query.jsonl"):
        assert (tmp_path / name).is_file(), name
    doc6k = json.loads((tmp_path / "doc6k.json").read_text("utf-8"))
    blocks = doc6k["blocks"]
    assert blocks[0]["token_start"] == 0
    assert blocks[-1]["token_end"] <= doc6k["tokens"] * 1.3
    for a, b in zip(blocks, blocks[1:], strict=False):
        assert a["token_end"] == b["token_start"], "token spans are contiguous"


@with_corpus
def test_extract_blocks_reads_parquet_blocks():
    blocks = prepare_queue.extract_blocks(EXTRACTED)
    assert blocks
    for b in blocks[:10]:
        assert len(b["text"]) >= prepare_queue.MIN_BLOCK_LEN
        assert b["doc_id"] and isinstance(b["page"], int)


def test_read_licenses_does_not_crash_without_record(tmp_path):
    """Without a prepare_queue record, reading licenses returns an empty dict."""
    from unittest import mock

    with mock.patch.object(check_embeddings, "ROOT", tmp_path):
        assert check_embeddings.read_licenses() == {}
