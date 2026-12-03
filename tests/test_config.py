"""Configuration tests (M0-S1-T1).

Expected values are copied from ``docs/05-reference-numbers.md`` §1 and §4:
this test acts as a guard flagging when a default in ``configs/`` diverges from
the plan. If the plan changes, update docs/05 first and then this test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import cr

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
AREAS = ("backbone", "indexer", "index", "search", "train", "eval")


@pytest.fixture(scope="module")
def cfg() -> cr.config.ResolvedConfig:
    return cr.config.load(CONFIG_DIR, verbose=False)


def test_load_prints_resolved_config(capsys):
    """Acceptance for M0-S1-T1: ``python -c "import cr; cr.config.load('configs')"``."""
    out = cr.config.load(CONFIG_DIR)
    printed = capsys.readouterr().out
    assert isinstance(out, cr.config.ResolvedConfig)
    assert "backbone" in printed and "indexer" in printed
    assert "Qwen/Qwen3.5-0.8B" in printed


def test_all_areas_present(cfg):
    for area in AREAS:
        assert getattr(cfg, area) is not None
    assert cfg.source_dir == str(CONFIG_DIR)


# --- docs/05-reference-numbers.md §1 ----------------------------------------------


def test_default_backbone(cfg):
    b = cfg.backbone
    assert b.model == "Qwen/Qwen3.5-0.8B"
    assert b.layer == 12, "default L"
    assert b.max_tokens_per_pass == 262144
    assert b.dtype == "bfloat16"
    assert b.attn_impl == "flash_attention_2"


def test_default_indexer(cfg):
    ix = cfg.indexer
    assert (ix.query_heads, ix.dim) == (16, 128), "H_I and d_I"
    assert ix.key_norm == "rmsnorm"
    assert ix.activation == "relu"
    assert ix.key_mlp is False
    assert ix.position == "nope"


def test_default_index(cfg):
    idx = cfg.index
    assert idx.quant == "int8_per_channel"
    assert set(idx.exclude) == {"bos", "template", "page_marker", "empty_line"}
    assert idx.max_tokens_per_shard == 2**26, "docs/02: max 2^26 tokens per shard"
    assert set(idx.hidden_layers) == {8, 12, 16}


def test_default_search(cfg):
    s = cfg.search
    assert s.query.template == "Query: {q}", "tight prefix in multi-hop"
    assert s.query.max_vectors == 64
    assert (s.stage1.smoothing_width, s.stage1.n_windows, s.stage1.window_tokens) == (15, 128, 96)
    assert s.fusion.rrf_k == 60 and s.fusion.cap == 128
    assert s.stage15.enabled is False and s.stage15.n_out == 48
    assert s.stage2.mask == "causal" and s.stage2.icr is True
    assert s.stage2.null_query == "N/A"
    assert s.stage2.order == "best_near_question"
    assert (s.multihop.max_hops, s.multihop.beam, s.multihop.new_vectors_per_chain) == (3, 2, 32)
    assert s.multihop.stage2_cap == 128


def test_default_teacher_and_train(cfg):
    t = cfg.train.teacher
    assert t.topk == 512, "512 scores + residual mass"
    assert t.length_mix == {"short": 0.60, "medium": 0.25, "long": 0.15}, "length mix"
    assert t.length_tokens == {"short": 8192, "medium": 32768, "long": 131072}
    assert t.calibrated_mass_min == pytest.approx(0.2)
    assert cfg.train.loss == "infonce_kl"


def test_default_eval(cfg):
    ev = cfg.eval
    assert tuple(ev.budgets_tokens) == (1024, 2048, 4096), "docs/05 §7"
    assert ev.multihop_budget == 4096
    assert ev.coverage_min == 0.5, "each hop covered at least 50%"
    assert (ev.bootstrap.n, ev.bootstrap.seed) == (10_000, 0)
    assert ev.bootstrap.margin_points == pytest.approx(3.0), "provisional margin +-3 points"
    assert (ev.latency.n_queries, ev.latency.warmup) == (200, 20), "docs/04 §Latency"
    assert ev.baselines.chunk_tokens == 512
    assert ev.baselines.chunk_overlap == 64
    assert ev.baselines.reranker_top == 50
    assert ev.baselines.late_chunking_context == 8192, "jina-embeddings-v3 context"
    assert tuple(ev.corpora.nested_sizes) == (1_000_000, 10_000_000, 50_000_000), "nested corpora"


def test_full_attention_layers_aligned_with_plan(cfg):
    """The plan specifies 4, 8, 12, 16, 20, 24 (1-based; V2 closes verification)."""
    assert tuple(lay + 1 for lay in cfg.backbone.full_attention_layers) == (4, 8, 12, 16, 20, 24)
    under_l = "three full-attention layers below L=12"
    assert cfg.full_attention_layers_upto_L == (3, 7, 11), under_l


# --- validation rules --------------------------------------------------------------


def test_unknown_key_is_an_error(tmp_path):
    src = CONFIG_DIR
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text((src / f"{name}.yaml").read_text("utf-8"), "utf-8")
    p = tmp_path / "indexer.yaml"
    p.write_text(p.read_text("utf-8") + "\nforgotten_dim: 99\n", encoding="utf-8")
    with pytest.raises(cr.config.ConfigError, match="unknown keys"):
        cr.config.load(tmp_path, verbose=False)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(cr.config.ConfigError, match="missing config file"):
        cr.config.load(tmp_path, verbose=False)


def test_out_of_domain_value_is_an_error(tmp_path):
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text(
            (CONFIG_DIR / f"{name}.yaml").read_text("utf-8"), encoding="utf-8"
        )
    p = tmp_path / "backbone.yaml"
    p.write_text(p.read_text("utf-8").replace("layer: 12", "layer: 10"), encoding="utf-8")
    with pytest.raises(cr.config.ConfigError, match="backbone.layer"):
        cr.config.load(tmp_path, verbose=False)


def test_stage_15_requires_1000_windows(tmp_path):
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text(
            (CONFIG_DIR / f"{name}.yaml").read_text("utf-8"), encoding="utf-8"
        )
    p = tmp_path / "search.yaml"
    p.write_text(p.read_text("utf-8").replace("enabled: false", "enabled: true"), encoding="utf-8")
    with pytest.raises(cr.config.ConfigError, match="n_windows >= 1000"):
        cr.config.load(tmp_path, verbose=False)


def test_dump_writes_resolved_config(cfg, tmp_path):
    out = cfg.dump(tmp_path / "runs" / "test" / "config.yaml")
    assert out.is_file()
    text = out.read_text("utf-8")
    assert "int8_per_channel" in text
    assert "best_near_question" in text
