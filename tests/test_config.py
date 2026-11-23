"""Test della configurazione (M0-S1-T1).

I valori attesi sono copiati da ``docs/05-numeri-di-riferimento.md`` §1 e §4:
questo test e` il guardiano che segnala quando un default in ``configs/`` diverge
dal piano. Se il piano cambia, si aggiorna docs/05 e poi questo test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ar

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
AREAS = ("backbone", "indexer", "index", "search", "train", "eval")


@pytest.fixture(scope="module")
def cfg() -> ar.config.ResolvedConfig:
    return ar.config.load(CONFIG_DIR, verbose=False)


def test_load_stampa_la_config_risolta(capsys):
    """Accettazione di M0-S1-T1: ``python -c "import ar; ar.config.load('configs')"``."""
    out = ar.config.load(CONFIG_DIR)
    printed = capsys.readouterr().out
    assert isinstance(out, ar.config.ResolvedConfig)
    assert "backbone" in printed and "indexer" in printed
    assert "Qwen/Qwen3.5-0.8B" in printed


def test_tutte_le_aree_presenti(cfg):
    for area in AREAS:
        assert getattr(cfg, area) is not None
    assert cfg.source_dir == str(CONFIG_DIR)


# --- docs/05-numeri-di-riferimento.md §1 -----------------------------------------


def test_default_backbone(cfg):
    b = cfg.backbone
    assert b.model == "Qwen/Qwen3.5-0.8B"
    assert b.layer == 12, "L di default"
    assert b.max_tokens_per_pass == 262144
    assert b.dtype == "bfloat16"
    assert b.attn_impl == "flash_attention_2"


def test_default_indexer(cfg):
    ix = cfg.indexer
    assert (ix.query_heads, ix.dim) == (16, 128), "H_I e d_I"
    assert ix.key_norm == "rmsnorm"
    assert ix.activation == "relu"
    assert ix.key_mlp is False
    assert ix.position == "nope"


def test_default_index(cfg):
    idx = cfg.index
    assert idx.quant == "int8_per_channel"
    assert set(idx.exclude) == {"bos", "template", "page_marker", "empty_line"}
    assert idx.max_tokens_per_shard == 2**26, "docs/02: massimo 2^26 token per shard"
    assert set(idx.hidden_layers) == {8, 12, 16}


def test_default_search(cfg):
    s = cfg.search
    assert s.query.template == "Query: {q}", "prefisso stretto nel multi-hop"
    assert s.query.max_vectors == 64
    assert (s.stage1.smoothing_width, s.stage1.n_windows, s.stage1.window_tokens) == (15, 128, 96)
    assert s.fusion.rrf_k == 60 and s.fusion.cap == 128
    assert s.stage15.enabled is False and s.stage15.n_out == 48
    assert s.stage2.mask == "causal" and s.stage2.icr is True
    assert s.stage2.null_query == "N/A"
    assert s.stage2.order == "best_near_question"
    assert (s.multihop.max_hops, s.multihop.beam, s.multihop.new_vectors_per_chain) == (3, 2, 32)
    assert s.multihop.stage2_cap == 128


def test_default_teacher_e_train(cfg):
    t = cfg.train.teacher
    assert t.topk == 512, "512 punteggi + massa residua"
    assert t.length_mix == {"short": 0.60, "medium": 0.25, "long": 0.15}, "mix di lunghezze"
    assert t.length_tokens == {"short": 8192, "medium": 32768, "long": 131072}
    assert t.calibrated_mass_min == pytest.approx(0.2)
    assert cfg.train.loss == "infonce_kl"


def test_default_eval(cfg):
    ev = cfg.eval
    assert tuple(ev.budgets_tokens) == (1024, 2048, 4096), "docs/05 §7"
    assert ev.multihop_budget == 4096
    assert ev.coverage_min == 0.5, "ogni hop coperto almeno al 50%"
    assert (ev.bootstrap.n, ev.bootstrap.seed) == (10_000, 0)
    assert ev.bootstrap.margin_points == pytest.approx(3.0), "margine provvisorio ±3 punti"
    assert (ev.latency.n_queries, ev.latency.warmup) == (200, 20), "docs/04 §Latenza"
    assert ev.baselines.chunk_tokens == 512
    assert ev.baselines.chunk_overlap == 64
    assert ev.baselines.reranker_top == 50
    assert ev.baselines.late_chunking_context == 8192, "contesto jina-embeddings-v3"
    assert tuple(ev.corpora.nested_sizes) == (1_000_000, 10_000_000, 50_000_000), "corpus annidati"


def test_layer_attenzione_piena_allineati_al_piano(cfg):
    """Il piano indica 4, 8, 12, 16, 20, 24 contati da 1 (V2 chiude la verifica)."""
    assert tuple(lay + 1 for lay in cfg.backbone.full_attention_layers) == (4, 8, 12, 16, 20, 24)
    under_l = "tre layer di attenzione piena sotto L=12"
    assert cfg.full_attention_layers_upto_L == (3, 7, 11), under_l


# --- regole di validazione ---------------------------------------------------------


def test_chiave_sconosciuta_e_un_errore(tmp_path):
    src = CONFIG_DIR
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text((src / f"{name}.yaml").read_text("utf-8"), "utf-8")
    p = tmp_path / "indexer.yaml"
    p.write_text(p.read_text("utf-8") + "\ndim_dimenticata: 99\n", encoding="utf-8")
    with pytest.raises(ar.config.ConfigError, match="chiavi sconosciute"):
        ar.config.load(tmp_path, verbose=False)


def test_file_mancante_e_un_errore(tmp_path):
    with pytest.raises(ar.config.ConfigError, match="manca il file di config"):
        ar.config.load(tmp_path, verbose=False)


def test_valore_fuori_dominio_e_un_errore(tmp_path):
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text(
            (CONFIG_DIR / f"{name}.yaml").read_text("utf-8"), encoding="utf-8"
        )
    p = tmp_path / "backbone.yaml"
    p.write_text(p.read_text("utf-8").replace("layer: 12", "layer: 10"), encoding="utf-8")
    with pytest.raises(ar.config.ConfigError, match="backbone.layer"):
        ar.config.load(tmp_path, verbose=False)


def test_stadio_15_richiede_1000_finestre(tmp_path):
    for name in AREAS:
        (tmp_path / f"{name}.yaml").write_text(
            (CONFIG_DIR / f"{name}.yaml").read_text("utf-8"), encoding="utf-8"
        )
    p = tmp_path / "search.yaml"
    p.write_text(p.read_text("utf-8").replace("enabled: false", "enabled: true"), encoding="utf-8")
    with pytest.raises(ar.config.ConfigError, match="n_windows >= 1000"):
        ar.config.load(tmp_path, verbose=False)


def test_dump_scrive_la_config_risolta(cfg, tmp_path):
    out = cfg.dump(tmp_path / "runs" / "test" / "config.yaml")
    assert out.is_file()
    text = out.read_text("utf-8")
    assert "int8_per_channel" in text
    assert "best_near_question" in text
